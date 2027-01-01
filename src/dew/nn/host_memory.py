"""Arrays a program keeps in host memory (`jax.memory.Space.Host`) and brings to the device as it reads them:
a scanned stack's banks of read-only layers a layout places on the host (`dew.nn.backbones.decoder_stack`)
and an offloaded cache's keys and values (`dew.nn.kv_cache.KVCache.offloaded`), a layer or a page at a time,
written back where they lie; and a lookup table a layer reads by its rows, those rows alone (`rows_at`).

The one owner of that movement. Each copy keeps the bank's axis on the host and reshapes only in device
memory: TPU host tiles cannot in general be bitcast to another rank, and at a constant index XLA:GPU folds a
slice of a host array to its row and the squeeze into the host parameter's own bitcast, which its layout
assignment refuses ("Bitcast cannot have different memory spaces"). The index reaches the slice through an
optimization barrier, so the slice stays the dynamic one a scanned layer takes.
"""

import contextlib
import contextvars
import dataclasses
import functools
import math
from collections.abc import Callable, Sequence

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import struct
from jax._src import config as jax_config, core as jax_core
from jax.core import ShapedArray
from jax.dtypes import float0
from jax.experimental.compute_on import compute_on
from jax.typing import DTypeLike
from numpy.lib.array_utils import normalize_axis_tuple
from typing_extensions import TypeIs

from dew import _cache
from dew._records import scoped
from dew.mesh import explicit_placement
from dew.nn.kernels.formats import CodedRows

from .derivatives import Realization, Statement, bind, differentiable, zero_cotangent

_Structure = tuple[jax.tree_util.PyTreeDef]
"""A tree's structure in a one-element tuple: JAX declares `PyTreeDef` as a value, which a type admits only
inside another (`dew.nn.kernels.options._Structure`)."""


def _host_leaf(leaf) -> bool:
    return jax.typeof(leaf).memory_space is jax.memory.Space.Host


def on_host(tree) -> bool:
    """Whether any leaf of `tree` sits in host memory."""
    return any(map(_host_leaf, jax.tree.leaves(tree)))


LOOKUP_TABLES = (("engram", "embed", "embedding"), ("engram", "shards", "embed", "embedding"))
"""Where a decoder layer's n-gram lookup keeps its table, below the layer (`dew.nn.engram.EngramLayer`'s,
and the parts of `PLELayer`'s `ShardedTable`): the one leaf of a layer its module reads by its rows, in any
collection (a frozen base's, or as its rows' codes, `formats.CodedRows`, in `QUANTIZATION`)."""


def fetched_with_layers(params) -> bool:
    """Whether a stack brings any of `params` to the device with their layer: any in host memory but a table
    its layer looks rows up in (`LOOKUP_TABLES`)."""
    return any(on_host(leaf) and not looked_up(at, len(leaf.shape))
               for at, leaf in jax.tree_util.tree_leaves_with_path(params, is_leaf=_coded))


def looked_up(at: tuple, ndim: int) -> bool:
    """Declared vocabulary rows, plus a layer's local lookups outside a bound model."""
    from .sharding import looked_up as vocabulary, parameter_path

    names = parameter_path(at)
    return any(names[-len(table):] == table for table in LOOKUP_TABLES) or (
        bool(names) and vocabulary(at, ndim))


def fetched_layer(variables):
    """A layer's read-only `variables` in device memory (`fetched`), but its table read by its rows, which
    stays where it lies (`LOOKUP_TABLES`), in whichever collection holds it: its parameters, or a frozen
    base's (`dew.batch.FROZEN`, a LoRA run's), whose table a training step reads by its rows alike."""
    return jax.tree_util.tree_map_with_path(
        lambda at, leaf: leaf if looked_up(at, len(leaf.shape)) else fetched(leaf),
        dict(variables), is_leaf=_coded)


def _coded(leaf) -> bool:
    """Whether `leaf` is a table held as its rows' codes (`formats.CodedRows`), one table at its path."""
    return isinstance(leaf, CodedRows)


def fetched(tree):
    """`tree` in device memory, the copy issued and not waited for.

    `jax.device_put` to a memory space alone keeps each leaf's sharding and dtype, so a fetched shard is
    the shard the layout placed on the host and the collectives its layer issues are the ones a resident
    run issues. A leaf already in device memory is not moved, so a bank the layout left resident reads
    the same way and gives the same values.
    """
    # A device parameter beside a host bias stays the very same tracer
    # so copies.stored can still match its assigned compute copy.
    return _placed_where(tree, jax.memory.Space.Device, _host_leaf)


def hosted(tree):
    """`tree` with each differentiable leaf in pinned host memory, its sharding and dtype kept (`fetched`'s
    reverse), every other leaf where it is: what a loop's recomputed passes keep there
    (`dew.nn.backbones.loop_window._dedup_window_passes`)."""
    return _placed_where(tree, jax.memory.Space.Host, differentiable)


def _placed_where(tree, space, moves: Callable[[jax.Array], bool]):
    """`tree` with each leaf `moves` takes in memory `space` (`jax.device_put` to a memory space alone, which
    keeps its sharding and dtype), every other leaf as it is."""
    return jax.tree.map(lambda leaf: jax.device_put(leaf, space) if moves(leaf) else leaf, tree)


type Index = jax.Array | int
"""An entry's place along one axis, traced or not."""


def _entry(index: Index | tuple[Index, ...], axis: int | tuple[int, ...]
           ) -> tuple[tuple[int, ...], tuple[jax.Array, ...]]:
    """The axes an entry is taken along and its index on each, int32 behind one optimization barrier (a
    slice's starts share one dtype), so the slice stays the dynamic one a scanned layer takes."""
    axes = (axis,) if isinstance(axis, int) else axis
    indices = (index,) if isinstance(axis, int) else index
    if not isinstance(indices, tuple) or len(indices) != len(axes):
        raise ValueError(f"an entry along the axes {axes} takes an index on each, not {index!r}")
    return axes, jax.lax.optimization_barrier(tuple(jnp.asarray(each, jnp.int32) for each in indices))


def _placed(ndim: int, axes: tuple[int, ...], indices: tuple[jax.Array, ...]
            ) -> tuple[tuple[int, ...], list[jax.Array]]:
    """`axes` of an array of rank `ndim`, each counted from its first (a negative axis from its last; one past
    its rank refused, as NumPy refuses it), and a slice's starts over its axes: each of `axes` at its index,
    every other axis at zero."""
    held = normalize_axis_tuple(axes, ndim)
    starts = [jnp.zeros((), jnp.int32)] * ndim
    for axis, index in zip(held, indices, strict=True):
        starts[axis] = index
    return held, starts


def fetched_at(tree, index: Index | tuple[Index, ...], axis: int | tuple[int, ...] = 0):
    """Each leaf's entry `index` along `axis` (a bank's layer, a pool's page), or along each of several axes
    at an index of each (a bank's layer and page), in device memory: copied with the axes intact and
    squeezed there."""
    axes, indices = _entry(index, axis)

    def entry(leaf: jax.Array) -> jax.Array:
        held, starts = _placed(leaf.ndim, axes, indices)
        sizes = [1 if dimension in held else size for dimension, size in enumerate(leaf.shape)]
        return jax.lax.squeeze(fetched(jax.lax.dynamic_slice(leaf, starts, sizes)), held)

    return jax.tree.map(entry, tree)


def decoded_whole(table: CodedRows) -> jax.Array:
    """A table held as its rows' codes (`formats.CodedRows`) decoded whole in float32 on the device, as a
    product over every row reads it (a tied head's, a soft lookup's): its codes and scales brought from host
    memory where they lie there (`fetched`). A reader of some rows decodes those alone (`rows_at`)."""
    return fetched(table).decoded()


def row_indices(ids: jax.Array, rows: int) -> jax.Array:
    """Count from the logical end before locating a shard. Row counts and offsets
    need an index dtype even when the tokens themselves fit in a byte."""
    if ids.dtype.itemsize < np.dtype(np.int32).itemsize:
        ids = ids.astype(jnp.int32)
    if jnp.issubdtype(ids.dtype, jnp.unsignedinteger):
        return ids
    return jnp.where(ids < 0, ids + rows, ids)


def rows_at(table: jax.Array | CodedRows, ids: jax.Array) -> jax.Array:
    """`table[ids]` in device memory, `table` `[..., D]` read as the rows its leading axes count in order: a
    table in device memory by a gather there; one in host memory by the host's own gather of those rows
    (`compute_on`), its ids sent to the host and the rows alone brought back, the copy issued and not waited
    for, as `fetched`'s is. Either way a negative id counts from the table's end and one past it reads NaN
    (`jnp.take`): the device settles a host table's ids, as a host computation compares with no constant of
    the device's memory. A coded table (`formats.CodedRows`) reads its rows' codes and scales so, decoded in
    float32 where they land, an id past it NaN through its scale (row 19339)."""
    count = math.prod(table.shape[:-1])
    places = row_indices(ids, count)
    real = (places >= 0) & (places < count)
    held = jnp.where(real, places, 0)
    if isinstance(table, CodedRows):
        codes, scales = (_held_rows_of(part, held) for part in (table.codes, table.scales))
        return codes.astype(jnp.float32) * jnp.where(real[..., None], scales.astype(jnp.float32), jnp.nan)
    if not on_host(table):
        from .sharding import rows_taken

        return rows_taken(jnp.asarray(table).reshape(-1, table.shape[-1]), jnp.where(real, places, count),
                          mode="fill")
    return jnp.where(real[..., None], _held_rows_of(table, held), jnp.nan)


def _held_rows_of(table: jax.Array | np.ndarray, ids: jax.Array) -> jax.Array:
    """`table`'s rows at `ids`, each a row it holds, in device memory: gathered on the host where it lies
    there (`_host_rows`), else on the device."""
    return _host_rows(table, ids) if on_host(table) else _taken(table, ids)


def _taken(table: jax.Array | np.ndarray, ids: jax.Array) -> jax.Array:
    """`table`'s rows at `ids`, its leading axes counted in order, where it lies."""
    from .sharding import rows_taken

    return rows_taken(jnp.asarray(table).reshape(-1, table.shape[-1]), ids, mode="clip")


def _host_gathered(table: jax.Array, ids: jax.Array) -> jax.Array:
    """A host-memory `table`'s rows at `ids` gathered on the host (`compute_on`), the ids sent there and the
    rows alone brought back to the device."""
    host = jax.memory.Space.Host
    gathered = compute_on(compute_type="device_host", out_memory_spaces=host)(_taken)
    return fetched(gathered(table, jax.device_put(ids, host)))


def _host_gathered_forward(table: jax.Array, ids: jax.Array) -> tuple[jax.Array, jax.Array]:
    return _host_gathered(table, ids), ids


def _host_scattered(ids: jax.Array, operands: tuple, cotangent: jax.Array, live: tuple[int, ...]) -> tuple:
    """The cotangents of a host-memory table and its `ids` at `live` (`_host_rows`): the table's in host
    memory, as JAX's reverse pass holds a host-memory primal's, each row's cotangent and its id sent to the
    host alone and added into its row there (`compute_on`), so no array of the table's size reaches the
    device (row 19525); the ids' float0's zero."""
    table, _ = operands
    untouched = jax.custom_derivatives.zero_from_primal(ids)
    gradient = host_added(table.shape, table.dtype, ids, cotangent) if 0 in live else untouched
    return tuple(gradient if index == 0 else untouched for index in live)


def host_added(shape: tuple[int, ...], dtype: DTypeLike, ids: jax.Array, rows: jax.Array) -> jax.Array:
    """A table of `shape` and `dtype` in host memory holding `rows` (`[..., D]`, a lookup's cotangents)
    added into the rows `ids` name (its leading axes counted in order), zeros elsewhere: the ids and the
    rows sent to the host alone and added there (`compute_on`), so no array of the table's size reaches the
    device (row 19525)."""
    def added(ids: jax.Array, rows: jax.Array) -> jax.Array:
        flat = jnp.zeros((math.prod(shape[:-1]), shape[-1]), dtype)
        return flat.at[ids].add(rows.reshape(-1, shape[-1])).reshape(shape)

    host = jax.memory.Space.Host
    return compute_on(compute_type="device_host", out_memory_spaces=host)(added)(
        jax.device_put(ids.reshape(-1), host), jax.device_put(rows.astype(dtype), host))


def _fetched_rows(table: jax.Array, ids: jax.Array) -> jax.Array:
    """`table`'s rows at `ids` read from it brought to the device whole: the meaning of `_host_rows`' orders
    past the first and of its forward mode, each typed where its operand lies (JAX's reverse of the copy
    brings a cotangent back to host memory), which no step's own reverse reads."""
    return _taken(fetched(table), ids)


_host_rows = bind(Statement("test_a_host_tables_rows_hold_every_order", meaning=_fetched_rows),
                  Realization(_host_gathered, forward=_host_gathered_forward, pulled=_host_scattered))
"""`_host_gathered` with its reverse in host memory (`_host_scattered`): the first order a step takes reads
no array of the table's size on the device."""


def lying[R](function: Callable[..., R]) -> Callable[..., R]:
    """`function`, of arrays leaf by leaf, run where its operands lie: on the host where any lies in host
    memory (`compute_on`), each other array operand (a scalar the device computed) brought there, each result
    of a dimension left there and a scalar brought back to the device (a sum, a finiteness), so no array of
    a host leaf's size reaches the device (row 19525: a trained table's gradient, moments and update); as it
    is where none does, or within a computation on the host already."""
    @functools.wraps(function)
    def run(*args, **kwargs) -> R:
        leaves, structure = jax.tree.flatten((args, kwargs))
        arrays = [index for index, leaf in enumerate(leaves) if isinstance(leaf, jax.Array)]
        if (jax_config.compute_on_context_manager.value == "device_host"
                or not any(on_host(leaves[index]) for index in arrays)):
            return function(*args, **kwargs)

        def hosted(*values: jax.Array) -> R:
            given = list(leaves)
            # Inside device_host the executing device is the CPU. Type operands
            # like constants made there (e.g. an optimizer's ones_like). The
            # enclosing call still consumes and produces host buffers.
            for index, value in zip(arrays, values, strict=True):
                given[index] = jax.device_put(value, jax.memory.Space.Device)
            called, named = structure.unflatten(given)
            return function(*called, **named)

        host = jax.memory.Space.Host
        made = compute_on(compute_type="device_host", out_memory_spaces=host)(hosted)(
            *(leaves[index] if on_host(leaves[index]) else jax.device_put(leaves[index], host)
              for index in arrays))
        return jax.tree.map(lambda leaf: fetched(leaf) if leaf.ndim == 0 else leaf, made)

    return run


@lying
def _summed_squares(leaf: jax.Array) -> jax.Array:
    """`leaf`'s sum of squared magnitudes, as `optax.global_norm` sums each leaf's (`numerics.abs_sq`)."""
    return jnp.sum((leaf.conj() * leaf).real)


def global_norm(tree) -> jax.Array:
    """`optax.global_norm` of `tree`, each leaf's sum of squares taken where it lies (`lying`), the scalars
    summed on the device in the tree's order: optax's own where every leaf lies on the device."""
    leaves = jax.tree.leaves(tree)
    if not on_host(leaves):
        return optax.global_norm(leaves)
    return jnp.sqrt(sum(_summed_squares(leaf) for leaf in leaves))


@lying
def _moved(parameter: jax.Array, update: jax.Array) -> jax.Array:
    return jnp.asarray(parameter + update).astype(jnp.asarray(parameter).dtype)


_HELD: contextvars.ContextVar[jax.Array | None] = _cache.outside_launch(
    contextvars.ContextVar("held_norm", default=None))
"""The whole gradient's norm a step holds while its optimizer's update reads part of its leaves (`held`)."""


def held(norm: jax.Array) -> contextlib.AbstractContextManager[None]:
    """The context in which Dew's clip (`dew.optim._widened_clip`) scales by `norm`, the whole gradient's,
    rather than by its own leaves': a step whose trained tables lie in host memory updates them there, apart
    from the leaves on the device (`dew.training.host_tables`), each call clipping its leaves by the norm a
    call over all of them takes, the norm's sum taken once where each leaf lies (`global_norm`)."""
    return scoped(_HELD, norm)


def held_norm() -> jax.Array | None:
    """The norm held in context (`held`), None outside one."""
    return _HELD.get()


def clipped(updates, norm: jax.Array, max_norm: float):
    """`updates` scaled as `optax.clip_by_global_norm(max_norm)` scales them where their global norm is
    `norm`: as they are below `max_norm`, else each leaf by `max_norm / norm`."""
    trigger = jnp.squeeze(norm < max_norm)
    return jax.tree.map(
        lambda leaf: jax.lax.select(trigger, leaf, (leaf / norm.astype(leaf.dtype)) * max_norm), updates)


def shifted(params, updates):
    """`optax.apply_updates` of `updates` to `params`, each leaf moved where it lies (`lying`)."""
    return jax.tree.map(lambda parameter, update: None if parameter is None else _moved(parameter, update),
                        params, updates, is_leaf=lambda leaf: leaf is None)


class HeldRow:
    """A row of a `bank` another holds, at its `index` along the bank's leading axes: its shape and dtype are
    the row's, and nothing of it is read. What reads it says how: a leaf read home as it is written
    (`dew.nn.backbones.layer_names.StoredRow`), or an operand a program reads in place (`BankRow`)."""

    bank: jax.Array
    index: tuple[int, ...]

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(self.bank.shape[len(self.index):])

    @property
    def dtype(self) -> np.dtype:
        return np.dtype(self.bank.dtype)


def whole_bank(rows: Sequence, shape: tuple[int, ...]) -> jax.Array | None:
    """The bank whose leading axes are `shape` and whose every row `rows` are, in its order and its dtype
    (`HeldRow`): the rows stacked, held already. None for any others."""
    bank = rows[0].bank if isinstance(rows[0], HeldRow) else None
    if bank is None or tuple(np.shape(bank)[:len(shape)]) != shape or len(rows) != math.prod(shape):
        return None
    held = all(isinstance(row, HeldRow) and row.bank is bank and row.index == index
               and row.dtype == bank.dtype for row, index in zip(rows, np.ndindex(*shape), strict=True))
    return bank if held else None


class BankRow(HeldRow, struct.PyTreeNode):
    """A bank's row a program reads where it lies: the bank whole, as an operand, and the row's index static,
    read in device memory by whatever reads it (`fetched_row`). A tree may hold a layer's leaf so where
    another tree's bank holds it (a distillation's teacher sharing its student's frozen rows,
    `dew.objectives.distillation`; a placed objective's held rows, `dew.objectives.drawn`), so no second bank
    of those rows is made."""

    bank: jax.Array
    index: tuple[int, ...] = struct.field(pytree_node=False)


def bank_row(value) -> TypeIs[BankRow]:
    """Whether `value` is a bank's row read where it lies (`BankRow`): a tree map's leaf (`is_leaf`)."""
    return isinstance(value, BankRow)


def fetched_row(tree):
    """`tree` in device memory (`fetched`), each bank's row it holds (`BankRow`) its row of the bank, cut
    where it lies (`sharding.leading_row`): a host bank's fetched alone, on the shard that owns it where an
    Explicit axis splits the bank's leading axes, the others fetching nothing (row 20984's review: sliced
    across that axis in host memory, a stage-split bank's row was refused as a placed objective's draw
    read it)."""
    from dew.nn.sharding import leading_row

    return jax.tree.map(lambda leaf: leading_row(leaf.bank, leaf.index) if bank_row(leaf) else fetched(leaf),
                        tree, is_leaf=bank_row)


def placed_like(leaf, value: jax.Array) -> jax.Array:
    """Place the result in host memory where the parameter or any of its planes lies there."""
    return jax.device_put(value, jax.memory.Space.Host) if on_host(leaf) else value


def stored_at(bank: jax.Array, value: jax.Array, index: Index | tuple[Index, ...],
              axis: int | tuple[int, ...] = 0, *, kept: jax.Array | None = None) -> jax.Array:
    """`bank` with `value` its entry `index` along `axis` (or along each of several axes), where `bank` lies
    (`fetched_at`'s inverse): the axes restored in device memory, the entry copied to the bank's memory and
    written there; where `kept` is given (a scalar), written only where it holds, the entry copied first
    whatever it says. That is the one form XLA:GPU's host offloading compiles for a bank in host memory
    that a loop writes: a copy to the host made inside a conditional's branch, or a write taken
    unconditionally in a loop's body or unrolled, or a loop whose count the writes kept set, each refuses
    the bank as a host parameter ("not in host memory space"; armada probes on an A100's compile at
    c27860888)."""
    axes, indices = _entry(index, axis)
    held, starts = _placed(bank.ndim, axes, indices)
    entry = placed_like(bank, jnp.expand_dims(value.astype(bank.dtype), held))
    if kept is None:
        return jax.lax.dynamic_update_slice(bank, entry, starts)
    return jax.lax.cond(kept, lambda bank: jax.lax.dynamic_update_slice(bank, entry, starts),
                        lambda bank: bank, bank)


def empty_for(aval: ShapedArray) -> jax.Array:
    """Allocate an array to write into, or an inactive branch's placeholder, matching `aval` (shape, dtype,
    Explicit sharding, memory space, Manual varying axes, and layout): `device_put(lax.empty(...),
    Space.Host)` for host residuals so XLA's `HostOffloader` colors every conditional branch `:S(5)`, and
    `jnp.zeros` for device residuals."""
    from jax._src import pjit

    placed = explicit_placement(aval) if isinstance(aval.sharding, jax.sharding.NamedSharding) else None
    cur_mesh = jax.sharding.get_abstract_mesh()
    own_mesh = aval.sharding.mesh if isinstance(aval.sharding, jax.sharding.NamedSharding) else cur_mesh
    target_mesh = own_mesh.abstract_mesh if isinstance(own_mesh, jax.sharding.Mesh) else own_mesh
    mesh_ctx = (contextlib.nullcontext()
                if cur_mesh.manual_axes or target_mesh.empty or target_mesh == cur_mesh
                else jax.sharding.use_abstract_mesh(target_mesh))
    with mesh_ctx:
        if aval.memory_space is jax.memory.Space.Host:
            buf = jax.device_put(jax.lax.empty(aval.shape, aval.dtype, out_sharding=placed),
                                 jax.memory.Space.Host)
        else:
            buf = jnp.zeros(aval.shape, aval.dtype, out_sharding=placed)
        if aval.mat.varying:
            buf = jax.lax.pcast(buf, tuple(sorted(aval.mat.varying)), to="varying")
        if jax.typeof(buf).layout != aval.layout:
            buf = pjit.relayout(buf, aval.layout)
        return buf


def _align_cotangent(grad: jax.Array, target: ShapedArray) -> jax.Array:
    """Align a switch backward branch's cotangent to the joined branch aval (Explicit placement + Manual
    varying axes)."""
    own = jax.typeof(grad)
    if own.sharding != target.sharding:
        target_placed = (explicit_placement(target)
                         if isinstance(target.sharding, jax.sharding.NamedSharding) else None)
        if target_placed is not None:
            grad = jax.sharding.reshard(grad, target_placed)
    missing = target.mat.varying - jax.typeof(grad).mat.varying
    if missing:
        grad = jax.lax.pcast(grad, tuple(sorted(missing)), to="varying")
    return grad


def _pool_residuals(branch_res_avals: Sequence[Sequence[ShapedArray]]
                    ) -> tuple[tuple[ShapedArray, ...], tuple[tuple[int, ...], ...]]:
    """Share matching residual slots across switch branches by exact aval key so inactive/sibling branches
    never duplicate host or device residual buffers."""
    pool_avals: list[ShapedArray] = []
    key_slots: dict[tuple, list[int]] = {}
    branch_slot_maps: list[tuple[int, ...]] = []
    for res_avals in branch_res_avals:
        seen: dict[tuple, int] = {}
        slots_i: list[int] = []
        for aval in res_avals:
            key = (aval.shape, aval.dtype, aval.sharding, aval.mat, aval.memory_space, aval.layout)
            occ = seen.get(key, 0)
            seen[key] = occ + 1
            bucket = key_slots.setdefault(key, [])
            if occ == len(bucket):
                bucket.append(len(pool_avals))
                pool_avals.append(aval)
            slots_i.append(bucket[occ])
        branch_slot_maps.append(tuple(slots_i))
    return tuple(pool_avals), tuple(branch_slot_maps)


@dataclasses.dataclass(frozen=True, eq=False)
class _StagedSwitch:
    """Immutable staged contract for `host_switch`: Jaxpr-staged branches with all closed-over constants
    hoisted (including non-differentiable integer tracers), pre-staged forward+residual Jaxprs, shared
    residual pool, and joined backward cotangent target avals."""

    jaxprs: tuple[jax_core.Jaxpr, ...]
    out_treedefs: tuple[_Structure, ...]
    hoist_maps: tuple[tuple[int, ...], ...]
    op_treedef: _Structure
    op_flags: tuple[bool, ...]
    fwd_jaxprs: tuple[jax_core.Jaxpr, ...]
    fwd_consts: tuple[tuple, ...]
    n_out: int
    branch_treedefs: tuple[_Structure, ...]
    pool_avals: tuple[ShapedArray, ...]
    slot_maps: tuple[tuple[int, ...], ...]
    cot_treedef: _Structure
    cot_flags: tuple[bool, ...]
    cot_inert: tuple[object, ...]
    bwd_targets: tuple[ShapedArray, ...]


def _eval_branch(jaxpr: jax_core.Jaxpr, out_td: _Structure, ops_i, hoisted_i,
                 hoist_map: tuple[int, ...]):
    (treedef,) = out_td
    consts = [hoisted_i[slot] for slot in hoist_map]
    flat_out = jax_core.eval_jaxpr(jaxpr, consts, *jax.tree.leaves(ops_i))
    return treedef.unflatten(flat_out)


def _host_switch_forward(staged: _StagedSwitch, branch_selector, ops, hoisted):
    all_leaves = jax.tree.leaves((ops, hoisted))
    diff_init = [leaf for leaf, is_float in zip(all_leaves, staged.op_flags, strict=True) if is_float]
    inert_init = [leaf for leaf, is_float in zip(all_leaves, staged.op_flags, strict=True) if not is_float]
    (out_treedef,) = staged.cot_treedef

    def make_fwd(branch_index: int):
        def branch(diff_in, inert_in):
            flat_all = jax_core.eval_jaxpr(
                staged.fwd_jaxprs[branch_index], staged.fwd_consts[branch_index], *diff_in, *inert_in)
            out_i = out_treedef.unflatten(flat_all[:staged.n_out])
            res_leaves = flat_all[staged.n_out:]
            placed: list[jax.Array | None] = [None] * len(staged.pool_avals)
            for leaf, slot in zip(res_leaves, staged.slot_maps[branch_index], strict=True):
                placed[slot] = leaf
            packed = tuple(
                empty_for(aval) if entry is None else entry
                for entry, aval in zip(placed, staged.pool_avals, strict=True))
            return out_i, packed
        return branch

    return jax.lax.switch(
        branch_selector, [make_fwd(pos) for pos in range(len(staged.jaxprs))], diff_init, inert_init)


def _host_switch_pulled(staged: _StagedSwitch, saved, operands, cotangent, live):
    branch_selector, ops, hoisted = operands
    cot_diff = [leaf for leaf, is_float in zip(jax.tree.leaves(cotangent), staged.cot_flags, strict=True)
                if is_float]
    (cot_treedef,) = staged.cot_treedef

    def make_bwd(branch_index: int):
        (branch_td,) = staged.branch_treedefs[branch_index]

        def branch(pool, cot_d):
            it_d, it_i = iter(cot_d), iter(staged.cot_inert)
            full_cot = cot_treedef.unflatten(
                [next(it_d) if is_float else next(it_i) for is_float in staged.cot_flags])
            pull_i = branch_td.unflatten([pool[slot] for slot in staged.slot_maps[branch_index]])
            d_diff, _ = pull_i(full_cot)
            return [_align_cotangent(grad, target)
                    for grad, target in zip(d_diff, staged.bwd_targets, strict=True)]
        return branch

    d_diff = jax.lax.switch(
        branch_selector, [make_bwd(pos) for pos in range(len(staged.jaxprs))], saved, cot_diff)
    it_d = iter(d_diff)
    raw_leaves = jax.tree.leaves((ops, hoisted))
    selector_leaves = jax.tree.leaves(branch_selector)
    slots: list[tuple] = [(None, leaf) for leaf in selector_leaves]
    for leaf, is_float in zip(raw_leaves, staged.op_flags, strict=True):
        slots.append((next(it_d), None) if is_float else (None, leaf))
    return tuple(zero_cotangent(leaf) if grad is None else grad
                 for grad, leaf in (slots[pos] for pos in live))


def _stage_switch_branches(branches: Sequence[Callable], operands: tuple
                           ) -> tuple[tuple[jax_core.Jaxpr, ...], tuple[_Structure, ...],
                                      list, tuple[tuple[int, ...], ...]]:
    """Stage every switch branch via `make_jaxpr` and unify ALL closed-over constants (including
    non-differentiable integer tracers, which `jax.closure_convert` leaves captured inside branch closures)
    by identity."""
    jaxprs: list[jax_core.Jaxpr] = []
    out_tds: list[_Structure] = []
    unified: list = []
    seen_hoist: dict[int, int] = {}
    hoist_maps: list[tuple[int, ...]] = []
    for branch in branches:
        closed, out_shape = jax.make_jaxpr(branch, return_shape=True)(*operands)
        jaxprs.append(closed.jaxpr)
        out_tds.append((jax.tree.structure(out_shape),))
        indices = []
        for leaf in closed.consts:
            key = id(leaf)
            if key not in seen_hoist:
                seen_hoist[key] = len(unified)
                unified.append(leaf)
            indices.append(seen_hoist[key])
        hoist_maps.append(tuple(indices))
    return tuple(jaxprs), tuple(out_tds), unified, tuple(hoist_maps)


def _probe_switch_branches(jaxprs: tuple[jax_core.Jaxpr, ...], out_tds: tuple[_Structure, ...],
                           hoist_maps: tuple[tuple[int, ...], ...], op_treedef: _Structure,
                           op_flags: tuple[bool, ...], diff_init: list, inert_init: list
                           ) -> _StagedSwitch | None:
    """Probe each branch's VJP and backward cotangents; return None when no branch offloads to host."""
    branch_treedefs: list[_Structure] = []
    branch_res_avals: list[list[ShapedArray]] = []
    fwd_jaxprs: list[jax_core.Jaxpr] = []
    fwd_consts: list[tuple] = []
    out_avals: list[ShapedArray] | None = None
    out_treedef: _Structure | None = None
    out_count: int | None = None
    (unflat_op,) = op_treedef
    for branch_index in range(len(jaxprs)):
        holder: list[_Structure] = []

        def _probe(diff_in, inert_in, _pos=branch_index, _holder=holder):
            def _call(d_in, i_in):
                it_d, it_i = iter(d_in), iter(i_in)
                ops_i, hoisted_i = unflat_op.unflatten(
                    [next(it_d) if is_float else next(it_i) for is_float in op_flags])
                return _eval_branch(jaxprs[_pos], out_tds[_pos], ops_i, hoisted_i, hoist_maps[_pos])

            out_i, pull_i = jax.vjp(_call, diff_in, inert_in)
            res_leaves, td_i = jax.tree.flatten(pull_i)
            _holder.append((td_i,))
            return out_i, res_leaves

        closed, (out_shape, _) = jax.make_jaxpr(_probe, return_shape=True)(diff_init, inert_init)
        (td_i,) = holder[0]
        n_res = td_i.num_leaves
        n_out = len(closed.out_avals) - n_res
        if out_avals is None:
            out_avals = [aval for aval in closed.out_avals[:n_out] if isinstance(aval, ShapedArray)]
            out_treedef = (jax.tree.structure(out_shape),)
            out_count = n_out
        res_avals = [aval for aval in closed.out_avals[n_out:] if isinstance(aval, ShapedArray)]
        assert len(res_avals) == n_res, res_avals
        fwd_jaxprs.append(closed.jaxpr)
        fwd_consts.append(tuple(closed.consts))
        branch_treedefs.append((td_i,))
        branch_res_avals.append(res_avals)

    if not any(aval.memory_space is jax.memory.Space.Host
               for avs in branch_res_avals for aval in avs):
        return None

    assert out_avals is not None and out_treedef is not None and out_count is not None
    pool_avals, slot_maps = _pool_residuals(branch_res_avals)
    cot_flags = tuple(bool(jnp.issubdtype(aval.dtype, jnp.inexact)) for aval in out_avals)
    cot_inert = tuple(np.zeros(aval.shape, float0)
                      for aval, is_float in zip(out_avals, cot_flags, strict=True) if not is_float)
    cur_mesh = jax.sharding.get_abstract_mesh()
    if cur_mesh.manual_axes or cur_mesh.explicit_axes:
        cot_structs = [
            jax.ShapeDtypeStruct(ct.shape, ct.dtype, sharding=ct.sharding, manual_axis_type=ct.mat)
            for aval, is_float in zip(out_avals, cot_flags, strict=True)
            if is_float for ct in (aval.to_ct_aval(),)
        ]
        (unflat_out,) = out_treedef
        bwd_avals: list[list[ShapedArray]] = []
        for branch_index in range(len(jaxprs)):
            (branch_td,) = branch_treedefs[branch_index]

            def _probe_bwd(cot_d, _pos=branch_index, _td=branch_td):
                pool = tuple(empty_for(aval) for aval in pool_avals)
                it_d, it_i = iter(cot_d), iter(cot_inert)
                full_cot = unflat_out.unflatten(
                    [next(it_d) if is_float else next(it_i) for is_float in cot_flags])
                pull_i = _td.unflatten([pool[slot] for slot in slot_maps[_pos]])
                d_diff, _ = pull_i(full_cot)
                return d_diff

            closed_bwd = jax.make_jaxpr(_probe_bwd)(cot_structs)
            bwd_avals.append([aval for aval in closed_bwd.out_avals if isinstance(aval, ShapedArray)])

        bwd_targets = tuple(
            bwd_avals[-1][slot_pos].update(manual_axis_type=jax.sharding.ManualAxisType(
                varying=frozenset().union(*(avs[slot_pos].mat.varying for avs in bwd_avals))))
            for slot_pos in range(len(diff_init)))
    else:
        bwd_targets = tuple(
            ct for leaf in diff_init
            if isinstance((ct := jax.typeof(leaf).to_ct_aval()), ShapedArray))
    return _StagedSwitch(
        jaxprs, out_tds, hoist_maps, op_treedef, op_flags, tuple(fwd_jaxprs), tuple(fwd_consts), out_count,
        tuple(branch_treedefs), pool_avals, slot_maps, out_treedef, cot_flags, cot_inert, bwd_targets)


def host_switch(index: jax.Array, branches: Sequence[Callable], *operands):
    """`jax.lax.switch` whose reverse pass allocates host-colored (`Space.Host`) placeholders via
    `device_put(lax.empty(...), Space.Host)` on inactive branches whenever any branch offloads residuals to
    pinned host memory, so XLA's `HostOffloader` accepts conditional host offloading under both public
    `jax.jit(jax.grad(...))` and `options.jit` without a compiler-entry peephole."""
    jaxprs, out_tds, unified, hoist_maps_t = _stage_switch_branches(branches, operands)

    def meaning(branch_selector, ops, hoisted):
        return jax.lax.switch(
            branch_selector,
            [lambda o, h, _j=j, _td=td, _m=m: _eval_branch(_j, _td, o, h, _m)
             for j, td, m in zip(jaxprs, out_tds, hoist_maps_t, strict=True)],
            ops, hoisted)

    raw_leaves, op_td = jax.tree.flatten((operands, unified))
    op_treedef: _Structure = (op_td,)
    op_flags = tuple(differentiable(leaf) for leaf in raw_leaves)
    diff_init = [leaf for leaf, is_float in zip(raw_leaves, op_flags, strict=True) if is_float]
    inert_init = [leaf for leaf, is_float in zip(raw_leaves, op_flags, strict=True) if not is_float]
    if not diff_init:
        return meaning(index, operands, unified)
    staged = _probe_switch_branches(
        jaxprs, out_tds, hoist_maps_t, op_treedef, op_flags, diff_init, inert_init)
    if staged is None:
        return meaning(index, operands, unified)
    bound = bind(
        Statement("test_an_unrolled_offloaded_pass_scan_matches_device",
                  meaning=meaning),
        Realization(meaning, forward=functools.partial(_host_switch_forward, staged), nested=False,
                    pulled=functools.partial(_host_switch_pulled, staged)))
    return bound(index, operands, unified)
