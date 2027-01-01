"""How an expert dispatch reads its parameters (`dew.nn.moe.expert_dispatch`): a bank read in place at its
layer of its stack (`Layered`, `experts_apart`), each leaf's spec in the dispatch's map over its manual
axes, a leaf as a device of that map reads it (gathered whole, in its readers' dtype), and the matrices an
exchange's rounds read through one widened value each."""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence

import jax
import jax.numpy as jnp
from flax import struct
from flax.typing import Dtype
from jax.sharding import PartitionSpec as P

from dew.batch import leaves_by_path
from dew.mesh import LogicalAxes, kept_axes, logical_spec, mesh_axes, spec_axes, spec_partitions
from dew.nn.copies import WideCopy, compute_read

from .kernels import formats, projections
from .numerics import projection_role
from .served_weights import Annotated, expert_leaf_axes
from .sharding import explicit_placement, gathered_whole, mapped_part


class Layered(struct.PyTreeNode):
    """An expert kernel read in place from a bank: the run's stack `[layers, experts, in, out]` (or a
    packed load's stacked NVFP4 banks, `formats.NvFp4.layer`; or a served one's codes and scales, stored
    quantized, `expert_rules.stored_bank`) and the layer read, which the GEMM template reads where it lies
    (`gemm.gemm`'s `layer`, `expert_rules.ruled_product`'s) rather than as a slice copied out a layer at a
    time (1.2 GB a layer at Qwen3-30B-A3B's experts, half a decode step on an H100)."""

    stack: jax.Array | formats.PackedBank
    layer: jax.Array

    @property
    def dtype(self) -> jnp.dtype:
        return self.stack.dtype


def _layered(value) -> bool:
    return isinstance(value, Layered)


EXPERT_AXES: Mapping[str, LogicalAxes] = {
    'gate_proj': ('exp', 'embed', 'mlp'),
    'up_proj': ('exp', 'embed', 'mlp'),
    'down_proj': ('exp', 'mlp', 'embed'),
}
"""The stacked expert kernels' axes, in the order `ExpertMLP` projects through them."""


VALUE_EXPERT_AXES: LogicalAxes = ('exp', 'embed', 'kv')
"""Routed value experts' stacked kernel's axes (`value_experts.RoutedValues`' `v_proj`): an expert, the
hidden width, and the key/value heads' width."""


BANK_AXES: Mapping[str, LogicalAxes] = {**EXPERT_AXES, 'v_proj': VALUE_EXPERT_AXES}
"""Every expert bank's axes by its projection's name under its layer's `experts`: a routed MLP's
(`EXPERT_AXES`) and routed values' (`VALUE_EXPERT_AXES`)."""


BANKED_EXPERTS = 'banked_experts'
"""The collection a run over a bank in device memory hands its experts' kernels in: each `ExpertLinear`'s
kernel the bank's whole `[layers, experts, in, out]` and the layer read (`experts_apart`, `at_iteration`),
read where it lies (`Layered`)."""


def expert_kernel(path: tuple[str, ...]) -> bool:
    """Whether a run's parameter at `path` is an expert bank's kernel (`BANK_AXES`): an `ExpertMLP`'s or a
    layer's routed values' (`value_experts.RoutedValues`), each `[experts, in, out]`, which an adapter
    adapts an expert at a time and a banked run reads in place (`experts_apart`)."""
    return len(path) >= 3 and path[-1] == 'kernel' and path[-2] in BANK_AXES and path[-3] == 'experts'


def recipe_takes_experts(matrix: jax.Array | WideCopy | formats.PackedBank) -> bool:
    """Whether the run's low-precision recipe takes experts of `matrix`'s widths (`recipe_refusal`), in the
    experts' role `expert_projection` multiplies them in, whatever role its caller traces in: never a packed
    bank's, its checkpoint's own codes, frozen, whose product refuses the recipe (`expert_rules.ruled`)."""
    if isinstance(matrix, formats.PACKED_BANKS):
        return False
    with projection_role("experts"):
        return projections.recipe_takes(*matrix.shape[-2:])


def holds_experts(params: Mapping, quantization: Mapping | None = None) -> bool:
    """Whether a banked run's `params` or `QUANTIZATION` hold an expert bank's kernels (`experts_apart`)."""
    return (any(map(expert_kernel, leaves_by_path(params)))
            or (quantization is not None and any(map(expert_kernel, leaves_by_path(quantization)))))


def experts_apart(variables: Mapping[str, Mapping]) -> dict:
    """A banked run's `params`, optional `QUANTIZATION`, and `BANKED_EXPERTS` collections with its experts'
    kernels moved into `BANKED_EXPERTS`, at their paths, so the run reads the rest a layer at a time and
    hands both dense and packed (`MxFp8Bank`) expert kernels whole to every layer (`at_iteration`)."""
    from dew.nn.dense import QUANTIZATION

    params: dict = {}
    quant: dict = {}
    moved: dict = {}
    for keys, leaf in leaves_by_path(variables.get('params', {})).items():
        node = moved if expert_kernel(keys) else params
        for key in keys[:-1]:
            node = node.setdefault(key, {})
        node[keys[-1]] = leaf
    has_quant = QUANTIZATION in variables
    if has_quant:
        for keys, leaf in leaves_by_path(variables[QUANTIZATION]).items():
            node = moved if expert_kernel(keys) else quant
            for key in keys[:-1]:
                node = node.setdefault(key, {})
            node[keys[-1]] = leaf
    collections = {'params': params, BANKED_EXPERTS: moved}
    if has_quant:
        collections[QUANTIZATION] = quant
    return collections


def at_iteration(variables: Mapping[str, Mapping], layer: jax.Array) -> dict:
    """The `BANKED_EXPERTS` collection with `layer`, the layer of the run read, beside each kernel, as
    its `ExpertLinear` reads them (`Layered`)."""
    def indexed(tree: Mapping) -> dict:
        if 'kernel' in tree:
            return {**tree, 'layer': layer}
        return {key: indexed(value) for key, value in tree.items()}

    return {BANKED_EXPERTS: indexed(variables.get(BANKED_EXPERTS, {}))}


def _parameter_specs(parameters, parameter_axes: Sequence[LogicalAxes], manual: set[str], *,
                     explicit: bool) -> tuple[list[P], list[P]]:
    """An expert dispatch's parameters' specs in its map over the `manual` axes, each leaf's in the order
    of `jax.tree.leaves(parameters)` (a `Layered` kernel's stack's and its layer's), and each expert-major
    one's experts' (`over_experts`; a `Layered` stack's past its layers' dimension). A leaf typed over the
    map's Explicit axes (`explicit`) enters it as its type places it: a looped block's gathered copy
    (`sharding.gathered_over`) whole, its sum over the axes its passes read it across still to take, so no
    pass gathers it again and its gradient leaves each pass a partial sum, reduce-scattered once after the
    loop. Any other as the rule table places it, the partitioner placing it so."""
    def spec(leaf: jax.Array, axes: LogicalAxes) -> P:
        placed = explicit_placement(jax.typeof(leaf)) if explicit and isinstance(leaf, jax.Array) else None
        return mapped_part(logical_spec(axes, leaf.shape) if placed is None else placed.spec, manual)

    stored, experts = [], []
    for parameter, axes in zip(jax.tree.leaves(parameters, is_leaf=_layered), parameter_axes, strict=True):
        if _layered(parameter):
            # Each leaf of the stack (a packed one's planes, a served one's codes and scales,
            # `served_weights.expert_leaf_axes`), then its layer; each leaf's experts, every one an expert's
            # own: an exchange reads each at a device's own.
            stack, held = parameter.stack, (None, *axes)
            if isinstance(stack, formats.PACKED_BANKS):
                leaf_specs = [spec(getattr(stack, name), leaf_ax)
                              for name, leaf_ax in stack.leaf_axes(held).items()]
            elif isinstance(stack, Annotated):
                leaf_specs = [spec(leaf, leaf_ax) for leaf, leaf_ax in zip(
                    jax.tree.leaves(stack), expert_leaf_axes(stack, held), strict=True)]
            else:
                leaf_specs = [spec(stack, held)]
            stored += [*leaf_specs, P()]
            experts += [plane.update(partitions=plane.partitions[1:]) for plane in leaf_specs]
        elif not axes:
            # A projection's state beside its experts (a delayed tensor scale, `delayed_scales`): whole.
            stored.append(P())
        else:
            stored.append(spec(parameter, axes))
            if over_experts(axes):
                experts.append(stored[-1])
    return stored, experts


def over_experts(axes: LogicalAxes) -> bool:
    """Whether a parameter of logical `axes` holds one entry for each expert, which an exchange's devices
    split: a bank's, its biases', an adapter's factors'; not the matrices an adapter keeps of some experts
    (`kept_slices.Kept`), which every device reads whole."""
    return axes[:1] == ('exp',)


def banks_placed_over(parameters, parameter_axes: Sequence[LogicalAxes], axes: tuple[str, ...],
                mesh: jax.sharding.Mesh | jax.sharding.AbstractMesh, mapped: Collection[str] = ()
                ) -> tuple[str, ...]:
    """The leading part of `axes` (the rules' split of a dispatch's experts, `expert_routes.expert_axes`)
    every expert's own parameter (`over_experts`) holds its experts over as placed on `mesh`
    (`_parameter_specs`: as its type places it over Explicit axes, else as the rule table places its whole
    shape, a bank too small to split kept whole), split over it or held whole, read at each device's own
    experts (`own_split`), as far as one of them places its experts over it: the axes an exchange of their
    rows runs over, none where the layout keeps every one whole, a replicated bias beside banks split over
    them read at each device's own experts. Past the axes a map over the dispatch's rows holds (`mapped`),
    which reads its banks whole over them."""
    explicit = bool(axes) and set(axes) <= set(mesh.explicit_axes)
    _, experts = _parameter_specs(parameters, parameter_axes, set(mesh.axis_names) - set(mapped),
                                  explicit=explicit)
    held = len(axes)
    while held and any(own_split(entry, axes[:held]) is None for entry in experts):
        held -= 1
    # As far as some parameter places its experts: split over the axes, or summed over them still; where no
    # parameter is an expert's own (a dispatch of rows alone), every axis that holds.
    placed = [next((at for at, axis in enumerate(axes[:held]) if axis not in (*mesh_axes(
        spec_partitions(entry, 1)[0]), *entry.reduced)), held) for entry in experts]
    return axes[:max(placed, default=held)]


def own_split(spec: P, axes: tuple[str, ...]) -> tuple[str, ...] | None:
    """The leading part of an exchange's `axes` that an expert's own parameter (`over_experts`), placed by
    `spec` on a device of the exchange's map (a stack's past its layers' dimension), splits its experts over,
    the rest of them held whole, replicated (a bias too small to split) or with its sum over them still to
    take (a gathered loop's copy, `sharding.gathered_over`): its shard holds this device's experts among
    those it holds, at its linear index over the rest (`_read_parameter`). None where it places its experts
    otherwise, which holds no device's own experts as a run (`dew.nn.moe`'s exchange refuses it)."""
    split = mesh_axes(spec_partitions(spec, 1)[0])
    whole = axes[len(split):]
    elsewhere = set(spec_axes(spec)) - set(split)
    return split if split == axes[:len(split)] and not elsewhere & set(whole) else None


def at_layer(bank):
    """`bank` as a bank of its own: a `Layered` read's layer of its stack sliced out, each plane of a packed
    one alike (its form a static field); any other bank as it is."""
    if not isinstance(bank, Layered):
        return bank
    return jax.tree.map(lambda plane: jax.lax.dynamic_index_in_dim(jnp.asarray(plane), bank.layer,
                                                                   keepdims=False), bank.stack)


def _read_parameter(parameter, spec, dtype: Dtype | None, own_experts: int | None, axes: tuple[str, ...]):
    """A parameter leaf of an expert dispatch as its projections read it on a device of its map, its spec
    there `spec` (a `Layered` kernel's its stack's and its layer's): gathered whole along each axis the spec
    splits, a floating bank of 16 bits or more in its readers' `dtype` (`sharding.narrowly`), whose transpose
    reduces and scatters the master gradient before any rounding, a packed bank's planes (`Layered(NvFp4 |
    MxFp8Bank)`) and a served one's codes and scales (`Layered(Annotated)`) each in its own storage dtype,
    the stack held whole beside its layer where no axis splits it. An exchange's over its `axes`
    (`own_experts`, the experts each device holds) at this device's experts, which the exchange's axes gather
    none of: its shard where it splits them over every axis, else, held whole over the axes past those it
    splits (`own_split`), replicated or its sum over them still to take, read at them, its gradient each
    device's own experts' part; None for a parameter of no expert's own (`over_experts`)."""
    if _layered(parameter) and isinstance(parameter.stack, (*formats.PACKED_BANKS, Annotated)):
        read = [_own_read(plane_spec.update(partitions=plane_spec.partitions[1:]), own_experts, axes)
                for plane_spec in jax.tree.leaves(spec.stack)]
        if not any(spec_axes(plane_spec) or held is not None for plane_spec, held in read):
            return parameter
        planes, rebuilt = jax.tree.flatten(at_layer(parameter))
        return jax.tree.unflatten(rebuilt, [_gathered(plane, plane_spec, held, None)
                                            for plane, (plane_spec, held) in zip(planes, read, strict=True)])
    if _layered(parameter):
        spec = spec.stack.update(partitions=spec.stack.partitions[1:])
    spec, held = _own_read(spec, own_experts, axes)
    if not spec_axes(spec) and held is None:
        return parameter
    parameter = at_layer(parameter)
    narrow = (dtype if (isinstance(parameter, jax.Array) and jnp.issubdtype(parameter.dtype, jnp.floating)
                        and parameter.dtype.itemsize >= 2) else None)
    return _gathered(parameter, spec, held, narrow)


def expert_bank(axes: LogicalAxes | None) -> bool:
    """Whether a parameter of logical `axes` is an expert bank, `[experts, in, out]` (`EXPERT_AXES`, GPT
    OSS's, value experts'): what an expert dispatch reads, each projection rounding it to the dispatch's
    compute dtype as it reads it, so a gather of it moves that dtype's bits alone (`sharding.narrowly`);
    its biases and a packed bank's planes keep their storage precision (`expert_leaves`)."""
    return axes is not None and len(axes) == 3 and axes[0] == 'exp'


def _bank_whole(value) -> bool:
    return _layered(value) or isinstance(value, formats.PACKED_BANKS)


type _Entry = jax.Array | Layered | formats.PackedBank
"""A bank of an expert dispatch's parameters whole (`_entries`): a leaf, a `Layered` read or a packed bank."""


def admitted_banks(parameters, parameter_axes: Sequence[LogicalAxes], num_experts: int) -> None:
    """An expert dispatch's `parameters` admitted whole, before any device reads its share of them, where a
    leaf held whole beside ones the experts split reads as a share's on each device: each expert's own leaf
    (`over_experts`, a stack's past its layers) of the dispatch's `num_experts`, where a device's read of its
    own would clamp to those it holds; each packed bank's planes in its encoder's form, dtypes and shapes
    (`formats._Packed.admitted`)."""
    for entry, leaves in _entries(parameters, parameter_axes):
        for leaf, axes in leaves:
            if not over_experts(axes):
                continue
            held = leaf.stack.shape[1] if isinstance(leaf, Layered) else leaf.shape[0]
            if held != num_experts:
                raise ValueError(f"an expert dispatch of {num_experts} experts reads {held} of {axes}")
        stack = entry.stack if isinstance(entry, Layered) else entry
        if isinstance(stack, formats.PACKED_BANKS):
            stack.admitted()


def _entries(parameters, parameter_axes: Sequence[LogicalAxes]
             ) -> list[tuple[_Entry, list[tuple[jax.Array | Layered, LogicalAxes]]]]:
    """An expert dispatch's `parameters`, each bank whole (a leaf, a `Layered` read, or a packed bank,
    `formats.PACKED_BANKS`), beside its leaves as the dispatch reads them (`jax.tree.leaves(parameters,
    is_leaf=Layered)`: a packed bank's its planes) and their logical axes of `parameter_axes`."""
    axes = iter(parameter_axes)
    return [(entry, [(leaf, next(axes)) for leaf in jax.tree.leaves(entry, is_leaf=_layered)])
            for entry in jax.tree.leaves(parameters, is_leaf=_bank_whole)]


def expert_leaves(parameters, parameter_axes: Sequence[LogicalAxes]
                  ) -> list[tuple[jax.Array | Layered, LogicalAxes, bool]]:
    """Each leaf of an expert dispatch's `parameters` as it reads them (`_entries`), its logical axes, and
    whether it is an expert bank itself (`expert_bank`), which its readers take in their compute dtype: a
    packed bank's planes, whose axes `leaf_axes` states as their matrix's (an FP8 release's fp32 scales'
    `[experts, steps, width]` too), are none, each kept in its storage dtype."""
    return [(leaf, each, expert_bank(each) and not isinstance(entry, formats.PACKED_BANKS))
            for entry, leaves in _entries(parameters, parameter_axes) for leaf, each in leaves]


def expert_banks(parameters, parameter_axes: Sequence[LogicalAxes]) -> list[_Entry]:
    """The expert banks among an expert dispatch's `parameters`, each once (`_entries`): a leaf of
    `expert_bank`'s axes (a `Layered` read's its stack's), or a packed bank, its planes together."""
    return [entry for entry, leaves in _entries(parameters, parameter_axes)
            if isinstance(entry, formats.PACKED_BANKS) or expert_bank(leaves[0][1])]


def _read_parameters[Parameters](parameters: Parameters, held, parameter_axes: Sequence[LogicalAxes],
                                  output_dtype: Dtype, own: int | None, axes: tuple[str, ...]) -> Parameters:
    """`parameters` as a device of a dispatch's map over the `axes` its experts split over reads them, placed
    there as `held` (`_parameter_specs`): each leaf by `_read_parameter`, a bank in the dispatch's compute
    dtype, a packed bank's planes each in its own (`expert_leaves`), an expert's own at the device's `own`
    experts where it holds some (an exchange's, or a global dispatch's over rows every device holds,
    `own_experts.OwnExperts`)."""
    specs = jax.tree.leaves(held, is_leaf=lambda entry: isinstance(entry, (P, Layered)))
    leaves = expert_leaves(parameters, parameter_axes)
    read = [_read_parameter(leaf, spec, output_dtype if bank else None,
                            own if own is not None and over_experts(each) else None, axes)
            for (leaf, each, bank), spec in zip(leaves, specs, strict=True)]
    return jax.tree.unflatten(jax.tree.structure(parameters, is_leaf=_layered), read)


def _own_read(spec: P, own_experts: int | None, axes: tuple[str, ...]
              ) -> tuple[P, tuple[jax.Array, int] | None]:
    """`spec` past an exchange's `axes`, which gather none of this device's experts, and where its copy is
    held whole over the axes past those it splits (`own_split`) this device's experts among its shard's, their
    first and their count; `spec` and None for a parameter of no expert's own (`own_experts` None)."""
    if own_experts is None:
        return spec, None
    split = own_split(spec, axes)
    assert split is not None, "`dew.nn.moe`'s exchange refuses a placement of no device's own experts"
    whole = axes[len(split):]
    return (kept_axes(spec, lambda axis: axis not in axes),
            (jax.lax.axis_index(whole) * own_experts, own_experts) if whole else None)


def _gathered(parameter: jax.Array, spec: P, held: tuple[jax.Array, int] | None, dtype: Dtype | None):
    """`parameter` read at this device's experts where `held` names them (`_own_read`), gathered whole along
    each axis `spec` splits, in `dtype` where given (`sharding.gathered_whole`)."""
    if held is not None:
        parameter = jax.lax.dynamic_slice_in_dim(parameter, *held)
    return gathered_whole(parameter, spec, dtype)


def _read_wide[Parameters](parameters: Parameters, *, deferred: bool = False,
                           accepts_wide: bool = False
                           ) -> tuple[list, list, Callable[[list, list], Parameters]]:
    """`parameters` as each round of an exchange reads them (`_rounds`): their leaves, each 16-bit matrix's
    value widened once before the rounds (None for any other), and `read(leaves, wide)`, the parameters each
    such matrix read beside its widened value: `copies.WideCopy` when `deferred` and `accepts_wide` (callbacks
    declaring `AcceptsWideCopy`), plain `jax.Array` without a narrow barrier (`compute_read(...,
    barrier=False)`) when `deferred` for array-only callbacks, and `copies.compute_read` on single-round
    exchanges. A bank read in place (`Layered`), a packed one, a served one (stored quantized, its scales as
    it stores them, which a bank set from an adapter's rows quantizes by, row 21833) and any other leaf are
    read as they are."""
    leaves, tree = jax.tree.flatten(
        parameters, is_leaf=lambda value: isinstance(value, (Layered, Annotated, *formats.PACKED_BANKS)))
    wide = [leaf.astype(jnp.float32) if isinstance(leaf, jax.Array) and leaf.dtype.itemsize == 2
            and jnp.issubdtype(leaf.dtype, jnp.floating) else None for leaf in leaves]

    def read(leaves: list, wide: list) -> Parameters:
        return jax.tree.unflatten(tree, [
            leaf if held is None else (
                WideCopy(held, leaf) if deferred and accepts_wide
                else compute_read(held, leaf, barrier=not deferred))
            for leaf, held in zip(leaves, wide, strict=True)
        ])
    return leaves, wide, read


class RetainedAxes(struct.PyTreeNode):
    """Per-leaf exchange axes kept split in place (`owned`) and storage-only state axes (`release`) that
    must be unsharded outside active token reduction axes so `exp` retains its exchange prefix."""

    owned: frozenset[str] = struct.field(pytree_node=False)
    release: frozenset[str] = struct.field(pytree_node=False)


NO_RETAINED = RetainedAxes(frozenset(), frozenset())


def _expert_dim(axes: LogicalAxes | None, *, packed_plane: bool = False) -> int | None:
    """Leading declared `exp` dimension past any leading stacked layer axes, or None."""
    if axes is None:
        return None
    exp_dim = next((index for index, axis in enumerate(axes) if axis is not None), len(axes))
    min_rank = 1 if packed_plane else 2
    return exp_dim if len(axes) - exp_dim >= min_rank and over_experts(axes[exp_dim:]) else None


def _expert_group(path) -> tuple[str, ...]:
    """Dispatch-group key for an `over_experts` parameter: its enclosing `experts` subtree across
    `params`, `FROZEN`, and `QUANTIZATION`, including rooted subtrees such as a distillation teacher."""
    from dew.batch import FROZEN

    from .dense import QUANTIZATION
    from .sharding import parameter_path

    collections = ('params', FROZEN, QUANTIZATION)
    names = parameter_path(path)
    if names and names[0] in collections:
        trimmed = names[1:]
    elif len(names) > 1 and names[1] in collections:
        trimmed = (names[0], *names[2:])
    else:
        trimmed = names
    at = next((index for index in range(len(trimmed) - 1, -1, -1) if trimmed[index] == 'experts'), None)
    return trimmed[:at + 1] if at is not None else trimmed[:-1]


def retained_expert_axes(
    leaves: Sequence[tuple[Sequence, tuple[int, ...], P, bool]],
    mesh: jax.sharding.Mesh | jax.sharding.AbstractMesh,
    gather_axes: Collection[str],
) -> list[RetainedAxes]:
    """Complete-layer exchange axes retained in place (`owned`) and non-exchange storage state axes to
    release (`release`) per `(path, shape, spec, reduced)` leaf when `gather_axes` are active reduction
    axes: mirrors `banks_placed_over`/`own_split` after releasing non-exchange gathered and state axes
    (such as `sequence` folded onto `exp` by `Layout.state_spec`, even on indivisible sequence lengths),
    unifying dense and packed `QUANTIZATION` planes of each mixture across gathering, handoff, and sizing."""
    from dew.mesh import STATE_AXES

    from .expert_routes import exchange_axes, expert_axes
    from .sharding import declared_axes, declared_dispatch

    reduce_set = frozenset(gather_axes)
    state_set = frozenset(axis for axis in STATE_AXES if mesh.shape.get(axis, 1) > 1)
    releasable = reduce_set | state_set
    retained = [NO_RETAINED] * len(leaves)
    groups: dict[tuple[str, ...], list[tuple[int, int, str, tuple[str, ...], frozenset[str]]]] = {}
    for index, (path, shape, spec, _) in enumerate(leaves):
        packed_plane = bool(path and isinstance(path[-1], jax.tree_util.GetAttrKey))
        exp_dim = _expert_dim(declared_axes(path, len(shape)), packed_plane=packed_plane)
        if exp_dim is None:
            continue
        placed = mesh_axes(spec_partitions(spec, len(shape))[exp_dim])
        elsewhere = frozenset(spec_axes(spec)) - frozenset(placed)
        groups.setdefault(_expert_group(path), []).append(
            (index, shape[exp_dim], declared_dispatch(path), placed, elsewhere))
    for members in groups.values():
        counts = {count for _, count, *_ in members}
        dispatches = {dispatch for _, _, dispatch, *_ in members}
        if len(counts) != 1 or len(dispatches) != 1:
            continue
        num_experts, dispatch = next(iter(counts)), next(iter(dispatches))
        exp_axes = expert_axes(num_experts, mesh)
        held = len(exp_axes)
        while held:
            cand = exp_axes[:held]
            if exchange_axes(dispatch, num_experts, cand, mesh) == cand:
                released = releasable - frozenset(cand)
                kept_lens = []
                valid = True
                for _, _, _, placed, elsewhere in members:
                    kept = tuple(a for a in placed if a not in released)
                    whole = cand[len(kept):]
                    if kept != cand[:len(kept)] or (elsewhere - released) & set(whole):
                        valid = False
                        break
                    kept_lens.append(len(kept))
                if valid:
                    if (supported := max(kept_lens, default=0)) == held:
                        break
                    held = supported
                    continue
            held -= 1
        if held:
            cand_set = frozenset(exp_axes[:held])
            for index, _, _, placed, _ in members:
                placed_set = frozenset(placed)
                retained[index] = RetainedAxes(
                    cand_set & placed_set, (placed_set & state_set) - cand_set - reduce_set)
    return retained
