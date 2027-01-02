"""What every serving kind shares, and the engine that serves kinds together.

A serving kind (`Kind`) admits the requests waiting for it within its own bounds, runs them with one
device call a `step`, and settles their futures: `dew.inference.serving.Server` is autoregressive
generation's kind, a slot scheduler over a resident cache, and `dew.inference.scoring.ScoringServer`
scoring's, one forward a batch, which a text-to-image task's walks are served by too
(`TextToImage.scoring`). A kind of block or masked generation joins as one more. Each holds its
weights resident on its mesh (`dew.inference.tasks.resident`), reloads new weights through
`admitted` and `reloaded`, and answers each request through a `Timed` future that `settled`
completes. `Engine` serves kinds from one thread, a bounded step of each busy kind a turn, so none
starves another.
"""

from __future__ import annotations

import contextlib
import contextvars
import functools
import hashlib
import itertools
import logging
import math
import sys
import threading
import time
from collections import defaultdict, deque
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import Future
from typing import NamedTuple, Protocol, runtime_checkable

import jax
import jax.numpy as jnp
import numpy as np
from flax.core import FrozenDict
from jax.sharding import NamedSharding, PartitionSpec

from dew import _cache
from dew._coordination import (
    agreed,
    agreed_values,
    agreeing_apart,
    begun_behind,
    from_every_process,
    participants,
    stop_at_exit,
)
from dew._interrupts import interrupts_held, interrupts_held_but, interrupts_let
from dew._waits import Notice
from dew.batch import Variables
from dew.distributed.held_rows import NO_TABLES, HeldRows, held_past, padded_leaf
from dew.distributed.regions import (
    _placed_here,
    in_order,
    moved,
    on_every_host,
    read_by,
    regions,
    row_region,
    shared,
    size,
    sources,
)
from dew.mesh import whole_along
from dew.nn.backbones.layer_names import Stacked, StoredRow
from dew.nn.coded_rows import fp8_laid_like, fp8_reloaded, whole_fp8_shares
from dew.nn.host_memory import empty_for
from dew.nn.projections import Members
from dew.nn.sharding import drop_leading, leading_row, parameter_path, spec_partitions
from dew.telemetry.records import traceback_text

_log = logging.getLogger(__name__)


class Timed[T](Future[T]):
    """A request's future, with when it was submitted, admitted to a step and finished, in
    `time.perf_counter` seconds; `admitted` and `finished` are None until they happen."""

    def __init__(self) -> None:
        super().__init__()
        self.submitted = time.perf_counter()
        self.admitted: float | None = None
        self.finished: float | None = None

    def add_done_callback[R](self, fn: Callable[[Future[T]], R]) -> None:
        """As `Future.add_done_callback`, an exception `fn` raises logged by its text (`called_back`)."""
        super().add_done_callback(functools.partial(called_back, fn))


def called_back[F: Future, R](callback: Callable[[F], R], future: F) -> None:
    """Call `callback(future)`. An exception it raises is logged by its text and `future`'s name: a record
    that held `future`, as the standard library's of a failed callback does, would keep alive all its
    callers' callbacks hold, a server and its cache among them, wherever a handler keeps records."""
    try:
        callback(future)
    except Exception as error:
        _log.error("a callback of %s raised\n%s", repr(future), traceback_text(error))


def settled[T](future: Future[T], outcome: T | BaseException) -> None:
    """Complete `future` with `outcome`, a result or an error, unless its caller cancelled it first.

    A future its owner claimed (`set_running_or_notify_cancel`) can no
    longer be cancelled; one still pending is claimed here.
    """
    if not future.running() and not future.set_running_or_notify_cancel():
        return
    if isinstance(outcome, BaseException):
        future.set_exception(outcome)
    else:
        future.set_result(outcome)


def _thawed(tree: Variables) -> Variables:
    """`tree` with each frozen mapping a plain one, every other node, its static fields among them, as it
    is (`checked`)."""
    def thawed(node):
        if isinstance(node, FrozenDict):
            return {key: _thawed(value) for key, value in node.items()}
        return node

    return jax.tree.map(thawed, tree, is_leaf=lambda node: isinstance(node, FrozenDict))


def checked(variables: Variables, served: Variables, tables: HeldRows = NO_TABLES) -> Variables:
    """`variables`, each leaf as given, once the entire tree is checked against `served`: its nodes and static
    fields (a packed matrix's form) the served tree's, frozen and plain mappings alike, and each leaf the
    served one's shape, a host table the server holds (`tables`, row 19475) at its own rows whatever rows it
    is handed in (its own, or a trainer's placement's padding of them, whose rows past its own are zeros),
    and a dtype it casts to (a float to a float). A leaf placed as it is cast is written once (`reloaded`),
    no cast of it formed first, a table padded or cut to the served rows as it is placed. An FP8 release's
    matrix laid for its devices on either side is checked by the shapes it has as it lies whole, read off its
    statics, no plane of it moved or traced before every process agrees on the reload (`admitted`, row
    21774), however its planes are held (a run's row read only as it is read, row 21773)."""
    whole = whole_fp8_shares(variables, shapes=True)
    served = whole_fp8_shares(served, shapes=True)
    if jax.tree.structure(_thawed(whole)) != jax.tree.structure(_thawed(served)):
        raise ValueError("reloaded variables must have the served tree's nodes, their static fields (a "
                         "packed matrix's form) among them")
    for new, shaped, (path, old) in zip(jax.tree.leaves(variables), jax.tree.leaves(whole),
                                        jax.tree_util.tree_flatten_with_path(served)[0], strict=True):
        names = tuple(parameter_path(path))
        own = tables.own_shape(names, np.shape(shaped))
        for kind in _dtypes(new):
            if own != tables.own_shape(names, old.shape) or (kind != old.dtype and not (
                    jnp.issubdtype(kind, jnp.floating) and jnp.issubdtype(old.dtype, jnp.floating))):
                raise ValueError(f"a reloaded leaf is {kind}{list(np.shape(new))}, "
                                 f"the served leaf {old.dtype}{list(old.shape)}")
    return variables


def _dtypes(leaf) -> set[np.dtype]:
    """The dtypes `leaf` holds, a bank's not yet stacked (`Stacked`) its every row's."""
    if isinstance(leaf, Stacked):
        return {kind for row in leaf.rows for kind in _dtypes(row)}
    return {jnp.dtype(leaf.dtype) if isinstance(leaf, StoredRow) else jnp.result_type(leaf)}


def _lying(leaf, own: tuple[int, ...]
           ) -> Iterator[tuple[jax.Array | np.ndarray, tuple[int, ...], tuple[int, ...]]]:
    """Each array `leaf`, whose own shape is `own`, lies in, and that array's own shape: a bank's not yet
    stacked (`Stacked`) its rows', and a row's not yet cut (`StoredRow`) its bank."""
    if isinstance(leaf, Stacked):
        for row in leaf.rows:
            yield from _lying(row, own[len(leaf.leading):])
    elif isinstance(leaf, StoredRow):
        yield leaf.bank, (*np.shape(leaf.bank)[:len(leaf.index)], *own), leaf.index
    else:
        yield leaf, own, ()


class _Reload(NamedTuple):
    """The moves in one reload, each bank occurrence identified by all participants together."""

    pooled: bool
    banks: Iterator[tuple[int, ...]] | None
    spread: Iterator[bool] | None


def admitted(lay: Callable[[], Variables], *, pooled: bool) -> Variables:
    """What `lay` makes of the weights a reload is handed, laid out and checked, before any leaf moves: the
    one preflight of a text server's reload and a scoring one's. This process's devices hold a part of every
    array (`_reachable`), a server's of one process among several too. Of a server over several (`pooled`)
    each lays its own out and says where they lie (`_places`), all in one agreement, so what one refuses every
    one does, on the weights it served: the moves are programs and gathers every process enters, which one
    that stopped alone would leave its peers waiting in."""
    if not pooled:
        return _reachable(lay(), pooled=False)
    incoming, places = agreed_values("the reloaded weights' parts", lambda: _reachable(lay(), pooled=True),
                                    _places)
    if any(place != places[0] for place in places):
        raise ValueError("the processes of a server reload one snapshot together, and these were handed "
                         "weights that differ in dtype, row selection or the devices they lie on")
    return incoming


def _reachable(variables: Variables, *, pooled: bool) -> Variables:
    """Each participant needs a shard and together they need every distinct shard.
    A trainer's other replicas need not join a serving mesh's reload."""
    ranks = participants() if pooled else (jax.process_index(),)
    for leaf in jax.tree.leaves(variables):
        for array, _, index in _lying(leaf, np.shape(leaf)):
            if not isinstance(array, jax.Array) or array.is_fully_addressable:
                continue
            if not array.sharding.addressable_devices:
                raise ValueError("every process of a server takes part in its reload, and this one's devices "
                                 f"hold no part of a weight of {list(array.shape)} it is handed")
            sources(array.sharding, array.shape, ranks, row_region(index))
    return variables


def _places(variables: Variables) -> str:
    """A digest of what the moves of `variables` are chosen by, alike on every process that is handed the same
    ones: each array's shape, dtype and whether it is the host's or committed to its devices, and those over
    several processes' devices their placement and the devices' order (a process's own are its to name)."""
    def lies(array) -> tuple:
        if isinstance(array, Stacked):
            return "stack", array.leading, tuple(map(lies, array.rows))
        if isinstance(array, StoredRow):
            return "row", array.index, lies(array.bank)
        if not isinstance(array, jax.Array):
            return np.shape(array), str(np.result_type(array))
        spread = () if array.is_fully_addressable else (
            str(array.sharding), [device.id for device in in_order(array.sharding)])
        return array.shape, str(array.dtype), array.committed, *spread

    said = [lies(leaf) for leaf in jax.tree.leaves(variables)]
    return hashlib.sha256(repr(said).encode()).hexdigest()


def zero_padded(variables: Variables, served: Variables, tables: HeldRows) -> Variables:
    """`variables` (`checked`), once each host table among them handed at rows past its own (a placement's
    padding of them, the served one's among them) is found to hold zeros there (`held_past`), else refused
    (row 19596: one handed at the served rows went unread): read where they lie, each process its own shards,
    so its server calls it where its processes agree (`admitted`). An FP8 release's matrix laid on either
    side is compared by its shapes as it lies whole (`checked`)."""
    whole = whole_fp8_shares(served, shapes=True)
    for new, shaped, (path, old) in zip(jax.tree.leaves(variables),
                                        jax.tree.leaves(whole_fp8_shares(variables, shapes=True)),
                                        jax.tree_util.tree_flatten_with_path(whole)[0], strict=True):
        own = tables.own_shape(tuple(parameter_path(path)), old.shape)
        if np.shape(shaped) == own:
            continue
        # Each bank once, however many of its rows are read.
        lying = {}
        for array, its, index in _lying(new, own):
            lying.setdefault((id(array), its), (array, set()))[1].add(index)
        if any(held_past(array, its, rows=rows) for (_, its), (array, rows) in lying.items()):
            raise ValueError(f"a reloaded table of {list(np.shape(new))} holds values past its own rows "
                             f"{list(own)}, which a placement's padding holds zero")
    return variables


def _outside(leaf) -> bool:
    """Whether an operation on the source itself would involve ranks outside this reload."""
    return (isinstance(leaf, jax.Array) and not leaf.is_fully_addressable
            and any(d.process_index not in participants() for d in leaf.sharding.device_set))


def _local_copy(leaf, pooled: bool, index: tuple[int, ...] = ()):
    """One complete copy per participant when each server has its own local destination.
    All ranks target the same mesh before choosing their own shard."""
    if not isinstance(leaf, jax.Array) or leaf.is_fully_addressable:
        return leading_row(leaf, index)
    if leaf.is_fully_replicated:
        return leading_row(leaf.addressable_data(0), index)
    if pooled:
        devices = {}
        for device in in_order(leaf.sharding):
            devices.setdefault(device.process_index, device)
        mesh = jax.sharding.Mesh(np.asarray([devices[rank] for rank in participants()]), ("replica",))
        target = NamedSharding(mesh, PartitionSpec(), memory_kind=leaf.sharding.memory_kind)
        with jax.set_mesh(None):
            return _placed_here(leaf, target, borrowed=True, local=False, index=index,
                                phase="replicating local server weights").addressable_data(0)
    # A single server already has the complete grid of shards. Give its
    # programs that grid alone so compilation cannot rendezvous with a peer.
    lies = regions(leaf.sharding, leaf.shape)
    leading = row_region(index)
    owners = {bounds[len(index):]: shard for shard in leaf.addressable_shards
              if size(shared(leading, (bounds := lies[shard.device])[:len(index)]))}
    ordered = [owners[region] for region in sorted(owners)]
    counts = tuple(len({region[axis] for region in owners}) for axis in range(leaf.ndim - len(index)))
    names = tuple(f"part_{axis}" for axis in range(len(counts)))
    mesh = jax.sharding.Mesh(np.array([part.device for part in ordered]).reshape(counts), names)
    local = NamedSharding(mesh, PartitionSpec(*names), memory_kind=leaf.sharding.memory_kind)
    if index:
        with jax.set_mesh(None):
            return _placed_here(leaf, local, borrowed=True, local=True, index=index,
                                phase="selecting local server rows")
    return jax.make_array_from_single_device_arrays(leaf.shape, local, [part.data for part in ordered])


def _spread(arrays: Sequence[jax.Array]) -> bool:
    """Whether a program on the source devices alone cannot read all the operands."""
    return (len({read_by(leaf.sharding) for leaf in arrays if leaf.committed}) > 1
            or any(map(_outside, arrays)))


def _selected(bank, index: tuple[int, ...], *, pooled: bool):
    """Read together on the bank's mesh if it participates in full. A strict submesh
    exchanges just the selected row, leaving other ranks out of both compile and execution."""
    if pooled and not _outside(bank):
        return leading_row(bank, index)
    return _local_copy(bank, pooled, index)


def _placed(new, old, borrowed: bool, *, reload: _Reload):
    """Cast and take ownership in one write: a cast written straight into its placement (`_cast_into`) where
    the leaf lies on its devices (or on none it is committed to), else cast where it lies and moved across the
    device sets in the served dtype; a leaf of the served dtype copied there or, borrowed and placed so
    already, left where it is. A leaf not made yet (`_formed`) is made in that write where all it is made of
    lies so, else in the served dtype where that lies, on the host where some of it does; where its parts lie
    so that no one program reads them all (`read_by`), each comes to the served leaf's devices first
    (`_beside`), or to the host where that names none. A CPU placement may alias its host buffer."""
    target = old.sharding if isinstance(old, jax.Array | jax.ShapeDtypeStruct) else None
    independent = target is None or target.is_fully_addressable
    if isinstance(new, (Members, Stacked, StoredRow)):
        held: list[jax.Array | np.ndarray] = []
        making, dtype = _formed(new, held, {}, reload=reload), jnp.dtype(old.dtype)
        if independent:
            held = [_local_copy(leaf, reload.pooled) for leaf in held]
        arrays = [leaf for leaf in held if isinstance(leaf, jax.Array)]
        spread = _spread(arrays) if reload.spread is None else next(reload.spread)
        if len(arrays) == len(held) and spread and target is not None:
            # Every part, one on the served leaf's devices already among them: its mesh may be another's.
            row, leading = old.shape[making.leading:], {part.array: part.leading for part in making.parts}
            whole = drop_leading(target, making.leading) if isinstance(target, NamedSharding) else target
            arrays = [_beside(leaf, leading[at], row, whole, dtype) for at, leaf in enumerate(arrays)]
        if len(arrays) < len(held) or (spread and target is None):
            parts = [_local_copy(leaf, reload.pooled) if _outside(leaf) else leaf for leaf in held]
            made = _made_on_host(on_every_host(parts, phase="reloaded weights"), making, dtype)
            written = _placed(made, old, borrowed=True, reload=reload)
        elif making.shape != tuple(old.shape) or any(_apart(leaf, target) for leaf in arrays):
            written = _placed(_cast_into(dtype, None, making)(*arrays), old, borrowed=True, reload=reload)
        else:
            written = _cast_into(dtype, target, making)(*arrays)
        # Waited for, so what one leaf was made of on its way is gone before the next one's is made.
        return jax.block_until_ready(written)
    if independent:
        new = _local_copy(new, reload.pooled)
    if np.shape(new) != tuple(old.shape):
        # A host table at its own rows or another placement's, which the served one holds padded or cut
        # (`checked`), made on its placement in the served dtype, a shard at a time from wherever it lies,
        # the server's own (row 19475).
        new, borrowed = padded_leaf(new, tuple(old.shape), target, old.dtype, present=True), True
    if not isinstance(new, jax.Array):
        host = np.array(new, dtype=old.dtype, copy=None if borrowed else True)
        if target is None or target.is_fully_addressable:
            return jax.device_put(host, target)
        from dew.distributed.host import put

        return put(host, target)
    if _apart(new, target):
        # Across device sets, or orders of one: the leaf moves in the served dtype, cast where it lies.
        assert isinstance(target, jax.sharding.Sharding), "a leaf lies apart from a placement it names"
        return _moved(new, target, old.dtype, borrowed=borrowed)
    if new.dtype == old.dtype:
        return jax.device_put(new, target, may_alias=None if borrowed else False)
    return _cast_into(jnp.dtype(old.dtype), target)(new)


def _moved(leaf: jax.Array, target: jax.sharding.Sharding, dtype, *, borrowed: bool = True) -> jax.Array:
    """Cast before moving, shard by shard when some source ranks do not participate in this call."""
    if leaf.dtype != dtype:
        if _outside(leaf):
            with jax.set_mesh(None):
                parts = [_cast_into(jnp.dtype(dtype), part.data.sharding)(part.data)
                         for part in leaf.addressable_shards]
                leaf = jax.make_array_from_single_device_arrays(leaf.shape, leaf.sharding, parts)
        else:
            leaf = leaf.astype(dtype)
        borrowed = True
    return moved(leaf, target, phase="reloaded weights", borrowed=borrowed, present=True)


def _apart(leaf: jax.Array, target: jax.sharding.Sharding | None) -> bool:
    """Whether `leaf` is committed to other devices than `target`'s, or to the same ones in another order (a
    trainer's mesh of another shape), which no one program reads and writes."""
    return target is not None and leaf.committed and in_order(leaf.sharding) != in_order(target)


def _beside(leaf: jax.Array, leading: int, row: tuple[int, ...], target: jax.sharding.Sharding,
            dtype: np.dtype) -> jax.Array:
    """`leaf`, one row of a served leaf or a bank of them past its `leading` axes, cast to `dtype` where it
    lies and moved onto the devices the served leaf's rows, each of shape `row`, lie on by `target`: split as
    they are along each axis it is as long on, and whole along any other (a packed leaf's member, a table's
    other padding), in the memory `target` names, a host table's the host's."""
    if isinstance(target, NamedSharding):
        split = (*spec_partitions(target.spec), *(None,) * len(row))
        target = NamedSharding(target.mesh, PartitionSpec(*(None,) * leading, *(
            axes if size == whole else None
            for axes, size, whole in zip(split, leaf.shape[leading:], row, strict=False))),
            memory_kind=target.memory_kind)
    return _moved(leaf, target, dtype)


class _Part(NamedTuple):
    """What an array gives a leaf made of several (`_Making`): one row of it, or a run of a bank's."""

    array: int
    """Which of the arrays the leaf is made of."""
    leading: int
    """How many of its axes count its rows; 0 for an array that is one row."""
    rows: tuple[int, int]
    """The run of them it gives, counted over those axes."""
    at: int
    """The first of the leaf's rows it fills."""
    offset: int = 0
    """Where it begins on the leaf's last axis."""

    def piece[A: (jax.Array, np.ndarray)](self, array: A) -> A:
        """Its rows of `array`, `[rows, ...]`."""
        if not self.leading:
            return array[None]
        rows = array.reshape(-1, *array.shape[self.leading:])
        return rows if self.rows == (0, len(rows)) else rows[slice(*self.rows)]

    def starts(self, ndim: int) -> tuple[int, ...]:
        """Where its piece begins along each axis of the leaf's rows."""
        starts = [0] * ndim
        starts[-1] = self.offset
        starts[0] += self.at
        return tuple(starts)


class _Making(NamedTuple):
    """How a leaf is made of the arrays a program takes (`_made`)."""

    shape: tuple[int, ...] = ()
    leading: int = 0
    """How many of its axes count its rows; 0 for a leaf that is one."""
    parts: tuple[_Part, ...] = ()
    """What fills it; none for the leaf that is the one array taken."""

    @property
    def rows(self) -> tuple[int, ...]:
        """Its shape, its rows counted on one axis."""
        return (math.prod(self.shape[:self.leading]), *self.shape[self.leading:])


_ITSELF = _Making()


def _formed(leaf, held: list[jax.Array | np.ndarray], positions: dict[tuple[int, ...], int], *,
            reload: _Reload) -> _Making:
    """How a leaf not made yet is made, the arrays it is made of added to `held`: a packed leaf of its members
    side by side on the last axis (`Members`), a bank of its rows (`Stacked`), those that follow one another
    in another bank too (`StoredRow`) read as the run they are. A row of a bank alone is cut out here, so one
    program makes every layer's."""
    if isinstance(leaf, Members):
        makings = [_formed(each, held, positions, reload=reload) for each in leaf.leaves]
        offset, sides = 0, []
        for making in makings:
            sides += [part._replace(offset=offset) for part in making.parts]
            offset += making.shape[-1]
        return makings[0]._replace(shape=(*makings[0].shape[:-1], offset), parts=tuple(sides))
    if isinstance(leaf, StoredRow):
        # Only the selected row crosses the pool, even when the source includes absent ranks.
        leaf = _selected(leaf.bank, leaf.index, pooled=reload.pooled)
    if not isinstance(leaf, Stacked):
        held.append(leaf)
        return _Making(tuple(np.shape(held[-1])), parts=(_Part(len(held) - 1, 0, (0, 1), 0),))
    # A partial view of a distributed bank can have complete coverage here even when the
    # entire bank does not. Reuse a full bank in one move only if every row is needed.
    rows = []
    selected: dict[tuple[int, ...], set[tuple[int, ...]]] = {}
    for row in leaf.rows:
        bank, index = (row.bank, row.index) if isinstance(row, StoredRow) else (row, ())
        name = (id(bank),) if reload.banks is None else next(reload.banks)
        rows.append((name, bank, index))
        if index and isinstance(bank, jax.Array) and not bank.is_fully_addressable:
            selected.setdefault(name, set()).add(index)
    parts: list[_Part] = []
    for at, (name, bank, index) in enumerate(rows):
        if name in selected and len(selected[name]) < math.prod(bank.shape[:len(index)]):
            name = (*name, *index)
            if name not in positions:
                bank = _selected(bank, index, pooled=reload.pooled)
            index = ()
        array = positions.setdefault(name, len(held))
        first = int(np.ravel_multi_index(index, np.shape(bank)[:len(index)])) if index else 0
        last = parts[-1] if parts else None
        if index and last is not None and last.array == array and last.rows[1] == first:
            parts[-1] = last._replace(rows=(last.rows[0], first + 1))
            continue
        if array == len(held):
            held.append(bank)
        parts.append(_Part(array, len(index), (first, first + 1), at))
    return _Making(leaf.shape, len(leaf.leading), tuple(parts))


def _made(arrays: Sequence[jax.Array], making: _Making, dtype: np.dtype) -> jax.Array:
    """The leaf `making` states of `arrays`, each value cast to `dtype` as it is read, so no integer row is
    promoted into a bank of floats, and written where it lands. XLA held a bank's rows stacked, and its
    members joined, beside it (1.3 times a 64-layer bank's bytes, none written so), and gathered a bank split
    over a trainer's stages once a row read of it (16 times its bytes), so a run of its rows is made whole and
    written once."""
    if not making.parts:
        (array,) = arrays
        return array.astype(dtype)
    sources, made = [array.astype(dtype) for array in arrays], None
    for place, leading in {part.array: part.leading for part in making.parts}.items():
        for axis in range(leading):
            sources[place] = whole_along(sources[place], axis)
    for part in making.parts:
        piece = part.piece(sources[part.array])
        if piece.shape == making.rows:
            return piece.reshape(making.shape)
        if made is None:
            made = empty_for(jax.typeof(piece).update(shape=making.rows))
        made = jax.lax.dynamic_update_slice(made, piece, part.starts(piece.ndim))
    assert made is not None
    return made.reshape(making.shape)


def _made_on_host(arrays: Sequence[np.ndarray], making: _Making, dtype: np.dtype) -> np.ndarray:
    """`_made`'s leaf on the host."""
    made = np.zeros(making.rows, dtype)
    for part in making.parts:
        piece = part.piece(arrays[part.array])
        made[tuple(slice(start, start + size) for start, size in zip(
            part.starts(piece.ndim), piece.shape, strict=True))] = piece.astype(dtype)
    return made.reshape(making.shape)


@functools.cache
def _cast_into(dtype: np.dtype, placement: jax.sharding.Sharding | None,
               making: _Making = _ITSELF) -> Callable:
    """A leaf made of a call's arrays as `making` states (`_made`), one array's own values by default, in
    `dtype`, in one program whose output lies on `placement`: the values written once, where the served leaf
    lies, compiled through Dew's compile point."""
    from dew.nn.kernels import options

    return options.answering(functools.partial(_cast, making=making, dtype=dtype), out_shardings=placement)


def _cast(*arrays: jax.Array, making: _Making, dtype: np.dtype) -> jax.Array:
    """`_cast_into`'s program."""
    return _made(arrays, making, dtype)


def reloaded(incoming: Variables, served: Variables, *, borrowed: bool = False,
             pooled: bool = False) -> Variables:
    """Place a packed tree after its original layers were checked (`checked`), each leaf cast as it is
    written, once. A bank can be shared across rows only where every participant sees the same
    bank at those positions. Exchange the indices once in packed order: an alias specific to one
    rank cannot change how many exchanges it enters, or prevent sharing in other banks. An FP8 release's
    matrix laid alike on both sides is placed plane for plane as it lies, and any other whole, then laid as
    the served one lies (`coded_rows.fp8_reloaded`, `fp8_laid_like`), so every program compiled over the
    served tree reads the reloaded one (row 21771), its planes on the participants' devices first where the
    snapshot lies on others' too (`_local_copy`, row 21824), a run's row cut out of its bank there
    (`_selected`, row 21847)."""
    def held(plane: jax.Array | np.ndarray | StoredRow) -> jax.Array | np.ndarray:
        if isinstance(plane, StoredRow):
            return _selected(plane.bank, plane.index, pooled=pooled)
        return _local_copy(plane, pooled) if _outside(plane) else plane

    incoming, targets = fp8_reloaded(incoming, served, held=held)
    leaves, structure = jax.tree.flatten(targets)
    incoming_leaves = jax.tree.leaves(incoming)
    banks = spread = None
    if pooled:
        seen: dict[int, int] = {}
        aliases, routes = [], []
        for leaf, old in zip(incoming_leaves, leaves, strict=True):
            if not isinstance(leaf, Members | Stacked | StoredRow):
                continue
            arrays = []
            for part in leaf.leaves if isinstance(leaf, Members) else (leaf,):
                for array, _, _ in _lying(part, np.shape(part)):
                    if isinstance(part, Stacked):
                        aliases.append(seen.setdefault(id(array), len(seen)))
                    if isinstance(array, jax.Array):
                        arrays.append(array)
            # One participant may have two local devices where a peer has both operands on
            # one. They still have to enter the same distributed assembly, including its compile.
            routes.append(_spread(arrays) or any(_apart(array, getattr(old, "sharding", None))
                                                   for array in arrays))
        if routes:
            identities, decisions = zip(*from_every_process((aliases, routes)), strict=True)
            banks = zip(*identities, strict=True)
            spread = map(any, zip(*decisions, strict=True))
    reload = _Reload(pooled, banks, spread)
    return fp8_laid_like(structure.unflatten([_placed(new, old, borrowed, reload=reload) for new, old in
                                              zip(incoming_leaves, leaves, strict=True)]), served)


TURN = 1e-5
"""Seconds a thread that serves waits for Python's lock while programs compile behind it (`_yielding`), in
place of the interpreter's own 5 ms (`sys.getswitchinterval`). Beside a thread that never waits, 64 rows on an
H100 took 4.2 to 5.7 ms a step by it, 5.6 to 7.8 by a tenth of a millisecond and 78 to 113 by the
interpreter's own, against 3.6 alone."""

_compiling_behind: list[float] = []
"""The interpreter's own switch interval, once for each compile behind a server's steps now running."""
_turns = threading.Lock()


@contextlib.contextmanager
def _yielding() -> Iterator[None]:
    """Within it a thread that waits for Python's lock is given it within `TURN`. A trace is Python that never
    waits, and a step gives the lock up at each call of the device's and each read of it: at the
    interpreter's own interval the step waited up to 5 ms at every one of them while a program traced behind
    it, the device idle."""
    with _turns:
        _compiling_behind.append(_compiling_behind[0] if _compiling_behind else sys.getswitchinterval())
        sys.setswitchinterval(min(TURN, _compiling_behind[0]))
    try:
        yield
    finally:
        with _turns:
            own = _compiling_behind.pop()
            if not _compiling_behind:
                sys.setswitchinterval(own)


def compiled_behind[T](context: Callable[[], contextlib.AbstractContextManager], compiling: Callable[[], T],
                       *, name: str, stream: str | None = None, collective: bool = False
                       ) -> tuple[threading.Thread, Future[T]]:
    """Run `compiling`, a server's compile of programs its steps do not wait for, on a thread `name`d so, in
    the caller's context, its trace-affecting states and logical axes among it
    (`_cache.carried`, as a startup task's, `dew.training.startup.Startup.beside`), and in the server's own
    (`context`), so a program it compiles behind is the one a step traces; its compiles take their slots
    after any a step waits on, until one waits on their outcome (`compiling.Behind`), and its Python yields
    to the thread that serves (`_yielding`). As on the foreground
    path the work owns its compilation batch, so it can measure it and try smaller shapes before returning.
    Over several processes it agrees in `stream` where one is named (`agreeing_apart`), as the server's steps
    agree beside it; every process starts a stream's work alike, and work that fails on one fails on each
    (`agreed`), so none serves by what its peers lack. The process's exit waits for work still running
    (`begun_behind`), as for any program's compile begun beside its caller (`begun.compiling`). The thread
    and the future its outcome settles."""
    from dew.nn.kernels.admission import Admission, Behind, admitting_behind, behind

    settled_by: Behind[T] = Behind()
    admission = (Admission(force_collective=collective, order_key=(1, stream or name))
                 if (collective or stream is not None) else None)
    carried, enter = contextvars.copy_context(), _cache.carried()

    def said() -> None:
        _log.warning("the process waits to exit for programs a server compiles beside its steps (%s)", name)

    def compiled() -> None:
        try:
            with (contextlib.nullcontext() if admission is None else admitting_behind(admission),
                  _yielding(),
                  contextlib.nullcontext() if stream is None else agreeing_apart(stream)):
                if stream is None:
                    with enter(), context(), behind(settled_by):
                        outcome = compiling()
                else:
                    # Establish stream agreement on worker setup before any rank enters `compiling()` so a
                    # one-rank context failure aborts peers cleanly instead of hanging in admission votes.
                    with contextlib.ExitStack() as stack:
                        def setup() -> None:
                            stack.enter_context(enter())
                            stack.enter_context(context())
                            stack.enter_context(behind(settled_by))

                        agreed(f"entering {name}", setup)
                        outcome = agreed(f"the work of {name}", compiling)
        except BaseException as failure:
            settled_by.set_exception(failure)
        else:
            settled_by.set_result(outcome)

    thread = begun_behind(functools.partial(carried.run, compiled), name=name, waiting=said)
    if admission is not None:
        # Wait only for the worker's staged collective SlotTicket handoff (or early finish/failure), not
        # for XLA compilation to finish, so pooled call_ahead and lazy scoring overlap when slots and RAM
        # fit while preserving rank-agreed admission order.
        admission.ready.ended()
    return thread, settled_by


_STREAMS: defaultdict[tuple[str, tuple[int, ...]], Iterator[int]] = defaultdict(itertools.count)
"""The servers made over several processes, by the work they compile behind their steps, each made on every
one, so its number is the same on each: what names its stream of agreements (`stream_behind`)."""


def stream_behind(name: str, processes: tuple[int, ...]) -> str | None:
    """The stream of its own the work `name`d of a server made over `processes` agrees in as it compiles
    behind the server's steps (`compiled_behind`); None over one process, which agrees nothing."""
    return f"{name}/{next(_STREAMS[name, processes])}" if len(processes) > 1 else None


class Waiting[T]:
    """A kind's waiting requests, oldest first, and the failure that stopped it: a submission appends
    unless the kind failed, and a failure sweeps what waits, under one lock, so no request queues past
    the sweep unsettled. A step takes from the left while a submission appends on the right, so a
    submitting thread never waits for a step (a deque's append and popleft are atomic)."""

    def __init__(self, stopped: str) -> None:
        self.queue: deque[T] = deque()
        self.failure: BaseException | None = None
        self._stopped = stopped
        self._lock = threading.Lock()

    def append(self, request: T) -> None:
        """Queue `request`; refused once the kind failed."""
        with interrupts_held(), self._lock:
            self.check()
            self.queue.append(request)

    def returned(self, request: T) -> None:
        """Queue `request` first, under the lock a submission appends under: one a step took and gave back (a
        row a full pool preempted, `dew.inference.Server`), older than every request waiting."""
        with interrupts_held(), self._lock:
            self.queue.appendleft(request)

    def check(self) -> None:
        """Refuse a submission or a step once the kind failed, naming the failure."""
        if self.failure is not None:
            raise RuntimeError(self._stopped) from self.failure

    def withdrawn(self, named: Callable[[T], bool]) -> list[T]:
        """Take every waiting request `named` gives, under the lock a submission appends under: the requests a
        withdrawal retires before they seat (`dew.inference.Server.cancel`)."""
        with interrupts_held(), self._lock:
            taken = [request for request in self.queue if named(request)]
            if taken:
                kept = [request for request in self.queue if not named(request)]
                self.queue.clear()
                self.queue.extend(kept)
        return taken

    def failed(self, failure: BaseException, *held: T) -> list[T]:
        """Record `failure` and return every request it settles, `held` (those a step took) and those
        waiting, each once, the queue left empty."""
        with interrupts_held(), self._lock:
            self.failure = failure
            # Each once by identity: a request taken into a step may wait for the rest of its rows too.
            waiting = list({id(request): request for request in (*held, *self.queue)}.values())
            self.queue.clear()
        return waiting


class Kind(Protocol):
    """One serving kind, as `Engine` drives it."""

    arrived: Callable[[], None]
    """Called after each submission, so an engine waiting for work wakes to it."""

    admitting: Callable[[], contextlib.AbstractContextManager[None]]
    """What a submission queues its request's every row under, whole: an engine's fence, which refuses one
    once the engine closes, so none queues past the turn that saw nothing waiting (`Engine.close`)."""

    pooled: bool
    """Whether its steps span several processes, which step it together (`dew.inference.Server.run`); an
    engine steps a kind of one process, as only that process's submissions wake it."""

    @property
    def busy(self) -> bool:
        """Whether a request waits for, or runs in, a step."""
        ...

    @property
    def awaiting(self) -> bool:
        """Whether a step would find nothing to run until the kind calls `arrived`, though it is `busy`: it
        waits for a file, say. An engine steps its other kinds meanwhile."""
        ...

    def step(self) -> None:
        """One bounded device call: admit what fits, run it, settle what finished."""
        ...

    def fail(self, failure: BaseException) -> None:
        """Stop after `failure`: every waiting and running request settles with it."""
        ...


@runtime_checkable
class Warming(Protocol):
    """A kind that compiles programs behind its steps (`dew.inference.scoring.ScoringServer.from_task`)."""

    def warmed(self) -> None:
        """Wait for them, raising what they failed by."""
        ...


class Engine:
    """Serves `kinds` from one thread of its own between `start` and `close`: each turn, every busy
    kind takes one step, so a kind's long queue never starves another's, but one that has nothing to run
    until it wakes the engine (`Kind.awaiting`); with none to step the thread waits for a submission or
    such a wake; a close with none serving starts one to answer what was queued before it. A
    step that fails stops every kind, each request settled with the failure, as one device's failure is
    every kind's.

    A request's callback runs on the serving thread, inside its kind's step, and may `reload` or
    `close` from there. A program that ends without `close` stops the thread after the step in
    progress (`dew._coordination.stop_at_exit`). A submission queues its request whole under the engine's
    fence (`Kind.admitting`), which `close` shuts and a turn reads what waits under: a request queued
    before the close is answered, and one after it refused, none left between them unsettled."""

    def __init__(self, *kinds: Kind, name: str = "serving-engine") -> None:
        if not kinds:
            raise ValueError("an engine serves one kind or more")
        if any(kind.pooled for kind in kinds):
            raise ValueError("an engine steps kinds of one process; a server whose mesh spans several is "
                             "stepped on each of them together, by its own run")
        self.kinds = kinds
        self.name = name
        self._arrived = Notice()
        # Reentrant, so a request's callback may reload from inside its kind's step.
        self._stepping = threading.RLock()
        """Held for each step and each `reload`, which a kind serializes with its steps."""
        self._closed = False
        self._stopped = False
        # Reentrant, so a request settled as it queues (no rows) may submit again from its callback.
        self._admission = threading.RLock()
        """Held for each submission's queuing, for `close`, and for a turn's look at what waits."""
        self._lifecycle = threading.Lock()
        """Orders a start with a close or a stop, each its state set and the one thread it ends read together,
        and with the thread's own end, which clears what the start set."""
        self._thread: threading.Thread | None = None
        self._withdraw: Callable[[], None] | None = None
        self.failure: BaseException | None = None
        for kind in kinds:
            kind.arrived = self._arrived.set
            kind.admitting = self._admitting

    def start(self) -> None:
        with interrupts_held(), self._lifecycle:
            if self._thread is not None:
                raise RuntimeError("the engine is serving already")
            with self._admission:
                self._closed = False
            self._serving()

    def close(self) -> None:
        """Stop serving once what waits is answered, admitting no request after (`_admitting`): the thread
        serving as it closes, which a start after it leaves serving on its own (row 17494: a start between
        the close's mark and its read of the thread had it wait for the new one, which served on). With none
        serving, one is started, closed from its first turn, to answer what was queued before the close
        (row 17508: a request submitted before the engine's first start, which a close won, was left
        unanswered as the close ended no thread)."""
        with interrupts_held():
            with self._lifecycle:
                with self._admission:
                    self._closed = True
                    waiting = any(kind.busy for kind in self.kinds)
                if self._thread is None and waiting:
                    self._serving()
                thread = self._thread
            self._ended(thread)

    def _serving(self) -> None:
        """Start the serving thread, under `_lifecycle` with none serving: a stop before it halts none of
        its turns."""
        self._stopped = False
        thread = threading.Thread(target=self._serve, name=self.name, daemon=True)
        # A step under way at exit runs to its end inside jaxlib, so exit waits for the thread rather
        # than finalizing under it; the hook is in place before the thread runs a callback that
        # could end it.
        self._withdraw = stop_at_exit(thread, self._halt, timeout=None)
        self._thread = thread
        thread.start()

    @contextlib.contextmanager
    def _admitting(self) -> Iterator[None]:
        """A submission's queuing (`Kind.admitting`), refused once the engine closes."""
        with interrupts_held(), self._admission:
            if self._closed:
                raise RuntimeError(f"{self.name} is closing and admits no request")
            yield

    def stop(self) -> None:
        """Stop serving after the step in progress; what waits is left to its kind's owner: the thread serving
        as it stops, as `close` reads it."""
        with interrupts_held():
            with self._lifecycle:
                self._halt()
                thread = self._thread
            self._ended(thread)

    def reload(self, reloading: Callable[[], None]) -> None:
        """Run `reloading`, a kind's reload, between two steps, an interrupt let in as it runs."""
        with interrupts_held_but() as let, self._stepping:
            let(reloading)

    def _halt(self) -> None:
        self._stopped = True
        self._arrived.set()

    def _ended(self, thread: threading.Thread | None) -> None:
        """Wake `thread`, the one a close or a stop ended, and wait for it to end, unless this is the thread,
        whose own callback closed it: it ends once its turn returns, and its end clears what its start set
        (`_left`). An interrupt is let in as it waits alone, the thread told by then, so one leaves the engine
        closing, never closed to its callers and serving on."""
        self._arrived.set()
        if thread is not None and thread is not threading.current_thread():
            interrupts_let(thread.join)

    def _left(self) -> None:
        """The thread's last act: the exit hook withdrawn and the engine free to start again, so
        nothing keeps it or its kinds' weights alive past its end."""
        with self._lifecycle:
            withdraw, self._withdraw, self._thread = self._withdraw, None, None
        if withdraw is not None:
            withdraw()

    def _serve(self) -> None:
        try:
            while True:
                # Cleared before the look, so a submission after it wakes the wait; and closing is
                # read before it, so a request that waits once closing is seen is seen too.
                self._arrived.clear()
                # Under the fence: a request queued after this look is refused, so closing with none
                # waiting leaves none unanswered.
                with self._admission:
                    closed = self._closed
                    busy = [kind for kind in self.kinds if kind.busy]
                for kind in busy:
                    with self._stepping:
                        # Read under the lock: a stop while a reload held it ends the turn here.
                        if self._stopped:
                            return
                        if not kind.awaiting:
                            kind.step()
                if self._stopped:
                    return
                if closed and not busy:
                    return
                # One that stopped awaiting since woke the engine, so the wait returns at once.
                if all(kind.awaiting for kind in busy):
                    self._arrived.wait()
        except BaseException as failure:
            self._failed(failure)
        finally:
            if not self._stopped:
                self._drained()
            self._left()

    def _failed(self, failure: BaseException) -> None:
        """Stop every kind for `failure`, each request told why: one device serves them all."""
        self.failure = failure
        for kind in self.kinds:
            kind.fail(failure)

    def _drained(self) -> None:
        """End what every kind compiles behind its steps, after a close's last step or a failed one: a
        compile's failure is the engine's where none came before it, and a note on the one that did."""
        for kind in self.kinds:
            if not isinstance(kind, Warming):
                continue
            try:
                kind.warmed()
            except BaseException as unmade:
                if self.failure is None:
                    self._failed(unmade)
                elif unmade is not self.failure:
                    self.failure.add_note(f"{type(kind).__name__} did not compile its programs: {unmade!r}")
