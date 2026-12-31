"""The trees a checkpoint step holds, walked as Dew's state declares them (`dew.state`): where a run's
state sits, the run's and each DiLoCo group's (`_holders`, `_at`, `_with`); its variables trees and
averages; the averages stored as byte planes of their differences from their weights (`_with_ema_deltas`);
and where its optimizer keeps post-hoc EMA profiles (`_profiles_at`). `dew.checkpoints` reads every step
through them."""

from __future__ import annotations

import concurrent.futures
import contextlib
import contextvars
import dataclasses
import functools
import logging
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Protocol, Self, overload, runtime_checkable

import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp
from jax.sharding import NamedSharding, Sharding

from dew import _records
from dew._devices import deviceless
from dew._interrupts import interrupts_held
from dew._records import JSON, record, scoped
from dew.batch import Variables, under_roots
from dew.distributed.held_rows import NO_TABLES, HeldRows, check_planes, table_groups
from dew.distributed.regions import moved, read_by
from dew.nn.kernels import begun, options
from dew.nn.kernels.options import program
from dew.nn.kernels.selection import Unlowerable
from dew.nn.sharding import drop_leading, prefix_whole
from dew.telemetry.records import traceback_text

if TYPE_CHECKING:
    from dew.checkpoints._payloads import _StepFacts
    from dew.interop.weights import Storage


def _is_profiles(node, *, allow_partial: bool = False) -> bool:
    """Whether `node` is a `PowerProfilesState`, or the mapping of its fields
    (or a selective mapping subset holding `"averages"` when `allow_partial=True`)."""
    from dew.optim import PowerProfilesState

    if isinstance(node, PowerProfilesState):
        return True
    if not isinstance(node, Mapping):
        return False
    fields = set(PowerProfilesState._fields)
    if set(node) == fields:
        return True
    return (allow_partial and "averages" in node and set(node) <= fields
            and isinstance(node["averages"], list | tuple))


def _power_profiles(opt_state, *, allow_partial: bool = False):
    """The `PowerProfilesState` inside `opt_state`, or its mapping, or None
    where the solver keeps none."""
    match = functools.partial(_is_profiles, allow_partial=allow_partial)
    held = [node for node in jax.tree.leaves(opt_state, is_leaf=match) if match(node)]
    if len(held) > 1:
        raise ValueError(f"the optimizer state holds {len(held)} power_profiles; wrap the solver once")
    return held[0] if held else None


def _profiles_node_path(opt_state) -> TreePath | None:
    """Path from `opt_state` to its `PowerProfilesState` node as string keys (matching Orbax metadata)."""
    held = [
        tuple(_path_segment(part) for part in path)
        for path, node in jax.tree_util.tree_leaves_with_path(opt_state, is_leaf=_is_profiles)
        if _is_profiles(node)
    ]
    if len(held) > 1:
        raise ValueError(f"the optimizer state holds {len(held)} power_profiles; wrap the solver once")
    return held[0] if held else None


def _path_segment(key) -> str:
    if isinstance(key, jax.tree_util.DictKey):
        return str(key.key)
    if isinstance(key, jax.tree_util.SequenceKey):
        return str(key.idx)
    if isinstance(key, jax.tree_util.GetAttrKey):
        return key.name
    return str(key)


def _profile_location(custom: Mapping[str, object] | None
                      ) -> tuple[TreePath | None, TreePath | None]:
    """Shared `(at, node)` location of a step's post-hoc EMA profiles from its custom metadata."""
    profiles = (custom or {}).get("profiles")
    if not isinstance(profiles, Mapping):
        return None, None
    at = profiles.get("at")
    at_path = None if at is None else tuple(_records.text(at, "profiles at").split("/"))
    raw = profiles.get("node")
    if raw is None:
        node_path = None
    elif isinstance(raw, str):
        node_path = () if not raw else tuple(raw.split("/"))
    else:
        node_path = tuple(_records.strings(raw, "profiles node"))
    return at_path, node_path


def _located_profiles(opt_state, node: TreePath | None, *, allow_partial: bool = True
                  ) -> tuple[TreePath | None, object]:
    """Where `opt_state` holds the post-hoc EMA profiles and what it holds there (`PowerProfilesState`, or a
    retained partial `averages` mapping): the recorded `node` path where it holds them there, else none
    and the node tree discovery finds; resolved once for a read, a strip and a reinsert of their averages
    (`_replace_profile_averages`)."""
    if opt_state is None:
        return None, None
    if node is not None:
        located = _at(opt_state, node)
        if located is not None and (
                _is_profiles(located, allow_partial=allow_partial)
                or (allow_partial and isinstance(located, Mapping) and "averages" in located)):
            return node, located
    return None, _power_profiles(opt_state, allow_partial=allow_partial)


def _replace_profile_averages(opt_state, averages, at: TreePath | None, *, allow_partial: bool = True):
    """`opt_state` with its profiles' `averages` replaced where `_located_profiles` resolved them (`at`), else
    where tree discovery finds them."""
    if at is not None:
        return _with(opt_state, (*at, "averages"), averages)
    return _with_averages(opt_state, averages, allow_partial=allow_partial)


def _profile_metadata(tree, profiles: tuple[TreePath, object] | None) -> dict[str, JSON] | None:
    """Shared `profiles` custom-metadata record for persistent and local saves (recording `at` + `node`)."""
    if profiles is None:
        return None
    at_path, node = profiles
    opt = _at(tree, at_path)
    sub = () if opt is None else (_profiles_node_path(opt) or ())
    return {**_profile_record(node), "at": _named(at_path), "node": list(sub)}


def _profiles_at(tree) -> tuple[TreePath, object] | None:
    """Where a step's state tree (or Orbax's metadata of one) keeps its post-hoc EMA profiles
    (`dew.optim.power_profiles`), and the profiles: in the run's optimizer state, or under DiLoCo in the
    groups', whose configured optimizer it is (`DiLoCo.started`), each field stacked over the groups;
    None where it keeps none."""
    held = [((*holder, 'opt_state'), profiles) for holder, fields in _holders(tree) if 'opt_state' in fields
            for profiles in [_power_profiles(_at(tree, (*holder, 'opt_state')))] if profiles is not None]
    if len(held) > 1:
        raise ValueError("the state keeps power_profiles in both the run's optimizer and its groups'")
    return held[0] if held else None


def _profile_record(profiles) -> dict[str, JSON]:
    """What a step records of the profiles it keeps (`Checkpoints.profile_metadata`): the updates each
    holder's averages have taken, one count, or under DiLoCo each group's, whose rejected updates are its
    own; and their relative standard deviations, every group's alike."""
    from dew.collective import collective_host

    # A group's clocks are on its own devices, which a pool's processes split.
    updates, stds = (np.asarray(value) for value in collective_host((profiles.updates, profiles.stds),
                                                                    phase="checkpoint profiles"))
    return {'updates': int(updates) if updates.ndim == 0 else [int(count) for count in updates],
            'stds': [float(std) for std in (stds if stds.ndim == 1 else stds[0])]}


def _snapshot_weights(held: Sequence[tuple[int, int, tuple[float, ...]]], step: int,
                      std: float) -> dict[tuple[int, int], float]:
    """The weight `coefficients` solves for each snapshot's profile, by the snapshot's step and the
    profile's place, in the post-hoc EMA of relative std `std` at `step`, from one holder's snapshots
    `held` (step, updates, stds). A snapshot before the first update holds the initial weights, with no
    profile to fit; a step that made no update (accumulating a window, or rejected by a loss scaler)
    holds the averages of the step before it, whose identical rows would leave the solve singular: one
    snapshot an update count, the latest."""
    from dew.averaging import coefficients

    counted = [(each, updates, stds) for each, updates, stds in held if updates > 0]
    counted = list({updates: (each, updates, stds) for each, updates, stds in counted}.values())
    if not counted or counted[-1][0] != step:
        raise ValueError(f"the snapshot at step {step} was taken before the first update")
    solved = iter(coefficients([(updates, deviation) for _, updates, stds in counted for deviation in stds],
                               counted[-1][1], std))
    return {(each, index): next(solved) for each, _, stds in counted for index in range(len(stds))}


def _averages_of(profiles):
    """The averages a `PowerProfilesState`, or its mapping, holds."""
    return profiles['averages'] if isinstance(profiles, Mapping) else profiles.averages


def _with_averages(opt_state, averages, *, allow_partial: bool = False):
    """`opt_state` with the averages of its power profiles replaced by `averages`."""
    match = functools.partial(_is_profiles, allow_partial=allow_partial)

    def put(node):
        if not match(node):
            return node
        return (
            {**node, "averages": averages} if isinstance(node, Mapping) else node._replace(averages=averages)
        )

    return jax.tree.map(put, opt_state, is_leaf=match)


# The EMA and post-hoc profile copies are stored as byte planes of their differences from their base.
_UNSIGNED = {1: np.uint8, 2: np.uint16, 4: np.uint32, 8: np.uint64}
_SIGNED = {1: np.int8, 2: np.int16, 4: np.int32, 8: np.int64}
DELTA_ENCODING = "zigzag"
"""Default byte-plane delta encoding for EMA and chained post-hoc profile averages: bijective
order-preserving float-to-int mapping plus ZigZag, keeping tiny float differences near zero across sign
and exponent boundaries (row 17534). Legacy checkpoints without `delta_encoding` decode as `"xor"`."""


def _float_to_ordered(bits, width: int):
    """Bijective order-preserving map from IEEE-754 unsigned bit pattern to unsigned integer."""
    ukind = _UNSIGNED[width]
    sign = ukind(1 << (8 * width - 1))
    ones = ukind((1 << (8 * width)) - 1)
    xp = jnp if isinstance(bits, jax.Array) else np
    return bits ^ xp.where((bits & sign) != 0, ones, sign)


def _ordered_to_float(ordered, width: int):
    """Exact inverse of `_float_to_ordered` across every IEEE-754 bit pattern."""
    ukind = _UNSIGNED[width]
    sign = ukind(1 << (8 * width - 1))
    ones = ukind((1 << (8 * width)) - 1)
    xp = jnp if isinstance(ordered, jax.Array) else np
    return ordered ^ xp.where((ordered & sign) != 0, sign, ones)


def _delta_planes(average: jax.Array, live: jax.Array, encoding: str = DELTA_ENCODING) -> jax.Array:
    """Return `average`'s difference from `live` split into byte planes, least significant first.

    With `encoding="zigzag"`, maps both IEEE-754 bit patterns through `_float_to_ordered`, takes their
    wrapping integer difference, and ZigZag-encodes it so small positive or negative shifts across
    exponent boundaries leave all high bytes zero. Shifts fix plane order regardless of host endianness.
    """
    width = average.dtype.itemsize
    ukind, skind = _UNSIGNED[width], _SIGNED[width]
    if encoding == "xor":
        delta = average.view(ukind) ^ live.view(ukind)
    elif encoding == "zigzag":
        diff = (_float_to_ordered(average.view(ukind), width)
                - _float_to_ordered(live.view(ukind), width)).view(skind)
        delta = ((diff << skind(1)) ^ (diff >> skind(8 * width - 1))).view(ukind)
    else:
        raise ValueError(f"unknown checkpoint delta encoding: {encoding!r}")
    return jnp.stack([(delta >> ukind(8 * plane)).astype(jnp.uint8) for plane in range(width)])


def _planes_of(averages: Sequence[jax.Array], lives: Sequence[jax.Array]) -> tuple[jax.Array, ...]:
    """Each of `averages` as `_delta_planes` against the base leaf it follows in `lives`."""
    return tuple(_delta_planes(average, live) for average, live in zip(averages, lives, strict=True))


def _from_delta_planes(planes, live, encoding: str = "xor"):
    """Invert `_delta_planes`: the average whose difference from `live` is
    `planes`. Works on numpy arrays and on jax arrays alike."""
    width = live.dtype.itemsize
    ukind = _UNSIGNED[width]
    delta = planes[0].astype(ukind)
    for plane in range(1, len(planes)):
        delta = delta | (planes[plane].astype(ukind) << ukind(8 * plane))
    if encoding == "xor":
        bits = delta ^ live.view(ukind)
    elif encoding == "zigzag":
        xp = jnp if isinstance(delta, jax.Array) else np
        ones = ukind((1 << (8 * width)) - 1)
        diff = (delta >> ukind(1)) ^ xp.where((delta & ukind(1)) != 0, ones, ukind(0))
        bits = _ordered_to_float(_float_to_ordered(live.view(ukind), width) + diff, width)
    else:
        raise ValueError(f"unknown checkpoint delta encoding: {encoding!r}")
    return bits.view(live.dtype)


def _refuse_reshaped(template, stored, where: str) -> None:
    """Refuse the leaves of `template` that `stored` (Orbax's metadata) holds in another shape, by their
    names, each host table the read in context names (`HeldRows.read`: its own rows, a step's record of them
    among them) compared at its own rows, which a read pads or cuts the zero rows past (Orbax's
    `global_shape`); a key is stored as its key data."""
    rows = HeldRows.read()
    written = rows.source or NO_TABLES
    held = ocp.tree.to_flat_dict(stored)
    # A direct restore can pass the exact physical state it saved. Only a
    # model-declared destination can assign a different logical size to it.
    def fits(names, want, legacy):
        saved = tuple(held[names].shape)
        shape = tuple(want.shape)
        if len(saved) != len(shape):
            return False
        if not rows.entries and (shape == saved or shape == written.held_shape(names, saved, legacy=legacy)):
            return True
        return written.own_shape(names, saved) == rows.own_shape(names, shape)

    wrong = []
    infer = not rows.entries and any(kept is None for _, _, _, kept in written.entries)
    requested = ocp.tree.to_flat_dict(template)
    for saved in table_groups(stored):
        group = [(path, requested[names]) for path, _ in saved if (names := rows.names(path)) in requested]
        if not group:
            continue
        check_planes(group)
        legacy = written.legacy_extents(group, partial=len(group) < len(saved)) if infer else None
        for path, want in group:
            name = rows.names(path)
            if not jnp.issubdtype(want.dtype, jax.dtypes.prng_key) and not fits(name, want, legacy):
                wrong.append(f"{'/'.join(name)} {tuple(held[name].shape)} for {tuple(want.shape)}")
    if wrong:
        raise ValueError(f"The checkpoint at {where} holds {', '.join(wrong[:6])}"
                         f"{f' and {len(wrong) - 6} more' if len(wrong) > 6 else ''}: restore it into "
                         f"the shapes it was written with.")


_CONTINUING: contextvars.ContextVar[bool] = contextvars.ContextVar("continuing", default=False)
"""Whether the read in context is a run's own resume (`continuing`)."""


def continuing() -> contextlib.AbstractContextManager[None]:
    """The context of a run's own resume (`dew.training.stages.StageLocal.restore`): no parameter its run
    trains is read narrower than its checkpoint holds it (`_refuse_narrowed`). Any other read, of a mapping
    or of a state, takes the dtypes its template asks."""
    return scoped(_CONTINUING, value=True)


def _refuse_narrowed(template, stored, where: str) -> None:
    """Refuse a run's own resume (`continuing`) whose `template`, past its stages' layers and an earlier
    format's names, holds a parameter its run trains (its own or a DiLoCo group's) narrower than `stored`
    (Orbax's metadata) does (row 21689): the read casts each leaf to its template's dtype, so float32 masters
    a run config's record kept beside bf16-true numerics (`dew.training.run_numerics.Stated`) would narrow
    unsaid under a trainer handed those numerics alone. A wider template takes a narrower save whole, as a
    loaded parameter widens (`dew.state.drawn_in`)."""
    if not _CONTINUING.get():
        return
    held = ocp.tree.to_flat_dict(stored)
    # The parameters of the run's own variables and, under DiLoCo, of each group's (`_holders`).
    roots = [(*holder, "variables", "params") for holder, fields in _holders(template)
             if "variables" in fields]
    narrowed = sorted(f"{'/'.join(path)} {held[path].dtype} as {want.dtype}"
                      for path, want in ocp.tree.to_flat_dict(template).items()
                      if any(path[:len(root)] == root for root in roots) and path in held
                      and jnp.issubdtype(want.dtype, jnp.floating)
                      and jnp.promote_types(held[path].dtype, want.dtype) != want.dtype)
    if narrowed:
        more = f" and {len(narrowed) - 6} more" if len(narrowed) > 6 else ""
        raise ValueError(f"The checkpoint at {where} holds the parameters its run trained wider than this "
                         f"resume would store them ({', '.join(narrowed[:6])}{more}): resume it with the "
                         f"storage it trained in (its run config, or `Trainer(numerics=...)` whose "
                         f"`dtypes.params` holds them), or train in another directory.")


@functools.partial(program, static_argnums=(2, 3))
def _decode_delta(planes: jax.Array, live: jax.Array, dtype, encoding: str = "xor") -> jax.Array:
    """`_from_delta_planes` as one program per leaf signature and encoding: a model's
    repeated blocks share a handful, where one program over every leaf
    would compile anew for every model."""
    return _from_delta_planes(planes, live, encoding).astype(dtype)


def _beside(live: jax.Array, average: Sharding) -> jax.Array:
    """`live`, the leaf an average lying on `average` is written as its difference from, where one program
    reads the two (`read_by`): as it lies, or a copy of it moved there, the leaf itself kept as it was."""
    if read_by(live.sharding) == read_by(average):
        return live
    return moved(live, average.with_memory_kind("device"), phase="an average read beside its weights")


def _decoded(planes: jax.Array, live: jax.Array, dtype, encoding: str) -> jax.Array:
    """The average whose `planes` are its difference from `live`, wherever `live` lies (`_beside`), typed
    `dtype`, where its planes lie."""
    lies = planes.sharding
    base = _beside(live, drop_leading(lies) if isinstance(lies, NamedSharding) else lies)
    average = _decode_delta(planes, base, dtype, encoding)
    # A copy of its own is let go before the next leaf's is made.
    return average if base is live else jax.block_until_ready(average)


logger = logging.getLogger(__name__)

_AHEAD: dict[tuple, begun.Compiling | None] = {}
"""The programs a save began compiling ahead for a resume (`compile_ahead`), by their cache directory and
signature; None while one is lowered, or where its lowering failed."""
_AHEAD_LOCK = threading.Lock()


def compile_ahead(key: tuple, made: Callable[[], options.OuterProgram], *args, what: str, **kwargs) -> None:
    """Lower the program `made()` builds over `*args` and `**kwargs` here and compile it in a thread of its
    own (`begun.compiling`, begun as it is published), once a process for its cache directory and `key`
    (built only then, so a later save builds none), so the program is in the persistent compilation cache
    when a run resumes from the checkpoint (`ahead_done` waits for it, as does a process's exit): a
    restore's decode, a stage-local state's restack and unstack, taken where a file of programs compiled
    ahead hands it. Where programs are collected over devices none attached (`options.collecting` in a build
    compiled ahead) it compiles with them, here, into each build's own collection, by the program's own
    cache: a reservation for the process would leave every later build's file without it (row 20858). A
    compile ahead that fails is no failed save: it is logged, and the resume compiles the program as it
    would have."""
    if options.collected():
        devices = [device for leaf in jax.tree.leaves((args, kwargs))
                   if (placed := getattr(leaf, "sharding", None)) is not None for device in placed.device_set]
        if devices and all(map(deviceless, devices)):
            try:
                made()(*args, **kwargs)
            except (Unlowerable, jax.errors.JaxRuntimeError) as refused:
                _not_ahead(what, key, refused)
            return
    scoped = (jax.config.jax_compilation_cache_dir, key)
    reserved = False
    try:
        with interrupts_held(), _AHEAD_LOCK:
            if scoped in _AHEAD:
                return
            # The signature reserved, so another save's thread neither lowers it again nor waits on this
            # lowering.
            _AHEAD[scoped] = None
            reserved = True
        began = time.perf_counter()

        def compiled(attempt: concurrent.futures.Future) -> None:
            # XLA's refusal of the compile (its memory, its device), which the attempt holds as its error
            # (`compiling.Attempt`): the resume compiles it as it would.
            refused = attempt.exception() or attempt.result().error
            if refused is not None:
                logger.warning("%s %s did not compile ahead; a resume compiles it\n%s", what, key,
                               traceback_text(refused))
            else:
                logger.info("compiled %s ahead, off the step, in %.3f s", what, time.perf_counter() - began)

        # Its compile begun, published and its end registered in one hold, its lowering let in
        # (`begun.compiling`): an interrupt landing between a compile begun and its publication let its
        # reservation go, so no wait saw the compile and a later save began it again (row 20856).
        try:
            with interrupts_held():
                started = begun.compiling(made(), *args, **kwargs)
                with _AHEAD_LOCK:
                    _AHEAD[scoped] = started
                started.attempt.add_done_callback(compiled)
        except (Unlowerable, jax.errors.JaxRuntimeError) as refused:
            # A lowering refused (a placement no launch lowers for, XLA's refusal) fails no save: the resume
            # compiles the program as it would have, and no later save lowers it again.
            _not_ahead(what, key, refused)
            return
    except BaseException:
        # A reservation nothing came of (an interrupt, a failure other than a refusal) is let go, so a
        # later save of the signature compiles it ahead.
        if reserved:
            with interrupts_held(), _AHEAD_LOCK:
                if _AHEAD.get(scoped) is None:
                    del _AHEAD[scoped]
        raise
    if jax.process_count() > 1:
        # A global program votes on its cache key across ranks. Background threads racing for
        # bounded compile slots can each hold the slot needed by another rank's vote. Complete
        # each request in tree order before submitting another or starting a foreground compile.
        started.attempt.ended()


def _not_ahead(what: str, key: tuple, refused: BaseException) -> None:
    logger.warning("%s %s did not lower ahead; a resume compiles it\n%s", what, key, traceback_text(refused))


def decoded_ahead(planes: jax.Array, live: jax.Array, dtype, encoding: str = DELTA_ENCODING) -> None:
    """Compile the program a restore reads `planes` back by (`_decode_delta`, over the planes and the
    weight they are the difference from as a restore holds them, typed `dtype`) where the save that wrote
    them runs (`compile_ahead`), so a resume compiles no program the runs before it did not (testing.md, a
    resumed run reuses its compiled programs)."""
    abstract = [jax.ShapeDtypeStruct(array.shape, array.dtype, sharding=array.sharding)
                for array in (planes, live)]
    key = ("ema-decode", *((each.shape, each.dtype, each.sharding) for each in abstract),
           np.dtype(dtype), encoding)
    compile_ahead(key, lambda: _decode_delta, *abstract, np.dtype(dtype), encoding,
                  what="a checkpoint average's restore decode")


def ahead_done() -> None:
    """Wait for every program a save began compiling ahead (`compile_ahead`)."""
    with interrupts_held(), _AHEAD_LOCK:
        attempts = [compiling.attempt for compiling in _AHEAD.values() if compiling is not None]
    for attempt in attempts:
        attempt.ended()


def _planes_sharding(sharding):
    """Where a leaf's byte planes go: the leaf's placement, with the plane axis
    whole on every device, in device memory."""
    if isinstance(sharding, NamedSharding):
        return prefix_whole(sharding, memory_kind="device")
    return sharding if sharding is None else sharding.with_memory_kind("device")


def _stored_as_delta(average, live) -> bool:
    """Whether the EMA leaf `average` is written as its difference from `live`.

    Both have to be device arrays of one floating dtype and shape, placed
    by a sharding the planes' can be derived from. An average in pinned
    host memory is written as itself: orbax writes it from its own buffer
    (`checkpoints._in_place`), and differencing it would hold a second copy of
    it in the memory it was put there to spare.
    """
    return (isinstance(average, jax.Array) and isinstance(live, jax.Array)
            and average.dtype == live.dtype and average.shape == live.shape
            and jnp.issubdtype(average.dtype, jnp.floating)
            and (isinstance(average.sharding, NamedSharding)
                 or jax.sharding.is_single_device_sharding(average.sharding))
            and "pinned_host" not in (average.sharding.memory_kind, live.sharding.memory_kind))


def _by_path(tree):
    """`tree`'s leaves by their key paths: an EMA leaf's path in the EMA
    tree is its weight's in the params tree, whatever containers hold them."""
    return dict(jax.tree_util.tree_flatten_with_path(tree)[0])


type TreePath = tuple[str, ...]
"""Where a tree sits in a step's state tree, field by field: ('variables',), or under DiLoCo a group's,
('inner', 'variables'); a step's metadata names it by its fields joined with '/' (`_named`)."""


@runtime_checkable
class _NamedTupleLike(Protocol):
    """A NamedTuple, an optimizer's state among them, replaced field by field (`_with`)."""

    def _replace(self, **kwargs) -> Self: ...


def _at(tree, path: TreePath):
    """The subtree of a step's state tree at `path`, whether its nested state is a dataclass (`Replicas`,
    a template's), a NamedTuple or an optimizer's sequence of states (by index), or the mapping a host
    restore and Orbax's metadata give; None where a node on the way holds none."""
    for name in path:
        if tree is None:
            return None
        if isinstance(tree, Mapping):
            tree = tree.get(name)
        elif isinstance(tree, list | tuple) and not isinstance(tree, _NamedTupleLike):
            tree = tree[int(name)] if name.isdigit() and int(name) < len(tree) else None
        else:
            tree = getattr(tree, name)
    return tree


@overload
def _with(tree: Mapping | None, path: TreePath, value) -> dict: ...


@overload
def _with[Tree](tree: Tree, path: TreePath, value) -> Tree: ...


def _with(tree, path, value):
    """`tree` with its subtree at `path` (`_at`) replaced by `value`, every container on the way copied as the
    kind it is: a mapping (one made where `tree` is None), a NamedTuple, a sequence of states (an
    optimizer's chain) or a dataclass."""
    if not path:
        return value
    name, rest = path[0], path[1:]
    if tree is None or isinstance(tree, Mapping):
        return {**(tree or {}), name: _with(None if tree is None else tree.get(name), rest, value)}
    child = _with(_at(tree, (name,)), rest, value)
    if isinstance(tree, _NamedTupleLike):
        return tree._replace(**{name: child})
    if isinstance(tree, list | tuple):
        entries = list(tree)
        entries[int(name)] = child
        return type(tree)(entries)
    if dataclasses.is_dataclass(tree) and not isinstance(tree, type):
        return dataclasses.replace(tree, **{name: child})
    raise TypeError(f"a {type(tree).__name__} holds no field {name!r} to replace")


def _named(path: TreePath) -> str:
    return "/".join(path)


def _holders(tree) -> list[tuple[TreePath, tuple[str, ...]]]:
    """Where a step's state tree holds a run's own state, and the fields there: the tree itself, and under
    DiLoCo the groups' (`TrainState.inner`, `dew.state.Replicas`), each field stacked over the groups."""
    from dew.state import CHECKPOINTED, REPLICA_FIELDS
    nested = () if _at(tree, ("inner",)) is None else ((("inner",), REPLICA_FIELDS),)
    return [((), CHECKPOINTED), *nested]


def _variable_trees(tree) -> dict[TreePath, Variables]:
    """The variables trees a step's state tree holds, by where they sit, each keyed by collection: the
    variables and the EMA (`dew.state.VARIABLE_FIELDS`), the run's and each DiLoCo group's."""
    from dew.state import VARIABLE_FIELDS
    return {(*holder, name): collections for holder, fields in _holders(tree) for name in VARIABLE_FIELDS
            if name in fields and isinstance(collections := _at(tree, (*holder, name)), Mapping)}


def _averaged(path: TreePath) -> TreePath:
    """The tree whose leaves the average at `path` follows (`dew.state.AVERAGES`): an EMA's weights."""
    from dew.state import AVERAGES
    return (*path[:-1], AVERAGES[path[-1]])


def _averages_held(tree) -> list[TreePath]:
    """The averages a step's state tree holds (`dew.state.AVERAGES`): the run's EMA and each group's."""
    from dew.state import AVERAGES
    return [(*holder, name) for holder, fields in _holders(tree) for name in AVERAGES
            if name in fields and _at(tree, (*holder, name)) is not None]


def _encoded_beside(averages: Sequence[jax.Array], lives: Sequence[jax.Array]) -> tuple[jax.Array, ...]:
    """The planes of `averages`, which one program reads, against the leaves they follow (`_planes_of`), each
    where it lies or moved beside its average (`_beside`) for as long as this call; the programs a restore
    reads them back by compiled ahead (`decoded_ahead`)."""
    bases = [_beside(live, average.sharding) for average, live in zip(averages, lives, strict=True)]
    encode = program(_planes_of, out_shardings=tuple(_planes_sharding(each.sharding) for each in averages))
    encoded = encode(averages, bases)
    for average, base, planes in zip(averages, bases, encoded, strict=True):
        decoded_ahead(planes, base, average.dtype)
    if any(base is not live for base, live in zip(bases, lives, strict=True)):
        jax.block_until_ready(encoded)  # Its copy is let go before the next leaf's is made.
    return encoded


def _encode_tree_deltas(tree, base):
    """Delta-encode eligible floating leaves of `tree` against matching leaves of `base`."""
    paths_leaves, structure = jax.tree_util.tree_flatten_with_path(tree)
    leaves = [leaf for _, leaf in paths_leaves]
    held = _by_path(base)
    lives = [held[keys] for keys, _ in paths_leaves]
    chosen = [index for index, (average, live) in enumerate(zip(leaves, lives, strict=True))
              if _stored_as_delta(average, live)]
    if not chosen:
        return tree, []
    # One program over the leaves written so that one reads (`_encoded_beside`, `read_by`; a pipelined run's
    # stages each hold theirs), where a program per leaf signature compiled each; one of its own for each
    # that lies apart from its base, so no more than one base is held moved at once.
    together: dict[tuple, list[int]] = {}
    for index in chosen:
        reader = read_by(leaves[index].sharding)
        apart = read_by(lives[index].sharding) != reader
        together.setdefault((reader, index if apart else None), []).append(index)
    for indices in together.values():
        encoded = _encoded_beside([leaves[index] for index in indices], [lives[index] for index in indices])
        for index, planes in zip(indices, encoded, strict=True):
            leaves[index] = planes
    return jax.tree.unflatten(structure, leaves), [jax.tree_util.keystr(paths_leaves[i][0]) for i in chosen]


def _with_ema_deltas(state_tree: Mapping[str, object]
                     ) -> tuple[Mapping[str, object], dict[str, list[str]], dict[str, list[str]]]:
    """Return `state_tree` with each average's leaves (`_averages_held`) delta-encoded against their
    weights and chained post-hoc profile averages (`averages[1:]`) delta-encoded against `averages[k - 1]`
    (keeping `averages[0]` standalone so the `PROFILES` payload stays independent of `MODEL`), plus their
    recorded delta path maps."""
    encoded: dict[str, object] = dict(state_tree)
    recorded: dict[str, list[str]] = {}
    for path in _averages_held(encoded):
        encoded_tree, names = _encode_tree_deltas(_at(encoded, path), _at(encoded, _averaged(path)))
        if names:
            updated = _with(encoded, path, encoded_tree)
            assert isinstance(updated, Mapping)
            encoded = dict(updated)
            recorded[_named(path)] = names
    profile_recorded: dict[str, list[str]] = {}
    found = _profiles_at(encoded)
    if found is not None:
        profiles_path, profiles = found
        raw_avgs = tuple(_averages_of(profiles))
        if len(raw_avgs) > 1:
            out_avgs = [raw_avgs[0]]
            for slot in range(1, len(raw_avgs)):
                enc_avg, names = _encode_tree_deltas(raw_avgs[slot], raw_avgs[slot - 1])
                out_avgs.append(enc_avg)
                if names:
                    profile_recorded[str(slot)] = names
            if profile_recorded:
                opt = _at(encoded, profiles_path)
                updated = _with(encoded, profiles_path, _with_averages(opt, tuple(out_avgs)))
                assert isinstance(updated, Mapping)
                encoded = dict(updated)
    return encoded, recorded, profile_recorded


def _delta_encoding(metadata: _StepFacts) -> str:
    """Delta encoding recorded for a step (`"zigzag"` on new steps, `"xor"` on legacy steps)."""
    custom = metadata.custom_metadata or {}
    return str(custom.get("delta_encoding") or "xor")


def _profile_deltas(
    metadata: _StepFacts,
) -> tuple[TreePath | None, TreePath | None, dict[int, dict[jax.tree_util.KeyPath, jax.ShapeDtypeStruct]]]:
    """Chained delta-encoded leaves of `PowerProfilesState.averages[1:]`, keyed by profile index."""
    custom = metadata.custom_metadata or {}
    recorded = custom.get("profile_deltas")
    if not recorded:
        return None, None, {}
    path, node = _profile_location(custom)
    if path is None:
        return None, None, {}
    stored = _at(dict(_item_metadata(metadata)), path)
    _, found = _located_profiles(stored, node)
    if found is None:
        return None, None, {}
    avgs = tuple(_averages_of(found))
    if len(avgs) < 2:
        return None, None, {}
    base = _by_path(avgs[0])
    by_slot: dict[int, dict[jax.tree_util.KeyPath, jax.ShapeDtypeStruct]] = {}
    for slot_key, paths in record(recorded, "profile_deltas").items():
        slot = int(slot_key)
        wanted = set(_records.strings(paths, "profile delta paths"))
        if not wanted or slot < 1 or slot >= len(avgs):
            continue
        by_slot[slot] = {keys: jax.ShapeDtypeStruct(tuple(base[keys].shape), base[keys].dtype)
                         for keys, _ in jax.tree_util.tree_flatten_with_path(dict(avgs[slot]))[0]
                         if jax.tree_util.keystr(keys) in wanted}
    return path, node, by_slot


def _decode_profile_averages_host(averages: Sequence, custom: Mapping[str, object]) -> tuple:
    """Decode chained delta-encoded host profile averages (`averages[1:]`) sequentially."""
    out = list(averages)
    recorded = custom.get("profile_deltas")
    if not isinstance(recorded, Mapping) or not recorded or len(out) < 2:
        return tuple(out)
    encoding = str(custom.get("delta_encoding") or "xor")
    for slot in range(1, len(out)):
        wanted = set(_records.strings(recorded.get(str(slot), ()), "profile delta paths"))
        if not wanted:
            continue
        prev = _by_path(out[slot - 1])
        out[slot] = jax.tree_util.tree_map_with_path(
            lambda keys, leaf, wanted=wanted, prev=prev: _from_delta_planes(leaf, prev[keys], encoding)
            if jax.tree_util.keystr(keys) in wanted else leaf,
            out[slot],
        )
    return tuple(out)


def _decode_host_deltas(restored: Mapping[str, object], snapshot: _StepFacts) -> dict:
    """Decode both EMA byte-plane deltas and chained post-hoc profile deltas on a host-restored tree."""
    out = dict(restored)
    encoding = _delta_encoding(snapshot)
    for path, deltas in _ema_deltas(snapshot).items():
        if _at(out, path) is None:
            continue
        weights = _by_path(_at(out, _averaged(path)))
        out = _with(out, path, jax.tree_util.tree_map_with_path(
            lambda keys, leaf, deltas=deltas, weights=weights: _from_delta_planes(
                leaf, weights[keys], encoding)
            if keys in deltas else leaf, _at(out, path)))
    p_path, p_node, p_deltas = _profile_deltas(snapshot)
    opt = None if p_path is None or not p_deltas else _at(out, p_path)
    at, found = _located_profiles(opt, p_node)
    if p_path is not None and found is not None:
        decoded_avgs = _decode_profile_averages_host(_averages_of(found), snapshot.custom_metadata)
        out = _with(out, p_path, _replace_profile_averages(opt, decoded_avgs, at))
    assert isinstance(out, dict)
    return out


def _decode_delta_tree(tree, targets: Mapping, reference: Mapping, encoding: str):
    """Decode delta-encoded plane leaves in `tree` against `reference` onto each `targets` sharding."""
    def decoded(keys, planes):
        if keys not in targets:
            return planes
        target = targets[keys]
        value = _decoded(planes, reference[keys], np.dtype(target.dtype), encoding)
        sharding = getattr(target, "sharding", None)
        return value if sharding is None else jax.device_put(value, sharding)

    return jax.tree_util.tree_map_with_path(decoded, tree)


def _cast_and_place(value: jax.Array, target) -> jax.Array:
    """Cast `value` to `target.dtype` and place it onto `target.sharding` (including `pinned_host`)."""
    if value.dtype != target.dtype:
        value = value.astype(target.dtype)
    sharding = getattr(target, "sharding", None)
    return value if sharding is None else jax.device_put(value, sharding)


@dataclasses.dataclass(frozen=True)
class _ProfileRestorePlan:
    """Chained profile restore plan carrying caller-requested leaves, injected ancestor leaves needed for
    selective later-slot restores, and original caller templates for post-decode pruning."""

    path: TreePath
    node: TreePath | None
    deltas: Mapping[int, Mapping]
    targets: Mapping[int, Mapping]
    base_targets: Mapping
    original_avgs: tuple
    decode_keys: Mapping[int, frozenset]
    injected_base: frozenset


def _insert_keypath(tree, path: jax.tree_util.KeyPath, leaf):
    """Return a copy of `tree` with `leaf` inserted at `path` (creating nested dicts where missing)."""
    if not path:
        return leaf
    head, rest = path[0], path[1:]
    if isinstance(head, jax.tree_util.DictKey):
        cur = dict(tree) if isinstance(tree, Mapping) else {}
        cur[head.key] = _insert_keypath(cur.get(head.key), rest, leaf)
        return cur
    if isinstance(head, jax.tree_util.SequenceKey):
        seq = list(tree) if isinstance(tree, (list, tuple)) else []
        if len(seq) <= head.idx:
            seq.extend([None] * (head.idx + 1 - len(seq)))
        seq[head.idx] = _insert_keypath(seq[head.idx], rest, leaf)
        return tuple(seq) if isinstance(tree, tuple) else seq
    raise ValueError(f"cannot expand selective profile ancestor path through {type(head).__name__}")


def _decode_profile_averages_device(
    restored: Mapping[str, object], plan: _ProfileRestorePlan | None, encoding: str,
) -> dict:
    """Decode chained delta-encoded device profile averages (`averages[1:]`) in their stored dtypes before
    casting and placing each caller-requested leaf and pruning any injected predecessor leaves."""
    out = dict(restored)
    if plan is None:
        return out
    opt = _at(out, plan.path)
    at, found = _located_profiles(opt, plan.node)
    if found is None:
        return out
    avgs = list(_averages_of(found))
    stored_prev = _by_path(avgs[0])
    decoded_by_slot: dict[int, dict] = {
        0: {keys: _cast_and_place(val, plan.base_targets[keys]) if keys in plan.base_targets else val
            for keys, val in stored_prev.items() if keys not in plan.injected_base},
    }
    for slot in range(1, len(avgs)):
        slot_targets = plan.targets.get(slot, {})
        slot_decode = plan.decode_keys.get(slot, frozenset())
        slot_stored = plan.deltas.get(slot, {})
        loaded = _by_path(avgs[slot])
        next_prev = dict(stored_prev)
        slot_out: dict = {}
        for keys, loaded_leaf in loaded.items():
            if keys in slot_decode and keys in slot_stored:
                stored_val = _decoded(loaded_leaf, stored_prev[keys], np.dtype(slot_stored[keys].dtype),
                                      encoding)
                next_prev[keys] = stored_val
                if keys in slot_targets:
                    slot_out[keys] = _cast_and_place(stored_val, slot_targets[keys])
            else:
                slot_out[keys] = loaded_leaf
                next_prev[keys] = loaded_leaf
        decoded_by_slot[slot] = slot_out
        stored_prev = next_prev
    rebuilt = tuple(
        jax.tree_util.tree_map_with_path(
            lambda keys, leaf, slot_out=decoded_by_slot[slot]: slot_out.get(keys, leaf),
            orig,
        )
        for slot, orig in enumerate(plan.original_avgs)
    )
    updated = _with(out, plan.path, _replace_profile_averages(opt, rebuilt, at))
    assert isinstance(updated, dict)
    return updated


def _ema_deltas(metadata: _StepFacts) -> dict[TreePath, dict[jax.tree_util.KeyPath, jax.ShapeDtypeStruct]]:
    """The leaves of each average the checkpoint at `step` stores as byte planes, by the average's path
    and their own, each with the shape and dtype of the weight it is the difference from, which are its
    own. The step's custom metadata records those paths by average (`deltas`); a step written before
    the groups' averages were coded so records its EMA's alone (`ema_deltas`, carried to 1.0), and one
    written before the EMA was, none."""
    stored = dict(_item_metadata(metadata))
    custom = metadata.custom_metadata or {}
    recorded = custom.get('deltas')
    if recorded is None:
        recorded = {'ema': custom.get('ema_deltas') or []}
    deltas = {}
    for name, paths in record(recorded, 'deltas').items():
        path = tuple(name.split('/'))
        average = _at(stored, path)
        wanted = set(_records.strings(paths, 'delta paths'))
        if average is None or not wanted:
            continue
        lives = _by_path(_at(stored, _averaged(path)))
        deltas[path] = {keys: jax.ShapeDtypeStruct(tuple(lives[keys].shape), lives[keys].dtype)
                        for keys, _ in jax.tree_util.tree_flatten_with_path(dict(average))[0]
                        if jax.tree_util.keystr(keys) in wanted}
    return deltas


def _logical_averages(
    tree, deltas: Mapping[TreePath, Mapping[jax.tree_util.KeyPath, jax.ShapeDtypeStruct]],
    profiles_path: TreePath | None = None,
    profile_deltas: Mapping[int, Mapping[jax.tree_util.KeyPath, jax.ShapeDtypeStruct]] | None = None,
    profiles_node: TreePath | None = None,
):
    """`tree` (a step's shapes, or Orbax's metadata of it) with each leaf an average or chained post-hoc
    profile stores as byte planes (`_ema_deltas`, `_profile_deltas`) restored to logical shape and dtype."""
    for path, held in deltas.items():
        tree = _with(tree, path, jax.tree_util.tree_map_with_path(
            lambda keys, leaf, held=held: held.get(keys, leaf), _at(tree, path)))
    if profiles_path is not None and profile_deltas:
        opt = _at(tree, profiles_path)
        at, found = _located_profiles(opt, profiles_node)
        if found is not None:
            avgs = list(_averages_of(found))
            for slot, held in profile_deltas.items():
                if slot < len(avgs):
                    avgs[slot] = jax.tree_util.tree_map_with_path(
                        lambda keys, leaf, held=held: held.get(keys, leaf), avgs[slot])
            tree = _with(tree, profiles_path, _replace_profile_averages(opt, tuple(avgs), at))
    return tree


def _stored_base_template(keys, leaf, stored_base: Mapping, recorded: dict):
    """Ask `averages[0]` in its stored dtype on device when a template requests a different dtype or
    `pinned_host`, recording the caller's target for post-chain cast and placement."""
    if keys not in stored_base:
        return leaf
    want = stored_base[keys]
    sharding = getattr(leaf, "sharding", None)
    if np.dtype(leaf.dtype) == np.dtype(want.dtype) and (
            sharding is None or sharding.memory_kind != "pinned_host"):
        return leaf
    recorded[keys] = leaf
    dev_sharding = None if sharding is None else sharding.with_memory_kind("device")
    return jax.ShapeDtypeStruct(leaf.shape, want.dtype, sharding=dev_sharding)


def _plane_templates(state_tree, deltas, profiles_path: TreePath | None = None,
                     profile_deltas: Mapping[int, Mapping] | None = None,
                     profiles_node: TreePath | None = None):
    """`state_tree` (a restore's template) with each average and chained post-hoc profile stored as byte
    planes asked as its planes (`_plane_template`), expanding selective later-slot profile requests to
    include missing predecessor leaves in stored dtype so the chain decodes cleanly."""
    targets = {}
    for path, planes in deltas.items():
        if _at(state_tree, path) is not None:
            templated, targets[path] = _plane_template(_at(state_tree, path), planes)
            state_tree = _with(state_tree, path, templated)
    profile_plan: _ProfileRestorePlan | None = None
    if profiles_path is not None and profile_deltas:
        opt = _at(state_tree, profiles_path)
        at, found = _located_profiles(opt, profiles_node)
        if found is not None:
            original_avgs = tuple(_averages_of(found))
            avgs = list(original_avgs)
            stored_base = next(iter(profile_deltas.values()))
            profile_targets: dict[int, dict] = {}
            profile_base_targets: dict = {}
            for slot, planes in profile_deltas.items():
                if slot < len(avgs):
                    avgs[slot], profile_targets[slot] = _plane_template(avgs[slot], planes)
            # Expand selective later-slot requests to read any omitted predecessor leaves in stored dtype.
            needed_by_slot: dict[int, dict[jax.tree_util.KeyPath, jax.Array | jax.ShapeDtypeStruct]] = {}
            for slot, req_targets in profile_targets.items():
                for keys, target_leaf in req_targets.items():
                    for prev_slot in range(slot):
                        needed_by_slot.setdefault(prev_slot, {}).setdefault(keys, target_leaf)
            avgs[0] = jax.tree_util.tree_map_with_path(
                lambda keys, leaf: _stored_base_template(keys, leaf, stored_base, profile_base_targets),
                avgs[0],
            )
            decode_keys: dict[int, set] = {slot: set(req) for slot, req in profile_targets.items()}
            injected_base: set = set()
            for prev_slot, req_map in needed_by_slot.items():
                present = _by_path(avgs[prev_slot])
                for keys, target_leaf in req_map.items():
                    if keys in present and present[keys] is not ocp.PLACEHOLDER:
                        continue
                    sh = getattr(target_leaf, "sharding", None)
                    dev_sh = None if sh is None else sh.with_memory_kind("device")
                    if prev_slot == 0:
                        want = stored_base[keys]
                        ancestor = jax.ShapeDtypeStruct(target_leaf.shape, want.dtype, sharding=dev_sh)
                        injected_base.add(keys)
                    else:
                        want = profile_deltas[prev_slot][keys]
                        ancestor = jax.ShapeDtypeStruct(
                            (np.dtype(want.dtype).itemsize, *target_leaf.shape), np.uint8,
                            sharding=_planes_sharding(dev_sh))
                        decode_keys.setdefault(prev_slot, set()).add(keys)
                    avgs[prev_slot] = _insert_keypath(avgs[prev_slot], keys, ancestor)
            if any(profile_targets.values()):
                state_tree = _with(state_tree, profiles_path, _replace_profile_averages(opt, tuple(avgs), at))
                profile_plan = _ProfileRestorePlan(
                    path=profiles_path,
                    node=profiles_node,
                    deltas=profile_deltas,
                    targets=profile_targets,
                    base_targets=profile_base_targets,
                    original_avgs=original_avgs,
                    decode_keys={slot: frozenset(ks) for slot, ks in decode_keys.items()},
                    injected_base=frozenset(injected_base),
                )
    return state_tree, targets, profile_plan


def _fields_of(template, fields: Mapping[str, object]) -> dict | None:
    """`template`'s tree of each of `fields`' names (a restore's template: a mapping of state fields or a
    state holding them), None without a template."""
    if template is None:
        return None
    return {name: template.get(name) if isinstance(template, Mapping) else getattr(template, name, None)
            for name in fields}


@runtime_checkable
class _MetadataTree(Protocol):
    """The state tree exposed by Orbax's PyTree metadata wrapper."""

    @property
    def tree(self) -> Variables: ...


def stored_shapes(metadata: Mapping) -> dict:
    """Recover the array shapes a checkpoint stores, before choosing a device layout."""
    return jax.tree.map(lambda meta: jax.ShapeDtypeStruct(meta.shape, meta.dtype), dict(metadata))


def _item_metadata(metadata: _StepFacts | ocp.metadata.StepMetadata) -> Variables:
    """The named state tree a step's metadata holds (`_StepFacts.item_metadata`), or one item's in Orbax's
    metadata of it (a stored collection's, `FROZEN_STORE`)."""
    tree = _tree_of(metadata.item_metadata)
    if not isinstance(tree, Mapping) or any(not isinstance(key, str) for key in tree):
        raise ValueError("the checkpoint holds no named state metadata")
    return dict(tree)


def _tree_of(metadata) -> Mapping[str, object]:
    """One item's state tree in Orbax's metadata: a dict, or its newer metadata wrapper's `tree`."""
    return metadata.tree if isinstance(metadata, _MetadataTree) else metadata


def _plane_template(ema, deltas):
    """Return the EMA template with each leaf `deltas` names as the plane stack
    the checkpoint holds, and those leaves as the template had them, by path."""
    targets = {}

    def planes(path, leaf):
        if path not in deltas:
            return leaf
        targets[path] = leaf
        return jax.ShapeDtypeStruct((np.dtype(deltas[path].dtype).itemsize, *leaf.shape), np.uint8,
                                    sharding=_planes_sharding(getattr(leaf, "sharding", None)))
    return jax.tree_util.tree_map_with_path(planes, ema), targets


def _held_apart(state_tree: dict, frozen: Mapping[str, Mapping[str, str]]) -> dict[str, dict]:
    """Take the collections a step holds in the store (`frozen`, by tree) out
    of the restore template `state_tree`, in place, and return them by tree:
    the restore reads them from the store onto these templates."""
    held = {}
    for tree, names in frozen.items():
        path = tuple(tree.split('/'))
        collections = _at(state_tree, path)
        if isinstance(collections, Mapping):
            collections = dict(collections)
            held[tree] = {name: collections.pop(name) for name in names if name in collections}
            # A template asking for a run's stored collections alone leaves no tree for the step to read.
            if collections or len(path) > 1:
                state_tree[path[0]] = _at(_with(state_tree, path, collections), path[:1])
            else:
                del state_tree[tree]
    return held


def parameter_storage(param_dtype) -> Storage | None:
    """The storage a read of a run's variables holds its parameters in (`param_dtype`, a dtype or a
    `dew.interop.weights.Storage`, `Storage.asked`), None for their stored ones; refused where this process
    would hold the dtype asked narrower (a float64 with x64 off), which every read
    (`Checkpoints.materialized`, a host read, `Checkpoints.placed`) states alike."""
    from dew.interop.weights import Storage

    storage = Storage.asked(param_dtype)
    target = None if storage is None or storage.param_dtype is None else np.dtype(storage.param_dtype)
    if target is not None and jax.dtypes.canonicalize_dtype(target) != target:
        raise ValueError(f"param_dtype {target.name} is wider than this process holds "
                         f"(jax_enable_x64 is off, so it restores as "
                         f"{jax.dtypes.canonicalize_dtype(target).name}): enable x64 or ask for that")
    return storage


def parameter_paths(variables, parameter_roots: tuple[tuple[str, ...], ...]) -> set[jax.tree_util.KeyPath]:
    """The paths of `variables`' floating leaves (bfloat16 and the float8s among them) the run holds under
    `parameter_roots` (`stored_as_parameter`): those a read's `param_dtype` casts, as the step stores them."""
    return {path for path, leaf in jax.tree_util.tree_flatten_with_path(variables)[0]
            if jnp.issubdtype(leaf.dtype, jnp.floating) and stored_as_parameter(path, parameter_roots)}


def stored_as_parameter(path: jax.tree_util.KeyPath, parameter_roots: tuple[tuple[str, ...], ...]) -> bool:
    """Whether the leaf a step holds at `path` (in its variables, from their collection) lies under
    `parameter_roots` where the run holds it (`pass_rules.legacy_place`), the leaves a read's `param_dtype`
    casts: a loop bridge's calibration an earlier Dew held among its parameters reads in its stored dtype,
    as the constants it restores among do, before a migration moves it there (row 19430)."""
    from dew.checkpoints._packed import _names
    from dew.nn.pass_rules import legacy_place

    names = _names(path)
    place = legacy_place(names)
    return under_roots(path if place == names else tuple(map(jax.tree_util.DictKey, place)), parameter_roots)


def _clip_states_unpooled(tree) -> bool:
    """Whether a checkpoint's optimizer-state metadata `tree` holds a QK-Clip state of the form before its
    pooled maxima: its steps and rescales with no `pooled` beside them, as Orbax names a NamedTuple's
    fields."""
    if isinstance(tree, Mapping):
        if {"steps", "rescales"} <= tree.keys() and "pooled" not in tree:
            return True
        return any(_clip_states_unpooled(value) for value in tree.values())
    return isinstance(tree, list | tuple) and any(_clip_states_unpooled(value) for value in tree)
