"""Each Pallas launch's blocks, warps and stages, and the wall-clock timing every benchmark in Dew measures
with (`dew.telemetry.benchmark.samples`).

A launch is a `KernelOp`, one `pallas_call` on primal arrays, declaring its config dataclass, space
(`_get_autotuning_configs`) and heuristic (`_get_heuristics_config`), its arguments bound by name
(`BoundArguments`) and its configs timed as `BenchmarkData`. The kernel's
`custom_vjp`, shard placement and remat names stay around it. Tile choice changes a kernel's reduction order
and its error is not monotone in tiles, warps or programs, so the space declares only proven configs: each
kernel's GPU tests hold its float64 gate at every config (`pinned`, tests/tuned.py's `each_config`); one that
fails is dropped.

Space, heuristic and measurement are read at the key's shapes (`KernelOp.keyed`), so a pick serves every
shape its key covers and no other key. At trace time a launch takes its kernel's pinned config (`pinned`),
else its own shapes' heuristic, its derived config; only within an opt-in tuning run (`reading`,
`tuning_run.tune`, which measures, stores and settles the picks) does it take its key's pick on its target
GPU model (`KernelOp.get_autotuning_cache`), where the space holds it, so nothing measures or refuses inside
a trace. A tuning run reads launches as lowering traces them (`generation.seen`). Picks are held in Dew's own
JSON (`value_json`).
"""

from __future__ import annotations

import collections
import contextlib
import dataclasses
import functools
import hashlib
import inspect
import json
import logging
import secrets
import threading
import weakref
from collections.abc import Callable, Hashable, Iterator, Mapping
from typing import Any, ClassVar, NamedTuple, Protocol

import jax
import jax.core
import jax.numpy as jnp
import numpy as np
from jax._src import config as jax_config, mesh as mesh_lib
from jax.extend import core as jax_core
from jax.extend.backend import get_default_device

from dew import _cache, _coordination, _facts
from dew._files import Publisher, is_uri, publisher
from dew.nn import programs
from dew.nn.kernels import refusals

from . import generation, targets, tuning_evidence
from .call_scope import once_a_call
from .hooks import Prepared, prepared
from .value_json import class_name, encoded, held_key

_log = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class BenchmarkData:
    """One config's times, as the tuner measures them (`tuning_run`) and a store keeps them (`pick_store`):
    its compile's and lowering's milliseconds, each evaluation's, what it states beside them (`metadata`: its
    prices, an estimate's provenance) and its peak memory, None where unmeasured."""

    compile_time_ms: float
    lower_time_ms: float
    evaluation_times_ms: tuple[float, ...]
    metadata: Mapping[str, Any]
    peak_memory_mb: float | None = None

    @property
    def median_evaluation_time_ms(self) -> float:
        return float(np.median(self.evaluation_times_ms))


class Timings(dict):
    """One launch's timings by config: `BenchmarkData` where a config ran, the exception where it did not; a
    launch's pick where its store holds it (`KernelOp.get_autotuning_cache`)."""

    @property
    def fastest_config(self) -> Hashable:
        """The config of least median time; a mapping with none that ran raises naming its failures."""
        best = min(self._ran(), key=lambda pair: pair[1].median_evaluation_time_ms, default=None)
        if best is None:
            raise ValueError(f"no config ran: {list(self.values())}")
        return best[0]

    def _ran(self) -> Iterator[tuple[Hashable, BenchmarkData]]:
        return ((config, timing) for config, timing in self.items() if isinstance(timing, BenchmarkData))

    def prune_errors(self) -> Timings:
        """The configs that ran."""
        return Timings(self._ran())

    def prune(self) -> Timings:
        """The fastest config alone."""
        config = self.fastest_config
        return Timings({config: self[config]})


class Unpinnable(ValueError):
    """A config pinned for a kernel (`pinned`) that a launch of it cannot take: not in its space at the
    launch's key, or past a bound its legality checks (`KernelOp.unpinnable`)."""

    def __init__(self, kernel: str, config: Hashable, reason: str):
        super().__init__(f"{kernel} cannot take the pinned config {config}: {reason}")
        self.kernel, self.config, self.reason = kernel, config, reason

    def __reduce__(self):
        # Rebuilt from its own fields, as a pickle or a process boundary carries it.
        return type(self), (self.kernel, self.config, self.reason)


class _Picks(dict):
    """One op's picks on one GPU model, by key; a key without one reads None, a miss."""

    def __missing__(self, key):
        return None


_PICKS: dict[tuple[KernelOp, str], _Picks] = {}
_SETTLED_PICKS: dict[tuple[str | None, KernelOp, str], _Picks] = {}
_TIMINGS: dict[tuple[KernelOp, str], _Picks] = {}
"""Every timing of each op's launches on each GPU model, by key, as its store holds them or this process
measured them: what a settlement chooses its picks from (`_timings_of`); kept apart from the picks launches
read (`_PICKS`), which a settlement replaces with the one its calls take, and from `_SETTLED_PICKS`, the
subset already agreed across ranks in a multi-process pool (row 19118), by the stream of agreements that
settled them (`dew._coordination.agreement_stream`): a thread tuning beside another reads none the other has
agreed on this rank and not yet on its peers."""
_LOADED: set[str] = set()
_LOADING = threading.Lock()
_DIGESTS: dict[str, tuple[int, str | None]] = {}
"""The digest of each GPU model's picks held (`picks_held`), by how often they had changed as it was made
(`dew._cache.KERNEL_TUNES`)."""


def _loaded_picks(kind: str) -> None:
    """Read the store of picks for GPUs of `kind` in, once a process."""
    from dew.nn.kernels.pick_store import _stored_picks

    with _LOADING:
        if kind not in _LOADED:
            for key, picks in _stored_picks(kind).items():
                _PICKS.setdefault(key, _Picks()).update(picks)
                _TIMINGS.setdefault(key, _Picks()).update(picks)
            _LOADED.add(kind)


@_facts.traced_fact
def picks_held(kind: str) -> str | None:
    """The timings this process's picks for launches on a GPU of `kind` are chosen from, by their digest, None
    where it holds none: a program that took a pick (`KernelOp.chosen`) is the one a later process holding
    the same timings traces. Read again where a pick changed (`KERNEL_TUNES`) and not as each is measured,
    which would trace the run's own programs again for picks that stand."""
    _loaded_picks(kind)
    changed = _cache.KERNEL_TUNES.get_global()
    if (held := _DIGESTS.get(kind)) is None or held[0] != changed:
        with _LOADING:
            held = _DIGESTS[kind] = changed, _picks_digest(kind)
    return held[1]


def _picks_digest(kind: str) -> str | None:
    """`picks_held`'s, of each launch's configs timed (`_TIMINGS`, which a settlement prunes none of), fastest
    first, as the store selects them; of one a store cannot write
    (`encoded`), one no other process has."""
    written = []
    for (op, held_on), picks in _TIMINGS.items():
        for key, timings in list(picks.items()) if held_on == kind else ():
            ran = sorted(timings._ran(), key=lambda timed: timed[1].median_evaluation_time_ms)
            try:
                written.append(json.dumps([
                    encoded(op), [[name, encoded(spec)] for name, spec in key.items()],
                    [encoded(config) for config, _ in ran]]))
            except TypeError:
                written.append(secrets.token_hex())
    return hashlib.sha256("\n".join(sorted(written)).encode()).hexdigest() if written else None


@contextlib.contextmanager
def settled_only() -> Iterator[None]:
    """Within this scope, `get_autotuning_cache` serves only picks settled across the pool in this thread's
    stream (`_SETTLED_PICKS`) by keying `_cache.TUNING_READS` at that stream (distinct from rank-local `1`),
    so JAX/OuterProgram trace caches from prior rank-local lowerings, or another stream's, never bypass
    pooled discovery (row 19118)."""
    with _cache.TUNING_READS(_Settled(_coordination.agreement_stream())):
        yield


class _Settled(NamedTuple):
    """What a trace reading a stream's settled picks alone is keyed by (`settled_only`)."""

    stream: str | None


def settled_picks(op: KernelOp, kind: str, stream: str | None) -> _Picks:
    """The picks `stream`'s ranks agreed for the launches of `op`'s identity on a `kind` GPU."""
    return _SETTLED_PICKS.setdefault((stream, op, kind), _Picks())


def reads_picks() -> bool:
    """Whether launches traced here read stored picks (`reading`): an opt-in tuning run's, whose picks a
    priced choice leaves to them."""
    return bool(_cache.TUNING_READS.value)


@contextlib.contextmanager
def reading() -> Iterator[None]:
    """Launches traced within take the picks stored for their keys, as an opt-in tuning run's do (`tune`,
    `settled`); outside, the tuner is off and each takes its derived config (kernel-templates.md §7)."""
    with _cache.TUNING_READS(1):
        yield


_TRACED: dict[Hashable, tuple[tuple[weakref.ref, ...], str | None]] = {}
"""Each hook's traced key (`KernelOp.identified`) by the op, field and configuration tracing it and its
callables' identities (`value_json.held_key`), beside weak references to those callables: an entry leaves with
the first of them collected, and a lookup whose references no longer reach its callables (an identity a new
object took) is none."""


class Arguments(Mapping[str, Any]):
    """A launch's arguments by name, in its `_fwd`'s order (`BoundArguments.arguments`), or as its picks are
    keyed (`KernelOp._get_autotuning_cache_key`): a mapping, hashable as its items are, and weakly referenced
    where a kernel call's table holds what it built of them (`call_scope.once_a_call`: a launch's identity),
    so the table holds no trace's tracers past the trace."""

    __slots__ = ("_items", "__weakref__")

    def __init__(self, named: Mapping[str, object]) -> None:
        self._items: dict[str, Any] = dict(named)

    def __getitem__(self, name: str):
        return self._items[name]

    def __iter__(self) -> Iterator[str]:
        return iter(self._items)

    def __len__(self) -> int:
        return len(self._items)

    def __hash__(self) -> int:
        return hash(frozenset(self._items.items()))

    def __repr__(self) -> str:
        return f"Arguments({self._items!r})"

    def __reduce__(self) -> tuple:
        return Arguments, (self._items,)


@dataclasses.dataclass(frozen=True)
class BoundArguments:
    """A launch's arguments bound to its op (`KernelOp.bind`): each by name, in its `_fwd`'s order and its
    defaults applied, `config` none of them."""

    op: KernelOp
    arguments: Mapping[str, Any]

    def __post_init__(self) -> None:
        object.__setattr__(self, "arguments", Arguments(self.arguments))

    @property
    def signature(self) -> inspect.Signature:
        return _signature(type(self.op))

    @property
    def args(self) -> tuple:
        return inspect.BoundArguments(self.signature, collections.OrderedDict(self.arguments)).args

    @property
    def kwargs(self) -> Mapping[str, object]:
        return inspect.BoundArguments(self.signature, collections.OrderedDict(self.arguments)).kwargs

    @property
    def heuristics_config(self) -> Hashable:
        return self.op._get_heuristics_config(self)

    @property
    def autotuning_configs(self) -> set[Hashable]:
        """Its heuristic config and every one a tuning run times (`KernelOp.variants`)."""
        return {self.heuristics_config} | self.op._get_autotuning_configs(self)

    @property
    def autotuning_cache_key(self) -> Arguments:
        return self.op._get_autotuning_cache_key(self)

    @property
    def cached_autotuning_data(self) -> Timings | None:
        """Its op's pick on the placement's GPU model (`KernelOp.get_autotuning_cache`), None where none."""
        return self.op.get_autotuning_cache()[self.autotuning_cache_key]


@functools.cache
def _signature(op: type[KernelOp]) -> inspect.Signature:
    """The parameters a launch of `op` binds (`KernelOp.bind`): its `_fwd`'s, but the `config` it is given."""
    parameters = inspect.signature(op._fwd).parameters
    return inspect.Signature([parameter for name, parameter in parameters.items()
                              if name not in ("self", "config")])


@dataclasses.dataclass(frozen=True)
class KernelOp[C: Hashable]:
    """One Pallas launch: its heuristic (a template's derived) config, or, where an opt-in tuning run
    measured its variants on this GPU model (`tune`), the fastest of them; `config` given, that one.

    A subclass declares `config_cls` (a frozen dataclass), `_fwd(..., config)` returning its outputs and
    `_get_heuristics_config`, and states its tunable neighbours in `variants`. Its fields after `config` are
    keyword-only. `revision` is part of its stored picks' identity: a kernel whose speed changes raises it,
    and picks measured for the old revision stop matching. A kernel whose inputs must hold more than random
    values to run (group sizes, indices) overrides `operands`. A template names in `HOOKS` its fields and
    arguments that hold the plain functions it traces in (a score or epilogue hook, closures as often as
    not), and keys its picks on what each computes (`traced`, through `program`), never on the function
    object, so every launch's picks store and read back alike.
    """

    config_cls: ClassVar[type]
    HOOKS: ClassVar[tuple[str, ...]] = ()
    calibration_family: ClassVar[str | None] = None

    @property
    def resolved_calibration_family(self) -> str:
        """Canonical cost-model calibration family for this op (explicit class declaration or module stem)."""
        return self.calibration_family or type(self).__module__.rsplit(".", 1)[-1]

    config: C | None = None
    _: dataclasses.KW_ONLY
    revision: int = 1
    pulled: bool = dataclasses.field(default=False, repr=False)
    """Stored timing provenance. Each surviving op measures one launch, while a store
    can also hold timings for a forward and pullback together under a different key."""

    def __post_init__(self):
        # Each hook field as every launch takes it (`prepared`): an op built or replaced around a hook holds
        # it prepared, so its selection, legality, pricing and key read the form its launch runs.
        for field in dataclasses.fields(self):
            if field.name in self.HOOKS:
                object.__setattr__(self, field.name, self.prepared(field.name, getattr(self, field.name)))

    def _fwd(self, *args, **kwargs):
        """The launch of its arguments at the `config` among them: its outputs."""
        raise NotImplementedError(f"{type(self).__name__} states no launch")

    def _get_heuristics_config(self, ba: BoundArguments) -> C:
        """The config its derivation takes for `ba`."""
        raise NotImplementedError(f"{type(self).__name__} states no heuristic config")

    def bind(self, *args, **kwargs) -> BoundArguments:
        """Its arguments bound by name (`_signature`), defaults applied, each hook argument as every launch
        takes it (`prepared`), as the fields are at construction."""
        bound = _signature(type(self)).bind(*args, **kwargs)
        bound.apply_defaults()
        return BoundArguments(self, {name: self.prepared(name, value) if name in self.HOOKS else value
                                     for name, value in bound.arguments.items()})

    def prepared(self, name: str, value):
        """The hook field or argument `name`'s `value` as every launch of the op takes it, explicit or
        inferred: a function as its launch takes it (`prepared`); anything
        else as it is, a bundle of functions no call reaches whole being prepared in its op's own override
        (a GEMM's `Hooks`)."""
        return prepared(value) if callable(value) else value

    def __call__(self, *args, **kwargs):
        # One path for every config (row 1866): bound once, the op's own config, a pin or a pick checked
        # against the call (`pinnable`: a template's legality), else the heuristic. The launch's key traces
        # its hooks, so build it only where a collector, pin or tuning run reads it.
        from dew.nn.kernels import launch_names

        ba = self.bind(*args, **kwargs)
        config = self.config
        collected = _cache.KERNEL_SEEN.value
        keyed = self.keyed(ba) if config is None and collected is not None else None
        capture = None
        if config is None:
            config = self.chosen(ba, keyed=keyed)
            if config is None:
                config, capture = self._certified(ba)
        else:
            config = self._checked(ba, self.completed(ba, config))
        # The launch runs on its bound arguments (the facts a template's `bind` states from its operands, as
        # its key reads them); its kernels carry it in their names, so a compile's reports name it
        # (`launch_names.launching`).
        with launch_names.launching(self, ba, config) as hooks:
            if keyed is not None and collected is not None:
                # Recorded whole once its config resolves: its key, its config and the launch as its kernels
                # name it, which `tune` joins to the calls a run may make.
                knobs = self.tuning_config(config)
                collected.found.append(Observed(self, keyed, knobs, shaped(ba), launch_names.launch_digest(),
                                                Placement.current()))
            return self._captured(config, ba.args, ba.kwargs, hooks, capture)

    def _captured(self, config: Hashable, args: tuple, kwargs: Mapping[str, object], hooked: bool,
                  capture: Callable | None = None):
        """Name hooked kernels and certify the same program the launch executes."""
        from dew.nn.kernels import launch_names

        if capture is None and not hooked:
            return self._fwd(*args, config=config, **kwargs)
        arrays, fill = programs.holes((args, kwargs), lambda leaf: isinstance(leaf, jax.Array))

        def call(*xs):
            args, kwargs = fill(xs)
            return self._fwd(*args, config=config, **kwargs)

        closed, shapes = jax.make_jaxpr(call, return_shape=True)(*arrays)
        closed = closed.replace(jaxpr=launch_names.kernels_renamed(closed.jaxpr))
        if capture is not None:
            capture(closed)
        return jax.tree.unflatten(jax.tree.structure(shapes), jax_core.jaxpr_as_fun(closed)(*arrays))

    def exhausted(self, ba: BoundArguments) -> refusals.Exhausted:
        """The refusal of a call of `ba` no config holds (`taken` None): none fits, or certification refused
        each that did."""
        return refusals.Exhausted(f"no config of {type(self).__name__} holds this call: none fits, or "
                                f"certification refused each that did (refusals.misses names them)")

    def chosen(self, ba: BoundArguments, *, keyed: BoundArguments | None = None
               ) -> Hashable | None:
        """The caller's pin or a measured pick admitted at this call. A cache
        miss leaves the derived tile and competing routes to their usual price."""
        if (pin := self.pinned(ba)) is not None:
            return self._checked(ba, pin)
        if not reads_picks():
            return None
        picks_held(Placement.current().device_kind())
        return self._measured_pick(ba, _pick(self, self.keyed(ba) if keyed is None else keyed))

    def _checked(self, ba: BoundArguments, config: Hashable) -> Hashable:
        if not self.pinnable(ba, config):
            raise Unpinnable(type(self).__name__, config, self.unpinnable(ba, config))
        return config

    def _measured_pick(self, ba: BoundArguments, pick: Timings | None) -> Hashable | None:
        """A timed bucket's winner can be illegal at a particular caller's shape."""
        if pick is None:
            return None
        config = self.completed(ba, pick.fastest_config)
        return config if self.pinnable(ba, config) else None

    def _certified(self, ba: BoundArguments) -> tuple[Hashable, Callable | None]:
        """Take the launch's next legal config. A deferred certification consumes this call's trace."""
        from dew.nn.kernels import report

        config = self.remaining(ba)
        seen = set()
        while config is not None and config not in seen:
            verdict = report.certified(self, ba, config, tracing=True)
            if callable(verdict):
                return config, verdict
            if not verdict:
                return config, None
            seen.add(config)
            refusals.refuse_launch(self, ba, config, refusals.spilled(verdict))
            next_config = self.remaining(ba)
            advanced = next_config is not None and next_config not in seen
            report.missed(self, ba, config, verdict, stepped=advanced)
            config = next_config
        if config is None:
            raise self.exhausted(ba)
        if self.keeps(ba, config):
            refusals.keep_refusal(self, ba, config)
        return config, None

    def remaining(self, ba: BoundArguments) -> Hashable | None:
        """The config the launch's derivation offers `ba` now, its refusals read (`_get_heuristics_config`'s);
        None where it offers none (a template's, `Template.remaining`)."""
        return self._get_heuristics_config(ba)

    def keeps(self, ba: BoundArguments, config: Hashable, *, identity: str | None = None) -> bool:
        """Only a shape-based derivation can promise the same offer after a refusal.
        The settle can ask after the trace that supplied the operands has ended."""
        return False

    def variants(self, ba: BoundArguments) -> tuple[Hashable, ...]:
        """The configs an opt-in tuning run (`tune`) times for `ba`: the launch's heuristic alone, or, where
        it states them, its derived config first and a few legal neighbours (next legal block either side, a
        stage more or fewer), each proven against the accuracy gate at its tests' shapes (tests/tuned.py).
        Nothing else is timed; a tuner's win over the first is a gap in the derivation, fixed there for the
        whole family."""
        return (ba.heuristics_config,)

    def tuning_config(self, config: Hashable) -> Hashable:
        """The knobs a timing names; `completed` binds their execution-only fields at the live call."""
        return config

    def _get_autotuning_configs(self, ba: BoundArguments) -> set[Hashable]:
        return {self.tuning_config(config) for config in self.variants(ba)}

    def pinned(self, ba: BoundArguments, *, exact: bool = False) -> Hashable | None:
        """The pin a block holds for this launch: its launch's (the pin at its `_launch_key` in the store:
        its op whole, a scaled attention forward's apart from its common one), else its kind's, as the
        launch of `ba` takes it (`completed`); None where none is held. An exact lookup does not inherit
        a class pin: a rewritten binding resolves its own class default."""
        pins = dict(_cache.KERNEL_PINS.value)
        keyed = any(isinstance(pinned, tuple) for pinned in pins)
        if keyed and (config := pins.get(_launch_key(self.keyed(ba)))) is not None:
            return self.completed(ba, config)
        return self.completed(ba, pins[type(self)]) if not exact and type(self) in pins else None

    def completed(self, ba: BoundArguments, config: Hashable) -> Hashable:
        """A pinned or explicit `config` as the launch of `ba` takes it, the parts it leaves to the launch
        derived once (`MosaicForward.completed`): itself, where the launch derives nothing beside it."""
        del ba
        return config

    def pinnable(self, ba: BoundArguments, config: Hashable) -> bool:
        """Whether a pin (or a stored pick) may name `config` for the launch of `ba`: any config of its
        type, where the launch states no rules of its own."""
        del ba
        return isinstance(config, self.config_cls)

    def unpinnable(self, ba: BoundArguments, config: Hashable) -> str:
        """Why the launch of `ba` cannot take `config`."""
        del ba, config
        return f"it is no {self.config_cls.__name__}"

    def keyed(self, ba: BoundArguments) -> BoundArguments:
        """`ba` as its key reads it, where its space, heuristic and measurement are read: its arrays
        as their shapes and dtypes, the op as its picks name it (`_identity`). A launch's GPU model is
        then read from the context, never from a traced array: asking one for its devices raises an error."""
        return BoundArguments(_identity(self), {name: shapes(value) for name, value in ba.arguments.items()})

    def get_autotuning_cache(self, device_kind: str | None = None) -> _Picks:
        """Dew's picks for this op on GPUs of `device_kind` (the placement's, `Placement.device_kind`, for
        None), which a launch reads its pick from (`BoundArguments.cached_autotuning_data`); the store is read
        in at the first lookup of each GPU model."""
        kind = device_kind or Placement.current().device_kind()
        if isinstance(reads := _cache.TUNING_READS.value, _Settled):
            return settled_picks(_identity(self), kind, reads.stream)
        _loaded_picks(kind)
        with _LOADING:
            return _PICKS.setdefault((_identity(self), kind), _Picks())

    def _get_autotuning_cache_key(self, ba: BoundArguments) -> Arguments:
        """`ba`'s arguments as its picks are keyed: an array by its shape and dtype, a host constant by its
        values too (`Stated`), which its launch reads as it traces, a hook by what it computes
        (`identified`)."""
        def stated(leaf):
            if isinstance(leaf, np.ndarray):
                return Stated.of(leaf)
            return jax.ShapeDtypeStruct(leaf.shape, leaf.dtype) if isinstance(leaf, jax.Array) else leaf

        return Arguments({name: self.identified(name, value) if name in self.HOOKS
                          else jax.tree.map(stated, value) for name, value in ba.arguments.items()})

    def padded(self, ba: BoundArguments, config) -> float | None:
        """The share of the launch's tile grid at `config` outside its operands' extents
        (`refusals.Launch.padded`); None where the launch states none, as a launch of no template's."""
        return None

    def traced(self, name: str, value: Callable | str | None) -> str | None:
        """The hook field or argument `name`'s value as this op's picks key it: what each function in it
        computes (`program`, at the arguments the template traces it at), the rest of it as it is. An op
        naming `HOOKS` defines it."""
        raise NotImplementedError(f"{type(self).__name__} names hooks {self.HOOKS} but no way to trace them")

    def identified(self, name: str, value: Callable | str | None) -> str | None:
        """The hook field or argument `name`'s value as a launch's identity (`refusals._identity`) reads it
        every launch, tuning or not: what it computes (`traced`), traced once per callable object while it
        lives, at this op's layouts and under the trace's configuration (`_TRACED`, `value_json.held_key`); a
        key as is.
        Two hooks share an identity only where they lower to one program (the same equations and constants)
        under one configuration: the identity is the program's own digest (`program`), held for the objects it
        was traced from, never a description of them (a callable's parts need not say what its call reads)."""
        if value is None or isinstance(value, str):
            return self.traced(name, value)
        layout = tuple((f.name, getattr(self, f.name)) for f in dataclasses.fields(self)
                       if f.name not in (*self.HOOKS, "config"))
        key = ("identified", type(self), name, layout)
        try:
            hash(key)
        except TypeError:
            return self.traced(name, value)
        leaves: list = []
        try:
            place = (key, jax_config.trace_context(), held_key(value, leaves))
            hash(place)
        except TypeError:
            # A hook holding an array or a cycle can only be kept for this call.
            return once_a_call(value, key, lambda: self.traced(name, value))
        found = _TRACED.get(place)
        if found is not None and all(ref() is leaf for ref, leaf in zip(found[0], leaves, strict=True)):
            return found[1]
        identity = self.traced(name, value)
        try:
            # The cache the callback drops its entry from bound as it is made: a leaf collected as the
            # interpreter exits outlives the module's globals, `_TRACED` then None.
            refs = tuple(weakref.ref(leaf, lambda _, place=place, held=_TRACED: held.pop(place, None))
                         for leaf in leaves)
        except TypeError:
            # A callable no weak reference holds: traced each time.
            return identity
        _TRACED[place] = (refs, identity)
        return identity


    def lowering(self, ba: BoundArguments, config) -> tuple[Callable, tuple]:
        """The launch of `ba` at `config` as a resource derivation lowers it (never run), or with `config`
        None at the config `__call__` takes (derived; where a device certifies launches as it traces,
        `report.certified`, a config whose kernels spill refused for the next): a function of the call's
        arrays making this launch's kernels and
        their abstract values, each of its array's weak type and manual axis type in its call's map
        (`programs.manual_spec`), which a certification's map casts it to (`report.lowered_launch`);
        compiled, not interpreted, where the launch takes `interpret`."""
        from dew.nn.kernels import launch_names

        dynamic, fill = programs.holes((ba.args, ba.kwargs), traced_operand)

        def fn(*arrays):
            args, kwargs = fill(arrays)
            if "interpret" in kwargs:
                kwargs = {**kwargs, "interpret": False}
            if config is None:
                return self(*args, **kwargs)
            # Traced as a call of it is (`__call__`): its kernels carry the launch's digest and state the
            # launch's register models (`refusals.Launch.kernels`).
            with launch_names.launching(self, ba, config) as hooks:
                return self._captured(config, args, kwargs, hooks)

        typed = [jax.typeof(leaf) for leaf in dynamic]
        return fn, tuple(
            programs.manual_spec(leaf.shape, leaf.dtype, each.mat, each.sharding.mesh,
                                 weak_type=each.weak_type)
            for leaf, each in zip(dynamic, typed, strict=True))

    def drawn(self, ba: BoundArguments, seed: int = 0) -> tuple[list[jax.Array], Callable]:
        """The arrays the tuner times `ba`'s launch on, `operands` of its traced operands' stand-ins
        (a host constant none, its values as the call states them), and `fill(arrays) ->
        (args, kwargs)`, its arguments with those arrays in their places."""
        shapes, fill = programs.holes((ba.args, ba.kwargs), _standing_in, is_leaf=_standing_in)
        return self.operands(shapes, seed), fill

    def operands(self, specs: list[jax.ShapeDtypeStruct], seed: int) -> list[jax.Array]:
        """Arrays at `specs` to time the launch on: normal floats, zero integers."""
        keys = jax.random.split(jax.random.key(seed), len(specs))
        return [jax.random.normal(key, spec.shape, spec.dtype) if jnp.issubdtype(spec.dtype, jnp.floating)
                else jnp.zeros(spec.shape, spec.dtype) for key, spec in zip(keys, specs, strict=True)]


@dataclasses.dataclass(frozen=True)
class Relieved[C: Hashable](KernelOp[C]):
    """A launch whose derivation, from its operands' shapes alone, steps past its refusals
    (`refusals.refused`: a compile found a kernel of it spilling): its heuristic, else the first config its
    relief (`relief`) steps it to that no compile refused, else the relief's last again, kept (`keeps`), so no
    program is relowered for a refusal it cannot take. A launch reading none relowered its whole program each
    compile and launched the spilling config again (row 16594)."""

    def relief(self, ba: BoundArguments, config: C) -> tuple[C, ...]:
        """`config`, then each config a spill steps it to in turn, read from `ba`'s shapes alone."""
        raise NotImplementedError(f"{type(self).__name__} states no relief")

    def remaining(self, ba: BoundArguments, *, identity: str | None = None) -> C:
        """Take the first unrefused tile in this trace, or in the original trace at settlement."""
        walk = self.relief(ba, self._get_heuristics_config(ba))
        held = (refusals.refusals_at(self, ba, generation.gpu_target()) if identity is None
                else refusals.refusals_of(identity))
        refused = {config for config, kernels in held if kernels}
        return next((config for config in walk if config not in refused), walk[-1])

    def keeps(self, ba: BoundArguments, config: Hashable, *, identity: str | None = None) -> bool:
        return self.remaining(ba, identity=identity) == config


MOST_WARPS = 8
"""The most warps a spilling launch's relief steps it to (`relieved`): past eight a block's threads share its
64K registers so each holds fewer than the 255 it may at eight, a doubling of the warps halving what a thread
needs and what it holds alike."""


class Stepped(Protocol):
    """A config a relief steps (`relieved`): a dataclass whose int fields its walks name."""

    __dataclass_fields__: ClassVar[dict[str, dataclasses.Field]]


def relieved[C: Stepped](config: C, *walks: tuple[str, Callable[[int], int], int]) -> tuple[C, ...]:
    """`config`, then each config a spill steps it to in turn (`Relieved.relief`): each of `walks`' fields
    `(name, step, bound)` in its turn stepped while short of its bound, a step up (twice the warps) while
    below it, a step down (a stage fewer, half the rows or a block) while above it."""
    found = [config]
    for name, step, bound in walks:
        while (value := getattr(found[-1], name)) != bound and (value < bound) == (step(value) > value):
            found.append(dataclasses.replace(found[-1], **{name: step(value)}))
    return tuple(found)


def twice(value: int) -> int:
    """A relief's step up (`relieved`): twice `value`."""
    return 2 * value


def halved(value: int) -> int:
    """A relief's step down by halves (`relieved`): half `value`."""
    return value // 2


def fewer(value: int) -> int:
    """A relief's step down by ones (`relieved`): one fewer than `value`."""
    return value - 1


def _standing_in(leaf) -> bool:
    return isinstance(leaf, jax.ShapeDtypeStruct)


def traced_operand(leaf) -> bool:
    """Whether a launch's lowering takes `leaf` as one of its traced arrays (`KernelOp.lowering`, a lowering
    worker's recipe): an array or its abstract value, but no host constant (a NumPy array: a call's stated
    group sizes), whose values its launch reads as it traces (`row_tiles.whole_tiles`, its tables made on
    the host) as the call's did."""
    return hasattr(leaf, "shape") and hasattr(leaf, "dtype") and not isinstance(leaf, np.ndarray)


def holdable(value: Hashable | jax.Array) -> bool:
    """A static hook can share a trace only while all its defaults are immutable and array-free.
    Walk shared subtrees once, rejecting cycles while their ancestors are still being visited."""
    path: set[int] = set()
    visited: dict[int, object] = {}

    def stable(part) -> bool:
        key = id(part)
        if key in visited:
            return True
        if key in path or isinstance(part, (jax.Array, np.ndarray, jax.core.Tracer)):
            return False
        kind: type = type(part)
        if isinstance(part, functools.partial):
            children = (part.func, *part.args, *part.keywords.values())
        elif inspect.isfunction(part):
            if part.__closure__ is not None:
                return False
            children = (*(part.__defaults__ or ()), *(part.__kwdefaults__ or {}).values())
        elif kind is targets.Frozen:
            children = (*part.keys(), *part.values())
        elif isinstance(part, (list, set, bytearray, Mapping)) or inspect.ismethod(part):
            return False
        elif isinstance(part, (tuple, frozenset)):
            children = part
        elif isinstance(part, Prepared):
            children = (part.source,)
        elif dataclasses.is_dataclass(part) and not isinstance(part, type):
            if not kind.__dataclass_params__.frozen:
                return False
            children = tuple(getattr(part, f.name, dataclasses.MISSING) for f in dataclasses.fields(part))
        else:
            return part is not dataclasses.MISSING and (isinstance(part, type) or not callable(part))
        path.add(key)
        if not all(map(stable, children)):
            return False
        path.remove(key)
        visited[key] = part
        return True

    return stable(value)


def program(function: Callable, *arguments: jax.ShapeDtypeStruct) -> str:
    """What `function` computes, traced at `arguments`, as a key: a digest of its jaxpr's structure and
    closed-over arrays' values, so every process keys a launch alike and takes process 0's config (`_settle`).
    Never its printed form: JAX's printer is too slow for launch hooks. A captured traced array is data the
    launch reads, so it keys by shape and dtype alone. Traced in no mesh (`programs.meshless`): a launch's
    function computes tile by tile, alike under any mesh, so a launch keys and names its kernels alike in its
    program and certification's placement, as ptxas may assemble a kernel differently under another name."""
    # A prepared hook by its source, which its rewritten form computes the same values of (`Prepared`).
    traced = function.source if isinstance(function, Prepared) else function
    # A fresh function, which JAX's tracing cache keys by its identity: it keys a callable by equality, so an
    # equal hook of another call would take this one's program.
    closed = programs.meshless(lambda: jax.make_jaxpr(lambda *values: traced(*values))(*arguments))
    return tuning_evidence.fingerprint(closed)


def _identity(op: KernelOp) -> KernelOp:
    """`op` as its picks name it: without the config a call sets, its hook fields by what they compute, read
    once per hook while it lives so a model's shared hooks trace once (`KernelOp.identified`, row 14185: the
    digest picks persist under across checkouts and every launch's identity reads, `refusals._identity`)."""
    fields = {field.name for field in dataclasses.fields(op)}
    hooks = {name: op.identified(name, getattr(op, name)) for name in op.HOOKS if name in fields}
    return dataclasses.replace(op, config=None, **hooks)


class Placement(NamedTuple):
    """Where a launch traced (`Observed.placed`): the context's abstract mesh, whose GPU model keys its picks
    (an abstract GPU's, a trainer's `_lower_for`), its concrete mesh, whose devices state the GPU's own facts,
    empty where it traced under none, and the device assumed (`generation.assumption`: a GPU's target and
    its facts), None where none was."""

    abstract: jax.sharding.AbstractMesh
    concrete: jax.sharding.Mesh
    assumption: generation.Assumption | None = None

    @classmethod
    def current(cls) -> Placement:
        """The context's own."""
        return cls(jax.sharding.get_abstract_mesh(), mesh_lib.get_concrete_mesh(), generation.assumption())

    def device_kind(self) -> str:
        """GPU/device model keying this placement's picks: concrete mesh device, abstract mesh device, or
        default device."""
        if not self.concrete.empty:
            return self.concrete.devices.flat[0].device_kind
        return (self.abstract.abstract_device or get_default_device()).device_kind

    def __reduce__(self) -> tuple:
        """Rebuilt in another process (a prepare's record, `arm_store`) whole but for its concrete devices,
        this process's, none of another's."""
        return Placement, (self.abstract, mesh_lib.empty_concrete_mesh, self.assumption)


def _live_bucket(op: KernelOp, keyed: BoundArguments) -> BoundArguments:
    """The executable op on the key's shapes. Its persisted fingerprint names its hooks, but cannot
    determine whether they fit at a candidate's tile."""
    return BoundArguments(op, keyed.arguments) if keyed.op is not op else keyed


def _pick(op: KernelOp, keyed: BoundArguments) -> Timings | None:
    """Reuse a measured winner when the live launch still offers it for this bucket."""
    stored = keyed.cached_autotuning_data
    if isinstance(stored, Timings) and stored.fastest_config in _live_bucket(op, keyed).autotuning_configs:
        return stored
    return None


Launch = tuple[KernelOp, BoundArguments]
"""One launch a lowering traced, its op and keyed arguments (`generation.seen`)."""

type _LaunchKey = tuple[KernelOp, Hashable]


def _launch_key(ba: BoundArguments) -> _LaunchKey:
    """A launch's key in the picks store, a stored launch's and a fresh one's alike."""
    return ba.op, ba.autotuning_cache_key


def _contents(path: str) -> bytes | None:
    """The bytes at `path`, read whole, None where none are: a file's, replaced whole (`write_atomically`) or
    written once; a bucket's object (`dew._files.is_uri`, the cache's records there,
    `dew._cache.records_root`) as one version of it (`_versioned`), never a part of a later writer's."""
    if is_uri(path):
        held = _versioned(path)
        return None if held is None else held[0]
    with contextlib.suppress(FileNotFoundError), open(path, "rb") as file:
        return file.read()
    return None


def _versioned(path: str) -> tuple[bytes, str] | None:
    """The bucket's object at `path` and the version its store holds it at, read as one version (the data
    layer's store, `dew._files.Publisher.versioned`); None where none is."""
    with _bucket_failures(path):
        return _publisher(path).versioned(path)


def _published(path: str, payload: bytes, version: str | None) -> bool:
    """`payload` written as the bucket's object at `path` only while its store holds `version`, or, None,
    none (`dew._files.Publisher.published`: GCS's if-generation-match, S3's If-Match and If-None-Match);
    whether it was."""
    with _bucket_failures(path):
        return _publisher(path).published(path, payload, version)


def _publisher(path: str) -> Publisher:
    """The data layer's store (`dew._files.publisher`); a bucket's records with none are a store this process
    cannot read or write (`dew._cache.records_root` keeps them on the host where it registers none)."""
    if (store := publisher()) is None:
        raise OSError(f"no store reads the bucket at {path}: the data layer is not imported")
    return store


@contextlib.contextmanager
def _bucket_failures(path: str) -> Iterator[None]:
    """A bucket's store's failure, past its transport's own retries, raised as an OSError, the failure each
    reader and writer of the records takes as a store it cannot read or write, as JAX takes any of its cache's
    (`jax._src.compiler`): gcsfs's refused request (a 503 on its last retry), google-auth's, aiohttp's and
    botocore's are none, and would end the compile that asked."""
    try:
        yield
    except OSError:
        raise
    except Exception as failed:
        raise OSError(f"the store at {path} failed: {failed!r}") from failed


def shapes(value):
    """`value`'s arrays as their shapes and dtypes (a tracer as the value it stands for), its other parts as
    they are: a host constant (a NumPy array, `traced_operand`'s none: a call's stated group sizes, an
    unpacked delta rule's chunk and span descriptors) as itself, which its launch reads as it traces, so a
    record of the call (`Observed`), its key and the operands the tuner times it on state them as the call
    did."""
    return jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype)
                        if isinstance(leaf, jax.Array) else leaf, value)


@dataclasses.dataclass(frozen=True)
class Stated:
    """A host constant as a launch's key and identity hold it (`KernelOp._get_autotuning_cache_key`,
    `refusals._identity`): its shape, its dtype and a digest of its values, which its launch's legality and
    walks read, so a pick and a kernel are held for the values they were made at."""

    shape: tuple[int, ...]
    dtype: str
    digest: str

    @classmethod
    def of(cls, array: np.ndarray) -> Stated:
        return cls(tuple(array.shape), str(array.dtype), hashlib.sha256(array.tobytes()).hexdigest()[:16])


class Observed(NamedTuple):
    """One launch traced under `generation.seen`: its op and arguments as its key reads them
    (`KernelOp.keyed`), the config it took (a pin, its key's pick or its heuristic) and the arguments it took
    it for (its shapes, which its heuristic reads), its digest (`launch_names.launch_digest`) and its
    placement, the GPU it was chosen for (`Placement`: a compile-only GPU's, which no launch states once the
    trace ends)."""

    op: KernelOp
    keyed: BoundArguments
    config: Hashable
    arguments: BoundArguments
    digest: str | None
    placed: Placement

    @property
    def launch(self) -> Launch:
        """The launch as the store keys it (`_launch_key`): its op and keyed arguments."""
        return self.op, self.keyed


def shaped(ba: BoundArguments) -> BoundArguments:
    """`ba` as a record of its launch holds it (`Observed.arguments`): its arrays as their shapes and
    dtypes (`shapes`), so no record holds a tracer of the trace it was made in, past that trace or within
    it (a marked span's jit, traced within its caller's record)."""
    return BoundArguments(ba.op, {name: shapes(value) for name, value in ba.arguments.items()})


@contextlib.contextmanager
def pinned(configs: Mapping[type[KernelOp] | tuple[KernelOp, Hashable], Hashable]) -> Iterator[None]:
    """Each launch of a kernel `configs` names, traced within, takes that config where its space at the
    launch's key holds it, any stored pick or heuristic set aside: for the float64 gate at every config
    of a space and a lab timing one. A launch named as the store keys it (`(op, key)`, `_launch_key` of its
    keyed arguments: its op whole and its `autotuning_cache_key`) is pinned alone, before any pin of its
    kind: a config one launch of a kind refuses is held to the gate at the launch that takes it. An enclosing
    block's pins of other kinds hold within it too, a kind it pins again taking its own."""
    held = {**dict(_cache.KERNEL_PINS.value), **configs}
    # In one order whatever order `configs` names them, so equal pins are one trace context.
    with _cache.KERNEL_PINS(tuple(sorted(held.items(), key=lambda pin: _pin_name(pin[0])))):
        yield


def _pin_name(pinned: type[KernelOp] | tuple[KernelOp, Hashable]) -> str:
    """A pin's kind's name (`_named`), its launch's op and key beside it where it names one (as their `repr`s
    state them)."""
    if isinstance(pinned, tuple):
        op, key = pinned
        return f"{class_name(type(op))} {op!r} at {key!r}"
    return class_name(pinned)


