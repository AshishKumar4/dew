"""Each Pallas launch's blocks, warps and stages.

A launch is a `KernelOp`, one `pallas_call` on primal arrays, declaring its config dataclass and heuristic
(`_get_heuristics_config`), its arguments bound by name (`BoundArguments`). The kernel's `custom_vjp`, shard
placement and remat names stay around it. Tile choice changes a kernel's reduction order and its error is not
monotone in tiles, warps or programs, so a launch takes only proven configs: each kernel's GPU tests hold its
float64 gate at the configs its relief steps through (`Relieved.relief`).

At trace time a launch takes its kernel's pinned config (`pinned`), else its own shapes' heuristic, its
derived config, past those certification refused (`refusals`), so nothing measures inside a trace. A launch is
recorded as lowering traces it (`generation.seen`), by what its hooks compute and its operands' shapes
(`KernelOp.keyed`).
"""

from __future__ import annotations

import collections
import contextlib
import dataclasses
import functools
import hashlib
import inspect
import weakref
from collections.abc import Callable, Hashable, Iterator, Mapping
from typing import Any, ClassVar, NamedTuple, Protocol

import jax
import jax.core
import jax.numpy as jnp
import numpy as np
from jax._src import config as jax_config, mesh as mesh_lib
from jax.extend import core as jax_core

from dew import _cache
from dew.nn import programs
from dew.nn.kernels import refusals

from . import fingerprints, generation, targets
from .call_scope import once_a_call
from .hooks import Prepared, prepared
from .value_json import class_name, held_key


class Unpinnable(ValueError):
    """A config pinned for a kernel (`pinned`) that no launch of it takes: not one of its type."""

    def __init__(self, kernel: str, config: Hashable, reason: str):
        super().__init__(f"{kernel} cannot take the pinned config {config}: {reason}")
        self.kernel, self.config, self.reason = kernel, config, reason

    def __reduce__(self):
        # Rebuilt from its own fields, as a pickle or a process boundary carries it.
        return type(self), (self.kernel, self.config, self.reason)


_TRACED: dict[Hashable, tuple[tuple[weakref.ref, ...], str | None]] = {}
"""Each hook's traced key (`KernelOp.identified`) by the op, field and configuration tracing it and its
callables' identities (`value_json.held_key`), beside weak references to those callables: an entry leaves with
the first of them collected, and a lookup whose references no longer reach its callables (an identity a new
object took) is none."""


class Arguments(Mapping[str, Any]):
    """A launch's arguments by name, in its `_fwd`'s order (`BoundArguments.arguments`), or as its launch is
    keyed (`BoundArguments.key`): a mapping, hashable as its items are, and weakly referenced
    where a kernel call's table holds what it built of them (`call_scope.once_a_call`: a launch's identity),
    so the table holds no trace's tracers past the trace."""

    __slots__ = ("__weakref__", "_items")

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
    def key(self) -> Arguments:
        """The arguments as their launch is keyed: an array by its shape and dtype, a host constant by its
        values too (`Stated`), which its launch reads as it traces, a hook by what it computes
        (`KernelOp.identified`)."""
        def stated(leaf):
            if isinstance(leaf, np.ndarray):
                return Stated.of(leaf)
            return jax.ShapeDtypeStruct(leaf.shape, leaf.dtype) if isinstance(leaf, jax.Array) else leaf

        return Arguments({name: self.op.identified(name, value) if name in self.op.HOOKS
                          else jax.tree.map(stated, value) for name, value in self.arguments.items()})


@functools.cache
def _signature(op: type[KernelOp]) -> inspect.Signature:
    """The parameters a launch of `op` binds (`KernelOp.bind`): its `_fwd`'s, but the `config` it is given."""
    parameters = inspect.signature(op._fwd).parameters
    return inspect.Signature([parameter for name, parameter in parameters.items()
                              if name not in ("self", "config")])


@dataclasses.dataclass(frozen=True)
class KernelOp[C: Hashable]:
    """One Pallas launch: its heuristic config, the one its derivation takes; `config` given, that one.

    A subclass declares `config_cls` (a frozen dataclass), `_fwd(..., config)` returning its outputs and
    `_get_heuristics_config`. Its fields after `config` are keyword-only. A kernel whose inputs must hold more
    than random values to run (group sizes, indices) overrides `operands`. A template names in `HOOKS` its
    fields and arguments that hold the plain functions it traces in (a score or epilogue hook, closures as
    often as not), and is keyed on what each computes (`traced`, through `program`), never on the function
    object.
    """

    config_cls: ClassVar[type]
    HOOKS: ClassVar[tuple[str, ...]] = ()

    config: C | None = None
    _: dataclasses.KW_ONLY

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
        # One path for every config (row 1866): bound once, the op's own config or a pin, else the heuristic.
        # The launch's key traces its hooks, so build it only where a collector reads it.
        from dew.nn.kernels import launch_names

        ba = self.bind(*args, **kwargs)
        config = self.config
        collected = _cache.KERNEL_SEEN.value
        keyed = self.keyed(ba) if config is None and collected is not None else None
        capture = None
        if config is None:
            config = self.pinned(ba)
            if config is None:
                config, capture = self._certified(ba)
        else:
            config = self._checked(config)
        # The launch runs on its bound arguments (the facts a template's `bind` states from its operands, as
        # its key reads them); its kernels carry it in their names, so a compile's reports name it
        # (`launch_names.launching`).
        with launch_names.launching(self, ba, config) as hooks:
            if keyed is not None and collected is not None:
                # Recorded whole once its config resolves: its key, its config and the launch as its kernels
                # name it.
                collected.found.append(Observed(self, keyed, config, shaped(ba), launch_names.launch_digest(),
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

    def pinned(self, ba: BoundArguments) -> Hashable | None:
        """The pin a block holds for the launch of `ba` (`pinned`): its own, else its kind's; None where none
        is held. The launch is keyed, its hooks traced, only where some launch is pinned alone."""
        pins = dict(_cache.KERNEL_PINS.value)
        config = pins.get(type(self))
        if any(isinstance(named, tuple) for named in pins):
            keyed = self.keyed(ba)
            config = pins.get((keyed.op, keyed.key), config)
        return None if config is None else self._checked(config)

    def _checked(self, config: Hashable) -> Hashable:
        if not isinstance(config, self.config_cls):
            raise Unpinnable(type(self).__name__, config, f"it is no {self.config_cls.__name__}")
        return config

    def keyed(self, ba: BoundArguments) -> BoundArguments:
        """`ba` as its key reads it: its arrays as their shapes and dtypes, the op as its launch names it
        (`_identity`). A launch's GPU model is then read from the context, never from a traced array: asking
        one for its devices raises an error."""
        return BoundArguments(_identity(self), {name: shapes(value) for name, value in ba.arguments.items()})

    def traced(self, name: str, value: Callable | str | None) -> str | None:
        """The hook field or argument `name`'s value as this op's launches key it: what each function in it
        computes (`program`, at the arguments the template traces it at), the rest of it as it is. An op
        naming `HOOKS` defines it."""
        raise NotImplementedError(f"{type(self).__name__} names hooks {self.HOOKS} but no way to trace them")

    def identified(self, name: str, value: Callable | str | None) -> str | None:
        """The hook field or argument `name`'s value as a launch's identity (`refusals._identity`) reads it
        every launch: what it computes (`traced`), traced once per callable object while it lives, at this
        op's layouts and under the trace's configuration (`_TRACED`, `value_json.held_key`); a key as is. Two
        hooks share an identity only where they lower to one program (the same equations and constants) under
        one configuration: the identity is the program's own digest (`program`), held for the objects it was
        traced from, never a description of them (a callable's parts need not say what its call reads)."""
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
    closed-over arrays' values, so every process keys a launch alike.
    Never its printed form: JAX's printer is too slow for launch hooks. A captured traced array is data the
    launch reads, so it keys by shape and dtype alone. Traced in no mesh (`programs.meshless`): a launch's
    function computes tile by tile, alike under any mesh, so a launch keys and names its kernels alike in its
    program and certification's placement, as ptxas may assemble a kernel differently under another name."""
    # A prepared hook by its source, which its rewritten form computes the same values of (`Prepared`).
    traced = function.source if isinstance(function, Prepared) else function
    # A fresh function, which JAX's tracing cache keys by its identity: it keys a callable by equality, so an
    # equal hook of another call would take this one's program.
    closed = programs.meshless(lambda: jax.make_jaxpr(lambda *values: traced(*values))(*arguments))
    return fingerprints.fingerprint(closed)


def _identity(op: KernelOp) -> KernelOp:
    """`op` as its launches' identity names it (`refusals._identity`): without the config a call sets, its
    hook fields by what they compute, read once per hook while it lives so a model's shared hooks trace once
    (`KernelOp.identified`, row 14185)."""
    fields = {field.name for field in dataclasses.fields(op)}
    hooks = {name: op.identified(name, getattr(op, name)) for name in op.HOOKS if name in fields}
    return dataclasses.replace(op, config=None, **hooks)


class Placement(NamedTuple):
    """Where a launch traced (`Observed.placed`): the context's abstract mesh (an abstract GPU's, a trainer's
    `_lower_for`), its concrete mesh, whose devices state the GPU's own facts, empty where it traced under
    none, and the device assumed (`generation.assumption`: a GPU's target and its facts), None where none
    was."""

    abstract: jax.sharding.AbstractMesh
    concrete: jax.sharding.Mesh
    assumption: generation.Assumption | None = None

    @classmethod
    def current(cls) -> Placement:
        """The context's own."""
        return cls(jax.sharding.get_abstract_mesh(), mesh_lib.get_concrete_mesh(), generation.assumption())

    def __reduce__(self) -> tuple:
        """Rebuilt in another process (a prepare's record, `arm_store`) whole but for its concrete devices,
        this process's, none of another's."""
        return Placement, (self.abstract, mesh_lib.empty_concrete_mesh, self.assumption)


def shapes(value):
    """`value`'s arrays as their shapes and dtypes (a tracer as the value it stands for), its other parts as
    they are: a host constant (a NumPy array, `traced_operand`'s none: a call's stated group sizes, an
    unpacked delta rule's chunk and span descriptors) as itself, which its launch reads as it traces, so a
    record of the call (`Observed`) and its key state them as the call did."""
    return jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype)
                        if isinstance(leaf, jax.Array) else leaf, value)


@dataclasses.dataclass(frozen=True)
class Stated:
    """A host constant as a launch's key and identity hold it (`BoundArguments.key`,
    `refusals._identity`): its shape, its dtype and a digest of its values, which its launch's legality and
    walks read, so a kernel is held for the values it was made at."""

    shape: tuple[int, ...]
    dtype: str
    digest: str

    @classmethod
    def of(cls, array: np.ndarray) -> Stated:
        return cls(tuple(array.shape), str(array.dtype), hashlib.sha256(array.tobytes()).hexdigest()[:16])


class Observed(NamedTuple):
    """One launch traced under `generation.seen`: its op and arguments as its key reads them
    (`KernelOp.keyed`), the config it took (a pin or its heuristic) and the arguments it took
    it for (its shapes, which its heuristic reads), its digest (`launch_names.launch_digest`) and its
    placement, the GPU it was chosen for (`Placement`: a compile-only GPU's, which no launch states once the
    trace ends)."""

    op: KernelOp
    keyed: BoundArguments
    config: Hashable
    arguments: BoundArguments
    digest: str | None
    placed: Placement


def shaped(ba: BoundArguments) -> BoundArguments:
    """`ba` as a record of its launch holds it (`Observed.arguments`): its arrays as their shapes and
    dtypes (`shapes`), so no record holds a tracer of the trace it was made in, past that trace or within
    it (a marked span's jit, traced within its caller's record)."""
    return BoundArguments(ba.op, {name: shapes(value) for name, value in ba.arguments.items()})


@contextlib.contextmanager
def pinned(configs: Mapping[type[KernelOp] | tuple[KernelOp, Hashable], Hashable]) -> Iterator[None]:
    """Each launch of a kernel `configs` names, traced within, takes that config, its heuristic set aside: for
    the float64 gate at a config of its relief's and a lab timing one. A launch named by its key (`(op, key)`,
    its `KernelOp.keyed` arguments' op and `key`) is pinned alone, before any pin of its kind, so two
    shapes of one kind may take two configs. An enclosing block's pins of other kinds hold within it too, a kind it pins
    again taking its own."""
    held = {**dict(_cache.KERNEL_PINS.value), **configs}
    # In one order whatever order `configs` names them, so equal pins are one trace context.
    with _cache.KERNEL_PINS(tuple(sorted(held.items(), key=lambda pin: _pin_name(pin[0])))):
        yield


def _pin_name(named: type[KernelOp] | tuple[KernelOp, Hashable]) -> str:
    """What orders a pin: its kind's name, a launch's op and key beside it where it pins one alone."""
    if isinstance(named, tuple):
        op, key = named
        return f"{class_name(type(op))} {op!r} at {key!r}"
    return class_name(named)
