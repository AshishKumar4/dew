"""What Mosaic GPU's compiles say of each kernel, what the templates' resource models are checked against.
A compile (`compiled`, kernel-templates.md §7) reads each kernel's registers a thread and spilled bytes from
its executable's binary (`binaries`): a launch whose kernel spills is refused (`refused`), its program
lowered again with the next config its derivation's own rule takes, until none spills or none is left
(`settled`), each refusal a model miss (`misses`). The CPU suite's compile gate (tests/kernel_compile.py)
reads the binaries too. Each kernel's name carries the launch that traced it (`named`), so a binary names
its launch and config."""

import collections
import contextlib
import contextvars
import dataclasses
import functools
import hashlib
import inspect
import json
import logging
import operator
import os
import re
import threading
from collections.abc import Callable, Hashable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from typing import TYPE_CHECKING, Protocol, overload

import jax
import jax.numpy as jnp
import numpy as np
from jax.core import ShapedArray

from dew import _builds, _cache, _facts, _files, communicators
from dew._code import op_provenance, provenance_code
from dew._devices import deterministic_ops_requested
from dew._records import JSON
from dew.algebra import records
from dew.algebra.records import RECORDS_HELD
from dew.nn.kernels import generation, targets
from dew.nn.kernels.templates import assemblers, compiling, lowerings
from dew.nn.kernels.templates.assembled import (
    SERIALIZED,
    Binary,
    binaries,
    carried_entries,
    decoded_entry,
    executable_thunks,
    kernel_of,
    launch_name,
)

if TYPE_CHECKING:
    import tokamax
    from jax.extend import core as jax_core

    from dew.nn.kernels.lowered import KernelCall
    from dew.nn.kernels.options import PriceContext
    from dew.nn.kernels.templates.resources import RegisterModel
    from dew.nn.kernels.tuning import KernelOp

SHARED_REFUSED = re.compile(r"Shared memory size limit exceeded: requested (\d+)")
"""XLA's refusal of a program one of whose Triton kernels asks more shared memory than a block holds,
which names no kernel (`shared_asked`)."""


def shared_asked(error: BaseException) -> int | None:
    """The shared bytes a Triton kernel of a program XLA refused asked past a block, or None where `error`
    is not that refusal: the one reading of XLA's text (`kept`, `tuning`'s fitting, the compile-only
    harness)."""
    asked = SHARED_REFUSED.search(str(error))
    return None if asked is None else int(asked.group(1))


_log = logging.getLogger("dew.kernels")


@dataclasses.dataclass(frozen=True)
class Launch:
    """A template launch as it traced: its identity apart from its config (`_identity`), its op's name and
    its config, none of its traced values; and the share of its tile grid its tails pad
    (`tuning.KernelOp.padded`), None where its op states none."""
    identity: str
    op: str
    config: Hashable
    padded: float | None = None
    kernels: dict[str, "RegisterModel"] = dataclasses.field(default_factory=dict, compare=False)
    """Register model each kernel the launch traced stated when named (`named`'s `model`), keyed by its name
    less the launch's suffix (`kernel_of`'s): the launch's stated register allocation, whose producer the
    compile gate checks its emission lowers to."""
    emitted: Callable[[Hashable, str], Hashable] | None = dataclasses.field(default=None, compare=False)
    """What each kernel's emission reads of a config it is emitted at (`config`, or a level of it the launch
    runs a call at, `forming`'s `at`), by its name (`tuning.KernelOp.emitted`)."""
    reverse: bool = dataclasses.field(default=False, compare=False)
    """Whether it traced as reverse mode runs it (`pulled`), the form its certification compiles
    (`certified`): a kernel's own entry (`named`) its trace's, the launch's its first trace's."""
    provenance: frozenset[str] | None = dataclasses.field(default=None, compare=False)
    """The modules of Dew's whose code its records key on (`_provenance`), None for the whole package's."""


@dataclasses.dataclass
class _Pending:
    """The launch tracing now. Its identity is evaluated only if a Mosaic kernel asks for its name;
    bound arguments live in this tracing scope, never in the process's launch registry."""
    identity: Callable[[], str]
    op: str
    config: Hashable
    padded: Callable[[], float | None]
    emitted: Callable[[Hashable, str], Hashable]
    digest: str | None = None
    reverse: bool = False
    provenance: Callable[[], frozenset[str] | None] = lambda: None
    identified: str | None = None
    """Its identity once asked (`_identity_of`), held for the launch's other askers."""
    called: dict[str, list[str]] = dataclasses.field(default_factory=dict)
    """The programs of the hooks each kernel it named called in its body, in order, by the kernel's digest
    (`hook_called`)."""
    kernels: list[str] = dataclasses.field(default_factory=list)
    """The names' digests of the kernels it named (`named`)."""
    provenanced: tuple[frozenset[str] | None] | None = None
    """Its provenance once asked (`_provenance_of`), held as `identified` is."""
    stated: bool = True
    """Whether its identity and config are the launch's own: not a pullback's read back from a digest another
    launch took first (`relaunching`), whose kernels no store serves (`_KERNELS`)."""
    entered: contextvars.Context = dataclasses.field(default_factory=contextvars.copy_context)
    """The context its caller entered it in: the state its kernels' bodies are traced from beside its
    identity, without what the launch sets as it traces them (`_context_of`)."""
    context: "tuple[PriceContext | None] | None" = None
    """Its portable trace state once asked (`_context_of`), held as `identified` is."""


_TRACING: contextvars.ContextVar[_Pending | None] = _cache.untraced(
    contextvars.ContextVar("tracing_launch", default=None))
"""The pending launch whose Mosaic kernels acquire their digest through `named`. Untraced so
`options.trace_context` leaves it out: kernels it names are keyed by their launch's identity wherever a
trace is held (`tuning.lowered_once`), and a held `_Pending` would pin its launch's arguments."""
_NAMING: contextvars.ContextVar[list | None] = _cache.untraced(
    contextvars.ContextVar("kernel_naming", default=None))
"""The kernels named within a `naming` block, in order, as `named` was asked and answered."""
_BODY: contextvars.ContextVar[str | None] = contextvars.ContextVar("held_body", default=None)
"""The body a held trace traces (`held_body`), which a kernel whose call carries its launch is named by."""
_READ: contextvars.ContextVar[list | None] = contextvars.ContextVar("launch_read", default=None)
"""Each read of the launch tracing within a `reading_launch` block but its carried kernels' names, calls."""


@contextlib.contextmanager
def naming() -> Iterator[list[tuple[str | None, "RegisterModel | None", bool, str | None]]]:
    """Each kernel named within the block (`named`): the name, model and carriage it was asked with and the
    name it took, which a held trace names again as it is bound for another launch (`renamed`)."""
    names: list = []
    token = _NAMING.set(names)
    try:
        yield names
    finally:
        _NAMING.reset(token)


@contextlib.contextmanager
def held_body(body: str) -> Iterator[None]:
    """Within the block, a kernel whose call carries its launch (`named`'s `carried`: a Mosaic GPU call's
    metadata, `launch_metadata`) is named by `body` and the capacities of the target it is for, in place of
    its launch's identity: what a held trace's kernels read (`tuning.lowered_once`'s function and operand
    types), so launches whose kernels read alike name them alike and share one held trace, each call carrying
    its own launch (`recalled`) and each binary read back to it (`Binary.launched`). A launch tracing within
    it names its own kernels (`launching`)."""
    token = _BODY.set(f"{_hardware(generation.gpu_target())!r}|{body}")
    try:
        yield
    finally:
        _BODY.reset(token)


@contextlib.contextmanager
def reading_launch() -> Iterator[list]:
    """Each read of the launch tracing within the block but its carried kernels' names and their calls'
    metadata (`held_body`): a kernel named for the launch (a Triton kernel's, whose call carries none) or its
    digest asked (`launch_digest`), which a trace holding it is that launch's alone."""
    read: list = []
    token = _READ.set(read)
    try:
        yield read
    finally:
        _READ.reset(token)


def read_launch() -> None:
    """A read of the launch tracing, recorded where a `reading_launch` block records them: a held trace's
    nested launch run itself or holding its own launch's trace (`tuning.lowered_once`), which the trace
    holding it reads too."""
    if (read := _READ.get()) is not None:
        read.append(True)


@contextlib.contextmanager
def replayed() -> Iterator[None]:
    """Within the block, no launch traces and none is judged: the state a held trace is kept under
    (`tuning.lowered_once`), which reads the launch tracing it only as it names its kernels and carries the
    launch on their calls: its key holds the launch (`launch_identity`) where the trace reads it past its
    carried kernels (`reading_launch`), so a held trace is the launch's own, its names replayed as it is bound
    (`renamed`). A judge (`judging`) steps a launch's derivation, whose config the held trace's key holds
    already: a case judged anew takes the traces its earlier runs held."""
    tracing, form, naming = _TRACING.set(None), _FORM.set(((), None)), _NAMING.set(None)
    try:
        with _cache.KERNEL_JUDGED(None):
            yield
    finally:
        _NAMING.reset(naming)
        _FORM.reset(form)
        _TRACING.reset(tracing)


def renamed(names: Sequence[tuple[str | None, "RegisterModel | None", bool, str | None]]) -> tuple | None:
    """The kernels a held trace named (`naming`) named again for the launch tracing now, each registered on
    it as `named` registers a kernel traced afresh; None where each takes the name it took, else their names
    now: a kernel taking another reads what the trace's key leaves out (a nested launch's part of its config,
    `tuning.lowered_once`), so the trace is no body of this launch's."""
    now = tuple(named(name, model=model, carried=carried) for name, model, carried, _ in names)
    return None if now == tuple(took for *_, took in names) else now


_FORM: contextvars.ContextVar[tuple[Hashable, Hashable]] = contextvars.ContextVar("kernel_form",
                                                                               default=((), None))
"""The form of the kernel tracing and the config it is emitted at (`forming`)."""


@contextlib.contextmanager
def forming(form: Hashable, at: Hashable = None) -> Iterator[None]:
    """Within the block, the kernels traced are of `form`, what their emission reads beside their launch's
    config (`tuning.lowered_once`: static arguments the config does not carry, a forward's keeping its
    inverses for a backward or not), emitted `at` a config, the launch's own where None or a level of it
    a call runs at (a training config's forward tiles): their names hold what their emission reads of it
    (`named`), so a launch tracing one kernel at two levels of its config names two."""
    token = _FORM.set((form, at))
    try:
        yield
    finally:
        _FORM.reset(token)


_KERNELS: dict[str, tuple[str, frozenset[str] | None] | None] = {}
"""Each kernel name `named` gave in this process, by that name: the full digest of all its body is traced from
(its launch's identity, the part of its config its emission reads, its form, its own name and the portable
state its launch was entered in, `_context_of`) and the modules of Dew's whose code it runs
(`Launch.provenance`). None for a name two kernels traced from other inputs took (the 40 bits of `_digest` a
name holds being shared), or one traced in a state no process can state: no lowering or count of a kernel
of that name is served or kept (`kernel_identity`)."""

_LAUNCHED: dict[str, tuple[str, Hashable, bool] | None] = {}
"""Each launch digest `launch_digest` gave in this process, by it: the identity, config and mode of the launch
it gave it, None where launches of two took it (the 40 bits of `_digest`), whose kernels a pullback traces
for it (`relaunching`) no store serves."""


def unnamed(value) -> bool:
    """Whether `value` reaches, as `tuning.holdable` walks it (a partial's parts, a function's defaults, a
    tuple's or frozenset's items, an unchangeable mapping's, a dataclass's fields, a prepared hook's source),
    a function its module and qualified name do not name alone: a local function or a lambda (`<` in its
    name), which a form's structural key (`forming`, `terms.parameter_key`) reads by that name, where its
    launch's identity reads it by what it computes (`tuning.KernelOp.identified`)."""
    from dew.nn.kernels.tuning import Prepared

    parts, seen = [value], set()
    while parts:
        part = parts.pop()
        if id(part) in seen:
            continue
        seen.add(id(part))
        if isinstance(part, functools.partial):
            parts += [part.func, *part.args, *part.keywords.values()]
        elif inspect.isfunction(part):
            if "<" in part.__qualname__:
                return True
            parts += [*(part.__defaults__ or ()), *(part.__kwdefaults__ or {}).values()]
        elif type(part) is targets.Frozen:
            parts += [*part.keys(), *part.values()]
        elif isinstance(part, (tuple, frozenset)):
            parts += list(part)
        elif isinstance(part, Prepared):
            parts.append(part.source)
        elif dataclasses.is_dataclass(part) and not isinstance(part, type):
            parts += [getattr(part, field.name, None) for field in dataclasses.fields(part)]
    return False


_LAUNCHES: dict[str, Launch] = {}
"""Each launch this process traced, by its digest, for the process's life: a program's compile (`compiled`)
and a pullback's trace (`relaunched`) read launches whenever they come, and JAX hands a cached trace back
without tracing it again, so no trace states when its launches are read last."""
_CALLED: dict[str, frozenset[str]] = {}
"""The programs of the hooks each kernel's body called, by the kernel's digest, as its first trace that
called any recorded them (`_called_alike`; row 14179: a hook's identity at the tile its kernel calls it)."""
Refused = tuple[str, tuple[str, ...] | None]
"""A kernel a compile refused, by its name, and the roles its spill stood in where the compile read them
(`Binary.spilled_in`: `()` read and spilling none, its warpgroup MMAs serialized alone; None unread): one
record of both, a kernel once (`_record` joins its roles), so whatever keys, copies or hands on a refusal
(`derivation_inputs`, `_proposing`, `refusal_snapshot`) carries what a launch's ladder steps by."""


@dataclasses.dataclass
class _Registry:
    """Each (launch identity, config) a compile refused (`compiled`: its kernel spilled), by its kernels that
    spilled with their roles (`Refused`), and each miss, the latest `RECORDS_HELD`."""
    refused: dict[tuple[str, Hashable], frozenset[Refused]] = dataclasses.field(default_factory=dict)
    missed: collections.deque["Miss"] = dataclasses.field(
        default_factory=lambda: collections.deque(maxlen=RECORDS_HELD))
    kept: set[tuple[str, Hashable]] = dataclasses.field(default_factory=set)
    """Each refusal (`refused`'s key) its launch's derivation offers again past it (`keep_refusal`): a program
    traced or lowered afresh launches it again, so none is asked for it (`refused_in`, `settled`); dropped as
    its launch is refused at another config (`_entered`), which may change what it offers."""
    by_launch: dict[str, frozenset] = dataclasses.field(default_factory=dict)
    """`refusals_of`'s answers by launch identity, each dropped as a refusal of its launch is recorded: read
    for every config a derivation weighs, each answer otherwise gathered from every launch's refusals."""


@dataclasses.dataclass
class Recorded(records.Recorded):
    """The misses recorded within a `recording` scope beside the algebra's rewrites, pass timings and stored
    lookups (`dew.algebra.records.Recorded`), every one: one search's own, which its plan reports."""
    missed: list["Miss"] = dataclasses.field(default_factory=list)


_RECORDING: contextvars.ContextVar[tuple[Recorded, ...]] = _cache.untraced(contextvars.ContextVar("recording",
                                                                                                  default=()))
"""The `recording` scopes open in this context, innermost last."""


_PROCESS = _Registry()
"""The process's registry, every thread's. A shared executable cache does not share these decisions:
only an explicitly handed plan seeds them, after validating its program and target."""
_SCOPE: contextvars.ContextVar[_Registry | None] = _cache.untraced(
    contextvars.ContextVar("refusals_scope", default=None))
"""A `refusals` scope's own registry, in its context alone: a trace reads it only through its facts
(`refusals_of`, `refusal_snapshot`, under `_GUARD`), so a held trace's key leaves it out (`_cache.untraced`);
walking its records would race a compile worker filling them, and a first lookup would stale the key."""
_GUARD = threading.RLock()
"""Serializes the registries' reads and updates between threads."""


def _registry() -> _Registry:
    return _SCOPE.get() or _PROCESS


@dataclasses.dataclass(eq=False)
class Reading:
    """The refusals a trace reads (`reading`): those in effect as it began and those it records itself
    since, never another thread's recorded into the registry it shares as it traces (JAX's trace cache
    would hold that refusal as its own). A `frozen` one takes none of its own: a refusal recorded within
    it ends its trace (`ReadingRefused`)."""
    refused: dict[tuple[str, Hashable], frozenset[Refused]]
    frozen: bool = False
    by_launch: dict[str, frozenset] = dataclasses.field(default_factory=dict)


class ReadingRefused(BaseException):
    """A refusal recorded within a frozen reading (`reading`'s `frozen`: a held jit's trace), recorded into
    the registry: the trace ends here, before JAX's trace cache takes the program the refusal would make
    under the refusals its jit is held for, and its caller traces afresh by a jit of its own. Not an
    `Exception`: no handler on the way takes it for a launch's failure."""


_READING: contextvars.ContextVar[Reading | None] = _cache.untraced(
    contextvars.ContextVar("refusals_read", default=None))
"""The `reading` a trace in this context reads its refusals from, None outside one."""


@contextlib.contextmanager
def reading(entries: tuple, *, frozen: bool = False) -> Iterator[Reading]:
    """A trace's reads of the refusals (`refusals_of`, `refusal_snapshot`) answered from `entries` (a
    `refusal_snapshot` snapshot) and those it records itself within, for as long as it traces; `frozen`, none
    of its own, a refusal recorded within it ending its trace (`ReadingRefused`). One within a frozen one is
    frozen too: a trace inside a held jit's makes part of its program."""
    outer = _READING.get()
    frozen = frozen or (outer is not None and outer.frozen)
    refused = {(identity, config): kernels for identity, config, kernels in entries}
    held = Reading(refused, frozen)
    token = _READING.set(held)
    try:
        yield held
    finally:
        _READING.reset(token)


class Exhausted(ValueError):
    """A derivation that finds no config left for a launch (`base.Unfitted`): a relowering after a spill
    that ends so refuses the program (`compiled`), which no compile keeps spilling."""


class Uninspected(RuntimeError):
    """A program XLA compiled whose kernels' binaries could not be read (`_refused_binaries`), its cause the
    reading's error: never a program found spilling nothing, nor a refusal of its compile (a device memory
    miss among them), so a caller weighing whether a program fits reads only its compile's own failures."""


@dataclasses.dataclass(frozen=True)
class Miss:
    """A kernel its compile refused (`Binary.refused`: spilling, or its warpgroup MMAs serialized), or a
    program whose block XLA refused (`compiled`): its kernel's name, its launch's op and config (None where
    no launch of this process traced it), its registers and per-thread spill bytes (`Binary.spills`) or the
    shared bytes it asked (`shared`), and whether its launch's config was refused and its program lowered
    again (`stepped`)."""
    kernel: str
    op: str | None
    config: Hashable | None
    registers: int | None
    spilled: int | None
    stepped: bool
    shared: int | None = None
    serialized: tuple[str, ...] = ()
    """The codes of ptxas's notes of its warpgroup MMAs serialized (`SERIALIZED`), a reason it was refused
    beside a spill (`spilled`)."""
    modelled: int | None = None
    """The registers a consumer thread holds as its launch's model stated them (`RegisterModel.registers`,
    `named`), beside the assembler's (`registers`); None where its launch stated none."""

    @property
    def reason(self) -> str:
        """Why its kernel was refused, as a log and a plan state it."""
        if self.shared is not None:
            return f"its block asks {self.shared} shared bytes"
        reasons = ([f"spills {self.spilled} bytes"] if self.spilled else []) + (
            [f"serializes its warpgroup MMAs ({', '.join(self.serialized)})"] if self.serialized else [])
        return " and ".join(reasons) or "is refused"


def _identity(op, arguments: "tokamax.BoundArguments", target: "targets.GpuTarget | None") -> str:
    """A launch's identity apart from its config, the same in every process: its op as its picks name it
    (`tuning._identity`) and its arguments exactly, its arrays by their own shapes and dtypes (no key's
    bucket: two launches a key shares compile two kernels), its hooks, the op's and its arguments', by what
    they compute (`tuning.KernelOp.identified`: every launch reads it, so it traces nothing), and the
    capacities of the `target` it is for that size its generated program (None for no GPU's). Clock rates
    are not code inputs once its config is chosen: an attached device and its compile-only target may
    report different rates while emitting exactly that config."""
    def described(name, value):
        if name in op.HOOKS:
            return op.identified(name, value)
        return jax.tree.map(lambda leaf: (tuple(leaf.shape), str(leaf.dtype)) if hasattr(leaf, "dtype")
                            and hasattr(leaf, "shape") else leaf, value)
    # The tuner imports this module: read at a call.
    from dew.nn.kernels import tuning

    operands = tuple((name, described(name, value)) for name, value in sorted(arguments.arguments.items()))
    return repr((_hardware(target), tuning._identity(op), operands))


def _hardware(target: "targets.GpuTarget | None") -> tuple:
    """The capacities of `target` that size a launch's generated program (`_identity`, `held_body`): its
    generation, multiprocessors and shared memory; the device's generation for no GPU's."""
    return ((generation.device_generation(),) if target is None else
            (target.generation, target.multiprocessors, target.shared_limit))


def _digest(text: str) -> str:
    return hashlib.blake2b(text.encode(), digest_size=5).hexdigest()


@contextlib.contextmanager
def launching(op, arguments: "tokamax.BoundArguments", config: Hashable) -> Iterator[None]:
    """Within the block, the kernels a template's launch traces carry its digest in their names (`named`),
    the same in every process, and their binaries name the launch (`Binary.launched`, `traced`)."""
    token = _TRACING.set(_Pending(lambda: _identity(op, arguments, generation.gpu_target()),
                                  type(op).__name__, config,
                                  lambda: op.padded(arguments, config), op.emitted,
                                  reverse=_reversed(op),
                                  provenance=lambda: op_provenance(op, arguments.arguments)))
    body, read = _BODY.set(None), _READ.set(None)
    try:
        yield
        _called_alike(_TRACING.get())
    finally:
        _READ.reset(read)
        _BODY.reset(body)
        _TRACING.reset(token)


def hook_called(digest: str) -> None:
    """The program of a hook a launch's body called, at the operands it called it with (`tuning.called`), on
    the launch tracing (`launching`), for the kernel it last named, whose body traces after its name (Pallas
    takes a kernel's name before its body traces); nothing outside a launch, or before its first kernel."""
    if (pending := _TRACING.get()) is not None and pending.kernels:
        pending.called.setdefault(pending.kernels[-1], []).append(digest)


def _called_alike(pending: "_Pending | None") -> None:
    """Each kernel `pending` named whose body called hooks, the programs they ran at their call tiles
    (`hook_called`) held by its name (`_CALLED`), a kernel another trace named alike refused where its own
    body called a program there that its first trace did not: two hooks alike at the tile their identity is
    read at (`tuning.KernelOp.identified`) and apart at the tile the kernel calls them at, whose name,
    certification and refusals would be one launch's (row 14179). Each kernel's own calls, never its
    launch's: two launches sharing a kernel apart from their others (a config's rungs, a body two launches
    hold) were refused as two hooks. Which programs, never how often: JAX holds a body's inner traces (a
    loop's, a branch's) by their function and operands, so a later trace of one kernel calls a hook as
    few times as it traces afresh (a scanned decoder's step after its plain one called one program twice,
    then once, and was refused). A trace replaying a held body, which calls no hook again, holds what its
    first trace did."""
    if pending is None:
        return
    with _GUARD:
        for own, calls in pending.called.items():
            held = _CALLED.setdefault(own, frozenset(calls))
            if not held.issuperset(calls):
                raise NotImplementedError(
                    f"{pending.op}'s kernel {own} calls its hooks at programs another launch of the same "
                    "identity called apart: two hooks alike where their identity is read, unlike at the "
                    "tile its kernel calls them")


@contextlib.contextmanager
def relaunched(digest: str | None) -> Iterator[None]:
    """Within the block, kernels traced carry the name of the launch `digest` names, as `launching`'s do, so
    a launch's derivative traced after its forward's scope ended (a custom VJP's backward, which JAX traces
    on its pullback) is named for that launch and a compile's report of its kernels refuses it (`refused_at`).
    A digest this process traced no launch under, or None, names nothing."""
    if digest is None or (launch := _LAUNCHES.get(digest)) is None:
        yield
        return
    assert launch.emitted is not None
    with _GUARD:
        stated = _LAUNCHED.get(digest) == (launch.identity, launch.config, launch.reverse)
    token = _TRACING.set(_Pending(lambda: launch.identity, launch.op, launch.config, lambda: launch.padded,
                                  launch.emitted, digest, launch.reverse, lambda: launch.provenance,
                                  stated=stated))
    body, read = _BODY.set(None), _READ.set(None)
    try:
        yield
    finally:
        _READ.reset(read)
        _BODY.reset(body)
        _TRACING.reset(token)


@overload
def named(name: str, *, model: "RegisterModel | None" = None, carried: bool = False) -> str: ...


@overload
def named(name: None, *, model: "RegisterModel | None" = None, carried: bool = False) -> str | None: ...


def named(name: str | None, *, model: "RegisterModel | None" = None, carried: bool = False) -> str | None:
    """A kernel's name carrying its identity within the launch tracing it (`launching`; `kernel` for an
    unnamed one), as is where none is: the digest of the launch's identity, the config its emission reads
    (`tuning.KernelOp.emitted`) and its form (`forming`), so a kernel a launch change leaves alone keeps its
    name, module and compiles. A Mosaic GPU call carries the launch as metadata (`launch_metadata`,
    `carried`): within a held trace (`held_body`) its kernel is named by the trace's body in place of its
    launch's identity, launches alike sharing it; a kernel whose call carries none is read back to its launch
    by name alone, the launch's digest wherever it reads the whole config in no form. A given register `model`
    is recorded on that launch (`Launch.kernels`)."""
    took = _named(name, model, carried)
    if (names := _NAMING.get()) is not None:
        names.append((name, model, carried, took))
    return took


def _named(name: str | None, model: "RegisterModel | None", carried: bool) -> str | None:
    digest = _tracing_digest()
    if digest is None:
        return name
    kernel = name or "kernel"
    pending = _TRACING.get()
    assert pending is not None
    # Read from the launch tracing, never through its registry entry: a digest two launches took holds the
    # first one's.
    identity, provenance = _identity_of(pending), _provenance_of(pending)
    form, at = _FORM.get()
    part = pending.emitted(pending.config if at is None else at, kernel)
    # Within a held trace (`held_body`) its body names the kernel in place of its launch's identity.
    body = _BODY.get() if carried else None
    if not carried:
        read_launch()
    traced = f"{identity if body is None else body}|{part!r}|{form!r}"
    own = _digest(traced)
    took = launch_name(kernel, own)
    context = _context_of(pending)
    stated = None if context is None or not pending.stated else (
        hashlib.sha256(f"{traced}|{kernel}|{context!r}".encode()).hexdigest(), provenance)
    with _GUARD:
        launch = _LAUNCHES[digest]
        if model is not None:
            launch.kernels[kernel] = model
        pending.kernels.append(own)
        _KERNELS[took] = stated if _KERNELS.get(took, stated) == stated else None
        # The kernel's identity names its launch too (`traced`), for a reader holding its name alone, in the
        # mode it traced in; a body's name its body (`held_body`), one identity whichever launch named it.
        _LAUNCHES.setdefault(own, dataclasses.replace(launch, reverse=pending.reverse,
                                                      identity=identity if body is None else body))
    return took


def named_here(name: str) -> bool:
    """Whether `name` is a kernel's name `named` gave in this process to kernels traced from one identity
    alone (`_KERNELS`): its launch's identity, the part of its config its kernel's emission reads, its form
    and the state its trace read, which the kernel's body is traced from."""
    with _GUARD:
        return _KERNELS.get(name) is not None


def kernel_identity(name: str) -> str | None:
    """What decides the body of the kernel this process named `name` (`named`), the same in every process:
    the full digest of all it is traced from (`_KERNELS`) and of Dew's code it runs (`provenance_code`). None
    for a name `named` gave no kernel, or gave kernels traced from other inputs, or in a state no process can
    state: no store serves or keeps what a body of that name made."""
    with _GUARD:
        stated = _KERNELS.get(name)
    if stated is None:
        return None
    traced, provenance = stated
    return hashlib.sha256(json.dumps([traced, provenance_code(__name__, provenance)]).encode()).hexdigest()


def _context_of(pending: _Pending) -> "PriceContext | None":
    """`pending`'s portable trace state (`options.price_context`) in the context its caller entered it in,
    evaluated once a launch; None where it holds a state no process can state."""
    # The options module imports this one: read at a call.
    from dew.nn.kernels import options

    if pending.context is None:
        pending.context = (pending.entered.run(options.price_context),)
    return pending.context[0]


def _provenance_of(pending: _Pending) -> frozenset[str] | None:
    """`pending`'s provenance (`op_provenance`), evaluated once a launch."""
    if pending.provenanced is None:
        pending.provenanced = (pending.provenance(),)
    return pending.provenanced[0]


def _identity_of(pending: _Pending) -> str:
    """`pending`'s identity (`_identity`), evaluated once a launch."""
    if pending.identified is None:
        pending.identified = pending.identity()
    return pending.identified


def launch_identity() -> bytes:
    """The launch tracing (`launching`) but its config: its identity and mode, as `launch_digest` reads them.
    Its held trace is kept by this beside the part of its config its kernels read (`tuning.lowered_once`),
    so launches of configs alike in that part share it; none where no launch traces."""
    pending = _TRACING.get()
    if pending is None:
        return b""
    return _digest(f"{_identity_of(pending)}{'|reverse' if pending.reverse else ''}").encode()


def recalled(jaxpr: "jax_core.Jaxpr", caller: bytes, launched: bytes) -> "jax_core.Jaxpr":
    """`jaxpr`, a held trace a launch of digest `caller` made (`launch_metadata`), its Mosaic GPU calls
    carrying the launch `launched` instead (`plgpu.CompilerParams.metadata`, which their binaries name their
    launch by, `Binary.caller`): a held trace bound for another launch whose kernels read alike (`renamed`),
    so a kernel of it refused refuses that launch; itself where they are one launch. Its calls within a
    call's or a loop's program are recalled too; a kernel's own body holds no call."""
    from jax.experimental.pallas import mosaic_gpu as plgpu

    from dew.nn import programs

    if caller == launched:
        return jaxpr

    # Each program and call rebuilt only where a call within it is recalled (`programs.with_bodies`), so the
    # rest stay the held trace's own.
    def equation(eqn):
        compiler = eqn.params.get("compiler_params")
        if isinstance(compiler, plgpu.CompilerParams):
            if compiler.metadata != caller:
                return eqn
            return eqn.replace(params={**eqn.params,
                                       "compiler_params": dataclasses.replace(compiler, metadata=launched)})
        params = programs.with_bodies(eqn.params, program)
        same = all(params[name] is value for name, value in eqn.params.items())
        return eqn if same else programs.with_bodies_of(eqn, params)

    def program(inner):
        eqns = [equation(eqn) for eqn in inner.eqns]
        return inner if all(map(operator.is_, eqns, inner.eqns)) else programs.with_equations(inner, eqns)

    return program(jaxpr)


def launch_metadata() -> bytes:
    """The launch tracing (`launching`) as its kernels' calls carry it beside their names (`named`): its
    digest as a Mosaic GPU call's caller metadata (`plgpu.CompilerParams.metadata`), kept in its compiled
    call's serialization (`Binary.caller`), not its module's, so no lowering or compile of the kernel reads
    it; none where no launch traces."""
    digest = _tracing_digest()
    return b"" if digest is None else digest.encode()


def kernel_modules(calls: Iterable["KernelCall"]) -> dict[str, str]:
    """Each Mosaic GPU call's module (its kernel hash, `KernelCall.config`) by its kernel's name and launch,
    one kernel a name and launch (`lowered.kernel_bodies`)."""
    from dew.nn.kernels.lowered import kernel_bodies

    return {name: call.config
            for name, call in kernel_bodies(call for call in calls if call.kind == "mosaic_gpu").items()}


def _launched(identity: str, config: Hashable, reverse: bool) -> str:
    """The digest of the launch of `identity` at `config` (`launch_digest`): a kernel's identity in its
    default form (`named`), what its emission reads the whole config, its form none; a gradient's product's
    digest apart from its call's own, as its verdict is (`_held`)."""
    return _digest(f"{identity}|{config!r}|{()!r}{'|reverse' if reverse else ''}")


def launch_tracing() -> bool:
    """Whether a launch is tracing (`launching`), asked without its digest, whose identity a launch traces
    its own body to form (`launch_digest`): a span within that body asking it recursed without end."""
    return _TRACING.get() is not None


def launch_digest() -> str | None:
    """The digest of the launch tracing (`launching`), its identity, config and mode (`Launch.reverse`: a
    gradient's product or a call's own), which its calls carry beside their kernels' names
    (`launch_metadata`), or None where none is. The mode is the launch's alone: a kernel's name reads its
    launch's identity and config (`named`), the body both modes share, so a kernel whose call carries no
    caller names its launch's forward. Asked within a held trace, the trace reads its launch
    (`reading_launch`)."""
    read_launch()
    return _tracing_digest()


def _tracing_digest() -> str | None:
    """`launch_digest`, asked by this module's naming of a kernel and carriage of its call, which a held trace
    binds for each launch taking it (`held_body`, `recalled`)."""
    pending = _TRACING.get()
    if pending is None:
        return None
    if pending.digest is None:
        identity = _identity_of(pending)
        digest = _launched(identity, pending.config, pending.reverse)
        launch = Launch(identity, pending.op, pending.config, pending.padded(), emitted=pending.emitted,
                        reverse=pending.reverse, provenance=_provenance_of(pending))
        given = (identity, pending.config, pending.reverse)
        with _GUARD:
            _LAUNCHES.setdefault(digest, launch)
            _LAUNCHED[digest] = given if _LAUNCHED.get(digest, given) == given else None
        pending.digest = digest
    return pending.digest


def called(kernel: "KernelCall | Binary") -> Launch | None:
    """The launch that traced `kernel`, a call or a binary (`launched`, the digest of the launch that traced
    it); None where this process traced none."""
    return None if kernel.launched is None else traced(kernel.launched)


def traced(digest: str) -> Launch | None:
    """The launch this process traced under `digest`, its own or a kernel's identity within it (`named`, a
    report's `launch`), or None."""
    return _LAUNCHES.get(digest)


def derivation_inputs(op, arguments: "tokamax.BoundArguments", target
                      ) -> tuple[str, Hashable, frozenset[tuple[Hashable, frozenset[Refused]]], bool]:
    """What a launch's derivation of its config for `arguments` on `target` reads of the launch and its
    compiles: the launch's identity (`_identity`: the op, its arguments' shapes and dtypes, its hooks); the
    whole target, whose facts price its schedules; each config this context's compiles refused it with the
    roles its kernels spilled in (`refused`, `Refused`), so a refusal recorded after a derivation derives it
    again; whether the run asked XLA for deterministic ops, which a launch's legality reads, so a flag
    flipped within a process derives it again."""
    identity = _identity(op, arguments, target)
    return identity, target, refusals_of(identity), deterministic_ops_requested()


@_facts.traced_fact
def refusals_of(identity: str) -> frozenset[tuple[Hashable, frozenset[Refused]]]:
    """Each config this context's compiles refused the launch of `identity` (`_identity`), with the kernels
    refused at it and their roles (`Refused`): what a launch's derivation and legality read of the refusals,
    the one way a trace reads them (`traced_fact`), so a trace kept past a refusal of another launch holds."""
    with _GUARD:
        registry = _READING.get() or _registry()
        if (found := registry.by_launch.get(identity)) is None:
            found = registry.by_launch[identity] = frozenset(
                (config, kernels) for (launch, config), kernels in registry.refused.items()
                if launch == identity)
        return found


def refusals_at(op, arguments: "tokamax.BoundArguments", target: "targets.GpuTarget | None"
                ) -> frozenset[tuple[Hashable, frozenset[Refused]]]:
    """Each config a compile of this process refused `op`'s launch of `arguments` on `target` at, with the
    kernels refused there and their roles (`refusals_of` of its identity, its cached snapshot as is): the one
    reading of a launch's refusals, which `refused`, `refused_at` and `spilled_in` read at a config
    (`_refused_kernels`); a launch none of whose configs is refused reads as empty."""
    return refusals_of(_identity(op, arguments, target))


def _refused_kernels(found: frozenset[tuple[Hashable, frozenset[Refused]]], config: Hashable
                     ) -> frozenset[Refused]:
    """The kernels a launch's refusals (`refusals_at`) refused at `config`, none where it refused none."""
    return next((kernels for refused_config, kernels in found if refused_config == config), frozenset())


def refused(op, arguments: "tokamax.BoundArguments", config: Hashable,
            target: "targets.GpuTarget | None") -> bool:
    """Whether a compile of this process refused `op`'s launch of `arguments` at `config` on `target`: a
    kernel of it spilled or serialized its warpgroup MMAs (`refused_at`). A template's legality reads it, so
    its derivation takes the next config."""
    return bool(refused_at(op, arguments, config, target))


def refused_at(op, arguments: "tokamax.BoundArguments", config: Hashable,
               target: "targets.GpuTarget | None") -> frozenset[str]:
    """The names of `op`'s kernels a compile of this process refused at `config` for `arguments` on `target`
    (`Binary.refused`: spilling, or their warpgroup MMAs serialized): a launch of several kernels steps
    the one refused."""
    return names(_refused_kernels(refusals_at(op, arguments, target), config))


def names(kernels: Iterable[Refused]) -> frozenset[str]:
    """The names of refused `kernels` (`Refused`): what a refusal's readers step by, its roles aside."""
    return frozenset(kernel for kernel, _ in kernels)


def spilled_in(op, arguments: "tokamax.BoundArguments", config: Hashable,
               target: "targets.GpuTarget | None") -> dict[str, tuple[str, ...]]:
    """The roles each of `op`'s kernels a compile refused at `config` for `arguments` spilled in, by kernel
    name, as its refusal (`Refused`) states them: what a launch's ladder steps it by (row 6744). A kernel
    whose roles its compile left unread is absent; one read and spilling none (its warpgroup MMAs serialized
    alone) states `()`."""
    found = _refused_kernels(refusals_at(op, arguments, target), config)
    return {kernel: roles for kernel, roles in found if roles is not None}


Spilled = Iterable[str] | Mapping[str, tuple[str, ...] | None]
"""The kernels a refusal names (`refuse_launch`): their names, or each name with the roles its spill stood in
where its compile read them (`spilled`: `Binary.spilled_in`), kept with it (`Refused`) for its ladder."""


def spilled(binaries: Iterable["Binary"]) -> dict[str, tuple[str, ...] | None]:
    """The refused `binaries` as a refusal names them (`Spilled`): each kernel's name and roles."""
    return {binary.kernel: binary.spilled_in for binary in binaries}


def refuse_launch(op, arguments: "tokamax.BoundArguments", config: Hashable, kernels: Spilled) -> None:
    """`op`'s launch of `arguments` at `config` refused in this context, as a compile finding `kernels`
    spilling refuses it (`settled`), so its derivation takes the next config: a compile gate's refusal,
    which compiles a launch apart from `compiled`."""
    _refused_launch(_identity(op, arguments, generation.gpu_target()), config, kernels)


def _refused_launch(identity: str, config: Hashable, kernels: Spilled) -> None:
    """The launch of `identity` (`_identity`: its op, arguments and target) refused at `config`, as
    `refuse_launch` refuses it: a settle of launches certified aside records each by the identity it queued
    it under, whatever GPU is in effect as it drains (row 12031)."""
    roles = kernels if isinstance(kernels, Mapping) else {}
    _record((identity, config), None, frozenset((kernel, roles.get(kernel)) for kernel in kernels))


def keep_refusal(op, arguments: "tokamax.BoundArguments", config: Hashable) -> None:
    """`op`'s launch of `arguments` refused at `config` kept, in this context's registry: its derivation
    offers that config again past its refusal (`tuning.KernelOp.keeps`), so no program is traced or lowered
    afresh for it, its compile keeping its spill as a miss not stepped (`settled`). Keyed as `refuse_launch`
    keys the refusal it keeps."""
    _kept_launch(_identity(op, arguments, generation.gpu_target()), config)


def _kept_launch(identity: str, config: Hashable) -> None:
    """The launch of `identity` refused at `config` kept (`keep_refusal`), in this context's registry."""
    with _GUARD:
        _registry().kept.add((identity, config))


def _kept() -> frozenset[tuple[str, Hashable]]:
    """The refusals this context's registry keeps (`keep_refusal`)."""
    with _GUARD:
        return frozenset(_registry().kept)


_CERTIFYING: contextvars.ContextVar = _cache.read_as_fact(contextvars.ContextVar("certifying_device",
                                                                                   default=None))
"""The device a launch's derived config is certified on (`certified`) where a block names one
(`certifying`)."""

_TARGETED: contextvars.ContextVar = contextvars.ContextVar("certified_target", default=None)
"""The mesh a run targets (`targeting`), whose GPU a trace of the run outside any mesh certifies on."""


@dataclasses.dataclass(frozen=True)
class Certification:
    """A launch's config certified (`certified`): its op's name and config, whether as reverse mode runs it
    (`pulled`), each Mosaic GPU kernel it compiled alone, by its name and launch (`launch_name`): its module
    (the kernel hash a lowered call states, `KernelCall.config`, by which the program's compile reuses it,
    Mosaic compiling a module once a process) and its binary, and whether its verdict was read back from the
    picks' store (`stored`) rather than compiled here."""
    op: str
    config: Hashable
    pulled: bool
    kernels: dict[str, tuple[str, "Binary"]]
    stored: bool
    device: Hashable
    """The GPU it was certified on (`_certifying_device`, a `jax.Device`), whose assembler's answer it is."""

    @property
    def refused(self) -> tuple["Binary", ...]:
        """Its kernels the GPU's assembler refuses (`Binary.refused`)."""
        return tuple(binary for _, binary in self.kernels.values() if binary.refused)


_CERTIFIED: dict[tuple, Certification] = {}
"""Each launch certified (`certified`), by its identity, config, device and product."""

_UNCERTIFIED: dict[tuple, str] = {}
"""Each launch certification could not compile alone (`certified`), by its identity, config, device and
product: why."""


_JUDGED_ALIKE: contextvars.ContextVar[dict[tuple, tuple[dict, str | None]] | None] = _cache.untraced(
    contextvars.ContextVar("judged_alike", default=None))
"""Within `judged_alike`, each launch's compile alone (`certified`'s), by its key apart from its judge and the
placement it lowered on (`_certifying_placement`)."""


@contextlib.contextmanager
def judged_alike() -> Iterator[None]:
    """Within the block, a launch certified in turn under one judge (`judging`) and again under another,
    on the same placement, is lowered and compiled alone once: each later judge watches no compile
    (`Judge.compiling` over none, so it binds no dump) and remakes its own copy of that compile's kernels
    as its build assembles them (`Judge.__call__`), its verdict its own. A launch certified aside
    (`capture`) compiles as ever."""
    token = _JUDGED_ALIKE.set({})
    try:
        yield
    finally:
        _JUDGED_ALIKE.reset(token)


_PULLED: contextvars.ContextVar = contextvars.ContextVar("certified_pulled", default=False)
"""Whether a launch traced here runs as reverse mode runs it (`pulled`)."""


def pulling() -> bool:
    """Whether a launch traced here runs as reverse mode runs it (`pulled`)."""
    return _PULLED.get()


def _reversed(op) -> bool:
    """Whether `op`'s launch runs, and is certified and named, as reverse mode runs it: traced in a
    gradient's product (`pulled`) or a pulled op (`tuning.KernelOp.pulled`, its tuner's candidates certified
    outside a gradient's trace in `tuning._candidates`), of an op whose call carries its derivative."""
    return (_PULLED.get() or op.pulled) and op.CARRIES_DERIVATIVE


@contextlib.contextmanager
def pulled() -> Iterator[None]:
    """Within the block, a gradient's product is traced: a launch whose call carries its own derivative
    (`tuning.KernelOp.CARRIES_DERIVATIVE`) is certified as reverse mode runs it, forward and pullback
    (`certified`), the kernels a gradient runs where they are not its call's without one
    (`recurrence_chunk._per_product`). A launch whose derivative is its caller's (a port's raw launch
    inside its rule's custom VJP) is certified as it is called."""
    token = _PULLED.set(True)
    try:
        yield
    finally:
        _PULLED.reset(token)


@contextlib.contextmanager
def certifying(device) -> Iterator[None]:
    """Within the block, launches' derived configs are certified on `device` (`certified`): a compile-only
    GPU's, which a process attached to no GPU names for the target it compiles for."""
    token = _CERTIFYING.set(device)
    try:
        yield
    finally:
        _CERTIFYING.reset(token)


@dataclasses.dataclass(frozen=True)
class _AsideLaunch:
    """A launch certified aside (`certifying_aside`): what `certified` read of it, each reporting scope it
    was taken in (`_reporting`; its queueing's, then one per scope that took it again, each recording
    its one replay's verdict, row 12007), and its replay's kernels to come once its call was reached
    (`capture`), from a lowering the block reserved (`owned`) or another caller's it reads."""
    op: "KernelOp"
    arguments: "tokamax.BoundArguments"
    config: Hashable
    reverse: bool
    device: Hashable
    stored: str | None
    reporting: list[tuple]
    target: "targets.GpuTarget"
    """The GPU it was queued for, its identity's (`_identity`), which its derivation is read for as it
    settles (`_offered_again`), whatever GPU is in effect as the block drains."""
    kernels: Future | None = None
    owned: bool = False


@dataclasses.dataclass
class Aside:
    """The launches a block certified aside (`certifying_aside`), by `certified`'s key, compiling on its
    pool (`pool`, opened at the first launch it certifies, so a block capturing none reads no CPU quota and
    starts no thread); and each whose call the block's trace has not reached yet (`awaiting`), by its
    launch's digest (`launch_digest`) and mode: its `pending` key."""
    opened: ThreadPoolExecutor | None = None
    pending: dict[tuple, _AsideLaunch] = dataclasses.field(default_factory=dict)
    awaiting: dict[tuple[str, bool], tuple] = dataclasses.field(default_factory=dict)

    @property
    def pool(self) -> ThreadPoolExecutor:
        """The block's compile threads (`compile_threads`), opened here at the first launch it certifies."""
        from dew.nn.kernels.options import pallas_backends_imported

        with _GUARD:
            if self.opened is None:
                # Every Pallas backend imported before its threads trace beside this one.
                pallas_backends_imported()
                self.opened = ThreadPoolExecutor(compiling.compile_threads(),
                                                 thread_name_prefix="dew-certify")
            return self.opened


# Untraced (`_cache.untraced`): the block's pending launches change as it captures them, so a trace
# keyed on them would lower a later layer's calls apart from the first's, and a cold build would lower
# another program than a warm run.
_ASIDE: contextvars.ContextVar[Aside | None] = _cache.untraced(
    contextvars.ContextVar("certifying_aside", default=None))


@contextlib.contextmanager
def certifying_aside() -> Iterator[None]:
    """Within the block, a launch whose derivation has refused none of its configs is certified aside
    (`certified`): lowered as the trace reaches it (holding the GIL), compiled on `compile_threads` threads
    while the trace runs on (XLA and the GPU's assembler release the GIL), its config taken as holding until
    the block's end reads its compile (`_settled_aside`), in a settle recording its misses (`settling`),
    every compile waited for. A launch with a refusal certifies in turn (`tuning.KernelOp._certified`);
    every config the gates derive holds. The one way a caller certifies aside, its steps in order (row 12015);
    a lowering that relowers past a refusal settles wider (`lowered_aside`)."""
    with settling():
        with _aside_block() as aside:
            yield
        _settled_aside(aside)


@contextlib.contextmanager
def _aside_block() -> Iterator[Aside]:
    """A block certifying aside (`certifying_aside`) whose launches its caller settles (`_settled_aside`):
    its compiles' pool, each compile waited for as it ends."""
    aside = Aside()
    token = _ASIDE.set(aside)
    try:
        yield aside
    except BaseException:
        # Its captures, which no settle keeps once its trace raised, withdrawn: the next asking lowers afresh.
        _withdrawn_captures(aside.pending.items())
        raise
    finally:
        _ASIDE.reset(token)
        if aside.opened is not None:
            aside.opened.shutdown(wait=True)


@contextlib.contextmanager
def unblocked() -> Iterator[None]:
    """Within it, none of a block's state (launch tracing, aside, settle), as a launch's certification
    traced alone holds (`_lowered_launch`, `replay.replayed`): its trace neither drains the block's pending
    launches nor steps past its misses."""
    tracing, aside, settling = _TRACING.set(None), _ASIDE.set(None), _SETTLING.set(None)
    try:
        yield
    finally:
        _SETTLING.reset(settling)
        _ASIDE.reset(aside)
        _TRACING.reset(tracing)


def _settled_aside(aside: Aside) -> frozenset[tuple]:
    """Each launch `aside` certified, kept as `certified` keeps one and dropped from the block's pending: a
    launch whose kernels the assembler refuses refused (`refuse_launch`), so a trace that took its config is
    traced afresh (`settled_trace`) and a program lowered at it lowered afresh (`refused_in`), its misses kept
    for that retry to record (`settling`, which every caller settles within), unless its derivation offers
    the config again (`_offered_again`), which neither retries. The keys of those refused, kept ones aside."""
    settlement = _SETTLING.get()
    assert settlement is not None
    captured = list(aside.pending.items())
    try:
        return _settled_captures(aside, captured, settlement)
    except BaseException:
        # Every capture it took withdrawn where it raised (a replay's ValueError): none holds its replay's
        # closure, the next asking lowers afresh (a trace leaves its block first).
        _withdrawn_captures(captured)
        raise


def _withdrawn_captures(captured: Iterable[tuple[tuple, _AsideLaunch]]) -> None:
    """Each of `captured` the block reserved withdrawn where it is still under way (`lowerings.withdrawn`),
    another caller's left to it (a duplicate compile of a lowering still running)."""
    for key, each in captured:
        if each.kernels is not None and each.owned:
            lowerings.withdrawn(key, each.kernels)


def _settled_captures(aside: Aside, captured: list[tuple[tuple, _AsideLaunch]], settlement: "_Settlement"
                      ) -> frozenset[tuple]:
    """`_settled_aside`'s keeping of each of `captured`, in order, the keys of those refused."""
    refused = set()
    for key, each in captured:
        # A launch a derivation certified (a route's eligibility) and no trace called: no program holds it.
        if each.kernels is None:
            continue
        with _GUARD:
            aside.pending.pop(key, None)
            # One certified meanwhile (a refusal's ladder, `tuning.KernelOp._certified`; another caller's
            # drain): its verdict is this block's to apply to its own scopes, which that caller never held.
            done = _CERTIFIED.get(key)
        if done is not None:
            spilling = done.refused
            if not spilling:
                _progressed(key)
        else:
            try:
                kernels, lowered, read = each.kernels.result()
            except jax.errors.JaxRuntimeError as error:
                _uncertified_launch(key, each.op, each.config, error)
                continue
            # Its verdict stored by its tree's key and, compiled here, its kernels' (`_lowered_verdict_key`).
            stored = (each.stored,) if read else (each.stored, lowered)
            spilling = _kept_certification(key, each.op, each.config, each.reverse, kernels, stored,
                                           each.device, read=read).refused
        if spilling:
            with _GUARD:
                scopes = tuple(each.reporting)
            kept = True
            for reporting in scopes:
                # Refused in each scope its call was taken in, whatever scope drains it.
                with _reported_in(reporting):
                    _refused_launch(key[0], each.config, spilled(spilling))
                    kept = _offered_again(key[0], each) and kept
                # Held by the settle (`settling`) until a retry, under its own context, steps past it (row
                # 11786).
                settlement.deferred.append((key, Launch(key[0], type(each.op).__name__, each.config),
                                            tuple(spilling), reporting))
            # A trace afresh would take a kept one again (`keep_refusal`): none is asked for it.
            if not kept:
                refused.add(key)
    return frozenset(refused)


def _offered_again(identity: str, each: _AsideLaunch) -> bool:
    """Whether `each`'s launch, refused at its config in this context's registry, has its derivation offer
    that config again (`tuning.KernelOp.keeps`), read for the GPU it was queued for; kept where so."""
    with generation.as_target(each.target):
        offered = each.op.keeps(each.arguments, each.config)
    if offered:
        _kept_launch(identity, each.config)
    return offered


def settled_trace[T](trace: Callable[[], T], retrace: Callable[[], T]) -> T:
    """`trace()`'s value, within a block certifying aside the launches it reached settled before it lowers
    (`_settled_aside`, within `settling`), and traced afresh (`retrace()`, past any trace cache) while they
    refuse a config it took: it lowers once, at the configs its certification settled.
    Each trace runs in the caller's context, which JAX's trace cache keys on, so a program compiled ahead is
    found by its trace (row 11766); an abandoned trace's routes are withdrawn (`generation.withdrawn`), a
    nested program retraces past the refusal (`options.OuterProgram._nested`, row 11783), and a failed trace
    keeps the routes it reported. Outside such a block, or within a launch's held trace (`held_body`, whose
    caller's trace or compile settles the block: settled here, its config a static of the trace, its retrace
    stepped nothing and its settle recorded each miss unstepped), `trace()`'s."""
    aside = _ASIDE.get()
    if aside is None or _BODY.get() is not None:
        return trace()
    with settling():
        marks = generation.route_marks()
        value = trace()
        seen: set = set()
        while (refused := _settled_aside(aside)) and not refused <= seen:
            seen |= refused
            generation.withdrawn(marks)
            value = retrace()
    return value


def lowered_aside[T](lower: Callable[[], T], relower: Callable[[], T],
                     program: Callable[[T], jax.stages.Lowered | None]) -> T:
    """`lower()`'s value, the launches its trace reaches certified aside (`certifying_aside`; settled before
    lowering where traced through `settled_trace`, else at its end: `_settled_aside`), and `relower()`'s
    afresh while its program (`program`, None where it holds none) launches a config refused (`refused_in`)
    by its own certifications or another caller's committed after its trace took it, each refused launch's
    derivation stepping past its config to certify the next. A relowering relaunching a config refused
    before is its compile's to read (`settled`). Every lowering a compile point settles lowers through it."""
    with settling():
        # An abandoned lowering's routes withdrawn before the next (`settled_trace`'s: a prepare checks the
        # routes its programs report).
        marks = generation.route_marks()
        with _aside_block() as aside:
            value = lower()
        _settled_aside(aside)
        seen: set = set()
        while ((lowered := program(value)) is not None and (refused := refused_in(lowered))
               and not refused & seen):
            seen |= refused
            generation.withdrawn(marks)
            with _aside_block() as aside:
                value = relower()
            _settled_aside(aside)
    return value


@dataclasses.dataclass
class _Settlement:
    """A settle's misses (`_settled_aside`) by certification key and queueing scope, held until the launch
    holds at another config in that scope's registry (stepped) or the settle ends, recorded in their own
    scope either way (row 11786)."""

    scope: tuple
    deferred: list[tuple[tuple, Launch, tuple["Binary", ...], tuple]] = dataclasses.field(
        default_factory=list)

    def certified(self, key: tuple) -> None:
        """Its misses of `key`'s launch, device and mode at other configs, in this registry, stepped."""
        identity, config, *placement = key
        registry = _SCOPE.get()
        with _GUARD:
            past = [entry for entry in self.deferred
                    if entry[0][0] == identity and list(entry[0][2:]) == placement and entry[0][1] != config
                    and entry[3][0] is registry]
            self.deferred = [entry for entry in self.deferred if entry not in past]
        for _, launch, kernels, reporting in past:
            with _reported_in(reporting):
                _recorded([(None, binary, launch) for binary in kernels], stepped=True)

    def ended(self) -> None:
        """Its misses no certification stepped past recorded, not stepped."""
        with _GUARD:
            deferred, self.deferred = self.deferred, []
        for _, launch, kernels, reporting in deferred:
            with _reported_in(reporting):
                _recorded([(None, binary, launch) for binary in kernels], stepped=False)


def _reporting() -> tuple:
    """This context's `refusals` registry (None: the process's) and open `recording`s: what deferred work
    records (refusals and misses), not the algebra's records' scope (`dew.algebra.records`), which no deferred
    work records into; work that records a rewrite or a stored lookup carries that scope too."""
    return _SCOPE.get(), _RECORDING.get()


@contextlib.contextmanager
def _reported_in(reporting: tuple) -> Iterator[None]:
    """Within the block, refusals and misses recorded in `reporting` (`_reporting`'s)."""
    registry, recordings = reporting
    scope, recorded = _SCOPE.set(registry), _RECORDING.set(recordings)
    try:
        yield
    finally:
        _RECORDING.reset(recorded)
        _SCOPE.reset(scope)


_SETTLING: contextvars.ContextVar[_Settlement | None] = _cache.untraced(
    contextvars.ContextVar("settling_aside", default=None))


@contextlib.contextmanager
def settling() -> Iterator[None]:
    """A settle of blocks certifying aside and its retries (`_Settlement`), its misses recorded as it ends,
    even where it raises; within another of the same scope, the enclosing one's."""
    scope = (id(_registry()), *map(id, _RECORDING.get()))
    enclosing = _SETTLING.get()
    if enclosing is not None and enclosing.scope == scope:
        yield
        return
    settlement = _Settlement(scope)
    token = _SETTLING.set(settlement)
    try:
        yield
    finally:
        _SETTLING.reset(token)
        settlement.ended()


@contextlib.contextmanager
def targeting(mesh: jax.sharding.Mesh) -> Iterator[None]:
    """Within the block, a trace outside any mesh certifies as one under `mesh` does (`_certifying_device`):
    a run's trace outside its mesh (its start's, `Trainer._started`) on the GPU the run targets, not the
    host's own, which would certify the step's trace again on the mesh's (row 6824)."""
    token = _TARGETED.set(mesh)
    try:
        yield
    finally:
        _TARGETED.reset(token)


def certified(op, arguments: "tokamax.BoundArguments", config: Hashable) -> tuple["Binary", ...] | None:
    """`op`'s kernels at `config` for `arguments` the GPU's assembler refuses (`Binary.refused`: spilling, or
    warpgroup MMAs serialized): each launch compiled alone before its program, its binaries (`binaries`) by
    the plugin's own compiler for the device the process compiles for (`_certifying_device`), reused by its
    program's compile (Mosaic compiles a module once a process). A launch's derivation takes a spilling
    config's next (`tuning.KernelOp.taken`); a Triton launch XLA refuses alone for a block past the GPU's is
    refused (`_launch_binaries`). None compiling for no GPU or for an interpreted launch, and, read nowhere,
    for a lowered launch XLA or the GPU's compiler otherwise refuses alone, which its program's compile reads
    (`settled`) and `uncertified` names; a launch Mosaic refuses as it lowers raises here. Once a process by
    launch (`certifications`), once a compile target a machine: each verdict is stored beside the kernel picks
    (`_verdict_key`, `verdict_target`), so a warm start traces and compiles nothing to certify."""
    # Its kind read as the fact its verdict reads (`certifying_kind`), the device itself to compile on.
    device = _certifying_device() if certifying_kind() is not None else None
    if device is None or arguments.arguments.get("interpret"):
        return ()
    from dew.nn.kernels import tuning

    reverse = _reversed(op)
    # Apart by the judge remaking it (`judging`): a run's verdicts, its build's, no other's.
    key = (_identity(op, arguments, generation.gpu_target()), config, device.id, device.device_kind, reverse,
           _cache.KERNEL_JUDGED.value)
    with _GUARD:
        held = _CERTIFIED.get(key)
        if held is None and key in _UNCERTIFIED:
            return None
    if held is not None:
        if not held.refused:
            _progressed(key)
        return held.refused
    provenance = op_provenance(op, arguments.arguments)
    target = verdict_target(device)
    stored = _verdict_key(key[0], config, reverse, provenance, target)
    verdict = None if stored is None else tuning.stored_verdict(target, stored)
    if isinstance(verdict, dict):
        return _kept_certification(key, op, config, reverse, verdict, (), device, read=True).refused
    aside = _ASIDE.get()
    reporting = _reporting()
    with _GUARD:
        taken = None if aside is None else aside.pending.get(key)
        if taken is not None and not any(held[0] is reporting[0] and held[1] is reporting[1]
                                         for held in taken.reporting):
            taken.reporting.append(reporting)
    if taken is not None:
        return ()
    # A launch with a config refused here is certified now; asked of its own refusals alone, so a
    # trace held past another launch's refusal holds (row 12167).
    if aside is not None and not refusals_of(key[0]) and _traced_for(device):
        # Taken as holding, nothing lowered here: the block's trace's own call of the launch is replayed and
        # compiled aside (`capture`), the block's end settling it (`_settled_aside`), once a block.
        aside.pending[key] = _AsideLaunch(op, arguments, config, reverse, device, stored, [reporting],
                                          generation.gpu_target())
        aside.awaiting[(_launched(key[0], config, reverse), reverse)] = key
        return ()
    def lowered_here() -> tuple[dict, str | None, bool]:
        judged = _cache.KERNEL_JUDGED.value
        # Another judge's compile of it on this placement (`judged_alike`), this one watching none and
        # remaking its own copy as it keeps it.
        alike = _JUDGED_ALIKE.get()
        alike_key = (key[:-1], _certifying_placement(device))
        if alike is not None and (compiled := alike.get(alike_key)) is not None:
            with contextlib.nullcontext() if judged is None else judged[1].compiling():
                pass
            return dict(compiled[0]), compiled[1], False
        # Its verdict where its kernels' was stored however their Dew tree named it (`_lowered_verdict_key`),
        # stored by this tree's key too, so its next start reads it tracing nothing.
        lowered, modules, lowered_key = _lowered_launch(op, arguments, config, device, reverse)
        verdict = None if lowered_key is None else tuning.stored_verdict(target, lowered_key)
        if isinstance(verdict, dict):
            return verdict, lowered_key, True
        # Compiled under its judge's watch (`Judge.compiling`), which reads what this compile alone prints.
        with contextlib.nullcontext() if judged is None else judged[1].compiling():
            kernels = _launch_binaries(lowered, modules)
        if alike is not None:
            alike[alike_key] = (dict(kernels), lowered_key)
        return kernels, lowered_key, False

    # Lowered once a process (`lowerings`): another's lowering under way read (a block's capture still queued
    # run here), else this one's, reserved here before any other thread asks.
    with _GUARD:
        if (held := _CERTIFIED.get(key)) is not None or key in _UNCERTIFIED:
            return None if held is None else held.refused
        lowering, mine = lowerings.reserved(key)
    if mine:
        lowerings.finished(key, lowering, lowered_here)
    else:
        lowerings.ran(key, lowering)
    try:
        kernels, lowered_key, read = lowering.future.result()
    except jax.errors.JaxRuntimeError as error:
        _uncertified_launch(key, op, config, error)
        return None
    unstored = (stored,) if read else (stored, lowered_key)
    return _kept_certification(key, op, config, reverse, kernels, unstored, device, read=read).refused


def _blocked(name: str, asked: int) -> "Binary":
    """Kernel `name`'s (`launch_name`'s) binary where XLA refused its launch, compiled alone, for asking
    `asked` shared bytes past a block (`certified`): refused for them (`Binary.blocked`)."""
    kernel, launch, index = kernel_of(name)
    return Binary(kernel, launch, registers=0, frame=0, kind="triton", shared=asked, index=index,
                  blocked=asked)


def _traced_for(device) -> bool:
    """Whether the trace calling a launch lowers its Mosaic GPU kernels for `device`: the architecture
    Mosaic GPU infers where the trace runs (`mosaic.gpu.utils.get_arch`, from its abstract mesh's device or
    the default device, Hopper's where neither states one) is the device's capability, so its call is
    replayed for `device` (`capture`). A trace lowering for another certifies its launch in turn, the
    launch traced for the device (`_lowered_launch`)."""
    from jax.experimental.mosaic.gpu import utils as mosaic_utils

    capability = targets.capability(generation.device_target(device).generation)
    if capability is None:  # no GPU's: a TPU's launches lower for the device the trace names
        return True
    arch = mosaic_utils.get_arch()
    return (arch.major, arch.minor) == capability


def _uncertified_launch(key: tuple, op, config: Hashable, error: Exception) -> None:
    """XLA refuses the launch alone (a collective's devices): its program's compile reads it as it did
    before certification (`settled`), and the gate names it (`uncertified`)."""
    _log.warning("launch %s at %s is not certified: XLA does not compile it alone (%s)",
                 type(op).__name__, config, str(error)[:200])
    with _GUARD:
        _UNCERTIFIED[key] = str(error)[:400]
        lowerings.withdrawn(key)


def _kept_certification(key: tuple, op, config: Hashable, reverse: bool, kernels: dict,
                        stored: tuple[str | None, ...], device, *, read: bool = False) -> "Certification":
    """A launch's certification recorded once a process (`certifications`): its kernels `read` back from the
    picks' store, else compiled here as the judging build assembles them (`judging`), their verdict stored
    for the GPU model by each of `stored`'s keys (`_published`), each in its keeper's store before the
    process reads it. One lowering kept by two (a settle and a certification reading it in turn,
    `lowerings`) is the first's."""
    if not read and (judged := _cache.KERNEL_JUDGED.value) is not None:
        kernels = judged[1](kernels)
    kernels = _published(verdict_target(device), stored, kernels)
    found = Certification(type(op).__name__, config, reverse, kernels, read, device)
    with _GUARD:
        if found.refused:
            _CERTIFIED[key] = found
        else:
            found = _CERTIFIED.setdefault(key, found)
        lowerings.withdrawn(key)
    if not found.refused:
        _progressed(key)
    return found


def _published(target: str, keys: tuple[str | None, ...], measured: dict) -> dict:
    """`measured`, a launch's kernels as certified, stored for `target` under each of `keys` stated (its
    tree's, its kernels' IR's), never another key's held verdict: a tree's refusal under the IR key refuses
    every tree of that IR unassembled (row 15489). It takes a refusal any key holds, else its first key's."""
    from dew.nn.kernels import tuning

    held = [tuning.store_verdict(target, key, measured) for key in keys if key is not None]
    refusing = [each for each in held if any(binary.refused for _, binary in each.values())]
    return (refusing or held or [measured])[0]


def _progressed(key: tuple) -> None:
    """A launch certified at a config that holds (`key`): its settle's misses past it stepped."""
    if (settlement := _SETTLING.get()) is not None:
        settlement.certified(key)


def verdict_target(device) -> str:
    """The compile target whose verdicts a certification on `device` stores and reads
    (`tuning.stored_verdict`): its generation (`generation.device_target`), not its GPU model, since the
    generation names what the assembler builds a launch's kernels for, the verdict's one hardware input.
    An H100, a GH200 and a compile-only H100 share sm90's, so a build certifying for a compile-only GPU
    stores the verdicts a run on its GPU reads."""
    return generation.device_target(device).generation


def _lowered_verdict_key(calls) -> str | None:
    """What decides a lowered launch's certification on a GPU model, as its stored verdict's key once lowered
    (`tuning.stored_verdict`): each Mosaic GPU and Pallas-Triton kernel it compiles by name, IR digest and
    config, the installed JAX, jaxlib and CUDA plugins whose compiler assembles them
    (`dew._builds.installation`), its kernels' kinds' assemblers (`assemblers.named`: another ptxas's spills
    and serialized products are another verdict) and the environment a kernel's compile reads
    (`_keyed_environment`); the store's file names the GPU model. Its kernels decide its verdict, not the Dew
    tree: a tree whose own key (`_verdict_key`) finds none lowers the launch and reads its verdict, compiling
    nothing. None where the installation has no identity (its kernels' IR read and hashed for none) or an
    assembler is unknown."""
    def stated() -> tuple | None:
        kernels = sorted((call.kind, call.name, hashlib.sha256(call.ir).hexdigest(), call.config)
                         for call in calls if call.kind in ("mosaic_gpu", "triton"))
        if (assembling := assemblers.named({kind for kind, *_ in kernels})) is None:
            return None
        # Read in no record written before `_published`, where a tree's refusal was copied in (row 15489).
        return "lowered standalone", assembling, _verdict_fields(), kernels

    return _sealed_key(stated)


def stored_key(provenance: frozenset[str] | None, *fields) -> str | None:
    """What decides a stored launch decision (`base._derivation_key`, a launch's derived config) for a compile
    target before it traces: its code (`dew._code.provenance_code`: an edit invalidates the stored entry),
    the installed JAX, jaxlib and CUDA plugins, whose Mosaic GPU and XLA lower and compile it
    (`dew._builds.installation`), caller-specific `fields`, and the environment a kernel's lowering and
    compile read (`_keyed_environment`). None where the installation has no identity (an edited or source JAX
    install, whose code no key states): decisions are not stored."""
    return _sealed_key(lambda: (provenance_code(__name__, provenance), *fields))


def _sealed_key(stated: Callable[[], tuple | None]) -> str | None:
    """A stored decision's key in the installation's sealed frame, its one owner (`stored_key`'s, a
    verdict's): what `stated()` gives (head, code provenance or kind name, fields) beside the installed JAX,
    jaxlib and CUDA plugins (`dew._builds.installation`) and the environment a kernel's lowering and compile
    read (`_keyed_environment`); None without an installation's identity (`stated` then uncalled, row 12009)
    or where `stated` gives None."""
    installed = _builds.installation()
    if installed is None or (state := stated()) is None:
        return None
    head, *fields = state
    keyed = [head, installed, *fields, _keyed_environment()]
    return hashlib.sha256(json.dumps(keyed, sort_keys=True).encode()).hexdigest()


_KEYED_VARIABLES = re.compile(r"^(JAX|XLA|MOSAIC|NVSHMEM|CUDA|TRITON)")
"""The environment variables naming a backend or a compiler, which a kernel's lowering and compile may
read."""

_UNREAD_VARIABLES = re.compile(
    # Where a process keeps its compiled programs and how its client allocates device memory, each a process's
    # own (a test runner's share of one GPU, its job's cache directory).
    r"^(XLA_PYTHON_CLIENT_|JAX_COMPILATION_CACHE_|JAX_PERSISTENT_CACHE_"
    # A profiler's injection libraries (Nsight Systems', CUPTI's), which observe a run.
    r"|CUDA_INJECTION64_PATH$|NVTX_INJECTION64_PATH$"
    # Which devices a process sees: a compile-only target is lowered for alike on a host with none.
    r"|JAX_PLATFORMS$|JAX_PLATFORM_NAME$|CUDA_VISIBLE_DEVICES$|CUDA_DEVICE_ORDER$"
    # Where and what JAX and Mosaic GPU dump of a compile, which change none of it.
    r"|JAX_DUMP_IR_|MOSAIC_GPU_DUMP)")
"""Of `_KEYED_VARIABLES`, those that change no kernel's lowering or compile."""

_UNREAD_XLA_FLAGS = re.compile(
    r"--xla_gpu_per_fusion_autotune_cache_dir=\S*|--xla_gpu_kernel_cache_file=\S*|--xla_dump_\S*")
"""Of XLA's flags, its cache files, each its job's own, and its dumps: every other one a compile may read."""


def _keyed_environment() -> dict[str, str]:
    """The environment a stored decision is keyed by (`_sealed_key`): each variable naming a backend or a
    compiler (`_KEYED_VARIABLES`) but those no lowering or compile reads (`_UNREAD_VARIABLES`), XLA's flags
    but its cache files and dumps (`_UNREAD_XLA_FLAGS`), so processes alike in all a compile reads share a
    stored decision whatever their jobs' directories, GPU shares and dumps."""
    keyed = {}
    for name, value in os.environ.items():
        if not _KEYED_VARIABLES.match(name) or _UNREAD_VARIABLES.match(name):
            continue
        if name == "XLA_FLAGS" and not (value := " ".join(_UNREAD_XLA_FLAGS.sub("", value).split())):
            continue
        keyed[name] = value
    return keyed


_LOWERING_EVENTS = "/dew/mosaic_gpu/lowerings/"
"""The prefix of the events `MosaicLowerings` records in JAX's monitoring: `hit`, `miss` and `unkeyed`."""


class MosaicLowerings:
    """The Mosaic GPU lowerings of Dew's kernels kept in `directory` for every process, as JAX's lowering
    provider asks for and hands them (`jax._src.pallas.mosaic_gpu.lowering_provider`), each by its full key
    (`lowering_key`). A kernel no launch named alone is lowered as it is with none kept. An entry holds its
    artifact's digest, which a read checks: one of other bytes (torn, of another version) reads as none,
    and the lowering then made is published over whatever holds its name by then (`_files.write_atomically`),
    never removed, so a reader repairing it never removes another's repair."""

    def __init__(self, directory: str) -> None:
        self.directory = directory

    def lookup(self, request) -> bytes | None:
        if (key := lowering_key(request)) is None:
            jax.monitoring.record_event(_LOWERING_EVENTS + "unkeyed")
            return None
        try:
            with open(self._path(key), "rb") as entry:
                held = entry.read()
        except OSError:
            held = b""
        digest, artifact = held[:32], held[32:]
        if len(digest) == 32 and hashlib.sha256(artifact).digest() == digest:
            jax.monitoring.record_event(_LOWERING_EVENTS + "hit")
            return artifact
        jax.monitoring.record_event(_LOWERING_EVENTS + "miss")
        return None

    def store(self, request, artifact: bytes) -> None:
        if (key := lowering_key(request)) is None:
            return
        path = self._path(key)
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            # Its digest checked as it is read: published with no flush to the disk (`_files.replacing`).
            _files.write_atomically(path, hashlib.sha256(artifact).digest() + artifact, durable=False)
        except OSError as unwritten:
            _log.debug("the lowering of %s is kept by no process: %s", request.name, unwritten)

    def _path(self, key: str) -> str:
        return os.path.join(self.directory, key[:2], key)


def lowering_key(request) -> str | None:
    """The full key of the Mosaic GPU lowering `request` asks for (`MosaicLowerings`): its kernel's identity
    (`kernel_identity`: the launch that named it, all its body is traced from and Dew's code it runs), what
    the lowering is given (its operands' and results' types, its compiler parameters and meshes) and reads
    of the process (`request.inputs`: the GPU it targets, its shared memory, topology and NVSHMEM), and the
    installed JAX, jaxlib and CUDA plugins (`dew._builds.installation`). None where no process may serve it:
    a kernel no launch named alone, an installation of no identity, a value given of no exact form
    (`_typed`)."""
    if (identity := kernel_identity(request.name)) is None or (installed := _builds.installation()) is None:
        return None
    try:
        given = [_typed(value) for value in (request.in_shapes, request.out_shapes, request.params,
                                              request.gpu_mesh, request.jax_mesh)]
        read = {field.name: _typed(getattr(request.inputs, field.name))
                for field in dataclasses.fields(request.inputs)}
    except TypeError as unstated:
        _log.debug("the lowering of %s is kept by no process: %s", request.name, unstated)
        return None
    keyed = ["mosaic gpu lowering", installed, identity, request.name, given, read]
    return hashlib.sha256(json.dumps(keyed, sort_keys=True).encode()).hexdigest()


def _typed(value) -> JSON:
    """`value`, given to or read by a Mosaic GPU lowering, as JSON states it exactly (`tuning.encoded`): an
    abstract value by its shape, dtype, weak type, sharding, manual axes (those it varies, is unreduced and
    reduced over, each sorted, and the kind of its unreduced) and memory space, a mesh by its axes, their
    types and its devices. Raises TypeError for a value of no exact form."""
    from dew.nn.kernels import tuning

    if isinstance(value, tuple | list):
        return [_typed(part) for part in value]
    if isinstance(value, ShapedArray):
        manual = value.manual_axis_type
        axes: list[JSON] = [[str(axis) for axis in sorted(map(str, each))]
                            for each in (manual.varying, manual.unreduced, manual.reduced)]
        axes.append(repr(manual.unreduced_kind))
        aval: list[JSON] = [[int(size) for size in value.shape], str(value.dtype), bool(value.weak_type),
                            repr(value.sharding), axes, repr(value.memory_space)]
        return {"aval": aval}
    if isinstance(value, jax.sharding.Mesh | jax.sharding.AbstractMesh):
        shape: list[JSON] = [[str(name), int(size)] for name, size in value.shape.items()]
        types: list[JSON] = [str(each) for each in value.axis_types]
        if isinstance(value, jax.sharding.Mesh):
            return {"mesh": [shape, types, value.device_ids.tolist()]}
        device = value.abstract_device
        held: JSON = None if device is None else [device.platform, device.device_kind, device.num_cores,
                                                  device.compute_capability]
        return {"abstract mesh": [shape, types, held]}
    return tuning.encoded(value)


def _verdict_key(identity: str, config: Hashable, reverse: bool, provenance: frozenset[str] | None,
                 target: str) -> str | None:
    """What decides a launch's certification for a compile target (`verdict_target`'s `target`,
    `tuning.stored_verdict`) before it traces: its code's provenance, as a stored decision's
    (`stored_key`), what a stored verdict states (`_verdict_fields`), and a CUDA target's assemblers of
    either kind of kernel its launch may compile (`assemblers.named`); another target's names none, a TPU's
    read on an install with no Mosaic GPU binding. Each is read only where the installation is sealed; None
    where it is not or an assembler is unknown."""
    from dew.nn.kernels.tuning import encoded

    def stated() -> tuple | None:
        kinds = ("mosaic_gpu", "triton") if targets.capability(target) else ()
        if (assembling := assemblers.named(kinds)) is None:
            return None
        return (provenance_code(__name__, provenance), assembling, _verdict_fields(), identity,
                encoded(config), reverse)

    return _sealed_key(stated)


def _verdict_fields() -> list[str]:
    """What a stored verdict states of a kernel, its `Binary`'s fields: a field added keys every verdict
    afresh, where one stored before it decoded without it (row 11796: `Binary.spilled`)."""
    return [field.name for field in dataclasses.fields(Binary)]


def certifications() -> tuple[Certification, ...]:
    """Each launch certified in this process (`certified`)."""
    with _GUARD:
        return tuple(_CERTIFIED.values())


@contextlib.contextmanager
def judging(build: str, judge: "Judge") -> Iterator[None]:
    """Within the block, each launch certified here is compiled under `judge`'s watch (`Judge.compiling`) and
    judged by it, which remakes its kernels' binaries as JAX's CUDA `build` assembles them from the PTX
    Mosaic printed as it compiled: its verdict that build's, certified apart from every other judge's
    (`certified`'s key, its identity), and a program traced within traces again (`dew._cache.KERNEL_JUDGED`),
    its derivations stepping by those verdicts as a GPU running that build steps (row 10766)."""
    with _cache.KERNEL_JUDGED((build, judge)):
        yield


class Judge(Protocol):
    """What certification judges its launches' kernels by within `judging`: a compile watched
    (`compiling`, a launch's alone, failing or not), then its kernels remade (`__call__`, of a compile that
    held)."""

    def compiling(self) -> contextlib.AbstractContextManager[None]: ...

    def __call__(self, kernels: dict[str, tuple[str | None, "Binary"]]
                 ) -> dict[str, tuple[str | None, "Binary"]]: ...


def uncertified() -> dict[tuple, str]:
    """Each launch certification did not compile alone in this process (`certified`), and why."""
    with _GUARD:
        return dict(_UNCERTIFIED)


def missed(op, arguments: "tokamax.BoundArguments", config: Hashable, refused: Sequence["Binary"],
           *, stepped: bool) -> None:
    """Each of `refused`'s kernels (`certified`'s, at `config`) recorded as a miss (`misses`): `stepped`
    where its launch's derivation took another config after its refusal (`refuse_launch`), not where it
    had none left."""
    launch = Launch(_identity(op, arguments, generation.gpu_target()), type(op).__name__, config)
    _recorded([(None, binary, launch) for binary in refused], stepped=stepped)


@_facts.traced_fact
def certifying_kind() -> str | None:
    """The kind of the device a launch is certified on (`_certifying_device`), None where it certifies on
    none: what a certification's verdict reads of the device, one assembler a kind, so a trace reading it (a
    launch's derivation, `certified`) is held by it (`dew._facts.traced_fact`) and not by the device the block
    names (`certifying`, a context read as a fact, `dew._cache.read_as_fact`): a marked span traced certifying
    on one compile-only GPU holds on another of its kind."""
    device = _certifying_device()
    return None if device is None else device.device_kind


def _certifying_device():
    """The device a launch is certified on (`certified`): a block's (`certifying`), else the GPU the trace's
    program runs on: the concrete mesh's (`jax.set_mesh`; a compile-only GPU's where a run's start compiles
    ahead, `dew.training.ahead`), else the mesh's its run targets (`targeting`), else JAX's default device;
    either only where it compiles for that GPU's own generation (`generation.device_target`, whatever
    `assumed` says: Mosaic refuses an assumed generation's TMA copies compiled on another's GPU), else none.
    Certifying on the host's own GPU under a compile-only GPU's mesh, or a run's trace outside it, would
    certify each launch a second time, apart from the start's compile certifying it on the mesh's."""
    from jax._src import mesh as mesh_lib

    named = _CERTIFYING.get()
    if named is not None:
        return named
    placed = mesh_lib.get_concrete_mesh()
    if placed.empty:
        placed = _TARGETED.get()
    if placed is None:
        # JAX's own default for a plain call: the device named, else this process's first of the platform
        # named (`jax.local_devices`), never another process's, which this process cannot address.
        default = jax.config.jax_default_device
        devices = [default] if isinstance(default, jax.Device) else jax.local_devices(backend=default)[:1]
    else:
        devices = [device for device in placed.devices.flat if device.process_index == jax.process_index()]
    # A device of another generation (a CPU's, an A100's under an assumed sm90) certifies nothing.
    if not devices or generation.device_target(devices[0]).generation != generation.gpu_target().generation:
        return None
    return devices[0]


def _lowered_launch(op, arguments: "tokamax.BoundArguments", config: Hashable, device, reverse: bool
                    ) -> tuple[jax.stages.Lowered, dict, str | None]:
    """`op`'s launch of `arguments` at `config` lowered alone, certified for `device` (as reverse mode runs it
    where `reverse`), beside its kernels' modules (a Triton call's config) by name, and their verdict's key
    (`_lowered_verdict_key`)."""
    from dew.nn.kernels.options import owned_program
    from dew.nn.programs import meshless

    mesh, manual = _certifying_placement(device)
    placed = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    # A program of its own (`meshless`): none of the enclosing trace's mesh nor its axes, its operands' too,
    # but the mesh its program runs on where that holds `device` (`_certifying_placement`), its operands
    # whole on each device, within a map holding the axes manual its program's call holds manual
    # (`sharding.manual_map`'s).
    with meshless(mesh):
        launch, shapes = op.lowering(arguments, config)
        if manual:
            launch = jax.shard_map(launch, mesh=mesh, in_specs=jax.sharding.PartitionSpec(),
                                   out_specs=jax.sharding.PartitionSpec(), axis_names=manual, check_vma=False)
        specs = [jax.ShapeDtypeStruct(shape.shape, shape.dtype, sharding=placed) for shape in shapes]

        def certified(*operands):
            return (reversed_run(launch) if reverse else launch)(*operands)

        identity = _identity(op, arguments, generation.gpu_target())
        certified.__name__ = certified.__qualname__ = _certification_name(type(op).__name__, identity, config,
                                                                          reverse)
        # Of no block (`unblocked`): its trace drains none of the block's captures while its caller holds
        # its lowering (`lowerings`), which one of them may read.
        with unblocked():
            lowered = owned_program(certified).trace(*specs).lower()
    return lowered, *_lowered_kernels(lowered)


def reversed_run(launch: Callable) -> Callable:
    """`launch` as reverse mode runs it, the one construction certification compiles (`_lowered_launch`) and
    the tuner times (`tuning._measured`) a launch whose call carries its derivative by: its forward and its
    pullback at unit cotangents, differentiated along its inexact operands alone, the others closed over.
    Its outputs too, as a step reads them: dropped, the kernels writing only them would be dead code to XLA
    and go uncertified."""
    def run(*operands):
        inexact = [jnp.issubdtype(jnp.result_type(operand), jnp.inexact) for operand in operands]

        def along(*varied):
            given = iter(varied)
            return launch(*(next(given) if moves else operand
                            for operand, moves in zip(operands, inexact, strict=True)))

        out, pullback = jax.vjp(along, *(operand for operand, moves in zip(operands, inexact, strict=True)
                                         if moves))
        return out, pullback(jax.tree.map(_unit_cotangent, out))

    return run


def _certification_name(op: str, identity: str, config: Hashable, reverse: bool) -> str:
    """A certification's program's name in JAX's trace, lowering and compile events, so a start's receipt
    tells each certification's program apart: its op, its launch's identity and its config, digested."""
    return f"certified_{op}_l{_digest(identity)}_c{_digest(repr(config))}{'_reverse' if reverse else ''}"


def _lowered_kernels(lowered: jax.stages.Lowered) -> tuple[dict, str | None]:
    """A certification's lowered launch's Mosaic GPU and Pallas-Triton kernels' modules (a Triton call's
    config) by name, and their verdict's key (`_lowered_verdict_key`). A Mosaic GPU kernel compiled alone is
    the one its program loads (Mosaic compiles a module once a process). A Pallas-Triton kernel compiles again
    with each executable, the same kernel the same binary, its call's config its identity: read here too, so
    its derivation steps a spilling config at trace rather than ending its program's compile Exhausted."""
    from dew.nn.kernels.lowered import kernel_bodies, kernel_calls

    calls = kernel_calls(lowered, unrun=True)
    modules = kernel_modules(calls) | {name: call.config for name, call in
                                       kernel_bodies(call for call in calls if call.kind == "triton").items()}
    return modules, _lowered_verdict_key(calls)


def awaiting() -> tuple | None:
    """The `pending` key of the launch tracing here (`launching`) where the block it traces in certifies it
    aside and no trace has called it yet (`certified`), taken: its call is captured
    (`tuning.KernelOp.__call__`, `capture`). None for every other call, which runs as it is."""
    aside, pending, digest = _ASIDE.get(), _TRACING.get(), launch_digest()
    if aside is None or pending is None or digest is None:
        return None
    with _GUARD:
        return aside.awaiting.pop((digest, pending.reverse), None)


def capture(key: tuple, closed) -> None:
    """The launch certified aside under `key` (`certified`), its call as its block's trace made it
    (`closed`, its `ClosedJaxpr`: at the operands' own abstract values, a shard's inside a shard_map),
    replayed and compiled on the block's pool (`replay.replayed`) on the mesh it was traced on
    (`replay.replay_mesh`): no kernel body traced a second time, and its kernels lowered as its program
    lowers them, which the lowering cache then holds once. A launch whose operands are placed on meshes
    of two shapes certifies by its program's compile (`settled`)."""
    from dew.nn.kernels.templates.replay import replay_mesh, replayed

    aside = _ASIDE.get()
    assert aside is not None, "a capture is of a block's trace"
    with _GUARD:
        each = aside.pending.get(key)
    if each is None or each.kernels is not None:
        return
    mesh = replay_mesh(closed, each.device)
    if mesh is None:
        with _GUARD:
            aside.pending.pop(key, None)
            _UNCERTIFIED[key] = "its trace placed its operands on meshes of two shapes"
        return
    name = _certification_name(type(each.op).__name__, key[0], each.config, each.reverse)
    # Under the trace's own states: its context variables and the per-thread `_cache.carried` beside them
    # (the GPU `generation.assumed` stands in for; a pool thread holds none, so a replayed derivative's
    # launches would derive for no GPU of the trace's).
    held = _cache.carried()

    def replayed_held() -> tuple[dict, str | None, bool]:
        with held():
            return replayed(closed, mesh, each.reverse, each.device, name)

    # A lowering under way read (`lowerings`), else this one queued on the block's pool, run by whichever
    # thread asks first; none where the launch was certified meanwhile, as one its trace reached certified.
    with _GUARD:
        if key in _CERTIFIED:
            return
        work = functools.partial(contextvars.copy_context().run, replayed_held)
        lowering, mine = lowerings.queued(key, work)
        aside.pending[key] = dataclasses.replace(each, kernels=lowering.future, owned=mine)
    if mine:
        aside.pool.submit(lowerings.ran, key, lowering)


_COMPILING_ALONE: list[Callable] = []
"""The compiles blocks named for certification's compile of a launch alone (`compiling_alone`), the last
taken."""


@contextlib.contextmanager
def compiling_alone(compile_alone: Callable) -> Iterator[None]:
    """Within the block, certification compiles each launch alone through `compile_alone(lowered, compiled)`,
    `compiled(lowered)` its own compile's thunks (`executable_thunks`), which `compile_alone` answers for with
    thunks of its own. Held for every thread the block's certifications run in."""
    with _GUARD:
        _COMPILING_ALONE.append(compile_alone)
    try:
        yield
    finally:
        with _GUARD:
            _COMPILING_ALONE.remove(compile_alone)


def _launch_binaries(lowered: jax.stages.Lowered, modules: dict) -> dict[str, tuple[str, "Binary"]]:
    """A launch `_lowered_launch` lowered, compiled: its kernels' modules (`modules`) and binaries, by name
    and launch, none for a launch of none. A launch XLA refuses for a Pallas-Triton kernel asking more shared
    memory than a block (XLA names Triton's figure, no kernel): each of its kernels refused at those bytes
    (`Binary.blocked`), so its derivation steps down as from a spill before its program's compile, which
    would refuse the whole program."""
    if not modules:
        return {}
    # Compiled to be read, never run (`kernels_read`): states its kernels' binaries; a prepare for untuned
    # devices (`for_devices`) certifies as any compile does, fusions untuned, and an attached GPU's
    # certification is the compile a deviceless build of its generation made (row 8372).
    def compiled(lowered: jax.stages.Lowered) -> list[tuple[str, bytes]]:
        return executable_thunks(compiling.xla_compiled(lowered, None))

    with _GUARD:
        alone = _COMPILING_ALONE[-1] if _COMPILING_ALONE else None
    try:
        with compiling.kernels_read():
            thunks = compiled(lowered) if alone is None else alone(lowered, compiled)
    except jax.errors.JaxRuntimeError as error:
        if (asked := shared_asked(error)) is None:
            raise
        return {name: (module, _blocked(name, asked)) for name, module in modules.items()}
    # Read as `binaries` reads a compiled program's (its roles a spill stands in among them).
    found = [decoded_entry(binary, elf, decoded=False, spills=True)
             for binary, elf in carried_entries(thunks)]
    return {name: (modules[name], binary.with_model(traced)) for binary in found
            if (name := launch_name(binary.kernel, binary.launch)) in modules}


def _certifying_placement(device) -> tuple[jax.sharding.Mesh, frozenset]:
    """The mesh certification places a launch's operands on `device` on and sets its program on
    (`_lowered_launch`), and the axes its launch holds manual: its program's mesh (`jax.set_mesh`'s; its
    axes manual where the call is in a `sharding.manual_map` holding them) where that holds `device` and the
    call holds every axis of more than one device manual, as a kernel's launch needs (`sharding.per_shard`),
    so the launch lowers to the jaxpr and mesh its program's call does and the program reads its kernels'
    lowerings back (`MosaicLowerings` keys both); else a mesh of its own on `device`."""
    from jax._src import mesh as mesh_lib

    placed = mesh_lib.get_concrete_mesh()
    manual = frozenset(jax.sharding.get_abstract_mesh().manual_axes)
    if (not placed.empty and device in placed.devices.flat
            and all(size == 1 or name in manual for name, size in placed.shape.items())):
        return placed, manual
    return jax.sharding.Mesh([device], ("launch",)), frozenset()


def _unit_cotangent(out: jax.Array) -> jax.Array | np.ndarray:
    """A cotangent of ones for `out`, float0's zeros for an integer output."""
    if jnp.issubdtype(out.dtype, jnp.inexact):
        return jnp.ones_like(out)
    return np.zeros(out.shape, jax.dtypes.float0)


def price_settings() -> tuple[contextvars.ContextVar, ...]:
    """Named certification options a price can state. Individual launch refusals are facts instead."""
    return _CERTIFYING, _TARGETED, _PULLED, _FORM, *compiling.price_settings()


def naming_settings() -> tuple[contextvars.ContextVar, ...]:
    """The variables a held trace names its kernels within (`held_body`, `reading_launch`): traced, as a
    kernel's name is its trace's, but no price's, the body naming its kernels held in their keys
    (`_KERNELS`)."""
    return _BODY, _READ


def refusal_snapshot() -> tuple[tuple[str, Hashable, frozenset[Refused]], ...]:
    """Every (launch identity, config, spilled kernels with their roles, `Refused`) refused in this context (a
    `refusals` scope's, the process's, or the `reading` a trace reads), ordered, read as bookkeeping and no
    fact: a program's keys of its executables and jits (`options.OuterProgram`), what a plan hands on. A trace
    reads a launch's own refusals (`refusals_of`), never the whole registry, so a held value is made again
    only by a refusal of a launch it read. A validated plan can hand them, the roles with them, to another
    process explicitly (`refuse` within `refusals`); a shared compilation cache alone must not transfer them
    between programs."""
    with _GUARD:
        return _ordered((_READING.get() or _registry()).refused)


def refusals_held(begun: tuple, read: Reading, program: "jax_core.Jaxpr"
                  ) -> tuple[tuple[str, Hashable, frozenset[Refused]], ...] | None:
    """This context's refusals (`refusal_snapshot`) where they hold all of `begun`, those the trace of
    `program` that `read` read began under, and more, each more one its launch's derivation offers again
    past it (`keep_refusal`) or one the trace recorded itself and `program` launches nowhere
    (`_launched_in`): its own step past a launch it certified inline (`tuning.KernelOp._certified`). The
    program is then the one a trace under them makes, kept rather than traced again
    (`options.OuterProgram._traced`). None where none was added, one of `begun` is gone, or one is another
    thread's not kept: a refusal a trace read may choose its path without the program launching its config
    (a fusion read off a plain launch's legality), so only a fresh trace answers it."""
    now, kept = refusal_snapshot(), _kept()
    added = set(now) - set(begun)
    if not added or not set(begun) <= set(now):
        return None
    with _GUARD:
        own = set(_ordered(read.refused)) - set(begun)
    if {(identity, config) for identity, config, _ in added - own} - kept:
        return None
    launched = {(identity, config) for identity, config, _ in own} - kept
    return None if launched and launched & _launched_in(program) else now


def _launched_in(program: "jax_core.Jaxpr") -> set[tuple[str, Hashable]]:
    """A traced program's `_launches`, each launch its kernels name, its identity and config (`traced`): a
    Mosaic GPU call's by the launch its call carries (`launch_metadata`), any other's by its kernel's name
    (`named`); none within a kernel's body."""
    from jax._src.pallas.mosaic_gpu import core as gpu_core
    from jax.experimental.pallas import mosaic_gpu as plgpu

    from dew.nn import programs

    found = set()

    def walked(inner) -> None:
        for equation in inner.eqns:
            if not programs.opaque(equation):
                for body in programs.bodies(equation):
                    walked(body)
                continue
            params = equation.params
            compiler = params.get("compiler_params")
            if isinstance(compiler, plgpu.CompilerParams) and compiler.metadata:
                # Any call's bytes, Dew's launch digests among them: those naming none traced here none.
                digest = compiler.metadata.decode(errors="replace")
            else:
                # A Mosaic GPU core map's name its mesh's (`plgpu.kernel`), any other call's its own, where
                # either holds one (a TPU core map's mesh holds none).
                meshes = params.get("meshes", ())
                name = (meshes[0].kernel_name if meshes and isinstance(meshes[0], gpu_core.Mesh)
                        else params.get("name"))
                digest = kernel_of(name)[1] if isinstance(name, str) else None
            if digest is not None and (launch := traced(digest)) is not None:
                found.add((launch.identity, launch.config))

    walked(program)
    return found


def _ordered(refused: Mapping[tuple[str, Hashable], frozenset[Refused]]
             ) -> tuple[tuple[str, Hashable, frozenset[Refused]], ...]:
    """`refused`'s entries, a registry's or a reading's, each `(identity, config, kernels)` in one order."""
    return tuple(sorted(((identity, config, kernels) for (identity, config), kernels in refused.items()),
                        key=repr))


def refused_launches() -> tuple[tuple[str, Hashable, frozenset[str]], ...]:
    """`refusal_snapshot`, each launch's spilled kernels by their names: what a plan's record lists
    (`dew.training.planning.refusal_record`)."""
    return tuple((identity, config, names(kernels)) for identity, config, kernels in refusal_snapshot())


def refuse(entries) -> None:
    """Each `(identity, config, kernels)` of `entries` (`refusal_snapshot`', its kernels with their roles,
    `Refused`, or a pair a decoded record gives as a list; a kernel by its name alone states none) refused in
    this context. A handed plan seeds these inside its own `refusals` scope, not unioned with unrelated
    decisions the receiving process already holds."""
    refused_within = False
    for identity, config, kernels in entries:
        refused_within |= _entered((identity, config), None, frozenset(map(_refused, kernels)))[1]
    if refused_within:
        raise ReadingRefused(tuple(entries))


def _refused(kernel) -> Refused:
    """A kernel `refuse` is handed as its record (`Refused`): its name alone, no roles stated, or its name and
    roles, a tuple's or a list's."""
    if isinstance(kernel, str):
        return kernel, None
    name, roles = kernel
    return name, None if roles is None else tuple(roles)


def misses() -> tuple[Miss, ...]:
    """The kernels this process's compiles found spilling (`compiled`), the latest `RECORDS_HELD`, for a run's
    telemetry: a `refusals` scope's own within it."""
    with _GUARD:
        return tuple(_registry().missed)


def stored() -> Mapping[records.StoredOutcome, int]:
    """Each stored derivation's lookup this process's programs made, by its outcome (the algebra's,
    `dew.algebra.records.stored`): a `refusals` scope's own within it."""
    return records.stored()


def passes() -> tuple[float, ...]:
    """Each program's whole algebra pass, in seconds, as this process's programs traced
    (`dew.algebra.records.passes`), the latest `RECORDS_HELD`: its regions' (`rewrites`) and its walks of the
    program around them."""
    return records.passes()


def rewrites() -> tuple:
    """The regions the algebra pass rewrote as this process's programs traced, the latest `RECORDS_HELD`
    (`dew.algebra.records.rewrites`), for a run's telemetry: a `refusals` scope's own within it."""
    return records.rewrites()


@contextlib.contextmanager
def recording() -> Iterator[Recorded]:
    """Within the block, every miss this context records and the algebra's rewrites, pass timings and
    stored lookups (`Recorded`, `dew.algebra.records.recording`), as well as all its registry's, not only a
    search's own; a replacement's are recorded once it is kept (`_commit`)."""
    recorded = Recorded()
    token = _RECORDING.set((*_RECORDING.get(), recorded))
    try:
        with records.recording(recorded):
            yield recorded
    finally:
        _RECORDING.reset(token)


@contextlib.contextmanager
def refusals() -> Iterator[None]:
    """Within the block, this context's compiles refuse and record apart from the process's: its refusals,
    misses and the algebra's records (`dew.algebra.records.scope`) start empty and go with it, other
    threads' and the process's left as they are."""
    token = _SCOPE.set(_Registry())
    try:
        with records.scope():
            yield
    finally:
        _SCOPE.reset(token)


@contextlib.contextmanager
def _proposing(entries: list[tuple[tuple[str, Hashable], Refused]]) -> Iterator[Recorded]:
    """Refusals visible while deriving and compiling a replacement, each kernel with its roles (`Refused`),
    without changing the kept program's registry or its file; every rewrite and pass the replacement's trace
    records, which a successful replacement commits after this scope ends (`_commit`)."""
    registry = _registry()
    with _GUARD:
        proposed = dict(registry.refused)
    for identity, kernel in entries:
        proposed[identity] = _joined(proposed.get(identity, frozenset()) | {kernel})
    # A replacement's records reach the registry and a `recording` only once kept (`_commit`); its stored
    # derivations' outcomes (cache work done either way) reach them at once (`dew.algebra.records.proposing`).
    proposal = Recorded()
    token = _SCOPE.set(_Registry(refused=proposed))
    held = _RECORDING.set((proposal,))
    try:
        with records.proposing(proposal):
            yield proposal
    finally:
        _RECORDING.reset(held)
        _SCOPE.reset(token)


def _commit(proposal: Recorded) -> None:
    """A successful replacement's rewrites and its passes' seconds (`_proposing`'s) recorded as the kept
    program's (`dew.algebra.records.commit`)."""
    records.commit(proposal)


def _add(*, missed: Sequence["Miss"] = ()) -> None:
    """Misses added to this context's registry and to every `recording` open in it, a miss once a holder
    (`_record`)."""
    with _GUARD:
        for held in (_registry(), *_RECORDING.get()):
            held.missed.extend(miss for miss in missed if miss not in held.missed)


def _joined(kernels: frozenset[Refused]) -> frozenset[Refused]:
    """Refused `kernels` (`Refused`) a kernel once: each kernel's roles every record of it read, joined, None
    where none read them."""
    roles: dict[str, set[str] | None] = {}
    for kernel, read in kernels:
        if read is not None:
            roles[kernel] = (roles.get(kernel) or set()) | set(read)
        else:
            roles.setdefault(kernel, None)
    return frozenset((kernel, None if read is None else tuple(sorted(read)))
                     for kernel, read in roles.items())


def _record(refusal: tuple[str, Hashable] | None, miss: "Miss | None",
            kernels: frozenset[Refused] = frozenset()) -> bool:
    """`_entered`'s, its refusal ending a frozen reading's trace where it adds to the reading's refusals
    (`ReadingRefused`); whether `miss` is new."""
    new, refused_within = _entered(refusal, miss, kernels)
    if refused_within:
        raise ReadingRefused(refusal)
    return new


def _entered(refusal: tuple[str, Hashable] | None, miss: "Miss | None",
             kernels: frozenset[Refused] = frozenset()) -> tuple[bool, bool]:
    """`refusal` and `miss` recorded; whether `miss` is new to this context's registry, and whether `refusal`
    adds to a frozen reading's refusals (`reading`), which ends its trace. A miss is recorded once in a
    holder, the registry and each open `recording`: a launch's derivation asked again reads its certification
    back with the same misses; a recording opened since the first holds the misses its own trace meets, those
    the process met before among them. A refusal the reading holds already adds nothing, so a held jit's
    trace refusing again what it read goes on."""
    registry, read = _registry(), _READING.get()
    refused_within = False
    with _GUARD:
        if refusal is not None:
            if read is not None and read.frozen:
                held = read.refused.get(refusal, frozenset())
                refused_within = _joined(held | kernels) != held
            # A launch refused at a config anew may offer otherwise: its refusals at others kept no longer.
            if refusal not in registry.refused:
                registry.kept -= {kept for kept in registry.kept if kept[0] == refusal[0] and kept != refusal}
            # Into the registry, and the reading a trace here reads, which reads its own (`reading`).
            for held in (registry, None if read is None or read.frozen else read):
                if held is not None:
                    held.refused[refusal] = _joined(held.refused.get(refusal, frozenset()) | kernels)
                    held.by_launch.pop(refusal[0], None)
        new = miss is not None and miss not in registry.missed
        if miss is not None:
            _add(missed=(miss,))
    return new, refused_within


def compiled(lowered: jax.stages.Lowered, options: jax.stages.CompilerOptions | None = None, *,
             relower: Callable[[], jax.stages.Lowered], first: "compiling.Attempt | None" = None,
             kept_from: list[jax.stages.Lowered] | None = None) -> jax.stages.Compiled:
    """`lowered` compiled (`kept`), its communicators admitted against the room the process's pool left
    them before it runs (`dew.communicators.admit`): every program Dew compiles passes here. `first` is
    its first compile where another thread made it (`attempts`); `kept_from` given, the lowering the kept
    executable was compiled from is appended to it (`settled`'s)."""
    executable = kept(lowered, options, relower=relower, first=first, kept_from=kept_from)
    communicators.admit(executable)
    return executable


def compiled_at_once(programs: Sequence[tuple[jax.stages.Lowered, jax.stages.CompilerOptions | None,
                                             Callable[[], jax.stages.Lowered]]],
                     kept_from: Sequence[list[jax.stages.Lowered]] | None = None
                     ) -> list[jax.stages.Compiled]:
    """Each of `programs`, a lowering, its options and its `relower`, compiled as `compiled` compiles it:
    first compiles each in its own thread (`attempted`), at most `compile_threads()` at once, as XLA's compile
    releases the GIL and runs one program on only part of a host's cores; then kept (`settled`) and admitted
    in this thread in the order given, under whose contexts a spill's refusal commits and its program
    relowers, so one lowered before an earlier one's refusals committed is relowered past them and compiled
    in turn. `kept_from` given, each program's kept lowering is appended to its own list. A pool's processes
    take theirs in one order (`_pool_order`): each multi-process program's cache read is agreed, and its
    autotuning spans the hosts, so orders of their own would wait on programs the others have not begun."""
    order = _pool_order([lowered for lowered, _, _ in programs])
    taken = [programs[index] for index in order]
    firsts = compiling.attempts([(lowered, options) for lowered, options, _ in taken])
    held = refusal_snapshot()
    kept_programs: list[jax.stages.Compiled | None] = [None] * len(programs)
    lists = [None] * len(programs) if kept_from is None else kept_from
    for index, (lowered, options, relower), first in zip(order, taken, firsts, strict=True):
        # A program launching a config an earlier one's compile refused after its trace took it, each program
        # by what it launches (row 8603); refusals held before every trace, its derivations read.
        if refusal_snapshot() != held and refused_in(lowered):
            lowered, first = relower(), None
        kept_programs[index] = compiled(lowered, options, relower=relower, first=first,
                                        kept_from=lists[index])
    return [program for program in kept_programs if program is not None]


def _pool_order(lowerings: Sequence[jax.stages.Lowered]) -> list[int]:
    """The order a process takes `lowerings` in: as given alone, in a pool by their modules' digests."""
    if jax.process_count() == 1:
        return list(range(len(lowerings)))
    digests = [hashlib.sha256(lowered.as_text().encode()).hexdigest() for lowered in lowerings]
    return sorted(range(len(lowerings)), key=lambda index: (digests[index], index))


def reads_binaries(lowered: jax.stages.Lowered) -> bool:
    """Whether a compile of `lowered` reads its kernels' binaries: where it runs a Mosaic GPU or a
    Pallas-Triton launch. A program of Pallas-Triton launches alone spills as a Mosaic one does
    (`binaries` reads a Triton launch's by its custom kernel's tag), so a launch's feedback is the same
    whatever kernels share its program."""
    from dew.nn.kernels.lowered import kernel_calls

    return any(call.kind in ("mosaic_gpu", "triton") for call in kernel_calls(lowered))


def kept(lowered: jax.stages.Lowered, options: jax.stages.CompilerOptions | None = None, *,
         relower: Callable[[], jax.stages.Lowered], first: compiling.Attempt | None = None,
         read: Callable[[jax.stages.Compiled], list["Binary"]] | None = None,
         kept_from: list[jax.stages.Lowered] | None = None) -> jax.stages.Compiled:
    """`lowered` compiled and kept (`settled`), its first compile `first` or one in this thread."""
    return settled(lowered, options, relower,
                   compiling.attempted(lowered, options) if first is None else first, read=read,
                   kept_from=kept_from)


def settled(lowered: jax.stages.Lowered, options: jax.stages.CompilerOptions | None,
            relower: Callable[[], jax.stages.Lowered], first: compiling.Attempt, *,
            read: Callable[[jax.stages.Compiled], list["Binary"]] | None = None,
            kept_from: list[jax.stages.Lowered] | None = None) -> jax.stages.Compiled:
    """The program kept of `lowered`'s first compile (`first`), read through its kernels' binaries (`read`,
    `binaries` where None): where a template launch's kernel spills, its config is refused (`refused`), the
    miss recorded (`misses`, logged), and the program `relower`ed and compiled, again while a launch spills
    at an unrefused config. `relower` traces afresh, so each refused launch derives the next config by its
    own rule through each composition of its device (`bundles.groups`); one whose every legal config spilled
    derives none, its call taking the next route (it leaves the template only so). Each relowering's refused
    launches compile alone until none spills (`_stepped_alone`), then the whole program once. Refusals commit
    only as a replacement compiles; the last compile's spills are recorded, neither refused nor stepped, so
    every process derives the program kept here. A relowering finding no config left (`Exhausted`: a launch
    a call pins) raises, misses recorded as not stepped: a derived kernel never spills and a pin is legal, so
    no program found spilling is kept. A relowering relaunching every refused config keeps the program just
    compiled, its spills misses not stepped, each untaken refusal named (`_untaken`). A program from the
    persistent compilation cache carries its kernels' binaries likewise; one XLA refuses raises its refusal.
    `kept_from` given, the kept executable's lowering (`lowered` or the relowering) is appended to it."""
    if first.error is not None:
        raise first.error
    executable = first.executable
    assert executable is not None
    found, compiled_from = _misses_of(_refused_binaries(lowered, executable, read)), lowered
    # The refusals this compile relowered past: a spill at a config another caller refused after this
    # program's trace took it is relowered past as any, never read as held (row 8603).
    past: set[tuple[tuple[str, Hashable], str]] = set()
    while True:
        # Each step refuses a config no step of this compile did, of the finitely many its launches derive,
        # none its derivation offers again (`keep_refusal`): its spill is the kept program's miss.
        kept = _kept()
        refusals = [(refusal, (report.kernel, report.spilled_in)) for refusal, report, _ in found
                    if refusal is not None and refusal not in kept and (refusal, report.kernel) not in past]
        if not refusals:
            break
        past.update((refusal, kernel) for refusal, (kernel, _) in refusals)
        try:
            with _proposing(refusals) as proposal:
                program, alone = _stepped_alone(relower, options, {identity for (identity, _), _ in refusals})
                # A relowering that launches every refused config again is the program just compiled:
                # it is kept, not compiled again.
                untaken = _untaken(program, refusals)
                replacement, spilling = ((None, []) if len(untaken) == len(refusals)
                                         else _compiled_reported(program, options, read))
        except Exhausted as failed:
            _recorded(found, stepped=False)
            kernels = ", ".join(sorted({report.kernel for _, report, _ in found}))
            raise Exhausted(f"kernels {kernels} are refused (a spill, or warpgroup MMAs serialized) and "
                            f"their launches have no config left: {failed}") from failed
        if replacement is None:
            break
        _commit(proposal)
        for refusal, kernel in [*refusals, *((refusal, (report.kernel, report.spilled_in))
                                             for refusal, report, _ in alone)]:
            _record(refusal, None, frozenset({kernel}))
        _held(found, compiled_from)
        _held(alone, program)
        _recorded([*found, *alone], stepped=True)
        executable, found, compiled_from = replacement, _misses_of(spilling), program
    # The kept program's own spills are misses alone: refused, they would have every process seeded with
    # them derive another program, not the one this compile keeps and runs.
    _recorded(found, stepped=False)
    if kept_from is not None:
        kept_from.append(compiled_from)
    return executable




def _stepped_alone(relower: Callable[[], jax.stages.Lowered], options: jax.stages.CompilerOptions | None,
                   stepped: set[str]) -> tuple[jax.stages.Lowered, list]:
    """The program `relower`ed past the refusals in scope (`_proposing`'s), the launches `stepped` names (by
    identity) relowered again past each config whose kernel spills compiled alone (`lowered.compiled_alone`)
    until none spills alone; and those misses, each now refused in the scope (`_misses_of`'s form). A kernel
    stepped alone costs its own compile, not the whole program's; a stepped launch whose call cannot compile
    alone steps at the whole program's compile; the whole compile after these is the net (`settled`)."""
    from dew.nn.kernels.lowered import compiled_alone

    missed: list = []
    while True:
        program = relower()

        def wanted(call) -> bool:
            launch = called(call)
            return launch is not None and launch.identity in stepped

        alone = compiled_alone(program, options, wanted)
        if alone is None or any(each.error is not None for each in alone.values()):
            return program, missed
        held = _registry().refused
        refused = _shared(program, [binary for each in alone.values() for binary in each.binaries
                                    if binary.refused])
        found = [(refusal, report, launch) for refusal, report, launch in _misses_of(refused)
                 if refusal is not None and report.kernel not in names(held.get(refusal, ()))]
        if not found:
            return program, missed
        for refusal, report, _ in found:
            _record(refusal, None, frozenset({(report.kernel, report.spilled_in)}))
        missed += found


def _held(found: list, program: jax.stages.Lowered) -> None:
    """Each config `found` refuses (`program`'s compile's kernel misses, `_misses_of`'s form, each the
    launch its call ran, `called`) stored as that launch's certification verdict (`_verdict_key`, in the
    mode it traced in), whatever other config a kernel of one body shares its name with (`named`): the
    program's compile is the authority, its kernels the bodies that run, so its refusal replaces an alone
    compile's acceptance, which no later process compiles again to write back (`certified` reads a stored
    verdict first). A later process's derivation refuses the config at trace, no program compiled and
    relowered to learn it again."""
    from dew.nn.kernels import tuning
    from dew.nn.kernels.lowered import kernel_calls

    device = _certifying_device()
    if device is None:
        return
    modules = kernel_modules(kernel_calls(program, unrun=True))
    verdicts: dict[tuple[str, Hashable, bool, frozenset[str] | None], dict[str, tuple[str, Binary]]] = {}
    for refusal, binary, launch in found:
        if refusal is None or launch is None:
            continue
        identity, config = refusal
        name = launch_name(binary.kernel, binary.launch)
        verdicts.setdefault((identity, config, launch.reverse, launch.provenance), {})[name] = (
            modules.get(name, ""), binary)
    target = verdict_target(device)
    for (identity, config, reverse, provenance), kernels in verdicts.items():
        if (key := _verdict_key(identity, config, reverse, provenance, target)) is not None:
            tuning.store_verdict(target, key, kernels)


def _launches(program: jax.stages.Lowered) -> set[tuple[str, Hashable]]:
    """Each launch `program` makes, its identity and config (`called`): every call JAX compiles, a branch's
    no run takes among them (a forward's scaled op's)."""
    from dew.nn.kernels.lowered import kernel_calls

    return {(launch.identity, launch.config) for call in kernel_calls(program, unrun=True)
            if (launch := called(call)) is not None}


def refused_in(program: jax.stages.Lowered) -> set[tuple[str, Hashable]]:
    """The launches `program` makes at a config refused in this context (`refusal_snapshot`): a refusal
    committed after its trace took the config, past which it is lowered afresh before it compiles (row 8603);
    none its derivation offers again (`keep_refusal`), which a lowering afresh launches again."""
    refused = {(identity, config) for identity, config, _ in refusal_snapshot()} - _kept()
    return _launches(program) & refused if refused else set()


def _untaken(program: jax.stages.Lowered, refusals: list[tuple[tuple[str, Hashable], Refused]]
             ) -> list[tuple[tuple[str, Hashable], Refused]]:
    """Each of `refusals` (a launch's identity and config, and its spilling kernel, `Refused`) that `program`,
    relowered under them, launches again: its launch's derivation did not read the refusal. Each is logged,
    naming the launch whose rule ignores its refusals."""
    launched = _launches(program)
    untaken = [(refusal, kernel) for refusal, kernel in refusals if refusal in launched]
    for (_, config), (kernel, _) in untaken:
        _log.warning("kernel %s's refusal at %s did not take: the program relowered under it launches it "
                     "again, its launch's derivation not reading it", kernel, config)
    return untaken






def _shared(program: jax.stages.Lowered, refused: list["Binary"]) -> list["Binary"]:
    """`refused`, each kernel read back to every call of `program` running it: a body launches share
    (`held_body`), compiled alone once by its name (`lowered.compiled_alone`), refuses each launch calling it,
    as the program's compile of each call would (an executable carries each call's binary). A call runs it
    where it names it and compiles the same module (`KernelCall.config`, its kernel's hash) as the call it was
    compiled from, its caller's: a body's name omits what its trace read beside its operands."""
    from dew.nn.kernels.lowered import kernel_calls

    if not refused:
        return refused
    calls = [call for call in kernel_calls(program, unrun=True)
             if call.kind == "mosaic_gpu" and call.caller is not None]
    found: list[Binary] = []
    for binary in refused:
        name = launch_name(binary.kernel, binary.launch)
        modules = {call.config for call in calls
                   if call.caller == binary.caller and launch_name(call.name, call.launch) == name}
        calling = sorted({call.caller for call in calls if call.caller is not None and call.config in modules
                          and launch_name(call.name, call.launch) == name})
        found += [binary if caller == binary.caller else dataclasses.replace(binary, caller=caller)
                  for caller in calling] or [binary]
    return found


def _misses_of(refused: list["Binary"]
               ) -> list[tuple[tuple[str, Hashable] | None, "Binary", Launch | None]]:
    """Each refused kernel's refusal (its launch's identity and config, None for a kernel no launch of this
    process traced), its report and its launch."""
    found = []
    for report in refused:
        launch = called(report)
        found.append((None if launch is None else (launch.identity, launch.config), report, launch))
    return found


def _recorded(found: list, *, stepped: bool) -> None:
    """Each of `found`'s misses recorded and logged, stepped down where `stepped` and its kernel a
    launch's."""
    for _, report, launch in found:
        miss = Miss(report.kernel, None if launch is None else launch.op,
                    None if launch is None else launch.config, report.registers, report.spills,
                    stepped and launch is not None, shared=report.blocked,
                    serialized=tuple(note.code for note in report.notes if note.code in SERIALIZED),
                    modelled=report.with_model(traced).modelled)
        if _record(None, miss):
            _log.warning("kernel %s %s at %s registers against its model's %s (%s at %s); %s", miss.kernel,
                         miss.reason, miss.registers, miss.modelled, miss.op, miss.config,
                         "its launch steps down" if miss.stepped else "no step-down")


def _compiled_reported(lowered: jax.stages.Lowered, options: jax.stages.CompilerOptions | None,
                       read: Callable[[jax.stages.Compiled], list["Binary"]] | None = None
                       ) -> tuple[jax.stages.Compiled, list["Binary"]]:
    executable = compiling.xla_compiled(lowered, options)
    return executable, _refused_binaries(lowered, executable, read)


def _refused_binaries(lowered: jax.stages.Lowered, executable: jax.stages.Compiled,
                      read: Callable[[jax.stages.Compiled], list["Binary"]] | None = None) -> list["Binary"]:
    """The kernels of `executable`, `lowered` compiled, its assembler refuses (`Binary.refused`), read by
    `read` (`binaries` where None), where it runs a template's (`reads_binaries`)."""
    if not reads_binaries(lowered):
        return []
    try:
        read_binaries = (read or binaries)(executable)
    except Exception as error:
        raise Uninspected(f"the compiled program's kernel binaries could not be read: {error}") from error
    return [found for found in read_binaries if found.refused]
