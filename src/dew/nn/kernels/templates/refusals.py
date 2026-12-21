"""What a process's kernel certification records, and the blocks it runs in, as every trace and compile
reads them whether or not a launch is traced: the configs its compiles refused (`refused`,
`refusal_snapshot`) and what a trace reads of them (`reading`), the misses it recorded (`misses`,
`recording`), the launches it traced (`traced`) by their identity (`_identity`), and the blocks that certify
aside and settle (`certifying_aside`, `lowered_aside`, `settled_trace`). Certification itself
(`dew.nn.kernels.templates.report`: a launch's kernels compiled alone, their binaries read, a spilling
config refused) loads where a launch traces: a block no launch was certified in settles here, none of it
read, so a program of no kernels neither imports nor executes it."""

from __future__ import annotations

import collections
import contextlib
import contextvars
import dataclasses
import hashlib
import logging
import re
import threading
from collections.abc import Callable, Hashable, Iterable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING

import jax
import numpy as np

from dew import _cache, _facts, _records
from dew._devices import deterministic_ops_requested
from dew.algebra import records
from dew.algebra.records import RECORDS_HELD
from dew.nn.kernels import generation
from dew.nn.kernels.templates import lowerings
from dew.nn.kernels.templates.kernel_names import kernel_of
from dew.telemetry.instrumentation import LAUNCH

if TYPE_CHECKING:
    import tokamax
    from jax.extend import core as jax_core

    from dew.nn.kernels import targets
    from dew.nn.kernels.lowered import KernelCall
    from dew.nn.kernels.templates.assembled import Binary
    from dew.nn.kernels.templates.launch_names import _Pending
    from dew.nn.kernels.templates.report import _AsideLaunch
    from dew.nn.kernels.templates.resources import RegisterModel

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
    kernels: dict[str, RegisterModel] = dataclasses.field(default_factory=dict, compare=False)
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


_TRACING: contextvars.ContextVar[_Pending | None] = _cache.untraced(
    contextvars.ContextVar("tracing_launch", default=None))
"""The pending launch whose Mosaic kernels acquire their digest through `named`. Untraced so
`options.trace_context` leaves it out: kernels it names are keyed by their launch's identity wherever a
trace is held (`tuning.lowered_once`), and a held `_Pending` would pin its launch's arguments."""


_BODY: contextvars.ContextVar[str | None] = _cache.outside_pricing(
    contextvars.ContextVar("held_body", default=None))
"""The body a held trace traces (`held_body`), which a kernel whose call carries its launch is named by."""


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
    with _records.scoped(_FORM, (form, at)):
        yield


_LAUNCHES: dict[str, Launch] = {}
"""Each launch this process traced, by its digest, for the process's life: a program's compile (`compiled`)
and a pullback's trace (`relaunched`) read launches whenever they come, and JAX hands a cached trace back
without tracing it again, so no trace states when its launches are read last."""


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
    missed: collections.deque[Miss] = dataclasses.field(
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
    missed: list[Miss] = dataclasses.field(default_factory=list)


_RECORDING: contextvars.ContextVar[tuple[Recorded, ...]] = _cache.untraced(contextvars.ContextVar("recording",
                                                                                                  default=()))
"""The `recording` scopes open in this context, innermost last."""


_PROCESS = _Registry()
"""The process's registry, every thread's. A shared executable cache does not share these decisions:
only an explicitly handed plan seeds them, after validating its program and target."""


_SCOPE: contextvars.ContextVar[_Registry | None] = _cache.untraced(
    contextvars.ContextVar("refusals_scope", default=None))
"""A `scope`'s own registry, in its context alone: a trace reads it only through its facts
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
    with _records.scoped(_READING, held):
        yield held


class Exhausted(ValueError):
    """A derivation that finds no config left for a launch (`base.Unfitted`): a relowering after a spill
    that ends so refuses the program (`compiled`), which no compile keeps spilling."""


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
    """The proposed consumer live set. The binary reports the allocation across all roles."""

    @property
    def reason(self) -> str:
        """Why its kernel was refused, as a log and a plan state it."""
        if self.shared is not None:
            return f"its block asks {self.shared} shared bytes"
        reasons = ([f"spills {self.spilled} bytes"] if self.spilled else []) + (
            [f"serializes its warpgroup MMAs ({', '.join(self.serialized)})"] if self.serialized else [])
        return " and ".join(reasons) or "is refused"


def _identity(op, arguments: tokamax.BoundArguments, target: targets.GpuTarget | None) -> str:
    """A launch's identity apart from its config, the same in every process: its op as its picks name it
    (`tuning._identity`) and its arguments exactly, its arrays by shape, dtype and a host one's values (no key
    bucket's: two launches a key shares compile two kernels), its hooks, the op's and its arguments', by what
    they compute (`tuning.KernelOp.identified`: every launch reads it, so it traces nothing), and the
    capacities of the `target` it is for that size its generated program (None for no GPU's). Clock rates
    are not code inputs once its config is chosen: an attached device and its compile-only target may
    report different rates while emitting exactly that config. Built once a kernel call's making for the
    op and the arguments (`tuning.once_a_call`: a derivation reads it at each config it weighs, under each
    weighing's collection, which it reads none of), held by the arguments' own mapping, which takes a weak
    reference where the bound arguments take none (slots): its tracers held no longer than the trace. Each
    read described the arguments and printed them before the call's table was read: a cold MLA step's
    derivations described 1.1M arguments (23 s of its 194 s)."""
    def described(name, value):
        if name in op.HOOKS:
            return op.identified(name, value)
        # A host constant (stated group sizes) by its values too: its tile's legality and walks read them.
        return jax.tree.map(lambda leaf: tuning.Stated.of(leaf) if isinstance(leaf, np.ndarray)
                            else (tuple(leaf.shape), str(leaf.dtype)) if hasattr(leaf, "dtype")
                            and hasattr(leaf, "shape") else leaf, value)
    # The tuner imports this module: read at a call.
    from dew.nn.kernels import tuning

    hardware = _hardware(target)
    given = arguments.arguments
    return tuning.once_a_call(given, ("launch identity", id(op), hardware), lambda: repr((
        hardware, tuning._identity(op), tuple((name, described(name, value)) for name, value in sorted(
            given.items())))), recorded=False)


def _hardware(target: targets.GpuTarget | None) -> tuple:
    """The capacities of `target` that size a launch's generated program (`_identity`, `held_body`): its
    generation, multiprocessors and shared memory; the device's generation for no GPU's."""
    return ((generation.device_generation(),) if target is None else
            (target.generation, target.multiprocessors, target.shared_limit))


def _digest(text: str) -> str:
    return hashlib.blake2b(text.encode(), digest_size=5).hexdigest()


def config_text(config: Hashable) -> str:
    """The text a launch's config is told apart by in every process (its `repr`, the same code's alike): what
    a certification's program is named by (`_certification_name`) and a pooled spill vote resolves
    (`report._agreed_refusals`)."""
    return repr(config)


def staged() -> int | None:
    """The scratch memory a program of the launch tracing (`launching`) stages at its config, as its template
    states it (`Template.staged_bytes`) on the target in effect: what a TPU kernel scopes its VMEM to
    (`mosaic_tpu.VmemRings.kernel`). None where no launch traces or its template states none."""
    pending = _TRACING.get()
    return None if pending is None else pending.staged


def launch_tracing() -> bool:
    """Whether a launch is tracing (`launching`), asked without its digest, whose identity a launch traces
    its own body to form (`launch_digest`): a span within that body asking it recursed without end."""
    return _TRACING.get() is not None


def called(kernel: KernelCall | Binary) -> Launch | None:
    """The launch that traced `kernel`, a call or a binary (`launched`, the digest of the launch that traced
    it); None where this process traced none."""
    return None if kernel.launched is None else traced(kernel.launched)


def traced(digest: str) -> Launch | None:
    """The launch this process traced under `digest`, its own or a kernel's identity within it (`named`, a
    report's `launch`), or None."""
    return _LAUNCHES.get(digest)


def derivation_inputs(op, arguments: tokamax.BoundArguments, target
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


def refusals_at(op, arguments: tokamax.BoundArguments, target: targets.GpuTarget | None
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


def refused(op, arguments: tokamax.BoundArguments, config: Hashable,
            target: targets.GpuTarget | None) -> bool:
    """Whether a compile of this process refused `op`'s launch of `arguments` at `config` on `target`: a
    kernel of it spilled or serialized its warpgroup MMAs (`refused_at`). A template's legality reads it, so
    its derivation takes the next config."""
    return bool(refused_at(op, arguments, config, target))


def refused_at(op, arguments: tokamax.BoundArguments, config: Hashable,
               target: targets.GpuTarget | None) -> frozenset[str]:
    """The names of `op`'s kernels a compile of this process refused at `config` for `arguments` on `target`
    (`Binary.refused`: spilling, or their warpgroup MMAs serialized): a launch of several kernels steps
    the one refused."""
    return names(_refused_kernels(refusals_at(op, arguments, target), config))


def names(kernels: Iterable[Refused]) -> frozenset[str]:
    """The names of refused `kernels` (`Refused`): what a refusal's readers step by, its roles aside."""
    return frozenset(kernel for kernel, _ in kernels)


def spilled_in(op, arguments: tokamax.BoundArguments, config: Hashable,
               target: targets.GpuTarget | None) -> dict[str, tuple[str, ...]]:
    """The roles each of `op`'s kernels a compile refused at `config` for `arguments` spilled in, by kernel
    name, as its refusal (`Refused`) states them: what a launch's ladder steps it by (row 6744). A kernel
    whose roles its compile left unread is absent; one read and spilling none (its warpgroup MMAs serialized
    alone) states `()`."""
    found = _refused_kernels(refusals_at(op, arguments, target), config)
    return {kernel: roles for kernel, roles in found if roles is not None}


Spilled = Iterable[str] | Mapping[str, tuple[str, ...] | None]
"""The kernels a refusal names (`refuse_launch`): their names, or each name with the roles its spill stood in
where its compile read them (`spilled`: `Binary.spilled_in`), kept with it (`Refused`) for its ladder."""


def spilled(binaries: Iterable[Binary]) -> dict[str, tuple[str, ...] | None]:
    """The refused `binaries` as a refusal names them (`Spilled`): each kernel's name and roles."""
    return dict(_joined((binary.kernel, binary.spilled_in) for binary in binaries))


def refuse_launch(op, arguments: tokamax.BoundArguments, config: Hashable, kernels: Spilled) -> None:
    """`op`'s launch of `arguments` at `config` refused in this context, as a compile finding `kernels`
    spilling refuses it (`settled`), so its derivation takes the next config: a compile gate's refusal,
    which compiles a launch apart from `compiled`."""
    _refused_launch(_identity(op, arguments, generation.gpu_target()), config, kernels)


def _refused_launch(identity: str, config: Hashable, kernels: Spilled) -> None:
    """The launch of `identity` (`_identity`: its op, arguments and target) refused at `config`, as
    `refuse_launch` refuses it: a settle of launches certified aside records each by the identity it queued
    it under, whatever GPU is in effect as it drains (row 12031)."""
    _record((identity, config), _refusal(kernels))


def _refusal(kernels: Spilled) -> frozenset[Refused]:
    """`kernels` refused, each with the roles it spilled in where they are stated (a mapping's values)."""
    roles = kernels if isinstance(kernels, Mapping) else {}
    return frozenset((kernel, roles.get(kernel)) for kernel in kernels)


def keep_refusal(op, arguments: tokamax.BoundArguments, config: Hashable) -> None:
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


_PULLED: contextvars.ContextVar = contextvars.ContextVar("certified_pulled", default=False)
"""Whether a launch traced here runs as reverse mode runs it (`pulled`)."""


def pulling() -> bool:
    """Whether a launch traced here runs as reverse mode runs it (`pulled`)."""
    return _PULLED.get()


def _reversed(op) -> bool:
    """Whether `op`'s launch runs, and is certified and named, as reverse mode runs it: traced in a
    gradient's product (`pulled`) or a pulled op (`tuning.KernelOp.pulled`, its tuner's candidates certified
    outside a gradient's trace in `tuning_run._candidates`), of an op whose call carries its derivative."""
    return (_PULLED.get() or op.pulled) and op.CARRIES_DERIVATIVE


@contextlib.contextmanager
def pulled() -> Iterator[None]:
    """Within the block, a gradient's product is traced: a launch whose call carries its own derivative
    (`tuning.KernelOp.CARRIES_DERIVATIVE`) is certified as reverse mode runs it, forward and pullback
    (`certified`), the kernels a gradient runs where they are not its call's without one
    (`recurrence_chunk._per_product`). A launch whose derivative is its caller's (a port's raw launch
    inside its rule's custom VJP) is certified as it is called."""
    with _records.scoped(_PULLED, value=True):
        yield


@contextlib.contextmanager
def certifying(device) -> Iterator[None]:
    """Within the block, launches' derived configs are certified on `device` (`certified`): a compile-only
    GPU's, which a process attached to no GPU names for the target it compiles for."""
    with _records.scoped(_CERTIFYING, device):
        yield


@dataclasses.dataclass
class Aside:
    """The launches a block certified aside (`certifying_aside`), by `report.certified`'s key, compiling on
    its pool (`report._submitted`, opened at the first launch it certifies, so a block capturing none reads
    no CPU quota and starts no thread); and each whose call the block's trace has not reached yet
    (`awaiting`), by its launch's digest (`launch_names.launch_digest`) and mode: its `pending` key."""
    opened: ThreadPoolExecutor | None = None
    pending: dict[tuple, _AsideLaunch] = dataclasses.field(default_factory=dict)
    awaiting: dict[tuple[str, bool], tuple] = dataclasses.field(default_factory=dict)
    closed: bool = False
    """Whether its block has ended (`_aside_block`), its pool shut: a launch submitted after (a settle's past
    the block, `lowered_aside`) is certified on the submitting thread."""


# Untraced (`_cache.untraced`): the block's pending launches change as it captures them, so a trace
# keyed on them would lower a later layer's calls apart from the first's, and a cold build would lower
# another program than a warm run.
_ASIDE: contextvars.ContextVar[Aside | None] = _cache.untraced(
    contextvars.ContextVar("certifying_aside", default=None))


@contextlib.contextmanager
def certifying_aside() -> Iterator[None]:
    """Certify independent launches alongside the trace, then settle their verdicts in trace order.
    Rungs after a refusal depend on the preceding verdict and certify in turn."""
    with settling():
        with _aside_block() as aside:
            yield
        _settled_aside(aside)


@contextlib.contextmanager
def _aside_block() -> Iterator[Aside]:
    """A block certifying aside (`certifying_aside`) whose launches its caller settles (`_settled_aside`):
    its compiles' pool, each compile waited for as it ends."""
    aside = Aside()
    try:
        with _records.scoped(_ASIDE, aside):
            yield aside
    except BaseException:
        # Its captures, which no settle keeps once its trace raised, withdrawn: the next asking lowers afresh.
        _withdrawn_captures(aside.pending.items())
        raise
    finally:
        aside.closed = True
        if aside.opened is not None:
            aside.opened.shutdown(wait=True)


@contextlib.contextmanager
def unblocked() -> Iterator[None]:
    """Within it, none of a block's state (launch tracing, aside, settle), as a launch's certification
    traced alone holds (`lowered_launch`, `replay.replayed`): its trace neither drains the block's pending
    launches nor steps past its misses."""
    with (_records.scoped(_TRACING, None), _records.scoped(_ASIDE, None), _records.scoped(_SETTLING, None)):
        yield


def _settled_aside(aside: Aside) -> frozenset[tuple]:
    """Each launch `aside` certified, kept as `certified` keeps one and dropped from the block's pending: a
    launch whose kernels the assembler refuses refused (`refuse_launch`), so a trace that took its config is
    traced afresh (`settled_trace`) and a program lowered at it lowered afresh (`refused_in`), its misses kept
    for that retry to record (`settling`, which every caller settles within), unless its derivation offers
    the config again (`_offered_again`), which neither retries. The keys of those refused, kept ones aside."""
    settlement = _SETTLING.get()
    assert settlement is not None
    if not aside.pending:
        # No launch certified aside, whose awaited calls go with it: certification's own settle is never read.
        aside.awaiting.clear()
        return frozenset()
    from dew.nn.kernels.templates import report

    return report.settled_aside(aside, settlement)


def _withdrawn_captures(captured: Iterable[tuple[tuple, _AsideLaunch]]) -> None:
    """Each of `captured` the block reserved withdrawn where it is still under way (`lowerings.withdrawn`),
    another caller's left to it (a duplicate compile of a lowering still running)."""
    for key, each in captured:
        if each.kernels is not None and each.owned:
            lowerings.withdrawn(key, each.kernels)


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
    deferred: list[tuple[tuple, Launch, tuple[Binary, ...], tuple]] = dataclasses.field(
        default_factory=list)

    def record(self, certified: tuple | None = None) -> None:
        """A passing config steps past earlier refusals of that launch in this registry.
        When the settle closes, record all remaining misses as unstepped."""
        registry = _SCOPE.get()
        ready = []
        with _GUARD:
            pending, self.deferred = self.deferred, []
            for entry in pending:
                key, _, _, reporting = entry
                stepped = (certified is None or (reporting[0] is registry and key[0] == certified[0]
                           and key[1] != certified[1] and key[2:] == certified[2:]))
                (ready if stepped else self.deferred).append(entry)
        if not ready:
            return
        # Deferred by certification alone (`report.settled_aside`), whose records they are.
        from dew.nn.kernels.templates import report

        for _, launch, kernels, reporting in ready:
            with _reported_in(reporting):
                report._recorded([(None, binary, launch) for binary in kernels],
                                 stepped=certified is not None)


def _reporting() -> tuple:
    """This context's `scope` registry (None: the process's) and open `recording`s: what deferred work
    records (refusals and misses), not the algebra's records' scope (`dew.algebra.records`), which no deferred
    work records into; work that records a rewrite or a stored lookup carries that scope too."""
    return _SCOPE.get(), _RECORDING.get()


@contextlib.contextmanager
def _reported_in(reporting: tuple) -> Iterator[None]:
    """Within the block, refusals and misses recorded in `reporting` (`_reporting`'s)."""
    registry, recordings = reporting
    with _records.scoped(_SCOPE, registry), _records.scoped(_RECORDING, recordings):
        yield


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
    try:
        with _records.scoped(_SETTLING, settlement):
            yield
    finally:
        settlement.record()


@contextlib.contextmanager
def targeting(mesh: jax.sharding.Mesh) -> Iterator[None]:
    """Within the block, a trace outside any mesh certifies as one under `mesh` does (`_certifying_device`):
    a run's trace outside its mesh (its start's, `Trainer._started`) on the GPU the run targets, not the
    host's own, which would certify the step's trace again on the mesh's (row 6824)."""
    with _records.scoped(_TARGETED, mesh):
        yield


def _certification_name(op: str, identity: str, config: Hashable, reverse: bool) -> str:
    """A certification's program's name in JAX's trace, lowering and compile events, so a start's receipt
    tells each certification's program apart: its op, its launch's identity and its config, digested."""
    suffix = '_reverse' if reverse else ''
    return f"certified_{op}_l{_digest(identity)}_c{_digest(config_text(config))}{suffix}"


def is_certification(called: str) -> bool:
    """Recognize the whole launch and configuration identity in a JAX program name."""
    return re.fullmatch(r"certified_\w+_l[0-9a-f]{10}_c[0-9a-f]{10}(?:_reverse)?", called) is not None


def price_settings() -> tuple[contextvars.ContextVar, ...]:
    """Named certification options a price can state, beside a compile's (`compiling.price_settings`).
    Individual launch refusals are facts instead."""
    return _CERTIFYING, _TARGETED, _PULLED, _FORM


@_facts.traced_fact
def refusal_snapshot() -> tuple[tuple[str, Hashable, frozenset[Refused]], ...]:
    """The ordered refusals in this context, including the roles of spilled kernels. A trace
    that asks for the whole registry depends on all of it. Ordinary launches ask only for their
    own entries (`refusals_of`). A validated plan hands these on explicitly (`refuse` within
    `scope`). A shared compilation cache alone must never transfer them between programs."""
    return _snapshot()


def _snapshot() -> tuple[tuple[str, Hashable, frozenset[Refused]], ...]:
    """Bookkeeping for dispatch and settlement. Taking a snapshot to check recorded
    facts must not record a dependency on every other launch in the process."""
    with _GUARD:
        return _ordered((_READING.get() or _registry()).refused)


def refusals_held(begun: tuple, read: Reading, program: jax_core.Jaxpr
                  ) -> tuple[tuple[str, Hashable, frozenset[Refused]], ...] | None:
    """This context's refusals (`refusal_snapshot`) where they hold all of `begun`, those the trace of
    `program` that `read` read began under, and more, each more one its launch's derivation offers again
    past it (`keep_refusal`) or one the trace recorded itself and `program` launches nowhere
    (`_launched_in`): its own step past a launch it certified inline (`tuning.KernelOp._certified`). The
    program is then the one a trace under them makes, kept rather than traced again
    (`options.OuterProgram._traced`). None where none was added, one of `begun` is gone, or one is another
    thread's not kept: a refusal a trace read may choose its path without the program launching its config
    (a fusion read off a plain launch's legality), so only a fresh trace answers it."""
    now, kept = _snapshot(), _kept()
    added = set(now) - set(begun)
    if not added or not set(begun) <= set(now):
        return None
    with _GUARD:
        own = set(_ordered(read.refused)) - set(begun)
    if {(identity, config) for identity, config, _ in added - own} - kept:
        return None
    launched = {(identity, config) for identity, config, _ in own} - kept
    return None if launched and launched & _launched_in(program) else now


def _launched_in(program: jax_core.Jaxpr) -> set[tuple[str, Hashable]]:
    """A traced program's `_launches`, each launch its kernels name, its identity and config (`traced`): a
    Mosaic GPU call's by the launch its call carries (`launch_declared`), any other's by its kernel's name
    (`named`); none within a kernel's body."""
    from jax._src.pallas.mosaic_gpu import core as gpu_core

    from dew.nn import programs

    found = set()

    def walked(inner) -> None:
        for equation in inner.eqns:
            if not programs.opaque(equation):
                for body in programs.bodies(equation):
                    walked(body)
                continue
            params = equation.params
            if (digest := (equation.ctx.xla_metadata or {}).get(LAUNCH)) is None:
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
    this context. A handed plan seeds these inside its own `scope`, not unioned with unrelated
    decisions the receiving process already holds."""
    refused_within = False
    for identity, config, kernels in entries:
        refused_within |= _entered((identity, config), frozenset(map(_refused, kernels)))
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
    telemetry: a `scope`'s own within it."""
    with _GUARD:
        return tuple(_registry().missed)


@contextlib.contextmanager
def recording() -> Iterator[Recorded]:
    """Within the block, every miss this context records and the algebra's rewrites, pass timings and
    stored lookups (`Recorded`, `dew.algebra.records.recording`), as well as all its registry's, not only a
    search's own; a replacement's are recorded once it is kept (`records.commit`)."""
    recorded = Recorded()
    with _records.scoped(_RECORDING, (*_RECORDING.get(), recorded)), records.recording(recorded):
        yield recorded


@contextlib.contextmanager
def scope() -> Iterator[None]:
    """Within the block, this context's compiles refuse and record apart from the process's: its refusals,
    misses and the algebra's records (`dew.algebra.records.scope`) start empty and go with it, other
    threads' and the process's left as they are."""
    with _records.scoped(_SCOPE, _Registry()), records.scope():
        yield


@contextlib.contextmanager
def _proposing(entries: list[tuple[tuple[str, Hashable], Refused]]) -> Iterator[Recorded]:
    """Refusals visible while deriving and compiling a replacement, each kernel with its roles (`Refused`),
    without changing the kept program's registry or its file; every rewrite and pass the replacement's trace
    records, which a successful replacement commits after this scope ends (`records.commit`)."""
    registry = _registry()
    with _GUARD:
        proposed = dict(registry.refused)
    for identity, kernel in entries:
        proposed[identity] = _joined(proposed.get(identity, frozenset()) | {kernel})
    # Record lookup work immediately, and the replacement's rewrites only once it is kept.
    proposal = Recorded()
    with _reported_in((_Registry(refused=proposed), (proposal,))), records.proposing(proposal):
        yield proposal


def _new_miss(miss: Miss) -> bool:
    """A later recording still sees a miss the registry already logged."""
    with _GUARD:
        registry = _registry()
        for recording in _RECORDING.get():
            if miss not in recording.missed:
                recording.missed.append(miss)
        if miss in registry.missed:
            return False
        registry.missed.append(miss)
        return True


def _joined(kernels: Iterable[Refused]) -> frozenset[Refused]:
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


def _record(refusal: tuple[str, Hashable], kernels: frozenset[Refused]) -> None:
    if _entered(refusal, kernels):
        raise ReadingRefused(refusal)


def _entered(refusal: tuple[str, Hashable], kernels: frozenset[Refused]) -> bool:
    """Register a refusal and tell a frozen reader if its held trace must end.
    Other readers see their own updates immediately, independent of concurrent compiles."""
    registry, read = _registry(), _READING.get()
    with _GUARD:
        if refusal not in registry.refused:
            # A newly refused config can change which older configs its launch offers again.
            registry.kept -= {key for key in registry.kept if key[0] == refusal[0] and key != refusal}
        for holder in (registry, read):
            if holder is None:
                continue
            before = holder.refused.get(refusal, frozenset())
            after = _joined(before | kernels)
            if isinstance(holder, Reading) and holder.frozen:
                return before != after
            holder.refused[refusal] = after
            holder.by_launch.pop(refusal[0], None)
    return False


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
    refused = {(identity, config) for identity, config, _ in _snapshot()} - _kept()
    return _launches(program) & refused if refused else set()
