"""Select a kernel from the call's static facts and the target's capabilities.
Eligibility is lazy because a requirement can itself derive and certify a plan.
`selected` only resolves the kernel, `decided` retains its reason, and `select`
publishes the decision to the trace. An unavailable lowering always raises.
"""

from __future__ import annotations

import contextlib
import contextvars
import dataclasses
import functools
from collections.abc import Callable, Hashable, Iterator, Mapping
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from .call_scope import call_apart, one_call

if TYPE_CHECKING:
    from .generation import Choice, Route


@dataclasses.dataclass(frozen=True)
class Refusal:
    """Why the kernel a target prefers does not take a call, from the call's own facts on that
    target (its shapes, dtypes, mask): a stable `code`, which a kernel's `SUPPORTS` keys its declared
    limits on, and the `detail` a log names. What the host cannot lower is no refusal (`Unlowerable`)."""

    code: str
    detail: str
    row: str | None = None
    """The roadmap or ledger row that tracks lifting the limit (`dew.nn.kernels.selection.Requirement`),
    `INHERENT` where no implementation of the kernel lifts it, None for a refusal no requirement gives
    (an analysis's own, which its op's requirements read)."""

    kind: str = 'capability'
    """A capability, measured preference, or structural handoff, as the selector treats it."""

    def __str__(self) -> str:
        return self.detail


@dataclasses.dataclass(frozen=True, init=False)
class Requirement[C]:
    """One fact a kernel needs of a case `C`, the description its op's selector reads: its `analysis` of a
    case gives the refusal a failing call gets (its `code` and the detail a log names), or None where the
    case holds it (`generation`'s facts, honouring `assumed`). A limit the code could lift names the `row`
    of the roadmap or ledger that tracks lifting it; one no implementation of the kernel lifts names
    `INHERENT`; every refusal the requirement reports carries them (`check`). Its `kind` is 'capability',
    what the kernel cannot compute; 'measured', where the target measured another kernel faster or never
    qualified this one, which a forced choice overrides; or 'handoff', a call structurally outside what the
    kernel applies to, which it hands to the op's next kernel even when forced.

    Built from a predicate, `Requirement(code, holds, detail, row, kind)`: it holds where `holds(case)` does,
    its refusal `code` with `detail` (text, or a function of the case); or from an analysis that finds its
    own refusal (`analysed`)."""

    code: str
    analysis: Callable[[C], Refusal | None]
    row: str
    kind: str

    def __init__(self, code: str, holds: Callable[[C], bool] | None = None,
                 detail: str | Callable[[C], str] = "", row: str = "", kind: str = 'capability', *,
                 analysis: Callable[[C], Refusal | None] | None = None) -> None:
        if not row:
            raise ValueError(f"requirement {code!r} names the row that tracks lifting it, or INHERENT")
        if kind not in ('capability', 'measured', 'handoff'):
            raise ValueError(f"requirement {code!r} is of kind {kind!r}, not capability, measured or handoff")
        if holds is not None and analysis is None:
            def predicate(case: C, holds: Callable[[C], bool] = holds) -> Refusal | None:
                return None if holds(case) else Refusal(code, detail(case) if callable(detail) else detail)

            analysis = predicate
        elif (holds is None) == (analysis is None):
            raise ValueError(f"requirement {code!r} is a predicate `holds` or an `analysis`, one of them")
        for name, value in (("code", code), ("analysis", analysis), ("row", row), ("kind", kind)):
            object.__setattr__(self, name, value)

    def holds(self, case: C) -> bool:
        """Whether `case` meets the requirement."""
        return self.analysis(case) is None

    def asked(self, forced: bool) -> bool:
        """Whether a call is asked it: forcing a kernel passes over what its targets measured."""
        return not (forced and self.kind == 'measured')

    def check(self, case: C) -> Refusal | None:
        """The refusal `case` gets, under the requirement's kind and its row where the analysis's refusal
        names none (one it forwards from another op's kernel names that kernel's), or None when it holds."""
        found = self.analysis(case)
        return None if found is None else dataclasses.replace(found, row=found.row or self.row,
                                                              kind=self.kind)


def analysed[C](code: str, analysis: Callable[[C], Refusal | None], row: str,
                kind: str = 'capability') -> Requirement[C]:
    """The requirement an analysis decides: it reports the analysis's own refusal, its code and detail, under
    its kind and its row where the analysis's refusal names none (one it forwards from another op's kernel
    names that kernel's). A function, not a method of `Requirement`: its case in a return position would
    make the requirement's case invariant, and a requirement of a protocol's case would no longer serve its
    ops'."""
    return Requirement(code, row=row, kind=kind, analysis=analysis)


@dataclasses.dataclass(frozen=True)
class Kernel[C]:
    """A kernel an op may run: `supports`, its requirements in the order a refusal names them; whether it is
    `generic`, taking what the others turn down; whether it is `reverse_only`: it defines its reverse-mode
    derivative alone (a `jax.custom_vjp`, its backward traced after the call), so forward mode takes its
    tangents from another path computing the same function (`dew.nn.attention.forward_differentiable`);
    forward mode differentiates the others, JAX's own products or stating their own tangents, as written.

    What compiles its launches: JAX's own operations, which every backend compiles (`portable`: XLA's program,
    a reference, products apart or joined, each running its own selection); Rime's composites (`rime`), which
    XLA's CUDA backend lowers through Rime's custom calls and Rime's PJRT plugin compiles itself; else one of
    XLA's kernel languages (Pallas's Mosaic GPU, Triton and TPU, cuDNN, CUTLASS), which only XLA lowers, so a
    program Rime's plugin compiles refuses it (`generation.xla_lowers`). Whether a kernel takes what others
    turn down (`generic`) says nothing of this: a generic kernel may be a Triton launch."""

    name: str
    supports: tuple[Requirement[C], ...]
    generic: bool = False
    reverse_only: bool = False
    portable: bool = False
    rime: bool = False

    @functools.cached_property
    def requirements(self) -> tuple[Requirement[C], ...]:
        """What the kernel needs of a call, in the order a refusal names it: `supports`, after XLA compiling
        the program where the kernel is in one of XLA's kernel languages."""
        if self.portable or self.rime:
            return self.supports
        from . import generation

        compiled = Requirement[C](
            'compiler', lambda _: generation.xla_lowers(),
            "Rime's PJRT plugin compiles the program: it lowers Rime's composites and JAX's operations, and "
            "none of XLA's kernel languages (Pallas, Triton, cuDNN, CUTLASS)", generation.INHERENT)
        return (compiled, *self.supports)

    def refusing(self, case: C, forced: bool = False, after: int = 0) -> tuple[Refusal, int] | None:
        """The first refusal `case` gets of the requirements from `after` on, beside where those after its own
        begin, none of them evaluated; None where every one it is asked holds."""
        for at in range(after, len(self.requirements)):
            requirement = self.requirements[at]
            if requirement.asked(forced) and (refusal := requirement.check(case)) is not None:
                return refusal, at + 1
        return None

    def refusals(self, case: C, forced: bool = False, after: int = 0) -> Iterator[Refusal]:
        """The refusals `case` gets of the requirements from `after` on, in their order, each requirement
        evaluated only as the next refusal is asked for, since it may plan the call its predecessors admit
        (`refusing`)."""
        while (found := self.refusing(case, forced, after)) is not None:
            refusal, after = found
            yield refusal

    def refused(self, case: C, forced: bool = False) -> Refusal | None:
        """The first refusal `case` gets, no requirement after it evaluated; None where every one holds."""
        found = self.refusing(case, forced)
        return None if found is None else found[0]


@runtime_checkable
class Celled(Protocol):
    """A case an op with declared cells reads (`Op.declared`): its `cell`, the measured scope (a template's
    instruction family, `targets.family`, None outside every family; a standalone kernel's device generation,
    `generation.device_generation`) and the kind of call it is, as the object its op states it by (a GEMM's
    `grouped_cells.Kind`, a norm's rows' dtype, a recurrence's product)."""

    @property
    def cell(self) -> tuple[str | None, Hashable]: ...


@dataclasses.dataclass(frozen=True)
class Op[C]:
    """A family of ops one selector serves: its `choice` (the name `chosen` and routes use), its `kernels` in
    the order the selector tries them after the preferred one, `preferred(case)` the op's own rule for the
    kernel it prefers (where it names none, or the op states no rule, the first of its kernels that takes the
    case, `select`), `unlowered(kernel)` why this host cannot lower the target's kernel, None where it lowers
    it (`Unlowerable`), and `declared`: each cell (`Celled.cell`) with a specific preference, its kernel
    and either its own timing receipt or a reason for the preference. A declared cell runs its
    kernel where it takes the call; any other call, and a declared one its kernel cannot run, the op's
    order."""

    choice: Choice
    kernels: tuple[Kernel[C], ...]
    preferred: Callable[[C], str | None] | None = None
    unlowered: Callable[[str], str | None] = lambda kernel: None
    # A cell's kind is its op's own object (`Celled.cell`); a mapping's keys are invariant, so each op's
    # table states its own kind and the field takes any.
    declared: Mapping[tuple[str | None, Any], tuple[Kernel[C], str | Refusal]] = dataclasses.field(
        default_factory=dict, compare=False, hash=False)
    named_from: Mapping[tuple[Choice, str], str] = dataclasses.field(
        default_factory=dict, compare=False, hash=False)
    """Another op's named choice that names this one's kernel, unless this call or op names its own.
    Entries are ordered, as the op's requirements and candidates are."""

    def __post_init__(self) -> None:
        # Each declared cell runs one of the op's kernels, in a scope a device generation or its instruction
        # family states: one that names another, or no scope, matches no call.
        from . import targets

        if not self.declared:
            return
        scopes = {*targets.TARGETS, *map(targets.family, targets.TARGETS)}
        for (scope, _), (kernel, _) in self.declared.items():
            if kernel not in self.kernels or scope not in scopes:
                raise ValueError(f"{self.choice} declares {kernel.name!r} in {scope!r}, which matches no "
                                 f"call: its kernels are {', '.join(each.name for each in self.kernels)}")

    def kernel(self, name: str) -> Kernel[C]:
        for kernel in self.kernels:
            if kernel.name == name:
                return kernel
        raise ValueError(f"{self.choice} has no kernel {name!r}; its kernels are "
                         f"{', '.join(kernel.name for kernel in self.kernels)}")

    def bound[**P, R](self, call: Callable[P, R]) -> Callable[P, R]:
        """Keep this op's named choice when `call` runs later; with no named choice, the later call keeps
        deciding in the scope where it runs. The call holds the choice and its kernel's name alone, never
        the op: stating the op (a marked span's key, `dew._stated`) walks its every declared cell at each
        span."""
        requested = _named(self, None)
        if requested is None:
            return call
        choice = self.choice

        @functools.wraps(call)
        def scoped(*args: P.args, **kwargs: P.kwargs) -> R:
            from . import generation

            with generation.chosen(**{choice: requested}):
                return call(*args, **kwargs)

        return scoped


class Unlowerable(RuntimeError):
    """A kernel the target runs that this host cannot lower for it (`Op.unlowered`: traced for an assumed
    GPU on a host without the kernel's library): no kernel lowers in its place, as the program would not be
    the GPU's (row 4616), so a compile ahead refuses the program, naming it. The op's `choice`, the
    `kernel`, `why`, and the `program` a compile ahead refuses for it (`refusing`)."""

    def __init__(self, choice: str, kernel: str, why: str, program: str | None = None) -> None:
        super().__init__(f"{choice} kernel {kernel!r} does not lower on this host: {why}"
                         + ("" if program is None else f" (program {program!r} not compiled ahead)"))
        self.choice, self.kernel, self.why, self.program = choice, kernel, why, program

    def refusing(self, program: str) -> Unlowerable:
        """This refusal as a compile ahead states it: `program`, the program it refuses."""
        return Unlowerable(self.choice, self.kernel, self.why, program)


class KernelRefused(ValueError):
    """A forced kernel that does not take a call: the op's `choice`, the `kernel` chosen, its first
    refusal, which its message names, and `later`, which asks the call for the refusals after it, as
    `refusals` reads them; None where no requirement follows the first's."""

    def __init__(self, choice: str, kernel: str, first: Refusal,
                 later: Callable[[], Iterator[Refusal]] | None = None) -> None:
        super().__init__(f"{choice} kernel {kernel!r} was chosen and does not take this call: "
                         f"{first.code}: {first.detail}")
        self.choice, self.kernel, self.first = choice, kernel, first
        self._refusals = [first] if later is None else _asked_here(later)

    @property
    def refusals(self) -> list[Refusal]:
        """Every refusal of the call, in the kernel's order: its first, then those of the requirements after
        it, evaluated on this first request in the context that refused the call, wherever they are read
        (`_asked_here`)."""
        # The question until it is answered, then its answer, in one store: a reader finds either whole, and
        # the refused call's context goes with the question.
        found = self._refusals
        if not isinstance(found, list):
            found = self._refusals = [self.first, *found()]
        return found


def _asked_here(asks: Callable[[], Iterator[Refusal]]) -> Callable[[], list[Refusal]]:
    """The refusals `asks` gives, asked when called, later and wherever that is, as they would be asked here:
    of this trace's target, meshes, kernel choices, numerics and settings, which a requirement reads as it
    plans the call. Each reader asks in a copy of this context, which only one thread may run in at a time,
    and with a table of its own (`call_scope.call_apart`). No fact read then reaches a recording that stood
    here, whose value is made, and an interrupt leaves the reader's own context as it stood
    (`interrupts_let_within`), the reasons to be asked again."""
    from dew import _cache, _facts
    from dew._interrupts import interrupts_let_within
    from dew.nn.programs import meshes_again

    context, carried, meshes = contextvars.copy_context(), _cache.carried(), meshes_again()

    @contextlib.contextmanager
    def here() -> Iterator[None]:
        with _facts.detached(), call_apart(), meshes(), carried():
            yield

    return lambda: context.copy().run(interrupts_let_within, here(), lambda: list(asks()))


_GENERATION_MOD = None


def _generation_mod():
    global _GENERATION_MOD
    if _GENERATION_MOD is None:
        from . import generation

        _GENERATION_MOD = generation
    return _GENERATION_MOD


def forced(choice: Choice) -> str | None:
    """The kernel `generation.chosen` names for `choice` within its block, or None (`generation.kernel_named`,
    a fact a trace reads)."""
    return _generation_mod().kernel_named(choice)


def _named(op: Op, named: str | None) -> str | None:
    if (requested := named or forced(op.choice)) is not None:
        return requested
    return next((kernel for (parent, choice), kernel in op.named_from.items() if forced(parent) == choice),
                None)


def portable[*Ts, T](by: Op | Route, fn: Callable[[*Ts], T], *args: *Ts, named: str | None = None) -> T:
    """`fn(*args)`, an op's portable arm: where the call (`named`) or the run (`generation.chosen`,
    `Op.named_from`) names the op's XLA kernel, or its route (`by`, decided earlier) states that it did
    (`Route.forced`), each operation it lowers, its derivatives' and its mapped bodies' too, marked as Rime's
    Stage 5 fusion leaves it (`composites.common.xla_passthrough`), so the named op runs as XLA writes it
    while every other operation of the program fuses as it would, and a Rime launch it chose within stays
    Rime's; as written elsewhere."""
    if (_named(by, named) if isinstance(by, Op) else by.forced) != 'xla':
        return fn(*args)
    from dew._rime.composites.common import xla_passthrough

    return xla_passthrough(fn, *args)


def select[C](op: Op[C], case: C, named: str | None = None, *, preference: tuple[str, ...] = ()) -> Route:
    """The kernel `op` runs for `case` on the target, reported as its route: `named` (or the kernel
    `chosen` names) where it takes the case, else the op's preference (`preferred`, or the first of its
    kernels that takes the case), else the first of the op's kernels that does. A named kernel that does
    not take the case raises with its first refusal, its measured requirements aside, unless that refusal
    is a handoff, which goes to the op's next kernels (a generic one to the next generic ones). A call's
    soft `preference`, where neither `named` nor `chosen` forces a kernel, is its own order of the op's
    kernels: the first of them that takes the case, the first passing what the targets measured of it as a
    named kernel does, with its refusal reported. `Op.named_from` declares a named dependency where
    neither the call nor this op names its own kernel. `Route.forced` states what forced the route; a kernel
    this host cannot lower for the target raises `Unlowerable`."""
    # A draw's dispatch is none of the run's (`generation.drawing`): reported nowhere (`published`).
    return _generation_mod().published(decided(op, case, named, preference=preference))


def decided[C](op: Op[C], case: C, named: str | None = None, *, preference: tuple[str, ...] = ()) -> Route:
    """`select`'s route for `case`, reported nowhere (`generation.routed`): what a caller asking which kernel
    a call would run holds, publishing it where that dispatch runs (`generation.published`), raising as
    `select` does."""
    kernel, preferred, refusal, insisted = _decided(op, case, named, preference)
    return _generation_mod().routed(op.choice, kernel=_lowered(op, kernel).name, preferred=preferred,
                                    refusal=refusal, forced=insisted)


def selected[C](op: Op[C], case: C, named: str | None = None, *, preference: tuple[str, ...] = ()
                ) -> Kernel[C]:
    """The kernel `select` runs for `case`, reporting nothing: what a caller reads ahead of the dispatch
    that reports it; raising as `select` does."""
    return _lowered(op, _decided(op, case, named, preference)[0])


def _lowered[C](op: Op[C], kernel: Kernel[C]) -> Kernel[C]:
    """`kernel`, which this host lowers for the target, else `Unlowerable` (`Op.unlowered`)."""
    if (why := op.unlowered(kernel.name)) is not None:
        raise Unlowerable(op.choice, kernel.name, why)
    return kernel


def _decided[C](op: Op[C], case: C, named: str | None, preference: tuple[str, ...]
                ) -> tuple[Kernel[C], str, Refusal | None, str | None]:
    """Resolve one call, as a part of its making (`call_scope.one_call`): what its kernels' requirements build
    once a call (`call_scope.once_a_call`: a launch's description, its tiles' verdicts) built once however
    many of them ask, where a question outside a kernel's own call (a route a backward keeps, a fused region's
    analysis, a test's) built them again at each config its derivation weighed: a GH200 dense product's
    route described its launch 119,000 times, 39 s of a cold trace."""
    return one_call(_resolved)(op, case, named, preference)


def _resolved[C](op: Op[C], case: C, named: str | None, preference: tuple[str, ...]
                 ) -> tuple[Kernel[C], str, Refusal | None, str | None]:
    """`_decided`'s resolution. Only the first rejection is needed unless the caller asks for more."""
    if _generation_mod().draws():
        # A draw derives no launch (`generation.drawing`): JAX's own program first, which plans nothing, where
        # the op has one; a generic kernel that plans its launch to answer (Rime's GEMMs) only where none.
        for kernel in sorted((kernel for kernel in op.kernels if kernel.generic),
                             key=lambda kernel: not kernel.portable):
            if kernel.refused(case, forced=True) is None:
                return kernel, kernel.name, None, None
    insisted = _named(op, named)
    if insisted is None and not preference:
        return _automatic(op, case)

    candidates = ([op.kernel(name) for name in preference] if insisted is None
                  else _forced_order(op, op.kernel(insisted)))
    first = candidates[0]
    refusal = None
    for kernel in candidates:
        if (found := kernel.refusing(case, forced=kernel is first)) is None:
            return kernel, first.name, refusal, insisted
        if kernel is first:
            refusal = found[0]
            if insisted is not None and (held := _named_refusal(op, kernel, case, found)) is not None:
                raise held
    raise ValueError(f"no {op.choice} kernel takes this call ({refusal})")


def _named_refusal[C](op: Op[C], named: Kernel[C], case: C,
                      found: tuple[Refusal, int] | None) -> KernelRefused | None:
    """What `select` raises where the run names `named` for `case`, whose first refusal of it, its measured
    requirements unasked, is `found` (`Kernel.refusing`'s): that refusal where it hands the call to no other
    kernel, the requirements past it that a named kernel is asked read on demand; None where it raises
    none."""
    if found is None or found[0].kind == "handoff":
        return None
    failed, after = found
    follow = any(each.asked(forced=True) for each in named.requirements[after:])
    return KernelRefused(op.choice, named.name, failed, functools.partial(
        named.refusals, case, forced=True, after=after) if follow else None)


def select_held[C](op: Op[C], case: C) -> str | KernelRefused:
    """The kernel `select` reports for `case`, or the refusal it raises held rather than raised: what a
    caller deferring a named kernel's refusal to the part of a call it concerns reads
    (`recurrence_chunk._per_product`'s reverse mode, whose forward runs the named kernel)."""
    try:
        return select(op, case).kernel
    except KernelRefused as refused:
        # Its own named kernel's refusal alone; another op's, raised in its selection, is that op's.
        if refused.choice != op.choice:
            raise
        return refused


def _forced_order[C](op: Op[C], first: Kernel[C]) -> list[Kernel[C]]:
    """A structural handoff from a named native continues in declaration order.
    A generic choice can hand off only to another generic kernel."""
    if first.generic:
        return [first, *(k for k in op.kernels if k.generic and k is not first)]
    return list(op.kernels[op.kernels.index(first):])


def _automatic[C](op: Op[C], case: C) -> tuple[Kernel[C], str, Refusal | None, None]:
    """Try a measured winner first. If it refuses the call, its answer is still valid when
    the preference rule or the default order reaches it. Never derive an unneeded plan."""
    rejected: dict[str, Refusal] = {}
    if op.declared and isinstance(case, Celled) and (record := op.declared.get(cell := case.cell)):
        winner, receipt = record
        if (failed := winner.refused(case)) is None:
            target = None if op.preferred is None else op.preferred(case)
            preferred = target or next((k.name for k in op.kernels if not k.generic), op.kernels[0].name)
            reason = None
            if preferred != winner.name:
                # A port can be selected on its upstream reference's
                # performance. Only a direct receipt names a measured winner.
                reason = receipt if isinstance(receipt, Refusal) else Refusal(
                    "measured", f"{winner.name} measured faster than {preferred} on this cell "
                    f"({', '.join(str(part) for part in cell if part)}): {receipt}",
                    "measured: the fastest measured route (kernel-templates.md §7)", kind="measured")
            return winner, preferred, reason, None
        rejected[winner.name] = failed

    preferred = None if op.preferred is None else op.preferred(case)
    if preferred is None:
        candidates = sorted(op.kernels, key=lambda k: k.generic)
    else:
        first = op.kernel(preferred)
        candidates = [first, *(k for k in op.kernels if k is not first)]
    if not (candidates[0].portable or candidates[0].rime or _generation_mod().xla_lowers()):
        # Where Rime compiles the program, its composites stand in for the kernel languages of the target's
        # kernel: a Rime kernel goes before the portable ones.
        candidates = [candidates[0], *sorted(candidates[1:], key=lambda k: not k.rime)]
    for kernel in candidates:
        failed = rejected.get(kernel.name) or kernel.refused(case)
        if failed is None:
            if preferred is None and not kernel.generic:
                return kernel, kernel.name, None, None
            requested = candidates[0].name
            return kernel, requested, rejected.get(requested), None
        rejected[kernel.name] = failed
    raise ValueError(f"no {op.choice} kernel takes this call ({rejected.get(candidates[0].name)})")
