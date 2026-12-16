"""What every algorithm template shares: a launch whose config fits the device, derived from its facts
(`Template.derived`) and the same on every run, nothing ranked (kernel-templates.md §7), with the shared
memory a program stages at it (`staged_bytes`); and one call of a template's implementations (`Call`),
whose eligibility a selector over them reads (`dew.nn.kernels.selection`).
"""

import collections
import dataclasses
import functools
import logging
from collections.abc import Callable, Hashable, Mapping, Sequence
from typing import ClassVar, TypeGuard

import tokamax

from dew import _cache, _code, _facts
from dew._facts import Held
from dew.nn.kernels import generation, targets, tuning, verdict_store
from dew.nn.kernels.templates import report, resources
from dew.nn.precision import wide_cpu_arithmetic

_log = logging.getLogger(__name__)

DERIVATIONS_HELD = 4096
"""The launches' derived configs a process keeps (`_derived_once`), the least recently read dropped past
them: a model's distinct launches (each call's shapes and dtypes on its target)."""

_DERIVED: collections.OrderedDict[Hashable, Held[Hashable]] = collections.OrderedDict()
"""Each launch's derived config by what its derivation reads (`_derived_once`, held through
`_cache.holding`), the least recently read first."""


SETTINGS = (_facts.matmul_precision, _facts.x64, wide_cpu_arithmetic)
"""The process's settings a derivation reads (`dew._facts`), which its key states (`derivation_contexts`):
JAX's matmul precision, at which an fp32 attention call's parts sum (the Mosaic mainloop refused above the
default), and x64, which refuses the GEMM kernels; and the tests' wide CPU arithmetic, which a launch's
legality and price read (`dew.nn.precision.wide_cpu_arithmetic`)."""


def derivation_contexts() -> tuple:
    """The contexts a launch's derivation reads beside the launch (`_derived_once`): the run's numerics, its
    algebra pass and its kernel choices (`dew._cache`), and the settings it reads (`SETTINGS`)."""
    return (_cache.NUMERICS.value, _cache.ALGEBRA.value, _cache.KERNEL_CHOICES.value,
            *(setting() for setting in SETTINGS))


def _derived_once(derive: Callable) -> Callable:
    """A launch's `derived`, run once for what it reads: the call, the target and the configs its compiles
    refused (`report.derivation_inputs`), and the contexts its forms and costs read (`derivation_contexts`:
    the run's numerics, algebra pass and kernel choices, the settings); held through `_cache.holding`, the
    latest `DERIVATIONS_HELD`; every later eligibility check and planner candidate reads that once; a start
    after reads it from the tuning store (`_kept_derivation`)."""
    @functools.wraps(derive)
    def derived(self, ba: tokamax.BoundArguments, target: targets.GpuTarget):
        inputs = report.derivation_inputs(self, ba, target)
        contexts = derivation_contexts()
        return _cache.holding(_DERIVED, (derive, inputs, *contexts),
                              lambda: _kept_derivation(derive, self, ba, target, inputs, contexts),
                              DERIVATIONS_HELD)

    return derived


def _kept_derivation(derive: Callable, op, ba: tokamax.BoundArguments, target: targets.GpuTarget,
                     inputs: tuple, contexts: tuple) -> Hashable | None:
    """`derive`'s config for `ba` on `target`: an earlier start's derivation where the tuning store holds it
    under what decides it (`_derivation_key`, `verdict_store.stored_choice`), else derived and kept there,
    since pricing a template's candidates traces each one's launches. Derived each start where no key states
    what decides it."""
    key = _derivation_key(derive, op, ba, inputs, contexts)
    if key is None:
        return derive(op, ba, target)
    if isinstance(stored := verdict_store.stored_choice(target.generation, key), tuple):
        config, *kept = stored
        # Each read again as its derivation read it, for a holding around this one: none refused since, it
        # holds.
        refused = [report.refusals_of(identity) for identity in (kept[0] if kept else ())]
        return config if not any(refused) else derive(op, ba, target)
    with _facts.recording() as reads:
        config = derive(op, ba, target)
    # Kept only where its key states every fact it read, each answering as the key holds it: its own
    # launch's refusals as its snapshot (`report.refusals_of`; a refusal another compile records meanwhile
    # would step it to a config the key does not state, row 15491) and the settings as its contexts
    # (`SETTINGS`); another fact's answer would hold it where that answer no longer does. Another launch's
    # refusals read as none (a GEMM's rungs, each read at its own launch: `gemm.producers._spilled`) are kept
    # with it by that launch's identity, read again where it is read (row 6593: a warm start derived each
    # such GEMM launch afresh, seconds of its tracing).
    keyed: dict[Hashable, Hashable] = {_fact(report.refusals_of, inputs[0]): _facts.stated(inputs[2]),
             **{_fact(setting): _facts.stated(value)
                for setting, value in zip(SETTINGS, contexts[-len(SETTINGS):], strict=True)}}
    besides = []
    for read, (_, answer) in reads.items():
        if keyed.get(read, _UNKEYED) == answer:
            continue
        match read, answer:
            case (str(reader), ((str(identity),), ())), frozenset() if reader == _REFUSALS and not answer:
                besides.append(identity)
            case _:
                return config
    verdict_store.store_choice(target.generation, key, (config, tuple(sorted(besides))))
    return config


_UNKEYED = object()
"""A fact's answer a stored derivation's key does not state (`_kept_derivation`): equal to no answer."""

_REFUSALS = f"{report.refusals_of.__module__}.{report.refusals_of.__qualname__}"
"""A launch's refusals as a recording reads them (`report.refusals_of`): another launch's read as none, a
stored derivation keeps by its identity (`_kept_derivation`)."""


def cheapest_bounded[T, P](candidates: Sequence[T], price: Callable[[T], P | None],
                           bound: Callable[[T], P]) -> T:
    """The candidate `price` prices least, list order breaking ties and an unpriced one (None) after every
    priced one, as pricing every candidate chooses it, pricing only those a bound leaves able to: each in the
    order of its `bound`, a lower bound of its price (`bound(c) <= price(c)` wherever `price` prices `c`, as
    the price orders), the rest left unpriced once the least of their bounds exceeds the least price found,
    none of them able to price below it nor to tie it. A derivation's candidates each traced and counted to be
    priced (a launch's emission count) are traced only where they can win."""
    bounds = [bound(candidate) for candidate in candidates]
    best: tuple[P, int] | None = None
    for at in sorted(range(len(candidates)), key=bounds.__getitem__):
        if best is not None and bounds[at] > best[0]:
            break
        if (priced := price(candidates[at])) is not None and (best is None or (priced, at) < best):
            best = priced, at
    return candidates[0 if best is None else best[1]]


def _fact(fact: Callable, *question) -> tuple[str, Hashable]:
    """A declared fact's read of `question`, as a recording holds it (`dew._facts.traced_fact`)."""
    return f"{fact.__module__}.{fact.__qualname__}", _facts.stated((question, {}))


def _derivation_key(derive: Callable, op, ba: tokamax.BoundArguments, inputs: tuple, contexts: tuple
                    ) -> str | None:
    """What decides `derive`'s config for a stored derivation (`report.stored_key`): what its in-process
    holding keys on (`_derived_once`: the launch's identity, the whole target, the configs its compiles
    refused, deterministic ops and its contexts, `derivation_contexts`) beside the template's
    code and its hooks' (`op_provenance`) and the installation's seal. None where one of them has no JSON
    form (`tuning.encoded`) or the installation no seal."""
    identity, target, refusals, deterministic = inputs
    try:
        fields = (f"{derive.__module__}.{derive.__qualname__}", identity, tuning.encoded(target),
                  tuning.encoded(refusals), deterministic, *(tuning.encoded(context) for context in contexts))
    except TypeError as unencoded:
        _log.debug("%s's derivation is kept by no start: %s", type(op).__name__, unencoded)
        return None
    return report.stored_key(_code.op_provenance(op, ba.arguments), *fields)


class Template[Config: Hashable](tuning.KernelOp):
    """A template's launch, its configs all of one `Config` type. It derives its one config (`derived`,
    docs/design/kernel-templates.md §0) from the device's and its family's facts and the call's extents (a
    vendored kernel's: the one its build holds). `staged_bytes` and `registers` say whether a config fits a
    block of the device (`legal`, `fitting`), which checks a pin of any legal config. `eligible` says
    when an implementation does not run a call on a target. A hook is a plain JAX callable the kernel's body
    traces (`templates.hooks.Hook`), and the ops beside the launch fuse into it through
    `jax.experimental.pallas.fuser`: neither is the base's."""

    name: ClassVar[str] = "template"
    """The implementation's name, as a route reports it and `generation.chosen` may name it."""

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        # Each launch's own derivation runs once for what it reads (`_derived_once`).
        if "derived" in vars(cls):
            cls.derived = _derived_once(vars(cls)["derived"])

    def derived(self, ba: tokamax.BoundArguments, target: targets.GpuTarget) -> Config | None:
        """The one config the launch generates for `ba` on `target`, from the device's and its family's
        facts and the call's extents (docs/design/kernel-templates.md §7), None where it generates none
        for the call."""
        raise NotImplementedError(f"{type(self).__name__} generates no config")

    def staged_bytes(self, ba: tokamax.BoundArguments, config: Config, target: targets.GpuTarget) -> int:
        """The shared memory, in bytes, a program of the launch of `ba` stages at `config` on `target`, whose
        family sets how a compiler lays it out (a warpgroup MMA's operands, a pipeline's stages)."""
        raise NotImplementedError(f"{type(self).__name__} declares no staged bytes")

    def registers(self, ba: tokamax.BoundArguments, config: Config) -> int | None:
        """The 32-bit registers a thread of the launch's program holds live at `config`, from its tiles'
        sizes; None where the launch states none. Past `register_budget` the program spills."""
        return None

    def register_budget(self, config: Config) -> int:
        """The registers a thread of the launch's program may hold at `config`: a thread's own
        (`Multiprocessor.thread_registers`) unless the launch's roles share the file otherwise (a
        warp-specialized program's consumers, `resources.raised_registers`)."""
        del config
        return resources.facts().thread_registers


    def eligible(self, ba: tokamax.BoundArguments, target: targets.GpuTarget) -> bool:
        """Whether the implementation runs the call `ba` on `target` (its dtypes, its widths, the
        target's facts): every one does unless it says otherwise."""
        return True

    def legal(self, ba: tokamax.BoundArguments, config: Config, target: targets.GpuTarget) -> bool:
        """Whether a program of the launch of `ba` at `config` fits a block of `target`
        (`targets.shared_budget`), a compile of this process having found it spill nothing and its
        warpgroup MMAs unserialized (`report.refused`): its registers and its products' issue are the
        assembler's verdict (`tuning`'s certification, a program's compile, `report.settled`), not a
        model's, and a generated kernel spills nothing."""
        return (self.staged_bytes(ba, config, target) <= self.program_shared(config, target)
                and not report.refused(self, ba, config, target))

    def ranks_alone(self, ba: tokamax.BoundArguments, target: targets.GpuTarget) -> bool:
        """Whether the launch's derivation takes its ranking's first legal config for `ba` on `target`
        (`takes`), else the config its register model proposes (`held`); a launch says where it moves."""
        del ba, target
        return False

    def takes(self, ba: tokamax.BoundArguments, config: Config, target: targets.GpuTarget) -> bool:
        """Whether the launch's derivation takes `config` for `ba` on `target`: a legal config (`legal`) it
        proposes (`proposes`). The model proposes, the assembler decides: a proposed config that spills
        or whose warpgroup MMAs ptxas serializes is refused by the compile that finds it, and the derivation
        steps past it (`report.refused`)."""
        return self.legal(ba, config, target) and self.proposes(ba, config, target)

    def proposes(self, ba: tokamax.BoundArguments, config: Config, target: targets.GpuTarget, *,
                 held: Callable[[], bool] | None = None) -> bool:
        """Whether the derivation offers `config` for `ba` on `target` to its legality: any config where the
        call ranks alone (`ranks_alone`), else one its register model holds on `target` (`held`, or the
        launch's own proposal), evaluated lazily so a rank-only launch computes no register estimate;
        `target` is whatever GPU is in effect."""
        if self.ranks_alone(ba, target):
            return True
        with generation.as_target(target):
            return self.held(ba, config) if held is None else held()

    def program_shared(self, config: Config, target: targets.GpuTarget) -> int:
        """The shared memory a program of the launch at `config` may stage on `target`: a block's
        (`targets.shared_budget`), where one program runs on a multiprocessor at a time."""
        del config
        return targets.shared_budget(target)

    def fits(self, ba: tokamax.BoundArguments, target: targets.GpuTarget) -> tuple[Config, ...]:
        """The config the launch takes on `target` where it is legal there (`legal`): its generated one
        (`derived`), past each its certification already refused, here or as the store holds it
        (`report.refused_before`), its derivation reading them refused (`report.read_past`); none where it
        is not, which an implementation's eligibility reads. Where the derivation steps past them, each is
        refused here and a miss (`report.refuse_launch`, `report.missed`), the last stepped down only where
        another config is taken past it; one it offers again is left to its taking, which keeps or names
        it."""
        config, passed = self.derived(ba, target), {}
        while (config is not None and config not in passed
               and (refused := report.refused_before(self, ba, config))):
            passed[config] = refused
            with report.read_past(self, ba, list(passed.items())):
                config = self.derived(ba, target)
        if stepped := config not in passed:
            # Refused before the config it steps to is judged legal, which reads them as its derivation did.
            for each, refused in passed.items():
                report.refuse_launch(self, ba, each, report.spilled(refused))
        legal = config is not None and self.legal(ba, config, target)
        for index, (each, refused) in enumerate(passed.items() if stepped else ()):
            report.missed(self, ba, each, refused, stepped=index + 1 < len(passed) or legal)
        return (config,) if config is not None and legal else ()

    def pinnable(self, ba: tokamax.BoundArguments, config: Hashable) -> bool:
        # A pin may name any legal config of the launch's type.
        return self._typed(config) and self.legal(ba, config, self.launch_target())

    def _typed(self, config: Hashable) -> TypeGuard[Config]:
        """Whether `config` is of the launch's config type (`config_cls`)."""
        return isinstance(config, self.config_cls)

    def held(self, ba: tokamax.BoundArguments, config: Config) -> bool:
        """Whether the launch's register model proposes `config` (`takes`): its threads' modeled registers
        (`registers`) within `register_budget`; a launch stating none proposes any. A proposal, not
        legality: the assembler's compile decides (`legal`)."""
        return self.within(self.registers(ba, config), config)

    def within(self, registers: int | None, config: Config) -> bool:
        """Whether register estimate `registers` fits `config`'s `register_budget` (None fits any)."""
        return registers is None or registers <= self.register_budget(config)

    def offering(self, ba: tokamax.BoundArguments, target: targets.GpuTarget) -> tuple[Config, ...]:
        """The configs the launch offers the call `ba` on `target`, in its order, its refusals read: those
        that fit (`fits`), unless the launch states its own."""
        return self.fits(ba, target)

    def fitting(self, ba: tokamax.BoundArguments, target: targets.GpuTarget) -> tuple[Config, ...]:
        """The configs the launch offers (`offering`). A call it offers none raises (`unfitted`): the
        template's own requirements refuse the call before it reaches a launch."""
        fits = self.offering(ba, target)
        if not fits:
            raise self.unfitted(ba, target)
        return fits

    def unfitted(self, ba: tokamax.BoundArguments, target: targets.GpuTarget) -> "Unfitted":
        """Why the launch offers the call `ba` no config on `target`: what its derived config stages where its
        threads hold their registers, against the budget; None where it derives none or they do not."""
        derived = self.derived(ba, target)
        with generation.as_target(target):
            staged = (None if derived is None or not self.held(ba, derived)
                      else self.staged_bytes(ba, derived, target))
        return Unfitted(type(self).__name__, staged, targets.shared_budget(target), target.generation)

    def launch_target(self) -> targets.GpuTarget:
        """The target the launch derives its configs for: the GPU in effect, unless the launch states its
        own."""
        return generation.gpu_target()

    def unpinnable(self, ba: tokamax.BoundArguments, config: Hashable) -> str:
        """Why `config` is no pin for `ba` (`pinnable`): no config of the launch's type, staging more shared
        memory than a GPU block holds, refused by a compile of this process that assembled it
        (`report.refused`: spilling, or its warpgroup MMAs serialized), or outside what the launch's kernel
        takes (its legality's other rules)."""
        if not self._typed(config):
            return f"it is no {self.config_cls.__name__}"
        target = self.launch_target()
        if report.refused(self, ba, config, target):
            return ("its kernel spilled or serialized its warpgroup MMAs where a compile of this process "
                    "assembled it")
        staged, shared = self.staged_bytes(ba, config, target), self.program_shared(config, target)
        if staged > shared:
            return (f"its programs stage {staged} bytes of shared memory, past the {shared} a program of it "
                    f"on {target.generation} holds")
        return "its blocks, ring or schedule are not ones the launch's kernel takes for this call"


    def _get_heuristics_config(self, ba: tokamax.BoundArguments) -> Config:
        # The config the launch offers now, the one entry its derivation has; a call it offers none
        # raises `unfitted`'s refusal.
        config = self.remaining(ba)
        if config is None:
            raise self.unfitted(ba, self.launch_target())
        return config

    def remaining(self, ba: tokamax.BoundArguments) -> Config | None:
        # The derived config: nothing ranks configs (kernel-templates.md §7). The first config the launch
        # offers (`offering`, its refusals read), none where it offers none.
        offered = self.offering(ba, self.launch_target())
        return offered[0] if offered else None

    def exhausted(self, ba: tokamax.BoundArguments) -> report.Exhausted:
        # A call no config fits refuses as fitting does (`unfitted`), naming what it stages; one
        # certification refused every config of refuses as any launch's does.
        if report.refusals_at(self, ba, self.launch_target()):
            return super().exhausted(ba)
        return self.unfitted(ba, self.launch_target())

    def holds(self, ba: tokamax.BoundArguments) -> bool:
        """Whether a config of the launch holds the call `ba`, read by its implementation's eligibility: the
        call's own taking (`taken`) finds one, a pin, a tuned pick or the derived config certification holds
        where a device certifies launches (`report.certified`), so a call certification refuses every config
        of takes another route before its call, its misses in the report."""
        return self.taken(ba) is not None

    def neighbours(self, ba: tokamax.BoundArguments, config: Config) -> Sequence[Config]:
        """The configs next to a generating launch's derived `config` an opt-in tuning run may time beside
        it (`variants`): none unless the launch states them; the legal ones are kept."""
        del ba, config
        return ()

    def variants(self, ba: tokamax.BoundArguments) -> tuple[Config, ...]:
        # The launch's derived config, then its legal neighbours.
        first = ba.heuristics_config
        target = self.launch_target()
        return tuple(dict.fromkeys((first, *(config for config in self.neighbours(ba, first)
                                             if self.takes(ba, config, target)))))


class Unfitted(report.Exhausted):
    """A call no config of a launch holds: its programs stage at least `least` bytes of shared memory,
    past the `budget` a block of `generation` holds, or (`least` None) no config's threads hold their
    registers (`Template.register_budget`), or the launch declares none."""

    def __init__(self, launch: str, least: int | None, budget: int, generation: str):
        super().__init__(f"{launch}'s programs stage at least {least} bytes of shared memory for this call, "
                         f"past the {budget} a block of {generation} holds" if least is not None else
                         f"no config of {launch} holds this call within a thread's registers or a block of "
                         f"{generation}")
        self.launch, self.least, self.budget, self.generation = launch, least, budget, generation

    def __reduce__(self):
        # Rebuilt from its own fields, as a pickle or a process boundary carries it.
        return type(self), (self.launch, self.least, self.budget, self.generation)


@dataclasses.dataclass(frozen=True)
class Call:
    """One call of a template's implementations on `target`, each bound to the call's own arguments by
    its `name` (every implementation shares the template's signature): what a selector over them reads,
    whether each runs the call (`Template.eligible`), asked once."""

    bound: Mapping[str, tuple[Template, tokamax.BoundArguments]]
    target: targets.GpuTarget
    _eligible: dict[str, bool] = dataclasses.field(default_factory=dict, compare=False, repr=False)

    def implementation(self, name: str) -> Template:
        return self.bound[name][0]

    def eligible(self, name: str) -> bool:
        if name not in self._eligible:
            implementation, ba = self.bound[name]
            self._eligible[name] = implementation.eligible(ba, self.target)
        return self._eligible[name]


def call(implementations: Sequence[Template], *args, **kwargs) -> Call:
    """The call of `implementations` with `args` and `kwargs` on this device's target."""
    return Call({implementation.name: (implementation, implementation.bind(*args, **kwargs))
                 for implementation in implementations}, generation.gpu_target())
