"""A run's start, before its first step: its data prepared and its length counted (`run_data`), and each
phase of it reported (`Startup`) as it starts and when it ends with what it took, its seconds reported
once beside the first step's scalars, so a start that takes minutes says what it does and how long each
part took: the data's preparation, the count of an examples-bounded run's steps, the step's compile and
the evaluations' warming. Each program its phases compile is logged as it comes, read from the persistent
compilation cache or compiled (`announce`), and the first step's result logs the whole start in one line
(`Startup.timeline`): its traces, lowerings, XLA compiles and algebra passes beside its phases."""

import contextlib
import dataclasses
import logging
import time
from collections.abc import Iterator, Mapping
from typing import TYPE_CHECKING, Protocol

import jax

from dew._records import JSON
from dew.algebra.records import Recorded, recording
from dew.data.compile import fitted
from dew.data.dataset import DataPartition, Loader
from dew.data.handed import Handed
from dew.data.pipeline import Dataset, ObjectiveData
from dew.data.plan import DataResume, PlanChanged
from dew.mesh import bound_rules
from dew.telemetry.compiles import Ledger, Program
from dew.telemetry.instrumentation import count_compilation_cache
from dew.training._fit import data_resumed
from dew.training.budget import Horizon, run_steps, run_tokens
from dew.training.evaluation import EvalSuite, Split
from dew.training.policy import UpdateBatch
from dew.training.runtime import ready_process

if TYPE_CHECKING:
    from dew.checkpoints import Checkpoints, Resume
    from dew.training.trainer import Trainer

_log = logging.getLogger(__name__)


class _Announced(Ledger):
    """A start's ledger (`Startup.compiles`): every program its phases trace, lower and compile, each
    compiled one logged as it comes (`announce`)."""

    def heard(self, kind: str, duration_secs: float, metadata: Mapping[str, str | int],
              cache: str | None = None) -> None:
        super().heard(kind, duration_secs, metadata, cache)
        if kind == "compiled":
            announce(self.programs[-1])


def announce(program: Program) -> None:
    """Log a program compiled or read from the persistent compilation cache (`Program.cache`): at INFO
    where it was read, or compiled for as long as the cache keeps a program
    (`jax_persistent_cache_min_compile_time_secs`); at DEBUG a shorter compile, which no start's cache
    holds."""
    if program.cache == "loaded":
        _log.info("%s loaded from the persistent compilation cache in %.1f s", program.called,
                  program.seconds)
        return
    kept = program.seconds >= jax.config.jax_persistent_cache_min_compile_time_secs
    _log.log(logging.INFO if kept else logging.DEBUG, "%s compiled in %.1f s, %s", program.called,
             program.seconds, "the persistent compilation cache missing it" if program.cache == "missed"
             else "no persistent compilation cache read")


@dataclasses.dataclass
class Startup:
    """The seconds each phase of a run's start took, by its name, and whether its start took the lowering
    begun beside its step's compile (`options.Compiling.taken`; None where none was begun), reported once
    (`scalars`) with the seconds to its first step's result no phase holds: every second of a start is
    named, a phase's or that remainder's. Beside them, the work its phases did (`work`): the programs JAX
    traced, lowered and compiled (`compiles`) and the algebra's passes and stored derivations
    (`algebra`)."""

    seconds: dict[str, float] = dataclasses.field(default_factory=dict)
    overlapped: bool | None = None
    reported: bool = False
    began: float = dataclasses.field(default_factory=time.perf_counter)
    """When the fit's start began, its plan's first phase (`dew.training.trainer.Trainer._fit_plan`)."""
    stepped: float | None = None
    """When its first step's result came (`perf_counter`), None before: with `began`, the one window every
    phase lies in."""
    later: set[str] = dataclasses.field(default_factory=set)
    """The phases timed past its first step's result (the evaluations' warming), whose seconds and work no
    part of the start holds."""
    reached: dict[str, float] | None = None
    """Its work (`work`) as its first step's result found it, None before."""
    compiles: Ledger = dataclasses.field(default_factory=lambda: _Announced(None))
    algebra: Recorded = dataclasses.field(default_factory=Recorded)
    open: list[str] = dataclasses.field(default_factory=list)
    """The phases open now, the outermost first: its work is heard from the outermost's start to its end."""

    @contextlib.contextmanager
    def phase(self, name: str, doing: str, *, when: bool = True) -> Iterator[None]:
        """The phase `name` of the run's start, `doing` it, `when` the run is in it (a step's first
        compile, not a later shape's): logged as it starts and when it ends with what it took, its
        seconds added to `name`'s, and its work heard (`compiles`, `algebra`)."""
        if not when:
            yield
            return
        _log.info("%s", doing)
        began = time.perf_counter()
        self.open.append(name)
        try:
            with contextlib.ExitStack() as heard:
                if len(self.open) == 1:
                    heard.enter_context(self.compiles)
                    heard.enter_context(recording(self.algebra))
                yield
        finally:
            self.open.pop()
            took = time.perf_counter() - began
            self.seconds[name] = self.seconds.get(name, 0.0) + took
            if self.stepped is not None:
                self.later.add(name)
            _log.info("%s took %.1f s", doing, took)

    def first_step(self, started: float) -> float:
        """Mark the first step's result as come now (`stepped`), log the start that reached it
        (`timeline`), and give its seconds since `started`."""
        self.stepped = time.perf_counter()
        self.reached = self.work()
        _log.info("%s", self.timeline())
        return self.stepped - started

    def work(self) -> dict[str, float]:
        """What its phases did: the seconds JAX traced, lowered and compiled for (`compiles`), a program
        read from the persistent cache counted as compiled; the programs compiled and those read from the
        cache; and the algebra's passes and their seconds (`algebra`)."""
        programs = self.compiles.programs
        compiled = [program for program in programs if program.kind == "compiled"]
        return {**{f"{kind}_seconds": sum(program.seconds for program in programs if program.kind == kind)
                   for kind in ("traced", "lowered", "compiled")},
                "compiled_programs": sum(program.cache != "loaded" for program in compiled),
                "loaded_programs": sum(program.cache == "loaded" for program in compiled),
                "algebra_passes": len(self.algebra.passes), "algebra_seconds": sum(self.algebra.passes)}

    def timeline(self) -> str:
        """The start in one line, as its first step's result logs it: each phase's seconds and the rest's,
        and its work (`work`), the persistent cache's misses and its stored derivations' lookups among it."""
        assert self.stepped is not None and self.reached is not None
        work = self.reached
        held = sum(seconds for name, seconds in self.seconds.items() if name not in self.later)
        phases = ", ".join(f"{name} {seconds:.1f} s" for name, seconds in self.seconds.items())
        missed = sum(program.cache == "missed" for program in self.compiles.programs)
        stored = {str(outcome): count for outcome, count in self.algebra.stored.items()}
        took = self.stepped - self.began
        return (f"the first step's result came {took:.1f} s into the run's start: {phases}, other "
                f"{took - held:.1f} s; JAX traced for {work['traced_seconds']:.1f} s, lowered for "
                f"{work['lowered_seconds']:.1f} s and compiled {work['compiled_programs']:.0f} programs "
                f"({missed} of them missed by the persistent cache) and read {work['loaded_programs']:.0f} "
                f"from it in {work['compiled_seconds']:.1f} s; the algebra passed "
                f"{work['algebra_passes']:.0f} programs in {work['algebra_seconds']:.1f} s, its stored "
                f"derivations {stored or 'unread'}")

    def scalars(self) -> dict[str, float]:
        """Each phase's seconds as `startup/<name>_seconds`, the seconds from the start's beginning to its
        first step's result (`began`, `stepped`) no phase before it holds as `startup/other_seconds`, its
        work as `startup/<work>` (`work`), and `startup/start_overlapped` 1 where the start took the lowering
        begun beside its step's compile (its algebra passed once) and 0 where it lowered again, the first
        time they are asked for; none after."""
        if self.reported:
            return {}
        self.reported = True
        phases = {f"startup/{name}_seconds": seconds for name, seconds in self.seconds.items()}
        phases.update({f"startup/{name}": value for name, value in (self.reached or self.work()).items()})
        if self.stepped is not None:
            phases["startup/other_seconds"] = self.stepped - self.began - sum(
                seconds for name, seconds in self.seconds.items() if name not in self.later)
        if self.overlapped is None:
            return phases
        return {**phases, "startup/start_overlapped": float(self.overlapped)}


class DataObjective(Protocol):
    """What a fit's data reads of its objective: its steps over the data (`Objective.data`) and whether
    it counts real tokens (`Objective.counts_tokens`), and what it hands it: the widths its data bound
    (`Objective.bind_widths`)."""

    @property
    def counts_tokens(self) -> bool: ...

    def data(self) -> ObjectiveData: ...

    def bind_widths(self, widths: Mapping[str, object]) -> None: ...


def run_data(objective: DataObjective, dataset: Dataset | Loader | Handed,
             validation: Dataset | Mapping[str, Dataset | Split | EvalSuite] | None, *,
             horizon: Horizon, update: UpdateBatch, startup: Startup, resume: DataResume = "relaxed",
             ) -> tuple[Loader, Mapping[str, Split | EvalSuite] | None, int | None, int | None, int | None,
                        int]:
    """A fit's data and its length (`horizon`, named once): the process readied, the data and
    its validation compiled with the objective's steps for a resume of `resume` (`fitted`), its token budget,
    its microsteps and its bound in examples, `epochs` of a read with no record count read as passes over its
    source examples among them (`Loader.pass_examples`) (`run_tokens`, `run_steps`), each long phase reported
    (`Startup`); and the steps an update pools, `update`'s batches or its tokens' over the data's token
    batches (`UpdateBatch.of_tokens`)."""
    ready_process()
    examples = horizon.examples
    with startup.phase("data", "preparing the data"):
        loader, validation = fitted(dataset, validation, objective=objective.data(), examples=examples,
                                    epochs=horizon.epochs, steps=horizon.steps, tokens=horizon.tokens,
                                    resume=resume)
    # The widths the data bound: what a saved run of the objective records.
    objective.bind_widths(loader.widths)
    # A schedule whose last stage ends its data bounds the run as tokens= does (`run_tokens`).
    tokens = run_tokens(loader, horizon.token_cap, counts_tokens=objective.counts_tokens)
    accumulation = update.of_tokens(loader.each_token_batch)
    with startup.phase("count", "counting the steps the run's examples take", when=examples is not None):
        steps = run_steps(loader, horizon, accumulation, tokens)
    count_compilation_cache()
    return loader, validation, tokens, steps, loader.examples, accumulation


def resume_admitted[LossT, EffectsT](trainer: "Trainer[LossT, EffectsT]", loader: Loader,
                                     step: int | None) -> tuple[bytes | None, tuple[str, ...]]:
    """Refuse a resume of `step` (`resumed_step`'s) whose saved data position `loader` would not read on
    from, as `trainer.fit` refuses it where it opens its data, before a run writes anything over what it
    resumes (`RunConfig.train`): the data fit reads, compiled once as the run reads it
    (`RunConfig.readied`), the position of this process's share at the step it continues
    (`Checkpoints.position`), and the stream of that share fit opens (`Trainer._stream_partition`), under
    the layout's rules, restored and closed (`_fit.data_resumed`). Nothing where it continues no step or
    saved no position; a relaxed resume (`Trainer.data_resume`) refuses no position whose data can start
    again, the one decision fit makes too (`_fit.data_resumed`). Returns its reading of the saved position
    as fit's start reads it (`Trainer._resumed`): the position the step saved for this process's share, or
    none and what changed where that read finds its plan changed."""
    checkpoints = trainer.checkpoints
    if checkpoints is None or step is None:
        return None, ()
    read: list[tuple[bytes | None, tuple[str, ...]]] = []

    def position() -> bytes | None:
        try:
            saved = checkpoints.position(step, DataPartition.of(trainer.device_mesh))
        except PlanChanged as changed:
            read.append((None, tuple(changed.differs)))
            raise
        read.append((saved, ()))
        return saved

    # The shares fit reads by, its layout placing the rows, the saved one's among them.
    with bound_rules(trainer.layout.axis_rules):
        data_resumed(loader, trainer._stream_partition(loader), position, resume=trainer.data_resume,
                     step=step)
    return read[0]


def resumed_step[LossT, EffectsT](trainer: "Trainer[LossT, EffectsT]", resume: "Resume") -> int | None:
    """The step `trainer`'s run continues under `resume` (`Checkpoints.resumed`), as every process agrees it,
    or None where it starts afresh: refused, under "auto" too, where its directory holds steps none of which
    resumes and the newest trained another computation (`computation_differs`): another run's model alone,
    beside which a fresh run would write (row 9019). The one check of it, every site's (row 9632)."""
    from dew._coordination import agreed_same

    checkpoints = trainer.checkpoints
    if checkpoints is None:
        return None

    def continued() -> int | None:
        step = checkpoints.resumed(resume)
        # The steps held listed only where an "auto" run starts afresh beside them.
        held = max(checkpoints.committed(), default=None) if step is None and resume == "auto" else None
        if held is not None and computation_differs(trainer, checkpoints, held):
            raise ValueError(f"resume='auto' starts a run afresh here, and {checkpoints.directory} holds "
                             f"another run's model at step {held}, which no run resumes; give the new run a "
                             "directory of its own")
        return step

    return agreed_same("newest checkpoint", continued)


def computation_differs[LossT, EffectsT](trainer: "Trainer[LossT, EffectsT]", checkpoints: "Checkpoints",
                                         step: int, *, numerics: bool = True) -> list[str]:
    """Where the computation `checkpoints`' `step` trained and `trainer`'s differ: their inference records
    (`differing_records`) and what their steps compute beside the model (`training_differs` of its
    `PhasePasses.training_record`, a pass count's sampled law among it, row 10783), the numerics its programs
    ran under among it, unless `numerics` is False (its run admitted them already,
    `refuse_other_computation`)."""
    return (differing_records(checkpoints.artifact(step), trainer._artifact(), None, None)
            + training_differs(checkpoints.training(step),
                               trainer.phase_passes.training_record(trainer.objective), numerics=numerics))


def training_differs(training: JSON, now: dict[str, JSON], *, numerics: bool = True) -> list[str]:
    """Where a checkpoint's training record `training` and a run's `now` differ
    (`PhasePasses.training_record`, or its passes alone, `passes_record`, which a run states as it is built,
    before its start is laid out):
    each field both state, the passes over the phases its run trained alone, each law or count it binds that
    `now` drops, and the numerics its programs ran under unless `numerics` is False."""
    from dew.training.phase_passes import trained_counts

    match training:
        case dict():
            # A law or a phase's passes the checkpoint records binds a run that states none: a fixed-pass
            # resume would stop drawing, an unphased or a sampled one run other passes in the phase it lands
            # in (row 14126; a checkpoint that records none, an older one's, or the passes of no phase, one
            # of no step's, any run resumes).
            dropped = [f"training.{field}" for field in ("sampled_passes", "phase_passes")
                       if training.get(field) and field not in now]
            # The passes of the phases its run trained alone, those the checkpoint records
            # (`PhasePasses.trained`): a resume may append phases, or change one its run has not trained, as
            # its data's position allows; one that changes or drops a phase its run trained computes another
            # step.
            match training.get("phase_passes"), now.get("phase_passes"):
                case list() as saved_counts, list() as counts:
                    now = {**now, "phase_passes": trained_counts(saved_counts, counts)}
            # Its numerics compared as they computed (`numerics_differs`, where they are), the rest of its
            # record as it reads.
            saved: JSON = {name: value for name, value in training.items()
                           if name not in ("numerics", "products")}
        case _:
            dropped, saved = [], training
    return (differing_records(None, None, saved, now) + dropped
            + (numerics_differs(training) if numerics else []))


def refuse_other_computation[LossT, EffectsT](trainer: "Trainer[LossT, EffectsT]",
                                               checkpoints: "Checkpoints", step: int, *,
                                               training: JSON | None = None,
                                               numerics_admitted: bool = False) -> None:
    """Refuse `trainer`'s resume of `checkpoints`' `step` where they compute otherwise
    (`computation_differs`), read under the numerics its steps trace under (`under_numerics`): the
    trainer's own admission. A configured run takes the part its step's training record `training` states
    of what a run states as it is built, its numerics and its passes (`training_differs` of its
    `PhasePasses.passes_record`), before it replaces its record (`RunConfig.train`, row 13708), so a
    refused change of a trained phase's passes replaces nothing, the rest once its start is laid
    out as the checkpoint's, its numerics then not compared again (`numerics_admitted`)."""
    from dew.training.distributed import under_numerics

    with under_numerics(trainer.numerics):
        differs = (training_differs(training, trainer.phase_passes.passes_record()) if training is not None
                   else computation_differs(trainer, checkpoints, step, numerics=not numerics_admitted))
    if differs:
        raise ValueError(f"the checkpoint at step {step} in {checkpoints.directory} trained another "
                         f"computation ({', '.join(differs)}); resume it with the objective, its settings "
                         "and model it recorded, or train in another directory")


def numerics_differs(saved: JSON | None) -> list[str]:
    """Where a checkpoint's training record `saved` states numerics other than those its resume computes
    under where it is read (`numerics_record`'s): their forms, recipe and outputs, and the
    precision its products computed at (`products`), whatever precision it declared (row 13708). A record a
    Dew wrote before it stated `products` states none: its declared precision (`matmul`) is held to the
    resume's, JAX's own default named either way ("default", `DotAlgorithmPreset.DEFAULT`) as one."""
    from dew.nn.kernels import generation
    from dew.training.phase_passes import numerics_record

    numerics = saved.get("numerics") if isinstance(saved, dict) else None
    if not isinstance(saved, dict) or not isinstance(numerics, dict):
        return []
    now = numerics_record()
    found = _differing({key: value for key, value in numerics.items() if key != "matmul"}, now["numerics"],
                       "training.numerics")
    if "products" in saved:
        return found + _differing(saved["products"], now["products"], "training.products")
    declared = generation.numerics().matmul
    if "matmul" in numerics and _declared(numerics["matmul"]) != _declared(declared):
        found.append("training.numerics.matmul")
    return found


def _declared(matmul: JSON | str | jax.lax.Precision | jax.lax.DotAlgorithmPreset) -> frozenset[str] | None:
    """A declared product precision's canonical names (`precision_names`), None for JAX's own default."""
    from dew.nn.precision_values import precision_names

    name = matmul.name if isinstance(matmul, jax.lax.DotAlgorithmPreset | jax.lax.Precision) else matmul
    if not isinstance(name, str) or name.lower() == "default":
        return None
    return frozenset(precision_names(jax.lax.DotAlgorithmPreset[name] if name in
                                     jax.lax.DotAlgorithmPreset.__members__ else name))


def differing_records(saved: JSON, now: JSON, trained: JSON, training: JSON) -> list[str]:
    """Where the computation a checkpoint trained and this run's differ: each path of its objective's class
    or its model's record in its inference record (`Objective.inference_record`), the fields that say how
    layers execute aside (a model's own fields its class marks as how it runs, `_computing`: a checkpoint a
    fit's ladder climbed to recompute its layers resumes, row 12135), and each setting of what its
    objective's loss computes (`trained` against `training`, `Objective.training_record`; row 9020: an LM's
    `z_loss` changed and resumed), where both state it and they disagree. A loop's passes (`Loop.PASSED`,
    which a phase sets) and a field one of them predates are no evidence, nor is a record either holds none
    of (an unrecordable model's, a step that predates the record): only positive evidence refuses (row
    5723)."""
    found = []
    match saved, now:
        case dict(), dict() if "unrecorded" not in {*saved, *now}:
            found = [differs for name in ("objective", "model") if name in saved and name in now
                     for differs in _differing(*_computing(saved[name], now[name], name), name)]
    match trained, training:
        case dict(), dict():
            found += _differing(trained, training, "training")
    return found


def _computing(before: JSON, after: JSON, name: str) -> tuple[JSON, JSON]:
    """An inference record's objective or model (`name`), as the checkpoint's (`before`) and this run's
    (`after`) state it, two records of one model class each without the fields that class marks as how it
    runs (its recompute,
    dropout, kernels: `dew._records.RUNS`), the numbers it trains in kept, as a resume's check reads them
    (`registry.computing_fields`, `RunConfig.check_resume`). Another class's field of one name, which may
    say what it computes, is compared."""
    from dew._records import NUMBERS, ROUNDS, TRAINS
    from dew.registry import computing_fields, member_fields, models

    match [before, after]:
        case [dict() as was, dict() as now] if name == "model" and was.get("name") == now.get("name"):
            member = models[str(now["name"])]
            computing = set(computing_fields(member, kept=(NUMBERS, ROUNDS, TRAINS)))
            runs = {field for field, _, _ in member_fields(member)} - computing

            def computed(record: dict[str, JSON]) -> JSON:
                return {key: {field: value for field, value in part.items() if field not in runs}
                        if key in ("fields", "defaults") and isinstance(part, dict) else part
                        for key, part in record.items()}

            return computed(was), computed(now)
    return before, after


def _differing(before: JSON, after: JSON, path: str) -> list[str]:
    """Each path at which `before` and `after` both state a value and disagree (`differing_records`)."""
    from dew._records import RUNS
    from dew.nn.backbones.decoder_stack import Loop

    # A loop's passes are the run's to set, a phase's own (`Loop.PASSED`), and what says how it runs, not what
    # it computes (`RUNS`: the θ a fresh draw starts at, which a checkpoint's replaces), no evidence either.
    passed = ({*Loop.PASSED, *(field.name for field in dataclasses.fields(Loop) if field.metadata.get(RUNS))}
              if path.endswith(".loop") else set())
    match before, after:
        # A field one record holds and the other predates is no evidence: only fields both state compare.
        case dict(), dict():
            return [found for key in sorted((before.keys() & after.keys()) - set(passed))
                    for found in _differing(before[key], after[key], f"{path}.{key}")]
        case _:
            return [] if before == after else [path]
