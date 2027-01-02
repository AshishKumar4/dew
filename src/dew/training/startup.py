"""Prepare the data, measure startup through the first result and report later warming separately."""

import contextlib
import contextvars
import dataclasses
import datetime
import functools
import logging
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Protocol

import jax
import jax.numpy as jnp

from dew._cache import carried
from dew._coordination import Produced, agreed_same, produced
from dew._records import JSON, json_value
from dew.checkpoints._room import preflight
from dew.data.compile import fitted
from dew.data.dataset import Loader
from dew.data.handed import Handed
from dew.data.pipeline import Dataset, ObjectiveData
from dew.data.plan import DataResume
from dew.mesh import bound_rules
from dew.telemetry.compiles import Costs, owning
from dew.telemetry.instrumentation import count_compilation_cache
from dew.training._fit import Resumed, admitted, opened_at
from dew.training.budget import Horizon, reads_passes, run_steps, run_tokens
from dew.training.cadence import Cadence
from dew.training.evaluation import EvalSuite, Split
from dew.training.policy import UpdateBatch

if TYPE_CHECKING:
    from dew.checkpoints import Checkpoints, Resume
    from dew.training.trainer import Trainer

_log = logging.getLogger(__name__)


def submit[T](pool: ThreadPoolExecutor, work: Callable[[], T]) -> Produced[T]:
    """Run a fit worker in the caller's trace context. JAX keeps its concrete and abstract
    meshes in thread locals apart from the settings `carried` captures. Both contribute
    to a lowering's key, including a state draw already lowered on the caller. Its future
    the main thread reads as an interrupt lands (`dew._coordination.produced`): a restore's,
    a later phase's plan, an evaluation's warmup (row 20854)."""
    concrete, abstract = jax.sharding.get_mesh(), jax.sharding.get_abstract_mesh()
    enter = carried()

    def under() -> T:
        with jax.set_mesh(concrete), jax.sharding.use_abstract_mesh(abstract), enter():
            return work()

    return produced(pool, functools.partial(contextvars.copy_context().run, under))


class _Announced(Costs):
    def heard(self, kind: str, duration_secs: float, metadata: Mapping[str, str | int],
              cache: str | None = None) -> None:
        super().heard(kind, duration_secs, metadata, cache)
        if kind != "compiled":
            return
        name = str(metadata.get("fun_name"))
        kept = duration_secs >= jax.config.jax_persistent_cache_min_compile_time_secs
        if cache == "loaded":
            _log.info("%s loaded from the persistent compilation cache in %.1f s", name, duration_secs)
        else:
            _log.log(logging.INFO if kept else logging.DEBUG, "%s compiled in %.1f s, %s", name,
                     duration_secs, "persistent cache miss" if cache == "missed" else "uncached")


@dataclasses.dataclass
class Startup:
    """First-step phases and their compilation costs. Track concurrent work and subsequent
    evaluation warming separately from the time to first step."""

    seconds: dict[str, float] = dataclasses.field(default_factory=dict)
    overlapped: bool | None = None
    reported: bool = False
    began: float = dataclasses.field(default_factory=time.perf_counter)
    stepped: float | None = None
    reached: dict[str, float] | None = None
    compiles: _Announced = dataclasses.field(default_factory=_Announced)
    warm: "Warmup" = dataclasses.field(default_factory=lambda: Warmup())
    spans: dict[str, tuple[float, float]] = dataclasses.field(default_factory=dict)
    open: list[str] = dataclasses.field(default_factory=list)
    """The phases open now, the outermost first: its work is heard from the outermost's start to its end."""
    apart: set[str] = dataclasses.field(default_factory=set)
    """The phases run beside the others (`beside`), whose seconds no part of the start's own path holds."""

    def _finish(self, name: str, began: float) -> float:
        end = time.perf_counter()
        start = self.spans[name][0] if name in self.spans else began - self.began
        self.spans[name] = start, end - self.began
        self.seconds[name] = self.seconds.get(name, 0.) + (end - began)
        return end - began

    def host_read(self, began: float, ended: float) -> None:
        """The producer's read overlaps other phases. Only the consumer's wait is on the critical path."""
        self.spans["host_read"] = began - self.began, ended - self.began
        self.seconds["host_read"] = ended - began
        self.apart.add("host_read")

    @contextlib.contextmanager
    def phase(self, name: str, doing: str, *, when: bool = True) -> Iterator[None]:
        """Count compiler work once across nested phases and record each phase's elapsed time."""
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
                yield
        finally:
            self.open.pop()
            took = self._finish(name, began)
            _log.info("%s took %.1f s", doing, took)

    @contextlib.contextmanager
    def beside[T](self, name: str, work: Callable[[], T]) -> Iterator[Produced[T]]:
        """Run a startup task in the caller's context, its trace-affecting states and logical axes among it
        (`carried`, as the evaluation warmup runs), and drain it before its resources close: a resume's
        read traces its decode under the states the save that compiled it ahead traced it under (row
        16720: read with no axes and the run's numerics unset, its programs were none of the save's)."""
        def timed() -> T:
            began = time.perf_counter()
            try:
                return work()
            finally:
                self._finish(name, began)

        self.apart.add(name)
        with ThreadPoolExecutor(1, thread_name_prefix=f"dew-{name}") as pool:
            yield submit(pool, timed)

    def first_step(self, started: float) -> float:
        """Freeze the first result before any deferred evaluation work starts."""
        self.stepped = time.perf_counter()
        self.reached = {**self.work(), "result_seconds": self.stepped - self.began}
        _log.info("%s", self.timeline())
        return self.stepped - started

    def work(self) -> dict[str, float]:
        """Compilation work accumulated by the active phases."""
        return dict(self.compiles.totals)

    def timeline(self) -> str:
        """The start in one line, as its first step's result logs it: each phase's seconds and the rest's,
        and its work (`work`), the persistent cache's misses among it."""
        assert self.stepped is not None and self.reached is not None
        work = self.reached
        held = sum(seconds for name, seconds in self.seconds.items() if name not in self.apart)
        phases = ", ".join(f"{name} {seconds:.1f} s" for name, seconds in self.seconds.items())
        missed = work["missed_programs"]
        took = self.stepped - self.began
        return (f"the first step's result came {took:.1f} s into the run's start: {phases}, other "
                f"{took - held:.1f} s; JAX traced for {work['traced_seconds']:.1f} s, lowered for "
                f"{work['lowered_seconds']:.1f} s and compiled {work['compiled_programs']:.0f} programs "
                f"in {work['built_seconds']:.1f} s ({missed:.0f} misses), read {work['loaded_programs']:.0f} "
                f"from cache in {work['loaded_seconds']:.1f} s, verified in {work['verified_seconds']:.1f} s,"
                f" deserialized in {work['deserialized_seconds']:.1f} s")

    def scalars(self) -> dict[str, float]:
        """Report the first beginning and last end of each phase relative to fit. A repeated phase
        counts only time spent in it. Concurrent work and warming are excluded from the remainder."""
        if self.reported:
            return {}
        self.reported = True
        phases = {f"startup/{name}_seconds": seconds for name, seconds in self.seconds.items()}
        for name, (began, ended) in self.spans.items():
            phases[f"startup/{name}_begin_s"] = began
            phases[f"startup/{name}_end_s"] = ended
        phases.update({f"startup/{name}": value for name, value in (self.reached or self.work()).items()})
        if self.stepped is not None:
            phases["startup/other_seconds"] = self.stepped - self.began - sum(
                seconds for name, seconds in self.seconds.items() if name not in self.apart)
        if self.overlapped is None:
            return phases
        return {**phases, "startup/start_overlapped": float(self.overlapped)}


@dataclasses.dataclass
class Warmup:
    """Evaluation compile work after the first result. Only the caller's wait blocks training."""

    seconds: float = 0.
    waiting: float = 0.
    work: dict[str, float] = dataclasses.field(default_factory=dict)
    pending: tuple[ThreadPoolExecutor, Produced[None]] | None = None
    began: float | None = None
    ended: float | None = None

    def start(self, prepare: Callable[[], None]) -> None:
        """`prepare` beside training, on a thread of its own, which `finish` waits for, under this thread's
        trace-affecting states (`carried`)."""
        def measured() -> None:
            began = time.perf_counter()
            if self.began is None:
                self.began = began
            with owning() as owner:
                costs = Costs(owner)
                with costs:
                    prepare()
            self.ended = time.perf_counter()
            self.seconds += self.ended - began
            for key, value in costs.totals.items():
                self.work[key] = self.work.get(key, 0.) + value

        pool = ThreadPoolExecutor(1, thread_name_prefix="dew-evaluation")
        try:
            self.pending = pool, submit(pool, measured)
        finally:
            if self.pending is None:
                pool.shutdown()

    def finish(self) -> None:
        pending, self.pending = self.pending, None
        if pending is not None:
            began = time.perf_counter()
            with pending[0]:
                pending[1].result()
            self.waiting += time.perf_counter() - began

    def scalars(self, origin: float) -> dict[str, float]:
        if self.began is None or self.ended is None:
            return {}
        return {"startup/warm_seconds": self.seconds, "warm/wait_seconds": self.waiting,
                "warm/begin_s": self.began - origin, "warm/end_s": self.ended - origin,
                **{f"warm/{name}": value for name, value in self.work.items()}}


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
             cadences: Sequence[Cadence | str | datetime.timedelta | None] = ()
             ) -> tuple[Loader, Mapping[str, Split | EvalSuite] | None, int | None, int | None, int | None,
                        int]:
    """Prepare the training and validation reads. Resolve the run's bounds and the update window
    using the batch size, token count and epoch length the loader supplies. A run one of whose
    `cadences`, or a validation suite's own, falls at a pass of its data counts them (`reads_passes`)."""
    examples = horizon.examples
    suites = validation.values() if isinstance(validation, Mapping) else ()
    counts = reads_passes((*cadences, *(suite.every for suite in suites if isinstance(suite, EvalSuite))))
    with startup.phase("data", "preparing the data"):
        loader, validation = fitted(dataset, validation, objective=objective.data(), examples=examples,
                                    epochs=horizon.epochs, steps=horizon.steps, tokens=horizon.tokens,
                                    resume=resume, count_passes=counts)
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
                                     resumed: Resumed) -> Resumed:
    """`resumed` admitted on a stream of the run's data (`admitted`) by every process of the pool alike,
    before its record is replaced: the fit's own streams are restored to the position it settles."""
    def admission() -> Resumed:
        share = trainer._stream_partition(loader)
        with bound_rules(trainer.layout.axis_rules), opened_at(loader, share, None) as stream:
            return admitted(stream, resumed)

    return agreed_same("run data", admission, lambda settled: list(settled.differs))


def preflighted[LossT, EffectsT](trainer: "Trainer[LossT, EffectsT]") -> None:
    """The run's checkpoint directory checked as its fit starts, before its first step, whatever it starts
    from, a state handed it or a resume (`dew.checkpoints._room.preflight`): every fault of it said, never the
    run's end (row 21655: an unshared directory was found at the first save, two hours in, and ended the
    run). A fit's alone: a resume's choice of step, which a compile ahead makes too, writes nothing."""
    if trainer.checkpoints is not None:
        preflight(trainer.checkpoints)


def resumed_step[LossT, EffectsT](trainer: "Trainer[LossT, EffectsT]", resume: "Resume") -> int | None:
    """The step `trainer`'s run continues under `resume` (`Checkpoints.resumed`), as every process agrees it,
    or None where it starts afresh: refused, under "auto" too, where its directory holds steps none of which
    resumes and the newest trained another computation (`computation_differs`): another run's model alone,
    beside which a fresh run would write (row 9019). The one check of it, every site's (row 9632)."""
    checkpoints = trainer.checkpoints
    if checkpoints is None:
        if resume == "require":
            raise ValueError("resume='require' continues a run, and this trainer holds no Checkpoints to "
                             "continue one from")
        return None

    def continued() -> int | None:
        step = checkpoints.resumed(resume)
        # The steps held listed only where an "auto" run starts afresh beside them.
        held = max(checkpoints.committed(), default=None) if step is None and resume == "auto" else None
        if held is not None and computation_differs(trainer, checkpoints, held, checkpoints.training(held)):
            raise ValueError(f"resume='auto' starts a run afresh here, and {checkpoints.directory} holds "
                             f"another run's model at step {held}, which no run resumes; give the new run a "
                             "directory of its own")
        return step

    return agreed_same("newest checkpoint", continued)


def computation_differs[LossT, EffectsT](trainer: "Trainer[LossT, EffectsT]", checkpoints: "Checkpoints",
                                        step: int, training: JSON) -> list[str]:
    """Compare the admitted record with the objective at the restored rung, as a fit continuing the step runs
    it (`Objective.resumed`)."""
    resumed = trainer._stated_objective.resumed(training)
    return (differing_records(checkpoints.artifact(step), trainer._artifact(), None, None)
            + training_differs(training, trainer.phase_passes.training_record(resumed)))


def _missing_adaptation_weighted(saved: JSON, now: JSON, path: str) -> list[str]:
    """What a record of a level adapting under `token_weights` (`ChunkAdaptation`) leaves unsaid of a run that
    does: whether its inner steps weighed their targets, saved before records stated it. Refused, never
    guessed: the two train other weights."""
    from dew.objectives.lm.objective import ADAPTATION_WEIGHTED

    if not (isinstance(saved, dict) and isinstance(now, dict)):
        return []
    missing = [f"{path}.{ADAPTATION_WEIGHTED}"] if (
        ADAPTATION_WEIGHTED in now and ADAPTATION_WEIGHTED not in saved) else []
    if "student" in saved and "student" in now:
        missing.extend(_missing_adaptation_weighted(saved["student"], now["student"], f"{path}.student"))
    return missing


def training_differs(training: JSON, now: dict[str, JSON]) -> list[str]:
    """Changes to the computation, including passes of trained phases and effective numerics."""
    from dew.training.phase_passes import trained_counts

    match training:
        case dict():
            dropped = [f"training.{field}" for field in ("sampled_passes", "phase_passes")
                       if training.get(field) and field not in now]
            # A pass count drawn per microbatch on one side alone, either way (row 17412: a fixed loop's
            # checkpoint resumed drawing, its record naming no law, differed on no key both held).
            if now.get("sampled_passes") and "sampled_passes" not in training:
                dropped.append("training.sampled_passes")
            match training.get("sampled_passes"), now.get("sampled_passes"):
                # A law records its hold past one position alone (`SampledPasses.record`): stated on one side,
                # it is another schedule of counts.
                case dict() as was, dict() as law if ("hold" in was) != ("hold" in law):
                    dropped.append("training.sampled_passes.hold")
            dropped.extend(_missing_adaptation_weighted(training, now, "training"))
            match training.get("phase_passes"), now.get("phase_passes"):
                case list() as saved_counts, list() as counts:
                    now = {**now, "phase_passes": trained_counts(saved_counts, counts)}
            # Its numerics compared as they computed (`numerics_differs`, where they are), the rest of its
            # record as it reads.
            saved: JSON = {name: value for name, value in training.items()
                           if name not in ("numerics", "products")}
            # A distillation's frozen teacher computed in the run's recipe before its record named the
            # recipe it computes in (row 17561): a record naming none read as the recipe its numerics state.
            from dew.objectives.distillation import TEACHER_RECIPE, saved_teacher_recipe

            if TEACHER_RECIPE in now and TEACHER_RECIPE not in training:
                saved = {**saved, TEACHER_RECIPE: saved_teacher_recipe(training)}
            saved = predated(saved, now)
        case None:
            # A step saved before Dew recorded its training states none of it, each setting read as such a
            # run's (`predated`): only those whose value then is known compare.
            dropped, saved = [], predated({}, now)
        case _:
            dropped, saved = [], training
    return (differing_records(None, None, saved, now) + dropped
            + numerics_differs(training))


def predated(saved: JSON, now: JSON) -> JSON:
    """`saved`, an objective's training record, with each setting a record written before it states none of
    read as the value such a run had (`dew.objectives.lm.objective.RECORDED_SINCE`), where this run's record
    states it, at every depth of it (a distillation's student's, one the record predates whole alike), so a
    resume setting it otherwise is another computation and one leaving it as it was resumes."""
    from dew.objectives.lm.objective import RECORDED_SINCE

    if not (isinstance(saved, dict) and isinstance(now, dict)):
        return saved
    held = {name: predated(value, now[name]) if name in now else value for name, value in saved.items()}
    # A record holding none of an objective this run's holds predates its settings as a whole.
    nested = {name: predated({}, value) for name, value in now.items()
              if isinstance(value, dict) and name not in held and name not in RECORDED_SINCE}
    return {**{name: RECORDED_SINCE[name] for name in now.keys() & RECORDED_SINCE.keys() - held.keys()},
            **{name: value for name, value in nested.items() if value}, **held}


def refuse_other_computation[LossT, EffectsT](trainer: "Trainer[LossT, EffectsT]",
                                               checkpoints: "Checkpoints", step: int, training: JSON) -> None:
    """Check identity before any data or run metadata is changed, with the live precision settings."""
    from dew.training.distributed import trainer_scope

    with trainer_scope(trainer):
        differs = computation_differs(trainer, checkpoints, step, training)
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
    found = _differing(_dtypes_named(_saved_numerics(numerics)), _dtypes_named(now["numerics"]),
                       "training.numerics")
    if "products" in saved:
        return found + _differing(saved["products"], now["products"], "training.products")
    declared = generation.numerics().matmul
    if "matmul" in numerics and _declared(numerics["matmul"]) != _declared(declared):
        found.append("training.numerics.matmul")
    return found


def _saved_numerics(numerics: dict) -> JSON:
    """A checkpoint's numerics as this Dew writes those it computes under (`numerics_record`'s): read as a
    saved record is (`_records.reading_saved`: a low-precision recipe's tensor scaling apart as its one
    value since, `_records.RESHAPED`) and written again, its declared precision (`matmul`) left out, which
    `numerics_differs` compares apart."""
    from dew import _records
    from dew.nn.numerics import Numerics
    from dew.registry import from_record, to_record

    with _records.reading_saved():
        read = from_record(Numerics, numerics)
    written = to_record(read, Numerics)
    if isinstance(written, dict):
        written.pop("matmul", None)
    return written


def _dtypes_named(numerics: JSON) -> JSON:
    """`numerics`, a training record's, its dtypes each named as JAX names it (`'f4'` and `'float32'` one
    dtype, row 21688): a record holds a dtype as its run spelled it."""
    if not isinstance(numerics, dict) or not isinstance(dtypes := numerics.get("dtypes"), dict):
        return numerics
    return {**numerics, "dtypes": {name: jnp.dtype(str(dtype)).name for name, dtype in dtypes.items()}}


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
    (`after`) state it, two records of one model class each without the fields that class, or that of a part
    both hold, marks as how it runs (its recompute, dropout, kernels: `dew._records.RUNS`), the numbers it
    trains in kept, as a resume's check reads them (`_computing.computing_parts`, `RunConfig.check_resume`).
    Another class's field of one name, which may say what it computes, is compared."""
    from dew._computing import computing_parts
    from dew._records import NUMBERS, ROUNDS, TRAINS
    from dew.registry import models

    match [before, after]:
        case [dict() as was, dict() as now] if name == "model" and was.get("name") == now.get("name"):
            member = models[str(now["name"])]
            was = _wrappers_written(was)
            for part in ("fields", "defaults"):
                match was.get(part), now.get(part):
                    case dict() as held, dict() as holds:
                        # The checkpoint's read as a saved record is (`computing_parts`' `saved`).
                        parts = computing_parts(member, held, holds, kept=(NUMBERS, ROUNDS, TRAINS),
                                                saved=(True, False))
                        was, now = ({**record, part: json_value(kept, f"model {part}")}
                                    for record, kept in zip((was, now), parts, strict=True))
            return was, now
    return before, after


def _wrappers_written(model: dict) -> dict:
    """A checkpoint's model record (`ModelConfig.record`'s) with its wrappers as this Dew writes them: read as
    a saved record is (`_records.reading_saved`: an adapter's whole-trained tensors each its layout,
    `_records.RESHAPED`) and written again, as the resume's own record states them."""
    from dew import _records
    from dew.registry import ModelConfig

    if "wrappers" not in model:
        return model
    with _records.reading_saved():
        read = ModelConfig.from_dict(model)
    return {**model, "wrappers": read.record()["wrappers"]}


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
