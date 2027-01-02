"""Host-only run records carried by Tracker.artifact, not training pytrees.

`tracker_json` here runs the opposite direction from `dew._records`: that module
narrows a config field a published file handed over, this one encodes a
finished record on its way out to a tracker.
"""

from __future__ import annotations

import dataclasses
import importlib.metadata
import logging
import math
import platform
import subprocess
import traceback
import typing
from collections.abc import Mapping, Sequence
from typing import Literal

from dew import _checkout
from dew._pool import PREEMPTED_EXIT
from dew._records import JSON, integer, record, text

_log = logging.getLogger(__name__)


_NONFINITE = {'NaN': math.nan, '+Inf': math.inf, '-Inf': -math.inf}
"""The spellings `tracker_json` writes a nonfinite number in, and the number each reads back as: the one
declaration both directions read (A23)."""


def _spelling(value: float) -> str:
    """`_NONFINITE`'s spelling of the nonfinite `value`: NaN's by its category, which no comparison of a
    NaN finds, an infinity's by its sign."""
    return next(spelling for spelling, number in _NONFINITE.items()
                if (math.isnan(number) and math.isnan(value)) or number == value)


def reported_number(value: object, key: str) -> float:
    """A number a report wrote through `tracker_json`: a JSON number, or the spelling of a nonfinite
    one, read back as that float."""
    if isinstance(value, str) and value in _NONFINITE:
        return _NONFINITE[value]
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{key}={value!r}: a report's number is a JSON number or one of "
                         f"{', '.join(_NONFINITE)}")
    return float(value)


def tracker_json(value: object) -> JSON:
    """JSON values, with nonfinite numbers encoded in `_NONFINITE`'s spellings.

    These strings preserve valid infinite metrics (for example perfect PSNR)
    without emitting invalid JSON numbers. No arbitrary objects are stringified.
    """
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else _spelling(value)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {field.name: tracker_json(getattr(value, field.name))
                for field in dataclasses.fields(value)}
    if isinstance(value, Mapping):
        encoded: dict[str, JSON] = {}
        for key, entry in value.items():
            if not isinstance(key, str):
                raise TypeError('report metadata keys must be strings')
            encoded[key] = tracker_json(entry)
        return encoded
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        return [tracker_json(entry) for entry in value]
    raise TypeError(f'{type(value).__name__} is not JSON reporting metadata')


def packages_installed() -> dict[str, str]:
    """The Python, the Dew and the release of each package Dew runs on that trained a run
    (`dew._stated.releases`), its extras' installed ones among them."""
    from dew import _stated

    versions = {'python': platform.python_version()}
    try:
        versions['dewml'] = importlib.metadata.version('dewml')
    except importlib.metadata.PackageNotFoundError:
        # A source tree on the path, no installed package: its revision says which (`checkout_revision`).
        _log.info("Dew is no installed package here, so the run records no release of it")
    return {**versions, **_stated.releases()}


def checkout_revision() -> str | None:
    """The Dew checkout's revision, never the training driver's working directory.

    A wheel is not a checkout and records None. A worktree's .git is a file,
    so both files and directories are accepted. Git unavailable or unable
    to read this checkout leaves the revision unknown and reports why.
    """
    try:
        return _checkout.revision()
    except (OSError, subprocess.CalledProcessError) as error:
        _log.warning("Cannot read Dew's checkout revision: %s", str(error))
        return None


@dataclasses.dataclass(frozen=True)
class RunRecord:
    """The complete run config and the software and hardware that trained it.

    `dew_sha` belongs to the installed Dew source checkout. A driver's own
    revision can be carried separately in W&B's WANDB_TAGS or WANDB_NOTES.
    Hardware fields are filled by the config's training path; a record made
    without a training backend leaves them unknown.
    """
    name: str
    config: JSON
    summary: JSON
    steps: int | None
    packages: Mapping[str, str]
    dew_sha: str | None = dataclasses.field(default_factory=checkout_revision)
    device_kind: str | None = None
    devices: int | None = None
    processes: int | None = None


@dataclasses.dataclass(frozen=True)
class FitStarted:
    start_step: int
    target_steps: int | None
    resumed_from: str | None
    parameters: int
    devices: int
    device_kind: str
    processes: int
    mesh: Mapping[str, int]
    sharded: float
    """The share of the parameters' bytes a parameter axis (fsdp, expert,
    tensor) splits."""
    seed: int | None = None
    """None: no integer seed recorded (a JAX key was supplied, or the record predates the field)."""
    tokens: int | None = None
    examples: int | None = None
    """The source examples a run on the examples clock is bounded to, its length where it counts no
    steps ahead (`target_steps` None); None for a run counted otherwise."""
    cadences: Mapping[str, JSON] = dataclasses.field(default_factory=dict)
    """The run's cadences and schedule warmups as it resolved them, a share of the run among them
    (`dew.training.budget.every_step`, `dew.optim.OptimConfig.warmups`): steps, committed tokens or a
    duration by name."""
    groups: Mapping[str, str] | None = None
    """Where the optimizer's split sent each parameter and why, by its path (`dew.optim.OptimConfig.groups`:
    Muon's matrices beside AdamW's vectors, lookups and filters); None for an optimizer that splits none."""
    compilation_cache: Mapping[str, JSON] | None = None
    """The persistent compilation cache the run's process reads as it starts (`dew._cache.kept_compilations`):
    its directory and whether it holds an executable; None where it reads none. A resume whose cache holds
    none compiles its programs again."""


@dataclasses.dataclass(frozen=True)
class AxisLink:
    """A mesh axis's link as a compiled step used it: the bandwidth its
    all-gather measured (None on a CPU mesh or a device the peak table does
    not name) and whether a projection ran split over the axis
    (`dew.nn.sharding.down_projection`, `split_positions`)."""
    bytes_per_second: float | None
    spread: bool

    @classmethod
    def of(cls, links: Mapping[str, Linked]) -> dict[str, AxisLink]:
        """Each axis's link of a compile's `links` (`dew.nn.sharding.Link`, by axis name) as its record."""
        return {axis: cls(link.bytes_per_second, link.spread) for axis, link in links.items()}


class Linked(typing.Protocol):
    """A mesh axis's link as a compile states it (`dew.nn.sharding.Link`): what its record reads of it."""

    @property
    def bytes_per_second(self) -> float | None: ...

    @property
    def spread(self) -> bool: ...


@dataclasses.dataclass(frozen=True)
class StepCompiled:
    """A training step compiled for a new batch shape, the remat it compiled
    under, which is the model's own or a stronger rung the trainer moved to
    because the step did not fit, the links of the tensor and sequence axes
    the mesh splits, by axis name, the arithmetic of the check that it
    fits this process's devices (`dew.training.memory.memory_record`), and
    its plan: the microbatches it reads each batch in, their rows, every
    compile the search made (`dew.training.memory.Probe`), its kernels' routes and its lowering's candidates
    (`dew.training._lowering.KernelReport.record`, what it launches its `StepLaunched`), and the kernels those
    compiles found spilling and the launch configs they refused
    (`dew.training.planning.FitSearch.kernels`)."""
    seconds: float
    remat: JSON
    links: Mapping[str, AxisLink]
    memory: JSON = None
    plan: JSON = None
    signature: str | None = None
    """The digest of the batch signature it was compiled for (`dew.training._fit.signature_digest`), by
    which a profile window that ran it names it (`ProfileTraced.signature`)."""


@dataclasses.dataclass(frozen=True)
class StepLaunched:
    """The kernels a step a run compiled launches (`dew.training._lowering.KernelReport.record` of its
    executable, `realized`: each launch by what ran it, and the Rime composite it was planned as), read by
    its FLOP count's own read of its module and recorded once the run ends, by the digest of the batch
    signature it was compiled for (`StepCompiled.signature`), each plan a contest ran by a digest of its own
    (`dew.training.contest.Contest.launching`), which a profile window that ran it names."""
    signature: str
    kernels: JSON


@dataclasses.dataclass(frozen=True)
class CheckpointRequested:
    """Async save submitted, NOT proof of a durable checkpoint."""
    directory: str
    local: bool = False


@dataclasses.dataclass(frozen=True)
class CheckpointSkipped:
    """Step `step`'s save, which its directory's storage failed past what its recovery made of it (room, a
    store opened again), skipped mid-run: the run trained on, its last known-good checkpoint as it was
    (`dew.checkpoints.Checkpoints`). `needed` is the bytes the save still had to write when it failed;
    `cause` what it failed on, `ranks` the processes it failed on, and `remedy` what fixes it (row 21655)."""
    directory: str
    step: int
    needed: int
    cause: str = ""
    ranks: tuple[int, ...] = ()
    remedy: str = ""


@dataclasses.dataclass(frozen=True)
class DataRestarted:
    """A relaxed resume's data started again from the beginning of its order at `step`, its saved position's
    plan differing from the run's in each of `differs` (`dew.data.plan.PlanChanged`), while the run's state
    resumed as saved (`dew.training.TrainerConfig.data_resume`)."""
    step: int
    differs: tuple[str, ...]


@dataclasses.dataclass(frozen=True)
class ReadTimed:
    """A fit's training read reopened at `step`, its position, in the automatic `workers` that keep up with
    the step it timed (`step_seconds`), a batch taking `python_seconds` to make (`dew.data.Loading.kept_up`),
    where it read in one until then: this process's, as process 0 reports, of reads of phases the most any
    phase whose count changed starts."""
    step: int
    step_seconds: float
    python_seconds: float
    workers: int


@dataclasses.dataclass(frozen=True)
class ProfileTraced:
    """The directory a fit's profile window (`dew.training.ProfileWindow`) wrote and the steps it traced, and
    the step its last step ran, by the signature it was compiled for (`StepCompiled.signature`), compiled
    for it or earlier. Of a window that exported its reports over several devices, `exchanges` is what that
    step's programs exchange, as its plan reads them (`dew.training._lowering.LaunchedStep.exchanges`)."""
    directory: str
    steps: int
    signature: str | None = None
    exchanges: JSON = None


@dataclasses.dataclass(frozen=True)
class EvaluationFailed:
    """An evaluation a run went on past, as every run does (`dew.training.evaluation.Evaluator.survived`): its
    phase, the step it was at, and its failure and traceback as a run's end holds its own (`FitEnded`), so a
    run whose score or preview is missing says why."""
    phase: str
    step: int
    error: str
    traceback: str

    @classmethod
    def of(cls, phase: str, step: int, failure: BaseException) -> EvaluationFailed:
        return cls(phase, step, f'{type(failure).__name__}: {failure}', traceback_text(failure))


@dataclasses.dataclass(frozen=True)
class FitEnded:
    """A run's end: its outcome, and each evaluation it went on past (`EvaluationFailed`)."""
    status: Literal['completed', 'preempted', 'failed', 'interrupted', 'lowered']
    seconds: float
    error: str | None = None
    traceback: str | None = None
    evaluations_failed: tuple[EvaluationFailed, ...] = ()

    @property
    def exit_code(self) -> int:
        """Trackers record the same success or preemption a launcher sees."""
        return {'completed': 0, 'lowered': 0, 'preempted': PREEMPTED_EXIT,
                'failed': 1, 'interrupted': 1}[self.status]

    @property
    def terminal_status(self) -> Literal['FINISHED', 'KILLED', 'FAILED']:
        """A service's run state follows the same process exit semantics."""
        statuses: Mapping[int, Literal['FINISHED', 'KILLED', 'FAILED']] = {
            0: 'FINISHED', PREEMPTED_EXIT: 'KILLED', 1: 'FAILED'}
        return statuses[self.exit_code]

    @classmethod
    def outcome(cls, seconds: float, error: BaseException | None, *, preempted: bool = False,
                lowered: bool = False, evaluations_failed: tuple[EvaluationFailed, ...] = ()) -> FitEnded:
        """A run's end: its first step lowered for another device in place of
        training (`dew.training.ahead.Lowered`), a failure, else stopped at a
        preemption notice with its checkpoint written, else completed. A
        successful SystemExit carries the same outcome as a return."""
        if lowered:
            return cls('lowered', seconds, evaluations_failed=evaluations_failed)
        if error is None or (isinstance(error, SystemExit) and error.code in (0, None)):
            return cls('preempted' if preempted else 'completed', seconds,
                       evaluations_failed=evaluations_failed)
        return cls('interrupted' if isinstance(error, KeyboardInterrupt) else 'failed', seconds,
                   f'{type(error).__name__}: {error}', traceback_text(error), evaluations_failed)


def traceback_text(error: BaseException) -> str:
    """`error`'s traceback, as a run's end or a log's message tells it, holding no frame: its causes', the
    failures it was raised handling before it and an exception group's members' (`asyncio.TaskGroup`'s), as
    `traceback.format_exception` writes them, each frame by its
    file, line and function alone: no frame's source quoted nor its file touched, which reading every
    frame's file (`linecache`) made a wait of its own wherever a source path is slow to reach (a failed
    fit's end record on a CI task, 41 s of its 42). Python's own formatter of the exceptions' tree, taken
    with no frame (`limit=0`, so it walks no file), each exception's frames then set from its own traceback
    with no source line (row 17471: a writer of its own left out a group's members)."""
    held = traceback.TracebackException.from_exception(error, limit=0)
    _framed(held, error, set())
    return "".join(held.format())


def _framed(held: traceback.TracebackException, error: BaseException, seen: set[int]) -> None:
    """`held`, Python's reading of `error` taken with no frame, given `error`'s frames, each its file, line
    and function with no source line (`FrameSummary`'s `line`, which no file is read for), and so each
    exception it was caused by, raised handling or groups, as `held` holds it."""
    if id(held) in seen:
        return
    seen.add(id(held))
    held.stack = traceback.StackSummary.from_list([
        traceback.FrameSummary(frame.f_code.co_filename, line, frame.f_code.co_name, lookup_line=False,
                               line="")
        for frame, line in traceback.walk_tb(error.__traceback__)])
    pairs = [(held.__cause__, error.__cause__), (held.__context__, error.__context__),
             *zip(held.exceptions or (), error.exceptions if isinstance(error, BaseExceptionGroup) else (),
                  strict=False)]
    for each, raised in pairs:
        if each is not None and raised is not None:
            _framed(each, raised, seen)


@dataclasses.dataclass(frozen=True)
class TrialFinished:
    """One finished sweep trial: the search point it trained, the run name it
    trained under and the score the sweep recorded for it."""
    index: int
    name: str
    overrides: Mapping[str, JSON]
    value: float

    @classmethod
    def read(cls, row: Mapping[str, object]) -> TrialFinished:
        """The trial a ledger's row holds as `tracker_json` wrote it, each field read as it declares: its
        score any value `float` reads, a JSON number, a nonfinite one's spelling (`_NONFINITE`'s are
        Python's own) or a number's string."""
        readers = {int: integer, str: text, float: lambda value, key: float(value)}
        hints = typing.get_type_hints(cls)
        return cls(**{field.name: readers.get(hints[field.name], record)(row[field.name], field.name)
                      for field in dataclasses.fields(cls)})


type Record = (RunRecord | FitStarted | StepCompiled | StepLaunched | CheckpointRequested | CheckpointSkipped
               | DataRestarted
               | ReadTimed | ProfileTraced | EvaluationFailed | FitEnded | TrialFinished)
# A PEP 695 alias holds its union in `__value__`; `get_args` of the alias
# itself is empty, and these are the classes `isinstance` is given.
RECORD_TYPES = typing.get_args(Record.__value__)
