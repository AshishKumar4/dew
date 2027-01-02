"""`Decide`: a decision model answering requests, in Dew's types and in Jev's wire form."""

import contextlib
import functools
import io
import itertools
import json
import logging
import math
import os
import threading
import warnings
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import astuple, dataclass, field, fields, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Self, overload

import jax
import jax.numpy as jnp
import numpy as np
from etils import epath
from jax.typing import DTypeLike
from PIL import Image

from dew import _records
from dew._files import write_atomically
from dew._records import JSON, json_value, record
from dew.batch import Batch, Variables, part, thaw
from dew.checkpoints import Checkpoints
from dew.data.dataset import DataPartition, Reader, closed
from dew.data.mixing import CorpusCounts
from dew.data.pipeline import Pack, Refused, Rejected, cut_counts, cut_unit
from dew.data.text import Tokenizer
from dew.decision.calibration import (
    BUCKET_MINIMUM,
    TYPE_MINIMUM,
    Abstention,
    Binning,
    Calibration,
    Scored,
    Temperatures,
)
from dew.decision.data import Example
from dew.decision.head import Head
from dew.decision.images import Images
from dew.decision.inputs import OPTION_TILE, DecisionInputs
from dew.decision.kept_parts import Continued, KeptParts, PooledPass, rows_placed
from dew.decision.laya import LAYA
from dew.decision.layout import (
    QUESTION_FIELDS,
    Bounds,
    ContextReader,
    Encoded,
    Laid,
    Layout,
    Specials,
    per_question,
    with_context,
)
from dew.decision.model import DecisionModel
from dew.decision.passes import LaidPass, PassPlan, PassShape, PassTokens, PlannedPass, laid_pass
from dew.decision.questions import (
    JEV_SCORE_LEVELS,
    KINDS,
    Answer,
    Choice,
    ChoiceAnswer,
    Confidence,
    JevConfidence,
    NoulAnswer,
    Question,
    Score,
    ScoreAnswer,
)
from dew.decision.shared_state import SharedPart, continuing, fork_depth, joint, shared_part
from dew.decision.values import render
from dew.inference import scoring
from dew.inference.tasks import (
    InItsForm,
    SavedRun,
    SavedRunTask,
    length_ladder,
    saved_component,
    shape_bucket,
    traced_in_its_form,
)
from dew.inputs.spec import Condition
from dew.interop.own_processors import inline_bytes
from dew.interop.processors import Processor
from dew.interop.safetensors_io import MAX_SHARD_SIZE
from dew.interop.sources import SourceReference
from dew.layout import SegmentBound
from dew.mesh import batch_axes
from dew.nn.cross_attention import ContextEncoder
from dew.nn.inputs import ModelInputs, RowPlan, host_array, mesh_of
from dew.nn.kernels.options import answering as program, compiled_together
from dew.nn.protocols import Looped
from dew.objectives.base import Metric, Objective, joined

_log = logging.getLogger(__name__)

if TYPE_CHECKING:
    from flax import linen as nn
    from jax.sharding import Mesh

    from dew.decision.objective import DecisionObjective
    from dew.decision.sources import PretrainedDecision
    from dew.decision.walking import PackedPass
    from dew.distributed.placement import Layout as Placement, MeshSpec
    from dew.inference.tasks import ResumedStep
    from dew.interop.layouts import Unwritable
    from dew.interop.releases import ReleasePlan
    from dew.nn.backbones.decoder_block import RematPolicy

TASK_FILE = "decide.json"
"""The file `Decide.save` writes into a run: its calibration, budget and name."""


@dataclass(frozen=True)
class Budget:
    """How much one forward pass may hold, at most `tokens` tokens in at most `rows` windows, and the
    pass shapes a task compiles: windows of `lengths` lengths, each at the window `counts` it names.

    A server compiles its first pass before answering and can warm the remaining shapes in the
    background. Fewer shapes mean fewer programs. A single long window can use less padding than
    several short ones when attention skips the masked blocks between rows. Declare `options`
    to share programs across workloads with different numbers of choices.
    """

    tokens: int = 16384
    rows: int = 256
    options: int | None = None
    """The options every question of a pass pads to, the run's widest (training's own static width);
    None rounds each pass's widest up to a power of two, a program for each, compiled as it comes. A
    request of more widens its pass, compiling it."""
    lengths: int = 2
    """The window lengths a pass may take, longest first: the layout's window, or `tokens` where that is
    fewer, and its quarters, as many as this names and none shorter than the layout's shortest row
    (`dew.inference.tasks.length_ladder`); 1 is the longest alone. A row past the longest is refused."""
    counts: tuple[int | Literal["powers", "eighth", "most"], ...] = ("eighth", "most")
    """The window counts a pass of each length may take: "most", as many as `tokens` and `rows` allow;
    "eighth", an eighth of that most; "powers", the powers of 8 below that most (1, 8, 64, ...); or a count
    of its own, at most that most. A pass takes the fewest declared that hold its rows, its rows placed over
    the largest (`PassPlan`), padded to them: the default's two counts a length, two lengths, are four pass
    shapes, the few a cold start compiles, where the powers of 8 at four lengths were fourteen; a confidence
    exit's windows running on take the eighth (`dew.decision.walking`). ("most",) is one program a length,
    (1, "most") a lone request's pass beside it."""

    def __post_init__(self) -> None:
        if self.lengths < 1:
            raise ValueError(f"a pass takes windows of a length or more, not {self.lengths}")
        if not self.counts or any(not (count in ("powers", "eighth", "most")
                                       or (isinstance(count, int) and count >= 1))
                                  for count in self.counts):
            raise ValueError(f"a budget's window counts are 'powers', 'eighth', 'most' or a count of 1 or "
                             f"more, and name one or more; got {self.counts!r}")


@dataclass(frozen=True)
class Knockout:
    """Laya's tournament rule (`predict_tournament`): the options cut into near-equal groups of at most
    `group`, each group's winner going on, round after round, until one group is left to answer the
    question; the answer's probabilities cover that last round's options alone."""

    group: int = 16

    def __post_init__(self) -> None:
        if self.group < 2:
            raise ValueError("a tournament groups at least two options")


@dataclass(frozen=True)
class Finalists:
    """A released engine's knock-out (StartLuxLabs/StartLux-Decision a99977d93, `startlux_decide`'s
    pipeline and readout, its `wide_choice` defaults): a choice of more than `final` options is cut into
    near-equal consecutive groups of at most `group`, the first ones one longer, each read once; the
    `keep` best of each group, in group order, are its finalists, the `final` best of them by that round
    where more qualify; the final round reads them, and the answer covers every option, the finalists
    sharing 1 - `residual` as the final gave it them and the others `residual` in proportion to their
    group round's probabilities."""

    group: int = 25
    keep: int = 3
    final: int = 26
    residual: float = 1e-3

    def __post_init__(self) -> None:
        if not (self.group >= 2 and 1 <= self.keep <= self.group and self.final >= 2
                and 0 <= self.residual < 1):
            raise ValueError("finalists need 2 <= group, 1 <= keep <= group, 2 <= final and "
                             "0 <= residual < 1")


@dataclass(frozen=True)
class ConfidenceExit:
    """After pass `after`, stop a row only when every answer's top calibrated probability clears
    `threshold`. A rounding bound protects borderline rows. Use probabilities before display
    rounding. Rows sharing a packed window can stop independently. Move the remaining rows into
    fewer windows where their state can follow them, otherwise continue those windows whole."""

    threshold: float = 0.9
    after: int = 1

    def __post_init__(self) -> None:
        if not 0 < self.threshold <= 1 or self.after < 1:
            raise ValueError(f"a confidence exit reads a probability in (0, 1] after a pass from 1 on, not "
                             f"threshold={self.threshold} after={self.after}")

    @property
    def rest_bound(self) -> np.float32:
        """The most the other options' mass `rest` (`sure_rows`) may reach with the served top still at least
        `threshold`, in float32 rounded down: the served top is float64's 1 / (1 + rest), within 2^-52 of it
        relatively, so it clears the threshold where rest is at most (1 - 2^-52) / threshold - 1. Below zero
        at a threshold of 1, which only a top float64 computes exactly clears."""
        bound = (1 - 2.0 ** -52) / self.threshold - 1
        held = np.float32(bound)
        return held if held <= bound else np.nextafter(held, np.float32(-np.inf))

    def sure_rows(self, logits: jax.Array, inputs: DecisionInputs, temperatures: jax.Array) -> jax.Array:
        """Whether each token's row is sure `[B, L]` at this exit's threshold: `sure_rows` at `rest_bound`."""
        return sure_rows(logits, inputs, temperatures, self.rest_bound)


def sure_rows(logits: jax.Array, inputs: DecisionInputs, temperatures: jax.Array, bound: jax.typing.ArrayLike
              ) -> jax.Array:
    """Whether each token's row is sure `[B, L]`: every real question of the row (`question_segments`)
    provably has its served top probability at or above its confidence exit's threshold, as a response
    computes it (`Calibration.probabilities`: float64 softmax of the question's logits over its options
    divided by its type's and count's temperature). Here its option logits `logits` `[B, Q, K]` (-inf past
    its options) are divided by `temperatures` (`Temperatures.table` over `KINDS`, the same temperature cast
    to float32) and the other options' mass rest = sum of exp(z - max) taken in float32.

    Conservative, not exact: a question is sure where rest, widened by a stated rounding bound, still lies
    under `bound`, a confidence exit's `rest_bound` (`ConfidenceExit`), an operand of the program that reads
    it (`dew.decision.walking`), so one program serves every threshold. The bound covers the float32 cast of
    the logits' quotient and of the temperature, the difference to the maximum and its exponential (2^-21 of
    the largest |z| among the question's real options), an exponential within 64 units in the last place and
    the sum's roundings (2^-16 and 2^-23 an option), float64's own (far under these), and float32 flushing a
    term under 2^-126 to zero; every product and the comparison round the safe way by a factor of 4 on the
    bound.
    A question whose served top lies within that bound of the threshold is unsure here though served sure:
    its row runs its full passes. A question whose every other real option has logit -inf has a served top of
    exactly 1 and is sure. A question whose served probabilities are NaN (an option's logit NaN or +inf, or
    no real option of finite logit, as a one-option choice's -inf) is never sure. A row of no real question
    is sure, and so is a token of no row (a window's padding, which no answer reads), so a window's padding
    never keeps its passes running."""
    width = logits.shape[-1]
    counts = jnp.sum(inputs.options, axis=-1)
    scaled = logits / temperatures[inputs.kinds, counts][..., None]
    real = inputs.options
    held = jnp.where(real, scaled, -jnp.inf)
    likeliest = jnp.argmax(held, axis=-1)
    largest = jnp.take_along_axis(held, likeliest[..., None], axis=-1)[..., 0]
    # The served softmax is a number where no real option is NaN or +inf and the largest is finite.
    numbered = (jnp.all(~real | ~(jnp.isnan(scaled) | (scaled == jnp.inf)), axis=-1)
                & jnp.isfinite(largest))
    others = real & (jnp.arange(width) != likeliest[..., None]) & (held > -jnp.inf)
    apart = jnp.where(others & numbered[..., None], held - largest[..., None], -jnp.inf)
    rest = jnp.sum(jnp.exp(apart), axis=-1)
    magnitude = jnp.max(jnp.where(real & jnp.isfinite(held), jnp.abs(held), 0.0), axis=-1)
    margin = 2.0 ** -21 * magnitude + 2.0 ** -16 + 2.0 ** -23 * width
    bounded = rest * (1 + 4 * margin) + 2 * width * 2.0 ** -126 <= bound
    sure = numbered & (~jnp.any(others, axis=-1) | bounded)
    unsure = inputs.questions & ~sure
    owned = inputs.question_segments[:, None, :] == inputs.segments[:, :, None]
    return ~jnp.any(owned & unsure[:, None, :], axis=-1)


LAYA_ROUNDS = Knockout()
"""Laya's rounds, a tournament's by default."""


@dataclass(frozen=True)
class Weights:
    """The checkpoint a task's weights came from: its step, and whether they are the run's average.

    A calibration is fitted to one set of weights, so `save` records them and
    `from_run` loads a saved calibration only for them.
    """

    step: int
    ema: bool
    averaged: tuple[tuple[str, int, bool], ...] = ()
    """The runs' checkpoints these weights are the fp32 mean of (`Decide.averaged`): each run's
    directory, step, and whether its own average was read; none for one run's weights."""


@dataclass(frozen=True)
class Usage:
    """What a request cost: the tokens every question row read, how much of the state the rows kept,
    the smallest share any question kept, and each cut by what it cut, the rows it shortened and the
    tokens it removed, as training counts a row's cuts (`cut_counts`)."""

    input_tokens: int
    state_tokens: int
    state_kept: int
    cut: Mapping[str, tuple[int, int]] = field(default_factory=dict)
    context_tokens: int = 0
    """The tokens of the request's own context, whole (`context_tokens`)."""
    context_kept: int = 0
    """Its first tokens, those every row read: the whole less the most any row cut (`Encoded.context_cut`),
    each row cutting the one context alike (`contexted`)."""

    @property
    def truncated(self) -> bool:
        return self.state_kept < self.state_tokens

    @property
    def context_cut(self) -> bool:
        """Whether its rows read less than the request's context."""
        return self.context_kept < self.context_tokens

    @property
    def trimmed(self) -> bool:
        """Whether a row's declared budgets cut a question's instructions or options."""
        return "instructions" in self.cut or "options" in self.cut


def _told(answers: dict[str, "Answer"], usage: Usage) -> dict[str, "Answer"]:
    """`answers`, a caller of the call told where its context was cut (`Usage.context_cut`), as a served
    answer states it (`usage.context_kept`): a warning naming the tokens it read of the tokens given."""
    if usage.context_cut:
        warnings.warn(f"the request's context is {usage.context_tokens} tokens, of which the cross-attention "
                      f"read its first {usage.context_kept}", stacklevel=3)
    return answers


def usage_of(rows: Sequence[Encoded]) -> Usage:
    """What a request's `rows` cost: their tokens, the state's, the least of it any row kept, each cut's rows
    and tokens, and its context's tokens and those every row read: every row reads the one context, each
    cutting it alike where it cuts it, so the most any row cut is the context's cut, which a sum over rows
    (`cut_counts`) would count once a row (train 986's review)."""
    given = max((row.context_given for row in rows), default=0)
    return Usage(sum(len(row.tokens) for row in rows), max((row.state_tokens for row in rows), default=0),
                 min((row.state_kept for row in rows), default=0), cut_counts(row.cuts for row in rows),
                 given, given - max((row.context_cut for row in rows), default=0))


def _head_changes(first: Mapping[str, object], other: Mapping[str, object]) -> list[str]:
    """What `other`, a head's record (`Head.record`), changes of the task `first`'s head computes, by name:
    its class (`head`), or a field that says what it computes or in what numbers
    (`_computing.computing_differences`, `_records.NUMBERS` kept), as `head.<field>`; dropout or an attention
    kernel (`head.RUNS`) are how a run trained it."""
    if first.get("class") != other.get("class"):
        return ["head"]
    from dew import _computing, registry

    stated = [_records.record(record.get("fields") or {}, "head.fields") for record in (first, other)]
    return [f"head.{name}" for name in _computing.computing_differences(
        registry.imported(str(first["class"])), *stated, kept=(_records.NUMBERS,))]

def _processor_identity(settings: "DecideSettings") -> tuple[Mapping[str, str], str, bool] | None:
    """What the media processor of a run is, which runs compare by: its source's files by their hashes,
    as its record states them (`processor_files`) or, a run saved before records did, as its source holds
    them (`dew.interop.processors.source_files`), the folder within them it reads (its snapshot's files
    hashed whole, whichever folder it reads) and whether it runs its source's own code
    (`SourceReference.remote_code`); where its source is (its name and revision) aside, so runs of
    byte-identical processors at other paths or commits average. None for a run with no processor."""
    from dew.interop.processors import source_files

    if settings.processor is None:
        return None
    recorded = settings.processor_files
    return (recorded if recorded is not None else source_files(settings.processor),
            os.path.normpath(settings.processor.subfolder or "."), settings.processor.remote_code)


def _same_tokenizer(one: "Tokenizer | str | None", other: "Tokenizer | str | None") -> bool:
    """Whether two runs read one tokenizer, by Dew's one rule of it (`dew.data.text.same_tokenizer`): a run
    continued from a release reads the release's tokenizer, which an export wrote through transformers,
    and averages with its start by it. A byte vocabulary by its name."""
    from dew.data.text import HFTokenizer, same_tokenizer, tokenizer_revision

    match one, other:
        case HFTokenizer(), HFTokenizer():
            return same_tokenizer(tokenizer_revision(one), tokenizer_revision(other))
        case _:
            return one == other


@dataclass(frozen=True)
class RowScores:
    """A row's raw logits, `[Q, K]` or `[Q, depths, K]` for several depths, one row per question in slot
    order, and where its model reports them (`DecisionModel.reports_exits`) each question's 1-based exit
    pass `[Q]` at its answer cue, or where a confidence exit stopped its passes the row's (`ConfidenceExit`),
    else None."""

    logits: np.ndarray
    exit_passes: np.ndarray | None = None


type _Forward = tuple[jax.Array | tuple[jax.Array, ...], jax.Array | None, jax.Array | None]


def _host_logits(logits: jax.Array | tuple[jax.Array, ...], plan: RowPlan | None = None) -> np.ndarray:
    """Read each head's local windows before joining the depths on the host."""
    read = np.asarray if plan is None else plan.host
    if isinstance(logits, tuple):
        return np.stack([read(each) for each in logits], axis=2)
    return read(logits)


@dataclass(frozen=True)
class DecideSettings:
    """What a decision run records beside its backbone, and its task is built with
    (`Decide.from_run`): the head's record (`Head.record`), the layout (by import path, its
    segments with it), the special tokens, where the text tokenizer is found (its name, a hub snapshot as
    its repo and commit) and what it is (its files' hashes), and an image processor's source, or None."""

    head: Mapping[str, object]
    """The head's class record (`Head.record`), which `Head.from_record` builds over the backbone it reads,
    its one field the record leaves to the backbone: a record, not a value the settings build."""
    layout: Layout = field(metadata={"derived": "budgets"})
    """The rows' layout, which the run builds of its budgets (`DecisionRunConfig.max_len`, ...), its
    head's labels and its source's attention."""
    specials: Specials
    tokenizer: str | None
    processor: SourceReference | None = field(metadata={"derived": "source"})
    context_encoder: ContextEncoder = "table"
    """How the model encodes a row's context (`DecisionModel.context_encoder`); a run recorded before
    the choice existed embedded it by its token table."""
    options: int | None = field(default=None, metadata={"derived": "data"})
    """The most options a question of the run's data lays out, a "none of the above" it adds included,
    which a pass of its task pads each question to (`Budget.options`); None where the run recorded
    none, as before it did. A pass's question slots are its windows' (`Decide.pass_shapes`), so the
    run records no count of questions (an earlier run's `questions` is read past, `saved_settings`)."""
    tokenizer_files: Mapping[str, str] | None = field(default=None, metadata={_records.ADDED: True})
    """What the text tokenizer is: each of its files' hash (`dew.inference.tasks.recorded_files`), which a
    load holds the files it finds to and runs compare by; None where a run recorded none, as runs before
    it did."""
    context: Mapping[str, object] | None = field(default=None, metadata={_records.ADDED: True})
    """The context's condition where the run configured its encoder (`DecisionModel.context`), as any
    condition records (`dew.registry.to_record`), rebuilt over the run's `context` weights
    (`Condition.bound`); None, the backbone's own (`context_encoder`)."""
    processor_files: Mapping[str, str] | None = field(default=None, metadata={_records.ADDED: True})
    """What the media processor's source is: each of its metadata files' hash
    (`dew.interop.processors.Processor.source_files`), which the run holds a copy of
    (`dew.interop.saved_sources.hold_sources`) and a load reads, its source gone (row 15383); None where the
    run records no processor, or recorded none of its files, as runs before it did."""
    tokenizer_subfolder: str | None = field(default=None, metadata={_records.ADDED: True})

    def reader(self, directory: str) -> Tokenizer:
        """Reopen the run's held files or the pinned folder at the original source."""
        from dew.data.text import tokenizer_for

        if self.tokenizer is None:
            raise ValueError("the run records no tokenizer to lay its rows out with")
        return tokenizer_for(self.tokenizer, files=self.tokenizer_files, held=directory,
                             subfolder=self.tokenizer_subfolder)


CALIBRATIONS = "calibrations"
"""The directory of a run beside its steps that holds each calibration `Decide.save` wrote, one file a set
of weights it was fitted on (`_fitted_file`), so a reader pinned to a step reads the one fitted on it after
a later one was fitted (row 3865)."""


def _fitted_file(directory: str, weights: Weights) -> epath.Path:
    """Where the run in `directory` keeps the calibration fitted on `weights` (`CALIBRATIONS`)."""
    return epath.Path(directory) / CALIBRATIONS / f"{weights.step}{'-averaged' if weights.ema else ''}.json"


def step_calibrations(directory: str, step: int) -> tuple[epath.Path, ...]:
    """The calibrations the run in `directory` keeps fitted on `step`'s weights, live and averaged, each
    file that exists: what a read of that step loads beside its latest (`Decide.from_saved`), which an
    export of the step is a function of (`dew.interop.saved_sources`)."""
    return tuple(path for path in (_fitted_file(directory, Weights(step, ema)) for ema in (False, True))
                 if path.exists())


@dataclass(frozen=True)
class _SavedTask:
    """A calibrated task as `Decide.save` writes it (`TASK_FILE`): the weights it was fitted on, its
    calibration, its budget and its name, written and read by these fields alone
    (`dew.registry.to_record`, `from_record`)."""

    weights: Weights
    calibration: Calibration
    budget: Budget
    name: str

    def written(self) -> str:
        """The file as a save writes it."""
        from dew.registry import to_record

        return json.dumps(to_record(self, _SavedTask), indent=1) + "\n"


def _calibrated(directory: str, weights: Weights | None = None) -> _SavedTask | None:
    """The calibration `Decide.save` wrote into the run in `directory`: the one fitted on `weights` where
    it kept one (`CALIBRATIONS`), else its latest (`TASK_FILE`), read in the shapes a save writes now
    (`_earlier_settings`); None where it wrote none."""
    from dew.registry import from_record

    kept = None if weights is None else _fitted_file(directory, weights)
    saved = kept if kept is not None and kept.exists() else epath.Path(directory) / TASK_FILE
    if not saved.exists():
        return None
    settings = _earlier_settings(_records.record(json.loads(saved.read_text()), TASK_FILE))
    return from_record(_SavedTask, _records.json_value(settings, TASK_FILE))


def _earlier_settings(settings: Mapping[str, object]) -> Mapping[str, object]:
    """A saved task's settings (`TASK_FILE`) in the shapes `Decide.save` writes now, read here and nowhere
    else (`_calibrated`): a budget saved before a pass's question slots were its windows' (ledger 2385)
    names the questions it padded to, which no pass reads now. Carried to 1.0 (ledger 1552)."""
    budget = settings.get("budget")
    if not isinstance(budget, Mapping) or "questions" not in budget:
        return settings
    return {**settings, "budget": {name: value for name, value in budget.items() if name != "questions"}}


@dataclass(frozen=True)
class Decide(SavedRunTask, InItsForm):
    """Answers typed questions about a state, with one forward pass per batch.

    `decide(state, questions)` returns one answer per question, with its
    probabilities over exactly the question's options, and `decide(requests)`
    each of many requests' answers, scored together within the `budget` in a
    scoring server's passes (`RowScoring`), `tournament` splits a choice too large
    for one pass into rounds, `calibrated` fits the calibration to held-out
    examples, and `systemone` takes and returns TypeSafe Jev's wire format. The
    logits are divided by `calibration`'s temperatures, and each answer reports
    `confidence`'s statistic of its distribution.
    """

    model: DecisionModel
    variables: Variables
    layout: Layout
    tokenizer: Tokenizer
    specials: Specials
    calibration: Calibration = field(default_factory=Calibration)
    confidence: Confidence = field(default_factory=JevConfidence)
    budget: Budget = field(default_factory=Budget)
    name: str = "dew"
    """The model name a Jev response reports."""
    weights: Weights | None = None
    """The run checkpoint the weights came from, when they came from a run."""
    processor: Processor | None = None
    """The backbone's own processor, which prepares a request's images for it."""
    named_encoder: str | None = field(default=None, compare=False)
    """The encoder the release it was read from names for its readers (`PretrainedDecision.named_encoder`),
    which a release of it names again; None for a task read from none."""
    derives_sharing: bool = field(default=True, repr=False, compare=False)
    """Whether the task states how a request's questions share a state where its layout states none
    (`SegmentLayout.shared_for`), as every task that serves does: one built in code, one served from a
    release (`of`) and one read from a run (`_recorded`), so a run's task and its export answer alike; the
    task a run trains from a release lays its rows out as the release declared them (`released`), a layout
    that states none a question a row, and a run trained from any task reads its declared layout
    (`declared`)."""

    sharing: tuple[int | None, int | None] | None = field(default=None, repr=False, compare=False)
    """The sharing (`SegmentLayout.shared_state`) the layout the task was given states, and the sharing the
    task states for it (`layout`), carried by a task that replaces its layout but not its sharing
    (`dataclasses.replace`); None until the task reads its layout."""

    def __post_init__(self) -> None:
        # A request's questions are scored over one copy of its state where the backbone and head read each
        # question as its own row (`SegmentLayout.shared_for`).
        if per_question(self.layout) and self.derives_sharing:
            from dew.decision.shared_state import shared_for

            given = self.layout.shared_state
            # A layout whose sharing is still the one the task stated keeps the statement it came from; one
            # replaced with sharing of its own states it.
            if self.sharing is not None and given == self.sharing[1]:
                given = self.sharing[0]
            laid = shared_for(replace(self.layout, shared_state=given), self.model.backbone, self.model.head)
            object.__setattr__(self, "sharing", (given, laid.shared_state))
            object.__setattr__(self, "layout", laid)

    @property
    def declared(self) -> Layout:
        """The layout as the task was given it, its sharing as stated (`sharing`): what a run trained from
        the task derives its own sharing from (`DecisionObjective.layout`), and a release of it states."""
        if not per_question(self.layout) or self.sharing is None:
            return self.layout
        return replace(self.layout, shared_state=self.sharing[0])

    @classmethod
    def from_pretrained(cls, name: str | Path = LAYA, *, subfolder: str | None = None,
                        revision: str | None = None, dtype: str = "float32", param_dtype: str | None = None,
                        trust: Sequence[str] = ()) -> Self:
        """Load a released Laya or joint-head checkpoint through `Pretrained.load` as a task.

        `dtype` sets the computation dtype; `param_dtype` the weights' storage, None each tensor's stored
        dtype (a release stored in bfloat16 serves in it), as `dew.inference.pipeline`'s.
        `trust` names the sources whose own code the load may run (a backbone's media processor's), as
        `dew.inference.load`'s does (`dew.registry.import_trusted`).

        A Laya task uses the temperatures that Laya's agent reads from
        `rl_agent_config.json`; a joint-head release ships none. Either
        answers with Jev's confidence; `replace(task, confidence=...)` selects
        Laya's (`EntropyConfidence`) or the top probability (`TopProbability`).
        """
        from dew.decision.sources import PretrainedDecision
        from dew.interop.pretrained import Pretrained
        from dew.registry import import_trusted
        from dew.training.runtime import ready_process

        import_trusted(None, trust)
        # A scoring process's first call: Dew's GPU pool taken before the load opens JAX's backend, where
        # JAX's own would hold every pass to 75% of each GPU (`ready_process`).
        ready_process()
        bundle = Pretrained.load(name, subfolder=subfolder, revision=revision, dtype=dtype,
                                  param_dtype="auto" if param_dtype is None else param_dtype)
        if not isinstance(bundle, PretrainedDecision):
            raise TypeError(f"{name} declares no decision task")
        # The name a caller asked for, a Hub folder included, not the cache path it resolved to.
        return cls._of(bundle, name=str(name) if subfolder is None else f"{name}/{subfolder}", owned=True)

    @classmethod
    def of(cls, bundle: "PretrainedDecision", *, name: str | None = None) -> Self:
        """Build the declared decision task from a loaded composite bundle, without loading again.
        It answers under `name`, by default the Hub id the bundle resolved or else its directory."""
        return cls._of(bundle, name=name, owned=False)

    @classmethod
    def _of(cls, bundle: "PretrainedDecision", *, name: str | None, owned: bool) -> Self:
        """`of`, the bundle's weights packed as a task serves them (`_served`): in place where the
        caller gives them up (`owned`), else into a tree of the task's own. It serves a request's questions
        over one copy of its state where the release states no sharing and its backbone and head read each
        question as its own row (`shared_for`), as a task built in code does; a layout that states its
        sharing (a question a row among them) keeps it, and a run trained from the release lays its rows
        out as the release states them (`released`, `declared`): served a question a row, a request reads
        its state once a question (row 15393)."""
        task = cls.released(bundle, name=name)
        return replace(task, variables=_served(task.model, task.variables, owned=owned), derives_sharing=True)

    @classmethod
    def released(cls, bundle: "PretrainedDecision", *, name: str | None = None) -> Self:
        """The declared decision task over the bundle's own tree, its projections as the model holds
        them: what a run trains from a release (`DecisionObjective`), where `of` packs them to serve."""
        model = DecisionModel(bundle.model, bundle.head, bundle.context_encoder, bundle.context)
        # A run's configured context encoder's trained weights, as its bundle carries them bound.
        context = {} if bundle.context is None else {"context": {"params": bundle.context.encoder.params}}
        variables = joined({"backbone": bundle.variables, "head": bundle.head_variables, **context})
        # A release lays its rows out as it states them, sharing a state only where it says so.
        return cls(model, variables, bundle.layout, bundle.decision_tokenizer, bundle.specials,
                   bundle.calibration, name=name or str(bundle.origin or bundle.source),
                   processor=bundle.processor, precision=bundle.numerics, kernels=bundle.kernels,
                   derives_sharing=False, named_encoder=bundle.named_encoder)

    @classmethod
    def resumed(cls, own: "ResumedStep", remat: "RematPolicy | None",
                placed: Callable[["nn.Module"], "nn.Module"]) -> Self:
        """The task a run's own step declares (`_recorded`) over its variables' shapes (`ResumedStep`), every
        component computing as it recorded, its backbone at the layer remat its run configures (`remat`,
        `dew.training.memory.unclimbed`; row 15515: at the rung its planner climbed to, it stated a remat
        beside the run's) and its loop run as the run places it (`placed`,
        `dew.config.DecoderRunConfig.placed`): what a decision run resuming from that step trains
        (`DecisionObjective`'s backbone), the source it started from neither read nor exported (row 15383),
        its tokenizer and media processor the copies the run holds."""
        from dew.inference.tasks import saved_model
        from dew.training.memory import unclimbed

        run = own.run
        backbone = placed(unclimbed(saved_model(run.record, None).build(), remat))
        return cls._recorded(run.directory, run.record, backbone, own.shapes, Weights(run.step, ema=False),
                             None)

    @classmethod
    def _recorded(cls, directory: str, record: Mapping[str, object], backbone, variables: Variables,
                  weights: Weights, dtype: DTypeLike | None) -> Self:
        """The task a run's `record` describes over `backbone` and `variables`, the `weights` they are:
        its head, layout, tokenizer, special tokens and processor as the run recorded them."""
        from dew.inference.tasks import saved_settings

        settings = saved_settings(record, DecideSettings)
        width, head_dtype = DecisionModel.head_size(backbone)
        head = Head.from_record(settings.head, width)
        # The head computes in the dtype it recorded, or as a fresh head over
        # the backbone would where the caller overrides the compute dtype, and a configured context
        # encoder in that dtype too (`saved_component`), as a diffusion task's encoders do.
        context = None if settings.context is None else Condition.bound(
            {**settings.context, "encoder": saved_component(
                _records.record(settings.context["encoder"], "encoder"), dtype)},
            params=thaw(part(variables, "context"))["params"])
        model = DecisionModel(backbone, head if dtype is None else head.clone(dtype=head_dtype),
                              settings.context_encoder, context)
        processor = _held_processor(directory, settings, backbone)
        # Its passes pad to the options the run trained at, so a server compiles their programs up front.
        budget = Budget(options=settings.options)
        return cls(model, variables, settings.layout, settings.reader(directory), settings.specials,
                   name=str(epath.Path(directory).name), weights=weights, processor=processor, budget=budget)

    @classmethod
    def default_step(cls, directory: str) -> int | None:
        """The step the run's calibration (`TASK_FILE`) was fitted on where that is the step the run
        ranked best: a run that ended on its best step (`restore_best`) calibrates that step and loads
        it. Else its latest, which refuses a calibration fitted on another (`calibration`)."""
        saved = _calibrated(directory)
        if saved is None:
            return None
        with Checkpoints(directory) as checkpoints:
            best = checkpoints.best
        return saved.weights.step if saved.weights.step == best else None

    @classmethod
    def step_records(cls, directory: str, step: int) -> tuple[epath.Path, ...]:
        """The calibrations the run in `directory` keeps fitted on `step`'s weights (`step_calibrations`),
        which a load of the step reads beside its latest."""
        return step_calibrations(directory, step)

    @classmethod
    def unstated(cls, run: SavedRun) -> "Unwritable | None":
        """Why the format its head is released in does not state `run`'s backbone
        (`dew.decision.formats.format_unstated`: a backbone no family's layout writes, one with
        cross-attention layers a decision context's encoder is read through among them), so its export is
        its run's native release; None where it does."""
        from dew.decision.formats import format_unstated
        from dew.inference.tasks import saved_model, saved_settings
        from dew.interop.layouts import unwritten_products

        # The record's model is the backbone the head reads (`from_saved`).
        backbone = saved_model(run.record, None).build()
        head = Head.from_record(saved_settings(run.record, DecideSettings).head,
                                DecisionModel.head_size(backbone)[0])
        reason = format_unstated(head.release_format, backbone)
        return reason if reason is not None else unwritten_products(run.stored(ema=None))

    @classmethod
    def source_kind(cls, run: SavedRun) -> "type[PretrainedDecision]":
        """A decision run's bundle, the source a run that names its native release starts from."""
        from dew.decision.sources import PretrainedDecision

        return PretrainedDecision

    @classmethod
    def from_saved(cls, run: SavedRun, *, ema: bool | None = None, mesh: "MeshSpec | Mesh | None" = None,
                   layout: "Placement | None" = None, dtype: DTypeLike | None = None,
                   param_dtype: DTypeLike | None = None, on_host: bool = False,
                   max_seq_len: int | None = None) -> Self:
        """Load the `DecisionObjective` run `run` (its checkpoint pinned, `SavedRun.pinned`) as a task;
        `from_run` loads one from its directory.

        The task is rebuilt from the run's record over the checkpoint's weights, and includes any
        calibration `save` wrote into the run. `ema` selects the averaged weights, and None uses them
        when the run kept them. `mesh` and `layout` place the weights as the trainer does, or `on_host`
        reads them into host arrays; `dtype` overrides the compute dtype and `param_dtype` the storage
        dtype, and `max_seq_len` the backbone's cache (`cache_sized`). The image processor reloads
        from its recorded source independently of the tokenizer that lays out the task's text.
        """
        from dew.inference.tasks import cache_sized, saved_model

        directory, record, step = run.directory, run.record, run.step
        averaged = run.averaged(ema)
        backbone = cache_sized(saved_model(record, dtype).build(), max_seq_len)
        variables = run.for_model(backbone, ema=ema, mesh=mesh, layout=layout,
                                  param_dtype=param_dtype, on_host=on_host)
        task = cls._recorded(directory, record, backbone, variables, Weights(step, averaged), dtype)
        task = replace(task, variables=_served(task.model, task.variables))
        saved = _calibrated(directory, Weights(step, averaged))
        if saved is None:
            return task
        fitted = saved.weights
        # An average's own directory names the runs it averages beside the step it holds (`save`).
        if (fitted.step, fitted.ema) != (step, averaged):
            raise ValueError(
                f"{TASK_FILE} was fitted on step {fitted.step}'s {'averaged' if fitted.ema else 'live'} "
                f"weights, and this loads step {step}'s {'averaged' if averaged else 'live'} ones; "
                "fit them again with `calibrated` and `save`, or load the step it was fitted on")
        budget = saved.budget
        # An options width the saved budget leaves None is the run's recorded one (`DecideSettings.options`).
        if budget.options is None:
            budget = replace(budget, options=task.budget.options)
        return replace(task, weights=fitted, calibration=saved.calibration, budget=budget, name=saved.name)

    @classmethod
    def averaged(cls, runs: Sequence[str], *, step: int | str | None = None, ema: bool | None = None,
                 calibrate_on: "Iterable[Example | Mapping[str, object]] | Reader | None" = None) -> Self:
        """The task over `runs`' weights as any runs average (`dew.checkpoints.averaged`: their fp32
        mean, each run's at `step`, its latest where None, `SavedRun.at`, and `ema` as `from_run`
        reads them, a LoRA
        backbone's factors merged first), its calibration the identity, or refit on `calibrate_on`'s
        held-out answers (`calibrated`): temperatures are fitted to one set of weights.

        The runs are one task's: their recorded settings (`DecideSettings`: head, layout, tokenizer,
        special tokens, processor and context encoder) the same; a run whose settings differ is
        refused (`dew.checkpoints.NotOneModel`, the soup's one refusal), naming them. Whatever numerics
        each trained under, their weights average in fp32 (`averaged_pinned`), and the average serves under
        the first run's (`SavedRun.formed`): `runs`' order states it. The widths a pass pads to are no
        part of the weights: the
        average's are the widest any run recorded, None where none recorded one. The task's `weights`
        record each run's directory, step and whether its average was read, so it is no one run's:
        `save` writes it to a directory of its own as a run, which `from_run` and `dew.pipeline` then
        load, whatever its layout."""
        from dew.checkpoints import NotOneModel, averaged_pinned
        from dew.inference.tasks import saved_settings

        # Its task reads the runs' tokenizer and processor, their paths named where this host holds them.
        pinned = [SavedRun.at(directory, step).here() for directory in runs]
        recorded = [run.record for run in pinned]
        settings = [saved_settings(saved, DecideSettings) for saved in recorded]
        # Compare executable content, not the path of each pinned source.
        tokenizers = [own.reader(run.directory) if own.tokenizer not in (None, "byte") else own.tokenizer
                      for own, run in zip(settings, pinned, strict=True)]
        processors = [_processor_identity(own) for own in settings]
        compared_apart = ("head", "tokenizer", "tokenizer_files", "tokenizer_subfolder",
                          "processor", "processor_files")
        for directory, own, held, processor in zip(runs, settings, tokenizers, processors, strict=True):
            differing = [entry.name for entry in fields(DecideSettings)
                         if entry.metadata.get("derived") != "data" and entry.name not in compared_apart
                         and getattr(own, entry.name) != getattr(settings[0], entry.name)]
            differing += _head_changes(settings[0].head, own.head)
            differing += [] if _same_tokenizer(held, tokenizers[0]) else ["tokenizer"]
            differing += [] if processor == processors[0] else ["processor"]
            if differing:
                raise NotOneModel(f"the run in {directory} differs from {runs[0]} in its "
                                  f"{', '.join(differing)}, so their weights are not one task's to average")
        average = averaged_pinned(pinned, ema=ema)
        averaged = cls._recorded(runs[0], recorded[0], average.model.build(), average.variables,
                                 Weights(average.runs[0][1], ema=False, averaged=average.runs), None)
        task = pinned[0].formed(lambda: replace(
            averaged, variables=_served(averaged.model, averaged.variables)))
        # A pass's question slots are its windows' (`pass_shapes`); the runs' widest options pad its
        # questions.
        widest = max((own.options for own in settings if own.options is not None), default=None)
        task = replace(task, budget=replace(task.budget, options=widest))
        return task if calibrate_on is None else task.calibrated(calibrate_on)

    def release_plan(self) -> "ReleasePlan":
        """This task's release (`dew.decision.formats.decision_plan`), or where no format states it its native
        one (`native_plan`), which the one decision loader reads back whole.

        The files are those of the format its head is released in (`Head.release_format`): Laya's layout
        for a `DecisionHead` (the files llama.cpp's converter and `/v1/systemone` server read too), the
        joint head's for a `JointSchemaHead`, the slot readout's for a `LabelReadout` or a `SlotReadout`.
        What a format's files cannot state, the task's own layout and a calibration beyond temperatures,
        goes beside them in the release (`dew.config.Release`), which the one decision loader reads back
        over them (`dew.decision.release`), so a task of any layout it was trained with exports and loads
        as the task it is. The calibration's temperatures go into Laya's file held within their bounds as
        this task applies them, so that a reader which does not hold them answers as this task does."""
        from dew.decision.formats import decision_plan, format_unstated
        from dew.decision.sources import PretrainedDecision

        why = format_unstated(self.model.head.release_format, self.model.backbone)
        return (self.native_plan(why.reason) if why is not None
                else decision_plan(PretrainedDecision.of(self), task=self))

    def native_plan(self, why: str) -> "ReleasePlan":
        """Keep products absent from the head's file format with their activation rules and calibration."""
        from dew.interop.releases import HeadFiles, native_plan
        from dew.interop.saved_sources import declared_tokenizer, hold_sources

        weights = self.weights or Weights(0, ema=False)
        saved = _SavedTask(weights, self.calibration, self.budget, self.name)
        artifact = self._inference_record()

        def write_task(path: Path) -> None:
            declared = None if self.tokenizer is None else declared_tokenizer(artifact, self.tokenizer)
            hold_sources(artifact, str(path.parent), declared)
            write_atomically(path, saved.written())

        plan = native_plan(self.model, self.variables, record(artifact, "decision"), weights.step, why=why,
                           averaged=weights.ema)
        return replace(plan, head=HeadFiles({}, files={TASK_FILE: write_task}))

    def save_pretrained(self, directory: str | Path, *, max_shard_size: int | str = MAX_SHARD_SIZE) -> None:
        """Write this task as a released checkpoint (`release_plan`), which `from_pretrained` reads back."""
        self.release_plan().write(directory, max_shard_size=max_shard_size)

    def save(self, directory: str) -> None:
        """Write this task's calibration, budget and name into the run `directory`.

        It also records the checkpoint the weights came from, so `from_run` and
        `dew.pipeline` read the calibration back for that checkpoint. The file is
        written whole or not at all. An average of runs (`averaged`), whose
        weights no one run holds, is written to a `directory` of its own: a run of
        one checkpoint of the average, its optimizer state empty, under the record
        its runs share (`DecisionObjective.inference_record`), its model the base
        an adapter merged into, which `from_run` and `dew.pipeline` then read as
        any run's, whatever its layout; a directory holding another run's
        checkpoints is refused (ValueError).
        """

        if self.weights is None:
            raise ValueError("this task's weights came from no run checkpoint, so a run has no "
                             "calibration of them to hold; save a task from `pipeline` or `from_run`")
        if self.weights.averaged:
            self._claimed(directory)
            # A directory of its own, made before its calibration file is written into it.
            epath.Path(directory).mkdir(parents=True, exist_ok=True)
        written = _SavedTask(self.weights, self.calibration, self.budget, self.name).written()
        # The weights' own file first, kept when a later step is fitted, then the run's latest. A latest a
        # Dew that kept no file by step wrote is kept by its own weights before it is replaced.
        kept = _fitted_file(directory, self.weights)
        kept.parent.mkdir(parents=True, exist_ok=True)
        write_atomically(kept, written)
        latest = _calibrated(directory)
        if latest is not None and not (held := _fitted_file(directory, latest.weights)).exists():
            write_atomically(held, latest.written())
        write_atomically(epath.Path(directory) / TASK_FILE, written)
        if self.weights.averaged:
            # The calibration file first: a save stopped before its checkpoint lands leaves a directory
            # that no reader takes for a run, and that a save again completes.
            self._persisted(directory)

    def _claimed(self, directory: str) -> None:
        """Refuse `directory` for this average (`save`) where it holds a run's checkpoints its own
        calibration file does not name as this average's: another run's weights."""

        assert self.weights is not None
        with Checkpoints(directory) as checkpoints:
            if not checkpoints.committed():
                return
        saved = _calibrated(directory)
        if saved is None or saved.weights.averaged != self.weights.averaged:
            raise ValueError(f"{directory} holds a run's checkpoints other than this average, which its "
                             "calibration does not describe; save the average to a directory of its own")

    def _inference_record(self) -> JSON:
        """A native release and a saved average use the task's own numerics and held sources."""
        from dew.decision.objective import DecisionObjective
        from dew.interop.saved_sources import with_release_sources

        with self.traced():
            return with_release_sources(DecisionObjective(self).inference_record())

    def _persisted(self, directory: str) -> None:
        """The average's weights written to `directory`, its calibration file already there, as a run of
        its own (`save`): its model alone at its weights' step (`Checkpoints.save`'s `weights_only`), which
        resumes nothing, under its record, where the directory holds no checkpoint yet; one it holds is
        this average's (`_claimed`). Its counters are placed over the task's mesh (`_mesh`), as a pool's
        save writes them; the state's other fields, which the model's item leaves out, are scaffolding."""
        import optax

        from dew.state import TrainState

        assert self.weights is not None
        with Checkpoints(directory) as checkpoints:
            if checkpoints.committed():
                return
            replicated = jax.sharding.NamedSharding(self._mesh, jax.sharding.PartitionSpec())
            counter = jax.device_put(jnp.asarray(self.weights.step, jnp.int32), replicated)
            state = TrainState(step=counter, microstep=counter, updates=counter, variables=self.variables,
                               opt_state=optax.EmptyState(), ema=None,
                               key=jax.device_put(jax.random.key(0), replicated), scale=None,
                               window_size=jax.device_put(jnp.asarray(1, jnp.int32), replicated))
            checkpoints.save(self.weights.step, state, artifact=self._inference_record(), weights_only=True,
                             tokenizer=self.tokenizer)
            checkpoints.wait()

    @overload
    def __call__(self, state: JSON, questions: Mapping[str, Question], *,
                 images: Sequence[Image.Image] = (), context: JSON | None = None,
                 request: Mapping[str, Question] | None = None) -> dict[str, Answer]: ...

    @overload
    def __call__(self, state: Sequence[tuple[JSON, Mapping[str, Question]]], questions: None = None, *,
                 images: Sequence[Sequence[Image.Image]] = (), contexts: Sequence[JSON | None] | None = None
                 ) -> list[dict[str, Answer]]: ...

    @traced_in_its_form
    def __call__(self, state, questions=None, *, images=(), context=None, contexts=None, request=None):
        """Return one answer per question in `questions`, about `state` and any `images`; or, given a
        sequence of `(state, questions)` requests and no `questions`, each request's answers in order.

        A call's rows are scored together within the budget, shortest first, in the passes a scoring
        server runs and over its programs (`logits`), one path for a call and a server alike. Images
        need a layout with a place for them (`Layout.images`) and the backbone's processor, as a
        joint-head release brings. `context` is a sequence the decision reads beside the state through
        the backbone's cross-attention (`Example.context`), and `contexts` each request's, in order, as
        `images` given with a batch is each request's (none for a request without).
        `request` is the whole request `questions` are asked from, which a summary of it writes
        (`RequestSummary`), where they are a part of it: a tournament's rounds (`tournament`).
        """
        if questions is None:
            if request is not None:
                raise ValueError("each of a batch's requests is its own whole request; ask a part of one "
                                 "with questions= and request=")
            if context is not None:
                raise ValueError("a batch of requests reads no one request's context: give each request's "
                                 "in contexts=")
            return [_told(*answered) for answered in self._requests_answered(state, images, contexts)]
        if contexts is not None:
            raise ValueError("one request reads its context in context=; contexts= is a batch's, each "
                             "request's own")
        return _told(*self._answered([self.request_rows(state, questions, images, context, request=request)],
                                     [questions])[0])

    def _requests_answered(self, requests: Sequence[tuple[JSON, Mapping[str, Question]]],
                           images: Sequence[Sequence[Image.Image]], contexts: Sequence[JSON | None] | None
                           ) -> list[tuple[dict[str, Answer], Usage]]:
        """Each of a batch's requests' answers and usage, in order, each with its context (`contexts`) and its
        images (`images`, each request's, none for one without; row 9061): every request's rows scored by one
        server (`_rows_scored`), text rows packed into passes and rows of alike images joined in theirs, as a
        server of Jev bodies scores them (row 9634: each request of images ran a pass of its own)."""
        shown = list(images) if images else [()] * len(requests)
        if len(shown) != len(requests):
            raise ValueError(f"{len(shown)} requests' images for {len(requests)} requests")
        held = self._contexts(requests, contexts)
        laid = [self.request_rows(state, questions, seen, context)
                for (state, questions), seen, context in zip(requests, shown, held, strict=True)]
        return self._answered(laid, [questions for _, questions in requests])

    def rows(self, requests: Sequence[tuple[JSON, Mapping[str, Question]]], *,
             contexts: Sequence[JSON | None] | None = None) -> list[list[Encoded]]:
        """Each request's rows as a call scores them: its state and questions laid out, with its
        context (`contexts`, in order, or None for none) beside them."""
        return [[row.encoded for row in self.request_rows(state, questions, (), context)]
                for (state, questions), context in zip(requests, self._contexts(requests, contexts),
                                                       strict=True)]

    @staticmethod
    def _contexts(requests: Sequence[object], contexts: Sequence[JSON | None] | None) -> list[JSON | None]:
        """Each request's context, in order (`contexts`), none for each where none is given."""
        held: list[JSON | None] = [None] * len(requests) if contexts is None else list(contexts)
        if len(held) != len(requests):
            raise ValueError(f"{len(held)} contexts for {len(requests)} requests")
        return held

    def request_rows(self, state: JSON, questions: Mapping[str, Question], images: Sequence[Image.Image] = (),
                     context: JSON | None = None, *, request: Mapping[str, Question] | None = None,
                     tokens: Sequence[int] | None = None) -> list["_Row"]:
        """A request's rows as one server scores them (`_Row`): its one row with its images laid out before
        its state (`_shown`), or its text rows (`_encoded`)."""
        if images:
            return [_Row(*self._shown(state, questions, images, context, request=request))]
        return [_Row(row) for row in self._encoded(state, questions, context=context, request=request,
                                                   tokens=tokens)]

    def _answered(self, laid: Sequence[Sequence["_Row"]], asked: Sequence[Mapping[str, Question]]
                  ) -> list[tuple[dict[str, Answer], Usage]]:
        """Each request's answers and usage, from its rows (`request_rows`) and its questions: every request's
        rows, text and images alike, scored by one server of the task's passes (`_rows_scored`), alike
        image rows joined in a pass (rows 9634, 9661: a request of images ran a pass of its own)."""
        scores = iter(self._rows_scored([row for rows in laid for row in rows]))
        return [self._replied(questions, [row.encoded for row in rows], [next(scores) for _ in rows])
                for rows, questions in zip(laid, asked, strict=True)]

    def _replied(self, questions: Mapping[str, Question], rows: Sequence[Encoded],
                 scores: Sequence[np.ndarray]) -> tuple[dict[str, Answer], Usage]:
        """A request's answers and usage from its rows and each row's raw `[Q, K]` logits (`logits`)."""
        answers = {laid.name: self._answer(questions[laid.name], _ordered(laid, own[slot]))
                   for row, own in zip(rows, scores, strict=True) for slot, laid in enumerate(row.questions)}
        return {name: answers[name] for name in questions}, usage_of(rows)

    def planned(self, *, joins: bool = True) -> "PassPlan":
        """An empty pass, which takes rows one at a time while they fit (`PassPlan`): what a server
        grows a pass by, each row placed once, rows over one shared part over one copy of it where it
        `joins` them."""
        return PassPlan(self, joins=joins)

    @functools.cached_property
    def pass_shapes(self) -> tuple[PassShape, ...]:
        """Declared window lengths and counts in ascending order. By default a length has two
        counts, an eighth of its capacity and the full capacity, capped by both rows and tokens."""
        shapes = []
        for length, bounds in self._bounds.items():
            most = min(self.budget.rows, self.budget.tokens // length)
            counts = set()
            for count in self.budget.counts:
                if count == "powers":
                    counts.update(8 ** power for power in range(math.floor(math.log(most, 8)) + 1))
                elif count == "eighth":
                    counts.add(max(1, most // 8))
                else:
                    counts.add(most if count == "most" else min(count, most))
            shapes.extend(PassShape(length, count, bounds.questions, self.budget.options)
                          for count in sorted(counts))
        return tuple(shapes)

    def _planned(self, rows: Sequence[Encoded], shape: PassShape | None = None, *, joins: bool = True
                 ) -> PlannedPass[Encoded]:
        """Place the rows once, or warm one declared shape with the probe."""
        plan = self.planned(joins=joins)
        if not all(plan.add(row) for row in rows) or (shape is not None and shape.length not in plan.placing):
            raise ValueError(f"{len(rows)} rows fit no pass of this task's shapes; a plan says which rows a "
                             "pass holds (`planned`)")
        return plan.final(rows) if shape is None else plan.at(rows, shape)

    def packing(self, shape: PassShape, questions: int | None = None) -> Pack:
        """How a pass of `shape` packs its rows: first-fit into its windows, each holding whole rows within
        a run's bounds (`DecisionObjective.bounds`), as a run packs its rows (`dew.decision.rows.packing`),
        their gold left out; with `questions` past the shape's slots, a window's questions widened to
        that many, for a row the bounds' probes undercount (a program of its own); any count alike."""
        if questions is None or questions <= (shape.questions or 0):
            packed = self._packs.get((shape.length, shape.rows))
            return self._pack(shape, self._bounds[shape.length]) if packed is None else packed
        return self._pack(shape, replace(self._bounds[shape.length], questions=questions))

    @functools.cached_property
    def _weightless(self) -> "Decide":
        """This task holding no weights, which every scoring of it holds (`RowScoring`, `scoring`), so its
        plan (its passes' shapes, window bounds and packs) and its compiled programs are built once for
        them all."""
        return replace(self, variables={})

    @functools.cached_property
    def _row_scoring(self) -> "RowScoring":
        """The task's rows as a scoring task over no weights (`logits`), held once."""
        return RowScoring(self._weightless)

    @functools.cached_property
    def _bounds(self) -> dict[int, Bounds]:
        """Each pass length's window bounds, as a run's windows of that length hold them
        (`DecisionObjective.bounds`): the layout's window, or the budget's tokens where those are fewer,
        and its quarters, none shorter than the shortest row it lays out (`_probe`). A length shorter than the
        row its bounds count by, or a context shorter than that row's schema (`Layout.shortest_row`, a
        question of a one-character option), holds one row a window, of one question unless the row asks more
        (`packing`)."""
        shortest, schema = self.layout.shortest_row(self.tokenizer, self.specials)
        held, segments = self.context_length, self._scoring.segments
        counted = held is None or schema <= held
        top, least = min(self.layout.max_len, self.budget.tokens), len(self._probe[0].tokens)
        if top < min(least, self.layout.max_len):
            raise ValueError(f"Budget(tokens={self.budget.tokens}) holds no row of this layout, whose "
                             f"shortest takes {least} tokens")
        return {length: replace(self.layout, max_len=length).bounds(
            self.tokenizer, self.specials, held, segments, None if held is None else max(length, held))
            if length >= shortest and counted else Bounds(1, 1, None)
            for length in length_ladder(top, least, self.budget.lengths)}

    @functools.cached_property
    def _packs(self) -> dict[tuple[int, int], Pack]:
        return {(shape.length, shape.rows): self._pack(shape, self._bounds[shape.length])
                for shape in self.pass_shapes}

    def _pack(self, shape: PassShape, bounds: Bounds) -> Pack:
        from dew.decision.rows import packing

        held = self.context_length
        return replace(packing(replace(self.layout, max_len=shape.length), bounds,
                               None if held is None else max(shape.length, held), trained=False),
                       bins=shape.rows)

    def _probes(self) -> tuple[PlannedPass[Encoded], ...]:
        if self.budget.options is None:
            return ()
        # A layout that keeps a schema whole lays the probe out past a window, or its schema past the
        # context, too small for it, and those shapes compile on their first pass.
        held = self.context_length
        if held is not None and any(len(row.context or ()) > held for row in self._probe):
            return ()
        length = max(len(row.tokens) for row in self._probe)
        return tuple(self._planned(self._probe, shape) for shape in self.pass_shapes
                     if shape.length >= length)

    def compile_passes(self, variables: Variables | None,
                       passes: Sequence[PlannedPass[Encoded] | Sequence[Encoded]], *,
                       confidence_exit: ConfidenceExit | None = None) -> tuple[PassShape, ...]:
        """Compile the text passes selected for a known workload. Keep a supplied plan's placements."""
        return self._compiled(variables, [rows if isinstance(rows, PlannedPass)
                                          else self._planned(rows, joins=confidence_exit is None)
                                          for rows in passes], confidence_exit)

    def _compiled(self, variables: Variables | None, passes: Sequence[PlannedPass[Encoded]],
                  confidence_exit: ConfidenceExit | None, *, images: Sequence["PlannedPass[_Row]"] = (),
                  depths: tuple[int, ...] | None = None, warmed: Collection[PassShape] = ()
                  ) -> tuple[PassShape, ...]:
        """Warm distinct text programs not just published by admission, and every distinct image grid."""
        programs = {}
        for planned in passes:
            programs.setdefault(planned.program(), planned)
        if programs or images:
            mesh = mesh_of(self.variables if variables is None else variables)
            with contextlib.nullcontext() if mesh is None else jax.set_mesh(mesh), compiled_together():
                for planned in programs.values():
                    self._forwarded(planned, variables, confidence_exit=confidence_exit, depths=depths)
                for seen in images:  # Each grid is part of the image program's shape.
                    self._seen_forward(seen, variables, confidence_exit, depths)
        ordered = sorted((*warmed, *programs), key=lambda p: (p.length, p.rows, p.options or 0,
                                                              p.questions or 0))
        return tuple(dict.fromkeys([*ordered, *(seen.shape for seen in images)]))

    def _widths(self, shape: PassShape, rows: Sequence[Encoded]) -> tuple[int, int | None]:
        """The options a pass of `shape` over `rows` pads its questions to and the question slots it widens
        its windows to (None: the shape's own), which with its shape are its program (`_forwarded`): the
        budget's options where it declares them, unless a row asks more, else its rows' widest rounded up
        to a power of two; and the most questions a row asks, past the shape's slots (`packing`)."""
        offered = max(len(laid.options) for row in rows for laid in row.questions)
        options = shape_bucket(offered, 1) if shape.options is None else max(shape.options, offered)
        questions = max(len(row.questions) for row in rows)
        return options, questions if questions > (shape.questions or 0) else None

    @functools.cached_property
    def _probe(self) -> list[Encoded]:
        """The layout's shortest row, one one-option question about an empty state, laid out in its
        window, which the shortest length (`pass_shapes`) is."""
        return self.layout.rows(self.tokenizer, self.specials, "", {"q": Choice("x", ["0"])})

    def _shown(self, state: JSON, questions: Mapping[str, Question], images: Sequence[Image.Image],
               context: JSON | None = None, *, request: Mapping[str, Question] | None = None
               ) -> tuple[Encoded, Images]:
        """A request's one row with its images laid out before the state, and the images."""
        if self.processor is None or not self.layout.images:
            raise ValueError("images need a backbone with a vision encoder, which this task does not have")
        media = Images.of(self.processor, images, self.processor.image_text())
        rows = self._encoded(state, questions, media.tokens, context=context, request=request)
        if len(rows) != 1:
            raise ValueError("a request's images go in a layout of one row")
        return rows[0], media

    def _seen_pass(self, planned: "PlannedPass[_Row]", variables: Variables | None = None,
                   counted: "PassTokens | None" = None, *,
                   confidence_exit: ConfidenceExit | None = None,
                   depths: tuple[int, ...] | None = None) -> list[RowScores]:
        """Run an image pass and return scores only for the questions each row asked."""
        encoded, (scores, exits, widths) = self._seen_forward(planned, variables, confidence_exit, depths)
        if counted is not None:
            counted.add(planned.shape, len(encoded), encoded, None if widths is None else np.asarray(widths))
        local, exits = _host_logits(scores), None if exits is None else np.asarray(exits)
        return [RowScores(local[index, :len(row.questions)],
                          None if exits is None else exits[index, :len(row.questions)])
                for index, row in enumerate(encoded)]

    def _seen_forward(self, planned: "PlannedPass[_Row]", variables: Variables | None,
                      confidence_exit: ConfidenceExit | None, depths: tuple[int, ...] | None
                      ) -> tuple[list[Encoded], _Forward]:
        """Prepare the same image grid, token rows and question slots for warm-up and live scoring."""
        from dew.decision.walking import staged

        assert self.processor is not None, "a row of images was laid out with the processor"
        shape = planned.shape
        encoded = [row.encoded for row in planned.rows]
        seen = [(row.encoded, row.media) for row in planned.rows if row.media is not None]
        # Laid out on the host, its images too, as a text pass's windows are.
        inputs = one_a_window(
            encoded, questions=shape.questions, options=planned.options, context_length=self.context_length,
            width=shape.length, attention=self.layout.attention, whole_blocks=whole_blocks_of(self.layout))
        held = self.variables if variables is None else variables
        media = Images.joined(self.processor, seen)
        # On the default device, uncommitted: an image's patches are no rows a mesh splits by.
        alone = RowPlan.over(None, len(encoded))
        return encoded, self._forward(held, alone.place(staged(inputs)), media=alone.place(staged(media)),
                                      confidence_exit=confidence_exit, depths=depths)

    @property
    def context_length(self) -> int | None:
        """The most context tokens a request carries (`DecisionModel.context_length`)."""
        return self.model.context_length

    @property
    def context_reader(self) -> "Tokenizer | ContextReader":
        """What a request's context is tokenized by (`dew.decision.layout.context_tokens`)."""
        reader = self.model.context_reader
        return self.tokenizer if reader is None else reader

    def _encoded(self, state: JSON, questions: Mapping[str, Question],
                 media: Sequence[int] = (), *, context: JSON | None = None,
                 request: Mapping[str, Question] | None = None,
                 tokens: Sequence[int] | None = None) -> list[Encoded]:
        laid = self.layout.rows(self.tokenizer, self.specials, state, questions, media=media, request=request,
                                tokens=tokens)
        for row in laid:
            # A row whose declared budgets cut its options alike is answered as its release answers it,
            # the cut in its usage; training leaves such a row out (`Layout.refusal`).
            if not self.layout.fits(row):
                raise Refused("unfit", f"the question needs {len(row.tokens)} tokens besides the state, more "
                                       f"than the maximum context length, max_len={self.layout.max_len}")
            if self.layout.refusal(row, self.context_length) == "unfit":
                raise Refused("unfit", f"the question needs {len(row.context or ())} context tokens, more "
                                       f"than the {self.context_length} the backbone's cross-attention reads")
        rows = with_context(laid, self.context_reader, context, self.context_length)
        self.model.head.validate_rows(rows)
        for laid in (laid for row in rows for laid in row.questions):
            count = len(questions[laid.name].options)
            if len(laid.options) != count:
                raise ValueError(
                    f"question {laid.name!r}: {len(laid.options)} of its {count} options fit in the "
                    f"maximum context length, max_len={self.layout.max_len}; raise max_len, shorten "
                    "the question, or ask fewer options (`tournament`)")
        return rows

    def _answer(self, question: Question, logits: np.ndarray) -> Answer:
        probabilities = self.calibration.probabilities(question, logits)
        answer = question.answer(probabilities, self.confidence)
        return replace(answer, abstained=self.calibration.abstains(question, probabilities))

    def logits(self, rows: Sequence[Encoded]) -> list[np.ndarray]:
        """Return each row's raw `[Q, K]` logits, one row per question laid out in it, in slot order.

        The rows are scored shortest first, in the passes a server of this task runs and over its
        programs (`RowScoring`, `dew.inference.scoring.ScoringServer`), one path for a call and a
        server alike.
        """
        return self._rows_scored([_Row(row) for row in rows])

    def _rows_scored(self, rows: Sequence["_Row"]) -> list[np.ndarray]:
        """`logits` of `rows`, text rows and rows of images alike (`_Row`), by one server of this task's
        passes (`RowScoring`), shortest first."""
        server = scoring.ScoringServer(self._row_scoring, self.variables)
        order = sorted(range(len(rows)), key=lambda index: len(rows[index].encoded.tokens))
        futures = {index: server.submit(rows[index]) for index in order}
        server.run()
        return [futures[index].result() for index in range(len(rows))]

    def scored(self, rows: Sequence[Encoded], variables: Variables | None = None) -> list[np.ndarray]:
        """Each of `rows`' raw `[Q, K]` logits from one pass over them all, which a plan takes
        (`planned`), over `variables` (the task's own by default)."""
        held = self.variables if variables is None else variables
        return [scores.logits for scores in self._pass(self._planned(rows), held)]

    def _pass(self, planned: PlannedPass[Encoded], variables: Variables | None = None,
              counted: "PassTokens | None" = None, *,
              confidence_exit: ConfidenceExit | None = None,
              depths: tuple[int, ...] | None = None, cache: Variables | None = None) -> list[RowScores]:
        """Gather scores from the packed windows. `question_rows` maps each question back to its
        request, in the order its row occupied in the window, the questions of rows laid as one
        (`laid_pass`) each row's in turn."""
        shape, rows, laid = planned.shape, planned.rows, laid_pass(planned)
        (scores, exits, widths), windows, batch, plan = self._forwarded(
            planned, variables, confidence_exit=confidence_exit, depths=depths, laid=laid, cache=cache)
        logits, exits = _host_logits(scores, plan), None if exits is None else plan.host(exits)
        if counted is not None:
            counted.add(shape, plan.count, () if planned.padding else laid.rows,
                        None if widths is None else np.asarray(widths))
        found: list[RowScores] = [RowScores(np.empty(0))] * len(rows)
        for window, (_, standing) in enumerate(windows):
            owners = np.asarray(batch["question_rows"][window])
            for order, index in enumerate(standing, start=1):
                asked = iter(np.flatnonzero(owners == order))
                for member in laid.members[index]:
                    own = np.fromiter(itertools.islice(asked, len(rows[member].questions)), np.int64)
                    found[member] = RowScores(logits[window, own],
                                              None if exits is None else exits[window, own])
        return found

    def _forwarded(self, planned: PlannedPass[Encoded], variables: Variables | None = None, *,
                   confidence_exit: ConfidenceExit | None = None, depths: tuple[int, ...] | None = None,
                   laid: LaidPass | None = None, cache: Variables | None = None
                   ) -> tuple[_Forward, list[tuple[Batch, tuple[int, ...]]], Batch, RowPlan]:
        """Pack each window once, place it on the weights' mesh and return device outputs together
        with the metadata needed to recover row order: the pass's rows as `laid` (its own, `laid_pass`, where
        None). Spread a gated request's windows across devices. The rows continue the shared part whose
        decode `cache` is given (`DecisionModel.continued_logits`)."""
        from dew.data.packing import placed_windows
        from dew.decision.rows import PackedRows, forked_documents, model_row
        from dew.decision.walking import PackedPass, Window, staged, striped

        shape, options, questions = planned.shape, planned.options, planned.questions
        rows, placed_in, _ = laid_pass(planned) if laid is None else laid
        pack = self.packing(shape, questions)
        if cache is not None:
            # Each question continues the cache, no document of its window, as its row states (`continuing`).
            pack = replace(pack, fields=tuple(dict.fromkeys((*pack.fields, "forked_parents"))))
        documents = [model_row(row, options, self.context_length) for row in rows]
        windows = placed_windows(documents, placed_in, pack)
        if len(windows) > shape.rows:
            raise ValueError(f"{len(rows)} rows pack into {len(windows)} windows of {shape.length} "
                             f"tokens, more than the {shape.rows} the pass holds; a plan says which rows "
                             "a pass holds (`planned`)")
        held = self.variables if variables is None else variables
        plan = RowPlan.over(mesh_of(held), shape.rows)
        if confidence_exit is not None:
            # Each device moves its own rows not yet sure on (`walking.walked`), so a request's are spread.
            windows = striped(windows, plan)
        bounds = self._bounds[shape.length]
        in_context = self.layout.spans_in_context
        # A joint layout's windows hold their real options in as many slots as its bounds allow, as a
        # run's (`DecisionObjective.data`).
        compact = (-(-bounds.options // OPTION_TILE) * OPTION_TILE
                   if self.layout.joint and bounds.options is not None else None)
        widened = replace(bounds, questions=max(bounds.questions, planned.questions or 0))
        read = PackedRows(shape.length, compact, in_context, documents=forked_documents(self.layout, widened))

        def collated(placed: Sequence[Window]) -> tuple[Batch, DecisionInputs]:
            fields = [read.map(window) for window, _ in placed]
            batch = {name: np.stack([window[name] for window in fields]) for name in fields[0]}
            # Held on the host, as a pass's placement reads them (`RowPlan.place`): a pass compiled ahead on
            # devices a process cannot reach (compile-only ones) reads none on them.
            return batch, laid_out(batch, bounds.segments, spans_in_context=in_context,
                                   whole_blocks=whole_blocks_of(self.layout), attention=self.layout.attention,
                                   fork_depth=fork_depth(self.layout), joint_forks=joint(self.layout),
                                   on_host=True)
        batch, inputs = collated(windows)
        padded = RowPlan(None, len(windows), shape.rows, 0, 1).pad(inputs)
        again = None if confidence_exit is None else PackedPass(documents, pack, windows, collated, batch,
                                                                shape.rows, plan, planned.padding)
        # Within a block compiling at once, the pass's shapes placed alone, which its programs lower over: no
        # row reaches a device, so the passes compile ahead on devices a process need not reach (a
        # compile-only node's, `dew.nn.kernels.generation.compile_only_gpus`).
        given = plan.place(staged(plan.pad(padded)))
        forwarded = (self._forward(held, given, confidence_exit=confidence_exit, laid=again, depths=depths)
                     if cache is None else (self._continued(held, cache, given), None, None))
        return forwarded, windows, batch, plan

    @traced_in_its_form
    def _continued(self, variables: Variables, cache: Variables, inputs: DecisionInputs) -> jax.Array:
        """The option logits of questions continuing the shared part `cache` holds
        (`DecisionModel.continued_logits`)."""
        return program(type(self.model).continued_logits, static_argnums=(0,))(self.model, variables, cache,
                                                                              inputs)

    @traced_in_its_form
    def _part_empty(self, variables: Variables, shared: SharedPart, length: int) -> Variables:
        """An empty decode cache of the shapes and placement `_part_cached` leaves of `shared`, computed by no
        call: what a padding pass continues where no process of its pool fills a part."""
        return jax.tree.map(lambda leaf: jnp.zeros(leaf.shape, leaf.dtype, device=leaf.sharding),
                            self._part_shapes(variables, shared, length))

    def _part_shapes(self, variables: Variables, shared: SharedPart, length: int) -> Variables:
        """The shapes and placement of the decode cache `_part_cached` leaves of `shared`, traced, not run."""
        plan, given = self._part_given(variables, shared, length)
        shapes = jax.eval_shape(functools.partial(type(self.model).part_cached, self.model), variables,
                                *given)
        return rows_placed(shapes, plan)

    def _part_cached(self, variables: Variables, shared: SharedPart, length: int) -> Variables:
        """The decode cache rows over `shared` continue, computed in a call of `length` tokens
        (`DecisionModel.part_cached`), a copy a device its passes' windows split over, each row's placed
        with them."""
        plan, given = self._part_given(variables, shared, length)
        cache = program(type(self.model).part_cached, static_argnums=(0,))(self.model, variables, *given)
        return rows_placed(cache, plan)

    def _part_given(self, variables: Variables, shared: SharedPart, length: int) -> tuple[RowPlan, tuple]:
        """The row plan a part's call over `variables` runs on and its inputs, `shared`'s tokens and blocks
        padded to `length` and placed (`_part_cached`)."""
        from dew.decision.walking import staged

        real, plan = len(shared.tokens), RowPlan.over(mesh_of(variables), 1)

        def padded(values: Sequence[int], fill: int) -> np.ndarray:
            return np.asarray([[*values, *[fill] * (length - real)]], np.int32)

        given = (padded(shared.tokens, self.specials.pad), np.arange(length)[None] < real,
                 None if shared.blocks is None else padded(shared.blocks, -1))
        return plan, tuple(plan.place(staged(plan.pad(given))))

    @traced_in_its_form
    def _forward(self, variables: Variables, inputs: DecisionInputs, *, media: ModelInputs | None = None,
                 confidence_exit: ConfidenceExit | None = None, laid: "PackedPass | None" = None,
                 depths: tuple[int, ...] | None = None) -> _Forward:
        """Score a prepared pass through the compile point. A fixed gate reports its own exits, a
        confidence exit stops on the served answer, and fixed depths share each prefix."""
        from dew.decision.walking import walked, walks_in_pieces

        model = self.model
        backbone = model.backbone
        loop = backbone.loop if isinstance(backbone, Looped) else None
        blocks = None if loop is None else loop.blocks
        if confidence_exit is not None and (not walks_in_pieces(model) or blocks is not None):
            # One rule stops a call's passes: an exit threshold's gate is a rule of its own; and a row stops
            # at a pass of one block, which a loop of several holds none of alone.
            raise ValueError(f"a confidence exit stops a looped backbone's passes by pieces of one block, "
                             f"every pass run (`WalksInPieces`): a {type(model.backbone).__name__} runs its "
                             f"loop whole, or holds an exit threshold (its gate's own stop), several blocks, "
                             f"a shared cache or another sampler")
        if model.reports_exits:
            reported = program(type(model).exit_logits, static_argnums=(0,))
            return *reported(model, variables, inputs, media=media), None
        if walks_in_pieces(model):
            return walked(self, variables, inputs, media, confidence_exit, laid, depths)
        logits = program(type(model).logits, static_argnums=(0,))(model, variables, inputs, media=media)
        return logits, None, None

    def _plan_holding(self, mesh: jax.sharding.Mesh | None, length: int, count: int) -> RowPlan | None:
        """The smallest declared plan of `length` that holds `count` windows globally, if one fits."""
        plans = (RowPlan.over(mesh, shape.rows) for shape in self.pass_shapes if shape.length == length)
        return next((plan for plan in plans if plan.global_rows >= count), None)

    def tournament(self, state: JSON, questions: Mapping[str, Question], *,
                   rounds: Knockout | Finalists = LAYA_ROUNDS) -> dict[str, Answer]:
        """Return answers in which every choice of more options than one pass reads is decided in rounds,
        by `rounds`' rule: Laya's knock-out (`Knockout`) or a released engine's finalists (`Finalists`).

        Each question plays its own rounds: one whose finalists fit a pass is not split again while the
        others play on, and waits for the final with its finalists unchanged.
        """
        if isinstance(rounds, Finalists):
            return self._finalists(state, questions, rounds)
        group = rounds.group
        remaining = {name: list(question.options) for name, question in questions.items()
                     if isinstance(question, Choice) and len(question.options) > group}
        while playing := {name: options for name, options in remaining.items() if len(options) > group}:
            played = {}
            for name, options in playing.items():
                parts = -(-len(options) // group)
                for piece in range(parts):
                    chosen = options[piece * len(options) // parts:(piece + 1) * len(options) // parts]
                    played[f"{name}/{piece}"] = _restricted(questions[name], chosen)
            answers = self._played(state, played, questions)
            remaining |= {name: [_choice(answers[key]) for key in played if key.rsplit("/", 1)[0] == name]
                          for name in playing}
        final = {name: _restricted(question, remaining[name]) if name in remaining else question
                 for name, question in questions.items()}
        return self(state, final, request=questions)

    def _played(self, state: JSON, played: Mapping[str, Question], request: Mapping[str, Question]
                ) -> dict[str, Answer]:
        """A round's answers, each group `played` under its key (`<name>/<group>`) asked as its question
        `<name>` of the whole `request`, its row summarizing that request with it current
        (`RequestSummary`), every group scored in one call."""
        names = {key: key.rsplit("/", 1)[0] for key in played}
        # The state's tokens encoded once for every group's row (`Layout.state`).
        tokens = self.layout.state(self.tokenizer, self.specials, state)
        laid = [self.request_rows(state, {names[key]: question}, request=request, tokens=tokens)
                for key, question in played.items()]
        answered = self._answered(laid, [{names[key]: question} for key, question in played.items()])
        return {key: answers[names[key]] for key, (answers, _) in zip(played, answered, strict=True)}

    def _finalists(self, state: JSON, questions: Mapping[str, Question], rounds: Finalists
                   ) -> dict[str, Answer]:
        """`tournament` by a released engine's rule (`Finalists`): one round of groups, each group's `keep`
        best its finalists, the `final` best of them by that round where more qualify, then the final, and
        every option's probability in the answer, the knocked-out ones sharing `residual`."""
        wide = {name: _near_equal(list(question.options), rounds.group)
                for name, question in questions.items()
                if isinstance(question, Choice) and len(question.options) > rounds.final}
        played = {f"{name}/{part}": _restricted(questions[name], chosen)
                  for name, groups in wide.items() for part, chosen in enumerate(groups)}
        answers = self._played(state, played, questions) if played else {}
        first: dict[str, dict[str, float]] = {name: {} for name in wide}
        finalists: dict[str, list[str]] = {}
        for name, groups in wide.items():
            kept = []
            for piece in range(len(groups)):
                answer = answers[f"{name}/{piece}"]
                assert isinstance(answer, ChoiceAnswer)
                seen = dict(zip(answer.options, map(float, answer.probabilities), strict=True))
                first[name] |= seen
                # The best of the group, a tie to the earlier option (a stable sort, as the engine's).
                kept += sorted(answer.options, key=lambda option: -seen[option])[:rounds.keep]
            if len(kept) > rounds.final:
                kept = sorted(kept, key=lambda option: -first[name][option])[:rounds.final]
            finalists[name] = kept
        final = self(state, {name: _restricted(question, finalists[name]) if name in finalists else question
                             for name, question in questions.items()}, request=questions)
        for name in finalists:
            question, answer = questions[name], final[name]
            assert isinstance(answer, ChoiceAnswer)
            combined = _knocked_out(dict(zip(answer.options, answer.probabilities, strict=True)),
                                    first[name], rounds.residual)
            # Every option in the engine's order, the finalists as the final round holds them first, so
            # equal answers resolve as its `choice_answer` resolves them; abstaining as the whole question.
            spread = np.asarray(list(combined.values()), np.float64)
            final[name] = ChoiceAnswer(tuple(combined), spread, self.confidence(question, spread),
                                       abstained=self.calibration.abstains(question, spread))
        return final

    def calibrated(self, held_out: Iterable[Example | Mapping[str, object]] | Reader, *,
                   binning: bool = False, target_error: float | None = None,
                   type_minimum: int = TYPE_MINIMUM, bucket_minimum: int = BUCKET_MINIMUM) -> Self:
        """Return this task with temperatures fitted to held-out answers.

        If asked, it also fits a binning map and abstention thresholds that keep the
        error of the accepted answers at `target_error`, as `Calibration`'s parts fit
        them. `held_out` is labelled examples, or a validation reader of decision rows already laid
        out (``dew.data.compile.held(chain, objective=objective.data())``). The
        minimum counts are Laya's: a type's temperature needs `type_minimum` answers
        and a bucket's `bucket_minimum`.
        """
        scored = self._scored(held_out if callable(held_out) else self._held(held_out, self._mesh))
        if not scored:
            raise ValueError("calibration needs examples with answers")
        temperatures = Temperatures.fit(scored, type_minimum=type_minimum, bucket_minimum=bucket_minimum)
        binned = Binning.fit(scored, temperatures) if binning else None
        abstention = (None if target_error is None
                      else Abstention.fit(scored, temperatures, binned, target_error=target_error))
        return replace(self, calibration=Calibration(temperatures, binned, abstention))

    def score(self, examples: Iterable[Example | Mapping[str, object]],
              metrics: Sequence[Metric] = ()) -> dict[str, float]:
        """Return `metrics` over the questions answered for `examples`, through this task's temperatures.

        This is a run's validation pass (`Evaluation.run`) over those questions,
        each probability divided by its temperature; a binning map or abstention
        thresholds are not applied. The default metrics are Accuracy, ECE, AURC
        and the log loss. The pass agrees its result across a process pool, so
        there every process calls it. It scores on the mesh the task's weights are
        placed on, its rows split over the mesh's row axes as a run's validation
        splits them, or on one local device for weights placed on none.
        """
        from dew.decision.scoring import default_metrics
        from dew.training.evaluation import Evaluation

        chosen = list(metrics) or default_metrics()
        # Scored under the numerics the task answers under (`traced`), as its calls are.
        with self.traced():
            evaluation = Evaluation.run(self._scoring, self.variables, self._held(examples, self._mesh),
                                        key=0, metrics=chosen, mesh=self._mesh)
        return {metric.name: evaluation.scores[f"val/{metric.name}"] for metric in chosen}

    @property
    def _mesh(self) -> "Mesh":
        """The mesh the task's weights are placed on, or one local device for weights placed on none."""
        from dew.distributed.placement import MeshSpec

        placed = mesh_of(self.variables)
        return MeshSpec().build(jax.local_devices()[:1]) if placed is None else placed

    def _held(self, examples: Iterable[Example | Mapping[str, object]], mesh: "Mesh") -> Reader:
        """`examples` as a validation reader of this task's rows, laid out as
        its objective evaluates them. A batch is one pass within the budget, as
        `batch` packs its rows, rounded to a multiple of the rows `mesh` splits a
        batch over, so every batch divides; a short last batch is filled as a
        run's validation fills it (`VALID_ROWS`)."""
        from dew.data import Memory
        from dew.data.compile import validation
        from dew.decision.data import decisions

        shards = math.prod(mesh.shape[axis] for axis in batch_axes(mesh))
        rows = max(1, min(self.budget.rows, self.budget.tokens // self.layout.max_len))
        rows = -(-rows // shards) * shards
        rows_of = [{"example": row} if isinstance(row, Example) else row for row in examples]
        held = decisions(Memory(rows_of))
        return validation(held, batch=rows, objective=self._scoring.data(), read="memory")

    @functools.cached_property
    def _scoring(self) -> "DecisionObjective":
        """The objective `score` evaluates through, one for the task, so a
        later call runs the forward the first compiled (`Objective.program`)."""
        from dew.decision.objective import DecisionObjective

        return DecisionObjective(self, temperatures=self.calibration.temperatures)

    def calibration_programs(self, reader: Reader) -> None:
        """Collect the same logits as calibration, on its reader's full padded batch shape."""
        from dew.distributed.batches import split_fields

        source = reader(DataPartition())
        try:
            batch = next(source, None)
            if batch is not None:
                inputs = jax.eval_shape(self._scoring._laid_out, split_fields(batch)[0])
                self._forward(self.variables, inputs)
        finally:
            closed(source)

    def _scored(self, reader: Reader) -> list[Scored]:
        """Each answered question of `reader`'s rows, with its raw logits and its
        gold distribution in the order the row shows its options."""
        scored = []
        for batch in reader(DataPartition()):
            inputs = self._scoring._laid_out(batch)
            logits = np.asarray(self._forward(self.variables, inputs)[0])
            answered = (np.asarray(batch["scored"])
                        & (np.asarray(Objective.row_weights(batch, len(logits))) > 0)[:, None])
            for row, slot in zip(*np.nonzero(answered), strict=True):
                count = int(np.sum(batch["options"][row, slot]))
                scored.append(Scored(KINDS[int(batch["kinds"][row, slot])].kind, logits[row, slot, :count],
                                     np.asarray(batch["targets"][row, slot, :count], np.float64)))
        return scored

    def gated(self, min_confidence: float | Mapping[str, float]) -> Self:
        """Return this task abstaining below `min_confidence`.

        `min_confidence` is one threshold for every answer, or one per calibration
        bucket (`bucket`), with the other buckets ungated. An answer abstains when
        its calibrated (and binned) top probability is below its threshold, as with
        Laya's `min_confidence`.
        """
        abstention = (Abstention(dict(min_confidence)) if isinstance(min_confidence, Mapping)
                      else Abstention(default=float(min_confidence)))
        return replace(self, calibration=replace(self.calibration, abstention=abstention))

    @overload
    def systemone(self, request: Mapping[str, object], *, details: bool = False,
                  strict: bool = False, whole: bool = False) -> dict[str, JSON]: ...

    @overload
    def systemone(self, request: Sequence[Mapping[str, object]], *, details: bool = False,
                  strict: bool = False, whole: bool = False) -> list[dict[str, JSON] | ValueError]: ...

    def systemone(self, request, *, details=False, strict=False, whole=False):
        """Answer a Jev request body with a Jev response body, or a list of bodies with a list of
        responses, in order.

        A list's bodies are answered as each would be alone, their rows scored
        together within the budget (`batch`); a body the task refuses alone, under
        the same mode, takes that refusal, the ValueError a lone body raises, in its
        place, and the others are answered all the same.

        The request holds `state` and `questions` in Jev's wire format, and
        optionally `model`, which this task ignores. The response holds `model` (this
        task's name), one answer per question, and `usage`. A Noul's answer is
        `noul`; a Choice's is `choice`, `probabilities` and `confidence`; a Score's is
        `score`, `legend`, `probabilities` and `confidence`. Numbers are rounded to
        four places. With `details`, a Noul also reports its confidence, an answer
        reports whether it abstained when the calibration gates, and `usage` reports
        how much of the state it kept.

        Beyond Jev's fields a request may carry `images`: a list of
        images, each a PIL image, encoded image bytes, or a base64 string, bare or as
        a `data:` URL; and a score of more than ten levels, as many as the layout
        letters, or keyed by numeric level. `strict` answers as Jev's own endpoint
        does: the request's extension fields are dropped, a score Jev refuses (its
        criteria not a list of 1 to 10 levels, `JEV_SCORE_LEVELS`) is refused, and
        the response holds Jev's fields alone.
        Otherwise a task whose labels are read at an answer cue (a readout of
        labels that pools no spans) over a looped backbone under an exit
        threshold (`Loop.exit_threshold`) adds each answer's `exit_pass`, the
        1-based pass whose state its cue took, with or without `details`.

        With `whole`, a request that the layout could answer only by cutting its
        state, instructions or options is refused instead, naming the maximum
        context length, and one whose context its cross-attention reads only cut
        (past `context_length`) naming that, as a benchmark that forbids
        truncation requires (Decision Index counts such a refusal as unsupported).
        Without it, a longer context keeps its first tokens, and the response
        states its whole and kept tokens (`usage.context_tokens`,
        `usage.context_kept`).
        """
        if isinstance(request, Mapping):
            [answered] = self._systemone([request], details=details, strict=strict, whole=whole)
            if isinstance(answered, ValueError):
                raise answered
            return answered
        return self._systemone(list(request), details=details, strict=strict, whole=whole)

    def _systemone(self, requests: Sequence[Mapping[str, object]], *, details: bool, strict: bool,
                   whole: bool) -> list[dict[str, JSON] | ValueError]:
        """`systemone` over a list of bodies, served as a server serves them (`scoring`,
        `dew.inference.scoring.ScoringServer`): each body admitted on its own, so a refusal is its
        body's alone, and the admitted ones' rows scored together, a pass at a time."""
        # A call's server compiles the passes it runs as it runs them, not every shape up front.
        server = scoring.ScoringServer(*self.scoring(details=details, strict=strict, whole=whole))
        answered: dict[int, dict[str, JSON] | ValueError] = {}
        futures = {}
        for index, request in enumerate(requests):
            try:
                futures[index] = server.submit(request)
            except ValueError as refused:
                answered[index] = refused
        server.run()
        answered.update({index: future.result() for index, future in futures.items()})
        return [answered[index] for index in range(len(requests))]

    def scoring(self, *, details: bool = False, strict: bool = False, whole: bool = False,
                confidence_exit: ConfidenceExit | None = None, depths: Sequence[int] | None = None,
                kept_parts: int | None = None) -> tuple["WireScoring", Variables]:
        """This task as a scoring task of Jev request bodies (`dew.inference.scoring.Scoring`),
        answering each as `systemone` does with these options, and the weights it scores with. The
        scoring task holds none of them: a server holds them resident and hands them to each pass,
        and swaps both whole on a reload (`ScoringServer.reload`), so an answer always pairs this
        task's calibration with the weights it was fitted to. Over a looped backbone `confidence_exit`
        stops each row's passes on its own answers (`ConfidenceExit`), each answer outside strict Jev
        reporting the pass it was read at (`exit_pass`), and the server's metrics the rows each later pass
        ran (`PassTokens`).

        With `depths=(1, 2, 4)` each request gets three complete responses keyed by "1", "2" and "4".
        The backbone runs four passes in all. Each requested depth reads the head and any layers after
        the repeated block. Depths must increase, and the loop must share its earlier passes with
        shorter walks. Choose fixed depths or a confidence exit.

        With `kept_parts`, the server keeps the backbone's decode cache after that many shared parts (a
        request's state and what its rows write before a question, `SegmentLayout.shared_state`), the least
        lately read giving way, so a request over a state it holds runs its questions alone (`KeptParts`): for
        requests that ask one state again, one at a time. A pass then answers the waiting requests over one
        part, where a server keeping none answers many states a pass, each computed once a pass. A kept part
        takes a row of the decode cache as wide as the layout's window. It takes no confidence exit or depths,
        whose walks hold no cache.

        `ScoringServer.compile_waiting` warms the passes of a known workload, including its images."""
        if strict and details:
            raise ValueError("strict answers hold Jev's fields alone, so they carry no details")
        reads = None if depths is None else tuple(depths)
        if reads is not None:
            from dew.decision.walking import walks_in_pieces

            backbone = self.model.backbone
            loop = backbone.loop if isinstance(backbone, Looped) else None
            if (confidence_exit is not None or loop is None or not loop.counted_per_call
                    or not walks_in_pieces(self.model)):
                raise ValueError("depths require a prefix-sharing loop without a confidence exit")
            if (not reads or any(type(depth) is not int or not 1 <= depth <= loop.steps for depth in reads)
                    or any(a >= b for a, b in itertools.pairwise(reads))):
                raise ValueError(f"depths must increase from 1 through {loop.steps}, got {reads}")
        kept = None
        if kept_parts is not None:
            if confidence_exit is not None or reads is not None:
                raise ValueError("a server keeping shared parts runs a loop's every pass over their caches; "
                                 "give kept_parts without a confidence exit or depths")
            kept = KeptParts.of(self._weightless, kept_parts, mesh_of(self.variables))
        return WireScoring(self._weightless, details=details, strict=strict, whole=whole,
                           confidence_exit=confidence_exit, depths=reads, kept=kept), self.variables

    def _read_wire(self, request: Mapping[str, object], *, strict: bool
                   ) -> tuple[JSON, dict[str, Question], list[Image.Image], JSON | None]:
        """A Jev body's state, questions, images and context (neither where `strict`), refused with a
        ValueError where Jev would refuse it."""
        unknown = set(request) - {"state", "questions", "model", *EXTENSIONS}
        if unknown:
            raise ValueError(f"a request holds state, questions and model, not {sorted(unknown)}")
        if "state" not in request:
            raise ValueError("a request needs a state")
        wires = record(request.get("questions"), "questions")
        questions = {name: Question.from_wire(record(wire, f"questions.{name}"))
                     for name, wire in wires.items()}
        if not questions:
            raise ValueError("a request needs at least one question")
        if strict:
            _jev_scores(wires, questions)
        state = json_value(request["state"], "state")
        context = None if strict or "context" not in request else json_value(request["context"], "context")
        return state, questions, [] if strict else decoded_images(request.get("images")), context

    def _wire_response(self, questions: Mapping[str, Question], answers: Mapping[str, Answer], usage: Usage,
                       *, details: bool, exits: Mapping[str, int] | None = None) -> dict[str, JSON]:
        """A Jev response body of a request's answers and usage, each answer with its question's exit pass
        where `exits` holds one (`RowScores.exit_passes`, row 11714)."""
        exits = exits or {}
        gated = self.calibration.abstention is not None
        reported: dict[str, JSON] = {"input_tokens": usage.input_tokens, "output_tokens": 0}
        if usage.context_tokens:
            # Every caller whose context its rows cut is told so in its own answer, details or not.
            reported.update(context_tokens=usage.context_tokens, context_kept=usage.context_kept)
        if details:
            reported.update(state_tokens=usage.state_tokens, state_kept=usage.state_kept,
                            truncated=usage.truncated,
                            cut={kind: {"rows": rows, "removed": removed, "unit": cut_unit(kind)}
                                 for kind, (rows, removed) in usage.cut.items()})
        return {"model": self.name,
                "answers": {name: _wire(questions[name], answer, details=details, gated=gated,
                                        exit_pass=exits.get(name))
                            for name, answer in answers.items()},
                "usage": reported}


def _jev_scores(wires: Mapping[str, object], questions: Mapping[str, Question]) -> None:
    """Refuse a score Jev's API refuses, read off its request as written (`JEV_SCORE_LEVELS`): criteria
    that are not a list (an object keyed by level, which Dew reads), or of other than 1 to 10 levels."""
    least, most = JEV_SCORE_LEVELS
    for name, question in questions.items():
        criteria = record(wires[name], f"questions.{name}").get("criteria")
        listed = isinstance(criteria, list) and least <= len(criteria) <= most
        if isinstance(question, Score) and not listed:
            raise ValueError(f"Jev's API takes a score's criteria as a list of {least} to {most} levels, and "
                             f"question {name!r} holds other")


EXTENSIONS = ("images", "context")
"""The request fields `Decide.systemone` reads beyond Jev's, which `strict` drops."""


@dataclass(frozen=True)
class _Admitted:
    """A Jev body as `WireScoring` admitted it: its questions and its rows, laid out by the task."""

    questions: dict[str, Question]
    rows: tuple[Encoded, ...]


@dataclass(frozen=True)
class _Row:
    """One row of an admitted body, a pass's unit: its layout, and its images where it holds any."""

    encoded: Encoded
    media: Images | None = None


class _WirePlan:
    """Keep text packing and one-window-per-image placement separate."""

    def __init__(self, decide: Decide, *, joins: bool = True):
        self.decide = decide
        self.text = decide.planned(joins=joins)
        self.seen: list[_Row] = []

    def add(self, row: _Row) -> bool:
        if row.media is None:
            return not self.seen and self.text.add(row.encoded)
        if self.text.rows:
            return False
        first = self.seen[0] if self.seen else row
        assert first.media is not None
        length = len(first.encoded.tokens)
        most = max((shape.rows for shape in self.decide.pass_shapes if shape.length >= length), default=1)
        if (len(row.encoded.tokens) != length or not first.media.alike(row.media)
                or len(self.seen) >= most):
            return False
        self.seen.append(row)
        return True

    @property
    def holds(self) -> bool:
        """Whether it holds a row."""
        return bool(self.text.rows or self.seen)

    def taken(self) -> int:
        """Its text rows as their plan runs them now (`PassPlan.taken`), or its rows of images, all."""
        return self.text.taken() if self.text.rows else len(self.seen)

    def final(self, rows: Sequence["_Row"]) -> PlannedPass["_Row"]:
        """The pass a server runs of the rows it took (`taken`), placed once (`PlannedPass`): its text rows
        as their plan placed them (`PassPlan.final`), or its rows of images a row a window, as long as each
        other, their question and option slots their widest (`Decide._seen_pass`)."""
        if self.text.rows:
            return self.text.final([row.encoded for row in rows]).over(rows)
        questions = max(len(row.encoded.questions) for row in rows)
        options = max(len(laid.options) for row in rows for laid in row.encoded.questions)
        shape = PassShape(len(rows[0].encoded.tokens), len(rows), questions, options)
        alone = tuple(range(len(rows)))
        return PlannedPass(tuple(rows), shape, options, None, alone, alone)


class _ContinuedPlan:
    """A pass of a server keeping shared parts (`KeptParts`): the waiting rows over the first one's part,
    while that part and their questions' own parts hold in the layout's window, those own parts in the
    one window its call runs. A row that shares none, or holds images, runs as a server keeping none runs
    it (`_WirePlan`)."""

    def __init__(self, kept: KeptParts, whole: _WirePlan):
        # Rows continuing a part read it from the cache, none joined over another (row 19902: a question's own
        # document read as a second shared part).
        self.own = kept.decide.planned(joins=False)
        self.whole = whole
        self.shared: SharedPart | None = None
        self.room = kept.decide.layout.max_len

    def add(self, row: _Row) -> bool:
        shared = None if row.media is not None else shared_part(row.encoded)
        if shared is None or self.whole.holds:
            return self.shared is None and shared is None and self.whole.add(row)
        own = continuing(row.encoded)
        room = self.room - (len(shared.tokens) if self.shared is None else 0) - len(own.tokens)
        if (self.shared is not None and shared != self.shared) or room < 0 or not self.own.add(own):
            return False
        self.shared, self.room = shared, room
        return True

    def taken(self) -> int:
        """Its rows over the part, every one, or as many as a server keeping none runs."""
        return self.whole.taken() if self.shared is None else len(self.own.rows)

    def final(self, rows: Sequence[_Row]) -> PlannedPass[_Row]:
        """The pass of `rows`, in the windows their own parts take, or as a server keeping none runs them."""
        return (self.whole.final(rows) if self.shared is None else
                self.own.final(self.own.rows[:len(rows)]).over(rows))


@dataclass(frozen=True)
class _DecideScoring[RequestT, PayloadT, AnswerT](
        scoring.Scoring[RequestT, _Row, PayloadT, RowScores, AnswerT]):
    """One pass planner for typed and wire requests. The server holds the weights."""

    decide: Decide
    passes: PassTokens = field(default_factory=PassTokens, compare=False)
    """The tokens each pass shape's text passes computed and their rows held (`PassTokens.metrics`)."""
    confidence_exit: ConfidenceExit | None = None
    """Where given, every pass stops each row's passes on its own answers (`Decide.scoring`)."""
    depths: tuple[int, ...] | None = None
    kept: KeptParts | None = field(default=None, compare=False)
    """Where given, the shared parts it keeps, each pass's questions continuing one (`Decide.scoring`)."""
    _widths: dict = field(default_factory=dict, compare=False, repr=False)
    _tokens: dict = field(default_factory=dict, compare=False, repr=False)
    """The tokens a pass on each mesh holds room for, where a pass was sized to them (`_admitted`)."""

    @property
    def model(self) -> DecisionModel:
        """The decision's model, whose weights every pass reads (`ModelScoring.model`)."""
        return self.decide.model

    def metrics(self) -> dict[str, float]:
        """Its passes' share of their tokens its rows held (`PassTokens.metrics`) and how often a part it
        keeps was read (`KeptParts.metrics`), as its server reports it (`dew.inference.scoring.Metered`)."""
        return {**self.passes.metrics(), **({} if self.kept is None else self.kept.metrics())}

    def planned(self) -> "_WirePlan | _ContinuedPlan":
        whole = _WirePlan(self.decide, joins=self.confidence_exit is None)
        return whole if self.kept is None else _ContinuedPlan(self.kept, whole)

    def _within(self, rows: Sequence[_Row]) -> tuple[_Row, ...]:
        """`rows`, each of which a pass within the budget holds (`Decide.pass_shapes`); one longer is refused
        as its request is admitted, its images' row held to the budget's tokens alone."""
        longest = self.decide.pass_shapes[-1].length
        for row in rows:
            most = longest if row.media is None else self.decide.budget.tokens
            if len(row.encoded.tokens) > most:
                raise Refused("unfit", f"a row of {len(row.encoded.tokens)} tokens is past the {most} one "
                                       f"pass holds (Budget.tokens={self.decide.budget.tokens})")
        return tuple(rows)

    def enters(self, rows: Sequence[_Row], *, called: bool) -> JSON:
        """What a pool's processes run beside a pass of `rows` (`dew.inference.scoring.PooledScoring`): its
        images' program, their fields' shapes among it, or its text windows'. A server keeping parts fits
        text of any shape, or no row, to its pool's one (`KeptParts.pooled`)."""
        planned = self._placed(rows) if rows else None
        if planned is not None and (media := planned.rows[0].media) is not None:
            return ["images", *astuple(planned.shape),
                    [[name, *array.shape] for each in (media.aligned, media.fields)
                     for name, array in sorted(each.items())]]
        if self.kept is not None:
            return "text over kept parts"
        return None if planned is None else ["text", *astuple(planned.program())]

    def forward(self, variables: Variables, rows: Sequence[_Row]) -> list[RowScores]:
        # None beside a pool's pass this process has no row for (`enters`), which it pads.
        planned = self._placed(rows) if rows else None
        if planned is not None and planned.rows[0].media is not None:
            return self.decide._seen_pass(planned, variables, counted=self.passes,
                                          confidence_exit=self.confidence_exit, depths=self.depths)
        if self.kept is None:
            assert planned is not None, "a pass of no row runs beside a pool's over kept parts alone"
            return self._whole(variables, self._encoded(planned))
        # Every process continues its own part's cache at the pool's shape, or, where its rows continue none
        # beside a pool's that do, pads that pass; the rows over no part run whole, as a server keeping none
        # runs them, at the shape every process's pass takes, rows over a part padding it, their answers the
        # continuation's (`KeptParts.pooled`, rows 19931, 19939).
        # The pool's widths follow a warm-up compiling behind (`_pool_warmed`), which settles some.
        scoring.before_admission()
        shared, pool = self._pooled(self.kept, self.kept.weighed(variables), planned)
        scores: list[RowScores] = []
        if pool.continuation is not None:
            assert pool.fill is not None
            cache = self.kept.read(variables, shared, pool.fill, counted=self.passes)
            scores = self.kept.decide._pass(pool.continuation, variables, counted=self.passes, cache=cache)
        if pool.whole is not None:
            found = self._whole(variables, pool.whole)
            scores = scores if shared is not None else found
        return [] if planned is None else scores

    def _pooled(self, kept: KeptParts, held: Collection[SharedPart], planned: PlannedPass[_Row] | None
                ) -> tuple[SharedPart | None, PooledPass]:
        """The part `planned`'s rows are over and the pass its pool takes beside it (`KeptParts.pooled`), the
        parts `held`; None pads it, a pass its peers have rows for and this process none."""
        shared = over = encoded = None
        if planned is not None:
            shared, encoded = shared_part(planned.rows[0].encoded), self._encoded(planned)
            over = self._continuing(planned, shared)
        return shared, kept.pooled(held, shared, over, encoded, self.decide,
                                   joins=self.confidence_exit is None)

    @staticmethod
    def _encoded(planned: PlannedPass[_Row]) -> PlannedPass[Encoded]:
        """`planned`'s rows whole, as laid out (`_Row.encoded`)."""
        return planned.over([row.encoded for row in planned.rows])

    @staticmethod
    def _continuing(planned: PlannedPass[_Row], shared: SharedPart | None) -> PlannedPass[Encoded] | None:
        """`planned`'s rows continuing `shared`, the part its first row is over; None where it is over
        none."""
        return None if shared is None else planned.over([continuing(row.encoded) for row in planned.rows])

    def _whole(self, variables: Variables, text: PlannedPass[Encoded]) -> list[RowScores]:
        """`text` run whole, in the parts its admitted width takes (`_admitted`), its rows' scores in
        order."""
        (width,), _ = self._admitted(variables, [text])
        found = {}
        for indices, windows in text.parts(width):
            part = self.decide._pass(windows, variables, counted=self.passes,
                                     confidence_exit=self.confidence_exit, depths=self.depths)
            if indices:
                found.update(zip(indices, part, strict=True))
        return [found[i] for i in range(len(text))]

    def _admitted(self, variables: Variables, texts: Sequence[PlannedPass[Encoded]]
                  ) -> tuple[list[int], Collection[PassShape]]:
        """Measure the queue's distinct programs together, keeping the plan's question and option widths. A
        pass short of room holds the windows its compile's memory reads room for (`admitted_shares`), each
        pass on its mesh then at most their tokens as its devices run them (whole device batches, `RowPlan`),
        a width above them admitted again; a pass whose compile alone was refused, a smaller declared one, or
        half its device batches where the budget declares none."""
        from dew._devices import is_gpu, stated_share
        from dew.decision.walking import admitted_shares

        weights_mesh = mesh = mesh_of(variables)
        if mesh is None:
            local = next((leaf.device for leaf in jax.tree.leaves(variables) if isinstance(leaf, jax.Array)),
                         None)
            if isinstance(local, jax.Device):
                mesh = jax.sharding.Mesh(np.asarray([local]), ("data",))
        if mesh is None or not any(
                is_gpu(d.platform) or stated_share(d) is not None for d in mesh.local_devices):
            return [text.shape.rows for text in texts], ()
        keys = [(mesh, text.program()) for text in texts]
        least = RowPlan.over(weights_mesh, 1).count

        def held(rows: int, length: int) -> int:
            return RowPlan.over(weights_mesh, rows).count * length

        def kept(key, width: int) -> bool:
            # A width settled above its mesh's cap, but a pass of one device batch, is admitted again.
            room = self._tokens.get(mesh)
            return room is None or width <= least or held(width, key[1].length) <= room

        scoring.before_admission()  # Past the pool's warm-up joined, every process reads its widths alike.
        # Each width read once: another thread's admission overwrites one, never takes one out.
        chosen = {key: width for key in keys
                  if (width := self._widths.get(key)) is not None and kept(key, width)}
        if len(chosen) == len(set(keys)):
            return [chosen[key] for key in keys], ()
        warmed = set()
        given = dict(zip(keys, texts, strict=True))
        pending = {key: text for key, text in given.items() if key not in chosen}
        while pending:
            room = self._tokens.get(mesh)
            pending = {key: text if room is None or text.shape.rows <= least
                       or held(text.shape.rows, text.shape.length) <= room
                       else next(text.parts(max(room // text.shape.length // least * least, least)))[1]
                       for key, text in pending.items()}
            attempts = [functools.partial(self.decide._forwarded, text, variables,
                                          confidence_exit=self.confidence_exit, depths=self.depths)
                        for text in pending.values()]
            with contextlib.nullcontext() if weights_mesh is None else jax.set_mesh(weights_mesh):
                shares = admitted_shares(mesh, attempts)
            for (key, text), share in zip(list(pending.items()), shares, strict=True):
                shape = text.shape
                if share is not None and share >= 1:
                    warmed.add(text.program())
                    chosen[key] = shape.rows
                    del pending[key]
                    continue
                # Sized over the windows its devices run (`RowPlan`), fewer each time, its least tried.
                count = RowPlan.over(weights_mesh, shape.rows).count
                if count <= least:
                    raise MemoryError(f"a scoring pass of one window of {shape.length} tokens needs more "
                                      "memory than its devices hold"
                                      + ("" if share is None else f", room for {share:.0%} of it"))
                if share is not None:
                    rows = min(max(math.floor(count * share) // least * least, least), count - least)
                    room = held(rows, shape.length)
                    self._tokens[mesh] = room = min(self._tokens.get(mesh, room), room)
                    _log.warning("a scoring pass of %d windows of %d tokens is past its devices' memory: it "
                                 "holds %d, each pass %d tokens", shape.rows, shape.length, rows, room)
                else:
                    rows = max((s.rows for s in self.decide.pass_shapes if s.length == shape.length
                                and RowPlan.over(weights_mesh, s.rows).count < count),
                               default=max(count // 2 // least * least, least))
                pending[key] = next(text.parts(rows))[1]
            # Past every result its admission read, a width settled above the cap is admitted again (`kept`).
            for key in [key for key, width in chosen.items() if not kept(key, width)]:
                warmed.discard(given[key].program(width=chosen.pop(key)))
                pending[key] = given[key]
        self._widths.update(chosen)
        return [chosen[key] for key in keys], warmed

    def _placed(self, rows: Sequence[_Row]) -> PlannedPass[_Row]:
        """`rows` as a pass placed once: as a server's plan placed them (`_WirePlan.final`), or placed
        here, for a caller handing rows of its own."""
        if isinstance(rows, PlannedPass):
            return rows
        plan = self.planned()
        if not all(plan.add(row) for row in rows):
            raise ValueError(f"{len(rows)} rows are not one pass of this task's; a plan says which rows a "
                             "pass holds (`planned`)")
        return plan.final(rows)

    def compile(self, variables: Variables) -> tuple[PassShape, ...]:
        if self.kept is not None:
            return self.kept.compiled(variables)
        return self._warm(variables, self.decide._probes(), ())

    def compile_passes(self, variables: Variables, passes: Sequence[Sequence[_Row]]) -> tuple[PassShape, ...]:
        placed = list(map(self._placed, passes))
        images = [planned for planned in placed if planned.rows[0].media is not None]
        texts = [planned for planned in placed if planned.rows[0].media is None]
        if self.kept is None:
            return self._warm(variables, [self._encoded(planned) for planned in texts], images)
        return (*self._pool_warmed(variables, texts), *(self._warm(variables, [], images) if images else ()))

    def _pool_warmed(self, variables: Variables, texts: Sequence[PlannedPass[_Row]]) -> tuple[PassShape, ...]:
        """Compile the programs a pool keeping parts runs for `texts`, each process's passes in turn as its
        live passes take them (`KeptParts.pooled`, row 19939): the parts each fill computes at the pool's
        length beside the parts its earlier passes leave held (`KeptParts.hold`), the continuations and
        whole passes at the pool's shapes, a process of fewer passes padding the rest (`KeptParts.agreed`'s
        None)."""
        kept = self.kept
        assert kept is not None
        held = kept.accounted(variables)
        count = max(passes for (passes,) in kept.votes([len(texts)]))
        continued: list[Continued] = []
        whole: list[PlannedPass[Encoded]] = []
        for index in range(count):
            shared, pool = self._pooled(kept, held, texts[index] if index < len(texts) else None)
            if pool.continuation is not None:
                assert pool.fill is not None
                continued.append((shared, pool.fill, pool.continuation))
                if shared is not None:
                    kept.hold(held, shared, None)
            if pool.whole is not None:
                whole.append(pool.whole)
        ahead = kept.warmed(variables, continued) if continued else ()
        return (*ahead, *(self._warm(variables, whole, ()) if whole else ()))

    def _warm(self, variables, texts, images):
        widths, warmed = self._admitted(variables, texts)
        planned = [next(text.parts(width))[1] for text, width in zip(texts, widths, strict=True)
                   if not warmed or text.program(width=width) not in warmed]
        return self.decide._compiled(variables, planned, self.confidence_exit, images=images,
                                     depths=self.depths, warmed=warmed)


@dataclass(frozen=True)
class RowScoring(_DecideScoring[_Row, None, np.ndarray]):
    """A `Decide` task's laid-out rows as a scoring task (`dew.inference.scoring.Scoring`): each request one
    row (`Decide._encoded`, with its images where it holds any, `Decide._shown`), answered by its raw
    `[Q, K]` logits, the passes a server of Jev bodies runs (`Decide.logits`, `Decide._rows_scored`)."""

    def admit(self, request: _Row) -> scoring.ScoringRequest[_Row, None]:
        return scoring.ScoringRequest(self._within((request,)), None)

    def answer(self, payload: None, outputs: Sequence[RowScores]) -> np.ndarray:
        return outputs[0].logits


@dataclass(frozen=True)
class WireScoring(_DecideScoring[Mapping[str, object], _Admitted, dict[str, JSON]]):
    """Adapt a decision task to the wire format, preserving the answers' request order."""

    details: bool = False
    strict: bool = False
    whole: bool = False
    counts: CorpusCounts = field(default_factory=lambda: CorpusCounts("served", "served"), compare=False)
    """What the task admitted and refused, as a run's data counters count its rows (`CorpusCounts`):
    each request it answers, cut short where any row's state was, and each cut's rows and tokens;
    each it refuses under its reason (`Refused`), `unfit`, `options_alike`, or `cut` under `whole`. A
    server reports them as a run reports its own (`CorpusCounts.metrics`, `metrics`)."""
    counting: threading.Lock = field(default_factory=threading.Lock, compare=False, repr=False)
    """Held while `counts` changes or is read, as requests are admitted on threads of their own."""

    def metrics(self) -> dict[str, float]:
        """Its passes' share of their tokens its rows held (`PassTokens.metrics`) and what it admitted and
        refused (`counts`, under `data/.../served`, one moment's), as its server reports them
        (`dew.inference.scoring.Metered`)."""
        with self.counting:
            counted = self.counts.metrics("served")
        return {**super().metrics(), **counted}

    def admit(self, request: Mapping[str, object]) -> scoring.ScoringRequest[_Row, _Admitted]:
        decide = self.decide
        state, questions, images, context = decide._read_wire(request, strict=self.strict)
        try:
            rows = self._within(decide.request_rows(state, questions, images, context))
        except Refused as refused:
            with self.counting:
                self.counts.dropped(Rejected(refused.reason))
            raise
        encoded = tuple(row.encoded for row in rows)
        usage = usage_of(encoded)
        if self.whole and (usage.truncated or usage.trimmed or usage.context_cut):
            # Counted as a run counts a row it refused: its reason and the tokens its cut removed.
            removed = {kind: tokens for kind, (_, tokens) in usage.cut.items()}
            with self.counting:
                self.counts.dropped(Rejected("cut", cut=removed))
            if usage.context_cut:
                # A context's room is its cross-attention's, apart from the row's.
                raise Refused("cut", f"the request's context does not fit the context length, context_length="
                                     f"{decide.context_length} tokens, without cutting it")
            cut = "state" if usage.truncated else "instructions or options"
            raise Refused("cut", f"the request does not fit the maximum context length, max_len="
                                 f"{decide.layout.max_len} tokens, without cutting its {cut}")
        with self.counting:
            self.counts.delivered({"_dew_truncated": usage.truncated, "_dew_cut": usage.cut})
        return scoring.ScoringRequest(rows, _Admitted(questions, encoded))

    def answer(self, payload: _Admitted, outputs: Sequence[RowScores]) -> dict[str, JSON]:
        # Each question's exit pass, where its model reports one, beside its answer outside strict Jev.
        exits = {} if self.strict else {
            laid.name: int(scores.exit_passes[slot])
            for row, scores in zip(payload.rows, outputs, strict=True) if scores.exit_passes is not None
            for slot, laid in enumerate(row.questions)}

        def response(slot: int | None) -> dict[str, JSON]:
            logits = [row.logits if slot is None else row.logits[:, slot] for row in outputs]
            return self.decide._wire_response(
                payload.questions, *self.decide._replied(payload.questions, payload.rows, logits),
                details=self.details, exits=exits)

        if self.depths is None:
            return response(None)
        return {str(depth): response(slot) for slot, depth in enumerate(self.depths)}


def _served(model: DecisionModel, variables: Variables, *, owned: bool = True) -> Variables:
    """A task's weights with its backbone's projections packed as a served decoder's are, each
    group's input quantization moved with it (`dew.nn.projections`): the one layout a task holds
    whatever its source stored, a run's packed or an export's apart, so its loads compute one program
    (ledger 2299). Weights it owns (`owned`, a load's) pack in place, their members freed
    (`packed_owned`); a bundle's borrowed ones (`Decide.of`) into a new tree that leaves the bundle's
    whole (`inference_projections`). A run that held some of them frozen packs as its export does,
    its whole tree's groups, each frozen where all its members were (ledger 2439). An adapter binds
    and an export writes the model's own tree (`unpacked`)."""
    from dew.nn.projections import inference_projections, packed_owned

    pack = packed_owned if owned else inference_projections
    return joined({"backbone": pack(model.backbone, part(variables, "backbone")),
                   "head": part(variables, "head"), **_context_part(model, variables)})


def _context_part(model: DecisionModel, variables: Variables) -> dict[str, Variables]:
    """A configured context encoder's weights (`DecisionModel.context`), which a task's trees carry
    beside the backbone's and the head's; none for the backbone's own."""

    return {} if model.context is None else {"context": part(variables, "context")}


def _held_processor(directory: str, settings: DecideSettings, backbone) -> Processor | None:
    """Read the processor under the same source policy as the text tokenizer."""
    from dew.interop.pretrained import load_processor

    return (None if settings.processor is None else load_processor(
        settings.processor, backbone, run=directory, files=settings.processor_files))


def trained_tree(model: DecisionModel, variables: Variables) -> Variables:
    """A task's weights as a run trains them, the model's own tree: the backbone's projections, packed
    to serve (`_served`), split back (`unpacked`, ledger 2299), so a run trains, and its resume builds,
    one tree wherever it runs: a trunk held frozen splits back frozen (ledger 2439). A task that holds
    no weights (a scoring task's, `Decide.scoring`) has none to split."""
    from dew.batch import FROZEN
    from dew.nn.projections import unpacked

    backbone = part(variables, "backbone")
    if "params" not in backbone and FROZEN not in backbone:
        return variables
    return joined({"backbone": unpacked(model.backbone, backbone), "head": part(variables, "head"),
                   **_context_part(model, variables)})


def decoded_images(images: object) -> list[Image.Image]:
    """The images of a request's `images` field, None or a list of PIL images,
    encoded image bytes, or base64 strings, bare or as `data:` URLs."""
    if images is None:
        return []
    if not isinstance(images, list):
        raise ValueError("a request's images are a list")
    decoded = []
    for index, image in enumerate(images):
        match image:
            case Image.Image():
                decoded.append(image)
            case bytes():
                decoded.append(_opened(image, index))
            case str():
                try:
                    raw = inline_bytes(image)
                except ValueError as error:
                    raise ValueError(f"images[{index}] is not base64: {error}") from error
                decoded.append(_opened(raw, index))
            case _:
                raise ValueError(f"images[{index}] is a PIL image, image bytes or a base64 string, "
                                 f"not {type(image).__name__}")
    return decoded


def _opened(raw: bytes, index: int) -> Image.Image:
    try:
        image = Image.open(io.BytesIO(raw))
        image.load()
    except (OSError, Image.DecompressionBombError) as error:
        raise ValueError(f"images[{index}] is not an image Pillow can read: {error}") from error
    return image


def _ordered(laid: Laid, logits: np.ndarray) -> np.ndarray:
    """A question's logits in its own option order, from the slot order its row shows them in, at the
    logits' own precision."""
    ordered = np.empty(len(laid.order), np.asarray(logits).dtype)
    ordered[list(laid.order)] = logits[:len(laid.order)]
    return ordered


def laid_out(batch: Mapping[str, object], max_segments: int, *, spans_in_context: bool = False,
             whole_blocks: bool = False,
             attention: tuple[tuple[tuple[int, ...], ...], int] | None = None,
             fork_depth: int = 1, joint_forks: bool = False, on_host: bool = False) -> DecisionInputs:
    """The `DecisionInputs` of a batch of packed windows (`PackedRows`), each
    holding at most the rows its read declares (`tokens_bound`, `SegmentBound`: the most a window
    of the read holds, which it measured), else `max_segments` (the objective's bound), the questions'
    spans in each row's context where
    `spans_in_context` (`SegmentLayout.spans_in_context`), each row's block the whole row where
    `whole_blocks` (`whole_blocks_of`), its rows read in their streams as their layout's `attention`
    says (`Layout.attention`), its documents' chains at most `fork_depth` long and each row's read
    together where `joint_forks` (`dew.decision.shared_state.fork_depth`, `Forks.joint`); NumPy arrays
    where `on_host`, which its caller places."""
    read: Callable[..., Any] = host_array if on_host else jnp.asarray

    def array(name: str) -> jax.Array:
        return read(batch[name])

    def given(name: str) -> jax.Array | None:
        return array(name) if name in batch else None

    questions: dict[str, Any] = {field.name: array(field.name) if field.when == "always"
                                 else given(field.name) for field in QUESTION_FIELDS}
    declared = batch.get("tokens_bound")
    if isinstance(declared, SegmentBound) and declared.max_segments is not None:
        max_segments = declared.max_segments
    return DecisionInputs(tokens=array("tokens"), segments=array("segments"), **questions,
                          positions=array("positions"), slots=given("slots"),
                          option_slots=given("option_slots"), slotted=given("slotted"),
                          context=given("context"), context_lengths=given("context_lengths"),
                          context_segments=given("context_segments"), question_rows=given("question_rows"),
                          blocks=given("blocks"), streams=given("streams"), documents=given("documents"),
                          parents=given("parents"),
                          reads=None if attention is None else attention[0],
                          fragments=1 if attention is None else attention[1], max_segments=max_segments,
                          spans_in_context=spans_in_context, whole_blocks=whole_blocks and "blocks" in batch,
                          fork_depth=fork_depth, joint_forks=joint_forks)


def one_a_window(rows: Sequence[Encoded], *, questions: int | None = None, options: int | None = None,
                 context_length: int | None = None, width: int | None = None,
                 attention: tuple[tuple[tuple[int, ...], ...], int] | None = None,
                 whole_blocks: bool = False) -> DecisionInputs:
    """`rows`, each a window of its own, laid as the packer lays a window (`placed_windows`, `PackedRows`) on
    the host: what a pass of images reads, whose rows share none. `questions`, `options` and `width` widen
    its question slots, its option slots and its tokens to shapes a caller keeps fixed, each else the widest
    row's; the real options take the batch's most, rounded up to `OPTION_TILE`, where that is fewer than the
    grid's slots (`compacted`)."""
    from dew.data.packing import placed_windows
    from dew.decision.rows import PackedRows, model_row

    count = max(questions or 1, *(len(row.questions) for row in rows))
    slots = max(options or 1, *(len(laid.options) for row in rows for laid in row.questions))
    length = max(width or 1, *(len(row.tokens) for row in rows))
    documents = [model_row(row, slots, context_length) for row in rows]
    held = tuple(name for name, value in documents[0].items()
                 if name in ("tokens", "positions", "slots", "blocks", "streams", "forked", "forked_parents"))
    along = tuple((name, count) for name in documents[0] if name not in (*held, "context"))
    if context_length is not None:
        along = (*along, ("context", context_length))
    windows = placed_windows(documents, range(len(rows)), Pack(length, held, segments=1, along=along))
    most = max(sum(len(laid.options) for laid in row.questions) for row in rows)
    compact = -(-max(most, 1) // OPTION_TILE) * OPTION_TILE
    chained, in_context = "forked_parents" in held, rows[0].spans_in_context
    read = PackedRows(length, compact if compact < count * slots else None, in_context,
                      documents=count + 1 if "forked" in held else None)
    fields = [read.map(window) for window, _ in windows]
    return laid_out({name: np.stack([window[name] for window in fields]) for name in fields[0]}, 1,
                    spans_in_context=in_context, whole_blocks=whole_blocks, attention=attention,
                    fork_depth=count if chained else 1, joint_forks=chained, on_host=True)


def whole_blocks_of(layout: Layout) -> bool:
    """Whether `layout`'s rows are each one block of the whole row (`SegmentLayout.split` 'whole')."""
    return per_question(layout) and layout.blocks and layout.split == "whole"


def _near_equal(options: Sequence[str], group: int) -> list[list[str]]:
    """`options` in near-equal consecutive groups of at most `group`, the first ones one longer
    (`knockout_groups`, startlux_decide/readout.py, StartLuxLabs/StartLux-Decision a99977d93)."""
    parts = -(-len(options) // group)
    size, extra = divmod(len(options), parts)
    bounds = np.cumsum([0] + [size + (part < extra) for part in range(parts)])
    return [list(options[start:end]) for start, end in itertools.pairwise(bounds)]


def _knocked_out(final: Mapping[str, float], first: Mapping[str, float], residual: float) -> dict[str, float]:
    """Every option's probability after a knock-out (`knockout_combine`, startlux_decide/readout.py at
    a99977d93): the finalists share 1 - `residual` as the final round gave it them, every other option
    `residual` in proportion to its probability in its group's round (shared evenly where those are all
    zero), all over their total."""
    rest = [option for option in first if option not in final]
    mass = sum(first[option] for option in rest)
    spread = {option: float(value) * (1 - residual) for option, value in final.items()}
    spread |= {option: residual * first[option] / mass if mass else residual / len(rest) for option in rest}
    total = sum(spread.values())
    return {option: value / total for option, value in spread.items()}


def _restricted(question: Question, options: Sequence[str]) -> Choice:
    """`question` asked over `options` alone, each with its description."""
    described = dict(zip(question.options, question.descriptions, strict=True))
    return Choice(question.instructions, {option: described[option] for option in options})


def _choice(answer: Answer) -> str:
    assert isinstance(answer, ChoiceAnswer)
    return answer.choice


def _wire(question: Question, answer: Answer, *, details: bool, gated: bool,
          exit_pass: int | None = None) -> dict[str, JSON]:
    """A question's answer in a Jev response: its type the question's (`Question.kind`), then the
    answer's own fields, and the 1-based pass its answer cue exited at where it has one (`exit_pass`)."""
    probabilities = [round(float(value), 4) for value in answer.probabilities]
    wire: dict[str, JSON] = {"type": question.kind}
    if isinstance(answer, NoulAnswer):
        wire["noul"] = round(answer.noul, 4)
        if details:
            wire["confidence"] = round(answer.confidence, 4)
    elif isinstance(answer, ChoiceAnswer):
        wire.update(choice=answer.choice, probabilities=dict(zip(answer.options, probabilities, strict=True)),
                    confidence=round(answer.confidence, 4))
    else:
        assert isinstance(answer, ScoreAnswer)
        wire.update(score=round(answer.score, 4),
                    legend={str(level): render(text) for level, text in enumerate(answer.legend)},
                    probabilities={str(level): value for level, value in enumerate(probabilities)},
                    confidence=round(answer.confidence, 4))
    if details and gated:
        wire["abstained"] = answer.abstained
    if exit_pass is not None:
        wire["exit_pass"] = exit_pass
    return wire
