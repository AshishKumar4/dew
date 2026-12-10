"""`Decide`: a decision model answering requests, in Dew's types and in Jev's wire form."""

import base64
import binascii
import collections
import contextlib
import functools
import io
import itertools
import json
import math
import os
import threading
import warnings
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, Self, overload

import jax
import jax.numpy as jnp
import numpy as np
from etils import epath
from jax.typing import DTypeLike
from PIL import Image

from dew import _records
from dew._files import write_atomically
from dew._records import JSON, json_value, record
from dew.batch import Batch, SegmentBound, Variables, part, thaw
from dew.checkpoints import Checkpoints
from dew.data.dataset import DataPartition, Reader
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
from dew.decision.shared_state import fork_depth, joint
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
from dew.interop.processors import Processor
from dew.interop.safetensors_io import MAX_SHARD_SIZE
from dew.interop.sources import SourceReference
from dew.mesh import batch_axes
from dew.nn.cross_attention import ContextEncoder
from dew.nn.inputs import ModelInputs, RowPlan, mesh_of
from dew.nn.backbones.looping import residual_reads
from dew.nn.kernels.options import compiled_together, compiling_together, program
from dew.objectives.base import Metric, Objective, joined

if TYPE_CHECKING:
    from jax.sharding import Mesh

    from dew.data.placement import FirstFit
    from dew.decision.objective import DecisionObjective
    from dew.decision.sources import PretrainedDecision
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

    Laya's `predict_items` uses 16384 and 256. A pass packs its rows into a
    few windows of one of a few lengths, declared once (`Decide.pass_shapes`),
    each window's question slots its bounds' (`Layout.bounds`), and its
    options to `options` where it is declared, so every pass shares one of a
    few programs, compiled up front (`Decide.compile_scoring`).

    Each shape is a program, compiled before a server's first pass (`ScoringServer.from_task`), minutes
    each for a large backbone. Fewer shapes compile fewer programs and pad passes differently: one length
    (the layout's window) often wastes less than several, as first-fit packs many short rows into a long
    window, whose attention costs about its rows where its route skips the masked blocks between them:
    on a GH200 a 2,048-wide, 8-layer decoder's forward over 10 rows of 29,659 tokens took 540 ms in one
    32,768-token window and in four of 8,192 alike (attention "auto"), where XLA's, which masks a window
    whole, ran out of memory at 32,768 (TD-SCORE-window).
    """

    tokens: int = 16384
    rows: int = 256
    options: int | None = None
    """The options every question of a pass pads to, the run's widest (training's own static width);
    None rounds each pass's widest up to a power of two, a program for each, compiled as it comes. A
    request of more widens its pass, compiling it."""
    lengths: int = 2
    """The window lengths a pass may take, longest first: the layout's window and its quarters, as many
    as this names and none shorter than the layout's shortest row (`dew.inference.tasks.length_ladder`);
    1 is the layout's window alone."""
    counts: tuple[int | Literal["powers", "eighth", "most"], ...] = ("eighth", "most")
    """The window counts a pass of each length may take: "most", as many as `tokens` and `rows` allow;
    "eighth", an eighth of that most; "powers", the powers of 8 below that most (1, 8, 64, ...); or a count
    of its own, at most that most. A pass takes the fewest declared that hold its rows, its rows placed over
    the largest (`PassPlan`), padded to them: the default's two counts a length, two lengths, are four pass
    shapes, the few a cold start compiles, where the powers of 8 at four lengths were fourteen; a confidence
    exit's windows running on take the eighth (`Decide._walked`). ("most",) is one program a length, (1,
    "most") a lone request's pass beside it."""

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
    """A looped model's scoring that stops a row's passes on its own answers (`Decide.scoring`): after pass
    `after` the head reads each row's exit, and a row whose every answer's top calibrated probability is at
    least `threshold` (a choice's and a score's likeliest option, a yes or no's likelier side) answers there,
    its tokens running no later pass; every other row answers at the loop's last pass (`Decide._walked`,
    `sure_rows`). A row is a laid-out row, one document of its window: rows packed into one window stop
    apart, and the window leaves the windows the later passes run once all of them have, those still
    running taken into the fewest windows a pass of their length declares. One pass, then the unsure rows
    again at every pass, answers
    alike, each pass run once, but for a row at the threshold's boundary: a row stops only where a stated
    rounding bound proves its served probabilities clear the threshold (`sure_rows`), so a row whose served
    top lies within float32's rounding of the threshold runs its full passes, never answering early where
    the served one would not. It reads probabilities unrounded, where a response's are rounded to 4
    places."""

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
    it (`_unsure_first`), so one program serves every threshold. The bound covers the float32 cast of the
    logits' quotient and of the temperature, the difference to the maximum and its exponential (2^-21 of the
    largest |z| among the question's real options), an exponential within 64 units in the last place and the
    sum's roundings (2^-16 and 2^-23 an option), float64's own (far under these), and float32 flushing a term
    under 2^-126 to zero; every product and the comparison round the safe way by a factor of 4 on the bound.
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
class PassShape:
    """The shape of one scoring pass (`Decide.pass_shapes`): `rows` windows of `length` tokens, each
    holding whole rows packed first-fit as a run's windows hold them (`Decide.packing`), its questions in
    `questions` slots (a run's window's, `DecisionObjective.bounds`) of `options` options
    each (the budget's, None where it declares none: each pass's own, rounded up to a power of two)."""

    length: int
    rows: int
    questions: int | None
    options: int | None


@dataclass(frozen=True)
class PlannedPass[RowT](Sequence[RowT]):
    """One pass placed once (`PassPlan.final`, `_WirePlan.final`, `Decide._planned`), run and warmed as
    placed: its `rows` in the order its plan took them, the `shape` its program is with the `options` its
    questions pad to and the `questions` slots it widens its windows to (None: the shape's own,
    `Decide._widths`), and the window each row goes to (`windows`, a row a window for a pass of images).
    A server hands it to the pass that runs it and to the warm-up that compiles its program
    (`dew.inference.scoring.ScoringServer`), so neither places its rows again and both read one program."""

    rows: tuple[RowT, ...]
    shape: PassShape
    options: int
    questions: int | None
    windows: tuple[int, ...]

    @overload
    def __getitem__(self, index: int) -> RowT: ...

    @overload
    def __getitem__(self, index: slice) -> tuple[RowT, ...]: ...

    def __getitem__(self, index: int | slice) -> RowT | tuple[RowT, ...]:
        return self.rows[index]

    def __len__(self) -> int:
        return len(self.rows)

    def over[OtherT](self, rows: Sequence[OtherT]) -> "PlannedPass[OtherT]":
        """The same pass over `rows`, its rows as another holds them (a wire row's layout, `_Row.encoded`)."""
        return PlannedPass(tuple(rows), self.shape, self.options, self.questions, self.windows)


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
    (`registry.computing_differences`, `_records.NUMBERS` kept), as `head.<field>`; dropout or an attention
    kernel (`head.RUNS`) are how a run trained it."""
    if first.get("class") != other.get("class"):
        return ["head"]
    from dew import registry

    stated = [_records.record(record.get("fields") or {}, "head.fields") for record in (first, other)]
    return [f"head.{name}" for name in registry.computing_differences(
        registry.imported(str(first["class"])), *stated, kept=(_records.NUMBERS,))]

def _tokenizer_held(settings: "DecideSettings", run: str) -> "Tokenizer | str | None":
    """The text tokenizer of the run in `run`, which runs compare by (`_same_tokenizer`): whether its record
    states its files or was saved before records did (`dew.data.text.tokenizer_for`, the copy the run
    holds); the byte vocabulary, which has no files, by its name."""
    from dew.data.text import HFTokenizer, tokenizer_for

    if settings.tokenizer is None:
        return None
    found = tokenizer_for(settings.tokenizer, files=settings.tokenizer_files, held=run)
    return found if isinstance(found, HFTokenizer) else settings.tokenizer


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
    """A row's scores from a pass: its raw `[Q, K]` logits, one row per question laid out in it, in slot
    order, and where its model reports them (`DecisionModel.reports_exits`) each question's 1-based exit
    pass `[Q]` at its answer cue, or where a confidence exit stopped its passes the row's (`ConfidenceExit`),
    else None."""

    logits: np.ndarray
    exit_passes: np.ndarray | None = None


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
    (`dew.inference.tasks.hold_sources`) and a load reads, its source gone (row 15383); None where the run
    records no processor, or recorded none of its files, as runs before it did."""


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
        the task lays its rows out by under a data plan before they shared a state
        (`DecisionObjective.stated`)."""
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
    def resumed(cls, own: "ResumedStep", remat: "RematPolicy | None") -> Self:
        """The task a run's own step declares (`_recorded`) over its variables' shapes (`ResumedStep`), every
        component computing as it recorded, its backbone at the layer remat its run configures (`remat`,
        `dew.training.memory.unclimbed`; row 15515: at the rung its planner climbed to, it stated a remat
        beside the run's): what a decision run resuming from that step trains (`DecisionObjective`'s
        backbone), the source it started from neither read nor exported (row 15383), its tokenizer and media
        processor the copies the run holds."""
        from dew.inference.tasks import saved_model
        from dew.training.memory import unclimbed

        run = own.run
        backbone = unclimbed(saved_model(run.record, None).build(), remat)
        return cls._recorded(run.directory, run.record, backbone, own.shapes, Weights(run.step, ema=False),
                             None)

    @classmethod
    def _recorded(cls, directory: str, record: Mapping[str, object], backbone, variables: Variables,
                  weights: Weights, dtype: DTypeLike | None) -> Self:
        """The task a run's `record` describes over `backbone` and `variables`, the `weights` they are:
        its head, layout, tokenizer, special tokens and processor as the run recorded them."""
        from dew.data.text import tokenizer_for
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
        if settings.tokenizer is None:
            raise ValueError("the run records no tokenizer to lay its rows out with")
        processor = None if settings.processor is None else _held_processor(directory, settings, backbone)
        # Its passes pad to the options the run trained at, so a server compiles their programs up front.
        budget = Budget(options=settings.options)
        # Its rows laid out as the run recorded them, served as any task serves (`derives_sharing`): a layout
        # that states no sharing, from a run saved before rows shared a state (data plan version 12), trained
        # a question a row and serves its questions over one copy of its state where its backbone and head
        # read each as its own row (`shared_for`), as its export loaded serves them (`of`), the same function;
        # its declared layout stays the run's (`declared`). One that states its sharing, saved under such a
        # plan, trained its rows in streams (`SegmentLayout.streamed`, which the plan's version states and no
        # record holds) and is laid here as documents continuing the shared part: the same tokens at the same
        # positions, each question reading the shared part and itself (with siblings, the questions before
        # it), so the same function, each held to its questions' own rows.
        tokenizer = tokenizer_for(settings.tokenizer, files=settings.tokenizer_files, held=directory)
        return cls(model, variables, settings.layout, tokenizer, settings.specials,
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

        # The record's model is the backbone the head reads (`from_saved`).
        backbone = saved_model(run.record, None).build()
        head = Head.from_record(saved_settings(run.record, DecideSettings).head,
                                DecisionModel.head_size(backbone)[0])
        return format_unstated(head.release_format, backbone)

    @classmethod
    def source_of(cls, run: SavedRun, *, mesh: "MeshSpec | Mesh | None", layout: "Placement | None",
                  dtype: DTypeLike | None, param_dtype: DTypeLike | None,
                  on_host: bool) -> "PretrainedDecision":
        """`run`, a step its native release holds, as the source a decision run that names it starts from
        (`ReleasedTask.source_of`): the bundle of its task (`PretrainedDecision.of`), its head, layout,
        calibration and weights the run's, under the numerics its step trained in (`SavedRun.formed`)."""
        from dew.decision.sources import PretrainedDecision

        task = cls.from_saved(run, mesh=mesh, layout=layout, dtype=dtype, param_dtype=param_dtype,
                              on_host=on_host)
        return PretrainedDecision.of(run.formed(task))

    @classmethod
    def from_saved(cls, run: SavedRun, *, ema: bool | None = None, mesh: "MeshSpec | Mesh | None" = None,
                   layout: "Placement | None" = None, dtype: DTypeLike | None = None,
                   param_dtype: DTypeLike | None = None, on_host: bool = False) -> Self:
        """Load the `DecisionObjective` run `run` (its checkpoint pinned, `SavedRun.pinned`) as a task;
        `from_run` loads one from its directory.

        The task is rebuilt from the run's record over the checkpoint's weights, and includes any
        calibration `save` wrote into the run. `ema` selects the averaged weights, and None uses them
        when the run kept them. `mesh` and `layout` place the weights as the trainer does, or `on_host`
        reads them into host arrays; `dtype` overrides the compute dtype and `param_dtype` the storage
        dtype. The image processor reloads
        from its recorded source independently of the tokenizer that lays out the task's text.
        """
        from dew.inference.tasks import saved_model

        directory, record, step = run.directory, run.record, run.step
        variables = run.variables(ema=ema, mesh=mesh, layout=layout, param_dtype=param_dtype, on_host=on_host)
        averaged = run.averaged(ema)
        backbone = saved_model(record, dtype).build()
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
        # A setting its data derives (its padding, `metadata["derived"]`) may differ between the runs, and
        # their heads by how they run or train alone (`_head_changes`).
        # Their tokenizers by what they are (`_same_tokenizer`), wherever each found it (`_tokenizer_held`),
        # and their processors' files alike (`_processor_identity`), a run saved before records stated them
        # by its source's.
        tokenizers = [_tokenizer_held(own, run.directory) for own, run in zip(settings, pinned, strict=True)]
        processors = [_processor_identity(own) for own in settings]
        compared_apart = ("head", "tokenizer", "tokenizer_files", "processor", "processor_files")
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
        task = cls._recorded(runs[0], recorded[0], average.model.build(), average.variables,
                             Weights(average.runs[0][1], ema=False, averaged=average.runs), None)
        task = pinned[0].formed(replace(task, variables=_served(task.model, task.variables)))
        # A pass's question slots are its windows' (`pass_shapes`); the runs' widest options pad its
        # questions.
        widest = max((own.options for own in settings if own.options is not None), default=None)
        task = replace(task, budget=replace(task.budget, options=widest))
        return task if calibrate_on is None else task.calibrated(calibrate_on)

    def release_plan(self) -> "ReleasePlan | Unwritable":
        """This task's release (`dew.decision.formats.decision_plan`), or why none states it.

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
        return why if why is not None else decision_plan(PretrainedDecision.of(self))

    def save_pretrained(self, directory: str | Path, *, max_shard_size: int | str = MAX_SHARD_SIZE) -> None:
        """Write this task as a released checkpoint (`release_plan`), which `from_pretrained` reads back."""
        from dew.interop.releases import writable

        writable(self.release_plan(), "decision task").write(directory, max_shard_size=max_shard_size)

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

    def _persisted(self, directory: str) -> None:
        """The average's weights written to `directory`, its calibration file already there, as a run of
        its own (`save`): its model alone at its weights' step (`Checkpoints.save`'s `weights_only`), which
        resumes nothing, under its record, where the directory holds no checkpoint yet; one it holds is
        this average's (`_claimed`). Its counters are placed over the task's mesh (`_mesh`), as a pool's
        save writes them; the state's other fields, which the model's item leaves out, are scaffolding."""
        import optax

        from dew.decision.objective import DecisionObjective
        from dew.interop.saved_sources import with_release_sources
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
            # The record names the numerics the average answers under (`traced`).
            with self.traced():
                # The releases of saved runs its paths lie within mapped to the runs they hold, as a
                # trainer's checkpoint carries them (`with_release_sources`).
                record = with_release_sources(DecisionObjective(self).inference_record())
            checkpoints.save(self.weights.step, state, artifact=record, weights_only=True,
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
        return _told(*self._answered([self._laid(state, questions, images, context, request=request)],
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
        laid = [self._laid(state, questions, seen, context)
                for (state, questions), seen, context in zip(requests, shown, held, strict=True)]
        return self._answered(laid, [questions for _, questions in requests])

    def rows(self, requests: Sequence[tuple[JSON, Mapping[str, Question]]], *,
             contexts: Sequence[JSON | None] | None = None) -> list[list[Encoded]]:
        """Each request's rows as a call scores them: its state and questions laid out, with its
        context (`contexts`, in order, or None for none) beside them."""
        return [[row.encoded for row in self._laid(state, questions, (), context)]
                for (state, questions), context in zip(requests, self._contexts(requests, contexts),
                                                       strict=True)]

    @staticmethod
    def _contexts(requests: Sequence[object], contexts: Sequence[JSON | None] | None) -> list[JSON | None]:
        """Each request's context, in order (`contexts`), none for each where none is given."""
        held: list[JSON | None] = [None] * len(requests) if contexts is None else list(contexts)
        if len(held) != len(requests):
            raise ValueError(f"{len(held)} contexts for {len(requests)} requests")
        return held

    def _laid(self, state: JSON, questions: Mapping[str, Question], images: Sequence[Image.Image] = (),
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
        """Each request's answers and usage, from its rows (`_laid`) and its questions: every request's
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

    def planned(self) -> "PassPlan":
        """An empty pass, which takes rows one at a time while they fit (`PassPlan`): what a server
        grows a pass by, each row placed once."""
        return PassPlan(self)

    @functools.cached_property
    def pass_shapes(self) -> tuple[PassShape, ...]:
        """The shapes a text pass packs its rows into, declared once by the budget (`Budget.lengths`,
        `Budget.counts`): windows of the layout's length and its quarters
        (`dew.inference.tasks.length_ladder`), each at its window counts, by default an eighth of the most
        the budget's tokens and rows allow, and that most; each window's question slots a run's window's of
        that length (`DecisionObjective.bounds`), its options the budget's (`Budget`). Where the budget
        declares its options, each shape's programs are known, which `compile_scoring` compiles."""
        shapes = []
        for length, bounds in self._bounds.items():
            most = max(1, min(self.budget.rows, self.budget.tokens // length))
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

    def _planned(self, rows: Sequence[Encoded], shape: PassShape | None = None) -> PlannedPass[Encoded]:
        """The pass over `rows` placed once (`PlannedPass`): at its plan's shape (`PassPlan.shape`: of the
        shortest length whose windows hold them all, the fewest such windows declared), or at `shape` where
        given (a warm start's pass of the probe at each declared shape, `compile_scoring`). Rows no plan
        holds are refused (ValueError): a plan says which rows a pass holds."""
        plan = self.planned()
        if not all(plan.add(row) for row in rows) or (shape is not None and shape.length not in plan.placing):
            raise ValueError(f"{len(rows)} rows fit no pass of this task's shapes; a plan says which rows a "
                             "pass holds (`planned`)")
        return plan.final(rows) if shape is None else plan.at(rows, shape)

    def packing(self, shape: PassShape, questions: int | None = None) -> Pack:
        """How a pass of `shape` packs its rows: first-fit into its windows, each holding whole rows within
        a run's bounds (`DecisionObjective.bounds`), as a run packs its rows (`dew.decision.rows.packing`),
        their gold left out; with `questions` past the shape's slots, a window's questions widened to
        that many, for a row the bounds' probes undercount (a program of its own)."""
        if questions is None or questions <= (shape.questions or 0):
            return self._packs[shape.length, shape.rows]
        from dew.decision.rows import packing

        held = self.context_length
        widened = replace(self._bounds[shape.length], questions=questions)
        return replace(packing(replace(self.layout, max_len=shape.length), widened,
                               None if held is None else max(shape.length, held), trained=False),
                       bins=shape.rows)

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
        (`DecisionObjective.bounds`): the layout's window and its halvings, none shorter than the
        shortest row it lays out (`_probe`). A length shorter than the row its bounds count by, or a
        context shorter than that row's schema (`Layout.shortest_row`, a question of a one-character
        option), holds one row a window, of one question unless the row asks more (`packing`)."""
        shortest, schema = self.layout.shortest_row(self.tokenizer, self.specials)
        held, segments = self.context_length, self._scoring.segments
        counted = held is None or schema <= held
        return {length: replace(self.layout, max_len=length).bounds(
            self.tokenizer, self.specials, held, segments, None if held is None else max(length, held))
            if length >= shortest and counted else Bounds(1, 1, None)
            for length in length_ladder(self.layout.max_len, len(self._probe[0].tokens),
                                        self.budget.lengths)}

    @functools.cached_property
    def _packs(self) -> dict[tuple[int, int], Pack]:
        """Each pass shape's packing (`packing`), by its length and windows."""
        from dew.decision.rows import packing

        held = self.context_length
        return {(shape.length, shape.rows): replace(
            packing(replace(self.layout, max_len=shape.length), self._bounds[shape.length],
                    None if held is None else max(shape.length, held), trained=False), bins=shape.rows)
            for shape in self.pass_shapes}

    def compile_scoring(self, variables: Variables | None = None, *,
                        confidence_exit: ConfidenceExit | None = None) -> tuple[PassShape, ...]:
        """Compile every text pass's program (`pass_shapes`) over `variables` (the task's own by
        default), so a scorer compiles none while it serves; returns the shapes compiled. Each is a pass of
        the layout's shortest row at its shape, its options the budget's where it declares them (`Budget`),
        traced and lowered on the calling thread, under every context its caller holds (a mesh, JAX's and
        Dew's own thread-local settings), which the program its serving calls read is keyed by, and compiled
        by XLA at once with the others (`dew.nn.kernels.options.compiled_together`). Unknown traffic over a
        budget declaring none has no program to know: a pass's own options decide its program, which it
        compiles as it comes; a known workload's passes compile as a server plans them
        (`dew.inference.scoring.ScoringServer.compile_waiting`, `compile_passes`). Under `confidence_exit`
        each program stops its rows' passes (`ConfidenceExit`)."""
        if self.budget.options is None:
            return ()
        # A layout that keeps a schema whole lays the probe out past a window, or its schema past the
        # context, too small for it, and those shapes compile on their first pass.
        fits_context = self.context_length is None or all(
            len(row.context or ()) <= self.context_length for row in self._probe)
        return self._compiled(variables, [self._planned(self._probe, shape) for shape in self.pass_shapes
                                          if fits_context
                                          and shape.length >= max(len(row.tokens) for row in self._probe)],
                              confidence_exit)

    def compile_passes(self, variables: Variables | None,
                       passes: Sequence[PlannedPass[Encoded] | Sequence[Encoded]], *,
                       confidence_exit: ConfidenceExit | None = None) -> tuple[PassShape, ...]:
        """Compile the program each of `passes` runs over `variables`: a pass's text rows as a server's plan
        placed them (`PlannedPass`, `dew.inference.scoring.ScoringServer.compile_waiting`), or its rows alone,
        placed here as a plan places them (`_planned`); its shape and its own rows' options and question
        slots, a pass widening them a program of its own (`_widths`), each program once, all at once
        (`_compiled`), under `confidence_exit` where given; the shapes compiled."""
        return self._compiled(variables, [rows if isinstance(rows, PlannedPass) else self._planned(rows)
                                          for rows in passes], confidence_exit)

    def _compiled(self, variables: Variables | None, passes: Sequence[PlannedPass[Encoded]],
                  confidence_exit: ConfidenceExit | None) -> tuple[PassShape, ...]:
        """`passes`, each placed once: each program they run (its shape and widths, under `confidence_exit`
        where given) compiled together, once, over one pass of it; each program's shape, its options and
        question slots its own (two passes of one shape and other widths are two programs), in `pass_shapes`'
        order."""
        mesh = mesh_of(self.variables if variables is None else variables)
        programs: dict[tuple[PassShape, int, int | None], PlannedPass[Encoded]] = {}
        for planned in passes:
            programs.setdefault((planned.shape, planned.options, planned.questions), planned)
        with contextlib.nullcontext() if mesh is None else jax.set_mesh(mesh), compiled_together():
            for planned in programs.values():
                self._forwarded(planned, variables, confidence_exit=confidence_exit)
        at = {shape: index for index, shape in enumerate(self.pass_shapes)}
        held = sorted((key for key in programs if key[0] in at),
                      key=lambda key: (at[key[0]], key[1], key[2] or 0))
        return tuple(replace(shape, options=options,
                             questions=shape.questions if questions is None else questions)
                     for shape, options, questions in held)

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
                   confidence_exit: ConfidenceExit | None = None) -> list[RowScores]:
        """Each of `planned`'s rows' scores (`RowScores`) from one pass over rows that hold images, alike as
        `Images.joined` takes them (`seen_together`), collated at its planned shape (a row a window, as
        long as its rows, its question and option slots their widest: `_WirePlan.final`), under
        `confidence_exit` where given. A server's pass counts its tokens in `counted` (`PassTokens`) at
        that shape, and the windows each later pass of a stopping loop ran, as a text pass does."""
        assert self.processor is not None, "a row of images was laid out with the processor"
        shape = planned.shape
        encoded = [row.encoded for row in planned.rows]
        seen = [(row.encoded, row.media) for row in planned.rows if row.media is not None]
        inputs = DecisionInputs.collate(encoded, self.specials.pad, questions=shape.questions,
                                        options=planned.options, context_length=self.context_length,
                                        width=shape.length, attention=self.layout.attention)
        held = self.variables if variables is None else variables
        scores, exits, widths = self._forward(held, inputs, media=Images.joined(self.processor, seen),
                                              confidence_exit=confidence_exit)
        if counted is not None:
            counted.add(shape, len(encoded), encoded, None if widths is None else np.asarray(widths))
        scores, exits = np.asarray(scores), None if exits is None else np.asarray(exits)
        return [RowScores(scores[index, :len(row.questions)],
                          None if exits is None else exits[index, :len(row.questions)])
                for index, row in enumerate(encoded)]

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
              confidence_exit: ConfidenceExit | None = None) -> list[RowScores]:
        """Each of `planned`'s rows' scores (`RowScores`) from one forward pass at its declared shape
        (`pass_shapes`), its rows in the windows its plan placed them in (`PlannedPass`), packed as a run
        packs its rows (`packing`), each window read as a run reads one
        (`dew.decision.rows.PackedRows`, `laid_out`), so each row attends its own tokens alone and is
        scored as it is alone, the windows placed on the weights' mesh (`RowPlan`), each row's passes
        stopped on its own answers under `confidence_exit`. A server's pass counts its tokens in `counted`
        (`PassTokens`), the windows the mesh computes among them, and the rows each later pass of a stopping
        loop ran."""
        shape, rows = planned.shape, planned.rows
        (logits, exits, widths), windows, batch, plan = self._forwarded(planned, variables,
                                                                        confidence_exit=confidence_exit)
        logits, exits = plan.host(logits), None if exits is None else plan.host(exits)
        if counted is not None:
            counted.add(shape, plan.count, rows, None if widths is None else np.asarray(widths))
        found: list[RowScores] = [RowScores(np.empty(0))] * len(rows)
        for window, (_, standing) in enumerate(windows):
            owners = np.asarray(batch["question_rows"][window])
            for order, index in enumerate(standing, start=1):
                own = np.flatnonzero(owners == order)
                found[index] = RowScores(logits[window, own], None if exits is None else exits[window, own])
        return found

    def _forwarded(self, planned: PlannedPass[Encoded], variables: Variables | None = None, *,
                   confidence_exit: ConfidenceExit | None = None
                   ) -> tuple[tuple[jax.Array, jax.Array | None, jax.Array | None],
                              list[tuple[Batch, tuple[int, ...]]], Batch, RowPlan]:
        """`_pass`'s forward over `rows`, before its logits are read: the logits on the weights' mesh with
        the exit passes where the model reports them or `confidence_exit` stops its rows, and the rows each
        later pass ran where it does (`_forward`), each window's rows (laid in the window its plan placed
        them in, in the order the plan took them, one set of windows, `placed_windows`), the windows' fields
        and their plan."""
        from dew.data.packing import placed_windows
        from dew.decision.rows import PackedRows, forked_documents, model_row

        shape, rows, options, questions = planned.shape, planned.rows, planned.options, planned.questions
        pack = self.packing(shape, questions)
        documents = [model_row(row, options, self.context_length) for row in rows]
        windows = placed_windows(documents, planned.windows, pack)
        if len(windows) > shape.rows:
            raise ValueError(f"{len(rows)} rows pack into {len(windows)} windows of {shape.length} "
                             f"tokens, more than the {shape.rows} the pass holds; a plan says which rows "
                             "a pass holds (`planned`)")
        bounds = self._bounds[shape.length]
        in_context = self.layout.spans_in_context
        # A joint layout's windows hold their real options in as many slots as its bounds allow, as a
        # run's (`DecisionObjective.data`).
        compact = (-(-bounds.options // OPTION_TILE) * OPTION_TILE
                   if self.layout.joint and bounds.options is not None else None)
        read = PackedRows(shape.length, compact, in_context,
                          documents=forked_documents(self.layout, replace(bounds, questions=max(
                              bounds.questions, *(len(row.questions) for row in rows)))))
        laid = [read.map(window) for window, _ in windows]
        batch = {name: np.stack([window[name] for window in laid]) for name in laid[0]}
        inputs = laid_out(batch, bounds.segments, spans_in_context=in_context,
                          whole_blocks=whole_blocks_of(self.layout), attention=self.layout.attention,
                          fork_depth=fork_depth(self.layout), joint_forks=joint(self.layout))
        padded = RowPlan(None, len(windows), shape.rows, 0, 1).pad(inputs)
        held = self.variables if variables is None else variables
        plan = RowPlan.over(mesh_of(held), shape.rows)
        # The places repeating a window to fill the pass's rows and its mesh's (`RowPlan.pad`), whose rows a
        # stopping loop stops as it stops a sure row: their answers are read by none.
        repeats = None if confidence_exit is None else plan.place(
            plan.pad(np.arange(shape.rows) >= len(windows)) | plan.padding)
        forwarded = self._forward(held, plan.place(plan.pad(padded)), confidence_exit=confidence_exit,
                                  repeats=repeats)
        return forwarded, windows, batch, plan

    @traced_in_its_form
    def _forward(self, variables: Variables, inputs: DecisionInputs, *, media: ModelInputs | None = None,
                 confidence_exit: ConfidenceExit | None = None, repeats: jax.Array | None = None
                 ) -> tuple[jax.Array, jax.Array | None, jax.Array | None]:
        """`model.logits`, compiled through Dew's compile point (`program`), each GEMM's backend chosen from
        the program's own dots (`dew.nn.kernels.templates.compiling.targeted`): a configured context
        encoder's int8 products among them, whatever tower makes them; each question's exit pass `[B, Q]`
        where the model reports them (`DecisionModel.reports_exits`, its one program then `exit_logits`,
        which a warm start or `compile_scoring` compiles as it compiles the plain one) or `confidence_exit`
        stops its rows (`_walked`, the windows `repeats` marks `[B]` stopped as sure ones), else None; and
        where it does, the windows each later pass ran, else None. A looped backbone's passes run by its
        pieces (`walked_in_pieces`, `_walked`), every reading sharing their programs."""
        model = self.model
        if model.reports_exits:
            reported = program(type(model).exit_logits, static_argnums=(0,))
            return *reported(model, variables, inputs, media=media), None
        if walked_in_pieces(model):
            return self._walked(variables, inputs, media, confidence_exit, repeats)
        if confidence_exit is not None:
            raise ValueError(f"a confidence exit stops a looped backbone's passes by pieces of one block, "
                             f"which this {type(model.backbone).__name__} does not run "
                             "(`walked_in_pieces`)")
        logits = program(type(model).logits, static_argnums=(0,))(model, variables, inputs, media=media)
        return logits, None, None

    def _walked(self, variables: Variables, inputs: DecisionInputs, media: ModelInputs | None,
                confidence_exit: ConfidenceExit | None, repeats: jax.Array | None
                ) -> tuple[jax.Array, jax.Array | None, jax.Array | None]:
        """`_forward` over a looped backbone, its passes driven here between three programs, each compiled
        once a pass shape and shared by every reading (`DecisionModel.scoring_opened`, `scoring_later`,
        `scoring_answered`): the walk opened, its later passes, the head's read. Under `confidence_exit`,
        after pass `after` the head reads each row and the windows holding a row not yet sure
        (`_unsure_first`, the windows `repeats` marks sure) run on alone, taken into the fewest of the
        task's windows of this length that hold them (`_taken`), their unsure questions answered at the
        last pass, the sure ones where they stopped (`_merged`); then each question's 1-based pass and the
        windows each later pass ran, else None of either; a pass of rows holding media runs on every window,
        its media's rows apart from its windows'. Within a block compiling at once (`compiled_together`)
        each program is lowered once over the pass's shapes, its values unread."""
        model = self.model
        steps = model.backbone.loop.steps
        after = steps if confidence_exit is None else min(confidence_exit.after, steps)
        opened = program(type(model).scoring_opened, static_argnums=(0,))
        later = program(type(model).scoring_later, static_argnums=(0,))
        answered = program(type(model).scoring_answered, static_argnums=(0,))

        def walked(held, inputs, start: int, end: int):
            for step in range(start, end):
                held = later(model, variables, held, inputs, jnp.int32(step), media=media)
            return held, answered(model, variables, held, inputs, media=media)
        held, logits = walked(opened(model, variables, inputs, media=media), inputs, 1, after)
        if confidence_exit is None or compiling_together():
            return logits, None, None
        # The questions' temperatures as a response divides their logits by (`Calibration`).
        table = self.calibration.temperatures.table([kind.kind for kind in KINDS], inputs.options.shape[-1])
        sure, order, going = program(_unsure_first)(logits, inputs, table, repeats,
                                                    confidence_exit.rest_bound)
        widths = [inputs.tokens.shape[0]] * (after - 1)
        if after < steps and media is not None and int(going):
            every = jnp.arange(inputs.tokens.shape[0], dtype=jnp.int32)
            logits = program(_merged)(logits, walked(held, inputs, after, steps)[1], sure, every)
            widths += [inputs.tokens.shape[0]] * (steps - after)
        elif after < steps and (count := int(going)):
            # The windows running on, placed as a pass of that many is, so its programs are that pass's.
            plan = RowPlan.over(mesh_of(variables), self._windows_holding(inputs.tokens.shape[1], count))
            part, offsets = order[:plan.global_rows], residual_reads(model.backbone.loop) is not None
            taken = _by_rows(program(_taken, static_argnums=(2,))((held, inputs), part, offsets), offsets,
                             *_placing(plan))
            logits = program(_merged)(logits, walked(*taken, after, steps)[1], sure, part)
            widths += [plan.global_rows] * (steps - after)
        passes = jnp.where(sure, after, steps).astype(jnp.int32)
        return logits, passes, jnp.asarray(widths + [0] * (steps - 1 - len(widths)), jnp.int32)

    def _windows_holding(self, length: int, count: int) -> int:
        """The fewest windows a pass shape of `length` declares that hold `count` (`pass_shapes`), where a
        confidence exit's unsure windows run on; `count` where none of them does."""
        return min((shape.rows for shape in self.pass_shapes
                    if shape.length == length and shape.rows >= count), default=count)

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
        laid = [self._laid(state, {names[key]: question}, request=request, tokens=tokens)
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

    def _scored(self, reader: Reader) -> list[Scored]:
        """Each answered question of `reader`'s rows, with its raw logits and its
        gold distribution in the order the row shows its options."""
        scored = []
        # The rows a window of the scoring objective's batches holds, as its reader packs them (`bounds`).
        segments = self._scoring.bounds.segments
        for batch in reader(DataPartition()):
            inputs = laid_out(batch, segments, spans_in_context=self.layout.spans_in_context,
                              whole_blocks=whole_blocks_of(self.layout),
                              attention=self.layout.attention, fork_depth=fork_depth(self.layout),
                              joint_forks=joint(self.layout))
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
                confidence_exit: ConfidenceExit | None = None) -> tuple["WireScoring", Variables]:
        """This task as a scoring task of Jev request bodies (`dew.inference.scoring.Scoring`),
        answering each as `systemone` does with these options, and the weights it scores with. The
        scoring task holds none of them: a server holds them resident and hands them to each pass,
        and swaps both whole on a reload (`ScoringServer.reload`), so an answer always pairs this
        task's calibration with the weights it was fitted to. Over a looped backbone `confidence_exit`
        stops each row's passes on its own answers (`ConfidenceExit`), each answer outside strict Jev
        reporting the pass it was read at (`exit_pass`), and the server's metrics the rows each later pass
        ran (`PassTokens`).

        A server over it compiles every text pass's program up front (`ScoringServer.from_task`,
        `pass_shapes`), as unknown online traffic may take any; one of a known offline workload, built
        directly and its bodies submitted whole, compiles the programs their passes run alone, as its own
        steps take them (`ScoringServer.compile_waiting`, row 15396), before it runs them."""
        if strict and details:
            raise ValueError("strict answers hold Jev's fields alone, so they carry no details")
        return WireScoring(self._weightless, details=details, strict=strict, whole=whole,
                           confidence_exit=confidence_exit), self.variables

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


@dataclass
class _Placing:
    """A length's first-fit placement of a pass's rows (`PassPlan`): the placement over its most windows,
    each field's room, the fields a row is counted along, and each row's window so far."""

    placement: "FirstFit"
    rooms: dict[str, int]
    paired: tuple[str, ...]
    windows: list[int] = field(default_factory=list)

    def place(self, row: Encoded) -> int | None:
        """The window `row` goes to, which takes it, or None where none has room."""
        # A row's tokens, its questions along each field of theirs, and its context's tokens.
        sizes = [len(row.tokens) if name == "tokens" else len(row.context or ()) if name == "context"
                 else len(row.questions) for name in self.paired]
        if any(size > self.rooms[name] for size, name in zip(sizes, self.paired, strict=True)):
            return None
        window = self.placement.place(sizes)
        if window is not None:
            self.windows.append(window)
        return window


class PassPlan:
    """A pass growing a row at a time (`Decide.planned`): each length a pass may take (`pass_shapes`)
    keeps its first-fit placement of the rows so far over its most windows, so a row is placed once at
    each length rather than every row replayed for each one more (ledger 2424). A length drops out when
    a row is longer than its windows or finds no room in them; first-fit opens a window only where those
    before it have no room, so no later row brings it back. The pass holds its rows while a length
    does. A row that asks more questions than a length's windows hold widens them (`Decide.packing`),
    its rows placed again; a row refused leaves the plan as it held the rows before it, the pass they run
    (`taken`, `final`), and its caller takes none after it (`ScoringServer._selected`)."""

    def __init__(self, decide: Decide):
        self.decide = decide
        self.rows: list[Encoded] = []
        self.questions = 0
        self.alive = sorted({shape.length for shape in decide.pass_shapes})
        self.placing: dict[int, _Placing] = {}
        # Where the pass cuts its rows short (`cutting`), read at the row count it was read at.
        self.cut: tuple[int, tuple[int, PassPlan] | None] | None = None

    def _placed(self, length: int) -> _Placing | None:
        """A fresh placement of the pass's rows at `length`, over its most windows and the pass's
        questions, or None where they do not all fit."""
        from dew.data.packing import window_fields
        from dew.data.placement import FirstFit

        most = [shape for shape in self.decide.pass_shapes if shape.length == length][-1]
        pack = self.decide.packing(most, self.questions)
        rooms, paired = window_fields(pack)
        placement = FirstFit([rooms[name] for name in paired], pack.bins, pack.segments)
        placing = _Placing(placement, rooms, paired)
        return placing if all(placing.place(row) is not None for row in self.rows) else None

    def add(self, row: Encoded) -> bool:
        """Take `row` into the pass where a length still holds every row so far and it; False where none
        does, its lengths, placements and widths left as they held the rows before it (a refused placement
        places nothing, `FirstFit.place`)."""
        questions, placing = self.questions, self.placing
        if len(row.questions) > questions:
            self.questions, self.placing = len(row.questions), {}
        held = []
        for length in self.alive:
            if length < len(row.tokens):
                continue
            if length not in self.placing:
                placed = self._placed(length)
                if placed is None:
                    continue
                self.placing[length] = placed
            if self.placing[length].place(row) is not None:
                held.append(length)
        if not held:
            self.questions, self.placing = questions, placing
            return False
        self.alive = held
        self.rows.append(row)
        return True

    def taken(self) -> int:
        """How many of its rows, the first by the order they were added, the pass runs now
        (`ScoringServer`): all of them, or, where they overrun the declared count below their shape's, those
        added before the first row placed past that count's windows, the rest left to a pass of its own
        shape, of fewer windows than theirs, where the two passes compute fewer tokens (each costed by its
        shape, `PassPlan.holding`). The counts are powers of 8, so a pass that overruns one by a little took
        the next count whole: a server's last pass of 512 requests held 29% of its 32 windows' tokens, a
        fifth of every pass's tokens padding (row 3330). The rows run are the first added, so each request
        keeps its rows in order, and the passes are costed as they run. One count below and one pass after,
        its windows fewer, so a pass splits once and a server's passes stay few: a rest that takes the whole
        pass's count again would only shorten its length, a pass more for each row it left, so it runs
        whole."""
        cut = self.cutting()
        return len(self.rows) if cut is None else cut[0]

    def cutting(self) -> "tuple[int, PassPlan] | None":
        """Where the pass cuts its rows short (`taken`): how many of the first it runs and their own plan,
        None where it runs them all; read once for the rows it holds, which only an add that takes a row
        changes."""
        if self.cut is not None and self.cut[0] == len(self.rows):
            return self.cut[1]
        found = self._cutting()
        self.cut = len(self.rows), found
        return found

    def _cutting(self) -> "tuple[int, PassPlan] | None":
        """`cutting` read afresh."""
        rows, decide = self.rows, self.decide
        if not rows or not self.alive:
            return None
        whole = self.shape()
        windows = self.placing[self.alive[0]].windows
        below = max((shape.rows for shape in decide.pass_shapes
                     if shape.length == whole.length and shape.rows < whole.rows), default=None)
        cut = next((index for index, window in enumerate(windows) if below is not None and window >= below),
                   len(rows))
        if cut in (0, len(rows)):
            return None
        prefix = PassPlan.holding(decide, rows[:cut])
        held, rest = prefix.shape(), PassPlan.holding(decide, rows[cut:]).shape()
        split = held.rows * held.length + rest.rows * rest.length
        return (cut, prefix) if rest.rows < whole.rows and split < whole.rows * whole.length else None

    def final[RowT](self, rows: Sequence[RowT]) -> PlannedPass[RowT]:
        """The pass a server runs of the rows it took (`taken`, `rows` the first that many it added, as the
        server holds them), placed once (`PlannedPass`): at the plan's shape where it runs them all, else at
        the shape and in the windows the plan of those rows alone took (`cutting`), their prefix's narrower
        shape among them; asked with or without `taken` before it."""
        cut = self.cutting()
        short = None if cut is None else cut[0]
        if not self.alive or len(rows) not in (len(self.rows), short):
            raise ValueError(f"{len(rows)} rows are no pass this plan took ({len(self.rows)} it holds, "
                             f"{short} it cuts them to); a plan says which rows a pass holds "
                             "(`planned`, `taken`)")
        plan = cut[1] if cut is not None and len(rows) == cut[0] else self
        return plan.at(rows, plan.shape())

    def at[RowT](self, rows: Sequence[RowT], shape: PassShape) -> PlannedPass[RowT]:
        """The pass of `rows` (its own rows, as a caller holds them) at `shape`, of a length its rows still
        fit (`placing`): each row in the window its placement at that length took, its widths its rows'
        (`Decide._widths`)."""
        options, questions = self.decide._widths(shape, self.rows)
        return PlannedPass(tuple(rows), shape, options, questions, tuple(self.placing[shape.length].windows))

    def shape(self) -> PassShape:
        """The pass's shape: of the shortest length that holds its rows, the fewest windows declared that
        hold them."""
        length = self.alive[0]
        used = max(self.placing[length].windows) + 1
        return next(shape for shape in self.decide.pass_shapes
                    if shape.length == length and shape.rows >= used)

    def windows(self) -> list[int]:
        """Each row's window at the pass's shape (`shape`)."""
        return list(self.placing[self.alive[0]].windows)

    @staticmethod
    def holding(decide: Decide, rows: Sequence[Encoded]) -> "PassPlan":
        """A plan of `decide`'s holding `rows`, which a plan of more rows held, so every one of them fits."""
        plan = decide.planned()
        for row in rows:
            plan.add(row)
        return plan



def walked_in_pieces(model: DecisionModel) -> bool:
    """Whether `model` scores by its looped backbone's pieces (`Decide._walked`): a causal decoder looping
    one block fixed, every pass run, of two passes or more (`looping.LoopPiece`)."""
    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.nn.backbones.looping import residual_reads

    backbone = model.backbone
    loop = getattr(backbone, "loop", None)
    if not isinstance(backbone, CausalTransformer) or loop is None or loop.steps < 2:
        return False
    sampled = residual_reads(loop) is not None and loop.sampler != "fixed"
    return not (loop.blocks is not None or loop.exit_threshold is not None or loop.shared_cache
                or loop.exit_gate or sampled)


def _unsure_first(logits: jax.Array, inputs: DecisionInputs, temperatures: jax.Array,
                  repeats: jax.Array | None, bound: jax.typing.ArrayLike
                  ) -> tuple[jax.Array, jax.Array, jax.Array]:
    """A confidence exit's read of the head's `logits` after its pass (`Decide._walked`): whether each
    question's row is sure `[B, Q]` (`sure_rows`, a row's every token alike; a window `repeats` marks `[B]`,
    repeating another to fill the pass, sure as its rows are), the windows in the order they run on, those
    holding a real row not yet sure first, and how many those are."""
    rows = sure_rows(logits, inputs, temperatures, bound)
    rows = rows if repeats is None else rows | repeats[:, None]
    owned = inputs.question_segments[:, :, None] == inputs.segments[:, None, :]
    sure = jnp.all(jnp.where(owned, rows[:, None, :], True), axis=-1)
    going = jnp.any(~rows & (inputs.segments > 0), axis=-1)
    return sure, jnp.argsort(~going, stable=True).astype(jnp.int32), jnp.sum(going)


def _by_rows(tree, reads_offsets: bool, first, second):
    """A scoring walk and its inputs `tree` (`Decide._walked`), `first` applied to every array whose rows lead
    it (the inputs', the walk's states and publications, the context's) and `second` to a residual-read
    loop's offsets, whose sub-blocks lead them (`looping.PassCarry`'s `bank` and `first`)."""
    held, inputs = tree
    loop = held.loop

    def mapped(function, value):
        return jax.tree.map(lambda leaf: function(leaf) if isinstance(leaf, jax.Array) and leaf.ndim
                            else leaf, value)
    offsets = functools.partial(mapped, second if reads_offsets else first)
    walked = loop._replace(x=mapped(first, loop.x), injected=mapped(first, loop.injected),
                           store=mapped(first, loop.store), left=mapped(first, loop.left),
                           bank=offsets(loop.bank), first=offsets(loop.first))
    return (held._replace(loop=walked, conditioning=mapped(first, held.conditioning),
                          spanned=mapped(first, held.spanned)), mapped(first, inputs))


def _taken(tree, rows: jax.Array, reads_offsets: bool):
    """The windows `rows` of a scoring walk and its inputs `tree` (`_by_rows`)."""
    return _by_rows(tree, reads_offsets, lambda leaf: leaf[rows], lambda leaf: leaf[:, rows])


def _placing(plan: RowPlan):
    """How a pass of `plan`'s windows places a row-led array and a residual read's offsets (`_by_rows`):
    split by row over the mesh's request axes (`RowPlan.sharding`), as it is, without a mesh."""
    sharding = plan.sharding
    if sharding is None:
        return (lambda leaf: leaf), (lambda leaf: leaf)
    after = jax.sharding.NamedSharding(sharding.mesh, jax.sharding.PartitionSpec(None, *sharding.spec))
    return (lambda leaf: jax.device_put(leaf, sharding)), (lambda leaf: jax.device_put(leaf, after))


def _merged(logits: jax.Array, gone: jax.Array, sure: jax.Array, rows: jax.Array) -> jax.Array:
    """The pass's option logits, each unsure question of the windows `rows` that ran on answered at the last
    pass (`gone`, theirs in order), every other where it stopped (`Decide._walked`)."""
    stopped = logits[rows]
    return logits.at[rows].set(jnp.where(sure[rows][..., None], stopped, gone))


class _Passes(NamedTuple):
    """One pass shape's passes so far (`PassTokens`): how many, the windows they computed, the declared
    ones and those a mesh's devices padded them to (`RowPlan.count`), their rows' real tokens, and its
    later passes of a stopping loop by the windows each ran (`widths`, `(windows, passes)` in order: 0
    where every row had stopped, the shape's padded windows where it compacted none)."""

    passes: int = 0
    windows: int = 0
    real: int = 0
    widths: tuple[tuple[int, int], ...] = ()


@dataclass
class PassTokens:
    """What padding costs a served task's passes (`_DecideScoring.forward`), per pass shape: the windows
    its passes computed, each `length` tokens, their rows' real tokens among them and the passes.
    `metrics` reads the share of each shape's tokens, and of every pass's, its rows held, as a run reads
    its own (`train/real_token_share`, row 2772)."""

    shapes: dict[tuple[int, int], _Passes] = field(default_factory=dict)
    """Each shape's passes by what names it, its windows and their length (`rows`, `length`): an image pass's
    question and option slots are its own collation's (`Decide._seen_pass`), which no metric names. Each a
    record of its own, replaced whole by a pass once its later passes' widths are on the host (`add`), so a
    reader on another thread reads every count of a shape at one moment (row 15917)."""

    def add(self, shape: PassShape, windows: int, rows: Sequence[Encoded], widths: np.ndarray | None = None
            ) -> None:
        """Count a pass at `shape` over `rows`, computed in `windows` windows, its loop's later passes by
        the windows each ran (`widths`, read on the host; None where its loop stopped no rows,
        `Decide._walked`)."""
        named = shape.rows, shape.length
        held = self.shapes.get(named, _Passes())
        looped = collections.Counter(dict(held.widths))
        looped.update(int(width) for width in (() if widths is None else widths))
        self.shapes[named] = _Passes(held.passes + 1, held.windows + windows,
                                     held.real + sum(len(row.tokens) for row in rows),
                                     tuple(sorted(looped.items())))

    @property
    def widths(self) -> dict[tuple[int, int], collections.Counter[int]]:
        """Each shape's later passes of a stopping loop by the windows each ran, where it ran any."""
        return {named: collections.Counter(dict(held.widths)) for named, held in dict(self.shapes).items()
                if held.widths}

    def metrics(self) -> dict[str, float]:
        """`served/real_token_share`, of every pass's tokens the share its rows held, and each shape's
        under `served/passes/<rows>x<length>/` beside its passes, and where its loop stopped its rows, its
        later passes by the windows each ran (`loop_width/<windows>`); none before a pass. Read from another
        thread than the engine's that adds passes, it reads one moment's shapes (a copy taken at once, each
        shape's counts one record)."""
        shapes = dict(self.shapes)
        computed = {(rows, length): held.windows * length for (rows, length), held in shapes.items()}
        if not sum(computed.values()):
            return {}
        shares = {}
        for (rows, length), held in shapes.items():
            named = f"served/passes/{rows}x{length}"
            shares.update({f"{named}/real_token_share": held.real / computed[rows, length],
                           f"{named}/passes": float(held.passes)})
            shares.update({f"{named}/loop_width/{width}": float(count) for width, count in held.widths})
        return {"served/real_token_share": sum(held.real for held in shapes.values())
                / sum(computed.values()), **shares}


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
    """A wire pass growing a row at a time (`WireScoring.planned`): rows of text packed as `Decide`'s
    passes pack them (`PassPlan`); rows of images, which run a row a batch row (`Decide._seen_pass`),
    all of one length and their images alike, as many as one row a window of their length's most
    windows (`pass_shapes`)."""

    def __init__(self, decide: Decide):
        self.decide = decide
        self.text = decide.planned()
        self.seen: list[_Row] = []
        self.texts = 0

    def add(self, row: _Row) -> bool:
        if row.media is None:
            if self.seen:
                return False
            self.texts += 1
            return self.text.add(row.encoded)
        if self.texts:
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

    def taken(self) -> int:
        """Its text rows as their plan runs them now (`PassPlan.taken`), or its rows of images, all."""
        return self.text.taken() if self.texts else len(self.seen)

    def final(self, rows: Sequence["_Row"]) -> PlannedPass["_Row"]:
        """The pass a server runs of the rows it took (`taken`), placed once (`PlannedPass`): its text rows
        as their plan placed them (`PassPlan.final`), or its rows of images a row a window, as long as each
        other, their question and option slots their widest (`Decide._seen_pass`)."""
        if self.texts:
            return self.text.final([row.encoded for row in rows]).over(rows)
        questions = max(len(row.encoded.questions) for row in rows)
        options = max(len(laid.options) for row in rows for laid in row.encoded.questions)
        shape = PassShape(len(rows[0].encoded.tokens), len(rows), questions, options)
        return PlannedPass(tuple(rows), shape, options, None, tuple(range(len(rows))))


@dataclass(frozen=True)
class _DecideScoring[RequestT, PayloadT, AnswerT](
        scoring.Scoring[RequestT, _Row, PayloadT, RowScores, AnswerT]):
    """A `Decide` task's passes as a scoring task's (`dew.inference.scoring.Scoring`): a pass is one
    within the task's budget (`Decide.planned`) over text rows, or one over rows of images as long as each
    other and of alike images (`Images.joined`), which `forward` runs over the weights it is handed;
    `decide` holds no weights. Every scoring of the task, a call's (`RowScoring`) and a server's of Jev
    bodies (`WireScoring`), runs these passes over the same compiled programs."""

    decide: Decide
    passes: PassTokens = field(default_factory=PassTokens, compare=False)
    """The tokens each pass shape's text passes computed and their rows held (`PassTokens.metrics`)."""
    confidence_exit: ConfidenceExit | None = None
    """Where given, every pass stops each row's passes on its own answers (`Decide.scoring`)."""

    @property
    def model(self) -> DecisionModel:
        """The decision's model, whose weights every pass reads (`ModelScoring.model`)."""
        return self.decide.model

    def metrics(self) -> dict[str, float]:
        """Its passes' share of their tokens its rows held (`PassTokens.metrics`), as its server reports it
        (`dew.inference.scoring.Metered`)."""
        return self.passes.metrics()

    def planned(self) -> "_WirePlan":
        return _WirePlan(self.decide)

    def forward(self, variables: Variables, rows: Sequence[_Row]) -> list[RowScores]:
        # The server chose these rows as one pass and placed them once (`planned`, `_WirePlan.final`), so
        # they run as placed, over the weights it hands the pass; the task's compiled forwards are kept
        # across passes.
        planned = self._placed(rows)
        if planned.rows[0].media is None:
            return self.decide._pass(planned.over([row.encoded for row in planned.rows]), variables,
                                     counted=self.passes, confidence_exit=self.confidence_exit)
        return self.decide._seen_pass(planned, variables, counted=self.passes,
                                      confidence_exit=self.confidence_exit)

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
        # The text passes' programs (`Decide.pass_shapes`); a pass of images compiles on its first.
        return self.decide.compile_scoring(variables, confidence_exit=self.confidence_exit)

    def compile_passes(self, variables: Variables, passes: Sequence[Sequence[_Row]]) -> tuple[PassShape, ...]:
        # Each text pass's program as its plan placed it (`Decide.compile_passes`); a pass of images compiles
        # on its first.
        texts = [planned.over([row.encoded for row in planned.rows])
                 for planned in map(self._placed, passes) if planned.rows[0].media is None]
        return self.decide.compile_passes(variables, texts, confidence_exit=self.confidence_exit)


@dataclass(frozen=True)
class RowScoring(_DecideScoring[_Row, None, np.ndarray]):
    """A `Decide` task's laid-out rows as a scoring task (`dew.inference.scoring.Scoring`): each request one
    row (`Decide._encoded`, with its images where it holds any, `Decide._shown`), answered by its raw
    `[Q, K]` logits, the passes a server of Jev bodies runs (`Decide.logits`, `Decide._rows_scored`)."""

    def admit(self, request: _Row) -> scoring.ScoringRequest[_Row, None]:
        return scoring.ScoringRequest((request,), None)

    def answer(self, payload: None, outputs: Sequence[RowScores]) -> np.ndarray:
        return outputs[0].logits


@dataclass(frozen=True)
class WireScoring(_DecideScoring[Mapping[str, object], _Admitted, dict[str, JSON]]):
    """A `Decide` task as a scoring task of Jev request bodies (`dew.inference.scoring.Scoring`),
    answering each as `Decide.systemone` does under `details`, `strict` and `whole`.

    `admit` parses and lays out a body, refusing what Jev would refuse, a body the layout could
    answer only by cutting it under `whole` included; `answer` reads a body's answers off its rows'
    logits."""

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
        return {**self.passes.metrics(), **counted}

    def admit(self, request: Mapping[str, object]) -> scoring.ScoringRequest[_Row, _Admitted]:
        decide = self.decide
        state, questions, images, context = decide._read_wire(request, strict=self.strict)
        try:
            if images:
                row, media = decide._shown(state, questions, images, context)
                rows = (_Row(row, media),)
            else:
                rows = tuple(_Row(row) for row in decide._encoded(state, questions, context=context))
        except Refused as refused:
            with self.counting:
                self.counts.dropped(Rejected(refused.reason))
            raise
        usage = usage_of([row.encoded for row in rows])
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
        return scoring.ScoringRequest(rows, _Admitted(questions, tuple(row.encoded for row in rows)))

    def answer(self, payload: _Admitted, outputs: Sequence[RowScores]) -> dict[str, JSON]:
        # Each question's exit pass, where its model reports one, beside its answer outside strict Jev.
        exits = {} if self.strict else {
            laid.name: int(scores.exit_passes[slot])
            for row, scores in zip(payload.rows, outputs, strict=True) if scores.exit_passes is not None
            for slot, laid in enumerate(row.questions)}
        return self.decide._wire_response(
            payload.questions, *self.decide._replied(payload.questions, payload.rows,
                                                     [scores.logits for scores in outputs]),
            details=self.details, exits=exits)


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
    """The media processor a run in `directory` records (`DecideSettings.processor`), read from the copy of
    its source's files the run holds (`processor_files`, `dew.data.text.held_copy`) where it holds one, its
    source its record's, whatever host and whether or not that source stands (row 15383); else from its
    source (`load_processor`)."""
    from dew.data.text import held_copy
    from dew.interop.pretrained import load_processor
    from dew.registry import trust_sources, trusts_source

    source = settings.processor
    assert source is not None
    copied = None if settings.processor_files is None else held_copy(directory, settings.processor_files)
    if copied is None:
        return load_processor(source, backbone)
    if source.remote_code and trusts_source(source.name):
        trust_sources((copied,))
    loaded = load_processor(replace(source, name=copied, revision=None), backbone)
    return None if loaded is None else replace(loaded, source=source, files=settings.processor_files)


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
                payload = image.split(",", 1)[1] if image.startswith("data:") else image
                try:
                    raw = base64.b64decode(payload, validate=True)
                except binascii.Error as error:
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
             fork_depth: int = 1, joint_forks: bool = False) -> DecisionInputs:
    """The `DecisionInputs` of a batch of packed windows (`PackedRows`), each
    holding at most the rows its read declares (`tokens_bound`, `SegmentBound`: the most a window
    of the read holds, which it measured), else `max_segments` (the objective's bound), the questions'
    spans in each row's context where
    `spans_in_context` (`SegmentLayout.spans_in_context`), each row's block the whole row where
    `whole_blocks` (`whole_blocks_of`), its rows read in their streams as their layout's `attention`
    says (`Layout.attention`), its documents' chains at most `fork_depth` long and each row's read
    together where `joint_forks` (`dew.decision.shared_state.fork_depth`, `Forks.joint`)."""
    def array(name: str) -> jax.Array:
        return jnp.asarray(batch[name])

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
