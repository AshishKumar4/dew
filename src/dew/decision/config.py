"""The decision run, as one typed record: a decision model fine-tuned on a
table of labelled text, as `laya-train --data tickets.csv` does.

By default the run starts from Laya's released English checkpoint, encoder
and head. `pretrained` names another: a Laya-style repository (one with an
`rl_agent_config.json`), or any Hugging Face model, whose head is then drawn
fresh, with `lora` to train an adapter in place of the whole model. A fresh
head is Laya's, reading the layout the backbone's order asks for, or with
`head` the joint schema head, reading every question of an example in one
row (`SegmentLayout.joint_row`). Its data is a chain through `decisions` over a table, or `mixture`'s over a
mixture manifest whose sets contribute their recorded shares, and its validation the rows a
`holdout` keeps or a store's own split; validation scores them, and after training they fit the
temperatures the
task divides its logits by, saved into the run, so `Decide.from_run` and
`dew.pipeline` answer calibrated. A question type's temperature needs ten
held-out answers and a bucket's 2000, Laya's floors.
"""

from __future__ import annotations

import dataclasses
import functools
import os
from collections.abc import Mapping
from typing import TYPE_CHECKING, Annotated, ClassVar, Literal

import jax
import jax.numpy as jnp

from dew._records import integer, number, record
from dew.config import DecoderRunConfig, MetricConfig, ObjectiveConfig, Prepared
from dew.data.pipeline import Dataset, cut_unit
from dew.decision.data import SCHEDULE_MIXTURE, made_by
from dew.decision.head import DecisionHead, JointSchemaHead, LabelReadout
from dew.decision.laya import LAYA
from dew.decision.layout import (
    Framing,
    Instructions,
    Labels,
    Layout,
    OptionText,
    Reads,
    RowOrder,
    RowSegment,
    Schema,
    SplitAt,
    default_layout,
    layout_writing,
    per_question,
)
from dew.decision.model import DecisionModel, state_width
from dew.decision.objective import DecisionObjective
from dew.decision.renderer import Unit
from dew.decision.rows import option_width
from dew.decision.scoring import default_metrics
from dew.decision.task import Decide
from dew.inputs.condition import ConditionEncoder
from dew.inputs.spec import TextCondition
from dew.nn.backbones.decoder_block import RematPolicy, remat_policy
from dew.nn.cross_attention import ContextEncoder, CrossAttention, SharedCrossAttention
from dew.nn.protocols import RematChoosing
from dew.optim import OptimConfig
from dew.registry import ModelConfig, class_record, dtype_name, encoders, from_record, record_argument
from dew.state import TrainState

if TYPE_CHECKING:
    from dew.checkpoints import Checkpoints
    from dew.data.dataset import Loader


def _data_summary(dataset: Loader) -> Mapping[str, object]:
    """What a decision run's data left out or cut, as its data counters count them: the rows each layout
    refused by reason, the rows and tokens each cut removed, and the draws of "none of the above" declined."""
    found: dict[str, object] = {}
    # The rows each layout refused, by reason, and the rows and tokens each cut removed, of the
    # rows it delivered and the tokens of those it refused, as the run's data counters count them
    # (`Layout.refusal`, `Encoded.cuts`, `Rejected.cut`).
    for reason in ("unfit", "options_alike"):
        refused = {name: counter.refused.get(reason, 0) for name, counter in dataset.counts.items()}
        refused["held out"] = sum(counter.refused.get(reason, 0)
                                  for counter in dataset.validation_counts.values())
        if any(refused.values()):
            found[reason] = refused
    cut = {name: {kind: {"examples": counter.cut_examples[kind], "rows": counter.cut_rows[kind],
                         "removed": counter.cut_removed[kind], "refused": counter.refused_cut[kind],
                         "unit": cut_unit(kind)}
                  for kind in {**counter.cut_rows, **counter.refused_cut}}
           for name, counter in {**dataset.counts, **{f"{name} (held out)": counter for name, counter
                                                       in dataset.validation_counts.items()}}.items()
           if counter.cut_rows or counter.refused_cut}
    if cut:
        found["cut"] = cut
    # The rows whose "none of the above" a training read declines where it draws it, by why their
    # layout refuses it (`FittedRow.declined`); each such read trains on the row as it was admitted.
    declined = {name: dict(counter.declined) for name, counter in dataset.counts.items()
                if counter.declined}
    if declined:
        found["none_of_the_above_declined"] = declined
    return found


@dataclasses.dataclass(frozen=True)
class JointShape:
    """The sizes of the joint schema head (`JointSchemaHead`), its own defaults.

    Its input width is the backbone's, which the run reads from the model.
    """

    width: int = JointSchemaHead.width
    routing_layers: int = JointSchemaHead.routing_layers
    layers: int = JointSchemaHead.layers
    heads: int = JointSchemaHead.heads
    feedforward: int = JointSchemaHead.feedforward


@dataclasses.dataclass(frozen=True)
class Letters:
    """The letter readout (`LabelReadout`): each option scored by the backbone's own logit at its
    label's token, read at the row's answer cue, as a slot release reads it; its rows lettered as
    `labels` letter them, each label one token of the run's tokenizer: where `labels` names none,
    the first `count` of `LABEL_NAMES` the tokenizer spells as one token (`Labels.spelled`). The head
    holds `count` labels, and its rows letter no more: a question of more options, one the
    objective's none-of-the-above adds among them, is refused where its row is laid out. `untied`
    gives each label a trainable output row of its own, drawn from the backbone's."""

    labels: Labels = dataclasses.field(default_factory=Labels)
    count: int | None = None
    """The labels the head holds; None resolves them from the run: the most options a question of its
    data asks (its `slots` facts, training's and validation's), one more where its objective adds "none
    of the above", or where the data states none, every label its tokenizer spells as one token."""
    untied: bool = False


@dataclasses.dataclass(frozen=True)
class RowBudgets:
    """How a decision run lays its rows out over the layout its release or fresh head reads
    (`SegmentLayout`): each field one of the layout's own, by its name, which the run sets on that layout
    where it states it, and None keeps the layout's own (`_budgeted`). The layout's fields its head and
    backbone derive (its form, labels and blocks) are no run's to state."""

    max_len: int | None = None
    """The row's length in tokens; None keeps the checkpoint's (Laya's 512) or the layout's own."""
    head_max_len: int | None = None
    """The tokens the question and its options may share, a declared cut; None
    keeps the checkpoint's (Laya's release declares 192) or a fresh head's,
    which keeps every question whole. Each row it cuts is counted in the run's
    data counters, and a row whose cut leaves two options alike is refused."""
    option_tokens: int | None = None
    """The most tokens one option keeps, in a layout of one row per question, a
    declared cut counted as `head_max_len`'s is; None keeps the checkpoint's
    (Laya's 48) or a fresh head's, each option whole."""
    max_state_tokens: int | None = None
    """The most tokens a joint row's state keeps, whatever room `max_len` leaves
    it: a row is its state, cut to this, and its schema, so a large schema
    (a hundred options, or a document's many hypotheses) fits under a `max_len`
    set for it without lengthening every other row's state. None lets the
    state fill the row."""
    segments: Annotated[tuple[RowSegment, ...], record_argument(tuple[RowSegment, ...])] | None = None
    """The row's parts in order, as its layout reads them. A joint row's user turn
    (`SegmentLayout.segments`): the schema first, or read as the row's context through the run's context
    layers (`DecisionRunConfig.context`, `Schema(stream="context")`), its `CrossContext.length` holding
    the whole schema. A question row's text (`SegmentLayout.segments`): its instructions, option lines
    and answer cue beside the state, the question first or the state first, its blocks following that order
    (`SegmentLayout.blocks`). None keeps the layout's own, the release's turn."""
    reads: Annotated[Reads, record_argument(Reads)] | None = None
    """Which of the row's streams each reads (`Reads`), where its `segments` name a stream of the row's
    own (`Schema(stream=...)`, `Instructions(stream=...)`): two streams in one pass, the state reading
    the schema and the schema itself alone, are its table. None reads the row in order."""
    parallel: bool | None = None
    """Whether a question row reads its options in parallel, each at positions of its own after the
    question (`SegmentLayout.parallel`), which a head that reads option slots needs. None keeps the
    layout's own."""
    shared_state: int | None = None
    """The most questions a row asks over one copy of their request's state, each read as its own row reads
    it (`SegmentLayout.shared_state`), 1 a row a question. None keeps the layout's own: as many as a row
    holds, where the backbone and head read each question as its own row."""
    siblings: bool | None = None
    """Whether a question of a row over one state also reads the questions before it in the row, whole
    (`SegmentLayout.siblings`). None keeps the layout's own, each reading the state and itself."""
    unit: Unit | None = None
    """How a question row's `segments` encode their text, piece by piece or whole
    (`SegmentLayout.unit`). None keeps the layout's own, piece by piece."""
    order: RowOrder | None = None
    """The order a question row's own text writes its parts in (`SegmentLayout.order`): the state
    first, the question first, or the state, the question and the state again (`re_read`), each part as
    the built-in row writes it. None keeps the layout's own, a causal backbone's state first."""
    split: SplitAt | None = None
    """Where a question row splits into its blocks, where its backbone reads blocks (a
    block_bidirectional `--source.attention`, `SegmentLayout.split`): at its second part, a
    question-first row's state; at its question; or nowhere, the whole row one block its backbone
    reads both ways (`whole`). None keeps the layout's own law."""
    framing: Framing | None = None
    """How a joint row frames itself as a conversation (`Framing`): its system message, the
    assistant's prefill, the reasoning switch, a Jinja chat template in place of the tokenizer's
    own, and the template's other variables; recorded with the run's layout, so the run reloads it.
    None keeps the layout's own, the tokenizer's template with thinking off."""


@dataclasses.dataclass(frozen=True)
class CrossContext:
    """The layers of a decision run's backbone that read each example's context (`Example.context`)
    through gated cross-attention, and how: the context encoded as `encoder` says or by a configured
    `text` encoder, the blocks training from zero gates beside the head, the loaded backbone frozen
    (`Pretrained.with_cross_attention`) unless `frozen` is off, with the run's `lora` its adapter beside
    them."""

    layers: tuple[int, ...]
    """The backbone layers that read the context."""
    frozen: bool = True
    """Whether the context layers freeze the backbone beside their blocks, which then train alone with
    the head; off, they freeze nothing more, so the backbone trains as the run trains it: whole, a full
    fine-tune, or through its `lora` adapter over the frozen base."""
    length: int = 256
    """The most tokens of an example's context the cross-attention reads; a longer context keeps its
    first tokens, the cut counted in the run's data report (`data/cut/<corpus>/context`), as a served
    request's is stated in its answer (`usage.context_kept`)."""
    encoder: ContextEncoder = "table"
    """How a context becomes the states its cross-attention reads (`DecisionModel.context_encoder`): the
    backbone's token table, or the backbone's own pass over it."""
    text: TextCondition | None = None
    """A configured encoder of the context in place of the backbone's own (`DecisionModel.context`): a
    registered encoder of text into states (`char_table`, `clip_text`, `t5`) and its checkpoint, as a
    diffusion run's text condition names one, computing in the run's dtype, its tokenization the
    context's, each row's context encoded alone, its states read by the cross-attention at its own width,
    its weights frozen unless the run trains them (`DecisionRunConfig.context_text_trained`)."""
    form: Literal["idefics", "shared"] = "idefics"
    """The block each context layer runs: IDEFICS's gated block, an attention and a feed-forward of its
    own drawn beside the layer (`CrossAttention`), or the layer's own attention reading the context
    behind a gate it adds, the only weights the form draws (`SharedCrossAttention`)."""

    def __post_init__(self) -> None:
        text = self.text
        if text is not None and (text.field, text.unconditional) != (TextCondition.field,
                                                                     TextCondition.unconditional):
            raise ValueError("a decision's context encoder reads the row's context field and has no "
                             "unconditional branch; its text's field and unconditional are a diffusion run's")
        if text is not None:
            # The states context layers read are a text's (`TextContext`, keyword `textcontext`): an encoder
            # of another input, or a denoiser's conditioner, is refused by its declarations, before any build.
            kind = encoders[text.encoder]
            if not kind.reads_captions or kind.keyword != ConditionEncoder.keyword:
                raise ValueError(f"the context's text encoder {text.encoder} encodes no text into the states "
                                 "context layers read; name one that does (char_table, clip_text, t5)")


@dataclasses.dataclass(frozen=True)
class DecisionRunConfig(DecoderRunConfig):
    """A run, plus the decision objective's own knobs."""

    RESUMABLE: ClassVar[tuple[str, ...]] = (*DecoderRunConfig.RESUMABLE, "calibrate")
    BUILT: ClassVar[tuple[str, ...]] = (*DecoderRunConfig.BUILT, "option_text")
    UNSEEDED: ClassVar[str] = SCHEDULE_MIXTURE

    objective: ObjectiveConfig = dataclasses.field(
        default_factory=lambda: ObjectiveConfig(functools.partial(DecisionObjective)))
    """The decision objective and its arguments: its scoring rule (`loss`),
    label smoothing, option shuffling and none-of-the-above rate."""
    optim: OptimConfig = dataclasses.field(default_factory=lambda: OptimConfig(lr=2.5e-5))
    # Its compute dtype is the run's numerics' (`TrainerConfig.precision`) unless its record states one.
    model: ModelConfig = dataclasses.field(
        default_factory=DecoderRunConfig.transformer_model)
    pretrained: str = LAYA
    """A Laya-style repository, read whole, or a Hugging Face model, read as the backbone."""
    subfolder: str | None = None
    """The checkpoint's folder inside a repository that bundles several, such as `multilingual`."""
    revision: str | None = None
    remat: str | None = None
    """A `REMAT_POLICIES` name for the loaded backbone's layers, applied before
    looping and LoRA. The trainer's fitting ladder starts here; a policy
    outside `DECODER_REMAT` cannot climb. `none` clears the checkpoint's policy: the backbone states no
    recomputation, which the trainer's remat then decides alone (`TrainerConfig.remat`: its `none` recomputes
    nothing, its `auto` plans a rung where the step does not fit). None keeps the checkpoint's policy."""
    head: JointShape | Letters | None = None
    """The head drawn over the backbone: the joint schema head, which then reads the joint layout, or
    the letter readout of the backbone's own logits (`Letters`), over lettered rows; None draws
    Laya's head over a fresh backbone and reads a decision release's own over its. Over a decision
    release, a finished run's among them, it is drawn over the release's backbone alone
    (`PretrainedDecision.backbone`), the release's head, layout and calibration set aside."""
    calibrate: bool = True
    """Fit the task's temperatures on the held-out rows after training."""
    rows: RowBudgets = dataclasses.field(default_factory=RowBudgets)
    """How the run lays its rows out over its layout (`RowBudgets`), each budget it leaves None the
    layout's own."""
    option_text: OptionText | None = None
    """How a question row writes a choice's option (`SegmentLayout.option_text`): its key and
    description (`named`, as Laya's release reads its rows), or its description alone (`described`).
    None keeps the layout's own, a release's named and a fresh head's described, which its record holds
    as the build resolved it (`layout_writing`); a run that leaves it None and resumes takes the saved
    run's (`BUILT`, `RunConfig.resumed`). A run saved before this field reads `named`, as it ran, and one
    whose record holds None the writing its checkpoint's layout states
    (`dew.config.earlier.earlier_option_text`, `earlier_checkpointed`). A joint row
    names each option by its key beside its description in its schema, the named writing, and has no
    other."""
    context: CrossContext | None = None
    """The backbone layers that read each example's context and how (`CrossContext`); None reads no
    context but the one a saved run or release it starts from carries."""
    context_text_trained: bool = False
    """Whether a configured context encoder's weights train with the run, else held frozen and run
    forward alone, as a diffusion run's text encoders are: the run's own (`CrossContext.text`), or the one a
    saved run or release it starts from carries (`PretrainedDecision.context`), whose context layers it
    states none of."""
    @classmethod
    def earlier_checkpointed(cls, record: Mapping[str, object], checkpoints: Checkpoints
                             ) -> Mapping[str, object]:
        """A saved decision run's record (`earlier_run`'s) whose option text is None, which a Dew before row
        3867 recorded where the run left it to its layout: the writing the layout its last checkpoint in
        `checkpoints` (its tiers, as the run keeps them) records wrote (`layout_writing`), so a resume writes
        its rows as it did, whatever a later Dew's layout leaves; as it is where no checkpoint records one (a
        run that trained no step, or a layout no record described), whose writing its build resolves again
        (`RunConfig.check_resume`). Carried to 1.0 (ledger 1552)."""
        from dew.inference.tasks import saved_artifact

        named = class_record(record)
        if named is None or "option_text" not in named[1] or named[1]["option_text"] is not None:
            return record
        # The same step whose weights and cursor this build restores, even if another save lands.
        step = checkpoints.latest
        if step is None:
            return record
        artifact = saved_artifact(checkpoints, step)
        laid = artifact.get("layout") if artifact is not None else None
        if not isinstance(laid, Mapping):
            return record
        writing = layout_writing(from_record(Layout, laid))
        return {**record, "fields": {**named[1], "option_text": writing}}

    def pinned(self) -> DecisionRunConfig:
        """This run with its Hub sources at their commits (`RunConfig.pinned`), its backbone's `revision`
        among them (`SourceReference.pinned`), so its record names the commit it read."""
        from dew.interop.sources import SourceReference

        if (resumed := self.resumed_run()) is not None:
            # A resume's source pinned as its record names it, its source read nowhere.
            return super().pinned().pinned_as_resumed(resumed, "source.step", "revision")
        run = super().pinned().with_pinned_run(self.pretrained)
        revision = SourceReference(self.pretrained, self.revision, self.subfolder).pinned().revision
        return run if revision == self.revision else dataclasses.replace(run, revision=revision)

    def _context_derived(self, dtype: str) -> Mapping[str, object]:
        """The objective's context arguments: how its backbone encodes a row's context, or the encoder a
        run configures (`CrossContext.text`, built in the run's compute `dtype`) and whether its weights
        train (`context_text_trained`, which `build_run` reads as well for an encoder its start carries)."""
        if self.context is None:
            return {}
        if self.context.text is None:
            return {"context_encoder": self.context.encoder}
        built = self.context.text.build(dtype=dtype_name(jnp.dtype(dtype)))
        return {"context_encoder": built.encoder, "context_trained": self.context_text_trained}

    def _refuse_unread_context(self) -> None:
        """Refuse a row whose questions are read as its context (`Schema(stream="context")`,
        `Instructions(stream="context")`) in a run that reads no context."""
        in_context = any(isinstance(segment, (Schema, Instructions)) and segment.stream == "context"
                         for segment in self.rows.segments or ())
        if in_context and self.context is None:
            raise ValueError("a row whose questions are read as its context is read by context layers; state "
                             "the run's context (CrossContext)")

    def _context_blocks(self, context: CrossContext, configured: ConditionEncoder | None
                        ) -> CrossAttention | SharedCrossAttention:
        """The context layers the run draws (`CrossContext.form`), reading a configured encoder's states at
        its own width (`ConditionWork.features`), else the backbone's; a shared layer reads them at the
        backbone's."""
        if context.form == "shared":
            # The layer's own attention reads the context at the backbone's width, a configured encoder's
            # states among them where they are that wide; the layer refuses any other width.
            return SharedCrossAttention(context.layers, context.length)
        features = None if configured is None else state_width(configured)
        return CrossAttention(context.layers, context.length, context_features=features)

    def _layer_remat(self) -> RematPolicy | None:
        """The backbone's layer remat the run configures (`remat`), None for none or a source's own."""
        return None if self.remat in (None, "none") else remat_policy(self.remat)

    def build_run(self) -> Prepared:
        """The objective over the backbone `pretrained` names, on the table's
        or the mixture's rows, scored on the held-out ones, which calibrate the
        run after it trains. The checkpoint decides the backbone; the model
        flags choose only its compute dtype (its attention kernel the run's, `diagnostics.kernels`);
        `trainer.precision.dtypes.params` chooses the stored dtype of a checkpoint it trains
        (`RunConfig.source_keywords`). `remat` chooses its layer recomputation before looping or
        attaching LoRA."""
        from dew.interop import Pretrained

        self.sourced_model()
        decided = sorted(set(self.model.fields) - {"dtype"})
        if decided:
            raise ValueError(f"the run's model sets {decided}, which {self.pretrained} decides; only dtype "
                             "is a choice")
        dtype = self.compute_dtype()
        budgets = self._row_fields()
        self._refuse_unread_context()
        own = self.resumed_own()
        if own is not None:
            # Resumed, the run trains the model and task its own step declares, its tokenizer the copy it
            # holds: its source neither read nor exported (row 15383).
            return self._prepared(self.objective.build(
                backbone=Decide.resumed(own, self._layer_remat()), **self.exit_settings(),
                context_trained=self.context_text_trained), release=False, assumed=frozenset())
        derived: dict[str, object] = dict(self._context_derived(dtype))
        from dew.decision.slot_source import reads_blocks
        from dew.decision.sources import PretrainedDecision

        frozen = self.lora is not None or (self.context is not None and self.context.frozen)
        start = Pretrained.load(self.pretrained, subfolder=self.subfolder, revision=self.revision,
                                dtype=dtype,
                                **self.source_keywords(frozen=frozen))
        if isinstance(start, PretrainedDecision) and self.head is not None:
            # A head drawn over a release's backbone, its head, layout and calibration set aside, its
            # rows laid out by the release's tokenizer.
            derived["tokenizer"] = start.decision_tokenizer
            start = start.backbone()
        release = isinstance(start, PretrainedDecision)
        # A configured context encoder trains as the run says, the run's own (`_context_derived`) or the one a
        # saved run or release it starts from carries (`PretrainedDecision.context`).
        if isinstance(start, PretrainedDecision) and start.context is not None:
            derived["context_trained"] = self.context_text_trained
        elif self.context_text_trained and (self.context is None or self.context.text is None):
            raise ValueError("--context-text-trained trains a configured context encoder, which neither the "
                             "run (its context's text) nor its start carries")
        # Whether a fresh head's rows lie in blocks, as the loaded checkpoint and the run declare it.
        blocked = not release and reads_blocks(start.config, self.source.overrides())
        # The backbone's own transformations, a release's as a fresh backbone's: its head and layout
        # stay as the release states them.
        if self.remat is not None:
            if not isinstance(start.model, RematChoosing):
                raise ValueError(f"--remat chooses a decoder's layer policy (RematChoosing), which "
                                 f"{type(start.model).__name__} does not support")
            start = dataclasses.replace(start, model=start.model.with_remat(self._layer_remat()))
        start = self.looped(start)
        if self.context is not None:
            # Drawn from a key of their own, apart from the adapter's and the head's.
            encoder = derived["context_encoder"]
            configured = encoder if isinstance(encoder, ConditionEncoder) else None
            start = start.with_cross_attention(self._context_blocks(self.context, configured),
                                               key=jax.random.fold_in(jax.random.key(self.trainer.key), 1),
                                               frozen=self.context.frozen)
        start = start if self.lora is None else start.adapt(self.lora, key=self.trainer.key)
        assumed = start.assumed if isinstance(start, PretrainedDecision) else frozenset()
        if isinstance(start, PretrainedDecision):
            # A release lays its rows out as it states, its blocks where its overrides read them; the run
            # trains the model's own tree, its projections unpacked (`Decide.released`).
            start = Decide.released(start)
            derived["layout"] = _budgeted(start.layout, budgets)
        else:
            derived.update(self._fresh_head(start, blocked, budgets))
        objective = self.objective.build(backbone=start, **derived, **self.exit_settings())
        return self._prepared(objective, release=release, assumed=assumed)

    def _prepared(self, objective, *, release: bool, assumed: frozenset[str]) -> Prepared:
        """The run over `objective`, its data compiled and summarized, scored on its held-out rows, which
        calibrate it after it trains (`build_run`): `release` and `assumed` as its capacities read them."""
        assert isinstance(objective, DecisionObjective), "a decision run's objective is a DecisionObjective"
        summary: dict[str, object] = {"pretrained": self.pretrained,
                                      "capacities": self._capacities(objective, release, assumed)}
        # A mixture's weights and the manifest it was made by, as the chain states them (`Dataset.facts`).
        facts = self.chain().facts()
        if "mixture_weights" in facts:
            weights = record(facts["mixture_weights"], "mixture_weights")
            summary["mixture"] = {name: value for name, value in weights.items()
                                  if number(value, f"mixture_weights.{name}") > 0}
            made = made_by(facts)
            if made is not None:
                summary["made"] = made
        # Compiled once: `train` reads the run's length and cadences off this loader and trains on it.
        dataset, held = self.compiled(objective.data(), self.chain(), self.validation)
        summary["records"] = dataset.records
        summary.update(_data_summary(dataset))

        def calibrate(state: TrainState, directory: str) -> None:
            """Fit the task's temperatures on the held-out rows; process zero saves them into the run."""
            task = objective.pipeline(state)
            assert isinstance(task, Decide), "a decision objective's task is a Decide"
            assert held
            # The first held-out split the run scores is the one it calibrates on.
            calibrated = dataclasses.replace(task.calibrated(next(iter(held.values()))),
                                             name=os.path.basename(directory))
            if jax.process_index() == 0:
                calibrated.save(directory)

        metrics = self.validation_metrics(validates=bool(held))
        after = calibrate if self.calibrate and held else None
        # The writing the layout resolved, recorded as a pinned source's step is, so a resume writes its
        # rows as the run did whatever a later Dew's layout leaves (`BUILT`, row 3867).
        run = self if self.option_text is not None else dataclasses.replace(
            self, option_text=layout_writing(objective.layout))
        return Prepared(run, objective, dataset, metrics=metrics, summary=summary, after=after,
                        validation=held)

    def _row_fields(self) -> Budgets:
        """The run's budgets of its rows (`rows`) and its option text, by the layout's field names, which
        `_budgeted` sets on the layout the run reads."""
        return {**{field.name: getattr(self.rows, field.name) for field in dataclasses.fields(RowBudgets)},
                "option_text": self.option_text}

    def _fresh_head(self, start, blocked: bool, budgets: Budgets) -> Mapping[str, object]:
        """The head a fresh backbone `start` reads and its rows' layout: the joint schema head, the
        letter readout of its own logits (`Letters`), its labels named by the backbone's tokenizer, or
        Laya's head, over the layout their rows take, in blocks where `blocked` (`_fresh_layout`)."""
        labels, head = None, None
        if isinstance(self.head, JointShape):
            width, head_dtype = DecisionModel.head_size(start.model)
            head = JointSchemaHead(hidden_size=width, dtype=head_dtype, **dataclasses.asdict(self.head))
        elif isinstance(self.head, Letters):
            # Its ids are its labels' under the objective's tokenizer, which lays the rows out too and
            # names the labels it spells as one token each where they name none (`LabelReadout.count`).
            labels, (width, head_dtype) = self.head.labels, DecisionModel.head_size(start.model)
            count = self.head.count if self.head.count is not None else self._options()
            head = LabelReadout(features=width, label_ids=(), untied=self.head.untied, dtype=head_dtype,
                                count=count or 0)
        # Lettered rows lie one question to a row, as the backbone's order asks.
        one_question = (DecisionHead if head is None else head).one_question or labels is not None
        layout = _fresh_layout(start.model.causal, one_question, budgets, blocked, labels)
        return {"layout": layout} if head is None else {"head": head, "layout": layout}

    def _capacities(self, objective: DecisionObjective, release: bool,
                    assumed: frozenset[str]) -> Mapping[str, Mapping[str, object]]:
        """Each capacity the run's rows take and where it came from, beside the cuts it causes
        (`summary["cut"]`): the row's window in tokens, stated, the release's, or the layout's default;
        a question layout's question and option budgets, stated, the release's, Laya's where the
        release states none (`assumed`, `LAYA_BUDGETS`), or whole; the context the cross-attention
        reads, where it reads one; and the labels a letter readout holds, stated, from the data's
        questions, or every label the tokenizer letters."""
        layout = objective.layout
        found: dict[str, dict[str, object]] = {"window": {
            "tokens": layout.max_len,
            "from": "stated" if self.rows.max_len is not None else "release" if release else "default"}}
        if per_question(layout):
            for capacity, name in (("question", "head_max_len"), ("option", "option_tokens")):
                held = getattr(layout, name)
                origin = ("stated" if getattr(self.rows, name) is not None else "whole" if held is None
                          else "laya" if name in assumed else "release")
                found[capacity] = {"tokens": held, "from": origin}
        if self.context is not None:
            stated = self.context.length != CrossContext.length
            found["context"] = {"tokens": self.context.length, "from": "stated" if stated else "default"}
        # A lettered layout's labels are named by now, as its head reads them (`Head.labelled`).
        labels = layout.labels if per_question(layout) else None
        named = None if labels is None else labels.names
        if isinstance(self.head, Letters) and named is not None:
            origin = ("stated" if self.head.count is not None else "data" if self._options() is not None
                      else "tokenizer")
            found["labels"] = {"count": len(named), "from": origin}
        return found

    def _options(self) -> int | None:
        """The most options a question of the run's data asks, as every dataset it reads states them
        (`slots`), training's and validation's, with "none of the above" where its objective adds it;
        None where any dataset leaves it unknown until it is read, so a split the run has not measured
        never takes fewer labels than it asks."""
        datasets = [self.chain(), *([] if self.validation is None else
                                    self.validation.values() if isinstance(self.validation, Mapping)
                                    else [self.validation])]
        stated = [record(dataset.facts().get("slots", {}), "slots").get("options")
                  if isinstance(dataset, Dataset) else None for dataset in datasets]
        if any(value is None for value in stated):
            return None
        widest = {"options": max(integer(value, "slots.options") for value in stated)}
        # The objective's arguments as it builds them: those the run states over those it recorded defaulted.
        fields = {**self.objective.defaults, **self.objective.field_records}
        rate = number(fields.get("none_of_the_above") or 0.0, "none_of_the_above")
        fewest = integer(fields.get("none_of_the_above_options") or 0, "none_of_the_above_options")
        return option_width(widest, rate, fewest)

    def default_metrics(self, *, validates: bool) -> tuple[MetricConfig, ...]:
        """The task's own held-out suite (`default_metrics`), where the data holds held-out rows."""
        if not validates:
            return ()
        return tuple(MetricConfig(functools.partial(type(metric))) for metric in default_metrics())


type Budgets = dict[str, int | bool | str | Framing | Labels | tuple[RowSegment, ...] | None]
"""A run's fields of a row's layout, by the layout's field names (`_budgeted`)."""

def _fresh_layout(causal: bool, one_question: bool, budgets: Budgets, blocked: bool = False,
                  labels: Labels | None = None) -> Layout:
    """The layout a fresh head reads (`default_layout`), with the run's `budgets`, its rows in blocks
    where its backbone's text reads each of a row's blocks whole, as the checkpoint's attention and the
    run's `--source.attention` declare it (`blocked`, `reads_blocks`), not where a checkpoint reads its
    own media so, and lettered by `labels` where the run reads letters, all set at once, so that a
    question row's segments read under the labels they need; a layout whose rows can do neither, a
    joint row of every question, is refused."""
    layout = default_layout(causal, one_question)
    stated = {**({"blocks": True} if blocked else {}), **({} if labels is None else {"labels": labels})}
    if stated and not per_question(layout):
        raise ValueError(f"{type(layout).__name__} lays every question in one row, which lies in no blocks "
                         "and carries no labels; a block_bidirectional --source.attention and the letter "
                         "readout read a question to a row")
    return _budgeted(layout, {**budgets, **stated})


def _budgeted(layout: Layout, budgets: Budgets) -> Layout:
    """`layout` with the `budgets` the run states, each but those left None, which keep the
    layout's own; zero is a budget too (a joint row of no state). A budget the layout has no
    field for is refused: a joint row has no question budget, and a row per question no state
    budget, its state taking what is left. A joint row's schema writes each option named, by its key
    beside its description (`SegmentLayout.options`), so it takes `named` option text as its own and
    refuses `described`."""
    stated = {name: value for name, value in budgets.items() if value is not None}
    if layout.joint and stated.get("option_text") == "named":
        del stated["option_text"]
    if per_question(layout) and "framing" in stated and (
            stated.get("segments", layout.segments) is None):
        raise ValueError("--rows.framing frames a joint row or a question row of --rows.segments; a question "
                         "layout's own row is written as its release writes it, unframed")
    fields = {field.name for field in dataclasses.fields(layout)}
    unknown = sorted(f"--rows.{name.replace('_', '-')}" for name in stated if name not in fields)
    if unknown:
        raise ValueError(f"{', '.join(unknown)} budget a row that {type(layout).__name__} does not lay out")
    return dataclasses.replace(layout, **stated)


__all__ = ["CrossContext", "DecisionRunConfig", "JointShape", "Letters", "RowBudgets"]
