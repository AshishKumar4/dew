"""A decision that reads a context beside its state, through gated cross-attention layers attached to a
pretrained backbone: trained as an adapter, counted in its training work, and served, each request's
answer read from its own context."""

import copy
import dataclasses
import functools
import itertools
from collections.abc import Sequence
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from decision_support import decision_rows
from model_support import attending
from reference_error import as_given, assert_as_exact, widened, without_ynn

from dew.batch import FROZEN, thaw, unboxed
from dew.data.dataset import DataPartition
from dew.data.text import ByteTokenizer
from dew.decision import Choice, Decide, Example
from dew.decision.config import CrossContext
from dew.decision.images import Images
from dew.decision.inputs import DecisionInputs
from dew.decision.layout import SegmentLayout, Specials
from dew.decision.model import DecisionModel
from dew.decision.objective import DecisionObjective
from dew.decision.questions import ChoiceAnswer
from dew.inputs import CharTable
from dew.interop import Pretrained
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.cross_attention import CrossAttention
from dew.nn.multimodal import MultimodalTransformer
from dew.training import Trainer, TrainerAdvanced

pytestmark = pytest.mark.mesh

LLAMA = Path(__file__).parent / "fixtures" / "hf" / "llama-tiny"

ROWS = [("one two three", "a", "a first note, longer than most"),
        ("four five", "b", None),
        ("six seven eight nine", "c", "a second note of some length"),
        ("ten eleven", "a", "third"),
        ("twelve thirteen", "b", "a fourth note"),
        ("fourteen", "c", None)] * 4
"""States, their option, and a note a decision may read beside the state: none for some, each within
`conditioned`'s context."""


SPECIALS = Specials(begin=None, separator=10, marker=0, marker_text="\x00", pad=255)
"""A byte tokenizer's specials, over the fixture's 256-token vocabulary."""

QUESTION = {"pick": Choice("Which one?", ["a", "b", "c"])}

WORDS = ["one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "note", "first"]


def conditioned(segments: int, max_len: int) -> DecisionObjective:
    """A decision over the tiny Llama with fresh cross-attention before its two layers, its context up to 32
    tokens read through the backbone's own pass, its rows laid out by bytes, at most `segments` rows a
    window of `max_len` tokens (a causal backbone's default layout, `state_first_row`), whose contexts' room
    is as many tokens."""
    source = Pretrained.load(LLAMA, dtype="float32")
    return DecisionObjective(source.with_cross_attention(CrossAttention((0, 1), 32), key=0),
                             tokenizer=ByteTokenizer(), specials=SPECIALS, context_encoder="backbone",
                             segments=segments,
                             layout=SegmentLayout.state_first_row(option_text="described", max_len=max_len))


def examples() -> list[Example]:
    return [Example(text, QUESTION, {"pick": label}, context=note) for text, label, note in ROWS]


def in_float64(task: Decide) -> Decide:
    """`task` computing in float64: its backbone, a multimodal one's language model too, and its head,
    over its weights widened (`reference_error.widened`), for a truth under `jax.enable_x64`."""
    backbone = task.model.backbone.clone(dtype=jnp.float64)
    if isinstance(backbone, MultimodalTransformer):
        backbone = backbone.clone(language_model=backbone.language_model.clone(dtype=jnp.float64))
    model = DecisionModel(backbone, task.model.head.clone(dtype=jnp.float64))
    return dataclasses.replace(task, model=model, variables=widened(task.variables))


COMPILED = {}
"""Each model's forward (`DecisionModel.logits`), compiled once without YNNPACK's fusions
(`without_ynn`): the numerical checks here compare two Dew programs."""


def scored(task: Decide, asked: Sequence[tuple[str, str | None]], images=()) -> np.ndarray:
    """The real options' logits of `asked`'s requests, each a state and a context, laid out by `task`
    and collated into one pass (each request's images beside it where given, one request a pass),
    through its model compiled without YNNPACK's fusions."""
    forward = COMPILED.setdefault(id(task.model), without_ynn(task.model.logits))
    if images:
        [(state, context)] = asked
        assert task.processor is not None and task.layout.images
        media = Images.of(task.processor, images, task.processor.image_text())
        [row] = task._encoded(state, QUESTION, media.tokens, context=context)
        inputs = DecisionInputs.collate([row], task.specials.pad, context_length=task.context_length)
        logits = forward(task.variables, inputs, media=media.inputs(task.processor, row))
    else:
        # Laid out as a call over requests lays them out (`Decide.rows`).
        rows = [row for own in task.rows([(state, QUESTION) for state, _ in asked],
                                         contexts=[context for _, context in asked]) for row in own]
        inputs = DecisionInputs.collate(rows, task.specials.pad, context_length=task.context_length)
        logits = forward(task.variables, inputs)
    return np.asarray(logits)[np.asarray(inputs.options)]


def drawn(seed) -> tuple[str, str]:
    """A seed's state and context, of the fixture's words."""
    rng = np.random.default_rng([0xC0E8, int(seed)])
    return " ".join(rng.choice(WORDS, 6)), " ".join(rng.choice(WORDS, int(rng.integers(1, 6))))


def opened(variables, value: float = 1.0):
    """`variables` with every cross-attention gate at `value`, so the blocks' reading joins the stream."""
    tree = thaw(variables)

    def gate(path, leaf):
        return np.full_like(np.asarray(leaf), value) if "alpha_" in str(path[-1]) else leaf

    return {**tree, "params": jax.tree_util.tree_map_with_path(gate, tree["params"])}


def windows_of(objective: DecisionObjective, rows, count: int = 6) -> list[dict]:
    """The first `count` windows `objective`'s data packs of `rows` as its evaluation reads them, in
    order, each window as many rows as its bounds allow."""
    reader = decision_rows(rows, None, rows, objective=objective.data(), tokens=objective.layout.max_len)
    return list(itertools.islice(reader.val(DataPartition()), count))


PACKED_CONTEXT_SEEDS = 128
"""Check 1's declared seeds for packed rows reading their own contexts through the backbone against each row
alone, sized paired (`seeds_for` with the packed windows as `dew_fn`) on armada at its windows
(`PACKED_CONTEXT_WINDOWS`, main 90109fc1ee5, 78 CPU-s the sizing)."""


PACKED_CONTEXT_WINDOWS = {3: 192, 1: 64}
"""The window a packed objective of so many rows a window lays them in (`conditioned`), the fewest tokens
of 64 that hold its longest window of `examples()[:12]` (three rows: 159 tokens, beside 58 of contexts; one:
59, beside 30): a window and its contexts' room padded past them to 512 computed 512 tokens and 512 of
contexts a pass for at most 159 and 58 (1,027 CPU-s a run, train ab953557881)."""


def packed_arms(packed: DecisionObjective, alone: DecisionObjective, rows):
    """The arms of check 1 between `packed`'s windows of `rows` and `alone`'s windows of one row each:
    Dew's, the reference's, the parameters' draw (every cross-attention gate open) and the float64 truth,
    each arm every row's real options' logits through the unmodified objective, keyed by the row's own
    tokens' text and its context's, each question owned by the row the packer placed it in
    (`question_rows`)."""
    from dew.decision.task import laid_out

    windows = {name: windows_of(objective, rows, count=12)
               for name, objective in (("packed", packed), ("alone", alone))}
    assert max(int(np.max(window["segments"])) for window in windows["packed"]) > 1, "no window packed two"

    def scored(objective, batches, variables) -> dict[str, np.ndarray]:
        """Each row's real options' logits, keyed by its tokens' text."""
        forward = COMPILED.setdefault((id(objective.model), "packed"), without_ynn(
            lambda variables, inputs: objective.model.logits(variables, inputs)))
        logits = {}
        for batch in batches:
            inputs = laid_out(batch, objective.bounds.segments, spans_in_context=objective.spans_in_context,
                              attention=objective.layout.attention)
            held = np.asarray(forward(variables, inputs))
            options, owners = np.asarray(batch["options"]), np.asarray(batch["question_rows"])
            # Rows that carry no context read none.
            contexts = np.asarray(batch.get("context_segments", np.zeros((len(owners), 0), np.int32)))
            context = np.asarray(batch.get("context", contexts))
            for window, segments in enumerate(np.asarray(batch["segments"])):
                for row in range(1, int(segments.max()) + 1):
                    own = np.asarray(batch["tokens"])[window][segments == row]
                    read = context[window][contexts[window] == row]
                    asked = owners[window] == row
                    key = b"\0".join(bytes(part.astype(np.uint8)) for part in (own, read))
                    real = options[window][asked]
                    logits.setdefault(key.decode(errors="replace"), held[window][asked][real])
        return dict(sorted(logits.items()))

    def arm(objective, batches):
        return as_given(lambda variables: scored(objective, batches, variables))

    # A draw of every parameter, the backbone's too: `init` alone takes the objective's held checkpoint
    # as its tree, the same at every seed (`Objective.init`), which leaves check 1 one rounding draw; a
    # draw's leaves are its arrays, unboxed of their axes, as a loaded tree's are.
    initialized = jax.jit(lambda key: unboxed(packed.init(key, variables={})))
    wide = copy.copy(alone)
    wide.model = DecisionModel(alone.model.backbone.clone(dtype=jnp.float64),
                               alone.model.head.clone(dtype=jnp.float64), alone.model.context_encoder)

    @as_given
    def truth(variables):
        with jax.enable_x64(new_val=True):
            return scored(wide, windows["alone"], widened(variables))

    def draw(seed):
        return (opened(initialized(jax.random.key(seed))),)

    return arm(packed, windows["packed"]), arm(alone, windows["alone"]), draw, truth


def assert_packed_as_alone(packed: DecisionObjective, alone: DecisionObjective, rows, what: str, seeds: int):
    """Check 1 (over drawn parameters, float64 truth): `packed`'s windows of `rows` decide each row's real
    options as `alone`'s windows of one row each do (`packed_arms`)."""
    dew, reference, draw, truth = packed_arms(packed, alone, rows)
    assert_as_exact(dew, reference, draw, what, seeds=seeds, truth_fn=truth)


@attending("reference")
def test_packed_rows_each_read_their_own_context_through_the_backbone_as_each_does_alone():
    """Rows that carry a context, three packed a window, decide each row's options as the row does in a
    window of its own beside its context alone, through the unmodified objective, its cross-attention
    open (every gate 1): each row's tokens read its own context through the backbone's own pass over each
    context as its own document and no other row's, the real options' logits on par from float64 (check 1,
    over drawn parameters)."""
    packed, alone = (conditioned(segments, PACKED_CONTEXT_WINDOWS[segments]) for segments in (3, 1))
    assert_packed_as_alone(packed, alone, examples()[:12], "packed contexts by backbone",
                           PACKED_CONTEXT_SEEDS)


@dataclasses.dataclass(frozen=True, eq=False)
class Captionless(CharTable):
    """A character table that declares it reads no captions (`ConditionEncoder.reads_captions`)."""

    reads_captions = False


@dataclasses.dataclass(frozen=True, eq=False)
class Conditioning(CharTable):
    """A character table that declares a denoiser's conditioning keyword (`ConditionEncoder.keyword`)."""

    keyword = "conditioning"


@dataclasses.dataclass(frozen=True, eq=False)
class Wide(CharTable):
    """A character table whose states are the tiny Laya backbone's width, 128 features."""

    @classmethod
    def from_pretrained(cls, checkpoint: str = "char_table", **settings) -> "Wide":
        return super().from_pretrained(checkpoint, **{"features": 128, **settings})


def configured(tokens: int = 12, *, trained: bool = False) -> DecisionObjective:
    """A decision over the tiny Llama whose context is encoded by a configured encoder (`CharTable`, a
    character table of 16 features) in place of the backbone's own, read by fresh cross-attention before
    layer 0 at that width, its windows packing rows as a decision's do."""

    table = CharTable.from_pretrained(tokens=tokens, features=16)
    source = Pretrained.load(LLAMA, dtype="float32")
    blocks = CrossAttention((0,), tokens, context_features=16)
    return DecisionObjective(source.with_cross_attention(blocks, key=0), tokenizer=ByteTokenizer(),
                             specials=SPECIALS, context_encoder=table, context_trained=trained)


@attending("reference")
def test_a_context_read_by_a_configured_encoder_trains_saves_and_resumes_exactly(tmp_path):
    """A decision whose context a configured encoder reads (`CharTable`, any `ConditionEncoder`): its
    rows carry the encoder's tokens of the context, its model reads the encoder's states, a step counts
    the encoder's work; a run trains, saves, and its task loads the encoder from the run's record and
    weights and answers as the trained task does, to the bit; a resume reads on exactly. A run's context
    was only ever the backbone's own (6141)."""
    from dew.batch import FROZEN
    from dew.checkpoints import Checkpoints

    objective = configured()
    assert isinstance(objective.inputs.conditions["context"].encoder, CharTable)
    data = decision_rows(examples(), 8, objective=objective.data())
    batch = next(iter(data.train(DataPartition())))
    codes = CharTable.from_pretrained(tokens=12, features=16).tokenize([note for *_, note in ROWS if note])
    notes = {tuple(ids[mask != 0].tolist()) for ids, mask in zip(codes["input_ids"], codes["attention_mask"],
                                                                  strict=True)}
    # Each packed row's context its encoder's tokens of its note (`context_segments`, a row's document).
    context, owners = np.asarray(batch["context"]), np.asarray(batch["context_segments"])
    held = {tuple(row[owned == document].tolist()) for row, owned in zip(context, owners, strict=True)
            for document in set(owned.tolist()) - {0}}
    assert held and held <= notes
    directory = str(tmp_path / "run")
    trainer = Trainer(objective, optax.adam(1e-3), key=0, checkpoints=Checkpoints(directory, keep=2))
    state = trainer.fit(data, steps=2, log_every=1, checkpoint_every=1)
    trainer.checkpoints.wait()
    # Its encoder held frozen (`FROZEN`), as a configured encoder's is unless trained: two steps, the second
    # reaching the encoder past the cross-attention's gate, leave it as drawn and hold no Adam state of it.
    drawn = jax.tree.leaves(objective.model.context.encoder.params)
    held = jax.tree.leaves(state.variables[FROZEN]["context"])
    assert all(np.array_equal(np.asarray(after), np.asarray(before))
               for after, before in zip(held, drawn, strict=True))
    assert "context" not in state.variables["params"]
    trained = objective.pipeline(state)
    loaded = Decide.from_run(directory)
    assert isinstance(loaded.model.context.encoder, CharTable)
    for context in ("a first note", "ten"):
        got = loaded("one two three", QUESTION, context=context)["pick"].probabilities
        want = trained("one two three", QUESTION, context=context)["pick"].probabilities
        np.testing.assert_array_equal(np.asarray(got), np.asarray(want))
    again = Trainer(configured(), optax.adam(1e-3), key=0, checkpoints=Checkpoints(directory, keep=2),
                    advanced=TrainerAdvanced(data_resume="exact"))
    resumed = again.fit(dataclasses.replace(data, resume="exact"), steps=3, log_every=1, checkpoint_every=1)
    # Every weight, the encoder's among them, and the optimizer's state as a run of three steps leaves them.
    whole = Trainer(configured(), optax.adam(1e-3), key=0).fit(data, steps=3, log_every=1)
    # The encoder's weights held frozen, as a configured encoder's are unless trained (`context_trained`).
    assert "context" in resumed.variables[FROZEN]
    for got, want in zip(jax.tree.leaves((resumed.variables, resumed.opt_state)),
                         jax.tree.leaves((whole.variables, whole.opt_state)), strict=True):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(want))
    # A note longer than the encoder's own width is cut by its tokenization, and the cut is counted.
    note = "a note longer than twelve characters"
    [row] = loaded._encoded("one two three", QUESTION, context=note)
    assert (row.context_given, row.cuts["context"]) == (1 + len(note), 1 + len(note) - 12)


@attending("reference")
def test_a_clip_context_encoder_trains_serves_and_counts_each_rows_context_alone():
    """A decision whose context a pretrained text tower reads (`CLIPText`, 77 tokens a text): a window of
    hundreds of context positions reaches it a row's context at a time, each at the tower's own width, so a
    step trains and a request is answered; its work is the tower's over each row's context alone
    (`conditioning_flops`), not over a window's contexts together. A window's whole context reached the
    tower past its 77 positions, and its work was counted over the window (theme 22's head review)."""
    from test_text_encoders import TINY

    from dew.interop.encoders import CLIPText

    tower = CLIPText.from_pretrained(str(TINY))
    width = tower.conditioning_flops(tower.tokenize([""])).features
    source = Pretrained.load(LLAMA, dtype="float32")
    blocks = CrossAttention((0,), 16, context_features=width)
    objective = DecisionObjective(source.with_cross_attention(blocks, key=0), tokenizer=ByteTokenizer(),
                                  specials=SPECIALS, context_encoder=tower)
    data = decision_rows(examples(), 8, objective=objective.data())
    batch = next(iter(data.train(DataPartition())))
    assert np.asarray(batch["context"]).shape[1] > 77
    owners = np.asarray(batch["context_segments"])
    alone = sum(tower.conditioning_flops(tower.tokenize([""]) | {
        "attention_mask": (np.arange(77)[None, :] < np.sum(row == document)).astype(np.int32)}).flops
        for row in owners for document in set(row.tolist()) - {0})
    assert alone > 0 and objective._encoder_flops(batch) == alone
    # Frozen, as it is unless trained, the tower runs forward alone: a step counts its work once where a
    # trained one counts three passes.
    trained = DecisionObjective(source.with_cross_attention(blocks, key=0), tokenizer=ByteTokenizer(),
                                specials=SPECIALS, context_encoder=tower, context_trained=True)
    assert trained.training_flops(None, batch) - objective.training_flops(None, batch) == 2 * alone
    state = Trainer(objective, optax.adam(1e-3), key=0).fit(data, steps=1, log_every=1)
    task = objective.pipeline(state)
    assert set(task("one two three", QUESTION, context="a first note")) == {"pick"}


@attending("reference")
def test_a_backbone_without_cross_attention_refuses_a_requests_context():
    """A task over a backbone with no cross-attention refuses a request that brings a context, by a call
    and over the wire (its own refusal, ValueError), rather than answering it without the context; the
    same request without one is answered (docs/design/training.md, context)."""
    source = Pretrained.load(LLAMA, dtype="float32")
    objective = DecisionObjective(source, tokenizer=ByteTokenizer(), specials=SPECIALS)
    task = Decide(objective.model, objective.init(jax.random.key(0)), objective.layout, objective.tokenizer,
                  objective.specials)
    assert isinstance(task("one two", QUESTION)["pick"], ChoiceAnswer)
    with pytest.raises(ValueError):
        task("one two", QUESTION, context="a first note")
    wire = {"pick": {"type": "choice", "instructions": "Which one?", "criteria": ["a", "b", "c"]}}
    refused, answered = task.systemone([{"state": "one two", "questions": wire, "context": "a first note"},
                                        {"state": "one two", "questions": wire}])
    assert isinstance(refused, ValueError) and not isinstance(answered, Exception)


def test_a_backbones_own_context_pass_takes_no_gradient_where_only_its_cross_attention_trains():
    """A context read through the backbone's own pass (`encode_context`'s "backbone"), in training as a
    decision step reads it, over a source whose weights are frozen beside its cross-attention blocks
    (`with_cross_attention`, `crosses_alone`) takes no gradient through that pass: its states' gradient
    reaches no frozen weight. Over the source trained whole, the same states' gradient reaches its weights
    (row 6119)."""
    from dew.nn.cross_attention import encode_context
    from dew.nn.inputs import CONTEXT

    tokens = jnp.asarray(np.arange(16).reshape(2, 8) % 50 + 3, jnp.int32)
    lengths = jnp.asarray([8, 5], jnp.int32)
    for frozen in (True, False):
        source = Pretrained.load(LLAMA, dtype="float32").with_cross_attention(
            CrossAttention((0, 1), 32), key=0, frozen=frozen)
        variables = dict(source.variables)
        held = FROZEN if frozen else "params"

        def states(weights, variables=variables, held=held, source=source):
            read = encode_context(source.model, {**variables, held: weights}, tokens, lengths,
                                  encoder="backbone", train=True)
            return jnp.sum(read[CONTEXT])

        gradient = jax.grad(states)(variables[held])
        assert any(np.any(np.asarray(leaf) != 0) for leaf in jax.tree.leaves(gradient)) is not frozen


@attending("reference")
def test_a_trained_configured_context_encoder_is_parameters_a_step_moves():
    """A configured context encoder trained (`context_trained=True`) is parameters a step moves, none of it
    held frozen; held frozen (`FROZEN`), as by default, a step leaves it as drawn
    (`test_a_context_read_by_a_configured_encoder_trains_saves_and_resumes_exactly`). They trained always,
    their Adam state beside them (theme 22's review)."""
    from dew.batch import FROZEN

    objective = configured(trained=True)
    data = decision_rows(examples(), 8, objective=objective.data())
    drawn = objective.model.context.encoder.params
    # Two steps: the cross-attention's gate opens from zero on the first, so the second reaches the encoder.
    state = Trainer(objective, optax.adam(1e-1), key=0).fit(data, steps=2, log_every=1)
    held = state.variables["params"]["context"]
    assert any(bool(np.any(np.asarray(after) != np.asarray(before)))
               for after, before in zip(jax.tree.leaves(held), jax.tree.leaves(drawn), strict=True))
    assert "context" not in state.variables.get(FROZEN, {})


def test_a_runs_configured_context_encoder_computes_in_its_dtype_and_reads_text(tmp_path):
    """A decision run's context's text encoder (`CrossContext.text`) builds in the run's compute dtype, as a
    diffusion run's text condition is, a pretrained tower (`clip_text`) among them, and trains a step with it
    frozen; an encoder that reads no text into the states context layers read (an audio tower, a denoiser's
    conditioner) and a diffusion run's field or unconditional text are refused. The run built the tower in
    float32 and took any registered encoder, which failed at its first trace (theme 22's review). Its task
    loaded computes its encoder as the run did, or in the dtype the load asks for."""
    from run_kinds import decision, trained
    from test_text_encoders import TINY

    from dew.batch import FROZEN
    from dew.inputs.spec import TextCondition
    from dew.registry import ModelConfig

    text = TextCondition(encoder="clip_text", checkpoint=str(TINY))
    context = CrossContext(layers=(0,), length=32, text=text)
    run = dataclasses.replace(decision(tmp_path, drawn=False), context=context, calibrate=False,
                              model=ModelConfig(
                                  functools.partial(CausalTransformer, dtype="bfloat16")))
    objective = run.prepare().objective
    assert jnp.dtype(objective.model.context.encoder.dtype) == jnp.dtype("bfloat16")
    state, _ = trained(run, tmp_path, "clip", trainer={"checkpoint_final": True})
    assert "context" in state.variables[FROZEN] and "context" not in state.variables["params"]
    # Loaded, the task's encoder computes as the run's did, or in the dtype the load asks for, as its
    # backbone does: a load's dtype bound the backbone and head alone (row 7611).
    for asked, computed in ((None, "bfloat16"), ("float32", "float32")):
        loaded = Decide.from_run(str(tmp_path / "runs" / "clip"), dtype=asked)
        assert jnp.dtype(loaded.model.context.encoder.dtype) == jnp.dtype(computed)
        assert jnp.dtype(loaded.model.backbone.dtype) == jnp.dtype(computed)
    # A character table is taken; one differing from it in its declarations alone (`reads_captions`,
    # `keyword`) is refused, as an audio tower and a denoiser's conditioner are.
    table = TextCondition(encoder="char_table", checkpoint="char_table")
    tabled = dataclasses.replace(run, context=dataclasses.replace(context, text=table))
    assert isinstance(tabled.prepare().objective.model.context.encoder, CharTable)
    for refused in (dataclasses.replace(text, field="caption"), dataclasses.replace(text, unconditional="x"),
                    dataclasses.replace(table, encoder=f"{__name__}:Captionless"),
                    dataclasses.replace(table, encoder=f"{__name__}:Conditioning")):
        with pytest.raises(ValueError):
            dataclasses.replace(context, text=refused)


def test_a_run_from_a_saved_run_holds_its_configured_encoders_weights_frozen_or_trained(tmp_path):
    """A run started from a saved run whose task configured a context encoder (`--pretrained <run>`,
    `PretrainedDecision.context`) starts from that run's encoder weights, which its training moved from the
    encoder's checkpoint, and holds them as it says: frozen (`FROZEN`) by default, trained (`params`) under
    `--context-text-trained`, which such a start takes without `--context-text`; a run whose start carries
    none refuses it. The started tree is read after a step at a learning rate of zero, which moves no
    weight. A run from a release could not train its encoder, and the cell that stood for it read a tree's
    structure alone (train 1003's review, F1)."""
    from run_kinds import decision, trained
    from test_text_encoders import TINY

    from dew.config import SourceOptions
    from dew.inputs.spec import TextCondition
    from dew.optim import OptimConfig

    text = TextCondition(encoder="clip_text", checkpoint=str(TINY))
    first = dataclasses.replace(decision(tmp_path, drawn=False), context=CrossContext(layers=(0,), length=32,
                                                                                       text=text),
                                context_text_trained=True, calibrate=False, optim=OptimConfig(lr=1e-2))
    # Two steps: the cross-attention's gate opens from zero on the first, so the second reaches the encoder.
    state, _ = trained(first, tmp_path, "first", trainer={"steps": 2,
                                                          "checkpoint_final": True})
    held = jax.tree.leaves(state.variables["params"]["context"])
    checkpoint = jax.tree.leaves(text.build(dtype="float32").encoder.params)
    assert any(np.any(np.asarray(one) != np.asarray(two)) for one, two in zip(held, checkpoint, strict=True))
    start = dataclasses.replace(decision(tmp_path, drawn=False), pretrained=str(tmp_path / "runs" / "first"),
                                source=SourceOptions(step="latest"), calibrate=False,
                                optim=OptimConfig(lr=0.0))
    for trains in (False, True):
        second, _ = trained(dataclasses.replace(start, context_text_trained=trains), tmp_path,
                            f"second-{trains}")
        kept, other = ("params", FROZEN) if trains else (FROZEN, "params")
        for got, want in zip(jax.tree.leaves(second.variables[kept]["context"]), held, strict=True):
            np.testing.assert_array_equal(np.asarray(got), np.asarray(want))
        assert "context" not in second.variables.get(other, {})
    with pytest.raises(ValueError):
        dataclasses.replace(decision(tmp_path, drawn=False), context_text_trained=True).prepare()


def test_a_shared_cross_attention_reads_a_configured_encoder_of_the_backbones_width(tmp_path):
    """A shared context form (`CrossContext.form`) reads a configured encoder's states in the layer's own
    attention, at the backbone's width: an encoder of that width (`Wide`, 128 features as the tiny Laya
    backbone) trains a step, and one of another width (char_table's 16) is refused by the layer's own width
    check. Every configured encoder was refused under the shared form (row 7613)."""
    from run_kinds import decision, trained

    from dew.inputs.spec import TextCondition

    context = CrossContext(layers=(0,), length=32, form="shared",
                           text=TextCondition(encoder=f"{__name__}:Wide", checkpoint="char_table"))
    run = dataclasses.replace(decision(tmp_path, drawn=False), context=context, calibrate=False)
    state, _ = trained(run, tmp_path, "shared")
    assert "context" in state.variables[FROZEN]
    table = TextCondition(encoder="char_table", checkpoint="char_table")
    narrow = dataclasses.replace(run, context=dataclasses.replace(context, text=table))
    with pytest.raises(ValueError):
        trained(narrow, tmp_path, "narrow")
