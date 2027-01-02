"""A decision that reads a context beside its state, through gated cross-attention layers attached to a
pretrained backbone: trained as an adapter, counted in its training work, and served, each request's
answer read from its own context."""

import dataclasses
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from decision_support import decision_rows, decision_windows
from model_support import attending
from reference_error import as_given, assert_as_exact, widened, without_ynn

from dew.batch import thaw, unboxed
from dew.data.dataset import DataPartition
from dew.data.text import ByteTokenizer
from dew.decision import Choice, Decide, Example
from dew.decision.layout import Specials
from dew.decision.model import DecisionModel
from dew.decision.objective import DecisionObjective
from dew.inputs import CharTable
from dew.interop import Pretrained
from dew.nn.cross_attention import CrossAttention
from dew.training import Trainer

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


def examples() -> list[Example]:
    return [Example(text, QUESTION, {"pick": label}, context=note) for text, label, note in ROWS]


def opened(variables, value: float = 1.0):
    """`variables` with every cross-attention gate at `value`, so the blocks' reading joins the stream."""
    tree = thaw(variables)

    def gate(path, leaf):
        return jnp.full_like(leaf, value) if "alpha_" in str(path[-1]) else leaf

    return {**tree, "params": jax.tree_util.tree_map_with_path(gate, tree["params"])}


def windows_of(objective: DecisionObjective, rows, count: int = 6) -> list[dict]:
    """The first `count` windows `objective`'s data packs of `rows` as its evaluation reads them, in
    order, each window as many rows as its bounds allow."""
    return decision_windows(objective, rows, tokens=objective.layout.max_len, count=count)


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

    def plan(objective, batches):
        """The inputs and output positions actually judged, independent of the drawn weights."""
        seen, reads = set(), []
        for batch in batches:
            options, owners = np.asarray(batch["options"]), np.asarray(batch["question_rows"])
            contexts = np.asarray(batch.get("context_segments", np.zeros((len(owners), 0), np.int32)))
            context = np.asarray(batch.get("context", contexts))
            picks = {}
            for window, segments in enumerate(np.asarray(batch["segments"])):
                for row in range(1, int(segments.max()) + 1):
                    own = np.asarray(batch["tokens"])[window][segments == row]
                    note = context[window][contexts[window] == row]
                    key = f"{own.tobytes().hex()}:{note.tobytes().hex()}"
                    if key not in seen:
                        seen.add(key)
                        mask = (owners[window] == row)[:, None] & options[window]
                        picks[key] = window * options[window].size + np.flatnonzero(mask)
            if picks:
                inputs = laid_out(batch, objective.bounds.segments, attention=objective.layout.attention,
                                  spans_in_context=objective.spans_in_context)
                reads.append((inputs, picks))
        return reads

    def arm(model, reads):
        forward = without_ynn(model.logits)
        @as_given
        def score(variables):
            result = {}
            for inputs, picks in reads:
                logits = np.asarray(forward(variables, inputs)).ravel()
                result.update((key, logits[indices]) for key, indices in picks.items())
            return dict(sorted(result.items()))
        return score

    # Draw every parameter (init with a held checkpoint would give one draw at every seed).
    initialized = jax.jit(lambda key: opened(unboxed(packed.init(key, variables={}))))
    wide = DecisionModel(alone.model.backbone.clone(dtype=jnp.float64),
                         alone.model.head.clone(dtype=jnp.float64), alone.model.context_encoder)
    isolated = plan(alone, windows["alone"])
    wide_score = arm(wide, isolated)

    @as_given
    def truth(variables):
        with jax.enable_x64():
            return wide_score(widened(variables))

    def draw(seed):
        return (initialized(jax.random.key(seed)),)

    return arm(packed.model, plan(packed, windows["packed"])), arm(alone.model, isolated), draw, truth


def assert_packed_as_alone(packed: DecisionObjective, alone: DecisionObjective, rows, what: str, seeds: int):
    """Check 1 (over drawn parameters, float64 truth): `packed`'s windows of `rows` decide each row's real
    options as `alone`'s windows of one row each do (`packed_arms`)."""
    dew, reference, draw, truth = packed_arms(packed, alone, rows)
    assert_as_exact(dew, reference, draw, what, seeds=seeds, truth_fn=truth)


def configured() -> DecisionObjective:
    """A decision over the tiny Llama whose context is encoded by a configured encoder (`CharTable`, a
    character table of 16 features) in place of the backbone's own, read by fresh cross-attention before
    layer 0 at that width, its windows packing rows as a decision's do."""

    table = CharTable.from_pretrained(tokens=12, features=16)
    source = Pretrained.load(LLAMA, dtype="float32")
    blocks = CrossAttention((0,), 12, context_features=16)
    return DecisionObjective(source.with_cross_attention(blocks, key=0), tokenizer=ByteTokenizer(),
                             specials=SPECIALS, context_encoder=table)


@attending("reference")
def test_a_context_read_by_a_configured_encoder_trains_saves_and_resumes_exactly(tmp_path):
    """Restore a configured context encoder and bind a fresh objective's option count before admission."""
    from scenario_contract import kept_until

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
    state = trainer.fit(data, steps=3, log_every=1, checkpoint_every=2, checkpoint_final=True)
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
    fresh = configured()
    assert fresh.options is None and objective.options is not None
    again = Trainer(fresh, optax.adam(1e-3), key=0,
                    checkpoints=Checkpoints(str(kept_until(Path(directory), "continued")), keep=2),
                    data_resume="exact")
    resumed = again.fit(dataclasses.replace(data, resume="exact"), steps=3, log_every=1, checkpoint_every=1)
    assert fresh.options == objective.options
    # Every weight, the encoder's among them, and the optimizer's state as a run of three steps leaves them.
    # The encoder's weights held frozen, as a configured encoder's are unless trained (`context_trained`).
    assert "context" in resumed.variables[FROZEN]
    for got, want in zip(jax.tree.leaves((resumed.variables, resumed.opt_state)),
                         jax.tree.leaves((state.variables, state.opt_state)), strict=True):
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
