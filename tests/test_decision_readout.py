"""Decisions read at labels (`dew.decision.layout.Labels`, `dew.decision.head.LabelReadout`,
`SlotReadout`): a labelled row writes each option as a lettered line, its span the whole line, and
the answer cue last; the tied readout is the backbone's own logit at each label, on par from float64
with the backbone's full logits there (check 1), through a LoRA-adapted head too, which has no single
table; an untied readout at its draw is the tied one (check 1), a label of several variants among
them, drawn by its own initializer from tables with a bias, a scale and a softcap; a release's slot
head computes the release's law (check 1, with nonzero q and k); a readout reads a pass padded past
its labels; parallel lines read none of each other; and rows under other labels are refused. A packed
window reads each row's answer as the row alone does (test_decision_packing's readout arm)."""

import dataclasses
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from model_support import attending, compiled_init
from test_decision_objective import SPECIALS, TOKENIZER

from dew.decision import Choice
from dew.decision.head import LabelReadout, SlotReadout, answer_states
from dew.decision.inputs import DecisionInputs
from dew.decision.layout import Labels, SegmentLayout
from dew.decision.model import DecisionModel
from dew.decision.objective import DecisionObjective
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.protocols import EXIT_PASSES, EXITS

LABELS = Labels(variants=("{}",))
"""Labels a byte vocabulary spells as one token each: the bare letter."""
LAYOUT = SegmentLayout.state_first_row(max_len=128, labels=LABELS)
QUESTION = Choice("Which team?", ["billing", "technical", "sales"])


def backbone(softcap: float | None = 3.0) -> CausalTransformer:
    return CausalTransformer(vocab_size=256, emb_features=32, num_layers=2, num_heads=2, mlp_features=48,
                             max_seq_len=128, final_logit_softcap=softcap)


def ids(count: int = 3) -> tuple[tuple[int, ...], ...]:
    return LABELS.ids(TOKENIZER, count)


def model(head, softcap: float | None = 3.0) -> DecisionModel:
    return DecisionModel(backbone(softcap), head)


def rows_of(seed: int, count: int = 4):
    rng = np.random.default_rng([0x1AB, seed])
    words = ["one", "two", "three", "four", "five", "six"]
    return [LAYOUT.rows(TOKENIZER, SPECIALS, " ".join(rng.choice(words, int(rng.integers(2, 9)))),
                        {"team": QUESTION})[0] for _ in range(count)]


@attending("xla")
def test_a_parallel_labelled_rows_lines_read_none_of_each_other():
    """In the parallel layout each lettered line starts at the first one's position, a slot of its own,
    and the cue after the longest reads them all: over a causal backbone no line reads another,
    directly or through the tokens after them, so a line's states through every layer are the same
    whatever another line holds (the row's other option changed to text of its length)."""
    layout = replace(LAYOUT, parallel=True)
    choices = [Choice("Which team?", ["billing", "tech", other]) for other in ("sales", "games")]
    rows = [layout.rows(TOKENIZER, SPECIALS, "one two three", {"team": choice})[0] for choice in choices]
    [laid] = rows[0].questions
    assert rows[0].positions is not None and rows[0].slots is not None
    starts = [rows[0].positions[start] for start, _ in laid.options]
    assert len(set(starts)) == 1
    assert [rows[0].slots[start] for start, _ in laid.options] == [1, 2, 3]
    assert rows[0].slots[-1] == 0
    decision = model(LabelReadout(32, ids()))
    inputs = [DecisionInputs.collate([row], SPECIALS.pad) for row in rows]
    drawn = compiled_init(decision.backbone, jax.random.key(0), inputs[0].tokens)
    variables = {"params": {"backbone": drawn["params"], "head": {}}}
    first, second = (np.asarray(decision.states(variables, one)) for one in inputs)
    start, end = laid.options[0]
    np.testing.assert_array_equal(first[0, start:end], second[0, start:end])


def _exit_passes(gates: np.ndarray, threshold: float) -> np.ndarray:
    """Each token's 1-based exit pass from every pass's exit-gate logit `[P, B, L]` under `threshold`, as
    Ouro's forward chooses it: the first pass whose cumulative exit probability reaches it, the last where
    none before it does."""
    hazard = 1 / (1 + np.exp(-gates[:-1].astype(np.float64)))
    kept = np.cumprod(np.concatenate([np.ones_like(hazard[:1]), 1 - hazard[:-1]]), axis=0)
    reached = np.cumsum(hazard * kept, axis=0) >= threshold
    return np.where(reached.any(axis=0), reached.argmax(axis=0) + 1, len(gates))


@attending("xla")
def test_a_decision_models_exit_logits_run_each_later_pass_over_its_rows_still_looping():
    """Scoring a readout of labels over a backbone whose rows exit whole at its threshold (`exit_by='row'`)
    through the decision model's `exit_logits`, which opens the exit passes alone, runs each later pass
    over the batch's halvings that hold its rows still looping (`loop_stopping.compacted`, row 12927): eight
    rows' pass a program for eight, four, two and one. Its threshold set where half the rows exit at the
    first pass, the later passes run on the bucket of four; each later pass's rows, as the exit passes
    record them (`widths`), the least halving holding the rows its exits leave looping; its logits and each
    answer's exit pass are those of a forward whose passes run over every row (one opening a collection
    beside the exit passes)."""
    looped = backbone().with_passes(3, (0, 2), exit_gate=True, exit_threshold=0.5)
    looped = looped.clone(loop=dataclasses.replace(looped.loop, exit_at="block", exit_by="row"))
    readout = LabelReadout(32, ids())
    objective = DecisionObjective(looped, tokenizer=TOKENIZER, specials=SPECIALS, layout=LAYOUT, head=readout)
    drawn = objective.init(jax.random.key(0))
    gate = np.random.default_rng(0x12927).normal(0, 2.0, (looped.emb_features + 1,))
    params = {**drawn["params"], "backbone": {**drawn["params"]["backbone"], "early_exit_gate": {
        "kernel": jnp.asarray(gate[:-1, None], jnp.float32), "bias": jnp.asarray(gate[-1:], jnp.float32)}}}
    variables = {**drawn, "params": params}
    batch = DecisionInputs.collate(rows_of(0, count=8), SPECIALS.pad)
    # Each row's first pass's exit chance (its row gate's logit, one a row), the threshold between the
    # fourth and fifth largest: four rows exit at the first pass, four loop on.
    _, sown = objective.model.observed_logits(variables, batch, opened=(EXITS,))
    logit = np.asarray(sown[EXITS]["logits"][0], np.float64).reshape(len(batch.tokens), -1)[:, 0]
    first = np.sort(1 / (1 + np.exp(-logit)))
    threshold = float((first[3] + first[4]) / 2)
    assert first[3] < threshold < first[4]
    model = DecisionModel(looped.clone(loop=dataclasses.replace(looped.loop, exit_threshold=threshold)),
                          readout)
    logits, passes = jax.jit(lambda values: model.exit_logits(values, batch))(variables)
    # Each later pass ran over the least of the batch's halvings holding its rows still looping, as the
    # exit passes alone opened record it (`widths`): a row loops on through the passes before its exit's.
    _, compacted = jax.jit(lambda values: model.observed_logits(values, batch, opened=(EXIT_PASSES,)))(
        variables)
    (widths,) = compacted[EXIT_PASSES]["widths"]
    exits = np.asarray(passes)[:, 0]
    looping = [int(np.sum(exits >= later)) for later in range(2, looped.loop.steps + 1)]
    np.testing.assert_array_equal(np.asarray(widths), [min(size for size in (8, 4, 2, 1) if size >= count)
                                                       if count else 0 for count in looping])
    whole, sown = jax.jit(lambda values: model.observed_logits(
        values, batch, opened=(EXIT_PASSES, "intermediates")))(variables)
    (chosen,) = sown[EXIT_PASSES]["chosen"]
    assert np.sum(np.asarray(passes)[:, 0] == 1) == 4
    np.testing.assert_array_equal(np.asarray(logits), np.asarray(whole))
    np.testing.assert_array_equal(np.asarray(passes),
                                  np.asarray(answer_states(chosen[..., None], batch)[..., 0]))


@attending("xla")
@pytest.mark.parametrize("head", ["labels", "slots"])
def test_a_served_looped_readout_reports_the_pass_each_answer_cue_exited_at(head):
    """A readout of labels over a looped backbone served under an exit threshold reports each answer's
    1-based exit pass at its cue (`exit_pass`, row 11714): the pass Ouro's rule chooses from the gate's
    logits there, read apart from the forward (`pass_logits`), different cues exiting at different passes;
    a loop of one pass reports 1. A strict server, a backbone with no threshold and a slot head, whose
    answers read their options' lines too, report none."""
    bodies = [{"state": " ".join(np.random.default_rng([0x1714, seed]).choice(
        ["one", "two", "three", "four", "five", "six"], 6)),
        "questions": {"team": {"type": "choice", "instructions": QUESTION.instructions,
                               "criteria": {option: option for option in QUESTION.options}}}}
        for seed in range(6)]
    readout = {"labels": LabelReadout(32, ids()),
               "slots": SlotReadout(32, tuple(label for (label,) in ids()), head_dim=8)}[head]
    from dew.decision import Question

    looped = backbone().with_passes(3, (0, 2), exit_gate=True)
    objective = DecisionObjective(looped, tokenizer=TOKENIZER, specials=SPECIALS, layout=LAYOUT,
                                  head=readout)
    drawn = objective.init(jax.random.key(0))

    def gate_moved(path, leaf):
        # A gate drawn off its zeros, so the cues' exit chances differ.
        if "early_exit_gate" not in jax.tree_util.keystr(path):
            return leaf
        return leaf + 2.0 * jax.random.normal(jax.random.key(len(str(path))), leaf.shape, leaf.dtype)

    variables = {**drawn, "params": jax.tree_util.tree_map_with_path(gate_moved, drawn["params"])}
    # Each body laid out as its server lays it out (`Question.from_wire`, the layout's rows).
    batch = DecisionInputs.collate(
        [LAYOUT.rows(TOKENIZER, SPECIALS, body["state"], {name: Question.from_wire(wire)
                                                         for name, wire in body["questions"].items()})[0]
         for body in bodies], SPECIALS.pad)
    gates = objective.model.pass_logits(variables, batch).gates
    cues = np.stack([np.take_along_axis(np.asarray(gate)[..., 0], np.asarray(batch.readout), axis=1)[:, 0]
                     for gate in gates])
    first = 1 / (1 + np.exp(-cues[0].astype(np.float64)))
    threshold = float(np.median(first))
    expected = _exit_passes(cues, threshold)

    def served(backbone_, **fields):
        """`bodies`' responses from a task over `backbone_`, as its server answers them (`systemone`)."""
        from dew.decision.task import Decide

        task = Decide(DecisionModel(backbone_, readout), variables, LAYOUT, TOKENIZER, SPECIALS)
        return task.systemone(bodies, **fields)

    def without_exits(responses):
        def bare(answer):
            return {key: value for key, value in answer.items() if key != "exit_pass"}
        return [{**response, "answers": {name: bare(answer) for name, answer in response["answers"].items()}}
                for response in responses]

    gated = looped.with_passes(exit_threshold=threshold)
    reporting = served(gated)
    if head == "slots":
        assert all("exit_pass" not in response["answers"]["team"] for response in reporting)
        return
    assert [response["answers"]["team"]["exit_pass"] for response in reporting] == expected.tolist()
    assert len(set(expected.tolist())) > 1
    once = served(looped.with_passes(1, exit_threshold=threshold))
    assert [response["answers"]["team"]["exit_pass"] for response in once] == [1] * len(bodies)
    # Strict Jev and a loop with no threshold: the same responses but for the field, which neither holds.
    for response in (*served(gated, strict=True), *served(looped)):
        assert "exit_pass" not in response["answers"]["team"]
    assert served(gated, strict=True) == without_exits(reporting)


def test_an_accumulated_decision_loop_on_two_fsdp_shards_steps_as_one_device_does():
    """Two accumulated batches of a decision run through a gathered loop on two FSDP shards step as one
    device's update does (check 1), each shard holding its gathered copy and partial gradient of every
    backbone leaf; a saved unstacked sum finishes on the new layout without discarding its first batch; and
    a run whose label exits read the coda and embedding beside a causal term trains. A layout's step is
    compiled once and each draw is its seed's start, which is all a draw changes."""
    import contextlib

    import optax
    from decision_support import TICKETS, decision_rows
    from placement_parity import layouts_agree, widened_start, x64

    from dew.batch import leaves_by_path
    from dew.data.dataset import DataPartition
    from dew.distributed.batches import shard_batch
    from dew.nn.backbones.decoder_stack import Loop
    from dew.nn.protocols import GATHERED_COPY
    from dew.training import Layout, MeshSpec, Trainer, TrainerAdvanced

    def objective(wide=False, **terms):
        dtype = jnp.float64 if wide else jnp.float32
        decoder = backbone().clone(loop=Loop(2, layers=(0, 2), gathered=True), dtype=dtype)
        head = SlotReadout(32, tuple(row[0] for row in ids()), head_dim=8, dtype=dtype)
        return DecisionObjective(decoder, tokenizer=TOKENIZER, specials=SPECIALS, layout=LAYOUT, head=head,
                                 **terms)

    data = decision_rows(TICKETS * 4, 4, objective=objective().data())
    with contextlib.closing(data.train(DataPartition())) as reader:
        batches = [next(reader), next(reader)]

    def train(devices, seed=0, wide=False, **terms):
        mesh = MeshSpec(fsdp=devices).build(jax.devices()[:devices])
        return Trainer(objective(wide, **terms), optax.sgd(.01), mesh=mesh, key=int(seed), accumulation=2,
                       split=1, advanced=TrainerAdvanced(layout=Layout(min_shard=1, tolerance=1.),
                                                       param_dtype="float64" if wide else None))

    steps = {}

    def run(devices, seed):
        # The float32 run's own start, widened where the truth runs; the step of its layout and width.
        state = widened_start(train(devices, seed))
        if (devices, x64()) not in steps:
            trainer = train(devices, seed, x64())
            first = shard_batch(trainer.device_mesh, batches[0])
            steps[devices, x64()] = trainer, trainer.compile(state, first)
        trainer, step = steps[devices, x64()]
        first, last = (shard_batch(trainer.device_mesh, batch) for batch in batches)
        pending, loss, *_ = step(state, first)
        if devices > 1:
            copies = pending.compute[GATHERED_COPY]
            assert set(copies) == {"backbone"}
            partials = leaves_by_path(pending.window.gradient)
            params = leaves_by_path(pending.variables["params"])
            for path, copy in leaves_by_path(copies).items():
                assert copy.shape == partials[path].shape == (devices, *params[path].shape)
        state, final, *_ = step(pending, last)
        return state.variables["params"], loss, final, state.updates

    layouts_agree(run, lambda seed: (np.int32(seed),), "accumulated decision loop", 2, 1)
    one, restored = train(1), train(2)
    initial = one.place()[0]
    first = shard_batch(one.device_mesh, batches[0])
    held = one.compile(initial, first)(initial, first)[0]
    held = jax.device_put(held, restored.shardings(held))
    last = shard_batch(restored.device_mesh, batches[1])
    assert int(restored.compile(held, last)(held, last)[0].updates) == 1
    mixed = train(2, input_lm=.1, pass_weights="mean")
    assert int(mixed.fit(data, steps=2).updates) == 1
