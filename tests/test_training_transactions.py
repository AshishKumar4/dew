"""Effective-loss and checkpoint transactions over tiny deterministic objectives.

Replay and effect commits are Dew transaction policies; Optax and Flax oracle their arithmetic.
"""


import functools

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from affine_run import Counting
from flax import linen as nn, struct
from flax.training import dynamic_scale as dynamic_scale_lib
from placement_parity import layouts_agree, widened_start, x64
from reference_error import as_given, assert_as_exact, widened

from dew.batch import under
from dew.objectives import Aux, EMASpec, Objective, Ratio
from dew.optim import OptimConfig
from dew.state import TrainState
from dew.training import Trainer, TrainerAdvanced


@struct.dataclass
class Terms:
    prediction: Ratio
    rows: Ratio
    scores: jax.Array
    counts: jax.Array
    positions: jax.Array


class Tiny(Objective[Ratio | Terms, None]):
    ema = EMASpec(optax.constant_schedule(.5), select=under("params"))

    def __init__(self, composite=False):
        self.composite = composite

    def fresh_variables(self, key, held):
        return {"params": {"w": jnp.array(.2)}, "stats": {"seen": jnp.array(0.)}}

    def loss(self, variables, batch, step):
        w = variables["params"]["w"]
        # Drawn in float32, as a float64 truth's run draws it too.
        noise = jax.random.uniform(step.key, batch["y"].shape, jnp.float32) * .03
        prediction = (w + noise + variables["stats"]["seen"] * .01
                      + step.ema["stats"]["seen"] * .1 + step.step * .02)
        errors = (prediction - batch["y"]) ** 2
        bad = jax.lax.cond(batch["bad"],
                           lambda x: jnp.sqrt(x - jax.lax.stop_gradient(x)),
                           lambda x: x * 0, w)
        main = Ratio(jnp.sum(errors * batch["mask"]) + bad, jnp.sum(batch["mask"]))
        aux = Aux({}, variables={"stats": {"seen": variables["stats"]["seen"] + 1}})
        if not self.composite:
            return main, aux
        logits = jnp.stack((prediction, -prediction, prediction * .3), axis=-1)
        scores = jax.nn.softmax(logits, axis=-1)
        counts = jnp.bincount(jnp.argmax(scores, axis=-1), length=3)
        row = Ratio(jnp.sum((prediction + batch["y"]) ** 2) * batch["active"],
                   jnp.asarray(batch["y"].size) * batch["active"])
        return Terms(main, row, jnp.sum(scores, axis=0) * batch["active"],
                     counts * batch["active"], jnp.asarray(scores.shape[0]) * batch["active"]), aux

    def reduce_loss(self, stats):
        if isinstance(stats, Ratio):
            return stats.mean()
        main, a = stats.prediction.mean()
        row, b = stats.rows.mean()
        positions = jnp.where(stats.positions > 0, stats.positions, 1)
        auxiliary = .2 * 3 * jnp.vdot(jax.lax.stop_gradient(stats.counts), stats.scores) / positions ** 2
        return main + .1 * row + auxiliary, a | b | (stats.positions > 0)

def batches():
    return [{"y": jnp.tile(jnp.array([1., 2.]), jax.device_count()),
                 "mask": jnp.tile(jnp.array(mask), jax.device_count()),
                 "bad": jnp.array(bad), "active": jnp.array(1)}
            for mask, bad in [([1., 0.], False), ([1., 1.], True), ([.5, 1.], False), ([1., 1.], False)]]

SHORT_SCALE = dynamic_scale_lib.DynamicScale(growth_interval=1)
"""A dynamic loss scale that grows after every finite step, so a few steps reach its growth."""


def trainer(composite=False, k=2, checkpoints=None):
    return Trainer(Tiny(composite), optax.adamw(.03, weight_decay=.1), key=jax.random.PRNGKey(9),
                   accumulation=k, advanced=TrainerAdvanced(dynamic_scale=SHORT_SCALE),
                   checkpoints=checkpoints)


def _maxima(tree):
    """The `max_logits` leaves of a `qk` collection."""
    return [leaf for path, leaf in jax.tree_util.tree_flatten_with_path(tree)[0]
            if any(getattr(entry, "key", None) == "max_logits" for entry in path)]


QK_CLIP_SEEDS = 8
"""Check 1's declared seeds for the step's QK-Clip against the clip's own update."""


@pytest.mark.parametrize("staged", [False, pytest.param(True, marks=pytest.mark.mesh)],
                         ids=["whole", "staged"])
def test_a_masked_diffusion_run_clips_its_attention_at_its_pooled_maxima(staged):
    """An optimizer that holds a QK-Clip, composed however it is (`clips_qk`), has the run ask its
    objective for the attention logit maxima (`Step.qk_stats`), a masked-diffusion objective's as an
    LM's, and its update over two pooled microbatches is `scale_by_qk_clip`'s at both microbatches'
    per-head maximum, on par from float64 over drawn spoken rows (check 1: the step and the clip's own
    update compile two programs; the step's own update is zero). The second microbatch reads only a
    token whose embedding, as the mask token's, is zero, so each of its logits is 0, which the run
    shows reading it first; the first's maxima are the window's after it. A threshold no head reaches
    moves nothing. Pipelined over two stages, each layer sows its geometry once a microbatch, and the
    clip reads it as one count (`compact_qk`)."""
    from dew.diffusion.discrete import MDLM
    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.objectives.diffusion.masked import MaskedDiffusionObjective
    from dew.optim import post_step_order, scale_by_qk_clip, stepped
    from dew.training import MeshSpec

    # QK-Clip bounds logits only where no QK-norm divides the kernels' scale back out.
    model = CausalTransformer(vocab_size=16, emb_features=8, num_layers=2, num_heads=2, mlp_features=16,
                              max_seq_len=8, causal=False, qk_norm=False)
    silent, mask = 14, 15
    variables = nn.unbox(model.init(jax.random.key(0), jnp.zeros((1, 8), jnp.int32)))
    table = variables["params"]["embed_tokens"]["embedding"]
    variables = {**variables, "params": {**variables["params"], "embed_tokens": {
        "embedding": table.at[jnp.asarray([silent, mask])].set(0.0)}}}
    objective = MaskedDiffusionObjective(model, MDLM(mask_id=mask)(), seq_len=8, head_chunks=1,
                                         variables=variables, ema_decay=None)
    rows = 2 * jax.device_count()
    def said(seed):
        return {"text": jnp.asarray(np.random.default_rng([6, seed]).integers(0, silent, size=(rows, 8)),
                                    jnp.int32)}
    spoken = said(0)
    quiet = {"text": jnp.full((rows, 8), silent, jnp.int32)}
    placement = {"mesh": MeshSpec(fsdp=2, stage=2), "microbatches": 2} if staged else {}

    def clip(threshold):
        return optax.chain(optax.sgd(0.0), scale_by_qk_clip(threshold))

    def trained(threshold, first, second):
        train = Trainer(objective, clip(threshold), key=jax.random.PRNGKey(3), accumulation=2,
                        **placement)
        initial = train.initial_state()
        # The step consumes the state: what the expectation reads of it is taken first, each layer on its
        # stored layers as `stored` gives a stage-local state's.
        start = jax.tree.map(np.asarray, initial.variables["params"])
        opt_state = jax.tree.map(np.asarray, initial.opt_state)
        held = train._as_step(initial)
        run = train.compile(held, first)
        # A QK-Clip given built reads the maxima its forward reports, so a pipelined run keeps every layer
        # whole on every stage and says so (`whole_reading`, row 4035); a named Muon-Clip keeps them local.
        assert ("layers_whole_for" in train.plan) == staged
        partial, *_ = run(held, first)
        pooled = jax.tree.map(np.asarray, train.stored(partial).accumulation.qk_stats)
        final, *_ = run(partial, second)
        assert int(final.updates) == 1
        return start, opt_state, pooled, jax.tree.map(np.asarray, train.stored(final).variables["params"])

    _, _, first_quiet, _ = trained(.05, quiet, spoken)
    assert all(np.all(peak == 0) for peak in _maxima(first_quiet))
    start, _, pooled, final = trained(.05, spoken, quiet)
    assert max(float(np.max(peak)) for peak in _maxima(pooled)) > .05
    assert any(not np.array_equal(after, before) for after, before in
               zip(jax.tree.leaves(final), jax.tree.leaves(start), strict=True))

    def heard(pooled):
        """The window's per-head maxima as the clip reads them, a silent head's negative floor at zero."""
        return jax.tree_util.tree_map_with_path(
            lambda path, leaf: np.maximum(leaf, 0) if any(getattr(entry, "key", None) == "max_logits"
                                                          for entry in path) else leaf, pooled)

    def draw(seed):
        """A run over drawn spoken rows: its start, optimizer state, pooled maxima and stepped weights."""
        return trained(.05, said(seed), quiet)

    def clipped(start, opt_state, pooled, final):
        updates, after = jax.jit(clip(.05).update)(jax.tree.map(jnp.zeros_like, start), opt_state, start,
                                                   qk_stats=heard(pooled))
        return stepped(start, updates, opt_state, after, post_step_order(clip(.05), start))

    assert_as_exact(as_given(lambda start, opt_state, pooled, final: final), as_given(clipped), draw,
                    "a QK-Clip at a window's pooled maxima", seeds=QK_CLIP_SEEDS,
                    truth_fn=as_given(lambda *drawn: clipped(*widened(drawn))))
    start, _, _, still = trained(1e30, spoken, quiet)
    jax.tree.map(np.testing.assert_array_equal, still, start)


def an_accumulating_step_updates_the_optimizer_in_its_commit_alone():
    """A window's microbatches before its last only accumulate: nothing in the
    step outside the commit's branch reads an Adam moment. XLA's conditional
    simplifier runs a branch of elementwise ops and reductions, as a clipped
    AdamW's update is (`OptimConfig`'s), on every call and selects its
    result; on Qwen3.5-0.8B that was the whole update every microbatch."""
    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.objectives.lm import LMObjective
    from dew.telemetry.instrumentation import hlo_instructions

    model = CausalTransformer(vocab_size=64, emb_features=16, num_layers=1, num_heads=2, mlp_features=32,
                              max_seq_len=8)
    train = Trainer(LMObjective(model, 8), OptimConfig(lr=1e-3).build(10),
                    key=jax.random.PRNGKey(0), accumulation=2)
    state = train.initial_state()
    rows = jax.device_count()
    train.compile(state, {"text": np.arange(rows * 9, dtype=np.int32).reshape(rows, 9) % 64})
    moving = {"conditional", "tuple", "get-tuple-element", "bitcast", "copy", "parameter"}
    speculated = sorted(name for name, instruction in hlo_instructions(train.executable.as_text()).items()
                        if instruction.op not in moving
                        and any(".mu" in read or ".nu" in read for read in instruction.reads))
    assert not speculated, speculated


def _windowed(skip: bool, seed, *, split: int, steps: int, accumulation: int = 1) -> dict:
    """`steps` steps of a one-layer LM over the batches `seed` draws, each read in `split` microbatches,
    `accumulation` steps a window, from the start `seed` draws (`placement_parity.widened_start`; float64
    where the process runs in it, a check-1 truth): a run that commits each window apart from its pooling
    (`scans_window`, `commit_program`, row 15740), or one that skips a step not finite (`skip`), committing
    under a conditional; a copy handed in at the second step. Its program's form and commits asserted as it
    runs; returns its weights, each step's loss, and the updates and tokens each step's commit counted."""
    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.objectives.lm import LMObjective
    from dew.telemetry.instrumentation import hlo_instructions
    from dew.training.model_flops import prepare_counts

    def built(wide: bool, split: int = split, accumulation: int = accumulation) -> tuple[Trainer, Objective]:
        model = CausalTransformer(vocab_size=64, emb_features=16, num_layers=1, num_heads=2, mlp_features=32,
                                  max_seq_len=8, dtype=jnp.float64 if wide else jnp.float32)
        objective = LMObjective(model, 8)
        return Trainer(objective, optax.adamw(1e-2), key=jax.random.key(int(seed)), split=split,
                       accumulation=accumulation,
                       advanced=TrainerAdvanced(skip_nonfinite=skip,
                                                param_dtype="float64" if wide else None)), objective

    wide = x64()
    train, objective = built(wide)
    rows = split * jax.device_count()
    drawn = np.random.default_rng([15740, int(seed)])
    # Each batch's tokens counted as a run counts them (`prepare_counts`), which its commits report.
    batches = [prepare_counts(objective, {"text": drawn.integers(0, 64, (rows, 9), dtype=np.int32)},
                              count_model=False) for _ in range(steps)]
    # The float32 run's own start, drawn narrow and widened where the run is a float64 truth.
    state = widened_start(built(wide=False)[0] if wide else train)
    assert isinstance(state, TrainState)
    step = train.compile(state, batches[0])
    conditionals = [i.op for i in hlo_instructions(train.executable.as_text()).values()].count("conditional")
    scans, planned = not skip and split > 1, train._compiled.planned
    closes = scans and accumulation == 1  # a window its own commits at the scan's end: its one conditional
    assert conditionals > 0 if skip else conditionals == int(closes), (skip, scans, conditionals)
    assert planned.candidate.scanned is scans and (planned.commit is None) is (skip or closes)
    losses, updates, tokens = [], [], []
    for index, batch in enumerate(batches):
        if index == 1:
            # Handed in mid-window: a state its step did not return.
            state = jax.tree.map(jnp.copy, state)
        state, loss, _, _, _, committed = step(state, batch)
        if index == 0 and split == 1 and accumulation == 2 and not skip:
            # A window a microbatch in, refused by a step scanning two that commits (`WindowCount.scannable`).
            scanning, doubled = built(wide, 2, 1)[0], {"text": np.tile(batch["text"], (2, 1))}
            with pytest.raises(ValueError, match="committed inside a call"):
                scanning.compile(state, doubled)(state, doubled)
        losses.append(np.asarray(loss))
        updates.append(int(committed.count))
        tokens.append(np.asarray(committed.tokens))
    # Each window committed once, at the step that fills it, its tokens counted there and none between.
    closing = ([0] * (accumulation - 1) + [1]) * (steps // accumulation)
    assert updates == closing, updates
    assert [bool(np.sum(each)) for each in tokens] == [bool(each) for each in closing], tokens
    return {"params": state.variables["params"], "losses": np.stack(losses),
            "updates": np.asarray(updates, np.int32), "tokens": np.stack(tokens)}


def test_a_split_steps_window_commits_in_a_program_of_its_own():
    """A step read in two microbatches, its window its step's, pooled by a shared mean: its one program
    scans both, with no conditional, whose predicate a GPU reads back to the host on every call, and
    commits the window after them (`scans_window`, row 15740), one call a step. It trains on par from
    float64 (check 1, `layouts_agree`) with a run whose last microbatch commits it under a conditional (one
    that skips a step not finite, every step finite here), the two programs XLA fuses apart each rounding a
    sum of the same terms its own way, their losses on par and their counts alike."""
    layouts_agree(functools.partial(_windowed, split=2, steps=3), lambda seed: (np.int32(seed),),
                  "a split step's window committed in a program of its own", layout=False, reference=True)


@pytest.mark.parametrize(("split", "accumulation"), [(1, 2), (2, 2)])
def test_a_window_spanning_steps_commits_apart_once_it_fills(split, accumulation):
    """A window of `accumulation` steps, each read in `split` microbatches with no conditional, committed by
    the host in its own program after the step that fills it (row 15740), counted again from a state its
    step did not return; a part-filled one refused by a step that scans and commits. On par from float64
    (check 1) with a run that commits under a conditional, its losses, updates and tokens alike."""
    run = functools.partial(_windowed, split=split, accumulation=accumulation, steps=2 * accumulation)
    label = f"a window of {accumulation} steps at {split} microbatches committed in a program of its own"
    layouts_agree(run, lambda seed: (np.int32(seed),), label, layout=False, reference=True)


class Matrix(Objective[Ratio, None]):
    """A least-squares fit of a 4 x 8 matrix, its rows split over a mesh's fsdp axis (`embed`'s)."""

    def fresh_variables(self, key, held):
        return {"params": {"w": nn.LogicallyPartitioned(jnp.arange(32, dtype=jnp.float32).reshape(4, 8) / 32,
                                                        ("embed", None))}}

    def loss(self, variables, batch, step):
        errors = (variables["params"]["w"].sum() - batch["y"]) ** 2
        return Ratio(jnp.sum(errors), jnp.asarray(errors.size, jnp.float32)), Aux({})


class Inputs(Counting):
    """`Counting`'s batches, every input `value`."""

    value = 1e20

    def __next__(self):
        batch = super().__next__()
        return {**batch, "x": np.full_like(batch["x"], self.value)}
