"""A looped model's pass count drawn per microbatch from a bounded law
(`dew.training.phase_passes.SampledPasses`, row 7660)."""


import flax
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from reference_error import assert_as_exact, dew_path
from test_pass_weights import PASS_SEEDS, looped

from dew.batch import LOOP_PASSES
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.backbones.decoder_stack import Loop
from dew.objectives.base import Step
from dew.objectives.lm.objective import LMObjective
from dew.training.phase_passes import SampledPasses

CAP = 3
"""The cap of the trainer cells' law, the passes their tiny looped decoder holds
(`test_pass_weights.looped`)."""

TRAINED = SampledPasses(mean=2.0, dispersion=0.5, cap=CAP)
"""The trainer cells' law."""


def token_draw(seed: int = 2) -> np.ndarray:
    """Two rows a device of 17 tokens, int32, on the host: a run handed them places them as it steps,
    compiling nothing of its own to make them."""
    rows = jax.device_count() * 2
    return np.random.default_rng(seed).integers(0, 256, (rows, 17), dtype=np.int32)


def token_batch(seed: int = 2) -> dict:
    """`token_draw` on the default device."""
    return {"text": jnp.asarray(token_draw(seed))}


def counted_gradient(objective, batch):
    """The loss and gradient of `objective` over `batch`, one batch, run at the count the call gives its rows
    (`LOOP_PASSES`, a traced input), or at its model's own where it gives None."""
    def run(variables, passes=None):
        given = batch if passes is None else {**batch, LOOP_PASSES: passes}

        def loss(params):
            return objective.scalar_loss({**variables, "params": params}, given,
                                         Step(jnp.asarray(0), jax.random.key(0), None))[0]
        return jax.value_and_grad(loss)(variables["params"])
    return run


def test_a_sampled_runs_step_trains_a_batch_holding_its_count_at_that_count():
    """A run drawing its pass count per microbatch steps a batch that already holds its rows' count
    (`LOOP_PASSES`, a rollout's drawn at the run's count for its step, `dew.training.rollout.PassDrawing`) at
    that count, whatever the step draws for its microbatches: every call's loss the same, at one pass, while
    the calls draw other counts (row 17291: the drawing step dealt its own draws over the rollout's)."""
    from dew.training import Layout, Trainer
    from dew.training.compiler import DrawingStep

    model = looped()
    sampled = SampledPasses(2.0, 0.5, model.loop.steps)
    trainer = Trainer(LMObjective(model, 16), optax.sgd(0.0), key=jax.random.key(0),
                      layout=Layout(min_shard=1, tolerance=1.0),
                      sampled_passes=sampled)
    state, _, _ = trainer.place()
    batch = token_batch()
    step = trainer.compile(state, batch)
    assert isinstance(step, DrawingStep)
    held = {**batch, LOOP_PASSES: np.ones(batch["text"].shape[0], np.int32)}
    losses, drawn = [], []
    for _ in range(4):
        # The step donates its state, its weights unmoved at a rate of zero.
        state, loss, *_ = step(state, held)
        losses.append(float(loss))
        drawn.extend(step.counts)
    assert set(drawn) != {1}, drawn
    assert len(set(losses)) == 1, (losses, drawn)
    _check_exit_coda_rng_keys_across_drivers()


def _check_exit_coda_rng_keys_across_drivers() -> None:
    """Row 17710: a looped decoder with deterministic attention layers in the loop block and a stochastic
    `InContextMemoryMixer` dropout head in the exit coda neither crashes in `traced_once` (`InvalidRngError`)
    under fixed-count training nor splits RNG keys apart across fixed vs traced-count drivers."""
    from flax import linen as nn

    from dew.nn.backbones.layer_plan import LayerKind
    from dew.nn.memory import InContextMemory, Objective
    from dew.nn.mixers.memory import InContextMemoryMixer

    class _DropoutMemory(nn.Module):
        dtype: jnp.dtype | None = None

        @nn.compact
        def __call__(self, x):
            return nn.Dense(x.shape[-1], use_bias=False)(nn.Dropout(rate=0.25, deterministic=False)(x))

    mem_mixer = InContextMemoryMixer(
        InContextMemory(network=_DropoutMemory(), heads=2, head_features=4, chunk=4,
                        objective=Objective("dot")))
    loop = Loop(8, layers=(0, 6), remat=True, exits=True, backprop_steps=1)
    model = CausalTransformer(
        vocab_size=32, emb_features=32, num_layers=7, num_heads=2, mlp_features=64, max_seq_len=16,
        loop=loop, dtype="float32", dropout_rate=0.0, attention_dropout_rate=0.0,
        layer_types=("attention",) * 6 + ("memory",), kinds={"memory": LayerKind(mixer=mem_mixer)})
    ids = jnp.asarray(np.random.default_rng(17710).integers(0, 32, (2, 8)), jnp.int32)
    tree = nn.unbox(model.init(jax.random.key(0), ids))
    cot = jnp.asarray(np.random.default_rng(17711).normal(size=(2, 8, 32)), jnp.float32)

    def step(passes, key_seed: int):
        extra = {} if passes is None else {"loop_passes": jnp.int32(passes)}

        def loss(params):
            out, sown = model.apply({**tree, "params": params}, ids, train=True, mutable=["exits"],
                                    rngs={"dropout": jax.random.key(key_seed)}, **extra)
            exit_states = jnp.stack(sown["exits"]["states"])
            return jnp.sum(out * cot) + 0.1 * jnp.sum(exit_states ** 2), (out, exit_states)

        return jax.jit(jax.value_and_grad(loss, has_aux=True))(tree["params"])

    (val_f, (out_f, ex_f)), grad_f = step(None, 42)
    (val_c, (out_c, ex_c)), grad_c = step(8, 42)
    (_, (out_other, _)), _ = step(None, 99)
    from reference_error import assert_rows_near

    assert not np.array_equal(np.asarray(out_f), np.asarray(out_other))
    assert_rows_near(np.asarray([[val_f]]), np.asarray([[val_c]]), "dropout val", scaled=1e-5)
    assert_rows_near(np.asarray(out_f).reshape(-1, out_f.shape[-1]),
                     np.asarray(out_c).reshape(-1, out_c.shape[-1]), "dropout out", scaled=1e-5)
    assert_rows_near(np.asarray(ex_f).reshape(-1, ex_f.shape[-1]),
                     np.asarray(ex_c).reshape(-1, ex_c.shape[-1]), "dropout exits", scaled=1e-5)
    for gf, gc in zip(jax.tree.leaves(grad_f), jax.tree.leaves(grad_c), strict=True):
        a, b = np.asarray(gf), np.asarray(gc)
        assert_rows_near(a.reshape(-1, a.shape[-1]), b.reshape(-1, b.shape[-1]), "dropout grad",
                         scaled=1e-5)

    # A dropout-enabled LoRA adapter targeting an exit-coda projection on a dropout-free loop block must
    # preserve native Linen scan RNG splitting (`pass_rngs is None`) for exact resume compatibility.
    from dew.lora import LoRA
    from dew.nn.backbones import looping

    plain_model = CausalTransformer(
        vocab_size=32, emb_features=32, num_layers=7, num_heads=2, mlp_features=64, max_seq_len=16,
        loop=loop, dtype="float32", dropout_rate=0.0, attention_dropout_rate=0.0)
    plain_tree = nn.unbox(plain_model.init(jax.random.key(0), ids))
    adapted = LoRA(rank=2, modules=("q_proj",), dropout=0.2).apply(plain_model, plain_tree, key=0)
    seen_pass_rngs: list[object] = []
    orig_opened = looping._Passes.opened

    def _spy_opened(self, module, x, passes=None):
        out = orig_opened(self, module, x, passes)
        seen_pass_rngs.append(self.pass_rngs)
        return out

    looping._Passes.opened = _spy_opened
    try:
        adapted.model.apply(adapted.variables, ids, train=True, rngs={"dropout": jax.random.key(7)})
    finally:
        looping._Passes.opened = orig_opened
    assert seen_pass_rngs == [None], seen_pass_rngs


CONTEXT_CONDITIONING = 8
"""The weighed check's declared seeds for the context-encoding decision (`seeds_for(..., conditioning=True)`
on the fleet): its cross-attention's one-element gates (alpha_cross_attn, alpha_dense), beside the embedding
and a norm's scale, left the unweighted check undecided at its `PASS_SEEDS` and at 512 seeds over larger
inputs alike (a gate's single number spreads one draw's ratio; the gate's own hint, fewer shared factors),
where each element weighed by the reference's own rounding there decides at 8."""


@pytest.mark.parametrize("count", [3])
def test_a_decision_heads_cap_program_whose_backbone_encodes_its_context_runs_both_passes_at_the_count(count):
    """A decision run whose backbone encodes each row's context in a pass of its own (`context_encoder=
    "backbone"`), read by cross-attention before its first layer, drawing its pass count per microbatch:
    the context's pass and the answering pass both run the backbone's loop at the drawn count
    (`BackboneCall.loop_passes`), so its loss and every gradient are on par from float64 with the decision
    over the backbone of that count's own (`with_passes`, whose both passes run its count; check 1). A
    context encoded at the cap beside an answer at the count is another model's, which this holds apart."""
    from decision_support import decision_rows
    from test_decision_context import QUESTION, ROWS

    from dew.data import ByteTokenizer
    from dew.data.dataset import DataPartition
    from dew.decision import DecisionObjective, Example, Specials
    from dew.nn.cross_attention import CrossAttention

    def objective(over):
        return DecisionObjective(over, tokenizer=ByteTokenizer(), specials=Specials(None, 10, 0, "\x00", 255),
                                 context_encoder="backbone")

    model = looped(steps=CAP).clone(max_seq_len=512, cross_attention=CrossAttention((0,), 32))
    fixed = model.with_passes(count)
    capped = objective(model)
    rows = [Example(text, QUESTION, {"pick": label}, context=note) for text, label, note in ROWS[:4]]
    batch = next(decision_rows(rows, 2, objective=capped.data()).train(DataPartition()))
    passes = jnp.full((len(batch["labels"]),), count, jnp.int32)

    initialized = jax.jit(capped.init)

    def draw(seed):
        # Its tree unboxed, as a step holds it, which the context's pass reads leaf by leaf.
        return flax.linen.unbox(initialized(jax.random.key(seed))), passes

    def own(variables, _):
        return counted_gradient(objective(fixed), batch)(variables)

    def own_in_float64(variables, _):
        # The fixed-count backbone in the truth's own precision.
        return counted_gradient(objective(fixed.clone(dtype=jnp.float64)), batch)(variables)

    # Each count's own model is Dew's (`dew_path`): an invariance claim, held against it compiled alike.
    assert_as_exact(jax.jit(counted_gradient(capped, batch)), dew_path(jax.jit(own)), draw,
                    f"a context-encoding decision at {count} passes", seeds=PASS_SEEDS,
                    truth_fn=jax.jit(own_in_float64), conditioning=CONTEXT_CONDITIONING)
