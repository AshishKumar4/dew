"""Support replay: filtered sampling becomes trainable.

A top-k/top-p sampler draws from the renormalized kept set, and the engine
reports that filtered log-probability as the behavior likelihood. The trainer
reproduces it by renormalizing over the recorded support (DeepSeek-V3.2
section 3.1, "keep sampling mask"; slime `_build_topp_keep_mask`). The
fixture is Dew's own sampler: its decode loop reports the filtered
likelihoods, and the packed GRPO scoring of the same draws with the recorded
supports must match them, softcapped models included.
"""

import jax
import jax.numpy as jnp
import numpy as np
import optax
from affine_run import dataset
from arm_arithmetic import summed_as_run, widened
from flax import linen as nn
from model_support import compiled_init, float64_twin
from reference_error import as_given, assert_as_exact

from dew.batch import FROZEN
from dew.lora import LoRA
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.objectives.lm import LMObjective
from dew.objectives.lm.chunked import model_logits
from dew.objectives.rl.grpo import GRPOObjective
from dew.objectives.rl.sessions import Call, Session, Status, pack
from dew.sampling.text import Sampling
from dew.training import Layout, MeshSpec, Trainer, TrainerAdvanced

VOCAB, PROMPT, NEW = 48, 3, 6


def policy(softcap=None, temperature=0.7, adapted=False):
    """The objective, its variables and its sampling at `temperature` with top-k 12 and top-p 0.8.
    `adapted` puts LoRA factors on the head, moved off zero, so no matrix alone is it."""
    sampling = Sampling(temperature=temperature, top_k=12, top_p=0.8)
    model = CausalTransformer(vocab_size=VOCAB, emb_features=32, num_layers=2, num_heads=2,
                              num_kv_heads=1, mlp_features=64, max_seq_len=16,
                              final_logit_softcap=softcap, tie_embeddings=False)
    variables = None
    if adapted:
        base = compiled_init(model, jax.random.key(0), jnp.zeros((1, 4), jnp.int32))
        adapter = LoRA(rank=2, modules=("lm_head",)).apply(model, base, key=1)
        model, variables = adapter.model, adapter.variables
    obj = LMObjective(model, PROMPT + NEW - 1, variables=variables)
    params = nn.unbox(obj.init(jax.random.key(0)))
    if softcap is not None:
        # Large enough logits that the cap bends them.
        params = jax.tree.map(lambda leaf: leaf * 3.0, params)
    if adapted:
        params = {**params, "params": jax.tree.map(
            lambda leaf: jax.random.normal(jax.random.key(2), leaf.shape, leaf.dtype), params["params"])}
    return obj, params, sampling


def sampled(obj, params, sampling, key: int):
    """Full-length draws under `key` of `REPLAY_PROMPTS` prompts drawn by it, each a session of one call
    holding the sampler's filtered likelihoods and each drawn id's support, read off the same logits the
    sampler filtered."""
    prompts = np.random.default_rng(key).integers(1, VOCAB, (REPLAY_PROMPTS, PROMPT)).tolist()
    drawn = obj.policy(params, sampling)(prompts, NEW, key=key).host()
    assert (drawn.lengths == NEW).all(), "the fixture wants full-length draws"
    tokens = jnp.asarray(drawn.tokens)
    hidden = obj.token_scores(params, tokens).hidden
    logits = model_logits(obj.model, params, hidden)
    flat = logits.reshape(-1, VOCAB)
    for transform in sampling.transforms():
        flat = transform(None, flat)
    kept = np.isfinite(np.asarray(flat)).reshape(logits.shape)
    rollouts = []
    for row in range(tokens.shape[0]):
        ids = [int(token) for token in np.asarray(tokens[row])]
        support = tuple(tuple(int(token) for token in np.flatnonzero(kept[row, position - 1]))
                        for position in range(PROMPT, PROMPT + NEW))
        call = Call(
            tuple(ids[:PROMPT]),
            tuple(ids[PROMPT:]),
            tuple(float(value) for value in drawn.behavior_log_probs[row]),
            "length",
            0,
            support=support,
        )
        rollouts.append(Session("t", "g", row, 0, (call,), Status.COMPLETED, float(row)))
    return rollouts


REPLAY_SEEDS = 64
"""Check 1's declared draws of the packed rescoring against the sampler's own filtered likelihoods, sized by
`seeds_for` paired: the two read one model's logits, so they share their upstream rounding."""
REPLAY_PROMPTS = 16
"""The prompts a draw generates from: two prompts' twelve likelihoods a draw resolved no ratio in 512."""


def test_an_adapted_head_rescores_its_support_and_trains_its_factors_alone():
    """No matrix alone is a head with LoRA factors on it, so the packed GRPO
    scoring renormalizes the whole exact logits over each recorded support,
    as exact as the sampler's own filtered likelihoods over drawn generations
    (check 1, the truth the scoring in float64). A Trainer step on GRPO's
    loss moves every factor and leaves the frozen base as it was."""
    obj, params, sampling = policy(adapted=True)
    grpo = GRPOObjective(obj.model, obj.seq_len, sampling_temperature=sampling.temperature, variables=params)
    wide = GRPOObjective(float64_twin(obj.model), obj.seq_len, sampling_temperature=sampling.temperature,
                         variables=widened(params))
    # A row a prompt, in whole rows for every device: each draw's sessions are full length (`sampled`), each
    # filling a row of PROMPT + NEW alone.
    rows = -(-REPLAY_PROMPTS // jax.device_count()) * jax.device_count()

    def draw(seed):
        # The sampler records the reference inside the draw, so it samples in the arithmetic check 1 runs
        # Dew's arm in (`summed_as_run`: fp32 product sums, as its users run it), not the suite's wide sums,
        # which would hold the sampler's likelihoods nearer float64 than any user's run of it (row 16016).
        with summed_as_run():
            rollouts = sampled(obj, params, sampling, seed)
        return (pack(rollouts, PROMPT + NEW, rows=rows, support_capacity=12 * NEW),)

    def rescored(objective, variables):
        def scored(batch):
            return jnp.where(batch["response_mask"] != 0, objective.packed_log_probs(variables, batch), 0)
        return scored

    @as_given
    def recorded(batch):
        return np.where(batch["response_mask"] != 0, batch["behavior_log_probs"], 0)

    assert_as_exact(rescored(grpo, params), recorded, draw, "support rescoring", seeds=REPLAY_SEEDS,
                    truth_fn=rescored(wide, widened(params)))

    (batch,) = draw(0)

    data = dataset(lambda: iter([batch]), batch=rows)
    trainer = Trainer(grpo, optax.sgd(0.1), key=jax.random.key(3), mesh=MeshSpec(),
                      advanced=TrainerAdvanced(layout=Layout(min_shard=2**30)))
    initial = trainer.initial_state()
    state = trainer.fit(data, steps=1)
    leaves = {name: [jax.tree.leaves(tree.variables[name]) for tree in (initial, state)]
              for name in (FROZEN, "params")}
    for before, after in zip(*leaves[FROZEN], strict=True):
        np.testing.assert_array_equal(before, after)
    assert all(np.any(before != after) for before, after in zip(*leaves["params"], strict=True))
    _check_logits_support_paired_gather_sharded()


def _check_logits_support_paired_gather_sharded() -> None:
    """Row 18925: `logits_support_log_probs` gathers only `[B, C]` scalar `(column, vocab)` entries on
    Explicit sequence/vocab meshes without materializing `[B, C, V]` or all-gathering vocabulary."""
    from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec as P
    from reference_error import assert_rows_near

    from dew.nn.programs import equations
    from dew.objectives.lm.chunked import logits_support_log_probs

    rng = np.random.default_rng(18925)
    b, seq, vocab, cap = 4, 8, 32, 12
    logits = jnp.asarray(rng.normal(size=(b, seq, vocab)) * 0.5, jnp.float32)
    targets = jnp.asarray(rng.integers(0, vocab, size=(b, seq)), jnp.int32)
    # Pair every present column with its target id (plus distractors and -1 pad slots) for finite log_probs.
    base_cols = jnp.asarray([0, 0, 1, 1, 2, 2, 3, 3, 4, 4, -1, -1], jnp.int32)
    cols = jnp.broadcast_to(base_cols, (b, cap))
    ids = jnp.asarray(rng.integers(0, vocab, size=(b, cap)), jnp.int32)
    for slot in range(5):
        ids = ids.at[:, 2 * slot].set(targets[:, slot])
    cot = jnp.asarray(rng.normal(size=(b, seq)) * 0.2, jnp.float32)

    def loss_fn(lg, tg, s_ids, s_cols):
        lps, present = logits_support_log_probs(lg, tg, s_ids, s_cols, temperature=0.8)
        return jnp.sum(jnp.where(present, lps * cot, 0.0)), (lps, present)

    (ref_val, (ref_lps, ref_pres)), ref_grad = jax.jit(jax.value_and_grad(loss_fn, has_aux=True))(
        logits, targets, ids, cols)
    ax = AxisType.Explicit
    for names, l_spec, t_spec in (
        (("data", "tensor"), P("data", None, "tensor"), P("data", None)),
        (("sequence", "tensor"), P(None, "sequence", "tensor"), P(None, "sequence")),
    ):
        mesh = Mesh(np.asarray(jax.devices()[:4]).reshape(2, 2), names, axis_types=(ax, ax))
        with jax.set_mesh(mesh):
            lg_sh = jax.device_put(logits, NamedSharding(mesh, l_spec))
            tg_sh = jax.device_put(targets, NamedSharding(mesh, t_spec))
            ids_sh = jax.device_put(ids, NamedSharding(mesh, P(t_spec[0], None)))
            cols_sh = jax.device_put(cols, NamedSharding(mesh, P(t_spec[0], None)))
            traced = jax.make_jaxpr(jax.value_and_grad(loss_fn, has_aux=True))(
                lg_sh, tg_sh, ids_sh, cols_sh)
            for eqn in equations(traced.jaxpr):
                for outvar in eqn.outvars:
                    shape = getattr(outvar.aval, "shape", ())
                    assert shape != (b, cap, vocab) and shape != (b // 2, cap, vocab), (
                        names, eqn.primitive.name, shape)
                assert eqn.primitive.name != "all_gather" or eqn.params.get("axis_name") != "tensor", eqn
            (got_val, (got_lps, got_pres)), got_grad = jax.jit(
                jax.value_and_grad(loss_fn, has_aux=True))(lg_sh, tg_sh, ids_sh, cols_sh)
        np.testing.assert_array_equal(np.asarray(got_pres), np.asarray(ref_pres))
        assert_rows_near(np.asarray([[got_val]], np.float64), np.asarray([[ref_val]], np.float64),
                         f"paired gather value {names}", scaled=1e-5)
        assert_rows_near(np.asarray(got_lps, np.float64), np.asarray(ref_lps, np.float64),
                         f"paired gather lps {names}", scaled=1e-5)
        assert_rows_near(np.asarray(got_grad, np.float64).reshape(-1, vocab),
                         np.asarray(ref_grad, np.float64).reshape(-1, vocab),
                         f"paired gather grad {names}", scaled=1e-5)


