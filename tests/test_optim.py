"""Optimizer compatibility, QK clipping and schedule precision."""

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from flax import linen as nn
from reference_error import as_given, assert_as_exact

from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.optim import (
    Adam,
    Cosine,
    Exponential,
    Linear,
    OneCycle,
    OptimConfig,
    Power,
    PowerTail,
    post_step_order,
    scale_by_qk_clip,
    stepped,
)
from dew.optim_schedules import learning_rate, rates_of

GATED_CLIP_SEEDS = 128
"""Check 1's declared seeds for the gated query's clip against the paper's, sized paired (`seeds_for` with
Dew's clip as `dew_fn`) on armada at base 7853cfdf6 (job 20261109062353-1a4d7ce5): its two maxima a draw
left 8 Inconclusive at the verdict's 40 (the pooled ratio 1.238's interval [0.962, 1.674])."""


def clip_scale(s_max: jax.Array, tau: float, guard: float = 1e-6) -> jax.Array:
    """Per-head rescale `gamma`: `min(1, tau / (s + guard))` where the head
    exceeded the threshold, 1.0 elsewhere, including heads whose every logit
    is non-positive. The guard is MaxText's 1e-6 by default (its latent clip
    reads `minimum(1, tau / (s + 1e-6))`, which goes negative for such a
    head; Dew clips nothing there instead, since logits below zero need no
    bounding), and 0 for the paper's and Megatron Core's grouped clip,
    `min(1, tau / s)`."""
    s_max = jnp.asarray(s_max)
    # At least float32, as the clip computes it; a float64 truth's maxima stay float64.
    s_max = s_max.astype(jnp.promote_types(s_max.dtype, jnp.float32))
    return jnp.where(s_max > 0, jnp.minimum(1.0, tau / (s_max + guard)), 1.0)


@pytest.mark.check1_shards(seeds=128, per_task=64)
def test_a_gated_query_clips_its_query_half_and_bounds_the_logits():
    """Qwen3.5's output gate doubles each query head to [query | gate]. The
    paper's QK-Clip rescales the query and key weights and nothing else, so
    the gate half keeps its kernel bitwise, and the layer's logits, read
    again on the same tokens, are each head's own times its group's eta:
    the firing group lands on tau and the other keeps its maxima, tau
    between the two groups' largest. One layer, so the clip's input is the
    embeddings both times."""
    model = tiny_decoder(output_gate=True, num_layers=1)
    variables = nn.unbox(model.init(jax.random.key(0), jnp.ones((1, 8), jnp.int32)))
    ids = jnp.asarray(np.random.default_rng(1).integers(0, 32, (2, 8)), jnp.int32)
    _, sown = model.apply(variables, ids, mutable=["qk"])
    stats = sown["qk"]
    before = np.max(np.asarray(stats["layers_0"]["self_attn"]["max_logits"][0]), axis=0)
    tau = float(np.mean(before.reshape(2, 2).max(axis=1)))
    tx = scale_by_qk_clip(tau)
    params = variables["params"]
    initial = tx.init(params)
    updates, state = tx.update(jax.tree.map(jnp.zeros_like, params), initial, params, qk_stats=stats)
    clipped = stepped(params, updates, initial, state, post_step_order(tx, params))
    query, query_after = (np.asarray(tree["layers_0"]["self_attn"]["q_proj"]["kernel"]).reshape(16, 4, 2, -1)
                          for tree in (params, clipped))
    np.testing.assert_array_equal(query_after[:, :, 1], query[:, :, 1])
    eta = np.minimum(1.0, tau / before.reshape(2, 2).max(axis=1)).repeat(2)
    assert 0 < np.sum(eta < 1) < 4

    # Over drawn decoders and tokens, the maxima read after the clip on par with the maxima before it
    # times each group's eta (check 1), the truth both of the decoder in float64. The threshold is the
    # draw's, between the two groups' float32 maxima; the clip takes it as a number.
    initialized = jax.jit(lambda key: nn.unbox(model.init(key, jnp.ones((1, 8), jnp.int32))))

    def maxima(of, variables, ids):
        _, sown = of.apply(variables, ids, mutable=["qk"])
        return sown["qk"], jnp.max(sown["qk"]["layers_0"]["self_attn"]["max_logits"][0], axis=0)

    def draw(seed):
        variables = initialized(jax.random.key(seed))
        tokens = jax.random.randint(jax.random.key(seed + (1 << 20)), (2, 8), 0, 32)
        groups = np.asarray(maxima(model, variables, tokens)[1]).reshape(2, 2).max(axis=1)
        return variables, tokens, np.float32(np.mean(groups))

    @as_given
    def read_after(variables, ids, tau):
        stats, _ = maxima(model, variables, ids)
        tx = scale_by_qk_clip(float(tau))
        params = variables["params"]
        initial = tx.init(params)
        updates, state = tx.update(jax.tree.map(jnp.zeros_like, params), initial, params,
                                   qk_stats=stats)
        moved = stepped(params, updates, initial, state, post_step_order(tx, params))
        return maxima(model, {**variables, "params": moved}, ids)[1]

    def paper(of):
        def clipped_then_read(variables, ids, tau):
            # The paper's clip, written on the weights: each group's query heads and its key head by
            # the root of its eta, the gate half of each query head untouched; then the same tokens read.
            before = maxima(of, variables, ids)[1]
            root = jnp.sqrt(clip_scale(before.reshape(2, 2).max(axis=1), tau, guard=0.0))
            attention = dict(variables["params"]["layers_0"]["self_attn"])
            query = jnp.asarray(attention["q_proj"]["kernel"]).reshape(16, 2, 2, 2, -1)
            query = query.at[:, :, :, 0].multiply(root[None, :, None, None].astype(query.dtype))
            key = jnp.asarray(attention["k_proj"]["kernel"]).reshape(16, 2, -1) * root[None, :, None].astype(
                query.dtype)
            attention["q_proj"] = {**attention["q_proj"], "kernel": query.reshape(16, -1)}
            attention["k_proj"] = {**attention["k_proj"], "kernel": key.reshape(16, -1)}
            layer = {**variables["params"]["layers_0"], "self_attn": attention}
            return maxima(of, {**variables, "params": {**variables["params"], "layers_0": layer}}, ids)[1]
        return clipped_then_read

    assert_as_exact(read_after, paper(model), draw, "the gated query's clip", seeds=GATED_CLIP_SEEDS,
                    truth_fn=paper(model.clone(dtype=jnp.float64)))


def tiny_decoder(**overrides):
    fields = {'vocab_size': 32, 'emb_features': 16, 'num_layers': 2, 'num_heads': 4,
                  'num_kv_heads': 2, 'mlp_features': 32, 'max_seq_len': 8,
                  'qk_norm': False}
    fields.update(overrides)
    return CausalTransformer(**fields)


SCHEDULES = {
    "cosine": Cosine(peak_value=1e-2, warmup_steps=2, end_value=1e-3, init_value=1e-4),
    "linear": Linear(peak_value=3e-3, warmup_steps=2, decay_start=3, end_value=1e-4),
    # Rates forty decades apart: their ratio overflows float32, though each rate is a float32.
    "linear_wide": Linear(peak_value=1e-20, warmup_steps=2, decay_start=3, end_value=1e20),
    "exponential": Exponential(init_value=1e-2, end_value=1e-3, offset=1e-4),
    "power": Power(peak_value=2e-2, warmup_steps=2, a=4e-2, tail=PowerTail(start=4, end_value=1e-3)),
    "one_cycle": OneCycle(peak_value=1e-2),
    # A warmup from zero, a schedule of zeros, and ends forty decades apart.
    "one_cycle_from_zero": OneCycle(peak_value=1e-2, init_value=0.0),
    "one_cycle_zero": OneCycle(peak_value=0.0, init_value=0.0, end_value=0.0),
    "one_cycle_wide": OneCycle(peak_value=1e20, init_value=1e-20, end_value=1e-20),
}


def rate_fields(name: str, multiplier: float) -> dict[str, float]:
    """`SCHEDULES[name]`'s rate-valued fields times `multiplier`, the products in double: the values a
    run injects, one-cycle's derived init and end resolved as torch derives them."""
    schedule, m = SCHEDULES[name], multiplier
    if isinstance(schedule, Cosine):
        return {"init": schedule.init_value * m, "peak": schedule.peak_value * m}
    if isinstance(schedule, Linear):
        return {"peak": schedule.peak_value * m, "end": schedule.end_value * m}
    if isinstance(schedule, Exponential):
        return {"init": schedule.init_value * m, "end": schedule.end_value * m, "offset": schedule.offset * m}
    if isinstance(schedule, Power):
        assert schedule.tail is not None
        return {"peak": schedule.peak_value * m, "a": schedule.a * m, "tail": schedule.tail.end_value * m}
    # torch's defaults: the start the peak over 25, the end the start over 1e4.
    init = schedule.peak_value / 25 if schedule.init_value is None else schedule.init_value
    end = init / 1e4 if schedule.end_value is None else schedule.end_value
    return {"peak": schedule.peak_value * m, "init": init * m, "end": end * m}


def optax_schedule(name: str, fields, steps: int = 10) -> optax.Schedule:
    """`SCHEDULES[name]` over `steps` at the rate `fields` (`rate_fields`), as optax's own pieces build
    it: Python floats for a float64 truth, or a run's injected values. What optax's builders branch on
    (a cosine's floor, a decay's rate) is a ratio of the configured rates, which a multiplier leaves as
    it is, so it stays a constant; and for the two schedules optax has none of, lm-engine's power law
    and torch's one-cycle, their published formulas in optax's pieces (`optax.join_schedules`). The
    count is the default float, float32 for the reference and float64 for its truth."""
    schedule, f = SCHEDULES[name], fields
    if isinstance(schedule, Cosine):
        # `optax.warmup_cosine_decay_schedule`, its floor the configured fields' ratio.
        floor = schedule.end_value / schedule.peak_value
        return optax.join_schedules([optax.linear_schedule(f["init"], f["peak"], schedule.warmup_steps),
                                     optax.cosine_decay_schedule(f["peak"], steps - schedule.warmup_steps,
                                                                 alpha=floor)], [schedule.warmup_steps])
    if isinstance(schedule, Linear):
        start = schedule.decay_start
        return optax.join_schedules([optax.linear_schedule(0.0, f["peak"], schedule.warmup_steps),
                                     optax.constant_schedule(f["peak"]),
                                     optax.linear_schedule(f["peak"], f["end"], steps - start)],
                                    [schedule.warmup_steps, start])
    if isinstance(schedule, Exponential):
        decay = optax.exponential_decay(f["init"], steps, schedule.end_value / schedule.init_value,
                                        end_value=f["end"])
        return lambda count: f["offset"] + decay(count)
    if isinstance(schedule, Power):
        assert schedule.tail is not None
        warmup, start = schedule.warmup_steps, schedule.tail.start

        def law(step):
            counted = jnp.asarray(step, jnp.result_type(float))
            return jnp.minimum(f["peak"], f["a"] * (counted * schedule.c) ** schedule.b)
        warm = jnp.minimum(f["peak"], f["a"] * (warmup * schedule.c) ** schedule.b)
        return optax.join_schedules([optax.linear_schedule(0.0, warm, warmup),
                                     lambda count: law(count + warmup),
                                     optax.linear_schedule(law(start), f["tail"], steps - start)],
                                    [warmup, start])
    # torch's two half cosines (`OneCycle`) as optax's cosine decays from the peak, up from `init` to it
    # by the first read backwards from `rise` and down to `end` by the second at the run's last step,
    # where this run's phase ends fall on steps; a schedule of zeros is zero throughout.
    rise, last = round(schedule.warmup_fraction * steps - 1), steps - 1
    configured = rate_fields(name, 1.0)
    if configured["peak"] == 0:
        return optax.constant_schedule(f["peak"])
    up, down = configured["init"] / configured["peak"], configured["end"] / configured["peak"]
    rising = optax.cosine_decay_schedule(f["peak"], rise, alpha=up)
    falling = optax.cosine_decay_schedule(f["peak"], last - rise, alpha=down)
    return optax.join_schedules([lambda count: rising(rise - count), falling], [rise])


RATE_SEEDS = 32
"""Check 1's declared seeds for a scheduled rate against optax's float32 schedule, sized paired by
`seeds_for` on armada: the most any schedule took (the one-cycle's)."""

RATE_MULTIPLIERS = 64
"""The multipliers a draw scales a schedule's rates by, one rate of each step's leaf apiece."""


def test_a_one_cycle_stepped_from_its_state_is_the_callable_a_run_before_its_state_stepped():
    """A one-cycle schedule over 101 steps rising 90% of them (89.9 steps) is, at every count, the value the
    plain callable an earlier Dew stepped gave (`ScheduleBase.schedule`, a momentum's held as Optax's
    `WrappedScheduleState`), from the rates and step horizons a run's state holds in float32: its fall's
    length (100 less 89.9) is taken on the host as the callable's was, not from the two rounded (row 19286).
    Its fall runs from 1 to 1e-7, so lengths two ulps apart move its values past their rounding."""
    from dew.optim_schedules import RateState, stepped_rate

    schedule = OneCycle(peak_value=1.0, init_value=1e-3, end_value=1e-7, warmup_fraction=0.9)
    steps = 101
    rates = {name: jnp.float32(value) for name, value in schedule.rates().items()}
    horizons = {name: jnp.float32(value) for name, value in schedule.horizons(steps).items()}
    counts = jnp.arange(steps + 1)
    stated = jax.vmap(lambda count: stepped_rate(schedule, steps, RateState(count, rates, horizons)))(counts)
    np.testing.assert_array_equal(np.asarray(stated), np.asarray(jax.vmap(schedule.schedule(steps))(counts)))


def test_a_one_cycle_state_an_earlier_dew_stepped_resumes_on_the_fall_it_stepped():
    """A one-cycle schedule's state an earlier Dew stepped (`RateState` holding its rise and last alone, its
    fall derived as it stepped, in float32) restores with that fall, its last less its rise as rounded (100
    less 89.9 over 101 steps rising 90%), not the one the host derives a run anew (row 19310): an exact
    resume steps on as it stepped; a state stepped by the plain callable keeps the host's (row 19286)."""
    from dew.checkpoints._legacy import migrated, migration
    from dew.optim_schedules import RateState

    schedule = OneCycle(peak_value=1.0, init_value=1e-3, end_value=1e-7, warmup_fraction=0.9)
    rates = {name: jnp.float32(value) for name, value in schedule.rates().items()}
    horizons = {name: jnp.float32(value) for name, value in schedule.horizons(101).items()}
    template = {"schedule": RateState(jnp.int32(7), rates, horizons)}
    stored = {"schedule": RateState(jnp.int32(7), rates, {name: horizons[name] for name in ("rise", "last")})}
    restored = migrated(stored, migration(template, stored))["schedule"]
    assert isinstance(restored, RateState)
    fall = restored.horizons["fall"]
    stepped = horizons["last"] - horizons["rise"]
    assert fall == stepped != horizons["fall"], (fall, stepped, horizons["fall"])


def test_a_one_cycle_state_resumed_unchanged_steps_its_first_update_on_its_own_fall():
    """A run's one-cycle state holding the fall an earlier Dew stepped (its last less its rise in float32,
    `_legacy`'s migration of it, row 19310), configured as a resumed run's is (`with_config_rates`) at its
    unchanged 101 steps rising 90%: it keeps that fall, which its reported rate and first update read, not
    the host's another run derives; a reclocked run takes its own."""
    import optax

    from dew.optim_schedules import RateState, _scheduled, stepped_rate, with_config_rates

    schedule = OneCycle(peak_value=1.0, init_value=1e-3, end_value=1e-7, warmup_fraction=0.9)
    config, params = OptimConfig(optimizer=Adam(), schedule=schedule, clip=0), {"w": jnp.ones(())}
    solver, host = config.build(101), schedule.horizons(101)
    stepped = jnp.float32(host["last"]) - jnp.float32(host["rise"])

    def resumed(node):
        # As a run of that Dew left it at update 95: its horizons the run's, its fall as it stepped.
        if not isinstance(node, RateState):
            return node
        return node._replace(updates=jnp.full_like(node.updates, 95), horizons={
            **{name: jnp.float32(value) for name, value in host.items()}, "fall": stepped})

    def rate(state) -> jax.Array:
        injected = [node for node in jax.tree.leaves(
            state, is_leaf=lambda node: isinstance(node, optax.InjectStatefulHyperparamsState))
            if isinstance(node, optax.InjectStatefulHyperparamsState)]
        return injected[0].hyperparams["learning_rate"]

    held = jax.tree.map(resumed, solver.init(params), is_leaf=_scheduled)
    configured = with_config_rates(held, config, 101, clocked=False)
    rates = {name: jnp.float32(value) for name, value in schedule.rates().items()}
    horizons = {name: jnp.float32(value) for name, value in host.items()}
    own = stepped_rate(schedule, 101, RateState(jnp.int32(95), rates, {**horizons, "fall": stepped}))
    assert rate(configured) == own != stepped_rate(schedule, 101, RateState(jnp.int32(95), rates, horizons))
    update, _ = solver.update({"w": jnp.ones(())}, configured, params)
    assert update["w"] == -own, (update, own)
    reclocked = with_config_rates(held, config, 120, clocked=False)
    assert rate(reclocked) != own


@pytest.mark.parametrize("name", sorted(SCHEDULES))
def test_a_scheduled_rate_is_as_near_float64_as_optaxs(name):
    """Compare the rate actually reported by the solver with Optax's injected unit-gradient
    update over ten steps. Each multiplier supplies its own fields, rounded once on injection.
    The reference must take dynamic float32 operands too (row 1660)."""
    schedule, params, unit = SCHEDULES[name], {"w": jnp.ones(3)}, {"w": jnp.ones(())}
    solver = OptimConfig(optimizer=Adam(), schedule=schedule, clip=0).build(10)
    initial = solver.init(params)
    update = jax.jit(jax.vmap(solver.update, in_axes=(None, 0, None)))

    def factory(init=None, peak=None, end=None, offset=None, a=None, tail=None):
        held = {"init": init, "peak": peak, "end": end, "offset": offset, "a": a, "tail": tail}
        return optax.scale_by_learning_rate(optax_schedule(name, {key: value for key, value in held.items()
                                                                   if value is not None}), flip_sign=False)

    injected = optax.inject_hyperparams(factory, hyperparam_dtype=jnp.float32)(**rate_fields(name, 1.0))
    injected_state = injected.init(unit)
    injected_update = jax.jit(jax.vmap(injected.update, in_axes=(None, 0)))

    def draw(seed):
        return (np.exp(np.random.default_rng(seed).uniform(-3.0, 3.0, RATE_MULTIPLIERS)),)

    def batched(state, fields, group):
        """Give each multiplier an independent optimizer state with its own rates."""
        def at(path, leaf):
            if len(path) >= 2 and path[-2] == jax.tree_util.GetAttrKey(group):
                return jnp.asarray([values[path[-1].key] for values in fields], leaf.dtype)
            return jnp.broadcast_to(leaf, (len(fields), *jnp.shape(leaf)))
        return jax.tree_util.tree_map_with_path(at, state)

    def dew(multipliers):
        fields = [rates_of(schedule, float(multiplier)) for multiplier in multipliers]
        state = batched(initial, fields, "rates")
        rates = {}
        for step in range(10):
            _, state = update(params, state, params)
            rates[f"step {step}"] = jnp.asarray(learning_rate(state))
        return rates

    def optax_rates(multipliers):
        fields = [rate_fields(name, float(multiplier)) for multiplier in multipliers]
        state = batched(injected_state, fields, "hyperparams")
        rates = {}
        for step in range(10):
            stepped_rate, state = injected_update(unit, state)
            rates[f"step {step}"] = stepped_rate["w"]
        return rates

    @as_given
    def truth(multipliers):
        # Vector-valued rates share the same scalar clock. A floating count keeps division in float64.
        fields = [rate_fields(name, float(multiplier)) for multiplier in multipliers]
        values = optax_schedule(name, {key: np.asarray([row[key] for row in fields]) for key in fields[0]})
        return {f"step {step}": values(jnp.asarray(step, jnp.float64)) for step in range(10)}

    assert_as_exact(as_given(dew), as_given(optax_rates), draw, f"the {name} rate", seeds=RATE_SEEDS,
                    truth_fn=truth)


NEWTON_SCHULZ_SEEDS = 8
"""Check 1's declared seeds for a stack's Newton-Schulz against optax's of each of its matrices, sized paired
by `seeds_for` on armada: 8 for each of its three shapes."""


@pytest.mark.parametrize("shape", [(3, 96, 16), (3, 16, 96), (2, 24, 24)], ids=["tall", "wide", "square"])
def test_each_matrix_of_a_stack_newton_schulz_orthogonalizes_is_as_near_float64_as_optaxs(shape):
    """A stack's Newton-Schulz (`dew.newton_schulz.newton_schulz`), its Frobenius scale folded into the first
    step where the stack is more than twice as long as it is short, is as near its float64 iteration as
    optax's orthogonalization of each of its matrices."""
    from optax.contrib._muon import orthogonalize_via_newton_schulz

    from dew.newton_schulz import NEWTON_SCHULZ, newton_schulz

    def draw(seed):
        return (np.random.default_rng(seed).standard_normal(shape).astype(np.float32),)

    def optax_stack(stack):
        coefficients = jnp.asarray(NEWTON_SCHULZ, stack.dtype)
        return jnp.stack([orthogonalize_via_newton_schulz(matrix, coefficients, 5, eps=1e-8)
                          for matrix in stack])

    assert_as_exact(lambda stack: newton_schulz(stack, NEWTON_SCHULZ, 5, 1e-8), optax_stack, draw,
                    f"a {'x'.join(map(str, shape))} stack's Newton-Schulz", seeds=NEWTON_SCHULZ_SEEDS)


def test_a_muon_step_on_fp16_operands_of_a_small_update_is_finite():
    """A Muon step whose Newton-Schulz runs on fp16 operands (`ns_precision='F16_F16_F32'`) over a long
    matrix of a small norm (one entry of 0.002) is finite: its Frobenius scale divides the matrix before
    its Gram, where folded into the Gram the scale's square passed fp16's range and turned its zeros NaN."""
    from dew.optim import scale_by_muon

    update = {"w": jnp.zeros((256, 1024), jnp.float32).at[3, 5].set(0.002)}
    transform = scale_by_muon(nesterov=False, ns_precision="F16_F16_F32")
    stepped, _ = transform.update(update, transform.init(update), update)
    assert bool(jnp.all(jnp.isfinite(stepped["w"]))), stepped["w"]


@pytest.mark.parametrize("optimizer", ["muon", "adamw"])
def test_a_clipped_optimizer_reads_a_bfloat16_gradient_as_its_float32_widening_bit_for_bit(optimizer):
    """An optimizer a config builds with a clip reads each gradient leaf widened to float32 itself
    (`dew.optim.widens`, the trainer's wrapper of it too): handed a float32 parameter's bfloat16 gradient as
    it arrived, its update and state are those the gradient widened first gave it, bit for bit, so a step
    hands it the gradient unwidened and no float32 copy of it stands beside the reads that widen it (a reduce-
    scattered expert bank's 128 MiB on a B300); without a clip it reads the gradient as given."""
    from dew.optim import AdamW, Muon, declaring, widens

    keys = jax.random.split(jax.random.key(16875), 4)
    params = {"w": jax.random.normal(keys[0], (64, 128), jnp.float32),
              "b": jax.random.normal(keys[1], (128,), jnp.float32)}
    gradient = {"w": jax.random.normal(keys[2], (64, 128), jnp.bfloat16) * 4,
                "b": jax.random.normal(keys[3], (128,), jnp.bfloat16) * 4}
    made = Muon() if optimizer == "muon" else AdamW()
    built = OptimConfig(optimizer=made, lr=1e-2, clip=1.0).build(10)
    assert widens(built) and widens(declaring(built, dict))
    assert not widens(OptimConfig(optimizer=made, lr=1e-2).build(10))
    state = built.init(params)
    widened = jax.tree.map(lambda leaf: leaf.astype(jnp.float32), gradient)
    for given in (gradient, widened):
        for leaf, expected in zip(jax.tree.leaves(built.update(given, state, params)),
                                  jax.tree.leaves(built.update(widened, state, params)), strict=True):
            np.testing.assert_array_equal(np.asarray(leaf), np.asarray(expected))


def test_a_long_stacks_newton_schulz_of_no_steps_is_its_frobenius_normalized_input():
    """Newton-Schulz of no iterations over a stack more than twice as long as it is short (whose Frobenius
    first step folds its normalization into the step, `newton_schulz`) is the stack divided by its Frobenius
    norm, as any other stack's is: no step runs, so none may hold the normalization."""
    from dew.newton_schulz import NEWTON_SCHULZ, newton_schulz

    stack = jnp.ones((1, 96, 16), jnp.float32)
    normalized = stack / (jnp.linalg.norm(stack, axis=(-2, -1), keepdims=True) + 1e-8)
    np.testing.assert_array_equal(np.asarray(newton_schulz(stack, NEWTON_SCHULZ, steps=0, eps=1e-8)),
                                  np.asarray(normalized))


def test_a_clipped_run_of_bfloat16_parameters_keeps_its_parameter_typed_moments_over_a_window():
    """A clipped optimizer whose moments a run keeps in its parameters' dtype (`state_dtype="params"`) over
    bfloat16 parameters reads each gradient in its parameter's dtype (`dew.optim.widens`, widening a leaf to
    its parameter's dtype alone): its moments stay bfloat16, so a window of two microbatches, whose commit and
    idle branches hold one optimizer state, compiles and steps, where a gradient widened to float32 promoted
    the moments and the two branches' states disagreed."""
    from dew.batch import TEXT_KEY
    from dew.nn.numerics import Dtypes, Numerics
    from dew.objectives.lm import LMObjective
    from dew.optim import AdamW
    from dew.training import MeshSpec, Trainer

    model = CausalTransformer(vocab_size=64, emb_features=32, num_layers=1, num_heads=2, num_kv_heads=1,
                              mlp_features=64, max_seq_len=16, dtype=jnp.bfloat16)
    clipped = OptimConfig(optimizer=AdamW(state_dtype="params"), lr=1e-3, clip=1.0)
    trainer = Trainer(LMObjective(model, seq_len=8), clipped, key=jax.random.key(0), mesh=MeshSpec(),
                      accumulation=2, checkpoints=None, tracker=None,
                      numerics=Numerics(Dtypes(params="bfloat16")))
    trainer._horizon(2)
    state = trainer.initial_state()
    batch = {TEXT_KEY: jnp.asarray(np.random.default_rng(0).integers(1, 64, (16, 9)), jnp.int32)}
    step = trainer.compile(state, batch)
    for _ in range(4):
        state, loss, *_ = step(state, batch)
    moments = {jnp.dtype(leaf.dtype) for leaf in jax.tree.leaves(state.opt_state) if np.ndim(leaf) >= 2}
    assert moments == {jnp.dtype(jnp.bfloat16)} and np.isfinite(float(loss)), (moments, loss)


def test_a_loops_table_of_vectors_steps_by_adamw_undecayed_and_a_group_stack_keeps_its_partition():
    """A loop's table of vectors (`[loop_rows, embed]`, a write controller's scale a knot,
    `muon_axes.TABLE_AXES`) is its vectors: AdamW steps it with no weight decay, as it does a bias. A group's
    stack of the same shape (`[groups, embed]`) stays the matrix Muon stepped, as a run's saved partition
    holds it, so its optimizer state resumes where it was written."""
    from dew.batch import unboxed
    from dew.mesh import LOOP_ROWS
    from dew.nn.sharding import boxed, boxed_axes, declared
    from dew.optim import muon_partition

    class Scales(nn.Module):
        @nn.compact
        def __call__(self, x):
            shape = (3, x.shape[-1])
            table = self.param("table", declared(nn.initializers.ones, (LOOP_ROWS, "embed")), shape)
            stack = self.param("stack", declared(nn.initializers.ones, ("groups", "embed")), shape)
            return x * (table + stack).sum(0)

    draw = Scales().init(jax.random.key(0), jnp.ones((2, 4)))
    with boxed(boxed_axes(draw)):
        placed = muon_partition(unboxed(draw)["params"])
    assert placed == {"['table']": "adamw: a bias or of rank below two", "['stack']": "muon"}, placed
