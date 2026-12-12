"""Optimizer compatibility, QK clipping and schedule precision."""

import dataclasses
import json

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from flax import linen as nn
from optim_support import LR
from reference_error import as_given, assert_as_exact

from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.numerics import ACCURATE
from dew.optim import (
    Adam,
    Cosine,
    Exponential,
    Linear,
    Muon,
    OneCycle,
    OptimConfig,
    Power,
    PowerTail,
    post_step_order,
    scale_by_qk_clip,
    stepped,
)
from dew.optim_schedules import learning_rate, rates_of
from tools.muonclip_reference import clip_scale


@pytest.mark.parametrize(("recorded", "forms", "stated"), [
    ("bfloat16", "fast", None), ("bfloat16", "accurate", "BF16_BF16_F32"),
    ("bfloat16", "accurate attention", "BF16_BF16_F32"),
    ("tensorfloat32", "fast", "TF32_TF32_F32"), ("float32", "accurate", "F32_F32_F32")])
def test_a_run_saved_with_a_newton_schulz_level_loads_with_its_dot_algorithm(recorded, forms, stated,
                                                                             tmp_path):
    """A Muon run saved while its options named the Newton-Schulz precision by a matmul level loads with
    that level's dot algorithm (`dew.config.earlier.earlier_newton_schulz`): bfloat16 the run's numerics'
    own in their fast forms, none stated, and stated where the run's forms are accurate, whose own is
    float32 (row 2753), a run saved before its trainer held a precision policy accurate by its
    `attention_form` among them; tensorfloat32 and float32 their algorithms, whose Muon builds."""
    from run_kinds import lm

    from dew.config import RunConfig

    run = lm(tmp_path, drawn=False)
    trainer = run.trainer if forms == "fast" else dataclasses.replace(run.trainer, precision=ACCURATE)
    run = dataclasses.replace(run, trainer=trainer, optim=OptimConfig(optimizer=Muon(ns_precision=recorded),
                                                                      lr=LR))
    run.save(str(tmp_path / "saved"))
    if forms == "accurate attention":
        written = tmp_path / "saved" / "run.json"
        record = json.loads(written.read_text())
        trainer = {name: value for name, value in record["fields"]["trainer"].items() if name != "precision"}
        record["fields"]["trainer"] = {**trainer, "attention_form": "accurate"}
        written.write_text(json.dumps(record))
    loaded = RunConfig.load(str(tmp_path / "saved"))
    muon = loaded.optim.optimizer
    assert isinstance(muon, Muon) and muon.ns_precision == stated
    loaded.optim.build(10)


GATED_CLIP_SEEDS = 128
"""Check 1's declared seeds for the gated query's clip against the paper's, sized paired (`seeds_for` with
Dew's clip as `dew_fn`) on armada at base 7853cfdf6 (job 20261109062353-1a4d7ce5): its two maxima a draw
left 8 Inconclusive at the verdict's 40 (the pooled ratio 1.238's interval [0.962, 1.674])."""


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


@pytest.mark.parametrize("name", sorted(SCHEDULES))
def test_a_scheduled_rate_is_as_near_float64_as_optaxs(name):
    """The rate a configured optimizer reports at each of a ten-step run's updates, its schedule's
    rates times a multiplier, is on par with the rate optax's own form for rates set at run time
    steps at (check 1): the rates injected as hyperparameters (`optax.inject_hyperparams`), the
    schedule built from their values at each update (`optax_schedule`) and read as the update of a
    unit gradient (`optax.scale_by_learning_rate`), the truth that schedule in float64. Dew holds the
    rate fields as operands, each rounded once as optax's injected values are, where a scale times
    the schedule's ratios to it rounded three times and overflowed where two rates are far apart
    (ledger 1660). Against optax's schedule of Python floats, whose constants fold in double, both
    forms sit further from float64, the cosine's 2.4 times and the linear decay's 3.5 times at worst:
    a float32 schedule's own arithmetic on values a run sets, which every one-executable form shares
    (an approved exception to the gate's reference, ledger 1660). Each step's rate is a leaf over a
    draw's multipliers; every multiplier's state holds its fields (`rates_of`, as a `ParamGroup`'s
    multiplier sets them) and steps through the one compiled update, which the fields being operands
    makes possible."""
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

    def batched(state, fields, held):
        """`state` once for each multiplier, its rate fields at `fields`' values where `held` names them."""
        def at(path, leaf):
            name_at = held(path)
            if name_at is not None:
                return jnp.asarray([values[name_at] for values in fields], leaf.dtype)
            return jnp.broadcast_to(leaf, (len(fields), *jnp.shape(leaf)))
        return jax.tree_util.tree_map_with_path(at, state)

    def dew(multipliers):
        fields = [rates_of(schedule, float(multiplier)) for multiplier in multipliers]
        state = batched(initial, fields, lambda path: path[-1].key if len(path) >= 2 and path[-2] == (
            jax.tree_util.GetAttrKey("rates")) else None)
        rates = {}
        for step in range(10):
            _, state = update({"w": jnp.ones(3)}, state, params)
            rates[f"step {step}"] = jnp.asarray(learning_rate(state))
        return rates

    def optax_rates(multipliers):
        fields = [rate_fields(name, float(multiplier)) for multiplier in multipliers]
        state = batched(injected_state, fields, lambda path: path[-1].key if len(path) >= 2 and path[-2] == (
            jax.tree_util.GetAttrKey("hyperparams")) else None)
        rates = {}
        for step in range(10):
            stepped_rate, state = injected_update(unit, state)
            rates[f"step {step}"] = stepped_rate["w"]
        return rates

    @as_given
    def truth(multipliers):
        built = [optax_schedule(name, rate_fields(name, float(multiplier))) for multiplier in multipliers]
        # optax counts in int32, which divides to float32: a float64 count keeps the schedule float64.
        return {f"step {step}": jnp.stack([values(jnp.asarray(step, jnp.float64)) for values in built])
                for step in range(10)}

    # Each arm builds its schedules from the draw's multipliers on the host and reads their rates off
    # its runs' states, as given.
    assert_as_exact(as_given(dew), as_given(optax_rates), draw, f"the {name} rate", seeds=RATE_SEEDS,
                    truth_fn=truth)
