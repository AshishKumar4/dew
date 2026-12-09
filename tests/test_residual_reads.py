"""Residual-read loops (`pass_rules.ResidualReads`): a loop's later evaluations read the sub-blocks' own
writes by pass or by time, walked by one of four samplers (`pass_rules.evaluation_plan`,
`pass_rules.walk`), in a decoder, a DiT and a conditional U-Net's spatial attention blocks, each run by
the loops' one driver (`looping.run_loop`), its walk's ends sown for an objective (`REFINEMENT`) and its
field queried there (`refined`)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import linen as nn
from model_support import TINY_DECODER, decode_steps, model_draw, prefixes_forward
from reference_error import as_given, assert_as_exact, dew_path

from dew.nn.attention_residuals import anchored_departure
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.backbones.decoder_stack import Loop
from dew.nn.backbones.dit import SimpleDiT
from dew.nn.backbones.unet_condition import UNet2DCondition, UNetStage
from dew.nn.inputs import DenoisingCondition
from dew.nn.pass_rules import (
    Evaluation,
    PassReads,
    ResidualReads,
    TimeReads,
    evaluation_plan,
    knot_weights,
    walk,
)
from dew.nn.protocols import REFINEMENT

VOCAB = 37


def decoder(loop: Loop | None) -> CausalTransformer:
    """A two-layer decoder 32 wide over `loop`."""
    return CausalTransformer(**{"vocab_size": VOCAB, **TINY_DECODER, "tie_embeddings": False, "loop": loop})


def ids(rows: int = 2, length: int = 12, seed: int = 0) -> jax.Array:
    return jax.random.randint(jax.random.key(seed), (rows, length), 0, VOCAB)


READS = ("loop_read_", "loop_shift")
"""The names a loop's residual reads are stored under, wherever the looped stack lies."""


def moved_reads(variables, seed: int):
    """`variables` with every residual read's parameters, wherever they lie, drawn off zero."""
    def drawn(tree, key):
        return jax.tree.map(lambda leaf: 0.5 * jax.random.normal(key, leaf.shape, leaf.dtype), tree)

    def moved(tree, key):
        if not isinstance(tree, dict):
            return tree
        keys = {name: jax.random.fold_in(key, index) for index, name in enumerate(sorted(tree))}
        return {name: drawn(value, keys[name]) if name.startswith(READS) else moved(value, keys[name])
                for name, value in tree.items()}
    return {**variables, "params": moved(variables["params"], jax.random.key(seed))}


def without_reads(variables):
    """`variables` without its loop's reads, wherever they lie: the parameters the unlooped model holds."""
    def kept(tree):
        return ({name: kept(value) for name, value in tree.items() if not name.startswith(READS)}
                if isinstance(tree, dict) else tree)
    return kept(variables)


def test_each_sampler_plans_its_later_evaluations_and_heun_takes_an_odd_count():
    """Each sampler's later evaluations (`evaluation_plan`): `fixed`, the second pass at τ = 0 then τ = 1 from
    the last estimate; `rising`, each estimate after the second read on the chord at its time; `euler`,
    `K - 1` steps from the first pass's offsets; `heun`, `(K - 1) / 2` steps of two stages each. One
    evaluation plans none, two plan `fixed`'s whatever the sampler, and Heun refuses an even count."""
    assert evaluation_plan("fixed", 4) == (Evaluation(0.0, "latest", "estimate"),
                                           *(Evaluation(1.0, "latest", "estimate"),) * 2)
    assert evaluation_plan("rising", 4) == (Evaluation(0.0, "latest", "estimate"),
                                            Evaluation(0.5, "chord", "estimate"),
                                            Evaluation(1.0, "chord", "estimate"))
    assert evaluation_plan("euler", 4) == tuple(Evaluation(index / 3, "state", "euler", 1 / 3)
                                                for index in range(3))
    assert evaluation_plan("heun", 5) == (Evaluation(0.0, "state", "first_stage", 0.5),
                                          Evaluation(0.5, "stage", "second_stage", 0.5),
                                          Evaluation(0.5, "state", "first_stage", 0.5),
                                          Evaluation(1.0, "stage", "second_stage", 0.5))
    assert all(evaluation_plan(sampler, 1) == () for sampler in ("fixed", "rising", "euler"))
    assert evaluation_plan("rising", 2) == evaluation_plan("euler", 2) == evaluation_plan("fixed", 2)
    with pytest.raises(ValueError):
        evaluation_plan("heun", 4)


def test_each_sampler_walks_the_flow_by_its_own_rule():
    """Walked on the flow `z' = G(z, τ) - X = τ - z` from the first pass's offsets `X` (`walk`), on values
    every step holds exactly: Euler's two steps land at `z_1 = X + ½ (0 - X)`, `z_2 = z_1 + ½ (½ - z_1)`;
    Heun's one step at `X + ½ (v_1 + v_2)`, its second stage read at `X + v_1` and τ = 1; the rising
    sampler reads its estimates on the chord from `X`, at the times its plan states."""
    first = np.array([0.0, 1.0])
    asked = []

    def field(index, evaluation, point):
        asked.append((evaluation.tau, point))
        return first + (evaluation.tau - point)

    euler_first = first + 0.5 * (0.0 - first)
    np.testing.assert_array_equal(walk(evaluation_plan("euler", 3), first, field),
                                  euler_first + 0.5 * (0.5 - euler_first))
    asked.clear()
    slope = 0.0 - first
    np.testing.assert_array_equal(walk(evaluation_plan("heun", 3), first, field),
                                  first + 0.5 * (slope + (1.0 - (first + slope))))
    assert [tau for tau, _ in asked] == [0.0, 1.0]
    np.testing.assert_array_equal(asked[1][1], first + slope)
    asked.clear()
    walk(evaluation_plan("rising", 4), first, field)
    second = first + (0.0 - first)
    np.testing.assert_array_equal(asked[1][1], 0.5 * first + 0.5 * second)
    assert [tau for tau, _ in asked] == [0.0, 0.5, 1.0]


@pytest.mark.parametrize("sampler", ["rising", "euler"])
def test_a_two_evaluation_loop_computes_the_fixed_samplers_whatever_its_sampler(sampler):
    """Every sampler at two evaluations is the fixed sampler's (`evaluation_plan`): a residual-read loop of
    two passes by time computes the fixed sampler's logits bit for bit, its state the second evaluation's
    (row 16020)."""
    tokens = ids()
    fixed = decoder(Loop(2, step_norm=False, rule=ResidualReads(1, TimeReads(3))))
    variables = moved_reads(fixed.init(jax.random.key(0), tokens), 3)
    sampled = decoder(Loop(2, step_norm=False, sampler=sampler, rule=ResidualReads(1, TimeReads(3))))
    np.testing.assert_array_equal(sampled.apply(variables, tokens), fixed.apply(variables, tokens))


def test_a_host_walk_computes_in_its_offsets_own_float64():
    """A walk over the host's float64 offsets (`walk`) computes in NumPy's float64, as a JAX walk computes in
    its offsets' dtype: a value float32 cannot hold (`1 + 2**-40`) reaches the field and the walk's end
    unrounded, an Euler step's arithmetic carried out in it (row 16020)."""
    first = np.array([1.0 + 2.0**-40, -3.0])
    asked = []

    def field(index, evaluation, point):
        asked.append(point)
        return point + 2.0**-41

    ended = walk(evaluation_plan("euler", 3), first, field)
    stepped = first + 0.5 * ((first + 2.0**-41) - first)
    np.testing.assert_array_equal(asked[0], first)
    np.testing.assert_array_equal(asked[1], stepped)
    np.testing.assert_array_equal(ended, stepped + 0.5 * ((stepped + 2.0**-41) - first))
    asked.clear()
    ended = walk(evaluation_plan("fixed", 3), first, field)
    np.testing.assert_array_equal(asked[1], first + 2.0**-41)
    np.testing.assert_array_equal(ended, first + 2.0**-41 + 2.0**-41)


def test_a_residual_read_loop_refuses_what_moves_or_skips_its_evaluations():
    """A loop of residual reads refuses an implicit step, a shared cache, more passes than its reads by pass
    hold, a sampler other than `fixed` without reads by time, an even count under Heun, and sub-blocks that
    do not cut its block evenly."""
    by_pass, by_time = ResidualReads(1, PassReads(3)), ResidualReads(1, TimeReads(3))
    with pytest.raises(ValueError):
        Loop(3, step_norm=False, implicit=True, rule=by_pass)
    with pytest.raises(ValueError):
        Loop(3, step_norm=False, shared_cache=True, rule=by_pass)
    with pytest.raises(ValueError):
        Loop(4, step_norm=False, rule=by_pass)
    with pytest.raises(ValueError):
        Loop(3, step_norm=False, sampler="rising", rule=by_pass)
    with pytest.raises(ValueError):
        Loop(4, step_norm=False, sampler="heun", rule=by_time)
    with pytest.raises(ValueError):
        ResidualReads(3, PassReads(3)).sub_blocks((0, 2))


def test_a_residual_read_loop_of_one_pass_is_its_decoder_whatever_its_reads():
    """At one pass a residual-read loop computes what its decoder computes without the loop, bit for bit,
    with its reads drawn (every one its loop reads at any other count, `draw_reads`) and with them moved:
    its first pass is the decoder's own forward, none of its reads read."""
    looped = decoder(Loop(1, step_norm=False, rule=ResidualReads(1, TimeReads(3), previous_weight=0.5)))
    tokens = ids()
    variables = looped.init(jax.random.key(0), tokens)
    assert {"loop_read_0", "loop_read_1"} <= set(variables["params"])
    plain = decoder(None).apply(without_reads(variables), tokens)
    np.testing.assert_array_equal(looped.apply(variables, tokens), plain)
    np.testing.assert_array_equal(looped.apply(moved_reads(variables, 1), tokens), plain)


@pytest.mark.parametrize("moved", [False, True], ids=["reads at zero", "reads moved"])
def test_a_walks_sown_ends_are_what_its_refined_query_reads(moved):
    """A decoder's two-pass walk by time sows its ends (`REFINEMENT`): the block's input, and the first pass's
    and the last estimate's sub-block offsets in float32. Its second evaluation, at τ = 0 from the first
    pass's offsets, is what `refined` evaluates there, bit for bit; with its reads at zero and the last
    estimate weighted zero, it rewrites the first pass's offsets, every layer's shift taken back exactly."""
    looped = decoder(Loop(2, step_norm=False, rule=ResidualReads(1, TimeReads(3))))
    tokens = ids()
    variables = looped.init(jax.random.key(0), tokens)
    variables = moved_reads(variables, 2) if moved else variables
    _, state = looped.apply(variables, tokens, mutable=[REFINEMENT])
    anchor, first, last = (jnp.asarray(state[REFINEMENT][name][0]) for name in ("anchor", "first", "last"))
    assert first.shape == last.shape == (2, *anchor.shape) and first.dtype == jnp.float32
    np.testing.assert_array_equal(looped.apply(variables, anchor, first, 0.0, tokens, method="refined"), last)
    if not moved:
        np.testing.assert_array_equal(last, first)


@pytest.mark.parametrize("moved", [False, True], ids=["reads at zero", "reads moved"])
def test_a_forwards_refined_query_is_its_refined_call_on_the_walks_own_ends(moved):
    """A decoder's forward asked the refined query at a time a row (`loop_refining`) sows as `REFINEMENT`'s
    `estimate` what `refined` evaluates from the walk's sown ends at the point between them
    (`refined_point`), bit for bit, and its gradient is the two calls' an objective made: the forward's logits
    and ends are as without the query, and the estimate's gradient reaches the block's layers and reads,
    never the embedding before them, the anchor and the point cut from it."""
    from dew.nn.backbones.looping import refined_point

    looped = decoder(Loop(3, step_norm=False, rule=ResidualReads(1, TimeReads(3))))
    tokens = ids()
    variables = looped.init(jax.random.key(0), tokens)
    variables = moved_reads(variables, 4) if moved else variables
    tau = jax.random.uniform(jax.random.key(5), (tokens.shape[0],))
    cotangent = jax.random.normal(jax.random.key(6), (2, *tokens.shape, 32))
    logits, asked = looped.apply(variables, tokens, loop_refining=tau, mutable=[REFINEMENT])
    plain, walked = looped.apply(variables, tokens, mutable=[REFINEMENT])
    np.testing.assert_array_equal(logits, plain)
    for name in ("anchor", "first", "last"):
        np.testing.assert_array_equal(asked[REFINEMENT][name][0], walked[REFINEMENT][name][0])
    at = jnp.broadcast_to(tau[:, None], tokens.shape)

    def forward(params):
        _, state = looped.apply({**variables, "params": params}, tokens, loop_refining=tau,
                                mutable=[REFINEMENT])
        return state[REFINEMENT]["estimate"][0]

    def called(params):
        # The walk's forward, then the query's own call from its sown ends, as an objective asked it.
        _, walk = looped.apply({**variables, "params": params}, tokens, mutable=[REFINEMENT])
        anchor, first, last = (walk[REFINEMENT][name][0] for name in ("anchor", "first", "last"))
        point = refined_point(first, last, at)
        return looped.apply({**variables, "params": params}, anchor, point, tau, tokens, method="refined")

    np.testing.assert_array_equal(forward(variables["params"]), called(variables["params"]))
    grads = [jax.grad(lambda params, fn=fn: jnp.sum(fn(params) * cotangent))(variables["params"])
             for fn in (forward, called)]
    jax.tree_util.tree_map_with_path(lambda path, mine, theirs: np.testing.assert_array_equal(
        mine, theirs, err_msg=jax.tree_util.keystr(path)), *grads)
    assert not np.any(grads[0]["embed_tokens"]["embedding"])
    assert np.any(grads[0]["layers_1"]["mlp"]["down_proj"]["kernel"])


def test_a_forwards_refined_query_is_refused_where_none_answers_or_reads_it():
    """A forward's refined query (`loop_refining`) is refused of a loop of reads by pass, which answers none,
    and of a call that opens no `REFINEMENT` to sow its estimate in."""
    tokens = ids()
    by_pass = decoder(Loop(2, step_norm=False, rule=ResidualReads(1, PassReads(2))))
    with pytest.raises(ValueError):
        by_pass.apply(by_pass.init(jax.random.key(0), tokens), tokens, loop_refining=0.5,
                      mutable=[REFINEMENT])
    by_time = decoder(Loop(2, step_norm=False, rule=ResidualReads(1, TimeReads(3))))
    with pytest.raises(ValueError):
        by_time.apply(by_time.init(jax.random.key(0), tokens), tokens, loop_refining=0.5)


DEPARTURE_SEEDS = 16
"""Check 1's declared draws of the anchored departure against a NumPy reading of its formula."""


def _numpy_departure(values, at, queries, bias, starts, dtype):
    """The anchored departure written apart in NumPy, in `dtype`: `Σ ((ω + β) alpha - ω) v`, alpha the
    sources' count times their softmax of `q · RMSNorm(v) / √d`."""
    values = [np.asarray(value, dtype) for value in values]
    query = np.asarray(at, dtype) @ np.asarray(queries, dtype)
    keys = [value / np.sqrt(np.mean(value * value, axis=-1, keepdims=True) + dtype(1e-6)) for value in values]
    scores = np.stack([np.sum(key * query, axis=-1) for key in keys], axis=-1)
    scores = scores / np.sqrt(dtype(query.shape[-1]))
    shares = np.exp(scores - scores.max(axis=-1, keepdims=True))
    shares = len(values) * shares / shares.sum(axis=-1, keepdims=True)
    weights = np.asarray(at, dtype) @ np.asarray(bias, dtype).reshape(bias.shape[0], -1)
    weights = weights.reshape(*np.shape(at)[:-1], len(values), -1)
    return sum(((dtype(start) + weights[..., index, :]) * shares[..., index, None] - dtype(start)) * value
               for index, (value, start) in enumerate(zip(values, starts, strict=True)))


def test_an_anchored_departure_reads_its_formula():
    """A residual read's departure (`anchored_departure`) over drawn sources, times and parameters is on par
    with its formula written apart in NumPy (check 1), the truth that formula in float64."""
    starts = (1.0, 0.5, 0.5, 1.0)

    def draw(seed):
        rng = np.random.default_rng(seed)
        values = tuple(rng.standard_normal((2, 3, 16)).astype(np.float32) for _ in starts)
        at = np.asarray(knot_weights(rng.uniform(size=(2, 3)), 3), np.float32)
        queries = (0.5 * rng.standard_normal((3, 16))).astype(np.float32)
        bias = (0.5 * rng.standard_normal((3, len(starts), 16))).astype(np.float32)
        return values, at, queries, bias

    assert_as_exact(lambda values, at, queries, bias: anchored_departure(values, starts, at, queries, bias,
                                                                         norm_eps=1e-6),
                    as_given(lambda *drawn: _numpy_departure(*drawn, starts, np.float32)), draw,
                    "an anchored departure", seeds=DEPARTURE_SEEDS,
                    truth_fn=as_given(lambda *drawn: _numpy_departure(*drawn, starts, np.float64)))


DECODE_SEEDS = 8
"""Check 1's declared draws of a residual-read loop's cached decode against its prefixes' forwards."""


def test_a_residual_read_loops_cached_decode_is_its_prefills():
    """A three-pass residual-read loop by pass, its reads moved, decoded a token at a time after a prompt of
    eight, is on par with its whole forward over each prefix (check 1): each evaluation keeps a cache of its
    own (`PassView`), so its decode reads what its prefill wrote."""
    looped = decoder(Loop(3, step_norm=False, rule=ResidualReads(1, PassReads(3), previous_weight=0.5)))
    drawn = model_draw(looped, (2, 12), VOCAB)
    prompt = 8

    def draw(seed):
        variables, tokens = drawn(seed)
        return moved_reads(variables, seed), tokens

    def decoded(variables, tokens):
        made, step = decode_steps(looped)
        logits, cache = step(variables, made(variables, tokens.shape[0]), tokens[:, :prompt])
        steps = [logits]
        for position in range(prompt, tokens.shape[1]):
            logits, cache = step(variables, cache, tokens[:, position:position + 1])
            steps.append(logits)
        return jnp.concatenate(steps, axis=1)

    assert_as_exact(decoded, dew_path(prefixes_forward(looped, prompt)), draw,
                    "a residual-read loop's decode", seeds=DECODE_SEEDS,
                    truth_fn=prefixes_forward(looped.clone(dtype=jnp.float64), prompt))


def _dit(loop: Loop | None) -> SimpleDiT:
    return SimpleDiT(patch_size=4, emb_features=32, num_layers=2, num_heads=2, mlp_ratio=1,
                     output_channels=4, loop=loop)


def test_a_looped_dit_is_its_dit_at_one_pass_and_its_refined_query_reads_its_walk():
    """A DiT whose blocks loop by residual reads computes at one pass what the DiT computes unlooped, bit for
    bit, its reads moved; at two passes its second evaluation, at τ = 0 from the first pass's offsets under
    the noise time's conditioning, is what `refined` evaluates there, the noise time apart from the loop's."""
    images, noise = jax.random.normal(jax.random.key(1), (2, 8, 8, 4)), jnp.array([0.3, 0.7])
    once = _dit(Loop(1, step_norm=False, rule=ResidualReads(1, TimeReads(3))))
    variables = moved_reads(once.init(jax.random.key(0), images, noise), 3)
    np.testing.assert_array_equal(once.apply(variables, images, noise),
                                  _dit(None).apply(without_reads(variables), images, noise))
    twice = _dit(Loop(2, step_norm=False, rule=ResidualReads(1, TimeReads(3))))
    variables = moved_reads(twice.init(jax.random.key(0), images, noise), 4)
    _, state = twice.apply(variables, images, noise, mutable=[REFINEMENT])
    anchor, first, last = (jnp.asarray(state[REFINEMENT][name][0]) for name in ("anchor", "first", "last"))
    np.testing.assert_array_equal(
        twice.apply(variables, anchor, first, 0.0, temb=noise, method="refined"), last)


def _unet(loop: Loop | None) -> UNet2DCondition:
    return UNet2DCondition(stages=(UNetStage(32, 2, depth=2, loop=loop),), blocks_per_level=1, norm_groups=8)


def test_a_looped_spatial_attention_block_is_its_block_at_one_pass_and_refined_reads_each_sites_walk():
    """A U-Net level whose spatial attention blocks loop their transformers by residual reads computes at one
    pass what the unlooped U-Net computes, bit for bit, its transformers stored as they are; at two passes
    each looped block sows its walk's ends under its own path (`refined_sites`), and the model's `refined`
    evaluates each block's second evaluation there from its own variables, the noise time apart."""
    images, noise = jax.random.normal(jax.random.key(1), (1, 8, 8, 4)), jnp.array([0.4])
    condition = DenoisingCondition(context=jax.random.normal(jax.random.key(2), (1, 3, 16)))
    once = _unet(Loop(1, step_norm=False, rule=ResidualReads(1, TimeReads(3))))
    variables = moved_reads(once.init(jax.random.key(0), images, noise, conditioning=condition), 5)
    np.testing.assert_array_equal(once.apply(variables, images, noise, conditioning=condition),
                                  _unet(None).apply(without_reads(variables), images, noise,
                                                    conditioning=condition))
    twice = _unet(Loop(2, step_norm=False, rule=ResidualReads(1, TimeReads(3))))
    variables = twice.init(jax.random.key(0), images, noise, conditioning=condition)
    _, state = twice.apply(variables, images, noise, conditioning=condition, mutable=[REFINEMENT])
    sites = twice.refined_sites()
    assert set(sites) == {"down_0/attention_0", "middle_attention", "up_0/attention_0", "up_0/attention_1"}
    for site in sites:
        sown = state[REFINEMENT]
        for key in site.split("/"):
            sown = sown[key]
        anchor, first, last = (jnp.asarray(sown[name][0]) for name in ("anchor", "first", "last"))
        np.testing.assert_array_equal(
            twice.apply(variables, anchor, first, 0.0, condition.context, site=site, method="refined"), last)


def test_a_u_net_looping_by_pass_lists_no_refined_site_and_counts_no_query():
    """Only a loop of residual reads by time answers a refined query (`pass_rules.answers_refined`): a U-Net
    whose spatial attention blocks loop by pass runs its forward, sows no walk's ends for an objective to
    query (`REFINEMENT`), lists no refined site and counts no query's work, and its `refined` refuses each
    block as no site (row 16023)."""
    images, noise = jax.random.normal(jax.random.key(1), (1, 8, 8, 4)), jnp.array([0.4])
    condition = DenoisingCondition(context=jax.random.normal(jax.random.key(2), (1, 3, 16)))
    by_pass = _unet(Loop(2, step_norm=False, rule=ResidualReads(1, PassReads(2))))
    variables = by_pass.init(jax.random.key(0), images, noise, conditioning=condition)
    out, sown = by_pass.apply(variables, images, noise, conditioning=condition, mutable=[REFINEMENT])
    assert out.shape == images.shape and sown.get(REFINEMENT, {}) == {}
    assert by_pass.refined_sites() == {}
    assert by_pass.refined_flops((8, 8, 4), 1, 3, 16) == 0.0
    with pytest.raises(ValueError):
        by_pass.apply(variables, jnp.zeros((1, 64, 32)), jnp.zeros((1, 1, 1, 64, 32)), 0.0,
                      condition.context, site="down_0/attention_0", method=by_pass.refined)


def test_a_looped_spatial_attention_blocks_refined_query_calls_each_transformer_at_its_forward_path():
    """Each looped spatial attention block's `refined` query calls its transformers at the paths the forward
    calls them at (`module.path`, `down_0/attention_0/layer_0` and on), which an interception of the model's
    calls dispatches by (an adapter's factors, a quantization's scales): the query's paths are exactly the
    forward's under the block's site."""
    from dew.nn.attention_blocks import BasicTransformerBlock

    images, noise = jax.random.normal(jax.random.key(1), (1, 8, 8, 4)), jnp.array([0.4])
    condition = DenoisingCondition(context=jax.random.normal(jax.random.key(2), (1, 3, 16)))
    twice = _unet(Loop(2, step_norm=False, rule=ResidualReads(1, TimeReads(3))))
    variables = twice.init(jax.random.key(0), images, noise, conditioning=condition)
    called = []

    def recorded(next_fn, args, kwargs, context):
        if isinstance(context.module, BasicTransformerBlock) and context.method_name == "__call__":
            called.append(tuple(context.module.path))
        return next_fn(*args, **kwargs)

    with nn.intercept_methods(recorded):
        _, state = twice.apply(variables, images, noise, conditioning=condition, mutable=[REFINEMENT])
    forward = set(called)
    for site in twice.refined_sites():
        sown = state[REFINEMENT]
        for key in site.split("/"):
            sown = sown[key]
        anchor, first = (jnp.asarray(sown[name][0]) for name in ("anchor", "first"))
        called.clear()
        with nn.intercept_methods(recorded):
            twice.apply(variables, anchor, first, 0.0, condition.context, site=site, method="refined")
        steps = tuple(site.split("/"))
        assert set(called) == {path for path in forward if path[:len(steps)] == steps}
