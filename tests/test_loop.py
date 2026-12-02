"""A looped stack (`Loop`): passes that share the layers' parameters, each
with its own entries in the decode cache. A loop computes the stack it
unrolls to as that stack does, to the bit; decoding, scanned runs and
checkpointed passes, which compute it another way, are on par with it from
float64 over drawn models and tokens (check 1)."""

import collections
import dataclasses
import functools
import json
import re
from collections.abc import Mapping
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import linen as nn
from map_judge import marked_seeds
from model_support import (
    TINY_DECODER,
    assert_forwards_alike,
    attending,
    compiled_apply,
    decode_steps,
    float64_twin,
    model_draw,
    prefixes_forward,
    unrolled as layer_at_a_time,
    with_logit_cotangent,
)
from reference_error import as_given, assert_as_exact, dew_path, widened, with_gradients

from dew.batch import leaves_by_path
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.backbones.decoder_block import Mixture
from dew.nn.backbones.decoder_stack import Loop
from dew.nn.backbones.embeddings import prepared_embeddings
from dew.nn.backbones.layer_names import group_layers
from dew.nn.inspection import QK
from dew.objectives.base import Step
from dew.objectives.lm import LMObjective
from dew.objectives.routing import ExpertBalance
from dew.optim import QKClipState, scale_by_qk_clip

VOCAB = 37


def tiny(**overrides):
    return CausalTransformer(**{"vocab_size": VOCAB, **TINY_DECODER,
                                "tie_embeddings": False, "loop": Loop(3, exit_gate=True), **overrides})


def tokens(rng, length=12, rows=2):
    return jax.random.randint(rng, (rows, length), 0, VOCAB)


SEEDS = {'decode': 64, 'scanned': 64, 'block decode': 32, 'gathered': 8}
"""Check 1's declared seeds for each site of the file, sized by `seeds_for` (on armada):
the most any of a site's cases took; a site that `check1_shards` shards, its mark states them
(`marked_seeds`)."""


def drawn(model, length=12, rows=2):
    """Check 1's draw for `model`: a seed's parameters and `rows` rows of `length` tokens."""
    return model_draw(model, (rows, length), VOCAB)


def wide(model):
    """`model` in float64, a function of its parameters and tokens: the truth of a site that compares
    two ways of computing it."""
    return jax.jit(model.clone(dtype=jnp.float64).apply)


def decoded(model, params, ids, prompt=4):
    """Prefill `prompt` tokens, then decode the rest one at a time: each
    position's logits and the cache after the last."""
    made, step = decode_steps(model)
    logits, cache = step(params, made(params, ids.shape[0]), ids[:, :prompt])
    steps = [logits]
    for position in range(prompt, ids.shape[1]):
        logits, cache = step(params, cache, ids[:, position:position + 1])
        steps.append(logits)
    return jnp.concatenate(steps, axis=1), cache


def cached_layers(cache) -> list[int]:
    """The layers `cache`'s entries hold, each layer's or a run's (`layers_3_7`, a scanned run's cache as
    its scan reads it): each pass's under the names its view stores them by (`PassView`)."""
    return sorted(index for name in cache for index in (group_layers(name) or ()))


def whole_pass(model):
    """`model`'s one full pass over a draw's ids: a float64 truth's, whose products round alike at every
    shape, where its arms read each call's (`passes`; `model_support.called_outputs`, ledger 1543): one
    program where the calls' shapes compile one a call."""
    return jax.jit(model.apply)


def unrolled(params, steps):
    """The parameters of a stack `steps` times as deep whose layer i is layer i mod depth."""
    depth = TINY_DECODER["num_layers"]
    tree = dict(params['params'])
    for index in range(depth, steps * depth):
        tree[f'layers_{index}'] = tree[f'layers_{index % depth}']
    return {'params': tree}


@attending("reference")
def test_a_loop_without_its_norm_is_the_stack_repeated_cache_and_all(rng):
    """Two passes of two layers compute four layers whose last two repeat the
    first two, and their decode cache holds the same entries under the same names."""
    looped = tiny(loop=Loop(2, step_norm=False))
    deep = tiny(num_layers=4, loop=None)
    ids = tokens(rng)
    params = nn.unbox(looped.init(rng, ids))
    # Each a layer at a time (`layer_at_a_time`), its forward and its decode, so the claim is the loop's
    # alone, bit for bit: scanned, a run of four and two passes of a run of two are programs apart.
    np.testing.assert_array_equal(layer_at_a_time(looped.apply)(params, ids),
                                  layer_at_a_time(deep.apply)(unrolled(params, 2), ids))
    ours, cache = layer_at_a_time(decoded)(looped, params, ids)
    theirs, deep_cache = layer_at_a_time(decoded)(deep, unrolled(params, 2), ids)
    np.testing.assert_array_equal(ours, theirs)
    assert jax.tree.structure(cache) == jax.tree.structure(deep_cache)
    jax.tree.map(np.testing.assert_array_equal, cache, deep_cache)


@attending("reference")
@pytest.mark.parametrize("stack_scan", ["plain", "scanned"], indirect=True)
def test_decoding_a_loop_matches_its_prefill(rng, stack_scan):
    """A loop decoded a token at a time is on par with its prefills, each step's at the width it reads
    (check 1), and its cache holds each pass's layers."""
    model = tiny()
    assert_as_exact(lambda params, ids: decoded(model, params, ids)[0], prefixes_forward(model, 4),
                    drawn(model), f'{stack_scan} loop decode', seeds=SEEDS['decode'], truth_fn=wide(model))
    ids = tokens(rng)
    _, cache = decoded(model, nn.unbox(model.init(rng, ids)), ids)
    assert cached_layers(cache) == list(range(6))


@attending("reference")
@pytest.mark.usefixtures("scanned_stacks")
def test_scanned_runs_loop_as_the_plain_layers_do():
    """A loop's layers scanned are on par with them run one by one (`layer_at_a_time`, check 1)."""
    assert_as_exact(jax.jit(tiny().apply), layer_at_a_time(jax.jit(tiny().apply)), drawn(tiny()),
                    'scanned loop', seeds=SEEDS['scanned'], truth_fn=layer_at_a_time(wide(tiny())))


@attending("reference")
def test_backprop_steps_train_through_the_last_passes_alone(rng):
    ids = tokens(rng)
    params = nn.unbox(tiny().init(rng, ids))

    def gradient(backprop_steps):
        model = tiny(loop=Loop(3, backprop_steps=backprop_steps))

        def loss(tree):
            return jnp.mean(model.apply(tree, ids) ** 2)

        return jax.value_and_grad(loss)({'params': {name: value for name, value in params['params'].items()
                                                    if name != 'early_exit_gate'}})

    (whole, every), (cut, last) = gradient(None), gradient(1)
    assert whole == cut
    assert np.any(every['params']['embed_tokens']['embedding'])
    assert not np.any(last['params']['embed_tokens']['embedding'])
    assert np.any(last['params']['layers_0']['mlp']['down_proj']['kernel'])


@attending("reference")
# Each case's 512 seeds (175 s whole in a train's CI, row 12380) drawn as map tasks of 128 (`check1_shards`).
@pytest.mark.check1_shards(seeds=512, per_task=128)
@pytest.mark.parametrize("backprop_steps", [None, 1])
@pytest.mark.parametrize("stack_scan", ["plain", "scanned"], indirect=True)
def test_checkpointed_passes_preserve_logits_and_gradients(backprop_steps, stack_scan, request):
    """Three passes over layers [1, 3) of four, checkpointed, keep the fp32
    logits and gradients of the plain passes on par (check 1), including the
    cut before the last pass: a pass recomputed instead of retained may fuse
    its backward another way.
    """
    loop = Loop(3, layers=(1, 3), backprop_steps=backprop_steps, remat=False)
    plain = tiny(num_layers=4, loop=loop, dtype="float32")
    checkpointed = plain.clone(loop=dataclasses.replace(loop, remat=True))

    def result(model):
        return jax.jit(_logits_and_gradients(model))

    # Eight rows of sixteen tokens: a norm's scale sums its gradient over enough of them to resolve.
    draw = with_logit_cotangent(drawn(plain, 16, 8), VOCAB, 0x100)
    assert_as_exact(result(checkpointed), result(plain), draw,
                    f'{stack_scan} {backprop_steps} checkpointed', seeds=marked_seeds(request),
                    truth_fn=result(plain.clone(dtype=jnp.float64)))
    gradients = result(checkpointed)(*draw(0))['gradients']['params']
    assert bool(jnp.any(gradients['embed_tokens']['embedding'])) == (backprop_steps is None)
    assert bool(jnp.any(gradients['layers_1']['mlp']['down_proj']['kernel']))


@attending("reference")
@pytest.mark.parametrize("stack_scan", ["plain", "scanned"], indirect=True)
def test_checkpointed_passes_leave_decode_and_its_collections_unchanged(rng, stack_scan):
    """Decode bypasses the pass checkpoints and retains each pass's cache
    names and values, under both the plain stack and its scanned runs.
    """
    loop = Loop(3, layers=(1, 3), remat=False)
    plain = tiny(num_layers=4, loop=loop)
    checkpointed = plain.clone(loop=dataclasses.replace(loop, remat=True))
    ids = tokens(rng)
    params = nn.unbox(plain.init(rng, ids))
    expected, actual = decoded(plain, params, ids), decoded(checkpointed, params, ids)
    jax.tree.map(np.testing.assert_array_equal, actual, expected)
    assert cached_layers(actual[1]) == list(range(8))
    boundaries = []
    for model in (plain, checkpointed):
        program = jax.make_jaxpr(lambda tree, model=model: model.apply(
            tree, ids[:, :1], decode=True, mutable=['cache']))(params).jaxpr
        boundaries.append(sum(equation.primitive.name == "remat2" for equation in program.eqns))
    assert boundaries[0] == boundaries[1]


@attending("reference")
@pytest.mark.usefixtures("scanned_stacks")
def test_a_loop_over_a_block_is_the_stack_with_the_block_repeated_cache_and_all(rng):
    """Layers 1 and 2 of four, run twice with no norm between, compute six
    layers whose fourth and fifth repeat the second and third, to the bit,
    and keep the second pass's entries after the first's; decoded, and
    scanned, they are on par with their prefill (check 1)."""
    looped = tiny(num_layers=4, loop=Loop(2, step_norm=False, layers=(1, 3)))
    ids = tokens(rng)
    params = nn.unbox(looped.init(rng, ids))
    tree = dict(params['params'])
    shared = {name: value for name, value in tree.items() if not name.startswith('layers_')}
    order = [0, 1, 2, 1, 2, 3]
    repeated = {f'layers_{index}': tree[f'layers_{source}'] for index, source in enumerate(order)}
    deep_params = {'params': {**shared, **repeated}}
    deep = tiny(num_layers=6, loop=None)
    # Each a layer at a time (`layer_at_a_time`), so the claim is the loop's alone, bit for bit.
    np.testing.assert_array_equal(layer_at_a_time(looped.apply)(params, ids),
                                  layer_at_a_time(deep.apply)(deep_params, ids))
    ours, cache = layer_at_a_time(decoded)(looped, params, ids)
    theirs, deep_cache = layer_at_a_time(decoded)(deep, deep_params, ids)
    np.testing.assert_array_equal(ours, theirs)
    # The second pass's block sits after the decoder's own layers: deep layers 3, 4 at stored 4, 5.
    for stored, deep_index in ((0, 0), (1, 1), (2, 2), (4, 3), (5, 4), (3, 5)):
        jax.tree.map(np.testing.assert_array_equal, cache[f'layers_{stored}'],
                     deep_cache[f'layers_{deep_index}'])
    assert_as_exact(layer_at_a_time(lambda params, ids: decoded(looped, params, ids)[0]),
                    layer_at_a_time(prefixes_forward(looped, 4)),
                    drawn(looped), 'block loop decode', seeds=SEEDS['block decode'],
                    truth_fn=layer_at_a_time(wide(looped)))
    scanned = tiny(num_layers=4, loop=Loop(2, step_norm=False, layers=(1, 3)))
    assert_as_exact(jax.jit(scanned.apply), layer_at_a_time(jax.jit(looped.apply)), drawn(looped),
                    'scanned block loop', seeds=SEEDS['scanned'], truth_fn=layer_at_a_time(wide(looped)))


UNROLLED = (0, 1, 2, 1, 2, 3)
"""The layers a four-layer stack whose layers 1 and 2 run twice computes, in order."""


def repeated(variables, order=UNROLLED):
    """`variables` of a stack whose layer i is layer `order[i]`'s, in every collection: a loop unrolled."""
    def unrolled(tree):
        layers = {f'layers_{index}': tree[f'layers_{source}'] for index, source in enumerate(order)}
        return {**{name: value for name, value in tree.items() if not name.startswith('layers_')}, **layers}
    return {collection: unrolled(tree) for collection, tree in variables.items()}


def copies(layer: int, order=UNROLLED) -> list[int]:
    """The layers of the unrolled stack (`repeated`) that are calls of the looped stack's `layer`."""
    return [index for index, source in enumerate(order) if source == layer]


def by_layer(tree) -> dict[int, dict[tuple[str, ...], np.ndarray]]:
    """A collection's leaves by each layer's index, then by their path below it."""
    found: dict[int, dict[tuple[str, ...], np.ndarray]] = {}
    for path, leaf in leaves_by_path(tree).items():
        found.setdefault(int(path[0].removeprefix('layers_')), {})[path[1:]] = np.asarray(leaf)
    return found


@attending("reference")
@pytest.mark.parametrize("shared_cache", [False, True])
def test_a_looped_router_moves_its_bias_by_the_load_of_every_pass(rng, shared_cache):
    """A mixture a loop runs twice routes tokens at both passes, and its one balancing bias balances them
    all: the counts a run's objective takes (`ExpertBalance.effects`, which the commit applies) are, to the
    count, the sums of the unrolled stack's over its two calls of each looped layer, whose second pass
    routes otherwise than its first; and the bias moves by them (row 7885). A shared cache's passes,
    which sow at the block's names alike, step and count alike."""
    mixture = Mixture(experts=4, top_k=2, bias=True)
    looped = tiny(num_layers=4, mixture=mixture,
                  loop=Loop(2, step_norm=False, layers=(1, 3), shared_cache=shared_cache))
    deep = tiny(num_layers=6, mixture=mixture, loop=None)
    ids = tokens(rng)
    variables = nn.unbox(looped.init(rng, ids))
    step = Step(step=jnp.zeros((), jnp.int32), key=jax.random.key(3), ema=None)

    def counted(model, variables):
        objective = LMObjective(model, ids.shape[1] - 1, balance=ExpertBalance(balance_rate=0.01))
        effects = objective.scalar_loss(variables, {"text": ids}, step)[1].effects
        assert effects is not None
        return objective, effects

    objective, ours = counted(looped, variables)
    theirs = by_layer(counted(deep, repeated(variables))[1])
    summed = {layer: jax.tree.map(lambda *counts: sum(counts), *(theirs[index] for index in copies(layer)))
              for layer in range(4)}
    first, second = copies(1)
    assert any(not np.array_equal(theirs[first][path], theirs[second][path]) for path in theirs[first])
    assert by_layer(ours).keys() == summed.keys()
    for layer, counts in by_layer(ours).items():
        assert counts.keys() == summed[layer].keys(), layer
        for path, count in counts.items():
            np.testing.assert_array_equal(count, summed[layer][path], err_msg=f"layers_{layer} {path}")
    moved = by_layer(objective.apply_effects(variables, ours)['moe'])
    assert any(not np.array_equal(moved[1][path], by_layer(variables['moe'])[1][path]) for path in moved[1])


QK_CLIP_SEEDS = 64
"""A looped stack's logit maxima against its unrolled calls': one function in two programs, sized by
`seeds_for` paired on armada (ig10-qualify)."""


@attending("reference")
def test_qk_clip_bounds_a_looped_layer_by_the_largest_logit_of_every_pass(rng):
    """QK-Clip rescales a looped layer's queries and keys by the largest attention logit any of its passes
    reads: a looped stack sows the unrolled stack's logit maxima maxed over each layer's calls (on par,
    check 1: two programs), the factors one function of them, and at a threshold between a head's first
    pass's maximum and its second's, larger, the head is clipped otherwise than the first pass's alone clips
    it (row 7885)."""
    looped = tiny(num_layers=4, qk_norm=False, loop=Loop(2, step_norm=False, layers=(1, 3)))
    deep = tiny(num_layers=6, qk_norm=False, loop=None)
    ids = tokens(rng)
    variables = nn.unbox(looped.init(rng, ids))
    theirs = compiled_apply(deep, repeated(variables), ids, mutable=[QK])[1][QK]

    def called(layers: list[int]) -> dict:
        """The unrolled stack's sows at `layers`, calls of one looped layer, as one call: their maxima's
        elementwise largest, the geometry they share."""
        sown = [theirs[f'layers_{index}']['self_attn'] for index in layers]
        return {'self_attn': {**sown[0], 'max_logits': (jax.tree.map(
            lambda *maxima: jnp.max(jnp.stack(maxima), axis=0), *(held['max_logits'] for held in sown)))}}

    def heads(index: int) -> jax.Array:
        """Each head's largest logit over the rows at the unrolled stack's layer `index`."""
        return jnp.max(jnp.asarray(theirs[f'layers_{index}']['self_attn']['max_logits'][0]), axis=-2)

    # The looped layer and head whose second pass reads the larger logit by the most.
    gaps = {(layer, head): float(gap) for layer in (1, 2)
            for head, gap in enumerate(heads(copies(layer)[1]) - heads(copies(layer)[0]))}
    layer, head = max(gaps, key=gaps.__getitem__)
    assert gaps[layer, head] > 0, "a head whose second pass reads a larger logit than its first"
    tau = float((heads(copies(layer)[0])[head] + heads(copies(layer)[1])[head]) / 2)
    every = {f'layers_{index}': called(copies(index)) for index in range(4)}
    first_only = {**every, f'layers_{layer}': called(copies(layer)[:1])}
    clip, params = scale_by_qk_clip(tau), variables['params']

    def rescales(qk) -> Mapping[str, jax.Array]:
        state = clip.update(jax.tree.map(jnp.zeros_like, params), clip.init(params), params, qk_stats=qk)[1]
        assert isinstance(state, QKClipState)
        return state.rescales

    expected = rescales(every)
    # Each looped layer's maxima against its unrolled calls' largest: two programs of one function, held by
    # check 1 from the unrolled stack's float64 twin (the factors are one function of them).
    def maxima(sows, calls) -> dict:
        """Each looped layer's largest logits over every call of it `sows` hold (`calls` its layers there),
        a looped layer's a pass each."""
        return {index: jnp.max(jnp.stack([held for call in calls(index) for held in jax.tree.leaves(
            sows[f'layers_{call}']['self_attn']['max_logits'])]), axis=0) for index in range(4)}

    def sown(model, held):
        return lambda ids: model.apply(held, ids, mutable=[QK])[1][QK]

    unrolled_variables = repeated(variables)
    wide, wide_variables = float64_twin(deep), widened(unrolled_variables)
    assert_as_exact(jax.jit(lambda ids: maxima(sown(looped, variables)(ids), lambda index: [index])),
                    dew_path(jax.jit(lambda ids: maxima(sown(deep, unrolled_variables)(ids), copies))),
                    lambda seed: (tokens(jax.random.key(seed)),), "a looped layer's logit maxima",
                    seeds=QK_CLIP_SEEDS,
                    truth_fn=jax.jit(lambda ids: maxima(sown(wide, wide_variables)(ids), copies)))
    clipped = [key for key, factor in expected.items()
               if f"'layers_{layer}'" in key and bool(jnp.any(factor < 1))]
    assert clipped, "the second pass's logit clips its layer"
    alone = rescales(first_only)
    assert any(not np.array_equal(alone[key], expected[key]) for key in clipped)


ONE_PASS_SEEDS = 8
"""A loop of one pass against the decoder without it: one function in two programs, whose errors from
float64 pair draw by draw, resolved at the fewest seeds (`FEWEST_SEEDS`)."""


@attending("reference")
def test_a_decoder_gains_a_loop_over_its_own_block_that_one_pass_leaves_as_it_was(rng):
    plain = tiny(num_layers=4, loop=None)
    ids = tokens(rng)
    params = nn.unbox(plain.init(rng, ids))
    once, twice = plain.with_passes(1, (1, 3)), plain.with_passes(2, (1, 3))
    assert twice.loop == Loop(2, step_norm=False, layers=(1, 3))
    assert_forwards_alike(lambda tokens: once.apply(params, tokens), (plain, params),
                          lambda seed: (tokens(jax.random.key(seed)),), "a loop of one pass",
                          seeds=ONE_PASS_SEEDS)
    assert not np.array_equal(twice.apply(params, ids), plain.apply(params, ids))
    assert plain.with_passes(2) is None and plain.with_passes(None, (1, 3)) is None
    assert twice.with_passes(4).loop == Loop(4, step_norm=False, layers=(1, 3))


DELTA_NETS = {'linear_attention': {'mixer': {'class': 'gated_delta_net', 'fields': {
    'linear_num_key_heads': 2, 'linear_num_value_heads': 4, 'linear_key_head_dim': 6,
    'linear_value_head_dim': 8, 'linear_conv_kernel_dim': 4}}}}
"""A stack of gated delta nets, whose decode state is a recurrent memory and a convolution tail."""


@attending("reference")
def test_each_pass_of_a_shared_cache_step_starts_from_the_cache_the_step_found(rng):
    """Every pass of a `Loop(shared_cache=True)` step starts from the cache as the step found it
    (`SharedPassView`), its recurrent memory and convolution tail with its cursors: allocating the
    cache leaves every entry zero, and a stack of gated delta nets prefills, bit for bit, what the same
    loop with a cache of its own per pass prefills, where the second pass took the prompt again over
    the state the first pass left (audit NN-A1)."""
    models = [tiny(loop=Loop(2, shared_cache=shared), layer_types=('linear_attention',) * 2, kinds=DELTA_NETS)
              for shared in (True, False)]
    ids = tokens(rng)
    params = nn.unbox(models[0].init(rng, ids))
    prefilled = []
    for model in models:
        made, step = decode_steps(model)
        cache = made(params, ids.shape[0])
        assert all(not jnp.any(leaf) for leaf in jax.tree.leaves(cache))
        prefilled.append(step(params, cache, ids)[0])
    np.testing.assert_array_equal(*prefilled)


QWEN35 = Path(__file__).with_name("fixtures") / "hf" / "qwen35-tiny"
"""Qwen 3.5's tiny release: three gated delta nets and one attention layer."""

IMPLICIT_SEEDS = {2: 8, 3: 8, 4: 8}
"""Check 1's declared seeds for an implicit loop at zero θ against the decoder it loops, by its pass count,
sized by `seeds_for` on armada."""

THETA_SEEDS = {"two passes": 8, "three passes": 8, "three passes, the last trained": 8}
"""Check 1's declared seeds for an implicit loop at drawn θ against the θ-method unrolled here, sized by
`seeds_for` on armada."""


def _qwen35(steps: int | None = None, **loop):
    """Qwen 3.5's tiny release as Dew builds it (`translate_config`), its block [1, 4) run `steps` times
    with each later pass by the θ-method (`Loop.implicit`), as `dew.config.looping` gives a loaded
    decoder; the decoder alone where `steps` is None."""
    from dew.interop.hf_decoders import translate_config

    plain = CausalTransformer(**{**translate_config(json.loads((QWEN35 / "config.json").read_text())),
                                 "dtype": "float32"})
    return plain if steps is None else plain.with_passes(steps, (1, 4), implicit=True, **loop)


def _results(forward):
    """`forward`'s logits and the gradient of every parameter under a cotangent of them, jitted."""
    def run(variables, ids, cotangent):
        pulled = with_gradients(lambda variables: forward(variables, ids))
        logits, gradients = pulled(variables, cotangent)
        return {"logits": logits, "gradients": gradients}
    return jax.jit(run)


@attending("reference")
@pytest.mark.parametrize("steps", [2, 3, 4])
def test_an_implicit_loop_at_zero_theta_computes_the_decoder_it_loops(steps):
    """Qwen 3.5 with a block of its own run `steps` times, each later pass at `a + θ⊙(h - a)` leaving
    `block(x) + (a - x)` (`Loop.implicit`), its θ as the loop draws it, at zero: its logits, and the
    gradient of every parameter the decoder has, on par with the decoder's own, and θ's, which the
    decoder has none of, on par with the θ-method unrolled at zero (`_theta_method`; check 1, against
    both in float64), over drawn parameters and tokens, whatever the count, two passes one later pass
    traced alone and more a scan of them; and θ's own gradient nonzero, so a step moves it off the
    decoder it started as."""
    plain, looped = _qwen35(), _qwen35(steps)
    vocab = plain.vocab_size
    # Eight rows of sixteen tokens: a norm's scale sums its gradient over enough of them to resolve.
    draw = with_logit_cotangent(model_draw(looped, (8, 16), vocab), vocab, 0x7E7A + steps)

    def decoder(dtype):
        """The decoder's logits and its parameters' gradients, θ's from the θ-method unrolled."""
        unlooped, unrolled = plain.clone(dtype=dtype), looped.clone(dtype=dtype)

        def run(variables, ids, cotangent):
            held = {name: value for name, value in variables["params"].items() if name != "loop_theta"}
            logits, gradients = with_gradients(lambda tree: unlooped.apply(tree, ids))(
                {**variables, "params": held}, cotangent)
            _, through = with_gradients(lambda tree: unrolled.apply(tree, ids, method=_theta_method))(
                variables, cotangent)
            theta = through["params"]["loop_theta"]
            return {"logits": logits,
                    "gradients": {**gradients, "params": {**gradients["params"], "loop_theta": theta}}}
        return jax.jit(run)

    assert_as_exact(_results(looped.apply), decoder(jnp.float32), draw, f"an implicit loop of {steps}",
                    seeds=IMPLICIT_SEEDS[steps], truth_fn=decoder(jnp.float64))
    variables, ids, cotangent = draw(0)
    assert not np.any(np.asarray(variables["params"]["loop_theta"]))

    # One program: run eagerly, the loop's pullback compiled 650 programs, 18 s of a cold run (row 7666).
    @jax.jit
    def pulled(params, ids, cotangent):
        return jax.vjp(lambda params: looped.apply({"params": params}, ids), params)[1](cotangent)[0]

    assert np.any(np.asarray(pulled(variables["params"], ids, cotangent)["loop_theta"]) != 0)


def _theta_method(module, ids):
    """`module`'s logits with its block taken by the θ-method pass by pass, unrolled here from the stack's
    own spans: `h = block(a)`, then each later pass `z = a + θ⊙(h - a)` and `h = block(z) + (a - z)`, the
    state entering the pass `backprop_steps` cuts held from the gradient."""
    from dew.nn.backbones.call_metadata import call_metadata

    loop = module.loop
    first, end = loop.layers
    inputs = {"train": False, "decode": False, "per_layer_input": None,
              "attention_metadata": call_metadata(module, ids, *(False, *(None,) * 9))}
    x = prepared_embeddings(module.scaled_embeddings(module.token_embeddings(ids)), None)
    a = module.stack(x, span=(0, first), **inputs)
    h = module.stack(a, span=(first, end), **inputs)
    cut = None if loop.backprop_steps is None else loop.steps - loop.backprop_steps
    for step in range(1, loop.steps):
        h = jax.lax.stop_gradient(h) if step == cut else h
        theta = module.loop_theta if loop.theta_passes is None else module.loop_theta[step - 1]
        z = a + theta * (h - a)
        h = module.stack(z, span=(first, end), **inputs) + (a - z)
    return module.logits_from_hidden(module.norm(module.stack(h, span=(end, module.num_layers), **inputs)))


@attending("reference")
@pytest.mark.parametrize("name, steps, loop", [("two passes", 2, {}), ("three passes", 3, {}),
                                               ("three passes, the last trained", 3, {"backprop_steps": 1})],
                         ids=["two passes", "three passes", "the last trained"])
def test_an_implicit_loop_at_drawn_theta_takes_the_theta_method(name, steps, loop):
    """Qwen 3.5 with an implicit loop over its block at a drawn θ: its logits, and the gradient of every
    parameter, θ's and the prelude's among them, on par with the θ-method unrolled pass by pass from the
    stack's own spans (`_theta_method`, check 1 against it in float64), its later passes traced alone (two
    passes) or scanned (three), the last alone trained where `backprop_steps` says."""
    looped = _qwen35(steps, **loop)
    vocab = looped.vocab_size
    drawn = with_logit_cotangent(model_draw(looped, (8, 16), vocab), vocab, 0x7E7B + steps)

    def draw(seed):
        variables, ids, cotangent = drawn(seed)
        theta = np.random.default_rng([0x7E7C, seed]).uniform(0.1, 0.9, looped.emb_features)
        params = {**variables["params"], "loop_theta": jnp.asarray(theta, jnp.float32)}
        return {**variables, "params": params}, ids, cotangent

    def unrolled(model):
        return lambda variables, ids: model.apply(variables, ids, method=_theta_method)

    assert_as_exact(_results(looped.apply), _results(unrolled(looped)), draw, name, seeds=THETA_SEEDS[name],
                    truth_fn=_results(unrolled(looped.clone(dtype=jnp.float64))))


EULER_SEEDS = {"two blocks, two passes": 8, "two blocks, three passes": 8, "one block, two passes": 8}
"""Check 1's declared seeds for an Euler loop against its damped passes unrolled here."""
EULER = {"two blocks, two passes": (2, ((1, 2), (2, 4))), "two blocks, three passes": (3, ((1, 2), (2, 4))),
         "one block, two passes": (2, ((1, 4),))}
"""Each Euler loop's passes and blocks over Qwen 3.5's tiny release's four layers: two adjacent blocks (a
later pass traced alone, or scanned) and the one block they make together."""


def _euler_method(module, ids, *, steps: int, blocks):
    """`module`'s logits with `blocks` each taken in `steps` damped Euler passes, unrolled here from the
    stack's own spans: each pass, the first among them, moves the block's state `x` to `x + (block(x) - x)
    / steps`, widened to at least fp32 and cast back (fastino GLiDE's recurrent.py `_lerp`), the next block
    starting from the last pass's state and the layers between them run once."""
    from dew.nn.backbones.call_metadata import call_metadata

    inputs = {"train": False, "decode": False, "per_layer_input": None,
              "attention_metadata": call_metadata(module, ids, *(False, *(None,) * 9))}
    x = prepared_embeddings(module.scaled_embeddings(module.token_embeddings(ids)), None)
    following = 0
    for first, end in blocks:
        if following < first:
            x = module.stack(x, span=(following, first), **inputs)
        for _ in range(steps):
            out = module.stack(x, span=(first, end), **inputs)
            held = x.astype(jnp.promote_types(x.dtype, jnp.float32))
            x = (held + (1.0 / steps) * (out.astype(held.dtype) - held)).astype(x.dtype)
        following = end
    if following < module.num_layers:
        x = module.stack(x, span=(following, module.num_layers), **inputs)
    return module.logits_from_hidden(module.norm(x))


@attending("reference")
@pytest.mark.parametrize("name", list(EULER))
def test_an_euler_loop_takes_damped_passes_over_each_of_its_blocks(name):
    """Qwen 3.5 with Euler passes over its blocks (`Loop.euler`, `Loop.blocks`): its logits, and the gradient
    of every parameter, on par with the damped passes unrolled from the stack's own spans (`_euler_method`,
    check 1 against them in float64): every pass, the first among them, moving the block's state by a
    pass's share, two adjacent blocks each its own passes (the second from the first's last state, not one
    block over both), a later pass traced alone or scanned."""
    steps, blocks = EULER[name]
    looped = _qwen35().with_loop(Loop(steps, step_norm=False, euler=True,
                                      blocks=blocks if len(blocks) > 1 else None,
                                      layers=blocks[0] if len(blocks) == 1 else None))
    vocab = looped.vocab_size
    draw = with_logit_cotangent(model_draw(looped, (8, 16), vocab), vocab, 0xE1E + steps + len(blocks))

    def unrolled(model):
        return lambda variables, ids: model.apply(variables, ids, method=functools.partial(
            _euler_method, steps=steps, blocks=blocks))

    # Its unrolled form is Dew's own spans (`dew_path`): the loop's runner against its composition, an
    # invariance claim; the damped pass itself is held against the release's engine (test_decision_glide).
    assert_as_exact(_results(looped.apply), dew_path(_results(unrolled(looped))), draw, name,
                    seeds=EULER_SEEDS[name], truth_fn=_results(unrolled(looped.clone(dtype=jnp.float64))))


@pytest.mark.parametrize("shared", [None, (2, 3)], ids=["own", "shared-keys"])
def test_an_euler_loop_of_one_pass_over_its_blocks_is_the_plain_traversal(rng, shared):
    """An Euler loop of one pass over two blocks runs each layer once and moves no state: the decoder's own
    logits, bit for bit (`Loop.euler`), its layers reading the keys and values a layer of the block before
    published where they share them (`kv_shared_layers`: the first block's layer 1 provides the second's and
    the coda's); two passes move them."""
    plain = tiny(num_layers=4, loop=None, kv_shared_layers=shared)
    ids = tokens(rng)
    params = nn.unbox(plain.init(rng, ids))
    once = plain.with_loop(Loop(1, step_norm=False, euler=True, blocks=((1, 2), (2, 3))))
    twice = plain.with_loop(Loop(2, step_norm=False, euler=True, blocks=((1, 2), (2, 3))))
    np.testing.assert_array_equal(compiled_apply(once, params, ids), compiled_apply(plain, params, ids))
    assert not np.array_equal(compiled_apply(twice, params, ids), compiled_apply(plain, params, ids))


@pytest.mark.parametrize("fields", [
    {"layers": (0, 1), "blocks": ((1, 2), (2, 3))}, {"blocks": ((1, 3), (2, 4))},
    {"blocks": ((2, 3), (0, 1))}, {"blocks": ((0, 1), (1, 1))},
    {"blocks": ((0, 1), (1, 2)), "implicit": True, "step_norm": False},
    {"blocks": ((0, 1), (1, 2)), "exits": True}, {"blocks": ((0, 1), (1, 2)), "backprop_steps": 1},
    {"blocks": ((0, 1), (1, 2)), "shared_cache": True}, {"blocks": ((0, 1), (1, 2)), "gathered": True},
    {"euler": True}, {"euler": True, "step_norm": False, "exits": True},
], ids=["both", "overlapping", "unordered", "empty", "implicit", "exits", "cut", "shared", "gathered",
        "euler-normed", "euler-exits"])
def test_a_loop_refuses_blocks_and_euler_passes_it_cannot_run(fields):
    """A loop is refused a block given both ways, blocks that overlap, fall out of order or hold no layer,
    several blocks with what one block alone holds (an implicit step, exits, a cut, a shared cache, a
    gathered copy), and Euler passes with a step norm or exits."""
    with pytest.raises(ValueError):
        Loop(2, **fields)


def test_a_loop_over_several_blocks_is_refused_a_decode_and_a_count_of_passes(rng):
    """A loop over several blocks runs uncached and every pass: a decode cache keeps one block's passes, a
    count given per call one block's."""
    model = tiny(num_layers=4, loop=Loop(2, step_norm=False, euler=True, blocks=((1, 2), (2, 3))))
    ids = tokens(rng)
    params = nn.unbox(model.init(rng, ids))
    with pytest.raises(ValueError):
        model.apply(params, ids, loop_passes=jnp.int32(1))
    made, step = decode_steps(model)
    with pytest.raises(ValueError):
        step(params, made(params, ids.shape[0]), ids[:, :2])


PER_PASS_SEEDS = 8
"""Check 1's declared seeds for an implicit loop with a θ per pass against the θ-method unrolled here."""


@attending("reference")
@pytest.mark.parametrize("steps", [3, 2], ids=["three passes", "two of three"])
def test_an_implicit_loop_with_a_theta_per_pass_reads_each_pass_its_own(steps):
    """Qwen 3.5 with an implicit loop whose θ holds a row for each later pass of three (`Loop.theta_passes`,
    `loop_theta` `[2, d]`), its rows drawn apart: run at `steps` passes, its logits and the gradient of
    every parameter on par with the θ-method unrolled pass by pass, pass t reading row t - 1 (check 1 against
    it in float64); at two of its three passes θ keeps both rows, and the second, which no pass reads, has
    no gradient (row 7661)."""
    looped = _qwen35(3, theta_passes=3).with_passes(steps)
    assert looped.loop.theta_passes == 3
    vocab = looped.vocab_size
    drawn = with_logit_cotangent(model_draw(looped, (8, 16), vocab), vocab, 0x7E7D + steps)

    def draw(seed):
        variables, ids, cotangent = drawn(seed)
        theta = np.random.default_rng([0x7E7E, seed]).uniform(0.1, 0.9, (2, looped.emb_features))
        params = {**variables["params"], "loop_theta": jnp.asarray(theta, jnp.float32)}
        return {**variables, "params": params}, ids, cotangent

    def unrolled(model):
        return lambda variables, ids: model.apply(variables, ids, method=_theta_method)

    # Its unrolled form is Dew's own (`dew_path`): an invariance claim, held against it compiled alike.
    assert_as_exact(_results(looped.apply), dew_path(_results(unrolled(looped))), draw,
                    f"a θ per pass at {steps}",
                    seeds=PER_PASS_SEEDS, truth_fn=_results(unrolled(looped.clone(dtype=jnp.float64))))
    variables, ids, cotangent = draw(0)
    assert variables["params"]["loop_theta"].shape == (2, looped.emb_features)
    gradient = _results(looped.apply)(variables, ids, cotangent)["gradients"]["params"]["loop_theta"]
    assert np.any(np.asarray(gradient[0]) != 0)
    assert np.any(np.asarray(gradient[1]) != 0) == (steps == 3)


@attending("reference")
def test_an_implicit_loop_whose_rows_are_one_theta_computes_the_shared_theta():
    """An implicit loop of three passes whose θ rows are each one vector computes what its loop of one θ of
    that vector computes, bit for bit, its logits and its θ's gradient summed over the rows (row 7661); a
    count past the passes its θ holds rows for is refused, a pass there reading no θ of its own."""
    shared, per_pass = _qwen35(3), _qwen35(3, theta_passes=3)
    vocab = shared.vocab_size
    variables, ids, cotangent = with_logit_cotangent(model_draw(shared, (8, 16), vocab), vocab, 0x7E7F)(0)
    theta = jnp.asarray(np.random.default_rng(0x7E80).uniform(0.1, 0.9, shared.emb_features), jnp.float32)
    one = {**variables, "params": {**variables["params"], "loop_theta": theta}}
    rows = {**variables, "params": {**variables["params"], "loop_theta": jnp.stack([theta, theta])}}
    alike = _results(shared.apply)(one, ids, cotangent)
    apart = _results(per_pass.apply)(rows, ids, cotangent)
    np.testing.assert_array_equal(np.asarray(apart["logits"]), np.asarray(alike["logits"]))
    np.testing.assert_array_equal(np.asarray(jnp.sum(apart["gradients"]["params"]["loop_theta"], axis=0)),
                                  np.asarray(alike["gradients"]["params"]["loop_theta"]))
    with pytest.raises(ValueError):
        per_pass.with_passes(4)


@attending("reference")
def test_a_loaded_decoder_gains_an_implicit_loop_at_zero_theta():
    """A loaded Qwen 3.5 given an implicit loop over its own block, as a run asks for one
    (`DecoderRunConfig.loop`), draws the loop's θ at zero beside the parameters it loaded, among what it drew
    fresh (`Pretrained.with_model`), so it runs and starts as the decoder it loaded."""
    from dew.config import DecoderRunConfig
    from dew.interop.pretrained import Pretrained

    loaded = Pretrained.load(str(QWEN35), dtype="float32")
    looped = DecoderRunConfig(loop=Loop(3, step_norm=False, layers=(1, 4), implicit=True)).looped(loaded)
    theta = looped.variables["params"]["loop_theta"]
    assert looped.model.loop == Loop(3, step_norm=False, layers=(1, 4), implicit=True)
    assert np.shape(theta) == (loaded.model.emb_features,) and not np.any(np.asarray(theta))
    assert set(looped.variables["params"]) - set(loaded.variables["params"]) == {"loop_theta"}
    assert "loop_theta" in looped.fresh
    ids = jnp.arange(12, dtype=jnp.int32).reshape(2, 6)
    assert np.all(np.isfinite(np.asarray(looped.model.apply(looped.variables, ids))))


EXIT_SEEDS = {"whole stack": 128}
"""Each exit site's seeds, but a site that `check1_shards` shards, whose mark states them (`marked_seeds`)."""
"""Check 1's declared seeds for the exit objective against its formula, sized by `seeds_for` on armada, its
formula compiled alike and as written: the saturated gate's as-written check resolves Gated DeltaNet's
decay parameters (A_log, dt_bias) at 32 rows only over 512 seeds, at 4 or 16 rows not within them."""


def _unrolled_passes(module, ids):
    """`module`'s logits and exit-gate logits at each pass of its loop, unrolled here from the stack's own
    spans: the block run `steps` times on its own output, the coda run on each pass's output, then the
    final norm, the gate and the head. The passes before the cut (`backprop_steps`) leave for their exits
    held from the gradient, as the state entering the pass it cuts is."""
    from dew.nn.backbones.call_metadata import call_metadata

    loop = module.loop
    first, end = loop.layers
    inputs = {"train": False, "decode": False, "per_layer_input": None,
              "attention_metadata": call_metadata(module, ids, *(False, *(None,) * 9))}
    x = prepared_embeddings(module.scaled_embeddings(module.token_embeddings(ids)), None)
    h = module.stack(module.stack(x, span=(0, first), **inputs), span=(first, end), **inputs)
    cut = None if loop.backprop_steps is None else loop.steps - loop.backprop_steps
    logits, gates = [], []
    for step in range(loop.steps):
        held = jax.lax.stop_gradient(h) if cut is not None and step < cut else h
        out = module.norm(held if end == module.num_layers else
                          module.stack(held, span=(end, module.num_layers), **inputs))
        logits.append(module.logits_from_hidden(out))
        gates.append(module.early_exit_gate(out)[..., 0])
        if step + 1 < loop.steps:
            h = module.stack(jax.lax.stop_gradient(h) if step + 1 == cut else h, span=(first, end), **inputs)
    return logits, gates


@attending("reference")
@pytest.mark.parametrize("name, layers, loop, z_loss, shift, spread, rows", [
    pytest.param("whole stack", (0, 4), {}, 0.0, 0.0, 4.0, 4, id="whole stack"),
    # Each block-before-a-coda case's 256 seeds (131 to 161 s whole in each of nine trains' CI, row 10754)
    # drawn as map tasks of 128 (`check1_shards`).
    pytest.param("a block before a coda", (1, 3), {}, 0.0, 0.0, 4.0, 4, id="coda",
                 marks=pytest.mark.check1_shards(seeds=256, per_task=128)),
    pytest.param("a block before a coda with a z-loss", (1, 3), {}, 1e-2, 0.0, 4.0, 4, id="z-loss",
                 marks=pytest.mark.check1_shards(seeds=256, per_task=128)),
    pytest.param("a block before a coda exiting at a threshold", (1, 3), {"exit_threshold": 0.5}, 0.0, 0.0,
                 4.0, 4, id="threshold", marks=pytest.mark.check1_shards(seeds=256, per_task=128)),
    pytest.param("the last pass trained", (1, 3), {"backprop_steps": 1}, 0.0, 0.0, 4.0, 4,
                 id="the-last-trained", marks=pytest.mark.check1_shards(seeds=256, per_task=128)),
    # Its 512 seeds at 32 rows (184 s whole on armada) drawn as map tasks of 64 (`check1_shards`).
    pytest.param("a saturated gate", (1, 3), {}, 0.0, 30.0, 0.5, 32, id="saturated",
                 marks=pytest.mark.check1_shards(seeds=512, per_task=64))])
def test_the_exit_objective_is_the_expected_cross_entropy_less_its_entropy(name, layers, loop, z_loss, shift,
                                                                           spread, rows, request):
    """A two-pass Qwen 3.5 with an exit gate (`Loop.exit_gate`, its block the whole stack or one before a
    coda, each pass's coda its own) trained under Ouro's objective (`LMObjective.exit_entropy`): its loss
    and every parameter's gradient, the gate's and the passes' states' through it, on par with the formula
    over the passes unrolled here (`_unrolled_passes`): each pass's cross entropy through the head,
    weighted by the probability it exits there, less β times that distribution's entropy, plus the last
    pass's z-loss where one is asked, by check 1 against the formula in float64. A threshold chooses no
    pass the objective scores, the last pass scored as it is; the passes the cut holds back pass no
    gradient back through their exits; and a gate whose hazard rounds to one in float32 (its bias moved
    by `shift`) leaves every gradient finite. Each draw's gate logits spread by `spread` over its `rows`
    token rows: a saturated gate weighs each token's gradient by its hazard's complement, e^-logit, so at
    the others' spread one token would carry the gate's every draw, which no count of draws settles."""
    from dew.batch import TEXT_KEY
    from dew.objectives.base import Step
    from dew.objectives.lm import LMObjective

    beta, length = 0.25, 12
    looped = _qwen35().with_passes(2, layers, exit_gate=True, **loop)
    objective = LMObjective(looped, length, exit_entropy=beta, z_loss=z_loss, token_accuracy=False)
    step = Step(step=jnp.asarray(0), key=jax.random.key(0), ema=None)
    drawn = model_draw(looped, (rows, length + 1), looped.vocab_size)

    def draw(seed):
        variables, ids = drawn(seed)
        # Each feature's weight at the spread over the features: a normed state's logit spreads by `spread`.
        gate = np.random.default_rng([0xE817, seed]).normal(0, spread / np.sqrt(looped.emb_features),
                                                            (looped.emb_features + 1,))
        drawn_gate = {"kernel": jnp.asarray(gate[:-1, None], jnp.float32),
                      "bias": jnp.asarray(gate[-1:] + shift, jnp.float32)}
        params = {**variables["params"], "early_exit_gate": drawn_gate}
        return {**variables, "params": params}, ids

    def ours(variables, ids):
        return jax.value_and_grad(lambda v: objective.loss(v, {TEXT_KEY: ids}, step)[0].mean()[0])(variables)

    def formula(model):
        def loss(variables, ids):
            passes, gates = model.apply(variables, ids[:, :-1], method=_unrolled_passes)
            targets = ids[:, 1:]
            scored = [jnp.take_along_axis(jax.nn.log_softmax(each, -1), targets[..., None], -1)[..., 0]
                      for each in passes]
            log_chances = jnp.stack([jax.nn.log_sigmoid(gates[0]), jax.nn.log_sigmoid(-gates[0])])
            chances = jnp.exp(log_chances)
            term = -jnp.sum(chances * jnp.stack(scored), 0) + beta * jnp.sum(chances * log_chances, 0)
            return jnp.mean(term + z_loss * jnp.square(jax.nn.logsumexp(passes[-1], -1)))
        return lambda variables, ids: jax.value_and_grad(lambda v: loss(v, ids))(variables)

    assert_as_exact(jax.jit(ours), jax.jit(formula(looped)), draw, f"the exit objective over {name}",
                    seeds=EXIT_SEEDS[name] if name in EXIT_SEEDS else marked_seeds(request),
                    truth_fn=jax.jit(formula(looped.clone(dtype=jnp.float64))))


EXITING_SEEDS = {"decode": 8, "shared": 8}
"""Check 1's declared seeds for a loop that exits each token at its threshold, sized by `seeds_for` on
armada."""


def _exiting(**loop):
    """Qwen 3.5's tiny decoder looping its block [1, 3) three times before its coda, a gate weighing each
    pass's exit through its own coda, each token leaving at the first pass whose cumulative exit
    probability reaches 0.6, the loop's other fields as `loop` states them."""
    looped = _qwen35().with_passes(3, (1, 3), exit_gate=True, exit_threshold=0.6)
    return looped.clone(loop=dataclasses.replace(looped.loop, **loop))


def _with_gate(draw, width: int, seed_salt: int):
    """`draw`'s parameters with an exit gate drawn apart from its zeros, so tokens exit at different
    passes."""
    def drawn(seed):
        variables, *rest = draw(seed)
        gate = np.random.default_rng([seed_salt, seed]).normal(0, 1.0, (width + 1,))
        params = {**variables["params"], "early_exit_gate": {
            "kernel": jnp.asarray(gate[:-1, None], jnp.float32), "bias": jnp.asarray(gate[-1:], jnp.float32)}}
        return {**variables, "params": params}, *rest
    return drawn


@attending("reference")
def test_decoding_a_loop_that_exits_through_each_passs_coda_matches_its_prefill():
    """The loop exiting at its threshold through each pass's coda, decoded a token at a time, is on par
    with its prefills (check 1), its cache holding each pass's block and each earlier pass's coda beside
    the layers' own: Qwen 3.5's four layers, the block's two later passes over its two layers and the
    coda's two earlier passes over its one."""
    looped = _exiting()
    draw = _with_gate(model_draw(looped, (2, 12), looped.vocab_size), looped.emb_features, 0xE82)
    # A prompt of eight, then four tokens a step: each step's prefix a program of its own (`passes`), so
    # four steps compile four where eight compiled eight (row 10827).
    prompt = 8
    assert_as_exact(lambda params, ids: decoded(looped, params, ids, prompt)[0],
                    prefixes_forward(looped, prompt), draw,
                    "an exiting loop's decode", seeds=EXITING_SEEDS["decode"],
                    truth_fn=whole_pass(looped.clone(dtype=jnp.float64)))
    variables, ids = draw(0)
    _, cache = decoded(looped, variables, ids, prompt)
    assert cached_layers(cache) == list(range(4 + 2 * 2 + 2 * 1))


@attending("reference")
def test_a_shared_cache_keeps_each_passs_coda_entries_as_the_coda_wrote_them():
    """The exiting loop with a cache its passes share (`Loop.shared_cache`), prefilled into an allocated
    cache, computes what the loop with a cache of its own per pass does there, its logits and each
    earlier pass's coda entries alike (check 1): the block's passes in between leave the coda's entries
    as it wrote them (`SharedPassView`), at slots after the layers' own, the block's passes keeping
    none apart."""
    own, shared = _exiting(), _exiting(shared_cache=True)
    draw = _with_gate(model_draw(own, (2, 12), own.vocab_size), own.emb_features, 0xE83)

    def prefilled(model, slots):
        made, step = decode_steps(model)

        def run(params, ids):
            logits, cache = step(params, made(params, ids.shape[0]), ids)
            return {"logits": logits, "codas": [cache[f"layers_{slot}"] for slot in slots]}
        return run

    assert_as_exact(prefilled(shared, (4, 5)), prefilled(own, (8, 9)), draw,
                    "a shared cache's coda entries", seeds=EXITING_SEEDS["shared"],
                    truth_fn=prefilled(own.clone(dtype=jnp.float64), (8, 9)))


COUNTED_SEEDS = 8
"""Check 1's declared seeds for a count of passes given per call against a loop of that many."""

COUNTED_CAP = 4
"""The passes the program of a count given per call compiles: its loop's `steps`."""

COUNTED = {
    "whole stack, gated": {"exit_gate": True},
    "a block before its coda, gated, its last pass trained": {"layers": (1, 3), "exit_gate": True,
                                                              "backprop_steps": 1},
    "a block, its last two passes trained": {"layers": (1, 3), "backprop_steps": 2},
}
"""The loops a count of passes runs over: every pass exiting through the final norm, a block before a coda
each pass exits through, the cut a count's last passes leave."""


def _scored(model, *, counted: bool):
    """`model`'s train-mode logits, each earlier pass's exit (its state and its exit-gate logit, over
    `COUNTED_CAP` less one passes: a skipped pass's and those past a smaller loop's zero, `ExitPasses.ran`),
    the last pass's gate logit, and the gradient of the logits along `cotangent` beside the exits' states'
    mean squares and gate logits' means: a call of a draw's arguments and its count of passes, which the
    model runs where `counted` (`loop_passes`) and a loop of a fixed count, the oracle, reads none of, at the
    cap too (the review of loop-scan: the cap's oracle took the counted path)."""
    def run(tree, ids, cotangent, count):
        given = {"loop_passes": count} if counted else {}

        def loss(params):
            logits, sown = model.apply({**tree, "params": params}, ids, train=True, mutable=["exits"],
                                       **given)
            exits = sown.get("exits", {})
            states, gates = tuple(exits.get("states", ())), tuple(exits.get("logits", ()))
            ran = tuple(exits.get("ran", ())) or (True,) * len(states)
            last = gates[len(states):]
            earlier = gates[:len(states)] if gates else (None,) * len(states)
            kept = [(jnp.where(each, state, 0), None if gate is None else jnp.where(each, gate, 0))
                    for each, state, gate in zip(ran, states, earlier, strict=True)]
            # The exits a smaller loop leaves, past its own, zero as a skipped pass's are, where any exits.
            if model.loop.exiting:
                zero = jnp.zeros((*ids.shape, model.emb_features), logits.dtype)
                gate = None if not gates else jnp.zeros((*ids.shape, 1), logits.dtype)
                kept += [(zero, gate)] * (COUNTED_CAP - 1 - len(kept))
            total = jnp.sum(logits * cotangent.astype(logits.dtype))
            for state, gate in kept:
                total = total + jnp.mean(jnp.square(state)) + (0 if gate is None else jnp.mean(gate))
            total = total + sum((jnp.mean(gate) for gate in last), jnp.zeros((), logits.dtype))
            return total, (logits, tuple(kept), last)

        (_, (logits, exits, last)), gradients = jax.value_and_grad(loss, has_aux=True)(tree["params"])
        return {"logits": logits, "exits": exits, "last gate": last, "gradients": gradients}
    return run


@functools.cache
def _capped(name: str):
    """The loop of `COUNTED_CAP` passes over `COUNTED[name]` and the one function the gate compiles for
    it, every count an argument of its one executable (`_scored`)."""
    capped = tiny(num_layers=4, loop=Loop(COUNTED_CAP, **COUNTED[name]), dtype="float32")
    return capped, _scored(capped, counted=True)


@pytest.mark.parametrize("count", [1, 2, COUNTED_CAP])
@pytest.mark.parametrize("name", sorted(COUNTED))
def test_a_count_of_passes_given_per_call_runs_as_a_loop_of_that_many(name, count):
    """A loop of `COUNTED_CAP` passes given a count per call (`loop_passes`, an argument of its one
    executable, `_capped`) computes what a loop of that many passes does: its logits, the exits it sows
    (their states and gate logits, a skipped pass's zero by `ran`), the last pass's gate logit, and every
    gradient of the logits, the exits' states and their gate logits, on par from the loop of that many in
    float64 (check 1), its passes past the count skipped and those before its cut passing no gradient back
    through their blocks, their exits still training the coda, the norm and the gate; and it sows whether
    each later pass ran (`ran`)."""
    capped, counted = _capped(name)
    loop = capped.loop
    fixed = capped.clone(loop=dataclasses.replace(loop, steps=count, backprop_steps=(
        None if loop.backprop_steps is None else min(loop.backprop_steps, count))))
    plain = with_logit_cotangent(drawn(capped, 16, 8), VOCAB, 0x7C0)

    def draw(seed):
        return (*plain(seed), jnp.int32(count))

    assert_as_exact(counted, _scored(fixed, counted=False), draw,
                    f"{count} of {COUNTED_CAP} passes given per call over {name}", seeds=COUNTED_SEEDS,
                    truth_fn=_scored(fixed.clone(dtype=jnp.float64), counted=False))
    if loop.exiting:
        _, sown = jax.jit(lambda tree, ids: capped.apply(tree, ids, mutable=["exits"],
                                                         loop_passes=jnp.int32(count)))(*plain(0)[:2])
        assert [bool(each) for each in sown["exits"]["ran"]] == [step < count for step in
                                                                 range(1, COUNTED_CAP)]


def test_a_count_of_passes_given_per_call_sows_whether_each_router_ran(rng):
    """A looped mixture given a count of its passes per call sows, beside each pass's routing, whether its
    router ran (`ROUTER_RAN`): a skipped pass's routing is zeros, which a reader of the routers' loads
    leaves out by it, where expert 0 took every skipped slot."""
    from dew.nn.moe import ROUTER_COLLECTION, ROUTER_INDICES, ROUTER_RAN

    looped = tiny(num_layers=4, mixture=Mixture(experts=4, top_k=2, bias=True),
                  loop=Loop(3, step_norm=False, layers=(1, 3)))
    ids = tokens(rng)
    variables = nn.unbox(looped.init(rng, ids))
    sown = jax.jit(lambda tree, ids: looped.apply(tree, ids, mutable=[ROUTER_COLLECTION],
                                                  loop_passes=jnp.int32(2))[1][ROUTER_COLLECTION])(
        variables, ids)
    # The looped layers' routers are called once a pass, three; the others once, and ran.
    ran = {path: [bool(jnp.all(each)) for each in node] for path, node in leaves_by_path(sown).items()
           if path[-1] == ROUTER_RAN}
    per_pass = {path: calls for path, calls in ran.items() if len(calls) == 3}
    assert per_pass and all(calls == [True, True, False] for calls in per_pass.values()), ran
    assert all(all(calls) for path, calls in ran.items() if path not in per_pass), ran
    indices = {path[:-1]: len(node) for path, node in leaves_by_path(sown).items()
               if path[-1] == ROUTER_INDICES}
    assert all(indices[path[:-1]] == 3 for path in per_pass), indices


def test_a_count_of_passes_given_per_call_counts_and_weighs_the_routers_as_a_loop_of_that_many(rng):
    """A looped mixture given a count of two of its three passes per call routes, for every reader of its
    routers' records, what a loop of two passes routes: each balancing bias's expert counts
    (`router_counts`), each router call's z-loss (`router_z_terms`) and its routed-position moments
    (`router_moments` over `router_scores`), a skipped call's left out by whether it ran (`ROUTER_RAN`),
    where expert 0 took every slot of it: the counts and the positions each z-loss term is over, exactly."""
    from dew.nn.moe import ROUTER_COLLECTION
    from dew.objectives.routing import router_counts, router_moments, router_scores, router_z_terms

    mixture = Mixture(experts=4, top_k=2, bias=True)
    capped = tiny(num_layers=4, mixture=mixture, loop=Loop(3, step_norm=False, layers=(1, 3)))
    fixed = capped.clone(loop=Loop(2, step_norm=False, layers=(1, 3)))
    ids = tokens(rng)
    variables = nn.unbox(capped.init(rng, ids))
    batch = {"text": ids}

    def read(model, **given):
        _, sown = model.apply(variables, ids, mutable=[ROUTER_COLLECTION, "moe"], **given)
        routing = sown[ROUTER_COLLECTION]
        counts = leaves_by_path(router_counts(variables.get("moe", sown.get("moe", {})), routing))
        masses = [term.mass for term in router_z_terms(routing, 1.0, batch)]
        moments = [router_moments(scores, indices, batch, ran=ran).counts
                   for _, (scores, indices, ran) in router_scores(routing)]
        return counts, masses, moments

    counts, masses, moments = jax.jit(lambda: read(capped, loop_passes=jnp.int32(2)))()
    want_counts, want_masses, want_moments = jax.jit(lambda: read(fixed))()
    assert counts.keys() == want_counts.keys() and counts
    for path, count in counts.items():
        np.testing.assert_array_equal(count, want_counts[path])
    # The capped program's skipped calls weigh nothing: each z-loss term's positions, a count, the fixed
    # loop's where its call ran and none where it was skipped.
    ran = [mass for mass in masses if float(mass)]
    np.testing.assert_array_equal(np.asarray(ran), np.asarray(want_masses))
    # The capped loop's skipped calls are among its terms, weighing none.
    assert len(masses) > len(want_masses)
    np.testing.assert_array_equal(np.asarray(sum(moments)), np.asarray(sum(want_moments)))


def test_a_loop_whose_every_pass_exits_runs_under_a_capture_of_every_method():
    """A loop of three passes whose every pass exits, under a capture that keeps every method's output
    (`capture_intermediates=lambda module, method: True`), whose helpers return no array (a layer's resolved
    kind, the submodules a block's helper hands it): its later passes run one by one, keeping each capture
    as Flax keeps it, no scan stacking a non-array; a count of passes given per call, which runs every pass
    under one scan, refuses such a capture."""
    looped = tiny(num_layers=4, loop=Loop(3, layers=(1, 3), exit_gate=True), dtype="float32")
    ids = jnp.zeros((2, 8), jnp.int32)
    variables = looped.init(jax.random.key(0), ids)
    _, captured = looped.apply(variables, ids, train=True, capture_intermediates=lambda module, method: True,
                               mutable=["intermediates"])
    assert "looped" in captured["intermediates"], sorted(captured["intermediates"])
    with pytest.raises(ValueError):
        looped.apply(variables, ids, train=True, capture_intermediates=lambda module, method: True,
                     mutable=["intermediates"], loop_passes=jnp.int32(2))


def test_a_loop_whose_every_pass_exits_lowers_its_block_once_whatever_its_count():
    """A loop whose every pass exits through a coda (`Loop.exiting`) runs its later passes under one scan,
    the exit before each pass in its body: its program, at eight passes, holds as many operations as at
    three, where each pass and its exit were traced one by one (Main's 2026-11-22 measure: a 4B
    exit-gated loop passing messages lowered to 121k operations, 23 minutes of XLA's compile a count)."""
    def operations(steps: int) -> int:
        model = tiny(num_layers=4, loop=Loop(steps, layers=(1, 3), exit_gate=True), dtype="float32")
        ids = jnp.zeros((2, 8), jnp.int32)
        variables = model.init(jax.random.key(0), ids)
        text = jax.jit(lambda tree: model.apply(tree, ids, train=True)).lower(variables).as_text()
        return sum(1 for line in text.splitlines() if " = " in line)

    assert operations(8) == operations(3)


def test_a_count_of_passes_given_per_call_sows_each_passs_attention_statistics(rng):
    """A looped stack given a count of its passes per call sows its attention's logit maxima (`QK`, which a
    run drawing its counts keeps for QK-Clip) for each of the loop's passes: those it ran as they ran, a
    skipped pass's zero, where a pass that sows and one that does not are one program's two branches."""
    looped = tiny(num_layers=4, qk_norm=False, loop=Loop(3, step_norm=False, layers=(1, 3)))
    ids = tokens(rng)
    variables = nn.unbox(looped.init(rng, ids))
    sown = jax.jit(lambda tree, ids: looped.apply(tree, ids, mutable=[QK], loop_passes=jnp.int32(2))[1][QK])(
        variables, ids)
    maxima = sown['layers_1']['self_attn']['max_logits']
    assert len(maxima) == 3
    assert all(bool(jnp.any(each != 0)) for each in maxima[:2])
    assert not bool(jnp.any(maxima[2]))


@pytest.mark.mesh
def test_a_count_of_passes_given_per_call_sows_its_statistics_placed_as_its_rows_are(rng):
    """A looped stack given a count of its passes per call over rows split by a mesh whose types carry the
    split (an Explicit data axis): a skipped pass's attention statistics are zeros placed as a pass's own
    are, split by its rows, so the pass and the skip agree in type, the ran passes' maxima as they ran."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    mesh = jax.make_mesh((2,), ("data",), axis_types=(AxisType.Explicit,), devices=jax.devices()[:2])
    looped = tiny(num_layers=4, qk_norm=False, loop=Loop(3, step_norm=False, layers=(1, 3)))
    ids = tokens(rng, rows=4)
    variables = nn.unbox(looped.init(rng, ids))
    with jax.set_mesh(mesh):
        placed = jax.device_put(ids, NamedSharding(mesh, PartitionSpec("data")))
        sown = jax.jit(lambda tree, ids: looped.apply(tree, ids, mutable=[QK],
                                                      loop_passes=jnp.int32(2))[1][QK])(variables, placed)
    maxima = sown['layers_1']['self_attn']['max_logits']
    assert len(maxima) == 3 and not bool(jnp.any(maxima[2]))
    assert all(bool(jnp.any(each != 0)) for each in maxima[:2])


def _counted_maxima(looped, tree, ids, count):
    """`looped`'s first looped layer's attention maxima at each pass, given `count` passes per call."""
    sown = looped.apply(tree, ids, mutable=[QK], loop_passes=count)[1][QK]
    return tuple(sown['layers_1']['self_attn']['max_logits'])


@pytest.mark.mesh
def test_a_count_of_passes_given_per_call_sows_its_statistics_typed_as_its_rows_are_under_a_manual_axis(rng):
    """A looped stack given a count of its passes per call inside `shard_map`, its rows split over a manual
    data axis and the count replicated: a skipped pass's attention statistics are zeros varying over the
    data axis as a pass's own are (`ShapeDtypeStruct.manual_axis_type`), so the pass and the skip agree in
    type, the ran passes' maxima as they ran."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    mesh = jax.make_mesh((2,), ("data",), axis_types=(AxisType.Explicit,), devices=jax.devices()[:2])
    looped = tiny(num_layers=4, qk_norm=False, loop=Loop(3, step_norm=False, layers=(1, 3)))
    ids = tokens(rng, rows=4)
    variables = nn.unbox(looped.init(rng, ids))

    with jax.set_mesh(mesh):
        replicated = NamedSharding(mesh, PartitionSpec())
        tree = jax.tree.map(lambda leaf: jax.device_put(leaf, replicated), variables)
        placed = jax.device_put(ids, NamedSharding(mesh, PartitionSpec("data")))
        rows, whole = PartitionSpec("data"), PartitionSpec()
        counted = functools.partial(_counted_maxima, looped)
        held = jax.jit(jax.shard_map(counted, in_specs=(whole, rows, whole), out_specs=rows))(
            tree, placed, jnp.int32(2))
    assert len(held) == 3 and not bool(jnp.any(held[2]))
    assert all(bool(jnp.any(each != 0)) for each in held[:2])


@pytest.mark.mesh(devices=4)
def test_a_count_of_passes_given_per_call_sows_its_statistics_typed_under_a_manual_axis_of_an_explicit_mesh(
        rng):
    """A looped stack given a count of its passes per call inside a `shard_map` over one axis of a mesh
    whose other axis is Explicit, its rows split over both: a skipped pass's attention statistics are zeros
    varying over the manual axis and placed on the explicit one as a pass's own are, so the pass and the skip
    agree in type (the review of loop-scan: the zero varied, its placement dropped), the ran passes' maxima
    as they ran."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    mesh = jax.make_mesh((2, 2), ("data", "rows"), axis_types=(AxisType.Explicit, AxisType.Explicit),
                         devices=jax.devices()[:4])
    looped = tiny(num_layers=4, qk_norm=False, loop=Loop(3, step_norm=False, layers=(1, 3)))
    ids = tokens(rng, rows=8)
    variables = nn.unbox(looped.init(rng, ids))

    with jax.set_mesh(mesh):
        replicated = NamedSharding(mesh, PartitionSpec())
        tree = jax.tree.map(lambda leaf: jax.device_put(leaf, replicated), variables)
        placed = jax.device_put(ids, NamedSharding(mesh, PartitionSpec(("data", "rows"))))
        rows, whole = PartitionSpec("data"), PartitionSpec()
        counted = functools.partial(_counted_maxima, looped)
        held = jax.jit(jax.shard_map(counted, in_specs=(whole, rows, whole), out_specs=rows,
                                     axis_names={"data"}))(tree, placed, jnp.int32(2))
    assert len(held) == 3 and not bool(jnp.any(held[2]))
    assert all(bool(jnp.any(each != 0)) for each in held[:2])


def test_a_count_of_passes_given_per_call_weighs_the_passes_that_ran():
    """Passes weighed alike (`pass_weights="mean"`) where a count given per call ran two of a loop's four
    weigh the two that ran, a half each, as a loop of two passes weighs its own (`PassWeights.over(2)`): the
    weighed loss of the four passes' terms is the two-pass loop's of its two, a skipped pass's term, however
    large, weighing none (the review of loop-scan: four losses averaged, the two skipped among them); stated
    shares, one count's, are refused."""
    from dew.objectives.passes import PassWeights, weighed

    weights = PassWeights.of("mean")
    ran = tuple(jnp.asarray([True, False, False]))
    terms = (jnp.float32(2.0), jnp.float32(1e6), jnp.float32(-1e6), jnp.float32(4.0))
    two = weighed(weights.over(2), (terms[0], terms[-1]))
    assert float(jax.jit(lambda ran: weighed(weights.ran(ran), terms))(ran)) == float(two)
    with pytest.raises(ValueError):
        PassWeights.of((0.25, 0.25, 0.25, 0.25)).ran(ran)


@attending("xla")
def test_a_scanned_block_loop_serves_with_a_per_pass_cache(rng):
    """A looped decoder whose looped block scans (`layers=(1, 3)`, two equal layers under the default
    layer scan) serves prompts under a per-pass cache (`PassView` hiding `layers_0` in later passes):
    probing the residual dtype reads the span's first layer's cache, never `layers_0`'s."""
    from dew.inference import TextGeneration
    from dew.inference.serving import Server
    from dew.sampling import Sampling

    model = tiny(num_layers=4, max_seq_len=32, loop=Loop(2, layers=(1, 3)), dtype="float32")
    prompts = [[1, 2, 3, 4], [5, 6, 7, 8, 9, 10]]
    variables = nn.unbox(model.init(rng, jnp.asarray([prompts[0]], jnp.int32)))
    task = TextGeneration(model, variables, sampling=Sampling(temperature=0.0))
    server = Server.from_task(task, slots=2, capacity=32)
    tickets = [server.submit(prompt, 4, key=index) for index, prompt in enumerate(prompts)]
    server.run()
    for ticket, prompt in zip(tickets, prompts, strict=True):
        served, alone = ticket.result().host(), task([prompt], 4, key=0).host()
        np.testing.assert_array_equal(served.tokens[0, served.prompt_width:],
                                      alone.tokens[0, alone.prompt_width:])


@pytest.mark.usefixtures("scanned_stacks")
@attending("xla")
@pytest.mark.parametrize("gathered", [False, True], ids=["read", "gathered"])
@pytest.mark.parametrize("shared_cache", [False, True], ids=["per-pass", "shared"])
def test_a_looped_tasks_resident_store_draws_scanned_what_it_draws_unrolled(rng, shared_cache, gathered):
    """A looped decoder's resident store over host weights holds each part's runs as its scan reads them (its
    prelude, block and coda apart, `CausalTransformer.loop_spans`), a block whose training passes read it
    gathered (`Loop.gathered`) alike, as a decode gathers none, and the cache its holders open each pass's
    runs so: a decode step over them stacks no run of either (`stacked_runs`), and a task over it draws
    under the scan what the stack run unrolled draws over the same store, its runs cut onto their layers
    (row 14219)."""
    from serving_support import stacked_runs

    from dew.inference import TextGeneration
    from dew.nn.kernels import generation
    from dew.sampling import Sampling

    model = tiny(num_layers=6, max_seq_len=32, dtype="float32",
                 loop=Loop(2, layers=(1, 4), shared_cache=shared_cache, gathered=gathered))
    prompts = [[1, 2, 3, 4], [5, 6, 7, 8, 9, 10]]
    variables = nn.unbox(model.init(rng, jnp.asarray([prompts[0]], jnp.int32)))
    assert not (stacked := stacked_runs(model, variables, 2)), stacked
    task = TextGeneration(model, jax.device_get(variables), sampling=Sampling(temperature=0.0))
    assert "stages" in task.placed["params"], list(task.placed["params"])
    scanned = [task([prompt], 4, key=0).host() for prompt in prompts]
    with generation.chosen(layer_scan="plain"):
        for prompt, drawn in zip(prompts, scanned, strict=True):
            np.testing.assert_array_equal(task([prompt], 4, key=0).host().tokens, drawn.tokens)


def _logits_and_gradients(model):
    """`model`'s training logits and the gradient of a cotangent on them, a function of its variables, its
    tokens and that cotangent: what a site comparing two ways of running a loop holds on par."""
    def run(tree, ids, cotangent):
        pulled = with_gradients(lambda tree: model.apply(tree, ids, train=True))
        logits, gradients = pulled(tree, cotangent)
        return {'logits': logits, 'gradients': gradients}
    return run


def _collectives_in_loops(text: str) -> collections.Counter:
    """The collectives (`all-gather`, `reduce-scatter`, `all-reduce`, their async starts) in a compiled
    program's `while` loops, their bodies and every computation they call, from its HLO `text`, each by its
    name and the rank of the arrays it moves (a matrix's 2)."""
    computations, current = {}, None
    for line in text.splitlines():
        header = re.match(r"^(?:ENTRY )?%?([\w.\-]+) .*\{$", line)
        if header and not line.startswith(" "):
            current = computations.setdefault(header.group(1), [])
        elif current is not None:
            current.append(line)
    bodies = [match.group(1) for lines in computations.values() for line in lines
              if " while(" in line
              for match in [re.search(r"body=%?([\w.\-]+)", line)] if match]
    # Every computation a body calls, at any depth: each name on its lines that names a computation.
    seen, pending = set(), list(bodies)
    while pending:
        name = pending.pop()
        if name not in seen:
            seen.add(name)
            pending.extend(called for line in computations[name]
                           for called in re.findall(r"%([\w.\-]+)", line) if called in computations)
    def rank(line: str, op: str) -> int:
        # Its result's shapes' (`f32[64,32]{1,0}`, a tuple's widest), written between `=` and its name.
        result = line.split("=", 1)[1].split(op, 1)[0]
        return max((len(dims.split(",")) if dims else 0) for dims in re.findall(r"\w+\[([\d,]*)\]", result))

    return collections.Counter((op, rank(line, op)) for name in seen for line in computations[name]
                               for op in re.findall(r"\b(all-gather|reduce-scatter|all-reduce)(?:-start)?\(",
                                                    line))


def _gathered_case(*, gathered: bool, remat: bool, exiting: bool = False, counted: bool = False):
    """A four-layer decoder looping its layers [1, 3) four times (`Loop.gathered`), recomputing each pass and
    each layer where `remat`, every pass exiting through the coda where `exiting` (`Loop.exit_gate`, its
    exits weighed into the output, each pass's step normed), running a count of passes the call computes
    where `counted` (`loop_passes`, three), and its gradient of a cotangent on its logits as a function of
    its variables, its tokens and the cotangent."""
    from dew.nn.backbones.decoder_block import REMAT_POLICIES

    loop = Loop(4, layers=(1, 3), remat=remat, gathered=gathered, step_norm=exiting, exit_gate=exiting)
    model = tiny(num_layers=4, loop=loop, **({"remat": REMAT_POLICIES["full"]} if remat else {}))

    def forward(variables, ids):
        count = jnp.full((), 3, jnp.int32) if counted else None
        return model.apply(variables, ids, loop_passes=count)
    return model, with_gradients(forward)


GATHERED_MESHES = {"fsdp": {"fsdp": 8}, "hybrid": {"fsdp": 4}, "tensor": {"fsdp": 4, "tensor": 2},
                   "sequence": {"fsdp": 4, "sequence": 2}}
"""The meshes of eight devices a gathered loop runs on: fully sharded alone, hybrid (two data replicas of
four), beside a tensor split and beside a sequence split."""


@pytest.mark.mesh(devices=8)
@pytest.mark.parametrize(("mesh_shape", "remat", "boxed", "case"), [
    pytest.param("fsdp", False, False, {}, id="fsdp-plain-arrays"),
    pytest.param("fsdp", False, True, {}, id="fsdp-plain-boxed"),
    pytest.param("fsdp", True, False, {}, id="fsdp-recomputed-arrays"),
    pytest.param("fsdp", True, True, {}, id="fsdp-recomputed-boxed"),
    pytest.param("fsdp", False, False, {"exiting": True}, id="fsdp-exiting"),
    pytest.param("fsdp", True, False, {"exiting": True}, id="fsdp-recomputed-exiting"),
    pytest.param("fsdp", False, False, {"counted": True}, id="fsdp-counted"),
    pytest.param("hybrid", False, False, {}, id="hybrid"),
    pytest.param("tensor", False, True, {}, id="tensor-boxed"),
    pytest.param("sequence", False, False, {}, id="sequence"),
])
def test_a_gathered_loop_reads_its_block_gathered_once(mesh_shape, remat, boxed, case):
    """A looped block whose parameters fully sharded data parallelism splits, with `Loop.gathered`, reads
    them gathered once before its passes, and reduces its matrices' gradients once after them: its training
    step's pass loop (the `while` of its three later passes), its body and all it calls, gathers no matrix
    and reduces none (all-reduce or reduce-scatter), where the same step without it gathers and reduces its
    matrices there each pass; each pass and layer recomputed or not (row 12722: the gather is not sunk back
    into a checkpointed body), its variables arrays or as its init boxes them (`flax.core.meta`'s logical
    axes), each pass exiting through the coda or not, its passes counted per call or not
    (`_gathered_case`), on each of `GATHERED_MESHES`. A tensor split's
    reductions of activations stay in the loop, as without it. Every leaf split (`Layout(min_shard=1)`)."""
    from dew.distributed.placement import Layout
    from dew.mesh import DEFAULT_RULES
    from dew.nn.sharding import placing
    from dew.training import MeshSpec

    mesh = MeshSpec(**GATHERED_MESHES[mesh_shape]).build(jax.devices()[:8])
    layout = Layout(min_shard=1)
    found = {}
    for gathered in (False, True):
        model, gradient = _gathered_case(gathered=gathered, remat=remat, **case)
        variables, ids = model_draw(model, (8, 12), VOCAB)(0)
        if boxed:
            variables = model.init(jax.random.key(0), ids)
        variables = jax.device_put(variables, layout.shardings(mesh, nn.unbox(variables)))
        cotangent = jnp.ones((8, 12, VOCAB), jnp.float32)
        with jax.set_mesh(mesh), nn.logical_axis_rules(DEFAULT_RULES), placing(layout):
            text = jax.jit(gradient).lower(variables, ids, cotangent).compile().as_text()
        found[gathered] = _collectives_in_loops(text)
    # The matrices' gathers out of the loop, and their gradients summed unreduced, reduced once after it
    # (`Loop.gathered`); a vector's (a norm's scale) still reduced each pass.
    def matrices(moved: collections.Counter, ops: set[str]) -> int:
        return sum(count for (op, rank), count in moved.items() if rank == 2 and op in ops)

    gathers, reductions = {"all-gather"}, {"all-reduce", "reduce-scatter"}
    assert matrices(found[False], gathers) and matrices(found[False], reductions), found
    assert not matrices(found[True], gathers) and not matrices(found[True], reductions), found


@pytest.mark.mesh(devices=8)
@pytest.mark.parametrize(("mesh_shape", "loop"), [
    pytest.param("fsdp", Loop(4, layers=(1, 3)), id="fsdp"),
    pytest.param("hybrid", Loop(4, layers=(1, 3)), id="hybrid"),
    pytest.param("tensor", Loop(4, layers=(1, 3)), id="tensor"),
    pytest.param("sequence", Loop(4, layers=(1, 3)), id="sequence"),
    pytest.param("fsdp", Loop(2, layers=(1, 3), exit_gate=True), id="fsdp-two-passes-exiting"),
])
def test_a_gathered_loop_trains_the_same_model(mesh_shape, loop):
    """A gathered loop's logits and every gradient, its block's parameters' summed unreduced across
    passes before their one reduction, are on par with the same loop's reading them where they lie
    (check 1, both from the loop's float64 twin): the same sums in another order (row 12722), on each of
    `GATHERED_MESHES`, and where each of two passes, unrolled, exits through the coda its gate weighs into the
    output. Every leaf split (`Layout(min_shard=1)`)."""
    from dew.distributed.placement import Layout
    from dew.mesh import DEFAULT_RULES
    from dew.nn.sharding import placing
    from dew.training import MeshSpec

    mesh = MeshSpec(**GATHERED_MESHES[mesh_shape]).build(jax.devices()[:8])
    layout = Layout(min_shard=1)
    apart = tiny(num_layers=4, loop=loop, dtype="float32")
    gathered = apart.clone(loop=dataclasses.replace(loop, gathered=True))

    def result(model, *, placed: bool = True):
        run = _logits_and_gradients(model)

        @as_given
        def ran(tree, ids, cotangent):
            # Run as given (`as_given`): placed on the mesh and traced under its layout outside any jit.
            if not placed:
                return jax.jit(run)(tree, ids, cotangent)
            tree = jax.device_put(tree, layout.shardings(mesh, tree))
            with jax.set_mesh(mesh), nn.logical_axis_rules(DEFAULT_RULES), placing(layout):
                return jax.jit(run)(tree, ids, cotangent)
        return ran

    draw = with_logit_cotangent(drawn(apart, 16, 8), VOCAB, 12722)
    assert_as_exact(result(gathered), result(apart), draw, "a gathered loop's logits and gradients",
                    seeds=SEEDS['gathered'], truth_fn=result(apart.clone(dtype=jnp.float64), placed=False))


@pytest.mark.mesh(devices=8)
@pytest.mark.parametrize("placed", ["within", "returned"])
@pytest.mark.parametrize("sum_", ["reduced", "unreduced"])
def test_a_sum_a_gathered_region_writes_out_is_placed_back_taken(sum_, placed):
    """A value a gathered loop's Explicit region (`sharding.explicit_over`) writes out as a pass's sown value
    is (`sharding.typed_on`), whose placement carries a sum over the FSDP axis the step's mesh leaves Auto, is
    placed back on that mesh with the sum taken: a matrix gathered reduced (`gathered_over`), the copy it
    is; a product's partial sums over the axis (`unreduced`), their total. Its sum over an Auto axis is no
    placement there, which JAX refused, with its kind too where no axis was left (the row 12849 review):
    placed back within the region, as a pass's sown value is, or returned from it, `explicit_over` placing
    it back outside the region's mesh."""
    from dew.nn.sharding import explicit_over, gathered_over, typed_on
    from dew.training import MeshSpec

    mesh = MeshSpec(fsdp=8).build(jax.devices()[:8])
    weight = np.arange(64, dtype=np.float32).reshape(16, 4)
    # Whole numbers, whose products and sums float32 holds exactly in any order.
    columns = np.arange(32, dtype=np.float32).reshape(8, 4)
    with jax.set_mesh(mesh):
        held = jax.device_put(weight, jax.sharding.PartitionSpec("fsdp"))
        rows = jax.device_put(columns, jax.sharding.PartitionSpec("fsdp"))
        outer = jax.sharding.get_abstract_mesh()

        def inside(rows):
            if sum_ == "reduced":
                return gathered_over(held, jax.sharding.PartitionSpec("fsdp"), {"fsdp"})
            # Each device's rows' product, unreduced over the axis that splits them.
            return jnp.einsum("bd,be->de", rows, rows,
                              out_sharding=jax.sharding.PartitionSpec(unreduced={"fsdp"}))

        def region(rows):
            return explicit_over(lambda rows: typed_on(inside(rows), outer) if placed == "within"
                                 else inside(rows), rows)
        out = jax.jit(region)(rows)
    expected = weight if sum_ == "reduced" else columns.T @ columns
    np.testing.assert_array_equal(np.asarray(out), expected)


def test_a_gathered_loop_traced_under_no_layout_is_the_loop():
    """Under no traced layout (an initialization, a server's forward), a gathered loop reads its block where
    it lies: its program is the plain loop's, equation for equation (`Loop.gathered`)."""
    programs = []
    for gathered in (False, True):
        model, gradient = _gathered_case(gathered=gathered, remat=False)
        variables, ids = model_draw(model, (2, 12), VOCAB)(0)
        programs.append(str(jax.make_jaxpr(gradient)(variables, ids, jnp.ones((2, 12, VOCAB)))))
    assert programs[0] == programs[1]


@pytest.mark.mesh(devices=8)
def test_a_gathered_loop_on_one_fsdp_device_is_the_loop():
    """On a mesh whose FSDP axis holds one device (data parallel alone), a gathered loop lowers to the
    plain loop's program, operation for operation (`Loop.gathered`: nothing to gather, no scope lifted for
    it)."""
    from dew.distributed.placement import Layout
    from dew.mesh import DEFAULT_RULES
    from dew.nn.sharding import placing
    from dew.training import MeshSpec

    mesh = MeshSpec().build(jax.devices()[:8])
    layout = Layout(min_shard=1)
    programs = []
    for gathered in (False, True):
        model, gradient = _gathered_case(gathered=gathered, remat=False)
        variables, ids = model_draw(model, (8, 12), VOCAB)(0)
        variables = jax.device_put(variables, layout.shardings(mesh, variables))
        with jax.set_mesh(mesh), nn.logical_axis_rules(DEFAULT_RULES), placing(layout):
            programs.append(jax.jit(gradient).lower(variables, ids, jnp.ones((8, 12, VOCAB))).as_text())
    assert programs[0] == programs[1]
