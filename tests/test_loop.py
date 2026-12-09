"""A looped stack (`Loop`): passes that share the layers' parameters, each
with its own entries in the decode cache. A loop computes the stack it
unrolls to as that stack does, to the bit; decoding, scanned runs and
checkpointed passes, which compute it another way, are on par with it from
float64 over drawn models and tokens (check 1)."""

import contextlib
import dataclasses
import functools
import json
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
    with_logit_cotangent,
)
from reference_error import assert_as_exact, dew_path, widened, with_gradients

from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.backbones.decoder_stack import Loop
from dew.nn.backbones.embeddings import prepared_embeddings
from dew.nn.backbones.layer_names import group_layers
from dew.nn.inspection import QK
from dew.nn.pass_rules import Matrix, ResidualReads, TimeReads, theta_moved
from dew.objectives.base import Step
from dew.objectives.lm import LMObjective
from dew.optim import QKClipState, scale_by_qk_clip

VOCAB = 37


def tiny(**overrides):
    return CausalTransformer(**{"vocab_size": VOCAB, **TINY_DECODER,
                                "tie_embeddings": False, "loop": Loop(3, exit_gate=True), **overrides})


def tokens(rng, length=12, rows=2):
    return jax.random.randint(rng, (rows, length), 0, VOCAB)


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

    def reaches(outputs, inputs):
        """The cut's reach on each of the gate's own draws: the embeddings train only where no cut holds
        them, and the looped block's layers train either way."""
        gradients = outputs['gradients']['params']
        assert bool(jnp.any(gradients['embed_tokens']['embedding'])) == (backprop_steps is None)
        assert bool(jnp.any(gradients['layers_1']['mlp']['down_proj']['kernel']))

    # Eight rows of sixteen tokens: a norm's scale sums its gradient over enough of them to resolve.
    draw = with_logit_cotangent(drawn(plain, 16, 8), VOCAB, 0x100)
    assert_as_exact(result(checkpointed), dew_path(result(plain)), draw,
                    f'{stack_scan} {backprop_steps} checkpointed', seeds=marked_seeds(request),
                    truth_fn=result(plain.clone(dtype=jnp.float64)), held=reaches)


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

    def moves(outputs, inputs):
        """θ drawn at zero, and its own gradient nonzero, on each of the gate's own draws."""
        assert not np.any(np.asarray(inputs[0]["params"]["loop_theta"]))
        assert np.any(np.asarray(outputs["gradients"]["params"]["loop_theta"]) != 0)

    assert_as_exact(_results(looped.apply), dew_path(decoder(jnp.float32)), draw,
                    f"an implicit loop of {steps}", seeds=IMPLICIT_SEEDS[steps],
                    truth_fn=decoder(jnp.float64), held=moves)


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
        if isinstance(loop.rule, Matrix):
            # `Matrix`'s Δ, the pass's own row where θ holds rows, mixing the channels of h - a.
            delta = module.loop_rule["delta"]
            z = z + (h - a) @ (delta if loop.theta_passes is None else delta[step - 1])
        h = module.stack(z, span=(first, end), **inputs) + (a - z)
    return module.logits_from_hidden(module.norm(module.stack(h, span=(end, module.num_layers), **inputs)))


@attending("reference")
@pytest.mark.parametrize("name, steps, loop", [("two passes", 2, {}),
                                               ("three passes, the last trained", 3, {"backprop_steps": 1})],
                         ids=["two passes", "the last trained"])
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

    assert_as_exact(_results(looped.apply), dew_path(_results(unrolled(looped))), draw, name,
                    seeds=THETA_SEEDS[name], truth_fn=_results(unrolled(looped.clone(dtype=jnp.float64))))


RULE_SEEDS = 8
"""Check 1's declared seeds for an implicit loop under a later pass's rule against its method unrolled
here."""
RULE_TOKENS = (8, 32)
"""Each draw's rows of tokens: eight of 32. At eight of 16 Qwen 3.5's few-element delta-net leaves (A_log and
dt_bias, a head's one each) held a per-draw error of a handful of roundings, heavy-tailed on AMD hosts past
what more draws resolve; larger draws pool it."""


def _ruled(steps: int, **loop):
    """`_qwen35`'s implicit loop of `steps` passes entering each later pass by `Matrix` (`Loop.rule`)."""
    looped = _qwen35(steps, **loop)
    return looped.with_loop(dataclasses.replace(looped.loop, rule=Matrix()))


def test_a_rule_drawn_enters_each_later_pass_as_the_theta_method_does():
    """A loop's later-pass rule (`Loop.rule`, row 15375), drawn, leaves the decoder computing what its loop
    did before (`Matrix`'s Δ at zero): at a θ off zero its logits are the θ-method's own over the same
    parameters, and Δ's gradient is nonzero, so a step moves the rule off it; a rule is an implicit loop's
    alone, and a run's record of its loop rebuilds it."""
    from dew.registry import from_record, to_record

    plain, ruled = _qwen35(2), _ruled(2)
    rng = np.random.default_rng(0x15375)
    ids = jnp.asarray(rng.integers(0, ruled.vocab_size, (2, 12)), jnp.int32)
    variables = ruled.init(jax.random.key(0), ids)
    params = {**variables["params"],
              "loop_theta": jnp.asarray(rng.uniform(0.1, 0.9, ruled.emb_features), jnp.float32)}
    variables = {**variables, "params": params}
    held = {**variables, "params": {name: leaf for name, leaf in params.items() if name != "loop_rule_delta"}}
    np.testing.assert_array_equal(ruled.apply(variables, ids), plain.apply(held, ids))
    assert params["loop_rule_delta"].shape == (ruled.emb_features, ruled.emb_features)
    def loss(params):
        return jnp.sum(ruled.apply({**variables, "params": params}, ids) ** 2)

    gradient = jax.grad(loss)(params)
    assert np.any(np.asarray(gradient["loop_rule_delta"]) != 0)
    with pytest.raises(ValueError):
        Loop(2, step_norm=False, rule=Matrix())
    assert from_record(Loop, to_record(ruled.loop, Loop)) == ruled.loop


@attending("reference")
@pytest.mark.parametrize("name, steps, loop", [("two passes", 2, {}), ("three passes", 3, {}),
                                               ("a row each of three", 3, {"theta_passes": 3})],
                         ids=["two passes", "three passes", "rows"])
def test_an_implicit_loop_under_a_rule_takes_its_method(name, steps, loop):
    """Qwen 3.5 with an implicit loop entering each later pass by `Matrix` at a drawn θ and Δ: its logits,
    and the gradient of every parameter, Δ's and θ's among them, on par with the rule unrolled pass by pass
    from the stack's own spans (`_theta_method`, `a + (h - a)(diag θ + Δ)`; check 1 against it in float64),
    its later passes traced alone (two) or scanned (three), each its own θ and Δ row where θ holds one
    (`theta_passes`): the loop's driver hands a rule's parameters to each pass as it hands θ."""
    ruled = _ruled(steps, **loop)
    vocab, width = ruled.vocab_size, ruled.emb_features
    rows = () if ruled.loop.theta_passes is None else (ruled.loop.theta_passes - 1,)
    drawn = with_logit_cotangent(model_draw(ruled, RULE_TOKENS, vocab), vocab, 0x15375 + steps)

    def draw(seed):
        variables, ids, cotangent = drawn(seed)
        rng = np.random.default_rng([0x15376, seed])
        theta = rng.uniform(0.1, 0.9, (*rows, width))
        delta = rng.standard_normal((*rows, width, width)) * 0.3 / np.sqrt(width)
        params = {**variables["params"], "loop_theta": jnp.asarray(theta, jnp.float32),
                  "loop_rule_delta": jnp.asarray(delta, jnp.float32)}
        return {**variables, "params": params}, ids, cotangent

    def unrolled(model):
        return lambda variables, ids: model.apply(variables, ids, method=_theta_method)

    assert_as_exact(_results(ruled.apply), dew_path(_results(unrolled(ruled))), draw, f"a rule over {name}",
                    seeds=RULE_SEEDS, truth_fn=_results(unrolled(ruled.clone(dtype=jnp.float64))))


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

    def reads(outputs, inputs):
        """θ's two rows on each of the gate's own draws, the first trained and the second only where a
        third pass reads it."""
        assert inputs[0]["params"]["loop_theta"].shape == (2, looped.emb_features)
        gradient = np.asarray(outputs["gradients"]["params"]["loop_theta"])
        assert np.any(gradient[0] != 0)
        assert np.any(gradient[1] != 0) == (steps == 3)

    # Its unrolled form is Dew's own (`dew_path`): an invariance claim, held against it compiled alike.
    assert_as_exact(_results(looped.apply), dew_path(_results(unrolled(looped))), draw,
                    f"a θ per pass at {steps}",
                    seeds=PER_PASS_SEEDS, truth_fn=_results(unrolled(looped.clone(dtype=jnp.float64))),
                    held=reads)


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


def test_an_implicit_loops_theta_starts_where_the_loop_says_and_a_held_theta_stays():
    """An implicit loop's θ starting value (`Loop.theta_init`, row 15398): a decoder drawn whole draws every
    channel of θ at it, in float32, every row where θ holds one a later pass (`theta_passes`); a decoder
    gaining the loop over a loaded source holding no θ draws it there too (`Pretrained.with_model`), and a
    source holding θ keeps its own whatever start a model in its place states; and a resume compares no
    start, which the checkpoint's θ replaces (`differing_records`), where it compares the loop's block."""
    from dew.interop import Pretrained
    from dew.registry import ModelConfig, to_record
    from dew.training.startup import differing_records

    ids = jnp.zeros((2, 8), jnp.int32)
    for theta_passes, rows in ((None, ()), (3, (2,))):
        drawn_whole = tiny(num_layers=4, dtype="float32", loop=Loop(
            2, step_norm=False, layers=(1, 3), implicit=True, theta_passes=theta_passes, theta_init=0.25))
        theta = np.asarray(drawn_whole.init(jax.random.key(0), ids)["params"]["loop_theta"])
        assert theta.dtype == np.float32 and theta.shape == (*rows, drawn_whole.emb_features)
        assert np.all(theta == 0.25)

    loaded = Pretrained.load(str(QWEN35), dtype="float32")
    looped = loaded.model.with_passes(2, (1, 4), implicit=True)

    def starting(value: float):
        return looped.with_loop(dataclasses.replace(looped.loop, theta_init=value))

    started = loaded.with_model(starting(0.25), key=0)
    assert np.all(np.asarray(started.variables["params"]["loop_theta"]) == 0.25)
    held = started.with_model(starting(0.5), key=1)
    assert np.all(np.asarray(held.variables["params"]["loop_theta"]) == 0.25)

    def record(model) -> dict:
        return {"model": to_record(ModelConfig.from_model(model), ModelConfig)}

    assert differing_records(record(starting(0.25)), record(starting(0.5)), None, None) == []
    assert differing_records(record(starting(0.25)), record(looped.with_passes(layers=(1, 3))), None, None)


def test_a_theta_start_its_storage_cannot_hold_is_refused_and_a_narrow_stream_reads_any_it_holds():
    """An implicit loop's θ start past float32's range, θ's storage, is refused where the loop is made
    (`Loop.theta_init`, row 15678): drawn, it was infinite, and the empty block's zero difference turned the
    logits to NaN. A start float32 holds and a float16 stream does not (1e5) reads at θ's storage
    (`theta_moved`), by the θ-method and by a rule (`Matrix`), drawn at one pass and run at two, so the empty
    block's logits are finite; so are they under a rule's Δ of 1e5, which `Matrix` reads at its float32
    storage and casts once its product is formed (train 1654's review); a θ the stream holds is read in it,
    its product bit for bit as written."""
    with pytest.raises(ValueError):
        Loop(2, layers=(0, 0), implicit=True, step_norm=False, theta_init=1e39)
    ids = jnp.zeros((2, 8), jnp.int32)
    for rule in (None, Matrix()):
        loop = Loop(1, layers=(0, 0), implicit=True, step_norm=False, theta_init=1e5, theta_passes=2,
                    rule=rule)
        model = tiny(num_layers=2, dtype="float16", loop=loop)
        tree = nn.unbox(model.init(jax.random.key(0), ids))
        if rule is not None:
            delta = jnp.full_like(tree["params"]["loop_rule_delta"], 1e5)
            tree = {**tree, "params": {**tree["params"], "loop_rule_delta": delta}}
        twice = model.clone(loop=dataclasses.replace(loop, steps=2))
        assert np.isfinite(np.asarray(twice.apply(tree, ids), np.float32)).all()
    theta, moved = jnp.asarray([1.0004, 1e5], jnp.float32), jnp.asarray([1.5, 0.0], jnp.float16)
    as_written = theta[0].astype(jnp.float16) * moved[0]
    product, backward = jax.vjp(theta_moved, theta, moved)
    np.testing.assert_array_equal(product, jnp.stack([as_written, jnp.float16(0)]))
    for gradient in backward(jnp.full((2,), 0.25, jnp.float16)):
        assert np.isfinite(np.asarray(gradient, np.float32)).all()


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
                    dew_path(prefixes_forward(looped, prompt)), draw,
                    "an exiting loop's decode", seeds=EXITING_SEEDS["decode"],
                    truth_fn=whole_pass(looped.clone(dtype=jnp.float64)))
    variables, ids = draw(0)
    _, cache = decoded(looped, variables, ids, prompt)
    assert cached_layers(cache) == list(range(4 + 2 * 2 + 2 * 1))


COUNTED_SEEDS = 16
"""Check 1's declared seeds for a count of passes given per call against a loop of that many, sized by
`seeds_for` paired on an AMD host, the most a host asked."""
COUNTED_TOKENS = (16, 16)
"""Each draw's rows and their length: 16 of 16, where eight of 16 left a whole stack gated over four passes
unresolved on AMD hosts; larger draws resolve it, and found the counted loop's exit gate apart (row 15977)."""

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


@pytest.mark.parametrize(("name", "count"), [(name, count) for name, count in zip(
    sorted(COUNTED), (1, 2, COUNTED_CAP), strict=True)] + [(sorted(COUNTED)[1], COUNTED_CAP)])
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
    plain = with_logit_cotangent(drawn(capped, *COUNTED_TOKENS), VOCAB, 0x7C0)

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


def test_a_looped_decoder_states_what_its_gathered_passes_read():
    """A decoder looping one block answers the planner's gathering (`LoopGathering`): its loop's
    `gathered`, the layers its passes run, and which parameters they read gathered
    whole: the block's layers, as their own or as a run within it, and its final norm where a pass norms its
    state with it; the prelude's layers and its embedding not, but every leaf of the decoder's own where every
    pass exits through the coda. A decoder with no loop, or a loop of blocks, gathers none; nor a loop passing
    messages, stated or planned (`looping.gatherable`: a plan gathering one failed its trace, train 1655)."""
    from dew.nn.backbones.looping import gatherable
    from dew.nn.cross_pass import CrossPass
    from dew.nn.protocols import LoopGathering

    model = tiny(num_layers=4, loop=Loop(3, layers=(1, 3)))
    assert isinstance(model, LoopGathering) and model.loop_gathered() is False
    assert model.gathered_span() == (1, 3)
    read = [path for path in (("layers_1", "mlp", "up_proj", "kernel"), ("layers_1_2", "attn", "q", "kernel"),
                              ("layers_0", "mlp", "up_proj", "kernel"), ("layers_3", "norm", "scale"),
                              ("norm", "scale"), ("embed_tokens", "embedding")) if model.gathered_reads(path)]
    assert read == [("layers_1", "mlp", "up_proj", "kernel"), ("layers_1_2", "attn", "q", "kernel"),
                    ("norm", "scale")]
    exiting = model.with_loop(Loop(3, layers=(1, 3), exits=True))
    assert exiting.gathered_span() == (1, 4) and exiting.gathered_reads(("embed_tokens", "embedding"))
    assert tiny(loop=None).loop_gathered() is None
    # A loop passing messages gathers none, stated or planned: its merges' depth queries are products of
    # two of its parameters alone, which a gathered copy cannot type.
    messages = CrossPass(block_size=2, rank=4)
    with pytest.raises(ValueError):
        Loop(3, layers=(1, 3), step_norm=False, messages=messages, gathered=True)
    passing = tiny(num_layers=4, loop=Loop(3, layers=(1, 3), step_norm=False, messages=messages))
    variables = passing.init(jax.random.key(0), jnp.zeros((1, 4), jnp.int32))
    assert not gatherable(passing.loop, variables, passing.gathered_span(), fsdp=2)
    assert gatherable(model.loop, model.init(jax.random.key(0), jnp.zeros((1, 4), jnp.int32)),
                      model.gathered_span(), fsdp=2)


@pytest.mark.parametrize("rule", [None, ResidualReads(1, TimeReads(3))],
                         ids=["by state", "by residual reads"])
def test_a_looped_fsdp_step_reduces_each_layers_gradients_once_where_its_passes_read_it_gathered(rule):
    """A looped training step under FSDP (four CPU devices) whose passes read their block gathered
    (`Loop.gathered`) reduces no more of its layers' matrix gradients than the same decoder run once: each
    layer's once, its passes' partial sums summed before. Reading it sharded, its passes reduce their own
    besides, each layer's gradient every pass (row 15418). Counted as the matrices' gradients the compiled
    step's reductions over more than one device carry, each array of rank two of each all-reduce or
    reduce-scatter (XLA's combiner may join several in one; a layer its decoder stack ties reduce-scatters
    its own per shard, `sharding.tied_at_layer`): a norm's scale, of rank one, read by each pass apart, is
    reduced each pass either way, and an activation's cotangent is of rank three. A loop of residual reads
    gathers alike, its reads' parameters held replicated (`looping.summed_reads`): a product of them and a
    pass's weights alone, which a reduced copy failed to type, each pass reducing its rank-one gradient."""
    import optax
    from token_support import repeated_token_batch

    from dew.distributed.batches import shard_batch
    from dew.telemetry.instrumentation import hlo_instructions
    from dew.training import Layout, MeshSpec, Trainer, TrainerAdvanced

    def reductions(loop: Loop | None) -> int:
        mesh = MeshSpec(fsdp=4)
        advanced = TrainerAdvanced(layout=Layout(min_shard=1))
        trainer = Trainer(LMObjective(tiny(num_layers=4, loop=loop), 16), optax.adam(1e-3),
                          key=jax.random.key(0), mesh=mesh, advanced=advanced, checkpoints=None, tracker=None)
        trainer.device_mesh = mesh.build(jax.devices()[:4])
        state, _, _ = trainer.place()
        trainer.compile(state, shard_batch(trainer.device_mesh, next(repeated_token_batch(VOCAB, 8, 17))))
        assert trainer.executable is not None
        return sum(sum(len(shape) == 2 for shape in instruction.shapes)
                   for instruction in hlo_instructions(trainer.executable).values()
                   if {"all-reduce", "reduce-scatter"} & {instruction.op, *instruction.fused}
                   and not (instruction.groups and all(len(group) == 1 for group in instruction.groups)))

    stated = {} if rule is None else {"step_norm": False, "rule": rule}
    loop = functools.partial(Loop, 3, layers=(1, 3), **stated)
    once, gathered, sharded = reductions(None), reductions(loop(gathered=True)), reductions(loop())
    assert gathered <= once < sharded, (gathered, once, sharded)


@pytest.mark.mesh(devices=8)
def test_a_handed_copys_gradient_is_each_devices_own_partial_sum_and_moves_nothing():
    """A matrix's copy handed whole on each device of the FSDP axis, stacked over it (`looping.handed_copy`),
    read in a gathered loop's Explicit region (`sharding.handed_over`) computes a product over rows the axis
    splits as the matrix gathered does (`gathered_over`); its gradient is each device's own partial sum, its
    own rows' share, stacked as the copy is, which summed is the matrix's gradient. Its step moves nothing,
    where reading it gathered gathers it and reduces its gradient. A copy stacked over other devices than the
    axis's is refused. Whole numbers, which float32 holds exactly in any order."""
    from dew.nn.backbones.looping import handed_copy
    from dew.nn.sharding import explicit_over, gathered_over, handed_over
    from dew.telemetry.instrumentation import hlo_instructions
    from dew.training import MeshSpec

    mesh = MeshSpec(fsdp=8).build(jax.devices()[:8])
    weight = np.arange(64, dtype=np.float32).reshape(16, 4)
    rows = np.arange(128, dtype=np.float32).reshape(8, 16) % 7
    whole = jax.sharding.PartitionSpec("fsdp")

    def product(read):
        def loss(held, rows):
            return jnp.sum(explicit_over(lambda rows: rows @ read(held), rows))
        return jax.jit(jax.grad(loss))

    def moves(step, *operands):
        return [instruction.op for instruction in hlo_instructions(step.lower(*operands).compile()).values()
                if {"all-gather", "reduce-scatter", "all-reduce"} & {instruction.op, *instruction.fused}
                and not (instruction.groups and all(len(group) == 1 for group in instruction.groups))]

    with jax.set_mesh(mesh):
        held, placed = jax.device_put(weight, whole), jax.device_put(rows, whole)
        copy = jax.jit(lambda held: handed_copy(held, {"fsdp"}, mesh))(held)
        handed = product(lambda copy: handed_over(copy, {"fsdp"}))
        gathered = product(lambda held: gathered_over(held, whole, {"fsdp"}))
        partials, total = handed(copy, placed), gathered(held, placed)
        assert not moves(handed, copy, placed) and moves(gathered, held, placed)
        with pytest.raises(ValueError):
            handed(copy[:4], placed)
    assert partials.shape == (8, 16, 4) and partials.sharding.spec[0] in ("fsdp", ("fsdp",))
    np.testing.assert_array_equal(np.asarray(partials), np.broadcast_to(rows[:, :, None], (8, 16, 4)))
    np.testing.assert_array_equal(np.asarray(partials).sum(axis=0), np.asarray(total))


@pytest.mark.mesh(devices=4)
def test_a_gathered_loop_reads_the_copies_of_its_matrices_its_caller_hands():
    """A gathered loop's step handed copies of its block's matrices (`GATHERED_COPY`, `looping.handed_copy`)
    reads them in place of gathering the matrices: it moves none of them, forward or back, where the step
    gathering them gathers and reduces each; the gradient of each matrix itself is zero, its passes'
    reaching the copy as each device's partial sum, stacked over the FSDP axis's four devices. A copy of a
    leaf its passes do not sum (a norm's scale, reduced each pass) is refused."""
    from dew.batch import unboxed
    from dew.distributed.placement import Layout
    from dew.mesh import DEFAULT_RULES
    from dew.nn.backbones.looping import handed_copy
    from dew.nn.protocols import GATHERED_COPY
    from dew.nn.sharding import placing
    from dew.telemetry.instrumentation import hlo_instructions
    from dew.training import MeshSpec

    model = tiny(num_layers=4, loop=Loop(3, layers=(1, 3), gathered=True))
    mesh, layout = MeshSpec(fsdp=4).build(jax.devices()[:4]), Layout(min_shard=1)
    ids = tokens(jax.random.key(1), rows=4)

    def loss(params, copies):
        logits = model.apply({"params": params, GATHERED_COPY: copies}, ids)
        assert isinstance(logits, jax.Array)
        return jnp.sum(logits.astype(jnp.float32) ** 2)

    def moved(step, *operands):
        # The arrays of rank two and more the step's collectives over more than one device carry.
        return sum(sum(len(shape) >= 2 for shape in instruction.shapes)
                   for instruction in hlo_instructions(step.lower(*operands).compile()).values()
                   if {"all-gather", "reduce-scatter", "all-reduce"} & {instruction.op, *instruction.fused}
                   and not (instruction.groups and all(len(group) == 1 for group in instruction.groups)))

    params = unboxed(model.init(jax.random.key(0), ids)["params"])
    with jax.set_mesh(mesh), nn.logical_axis_rules(DEFAULT_RULES), placing(layout):
        params = jax.tree_util.tree_map_with_path(lambda path, leaf: jax.device_put(leaf, layout.leaf_spec(
            mesh, (jax.tree_util.DictKey("params"), *path), leaf)), params)
        summed = {tuple(str(key.key) for key in path): leaf
                  for path, leaf in jax.tree_util.tree_leaves_with_path(params)
                  if model.summed_reads(tuple(str(key.key) for key in path), leaf.ndim)}
        copies = {}
        for path, leaf in summed.items():
            functools.reduce(lambda tree, key: tree.setdefault(key, {}), path[:-1], copies)[path[-1]] = (
                jax.jit(lambda leaf: handed_copy(leaf, {"fsdp"}, mesh))(leaf))
        step = jax.jit(jax.grad(loss, argnums=(0, 1)))
        gradients, copied = step(params, copies)
        assert moved(step, params, {}) - moved(step, params, copies) >= 2 * len(summed)
        with pytest.raises(ValueError):
            step(params, {**copies, "norm": {"scale": jnp.zeros((4, 32))}})
    assert len(summed) >= 4
    for path, leaf in summed.items():
        assert not np.any(functools.reduce(lambda tree, key: tree[key], path, gradients))
        assert functools.reduce(lambda tree, key: tree[key], path, copied).shape == (4, *leaf.shape)


UNROLLED_SEEDS = 8
"""A training step's passes run apart against the scan an inference runs them under: one computation in
two programs, whose errors from float64 pair draw by draw (each pass's gradient summed in another order),
resolved at the fewest seeds (`FEWEST_SEEDS`)."""


@attending("reference")
@pytest.mark.parametrize("form", ["plain", "adapted"])
def test_a_training_steps_later_passes_stack_no_residuals_and_compute_what_the_scan_computed(form):
    """A training step runs each later pass of a loop as its own call of one program (`looping._Passes.once`):
    its compiled program holds no dynamic-update-slice within the passes' loop, where the scan copied each
    pass's saved residuals into a stack a pass long and back out; and its logits and gradients are on par
    with the scanned passes' (an inference's, `train=False`, its gradients each pass's summed in the scan's
    order), check 1 against float64, the decoder plain or adapted (LoRA on a projection the passes repeat,
    its base held apart)."""
    from dew.lora import LoRA
    from dew.telemetry.instrumentation import hlo_instructions

    loop = Loop(3, layers=(1, 3))
    plain = tiny(num_layers=4, loop=loop, dtype="float32")
    if form == "adapted":
        plain = LoRA(rank=2, modules=("q_proj",)).apply(
            plain, plain.init(jax.random.key(0), jnp.zeros((8, 16), jnp.int32)), key=0).model

    def step(model, *, train: bool):
        def run(tree, ids, cotangent):
            pulled = with_gradients(lambda tree: model.apply(tree, ids, train=train))
            logits, gradients = pulled(tree, cotangent)
            return {"logits": logits, "gradients": gradients}
        return jax.jit(run)

    draw = with_logit_cotangent(drawn(plain, 16, 8), VOCAB, 0x200)
    compiled = step(plain, train=True).lower(*draw(0)).compile()
    stacked = [name for name, instruction in hlo_instructions(compiled).items()
               if "dynamic-update-slice" in {instruction.op, *instruction.fused}
               and any("looped/while" in traced for traced in instruction.traced)]
    assert not stacked, stacked[:3]
    assert_as_exact(step(plain, train=True), dew_path(step(plain, train=False)), draw,
                    "a training step's passes apart",
                    seeds=UNROLLED_SEEDS, truth_fn=step(plain.clone(dtype=jnp.float64), train=True))


def _first_layer_traces(function, *args) -> int:
    """How many times a trace of `function(*args)` calls the block's first layer (`layers_1`), by Flax's own
    interception of module calls."""
    calls = []

    def counted(next_fun, args, kwargs, context):
        if context.method_name == "__call__" and context.module.name == "layers_1":
            calls.append(context.module.name)
        return next_fun(*args, **kwargs)
    with nn.intercept_methods(counted):
        jax.make_jaxpr(function)(*args)
    return len(calls)


@pytest.mark.parametrize("form", ["plain", "adapted", "watched"])
def test_a_training_step_traces_its_later_passes_once(form):
    """A training step's later passes, six of a seven-pass loop, are each a call of one program traced once
    for them all (`looping._Passes.once`), the decoder plain, adapted (LoRA on a projection the passes
    repeat, its base held apart: the 1660 shape) or its MLPs watched (each pass's call sowing afresh, its
    sows set after the call): a trace of the step calls the block's first layer twice, its first pass and
    the later passes' one trace, where each pass traced the block anew (train 1656: a seven-pass step
    traced it six times); the watched MLPs' sows reach the step."""
    from dew.lora import LoRA
    from dew.nn.inspection import INSPECTED, watching

    ids = jnp.zeros((2, 8), jnp.int32)
    model = tiny(num_layers=4, loop=Loop(7, layers=(1, 3)), dtype="float32")
    tree = model.init(jax.random.key(0), ids)
    if form == "adapted":
        adapted = LoRA(rank=2, modules=("q_proj",)).apply(model, tree, key=0)
        model, tree = adapted.model, adapted.variables
    mutable = [INSPECTED] if form == "watched" else False

    def step(tree):
        return model.apply(tree, ids, train=True, mutable=mutable)

    with watching(("*MLP",)) if form == "watched" else contextlib.nullcontext():
        assert _first_layer_traces(step, tree) == 2
        if form == "watched":
            _, sown = jax.eval_shape(step, tree)
            watched = [jax.tree_util.keystr(path) for path, _ in
                       jax.tree_util.tree_leaves_with_path(sown[INSPECTED])]
            assert any("layers_1" in name for name in watched), watched[:8]


def test_a_training_step_rounding_its_gradients_stochastically_traces_each_later_pass_apart():
    """A training step whose quantized products round their gradients stochastically (Qwix's
    `stochastic_rounding` stream, `Quantization.bwd_stochastic_rounding`) draws its rounding in every pass,
    its later passes traced apart (`looping._Passes.fixed`), where one program's call would draw from no
    stream: a trace of the step calls the block's first layer once a pass, and the step's gradients are the
    same at one rounding key and other at another. A step rounding its head's gradients alone, its block
    drawing dropout, keeps the block's scan, whose split of the step's key a saved run's exact resume draws
    its masks by (row 15682): its compiled program holds the passes' loop (row 15800's review: the policy's
    rounding anywhere traced the passes apart, drawing other masks)."""
    pytest.importorskip("qwix")
    from dew.objectives.base import training_rngs
    from dew.quantization import Quantization
    from dew.telemetry.instrumentation import hlo_instructions

    model = tiny(num_layers=4, loop=Loop(3, layers=(1, 3)), dtype="float32")
    ids = jax.random.randint(jax.random.key(3), (2, 8), 0, VOCAB)
    tree = nn.unbox(model.init(jax.random.key(0), ids))

    def rounding(patterns: tuple[str, ...]) -> Quantization:
        return Quantization(patterns=patterns, bwd_qtype="int8", bwd_stochastic_rounding="uniform")

    def gradients(quantized, tree, key):
        def loss(tree):
            return jnp.sum(jnp.square(quantized.apply(tree, ids, train=True, rngs=training_rngs(key))))
        return jax.grad(loss)(tree)
    rounded = functools.partial(gradients, rounding((".*_proj",)).apply(model), tree)
    assert _first_layer_traces(rounded, jax.random.key(1)) == model.loop.steps
    stepped = jax.jit(rounded)
    first, again, other = (jax.tree.leaves(stepped(jax.random.key(seed))) for seed in (1, 1, 2))
    for one, two in zip(first, again, strict=True):
        np.testing.assert_array_equal(one, two)
    assert any(not np.array_equal(one, two) for one, two in zip(first, other, strict=True))
    dropped = tiny(num_layers=4, loop=model.loop, dtype="float32", attention_dropout_rate=0.1)
    head = functools.partial(gradients, rounding(("lm_head",)).apply(dropped),
                             nn.unbox(dropped.init(jax.random.key(0), ids)))
    compiled = jax.jit(head).lower(jax.random.key(1)).compile()
    assert any("looped/while" in traced for instruction in hlo_instructions(compiled).values()
               for traced in instruction.traced)


def test_a_training_step_drawing_dropout_masks_keeps_its_passes_under_the_scan():
    """A training step whose block draws dropout masks, its own or an adapter's branches' on a projection
    the passes repeat (`LoRA.dropout`, the adapter on the decoder or on a multimodal wrapper holding it),
    keeps its later passes under the scan, whose split of the step's key (Linen's `split_rngs`, which no
    public form reproduces) a saved run's exact resume draws its masks by (row 15682): its compiled program
    holds the passes' loop, and the same key draws the same masks, the same logits bit for bit, another
    key others. A step drawing none traces each later pass on its own, its program holding no such loop."""
    from block_support import wrapped

    from dew.lora import LoRA
    from dew.telemetry.instrumentation import hlo_instructions

    loop = Loop(3, layers=(1, 3))
    ids = jnp.asarray(np.random.default_rng(15682).integers(0, VOCAB, (2, 8)), jnp.int32)

    def scanned(model, tree=None, *, drawing: bool = True) -> bool:
        tree = model.init(jax.random.key(0), ids) if tree is None else tree
        step = jax.jit(lambda tree, key: model.apply(tree, ids, train=True, rngs={"dropout": key}))
        compiled = step.lower(tree, jax.random.key(1)).compile()
        once, again, other = (np.asarray(step(tree, jax.random.key(seed))) for seed in (1, 1, 2))
        np.testing.assert_array_equal(once, again)
        # Another key draws other masks where the step draws any; none moves a step drawing none.
        assert np.array_equal(once, other) is not drawing
        return any("looped/while" in traced for instruction in hlo_instructions(compiled).values()
                   for traced in instruction.traced)

    def adapted(model):
        return LoRA(rank=2, modules=("q_proj",), dropout=0.1).apply(model, model.init(jax.random.key(0), ids),
                                                                  key=0)

    plain = tiny(num_layers=4, loop=loop, dtype="float32")
    assert scanned(tiny(num_layers=4, loop=loop, dtype="float32", attention_dropout_rate=0.1))
    for adapter in (adapted(plain), adapted(wrapped(plain))):
        # Its factors off their zero start, so its branches' masks move what it computes.
        factors = jax.tree.map(lambda leaf: leaf + 0.1, adapter.variables["params"])
        assert scanned(adapter.model, {**adapter.variables, "params": factors})
    assert not scanned(plain, drawing=False)


def _logits_and_gradients(model):
    """`model`'s training logits and the gradient of a cotangent on them, a function of its variables, its
    tokens and that cotangent: what a site comparing two ways of running a loop holds on par."""
    def run(tree, ids, cotangent):
        pulled = with_gradients(lambda tree: model.apply(tree, ids, train=True))
        logits, gradients = pulled(tree, cotangent)
        return {'logits': logits, 'gradients': gradients}
    return run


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


@pytest.mark.parametrize("loop", [
    lambda steps: Loop(steps, layers=(1, 3), exit_gate=True, exit_threshold=0.5),
    lambda steps: Loop(steps + 1, step_norm=False, sampler="euler", rule=ResidualReads(1, TimeReads(3))),
    lambda steps: Loop(2 * steps + 1, step_norm=False, sampler="heun", rule=ResidualReads(1, TimeReads(3))),
    lambda steps: Loop(steps + 1, step_norm=False, sampler="rising", rule=ResidualReads(1, TimeReads(3))),
], ids=["stopping at its threshold", "euler", "heun", "rising"])
def test_a_looped_decoders_program_holds_one_pass_whatever_its_count(loop):
    """A loop stopping at its gate's threshold runs its passes after the first it reads under one scan
    (`_Passes.stop_scanned`), and a residual-read loop's sampler its evaluations (`_Passes.sampled`): an
    inference's lowered program over eight of them is about its program over four, each pass's ops once in
    a loop, where each pass traced alone grew it by a pass, a stop's by its every bucket of rows, nearly
    doubling it (row 16020). A stop's rule reads one logit a pass (`RowStop.rule`), a few ops each."""
    def lowered(steps):
        model = tiny(num_layers=4, loop=loop(steps))
        variables = jax.eval_shape(model.init, jax.random.key(0), jnp.zeros((2, 12), jnp.int32))
        text = jax.jit(model.apply).lower(variables, jnp.zeros((2, 12), jnp.int32)).as_text()
        return text.count(" = "), text.count("stablehlo.while")

    (four, loops), (eight, _) = lowered(4), lowered(8)
    assert loops >= 1 and eight - four < four / 10


def test_a_calls_own_stop_reads_every_exit_it_read_whole():
    """A call's own stop's rule reads the exits its stop has read, whole and in pass order, the last the one
    just read (`RowStop.rule`): a three-pass loop's stop reading after its first and second passes reads
    the first pass's exit states beside the second's at its second read, where it compares them (row
    16028: the loop's threshold's slots of logits alone, handed to every rule, left a rule reading an
    earlier exit's states nothing)."""
    from dew.nn.backbones.loop_stopping import RowStop

    model = tiny(num_layers=4, loop=Loop(3, layers=(1, 3), exit_gate=True))
    ids = jnp.zeros((2, 12), jnp.int32)
    variables = model.init(jax.random.key(0), ids)
    read = []

    def rule(exits):
        read.append([each.states.shape for each in exits])
        earlier = exits[-2].states if len(exits) > 1 else exits[-1].states
        return jnp.all(earlier == exits[-1].states, axis=-1) & False
    model.apply(variables, ids, loop_stop=RowStop(rule, frozenset({1, 2})))
    # The second read's rule traced once a branch its switch traces (`sown_switch`), each alike.
    (first, *second) = read
    assert len(first) == 1 and second and all(each == first * 2 for each in second)
