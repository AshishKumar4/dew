"""Looped stacks share weights, retain separate decode caches and pool gradients across passes."""

import collections
import contextlib
import dataclasses
import functools
import json
import math
from collections.abc import Callable, Mapping
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from flax import linen as nn
from jax.core import ShapedArray
from map_judge import marked_seeds
from model_support import (
    TINY_DECODER,
    attending,
    compiled_apply,
    decode_steps,
    float64_twin,
    model_draw,
    prefixes_forward,
    scanning,
    with_logit_cotangent,
)
from reference_error import assert_as_exact, dew_path, widened, with_gradients
from sharded import between_devices
from token_support import repeated_token_batch, token_rows

from dew.batch import TEXT_KEY
from dew.distributed.batches import shard_batch
from dew.lora import LoRA
from dew.mesh import DEFAULT_RULES
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.backbones.decoder_block import Mixture
from dew.nn.backbones.decoder_stack import Loop
from dew.nn.backbones.embeddings import prepared_embeddings
from dew.nn.backbones.layer_names import group_layers
from dew.nn.cross_pass import CrossPass
from dew.nn.hyper_connections import HyperConnections
from dew.nn.inspection import QK
from dew.nn.kernels import generation
from dew.nn.numerics import Dtypes, Numerics
from dew.nn.pass_rules import Matrix, ResidualReads, TimeReads
from dew.nn.programs import equations, scan_body, scan_counts, shape_of
from dew.nn.sharding import placing
from dew.objectives.base import Step
from dew.objectives.lm import LMObjective
from dew.optim import QKClipState, scale_by_qk_clip
from dew.telemetry.instrumentation import hlo_instructions
from dew.training import Layout, MeshSpec, Trainer

VOCAB = 37


def tiny(**overrides):
    return CausalTransformer(**{"vocab_size": VOCAB, **TINY_DECODER,
                                "tie_embeddings": False, "loop": Loop(3, exit_gate=True), **overrides})


def tokens(rng, length=12, rows=2):
    return jax.random.randint(rng, (rows, length), 0, VOCAB)


def drawn(model, length=12, rows=2):
    """Check 1's draw for `model`: a seed's parameters and `rows` rows of `length` tokens."""
    return model_draw(model, (rows, length), VOCAB)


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


QWEN35 = Path(__file__).with_name("fixtures") / "hf" / "qwen35-tiny"
"""Qwen 3.5's tiny release: three gated delta nets and one attention layer."""

THETA_SEEDS = 8
"""Check 1's declared seeds for an implicit loop against the θ-method unrolled here, under a later pass's
rule or none, sized by `seeds_for` on armada."""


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


RULE_TOKENS = (8, 32)
"""Each draw's rows of tokens under a rule: eight of 32. At eight of 16 Qwen 3.5's few-element delta-net
leaves (A_log and dt_bias, a head's one each) held a per-draw error of a handful of roundings, heavy-tailed on
AMD hosts past what more draws resolve; larger draws pool it."""


def _ruled(steps: int, **loop):
    """`_qwen35`'s implicit loop of `steps` passes entering each later pass by `Matrix` (`Loop.rule`)."""
    looped = _qwen35(steps, **loop)
    return looped.with_loop(dataclasses.replace(looped.loop, rule=Matrix()))


IMPLICIT = {"three passes, the last trained": lambda: _qwen35(3, backprop_steps=1),
            "a theta per pass": lambda: _qwen35(3, theta_passes=3),
            "a theta per pass, two passes of its three": lambda: _qwen35(3, theta_passes=3).with_passes(2),
            "a rule over three passes": lambda: _ruled(3),
            "a rule's row per pass": lambda: _ruled(3, theta_passes=3)}
"""The implicit loops held to the θ-method: a θ and a rule's matrix shared by the later passes or a row each,
one later pass traced alone or more under a scan, the last pass alone trained; and a shortened walk, which
keeps the checkpoint's θ rows and trains only those it reads."""


@attending("reference")
@pytest.mark.parametrize("case", IMPLICIT)
def test_an_implicit_loop_takes_the_theta_method(case):
    """At the same random θ, zero on every fourth draw (the decoder a loop starts as), and optional channel
    mixing Δ, an implicit loop's logits and every parameter's gradient are on par with a pass-by-pass
    evaluation (`_theta_method`), which its float64 truth shares."""
    model = IMPLICIT[case]()
    width, loop = model.emb_features, model.loop
    rows = () if loop.theta_passes is None else (loop.theta_passes - 1,)
    drawn = with_logit_cotangent(model_draw(model, RULE_TOKENS if loop.rule is not None else (8, 16),
                                            model.vocab_size), model.vocab_size, 0x7E7A + loop.steps)

    def draw(seed):
        variables, ids, cotangent = drawn(seed)
        rng = np.random.default_rng([0x7E7B, seed])
        theta = rng.uniform(0.1, 0.9, (*rows, width)) * (seed % 4 != 0)
        params = {**variables["params"], "loop_theta": jnp.asarray(theta, jnp.float32)}
        if loop.rule is not None:
            delta = rng.standard_normal((*rows, width, width)) * 0.3 / np.sqrt(width)
            params["loop_rule_delta"] = jnp.asarray(delta, jnp.float32)
        return {**variables, "params": params}, ids, cotangent

    def reads(outputs, inputs):
        """Each θ row a pass reads takes a gradient, and none past the passes run; at zero θ with no rule,
        where a pass reads nothing of the pass before it, the last pass's row alone."""
        if loop.theta_passes is not None:
            theta, last = np.asarray(inputs[0]["params"]["loop_theta"]), loop.steps - 2
            assert theta.shape == (loop.theta_passes - 1, width)
            gradient = np.asarray(outputs["gradients"]["params"]["loop_theta"])
            assert [bool(np.any(row != 0)) for row in gradient] == [
                step <= last if loop.rule is not None or np.any(theta) else step == last
                for step in range(loop.theta_passes - 1)]

    def reference(decoder):
        return _results(functools.partial(decoder.apply, method=_theta_method))

    assert_as_exact(_results(model.apply), dew_path(reference(model)), draw, f"an implicit loop: {case}",
                    seeds=THETA_SEEDS, truth_fn=reference(model.clone(dtype=jnp.float64)), held=reads)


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
    # Each case's 256 seeds (131 to 161 s whole a case in each of nine trains' CI, row 10754) drawn as map
    # tasks of 128 (`check1_shards`): the z-loss's every term over the whole stack, and a block before a
    # coda exiting at a threshold with its last pass alone trained.
    pytest.param("whole stack with a z-loss", (0, 4), {}, 1e-2, 0.0, 4.0, 4, id="whole-stack-z-loss",
                 marks=pytest.mark.check1_shards(seeds=256, per_task=128)),
    pytest.param("a block before a coda exiting at a threshold, its last pass trained", (1, 3),
                 {"exit_threshold": 0.5, "backprop_steps": 1}, 0.0, 0.0, 4.0, 4, id="threshold-last-trained",
                 marks=pytest.mark.check1_shards(seeds=256, per_task=128)),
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
                    seeds=marked_seeds(request),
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
    prompt = 8
    assert_as_exact(lambda params, ids: decoded(looped, params, ids, prompt)[0],
                    dew_path(prefixes_forward(looped, prompt)), draw,
                    "an exiting loop's decode", seeds=EXITING_SEEDS["decode"],
                    truth_fn=jax.jit(looped.clone(dtype=jnp.float64).apply))
    variables, ids = draw(0)
    _, cache = decoded(looped, variables, ids, prompt)
    assert cached_layers(cache) == list(range(4 + 2 * 2 + 2 * 1))


COUNTED_SEEDS = 16
"""Paired draws for a dynamic depth against a fixed loop."""

COUNTED_TOKENS = (16, 16)
"""The draw size that resolved the gated four-pass comparison."""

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

DROPPED = "a block, its last pass trained, its passes dropping masks"

DROPPING = {DROPPED: {"layers": (1, 3), "backprop_steps": 1}}
"""A cut loop whose passes draw dropout masks (`dropout_rate`), which a count keeps under one scan of every
pass, a switch choosing each pass's branch (skipped, held or run) (row 16817: a held scan and a window each
split the step's key apart)."""

FIRST_EXIT = "a block before its coda, its first pass's exit scored, its last two passes trained"

SCORED_FIRST = {FIRST_EXIT: {"layers": (1, 3), "exits": (0,), "backprop_steps": 2}}
"""The loop a loss scoring its first pass's exit beside its last runs (`Loop.exits` of `(0,)`, a pass weight
of zero at every other earlier pass), its exit run once after the passes (`loop_gathering.first_exit_apart`),
its gradient cut to a window of two passes."""

READS_CUT = "residual reads, its last pass trained"
STREAMED = "streams under a gated head, read a sub-block at a time, its first pass's exit scored"
LOOPS = {**COUNTED, **SCORED_FIRST, **DROPPING,
         READS_CUT: {"layers": (1, 3), "step_norm": False, "backprop_steps": 1,
                     "rule": ResidualReads(1, TimeReads(3))},
         STREAMED: {**SCORED_FIRST[FIRST_EXIT], "layers": (1, 7), "step_norm": False,
                    "rule": ResidualReads(3, TimeReads(3))}}
"""Every loop a count of passes is given to: `COUNTED`'s, `SCORED_FIRST`'s and `DROPPING`'s; a cut loop whose
passes read the block's input, a value of the step's that a held pass reads stopped; and one over
hyper-connections' streams, which loop under residual reads alone, keeping them whole between passes: two
sub-blocks of three layers, each later pass's span (`spanned.spanned_run`), before a coda of one."""

COUNTS = {"whole stack, gated": {False: (COUNTED_CAP,)},
          "a block, its last two passes trained": {False: (2, COUNTED_CAP)},
          "a block before its coda, gated, its last pass trained": {False: (1,)}, READS_CUT: {False: ()},
          FIRST_EXIT: {False: (1, 2, COUNTED_CAP), True: (2,)}, STREAMED: {True: (2, COUNTED_CAP)}}
"""The counts each loop is held to a loop of that many at, its passes recomputed (`Loop.remat`) or not: each
way a count runs once over the loops, a count of one (every later pass skipped, a first exit scored apart
skipped with them), one inside the cap (some passes run and some skipped), recomputed too, and the cap."""


def _scored(model, *, counted: bool):
    """`model`'s train-mode logits, each earlier pass's exit (its state and its exit-gate logit, over
    `COUNTED_CAP` less one passes: a skipped pass's and those past a smaller loop's zero) and whether it ran
    (`ExitPasses.ran`, one or zero), the last pass's gate logit, and the gradient of the logits along
    `cotangent` beside the exits' states' mean squares and gate logits' means: a call of a draw's arguments
    and its count of passes, which the model runs where `counted` (`loop_passes`) and a loop of a fixed
    count, the oracle, reads none of, at the cap too (the review of loop-scan: the cap's oracle took the
    counted path)."""
    def run(tree, ids, cotangent, count):
        given = {"loop_passes": count} if counted else {}

        def loss(params):
            logits, sown = model.apply({**tree, "params": params}, ids, train=True, mutable=["exits"],
                                       rngs={"dropout": jax.random.key(16973)} if model.drops_masks else None,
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
            ran += (False,) * (len(kept) - len(ran))
            total = jnp.sum(logits * cotangent.astype(logits.dtype))
            for state, gate in kept:
                total = total + jnp.mean(jnp.square(state)) + (0 if gate is None else jnp.mean(gate))
            total = total + sum((jnp.mean(gate) for gate in last), jnp.zeros((), logits.dtype))
            return total, (logits, tuple(kept), [jnp.asarray(each, logits.dtype) for each in ran], last)

        (_, (logits, exits, ran, last)), gradients = jax.value_and_grad(loss, has_aux=True)(tree["params"])
        return {"logits": logits, "exits": exits, "ran": ran, "last gate": last, "gradients": gradients}
    return run


@functools.cache
def _capped(name: str, *, cap: int = COUNTED_CAP, remat: bool = False):
    """`LOOPS[name]` of `cap` passes, recomputed in their backward where `remat`, and its one program of every
    count of passes through the cap."""
    streams = {"num_layers": 8, "hyper_connections": HyperConnections(hc_mult=4, head="gated", hc_lowrank=8),
               "pre_norms": False, "final_norm": False} if name == STREAMED else {}
    capped = tiny(**{"num_layers": 4, **streams}, loop=Loop(cap, **LOOPS[name], remat=remat), dtype="float32",
                  dropout_rate=0.25 if name in DROPPING else 0.0)
    return capped, _scored(capped, counted=True)


@functools.cache
def _looped(name: str, count: int, dtype=None):
    """`_capped`'s loop fixed at `count` passes, which reads no count: what a count of that many computes."""
    model, _ = _capped(name)
    loop = model.loop
    # A loop of one pass exits as the capped loop does, at no earlier pass (`exits=True` names none).
    fixed = dataclasses.replace(loop, steps=count, exits=loop.exits if count > 1 else loop.exiting,
                                backprop_steps=None if loop.backprop_steps is None
                                else min(loop.backprop_steps, count))
    return _scored(model.clone(loop=fixed, dtype=dtype or model.dtype), counted=False)


def _skips(program) -> list:
    """The skipped branch of each switch a drawn count makes (`counted_branch`) in `program`, forward and
    transposed alike."""
    return [eqn.params["branches"][0].jaxpr for eqn in equations(program) if eqn.primitive.name == "cond"]


def _zeros(branch) -> list:
    """The type of each zero `branch` fills an output with."""
    made = {id(out): each for each in branch.eqns for out in each.outvars}
    return [(value.aval.shape, value.aval.dtype) for value in branch.outvars
            if (filled := made.get(id(value))) is not None and filled.primitive.name == "broadcast_in_dim"
            and hasattr(filled.invars[0], "val") and not np.any(filled.invars[0].val)]


def _filled(program, params) -> collections.Counter:
    """The parameter types of `params` that `program`'s skipped branches fill an output with a zero of, each
    by its count: a skipped pass hands its carry on, the parameters' gradients riding their taps
    (`pass_rules.gradient_taps`), where a zero gradient of each parameter its pass reads was a copy each on a
    GPU (an sm103 looped step's hundreds)."""
    typed, skips = _typed(params), _skips(program)
    assert skips
    return collections.Counter(aval for skip in skips for aval in _zeros(skip) if aval in typed)


def _typed(params) -> collections.Counter:
    """The shape and dtype of each leaf of `params`, by its count."""
    return collections.Counter((leaf.shape, leaf.dtype) for leaf in jax.tree.leaves(params))


COUNTED_CASES = [pytest.param(name, remat, counts, id=name + (", recomputed" if remat else ""))
                 for name, by_remat in COUNTS.items() for remat, counts in by_remat.items()]
"""Each loop of `COUNTS`, its passes recomputed or not, a case of its own held at each of its counts by its
one program, traced once for all of them: a loop held to no count its program's structure alone."""


@pytest.mark.parametrize(("name", "remat", "counts"), COUNTED_CASES)
def test_a_count_of_passes_given_per_call_runs_as_a_loop_of_that_many(name, remat, counts):
    """One program of a count of passes given per call, up to its loop's own, computes what a loop of that
    many does at each count: its logits, exits, gates, which passes ran, and the gradients its cut leaves; a
    first pass's exit scored alone run once after the passes and skipped at a count of one, its passes
    recomputed or not (`Loop.remat`), over plain layers or streams under a gated head. It skips a later pass
    by a switch whose skipped branch runs nothing: it fills no output with a zero of a parameter's type but
    the coda's layers', which a scored first exit's coda reads directly (rows 16999, 17134). A cut's held
    passes run under a scan that differentiates nothing, its window's hand their carry on (`loop_window`,
    rows 16817, 17108), and a recomputed pass's spans run their sub-blocks forward once under the gradient,
    as alone."""
    capped, counted = _capped(name, remat=remat)
    plain = with_logit_cotangent(drawn(capped, *COUNTED_TOKENS), VOCAB, 0x7C0)
    tree, *rest = plain(0)
    # Traced as check 1's run below traces it, so that run reads this trace again.
    program = jax.jit(counted).trace(tree, *rest, jnp.int32(2)).jaxpr.jaxpr
    coda = _typed({layer: leaves for layer, leaves in tree["params"].items()
                   if capped.loop.exits == (0,) and capped.num_layers - 1 in (group_layers(layer) or ())})
    filled = _filled(program, tree["params"])
    assert not filled - coda, (filled, coda)
    if capped.loop.backprop_steps is not None:
        assert any(map(_handing_on, _skips(program))) and sum(map(_runs_nothing, _skips(program))) >= 2
    if name == STREAMED:
        forward = jax.make_jaxpr(functools.partial(capped.apply, train=True, mutable=["exits"]))(
            tree, rest[0], loop_passes=jnp.int32(2))
        ran, stepped = (sum(_span_scan(eqn, reverse=False) for eqn in equations(each))
                        for each in (forward.jaxpr, program))
        assert ran and stepped == ran, (ran, stepped)
    for count in counts:
        assert_as_exact(counted, dew_path(_looped(name, count)),
                        lambda seed, count=count: (*plain(seed), jnp.int32(count)),
                        f"{count} of {COUNTED_CAP} passes per call, recomputed {remat}, over {name}",
                        seeds=COUNTED_SEEDS, truth_fn=_looped(name, count, jnp.float64))


"""An n-gram table the second layer looks its rows up in."""


@pytest.mark.parametrize(('count', 'loop'), [
    (None, Loop(3, layers=(1, 3), step_norm=False)),
    (2, Loop(3, layers=(1, 3), step_norm=False)),
    (None, Loop(2, blocks=((0, 1), (2, 3)), step_norm=False)),
], ids=['every', 'counted', 'blocks'])
def test_a_looped_mixture_replays_each_passs_own_routing(count, loop):
    """A routing record of a looped mixture (an engine's, replayed in training, R3) holds an entry each time
    a layer runs (`looping.routed_layers`: the stack's layers, then each later pass's block at its
    `pass_offset`, block by block): each pass's routers choose the experts its own entries hold, every pass
    run or a count given per call (each pass a step of one scan), whatever the routers would choose; a record
    of one entry a stack layer replays each layer's entry on every pass."""
    from dew.batch import sown_calls
    from dew.nn.backbones.layer_names import layer_index
    from dew.nn.backbones.looping import pass_offset, routed_layers
    from dew.nn.moe import ROUTER_COLLECTION, ROUTER_INDICES

    experts = 4
    model = tiny(num_layers=4, loop=loop, mixture=Mixture(experts=experts, top_k=2), dtype='float32')
    ids = tokens(jax.random.key(1))
    variables = nn.unbox(model.init(jax.random.key(0), ids))
    passes = {} if count is None else {'loop_passes': jnp.int32(count)}
    layers, blocks = model.num_layers, loop.schedule(model.num_layers)

    def chosen(**replay) -> dict[int, list[np.ndarray]]:
        _, sown = model.apply(variables, ids, train=True, mutable=[ROUTER_COLLECTION], **passes, **replay)
        calls: dict[int, list[np.ndarray]] = {}
        for path, (indices,) in sown_calls(sown[ROUTER_COLLECTION], ROUTER_INDICES):
            layer = next(index for index in map(layer_index, path) if index is not None)
            calls.setdefault(layer, []).append(np.asarray(indices).reshape(*ids.shape, 2))
        return calls

    def entry(layer: int, step: int) -> int:
        if step == 0:
            return layer
        block = next(index for index, (start, end) in enumerate(blocks) if start <= layer < end)
        first = blocks[block][0]
        return pass_offset(loop, layers, step, block) + layer - first

    # Every entry its own: the free choices moved one expert on per pass, apart from any router's choice.
    free = chosen()
    record = np.zeros((*ids.shape, routed_layers(loop, layers), 2), np.int32)
    for layer, calls in free.items():
        for step, indices in enumerate(calls):
            record[:, :, entry(layer, step)] = (indices + step + 1) % experts
    ran = loop.steps if count is None else count
    for layer, calls in chosen(routed_experts=jnp.asarray(record)).items():
        held = calls[:ran] if loop.repeats(layer, layers) else calls
        for step, indices in enumerate(held):
            np.testing.assert_array_equal(indices, record[:, :, entry(layer, step)],
                                          err_msg=f'{layer} {step}')
    for layer, calls in chosen(routed_experts=jnp.asarray(record[:, :, :layers])).items():
        for step, indices in enumerate(calls[:ran] if loop.repeats(layer, layers) else calls):
            np.testing.assert_array_equal(indices, record[:, :, layer], err_msg=f'{layer} {step} stack entry')


def _runs_nothing(branch) -> bool:
    """Whether `branch` runs no pass: no equation but a fill or a placement (a skipped pass's switch, its
    outputs its inputs or zeros)."""
    return bool(branch.outvars) and all(eqn.primitive.name in ("broadcast_in_dim", "reshard")
                                        for eqn in branch.eqns)


def _handing_on(branch) -> bool:
    """Whether `branch` hands its carry on whole (a drawn count's skipped pass, `counted_branch`)."""
    return bool(branch.outvars) and all(out in branch.invars for out in branch.outvars)


"""Check 1's declared seeds for a loop scoring its first pass's exit against the loop every pass exits: two
programs, which run different bodies."""


@pytest.mark.parametrize(("rule", "hashed", "shape"),
                         [(None, True, "one block"), (ResidualReads(1, TimeReads(3)), False, "one block"),
                          (None, False, "two blocks"), (None, False, "gpt-oss")],
                         ids=["plain loop", "residual reads", "two blocks", "gpt-oss"])
def test_a_loops_routers_change_by_pass_from_their_stored_routing(rule, hashed, shape):
    """A looped MoE decoder whose routers change by pass (`Loop.router_deltas`, `moe.Router.pass_delta`,
    drawn at zero) routes as the loop without them does, its logits bit for bit, at its drawn parameters,
    under a plain loop and under residual reads; its changes, moved off zero, move its later passes' routing
    and its logits, and a step's gradient reaches them, its first pass reading the routers as stored; a
    hash-routed layer's router alike, beside a routed one in the plain loop, which chooses a token's experts
    by its row of a table and weighs them by its logits (row 16812); a loop of two blocks (`Loop.blocks`),
    each repeated layer's router its rows of change and the layer between them none (row 16909); and GPT
    OSS's biased router (`mlp="swigluoai"`), its change of its logits beside its own kernel and bias, in bf16
    (row 16910)."""
    from test_residual_reads import reached

    from dew.nn.moe import EXPERT_BIAS_COLLECTION

    ids = tokens(jax.random.key(1))

    def model(*, deltas: bool):
        if shape == "two blocks":
            loop = Loop(2, step_norm=False, blocks=((0, 1), (3, 4)), router_deltas=deltas)
            return tiny(num_layers=5, loop=loop, mixture=Mixture(experts=4, top_k=2))
        loop = Loop(3, layers=(1, 3), step_norm=False, router_deltas=deltas, rule=rule)
        if shape == "gpt-oss":
            # GPT OSS's experts on every layer, as its feed-forward is, in bf16: its router's logits keep
            # their dtype through a pass's change, and so does the loop's carry.
            return tiny(num_layers=4, loop=loop, mixture=Mixture(experts=4, top_k=2), mlp="swigluoai",
                        dtype="bfloat16")
        return tiny(num_layers=4, loop=loop, mixture=Mixture(experts=4, top_k=2, layers=(1, 2),
                                                             hash_layers=(1,) if hashed else None))

    delta = "router_pass_delta" if shape == "gpt-oss" else "pass_delta"

    changing, plain = model(deltas=True), model(deltas=False)
    variables = nn.unbox(changing.init(jax.random.key(0), ids))
    if hashed:
        # Each token's two experts apart, so its weights are its logits' to move.
        variables = {**variables, EXPERT_BIAS_COLLECTION: jax.tree.map(
            lambda table: jnp.broadcast_to(jnp.arange(2, dtype=table.dtype), table.shape),
            variables[EXPERT_BIAS_COLLECTION])}

    def without(tree):
        return ({name: without(value) for name, value in tree.items() if name != delta}
                if isinstance(tree, dict) else tree)

    logits = changing.apply(variables, ids)
    held = {**variables, "params": without(variables["params"])}
    np.testing.assert_array_equal(logits, plain.apply(held, ids))

    def moved(tree, key):
        if not isinstance(tree, dict):
            return tree
        return {name: (jax.random.normal(jax.random.fold_in(key, index), value.shape, value.dtype)
                       if name == delta else moved(value, jax.random.fold_in(key, index)))
                for index, (name, value) in enumerate(sorted(tree.items()))}

    params = moved(variables["params"], jax.random.key(2))
    assert np.any(np.asarray(changing.apply({**variables, "params": params}, ids)) != np.asarray(logits))
    assert reached(changing, variables, variables["params"], ids, delta)
    if shape == "two blocks":
        changed = {jax.tree_util.keystr(path) for path, _ in jax.tree_util.tree_leaves_with_path(params)
                   if delta in jax.tree_util.keystr(path)}
        assert changed and not any("layers_2" in path for path in changed), changed


UNROLLED_SEEDS = 8
"""Paired draws of unrolled training and scanned inference against float64."""


@attending("reference")
@pytest.mark.parametrize("form", ["adapted", "residual reads over mixed storage",
                                  "residual reads by sublayer"])
def test_a_training_steps_later_passes_stack_no_residuals_and_compute_what_the_scan_computed(form):
    """Check memory and gradient parity for the unrolled and scanned passes. A residual-read loop's scanned
    step runs its first pass's sub-block as one scan of its four layers, as its later passes run the three
    past their first (row 16546), its carry entering as its first layer promotes it: over a bf16 embedding
    table and fp32 layers of no dtype of their own, fp32 from the first layer on; and over six layers read
    by sub-blocks of three whose feed-forwards read apart (`ResidualReads.sublayers`), each pass's sub-blocks
    one scan of their period (`SpanReads`), their feed-forwards' rows beside their layers' (`LayerRows`),
    their attention differenced against the stream before their reads (`differential_attention`)."""
    from test_residual_reads import moved_reads

    reads, mixed = form.startswith("residual reads"), form.endswith("mixed storage")
    apart = form.endswith("by sublayer")
    rule = ResidualReads(3 if apart else 4, TimeReads(3), sublayers=apart, differential_attention=apart)
    loop = (Loop(3, step_norm=False, rule=rule, sampler="spread")
            if reads else Loop(3, layers=(1, 3)))
    plain = tiny(num_layers=6 if apart else 4, loop=loop, dtype=None if mixed else "float32")
    if form == "adapted":
        plain = LoRA(rank=2, modules=("q_proj",)).apply(
            plain, plain.init(jax.random.key(0), jnp.zeros((8, 16), jnp.int32)), key=0).model

    given = with_logit_cotangent(drawn(plain, 16, 8), VOCAB, 0x200)

    def draw(seed):
        variables, ids, cotangent = given(seed)
        if mixed:
            params = variables["params"]
            embedding = params["embed_tokens"]["embedding"].astype(jnp.bfloat16)
            table = {**params["embed_tokens"], "embedding": embedding}
            variables = {**variables, "params": {**params, "embed_tokens": table}}
        return moved_reads(variables, seed) if reads else variables, ids, cotangent

    training = _logits_and_gradients(plain)
    compiled = training.lower(*draw(0)).compile()
    stacked = [name for name, instruction in hlo_instructions(compiled).items()
               if "dynamic-update-slice" in {instruction.op, *instruction.fused}
               and any("looped/while" in traced for traced in instruction.traced)]
    assert not stacked, stacked[:3]
    evaluated = scanning(training) if reads else training
    if reads:
        # Traced as check 1's run below traces it, so that run reads this trace again.
        program = jax.jit(evaluated).trace(*draw(0)).jaxpr.jaxpr
        lengths = {equation.params["length"] for equation in equations(program)
                   if equation.primitive is jax.lax.scan_p}
        # A pass's sub-blocks scanned: four layers' one and their three past the first, or two of three.
        assert ({2} if apart else {3, 4}) <= lengths, lengths
    assert_as_exact(evaluated, dew_path(_logits_and_gradients(plain, train=False)), draw,
                    f"training and inference passes, {form}",
                    seeds=UNROLLED_SEEDS, truth_fn=_logits_and_gradients(plain.clone(dtype=jnp.float64)))


HYBRID = ("linear_attention",) * 3 + ("full_attention",)
"""A 3:1 hybrid's period: three gated delta nets, then full attention."""


def _reading_hybrid(blocks: int, *, shared: bool):
    """A 3:1 hybrid of `blocks` periods past its prelude's one (`HYBRID`), its loop's later passes reading
    their residuals a sub-block of a period at a time (`ResidualReads` of four layers, adapted reads by time
    shifting the anchor), its attention reading its own keys or, `shared`, its prelude's
    (`kv_shared_layers`)."""
    reads = ResidualReads(4, TimeReads(3, anchor_shift=True, shortcut=True), previous_weight=0.5,
                          adapter_rank=2)
    layers = 4 * (blocks + 1)
    return tiny(num_layers=layers, dtype="float32", kinds=DELTA_NETS, layer_types=HYBRID * (blocks + 1),
                kv_shared_layers=tuple(range(7, layers, 4)) if shared else None,
                loop=Loop(3, layers=(4, layers), step_norm=False, rule=reads))


def _reading_blocks(size: int, *types: str):
    """A pass reading its residuals in blocks of `size` layers, one kind per block."""
    reads = ResidualReads(size, TimeReads(3, anchor_shift=True, shortcut=True), previous_weight=0.5,
                          adapter_rank=2)
    layers = tuple(kind for kind in types for _ in range(size))
    return tiny(num_layers=len(layers), dtype="float32", layer_types=layers,
                kinds={"sliding_attention": {"window": 4}} if "sliding_attention" in types else {},
                loop=Loop(3, layers=(0, len(layers)), step_norm=False, rule=reads))


@attending("reference")
@pytest.mark.parametrize("stack, bound, expected, seeds", [
    (functools.partial(_reading_hybrid, 2, shared=True), None, {2}, 8),
    (functools.partial(_reading_hybrid, 2, shared=True), 2, set(), 8),
    (functools.partial(_reading_blocks, 3, *("full_attention",) * 3, "sliding_attention"), None, {3}, 8),
    # The adapter and query gradients of one-layer reads need more independent draws (seeds_for).
    (functools.partial(_reading_blocks, 1, *("full_attention",) * 4), 2, {2}, 512)],
    ids=["hybrid", "hybrid in banks of two", "a run beside one unlike", "one-layer periods"])
def test_a_residual_read_passs_scanned_sub_blocks_compute_what_they_compute_traced_apart(
        stack, bound, expected, seeds):
    """A residual-read pass's sub-blocks run as one scan of their period (`_reading_hybrid`, its attention
    reading its prelude's keys), as scans of as many as a run holds (`bound`), beside a last sub-block of
    other layers by itself, or, where a run holds two layers at most, each sub-block's like layers as runs of
    two: its logits and gradients are its passes' traced apart (check 1; its own keys' are held in
    tests/test_contracts_loops.py's spans). No scan of a step holds more layers than the bound, which the
    passes' own scans dropped (row 20399)."""
    from test_residual_reads import moved_reads

    # Each layout has its own draws and float32 reference: the prelude's runs
    # affect both initialization and the rounding of its gradients.
    model = stack()
    looped = model.clone(bank_layers=bound)
    inputs = drawn(looped, 8, 2)
    given = with_logit_cotangent(inputs, VOCAB, 0x200)
    move = jax.jit(moved_reads)

    def draw(seed):
        variables, tokens, cotangent = given(seed)
        return move(variables, seed), tokens, cotangent

    tree, ids = jax.eval_shape(inputs, 0)
    program = jax.make_jaxpr(functools.partial(looped.apply, train=True))(tree, ids)
    scans = [eqn for eqn in equations(program.jaxpr) if eqn.primitive is jax.lax.scan_p]
    assert {eqn.params["length"] for eqn in scans if _span_scan(eqn, reverse=False)} == expected
    # The hybrid has three like layers per sub-block, more than a run of two holds.
    assert bound != 2 or not any(eqn.params["length"] == 3 for eqn in scans)
    reference = dew_path(_logits_and_gradients(looped, train=False))
    assert_as_exact(_logits_and_gradients(looped), reference, draw,
                    f"a residual-read pass's sub-blocks scanned and traced apart, bank_layers={bound}",
                    seeds=seeds, truth_fn=_logits_and_gradients(model.clone(dtype=jnp.float64)))


def _span_scan(eqn, *, reverse: bool) -> bool:
    """Whether `eqn` is a span's scan of sub-blocks (`spanned.spanned_run`), its forward or its `reverse`:
    carrying a stream (or its cotangent) and the finished offsets of its sub-blocks (or theirs), one of the
    stream's shape for each it steps through (`programs.scan_counts`)."""
    if eqn.primitive is not jax.lax.scan_p or eqn.params["reverse"] != reverse:
        return False
    consts, carried = scan_counts(eqn)
    shapes = [shape_of(var) for var in eqn.invars[consts:consts + carried]]
    return len(shapes) >= 2 and shapes[1] == (eqn.params["length"], *shapes[0])


def _logits_and_gradients(model, *, train=True):
    return _results(functools.partial(model.apply, train=train))


DELTA_NETS = {'linear_attention': {'mixer': {'class': 'gated_delta_net', 'fields': {
    'linear_num_key_heads': 2, 'linear_num_value_heads': 4, 'linear_key_head_dim': 6,
    'linear_value_head_dim': 8, 'linear_conv_kernel_dim': 4}}}}
"""A stack of gated delta nets, whose decode state is a recurrent memory and a convolution tail."""


EXCHANGE_SEEDS = 128
"""Check 1's draws for a gathered loop whose experts an exchange moves: its combined partial sums round on the
wire, as DeepEP's combine's do, a step's error about 1.2 times one device's, within the bar but undecided over
a layout's declared draws."""


def gathered_steps(model: Callable[[bool], CausalTransformer], axes: dict[str, int], devices: int,
                   label: str, *, layer_scan: str | None = None, seeds: int | None = None):
    """Check 1 of a gathered loop's training step on `devices` devices, `axes` the mesh's counts
    (`MeshSpec`'s), against one device's: `model(wide)` the decoder, its float64 twin where `wide`, an SGD
    step over each draw's own batch from one start, each arm compiled once (under `layer_scan` where
    given), over `seeds` draws (a layout's declared count where None). The trainer on `devices` devices,
    its step compiled, for what the caller reads of it."""
    from placement_parity import LAYOUT_SEEDS, layouts_agree, widened_start, x64

    from dew import kernels

    @functools.cache
    def trainer(spec: tuple, count: int, *, wide: bool) -> Trainer:
        return Trainer(LMObjective(model(wide), 16), optax.sgd(0.1), key=0,
                       mesh=MeshSpec(**dict(spec)).build(jax.devices()[:count]), checkpoints=None,
                       tracker=None, layout=Layout(min_shard=1),
                       numerics=Numerics(Dtypes(params="float64")) if wide else None)

    steps = {}

    def run(placed: tuple, seed):
        wide = x64()
        stepping = trainer(*placed, wide=wide)
        state = widened_start(trainer(*placed, wide=False) if wide else stepping)
        batch = shard_batch(stepping.device_mesh, token_rows(VOCAB, 8, 17, seed=int(seed)))
        # One program an arm, each draw a batch of its own over the one start.
        if (placed, wide) not in steps:
            with contextlib.nullcontext() if layer_scan is None else kernels.use(layer_scan=layer_scan):
                steps[placed, wide] = stepping.compile(state, batch)
        state, loss, *_ = steps[placed, wide](state, batch)
        return state.variables["params"], loss

    layout = (tuple(axes.items()), devices)
    layouts_agree(run, lambda seed: (np.int32(seed),), label, layout, ((), 1),
                  seeds=LAYOUT_SEEDS if seeds is None else seeds)
    return trainer(*layout, wide=False)


MESSAGED = "passes coupled by messages, their memory, clock and core read, cut, routed by pass"

ONE_PASS_WINDOW = "a window of one pass"
RECOMPUTED_WINDOW = "a window of one pass, its passes recomputed"

READ_ROUTED = "routers changing by pass, read by residual reads"

GATHERED = {"a count of passes given per call": {"steps": 3},
            "routers changing by pass": {"steps": 3, "step_norm": False, "router_deltas": True},
            READ_ROUTED: {"steps": 3, "step_norm": False, "router_deltas": True,
                          "rule": ResidualReads(1, TimeReads(3))},
            FIRST_EXIT: {**SCORED_FIRST[FIRST_EXIT], "steps": COUNTED_CAP, "step_norm": False,
                         "router_deltas": True},
            MESSAGED: {"steps": COUNTED_CAP, "step_norm": False, "backprop_steps": 2, "router_deltas": True,
                       "messages": CrossPass(block_size=1, rank=4, memory_lanes=2, read_at=TimeReads(3),
                                             core_read=True)},
            ONE_PASS_WINDOW: {"steps": COUNTED_CAP, "backprop_steps": 1},
            RECOMPUTED_WINDOW: {"steps": COUNTED_CAP, "backprop_steps": 1, "remat": True}}
"""The loops a step over four devices runs, read gathered or where they lie, each over a block of experts:
drawn counts, whose passes
read the block's parameters through their gradient taps (`pass_rules.gradient_taps`); routers changing by
pass, whose rows of change a pass weighs (`Loop.router_deltas`), a plain loop's and one reading its residuals
(whose rows weigh them alike over the tokens); and a loss scoring its first pass's exit beside its last, its
gradient cut to a window of two passes, its routers changing by pass; and the same cut over passes coupled
by messages, read beside a memory at a pass clock and each pass's output read once
more (`CrossPass`), its merges held whole; and a window of the last pass alone, its passes recomputed or
not."""

GATHERED_SEEDS = 32
"""Check 1's declared seeds for a gathered loop's step against one device's: under routers changing by pass
its attention's norms' few scales leave their gradients' ratio undecided at `LAYOUT_SEEDS` (its interval
over 40 draws across the bound)."""


@pytest.mark.mesh(devices=4)
@pytest.mark.parametrize(("case", "counts"), [("a count of passes given per call", (2,)),
                                              ("routers changing by pass", (None,)), (READ_ROUTED, (None,)),
                                              (FIRST_EXIT, (2, COUNTED_CAP)), (MESSAGED, (2, COUNTED_CAP))],
                         ids=["count", "routers", "routers by reads", "first exit", "messages"])
def test_a_gathered_loops_step_over_four_devices_is_one_devices(case, counts):
    """A loop over a block of experts read gathered (`Loop.gathered`) over four devices splitting its
    parameters (FSDP) steps as one device does (check 1: its logits, its scored exits and every gradient), at
    each count of passes given per call (`counts`, None for its own): its passes read every parameter the
    region gathers through their taps, the region's own placements, and those it leaves where they lie (the
    embedding, the head) through none; a router's rows of change by pass read as its kernel is. A first
    pass's exit scored alone runs after the passes, outside the region, which gathers the block alone; and a
    count within its window of two passes skips the window's step before its first later pass by a switch
    (`loop_window.window_passes`), which the region's partial sums let its backward transpose with no
    reduction held inside the passes' loop."""
    _steps_as_one_device(case, counts, gathered=True)


def test_a_skipped_window_step_copies_nothing_on_eight_b300s():
    """A recomputed loop of eight passes over fourteen layers, its gradient cut to its last four, reading its
    block where eight B300s' FSDP splits it, compiled at a count given per call: no switch's skipped branch
    copies an array (row 17146)."""
    from jax.sharding import NamedSharding, PartitionSpec

    from dew.telemetry import hlo

    model = tiny(num_layers=14, loop=Loop(8, layers=(4, 12), backprop_steps=4, remat=True), dtype="bfloat16",
                 emb_features=64, num_heads=4, mlp_features=128)
    mesh, layout = MeshSpec(fsdp=8).build(generation.compile_only_gpus("sm103", 8)), Layout(min_shard=1)
    ids = jax.ShapeDtypeStruct((8, 16), jnp.int32, sharding=NamedSharding(mesh, PartitionSpec("fsdp", None)))
    count = jax.ShapeDtypeStruct((), jnp.int32, sharding=NamedSharding(mesh, PartitionSpec()))
    tree = jax.eval_shape(model.init, jax.random.key(0), jnp.zeros((8, 16), jnp.int32))
    shapes = nn.unbox(tree)

    def loss(tree, ids, count):
        return jnp.sum(model.apply(tree, ids, train=True, loop_passes=count), dtype=jnp.float32)

    # Rime's attention named, as a host whose cuDNN plans with no device alone lowers a B300's default.
    with (jax.set_mesh(mesh), nn.logical_axis_rules(DEFAULT_RULES), placing(layout),
          generation.chosen(attention="rime")):
        placed = jax.tree.map(lambda leaf, held: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, sharding=held),
                              shapes, layout.shardings(mesh, tree))
        compiled = jax.jit(jax.value_and_grad(loss)).lower(placed, ids, count).compile()
    branches, copies = 0, []
    for module in hlo.compiled_modules(compiled):
        held = collections.defaultdict(list)
        for instruction in hlo.instructions(module):
            held[instruction.computation].append(instruction)
        skipped = [each.called[0] for body in held.values() for each in body
                   if each.opcode == "conditional" and each.called]
        branches += len(skipped)
        copies += [(name, op.name) for name in skipped for op in held[name]
                   if op.opcode == "copy" and math.prod(op.proto.shape.dimensions) >= 1024]
    assert branches and not copies, (branches, copies)


def _steps_as_one_device(case: str, counts: tuple[int | None, ...], *, gathered: bool) -> None:
    """`GATHERED[case]`, its block read gathered or where it lies, steps on four devices on par with one
    device at each of `counts` passes, one program a layout; and a count within its window of passes skips the
    window's steps before its first later pass by a switch."""
    from placement_parity import layouts_agree, x64

    def model(wide: bool) -> CausalTransformer:
        # Every expert chosen, so no near tie routes a token apart in the arms.
        return tiny(num_layers=4, loop=Loop(**{"layers": (1, 3), **GATHERED[case]}, gathered=gathered),
                    mixture=Mixture(experts=4, top_k=4, layers=(1, 2)),
                    dtype="float64" if wide else "float32")

    layout, four, counted = Layout(min_shard=1), ((("fsdp", 4),), 4), counts != (None,)

    @functools.cache
    def scoring(wide: bool):
        return _scored(model(wide), counted=counted)

    @functools.cache
    def stepping(wide: bool):
        return jax.jit(scoring(wide))

    @contextlib.contextmanager
    def placed_on(placed):
        axes, devices = placed
        mesh = MeshSpec(**dict(axes)).build(jax.devices()[:devices])
        with jax.set_mesh(mesh), nn.logical_axis_rules(DEFAULT_RULES), placing(layout):
            yield lambda tree: jax.device_put(tree, layout.shardings(mesh, tree))

    def run(placed, tree, *given):
        step = stepping(wide=x64())
        if not placed[0]:
            return step(tree, *given)
        with placed_on(placed) as put:
            return step(put(tree), *given)

    draw = with_logit_cotangent(drawn(model(wide=False), *COUNTED_TOKENS), VOCAB, 0x7C3)
    read = "a gathered loop" if gathered else "a loop reading its block where it lies"
    for count in counts:
        layouts_agree(run, lambda seed, count=count: (*draw(seed), jnp.int32(count or 0)),
                      f"{read} over four devices, {case}, {count}", four, ((), 1), seeds=GATHERED_SEEDS)
    assert model(wide=False).gathered_span() == (1, 3)
    window = GATHERED[case].get("backprop_steps")
    if window is None or not counted:
        return
    tree, *given = draw(0)
    with placed_on(four) as put:
        program = jax.make_jaxpr(scoring(wide=False))(put(tree), *given, jnp.int32(counts[0])).jaxpr
    # A window of one pass is a switch, forward and transposed, handing its carry on.
    if window == 1:
        assert sum(map(_handing_on, _skips(program))) >= 2
        return
    # The window's skip runs nothing: it hands its carry on, and fills with zeros only what the run branch
    # saves or a pass's transpose writes of a value it reads beside its carry (messages' block input).
    assert [eqn for eqn in equations(program) if eqn.primitive is jax.lax.scan_p
            and eqn.params["length"] == window and any(map(_runs_nothing, _skips(scan_body(eqn))))]


def gathered_matrices_move_once(axes: dict[str, int], devices: int, *, seeds: int | None = None) -> None:
    """In a gathered bf16 loop over fp32 params, exchange-owned expert banks stay in place (0 bank
    all-gather / reduce-scatter) while attention/dense kernels gather once in bf16 and router moves in fp32;
    global-dispatched banks still gather once in bf16 and reduce-scatter once in fp32."""
    from dew.telemetry.trace import collective

    experts = 16

    def model(wide: bool, *, dispatch: str = "auto"):
        return tiny(num_layers=3, loop=Loop(2, layers=(1, 3), gathered=True), dtype="float64" if wide
                    else "bfloat16", mixture=Mixture(experts=experts, top_k=experts, layers=(1,),
                                                     dispatch=dispatch), kv_shared_layers=(1,))

    stepping = gathered_steps(model, axes, devices, f"a gathered loop's experts over {axes}", seeds=seeds)
    if axes.get("fsdp", 1) == 1:
        return
    whole = {(experts, 32, 64), (experts, 64, 32)}
    shard = experts // (axes.get("expert", 1) * axes.get("fsdp", 1))

    def banks(moved):
        return [each for each in moved if len(each[1]) == 3 and each[1][0] in (experts, shard)]

    def traced_moves(run):
        return [(eq.primitive.name, tuple(out.shape), read.dtype)
                for eq in equations(run._compiled.planned.candidate.traced)
                if eq.primitive.name in ("all_gather", "reduce_scatter")
                and isinstance(out := eq.outvars[0].aval, ShapedArray)
                and isinstance(read := eq.invars[0].aval, ShapedArray)]

    def ran_banks(run):
        return banks([(kind, shape, el, op.runs) for op in between_devices(run.executable)
                      if (kind := collective(op.op)) and not op.op.endswith("-start")
                      for shape, el in zip(op.shapes, op.arrays, strict=True)])

    traced = traced_moves(stepping)
    assert not banks(traced) and not ran_banks(stepping), (banks(traced), ran_banks(stepping))
    assert {dt for n, s, dt in traced if n == "all_gather" and s == (32, experts)} == {jnp.dtype(jnp.float32)}
    narrow = {s for n, s, dt in traced if n == "all_gather" and len(s) == 2 and dt == jnp.bfloat16}
    assert {(32, 64), (64, 32), (32, 32)} <= narrow and (32, experts) not in narrow, traced

    # Global dispatch needs all experts on every device, so banks still gather once in bf16 and RS in fp32.
    g_mesh = MeshSpec(**axes).build(jax.devices()[:devices])
    g_run = Trainer(LMObjective(model(wide=False, dispatch="global"), 16), optax.adam(1e-3), key=0,
                    mesh=g_mesh, checkpoints=None, tracker=None, layout=Layout(min_shard=1))
    g_run.compile(g_run.place()[0], shard_batch(g_mesh, next(repeated_token_batch(VOCAB, 8, 17))))
    g_held, g_ran = banks(traced_moves(g_run)), ran_banks(g_run)
    assert all(dt == (jnp.bfloat16 if n == "all_gather" else jnp.float32) for n, _, dt in g_held), g_held
    assert (sum(n == "all_gather" and s in whole for n, s, _ in g_held),
            sum(n == "reduce_scatter" for n, *_ in g_held)) == (3, 3), g_held
    assert (sum(r for k, s, _, r in g_ran if k == "all-gather" and s in whole),
            sum(r for k, *_, r in g_ran if k == "reduce-scatter")) == (3, 3), g_ran
    if jax.default_backend() == "gpu":
        assert {el for k, _, el, _ in g_ran if k == "all-gather"} == {"bf16"}, g_ran


def test_a_loop_recomputing_any_count_of_its_passes_draws_each_pass_as_every_other_count_does():
    """A loop of five passes over a block dropping masks (`dropout_rate`) recomputing none of its passes, its
    first, its first two or three (its scans parted where the count falls) or every one (`Loop.remat`):
    each pass's masks drawn by its place among the passes, so every count trains on the same loss (row
    21945: the parted ones drew apart from the others) and, recomputation moving where the backward finds a
    pass's values and not what they are, the same gradients on par (check 1) with the float64 step's."""
    model = tiny(num_layers=3, dropout_rate=0.25, loop=Loop(5, layers=(1, 2)))

    def trained(remat, dtype=jnp.float32):
        looped = model.clone(dtype=dtype, loop=dataclasses.replace(model.loop, remat=remat))

        def step(variables, ids):
            def loss(params):
                logits = looped.apply({**variables, "params": params}, ids, train=True,
                                      rngs={"dropout": jax.random.key(2)})
                assert isinstance(logits, jax.Array)
                return jnp.mean(logits.astype(jnp.promote_types(logits.dtype, jnp.float32)) ** 2)
            return jax.value_and_grad(loss)(variables["params"])
        return jax.jit(step)

    draw = model_draw(model, (2, 12), VOCAB)
    variables, ids = draw(0)
    losses = {str(remat): float(trained(remat)(variables, ids)[0]) for remat in (False, 1, 2, 3, True)}
    assert len(set(losses.values())) == 1, losses
    two, none = trained(2), trained(remat=False)
    assert_as_exact(lambda variables, ids: two(variables, ids)[1],
                    dew_path(lambda variables, ids: none(variables, ids)[1]), draw,
                    "a loop recomputing a count of its passes", seeds=EXITING_SEEDS["decode"],
                    truth_fn=lambda variables, ids: trained(2, jnp.float64)(variables, ids)[1])


def _recomputed_scan_passes(step) -> int:
    """The recomputations a training step's scans run: each scan's length times the checkpoints its body
    holds."""
    from dew.nn.programs import equations

    recomputed = ("checkpoint", "remat", "remat2")
    return sum(equation.params["length"] * sum(inner.primitive.name in recomputed
                                               for inner in equations(equation.params["jaxpr"].jaxpr))
               for equation in equations(step) if equation.primitive.name == "scan")


def test_a_count_of_passes_given_per_call_recomputes_the_passes_its_remat_names():
    """A loop of five passes drawing nothing, its count given per call (`loop_passes`, one scan of every
    later pass a count may run, each switched on below the count), recomputing its first two
    (`Loop.remat=2`): its scans recompute one later pass for every four a loop recomputing every pass
    recomputes, beside what a loop recomputing none runs (row 21946: every later pass was, the scan read its
    first pass's place alone)."""
    model = tiny(num_layers=3, loop=Loop(5, layers=(1, 2)))
    ids = tokens(jax.random.key(0))
    params = nn.unbox(model.init(jax.random.key(1), ids))["params"]

    def recomputed(remat: bool | int) -> int:
        looped = model.clone(loop=dataclasses.replace(model.loop, remat=remat))

        def loss(params, count):
            logits = looped.apply({"params": params}, ids, train=True, loop_passes=count)
            assert isinstance(logits, jax.Array)
            return jnp.mean(logits.astype(jnp.float32) ** 2)

        return _recomputed_scan_passes(jax.make_jaxpr(jax.grad(loss))(params, jnp.asarray(4)).jaxpr)

    # A recomputed pass's checkpoints beside those every pass's layers hold: one of four later passes'.
    none, two, every = recomputed(remat=False), recomputed(2), recomputed(remat=True)
    assert every > none and (two - none) * 4 == every - none, (none, two, every)


def test_a_rollouts_routing_record_at_a_prelude_loops_capacity_reads_as_its_served_passes():
    """A rollout's routing record held at its engine's capacity of three passes of a loop whose prelude
    visits its first layer twice (`Loop.prelude`, nine slots: the stack's four, the lap's one, two later
    passes' two each), drawn at two passes: the seven slots two passes serve laid where the policy's nine
    read them, each layer's visits in order, the third pass's slots its layers' own (`per_entry_routing`;
    row 21947: the capacity's slots were counted past the stack's alone, and the record refused)."""
    from dew.inference.rollouts import Draw
    from dew.nn.backbones.decoder_stack import Visit
    from dew.objectives.rl.sessions import Call, Session, Status, per_entry_routing

    decoder = tiny(num_layers=4, loop=Loop(3, layers=(1, 3), prelude=(Visit((0, 1), 2),)))
    capacity = decoder.routing_entries()
    assert len(capacity) == 9 and len(decoder.routing_entries(2)) == 7
    # A row each forwarded id: the prompt's three and the first drawn token.
    routes = np.broadcast_to(np.arange(9, dtype=np.int32)[None, :, None], (4, 9, 2))
    drawn = Draw((1, 2, 3), (4, 5), (-1.0, -1.0), "stop", 0, routed_experts=routes, loop_passes=2)
    session = Session("t0", "g0", 0, 0, (Call.of(drawn),), Status.COMPLETED, 1.0)
    (call,) = per_entry_routing(session, decoder, 2).calls
    assert call.routed_experts is not None
    assert np.asarray(call.routed_experts)[0, :, 0].tolist() == [0, 1, 2, 3, 4, 5, 6, 1, 2]


def test_a_loop_recomputes_the_count_of_passes_its_remat_names_and_no_other():
    """A loop of five passes drawing nothing, its later passes each a call of one traced program
    (`_Passes.once`), recomputing its first two (`Loop.remat=2`): its training step holds two of its five
    passes' share of the recomputation a loop recomputing every pass holds, each later pass's program
    recomputed as its place says, where every later pass took the first one's."""
    from dew.nn.programs import equations

    model = tiny(num_layers=3, loop=Loop(5, layers=(1, 2)))
    ids = tokens(jax.random.key(0))
    params = nn.unbox(model.init(jax.random.key(1), ids))["params"]

    def recomputed(remat: bool | int) -> int:
        looped = model.clone(loop=dataclasses.replace(model.loop, remat=remat))

        def loss(params):
            logits = looped.apply({"params": params}, ids, train=True)
            assert isinstance(logits, jax.Array)
            return jnp.mean(logits.astype(jnp.float32) ** 2)

        step = jax.make_jaxpr(jax.grad(loss))(params).jaxpr
        return sum(equation.primitive.name in ("checkpoint", "remat", "remat2")
                   for equation in equations(step))

    # Each recomputed pass holds its program's checkpoints: two of the five passes' share of every one's.
    none, two, every = map(recomputed, (False, 2, True))
    assert every > none and (two - none) * model.loop.steps == (every - none) * 2, (none, two, every)


@attending("reference")
@pytest.mark.parametrize("window", [None, 4], ids=["own caches", "later passes windowed"])
def test_a_loops_prelude_visit_decodes_as_its_prefill_each_lap_in_its_own_entries(window):
    """A four-layer stack whose layers 1 and 2 loop twice, its prelude's layer 0 visited in two damped laps
    (`Loop.prelude`), decoded a token at a time, is on par with its prefills (check 1), its later passes
    reading their own caches or a window of theirs beside the first pass's (`pass_kv_window`): the second lap
    reads and writes entries of its own, a first pass's, after the stack's and before the block's later
    pass's, as the routing record and the count of runs name them; a visit of one lap is the layer run
    once."""
    from dew.nn.backbones.decoder_counts import layer_passes
    from dew.nn.backbones.decoder_stack import Visit
    from dew.nn.backbones.looping import routed_physical

    plain = tiny(num_layers=4, loop=Loop(2, layers=(1, 3), pass_kv_window=window))
    visited = plain.clone(loop=dataclasses.replace(plain.loop, prelude=(Visit((0, 1), 2),)))
    draw = model_draw(visited, (2, 12), VOCAB)
    prompt = 8
    assert_as_exact(lambda params, ids: decoded(visited, params, ids, prompt)[0],
                    dew_path(prefixes_forward(visited, prompt)), draw, "a prelude visit's decode",
                    seeds=EXITING_SEEDS["decode"], truth_fn=jax.jit(visited.clone(dtype=jnp.float64).apply))
    variables, ids = draw(0)
    _, cache = decoded(visited, variables, ids, prompt)
    assert cached_layers(cache) == list(range(4 + 1 + 2))
    assert routed_physical(visited.loop, 4) == (0, 1, 2, 3, 0, 1, 2)
    assert [layer_passes(visited, layer) for layer in range(4)] == [2, 2, 2, 1]
    once = plain.clone(loop=dataclasses.replace(plain.loop, prelude=(Visit((0, 1), 1),)))
    np.testing.assert_array_equal(np.asarray(jax.jit(once.apply)(variables, ids)),
                                  np.asarray(jax.jit(plain.apply)(variables, ids)))


def test_a_loop_whose_prelude_visits_nothing_records_and_resumes_as_before_it_had_one():
    """A loop visiting no prelude span (`Loop.prelude`, empty) records the configuration a loop before the
    field did (`dew._records.ADDED`, row 21948), so a run saved then resumes as one model; a loop visiting
    one computes another, which a resume from that record refuses."""
    from dew._computing import computing_differences
    from dew.nn.backbones.decoder_stack import Visit
    from dew.registry import from_record, to_record

    loop = Loop(2, layers=(1, 3))
    # A record written before the field: the loop's own without it.
    record = to_record(loop, Loop)
    assert isinstance(record, dict)
    saved = {name: value for name, value in record.items() if name != "prelude"}
    assert from_record(Loop, saved) == loop
    assert not computing_differences(Loop, to_record(loop, Loop), saved, saved=(False, True))
    visited = to_record(dataclasses.replace(loop, prelude=(Visit((0, 1), 2),)), Loop)
    assert computing_differences(Loop, visited, saved, saved=(False, True))
