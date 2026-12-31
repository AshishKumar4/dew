"""Looped stacks share weights, retain separate decode caches and pool gradients across passes."""

import collections
import contextlib
import dataclasses
import functools
import itertools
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
    assert_forwards_alike,
    attending,
    compiled_apply,
    decode_steps,
    float64_twin,
    model_draw,
    prefixes_forward,
    scanning,
    with_logit_cotangent,
)
from reference_error import assert_as_exact, assert_rows_near, dew_path, widened, with_gradients
from sharded import between_devices
from token_support import repeated_token_batch, token_rows

from dew.batch import TEXT_KEY, leaves_by_path, unboxed
from dew.distributed.batches import shard_batch
from dew.lora import LoRA
from dew.mesh import DEFAULT_RULES
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.backbones.decoder_block import REMAT_POLICIES, Mixture, RematPolicy
from dew.nn.backbones.decoder_stack import Loop
from dew.nn.backbones.embeddings import prepared_embeddings
from dew.nn.backbones.layer_names import group_layers
from dew.nn.backbones.looping import LoopPiece
from dew.nn.cross_pass import CrossPass
from dew.nn.engram import Engram
from dew.nn.hyper_connections import HyperConnections
from dew.nn.inspection import QK
from dew.nn.kernels import generation
from dew.nn.pass_rules import Matrix, ResidualReads, TimeReads, later_times, theta_moved
from dew.nn.programs import equations, scan_body, scan_counts, shape_of
from dew.nn.protocols import EXITS, GATHERED_COPY
from dew.nn.residuals import Residual
from dew.nn.sharding import boxed, boxed_axes, placing
from dew.objectives.base import Step
from dew.objectives.lm import LMObjective
from dew.optim import QKClipState, scale_by_qk_clip
from dew.telemetry.instrumentation import hlo_instructions
from dew.training import Layout, MeshSpec, Trainer, TrainerAdvanced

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


ONE_PASS_SEEDS = 8
"""A loop of one pass against the decoder without it: one function in two programs, whose errors from
float64 pair draw by draw, resolved at the fewest seeds (`FEWEST_SEEDS`)."""


@attending("reference")
def test_a_decoder_gains_a_loop_over_its_own_block_that_one_pass_leaves_as_it_was(rng):
    """A loop of one pass, of a block or of blocks, is its decoder; walked a piece a call, gated or not."""
    plain = tiny(num_layers=4, loop=None)
    ids = tokens(rng)
    params = nn.unbox(plain.init(rng, ids))
    once, twice = plain.with_passes(1, (1, 3)), plain.with_passes(2, (1, 3))
    assert twice.loop == Loop(2, step_norm=False, layers=(1, 3))
    # A loop of several blocks (`Loop.blocks`) runs each block's passes as a loop of one does.
    blocks = [plain.with_loop(Loop(steps, step_norm=False, blocks=((0, 1), (2, 3)))) for steps in (1, 2)]
    for looped, label in ((once, "a loop of one pass"), (blocks[0], "a loop of blocks of one pass")):
        assert_forwards_alike(lambda tokens, looped=looped: looped.apply(params, tokens), (plain, params),
                              lambda seed: (tokens(jax.random.key(seed)),), label, seeds=ONE_PASS_SEEDS)
    for looped in (twice, blocks[1]):
        assert not np.array_equal(looped.apply(params, ids), plain.apply(params, ids))
    assert plain.with_passes(2) is None and plain.with_passes(None, (1, 3)) is None
    assert twice.with_passes(4).loop == Loop(4, step_norm=False, layers=(1, 3))

    def walked(model, params, tokens, plan, carry=None):
        for kind, block in plan:
            piece = LoopPiece(kind, carry, jnp.int32(1) if kind == "later" else None, block)
            carry = model.apply(params, tokens, loop_piece=piece, method="hidden_and_mtp_inputs")[0]
        return model.apply(params, carry, method="logits_from_hidden")
    plan = (("opened", 0), ("later", 0), ("opened", 1), ("later", 1), ("closed", 1))
    assert_forwards_alike(lambda tokens: walked(blocks[1], params, tokens, plan), (blocks[1], params),
                          lambda seed: (tokens(jax.random.key(seed)),), "a loop of blocks walked in pieces",
                          seeds=ONE_PASS_SEEDS)
    # A gated loop's coda runs in its closing piece alone: layer 3 shares layer 2's keys and values.
    gated = plain.clone(kv_shared_layers=(3,), loop=Loop(2, step_norm=False, layers=(1, 3), exit_gate=True))
    held = nn.unbox(gated.init(rng, ids))
    np.testing.assert_array_equal(walked(gated, held, ids, plan[:2] + plan[-1:]), gated.apply(held, ids))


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
            "a rule over two passes": lambda: _ruled(2), "a rule over three passes": lambda: _ruled(3),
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


def test_an_implicit_loops_theta_starts_where_the_loop_says_and_a_held_theta_stays():
    """An implicit loop's θ starting value (`Loop.theta_init`, row 15398): a decoder drawn whole draws every
    channel of θ at it, in float32, every row where θ holds one a later pass (`theta_passes`), at zero where
    it says none, as a later pass's rule draws its Δ (`Matrix`, an implicit loop's alone, which its record
    rebuilds: row 15375), the decoder it loops (`_theta_method`); a decoder gaining the loop over a loaded
    source holding no θ draws it there too (`Pretrained.with_model`), and a source holding θ keeps its own
    whatever start a model in its place states; and a resume compares no start, which the checkpoint's θ
    replaces (`differing_records`), where it compares the loop's block."""
    from dew.interop import Pretrained
    from dew.registry import ModelConfig, from_record, to_record
    from dew.training.startup import differing_records

    ids, ruled = jnp.zeros((2, 8), jnp.int32), _ruled(2)
    started = jax.jit(ruled.init)(jax.random.key(0), ids)["params"]
    assert started["loop_rule_delta"].shape == (ruled.emb_features, ruled.emb_features)
    assert not any(np.any(np.asarray(started[name])) for name in ("loop_theta", "loop_rule_delta"))
    assert from_record(Loop, to_record(ruled.loop, Loop)) == ruled.loop
    with pytest.raises(ValueError):
        Loop(2, step_norm=False, rule=Matrix())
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


def test_a_cut_counts_dropout_masks_are_the_uncut_counts():
    """A cut count whose passes draw dropout masks computes the uncut count's logits, its one scan giving each
    pass its own row of the step's key: a held pass draws the masks its run would (`DROPPING`). (A fixed loop
    runs its last pass apart, its coda reading the block, so its passes split the key otherwise.)"""
    capped, counted = _capped(DROPPED)
    given = (*with_logit_cotangent(drawn(capped, *COUNTED_TOKENS), VOCAB, 0x7C0)(0), jnp.int32(COUNTED_CAP))
    uncut = capped.clone(loop=dataclasses.replace(capped.loop, backprop_steps=None))
    np.testing.assert_array_equal(np.asarray(counted(*given)["logits"]),
                                  np.asarray(_scored(uncut, counted=True)(*given)["logits"]))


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


def test_a_trained_cut_loops_backward_memory_falls_with_its_backprop_steps():
    """A training call's later passes, calls of one program (`_Passes.once`), cut statically
    (`backprop_steps`): at six passes the gradient's compiled program keeps no residual of a pass before the
    cut, so its temporary bytes fall as the passes it trains through do, from every pass to three to the
    last alone (row 20300: its cut a traced stop kept every pass's backward)."""
    ids = tokens(jax.random.key(0))

    def temporaries(backprop_steps):
        loop = Loop(6, layers=(1, 3), step_norm=False, backprop_steps=backprop_steps)
        model = tiny(num_layers=4, loop=loop)
        variables = model.init(jax.random.key(1), ids)

        def loss(params):
            return jnp.sum(model.apply({**variables, "params": params}, ids, train=True))

        compiled = jax.jit(jax.grad(loss)).lower(variables["params"]).compile()
        return compiled.memory_analysis().temp_size_in_bytes

    held = [temporaries(steps) for steps in (None, 3, 1)]
    assert held[0] > held[1] > held[2], held


@pytest.mark.parametrize("name", ["a block, its last two passes trained", FIRST_EXIT, READS_CUT])
def test_a_cut_counts_memory_grows_by_its_held_passes_rows_alone(name):
    """Where a cut count's passes exit nowhere its step's compiled temporaries grow by the held passes' rows
    alone as its cap grows, where a branch of every pass saved its residuals (row 16817)."""
    def temporaries(cap: int) -> int:
        capped, counted = _capped(name, cap=cap)
        given = with_logit_cotangent(drawn(capped, *COUNTED_TOKENS), VOCAB, 0x7C0)(0)
        compiled = jax.jit(counted).lower(*given, jnp.int32(cap // 2)).compile()
        return compiled.memory_analysis().temp_size_in_bytes

    four, eight = temporaries(COUNTED_CAP), temporaries(2 * COUNTED_CAP)
    assert eight < 1.25 * four, (four, eight)


def test_a_counted_decoders_looped_override_takes_its_stream():
    """A decoder subclass postprocessing its looped stack's stream (`CausalTransformer.looped`), its override
    declaring the keywords the stack is called with, under a lifted transform of its own (`nn.jit`), at a
    count given per call over a loop scoring its first pass's exit apart: its override takes and returns the
    stream, the first exit's taps relayed to the final norm and head beside it only where its own loop runs
    in the caller's trace (`pass_rules.relaying`), and the call's logits, exits and every gradient are the
    same override's over a loop of that many passes (row 17134's review: the override was handed the final
    pair, then a keyword of the relay's own)."""
    class Doubled(CausalTransformer):
        def looped(self, x, *, train, decode, per_layer_input, attention_metadata, passes):
            def doubled(module: CausalTransformer, x):
                return 2 * CausalTransformer.looped(
                    module, x, train=train, decode=decode, per_layer_input=per_layer_input,
                    attention_metadata=attention_metadata, passes=passes)
            return nn.jit(doubled)(self, x)

    loop = Loop(COUNTED_CAP, **SCORED_FIRST[FIRST_EXIT])
    capped = Doubled(**{"vocab_size": VOCAB, **TINY_DECODER, "num_layers": 4, "tie_embeddings": False,
                        "dtype": "float32", "loop": loop})
    plain = with_logit_cotangent(drawn(capped, *COUNTED_TOKENS), VOCAB, 0x7C5)
    fixed = capped.clone(loop=dataclasses.replace(loop, steps=2))

    def draw(seed):
        return (*plain(seed), jnp.int32(2))

    assert_as_exact(_scored(capped, counted=True), dew_path(_scored(fixed, counted=False)), draw,
                    "a doubling override's loop at 2 of 4 passes", seeds=COUNTED_SEEDS,
                    truth_fn=_scored(fixed.clone(dtype=jnp.float64), counted=False))


def test_a_counts_skipped_pass_writes_no_zero_of_a_layer_beside_its_codes():
    """A count of passes given per call over a block whose layer holds a leaf no gradient reaches (integer
    codes, as a frozen low-precision bank's are) beside its matrices: no switch's skipped branch, forward or
    transposed, fills an output with a zero of a parameter's type, each floating leaf of the layer read
    through its tap (`pass_rules.gradient_taps`) beside the codes, which none taps. A layer was tapped only
    where every leaf was, so one leaf no tap takes left all its matrices to a skipped pass's zero copies
    (row 16999)."""
    model = tiny(num_layers=4, dtype="float32", loop=Loop(COUNTED_CAP, layers=(1, 3)))
    tree, ids, cotangent = with_logit_cotangent(drawn(model, *COUNTED_TOKENS), VOCAB, 0x7C1)(0)
    layer = next(name for name in tree["params"] if 1 in (group_layers(name) or ()))
    codes = jnp.zeros((8,), jnp.uint8)

    def gradients(params, count):
        def loss(params):
            coded = {**params, layer: {**params[layer], "codes": codes}}
            logits = jnp.asarray(model.apply({**tree, "params": coded}, ids, train=True, loop_passes=count))
            return jnp.sum(logits * cotangent.astype(logits.dtype))
        return jax.grad(loss)(params)

    program = jax.make_jaxpr(gradients)(tree["params"], jnp.int32(2))
    filled = _filled(program.jaxpr, tree["params"])
    assert not filled, filled


LOOKUP = Engram(layer_ids=(1,), num_embeddings=(), max_ngram_size=3, vocab_size=VOCAB, n_heads=2, head_dim=4,
                compressed_vocab_size=VOCAB)
"""An n-gram table the second layer looks its rows up in."""


def test_a_gathered_counts_skipped_pass_writes_no_zero_of_a_layer_beside_its_table():
    """A gathered loop (`Loop.gathered`) over four devices splitting its parameters (FSDP), its passes reading
    their residuals over streams, a layer of its block looking rows up in an n-gram table (`Engram`), which
    the passes' region reads where it lies, on the mesh outside it (its axes boxed as a run reads them): at a
    count of passes given per call no switch's skipped branch, forward or transposed, fills an output with a
    zero of a parameter's type, the layer's other parameters read through their taps beside the table, which
    none taps (`pass_rules.gradient_taps`). The table left every leaf of its layer untapped (row 16999); and
    the lookup's ids, a per-token input of the call, lie as the stream's rows inside the region, where they
    were read whole and the lookup's projection, its gradient one each device's rows sum, was refused."""
    model = tiny(num_layers=4, dtype="float32", engram=LOOKUP, hyper_connections=HyperConnections(hc_mult=2),
                 loop=Loop(COUNTED_CAP, layers=(1, 3), step_norm=False, rule=ResidualReads(1, TimeReads(3)),
                           gathered=True))
    tree, *rest = with_logit_cotangent(drawn(model, *COUNTED_TOKENS), VOCAB, 0x7C0)(0)
    layout, mesh = Layout(min_shard=1), MeshSpec(fsdp=4).build(jax.devices()[:4])
    # The axes its modules boxed each parameter in, as a run reads them: the table's first its vocabulary's.
    axes = boxed_axes(jax.eval_shape(model.init, jax.random.key(0), rest[0]))
    with jax.set_mesh(mesh), nn.logical_axis_rules(DEFAULT_RULES), placing(layout), boxed(axes):
        placed = jax.device_put(tree, layout.shardings(mesh, tree))
        program = jax.make_jaxpr(_scored(model, counted=True))(placed, *rest, jnp.int32(2))
    filled = _filled(program.jaxpr, tree["params"])
    assert not filled, filled


def test_a_cut_drawn_counts_passes_sow_and_exit_as_the_uncut_loops_a_row_a_pass():
    """A cut count's passes (`loop_window`) sow a record a later pass in pass order, each beside whether it
    ran, the routers' choices those of the loop that cuts no pass (one scan of every pass), where the held
    passes' and the window's scans each appended their own; and a loop over hyper-connections' streams
    exits each pass's collapsed state, a row a later pass (row 16817)."""
    from dew.nn.moe import ROUTER_COLLECTION, ROUTER_INDICES, ROUTER_RAN

    ids = tokens(jax.random.key(1))

    def routing(cut: int | None):
        loop = Loop(COUNTED_CAP, layers=(1, 3), step_norm=False, backprop_steps=cut)
        model = tiny(num_layers=4, loop=loop, mixture=Mixture(experts=4, top_k=2, layers=(1, 2)))
        variables = nn.unbox(model.init(jax.random.key(0), ids))
        run = jax.jit(lambda count: model.apply(variables, ids, train=True, mutable=[ROUTER_COLLECTION],
                                                loop_passes=count)[1][ROUTER_COLLECTION])
        chosen = (ROUTER_RAN, ROUTER_INDICES)
        return lambda count: {path: np.asarray(leaf)
                              for path, leaf in jax.tree_util.tree_leaves_with_path(run(jnp.int32(count)))
                              if isinstance(path[-2], jax.tree_util.DictKey) and path[-2].key in chosen}

    cutting, uncut = routing(1), routing(None)
    for count in (1, 2, COUNTED_CAP):
        cut, whole = cutting(count), uncut(count)
        assert cut.keys() == whole.keys(), sorted(set(cut) ^ set(whole))
        for path, leaf in whole.items():
            np.testing.assert_array_equal(cut[path], leaf, err_msg=str(path))
    # Streams loop by residual reads (`ResidualReads`), each pass's exit their collapse (`exit_states`).
    looped = Loop(COUNTED_CAP, step_norm=False, exit_gate=True, backprop_steps=1,
                  rule=ResidualReads(1, TimeReads(3)))
    streams = tiny(num_layers=4, hyper_connections=HyperConnections(hc_mult=2), loop=looped, dtype="float32")
    tree = nn.unbox(jax.eval_shape(streams.init, jax.random.key(0), ids))
    _, sown = jax.eval_shape(functools.partial(streams.apply, train=True, mutable=["exits"]), tree, ids,
                             loop_passes=jnp.int32(3))
    shapes = [state.shape for state in sown["exits"]["states"]]
    assert shapes == [(*ids.shape, streams.emb_features)] * (COUNTED_CAP - 1), shapes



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


def test_each_exits_coda_replays_its_own_routing():
    """Where every pass exits through a routed coda (`Loop(exits=True)`), the record holds each exit's coda
    its own entries after the later passes' blocks (`looping.routed_exit_offset`), the last pass's coda the
    stack's own: moving one exit's entries moves that pass's exit state alone, each other pass's exit as it
    was, bit for bit, and moving the stack's own moves the logits and no exit."""
    from dew.nn.backbones.looping import routed_exit_offset, routed_layers

    experts, loop = 4, Loop(3, layers=(1, 3), step_norm=False, exits=True)
    model = tiny(num_layers=4, loop=loop, mixture=Mixture(experts=experts, top_k=2), dtype='float32')
    ids = tokens(jax.random.key(1))
    variables = nn.unbox(model.init(jax.random.key(0), ids))

    def run(record):
        logits, sown = model.apply(variables, ids, train=True, mutable=['exits'],
                                   routed_experts=jnp.asarray(record))
        return np.asarray(logits), [np.asarray(state) for state in sown['exits']['states']]

    record = np.zeros((*ids.shape, routed_layers(loop, 4), 2), np.int32)
    record[..., 1] = 1
    logits, states = run(record)
    assert len(states) == loop.steps - 1
    for of, slot in [*((of, routed_exit_offset(loop, 4, of)) for of in range(loop.steps - 1)), (None, 3)]:
        moved = record.copy()
        moved[:, :, slot] = (record[:, :, slot] + 2) % experts
        moved_logits, moved_states = run(moved)
        for at, (state, was) in enumerate(zip(moved_states, states, strict=True)):
            assert np.array_equal(state, was) == (at != of), (of, at)
        assert np.array_equal(moved_logits, logits) == (of is not None), of


def test_a_count_of_passes_captures_the_calls_the_loop_it_stands_for_does():
    """Under a capture of each module's call (`capture_intermediates`) a count of passes given per call
    captures each call its passes make, in their order, as the loop it stands for does. A cut count's are
    those of the loop that cuts no pass, before a coda, where a pass's exit and its step both read the
    stack's final norm, and over the whole stack, whose exit's norm is its step norm
    (`loop_window.window_taken`: one scan of every pass; row 16817). A count scoring its first pass's exit
    captures its fixed loop's: the skipped exit's zero is its switch's, where a zero formed by calling the
    norm on zeros captured one more call. A capture of every method's output, whose helpers return no array,
    works for unrolled passes and is refused under a scan, which cannot stack them."""
    ids = tokens(jax.random.key(1))

    def captured(loop: Loop, count: int | None = None, *, train: bool = True, capture=True):
        model = tiny(num_layers=4, loop=loop, dtype="float32")
        tree = nn.unbox(jax.eval_shape(model.init, jax.random.key(0), ids))
        held = {}

        def run(tree, ids, count):
            given = {} if count is None else {"loop_passes": count}
            _, sown = model.apply(tree, ids, train=train, capture_intermediates=capture,
                                  mutable=["intermediates", "exits"], **given)
            held.update(jax.tree.map(lambda leaf: getattr(leaf, "shape", None), sown["intermediates"]))

        jax.eval_shape(run, tree, ids, None if count is None else jnp.int32(count))
        return held

    for layers in ((1, 3), None):
        gated = Loop(COUNTED_CAP, layers=layers, exit_gate=True)
        assert captured(dataclasses.replace(gated, backprop_steps=1), 3) == captured(gated, 3)
    scored = Loop(3, layers=(1, 3), exits=(0,))
    assert captured(scored, 3, train=False) == captured(scored, train=False)
    exiting = Loop(3, layers=(1, 3), exit_gate=True)
    assert "looped" in captured(exiting, capture=lambda module, method: True)
    with pytest.raises(ValueError):
        captured(exiting, 2, capture=lambda module, method: True)


def _runs_nothing(branch) -> bool:
    """Whether `branch` runs no pass: no equation but a fill or a placement (a skipped pass's switch, its
    outputs its inputs or zeros)."""
    return bool(branch.outvars) and all(eqn.primitive.name in ("broadcast_in_dim", "reshard")
                                        for eqn in branch.eqns)


def _handing_on(branch) -> bool:
    """Whether `branch` hands its carry on whole (a drawn count's skipped pass, `counted_branch`)."""
    return bool(branch.outvars) and all(out in branch.invars for out in branch.outvars)


SCORED_EXITS_SEEDS = 8
"""Check 1's declared seeds for a loop scoring its first pass's exit against the loop every pass exits: two
programs, which run different bodies."""


def _executed_products(graph, times: int = 1) -> int:
    """The dot products `graph` executes, in every program it calls: a scan's body's as many times as it
    steps, each branch of a switch's."""
    total = 0
    for equation in graph.eqns:
        total += times * (equation.primitive.name == "dot_general")
        steps = times * equation.params.get("length", 1) if equation.primitive.name == "scan" else times
        for value in equation.params.values():
            for held in (value if isinstance(value, (tuple, list)) else (value,)):
                inner = getattr(held, "jaxpr", held)
                if hasattr(inner, "eqns"):
                    total += _executed_products(inner, steps)
    return total


def test_a_count_of_one_pass_runs_no_coda_for_its_first_exit():
    """A loop scoring its first pass's exit (`Loop.exits` of `(0,)`) at a count of passes given per call
    runs that exit's coda only under a switch whose skipped branch runs nothing, its carry handed on and its
    exit's state its switch's zero (`looping._first_exit`): every product it adds to the loop scoring no
    earlier exit is that switch's run's, so a call of one pass runs the coda once, for its last exit. The
    first exit's coda ran at every count, its state zeroed after where no later pass ran (row 17001)."""
    plain = tiny(num_layers=4, loop=Loop(3, layers=(1, 3)), dtype="float32")
    scored = plain.clone(loop=Loop(3, layers=(1, 3), exits=(0,)))
    ids = jnp.asarray(np.random.default_rng(17001).integers(0, VOCAB, (2, 8)), jnp.int32)
    variables = plain.init(jax.random.key(0), ids)

    def products(model) -> tuple[int, int]:
        # Every product, and those the runs of switches whose skipped branch runs nothing hold.
        program = jax.make_jaxpr(lambda tree, count: model.apply(tree, ids, mutable=["exits"],
                                                                 loop_passes=count))(variables, jnp.int32(1))
        runs = [eqn.params["branches"] for eqn in equations(program.jaxpr) if eqn.primitive.name == "cond"]
        switched = sum(_executed_products(run[-1].jaxpr) for run in runs if _runs_nothing(run[0].jaxpr))
        return _executed_products(program.jaxpr), switched

    (whole, switched), (plain_whole, plain_switched) = products(scored), products(plain)
    assert whole > plain_whole and switched - plain_switched == whole - plain_whole, (
        whole, switched, plain_whole, plain_switched)


@pytest.mark.parametrize("train", [False, True], ids=["scanned", "called once"])
def test_a_loop_scoring_some_passes_exits_runs_only_their_codas(train):
    """A loop whose `exits` names some earlier passes (a loss's nonzero weights) gives those alone their exit,
    each the one every pass exiting gives it, and runs no coda for the rest: its output and its exit's state
    on par with the every-pass loop's (check 1 from float64, two programs), one exit state sown where that
    sows three, and fewer products by the skipped codas. Its two passes between its scored one and its last
    run as one run of passes: under one scan, or each a call of one program in training (`_Passes.form`)."""
    from dew.nn.backbones.decoder_counts import final_norm_runs, layer_passes

    every = tiny(num_layers=4, loop=Loop(4, layers=(1, 3), exits=True), dtype="float32")
    scored = every.clone(loop=Loop(4, layers=(1, 3), exits=(0,)))
    assert Loop(3, exits=(0, 1)).exits_at(1) and not Loop(3, exits=(0,)).exits_at(1)
    with pytest.raises(ValueError):
        Loop(3, exits=(2,))
    # A count set later keeps the scored passes of its own loop, a phase of one pass none (a phased fit's
    # `with_passes(1)`), and holds a stated tuple to that count.
    assert scored.with_passes(1).loop.exits is False and scored.with_passes(2).loop.exits == (0,)
    with pytest.raises(ValueError):
        scored.with_passes(1, exits=(0,))
    ids = jnp.asarray(np.random.default_rng(0).integers(0, VOCAB, (2, 8)), jnp.int32)
    variables = every.init(jax.random.key(0), ids)

    def run(model):
        def outputs(tree, ids):
            out, sown = model.apply(tree, ids, train=train, mutable=["exits"])
            return {"output": out, "exit states": sown["exits"]["states"]}
        return outputs

    def first_exit(model):
        # The output and the scored pass's exit state, which both loops sow first.
        def outputs(tree, ids):
            held = run(model)(tree, ids)
            return {"output": held["output"], "exit": held["exit states"][0]}
        return outputs

    sown = [jax.eval_shape(run(model), variables, ids)["exit states"] for model in (every, scored)]
    assert [len(states) for states in sown] == [3, 1]
    assert_as_exact(first_exit(scored), dew_path(first_exit(every)), drawn(every, 8),
                    f"a loop scoring its first pass's exit, {'called once' if train else 'scanned'}",
                    seeds=SCORED_EXITS_SEEDS, truth_fn=first_exit(every.clone(dtype=jnp.float64)))

    def dots(model) -> int:
        def forward(tree):
            return model.apply(tree, ids, train=train, mutable=["exits"])

        return _executed_products(jax.make_jaxpr(forward)(variables).jaxpr)

    assert dots(scored) < dots(every)
    # The counts read the same: the coda runs at each scored exit and at the last pass, the final norm at
    # each scored exit.
    assert [layer_passes(model, 3) for model in (every, scored)] == [4, 2]
    assert final_norm_runs(every) - final_norm_runs(scored) == 2 * int(every.normed_output)


def test_a_looped_decoder_states_what_its_gathered_passes_read():
    """Only eligible loop layers gather. Scoring every pass adds the coda and the embedding a tied head
    multiplies by. A loop passing messages gathers its block as any other, its merges held whole, each
    read replicated, as a residual read's (`loop_gathering.summed_reads`)."""
    from dew.nn.backbones.loop_gathering import gatherable

    model = tiny(num_layers=4, loop=Loop(3, layers=(1, 3)))
    assert model.loop_gathered() is False and model.gathered_span() == (1, 3)
    for path, rank in ((("layers_1", "mlp", "up_proj", "kernel"), 2),
                       (("layers_1_2", "attn", "q", "kernel"), 3)):
        assert model.gathered_reads(path, rank) and model.summed_reads(path, rank)
    assert model.gathered_reads(("norm", "scale"), 1) and not model.summed_reads(("norm", "scale"), 1)
    outside = ((("layers_0", "mlp", "up_proj", "kernel"), 2), (("layers_3", "norm", "scale"), 1),
               (("embed_tokens", "embedding"), 2))
    assert not any(model.gathered_reads(path, rank) for path, rank in outside)
    exiting = model.clone(loop=Loop(3, layers=(1, 3), exits=True), tie_embeddings=True)
    assert exiting.gathered_span() == (1, 4) and exiting.gathered_reads(("embed_tokens", "embedding"), 2)
    assert tiny(loop=None).loop_gathered() is None
    messages = CrossPass(block_size=2, rank=4)
    passing = tiny(num_layers=4, loop=Loop(3, layers=(1, 3), step_norm=False, messages=messages,
                                           gathered=True))
    variables = passing.init(jax.random.key(0), jnp.zeros((1, 4), jnp.int32))
    assert gatherable(variables, passing.gathered_span(), fsdp=2)
    merge = ("layers_1", "cross_pass_mlp", "input_down")
    assert passing.gathered_reads(merge, 2) and not passing.summed_reads(merge, 2)
    assert gatherable(model.init(jax.random.key(0), jnp.zeros((1, 4), jnp.int32)), model.gathered_span(),
                      fsdp=2)


FSDP_CASES = {"by state": (None, False), "by residual reads": (ResidualReads(1, TimeReads(3)), False),
              "by residual reads, refined": (ResidualReads(1, TimeReads(3)), True)}
"""The looped FSDP step's cases: its later passes' rule, and whether a refinement toward the best pass rides
on its loss."""


@functools.cache
def _fsdp_reductions(case: str | None, gathered: bool = False, split: int = 1,
                     tensor: int = 1) -> tuple[int, ...]:
    """What a 4-device step of `FSDP_CASES[case]`'s looped decoder (None: the decoder unlooped, which no case
    changes) moves between devices, compiled once a process: its loop's exchanges, the matrices'
    reductions (per microbatch, the commit's once a window), those scattered, and those reduced whole."""
    from dew.objectives.refinement import RefinementLoss

    rule, refined = FSDP_CASES[case] if case is not None else (None, False)
    stated = {} if rule is None else {"step_norm": False, "rule": rule}
    loop = None if case is None else Loop(3, layers=(1, 3), gathered=gathered, **stated)
    mesh = MeshSpec(fsdp=4 // tensor, tensor=tensor)
    advanced = TrainerAdvanced(layout=Layout(min_shard=1))
    term = RefinementLoss(0.5, target="best") if refined else None
    objective = LMObjective(tiny(num_layers=4, loop=loop), 16, refinement=term,
                            pass_weights="mean" if term else None)
    trainer = Trainer(objective, optax.adam(1e-3), split=split,
                      key=jax.random.key(0), mesh=mesh, advanced=advanced, checkpoints=None, tracker=None)
    trainer.device_mesh = mesh.build(jax.devices()[:4])
    state, _, _ = trainer.place()
    trainer.compile(state, shard_batch(trainer.device_mesh, next(repeated_token_batch(VOCAB, 8, 17))))
    assert trainer.executable is not None
    commit = trainer._compiled.planned.commit
    # Count a step's reductions once per microbatch and the commit's once per window.
    programs = ((trainer.executable, split), *(() if commit is None else ((commit.executable, 1),)))
    moving = [(op, calls) for program, calls in programs for op in between_devices(program)]
    reduced = [(op, calls * round(op.runs) * sum(len(shape) == 2 for shape in op.shapes))
               for op, calls in moving if {"all-reduce", "reduce-scatter"} & {op.op, *op.fused}]
    exchanged = sum("all-to-all" in {instruction.op, *instruction.fused} and any(
        "loop_read" in str(at.op_name) or "loop_shift" in str(at.op_name) for at in instruction.traced)
        for instruction, _ in moving)
    shapes = {x.shape for x in jax.tree.leaves(state.variables["params"]) if x.ndim == 2}
    scattered = sum(n for op, n in reduced if "reduce-scatter" in {op.op, *op.fused})
    whole = sum(n for op, n in reduced if "all-reduce" in {op.op, *op.fused}
                and shapes.intersection(op.shapes)
                and not any("dew_float64_sum" in str(at.op_name) for at in op.traced))
    return exchanged, sum(count for _, count in reduced), scattered, whole


# Its cases run in one process, which compiles the unlooped step their checks share once.
@pytest.mark.shared_setup("looped fsdp")
@pytest.mark.parametrize("case", FSDP_CASES)
def test_a_looped_fsdp_step_reduces_each_layers_gradients_once_where_its_passes_read_it_gathered(case):
    """A gathered block reduces matrices once per window. Residual reads stay replicated."""
    found = [_fsdp_reductions(None), _fsdp_reductions(case, gathered=True), _fsdp_reductions(case)]
    (_, once, *_), (_, gathered, scattered, whole), (_, sharded, *_) = found
    assert gathered < sharded if FSDP_CASES[case][1] else gathered <= once < sharded, found
    assert scattered and not whole and not any(row[0] for row in found), found
    split = _fsdp_reductions(case, gathered=True, split=2)
    exchanged, windowed, committed, held = split
    assert not exchanged and not held and windowed < 2 * gathered, (found, split)
    assert scattered <= committed < 2 * scattered, (found, split)
    if FSDP_CASES[case][0] is None:
        assert not _fsdp_reductions(case, gathered=True, split=2, tensor=2)[0]


@pytest.mark.mesh(devices=4)
def test_a_refined_gathered_loops_query_reads_its_blocks_copies_stacked_as_its_matrices():
    """A bf16 looped decoder over four devices reading its block gathered (`Loop.gathered`), a refinement
    toward its best pass querying its own gathered block (`loop_gathering.query_weights`), its step one
    microbatch, so no window hands the block, its leaves held whole, its compute copies on: the query hands
    each matrix's copy stacked as it hands the matrix (`COPIES` at a handed path, `sharding.handed_over`), so
    the step after the first, whose state holds the copies, runs and its loss is finite."""
    from dew.nn.kernels.generation import chosen
    from dew.objectives.refinement import RefinementLoss
    from dew.training.narrow import held_copies

    loop = Loop(3, layers=(1, 3), gathered=True, step_norm=False, rule=ResidualReads(1, TimeReads(3)))
    objective = LMObjective(tiny(num_layers=4, loop=loop, dtype=jnp.bfloat16), 16,
                            refinement=RefinementLoss(0.5, target="best"), pass_weights="mean")
    mesh = MeshSpec(fsdp=4)
    trainer = Trainer(objective, optax.adam(1e-3), split=1, key=jax.random.key(0), mesh=mesh,
                      advanced=TrainerAdvanced(layout=Layout(min_shard=1_000_000, tolerance=1.0)),
                      checkpoints=None, tracker=None)
    trainer.device_mesh = mesh.build(jax.devices()[:4])
    with chosen(narrow_copies="on"):
        state = trainer.place()[0]
        batch = shard_batch(trainer.device_mesh, next(repeated_token_batch(VOCAB, 8, 17)))
        stepped, *_ = trainer.compile(state, batch)(state, batch)
        _, loss, *_ = trainer.compile(stepped, batch)(stepped, batch)
    assert held_copies(stepped.compute), "the first step leaves the second its compute copies"
    assert all(np.isfinite(np.asarray(leaf)).all() for leaf in jax.tree.leaves(loss)), loss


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


def test_a_loop_whose_routers_change_by_pass_runs_any_count_over_the_rows_it_was_made_with():
    """A plain loop's routers keep a row of change for each later pass of the count it is made at
    (`Loop.router_passes`), held when a run sets another (`with_passes`, `Loop.PASSED`): a phase of one, two
    or four passes runs over the three-pass loop's parameters, a pass past its rows reading the last, and one
    of three is the loop it was made as (row 16812)."""
    ids = tokens(jax.random.key(1))
    model = tiny(num_layers=4, loop=Loop(3, layers=(1, 3), step_norm=False, router_deltas=True),
                 mixture=Mixture(experts=4, top_k=2, layers=(1, 2)))
    variables = nn.unbox(model.init(jax.random.key(0), ids))
    for count in (1, 2, 4):
        assert np.isfinite(np.asarray(model.with_passes(count).apply(variables, ids))).all(), count
    np.testing.assert_array_equal(model.with_passes(1).with_passes(3).apply(variables, ids),
                                  model.apply(variables, ids))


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


def _first_layer_traces(function, *args):
    calls = []

    def counted(next_fun, args, kwargs, context):
        if context.method_name == "__call__" and context.module.name == "layers_1":
            calls.append(context.module.name)
        return next_fun(*args, **kwargs)
    with nn.intercept_methods(counted):
        _, shapes = jax.make_jaxpr(function, return_shape=True)(*args)
    return len(calls), shapes


HYBRID = ("linear_attention",) * 3 + ("full_attention",)
"""A 3:1 hybrid's period: three gated delta nets, then full attention."""


def _step_size(model, scan: str | None = None) -> int:
    """The equations of a training step of `model`, its layers' runs scanned as the run chooses, or as `scan`
    names."""
    ids = jnp.zeros((2, 8), jnp.int32)
    tree = jax.eval_shape(model.init, jax.random.key(0), ids)
    rest = {name: value for name, value in tree.items() if name != "params"}

    def loss(params, rest):
        return jnp.sum(model.apply({**rest, "params": params}, ids, train=True, mutable=[EXITS])[0])

    with contextlib.nullcontext() if scan is None else generation.chosen(layer_scan=scan):
        return sum(1 for _ in equations(jax.make_jaxpr(jax.grad(loss))(tree["params"], rest).jaxpr))


def test_a_looped_blocks_pass_traces_its_like_layers_once_whatever_their_count():
    """A training step of a loop over a block of like layers, the run naming no layer scan: each pass runs
    the block's layers as one scan (`decoder_stages.scanned`), so its program holds one layer's however many
    the block holds (row 16223: each pass traced, lowered and compiled every layer again); a run naming
    separate calls keeps them."""
    def size(layers: int, scan: str | None = None) -> int:
        return _step_size(tiny(num_layers=layers + 2, loop=Loop(3, layers=(1, layers + 1)), dtype="float32"),
                          scan)

    two, eight = size(2), size(8)
    assert eight - two < two / 10, (two, eight)
    assert size(8, "plain") - size(2, "plain") > two, (two, eight)


def test_a_looped_hybrids_parts_trace_their_period_once_whatever_its_repeats():
    """A training step of a looped 3:1 hybrid over two residual streams, its second layer an engram lookup's,
    its prelude and coda each the period repeated around a block of one period whose passes read their
    residuals (`ResidualReads`, which a loop over streams takes): the run naming no layer scan, each part runs
    its period's repeats as one scan (`decoder_stages.scanned`), so its program holds as many equations at
    four repeats a part as at three, where every layer unrolled grew it with them (row 16551: a 40-layer
    hybrid's step traced every layer of every part); a run naming separate calls keeps them. The prelude's
    period runs past its two layers before it, the engram's among them; its coda runs after its last pass, or
    after each pass's exit too (`Loop.exits`)."""
    def size(repeats: int, scan: str | None = None, *, exits: bool = False) -> int:
        part = 4 * repeats
        return _step_size(tiny(
            num_layers=2 * part + 4, dtype="float32", engram=LOOKUP,
            hyper_connections=HyperConnections(hc_mult=2, head="weighted"),
            layer_types=HYBRID * (2 * repeats + 1), kinds=DELTA_NETS,
            loop=Loop(2, layers=(part, part + 4), step_norm=False, rule=ResidualReads(4, TimeReads(3)),
                      exits=exits)), scan)

    threes = {}
    for exits in (False, True):
        threes[exits], four = size(3, exits=exits), size(4, exits=exits)
        assert four - threes[exits] < threes[exits] / 10, (exits, threes[exits], four)
    # A repeat unrolled grows it alike at any count: one more of one or two, the fewest layers to trace.
    assert size(2, "plain") - size(1, "plain") > threes[False] / 4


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


@attending("reference")
def test_a_residual_read_passs_sub_blocks_trace_one_whatever_their_count():
    """A training loop reading its residuals a sub-block at a time (`_reading_hybrid`), its attention reading
    its own keys or its prelude's (row 19370: a publishing decoder traced every sub-block apart), runs each
    pass's sub-blocks as one scan of the period (`spanned.sub_block_runs`): one more sub-block grows its
    program by less than a tenth of what it grows traced apart, three quarters of the two sub-blocks' program
    (row 16551)."""
    for shared in (False, True):
        two, three = (_step_size(_reading_hybrid(blocks, shared=shared)) for blocks in (2, 3))
        # A sub-block traced apart grows the step by three quarters of its two sub-blocks' program: a tenth of
        # that is the bound.
        assert three - two < 3 * two / 40, (shared, two, three)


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
    (functools.partial(_reading_blocks, 3, *("full_attention",) * 4), 6, {2}, 8),
    (functools.partial(_reading_blocks, 3, *("full_attention",) * 3, "sliding_attention"), None, {3}, 8),
    (functools.partial(_reading_blocks, 2, *("full_attention",) * 6), 6, {3}, 8),
    # The adapter and query gradients of one-layer reads need more independent draws (seeds_for).
    (functools.partial(_reading_blocks, 1, *("full_attention",) * 4), 2, {2}, 512)],
    ids=["hybrid", "hybrid in banks of two", "runs of two sub-blocks", "a run beside one unlike",
         "two-layer periods", "one-layer periods"])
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


@pytest.mark.parametrize("rung, shared", [("full", False), ("saving", False), ("offloading", False),
                                          ("full", True)], ids=["full", "saving", "offloading", "shared"])
def test_a_residual_read_passs_reverse_keeps_each_sub_blocks_offset_once(rung, shared):
    """A training step of a loop whose later passes read their residuals a sub-block at a time, each pass's
    sub-blocks one scan of their period (`spanned.spanned_run`), its attention reading its own keys or its
    prelude's (`kv_shared_layers`, operands of the span's rule: row 19370), under a rung that recomputes
    (`RematPolicy()`) or one keeping a named residual on device or offloaded: the scans' forwards keep, a
    sub-block, what does not grow with the pass's sub-blocks (each one's endpoint), at four sub-blocks a pass
    as at six; JAX's reverse of the scan carrying the finished offsets kept every source at every sub-block,
    n times n of them (row 16804), as would a sub-block's pullback kept under a rung (row 17070)."""
    reads = ResidualReads(4, TimeReads(3), previous_weight=0.5)
    named = (Residual.GATED_PRODUCT,)
    remat = {"full": RematPolicy(), "saving": RematPolicy(save=named),
             "offloading": RematPolicy(offload=named)}

    def kept(blocks: int) -> int:
        layers = 4 * (blocks + 1)
        model = tiny(num_layers=layers, dtype="float32", kinds=DELTA_NETS, remat=remat[rung],
                     layer_types=HYBRID * (blocks + 1),
                     kv_shared_layers=tuple(range(7, layers, 4)) if shared else None,
                     loop=Loop(3, layers=(4, layers), step_norm=False, rule=reads))
        ids = jnp.zeros((2, 8), jnp.int32)
        tree = jax.eval_shape(model.init, jax.random.key(0), ids)

        def loss(params):
            return jnp.sum(model.apply({**tree, "params": params}, ids, train=True))

        scans = [equation for equation in equations(jax.make_jaxpr(jax.grad(loss))(tree["params"]).jaxpr)
                 if equation.primitive is jax.lax.scan_p and equation.params["length"] == blocks
                 and not equation.params["reverse"]]
        assert scans
        # Each value the scans stack, a sub-block each, read a sub-block at a time.
        stacked = [out.aval for equation in scans for out in equation.outvars]
        return sum(math.prod(aval.shape[1:]) for aval in stacked
                   if isinstance(aval, ShapedArray) and aval.shape[:1] == (blocks,))

    assert kept(4) == kept(6)


def _span_scan(eqn, *, reverse: bool) -> bool:
    """Whether `eqn` is a span's scan of sub-blocks (`spanned.spanned_run`), its forward or its `reverse`:
    carrying a stream (or its cotangent) and the finished offsets of its sub-blocks (or theirs), one of the
    stream's shape for each it steps through (`programs.scan_counts`)."""
    if eqn.primitive is not jax.lax.scan_p or eqn.params["reverse"] != reverse:
        return False
    consts, carried = scan_counts(eqn)
    shapes = [shape_of(var) for var in eqn.invars[consts:consts + carried]]
    return len(shapes) >= 2 and shapes[1] == (eqn.params["length"], *shapes[0])


def _spanned_step(rung=None, *, reads: bool = True, **loop):
    """A decoder whose six attention layers loop three passes, each later pass reading its residuals three
    layers at a time (a span of two sub-blocks, `spanned.spanned_run`), or reading none (a plain loop) where
    not `reads`, its blocks under `rung` and the loop as `loop` says; its parameters' shapes and a training
    step's loss of them."""
    rule = ResidualReads(3, TimeReads(3)) if reads else None
    model = tiny(num_layers=6, dtype="float32", remat=rung,
                 loop=Loop(3, layers=(0, 6), step_norm=False, rule=rule, **loop))
    ids = jnp.zeros((2, 8), jnp.int32)
    tree = jax.eval_shape(model.init, jax.random.key(0), ids)

    def loss(params):
        return jnp.sum(model.apply({**tree, "params": params}, ids, train=True))
    return tree["params"], loss


def test_a_recomputed_passs_reverse_computes_and_keeps_only_what_its_rung_says():
    """A training step of a loop whose passes run their sub-blocks a span at a time (`spanned.spanned_run`),
    by what its passes and blocks recompute:

    - Its passes recomputed (`Loop.remat`), every pass's or a cut window's, each span's sub-blocks run forward
      once, its reverse reading the endpoints the pass's checkpoint keeps (`spanned.recomputed_pass`) and
      recomputing each sub-block alone, where the checkpoint replayed each span's forward whole.
    - Recomputing nothing, each span's reverse forms its derivatives from the residuals its forward kept
      (`decoder_stack._kept_without_a_rung`, row 16972), in fewer products than a recomputed pass's.
    - Its blocks under a save list whose spans recompute each sub-block outside it
      (`RematPolicy.spanned_local`, row 17128), the full rung's empty one among them, reading residuals or
      plain, it computes the products a step under no rung does, a pass's layers fewer than under the list
      alone, whose checkpoint recomputes each layer again inside the reverse.
    - Its blocks offloading a residual to the host (`RematPolicy.offload`), each pass's checkpoint offloads
      its spans' endpoints too, each `[sub-blocks, rows, length, width]`.
    - A fixed loop of three passes over a block of a scanned stack, recomputed: the cut before its last pass
      (`backprop_steps`) holds the embeddings from the gradient, which reaches them uncut, and the block's
      layers train either way (row 19750: no other test steps the fixed checkpointed cut)."""
    @functools.cache
    def stepped(rung=None, **loop) -> list:
        params, loss = _spanned_step(rung, **loop)
        return list(equations(jax.make_jaxpr(jax.grad(loss))(params).jaxpr))

    def products(program) -> int:
        return sum(eqn.primitive is jax.lax.dot_general_p for eqn in program)

    for loop in ({"remat": True}, {"remat": True, "backprop_steps": 1}):
        params, loss = _spanned_step(**loop)
        forward, under = (sum(_span_scan(eqn, reverse=False) for eqn in program)
                          for program in (equations(jax.make_jaxpr(loss)(params).jaxpr), stepped(**loop)))
        assert forward and under == forward, (loop, forward, under)
    keeping, recomputing = (products(equations(next(
        eqn.params["jaxpr"].jaxpr for eqn in program if _span_scan(eqn, reverse=True))))
        for program in (stepped(), stepped(remat=True)))
    assert 0 < keeping < recomputing, (keeping, recomputing)
    for listed, reads in itertools.product(map(REMAT_POLICIES.get, ("minimal", "full")), (True, False)):
        local, bare, under = (products(stepped(rung, remat=True, reads=reads)) for rung in (
            dataclasses.replace(listed, spanned_local=True), None, listed))
        assert local == bare < under, (listed, reads, local, bare, under)
    params, loss = _spanned_step(RematPolicy(offload=(Residual.GATED_PRODUCT,)), remat=True)
    # What the step's linearization keeps for its backward, each residual where it lies.
    kept = jax.eval_shape(lambda params: jax.linearize(loss, params)[1], params)
    hosted = [leaf.shape for leaf in jax.tree.leaves(kept)
              if jax.typeof(leaf).memory_space != jax.memory.Space.Device]
    assert any(len(shape) == 4 and shape[:3] == (2, 2, 8) for shape in hosted), hosted
    with generation.chosen(layer_scan="scanned"):
        for cut in (None, 1):
            model = tiny(num_layers=4, dtype="float32",
                         loop=Loop(3, layers=(1, 3), backprop_steps=cut, remat=True))
            # Eight rows of sixteen tokens under a drawn cotangent, as the plain passes' check drew them.
            variables, ids, cotangent = with_logit_cotangent(drawn(model, 16, 8), VOCAB, 0x19750)(0)
            gradients = _logits_and_gradients(model)(variables, ids, cotangent)["gradients"]["params"]
            assert bool(jnp.any(gradients["embed_tokens"]["embedding"])) == (cut is None), cut
            assert bool(jnp.any(gradients["layers_1"]["mlp"]["down_proj"]["kernel"])), cut


def test_a_recomputed_passs_kernels_price_as_the_step_does():
    """A kernel traced inside a loop's pass, or one the loop recomputes (`spanned.recomputed_pass`), prices
    under the step's portable context (`options.price_context`), the pass's own setting in its trace's key
    (`_cache.outside_pricing`): the setting no price reads made the context no price's (None), so no
    lowering of a looped step's kernels was kept or reused (row 17007). So does one traced within a recipe
    map's stated row split (`projections.rows_split_over`), whichever axes split the rows: a kernel lowered
    under one split is the one kept for another (row 19647)."""
    from dew.nn.backbones.decoder_stages import walking_a_loop
    from dew.nn.backbones.spanned import recomputed_pass
    from dew.nn.kernels import options, projections

    priced = []

    def body(module, x):
        priced.append(options.price_context())
        for axes in (("data",), ("expert", "data")):
            with projections.rows_split_over(axes):
                priced.append(options.price_context())
        return module.dense(x)

    class Pass(nn.Module):
        def setup(self):
            self.dense = nn.Dense(4)

        def __call__(self, x):
            return recomputed_pass(body)(self, x)

    Pass().init(jax.random.key(0), jnp.ones((2, 4), jnp.float32))
    outside = options.price_context()
    assert outside is not None and priced and all(context == outside for context in priced), priced
    with walking_a_loop():
        assert options.price_context() is not None


@pytest.mark.mesh(devices=2)
def test_a_residual_reads_single_layer_period_keeps_its_projection_shard():
    """A square output matrix splits by the embedding axis in both a flat scan and a sub-block's
    nested scope. A missing declaration would split its other axis."""
    from dew.nn.sharding import scanned_run, stored_path

    mesh = MeshSpec(fsdp=2).build(jax.devices()[:2])
    layout = Layout(rules={"embed": "fsdp", "activation_batch": "fsdp"}, min_shard=1, tolerance=1.)
    loop = Loop(3, step_norm=False, gathered="sharded", rule=ResidualReads(1, TimeReads(3)))
    model = tiny(num_layers=2, loop=loop, dtype="float32")
    variables = jax.eval_shape(model.init, jax.random.key(0), tokens(jax.random.key(1)))
    matrix = nn.unbox(variables)["params"]["layers_0"]["self_attn"]["o_proj"]["kernel"]
    with boxed(boxed_axes(variables)), scanned_run(("layers_0_1",), 0):
        for scope in ((), ("layers_0",)):
            path = ("params", "layers_0_1", *scope, "self_attn", "o_proj", "kernel")
            stored = stored_path(tuple(map(jax.tree_util.DictKey, path)))
            assert layout.leaf_spec(mesh, stored, matrix) == jax.sharding.PartitionSpec(None, "fsdp")


def test_a_residual_read_loop_trains_its_boxed_parameters_on_a_mesh_as_unboxed():
    """A decoder whose six layers loop three passes read a sub-block of three at a time (`ResidualReads`,
    its layers scanned), applied with the boxed variables its `init` returns on a mesh under the logical
    rules, its data axis explicit: a training step's loss and gradients those of its unboxed
    variables, its first pass's layers and its later passes each a scan that names its stacked axis none,
    each sub-block reading its row of the stacked boxes under the names of its row's axes
    (`spanned.spanned_run`), where the row took the stack's names, one too many, and refused (row 16971)."""
    model = tiny(num_layers=6, dtype="float32",
                 loop=Loop(3, layers=(0, 6), step_norm=False, rule=ResidualReads(3, TimeReads(3))))
    ids = tokens(jax.random.key(1))

    def step(variables):
        return jax.value_and_grad(lambda params: jnp.sum(model.apply({**variables, "params": params}, ids,
                                                                     train=True)))(variables["params"])

    mesh = MeshSpec(explicit=("data",)).build(jax.devices()[:1])
    with generation.chosen(layer_scan="scanned"), jax.set_mesh(mesh), nn.logical_axis_rules(DEFAULT_RULES):
        boxed = model.init(jax.random.key(0), ids)
        boxed_step, plain_step = jax.jit(step)(boxed), jax.jit(step)(nn.unbox(boxed))
    for got, want in zip(jax.tree.leaves(nn.unbox(boxed_step)), jax.tree.leaves(plain_step), strict=True):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


@pytest.mark.parametrize("form", ["plain", "adapted", "watched"])
def test_a_training_step_traces_its_later_passes_once(form):
    """Inspect the same trace that counts the initial and repeated calls."""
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
        count, shapes = _first_layer_traces(step, tree)
        assert count == 2
        if form == "watched":
            watched = jax.tree_util.tree_leaves_with_path(shapes[1][INSPECTED])
            assert any("layers_1" in jax.tree_util.keystr(path) for path, _ in watched)


def test_a_training_step_rounding_its_gradients_stochastically_traces_each_later_pass_apart():
    """Rounding in the loop draws per pass. Head-only rounding preserves the loop's dropout stream."""
    pytest.importorskip("qwix")
    from dew.objectives.base import training_rngs
    from dew.quantization import Quantization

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
    assert _first_layer_traces(rounded, jax.random.key(1))[0] == model.loop.steps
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


@pytest.mark.usefixtures("scanned_stacks")
def test_a_residual_read_loop_steps_the_layers_that_follow_its_scanned_exits():
    """Each exit and the final coda share a scope. A resident AdamW step probes
    that coda for an in-backward update, splitting all its training streams."""
    from dew.nn.pass_rules import PassReads

    loop = Loop(4, step_norm=False, layers=(2, 6), rule=ResidualReads(2, PassReads(4), previous_weight=.25))
    model = tiny(num_layers=8, loop=loop, dtype="bfloat16")
    task = LMObjective(model, 8, pass_weights="mean")
    trainer = Trainer(task, optax.adamw(1e-3), key=3, remat="full", split=1,
                      mesh=MeshSpec().build(jax.devices()[:1]), advanced=TrainerAdvanced(layout=Layout()))
    before = trainer.initial_state().variables["params"]["layers_7"]
    trained = trainer.fit(token_rows(VOCAB, 2, 9), steps=1)
    after = trainer.stored(trained).variables["params"]["layers_7"]
    assert int(trained.updates) == 1
    assert any(not np.array_equal(x, y) for x, y in zip(jax.tree.leaves(before), jax.tree.leaves(after),
                                                        strict=True))


def test_a_training_step_drawing_dropout_masks_keeps_its_passes_under_the_scan():
    """Dropout in the decoder or an adapter retains the scan and its exact mask replay."""
    from block_support import wrapped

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


def _logits_and_gradients(model, *, train=True):
    return _results(functools.partial(model.apply, train=train))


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


@pytest.mark.mesh(devices=4)
def test_a_gathered_loops_like_layers_run_as_one_scan_in_each_pass():
    """A gathered loop's block of four like layers on four devices under the scanned layer scan (row 16551):
    its passes run them as one scan whose parameters are the gathered copies, their FSDP sums still to take
    (reduced), where its region once ran every layer of every pass unrolled, and its step is on par with one
    device's (check 1)."""
    stepping = gathered_steps(lambda wide: tiny(num_layers=6, loop=Loop(2, layers=(1, 5), gathered=True),
                                                dtype="float64" if wide else "float32"),
                              {"fsdp": 4}, 4, "a gathered loop's scanned block", layer_scan="scanned")
    scans = [equation for equation in equations(stepping._compiled.planned.candidate.traced)
             if equation.primitive is jax.lax.scan_p and equation.params["length"] == 4]
    assert any(isinstance(var.aval, ShapedArray) and "fsdp" in var.aval.sharding.spec.reduced
               for equation in scans for var in equation.invars), scans


@pytest.mark.mesh(devices=8)
@pytest.mark.parametrize("placed", ["within", "returned"])
@pytest.mark.parametrize("sum_", ["reduced", "unreduced", "handed"])
def test_a_sum_a_gathered_region_writes_out_is_placed_back_taken(sum_, placed):
    """Return explicit sums to the outer mesh. Partial sums and direct gradients combine once."""
    from dew.nn.backbones.loop_gathering import handed_copy
    from dew.nn.sharding import explicit_over, gathered_over, handed_over, typed_on
    from dew.training.narrow import HandedCopies, holds_copies
    from dew.training.transaction import folded_partials, with_partials

    mesh = MeshSpec(fsdp=8).build(jax.devices()[:8])
    weight = np.arange(64, dtype=np.float32).reshape(16, 4)
    # Whole numbers, whose products and sums float32 holds exactly in any order.
    columns = np.arange(32, dtype=np.float32).reshape(8, 4)
    with jax.set_mesh(mesh):
        held = jax.device_put(weight, jax.sharding.PartitionSpec("fsdp"))
        rows = jax.device_put(columns, jax.sharding.PartitionSpec("fsdp"))
        outer = jax.sharding.get_abstract_mesh()

        copy = jax.jit(lambda held: handed_copy(held, {"fsdp"}, mesh))(held)

        def inside(rows):
            if sum_ == "handed":
                return handed_over(copy, {"fsdp"})
            if sum_ == "reduced":
                return gathered_over(held, jax.sharding.PartitionSpec("fsdp"), {"fsdp"})
            # Each device's rows' product, unreduced over the axis that splits them.
            return jnp.einsum("bd,be->de", rows, rows,
                              out_sharding=jax.sharding.PartitionSpec(unreduced={"fsdp"}))

        def region(rows):
            return explicit_over(lambda rows: typed_on(inside(rows), outer) if placed == "within"
                                 else inside(rows), rows)
        out = jax.jit(region)(rows)
        expected = columns.T @ columns if sum_ == "unreduced" else weight
        np.testing.assert_array_equal(np.asarray(out), expected)
        if sum_ != "handed" or placed != "within":
            return
        shares = jax.jit(jax.grad(lambda copy, rows: jnp.sum(explicit_over(
            lambda rows: rows @ handed_over(copy, {"fsdp"}).T, rows))))(copy, rows)
        handed, laid = HandedCopies((("w",),), ("fsdp",), mesh), {"w": held.sharding}
        total = jax.jit(lambda own, shares: folded_partials(
            with_partials({"w": own}, {"w": shares}, handed, laid), handed, laid))(held, shares)["w"]
    np.testing.assert_array_equal(np.asarray(shares), np.broadcast_to(columns[:, None, :], (8, 16, 4)))
    np.testing.assert_array_equal(np.asarray(total), weight + np.asarray(shares).sum(0))
    assert holds_copies({GATHERED_COPY: {"w": copy}}, {}, {"w": copy})
    assert not holds_copies({GATHERED_COPY: {"v": copy}}, {}, {"w": copy})


def test_an_uncached_count_of_passes_under_a_shared_cache_runs_as_without_it():
    """A shared cache is a cached call's: an uncached call given a count of passes runs them under one as it
    does under a cache a pass, which neither keeps."""
    plain = tiny(num_layers=3, loop=Loop(3, layers=(1, 3)))
    variables, ids = drawn(plain)(0)
    counted = [jax.jit(functools.partial(model.apply, loop_passes=jnp.int32(2)))(variables, ids)
               for model in (plain, plain.clone(loop=Loop(3, layers=(1, 3), shared_cache=True)))]
    assert jnp.array_equal(counted[0].argmax(-1), counted[1].argmax(-1))


@pytest.mark.parametrize("loop", [
    lambda cut: Loop(2, blocks=((0, 1), (1, 3)), backprop_steps=cut),
    lambda cut: Loop(3, step_norm=False, sampler="euler", rule=ResidualReads(1, TimeReads(3)),
                     backprop_steps=cut),
], ids=["several blocks", "a walk's steps"])
def test_a_cut_of_no_pass_runs_where_a_loop_cuts_none(loop):
    """`backprop_steps` of every pass cuts no gradient, so a loop over several blocks and one whose
    evaluations are steps of one walk, which cut none, take it: the gradient of their logits is the program
    of the loop without it, which no pass cuts."""
    plain = tiny(num_layers=3, loop=loop(None))
    cut = plain.clone(loop=loop(plain.loop.steps))
    variables, ids = drawn(plain)(0)

    def stepped(model) -> list:
        def summed(variables):
            return jnp.sum(jnp.asarray(model.apply(variables, ids)))
        return [(eqn.primitive.name, [str(out.aval) for out in eqn.outvars])
                for eqn in equations(jax.make_jaxpr(jax.grad(summed))(variables).jaxpr)]

    assert stepped(cut) == stepped(plain)


def test_a_loop_passing_messages_runs_after_the_streams_of_the_layers_before_it():
    """Hyper-connections over the layers before a loop passing messages end before its block, which carries
    one stream: the loop runs."""
    model = tiny(num_layers=4, loop=Loop(3, layers=(2, 4), step_norm=False,
                                         messages=CrossPass(block_size=2, rank=4)),
                 hyper_connections=HyperConnections(hc_mult=2, hc_layers=(0, 2)))
    variables, ids = drawn(model)(0)
    assert jnp.isfinite(jax.jit(model.apply)(variables, ids)).all()


EXCHANGE_SEEDS = 128
"""Check 1's draws for a gathered loop whose experts an exchange moves: its combined partial sums round on the
wire, as DeepEP's combine's do, a step's error about 1.2 times one device's, within the bar but undecided over
a layout's declared draws."""


@pytest.mark.mesh(devices=8)
@pytest.mark.parametrize(("axes", "seeds"), [({"fsdp": 8}, None), ({"expert": 2, "fsdp": 4}, EXCHANGE_SEEDS)],
                         ids=["fsdp", "expert exchange"])
def test_a_gathered_loops_matrices_move_once_in_the_dtype_their_reads_compute(axes, seeds):
    """Exercise the GPU's compute copies on the eight-device CPU mesh too."""
    with generation.chosen(narrow_copies="on"):
        gathered_matrices_move_once(axes, 8, seeds=seeds)


@pytest.mark.mesh(devices=2)
def test_a_restored_gathered_read_is_the_plans_only_where_the_loop_leaves_it_the_choice():
    """A rung a checkpoint or a saved plan recorded reading the looped block gathered (`loop_gathered`,
    `StepCompiler.climb_to`) is the step's own only where its loop leaves the plan that choice
    (`Loop.gathered` False): a loop stating its own reading, gathered or "sharded", reads its block as it
    states, and its step reads no restored gathering, which would record a gathered program its passes
    never run and ask its sharded twin again on a miss."""
    # Holding every layer separately isolates the gather decision from the storage choice.
    for fsdp, steps, stated, kept in ((2, 2, False, True), (2, 2, "sharded", False), (2, 2, True, False),
                                       (1, 2, False, False), (2, 1, False, False)):
        whole = TrainerAdvanced(layout=Layout(stage_local=False, min_shard=1))
        model = tiny(num_layers=3, loop=Loop(steps, layers=(1, 3), gathered=stated))
        trainer = Trainer(LMObjective(model, 16), optax.sgd(0.1), mesh=MeshSpec(fsdp=fsdp), advanced=whole)
        compiler = trainer._compiler
        compiler.loop_gathered = True
        assert compiler.stated_gathering(trainer._stepping(), trainer.objective.drawn_shapes()) is kept

    # FSDP exists, but no loop read needs a gather. Replaying a sharded run's saved
    # plan must keep this run's layer banks and its per-layer moment values.
    model = tiny(num_layers=8, loop=Loop(3, layers=(2, 6)))
    for local in (False, True):
        layout = Layout(stage_local=local, min_shard=1_000_000, tolerance=1., host=("opt_state",))
        trainer = Trainer(LMObjective(model, 16), optax.adamw(1e-3), mesh=MeshSpec(fsdp=2),
                          advanced=TrainerAdvanced(layout=layout))
        state = trainer.place()[0]
        trainer._compiler.loop_gathered = True
        assert not trainer._compiler.stated_gathering(trainer._stepping(), state.variables)
        assert ("stages" in state.variables["params"]) is local
        stored = trainer.stored(state)
        assert (len(jax.tree.leaves(state.opt_state)) < len(jax.tree.leaves(stored.opt_state))) is local
    # The destination keeps layers apart and pads its host vocabulary over FSDP. Unstacking
    # the supplied state must also place its embedding and both Adam moments at that width.
    layout = Layout(min_shard=1, tolerance=1., host_parameters=("params/embed_tokens/embedding",))
    receiving = Trainer(LMObjective(model, 16), optax.adamw(1e-3), mesh=MeshSpec(fsdp=2),
                        advanced=TrainerAdvanced(layout=layout))
    converted = receiving._as_step(state)
    for tree in (converted.variables["params"], *converted.opt_state[0][1:]):
        table = tree["embed_tokens"]["embedding"]
        assert len(table) == VOCAB + 1
        np.testing.assert_array_equal(np.asarray(table)[-1], 0)
    # The same physical width can hold one more real token. That row must not disappear
    # when a smaller model is handed the state on a layout without padding.
    larger = Trainer(LMObjective(model.clone(vocab_size=VOCAB + 1), 16), optax.adamw(1e-3),
                     mesh=MeshSpec(fsdp=2), advanced=TrainerAdvanced(layout=layout))
    full, _, _ = larger.place()
    with pytest.raises(ValueError):
        trainer._as_step(full)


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
                       tracker=None, advanced=TrainerAdvanced(layout=Layout(min_shard=1),
                                                              param_dtype="float64" if wide else None))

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


@pytest.mark.mesh(devices=2)
def test_a_gathered_region_handed_every_matrix_reads_its_vectors_alone_off_its_pass():
    """A gathered loop's region whose caller hands it a copy of every matrix its passes sum (`GATHERED_COPY`,
    as an accumulating split step's window does) reads each as handed, its pass traced to learn how its
    passes read its vectors alone (`loop_gathering.read_dtypes`, its readings `loop_gathering._READS`, row
    16599), so each microbatch's passes still reduce a norm's scale once (row 20072: handed every matrix, it
    read none and reduced it every pass); handed none, the one reading of its pass reads its matrices too.
    Rows of four, which no other step here reads, so no reading held before stands in for this one's, split
    over the two devices."""
    from dew.nn.backbones import loop_gathering

    model = tiny(loop=Loop(2, layers=(0, 2), gathered=True))
    mesh, layout = MeshSpec(fsdp=2).build(jax.devices()[:2]), Layout(min_shard=1)
    ids = tokens(jax.random.key(0), rows=4)
    variables = unboxed(model.init(jax.random.key(1), ids))

    def read(handed: bool) -> list[tuple[int, ...]]:
        # The ranks of the parameters each new reading read off its pass.
        def loss(params, other):
            if handed:
                other = {**other, GATHERED_COPY: loop_gathering.handed_copies(params, ("fsdp",), mesh,
                                                                       model.summed_reads)}
            return jnp.mean(model.apply({**other, "params": params}, ids, train=True))

        held = set(loop_gathering._READS)
        with jax.set_mesh(mesh), nn.logical_axis_rules(DEFAULT_RULES), placing(layout):
            tree = jax.device_put(variables, layout.shardings(mesh, variables))
            jax.jit(jax.grad(loss)).trace(tree.pop("params"), tree)
        return [tuple(aval.ndim for _, aval in key[1]) for key in set(loop_gathering._READS) - held]

    handed, own = read(handed=True), read(handed=False)
    assert len(handed) == len(own) == 1 and set(handed[0]) == {1} and max(own[0]) == 2, (handed, own)


@pytest.mark.mesh(devices=2)
def test_a_window_hands_no_copy_of_a_matrix_its_passes_read_beside_their_rows(monkeypatch):
    """A window over a gathered loop's block that hands its matrices whole (`training.narrow.HandedCopies`:
    two microbatches over FSDP of two) hands none its loss reads beside its rows outside a product
    (`narrow.Reads.mixed`: a Mamba layer's `A_log`, decaying each step of its scan), which a handed copy,
    typed reduced, cannot meet: the region reads it whole, as it reads every matrix where none is handed,
    and the step places and runs, the layers' projections handed. It runs the library's CPU arithmetic, none
    of the tests' wide sums, whose pullback lowers a float64 product outside x64 in a gathered region until
    the JAX pin with row 16545's fix."""
    from dew.nn import precision

    monkeypatch.setenv(precision.WIDE_CPU_ARITHMETIC, "0")
    mamba = {"mixer": {"class": "mamba", "fields": {"intermediate_size": 32, "state_size": 4,
                                                    "time_step_rank": 2, "chunk_size": 4}}}
    model = tiny(num_layers=2, layer_types=("linear_attention",) * 2, kinds={"linear_attention": mamba},
                 loop=Loop(2, layers=(0, 2), gathered=True))
    mesh = MeshSpec(fsdp=2)
    trainer = Trainer(LMObjective(model, 16), optax.adam(1e-3), split=2, key=jax.random.key(0), mesh=mesh,
                      advanced=TrainerAdvanced(layout=Layout(min_shard=1)), checkpoints=None, tracker=None)
    trainer.device_mesh = mesh.build(jax.devices()[:2])
    with generation.chosen(selective_scan="xla"):
        state = trainer.place()[0]
        batch = shard_batch(trainer.device_mesh, next(repeated_token_batch(VOCAB, 8, 17)))
        stepped, loss, *_ = trainer.compile(state, batch)(state, batch)
    handed = [str(path) for path in leaves_by_path(stepped.compute[GATHERED_COPY])]
    assert all(np.isfinite(np.asarray(leaf)).all() for leaf in jax.tree.leaves(loss)), loss
    assert handed and not [path for path in handed if "A_log" in path], handed
    assert [path for path in handed if "in_proj" in path], handed


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("opened", ["handed", "own"])
def test_an_update_one_layout_opened_commits_under_another_whose_sums_lie_otherwise(monkeypatch, opened):
    """Two steps of one looped decoder at one split over FSDP of two, an update every two batches, each
    compiled before any update opens, as a run holds each layout's step: one reading its block gathered,
    which hands its matrices' copies across the window (`training.narrow.HandedCopies`), its sums each
    device's stacked partial, the other reading the block where it lies, its sums each matrix's own. An
    update either opens the other's held step closes, the window laid out as its own sums
    (`training._windows.relaid`), and commits what the opening step running both batches commits, to within
    the rounding of sums taken in another order (row 21391: the part-filled window was refused, its sums laid
    out otherwise); the first opens the next over the closed window laid out afresh, no sum of it relaid
    (Code-12's review: an empty window's sum, which its next microbatch replaces unread, was exchanged). It
    runs the library's CPU arithmetic, as the window test above does."""
    from dew.nn import precision
    from dew.training import _windows

    monkeypatch.setenv(precision.WIDE_CPU_ARITHMETIC, "0")
    mesh = MeshSpec(fsdp=2)

    def trainer(*, gathered: bool | str) -> Trainer:
        model = tiny(num_layers=2, loop=Loop(2, layers=(0, 2), gathered=gathered))
        made = Trainer(LMObjective(model, 16), optax.sgd(0.1), accumulation=2, key=jax.random.key(0),
                       mesh=mesh, advanced=TrainerAdvanced(layout=Layout(min_shard=1)), checkpoints=None,
                       tracker=None)
        made.device_mesh = mesh.build(jax.devices()[:2])
        return made

    handed, own = trainer(gathered=True), trainer(gathered="sharded")
    first, second = (handed, own) if opened == "handed" else (own, handed)
    batches = [shard_batch(first.device_mesh, batch)
               for batch in itertools.islice(repeated_token_batch(VOCAB, 8, 17), 3)]
    # Placed as the gathered step places it, whose region reads its stacked layers on Explicit axes.
    start = handed.place()[0]
    steps = {name: each.compile(start, batches[0]) for name, each in (("first", first), ("second", second))}

    def relayouts() -> int:
        return sum(isinstance(key, tuple) and key[0] == "relaid" for key in _windows._WINDOWS)

    def stepped(order: tuple[str, ...]):
        state, stacked, made = handed.place()[0], [], relayouts()
        for name, batch in zip(order, batches, strict=True):
            state, *_ = steps[name](state, batch)
            stacked.append((sum(held.ndim == matrix.ndim + 1 for held, matrix in zip(
                jax.tree.leaves(state.window.gradient), jax.tree.leaves(state.variables["params"]),
                strict=True)) > 0, relayouts() - made))
        return state, stacked

    (relaid, laid), (whole, _) = stepped(("first", "second", "first")), stepped(("first",) * 3)
    assert int(relaid.updates) == int(whole.updates) == 1
    handing = opened == "handed"
    assert laid == [(handing, 0), (not handing, 1), (handing, 1)], laid
    for (path, one), other in zip(jax.tree_util.tree_leaves_with_path(relaid.variables["params"]),
                                  jax.tree.leaves(whole.variables["params"]), strict=True):
        assert_rows_near(np.atleast_2d(one), np.atleast_2d(other), jax.tree_util.keystr(path), scaled=1e-5)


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


@pytest.mark.mesh(devices=4)
@pytest.mark.parametrize(("case", "counts"), [(FIRST_EXIT, (1, 2)), (ONE_PASS_WINDOW, (1,)),
                                              (RECOMPUTED_WINDOW, (1,))],
                         ids=["two passes", "one pass", "one recomputed pass"])
def test_a_window_reading_its_block_where_it_lies_skips_its_steps_before_the_first_later_pass(case, counts):
    """A loop over FSDP's four devices reading its block where it lies, its gradient cut to a window of its
    last passes: at a count within the window, the window's steps before its first later pass run no pass, a
    switch handing their carry on, the parameters' gradients riding their taps (`loop_window.window_passes`),
    as a gathered loop's do, and its step is one device's (row 17108: a window read where its block lies ran
    every step whatever the count), a window of one pass's among them (row 17145)."""
    _steps_as_one_device(case, counts, gathered=False)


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
    """A bf16 step over fp32 parameters in a gathered block, a layer of experts reading the keys and values
    the layer before the block published (row 16568) and a layer of a dense feed-forward, on `devices`
    devices, `axes` the mesh's counts (`MeshSpec`'s): where FSDP splits them it gathers each matrix every read
    of which computes it in bf16 once, in bf16 (each bank, each attention and dense feed-forward kernel), and
    reduce-scatters its gradient once, in fp32, every pass's partial sum added first, and the router's fp32
    kernel, which its gate reads in fp32, moves in fp32 (`loop_gathering.read_dtypes`); an exchange reads each
    device's own experts of the copy. Each step on par with one device's. Its two-GPU flow runs it over NCCL
    (tests/test_gpu_models.py)."""
    from dew.telemetry.trace import collective

    # No other array of the model leads with as many rows as a bank's experts, whole or a shard's.
    experts = 16

    def model(wide: bool):
        # Experts in the looped layers alone, every one chosen, so no near tie routes a token apart in the
        # arms.
        return tiny(num_layers=3, loop=Loop(2, layers=(1, 3), gathered=True), dtype="float64" if wide
                    else "bfloat16", mixture=Mixture(experts=experts, top_k=experts, layers=(1,)),
                    kv_shared_layers=(1,))

    stepping = gathered_steps(model, axes, devices, f"a gathered loop's experts over {axes}", seeds=seeds)
    if axes.get("fsdp", 1) == 1:
        return
    # Three banks, the layer of experts', each a step's whole once and its gradient reduce-scattered once
    # to a device's own experts: the expert axis and fsdp together split a bank's experts, fsdp alone where
    # the mesh has no expert axis (`mesh.DEFAULT_RULES`).
    whole = {(experts, 32, 64), (experts, 64, 32)}
    shard = experts // (axes.get("expert", 1) * axes.get("fsdp", 1))

    def banks(moved):
        return [each for each in moved if len(each[1]) == 3 and each[1][0] in (experts, shard)]

    # What the step moves, as it traced it: a bank's shards and a dense kernel's in bf16, its gradient in
    # fp32, the router's fp32 kernel in fp32. A CPU's compiler moves bf16 in fp32 (its float normalization);
    # a GPU's moves the traced program's bits, below.
    traced = [(eq.primitive.name, tuple(out.shape), read.dtype)
              for eq in equations(stepping._compiled.planned.candidate.traced)
              if eq.primitive.name in ("all_gather", "reduce_scatter")
              and isinstance(out := eq.outvars[0].aval, ShapedArray)
              and isinstance(read := eq.invars[0].aval, ShapedArray)]
    held = banks(traced)
    assert all(dtype == (jnp.bfloat16 if name == "all_gather" else jnp.float32)
               for name, _, dtype in held), held
    assert sum(name == "all_gather" and shape in whole for name, shape, _ in held) == 3, held
    assert sum(name == "reduce_scatter" for name, *_ in held) == 3, held
    router = {dtype for name, shape, dtype in traced if name == "all_gather" and shape == (32, experts)}
    assert router == {jnp.dtype(jnp.float32)}, traced
    # Every other matrix the block reads, its layers' attention kernels and the dense layer's feed-forward
    # (`[32, 64]` gate and up, `[64, 32]` down), in bf16; the layer before the block, which the step reads
    # where it lies, the partitioner's to gather.
    narrow = {shape for name, shape, dtype in traced
              if name == "all_gather" and len(shape) == 2 and dtype == jnp.bfloat16}
    assert {(32, 64), (64, 32), (32, 32)} <= narrow and (32, experts) not in narrow, traced
    # What the compiled step runs, each collective with its calls a step: none in a pass's loop.
    ran = banks([(kind, shape, element, op.runs) for op in between_devices(stepping.executable)
                 if (kind := collective(op.op)) and not op.op.endswith("-start")
                 for shape, element in zip(op.shapes, op.arrays, strict=True)])
    assert sum(runs for kind, shape, _, runs in ran if kind == "all-gather" and shape in whole) == 3, ran
    assert sum(runs for kind, *_, runs in ran if kind == "reduce-scatter") == 3, ran
    if jax.default_backend() == "gpu":
        assert {element for kind, _, element, _ in ran if kind == "all-gather"} == {"bf16"}, ran


def test_an_exponential_clocks_walk_is_a_prefix_of_every_longer_ones():
    """`Loop.sampler="exp"`: its later passes read from the last estimate at 0, 1/2, 3/4 and on toward 1
    (`pass_rules.latest_time`) whatever the count of passes, so a walk of three passes is the first three of
    a walk of nine, and a count past a trained one reads on toward the same limit; a spread walk's times
    space over its own count."""
    def times(sampler: str, steps: int) -> list[float]:
        loop = Loop(steps, step_norm=False, sampler=sampler, rule=ResidualReads(4, TimeReads(3)))
        return later_times(loop, range(1, steps))

    assert times("exp", 9)[:2] == times("exp", 3) == [0.0, 0.5]
    assert times("exp", 9)[-1] < 1.0
    assert times("spread", 9)[:2] != times("spread", 3)


@pytest.mark.parametrize("loop", [
    lambda steps: Loop(steps, layers=(1, 3), exit_gate=True, exit_threshold=0.5),
    lambda steps: Loop(steps + 1, step_norm=False, sampler="euler", rule=ResidualReads(1, TimeReads(3))),
    lambda steps: Loop(2 * steps + 1, step_norm=False, sampler="heun", rule=ResidualReads(1, TimeReads(3))),
    lambda steps: Loop(steps + 1, step_norm=False, sampler="rising", rule=ResidualReads(1, TimeReads(3))),
    lambda steps: Loop(steps, step_norm=False, sampler="spread", rule=ResidualReads(4, TimeReads(3))),
    lambda steps: Loop(steps, step_norm=False, sampler="exp", rule=ResidualReads(4, TimeReads(3))),
], ids=["stopping at its threshold", "euler", "heun", "rising", "training by time",
        "training by halving time"])
def test_a_looped_decoders_program_holds_one_pass_whatever_its_count(loop):
    """A gate's inference, an integration and a training walk each lower one body for the later passes.
    Doubling their count adds at most a few operations, including in the training walk's backward."""
    def scans(body):
        return (eq for eq in equations(body.jaxpr) if eq.primitive is jax.lax.scan_p)

    def lowered(steps):
        model, ids = tiny(num_layers=4, loop=loop(steps)), jnp.zeros((2, 12), jnp.int32)

        def walk(operation):
            return 1 + sum(walk(inner.operation) for region in operation.regions
                           for block in region.blocks for inner in block.operations)
        tree = jax.eval_shape(model.init, jax.random.key(0), ids)
        run = model.apply
        if model.loop.walk.spaced or model.loop.walk.halving:
            run = jax.value_and_grad(lambda tree, ids: jnp.sum(model.apply(tree, ids, train=True)))
        call = jax.jit(run).trace(tree, ids)
        if train:
            # A single outer loop can still contain a fully unrolled residual stack.
            assert any(inner for outer in scans(call.jaxpr) for inner in scans(scan_body(outer)))
        return walk(call.lower().compiler_ir().operation)

    train = loop(4).walk.spaced or loop(4).walk.halving
    measured = scanning(lowered) if train else lowered
    four = measured(4)
    assert measured(8) - four < four / 10


def test_a_recomputed_pass_keeps_its_own_answer_from_the_recordings_around_it():
    """A recomputed pass (`spanned.in_recomputed`) answers its fact (`in_recomputed_pass`) to what it traces
    alone: a recording around it (a step's at its compile point) holds no answer the pass gives, so what it
    holds is taken again outside the pass, where its caller's own answer holds, not traced again."""
    from dew import _facts
    from dew.nn.backbones import spanned

    with _facts.recording() as reads, spanned.in_recomputed():
        assert spanned.in_recomputed_pass()
    assert not spanned.in_recomputed_pass() and _facts.still(reads), reads
