"""Quantized training through Qwix: the value, the wrapping, the training.

Qwix-dependent tests skip without the package; the value's refusals run
everywhere, since construction never imports it.
"""

import functools
import os
import subprocess
import sys
import sysconfig
from collections.abc import Callable
from importlib import import_module
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from lane_environment import without_flags
from arm_store import ShapedAlike
from flax import linen as nn
from model_support import attending, compiled_apply, float64_twin, initialized, parameter_loss
from reference_error import as_given, assert_as_exact, dew_path, widened, with_gradients
from token_support import token_rows

from dew.config import ObjectiveConfig
from dew.distributed.batches import shard_batch
from dew.distributed.placement import Layout, MeshSpec
from dew.nn.backbones.dit import SimpleDiT
from dew.nn.backbones.layer_names import stored_layers
from dew.nn.sharding import pipeline_microbatches
from dew.objectives.base import Step
from dew.objectives.diffusion.objective import DiffusionObjective
from dew.objectives.lm import LMObjective
from dew.quantization import Quantization, entry_methods, quantize_for_serving, quantize_with
from dew.registry import models

import_module("dew.nn.backbones")  # registers the fixture kind


VOCAB = 64
SEQ_LEN = 8
BATCH = 4
TINY = {"vocab_size": VOCAB, "emb_features": 32, "num_layers": 2, "num_heads": 4,
            "num_kv_heads": 2, "mlp_features": 64, "max_seq_len": 16}


def tiny(**overrides):
    return models.build("causal_transformer", **{**TINY, **overrides})


def token_batch():
    return token_rows(VOCAB, BATCH, SEQ_LEN + 1)


def quantized_forward(spec, **overrides):
    model = tiny(**overrides)
    variables = initialized(model, jnp.ones((1, SEQ_LEN), jnp.int32))
    qmodel = spec.apply(model)
    ids = jnp.asarray(token_batch()["text"][:, :SEQ_LEN])
    return model, qmodel, variables, ids


def test_quantized_and_plain_calls_of_one_shape_keep_their_own_products_in_one_process():
    """`x @ w` is `jnp.matmul`, a jitted function whose trace a quantized call takes under Qwix's
    interception. Beside the plain model at the same shapes, in either order and each shape's first
    call cold, each computes its own product: a plain call after a quantized one is the plain
    product (`lax.dot_general`'s, which no jitted contraction serves), and a quantized call after a
    plain one quantizes."""
    pytest.importorskip("qwix")

    class Product(nn.Module):
        @nn.compact
        def __call__(self, x):
            return x @ self.param("kernel", nn.initializers.normal(1.0), (x.shape[-1], 8))

    model = Product()
    quantized = Quantization().apply(model)
    variables = initialized(model, jnp.ones((1, 16)))
    kernel = variables["params"]["kernel"]

    def plain(x):
        return np.asarray(jax.lax.dot_general(x, kernel, (((1,), (0,)), ((), ()))))

    first, then = (jax.random.normal(jax.random.key(seed), (rows, 16)) for seed, rows in ((1, 4), (2, 5)))
    assert not np.array_equal(np.asarray(quantized.apply(variables, first)), plain(first))
    np.testing.assert_array_equal(np.asarray(model.apply(variables, first)), plain(first))
    np.testing.assert_array_equal(np.asarray(model.apply(variables, then)), plain(then))
    assert not np.array_equal(np.asarray(quantized.apply(variables, then)), plain(then))


class _Fused(nn.Module):
    """The hybrid DiT's spatial fusion: depthwise convolutions, dilated 1 to 3."""

    @nn.compact
    def __call__(self, x):
        from dew.nn.ssm import SpatialFusionConv

        return SpatialFusionConv(64, name="spatial_fusion")(x)


UNFUSED = "^(?!.*spatial_fusion).*"


@pytest.mark.parametrize(("kind", "trained"), [("bf16", False), ("fused", False), ("fused", True)])
def test_a_convolution_no_rule_quantizes_computes_as_unwrapped_and_as_qwix_does(kind, trained):
    """A convolution Dew's quantized training leaves in float, a bf16 one under a weight-only rule
    (`Quantization.weight_only`) or one out of its patterns, at the kernels training starts from (a fusion's
    zeros) and at trained ones, computes what the unwrapped model does and what Qwix's own quantized
    training does by the same rule: value and gradients bitwise, compiled; and serves so."""
    qwix = pytest.importorskip("qwix")
    from dew.nn.conv import Conv

    if kind == "bf16":
        model = Conv(features=128, kernel_size=(2, 2), strides=(2, 2), padding="VALID", use_bias=False,
                     dtype=jnp.bfloat16)
        x = jax.random.normal(jax.random.key(0), (8, 16, 16, 4), jnp.bfloat16)
        spec, rule = Quantization(weight_only=True), {"module_path": ".*",
                                                      "op_names": ("dot_general", "einsum", "dot")}
    else:
        model, x = _Fused(), jax.random.normal(jax.random.key(0), (2, 8, 8, 64))
        spec, rule = Quantization(patterns=(UNFUSED,)), {"module_path": UNFUSED, "act_qtype": jnp.int8}
    variables = jax.tree.map(lambda leaf: leaf.astype(x.dtype), initialized(model, x, key=1))
    if trained:
        variables = jax.tree.map(lambda leaf: 0.1 * jax.random.normal(jax.random.key(2), leaf.shape),
                                 variables)
    out = jax.eval_shape(model.apply, variables, x)
    cotangent = jax.random.normal(jax.random.key(3), out.shape, out.dtype)
    direct = quantize_with(model, qwix.QtProvider([qwix.QtRule(weight_qtype=jnp.int8, **rule)]))
    plain, *others = (with_gradients(jax.jit(module.apply))(variables, x, cotangent)
                      for module in (model, spec.apply(model), direct))
    assert plain[0].dtype == x.dtype
    for found in others:
        jax.tree.map(np.testing.assert_array_equal, found, plain)
    if kind == "fused":
        served, served_variables = quantize_for_serving(model, variables, spec, x)
        np.testing.assert_array_equal(jax.jit(served.apply)(served_variables, x), plain[0])


def test_a_recorded_kernel_no_rule_matches_multiplies_by_its_own_recipe():
    """A served kernel stored quantized that reaches a matmul under rules naming none of it, as an unpacked
    task's member does under a rule naming its packed group, multiplies by the recipe it records: its
    weight-only logits bit for bit those of the rules that quantized it. Rules that quantize activations
    refuse it, whose recipe the kernel does not record."""
    pytest.importorskip("qwix")
    model, _, variables, ids = quantized_forward(Quantization(weight_only=True, patterns=(".*_proj",)))
    quantized = Quantization(weight_only=True, patterns=(".*_proj",))
    served, served_variables = quantize_for_serving(model, variables, quantized, ids)
    nothing = Quantization(weight_only=True, patterns=("none",))
    unmatched, _ = quantize_for_serving(model, variables, nothing, ids)
    np.testing.assert_array_equal(jax.jit(unmatched.apply)(served_variables, ids),
                                  jax.jit(served.apply)(served_variables, ids))
    activations, _ = quantize_for_serving(model, variables, Quantization(patterns=("none",)), ids)
    with pytest.raises(ValueError):
        activations.apply(served_variables, ids)


QUANTIZED_PROGRAMS_SEEDS = 8
"""Two programs of one quantized decoder's logits (`assert_quantized_alike`), whose errors from float64 pair
draw by draw, resolved at the fewest seeds (`FEWEST_SEEDS`)."""


def applied(scan: str, model, variables):
    """`model`'s logits over `variables`, its stack scanned or run a layer at a time (`layer_scan`)."""
    from dew.nn.kernels import generation

    def logits(ids):
        with generation.chosen(layer_scan=scan):
            return model.apply(variables, ids)
    return logits


def assert_quantized_alike(forward, reference, truth_fn, label: str) -> None:
    """`forward` and `reference`, two of Dew's programs of one quantized decoder's logits (a served one
    scanned and unrolled, serving and its quantized training), on par from `truth_fn`, a float64 twin's
    (check 1), over drawn token rows: XLA promises two programs no common bits, and an activation's int8
    code moves with an ulp of its input, moving the logits a code's step (0.098 on this decoder's when JAX
    0.12.1's CPU fusions rounded two programs' sums apart), as its distance from float64 moves too."""
    def draw(seed):
        return (jax.random.randint(jax.random.key(seed), (BATCH, SEQ_LEN), 0, VOCAB),)

    assert_as_exact(forward, dew_path(reference), draw, label, seeds=QUANTIZED_PROGRAMS_SEEDS,
                    truth_fn=truth_fn)


@pytest.mark.parametrize("overrides", [
    {}, {"qk_norm": False}, {"emb_features": 16, "num_heads": 2, "num_kv_heads": 2, "qk_norm": False}],
    ids=["qk-normed", "plain-heads", "two-heads"])
def test_a_served_int8_decoder_computes_scanned_what_it_computes_unrolled(overrides):
    """A served int8 decoder (`quantize_for_serving`) holds int8 kernels with their scales, and under the
    layer scan computes what it computes unrolled and what its quantized training computes, away from fp32,
    on par from float64 (check 1: two programs each): its scales read as the unrolled stack reads them
    (`held_scales`, row 12078)."""
    pytest.importorskip("qwix")
    spec = Quantization(patterns=(".*_proj",))
    model, qmodel, variables, ids = quantized_forward(spec, **overrides)
    served, served_variables = quantize_for_serving(model, variables, spec, ids)
    assert jnp.dtype(jnp.int8) in {leaf.dtype for leaf in jax.tree.leaves(served_variables["params"])}
    assert not np.array_equal(compiled_apply(served, served_variables, ids), model.apply(variables, ids))
    named = ", ".join(f"{key}={value}" for key, value in overrides.items()) or "qk-normed"
    # The truth is its quantized training's float64 twin: the served products scale in float32 by design
    # (`_scaled_in_float32`), which a float64 twin of the served decoder would keep.
    scanned, truth = applied("scanned", served, served_variables), applied("plain", float64_twin(qmodel),
                                                                           widened(variables))
    assert_quantized_alike(scanned, applied("plain", served, served_variables), truth,
                           f"a served int8 decoder scanned and unrolled, {named}")
    assert_quantized_alike(scanned, applied("scanned", qmodel, variables), truth,
                           f"a served int8 decoder and its quantized training, {named}")


def _direct_ptq(model, variables, qtype, weight_only):
    """Qwix's rules and quantized tree built independently of the task wrapper."""
    qwix = pytest.importorskip("qwix")
    fields = {"op_names": ("dot_general", "einsum", "dot")} if weight_only else {}
    rule = qwix.QuantizationRule(module_path=".*_proj", weight_qtype=qtype,
                                 act_qtype=None if weight_only else qtype, **fields)
    direct = quantize_with(model, qwix.PtqProvider([rule]), methods=entry_methods(model))
    shapes = nn.unbox(jax.eval_shape(direct.init, jax.random.key(0), jnp.zeros((1, 1), jnp.int32)))
    return direct, {**variables, "params": qwix.quantize_params(variables["params"], shapes["params"])}


def test_a_direct_qwix_ptq_decoder_computes_scanned_what_it_computes_unrolled():
    """The layer scan must also preserve Qwix's direct quantization."""
    qwix = pytest.importorskip("qwix")
    model = tiny()
    variables = initialized(model, jnp.zeros((1, 4), jnp.int32))
    direct, held = _direct_ptq(model, variables, jnp.int8, weight_only=False)
    # The truth is Qwix's own quantized training of the same rules in float64 over the float weights.
    rule = qwix.QtRule(module_path=".*_proj", weight_qtype=jnp.int8, act_qtype=jnp.int8)
    trained = quantize_with(model, qwix.QtProvider([rule]), methods=entry_methods(model))
    assert_quantized_alike(applied("scanned", direct, held), applied("plain", direct, held),
                           applied("plain", float64_twin(trained), widened(variables)),
                           "Qwix's own PTQ decoder scanned and unrolled")


@pytest.mark.parametrize("named", [False, True], ids=["the model's own", "a named layer its rule matches"])
def test_a_direct_qwix_quantized_dense_step_is_taken_again_with_no_trace(named):
    """A Dense layer Qwix quantizes directly (`qwix.quantize_model` with a provider that runs unjitted,
    which sets none of Dew's quantization contexts), the model's own or a named `proj` (no bias) a model
    calls, under a rule matching `.*proj` alone, stepped through `dew.jit`: the rule its provider answers
    within the call (`dew.nn.qwix_rules.qwix_rule`, read where the layer hands Qwix its product) is the
    call's own, never the step's, where Qwix answers none (at its root, where the named layer's rule matches
    nothing), so the step computes as JAX's jit computes the quantized model and its program is taken again
    at the next identical call with no trace (`executable_only`)."""
    qwix = pytest.importorskip("qwix")
    import dew
    from dew.nn.dense import Dense
    from dew.telemetry.compiles import executable_only

    class Calling(nn.Module):
        @nn.compact
        def __call__(self, x):
            return Dense(16, use_bias=False, name="proj")(x)

    rule = qwix.QtRule(module_path=".*proj" if named else ".*", weight_qtype=jnp.int8, act_qtype=jnp.int8)
    model = qwix.quantize_model(Calling() if named else Dense(16), qwix.QtProvider([rule], disable_jit=True))
    x = jax.random.normal(jax.random.key(0), (2, 16), jnp.float32)
    variables = model.init(jax.random.key(1), x)
    step = dew.jit(lambda x: model.apply(variables, x))
    first = step(x)
    jitted = jax.jit(lambda x: model.apply(variables, x))(x)
    np.testing.assert_array_equal(np.asarray(first), np.asarray(jitted), strict=True)
    with executable_only():
        again = step(x)
    np.testing.assert_array_equal(np.asarray(first), np.asarray(again), strict=True)


def test_an_attention_qwix_quantizes_directly_runs_its_rules_launch():
    """A causal attention call on Rime's launch in a model Qwix quantizes directly (`qwix.quantize_model`, an
    int8 rule of activations and weights at every module, its provider unjitted, which sets none of Dew's
    quantization contexts): the rule owns its products (`dew.nn.attention_quantized.owner`, read where Qwix
    intercepts them), so its program runs Rime's quantized launch (`rime.attention` of the codes' scales,
    its weights coded at each row's maximum, 127.5), never the whole products' launch, which on a GPU no
    interception of Qwix's reaches."""
    qwix = pytest.importorskip("qwix")
    from dew.nn.attention import scaled_dot_product_attention
    from dew.nn.programs import equations

    class Attending(nn.Module):
        @nn.compact
        def __call__(self, query, key, value):
            return scaled_dot_product_attention(query, key, value, causal=True, implementation="rime")

    rule = qwix.QtRule(module_path=".*", weight_qtype=jnp.int8, act_qtype=jnp.int8)
    model = qwix.quantize_model(Attending(), qwix.QtProvider([rule], disable_jit=True))
    operands = [jax.ShapeDtypeStruct((1, 4, 2, 16), jnp.float32)] * 3
    program = jax.make_jaxpr(lambda *operands: model.apply({}, *operands))(*operands)
    launches = [{key: leaves[0] for key, leaves, _ in each.params["attributes"]}
                for each in equations(program.jaxpr)
                if each.primitive.name == "composite" and each.params["name"] == "rime.attention"]
    coded = [each.get("rounds") == 127.5 and each.get("query_scales") is True for each in launches]
    assert coded and all(coded), launches


def test_two_layers_qwix_quantizes_by_rules_of_their_own_in_one_step_read_each_its_own():
    """Two Dense layers Qwix quantizes directly under providers of different rules for one op (int8, fp8), in
    one `dew.jit` step: each reads its own provider's rule (`dew.nn.qwix_rules.qwix_rule`, its scope each
    provider entered its own, `_scope`), so the step computes as JAX's jit computes the two layers apart (a
    compile of Qwix's fake quantization rounds as no eager run does), and is taken again at its next call
    with no trace. (A provider swapped within the step's closure between its calls is no call of its own,
    as under `jax.jit`.)"""
    qwix = pytest.importorskip("qwix")
    import dew
    from dew.nn.dense import Dense
    from dew.telemetry.compiles import executable_only

    class Stacked(nn.Module):
        first: nn.Module
        second: nn.Module

        @nn.compact
        def __call__(self, x):
            return self.second(self.first(x))

    def quantized(dtype):
        rule = qwix.QtRule(module_path=".*", weight_qtype=dtype, act_qtype=dtype)
        return qwix.quantize_model(Dense(16), qwix.QtProvider([rule], disable_jit=True))

    x = jax.random.normal(jax.random.key(0), (2, 16), jnp.float32)
    int8, fp8 = quantized(jnp.int8), quantized(jnp.float8_e4m3fn)
    model = Stacked(int8, fp8)
    variables = model.init(jax.random.key(1), x)
    step = dew.jit(lambda x: model.apply(variables, x))

    def apart(first, second):
        @jax.jit
        def layers(x):
            inner = first.apply({"params": variables["params"]["first"]}, x)
            return second.apply({"params": variables["params"]["second"]}, inner)

        return layers(x)

    first = step(x)
    np.testing.assert_array_equal(np.asarray(first), np.asarray(apart(int8, fp8)), strict=True)
    with executable_only():
        np.testing.assert_array_equal(np.asarray(step(x)), np.asarray(first), strict=True)


def test_a_contraction_step_warmed_plain_takes_a_direct_qwix_rule_inside_its_module():
    """One `dew.jit` contraction (`float32_einsum`) called plain, then within a module Qwix quantizes
    directly (`qwix.quantize_model`, its provider's jits left jitted, so the step's program is held) at the
    same shapes: its plain program held Qwix's rule absent (`dew.nn.qwix_rules.qwix_rule`, read where none
    intercepts), which Qwix's interception answers otherwise, so the step is traced again there and computes
    as a step first called within the module, never as its plain program."""
    qwix = pytest.importorskip("qwix")
    import dew
    from dew.nn.precision import float32_einsum

    def product(x, kernel):
        return float32_einsum("bi,io->bo", x, kernel)

    class Projected(nn.Module):
        step: Callable

        @nn.compact
        def __call__(self, x):
            return self.step(x, self.param("kernel", nn.initializers.normal(1.0), (16, 16)))

    rule = qwix.QtRule(module_path=".*", weight_qtype=jnp.int8, act_qtype=jnp.int8)
    provider = qwix.QtProvider([rule])
    x = jax.random.normal(jax.random.key(0), (2, 16), jnp.float32)
    warmed, cold = dew.jit(product), dew.jit(product)
    variables = Projected(dew.jit(product)).init(jax.random.key(1), x)
    plain = warmed(x, variables["params"]["kernel"])
    within = qwix.quantize_model(Projected(warmed), provider).apply(variables, x)
    first = qwix.quantize_model(Projected(cold), provider).apply(variables, x)
    np.testing.assert_array_equal(np.asarray(within), np.asarray(first), strict=True)
    assert not np.array_equal(np.asarray(within), np.asarray(plain))


def test_one_contraction_step_in_two_sibling_modules_of_one_provider_reads_each_ones_rule():
    """One `dew.jit` contraction (`float32_einsum`) called within two sibling modules of one model Qwix
    quantizes directly, its provider's rules matching them apart (`left` int8, `right` fp8), at the same
    shapes: its program at `left` held `left`'s rule (`dew.nn.qwix_rules.qwix_rule`, its scope the calling
    module's path), which `right` answers otherwise, so the step is traced again there and each sibling
    computes as one whose step is its own."""
    qwix = pytest.importorskip("qwix")
    import dew
    from dew.nn.precision import float32_einsum

    def product(x, kernel):
        return float32_einsum("bi,io->bo", x, kernel)

    class Projected(nn.Module):
        step: Callable

        @nn.compact
        def __call__(self, x):
            return self.step(x, self.param("kernel", nn.initializers.normal(1.0), (16, 16)))

    class Siblings(nn.Module):
        left: Callable
        right: Callable

        @nn.compact
        def __call__(self, x):
            return Projected(self.left, name="left")(x), Projected(self.right, name="right")(x)

    provider = qwix.QtProvider([
        qwix.QtRule(module_path="left", weight_qtype=jnp.int8, act_qtype=jnp.int8),
        qwix.QtRule(module_path="right", weight_qtype=jnp.float8_e4m3fn, act_qtype=jnp.float8_e4m3fn)])
    x = jax.random.normal(jax.random.key(0), (2, 16), jnp.float32)
    shared = dew.jit(product)
    variables = Siblings(dew.jit(product), dew.jit(product)).init(jax.random.key(1), x)
    left, right = qwix.quantize_model(Siblings(shared, shared), provider).apply(variables, x)
    apart = qwix.quantize_model(Siblings(dew.jit(product), dew.jit(product)), provider).apply(variables, x)
    np.testing.assert_array_equal(np.asarray(left), np.asarray(apart[0]), strict=True)
    np.testing.assert_array_equal(np.asarray(right), np.asarray(apart[1]), strict=True)


def test_one_step_applying_a_child_model_within_a_module_of_two_providers_reads_each_ones_rule():
    """One `dew.jit` step applying a child model (its own root, `child.apply`) called within a named module
    of a model Qwix quantizes directly under two providers whose rules match the child's root alone (int8,
    fp8), at the same shapes: the child reads its provider's rule within a scope of its own, which never
    reaches the step's recording, but the step's program holds the scope it opened in (its provider's), so
    the step is traced again under the second and computes under each as a step of its own."""
    qwix = pytest.importorskip("qwix")
    import dew
    from dew.nn.precision import float32_einsum

    class Child(nn.Module):
        @nn.compact
        def __call__(self, x):
            return float32_einsum("bi,io->bo", x, self.param("kernel", nn.initializers.normal(1.0), (16, 16)))

    x = jax.random.normal(jax.random.key(0), (2, 16), jnp.float32)
    child = Child()
    variables = child.init(jax.random.key(1), x)

    def applied(x):
        return child.apply(variables, x)

    class Entry(nn.Module):
        step: Callable

        @nn.compact
        def __call__(self, x):
            return self.step(x)

    class Outer(nn.Module):
        step: Callable

        @nn.compact
        def __call__(self, x):
            return Entry(self.step, name="entry")(x)

    def provider(qtype):
        return qwix.QtProvider([qwix.QtRule(module_path="^$", weight_qtype=qtype, act_qtype=qtype)])

    shared = dew.jit(applied)
    for qtype in (jnp.int8, jnp.float8_e4m3fn):
        taken = qwix.quantize_model(Outer(shared), provider(qtype)).apply({}, x)
        own = qwix.quantize_model(Outer(dew.jit(applied)), provider(qtype)).apply({}, x)
        np.testing.assert_array_equal(np.asarray(taken), np.asarray(own), strict=True)


def test_one_step_applying_a_child_a_fixed_provider_leaves_reads_each_ambient_providers_rule():
    """One `dew.jit` step applying a child model a provider of its own quantizes (`qwix.quantize_model`)
    whose rule matches none of it, so Qwix falls through to the ambient provider's, called within a named
    module of a model two ambient providers quantize apart (int8, fp8) at the same path and shapes: the
    step's program holds the provider stack it began under (`dew.nn.qwix_rules.qwix_entry`), so it is traced
    again under the second and computes under each as a step of its own."""
    qwix = pytest.importorskip("qwix")
    import dew
    from dew.nn.precision import float32_einsum

    class Child(nn.Module):
        @nn.compact
        def __call__(self, x):
            return float32_einsum("bi,io->bo", x, self.param("kernel", nn.initializers.normal(1.0), (16, 16)))

    x = jax.random.normal(jax.random.key(0), (2, 16), jnp.float32)
    variables = Child().init(jax.random.key(1), x)
    fixed = qwix.quantize_model(Child(), qwix.QtProvider([qwix.QtRule(module_path="^none$",
                                                                      weight_qtype=jnp.int8)]))

    def applied(x):
        return fixed.apply(variables, x)

    class Entry(nn.Module):
        step: Callable

        @nn.compact
        def __call__(self, x):
            return self.step(x)

    class Outer(nn.Module):
        step: Callable

        @nn.compact
        def __call__(self, x):
            return Entry(self.step, name="entry")(x)

    def provider(qtype):
        return qwix.QtProvider([qwix.QtRule(module_path=".*", weight_qtype=qtype, act_qtype=qtype)])

    shared = dew.jit(applied)
    for qtype in (jnp.int8, jnp.float8_e4m3fn):
        taken = qwix.quantize_model(Outer(shared), provider(qtype)).apply({}, x)
        own = qwix.quantize_model(Outer(dew.jit(applied)), provider(qtype)).apply({}, x)
        np.testing.assert_array_equal(np.asarray(taken), np.asarray(own), strict=True)


def test_a_step_under_a_provider_stating_none_of_its_dispatch_is_made_again_at_each_call():
    """A `dew.jit` step called twice within a model a provider quantizes whose class states none of what
    decides its ops (a subclass of Qt's opting into no dispatch key, `QuantizationProvider.dispatch_key`):
    its trace read what no fact states (`dew._facts.unreused`), so its program is held for no later call,
    traced again at the second, computing alike, never tried again past it."""
    qwix = pytest.importorskip("qwix")
    import dew
    from dew.nn.precision import float32_einsum
    from dew.telemetry.compiles import Compiles

    class Own(qwix.QtProvider):
        pass

    def product(x, kernel):
        return float32_einsum("bi,io->bo", x, kernel)

    class Projected(nn.Module):
        step: Callable

        @nn.compact
        def __call__(self, x):
            return self.step(x, self.param("kernel", nn.initializers.normal(1.0), (16, 16)))

    x = jax.random.normal(jax.random.key(0), (2, 16), jnp.float32)
    variables = Projected(dew.jit(product)).init(jax.random.key(1), x)
    rule = qwix.QtRule(module_path=".*", weight_qtype=jnp.int8, act_qtype=jnp.int8)
    model = qwix.quantize_model(Projected(dew.jit(product)), Own([rule]))
    with Compiles(None) as listened:
        first, second = model.apply(variables, x), model.apply(variables, x)
    traced = {id(program.span) for program in listened.programs
              if program.span is not None and program.span.traced}
    assert len(traced) == 2, traced
    np.testing.assert_array_equal(np.asarray(first), np.asarray(second), strict=True)


RULED_CHILD = """
import flax.linen as nn
from dew.nn.precision import float32_einsum


class Child(nn.Module):
    @nn.compact
    def __call__(self, x):
        return float32_einsum("bi,io->bo", x, self.param("kernel", nn.initializers.normal(1.0), (16, 16)))


def applied(variables, x):
    return Child().apply(variables, x)
"""

RESTARTED_RULED = """
import json, site, sys

sys.path.insert(0, site.getusersitepackages())
import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import qwix
import ruled_child
from dew.nn.kernels.options import answering
from dew.telemetry.compiles import Compiles

listened = Compiles(None).__enter__()
step = answering(ruled_child.applied)
x = jax.random.normal(jax.random.key(0), (2, 16), jnp.float32)
variables = ruled_child.Child().init(jax.random.key(1), x)


class Entry(nn.Module):
    @nn.compact
    def __call__(self, x):
        return step(variables, x)


class Outer(nn.Module):
    @nn.compact
    def __call__(self, x):
        return Entry(name="entry")(x)


class Own(qwix.QtProvider):
    pass


qtype = {"int8": jnp.int8, "fp8": jnp.float8_e4m3fn}[sys.argv[1]]
kind = {"qt": qwix.QtProvider, "own": Own}[sys.argv[2]]
provider = kind([qwix.QtRule(module_path="^$", weight_qtype=qtype, act_qtype=qtype)])
out = qwix.quantize_model(Outer(), provider).apply({}, x)
traced = len({id(program.span) for program in listened.programs
              if program.span is not None and program.span.traced})
print(json.dumps({"traced": traced, "out": np.asarray(out).tolist()}))
"""


def test_a_restarted_step_whose_child_reads_its_providers_rule_runs_as_its_providers_own(tmp_path):
    """A restarted step (`answering`) of an installed package's code applying a child model, its rule
    matched at the child's root alone, called within a named module of a model Qwix quantizes directly, in
    new processes over one compilation cache (the child's rule asked again at the child's root, where its
    recording began elsewhere, `dew.nn.qwix_rules._from_begin`): under int8 it is traced and kept, and under
    int8 again traced not at all; under fp8, the same path and shapes, its program holds the provider stack
    it began under (`dew.nn.qwix_rules.qwix_entry`, stated, never a provider's identity), so it is traced
    again and computes
    as a process keeping nothing. Under a provider stating none of its dispatch (a subclass of Qt's opting
    into no key) it reaches its keeping and is kept for no process: traced again in the next, computing
    alike, the cache holding no record more."""
    pytest.importorskip("qwix")
    from process_support import fresh

    installed = Path(sysconfig.get_path("purelib", "posix_user", {"userbase": str(tmp_path)}))
    (release := installed / "ruled-1.0.dist-info").mkdir(parents=True)
    (release / "METADATA").write_text("Metadata-Version: 2.1\nName: ruled\nVersion: 1.0\n")
    (release / "top_level.txt").write_text("ruled_child\n")
    (installed / "ruled_child.py").write_text(RULED_CHILD)
    variables = {"JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS": "0", "JAX_ENABLE_COMPILATION_CACHE": "true",
                 "PYTHONUSERBASE": str(tmp_path)}

    def run(qtype, cache, kind="qt"):
        return fresh(RESTARTED_RULED, qtype, kind, cache_dir=tmp_path / cache, variables=variables)

    def records(cache):
        return sorted(path.name for path in (tmp_path / cache).glob("dew-*")
                      if path.is_file() and not path.name.endswith("-atime"))

    int8, again = run("int8", "kept"), run("int8", "kept")
    assert int8["traced"] and not again["traced"], (int8, again)
    fp8, alone = run("fp8", "kept"), run("fp8", "alone")
    assert fp8["traced"], fp8
    assert fp8["out"] == alone["out"] != int8["out"] == again["out"]
    assert records("kept")
    unkeyed = run("int8", "unkeyed", "own")
    assert not records("unkeyed")
    unkeyed_again = run("int8", "unkeyed", "own")
    assert unkeyed["traced"] and unkeyed_again["traced"], (unkeyed, unkeyed_again)
    assert unkeyed["out"] == unkeyed_again["out"] == int8["out"]


@pytest.mark.parametrize("dtype", ["int8", "fp8"])
@pytest.mark.parametrize("weight_only", [False, True])
def test_a_quantized_text_task_matches_qwix_direct_logits_and_generation(dtype, weight_only):
    """A task quantized for serving gives Qwix's own logits and greedy draws bit for bit, both run a layer at
    a time (a scan of the runs its own store stacks rounds as another program), its kernels stored in the
    rule's dtype and the task it came from left as it was; over host weights it keeps host storage, a
    quantized kernel's buffers included, and places once the weights its generations read."""
    from dew.inference import TextGeneration
    from dew.nn.kernels import generation
    from dew.sampling import Sampling

    pytest.importorskip("qwix")
    model = tiny()
    prompt = jnp.asarray(token_batch()["text"][:, :4])
    variables = initialized(model, prompt)
    task = TextGeneration(model, variables, sampling=Sampling(temperature=0), max_new_tokens=4)
    spec = Quantization(dtype=dtype, weight_only=weight_only, patterns=(".*_proj",))
    served = task.quantized(spec)
    qtype = jnp.int8 if dtype == "int8" else jnp.float8_e4m3fn
    reference, expected_variables = _direct_ptq(model, variables, qtype, weight_only)
    expected_logits = jax.jit(reference.apply)(expected_variables, prompt)
    with generation.chosen(layer_scan="plain"):
        logits = jax.jit(served.model.apply)(served.variables, prompt)
    np.testing.assert_array_equal(logits, expected_logits)
    assert not np.array_equal(logits, jax.jit(model.apply)(variables, prompt))
    assert jnp.dtype(qtype) in {leaf.dtype for leaf in jax.tree.leaves(served.variables)}
    assert jnp.dtype(qtype) not in {leaf.dtype for leaf in jax.tree.leaves(task.variables)}
    hosted = task.bind(jax.device_get(variables)).quantized(spec)
    assert all(isinstance(leaf, np.ndarray) for leaf in jax.tree.leaves(hosted.variables))
    assert all(isinstance(leaf, jax.Array) for leaf in jax.tree.leaves(hosted.placed))
    with generation.chosen(layer_scan="plain"):
        expected, *drawn = (each(prompt, key=7).host() for each in (
            TextGeneration(reference, expected_variables, sampling=task.sampling,
                           max_new_tokens=task.max_new_tokens), served, hosted))
    for each in drawn:
        jax.tree.map(np.testing.assert_array_equal, each, expected)


PACKED_SEEDS = 256
"""The packed quantized pipeline's declared seeds for check 1 (`assert_as_exact`), sized by `seeds_for`
on armada."""


def test_quantizing_packed_pipeline_weights_matches_the_canonical_quantized_model():
    """`dew.pipeline` packs a decoder's projections before quantizing them; served packed, its logits
    and its draws' log-likelihoods, a task's and a server's, are on par (check 1) with the canonical
    tree's quantized the same way, over drawn prompts, from the quantized model's own float64 value:
    the unquantized model in float64 over the canonical served weights dequantized exactly (int8
    times scale in float64; weight-only, the activations are not quantized). The greedy draws are the
    canonical ones, and their behaviour log-likelihoods its exact zeros."""
    from model_support import serving_truth

    import dew
    from dew.inference.serving import Server
    from dew.interop import Pretrained
    from dew.sampling import Sampling

    pytest.importorskip("qwix")
    directory = Path(__file__).parent / "fixtures/hf/llama-tiny"
    spec = Quantization(weight_only=True, patterns=(".*_proj",))
    canonical = Pretrained.load(directory, dtype="float32").text_generation(
        sampling=Sampling(temperature=0, eos_token_ids=None))
    packed = dew.pipeline(str(directory), dtype="float32")
    reference = canonical.quantized(spec)
    served = packed.quantized(spec)
    server = Server.from_task(served, slots=max(2, jax.device_count()), capacity=64)
    vocab = canonical.model.vocab_size

    def prompt_of(seed) -> np.ndarray:
        return np.random.default_rng(int(seed)).integers(1, vocab, size=(1, 3)).astype(np.int32)

    @functools.cache
    def drawn(seed: int):
        """The canonical task's, the packed task's and the packed server's draws from the seed's prompt."""
        prompt = prompt_of(seed)
        expected = reference(prompt, 4, key=seed).host()
        actual = served(prompt, 4, key=seed).host()
        from_server = server([prompt[0].tolist()], 4, key=seed)[0].host()
        for found in (actual, from_server):
            np.testing.assert_array_equal(found.tokens, expected.tokens)
            np.testing.assert_array_equal(found.behavior_log_probs, expected.behavior_log_probs)
        return expected, actual, from_server

    def raw(generation):
        return generation.raw_log_probs[0, :generation.lengths[0]]

    # Each side's forward compiled once over the seeds, where run op by op it took most of the case's
    # four minutes on armada (ledger 4373).
    packed_logits = jax.jit(lambda prompt: served.model.apply(served.variables, prompt))
    canonical_logits = jax.jit(lambda prompt: reference.model.apply(reference.variables, prompt))

    @as_given
    def packed_side(seed):
        _, actual, from_server = drawn(int(seed))
        return {"logits": np.asarray(packed_logits(prompt_of(seed))), "task": raw(actual),
                "server": raw(from_server)}

    @as_given
    def canonical_side(seed):
        expected, _, _ = drawn(int(seed))
        return {"logits": np.asarray(canonical_logits(prompt_of(seed))), "task": raw(expected),
                "server": raw(expected)}

    wide, weights = serving_truth(reference, canonical.model)
    wide_logits = jax.jit(lambda tokens: wide.apply(weights, tokens))

    @as_given
    def truth(seed):
        """The quantized model's float64 logits over the seed's prompt and its raw log-likelihood of
        the canonical draw's tokens, teacher-forced: a host function of the seed, as the arms are."""
        expected, _, _ = drawn(int(seed))
        prompt = prompt_of(seed)
        tokens = expected.tokens[0, expected.prompt_width:expected.prompt_width + expected.lengths[0]]
        with jax.enable_x64(new_val=True):
            log_probs = jax.nn.log_softmax(wide_logits(np.concatenate([prompt[0], tokens])[None])[0], -1)
            logits = np.asarray(wide_logits(prompt))
        width = prompt.shape[1]
        picked = np.asarray(log_probs[np.arange(width - 1, width - 1 + len(tokens)), tokens])
        return {"logits": logits, "task": picked, "server": picked}

    assert_as_exact(packed_side, canonical_side, lambda seed: (np.int32(seed),), "packed quantized pipeline",
                    seeds=PACKED_SEEDS, truth_fn=truth)


SPLIT_SEEDS = 16
"""The split quantized tree's declared seeds for check 1 (`assert_as_exact`), sized by `seeds_for` on
armada."""


def test_an_objective_over_a_quantized_packed_task_holds_the_canonical_tree():
    """A task's tree quantized for serving holds its projections packed; an objective built over it, a
    distillation teacher's, holds the model's canonical tree (`dew.nn.projections.unpacked`), each
    member the packed kernel's columns quantized as they were (`split_columns`), and computes logits on
    par (check 1) with the served task's over drawn prompts, from the quantized model's own float64
    value: the unquantized model in float64 over the served packed weights dequantized exactly. A
    rule that quantizes activations and names the packed site alone keeps that group packed, its members
    named by no rule: the objective's forward is the served task's."""
    from model_support import serving_truth

    import dew
    from dew.interop import Pretrained

    qwix = pytest.importorskip("qwix")
    directory = Path(__file__).parent / "fixtures/hf/llama-tiny"
    served = dew.pipeline(str(directory), dtype="float32").quantized(
        Quantization(weight_only=True, patterns=(".*_proj",)))
    # The served tree holds its runs stacked as its scan reads them; a reader by layer reads them so.
    packed_layer = stored_layers(served.model, served.variables)["params"]["layers_0"]
    assert "qkv_proj" in packed_layer["self_attn"]
    held = LMObjective(served.model, 3, variables=served.variables).variables
    layer = stored_layers(served.model, held)["params"]["layers_0"]
    assert "qkv_proj" not in layer["self_attn"] and "gate_up_proj" not in layer["mlp"]
    for (block, packed_name), names in ((("self_attn", "qkv_proj"), ("q_proj", "k_proj", "v_proj")),
                                        (("mlp", "gate_up_proj"), ("gate_proj", "up_proj"))):
        if packed_name not in packed_layer[block]:
            continue
        members = [qwix.dequantize(layer[block][name]["kernel"].array) for name in names]
        np.testing.assert_array_equal(np.concatenate(members, axis=-1),
                                      qwix.dequantize(packed_layer[block][packed_name]["kernel"].array))
    canonical = Pretrained.load(directory, dtype="float32").model
    wide, weights = serving_truth(served, canonical)

    def draw(seed):
        tokens = np.random.default_rng([0x1313, seed]).integers(1, canonical.vocab_size, size=(2, 5))
        return (tokens.astype(np.int32),)

    assert_as_exact(lambda tokens: served.model.apply(held, tokens),
                    dew_path(lambda tokens: served.model.apply(served.variables, tokens)), draw,
                    "split quantized tree", seeds=SPLIT_SEEDS,
                    truth_fn=lambda tokens: wide.apply(weights, tokens))
    packed_only = dew.pipeline(str(directory), dtype="float32").quantized(
        Quantization(patterns=(".*/qkv_proj",)))
    kept = LMObjective(packed_only.model, 3, variables=packed_only.variables).variables
    assert "qkv_proj" in stored_layers(packed_only.model, kept)["params"]["layers_0"]["self_attn"]
    tokens = draw(0)[0]
    np.testing.assert_array_equal(packed_only.model.apply(kept, tokens),
                                  packed_only.model.apply(packed_only.variables, tokens))


@attending("reference")
def test_a_quantized_multimodal_task_keeps_its_processor_and_media():
    from pathlib import Path

    from dew.interop import Pretrained
    from dew.sampling import Sampling

    pytest.importorskip("qwix")
    directory = Path(__file__).parent / "fixtures/hf/gemma3-native-tiny"
    source = Pretrained.load(directory, dtype="float32", max_seq_len=64)
    task = source.text_generation(sampling=Sampling(temperature=0))
    image = np.load(directory / "raw_images.npy")[0]
    prompt = "token7 <start_of_image> token9"
    inputs = source.processor(prompt, images=[image])
    spec = Quantization(weight_only=True, patterns=(".*_proj",))
    served = task.quantized(spec, example=inputs)
    model, variables = quantize_for_serving(
        task.model, task.variables, spec, inputs.tokens, **inputs.kwargs()
    )
    np.testing.assert_array_equal(served.model.apply(served.variables, inputs.tokens, **inputs.kwargs()),
                                  model.apply(variables, inputs.tokens, **inputs.kwargs()))
    generated = served(prompt, 3, key=0, images=[image])
    assert generated.text == task.decode(generated)
    assert len(generated.text) == 1 and generated.text[0]
    assert served.processor is task.processor and served.sampling == task.sampling


PIPELINE_SEEDS = 512
"""The quantized pipeline's declared seeds for check 1 (`assert_as_exact`), sized by `seeds_for` on
armada."""


@pytest.mark.mesh
@pytest.mark.check1_shards(seeds=512, per_task=128)
def test_a_quantized_pipeline_has_finite_loss_and_gradients():
    """The int8 trunk over two stages on the eight simulated devices: finite
    loss and gradients, and the loss on par with the plain wrapped loop's
    (check 1) from the unquantized model's float64 loss, over drawn weights
    and tokens: the pipeline quantizes its microbatches as the loop
    quantizes the batch, the way the bf16 pipeline test holds its policy's
    rounding. (The gradients are not drawn: int8 rounding is
    discontinuous, so a gradient's error from the float model jumps where a
    value crosses a level, and the loop's own does not resolve within 512
    seeds.) Its seeds are drawn in map tasks of 128 (ledger 3890: they took
    most of 140 s in one task)."""
    pytest.importorskip("qwix")
    model = tiny(num_layers=4)
    qmodel = Quantization().apply(model)
    info = Step(step=jnp.zeros((), jnp.int32), key=jax.random.key(3), ema=None)
    init = jax.jit(lambda *args: nn.unbox(model.init(*args)))

    def draw(seed):
        variables = init(jax.random.key(seed), jnp.ones((1, SEQ_LEN), jnp.int32))
        rows = np.random.default_rng(seed).integers(0, VOCAB, size=(8, SEQ_LEN + 1)).astype(np.int32)
        # A step's loss, taken with its backward under its own cotangent, one.
        return variables, rows, np.float32(1)

    def gradient(objective):
        def step(params, variables, batch, cotangent):
            return with_gradients(lambda params: objective.scalar_loss(
                {**variables, "params": params}, batch, info)[0])(params, cotangent)
        return jax.jit(step)

    def runner(spec, microbatches=None):
        mesh = spec.build()
        program = gradient(LMObjective(qmodel, SEQ_LEN))

        @as_given
        def run(variables, rows, cotangent):
            placed = jax.device_put(variables, Layout(min_shard=256).shardings(mesh, variables))
            with jax.set_mesh(mesh), pipeline_microbatches(microbatches):
                value, grads = program(placed["params"], placed, shard_batch(mesh, {"text": rows}), cotangent)
            return np.asarray(value), jax.tree.map(np.asarray, grads)
        return run

    unquantized = gradient(LMObjective(model.clone(dtype=jnp.float64), SEQ_LEN))
    loop, piped = runner(MeshSpec(fsdp=8)), runner(MeshSpec(fsdp=4, stage=2), 2)
    loss, grads = piped(*draw(0))
    assert np.isfinite(loss) and all(np.isfinite(leaf).all() for leaf in jax.tree.leaves(grads))
    assert_as_exact(as_given(lambda *inputs: {"loss": piped(*inputs)[0]}),
                    as_given(lambda *inputs: {"loss": loop(*inputs)[0]}),
                    draw, "quantized pipeline loss", seeds=PIPELINE_SEEDS,
                    truth_fn=as_given(lambda variables, rows, cotangent: {"loss": np.asarray(unquantized(
                        variables["params"], variables, {"text": rows}, cotangent)[0])}))


GPU_CONVOLUTION_SEEDS = 8
"""The quantized convolution's GPU cell's declared seeds for check 1, sized by `seeds_for` on armada."""


def a_quantized_convolution_trains_and_serves_on_this_gpu_as_qwix_computes_it_on_the_cpu():
    """A convolution trained under quantized gradients (`bwd_qtype`), its value and the gradients of its
    input and kernel, and the convolution served quantized (`quantize_for_serving`), each run on the
    default device, a GPU's in the GPU flow (tests/test_gpu_training.py), whose integer convolutions Qwix
    takes in float32 chunks (0.1.8.post4), on par (check 1) with Qwix's own quantized training of the same
    convolution computed on the CPU, which convolves its integers into int32, from the float convolution in
    float64 (ledger 4635: the CUDA path ran on no GPU, and on a CPU it passes at base too)."""
    qwix = pytest.importorskip("qwix")
    from dew.nn.conv import Conv

    settings = {"features": 8, "kernel_size": (3, 3), "padding": "SAME", "use_bias": False}
    conv, shape = Conv(**settings), (2, 12, 12, 4)
    own = quantize_with(Conv(**settings), qwix.QtProvider([qwix.QtRule(
        module_path=".*", weight_qtype=jnp.int8, act_qtype=jnp.int8, bwd_qtype=jnp.int8)]))
    cpu = jax.devices("cpu")[0]

    @ShapedAlike
    def draw(seed):
        keys = jax.random.split(jax.random.key(seed), 3)
        x = jax.random.normal(keys[0], shape)
        kernel = nn.unbox(conv.init(keys[1], x))["params"]["kernel"]
        return (np.asarray(x), np.asarray(kernel),
                np.asarray(jax.random.normal(keys[2], (*shape[:-1], settings["features"]))))

    def through(module):
        # Its value and the gradients of its input and kernel under the cotangent.
        return with_gradients(lambda x, kernel: module.apply({"params": {"kernel": kernel}}, x))

    own_run = jax.jit(through(own))

    @as_given
    def on_cpu(x, kernel, cotangent):
        return own_run(*jax.device_put((x, kernel, cotangent), cpu))

    assert_as_exact(jax.jit(through(Quantization(bwd_qtype="int8").apply(conv))), on_cpu, draw,
                    "quantized-gradient convolution", seeds=GPU_CONVOLUTION_SEEDS, truth_fn=through(conv))

    # Served: a kernel quantized once as a load stores it, over drawn inputs.
    kernel = initialized(conv, jnp.zeros(shape))["params"]["kernel"]
    module, variables = quantize_for_serving(conv, {"params": {"kernel": kernel}}, Quantization(),
                                             jnp.zeros(shape))
    own_forward = jax.jit(lambda x, kernel: own.apply({"params": {"kernel": kernel}}, x))
    wide = np.asarray(kernel, np.float64)

    @as_given
    def own_served(x):
        return own_forward(*jax.device_put((x, kernel), cpu))

    assert_as_exact(jax.jit(lambda x: module.apply(variables, x)), own_served,
                    lambda seed: (np.asarray(jax.random.normal(jax.random.key(seed), shape)),),
                    "served quantized convolution", seeds=GPU_CONVOLUTION_SEEDS,
                    truth_fn=lambda x: conv.apply({"params": {"kernel": wide}}, x))


# --------------------------------------------------------------------------
# The trainer's knob
# --------------------------------------------------------------------------

RES = 8
RUN_BATCH = 8
"""A whole-run batch: one record per simulated device, so the default mesh
splits it evenly."""


def diffusion_run(directory, batch=RUN_BATCH, **trainer):
    """The smallest unconditional diffusion run: a tiny DiT over 8-pixel
    images, one step, nothing written but the record."""
    from diffusion_support import images_of

    from dew.config import TrainerConfig
    from dew.config.diffusion import DiffusionRunConfig
    from dew.registry import ModelConfig

    return DiffusionRunConfig(
        model=ModelConfig(functools.partial(SimpleDiT, patch_size=4, emb_features=16,
                                            num_layers=1, num_heads=2, dtype="float32")),
        data=images_of("tfds://oxford_flowers102", RES, batch=batch), text=None,
            val_metrics=(),
        trainer=TrainerConfig(name="quantized", checkpoint_dir=str(directory), steps=1,
                              eval_every=None, checkpoint_every=None, compilation_cache_dir=None, **trainer),
                              objective=ObjectiveConfig(
                                  functools.partial(DiffusionObjective, guidance=None,
                                                    steps=2)))


def _whole_product_kernels() -> set[str]:
    """The attention kernels that form their products inside a launch a quantized model's rule never sees
    (`attention_kernels._WHOLE_PRODUCTS` among their supports)."""
    from dew.nn import attention_kernels

    return {kernel.name for op in (attention_kernels.ATTENTION, attention_kernels.DECODE)
            for kernel in op.kernels if attention_kernels._WHOLE_PRODUCTS in kernel.supports}


@pytest.mark.parametrize("target", ["sm100", "sm90"])
def test_an_int8_attention_blocks_auto_attention_is_its_rules_on_each_gpu(target):
    """A causal bf16 attention block of 32 query heads over 8, 64 wide, over 1024 tokens (16 rows on a B200,
    4 on an H100), its attention 'auto', traced for each: plain, its attention runs the reference Rime's
    launch is measured behind there (`attention_kernels.REFERENCES`: cuDNN on a B200,
    FlashAttention-3 on an H100); under Qwix's int8 rule (`Quantization`), which
    owns its products (`attention_quantized.owner`), no kernel forming its products past the rule (the
    complexity audit's A1: cuDNN returned 0.5 where the rule's products give about 0.4961)."""
    pytest.importorskip("qwix")
    from dew.nn.kernels import generation
    from dew.nn.kernels.generation import Choice
    from dew.nn.kernels.selection import Unlowerable
    from dew.nn.mixers import MixerContext
    from dew.nn.mixers.attention import CausalSelfAttention

    context = MixerContext(emb_features=2048, num_heads=32, num_kv_heads=8, head_dim=64, max_seq_len=1024,
                           dtype=jnp.bfloat16)
    rows = {"sm100": 16, "sm90": 4}[target]
    x = jax.ShapeDtypeStruct((rows, 1024, 2048), jnp.bfloat16)

    def kernels(block: nn.Module) -> set[str]:
        # The kernels its routes report, or the one a host without that kernel's library refuses to lower
        # for the target (`selection.Unlowerable`), the target's kernel all the same.
        try:
            with generation.assumed(target), generation.routes() as routes:
                params = jax.eval_shape(block.init, jax.random.key(0), x)
                jax.eval_shape(block.apply, params, x)
        except Unlowerable as refused:
            return {refused.kernel}
        return {route.kernel for route in routes if route.choice is Choice.ATTENTION}

    assert kernels(CausalSelfAttention(ctx=context)) == {{"sm100": "cudnn", "sm90": "flash"}[target]}
    owned = kernels(Quantization(dtype="int8").apply(CausalSelfAttention(ctx=context)))
    assert owned and not owned & _whole_product_kernels(), owned


# Each stack form and each step once: the layers' iteration and the step's rows are apart in the code.
@pytest.mark.parametrize(("step", "stack_scan"), [("decode", "plain"), ("mixed", "scanned")],
                         ids=["decode-plain", "mixed-scanned"], indirect=["stack_scan"])
def test_an_int8_models_paged_steps_read_their_rows_through_the_layers_attention(step, stack_scan):
    """A paged CausalTransformer (16-slot pages, 4 query heads over 2, 64 wide, bf16) through a decode step
    and a mixed serving step (`Admitted`: rows decoding beside an admitted prompt), traced for a B200 on its
    reported routes: plain, some route takes a kernel forming its products whole, inside a launch a rule
    never sees (a paged kernel of `kv_cache.PAGED`, the template's work list); under Qwix's int8 rule, which
    owns the steps' products, no route takes one (`PagedCase.owned`, `AttentionCase.quantized`), whichever
    kernels the selectors then pick (train 802's review F1 and F2: the mixed step's work list and paged
    read ran whole products), its stack run a layer at a time or scanned (row 12077: the scan refused the
    interpreted launch's effect)."""
    pytest.importorskip("qwix")
    from model_support import TINY_DECODER

    from dew.layout import coordinates
    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.nn.inputs import Admitted
    from dew.nn.kernels import generation
    from dew.nn.kernels.generation import Choice
    from dew.nn.kv_cache import KVCache, leaf_name, row_axis

    rows, width = 4, 6
    model = CausalTransformer(vocab_size=50, **{**TINY_DECODER, "num_kv_heads": 2, "head_dim": 64,
                                                "max_seq_len": 128, "dtype": jnp.bfloat16},
                              kv_cache=KVCache(page_size=16, pages=rows * 8))

    def routes_of(model: nn.Module) -> dict:
        params = jax.eval_shape(model.init, jax.random.key(0), jnp.zeros((1, 4), jnp.int32))

        def run(params):
            cache = model.apply(params, rows, method="init_cache", mutable=["cache"])[1]["cache"]
            if step == "decode":
                return model.apply({**params, "cache": cache}, jnp.zeros((rows, 1), jnp.int32),
                                   attention_mask=jnp.ones((rows, 1), bool), decode=True, mutable=["cache"])
            valid = jnp.ones((1, rows + 2 * width), bool)
            # A layer's page table (each layer's alike), its run's layers first where the stack scans
            # (`row_axis`).
            path, table = next((path, leaf) for path, leaf in jax.tree_util.tree_leaves_with_path(cache)
                               if leaf_name(path) == "page_table")
            tables = table[(0,) * row_axis(path)][jnp.asarray([3, 0])]
            admitted = Admitted(slots=jnp.asarray([3, rows]), cursors=jnp.asarray([0, 0]), continuing=True,
                                tables=tables)
            return model.apply({**params, "cache": cache}, jnp.zeros(valid.shape, jnp.int32),
                               jnp.asarray([[0, 1]]), decode=True, mutable=["cache"], admitted=admitted,
                               coordinates=coordinates(valid.shape, valid=valid),
                               method="states_and_logits_at")

        with generation.assumed("sm100"), generation.routes() as routes:
            jax.eval_shape(run, params)
        kernels = {choice: {route.kernel for route in routes if route.choice is choice}
                   for choice in (Choice.PAGED_DECODE, Choice.ATTENTION, Choice.DECODE)}
        # The work list's own selection, which it reports where the mixed step weighs it.
        listed = {route.kernel for route in routes if route.site.endswith("._one_work_list")}
        return kernels, listed

    # Every route each step's own program takes (the cache's opening traces no forward, so reports none:
    # `CausalTransformer.init_cache`), by its selector and kernel, the kernels a rule never sees among
    # them or not, each by what it is: a fused attention kernel of whole products, every paged kernel but
    # the generic one, which reads the rows through the layer's attention, and the template's work list,
    # which forms its products whole wherever it runs.
    from dew.nn import kv_cache

    whole = _whole_product_kernels()
    generic = {kernel.name for kernel in kv_cache.PAGED.kernels if kernel.generic}
    past_the_rule = {(choice, name) for choice in (Choice.ATTENTION, Choice.DECODE) for name in whole}
    past_the_rule |= {(Choice.PAGED_DECODE, kernel.name) for kernel in kv_cache.PAGED.kernels
                      if kernel.name not in generic}

    def taken(kernels, listed):
        return ({(choice, name) for choice, names in kernels.items() for name in names}
                | {("work list", name) for name in listed})

    def beyond(routes):
        return {route for route in routes if route in past_the_rule or route[0] == "work list"}

    plain = taken(*routes_of(model))
    assert beyond(plain), plain
    owned = taken(*routes_of(Quantization(dtype="int8").apply(model)))
    assert owned and not beyond(owned), owned
    # The rule's paged reads are the generic kernel's alone: the decode step's, and the mixed step's where
    # it takes one.
    paged = {name for choice, name in owned if choice is Choice.PAGED_DECODE}
    assert paged == generic if step == "decode" else paged <= generic, owned
    # So are they where a run names it for its paged steps, whose work list reads the pages through Rime's
    # attention (row 19957: the mixed step ran it whatever was named).
    with generation.chosen(paged_decode="gathered", attention="rime"):
        named = taken(*routes_of(model))
    reads = {name for choice, name in named if choice is Choice.PAGED_DECODE}
    assert "work list" not in {choice for choice, _ in named}, named
    assert reads == generic if step == "decode" else reads <= generic, named


HOST_SEEDS = 8
"""Check 1's declared seeds for a device's int8 run against the same run on the host."""


def assert_computed_as_on_the_host(run, draw, label: str) -> None:
    """`run(dtype, *inputs)` under the default device in float32 on par with the same run on the host's
    CPU in float32 (check 1), over the inputs `draw(seed)` computes on the host, the host's float64 run the
    truth.

    The host computes an int8 product exactly in either dtype, so a device whose int8 GEMM returns
    twice its product (XLA's Triton fusion, openxla/xla#51016) is further from float64 by orders of
    magnitude, while one that rounds its float parts in another order is as exact as the host."""
    cpu = jax.devices("cpu")[0]

    def on(dtype, device=None):
        def ran(*inputs):
            with jax.default_device(device):
                return jax.tree.map(lambda leaf: np.asarray(leaf, np.float64), run(dtype, *inputs))
        return as_given(ran)

    def drawn(seed):
        with jax.default_device(cpu):
            return jax.device_get(draw(seed))

    assert_as_exact(on(jnp.float32), on(jnp.float32, cpu), drawn, label, seeds=HOST_SEEDS,
                    truth_fn=on(jnp.float64, cpu))


def placed(tree, dtype):
    """`tree`'s host arrays on the default device, its floating leaves in `dtype`."""
    return jax.tree.map(lambda leaf: jnp.asarray(leaf, dtype if np.issubdtype(leaf.dtype, np.floating)
                                                 else leaf.dtype), tree)


def with_triton_gemms(flow) -> None:
    """Run `flow`, a function of this module, in a fresh process under the lane's flags without the
    one that keeps XLA's Triton GEMM fusion out of a program, deterministic ops (tests/lane_environment.py's
    `REPEATABLE_GPU_FLAGS`); here, where the lane sets no such flag. Its pinned autotuning then gives every
    GEMM a program leaves to Triton the fusion, as XLA's own autotuner does at small contractions, where it
    computed int8 dots as two or four times their product (openxla/xla#51016). XLA reads its flags once a
    process."""
    pytest.importorskip("qwix")
    here = Path(__file__).resolve().parent
    flags = without_flags(os.environ.get("XLA_FLAGS", ""), "--xla_gpu_deterministic_ops")
    if flags.split() == os.environ.get("XLA_FLAGS", "").split():
        # A lane with no such flag (the CPU lane's): a fresh process would run under this one's flags.
        flow()
        return
    script = f"import {Path(__file__).stem} as tests; tests.{flow.__name__}()"
    # pytest's own path (pyproject's `pythonpath`: the sources and the repository root) and this directory.
    path = os.pathsep.join([str(here.parent / "src"), str(here.parent), str(here)])
    run = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=1200,
                         cwd=here, env={**os.environ, "XLA_FLAGS": flags,
                                        "XLA_PYTHON_CLIENT_PREALLOCATE": "false", "PYTHONPATH": path})
    assert run.returncode == 0, run.stderr[-4000:]


def test_a_served_int8_text_task_scores_its_draws_as_the_host_does():
    """`TextGeneration.quantized` in int8 draws greedily and scores each draw (its raw
    log-probabilities) as the same task on the host does: the device's int8 products are its
    operands' products. With Triton's GEMMs open to XLA (`with_triton_gemms`)."""
    with_triton_gemms(served_text_flow)


def served_text_flow():
    from dew.inference import TextGeneration
    from dew.sampling import Sampling

    prompt = token_batch()["text"][:, :4]

    def draw(seed):
        return (nn.unbox(tiny().init(jax.random.key(seed), jnp.asarray(prompt))),)

    def run(dtype, held):
        task = TextGeneration(tiny(dtype=dtype), placed(held, dtype), sampling=Sampling(temperature=0),
                              max_new_tokens=4)
        served = task.quantized(Quantization(patterns=(".*_proj",)))
        return served(jnp.asarray(prompt), key=7).host().raw_log_probs

    assert_computed_as_on_the_host(run, draw, "an int8 text task's log-probabilities")


@attending("xla")
def test_an_int8_decision_task_answers_as_the_host_does():
    """`Decide` over a backbone quantized to int8 gives each option of each request the probability the
    same task gives it on the host. With Triton's GEMMs open to XLA (`with_triton_gemms`)."""
    with_triton_gemms(decision_flow)


def decision_flow():
    from decision_support import INTENT
    from test_decision_objective import EXAMPLES, LAYOUT, SPECIALS, TOKENIZER

    from dew.decision import Decide, DecisionObjective
    from dew.decision.model import DecisionModel
    from dew.nn.backbones.causal_transformer import CausalTransformer

    backbone = CausalTransformer(vocab_size=256, emb_features=32, num_layers=2, num_heads=2, mlp_features=64,
                                 max_seq_len=128)
    base = DecisionObjective(backbone, tokenizer=TOKENIZER, specials=SPECIALS, layout=LAYOUT)
    spec = Quantization(patterns=(".*_proj",))

    def draw(seed):
        return (nn.unbox(base.init(jax.random.key(seed))),)

    def run(dtype, held):
        # Every example's state asked at once: a decision's few probabilities a request, too few alone for a
        # GPU's ratio to the host's to resolve within the site's seeds (row 5017).
        model = DecisionModel(spec.apply(backbone.clone(dtype=dtype)), base.model.head.clone(dtype=dtype))
        task = Decide(model, placed(held, dtype), LAYOUT, TOKENIZER, SPECIALS)
        answers = task([(example.state, {"team": INTENT}) for example in EXAMPLES])
        return jnp.stack([answer["team"].probabilities for answer in answers])

    assert_computed_as_on_the_host(run, draw, "an int8 decision task's probabilities")


def test_an_int8_training_step_on_xla_default_options_moves_the_weights_by_the_hosts_gradient():
    """One SGD step of the trainer over a decoder quantized to int8 moves its weights by the gradient of
    its loss the host computes, from its forward's int8 products, on the planner's own rung; and a run
    whose recorded plan then compiles its step under XLA's default options, the planner's half rung, keeps
    the options its int8 products need to compute right, its step moving the weights by the host's gradient
    too. With Triton's GEMMs open to XLA (`with_triton_gemms`)."""
    with_triton_gemms(training_on_xla_default_options_flow)


def training_on_xla_default_options_flow():
    import json
    import tempfile

    with tempfile.TemporaryDirectory() as records:
        os.environ["DEW_RUNG_RECORDS"] = records
        assert_step_moves_by_the_hosts_gradient()
        [path] = Path(records).glob("*.json")
        stored = json.loads(path.read_text())
        assert not stored["rung"]["xla_defaults"]
        path.write_text(json.dumps({**stored, "rung": {**stored["rung"], "xla_defaults": True}}))
        assert_step_moves_by_the_hosts_gradient()
        assert json.loads(path.read_text())["rung"]["xla_defaults"], "the run planned its own rung"


def assert_step_moves_by_the_hosts_gradient():
    """One SGD step of the trainer over a decoder quantized to int8 moves its weights by the gradient
    of its loss the host computes, over the weights and rows each seed draws (check 1, HOST_SEEDS)."""
    from dew.data import Loading, Memory
    from dew.training.trainer import Trainer

    # Eight rows, one on each of the host's eight test devices.
    spec, length = Quantization(patterns=(".*_proj",)), 4
    cpu = jax.devices("cpu")[0]

    def draw(seed):
        with jax.default_device(cpu):
            held = nn.unbox(tiny().init(jax.random.key(seed), jnp.ones((1, length), jnp.int32)))
        text = np.random.default_rng(seed).integers(0, VOCAB, (8, length + 1)).astype(np.int32)
        return jax.device_get(held), text

    def flat(tree):
        return np.concatenate([np.ravel(np.asarray(leaf, np.float64)) for leaf in jax.tree.leaves(tree)])

    @as_given
    def moved(held, text):
        objective = LMObjective(spec.apply(tiny()), seq_len=length, ema_decay=None, variables=held)
        rows = Memory([{"text": row} for row in text]).read("memory")
        data = rows.shuffle().repeat().batch(8).loading(Loading(workers=0, threads=1, read_buffer=1))
        state = Trainer(objective, optax.sgd(1.0), key=0).fit(data, steps=1, log_every=100)
        return flat(held["params"]) - flat(jax.device_get(state.variables["params"]))

    def gradient(dtype):
        program = LMObjective(spec.apply(tiny(dtype=dtype)), seq_len=length, ema_decay=None)

        # One compiled program of the host's for every seed, where each seed's gradient ran op by op.
        @jax.jit
        def differentiated(variables, text):
            step = Step(jnp.asarray(0), jax.random.key(0), None, training=True)
            return jax.grad(parameter_loss(program, variables, {"text": text}, step))(variables["params"])

        @as_given
        def on_the_host(held, text):
            with jax.default_device(cpu):
                return flat(differentiated(placed(held, dtype), jnp.asarray(text)))
        return on_the_host

    assert_as_exact(moved, gradient(jnp.float32), draw, "an int8 training step's gradient", seeds=HOST_SEEDS,
                    truth_fn=gradient(jnp.float64))


def test_a_declared_reverse_reads_its_calls_rules_until_a_provider_enters_within_it():
    """A declared derivative called within an int8 provider's module holds its call's rules for its reverse
    (`dew.nn.qwix_rules.held_rules`): taken past that provider, the reverse reads int8, and a model a provider
    excluding it quantizes, entered within the reverse, reads none, its provider's own answer, though the
    answers where the reverse began and within the entry alike are none; taken within another provider's
    module, a module of that provider's entry the reverse calls, which its rules match apart (fp8), reads
    int8 still: within one entry the call's rules answer at every module."""
    qwix = pytest.importorskip("qwix")
    from flax import linen as nn

    from dew.nn import derivative_kinds, derivatives, qwix_rules

    seen = []

    class Reading(nn.Module):
        @nn.compact
        def __call__(self, x):
            rule = qwix_rules.qwix_rule()
            seen.append((self.name, None if rule is None else rule.weight_qtype))
            return x

    entered = qwix.quantize_model(Reading(), qwix.QtProvider([qwix.QtRule(module_path="^none$",
                                                                          weight_qtype=jnp.int8)]))
    within = []

    def backward(saved, cotangent):
        del saved
        rule = qwix_rules.qwix_rule()
        seen.append(("reverse", None if rule is None else rule.weight_qtype))
        if within:
            Reading(name="leaf")(cotangent)
        else:
            entered.apply({}, cotangent)
        return (cotangent,)

    copied = derivatives.declared_derivative(derivative_kinds.Protected(), lambda x: x, lambda x: (x, None),
                                             backward)
    pulled = []

    class Calling(nn.Module):
        @nn.compact
        def __call__(self, x):
            pulled.append(jax.vjp(copied, x)[1])
            return x

    class Taking(nn.Module):
        @nn.compact
        def __call__(self, x):
            return pulled[-1](x)[0]

    int8 = qwix.QtProvider([qwix.QtRule(module_path=".*", weight_qtype=jnp.int8, act_qtype=jnp.int8)])
    fp8 = qwix.QtProvider([qwix.QtRule(module_path="leaf", weight_qtype=jnp.float8_e4m3fn)])
    x = jnp.ones((2, 4), jnp.float32)
    qwix.quantize_model(Calling(), int8).apply({}, x)
    pulled[-1](x)
    within.append(True)
    qwix.quantize_model(Taking(), fp8).apply({}, x)
    assert seen == [("reverse", jnp.int8), (None, None), ("reverse", jnp.int8), ("leaf", jnp.int8)]


@pytest.mark.parametrize("split", [False, pytest.param(True, marks=pytest.mark.mesh(devices=2))],
                         ids=["whole", "features split"])
def test_a_hyper_connection_sites_mixes_an_int8_rule_owns_take_the_providers_derivative(split):
    """A hyper-connection site's mixes (`hyper_connections.stream_mixes`) where an int8 Qwix rule selects the
    site (`quantize_with`): the provider owns the product, so the streams' and `fn`'s gradients are its own
    derivative of the formula as written (the product through its rule at the site), exactly, never a stated
    reverse's product of the float `fn` its forward never read; and the rule's derivative is not the float
    formula's, so the gradients tell the two apart. Streams whose features an Explicit tensor axis splits
    (`P(None, None, None, 'tensor')`) take the same streams' gradient, the provider's formula run on each
    token's whole rows as the site's own reverse is (`norm_swiglu._per_shard`)."""
    qwix = pytest.importorskip("qwix")
    from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec

    from dew.nn.hyper_connections import stream_mixes
    from dew.nn.precision import rms_of_total

    hc, width, eps = 4, 8, 1e-5
    mixes = (2 + hc) * hc

    class Mixes(nn.Module):
        written: bool

        @nn.compact
        def __call__(self, streams):
            fn = self.param("fn", nn.initializers.normal(0.02), (mixes, hc * width), jnp.float32)
            if not self.written:
                return stream_mixes(streams, fn, eps)
            flat = streams.reshape(*streams.shape[:-2], -1).astype(jnp.float32)
            total = jnp.sum(jnp.square(flat), axis=-1, keepdims=True)
            return jnp.matmul(flat, fn.T) * rms_of_total(total, flat.shape[-1], eps)[1]

    class Site(nn.Module):
        written: bool

        @nn.compact
        def __call__(self, streams):
            return Mixes(self.written, name="attn_hc")(streams)

    streams = jax.random.normal(jax.random.key(0), (2, 3, hc, width), jnp.bfloat16)
    cotangent = jax.random.normal(jax.random.key(1), (2, 3, mixes), jnp.float32)
    variables = Site(written=True).init(jax.random.key(2), streams)
    rule = qwix.QtRule(module_path=".*attn_hc", weight_qtype=jnp.int8, act_qtype=jnp.int8)

    def gradients(model, streams):
        def loss(variables, streams):
            return jnp.sum(model.apply(variables, streams) * cotangent)

        return jax.jit(jax.grad(loss, argnums=(0, 1)))(variables, streams)

    placed = streams
    if split:
        mesh = Mesh(np.asarray(jax.devices()[:2]), ("tensor",), axis_types=(AxisType.Explicit,))
        placed = jax.device_put(streams, NamedSharding(mesh, PartitionSpec(None, None, None, "tensor")))
    site = gradients(quantize_with(Site(written=False), qwix.QtProvider([rule])), placed)
    formula = gradients(quantize_with(Site(written=True), qwix.QtProvider([rule])), streams)
    np.testing.assert_array_equal(np.asarray(site[1], np.float32), np.asarray(formula[1], np.float32))
    if not split:
        # `fn`'s gradient sums every token's term, in another order where the features lie split.
        (got,), (want,) = jax.tree.leaves(site[0]), jax.tree.leaves(formula[0])
        np.testing.assert_array_equal(got, want)
    unquantized = gradients(Site(written=True), streams)
    assert not np.array_equal(np.asarray(site[1], np.float32), np.asarray(unquantized[1], np.float32))
