"""The fused gated MLP (`dew.nn.gated_mlp`): its products on the GEMM template's rules for a formed operand
interpreted as a GPU on a CPU (its training step compiled within resources and under remat:
tests/test_gemm_formed.py), and its selector's call site in `GatedMLP`."""


import dataclasses
import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import COMPILES_ON_CPU, generations, lowers, runs as on_generation
from reference_error import assert_as_exact, with_gradients
from test_gemm_formed import FEATURES, HIDDEN, _draw

from dew.nn import activations
from dew.nn.gated_mlp import fused_products, wide_products
from dew.nn.kernels import fused_gemm, generation, selection

SEEDS = 8


def _apart(activation, limit, *, truth: bool = False):
    """The gated MLP's three products apart, as `GatedMLP` runs them: each projection one dot rounded once,
    the gated product's rounded arithmetic (`activations.gated_product`, clamped by `limit`), the down
    projection; as `truth`, in float64 with nothing rounded."""
    product = activations.gated_product(activation, implementation="xla")

    def run(x, gate, up, down):
        if truth:
            x, gate, up, down = (each.astype(jnp.float64) for each in (x, gate, up, down))
        g, u = activations.swiglu_clamped(x @ gate, x @ up, limit)
        hidden = product(g, u)
        return hidden @ down

    return run


def test_a_gated_mlps_case_runs_at_the_dtype_its_products_run_and_its_price_routes_it(monkeypatch):
    """Price the actual product dtype and retained outputs. The H100 layer fuses biased or not, the biased
    one priced with its biases' epilogue (its own price, row 16969), the unbiased one priced once however
    often it is weighed, and ordinary Blackwell training fuse. An explicit separate route keeps them
    apart."""
    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.nn.gated_mlp import _paired_price, gated_case
    from dew.nn.mlp import GatedMLP
    from dew.nn.residuals import recomputing
    from tools.timing_cases import DENSE, TOKENS

    x = jnp.zeros((2, 64, FEATURES), jnp.bfloat16)
    for dtype, runs in ((None, jnp.float32), (jnp.bfloat16, jnp.bfloat16)):
        layer = GatedMLP(hidden_features=HIDDEN, out_features=FEATURES, dtype=dtype)
        bound = layer.bind(layer.init(jax.random.key(0), x.astype(jnp.float32)))
        assert gated_case(x, (bound.gate_proj, bound.up_proj, bound.down_proj), "swiglu").dtype == runs, dtype

    def routes_of(layer, rows=x, *, choice=None, **named):
        params = jax.eval_shape(layer.init, jax.random.key(0), rows)
        with generation.assumed("sm90"), generation.chosen(**named), generation.routes() as routes:
            jax.eval_shape(layer.apply, params, rows)
        return sorted((route.choice, route.kernel) for route in routes if (route.choice == "gated_mlp") == (
            choice == "gated_mlp"))

    plain = GatedMLP(hidden_features=HIDDEN, out_features=FEATURES, dtype=jnp.bfloat16)
    assert routes_of(plain, gated_mlp="apart") == routes_of(plain.clone(gate_multiplier=0.5))
    hidden, depth = DENSE["qwen3.5-4b down"]
    step = GatedMLP(hidden_features=hidden, out_features=depth, dtype=jnp.bfloat16)
    rows = jax.ShapeDtypeStruct((TOKENS, depth), jnp.bfloat16)
    _paired_price.cache_clear()
    with jax.default_matmul_precision("default"):
        routed = [routes_of(layer, rows, choice="gated_mlp")
                  for layer in (step, step, step.clone(use_bias=True))]
    assert routed == [[("gated_mlp", "fused")]] * 3, routed
    assert _paired_price.cache_info().misses == 2
    with jax.default_matmul_precision("highest"):
        routes_of(step, rows, choice="gated_mlp")
    assert _paired_price.cache_info().misses == 3
    # On Hopper a plain recompute context retains no product, even with a
    # slightly faster walk. A decoder that saves the down input can emit it.
    walks = itertools.count()
    with (monkeypatch.context() as patched, jax.default_matmul_precision("default"), recomputing(())):
        patched.setattr(fused_gemm, "launch_seconds", lambda *_, **__: 1.0 - 1e-9 * next(walks))
        assert routes_of(step, rows, choice="gated_mlp") == [("gated_mlp", "apart")]
    # Blackwell can store the rounded gate and up beside their activation. A
    # policy naming neither must still expose both projection names to outer remat.
    big = GatedMLP(hidden_features=20480, out_features=6656, activation="swiglu", dtype=jnp.bfloat16)
    for tokens, route in ((4096, "apart"), (32768, "fused")):
        inputs = jax.ShapeDtypeStruct((tokens, 6656), jnp.bfloat16)
        variables = jax.eval_shape(big.init, jax.random.key(0), inputs)
        with (generation.assumed("sm103"), jax.default_matmul_precision("default"),
              recomputing(()), generation.routes() as selected):
            jax.eval_shape(big.apply, variables, inputs)
        assert [r.kernel for r in selected if r.choice == "gated_mlp"] == [route]
        assert any(r.choice == "swiglu" for r in selected) == (route == "apart")
    with (generation.assumed("sm103"), recomputing(()), generation.chosen(swiglu="xla"),
          jax.default_matmul_precision("default"), generation.routes() as selected):
        jax.eval_shape(big.apply, variables, inputs)
        assert [r.kernel for r in selected if r.choice == "swiglu"] == ["xla"]
        for choice in ("fused", "wide"):
            with generation.chosen(gated_mlp=choice), pytest.raises(selection.KernelRefused) as conflict:
                jax.eval_shape(big.apply, variables, inputs)
            assert conflict.value.choice == "gated_mlp"
    decoder = CausalTransformer(vocab_size=64, num_layers=1, emb_features=depth, mlp_features=hidden,
                                num_heads=16, head_dim=128, max_seq_len=128, dtype=jnp.bfloat16)
    block, = decoder.counted_blocks()
    batch = rows.update(shape=(TOKENS // 128, 128, depth))
    params = jax.eval_shape(block.init, jax.random.key(0), batch)
    with generation.assumed("sm103"), jax.default_matmul_precision("default"), generation.routes() as routes:
        jax.eval_shape(lambda p, x: block.apply(p, x, train=True), params, batch)
    assert [r.kernel for r in routes if r.choice == "gated_mlp"] == ["fused"]


@COMPILES_ON_CPU
def test_a_scanned_block_saves_the_output_projection_with_its_rms_statistic():
    from kernel_compile import lowered_for

    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.nn.backbones.decoder_block import REMAT_POLICIES
    from dew.nn.kernels.lowered import kernel_launches

    depth, tokens, layers = 12352, 4096, 2
    model = CausalTransformer(vocab_size=1024, num_layers=layers, emb_features=depth, mlp_features=4096,
                              num_heads=16, num_kv_heads=4, head_dim=128, max_seq_len=tokens,
                              dtype=jnp.bfloat16, sandwich_norms=True, remat=REMAT_POLICIES["save_out_proj"])
    ids = jax.ShapeDtypeStruct((1, tokens), jnp.int32)

    def loss(params, x):
        return jnp.asarray(model.apply(params, x, train=True, method=model.hidden_states), jnp.float32).sum()

    with generation.chosen(layer_scan="scanned"), jax.default_matmul_precision("tensorfloat32"):
        params = jax.eval_shape(model.init, jax.random.key(0), ids)
        lowered = lowered_for(jax.value_and_grad(loss), (params, ids), "sm103")
    products = kernel_launches(lowered)

    def projections(width):
        return sum(count for call, count in products if ((1, width, depth), "bf16") in call.signature[0]
                   and ((depth // fused_gemm.SUMMED.divisor, tokens), "f32") in call.signature[1])

    assert projections(2048) == layers
    assert projections(4096) == 2 * layers


@COMPILES_ON_CPU
@pytest.mark.parametrize(("depth", "emitted", "bias"), [(2048, 0, False), (6656, 0, False),
                                                         (12352, 2, False), (12352, 2, True)])
def test_sandwich_rms_statistics_are_stored_by_both_output_projections(depth, emitted, bias):
    from flax import linen as nn
    from kernel_compile import lowered_for

    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.nn.kernels.lowered import kernel_launches
    from dew.nn.mlp import GatedMLP
    from dew.telemetry import hlo

    hidden, tokens = 4096, 4096
    model = CausalTransformer(vocab_size=1024, num_layers=1, emb_features=depth, mlp_features=hidden,
                              num_heads=16, num_kv_heads=4, head_dim=128, max_seq_len=tokens,
                              dtype=jnp.bfloat16, sandwich_norms=True, o_proj_bias=bias, mlp_bias=bias)
    block, = model.counted_blocks()
    x = jax.ShapeDtypeStruct((1, tokens, depth), jnp.bfloat16)
    params = jax.eval_shape(block.init, jax.random.key(0), x)

    def train(params, x, dy):
        y, pull = jax.vjp(lambda p, rows: block.apply(p, rows, train=True), params, x)
        return y, pull(dy)

    with jax.default_matmul_precision("tensorfloat32"):
        lowered = lowered_for(train, (params, x, x), "sm103")
        compiled = lowered.compile()
    # The ordinary norms read each input once. For a wide masked row that
    # they must replay, both projections' partial sums reach the norm and
    # only the two pre-norms still reduce full residual rows.
    blocks = (depth // fused_gemm.SUMMED.divisor, tokens)
    module, = hlo.compiled_modules(compiled)
    partials = [op for op in hlo.instructions(module) if op.entry and op.opcode == "get-tuple-element"
                and tuple(op.proto.shape.dimensions) == blocks]
    assert len(partials) == emitted
    assert sum(count for call, count in kernel_launches(lowered)
               if ((tokens, depth), "bf16") in call.signature[0]
               and ((tokens,), "f32") in call.signature[1]) == 4 - emitted

    # A custom projection owns its call even when the following norm can
    # consume statistics. Its implementation need not expose Dense fields.
    def wrapped(width, *, name, **kwargs):
        return nn.Sequential([nn.Dense(width), jnp.negative], name=name)

    layer = GatedMLP(hidden_features=16, out_features=8, activation=jax.nn.relu, linear=wrapped)
    values = jnp.arange(24, dtype=jnp.float32).reshape(3, 8)
    variables = layer.init(jax.random.key(5), values)
    np.testing.assert_array_equal(layer.apply(variables, values, _squares=_read_for(values)),
                                  layer.apply(variables, values))


def _read_for(x, **options):
    from dew.nn.norms import RMSNorm

    norm = RMSNorm(**options)
    return norm.apply({"params": {"scale": jnp.ones(x.shape[-1], jnp.float32)}}, x, method=norm.square_read)


@pytest.mark.parametrize(("implementation", "depth", "choices", "expected"), [
    ("auto", 12352, {"gemm_epilogue": "xla"}, False),
    ("pallas", 12352, {}, True),
    ("xla", 12352, {"gemm_epilogue": "fused"}, False),
    ("rime", 2048, {"gemm_epilogue": "fused"}, False),
    ("auto", 2048, {"gemm_epilogue": "fused"}, True),
    ("auto", 2048, {"gemm_epilogue": "fused", "grouped_matmul": "xla"}, False),
])
def test_sandwich_statistics_respect_both_the_epilogue_and_the_norm_choice(
        implementation, depth, choices, expected):
    from dew.nn.kernels.projections import squared_product
    from dew.nn.norms import Squared

    rows = jax.ShapeDtypeStruct((4096, 2048), jnp.bfloat16)

    def project(x, matrix, residual):
        request = _read_for(residual, implementation=implementation)
        if request is None:
            return None
        return squared_product(x, matrix, None, request, precision=None)

    matrix = jax.ShapeDtypeStruct((rows.shape[1], depth), rows.dtype)
    residual = rows.update(shape=(rows.shape[0], depth))
    with (generation.assumed("sm103"), jax.default_matmul_precision("tensorfloat32"),
          generation.chosen(**choices)):
        result = jax.eval_shape(project, rows, matrix, residual)
    assert isinstance(result, Squared) == expected


def test_priced_sandwich_norm_uses_the_layers_weight_cast_and_epsilon():
    from jax.core import eval_jaxpr

    from dew._rime import facts as cost
    from dew.nn.norms import rms_normalized

    x = (jnp.arange(4 * 128, dtype=jnp.float32).reshape(4, 128) % 11 - 5).astype(jnp.bfloat16)
    scale = jnp.linspace(-0.7, 0.7, x.shape[1], dtype=jnp.float32)
    with generation.assumed("sm103"):
        norm = _read_for(x, scale_offset=True, scale_after_cast=True, epsilon=0.125)
        source = jax.ShapeDtypeStruct(x.shape, x.dtype)
        ordinary, projected = fused_gemm._rms_passes(source, generation.gpu_target(), norm)

    def quoted(weight):
        total = jnp.square(x.astype(jnp.float32)).sum(-1, keepdims=True)
        return eval_jaxpr(projected, (), x, total, weight)[0]

    def actual(weight):
        return rms_normalized(x, weight, 0.125, x.dtype, scale_offset=True, scale_after_cast=True,
                              fp32_statistics=True, implementation="xla")

    expected = with_gradients(actual)(scale, x)
    traffic = cost.stored(*(v.aval for v in (*projected.invars, *projected.outvars)))
    assert traffic == 2 * x.nbytes + scale.nbytes + 2 * x.shape[0] * 4
    np.testing.assert_array_equal(eval_jaxpr(ordinary, (), x, scale)[0], expected[0])
    for value, reference in zip(with_gradients(quoted)(scale, x), expected, strict=True):
        np.testing.assert_array_equal(value, reference)


@pytest.mark.parametrize("products", [fused_products, wide_products], ids=["paired", "wide"])
def test_the_gated_mlp_retains_the_named_down_input(products):
    from jax._src.ad_checkpoint import saved_residuals
    from jax.core import ShapedArray

    from dew.nn.residuals import Residual, recomputing

    rows, gate, up, down, _ = _draw(0)
    name = Residual.GATED_PRODUCT

    def block(x, gate, up, down):
        with recomputing((), retained=(name,)):
            return products(x, (gate, up, down), "swiglu")

    with generation.chosen(grouped_matmul="xla"):
        pinned = jax.checkpoint(block, policy=jax.checkpoint_policies.save_only_these_names(name))
        kept = saved_residuals(pinned, rows, gate, up, down)
    shapes = [aval.shape for aval, source in kept if isinstance(aval, ShapedArray) and str(name) in source]
    assert shapes == [(rows.shape[0], gate.shape[-1])]


@pytest.mark.parametrize("decoder_scope", [False, True], ids=["plain", "decoder-without-local-remat"])
def test_a_down_only_pull_keeps_named_projections_under_a_plain_checkpoint(decoder_scope):
    from jax._src.ad_checkpoint import saved_residuals
    from jax.core import ShapedArray

    from dew.nn.residuals import recomputing

    rows, gate, up, down, _ = _draw(0)
    names = ("first_projection", "second_projection", "output_projection")

    def block(rows, gate, up, down):
        frozen = tuple(map(jax.lax.stop_gradient, (rows, gate, up)))
        with recomputing(() if decoder_scope else None):
            return fused_products(frozen[0], (*frozen[1:], down), "swiglu", names=names)

    pinned = jax.checkpoint(block, policy=jax.checkpoint_policies.save_only_these_names(*names[:2]))
    with generation.chosen(grouped_matmul="xla"):
        kept = saved_residuals(pinned, rows, gate, up, down)
    for label in names[:2]:
        assert any(label in source and isinstance(aval, ShapedArray)
                   and aval.shape == (rows.shape[0], gate.shape[-1]) for aval, source in kept)


def _minimal_remat():
    """`minimal` remat's checkpoint policy, the residuals recomputed inside it and those it keeps."""
    from dew.nn.backbones.decoder_block import REMAT_POLICIES, recomputed_inside

    policy = REMAT_POLICIES["minimal"]
    return policy, recomputed_inside(policy), (*policy.save, *policy.offload)


def _wide_rematted(rows, gate, up, down):
    """`wide_products` under `minimal` remat through its `jax.checkpoint` boundary, as a decoder runs it."""
    from dew.nn.residuals import recomputing

    policy, recomp, retained = _minimal_remat()

    def block(r, g, u, d):
        with recomputing(recomp, retained=retained):
            return wide_products(r, (g, u, d), "swiglu")
    return jax.checkpoint(block, policy=policy.checkpoint_policy())(rows, gate, up, down)


def _hvp(fn, *, wide: bool = False):
    """`fn`'s forward-over-reverse along a tangent of its rows, in float64 where `wide`."""
    def run(r, g, u, d, tangent):
        if wide:
            r, g, u, d, tangent = (each.astype(jnp.float64) for each in (r, g, u, d, tangent))

        def loss(x):
            acc = jnp.float64 if wide else jnp.float32
            return jnp.sum(fn(x, g, u, d).astype(acc) * tangent.astype(acc))

        return jax.jvp(jax.grad(loss), (r,), (tangent,))
    return run


def _held_to_check_1(fn, label: str) -> None:
    """`fn`'s value, first-order gradients and forward-over-reverse held to check 1 against the gated MLP
    apart, float64 the truth."""
    apart, truth = (with_gradients(_apart("swiglu", None, truth=t)) for t in (False, True))
    assert_as_exact(with_gradients(fn), jax.jit(apart), _draw, label, seeds=SEEDS, truth_fn=truth)
    assert_as_exact(_hvp(fn), jax.jit(_hvp(_apart("swiglu", None))), _draw, f"{label} hvp", seeds=SEEDS,
                    truth_fn=_hvp(_apart("swiglu", None, truth=True), wide=True))


def _biased_draw(stored, *, up: bool = True):
    """`_draw`'s rows, kernels and cotangent with each projection's bias (gate, up, down) beside them, stored
    in `stored` (one dtype, or each projection's), the up projection's None unless `up`."""
    dtypes = (stored,) * 3 if isinstance(stored, str) else stored

    def draw(seed):
        rows, gate, up_kernel, down, cotangent = _draw(seed)
        rng = np.random.default_rng([seed, 1])
        biases = [jnp.asarray(rng.normal(size=(width,)) / 2, dtype)
                  for width, dtype in zip((HIDDEN, HIDDEN, FEATURES), dtypes, strict=True)]
        return rows, gate, up_kernel, down, biases[0], biases[1] if up else None, biases[2], cotangent

    return draw


def _biased_apart(*, truth: bool = False):
    """The biased gated MLP's three products apart, as `GatedMLP`'s projections run them: each a bf16 product
    with its bias, rounded once with it where it is stored at fp32 (`dense._rounds_once`), else added to the
    rounded product in bf16, as flax adds it; as `truth`, in float64 with nothing rounded. A bias of None is
    none."""
    product = activations.gated_product("swiglu", implementation="xla")

    def projected(x, kernel, bias):
        if bias is None:
            return x @ kernel
        if truth:
            return x @ kernel + bias
        if bias.dtype == jnp.float32:
            return (jnp.dot(x, kernel, preferred_element_type=jnp.float32) + bias).astype(x.dtype)
        return x @ kernel + bias.astype(x.dtype)

    def run(x, gate, up, down, gate_bias, up_bias, down_bias):
        if truth:
            x, gate, up, down, gate_bias, up_bias, down_bias = (
                None if each is None else each.astype(jnp.float64)
                for each in (x, gate, up, down, gate_bias, up_bias, down_bias))
        return projected(product(projected(x, gate, gate_bias), projected(x, up, up_bias)), down, down_bias)

    return run


def _epilogues(biases, dtype):
    """Each bias of `biases` as its projection's epilogue adds it (`projections.bias_epilogue`): rounded
    once with the product where stored at fp32, else added past it; None, none."""
    from dew.nn.kernels.projections import bias_epilogue

    return tuple(None if bias is None else bias_epilogue(bias, bias.shape[-1], dtype,
                                                         rounded_once=bias.dtype == jnp.float32)
                 for bias in biases)


def _biased_held_to_check_1(fn, stored, label: str, *, up: bool = True) -> None:
    """`fn`'s value and every first-order gradient, each bias's among them, held to check 1 against the
    biased gated MLP apart (`_biased_apart`), float64 the truth."""
    apart, truth = (with_gradients(_biased_apart(truth=t)) for t in (False, True))
    assert_as_exact(with_gradients(fn), jax.jit(apart), _biased_draw(stored, up=up), label, seeds=SEEDS,
                    truth_fn=truth)


def _biased_policy(form: str) -> tuple:
    """The remat policy each paired form runs under (`gated_mlp._paired_form`), as `recomputing` takes it:
    none installed, the pair and its gated product rounded in its epilogue ('rounded'); an empty one, an
    ordinary SwiGLU's plain pair ('plain'); one retaining the gated product, which a biased pair rounds."""
    from dew.nn.residuals import Residual

    return {"rounded": (None, ()), "plain": ((), ()), "retained": ((), (Residual.GATED_PRODUCT,))}[form]


@pytest.mark.parametrize(("generation_name", "form", "stored"), [
    pytest.param("sm90", "rounded", "float32", marks=on_generation("sm90")),
    pytest.param("sm90", "plain", "float32", marks=on_generation("sm90")),
    pytest.param("sm100", "plain", "bfloat16", marks=on_generation("sm100")),
    pytest.param("sm103", "retained", "float32", marks=on_generation("sm103"))])
def test_a_biased_paired_mlp_adds_each_bias_in_its_epilogue_and_holds_check_1(generation_name, form, stored):
    """Row 16679: each projection's bias added in its product's epilogue (`fused_products`' `biases`: the
    gate's and up's in the paired product's, the down's in its own) in the epilogue form its remat policy
    takes (`_biased_policy`), on each generation's template launches: its value and every first-order
    gradient, each bias's too, hold check 1 against the projections apart, an fp32-stored bias rounded once
    with its product, a bf16 one added past it."""
    from dew.nn.residuals import recomputing

    recomputed, retained = _biased_policy(form)

    def biased(r, g, u, d, gate_bias, up_bias, down_bias):
        with recomputing(recomputed, retained=retained):
            return fused_products(r, (g, u, d), "swiglu", interpret_on_cpu=True,
                                  biases=_epilogues((gate_bias, up_bias, down_bias), r.dtype))

    with (generation.assumed(generation_name), generation.chosen(grouped_matmul="mosaic"),
          generation.routes() as routes):
        _biased_held_to_check_1(biased, stored, f"biased {form} paired swiglu mosaic on {generation_name}")
    assert {route.kernel for route in routes if route.choice == "grouped_matmul"} == {"mosaic"}


def test_wide_mlp_under_minimal_remat_through_xla_holds_check_1_as_one_program_on_every_generation():
    """Under `minimal` remat with XLA's products the wide form is one program on sm80, sm90 and sm100, so it
    holds check 1 once for all three."""
    from jax.extend.core import ClosedJaxpr

    from dew.algebra.terms import jaxpr_digest
    from dew.nn.programs import equations

    def constants(closed: ClosedJaxpr) -> list[tuple]:
        """Every constant `closed` and the programs it calls capture, by value: what lowering hoists into
        the executable's arguments rather than writes out."""
        held = list(closed.consts)
        for equation in equations(closed.jaxpr):
            for value in equation.params.values():
                held += [const for each in (value if isinstance(value, (tuple, list)) else (value,))
                         if isinstance(each, ClosedJaxpr) for const in each.consts]
        return [(str(array.dtype), array.shape, array.tobytes()) for array in map(np.asarray, held)]

    drawn = _draw(0)
    programs = {}
    for name in ("sm80", "sm90", "sm100"):
        # Each program's structure (its equations, parameters and nested programs, `jaxpr_digest`'s digest,
        # which names each trace's own callables by place alone) and the constants it captures by value.
        with generation.assumed(name), generation.chosen(grouped_matmul="xla"):
            programs[name] = [(jaxpr_digest(closed)[0], constants(closed)) for closed in (
                jax.make_jaxpr(fn)(*drawn) for fn in (with_gradients(_wide_rematted), _hvp(_wide_rematted)))]
    assert programs["sm90"] == programs["sm80"] == programs["sm100"]
    with generation.assumed("sm90"), generation.chosen(grouped_matmul="xla"):
        _held_to_check_1(_wide_rematted, "wide swiglu minimal remat checkpoint")


@pytest.mark.parametrize("generation_name", generations("sm90", "sm100", "sm103"))
def test_the_retained_paired_mlp_holds_check_1_on_each_generations_template(generation_name):
    """The paired gate and up product with its retained SwiGLU epilogue (`fused_products` with the gated
    product retained: a decoder's training under no checkpoint, which keeps it), on each generation's
    template launches, holds check 1 on its value, every first-order gradient and forward-over-reverse."""
    from dew.nn.residuals import Residual, recomputing

    def retained(r, g, u, d):
        with recomputing((), retained=(Residual.GATED_PRODUCT,)):
            return fused_products(r, (g, u, d), "swiglu", interpret_on_cpu=True)

    with (generation.assumed(generation_name), generation.chosen(grouped_matmul="mosaic"),
          generation.routes() as routes):
        _held_to_check_1(retained, f"retained paired swiglu mosaic on {generation_name}")
    assert {route.kernel for route in routes if route.choice == "grouped_matmul"} == {"mosaic"}


@pytest.mark.parametrize("generation_name", generations("sm80", "sm90", "sm100"))
def test_wide_mlp_under_minimal_remat_holds_check_1_and_saves_wide_residual_only(generation_name):
    """Under `minimal` remat (saving gate/up while recomputing `Residual.GATED_PRODUCT`), `wide_products`
    on each generation's template launches holds check 1 on value, all first-order gradients and
    forward-over-reverse, its checkpoint saving only the wide `[rows, 2 * hidden]` residual."""
    from jax._src.ad_checkpoint import saved_residuals
    from jax.core import ShapedArray

    from dew.nn.residuals import recomputing

    _, recomp, retained = _minimal_remat()
    rows, gate, up, down, _ = _draw(0)
    with generation.assumed(generation_name), generation.chosen(grouped_matmul="mosaic"):
        kept = saved_residuals(_wide_rematted, rows, gate, up, down)
    shapes = {aval.shape for aval, _ in kept if isinstance(aval, ShapedArray)}
    assert (rows.shape[0], 2 * gate.shape[-1]) in shapes
    assert (rows.shape[0], gate.shape[-1]) not in shapes

    def minimal_wide(r, g, u, d):
        with recomputing(recomp, retained=retained):
            return wide_products(r, (g, u, d), "swiglu", interpret_on_cpu=True)

    with (generation.assumed(generation_name), generation.chosen(grouped_matmul="mosaic"),
          generation.routes() as routes):
        _held_to_check_1(minimal_wide, f"wide swiglu minimal remat mosaic on {generation_name}")
    assert {route.kernel for route in routes if route.choice == "grouped_matmul"} == {"mosaic"}


@pytest.mark.parametrize(("generation_name", "form", "stored", "up"), [
    pytest.param("sm80", "packed", "float32", True, marks=on_generation("sm80")),
    pytest.param("sm90", "saved", "bfloat16", True, marks=on_generation("sm90")),
    pytest.param("sm90", "saved", "float32", False, marks=on_generation("sm90")),
    pytest.param("sm90", "saved", ("float32", "bfloat16", "float32"), True, marks=on_generation("sm90"),
                 id="sm90-saved-mixed-True"),
    pytest.param("sm100", "recomputed", "float32", True, marks=on_generation("sm100"))])
def test_a_biased_wide_mlp_adds_its_interleaved_biases_in_its_epilogue_and_holds_check_1(
        generation_name, form, stored, up):
    """Row 16679: the gate's and up's biases interleaved as the wide matrix's columns are, added in the wide
    product's epilogue before its rounding (`wide.Gated`'s `added`; an up projection taking none adds -0.0,
    which leaves every value as it is; a gate's fp32 bias rounded once with its product and an up's bf16 one
    added past its rounding each in turn, `mixed`), the down's in its own, under each form the wide MLP
    takes: an Ampere GPU's packed pullback (`_wide_packed_rule`, an empty remat policy), a saved product
    returned to the down product's prologue (`_wide_minimal_rule`, no policy), and one a policy recomputes:
    its value and every first-order gradient, each bias's too, hold check 1 against the projections apart."""
    from dew.nn.residuals import Residual, recomputing

    recomputed = {"packed": (), "saved": None, "recomputed": (Residual.GATE_PROJ, Residual.UP_PROJ)}[form]

    def biased(r, g, u, d, gate_bias, up_bias, down_bias):
        with recomputing(recomputed):
            return wide_products(r, (g, u, d), "swiglu", interpret_on_cpu=True,
                                 biases=_epilogues((gate_bias, up_bias, down_bias), r.dtype))

    with (generation.assumed(generation_name), generation.chosen(grouped_matmul="mosaic", swiglu="xla"),
          generation.routes() as routes):
        _biased_held_to_check_1(biased, stored, f"biased {form} wide swiglu mosaic on {generation_name}",
                                up=up)
    # Every product the call names the template for runs it, the packed pullback's down product among them
    # (row 16968: an A100's ran on XLA).
    assert {route.kernel for route in routes if route.choice == "grouped_matmul"} == {"mosaic"}, routes


def test_the_fused_mlps_own_template_naming_keeps_a_kernels_price_portable():
    """The fused MLP names the template for its own launches where the call names none
    (`gated_mlp._template_backend`), marking the naming its own so a caller's named kernel stays the caller's
    (row 16968); the mark keys the trace alone, so a kernel priced within keeps its portable context
    (`options.price_context`), its identity and lowering shared with the same kernel's outside."""
    from dew.nn import gated_mlp
    from dew.nn.kernels import options

    with gated_mlp._template_backend():
        assert gated_mlp._callers_products() is None
        assert options.price_context() is not None


def test_a_wide_mlp_takes_a_gate_and_up_whose_biases_round_differently():
    """Row 16679: a bf16 GatedMLP of plain projections (`dense._rounds_once`: no `dot_general` of their own)
    whose gate's bias is stored at fp32 (rounded once with its product) and whose up's in bf16 (added past
    its rounding) runs the wide form where it is named: its one epilogue adds the two in turn
    (`gated_mlp._wide_bias`), no requirement handing it on."""
    from dew.nn.dense import Dense
    from dew.nn.mlp import GatedMLP
    from dew.nn.residuals import recomputing

    layer = GatedMLP(hidden_features=256, out_features=128, activation="swiglu", dtype=jnp.bfloat16,
                     use_bias=True, linear=Dense)
    rows = jax.ShapeDtypeStruct((64, 128), jnp.bfloat16)

    def narrowed(path, leaf):
        # The up projection's bias, however its leaf is boxed.
        named = {getattr(key, "key", None) for key in path}
        return leaf.update(dtype=jnp.bfloat16) if {"up_proj", "bias"} <= named else leaf

    params = jax.tree_util.tree_map_with_path(narrowed, jax.eval_shape(layer.init, jax.random.key(0), rows))
    assert sorted(str(leaf.dtype) for leaf in jax.tree.leaves(params)).count("bfloat16") == 1, params
    with (generation.assumed(generation.gpu_target("sm80")), generation.chosen(gated_mlp="wide"),
          recomputing(()), generation.routes() as routes):
        jax.eval_shape(layer.apply, params, rows)
    assert [route.kernel for route in routes if route.choice == "gated_mlp"] == ["wide"], routes


def test_a_wide_mlps_training_multiplies_its_16_bit_operands_in_16_bits():
    """Row 1958: every product of the wide form's sm80 reverse takes 16-bit operands."""
    from dew.nn.mlp import GatedMLP
    from dew.nn.programs import equations
    from dew.nn.residuals import recomputing

    layer = GatedMLP(hidden_features=256, out_features=128, activation="swiglu", dtype=jnp.bfloat16)
    rows = jnp.ones((64, 128), jnp.bfloat16)
    params = jax.eval_shape(layer.init, jax.random.key(0), rows)

    def train(params, rows):
        y, pull = jax.vjp(layer.apply, params, rows)
        return pull(y)

    with (generation.assumed(generation.gpu_target("sm80")), generation.chosen(gated_mlp="wide"),
          recomputing(())):
        program = jax.make_jaxpr(train)(params, rows)
    products = [equation for equation in equations(program.jaxpr)
                if equation.primitive is jax.lax.dot_general_p]
    assert products
    for equation in products:
        assert all(atom.aval.dtype == jnp.bfloat16 for atom in equation.invars), equation


@COMPILES_ON_CPU
def test_hopper_production_fused_mlp_training_compiles_spill_free():
    """At Hopper Qwen3.5-4B width, the fused MLP's training kernels (its gated product retained, as a
    decoder's training under no checkpoint keeps it) compile with no register spill."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_mosaic_kernels, mosaic_failures

    from dew.nn.mlp import GatedMLP
    from dew.nn.residuals import Residual, recomputing
    from tools.timing_cases import DENSE, TOKENS

    hidden, depth = DENSE["qwen3.5-4b down"]
    layer = GatedMLP(hidden_features=hidden, out_features=depth, activation="swiglu", dtype=jnp.bfloat16)
    x = jax.ShapeDtypeStruct((TOKENS, depth), jnp.bfloat16)
    params = {"params": {f"{n}_proj": {"kernel": jax.ShapeDtypeStruct(s, jnp.bfloat16)}
                         for n, s in (("gate", (depth, hidden)), ("up", (depth, hidden)),
                                      ("down", (hidden, depth)))}}

    def retained_step(params, rows, dy):
        with recomputing((), retained=(Residual.GATED_PRODUCT,)):
            val, pull = jax.vjp(layer.apply, params, rows)
            return val, pull(dy)

    with generation.chosen(gated_mlp="fused", grouped_matmul="mosaic"):
        found = compile_mosaic_kernels(
            [KernelCase("sm90 fused 4b train", lambda: (retained_step, (params, x, x)))], "sm90")
    assert found and not mosaic_failures(found), "\n".join(mosaic_failures(found))


@lowers("sm90")
def test_keeps_tile_counts_grouped_waves_and_honors_legal_pins():
    """`_keeps_tile` counts per-group tiles on the Mosaic walk (refusing a tile drop that crosses a wave
    boundary across groups) and compares `taken()` configs so a shared legal pin keeps its epilogue."""
    from dew.nn.kernels import gemm, gemm_route, grouped_matmul, tuning
    from dew.nn.kernels.templates.gemm import tiling

    def add_epilogue(acc, side):
        return acc + side

    options = {"transpose_rhs": True, "interpret_on_cpu": False, "precision": None, "dense": False,
               "first": None, "gather": None}
    bf16 = jnp.dtype(jnp.bfloat16)
    lhs_g = jax.ShapeDtypeStruct((512, 128), bf16)
    rhs_g = jax.ShapeDtypeStruct((26, 512, 128), bf16)
    sizes_g = jax.ShapeDtypeStruct((26,), jnp.int32)
    side_g = jax.ShapeDtypeStruct((512, 512), bf16)
    wide_tile = tiling.Tiles(64, 256, 64, 4, 8, warpgroups=1, cluster=1, family="wgmma")
    narrow_tile = tiling.Tiles(64, 128, 64, 4, 8, warpgroups=1, cluster=1, family="wgmma")
    with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"):
        plain_call, plain_prod = gemm._gemm_call(
            lhs_g, rhs_g, sizes_g, None, (), (), None, (), (), (bf16,), several=False,
            transpose_rhs=True, interpret=False, precision=None, dense=False, paired=None, first=None,
            gather=None, scatter=None, summed_as=())
        hooked_call, hooked_prod = gemm._gemm_call(
            lhs_g, rhs_g, sizes_g, None, (), (), add_epilogue, (side_g,), (("rows", "columns"),),
            (bf16,), several=False, transpose_rhs=True, interpret=False, precision=None,
            dense=False, paired=None, first=None, gather=None, scatter=None, summed_as=())
        p_case = grouped_matmul.grouped_case(*plain_call, product=plain_prod, whole=True)
        h_case = grouped_matmul.grouped_case(*hooked_call, product=hooked_prod, whole=True)
        p_op, p_ba = p_case.call.bound[grouped_matmul.MOSAIC.name]
        h_op, h_ba = h_case.call.bound[grouped_matmul.MOSAIC.name]
        assert gemm_route._tile_waves(p_case, p_ba, wide_tile)[0] == 1
        assert gemm_route._tile_waves(h_case, h_ba, narrow_tile)[0] == 2
        with tuning.pinned({(p_op, p_op.keyed(p_ba).autotuning_cache_key): wide_tile,
                            (h_op, h_op.keyed(h_ba).autotuning_cache_key): narrow_tile}):
            assert not gemm_route._keeps_launch(
                lhs_g, rhs_g, sizes_g, add_epilogue, (side_g,), (bf16,), (), options)

        # On Qwen3.5-4B down dX, unpinned multi-side epilogue shrinks the tile and is refused, whereas a
        # shared legal pin accepted by both plain and hooked keeps the epilogue.
        dense_opts = {**options, "dense": True}
        lhs_d = jax.ShapeDtypeStruct((8192, 2560), bf16)
        rhs_d = jax.ShapeDtypeStruct((1, 9216, 2560), bf16)
        sizes_d = jax.ShapeDtypeStruct((1,), jnp.int32)
        gate_d = jax.ShapeDtypeStruct((8192, 9216), bf16)
        up_d = jax.ShapeDtypeStruct((8192, 9216), bf16)

        def pulled(acc, g, u):
            return acc * activations.silu(g) + u, acc * u

        assert not gemm_route._keeps_launch(
            lhs_d, rhs_d, sizes_d, pulled, (gate_d, up_d), (bf16, bf16), (), dense_opts)
        h_dense_call, h_dense_prod = gemm._gemm_call(
            lhs_d, rhs_d, sizes_d, None, (), (), pulled, (gate_d, up_d),
            (("rows", "columns"), ("rows", "columns")), (bf16, bf16), several=True,
            transpose_rhs=True, interpret=False, precision=None, dense=True, paired=None, first=None,
            gather=None, scatter=None, summed_as=())
        hd_case = grouped_matmul.grouped_case(*h_dense_call, product=h_dense_prod, whole=True)
        hd_op, hd_ba = hd_case.call.bound[grouped_matmul.MOSAIC.name]
        assert isinstance(hd_op, grouped_matmul.MosaicGmm)
        shared_tile = hd_op.derived(hd_ba, hd_case.call.target)
        assert shared_tile is not None
        with tuning.pinned({grouped_matmul.MosaicGmm: shared_tile}):
            assert gemm_route._keeps_launch(
                lhs_d, rhs_d, sizes_d, pulled, (gate_d, up_d), (bf16, bf16), (), dense_opts)


def _paired_launches(seen, target) -> set:
    """The derived seconds (`derived_seconds`) of each paired Mosaic GEMM launch `seen` holds, on `target`."""
    from dew.nn.kernels import grouped_matmul

    launched = set()
    for each in seen:
        op = each.op
        if isinstance(op, grouped_matmul.MosaicGmm) and each.arguments.arguments.get("paired") is not None:
            launched.add(op.derived_seconds(each.arguments, target))
    return launched


@lowers("sm90")
@pytest.mark.parametrize("use_bias", [False, True], ids=["unbiased", "biased"])
def test_a_dense_mlps_price_walks_the_paired_launch_a_policy_keeping_its_gated_product_runs(use_bias):
    """A dense bf16 SwiGLU MLP on an H100 under a remat policy that keeps its gated product (its pair's
    roundings kept as residuals, `_RetainedPair`; a biased pair's never kept, its biases added in its
    epilogue): the fused arm its price weighs (`paired_walks`) is a paired launch the fused MLP's training
    step runs there, at that launch's derived seconds, where the price walked the bare rounded epilogue, a
    launch the step never runs (row 16772), and the pair's epilogue without its biases' functions and sides
    (row 16969)."""
    from flax import linen as nn

    from dew.nn import gated_mlp
    from dew.nn.kernels import tuning
    from dew.nn.mlp import GatedMLP
    from dew.nn.residuals import Residual, recomputing

    layer = GatedMLP(hidden_features=512, out_features=2048, activation="swiglu", dtype=jnp.bfloat16,
                     use_bias=use_bias)
    x = jax.ShapeDtypeStruct((4096, 2048), jnp.bfloat16)
    params = jax.eval_shape(layer.init, jax.random.key(0), x)

    def walks(module, x):
        return gated_mlp.paired_walks(gated_mlp.gated_case(
            x, (module.gate_proj, module.up_proj, module.down_proj), "swiglu"))

    def step(params, x):
        return jax.grad(lambda params: jnp.sum(jnp.asarray(layer.apply(params, x), jnp.float32)))(params)

    with generation.assumed("sm90"), recomputing((), retained=(Residual.GATED_PRODUCT,)):
        priced = nn.apply(walks, layer)(params, x)
        with generation.chosen(gated_mlp="fused", grouped_matmul="mosaic"), tuning.seen() as seen:
            jax.eval_shape(step, params, x)
        launched = _paired_launches(seen, generation.gpu_target())
    assert priced is not None and priced[0] in launched, (priced, launched)


def _hookless(hook) -> bool:
    """Whether a launch's hook site holds no hook: none, or `hooks.NO_HOOK` (a prepared hook,
    `tuning.Prepared`, is one)."""
    return hook is None or getattr(hook, "fn", True) is None


@lowers("sm90")
@pytest.mark.parametrize("tokens_dtype", [jnp.bfloat16, jnp.float32])
def test_a_scaled_mixtures_price_walks_the_paired_launch_its_rows_run(tokens_dtype):
    """A mixture scaling its rows by their routes' weights (`moe.ExpertMLP(scale_inputs=True)`) on an H100:
    its selector prices the pair by the walks of the operands its paired launch reads (`moe._streamed`),
    bf16 tokens through the gather table and the prologue scaling the rows it gathers, f32 ones gathered and
    scaled ahead and read whole: each paired launch its trace runs is at the seconds the price walked for it
    (`paired_walks`' first, the fused pair's through its epilogue; its second the projections apart), where
    it walked the layer's tokens with their gather and no prologue either way (rows 16773, 16906)."""
    from dew.nn import gated_mlp, moe
    from dew.nn.kernels import grouped_matmul, tuning
    from dew.nn.kernels.templates.hooks import Hook, Side

    tokens, hidden, experts, expert, top, bf16 = 4096, 1024, 64, 256, 4, jnp.dtype(jnp.bfloat16)
    x = jax.ShapeDtypeStruct((tokens, hidden), tokens_dtype)
    weights = jax.ShapeDtypeStruct((tokens, top), jnp.float32)
    indices = jax.ShapeDtypeStruct((tokens, top), jnp.int32)
    module = moe.ExpertMLP(num_experts=experts, hidden_features=expert, out_features=hidden, dtype=bf16,
                           scale_inputs=True)
    params = jax.eval_shape(module.init, jax.random.key(0), x, weights, indices)
    streamed = jnp.dtype(tokens_dtype) == bf16
    rows = jax.ShapeDtypeStruct((tokens if streamed else tokens * top, hidden), bf16)
    gather = jax.ShapeDtypeStruct((tokens * top,), jnp.int32) if streamed else None
    prologue = (Hook(moe._scaled, (Side(jax.ShapeDtypeStruct((tokens * top,), bf16), ("rows",)),))
                if streamed else None)
    kernels = (jax.ShapeDtypeStruct((experts, hidden, expert), bf16),
               jax.ShapeDtypeStruct((experts, expert, hidden), bf16))
    with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"), tuning.seen() as launches:
        jax.eval_shape(lambda params, *operands: module.apply(params, *operands), params, x, weights, indices)
        walks = gated_mlp.paired_walks(gated_mlp.grouped_case(rows, kernels, None, ("swiglu", None),
                                                              gather=gather, prologue=prologue))
        target = generation.gpu_target()
    assert walks is not None and walks[1] is not None
    pairs = [each for each in launches if isinstance(each.op, grouped_matmul.MosaicGmm)
             and each.arguments.arguments.get("paired") is not None]
    assert pairs and {(each.arguments.arguments.get("gather") is None,
                       _hookless(each.arguments.arguments["hooks"].prologue)) for each in pairs} == {
        (gather is None, prologue is None)}, pairs
    # Each paired launch's seconds the walk of the form its call executes (the fused pair's).
    ran = set()
    for each in pairs:
        op = each.op
        assert isinstance(op, grouped_matmul.MosaicGmm)
        ran.add(op.derived_seconds(each.arguments, target))
    assert ran == {walks[0]}, (ran, walks)


@lowers("sm90")
def test_a_fused_expert_mlps_paired_launch_takes_the_tile_the_pair_apart_takes():
    """A fused expert MLP's paired gate and up launch (a 256-expert bank of 2048 to 512 experts over a step's
    top-8 routed tokens, on an H100) reads its three outputs out a chunk of columns at a time, so it takes the
    tile the pair apart takes: read out whole, a consumer's registers held 64 of apart's 128 columns, which
    gathered the rows twice as often and trained the fused chain slower than apart (row 16713)."""
    from dew.nn import moe
    from dew.nn.kernels import grouped_matmul, tuning
    from dew.nn.kernels.templates.gemm import tiling

    module = moe.ExpertMLP(num_experts=256, hidden_features=512, out_features=2048, dtype=jnp.bfloat16)
    shapes = (jax.ShapeDtypeStruct((24576, 2048), jnp.bfloat16),
              jax.ShapeDtypeStruct((24576, 8), jnp.float32), jax.ShapeDtypeStruct((24576, 8), jnp.int32))
    params = jax.eval_shape(module.init, jax.random.key(0), *shapes)

    def paired_columns(named: str) -> list[int]:
        with (generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic", gated_mlp=named),
              tuning.seen() as seen):
            jax.eval_shape(module.apply, params, *shapes)
        tiles = [each.config for each in seen if isinstance(each.op, grouped_matmul.MosaicGmm)
                 and each.arguments.arguments.get("paired") is not None]
        return [tile.block_n for tile in tiles if isinstance(tile, tiling.Tiles)]

    assert paired_columns("fused") == paired_columns("apart") == [128]


@pytest.mark.parametrize("generation_name", generations("sm80", "sm90"))
def test_a_fused_mlp_over_named_xla_products_hands_off_for_that_naming(generation_name):
    """A fused gated MLP asked for (`gated_mlp="fused"`) where the run names XLA for grouped products
    (`grouped_matmul="xla"`) hands off apart, its route's refusal that naming, the GEMM selector's own
    route carried through admission: neither the template's capability on the target, which the run never
    asked for, nor a preference the selector did not make (row 16749)."""
    from dew.nn import gated_mlp

    rows = jax.ShapeDtypeStruct((256, 128), jnp.bfloat16)
    gate = jax.ShapeDtypeStruct((4, 128, 256), jnp.bfloat16)
    down = jax.ShapeDtypeStruct((4, 256, 128), jnp.bfloat16)
    with (generation.assumed(generation_name), generation.chosen(gated_mlp="fused", grouped_matmul="xla"),
          generation.routes() as found):
        assert not gated_mlp.fuses_grouped(rows, (gate, down), None, ("swiglu", None))
    [route] = [route for route in found if route.choice == "gated_mlp"]
    assert (route.kernel, route.refusal.code) == ("apart", "named")


@on_generation("sm103")
def test_a_b300_stating_a_gather_fact_prices_its_expert_pairs_rows_by_their_gather4_instructions():
    """A die's gathered step costs its TMA four-row gathers at the die's measured gather fact
    (`Clocked.gather`, row 17069), never a share fitted to one timing: a 256-expert bank of 2048 to 512
    experts over a step's top-8 routed tokens on a B300 stating a slow gather (20 ns an instruction) runs
    apart, whose fused pair stages 64 columns a CTA and so gathers its rows once a column tile where each
    projection apart gathers them once at 512; stating a fast one (1 ps), it runs fused, as where it states
    none."""
    from dew.nn import gated_mlp
    from dew.nn.kernels import targets

    tokens = jax.ShapeDtypeStruct((24576, 2048), jnp.bfloat16)
    routed = jax.ShapeDtypeStruct((8 * 24576,), jnp.int32)
    experts = (jax.ShapeDtypeStruct((256, 2048, 512), jnp.bfloat16),
               jax.ShapeDtypeStruct((256, 512, 2048), jnp.bfloat16))
    counts = jax.ShapeDtypeStruct((256,), jnp.int32)
    b300 = targets.TARGETS["sm103"]

    def preferred(per_gather: float) -> list:
        clocks = dataclasses.replace(b300.clocks, gather=(0.0, per_gather))
        stated = b300.replace(clocked={**b300.clocked, b300.device_kind: clocks})
        assert stated.gather_latency == (0.0, per_gather)
        with generation.assumed(stated), generation.routes() as routes:
            gated_mlp.fuses_grouped(tokens, experts, None, ("swiglu", None), group_sizes=counts,
                                    gather=routed)
        return [route.preferred for route in routes if route.choice == "gated_mlp"]

    assert preferred(20e-9) == ["apart"]
    assert preferred(1e-12) == ["fused"]


@pytest.mark.parametrize("generation_name", generations("sm90", "sm103"))
def test_a_grouped_gated_expert_mlp_is_priced_fused_and_honors_named_and_handoff_gates(generation_name):
    """A grouped expert MLP (row 12847) is weighed by its price as its launches run it, its routed rows
    gathered and every expert's matrices read: a 256-expert bank of 2048 to 512 experts over a step's top-8
    routed tokens runs fused by default, its preference priced, never refused unweighed (row 16713). Named
    apart it runs apart; a fused piece the template refuses hands it off apart, under the template's row."""
    from dew.nn import gated_mlp

    swiglu = ("swiglu", None)
    tokens = jax.ShapeDtypeStruct((24576, 2048), jnp.bfloat16)
    routed = jax.ShapeDtypeStruct((8 * 24576,), jnp.int32)
    experts = (jax.ShapeDtypeStruct((256, 2048, 512), jnp.bfloat16),
               jax.ShapeDtypeStruct((256, 512, 2048), jnp.bfloat16))
    counts = jax.ShapeDtypeStruct((256,), jnp.int32)
    rows = jax.ShapeDtypeStruct((256, 128), jnp.bfloat16)
    gate = jax.ShapeDtypeStruct((4, 128, 256), jnp.bfloat16)
    down = jax.ShapeDtypeStruct((4, 256, 128), jnp.bfloat16)
    with generation.assumed(generation_name):
        with generation.routes() as default_routes:
            assert gated_mlp.fuses_grouped(tokens, experts, None, swiglu, group_sizes=counts, gather=routed)
        assert [(route.kernel, route.preferred) for route in default_routes
                if route.choice == "gated_mlp"] == [("fused", "fused")]
        with generation.chosen(gated_mlp="apart"):
            assert not gated_mlp.fuses_grouped(tokens, experts, None, swiglu, group_sizes=counts,
                                               gather=routed)
        with generation.chosen(gated_mlp="fused"):
            with generation.routes() as named_routes:
                assert gated_mlp.fuses_grouped(rows, (gate, down), None, swiglu)
            assert [route.kernel for route in named_routes if route.choice == "gated_mlp"] == ["fused"]
            assert not gated_mlp.fuses_grouped(rows, (gate, down), None, swiglu, paired=False)
            assert not gated_mlp.fuses_grouped(rows, (gate, down), None, swiglu, down_prologue=False)
            assert not gated_mlp.fuses_grouped(rows, (gate, down), None, None)
            assert not gated_mlp.fuses_grouped(rows, None, None, swiglu)
            assert not gated_mlp.fuses_grouped(rows, (gate, down), None, ("geglu_exact", None))
            assert not gated_mlp.fuses_grouped(rows, (gate, down), None, swiglu, whole=False)
            # The template's own refusal of a launch, under the GEMM row that tracks lifting it.
            split = gated_mlp.FUSED.refused(
                gated_mlp.grouped_case(rows, (gate, down), None, swiglu, whole=False))
            assert split.code != "launched" and split.row != generation.INHERENT
            with jax.enable_x64():
                wide_rows = jax.ShapeDtypeStruct((256, 128), jnp.float64)
                assert not gated_mlp.fuses_grouped(wide_rows, (gate, down), None, swiglu)
        # Named CUTLASS refuses paired epilogue / down prologue hooks and must hand off to `apart`.
        with generation.chosen(grouped_matmul="cutlass", gated_mlp="fused"):
            assert not gated_mlp.fuses_grouped(rows, (gate, down), None, swiglu)
        with generation.chosen(grouped_matmul="mosaic", gated_mlp="fused"):
            assert gated_mlp.fuses_grouped(rows, (gate, down), None, swiglu)
            # Explicit group_sizes, gather/scatter tables, and stacked 4D layer banks pass through cleanly.
            sizes = jax.ShapeDtypeStruct((4,), jnp.int32)
            table = jax.ShapeDtypeStruct((256,), jnp.int32)
            gate_4d = jax.ShapeDtypeStruct((2, 4, 128, 256), jnp.bfloat16)
            down_4d = jax.ShapeDtypeStruct((2, 4, 256, 128), jnp.bfloat16)
            assert gated_mlp.fuses_grouped(rows, (gate_4d, down_4d), None, swiglu,
                                           group_sizes=sizes, gather=table, scatter=table, layer=0)
            # Forced grouped Mosaic never escapes `KernelRefused` before GATED_MLP's handoff.
            assert not gated_mlp.fuses_grouped(rows, (gate, down), None, swiglu, whole=False)
            with jax.enable_x64():
                wide_rows = jax.ShapeDtypeStruct((256, 128), jnp.float64)
                assert not gated_mlp.fuses_grouped(wide_rows, (gate, down), None, swiglu)


@pytest.mark.parametrize("stored", ["float32", "bfloat16"])
def test_a_biased_fused_mlp_in_a_gathered_loop_runs_per_shard_and_sums_each_bias_gradient(stored):
    """Row 16679: a biased gated MLP (each bias stored at fp32, rounded once with its bf16 product, or in
    bf16, added past it) whose kernels a gathered loop holds whole and reduced over an Explicit fsdp axis and
    whose biases it holds replicated (`sharding.gathered_over`), its rows split over that axis: the fused MLP
    takes it per shard, each bias entering the map beside its kernel (`projections.shard_placement`) widened
    to fp32 (`gated_mlp._bias_sides`), so every sum of a bias's gradient across the shards adds fp32 values,
    rounded once past it as the projection's own rule rounds it; on par with the layer apart, every gradient,
    each bias's the sum of both shards' rows, held to check 1 from float64."""
    from jax.extend.core import jaxprs_in_params
    from jax.sharding import PartitionSpec

    from dew.distributed.placement import Layout
    from dew.nn.mlp import GatedMLP
    from dew.nn.sharding import gathered_over, placing

    mesh = jax.sharding.Mesh(np.asarray(jax.devices()[:2]), ("fsdp",),
                             axis_types=(jax.sharding.AxisType.Explicit,))
    split = PartitionSpec("fsdp")
    layer = GatedMLP(hidden_features=HIDDEN, out_features=FEATURES, dtype=jnp.bfloat16, use_bias=True)
    shapes = {"gate_proj": (FEATURES, HIDDEN), "up_proj": (FEATURES, HIDDEN), "down_proj": (HIDDEN, FEATURES)}

    def draw(seed):
        rng = np.random.default_rng([seed, 2])
        params = {name: {"kernel": jnp.asarray(rng.normal(size=shape) / np.sqrt(shape[0]), jnp.float32),
                         "bias": jnp.asarray(rng.normal(size=shape[-1:]) / 2, stored)}
                  for name, shape in shapes.items()}
        rows, _, _, _, cotangent = _draw(seed)
        return params, rows, cotangent

    def looped(params, rows):
        # The loop's copy: each kernel gathered whole and reduced, each bias replicated. The output is
        # gathered whole, the type of the cotangent drawn for it.
        held = jax.tree.map(lambda leaf: gathered_over(leaf, split, {"fsdp"}), params)
        out = layer.apply({"params": held}, jax.sharding.reshard(rows, split))
        return jax.sharding.reshard(out, PartitionSpec())

    def under(kernel: str):
        # Traced within the harness's own program, the mesh set around it.
        def arm(*operands):
            activation = {"swiglu": "xla"} if kernel == "apart" else {}
            with (placing(Layout(min_shard=1)),
                  generation.chosen(gated_mlp=kernel, grouped_matmul="mosaic", **activation)):
                return with_gradients(looped)(*operands)
        return arm

    def truth(params, rows, cotangent):
        with generation.chosen(gated_mlp="apart", grouped_matmul="xla"):
            return with_gradients(lambda p, x: layer.clone(dtype=jnp.float64).apply({"params": p}, x))(
                params, rows, cotangent)

    def summed(jaxpr) -> list:
        # Each sum across devices of a bias's gradient (a vector of a projection's width) and its dtype.
        found = []
        for equation in jaxpr.eqns:
            if any(name in equation.primitive.name for name in ("psum", "reduce_scatter", "all_reduce")):
                found += [str(atom.aval.dtype) for atom in equation.invars
                          if getattr(atom.aval, "shape", None) in ((HIDDEN,), (FEATURES,))]
            for body in jaxprs_in_params(equation.params):
                found += summed(body)
        return found

    with generation.assumed("sm90", interpreted=True), jax.set_mesh(mesh):
        with (placing(Layout(min_shard=1)), generation.routes() as routes,
              generation.chosen(gated_mlp="fused", grouped_matmul="mosaic")):
            program = jax.make_jaxpr(with_gradients(looped))(*draw(0))
        assert [route.kernel for route in routes if route.choice == "gated_mlp"] == ["fused"], routes
        sums = summed(program.jaxpr)
        assert sums and set(sums) == {"float32"}, sums
        assert_as_exact(under("fused"), under("apart"), draw, "biased fused mlp in a gathered loop",
                        seeds=SEEDS, truth_fn=truth)
