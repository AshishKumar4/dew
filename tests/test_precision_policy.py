"""Models' own dtype and attention fields, and the arithmetic their kernels honor."""

import contextlib
import functools
from fractions import Fraction

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from low_precision_support import edge_values
from reference_error import as_given, assert_as_exact, dot_precisions

from dew.nn.attention import scaled_dot_product_attention
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.division import _rounded_significand
from dew.nn.dsa_kpool import KPoolSparseAttention
from dew.nn.float_bits import TWO_FACTOR_REACH, exact_power2, float_bits, raw_fields, widened_exactly
from dew.nn.kernels import generation
from dew.nn.local_attention import local_attention
from dew.nn.mixer_base import MixerContext
from dew.nn.mixers.attention import AttentionMixer
from dew.nn.mla import MultiHeadLatentAttention
from dew.nn.numerics import ACCURATE, Numerics
from dew.nn.precision import (
    compensated_add,
    compensated_difference,
    correctly_rounded_divide,
    power2,
    two_product,
    two_sum,
)
from dew.telemetry.instrumentation import hlo_instructions

BF16_QKV = (1, 4, 2, 8)  # [B, S, H, D]
SEEDS = {"auto": 8, "local auto": 8, "default": 8}
"""Check 1's declared seeds for each site of the file, sized by `seeds_for` (paired, on armada): the most any
of a site's cases took."""


def reference_attention(q, k, v):
    """The reference path with no precision of its own: run on the draw widened, check 1's truth."""
    return scaled_dot_product_attention(q, k, v, implementation="reference")


def qkv_draws(dtype):
    """Seeded draws of a query, a key and a value of `BF16_QKV`'s shape in `dtype`."""
    def draw(seed):
        return tuple(jax.random.normal(jax.random.fold_in(jax.random.key(1), seed), (3, *BF16_QKV), dtype))
    return draw


@pytest.mark.parametrize("arguments", [
    {"precision": jax.lax.Precision.HIGHEST},
    {"precision": jax.lax.DotAlgorithmPreset.F32_F32_F32},
    {"force_fp32_for_softmax": False},
    {"dtype": jnp.float32},
])
def test_auto_computes_arithmetic_only_the_reference_path_performs(arguments):
    """'auto' given a matmul precision, a dot algorithm among them, a softmax dtype or a compute dtype no
    fused kernel honours computes on par with naming the reference path over the seeds (check 1), the
    reference path run in float64 its truth."""
    draw = qkv_draws(jnp.bfloat16)

    def call(implementation):
        return lambda q, k, v: scaled_dot_product_attention(q, k, v, implementation=implementation,
                                                            **arguments)

    assert_as_exact(jax.jit(call("auto")), jax.jit(call("reference")), draw, f"auto {arguments}",
                    seeds=SEEDS["auto"], truth_fn=reference_attention)


LAYERS = {
    "window": lambda **policy: CausalTransformer(
        vocab_size=64, num_layers=2, emb_features=32, num_heads=4, num_kv_heads=2,
        max_seq_len=32, layer_types=("sliding", "full_attention"),
        kinds={"sliding": {"window": 4}}, **policy),
    "packed": lambda **policy: CausalTransformer(
        vocab_size=64, num_layers=1, emb_features=32, num_heads=4, num_kv_heads=2,
        max_seq_len=32, **policy),
    "llama4_chunk": lambda **policy: AttentionMixer(rotary_pairs="adjacent", qk_norm_weight=False).build(
        MixerContext(emb_features=32, num_heads=4, num_kv_heads=2, head_dim=8, max_seq_len=32,
                     attention_chunk=4, qk_norm=True, **policy))(),
    "llama4_global": lambda **policy: AttentionMixer(nope=True, temperature_tuning=(8192.0, 0.1)).build(
        MixerContext(emb_features=32, num_heads=4, num_kv_heads=2, head_dim=8, max_seq_len=32, qk_norm=False,
                     **policy))(),
    "mla": lambda **policy: MultiHeadLatentAttention(
        emb_features=32, num_heads=4, max_seq_len=32, q_lora_rank=16, kv_lora_rank=8,
        qk_nope_head_dim=8, qk_rope_head_dim=8, v_head_dim=8, **policy),
    "kpool": lambda **policy: KPoolSparseAttention(
        emb_features=32, num_heads=4, max_seq_len=32, q_lora_rank=8, kv_lora_rank=8,
        qk_nope_head_dim=8, qk_rope_head_dim=0, v_head_dim=8, index_n_heads=2, index_head_dim=8,
        index_topk=4, index_kpool=2, **policy),
}


@pytest.mark.parametrize("implementation, target", [("xla", "sm90"), ("rime", None), ("tpu", None)])
def test_an_fp32_call_stating_highest_multiplies_every_product_at_highest(implementation, target):
    """An fp32 call stating precision='highest' in a run at the default precision multiplies every fp32
    product of its gradient, forward and backward, at HIGHEST on each fused route that takes it
    (`precision.at_precision`, which holds the call's precision over the backward a custom derivative traces
    after the call): jax.nn's xla attention, traced as an H100 runs it; Rime's route, whose launch's meaning
    (`composites.attention_surface`'s decomposition) a host targeting no GPU runs, its composites stating the
    call's precision (`attention.fp32_products`), as Rime's launch computes at it where its planner takes an
    fp32 call; and splash's route, its Pallas kernels interpreted off a TPU. Never at the run's default."""
    def loss(q, k, v):
        return jnp.sum(scaled_dot_product_attention(q, k, v, implementation=implementation,
                                                    precision="highest", causal=True) ** 2)

    draw = jax.random.normal(jax.random.key(1), (3, 1, 128, 2, 64), jnp.float32)
    with (generation.run_precision(Numerics("32-true")), generation.assumed(target),
          generation.routes() as routes):
        precisions = dot_precisions(jax.grad(loss, argnums=(0, 1, 2)), *draw)
    taken = {route.kernel for route in routes if route.choice is generation.Choice.ATTENTION}
    assert taken == {implementation}, routes
    narrowed = [stated for stated, dtype, _ in precisions if dtype == jnp.float32 and stated != HIGHEST]
    assert precisions and not narrowed, narrowed


@pytest.mark.parametrize("span", [{"window": 4}, {"chunk": 4}])
def test_local_attention_under_auto_computes_the_precision_it_is_asked_for(span):
    """A window or a chunk over packed documents at the highest matmul precision: 'auto' on par with
    naming the reference path over the seeds (check 1), the reference path run in float64 its truth."""
    packed = {"segment_ids": jnp.ones((2, 64), jnp.int32)}

    def draw(seed):
        return tuple(jax.random.normal(jax.random.fold_in(jax.random.key(1), seed), (3, 2, 64, 4, 8)))

    def call(implementation, **precision):
        return lambda q, k, v: local_attention(q, k, v, **span, **packed, **precision,
                                               implementation=implementation)

    auto, reference = (jax.jit(call(name, precision="highest")) for name in ("auto", "reference"))
    assert_as_exact(auto, reference, draw, f"auto {span}", seeds=SEEDS["local auto"],
                    truth_fn=call("reference"))


def test_fused_attention_default_precision_matches_the_attention_equation():
    """XLA's attention at the default precision on par with the attention equation, the reference path run
    in float64 its truth (check 1); `Precision.DEFAULT` and "default" spell that default alike, each the same
    program as no precision given, bit for bit on one draw."""
    draw = qkv_draws(jnp.float32)

    def attended(precision):
        return jax.jit(lambda q, k, v: scaled_dot_product_attention(q, k, v, precision=precision,
                                                                    implementation="xla"))

    assert_as_exact(attended(None), jax.jit(reference_attention), draw, "xla at the default precision",
                    seeds=SEEDS["default"], truth_fn=reference_attention)
    operands = draw(0)
    for alias in (jax.lax.Precision.DEFAULT, "default"):
        np.testing.assert_array_equal(np.asarray(attended(alias)(*operands)),
                                      np.asarray(attended(None)(*operands)))


@pytest.mark.parametrize("bit_split,subtract,barrier", [(False, False, False), (True, False, True),
                                                       (True, True, False)],
                         ids=["projection", "norm", "division"])
@pytest.mark.parametrize("compiled", [False, True])
def test_a_two_float_product_keeps_the_exact_float64_residual(bit_split, subtract, barrier, compiled):
    """Split boundaries, product ties, both signs and 80 binades, with normal residuals.
    Float64 represents each fp32 product exactly; neither half admits any error."""
    mantissas = np.array([0, 1, 0xfff, 0x1000, 0x1001, 0x3fffff, 0x400000, 0x7ffffe, 0x7fffff], np.uint32)
    significands = (np.uint32(127 << 23) | mantissas).view(np.float32)
    values = np.ldexp(significands[:, None], [-40, 0, 40]).reshape(-1)
    rng = np.random.default_rng(411)
    random = np.ldexp(rng.uniform(1, 2, 128).astype(np.float32), rng.integers(-40, 41, 128))
    values = np.concatenate([values, -values, random, -random, np.array([0.0, -0.0], np.float32)])
    # Equal-shaped operands isolate the scalar law from XLA's broadcast fusion;
    # the quantizer's composed division below exercises its broadcast arithmetic.
    left, right = (np.array(x) for x in np.broadcast_arrays(values[:, None], values[None, :]))

    def product(a, b):
        return two_product(a, b, bit_split=bit_split, subtract=subtract,
                           rounding=jax.lax.optimization_barrier if barrier else None)

    operands = jnp.asarray(left), jnp.asarray(right)
    high, low = (np.asarray(x) for x in (jax.jit(product) if compiled else product)(*operands))
    truth = left.astype(np.float64) * right.astype(np.float64)
    np.testing.assert_array_equal(high.view(np.uint32), truth.astype(np.float32).view(np.uint32))
    np.testing.assert_array_equal(low.astype(np.float64), truth - high.astype(np.float64))


ERROR_FREE = {
    "two_sum": two_sum,
    "two_product": two_product,
    "two_product bit-split": functools.partial(two_product, bit_split=True, subtract=True),
    "compensated_add": lambda a, b: compensated_add((a, b), (b, a)),
    "compensated_difference": lambda a, b: compensated_difference((a, b), (b, a)),
    "rounded significand": _rounded_significand,
    "two_sum by name": lambda a, b: two_sum(a, right=b),
    "two_sum by names": lambda a, b: two_sum(left=a, right=b),
}
"""Each error-free transform of `dew.nn.precision` over two arrays, the correctly rounded division's
significand among them, and one given its operands by name."""


@pytest.mark.parametrize("name", ERROR_FREE)
def test_an_error_free_transform_is_one_protected_span_its_derivative_keeps(name):
    """An error-free transform traces as one marked span of kind `Protected` (`dew.nn.derivatives.marked`)
    holding the whole of it, every array it is given by position or by name an operand of the span (a
    compensated sum's pairs repeat them) and none other, and
    its derivative's program keeps the mark, so the algebra reads what it may never reassociate as an
    object, not a name scope (ledger 3640). A composite (a compensated sum, the significand's rounding)
    is its own span, not only the spans of the transforms it calls."""
    from reference_error import equations

    from dew.nn.derivative_kinds import Protected, marked_call_p

    transform = ERROR_FREE[name]
    a, b = (jnp.asarray(np.random.default_rng(seed).uniform(0.5, 2.0, 8), jnp.float32) for seed in (1, 2))
    program = jax.make_jaxpr(transform)(a, b).jaxpr
    (span,) = program.eqns
    assert (span.primitive, span.params["kind"]) == (marked_call_p, Protected())
    assert set(span.invars) == set(program.invars)

    def summed(a, b):
        return sum(jnp.sum(leaf) for leaf in jax.tree.leaves(transform(a, b)))

    derivative = jax.make_jaxpr(jax.grad(summed, argnums=(0, 1)))(a, b)
    assert Protected() in [equation.params["kind"] for equation in equations(derivative)
                           if equation.primitive is marked_call_p]


def test_bf16_logits_round_as_rounded_to_and_are_held_as_bf16_under_cuda():
    """The head's logits take `rounded_to`'s values and cotangents, bitwise;
    under CUDA the program holds them as bf16 instead of rounding fp32 in a
    reduce-precision of its own, which a serving draw's readers made a full
    fp32 pass (docs/performance.md)."""
    from dew.nn.precision import bf16_logits, rounded_to
    rng = np.random.default_rng(0)
    x = jnp.asarray(rng.normal(size=(16, 512)).astype(np.float32) * 8)
    weights = jnp.asarray(rng.normal(size=(16, 512)).astype(np.float32))

    def rounded(v):
        return rounded_to(v, jnp.bfloat16)

    def loss(head):
        return lambda v: jnp.sum(jax.nn.log_softmax(head(v * 1.5)) * weights)

    held = jax.jit(bf16_logits)(x)
    assert jnp.array_equal(held, jax.jit(rounded)(x)) and not jnp.array_equal(held, x)
    assert jnp.array_equal(jax.jit(jax.grad(loss(bf16_logits)))(x), jax.jit(jax.grad(loss(rounded)))(x))
    if jax.default_backend() == "gpu":
        compiled = jax.jit(jax.value_and_grad(loss(bf16_logits))).lower(x).compile()
        program = hlo_instructions(compiled.as_text())
        assert not [name for name, instruction in program.items()
                    if "reduce-precision" in {instruction.op, *instruction.fused}]
        results = {(instruction.element, instruction.dims) for instruction in program.values()}
        assert ("bf16", (16, 512)) in results


@pytest.mark.parametrize("rows, columns, features", [(1, 37, 16), (1, 2048, 64), (6, 1, 8), (6, 3, 8),
                                                     (8, 1, 16), (12, 40, 16)])
def test_a_bf16_product_is_its_rounded_operands_exact_product_at_every_shape(rows, columns, features):
    """`bf16_product` and its backward are the exact products of the operands rounded to bf16, the
    result rounded to bf16 once, at a vector side (one row, one column) and under XLA's GEMM rewrite
    threshold as at any shape, over sixteen draws. Eighths sum exactly in fp32 in any order, so the
    logits, and the gradients under eighths' cotangent, are float64's to the bit, and the logits' many
    ties show round-to-nearest-even. On an A100 XLA's BF16_BF16_F32 algorithm, which the product
    named, missed both at these shapes (node receipts SF-a100-tie-probe3)."""
    import ml_dtypes

    from dew.nn.precision import bf16_product

    for seed in range(16):
        rng = np.random.default_rng([rows, columns, seed])
        states, table, weights = (np.round(rng.standard_normal(shape) * 8).astype(np.float32) / 8
                                  for shape in ((rows, features), (columns, features), (rows, columns)))
        exact = states.astype(np.float64) @ table.astype(np.float64).T
        logits, pullback = jax.vjp(lambda states, table: bf16_product("td,vd->tv", states, table),
                                   states, table)
        np.testing.assert_array_equal(
            np.asarray(logits), exact.astype(np.float32).astype(ml_dtypes.bfloat16).astype(np.float32))
        d_states, d_table = pullback(jnp.asarray(weights))
        wide = weights.astype(np.float64)
        np.testing.assert_array_equal(np.asarray(d_states), (wide @ table).astype(np.float32))
        np.testing.assert_array_equal(np.asarray(d_table), (wide.T @ states).astype(np.float32))


BF16_PRODUCTS = [
    ("bxd,byd->bxy", ((2, 1, 16), (2, 37, 16))),
    ("tv,vd->td", ((1, 12), (12, 8))),
    ("tv,td->vd", ((3, 5), (3, 8))),
    ("...d,vd->...v", ((2, 3, 8), (6, 8))),
    ((((3, 2), (1, 3)), ((0,), (0,))), ((2, 3, 4, 5), (2, 5, 6, 4))),
    ("bxd,byd->bxy", ((1, 3, 16), (3, 5, 16))),
]
"""Products of the dot family at the BF16_BF16_F32 algorithm: an einsum's subscripts or a
dot_general's dimension numbers, and the operands' shapes. A decode's one-query product, a one-token
tile's state gradient, a head's gradient, a broadcast head, a batched product contracting two axes
paired out of order, and a batch of one broadcast against three, as einsum broadcasts it."""


@pytest.mark.parametrize("form, shapes", BF16_PRODUCTS,
                         ids=["decode", "token", "head", "ellipsis", "batched", "broadcast"])
@pytest.mark.parametrize("scope", [None, "F16_F16_F32"])
def test_the_dot_family_at_the_bf16_algorithm_multiplies_bf16_operands(form, shapes, scope):
    """`float32_einsum` and `float32_dot_general` at XLA's BF16_BF16_F32 algorithm form the products
    of their operands rounded to bf16 (to nearest even), summed in fp32 to an fp32 result, and
    backward the same of the cotangent rounded to bf16 (`bf16_dot_general`), at any shape and in a
    scope whose default precision is an F16 preset, which would narrow a bf16 operand of 2^20 to
    fp16's infinity. The operands are eighths, scaled by 2^20 and 2^-20, each moved by less than half a
    bf16 ulp, so their rounding is the eighths and every sum is exact: float64's to the bit."""
    from dew.nn.precision import float32_dot_general, float32_einsum

    algorithm = jax.lax.DotAlgorithmPreset.BF16_BF16_F32
    rng = np.random.default_rng(len(shapes[0]) * 31 + shapes[1][-1])
    exact = [np.round(rng.standard_normal(shape) * 8) / 8 * scale
             for shape, scale in zip(shapes, (2.**20, 2.**-20), strict=True)]
    moved = [(value * (1 + 2.**-10 * rng.uniform(-1, 1, value.shape))).astype(np.float32) for value in exact]

    def product(lhs, rhs, *, wide=False):
        if isinstance(form, str):
            if wide:
                return jnp.einsum(form, lhs, rhs, precision=jax.lax.Precision.HIGHEST)
            return float32_einsum(form, lhs, rhs, precision=algorithm, preferred_element_type=jnp.float32)
        if wide:
            return jax.lax.dot_general(lhs, rhs, form, precision=jax.lax.Precision.HIGHEST)
        return float32_dot_general(lhs, rhs, form, precision=algorithm, preferred_element_type=jnp.float32)

    with jax.enable_x64(new_val=True):
        want, pullback = jax.vjp(lambda lhs, rhs: product(lhs, rhs, wide=True), *exact)
        cotangent = np.round(rng.standard_normal(want.shape) * 8) / 8
        wants = pullback(jnp.asarray(cotangent))
    with contextlib.nullcontext() if scope is None else jax.default_matmul_precision(scope):
        got, pullback = jax.vjp(product, *moved)
        grads = pullback(jnp.asarray(cotangent, jnp.float32))
    np.testing.assert_array_equal(np.asarray(got), np.asarray(want, np.float32))
    for grad, wanted in zip(grads, wants, strict=True):
        np.testing.assert_array_equal(np.asarray(grad), np.asarray(wanted, np.float32))


def division_edges() -> tuple[np.ndarray, np.ndarray]:
    """Float32 numerators and denominators at division's edges: normal operands of every exponent, whose
    quotients overflow, fall to the subnormal grid or below it; powers of two; the largest and least normal
    floats; quotients on a midpoint of the normal grid and of the subnormal grid and their neighbours; and
    zero, subnormal, infinite and NaN operands."""
    rng = np.random.default_rng(6312)
    width = 1 << 16

    def normal(count, low=-126, high=127):
        signs = np.where(rng.random(count) < 0.5, -1, 1)
        scaled = np.ldexp(rng.uniform(1, 2, count), rng.integers(low, high + 1, count))
        return (signs * scaled).astype(np.float32)

    pairs = [(normal(width), normal(width))]
    # Quotients near the bottom of the range: a small numerator over a large denominator.
    pairs.append((normal(width, -126, -100), normal(width, 0, 30)))
    powers = np.ldexp(np.float32(1), rng.integers(-126, 128, (2, width))).astype(np.float32)
    pairs.append((powers[0], powers[1]))
    pairs.append((powers[0], normal(width)))
    extreme = np.array([np.finfo(np.float32).max, np.finfo(np.float32).tiny], np.float32)
    pairs.append((np.repeat(extreme, width // 2), normal(width)))
    pairs.append((normal(width), np.repeat(extreme, width // 2)))
    # Normal quotients on a midpoint and beside it.
    denominator = rng.uniform(1, 2, width // 4).astype(np.float32)
    quotient = rng.uniform(-16, 16, denominator.shape).astype(np.float32)
    midpoint = (quotient.astype(np.float64)
                + np.nextafter(quotient, np.float32(np.inf)).astype(np.float64)) * 0.5
    numerator = (midpoint * denominator.astype(np.float64)).astype(np.float32)
    pairs.extend((numerator if step is None else np.nextafter(numerator, np.float32(step)), denominator)
                 for step in (-np.inf, None, np.inf))
    # Subnormal quotients on a midpoint of the subnormal grid, exactly: an odd multiple of 2^-150 times a
    # denominator of three times a power of two, a normal numerator, and beside it.
    odd = 2 * rng.integers(1 << 18, 1 << 19, width // 4) + 1
    exponent = rng.integers(155, 175, width // 4)
    small = np.ldexp(3.0, exponent - 150).astype(np.float32)
    exact = np.ldexp(odd * 3.0, exponent - 300).astype(np.float32)
    pairs.extend((exact if step is None else np.nextafter(exact, np.float32(step)), small)
                 for step in (-np.inf, None, np.inf))
    specials = np.array([0.0, -0.0, np.float32(1e-40), -np.float32(1e-40), np.inf, -np.inf, np.nan, 1.5,
                         -3.0], np.float32)
    grid = np.meshgrid(specials, specials)
    pairs.append((grid[0].ravel(), grid[1].ravel()))
    return (np.concatenate([numerator for numerator, _ in pairs]),
            np.concatenate([denominator for _, denominator in pairs]))


EDGES = "a correctly rounded division's edges"
"""The label of `divides_as_ieee_division_at_its_edges`'s arm over the edges, before its divider's."""


def divides_as_ieee_division_at_its_edges(divider: str = "", divide=None):
    """`divide` (`correctly_rounded_divide`, this backend's lowering of it, where none is given) over
    `division_edges`, compiled for this backend: each quotient of normal
    operands IEEE division's, bit for bit (NumPy's float64 quotient rounded once to float32, which rounds as
    once: 53 >= 2 x 24 + 2), its overflows infinite and its subnormal quotients on their grid, ties to even,
    over divisors given as arrays and as constants (which the backend's division approximates), a subnormal
    operand's quotient its value's (row 13163); and each quotient of a zero, infinite or NaN operand IEEE
    division's, beside a subnormal one too. Its arms' labels end in
    `divider`, a process's divider of its own (`APPROXIMATELY`) or a form's, so one test's store holds
    each's."""
    from reference_error import ahead_arm

    divide = divide or correctly_rounded_divide
    numerator, denominator = division_edges()
    # A finite nonzero operand, a subnormal one too: its quotient its value's (row 13163).
    valued = (numerator != 0) & np.isfinite(numerator) & (denominator != 0) & np.isfinite(denominator)
    # Programs with no check-1 site, each prepared as an arm is in a GPU tier part (`ahead_arm`), every one
    # run before any is judged: a prepare's arm gives zeros.
    actual = np.asarray(ahead_arm(jax.jit(divide), EDGES + divider)(numerator, denominator))
    # A constant divisor, which XLA takes as a product by its rounded reciprocal (on a CPU and a GPU alike),
    # so the first quotient is off and the correction and the last move decide: the edges' normal numerators
    # over divisors just below a power of two, odd ones and the ones the callers divide by.
    held = numerator[(np.abs(numerator) >= np.finfo(np.float32).tiny) & np.isfinite(numerator)]
    divisors = [np.array(bits, np.uint32).view(np.float32) for bits in (
        0x3FFFFFFF, 0x3F7FFFFF, 0x40400000, 0x42FE0000, 0x43E00000, 0x3F400000, 0x7F000000, 0x00800000)]
    quotients = [np.asarray(ahead_arm(jax.jit(lambda values, divisor=divisor: divide(
        values, divisor)), f"a correctly rounded division by {hex(divisor.view(np.uint32))}{divider}")(held))
        for divisor in divisors]
    with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
        expected = (numerator.astype(np.float64) / denominator.astype(np.float64)).astype(np.float32)
    np.testing.assert_array_equal(actual[valued].view(np.uint32), expected[valued].view(np.uint32))
    # A zero, infinite or NaN operand's is IEEE division's, beside a subnormal one too, its sign included.
    special = ~valued & ~np.isnan(expected)
    np.testing.assert_array_equal(actual[~valued], expected[~valued])
    np.testing.assert_array_equal(np.signbit(actual[special]), np.signbit(expected[special]))
    for divisor, quotient in zip(divisors, quotients, strict=True):
        with np.errstate(over="ignore", under="ignore"):
            wanted = (held.astype(np.float64) / np.float64(divisor)).astype(np.float32)
        np.testing.assert_array_equal(quotient.view(np.uint32), wanted.view(np.uint32),
                                      err_msg=hex(divisor.view(np.uint32)))


APPROXIMATE = "--xla_backend_extra_options=-nvptx-prec-divf32=1"
"""XLA:GPU's own fp32 division, approximate (`div.full`), named."""


APPROXIMATELY = ", on an approximate divider"
"""The suffix of the arms' labels of `divides_as_ieee_division_on_an_approximate_divider`'s process."""


def divides_as_ieee_division_on_an_approximate_divider():
    """`divides_as_ieee_division_at_its_edges` in a process whose GPU divides fp32 approximately
    (`APPROXIMATE`), so each first quotient is off and the correction and its last move decide every
    result: there its plain division is off IEEE's somewhere, which the check would otherwise not show. The
    process opens its test's store (`truths_ahead.for_a_child`, `approximately_divided`), so a GPU tier
    part's prepare prepares its arms and its run compiles none on its GPU (row 10748: it was passed by in the
    prepare, every arm compiled on the held GPU unprepared and unrecorded)."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    from truths_ahead import for_a_child

    flags = " ".join(filter(None, (os.environ.get("XLA_FLAGS"), APPROXIMATE)))
    program = ("import sys; sys.path.insert(0, sys.argv[1])\n"
               "import test_precision_policy\n"
               "test_precision_policy.approximately_divided()\n")
    subprocess.run([sys.executable, "-c", program, str(Path(__file__).parent)],
                   env={**os.environ, **for_a_child(), "XLA_FLAGS": flags}, check=True)


def approximately_divided():
    """`divides_as_ieee_division_on_an_approximate_divider`'s own process: its plain division off IEEE's
    somewhere, and the edges held, in its test's store (`truths_ahead.of_the_parent`), each program an arm
    (`ahead_arm`) judged after every one ran; in a prepare, a failure checking its arms' zeros passes it
    (`CompiledTruths.judged_its_zeros`), its run judging it."""
    from reference_error import ahead_arm
    from truths_ahead import of_the_parent

    rng = np.random.default_rng(0)
    numerator, denominator = (rng.uniform(1e-4, 10, 1 << 20).astype(np.float32) for _ in range(2))
    with of_the_parent() as store:
        try:
            plain = np.asarray(ahead_arm(jax.jit(jnp.divide), f"the GPU's fp32 division{APPROXIMATELY}")(
                numerator, denominator))
            divides_as_ieee_division_at_its_edges(APPROXIMATELY)
            nearest = (numerator.astype(np.float64) / denominator.astype(np.float64)).astype(np.float32)
            assert (plain != nearest).any(), "this process divides as IEEE does"
        except Exception as error:
            if store is None or not store.judged_its_zeros(error):
                raise


@pytest.mark.parametrize("software", [False, True], ids=["this backend's lowering", "in software"])
def test_a_correctly_rounded_division_is_ieee_divisions_at_its_edges(software):
    """On this CPU (`divides_as_ieee_division_at_its_edges`): the primitive as this backend lowers it (in
    float64), and its software form (`division.software_divide`), which every other backend and a Mosaic GPU
    kernel lower it to; the GPU tiers hold it there."""
    from dew.nn import division

    if software:
        divides_as_ieee_division_at_its_edges(", in software", division.software_divide)
    else:
        divides_as_ieee_division_at_its_edges()


def test_a_correctly_rounded_divisions_derivatives_divide_as_ieee_division():
    """The derivatives of a correctly rounded division divide correctly rounded too, as PyTorch's backward
    divides: a cotangent or a tangent over a constant divisor is its IEEE quotient, where XLA's own division
    by a constant multiplies by the constant's rounded reciprocal (an ulp off on a third of entries, row
    5277), and the gradient in the denominator is `-g * ((n / d) / d)`, each quotient rounded once."""
    rng = np.random.default_rng(5277)
    numerator, weights = (rng.uniform(-8, 8, (4096,)).astype(np.float32) for _ in range(2))
    denominator = rng.uniform(0.5, 8, (4096,)).astype(np.float32)
    six = np.float32(6)
    divided = correctly_rounded_divide
    gradient = jax.jit(jax.grad(lambda x: jnp.sum(divided(x, six) * weights)))(numerator)
    tangent = jax.jit(lambda x, direction: jax.jvp(lambda x: divided(x, six), (x,), (direction,))[1])(
        numerator, weights)
    pulled = jax.jit(jax.grad(lambda d: jnp.sum(divided(numerator, d) * weights)))(denominator)
    batched = jax.jit(jax.vmap(jax.grad(lambda x, w: jnp.sum(divided(x, six) * w))))(
        numerator.reshape(64, 64), weights.reshape(64, 64))
    # A divisor batched beside a numerator that is not: the division broadcasts the one over the other, and
    # the numerator's gradient is the sum of the cotangent's quotients over the divisors.
    first, second = denominator[:2]
    over_both = jax.jit(jax.grad(lambda x: jnp.sum(jax.vmap(lambda d: divided(x, d))(denominator[:2]))))(six)
    np.testing.assert_array_equal(np.asarray(gradient), weights / six)
    np.testing.assert_array_equal(np.asarray(tangent), weights / six)
    np.testing.assert_array_equal(np.asarray(pulled), -(weights * ((numerator / denominator) / denominator)))
    np.testing.assert_array_equal(np.asarray(batched).reshape(-1), weights / six)
    np.testing.assert_array_equal(np.asarray(over_both), np.float32(1) / first + np.float32(1) / second)


HIGHEST = (jax.lax.Precision.HIGHEST, jax.lax.Precision.HIGHEST)
HIGH = (jax.lax.Precision.HIGH, jax.lax.Precision.HIGH)


def assert_configured_products(precisions, vocab: int | None = None) -> None:
    """Every product at JAX's configured precision (`jax_default_matmul_precision`, ledger 2500), none
    pinned at HIGHEST, which JAX's default runs on a GPU in TF32 at 2.8 times the speed, but a float32
    vocabulary head's, over an operand `vocab` wide, which states HIGH (`dew.nn.precision.exact_float32`:
    TF32 on a GPU, three bf16 passes on a TPU). A product stating its own dot algorithm (a bf16 head's) is
    its own."""
    assert precisions
    off = [(precision, dtype, shapes) for precision, dtype, shapes in precisions
           if precision == HIGHEST
           or (precision == HIGH) != (dtype == jnp.float32 and any(vocab in shape for shape in shapes))]
    assert not off, off


@pytest.mark.parametrize("tied", [True, False])
@pytest.mark.parametrize("stored", ["float32", "bfloat16", "bfloat16 kernels"])
def test_a_model_with_no_dtype_multiplies_each_product_as_its_operands_compute(stored, tied):
    """A model with no dtype or precision computes each product in the dtype its operands promote to,
    as flax's layers do, at JAX's configured precision, product by product: over float32 parameters,
    bf16 ones, and bf16 kernels beside float32 norm scales, its vocabulary head tied to its embedding
    or its own. Initializing it multiplies as applying it does. float32 products were pinned at
    HIGHEST, over JAX's config."""
    model = LAYERS["packed"](tie_embeddings=tied)
    tokens = jnp.arange(16, dtype=jnp.int32).reshape(1, 16) % 64
    variables = model.init(jax.random.key(0), tokens)
    if stored != "float32":
        kept = stored == "bfloat16 kernels"
        variables = jax.tree_util.tree_map_with_path(
            lambda path, leaf: leaf if kept and "kernel" not in jax.tree_util.keystr(path)
            else leaf.astype(jnp.bfloat16), variables)
    assert_configured_products(dot_precisions(model.apply, variables, tokens), vocab=64)
    assert_configured_products(dot_precisions(lambda key: model.init(key, tokens), jax.random.key(0)),
                               vocab=64)


NUMERICS = {"default": Numerics(), "accurate": ACCURATE}


@pytest.mark.parametrize("policy", sorted(NUMERICS))
def test_a_runs_precision_policy_sets_every_product_that_states_none(policy):
    """Under a run's ACCURATE numerics (`generation.run_precision`, ledger 2500) every product of a float32
    decoder multiplies at HIGHEST, IEEE float32, and attention takes its accurate form;
    under the default each takes JAX's default but the vocabulary head's, which states HIGH
    (`dew.nn.precision.exact_float32`)."""
    model = LAYERS["packed"](dtype=jnp.float32)
    tokens = jnp.arange(16, dtype=jnp.int32).reshape(1, 16) % 64
    variables = model.init(jax.random.key(0), tokens)

    def traced(variables, tokens):
        with generation.run_precision(NUMERICS[policy]):
            return model.apply(variables, tokens)

    precisions = dot_precisions(traced, variables, tokens)
    with generation.run_precision(NUMERICS[policy]):
        form = generation.numerics().forms
    if policy == "accurate":
        assert precisions and all(precision == HIGHEST for precision, _, _ in precisions), precisions
        assert form == "accurate"
    else:
        assert_configured_products(precisions, vocab=64)
        assert form == "fast"


@pytest.mark.parametrize("tied", [True, False])
def test_a_tiled_head_takes_each_tile_as_the_whole_head_takes_its_logits(tied):
    """A chunked head multiplies each vocabulary tile by `bf16_product` over the tile's rows
    (`dew.objectives.lm.chunked`): of a bf16 model those are its forward's logits' columns, bitwise,
    so the chunked head predicts those logits' argmax wherever a tile cuts; its scores are held to
    those logits' cross entropy by check 1 (tests/test_chunked_cross_entropy.py). Under JAX's default
    precision, as a run's default numerics multiply: a run's "highest" leaves the bf16 algorithm, the
    head's and each tile's alike (`operand_precision`)."""
    from dew.nn.precision import bf16_product
    from dew.objectives.lm.chunked import chunked_cross_entropy

    model = CausalTransformer(vocab_size=97, emb_features=32, num_layers=2, num_heads=4, mlp_features=64,
                              max_seq_len=16, tie_embeddings=tied, dtype=jnp.bfloat16)
    with jax.default_matmul_precision(None):
        ids = jax.random.randint(jax.random.key(0), (2, 12), 0, 97)
        targets = jax.random.randint(jax.random.key(1), (2, 12), 0, 97)
        variables = model.init(jax.random.key(0), ids)
        logits = np.asarray(model.apply(variables, ids)).reshape(-1, 97)
        states = model.apply(variables, ids, method="hidden_states")
        table = model.apply(variables, method="output_table")
        rows = table.matrix if table.vocab_major else table.matrix.T
        for first in range(0, 97, 25):
            tile = np.asarray(bf16_product("td,vd->tv", states.reshape(-1, 32), rows[first:first + 25]))
            np.testing.assert_array_equal(tile, logits[:, first:first + 25])
        for chunks in (1, 4):
            _, predicted, _ = chunked_cross_entropy(states, table, targets, chunks)
            np.testing.assert_array_equal(np.asarray(predicted).reshape(-1), logits.argmax(-1))


@pytest.mark.parametrize("axis", [None, 1, (0, 1), -1])
def test_a_weighted_total_rounds_once_and_keeps_excluded_values_out(axis):
    """`weighted_total` sums its weighted values and their weights each rounded once, as float64's
    sum rounded to float32: a row of one large value and 4095 ones, whose running float32 sum drops
    every one, totals as the exact sum does, whatever the axes; a NaN or infinity under weight zero
    reaches neither the total nor the mass."""
    from dew.nn.precision import weighted_total

    rows = np.ones((3, 4096), np.float32)
    rows[:, 0] = 2.0 ** 25
    weights = np.ones_like(rows)
    weights[:, -2:] = 0
    rows[:, -1], rows[:, -2] = np.nan, np.inf
    total, mass = jax.jit(lambda x, w: weighted_total(x, w, axis))(rows, weights)
    reduced = tuple(range(rows.ndim)) if axis is None else axis
    kept = np.where(weights != 0, rows, 0).astype(np.float64) * weights
    np.testing.assert_array_equal(np.asarray(total), np.sum(kept, axis=reduced).astype(np.float32))
    exact_mass = np.sum(weights.astype(np.float64), axis=reduced).astype(np.float32)
    np.testing.assert_array_equal(np.asarray(mass), exact_mass)


@pytest.mark.parametrize("name", ["softplus", "silu", "exp", "exp2"])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16], ids=str)
@pytest.mark.parametrize("span", [(-88.0, -20.0), (-20.0, -1e-3), (-1e-3, 1e-3), (1e-3, 20.0), (20.0, 88.0)],
                         ids=str)
def test_dews_own_transcendentals_are_as_exact_as_jaxs_across_their_range(name, dtype, span):
    """`dew.nn.precision.softplus` under the accurate forms (its log1p by its own series) and `accurate_exp`
    (`e^x` and `2^x` by its own sum) as a TPU takes them (traced for an assumed v5e), and `silu` (`x / (1 +
    e^-x)`, no logistic), each past the backend's own (row 7062), and their
    derivatives on par with JAX's from float64 on this backend over each span of their range, large negative
    to large positive and near zero, their input in fp32 and bf16 (check 1)."""
    from contract_support import on_a_tpu

    from dew.nn import activations, precision

    def draw(seed):
        x = np.random.default_rng(seed).uniform(*span, 4096).astype(np.float32)
        return (jnp.asarray(x, dtype),)

    def accurate_softplus(x):
        with generation.run_precision(ACCURATE):
            return precision.softplus(x)

    ours, theirs = {"softplus": (on_a_tpu(accurate_softplus), jax.nn.softplus),
                    "silu": (activations.silu, jax.nn.silu),
                    "exp": (on_a_tpu(precision.accurate_exp), jnp.exp),
                    "exp2": (on_a_tpu(functools.partial(precision.accurate_exp, base2=True)), jnp.exp2)}[name]
    for part, mine, jaxs in (("value", ours, theirs),
                             ("slope", jax.vmap(jax.grad(ours)), jax.vmap(jax.grad(theirs)))):
        assert_as_exact(jax.jit(mine), jax.jit(jaxs), draw, f"{name}'s {part} {span} {dtype}", seeds=8)


@pytest.mark.parametrize(("source", "target"), [
    (np.float32, np.float64), (jnp.bfloat16, np.float32), (np.float16, np.float32), (np.float16, np.float64),
    (jnp.float8_e4m3fn, np.float32), (jnp.float8_e4m3fnuz, np.float32), (np.float32, np.float32),
    (jnp.float4_e2m1fn, np.float32), (jnp.float8_e5m2fnuz, np.float32)],
    ids=["fp32-float64", "bf16-fp32", "fp16-fp32", "fp16-float64", "e4m3-fp32", "e4m3fnuz-fp32",
         "fp32-fp32", "e2m1-fp32", "e5m2fnuz-fp32"])
def test_a_float_widens_exactly_from_its_bits(source, target):
    """Check every FP4 and FP8 code, including FNUZ's NaN at 0x80, and both signs at
    each larger format's boundaries. Compare signed zeros and subnormals bit for bit."""
    bits = jnp.finfo(source).bits
    values = np.arange(1 << bits, dtype=np.uint8).view(source) if bits <= 8 else edge_values(source)
    with jax.enable_x64(new_val=target == np.float64):
        found = np.asarray(jax.jit(lambda x: widened_exactly(x, target))(jnp.asarray(values)))
    assert found.dtype == target
    expected = values.astype(target)
    word = f"uint{np.finfo(target).bits}"
    np.testing.assert_array_equal(np.isnan(found), np.isnan(expected))
    held = ~np.isnan(expected)
    np.testing.assert_array_equal(found[held].view(word), expected[held].view(word))


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64, jnp.bfloat16, jnp.float16, jnp.float8_e4m3fn,
                                   jnp.float8_e5m2, jnp.float6_e2m3fn, jnp.float6_e3m2fn, jnp.float4_e2m1fn])
def test_an_exact_power_of_two_is_set_in_its_formats_exponent_bits(dtype):
    """`dew.nn.float_bits.exact_power2` is `2^n` in its format, bit for bit, at every normal exponent from the
    least to the largest, and +0 one below them (a zero a caller encodes so), compiled, a sub-byte format's
    too (FP6, FP4: base review d47c0d69c F1); an exponent of a narrow integer type is its value, where an
    unsigned 2-bit 1 read as the E3M2 sentinel -3's wrap and gave +0 (base review 1e030145c F1)."""
    # Each exponent type's values: int32's every one here, int4's and an unsigned 2-bit's narrow.
    held = {jnp.int32: (-(2 ** 31), 2 ** 31 - 1), jnp.int4: (-8, 7), jnp.uint2: (0, 3)}
    with jax.enable_x64(new_val=dtype == jnp.float64):
        limits = jnp.finfo(dtype)
        exponents = np.arange(limits.minexp - 1, limits.maxexp)
        taken = {exponent: (low <= exponents) & (exponents <= high) for exponent, (low, high) in held.items()}
        found = {exponent: np.asarray(jax.jit(lambda n: exact_power2(n, dtype))(
            jnp.asarray(exponents[within], exponent))) for exponent, within in taken.items()}
    expected = np.asarray([0.0, *(2.0 ** int(n) for n in exponents[1:])], np.float64).astype(dtype)
    # A sub-byte format's value is held in a byte (ml_dtypes'): its storage's bits.
    stored = f"uint{8 * np.dtype(dtype).itemsize}"
    for exponent, within in taken.items():
        assert found[exponent].dtype == dtype, exponent
        np.testing.assert_array_equal(found[exponent].view(stored), expected[within].view(stored),
                                      err_msg=str(exponent))


@pytest.mark.parametrize(("dtype", "reach", "exponent"), [
    (jnp.float32, None, jnp.int32), (jnp.float32, TWO_FACTOR_REACH, jnp.int32),
    (jnp.float32, None, jnp.int8), (jnp.float32, TWO_FACTOR_REACH, jnp.int8), (jnp.float32, None, jnp.uint8),
    (jnp.float32, None, jnp.float32), (jnp.float64, None, jnp.int32), (jnp.bfloat16, None, jnp.int32),
    (jnp.float8_e4m3fn, None, jnp.int32), (jnp.float8_e5m2, TWO_FACTOR_REACH, jnp.int32)])
def test_a_power_of_two_scales_exactly_under_jit_at_every_exponent(dtype, reach, exponent):
    """`dew.nn.precision.power2` (the one owner of scaling by a power of two: a kernel template's, a scaled
    value's, an aligned sum's) scales by powers of two exactly wherever the operand and the result are
    normal values of its format (`x`'s, at least float32), compiled (where XLA computes `exp2` as an inexact
    `exp` and fuses a product of them into one `exp`, past the format), at every integral exponent its type
    holds past the format's range both ways against exact rational scaling, equal parts by default and a
    stated reach's two halves within it, operands at both ends of the normal range among them, an 8-bit
    float's in float32 (`at_least_fp32`, which no implicit promotion reaches; base review a7c5428ef F1); zero
    stays zero, and a result past the format is infinite."""
    from dew.nn.precision import at_least_fp32

    with jax.enable_x64(new_val=dtype == jnp.float64):
        wide = at_least_fp32(dtype)
        limits = np.finfo(wide)
        span = int(limits.maxexp - limits.minexp + limits.nmant) + 8 if reach is None else reach
        held = np.iinfo(exponent) if jnp.issubdtype(exponent, jnp.integer) else np.finfo(exponent)
        exponents = np.arange(max(-span, int(held.min)), min(span, int(held.max)) + 1)
        operands = [0.0, 0.5, 0.75, 1.0, -0.6, 1.0 + 2.0 ** -7, float(jnp.finfo(dtype).tiny),
                    -1.5 * 2.0 ** (jnp.finfo(dtype).maxexp - 2)]
        found = np.asarray(jax.jit(lambda x, k: power2(x[:, None], k[None, :], reach))(
            jnp.asarray(operands, dtype), jnp.asarray(exponents, exponent)))
    assert found.dtype == wide
    taken = np.asarray(np.asarray(operands, np.float64).astype(dtype), np.float64)
    exact = [[Fraction(float(x)) * Fraction(2) ** int(k) for k in exponents] for x in taken]
    normal = np.asarray([[value == 0 or limits.tiny <= abs(value) <= limits.max for value in row]
                         for row in exact])
    expected = np.asarray([[float(value) if normal[i, j] else 0.0 for j, value in enumerate(row)]
                           for i, row in enumerate(exact)], wide)
    np.testing.assert_array_equal(found[normal], expected[normal])
    np.testing.assert_array_equal(found[0], 0.0)
    past = np.asarray([[abs(value) > limits.max for value in row] for row in exact])
    assert np.all(np.isinf(found[past]))


@pytest.mark.parametrize("dtype", [np.float32, np.float64, jnp.bfloat16, jnp.float16, jnp.float8_e4m3fn,
                                   jnp.float8_e5m2])
def test_a_floats_raw_fields_are_its_bits(dtype):
    """`raw_fields` of a format's edge values of both signs, compiled: its bits as the unsigned integer of its
    width, its sign bit in place, its biased exponent and its fraction, each NumPy's reading of the same
    bits, and the three fields recompose the bits."""
    with jax.enable_x64(new_val=dtype == np.float64):
        values = edge_values(dtype)
        bits, sign, biased, fraction = (np.asarray(field)
                                        for field in jax.jit(raw_fields)(jnp.asarray(values)))
    limits = jnp.finfo(dtype)
    word = np.dtype(f"uint{limits.bits}")
    expected = values.view(word)
    assert {field.dtype for field in (bits, sign, biased, fraction)} == {word}
    np.testing.assert_array_equal(bits, expected)
    np.testing.assert_array_equal(sign, expected & word.type(1 << (limits.bits - 1)))
    # The exponent field's own width (`nexp`): E4M3's top binade holds finite values.
    np.testing.assert_array_equal(biased, (expected >> limits.nmant) & word.type((1 << limits.nexp) - 1))
    np.testing.assert_array_equal(sign | (biased << limits.nmant) | fraction, expected)

    if dtype in (np.float32, np.float64):
        with jax.enable_x64(new_val=dtype == np.float64):
            _, _, _, normalized, exponent = map(np.asarray, float_bits(jnp.asarray(values)))
        nonzero = values != 0
        wide = values.astype(np.float64)
        np.testing.assert_array_equal(exponent[nonzero], np.frexp(wide)[1][nonzero] - 1)
        significand = 1 + np.ldexp(normalized.astype(np.float64), -limits.nmant)
        rebuilt = np.copysign(np.ldexp(significand, exponent.astype(np.int64)), wide)
        np.testing.assert_array_equal(rebuilt[nonzero], wide[nonzero])


TWO_PI_SPLIT = (np.float32(6.2831855), np.float32(-1.7484555e-07))
"""2π as a float32 and the float32 nearest what it dropped: a constant a broadcast multiply reads."""


def _compensated_shapes():
    """The shapes an error-free transform's operand is made in under one jit, each a function of drawn
    `(x, y, z)` float32 rows: a two_product of a broadcast constant fed into a compensated sum (an angle less
    its whole turns, Mamba-3's, the shape that split one value into its exact and rounded readings), a
    two_product into a two_sum, a plain multiply by a broadcast constant into a two_sum, and one into a
    compensated sum's pair."""
    def turned(x, y, z):
        del y
        # The whole turns of the angle's float32 product, a stated rounding at every width (the exact
        # product of two float32 values rounded once is float32's own), so the float64 truth reduces by the
        # same ones.
        turns = jnp.floor((x * np.float32(1 / (2 * np.pi))).astype(jnp.float32).astype(x.dtype))
        whole, dropped = two_product(-turns, jnp.full_like(turns, TWO_PI_SPLIT[0]))
        return compensated_add((x, z * np.float32(2 ** -30)), (whole, dropped - turns * TWO_PI_SPLIT[1]))

    def product_into_sum(x, y, z):
        return two_sum(two_product(x, y)[0], z)

    def scaled_into_sum(x, y, z):
        del y
        return two_sum(x * jnp.full_like(x, TWO_PI_SPLIT[0]), z)

    def scaled_into_pair(x, y, z):
        return compensated_add((x * jnp.full_like(x, TWO_PI_SPLIT[0]), jnp.zeros_like(x)), (z, y * z))

    def multiplied_into_product(x, y, z):
        return two_product(x * y, z, bit_split=True)

    return {"turned": turned, "product into sum": product_into_sum, "scaled into sum": scaled_into_sum,
            "scaled into pair": scaled_into_pair, "multiplied into product": multiplied_into_product}


COMPENSATED_SHAPES = tuple(_compensated_shapes())
"""Each of `_compensated_shapes`' names, the cases every platform's cell runs."""


def compensated_primitives_hold_under_jit(shape: str) -> None:
    """`_compensated_shapes`' `shape` jitted, its pair's high and low parts each on par with its eager run's
    from float64 (check 1) on the process's default device: eagerly each operation is its own program,
    rounded on its own, the arithmetic an error-free transform is stated in; under jit a compiler that
    contracted a multiply into the sum reading it (an FMA, XLA's CPU and GPU) read the exact product where
    the transform's later steps read its rounded one, and the compensated sum lost what it carried (a turn's
    high part thousands of times its eager error on a CPU, 1.9e-6 off in Mamba-3). A contraction that only
    rounds a low part's own arithmetic once keeps the pair as exact as eager. The precision P0 of
    2026-11-18."""
    from arm_forms import as_given

    function = _compensated_shapes()[shape]

    def draw(seed):
        rng = np.random.default_rng([2026_1118, seed])
        return (jnp.asarray(rng.uniform(-3e4, 3e4, 4096), jnp.float32),
                jnp.asarray(rng.standard_normal(4096), jnp.float32),
                jnp.asarray(rng.standard_normal(4096) * 1e-3, jnp.float32))

    # The reference run as given, op by op (`as_given`); the gate compiles Dew's as its users do.
    assert_as_exact(function, as_given(function), draw, f"a compensated {shape} under jit", seeds=8)


@pytest.mark.tpu(reason="a TPU's XLA programs, which keep the error-free transforms' barrier")
@pytest.mark.parametrize("shape", COMPENSATED_SHAPES)
def test_a_compensated_primitive_under_jit_on_a_tpu_is_its_eager_arithmetic(shape):
    """`compensated_primitives_hold_under_jit` on a TPU, its XLA programs' (a compiled Pallas TPU kernel's
    body reads its operands as they are, Mosaic fencing no value: whether it keeps their multiply and add
    apart is row 7954's measure)."""
    compensated_primitives_hold_under_jit(shape)


PATHS = ("marked", "barriered")
"""The error-free transforms' two paths (row 8378): their arithmetic marked to round alone where the jaxlib
marks (`dew.nn.precision.rounding_alone`), or their operands behind a barrier (`dew._cache.BARRIERED`, which
the suite enters to run that path on a lane whose jaxlib marks)."""


def on_path(path: str):
    """The block run on `path` (`PATHS`): the barrier path entered, the marked one as the process runs."""
    from dew import _cache

    return _cache.BARRIERED(new_value=True) if path == "barriered" else contextlib.nullcontext()


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("shape", COMPENSATED_SHAPES)
def test_a_compensated_primitive_under_jit_is_its_eager_arithmetic(shape, path):
    """`compensated_primitives_hold_under_jit` on the CPU (a GPU's in tests/test_gpu_numerics.py), on each
    path (`PATHS`)."""
    with on_path(path):
        compensated_primitives_hold_under_jit(shape)
