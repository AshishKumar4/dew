"""Models' own dtype and attention fields, and the arithmetic their kernels honor."""

from fractions import Fraction
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from low_precision_support import edge_values
from reference_error import assert_as_exact, dot_precisions

from dew.nn.attention import scaled_dot_product_attention
from dew.nn.float_bits import binade_of, lowered_rounded, raised_exactly
from dew.nn.kernels import generation
from dew.nn.precision import Numerics, exact_products, float64_sum, two_product

BF16_QKV = (1, 4, 2, 8)  # [B, S, H, D]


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

    from dew.nn.precision import correctly_rounded_divide

    correctly_rounded_divide = divide or correctly_rounded_divide
    numerator, denominator = division_edges()
    # A finite nonzero operand, a subnormal one too: its quotient its value's (row 13163).
    valued = (numerator != 0) & np.isfinite(numerator) & (denominator != 0) & np.isfinite(denominator)
    # Programs with no check-1 site, each prepared as an arm is in a GPU tier part (`ahead_arm`), every one
    # run before any is judged: a prepare's arm gives zeros.
    actual = np.asarray(ahead_arm(jax.jit(correctly_rounded_divide), EDGES + divider)(numerator, denominator))
    # A constant divisor, which XLA takes as a product by its rounded reciprocal (on a CPU and a GPU alike),
    # so the first quotient is off and the correction and the last move decide: the edges' normal numerators
    # over divisors just below a power of two, odd ones and the ones the callers divide by.
    held = numerator[(np.abs(numerator) >= np.finfo(np.float32).tiny) & np.isfinite(numerator)]
    divisors = [np.array(bits, np.uint32).view(np.float32) for bits in (
        0x3FFFFFFF, 0x3F7FFFFF, 0x40400000, 0x42FE0000, 0x43E00000, 0x3F400000, 0x7F000000, 0x00800000)]
    quotients = [np.asarray(ahead_arm(jax.jit(lambda values, divisor=divisor: correctly_rounded_divide(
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
"""XLA:GPU's own fp32 division, approximate (`div.full`), which a run naming its backend options keeps
(`dew._devices.divide_exactly`)."""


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


HIGHEST = (jax.lax.Precision.HIGHEST, jax.lax.Precision.HIGHEST)


def assert_configured_products(precisions, vocab: int | None = None) -> None:
    """Every product at JAX's configured precision (`jax_default_matmul_precision`, ledger 2500), none
    pinned at HIGHEST, which JAX's default runs on a GPU in TF32 at 2.8 times the speed, but a float32
    vocabulary head's, over an operand `vocab` wide, which states IEEE float32
    (`dew.nn.precision.exact_float32`). A product stating its own dot algorithm (a bf16 head's) is its
    own."""
    assert precisions
    off = [(precision, dtype, shapes) for precision, dtype, shapes in precisions
           if (precision == HIGHEST) != (dtype == jnp.float32 and any(vocab in shape for shape in shapes))]
    assert not off, off


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16])
@pytest.mark.parametrize("precision", [None, jax.lax.Precision.HIGHEST])
def test_xla_attention_multiplies_at_jax_s_configured_precision_or_a_stated_one(dtype, precision):
    """'xla' attention multiplies at JAX's configured precision where the caller states none, float32
    queries as bf16 ones, and every product at HIGHEST where it states that, on whichever path
    computes it: at HIGHEST, or at the dot algorithm of its 16-bit operands' own exact products with fp32
    sums (jax.nn's BF16_BF16_F32 for a bf16 query's logits), which computes HIGHEST for them
    (`exact_products`)."""
    query, key, value = (part.astype(dtype) for part in
                         jax.random.normal(jax.random.key(1), (3, *BF16_QKV), jnp.float32))
    precisions = dot_precisions(lambda q, k, v: scaled_dot_product_attention(
        q, k, v, implementation="xla", precision=precision), query, key, value)
    if precision is None:
        assert_configured_products(precisions)
    else:
        assert precisions and all(stated == HIGHEST or (isinstance(stated, jax.lax.DotAlgorithmPreset)
                                                        and exact_products(stated, operands))
                                  for stated, operands, _ in precisions)


@pytest.mark.tpu(reason="a TPU flushes subnormal floats, which a CPU keeps")
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16], ids=str)
def test_softplus_keeps_its_tail_on_a_tpu(dtype):
    """Dew's softplus near x = -87 on a TPU, which flushes subnormals: `y = e^x` is a normal float there and
    half of it is not, so a series whose leading term doubled `y / (2 + y)` was zero where float64's softplus
    is a normal float (5895 of 65536 fp32 points over [-87.3, -80] on a v5e, Main's tail review); its
    leading term `y / (1 + y / 2)` is never zero there, and the softplus is on par with JAX's from float64
    (check 1)."""
    from dew.nn import precision

    def draw(seed):
        x = np.random.default_rng(seed).uniform(-87.3, -80.0, 4096).astype(np.float32)
        return (jnp.asarray(x, dtype),)

    (x,) = draw(0)
    normal = np.log1p(np.exp(np.asarray(x, np.float64))) >= float(jnp.finfo(dtype).tiny)
    assert not np.any(np.asarray(jax.jit(precision.softplus)(x))[normal] == 0)
    assert_as_exact(jax.jit(precision.softplus), jax.jit(jax.nn.softplus), draw, f"softplus's tail {dtype}",
                    seeds=8)


def test_a_routes_declaration_is_the_runs_configured_precision_where_the_call_states_none():
    """A run's configured product precision (`Numerics.matmul`, `run_precision`) is each route's declaration
    where a call states none (`dew.nn.precision.effective_precision`): attention hands a call to the
    reference path, which honours it, where whole products of its dtype do not compute the run's
    (`exact_products`: an algorithm narrowing them; a 16-bit or fp32 query at 'highest' keeps the fused
    routes, which multiply whole); a native recurrence keeps an
    fp32 product whole at 'highest' whatever the forms (`rounds_products`), the ports, whose fp32 products
    are TF32 where Triton runs them, take no fp32 call there (off a GPU they interpret, exact under any
    declaration), and the template takes none under an algorithm that narrows its
    operands, each handing the call to XLA, which computes the declaration; a dilated depthwise
    convolution's exact forms take a declaration of exact products alone, not one narrowing the operands;
    and Muon's iteration multiplies in its fast forms in bfloat16 for a 16-bit compute dtype
    (`iteration_dtype`: bf16-mixed's measured default, and 16-mixed's, whose float16 would divide a zero
    update by a zero norm) and in the compute dtype otherwise, float32 under 32-true and float64 under a
    float64 run."""
    from dew.newton_schulz import ns_operands
    from dew.nn import precision
    from dew.nn.attention import reference_only
    from dew.nn.kernels import recurrence_chunk
    from dew.nn.precision import Dtypes

    def admits(supports, dtype) -> bool:
        requirement = next(one for one in supports if one.code == "precision")
        return requirement.analysis(SimpleNamespace(dtype=np.dtype(dtype))) is None

    query = jnp.ones((1, 4, 2, 8), jnp.float32)
    ports = (recurrence_chunk.PORT_SUPPORTS, recurrence_chunk.SSD_SUPPORTS)
    # The suite's lanes configure 'highest' (lane_environment); the run here declares the default.
    with generation.run_precision(Numerics("32-true")), jax.default_matmul_precision("default"):
        assert not reference_only(query, None, None, force_fp32_for_softmax=True)
        assert precision.rounds_products() and recurrence_chunk.fast_rounding(jnp.float32)
        assert all(admits(supports, np.float32) for supports in (*ports, recurrence_chunk.TEMPLATE_SUPPORTS))
    with generation.run_precision(Numerics("32-true", matmul="highest")):
        assert not reference_only(query, None, None, force_fp32_for_softmax=True)
        assert not reference_only(query.astype(jnp.bfloat16), None, None, force_fp32_for_softmax=True)
        assert precision.effective_precision(None) == "highest"
        assert not precision.rounds_products() and not recurrence_chunk.fast_rounding(jnp.float32)
        # A 16-bit call's rounded numbers are its intermediates', mamba_ssm's and fla's, its products whole
        # at any precision: the run's fast forms take them at 'highest' too, and its accurate ones never.
        assert recurrence_chunk.fast_rounding(jnp.bfloat16)
        assert recurrence_chunk.chunk_rounding(delta=True, dtype=jnp.bfloat16)
    with generation.run_precision(Numerics("32-true", forms="accurate", matmul="default")):
        assert not recurrence_chunk.fast_rounding(jnp.bfloat16)
        # Where CUDA Triton runs the ports, their fp32 products are TF32; off one they interpret, exact under
        # any declaration (`recurrence_chunk._port_precision`).
        with generation.assumed("sm90"):
            assert not any(admits(supports, np.float32) for supports in ports)
            assert all(admits(supports, jnp.bfloat16) for supports in ports)
        assert generation.cuda_at_least(8, 0) or all(admits(supports, np.float32) for supports in ports)
        assert admits(recurrence_chunk.TEMPLATE_SUPPORTS, np.float32)
    with generation.run_precision(Numerics("32-true", matmul="TF32_TF32_F32")):
        assert reference_only(query, None, None, force_fp32_for_softmax=True)
        assert not admits(recurrence_chunk.TEMPLATE_SUPPORTS, np.float32)
    # The TPU scan and the selective template widen a 16-bit call's operands and multiply them in fp32,
    # which bf16 parts narrow.
    widening = (recurrence_chunk.TPU_SCAN_SUPPORTS, recurrence_chunk.SELECTIVE_SUPPORTS)
    with generation.run_precision(Numerics("32-true", matmul="BF16_BF16_F32")):
        assert not any(admits(supports, jnp.bfloat16) for supports in widening)
    with generation.run_precision(Numerics("32-true", matmul="highest")):
        assert all(admits(supports, jnp.bfloat16) for supports in widening)
    tf32 = jax.lax.DotAlgorithmPreset.TF32_TF32_F32
    assert precision.exact_products(None, jnp.float32)
    assert precision.exact_products(jax.lax.Precision.HIGHEST, jnp.float32)
    assert precision.exact_products(jax.lax.DotAlgorithmPreset.BF16_BF16_F32, jnp.bfloat16)
    assert not precision.exact_products(tf32, jnp.float32)
    assert not precision.exact_products(jax.lax.DotAlgorithmPreset.BF16_BF16_F32, jnp.float32)
    for numerics, dtype in ((Numerics(), jnp.bfloat16), (Numerics("16-mixed"), jnp.bfloat16),
                            (Numerics("32-true"), jnp.float32),
                            (Numerics(forms="accurate"), jnp.float32),
                            (Numerics(Dtypes(compute="float64")), jnp.float64)):
        with generation.run_precision(numerics):
            assert ns_operands(jnp.float32) == jnp.dtype(dtype), numerics


def test_a_float64_sum_widens_its_subnormal_operands_exactly():
    """`float64_sum`, Dew's wide CPU arithmetic's sum, of fp32 operands below the least normal: `2^-149 2^127`
    and `(2^-126 - 2^-149) 2^127` taken in float64 and rounded once to fp32, `2^-22` and `2 - 2^-22`, where
    widened by a cast XLA:CPU flushed them and each product was 0 (rows 8966, 9780)."""
    lhs = jnp.asarray(np.asarray([[1], [0x7FFFFF]], np.uint32).view(np.float32))
    found = float64_sum(jnp.matmul, lhs, jnp.asarray([[2.0 ** 127]], jnp.float32), dtype=jnp.float32)
    assert found.dtype == jnp.float32
    np.testing.assert_array_equal(np.asarray(found), np.float32([[2.0 ** -22], [2.0 - 2.0 ** -22]]))


def _ones(digits: int, exponent: int) -> float:
    """A float of `digits` significant bits all ones, times `2^exponent`."""
    return (2 ** digits - 1) / 2 ** (digits - 1) * 2.0 ** exponent


@pytest.mark.parametrize(("dtype", "left", "right"), [
    (jnp.float32, _ones(24, 60), _ones(24, 59) - 2.0 ** (59 - 22)),
    (jnp.float64, _ones(53, 500), _ones(53, 499) - 2.0 ** (499 - 51)),
    (jnp.float64, _ones(53, 1023), _ones(53, -1) - 2.0 ** (-1 - 51)),
    (jnp.float16, _ones(11, 15), _ones(11, -1) - 2.0 ** (-1 - 9)),
    (jnp.bfloat16, _ones(8, 60), _ones(8, 59) - 2.0 ** (59 - 6)),
    (jnp.float64, _ones(53, 511), _ones(53, 511)),
    (jnp.float16, _ones(11, 7), _ones(11, 7)),
], ids=["fp32 edge", "float64 edge", "float64 top", "float16 top", "bfloat16 edge", "float64 top product",
        "float16 top product"])
def test_an_exact_product_at_a_dtypes_edge_keeps_its_residual(dtype, left, right):
    """`precision.two_product`'s range-safe split (`bit_split`) at the top of each dtype's range, its
    operands' significands all ones (and two less): their product and its residual sum to the exact
    rational product, a product in the top binade's too.
    A Veltkamp split multiplies by `2^(p/2) + 1` first and overflows to NaN (past 2^115 in fp32, 2^996 in
    float64; base reviews 9bc4326dd F1, 1fe546a10 F1); an odd significand's truncated cut left its low parts'
    product past `p` bits, rounded (float64's 27 and 26 bits; the precision owner's review); the top binade's
    rounded cut carried past the largest float, and two cuts rounded up a product in it ((2 - 2^-52)
    2^511 squared, 255.875 squared in float16: train 1018's review F1)."""

    with jax.enable_x64(new_val=dtype == jnp.float64):
        a, b = jnp.asarray(left, dtype), jnp.asarray(right, dtype)
        product, residual = two_product(a, b, bit_split=True)
        exact = Fraction(float(a)) * Fraction(float(b))
        assert Fraction(float(product)) + Fraction(float(residual)) == exact


def test_a_raise_and_lowering_by_powers_of_two_are_ieee_from_the_bits_on_a_flushing_cpu():
    """On XLA's CPU, whose fp32 multiply flushes a subnormal operand and result (row 4023):
    `dew.nn.float_bits.raised_exactly` is `x * 2^k` and `lowered_rounded` `x * 2^-k` rounded once to nearest
    even, bitwise numpy's IEEE `ldexp`, across every binade, subnormals both ways, at shifts 0 to 300, zero
    kept zero; and `binade_of` is `floor(log2|x|)`, -1024 at zero, int32 (row 6302's finish,
    `algebra.quotient`, and an initial state's gradient)."""
    values = edge_values(np.float32)
    # The largest int32 shift among them: lowered by it every value is a zero, no exponent's sum wrapping (row
    # 11807's review: a wrapped sum made it the least normal).
    shifts = np.asarray([0, 1, 2, 23, 24, 25, 63, 64, 126, 127, 149, 150, 151, 252, 300, 2**31 - 1], np.int32)
    on_cpu = jax.devices("cpu")[0]
    x, k = (jax.device_put(each, on_cpu) for each in (values[:, None], shifts[None, :]))
    lowered = np.asarray(jax.jit(lowered_rounded)(x, k))
    rounded = np.ldexp(values[:, None], -shifts[None, :]).astype(np.float32)
    np.testing.assert_array_equal(lowered.view(np.uint32), rounded.view(np.uint32))
    raised = np.asarray(jax.jit(raised_exactly)(x, k[:, :-1]))
    assert raised.dtype == np.float32
    exact = np.ldexp(values[:, None].astype(np.float64), shifts[None, :-1])
    held = np.abs(exact) <= np.finfo(np.float32).max
    expected = exact[held].astype(np.float32)
    np.testing.assert_array_equal(raised[held].view(np.uint32), expected.view(np.uint32))
    binades = np.asarray(jax.jit(binade_of)(jax.device_put(values, on_cpu)))
    assert binades.dtype == np.int32
    nonzero = values != 0
    np.testing.assert_array_equal(binades[nonzero],
                                  np.floor(np.log2(np.abs(values[nonzero].astype(np.float64)))).astype(np.int32))
    np.testing.assert_array_equal(binades[~nonzero], -1024)
