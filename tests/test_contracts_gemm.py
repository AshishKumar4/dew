"""Float-range and nested-derivative contracts of the products' seams: embedding lookups, bf16 and wide CPU
products, the grouped GEMM and its portable projection, the GEMM prologue and transposed hooks, a stored
expert primal and a router's report of its differentiation, the frozen FP8 product, the quantized
convolution, a broadcast summing its gradient wide (ledger 2641; the harness is tests/contract_support.py)."""

import contextlib
import functools
import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from contract_support import (
    EDGES,
    FORWARD_ORDERS,
    INTERPRETED_REMAT,
    assert_contract,
    assert_drawn_contract,
    normal_draw,
)
from reference_error import Followed, Rounded, as_given, assert_as_exact, widened

from dew.nn import precision
from dew.nn.blocks import table_rows
from dew.nn.kernels import formats, gemm, generation, low_rank, projections
from dew.nn.kernels.symmetric import symmetric_gram, symmetric_polynomial


@pytest.mark.parametrize("edge", EDGES)
def test_an_embedding_lookup_holds_every_order(edge):
    """`blocks.table_rows` (a gather whose reverse mode sums each token's cotangent into its row, row
    1869): every order runs in the table, the ids not differentiable, and each is finite wherever float64
    is a normal float32."""
    (table,) = normal_draw(1869, (11, 6), scale=EDGES[edge])
    ids = jnp.asarray([[0, 3, 3, 10], [7, 0, 2, 2]], jnp.int32)
    (direction,) = normal_draw(1870, table.shape, scale=EDGES[edge])
    (cotangent,) = normal_draw(1871, (2, 4, 6))
    assert_contract(lambda table: table_rows(table, ids, table.dtype), (table,), (direction,), cotangent,
                    f"an embedding lookup {edge}")


@pytest.mark.parametrize("edge", EDGES)
def test_a_grouped_gemm_holds_every_order(edge):
    """The GEMM template's grouped product (`gemm.gemm`, its custom derivative through
    `generation.linear_tangent`): every order runs in the rows and the matrices, the group sizes not
    differentiable, finite wherever float64 is a normal float32 and wherever the plain grouped product is
    (each row's product with its group's matrix, by a mask, its float64 run the truth), at values whose
    products near float32's ends."""
    sizes = jnp.asarray([3, 0, 5], jnp.int32)
    groups = jnp.repeat(jnp.arange(3), sizes, total_repeat_length=8)
    def inputs(seed: int, scale: float) -> tuple:
        # Each stream salted apart (`normal_draw`'s salt): one seed's cotangent is no other's input.
        (cotangent,) = normal_draw([148, seed], (8, 4))
        return (normal_draw([146, seed], (8, 16), (3, 16, 4), scale=scale),
                normal_draw([147, seed], (8, 16), (3, 16, 4), scale=scale), cotangent)

    def grouped(rows, matrices):
        return gemm.gemm(rows, matrices, sizes, out_dtype=rows.dtype)

    def plain(rows, matrices):
        return jnp.einsum("rg,rk,gkn->rn", jax.nn.one_hot(groups, 3, dtype=rows.dtype), rows, matrices)

    assert_drawn_contract(grouped, inputs, EDGES[edge], f"a grouped GEMM {edge}", truth_fn=plain,
                          plain_fn=plain)


@pytest.mark.parametrize("edge", EDGES)
def test_a_normed_product_holds_every_order(edge):
    """A pre-norm's RMS norm and its projection as one product (`normed_product`, its derivative the norm's
    and the projection's through `generation.linear_tangent`), each family's rounding order: every order
    runs in the rows, the norm's weight and the matrix, finite wherever float64 is a normal float32 and
    wherever the plain norm times the matrix is, at values whose products near float32's ends."""
    from dew.nn.kernels.normed_product import normed_product

    def inputs(seed: int, scale: float) -> tuple:
        (cotangent,) = normal_draw([151, seed], (6, 4))
        return (normal_draw([149, seed], (6, 16), (16,), (16, 4), scale=scale),
                normal_draw([150, seed], (6, 16), (16,), (16, 4), scale=scale), cotangent)

    for offset, after_cast in ((False, True), (True, False)):
        def fused(rows, scale, matrix, offset=offset, after_cast=after_cast):
            return normed_product(rows, scale, matrix, epsilon=1e-6, scale_offset=offset,
                                  scale_after_cast=after_cast, out_dtype=rows.dtype)

        def plain(rows, scale, matrix, offset=offset):
            wide = rows.astype(jnp.result_type(rows.dtype, jnp.float32))
            normed = wide * jax.lax.rsqrt(jnp.mean(wide * wide, axis=-1, keepdims=True) + 1e-6)
            return (normed * (1 + scale if offset else scale)) @ matrix

        assert_drawn_contract(fused, inputs, EDGES[edge],
                              f"a normed product ({'1 + w' if offset else 'w'}) {edge}", truth_fn=plain,
                              plain_fn=plain)


@pytest.mark.parametrize("edge", EDGES)
def test_an_adapted_product_holds_every_reverse_order(edge):
    """`low_rank.low_rank` (LoRA's adapted product as one product over the depth its rank extends, its custom
    VJP declared through `derivatives.declared_derivative`): every reverse order, under a nested jit and a
    scan, in the rows, the kernel and both factors, finite wherever float64 is a normal float32 and wherever
    the plain adapted product (`x·W + s·(x·A)·B`, its float64 run the truth) is, at values whose products near
    float32's ends. It takes no forward order yet: a custom VJP has none (row 1304; the appended pair walked
    in place brings one)."""
    shapes = ((8, 16), (16, 12), (16, 4), (4, 12))
    primals = normal_draw(1304, *shapes, scale=EDGES[edge])
    direction = normal_draw(1305, *shapes, scale=EDGES[edge])
    (cotangent,) = normal_draw(1306, (8, 12))

    def adapted(rows, kernel, a, b):
        return low_rank.low_rank(rows, kernel, a, b, 0.5, out_dtype=rows.dtype)

    def plain(rows, kernel, a, b):
        return rows @ kernel + 0.5 * ((rows @ a) @ b)

    assert_contract(adapted, primals, direction, cotangent, f"an adapted product {edge}", truth_fn=plain,
                    plain_fn=plain, without=FORWARD_ORDERS)


@pytest.mark.parametrize("edge", EDGES)
def test_an_mxfp8_projection_holds_every_reverse_order(edge):
    """`projections.mxfp8_projection` (the MXFP8 recipe, its custom VJP the recipe's own MX products, declared
    as a surrogate): every reverse order, under a nested jit and a scan, in the rows and the matrices, finite
    wherever float64 is a normal float32 and wherever the recipe's own fp32 sums are (tests/mx_matrix.py's
    `recipe_truth`, its float64 run the truth: a value quantized can round up past float32's largest where the
    unquantized one does not), at values whose products near float32's ends (row 2513). It takes no forward
    order: a custom VJP has none."""
    import mx_matrix

    group_blocks = jnp.asarray([1, 0, 1], jnp.int32)
    primals = normal_draw(2519, (256, 128), (3, 128, 128), scale=EDGES[edge])
    direction = normal_draw(2520, (256, 128), (3, 128, 128), scale=EDGES[edge])
    (cotangent,) = normal_draw(2521, (256, 128))

    def recipe(rows, matrices):
        return projections.mxfp8_projection(rows, matrices, group_blocks, out_dtype=rows.dtype)

    assert_contract(recipe, primals, direction, cotangent, f"an mxfp8 projection {edge}",
                    truth_fn=mx_matrix.recipe_truth(group_blocks),
                    plain_fn=mx_matrix.recipe_truth(group_blocks, jnp.float32), without=FORWARD_ORDERS)


@pytest.mark.parametrize("edge", EDGES)
def test_an_nvfp4_projection_holds_every_reverse_order(edge):
    """`projections.nvfp4_projection` (the NVFP4 recipe, its custom VJP the recipe's own NVFP4 products,
    declared as a surrogate): every reverse order, under a nested jit and a scan, in the rows and the
    matrices, finite wherever float64 is a normal float32 and wherever the recipe's own fp32 sums are
    (`mx_matrix.recipe_truth` of `formats.NvFp4Block`, its float64 run the truth), at values whose products
    near float32's ends (row 2513). It takes no forward order: a custom VJP has none."""
    import mx_matrix

    group_blocks = jnp.asarray([1, 0, 1], jnp.int32)
    primals = normal_draw(2522, (256, 128), (3, 128, 128), scale=EDGES[edge])
    direction = normal_draw(2523, (256, 128), (3, 128, 128), scale=EDGES[edge])
    (cotangent,) = normal_draw(2524, (256, 128))

    def recipe(rows, matrices):
        return projections.nvfp4_projection(rows, matrices, group_blocks, out_dtype=rows.dtype)

    truth = functools.partial(mx_matrix.recipe_truth, group_blocks, quantized=mx_matrix.nvfp4_values)
    assert_contract(recipe, primals, direction, cotangent, f"an nvfp4 projection {edge}", truth_fn=truth(),
                    plain_fn=truth(jnp.float32), without=FORWARD_ORDERS)


def _swiglu(gate, up):
    return jax.nn.silu(gate) * up


GROUPS = np.asarray([3, 0, 5], np.int32)
"""A grouped product's sizes: eight rows, an empty middle expert. Kept on the host so the GPU model
flow can import this module while its default device is compile-only."""


def masked_grouped_product(rows, matrices):
    """Each row's product with its group's matrix (`GROUPS`), by a mask: the grouped product as written."""
    groups = jnp.repeat(jnp.arange(3), GROUPS, total_repeat_length=8)
    return jnp.einsum("rg,rk,gkn->rn", jax.nn.one_hot(groups, 3, dtype=rows.dtype), rows, matrices)


@jax.custom_vjp
def straight_through(scores):
    """A score hook through a custom VJP entry by entry: a rounding to bfloat16 whose cotangent passes
    unchanged."""
    return scores.astype(jnp.bfloat16).astype(scores.dtype)


straight_through.defvjp(lambda scores: (straight_through(scores), None), lambda _, cotangent: (cotangent,))


def rms_producer(lhs, scale):
    """An RMS norm as a GEMM's producer writes it: the operand over its root mean square, times its scale."""
    return lhs * jax.lax.rsqrt(jnp.mean(jnp.square(lhs), axis=-1, keepdims=True) + 1e-6) * scale


def softly_rectified(scores):
    """A score hook through a custom derivative entry by entry (jnp.logaddexp's)."""
    return jnp.logaddexp(scores, 0.5 * scores)


FLOAT32_LARGEST = float(np.finfo(np.float32).max)
EXTREME_COTANGENTS = {"balanced": ([0.0, 0.0], [2.0**127, -(2.0**127)]),
                      "unequal": ([0.0, -1.0], [-3 * 2.0**126, 3 * 2.0**126]),
                      "three experts": ([0.0, 0.0, -16.0], [FLOAT32_LARGEST, FLOAT32_LARGEST, 3 * 2.0**126]),
                      "a pivot at the largest": ([0.0, 0.0], [FLOAT32_LARGEST, 3 * 2.0**103]),
                      "an expert no probability reaches": ([0.0, 0.0, -16.0, -1e4],
                                                           [FLOAT32_LARGEST, FLOAT32_LARGEST, 3 * 2.0**126,
                                                            -FLOAT32_LARGEST])}
"""Logits and a cotangent near float32's largest at which a softmax's pullback overflowed before its result
came back in range: at balanced logits through the top class's correction, at unequal ones through centering,
over three experts through the weighted mean (theme 75's review); a TwoSum against a pivot at the largest, and
a weighted mean past the range beside an expert no probability reaches (theme 76b's review)."""


def _softmax(name: str):
    """A softmax of Dew's whose derivative is `categorical.softmax_tangent`'s: a router's or a loss's."""
    from dew.nn import categorical, moe

    return moe.expert_softmax if name == "expert" else categorical.probabilities


def test_a_softmaxs_second_derivative_reads_no_direction_at_a_class_no_probability_reaches():
    """A softmax at logits `[0, -1, -inf]` differentiated twice, along `[1, 0, 0]` and along `[2^-40, 0, d]`:
    the third class, which no probability reaches, moves nothing whatever its direction `d`, `2^127` and zero
    alike, bit for bit, and the first class's second derivative `p0 (1 - p0) (1 - 2 p0) 2^-40` is no zero,
    where the masked class's binade normalized the reached `2^-40` away."""
    from dew.nn import categorical

    logits = jnp.asarray([[0.0, -1.0, -jnp.inf]], jnp.float32)
    moving = jnp.asarray([[1.0, 0.0, 0.0]], jnp.float32)

    def tangent(z):
        return jax.jvp(categorical.probabilities, (z,), (moving,))[1]

    def second(along):
        return jax.jvp(tangent, (logits,), (along,))[1]

    large, still = (np.asarray(jax.jit(second)(jnp.asarray([[2.0 ** -40, 0.0, masked]], jnp.float32)))
                    for masked in (2.0 ** 127, 0.0))
    np.testing.assert_array_equal(large, still)
    assert still[0, 0] != 0, still


def test_a_softmaxs_second_derivative_keeps_a_small_direction_beside_large_ones_that_vanish():
    """A softmax at four equal logits differentiated along `[1, -1, 0, 0]` and along `[2^-40, 0, 2^127,
    -2^127]`, whose large entries meet no change of the first direction: `[2^-43, 0, -2^-44, -2^-44]`, bit
    for bit, the small entry's share, where the large ones' binade flushed it and left zero."""
    from dew.nn import categorical

    logits = jnp.zeros((1, 4), jnp.float32)
    moving = jnp.asarray([[1.0, -1.0, 0.0, 0.0]], jnp.float32)
    along = jnp.asarray([[2.0 ** -40, 0.0, 2.0 ** 127, -(2.0 ** 127)]], jnp.float32)

    def tangent(z):
        return jax.jvp(categorical.probabilities, (z,), (moving,))[1]

    second = jax.jit(lambda z: jax.jvp(tangent, (z,), (along,))[1])(logits)
    np.testing.assert_array_equal(np.asarray(second),
                                  np.float32([[2.0 ** -43, 0.0, -(2.0 ** -44), -(2.0 ** -44)]]))


def test_a_softmaxs_tangent_differentiated_in_its_direction_keeps_its_logits_derivative():
    """`probabilities`' tangent at logits `[0, -1]` differentiated in its direction along `C = [-3 2^126, 3
    2^126]` and pulled back in the logits along the first: row 14098's reverse over reverse by another order
    of the same second derivative, finite and bit for bit the pullback of `C`'s own gradient in the logits,
    where the direction's derivative read the probabilities alone and their cotangent past the range made it
    NaN."""
    from dew.nn import categorical

    logits = jnp.asarray([[0.0, -1.0]], jnp.float32)
    seed = jnp.zeros((1, 2), jnp.float32)
    large = jnp.asarray([[-3 * 2.0 ** 126, 3 * 2.0 ** 126]], jnp.float32)
    first = jnp.asarray([[1.0, 0.0]], jnp.float32)

    def directed(z):
        return jax.jvp(lambda s: jax.jvp(categorical.probabilities, (z,), (s,))[1], (seed,), (large,))[1]

    def pulled(z):
        return jax.vjp(categorical.probabilities, z)[1](large)[0]

    found = np.asarray(jax.jit(lambda z: jax.vjp(directed, z)[1](first)[0])(logits))
    plain = np.asarray(jax.jit(lambda z: jax.vjp(pulled, z)[1](first)[0])(logits))
    assert np.all(np.isfinite(found)), found
    np.testing.assert_array_equal(found, plain)


SMALL_BESIDE_LARGE = {
    "beside unreached experts": ([0.0, 0.0, -1e4, -1e4], [2.0**-122, -(2.0**-122), 2.0**126, -(2.0**126)],
                                 [2.0**-123, -(2.0**-123), 0, 0]),
    "beside a large pivot": ([0.0, 0.0, 0.0, 0.0], [2.0**100, -(2.0**100), 1.0, -1.0],
                             [2.0**98, -(2.0**98), 0.25, -0.25]),
    "beside a large pivot, a mean of their own": ([0.0, 0.0, 0.0, 0.0],
                                                  [2.0**70, -(2.0**70), 2.0**44, 2.0**44],
                                                  [2.0**68, -(2.0**68), 2.0**41, 2.0**41]),
    "beside differences past the range": ([0.0, 0.0, 0.0, 0.0, -1e4],
                                          [2.0**127, -(2.0**127), 2.0**-122, -(2.0**-122), -(2.0**127)],
                                          [2.0**125, -(2.0**125), 2.0**-124, -(2.0**-124), 0]),
    "beside a scaled mean, a mean of their own": ([0.0, 0.0, 0.0, 0.0],
                                                  [2.0**127, -(2.0**127), 2.0**-123, 2.0**-123],
                                                  [2.0**125, -(2.0**125), 2.0**-126, 2.0**-126]),
    "beside a scaled mean, low limbs of their own": ([0.0, 0.0, 0.0, 0.0],
                                                     [2.0**127, -(2.0**127), 2.0**-122, 2.0**-122],
                                                     [2.0**125, -(2.0**125), 2.0**-125, 2.0**-125]),
    "beside a zero pivot": ([0.0, 0.0, 0.0, 0.0], [0.0, 2.0**127, -(2.0**127), 2.0**-122],
                            [-3 * 2.0**-126, 2.0**125, -(2.0**125), 3 * 2.0**-126]),
    "cancelling across sizes": ([0.0] * 8, [0.0, 2.0**125, -(2.0**124), -(2.0**124), 1.0, 0.0, 0.0, 0.0],
                                [-1 / 16, 2.0**122, -(2.0**121), -(2.0**121), 7 / 64, *[-1 / 64] * 3]),
    "balanced near the largest": ([0.0, 0.0], [2.0**127, -(2.0**127)], [2.0**126, -(2.0**126)]),
    "beside a mean's cancelling limbs": (
        [0.0] * 8, [2.0**60, 2.0**37 - 2.0**60, -(2.0**36), -(2.0**36), 256.0, -256.0, 0, 0],
        [2.0**57, 2.0**34 - 2.0**57, -(2.0**33), -(2.0**33), 32.0, -32.0, 0, 0]),
    "beside a mean's low limbs": (
        [0.0] * 8, [2.0**60, -(2.0**60), *[2.0**35] * 5, 3 * 2.0**35 + 2.0**14],
        [2.0**57 - 2.0**33, -(2.0**57), *[-256.0] * 5, 2.0**33 + 2048])}
"""Logits, a direction or cotangent whose row holds small entries beside large ones, and the derivative it
takes exactly: at classes no probability reaches beside entries near float32's largest; at four equal
probabilities beside a pivot of 2^100, and beside one of 2^70 whose small entries make a mean of their own;
beside differences to the pivot past the range, beside a mean whose small entries make a mean of their own,
and beside a zero pivot (its own entry the others' rounded sum negated, so the row sums to zero); and
PyTorch's backward at two balanced logits."""


LINEAR_EDGES = {"normal": 1.0, "near the largest": 2.0**122, "near the least normal": 2.0**-122}
"""The scales at which a product linear in one operand (the other a fixed unit draw) nears float32's ends: its
sums of sixteen products near the largest and the least normal, where `EDGES`' scale an operand by the square
root of each."""


def int8_round_trip(values, kept: int, codes=None, met: "Int8Roundings | None" = None):
    """`values` quantized to int8 and back as Qwix's absmax calibration has it: one scale per index of axis
    `kept` (an activation's example, a kernel's output feature), the absolute maximum over the rest over
    127.5, 1 where that is below the root of its dtype's least normal (Qwix's guard), the codes rounded and
    clipped to int8's, or `codes` given (a followed truth's: an arm's decisions); the quotients rounded and
    the codes made, met (`met`) where given. The codes take no derivative and the scale its own, as Qwix
    computes them: neither holds the scale from differentiation."""
    over = tuple(axis for axis in range(values.ndim) if axis != kept)
    scale = jnp.max(jnp.abs(values), axis=over, keepdims=True) / 127.5
    scale = jnp.where(scale < jnp.sqrt(jnp.finfo(scale.dtype).tiny), 1, scale)
    if codes is None:
        quotients = values / scale
        codes = jnp.clip(jnp.round(quotients), -128, 127).astype(jnp.int8)
        if met is not None:
            met.met(quotients, codes)
    return jax.lax.stop_gradient(jnp.asarray(codes).astype(values.dtype)) * scale


class Int8Roundings:
    """The int8 roundings a run executed, each its quotients and codes as its program computed them, met on
    the host (`jax.debug.callback`) in execution order: an arm's rounding inputs and decisions at a site of
    followed roundings (`assert_as_exact`'s `followed`)."""

    def __init__(self):
        self.calls: list[tuple[np.ndarray, np.ndarray]] = []

    def met(self, quotients, codes) -> None:
        jax.debug.callback(lambda q, c: self.calls.append((np.asarray(q), np.asarray(c))), quotients, codes)

    def rounded(self, result, operands: dict) -> Rounded:
        """`result` beside each operand's rounding (`operands`, by name, its shape): the quotients it rounded
        a judged leaf (`rounded/<name>`), its codes a decision; an operand rounded more than once a run
        rounded alike each time, one decision of it."""
        judged, decided = {}, {}
        for name, shape in operands.items():
            calls = [(q, c) for q, c in self.calls if q.shape == tuple(shape)]
            for _, codes in calls[1:]:
                np.testing.assert_array_equal(codes, calls[0][1], err_msg=f"{name}'s {len(calls)} roundings")
            judged[f"rounded/{name}"], decided[name] = calls[0]
        self.calls.clear()
        return Rounded({"output": np.asarray(result), **judged}, decided)


def int8_rounds(judged: dict) -> dict:
    """A quantized convolution's int8 roundings of the quotients an arm rounded (its judged `rounded/<name>`
    leaves), Qwix's own (`numerics.convert_to`): round half to even, then int8's."""
    from qwix._src.core import numerics

    return {name.removeprefix("rounded/"): np.asarray(numerics.convert_to(jnp.asarray(value), jnp.int8))
            for name, value in judged.items() if name.startswith("rounded/")}


def convolved(x, kernel, groups: int):
    """A 3x3 NHWC convolution with an HWIO kernel in `groups` feature groups, padded to its input's size."""
    return jax.lax.conv_general_dilated(x, kernel, (1, 1), "SAME", dimension_numbers=("NHWC", "HWIO", "NHWC"),
                                        feature_group_count=groups)


def quantized_convolution(x, kernel, groups: int, codes: tuple | None = None, met=None):
    """The convolution of `x` and `kernel` quantized to int8 and back (`int8_round_trip`: each example's
    scale, each output feature's), its tangent `conv(dx, Q(kernel)) + conv(Q(x), dkernel)`: the float
    convolution's at the dequantized operands, so its reverse mode is the transpose there, and a derivative of
    that goes through the operands' quantization, the scales' derivatives included, as the seam's backward
    reads the quantized operands its forward made. `codes` (the input's and the kernel's), where given, are
    the int8 codes it takes for its own (a followed truth's); `met` meets the roundings it makes."""
    given = (None, None) if codes is None else codes

    def held(x, kernel):
        return int8_round_trip(x, 0, given[0], met), int8_round_trip(kernel, 3, given[1], met)

    @jax.custom_jvp
    def convolution(x, kernel):
        return convolved(*held(x, kernel), groups)

    @convolution.defjvp
    def _(primals, tangents):
        (x, kernel), (along_x, along_kernel) = primals, tangents
        operands = held(x, kernel)
        return (convolved(*operands, groups),
                convolved(along_x, operands[1], groups) + convolved(operands[0], along_kernel, groups))

    return convolution(x, kernel)


def group_peaks(x, groups: int, features: int):
    """Each example's absolute maximum in each of `groups` feature groups of an NHWC input, 1 for an all-zero
    group, repeated over each group's share of `features` and held from differentiation: the scale a grouped
    quantized convolution divides its input by before it quantizes and multiplies its output by after."""
    grouped = x.reshape(*x.shape[:-1], groups, x.shape[-1] // groups)
    peak = jnp.max(jnp.abs(grouped), axis=(1, 2, 4))
    peak = jnp.where(peak > 0, peak, 1)
    return jax.lax.stop_gradient(jnp.repeat(peak, features // groups, axis=-1))[:, None, None, :]


@pytest.mark.parametrize(("groups", "edge"), list(itertools.product((1, 2), EDGES)))
def test_a_quantized_convolution_holds_every_order_it_takes(groups, edge):
    """A quantized convolution under Qwix's quantized training, one group and two (`quantization`'s
    `quantized_training`, a surrogate whose derivative is the float convolution's at the dequantized
    operands): every order finite wherever float64 is a normal float32 and the convolution of the operands
    quantized to int8 and back (each example's scale, each output feature's; a grouped input first over
    each example's peak in each group, restored on that group's outputs) is, its forward derivative the
    float convolution's at the dequantized operands, as the seam declares, its reverse mode that
    derivative's transpose, and a second derivative one of that through the quantization, the scales'
    included (`quantized_convolution`)."""
    from dew.nn.conv import Conv
    from dew.quantization import Quantization

    conv = Conv(features=8, kernel_size=(3, 3), padding="SAME", use_bias=False, feature_group_count=groups)
    quantized = Quantization().apply(conv)

    def convolved(x, kernel):
        return quantized.apply({"params": {"kernel": kernel}}, x)

    def plain(x, kernel):
        inward, outward = ((group_peaks(x, groups, width) for width in (x.shape[-1], kernel.shape[-1]))
                           if groups > 1 else (1, 1))
        return quantized_convolution(x / inward, kernel, groups) * outward

    primals = normal_draw(1134, (1, 6, 6, 4), (3, 3, 4 // groups, 8), scale=EDGES[edge])
    direction = normal_draw(1135, (1, 6, 6, 4), (3, 3, 4 // groups, 8), scale=EDGES[edge])
    (cotangent,) = normal_draw(1136, (1, 6, 6, 8))
    assert_contract(convolved, primals, direction, cotangent, f"a quantized convolution of {groups} {edge}",
                    truth_fn=plain, plain_fn=plain)


def test_a_quantized_convolutions_second_derivative_reads_its_scales(monkeypatch):
    """The quantized convolution's gradient in its kernel, differentiated in its input (a mixed second
    derivative): the gradient reads the input quantized, whose scale (each example's absolute maximum)
    moves with the input, so the derivative goes through it, as the independent oracle's does
    (`quantized_convolution`): on par with the oracle (check 1), each against the float64 oracle that
    rounds where it rounded (`followed`: two programs' quotients a rounding apart near a code's midpoint
    choose its two codes, which no truth that rounds for itself holds both to; row 6939). Dew's roundings
    are Qwix's own (`numerics.convert_to`), each met as its program computed it."""
    from qwix._src.core import numerics

    from dew.nn.conv import Conv
    from dew.quantization import Quantization

    quantized = Quantization().apply(Conv(features=8, kernel_size=(3, 3), padding="SAME", use_bias=False))
    roundings = {"dew": Int8Roundings(), "oracle": Int8Roundings()}
    qwix_rounding = numerics.convert_to

    def met_rounding(x, qtype, noise_fn=None):
        codes = qwix_rounding(x, qtype, noise_fn)
        if codes.dtype == jnp.int8:
            roundings["dew"].met(x, codes)
        return codes

    monkeypatch.setattr(numerics, "convert_to", met_rounding)

    def mixed(convolution):
        def run(x, kernel, along_x, cotangent):
            def kernel_gradient(x):
                return jax.grad(lambda k: jnp.sum(convolution(x, k) * cotangent))(kernel)
            return jax.jvp(kernel_gradient, (x,), (along_x,))[1]
        return run

    def dew_convolution(x, kernel):
        return quantized.apply({"params": {"kernel": kernel}}, x)

    def arm(name, convolution):
        program = jax.jit(mixed(convolution))

        @as_given
        def run(x, kernel, along_x, cotangent):
            jax.effects_barrier()  # every earlier run's roundings met before this run's are
            roundings[name].calls.clear()
            result = jax.block_until_ready(program(x, kernel, along_x, cotangent))
            jax.effects_barrier()
            return roundings[name].rounded(result, {"x": x.shape, "kernel": kernel.shape})
        return run

    @as_given
    def truth(decisions, x, kernel, along_x, cotangent):
        with jax.enable_x64(new_val=True):
            held = (decisions["x"], decisions["kernel"])
            wide = widened((x, kernel, along_x, cotangent))
            scaled = {name: values / jnp.where(scale < jnp.sqrt(jnp.finfo(scale.dtype).tiny), 1, scale)
                      for name, values, scale in
                      (("x", wide[0], jnp.max(jnp.abs(wide[0]), axis=(1, 2, 3), keepdims=True) / 127.5),
                       ("kernel", wide[1], jnp.max(jnp.abs(wide[1]), axis=(0, 1, 2), keepdims=True) / 127.5))}
            output = mixed(lambda x, k: quantized_convolution(x, k, 1, held))(*wide)
            return {"output": np.asarray(output), **{f"rounded/{name}": np.asarray(value)
                                                      for name, value in scaled.items()}}

    def draw(seed):
        return tuple(normal_draw(2000 + seed, (1, 6, 6, 4), (3, 3, 4, 8), (1, 6, 6, 4), (1, 6, 6, 8)))

    oracle = arm("oracle", lambda x, k: quantized_convolution(x, k, 1, met=roundings["oracle"]))
    assert_as_exact(arm("dew", dew_convolution), oracle, draw,
                    "a quantized convolution's mixed second derivative", seeds=8,
                    followed=Followed(truth, int8_rounds))


@pytest.mark.parametrize("edge", EDGES)
def test_a_broadcast_summing_its_gradient_wide_holds_every_order(edge):
    """`precision.broadcast_summed` (a broadcast whose gradient sums in float32 and rounds once to its
    value's dtype, as torch's autograd reduces a bf16 gradient, which tier 3's broadcasts run): every
    order runs, forward mode's included (ledger 2653), finite wherever float64 is a normal float32, at
    values near float32's ends, beside the plain broadcast."""
    value, direction = normal_draw(959, (3, 1, 4), (3, 1, 4), scale=EDGES[edge])
    (cotangent,) = normal_draw(961, (3, 5, 4))

    def broadcast(value):
        return precision.broadcast_summed(value, (3, 5, 4), (0, 1, 2))

    def plain(value):
        return jnp.broadcast_to(value, (3, 5, 4))

    assert_contract(broadcast, (value,), (direction,), cotangent, f"a wide-summed broadcast {edge}",
                    truth_fn=plain, plain_fn=plain)


# A projection's forms: a dense one's rows against a matrix, a batched one's (DeepSeek V4's grouped
# `o_a_proj`) each batch member's rows against its own matrix.
XLA_FORMS = {"dense": ((4, 32, 64), (64, 48), (4, 32, 48), (((2,), (0,)), ((), ()))),
             "batched": ((4, 32, 64), (4, 64, 48), (4, 32, 48), (((2,), (1,)), ((0,), (0,))))}


@pytest.mark.parametrize("edge", EDGES)
def test_a_symmetric_gram_and_polynomial_hold_every_reverse_order(edge):
    """`symmetric_gram` (`X @ X^T` and `X^T @ X`) and `symmetric_polynomial`
    (`c0 * I + c1 * A + c2 * (A @ A)`), their custom VJPs declared through
    `derivatives.declared_derivative`: every reverse order, under a nested jit and a scan, finite wherever
    float64 is a normal float32 and wherever the plain formula is (row 11941)."""
    (x_fat,) = normal_draw(11941, (2, 6, 10), scale=EDGES[edge])
    (d_fat,) = normal_draw(11942, (2, 6, 10), scale=EDGES[edge])
    (c_gram,) = normal_draw(11943, (2, 6, 6))

    def plain_gram(operand):
        return jax.lax.dot_general(operand, operand, (((2,), (2,)), ((0,), (0,))))

    assert_contract(lambda operand: symmetric_gram(operand, out_dtype=operand.dtype),
                    (x_fat,), (d_fat,), c_gram, f"symmetric_gram fat {edge}",
                    truth_fn=plain_gram, plain_fn=plain_gram, without=FORWARD_ORDERS)

    (x_tall,) = normal_draw(11944, (2, 10, 6), scale=EDGES[edge])
    (d_tall,) = normal_draw(11945, (2, 10, 6), scale=EDGES[edge])

    def plain_gram_t(operand):
        return jax.lax.dot_general(operand, operand, (((1,), (1,)), ((0,), (0,))))

    assert_contract(lambda operand: symmetric_gram(operand, transpose=True, out_dtype=operand.dtype),
                    (x_tall,), (d_tall,), c_gram, f"symmetric_gram tall {edge}",
                    truth_fn=plain_gram_t, plain_fn=plain_gram_t, without=FORWARD_ORDERS)

    mat, coeffs = normal_draw(11946, (2, 6, 6), (3,), scale=EDGES[edge])
    d_mat, d_coeffs = normal_draw(11947, (2, 6, 6), (3,), scale=EDGES[edge])

    def plain_poly(operand, poly):
        sq = jax.lax.dot_general(operand, operand, (((2,), (1,)), ((0,), (0,))))
        return poly[0] * jnp.eye(operand.shape[-1], dtype=operand.dtype) + poly[1] * operand + poly[2] * sq

    assert_contract(lambda operand, poly: symmetric_polynomial(operand, poly, out_dtype=operand.dtype),
                    (mat, coeffs), (d_mat, d_coeffs), c_gram, f"symmetric_polynomial {edge}",
                    truth_fn=plain_poly, plain_fn=plain_poly, without=FORWARD_ORDERS)

    # Large-cotangent non-overflow witness: dy + dy.T would overflow 2**127 to inf before multiplying 0.25.
    small_x = jnp.asarray([[[0.25]]], jnp.float32)
    big_dy = jnp.asarray([[[2.0 ** 127]]], jnp.float32)
    for transpose in (False, True):
        _, pull = jax.vjp(lambda operand, t=transpose: symmetric_gram(operand, transpose=t), small_x)
        (dx_big,) = pull(big_dy)
        np.testing.assert_array_equal(np.asarray(dx_big), np.asarray([[[2.0 ** 126]]], jnp.float32))

    # Native Mosaic SYRK VJP contract (row 12036): bf16 under assumed sm90 + chosen mosaic + interpret_on_cpu,
    # directly exercising `_symmetric_gram_bwd` and `_symmetric_poly_bwd`.
    (x_bf,) = normal_draw(11948, (1, 64, 64), scale=EDGES[edge])
    (d_bf,) = normal_draw(11949, (1, 64, 64), scale=EDGES[edge])
    (c_bf,) = normal_draw(11950, (1, 64, 64))
    sym_bf = 0.5 * (x_bf + jnp.swapaxes(x_bf, -1, -2))
    d_sym_bf = 0.5 * (d_bf + jnp.swapaxes(d_bf, -1, -2))
    (_, p_bf) = normal_draw(11951, (1,), (3,), scale=EDGES[edge])
    (_, dp_bf) = normal_draw(11952, (1,), (3,), scale=EDGES[edge])

    import contextlib

    from dew.nn.sharding import automatic_axes

    def native_gram_bf(operand):
        choose = contextlib.nullcontext() if automatic_axes() else generation.chosen(syrk="mosaic")
        with generation.assumed("sm90"), choose:
            return symmetric_gram(operand.astype(jnp.bfloat16), out_dtype=jnp.bfloat16,
                                       interpret_on_cpu=True)

    def plain_gram_bf(operand):
        x = operand.astype(jnp.bfloat16)
        return jax.lax.dot_general(x, x, (((2,), (2,)), ((0,), (0,))),
                                   preferred_element_type=jnp.float32).astype(jnp.bfloat16)

    assert_contract(native_gram_bf, (x_bf,), (d_bf,), c_bf, f"symmetric_gram native mosaic bf16 {edge}",
                    truth_fn=plain_gram, plain_fn=plain_gram_bf, without=FORWARD_ORDERS)

    def native_poly_bf(operand, poly):
        choose = contextlib.nullcontext() if automatic_axes() else generation.chosen(syrk="mosaic")
        with generation.assumed("sm90"), choose:
            return symmetric_polynomial(operand.astype(jnp.bfloat16), poly, out_dtype=jnp.bfloat16,
                                             interpret_on_cpu=True)

    def plain_poly_bf(operand, poly):
        x = operand.astype(jnp.bfloat16)
        sq = jax.lax.dot_general(x, x, (((2,), (1,)), ((0,), (0,))), preferred_element_type=jnp.float32)
        p = poly.astype(jnp.float32)
        return (p[0] * jnp.eye(64, dtype=jnp.float32) + p[1] * x.astype(jnp.float32) + p[2] * sq).astype(
            jnp.bfloat16)

    assert_contract(native_poly_bf, (sym_bf, p_bf), (d_sym_bf, dp_bf), c_bf,
                    f"symmetric_polynomial native mosaic bf16 {edge}",
                    truth_fn=plain_poly, plain_fn=plain_poly_bf, without=FORWARD_ORDERS)


@pytest.mark.parametrize("edge", EDGES)
def test_a_ternary_weight_product_holds_every_order(edge):
    """`gemm.ternary_weight_product` (2-bit packed BitNet b1.58 weights decoded inline, `linear_tangent`):
    every order in `lhs`, plus interpreted packed & portable routes with `quantize_activations=True` checked
    against independent integer-dot forward and STE activation + scale tangent oracles (row 1464)."""
    import dataclasses

    from dew.nn import precision as prec

    _check_ternary_weight_product_contract(edge)
    if edge != "normal":
        return
    raw_w = normal_draw(1464, (256, 64), scale=1.0)[0]
    weights = formats.TernaryWeights.of(raw_w, scale=jnp.float32(0.75))
    (x,) = normal_draw(1465, (64, 256), scale=1.0)
    (dx,) = normal_draw(1466, (64, 256), scale=1.0)
    # Once rounded to bf16, each tangent entry is a small multiple of 1/32. Ternary products and
    # all their partial sums (and the final 3/4 scale) are then exact in float32 in any order.
    # Keep a non-bf16 residual to exercise the tangent's required operand rounding.
    lattice = jnp.clip(jnp.round(dx * 32), -255, 255) / 32
    dx = lattice + jnp.where(lattice != 0, jnp.float32(2**-17), jnp.float32(0))
    # Independent integer-dot forward oracle and unquantized STE activation + scale tangent oracles.
    w_bf16 = weights.unscaled(jnp.bfloat16)
    x_f32 = x.astype(jnp.float32)
    peak = jnp.max(jnp.abs(x_f32), axis=-1)
    safe_peak = jnp.where(peak > 0, peak, jnp.float32(1.0))
    x_int = jnp.clip(jnp.round(prec.divided(x_f32, safe_peak[:, None]) * jnp.float32(127.0)),
                     -128.0, 127.0).astype(jnp.bfloat16)
    dot_int = jax.lax.dot(x_int, w_bf16, preferred_element_type=jnp.float32)
    prod_int = prec.divided(dot_int, jnp.float32(127.0))
    fwd_oracle = prec.twice_scaled(prod_int, peak[:, None], weights.scale)
    x_tan_oracle = (np.asarray(lattice, np.float64) @ np.asarray(w_bf16, np.float64)) * 0.75
    s_tan_oracle = prec.twice_scaled(prod_int, peak[:, None], jnp.float32(1.0))
    for kernel in ("mosaic", "xla"):
        with (generation.assumed("sm90"), generation.chosen(grouped_matmul=kernel),
              generation.routes() as seen):
            def fn(a, s):
                return gemm.ternary_weight_product(
                    a, dataclasses.replace(weights, scale=s), quantize_activations=True,
                    out_dtype=jnp.float32, interpret_on_cpu=True)

            out, dy_x = jax.jvp(lambda a: fn(a, weights.scale), (x,), (dx,))
            _, dy_s = jax.jvp(lambda s: fn(x, s), (weights.scale,), (jnp.float32(1.0),))
        assert any(r.kernel == kernel for r in seen), (kernel, seen)
        np.testing.assert_array_equal(np.asarray(out), np.asarray(fwd_oracle))
        np.testing.assert_array_equal(np.asarray(dy_x), np.asarray(x_tan_oracle))
        np.testing.assert_array_equal(np.asarray(dy_s), np.asarray(s_tan_oracle))


def _check_ternary_weight_product_contract(edge: str) -> None:

    depth = 256
    raw_w = normal_draw(1464, (depth, 64), scale=1.0)[0]
    weights = formats.TernaryWeights.of(raw_w, scale=jnp.float32(0.5))
    decoded = weights.decoded(jnp.bfloat16)
    (x,) = normal_draw(8549, (64, depth), scale=EDGES[edge])
    (dx,) = normal_draw(8550, (64, depth), scale=EDGES[edge])
    (cotangent,) = normal_draw(8551, (64, 64))

    from dew.nn.sharding import automatic_axes

    def product(rows):
        choose = contextlib.nullcontext() if automatic_axes() else generation.chosen(grouped_matmul="mosaic")
        with choose:
            return gemm.ternary_weight_product(rows, weights, quantize_activations=False,
                                               out_dtype=jnp.float32, interpret_on_cpu=True)

    def plain(rows):
        return jax.lax.dot(rows.astype(jnp.bfloat16), decoded, preferred_element_type=jnp.float32)

    with generation.assumed("sm90"):
        assert_contract(product, (x,), (dx,), cotangent, f"ternary weight product {edge}",
                        truth_fn=plain, plain_fn=plain, without=INTERPRETED_REMAT)


@pytest.mark.parametrize("edge", EDGES)
@pytest.mark.parametrize("rung", ["minimal", "ordinary"])
def test_a_wide_mlp_holds_every_order(edge, rung):
    """The formed and packed-pull wide rules agree with the separately written MLP through every order."""
    from dew.nn import activations
    from dew.nn.backbones.decoder_block import REMAT_POLICIES, recomputed_inside
    from dew.nn.gated_mlp import wide_products
    from dew.nn.residuals import recomputing

    policy = REMAT_POLICIES["minimal"]
    recomp = recomputed_inside(policy) if rung == "minimal" else ()
    retained = (*policy.save, *policy.offload) if rung == "minimal" else ()
    shapes = ((8, 32), (32, 32), (32, 32), (32, 32))
    primals = normal_draw(19580, *shapes, scale=EDGES[edge])
    direction = normal_draw(19581, *shapes, scale=EDGES[edge])
    (cotangent,) = normal_draw(19582, (8, 32))
    product = activations.gated_product("swiglu", implementation="xla")

    def formed(rows, gate, up, down):
        with (generation.assumed("sm80", interpreted=True),
              generation.chosen(grouped_matmul="xla", swiglu="xla"), recomputing(recomp, retained=retained)):
            return wide_products(rows, (gate, up, down), "swiglu")

    def plain(rows, gate, up, down):
        return product(rows @ gate, rows @ up) @ down

    assert_contract(formed, primals, direction, cotangent, f"{rung} wide mlp {edge}",
                    truth_fn=plain, plain_fn=plain)
