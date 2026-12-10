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
from arm_arithmetic import ahead_on_the_host
from contract_support import (
    EDGES,
    FORWARD_ORDERS,
    INTERPRETED_REMAT,
    ORDER_SETS,
    SCALES,
    assert_contract,
    assert_drawn_contract,
    contract_draw,
    normal_draw,
)
from generation_support import interprets
from reference_error import Followed, Rounded, as_given, assert_as_exact, widened

from dew.nn import precision
from dew.nn.blocks import table_rows
from dew.nn.dense import Dense
from dew.nn.derivatives import linear_tangent
from dew.nn.kernels import formats, gemm, generation, low_rank, projections, router
from dew.nn.kernels.symmetric import symmetric_gram, symmetric_polynomial
from dew.nn.sharding import automatic_axes
from dew.quantization import packed_values


@pytest.mark.parametrize("edge", EDGES)
def test_an_embedding_lookup_holds_every_order(edge):
    """`blocks.table_rows` (a gather whose reverse mode sums each token's cotangent into its row, row
    1869): every order runs in the table, the ids not differentiable, and each is finite wherever float64
    is a normal float32."""
    (table,) = normal_draw(1869, (11, 6), scale=SCALES[edge])
    ids = jnp.asarray([[0, 3, 3, 10], [7, 0, 2, 2]], jnp.int32)
    (direction,) = normal_draw(1870, table.shape, scale=SCALES[edge])
    (cotangent,) = normal_draw(1871, (2, 4, 6))
    assert_contract(lambda table: table_rows(table, ids, table.dtype), (table,), (direction,), cotangent,
                    f"an embedding lookup {edge}")


@pytest.mark.parametrize("edge", EDGES)
def test_a_grouped_gemm_holds_every_order(edge):
    """The GEMM template's grouped product (`gemm.gemm`, its custom derivative through
    `derivatives.linear_tangent`): every order runs in the rows and the matrices, the group sizes not
    differentiable, finite wherever float64 is a normal float32 and wherever the plain grouped product is
    (each row's product with its group's matrix, by a mask, its float64 run the truth), at values whose
    products near float32's ends."""
    def inputs(seed: int, scale: float) -> tuple:
        # Each stream salted apart (`normal_draw`'s salt): one seed's cotangent is no other's input.
        (cotangent,) = normal_draw([148, seed], (8, 4))
        return (normal_draw([146, seed], (8, 16), (3, 16, 4), scale=scale),
                normal_draw([147, seed], (8, 16), (3, 16, 4), scale=scale), cotangent)

    # Module functions, so each order's programs compile once across the edges.
    assert_drawn_contract(_grouped_gemm, inputs, SCALES[edge], f"a grouped GEMM {edge}",
                          truth_fn=_grouped_plain, plain_fn=_grouped_plain)


def _grouped_gemm(rows, matrices):
    """`gemm.gemm`'s grouped product over `GROUPS`."""
    return gemm.gemm(rows, matrices, jnp.asarray(GROUPS), out_dtype=rows.dtype)


def _grouped_plain(rows, *matrices):
    """Each row's product with its group's matrix of each of `matrices` over `GROUPS`, by a mask, side by
    side."""
    hot = jax.nn.one_hot(np.repeat(np.arange(len(GROUPS)), GROUPS), len(GROUPS), dtype=rows.dtype)
    return jnp.concatenate([jnp.einsum("rg,rk,gkn->rn", hot, rows, each) for each in matrices], axis=-1)


@pytest.mark.parametrize("edge", EDGES)
def test_a_paired_products_kernel_gradients_hold_every_order(edge):
    """`gemm.gemm` of a pair (`paired`: each matrix's product its own output), whose two kernel gradients run
    as one launch over their cotangents side by side where Mosaic GPU's takes them (`gemm._gemm_t_beside`,
    bound by the products apart): every order runs in the rows and both matrices, finite wherever float64 is
    a normal float32 and wherever the plain products are (each row's product with its group's matrix, by a
    mask, its float64 run the truth), at values whose products near float32's ends."""
    shapes = ((8, 16), (3, 16, 4), (3, 16, 4))

    def inputs(seed: int, scale: float) -> tuple:
        # Each stream salted apart (`normal_draw`'s salt): one seed's cotangent is no other's input.
        (cotangent,) = normal_draw([1960, seed], (8, 8))
        return (normal_draw([1958, seed], *shapes, scale=scale),
                normal_draw([1959, seed], *shapes, scale=scale), cotangent)

    assert_drawn_contract(_grouped_pair, inputs, SCALES[edge], f"a pair's kernel gradients {edge}",
                          truth_fn=_grouped_plain, plain_fn=_grouped_plain)


def _grouped_pair(rows, first, second):
    """`gemm.gemm`'s paired product over `GROUPS`, its two outputs side by side."""
    return jnp.concatenate(gemm.gemm(rows, first, jnp.asarray(GROUPS), paired=second, out_dtype=rows.dtype,
                                     out_dtypes=(rows.dtype,) * 2), axis=-1)


@pytest.mark.parametrize("edge", EDGES)
def test_a_normed_product_holds_every_order(edge):
    """A pre-norm's RMS norm and its projection as one product (`normed_product`, its derivative the norm's
    and the projection's, its eager twin's through the binder's launch, `derivatives.bind`), each family's
    rounding order: every order runs in the rows, the norm's weight and the matrix, finite wherever float64
    is a normal float32 and wherever the plain norm times the matrix is, at values whose products near
    float32's ends."""
    def inputs(seed: int, scale: float) -> tuple:
        (cotangent,) = normal_draw([151, seed], (6, 4))
        return (normal_draw([149, seed], (6, 16), (16,), (16, 4), scale=scale),
                normal_draw([150, seed], (6, 16), (16,), (16, 4), scale=scale), cotangent)

    for offset, after_cast in ((False, True), (True, False)):
        fused, plain = _normed(offset, after_cast)
        assert_drawn_contract(fused, inputs, SCALES[edge],
                              f"a normed product ({'1 + w' if offset else 'w'}) {edge}", truth_fn=plain,
                              plain_fn=plain)


@functools.cache
def _normed(offset: bool, after_cast: bool):
    """The normed product (`normed_product`) at a rounding order and the plain norm times the matrix it is
    held to, one pair an order, so each order's programs compile once across the edges."""
    from dew.nn.kernels.normed_product import normed_product

    def fused(rows, scale, matrix):
        return normed_product(rows, scale, matrix, epsilon=1e-6, scale_offset=offset,
                              scale_after_cast=after_cast, out_dtype=rows.dtype)

    def plain(rows, scale, matrix):
        wide = rows.astype(jnp.result_type(rows.dtype, jnp.float32))
        normed = wide * jax.lax.rsqrt(jnp.mean(wide * wide, axis=-1, keepdims=True) + 1e-6)
        return (normed * (1 + scale if offset else scale)) @ matrix

    return fused, plain


@pytest.mark.parametrize("edge", EDGES)
def test_an_adapted_product_holds_every_reverse_order(edge):
    """`low_rank.low_rank` (LoRA's adapted product as one product over the depth its rank extends, its custom
    VJP declared through `derivatives.declared_derivative`): every reverse order, under a nested jit and a
    scan, in the rows, the kernel and both factors, finite wherever float64 is a normal float32 and wherever
    the plain adapted product (`x·W + s·(x·A)·B`, its float64 run the truth) is, at values whose products near
    float32's ends. It takes no forward order yet: a custom VJP has none (row 1304; the appended pair walked
    in place brings one)."""
    shapes = ((8, 16), (16, 12), (16, 4), (4, 12))
    primals = normal_draw(1304, *shapes, scale=SCALES[edge])
    direction = normal_draw(1305, *shapes, scale=SCALES[edge])
    (cotangent,) = normal_draw(1306, (8, 12))

    assert_contract(_adapted, primals, direction, cotangent, f"an adapted product {edge}",
                    truth_fn=_adapted_plain, plain_fn=_adapted_plain, without=FORWARD_ORDERS)


def _adapted(rows, kernel, a, b):
    """LoRA's adapted product at a scale of a half (`low_rank.low_rank`)."""
    return low_rank.low_rank(rows, kernel, a, b, 0.5, out_dtype=rows.dtype)


def _adapted_plain(rows, kernel, a, b):
    """The plain adapted product `x·W + s·(x·A)·B` at a scale of a half."""
    return rows @ kernel + 0.5 * ((rows @ a) @ b)


@pytest.mark.parametrize("edge", EDGES)
def test_an_mxfp8_projection_holds_every_reverse_order(edge):
    """`projections.mxfp8_projection` (the MXFP8 recipe, its custom VJP the recipe's own MX products, declared
    as a surrogate): every reverse order, under a nested jit and a scan, in the rows and the matrices, finite
    wherever float64 is a normal float32 and wherever the recipe's own fp32 sums are (tests/mx_matrix.py's
    `recipe_truth`, its float64 run the truth: a value quantized can round up past float32's largest where the
    unquantized one does not), at values whose products near float32's ends (row 2513). It takes no forward
    order: a custom VJP has none."""
    primals = normal_draw(2519, (256, 128), (3, 128, 128), scale=SCALES[edge])
    direction = normal_draw(2520, (256, 128), (3, 128, 128), scale=SCALES[edge])
    (cotangent,) = normal_draw(2521, (256, 128))
    assert_contract(_recipe(projections.mxfp8_projection), primals, direction, cotangent,
                    f"an mxfp8 projection {edge}", truth_fn=_recipe_truth(jnp.float64),
                    plain_fn=_recipe_truth(jnp.float32), without=FORWARD_ORDERS)


@pytest.mark.parametrize("edge", EDGES)
def test_an_nvfp4_projection_holds_every_reverse_order(edge):
    """`projections.nvfp4_projection` (the NVFP4 recipe, its custom VJP the recipe's own NVFP4 products,
    declared as a surrogate): every reverse order, under a nested jit and a scan, in the rows and the
    matrices, finite wherever float64 is a normal float32 and wherever the recipe's own fp32 sums are
    (`mx_matrix.recipe_truth` of `formats.NvFp4Block`, its float64 run the truth), at values whose products
    near float32's ends (row 2513). It takes no forward order: a custom VJP has none."""
    primals = normal_draw(2522, (256, 128), (3, 128, 128), scale=SCALES[edge])
    direction = normal_draw(2523, (256, 128), (3, 128, 128), scale=SCALES[edge])
    (cotangent,) = normal_draw(2524, (256, 128))
    assert_contract(_recipe(projections.nvfp4_projection), primals, direction, cotangent,
                    f"an nvfp4 projection {edge}", truth_fn=_recipe_truth(jnp.float64, nvfp4=True),
                    plain_fn=_recipe_truth(jnp.float32, nvfp4=True), without=FORWARD_ORDERS)


RECIPE_BLOCKS = (1, 0, 1)
"""A recipe projection's groups' 128-row blocks: two of one block, an empty one between."""


@functools.cache
def _recipe(projection):
    """`projection` (an MXFP8, NVFP4 or blockwise FP8 recipe's) over `RECIPE_BLOCKS`, one function a
    projection, so its contract's programs compile once across the edges
    (`contract_support._mesh_program`)."""
    def recipe(rows, matrices):
        return projection(rows, matrices, jnp.asarray(RECIPE_BLOCKS, jnp.int32), out_dtype=rows.dtype)
    return recipe


@functools.cache
def _recipe_truth(wide, *, nvfp4: bool = False):
    """A block-scaled recipe's step summed in `wide` (`mx_matrix.recipe_truth`) over `RECIPE_BLOCKS`, its
    NVFP4 values' where `nvfp4`, one function a width and a format."""
    import mx_matrix

    quantized = mx_matrix.nvfp4_values if nvfp4 else mx_matrix.mx_values
    return mx_matrix.recipe_truth(np.asarray(RECIPE_BLOCKS, np.int32), wide, quantized=quantized)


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
over three experts through the weighted mean; a TwoSum against a pivot at the largest, and
a weighted mean past the range beside an expert no probability reaches."""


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

    primals = normal_draw(1134, (1, 6, 6, 4), (3, 3, 4 // groups, 8), scale=SCALES[edge])
    direction = normal_draw(1135, (1, 6, 6, 4), (3, 3, 4 // groups, 8), scale=SCALES[edge])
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
    value, direction = normal_draw(959, (3, 1, 4), (3, 1, 4), scale=SCALES[edge])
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


@pytest.mark.parametrize("form", ["gram", "polynomial"])
def test_a_native_symmetric_products_second_derivative_moves_its_losss_cotangent(form):
    """The native Mosaic SYRK's Gram (`symmetric_gram`) and polynomial (`symmetric_polynomial`, its square's
    coefficient alone) under a loss nonlinear in its output: `sum(f(s I)**2)`, `f(s I) = s**2 I`, has the
    second derivative `12 * width` at `s = 1`, as the formula's (row 15563: the forward held its operand
    still, so the loss's cotangent `2 f` moved with nothing and the second derivative read `4 * width`)."""
    width = 64
    eye = jnp.eye(width, dtype=jnp.bfloat16)[None]

    def loss(scale):
        with generation.assumed("sm90"), generation.chosen(syrk="mosaic"):
            if form == "gram":
                out = symmetric_gram(scale * eye, out_dtype=jnp.bfloat16, interpret_on_cpu=True)
            else:
                out = symmetric_polynomial(scale * eye, jnp.asarray([0.0, 0.0, 1.0]), out_dtype=jnp.bfloat16,
                                           interpret_on_cpu=True, symmetric=True)
        return jnp.sum(out.astype(jnp.float32) ** 2)

    assert float(jax.grad(jax.grad(loss))(jnp.bfloat16(1.0))) == 12 * width


def test_a_native_gram_derivatives_cancelling_halves_sum_wide():
    """The native Mosaic SYRK's float16 Gram under a linear loss whose cotangent is skew-symmetric (entries
    of 128): its pullback `(C + C^T) x` is zero, and so is that pullback's derivative along `1024 I`, its
    two halves of 131072 each, past float16's range, cancelling (row 15563: a
    derivative of the Gram's 16-bit formula formed each half in float16 and read NaN)."""
    width = 64
    upper = jnp.triu(jnp.full((width, width), 128.0, jnp.float16), 1)
    skew = (upper - upper.T)[None]
    eye = jnp.eye(width, dtype=jnp.float16)[None]

    def loss(operand):
        with generation.assumed("sm90"), generation.chosen(syrk="mosaic"):
            gram = symmetric_gram(operand, out_dtype=jnp.float16, interpret_on_cpu=True)
        return jnp.sum(skew.astype(jnp.float32) * gram.astype(jnp.float32))

    _, moved = jax.jvp(jax.grad(loss), (eye,), (1024 * eye,))
    np.testing.assert_array_equal(np.asarray(moved, np.float32), np.zeros((1, width, width), np.float32))


@pytest.mark.parametrize("edge", EDGES)
def test_a_symmetric_gram_and_polynomial_hold_every_order(edge):
    """`symmetric_gram` (`X @ X^T` and `X^T @ X`) and `symmetric_polynomial`
    (`c0 * I + c1 * A + c2 * (A @ A)`): XLA's route every reverse order, and the native SYRK launch, its
    derivatives bound to its portable formula (`derivatives.bind`), every order, forward and mixed among
    them, a rectangular transposed Gram and a float32 output's polynomial of moving float32 coefficients
    with them, under a nested jit and a scan, finite wherever float64 is a normal float32 and wherever the
    plain formula is (rows 11941, 15626)."""
    (x_fat,) = normal_draw(11941, (2, 6, 10), scale=SCALES[edge])
    (d_fat,) = normal_draw(11942, (2, 6, 10), scale=SCALES[edge])
    (c_gram,) = normal_draw(11943, (2, 6, 6))

    def plain_gram(operand):
        return jax.lax.dot_general(operand, operand, (((2,), (2,)), ((0,), (0,))))

    assert_contract(lambda operand: symmetric_gram(operand, out_dtype=operand.dtype),
                    (x_fat,), (d_fat,), c_gram, f"symmetric_gram fat {edge}",
                    truth_fn=plain_gram, plain_fn=plain_gram, without=FORWARD_ORDERS)

    (x_tall,) = normal_draw(11944, (2, 10, 6), scale=SCALES[edge])
    (d_tall,) = normal_draw(11945, (2, 10, 6), scale=SCALES[edge])

    def plain_gram_t(operand):
        return jax.lax.dot_general(operand, operand, (((1,), (1,)), ((0,), (0,))))

    assert_contract(lambda operand: symmetric_gram(operand, transpose=True, out_dtype=operand.dtype),
                    (x_tall,), (d_tall,), c_gram, f"symmetric_gram tall {edge}",
                    truth_fn=plain_gram_t, plain_fn=plain_gram_t, without=FORWARD_ORDERS)

    mat, coeffs = normal_draw(11946, (2, 6, 6), (3,), scale=SCALES[edge])
    d_mat, d_coeffs = normal_draw(11947, (2, 6, 6), (3,), scale=SCALES[edge])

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

    # The native Mosaic SYRK launch (row 12036): bf16 under assumed sm90 + chosen mosaic + interpret_on_cpu,
    # every order through the binder's launch (`symmetric._launched_gram`, `_launched_polynomial`).
    (x_bf,) = normal_draw(11948, (1, 64, 64), scale=SCALES[edge])
    (d_bf,) = normal_draw(11949, (1, 64, 64), scale=SCALES[edge])
    (c_bf,) = normal_draw(11950, (1, 64, 64))
    sym_bf = 0.5 * (x_bf + jnp.swapaxes(x_bf, -1, -2))
    d_sym_bf = 0.5 * (d_bf + jnp.swapaxes(d_bf, -1, -2))
    (_, p_bf) = normal_draw(11951, (1,), (3,), scale=SCALES[edge])
    (_, dp_bf) = normal_draw(11952, (1,), (3,), scale=SCALES[edge])

    def native_gram_bf(operand):
        with _native_syrk():
            return symmetric_gram(operand.astype(jnp.bfloat16), out_dtype=jnp.bfloat16,
                                  interpret_on_cpu=True)

    def plain_gram_bf(operand):
        x = operand.astype(jnp.bfloat16)
        return jax.lax.dot_general(x, x, (((2,), (2,)), ((0,), (0,))),
                                   preferred_element_type=jnp.float32).astype(jnp.bfloat16)

    assert_contract(native_gram_bf, (x_bf,), (d_bf,), c_bf, f"symmetric_gram native mosaic bf16 {edge}",
                    truth_fn=plain_gram, plain_fn=plain_gram_bf, without=INTERPRETED_REMAT)

    # A rectangular transposed Gram, bf16 operands stored as float32 (row 15626).
    (x_rect,) = normal_draw(11953, (1, 128, 64), scale=SCALES[edge])
    (d_rect,) = normal_draw(11954, (1, 128, 64), scale=SCALES[edge])

    def native_gram_t32(operand):
        with _native_syrk():
            return symmetric_gram(operand.astype(jnp.bfloat16), transpose=True, out_dtype=jnp.float32,
                                  interpret_on_cpu=True)

    def plain_gram_t32(operand):
        x = operand.astype(jnp.bfloat16)
        return jax.lax.dot_general(x, x, (((1,), (1,)), ((0,), (0,))), preferred_element_type=jnp.float32)

    assert_contract(native_gram_t32, (x_rect,), (d_rect,), c_bf,
                    f"symmetric_gram native transposed f32 {edge}", truth_fn=plain_gram_t,
                    plain_fn=plain_gram_t32, without=INTERPRETED_REMAT)

    def native_poly_bf(operand, poly):
        with _native_syrk():
            return symmetric_polynomial(operand.astype(jnp.bfloat16), poly, out_dtype=jnp.bfloat16,
                                        interpret_on_cpu=True)

    assert_contract(native_poly_bf, (sym_bf, p_bf), (d_sym_bf, dp_bf), c_bf,
                    f"symmetric_polynomial native mosaic bf16 {edge}", truth_fn=plain_poly,
                    plain_fn=lambda operand, poly: _poly_wide(operand, poly).astype(jnp.bfloat16),
                    without=INTERPRETED_REMAT)

    # The polynomial stored as float32, its float32 coefficients moving with it (row 15626).
    def native_poly_32(operand, poly):
        with _native_syrk():
            return symmetric_polynomial(operand.astype(jnp.bfloat16), poly.astype(jnp.float32),
                                        out_dtype=jnp.float32, interpret_on_cpu=True)

    assert_contract(native_poly_32, (sym_bf, p_bf), (d_sym_bf, dp_bf), c_bf,
                    f"symmetric_polynomial native mosaic f32 {edge}",
                    truth_fn=plain_poly, plain_fn=_poly_wide, without=INTERPRETED_REMAT)
    # Mixed scales, each pulled back exactly: at bf16 A = 2^-60 I, c = (0, 0, 2^100) under a cotangent 2^40 I
    # pulls back 2^81 I (the cotangent scaled by c2 first was 2^140), c = (1, 0, 2^-100) under 2^100 I
    # 2^-59 I (c2 A first, 2^-160); at A = 2^40 I, c2 = 2^-100 under 2^100 I pulls back 2^41 I (the products
    # first, 2^140), and at A = 2^-80 I, c2 = 2^100 under 2^-80 I 2^-59 I (the products first, 2^-160).
    eye = np.eye(64, dtype=np.float32)[None]
    for coeffs, matrix, scale, want in (((0.0, 0.0, 2.0 ** 100), 2.0 ** -60, 2.0 ** 40, 2.0 ** 81),
                                        ((1.0, 0.0, 2.0 ** -100), 2.0 ** -60, 2.0 ** 100, 2.0 ** -59),
                                        ((0.0, 0.0, 2.0 ** -100), 2.0 ** 40, 2.0 ** 100, 2.0 ** 41),
                                        ((0.0, 0.0, 2.0 ** 100), 2.0 ** -80, 2.0 ** -80, 2.0 ** -59)):
        _, pull = jax.vjp(native_poly_32, jnp.asarray(matrix * eye, jnp.bfloat16), jnp.asarray(coeffs))
        np.testing.assert_array_equal(np.asarray(pull(jnp.asarray(scale * eye))[0], np.float32), want * eye)


@contextlib.contextmanager
def _native_syrk():
    """The native SYRK launch named on an H100, interpreted, where no automatic mesh axis keeps XLA's dot."""
    named = contextlib.nullcontext() if automatic_axes() else generation.chosen(syrk="mosaic")
    with generation.assumed("sm90"), named:
        yield


def _poly_wide(operand, poly):
    """`c0 I + c1 A + c2 (A @ A)` of `operand` rounded to bf16 and `poly` in float32, summed in float32."""
    x = operand.astype(jnp.bfloat16)
    sq = jax.lax.dot_general(x, x, (((2,), (1,)), ((0,), (0,))), preferred_element_type=jnp.float32)
    p = poly.astype(jnp.float32)
    return p[0] * jnp.eye(x.shape[-1], dtype=jnp.float32) + p[1] * x.astype(jnp.float32) + p[2] * sq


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
    (x,) = normal_draw(8549, (64, depth), scale=SCALES[edge])
    (dx,) = normal_draw(8550, (64, depth), scale=SCALES[edge])
    (cotangent,) = normal_draw(8551, (64, 64))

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
    primals = normal_draw(19580, *shapes, scale=SCALES[edge])
    direction = normal_draw(19581, *shapes, scale=SCALES[edge])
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


@pytest.mark.parametrize("edge", EDGES)
def test_a_bf16_dot_holds_every_order(edge):
    """`precision.bf16_dot_general` (the BF16_BF16_F32 algorithm's dot and its cotangent's one rounding
    to bf16): every order runs, finite wherever float64 is a normal float32, at values whose products
    near float32's ends."""
    primals = normal_draw(956, (5, 8), (8, 3), scale=SCALES[edge])
    direction = normal_draw(957, (5, 8), (8, 3), scale=SCALES[edge])
    (cotangent,) = normal_draw(958, (5, 3))

    def dot(lhs, rhs):
        return precision.bf16_dot_general(lhs, rhs, (((1,), (0,)), ((), ())))

    def exact(lhs, rhs):
        # The operands as the algorithm reads them, rounded to bf16, then multiplied in float64.
        return jnp.matmul(*(jnp.asarray(jnp.asarray(x, jnp.bfloat16), x.dtype) for x in (lhs, rhs)))

    def plain(lhs, rhs):
        # The operands rounded to bf16, their products summed in float32 by XLA's own dot.
        return jnp.matmul(*(jnp.asarray(jnp.asarray(x, jnp.bfloat16), x.dtype) for x in (lhs, rhs)),
                          preferred_element_type=jnp.float32)

    assert_contract(dot, primals, direction, cotangent, f"a bf16 dot {edge}", truth_fn=exact,
                    plain_fn=plain)


@pytest.mark.parametrize("edge", EDGES)
def test_a_wide_cpu_sum_of_products_holds_every_order(monkeypatch, edge):
    """`precision.accumulated` in a process running wide CPU arithmetic (`WIDE_CPU_ARITHMETIC`, its own
    custom derivative of the float64-summed product): every order runs, finite wherever float64 is a
    normal float32 and wherever XLA's plain product is, at values whose products near float32's ends."""
    monkeypatch.setenv(precision.WIDE_CPU_ARITHMETIC, "1")
    primals = normal_draw(343, (4, 16), (16, 5), scale=SCALES[edge])
    direction = normal_draw(344, (4, 16), (16, 5), scale=SCALES[edge])
    (cotangent,) = normal_draw(345, (4, 5))
    assert_contract(lambda lhs, rhs: precision.accumulated(jnp.matmul, lhs, rhs), primals, direction,
                    cotangent, f"a wide CPU sum of products {edge}", plain_fn=jnp.matmul)


@pytest.mark.parametrize("edge", EDGES)
def test_a_once_rounded_biased_layer_holds_every_order(edge):
    """A bfloat16 Dense whose bias is stored at fp32 (its product summed in fp32, the bias added and the sum
    rounded once: `dense._widened`'s declared tangent): every order, in the inputs, the kernel and the bias,
    finite wherever float64 is a normal float32 and wherever the plain formula (JAX's derivatives of the
    fp32 product plus the bias, rounded once) is, at values whose products near float32's ends."""
    layer = Dense(16, dtype=jnp.bfloat16, param_dtype=jnp.float32)
    primals = normal_draw(634, (8, 16), (16, 16), (16,), scale=SCALES[edge])
    direction = normal_draw(635, (8, 16), (16, 16), (16,), scale=SCALES[edge])
    (cotangent,) = normal_draw(636, (8, 16))

    def dense(x, kernel, bias):
        return layer.apply({"params": {"kernel": kernel, "bias": bias}}, x.astype(jnp.bfloat16))

    def plain(x, kernel, bias):
        product = jax.lax.dot(x.astype(jnp.bfloat16), kernel.astype(jnp.bfloat16),
                              preferred_element_type=jnp.float32)
        return (product + bias).astype(jnp.bfloat16)

    assert_contract(dense, primals, direction, cotangent, f"a once-rounded biased layer {edge}",
                    plain_fn=plain)


@pytest.mark.parametrize("edge", EDGES)
def test_a_biased_sum_holds_every_order(edge):
    """A product plus its bias as a biased layer adds them (`precision.biased`: the bias spread at fp32, its
    reverse mode through the rule's dual): every order, in the product and the bias, finite wherever float64
    is a normal float32 and wherever the plain sum is, at values near float32's ends."""
    primals = normal_draw(6471, (8, 16), (16,), scale=SCALES[edge])
    direction = normal_draw(6472, (8, 16), (16,), scale=SCALES[edge])
    (cotangent,) = normal_draw(6473, (8, 16))

    def plain(product, bias):
        return product + bias

    assert_contract(precision.biased, primals, direction, cotangent, f"a biased sum {edge}", plain_fn=plain)


def test_a_biased_sums_bias_gradient_sums_at_fp32_and_rounds_once():
    """`precision.biased`'s bias gradient over rows whose bf16 cotangents cancel (2^8, 1, -2^8, 1 down each
    column): summed at fp32 and rounded once to the bias's bfloat16, 2, where a bfloat16 sum in either
    pairing loses a 1 (2^8 + 1 rounds to 2^8); the product's cotangent the cotangent itself."""
    product, bias = jnp.zeros((4, 3), jnp.bfloat16), jnp.zeros((3,), jnp.bfloat16)
    cotangent = jnp.asarray(np.repeat([[2.0 ** 8], [1.0], [-2.0 ** 8], [1.0]], 3, axis=1), jnp.bfloat16)
    d_product, d_bias = jax.vjp(precision.biased, product, bias)[1](cotangent)
    np.testing.assert_array_equal(np.asarray(d_bias, np.float32), np.full((3,), 2.0, np.float32))
    np.testing.assert_array_equal(np.asarray(d_product, np.float32), np.asarray(cotangent, np.float32))


@pytest.mark.parametrize("jitted", [False, True], ids=["eager", "jit"])
def test_a_biased_sums_gradient_in_one_operand_holds_the_other_frozen(jitted):
    """`precision.biased` differentiated in one operand, the other frozen (an argument no tangent reaches,
    under `jax.jit` too), on the cancellation witness's rows: in the product alone, its cotangent the
    cotangent itself; in the bias alone, the cotangent's columns summed at fp32 and rounded once, 2. The
    frozen operand's zero stays symbolic through the rule, where one formed beside the moving direction
    shared a formation barrier its transpose refuses (`with_tangents_formed`); the witness above moves
    both."""
    product, bias = jnp.zeros((4, 3), jnp.bfloat16), jnp.zeros((3,), jnp.bfloat16)
    cotangent = jnp.asarray(np.repeat([[2.0 ** 8], [1.0], [-2.0 ** 8], [1.0]], 3, axis=1), jnp.bfloat16)
    staged = jax.jit if jitted else (lambda function: function)

    @staged
    def in_product(moving, frozen):
        return jax.vjp(lambda operand: precision.biased(operand, frozen), moving)[1](cotangent)[0]

    @staged
    def in_bias(moving, frozen):
        return jax.vjp(lambda operand: precision.biased(frozen, operand), moving)[1](cotangent)[0]

    np.testing.assert_array_equal(np.asarray(in_product(product, bias), np.float32),
                                  np.asarray(cotangent, np.float32))
    np.testing.assert_array_equal(np.asarray(in_bias(bias, product), np.float32),
                                  np.full((3,), 2.0, np.float32))


def test_a_decoded_mxfp8_operand_preserves_its_linear_rule():
    codes = np.ones((2, 32), jnp.float8_e4m3fn)
    stored = np.asarray([[0], [127]], np.uint8).view(jnp.float8_e8m0fnu)
    incoming = np.broadcast_to(np.asarray([[2.0 ** 125], [0.5]], np.float32), codes.shape)

    @jax.jit
    def orders(values, scales, incoming):
        def decode(codes):
            return formats.MxFp8(codes, scales).decoded()

        value, tangent = jax.jvp(decode, (values,), (jnp.ones_like(values),))
        _, pull = jax.vjp(decode, values)
        return value, tangent, pull(incoming)[0]

    value, tangent, gradient = orders(codes, stored, incoming)
    expected = np.broadcast_to(np.asarray([[2.0 ** -127], [1]], np.float32), codes.shape)
    for found in (value, tangent):
        np.testing.assert_array_equal(np.asarray(found).view(np.uint32), expected.view(np.uint32))
    np.testing.assert_array_equal(gradient, np.broadcast_to([[0.25], [0.5]], codes.shape))

    @jax.jit
    def exact_output(codes):
        def convert(values):
            return formats.MxFp8(values, stored).decoded(jnp.int32)

        return jax.jvp(convert, (codes,), (jnp.ones_like(codes),))

    integer, no_tangent = exact_output(codes)
    np.testing.assert_array_equal(integer, np.broadcast_to([[0], [1]], codes.shape))
    assert no_tangent.dtype == jax.dtypes.float0


def test_decoded_ternary_preserves_its_linear_scale_rule():
    values = np.tile(np.asarray([[-1, 1], [0, 0], [1, -1], [0, 0]], np.float32), (64, 1))
    weights = formats.TernaryWeights.of(values, scale=np.ones(2, np.float32))
    small = np.asarray([2.0 ** -127, -(2.0 ** -127)], np.float32)
    scale = np.ones_like(small)
    incoming = np.zeros_like(values)
    incoming[[0, 2]] = [[1, 2], [4, 8]]

    @jax.jit
    def orders(scale, direction, incoming):
        def decoded(scale):
            return formats.TernaryWeights(weights.words, scale, weights.form).decoded(jnp.float32)

        found, moved = jax.jvp(decoded, (scale,), (direction,))
        _, pull = jax.vjp(decoded, scale)
        return found, moved, pull(incoming)[0]

    found, tangent, gradient = orders(scale, small, incoming)
    np.testing.assert_array_equal(found, values)
    np.testing.assert_array_equal(np.asarray(tangent).view(np.uint32), (values * small).view(np.uint32))
    np.testing.assert_array_equal(gradient, [3, -6])

    @jax.jit
    def exact_output(s):
        def convert(scale):
            return formats.TernaryWeights(weights.words, scale, weights.form).decoded(jnp.int32)

        return jax.jvp(convert, (s,), (jnp.ones_like(s),))

    integer, no_tangent = exact_output(scale)
    np.testing.assert_array_equal(integer, values.astype(np.int32))
    assert no_tangent.dtype == jax.dtypes.float0


@pytest.mark.parametrize("edge", EDGES)
def test_a_blockwise_fp8_projection_holds_every_reverse_order(edge):
    """`projections.blockwise_fp8_projection` (DeepSeek-V3's blockwise FP8 recipe, its custom VJP the recipe's
    own FP8 products, declared through `derivatives.declared_derivative` as a surrogate): every reverse order,
    under a nested jit and a scan, in the rows and the matrices, finite wherever float64 is a normal float32
    and wherever the plain grouped product (its float64 run the truth) is, at values whose products near
    float32's ends (row 2513). It takes no forward order: a custom VJP has none."""
    primals = normal_draw(2513, (256, 128), (3, 128, 128), scale=SCALES[edge])
    direction = normal_draw(2514, (256, 128), (3, 128, 128), scale=SCALES[edge])
    (cotangent,) = normal_draw(2515, (256, 128))
    assert_contract(_recipe(projections.blockwise_fp8_projection), primals, direction, cotangent,
                    f"a blockwise fp8 projection {edge}", truth_fn=_recipe_plain, plain_fn=_recipe_plain,
                    without=FORWARD_ORDERS)


def _recipe_plain(rows, matrices):
    """Each group's rows times its matrix over `RECIPE_BLOCKS` (`lax.ragged_dot`): a recipe's plain
    product."""
    return jax.lax.ragged_dot(rows, matrices, 128 * jnp.asarray(RECIPE_BLOCKS, jnp.int32))


@pytest.mark.parametrize("chain", ["blockwise fp8", "gated blockwise fp8", "gated delayed nvfp4"])
@pytest.mark.parametrize("edge", EDGES)
def test_a_recipe_chain_holds_every_reverse_order(edge, chain):
    """A recipe chain (an MLP's projections, the down projection's rows quantized in the up projection's
    epilogue; its custom VJP each projection's own surrogate): `projections.blockwise_chain` ungated through
    ReLU and gated through SwiGLU (the gate's product read by the up projection's epilogue; rows 8547,
    12689), and `projections.nvfp4_chain` gated at a delayed recipe's tensor scales, the draw's own largest
    magnitudes' as a history of this step holds them (row 12721): every reverse order, under a nested jit
    and a scan, in the rows and every matrix, finite wherever float64 is a normal float32 and wherever the
    plain product through the activation is, at values whose products near float32's ends. It takes no
    forward order: a custom VJP has none."""
    gated = chain.startswith("gated")
    shapes = ((256, 128), *((1, 128, 256),) * (1 + gated), (1, 256, 128))
    primals = normal_draw(8547, *shapes, scale=SCALES[edge])
    direction = normal_draw(8548, *shapes, scale=SCALES[edge])
    (cotangent,) = normal_draw(8549, (256, 128))
    activation = _swiglu if gated else jax.nn.relu
    plain = _chained_plain(activation)
    if chain.endswith("nvfp4"):
        # A delayed recipe's tensor scales, its draw's own: each edge's chain its own program.
        rows, *firsts, _ = primals
        hidden = activation(*(rows @ matrix[0] for matrix in firsts))
        scales = tuple(projections.delayed_tensor_scale(projections.nvfp4_amax(each)[None])
                       for each in (rows, hidden))
        recipe = functools.partial(_recipe_chain, projections.nvfp4_chain, activation, tensor_scales=scales)
    else:
        recipe = _blockwise_chain(activation)
    assert_contract(recipe, primals, direction, cotangent, f"a {chain} chain {edge}", truth_fn=plain,
                    plain_fn=plain, without=FORWARD_ORDERS)


def _recipe_chain(chain, activation, rows, *matrices, **options):
    """`chain` (`projections.blockwise_chain`, `nvfp4_chain`) of `rows` through `matrices` (a gate where
    three, the up and the down projections) and `activation`."""
    *gate, up, down = matrices
    return chain(rows, up, down, activation, gate=gate[0] if gate else None, out_dtype=rows.dtype, **options)


@functools.cache
def _blockwise_chain(activation):
    """The blockwise FP8 chain through `activation`, one function an activation, so its contract's programs
    compile once across the edges (`contract_support._mesh_program`)."""
    return functools.partial(_recipe_chain, projections.blockwise_chain, activation)


@functools.cache
def _chained_plain(activation):
    """The plain product through `activation` a chain is held to, one function an activation."""
    def plain(rows, *matrices):
        *firsts, down = matrices
        return activation(*(rows @ matrix[0] for matrix in firsts)) @ down[0]
    return plain


@pytest.mark.parametrize("edge", EDGES)
def test_an_nvfp4_products_kernels_hold_every_order(edge, kernel="xla"):
    """`gemm.nvfp4_product` on its selector's `kernel` (`xla` here, the decoded matrix's product; `packed`,
    the template's mainloop decoding each stage in place through `derivatives.linear_tangent` as `gemm` is,
    on an H100 and an A100 in the GPU flow, tests/test_gpu_gemm.py: Mosaic GPU's interpreter runs its kernel
    through ordered callbacks, which no rematerialization differentiates): every order runs in the rows,
    finite wherever float64 is a normal float32 and wherever the plain product (the rows times the decoded
    values times the deferred factor, its float64 run the truth) is, at values whose products near float32's
    ends (row 3621). The frozen words and scales take no cotangent."""
    codes = np.random.default_rng(3621).integers(0, 16, size=(256, 64))
    e2m1 = np.asarray([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    magnitudes = np.where(codes >= 8, -1.0, 1.0) * e2m1[codes & 7]
    exponents = np.random.default_rng(3622).integers(-2, 3, size=(16, 64))
    # Packed and decoded on the host where a GPU tier part's prepare runs the cell, its device computing
    # nothing before the contract's sites (row 12377's class: the H100 and A100 flows' packed cells).
    with ahead_on_the_host():
        matrix = formats.NvFp4.of(magnitudes.astype(np.float32),
                                  np.exp2(exponents).astype(jnp.float8_e4m3fn), 0.5)
        values = np.asarray(packed_values(matrix))
    primals = normal_draw(3623, (64, 256), scale=SCALES[edge])
    direction = normal_draw(3624, (64, 256), scale=SCALES[edge])
    (cotangent,) = normal_draw(3625, (64, 64))

    def product(rows):
        with generation.chosen(nvfp4=kernel):
            return gemm.nvfp4_product(rows, matrix, out_dtype=rows.dtype)

    def plain(rows):
        return rows @ values.astype(rows.dtype)

    assert_contract(product, primals, direction, cotangent, f"an NVFP4 product's {kernel} kernel {edge}",
                    truth_fn=plain, plain_fn=plain)


@pytest.mark.parametrize("edge", [edge for edge in EDGES if edge != "near the largest"])
def test_a_portable_grouped_projection_holds_every_order(edge):
    """`xla_products.portable_projection` (its custom derivative, the rounded operands' products): every
    order finite wherever float64 is a normal float32 and the masked grouped product as written is. Near the
    largest its primal overflows a partial sum the masked product does not (ledger 2711), that row's head
    adds the edge."""
    from dew.nn.kernels import xla_products

    primals = normal_draw(1564, (8, 16), (3, 16, 4), scale=SCALES[edge])
    direction = normal_draw(1565, (8, 16), (3, 16, 4), scale=SCALES[edge])
    (cotangent,) = normal_draw(1566, (8, 4))
    def projected(rows, matrices):
        return xla_products.portable_projection(rows, matrices, jnp.asarray(GROUPS), None, None)

    assert_contract(projected, primals, direction, cotangent, f"a portable grouped projection {edge}",
                    truth_fn=masked_grouped_product, plain_fn=masked_grouped_product)


def test_a_portable_grouped_projections_tangent_takes_its_primals_promotion():
    """`xla_products.portable_projection` of weak float32 rows (a Python number's array) beside a bf16 bank:
    its primal computes in bf16 (flax's promotion of the operands themselves), and its tangent, its bound
    meaning's derivative, is of that dtype, where a meaning promoting the dtypes alone made it float32,
    which JAX refuses of a custom derivative."""
    from dew.nn.kernels import xla_products

    rows = jnp.full((4, 8), 1.0)
    bank = jnp.ones((2, 8, 3), jnp.bfloat16)
    value, tangent = jax.jvp(
        lambda rows: xla_products.portable_projection(rows, bank, jnp.asarray([2, 2]), None, None),
        (rows,), (jnp.full((4, 8), 0.5),))
    assert value.dtype == tangent.dtype == jnp.bfloat16
    np.testing.assert_array_equal(np.asarray(tangent, np.float32), np.full((4, 3), 4.0, np.float32))


def test_a_portable_grouped_projections_lone_direction_keeps_its_bf16_rounding():
    """`xla_products.portable_projection` differentiated in its rows alone (its bank frozen), compiled, the
    rows bf16 casts of float32 ones and the direction `1 + 2^-9`, which bf16 rounds to 1, summed into a
    float32 output: its tangent the bf16 direction's product, 1 a row, the direction's rounding held
    through the derivative's widening (its lone live tangent through the rule's barrier), where XLA's
    excess-precision simplification may drop the round trip and read `1 + 2^-9`."""
    from dew.nn.kernels import xla_products

    bank = jnp.zeros((1, 8, 2), jnp.bfloat16).at[0, 0, 0].set(1.0)

    def projected(rows):
        return xla_products.portable_projection(rows.astype(jnp.bfloat16), bank, jnp.asarray([4]), None, None,
                                                jnp.float32)

    @jax.jit
    def tangent(rows, direction):
        return jax.jvp(projected, (rows,), (direction,))[1]

    found = tangent(jnp.ones((4, 8), jnp.float32), jnp.full((4, 8), 1.0 + 2.0 ** -9, jnp.float32))
    assert found.dtype == jnp.float32
    np.testing.assert_array_equal(np.asarray(found)[:, 0], np.ones(4, np.float32))


@pytest.mark.parametrize("edge", EDGES)
def test_a_transposed_hooks_custom_vjp_holds_every_reverse_order(edge):
    """A custom VJP within a hook a mainloop runs on transposed tiles (`layout.transposed`, its pullback held
    entry by entry, `_custom.held`): every reverse order, under a nested jit and a scan, finite wherever
    float64 is a normal float32 and the hook on the tile as its caller holds it is; it takes no forward
    order, as the call itself does not (ledger 2658)."""
    from dew.nn.kernels.templates import layout

    (tile,) = normal_draw(108, (6, 4), scale=SCALES[edge])
    (direction,) = normal_draw(109, (6, 4), scale=SCALES[edge])
    (cotangent,) = normal_draw(110, (6, 4))

    def plain(tile):
        return straight_through(tile.T).T

    assert_contract(layout.transposed(straight_through), (tile,), (direction,), cotangent,
                    f"a transposed hook's custom VJP {edge}", truth_fn=plain, plain_fn=plain,
                    without=FORWARD_ORDERS)


@pytest.mark.parametrize("stated", ["meaning", "jvp"])
@pytest.mark.parametrize("edge", EDGES)
def test_a_gemm_prologue_holds_every_order(edge, stated):
    """The GEMM template's prologue (`gemm._prologued`): its derivatives its meaning's, the producer bound as
    the fused GEMM hands it (`fused_gemm._whole_value`, `derivatives.bind`), or a caller's stated JVP, the
    producer's own: every order finite wherever float64 is a normal float32 and the producer as written is.
    Both stated at once are refused."""
    from dew.nn.kernels.gemm import _prologued

    def jvp(*primals):
        return lambda *tangents: jax.jvp(rms_producer, primals, tangents)[1]

    with pytest.raises(ValueError):
        _prologued(rms_producer, jvp, rms_producer)
    prologued = _prologued(rms_producer, *((None, rms_producer) if stated == "meaning" else (jvp, None)))

    def inputs(seed: int, scale: float) -> tuple:
        # Each stream salted apart (`normal_draw`'s salt): one seed's cotangent is no other's input.
        (cotangent,) = normal_draw([396, seed], (6, 16))
        return (normal_draw([394, seed], (6, 16), (16,), scale=scale),
                normal_draw([395, seed], (6, 16), (16,), scale=scale), cotangent)

    assert_drawn_contract(prologued, inputs, SCALES[edge], f"a GEMM prologue {edge} by its {stated}",
                          truth_fn=rms_producer, plain_fn=rms_producer)


@pytest.mark.parametrize("edge", EDGES)
def test_a_fused_gemm_epilogue_holds_every_order(edge):
    """The fused GEMM's epilogue (`fused_gemm._declared`): its consumer's arithmetic with each call read
    through to its body, as the fuser tiles it, its derivative the consumer's as written, a gated product's
    SwiGLU (`activations.gated_hook`): every order finite wherever float64 is a normal float32 and the plain
    formula is, where the inlined logistic's own derivative is no number past exp's overflow."""
    from dew.nn import activations
    from dew.nn.kernels import fused_gemm

    hook = activations.gated_hook("swiglu")

    def consumer(values, acc):
        return hook(acc, values[0])

    shape = jax.ShapeDtypeStruct((6, 16), jnp.float32)
    treedef = jax.tree.structure((shape,))
    written, inlined, _ = fused_gemm._rewritten_consumer(consumer, (shape,), shape)
    epilogue = fused_gemm._declared(
        lambda acc, *tiles: inlined(jax.tree.unflatten(treedef, list(tiles)), acc), written, treedef,
        jax.tree.structure(shape), shape)

    def plain(gate, up):
        return jax.nn.silu(gate) * up

    def inputs(seed: int, scale: float) -> tuple:
        (cotangent,) = normal_draw([399, seed], (6, 16))
        return (normal_draw([397, seed], (6, 16), (6, 16), scale=scale),
                normal_draw([398, seed], (6, 16), (6, 16), scale=scale), cotangent)

    assert_drawn_contract(epilogue, inputs, SCALES[edge], f"a fused GEMM epilogue {edge}", truth_fn=plain,
                          plain_fn=plain)


@pytest.mark.parametrize("edge", EDGES)
def test_a_transposed_hooks_custom_derivative_holds_every_order(edge):
    """A custom JVP within a hook a mainloop runs on transposed tiles (`layout.transposed`, its rule held
    entry by entry, `_custom`): every order, forward ones too, under a nested jit and a scan, finite wherever
    float64 is a normal float32 and the hook on the tile as its caller holds it is (ledger 2658: the held
    rule was a custom VJP whatever the call's own, so it took no forward order)."""
    from dew.nn.kernels.templates import layout

    (tile,) = normal_draw(105, (6, 4), scale=SCALES[edge])
    (direction,) = normal_draw(106, (6, 4), scale=SCALES[edge])
    (cotangent,) = normal_draw(107, (6, 4))

    def plain(tile):
        return softly_rectified(tile.T).T

    assert_contract(layout.transposed(softly_rectified), (tile,), (direction,), cotangent,
                    f"a transposed hook's custom derivative {edge}", truth_fn=plain, plain_fn=plain)


@pytest.mark.parametrize("edge", [edge for edge in EDGES if edge != "near the largest"])
def test_a_stored_expert_primal_holds_every_order(edge):
    """An expert layer's primal over its parameters as stored (`moe._stored_primal`, differentiated over them
    widened): every order finite wherever float64 is a normal float32 and the run itself is. Near the
    largest its kernel gradient sums its products in an order that overflows where the run's own does not
    (ledger 2711), that row's head adds the edge."""
    from dew.nn import moe

    indices = jnp.zeros((6,), jnp.int32)

    def run(x, indices, parameters, weights):
        return (x @ parameters["kernel"]) * weights[:, None]

    def stored(x, kernel, weights):
        return moe._stored_primal(run, x, indices, {"kernel": kernel}, weights)

    def plain(x, kernel, weights):
        return run(x, indices, {"kernel": kernel}, weights)

    primals = normal_draw(597, (6, 16), (16, 4), (6,), scale=SCALES[edge])
    direction = normal_draw(598, (6, 16), (16, 4), (6,), scale=SCALES[edge])
    (cotangent,) = normal_draw(599, (6, 4))
    assert_contract(stored, primals, direction, cotangent, f"a stored expert primal {edge}", truth_fn=plain,
                    plain_fn=plain)


@pytest.mark.parametrize("edge", EDGES)
def test_a_routers_differentiation_report_holds_every_order(edge):
    """A fixed router's report of its differentiation (`moe._differentiated`, a custom JVP: its parameters
    themselves, their tangent passed through) over a router's kernel scaled to the edge: every order finite
    wherever float64 is a normal float32 and the plain identity is, and every order that differentiates
    the kernel reports it."""
    from dew.nn import moe

    reports = []
    (kernel,) = normal_draw(3211, (8, 4), scale=SCALES[edge])
    (direction,) = normal_draw(3212, (8, 4), scale=SCALES[edge])
    (cotangent,) = normal_draw(3213, (8, 4))

    def reported(kernel):
        return moe._differentiated(functools.partial(reports.append, edge), kernel)

    assert_contract(reported, (kernel,), (direction,), cotangent, f"a router's report {edge}",
                    plain_fn=lambda kernel: kernel)
    assert reports


@pytest.mark.parametrize("edge", EDGES)
def test_an_expert_softmax_holds_every_order(edge):
    """A router's softmax over its experts (`moe.expert_softmax`, a custom derivative: its value summed once
    and divided as IEEE divides, its tangent a softmax's, `categorical.softmax_tangent`): every order finite
    wherever float64 is a normal float32 and the plain formula, jax.nn's softmax as written, is."""
    from dew.nn import moe

    def plain(logits):
        return jax.nn.softmax(logits, axis=-1)

    # A seed's router logits over eight experts and their direction at the edge, and a cotangent.
    assert_drawn_contract(moe.expert_softmax, contract_draw(14084, ((3, 8),), (3, 8)), SCALES[edge],
                          f"an expert softmax {edge}", truth_fn=plain, plain_fn=plain)


@pytest.mark.parametrize("edge", EDGES)
def test_the_fused_router_holds_every_order(edge):
    """The fused router's choice over a softmax's top three of eight experts (`kernels.router.routed`, a
    custom derivative whose tangent reads the kernel's own outputs, `categorical.softmax_tangent`;
    interpreted off a GPU at an H100's facts): the chosen weights renormalized over the chosen and as
    scored, and every expert's score, every order finite wherever float64 is a normal float32 and the plain
    formula is (jax.nn's softmax, `lax.top_k` on it, the chosen logits' softmax). Off the mesh alone: its
    kernel reads whole rows, so a mesh's automatic axis hands a router to XLA's arithmetic
    (`kernels.router.RouterCase.whole`), whose softmax holds its own contract
    (`test_an_expert_softmax_holds_every_order`)."""
    # Natively the target in effect stays, a GPU tier part's prepare's among them.
    interpreted = interprets()

    def fused(logits):
        with generation.assumed("sm90", interpreted=True) if interpreted else contextlib.nullcontext():
            renormalized, _, scores = router.routed(logits, top_k=3, normalized=True)
            scored, _, _ = router.routed(logits, top_k=3, normalized=False)
        return jnp.concatenate([renormalized.ravel(), scored.ravel(), scores.ravel()])

    def plain(logits):
        scores = jax.nn.softmax(logits, axis=-1)
        _, indices = jax.lax.top_k(scores, 3)
        chosen = (jax.nn.softmax(jnp.take_along_axis(logits, indices, axis=-1), axis=-1),
                  jnp.take_along_axis(scores, indices, axis=-1), scores)
        return jnp.concatenate([leaf.ravel() for leaf in chosen])

    # A seed's logits of three tokens over eight experts and their direction at the edge, and a cotangent of
    # the three outputs flattened.
    assert_drawn_contract(fused, contract_draw(14176, ((3, 8),), (3 * (3 + 3 + 8),)), SCALES[edge],
                          f"the fused router {edge}", truth_fn=plain, plain_fn=plain,
                          without=INTERPRETED_REMAT, placement="local")


@pytest.mark.parametrize("point", EXTREME_COTANGENTS)
@pytest.mark.parametrize("softmax", ["expert", "categorical"])
def test_a_softmaxs_pullback_of_a_cotangent_near_the_largest_holds_every_order(softmax, point):
    """A softmax's derivative (`categorical.softmax_tangent`, a router's `moe.expert_softmax` and
    `categorical.probabilities` alike) at a cotangent near float32's largest (`EXTREME_COTANGENTS`): its first
    orders finite wherever float64 is a normal float32 and its sums stay in range; and every order, reverse
    over forward and reverse over reverse among them, wherever the plain formula's is too (a where's
    unselected `-inf` made reverse over forward NaN where the plain formula's is finite).
    Past the first order a probability's own cotangent, `g - sum p g` at the logits' scale, lies past the
    range where the logits' does not; the softmax's second derivative takes the logits' directions whole,
    each over its row's binade (`categorical.tangent_at_logits`), so no order forms it (row 14098: reverse
    over reverse at unequal logits was NaN)."""
    logits, cotangent = EXTREME_COTANGENTS[point]
    (direction,) = normal_draw(14087, (1, len(logits)))
    args = ((jnp.asarray([logits], jnp.float32),), (direction,), jnp.asarray([cotangent], jnp.float32),
            f"{softmax} softmax's pullback, {point}")
    # Every function a module's, so each order's programs compile once across the points and both calls.
    assert_contract(_softmax(softmax), *args, truth_fn=_plain_softmax, taking=ORDER_SETS["first orders"])
    assert_contract(_softmax(softmax), *args, truth_fn=_plain_softmax, plain_fn=_plain_softmax)


def _plain_softmax(x):
    """JAX's softmax over the last axis: the plain formula a softmax's contract is held to."""
    return jax.nn.softmax(x, axis=-1)


@pytest.mark.parametrize("edge", LINEAR_EDGES)
def test_a_frozen_fp8_product_holds_every_order(edge):
    """A frozen FP8 kernel's product (`quantization.frozen_fp8_product`, its tangent the decoded kernel's):
    every order in the input finite wherever float64 is a normal float32 and the product with the kernel its
    codes decode to (each row's codes times its scale) is, the kernel a unit draw and the input at
    `LINEAR_EDGES`, so the product itself nears float32's ends: near the largest, the input's block scale
    applied before the kernel's had overflowed a product that did not (ledger 2715)."""
    from dew.quantization import FROZEN_FP8, frozen_fp8_leaves

    (kernel,) = normal_draw(475, (16, 8))
    leaves = frozen_fp8_leaves(kernel)
    # The forward's [out, in] E4M3 codes times each row's scale, decoded here apart from the product's own.
    decoded = (jnp.asarray(leaves["fp8_forward"]).astype(jnp.float32)
               * jnp.asarray(leaves["fp8_forward_scale"]).astype(jnp.float32)).T

    def frozen(x):
        from dew.quantization import frozen_fp8_product

        return frozen_fp8_product(x, *(leaves[name] for name in FROZEN_FP8))

    def plain(x):
        return x @ decoded.astype(x.dtype)

    (x,) = normal_draw(476, (5, 16), scale=LINEAR_EDGES[edge])
    (direction,) = normal_draw(477, (5, 16), scale=LINEAR_EDGES[edge])
    (cotangent,) = normal_draw(478, (5, 8))
    assert_contract(frozen, (x,), (direction,), cotangent, f"a frozen FP8 product {edge}", truth_fn=plain,
                    plain_fn=plain)


def _launch(meaning):
    """`meaning` bound as a launch of itself (`derivatives.bind`'s launch arm): its value and every
    derivative XLA's of it, through the launch's rule."""
    from dew.nn.derivatives import Realization, Statement, bind

    return bind(Statement("test_a_bound_launch_holds_every_order", meaning=meaning),
                Realization(meaning, launch=True))


@pytest.mark.parametrize("edge", EDGES)
def test_a_bound_launch_holds_every_order(edge):
    """An XLA program whose last operand is a parameter bound as a launch of itself (`derivatives.bind`'s
    launch arm: its value and every derivative XLA's of it, its reverse mode's cotangents leaving together):
    every order, forward and reverse, under a nested jit and a scan, in the rows and the parameter, finite
    wherever float64 is a normal float32 and wherever the program itself (its float64 run the truth) is, at
    values near float32's ends."""
    primals = normal_draw(6471, (4, 32, 64), (64,), scale=SCALES[edge])
    direction = normal_draw(6472, (4, 32, 64), (64,), scale=SCALES[edge])
    (cotangent,) = normal_draw(6473, (4, 32, 64))

    def plain(rows, weight):
        return jnp.tanh(rows) * weight + rows * rows

    assert_contract(_launch(plain), primals, direction, cotangent, f"a bound launch {edge}", plain_fn=plain)


@pytest.mark.parametrize("edge", EDGES)
def test_a_cpu_channel_blocked_convolution_holds_every_order(edge):
    """A float32 convolution whose channel contraction a CPU sums in blocks (`conv._channel_blocked`, rows
    15316, 15317: a launch bound to the one convolution as its meaning, its reverse mode the blocked sum's,
    the one convolution's where a partial leaves float32's range): every order, forward and reverse, under a
    nested jit and a scan, in the input and the kernel, finite wherever float64 is a normal float32 and
    wherever the one convolution (its float64 run the truth) is, at values near float32's ends."""
    from dew.nn.conv import _conv_general_dilated

    numbers = ("NHWC", "HWIO", "NHWC")
    primals = normal_draw(15316, (1, 4, 4, 128), (3, 3, 128, 64), scale=SCALES[edge])
    direction = normal_draw(15317, (1, 4, 4, 128), (3, 3, 128, 64), scale=SCALES[edge])
    (cotangent,) = normal_draw(15318, (1, 4, 4, 64))

    def blocked(x, w):
        return _conv_general_dilated(x, w, (1, 1), "SAME", dimension_numbers=numbers)

    def plain(x, w):
        return jax.lax.conv_general_dilated(x, w, (1, 1), "SAME", dimension_numbers=numbers)

    assert_contract(blocked, primals, direction, cotangent, f"a CPU channel-blocked convolution {edge}",
                    plain_fn=plain)


def test_a_launch_called_with_a_tree_of_operands_is_declared_with_its_layout():
    """A launch called with a tuple of sides beside its parameter (gemm's prologue and epilogue sides, its
    tables), differentiated: every span declared with its statement (`KernelGlue.layout`) is one a reader
    replays as the meaning, the statement's meaning called through its layout over the span's own operands
    making the span's own outputs, and the launch's value is among them, the one its value-producing span
    makes; the rule's spans (its forward's residuals, its pullback) are declared as none (row 13588's typed
    replay). A launch whose value closes over a value of the enclosing trace, which its span lifts to lead
    its operands, is declared as none: no layout of its meaning's call reads that prefix."""
    from jax.core import ShapedArray
    from reference_error import equations

    from dew.nn.derivative_kinds import KernelGlue, marked_call_p
    from dew.nn.derivatives import Realization, Statement, bind

    def meaning(sides, w):
        side, factor = sides
        return side * factor * w

    def declared_spans(closed):
        return [equation for equation in equations(closed.jaxpr) if equation.primitive is marked_call_p
                and isinstance(equation.params["kind"], KernelGlue) and equation.params["kind"].layout]

    statement = Statement("test_a_launch_bound_to_its_twin_holds_every_order", meaning=meaning)
    launched = bind(statement, Realization(meaning, launch=True))
    side, factor, w = jnp.arange(1.0, 4.0), jnp.float32(3.0), jnp.full((3,), 2.0)

    def loss(side, factor, w):
        return launched((side, factor), w).sum()

    closed = jax.make_jaxpr(jax.value_and_grad(loss, argnums=(0, 1, 2)))(side, factor, w)
    spans = declared_spans(closed)
    assert spans, closed

    def typed(atoms):
        avals = [atom.aval for atom in atoms]
        assert all(isinstance(aval, ShapedArray) for aval in avals), avals
        return [jax.ShapeDtypeStruct(aval.shape, aval.dtype) for aval in avals
                if isinstance(aval, ShapedArray)]

    for span in spans:
        kind = span.params["kind"]
        assert kind.declared is statement, kind
        replayed = jax.eval_shape(functools.partial(kind.layout, kind.declared.meaning), *typed(span.invars))
        assert jax.tree.leaves(replayed) == typed(span.outvars), (span, replayed)
    np.testing.assert_array_equal(np.asarray(spans[0].params["kind"].layout(meaning, side, factor, w)),
                                  np.asarray(launched((side, factor), w)))

    def enclosed(side, factor, w):
        def closing(sides, w):
            return sides[0] * factor * w

        held = bind(Statement("test_a_launch_bound_to_its_twin_holds_every_order", meaning=closing),
                    Realization(closing, launch=True))
        return held((side, side), w).sum()

    assert not declared_spans(jax.make_jaxpr(jax.grad(enclosed))(side, factor, w))


def test_a_launch_stating_its_own_pullback_takes_it_in_the_wide_pullbacks_place():
    """A launch bound with its own first-order reverse (`Realization.pulled`, a kernel's pullback: gemm's
    templates) and the `forward` it saves from: its gradient is that pullback's, reading the forward's saved
    value (`w + 1` where the meaning's derivative reads `w`), while forward mode stays the meaning's; a
    pullback's saved values or dropped outputs without a pullback of its own are refused (row 15786)."""
    from dew.nn.derivatives import Realization, Statement, bind

    def forward(x, w):
        return x * w, (w + 1.0,)

    def pulled(saved, operands, cotangent, live):
        (shifted,) = saved
        x, _ = operands
        (arrived,) = jax.tree.leaves(cotangent)
        found = {0: arrived * shifted, 1: (arrived * x).sum()}
        return tuple(found[index] for index in live)

    statement = Statement("test_a_launch_bound_to_its_twin_holds_every_order", meaning=lambda x, w: x * w)
    launched = bind(statement, Realization(lambda x, w: x * w, launch=True, pulled=pulled, forward=forward))
    x, w = jnp.arange(1.0, 4.0), jnp.asarray(2.0)
    in_x, in_w = jax.grad(lambda x, w: launched(x, w).sum(), argnums=(0, 1))(x, w)
    np.testing.assert_array_equal(np.asarray(in_x), np.full(3, 3.0, np.float32))
    assert float(in_w) == float(x.sum())
    tangent = jax.jvp(lambda x: launched(x, w), (x,), (jnp.ones(3),))[1]
    np.testing.assert_array_equal(np.asarray(tangent), np.full(3, 2.0, np.float32))
    with pytest.raises(ValueError):
        Realization(lambda x, w: x * w, launch=True, forward=forward)


def test_a_launchs_forward_is_told_the_leaves_a_derivative_reaches():
    """A launch bound with `Realization.live_forward` (its levels not nested, as `linear_tangent` takes
    it): its forward is told the leaves a derivative reaches (`live`), a weight the gradient holds still
    absent, its gradient its pullback's, and undifferentiated it runs its realization's value; a launch's
    policy on a realization that is no launch, and a live forward nested, are refused."""
    from dew.nn.derivatives import Realization, Statement, bind

    told = []

    def forward(x, w, *, live):
        told.append(tuple(live))
        return x * w, ()

    def pulled(saved, operands, cotangent, live):
        del saved
        x, w = operands
        (arrived,) = jax.tree.leaves(cotangent)
        found = {0: arrived * w, 1: (arrived * x).sum()}
        return tuple(found[index] for index in live)

    statement = Statement("test_a_launch_bound_to_its_twin_holds_every_order", meaning=lambda x, w: x * w)
    launched = bind(statement, Realization(lambda x, w: x * w, launch=True, pulled=pulled, forward=forward,
                                           nested=False, live_forward=True))
    x, w = jnp.arange(1.0, 4.0), jnp.asarray(2.0)
    np.testing.assert_array_equal(np.asarray(jax.grad(lambda x: launched(x, w).sum())(x)),
                                  np.full(3, 2.0, np.float32))
    assert told and told[-1] == (0,), told
    # Undifferentiated, it runs its realization's value: no live leaves to tell a forward.
    count = len(told)
    np.testing.assert_array_equal(np.asarray(launched(x, w)), np.asarray(x * w))
    assert len(told) == count, told
    for policy in ({"live_forward": True}, {"traced": True}):
        with pytest.raises(ValueError):
            Realization(lambda x, w: x * w, **policy)
    with pytest.raises(ValueError):
        Realization(lambda x, w: x * w, launch=True, pulled=pulled, forward=forward, live_forward=True)
    with pytest.raises(ValueError):
        Realization(lambda x, w: x * w, launch=True, nested=False, live_forward=True)


def _gathered_twice(tokens, matrix):
    """A meaning reading `tokens`' first row by two routes (a gather) into an fp32 product by `matrix`."""
    rows = tokens[jnp.asarray([0, 0])]
    return jnp.dot(rows.astype(jnp.float32), matrix.astype(jnp.float32))


def _tokens_cotangent(meaning, tokens, matrix):
    """The cotangent of `tokens` under `meaning(tokens, matrix)`, two routes' rows of 4 at output cotangents
    256 and -255.5: their sum 0.5 bf16 holds, where -255.5 rounded to bf16 first (-256) sums 0."""
    cotangent = jnp.zeros((2, 4), jnp.float32).at[:, 0].set(jnp.asarray([256.0, -255.5]))
    return jax.vjp(lambda tokens: meaning(tokens, matrix), tokens)[1](cotangent)[0]


def _second_order(meaning, tokens, matrix):
    """Forward over reverse: `_tokens_cotangent`'s tangent along `matrix`'s own values, under `jax.jit`."""
    return jax.jit(lambda: jax.jvp(functools.partial(_tokens_cotangent, meaning, tokens), (matrix,),
                                   (matrix,))[1])()


@pytest.mark.parametrize("jitted", [False, True], ids=["eager", "jit"])
def test_a_launchs_gathered_routes_sum_their_cotangents_wide(jitted):
    """A launch bound by its meaning (`_launch`) whose meaning reads one bf16 token's row by two routes (a
    gather) into an fp32 product: the token's cotangent the routes' cotangents 256 and -255.5 summed in
    float32 and rounded once, 0.5, as a kernel's pullback sums its routes, where the routes' cotangents
    each rounded to bf16 first (-255.5 to -256) summed 0 (a launch's wide pullback,
    `widening.wide_pullback`)."""

    matrix = jnp.eye(4, dtype=jnp.bfloat16)
    staged = jax.jit if jitted else (lambda function: function)
    pulled = staged(lambda tokens: _tokens_cotangent(_launch(_gathered_twice), tokens, matrix))(
        jnp.ones((1, 4), jnp.bfloat16))
    assert pulled.dtype == jnp.bfloat16
    assert float(pulled[0, 0]) == 0.5


def test_a_launchs_second_order_sums_its_gathered_routes_wide_and_leaves_the_rest_typed():
    """Forward over reverse through a launch bound by its meaning (`_launch`): the
    tangent of a bf16 token's cotangent along its matrix, the token's row read by two routes whose
    cotangents are 256 and -255.5, sums those routes in float32 and rounds once, 0.5, as the launch's first
    order does (`derivatives.linear_tangent`'s `wide_orders`, its pulled rule's tangent through
    `widening.wide_pullback`, row 13588), where each rounded to bf16 first summed 0. A launch whose routes
    meet nowhere (one row each, no gather) has the second order JAX's own, bit for bit."""

    def apart(tokens, matrix):
        return jnp.dot(tokens.astype(jnp.float32), matrix.astype(jnp.float32))

    matrix = jnp.eye(4, dtype=jnp.bfloat16)
    found = _second_order(_launch(_gathered_twice), jnp.ones((1, 4), jnp.bfloat16), matrix)
    assert found.dtype == jnp.bfloat16
    assert float(found[0, 0]) == 0.5, found
    rows = jnp.asarray([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]], jnp.bfloat16)
    np.testing.assert_array_equal(np.asarray(_second_order(_launch(apart), rows, matrix)),
                                  np.asarray(_second_order(apart, rows, matrix)))


@pytest.mark.parametrize("outputs", ["a structural None", "a second output"])
def test_a_launchs_second_order_reads_its_cotangents_by_its_outputs(outputs):
    """Forward over reverse through a launch bound by its meaning (`_launch`) whose meaning returns a
    structural None beside its value, or a second output the loss never reads: the gradient's tangent is the
    value's own (`2 dx` of `x^2`), its pullback reading one cotangent an array output
    (`widening.wide_pullback`, row 15871: a structural None read as a leaf gave one output two)."""
    meanings = {"a structural None": lambda x: (x * x, None), "a second output": lambda x: (x * x, x + 1.0)}
    launch = _launch(meanings[outputs])
    x, dx = jnp.asarray([1.5, -2.0], jnp.float32), jnp.asarray([0.25, 1.0], jnp.float32)
    _, second = jax.jvp(jax.grad(lambda x: jnp.sum(launch(x)[0])), (x,), (dx,))
    np.testing.assert_array_equal(np.asarray(second), np.asarray(2 * dx))


@pytest.mark.parametrize("wide", [True, False], ids=["wide", "typed"])
def test_a_launchs_second_order_pulls_an_output_no_pass_reached_back_as_zeros(wide):
    """A launch whose own pullback takes an output no reverse pass reached as None (`zero_cotangents`), its
    meaning a structural None beside two outputs, the loss reading the first alone: its gradient's tangent is
    `2 dx`, the unreached output's cotangent zeros of its type, the structural None none, whether its higher
    order's pullback sums its routes wide (`wide_orders`) or is JAX's own (row 15871)."""
    from dew.nn.derivative_kinds import KernelGlue

    def portable(x):
        return x * x, None, x + 1.0

    def forward(x):
        return portable(x), ()

    def backward(saved, operands, cotangent, live):
        del saved, live
        (x,) = operands
        square, _, shifted = cotangent
        return (2 * x * square if shifted is None else 2 * x * square + shifted,)

    launch = linear_tangent(forward, backward, portable, kind=KernelGlue(), live_cotangents=True,
                                       zero_cotangents=True, wide_orders=wide)
    x, dx = jnp.asarray([1.5, -2.0], jnp.float32), jnp.asarray([0.25, 1.0], jnp.float32)
    _, second = jax.jvp(jax.grad(lambda x: jnp.sum(launch(x)[0])), (x,), (dx,))
    np.testing.assert_array_equal(np.asarray(second), np.asarray(2 * dx))


def test_a_launchs_routes_sum_wide_through_a_declared_tangents_rule():
    """A launch whose meaning reads one bf16 token's row by two routes into the portable grouped projection
    (`xla_products.portable_projection`, a declared tangent whose rule, a marked span, rounds each route's
    cotangent to the row's bf16): its first order and its second along the matrix sum the routes' 256 and
    -255.5 in float32 and round once, 0.5, the wide pullback entering the rule's span
    (`widening.WIDENED_CALLS`), where the span bound typed rounded -255.5 to -256 first and summed 0 (rows
    15786, 13588)."""
    from dew.nn.kernels import xla_products

    def projected(tokens, matrix):
        rows = tokens[jnp.asarray([0, 0])]
        return xla_products.portable_projection(rows, matrix, jnp.asarray([2], jnp.int32), jnp.bfloat16,
                                                None, jnp.float32)

    tokens, matrix = jnp.ones((1, 4), jnp.bfloat16), jnp.eye(4, dtype=jnp.bfloat16)[None]
    launched = _launch(projected)
    first = jax.jit(functools.partial(_tokens_cotangent, launched))(tokens, matrix)
    second = _second_order(launched, tokens, matrix)
    assert (first.dtype, second.dtype) == (jnp.bfloat16, jnp.bfloat16)
    assert (float(first[0, 0]), float(second[0, 0])) == (0.5, 0.5), (first, second)


def test_a_launchs_overlapping_maximum_windows_sum_their_cotangents_wide():
    """A launch whose meaning takes overlapping maximum windows (width 2, stride 1) over bf16 `[1, 2, 1]` into
    float32, both windows selecting the middle input: its cotangent the windows' 256 and -255.5 summed in
    float32 and rounded once, 0.5 (JAX's reverse of a windowed maximum, `select_and_scatter_add`, among the
    sums `widening.SUMS`), where each rounded to bf16 first summed 0; its selection compares the operand's
    exact upcast, choosing as it did (row 15786)."""

    def windows(x):
        return jax.lax.reduce_window(x, -jnp.inf, jax.lax.max, (2,), (1,), "VALID").astype(jnp.float32)

    x = jnp.asarray([1.0, 2.0, 1.0], jnp.bfloat16)
    pulled = jax.jit(lambda x: jax.vjp(_launch(windows), x)[1](jnp.asarray([256.0, -255.5]))[0])(x)
    assert pulled.dtype == jnp.bfloat16
    assert [float(value) for value in pulled] == [0.0, 0.5, 0.0], pulled


def test_a_launchs_widened_checkpoint_replays_the_custom_derivative_its_recomputation_reads():
    """A launch whose meaning checkpoints a body reading `x` twice (a sum of routes in its reverse) through a
    custom derivative (`jax.nn.relu`'s): its widened checkpoint replays the recomputation's staged custom
    call as JAX binds one (`get_bind_params`, `programs.bound`), so its gradient is JAX's own, under
    `jax.jit` (row 15786)."""
    from contract_support import normal_drawn

    def meaning(x, w):
        return jax.checkpoint(lambda x: jax.nn.relu(x) * x)(x) * w

    def summed(function):
        return jax.jit(jax.grad(lambda x, w: function(x, w).sum(), argnums=(0, 1)))

    x, w = normal_drawn(15786, (8,), (8,))(0)
    found, expected = summed(_launch(meaning))(x, w), summed(meaning)(x, w)
    # Float32 throughout: nothing to widen, so the gradient is JAX's to the bit.
    for mine, theirs in zip(found, expected, strict=True):
        np.testing.assert_array_equal(np.asarray(mine), np.asarray(theirs))


def test_a_launchs_widened_branch_keeps_its_platforms_arms_unlowered():
    """A launch whose meaning chooses its arm by platform (`jax.lax.platform_dependent`), its CUDA arm reading
    a primitive no CPU lowers and each arm reading `x` twice (a sum of routes in its reverse): its widened
    `cond` is bound again with its branches' platforms (`programs._widened_cond`), so its gradient on a CPU
    lowers the CPU arm alone and is that arm's (row 15786)."""
    from jax.extend import core as jcore
    from jax.interpreters import ad, mlir

    gpu_only = jcore.Primitive("dew_test_gpu_only")
    gpu_only.def_abstract_eval(lambda x: x)
    ad.deflinear(gpu_only, lambda cotangent: [gpu_only.bind(cotangent)])
    mlir.register_lowering(gpu_only, mlir.lower_fun(lambda x: x, multiple_results=False), platform="cuda")

    def meaning(x, w):
        chosen = jax.lax.platform_dependent(x, cpu=lambda x: x * x, cuda=lambda x: gpu_only.bind(x) * x)
        return chosen * w

    x, w = jnp.arange(1.0, 5.0), jnp.full((4,), 3.0)
    found = jax.jit(jax.grad(lambda x, w: _launch(meaning)(x, w).sum()))(x, w)
    np.testing.assert_array_equal(np.asarray(found), np.asarray(2.0 * x * w))


@pytest.mark.mesh(devices=2)
def test_a_launchs_collective_route_stays_typed_beside_a_local_route():
    """A launch in a checked `shard_map` whose parameter, held whole, meets a split operand (`x w`: its
    reverse sums the shards' routes across devices) and is read locally too (`2 w`), both in bf16: the two
    routes meet in a local sum the wide pullback widens, while the collective stays a typed boundary
    (`widening.COLLECTIVES`): every collective of the gradient's program communicates bf16, never the
    float32 a widened route would carry (row 15786)."""
    from jax.core import ShapedArray
    from jax.sharding import AxisType, PartitionSpec
    from reference_error import equations

    from dew.nn import widening

    mesh = jax.make_mesh((2,), ("data",), axis_types=(AxisType.Auto,), devices=jax.devices()[:2])

    def meaning(x, w):
        return x * w, w * 2

    def local(x, w):
        made, kept = _launch(meaning)(x, w)
        return jax.lax.psum(made.sum(), "data") + kept.sum()

    split = jax.shard_map(local, mesh=mesh, in_specs=(PartitionSpec("data"), PartitionSpec()),
                          out_specs=PartitionSpec(), check_vma=True)
    x, w = jnp.ones((2, 4), jnp.bfloat16), jnp.full((4,), 2.0, jnp.bfloat16)
    closed = jax.make_jaxpr(jax.grad(split, argnums=1))(x, w)
    communicated = [str(atom.aval.dtype) for equation in equations(closed.jaxpr)
                    if equation.primitive in widening.COLLECTIVES for atom in equation.invars
                    if isinstance(atom.aval, ShapedArray) and jnp.issubdtype(atom.aval.dtype, jnp.floating)]
    assert communicated and set(communicated) == {"bfloat16"}, communicated


@pytest.mark.mesh(devices=2)
def test_a_launchs_placed_parameter_gradient_is_constrained_where_its_formation_reads_it():
    """A launch of `x w` bound by its meaning, its rows split over a data axis as fully sharded data
    parallelism splits them and its weight split over it as its layout places it, stating that placement
    (`Realization.placed`): the weight's gradient, a sum over the split rows, is constrained to that
    placement before the gradients' formation tie reads it (row 15877; the compiled step a projection's
    caller gates, `test_projection_shards`); unplaced, no constraint meets the tie. A placement of another
    count of parameter leaves is refused."""
    from jax.extend import core as jcore
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    from dew.nn.derivatives import Realization, Statement, bind

    mesh = jax.make_mesh((2,), ("data",), axis_types=(AxisType.Auto,), devices=jax.devices()[:2])
    split = NamedSharding(mesh, PartitionSpec("data"))

    def product(x, w):
        return jnp.dot(x, w, preferred_element_type=jnp.float32)

    x = jax.ShapeDtypeStruct((8, 16), jnp.float32, sharding=split)
    w = jax.ShapeDtypeStruct((16, 4), jnp.float32, sharding=split)

    def gradient(placed):
        launched = bind(Statement("test_a_bound_launch_holds_every_order", meaning=product),
                        Realization(product, launch=True, placed=placed))
        return lambda x, w: jax.grad(lambda w: launched(x, w).sum())(w)

    def constrained_into_formation(placed) -> bool:
        # A placement constraint whose result the formation's barrier reads, in any body of the program.
        def held(jaxpr) -> bool:
            constrained = {var for equation in jaxpr.eqns if equation.primitive.name == "sharding_constraint"
                           for var in equation.outvars}
            return any(equation.primitive is jax.lax.optimization_barrier_p
                       and constrained & set(equation.invars) for equation in jaxpr.eqns) or any(
                held(inner) for inner in jcore.subjaxprs(jaxpr))

        with jax.set_mesh(mesh):
            return held(jax.make_jaxpr(gradient(placed))(x, w).jaxpr)

    assert constrained_into_formation((PartitionSpec("data"),)) and not constrained_into_formation(())
    with pytest.raises(ValueError):
        constrained_into_formation((PartitionSpec("data"), None))
    # Refused with the parameter held still too: the input's cotangent alone is formed.
    launched = bind(Statement("test_a_bound_launch_holds_every_order", meaning=product),
                    Realization(product, launch=True, placed=(PartitionSpec("data"), None)))
    with pytest.raises(ValueError):
        jax.grad(lambda x: launched(x, jnp.ones((16, 4))).sum())(jnp.ones((8, 16)))


@pytest.mark.mesh(devices=2)
def test_a_launchs_widened_jit_keeps_its_shardings():
    """A launch whose meaning holds a jit placing its result replicated over a split operand, reading it twice
    (a sum of routes in its reverse): its widened jit is bound again with its own shardings
    (`programs._widened_call`), so its gradient is placed as JAX's own and holds its values (row 15786)."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    mesh = jax.make_mesh((2,), ("rows",), axis_types=(AxisType.Explicit,), devices=jax.devices()[:2])
    whole = NamedSharding(mesh, PartitionSpec())

    def meaning(x, w):
        return jax.jit(lambda x: x * x, out_shardings=whole)(x) * w

    def summed(function):
        return jax.jit(jax.grad(lambda x, w: function(x, w).sum()))

    with jax.set_mesh(mesh):
        x = jax.device_put(jnp.arange(1.0, 9.0), NamedSharding(mesh, PartitionSpec("rows")))
        w = jax.device_put(jnp.full((8,), 3.0), whole)
        found, expected = summed(_launch(meaning))(x, w), summed(meaning)(x, w)
    assert found.sharding.spec == expected.sharding.spec, (found.sharding, expected.sharding)
    np.testing.assert_array_equal(np.asarray(found), np.asarray(expected))


@pytest.mark.parametrize("inner", ["inline", "jit"])
@pytest.mark.parametrize("staging", ["jax.jit", "dew.jit"])
def test_a_launchs_wide_derivative_reads_its_upcasts_narrow_under_any_jit(staging, inner):
    """A gated MLP launched by its meaning (`_launch`), which rounds its hidden value and
    its output to bf16, its pullback wide (`widening.wide_pullback`), its gradients traced by JAX's jit and
    by Dew's: each product of its backward whose operands are bf16 values or their exact upcasts (the
    pre-activations and the output recomputed, the hidden value's cotangent, the down projection's weight
    gradient) reads bf16 inputs and sums in float32 as the derivative is derived (`widening.narrowed`, row
    15786), where it read the upcast float32 values; the gate's and up's weight gradients and the input's
    cotangent read SwiGLU's float32 cotangent (no upcast's) as it is, summed in float32. Each product is
    told by its operands' shapes, each pair one product's. Each product its own `jax.jit` (`inner`), which the
    widening keeps a jit, is narrowed within it alike (row 15862). Its value and gradients hold check 1
    against float64."""
    from contract_support import normal_drawn
    from reference_error import equations, with_gradients

    import dew

    def multiplied(left, right):
        return jax.lax.dot_general(left, right, (((left.ndim - 1,), (0,)), ((), ())),
                                   preferred_element_type=jnp.float32)

    product = jax.jit(multiplied) if inner == "jit" else multiplied

    def mlp(x, weights):
        gate, up, down = weights
        hidden = (jax.nn.silu(product(x, gate)) * product(x, up)).astype(jnp.bfloat16)
        return product(hidden, down).astype(jnp.bfloat16)

    def launched(x, gate, up, down):
        return _launch(mlp)(x, (gate, up, down))

    def plain(x, gate, up, down):
        return mlp(x, (gate, up, down))

    def wide(x, gate, up, down):
        x, gate, up, down = (each.astype(jnp.float64) for each in (x, gate, up, down))
        return (jax.nn.silu(x @ gate) * (x @ up)) @ down

    rows, width, hidden, out = 64, 128, 256, 96
    sizes = ((rows, width), (width, hidden), (width, hidden), (hidden, out))
    staged = jax.jit if staging == "jax.jit" else dew.jit
    stepped = staged(with_gradients(launched))
    traced = stepped.trace(*(jax.ShapeDtypeStruct(size, jnp.bfloat16) for size in (*sizes, (rows, out))))

    def pair(*shapes):
        return tuple(sorted(tuple(shape) for shape in shapes))

    found = {}
    for equation in equations(traced.jaxpr):
        if equation.primitive is jax.lax.dot_general_p:
            read = equation.invars[:2]
            found.setdefault(pair(*(atom.aval.shape for atom in read)), set()).add(
                (*sorted(str(atom.aval.dtype) for atom in read), str(equation.outvars[0].aval.dtype)))
    narrow = ("bfloat16", "bfloat16", "float32")
    # The pre-activations (x by the gate or up), the output (hidden by down), the hidden value's cotangent
    # (the output's by down) and down's weight gradient (hidden by the output's cotangent).
    for shapes in (pair((rows, width), (width, hidden)), pair((rows, hidden), (hidden, out)),
                   pair((rows, out), (hidden, out)), pair((rows, hidden), (rows, out))):
        assert found[shapes] == {narrow}, (shapes, found)
    # The gate's and up's weight gradients (x by SwiGLU's cotangent) and the input's cotangent (SwiGLU's by
    # the gate or up): SwiGLU's float32 cotangent read as it is, never narrowed, each summed in float32.
    for shapes in (pair((rows, width), (rows, hidden)), pair((rows, hidden), (width, hidden))):
        assert found[shapes] and all(
            "float32" in dtypes[:2] and dtypes[2] == "float32" for dtypes in found[shapes]), (shapes, found)
    operands = normal_drawn(15786, *sizes, dtype=jnp.bfloat16)
    cotangent = normal_drawn(15787, (rows, out), dtype=jnp.bfloat16)
    assert_as_exact(stepped, jax.jit(with_gradients(plain)), lambda seed: (*operands(seed), *cotangent(seed)),
                    f"a launch's wide derivative, {staging}", seeds=8, truth_fn=with_gradients(wide))


def test_a_launchs_derivatives_read_its_meanings_own_roundings():
    """nGPT's hidden activations (`ngpt.normed_hidden`, a launch of its meaning,
    `derivatives.bind`'s launch arm), whose meaning rounds each gained gate to the gate's float16: a gate of 1
    by a gain of 2^-26 is 0 there, so the up projection's direction moves nothing it multiplies. Forward mode
    and the wide pullback read the meaning as typed (`widening.wide_pullback`): the frozen features' tangent
    and the up projection's cotangent there are 0, where a meaning retraced over float32 operands kept 2^-26
    and moved both (row 15786). The live features' tangent moves."""
    from dew.nn import ngpt

    frozen, width = 4, 8
    gate = jnp.ones((2, width), jnp.float16)
    up = jnp.ones((2, width), jnp.float32)
    gate_gain = jnp.asarray([2.0 ** -26] * frozen + [1.0] * (width - frozen), jnp.float32)
    up_gain = jnp.ones((width,), jnp.float32)
    operands = (gate, up, gate_gain, up_gain)
    direction = (jnp.zeros_like(gate), jnp.broadcast_to(2.0 ** 10 * jnp.arange(1.0, width + 1), up.shape),
                 jnp.zeros_like(gate_gain), jnp.zeros_like(up_gain))

    def hidden(gate, up, gate_gain, up_gain):
        return ngpt.normed_hidden(gate, up, gate_gain, up_gain, 1.0, jnp.multiply)

    tangent = jax.jit(lambda: jax.jvp(hidden, operands, direction)[1])()
    pulled = jax.jit(lambda: jax.vjp(hidden, *operands)[1](jnp.ones((2, width), jnp.float16)))()
    assert not np.asarray(tangent[:, :frozen], np.float64).any(), tangent
    assert np.asarray(tangent[:, frozen:], np.float64).all(), tangent
    assert not np.asarray(pulled[1][:, :frozen], np.float64).any(), pulled[1]


@pytest.mark.mesh(devices=2)
def test_a_placed_upcast_a_product_reads_narrow_keeps_its_placement():
    """A product of a bf16 matrix and a bf16 operand whose upcast also places it (its rows split over two
    devices, gathered whole as float32), narrowed (`widening.narrowed`): the product reads the placed upcast
    rounded back where it lies, never its row-split source, so its result is placed as the program places it
    (whole) and holds its values (row 15786)."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    from dew.nn import widening

    mesh = jax.make_mesh((2,), ("rows",), axis_types=(AxisType.Explicit,), devices=jax.devices()[:2])

    def program(x, w):
        whole = jnp.astype(x, jnp.float32, device=NamedSharding(mesh, PartitionSpec()))
        return jax.lax.dot_general(whole, w.astype(jnp.float32), (((1,), (0,)), ((), ())))

    with jax.set_mesh(mesh):
        x = jax.device_put(jnp.arange(32, dtype=jnp.bfloat16).reshape(8, 4),
                           NamedSharding(mesh, PartitionSpec("rows")))
        w = jax.device_put(jnp.ones((4, 2), jnp.bfloat16), NamedSharding(mesh, PartitionSpec()))
        plain = jax.jit(program)(x, w)
        narrow = jax.jit(widening.narrowed(program))(x, w)
    assert narrow.sharding.spec == plain.sharding.spec, (narrow.sharding, plain.sharding)
    np.testing.assert_array_equal(np.asarray(narrow), np.asarray(plain))


def test_narrowing_reaches_the_bodies_the_widening_keeps_and_leaves_a_kernels_and_a_rules_as_written():
    """A product of two bf16 values' upcasts within a jit, a checkpoint and a marked span reads them in bf16
    once narrowed (`widening.narrowed_products`, by each body's own binders: row 15862), its sum float32;
    within a Pallas kernel, whose body XLA never sees, and a custom rule's primal, whose rule is its own, it
    reads the float32 upcasts as written."""
    from jax.core import ShapedArray
    from jax.experimental import pallas as pl
    from jax.extend import core as jcore

    from dew.nn import programs, widening
    from dew.nn.derivative_kinds import Protected, marked_call_p
    from dew.nn.derivatives import marked

    def upcast_product(x, w):
        return jax.lax.dot_general(x.astype(jnp.float32), w.astype(jnp.float32), (((1,), (0,)), ((), ())))

    def kernel(x_ref, w_ref, out_ref):
        out_ref[...] = upcast_product(x_ref[...], w_ref[...])

    ruled = jax.custom_jvp(upcast_product)
    ruled.defjvp(lambda primals, tangents: (upcast_product(*primals),
                                            upcast_product(tangents[0], primals[1])
                                            + upcast_product(primals[0], tangents[1])))

    def program(x, w):
        launched = pl.pallas_call(kernel, out_shape=jax.ShapeDtypeStruct((8, 8), jnp.float32),
                                  interpret=True)(x, w)
        return (jax.jit(upcast_product)(x, w), jax.checkpoint(upcast_product)(x, w),
                marked(Protected(), upcast_product)(x, w), launched, ruled(x, w))

    operand = jnp.ones((8, 8), jnp.bfloat16)
    narrowed = widening.narrowed_products(jax.make_jaxpr(program)(operand, operand).jaxpr)
    calls = {jcore.primitives.jit_p: "jit", jcore.primitives.remat_p: "checkpoint", marked_call_p: "span",
             jcore.primitives.custom_jvp_call_p: "rule"}
    read = {}
    for equation in narrowed.eqns:
        call = "kernel" if programs.opaque(equation) else calls.get(equation.primitive)
        for body in jcore.jaxprs_in_params(equation.params) if call else ():
            read.setdefault(call, set()).update(
                tuple(str(atom.aval.dtype) for atom in (*inner.invars[:2], inner.outvars[0])
                      if isinstance(atom.aval, ShapedArray))
                for inner in programs.equations(body) if inner.primitive is jax.lax.dot_general_p)
    narrow, wide = ("bfloat16", "bfloat16", "float32"), ("float32", "float32", "float32")
    assert read == {"jit": {narrow}, "checkpoint": {narrow}, "span": {narrow}, "kernel": {wide},
                    "rule": {wide}}, read


def test_a_products_narrowing_rounds_back_in_the_products_own_context():
    """An exact upcast made in a caller's name scope and read by a product within a jit, in the product's
    own: the narrowing rounds the binder back beside the product (`widening.narrowed_products`, row 15862),
    the product reading bf16, and the cast takes the product's equation context and source, never the
    caller's upcast's."""
    from jax.core import ShapedArray
    from jax.extend import core as jcore

    from dew.nn import programs, widening

    def inner(wide, w):
        with jax.named_scope("product"):
            return jax.lax.dot_general(wide, w.astype(jnp.float32), (((1,), (0,)), ((), ())))

    def program(x, w):
        with jax.named_scope("caller"):
            wide = x.astype(jnp.float32)
        return jax.jit(inner)(wide, w)

    operand = jnp.ones((8, 8), jnp.bfloat16)
    narrowed = widening.narrowed_products(jax.make_jaxpr(program)(operand, operand).jaxpr)
    [call] = [equation for equation in narrowed.eqns if equation.primitive is jcore.primitives.jit_p]
    body = list(programs.equations(call.params["jaxpr"]))
    [product] = [equation for equation in body if equation.primitive is jax.lax.dot_general_p]
    [cast] = [equation for equation in body if equation.primitive is jax.lax.convert_element_type_p
              and equation.params["new_dtype"] == jnp.bfloat16]
    read = [str(atom.aval.dtype) for atom in product.invars if isinstance(atom.aval, ShapedArray)]
    assert read == ["bfloat16", "bfloat16"], product
    assert "product" in str(product.source_info.name_stack), product.source_info.name_stack
    assert (cast.source_info, cast.ctx) == (product.source_info, product.ctx), cast


def test_a_widened_spans_kind_states_nothing_its_widened_body_does_not_hold():
    """A launch whose meaning marks its product of a token's row read by two routes as a protected span
    naming its operation (`Protected.computes`), which JAX differentiates as a call: the wide pullback enters
    the span's transpose, so the routes' 256 and -255.5 sum to 0.5 where the span bound typed rounded
    -255.5 to -256, and binds it with its classification alone (`derivative_kinds.undeclared`): its body's
    cotangent is float32 where the operation it named returned bf16 rows, so it names none. The forward's
    span, recomputed typed, keeps its name (row 13588)."""
    from jax.core import ShapedArray

    from dew.nn import programs
    from dew.nn.derivative_kinds import Protected, marked_call_p
    from dew.nn.derivatives import marked

    def product(rows, matrix):
        return jnp.dot(rows.astype(jnp.float32), matrix.astype(jnp.float32))

    def meaning(tokens, matrix):
        return marked(Protected(computes=product), product)(tokens[jnp.asarray([0, 0])], matrix)

    tokens, matrix = jnp.ones((1, 4), jnp.bfloat16), jnp.eye(4, 3, dtype=jnp.bfloat16)
    cotangent = jnp.zeros((2, 3), jnp.float32).at[:, 0].set(jnp.asarray([256.0, -255.5]))

    def pulled(tokens):
        return jax.vjp(lambda tokens: _launch(meaning)(tokens, matrix), tokens)[1](cotangent)[0]

    assert float(jax.jit(pulled)(tokens)[0, 0]) == 0.5
    spans = set()
    for equation in programs.equations(jax.make_jaxpr(pulled)(tokens).jaxpr):
        kind, aval = equation.params.get("kind"), equation.outvars[0].aval if equation.outvars else None
        if (equation.primitive is marked_call_p and isinstance(kind, Protected)
                and isinstance(aval, ShapedArray)):
            spans.add((tuple(aval.shape), str(aval.dtype), kind.computes is product))
    # The forward's product, its rows' shape by the matrix's columns, named; the transpose's rows'
    # cotangent, widened to float32, unnamed.
    assert spans == {((2, 3), "float32", True), ((2, 4), "float32", False)}, spans


def test_an_fp8_codes_product_holds_every_order():
    """`gemm.fp8_codes_product` (FP8 codes' product through the template's converting launch on an A100,
    `linear_tangent`, row 8548): every order in its rows, each a draw cast to E4M3, against the codes'
    exact values' plain product; the frozen matrix takes no cotangent."""
    (raw,) = normal_draw(8548, (128, 256), scale=1.0)
    matrix = raw.astype(jnp.float8_e4m3fn)
    (x,) = normal_draw(8552, (64, 256), scale=1.0)
    (dx,) = normal_draw(8553, (64, 256), scale=1.0)
    (cotangent,) = normal_draw(8554, (64, 128))

    def product(rows):
        choose = contextlib.nullcontext() if automatic_axes() else generation.chosen(grouped_matmul="mosaic")
        with choose:
            return gemm.fp8_codes_product(rows.astype(jnp.float8_e4m3fn), matrix, out_dtype=jnp.float32,
                                          interpret_on_cpu=True)

    def plain(rows):
        return jax.lax.dot_general(rows.astype(jnp.float8_e4m3fn).astype(jnp.float32),
                                   matrix.astype(jnp.float32), (((1,), (1,)), ((), ())),
                                   precision=jax.lax.Precision.HIGHEST)

    with generation.assumed("sm80"):
        assert_contract(product, (x,), (dx,), cotangent, "fp8 codes product", truth_fn=plain, plain_fn=plain,
                        without=INTERPRETED_REMAT)


@pytest.mark.parametrize("edge", EDGES)
def test_a_window_product_holds_every_order(edge):
    """`gemm.window_product` (a lossless bfloat16 window decoded in the template's stages, `linear_tangent`,
    row 5387): every order in its rows finite against the decoded matrix's plain product, interpreted on the
    template's route, and grouped on XLA's (`xla_products.decoded_dot`'s ragged dot and its declared
    transpose; its frozen weights take no tangent)."""
    from dew.nn.kernels import formats

    depth = 256
    weights = normal_draw(5387, (depth, 64), scale=0.02)[0].astype(jnp.bfloat16)
    window = formats.Bf16Window.of(np.asarray(weights))
    banked = formats.Bf16Window.of(np.stack([np.asarray(weights), np.asarray(weights)[:, ::-1]]))
    sizes = jnp.asarray([24, 40], jnp.int32)
    (x,) = normal_draw(5388, (64, depth), scale=SCALES[edge])
    (dx,) = normal_draw(5389, (64, depth), scale=SCALES[edge])
    (cotangent,) = normal_draw(5390, (64, 64))

    def product(rows):
        choose = contextlib.nullcontext() if automatic_axes() else generation.chosen(grouped_matmul="mosaic")
        with choose:
            return gemm.window_product(rows, window, out_dtype=jnp.float32, interpret_on_cpu=True)

    def grouped(rows):
        with generation.chosen(grouped_matmul="xla"):
            return gemm.window_product(rows, banked, sizes, out_dtype=jnp.float32)

    def plain(rows):
        return jax.lax.dot(rows.astype(jnp.bfloat16), weights, preferred_element_type=jnp.float32)

    def plain_grouped(rows):
        rows = rows.astype(jnp.bfloat16)
        return jnp.concatenate([plain(rows[:24]), jax.lax.dot(rows[24:], weights[:, ::-1],
                                                              preferred_element_type=jnp.float32)])

    with generation.assumed("sm90"):
        assert_contract(product, (x,), (dx,), cotangent, f"window product {edge}", truth_fn=plain,
                        plain_fn=plain, without=INTERPRETED_REMAT)
        assert_contract(grouped, (x,), (dx,), cotangent, f"grouped window product {edge}",
                        truth_fn=plain_grouped, plain_fn=plain_grouped, without=INTERPRETED_REMAT)


def test_a_softmax_tangents_derivatives_in_its_probabilities_are_finite_where_a_centering_overflows():
    """`categorical.softmax_tangent`'s derivative in its probabilities, and that derivative differentiated
    again, at `[0, -1]`'s probabilities and a direction `[A, -A]` (`A = 3 2^126`) whose second entry's
    centering alone overflows, which reverse over reverse and reverse over forward take: finite, as float64's
    are (`[0.067 A, 0.298 A]`; `A [-p1^2, p0 p1] / (p0 + p1)^3`, `[-0.072 A, 0.197 A]`), its every operand
    past the range replaced before arithmetic reads it (the unselected branch's
    `p (m - mean)`, `-inf`, times its zero cotangent gave NaN where the derivative is finite)."""
    from dew.nn import categorical

    probability = jax.nn.softmax(jnp.asarray([[0.0, -1.0]], jnp.float32), axis=-1)
    moving = jnp.asarray([[3 * 2.0**126, -3 * 2.0**126]], jnp.float32)
    weights = jnp.asarray([[0.5, 0.25]], jnp.float32)
    first = jax.grad(lambda p: jnp.sum(weights * categorical.softmax_tangent(p, moving)))(probability)
    # Along the first probability alone, so the mean's tangent and the derivative are in range.
    along = jnp.asarray([[1.0, 0.0]], jnp.float32)

    def tangent(probability):
        return jnp.sum(weights * jax.jvp(lambda p: categorical.softmax_tangent(p, moving), (probability,),
                                         (along,))[1])

    second = jax.grad(tangent)(probability)
    for found in (first, second):
        assert np.all(np.isfinite(np.asarray(found))), found


def test_a_softmax_tangents_derivative_in_its_probabilities_alone_keeps_a_negative_zero():
    """`categorical.softmax_tangent`'s derivative in its probabilities alone, at `[0.5, 0.5]` along `[1, -1]`,
    its direction held at `[+0, +0]`: the second entry's change is the mean's limbs' alone, each a -0, whose
    exact sum is IEEE's -0 (the six limbs stacked as one term ahead of the aligned
    sum's derivative made the entry's still limbs +0 terms, and the change +0)."""
    from dew.nn import categorical

    probability = jnp.asarray([[0.5, 0.5]], jnp.float32)
    moving = jnp.zeros((1, 2), jnp.float32)
    _, change = jax.jvp(lambda p: categorical.softmax_tangent(p, moving), (probability,),
                        (jnp.asarray([[1.0, -1.0]], jnp.float32),))
    second = np.asarray(change)[0, 1]
    assert second == 0 and np.signbit(second), change


@pytest.mark.parametrize("softmax", ["expert", "categorical"])
def test_a_softmaxs_derivative_whose_weighted_sum_cancels_is_exact_whatever_its_mass(softmax):
    """A softmax's tangent and pullback at three equal logits, whose rounded probabilities' mass is not one
    (`3 float32(1/3) = 1 + 2^-25`), along `[2^100, -2^100, 0]`, whose weighted sum cancels: `[p 2^100,
    -p 2^100, 0]` exactly, its mean the weighted sum over the mass, zero (a mean that
    took the mass for one left `p 2^75` in the third entry)."""
    logits = jnp.zeros((3,), jnp.float32)
    row = jnp.asarray([2.0**100, -(2.0**100), 0.0], jnp.float32)
    probability = np.asarray(_softmax(softmax)(logits))
    expected = np.asarray([probability[0] * 2.0**100, -probability[1] * 2.0**100, 0.0], np.float32)
    _, tangent = jax.jvp(_softmax(softmax), (logits,), (row,))
    _, pullback = jax.vjp(_softmax(softmax), logits)
    (pulled,) = pullback(row)
    for found in (tangent, pulled):
        np.testing.assert_array_equal(np.asarray(found), expected)


@pytest.mark.parametrize("softmax", ["expert", "categorical"])
def test_a_softmaxs_tied_class_keeps_its_share_beside_a_pivot_of_one(softmax):
    """A softmax's pullback at logits `[0, 0, -20]` (`p = [1/2, 1/2, 1.03e-9]`) along `[1, 1, 0]` gives the
    tied class its share `p_1 p_2 / sum p`, rounded once, and its tangent along `[0, 0, 1]` that share's
    negative: each entry's difference to the pivot less the mean's, the pivot of one never rounded into the
    mean (`1 - 1.03e-9` rounded to one gave the tied class zero and the pivot twice its
    share)."""
    logits = jnp.asarray([0.0, 0.0, -20.0], jnp.float32)
    probability = np.asarray(_softmax(softmax)(logits), np.float64)
    share = np.float32(probability[1] * probability[2] / probability.sum())
    _, pullback = jax.vjp(_softmax(softmax), logits)
    (pulled,) = pullback(jnp.asarray([1.0, 1.0, 0.0], jnp.float32))
    _, tangent = jax.jvp(_softmax(softmax), (logits,), (jnp.asarray([0.0, 0.0, 1.0], jnp.float32),))
    assert np.asarray(pulled)[1] == share
    assert np.asarray(tangent)[1] == -share


@pytest.mark.parametrize("softmax", ["expert", "categorical"])
def test_a_softmaxs_derivative_over_no_rows_is_empty(softmax):
    """A softmax's tangent and pullback over a batch of no rows are empty, as its value is (a bound read off
    the first row raised `IndexError`)."""
    logits = jnp.zeros((0, 4), jnp.float32)
    _, tangent = jax.jvp(_softmax(softmax), (logits,), (logits,))
    _, pullback = jax.vjp(_softmax(softmax), logits)
    (pulled,) = pullback(logits)
    assert tangent.shape == pulled.shape == (0, 4)


@pytest.mark.parametrize(("softmax", "dtype"), [("expert", jnp.float32), ("expert", jnp.bfloat16),
                                                ("categorical", jnp.float32)])
def test_a_softmaxs_derivative_of_a_constant_is_zero_whatever_its_probabilities_round_to(softmax, dtype):
    """A softmax's derivative maps a constant direction to zero and pulls a constant cotangent back to zero,
    exactly, near the format's largest, where its probabilities' rounded sum is not one (`[0, -17]`:
    `[1, 4.1e-8]` in float32): each entry taken from its difference to the pivot's (centering on `sum p g`
    gave `3 2^126` twice a gradient of `+-8.4e23`)."""
    logits = jnp.asarray([0.0, -17.0], dtype)
    constant = jnp.full((2,), 3 * 2.0**126, dtype)
    _, tangent = jax.jvp(_softmax(softmax), (logits,), (constant,))
    _, pullback = jax.vjp(_softmax(softmax), logits)
    (pulled,) = pullback(constant)
    np.testing.assert_array_equal(np.asarray(tangent, np.float32), np.zeros(2, np.float32))
    np.testing.assert_array_equal(np.asarray(pulled, np.float32), np.zeros(2, np.float32))


def test_a_softmaxs_tangent_keeps_a_mean_whose_weighed_terms_fall_below_the_normal_range():
    """`categorical.softmax_tangent` of probabilities `[1/4, 1/4]` beside 128 of `1/256` along a direction of
    `2^-121` on the first two classes: the mean is `2^-122`, each of its 128 weighed terms `-2^-129` below the
    normal range, and the second class's tangent `1/4 (2^-121 - 2^-122) = 2^-124`, a normal float32 the map
    computes exactly, on a CPU that flushes subnormals too (the terms flushed and it
    read zero)."""
    from dew.nn import categorical

    probability = jnp.asarray([[0.25, 0.25] + [1 / 256] * 128], jnp.float32)
    direction = jnp.asarray([[2.0**-121, 2.0**-121] + [0.0] * 128], jnp.float32)
    tangent = np.asarray(jax.jit(categorical.softmax_tangent)(probability, direction))
    assert tangent[0, 1] == np.float32(2.0**-124), tangent[0, :2]


@pytest.mark.mesh
def test_a_softmaxs_tangent_of_a_replicated_direction_beside_split_probabilities_sums_back_in_a_checked_map():
    """`categorical.softmax_tangent` in a checked `shard_map` over two devices, its probabilities' rows split
    across them and its direction held whole: the direction's gradient each shard's partial summed over the
    axis, on par with the unsharded call's sum of both halves' from float64 (check 1: two programs, which
    XLA promises no common bits), where its unsummed pullback reached JAX's replicated
    accumulator."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    from dew.nn import categorical

    # Auto, so the gate compiles each arm with no mesh context: the shard_map names its mesh.
    mesh = jax.make_mesh((2,), ("data",), axis_types=(AxisType.Auto,), devices=jax.devices()[:2])
    rows, held = (NamedSharding(mesh, spec) for spec in (PartitionSpec("data"), PartitionSpec()))

    def summed(probability, weights, direction):
        return jnp.sum(categorical.softmax_tangent(probability, direction) * weights)

    def local(probability, weights, direction):
        return jax.lax.psum(summed(probability, weights, direction), "data")

    split = jax.shard_map(local, mesh=mesh, in_specs=(PartitionSpec("data"), PartitionSpec("data"),
                                                      PartitionSpec()), out_specs=PartitionSpec(),
                          check_vma=True)

    def sharded(probability, weights, direction):
        placed = (jax.device_put(probability, rows), jax.device_put(weights, rows),
                  jax.device_put(direction, held))
        return jax.grad(split, argnums=2)(*placed)

    def halves(probability, weights, direction):
        def both(direction):
            halves = (slice(0, 2), slice(2, 4))
            return sum(summed(probability[half], weights[half], direction) for half in halves)

        return jax.grad(both)(direction)

    def wide(probability, weights, direction):
        # The truth over the gate's float64 widening of the draw.
        with jax.enable_x64(new_val=True):
            return halves(probability, weights, direction)

    def draw(seed):
        logits, weights, direction = normal_draw(14088 + seed, (4, 3), (4, 3), (2, 3))
        return np.asarray(jax.nn.softmax(logits, axis=-1)), np.asarray(weights), np.asarray(direction)

    assert_as_exact(sharded, jax.jit(halves), draw, "a softmax tangent's split pullback", seeds=16,
                    truth_fn=wide)


@pytest.mark.mesh
def test_a_softmaxs_tangent_over_classes_an_explicit_axis_splits_is_the_unsplit_ones():
    """`categorical.softmax_tangent` of probabilities and a direction whose classes an Explicit axis of two
    devices splits: the tangent and the direction's gradient each placed as the direction is and the
    unsplit call's, exactly, at dyadic operands whose every product and sum is exact however a program fuses
    them (a concatenation of the class-split terms with their replicated pivot was
    refused)."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    from dew.nn import categorical

    mesh = jax.make_mesh((2,), ("class",), axis_types=(AxisType.Explicit,), devices=jax.devices()[:2])
    probability = jnp.asarray([[0.5, 0.25, 0.125, 0.125], [0.125, 0.5, 0.25, 0.125]])
    weights = jnp.asarray([[1.0, -2.0, 4.0, 2.0], [-1.0, 3.0, 2.0, 1.0]])
    direction = jnp.asarray([[2.0, -1.0, 1.0, 4.0], [1.0, 1.0, -2.0, 3.0]])

    def both(probability, weights, direction):
        tangent = categorical.softmax_tangent(probability, direction)
        def weighed(d):
            return jnp.sum(categorical.softmax_tangent(probability, d) * weights)

        return tangent, jax.grad(weighed)(direction)

    whole = both(probability, weights, direction)
    classes = NamedSharding(mesh, PartitionSpec(None, "class"))
    with jax.set_mesh(mesh):
        placed = [jax.device_put(each, classes) for each in (probability, weights, direction)]
        found = jax.jit(both)(*placed)
    for split, plain in zip(found, whole, strict=True):
        assert split.sharding.is_equivalent_to(classes, 2), split.sharding
        np.testing.assert_array_equal(np.asarray(split), np.asarray(plain))


@pytest.mark.mesh
def test_a_softmaxs_tangent_of_a_replicated_direction_beside_explicit_split_probabilities_is_placed_so():
    """`categorical.softmax_tangent` of a replicated direction beside probabilities whose rows an Explicit
    axis of two devices splits: the direction's gradient placed as the direction is and the unsharded call's,
    exactly, at dyadic probabilities, weights and direction whose every product and sum is exact however a
    program fuses them (the pullback's split placement reached the replicated
    accumulator)."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    from dew.nn import categorical

    mesh = jax.make_mesh((2,), ("data",), axis_types=(AxisType.Explicit,), devices=jax.devices()[:2])
    probability = jnp.asarray([[0.5, 0.25, 0.25], [0.25, 0.5, 0.25], [0.25, 0.25, 0.5], [0.5, 0.25, 0.25]])
    weights = jnp.asarray([[1.0, -2.0, 4.0], [-1.0, 3.0, 2.0], [2.0, 1.0, -3.0], [4.0, -4.0, 1.0]])
    direction = jnp.asarray([[2.0, -1.0, 1.0], [1.0, 1.0, -2.0], [-4.0, 2.0, 1.0], [3.0, 0.0, -1.0]])

    def gradient(probability, weights, direction):
        return jax.grad(lambda d: jnp.sum(categorical.softmax_tangent(probability, d) * weights))(direction)

    whole = gradient(probability, weights, direction)
    rows, held = (NamedSharding(mesh, spec) for spec in (PartitionSpec("data"), PartitionSpec()))
    with jax.set_mesh(mesh):
        placed = jax.device_put(direction, held)
        found = jax.jit(gradient)(jax.device_put(probability, rows), jax.device_put(weights, rows), placed)
    assert found.sharding.is_equivalent_to(placed.sharding, 2), (found.sharding, placed.sharding)
    np.testing.assert_array_equal(np.asarray(found), np.asarray(whole))


@pytest.mark.parametrize("case", SMALL_BESIDE_LARGE)
@pytest.mark.parametrize("softmax", ["expert", "categorical"])
def test_a_softmaxs_derivative_keeps_a_small_entrys_result_beside_large_entries(softmax, case):
    """A softmax's tangent and pullback of a row whose small entries lie beside large ones keep each small
    entry's result, exactly (`SMALL_BESIDE_LARGE`): computed as written where its intermediates are in range,
    never the whole row scaled past the normal range (flushed to zero on a CPU), each
    entry centered on its own value, never on its difference to the pivot (`1` beside
    `2^100` rounded away)."""
    logits, row, expected = SMALL_BESIDE_LARGE[case]
    logits, row = jnp.asarray(logits, jnp.float32), jnp.asarray(row, jnp.float32)
    _, tangent = jax.jvp(_softmax(softmax), (logits,), (row,))
    _, pullback = jax.vjp(_softmax(softmax), logits)
    (pulled,) = pullback(row)
    for found in (tangent, pulled):
        np.testing.assert_array_equal(np.asarray(found), np.asarray(expected, np.float32))
