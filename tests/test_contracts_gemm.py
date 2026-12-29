"""Nested-derivative contracts of the products' seams, among them a broadcast summing its gradient
wide (ledger 2641)."""

import contextlib
import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from arm_arithmetic import ahead_on_the_host
from contract_support import (
    BOUND_ORDERS,
    FORWARD_ORDERS,
    INTERPRETED_REMAT,
    ORDER_SETS,
    assert_contract,
    assert_drawn_contract,
    bound_launch,
    contract_draw,
    normal_draw,
)
from generation_support import interprets
from reference_error import Followed, Rounded, as_given, assert_as_exact, assert_rows_near, widened

from dew.nn import precision
from dew.nn.blocks import table_rows
from dew.nn.dense import Dense
from dew.nn.kernels import formats, gemm, generation, low_rank, projections, router
from dew.nn.kernels.symmetric import symmetric_gram, symmetric_polynomial
from dew.nn.programs import equations
from dew.nn.sharding import gathered_over, gathered_whole
from dew.quantization import packed_values


def test_an_embedding_lookup_holds_every_order():
    """`blocks.table_rows`, its reverse mode summing each token's cotangent into its row (row 1869)."""
    (table,) = normal_draw(1869, (11, 6))
    ids = jnp.asarray([[0, 3, 3, 10], [7, 0, 2, 2]], jnp.int32)
    (direction,) = normal_draw(1870, table.shape)
    (cotangent,) = normal_draw(1871, (2, 4, 6))
    assert_contract(lambda table: table_rows(table, ids, table.dtype), (table,), (direction,), cotangent,
                    "an embedding lookup")


def test_a_host_tables_rows_hold_every_order():
    """`host_memory.rows_at` of a table in host memory, as a host parameter reaches its step: its rows
    gathered on the host, its reverse mode adding each token's cotangent into its row there, in host memory
    as the table lies (row 19525); on one device, as each device reads its own rows (`blocks.host_rows`)."""
    from dew.nn import host_memory

    def hosted(leaf: jax.Array) -> jax.Array:
        return jax.device_put(leaf, leaf.sharding.with_memory_kind("pinned_host"))

    (table,) = normal_draw(19525, (11, 6))
    ids = jnp.asarray([[0, 3, 3, 10], [7, 0, 2, 2]], jnp.int32)
    (direction,) = normal_draw(19526, table.shape)
    (cotangent,) = normal_draw(19527, (2, 4, 6))
    assert_contract(lambda table: host_memory.rows_at(table, ids), (hosted(table),), (hosted(direction),),
                    cotangent, "a host table's rows", placement="local")


@pytest.mark.mesh
def test_a_split_host_tables_rows_hold_every_order():
    """`blocks.host_rows` of a table in host memory whose rows a mesh's tensor axis splits, its ids split over
    the data axis beside it, as a step reads a layer's table (`Layout.host_parameters`): each device's rows
    read from its own host shard and summed, its reverse mode adding each token's cotangent, gathered over
    the data axis, into the rows of the device's own shard on the host (row 19525)."""
    from flax import linen as nn
    from jax.sharding import NamedSharding, PartitionSpec

    from dew.mesh import DEFAULT_RULES
    from dew.nn.blocks import host_rows
    from dew.training import MeshSpec

    mesh = MeshSpec(tensor=2).build(jax.devices()[:4])
    split = NamedSharding(mesh, PartitionSpec("tensor"), memory_kind="pinned_host")
    ids = jax.device_put(jnp.asarray([[0, 3, 3, 11], [7, 0, 2, 2]], jnp.int32),
                         NamedSharding(mesh, PartitionSpec("data")))
    (table,) = normal_draw(19528, (12, 6))
    (direction,) = normal_draw(19529, table.shape)
    (cotangent,) = normal_draw(19530, (2, 4, 6))

    def plain(table):
        # The table read on the device, where it lies in host memory.
        return jnp.take(jax.device_put(table, jax.memory.Space.Device), ids, axis=0)

    with jax.set_mesh(mesh), nn.logical_axis_rules(DEFAULT_RULES):
        assert_contract(lambda table: host_rows(table, ids, table.dtype, ("vocab", None)),
                        (jax.device_put(table, split),), (jax.device_put(direction, split),), cotangent,
                        "a split host table's rows", truth_fn=plain, plain_fn=plain, placement="local")


def test_a_grouped_gemm_holds_every_order():
    """`gemm.gemm`'s grouped product, its custom derivative through `derivatives.linear_tangent`."""
    def inputs(seed: int, scale: float) -> tuple:
        # Each stream salted apart (`normal_draw`'s salt): one seed's cotangent is no other's input.
        (cotangent,) = normal_draw([148, seed], (8, 4))
        return (normal_draw([146, seed], (8, 16), (3, 16, 4), scale=scale),
                normal_draw([147, seed], (8, 16), (3, 16, 4), scale=scale), cotangent)

    # Module functions, so each order's programs compile once across the edges.
    assert_drawn_contract(_grouped_gemm, inputs, 1.0, "a grouped GEMM",
                          truth_fn=_grouped_plain, plain_fn=_grouped_plain, taking=BOUND_ORDERS)


def _grouped_gemm(rows, matrices):
    """`gemm.gemm`'s grouped product over `GROUPS`."""
    return gemm.gemm(rows, matrices, jnp.asarray(GROUPS), out_dtype=rows.dtype)


def _grouped_plain(rows, *matrices):
    """Each row's product with its group's matrix of each of `matrices` over `GROUPS`, by a mask, side by
    side."""
    hot = jax.nn.one_hot(np.repeat(np.arange(len(GROUPS)), GROUPS), len(GROUPS), dtype=rows.dtype)
    return jnp.concatenate([jnp.einsum("rg,rk,gkn->rn", hot, rows, each) for each in matrices], axis=-1)


def test_a_paired_products_kernel_gradients_hold_every_order():
    """`gemm.gemm` of a pair (`paired`: each matrix's product its own output), both kernel gradients
    one launch where Mosaic GPU's takes them (`gemm_route.kernel_gradients_beside`, bound by the products
    apart)."""
    shapes = ((8, 16), (3, 16, 4), (3, 16, 4))

    def inputs(seed: int, scale: float) -> tuple:
        # Each stream salted apart (`normal_draw`'s salt): one seed's cotangent is no other's input.
        (cotangent,) = normal_draw([1960, seed], (8, 8))
        return (normal_draw([1958, seed], *shapes, scale=scale),
                normal_draw([1959, seed], *shapes, scale=scale), cotangent)

    assert_drawn_contract(_grouped_pair, inputs, 1.0, "a pair's kernel gradients",
                          truth_fn=_grouped_plain, plain_fn=_grouped_plain, taking=BOUND_ORDERS)


def _grouped_pair(rows, first, second):
    """`gemm.gemm`'s paired product over `GROUPS`, its two outputs side by side."""
    return jnp.concatenate(gemm.gemm(rows, first, jnp.asarray(GROUPS), paired=second, out_dtype=rows.dtype,
                                     out_dtypes=(rows.dtype,) * 2), axis=-1)


def test_an_adapted_product_holds_every_reverse_order():
    """`low_rank.low_rank`, a launch bound by its meaning (`derivatives.bind`): its first reverse order its
    own, saving its appended operand, its forward and nested orders its meaning's, the joined product in
    XLA's arithmetic (row 1304)."""
    shapes = ((8, 16), (16, 12), (16, 4), (4, 12))
    primals = normal_draw(1304, *shapes)
    direction = normal_draw(1305, *shapes)
    (cotangent,) = normal_draw(1306, (8, 12))

    assert_contract(_adapted, primals, direction, cotangent, "an adapted product",
                    truth_fn=_adapted_plain, plain_fn=_adapted_plain, taking=BOUND_ORDERS)


def _adapted(rows, kernel, a, b):
    """LoRA's adapted product at a scale of a half (`low_rank.low_rank`)."""
    return low_rank.low_rank(rows, kernel, a, b, 0.5, out_dtype=rows.dtype)


def _adapted_plain(rows, kernel, a, b):
    """The plain adapted product `x·W + s·(x·A)·B` at a scale of a half."""
    return rows @ kernel + 0.5 * ((rows @ a) @ b)


RECIPE_PROJECTIONS = {"mxfp8": ("an mxfp8 projection", 2519), "nvfp4": ("an nvfp4 projection", 2522),
                      "nvfp4_sliced": ("an nvfp4 projection with residuals", 17606),
                      "blockwise_fp8": ("a blockwise fp8 projection", 2513)}
"""The recipes' projections (`projections.<recipe>_projection`): each contract's site and seed."""


@pytest.mark.parametrize("recipe", RECIPE_PROJECTIONS)
def test_a_recipe_projection_holds_every_reverse_order(recipe):
    """`projections.mxfp8_projection`, `nvfp4_projection` and `blockwise_fp8_projection` (DeepSeek-V3's
    blockwise FP8), each custom VJP the recipe's own products, declared as a surrogate
    (`derivatives.declared_derivative`, row 2513): no forward order, a custom VJP having none. The MX and
    NVFP4 products held to their quantized operands' step, the blockwise one's to the plain product."""
    site, seed = RECIPE_PROJECTIONS[recipe]
    primals, direction = (normal_draw(seed + at, (256, 128), (3, 128, 128)) for at in (0, 1))
    (cotangent,) = normal_draw(seed + 2, (256, 128))
    if recipe == "blockwise_fp8":
        truth = plain = _recipe_plain
    else:
        truth, plain = (_recipe_truth(wide, recipe) for wide in (jnp.float64, jnp.float32))
    projection = _recipe(projections.RECIPES[recipe].projection)
    assert_contract(projection, primals, direction, cotangent, site, truth_fn=truth, plain_fn=plain,
                    without=FORWARD_ORDERS)


def test_an_nvfp4_projection_of_joined_spans_holds_every_reverse_order():
    """`projections.nvfp4_projection` over a matrix joining two projections' columns (`spans`, row 16536),
    the second's weights 2^10 the first's: every reverse order each span's own projection's side by side,
    each quantized at its own tensor scale (each span's truth), the input's cotangent their sum (train 1731:
    one tensor scale shared by a large projection's and a small one's rounded the small one's codes)."""
    spans = (32, 96)

    def joined(primals):
        rows, matrices = primals
        return rows, matrices.at[..., spans[0]:].multiply(2.0 ** 10)

    def spanned(base):
        def run(rows, matrices):
            parts = (matrices[..., :spans[0]], matrices[..., spans[0]:])
            return jnp.concatenate([base(rows, part) for part in parts], axis=-1)
        return run

    primals, direction = (normal_draw(2531 + at, (256, 128), (3, 128, 128)) for at in (0, 1))
    (cotangent,) = normal_draw(2533, (256, 128))
    truth, plain = (spanned(_recipe_truth(wide, "nvfp4")) for wide in (jnp.float64, jnp.float32))
    projection = _recipe(functools.partial(projections.nvfp4_projection, spans=spans))
    assert_contract(projection, joined(primals), direction, cotangent, "an nvfp4 projection of joined spans",
                    truth_fn=truth, plain_fn=plain, without=FORWARD_ORDERS)


RECIPE_BLOCKS = (1, 0, 1)
"""A recipe projection's groups' 128-row blocks: two of one block, an empty one between."""


@functools.cache
def _recipe(projection):
    """`projection` (an MXFP8, NVFP4 or blockwise FP8 recipe's) over `RECIPE_BLOCKS`, one function a
    projection so its contract's programs compile once across edges (`contract_support._mesh_program`)."""
    def recipe(rows, matrices):
        return projection(rows, matrices, jnp.asarray(RECIPE_BLOCKS, jnp.int32), out_dtype=rows.dtype)
    return recipe


@functools.cache
def _recipe_truth(wide, recipe):
    """A block-scaled recipe's step summed in `wide` (`mx_matrix.recipe_truth`) over `RECIPE_BLOCKS`, its
    NVFP4 values' where `nvfp4`, one function a width and a format."""
    import mx_matrix

    return mx_matrix.recipe_truth(np.asarray(RECIPE_BLOCKS, np.int32), wide,
                                  quantized=mx_matrix.QUANTIZERS[recipe])


def _swiglu(gate, up):
    return jax.nn.silu(gate) * up


GROUPS = np.asarray([3, 0, 5], np.int32)
"""A grouped product's sizes: eight rows, an empty middle expert. Kept on the host so the GPU model
flow can import this module while its default device is compile-only."""


def masked_grouped_product(rows, matrices):
    """Each row's product with its group's matrix (`GROUPS`), by a mask: the grouped product as written."""
    groups = jnp.repeat(jnp.arange(3), GROUPS, total_repeat_length=8)
    return jnp.einsum("rg,rk,gkn->rn", jax.nn.one_hot(groups, 3, dtype=rows.dtype), rows, matrices)


FLOAT32_LARGEST = float(np.finfo(np.float32).max)
EXTREME_COTANGENTS = {"balanced": ([0.0, 0.0], [2.0**127, -(2.0**127)]),
                      "three experts": ([0.0, 0.0, -16.0], [FLOAT32_LARGEST, FLOAT32_LARGEST, 3 * 2.0**126]),
                      "an expert no probability reaches": ([0.0, 0.0, -16.0, -1e4],
                                                           [FLOAT32_LARGEST, FLOAT32_LARGEST, 3 * 2.0**126,
                                                            -FLOAT32_LARGEST])}
"""Logits and cotangents at which a softmax's pullback overflowed before its result came back in range:
through the weighted mean, and that mean past range beside an expert no probability reaches."""


def categorical_probabilities():
    """`categorical.probabilities`, the softmax every one of Dew's is differentiated as (a router's bound to
    it, `router.expert_softmax`)."""
    from dew.nn import categorical

    return categorical.probabilities


def int8_round_trip(values, kept: int, codes=None, met: "Int8Roundings | None" = None):
    """Qwix's absmax int8 round trip, one scale per `kept` index (an activation's example, a kernel's
    output feature); `codes` a followed truth's (an arm's decisions); as Qwix, the scale differentiable."""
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
        """`result` beside each operand's rounding: its quotients a judged leaf (`rounded/<name>`),
        its codes a decision; an operand rounded more than once a run, alike each time, one decision."""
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
    """Convolution at `int8_round_trip`'s operands (per-example, per-output-feature scales), tangent the
    float one's there, its derivative through the scales, as the seam's; `codes`: a followed truth's."""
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
    """Each example's per-group absolute maximum, 1 for an all-zero group: the scale a grouped quantized
    convolution divides its input by before it quantizes and multiplies its output by after."""
    grouped = x.reshape(*x.shape[:-1], groups, x.shape[-1] // groups)
    peak = jnp.max(jnp.abs(grouped), axis=(1, 2, 4))
    peak = jnp.where(peak > 0, peak, 1)
    return jax.lax.stop_gradient(jnp.repeat(peak, features // groups, axis=-1))[:, None, None, :]


@pytest.mark.parametrize("groups", [1, 2])
def test_a_quantized_convolution_holds_every_order_it_takes(groups):
    """`quantization`'s `quantized_training`, a surrogate whose derivative is the float convolution's at
    the dequantized int8 operands; second derivative of that through the quantization, scales included."""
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

    primals = normal_draw(1134, (1, 6, 6, 4), (3, 3, 4 // groups, 8), )
    direction = normal_draw(1135, (1, 6, 6, 4), (3, 3, 4 // groups, 8), )
    (cotangent,) = normal_draw(1136, (1, 6, 6, 8))
    assert_contract(convolved, primals, direction, cotangent, f"a quantized convolution of {groups}",
                    truth_fn=plain, plain_fn=plain)


def test_a_quantized_convolutions_second_derivative_reads_its_scales(monkeypatch):
    """`quantized_convolution`: the input's scale (each example's absolute maximum) moves with the input.
    `followed` (row 6939): two programs' quotients a rounding apart near a code's midpoint choose its
    two codes, which no truth that rounds for itself holds both to."""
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


def test_a_broadcast_summing_its_gradient_wide_holds_every_order():
    """`precision.broadcast_summed`: gradient summed in float32, rounded once to its value's dtype, as
    torch's autograd reduces tier 3's bf16 broadcast gradients; forward mode included (ledger 2653)."""
    value, direction = normal_draw(959, (3, 1, 4), (3, 1, 4))
    (cotangent,) = normal_draw(961, (3, 5, 4))

    def broadcast(value):
        return precision.broadcast_summed(value, (3, 5, 4), (0, 1, 2))

    def plain(value):
        return jnp.broadcast_to(value, (3, 5, 4))

    assert_contract(broadcast, (value,), (direction,), cotangent, "a wide-summed broadcast",
                    truth_fn=plain, plain_fn=plain)


def test_a_symmetric_gram_and_polynomial_hold_every_order():
    """`symmetric_gram`, `symmetric_polynomial` hold every order against their plain formulas (rows 11941,
    15626)."""
    (x_fat,) = normal_draw(11941, (2, 6, 10))
    (d_fat,) = normal_draw(11942, (2, 6, 10))
    (c_gram,) = normal_draw(11943, (2, 6, 6))

    def plain_gram(operand):
        return jax.lax.dot_general(operand, operand, (((2,), (2,)), ((0,), (0,))))

    assert_contract(lambda operand: symmetric_gram(operand, out_dtype=operand.dtype),
                    (x_fat,), (d_fat,), c_gram, "symmetric_gram fat",
                    truth_fn=plain_gram, plain_fn=plain_gram, without=FORWARD_ORDERS)

    (x_tall,) = normal_draw(11944, (2, 10, 6))
    (d_tall,) = normal_draw(11945, (2, 10, 6))

    def plain_gram_t(operand):
        return jax.lax.dot_general(operand, operand, (((1,), (1,)), ((0,), (0,))))

    assert_contract(lambda operand: symmetric_gram(operand, transpose=True, out_dtype=operand.dtype),
                    (x_tall,), (d_tall,), c_gram, "symmetric_gram tall",
                    truth_fn=plain_gram_t, plain_fn=plain_gram_t, without=FORWARD_ORDERS)

    mat, coeffs = normal_draw(11946, (2, 6, 6), (3,))
    d_mat, d_coeffs = normal_draw(11947, (2, 6, 6), (3,))

    def plain_poly(operand, poly):
        sq = jax.lax.dot_general(operand, operand, (((2,), (1,)), ((0,), (0,))))
        return poly[0] * jnp.eye(operand.shape[-1], dtype=operand.dtype) + poly[1] * operand + poly[2] * sq

    assert_contract(lambda operand, poly: symmetric_polynomial(operand, poly, out_dtype=operand.dtype),
                    (mat, coeffs), (d_mat, d_coeffs), c_gram, "symmetric_polynomial",
                    truth_fn=plain_poly, plain_fn=plain_poly, without=FORWARD_ORDERS)

    # Large-cotangent non-overflow witness: dy + dy.T would overflow 2**127 to inf before multiplying 0.25.
    small_x = jnp.asarray([[[0.25]]], jnp.float32)
    big_dy = jnp.asarray([[[2.0 ** 127]]], jnp.float32)
    for transpose in (False, True):
        _, pull = jax.vjp(lambda operand, t=transpose: symmetric_gram(operand, transpose=t), small_x)
        (dx_big,) = pull(big_dy)
        np.testing.assert_array_equal(np.asarray(dx_big), np.asarray([[[2.0 ** 126]]], jnp.float32))


def test_a_ternary_weight_product_holds_every_order():
    """`gemm.ternary_weight_product`: 2-bit packed BitNet b1.58 weights decoded inline, `linear_tangent`
    straight-through over the quantized activations (row 1464)."""
    import dataclasses

    from dew.nn import precision as prec

    _check_ternary_weight_product_contract()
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
    x_int = jnp.clip(jnp.round(prec.correctly_rounded_divide(x_f32, safe_peak[:, None]) * jnp.float32(127.0)),
                     -128.0, 127.0).astype(jnp.bfloat16)
    dot_int = jax.lax.dot(x_int, w_bf16, preferred_element_type=jnp.float32)
    prod_int = prec.correctly_rounded_divide(dot_int, jnp.float32(127.0))
    fwd_oracle = prec.twice_scaled(prod_int, peak[:, None], weights.scale)
    x_tan_oracle = (np.asarray(lattice, np.float64) @ np.asarray(w_bf16, np.float64)) * 0.75
    s_tan_oracle = prec.twice_scaled(prod_int, peak[:, None], jnp.float32(1.0))
    for kernel in ("rime", "xla"):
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


def _check_ternary_weight_product_contract() -> None:

    depth = 256
    raw_w = normal_draw(1464, (depth, 64), scale=1.0)[0]
    weights = formats.TernaryWeights.of(raw_w, scale=jnp.float32(0.5))
    decoded = weights.decoded(jnp.bfloat16)
    (x,) = normal_draw(8549, (64, depth))
    (dx,) = normal_draw(8550, (64, depth))
    (cotangent,) = normal_draw(8551, (64, 64))

    def product(rows):
        return gemm.ternary_weight_product(rows, weights, quantize_activations=False,
                                           out_dtype=jnp.float32, interpret_on_cpu=True)

    def plain(rows):
        return jax.lax.dot(rows.astype(jnp.bfloat16), decoded, preferred_element_type=jnp.float32)

    with generation.assumed("sm90"):
        assert_contract(product, (x,), (dx,), cotangent, "ternary weight product",
                        truth_fn=plain, plain_fn=plain, without=INTERPRETED_REMAT, taking=BOUND_ORDERS)


@pytest.mark.parametrize("rung", ["minimal", "ordinary"])
def test_a_fused_mlp_holds_every_order(rung):
    """The paired fused MLP agrees with the separately written MLP through every order."""
    from dew.nn import activations
    from dew.nn.backbones.decoder_block import REMAT_POLICIES, recomputed_inside
    from dew.nn.gated_mlp import fused_products
    from dew.nn.residuals import recomputing

    policy = REMAT_POLICIES["minimal"]
    recomp = recomputed_inside(policy) if rung == "minimal" else ()
    retained = (*policy.save, *policy.offload) if rung == "minimal" else ()
    shapes = ((8, 32), (32, 32), (32, 32), (32, 32))
    primals = normal_draw(19580, *shapes)
    direction = normal_draw(19581, *shapes)
    (cotangent,) = normal_draw(19582, (8, 32))
    product = activations.gated_product("swiglu", implementation="xla")

    def formed(rows, gate, up, down):
        with (generation.assumed("sm80", interpreted=True),
              generation.chosen(grouped_matmul="xla", swiglu="xla"), recomputing(recomp, retained=retained)):
            return fused_products(rows, (gate, up, down), "swiglu")

    def plain(rows, gate, up, down):
        return product(rows @ gate, rows @ up) @ down

    assert_contract(formed, primals, direction, cotangent, f"{rung} fused mlp",
                    truth_fn=plain, plain_fn=plain)


def test_a_bf16_dot_holds_every_order():
    """`precision.bf16_dot_general`: the BF16_BF16_F32 algorithm's dot, its cotangent rounded once to bf16"""
    primals = normal_draw(956, (5, 8), (8, 3))
    direction = normal_draw(957, (5, 8), (8, 3))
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

    assert_contract(dot, primals, direction, cotangent, "a bf16 dot", truth_fn=exact,
                    plain_fn=plain)


@pytest.mark.parametrize("wide", [True, False], ids=["wide", "blocked"])
def test_a_cpu_sum_of_products_holds_every_order(monkeypatch, wide):
    """`precision.accumulated`'s own custom derivatives on a CPU: under `WIDE_CPU_ARITHMETIC` the
    float64-summed product's; a layer's product (`float32_dot_general`) in fp32 sums, its kernel's
    gradient summed over its 3 x 23 positions in Dew's blocks (`_parameter_blocked`: eight, the last
    padded)."""
    monkeypatch.setenv(precision.WIDE_CPU_ARITHMETIC, "1" if wide else "0")
    primals = normal_draw(343, (3, 23, 16), (16, 5))
    direction = normal_draw(344, (3, 23, 16), (16, 5))
    (cotangent,) = normal_draw(345, (3, 23, 5))

    def layer(lhs, rhs):
        return precision.float32_dot_general(lhs, rhs, (((2,), (0,)), ((), ())))

    assert_contract(layer, primals, direction, cotangent, "a CPU sum of products",
                    plain_fn=lambda lhs, rhs: jnp.matmul(lhs, rhs))


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("placement", ["no positions", "columns", "features", "positions", "stated output",
                                       "gathered kernel", "named precision", "configured precision",
                                       "an accelerator's trace"])
def test_a_kernel_gradient_sums_each_devices_positions_in_blocks(monkeypatch, placement):
    """A layer's kernel gradient on a CPU (`float32_dot_general`, `precision.positions_dot_p`): over a
    context of no positions, zeros, where the blocks sliced an empty axis as they traced (row 19735); with the
    kernel's columns split over an Explicit tensor axis, each device's columns' program's bits, placed as the
    kernel is, where any Explicit split kept XLA:CPU's host-sized sum (row 19736); with the kernel's rows and
    the input's features it contracts split over the tensor axis alike, whose product lands where it says it
    does, the same (row 19758: the stated placement kept the host's sum); with its positions split over an
    Explicit data axis, each device's own blocks summed over the two, the sum of each half's whole
    gradient, its output stated whole too (row 19758: its cotangent, whole, met half the positions), and its
    kernel an FSDP shard gathered whole and `reduced` over the data axis (`sharding.gathered_over`,
    `Loop(gathered='sharded')`'s), each device's blocks a partial its gather's transpose sums back to its
    shard (row 19781: a reduced kernel kept XLA:CPU's host-sized sum); its
    tangent (forward over reverse) at a precision the layer names (`highest`); and the gradient
    at the precision the run configured where it was traced (F16_F16_F32, its operands rounded to fp16),
    lowered past the setting, where the CPU's blocks read the setting as they lowered. A trace for an
    accelerator stages the plain product's transpose alone, no CPU's blocks beside it (row 19737: an
    accelerator's fit staged both arms of each projection)."""
    monkeypatch.setenv(precision.WIDE_CPU_ARITHMETIC, "0")
    positions = 0 if placement == "no positions" else 80
    lhs, rhs, cotangent = normal_draw(7350, (4, positions, 16), (16, 6), (4, positions, 6))
    named = "highest" if placement == "named precision" else None

    def kernel_gradient(lhs, rhs, cotangent, **stated):
        _, pulled = jax.vjp(lambda lhs, rhs: precision.float32_dot_general(
            lhs, rhs, (((2,), (0,)), ((), ())), precision=named, **stated), lhs, rhs)
        return pulled(cotangent)[1]

    whole = jax.jit(kernel_gradient)
    if placement == "an accelerator's trace":
        def staged(target: str | None) -> set:
            with contextlib.nullcontext() if target is None else generation.assumed(target):
                traced = jax.make_jaxpr(kernel_gradient)(lhs, rhs, cotangent)
            return {eqn.primitive for eqn in equations(traced.jaxpr)}
        assert precision.positions_dot_p in staged(None)
        assert precision.positions_dot_p not in staged("sm90")
        return
    if placement == "no positions":
        np.testing.assert_array_equal(np.asarray(whole(lhs, rhs, cotangent)), np.zeros((16, 6), np.float32))
        return
    if placement == "named precision":
        # The gradient is bilinear in the input and the cotangent: along themselves, its tangent is twice it.
        _, tangent = jax.jit(lambda *operands: jax.jvp(kernel_gradient, operands, operands))(
            lhs, rhs, cotangent)
        exact = 2 * np.einsum("btk,btn->kn", np.asarray(lhs, np.float64), np.asarray(cotangent, np.float64))
        assert_rows_near(tangent, exact, placement, scaled=1e-5)
        return
    if placement == "configured precision":
        # Traced under F16_F16_F32, which rounds every operand to fp16, and lowered past the setting (ahead of
        # time), so only the precision the trace read reaches the CPU's blocks.
        with jax.default_matmul_precision("F16_F16_F32"):
            traced = jax.jit(kernel_gradient).trace(lhs, rhs, cotangent)
        found = traced.lower().compile()(lhs, rhs, cotangent)
        rounded = (np.asarray(x, np.float16).astype(np.float64) for x in (lhs, cotangent))
        exact = np.einsum("btk,btn->kn", *rounded)
        assert_rows_near(found, exact, placement, scaled=1e-5)
        return
    split_positions = placement in ("positions", "stated output", "gathered kernel")
    axis = "data" if split_positions else "tensor"
    mesh = jax.make_mesh((2,), (axis,), (jax.sharding.AxisType.Explicit,), devices=jax.devices()[:2])
    spec = jax.sharding.PartitionSpec
    specs = {"columns": (spec(), spec(None, axis), spec(None, None, axis)),
             "features": (spec(None, None, axis), spec(axis), spec()),
             "positions": (spec(axis), spec(), spec(axis)),
             "stated output": (spec(axis), spec(), spec()),
             "gathered kernel": (spec(axis), spec(axis), spec(axis))}[placement]
    stated = {"out_sharding": spec()} if placement == "stated output" else {}
    gradient = functools.partial(kernel_gradient, **stated)
    if placement == "gathered kernel":
        def gradient(lhs, shard, cotangent):
            _, pulled = jax.vjp(lambda lhs, shard: precision.float32_dot_general(
                lhs, gathered_over(shard, specs[1], axis), (((2,), (0,)), ((), ()))), lhs, shard)
            return pulled(cotangent)[1]
    with jax.set_mesh(mesh):
        split = jax.jit(gradient)(
            *(jax.device_put(x, jax.sharding.NamedSharding(mesh, placed))
              for x, placed in zip((lhs, rhs, cotangent), specs, strict=True)))
    assert split.sharding.is_equivalent_to(jax.sharding.NamedSharding(mesh, specs[1]), split.ndim)
    # Each device's share computed alone at its own shapes, which XLA:CPU lowers alike: its columns' or
    # features' half of the whole program's products vectorizes otherwise on a host of 256-bit vectors
    # (AVX2), whose lanes hold three columns' one way and six's another.
    halves = (slice(0, 3), slice(3, 6)) if placement == "columns" else (slice(0, 8), slice(8, 16))
    if split_positions:
        expected = whole(lhs[:2], rhs, cotangent[:2]) + whole(lhs[2:], rhs, cotangent[2:])
    elif placement == "columns":
        expected = jnp.concatenate(
            [whole(lhs, rhs[:, half], cotangent[..., half]) for half in halves], axis=1)
    else:
        expected = jnp.concatenate([whole(lhs[..., half], rhs[half], cotangent) for half in halves],
                                   axis=0)
    np.testing.assert_array_equal(np.asarray(split), np.asarray(expected))


def test_a_once_rounded_biased_layer_holds_every_order():
    """The widened product rounds once with its bias. A mapped product rounds before adding its bias."""
    from gemm_matrix import _projection_scope

    layer = Dense(16, dtype=jnp.bfloat16, param_dtype=jnp.float32)
    primals = normal_draw(634, (8, 16), (16, 16), (16,))
    direction = normal_draw(635, (8, 16), (16, 16), (16,))
    (cotangent,) = normal_draw(636, (8, 16))

    def dense(x, kernel, bias):
        return layer.apply({"params": {"kernel": kernel, "bias": bias}}, x.astype(jnp.bfloat16))

    def plain(x, kernel, bias):
        product = jax.lax.dot(x.astype(jnp.bfloat16), kernel.astype(jnp.bfloat16),
                              preferred_element_type=jnp.float32)
        return (product + bias).astype(jnp.bfloat16)

    assert_contract(dense, primals, direction, cotangent, "a once-rounded biased layer",
                    plain_fn=plain, taking=BOUND_ORDERS)

    def mapped(x, kernel, bias):
        return dense(x, kernel, bias.astype(jnp.bfloat16))

    def rounded(x, kernel, bias):
        return x @ kernel + bias

    with _projection_scope(), generation.assumed("sm90", interpreted=True):
        assert_contract(mapped, primals, direction, cotangent, "a mapped bias", truth_fn=rounded,
                        plain_fn=rounded, taking=BOUND_ORDERS)


def test_a_biased_sum_holds_every_order():
    """`precision.biased`: the bias spread at fp32, its reverse mode through the rule's dual."""
    primals = normal_draw(6471, (8, 16), (16,))
    direction = normal_draw(6472, (8, 16), (16,))
    (cotangent,) = normal_draw(6473, (8, 16))

    def plain(product, bias):
        return product + bias

    assert_contract(precision.biased, primals, direction, cotangent, "a biased sum", plain_fn=plain)


def test_a_biased_sums_bias_gradient_sums_at_fp32_and_rounds_once():
    """`precision.biased`: a bfloat16 sum in either pairing loses the 1 (2^8 + 1 rounds to 2^8)."""
    product, bias = jnp.zeros((4, 3), jnp.bfloat16), jnp.zeros((3,), jnp.bfloat16)
    cotangent = jnp.asarray(np.repeat([[2.0 ** 8], [1.0], [-2.0 ** 8], [1.0]], 3, axis=1), jnp.bfloat16)
    d_product, d_bias = jax.vjp(precision.biased, product, bias)[1](cotangent)
    np.testing.assert_array_equal(np.asarray(d_bias, np.float32), np.full((3,), 2.0, np.float32))
    np.testing.assert_array_equal(np.asarray(d_product, np.float32), np.asarray(cotangent, np.float32))


@pytest.mark.parametrize("jitted", [False, True], ids=["eager", "jit"])
def test_a_biased_sums_gradient_in_one_operand_holds_the_other_frozen(jitted):
    """`precision.biased`: the frozen operand's zero stays symbolic through the rule; one formed beside
    the moving direction shared a formation barrier its transpose refuses (`with_tangents_formed`)."""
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
    codes = np.full((2, 32), 4.0, jnp.float8_e4m3fn)
    stored = np.asarray([[0], [127]], np.uint8).view(jnp.float8_e8m0fnu)
    incoming = np.broadcast_to(np.asarray([[2.0 ** 125], [0.5]], np.float32), codes.shape)

    @jax.jit
    def orders(values, scales, incoming):
        def decode(codes):
            return formats.MxFp8(codes, scales).decoded()

        value, tangent = jax.jvp(decode, (values,), (values,))
        _, pull = jax.vjp(decode, values)
        return value, tangent, pull(incoming)[0]

    value, tangent, gradient = orders(codes, stored, incoming)
    expected = np.broadcast_to(np.asarray([[2.0 ** -125], [4]], np.float32), codes.shape)
    for found in (value, tangent):
        np.testing.assert_array_equal(np.asarray(found).view(np.uint32), expected.view(np.uint32))
    np.testing.assert_array_equal(gradient, np.broadcast_to([[0.25], [0.5]], codes.shape))

    @jax.jit
    def exact_output(codes):
        def convert(values):
            return formats.MxFp8(values, stored).decoded(jnp.int32)

        return jax.jvp(convert, (codes,), (jnp.ones_like(codes),))

    integer, no_tangent = exact_output(codes)
    np.testing.assert_array_equal(integer, np.broadcast_to([[0], [4]], codes.shape))
    assert no_tangent.dtype == jax.dtypes.float0


def _recipe_plain(rows, matrices):
    """Each group's rows times its matrix over `RECIPE_BLOCKS` (`lax.ragged_dot`): a recipe's plain
    product."""
    return jax.lax.ragged_dot(rows, matrices, 128 * jnp.asarray(RECIPE_BLOCKS, jnp.int32))


@pytest.mark.parametrize(("recipe", "gated"), [("blockwise_fp8", False), ("blockwise_fp8", True),
                                               ("mxfp8", True), ("nvfp4", True)],
                         ids=["blockwise fp8", "gated blockwise fp8", "gated mxfp8", "gated delayed nvfp4"])
def test_a_recipe_chain_holds_every_reverse_order(recipe, gated):
    """`projections.chain`: blockwise FP8's, the gate's product read by the up epilogue (rows 8547, 12689),
    MXFP8's, and NVFP4's at this step's delayed scales (row 12721); a custom VJP: no forward order."""
    shapes = ((256, 128), *((1, 128, 256),) * (1 + gated), (1, 256, 128))
    primals = normal_draw(8547, *shapes)
    direction = normal_draw(8548, *shapes)
    (cotangent,) = normal_draw(8549, (256, 128))
    activation = _swiglu if gated else jax.nn.relu
    plain = _chained_plain(activation)
    chained = _recipe_chain(recipe, activation)
    if recipe == "nvfp4":
        # A delayed recipe's tensor scales, its draw's own.
        rows, *firsts, _ = primals
        hidden = activation(*(rows @ matrix[0] for matrix in firsts))
        chained = functools.partial(chained, tensor_scales=tuple(
            projections.delayed_tensor_scale(projections.nvfp4_amax(each)[None]) for each in (rows, hidden)))
    assert_contract(chained, primals, direction, cotangent, f"a {recipe} chain", truth_fn=plain,
                    plain_fn=plain, without=FORWARD_ORDERS)


@functools.cache
def _recipe_chain(recipe, activation):
    """`projections.chain` in `recipe` through `activation` of rows through matrices (a gate where three,
    the up and the down projections), one function a recipe and activation, so its contract's programs
    compile once across the edges (`contract_support._mesh_program`)."""
    def chained(rows, *matrices, **options):
        *gate, up, down = matrices
        return projections.chain(recipe, rows, up, down, activation, gate=gate[0] if gate else None,
                                 out_dtype=rows.dtype, **options)
    return chained


@functools.cache
def _chained_plain(activation):
    """The plain product through `activation` a chain is held to, one function an activation."""
    def plain(rows, *matrices):
        *firsts, down = matrices
        return activation(*(rows @ matrix[0] for matrix in firsts)) @ down[0]
    return plain


def test_an_nvfp4_products_kernels_hold_every_order(kernel="xla"):
    """`gemm.nvfp4_product`'s `xla` kernel (row 3621); `packed` runs on GPUs in tests/test_gpu_gemm.py:
    Mosaic GPU's interpreter runs it through ordered callbacks no rematerialization differentiates."""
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
    primals = normal_draw(3623, (64, 256))
    direction = normal_draw(3624, (64, 256))
    (cotangent,) = normal_draw(3625, (64, 64))

    def product(rows):
        with generation.chosen(nvfp4=kernel):
            return gemm.nvfp4_product(rows, matrix, out_dtype=rows.dtype)

    def plain(rows):
        return rows @ values.astype(rows.dtype)

    assert_contract(product, primals, direction, cotangent, f"an NVFP4 product's {kernel} kernel",
                    truth_fn=plain, plain_fn=plain, taking=BOUND_ORDERS)


def test_a_portable_grouped_projection_holds_every_order():
    """`xla_products.portable_projection` (its custom derivative, the rounded operands' products): every
    order finite wherever float64 is a normal float32 and the masked grouped product as written is."""
    from dew.nn.kernels import xla_products

    primals = normal_draw(1564, (8, 16), (3, 16, 4))
    direction = normal_draw(1565, (8, 16), (3, 16, 4))
    (cotangent,) = normal_draw(1566, (8, 4))
    def projected(rows, matrices):
        return xla_products.portable_projection(rows, matrices, jnp.asarray(GROUPS), None, None)

    assert_contract(projected, primals, direction, cotangent, "a portable grouped projection",
                    truth_fn=masked_grouped_product, plain_fn=masked_grouped_product, taking=BOUND_ORDERS)


def test_a_transposed_ragged_dot_holds_every_order():
    """`xla_products.xla_ragged_dot` over matrices held `[groups, width, depth]`, summed as an accelerator
    sums it (`precision.FP32_SUMS`; its custom derivative, a bilinear map whose transposes form each operand's
    cotangent as it is stored): every order finite wherever float64 is a normal float32 and the masked
    grouped product over the matrices swapped is."""
    from dew.nn.kernels import xla_products

    primals = normal_draw(19496, (8, 16), (3, 4, 16))
    direction = normal_draw(19497, (8, 16), (3, 4, 16))
    (cotangent,) = normal_draw(19498, (8, 4))

    def product(rows, matrices):
        with jax.default_matmul_precision(precision.FP32_SUMS):
            return xla_products.xla_ragged_dot(rows, matrices, jnp.asarray(GROUPS), transposed=True)

    def swapped(rows, matrices):
        return masked_grouped_product(rows, jnp.swapaxes(matrices, 1, 2))

    assert_contract(product, primals, direction, cotangent, "a transposed ragged dot", truth_fn=swapped,
                    plain_fn=swapped, taking=BOUND_ORDERS)


def test_a_portable_grouped_projections_tangent_takes_its_primals_promotion():
    """`xla_products.portable_projection` over weak float32 rows: a bound meaning promoting dtypes alone,
    not the operands as flax does, made the tangent float32, which JAX refuses of a custom derivative."""
    from dew.nn.kernels import xla_products

    rows = jnp.full((4, 8), 1.0)
    bank = jnp.ones((2, 8, 3), jnp.bfloat16)
    value, tangent = jax.jvp(
        lambda rows: xla_products.portable_projection(rows, bank, jnp.asarray([2, 2]), None, None),
        (rows,), (jnp.full((4, 8), 0.5),))
    assert value.dtype == tangent.dtype == jnp.bfloat16
    np.testing.assert_array_equal(np.asarray(tangent, np.float32), np.full((4, 3), 4.0, np.float32))


def test_a_portable_grouped_projections_lone_direction_keeps_its_bf16_rounding():
    """`xla_products.portable_projection`: its lone live tangent through the rule's barrier, where XLA's
    excess-precision simplification may drop the bf16 round trip and read `1 + 2^-9`."""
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


@pytest.mark.parametrize("form", ["summed in", "read at its routes", "8-bit compute"])
def test_a_gathered_products_8bit_tokens_take_their_gradient_summed_over_their_routes(form):
    """Rows 17136: a gathered grouped product of fp8 tokens, each token read at two routes, differentiates its
    tokens: each route's cotangent through its matrix, summed into its token wide and rounded once, as the
    program's own transpose of its gather and casts rounds it. Its tokens widened to fp32 (`gemm`'s fp32
    compute) multiply and pull back at the compute dtype, their routes summed into each token by a scatter's
    adds or read at each token's routes (`gathered`, the inverse table a mixture states); under an 8-bit
    compute of another format (e5m2 for e4m3 tokens, an e4m3 output) at their own. JAX's lattice promotes no
    8-bit float, so the pullback's dtypes are the products' (`at_least_fp32`, `dtype_lossless_in`), never the
    lattice's."""
    tokens_n, top_k, depth, width = 64, 2, 64, 64
    gather = jnp.asarray(np.random.default_rng(17136).permutation(np.repeat(np.arange(tokens_n), top_k)),
                         jnp.int32)
    table = jnp.argsort(gather, stable=True).reshape(tokens_n, top_k).astype(jnp.int32)
    sizes, rows = jnp.asarray([64, 64], jnp.int32), tokens_n * top_k
    narrow = form == "8-bit compute"
    compute, out_dtype = (jnp.float8_e5m2, jnp.float8_e4m3fn) if narrow else (jnp.float32, jnp.float32)
    highest = None if narrow else jax.lax.Precision.HIGHEST

    def draw(seed):
        rng = np.random.default_rng(17136 + seed)
        return (jnp.asarray(rng.standard_normal((tokens_n, depth)), jnp.float8_e4m3fn),
                jnp.asarray(rng.standard_normal((2, depth, width)) / 8, compute if narrow else jnp.float32),
                jnp.asarray(rng.standard_normal((rows, width)), out_dtype))

    def ours(x, w):
        return gemm.gemm(x, w, sizes, gather=gather, gathered=table if form == "read at its routes" else None,
                         compute=compute, precision=highest, out_dtype=out_dtype, interpret_on_cpu=True)

    def program(x, w, dtype, read=True):
        # Each expert's rows of the tokens as the forward casts them (`read`), multiplied in `dtype`.
        taken = (x.astype(compute) if read else x).astype(dtype)[gather]
        products = (jnp.matmul(taken[:64], w[0].astype(dtype), precision=jax.lax.Precision.HIGHEST),
                    jnp.matmul(taken[64:], w[1].astype(dtype), precision=jax.lax.Precision.HIGHEST))
        return jnp.concatenate(products)

    def arm(product):
        def run(x, w, dy):
            out, pull = jax.vjp(product, x, w)
            return out, *pull(dy)
        return jax.jit(run)

    def dew(x, w, dy):
        with generation.assumed("sm103"), generation.chosen(grouped_matmul="xla"):
            return arm(ours)(x, w, dy)

    def truth(x, w, dy):
        # The tokens' values as the forward casts them, each cast's derivative the identity (as JAX's): no
        # rounding of the truth's cotangents, which a cast within it would round at its dtype.
        wide = x.astype(jnp.float64)
        cast = x.astype(compute).astype(jnp.float64) - wide
        out, pull = jax.vjp(lambda x, w: program(x + cast, w, jnp.float64, read=False), wide,
                            w.astype(jnp.float64))
        return out, *pull(dy.astype(jnp.float64))

    reference = arm(lambda x, w: program(x, w, jnp.float32).astype(out_dtype))
    assert_as_exact(dew, reference, draw, f"gemm a gathered product's 8-bit tokens' gradient, {form}",
                    truth_fn=truth, seeds=8)


def _paired_draws(salt: int):
    """`assert_drawn_contract`'s inputs of a gate's and an up's `(6, 16)` rows: their draws, their tangents
    and a cotangent, each stream salted apart from `salt` on."""
    def inputs(seed: int, scale: float) -> tuple:
        (cotangent,) = normal_draw([salt + 2, seed], (6, 16))
        return (normal_draw([salt, seed], (6, 16), (6, 16), scale=scale),
                normal_draw([salt + 1, seed], (6, 16), (6, 16), scale=scale), cotangent)
    return inputs


def test_a_packed_products_formed_rows_hold_every_order():
    """`gemm._FORMED_ROWS`: a formed prologue's rows as a packed matrix's product multiplies them (row
    16680), the value its producer formed, its derivatives the prologue's of the rows and its side's rows at
    every order; the prologue a SwiGLU (`activations.gated_hook`) of the gate's rows beside the up's."""
    from dew.nn import activations

    hook = activations.gated_hook("swiglu")

    def formed(gate, up):
        applied = jax.lax.stop_gradient(hook(gate, up))
        return gemm._FORMED_ROWS(hook, jnp.dtype(jnp.float32), gate, (up,), applied)

    def plain(gate, up):
        return jax.nn.silu(gate) * up

    assert_drawn_contract(formed, _paired_draws(16680), 1.0, "a packed product's formed rows",
                          truth_fn=plain, plain_fn=plain, taking=BOUND_ORDERS)


def test_a_stored_expert_primal_holds_every_order():
    """A stored expert, its kernel gathered in bf16, differentiates as the dispatch over that kernel, its
    sums' initial term (`expert_dispatch`'s `initial`) among what it differentiates; and so does one whose
    gather moves a step's bf16 copy of the kernel in its place (`narrowly`'s `copy`, a gathered loop's
    master), the kernel itself never moved."""
    from dew.nn import moe
    from dew.nn.sharding import narrowly

    indices = jnp.zeros((6,), jnp.int32)

    def run(x, indices, parameters, weights, initial):
        return (x @ parameters["kernel"]) * weights[:, None] + initial

    def bank(kernel, collect):
        return jax.vmap(lambda part: collect(part, jax.sharding.PartitionSpec("bank")),
                        axis_name="bank")(kernel.reshape(2, 8, 4))[0]

    def stored(x, kernel, weights, initial):
        whole = bank(kernel, lambda shard, spec: gathered_whole(shard, spec, jnp.bfloat16))
        return moe._stored_primal(run, x, indices, {"kernel": whole}, weights, initial)

    def plain(x, kernel, weights, initial):
        return run(x, indices, {"kernel": bank(kernel, gathered_whole)}, weights, initial)

    def handed(x, kernel, weights, initial):
        whole = bank(kernel, lambda shard, spec: narrowly(
            lambda part: jax.lax.all_gather(part, "bank", axis=0, tiled=True), shard, jnp.bfloat16,
            copy=shard.astype(jnp.bfloat16)))
        return moe._stored_primal(run, x, indices, {"kernel": whole}, weights, initial)

    primals = normal_draw(597, (6, 16), (16, 4), (6,), (6, 4))
    direction = normal_draw(598, (6, 16), (16, 4), (6,), (6, 4))
    (cotangent,) = normal_draw(599, (6, 4))
    for arm, label in ((stored, "a stored expert primal"), (handed, "a stored expert primal over its copy")):
        assert_contract(arm, primals, direction, cotangent, label, truth_fn=plain, plain_fn=plain,
                        taking=BOUND_ORDERS)


def test_a_compute_read_holds_every_order():
    """A master read through its bf16 compute copy (`copies.compute_read` / `WideCopy.read_wide`)
    differentiates as its cast."""
    from dew.nn.copies import WideCopy, compute_read

    def read(master):
        return compute_read(master, master.astype(jnp.bfloat16))

    def read_wide(master):
        return WideCopy(master, master.astype(jnp.bfloat16)).read_wide()

    (cotangent,) = normal_draw(16710, (6, 4))
    assert_contract(read, normal_draw(16708, (6, 4)), normal_draw(16709, (6, 4)), cotangent, "a compute read",
                    plain_fn=lambda master: master.astype(jnp.bfloat16), taking=BOUND_ORDERS)
    assert_contract(read_wide, normal_draw(16708, (6, 4)), normal_draw(16709, (6, 4)), cotangent,
                    "a wide copy read", plain_fn=lambda master: master.astype(jnp.bfloat16),
                    taking=BOUND_ORDERS)


def test_a_routers_differentiation_report_holds_every_order():
    """`moe._differentiated`, a custom JVP: its parameters themselves, their tangent passed through."""
    from dew.nn import moe

    reports = []
    (kernel,) = normal_draw(3211, (8, 4))
    (direction,) = normal_draw(3212, (8, 4))
    (cotangent,) = normal_draw(3213, (8, 4))

    def reported(kernel):
        return moe._differentiated(functools.partial(reports.append, None), kernel)

    assert_contract(reported, (kernel,), (direction,), cotangent, "a router's report",
                    plain_fn=lambda kernel: kernel, taking=BOUND_ORDERS)
    assert reports


def test_an_expert_softmax_holds_every_order():
    """`router.expert_softmax`, a custom derivative: each exponential over their sum (`precision.fp32_sum`),
    its tangent a softmax's (`categorical.softmax_tangent`)."""
    def plain(logits):
        return jax.nn.softmax(logits, axis=-1)

    # A seed's router logits over eight experts and their direction, and a cotangent.
    assert_drawn_contract(router.expert_softmax, contract_draw(14084, ((3, 8),), (3, 8)), 1.0,
                          "an expert softmax", truth_fn=plain, plain_fn=plain, taking=BOUND_ORDERS)


def test_rows_gathered_wide_holds_every_order():
    """`gemm.rows_gathered_wide`, a gather of bf16 rows bound with its reverse, at every order. Its cotangent
    is JAX's transpose of the gather of the rows widened, bit for bit: a row read at three places sums its
    cotangents in fp32 and rounds once (row 16639). A wide array's gather is the plain one, no cast in its
    program."""
    from dew.nn.kernels.grouped_rows import rows_gathered_wide

    rows = jnp.asarray([2, 0, 2, 5, 2, 1], jnp.int32)
    x, direction, cotangent = normal_draw(16639, (6, 8), (6, 8), (6, 8))

    def narrow(x):
        return rows_gathered_wide(x.astype(jnp.bfloat16), rows).astype(jnp.float32)

    assert_contract(narrow, (x,), (direction,), cotangent, "a gather of bf16 rows",
                    plain_fn=lambda x: x.astype(jnp.bfloat16)[rows].astype(jnp.float32), taking=BOUND_ORDERS)
    held, back = x.astype(jnp.bfloat16), cotangent.astype(jnp.bfloat16)
    ours = jax.vjp(lambda x: rows_gathered_wide(x, rows), held)[1](back)[0]
    jaxs = jax.vjp(lambda x: x.astype(jnp.float32)[rows].astype(x.dtype), held)[1](back)[0]
    np.testing.assert_array_equal(np.asarray(ours, np.float32), np.asarray(jaxs, np.float32))
    program = jax.make_jaxpr(lambda x: rows_gathered_wide(x, rows))(x).jaxpr
    assert not [eqn for eqn in program.eqns if eqn.primitive is jax.lax.convert_element_type_p]


def test_an_expert_permutation_holds_every_order():
    """`moe._permute`, a bijection of rows bound with its reverse, the cotangent's rows at its inverse."""
    from dew.nn import moe, programs

    permutation = jnp.asarray([3, 0, 4, 1, 2], jnp.int32)
    inverse = jnp.argsort(permutation).astype(jnp.int32)
    (rows,) = normal_draw(16616, (5, 3))
    (direction,) = normal_draw(16617, (5, 3))
    (cotangent,) = normal_draw(16618, (5, 3))
    traced = jax.make_jaxpr(moe._permute)(rows, permutation, inverse)
    gathers = [eq for eq in programs.equations(traced.jaxpr) if eq.primitive is jax.lax.gather_p]
    assert gathers and all(eq.params["mode"] == jax.lax.GatherScatterMode.PROMISE_IN_BOUNDS
                           for eq in gathers)
    assert_contract(lambda rows: moe._permute(rows, permutation, inverse), (rows,), (direction,), cotangent,
                    "an expert permutation", plain_fn=lambda rows: rows[permutation], taking=BOUND_ORDERS)

    # Two expert blocks with interior padding and an unassigned input row.
    slots = jnp.asarray([0, 1, 5, 5, 2, 3, 5, 5], jnp.int32)
    places = jnp.asarray([0, 1, 4, 5, 8], jnp.int32)
    (padded,) = normal_draw(16619, (8, 3))

    def placed(x):
        from dew.nn.expert_routes import padded_rows

        return padded_rows(x, slots, places)

    def reference(x):
        return jnp.pad(x[:4].reshape(2, 2, 3), ((0, 0), (0, 2), (0, 0))).reshape(8, 3)

    got, pull = jax.vjp(placed, rows)
    expected, transpose = jax.vjp(reference, rows)
    np.testing.assert_array_equal(got, expected)
    np.testing.assert_array_equal(pull(padded)[0], transpose(padded)[0])
    assert_contract(placed, (rows,), (direction,), padded, "a padded expert permutation",
                    taking=BOUND_ORDERS, plain_fn=reference)


ROUTES = np.asarray([3, 0, 5, 1, 4, 2], np.int32)
"""Three tokens' two routes each, slot `2 t + k`, sorted by expert: the order the routes' contracts walk."""


ROUTED_KERNELS = ("xla", "rime")
"""The routed sums' kernels (`routed.ROUTED`): XLA's gather and reduction, and Rime's launch as an H100 lowers
it (`rime.gather_row`'s sums and dots, their decomposition run off a GPU), its target the H100's itself (an
interpreted one names no Rime target)."""


@pytest.mark.parametrize("kernel", ROUTED_KERNELS)
def test_an_expert_routes_gather_holds_every_order(kernel):
    """`moe._routes`, each slot's token row in the experts' order, bound with its reverse: a token's routes'
    cotangents read at their slots and summed wide, no scatter: on each of its kernels (`ROUTED_KERNELS`).
    """
    from dew.nn import moe

    inverse = jnp.argsort(ROUTES).astype(jnp.int32)
    (tokens,) = normal_draw(16705, (3, 4))
    (direction,) = normal_draw(16706, (3, 4))
    (cotangent,) = normal_draw(16707, (6, 4))
    with generation.assumed("sm90", interpreted=kernel != "rime"), generation.chosen(routed_sum=kernel):
        assert_contract(lambda tokens: moe._routes(tokens, ROUTES // 2, inverse.reshape(-1, 2)), (tokens,),
                        (direction,), cotangent, "an expert routes gather",
                        plain_fn=lambda tokens: tokens[ROUTES // 2],
                        taking=BOUND_ORDERS)


@pytest.mark.parametrize("started", [False, True], ids=["summed", "started"])
@pytest.mark.parametrize("kernel", ROUTED_KERNELS)
def test_an_expert_routes_combine_holds_every_order(kernel, started):
    """`moe._combined_routes`, each token's routes' rows weighed and summed where they lie, bound with its
    reverse: each sorted row's cotangent read at its token, each weight's its row against its token's, no
    scatter, and where its sums start from an initial term (`started`, a mixture's shared experts' output)
    that term's the token's own: on each of its kernels (`ROUTED_KERNELS`)."""
    from dew.nn import moe

    inverse = jnp.argsort(ROUTES).astype(jnp.int32)
    shapes = ((6, 4), (3, 2), *([(3, 4)] if started else []))
    operands, directions = normal_draw(16708, *shapes), normal_draw(16709, *shapes)
    (cotangent,) = normal_draw(16710, (3, 4))

    def combined(projected, weights, *initial):
        return moe._combined_routes(projected, weights, ROUTES, inverse, *initial)

    def plain(projected, weights, *initial):
        summed = jnp.einsum("tkd,tk->td", projected[inverse].reshape(3, 2, 4), weights)
        return summed + initial[0] if initial else summed

    with generation.assumed("sm90", interpreted=kernel != "rime"), generation.chosen(routed_sum=kernel):
        assert_contract(combined, operands, directions, cotangent, "an expert routes combine", plain_fn=plain,
                        taking=BOUND_ORDERS)


def test_an_exchanges_slot_sums_hold_every_order():
    """`expert_routes._slot_sums`, a combined exchange's pairs' sums (each landed row's slots weighed and
    summed, `moe._exchange_combined`), bound with its reverse: each slot's cotangent and its weight's read at
    its row, no scatter; a row of fewer slots than the table's width padded with the place past the slots,
    and a slot of no row (the round's padding) taking none."""
    from dew.nn import expert_routes

    # Five slots over three rows of at most two: row 0 slots 3 and 0, row 1 slot 4, row 2 slot 1; slot 2 none.
    table = jnp.asarray([[3, 0], [4, 5], [1, 5]], jnp.int32)
    rows = jnp.asarray([0, 2, 3, 0, 1], jnp.int32)
    operands, directions = normal_draw(17329, (5, 4), (5,)), normal_draw(17330, (5, 4), (5,))
    (cotangent,) = normal_draw(17331, (3, 4))

    def summed(projected, weights):
        return expert_routes._slot_sums(projected, weights, rows, table)

    def plain(projected, weights):
        held = jnp.concatenate([projected, jnp.zeros((1, 4), projected.dtype)])
        return jnp.einsum("rkd,rk->rd", held[table], jnp.append(weights, 0.0)[table])

    assert_contract(summed, operands, directions, cotangent, "an exchange's slot sums", plain_fn=plain,
                    taking=BOUND_ORDERS)


COMBINED_FORMS = ("rows", "gathered", "named", "initial")
"""A combined grouped gemm's calls: its rows its own, or gathered from its tokens (`gather`, a token's row per
route, as an expert dispatch's), its output named (`named`, kept for its reverse), its tokens' sums starting
from an addend (`initial`, a mixture's shared experts' output)."""


@pytest.mark.parametrize("form", COMBINED_FORMS)
@pytest.mark.parametrize("kernel", ROUTED_KERNELS)
def test_a_combined_grouped_gemm_holds_every_order(kernel, form):
    """`gemm.gemm` of a `combined.Combined` scatter, its rows weighed and summed into their tokens in its own
    call: its reverse reads each token's cotangent through its slots' tokens, weighs each slot's product
    with its matrix after, and takes each weight's against the operand's row, no `[slots, width]` cotangent
    (`combined.pulled`), every order as the rows' product, its combine's meaning after
    (`moe._combined_routes`): in each of its calls (`COMBINED_FORMS`), on each routed kernel
    (`ROUTED_KERNELS`), the forward and higher orders through its sum's meaning."""
    from dew.nn.kernels.combined import Combined

    inverse = jnp.argsort(ROUTES).astype(jnp.int32)
    sizes = jnp.asarray([2, 3, 1], jnp.int32)
    gather = jnp.asarray(ROUTES // 2) if form == "gathered" else None
    shape = (6, 4) if gather is None else (3, 4)
    shapes = (shape, (3, 4, 5), (3, 2), *([(3, 5)] if form == "initial" else []))
    operands, directions = normal_draw(16711, *shapes), normal_draw(16712, *shapes)
    (cotangent,) = normal_draw(16713, (3, 5))

    def combined(rows, matrices, weights, *initial):
        scales = jax.lax.stop_gradient(weights.ravel()[ROUTES])
        return gemm.gemm(rows, matrices, sizes, out_dtype=rows.dtype, gather=gather,
                         named=("output",) if form == "named" else (),
                         scatter=Combined(jnp.asarray(ROUTES), inverse.reshape(3, 2), weights, scales,
                                          *initial))

    def plain(rows, matrices, weights, *initial):
        groups = jnp.repeat(jnp.arange(3), np.asarray(sizes), total_repeat_length=6)
        products = jnp.einsum("rd,rdw->rw", rows if gather is None else rows[gather], matrices[groups])
        summed = jnp.einsum("tkw,tk->tw", products[inverse].reshape(3, 2, 5), weights)
        return summed + initial[0] if initial else summed

    with generation.assumed("sm90", interpreted=kernel != "rime"), generation.chosen(routed_sum=kernel):
        assert_contract(combined, operands, directions, cotangent, f"a combined grouped gemm, {form}",
                        plain_fn=plain, taking=BOUND_ORDERS)


@pytest.mark.parametrize("dtype", ["bfloat16", "float8_e4m3fn"])
def test_a_narrow_combined_grouped_gemms_rows_matrices_and_route_weights_take_their_gradients(dtype):
    """A `combined.Combined` grouped gemm of bf16 or e4m3 rows and matrices at their own compute, its output
    fp32. Its reverse weighs each slot's product against the forward's operand rows at the floor of their
    dtypes (`combined.pulled`, `at_least_fp32`; row 17150: JAX's lattice, which promotes no 8-bit float,
    raised). Its kernel gradient multiplies the fp32 cotangent by the rows weighed at that width
    (`combined.Weighed`, row 17156: weighed and rounded to the rows' dtype first, the matrices' error 1.4
    times the program's, a worst row 33 times at Check 1). Its value and its rows' and matrices' gradients
    hold Check 1 against the program's own transpose. Its route weights' cotangent, each slot's
    input-gradient row against its operand row (the program's: its token's cotangent against the slot's
    product row, exact for narrow operands where the input gradient's fp32 rows are rounded: an fp32
    association, no row saved, row 17150's ruling), holds the fp32 bound of its products' sum against
    float64 (`assert_fp32_reduction_bound`), its slot sums as Dew's products sum
    (`precision.widened_reduction`)."""
    from reference_error import assert_fp32_reduction_bound

    from dew.nn.kernels.combined import Combined

    inverse = jnp.argsort(ROUTES).astype(jnp.int32)
    sizes = jnp.asarray([2, 3, 1], jnp.int32)
    narrow, highest = jnp.dtype(dtype), jax.lax.Precision.HIGHEST
    depth, width = 128, 64

    def draw(seed):
        rng = np.random.default_rng(17150 + seed)
        return (jnp.asarray(rng.standard_normal((6, depth)), narrow),
                jnp.asarray(rng.standard_normal((3, depth, width)) / 8, narrow),
                jnp.asarray(rng.random((3, 2)), jnp.float32),
                jnp.asarray(rng.standard_normal((3, width)), jnp.float32))

    def combined(rows, matrices, weights):
        scales = jax.lax.stop_gradient(weights.ravel()[ROUTES])
        return gemm.gemm(rows, matrices, sizes, compute=narrow, out_dtype=jnp.float32, interpret_on_cpu=True,
                         scatter=Combined(jnp.asarray(ROUTES), inverse.reshape(3, 2), weights, scales))

    def program(rows, matrices, weights, dtype):
        groups = jnp.repeat(jnp.arange(3), np.asarray(sizes), total_repeat_length=6)
        products = jnp.einsum("rd,rdw->rw", rows.astype(dtype), matrices.astype(dtype)[groups],
                              precision=highest)
        return jnp.einsum("tkw,tk->tw", products[inverse].reshape(3, 2, width), weights.astype(dtype))

    def arm(product, leaves=3):
        def run(rows, matrices, weights, dy):
            out, pull = jax.vjp(product, rows, matrices, weights)
            return out, *pull(dy)[:leaves]
        return jax.jit(run)

    def dew(*operands, leaves=2):
        with generation.assumed("sm103"), generation.chosen(grouped_matmul="xla"):
            return arm(combined, leaves)(*operands)

    def truth(rows, matrices, weights, dy, leaves=2):
        wide = (operand.astype(jnp.float64) for operand in (rows, matrices, weights))
        out, pull = jax.vjp(functools.partial(program, dtype=jnp.float64), *wide)
        return out, *pull(dy.astype(jnp.float64))[:leaves]

    assert_as_exact(dew, arm(functools.partial(program, dtype=jnp.float32), 2), draw,
                    f"a combined grouped gemm of {dtype} rows", truth_fn=truth, seeds=8)
    for seed in range(8):
        operands = draw(seed)
        weights = dew(*operands, leaves=3)[-1]
        with jax.enable_x64(new_val=True):
            wide = tuple(jnp.asarray(np.asarray(operand.astype(jnp.float32), np.float64))
                         for operand in operands)
            exact = truth(*wide, leaves=3)[-1]
            magnitudes = truth(*(jnp.abs(operand) for operand in wide), leaves=3)[-1]
        assert_fp32_reduction_bound(weights, exact, magnitudes, terms=depth * width)


def test_a_packed_combined_grouped_gemm_starts_each_tokens_sum_from_its_initial():
    """A packed bank's grouped gemm (`NvFp4`, `gemm._packed_gemm`, through `grouped_rows.scattered`) given a
    `combined.Combined` holding an `initial` addend: each token's sum starts from it, as the combine of the
    product's own rows does (`combined.weighted`), none of it dropped on the packed route."""
    from dew.nn.kernels import combined
    from dew.nn.kernels.formats import NvFp4

    inverse = jnp.argsort(ROUTES).astype(jnp.int32)
    sizes = jnp.asarray([2, 3, 1], jnp.int32)
    rows, initial, matrices = normal_draw(17006, (6, 32), (3, 32), (3, 32, 32))
    (weights,) = normal_draw(17007, (3, 2))
    bank = NvFp4.quantized(matrices)
    scales = weights.ravel()[ROUTES]
    joined = combined.Combined(jnp.asarray(ROUTES), inverse.reshape(3, 2), weights, scales, initial)
    got = gemm.gemm(rows, bank, sizes, out_dtype=jnp.float32, scatter=joined)
    own = gemm.gemm(rows, bank, sizes, out_dtype=jnp.float32)
    np.testing.assert_array_equal(np.asarray(got), np.asarray(combined.weighted(
        own, inverse.reshape(3, 2), weights, initial)))


def test_a_combined_grouped_gemms_wider_route_weights_take_their_cotangent_at_their_width():
    """`gemm.gemm` of a `combined.Combined` scatter, its rows and matrices fp32 and its routes' weights fp64
    (x64), pulled back through a jit: each route weight's cotangent sums its slots at the weights' width on
    every platform's arm (`combined.pulled`: both its terms at that width, so a CPU's widened reduction, which
    rounds a float32 term's sums back to float32, never takes them, where JAX refused the platform split's
    unequal arms), exactly the plain formula's at integer draws."""
    from dew.nn.kernels.combined import Combined

    inverse = jnp.argsort(ROUTES).astype(jnp.int32)
    sizes = jnp.asarray([2, 3, 1], jnp.int32)
    rng = np.random.default_rng(17151)
    draws = [rng.integers(-3, 4, shape) for shape in ((6, 4), (3, 4, 5), (3, 2), (3, 5))]
    groups = np.repeat(np.arange(3), np.asarray(sizes))
    products = np.einsum("rd,rdw->rw", draws[0], draws[1][groups])
    want = np.einsum("tkw,tw->tk", products[np.asarray(inverse)].reshape(3, 2, 5), draws[3])
    with jax.enable_x64(new_val=True):
        rows, matrices, cotangent = (jnp.asarray(draws[i], jnp.float32) for i in (0, 1, 3))
        weights = jnp.asarray(draws[2], jnp.float64)

        def combined(rows, matrices, weights):
            scales = jax.lax.stop_gradient(weights.ravel()[ROUTES])
            out = gemm.gemm(rows, matrices, sizes, out_dtype=jnp.float32,
                            scatter=Combined(jnp.asarray(ROUTES), inverse.reshape(3, 2), weights, scales))
            return jnp.vdot(out, cotangent)

        got = jax.jit(jax.grad(combined, argnums=(0, 1, 2)))(rows, matrices, weights)[2]
    np.testing.assert_array_equal(np.asarray(got), want)


@pytest.mark.parametrize("kernel", ROUTED_KERNELS)
def test_a_combined_grouped_gemms_routes_weights_differentiated_alone_take_their_gradient(kernel):
    """`gemm.gemm` of a `combined.Combined` scatter, its rows and matrices held (a router's weights' gradient
    alone): each route's weight's gradient is its row's product against its token's cotangent, the plain
    formula's, exactly at integer draws (`combined.weighed`: none was formed where no rows' was asked)."""
    from dew.nn.kernels.combined import Combined

    inverse = jnp.argsort(ROUTES).astype(jnp.int32)
    sizes = jnp.asarray([2, 3, 1], jnp.int32)
    rng = np.random.default_rng(16714)
    rows, matrices, weights, cotangent = (jnp.asarray(rng.integers(-3, 4, shape), jnp.float32)
                                          for shape in ((6, 4), (3, 4, 5), (3, 2), (3, 5)))

    def combined(weights):
        scales = jax.lax.stop_gradient(weights.ravel()[ROUTES])
        out = gemm.gemm(rows, matrices, sizes, out_dtype=rows.dtype,
                        scatter=Combined(jnp.asarray(ROUTES), inverse.reshape(3, 2), weights, scales))
        return jnp.vdot(out, cotangent)

    groups = np.repeat(np.arange(3), np.asarray(sizes))
    products = np.einsum("rd,rdw->rw", np.asarray(rows), np.asarray(matrices)[groups])
    expected = np.einsum("tkw,tw->tk", products[np.asarray(inverse)].reshape(3, 2, 5), np.asarray(cotangent))
    with generation.assumed("sm90", interpreted=kernel != "rime"), generation.chosen(routed_sum=kernel):
        got = jax.grad(combined)(weights)
    np.testing.assert_array_equal(np.asarray(got), expected)


@pytest.mark.mesh(devices=4)
def test_an_expert_exchange_holds_every_order():
    """`expert_exchange._exchanged`, an exchange over the expert axis bound with its reverse over the runs
    each device holds. It differentiates both the source rows and the output buffer, which starts
    at zero on every row the exchange writes."""
    _exchange_contract(2, 16619, "an expert exchange")


@pytest.mark.mesh(devices=4)
@pytest.mark.parametrize("recipe", ["blockwise_fp8", "mxfp8"])
def test_a_wired_expert_exchange_holds_every_order(recipe):
    """`expert_exchange._exchanged` of rows moved as a recipe's quantization of them
    (`expert_exchange.Wired`), differentiated as the rows' own exchange, its value there that exchange's
    (`Realization.differentiated_meaning`): every order, forward and reverse (row 17670: a reverse law alone
    refused its forward mode); its operand's and its output's, whose rows it writes are zeros."""
    _exchange_contract(128, 17329, "a wired expert exchange", recipe)


def _exchange_contract(width: int, seed: int, label: str, recipe: str | None = None):
    """Exercise the GPU's ragged collective and its transpose at every order on the CPU mesh."""
    from jax.sharding import PartitionSpec as P

    from dew.nn import expert_exchange

    table = jnp.asarray([[2, 0, 1, 1], [1, 2, 0, 1], [0, 1, 3, 0], [1, 1, 1, 1]], jnp.int32)
    share = 3
    mesh = jax.make_mesh((4,), ("expert",), axis_types=(jax.sharding.AxisType.Auto,),
                         devices=jax.devices()[:4])

    def shard(operand, output, *, wired: bool):
        me = jax.lax.axis_index("expert")
        starts = jnp.cumsum(table, axis=1) - table
        sent = expert_exchange.Runs(starts[me], table[me], jnp.full((4,), me * share, jnp.int32))
        received = expert_exchange.Runs(jnp.arange(4, dtype=jnp.int32) * share, table[:, me], starts[:, me])
        held = expert_exchange.wired_rows(recipe, operand) if wired and recipe is not None else None
        return expert_exchange._exchanged(operand, output, sent, received, axes=("expert",), wired=held)

    def exchanged(operand, output, *, wired: bool = True):
        return jax.shard_map(functools.partial(shard, wired=wired), mesh=mesh, in_specs=P("expert"),
                             out_specs=P("expert"))(operand, output)

    operand, direction_operand = normal_draw(seed, (4 * 4, width), (4 * 4, width))
    direction_output, cotangent = normal_draw(seed + 1, (4 * 4 * share, width), (4 * 4 * share, width))
    output = jnp.zeros((4 * 4 * share, width), jnp.float32)
    plain = None if recipe is None else functools.partial(exchanged, wired=False)
    with generation.assumed("sm90"):
        assert_contract(exchanged, (operand, output), (direction_operand, direction_output), cotangent,
                        label, truth_fn=plain, plain_fn=plain, placement="local",
                        taking=BOUND_ORDERS if recipe is None else None)


OVERFLOWED = {
    # Eight tokens a device of one slot each over four experts on four shards, device 0's three to shard 1:
    # a token past the balanced share, a second round of exchanges and projections.
    "rows": [[0, 0, 1, 1, 1, 2, 2, 3], [0, 0, 1, 1, 2, 2, 3, 3], [0, 0, 1, 1, 2, 2, 3, 3],
             [0, 0, 1, 1, 2, 2, 3, 3]],
    # Eight tokens a device of two slots each over eight experts, device 0's every slot on shard 1: four
    # rounds of slots over the eight tokens its rows reach shard 1 with once, the others' one.
    "combined": [[[2, 3]] * 8] + [[[0, 1], [0, 2], [2, 3], [4, 7], [6, 7], [1, 5], [3, 6], [4, 5]]] * 3,
}
"""Skewed routings each exchange overflows its balanced share with, taking further rounds (`moe._rounds`)."""


@pytest.mark.mesh(devices=4)
@pytest.mark.parametrize("exchange", sorted(OVERFLOWED))
def test_an_overflowing_expert_exchange_holds_every_order(exchange):
    """An expert exchange whose skewed routing overflows a round (`OVERFLOWED`), whole: `moe._exchange_shard`,
    its slots' rows exchanged, projected by each shard's experts' scales and sent back, or
    `moe._exchange_combined`, each token's row sent once a shard and its slots' weighted sums returned,
    every round past the first recomputed in its reverse (`moe._rounds`): every order, of its tokens, its
    experts' parameters and its routes' weights (row 17329's EP theme: the contracts held one round's
    exchange alone), each as the exchange's own formula, every shard's projection of a token's slots by its
    expert's scale (`plain`): its replicated scales' gradient summed once over the shards (its review: each
    round's pullback summed the shards, and its rounds' sum summed them again)."""
    from jax.sharding import PartitionSpec as P

    from dew.nn.moe import _exchange_combined, _exchange_shard

    combined = exchange == "combined"
    experts = 8 if combined else 4
    indices = jnp.asarray(np.asarray(OVERFLOWED[exchange], np.int32).reshape(32, -1))
    mesh = jax.make_mesh((4,), ("expert",), axis_types=(jax.sharding.AxisType.Auto,),
                         devices=jax.devices()[:4])

    def project(rows, sizes, ids, scales):
        return rows * scales[jnp.minimum(ids, scales.shape[0] - 1)][:, None], ()

    def shard(x, indices, scales, weights):
        dispatch = _exchange_combined if combined else _exchange_shard
        return dispatch(project, x, indices, scales, weights, num_experts=experts, axes=("expert",),
                        output_dtype=x.dtype, capacity=None)[0]

    def exchanged(x, scales, weights):
        return jax.shard_map(shard, mesh=mesh, in_specs=(P("expert"), P("expert"), P(), P("expert")),
                             out_specs=P("expert"))(x, indices, scales, weights)

    def plain(x, scales, weights):
        # A slot's row its token's by its weight and its expert's scale on its shard, a combined exchange's
        # slots summed a token.
        scaled = weights * scales[indices % (experts // 4)]
        return x * jnp.sum(scaled, axis=-1, keepdims=True) if combined else x[:, None] * scaled[..., None]

    x, direction_x = normal_draw(17331, (32, 8), (32, 8))
    scales, direction_scales = normal_draw(17332, (experts // 4,), (experts // 4,))
    weights, direction_weights = normal_draw(17333, (32, indices.shape[-1]), (32, indices.shape[-1]))
    out = jax.eval_shape(exchanged, x, scales, weights)
    (cotangent,) = normal_draw(17334, out.shape)
    assert_contract(exchanged, (x, scales, weights), (direction_x, direction_scales, direction_weights),
                    cotangent, f"an overflowing expert exchange, {exchange}", placement="local")
    # Its value and every gradient, the replicated scales' among them, the formula's own.
    value, pulled = jax.vjp(exchanged, x, scales, weights)
    truth, truth_pulled = jax.vjp(plain, x, scales, weights)
    for label, got, held in (("value", value, truth), *zip(("tokens", "scales", "weights"), pulled(cotangent),
                                                         truth_pulled(cotangent), strict=True)):
        assert_rows_near(np.atleast_1d(got), np.atleast_1d(held), f"{exchange}'s {label}", scaled=1e-5)


def test_the_fused_router_holds_every_order():
    """`kernels.router.routed`, tangent from the kernel's outputs (the router's own arithmetic at its
    choices, `RouterForm.weighed`): a softmax's top 3 renormalized and as scored, and DeepSeek's form, a
    sigmoid's chosen on its balancing bias inside the better of two expert groups by their best expert,
    weighed by its score and the bias over their sum; local: a mesh falls to XLA
    (`kernels.router.RouterCase.whole`), `test_an_expert_softmax_holds_every_order`."""
    # Natively the target in effect stays, a GPU tier part's prepare's among them.
    interpreted = interprets()
    deepseek = router.RouterForm(3, 'sigmoid', biased=True, bias_in_weights=True, expert_groups=2,
                                 group_score='max')
    bias = jnp.linspace(-0.2, 0.2, 8, dtype=jnp.float32)

    def fused(logits):
        with generation.assumed("sm90", interpreted=True) if interpreted else contextlib.nullcontext():
            renormalized, _, scores = router.routed(logits, form=router.RouterForm(3))
            scored, _, _ = router.routed(logits, form=router.RouterForm(3, normalized=False))
            grouped, _, sigmoids = router.routed(logits, bias, form=deepseek)
        return jnp.concatenate([leaf.ravel() for leaf in (renormalized, scored, scores, grouped, sigmoids)])

    def plain(logits):
        scores = jax.nn.softmax(logits, axis=-1)
        _, indices = jax.lax.top_k(scores, 3)
        sigmoids = jax.nn.sigmoid(logits)
        selection = (sigmoids + bias).reshape(3, 2, 4)
        best = jnp.argmax(jnp.max(selection, axis=-1), axis=-1)
        kept = jnp.repeat(jax.nn.one_hot(best, 2, dtype=bool), 4, axis=-1)
        _, chosen = jax.lax.top_k(jnp.where(kept, selection.reshape(3, 8), -jnp.inf), 3)
        gated = jnp.take_along_axis(sigmoids + bias, chosen, axis=-1)
        leaves = (jax.nn.softmax(jnp.take_along_axis(logits, indices, axis=-1), axis=-1),
                  jnp.take_along_axis(scores, indices, axis=-1), scores,
                  gated / (jnp.sum(gated, axis=-1, keepdims=True) + router.WEIGHT_SUM_EPSILON), sigmoids)
        return jnp.concatenate([leaf.ravel() for leaf in leaves])

    # A seed's logits of three tokens over eight experts and their direction, and a cotangent of
    # the five outputs flattened.
    assert_drawn_contract(fused, contract_draw(14176, ((3, 8),), (3 * (3 + 3 + 8 + 3 + 8),)), 1.0,
                          "the fused router", truth_fn=plain, plain_fn=plain,
                          without=INTERPRETED_REMAT, placement="local", taking=BOUND_ORDERS)


@pytest.mark.parametrize("point", EXTREME_COTANGENTS)
def test_a_softmaxs_pullback_of_a_cotangent_near_the_largest_holds_every_order(point):
    """`categorical.softmax_tangent`, `categorical.probabilities`'; `router.expert_softmax` is bound to it.
    A where's unselected `-inf` made reverse over forward NaN where the plain formula's is finite
    (row 14098). Cotangents at float32's end are the accurate forms' guarantee (its pivoted form), the
    default's PyTorch's backward (row 16500)."""
    from dew.nn.kernels.generation import run_precision
    from dew.nn.numerics import Numerics

    logits, cotangent = EXTREME_COTANGENTS[point]
    (direction,) = normal_draw(14087, (1, len(logits)))
    args = ((jnp.asarray([logits], jnp.float32),), (direction,), jnp.asarray([cotangent], jnp.float32),
            f"a softmax's pullback, {point}")
    # Every function a module's, so each order's programs compile once across the points and both calls.
    softmax = categorical_probabilities()
    with run_precision(Numerics(forms="accurate")):
        assert_contract(softmax, *args, truth_fn=_plain_softmax, taking=ORDER_SETS["first orders"])
        assert_contract(softmax, *args, truth_fn=_plain_softmax, plain_fn=_plain_softmax)


def _plain_softmax(x):
    """JAX's softmax over the last axis: the plain formula a softmax's contract is held to."""
    return jax.nn.softmax(x, axis=-1)


def test_a_frozen_fp8_product_holds_every_order():
    """`quantization.frozen_fp8_product`, its tangent the decoded kernel's."""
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

    (x,) = normal_draw(476, (5, 16))
    (direction,) = normal_draw(477, (5, 16))
    (cotangent,) = normal_draw(478, (5, 8))
    assert_contract(frozen, (x,), (direction,), cotangent, "a frozen FP8 product", truth_fn=plain,
                    plain_fn=plain)


def test_a_bound_launch_holds_every_order():
    """`derivatives.bind`'s launch arm (the last operand a parameter bound as a launch of itself):
    its value and every derivative XLA's of it, its reverse mode's cotangents leaving together."""
    primals = normal_draw(6471, (4, 32, 64), (64,))
    direction = normal_draw(6472, (4, 32, 64), (64,))
    (cotangent,) = normal_draw(6473, (4, 32, 64))

    def plain(rows, weight):
        return jnp.tanh(rows) * weight + rows * rows

    assert_contract(bound_launch(plain), primals, direction, cotangent, "a bound launch", plain_fn=plain,
                    taking=BOUND_ORDERS)


def test_a_cpu_channel_blocked_convolution_holds_every_order():
    """`conv._channel_blocked` (rows 15316, 15317): a launch bound to the one convolution as its meaning,
    its reverse mode the blocked sum's."""
    from dew.nn.conv import _conv_general_dilated

    numbers = ("NHWC", "HWIO", "NHWC")
    primals = normal_draw(15316, (1, 4, 4, 128), (3, 3, 128, 64))
    direction = normal_draw(15317, (1, 4, 4, 128), (3, 3, 128, 64))
    (cotangent,) = normal_draw(15318, (1, 4, 4, 64))

    def blocked(x, w):
        return _conv_general_dilated(x, w, (1, 1), "SAME", dimension_numbers=numbers)

    def plain(x, w):
        return jax.lax.conv_general_dilated(x, w, (1, 1), "SAME", dimension_numbers=numbers)

    assert_contract(blocked, primals, direction, cotangent, "a CPU channel-blocked convolution",
                    plain_fn=plain)


def test_an_fp8_codes_product_holds_every_order():
    """`gemm.fp8_codes_product` through Rime's read of the codes on an A100, `linear_tangent` (row
    8548)."""
    (raw,) = normal_draw(8548, (128, 256), scale=1.0)
    matrix = raw.astype(jnp.float8_e4m3fn)
    (x,) = normal_draw(8552, (64, 256), scale=1.0)
    (dx,) = normal_draw(8553, (64, 256), scale=1.0)
    (cotangent,) = normal_draw(8554, (64, 128))

    def product(rows):
        return gemm.fp8_codes_product(rows.astype(jnp.float8_e4m3fn), matrix, out_dtype=jnp.float32,
                                      interpret_on_cpu=True)

    def plain(rows):
        return jax.lax.dot_general(rows.astype(jnp.float8_e4m3fn).astype(jnp.float32),
                                   matrix.astype(jnp.float32), (((1,), (1,)), ((), ())),
                                   precision=jax.lax.Precision.HIGHEST)

    with generation.assumed("sm80"):
        assert_contract(product, (x,), (dx,), cotangent, "fp8 codes product", truth_fn=plain, plain_fn=plain,
                        without=INTERPRETED_REMAT)


def test_a_window_product_holds_every_order():
    """`gemm.window_product` (`linear_tangent`, row 5387), a lossless bfloat16 window read where it lies by
    Rime's GEMM; grouped on XLA, `xla_products.decoded_dot`'s ragged dot and declared transpose."""
    from dew.nn.kernels import formats

    depth = 256
    weights = normal_draw(5387, (depth, 64), scale=0.02)[0].astype(jnp.bfloat16)
    window = formats.Bf16Window.of(np.asarray(weights))
    banked = formats.Bf16Window.of(np.stack([np.asarray(weights), np.asarray(weights)[:, ::-1]]))
    sizes = jnp.asarray([24, 40], jnp.int32)
    (x,) = normal_draw(5388, (64, depth))
    (dx,) = normal_draw(5389, (64, depth))
    (cotangent,) = normal_draw(5390, (64, 64))

    def product(rows):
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
        assert_contract(product, (x,), (dx,), cotangent, "window product", truth_fn=plain,
                        plain_fn=plain, without=INTERPRETED_REMAT, taking=BOUND_ORDERS)
        assert_contract(grouped, (x,), (dx,), cotangent, "grouped window product",
                        truth_fn=plain_grouped, plain_fn=plain_grouped, without=INTERPRETED_REMAT,
                        taking=BOUND_ORDERS)


def test_a_softmaxs_tied_class_keeps_its_share_beside_a_pivot_of_one():
    """`categorical_probabilities` under the accurate forms (its pivoted pullback; the default's is PyTorch's,
    row 16500): `1 - 1.03e-9` rounded to one gave the tied class zero, the pivot twice its share;
    differences to the pivot less the mean's, the pivot of one never rounded into the mean."""
    from dew.nn.kernels.generation import run_precision
    from dew.nn.numerics import Numerics

    logits = jnp.asarray([0.0, 0.0, -20.0], jnp.float32)
    probability = np.asarray(categorical_probabilities()(logits), np.float64)
    share = np.float32(probability[1] * probability[2] / probability.sum())
    with run_precision(Numerics(forms="accurate")):
        _, pullback = jax.vjp(categorical_probabilities(), logits)
        (pulled,) = pullback(jnp.asarray([1.0, 1.0, 0.0], jnp.float32))
    _, tangent = jax.jvp(categorical_probabilities(), (logits,), (jnp.asarray([0.0, 0.0, 1.0], jnp.float32),))
    assert np.asarray(pulled)[1] == share
    assert np.asarray(tangent)[1] == -share


def test_a_softmaxs_derivative_over_no_rows_is_empty():
    """A softmax's tangent and pullback over a batch of no rows are empty, as its value is (a bound read off
    the first row raised `IndexError`)."""
    logits = jnp.zeros((0, 4), jnp.float32)
    _, tangent = jax.jvp(categorical_probabilities(), (logits,), (logits,))
    _, pullback = jax.vjp(categorical_probabilities(), logits)
    (pulled,) = pullback(logits)
    assert tangent.shape == pulled.shape == (0, 4)


def _no_fusion_dots(lowered) -> list[str]:
    from jax.extend.mlir import ir

    from dew.nn.kernels.lowered import reached_operations

    def read_dot(op):
        if op.name != "stablehlo.dot_general":
            return None
        if "mhlo.frontend_attributes" not in op.attributes:
            return ""
        attrs = ir.DictAttr(op.attributes["mhlo.frontend_attributes"])
        return ir.StringAttr(attrs["rime_no_fusion"]).value if "rime_no_fusion" in attrs else ""

    return reached_operations(lowered, read_dot)


def _assert_reused_route_jvp_and_vjp(b300, h100, specs, named_route, xla_route):
    from dew.nn.kernels import assembled, gemm, generation
    from dew.nn.kernels.hooks import Hook

    with generation.assumed("sm90"), jax.default_device(h100):
        xla_jvp = jax.jit(
            lambda x, dx, w, dw: jax.jvp(
                lambda a, b: gemm.gemm(a, b, None, out_dtype=jnp.bfloat16, selected=xla_route),
                (x, w), (dx, dw),
            )
        ).lower(specs[0], specs[0], specs[1], specs[1])
    assert _no_fusion_dots(xla_jvp) == ["1", "1", "1"], _no_fusion_dots(xla_jvp)
    assert [b for b in assembled.binaries(xla_jvp.compile()) if b.kind == "rime"] == []

    ct_spec = jax.ShapeDtypeStruct((384, 768), jnp.bfloat16)

    def silu_with_vjp(x, w, ct, *, precision):
        out, pull = jax.vjp(
            lambda a, b: gemm.gemm(a, b, None, out_dtype=jnp.bfloat16, precision=precision,
                                   epilogue=Hook(jax.nn.silu), selected=named_route),
            x, w,
        )
        return out, pull(ct)

    with generation.assumed("sm103"), jax.default_device(b300), generation.chosen(grouped_matmul="xla"):
        silu_vjp = jax.jit(
            lambda x, w, ct: silu_with_vjp(x, w, ct, precision=jax.lax.Precision.DEFAULT)
        ).lower(*specs, ct_spec)
        silu_vjp_wide = jax.jit(
            lambda x, w, ct: silu_with_vjp(x, w, ct, precision=jax.lax.Precision.HIGHEST)
        ).lower(*specs, ct_spec)
        rime_jvp = jax.jit(
            lambda x, dx, w, dw: jax.jvp(
                lambda a, b: gemm.gemm(a, b, None, out_dtype=jnp.bfloat16, selected=named_route),
                (x, w), (dx, dw),
            )
        ).lower(specs[0], specs[0], specs[1], specs[1])
    assert all(flag != "1" for flag in _no_fusion_dots(silu_vjp)), _no_fusion_dots(silu_vjp)
    assert all(flag != "1" for flag in _no_fusion_dots(rime_jvp)), _no_fusion_dots(rime_jvp)
    silu_bins = [b for b in assembled.binaries(silu_vjp.compile()) if b.kind == "rime"]
    assert len([b for b in silu_bins if b.kernel.startswith("rime_gemm_")]) >= 2, silu_bins
    wide_bins = [b for b in assembled.binaries(silu_vjp_wide.compile()) if b.kind == "rime"]
    assert any(b.kernel.startswith("rime_gemm_") for b in wide_bins), wide_bins
    jvp_bins = [b for b in assembled.binaries(rime_jvp.compile()) if b.kind == "rime"]
    assert any(b.kernel.startswith("rime_gemm_") for b in jvp_bins), jvp_bins


def test_a_reused_named_rime_route_keeps_explicit_pin_outside_chosen_scope():
    """Reusing a resolved `Route(kernel='rime', forced='rime')` via `gemm(selected=route)` outside
    `generation.chosen(grouped_matmul='rime')` preserves `explicit=true` through whole and row-sharded B300
    compiles instead of deferring plain BF16 products to XLA, while unpinned calls still defer."""
    import dataclasses

    from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec

    from dew.nn.dense import Dense
    from dew.nn.kernels import assembled, gemm, generation, selection
    from dew.nn.kernels.hooks import Hook

    layer = Dense(768, use_bias=False, dtype=jnp.bfloat16)
    b300 = generation.compile_only_gpus("sm103")[0]
    specs = (jax.ShapeDtypeStruct((384, 512), jnp.bfloat16), jax.ShapeDtypeStruct((512, 768), jnp.bfloat16))
    with (generation.assumed("sm103"), jax.default_device(b300),
          generation.chosen(grouped_matmul="rime"), generation.routes() as routes):
        jax.jit(lambda x, k: layer.apply({"params": {"kernel": k}}, x)).lower(*specs)
    (named_route,) = [r for r in routes if r.choice is generation.Choice.GROUPED_MATMUL]
    assert named_route.kernel == "rime" and named_route.forced == "rime", named_route

    with generation.assumed("sm103"), jax.default_device(b300):
        unpinned = jax.jit(lambda x, w: gemm.gemm(x, w, None, out_dtype=jnp.bfloat16)).lower(*specs)
        pinned = jax.jit(
            lambda x, w: gemm.gemm(x, w, None, out_dtype=jnp.bfloat16, selected=named_route)
        ).lower(*specs)
        applied_pinned = jax.jit(
            lambda x, w: gemm.gemm(x, w, None, out_dtype=jnp.bfloat16,
                                   prologue=Hook(lambda t: t), applied=x, selected=named_route)
        ).lower(*specs)
    assert [b for b in assembled.binaries(unpinned.compile()) if b.kind == "rime"] == []
    for label, lowered in (("whole", pinned), ("applied", applied_pinned)):
        bins = [b for b in assembled.binaries(lowered.compile()) if b.kind == "rime"]
        assert bins and all(b.kernel.startswith("rime_gemm_") for b in bins), (label, bins)

    # Reusing a forced Rime route on a call Rime refuses must raise `KernelRefused` instead of
    # silently falling back to auto/XLA when revalidating outside `generation.chosen`.
    non_local_ep = Hook(lambda y: y - jnp.mean(y, axis=-1, keepdims=True))
    with generation.assumed("sm103"), jax.default_device(b300), pytest.raises(selection.KernelRefused):
        jax.jit(
            lambda x, w: gemm.gemm(x, w, None, out_dtype=jnp.bfloat16,
                                   epilogue=non_local_ep, selected=named_route)
        ).lower(*specs)

    gpu_mesh = Mesh(np.asarray(generation.compile_only_gpus("sm103", count=2)), ("data",),
                    axis_types=(AxisType.Explicit,))
    x_sh = jax.ShapeDtypeStruct((384, 512), jnp.bfloat16,
                                sharding=NamedSharding(gpu_mesh, PartitionSpec("data", None)))
    w_sh = jax.ShapeDtypeStruct((512, 768), jnp.bfloat16,
                                sharding=NamedSharding(gpu_mesh, PartitionSpec()))
    with jax.set_mesh(gpu_mesh), generation.assumed("sm103"):
        sharded_pinned = jax.jit(
            lambda x, w: gemm.gemm(x, w, None, out_dtype=jnp.bfloat16, selected=named_route)
        ).lower(x_sh, w_sh)
    sharded_bins = [b for b in assembled.binaries(sharded_pinned.compile()) if b.kind == "rime"]
    assert sharded_bins and all(b.kernel.startswith("rime_gemm_") for b in sharded_bins), sharded_bins

    # Reusing a forced XLA route outside `chosen(grouped_matmul="xla")` on H100 must keep XLA passthrough
    # (`rime_no_fusion`) so Rime's PJRT never steals the dot, and refuse contradictory `gemm_epilogue="fused"`
    # stages identically to a fresh forced-XLA call.
    h100 = generation.compile_only_gpus("sm90")[0]
    with (generation.assumed("sm90"), jax.default_device(h100),
          generation.chosen(grouped_matmul="xla"), generation.routes() as xla_routes):
        jax.jit(lambda x, k: layer.apply({"params": {"kernel": k}}, x)).lower(*specs)
    (xla_route,) = [r for r in xla_routes if r.choice is generation.Choice.GROUPED_MATMUL]
    assert xla_route.kernel == "xla" and xla_route.forced == "xla", xla_route

    with generation.assumed("sm90"), jax.default_device(h100):
        xla_replayed = jax.jit(
            lambda x, w: gemm.gemm(x, w, None, out_dtype=jnp.bfloat16, selected=xla_route)
        ).lower(*specs)
    assert _no_fusion_dots(xla_replayed) == ["1"], _no_fusion_dots(xla_replayed)
    assert [b for b in assembled.binaries(xla_replayed.compile()) if b.kind == "rime"] == []

    for choices, sel in (
        ({"grouped_matmul": "xla", "gemm_epilogue": "fused"}, None),
        ({"gemm_epilogue": "fused"}, xla_route),
        ({"gemm_epilogue": "fused"}, dataclasses.replace(xla_route, forced=None)),
    ):
        with (generation.assumed("sm90"), jax.default_device(h100),
              generation.chosen(**choices), pytest.raises(selection.KernelRefused)):
            jax.jit(
                lambda x, w, s=sel: gemm.gemm(
                    x, w, None, out_dtype=jnp.bfloat16,
                    epilogue=Hook(lambda a: a * 2.0),
                    stages=(generation.Choice.GEMM_EPILOGUE,), selected=s,
                )
            ).lower(*specs)

    _assert_reused_route_jvp_and_vjp(b300, h100, specs, named_route, xla_route)


def _tgmm_output_and_users(lowered) -> list[tuple[str, tuple[str, ...]]]:
    """Return `(output_dtype, consumer_op_names)` for each `rime.grouped_tgmm` composite in `lowered`."""
    from jax.extend.mlir import ir

    from dew.nn.kernels.lowered import reached_operations, rime_launch

    def inspect_tgmm(op):
        if rime_launch(op) != "rime.grouped_tgmm":
            return None
        attrs = ir.DictAttr(op.attributes["composite_attributes"])
        out_dt = ir.StringAttr(attrs["output_dtype"]).value if "output_dtype" in attrs else ""
        users = tuple(use.owner.name for use in op.results[0].uses)
        return (out_dt, users)

    return reached_operations(lowered, inspect_tgmm)


def test_wide_copy_and_deferred_gradient_barrier_emit_f32_tgmm_into_add():
    """`copies.WideCopy` + `derivatives.deferred_gradient_barrier` let accumulating grouped pullbacks
    read a bf16 compute copy (never reading `master`'s primal value) while emitting `rime.grouped_tgmm`
    in `f32` straight into the carry `add` with no barrier between them, keeping default barriers intact."""
    from dew.nn import derivatives
    from dew.nn.copies import WideCopy

    rng = np.random.default_rng(21085)
    x = jnp.asarray(rng.standard_normal((64, 32)), jnp.bfloat16)
    w1 = jnp.asarray(rng.standard_normal((4, 32, 48)), jnp.bfloat16)
    w2 = jnp.asarray(rng.standard_normal((4, 32, 48)), jnp.bfloat16)
    ct = jnp.asarray(rng.standard_normal((64, 48)), jnp.bfloat16)
    sizes = jnp.asarray([16, 16, 16, 16], jnp.int32)
    unread = jnp.zeros(w1.shape, jnp.float32)

    def ref_single(a, m):
        return jax.lax.ragged_dot(a, m.astype(jnp.bfloat16), sizes,
                                  preferred_element_type=jnp.float32).astype(jnp.bfloat16)

    def single_wide(a, m):
        return gemm.gemm(a, WideCopy(m, w1), sizes, compute=jnp.bfloat16, out_dtype=jnp.bfloat16)

    # Unread all-zero `master` still multiplies `w1` in forward/d_x and produces exact `f32` `d_master`.
    out_w, pull_w = jax.vjp(single_wide, x, unread)
    dx_w, dm_w = pull_w(ct)
    out_r, pull_r = jax.vjp(ref_single, x, w1.astype(jnp.float32))
    dx_r, dm_r = pull_r(ct)
    assert dm_w.dtype == jnp.float32 and dx_w.dtype == jnp.bfloat16
    assert_rows_near(out_w, out_r, "wide_copy_out", scaled=2e-2)
    assert_rows_near(dx_w, dx_r, "wide_copy_dx", scaled=2e-2)
    assert_rows_near(dm_w.reshape(-1, 48), dm_r.reshape(-1, 48), "wide_copy_dm", scaled=2e-2)

    dx_t = jnp.asarray(rng.standard_normal(x.shape), jnp.bfloat16)
    dm_t = jnp.asarray(rng.standard_normal(w1.shape), jnp.float32)
    jp_w, jt_w = jax.jvp(single_wide, (x, unread), (dx_t, dm_t))
    jp_r, jt_r = jax.jvp(ref_single, (x, w1.astype(jnp.float32)), (dx_t, dm_t))
    assert_rows_near(jp_w, jp_r, "wide_copy_jvp_primal", scaled=2e-2)
    assert_rows_near(jt_w, jt_r, "wide_copy_jvp_tangent", scaled=2e-2)

    def paired_wide(a, m1, m2):
        return gemm.gemm(a, WideCopy(m1, w1), sizes, compute=jnp.bfloat16, out_dtype=jnp.bfloat16,
                         out_dtypes=(jnp.bfloat16, jnp.bfloat16), paired=WideCopy(m2, w2))

    _, pull_p = jax.vjp(paired_wide, x, unread, unread)
    dx_p, dm1_p, dm2_p = pull_p((ct, ct))
    _, pull_pr = jax.vjp(lambda a, m1, m2: (ref_single(a, m1), ref_single(a, m2)),
                         x, w1.astype(jnp.float32), w2.astype(jnp.float32))
    dx_pr, dm1_pr, dm2_pr = pull_pr((ct, ct))
    assert dm1_p.dtype == jnp.float32 and dm2_p.dtype == jnp.float32
    assert_rows_near(dx_p, dx_pr, "paired_wide_copy_dx", scaled=2e-2)
    assert_rows_near(dm1_p.reshape(-1, 48), dm1_pr.reshape(-1, 48), "paired_wide_copy_dm1", scaled=2e-2)
    assert_rows_near(dm2_p.reshape(-1, 48), dm2_pr.reshape(-1, 48), "paired_wide_copy_dm2", scaled=2e-2)

    # Non-`gemm` consumers (indexing, arithmetic, `astype`, `jnp.asarray`) fall back via `__jax_array__`
    # to `compute_read(master, copy)`, preserving exact primal bits and `f32` master gradients.
    scales = jnp.asarray(rng.standard_normal((4, 32)), jnp.bfloat16)
    ids = jnp.asarray([0, 1, 2, 3] * 16, jnp.int32)
    sc_out, sc_pull = jax.vjp(
        lambda m: WideCopy(m, scales)[ids] * x + WideCopy(m, scales).astype(jnp.float32)[ids],
        jnp.zeros(scales.shape, jnp.float32),
    )
    (d_sc,) = sc_pull(jnp.ones_like(sc_out))
    assert d_sc.dtype == jnp.float32 and np.any(np.asarray(d_sc) != 0)

    # Native `sm103` lowering: `deferred_gradient_barrier` emits `rime.grouped_tgmm` in `f32` feeding
    # `stablehlo.add` directly with no barrier between; default mode keeps `stablehlo.optimization_barrier`.
    b300 = generation.compile_only_gpus("sm103")[0]
    x_s = jax.ShapeDtypeStruct((256, 128), jnp.bfloat16)
    w_s = jax.ShapeDtypeStruct((4, 128, 128), jnp.bfloat16)
    m_s = jax.ShapeDtypeStruct((4, 128, 128), jnp.float32)
    sz_s = jax.ShapeDtypeStruct((4,), jnp.int32)
    ct_s = jax.ShapeDtypeStruct((256, 128), jnp.bfloat16)

    def accum_step(a, copy_w, sz, carry, back, *, defer: bool):
        def proj(tok, master):
            return gemm.gemm(tok, WideCopy(master, copy_w), sz, compute=jnp.bfloat16,
                             out_dtype=jnp.bfloat16)

        ctx = derivatives.deferred_gradient_barrier() if defer else contextlib.nullcontext()
        with ctx:
            _, pull = jax.vjp(proj, a, jnp.zeros(copy_w.shape, jnp.float32))
            d_a, d_w = pull(back)
        next_carry = carry + d_w
        if defer:
            d_a, next_carry = derivatives.with_gradients_formed(d_a, next_carry)
        return d_a, next_carry

    from dew.nn.copies import wide_read, wide_reads

    st_w_s = jax.ShapeDtypeStruct((2, 1, 128, 128), jnp.bfloat16)

    def stacked_step(a, copy_w, sz, back):
        def proj(tok, master):
            with wide_reads():
                return gemm.gemm(tok, wide_read(master, copy_w), sz, compute=jnp.bfloat16,
                                 out_dtype=jnp.bfloat16, layer=jnp.int32(0))

        _, pull = jax.vjp(proj, a, jnp.zeros(copy_w.shape, jnp.float32))
        return pull(back)

    with (generation.assumed("sm103"), jax.default_device(b300),
          generation.chosen(grouped_matmul="rime"), jax.default_matmul_precision("default")):
        deferred_low = jax.jit(functools.partial(accum_step, defer=True)).lower(x_s, w_s, sz_s, m_s, ct_s)
        default_low = jax.jit(functools.partial(accum_step, defer=False)).lower(x_s, w_s, sz_s, m_s, ct_s)
        stacked_low = jax.jit(stacked_step).lower(x_s, st_w_s, sz_s, ct_s)
    deferred_tgmm = _tgmm_output_and_users(deferred_low)
    default_tgmm = _tgmm_output_and_users(default_low)
    stacked_tgmm = _tgmm_output_and_users(stacked_low)
    assert deferred_tgmm == [("f32", ("stablehlo.add",))], deferred_tgmm
    assert default_tgmm == [("f32", ("stablehlo.optimization_barrier",))], default_tgmm
    assert stacked_tgmm == [("f32", ("stablehlo.optimization_barrier",))], stacked_tgmm


@pytest.mark.mesh(devices=2)
def test_explicit_sequence_mesh_launches_projections_and_row_kernels():
    """Explicit sequence-sharded meshes (both size-1 single-GPU and multi-GPU) must lower and differentiate
    `CausalSelfAttention` (Dense projections + 4D QK-RMSNorm) and sibling row-flattening Rime kernels
    (`Dense` with bias, `SwiGLU`, packed `SwiGLU`, `RMSNorm`) on `sm90`/`sm103` without `ShardingTypeError`,
    launching Rime natively via per-shard `manual_map` while leaving column-sharded Explicit weights on XLA
    with exact Explicit output shardings."""
    from flax import linen as nn
    from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec

    from dew.nn.kernels import norm_swiglu
    from dew.nn.kernels.lowered import reached_operations, rime_launch
    from dew.nn.mixer_base import MixerContext
    from dew.nn.mixers.attention import CausalSelfAttention

    attn = CausalSelfAttention(MixerContext(
        emb_features=64, num_heads=4, num_kv_heads=2, head_dim=16, max_seq_len=256,
        qk_norm=True, dtype=jnp.bfloat16))
    dense_bias = Dense(64, use_bias=True, dtype=jnp.bfloat16)
    seq_spec = PartitionSpec(None, "sequence", None)
    repl_spec = PartitionSpec()

    for sm, count in (("sm90", 1), ("sm103", 1), ("sm90", 2)):
        gpus = generation.compile_only_gpus(sm, count=count)
        mesh = Mesh(np.asarray(gpus), ("sequence",), axis_types=(AxisType.Explicit,))
        x_spec = jax.ShapeDtypeStruct((2, 128, 64), jnp.bfloat16, sharding=NamedSharding(mesh, seq_spec))
        gu_spec = PartitionSpec(None, "sequence", None, None)
        g_spec = jax.ShapeDtypeStruct((2, 128, 2, 64), jnp.bfloat16, sharding=NamedSharding(mesh, gu_spec))
        repl = NamedSharding(mesh, repl_spec)
        params = jax.eval_shape(lambda a: nn.unbox(attn.init(jax.random.key(0), a)),
                                jax.ShapeDtypeStruct((2, 128, 64), jnp.bfloat16))
        params = jax.tree.map(
            lambda leaf, sh=repl: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, sharding=sh), params,
        )
        bias_params = jax.eval_shape(lambda a: nn.unbox(dense_bias.init(jax.random.key(1), a)),
                                     jax.ShapeDtypeStruct((2, 128, 64), jnp.bfloat16))
        bias_params = jax.tree.map(
            lambda leaf, sh=repl: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, sharding=sh), bias_params,
        )

        def step(a_params, b_params, x, gu):
            y = attn.apply(a_params, x)
            b = dense_bias.apply(b_params, y)
            s = norm_swiglu.swiglu(
                b, y, lambda g, u: (jax.nn.silu(g.astype(jnp.float32)) * u).astype(g.dtype),
                implementation="rime",
            )
            p = norm_swiglu.packed_swiglu(
                gu, lambda v: (jax.nn.silu(v[..., 0, :].astype(jnp.float32)) * v[..., 1, :]).astype(v.dtype),
                implementation="rime",
            )
            return jnp.sum((s + p).astype(jnp.float32))

        with (jax.set_mesh(mesh), generation.assumed(sm),
              generation.chosen(grouped_matmul="rime")):
            lowered = jax.jit(
                lambda ap, bp, x, gu: jax.value_and_grad(step, argnums=(0, 1, 2, 3))(ap, bp, x, gu)
            ).lower(params, bias_params, x_spec, g_spec)
            launches = set(reached_operations(lowered, rime_launch))
            assert {"rime.gemm", "rime.row_norm_fwd", "rime.row_norm_bwd", "rime.swiglu"} <= launches, (
                sm, count, launches)
            compiled = lowered.compile()
            _, (_, _, dx_sh, _) = compiled.output_shardings
            assert dx_sh.spec == seq_spec, (sm, count, dx_sh)

    # Non-row column-sharded Explicit weight on a size-1 2D `(sequence, tensor)` mesh must not lose
    # `@tensor` or crash in `_launched`: it falls cleanly to XLA preserving `(None, 'sequence', 'tensor')`.
    mesh_2d = Mesh(np.asarray(generation.compile_only_gpus("sm90", count=1)).reshape(1, 1),
                   ("sequence", "tensor"), axis_types=(AxisType.Explicit, AxisType.Explicit))
    x_2d = jax.ShapeDtypeStruct((2, 128, 64), jnp.bfloat16, sharding=NamedSharding(mesh_2d, seq_spec))
    w_2d = jax.ShapeDtypeStruct((64, 64), jnp.bfloat16,
                                sharding=NamedSharding(mesh_2d, PartitionSpec(None, "tensor")))
    col_layer = Dense(64, use_bias=False, dtype=jnp.bfloat16)
    with jax.set_mesh(mesh_2d), generation.assumed("sm90"):
        col_comp = jax.jit(
            lambda w, x: col_layer.apply({"params": {"kernel": w}}, x)
        ).lower(w_2d, x_2d).compile()
    want_2d = PartitionSpec(None, "sequence", "tensor")
    assert col_comp.output_shardings.spec == want_2d, col_comp.output_shardings
    _assert_explicit_unit_gather_and_secondary_row_kernels()


def _assert_explicit_unit_gather_and_secondary_row_kernels():
    """Verify unit Explicit axes gathered off a 1D feature-sharded RMSNorm and public
    `gated_product('swiglu')` with replicated `gate` and sequence-sharded `up` run on Rime with zero
    full-operand gather and exact Explicit shardings, then verify `memory_blend` row-split cases."""
    from flax import linen as nn
    from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec

    from dew.nn.activations import gated_product
    from dew.nn.kernels.lowered import reached_operations, rime_launch
    from dew.nn.norms import RMSNorm
    from dew.telemetry import hlo, instrumentation

    repl_spec = PartitionSpec()
    mesh_t1 = Mesh(np.asarray(generation.compile_only_gpus("sm90", count=1)), ("tensor",),
                   axis_types=(AxisType.Explicit,))
    t_spec = PartitionSpec("tensor")
    v_spec = jax.ShapeDtypeStruct((64,), jnp.bfloat16, sharding=NamedSharding(mesh_t1, t_spec))
    rmsnorm = RMSNorm(dtype=jnp.bfloat16)
    rms_params = jax.tree.map(
        lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, sharding=NamedSharding(mesh_t1, repl_spec)),
        jax.eval_shape(lambda a: nn.unbox(rmsnorm.init(jax.random.key(2), a)),
                       jax.ShapeDtypeStruct((64,), jnp.bfloat16)),
    )
    with jax.set_mesh(mesh_t1), generation.assumed("sm90"):
        rms_low = jax.jit(
            lambda p, v: jax.value_and_grad(
                lambda pp, vv: jnp.sum(jnp.asarray(rmsnorm.apply(pp, vv), jnp.float32)), argnums=(0, 1)
            )(p, v)
        ).lower(rms_params, v_spec)
        rms_launches = set(reached_operations(rms_low, rime_launch))
        assert {"rime.row_norm_fwd", "rime.row_norm_bwd"} <= rms_launches, rms_launches
        _, (_, dv_sh) = rms_low.compile().output_shardings
        assert dv_sh.spec == t_spec, dv_sh

    seq_spec = PartitionSpec(None, "sequence", None)
    zero_gathers = {"forward": 0.0, "backward": 0.0, "unknown": 0.0}
    for count in (1, 2):
        mesh_s = Mesh(np.asarray(generation.compile_only_gpus("sm90", count=count)), ("sequence",),
                      axis_types=(AxisType.Explicit,))
        gate_s = jax.ShapeDtypeStruct((2, 128, 64), jnp.bfloat16, sharding=NamedSharding(mesh_s, repl_spec))
        up_s = jax.ShapeDtypeStruct((2, 128, 64), jnp.bfloat16, sharding=NamedSharding(mesh_s, seq_spec))

        def sw_fn(gg, uu):
            out = gated_product("swiglu")(gg, uu)
            return jnp.sum(out.astype(jnp.float32)), out

        with jax.set_mesh(mesh_s), generation.assumed("sm90"), generation.chosen(swiglu="rime"):
            sw_low = jax.jit(
                lambda g, u: jax.value_and_grad(sw_fn, argnums=(0, 1), has_aux=True)(g, u)
            ).lower(gate_s, up_s)
            sw_launches = tuple(reached_operations(sw_low, rime_launch))
            assert sw_launches.count("rime.swiglu") >= 2, (count, sw_launches)
            sw_comp = sw_low.compile()
            (sw_mod,) = hlo.compiled_modules(sw_comp)
            assert hlo.scheduled(sw_mod)
            up_gathers = instrumentation.weight_gathers(
                sw_comp, instrumentation.entry_weights(sw_comp, (False, True)))
            assert up_gathers == zero_gathers, (count, up_gathers)
            (_, out_sw_sh), (_, du_sh) = sw_comp.output_shardings
            assert out_sw_sh.spec == seq_spec and du_sh.spec == seq_spec, (count, out_sw_sh, du_sh)

    _assert_explicit_blend_row_splits()
    _assert_explicit_offmesh_packed_causal_conv1d()
    _assert_explicit_batched_dense_general()


def _assert_explicit_blend_row_splits():
    """Verify 1-GPU + 2-GPU `memory_blend` where only `lanes` carries the Explicit split and 2x2 Explicit
    `(data, sequence)` disjoint row splits (`lanes` on `data`, `total` on `sequence`) keep joint row splits
    with zero forward all-gather and exact input cotangent shardings."""
    from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec

    from dew.nn.kernels import norm_swiglu
    from dew.nn.kernels.lowered import reached_operations, rime_launch
    from dew.telemetry import hlo

    repl_spec = PartitionSpec()
    lanes_spec = PartitionSpec(None, None, "sequence", None)

    def blend_fn(ln, mx, rt, tot):
        assert norm_swiglu.blend_kernel("rime", ln, mx, rt, tot) == "rime"
        out = norm_swiglu.memory_blend(ln, mx, rt, tot, lambda l_, m_, r_, t_: l_)
        return jnp.sum(out.astype(jnp.float32)), out

    for count in (1, 2):
        mesh_s = Mesh(np.asarray(generation.compile_only_gpus("sm90", count=count)), ("sequence",),
                      axis_types=(AxisType.Explicit,))
        lanes_s = jax.ShapeDtypeStruct((2, 2, 128, 64), jnp.bfloat16,
                                       sharding=NamedSharding(mesh_s, lanes_spec))
        mix_s = jax.ShapeDtypeStruct((2, 128, 2, 2), jnp.float32, sharding=NamedSharding(mesh_s, repl_spec))
        rate_s = jax.ShapeDtypeStruct((2, 128, 2), jnp.float32, sharding=NamedSharding(mesh_s, repl_spec))
        tot_s = jax.ShapeDtypeStruct((2, 128, 64), jnp.bfloat16, sharding=NamedSharding(mesh_s, repl_spec))
        with jax.set_mesh(mesh_s), generation.assumed("sm90"):
            blend_low = jax.jit(
                lambda ln, mx, rt, tot: jax.value_and_grad(blend_fn, has_aux=True)(ln, mx, rt, tot)
            ).lower(lanes_s, mix_s, rate_s, tot_s)
            blend_launches = set(reached_operations(blend_low, rime_launch))
            assert "rime.mhc_stream_mix" in blend_launches, (count, blend_launches)
            blend_comp = blend_low.compile()
            (blend_mod,) = hlo.compiled_modules(blend_comp)
            assert hlo.scheduled(blend_mod)
            assert not any(op.opcode.startswith("all-gather") for op in hlo.instructions(blend_mod)), count
            (_, out_b_sh), dl_sh = blend_comp.output_shardings
            assert out_b_sh.spec == lanes_spec and dl_sh.spec == lanes_spec, (count, out_b_sh, dl_sh)

    mesh_ds = Mesh(np.asarray(generation.compile_only_gpus("sm90", count=4)).reshape(2, 2),
                   ("data", "sequence"), axis_types=(AxisType.Explicit, AxisType.Explicit))
    ln_d = jax.ShapeDtypeStruct((2, 2, 128, 64), jnp.bfloat16,
                                sharding=NamedSharding(mesh_ds, PartitionSpec(None, "data", None, None)))
    mx_r = jax.ShapeDtypeStruct((2, 128, 2, 2), jnp.float32, sharding=NamedSharding(mesh_ds, repl_spec))
    rt_r = jax.ShapeDtypeStruct((2, 128, 2), jnp.float32, sharding=NamedSharding(mesh_ds, repl_spec))
    tot_s = jax.ShapeDtypeStruct((2, 128, 64), jnp.bfloat16,
                                 sharding=NamedSharding(mesh_ds, PartitionSpec(None, "sequence", None)))
    want_ds = PartitionSpec(None, "data", "sequence", None)
    with jax.set_mesh(mesh_ds), generation.assumed("sm90"):
        fwd_ds = jax.jit(lambda ln, mx, rt, tot: blend_fn(ln, mx, rt, tot)[1]).lower(
            ln_d, mx_r, rt_r, tot_s).compile()
        (fwd_mod,) = hlo.compiled_modules(fwd_ds)
        assert hlo.scheduled(fwd_mod)
        assert not any(op.opcode.startswith("all-gather") for op in hlo.instructions(fwd_mod))
        assert fwd_ds.output_shardings.spec == want_ds, fwd_ds.output_shardings

        fb_low = jax.jit(
            lambda ln, mx, rt, tot: jax.value_and_grad(blend_fn, argnums=(0, 3), has_aux=True)(
                ln, mx, rt, tot)
        ).lower(ln_d, mx_r, rt_r, tot_s)
        assert "rime.mhc_stream_mix" in set(reached_operations(fb_low, rime_launch))
        fb_comp = fb_low.compile()
        (fb_mod,) = hlo.compiled_modules(fb_comp)
        assert hlo.scheduled(fb_mod)
        (_, out_ds_sh), (dln_sh, dtot_sh) = fb_comp.output_shardings
        assert out_ds_sh.spec == want_ds, out_ds_sh
        assert dln_sh.spec == PartitionSpec(None, "data", None, None), dln_sh
        assert dtot_sh.spec == PartitionSpec(None, "sequence", None), dtot_sh


def _assert_explicit_offmesh_packed_causal_conv1d():
    """Public `causal_conv1d(x, taps, segments=...)` on committed Explicit row-sharded operands outside
    `jax.set_mesh` resolves and enters the operand mesh around planning and mapping (zero `RecursionError`),
    with CPU forward+backward parity and `sm90` compiled Rime launches on 1-GPU and 2-GPU Explicit meshes."""
    from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec

    from dew.nn.kernels.lowered import reached_operations, rime_launch
    from dew.nn.linear import causal_conv1d
    from dew.telemetry import hlo

    row_spec = PartitionSpec("data", None, None)
    seg_spec = PartitionSpec("data", None)
    repl_spec = PartitionSpec()

    def conv_step(x_, w_, seg_):
        out = causal_conv1d(x_, w_, segments=seg_)
        return jnp.sum(out.astype(jnp.float32)), out

    # CPU value + gradient parity without an ambient `jax.set_mesh` (2-device Explicit row mesh).
    rng = np.random.default_rng(21115)
    x_cpu = jnp.asarray(rng.standard_normal((2, 16, 32)), jnp.float32)
    w_cpu = jnp.asarray(rng.standard_normal((32, 1, 4)), jnp.float32)
    seg_cpu = jnp.asarray([[0] * 8 + [1] * 8, [0] * 6 + [1] * 10], jnp.int32)
    (_, want_out), want_grads = jax.value_and_grad(conv_step, argnums=(0, 1), has_aux=True)(
        x_cpu, w_cpu, seg_cpu)
    cpu_mesh = Mesh(np.asarray(jax.devices()[:2]), ("data",), axis_types=(AxisType.Explicit,))
    x_sh = jax.device_put(x_cpu, NamedSharding(cpu_mesh, row_spec))
    w_sh = jax.device_put(w_cpu, NamedSharding(cpu_mesh, repl_spec))
    seg_sh = jax.device_put(seg_cpu, NamedSharding(cpu_mesh, seg_spec))
    (_, got_out), got_grads = jax.jit(
        lambda a, b, s: jax.value_and_grad(conv_step, argnums=(0, 1), has_aux=True)(a, b, s)
    )(x_sh, w_sh, seg_sh)
    assert got_out.sharding.spec == row_spec and got_grads[0].sharding.spec == row_spec
    assert_rows_near(got_out.reshape(-1, 32), want_out.reshape(-1, 32), "offmesh_conv_out", scaled=1e-5)
    assert_rows_near(got_grads[0].reshape(-1, 32), want_grads[0].reshape(-1, 32), "offmesh_conv_dx",
                     scaled=1e-5)
    assert_rows_near(got_grads[1].reshape(32, 4), want_grads[1].reshape(32, 4), "offmesh_conv_dw",
                     scaled=1e-5)

    # Compile-only sm90 1-GPU and 2-GPU packed forward + backward without ambient `jax.set_mesh`.
    for count in (1, 2):
        mesh_g = Mesh(np.asarray(generation.compile_only_gpus("sm90", count=count)), ("data",),
                      axis_types=(AxisType.Explicit,))
        x_g = jax.ShapeDtypeStruct((4, 64, 64), jnp.bfloat16, sharding=NamedSharding(mesh_g, row_spec))
        w_g = jax.ShapeDtypeStruct((64, 1, 4), jnp.bfloat16, sharding=NamedSharding(mesh_g, repl_spec))
        s_g = jax.ShapeDtypeStruct((4, 64), jnp.int32, sharding=NamedSharding(mesh_g, seg_spec))
        with generation.assumed("sm90"), generation.chosen(short_conv="rime"):
            low = jax.jit(
                lambda a, b, s: jax.value_and_grad(conv_step, argnums=(0, 1), has_aux=True)(a, b, s)
            ).lower(x_g, w_g, s_g)
            launches = set(reached_operations(low, rime_launch))
            assert {"rime.depthwise_conv1d_fwd", "rime.depthwise_conv1d_bwd"} <= launches, (count, launches)
            comp = low.compile()
            (mod,) = hlo.compiled_modules(comp)
            assert hlo.scheduled(mod)
            assert not any(op.opcode.startswith("all-gather") for op in hlo.instructions(mod)), count
            (_, out_sh), (dx_sh, _) = comp.output_shardings
            assert out_sh.spec == row_spec and dx_sh.spec == row_spec, (count, out_sh, dx_sh)


def _batched_vjp_compile_check(step_fn, k_s, x_s, want_ops: set[str]):
    """Lower and compile `jax.value_and_grad(step_fn)` on `sm90`, verifying Rime launches and zero gathers."""
    from dew.nn.kernels.lowered import reached_operations, rime_launch
    from dew.telemetry import hlo

    low = jax.jit(
        lambda k_, x_: jax.value_and_grad(step_fn, argnums=(0, 1), has_aux=True)(k_, x_)
    ).lower(k_s, x_s)
    launches = set(reached_operations(low, rime_launch))
    assert want_ops <= launches, (want_ops, launches)
    comp = low.compile()
    (mod,) = hlo.compiled_modules(comp)
    assert hlo.scheduled(mod)
    assert not any(op.opcode.startswith("all-gather") for op in hlo.instructions(mod))
    return comp


def _assert_explicit_batched_dense_general():
    """Public `DenseGeneral(axis=-1, batch_dims=(0,), features=(64,))` with bf16 inputs and weights split on
    the same Explicit leading group axis runs per shard on Rime (size-1, 2-GPU grouped, and 4-GPU dense, both
    in-mesh and off-mesh), while genuinely unsupported splits route through the selector (raising
    `KernelRefused` under forced `grouped_matmul='rime'` instead of silently overriding to XLA)."""
    from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec

    from dew.mesh import spec_partitions
    from dew.nn.dense import DenseGeneral

    layer = DenseGeneral(features=(64,), axis=-1, batch_dims=(0,), use_bias=False, dtype=jnp.bfloat16,
                         param_dtype=jnp.bfloat16)
    col_layer = DenseGeneral(features=(128,), axis=-1, batch_dims=(0,), use_bias=False, dtype=jnp.bfloat16,
                             param_dtype=jnp.bfloat16)
    grp_spec = PartitionSpec("data", None, None)

    def run_layer(mod, k_, x_):
        out = jnp.asarray(mod.apply({"params": {"kernel": k_}}, x_))
        return jnp.sum(out.astype(jnp.float32)), out

    step = functools.partial(run_layer, layer)
    col_step = functools.partial(run_layer, col_layer)

    # CPU value + gradient parity on size-1 Explicit mesh.
    rng = np.random.default_rng(21117)
    x_cpu = jnp.asarray(rng.standard_normal((4, 16, 64)) * 0.25, jnp.bfloat16)
    k_cpu = jnp.asarray(rng.standard_normal((4, 64, 64)) * 0.25, jnp.bfloat16)
    (_, want_o), want_g = jax.value_and_grad(step, argnums=(0, 1), has_aux=True)(k_cpu, x_cpu)
    cpu_mesh = Mesh(np.asarray(jax.devices()[:1]), ("data",), axis_types=(AxisType.Explicit,))
    with jax.set_mesh(cpu_mesh):
        (_, got_o), got_g = jax.jit(
            lambda k_, x_: jax.value_and_grad(step, argnums=(0, 1), has_aux=True)(k_, x_)
        )(jax.device_put(k_cpu, NamedSharding(cpu_mesh, grp_spec)),
          jax.device_put(x_cpu, NamedSharding(cpu_mesh, grp_spec)))
    assert got_o.sharding.spec == grp_spec and got_g[0].sharding.spec == grp_spec
    assert_rows_near(got_o.reshape(-1, 64), want_o.reshape(-1, 64), "batched_dg_out", scaled=1e-2)
    assert_rows_near(got_g[0].reshape(-1, 64), want_g[0].reshape(-1, 64), "batched_dg_dk", scaled=2e-2)
    assert_rows_near(got_g[1].reshape(-1, 64), want_g[1].reshape(-1, 64), "batched_dg_dx", scaled=2e-2)

    # Compile-only sm90: size-1 (4 groups), 2-GPU (2 groups), and 4-GPU (1 group -> dense gemm).
    for count, want_op, ambient in ((1, "rime.grouped_gmm", True), (1, "rime.grouped_gmm", False),
                                    (2, "rime.grouped_gmm", True), (4, "rime.gemm", True)):
        mesh_g = Mesh(np.asarray(generation.compile_only_gpus("sm90", count=count)), ("data",),
                      axis_types=(AxisType.Explicit,))
        x_g = jax.ShapeDtypeStruct((4, 64, 64), jnp.bfloat16, sharding=NamedSharding(mesh_g, grp_spec))
        k_g = jax.ShapeDtypeStruct((4, 64, 64), jnp.bfloat16, sharding=NamedSharding(mesh_g, grp_spec))
        ctx = jax.set_mesh(mesh_g) if ambient else contextlib.nullcontext()
        with ctx, generation.assumed("sm90"), generation.chosen(grouped_matmul="rime"), (
                jax.default_matmul_precision("default")):
            comp = _batched_vjp_compile_check(step, k_g, x_g, {want_op, "rime.grouped_tgmm"})
            (_, out_sh), (dk_sh, dx_sh) = comp.output_shardings
            assert out_sh.spec == grp_spec and dk_sh.spec == grp_spec and dx_sh.spec == grp_spec

    # RHS output-column split (`P(None, None, 'tensor')`, 128 -> 64/shard) runs natively on Rime.
    mesh_tp = Mesh(np.asarray(generation.compile_only_gpus("sm90", count=2)), ("tensor",),
                   axis_types=(AxisType.Explicit,))
    col_spec = PartitionSpec(None, None, "tensor")
    x_tp = jax.ShapeDtypeStruct((4, 64, 64), jnp.bfloat16, sharding=NamedSharding(mesh_tp, PartitionSpec()))
    k_tp = jax.ShapeDtypeStruct((4, 64, 128), jnp.bfloat16, sharding=NamedSharding(mesh_tp, col_spec))
    with (jax.set_mesh(mesh_tp), generation.assumed("sm90"), generation.chosen(grouped_matmul="rime"),
          jax.default_matmul_precision("default")):
        col_comp = _batched_vjp_compile_check(col_step, k_tp, x_tp, {"rime.grouped_gmm", "rime.grouped_tgmm"})
        (_, col_out_sh), (col_dk_sh, col_dx_sh) = col_comp.output_shardings
        assert col_out_sh.spec == col_spec and col_dk_sh.spec == col_spec
        assert spec_partitions(col_dx_sh.spec, 3) == (None, None, None), col_dx_sh

    _assert_explicit_batched_dense_general_edge_cases(step, col_step, grp_spec, mesh_tp)


def _assert_explicit_batched_dense_general_edge_cases(step, col_step, grp_spec, mesh_tp):
    """Mixed Explicit+Auto meshes (replicated and Auto-column-placed via `Layout`), `reduced` metadata, and
    populated BF16 `unreduced` cancellation stay admitted on Rime (resolving `unreduced` partials before the
    narrow BF16 store), while genuinely non-local contracted splits route through the selector."""
    from flax import linen as nn
    from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec

    from dew.distributed.placement import Layout
    from dew.mesh import DEFAULT_RULES, spec_partitions
    from dew.nn.dense import DenseGeneral
    from dew.nn.kernels import selection
    from dew.nn.kernels.lowered import reached_operations, rime_launch
    from dew.nn.sharding import boxed, placing

    mesh_mix = Mesh(np.asarray(generation.compile_only_gpus("sm90", count=2)).reshape(1, 2),
                    ("auto1", "data"), axis_types=(AxisType.Auto, AxisType.Explicit))
    mesh_mix2 = Mesh(np.asarray(generation.compile_only_gpus("sm90", count=4)).reshape(2, 2),
                     ("data", "tensor"), axis_types=(AxisType.Explicit, AxisType.Auto))
    mesh_dt = Mesh(np.asarray(generation.compile_only_gpus("sm90", count=4)).reshape(2, 2),
                   ("data", "tensor"), axis_types=(AxisType.Explicit, AxisType.Explicit))
    red_spec = PartitionSpec("data", None, None, reduced={"tensor"})
    unred_spec = PartitionSpec("data", None, None, unreduced={"tensor"})
    for mesh_c, x_sp in ((mesh_mix, grp_spec), (mesh_mix2, grp_spec), (mesh_dt, red_spec),
                         (mesh_dt, unred_spec)):
        x_c = jax.ShapeDtypeStruct((4, 64, 64), jnp.bfloat16, sharding=NamedSharding(mesh_c, x_sp))
        k_c = jax.ShapeDtypeStruct((4, 64, 64), jnp.bfloat16, sharding=NamedSharding(mesh_c, grp_spec))
        with (jax.set_mesh(mesh_c), generation.assumed("sm90"), generation.chosen(grouped_matmul="rime"),
              jax.default_matmul_precision("default")):
            low_c = jax.jit(lambda k_, x_: step(k_, x_)[1]).lower(k_c, x_c)
            assert "rime.grouped_gmm" in set(reached_operations(low_c, rime_launch))
            assert low_c.compile().output_shardings.spec == grp_spec

    # Mixed 2x2 (Explicit 'data', Auto 'tensor') with Auto Layout placing rhs columns on 'tensor'.
    k_mc = jax.ShapeDtypeStruct((4, 64, 128), jnp.bfloat16,
                                sharding=NamedSharding(mesh_mix2, PartitionSpec("data", None, "tensor")))
    x_mc = jax.ShapeDtypeStruct((4, 64, 64), jnp.bfloat16, sharding=NamedSharding(mesh_mix2, grp_spec))
    with (jax.set_mesh(mesh_mix2), nn.logical_axis_rules(DEFAULT_RULES), placing(Layout(min_shard=1)),
          boxed({("params", "kernel"): (None, None, "mlp")}), generation.assumed("sm90"),
          generation.chosen(grouped_matmul="rime"), jax.default_matmul_precision("default")):
        _batched_vjp_compile_check(col_step, k_mc, x_mc, {"rime.grouped_gmm", "rime.grouped_tgmm"})

    # Populated BF16 `unreduced={'tensor'}` cancellation witness on 2 CPU devices under forced Rime
    # (interpreted): partials `[1, 2^-8, 0..]` and `[-1, 0, 0..]` must sum before the BF16 store (`-> 2^-8`).
    mesh_u = Mesh(np.asarray(jax.devices()[:2]).reshape(1, 2), ("data", "tensor"),
                  axis_types=(AxisType.Explicit, AxisType.Explicit))
    u_layer = DenseGeneral(features=(64,), axis=-1, batch_dims=(0,), use_bias=False, dtype=jnp.bfloat16,
                           param_dtype=jnp.bfloat16)
    p0 = jnp.zeros((2, 64, 64), jnp.bfloat16).at[:, :, 0].set(jnp.bfloat16(1.0)).at[:, :, 1].set(
        jnp.bfloat16(2.0**-8))
    p1 = jnp.zeros((2, 64, 64), jnp.bfloat16).at[:, :, 0].set(jnp.bfloat16(-1.0))
    partials = jnp.stack([p0, p1], axis=0)
    k_u = jnp.zeros((2, 64, 64), jnp.bfloat16).at[:, :2, :].set(jnp.bfloat16(1.0))
    p_spec = PartitionSpec("tensor", "data", None, None)

    def run_unreduced(parts_, k_):
        x_u = jax.shard_map(
            lambda t: t[0], in_specs=p_spec, out_specs=unred_spec, axis_names={"tensor", "data"},
            check_vma=False,
        )(parts_)
        return u_layer.apply({"params": {"kernel": k_}}, x_u)

    with (jax.set_mesh(mesh_u), generation.assumed("sm90"),
          generation.chosen(grouped_matmul="rime"), jax.default_matmul_precision("default")):
        got_u = jax.jit(run_unreduced)(
            jax.device_put(partials, NamedSharding(mesh_u, p_spec)),
            jax.device_put(k_u, NamedSharding(mesh_u, grp_spec)),
        )
    assert got_u.sharding.spec == grp_spec
    want_u = jnp.full((2, 64, 64), jnp.bfloat16(2.0**-8), jnp.bfloat16)
    np.testing.assert_array_equal(np.asarray(got_u), np.asarray(want_u))

    # Genuinely non-local contracted-dimension split routes through the selector: forced Rime raises
    # `KernelRefused`, while default falls back cleanly to XLA.
    x_con = jax.ShapeDtypeStruct((4, 64, 64), jnp.bfloat16,
                                 sharding=NamedSharding(mesh_tp, PartitionSpec(None, None, "tensor")))
    k_con = jax.ShapeDtypeStruct((4, 64, 64), jnp.bfloat16,
                                 sharding=NamedSharding(mesh_tp, PartitionSpec(None, "tensor", None)))
    with (jax.set_mesh(mesh_tp), generation.assumed("sm90"), generation.chosen(grouped_matmul="rime"),
          pytest.raises(selection.KernelRefused)):
        jax.jit(lambda k_, x_: step(k_, x_)[1]).lower(k_con, x_con)
    with jax.set_mesh(mesh_tp), generation.assumed("sm90"):
        xla_comp = jax.jit(lambda k_, x_: step(k_, x_)[1]).lower(k_con, x_con).compile()
        assert spec_partitions(xla_comp.output_shardings.spec, 3) == (None, None, None)
