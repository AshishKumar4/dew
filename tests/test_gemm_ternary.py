"""The packed ternary product (`gemm.ternary_weight_product`, `formats.TernaryWeights`): its check-1 site
and the witnesses of its fixed defects (subnormal and extreme scales, split meshes, its pullback's rescue
and higher derivatives, a Dense layer of no depth)."""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import types

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from low_precision_support import decoded_weight_dot
from reference_error import assert_as_exact

from dew.nn.kernels import formats, gemm, generation, grouped_matmul
from dew.nn.kernels.templates.gemm import factored, packed


@pytest.mark.parametrize("devices", [2, 4], ids=["whole groups a device", "groups cut by the devices"])
@pytest.mark.mesh(devices=4)
def test_a_depth_split_ternary_matrix_decodes_on_an_explicit_mesh(devices):
    """A 512-deep ternary matrix whose depth an Explicit 'tensor' axis splits (its words' last axis: two
    devices each a whole 256-deep group, or four each half a group), jitted: its codes are the unsplit
    matrix's, placed by the same depth. Each group's staged order is undone where it lies, as an NVFP4
    matrix's (`formats._unstaged`; row 14097's class, train 1466's review: a gather across the split depth
    had no placement)."""
    from jax.sharding import AxisType, PartitionSpec

    rng = np.random.default_rng(14098)
    weights = formats.TernaryWeights.of(jnp.asarray(rng.standard_normal((512, 64)), jnp.float32))
    expected = np.asarray(weights.unscaled(jnp.float32))
    mesh = jax.make_mesh((devices,), ("tensor",), axis_types=(AxisType.Explicit,),
                         devices=jax.devices()[:devices])
    with jax.set_mesh(mesh):
        deep = PartitionSpec(None, "tensor")
        placed = dataclasses.replace(weights, words=jax.device_put(weights.words, deep))
        codes = jax.jit(lambda each: each.unscaled(jnp.float32))(placed)
    assert jax.typeof(codes).sharding.spec[0] == "tensor"
    np.testing.assert_array_equal(np.asarray(codes), expected)


@pytest.mark.parametrize("quantize", [True, False], ids=["int8 rows", "bf16 rows"])
@pytest.mark.parametrize("columns", [False, True], ids=["one scale", "a scale a column"])
def test_a_ternary_product_at_a_subnormal_scale_keeps_its_values(quantize, columns):
    """Codes of +1 and -1 at a subnormal scale (`2**-127`) times rows of 1 and `2**126`: the products IEEE's
    multiplies give, `+-2**-127` and `+-0.5`, signs and subnormal bits kept, on the XLA route and the
    interpreted Mosaic one, with the activations quantized or not, the scale one or a column's: a process
    that flushes subnormals (XLA's CPU) forms the scale's products among the normals and lowers them once
    (`factored.scaled_exactly`, row 13340)."""
    values = np.zeros((256, 2), np.float32)
    values[0] = (1.0, -1.0)
    scale = np.full((2,) if columns else (), 2.0 ** -127, np.float32)
    weights = formats.TernaryWeights.of(values, scale=scale)
    rows = np.zeros((2, 256), np.float32)
    rows[:, 0] = (1.0, 2.0 ** 126)
    want = np.asarray([[2.0 ** -127, -2.0 ** -127], [0.5, -0.5]], np.float32)
    for interpret in (False, True):
        ctx = generation.chosen(grouped_matmul="mosaic") if interpret else contextlib.nullcontext()
        with ctx:
            got = jax.jit(functools.partial(gemm.ternary_weight_product, quantize_activations=quantize,
                                            out_dtype=jnp.float32, interpret_on_cpu=interpret))(
                jnp.asarray(rows, jnp.bfloat16), weights)
        np.testing.assert_array_equal(np.asarray(got, np.float32).view(np.uint32), want.view(np.uint32),
                                      err_msg=f"interpret={interpret}")


@pytest.mark.parametrize("columns", [False, True], ids=["a-scale-a-matrix", "a-scale-a-column"])
@pytest.mark.parametrize("interpret", [False, True], ids=["xla", "mosaic"])
def test_a_ternary_matrixs_columns_multiply_as_its_products_columns(interpret, columns):
    """A ternary matrix's output columns in spans that cut its tiles (5 to 70 and 130 to 161, 96 columns,
    `TernaryWeights.columns`), its scale one a matrix or one a column, multiplied on the XLA route and the
    interpreted Mosaic one (its narrower matrix padded to whole tiles and trimmed) are those columns of its
    whole product, bit for bit, its rows quantized a token at a time alike, each product's route the one asked
    (row 15047)."""
    spans = ((5, 70), (130, 161))
    rng = np.random.default_rng(15047)
    values = rng.integers(-1, 2, size=(256, 192)).astype(np.float32)
    scale = np.exp2(np.arange(192) % 5 - 2.0).astype(np.float32) if columns else np.float32(0.5)
    weights = formats.TernaryWeights.of(values, scale=scale)
    rows = jnp.asarray(rng.integers(-3, 4, size=(40, 256)), jnp.bfloat16)
    kernel = "mosaic" if interpret else "xla"

    def product(weights):
        ctx = generation.chosen(grouped_matmul="mosaic") if interpret else contextlib.nullcontext()
        with generation.assumed("sm90"), ctx, generation.routes() as routes:
            got = gemm.ternary_weight_product(rows, weights, out_dtype=jnp.float32,
                                              interpret_on_cpu=interpret)
        assert any(route.kernel == kernel for route in routes), (kernel, routes)
        return np.asarray(got)

    kept = weights.columns(spans)
    assert kept.shape == (256, 96)
    whole = product(weights)
    sliced = np.concatenate([whole[:, start:end] for start, end in spans], -1)
    np.testing.assert_array_equal(product(kept).view(np.uint32), sliced.view(np.uint32))


@pytest.mark.parametrize("order", ["the scaling's tangent", "the product's cotangent"])
def test_a_packed_products_derivative_at_a_subnormal_scale_keeps_its_values(order):
    """A packed product's derivative at a subnormal scale (`2**-127`), each value IEEE's multiplies give, on
    a process that flushes subnormal operands (XLA's CPU) too (row 13703; the value's own rule is row
    13340's): the scaling's tangent (`factored.scaled_exactly`) along a product direction of `+-2**126` is
    `+-0.5`, and a ternary product's row cotangent (codes +1 and -1, rows of 1) at output cotangents
    `+-2**126` is `0.5 + 0.5`, where the plain multiply by the scale read 0."""
    if order == "the scaling's tangent":
        product = jnp.ones((2,), jnp.float32)
        scale = jnp.float32(2.0 ** -127)
        direction = jnp.asarray([2.0 ** 126, -(2.0 ** 126)], jnp.float32)
        def tangent(product, scale, direction):
            return jax.jvp(factored.scaled_exactly, (product, scale), (direction, jnp.zeros_like(scale)))[1]

        got = np.asarray(jax.jit(tangent)(product, scale, direction))
        want = np.asarray([0.5, -0.5], np.float32)
    else:
        values = np.zeros((256, 2), np.float32)
        values[0] = (1.0, -1.0)
        weights = formats.TernaryWeights.of(values, scale=np.asarray(2.0 ** -127, np.float32))

        def ternary(rows):
            return gemm.ternary_weight_product(rows, weights, quantize_activations=False,
                                               out_dtype=jnp.float32)

        cotangent = jnp.asarray([[2.0 ** 126, -(2.0 ** 126)]], jnp.float32)
        rows = jnp.ones((1, 256), jnp.bfloat16)
        pulled = jax.jit(lambda x, c: jax.vjp(ternary, x)[1](c)[0])(rows, cotangent)
        got = np.asarray(pulled, np.float32)[0, :2]
        want = np.asarray([1.0, 0.0], np.float32)
    np.testing.assert_array_equal(got.view(np.uint32), want.view(np.uint32))


@pytest.mark.parametrize(("direction", "scale"), [(11184812 / 2 ** 23, 6291455 * 2.0 ** -149),
                                                 (11184808 / 2 ** 23, 6291457 * 2.0 ** -149)],
                         ids=["rounds up to the least normal", "rounds to the largest subnormal"])
def test_a_scalings_tangent_rounds_once_at_the_least_normal(direction, scale):
    """`factored.scaled_exactly`'s tangent along a product direction at a subnormal scale is the exact
    product rounded once, on either side of fp32's least normal (row 13703's review: a product rounded in
    two multiplies met the same value from both sides); its exact product a float64's, rounded by the host."""
    def tangent(product, scale, direction):
        # The scale held (its tangent a symbolic zero), so no term of its adds to, and flushes, a subnormal.
        return jax.jvp(lambda p: factored.scaled_exactly(p, scale), (product,), (direction,))[1]

    got = np.asarray(jax.jit(tangent)(jnp.float32(1), jnp.float32(scale), jnp.float32(direction)))
    want = np.float32(np.float64(direction) * np.float64(scale))
    np.testing.assert_array_equal(got.view(np.uint32), np.asarray(want).view(np.uint32))


def test_a_scalings_tangent_keeps_its_derivative_in_the_scale():
    """The derivative in the scale of `factored.scaled_exactly`'s tangent along a unit product direction, at a
    product of 1 and a normal scale of 2, is 1, the mixed derivative of `product * scale` (row 13703's
    review: a tangent formed from the scale's bits held it constant)."""
    def tangent(scale):
        unit = jnp.float32(1)
        return jax.jvp(factored.scaled_exactly, (unit, scale), (unit, jnp.zeros_like(scale)))[1]

    assert float(jax.grad(tangent)(jnp.float32(2))) == 1.0


@pytest.mark.mesh(devices=2)
def test_a_scalings_tangent_sums_a_device_local_scale_in_a_checked_map():
    """Reverse mode through `factored.scaled_exactly`'s tangent rule in a `shard_map` that checks the axes
    its values vary over, a replicated product and each device its own scale (2 and 3): the product's
    gradient is the devices' scales summed, 5, its cotangent summed over the axis the scale alone varies
    over (row 13703's review: the rule's transpose handed it back varying)."""
    mesh = jax.sharding.Mesh(np.asarray(jax.devices()[:2]), ("data",))
    data, whole = jax.sharding.PartitionSpec("data"), jax.sharding.PartitionSpec()

    def each_device(product, scale):
        return jax.grad(lambda p: jnp.sum(factored.scaled_exactly(p, scale)))(product)

    mapped = jax.jit(jax.shard_map(each_device, mesh=mesh, in_specs=(whole, data), out_specs=whole,
                                   check_vma=True))
    got = mapped(jnp.ones((1,), jnp.float32), jnp.asarray([2.0, 3.0], jnp.float32))
    assert float(got[0]) == 5.0


@pytest.mark.mesh(devices=2)
def test_a_scalings_tangent_places_a_replicated_products_gradient_on_an_explicit_mesh():
    """Reverse mode through `factored.scaled_exactly`'s tangent rule on an Explicit two-device mesh, a
    replicated product and a scale split over the devices (2 and 3): the product's gradient is the scales,
    placed replicated as the product is (row 13703's review: its pullback handed back the scale's split)."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    mesh = jax.make_mesh((2,), ("data",), axis_types=(AxisType.Explicit,), devices=jax.devices()[:2])
    with jax.set_mesh(mesh):
        product = jax.device_put(jnp.ones((2,), jnp.float32), NamedSharding(mesh, PartitionSpec(None)))
        scale = jax.device_put(jnp.asarray([2.0, 3.0], jnp.float32),
                               NamedSharding(mesh, PartitionSpec("data")))
        got = jax.jit(jax.grad(lambda p, s: jnp.sum(factored.scaled_exactly(p, s))))(product, scale)
    assert got.sharding.spec == PartitionSpec(None), got.sharding
    np.testing.assert_array_equal(np.asarray(got), np.asarray([2.0, 3.0], np.float32))


def test_a_scalings_bf16_product_sums_its_broadcast_cotangents_wide():
    """Reverse mode through `factored.scaled_exactly` of a bf16 scalar product over fp32 factors
    `[256, -255.5]` at an output cotangent of ones: the product's cotangent is their fp32 sum 0.5, rounded
    once to bf16, where each broadcast term rounded to bf16 first (256 and -256) summed 0 (train 1362's
    review of row 13703)."""
    def summed(product, factors):
        return jnp.sum(factored.scaled_exactly(product, factors))

    got = jax.jit(jax.grad(summed))(jnp.asarray(1.0, jnp.bfloat16), jnp.asarray([256.0, -255.5], jnp.float32))
    assert got.dtype == jnp.bfloat16 and float(got) == 0.5


_MIDPOINT_SCALE = float(np.asarray(0x0040003F, np.uint32).view(np.float32))
"""A subnormal scale whose product with `129 / 128` lies just under a subnormal midpoint, past which a product
rounded twice (to fp32, then at the subnormal place) rounds up."""

EDGES = {
    "int8 rows past the scale's raise": (True, (2.0 ** 127,) * 4, 2.0 ** -63),
    "bf16 rows to a subnormal": (False, (2.0 ** -65,), 2.0 ** -62),
    "bf16 rows at a subnormal midpoint": (False, (129 / 128,), _MIDPOINT_SCALE),
    "int8 rows at a subnormal midpoint": (True, (129 / 128,), _MIDPOINT_SCALE),
    "an infinite row at a subnormal scale": (False, (np.inf,), 2.0 ** -127),
    "bf16 rows of two binades near the floor": (False, (2.0 ** -120, 129 / 128 * 2.0 ** -126),
                                                (1 + 2.0 ** -23) * 2.0 ** -7),
}


@pytest.mark.parametrize(("quantize", "entries", "scale"), EDGES.values(), ids=EDGES.keys())
def test_a_ternary_product_at_its_ranges_edges_keeps_ieees_value(quantize, entries, scale):
    """+1 codes times a row's entries (each a quantized row's peak, so an int8 code holds it exactly) at a
    scale: the product IEEE's float64 sum and one rounding to fp32 give, on the XLA route and the interpreted
    Mosaic one: an int8 epilogue's order kept finite past a normal scale; a normal scale's subnormal result;
    a product next to a subnormal midpoint rounded once, quantized or not, and one of normal operands near
    the least normal whose exact residual decides it; an infinite row at a subnormal scale infinite
    (`factored.lowered_product`, row 13340)."""
    values = np.zeros((256, 2), np.float32)
    values[:len(entries)] = 1.0
    weights = formats.TernaryWeights.of(values, scale=np.float32(scale))
    rows = np.zeros((1, 256), np.float32)
    rows[0, :len(entries)] = entries
    expected = np.full((1, 2), np.float64(sum(entries)) * np.float64(np.float32(scale))).astype(np.float32)
    for interpret in (False, True):
        ctx = generation.chosen(grouped_matmul="mosaic") if interpret else contextlib.nullcontext()
        with ctx:
            got = jax.jit(functools.partial(gemm.ternary_weight_product, quantize_activations=quantize,
                                            out_dtype=jnp.float32, interpret_on_cpu=interpret))(
                jnp.asarray(rows, jnp.bfloat16), weights)
        np.testing.assert_array_equal(np.asarray(got, np.float32).view(np.uint32),
                                      expected.view(np.uint32), err_msg=f"interpret={interpret}")


def an_int8_rows_finish_rounds_once_below_the_normals():
    """An int8-row ternary product's finish (`factored.int8_epilogue`) at a product of 1, a raised peak of
    `(1 + 2^-23) 2^-87`, a scale of `(1 + 4 2^-23) 2^-8` and a shift of 32: the subnormal result rounded once,
    `0x00400003`, where a multiply rounded before its lowering gave `0x00400002` (row 14172's review). Run by
    tests/test_gpu_gemm.py's cells too, where a GPU's multiply had finished it."""
    from dew.nn.kernels.templates.gemm import factored

    product = jnp.float32(1.0)
    peak = jnp.asarray(np.float32(1 + 2.0 ** -23) * np.float32(2.0 ** -87))
    factor = jnp.asarray(np.float32(1 + 4 * 2.0 ** -23) * np.float32(2.0 ** -8))
    got = jax.jit(factored.int8_epilogue)(product, peak, factor, jnp.int32(32))
    assert np.asarray(got).view(np.uint32) == np.uint32(0x00400003), hex(int(np.asarray(got).view(np.uint32)))


@pytest.mark.parametrize("quantize", [True, False], ids=["int8 rows", "bf16 rows"])
def test_a_subnormal_scale_survives_a_program_traced_for_a_gpu_and_lowered_for_a_cpu(quantize, monkeypatch):
    """A ternary product at a subnormal scale (`2**-127`, a row of one) traced where its scale's module reads
    the context placed on a GPU (`generation.placed_platform`, a CUDA host's) and lowered for a CPU, which
    flushes subnormals:
    it returns `2**-127`, the scale's exact arm (`factored.int8_epilogue`, row 13569), not a multiply the
    traced platform's would flush."""
    values = np.zeros((256, 2), np.float32)
    values[0] = (1.0, -1.0)
    weights = formats.TernaryWeights.of(values, scale=np.float32(2.0 ** -127))
    rows = np.zeros((1, 256), np.float32)
    rows[0, 0] = 1.0
    rows = jnp.asarray(rows, jnp.bfloat16)

    def product(rows):
        return gemm.ternary_weight_product(rows, weights, quantize_activations=quantize,
                                           out_dtype=jnp.float32)

    # The scale's module reads its context placed on a GPU (a CUDA host's trace), every other one the host's.
    from dew.nn.kernels.templates.gemm import factored

    on_gpu = types.SimpleNamespace(**{name: getattr(generation, name) for name in dir(generation)
                                      if not name.startswith("__")})
    on_gpu.placed_platform = lambda: "gpu"
    with monkeypatch.context() as placed:
        placed.setattr(factored, "generation", on_gpu)
        lowered = jax.jit(product).trace(rows).lower(lowering_platforms=("cpu",))
    got = np.asarray(lowered.compile()(rows), np.float32)
    np.testing.assert_array_equal(got.view(np.uint32),
                                  np.asarray([[2.0 ** -127, -2.0 ** -127]], np.float32).view(np.uint32))


def test_ternary_weight_product_holds_check_1_on_both_routes():
    """`gemm.ternary_weight_product` holds check 1 on both the default XLA and the interpreted Mosaic route
    at a per-column scale (row 1464)."""
    def draw(seed):
        rng = np.random.default_rng(1464 + seed)
        x = jnp.asarray(rng.standard_normal((128, 256)) / np.sqrt(256), jnp.bfloat16)
        w = jnp.asarray(rng.standard_normal((256, 64)), jnp.float32)
        scale = jnp.asarray(rng.uniform(0.5, 2.5, size=(64,)), jnp.float32)
        return x, formats.TernaryWeights.of(w, scale=scale)

    for interpret in (False, True):
        def dew_fn(x, weights, *, interpret=interpret):
            ctx = generation.chosen(grouped_matmul="mosaic") if interpret else contextlib.nullcontext()
            with ctx:
                return gemm.ternary_weight_product(x, weights, quantize_activations=False,
                                                   out_dtype=jnp.float32, interpret_on_cpu=interpret)

        assert_as_exact(jax.jit(dew_fn), jax.jit(decoded_weight_dot), draw,
                        f"ternary_weight interp={interpret}",
                        seeds=8, truth_fn=functools.partial(decoded_weight_dot, dtype=jnp.float64))


@pytest.mark.parametrize("cotangent_placed", [True, False], ids=["cotangent placed as the output",
                                                                 "unplaced cotangent"])
@pytest.mark.parametrize("in_context", [True, False], ids=["under its mesh", "outside its mesh's context"])
@pytest.mark.mesh(devices=2)
def test_a_column_split_ternary_pullback_over_an_odd_half_width_runs_on_an_explicit_mesh(in_context,
                                                                                         cotangent_placed):
    """A ternary product 6146 columns wide (3073 a device) whose per-column scale an Explicit axis of two
    devices splits by those columns, its cotangent placed as its output is or unplaced, jitted under its
    mesh or outside
    its context (the placed arguments' types carrying it): its rows' gradient is the unsplit one's, exactly
    over small integers, the exact rescue (traced in every pullback) cutting its column chunks whole on each
    device for every operand it cuts and its sums placed on that mesh, its rows whole (train 1426's review:
    a chunk of 3073 columns was unplaceable, sized by the cotangent alone; its sums meshless beside the
    columns' split)."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    rng = np.random.default_rng(14261)
    values = rng.integers(-1, 2, (256, 6146)).astype(np.float32)
    scale = np.exp2(rng.integers(-2, 3, (6146,))).astype(np.float32)
    weights = formats.TernaryWeights.of(values * scale, scale=scale)
    rows = rng.integers(-3, 4, (8, 256)).astype(np.float32)
    cotangent = rng.integers(-3, 4, (8, 6146)).astype(np.float32)

    def pulled(rows, weights, cotangent, placed=False):
        out, pull = jax.vjp(lambda rows: gemm.ternary_weight_product(
            rows, weights, quantize_activations=False, out_dtype=jnp.float32), rows)
        return pull(jax.sharding.reshard(cotangent, jax.typeof(out).sharding) if placed else cotangent)[0]

    plain = pulled(jnp.asarray(rows), weights, jnp.asarray(cotangent))
    mesh = jax.make_mesh((2,), ("tensor",), axis_types=(AxisType.Explicit,), devices=jax.devices()[:2])
    placed = dataclasses.replace(weights, scale=jax.device_put(
        jnp.asarray(weights.scale), NamedSharding(mesh, PartitionSpec("tensor"))))
    held = jax.device_put(cotangent, NamedSharding(mesh, PartitionSpec())) if cotangent_placed else cotangent
    with jax.set_mesh(mesh) if in_context else contextlib.nullcontext():
        grad = jax.jit(functools.partial(pulled, placed=cotangent_placed))(
            jax.device_put(rows, NamedSharding(mesh, PartitionSpec())), placed, held)
    np.testing.assert_array_equal(np.asarray(grad), np.asarray(plain))


@pytest.mark.parametrize("cotangent_placed", [True, False], ids=["cotangent placed as the product",
                                                                 "unplaced cotangent"])
@pytest.mark.mesh(devices=2)
def test_an_eager_ternary_pullback_of_explicitly_split_rows_runs_outside_its_mesh(cotangent_placed):
    """A ternary product of rows an Explicit axis splits by their rows, pulled back eagerly (no `jit`)
    outside its mesh's context, the cotangent placed as the product is or unplaced: the rows' gradient is
    the unsplit one's, exactly over small integers, the pullback's seed made on the rows' own devices
    (train 1426's review: an eager allocation at an abstract mesh had no devices)."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    rng = np.random.default_rng(14264)
    values = rng.integers(-1, 2, (256, 64)).astype(np.float32)
    weights = formats.TernaryWeights.of(values, scale=jnp.float32(1.0))
    rows = rng.integers(-3, 4, (16, 256)).astype(np.float32)
    cotangent = rng.integers(-3, 4, (16, 64)).astype(np.float32)

    def product(rows):
        return gemm.ternary_weight_product(rows, weights, quantize_activations=False, out_dtype=jnp.float32)

    plain = jax.vjp(product, jnp.asarray(rows))[1](jnp.asarray(cotangent))[0]
    mesh = jax.make_mesh((2,), ("data",), axis_types=(AxisType.Explicit,), devices=jax.devices()[:2])
    split = NamedSharding(mesh, PartitionSpec("data"))
    out, pull = jax.vjp(product, jax.device_put(rows, split))
    (grad,) = pull(jax.device_put(cotangent, out.sharding) if cotangent_placed else jnp.asarray(cotangent))
    np.testing.assert_array_equal(np.asarray(grad), np.asarray(plain))


@pytest.mark.parametrize("in_context", [True, False], ids=["under its mesh", "outside its context"])
@pytest.mark.parametrize("shape", [(1, 64), (8, 1, 64), (64,), ()], ids=["rank-changing", "widened",
                                                                       "trailing", "scalar"])
@pytest.mark.mesh(devices=2)
def test_a_broadcasts_transpose_sums_a_split_cotangent_keeping_its_placement(shape, in_context):
    """`sharding.unbroadcast` of a `[8, 16, 64]` cotangent an Explicit axis splits by its leading rows, back
    to an operand's `shape` broadcast to it (a rank-changing `[1, 64]` under a batch axis, a widened `[8, 1,
    64]`, a trailing `[64]`, a scalar), jitted under its mesh or outside its context: the sum JAX's own
    broadcast pullback gives of the plain cotangent, exactly over small integers, its placement the split
    cotangent's sum's where its rows remain (train 1437's review: a pullback traced from plain zeros refused
    the split cotangent)."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    from dew.nn import sharding

    rng = np.random.default_rng(14373)
    cotangent = rng.integers(-3, 4, (8, 16, 64)).astype(np.float32)
    _, pull = jax.vjp(lambda wide: jnp.broadcast_to(wide, cotangent.shape), jnp.zeros(shape, jnp.float32))
    (plain,) = pull(jnp.asarray(cotangent))
    mesh = jax.make_mesh((2,), ("data",), axis_types=(AxisType.Explicit,), devices=jax.devices()[:2])
    split = jax.device_put(cotangent, NamedSharding(mesh, PartitionSpec("data")))
    with jax.set_mesh(mesh) if in_context else contextlib.nullcontext():
        summed = jax.jit(lambda each: sharding.unbroadcast(each, shape))(split)
    assert summed.shape == shape
    np.testing.assert_array_equal(np.asarray(summed), np.asarray(plain))
    if len(shape) == 3:
        assert summed.sharding.spec[0] == "data", summed.sharding


@pytest.mark.mesh(devices=2)
def test_an_expert_split_ternary_banks_column_scales_run_on_an_explicit_mesh():
    """A grouped ternary product of two experts whose per-group column scales (`[2, 1, 128]`) an Explicit
    'expert' axis splits, over replicated rows one an expert, jitted under its mesh: its product is the
    unsplit one's, exactly over small integers, each row reading its group's scales by the one placed
    group-to-row mapping (`templates.axes.at_rows`; train 1426's review: a repeat along the split axis)."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    rng = np.random.default_rng(14262)
    values = rng.integers(-1, 2, (2, 256, 128)).astype(np.float32)
    scale = np.exp2(rng.integers(-2, 3, (2, 1, 128))).astype(np.float32)
    bank = formats.TernaryWeights.of(values * scale, scale=scale)
    rows = rng.integers(-3, 4, (2, 256)).astype(np.float32)
    sizes = jnp.asarray([1, 1], jnp.int32)

    def product(rows, bank):
        return gemm.ternary_weight_product(rows, bank, sizes, quantize_activations=False,
                                           out_dtype=jnp.float32)

    plain = product(jnp.asarray(rows), bank)
    mesh = jax.make_mesh((2,), ("expert",), axis_types=(AxisType.Explicit,), devices=jax.devices()[:2])
    with jax.set_mesh(mesh):
        placed = dataclasses.replace(bank, scale=jax.device_put(
            jnp.asarray(bank.scale), NamedSharding(mesh, PartitionSpec("expert"))))
        got = jax.jit(product)(jax.device_put(rows, NamedSharding(mesh, PartitionSpec())), placed)
    np.testing.assert_array_equal(np.asarray(got), np.asarray(plain))
    np.testing.assert_array_equal(np.asarray(plain, np.float64),
                                  np.stack([rows[e].astype(np.float64) @ (values[e] * scale[e])
                                            for e in range(2)]))


@pytest.mark.mesh(devices=2)
def test_a_named_ternary_launch_takes_whole_rows_and_words_beside_a_split_scale():
    """A ternary product named Mosaic's (interpreted on this CPU) whose rows and codes are whole on two
    devices and whose per-column scale alone an Explicit axis splits, jitted outside the mesh's context: its
    launch reads the rows and the words (the scale multiplies its product after it, `factored`), so it
    runs, each column its codes' product times its scale (train 1407's review: its admission read the
    scale and refused the named launch)."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    mesh = jax.make_mesh((2,), ("data",), axis_types=(AxisType.Explicit,), devices=jax.devices()[:2])
    rng = np.random.default_rng(14071)
    values = rng.integers(-1, 2, (256, 64)).astype(np.float32)
    scale = np.exp2(rng.integers(-4, 4, (64,))).astype(np.float32)
    # Its codes the values (`of` rounds the weights over their columns' scales).
    weights = formats.TernaryWeights.of(values * scale, scale=scale)
    rows = rng.integers(-3, 4, (8, 256)).astype(np.float32)
    whole = NamedSharding(mesh, PartitionSpec())
    placed = dataclasses.replace(weights, words=jax.device_put(weights.words, whole),
                                 scale=jax.device_put(jnp.asarray(weights.scale),
                                                      NamedSharding(mesh, PartitionSpec("data"))))
    product = jax.jit(functools.partial(gemm.ternary_weight_product, quantize_activations=False,
                                        out_dtype=jnp.float32, interpret_on_cpu=True))
    with generation.chosen(grouped_matmul="mosaic"):
        got = product(jax.device_put(jnp.asarray(rows, jnp.bfloat16), whole), placed)
    want = rows.astype(np.float64) @ (values.astype(np.float64) * scale)
    np.testing.assert_array_equal(np.asarray(got, np.float64), want)


def _rows_pullback(codes: jax.Array, cotangent: jax.Array, scale: jax.Array) -> jax.Array:
    """The rows' pullback at sixteen zero rows of a ternary product of `codes` at `scale` (unquantized
    rows), along the output's `cotangent`."""
    weights = dataclasses.replace(formats.TernaryWeights.of(codes, scale=jnp.float32(1.0)), scale=scale)
    _, pull = jax.vjp(lambda x: gemm.ternary_weight_product(x, weights, quantize_activations=False,
                                                            out_dtype=jnp.float32),
                      jnp.zeros((16, 256), jnp.float32))
    return pull(cotangent)[0]


def test_a_packed_pullbacks_cotangent_and_scale_terms_meet_in_one_exact_sum():
    """A ternary row's pullback (+1 codes in five columns at a scale of 0.5, cotangents 2^126 in four and 0)
    differentiated along a cotangent direction of 2^127 in four and 2 and a scale direction of -1: its two
    terms, each past fp32's largest alone (2^128 and -2^128), meet in one exact sum, 1 (train 1409's
    review: each term pulled back alone, inf - inf, read NaN)."""
    codes = jnp.zeros((256, 64), jnp.float32).at[0, :5].set(1.0)
    cotangent = jnp.zeros((16, 64), jnp.float32).at[0, :4].set(2.0 ** 126)
    direction = jnp.zeros((16, 64), jnp.float32).at[0, :4].set(2.0 ** 127).at[0, 4].set(2.0)

    def pullback(cotangent, scale):
        return _rows_pullback(codes, cotangent, scale)

    _, moved = jax.jvp(pullback, (cotangent, jnp.float32(0.5)), (direction, jnp.float32(-1.0)))
    want = np.zeros((16, 256), np.float32)
    want[0, 0] = 1.0
    np.testing.assert_array_equal(np.asarray(moved), want)


def test_a_packed_pullbacks_mixed_second_derivative_reaches_its_rescue_declared():
    """A ternary +1 at a scale of 2^-110: the rows' pullback differentiated along a unit cotangent direction
    reads 2^-110 there, a product below what the plain transpose holds, so its exact transpose; that
    derivative differentiated along a unit scale direction is 1, each order's derivative declared, not the
    exact transpose's integer slices differentiated (train 1409's review: 0)."""
    codes = jnp.zeros((256, 64), jnp.float32).at[0, 0].set(1.0)
    unit = jnp.zeros((16, 64), jnp.float32).at[0, 0].set(1.0)

    def pullback(cotangent, scale):
        return _rows_pullback(codes, cotangent, scale)

    def along_cotangent(scale):
        return jax.jvp(lambda cotangent: pullback(cotangent, scale), (jnp.zeros_like(unit),), (unit,))[1]

    first = along_cotangent(jnp.float32(2.0 ** -110))
    _, second = jax.jvp(along_cotangent, (jnp.float32(2.0 ** -110),), (jnp.float32(1.0),))
    assert float(first[0, 0]) == 2.0 ** -110 and float(second[0, 0]) == 1.0


def test_a_packed_pullbacks_joint_higher_derivative_meets_in_one_exact_sum():
    """The ternary row's pullback (+1 codes in five columns at a scale of 0.5) differentiated along its
    cotangent at zero, a function of that direction and the scale, differentiated once more moving both:
    at a direction of 2^126 in four columns, along 2^127 in four and 2 and a scale direction of -1, its two
    terms, each past fp32's largest alone, meet in one exact sum, 1 (train 1409's review: the map's moving
    and residual terms rounded apart, inf - inf, read NaN)."""
    codes = jnp.zeros((256, 64), jnp.float32).at[0, :5].set(1.0)
    at = jnp.zeros((16, 64), jnp.float32).at[0, :4].set(2.0 ** 126)
    along = jnp.zeros((16, 64), jnp.float32).at[0, :4].set(2.0 ** 127).at[0, 4].set(2.0)

    def moved(direction, scale):
        return jax.jvp(lambda cotangent: _rows_pullback(codes, cotangent, scale),
                       (jnp.zeros_like(direction),), (direction,))[1]

    _, joint = jax.jvp(moved, (at, jnp.float32(0.5)), (along, jnp.float32(-1.0)))
    want = np.zeros((16, 256), np.float32)
    want[0, 0] = 1.0
    np.testing.assert_array_equal(np.asarray(joint), want)


@pytest.mark.parametrize("grouped", [False, True], ids=["dense", "grouped"])
@pytest.mark.parametrize("mesh_kind", ["explicit", "explicit outside its context", "checked map"])
@pytest.mark.mesh(devices=2)
def test_reverse_mode_over_a_packed_pullback_takes_its_scales_gradient_placed_as_it(mesh_kind, grouped):
    """Reverse mode over a ternary rows' pullback in its scale (the gradient of the pulled-back rows' sum),
    its rows and their cotangent split over two devices (an Explicit axis's placement, or a checked
    `shard_map`'s varying rows), its scale every device's (one, or a bank's one a group, `[2, 1, 1]`, read
    at each row): the scale's gradient is the unsplit one's, typed and placed as the scale (train 1409's
    review: the transpose's adjoint kept the rows' variation and placement, which JAX refused for the
    replicated scale)."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    rng = np.random.default_rng(14093)
    shape = (2, 256, 64) if grouped else (256, 64)
    codes = jnp.asarray(rng.integers(-1, 2, shape), jnp.float32)
    cotangent = jnp.asarray(rng.integers(-3, 4, (16, 64)), jnp.float32)
    scale = jnp.full((2, 1, 1) if grouped else (), 0.5, jnp.float32)
    sizes = jnp.asarray([8, 8], jnp.int32) if grouped else None

    def summed(rows, cotangent, scale, sizes):
        weights = dataclasses.replace(formats.TernaryWeights.of(codes, scale=jnp.ones_like(scale)),
                                      scale=scale)
        _, pull = jax.vjp(lambda x: gemm.ternary_weight_product(x, weights, sizes, quantize_activations=False,
                                                                out_dtype=jnp.float32), rows)
        return jnp.sum(pull(cotangent)[0])

    rows = jnp.zeros((16, 256), jnp.float32)
    plain = jax.grad(summed, argnums=2)(rows, cotangent, scale, sizes)
    axis_type = AxisType.Explicit if mesh_kind.startswith("explicit") else AxisType.Auto
    mesh = jax.make_mesh((2,), ("data",), axis_types=(axis_type,), devices=jax.devices()[:2])
    if mesh_kind.startswith("explicit"):
        # Jitted under its mesh's context, or outside it, the placed arguments' types carrying it alone (row
        # 13986: the exact rescue's sums placed as their products are).
        split = NamedSharding(mesh, PartitionSpec("data"))
        context = jax.set_mesh(mesh) if mesh_kind == "explicit" else contextlib.nullcontext()
        with context:
            grad = jax.jit(jax.grad(summed, argnums=2))(jax.device_put(rows, split),
                                                        jax.device_put(cotangent, split), scale, sizes)
    else:
        # Each device's rows' sum differentiated in the scale every device holds: its gradient summed over
        # the devices, as the scale's own transpose sums it; a bank's each device's own groups' sizes (its
        # eight rows the first expert's, then the second's).
        local = jnp.asarray([[8, 0], [0, 8]], jnp.int32) if grouped else jnp.zeros((2, 0), jnp.int32)

        def each_device(rows, cotangent, scale, local):
            return jax.grad(summed, argnums=2)(rows, cotangent, scale, local[0] if grouped else None)

        specs = (PartitionSpec("data"), PartitionSpec("data"), PartitionSpec(), PartitionSpec("data"))
        grad = jax.jit(jax.shard_map(each_device, mesh=mesh, in_specs=specs, out_specs=PartitionSpec(),
                                     check_vma=True))(rows, cotangent, scale, local)
    np.testing.assert_array_equal(np.asarray(grad), np.asarray(plain))


def test_a_packed_products_rescue_keeps_a_subnormal_remainder():
    """Codes +1, -1 and +1 at a scale of 4 under cotangents 2**126, 2**126 and 2**-149: the first two
    cancel past fp32's largest and the remainder, 2**-147, is subnormal; the rescue rounds it in integers,
    so a process whose float32 arithmetic flushes subnormals still returns it (rows 1464, 12403)."""
    codes = jnp.zeros((256, 64), jnp.float32).at[0, 0].set(1.0).at[0, 1].set(-1.0).at[0, 2].set(1.0)
    weights = dataclasses.replace(formats.TernaryWeights.of(codes, scale=jnp.float32(1.0)),
                                  scale=jnp.float32(4.0))
    _, pull = jax.vjp(lambda x: gemm.ternary_weight_product(x, weights, quantize_activations=False,
                                                            out_dtype=jnp.float32),
                      jnp.zeros((16, 256), jnp.float32))
    cotangent = jnp.zeros((16, 64), jnp.float32).at[0, :3].set(
        jnp.asarray([2.0 ** 126, 2.0 ** 126, 2.0 ** -149], jnp.float32))
    (d_rows,) = pull(cotangent)
    want = np.zeros((16, 256), np.float32)
    want[0, 0] = np.float32(2.0 ** -147)
    np.testing.assert_array_equal(np.asarray(d_rows).view(np.uint32), want.view(np.uint32))


@pytest.mark.mesh(devices=2)
def test_a_packed_products_rescue_is_exact_within_a_row_and_across_replicas():
    """A ternary product's rescue sums its products exactly before one rounding (rows 12392, 12403): within
    one row, codes +1, -1, +1 under cotangents 2**39, 2**39, 2**-1 at a scale of 2**126 leave 2**125 of
    2**165 - 2**165 + 2**125; across two replicas of a checked `shard_map` (the rows and codes +1, -1 every
    device's, each its own scale and cotangent), 2**126 under 4, 4 beside 2**100 under 1, 0 leaves 2**100,
    and 2**126 under 4, 2**-26 beside 2**100 under -2**28, 0 leaves -2**100."""
    rows = jnp.zeros((16, 256), jnp.float32).at[0, 0].set(1.0)
    three = jnp.zeros((256, 32), jnp.float32).at[0, :3].set(jnp.asarray([1.0, -1.0, 1.0]))
    within = dataclasses.replace(formats.TernaryWeights.of(three, scale=jnp.float32(1.0)),
                                 scale=jnp.float32(2.0 ** 126))
    product = functools.partial(gemm.ternary_weight_product, weights=within, quantize_activations=False,
                                out_dtype=jnp.float32)
    cotangent = jnp.zeros((16, 32), jnp.float32).at[0, :3].set(jnp.asarray([2.0 ** 39, 2.0 ** 39, 0.5]))
    (d_rows,) = jax.vjp(product, rows)[1](cotangent)
    want = np.zeros((16, 256), np.float32)
    want[0, 0] = 2.0 ** 125
    np.testing.assert_array_equal(np.asarray(d_rows), want)

    codes = jnp.zeros((256, 32), jnp.float32).at[0, 0].set(1.0).at[0, 1].set(-1.0)
    weights = formats.TernaryWeights.of(codes, scale=jnp.float32(1.0))
    mesh = jax.sharding.Mesh(np.asarray(jax.devices()[:2]), ("data",))
    data, whole = jax.sharding.PartitionSpec("data"), jax.sharding.PartitionSpec()

    def each_device(x, scale, dy):
        scaled = dataclasses.replace(weights, scale=scale[0])
        replica = functools.partial(gemm.ternary_weight_product, weights=scaled, quantize_activations=False,
                                    out_dtype=jnp.float32)
        return jax.vjp(replica, x)[1](dy)[0]

    mapped = jax.jit(jax.shard_map(each_device, mesh=mesh, in_specs=(whole, data, data), out_specs=whole,
                                   check_vma=True))
    scales = jnp.asarray([2.0 ** 126, 2.0 ** 100], jnp.float32)
    for first, second, expected in (((4.0, 4.0), (1.0, 0.0), 2.0 ** 100),
                                    ((4.0, 2.0 ** -26), (-(2.0 ** 28), 0.0), -(2.0 ** 100))):
        dy = jnp.zeros((32, 32), jnp.float32).at[0, :2].set(jnp.asarray(first)).at[16, :2].set(
            jnp.asarray(second))
        want = np.zeros((16, 256), np.float32)
        want[0, 0] = expected
        np.testing.assert_array_equal(np.asarray(mapped(rows, scales, dy)), want)


def test_a_dense_layer_of_no_depth_serves_its_packed_ternary_kernel():
    """A Dense layer over inputs of no width and a packed ternary kernel of no depth (`[0, 64]`) is its
    bias: the empty contraction's zeros (row 1464's review: its rows inferred from no width failed)."""
    from dew.nn.dense import QUANTIZATION, Dense

    weights = formats.TernaryWeights.of(jnp.zeros((0, 64), jnp.float32))
    bias = jnp.arange(64, dtype=jnp.float32)
    out = Dense(64, dtype=jnp.float32).apply({QUANTIZATION: {"kernel": weights}, "params": {"bias": bias}},
                                             jnp.zeros((2, 3, 0), jnp.float32))
    np.testing.assert_array_equal(np.asarray(out), np.broadcast_to(np.asarray(bias), (2, 3, 64)))
