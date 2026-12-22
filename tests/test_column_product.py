"""A layer's output columns read apart (`dew.nn.dense.column_product`, row 15047), what a packed group's
member reads of its own input (`dew.nn.joined.members_apart`): over a packed matrix (an NVFP4, ternary or
bfloat16 window kernel) and under a low-precision recipe whose blocks hold the columns, those columns of the
layer's whole call, bit for bit, forward and backward, its compiled program narrower; and served under a
post-training quantization, its stored kernel's columns with their scales. A recipe whose blocks a span cuts,
and a quantized-training rule, leave the call whole."""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import linen as nn
from low_precision_support import nvfp4
from model_support import compiled_init

from dew.nn.dense import NVFP4_AMAX, NVFP4_HISTORY, Dense, column_product
from dew.nn.kernels.formats import Bf16Window, TernaryWeights
from dew.nn.kernels.generation import run_precision
from dew.nn.numerics import DTYPE_PRESETS, LowPrecision, Numerics, projection_role
from dew.quantization import QUANTIZATION, Quantization, quantize_for_serving
from dew.telemetry.instrumentation import hlo_flops

SPANS = ((5, 70), (130, 161))
"""Columns read apart: spans cutting the packed formats' 64-column tiles, 96 columns in all."""
WHOLE_TILES = ((0, 64), (128, 192))
"""Columns of whole 64-column tiles, which a window's launch takes (`window.takes_width`)."""


def _columns(whole: np.ndarray, spans) -> np.ndarray:
    return np.concatenate([whole[..., start:end] for start, end in spans], axis=-1)


def _packed(form: str):
    """A 192-column packed kernel of `form`, its depth, and the dtype its layer computes in."""
    rng = np.random.default_rng(15047)
    if form.startswith("nvfp4"):
        matrix, _ = nvfp4(41, 512, 192, scale=0.25)
        if form == "nvfp4 a scale a column":
            scale = jnp.exp2(jnp.arange(192) % 7 - 3.0).astype(jnp.float32)
            matrix = dataclasses.replace(matrix, scale=scale)
        return matrix, 512, jnp.float32
    if form == "ternary":
        values = rng.integers(-1, 2, size=(256, 192)).astype(np.float32)
        return TernaryWeights.of(values, scale=np.exp2(np.arange(192) % 5 - 2.0).astype(np.float32)), 256, \
            jnp.float32
    weights = np.asarray(rng.integers(-8, 9, size=(256, 192)), jnp.bfloat16)
    # A bfloat16 layer multiplies its window as one (`_windowed`); a float32 one decodes it as its kernel.
    return Bf16Window.of(weights), 256, jnp.bfloat16 if form == "window" else jnp.float32


@pytest.mark.parametrize(("form", "spans"), [
    ("nvfp4", SPANS), ("nvfp4 a scale a column", SPANS), ("ternary", SPANS), ("window", WHOLE_TILES),
    ("window decoded", SPANS)])
def test_a_packed_layers_columns_read_apart_are_its_calls_columns(form, spans):
    """A Dense over a packed kernel (`packed_matrix`) reads its output columns (`SPANS`, cutting the tiles;
    a window its layer multiplies, `WHOLE_TILES`, its launch's) by its own packed product of those columns'
    codes and scales (`columns`), its bias's columns added as its call adds them, or a window its layer
    decodes by the decode's: those columns of its whole call, bit for bit (small integer rows: every sum
    exact), its compiled program narrower. A window's columns of no whole launch tile keep its whole call
    (`window.takes_width`), so its route is one."""
    matrix, depth, dtype = _packed(form)
    layer = Dense(192, dtype=dtype)
    bias = jnp.asarray(np.exp2(np.arange(192) % 4 - 1.0), dtype)
    variables = {"params": {"bias": bias}, QUANTIZATION: {"kernel": matrix}}
    rows = jnp.asarray(np.random.default_rng(15048).integers(-3, 4, size=(24, depth)), dtype)

    def kept(variables, rows, spans=spans):
        return layer.apply(variables, rows, method=lambda module, rows: column_product(module, rows, spans))

    if form == "window":
        assert kept(variables, rows, SPANS) is None
    whole, apart = (jax.jit(fn) for fn in (layer.apply, kept))
    got = np.asarray(apart(variables, rows), np.float32)
    want = _columns(np.asarray(whole(variables, rows), np.float32), spans)
    np.testing.assert_array_equal(got.view(np.uint32), want.view(np.uint32))
    counted = [hlo_flops(fn.lower(variables, rows).compile()).hardware for fn in (apart, whole)]
    assert counted[0] < counted[1], counted


ON_BLOCKS = ((0, 128), (256, 384))
"""Spans on every recipe's blocks along the width: 128-column weight blocks, 32 and 16 cotangent blocks."""


def _recipe_call(recipe: str, scaling: str = "current"):
    """A 384-column bfloat16 Dense over a 128-deep kernel of small integers, its largest in a column no read
    keeps, its numerics `recipe`'s (its tensor `scaling`), one-hot rows and a one-hot cotangent of each
    column read: every output and every gradient entry one product, so each is its arithmetic's alone,
    whatever the order of its sums."""
    numerics = Numerics(DTYPE_PRESETS["bf16-mixed"], low_precision=LowPrecision(recipe=recipe,
                                                                                tensor_scaling=scaling))
    layer = Dense(384, dtype=jnp.bfloat16, use_bias=False)
    rows = jnp.asarray(np.eye(128, dtype=np.float32), jnp.bfloat16)
    with run_precision(numerics), projection_role("mixer"):
        variables = layer.init(jax.random.key(0), rows)
    kernel = np.random.default_rng(15049).integers(-3, 4, size=(128, 384)).astype(np.float32)
    # Its largest weight in the columns no read keeps (`ON_BLOCKS` leaves 128 to 256): NVFP4's columns read
    # apart quantize at the whole kernel's scale only where they take its largest from there.
    kernel[0, 200] = 11.0
    # Its parameters and its histories, no record its init sowed.
    variables = {**{name: held for name, held in variables.items() if name != NVFP4_AMAX},
                 "params": {"kernel": jnp.asarray(kernel)}}
    return numerics, layer, variables, rows


@pytest.mark.parametrize("recipe", ["blockwise_fp8", "mxfp8", "nvfp4"])
def test_a_recipes_columns_read_apart_on_its_blocks_are_its_calls_columns_forward_and_back(recipe):
    """A Dense its run's low-precision recipe takes reads its output columns on the recipe's blocks
    (`ON_BLOCKS`, `projections.recipe_keeps`) by the recipe's product of those columns, quantized as the whole
    kernel quantizes them (NVFP4's weight tensor scale the whole kernel's, `kept_columns`): those columns of
    its whole call, and the rows' and the kernel's gradients under their cotangent the whole call's under the
    same cotangent there and none elsewhere, bit for bit; its compiled program narrower. Spans that cut the
    blocks leave the call whole (None: its caller takes the whole call)."""
    numerics, layer, variables, rows = _recipe_call(recipe)
    width = sum(end - start for start, end in ON_BLOCKS)
    cotangent = jnp.asarray(np.eye(128, width, dtype=np.float32), jnp.bfloat16)

    def kept(variables, rows, spans=ON_BLOCKS):
        return layer.apply(variables, rows, method=lambda module, rows: column_product(module, rows, spans))

    def whole(variables, rows):
        return jnp.concatenate([layer.apply(variables, rows)[:, start:end] for start, end in ON_BLOCKS], -1)

    with run_precision(numerics), projection_role("mixer"):
        assert kept(variables, rows, ((5, 133), (256, 384))) is None
        found = []
        for fn in (kept, whole):
            out, pull = jax.vjp(fn, variables, rows)
            found.append((out, *pull(cotangent)))
        counted = [hlo_flops(jax.jit(fn).lower(variables, rows).compile()).hardware for fn in (kept, whole)]
    for apart, held in zip(jax.tree.leaves(found[0]), jax.tree.leaves(found[1]), strict=True):
        np.testing.assert_array_equal(np.asarray(apart, np.float32).view(np.uint32),
                                      np.asarray(held, np.float32).view(np.uint32))
    assert counted[0] < counted[1], counted


def test_a_delayed_nvfp4_layers_columns_read_apart_record_its_rows_once_at_its_historys_scale():
    """Under delayed-scaling NVFP4, a Dense's columns read apart on the recipe's blocks quantize its rows at
    its amax history's scale and record this call's rows' largest magnitude once, as its whole call does: its
    columns the whole call's, bit for bit, one record each."""
    numerics, layer, variables, rows = _recipe_call("nvfp4", "delayed")
    assert NVFP4_HISTORY in variables
    # A history of a step before: the rows' scale its, not the rows' own.
    variables = {**variables, NVFP4_HISTORY: jax.tree.map(lambda held: held.at[0].set(24.0),
                                                          variables[NVFP4_HISTORY])}
    with run_precision(numerics), projection_role("mixer"):
        apart, sown = layer.apply(variables, rows, mutable=[NVFP4_AMAX], method=lambda module, rows: (
            column_product(module, rows, ON_BLOCKS)))
        whole, held = layer.apply(variables, rows, mutable=[NVFP4_AMAX])
    np.testing.assert_array_equal(np.asarray(apart, np.float32).view(np.uint32),
                                  _columns(np.asarray(whole, np.float32), ON_BLOCKS).view(np.uint32))
    recorded = [jax.tree.leaves(tree[NVFP4_AMAX]) for tree in (sown, held)]
    assert len(recorded[0]) == len(recorded[1]) == 1
    np.testing.assert_array_equal(np.asarray(recorded[0][0]), np.asarray(recorded[1][0]))


class _Reads(nn.Module):
    """A layer's whole call or its columns read apart (`column_product`), from a parent's scope as a packed
    group's member reads them (`joined.members_apart`)."""

    spans: tuple[tuple[int, int], ...] | None = None

    @nn.compact
    def __call__(self, rows):
        layer = Dense(96, name="proj")
        if self.spans is None:
            return layer(rows)
        return column_product(layer, rows, self.spans)


SERVED_SPANS = ((8, 40), (64, 96))
"""A served layer's columns read apart: per-column scales, so any column holds its own."""


@pytest.mark.parametrize("weight_only", [True, False], ids=["weights-alone", "weights-and-activations"])
def test_a_served_quantized_layers_columns_read_apart_are_its_calls_columns(weight_only):
    """A layer served under post-training quantization (`quantize_for_serving`: its kernel stored int8 a
    column at a time, its activations quantized a row at a time where the rule asks) reads its columns apart
    in its own scope (`Dense.owned_columns`): each span's columns of its stored kernel, scales and all
    (`quantization.kernel_columns`), multiplied by its rule's product, its bias's columns added: those
    columns of its whole served call, bit for bit. Under quantized training the rule finds its weight by its
    parameter (a column of it is none) and the call stays whole (None)."""
    rows = jnp.asarray(np.random.default_rng(15050).standard_normal((6, 64)), jnp.float32)
    spec = Quantization(weight_only=weight_only)
    whole = _Reads()
    variables = compiled_init(whole, jax.random.key(0), rows)
    served, stored = quantize_for_serving(whole, variables, spec, rows)
    apart, _ = quantize_for_serving(_Reads(SERVED_SPANS), variables, spec, rows)
    got = np.asarray(jax.jit(apart.apply)(stored, rows), np.float32)
    want = _columns(np.asarray(jax.jit(served.apply)(stored, rows), np.float32), SERVED_SPANS)
    np.testing.assert_array_equal(got.view(np.uint32), want.view(np.uint32))
    assert spec.apply(_Reads(SERVED_SPANS)).apply(variables, rows) is None


def test_a_delayed_nvfp4_layers_columns_read_apart_on_a_row_split_gpu_mesh_take_its_historys_scale():
    """Under delayed-scaling NVFP4, a Dense's columns read apart on the recipe's blocks, lowered for two
    compile-only H100s splitting its rows (fsdp, its kernel placed by Dew's layout, the template named, so
    a launch takes each device's rows and the product maps per shard, `projections.mapped_shards`): each
    device's product quantizes its rows at the amax history's scale, which the map hands on (row 15194: the
    map dropped it and the recipe's product refused the call for the missing scale), so the column read
    lowers, its rows' recipe running inside the per-device map."""
    from jax.sharding import PartitionSpec
    from kernel_compile import Expected, lowered_for

    from dew.distributed.placement import Layout
    from dew.mesh import DEFAULT_RULES
    from dew.nn.kernels import generation
    from dew.nn.kernels.lowered import custom_calls, operations
    from dew.nn.sharding import boxed, placing

    axes = ("embed", "mlp")
    numerics = Numerics(DTYPE_PRESETS["bf16-mixed"],
                        low_precision=LowPrecision(recipe="nvfp4", tensor_scaling="delayed"))
    layer = Dense(384, dtype=jnp.bfloat16, use_bias=False, kernel_axes=axes)
    rows = jax.ShapeDtypeStruct((128, 128), jnp.bfloat16)
    with run_precision(numerics), projection_role("mixer"):
        variables = jax.eval_shape(layer.init, jax.random.key(0), rows)
    held = {NVFP4_HISTORY: variables[NVFP4_HISTORY], "params": nn.unbox(variables["params"])}

    def apart(history, kernel, rows):
        def read(module, rows):
            return column_product(module, rows, ON_BLOCKS)
        return layer.apply({NVFP4_HISTORY: history, "params": {"kernel": kernel}}, rows, method=read)

    expected = Expected(axes=(("fsdp", 2),), specs=(None, None, PartitionSpec("fsdp")), launches=frozenset())
    with (nn.logical_axis_rules(DEFAULT_RULES), placing(Layout(min_shard=1)),
          boxed({("params", "kernel"): axes}), run_precision(numerics), projection_role("mixer"),
          generation.chosen(grouped_matmul="mosaic")):
        lowered = lowered_for(apart, (held[NVFP4_HISTORY], held["params"]["kernel"], rows), "sm90", expected)
    # The product ran per device (a manual computation, Shardy's or GSPMD's shard conversion).
    assert ("sdy.manual_computation" in operations(lowered)
            or any(call.target == "SPMDFullToShardShape" for call in custom_calls(lowered)))
