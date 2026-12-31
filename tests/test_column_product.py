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

from dew.nn.dense import NVFP4_AMAX, NVFP4_HISTORY, Dense, column_product
from dew.nn.kernels.formats import Bf16Window, TernaryWeights
from dew.nn.kernels.generation import run_precision
from dew.nn.numerics import DTYPE_PRESETS, LowPrecision, Numerics, RecipeRefused, projection_role
from dew.quantization import QUANTIZATION, InputQuantization, Quantization, quantize_for_serving
from dew.telemetry.instrumentation import hlo_flops

SPANS = ((5, 70), (130, 161))
"""Columns read apart: spans cutting 64-column tiles, 96 columns in all."""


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
    ("nvfp4", SPANS), ("nvfp4 a scale a column", SPANS), ("ternary", SPANS), ("window", SPANS),
    ("window decoded", SPANS)])
def test_a_packed_layers_columns_read_apart_are_its_calls_columns(form, spans):
    """A Dense over a packed kernel (`packed_matrix`) reads its output columns (`SPANS`, cutting the tiles)
    by its own packed product of those columns' codes and scales (`columns`), its bias's columns added as its
    call adds them, or a window its layer decodes by the decode's: those columns of its whole call, bit for
    bit (small integer rows: every sum exact), its compiled program narrower."""
    matrix, depth, dtype = _packed(form)
    layer = Dense(192, dtype=dtype)
    bias = jnp.asarray(np.exp2(np.arange(192) % 4 - 1.0), dtype)
    variables = {"params": {"bias": bias}, QUANTIZATION: {"kernel": matrix}}
    rows = jnp.asarray(np.random.default_rng(15048).integers(-3, 4, size=(24, depth)), dtype)

    def kept(variables, rows, spans=spans):
        return layer.apply(variables, rows, method=lambda module, rows: column_product(module, rows, spans))

    whole, apart = (jax.jit(fn) for fn in (layer.apply, kept))
    got = np.asarray(apart(variables, rows), np.float32)
    want = _columns(np.asarray(whole(variables, rows), np.float32), spans)
    np.testing.assert_array_equal(got.view(np.uint32), want.view(np.uint32))
    counted = [hlo_flops(fn.lower(variables, rows).compile()).hardware for fn in (apart, whole)]
    assert counted[0] < counted[1], counted
    if form == "nvfp4 a scale a column":
        # Slicing the words and their column scales must run where the
        # product runs, including a projection offloaded with its bias.
        pinned = rows.sharding.with_memory_kind("pinned_host")
        hosted = jax.tree.map(lambda leaf: jax.device_put(leaf, pinned), variables)
        np.testing.assert_array_equal(apart(hosted, rows), want)


ON_BLOCKS = ((0, 128), (256, 384))
"""Spans on every recipe's blocks along the width: 128-column weight blocks, 32 and 16 cotangent blocks."""


def test_fetching_a_host_bias_keeps_the_resident_kernel_eligible_for_its_compute_copy():
    from dew.training.narrow import program_reads

    layer = Dense(16, dtype=jnp.bfloat16)
    rows = jnp.ones((3, 32), jnp.bfloat16)
    pinned = rows.sharding.with_memory_kind("pinned_host")
    tree = {"params": {"kernel": jnp.ones((32, 16)), "bias": jax.device_put(np.ones(16, np.float32), pinned)}}
    reads = program_reads(jax.make_jaxpr(layer.apply)(tree, rows), tree, ("params",))
    assert ("kernel",) in reads.once
    np.testing.assert_array_equal(jax.jit(layer.apply)(tree, rows), np.full((3, 16), 33, np.float32))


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
    features: int = 96
    dtype: jnp.dtype | None = None
    use_bias: bool = True

    @nn.compact
    def __call__(self, rows):
        layer = Dense(self.features, self.use_bias, self.dtype, name="proj")
        if self.spans is None:
            return layer(rows)
        return column_product(layer, rows, self.spans)


SERVED_SPANS = ((8, 40), (64, 96))
"""A served layer's columns read apart: per-column scales, so any column holds its own."""


@pytest.mark.parametrize("weight_only", [True, False], ids=["weights-alone", "weights-and-activations"])
def test_a_served_quantized_layers_columns_read_apart_are_its_calls_columns(weight_only):
    """A layer served under post-training quantization (`quantize_for_serving`: its kernel stored int8 a
    column at a time, its activations quantized a row at a time where the rule asks) reads its columns apart
    in its own scope (`Dense.read_columns`): each span's columns of its stored kernel, scales and all
    (`quantization.kernel_columns`), multiplied by its rule's product, its bias's columns added: those
    columns of its whole served call, bit for bit. Under quantized training the rule finds its weight by its
    parameter (a column of it is none) and the call stays whole (None)."""
    rows = jnp.asarray(np.random.default_rng(15050).standard_normal((6, 64)), jnp.float32)
    spec = Quantization(weight_only=weight_only)
    whole = _Reads()
    variables = whole.init(jax.random.key(0), rows)
    served, stored = quantize_for_serving(whole, variables, spec, rows)
    apart, _ = quantize_for_serving(_Reads(SERVED_SPANS), variables, spec, rows)
    got = np.asarray(jax.jit(apart.apply)(stored, rows), np.float32)
    want = _columns(np.asarray(jax.jit(served.apply)(stored, rows), np.float32), SERVED_SPANS)
    np.testing.assert_array_equal(got.view(np.uint32), want.view(np.uint32))
    assert spec.apply(_Reads(SERVED_SPANS)).apply(variables, rows) is None


@pytest.mark.parametrize("packed", [False, True], ids=["dense", "window decoded"])
def test_a_layer_its_rounded_model_leaves_alone_reads_its_columns_as_its_call_answers(packed):
    """In a model whose source rounds another Linear's inputs (`InputQuantization`), a layer it leaves alone
    reads its columns apart as its whole call answers, whatever the read's own widths are to the run's
    recipe: 256 columns, which the recipe takes, are refused though 8 of them hold no whole block; 200, which
    it leaves, multiply as the call's though 128 of them are whole blocks, bit for bit (a unit row each,
    every sum one product)."""
    recipe = Numerics(DTYPE_PRESETS["bf16-mixed"], low_precision=LowPrecision(recipe="nvfp4"))
    record = InputQuantization(sites=(("another", "fp8_rows"),), rows="fp8_128")
    rows = jnp.eye(256, dtype=jnp.float32)

    def call(features, spans=None):
        weights = np.random.default_rng(features).integers(-8, 9, size=(256, features)).astype(np.float32)
        held = {"bias": jnp.arange(features, dtype=jnp.float32)}
        kernel = ({"params": {"proj": held}, QUANTIZATION: {"proj": {
            "kernel": Bf16Window.of(np.asarray(weights, jnp.bfloat16))}}} if packed else
                  {"params": {"proj": {**held, "kernel": jnp.asarray(weights)}}})
        with run_precision(recipe), projection_role("mixer"):
            return record.apply(_Reads(spans, features, jnp.float32)).apply(kernel, rows)

    for spans in (None, ((0, 8),)):
        with pytest.raises(RecipeRefused):
            call(256, spans)
    apart = call(200, ((0, 128),))
    assert apart is not None
    np.testing.assert_array_equal(np.asarray(apart), np.asarray(call(200))[:, :128])


@pytest.mark.parametrize("scaling", ["current", "delayed"])
def test_a_layer_a_direct_provider_leaves_alone_reads_its_recipes_columns(scaling):
    """In a model Qwix quantizes directly, by a rule over another layer, a Dense the run's NVFP4 recipe takes
    reads its columns on the recipe's blocks by the recipe's product of them, at the whole kernel's scale and
    its amax history's: its whole call's columns, bit for bit, its rows' largest magnitude recorded once as
    the call records it, its compiled program narrower."""
    qwix = pytest.importorskip("qwix")
    numerics, _, variables, rows = _recipe_call("nvfp4", scaling)
    held = {name: {"proj": tree} for name, tree in variables.items()}
    provider = qwix.QtProvider([qwix.QtRule(module_path="another", weight_qtype=jnp.int8)])

    def fn(spans):
        model = qwix.quantize_model(_Reads(spans, 384, jnp.bfloat16, use_bias=False), provider)
        return jax.jit(lambda held, rows: model.apply(held, rows, mutable=[NVFP4_AMAX]))

    with run_precision(numerics), projection_role("mixer"):
        (apart, sown), (whole, recorded) = (fn(spans)(held, rows) for spans in (ON_BLOCKS, None))
        counted = [hlo_flops(fn(spans).lower(held, rows).compile()).hardware for spans in (ON_BLOCKS, None)]
    np.testing.assert_array_equal(np.asarray(apart, np.float32).view(np.uint32),
                                  _columns(np.asarray(whole, np.float32), ON_BLOCKS).view(np.uint32))
    records = [[np.asarray(leaf) for leaf in jax.tree.leaves(tree)] for tree in (sown, recorded)]
    assert len(records[0]) == len(records[1]) == (scaling == "delayed")
    np.testing.assert_array_equal(*records)
    assert counted[0] < counted[1], counted
