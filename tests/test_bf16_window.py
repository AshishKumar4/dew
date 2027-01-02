"""`formats.Bf16Window`: a frozen bfloat16 matrix's lossless 13-bit window (row 5387), served as a
Dense's kernel by `quantization.frozen_storage`, its kernels given back by `decoded_packed`."""

import contextlib
import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from low_precision_support import routed

from dew import quantization
from dew.nn.dense import Dense
from dew.nn.kernels import gemm, generation
from dew.nn.kernels.formats import Bf16Window


def _drawn(shape, seed=5387) -> np.ndarray:
    """bfloat16 weights beside the edges their window codes: signed zeros, subnormals and a tiny weight
    as escapes, a group's floor `2^b` exactly, and a group at the largest finite with ±inf and a NaN."""
    rng = np.random.default_rng(seed)
    weights = rng.normal(0.0, 0.02, shape).astype(jnp.bfloat16)
    bits = weights.view(np.uint16)
    bits[0, 0], bits[1, 0], bits[2, 0], bits[3, 0] = 0x8000, 0x0000, 0x0001, 0x8005  # -0, +0, subnormals
    top = int(((bits[:128, 1] >> 7) & 0xFF).max())
    bits[5, 1] = (top - 14) << 7  # exactly 2^b, the window's floor
    bits[128:256, 2] = 0x7F00 | (bits[128:256, 2] & 0x807F)  # near the largest finite
    bits[128, 2], bits[129, 2], bits[130, 2] = 0x7F80, 0xFF80, 0x7FC1  # +inf, -inf, a NaN's payload
    return weights


def test_a_bf16_window_decodes_every_weight_to_its_bits():
    """Every weight of a window, decoded, is the weight it encoded, bit for bit, at 13 bits a weight."""
    weights = _drawn((512, 96))
    window = Bf16Window.of(weights).checked()
    assert window.shape == weights.shape
    np.testing.assert_array_equal(np.asarray(window.decoded()).view(np.uint16), weights.view(np.uint16))
    stored = sum(np.asarray(plane).size * 32 for plane in (window.words, window.meta))
    assert stored / weights.size == 13


def test_a_window_saved_before_its_layout_was_a_descriptor_restores():
    """`Bf16Window`: the digest every saved window stored (`bf16-window-v2` and both planes'
    staged orders); the layout's fingerprint folded into the served layout's digest refused them all."""
    drawn = _two_steps()
    encoded = Bf16Window.of(drawn)
    stored = bytes([5, 52, 140, 90, 151, 251, 98, 77])
    saved = Bf16Window(encoded.words, encoded.meta, stored).checked()
    np.testing.assert_array_equal(np.asarray(saved.decoded()).view(np.uint16), drawn.view(np.uint16))


def _two_steps(seed: int = 5387) -> np.ndarray:
    """Two steps, the second's column 5 holding a weight setting its group's window and four escapes:
    a launch reading step zero's words or meta, or an escape's other slot, decodes the second wrong."""
    scale = np.float32(2.0 ** -20)
    second = _drawn((256, 64), seed + 1).astype(np.float32)
    second = np.where(np.isfinite(second), second * scale, 0.0)
    second[:128, 5] = 0.0
    second[4, 5] = scale
    second[0:4, 5] = scale * np.float32(2.0 ** -30) * np.asarray([1.0, -0.5, 0.1875, -0.0390625], np.float32)
    return np.concatenate([_drawn((256, 64), seed), second.astype(jnp.bfloat16)])


@pytest.mark.parametrize("grouped", [False, True], ids=["dense", "grouped"])
def test_a_window_product_decoded_in_its_stages_is_its_weights_product(grouped):
    """`gemm.window_product`, Rime's route reading the words where they lie (`window_bits` its program),
    XLA's the whole matrix decoded; identity rows, each entry one weight; each group's rows even or odd
    depths, reading both steps."""
    weights = _two_steps()
    depth = weights.shape[0]
    rows = np.eye(depth, dtype=jnp.bfloat16)
    sizes = np.asarray([depth // 2, depth // 2], np.int32)
    if grouped:
        # Finite: XLA's ragged dot reads every group's matrix for every row, so one group's infinity is NaN
        # in the others' rows (row 13562); the dense case holds the non-finite edges.
        weights = np.where(np.isfinite(weights.astype(np.float32)), weights, np.asarray(0.0, jnp.bfloat16))
        stacked = np.stack([weights, weights[:, ::-1]])
        rows = np.concatenate([rows[0::2], rows[1::2]])
        window = Bf16Window.of(stacked)
        half = depth // 2
        want = np.concatenate([
            jax.lax.dot(jnp.asarray(rows[at * half:(at + 1) * half]), jnp.asarray(stacked[at]),
                        preferred_element_type=jnp.float32) for at in range(2)])
    else:
        window = Bf16Window.of(weights)
        want = jax.lax.dot(jnp.asarray(rows), jnp.asarray(weights), preferred_element_type=jnp.float32)
    for kernel in ("rime", "xla"):
        with (generation.assumed("sm90"), generation.chosen(grouped_matmul=kernel),
              generation.routes() as seen):
            got = jax.jit(lambda rows: gemm.window_product(
                rows, window, jnp.asarray(sizes) if grouped else None, out_dtype=jnp.float32,
                interpret_on_cpu=True))(jnp.asarray(rows))
        assert any(route.kernel == kernel for route in seen), (kernel, seen)
        got, held = np.asarray(got), np.asarray(want)
        # A column holding an infinity is NaN in every row (its zeros times it); every other entry its bits.
        np.testing.assert_array_equal(np.isnan(got), np.isnan(held), err_msg=kernel)
        finite = ~np.isnan(held)
        np.testing.assert_array_equal(got[finite].view(np.uint32), held[finite].view(np.uint32),
                                      err_msg=kernel)


@pytest.mark.parametrize("kernel", ["rime", "xla"])
def test_a_windows_columns_multiply_as_its_products_columns(kernel):
    """`Bf16Window.columns`, each column's groups, bases and escapes its own (row 15047): the product of a
    window's columns is those columns of its whole product, on Rime's read and XLA's decoded dot alike."""
    spans = ((0, 64), (128, 192))
    weights = np.asarray(np.random.default_rng(15047).normal(0.0, 4.0, (256, 192)), jnp.bfloat16)
    window = Bf16Window.of(weights)
    rows = jnp.asarray(np.eye(256, dtype=jnp.bfloat16))

    def product(window):
        return np.asarray(routed(lambda rows: gemm.window_product(rows, window, out_dtype=jnp.float32,
                                                                  interpret_on_cpu=True),
                                 rows, gpu="sm90", choice="grouped_matmul", kernel=kernel)[0])

    kept = window.columns(spans)
    assert kept.shape == (256, 128)
    whole = product(window)
    sliced = np.concatenate([whole[:, start:end] for start, end in spans], -1)
    np.testing.assert_array_equal(product(kept).view(np.uint32), sliced.view(np.uint32))


def _unit_column(*values) -> dict:
    """A `[128, 64]` bfloat16 kernel of zeros but its first column's leading `values`."""
    kernel = np.zeros((128, 64), jnp.bfloat16)
    kernel[:len(values), 0] = values
    return {"params": {"kernel": jnp.asarray(kernel)}}


def _served_float32():
    kernel = (np.random.default_rng(5388).integers(-64, 64, (128, 64)) / 16.0).astype(jnp.bfloat16)
    return (Dense(64, dtype=jnp.float32, param_dtype=jnp.bfloat16, use_bias=False),
            {"params": {"kernel": jnp.asarray(kernel)}}, jnp.full((4, 128), 1 + 2.0 ** -9, jnp.float32),
            None)


def _served_promoted(*, boxed: bool):
    rng = np.random.default_rng(5389)
    kernel = (rng.integers(-64, 64, (128, 64)) / 16.0).astype(jnp.bfloat16)
    x = jnp.asarray(rng.integers(-4, 4, (4, 128)), jnp.bfloat16)
    if boxed:
        layer = Dense(64, dtype=jnp.bfloat16, param_dtype=jnp.bfloat16, kernel_axes=("embed", "mlp"))
        return layer, layer.init(jax.random.key(0), x), x, None
    bias = jnp.full((64,), 1 + 2.0 ** -9, jnp.float32)
    variables = {"params": {"kernel": jnp.asarray(kernel), "bias": bias}}
    return Dense(64, param_dtype=jnp.bfloat16), variables, x, None


def _served_narrow_bias():
    variables = _unit_column(1.0, 2.0 ** -8)
    variables["params"]["bias"] = jnp.full((64,), 2.0 ** -8, jnp.bfloat16)
    layer = Dense(64, dtype=jnp.bfloat16, param_dtype=jnp.bfloat16)
    return layer, variables, jnp.ones((2, 128), jnp.bfloat16), None


def _served_algorithm(stated, run):
    layer = Dense(64, dtype=jnp.bfloat16, param_dtype=jnp.bfloat16, use_bias=False, precision=stated)
    return layer, _unit_column(1.0), jnp.full((2, 128), 2.0 ** -30, jnp.bfloat16), run


SERVED = {
    "float32 over a bfloat16 kernel": _served_float32,
    "its own promotion": functools.partial(_served_promoted, boxed=False),
    "boxed with its logical axes": functools.partial(_served_promoted, boxed=True),
    "a narrow bias": _served_narrow_bias,
    "a narrowing algorithm": functools.partial(_served_algorithm, jax.lax.DotAlgorithmPreset.F16_F16_F32,
                                               None),
    "a whole algorithm under a narrowing run": functools.partial(
        _served_algorithm, jax.lax.DotAlgorithmPreset.F32_F32_F32, "F16_F16_F32"),
}
"""Layers a window serves: `gemm.window_product` multiplies bfloat16 rows alone (`1 + 2**-9` lost);
a narrow bias adds to a rounded product; fp16 zeroes `2**-30`; the window's dot reads the run's."""


@pytest.mark.parametrize("case", SERVED)
def test_a_dense_served_its_window_computes_as_over_its_kernel(case):
    """`quantization.frozen_storage`'s windows: the window's product multiplies its operands whole, so each
    layer's own product runs; where the backend runs no such algorithm (a CPU), both refuse alike."""
    layer, variables, x, run = SERVED[case]()

    def applied(held):
        with jax.default_matmul_precision(run):
            try:
                out = jax.jit(layer.apply)(held, x)
            except ValueError as refused:
                return type(refused)
        return out.dtype, np.asarray(out, np.float32).view(np.uint32)

    served = applied(quantization.frozen_storage(layer, variables, x, windows=[""]))
    plain = applied(variables)
    if isinstance(plain, tuple):
        assert served[0] == plain[0]
        np.testing.assert_array_equal(served[1], plain[1])
    else:
        assert served is plain


@pytest.mark.parametrize("layer", ["Dense", "DenseGeneral"])
def test_frozen_storage_windows_a_kernel_its_forward_multiplies_through_the_packed_reader(layer):
    """`quantization.frozen_storage` holds a window at a site its model's forward multiplies through
    `dense.packed_matrix` (`dense.storage_reads`): a Dense's bfloat16 `[in, out]` kernel, served as its
    kernel bit for bit; a one-axis DenseGeneral's of the same shape, which it reads as its own parameter, is
    refused by its site, where its windowing took it by its leaf's name and rank and its next forward found
    no kernel (the Pass-1 audit's storage sites)."""
    from dew.nn.dense import DenseGeneral

    x = jnp.asarray(np.random.default_rng(5387).normal(0.0, 1.0, (4, 128)), jnp.bfloat16)
    module = (Dense if layer == "Dense" else DenseGeneral)(
        features=64, dtype=jnp.bfloat16, param_dtype=jnp.bfloat16, use_bias=False)
    variables = module.init(jax.random.key(0), x)
    if layer == "DenseGeneral":
        with pytest.raises(ValueError):
            quantization.frozen_storage(module, variables, x, windows=[""])
        return
    windowed = quantization.frozen_storage(module, variables, x, windows=[""])
    assert "kernel" not in windowed["params"]
    np.testing.assert_array_equal(np.asarray(module.apply(windowed, x)).view(np.uint16),
                                  np.asarray(module.apply(variables, x)).view(np.uint16))


@pytest.mark.parametrize("packed", [False, True], ids=["joined gates", "packed input maps"])
def test_frozen_storage_windows_a_delta_nets_joined_gates_and_packed_input_maps(packed):
    """`quantization.frozen_storage` windows a gated delta net's bfloat16 gates, whose products its forward
    joins (`dew.nn.joined`, `dense.held_matrix`: each Dense's storage its own, joined or apart), and its input
    maps packed as one projection (`in_proj_all`), which the layer finds again where its storage holds it
    packed (`dense.holds_group`); the windowed layer computes what it computed, bit for bit, its gates then
    each its own call's (rows 21900, 21901)."""
    from flax import linen as nn

    from dew.nn.linear import GatedDeltaNet

    layer = GatedDeltaNet(emb_features=128, num_k_heads=2, num_v_heads=4, head_k_dim=32, head_v_dim=32,
                          dtype=jnp.bfloat16)
    x = jnp.asarray(np.random.default_rng(21900).normal(size=(2, 16, 128)), jnp.bfloat16)
    params = nn.unbox(layer.init(jax.random.key(0), x))["params"]
    maps = ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a")
    if packed:
        joined = jnp.concatenate([params[name]["kernel"] for name in maps], axis=-1)
        params = {**{name: leaf for name, leaf in params.items() if name not in maps},
                  "in_proj_all": {"kernel": joined}}
    sites = ["in_proj_all"] if packed else ["in_proj_b", "in_proj_a"]
    params = {name: {**leaf, "kernel": leaf["kernel"].astype(jnp.bfloat16)} if name in sites else leaf
              for name, leaf in params.items()}
    variables = {"params": params}
    windowed = quantization.frozen_storage(layer, variables, x, windows=sites)
    assert all(site not in windowed["params"] for site in sites), windowed["params"].keys()
    with generation.chosen(delta_gates="apart"):
        np.testing.assert_array_equal(np.asarray(layer.apply(windowed, x)).view(np.uint16),
                                      np.asarray(layer.apply(variables, x)).view(np.uint16))


@pytest.mark.parametrize("types", [("full_attention",) * 4, ("sliding_attention", "full_attention") * 2],
                         ids=["one scanned run", "a periodic run"])
def test_frozen_storage_windows_the_layers_a_scanned_stack_runs(types):
    """`quantization.frozen_storage` windows each layer's feed-forward kernels where a scanned stack runs them
    (`layer_scan="scanned"`): one run of every layer (`layers_0_3`), or a periodic run's positions
    (`layers_0_3/layers_0`, sliding and full attention alternating), each read at the layers it runs as
    (`sharding.stored_paths`); the windowed decoder computes what it computed, bit for bit (row 21903)."""
    from flax import linen as nn

    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.nn.backbones.layer_plan import LayerKind

    kinds = {"sliding_attention": LayerKind(window=4)} if "sliding_attention" in types else None
    model = CausalTransformer(vocab_size=64, emb_features=128, num_layers=4, num_heads=4, mlp_features=256,
                              max_seq_len=16, dtype=jnp.bfloat16, layer_types=types, kinds=kinds)
    tokens = jnp.asarray(np.random.default_rng(21903).integers(0, 64, (2, 8)), jnp.int32)
    with generation.chosen(layer_scan="scanned"):
        drawn = nn.unbox(model.init(jax.random.key(0), tokens))
        params = jax.tree_util.tree_map_with_path(
            lambda path, leaf: leaf.astype(jnp.bfloat16) if "mlp" in jax.tree_util.keystr(path) else leaf,
            drawn["params"])
        sites = [f"layers_{layer}/mlp/{name}" for layer in range(4)
                 for name in ("gate_proj", "up_proj", "down_proj")]
        variables = {**drawn, "params": params}
        windowed = quantization.frozen_storage(model, variables, tokens, windows=sites)
        np.testing.assert_array_equal(np.asarray(model.apply(windowed, tokens), np.float32),
                                      np.asarray(model.apply(variables, tokens), np.float32))


@pytest.mark.mesh(devices=2)
def test_a_kernel_one_process_splits_by_its_columns_is_windowed_where_it_lives():
    """A Dense's bfloat16 kernel a one-process mesh splits by its columns over two devices is windowed where
    it lives (`quantization._resident_window`): each device's planes its own columns', placed as they are,
    decoding to the kernel bit for bit, where a process of its own gathered the whole kernel to its host and
    windowed it there (the Pass-1 audit's one-process window)."""
    from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec as P

    mesh = Mesh(np.asarray(jax.devices()[:2]), ("tensor",), axis_types=(AxisType.Auto,))
    weights = _drawn((256, 128))
    x = jnp.asarray(np.random.default_rng(5387).normal(0.0, 1.0, (4, 256)), jnp.bfloat16)
    module = Dense(features=128, dtype=jnp.bfloat16, param_dtype=jnp.bfloat16, use_bias=False)
    kernel = jax.device_put(jnp.asarray(weights), NamedSharding(mesh, P(None, "tensor")))
    windowed = quantization.frozen_storage(module, {"params": {"kernel": kernel}}, x, windows=[""])
    window = windowed[quantization.QUANTIZATION]["kernel"]
    for plane in (window.words, window.meta):
        assert isinstance(plane, jax.Array), type(plane)
        assert {shard.data.shape[0] for shard in plane.addressable_shards} == {64}, plane.sharding
    np.testing.assert_array_equal(np.asarray(window.admitted().decoded()).view(np.uint16),
                                  weights.view(np.uint16))


def test_a_window_products_rows_cotangent_keeps_a_cancellation():
    """`gemm.window_product`'s pullback reads the cotangent whole: a product rounding it to TF32's 10 bits
    cancels its difference to zero."""
    weights = np.zeros((256, 64), jnp.bfloat16)
    weights[:, 0], weights[:, 1] = 1.0, -1.0
    window = Bf16Window.of(weights)
    rows = jnp.ones((2, 256), jnp.bfloat16)
    cotangent = jnp.zeros((2, 64), jnp.float32).at[:, 0].set(1 + 2.0 ** -12).at[:, 1].set(1.0)
    for kernel in ("xla", None):
        chosen = contextlib.nullcontext() if kernel is None else generation.chosen(grouped_matmul=kernel)
        with jax.default_matmul_precision("highest"), generation.assumed("sm90"), chosen:
            [got] = jax.vjp(lambda rows: gemm.window_product(rows, window, out_dtype=jnp.float32,
                                                             interpret_on_cpu=True), rows)[1](cotangent)
        np.testing.assert_array_equal(np.asarray(got, np.float32), np.full((2, 256), 2.0 ** -12, np.float32),
                                      err_msg=kernel)


def test_a_windowed_source_saves_as_its_kernels_would(tmp_path):
    """`Pretrained.save` reads every packed leaf back through the one traversal, `decoded_packed`."""
    from pathlib import Path

    from safetensors.numpy import load_file

    from dew.interop.pretrained import Pretrained

    loaded = Pretrained.load(str(Path(__file__).parent / "fixtures" / "hf" / "llama-tiny"), dtype="bfloat16",
                             param_dtype="bfloat16")
    path = next(layout.paths[0] for layout in loaded.weight_layouts if ".mlp.down_proj." in layout.name)
    windowed = quantization.frozen_storage(loaded.model, loaded.variables, jnp.ones((1, 4), jnp.int32),
                                           windows=["/".join(path[1:-1])])
    assert quantization.QUANTIZATION in windowed
    for name, variables in (("plain", loaded.variables), ("windowed", windowed)):
        loaded.save(tmp_path / name, variables=variables)
    plain, saved = (load_file(tmp_path / name / "model.safetensors") for name in ("plain", "windowed"))
    assert sorted(saved) == sorted(plain)
    for name, tensor in plain.items():
        assert (saved[name].dtype, saved[name].tobytes()) == (tensor.dtype, tensor.tobytes()), name


def test_a_windowed_dense_under_delayed_nvfp4_records_its_rows_largest_magnitude():
    """`quantization.frozen_storage`'s windows: the window's layer reads `NVFP4_HISTORY` as its kernel's,
    under histories that quantize the rows apart so an ignored history would show (row 13699)."""
    from dew.nn.dense import NVFP4_AMAX, NVFP4_HISTORY
    from dew.nn.kernels import generation
    from dew.nn.numerics import DTYPE_PRESETS, DelayedScaling, LowPrecision, Numerics, projection_role

    delayed = Numerics(DTYPE_PRESETS["bf16-mixed"], low_precision=LowPrecision(recipe="nvfp4",
                                                                              delayed=DelayedScaling()))
    rng = np.random.default_rng(13699)
    x = jnp.asarray(rng.standard_normal((4, 128)), jnp.bfloat16)
    layer = Dense(128, dtype=jnp.bfloat16, param_dtype=jnp.bfloat16, use_bias=False)
    outputs = []
    with generation.run_precision(delayed), projection_role("mlp"):
        variables = layer.init(jax.random.key(0), x)
        # Two histories, each a scale the rows quantize at: the window's layer reads each as its kernel's.
        for largest in (1.0, 64.0):
            held = {**variables, NVFP4_HISTORY: jax.tree.map(lambda history, largest=largest:
                                                             jnp.full_like(history, largest),
                                                             variables[NVFP4_HISTORY])}
            windowed = quantization.frozen_storage(layer, held, x, windows=[""])
            (plain, plain_amax), (served, served_amax) = (layer.apply(tree, x, mutable=[NVFP4_AMAX])
                                                          for tree in (held, windowed))
            assert jax.tree.leaves(plain_amax), "the unpacked layer sows its rows' largest magnitude"
            np.testing.assert_array_equal(np.asarray(served).view(np.uint16),
                                          np.asarray(plain).view(np.uint16))
            for sown, own in zip(jax.tree.leaves(served_amax), jax.tree.leaves(plain_amax), strict=True):
                np.testing.assert_array_equal(np.asarray(sown), np.asarray(own))
            outputs.append(np.asarray(plain))
    assert not np.array_equal(*outputs), "the two histories quantize the rows apart"


@pytest.mark.parametrize(("compute", "rounded"), [(jnp.float32, False), (jnp.bfloat16, True)],
                         ids=["fp32 compute", "bf16 compute"])
def test_gemm_over_a_window_computes_in_its_calls_dtype(compute, rounded):
    """`gemm.gemm` (row 13686): 1 + 2^-9 keeps its low bit in fp32 (decoded kernel's product), reads
    as 1 in bf16 (window's product); sixteenths keep float32 sums exact (testing.md's oracle rule)."""
    rng = np.random.default_rng(13686)
    kernel = (rng.integers(-64, 64, (128, 64)) / 16.0).astype(np.float64)
    x = np.full((8, 128), 1 + 2.0 ** -9)
    window = Bf16Window.of(jnp.asarray(kernel, jnp.bfloat16)).checked()
    served = gemm.gemm(jnp.asarray(x, jnp.float32), window, None, out_dtype=jnp.float32, compute=compute)
    oracle = (np.ones_like(x) if rounded else x) @ kernel
    np.testing.assert_array_equal(np.asarray(served, np.float64), oracle)
