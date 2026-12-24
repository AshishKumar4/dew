"""`formats.Bf16Window`: a frozen bfloat16 matrix's lossless 13-bit window (row 5387), served as a
Dense's kernel by `quantization.bf16_windows`, its kernels given back by `decoded_packed`."""

import contextlib
import dataclasses
import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from low_precision_support import routed

from dew import quantization
from dew.nn import programs
from dew.nn.dense import Dense
from dew.nn.kernels import formats, gemm, generation, grouped_matmul, grouped_quantized, tuning
from dew.nn.kernels.formats import Bf16Window
from dew.nn.kernels.templates.gemm import packed
from dew.nn.kernels.templates.gemm.packed import WINDOW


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


def test_a_window_codec_at_another_meta_layout_decodes_in_its_stages_and_reads_as_anothers():
    """`formats.WindowLayout`, the one descriptor its encoder, its decode, its stage reader and its stream
    read (row 13707); this Dew serves its own."""
    drawn = _two_steps()
    depth, width = drawn.shape
    moved = formats.WindowLayout(meta_words=8, base_word=5, escape_words=(6, 2))
    _, default = formats.window_planes(drawn)
    words, meta = formats.window_planes(drawn, moved)
    relocated = np.zeros((width, depth // moved.group, 8), np.uint32)
    relocated[..., [5, 6, 2]] = default.reshape(width, -1, WINDOW.meta_words)[
        ..., [WINDOW.base_word, *WINDOW.escape_words]]
    np.testing.assert_array_equal(meta.reshape(relocated.shape), relocated)
    decoded = np.asarray(formats.window_weights(words, meta, layout=moved))
    np.testing.assert_array_equal(decoded.view(np.uint16), drawn.view(np.uint16))
    desc = packed.weight_format("window", layout=moved)
    [deepest] = desc.steps
    per_step = desc.meta_columns(deepest)
    assert per_step == 32
    halves = np.stack([meta & 0xFFFF, meta >> 16], axis=-1).astype(np.uint16).reshape(width, -1)
    blocks_a_step = deepest // moved.group * desc.blocks
    for step in range(depth // deepest):
        blocks = [jnp.asarray(words[:, 16 * block:16 * (block + 1)])
                  for block in range(step * blocks_a_step, (step + 1) * blocks_a_step)]
        step_meta = jnp.asarray(halves[:, step * per_step:(step + 1) * per_step])
        for group, code, lane in packed.packed_lanes(blocks, desc, interpret=True, meta=step_meta):
            at = step * deepest + group * moved.group + 16 * code
            held = drawn[at:at + 16].T
            np.testing.assert_array_equal(np.asarray(lane).view(np.uint16), held.view(np.uint16))
    # Its digest folds its meta's placement in, not its width alone: another eight-word layout's differs too.
    other = formats.WindowLayout(meta_words=8, base_word=0, escape_words=(1, 2))
    for digest in (formats.window_form_version(), formats.window_form_version(other)):
        assert formats.window_form_version(moved) != digest
    with pytest.raises(ValueError):
        Bf16Window(words, meta, formats.window_form_version(moved)).checked()


def test_a_window_saved_before_its_layout_was_a_descriptor_restores():
    """`Bf16Window`: the digest every saved window stored (`bf16-window-v2` and both planes'
    staged orders); the layout's fingerprint folded into the served layout's digest refused them all."""
    drawn = _two_steps()
    encoded = Bf16Window.of(drawn)
    stored = bytes([5, 52, 140, 90, 151, 251, 98, 77])
    saved = Bf16Window(encoded.words, encoded.meta, stored).checked()
    np.testing.assert_array_equal(np.asarray(saved.decoded()).view(np.uint16), drawn.view(np.uint16))


def test_a_group_past_its_escapes_is_refused():
    """`formats.WindowLayout.escapes`: 2^-20 beside 0.25 lies below the group's window and takes an escape;
    past the last escape, no window holds it."""
    weights = np.full((128, 4), 0.25, jnp.bfloat16)
    weights[:WINDOW.escapes, 3] = np.asarray(2.0 ** -20, jnp.bfloat16)
    np.testing.assert_array_equal(np.asarray(Bf16Window.of(weights).decoded()).view(np.uint16),
                                  weights.view(np.uint16))
    weights[WINDOW.escapes, 3] = np.asarray(2.0 ** -20, jnp.bfloat16)
    with pytest.raises(ValueError):
        Bf16Window.of(weights, site="layers/q_proj")


def test_a_dense_served_its_window_is_its_kernels_product_and_its_kernel_comes_back():
    """`quantization.bf16_windows`, `quantization.decoded_packed`: a product of exact dyadic values, its
    bfloat16 bias added past it as Dense adds one."""
    rng = np.random.default_rng(5387)
    kernel = (rng.integers(-64, 64, (256, 64)) / 16.0).astype(jnp.bfloat16)
    bias = (rng.integers(-8, 8, (64,)) / 4.0).astype(jnp.float32)
    x = jnp.asarray(rng.integers(-4, 4, (8, 256)), jnp.bfloat16)
    layer = Dense(64, dtype=jnp.bfloat16, param_dtype=jnp.bfloat16)
    variables = {"params": {"kernel": jnp.asarray(kernel), "bias": jnp.asarray(bias, jnp.bfloat16)}}
    windowed = quantization.bf16_windows(variables, sites=[""])
    assert "kernel" not in windowed["params"]
    np.testing.assert_array_equal(np.asarray(jax.jit(layer.apply)(windowed, x)).view(np.uint16),
                                  np.asarray(jax.jit(layer.apply)(variables, x)).view(np.uint16))
    back = quantization.decoded_packed(windowed)
    assert set(back) == {"params"}
    np.testing.assert_array_equal(np.asarray(back["params"]["kernel"]).view(np.uint16),
                                  kernel.view(np.uint16))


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


def _flipped(form: bytes) -> bytes:
    """`form` with its first bit flipped: another encoder's digest."""
    return bytes([form[0] ^ 1, *form[1:]])


@pytest.mark.parametrize("grouped", [False, True], ids=["dense", "grouped"])
def test_a_window_product_decoded_in_its_stages_is_its_weights_product(grouped):
    """`gemm.window_product`, the template's route decoding each stage in place, XLA's the whole matrix;
    identity rows, each entry one weight; each group's rows even or odd depths, reading both steps."""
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
    for kernel in ("mosaic", "xla"):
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


def test_a_window_product_runs_its_launch_unnamed_where_no_receipt_measured_it_behind():
    """`gemm.window_product`'s selector (`window.WINDOW`) at 128 output columns: the template's launch on an
    H100, where no receipt measured it, and XLA's decoded dot on an A100, whose receipt measured the launch
    behind (row 13647)."""
    weights = _two_steps()
    window = Bf16Window.of(np.concatenate([weights, weights[:, ::-1]], axis=1))
    rows = jax.ShapeDtypeStruct((64, weights.shape[0]), jnp.bfloat16)
    for gpu, kernel in (("sm90", "mosaic"), ("sm80", "xla")):
        with generation.assumed(gpu), generation.routes() as seen:
            jax.eval_shape(lambda rows: gemm.window_product(rows, window, out_dtype=jnp.float32), rows)
        taken = [route.kernel for route in seen if route.choice == generation.Choice.GROUPED_MATMUL]
        assert taken == [kernel], (gpu, seen)


@pytest.mark.parametrize("kernel", ["mosaic", "xla"])
def test_a_windows_columns_multiply_as_its_products_columns(kernel):
    """`Bf16Window.columns`, each column's groups, bases and escapes its own; row 15047: a width of no
    whole tile is no launch's, `window.takes_width`; `dew.nn.dense.column_product` keeps the whole call."""
    from dew.nn.kernels.templates.gemm.window import takes_width

    spans = ((0, 64), (128, 192))
    weights = np.asarray(np.random.default_rng(15047).normal(0.0, 4.0, (256, 192)), jnp.bfloat16)
    window = Bf16Window.of(weights)
    rows = jnp.asarray(np.eye(256, dtype=jnp.bfloat16))

    def product(window):
        return np.asarray(routed(lambda rows: gemm.window_product(rows, window, out_dtype=jnp.float32,
                                                                  interpret_on_cpu=True),
                                 rows, gpu="sm90", choice="grouped_matmul", kernel=kernel)[0])

    kept = window.columns(spans)
    assert kept.shape == (256, 128) and takes_width(128) and not takes_width(96)
    whole = product(window)
    sliced = np.concatenate([whole[:, start:end] for start, end in spans], -1)
    np.testing.assert_array_equal(product(kept).view(np.uint32), sliced.view(np.uint32))


def test_a_windows_columns_below_its_launchs_tile_decode_and_multiply_as_its_own():
    """`Bf16Window.columns` on spans cutting the launch's tiles and the depth's 32-deep groups: each
    column keeps its own bases and escapes (row 15047)."""
    spans = ((5, 37), (64, 96))
    weights = _two_steps()
    window = Bf16Window.of(np.concatenate([weights, weights[:, ::-1]], axis=1))
    kept = window.columns(spans)
    decoded = np.asarray(window.decoded())
    sliced = np.concatenate([decoded[:, start:end] for start, end in spans], -1)
    np.testing.assert_array_equal(np.asarray(kept.decoded()).view(np.uint16), sliced.view(np.uint16))
    rows = jnp.asarray(np.eye(window.shape[0], dtype=jnp.bfloat16))

    def product(window):
        return np.asarray(routed(lambda rows: gemm.window_product(rows, window, out_dtype=jnp.float32),
                                 rows, gpu="sm90", choice="grouped_matmul", kernel="xla")[0])

    whole = product(window)
    want = np.concatenate([whole[:, start:end] for start, end in spans], -1)
    got = product(kept)
    # A column holding an infinity is NaN in every row (its zeros times it); every other entry its bits.
    np.testing.assert_array_equal(np.isnan(got), np.isnan(want))
    finite = ~np.isnan(want)
    np.testing.assert_array_equal(got[finite].view(np.uint32), want[finite].view(np.uint32))


def test_a_window_holds_a_group_of_the_least_normal_binades():
    """A group of the least normal bfloat16 binades (`0x0080`, `0x0100`, `0x0180`), fewer than its window's
    fifteen from the subnormals, takes its window from the least base, its weights decoded to their bits."""
    bits = np.tile(np.asarray([0x0080, 0x0100, 0x0180, 0x8080], np.uint16), (32, 2))
    weights = bits.view(jnp.bfloat16).reshape(128, 2)
    window = Bf16Window.of(weights)
    np.testing.assert_array_equal(np.asarray(window.decoded()).view(np.uint16), weights.view(np.uint16))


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
    """`quantization.bf16_windows`: the window's product multiplies its operands whole, so each
    layer's own product runs; where the backend runs no such algorithm (a CPU), both refuse alike."""
    layer, variables, x, run = SERVED[case]()

    def applied(held):
        with jax.default_matmul_precision(run):
            try:
                out = jax.jit(layer.apply)(held, x)
            except ValueError as refused:
                return type(refused)
        return out.dtype, np.asarray(out, np.float32).view(np.uint32)

    plain, served = applied(variables), applied(quantization.bf16_windows(variables, sites=[""]))
    if isinstance(plain, tuple):
        assert served[0] == plain[0]
        np.testing.assert_array_equal(served[1], plain[1])
    else:
        assert served is plain


def test_a_window_products_rows_cotangent_keeps_a_cancellation():
    """`gemm.window_product`'s pullback reads the cotangent whole: a product rounding it to TF32's 10 bits
    cancels its difference to zero."""
    weights = np.zeros((256, 64), jnp.bfloat16)
    weights[:, 0], weights[:, 1] = 1.0, -1.0
    window = Bf16Window.of(weights)
    rows = jnp.ones((2, 256), jnp.bfloat16)
    cotangent = jnp.zeros((2, 64), jnp.float32).at[:, 0].set(1 + 2.0 ** -12).at[:, 1].set(1.0)
    for kernel in ("mosaic", "xla", None):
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
    windowed = quantization.bf16_windows(loaded.variables, sites=["/".join(path[1:-1])])
    assert quantization.QUANTIZATION in windowed
    for name, variables in (("plain", loaded.variables), ("windowed", windowed)):
        loaded.save(tmp_path / name, variables=variables)
    plain, saved = (load_file(tmp_path / name / "model.safetensors") for name in ("plain", "windowed"))
    assert sorted(saved) == sorted(plain)
    for name, tensor in plain.items():
        assert (saved[name].dtype, saved[name].tobytes()) == (tensor.dtype, tensor.tobytes()), name


def test_a_windowed_fused_projection_saves_as_its_members_would(tmp_path):
    """`PackedDecode.split`: the export splits the window's deferred decode into its members,
    each decoded as it is written (the split refused the deferred leaf)."""
    import torch
    from flax.traverse_util import flatten_dict
    from safetensors.numpy import load_file
    from transformers import LlamaConfig, LlamaForCausalLM

    from dew.interop.pretrained import Pretrained

    torch.manual_seed(0)
    config = LlamaConfig(hidden_size=128, intermediate_size=128, num_hidden_layers=1, num_attention_heads=2,
                         num_key_value_heads=2, vocab_size=64, mlp_bias=True, torch_dtype="bfloat16")
    LlamaForCausalLM(config).to(torch.bfloat16).save_pretrained(tmp_path / "source")
    loaded = Pretrained.load(str(tmp_path / "source"), dtype="bfloat16", param_dtype="bfloat16")
    packed = loaded.packed()
    fused = next(path for path in flatten_dict(packed.variables["params"])
                 if "gate" in "/".join(path) and path[-1] == "kernel")
    assert np.shape(flatten_dict(packed.variables["params"])[fused])[-1] == 256, fused
    windowed = quantization.bf16_windows(packed.variables, sites=["/".join(fused[:-1])])
    assert quantization.QUANTIZATION in windowed
    loaded.save(tmp_path / "plain")
    packed.save(tmp_path / "windowed", variables=windowed)
    plain, saved = (load_file(tmp_path / name / "model.safetensors") for name in ("plain", "windowed"))
    assert sorted(saved) == sorted(plain)
    for name, tensor in plain.items():
        assert (saved[name].dtype, saved[name].tobytes()) == (tensor.dtype, tensor.tobytes()), name


def test_a_windowed_dense_the_recipe_takes_runs_the_recipes_product():
    """`quantization.bf16_windows` in a role the FP8 recipe takes (whole 128-wide blocks): E4M3 rounds
    the 2^-20 coordinate to zero where the window's exact product keeps it (row 13699)."""
    from dew.nn.kernels import generation
    from dew.nn.numerics import FP8, projection_role

    kernel = np.zeros((128, 128), jnp.bfloat16)
    kernel[1, 0] = 1.0
    x = np.zeros((4, 128), jnp.bfloat16)
    x[:, 0], x[:, 1] = 1.0, 2.0 ** -20
    layer = Dense(128, dtype=jnp.bfloat16, param_dtype=jnp.bfloat16, use_bias=False)
    variables = {"params": {"kernel": jnp.asarray(kernel)}}
    windowed = quantization.bf16_windows(variables, sites=[""])
    with generation.run_precision(FP8), projection_role("mlp"):
        plain, served = (np.asarray(jax.jit(layer.apply)(held, jnp.asarray(x))).view(np.uint16)
                         for held in (variables, windowed))
    np.testing.assert_array_equal(served, plain)


def test_a_windowed_dense_with_an_fp32_bias_keeps_its_declared_tangent():
    """`dense._widened`, each direction's product rounded to bfloat16 before the bias's direction joins:
    an fp32 sum of the products gives 2^-8 where the tangent is 0 (row 13701)."""
    kernel = np.zeros((128, 64), jnp.bfloat16)
    kernel[0, 0], kernel[1, 0] = 1.0, 2.0 ** -8
    layer = Dense(64, dtype=jnp.bfloat16, param_dtype=jnp.float32)
    params = {"kernel": jnp.asarray(kernel), "bias": jnp.zeros((64,), jnp.float32)}
    windowed = quantization.bf16_windows({"params": params}, sites=[""])
    x = jnp.ones((2, 128), jnp.bfloat16)
    direction = jnp.zeros((2, 128), jnp.bfloat16).at[:, :2].set(1.0)
    bias_direction = jnp.full((64,), -1.0, jnp.float32)

    def tangent(variables):
        def run(inputs, bias):
            held = {**variables, "params": {**variables["params"], "bias": bias}}
            return layer.apply(held, inputs)

        _, out = jax.jvp(run, (x, params["bias"]), (direction, bias_direction))
        return np.asarray(out, np.float32)

    plain, served = tangent({"params": params}), tangent(windowed)
    np.testing.assert_array_equal(served.view(np.uint32), plain.view(np.uint32))
    assert plain[0, 0] == 0.0
    # Another encoder's window, its digest not this Dew's, is refused on this path as on the window's own.
    held = windowed[quantization.QUANTIZATION]["kernel"]
    foreign = dataclasses.replace(held, form=_flipped(held.form))
    with pytest.raises(ValueError):
        tangent({**windowed, quantization.QUANTIZATION: {"kernel": foreign}})


def test_a_window_of_another_shape_than_its_dense_is_refused_on_every_route():
    """A `[128, 256]` window in a `Dense(128)` is refused by its shape whichever route would read it, the
    run's FP8 recipe's decode among them, which would otherwise emit 256 features."""
    from dew.nn.kernels import generation
    from dew.nn.numerics import FP8, projection_role

    kernel = jnp.zeros((128, 256), jnp.bfloat16)
    windowed = quantization.bf16_windows({"params": {"kernel": kernel}}, sites=[""])
    layer = Dense(128, dtype=jnp.bfloat16, param_dtype=jnp.bfloat16, use_bias=False)
    x = jnp.ones((4, 128), jnp.bfloat16)
    with pytest.raises(ValueError):
        layer.apply(windowed, x)
    with generation.run_precision(FP8), projection_role("mlp"), pytest.raises(ValueError):
        layer.apply(windowed, x)


def test_a_windowed_dense_under_delayed_nvfp4_records_its_rows_largest_magnitude():
    """`quantization.bf16_windows`: the window's layer reads `NVFP4_HISTORY` as its kernel's, under
    histories that quantize the rows apart so an ignored history would show (row 13699)."""
    from dew.nn.dense import NVFP4_AMAX, NVFP4_HISTORY
    from dew.nn.kernels import generation
    from dew.nn.numerics import DTYPE_PRESETS, LowPrecision, Numerics, projection_role

    delayed = Numerics(DTYPE_PRESETS["bf16-mixed"], low_precision=LowPrecision(recipe="nvfp4",
                                                                              tensor_scaling="delayed"))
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
            windowed = quantization.bf16_windows(held, sites=[""])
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


@pytest.mark.parametrize("configured", ["default", "tensorfloat32"])
def test_gemm_over_a_window_its_packed_product_does_not_take_multiplies_its_decoded_matrix(configured):
    """`gemm.gemm` of a window in a call its packed product does not take (a transposed matrix,
    `gemm._packed_takes`) multiplies the window's decoded matrix, at the default precision and at
    'tensorfloat32', whose bf16 products sum alike (row 16615): the window was kept and the call refused.
    Sixteenths and quarters of small integers keep float32 sums exact."""
    weights = (np.random.default_rng(16615).integers(-64, 64, (128, 64)) / 16.0).astype(jnp.bfloat16)
    rows = (np.random.default_rng(16616).integers(-8, 8, (8, 64)) / 4.0).astype(jnp.bfloat16)
    window = Bf16Window.of(jnp.asarray(weights)).checked()
    with jax.default_matmul_precision(configured):
        got = gemm.gemm(jnp.asarray(rows), window, None, out_dtype=jnp.float32, transpose_rhs=True)
    np.testing.assert_array_equal(np.asarray(got, np.float64),
                                  rows.astype(np.float64) @ weights.astype(np.float64).T)


def test_gemm_over_a_window_into_bf16_at_the_highest_precision_takes_the_windows_launch():
    """`gemm.gemm`: a bf16 output's partial sums promoted nowhere (`templates.product.declared`).
    row 13686: a call routed to the decoded matrix's product took no window launch."""
    # Finite dyadics, sixteenths of small integers, their zeros positive: the identity's sums are each one
    # weight exactly (a signed zero's survival is the codec's own test).
    weights = (np.random.default_rng(13686).integers(-64, 64, (256, 64)) / 16.0).astype(jnp.bfloat16)
    window = Bf16Window.of(weights).checked()
    rows = jnp.asarray(np.eye(256, dtype=jnp.bfloat16))
    with (generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"),
          jax.default_matmul_precision("highest"), tuning.seen() as seen):
        got = gemm.gemm(rows, window, None, out_dtype=jnp.bfloat16, interpret_on_cpu=True)
    assert any(isinstance(observed.op, grouped_quantized.MosaicWordPackedGmm) for observed in seen), seen
    np.testing.assert_array_equal(np.asarray(got).view(np.uint16), weights.view(np.uint16))


def test_gemm_over_a_window_sums_exactly_where_its_call_asks():
    """`gemm.gemm` takes the ordinary product's launch, its partial sums promoted
    (`templates.product.declared`); the window's own launch promotes none (row 13686)."""
    kernel = jnp.asarray(_drawn((256, 64)), jnp.bfloat16)
    window = Bf16Window.of(jnp.where(jnp.isfinite(kernel), kernel, 0).astype(jnp.bfloat16)).checked()
    rows = jax.ShapeDtypeStruct((128, 256), jnp.bfloat16)
    with (generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"),
          jax.default_matmul_precision("highest"), tuning.seen() as seen):
        jax.eval_shape(lambda x: gemm.gemm(x, window, None, out_dtype=jnp.float32, interpret_on_cpu=True),
                       rows)
    assert [observed.arguments.arguments["exact_sums"] for observed in seen
            if isinstance(observed.op, grouped_matmul.MosaicGmm) and observed.arguments.arguments["interpret"]
            ] == [True]


def _dot_arithmetics(lowered: jax.stages.Lowered) -> list:
    """Each `stablehlo.dot_general` of `lowered`'s module, in order, as the arithmetic its algorithm states
    (`programs.algorithm_arithmetic`), None where it states none."""
    from jax.extend.mlir import ir
    from jax.extend.mlir.dialects import stablehlo

    found = []

    def visit(op):
        if op.name == "stablehlo.dot_general":
            attributes = op.attributes
            found.append(programs.algorithm_arithmetic(stablehlo.DotAlgorithm(attributes["algorithm"]))
                         if "algorithm" in attributes else None)
        return ir.WalkResult.ADVANCE

    module = lowered.compiler_ir("stablehlo")
    with module.context:
        module.operation.walk(visit)
    return found


F16_PRODUCTS = programs.dot_arithmetic(jax.lax.DotAlgorithmPreset.F16_F16_F32, jnp.bfloat16, jnp.bfloat16)
"""The arithmetic `F16_F16_F32` states a bf16 product in, which a dot declared with it carries."""


def test_a_grouped_window_products_value_and_tangent_state_one_algorithm():
    """`window_product`'s XLA route (row 13704): the value's dots no longer forced to the default where
    the tangent's took the run's (bf16 rows of 2^-30 would read 2^-30 and a zero tangent on CUDA)."""
    from kernel_compile import lowered_for

    kernel = jnp.zeros((2, 128, 64), jnp.bfloat16).at[:, 0, 0].set(1.0)
    window = Bf16Window.of(kernel).checked()
    sizes = jnp.asarray([2, 2], jnp.int32)

    def product(x):
        return gemm.window_product(x, window, sizes, out_dtype=jnp.float32)

    def value_and_tangent(x):
        # Its value and tangent, and its pullback of the value as cotangent: every contraction of the three.
        value, tangent = jax.jvp(product, (x,), (x,))
        return value, tangent, jax.vjp(product, x)[1](value)

    with jax.default_matmul_precision("F16_F16_F32"):
        rows = (jax.ShapeDtypeStruct((4, 128), jnp.bfloat16),)
        found = _dot_arithmetics(lowered_for(value_and_tangent, rows, "sm90"))
    # A named algorithm's ragged dot lowers through dots that carry it, the value's and the tangent's alike.
    assert len(found) >= 2 and all(each == F16_PRODUCTS for each in found), found


@pytest.mark.parametrize(("run", "stated", "algorithm"),
                         [("F16_F16_F32", None, F16_PRODUCTS),
                          ("F16_F16_F32", jax.lax.Precision.DEFAULT, None),
                          ("F32_F32_F32", jax.lax.Precision.DEFAULT, None)],
                         ids=["omitted: the run's narrowing algorithm", "the default over a narrowing run",
                              "the default over a whole run"])
def test_gemm_over_a_window_states_the_algorithm_its_call_and_run_declare(run, stated, algorithm):
    """`gemm.gemm`'s XLA route (row 13686): the run's algorithm where the call states no precision, none
    where it states the default (overriding the run's); on decoded fallback the window's own dot reads the
    run's. The H100's template takes the default's product, which states no dot."""
    from kernel_compile import lowered_for

    window = Bf16Window.of(jnp.zeros((128, 64), jnp.bfloat16).at[0, 0].set(1.0)).checked()
    with jax.default_matmul_precision(run), generation.chosen(grouped_matmul="xla"):
        found = _dot_arithmetics(lowered_for(
            lambda x: gemm.gemm(x, window, None, out_dtype=jnp.float32, precision=stated),
            (jax.ShapeDtypeStruct((2, 128), jnp.bfloat16),), "sm90"))
    assert found and all(each == algorithm for each in found), found


@pytest.mark.parametrize("compute", [jnp.bfloat16, jnp.float32], ids=["window", "decoded"])
def test_gemm_over_a_window_of_another_encoding_is_refused(compute):
    """`gemm.gemm` on bf16 `window_product` and fp32 `Bf16Window.decoded`, its words never read through
    this form's decode (row 13686); forged in jit: a form traced there was checked nowhere (row 13700)."""
    kernel = jnp.asarray((np.arange(128 * 64).reshape(128, 64) % 7 - 3) / 4.0, jnp.bfloat16)
    window = Bf16Window.of(kernel)
    foreign = dataclasses.replace(window, form=_flipped(window.form))
    rows = jnp.ones((4, 128), jnp.float32)

    def product(window):
        return gemm.gemm(rows, window, None, out_dtype=jnp.float32, compute=compute)

    def forged(window):
        return product(dataclasses.replace(window, form=_flipped(window.form)))

    with jax.default_matmul_precision("default"):
        for refused in (lambda: product(foreign), lambda: jax.jit(product)(foreign),
                        lambda: jax.jit(forged)(window)):
            with pytest.raises(ValueError):
                refused()
        np.testing.assert_array_equal(np.asarray(jax.jit(product)(window)), np.asarray(product(window)))


def test_an_exports_windows_are_decoded_as_each_is_written():
    """`quantization.deferred_packed`: the export held every decoded window
    before its shards' bound applied."""
    kernels = [np.asarray(np.random.default_rng(seed).standard_normal((128, 64)), jnp.bfloat16)
               for seed in (0, 1)]
    variables = {"params": {"first": {"kernel": jnp.asarray(kernels[0])},
                            "second": {"kernel": jnp.asarray(kernels[1])}}}
    windowed = quantization.bf16_windows(variables, sites=["first", "second"])
    held = windowed[quantization.QUANTIZATION]
    foreign = dataclasses.replace(held["second"]["kernel"], form=_flipped(held["second"]["kernel"].form))
    tree = quantization.deferred_packed({quantization.QUANTIZATION: {**held, "second": {"kernel": foreign}}})
    first, second = tree["params"]["first"]["kernel"], tree["params"]["second"]["kernel"]
    assert (first.shape, second.shape) == ((128, 64), (128, 64))
    np.testing.assert_array_equal(np.asarray(first[3]).view(np.uint16), kernels[0][3].view(np.uint16))
    np.testing.assert_array_equal(np.asarray(first).view(np.uint16), kernels[0].view(np.uint16))
    with pytest.raises(ValueError):
        np.asarray(second)
    with pytest.raises(ValueError):
        quantization.decoded_packed({quantization.QUANTIZATION: {**held, "second": {"kernel": foreign}}})


def test_a_stage_stacked_packed_leaf_reads_as_its_stored_layers_rows():
    """`quantization.deferred_packed` cut by `layer_names.array_rows` (as `stored_layers` cuts a
    stage-local run): the deferred leaf had no reshape, each row sliced before its decode."""
    from dew.nn.backbones.layer_names import array_rows
    from dew.nn.kernels.formats import NvFp4

    stacked = np.random.default_rng(1399).standard_normal((2, 256, 64)).astype(np.float32)
    bank = NvFp4.quantized(jnp.asarray(stacked))
    tree = quantization.deferred_packed({quantization.QUANTIZATION: {"stages": {"kernel": bank}}})
    leaf = tree["params"]["stages"]["kernel"]
    rows = array_rows(("params", "stages", "kernel"), leaf, (2,))
    whole = np.asarray(quantization.packed_values(bank))
    assert [np.shape(row) for row in rows] == [(256, 64), (256, 64)]
    for index, row in enumerate(rows):
        np.testing.assert_array_equal(np.asarray(row), whole[index])
        # The row alone decoded and held, its planes sliced first, never the bank whole.
        assert [np.shape(decoded) for _, _, decoded in leaf.memo] == [(256, 64)]
    # A second bank of the same format through the same memo, then the first again: each its own row.
    other = NvFp4.quantized(jnp.asarray(stacked[::-1].copy()))
    two = quantization.deferred_packed({quantization.QUANTIZATION: {"a": {"kernel": bank},
                                                                   "b": {"kernel": other}}})
    first, second = two["params"]["a"]["kernel"], two["params"]["b"]["kernel"]
    np.testing.assert_array_equal(np.asarray(second[0]), np.asarray(quantization.packed_values(other))[0])
    np.testing.assert_array_equal(np.asarray(first[0]), whole[0])
    # A boolean index adds an axis, as NumPy's does, taking the bank whole.
    assert np.shape(np.asarray(first[True])) == (1, 2, 256, 64)


