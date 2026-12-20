"""`projections.chain` in a block-scaled recipe (row 12721): the up epilogue quantizes the hidden
activation (`gemm.mxfp8_finished`, `gemm.nvfp4_block_finished`, `quantized.QuantizedRows`), NVFP4's at its
delayed scale."""


import contextlib

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from blockwise_matrix import assert_bitwise_leaves
from generation_support import INTERPRETS
from reference_error import with_gradients

from dew.algebra import bits
from dew.nn.kernels import formats, gemm, generation, grouped_quantized, projections, tuning
from dew.nn.kernels.templates.gemm import quantized
from dew.nn.kernels.templates.gemm.hooks import ColumnLocal
from dew.nn.kernels.templates.hooks import Hook, Side


@ColumnLocal
def _swiglu(gate, up):
    """A gated MLP's SwiGLU of its rounded gate and up, in fp32, entrywise (declared column-local, as
    `activations.gated_hook` is)."""
    return jax.nn.silu(gate.astype(jnp.float32)) * up.astype(jnp.float32)


def _operands(seed: int, rows: int, gated: bool):
    # Every contraction whole 256s, an E2M1 product's block-scaled step on tcgen05.
    rng = np.random.default_rng(seed)
    x = jnp.asarray(rng.normal(size=(rows, 256)), jnp.bfloat16)
    matrices = [jnp.asarray(rng.normal(size=(256, 512)) / 16, jnp.bfloat16) for _ in range(1 + gated)]
    down = jnp.asarray(rng.normal(size=(512, 256)) / 16, jnp.bfloat16)
    cotangent = jnp.asarray(rng.normal(size=(rows, 256)), jnp.bfloat16)
    return x, matrices, down, cotangent


def _scales(x):
    """Delayed tensor scales a step's histories hold, not the step's own: the rows' at twice their largest
    magnitude, the hidden activation's at a scale that clips its largest blocks (delayed scaling's)."""
    return (bits.nvfp4_tensor_scale(2 * projections.nvfp4_amax(x)), jnp.float32(2.0 ** -9))


def a_block_scaled_chain_is_its_projections_apart(recipe: str, gated: bool, *, interpret: bool) -> None:
    """`projections.chain`'s up epilogue in a block-scaled recipe: MXFP8's activation quantized to E4M3 codes
    and E8M0 scales, NVFP4's sums scaled by both delayed tensor scales and the activation quantized to E2M1
    two a byte (row 12743); the scales transposed as the down product reads them. Apart: the recipe's
    projections, the activation between them in XLA (row 12721)."""
    x, matrices, down, cotangent = _operands(12731 + gated, 256, gated)
    matrices, down = [matrix[None] for matrix in matrices], down[None]
    scales = _scales(x) if recipe == "nvfp4" else (None, None)
    activation = _swiglu if gated else jax.nn.gelu
    group_blocks = jnp.asarray([2], jnp.int32)
    choice = projections.RECIPES[recipe].choice

    def chained(x, *matrices):
        *gate, up, down = matrices
        return projections.chain(recipe, x, up, down, activation, out_dtype=jnp.bfloat16,
                                 tensor_scales=scales if recipe == "nvfp4" else None,
                                 gate=gate[0] if gate else None, interpret_on_cpu=interpret)

    def apart(x, *matrices):
        *firsts, down = matrices

        def projected(rows, matrix, scale):
            given = {"tensor_scale": scale} if recipe == "nvfp4" else {}
            return projections.RECIPES[recipe].projection(rows, matrix, group_blocks, out_dtype=jnp.bfloat16,
                                                          interpret_on_cpu=interpret, **given)

        hidden = activation(*(projected(x, matrix, scales[0]) for matrix in firsts)).astype(jnp.bfloat16)
        return projected(hidden, down, scales[1])

    assumed = generation.assumed("sm100") if interpret else contextlib.nullcontext()
    with assumed, generation.chosen(**{choice: "mosaic"}), generation.routes() as routes:
        with tuning.seen() as launched:
            fused = jax.jit(with_gradients(chained))(x, *matrices, down, cotangent)
        separate = jax.jit(with_gradients(apart))(x, *matrices, down, cotangent)
    names = ("value", "d_x", *(f"d_{name}" for name in ("gate", "up")[2 - len(matrices):]), "d_down")
    assert_bitwise_leaves(names, fused, separate)
    assert {route.kernel for route in routes if route.choice == choice} == {"mosaic"}
    # The chain's up projection one launch of its epilogue's three outputs: the product, codes and scales.
    outputs = [len(each.arguments.arguments["hooks"].out_dtypes or ()) for each in launched
               if isinstance(each.op, grouped_quantized.MosaicMxGmm)]
    assert 3 in outputs, outputs


@INTERPRETS
@pytest.mark.parametrize("recipe", ["mxfp8", "nvfp4", "blockwise_fp8"])
@pytest.mark.parametrize("gated", [False, True], ids=["ungated", "gated"])
def test_a_block_scaled_chain_through_the_template_is_its_projections_apart(gated, recipe):
    """`a_block_scaled_chain_is_its_projections_apart`, interpreted as a B200's (its native run a GPU tier
    cell, tests/test_gpu_gemm.py)."""
    a_block_scaled_chain_is_its_projections_apart(recipe, gated, interpret=True)


@pytest.mark.parametrize("staged", [8, 16, 32])
def test_an_nvfp4_quantizing_epilogue_reads_its_tile_out_in_whole_blocks(staged):
    """`hooks.read_out`, no fewer columns than one tcgen05 load's, each block's maximum a whole block's:
    fp32 outputs, stored in no form, take an 8-column staging, whose 8-column read saw no whole block."""
    from dew.nn.kernels.templates import bundles
    from dew.nn.kernels.templates.gemm.hooks import read_out

    epilogue = quantized.QuantizedRows(_swiglu, recipe="nvfp4")
    with generation.assumed("sm100"):
        family = bundles.named("tcgen05", jnp.bfloat16, None)
        reading = read_out(family, (128, 128), (jnp.float32,) * 3, (), (staged, 2), epilogue)
    assert reading.columns is not None and reading.columns % 16 == 0, reading


def test_nvfp4_codes_stored_two_a_byte_read_back_as_their_float4_codes():
    """`quantized.Form`'s `packed` (XLA's form of an epilogue's store), read by `NvFp4Block.packed`:
    the even column's code in the low nibble, as XLA packs float4 (row 12743)."""
    x = jnp.asarray(np.random.default_rng(12743).normal(size=(64, 128)), jnp.float32)
    scale = jnp.float32(2.0 ** -7)
    want = formats.NvFp4Block.quantized(x, scale)
    codes = bits.nvfp4_coded(x.T, scale)[0].T.astype(jnp.uint8)
    stored = quantized.stored(codes, quantized.Form(2, packed=True))
    assert stored.shape == (64, 64) and stored.dtype == jnp.uint8
    got = formats.NvFp4Block.packed(stored, want.scales, scale)
    np.testing.assert_array_equal(np.asarray(got.codes).view(np.uint8), np.asarray(want.codes).view(np.uint8))
    for refused, dtype in ((quantized.Form(2, transposed=True, packed=True), jnp.uint8),
                           (quantized.Form(4, packed=True), jnp.uint8),
                           (quantized.Form(2, packed=True), jnp.int16)):
        with pytest.raises(ValueError):
            quantized.forms_of((None, refused), (jnp.bfloat16, dtype))
    # A packed output declared other than uint8 is refused before any route is chosen.
    blocks = jnp.asarray([1], jnp.int32)
    with pytest.raises(ValueError):
        gemm.nvfp4_block_finished(want, formats.NvFp4Block.quantized(x[None]), blocks,
                                  epilogue=Hook(lambda acc: (acc, acc)), out_dtypes=(jnp.float32, jnp.int16),
                                  out_forms=(None, quantized.Form(2, packed=True)), dense=True)


def _finished_up_projection(*, declared: bool = True):
    """A gated MLP's NVFP4 up projection (Llama 3 8B) at delayed tensor scales, with its argument specs:
    SwiGLU with the gate's rounded product, then quantization, fused in `quantized.QuantizedRows`; its SwiGLU
    declared column-local, or not (`declared`: its plain function, which its launch's binding proves local,
    `locality.proven`)."""
    activation = _swiglu if declared else _swiglu.hook

    def product(x, gate, w_up):
        with generation.chosen(nvfp4_block="mosaic"):
            rows = formats.NvFp4Block.quantized(x, jnp.float32(2.0 ** -6))
            return gemm.nvfp4_block_finished(
                rows, formats.NvFp4Block.quantized(w_up), jnp.asarray([8], jnp.int32),
                epilogue=Hook(quantized.QuantizedRows(activation, recipe="nvfp4"),
                              (Side(gate, ("rows", "columns")),)),
                out_dtypes=(jnp.bfloat16, jnp.uint8, jnp.uint8),
                epilogue_scalars=(jnp.float32(2.0 ** -9),), dense=True,
                out_forms=(None, quantized.Form(2, packed=True), quantized.Form(16, transposed=True)))

    return product, (jax.ShapeDtypeStruct((1024, 4096), jnp.float32),
                     jax.ShapeDtypeStruct((1024, 14336), jnp.bfloat16),
                     jax.ShapeDtypeStruct((1, 14336, 4096), jnp.float32))
