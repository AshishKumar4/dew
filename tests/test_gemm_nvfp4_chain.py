"""An MLP's NVFP4 projections chained under a delayed-scaling recipe (`projections.nvfp4_chain`,
`projections.recipe_chain`, row 12721): the up projection's epilogue scales its sums by both tensor scales
and quantizes their activation at the hidden activation's delayed tensor scale as the down projection's rows
(`gemm.nvfp4_block_finished`, `quantized.nvfp4_epilogue`), bitwise the projections apart at the same
scales."""


import contextlib

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from blockwise_matrix import assert_bitwise_leaves
from generation_support import COMPILES_ON_CPU, INTERPRETS
from reference_error import with_gradients

from dew.algebra import bits
from dew.nn.kernels import formats, gemm, generation, projections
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


def a_delayed_nvfp4_chain_is_its_projections_apart(gated: bool, *, interpret: bool) -> None:
    """An MLP's NVFP4 projections chained at delayed tensor scales (`projections.nvfp4_chain`) through the
    template named, as a B200 runs them (interpreted on a CPU process): the up projection's block-scaled
    tcgen05 product taking an epilogue that scales its sums by both tensor scales and quantizes their
    activation (with a gate, its rounded product a side tile) as E2M1 codes stored two a byte (row 12743)
    and E4M3 block scales, four 16-column blocks a 64-column chunk stored transposed, which the down
    projection reads as stored; every NVFP4 product the template's, and its value and every gradient bitwise
    the projections apart (`nvfp4_projection`) at the same scales with the activation between them in XLA
    (row 12721)."""
    x, matrices, down, cotangent = _operands(12731 + gated, 256, gated)
    matrices, down = [matrix[None] for matrix in matrices], down[None]
    scales = _scales(x)
    activation = _swiglu if gated else jax.nn.gelu
    group_blocks = jnp.asarray([2], jnp.int32)

    def chained(x, *matrices):
        *gate, up, down = matrices
        return projections.nvfp4_chain(x, up, down, activation, out_dtype=jnp.bfloat16, tensor_scales=scales,
                                       gate=gate[0] if gate else None, interpret_on_cpu=interpret)

    def apart(x, *matrices):
        *firsts, down = matrices

        def projected(rows, matrix, scale):
            return projections.nvfp4_projection(rows, matrix, group_blocks, out_dtype=jnp.bfloat16,
                                                tensor_scale=scale, interpret_on_cpu=interpret)

        hidden = activation(*(projected(x, matrix, scales[0]) for matrix in firsts)).astype(jnp.bfloat16)
        return projected(hidden, down, scales[1])

    assumed = generation.assumed("sm100") if interpret else contextlib.nullcontext()
    with assumed, generation.chosen(nvfp4_block="mosaic"), generation.routes() as routes:
        fused = jax.jit(with_gradients(chained))(x, *matrices, down, cotangent)
        separate = jax.jit(with_gradients(apart))(x, *matrices, down, cotangent)
    names = ("value", "d_x", *(f"d_{name}" for name in ("gate", "up")[2 - len(matrices):]), "d_down")
    assert_bitwise_leaves(names, fused, separate)
    assert {route.kernel for route in routes if route.choice == "nvfp4_block"} == {"mosaic"}


@INTERPRETS
@pytest.mark.parametrize("gated", [False, True], ids=["ungated", "gated"])
def test_a_delayed_nvfp4_chain_through_the_template_is_its_projections_apart(gated):
    """`a_delayed_nvfp4_chain_is_its_projections_apart`, interpreted as a B200's (its native run a GPU
    tier cell, tests/test_gpu_gemm.py)."""
    a_delayed_nvfp4_chain_is_its_projections_apart(gated, interpret=True)


@pytest.mark.parametrize("staged", [8, 16, 32])
def test_an_nvfp4_quantizing_epilogue_reads_its_tile_out_in_whole_blocks(staged):
    """A column-local NVFP4 quantizing epilogue (`quantized.nvfp4_epilogue` of a declared activation) on a
    B200's tcgen05, at any staging a tile states, is read out of tensor memory in whole 16-column blocks
    (`hooks.read_out`: no fewer columns than one tcgen05 load's), each block's maximum a whole block's: its
    fp32 outputs, stored in no form, take an 8-column staging, whose 8-column read saw no whole block."""
    from dew.nn.kernels.templates import bundles
    from dew.nn.kernels.templates.gemm.hooks import read_out

    epilogue = quantized.nvfp4_epilogue(_swiglu, jnp.bfloat16)
    with generation.assumed("sm100"):
        family = bundles.named("tcgen05", jnp.bfloat16, None)
        reading = read_out(family, (128, 128), (jnp.float32,) * 3, (), (staged, 2), epilogue)
    assert reading.columns is not None and reading.columns % 16 == 0, reading


def test_nvfp4_codes_stored_two_a_byte_read_back_as_their_float4_codes():
    """An epilogue's E2M1 codes stored packed (`quantized.Form`'s `packed`, XLA's form of its store) are
    the float4 codes `NvFp4Block.quantized` forms at the same tensor scale, read back as stored
    (`NvFp4Block.packed`): two a byte, `[rows, columns / 2]`, the even column's in the low nibble, as XLA
    packs float4 (row 12743); a packed form transposed, of other than two codes a byte or declared other than
    uint8 is refused, the last at a public product's call before its route is chosen."""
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


def _finished_up_projection():
    """A gated MLP's NVFP4 up projection at delayed tensor scales (Llama 3 8B's 4096 x 14336, 1024 rows)
    through the template named: its sums scaled, SwiGLU of its gate's rounded product beside them, and the
    hidden activation quantized in its epilogue (`gemm.nvfp4_block_finished`, `quantized.nvfp4_epilogue`)."""
    def product(x, gate, w_up):
        with generation.chosen(nvfp4_block="mosaic"):
            rows = formats.NvFp4Block.quantized(x, jnp.float32(2.0 ** -6))
            return gemm.nvfp4_block_finished(
                rows, formats.NvFp4Block.quantized(w_up), jnp.asarray([8], jnp.int32),
                epilogue=Hook(quantized.nvfp4_epilogue(_swiglu, jnp.bfloat16),
                              (Side(gate, ("rows", "columns")),)),
                out_dtypes=(jnp.bfloat16, jnp.uint8, jnp.uint8),
                epilogue_scalars=(jnp.float32(2.0 ** -9),), dense=True,
                out_forms=(None, quantized.Form(2, packed=True), quantized.Form(16, transposed=True)))

    return product, (jax.ShapeDtypeStruct((1024, 4096), jnp.float32),
                     jax.ShapeDtypeStruct((1024, 14336), jnp.bfloat16),
                     jax.ShapeDtypeStruct((1, 14336, 4096), jnp.float32))


@COMPILES_ON_CPU
def test_a_delayed_nvfp4_up_projection_compiles_for_a_b200_within_its_resources():
    """The fused up projection of a delayed NVFP4 chain (its block-scaled tcgen05 product's epilogue scaling
    its sums, taking a gate's tile and quantizing the hidden activation, its codes paired two a byte in the
    registers that hold them, row 12743, its block scales four 16-column blocks a 64-column chunk stored
    transposed), compiled by Mosaic for a compile-only B200 on this CPU through ptxas
    (tests/kernel_compile.py): a template kernel within its shared and tensor memory, no register spilled
    (row 12721)."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_mosaic_kernels, mosaic_failures

    case = KernelCase("nvfp4 chain up projection", _finished_up_projection)
    found = compile_mosaic_kernels([case], "sm100")
    assert found and not mosaic_failures(found), "\n".join(mosaic_failures(found))
    assert all(record.get("kernels") for record in found), found
