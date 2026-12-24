"""A product's gathered rows (row 1376): a mixture of experts' sort fused into the rows' loads (a gathered
product's `gather`, Rime's gathered launch's), block-scaled codes and scales gathered alike."""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import COMPILES_ON_CPU, lowers

from dew.nn.kernels import formats, gemm, generation
from dew.nn.kernels.templates.hooks import Hook


@pytest.mark.parametrize("format_", ["mxfp8", "nvfp4"])
def test_a_blackwells_gathered_block_scaled_product_gathers_its_scales_by_its_table(format_):
    """`mxfp8_product`'s and `nvfp4_block_product`'s `gather` (row 4851): codes read where they lie by
    tcgen05's gather; rows whose quantization wrote their scales in the products' tiles (`tiled`) gathered
    alike, their scales read in rows, on the template and on XLA's route."""

    choice, form, product = {"mxfp8": ("mxfp8", formats.MxFp8, gemm.mxfp8_product),
                             "nvfp4": ("nvfp4_block", formats.NvFp4Block, gemm.nvfp4_block_product)}[format_]
    rng = np.random.default_rng(17)
    tokens = form.quantized(jnp.asarray(rng.normal(size=(300, 256)), jnp.float32))
    matrices = form.quantized(jnp.asarray(rng.normal(size=(4, 128, 256)), jnp.float32))
    blocks = jnp.asarray([1, 0, 2, 1], jnp.int32)
    table = jnp.asarray(rng.integers(0, 300, 512), jnp.int32)
    gathered = dataclasses.replace(tokens, codes=tokens.codes[table], scales=tokens.scales[table])
    named = generation.chosen(**{choice: "rime"})
    with generation.assumed("sm100"), named, generation.routes() as routes:
        got = jax.jit(lambda: product(tokens, matrices, blocks, out_dtype=jnp.float32,
                                      gather=table))()
        expected = jax.jit(lambda: product(gathered, matrices, blocks, out_dtype=jnp.float32))()
    assert {route.kernel for route in routes if route.choice == choice} == {"rime"}, routes
    np.testing.assert_array_equal(np.asarray(got), np.asarray(expected))
    held = form.quantized(jnp.asarray(rng.normal(size=(384, 256)), jnp.float32), tiled=True)
    picks = jnp.asarray(rng.integers(0, 384, 512), jnp.int32)
    in_rows = formats.scales_in_rows(held.scales, formats.scale_extents(held))
    picked = dataclasses.replace(held, codes=held.codes[picks], scales=in_rows[picks], tiled=False)

    def planned(lhs, table):
        layouts = (formats.Laid.of(v.codes, v.codes.dtype, transpose=False) for v in (lhs, matrices))
        plan = gemm.scaled_plan(*layouts, blocks, dtypes=(jnp.float32,), gather=table)
        return plan(lhs, matrices)[0]

    for kernel in ("rime", "xla"):
        with generation.assumed("sm100"), generation.chosen(**{choice: kernel}):
            got, expected = (jax.jit(lambda lhs, table: product(lhs, matrices, blocks, out_dtype=jnp.float32,
                                                                gather=table))(*each)
                             for each in ((held, picks), (picked, None)))
            np.testing.assert_array_equal(np.asarray(jax.jit(planned)(held, picks)), np.asarray(expected))
        np.testing.assert_array_equal(np.asarray(got), np.asarray(expected))


@COMPILES_ON_CPU
@lowers("sm103")
def test_a_gathered_nvfp4_expert_bank_reads_whole_bytes_at_every_depth_step():
    """The TMA gather must prove an even column after broadcasting each step across the warp."""
    from kernel_compile import lowered_for

    def project(x, w, blocks, picks):
        rows, bank = (formats.NvFp4Block.quantized(v, tiled=True) for v in (x, w))
        return gemm.nvfp4_block_product(rows, bank, blocks, out_dtype=x.dtype, gather=picks)

    inputs = (jax.ShapeDtypeStruct((8192, 2048), jnp.bfloat16),
              jax.ShapeDtypeStruct((256, 512, 2048), jnp.bfloat16),
              jax.ShapeDtypeStruct((256,), jnp.int32), jax.ShapeDtypeStruct((65536,), jnp.int32))
    with generation.chosen(nvfp4_block="rime"):
        lowered_for(project, inputs, "sm103").compile()


def _routed(rows, matrix, *, routes=2, **options):
    """`rows`' first token read by `routes` routes of one group of a gathered projection by `matrix`."""
    return gemm.gemm(rows, matrix, jnp.asarray([routes], jnp.int32),
                     gather=jnp.zeros((routes,), jnp.int32), **options)


def test_a_gathered_calls_tangent_is_its_typed_programs():
    """`_routed` (rows 13588, 15757): prologue run at the forward's compute dtype, an fp32 master rounded
    to bf16 as the forward multiplies it; row and matrix terms rounded once (apart they cancel to 0)."""
    row = jnp.zeros((1, 64), jnp.bfloat16).at[0, 0].set(1.0)
    unit = jnp.zeros((1, 64, 64), jnp.bfloat16).at[0, 0, 0].set(1.0)
    along = jnp.zeros_like(row).at[0, 0].set(1.0)

    def typed(x):
        return x * (2 if x.dtype == jnp.bfloat16 else 3)

    _, moved = jax.jvp(lambda rows: _routed(rows, unit, prologue=Hook(typed), compute=jnp.bfloat16,
                                            out_dtype=jnp.float32), (row,), (along,))
    assert float(moved[0, 0]) == 2.0

    master = jnp.zeros((1, 64, 64), jnp.float32).at[0, 0, 0].set(1.0 + 2.0 ** -9)
    _, moved = jax.jvp(lambda rows: _routed(rows, master, compute=jnp.bfloat16, out_dtype=jnp.float32),
                       (row,), (along,))
    assert float(moved[0, 0]) == 1.0

    both = row.at[0, 1].set(1.0)
    column = jnp.zeros_like(unit).at[0, 0, 0].set(1.0).at[0, 1, 0].set(2.0 ** -9)
    _, moved = jax.jvp(lambda rows, matrix: _routed(rows, matrix, compute=jnp.bfloat16,
                                                    out_dtype=jnp.bfloat16),
                       (both, unit), (-along, column))
    assert float(moved[0, 0]) == 2.0 ** -9

    def signed(acc):
        return acc, acc > 0

    out, moved = jax.jvp(lambda rows: _routed(rows, unit, epilogue=Hook(signed), compute=jnp.bfloat16,
                                              out_dtypes=(jnp.float32, jnp.bool_), out_dtype=jnp.float32),
                         (row,), (along,))
    assert (float(moved[0][0, 0]), moved[1].dtype, bool(out[1][0, 0])) == (1.0, jax.dtypes.float0, True)


