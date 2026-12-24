"""The GEMM template's gathered rows (row 1376): a mixture of experts' sort fused into the rows' loads
(`mosaic_gpu.gmm`'s `gather`), a kernel gradient's operands read so (`mosaic_tgmm.tgmm`'s)."""

import dataclasses
import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from gathered_walks import gathered_kernel
from generation_support import COMPILES_ON_CPU, lowers
from reference_error import assert_as_exact

from dew.nn.kernels import formats, gemm, generation
from dew.nn.kernels.templates import rings
from dew.nn.kernels.templates.gemm import Gather, mosaic_gpu, mosaic_tgmm, pricing, tiling
from dew.nn.kernels.templates.hooks import Hook

SEEDS = 8
"""The gathered product's check-1 seeds, the template's grouped products' count."""


def _strided_gathers(tokens, table, plain, at: int | None = None):
    """`plain @ tokens[table[:, 0]]` via `gathered_walks.gathered_kernel`, column zero of stride two;
    else flat from `at`, past int32 in `test_a_gathered_rings_steps_past_int32s_reach_lower_for_cuda`"""
    (height, width), rows = STRIDED_BLOCK, plain.shape[0]

    def views(operands, tile):
        del tile
        x_gmem, table_gmem, w_gmem, _ = operands

        def entries(step):
            return (rings.Rows(table_gmem.at[:, 0], step * height, (0,), 1) if at is None
                    else rings.Rows(table_gmem, at, (0,), 1))

        return {"x": (x_gmem, entries), "w": (w_gmem, lambda step: (0, step))}

    blocks = {"x": ((height, width), jnp.bfloat16), "w": ((rows, height), jnp.bfloat16)}
    kernel = gathered_kernel(blocks, ("x",), (plain.shape[1] // height,), views, (rows, width), stages=2,
                             out=jax.ShapeDtypeStruct((rows, width), jnp.float32), stored=True,
                             name="strided_gathers")
    return kernel(tokens, table, plain)


STRIDED_BLOCK = (64, 64)
"""`_strided_gathers`' gathered step: 64 rows, a tcgen05 product's least depth (eight 8-row tiles over the
issuing warpgroup's load warps)."""


def a_gathered_ring_reads_a_strided_tables_entries() -> None:
    """`_strided_gathers` on Blackwell, the only GPU where its load warps run: column zero at stride two
    gathers each step's own token's rows."""
    (height, width), steps, rows = STRIDED_BLOCK, 2, 128
    table = np.concatenate([np.tile([0, 1], (height, 1)), np.tile([1, 0], (height, 1))]).astype(np.int32)

    def gathered(tokens, plain):
        return _strided_gathers(tokens, jnp.asarray(table, jnp.int32), plain)

    def first(tokens, plain):
        return jnp.dot(plain, tokens[jnp.asarray(table[:, 0], jnp.int32)], preferred_element_type=jnp.float32)

    def draw(seed):
        rng = np.random.default_rng([seed, 9])
        return (rng.normal(size=(2, width)).astype(jnp.bfloat16),
                rng.normal(size=(rows, steps * height)).astype(jnp.bfloat16))

    with generation.assumed("sm100"):
        assert_as_exact(gathered, jax.jit(first), draw, "a gathered ring over a strided table", seeds=SEEDS,
                        truth_fn=lambda tokens, plain: plain @ tokens[jnp.asarray(table[:, 0], jnp.int32)])


KERNEL_GRADIENT_TILES = {"sm90": tiling.Tiles(128, 128, 64, 2, 1, warpgroups=2, family='wgmma'),
                         "sm100": tiling.Tiles(128, 128, 64, 4, 1, family='tcgen05')}
"""A gathered kernel gradient's tile on each family whose producer gathers its rings' rows: Hopper's
producer warpgroup's cp.async gathers and Blackwell's load warp's TMA four-row gathers (row 1376)."""


def a_gathered_kernel_gradient_is_its_gathered_rows_gradient(interpret=False, splits: int = 1,
                                                            tiles: tiling.Tiles | None = None) -> tuple:
    """`mosaic_tgmm.tgmm`'s `gather` (row 1376), the tokens a mixture of experts' slots read and a
    scattered product's cotangent at its slots; integers, every sum exact. Its tokens, cotangent, table."""
    from reference_error import ahead_arm

    tiles = dataclasses.replace(tiles or KERNEL_GRADIENT_TILES["sm90"], splits=splits)
    sizes = np.asarray([70, 0, 129, 51], np.int32)
    # NumPy's, as a site's draws are: a GPU tier's prepare computes on no device.
    rng = np.random.default_rng(11)
    tokens = rng.integers(-3, 4, size=(200, 256)).astype(jnp.bfloat16)
    table = rng.permutation(np.concatenate([np.arange(150), rng.integers(0, 200, 107)])).astype(np.int32)
    cotangent = rng.integers(-3, 4, size=(257, 128)).astype(jnp.bfloat16)
    slots = rng.permutation(257).astype(np.int32)
    gradient = functools.partial(mosaic_tgmm.tgmm, group_sizes=sizes, tiles=tiles, out_dtype=jnp.float32,
                                 multiprocessors=4 if interpret else 132, interpret=interpret)

    def gathered(rows, columns, *tables):
        return gradient(rows, columns, gather=(*tables, None)[:2])

    # Each program compiled in a tier's prepare (`ahead_arm`), one a label.
    for name, tables, rows, columns in (("tokens", (table,), tokens[table], cotangent),
                                        ("both", (table, slots), tokens[table], cotangent[slots])):
        label = f"a gathered kernel gradient of {name}: {splits} splits"
        found = ahead_arm(jax.jit(gathered), label)(tokens, cotangent, *tables)
        expected = ahead_arm(jax.jit(gradient), f"{label}, gathered first")(rows, columns)
        np.testing.assert_array_equal(np.asarray(found), np.asarray(expected))
    return tokens, cotangent, table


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
    named = generation.chosen(**{choice: "mosaic"})
    with generation.assumed("sm100"), named, generation.routes() as routes:
        got = jax.jit(lambda: product(tokens, matrices, blocks, out_dtype=jnp.float32, interpret_on_cpu=True,
                                      gather=table))()
        expected = jax.jit(lambda: product(gathered, matrices, blocks, out_dtype=jnp.float32,
                                           interpret_on_cpu=True))()
    assert {route.kernel for route in routes if route.choice == choice} == {"mosaic"}, routes
    np.testing.assert_array_equal(np.asarray(got), np.asarray(expected))
    held = form.quantized(jnp.asarray(rng.normal(size=(384, 256)), jnp.float32), tiled=True)
    picks = jnp.asarray(rng.integers(0, 384, 512), jnp.int32)
    in_rows = formats.scales_in_rows(held.scales, formats.scale_extents(held))
    picked = dataclasses.replace(held, codes=held.codes[picks], scales=in_rows[picks], tiled=False)

    def planned(lhs, table):
        layouts = (formats.Laid.of(v.codes, v.codes.dtype, transpose=False) for v in (lhs, matrices))
        plan = gemm.scaled_plan(*layouts, blocks, interpret=True, dtypes=(jnp.float32,), whole=True,
                                gather=table)
        return plan(lhs, matrices)[0]

    for kernel in ("mosaic", "xla"):
        with generation.assumed("sm100"), generation.chosen(**{choice: kernel}):
            got, expected = (jax.jit(lambda lhs, table: product(lhs, matrices, blocks, out_dtype=jnp.float32,
                                                                interpret_on_cpu=True, gather=table))(*each)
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
    with generation.chosen(nvfp4_block="mosaic"):
        lowered_for(project, inputs, "sm103").compile()


def _walked(name: str, tiles: tiling.Tiles):
    """`mosaic_gpu._walked_rows` of 200 tokens of 128 at `tiles` on `name`'s family."""
    tokens = jnp.zeros((200, 128), jnp.bfloat16)
    family = pricing.family_of(tiles, tokens.dtype, generation.gpu_target(name))
    return functools.partial(mosaic_gpu._walked_rows, tokens, scatter=None, tiles=tiles, transpose_lhs=False,
                             dense=False, bounded=True, family=family, dtype=tokens.dtype)


def test_a_gathered_products_table_is_as_given_where_its_load_warps_bound_its_entries():
    """`mosaic_gpu._row_table`, the table a gathered product's producer reads. On Blackwell's load warps
    (`mosaic.Transport.bounds_entries`: a step's entries read within it, one past it at its last,
    `rings.Rows.window`), a table stated in range (`Gather.in_range`) as given, its slots' quotients the
    load warps', any other's rows normalized, neither extended but where it holds fewer entries than a
    tile's rows. A producer indexing plain loads at its entries (Hopper's cp.async: read past a table, which
    no TMA bounds, a GH200 faulted, CUDA_ERROR_ILLEGAL_ADDRESS), and an interpreted launch, whose slices
    clamp rather than read past, read it extended to every tile its schedule walks (`row_tiles.row_extent`),
    the rows formed of a compiled one's."""
    order = jnp.arange(256 * 8, dtype=jnp.int32)[::8]
    blackwell = _walked("sm100", tiling.Tiles(128, 128, 64, 4, 1, family='tcgen05'))
    for gather, slots in ((Gather(order, 8, in_range=True), 8), (order // 8, 1)):
        _, read, _, m, extent, _ = blackwell(gather, interpret=False)
        assert (read.table.shape[0], read.slots, m < extent) == (256, slots, True)
    _, read, _, _, _, _ = blackwell(order[:8] // 8, interpret=False)
    assert read.table.shape[0] == 128
    hopper = _walked("sm90", tiling.Tiles(128, 128, 64, 2, 1, warpgroups=2, family='wgmma'))
    for interpret, slots in ((False, 1), (True, 8)):
        _, read, _, m, extent, _ = hopper(Gather(order, 8, in_range=True), interpret=interpret)
        assert (read.table.shape[0], read.slots) == (extent, slots) and extent > m


def _kernel_loads(jaxpr) -> int:
    """The copies into shared memory (`copy_gmem_to_smem`) `jaxpr`'s programs issue and the operands their
    inline Mosaic GPU loads take (`inline_mgpu`: a gather's, a bounded one's count of rows among them), at
    any depth: a kernel's, a branch's, a loop's."""
    from jax.extend import core as jcore

    return (sum((eqn.primitive.name == "copy_gmem_to_smem")
                + (len(eqn.invars) if eqn.primitive.name == "inline_mgpu" else 0) for eqn in jaxpr.eqns)
            + sum(map(_kernel_loads, jcore.subjaxprs(jaxpr))))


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


