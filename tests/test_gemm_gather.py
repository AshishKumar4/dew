"""The GEMM template's gathered rows (row 1376): a grouped product whose rows are read from the tokens where a
table says, a mixture of experts' sort fused into the rows' loads (`mosaic_gpu.gmm`'s `gather`), and a kernel
gradient's operands read so (`mosaic_gpu.tgmm`'s)."""

import dataclasses
import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from gathered_walks import gathered_kernel
from generation_support import cublas_compiled
from map_judge import marked_seeds
from reference_error import assert_as_exact

from dew.nn.kernels import formats, gemm, generation, grouped_matmul, tuning
from dew.nn.kernels.templates import product, rings
from dew.nn.kernels.templates.gemm import mosaic_gpu, pricing, row_tiles, tiling
from dew.nn.kernels.templates.hooks import Hook, Side

SEEDS = 8
"""The gathered product's check-1 seeds, the template's grouped products' count."""

SIGNED_ENTRIES = np.asarray([-1, -200, 199, 230], np.int32)
"""Table entries of 200 tokens a gather reads as `lhs[gather]` reads them (`mosaic_gpu._row_table`): the last
token from the end, the first, the last, and past the last (clipped)."""


def a_gathered_product_is_on_par(interpret: bool = False, *, paired: bool = False, scattered: bool = False,
                                 pinned: bool = True, cublas: bool = False):
    """A grouped product whose rows are gathered from the tokens by a table (`gmm`'s `gather`: a MoE's sort
    fused into the rows' loads, row 1376), its groups ragged, one empty, rows past them, a token read by
    several slots and some by none, through the template named (`gemm.gemm`, `grouped_matmul` chosen `mosaic`:
    the product the call's precision declares, its sums promoted where it asks for them) at a pinned
    cooperative tile (`tuning.pinned`) or, not `pinned`, the tile it derives, on par with the arm Dew's
    selector runs for the same call where the template is not taken (check 1: `grouped_matmul` chosen `xla`,
    the gathered rows' ragged dot), from float64: on this GPU (test_gpu_gemm's cell, the producer's cp.async
    gather), or interpreted (`interpret`); `paired`, a second matrix's product beside it; `scattered`, each
    row stored at its entry of a permutation (`gmm`'s `scatter`: the MoE's un-permute fused into the stores).
    Called through `mosaic_gpu.gmm` itself, the tile summed its products in the tensor cores' running sum
    whatever the precision asked: 1.658x the reference at the suite's highest precision on a GH200 (M-EM-19),
    as summed through gemm.gemm its error is the reference's. `cublas`, at the default precision on a Hopper
    (a user's process's cells): the template's default form, warpgroup MMA's running sum as cuBLAS's own, is
    held to cuBLAS on the same inputs by the library arm (testing.md's library arm, row 5491:
    parity with cuBLAS), within 1.5 of the larger of the reference's error and
    cuBLAS's: XLA's default product there is a Triton fusion on mma.sync, whose running sum the template's
    read 1.658 times the error of (M-EM-19c), where cuBLAS's equals the template's."""
    tiles = tiling.Tiles(128, 128, 64, 2, 1, warpgroups=2, family='wgmma')
    # NumPy's, formed on no device: a GPU tier's prepare computes on none (its default a compile-only GPU's).
    sizes, depth = np.asarray([70, 0, 129, 51], np.int32), 128
    # A pair summed apart (into fp32 above the default precision) carries four accumulators, which the
    # cooperative 128 x 128 tile's threads spill (the compile gate's "paired forward exact fp32"; 324 bytes
    # on a GH200, M-EM-19c): a pin of it is refused, and its 128 x 64 holds them.
    apart = paired and product.declared(jnp.bfloat16, None, outputs=(jnp.float32,)).promoted
    refused, tiles = (tiles, dataclasses.replace(tiles, block_n=64)) if apart else (None, tiles)

    def draw(seed):
        rng = np.random.default_rng(seed)
        tokens = rng.normal(size=(200, depth)).astype(jnp.bfloat16)
        table = rng.permutation(np.concatenate([np.arange(150), rng.integers(0, 200, 102),
                                                SIGNED_ENTRIES])).astype(np.int32)
        matrices = (rng.normal(size=(2, 4, depth, 256)) / np.sqrt(depth)).astype(jnp.bfloat16)
        slots = rng.permutation(256).astype(np.int32)
        return tokens, table, matrices, slots

    def through(kernel, pin=tiles if pinned else None):
        def run(tokens, table, matrices, slots):
            # The call through Dew's selector (`grouped_matmul` chosen `kernel`): the template's at the pinned
            # tile, or XLA's ragged dot of the gathered rows as they are (bf16 products summed into fp32), its
            # rows stored at their slots; the float64 truth XLA's over the gate's widened draws.
            wide = jnp.promote_types(tokens.dtype, jnp.float32)
            pins = {} if pin is None else {grouped_matmul.MosaicGmm: pin}
            with generation.chosen(grouped_matmul=kernel), tuning.pinned(pins):
                outs = gemm.gemm(tokens, matrices[0], sizes, out_dtype=wide,
                                 out_dtypes=(wide,) * 2 if paired else None,
                                 paired=matrices[1] if paired else None, gather=table,
                                 scatter=slots if scattered else None, interpret_on_cpu=interpret)
            return jnp.stack(outs) if paired else outs
        return run

    def by_cublas(tokens, table, matrices, slots):
        # cuBLAS's GEMM of each group's gathered rows by its matrix into fp32 (XLA's dot, its Triton GEMMs
        # off: `generation_support.cublas_compiled`; on a Hopper XLA calls it through cuBLASLt,
        # `__cublas$lt$matmul`), the groups' rows and the unrouted rows' zeros placed as the product places
        # them, its rows stored at their slots: no arithmetic past the library's.
        rows = tokens[table]
        firsts = np.concatenate([[0], np.cumsum(np.asarray(sizes))])

        def product(matrices):
            parts = [jnp.dot(rows[first:last], matrix, preferred_element_type=jnp.float32)
                     for first, last, matrix in zip(firsts[:-1], firsts[1:], matrices, strict=True)]
            out = jnp.concatenate([*parts, jnp.zeros((rows.shape[0] - firsts[-1], 256), jnp.float32)])
            return jnp.zeros_like(out).at[slots].set(out) if scattered else out

        return jnp.stack([product(matrices[0]), product(matrices[1])]) if paired else product(matrices[0])

    library = ({'library_fn': cublas_compiled(by_cublas, "__cublas$lt$matmul"), 'library_row': 5491,
                'library_leaves': ("",)} if cublas else {})
    if refused is not None and pinned:
        with pytest.raises(tuning.Unpinnable):
            jax.eval_shape(through("mosaic", refused), *draw(0))
    # One site a variant: a store of compiled truths holds one site a label.
    variant = " ".join(name for name, on in (("paired", paired), ("scattered", scattered), ("pinned", pinned),
                                             ("cublas", cublas)) if on)
    with tuning.seen() as launches:
        assert_as_exact(jax.jit(through("mosaic")), jax.jit(through("xla")), draw,
                        f"a gathered grouped product: {variant or 'derived'}", seeds=SEEDS,
                        truth_fn=through("xla"), **library)
    taken = [observed.config for observed in launches if type(observed.op) is grouped_matmul.MosaicGmm]
    assert taken and all(config == tiles for config in taken) if pinned else taken, taken


def _strided_gathers(tokens, table, plain, at: int | None = None):
    """`plain @ tokens[table[:, 0]]` a step of `STRIDED_BLOCK`'s rows at a time through a Blackwell's
    gathered ring (`gathered_walks.gathered_kernel`), its table's column zero the ring's (`rings.Rows` over a
    view of stride two): one tile; or, `at` given, every step's rows those of a flat `table` from entry `at`
    (a Python int, past int32's reach where the table is:
    `test_a_gathered_rings_steps_past_int32s_reach_lower_for_cuda`)."""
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
    """A Blackwell's gathered ring (`gathered.Committed`: its load warps' gathers, each step's table entries
    read a step ahead) whose table is column zero of a row-major int32 `[128, 2]` table, the first step's
    rows `[0, 1]` and the second's `[1, 0]` (a view of stride two, `_strided_gathers`): the first step
    gathers token 0's rows, the second token 1's. Two steps of 64 gathered rows times a plain block, on par
    with the product of its rows gathered first (check 1); entries read at stride one gather the other token's
    for half the rows (base review ae8a242ed F1), and the first step's entries read again for the second
    gather token 0's (base review 51d5c0f0a F2). On this GPU (test_gpu_gemm's Blackwell cell): its load
    warps' code runs on none other."""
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
    """A kernel gradient's gathered operands (`mosaic_gpu.tgmm`'s `gather`, row 1376: the tokens a mixture of
    experts' slots read, and a scattered product's cotangent at its slots), bitwise the same tile's gradient
    of the rows gathered first, the tokens' rows alone and both operands', its groups ragged, one empty, rows
    past them, its depth split or not, at 257 rows (a table padded to whole steps, an ungathered operand to
    8 rows), at `tiles` (Hopper's by default; `KERNEL_GRADIENT_TILES`). Integers, every sum exact. Its
    tokens, cotangent and table."""
    from reference_error import ahead_arm

    tiles = dataclasses.replace(tiles or KERNEL_GRADIENT_TILES["sm90"], splits=splits)
    sizes = np.asarray([70, 0, 129, 51], np.int32)
    # NumPy's, as a site's draws are: a GPU tier's prepare computes on no device.
    rng = np.random.default_rng(11)
    tokens = rng.integers(-3, 4, size=(200, 256)).astype(jnp.bfloat16)
    table = rng.permutation(np.concatenate([np.arange(150), rng.integers(0, 200, 107)])).astype(np.int32)
    cotangent = rng.integers(-3, 4, size=(257, 128)).astype(jnp.bfloat16)
    slots = rng.permutation(257).astype(np.int32)
    gradient = functools.partial(mosaic_gpu.tgmm, group_sizes=sizes, tiles=tiles, out_dtype=jnp.float32,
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


def a_blackwells_gathered_product_is_its_gathered_rows_product(interpret_on_cpu: bool = False):
    """A gathered, scattered grouped product on a Blackwell GPU (row 1376): tcgen05's bundle takes it (its
    load warp's TMA four-row gathers, `gathered.Committed`), its value bitwise the product of the rows
    gathered first and put at their slots after; and its kernel gradient's tables on the template too (row
    4852: mma.sync's consumer-fed rings, their loading consumer gathering each step's rows, `gathered.Ring`),
    bitwise the gradient of the rows gathered first. Integers, every sum exact."""

    rng = np.random.default_rng(13)
    tokens = jnp.asarray(rng.integers(-1, 2, size=(200, 256)), jnp.bfloat16)
    matrices = jnp.asarray(rng.integers(-1, 2, size=(3, 256, 256)), jnp.bfloat16)
    table = jnp.asarray(rng.permutation(np.concatenate([rng.integers(0, 200, 380), SIGNED_ENTRIES])),
                        jnp.int32)
    slots = jnp.asarray(rng.permutation(384), jnp.int32)
    cotangent = jnp.asarray(rng.integers(-1, 2, size=(384, 256)), jnp.bfloat16)
    sizes = jnp.asarray([128, 0, 200], jnp.int32)
    options = {"out_dtype": jnp.bfloat16, "precision": "default", "interpret_on_cpu": interpret_on_cpu}
    # The template's launch named, its product at tcgen05's tile (`tuning.pinned`, a pin its legality checks).
    tile = tiling.Tiles(128, 128, 64, 4, 1, family='tcgen05')
    with generation.chosen(grouped_matmul="mosaic"), tuning.pinned({grouped_matmul.MosaicGmm: tile}):
        got = jax.jit(lambda: gemm.gemm(tokens, matrices, sizes, gather=table, scatter=slots, **options))()
        apart = jax.jit(lambda: gemm.gemm(tokens[table], matrices, sizes, **options))()
    np.testing.assert_array_equal(np.asarray(got), np.asarray(jnp.zeros_like(apart).at[slots].set(apart)))
    gradient = {**options, "out_dtype": jnp.float32}
    with generation.chosen(grouped_matmul="mosaic"):
        got = jax.jit(lambda: gemm.gemm_t(tokens, cotangent, sizes, gather=(table, slots), **gradient))()
    expected = jax.jit(lambda: gemm.gemm_t(tokens[table], cotangent[slots], sizes, **gradient))()
    np.testing.assert_array_equal(np.asarray(got), np.asarray(expected))


@pytest.mark.parametrize("format_", ["mxfp8", "nvfp4"])
def test_a_blackwells_gathered_block_scaled_product_gathers_its_scales_by_its_table(format_):
    """A gathered block-scaled product on an sm100, interpreted (row 4851: `mxfp8_product`'s and
    `nvfp4_block_product`'s `gather`): its codes read where they lie by tcgen05's gather and its rows' block
    scales by the same table, bitwise the product of the operand gathered first (codes and scales), its
    groups whole 128-row blocks, one empty."""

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


def test_a_gathered_products_table_covers_every_tile_its_schedule_walks():
    """A gathered product's table, on a family whose loads past the rows are bounded (wgmma's TMA, compiled),
    still extends to every row its schedule's tiles walk (`row_tiles.row_extent`): the producer's threads
    read a tile's entries by plain loads, which no TMA bounds; read past it, a GH200 faulted
    (CUDA_ERROR_ILLEGAL_ADDRESS, FS-4346-base-sm90)."""
    tiles = tiling.Tiles(128, 128, 64, 2, 1, warpgroups=2, family='wgmma')
    table = jnp.zeros((256,), jnp.int32)
    tokens = jnp.zeros((200, 128), jnp.bfloat16)
    family = pricing.family_of(tiles, tokens.dtype, generation.gpu_target("sm90"))
    _, gathered, _, m, extent, _ = mosaic_gpu._walked_rows(tokens, table, None, tiles, transpose_lhs=False,
                                                        dense=False, bounded=True, family=family,
                                                        dtype=tokens.dtype)
    assert gathered.shape[0] == extent == row_tiles.row_extent(m, tiles.block_m) > m


_LAYER_SIZES = (70, 0, 129, 57)
"""The gathered stacked layer's groups (`_gathered_layer`): ragged, one empty."""


def _normed(x, inv_rms, weight):
    return x * inv_rms[:, None] * weight[None, :]


def _swiglu(gate, up):
    return jax.nn.silu(gate) * up


def _gathered_layer(tokens, sizes, table, inv_rms, weight, gate_w, up_w, **options):
    """The second stacked layer's gate|up over `tokens`' rows at `table`, normed by their inverse RMS and the
    norm's weight in the prologue and SwiGLU in the epilogue (`gemm.gemm`, row 5391)."""
    return gemm.gemm(tokens, gate_w, sizes, paired=up_w, layer=jnp.int32(1), gather=table,
                     prologue=Hook(_normed, (Side(inv_rms, ("rows",)), Side(weight, ("depth",)))),
                     epilogue=Hook(_swiglu),
                     out_dtype=jnp.bfloat16, **options)


@pytest.mark.check1_shards(seeds=8, per_task=4)
@pytest.mark.parametrize("gpu", ["sm90", "sm100"])
def test_gathered_prologued_paired_stacked_layer_runs_fused(gpu: str, request):
    """A gathered, prologued, paired, stacked-layer grouped GEMM (`#5391`: scanned MoE gate|up over a
    normalized/scaled token stream) runs inside the one Mosaic mainloop on Hopper `sm90` and Blackwell
    `sm100`, interpreted, and holds check 1 forward + VJP. Its draws run in map tasks of 4: with the compile
    below in one test they took 126 s on sm100, past the group target (row 12639)."""
    sizes = jnp.asarray(_LAYER_SIZES, jnp.int32)
    rows = sum(_LAYER_SIZES)

    def draw(seed):
        rng = np.random.default_rng(5391 + seed)
        table = jnp.asarray(rng.integers(0, 192, rows), jnp.int32)
        return (jnp.asarray(rng.normal(size=(192, 128)) / 8, jnp.bfloat16), table,
                jnp.asarray(rng.uniform(0.5, 1.5, size=(rows,)), jnp.float32),
                jnp.asarray(rng.uniform(0.7, 1.3, size=(128,)), jnp.bfloat16),
                jnp.asarray(rng.normal(size=(2, 4, 128, 256)) / 16, jnp.bfloat16),
                jnp.asarray(rng.normal(size=(2, 4, 128, 256)) / 16, jnp.bfloat16),
                jnp.asarray(rng.normal(size=(rows, 256)) / 8, jnp.bfloat16))

    def run_dew(tokens, table, inv_rms, weight, gate_w, up_w, cotangent):
        def fn(t, r, w, gw, uw):
            return _gathered_layer(t, sizes, table, r, w, gw, uw, interpret_on_cpu=True)

        with generation.assumed(gpu):
            out, pull = jax.vjp(fn, tokens, inv_rms, weight, gate_w, up_w)
            return out, *pull(cotangent)

    def run_plain(tokens, table, inv_rms, weight, gate_w, up_w, cotangent, *, wide=jnp.float32):
        def fn(t, r, w, gw, uw):
            x = _normed(t[table].astype(wide), r.astype(wide), w.astype(wide)).astype(
                wide if wide == jnp.float64 else t.dtype).astype(wide)
            grp = jnp.repeat(jnp.arange(4), sizes, total_repeat_length=rows)
            g = jnp.einsum("rk,rkn->rn", x, gw[1].astype(wide)[grp])
            u = jnp.einsum("rk,rkn->rn", x, uw[1].astype(wide)[grp])
            out = _swiglu(g, u)
            return out if wide == jnp.float64 else out.astype(jnp.bfloat16)
        out, pull = jax.vjp(fn, tokens, inv_rms, weight, gate_w, up_w)
        return out, *pull(cotangent.astype(out.dtype))

    t0, tbl0, r0, w0, gw0, uw0, _ = draw(0)
    # Its route read from a trace (`generation.routes`), no program compiled beside the checked ones.
    with generation.assumed(gpu), generation.chosen(grouped_matmul="mosaic"), generation.routes() as seen:
        jax.make_jaxpr(functools.partial(_gathered_layer, interpret_on_cpu=True))(t0, sizes, tbl0, r0, w0,
                                                                                  gw0, uw0)
    assert any(r.kernel == "mosaic" for r in seen), seen
    assert_as_exact(jax.jit(run_dew), jax.jit(run_plain), draw, "gathered+prologue+paired+layer",
                    seeds=marked_seeds(request), truth_fn=functools.partial(run_plain, wide=jnp.float64))


@pytest.mark.parametrize("depth", [512, 511], ids=["whole", "padded"])
def test_a_refused_gathered_tile_leaves_its_launch_a_config_it_takes(depth):
    """A gathered paired product on an H100 (an MoE gate/up, 512 tokens gathered to 1024 rows over two
    experts, its gated epilogue's three outputs) whose tile a compile refused spilling, and the first rungs of
    its producer's ladder too (`producers.rungs`), each modelled past its consumers' budget: the launch still
    offers a config no compile refused and its launch takes, the tile refused where its ladder settles on a
    rung it does not take, at a depth its tiles divide and at one they pad (train 1286, row 12972: the
    refused tile offered again, its offer refused, the call Exhausted)."""
    from dew.nn.activations import gated_hook, rounded_gated
    from dew.nn.kernels.templates import report
    from dew.nn.kernels.templates.gemm import producers

    bf16 = jnp.bfloat16
    sizes = jnp.asarray([512, 512], jnp.int32)
    table = jnp.arange(1024, dtype=jnp.int32) % 512

    epilogue = Hook(rounded_gated(gated_hook("swiglu"), bf16))

    def paired(tokens, first, second):
        return gemm.gemm(tokens, first, sizes, compute=bf16, out_dtype=bf16, out_dtypes=(bf16,) * 3,
                         paired=second, gather=table, epilogue=epilogue)

    shapes = (jax.ShapeDtypeStruct((512, depth), bf16), jax.ShapeDtypeStruct((2, depth, 512), bf16),
              jax.ShapeDtypeStruct((2, depth, 512), bf16))
    with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"), tuning.seen() as launches:
        jax.make_jaxpr(paired)(*shapes)
    [ba] = [observed.arguments for observed in launches
            if observed.arguments.arguments.get("paired") is not None
            and not observed.arguments.arguments.get("trans_rhs")]
    op = ba.op
    assert isinstance(op, grouped_matmul.MosaicGmm), op
    with generation.assumed("sm90"), report.refusals():
        target = generation.gpu_target()
        tile = op.derived(ba, target)
        identity = report._identity(op, ba, target)
        report.refuse([(identity, tile, frozenset({op.KERNEL}))])
        rungs = list(producers.rungs(op, ba, tile, target))[:3]
        assert rungs, "a gathered tile's producer steps"
        report.refuse([(identity, rung, frozenset({op.KERNEL})) for rung in rungs])
        refused = [tile, *rungs]
        offered = op.remaining(ba)
        assert offered is not None and offered not in refused and op.legal(ba, offered, target), offered


def _routed(rows, matrix, *, routes=2, **options):
    """`rows`' first token read by `routes` routes of one group of a gathered projection by `matrix`."""
    return gemm.gemm(rows, matrix, jnp.asarray([routes], jnp.int32),
                     gather=jnp.zeros((routes,), jnp.int32), **options)


def test_a_gathered_rows_second_derivative_sums_its_routes_wide():
    """A bf16 row of 2 read by two routes of a gathered projection whose bf16 prologue is 1.5 x^2, their
    output cotangents 256 and -255.5 times a unit matrix: the gradient's derivative along the row (forward
    over reverse, a JVP of the gradient) is the routes' curvature summed wide, (256 - 255.5) 3 = 1.5, where a
    program rounding each route's at its product and its prologue first reads 768 - 768 = 0 (row 13588)."""
    tokens = jnp.full((1, 64), 2.0, jnp.bfloat16)
    matrix = jnp.zeros((1, 64, 64), jnp.bfloat16).at[0, 0, 0].set(1.0)
    cotangent = jnp.zeros((2, 64), jnp.float32).at[:, 0].set(jnp.asarray([256.0, -255.5]))
    direction = jnp.zeros_like(tokens).at[0, 0].set(1.0)

    def loss(rows):
        out = _routed(rows, matrix, prologue=Hook(lambda x: x * x * 1.5), compute=jnp.bfloat16,
                      out_dtype=jnp.float32)
        return jnp.sum(out * cotangent)

    assert float(jax.jvp(jax.grad(loss), (tokens,), (direction,))[1][0, 0]) == 1.5


def test_a_gathered_calls_tangent_is_its_typed_programs():
    """A gathered bf16 call's forward-mode tangent is its typed program's (rows 13588, 15757's review): a
    prologue reading its operand's dtype differentiated at the compute dtype the forward calls it in (x times
    2 in bf16, 3 in any other: 2); an fp32 master matrix of 1 + 2^-9 rounded to bf16 as the forward
    multiplies it (1); the rows' and the matrix's terms summed before one rounding into a bf16 output (a row
    (1, 1) along (-1, 0), a column (1, 0) along (1, 2^-9): 2^-9, where each term rounded apart cancels to 0);
    a prologue derivative through an opaque callback or a bitcast chain, the identity (1); and an epilogue's
    boolean output's tangent its float0."""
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

    # A prologue derivative through an opaque callback (its result types fixed) or a bitcast chain (its
    # shapes read its operands' widths): the identity's 1, not an error.
    def through_callback(x):
        return lambda dx: jax.pure_callback(np.asarray, jax.ShapeDtypeStruct(dx.shape, dx.dtype), dx)

    def through_bits(x):
        def identity(dx):
            bits = jax.lax.bitcast_convert_type(dx, jnp.uint16).astype(jnp.uint32) << 16
            return jax.lax.bitcast_convert_type(bits, jnp.float32).astype(dx.dtype)
        return identity

    for jvp in (through_callback, through_bits):
        def routed(rows, jvp=jvp):
            return _routed(rows, unit, prologue=Hook(lambda x: x), prologue_jvp=jvp, compute=jnp.bfloat16,
                           out_dtype=jnp.float32)

        _, moved = jax.jvp(routed, (row,), (along,))
        assert float(moved[0, 0]) == 1.0, jvp.__name__

    def signed(acc):
        return acc, acc > 0

    out, moved = jax.jvp(lambda rows: _routed(rows, unit, epilogue=Hook(signed), compute=jnp.bfloat16,
                                              out_dtypes=(jnp.float32, jnp.bool_), out_dtype=jnp.float32),
                         (row,), (along,))
    assert (float(moved[0][0, 0]), moved[1].dtype, bool(out[1][0, 0])) == (1.0, jax.dtypes.float0, True)


