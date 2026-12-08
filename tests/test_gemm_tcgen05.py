"""The GEMM template's shared mainloop (`mosaic_gpu.gmm`) on Blackwell's tcgen05 (`mosaic_sm100.RINGS`, the
fold of the old Blackwell GEMM mainloop into it, template push piece 7, and its two-CTA pair,
`mosaic_sm100.PAIR`): interpreted as an sm100 on a CPU, compiled for a compile-only B200, and run on a B200 or
a B300 itself (tests/test_gpu_gemm.py's cells)."""


import dataclasses
import functools

import fla_gdn_support as support
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import COMPILES_ON_CPU, INTERPRETS
from reference_error import assert_as_exact

from dew.nn.kernels import gemm, generation, grouped_launch, grouped_matmul, tuning
from dew.nn.kernels.templates.gemm import mosaic_gpu, mosaic_tgmm, tiling
from dew.nn.kernels.templates.gemm.hooks import ColumnLocal
from dew.nn.kernels.templates.hooks import Hook

TILE = tiling.Tiles(128, 128, 64, 4, 1, family='tcgen05')
"""A legal tcgen05 tile of every product `_on_tcgen05` pins (`tuning.pinned`): a CTA's 128 rows by 128
columns, four 64-deep stages."""


TILES = (tiling.Tiles(128, 128, 64, 2, 1, family='tcgen05'),
         tiling.Tiles(128, 256, 64, 3, 2, family='tcgen05'))
"""A tile of each accumulator width, its accumulators within the 512 columns of tensor memory, its ring within
a B200's shared memory beside two outputs' staging (four stages asked past it, row 4449)."""


DEEP = (tiling.Tiles(128, 128, 64, 6, 1, family='tcgen05'),
        tiling.Tiles(128, 64, 64, 8, 1, family='tcgen05'))
"""The compile-ahead step's two spilling pins (row 5358): the deepest ring a 128-column tile's shared memory
holds, which spilled while its epilogue read every tensor-memory chunk at once, and
an eight-slot ring, whose kernel gradient spilled the predicate file (P2R, STL) holding a predicate a slot
past a thread's seven (`test_an_eight_slot_kernel_gradient_compiles_within_its_predicates`)."""


PAIRED = tiling.Tiles(128, 128, 64, 4, 1, cluster=2, family='tcgen05.pair')
"""A pair of CTAs' tile (`mosaic_sm100.PAIR`: 256 x 256, each CTA's accumulators its 128 rows by the pair's
256 columns). Mosaic GPU's interpreter models no collective tcgen05 product, so it is compiled here and run
on a B200 (and in nvgpu-lean's simulator) alone."""


def _on_tcgen05(*, interpret: bool) -> None:
    """The shared GEMM mainloop (`mosaic_gpu.gmm`) on tcgen05's bundle (`mosaic_sm100.RINGS`), the template's
    launch named and tcgen05's tile pinned (`TILE`), over integers from -1 to 1 at a depth of 256 (every sum
    at most 256, which a bf16 output holds exactly): a grouped forward, a grouped input gradient (its matrix
    read transposed) and a dense forward, each exactly numpy's; a grouped kernel gradient, its stages
    rewritten by a role of their own, and a dense one into bf16 and into fp32, its stages read as loaded (row
    5209), each exactly numpy's too. Interpreted as an sm100 on a CPU, or run on the Blackwell GPU itself."""
    sizes = jnp.asarray([128, 200, 56], jnp.int32)
    starts = np.cumsum([0, *np.asarray(sizes)])

    def ints(key, shape):
        return jax.random.randint(jax.random.key(key), shape, -1, 2).astype(jnp.bfloat16)

    x, w, dy = ints(0, (384, 256)), ints(1, (3, 256, 256)), ints(2, (384, 256))

    def grouped(lhs, matrices):
        return np.concatenate([np.asarray(lhs[starts[g]:starts[g + 1]], np.float32)
                               @ np.asarray(matrices[g], np.float32) for g in range(3)])

    def summed(lhs, rhs, sizes, **options):
        return gemm.gemm(lhs, rhs, sizes, out_dtype=jnp.bfloat16, precision="default",
                         interpret_on_cpu=interpret, **options)

    calls = {
        "grouped forward": (lambda: summed(x, w, sizes), grouped(x, w)),
        "grouped input gradient": (lambda: summed(dy, w, sizes, transpose_rhs=True),
                                   grouped(dy, jnp.swapaxes(w, 1, 2))),
        "dense forward": (lambda: summed(x, w[0], None),
                          np.asarray(x, np.float32) @ np.asarray(w[0], np.float32)),
    }
    # tcgen05's tile named for every launch (`tuning.pinned`, a pin its legality checks), the template's
    # launch named for the product.
    pinned = {grouped_matmul.MosaicGmm: TILE, grouped_matmul.MosaicTgmm: TILE}
    with generation.chosen(grouped_matmul="mosaic"), tuning.pinned(pinned):
        for name, (call, expected) in calls.items():
            np.testing.assert_array_equal(np.asarray(jax.jit(call)(), np.float32), expected, err_msg=name)
        got = np.asarray(jax.jit(lambda: gemm.gemm_t(x, dy, sizes, out_dtype=jnp.float32, precision="default",
                                                     interpret_on_cpu=interpret))())
        expected = np.stack([np.asarray(x[starts[g]:starts[g + 1]], np.float32).T
                             @ np.asarray(dy[starts[g]:starts[g + 1]], np.float32) for g in range(3)])
        np.testing.assert_array_equal(got, expected, err_msg="kernel gradient")
        # 256 rows: every sum at most 256, which a bf16 output holds exactly.
        rows = 256
        for out_dtype in (jnp.bfloat16, jnp.float32):
            got = np.asarray(jax.jit(lambda out_dtype=out_dtype: gemm.gemm_t(
                x[:rows], dy[:rows], None, out_dtype=out_dtype, precision="default",
                interpret_on_cpu=interpret)[0])(), np.float32)
            expected = np.asarray(x[:rows], np.float32).T @ np.asarray(dy[:rows], np.float32)
            np.testing.assert_array_equal(got, expected, err_msg=f"dense kernel gradient into {out_dtype}")


def the_shared_mainloop_runs_exactly_on_blackwell():
    """`_on_tcgen05` on a B200 or a B300 itself (tests/test_gpu_gemm.py's cell)."""
    _on_tcgen05(interpret=False)


def biased(acc, bias):
    return acc + bias[None, :]


def scaled_rows(acc, scale):
    return acc * scale[:, None]


def doubled(acc):
    return acc, acc * 2


EPILOGUES = {
    "plain": ((), None, (jnp.bfloat16,)),
    "transposed": ((), None, (jnp.bfloat16,)),
    "bias": ((("bias", ("columns",)),), biased, (jnp.bfloat16,)),
    "row scale": ((("scale", ("rows",)),), scaled_rows, (jnp.float32,)),
    "two outputs": ((), doubled, (jnp.bfloat16, jnp.float32)),
}
"""Each case's epilogue side operands (drawn by name, with their launch axes), its epilogue and its output
dtypes: a column bias, a per-row scale and a mixed-dtype pair of outputs, which the fold's old Blackwell
mainloop's tests held."""


SIZES = (0, 70, 1, 129, 100, 0)


ROWS, DEPTH, WIDTH = 307, 128, 512


DRAWN = ("x", "w", "bias", "scale")


SEEDS = 8
"""Each site's declared draws (`reference_error.seeds_for` of the plain program on them)."""


def _draw(seed):
    rng = np.random.default_rng(seed)
    return (jnp.asarray(rng.normal(size=(ROWS, DEPTH)), jnp.bfloat16),
            jnp.asarray(rng.normal(size=(len(SIZES), DEPTH, WIDTH)) / np.sqrt(DEPTH), jnp.bfloat16),
            jnp.asarray(rng.normal(size=(WIDTH,)), jnp.float32),
            jnp.asarray(rng.uniform(0.5, 2.0, size=(ROWS,)), jnp.float32))


def _epilogued(case: str, tiles: tiling.Tiles, *, interpret: bool):
    """The shared mainloop at `tiles` running `case`'s epilogue (`EPILOGUES`), over every multiprocessor of
    the GPU (one, interpreted)."""
    sides, epilogue, dtypes = EPILOGUES[case]
    programs = tiles.cluster if interpret else generation.gpu_target().multiprocessors

    def run(*inputs):
        drawn = dict(zip(DRAWN, inputs, strict=True))
        w = jnp.swapaxes(drawn["w"], 1, 2) if case == "transposed" else drawn["w"]
        outs = mosaic_gpu.gmm(drawn["x"], w, jnp.asarray(SIZES, jnp.int32), tiles=tiles,
                              transpose_rhs=case == "transposed", out_dtype=dtypes[0],
                              multiprocessors=programs,
                              interpret=grouped_launch.INTERPRETED if interpret else False, epilogue=epilogue,
                              epilogue_operands=tuple(drawn[name] for name, _ in sides),
                              epilogue_axes=tuple(axes for _, axes in sides),
                              out_dtypes=dtypes if len(dtypes) > 1 else None)
        return outs if isinstance(outs, tuple) else (outs,)
    return run


def _plain(case: str, *, truth: bool = False):
    """The program the mainloop stands for: each group's rows times its matrix summed wide, the rows past the
    routed ones zero, the epilogue, each output rounded once (in float64 as truth)."""
    sides, epilogue, dtypes = EPILOGUES[case]

    def run(*inputs):
        drawn = dict(zip(DRAWN, inputs, strict=True))
        wide = jnp.promote_types(drawn["x"].dtype, jnp.float32)
        acc = jax.lax.ragged_dot(drawn["x"], drawn["w"].astype(drawn["x"].dtype), jnp.asarray(SIZES),
                                 preferred_element_type=wide)
        acc = jnp.where((jnp.arange(ROWS) < sum(SIZES))[:, None], acc, 0)
        if epilogue is not None:
            acc = epilogue(acc, *(drawn[name] for name, _ in sides))
        outs = acc if isinstance(acc, tuple) else (acc,)
        return tuple(out.astype(jnp.float64 if truth else dtype)
                     for out, dtype in zip(outs, dtypes, strict=True))
    return run


def tcgen05s_epilogues_hold_check_1_on_blackwell(case, tiles):
    """Each epilogue case compiled and run on a B200 or a B300 at `tiles`, a CTA's or a pair's (`PAIRED`),
    over every multiprocessor, where the interpreter's synchronization is the hardware's: as exact as the
    plain program from float64 truth (tests/test_gpu_gemm.py's cells)."""
    assert_as_exact(jax.jit(_epilogued(case, tiles, interpret=False)), jax.jit(_plain(case)), _draw,
                    f"{case} at {tiles} on Blackwell", seeds=SEEDS, truth_fn=_plain(case, truth=True))


def _pair_gradient(out_dtype, *, k_major: bool = False, rows: int = 4096, depth: int = 1024,
                   width: int = 1024):
    """The dense kernel gradient (`mosaic_tgmm.tgmm`, x^T dy over `rows`) on a pair's tile (`PAIRED`): each
    CTA its 128 of the pair's 256 depth rows by the pair's 256 columns, loading its share of both
    operands' blocks along their features (`rings.Paired`), as cuBLASLt runs a B200's (cta_group::2);
    `k_major`, its operands rows-contiguous (`[depth, rows]`, `[width, rows]`), as blockwise FP8's lie."""
    def product(lhs, rhs):
        return mosaic_tgmm.tgmm(lhs, rhs, jnp.asarray([rows], jnp.int32), tiles=PAIRED, out_dtype=out_dtype,
                               multiprocessors=generation.gpu_target("sm100").multiprocessors, dense=True,
                               k_major=k_major)[0]

    shapes = tuple(jax.ShapeDtypeStruct((extent, rows) if k_major else (rows, extent), jnp.bfloat16)
                   for extent in (depth, width))
    return product, shapes


def pairs_dense_kernel_gradient_holds_check_1_on_blackwell(out_dtype, k_major):
    """The dense kernel gradient on a pair (`_pair_gradient`, a 4096-row step, its operands rows-major or
    rows-contiguous), run on a B200 or a B300: as exact as XLA's x^T dy from float64 truth (check 1;
    tests/test_gpu_gemm.py's cell)."""
    product, shapes = _pair_gradient(out_dtype, k_major=k_major)

    def draw(seed):
        rng = np.random.default_rng(seed)
        return tuple(rng.normal(size=shape.shape).astype(shape.dtype) for shape in shapes)
    def plain(lhs, rhs, wide=jnp.float32):
        lhs, rhs = (lhs.T, rhs.T) if k_major else (lhs, rhs)
        return jnp.dot(lhs.T.astype(wide), rhs.astype(wide),
                       precision=jax.lax.Precision.HIGHEST).astype(wide if wide == jnp.float64 else out_dtype)

    assert_as_exact(jax.jit(product), jax.jit(plain), draw, f"a pair's dense kernel gradient into "
                    f"{jnp.dtype(out_dtype).name} on Blackwell", seeds=SEEDS,
                    truth_fn=functools.partial(plain, wide=jnp.float64))


PARTIALS = ((1024, 488, 512, False), (1024, 488, 512, True), (1000, 488, 488, True))
"""Dense products (rows, depth, width, the matrix lying `[width, depth]`) no pair's tile divides: a depth
past whole steps, and rows and a width past whole tiles, each row whole 16 bytes, so they run partial."""


def _paired(transposed: bool):
    """A dense bf16 product at the pinned pair's tile (`PAIRED`)."""
    def product(x, w):
        with generation.chosen(grouped_matmul="mosaic"), tuning.pinned({grouped_matmul.MosaicGmm: PAIRED}):
            return gemm.gemm(x, w, None, transpose_rhs=transposed, out_dtype=jnp.bfloat16)
    return product


def a_pairs_partial_extents_hold_check_1_on_blackwell(rows, depth, width, transposed):
    """A dense product at the pair's tile on extents no tile divides (`PARTIALS`), run on a B200 or a B300:
    as exact as the plain product from float64 truth, its loads past the call zero-filled and its stores past
    it dropped (tests/test_gpu_gemm.py's cells)."""
    matrix = (width, depth) if transposed else (depth, width)

    def draw(seed):
        rng = np.random.default_rng(seed)
        return (rng.normal(size=(rows, depth)).astype(jnp.bfloat16),
                (rng.normal(size=matrix) / np.sqrt(depth)).astype(jnp.bfloat16))
    def plain(*, truth: bool = False):
        def run(x, w):
            wide = jnp.promote_types(x.dtype, jnp.float32)
            out = jnp.dot(x, w.T if transposed else w, preferred_element_type=wide)
            return out.astype(jnp.float64 if truth else jnp.bfloat16)
        return run

    assert_as_exact(jax.jit(_paired(transposed)), jax.jit(plain()), draw,
                    f"a pair's partial extents {rows}x{depth}x{width}{' transposed' if transposed else ''}",
                    seeds=SEEDS, truth_fn=plain(truth=True))


@ColumnLocal
def _gated(gate, up):
    """A gated MLP's SwiGLU of its two accumulators, entrywise (declared column-local, as
    `activations.gated_hook` is)."""
    return jax.nn.silu(gate) * up


def _gated_product(tile, hook=_gated):
    """The 4B's gated MLP as one paired product (gate and up over 12,288 rows of 2560, 9216 wide, SwiGLU in
    the epilogue, `hook`, bf16 out), pinned at `tile`."""
    def product(x, gate, up):
        with generation.chosen(grouped_matmul="mosaic"), tuning.pinned({grouped_matmul.MosaicGmm: tile}):
            return gemm.gemm(x, gate, None, paired=up, epilogue=Hook(hook), out_dtype=jnp.bfloat16)

    shapes = (jax.ShapeDtypeStruct((12288, 2560), jnp.bfloat16),
              *(jax.ShapeDtypeStruct((2560, 9216), jnp.bfloat16) for _ in range(2)))
    return product, shapes


@COMPILES_ON_CPU
@pytest.mark.parametrize("tile", [dataclasses.replace(TILE, block_n=64),
                                  dataclasses.replace(PAIRED, block_n=64)], ids=["one CTA", "pair"])
def test_a_gated_mlp_runs_as_one_paired_product_on_tcgen05_within_its_resources(tile):
    """A B200's gated MLP as one paired product (its gate and up accumulators side by side in tensor memory,
    their SwiGLU read out a chunk of each at once) on one CTA and on a CTA pair at 64 columns a CTA, compiled
    by Mosaic for a compile-only B200 through ptxas: within its shared and tensor memory, no register
    spilled, where tcgen05 took no paired product and a pair no second matrix (the call fell to mma.sync's
    fed bundle at 128 x 64)."""
    from kernel_compile import compile_mosaic_kernels, mosaic_failures

    case = support.KernelCase(f"tcgen05 gated mlp {tile.family}", lambda: _gated_product(tile))
    found = compile_mosaic_kernels([case], "sm100")
    assert found and all(record.get("kernels") for record in found), found
    assert not mosaic_failures(found), "\n".join(mosaic_failures(found))


@INTERPRETS
def test_a_dense_gated_mlp_read_out_half_a_chunk_at_a_time_is_as_exact_as_its_plain_program():
    """The 4B's gated MLP as one dense paired product at 128 x 128 on one CTA, its column-local SwiGLU
    holding a chunk of both accumulators read out 32 columns at a time (`pricing.hook_staging`: two tiles
    sharing tcgen05's 64-column chunk), interpreted as a B200: as exact as the plain program from float64
    truth, every chunk's columns where the plain program's are."""
    tile = dataclasses.replace(TILE, block_n=128)

    def draw(seed):
        rng = np.random.default_rng(seed)
        return (jnp.asarray(rng.normal(size=(256, 256)), jnp.bfloat16),
                *(jnp.asarray(rng.normal(size=(256, 256)) / 16, jnp.bfloat16) for _ in range(2)))

    def launched(x, gate, up):
        with generation.chosen(grouped_matmul="mosaic"), tuning.pinned({grouped_matmul.MosaicGmm: tile}):
            return gemm.gemm(x, gate, None, paired=up, epilogue=Hook(_gated), out_dtype=jnp.bfloat16,
                             interpret_on_cpu=True)

    def plain(*, truth: bool = False):
        def run(x, gate, up):
            wide = jnp.float64 if truth else jnp.float32
            products = (jnp.dot(x.astype(wide), matrix.astype(wide)) for matrix in (gate, up))
            out = _gated(*products)
            return out.astype(jnp.float64 if truth else jnp.bfloat16)
        return run

    with generation.assumed("sm100"):
        assert_as_exact(jax.jit(launched), jax.jit(plain()), draw,
                        "a gated MLP read out 32 columns at a time", seeds=SEEDS, truth_fn=plain(truth=True))


@COMPILES_ON_CPU
def test_a_gated_mlps_rounded_swiglu_at_two_chunks_compiles_for_a_b200_within_its_resources():
    """The 4B's gated MLP as one paired product on one CTA at 128 x 128, its SwiGLU rounded as a gated MLP
    rounds it (`test_gemm_paired.swiglu`) and declared column-local as `activations.gated_hook` is, read out
    32 columns at a time (`pricing.hook_staging`), compiled by Mosaic for a compile-only B200 through ptxas:
    within its shared and tensor memory, no register spilled, where read out 64 at a time it spilled
    under JAX 0.12.1.post4."""
    from kernel_compile import compile_mosaic_kernels, mosaic_failures
    from test_gemm_paired import swiglu

    tile = dataclasses.replace(TILE, block_n=128)
    case = support.KernelCase("tcgen05 rounded gated mlp", lambda: _gated_product(tile, ColumnLocal(swiglu)))
    found = compile_mosaic_kernels([case], "sm100")
    assert found and all(record.get("kernels") for record in found), found
    assert not mosaic_failures(found), "\n".join(mosaic_failures(found))


def test_an_exactly_summed_tcgen05_call_takes_its_balanced_128_column_tile():
    """A B200's dense bf16 product summed exactly (`exact_sums`: its turns and running sums three times its
    columns of tensor memory, 384 at 128 wide and 768 at 256, past the 512 a CTA has) derives the 128-column
    tile at its balanced rows, the widest its tile takes, as balanced: not a narrower one at more programs,
    which a balance read against the 256 columns its accumulator area holds took (row 15674)."""
    from dew.nn.kernels.templates.gemm import pricing

    target = generation.gpu_target("NVIDIA B200")
    launch = grouped_matmul.MosaicGmm()
    bf16 = functools.partial(jax.ShapeDtypeStruct, dtype=jnp.bfloat16)
    with generation.assumed(target):
        call = launch.bind(bf16((8192, 4096)), bf16((1, 4096, 4096)), jax.ShapeDtypeStruct((1,), jnp.int32),
                           out_dtype="float32", trans_rhs=False, interpret=False, dense=True, exact_sums=True)
        tile = launch.derived(call, target)
        assert tile is not None and tile.family == "tcgen05", tile
        assert (tile.block_m, tile.block_n) == (128, 128), tile
        family = pricing.family_of(tile, jnp.bfloat16, target)
        assert pricing.granular_tile(family, tile, jnp.bfloat16, target=target, exact_sums=True), tile


@pytest.mark.parametrize("target", ["sm100", "sm103"])
def test_a_qkv_input_gradient_chains_its_products_on_tcgen05(target):
    """A qkv projection's input gradient at a 4096-wide decoder layer's extents (4096 rows by 4096, its
    query, key and value 4096, 1024 and 1024 wide), traced for a B200 and a B300 on this CPU: its three
    products chain on one tcgen05 launch, at a tile whose replay (`chained.replay_tile`, its columns narrowed
    four ways) is whole 64-column units: 256 columns, which tcgen05's accumulators in tensor memory hold
    (row 15420: its derivation bounded them by a thread's registers, offered no such tile, and the chain fell
    to mma.sync)."""
    rows, hidden, widths = 4096, 4096, (4096, 1024, 1024)
    x = jax.ShapeDtypeStruct((rows, hidden), jnp.bfloat16)
    matrices = [jax.ShapeDtypeStruct((hidden, width), jnp.bfloat16) for width in widths]
    cotangents = [jax.ShapeDtypeStruct((rows, width), jnp.bfloat16) for width in widths]

    def gradient(x, wq, wk, wv, dq, dk, dv):
        return jax.vjp(lambda x: gemm.gemm(x, wq, beside=(wk, wv), out_dtype=x.dtype), x)[1]((dq, dk, dv))[0]

    with generation.assumed(target), generation.chosen(grouped_matmul="mosaic"), tuning.seen() as launches:
        jax.eval_shape(gradient, x, *matrices, *cotangents)
    chained = [observed.config for observed in launches
               if observed.arguments.arguments.get("chained") and isinstance(observed.config, tiling.Tiles)]
    assert [config.family for config in chained] == ["tcgen05"], chained
