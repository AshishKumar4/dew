"""A GEMM tile's stated output staging (`tiling.Tiles.staging`, row 5634): the chunks and buffers a launch
stages its output in, admitted where they hold the issuer's atoms and whole TMA stores in the output's
dtypes, narrowed with a chained replay, refused by the launches that stage at their family's own."""

import dataclasses
import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import COMPILES_ON_CPU, INTERPRETS, lowers
from reference_error import assert_as_exact

from dew.nn.kernels import gemm, generation, grouped_matmul, tuning
from dew.nn.kernels.templates import report
from dew.nn.kernels.templates.gemm import pricing, quantized, tiling
from dew.nn.kernels.templates.gemm.hooks import Hooks


@INTERPRETS
def test_sm120_output_staging_admits_three_stage_128x256_and_compiles():
    """Explicit `Tiles.staging` `(chunk, buffers)` lowers output SMEM from 32 KB to 16 KB on `sm120`
    `mma.sync.fed`, admitting 3-stage `128x256x32` arms (`(64, 1)` and `(32, 2)`) where default `(64, 2)`
    exceeds the 99 KB block, holding check 1, compiling spill-free on `sm120`, and refusing invalid or
    non-chunked staging (row 5634, M-FS-62)."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_mosaic_kernels

    with pytest.raises(ValueError):
        tiling.Tiles(64, 128, 32, 3, 1, warpgroups=1, family="mma.sync", staging=(64, 1))
    with pytest.raises(ValueError):
        tiling.Tiles(128, 256, 32, 3, 1, warpgroups=2, family="mma.sync.fed", staging=(0, 1))
    with pytest.raises(ValueError):
        tiling.Tiles(128, 128, 64, 2, 1, warpgroups=1, family="tcgen05", staging=(128, 1))

    gmm = grouped_matmul.MosaicGmm()
    bf16 = functools.partial(jax.ShapeDtypeStruct, dtype=jnp.bfloat16)
    one = jax.ShapeDtypeStruct((1,), jnp.int32)
    base = tiling.Tiles(128, 256, 32, 3, 1, warpgroups=2, family="mma.sync.fed")
    arm_64x1 = dataclasses.replace(base, staging=(64, 1))
    arm_32x2 = dataclasses.replace(base, staging=(32, 2))
    with generation.assumed("sm120"):
        sm120 = generation.gpu_target()
        ba = gmm.bind(bf16((256, 128)), bf16((1, 128, 256)), one, out_dtype="bfloat16",
                      trans_rhs=False, interpret=False, dense=True)
        assert not gmm.legal(ba, base, sm120)
        assert gmm.legal(ba, arm_64x1, sm120)
        assert gmm.legal(ba, arm_32x2, sm120)
        assert gmm.staged_bytes(ba, base, sm120) - gmm.staged_bytes(ba, arm_64x1, sm120) == 16384
        assert gmm.staged_bytes(ba, arm_64x1, sm120) == gmm.staged_bytes(ba, arm_32x2, sm120)
        # One warpgroup's 128 x 128 tile splits its warps two along its rows: 16-column atoms, which an
        # 8-column chunk slices mid-way, refused by the launch and its kernel.
        single = tiling.Tiles(128, 128, 32, 2, 1, warpgroups=1, family="mma.sync.fed")
        square = gmm.bind(bf16((256, 128)), bf16((1, 128, 128)), one, out_dtype="bfloat16", trans_rhs=False,
                          interpret=False, dense=True)
        assert not gmm.legal(square, dataclasses.replace(single, staging=(8, 1)), sm120)
        # Four bf16 columns are 8 bytes a chunk's row: no whole 16-byte TMA store, which the launch refuses
        # and its kernel too where called at that pin; four fp32 columns are one store but half an
        # accumulator fragment, and sixteen 4-bit floats 64 bits. A 64-row share of 256 columns specializes
        # mma.sync's warps along its columns, 32-column atoms: 32 columns of fp32 or bf16 are whole.
        narrow = dataclasses.replace(base, staging=(4, 1))
        assert not gmm.legal(ba, narrow, sm120)
        family = pricing.family_of(base, jnp.bfloat16, sm120)
        for chunk, dtype in ((4, jnp.bfloat16), (4, jnp.float32), (16, jnp.float4_e2m1fn), (16, jnp.float32)):
            with pytest.raises(ValueError):
                dataclasses.replace(base, staging=(chunk, 1)).stated((((64, 256), dtype),), family)
        for dtype in (jnp.bfloat16, jnp.float32):
            assert dataclasses.replace(base, staging=(32, 1)).stated((((64, 256), dtype),), family) == (32, 1)
        atoms = pricing.family_of(single, jnp.bfloat16, sm120)
        with pytest.raises(ValueError):
            dataclasses.replace(single, staging=(8, 1)).stated((((128, 128), jnp.bfloat16),), atoms)
        whole = dataclasses.replace(single, staging=(16, 1))
        assert whole.stated((((128, 128), jnp.bfloat16),), atoms) == (16, 1)

    def ref_fn(x, w, *, dtype=jnp.float32):
        return jax.lax.dot(x.astype(dtype), w.astype(dtype), preferred_element_type=dtype).astype(
            jnp.float64 if dtype == jnp.float64 else jnp.bfloat16)

    for tag, arm in (("64x1", arm_64x1), ("32x2", arm_32x2)):
        def draw(seed, tag=tag):
            rng = np.random.default_rng(5634 + (100 if tag == "32x2" else 0) + seed)
            x = jnp.asarray(rng.standard_normal((128, 64)) / np.sqrt(64), jnp.bfloat16)
            w = jnp.asarray(rng.standard_normal((64, 256)) / np.sqrt(64), jnp.bfloat16)
            return x, w

        def dew_fn(x, w, arm=arm):
            with (generation.assumed("sm120"), generation.chosen(grouped_matmul="mosaic"),
                  tuning.pinned({grouped_matmul.MosaicGmm: arm})):
                return gemm.gemm(x, w, None, out_dtype=jnp.bfloat16, interpret_on_cpu=True)

        assert_as_exact(jax.jit(dew_fn), jax.jit(ref_fn), draw, f"sm120 staging {tag}", seeds=8,
                        truth_fn=functools.partial(ref_fn, dtype=jnp.float64))

    if generation.compile_only_gpus("sm120"):
        specs = (bf16((256, 128)), bf16((128, 256)))
        cases = []
        for tag, arm in (("sm120_staging_64x1", arm_64x1), ("sm120_staging_32x2", arm_32x2)):
            cases.append(KernelCase(tag, lambda arm=arm: (functools.partial(_pinned_product, arm), specs)))
        with generation.assumed("sm120"):
            records = compile_mosaic_kernels(cases, "sm120")
        for rec in records:
            assert not rec.get("error"), rec
            assert rec["kernels"], rec
            assert all(k.get("spilled") == 0 for k in rec["kernels"]), rec


@COMPILES_ON_CPU
@pytest.mark.parametrize("hook", [None, "centered rows", "column then row reduction"])
def test_a_g4_epilogue_is_priced_at_its_emitted_shared_allocation(hook):
    """The same two-consumer tile with no hook, a reducing hook, or two successive reductions.
    Compare the plan to the assembled launch, including its rings and barriers. The row hook only
    reduces at its real 64 x 256 readout, not at the square hook-admission probe."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_mosaic_kernels

    def centered(acc):
        if acc.shape != (64, 256):
            return acc
        return acc - jnp.mean(acc, axis=1, keepdims=True)

    def reduced(acc):
        return centered(acc + jnp.sum(acc, axis=0, keepdims=True))

    gmm = grouped_matmul.MosaicGmm()
    tile = tiling.Tiles(128, 256, 32, 3, 8, warpgroups=2, family="mma.sync.fed", staging=(64, 1))
    operand = functools.partial(jax.ShapeDtypeStruct, dtype=jnp.bfloat16)
    functions = {None: None, "centered rows": centered, "column then row reduction": reduced}
    hooks = Hooks(epilogue=functions[hook])
    with generation.assumed("sm120"):
        ba = gmm.bind(operand((8192, 9728)), operand((1, 9728, 2560)), jax.ShapeDtypeStruct((1,), jnp.int32),
                      out_dtype="bfloat16", trans_rhs=False, interpret=False, dense=True, hooks=hooks)
        shared = gmm.staged_bytes(ba, tile, generation.gpu_target())
        case = KernelCase("fed epilogue scratch", lambda: gmm.lowering(ba, tile))
        (record,) = compile_mosaic_kernels([case], "sm120")
        # At n160 only the column-reducing hook still reduces. Its scratch puts the five-stage
        # ring past the real G4 limit, which the unhooked and shape-conditioned finishes still fit.
        edge = dataclasses.replace(tile, block_n=160, stages=5, staging=(32, 1))
        assert gmm.legal(ba, edge, generation.gpu_target()) is (hook != "column then row reduction")
        if hook == "column then row reduction":
            (refused,) = compile_mosaic_kernels([KernelCase("over budget", lambda: gmm.lowering(ba, edge))],
                                                "sm120")
            assert refused["shared"] == gmm.staged_bytes(ba, edge, generation.gpu_target())
    (binary,) = record["binaries"]
    assert binary["shared"] == shared and not binary["spilled"], binary


def test_stated_output_staging_narrows_with_a_chained_replay_and_stays_off_syrk_and_linear_ce():
    """A Hopper 128-column tile staging its output in one 128-column chunk replays a chained launch of two
    products at 64 columns, its chunk narrowed alike, rather than at a tile its staging no longer divides; and
    linear CE's launch and kernel, which stage at their family's own chunks, take no stated staging (row
    5634)."""
    from dew.nn.kernels.templates.gemm import chained, linear_ce, pricing

    tile = tiling.Tiles(128, 128, 64, 2, 1, warpgroups=2, family="wgmma", staging=(128, 1))
    with generation.assumed("sm90"):
        target = generation.gpu_target()
        family = pricing.family_of(tile, jnp.bfloat16, target)
        assert chained.replay_refusal(tile, 2, family, jnp.bfloat16) is None
        replay = chained.replay_tile(tile, 2)
        assert (replay.block_n, replay.staging) == (64, (64, 1))

        ce, bf16 = linear_ce.MOSAIC_LINEAR_CE, functools.partial(jax.ShapeDtypeStruct, dtype=jnp.bfloat16)
        ba = ce.bind(bf16((128, 128)), bf16((256, 128)), jax.ShapeDtypeStruct((128,), jnp.int32), None,
                     transpose_rhs=True, interpret=False)
        derived = ce.derived(ba, target)
        assert derived is not None and ce.legal(ba, derived, target)
        staged = dataclasses.replace(derived, staging=(derived.block_n, 1))
        assert not ce.legal(ba, staged, target)
    with pytest.raises(ValueError):
        linear_ce.linear_ce(jnp.zeros((128, 128), jnp.bfloat16), jnp.zeros((256, 128), jnp.bfloat16),
                            jnp.zeros((128,), jnp.int32), tiles=staged, multiprocessors=1, interpret=True)


@lowers("sm90")
def test_a_hopper_product_stating_fp32_staging_at_whole_fragments_lowers():
    """An sm90 warpgroup-MMA product of fp32 output staged in 8-column chunks, whole accumulator fragments
    and whole 16-byte TMA stores, is legal and lowers to a kernel; at 4 columns, whole stores but half a
    fragment, the launch refuses it (row 5634)."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_mosaic_kernels

    gmm = grouped_matmul.MosaicGmm()
    bf16 = functools.partial(jax.ShapeDtypeStruct, dtype=jnp.bfloat16)
    tile = tiling.Tiles(128, 128, 64, 2, 1, warpgroups=2, family="wgmma", staging=(8, 2))
    with generation.assumed("sm90"):
        sm90 = generation.gpu_target()
        ba = gmm.bind(bf16((256, 128)), bf16((1, 128, 256)), jax.ShapeDtypeStruct((1,), jnp.int32),
                      out_dtype="float32", trans_rhs=False, interpret=False, dense=True)
        assert gmm.legal(ba, tile, sm90)
        assert not gmm.legal(ba, dataclasses.replace(tile, staging=(4, 2)), sm90)
        case = KernelCase("fp32_staging_8", lambda: gmm.lowering(ba, tile))
        records = compile_mosaic_kernels([case], "sm90")
    for rec in records:
        assert not rec.get("error"), rec
        assert rec["kernels"], rec


@pytest.mark.parametrize("trans_rhs", [False, True], ids=["forward", "input gradient"])
def test_a_g4_dense_products_fed_ring_takes_the_stage_a_narrower_output_staging_gives(trans_rhs):
    """An RTX PRO 6000's (sm120) dense product at a Llama 3 8B projection, its consumers feeding their own
    ring (`mma.sync.fed`), derives its ring past its least busy depth with its output staged narrower than
    unstated (`derivation._ring_staged`): the unstated staging holds no ring that deep in the block, the
    stated one does (row 5634: two stages slept on their full barriers in 14.4% of M-NG-1's samples). An
    A100's tile, its cp.async pipeline staging its outputs whole, states none."""
    gmm = grouped_matmul.MosaicGmm()
    bf16 = functools.partial(jax.ShapeDtypeStruct, dtype=jnp.bfloat16)
    one = jax.ShapeDtypeStruct((1,), jnp.int32)
    ba = gmm.bind(bf16((8192, 4096)), bf16((1, 4096, 4096)), one, out_dtype="bfloat16", trans_rhs=trans_rhs,
                  interpret=False, dense=True)
    with generation.assumed("sm120"):
        sm120 = generation.gpu_target()
        tile = gmm.derived(ba, sm120)
        family = pricing.family_of(tile, jnp.bfloat16, sm120)
        assert family.feeds_itself and tile.staging is not None, tile
        assert tile.stages > 1 + family.loads_ahead + family.in_flight, tile
        assert gmm.legal(ba, tile, sm120)
        assert not gmm.legal(ba, dataclasses.replace(tile, staging=None), sm120)
    with generation.assumed("sm80"):
        assert gmm.derived(ba, generation.gpu_target()).staging is None


def test_a_refusal_at_a_fed_rings_least_depth_leaves_its_deeper_restaging_derived():
    """A compile's refusal of a fed ring's staging at its least busy depth (a pinned or tuned neighbour's)
    refuses that config alone: the derivation still takes the deeper ring at that staging
    (`derivation._ring_staged` asks its refusals of the tile it proposes)."""
    gmm = grouped_matmul.MosaicGmm()
    bf16 = functools.partial(jax.ShapeDtypeStruct, dtype=jnp.bfloat16)
    ba = gmm.bind(bf16((8192, 4096)), bf16((1, 4096, 4096)), jax.ShapeDtypeStruct((1,), jnp.int32),
                  out_dtype="bfloat16", trans_rhs=True, interpret=False, dense=True)
    with report.refusals(), generation.assumed("sm120"):
        sm120 = generation.gpu_target()
        tile = gmm.derived(ba, sm120)
        shallow = dataclasses.replace(tile, stages=2)
        report.refuse([(report._identity(gmm, ba, sm120), shallow, frozenset({gmm.KERNEL}))])
        assert report.refused(gmm, ba, shallow, sm120) and not gmm.legal(ba, shallow, sm120)
        assert gmm.derived(ba, sm120) == tile, tile


def test_a_partials_merge_slices_whole_atoms_of_its_family():
    """`across.merge_spans` cuts a partial's widest leaf into spans of whole slices of its family
    (`mosaic.Issuer.sliced_columns`, row 14073): 160 columns at mma.sync's 32 in five spans of 32 (not two of
    80, which its layout casts to no tile); 96 columns at 64, which no whole split holds, in one span; 120
    at a fragment's 8 in three of 40."""
    from dew.nn.kernels.templates import across

    def spans(columns, held, unit):
        return across.merge_spans(np.zeros((64, columns), np.float32), held, unit)

    over = 2 * across.MERGED_REGISTERS
    assert spans(160, over, 32) == (0, [(start, 32) for start in range(0, 160, 32)])
    assert spans(96, over, 64) == (None, [(0, None)])
    # At whole 8-column fragments 120 columns split in three, not two of 60.
    assert spans(120, over, 8) == (0, [(0, 40), (40, 40), (80, 40)])


def test_a_pinned_sm120_tile_whose_balanced_tail_merges_its_partials_lowers():
    """The 128 x 160 x 64 two-stage mma.sync tile pinned at Qwen3.5-4B's down projection (8192 x 9216 ->
    2560) lowers on a compile-only RTX PRO 6000: its balanced tail merges each consumer's 64 x 160 partial
    in spans of whole 32-column atoms of mma.sync's one-row-warp layout, where spans of 80 cast to no
    layout (row 14073, M-NG-34b's down forward: 'Cannot cast to layout ... (64, 80)')."""
    from jax.sharding import Mesh

    bf16 = functools.partial(jax.ShapeDtypeStruct, dtype=jnp.bfloat16)
    arm = tiling.Tiles(128, 160, 64, 2, 8, warpgroups=2, family="mma.sync.fed")
    mesh = generation.gpu_mesh(Mesh(np.array(jax.devices()[:1]), ("data",)), "sm120")
    with generation.assumed("sm120"), jax.sharding.use_abstract_mesh(mesh):
        jax.jit(functools.partial(_pinned_product, arm)).trace(bf16((8192, 9216)), bf16((9216, 2560))).lower(
            lowering_platforms=("cuda",))


def _pinned_product(arm: tiling.Tiles, x, w):
    """`x @ w` in bf16 through the template's dense launch pinned at `arm`."""
    with generation.chosen(grouped_matmul="mosaic"), tuning.pinned({grouped_matmul.MosaicGmm: arm}):
        return gemm.gemm(x, w, None, out_dtype=jnp.bfloat16)


@pytest.mark.parametrize(("rows", "taken"), [(136, False), (128, True), (127, True)])
def test_a_pinned_one_column_chunk_of_a_transposed_output_is_refused_where_a_share_runs_past_the_rows(
        rows, taken):
    """A dense product storing its fp32 block maxima transposed beside its bf16 tile (`Form(32, transposed)`:
    one stored column a 32-column block), pinned at 32-column chunks on an H100 (one stored column each, a
    contiguous run a 64-row share), is refused at its candidate over 136 rows, whose last share would run its
    rows into the next column, before its route is chosen; over 128 rows every share ends at the rows' end
    and the pin is taken, as over 127, which the launch allocates as 128 (`row_tiles.output_rows`; row
    14312: refused only at its lowering before)."""
    launch = grouped_matmul.MosaicGmm()
    bf16 = functools.partial(jax.ShapeDtypeStruct, dtype=jnp.bfloat16)
    hooks = Hooks(epilogue=lambda acc: (acc.astype(jnp.bfloat16), acc),
                  out_dtypes=(jnp.bfloat16, jnp.float32),
                  out_forms=(None, quantized.Form(32, transposed=True)))
    ba = launch.bind(bf16((rows, 256)), bf16((1, 256, 128)), jax.ShapeDtypeStruct((1,), jnp.int32),
                     out_dtype="bfloat16", trans_rhs=False, interpret=False, dense=True, hooks=hooks)
    tile = tiling.Tiles(128, 128, 64, 4, 1, warpgroups=2, family="wgmma", staging=(32, 2))
    with generation.assumed("sm90"):
        assert launch.candidate(ba, tile, generation.gpu_target()) == taken


@pytest.mark.skipif(not generation.compile_only_gpus("sm80"), reason="no compile-only A100")
def test_an_a100_product_pinned_at_two_consumer_warpgroups_lowers_through_the_public_route():
    """An A100's dense product pinned at 256 x 128 x 64, three stages, two consumer warpgroups a program
    (mma.sync's shared consumers, `pricing.gemm_consumers`: cuBLAS's issue width, M-NG-96-a100), taken through
    the public route (`gemm.gemm` under `tuning.pinned`) and compiled for an A100 with no spill, where its
    legality had read the family's derived consumers alone and the pin was refused (Toolkit's K01-97 review;
    M-NG-97 times it). Its steps 64 deep: two consumers share a step's 32-row block by its columns only past
    Toolkit's K01-97."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_mosaic_kernels

    arm = tiling.Tiles(256, 128, 64, 3, 8, warpgroups=2, family="mma.sync")
    specs = (jax.ShapeDtypeStruct((1024, 512), jnp.bfloat16), jax.ShapeDtypeStruct((512, 256), jnp.bfloat16))
    with generation.assumed("sm80"):
        case = KernelCase("sm80_two_consumers", lambda: (functools.partial(_pinned_product, arm), specs))
        (record,) = compile_mosaic_kernels([case], "sm80")
    assert not record.get("error") and record["kernels"], record
    assert all(kernel.get("spilled") == 0 for kernel in record["kernels"]), record


def test_an_a100_tile_at_two_consumers_takes_one_output_and_refuses_two():
    """An A100's dense product at a tile naming two consumer warpgroups (mma.sync's shared consumers) is a
    candidate where it stores one output and refused where its epilogue stores two, which two mma.sync
    consumers do not stage (`Family.output_staging`), before its resources are planned, where the pin had
    passed its legality and raised in planning (theme 44's review F2)."""
    launch = grouped_matmul.MosaicGmm()
    bf16 = functools.partial(jax.ShapeDtypeStruct, dtype=jnp.bfloat16)
    tile = tiling.Tiles(256, 128, 64, 3, 8, warpgroups=2, family="mma.sync")
    two = Hooks(epilogue=lambda acc: (acc.astype(jnp.bfloat16), acc), out_dtypes=(jnp.bfloat16, jnp.float32))
    with generation.assumed("sm80"):
        target = generation.gpu_target()
        for hooks, taken in ((Hooks(), True), (two, False)):
            ba = launch.bind(bf16((1024, 512)), bf16((1, 512, 256)), jax.ShapeDtypeStruct((1,), jnp.int32),
                             out_dtype="bfloat16", trans_rhs=False, interpret=False, dense=True, hooks=hooks)
            assert launch.candidate(ba, tile, target) == taken, hooks
            assert launch.legal(ba, tile, target) == taken, hooks


def test_a_gmms_epilogue_side_tile_is_copied_before_its_walk_and_its_value_is_the_sides():
    """An H100's `gmm` whose epilogue adds a side operand copies each tile's side tile before its walk
    (`Family.loading`, from `issue`) and awaits it in its epilogue: the side's copy precedes the walk's
    first product in the kernel's program, read in program order (each equation, then the programs within
    it), its latency under the walk (M-NG-48d: a GH200's gated down dX spent 65% of its samples awaiting side
    tiles loaded after its walk); interpreted, its value the product plus the side."""
    from jax.extend import core as jcore

    from dew.nn.kernels.templates.gemm import mosaic_gpu

    def ordered(jaxpr):
        for eqn in jaxpr.eqns:
            yield eqn
            for value in eqn.params.values():
                for each in value if isinstance(value, (tuple, list)) else (value,):
                    if isinstance(each, (jcore.Jaxpr, jcore.ClosedJaxpr)):
                        yield from ordered(getattr(each, "jaxpr", each))

    # Small integers: every product and sum exact, so the value is the product plus the side to the bit.
    rng = np.random.default_rng(14443)
    x = jnp.asarray(rng.integers(-2, 3, size=(256, 128)), jnp.bfloat16)
    w = jnp.asarray(rng.integers(-2, 3, size=(1, 128, 192)), jnp.bfloat16)
    side = jnp.asarray(rng.integers(-4, 5, size=(256, 192)), jnp.float32)
    tile = tiling.Tiles(128, 64, 64, 2, 1, warpgroups=1, family="wgmma")

    def added(x, w, side):
        return mosaic_gpu.gmm(x, w, jnp.asarray([256], jnp.int32), tiles=tile, transpose_rhs=False,
                              out_dtype=jnp.float32, multiprocessors=2, dense=True, interpret=True,
                              epilogue=lambda acc, s: acc + s, epilogue_operands=(side,),
                              epilogue_axes=(("rows", "columns"),))

    with generation.assumed("sm90"):
        program = jax.make_jaxpr(added)(x, w, side)
        # An operand's shape, a ref's (the side in global memory) or an array's.
        names = [(eqn.primitive.name, getattr(eqn.invars[0].aval, "shape", None) if eqn.invars else None)
                 for eqn in ordered(program.jaxpr)]
        copied = [at for at, (name, shape) in enumerate(names)
                  if name == "copy_gmem_to_smem" and shape == side.shape]
        # The walk's products: an interpreted wgmma bundle's a dot, a compiled one's a wgmma.
        products = [at for at, (name, _) in enumerate(names) if name in ("wgmma", "dot_general")]
        assert copied and products and copied[0] < products[0], (copied[:3], products[:3])
        got = added(x, w, side)
    want = jnp.dot(x.astype(jnp.float32), w[0].astype(jnp.float32)) + side
    np.testing.assert_array_equal(np.asarray(got), np.asarray(want))
