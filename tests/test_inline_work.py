"""An inlined Mosaic GPU body's work as a kernel's emission counts it: read from the code the body emits
(`dew.nn.kernels.templates.inline_work`), each op over a warpgroup's lanes (row 12466)."""


import jax
import jax.numpy as jnp
import pytest
from jax._src.pallas.mosaic_gpu import primitives as gpu_primitives
from jax.experimental import pallas as pl
from jax.experimental.mosaic.gpu import fragmented_array, utils as mgpu_utils
from jax.experimental.mosaic.gpu.mma import MMALayouts
from jax.experimental.pallas import mosaic_gpu as plgpu
from jax.extend.mlir import ir
from jax.extend.mlir.dialects import arith, memref, scf, vector

from dew._rime import facts as cost
from dew._rime.facts import Work
from dew.nn.kernels import generation
from dew.nn.kernels.templates import emission, inline_work, scan

ADD = gpu_primitives.AtomicOpType.ADD


_ROW = jax.ShapeDtypeStruct((128,), jnp.float32)


def _counted(body, *scalars: int, dtype=jnp.float32) -> Work:
    """`body` inlined over a shared tile of 128 words of `dtype` (and `scalars`, int32 operands the kernel
    passes as literals), in a kernel of one warpgroup: the work its emission counts."""
    def kernel(out_gmem, smem):
        del out_gmem
        scalar = plgpu.Layout.WG_SPLAT(())
        plgpu.inline_mgpu(arg_types=(plgpu.RefType(), *(scalar,) * len(scalars)))(body)(
            smem, *(jnp.asarray(value, jnp.int32) for value in scalars))

    launched = plgpu.kernel(kernel, out_type=_ROW, num_threads=1, thread_name="wg",
                            scratch_types=[plgpu.SMEM((128,), dtype)])
    return emission.emitted(jax.make_jaxpr(launched)().jaxpr, 1, "wg").roles[0].fixed


def _scaled(ref) -> None:
    """Each thread's word of `ref` doubled in place: a load, a multiply and a store a lane."""
    index = ir.IndexType.get()
    thread = arith.index_cast(index, mgpu_utils.thread_idx())
    word = memref.load(ref, [thread])
    memref.store(arith.mulf(word, arith.constant(ir.F32Type.get(), 2.0)), ref, [thread])


def _thread(bound: int):
    return arith.cmpi(arith.CmpIPredicate.ult, mgpu_utils.thread_idx(),
                      arith.constant(ir.IntegerType.get_signless(32), bound))


def test_a_bodys_lane_work_counts_over_the_warpgroup():
    """A body each lane of which loads, scales and stores its word issues a multiply a lane and moves two
    words a lane through shared memory."""
    def body(ctx, ref):
        del ctx
        _scaled(ref)

    assert _counted(body) == Work(operations=128, shared_bytes=2 * 4 * 128)


def test_a_branch_a_lanes_place_decides_issues_for_its_warps_and_moves_its_lanes_bytes():
    """A branch the first 16 lanes take issues for their one warp, all 32 of its lanes, and moves the 16
    lanes' words alone."""
    def body(ctx, ref):
        del ctx
        with mgpu_utils.when(_thread(16)):
            _scaled(ref)

    assert _counted(body) == Work(operations=32, shared_bytes=2 * 4 * 16)


def test_a_static_loop_counts_its_trips_and_a_concrete_operand_its_lanes():
    """A loop of four static trips counts its body four times; a branch on an operand the kernel passes
    concretely (a bound of 64 lanes) takes its lanes, two warps'."""
    def looped(ctx, ref):
        del ctx
        index = ir.IndexType.get()
        lower, upper, step = (arith.constant(index, value) for value in (0, 4, 1))
        for_op = scf.ForOp(lower, upper, step)
        with ir.InsertionPoint(for_op.body):
            _scaled(ref)
            scf.YieldOp([])

    assert _counted(looped) == Work(operations=4 * 128, shared_bytes=4 * 2 * 4 * 128)

    def bounded(ctx, ref, bound):
        del ctx
        taken = arith.cmpi(arith.CmpIPredicate.ult, mgpu_utils.thread_idx(), bound.registers.item())
        with mgpu_utils.when(taken):
            _scaled(ref)

    assert _counted(bounded, 64) == Work(operations=64, shared_bytes=2 * 4 * 64)


def _ptx(instruction: str):
    """A body inlining `instruction`, of one 32-bit result and three operands."""
    def body(ctx, ref):
        del ctx, ref
        i32 = ir.IntegerType.get_signless(32)
        word = arith.constant(i32, 0x3F803F80)
        mgpu_utils.inline_ptx(f"{instruction} $0, $1, $2, $3;", word, word, word, result_types=i32)
    return body


def test_inline_ptx_counts_by_its_instructions_and_an_unknown_one_is_unpriced():
    """Inline PTX counts an instruction at a time: a packed bf16 multiply-add two operations a lane; an
    instruction no rule names is unpriced, never guessed."""
    assert _counted(_ptx("fma.rn.bf16x2")) == Work(operations=2 * 128)
    with pytest.raises(emission.Unpriced):
        _counted(_ptx("dp4a.u32.u32"))


def test_a_warps_hardware_reduction_issues_once_where_a_butterfly_shuffles_at_each_step():
    """A warp's sum of a word of a tile its lanes hold apart (`scan.blocked`'s layout, a top-k row's keys)
    through its hardware reduction (`utils.redux`, `redux.sync`) issues one instruction on every lane of its
    warps; the butterfly it replaces (`utils.warp_tree_reduce`) a shuffle and an add at each of its five
    steps, the add on data its lanes hold (row 17107: a top-k mask fell back to the butterfly where no rule
    priced `redux.sync`, its registers past a Blackwell's budget; the count stood the row's keys in alike on
    every lane, its threshold search's adds free)."""
    def summed(reduce):
        def body(ctx, tile):
            del ctx
            [word] = tile.registers.flat
            reduce(vector.extract(word, [], [0]))
        return body

    def hardware(value):
        mask = arith.constant(ir.IntegerType.get_signless(32), -1)
        return mgpu_utils.redux(value, mask, mgpu_utils.ReductionKind.ADD)

    def counted(reduce) -> Work:
        return inline_work.body_work(summed(reduce), (jax.ShapeDtypeStruct((128,), jnp.int32),),
                                     (scan.blocked(128),))

    assert counted(hardware) == Work(shuffles=128)
    # Each step a shuffle and the add combining its lanes' sums, which data decides.
    assert counted(lambda value: mgpu_utils.warp_tree_reduce(value, arith.addi, 32)) == Work(
        shuffles=5 * 128, integer_operations=5 * 128)


def test_a_sum_of_words_every_lane_reads_alike_counts_where_the_arithmetic_placing_them_is_free():
    """Words every lane of a warpgroup reads alike from shared memory, summed (a top-k search's warp totals
    after their exchange, `scan._ranked`'s three adds a candidate): each add runtime data decides, counted on
    every lane; the arithmetic placing the words (each slot from the thread's warpgroup) free (row 17154: data
    a warpgroup's lanes held alike was priced as an index)."""
    def read(*, summed: bool, placed: bool):
        def body(ctx, ref):
            del ctx
            index, i32 = ir.IndexType.get(), ir.IntegerType.get_signless(32)
            # Each slot from the thread's warpgroup, the first for every lane of one, or a constant.
            group = arith.index_cast(index, arith.divui(mgpu_utils.thread_idx(), arith.constant(i32, 128)))
            slots = [arith.addi(group, arith.constant(index, slot)) if placed else arith.constant(index, slot)
                     for slot in range(4)]
            total, *rest = (memref.load(ref, [slot]) for slot in slots)
            for word in rest if summed else ():
                total = arith.addi(total, word)
        return body

    loads = _counted(read(summed=False, placed=False), dtype=jnp.int32)
    assert _counted(read(summed=False, placed=True), dtype=jnp.int32) == loads
    # At constant slots, as a search reads its warps' totals: no lane's place reaches the words.
    summed = _counted(read(summed=True, placed=False), dtype=jnp.int32)
    assert summed == loads + Work(integer_operations=3 * 128)


def test_a_warps_tensor_core_product_counts_its_operations_in_its_mode():
    """A TF32 matrix product a warp issues in inline PTX (mma.sync's m16n8k8, the recurrence solve's) counts
    2 M N K operations each warp, on the TF32 tensor cores."""
    assert _counted(_ptx("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32")) == Work(
        tf32_flops=2 * 16 * 8 * 8 * (128 // 32))


def test_a_tf32_products_operands_each_round_by_a_finite_test_and_an_integer_add():
    """An fp32 product by mma.sync, as the recurrence solve's (`inline_forms.TF32_PRODUCT`, Mosaic GPU's
    `mma`): its operands each rounded to TF32 first (`cvt.rna.tf32.f32` a register), which ptxas issues on the
    fp32 and integer lanes, a finite test and the add it predicates (an sm90 GDN solve's SASS: 384 FSETP.GEU
    and 384 IMAD.IADD a thread for its 384 operand registers), no conversion: a [64, 8] left operand held
    by each warp of its rows and an [8, 8] right one by all four, 768 roundings, beside the four warps'
    m16n8k8 each. Counted as conversions, an sm90 solve's 49,152 roundings a tile were priced at the
    conversion unit's rate."""
    from jax.experimental.mosaic import gpu as mgpu

    def body(ctx, ref):
        del ctx, ref
        layouts = MMALayouts(jnp.dtype(jnp.float32), m_warps=4)
        one = arith.constant(ir.F32Type.get(), 1.0)

        def splat(shape, layout):
            return fragmented_array.FragmentedArray.splat(one, shape, layout)

        mgpu.mma(splat((64, 8), layouts.acc), splat((64, 8), layouts.lhs), splat((8, 8), layouts.rhs))

    work = _counted(body)
    assert (work.conversions, work.operations, work.integer_operations, work.tf32_flops) == (
        0, 768, 768, 2 * 64 * 8 * 8), work


def test_a_store_its_operand_guards_counts_the_lanes_that_take_it():
    """A store guarded by an operand (`inline_ptx`'s predicate: the first lane's) moves that lane's word
    alone; one guarded by a predicate the block sets itself of a constant moves what that predicate's lanes
    move (none), its setp an ISETP on every lane it issues on, and one of the data is unpriced, its lanes
    unknown."""
    def elected(ctx, ref):
        del ctx, ref
        i32 = ir.IntegerType.get_signless(32)
        word = arith.constant(i32, 1)
        mgpu_utils.inline_ptx("st.shared.u32 [$0], $1;", word, word, predicate=_thread(1))

    assert _counted(elected) == Work(shared_bytes=4)

    def guarded(held):
        def body(ctx, ref):
            del ctx
            i32 = ir.IntegerType.get_signless(32)
            word = held(ref)
            mgpu_utils.inline_ptx("{ .reg .pred p; setp.eq.u32 p, $1, 0; @p st.shared.u32 [$0], $1; }",
                                  arith.constant(i32, 1), word, has_side_effects=True)
        return body

    # A predicate the block sets of a constant: no lane holds it, so the store moves nothing; the setp issues.
    i32 = ir.IntegerType.get_signless
    assert _counted(guarded(lambda ref: arith.constant(i32(32), 1))) == Work(integer_operations=128)

    def loaded(ref):
        # A word of the data: which lanes hold the predicate set of it is unknown.
        value = memref.load(ref, [arith.constant(ir.IndexType.get(), 0)])
        return arith.bitcast(i32(32), value)

    with pytest.raises(emission.Unpriced):
        _counted(guarded(loaded))


def test_a_copy_through_the_launch_context_moves_its_shared_tile_once():
    """A copy a body asks its launch context for (`ctx.async_copy`, a gathered ring's TMA rows) moves its
    shared tile's bytes between device and shared memory once, whatever lanes issue it."""
    def copied(ctx, ref):
        ctx.async_copy(src_ref=ref, dst_ref=ref)

    assert _counted(copied) == Work(device_bytes=4 * 128, shared_bytes=4 * 128)


def test_a_tickets_elected_and_last_lanes_move_their_words_alone():
    """A ticket's PTX (`across.arrived`'s) guards its atomic by the lane it elects itself (`setp` on an
    operand whose lanes are known: the first thread) and its reset by the last arriver among it: the atomic
    moves one lane's word, the reset at most that lane's, where a block's own predicate once refused it; its
    two setps and its selp issue on the warpgroup's every lane."""
    def ticket(ctx, ref):
        del ctx, ref
        i32 = ir.IntegerType.get_signless(32)
        thread = arith.remui(mgpu_utils.thread_idx(), arith.constant(i32, 128))
        count = arith.constant(i32, 1)
        mgpu_utils.inline_ptx("""{
            .reg .pred elected, last;
            .reg .b32 before;
            setp.eq.u32 elected, $1, 0;
            @elected atom.acq_rel.gpu.global.add.u32 before, [$2], 1;
            setp.eq.and.u32 last, before, $3, elected;
            @last st.relaxed.gpu.global.u32 [$2], 0;
            selp.u32 $0, 1, 0, last;
            }""", thread, count, count, result_types=i32, has_side_effects=True)

    # Its atomic one lane's request into one sector, filled in part, its word sent and returned, an issue of
    # one warp.
    assert _counted(ticket) == Work(device_bytes=8 + 4, integer_operations=3 * 128, global_reductions=1,
                                    partial_reductions=1, control=32)


@pytest.mark.parametrize(("origin", "sectors"), [(0, 8), (8, 9)])
def test_an_atomic_stores_requests_read_its_views_origin_in_a_sector(origin, sectors):
    """One `.v2.f32` instruction per warp on sm90: each lane's adjacent pair covers eight bytes. A warp
    covers eight sectors from a sector's start and nine from eight bytes into one (`emission._view`)."""
    with generation.assumed("sm90"):
        work = inline_work.atomic_store_work(fragmented_array.WGStridedFragLayout((256,), vec_size=2), (256,),
                                             jnp.float32, (256,), (1,), origin, ADD, optimized=False)
    assert work == Work(pair_reductions=4 * sectors, device_bytes=256 * 4, control=128)


@pytest.mark.parametrize(("origin", "requests", "partial"), [(0, 32, 0), (4, 40, 16)])
def test_an_atomic_adds_sectors_filled_in_part_count_among_its_requests(origin, requests, partial):
    """An sm80 fp32 add of 256 floats, a float a lane, a warp's 32 consecutive floats an instruction
    (WG_STRIDED): from a sector's start each instruction requests 4 sectors, each filled whole, and from a
    float into one it requests 5, the two at its ends filled in part (`Work.partial_reductions`), which an
    A100 adds at a lower rate, the rest whole (`Work.whole_reductions`)."""
    with generation.assumed("sm80"):
        work = inline_work.atomic_store_work(fragmented_array.WGStridedFragLayout((256,), vec_size=1), (256,),
                                             jnp.float32, (256,), (1,), origin, ADD, optimized=False)
    assert work == Work(global_reductions=requests, partial_reductions=partial,
                        whole_reductions=requests - partial, device_bytes=256 * 4, control=256)


@pytest.mark.parametrize(("name", "dtype", "lane_bytes"), [
    ("sm90", jnp.float32, 8), ("sm80", jnp.float32, 4), ("sm90", jnp.bfloat16, 4)])
def test_an_atomic_store_of_an_accumulator_makes_eight_requests_a_warp_instruction(name, dtype, lane_bytes):
    """Mosaic GPU's atomic add of a 64 x 128 accumulator (a wgmma's on sm90, an mma.sync's on sm80) into a
    strided view of its buffer, read from the code the fork emits (`inline_work.atomic_store_work`): each
    warp instruction reaches eight sectors. An sm90 fp32 add moves two adjacent words per lane in
    `.v2.f32`, filling each sector where the scalar reference fills half. sm80 fp32 add moves a scalar and
    a bf16 add moves a pair in 32 bits. Each byte moves once, with one issue slot per lane per instruction
    (row 14289).
    """
    with generation.assumed(name):
        layout = (fragmented_array.WGMMA_LAYOUT if name == "sm90"
                  else MMALayouts.for_shape(jnp.dtype(jnp.float32), 64, 128).acc)
        work = inline_work.atomic_store_work(layout, (64, 128), dtype, (64, 128), (1024, 1), 0, ADD,
                                             optimized=False)
    moved = 64 * 128 * jnp.dtype(dtype).itemsize
    lane_issues = moved // lane_bytes
    requests = lane_issues // mgpu_utils.WARP_SIZE * 8
    # A 32-bit word a lane fills each of its sectors by half (`Work.partial_reductions`), a pair whole.
    reductions = ({"pair_reductions": requests} if lane_bytes == 8
                  else {"global_reductions": requests, "partial_reductions": requests})
    assert work == Work(device_bytes=moved, control=lane_issues, **reductions)


@pytest.mark.parametrize(("name", "dtype", "vector"), [("sm80", jnp.float32, 1), ("sm120", jnp.bfloat16, 2)])
def test_an_envelope_of_whole_and_half_filled_adds_prices_as_its_costlier_one(name, dtype, vector):
    """Two adds into global memory making the same L2 requests, a 32-bit word a lane (an A100's fp32 adds
    are scalar, a bf16 pair is one word): a 2048-element strided one's whole sectors and a 64 x 16
    accumulator's half-filled ones. Their envelope (`cost.most`: a conditional's arms, an add's origins)
    prices its reductions as the costlier one's, whichever of a part's two rates is the slower: an A100's
    half-filled sectors, an RTX PRO 6000's whole ones (row 16024: its half-filled requests priced at the whole
    rate less a negative correction, the envelope's were the cheaper add's)."""
    with generation.assumed(name):
        whole = inline_work.atomic_store_work(fragmented_array.WGStridedFragLayout((2048,), vec_size=vector),
                                              (2048,), dtype, (2048,), (1,), 0, ADD, optimized=False)
        half = inline_work.atomic_store_work(MMALayouts.for_shape(jnp.dtype(jnp.float32), 64, 16).acc,
                                             (64, 16), dtype, (64, 16), (1024, 1), 0, ADD, optimized=False)
        at = cost.rates(generation.gpu_target(), device=False)
    assert whole.global_reductions == half.global_reductions > 0, (whole, half)
    seconds = [cost.units(work, at)[0].reductions for work in (whole, half, cost.most([whole, half]))]
    assert seconds[0] != seconds[1] and seconds[2] == max(seconds[:2]), seconds


def test_a_launch_contexts_copy_counts_under_its_branch_and_loop():
    """A copy a body asks its launch context for inside a branch no lane takes, or under an issuer no lane
    holds, moves nothing, and inside a static loop of two trips moves its tile twice: it is counted where
    the body asks for it, under its issuer's guard."""
    def untaken(ctx, ref):
        with mgpu_utils.when(_thread(0)):
            ctx.async_copy(src_ref=ref, dst_ref=ref)

    assert _counted(untaken) == Work()

    def unissued(ctx, ref):
        # Its issuer a predicate no lane holds.
        ctx.async_copy(src_ref=ref, dst_ref=ref, predicate=_thread(0))

    assert _counted(unissued) == Work()

    def looped(ctx, ref):
        index = ir.IndexType.get()
        lower, upper, step = (arith.constant(index, value) for value in (0, 2, 1))
        for_op = scf.ForOp(lower, upper, step)
        with ir.InsertionPoint(for_op.body):
            ctx.async_copy(src_ref=ref, dst_ref=ref)
            scf.YieldOp([])

    assert _counted(looped) == Work(device_bytes=2 * 4 * 128, shared_bytes=2 * 4 * 128)


def test_a_comparison_reads_its_sides_at_their_width_and_signedness():
    """A thread's index less one compared unsigned with 32 bits' largest (PTX's octal `037777777777`, and
    arith's `ult` against -1) holds on the first lane alone, its -1 being that largest: a store it guards
    moves one word (its setp an ISETP a lane), and a branch on it runs one lane's."""
    def octal(ctx, ref):
        del ctx, ref
        i32 = ir.IntegerType.get_signless(32)
        below = arith.subi(arith.remui(mgpu_utils.thread_idx(), arith.constant(i32, 128)),
                           arith.constant(i32, 1))
        mgpu_utils.inline_ptx("{ .reg .pred p; setp.eq.u32 p, $1, 037777777777; @p st.shared.u32 [$0], $1; }",
                              arith.constant(i32, 1), below, has_side_effects=True)

    assert _counted(octal) == Work(shared_bytes=4, integer_operations=128)

    def unsigned(ctx, ref):
        del ctx
        i32 = ir.IntegerType.get_signless(32)
        below = arith.subi(arith.remui(mgpu_utils.thread_idx(), arith.constant(i32, 128)),
                           arith.constant(i32, 1))
        with mgpu_utils.when(arith.cmpi(arith.CmpIPredicate.uge, below, arith.constant(i32, 127))):
            _scaled(ref)

    assert _counted(unsigned) == Work(operations=32, shared_bytes=2 * 4)


def test_a_body_one_warps_role_runs_counts_that_warps_lanes_alone():
    """A body the second warp's role runs (`plgpu.warp_map`) issues its multiply over that warp's 32 lanes
    and moves their 32 words through shared memory, not a warpgroup's 128."""
    def body(ctx, ref):
        del ctx
        _scaled(ref)

    def kernel(out_gmem, smem):
        del out_gmem

        @plgpu.warp_map
        def _(warp):
            pl.when(warp == 1)(lambda: plgpu.inline_mgpu(arg_types=(plgpu.RefType(),))(body)(smem))

    launched = plgpu.kernel(kernel, out_type=_ROW, num_threads=1, thread_name="wg",
                            scratch_types=[plgpu.SMEM((128,), jnp.float32)])
    counted = emission.emitted(jax.make_jaxpr(launched)().jaxpr, 1, "wg").roles[0].fixed
    assert (counted.operations, counted.shared_bytes) == (32, 2 * 4 * 32)


def test_a_short_loops_trips_each_take_their_own_lanes():
    """A loop of four trips each storing the word of the lane its trip names (`thread == trip`) moves four
    words: each trip walked at its own induction value (an own band's row a trip selects), where a trip
    walked once with its induction unknown stored every lane's word each trip."""
    def body(ctx, ref):
        del ctx
        index, i32 = ir.IndexType.get(), ir.IntegerType.get_signless(32)
        lower, upper, step = (arith.constant(index, value) for value in (0, 4, 1))
        for_op = scf.ForOp(lower, upper, step)
        with ir.InsertionPoint(for_op.body):
            trip = arith.index_cast(i32, for_op.induction_variable)
            with mgpu_utils.when(arith.cmpi(arith.CmpIPredicate.eq, mgpu_utils.thread_idx(), trip)):
                memref.store(arith.constant(ir.F32Type.get(), 1.0), ref,
                             [arith.index_cast(index, mgpu_utils.thread_idx())])
            scf.YieldOp([])

    assert _counted(body).shared_bytes == 4 * 4


def test_an_address_through_chained_element_pointers_keeps_each_index_lanes():
    """A word each lane addresses through two element pointers, its own word's then a uniform index past it
    (`llvm.getelementptr` of a lane's pointer): every lane's address its own, 128 words moved, where the
    second index's lanes alone (one address) moved one."""
    def body(ctx, ref, uniform):
        del ctx
        from jax._src.lib.mlir.dialects import llvm

        f32 = ir.F32Type.get()
        lane = mgpu_utils.getelementptr(mgpu_utils.memref_ptr(ref), [mgpu_utils.thread_idx()], f32)
        llvm.load(f32, mgpu_utils.getelementptr(lane, [uniform.registers.item()], f32))

    assert _counted(body, 0).shared_bytes == 4 * 128


def test_element_pointers_of_mixed_widths_cancel_by_their_bytes_and_a_narrow_index_reads_signed():
    """Two element pointers of a lane, its word's (4 bytes) then minus four times its index in bytes (an i16
    index of -4 times the lane, `arith.trunci` of it, over bytes): every lane's address the same, one word
    moved, as the bytes cancel; read unscaled, or unsigned (-4 as 65532), the lanes stay apart."""
    def body(ctx, ref):
        del ctx
        from jax._src.lib.mlir.dialects import llvm

        f32, i8, i16 = (ir.F32Type.get(), ir.IntegerType.get_signless(8), ir.IntegerType.get_signless(16))
        thread = mgpu_utils.thread_idx()
        word = mgpu_utils.getelementptr(mgpu_utils.memref_ptr(ref), [thread], f32)
        back = arith.trunci(i16, arith.muli(thread, arith.constant(ir.IntegerType.get_signless(32), -4)))
        llvm.load(f32, mgpu_utils.getelementptr(word, [back], i8))

    assert _counted(body).shared_bytes == 4
