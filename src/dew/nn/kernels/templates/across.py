"""Values a launch's warpgroups or programs each hold a part of, joined across them: the last of a launch's
programs to arrive at a semaphore (`arrived`), and the consumer warpgroups' parts of one tile summed in their
order and stored once (`summing`, `summed_across`)."""

import dataclasses
from collections.abc import Callable

import jax
import numpy as np
from jax import numpy as jnp
from jax._src.lib.mlir.dialects import llvm
from jax.experimental import pallas as pl
from jax.experimental.mosaic.gpu import fragmented_array as mgpu_fragments, utils as mgpu_utils
from jax.experimental.pallas import mosaic_gpu as plgpu
from jax.extend.mlir import ir
from jax.extend.mlir.dialects import arith

from dew.nn.kernels.templates import resources, rings, swizzling


def arrived(counter, contributors) -> jax.Array:
    """1 where this consumer warpgroup is the last of `contributors` to arrive at `counter` (a GPU-scope
    semaphore each arrives at once, `Family.fixed_up`'s), else 0, an int32 scalar: one of its threads adds
    one to the count by an atomic that releases the warpgroup's writes before it (a barrier first, so every
    thread's are) and acquires every earlier arrival's; the last, which reads `contributors - 1` before its
    add, sets the count back to zero for the next launch, and a barrier's reduction tells every thread of
    the warpgroup which it is, as its warp's lane 0 holds it (`uniform`): ptxas holds the reduction's verdict
    lane by lane, so the merge's branch on it was divergent to it and serialized every warpgroup MMA of the
    launch (C7520, a GEMM whose programs share tiles at 1.23x XLA's time, row 10151). One atomic and no wait:
    a program spinning on a peer the GPU never scheduled hangs (row 4732), where an atomic ticket's last
    arriver merges (CUTLASS's and Triton's split-K semaphores alike)."""
    scalar = plgpu.Layout.WG_SPLAT(())

    inline = plgpu.inline_mgpu(arg_types=(plgpu.RefType(), scalar),
                               return_type=plgpu.ShapeDtypeStruct((), jnp.dtype(jnp.int32), layout=scalar))
    return uniform(inline(Ticket())(counter, jnp.asarray(contributors, jnp.int32)))


@dataclasses.dataclass(frozen=True)
class Ticket:
    """`arrived`'s body (`plgpu.inline_mgpu`'s): one elected thread's atomic add to the counter `ref`, the
    count set back to zero by the last of `count` arrivals, and the barrier's reduction of which it is, as
    every thread of the warpgroup holds it. A form of its own type, so a launch holding it is keyed by it
    (`kept_lowerings`), not its identity."""

    def __call__(self, ctx, ref, count):
        del ctx
        i32 = ir.IntegerType.get_signless(32)
        mgpu_utils.warpgroup_barrier()
        thread = arith.remui(mgpu_utils.thread_idx(), mgpu_utils.c(resources.THREADS, i32))
        before_last = arith.subi(count.registers.item(), mgpu_utils.c(1, i32))
        last = mgpu_utils.inline_ptx(
            f"""{{
            .reg .pred elected, last;
            .reg .b32 before;
            setp.eq.u32 elected, $1, 0;
            mov.b32 before, 0;
            @elected atom.acq_rel.gpu.global.add.u32 before, [$2], 1;
            setp.eq.and.u32 last, before, $3, elected;
            @last st.relaxed.gpu.global.u32 [$2], 0;
            bar.red.or.pred last, $4, {resources.THREADS}, last;
            selp.u32 $0, 1, 0, last;
            }}""",
            thread, mgpu_utils.memref_ptr(ref), before_last, mgpu_utils.warpgroup_barrier_idx(sync=False),
            result_types=i32, has_side_effects=True, convergent=True)
        return mgpu_fragments.FragmentedArray.splat(last, (), is_signed=True)


def uniform(value) -> jax.Array:
    """`value`, an int32 scalar each thread of a warpgroup holds (a verdict its consumers' published words
    make, each thread reading them from shared memory), as its warp's lane 0 holds it: one `shfl.sync.idx`
    from a constant lane, whose result ptxas holds in a uniform register where a load's it holds lane by lane.
    So a branch on it is not divergent, and the addresses formed under it (a paged decode's TMA coordinates
    from its page table) are formed once, not by an elect loop over the lanes (row 7898). Where every lane
    holds the same value it is that value."""
    scalar = plgpu.Layout.WG_SPLAT(())
    inline = plgpu.inline_mgpu(arg_types=(scalar,),
                               return_type=plgpu.ShapeDtypeStruct((), jnp.dtype(jnp.int32), layout=scalar))
    return inline(LANE_ZERO)(jnp.asarray(value, jnp.int32))


@dataclasses.dataclass(frozen=True)
class LaneZero:
    """`uniform`'s body (`plgpu.inline_mgpu`'s): a thread's scalar as its warp's lane 0 holds it, one
    `shfl.sync.idx` a thread, a register's move between lanes, no synchronization of shared memory or a
    barrier (the checker reads its type, tests/ring_protocol.py)."""

    def __call__(self, ctx, value):
        del ctx
        return mgpu_fragments.FragmentedArray.splat(lane_value(value.registers.item(), 0), (), is_signed=True)


LANE_ZERO = LaneZero()
"""The one `LaneZero` body every `uniform` inlines."""


@dataclasses.dataclass(frozen=True, eq=False)
class ScaleSmem:
    """`scale_smem`'s body (`plgpu.inline_mgpu`'s): scales every 16-bit element of a shared-memory tile in
    place by a scalar power of two (swizzle-agnostic since scalar multiplication commutes with every
    permutation), avoiding layout inference on small or swizzled query stages (row 5274). Equal only to
    itself, so the weak record of its counted work (`inline_work.body_work`) is keyed by the very body a
    trace holds: by value, an equal body's record kept a dropped one's key and lost the live one's (the base
    review of 09b477e3d, F1)."""

    words: int
    pair: int
    bf16: bool

    def __call__(self, ctx, ref) -> None:
        del ctx
        i32 = ir.IntegerType.get_signless(32)
        base = mgpu_utils.memref_ptr(ref)
        thread = arith.remui(mgpu_utils.thread_idx(), mgpu_utils.c(resources.THREADS, i32))
        pair = mgpu_utils.c(self.pair, i32)
        zero = mgpu_utils.c(0, i32)
        for word in range(0, self.words, resources.THREADS):
            offset = arith.addi(thread, mgpu_utils.c(word, i32))
            ptr = mgpu_utils.getelementptr(base, [offset], i32)
            loaded = llvm.load(i32, ptr)
            if self.bf16:
                scaled = mgpu_utils.inline_ptx("fma.rn.bf16x2 $0, $1, $2, $3;", loaded, pair, zero,
                                               result_types=i32)
            else:
                scaled = mgpu_utils.inline_ptx("mul.rn.f16x2 $0, $1, $2;", loaded, pair, result_types=i32)
            llvm.store(scaled, ptr)
        mgpu_utils.warpgroup_barrier()


def scale_smem(ref, power: float, *, swizzle: int, interpret: bool = False) -> None:
    """Scales every 16-bit element of shared-memory tile `ref` in place by `power` (a power of two),
    swizzle-agnostically (`ScaleSmem`): avoids a separate XLA pass over the query before the launch
    (row 5274, ~1.5 us at batch 1)."""
    if power == 1.0:
        return
    if interpret:
        ref[...] = ref[...] * jnp.asarray(power, ref.dtype)
        return
    dtype = jnp.dtype(ref.dtype)
    elements = int(np.prod(ref.shape))
    words = elements // 2
    if swizzle is None or dtype.itemsize != 2 or words % resources.THREADS != 0:
        raise ValueError(f"scale_smem takes an explicitly swizzled 16-bit tile of whole warpgroup word "
                         f"stripes, not {ref.shape} {dtype} swizzle={swizzle}")
    bf16 = dtype == jnp.dtype(jnp.bfloat16)
    bits = (int(np.float32(power).view(np.uint32) >> 16) if bf16
            else int(np.float16(power).view(np.uint16)))
    pair = bits | (bits << 16)
    transforms = () if swizzle == swizzling.UNSWIZZLED else swizzling.swizzle_transforms(dtype, swizzle)
    ref_type = plgpu.RefType(transforms) if transforms else plgpu.RefType()
    plgpu.inline_mgpu(arg_types=(ref_type,))(ScaleSmem(words, pair, bf16))(ref)


def lane_value(value: ir.Value, lane: int) -> ir.Value:
    """The int32 `value` (an MLIR value of a lane-level body, `plgpu.inline_mgpu`'s) that the warp's lane
    `lane` holds, as every lane of the warp holds it: one `shfl.sync.idx` from that constant lane, whose
    result ptxas holds in a uniform register (`uniform`, row 7898). Its warp's lanes all run it; a lane
    past the warp's is refused, whose shuffle would read no lane."""
    if not 0 <= lane < mgpu_utils.WARP_SIZE:
        raise ValueError(f"lane {lane} is no lane of a warp's {mgpu_utils.WARP_SIZE}")
    i32 = ir.IntegerType.get_signless(32)
    return mgpu_utils.inline_ptx(f"shfl.sync.idx.b32 $0, $1, {lane}, 0x1f, 0xffffffff;", value,
                                 result_types=i32, convergent=True)


def parts_pitch(columns: int) -> int:
    """The floats each row of a tile's part spans (`summing`): `columns`, or past them to the nearest pitch
    of 8 or 24 floats past a multiple of 32, where a warp's fragment stores, 4 rows of 8 floats a phase, fill
    each bank once; rows a multiple of 32 floats long put the 4 rows on the same banks, 16 past one 2 on
    each."""
    if columns % 32 in (8, 24):
        return columns
    return columns + min((target - columns) % 32 for target in (8, 24))


def summing(shape: tuple[int, ...], consumers: int) -> dict:
    """`summed_across`' allocations for `pl.run_scoped` (collective across the consumers, in a scope after
    the walk's, whose shared memory it reuses): every consumer's fp32 part but the first's, the barrier they
    arrive at once theirs is written, and the one the first arrives at once it has read them; none for one
    consumer, whose part is the sum."""
    if consumers == 1:
        return {}
    # A tile's rows `parts_pitch` floats apart (`summed_across` reads its columns before the pad).
    padded = (*shape[:-1], parts_pitch(shape[-1])) if len(shape) == 2 else shape
    return {'parts': plgpu.SMEM((consumers - 1, *padded), jnp.float32),
            'ready': plgpu.Barrier(num_arrivals=consumers - 1, num_barriers=1),
            'read': plgpu.Barrier(num_arrivals=1, num_barriers=1)}


def summed_across(value, scratch: dict, wg, consumers: int, store: Callable) -> None:
    """The consumers' fp32 parts of one tile (each consumer's `value`) added and stored once: every consumer
    but the first leaves its part in `scratch` (`summing`'s, scoped) and arrives at its `ready`, then waits
    until the first has read every part (`read`), so the scratch serves the next sum; the first waits, adds
    them in the consumers' order (one sum, the same each run), arrives at `read` and stores the total
    (`store(total)`). One consumer stores its own."""
    if consumers == 1:
        store(value)
        return
    parts, ready, read = scratch['parts'], scratch['ready'], scratch['read']

    def part(index):
        # A part's columns, before its rows' pad (`summing`).
        return parts.at[index, :, pl.ds(0, value.shape[-1])] if value.ndim == 2 else parts.at[index]

    @pl.when(wg > 0)
    def _():
        part(wg - 1)[...] = value
        plgpu.barrier_arrive(ready.at[0])
        plgpu.barrier_wait(read.at[0])

    @pl.when(wg == 0)
    def _():
        plgpu.barrier_wait(ready.at[0])
        total = value
        for other in range(consumers - 1):
            total = total + part(other)[...]
        plgpu.barrier_arrive(read.at[0])
        store(total)


def pair_summing(shape: tuple[int, ...]) -> dict:
    """`summed_across_pair`'s allocations for `pl.run_scoped`, in each CTA of a pair alike: the fp32 buffer
    the partner's part lands in (the leader's alone read), the barrier its bytes complete, and the cluster's
    barrier both CTAs arrive at once in the scope."""
    return {'part': plgpu.SMEM(shape, jnp.float32), 'landed': plgpu.Barrier(num_arrivals=1, num_barriers=1),
            'entered': plgpu.ClusterBarrier(collective_axes=(rings.CLUSTER,), num_arrivals=1)}


def summed_across_pair(value, scratch: dict, store: Callable) -> None:
    """A tile's two fp32 parts, one in each CTA of a pair (`mosaic_sm100.PAIRED`'s, along `rings.CLUSTER`:
    `value`, as each CTA holds it), added once on the leader and stored there (`store(total)`): the partner
    writes its part into the leader's shared memory through the cluster's distributed shared memory
    (`plgpu.async_store_smem`), its bytes completing the leader's `landed` barrier, which the leader waits on
    before it adds; it writes only once both CTAs are in the scope (`entered`), so the leader's buffer and
    barrier are the scope's, not an earlier scope's allocations over the same shared memory. A collective
    backward's partials (dQ's of a 2-CTA dK/dV walk) reach one global add instead of two. One sum a scope
    (`pair_summing`'s): a scope's buffer holds one tile's part."""
    def stored(total) -> None:
        store(total)

    _across_pair(value, scratch, stored, lambda: None)


def _across_pair(value, scratch: dict, leader: Callable, partner: Callable):
    """The pair's one protocol, `summed_across_pair`'s and `total_across_pair`'s: once both CTAs are in the
    scope (`entered`), the partner's part stored into the leader's `part` through distributed shared memory,
    its bytes completing the leader's `landed`, which the leader waits on before it adds; then the leader's
    continuation on the total (`leader(total)`), the partner's on nothing (`partner()`), each's value
    returned in its CTA."""
    def leading():
        plgpu.barrier_wait(scratch['landed'].at[0])
        return leader(value + scratch['part'][...])

    def partnering():
        plgpu.async_store_smem(value, scratch['part'], scratch['landed'].at[0], cluster_idx=jnp.int32(0),
                               cluster_dim=rings.CLUSTER)
        return partner()

    plgpu.barrier_arrive(scratch['entered'])
    plgpu.barrier_wait(scratch['entered'])
    return jax.lax.cond(jax.lax.axis_index(rings.CLUSTER) == 0, leading, partnering)


def pair_totaling(shape: tuple[int, ...]) -> dict:
    """`total_across_pair`'s allocations for `pl.run_scoped`, in each CTA of a pair alike: `pair_summing`'s,
    and the buffer the leader's total lands in in the partner, with the barrier its bytes complete."""
    return {**pair_summing(shape), 'total': plgpu.SMEM(shape, jnp.float32),
            'returned': plgpu.Barrier(num_arrivals=1, num_barriers=1)}


def total_across_pair(value, scratch: dict) -> jax.Array:
    """A tile's two fp32 parts, one in each CTA of a pair (`value`), added on the leader
    (`summed_across_pair`) and the total handed back to the partner through its distributed shared memory,
    so both hold it: a row wider than one CTA's shared memory reduced over a pair (QuACK's cluster
    reduction), each CTA then mapping its own half by the row's total. Its scratch (`pair_totaling`'s) serves
    total after total: the partner stores its next part only once the leader's total for this one, sent after
    the leader read this part, has landed, and the leader its next total only once that part has."""
    def leader(total):
        plgpu.async_store_smem(total, scratch['total'], scratch['returned'].at[0],
                               cluster_idx=jnp.int32(1), cluster_dim=rings.CLUSTER)
        return total

    def partner():
        plgpu.barrier_wait(scratch['returned'].at[0])
        return scratch['total'][...]

    return _across_pair(value, scratch, leader, partner)


MERGED_REGISTERS = 64
"""The registers a thread of a merging role holds the partials it reads ahead of combining them in
(`Family.fixed_up`): as many partials as fit, at least one (an H100's 16-row decode's at 64 columns 10, its
tile's 8 and its two statistics' 1 each; a GEMM's 128 x 128 fp32 tile 128). One partial read at a time
waited each read behind the last one's combine."""


def merge_spans(summed, held: int, unit: int) -> tuple[int | None, list[tuple[int, int | None]]]:
    """The place among a partial's leaves of its widest 2-D leaf and the column spans `(start, width)`
    `Family.fixed_up` merges it in: as few as bring its registers a thread (`held`) within
    `MERGED_REGISTERS`, each a whole number of the family's `unit` columns (`Issuer.sliced_columns`:
    mma.sync's 32 at one row warp, whose layout casts no 80-column span; row 14073) dividing its columns;
    none and one whole span `(0, None)` where it already fits, has no 2-D leaf, or no such split exists."""
    leaves = jax.tree.leaves(summed)
    tiles = [place for place, leaf in enumerate(leaves) if leaf.ndim == 2]
    if held <= MERGED_REGISTERS or not tiles:
        return None, [(0, None)]
    widest = max(tiles, key=lambda place: leaves[place].size)
    columns = leaves[widest].shape[1]
    slices = -(-held // MERGED_REGISTERS)
    while slices < columns // unit and (columns % slices or (columns // slices) % unit):
        slices += 1
    if columns % slices or (columns // slices) % unit:
        return None, [(0, None)]
    width = columns // slices
    return widest, [(start, width) for start in range(0, columns, width)]


def sliced(value, widest: int | None, start: int, width: int):
    """`value`'s leaves with its `widest`-th (`merge_spans`) cut to `width` columns from `start`."""
    leaves, tree = jax.tree.flatten(value)
    return jax.tree.unflatten(tree, [leaf[:, start:start + width] if place == widest else leaf
                                     for place, leaf in enumerate(leaves)])


def joined(parts: list, widest: int | None):
    """The merged slices `parts` (`sliced`'s) as one value: their `widest`-th leaves side by side, every other
    leaf the last slice's (a column-separable merge leaves them alike)."""
    flat = [jax.tree.flatten(part)[0] for part in parts]
    return jax.tree.unflatten(jax.tree.structure(parts[0]), [
        jnp.concatenate([each[place] for each in flat], axis=1) if place == widest else flat[-1][place]
        for place in range(len(flat[0]))])
