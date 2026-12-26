"""Values a launch's warpgroups or CTAs each hold a part of, joined across them: the consumer warpgroups'
parts of one tile summed in their order and stored once (`summing`, `summed_across`), and a CTA pair's parts
totalled on both (`total_across_pair`)."""

import dataclasses
from collections.abc import Callable

import jax
from jax import numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.mosaic.gpu import fragmented_array as mgpu_fragments, utils as mgpu_utils
from jax.experimental.pallas import mosaic_gpu as plgpu
from jax.extend.mlir import ir

from dew.nn.kernels.templates import rings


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


def _across_pair(value, scratch: dict, leader: Callable, partner: Callable):
    """The pair's protocol (`total_across_pair`'s): once both CTAs are in the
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


def pair_summing(shape: tuple[int, ...]) -> dict:
    """A pair's part's allocations for `pl.run_scoped`, in each CTA of a pair alike: the fp32 buffer the
    partner's part lands in (the leader's alone read), the barrier its bytes complete, and the cluster's
    barrier both CTAs arrive at once in the scope."""
    return {'part': plgpu.SMEM(shape, jnp.float32), 'landed': plgpu.Barrier(num_arrivals=1, num_barriers=1),
            'entered': plgpu.ClusterBarrier(collective_axes=(rings.CLUSTER,), num_arrivals=1)}


def pair_totaling(shape: tuple[int, ...]) -> dict:
    """`total_across_pair`'s allocations for `pl.run_scoped`, in each CTA of a pair alike: `pair_summing`'s,
    and the buffer the leader's total lands in in the partner, with the barrier its bytes complete."""
    return {**pair_summing(shape), 'total': plgpu.SMEM(shape, jnp.float32),
            'returned': plgpu.Barrier(num_arrivals=1, num_barriers=1)}


def total_across_pair(value, scratch: dict) -> jax.Array:
    """A tile's two fp32 parts, one in each CTA of a pair (`value`), added on the leader and the total
    handed back to the partner through its distributed shared memory,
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


