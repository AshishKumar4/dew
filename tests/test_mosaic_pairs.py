"""`dew.nn.kernels.templates.mosaic`'s pairs of CTAs, async refs and tile schedulers under Mosaic GPU's
interpreter, which is coverage, not proof (its waits are no-ops); each kernel also lowers here and runs in
the GPU gate."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import INTERPRETS, on_the_host
from jax.experimental import pallas as pl
from jax.experimental.pallas import mosaic_gpu as plgpu
from kernel_compile import lowered_for
from test_mosaic_toolkit import INTERPRETED, _warp_groups

from dew.nn import programs
from dew.nn.kernels import generation
from dew.nn.kernels.templates import across, handoffs, mosaic, rings, swizzling

pytestmark = pytest.mark.kernel


def test_a_pairs_parts_sum_on_its_leader_through_distributed_shared_memory():
    """`across.summed_across_pair` lowers for a B200's CTA pair: the partner's fp32 part stored into the
    leader's shared memory through the cluster, the leader's barrier waited before it adds (row 16566: a
    2-CTA backward's partial sums reaching one global add)."""
    shape = (64, 128)

    def body(out_gmem):
        def scoped(out_smem, **scratch):
            def store(total):
                _stored(total, out_smem, out_gmem)

            rank = jax.lax.axis_index("cluster").astype(jnp.float32)
            part = plgpu.layout_cast(jnp.full(shape, 1.0, jnp.float32), plgpu.Layout.WGMMA) * (rank + 1.0)
            across.summed_across_pair(part, scratch, store)

        pl.run_scoped(scoped, plgpu.SMEM(shape, jnp.float32), **across.pair_summing(shape))

    summed = _one_pair(body, jax.ShapeDtypeStruct(shape, jnp.float32))

    _lowers_alone(summed, "sm100")
    # The partner's part crosses the cluster as shared-memory bytes the count prices, its role's alone.
    _, partner = _counted(summed, "sm100", warpgroups=1, axis=None, cluster={"cluster": 2}).roles
    assert partner.fixed.shared_bytes == 64 * 128 * 4


@INTERPRETS
def test_an_async_ref_hands_one_roles_values_to_another_turn_by_turn():
    """`handoffs.Buffers` opened (`AsyncRef`) hands a role's values to another round a ring of two buffers,
    each turn's put waiting for the turn two before to be given back, so five turns sum as stored, and the
    producer's drain leaves its barriers clean for a later scope (row 16566: Tawa's asynchronous reference
    between compute roles)."""
    turns, block = 5, (8, 128)
    buffers = handoffs.Buffers(2, block, jnp.float32)

    def body(out_gmem):
        def scoped(slots, full, empty, out_smem):
            ref = buffers.opened(slots, full, empty)
            wg = jax.lax.axis_index("wg")

            @pl.when(wg == 0)
            def _():
                @pl.loop(0, turns)
                def _(counter):
                    ref.put(ref.turn(counter), jnp.full(block, 1.0, jnp.float32) * (counter + 1).astype(
                        jnp.float32))

                ref.drain(turns)

            @pl.when(wg == 1)
            def _():
                def step(counter, total):
                    turn = ref.turn(counter)
                    value = ref.get(turn)[...]
                    ref.release(turn)
                    return total + value

                _stored(jax.lax.fori_loop(0, turns, step, jnp.zeros(block, jnp.float32)), out_smem, out_gmem)

        pl.run_scoped(scoped, *buffers.scratch(), plgpu.SMEM(block, jnp.float32), collective_axes="wg")

        # A later scope's barrier over the same shared memory, which starts clean only past the drain.
        def met(barrier):
            plgpu.barrier_arrive(barrier)
            plgpu.barrier_wait(barrier)

        pl.run_scoped(met, plgpu.Barrier(num_arrivals=2), collective_axes="wg")

    summed = _warp_groups(body, block, INTERPRETED)()
    np.testing.assert_array_equal(np.asarray(summed), np.full(block, turns * (turns + 1) / 2, np.float32))


def _stored(value, smem, gmem) -> None:
    """`value` written to `smem`, fenced and copied to device memory at `gmem`, its copy awaited."""
    smem[...] = value
    plgpu.commit_smem()
    plgpu.copy_smem_to_gmem(smem, gmem)
    plgpu.wait_smem_to_gmem(0)


def _one_pair(body, out_type):
    """A kernel of `body` on one cluster of two CTAs (a pair, along `rings.CLUSTER`; the grid counts
    clusters), its output `out_type`."""
    return plgpu.kernel(body, out_type=out_type, grid=(1,), grid_names=("x",), cluster=(2,),
                        cluster_names=(rings.CLUSTER,), compiler_params=mosaic.compiler_params())


def _lowers_alone(kernel, target: str) -> None:
    """`kernel` (taking no operands) lowers for `target` to one Mosaic GPU call."""
    from dew.nn.kernels.lowered import kernel_calls

    lowered = lowered_for(kernel, (), target)
    assert [call.kind for call in kernel_calls(lowered, unrun=True)] == ["mosaic_gpu"]


def _counted(kernel, target: str, **settings):
    """`kernel`'s body as the counter counts a launch's (`emission.emitted`) on `target`, in a kernel's
    forms (so its controls are priced as its architecture lowers them): each role's work."""
    from jax.extend import core as jcore

    from dew._rime import op_work as operation_work
    from dew.nn.kernels.templates import emission

    closed = jax.make_jaxpr(kernel)()
    (body,) = [inner for eqn in programs.equations(closed.jaxpr) if eqn.primitive in programs.NATIVE_KERNELS
               for inner in jcore.jaxprs_in_params(eqn.params)]
    with generation.assumed(target):
        return emission.emitted(body, **settings, forms=operation_work.APPROXIMATE_FORMS)


def test_a_launch_claiming_pending_tiles_lowers_and_is_counted():
    """A launch whose programs claim pending tiles as they free (`plgpu.dynamic_scheduling_loop`, a B200's
    cluster launch control) lowers and is counted, each claim's read of its 16-byte answer and its one write
    a CTA (`transfer_work.ACROSS_CLUSTER`) priced with the walk (row 16566: a persistent launch's tiles
    balanced as it runs, with no second protocol beside JAX's)."""
    row = (128,)

    def body(out_gmem):
        def scoped(out_smem):
            @plgpu.dynamic_scheduling_loop(("x",), thread_axis="wg")
            def _(loop):
                index = loop.index[0]

                @pl.when(jax.lax.axis_index("wg") == 0)
                def _():
                    _stored(jnp.full(row, 1, jnp.int32) * index, out_smem, out_gmem.at[index])

        pl.run_scoped(scoped, plgpu.SMEM(row, jnp.int32), collective_axes="wg")

    claimed = plgpu.kernel(body, out_type=jax.ShapeDtypeStruct((8, *row), jnp.int32), grid=(8,),
                           grid_names=("x",), num_threads=2, thread_name="wg",
                           compiler_params=mosaic.compiler_params())
    _lowers_alone(claimed, "sm100")
    # The warpgroup that stages no output: its ask (its CTA's answer written once, for the first warpgroup)
    # and its query's read of the answer.
    _, asking = _counted(claimed, "sm100", warpgroups=2, axis="wg").roles
    assert asking.fixed.shared_bytes == 16


def test_a_scheduler_hands_the_tiles_it_claims_to_its_roles():
    """`persistent.claiming` claims a launch's tiles as its program frees them (a B200's cluster launch
    control) and hands each to the launch's other roles through an `AsyncRef` (`claimed`), each visiting
    each tile once: it lowers for a B200 and is counted, the scheduler's claims priced (row 16566 D: MPK's
    scheduler and its workers)."""
    from dew.nn.kernels.templates import persistent

    row = (128,)
    buffers = persistent.claims(1)

    def body(out_gmem):
        def scoped(out_smem, slots, full, empty, **allocations):
            tiles = buffers.opened(slots, full, empty)
            wg = jax.lax.axis_index("wg")

            @pl.when(wg == 1)
            def _():
                persistent.claiming(("x",), tiles, allocations)

            @pl.when(wg == 0)
            def _():
                def visit(counter, scheduled, done):
                    del counter, done
                    tile = scheduled.tile
                    _stored(jnp.full(row, 1, jnp.int32) * tile, out_smem, out_gmem.at[tile])

                def schedule(index):
                    return persistent.Scheduled(active=True, steps=1, views={}, tile=index[0])

                persistent.claimed(tiles, schedule, visit)

        pl.run_scoped(scoped, plgpu.SMEM(row, jnp.int32), *buffers.scratch(),
                      **persistent.claiming_scratch(("x",)), collective_axes="wg")

    scheduled = plgpu.kernel(body, out_type=jax.ShapeDtypeStruct((8, *row), jnp.int32), grid=(8,),
                             grid_names=("x",), num_threads=2, thread_name="wg",
                             compiler_params=mosaic.compiler_params())
    _lowers_alone(scheduled, "sm100")
    # The scheduler's ask and read of each claim's answer, beside its hand-offs' stores.
    _, scheduler = _counted(scheduled, "sm100", warpgroups=2, axis="wg").roles
    assert scheduler.fixed.shared_bytes >= 2 * 16


def test_a_pairs_parts_total_on_both_of_its_ctas():
    """`across.total_across_pair` lowers for a B200's CTA pair and is counted: the partner's part crosses to
    the leader and the leader's total back, each the tile's bytes in the role that stores it (row 16566 C1:
    a row wider than one CTA's shared memory reduced over a pair, each half then mapped by its total)."""
    shape = (64, 128)

    def body(out_gmem):
        def scoped(out_smem, **scratch):
            rank = jax.lax.axis_index("cluster").astype(jnp.float32)
            part = plgpu.layout_cast(jnp.full(shape, 1.0, jnp.float32), plgpu.Layout.WGMMA) * (rank + 1.0)
            cta = jax.lax.axis_index("cluster")
            _stored(across.total_across_pair(part, scratch), out_smem, out_gmem.at[cta])

        pl.run_scoped(scoped, plgpu.SMEM(shape, jnp.float32), **across.pair_totaling(shape))

    totaled = _one_pair(body, jax.ShapeDtypeStruct((2, *shape), jnp.float32))
    _lowers_alone(totaled, "sm100")
    leader, partner = _counted(totaled, "sm100", warpgroups=1, axis=None, cluster={"cluster": 2}).roles
    tile = 64 * 128 * 4
    assert (leader.fixed.shared_bytes >= tile, partner.fixed.shared_bytes >= tile) == (True, True)


def _peer_exchange(fault: str | None = None):
    """A CTA pair's kernel exchanging halves through `handoffs.PeerBuffers` over two turns of one slot: each
    CTA's warpgroup gives its part of its own CTA's slot and the same part of its peer's (`given`) and states
    its slot filled (`filled`), and the leader's collective products read both CTAs' slots (`get`), their
    commit giving them back on both (`release`). A `fault`: each CTA giving its slot back itself ("local"),
    or the leader's products reading on its own slot's fill alone ("unfilled")."""
    from dew.nn.kernels.templates import handoffs, rings

    buffers = handoffs.PeerBuffers(1, (2, 64, 64), jnp.bfloat16)
    left = plgpu.SMEM((128, 64), jnp.bfloat16, transforms=swizzling.swizzle_transforms(jnp.bfloat16, 128))

    def body(out_gmem):
        def scoped(slots, full, empty, ready, lhs, acc):
            peers = buffers.opened(slots, full, empty, ready)
            cta = jax.lax.axis_index(rings.CLUSTER)
            lhs[...] = jnp.zeros(lhs.shape, lhs.dtype)
            plgpu.commit_smem()
            for counter in range(2):
                turn = peers.turn(counter)
                peers.given(turn, jnp.full((64, 64), counter + 1, jnp.bfloat16),
                            jnp.full((64, 64), counter + 3, jnp.bfloat16), at=(cta,), peer_index=1 - cta)
                if fault != "unfilled":
                    peers.filled(turn)

                @pl.when(cta == 0)
                def _(turn=turn, counter=counter):
                    if fault == "unfilled":
                        plgpu.barrier_wait(full.at[turn.slot], phase=turn.rotation)
                    slot = slots.at[turn.slot] if fault == "unfilled" else peers.get(turn)
                    for part in range(2):
                        plgpu.tcgen05_mma(acc, lhs, slot.at[part], accumulate=bool(counter or part),
                                          collective_axis=rings.CLUSTER)
                    if fault != "local":
                        peers.release(turn)

                if fault == "local":
                    handoffs.AsyncRef.release(peers, turn)
            peers.drain(2)

            @pl.when(cta == 0)
            def _():
                plgpu.copy_smem_to_gmem(slots.at[0], out_gmem)
                plgpu.wait_smem_to_gmem(0)

        pl.run_scoped(scoped, *buffers.scratch(), left, plgpu.TMEM((128, 128), jnp.float32, collective=True))

    return _one_pair(body, jax.ShapeDtypeStruct((2, 64, 64), jnp.bfloat16))


def test_a_pairs_peer_buffers_are_read_whole_and_rewritten_once_the_leaders_products_read_them():
    """`handoffs.PeerBuffers` over two turns of one slot: each CTA of a pair writes its part of its own slot
    and stores the same part into its peer's (`async_store_smem`, its bytes on the peer's barrier), states
    its slot filled on the leader's barrier, and the leader's collective products read both CTAs' slots,
    their commit giving them back on both, so neither CTA rewrites a slot a product reads, whichever runs
    ahead, in every interleaving (a 2-CTA backward's dS, each CTA's query half of both CTAs' slots); each
    CTA giving its slot back itself, or the leader reading on its own slot's fill alone, races the
    products' reads. It lowers for a B200, as does a pair's 64-row accumulator in its own layout
    (`Tcgen05Issuer.tensor_memory`'s `layout`: a 2-CTA backward's dQᵀ)."""
    from ring_protocol import Violation, explore, programs

    with on_the_host():
        threads, arrivals = programs(_peer_exchange(), threads=1, cluster=2)
        assert explore(threads, arrivals) > 0
        for fault in ("local", "unfilled"):
            threads, arrivals = programs(_peer_exchange(fault), threads=1, cluster=2)
            with pytest.raises(Violation):
                explore(threads, arrivals)
    _lowers_alone(_peer_exchange(), "sm100")
    _lowers_alone(_m64_collective_round_trip(), "sm100")


def _m64_collective_round_trip():
    """A pair's kernel storing a 64-row tile into tensor memory in the 64-row collective layout
    (`mosaic_sm100.PAIR.tensor_memory`'s `layout`) and reading it back out to its output."""
    from dew.nn.kernels.templates import mosaic_sm100, rings

    shape = (64, 64)

    def body(out_gmem):
        def scoped(tmem, stage):
            plgpu.async_store_tmem(tmem, plgpu.layout_cast(jnp.zeros(shape, jnp.float32),
                                                           plgpu.Layout.TCGEN05_M64_COLLECTIVE(64)))
            plgpu.commit_tmem()
            stage[...] = plgpu.async_load_tmem(tmem, layout=plgpu.Layout.TCGEN05_M64_COLLECTIVE(64))
            plgpu.commit_smem()
            plgpu.copy_smem_to_gmem(stage, out_gmem.at[jax.lax.axis_index(rings.CLUSTER)])
            plgpu.wait_smem_to_gmem(0)

        pl.run_scoped(scoped, mosaic_sm100.PAIR.tensor_memory(
            shape, layout=plgpu.TMEMLayout.M64_COLLECTIVE_LAYOUT(64)), plgpu.SMEM(shape, jnp.float32))

    return _one_pair(body, jax.ShapeDtypeStruct((2, *shape), jnp.float32))


def test_a_signal_over_a_pair_completes_once_both_ctas_arrive():
    """`mosaic_sm100.Signals` over a CTA pair (`topology`) is the cluster's barrier, which each CTA's role
    arrives at and the leader waits on: it lowers for a B200 (row 16566: a 2-CTA backward's hand-offs, its
    leader issuing once both CTAs' compute warpgroups have written their halves)."""
    from dew.nn.kernels.templates import mosaic_sm100

    signals = mosaic_sm100.Signals(1, tensor_core=False, topology=mosaic_sm100.PAIRED)
    row = (128,)

    def body(out_gmem):
        def scoped(barriers, out_smem):
            signal = signals.opened(barriers)
            turn = signal.turn(0)
            plgpu.barrier_arrive(barriers.at[turn.slot])

            @pl.when(jax.lax.axis_index("cluster") == 0)
            def _():
                signal.wait(turn)
                _stored(jnp.ones(row, jnp.float32), out_smem, out_gmem)

        pl.run_scoped(scoped, signals.scratch(), plgpu.SMEM(row, jnp.float32))

    signaled = _one_pair(body, jax.ShapeDtypeStruct(row, jnp.float32))
    _lowers_alone(signaled, "sm100")
