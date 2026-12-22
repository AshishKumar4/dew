"""Rows where a table says: a gathered ring (`Ring`), a stream whose rows each lie where a table says,
loaded by the producer warpgroup's cp.async copies (Hopper's) or by TMA's four-row gathers (`Committed`,
tcgen05's load warp), and a scattered store (`scattered_rows`), an output's rows each written where a
permutation says, each through `inline_mgpu`'s lane-level code (Pallas's warpgroup semantics reach no
thread's own copy, address or mbarrier)."""

import contextlib
import dataclasses
import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax._src.lib.mlir.dialects import gpu as mgpu_gpu, llvm as mgpu_llvm, nvvm as mgpu_nvvm, scf as mgpu_scf
from jax.experimental import pallas as pl
from jax.experimental.mosaic.gpu import (
    fragmented_array as mgpu_fragments,
    launch_context as mgpu_launch,
    utils as mgpu_utils,
)
from jax.experimental.pallas import mosaic_gpu as plgpu
from jax.extend.mlir import ir as mgpu_ir
from jax.extend.mlir.dialects import arith as mgpu_arith, memref as mgpu_memref, vector as mgpu_vector

from dew.nn.kernels import launches
from dew.nn.kernels.templates import across, mosaic, rings, stores, swizzling
from dew.nn.kernels.templates.mosaic import READ
from dew.nn.kernels.templates.mosaic_sm100 import ISSUING, SINGLE, Topology


@dataclasses.dataclass(frozen=True)
class Ring(rings.Ring):
    """A `rings.Ring` of rows each read where a table says (`rings.Rows` of one row a run), loaded by the
    producer warpgroup's cp.async copies of each thread's 16-byte pieces from the rows the table names
    (`gathered_copies`), tracked at the slot's load barrier, a shared-memory mbarrier (`ring`: Pallas's
    barriers take no lane-level arrival); consumers wait on it (`acquire`), release as any ring's. Not TMA:
    a lone row needs copies Mosaic's layout inference refuses or one thread's, slower than the products."""

    def initialized(self) -> None:
        plgpu.inline_mgpu(arg_types=(plgpu.RefType(),))(Initialized(self.stages))(self.full)

    def viewed(self, view: tuple, step):
        ref, index_map = view
        return ref, index_map(step)

    def load(self, turn: rings.Turn, view, ahead: rings.Ahead | None = None) -> None:
        # Its copies are cp.async's, which a wait for the next step's entries (a cp.async group's) would
        # wait for too: each thread reads its rows' entries as it copies them (`row_copies`).
        del ahead
        slot = rings.opaque(turn.slot)
        self.free(turn, slot)
        tokens, rows = view
        height, width = self.block
        [depth] = rows.rest
        source = tokens.at[:, pl.ds(depth * width, width)]
        bytes_ = swizzling.swizzle_of(self.smem)
        swizzle = swizzling.swizzle_transforms(tokens.dtype, bytes_)
        refs = (READ, READ, plgpu.RefType(swizzle), plgpu.RefType())
        # A grouped tile's live rows alone read (`rings.Rows.live`), the rest zeroed.
        live = () if rows.live is None else (jnp.asarray(rows.live, jnp.int32),)
        plgpu.inline_mgpu(arg_types=refs + (plgpu.Layout.WG_SPLAT(()),) * len(live))(
            GatheredCopies(bytes_, rows.slots, bounded=bool(live)))(
            source, rows.table.at[pl.ds(rows.start, height)], self.smem.at[slot],
            self.full.at[pl.ds(slot, 1)], *live)

    def acquire(self, turn: rings.Turn):
        slot = rings.opaque(turn.slot)
        plgpu.inline_mgpu(arg_types=(plgpu.RefType(), plgpu.Layout.WG_SPLAT(())))(Waited())(
            self.full.at[pl.ds(slot, 1)], jnp.asarray(turn.rotation, jnp.int32))
        return self.smem.at[slot]


def ring(block: tuple, dtype, stages: int, *, consumers: int = 1, released_by_products: bool = False,
         swizzle: int | None = None) -> dict:
    """A gathered ring's `pl.run_scoped` allocations: `stages` slots of `block` in `dtype`, rows at the
    product's swizzle or the widest that fits (`swizzled`), a load mbarrier each and a release barrier
    each that `consumers` arrive at or, `released_by_products`, that the products reading a slot arrive at
    once by their commit (`Committed`'s: tcgen05's), with its two steps' table entries (`Committed.entries`),
    which its load warps read a step ahead; each in the launch's planned shared memory (`Family.streams`)."""
    layout = swizzled(block, dtype) if swizzle is None else swizzle
    held = {'smem': swizzling.staged((stages, *block), dtype, layout),
            'full': plgpu.SMEM((stages,), jnp.uint64)}
    if released_by_products:
        return {**held, 'consumed': plgpu.Barrier(num_barriers=stages, orders_tensor_core=True),
                'entries': plgpu.SMEM((2, block[0]), jnp.int32)}
    return {**held, 'consumed': plgpu.Barrier(num_arrivals=consumers, num_barriers=stages)}


def swizzled(block: tuple, dtype) -> int:
    """The swizzle a gathered ring's slots of `block` stage at: the widest whose row its columns hold whole
    (`swizzling.swizzle_for`), as layout inference stages an ungathered one: 128 bytes, narrower for a
    narrow block."""
    return swizzling.swizzle_for(dtype, block[1])


@dataclasses.dataclass(frozen=True)
class VectorRows(rings.Rows):
    """A gathered step whose warp copies whole aligned vectors of each row."""


@dataclasses.dataclass(frozen=True)
class Committed(Ring):
    """A gathered ring tcgen05's load warps fill and its products give back (`mosaic_sm100.CommittedRing`'s
    release, their commit arriving at the slot's): each step's rows by TMA's four-row gathers (`Gathers`,
    `cp.async.bulk.tensor.2d...tile::gather4`), its 8-row tiles spread over the load warps (`share`,
    `issued_by`: tile t the warp t mod their count's), each warp's first thread issuing its tiles' and every
    load warp arriving once a step at the slot's load mbarrier, the first expecting every tile's bytes, so
    no warp copying none of a step's tiles (a bounded step's past its live rows) falls a phase behind the
    slot's barriers, which its parity waits would then misread (row 17329). Gathers stay
    spread over warps: each gather4 moves its row indices into uniform registers (R2UR), which like issue
    slots are per warp, so one thread issuing every gather spills them and holds the step on that thread.
    A pair's (`topology`, the ordinary rings' `mosaic_sm100.Topology`): each CTA's load warps gather its
    own rows of the pair's tile, partitioned (`cta_group::2`, jax 0.12.2.post28's partitioned gather4), the
    leader's first warp alone arriving at its load barrier, expecting every CTA's bytes, which the leader's
    products read; the leader's commit gives each slot back on both CTAs (`mosaic_sm100.PairedRing`'s)."""
    entries: jax.Ref | None = None
    """Two steps' table entries (`ring`'s, int32 `[2, height]`), a step's at its counter's parity: written by
    the load warps' cp.async copies at the step before (`Gathers`), each warp its own tiles' rows."""
    share: tuple[int, int] = (0, 1)
    """This load warp's index among the producer's load warps, and their count (`issued_by`)."""
    topology: Topology = SINGLE
    """The CTAs its slots are each one's own rows of (`mosaic_sm100.PAIRED`: a pair's tile's)."""

    def issued_by(self, index: int, count: int) -> "Committed":
        # Its load barriers count every load warp's arrival (`initialized`): all of them share its steps.
        if count != ISSUING[0].count:
            raise ValueError(f"a gathered ring's steps are its {ISSUING[0].count} load warps', not {count}")
        return dataclasses.replace(self, share=(index, count))

    def initialized(self) -> None:
        # Every load warp's arrival a step (`Gathers`); a pair's barriers published to the cluster before its
        # other CTA's gathers reach them.
        initialized = Initialized(self.stages, ISSUING[0].count, cluster=self.topology.paired)
        plgpu.inline_mgpu(arg_types=(plgpu.RefType(),))(initialized)(self.full)

    def started(self, turn: rings.Turn, view, ahead: rings.Ahead | None = None) -> None:
        """Where it reads a step's entries ahead (`ahead`), a tile's first step's own fill of them issued
        (`Started`): every ring's before the load warp's one drain (`drained`) and any ring's gathers
        (`rings.stepped_in`), so no ring's fill waits on another's drain."""
        del turn  # the step's half of the entries is its `ahead`'s (`rings.Ahead.parity`)
        if ahead is None:
            return
        _, rows = view
        height, _ = self.block
        splat = plgpu.Layout.WG_SPLAT(())
        table, remaining = _entry_window(rows, height)
        plgpu.inline_mgpu(arg_types=(plgpu.RefType(), READ, splat, splat, splat))(
            Started(self.share, rows.tiled))(self.entries, table, jnp.asarray(ahead.parity, jnp.int32),
                                             jnp.asarray(ahead.held, jnp.int32), remaining)

    def drained(self, steps: list[tuple[tuple[jax.Array, rings.Rows], rings.Ahead]]) -> None:
        """The load warp's one drain of its entries' fills for a step, after every ring's `started` and
        before any gathers (`Drained`), where a step's fills are pending: every step of a ring that reads
        the next step's entries ahead (its last step's fill), a tiled ring's first step of a tile alone
        (`rings.Rows.tiled`: its other steps fill none). `steps`: each ring's view and its next step's
        (`rings.Ahead`)."""
        pending = [jnp.asarray(not view[1].tiled, jnp.bool_) | (jnp.asarray(ahead.held, jnp.int32) == 0)
                   for view, ahead in steps]
        needed = functools.reduce(jnp.logical_or, pending).astype(jnp.int32)
        plgpu.inline_mgpu(arg_types=(plgpu.Layout.WG_SPLAT(()),))(Drained(self.share))(needed)

    def load(self, turn: rings.Turn, view, ahead: rings.Ahead | None = None) -> None:
        slot = rings.opaque(turn.slot)
        self.free(turn, slot)
        tokens, rows = view
        height, _ = self.block
        [depth] = rows.rest
        bytes_ = swizzling.swizzle_of(self.smem)
        swizzle = swizzling.swizzle_transforms(tokens.dtype, bytes_)
        splat = plgpu.Layout.WG_SPLAT(())
        table, remaining = _entry_window(rows, height)
        operands = (tokens, table, self.smem.at[slot], self.full.at[pl.ds(slot, 1)],
                    jnp.asarray(depth, jnp.int32), remaining)
        refs = (READ, READ, plgpu.RefType(swizzle), plgpu.RefType(), splat, splat)
        # A grouped tile's live rows alone gathered (`rings.Rows.live`; a pair's every row, its leader
        # expecting both CTAs' bytes).
        bounded = rows.live is not None and not self.topology.paired
        if bounded:
            operands += (jnp.asarray(rows.live, jnp.int32),)
            refs += (splat,)
        if self.topology.paired:
            # Whether this CTA leads its pair (its arrival the leader's alone, `Gathers.arrives`).
            operands += (jnp.asarray(self.topology.leads(), jnp.int32),)
            refs += (splat,)
        if ahead is not None:
            # This step's entries where its await left them (`awaited`): the step's parity (`Ahead.parity`).
            operands += (self.entries, jnp.asarray(ahead.parity, jnp.int32))
            refs += (plgpu.RefType(), splat)
        copy = (WarpCopies(bytes_, self.share, rows.slots) if isinstance(rows, VectorRows) else
                Gathers(bytes_, self.share, ahead is not None, rows.slots,
                        topology=self.topology, bounded=bounded))
        plgpu.inline_mgpu(arg_types=refs)(copy)(*operands)
        if ahead is not None:
            @pl.when(ahead.live)
            def _():
                # The next step's entries read under this step's gathers into the other parity: its view
                # resolved and its slice formed where the walk has that step (`pl.ds`, the table's own
                # index type and stride), none past the walk's last.
                _, following = ahead.view()
                next_rows, next_remaining = _entry_window(following, height)
                plgpu.inline_mgpu(arg_types=(plgpu.RefType(), READ, splat, splat))(Filled(self.share))(
                    self.entries, next_rows, 1 - jnp.asarray(ahead.parity, jnp.int32), next_remaining)

    def release(self, turn: rings.Turn) -> None:
        # A pair's leader's commit arrives at the slot's release on both CTAs.
        plgpu.tcgen05_commit_arrive(self.consumed.at[rings.opaque(turn.slot)], **self.topology.issued())


def barrier_of(memref) -> mgpu_utils.BarrierRef:
    """The mbarrier at a one-entry shared memref of `uint64` (`Ring`'s), as Mosaic GPU's
    lane-level barrier: its arrivals and parity waits, no phases tracked."""
    i32 = mgpu_ir.IntegerType.get_signless(32)
    # No phases tracked: its waits name their parity (`wait_parity`), so the phases word is never read.
    zero = mgpu_utils.c(0, i32)
    return mgpu_utils.BarrierRef(mgpu_utils.memref_ptr(memref), zero, zero, 1)


def splat_value(array):
    """A splat scalar's value (a `WG_SPLAT` argument of `inline_mgpu`)."""
    [value] = array.registers.flat
    return value


@dataclasses.dataclass(frozen=True)
class Initialized:
    """`Ring.initialized`'s body (`plgpu.inline_mgpu`'s): a ring's `stages` load mbarriers (shared `uint64`),
    each initialized to `arrivals` arrivals a phase by one thread of the block, the block meeting after so
    none is waited on or arrived at first. One a phase, the producer warpgroup's once its cp.async copies are
    issued (`gathered_copies`); or every load warp's, the first's expecting every gather's bytes (`Gathers`,
    `Committed.initialized`). A pair's
    (`cluster`, `Committed`'s pair `topology`): the other CTA's partitioned gathers complete at the leader's
    barriers, so their initialization is released to the cluster (`fence.mbarrier_init.release.cluster`)
    and both CTAs meet at the cluster's barrier before either copies, as Mosaic GPU publishes its own
    barriers before a kernel's body. Fields read by the synchronization checker (tests/ring_protocol.py)."""

    stages: int
    arrivals: int = 1
    cluster: bool = False

    def __call__(self, ctx, barriers) -> None:
        del ctx
        i32, i64 = mgpu_ir.IntegerType.get_signless(32), mgpu_ir.IntegerType.get_signless(64)
        base = mgpu_utils.memref_ptr(barriers)
        predicate = mgpu_utils.single_thread_predicate(scope=mgpu_utils.ThreadSubset.BLOCK)
        for stage in range(self.stages):
            mgpu_nvvm.mbarrier_init(mgpu_utils.getelementptr(base, [stage], i64),
                                    mgpu_utils.c(self.arrivals, i32), predicate=predicate)
        if not self.cluster:
            mgpu_gpu.barrier()
            return
        void = mgpu_ir.Type.parse("!llvm.void")
        for ptx in ("fence.mbarrier_init.release.cluster;", "barrier.cluster.arrive.relaxed.aligned;",
                    "barrier.cluster.wait.aligned;"):
            mgpu_llvm.inline_asm(void, [], ptx, "", has_side_effects=True)


@dataclasses.dataclass(frozen=True)
class Waited:
    """`Ring.acquire`'s body: the thread's wait at a slot's load mbarrier (a one-entry shared `uint64`) for
    the fill of the turn whose `rotation` it is given, at the rotation's parity (`rings.Turn.parity`,
    `wait_parity`'s: no phases tracked). Given the rotation whole, not its parity, the body states which
    completion it waits for, as a `plgpu.barrier_wait`'s phase does."""

    def __call__(self, ctx, barrier, rotation) -> None:
        del ctx
        parity = mgpu_arith.trunci(mgpu_ir.IntegerType.get_signless(1), splat_value(rotation))
        barrier_of(barrier).wait_parity(parity)


@dataclasses.dataclass(frozen=True)
class GatheredCopies:
    """`Ring.load`'s body (`plgpu.inline_mgpu`'s), its copies at `swizzle` of the rows its table's entries
    name (their quotients by `slots`, `rings.Rows.slots`: one, cp.async's producers reading tables formed
    of rows, `mosaic.Transport.bounds_entries`) (`gathered_copies`): a form of its own type, so a launch
    holding it is keyed by its fields (`kept_lowerings`), not its identity."""

    swizzle: int
    slots: int = 1
    bounded: bool = False
    """Whether a last operand states the step's live rows (`rings.Rows.live`): its rows past them zeroed,
    none of their tokens read (`row_copies`' `live`)."""

    def __call__(self, ctx, source, rows, slot, barrier, *live) -> None:
        del ctx
        gathered_copies(source, rows, slot, barrier, swizzle=self.swizzle, slots=self.slots,
                        live=splat_value(live[0]) if self.bounded else None)


def gathered_copies(source, rows, slot, barrier, *, swizzle: int, slots: int = 1, live=None) -> None:
    """The producer warpgroup's cp.async copies of the slot's rows (`Ring.load`, `row_copies`), tracked at
    `barrier` and the warpgroup's one arrival there once every thread has issued its own."""
    row_copies(source, rows, slot, swizzle=swizzle, slots=slots, live=live)
    tracked = barrier_of(barrier)
    # cp.async.mbarrier.arrive is no arrival: it holds the phase open until this thread's copies land.
    mgpu_nvvm.cp_async_mbarrier_arrive(tracked.get_ptr())
    mgpu_utils.warpgroup_barrier()
    tracked.arrive(predicate=mgpu_utils.single_thread_predicate(mgpu_utils.ThreadSubset.WARPGROUP))


def commit_group(ctx) -> None:
    """The thread's cp.async copies issued since its last group committed as one (`plgpu.inline_mgpu`'s
    body, `ctx` its launch context): what `plgpu.wait_gmem_to_smem` counts, as Mosaic GPU's own cp.async
    copies commit theirs (`LaunchContext.async_copy`)."""
    del ctx
    mgpu_nvvm.cp_async_commit_group()


@dataclasses.dataclass(frozen=True)
class _Tiled:
    """A warpgroup's cp.async copy of a slot (`[height, width]`, 8-row tiles at `swizzle` bytes) from a 2-D
    `source`, as Mosaic GPU's own cp.async copy of a tile places its pieces (`tiled_copy_smem_gmem_layout`):
    the source's `strides`, its global `base` pointer, the element its addresses step (`gep`), a piece's
    bytes (`width`), and each piece's place in the slot and shared pointer (`transfers`)."""

    slot: mgpu_ir.Value
    swizzle: int
    layout: mgpu_fragments.TiledLayout
    strides: tuple[int, ...]
    base: mgpu_ir.Value
    gep: mgpu_ir.Type
    width: int

    @classmethod
    def of(cls, source, slot, swizzle: int) -> "_Tiled":
        element = mgpu_ir.MemRefType(source.type).element_type
        bits = mgpu_utils.bitwidth(element)
        shape = tuple(mgpu_ir.MemRefType(slot.type).shape)
        layout = mgpu_fragments.tiled_copy_smem_gmem_layout(shape[0], shape[1], swizzle, bits)
        strides, _ = mgpu_ir.MemRefType(source.type).get_strides_and_offset()
        base = mgpu_llvm.addrspacecast(mgpu_llvm.PointerType.get(address_space=1),
                                       mgpu_utils.memref_ptr(source))
        gep = mgpu_ir.IntegerType.get_signless(8) if bits == 8 else element
        return cls(slot, swizzle, layout, tuple(strides), base, gep, layout.vector_length * bits // 8)

    def transfers(self):
        """Each piece's place in the slot (row, column) and its shared pointer, made as it is asked for."""
        shape = tuple(mgpu_ir.MemRefType(self.slot.type).shape)
        for _, _, base_index, smem_ptr in mgpu_fragments.FragmentedArray.transfer_tiled(
                self.slot, self.swizzle, self.layout, (shape[0] * shape[2], shape[1] * shape[3]),
                optimized=False):
            yield base_index(), smem_ptr

    def thread(self, strides: tuple[int, ...]):
        """The calling thread's offset into a piece at `strides` (its lane's and warp's place, i32)."""
        i32 = mgpu_ir.IntegerType.get_signless(32)
        tiled = [mgpu_arith.constant(i32, stride) for stride in self.layout.tiling.tile_strides(strides)[2:]]
        return mgpu_arith.addi(mgpu_utils.dyn_dot(self.layout.lane_indices(), tiled),
                               mgpu_utils.dyn_dot(self.layout.warp_indices(), tiled))

    def copied(self, smem_ptr, gmem_ptr, *, cp_size=None) -> None:
        """One piece's cp.async: past L1 (`.cg`) where it is 16 bytes, the only width `.cg` copies; through
        it (`.ca`) where narrower, as Mosaic GPU's own copy chooses (`LaunchContext.async_copy`). Optional
        `cp_size` (i32 bytes in `[0, self.width]`) passes PTX's `src-size` operand so zero-byte pieces
        hardware-zero-fill shared memory without reading global memory."""
        modifier = (mgpu_nvvm.LoadCacheModifierKind.CG if self.width == 16
                    else mgpu_nvvm.LoadCacheModifierKind.CA)
        mgpu_nvvm.cp_async_shared_global(smem_ptr, gmem_ptr, self.width, modifier, cp_size=cp_size)


def row_copies(source, rows, slot, *, swizzle: int, slots: int = 1, live=None) -> None:
    """A warpgroup's cp.async copies of a slot's rows, a row a copy: row `r` of `slot` (`[height, width]`,
    8-row tiles at `swizzle` bytes) row `rows[r] // slots` of `source` (`[tokens, width]`, the step's columns
    of the tokens), each thread its 16-byte pieces in the tiled copy's layout (`_Tiled`), issued and not
    awaited: a ring's tracked at its load barrier (`gathered_copies`), an A100 pipeline's in its cp.async
    groups (`mosaic_sm80.CpAsync`). Its table holds every row a step reads (`mosaic.Transport.bounds_entries`
    false: extended to every tile's rows). With `live` (an i32, a grouped tile's rows before its group's
    end), a row from it on is zeroed and reads no memory (`cp_size` 0)."""
    i32, i64 = mgpu_ir.IntegerType.get_signless(32), mgpu_ir.IntegerType.get_signless(64)
    index = mgpu_ir.IndexType.get()
    tiled = _Tiled.of(source, slot, swizzle)
    row_stride, column_stride = tiled.strides
    thread_row, thread_column = tiled.thread((1, 0)), tiled.thread((0, 1))
    for (row_constant, column_constant), smem_ptr in tiled.transfers():
        row = mgpu_arith.addi(thread_row, mgpu_arith.constant(i32, row_constant))
        token = _run_of(mgpu_memref.load(rows, [mgpu_arith.index_cast(index, row)]), slots, i64)
        column = mgpu_arith.extui(i64, mgpu_arith.addi(thread_column,
                                                       mgpu_arith.constant(i32, column_constant)))
        offset = mgpu_arith.addi(mgpu_arith.muli(token, mgpu_utils.c(row_stride, i64)),
                                 mgpu_arith.muli(column, mgpu_utils.c(column_stride, i64)))
        size = None if live is None else mgpu_arith.select(
            mgpu_arith.cmpi(mgpu_arith.CmpIPredicate.ult, row, live), mgpu_utils.c(tiled.width, i32),
            mgpu_utils.c(0, i32))
        tiled.copied(smem_ptr, mgpu_utils.getelementptr(tiled.base, [offset], tiled.gep), cp_size=size)


def _last_entry(remaining):
    """The last of a step's table entries a copy reads (`remaining` of them from its first, an i32; None,
    a table extended to every step's)."""
    if remaining is None:
        return None
    return mgpu_arith.subi(remaining, mgpu_utils.c(1, mgpu_ir.IntegerType.get_signless(32)))


def _entry_window(rows: rings.Rows, height: int) -> tuple:
    """A step's table and how many of its entries its gathers read (`rings.Rows.window`), no further than its
    live rows where it states them (`rings.Rows.live`; at least one): the one range its first fill
    (`Started`), its read-ahead (`Filled`) and its loads (`Gathers`) read, so no entry of a row past them is
    read, as no row past them is copied (row 17740: a decode step's one live 8-row tile of eight read all
    eight tiles' entries)."""
    table, remaining = rows.window(height)
    if rows.live is None:
        return table, remaining
    return table, jnp.maximum(jnp.minimum(remaining, jnp.asarray(rows.live, jnp.int32)), 1)


def _bounded(row, last):
    """A step's entry `row` read at most at its `last` (`_last_entry`; as it is where None)."""
    return row if last is None else mgpu_arith.minui(row, last)


def _run_of(entry, slots: int, widened=None):
    """A table's i32 `entry` as the run it names: its quotient by `slots` (`rings.Rows.slots`: an entry in
    range, nonnegative); widened to `widened` where given (sign-extended where it is the entry itself)."""
    if slots == 1:
        return entry if widened is None else mgpu_arith.extsi(widened, entry)
    run = mgpu_arith.divui(entry, mgpu_utils.c(slots, mgpu_ir.IntegerType.get_signless(32)))
    return run if widened is None else mgpu_arith.extui(widened, run)


def block_copies(source, slot, *, swizzle: int) -> None:
    """A warpgroup's cp.async copies of a block: `slot` (`[height, width]`, 8-row tiles at `swizzle` bytes)
    `source`'s rows (`[src_rows, width]` of a wider operand, its rows strided), each thread its 16-byte pieces
    in the tiled copy's layout (`_Tiled`), issued and not awaited, behind no barrier. When `src_rows ==
    height` each thread computes one base address plus immediate piece offsets (`mosaic_sm80._Walk`); when
    `0 < src_rows < height`, rows past `src_rows` clamp their address inside `source` and pass `cp_size = 0`
    so `cp.async` zero-fills trailing rows in shared memory without reading out of bounds."""
    i32, i64 = mgpu_ir.IntegerType.get_signless(32), mgpu_ir.IntegerType.get_signless(64)
    tiled = _Tiled.of(source, slot, swizzle)
    row_stride, column_stride = tiled.strides
    src_rows = mgpu_ir.MemRefType(source.type).shape[0]
    slot_shape = tuple(mgpu_ir.MemRefType(slot.type).shape)
    slot_rows = slot_shape[0] * slot_shape[2]
    if src_rows == slot_rows:
        thread = mgpu_arith.extui(i64, tiled.thread(tiled.strides))
        base = mgpu_utils.getelementptr(tiled.base, [thread], tiled.gep)
        for (row, column), smem_ptr in tiled.transfers():
            tiled.copied(smem_ptr, mgpu_utils.getelementptr(base, [row * row_stride + column * column_stride],
                                                            tiled.gep))
        return
    if not 0 < src_rows < slot_rows:
        raise ValueError(f"block_copies expects 0 < source rows <= slot rows, got {src_rows} and {slot_rows}")
    thread_row, thread_column = tiled.thread((1, 0)), tiled.thread((0, 1))
    limit, last = mgpu_utils.c(src_rows, i32), mgpu_utils.c(src_rows - 1, i32)
    full_bytes, zero_bytes = mgpu_utils.c(tiled.width, i32), mgpu_utils.c(0, i32)
    for (row_constant, column_constant), smem_ptr in tiled.transfers():
        column = mgpu_arith.extui(i64, mgpu_arith.addi(thread_column,
                                                       mgpu_arith.constant(i32, column_constant)))
        col_offset = mgpu_arith.muli(column, mgpu_utils.c(column_stride, i64))
        if row_constant >= src_rows:
            tiled.copied(smem_ptr, mgpu_utils.getelementptr(tiled.base, [col_offset], tiled.gep),
                         cp_size=zero_bytes)
            continue
        row = mgpu_arith.addi(thread_row, mgpu_arith.constant(i32, row_constant))
        in_bounds = mgpu_arith.cmpi(mgpu_arith.CmpIPredicate.ult, row, limit)
        safe_row = mgpu_arith.extui(i64, mgpu_arith.select(in_bounds, row, last))
        offset = mgpu_arith.addi(mgpu_arith.muli(safe_row, mgpu_utils.c(row_stride, i64)), col_offset)
        cp_size = mgpu_arith.select(in_bounds, full_bytes, zero_bytes)
        tiled.copied(smem_ptr, mgpu_utils.getelementptr(tiled.base, [offset], tiled.gep), cp_size=cp_size)


def load_padded(source, slot) -> None:
    """Copy a 2-D `source` shorter than its swizzled `slot` along the leading axis, zero-filling rows past
    `source.shape[0]` via `BlockCopies` (`cp.async` `cp_size = 0`) and awaiting the warpgroup's completion."""
    if len(slot.shape) != 2 or not 0 < source.shape[0] < slot.shape[0] or source.shape[1:] != slot.shape[1:]:
        raise ValueError(f"row-padded load requires 0 < source rows < slot rows and matching columns, "
                         f"got {source.shape} into {slot.shape}")
    if launches.interpreting():
        slot[...] = jnp.pad(source[...], ((0, slot.shape[0] - source.shape[0]), (0, 0)))
        return
    swizzle = swizzling.swizzle_of(slot)
    if swizzle == swizzling.UNSWIZZLED or not swizzling.copy_tiles(slot.shape, slot.dtype, swizzle):
        raise ValueError(f"row-padded load requires a cp.async-tileable swizzled slot, got {slot.shape} "
                         f"{slot.dtype} at {swizzle}-byte swizzle")
    BlockCopies(swizzle).copied(source, slot)
    plgpu.inline_mgpu()(WaitGroup(0))()
    mosaic.synced(interpret=False)


@dataclasses.dataclass(frozen=True)
class BlockCopies:
    """`block_copies` at `swizzle`, its copies committed as one group (`commit_group`), as an inlined body of
    its own type over `(source, slot)` (`copied`)."""

    swizzle: int

    def __call__(self, ctx, source, slot) -> None:
        block_copies(source, slot, swizzle=self.swizzle)
        commit_group(ctx)

    def copied(self, source, slot) -> None:
        """Its copies issued, `source` (a launch's input) read alone (`READ`), `slot` written at its
        swizzle: an inlined body that may write a launch's input array is refused (jax 0.12.2.post8's
        `inline_mgpu` states a write of every ref its types allow, which `mpmd`'s abstract evaluation
        refuses of an input)."""
        transforms = swizzling.swizzle_transforms(slot.dtype, self.swizzle)
        plgpu.inline_mgpu(arg_types=(READ, plgpu.RefType(transforms)))(self)(source, slot)


@dataclasses.dataclass(frozen=True)
class WaitGroup:
    """The thread's cp.async groups but the latest `pending` landed (`plgpu.inline_mgpu`'s body): what
    `plgpu.wait_gmem_to_smem` waits for, without its warpgroup barrier, where the caller's own barrier past it
    (`mosaic_sm80._Walk.landed`) orders every thread's copies before any reads them."""

    pending: int

    def __call__(self, ctx) -> None:
        del ctx
        mgpu_nvvm.cp_async_wait_group(self.pending)


@dataclasses.dataclass(frozen=True)
class CommitGroup:
    """`commit_group` as an inlined body of its own type (`plgpu.inline_mgpu`'s function): what a checker
    reads a commit of the thread's open cp.async group from (tests/ring_protocol.py)."""

    def __call__(self, ctx) -> None:
        commit_group(ctx)


@dataclasses.dataclass(frozen=True)
class RowCopies:
    """`row_copies` at `swizzle` as an inlined body of its own type, over `(source, rows, slot)` (`copied`):
    what a checker reads its copies into `slot` from (tests/ring_protocol.py)."""

    swizzle: int
    slots: int = 1

    def __call__(self, ctx, source, rows, slot) -> None:
        del ctx
        row_copies(source, rows, slot, swizzle=self.swizzle, slots=self.slots)

    def copied(self, source, rows, slot) -> None:
        """Its copies issued, `source` and its `rows` (a launch's inputs) read alone (`READ`, as
        `BlockCopies.copied`'s), `slot` written at its swizzle."""
        transforms = swizzling.swizzle_transforms(slot.dtype, self.swizzle)
        plgpu.inline_mgpu(arg_types=(READ, READ, plgpu.RefType(transforms)))(self)(source, rows, slot)


@dataclasses.dataclass(frozen=True)
class WarpCopies:
    """Read contiguous pieces of the cotangent rows at their slot indices.

    A load warp owns the same eight-row tiles as its prefetched entries. Each
    lane tracks its copies on the slot barrier before the warp arrives once,
    including a warp assigned no tiles. The step's boundary role zeros rows
    outside the expert before the product reads them.
    """
    swizzle: int
    share: tuple[int, int]
    slots: int

    def __call__(self, ctx, source, rows, slot, barrier, depth, remaining, *ahead):
        del ctx
        i32, i64 = mgpu_ir.IntegerType.get_signless(32), mgpu_ir.IntegerType.get_signless(64)
        index = mgpu_ir.IndexType.get()
        byte = mgpu_ir.IntegerType.get_signless(8)
        source_type = mgpu_ir.MemRefType(source.type)
        (stride, _), _ = source_type.get_strides_and_offset()
        itemsize = mgpu_utils.bitwidth(source_type.element_type) // 8
        tiles, columns, height, span = mgpu_ir.MemRefType(slot.type).shape
        row_bytes = columns * span * itemsize
        staging = swizzling.TracedStaging(row_bytes, self.swizzle)
        held = Held.read(ahead) if ahead else None
        last = _last_entry(splat_value(remaining))
        base = mgpu_llvm.addrspacecast(mgpu_llvm.PointerType.get(address_space=1),
                                       mgpu_utils.memref_ptr(source))
        dest = mgpu_utils.memref_ptr(slot)
        lane = mgpu_arith.remui(mgpu_utils.thread_idx(), mgpu_utils.c(mgpu_utils.WARP_SIZE, i32))
        start = mgpu_arith.muli(mgpu_arith.extui(i64, splat_value(depth)), mgpu_utils.c(row_bytes, i64))
        for tile in warp_tiles(self.share, tiles):
            for first in range(0, height * row_bytes, 16 * mgpu_utils.WARP_SIZE):
                offset = mgpu_arith.addi(mgpu_arith.muli(lane, mgpu_utils.c(16, i32)),
                                         mgpu_utils.c(first, i32))
                row = mgpu_arith.addi(mgpu_utils.c(tile * height, i32),
                                      mgpu_arith.divui(offset, mgpu_utils.c(row_bytes, i32)))
                column = mgpu_arith.remui(offset, mgpu_utils.c(row_bytes, i32))
                entry = (held.entry(row) if held is not None else
                         mgpu_memref.load(rows, [mgpu_arith.index_cast(index, _bounded(row, last))]))
                token = _run_of(entry, self.slots, i64)
                base_row = mgpu_arith.muli(token, mgpu_utils.c(stride * itemsize, i64))
                address = mgpu_arith.addi(start, mgpu_arith.addi(base_row, mgpu_arith.extui(i64, column)))
                place = staging.address(staging.anchor(row, column))
                mgpu_nvvm.cp_async_shared_global(mgpu_utils.getelementptr(dest, [place], byte),
                                                 mgpu_utils.getelementptr(base, [address], byte), 16,
                                                 mgpu_nvvm.LoadCacheModifierKind.CG)
        tracked = barrier_of(barrier)
        mgpu_nvvm.cp_async_mbarrier_arrive(tracked.get_ptr())
        mgpu_utils.warp_barrier()
        tracked.arrive(predicate=mgpu_utils.single_thread_predicate(mgpu_utils.ThreadSubset.WARP))


@dataclasses.dataclass(frozen=True)
class Gathers:
    """`Committed.load`'s body: one producer load warp's copies (`share`: its index among them, their count):
    row `r` of `slot` (`[height, width]`, 8-row tiles at `swizzle` bytes) row `rows[r]` of `source` (the
    tokens, whole: TMA's descriptor is of a kernel argument, its extents the source's own, so any count of
    rows, a decode step's 63 tokens too) at depth step `depth`, each of its tiles (`tiles`) by
    two four-row gathers (`LaunchContext.async_copy`'s gather, indices `TMA_INDICES_4_LAYOUT`: every thread
    holds them, the warp's first thread issues); the first warp's first thread arrives once at `barrier`
    expecting every warp's tiles' bytes (`expects`). Other warps' copies may land before it, the tx-count
    going below zero (PTX's mbarrier tx-count spans ±(2^20 - 1)); the phase completes only once that arrival
    is made and the count is back at zero. A warp awaits the slot's release (`Ring.free`) before its copies,
    so no copy lands in a phase but its step's. `ahead` (`rings.Ahead`): the step's entries read from
    `Committed.entries` at its counter's parity, where `Started` and `Drained` (every ring's before any
    ring's gathers) left them, copied by the step before or, a tile's first step, by its own; the next step's
    copied into the other parity after its gathers by cp.async copies, an entry a lane (`Filled`, the load's
    next body). A lane's cp.async copy is visible to it alone once its group is awaited: the warp meets
    (`bar.warp.sync`) after the wait, before any lane reads another's entry, and before its lanes copy into
    the parity they read the step before. Each warp's rows are its own tiles': no warp reads another's.
    `topology` (`Committed`'s): a pair's copies partitioned over it (`Topology.lane_copied`), each signalling
    the leader's barrier, at which the leader's first warp alone arrives, expecting every CTA's bytes."""

    swizzle: int
    share: tuple[int, int]
    ahead: bool = False
    slots: int = 1
    """Each entry's row its quotient by them (`rings.Rows.slots`), taken as the entry is read."""
    topology: Topology = SINGLE
    bounded: bool = False
    """Whether an operand past `remaining` states the step's live rows (`rings.Rows.live`; one CTA's alone):
    the warps gather the tiles holding them alone, and the arrival expects those tiles' bytes alone."""

    @property
    def expects(self) -> bool:
        """Whether the warp's arrival at the slot's load barrier expects every tile's bytes: the first's
        alone, every other's a plain arrival (a pair's leader's alone, `arrives`)."""
        return self.share[0] == 0

    def arrives(self, leads):
        """The predicate of the warp's arrival (`expects`): its first thread's, a pair's where its CTA leads
        alone (`leads`, a splat int32 nonzero on the leader; None unpaired)."""
        first = mgpu_utils.single_thread_predicate(mgpu_utils.ThreadSubset.WARP)
        if leads is None:
            return first
        i32 = mgpu_ir.IntegerType.get_signless(32)
        return mgpu_arith.andi(first, mgpu_arith.cmpi(mgpu_arith.CmpIPredicate.ne, splat_value(leads),
                                                      mgpu_utils.c(0, i32)))

    def tiles(self, count: int) -> range:
        """The tiles of a step's `count` the warp issues (`warp_tiles`)."""
        return warp_tiles(self.share, count)

    def __call__(self, ctx, source, rows, slot, barrier, depth, remaining, *rest) -> None:
        # The step's live rows where bounded, a pair's leader flag (`Committed.load`), then the step's entries
        # where read ahead.
        live, rest = (splat_value(rest[0]), rest[1:]) if self.bounded else (None, rest)
        leads, ahead = (rest[0], rest[1:]) if self.topology.paired else (None, rest)
        i32 = mgpu_ir.IntegerType.get_signless(32)
        index = mgpu_ir.IndexType.get()
        shape = tuple(mgpu_ir.MemRefType(slot.type).shape)
        tile_rows, tile_columns = shape[2], shape[3]
        width = shape[1] * tile_columns
        columns = mgpu_ir.MemRefType(source.type).shape[1]
        if columns > tile_columns and columns % tile_columns:
            raise ValueError(f"a gathered tile's {tile_columns} columns do not divide its source's {columns}")
        element = mgpu_ir.MemRefType(source.type).element_type
        tracked = barrier_of(barrier)
        # A pair's leader expects every CTA's bytes; a bounded step its live tiles' alone.
        tile_bytes = tile_rows * width * mgpu_utils.bitwidth(element) // 8
        live_tiles = None if live is None else mgpu_arith.minui(mgpu_arith.divui(
            mgpu_arith.addi(live, mgpu_utils.c(tile_rows - 1, i32)), mgpu_utils.c(tile_rows, i32)),
            mgpu_utils.c(shape[0], i32))
        total = (mgpu_utils.c(shape[0] * tile_bytes * self.topology.ctas, i32) if live_tiles is None
                 else mgpu_arith.muli(live_tiles, mgpu_utils.c(tile_bytes, i32)))
        # Every load warp arrives a step (`Committed.initialized`), the first expecting the step's bytes.
        if self.expects:
            mgpu_nvvm.mbarrier_arrive_expect_tx(tracked.get_ptr(), total, predicate=self.arrives(leads))
        else:
            tracked.arrive(predicate=self.arrives(leads))
        # Broadcast the step before multiplying by its width. A shuffle of the column would
        # hide the byte alignment that a TMA gather of sub-byte elements must prove.
        step = mgpu_arith.index_cast(index, across.lane_value(splat_value(depth), 0))
        start = mgpu_arith.muli(step, mgpu_utils.c(width, index))
        issuer = mgpu_utils.single_thread_predicate(mgpu_utils.ThreadSubset.WARP)
        tiles = list(self.tiles(shape[0]))
        held = Held.read(ahead) if self.ahead else None
        # The lanes' rows of the step, once: the entries' reads and the next step's fills take them.
        positions = _positions(self.share, len(tiles), tile_rows)
        entries = self._entries(rows, positions, held, _last_entry(splat_value(remaining)))
        for at, tile in enumerate(tiles):
            issues = issuer if live_tiles is None else mgpu_arith.andi(issuer, mgpu_arith.cmpi(
                mgpu_arith.CmpIPredicate.ult, mgpu_utils.c(tile, i32), live_tiles))
            self._gathered(ctx, source, mgpu_utils.memref_slice(slot, mgpu_utils.ds(tile, 1)),
                           entries[at * tile_rows:(at + 1) * tile_rows], (start, width),
                           (tile_rows, tile_columns), tracked, issues)

    def _gathered(self, ctx, source, slot, entries: list, columns: tuple, tile: tuple, barrier,
                  issuer) -> None:
        """One tile's TMA gather into `slot`: its `entries` (the rows of `source`), four a register, every
        thread the same, at `columns` (a first column and a width), tiled as `tile`, arriving on `barrier`."""
        i32 = mgpu_ir.IntegerType.get_signless(32)
        layout = mgpu_fragments.TMA_INDICES_4_LAYOUT
        vector = mgpu_ir.VectorType.get((4,), i32)
        registers = [mgpu_vector.from_elements(vector, entries[4 * part:4 * (part + 1)])
                     for part in range(tile[0] // 4)]
        indices = mgpu_fragments.FragmentedArray(
            _registers=_registered(registers, layout, tile[0]), _layout=layout, _is_signed=False)
        start, width = columns
        # The gather's descriptor is the untiled source's (`_prepare_tma`): its tiling of the source only
        # checks a view of it, which a row count 8 does not divide rounds down (row 17374), the columns
        # divided whole (`__call__`). A pair's CTA's rows partitioned over the pair, tracked at the leader's
        # barrier.
        tiled = mgpu_launch.TileTransform(tile, rounding=mgpu_launch.Rounding.DOWN)
        ctx.async_copy(src_ref=source, dst_ref=slot, gmem_slice=(indices, mgpu_utils.ds(start, width)),
                       gmem_transform=tiled, swizzle=self.swizzle, barrier=barrier, arrive=False,
                       predicate=issuer, **self.topology.lane_copied(0))

    def _entries(self, rows, positions: list, held: "Held | None", last) -> list:
        """The table entries of the warp's tiles (`rows`, a step's table in global memory: tile t's
        `tile_rows` entries from row t * `tile_rows`, at most its `last`, `_last_entry`) at its lanes'
        `positions` (`_positions`), in order, each held uniformly by every lane as the row it names
        (`_run_of`): loaded a warp's width at a time from `rows` in global memory where `held` is None, else
        from `held`'s prefetched shared memory (`Held.entry`), each read from its lane
        (`across.lane_value`), held by ptxas in a uniform register, where a TMA gather reads its indices
        (loaded by every thread, R2UR moves each gather4's four)."""
        index = mgpu_ir.IndexType.get()
        found = []
        for row, _, lanes in positions:
            loaded = (mgpu_memref.load(rows, [mgpu_arith.index_cast(index, _bounded(row, last))])
                      if held is None else held.entry(row))
            run = _run_of(loaded, self.slots)
            found += [across.lane_value(run, at) for at in range(lanes)]
        return found


def warp_tiles(share: tuple[int, int], count: int) -> range:
    """The tiles of a step's `count` a load warp (`share`: its index among the producer's load warps and their
    count) issues: tile t the warp t mod their count's."""
    warp, warps = share
    return range(warp, count, warps)


def _positions(share: tuple[int, int], tiles: int, tile_rows: int) -> list:
    """Each of a load warp's (`share`, `Gathers.share`) lanes' rows of the step's block, a warp's width of its
    `tiles` tiles' rows at a time (tile `warp + q * warps`), with whether the lane holds one (the last pass's
    lanes past the tiles' rows hold none): `(row, held, lanes)`, i32 and i1 values, a pass each."""
    i32 = mgpu_ir.IntegerType.get_signless(32)
    warp, warps = share
    count = tiles * tile_rows
    lane = mgpu_arith.remui(mgpu_utils.thread_idx(), mgpu_utils.c(mgpu_utils.WARP_SIZE, i32))
    found = []
    for first in range(0, count, mgpu_utils.WARP_SIZE):
        position = mgpu_arith.addi(lane, mgpu_utils.c(first, i32))
        tile = mgpu_arith.addi(mgpu_utils.c(warp, i32), mgpu_arith.muli(
            mgpu_arith.divui(position, mgpu_utils.c(tile_rows, i32)), mgpu_utils.c(warps, i32)))
        row = mgpu_arith.addi(mgpu_arith.muli(tile, mgpu_utils.c(tile_rows, i32)),
                              mgpu_arith.remui(position, mgpu_utils.c(tile_rows, i32)))
        holds = mgpu_arith.cmpi(mgpu_arith.CmpIPredicate.ult, position, mgpu_utils.c(count, i32))
        # A lane past the warp's rows reads the warp's own first row, which its own fills wrote and its
        # wait ordered: another warp's row may be under that warp's asynchronous fill.
        found.append((mgpu_arith.select(holds, row, mgpu_utils.c(warp * tile_rows, i32)), holds,
                      min(mgpu_utils.WARP_SIZE, count - first)))
    return found


@dataclasses.dataclass(frozen=True)
class Held:
    """A load warp's step entries read a step ahead (`Gathers.ahead`), in its lane-level code: `entries`
    (`Committed.entries`) and `parity` this step's counter's parity, where its start and drain left them
    (`Started`, `Drained`)."""

    entries: mgpu_ir.Value
    parity: mgpu_ir.Value

    @classmethod
    def read(cls, ahead: tuple) -> "Held":
        """`Gathers`' trailing operands as the body takes them: the entries' ref, then a splat scalar."""
        entries, parity = ahead
        return cls(entries, splat_value(parity))

    def entry(self, row):
        """Row `row`'s entry of this step, from shared memory at its parity (`Started`, `Drained`)."""
        index = mgpu_ir.IndexType.get()
        return mgpu_memref.load(self.entries, [mgpu_arith.index_cast(index, self.parity),
                                               mgpu_arith.index_cast(index, row)])


@dataclasses.dataclass(frozen=True)
class Started:
    """`Committed.started`'s body: a load warp's (`share`) step entries in `entries`' `parity`: where the step
    before filled them (`held`) nothing more, else (a tile's first step) filled now from the step's `rows`
    (`filled`), its cp.async group drained with the warp's others (`Drained`). Every step's gathers read them
    there alone (`Held.entry`): one shared-memory read, no branch between it and the table's."""

    share: tuple[int, int]
    tiled: bool = False
    """Whether its ring's rows are the tile's (`rings.Rows.tiled`): filled at a tile's first step, held for
    its others, no step filling the next's (the protocol checker's step count reads it)."""

    def __call__(self, ctx, entries, rows, parity, held, remaining) -> None:
        del ctx
        i32 = mgpu_ir.IntegerType.get_signless(32)
        first = mgpu_arith.cmpi(mgpu_arith.CmpIPredicate.eq, splat_value(held), mgpu_utils.c(0, i32))
        branch = mgpu_scf.IfOp(first)
        with mgpu_ir.InsertionPoint(branch.then_block):
            filled(entries, rows, splat_value(parity), self.share, _last_entry(splat_value(remaining)))
            mgpu_scf.YieldOp([])


@dataclasses.dataclass(frozen=True)
class Drained:
    """`Committed.drained`'s body: a load warp's (`share`) cp.async groups awaited, every ring's step entries
    landed, then the warp met, as a lane's copy is its own until then; where `needed` (a splat: a fill is
    pending), else nothing."""

    share: tuple[int, int]

    def __call__(self, ctx, needed) -> None:
        del ctx
        i32 = mgpu_ir.IntegerType.get_signless(32)
        pending = mgpu_arith.cmpi(mgpu_arith.CmpIPredicate.ne, splat_value(needed), mgpu_utils.c(0, i32))
        branch = mgpu_scf.IfOp(pending)
        with mgpu_ir.InsertionPoint(branch.then_block):
            mgpu_nvvm.cp_async_wait_group(0)
            mgpu_utils.warp_barrier()
            mgpu_scf.YieldOp([])


@dataclasses.dataclass(frozen=True)
class Filled:
    """`Committed.load`'s fill of the next step's entries (`rings.Ahead`, under its `live` guard, so its
    slice is formed where the walk has that step): a load warp's (`share`) lanes' cp.async copies of its own
    tiles' entries of `rows` into `entries`' `parity` (`filled`), after its step's gathers, once the warp has
    met: no lane still reads the entries the step before read there."""

    share: tuple[int, int]

    def __call__(self, ctx, entries, rows, parity, remaining) -> None:
        del ctx
        mgpu_utils.warp_barrier()
        filled(entries, rows, splat_value(parity), self.share, _last_entry(splat_value(remaining)))


def filled(entries, table, parity, share: tuple[int, int], last=None) -> None:
    """`table`'s entries of a load warp's (`share`) own tiles of a step's `entries` height (`_positions`, four
    bytes a lane a pass, the rows the lane holds), each at its address by the table's own stride (a column of
    a wider table's steps over the others), copied into `entries`' `parity` by the lanes' cp.async copies,
    committed as one group: the one owner of a fill's geometry. An entry past the table's `last`
    (`_last_entry`) copies the last's."""
    i32, i64 = mgpu_ir.IntegerType.get_signless(32), mgpu_ir.IntegerType.get_signless(64)
    height = mgpu_ir.MemRefType(entries.type).shape[1]
    positions = _positions(share, len(warp_tiles(share, height // swizzling.TILE_ROWS)), swizzling.TILE_ROWS)
    shared = mgpu_utils.memref_ptr(entries)
    source = mgpu_llvm.addrspacecast(mgpu_llvm.PointerType.get(address_space=1), mgpu_utils.memref_ptr(table))
    # A one-axis memref's descriptor: allocated, aligned, offset, sizes, strides.
    stride = mgpu_llvm.extractvalue(i64, mgpu_utils.to_memref_descriptor(table), [4, 0])
    for row, holds, _ in positions:
        copied = mgpu_scf.IfOp(holds)
        with mgpu_ir.InsertionPoint(copied.then_block):
            place = mgpu_arith.addi(mgpu_arith.muli(parity, mgpu_utils.c(height, i32)), row)
            entry = mgpu_arith.muli(mgpu_arith.extui(i64, _bounded(row, last)), stride)
            mgpu_nvvm.cp_async_shared_global(
                mgpu_utils.getelementptr(shared, [mgpu_arith.extui(i64, place)], i32),
                mgpu_utils.getelementptr(source, [entry], i32), 4, mgpu_nvvm.LoadCacheModifierKind.CA)
            mgpu_scf.YieldOp([])
    mgpu_nvvm.cp_async_commit_group()


def _registered(registers: list, layout, rows: int):
    """`registers` (each four entries) as a `FragmentedArray`'s of `rows` entries in `layout`."""
    held = np.empty(layout.registers_shape((rows,)), dtype=object)
    for at, register in zip(np.ndindex(held.shape), registers, strict=True):
        held[at] = register
    return held


def scattered_rows(smem, out: stores.Scattered, row_start, first, stored, column) -> None:
    """Rows `first` to `first + stored` of `smem` (`[rows, width]`, unswizzled: a consumer's staged share of
    a tile, `stores.staged_rows`) each written to its row of `out` (`out.table[row_start + r]`, a negative
    entry nowhere) at `column`: by the warpgroup's threads, each a 16-byte piece of a row at a time
    (`_scattered_pieces`), or interpreted, a row at a time."""
    rows, width = smem.shape
    table = out.table.at[pl.ds(row_start, rows)]
    dest = out.ref.at[:, pl.ds(column, width)]
    if out.interpreted:
        @pl.loop(first, first + stored)
        def _(row):
            token = table[row]

            @pl.when(token >= 0)
            def _():
                dest[pl.ds(token, 1), :] = smem[pl.ds(row, 1), :]
        return
    scalar = plgpu.Layout.WG_SPLAT(())
    plgpu.inline_mgpu(
        arg_types=(plgpu.RefType(), READ, plgpu.RefType(), scalar, scalar))(ScatteredPieces())(
        smem, table, dest, jnp.asarray(first, jnp.int32), jnp.asarray(stored, jnp.int32))


@dataclasses.dataclass(frozen=True)
class ScatteredPieces:
    """`scattered_rows`' body (`plgpu.inline_mgpu`'s, `_scattered_pieces`): a form of its own type, so a
    launch holding it is keyed by it (`kept_lowerings`), not its identity."""

    def __call__(self, ctx, smem, table, dest, first, stored) -> None:
        del ctx
        _scattered_pieces(smem, table, dest, splat_value(first), splat_value(stored))


def _scattered_pieces(smem, table, dest, first, stored) -> None:
    """`scattered_rows`' lane-level copy (`row_pieces`): each stored row to its table entry's row of
    `dest`, none where the entry is negative."""
    i32 = mgpu_ir.IntegerType.get_signless(32)
    index = mgpu_ir.IndexType.get()

    def placed(row):
        token = mgpu_memref.load(table, [mgpu_arith.index_cast(index, row)])
        return token, mgpu_arith.cmpi(mgpu_arith.CmpIPredicate.sge, token, mgpu_utils.c(0, i32))

    row_pieces(smem, dest, first, stored, placed, swizzle=swizzling.UNSWIZZLED)


def swizzled_pieces(smem, dest, start, first, stored, *, swizzle: int) -> None:
    """`stores.swizzled_rows_out`' lane-level copy (`row_pieces`): each stored row `r` of a tile staged at
    `swizzle` bytes to row `start + r` of `dest`."""
    row_pieces(smem, dest, first, stored, lambda row: (mgpu_arith.addi(start, row), None), swizzle=swizzle)


def transposed_share(smem, ref, row_start, first, stored, column) -> None:
    """Rows `first` to `first + stored` of a transposed output's staged share (`smem`, `[columns, rows]`,
    its rows contiguous, unswizzled: `stores.Output.transposed`'s buffer) written to `ref` (`[columns,
    rows]`) at `column` and row `row_start` on, those rows alone: a grouped tile's share, whose rows start or
    end mid-tile beside another group's, which no whole-share copy leaves alone (`stores.staged`). By the
    warpgroup's threads, consecutive ones consecutive rows, an entry at a time, each written where its row
    is stored (`_transposed_pieces`); interpreted, a row at a time."""
    columns = smem.shape[0]
    view = ref.at[pl.ds(column, columns)]
    if launches.interpreting() is not False:
        @pl.loop(first, first + stored)
        def _(row):
            view[:, pl.ds(row_start + row, 1)] = smem[:, pl.ds(row, 1)]
        return
    scalar = plgpu.Layout.WG_SPLAT(())
    copy = plgpu.inline_mgpu(arg_types=(plgpu.RefType(), plgpu.RefType(), scalar, scalar, scalar))
    copy(TransposedPieces())(smem, view, *(jnp.asarray(each, jnp.int32)
                                           for each in (row_start, first, stored)))


@dataclasses.dataclass(frozen=True)
class TransposedPieces:
    """`transposed_share`'s body (`plgpu.inline_mgpu`'s, `_transposed_pieces`): a form of its own type, so a
    launch holding it is keyed by it (`kept_lowerings`), not its identity."""

    def __call__(self, ctx, smem, dest, row_start, first, stored) -> None:
        del ctx
        _transposed_pieces(smem, dest, *(splat_value(each) for each in (row_start, first, stored)))


def _transposed_pieces(smem, dest, row_start, first, stored) -> None:
    """`transposed_share`'s lane-level copy: thread `t` takes entries `t`, `t + 128`, ... of the staged
    `[columns, rows]` buffer (a loop), each written to its column's and its row's place of `dest` from
    `row_start` where its row lies in `first` to `first + stored`; the threads meet before
    (the buffer staged by all) and after (before it is written again)."""
    i32, i64 = mgpu_ir.IntegerType.get_signless(32), mgpu_ir.IntegerType.get_signless(64)
    element = mgpu_ir.MemRefType(smem.type).element_type
    columns, rows = tuple(mgpu_ir.MemRefType(smem.type).shape)
    [column_stride, row_stride], _offset = mgpu_ir.MemRefType(dest.type).get_strides_and_offset()
    source = mgpu_utils.memref_ptr(smem)
    base = mgpu_llvm.addrspacecast(mgpu_llvm.PointerType.get(address_space=1), mgpu_utils.memref_ptr(dest))
    thread = mgpu_arith.remui(mgpu_arith.index_cast(i32, mgpu_gpu.thread_id(mgpu_gpu.Dimension.x)),
                              mgpu_utils.c(128, i32))

    def c(value: int):
        return mgpu_utils.c(value, i32)

    entries = columns * rows
    end = mgpu_arith.addi(first, stored)
    mgpu_utils.warpgroup_barrier()

    @mgpu_utils.fori(c(-(-entries // 128)), ())
    def _turns(turn, carry):
        entry = mgpu_arith.addi(thread, mgpu_arith.muli(turn, c(128)))
        column = mgpu_arith.divui(entry, c(rows))
        row = mgpu_arith.remui(entry, c(rows))
        inside = mgpu_arith.andi(
            mgpu_arith.cmpi(mgpu_arith.CmpIPredicate.slt, entry, c(entries)),
            mgpu_arith.andi(mgpu_arith.cmpi(mgpu_arith.CmpIPredicate.sge, row, first),
                            mgpu_arith.cmpi(mgpu_arith.CmpIPredicate.slt, row, end)))
        branch = mgpu_scf.IfOp(inside)
        with mgpu_ir.InsertionPoint(branch.then_block):
            value = mgpu_llvm.load(element, mgpu_utils.getelementptr(source, [entry], element))
            place = mgpu_arith.addi(
                mgpu_arith.muli(mgpu_arith.extui(i64, column), mgpu_utils.c(column_stride, i64)),
                mgpu_arith.muli(mgpu_arith.extsi(i64, mgpu_arith.addi(row_start, row)),
                                mgpu_utils.c(row_stride, i64)))
            mgpu_llvm.store(value, mgpu_utils.getelementptr(base, [place], element))
            mgpu_scf.YieldOp([])
        return carry

    mgpu_utils.warpgroup_barrier()


def row_pieces(smem, dest, first, stored, placed, *, swizzle: int) -> None:
    """A staged tile's rows `first` to `first + stored` written to `dest` by the warpgroup's threads once met
    (the tile staged by all): thread `t` loops over 16-byte pieces `t`, `t + 128`, ... (unrolled, the turns'
    addresses spill), each read where its staging put it (`swizzling.TracedStaging`) and written to the `dest`
    row and predicate `placed(r)` gives (None for every stored row); the threads meet again before the buffer
    is written."""
    i32, i64 = mgpu_ir.IntegerType.get_signless(32), mgpu_ir.IntegerType.get_signless(64)
    element = mgpu_ir.MemRefType(smem.type).element_type
    bits = mgpu_utils.bitwidth(element)
    shape = tuple(mgpu_ir.MemRefType(smem.type).shape)
    rows, width = (shape[0] * shape[2], shape[1] * shape[3]) if len(shape) == 4 else shape
    row_bytes = width * bits // 8
    per_row = row_bytes // 16
    pieces = rows * per_row
    [row_stride, column_stride], _offset = mgpu_ir.MemRefType(dest.type).get_strides_and_offset()
    vector = mgpu_ir.VectorType.get((4,), i32)
    byte = mgpu_ir.IntegerType.get_signless(8)
    source = mgpu_utils.memref_ptr(smem)
    base = mgpu_llvm.addrspacecast(mgpu_llvm.PointerType.get(address_space=1), mgpu_utils.memref_ptr(dest))
    thread = mgpu_arith.remui(mgpu_arith.index_cast(i32, mgpu_gpu.thread_id(mgpu_gpu.Dimension.x)),
                              mgpu_utils.c(128, i32))

    def c(value: int):
        return mgpu_utils.c(value, i32)

    staging = swizzling.TracedStaging(row_bytes, swizzle)

    mgpu_utils.warpgroup_barrier()
    end = mgpu_arith.addi(first, stored)

    @mgpu_utils.fori(c(-(-pieces // 128)), ())
    def _turns(turn, carry):
        piece = mgpu_arith.addi(thread, mgpu_arith.muli(turn, c(128)))
        row = mgpu_arith.divui(piece, c(per_row))
        lane = mgpu_arith.remui(piece, c(per_row))
        inside = mgpu_arith.andi(
            mgpu_arith.cmpi(mgpu_arith.CmpIPredicate.slt, piece, c(pieces)),
            mgpu_arith.andi(mgpu_arith.cmpi(mgpu_arith.CmpIPredicate.sge, row, first),
                            mgpu_arith.cmpi(mgpu_arith.CmpIPredicate.slt, row, end)))
        branch = mgpu_scf.IfOp(inside)
        with mgpu_ir.InsertionPoint(branch.then_block):
            target, admitted = placed(row)
            written = mgpu_scf.IfOp(admitted) if admitted is not None else None
            scope = (contextlib.nullcontext() if written is None
                     else mgpu_ir.InsertionPoint(written.then_block))
            with scope:
                column_bytes = mgpu_arith.muli(lane, c(16))
                address = mgpu_utils.getelementptr(
                    source, [staging.address(staging.anchor(row, column_bytes))], byte)
                value = mgpu_llvm.load(vector, address)
                place = mgpu_arith.addi(
                    mgpu_arith.muli(mgpu_arith.extsi(i64, target), mgpu_utils.c(row_stride, i64)),
                    mgpu_arith.muli(mgpu_arith.extui(i64, mgpu_arith.muli(lane, c(128 // bits))),
                                    mgpu_utils.c(column_stride, i64)))
                mgpu_llvm.store(value, mgpu_utils.getelementptr(base, [place], element))
                if written is not None:
                    mgpu_scf.YieldOp([])
            mgpu_scf.YieldOp([])
        return carry

    mgpu_utils.warpgroup_barrier()

