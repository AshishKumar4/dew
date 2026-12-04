"""Rows where a table says (row 1376): a gathered ring (`Ring`), a stream whose rows each lie where a table
says, a mixture of experts' tokens read in their own order, loaded by the producer warpgroup's cp.async
copies (Hopper's) or by TMA's four-row gathers (`Committed`, tcgen05's load warp), and a scattered store
(`scattered_rows`), an output's rows each written where a permutation says, each through `inline_mgpu`'s
lane-level code (Pallas's warpgroup semantics reach no thread's own copy, address or mbarrier)."""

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

from dew.nn.kernels.templates import across, rings, stores, swizzling
from dew.nn.kernels.templates.mosaic import READ


@dataclasses.dataclass(frozen=True)
class Ring(rings.Ring):
    """A `rings.Ring` of rows each read where a table says (`rings.Rows` of one row a run), loaded by the
    producer warpgroup's cp.async copies: each thread copies its 16-byte pieces of the slot's rows from the
    rows the table names (`gathered_copies`), tracked at the slot's load barrier, an mbarrier of shared
    memory (`ring`: Pallas's barriers take no lane-level arrival); the consumers wait on it (`acquire`) and
    release the slot as any ring's. TMA lands a copy in whole tiles of rows, a row alone only by copies
    Mosaic's layout inference refuses, and from one thread a row a copy (about 5k clocks a step against 1k
    of products); CUTLASS's sm90 gather is the producer warps' cp.async too."""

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
        bytes_ = swizzled(self.block, tokens.dtype)
        swizzle = swizzling.swizzle_transforms(tokens.dtype, bytes_)
        copies = functools.partial(gathered_copies, swizzle=bytes_)
        refs = (READ, READ, plgpu.RefType(swizzle), plgpu.RefType())
        plgpu.inline_mgpu(arg_types=refs)(lambda ctx, *refs: copies(*refs))(
            source, rows.table.at[pl.ds(rows.start, height)], self.smem.at[slot],
            self.full.at[pl.ds(slot, 1)])

    def acquire(self, turn: rings.Turn):
        slot = rings.opaque(turn.slot)
        plgpu.inline_mgpu(arg_types=(plgpu.RefType(), plgpu.Layout.WG_SPLAT(())))(Waited())(
            self.full.at[pl.ds(slot, 1)], jnp.asarray(turn.rotation, jnp.int32))
        return self.smem.at[slot]


def ring(block: tuple, dtype, stages: int, *, consumers: int = 1, released_by_products: bool = False) -> dict:
    """A gathered ring's allocations for `pl.run_scoped`: `stages` slots of `block` in `dtype`, their rows
    staged at the widest swizzle that fits (`swizzled`), a load mbarrier each in shared memory (`uint64`,
    `Ring.initialized`) and a release barrier each that `consumers` arrive at, or, `released_by_products`,
    that the products reading a slot arrive at once by their commit (`Committed`'s: tcgen05's, as
    `rings.ring`'s), with its two steps' table entries (`Committed.entries`), which its load warps read a
    step ahead; each in the launch's planned shared memory (`Family.streams`, the planner's scope)."""
    held = {'smem': swizzling.staged((stages, *block), dtype, swizzled(block, dtype)),
            'full': plgpu.SMEM((stages,), jnp.uint64)}
    if released_by_products:
        return {**held, 'consumed': plgpu.Barrier(num_barriers=stages, orders_tensor_core=True),
                'entries': plgpu.SMEM((2, block[0]), jnp.int32)}
    return {**held, 'consumed': plgpu.Barrier(num_arrivals=consumers, num_barriers=stages)}


def swizzled(block: tuple, dtype) -> int:
    """The swizzle a gathered ring's slots of `block` stage at: the widest whose row its columns hold
    whole (`swizzling.swizzle_for`), as layout inference stages an ungathered one: 128 bytes but a narrow
    block's (a 32-column bf16 cotangent of mma.sync's kernel gradient, 64)."""
    return swizzling.swizzle_for(dtype, block[1])


@dataclasses.dataclass(frozen=True)
class Committed(Ring):
    """A gathered ring tcgen05's load warps fill and its products give back (`mosaic_sm100.CommittedRing`'s
    release, their commit arriving at the slot's): each step's rows by TMA's four-row gathers (`Gathers`,
    `cp.async.bulk.tensor.2d...tile::gather4`, sm100's), its 8-row tiles spread over the producer's load
    warps (`share`, `issued_by`: tile t the warp t mod their count's), each warp's first thread issuing its
    tiles' and the first warp's alone arriving once at the slot's load mbarrier, expecting every tile's bytes,
    which the copies complete. A row alone by tiled TMA is a copy of its own (an 8-row tile's slice no
    swizzled box takes); a gather moves four.

    One thread issuing every gather held an emulated B200's gathered kernel gradient on that thread: each
    gather4 cost about 17 instructions moving its row indices into uniform registers (R2UR), the step's
    indices spilled the warp's uniform registers, and the product warp's step ran 2,728 cycles to the rows
    gathered first's 387 (M-EM-61, em61map). A warp's uniform registers and issue slots are its own, so its
    share of a step's gathers is its share of that work."""
    entries: jax.Ref | None = None
    """Two steps' table entries (`ring`'s, int32 `[2, height]`), a step's at its counter's parity: written by
    the load warps' cp.async copies at the step before (`Gathers`), each warp its own tiles' rows."""
    share: tuple[int, int] = (0, 1)
    """This load warp's index among the producer's load warps, and their count (`issued_by`)."""

    def issued_by(self, index: int, count: int) -> "Committed":
        return dataclasses.replace(self, share=(index, count))

    def started(self, turn: rings.Turn, view, ahead: rings.Ahead | None = None) -> None:
        """Where it reads a step's entries ahead (`ahead`), a tile's first step's own fill of them issued
        (`Started`): every ring's before the load warp's one drain (`drained`) and any ring's gathers
        (`rings.stepped_in`), so no ring's fill waits on another's drain (base reviews 103007773 F4,
        b68fc2382 F6)."""
        del turn  # the step's half of the entries is its `ahead`'s (`rings.Ahead.parity`)
        if ahead is None:
            return
        _, rows = view
        height, _ = self.block
        splat = plgpu.Layout.WG_SPLAT(())
        plgpu.inline_mgpu(arg_types=(plgpu.RefType(), READ, splat, splat))(
            Started(self.share, rows.tiled))(self.entries, rows.table.at[pl.ds(rows.start, height)],
                                             jnp.asarray(ahead.parity, jnp.int32),
                                             jnp.asarray(ahead.held, jnp.int32))

    def drained(self, steps: list[tuple[tuple[jax.Array, rings.Rows], rings.Ahead]]) -> None:
        """The load warp's one drain of its entries' fills for a step, after every ring's `started` and
        before any gathers (`Drained`), where a step's fills are pending: every step of a ring that reads
        the next step's entries ahead (its last step's fill), a tiled ring's first step of a tile alone
        (`rings.Rows.tiled`: its other steps fill none, base review b68fc2382 F6). `steps`: each ring's view
        and its next step's (`rings.Ahead`)."""
        pending = [jnp.asarray(not view[1].tiled, jnp.bool_) | (jnp.asarray(ahead.held, jnp.int32) == 0)
                   for view, ahead in steps]
        needed = functools.reduce(jnp.logical_or, pending).astype(jnp.int32)
        plgpu.inline_mgpu(arg_types=(plgpu.Layout.WG_SPLAT(()),))(Drained(self.share))(needed)

    def load(self, turn: rings.Turn, view, ahead: rings.Ahead | None = None) -> None:
        slot = rings.opaque(turn.slot)
        self.free(turn, slot)
        tokens, rows = view
        height, width = self.block
        [depth] = rows.rest
        bytes_ = swizzled(self.block, tokens.dtype)
        swizzle = swizzling.swizzle_transforms(tokens.dtype, bytes_)
        splat = plgpu.Layout.WG_SPLAT(())
        operands = (tokens, rows.table.at[pl.ds(rows.start, height)], self.smem.at[slot],
                    self.full.at[pl.ds(slot, 1)], jnp.asarray(depth * width, jnp.int32))
        refs = (READ, READ, plgpu.RefType(swizzle), plgpu.RefType(), splat)
        if ahead is not None:
            # This step's entries where its await left them (`awaited`): the step's parity (`Ahead.parity`).
            operands += (self.entries, jnp.asarray(ahead.parity, jnp.int32))
            refs += (plgpu.RefType(), splat)
        plgpu.inline_mgpu(arg_types=refs)(Gathers(bytes_, self.share, ahead is not None))(*operands)
        if ahead is not None:
            @pl.when(ahead.live)
            def _():
                # The next step's entries read under this step's gathers into the other parity: its view
                # resolved and its slice formed where the walk has that step (`pl.ds`, the table's own
                # index type and stride), none past the walk's last (base review ac90e3e16 F1, F2).
                _, following = ahead.view()
                next_rows = following.table.at[pl.ds(following.start, height)]
                plgpu.inline_mgpu(arg_types=(plgpu.RefType(), READ, splat))(Filled(self.share))(
                    self.entries, next_rows, 1 - jnp.asarray(ahead.parity, jnp.int32))

    def release(self, turn: rings.Turn) -> None:
        plgpu.tcgen05_commit_arrive(self.consumed.at[rings.opaque(turn.slot)])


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
    """`Ring.initialized`'s body (`plgpu.inline_mgpu`'s): each of a ring's `stages` load mbarriers (shared
    `uint64`) initialized to `arrivals` arrivals a phase, by one thread of the block, the block meeting after
    so none is waited on or arrived at first. One a phase: the producer warpgroup's once its cp.async copies
    are issued (`gathered_copies`), or the first load warp's expecting every gather's bytes (`Gathers`). The
    synchronization checker reads each inlined body's fields (tests/ring_protocol.py)."""

    stages: int
    arrivals: int = 1

    def __call__(self, ctx, barriers) -> None:
        del ctx
        i32, i64 = mgpu_ir.IntegerType.get_signless(32), mgpu_ir.IntegerType.get_signless(64)
        base = mgpu_utils.memref_ptr(barriers)
        predicate = mgpu_utils.single_thread_predicate(scope=mgpu_utils.ThreadSubset.BLOCK)
        for stage in range(self.stages):
            mgpu_nvvm.mbarrier_init(mgpu_utils.getelementptr(base, [stage], i64),
                                    mgpu_utils.c(self.arrivals, i32), predicate=predicate)
        mgpu_gpu.barrier()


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


def gathered_copies(source, rows, slot, barrier, *, swizzle: int) -> None:
    """The producer warpgroup's cp.async copies of the slot's rows (`Ring.load`, `row_copies`), tracked at
    `barrier` and the warpgroup's one arrival there once every thread has issued its own."""
    row_copies(source, rows, slot, swizzle=swizzle)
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

    def copied(self, smem_ptr, gmem_ptr) -> None:
        """One piece's cp.async: past L1 (`.cg`) where it is 16 bytes, the only width `.cg` copies; through
        it (`.ca`) where narrower (a 32-byte swizzle's 32 x 16 bf16 block, 8 bytes a thread), as Mosaic GPU's
        own copy chooses (`LaunchContext.async_copy`)."""
        modifier = (mgpu_nvvm.LoadCacheModifierKind.CG if self.width == 16
                    else mgpu_nvvm.LoadCacheModifierKind.CA)
        mgpu_nvvm.cp_async_shared_global(smem_ptr, gmem_ptr, self.width, modifier)


def row_copies(source, rows, slot, *, swizzle: int) -> None:
    """A warpgroup's cp.async copies of a slot's rows, a row a copy: row `r` of `slot` (`[height, width]`,
    8-row tiles at `swizzle` bytes) row `rows[r]` of `source` (`[tokens, width]`, the step's columns of the
    tokens), each thread its 16-byte pieces in the tiled copy's layout (`_Tiled`), issued and not awaited: a
    ring's tracked at its load barrier (`gathered_copies`), an A100 pipeline's in its cp.async groups
    (`mosaic_sm80.CpAsync`)."""
    i32, i64 = mgpu_ir.IntegerType.get_signless(32), mgpu_ir.IntegerType.get_signless(64)
    index = mgpu_ir.IndexType.get()
    tiled = _Tiled.of(source, slot, swizzle)
    row_stride, column_stride = tiled.strides
    thread_row, thread_column = tiled.thread((1, 0)), tiled.thread((0, 1))
    for (row_constant, column_constant), smem_ptr in tiled.transfers():
        row = mgpu_arith.addi(thread_row, mgpu_arith.constant(i32, row_constant))
        token = mgpu_arith.extsi(i64, mgpu_memref.load(rows, [mgpu_arith.index_cast(index, row)]))
        column = mgpu_arith.extui(i64, mgpu_arith.addi(thread_column,
                                                       mgpu_arith.constant(i32, column_constant)))
        offset = mgpu_arith.addi(mgpu_arith.muli(token, mgpu_utils.c(row_stride, i64)),
                                 mgpu_arith.muli(column, mgpu_utils.c(column_stride, i64)))
        tiled.copied(smem_ptr, mgpu_utils.getelementptr(tiled.base, [offset], tiled.gep))


def block_copies(source, slot, *, swizzle: int) -> None:
    """A warpgroup's cp.async copies of a block: `slot` (`[height, width]`, 8-row tiles at `swizzle` bytes)
    `source`'s rows (`[height, width]` of a wider operand, its rows strided), each thread its 16-byte pieces
    in the tiled copy's layout (`_Tiled`), issued and not awaited, behind no barrier: each thread's address
    its own base, computed once, plus each piece's constant offset (an immediate of the copy), where the
    native copy's barrier guarded the slot's reads ahead of every copy (an A100's two-consumer GEMM met at
    three barriers a step where cuBLAS meets at one, M-NG-104); the walk that refills the slot orders those
    reads itself (`mosaic_sm80._Walk`)."""
    i64 = mgpu_ir.IntegerType.get_signless(64)
    tiled = _Tiled.of(source, slot, swizzle)
    row_stride, column_stride = tiled.strides
    thread = mgpu_arith.extui(i64, tiled.thread(tiled.strides))
    base = mgpu_utils.getelementptr(tiled.base, [thread], tiled.gep)
    for (row, column), smem_ptr in tiled.transfers():
        tiled.copied(smem_ptr, mgpu_utils.getelementptr(base, [row * row_stride + column * column_stride],
                                                        tiled.gep))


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
    (a walk's meeting of every consumer, `mosaic_sm80._Walk.landed`) orders every thread's copies before any
    reads them."""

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

    def __call__(self, ctx, source, rows, slot) -> None:
        del ctx
        row_copies(source, rows, slot, swizzle=self.swizzle)

    def copied(self, source, rows, slot) -> None:
        """Its copies issued, `source` and its `rows` (a launch's inputs) read alone (`READ`, as
        `BlockCopies.copied`'s), `slot` written at its swizzle."""
        transforms = swizzling.swizzle_transforms(slot.dtype, self.swizzle)
        plgpu.inline_mgpu(arg_types=(READ, READ, plgpu.RefType(transforms)))(self)(source, rows, slot)


@dataclasses.dataclass(frozen=True)
class Gathers:
    """`Committed.load`'s body: its copies by one of the producer's load warps (`share`: its index among them
    and their count): row `r` of `slot` (`[height, width]`, 8-row tiles at `swizzle` bytes) row `rows[r]` of
    `source` (the tokens, whole: TMA's descriptor is of a kernel argument) from `column`, each of the tiles
    the warp issues (`tiles`) by two four-row gathers (`LaunchContext.async_copy`'s gather, its indices
    `TMA_INDICES_4_LAYOUT`: every thread holds them, the warp's first thread issues), the first warp's first
    thread arriving once at `barrier` expecting every tile's bytes, every warp's (`expects`).

    The other warps' copies may land before that arrival: each completes its bytes on the barrier, its
    transaction count going below zero (PTX's mbarrier tx-count ranges over -(2^20 - 1) to 2^20 - 1), and the
    phase completes only once its one pending arrival (the first warp's, with its expected bytes) is made and
    the count is back at zero. A warp waits for the slot's release before its copies (`Ring.free`), so no
    copy lands in a phase but its step's: the slot's last phase completed before its consumers released it
    (tests/test_ring_protocol.py's gathered walk, every order of the warps' copies and the arrival).

    `ahead` (`rings.Ahead`): the step's entries read from `Committed.entries` at its counter's parity, where
    its start and drain left them (`Started`, `Drained`, every ring's before any ring's gathers: the step
    before copied them, or, a tile's first step, its own copies did); the next step's copied
    into the other parity by the warp's lanes' cp.async copies, an entry a lane, after its gathers (`Filled`,
    the load's next body where the walk has a next step), so their latency
    lies under this step's issue and the slot's wait (an emulated B200's gathered kernel gradient's load
    warps waited 805 cycles of their 1,700-1,900 a step for the table's entries, em7x-3). A lane's cp.async
    copy is visible to it alone once its group is awaited: the warp meets (`bar.warp.sync`) after the wait,
    before any lane reads another's entry, and before its lanes copy into the parity they read the step
    before. Each warp's rows are its own tiles' (`tiles`), so no warp reads another's."""

    swizzle: int
    share: tuple[int, int]
    ahead: bool = False

    @property
    def expects(self) -> bool:
        """Whether the warp arrives at the slot's load barrier expecting every tile's bytes: the first's
        alone."""
        return self.share[0] == 0

    def tiles(self, count: int) -> range:
        """The tiles of a step's `count` the warp issues (`warp_tiles`)."""
        return warp_tiles(self.share, count)

    def __call__(self, ctx, source, rows, slot, barrier, column, *ahead) -> None:
        i32 = mgpu_ir.IntegerType.get_signless(32)
        index = mgpu_ir.IndexType.get()
        shape = tuple(mgpu_ir.MemRefType(slot.type).shape)
        tile_rows, tile_columns = shape[2], shape[3]
        width = shape[1] * tile_columns
        element = mgpu_ir.MemRefType(source.type).element_type
        tracked = barrier_of(barrier)
        total = shape[0] * tile_rows * width * mgpu_utils.bitwidth(element) // 8
        if self.expects:
            mgpu_nvvm.mbarrier_arrive_expect_tx(tracked.get_ptr(), mgpu_utils.c(total, i32),
                                                predicate=mgpu_utils.single_thread_predicate(
                                                    mgpu_utils.ThreadSubset.WARP))
        # The step's column as the warp holds it uniformly, as its rows' entries are (`_entries`).
        start = mgpu_arith.index_cast(index, across.lane_value(splat_value(column), 0))
        issuer = mgpu_utils.single_thread_predicate(mgpu_utils.ThreadSubset.WARP)
        tiles = list(self.tiles(shape[0]))
        held = Held.read(ahead) if self.ahead else None
        # The lanes' rows of the step, once: the entries' reads and the next step's fills take them.
        positions = _positions(self.share, len(tiles), tile_rows)
        entries = self._entries(rows, positions, held)
        for at, tile in enumerate(tiles):
            self._gathered(ctx, source, mgpu_utils.memref_slice(slot, mgpu_utils.ds(tile, 1)),
                           entries[at * tile_rows:(at + 1) * tile_rows], (start, width),
                           (tile_rows, tile_columns), tracked, issuer)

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
        ctx.async_copy(src_ref=source, dst_ref=slot, gmem_slice=(indices, mgpu_utils.ds(start, width)),
                       gmem_transform=mgpu_launch.TileTransform(tile), swizzle=self.swizzle, barrier=barrier,
                       arrive=False, predicate=issuer)

    def _entries(self, rows, positions: list, held: "Held | None") -> list:
        """The table entries of the warp's tiles (`rows`, a step's table in global memory: tile t's
        `tile_rows` entries from row t * `tile_rows`), at its lanes' `positions` (`_positions`), in order,
        each as every lane of the warp holds it uniformly: its lanes load them a warp's width at a time, an
        entry a lane (from `held`'s shared memory where its await left them, `Held.entry`),
        and each is read from its lane (`across.lane_value`), which ptxas holds in a uniform register, where
        a TMA gather reads its indices. Loaded by every thread and read from a register a lane, each
        gather4's four were moved into uniform registers by R2UR (66% of a load warp's issues at the line
        that loaded them, the emulated B200's gathered kernel gradient, M-EM-71)."""
        index = mgpu_ir.IndexType.get()
        found = []
        for row, _, lanes in positions:
            loaded = (mgpu_memref.load(rows, [mgpu_arith.index_cast(index, row)]) if held is None
                      else held.entry(row))
            found += [across.lane_value(loaded, at) for at in range(lanes)]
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
        # wait ordered: another warp's row may be under that warp's asynchronous fill (103007773 F2).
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

    def __call__(self, ctx, entries, rows, parity, held) -> None:
        del ctx
        i32 = mgpu_ir.IntegerType.get_signless(32)
        first = mgpu_arith.cmpi(mgpu_arith.CmpIPredicate.eq, splat_value(held), mgpu_utils.c(0, i32))
        branch = mgpu_scf.IfOp(first)
        with mgpu_ir.InsertionPoint(branch.then_block):
            filled(entries, rows, splat_value(parity), self.share)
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

    def __call__(self, ctx, entries, rows, parity) -> None:
        del ctx
        mgpu_utils.warp_barrier()
        filled(entries, rows, splat_value(parity), self.share)


def filled(entries, table, parity, share: tuple[int, int]) -> None:
    """`table`'s entries of a load warp's (`share`) own tiles of a step's `entries` height (`_positions`, four
    bytes a lane a pass, the rows the lane holds), each at its address by the table's own stride (a column of
    a wider table's steps over the others: ae8a242ed F1), copied into `entries`' `parity` by the lanes'
    cp.async copies, committed as one group: the one owner of a fill's geometry (base review a1ad2b4ca F5)."""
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
            entry = mgpu_arith.muli(mgpu_arith.extui(i64, row), stride)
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
    def pieces(ctx, smem_ref, table_ref, dest_ref, first_value, stored_value):
        del ctx
        _scattered_pieces(smem_ref, table_ref, dest_ref, splat_value(first_value), splat_value(stored_value))

    plgpu.inline_mgpu(
        arg_types=(plgpu.RefType(), READ, plgpu.RefType(), scalar, scalar))(pieces)(
        smem, table, dest, jnp.asarray(first, jnp.int32), jnp.asarray(stored, jnp.int32))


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


def row_pieces(smem, dest, first, stored, placed, *, swizzle: int) -> None:
    """A staged tile's rows `first` to `first + stored` written to `dest` by the warpgroup's threads: the
    threads met (the tile staged by all of them), then each of its 16-byte pieces, thread `t` taking pieces
    `t`, `t + 128`, ... in a loop of its own over the turns (each turn's addresses live within it: unrolled,
    a 64 x 320 forward's spilled 1440 bytes on an A100), read where the staging put it
    (`swizzling.staged_address`: plain, or a swizzle's 8-row tiles with each 16-byte piece XORed by its row's
    place) and written to `dest`'s row `placed(r)` gives with its predicate (None for every stored row), the
    threads met again before the buffer is written."""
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

