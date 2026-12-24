"""Blackwell's bundle (Mosaic GPU, sm100 and sm103): tcgen05's products, issued by one thread into
accumulators in tensor memory, and the warpgroups a mainloop runs them in, which the GEMM template's
(the GEMM template's, on `RINGS`) and the attention template's Blackwell mainloops share.

A program runs two warpgroups (`roles`). The first issues: one warp's TMA loads fill the TMA rings' operand
stages (`RINGS`, `CommittedRing`), one warp issues each step's products once its stage is there, the products
releasing the stage when they have read it (a tensor-core-ordered barrier, `tcgen05_mma`'s). The second reads
finished accumulators out of tensor memory (`read`, in column chunks of tcgen05's register layout) and
releases them for the products after next (`Accumulators`, two or more in tensor memory's columns). A
barrier's completions no later turn waited for are observed before the program ends (`drain`).

Unlike Hopper's and Ampere's bundles (`mosaic.Family`), a thread holds no accumulator between products: the
registers a program takes are its warpgroups' entry share alone (`registers`), the issuing warpgroup's few
(addresses and counters) left to a per-launch rule once a liveness model prices its branch
(`resources.producer_floor`)."""

import collections
import contextvars
import dataclasses
import functools
from collections.abc import Callable, Iterator
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax
from jax._src.lib.mlir.dialects import gpu as mgpu_gpu
from jax._src.pallas.mosaic_gpu import core as plgpu_core
from jax._src.state import types as state_types
from jax.experimental import pallas as pl
from jax.experimental.mosaic.gpu import launch_context as mgpu_launch
from jax.experimental.pallas import mosaic_gpu as plgpu

from dew import _cache, _records
from dew.nn.kernels import generation, launches, targets
from dew.nn.kernels.templates import (
    bodies,
    copies,
    corrections,
    handoffs,
    issuer,
    mosaic,
    mosaic_sm90,
    persistent,
    resources,
    ring_family,
    rings,
    stores,
    swizzling,
)
from dew.nn.kernels.templates.rings import Ref

PRODUCTS = handoffs.Role("mma", warp=True, weight=0)
"""The issuing warpgroup's product warp: its MMAs."""
ISSUING = (handoffs.Role("load", handoffs.WARPS - PRODUCTS.count, warp=True, weight=0), PRODUCTS)
"""The issuing warpgroup's roles after a template's own (`handoffs.Schedule`'s warp roles): its load warps'
TMA copies, every warp the product warp leaves (a ring's loads on the first alone, a gathered ring's
step spread over them all, `rings.Ring.issued_by`), and its product warp's MMAs."""
CLAIMING = handoffs.Role("issuing", weight=0)
"""A claiming launch's issuing warpgroup (`Tcgen05Rings.persist`'s `claimed`), one role at a warpgroup's
semantics: it claims each tile (no warp role's asks or reads of a claim lower) and runs its load warp's and
product warp's work of the tile in its warps."""
TMEM = plgpu.Layout.TCGEN05_TMEM_NATIVE
"""A tile's register layout as tensor memory loads it natively (a thread a row)."""
STORED = plgpu.Layout.TCGEN05
"""An accumulator's register layout for an epilogue, the one a swizzled shared-memory tile takes."""


@dataclasses.dataclass(frozen=True)
class Topology:
    """The CTAs one product spans (tcgen05's collective form): one, or a pair of a cluster's
    (`rings.CLUSTER`), whose leader issues each product over both's rows into both's tensor memory, each
    CTA loading its own rows' block of one operand and its half of the other's, the leader's load barriers
    tracking both halves and its products' commits arriving at both (CUTLASS's 2-SM UMMA)."""
    ctas: int = 1

    @property
    def paired(self) -> bool:
        return self.ctas == 2

    def index(self):
        """This CTA's place in the pair (0, the leader, without one)."""
        return lax.axis_index(rings.CLUSTER) if self.paired else 0

    def leads(self):
        """Whether this CTA issues the products."""
        return lax.axis_index(rings.CLUSTER) == 0 if self.paired else True

    def copied(self, dimension: int) -> dict:
        """A load's partition across the pair: each CTA its share of the block along `dimension`, tracked
        by the leader's barrier."""
        if not self.paired:
            return {}
        return {'leader_tracked': plgpu.CopyPartition.PARTITIONED(dimension),
                'collective_axes': rings.CLUSTER}

    def lane_copied(self, dimension: int) -> dict:
        """`copied`'s partition as a lane-level copy states it (Mosaic GPU's own `LaunchContext.async_copy`,
        an inline body's: a gathered ring's four-row gathers, `gathered.Gathers`): the pair's cluster
        dimension as Mosaic GPU names Pallas's `rings.CLUSTER` (its last cluster axis, `x`)."""
        if not self.paired:
            return {}
        return {'collective': (mgpu_gpu.Dimension.x,),
                'leader_tracked': mgpu_launch.CopyPartition.PARTITIONED(dimension)}

    def replicated(self) -> dict:
        """A load each CTA of the pair takes whole into its own slot, tracked by the leader's barrier: a block
        both CTAs' tensor memory holds in full (an MX product's matrix scales, the pair's columns'), which the
        leader's collective copy reads out of each CTA's shared memory."""
        if not self.paired:
            return {}
        return {'leader_tracked': plgpu.CopyPartition.REPLICATED, 'collective_axes': rings.CLUSTER}

    def issued(self) -> dict:
        """A product's or a commit's spread over the pair."""
        return {'collective_axis': rings.CLUSTER} if self.paired else {}


SINGLE = Topology()
"""A product on one CTA."""

PAIRED = Topology(2)
"""A product over a pair of CTAs, its leader issuing it."""

PRODUCT_COLUMNS = 256
"""tcgen05's widest product, its columns (N) (PTX ISA, tcgen05.mma's shapes): one CTA's, or a pair's, where
each CTA's shared memory holds half of the right operand's columns and its tensor memory all of them for its
own rows."""

PAIRED_COLUMNS = 16
"""The columns a CTA's half of a pair's product's right operand steps by (Mosaic GPU's 2-CTA `tcgen05.mma`:
each CTA's N a multiple of 16)."""


def swizzled(dtype, contraction: int) -> tuple:
    """A stage's transforms for an operand block of `dtype` contracting `contraction` elements a step: 8-row
    tiles of the widest swizzle its rows take, swizzled (tcgen05 reads its shared operands so)."""
    return swizzling.swizzle_transforms(dtype, resources.widest_swizzle(dtype, contraction))


def operand(shape: tuple[int, int], dtype, contraction: int):
    """A shared-memory operand block of `shape` a product reads whole, its rows staged at the widest swizzle
    `contraction` elements take (`swizzled`)."""
    return plgpu.SMEM(shape, dtype, transforms=swizzled(dtype, contraction))


def vector(length: int, dtype=jnp.float32):
    """A shared-memory vector of `length` (a tile's rows' statistics on their way out or between layouts)."""
    return plgpu.SMEM((length,), dtype)


def accumulator_columns(rows: int, columns_: int):
    """An fp32 tensor-memory accumulator of `rows` x `columns_` (an output's, read out once)."""
    return plgpu.TMEM((rows, columns_), jnp.float32)


@dataclasses.dataclass(frozen=True)
class Signals:
    """`count` one-phase-a-turn barriers between a program's roles, a turn's slot its remainder (`Signal`):
    tensor-core ordered where a product's commit arrives at it or a role's tensor-memory stores precede its
    arrival (`tensor_core`), else a load's; `arrivals` arrive at a turn (`handoffs.HandOff`'s producer's), on
    each CTA of a pair (`topology`) where its products span one, whose leader waits for both CTAs' roles
    (the cluster's barrier, as `Accumulators`' read barrier over a pair): each CTA's arrival lands on both
    CTAs' barriers, so either CTA's role may wait; where `leader`, on the leader's alone, which only the
    leader's roles may wait on (the partner's never completes): a hand-off to the leader's product warp
    from both CTAs' roles (a keys-first walk's given lefts, `placed.Tcgen05PairedKeys`)."""
    count: int = 1
    tensor_core: bool = True
    arrivals: int = 1
    topology: Topology = SINGLE
    leader: bool = False

    def arrived(self, produced: int, released: int) -> "Signals":
        del released  # a signal is only filled
        return dataclasses.replace(self, arrivals=produced)

    def scratch(self, target: targets.GpuTarget | None = None):
        del target
        if self.topology.paired:
            return plgpu.ClusterBarrier(collective_axes=(rings.CLUSTER,), num_arrivals=self.arrivals,
                                        num_barriers=self.count, orders_tensor_core=self.tensor_core,
                                        leader_tracked=self.leader)
        return plgpu.Barrier(num_arrivals=self.arrivals, num_barriers=self.count,
                             orders_tensor_core=self.tensor_core)

    def opened(self, barriers) -> "Signal":
        return Signal(self, barriers)


@dataclasses.dataclass(frozen=True)
class Signal:
    """An opened signal (`Signals.opened`): each turn arrived at once, by a load, a product's commit or a
    role's threads, and waited for at its turn's phase by every role that waits on it, at every turn."""
    shape: Signals
    barriers: state_types.AbstractRef

    def turn(self, counter) -> rings.Turn:
        return rings.Turn.of(counter, self.shape.count)

    def loaded(self, turn: rings.Turn, view, ref) -> None:
        """`view` copied into `ref` by TMA, its arrival `turn`'s."""
        plgpu.copy_gmem_to_smem(view, ref, self.barriers.at[turn.slot])

    def committed(self, turn: rings.Turn, topology: Topology = SINGLE) -> None:
        """`turn`'s arrival once every product the thread issued is done (the tensor core's commit)."""
        plgpu.tcgen05_commit_arrive(self.barriers.at[turn.slot], **topology.issued())

    def published(self, turn: rings.Turn) -> None:
        """`turn`'s arrival by the role's threads, their tensor-memory stores visible to the products first
        (`Tcgen05Issuer.write`)."""
        plgpu.commit_tmem()
        plgpu.barrier_arrive(self.barriers.at[turn.slot])

    def wait(self, turn: rings.Turn) -> None:
        plgpu.barrier_wait(self.barriers.at[turn.slot], phase=turn.rotation)


@dataclasses.dataclass(frozen=True)
class Accumulators:
    """A ring of `count` fp32 accumulators of `rows` x `columns` in tensor memory side by side: a done barrier
    each, which the producing role arrives at (the product warp's commit once a turn's products are issued),
    and a read barrier each, which the roles that give the turn back arrive at (`released`: the reading
    warpgroups once they have read it out); both tensor-core ordered, their counts stated by the roles that
    fill and give back the ring (`handoffs.HandOff`, `arrived`). A turn is a counter round the ring; its
    accumulator is the turn's remainder. Over a pair of CTAs (`topology`) each holds its rows' accumulators,
    allocated together, and an accumulator is free once both CTAs have read theirs out (its read barrier
    the cluster's)."""
    count: int
    rows: int
    columns: int
    topology: Topology = SINGLE
    produced: int = 1
    released: int = 1
    running: bool = False
    """Whether a tile's running sums lie past the turns, as many columns again (an exactly summed walk's,
    each window's turn promoted into them: `Tcgen05Rings.persist`'s `summed`)."""
    widths: tuple[int, ...] = ()
    """Each of a turn's accumulators' columns (a paired launch's two), allocated apart where its tiles are
    64 rows (`half_lane`), one turn."""

    @property
    def half_lane(self) -> bool:
        """Whether its tiles lie in half-lane tensor memory (64 rows, `tcgen05.tmem_half_lane_layout`), where
        no column slice of a tile addresses tensor memory: each accumulator its own allocation, read whole."""
        return self.rows == SCALE_ROWS // 2

    def arrived(self, produced: int, released: int) -> "Accumulators":
        return dataclasses.replace(self, produced=produced, released=released)

    def barriers(self) -> tuple:
        """The ring's done and read barriers (`scratch`'s, which a launch's shared memory counts)."""
        done = plgpu.Barrier(num_arrivals=self.produced, num_barriers=self.count, orders_tensor_core=True)
        if self.topology.paired:
            return done, plgpu.ClusterBarrier(collective_axes=(rings.CLUSTER,), num_arrivals=self.released,
                                              num_barriers=self.count, orders_tensor_core=True)
        read = plgpu.Barrier(num_arrivals=self.released, num_barriers=self.count, orders_tensor_core=True)
        return done, read

    def scratch(self, target: targets.GpuTarget) -> tuple:
        columns = (self.count + self.running) * self.columns
        if target.tmem_columns is None:
            raise ValueError(f"{target.generation} has no tensor memory")
        if columns > target.tmem_columns:
            raise ValueError(f"{self.count + self.running} accumulators of {self.columns} columns exceed "
                             "tensor memory")
        if self.half_lane:
            if self.count != 1 or self.running or self.topology.paired:
                raise NotImplementedError("half-lane accumulators take one turn, no running sums or pair")
            tmems = tuple(plgpu.TMEM((self.rows, width), jnp.float32) for width in self.widths)
            return tmems, *self.barriers()
        tmem = plgpu.TMEM((self.rows, columns), jnp.float32, collective=self.topology.paired)
        return tmem, *self.barriers()

    def opened(self, tmem, done, read) -> "Tensor":
        # Half-lane accumulators each their own allocation (`allocated`), the first standing for them all.
        return Tensor(self, tmem[0], done, read, tmem) if self.half_lane else Tensor(self, tmem, done, read)


@dataclasses.dataclass(frozen=True)
class Tensor:
    """Opened accumulators (`Accumulators.opened`): the product warp waits for a turn's accumulator to be
    free (`freed`, `acquire`), issues into it and commits (`issued`); a reading role waits for it once
    (`ready`), reads its columns in parts (`slot`, `columns`, through the issuer's `read`) and gives it back
    (`release`)."""
    shape: Accumulators
    tmem: Ref
    done: state_types.AbstractRef
    read_done: state_types.AbstractRef
    apart: tuple[Ref, ...] = ()
    """Each accumulator's own tensor memory where its tiles are half-lane (`Accumulators.half_lane`)."""

    def turn(self, counter) -> rings.Turn:
        """Turn `counter` round the accumulators (`rings.Turn`, its slot the accumulator's index)."""
        return rings.Turn.of(counter, self.shape.count)

    def freed(self, turn: rings.Turn) -> None:
        """The product warp waits for the turn's accumulator: given back by the turn `count` before."""
        pl.when(turn.counter >= self.shape.count)(lambda: plgpu.barrier_wait(
            self.read_done.at[turn.slot], phase=turn.rotation - 1))

    def acquire(self, turn: rings.Turn):
        """The product warp's turn: the turn's accumulator, once `freed`."""
        self.freed(turn)
        return column_span(self.tmem, turn.slot * self.shape.columns, self.shape.columns)

    def columns(self, turn: rings.Turn, first, count: int):
        """Columns `first` to `first + count` of the turn's accumulator (several products' accumulators side
        by side in one turn's columns: a launch's paired outputs); in half-lane tensor memory
        (`Accumulators.half_lane`), the one accumulator allocated at those columns."""
        if not self.shape.half_lane:
            return column_span(self.tmem, turn.slot * self.shape.columns + first, count)
        offsets = [sum(self.shape.widths[:at]) for at in range(len(self.shape.widths))]
        if (first, count) not in zip(offsets, self.shape.widths, strict=True):
            raise ValueError(f"half-lane accumulators of {self.shape.widths} columns hold none of {count} "
                             f"columns from {first}")
        return self.apart[offsets.index(first)]

    def issued(self, turn: rings.Turn) -> None:
        """The product warp's turn's products all issued: the reader may wait on them."""
        plgpu.tcgen05_commit_arrive(self.done.at[turn.slot], **self.shape.topology.issued())

    def ready(self, turn: rings.Turn) -> None:
        """A reading role's turn: its products done, once, however many parts it reads (`slot`)."""
        plgpu.barrier_wait(self.done.at[turn.slot], phase=turn.rotation)

    def running_columns(self, first, count: int):
        """Columns `first` to `first + count` of the tile's running sums (`Accumulators.running`)."""
        return column_span(self.tmem, self.shape.count * self.shape.columns + first, count)

    def slot(self, turn: rings.Turn) -> "Accumulator":
        """The turn's accumulator, which the issuer reads, writes and updates in column parts
        (`Tcgen05Issuer.read`, `write`, `update`) once it is `ready`."""
        shape = (self.shape.rows, self.shape.columns)
        return Accumulator(column_span(self.tmem, turn.slot * self.shape.columns, self.shape.columns), shape)

    def release(self, turn: rings.Turn) -> None:
        """A reading role's turn read out: its accumulator free for the turn `count` after."""
        plgpu.wait_load_tmem()
        plgpu.barrier_arrive(self.read_done.at[turn.slot])

    def drain(self, turns) -> None:
        """The product warp's last turns' give-backs, which no later product waited for (`rings.drained`)."""
        rings.drained((self.read_done,), turns, self.shape.count)


def column_span(tmem, first, count: int):
    """Columns `first` to `first + count` of tensor memory `tmem`, every row."""
    return tmem.at[:, pl.ds(first, count)]


@dataclasses.dataclass(frozen=True)
class Accumulator:
    """A tile in tensor memory, the tcgen05 bundle's walk's and `products`' value: an fp32 accumulator, or a
    product's left operand a role wrote there (`Tcgen05Issuer.write`: FlashAttention 4's narrowed weights,
    16-bit, two to a column); its columns (`ref`; None for a tile that multiplies nothing, whose chunks are
    zeros), its shape and dtype, whether a product adds onto it (not at a tile's first step: tensor
    memory starts unset), whether every product issued into it is committed and awaited (`awaited`:
    `Tcgen05ChunksIssuer.register_products`', read as it lies), and the register layout it reads whole in
    where its tensor memory takes no view of its columns (`whole`: a pair's 64-row collective accumulator's,
    `Layout.TCGEN05_M64_COLLECTIVE`, its columns split over the lanes' halves; None for a row a lane's, read
    a span of columns at a time)."""
    ref: Ref | None
    shape: tuple[int, int]
    accumulate: jax.Array | bool = False
    dtype: Any = jnp.float32
    awaited: bool = False
    whole: plgpu_core.SomeLayout | None = None


class CommittedRing(rings.Ring):
    """A ring whose slots tcgen05's products give back: the product warp's commit arrives at a slot's release
    once every product it issued has read the slot (`tcgen05_commit_arrive`), where a register family's
    consumers arrive themselves (`rings.ring`'s `released_by_products`)."""

    def release(self, turn: rings.Turn) -> None:
        plgpu.tcgen05_commit_arrive(self.consumed.at[rings.opaque(turn.slot)])


@dataclasses.dataclass(frozen=True)
class PairedRing(CommittedRing):
    """A pair's ring (`Tcgen05Rings` over `PAIRED`): each step's block the pair's (`rings.Split`), each CTA
    loading its half into its own slot (`_copied`), the leader's load barrier tracking both CTAs' loads,
    which the leader's products read together; the leader's commit gives each slot back on both CTAs
    (`Topology.issued`), so each CTA's load waits for its own slot's release."""

    topology: Topology = PAIRED

    def copy(self, slot, view) -> None:
        """A step's block copied into `slot` over the pair (`_copied`), freed as any ring's slot is
        (`rings.Ring.load`); a step chosen among sources (`rings.Chosen`: matrices side by side) the chosen
        one's, which both CTAs choose alike (their column tile's), as any ring dispatches it."""
        if isinstance(view, rings.Chosen):
            super().copy(slot, view)
            return
        ref, copied = self._copied(view)
        plgpu.copy_gmem_to_smem(ref, self.smem.at[slot], self.full.at[slot], **copied)

    def _copied(self, tile) -> tuple:
        """A step's tile's source and its copy's partition over the pair: the pair's block, each CTA its half
        (`Topology.copied`); a block of no pair's indices each CTA's whole, its own load into its own slot at
        its own load barrier, which its own readers wait on (a keys-first walk's rows' statistics, which each
        CTA's compute warpgroups read whole: `attention_mosaic_dkv.streamed_statistics`)."""
        if not isinstance(tile, rings.Split):
            return tile, {}
        return tile.ref, self.topology.copied(tile.along)

    def release(self, turn: rings.Turn) -> None:
        plgpu.tcgen05_commit_arrive(self.consumed.at[rings.opaque(turn.slot)], **self.topology.issued())


SCALE_ROWS = 128
"""The rows of one block-scale tile (`scale_tiles`): tensor memory's lanes, one row's scales a lane
(`tcgen05.scales_layout`), so a block-scaled product's tile is whole 128s of rows and of columns."""

BLOCK_SCALED_COLUMNS = SCALE_ROWS
"""The columns of a block-scaled product's tile: its matrix's columns are its scales' rows (`SCALE_ROWS`)."""

SCALES_A_ROW = 4
"""Each row's scales one block-scale tile holds (`scale_tiles`): `.scale_vec::1X`'s four a 32-bit lane."""

SCALE_TILE = (32, 16)
"""A block-scale tile's shared-memory extent (`scale_tiles`, `tcgen05.scales_layout`'s): its 128 rows' four
scales each as 32 rows of 16, row `i`'s scale `j` at `[i % 32, (i // 32) % 4 * 4 + j]`, each warp's quarter
of the lanes a group of four columns."""


def scale_tiles(rows: int, scales: int) -> tuple[int, int, int, int]:
    """The shared-memory shape of `rows` rows' `scales` scales each as the block-scaled products read them
    (`tcgen05.scales_layout`; `async_copy_scales_to_tmem`'s `(MN // 128, K // 4, 32, 16)`): a tile
    (`SCALE_TILE`) each 128 rows' four scales."""
    return (rows // SCALE_ROWS, scales // SCALES_A_ROW, *SCALE_TILE)


def scales_tileable(scales) -> bool:
    """Whether block scales `[..., rows, scales]` lay out in whole tiles (`scales_tiled`): whole 128s of rows
    (`SCALE_ROWS`) and whole fours of scales a row (`SCALES_A_ROW`)."""
    *_, rows, columns = scales.shape
    return rows % SCALE_ROWS == 0 and columns % SCALES_A_ROW == 0


_TILE_ORDER = (0, 3, 2, 1, 4)
"""`scales_tiled`'s order of a row's split axes `(i // 128, (i // 32) % 4, i % 32, j // 4, j % 4)`: the
tile's row of tiles, its column of tiles, its lane, then the lane's 16 bytes (each quarter of 128 rows' four
scales a row). Its own inverse, so `scales_untiled` undoes it with the same order."""


def _in_tile_order(split: jax.Array, lead: int) -> jax.Array:
    """`split`'s five tile axes past its `lead` ones in `_TILE_ORDER`."""
    return jnp.transpose(split, (*range(lead), *(lead + axis for axis in _TILE_ORDER)))


def scales_tiled(scales: jax.Array, placed: jax.sharding.NamedSharding | None = None) -> jax.Array:
    """Block scales `[..., rows, scales]` laid out in their tiles (`scale_tiles`): row `i`'s scale `j` at
    `[i // 128, j // 4, i % 32, (i // 32) % 4 * 4 + j % 4]` (`scale_tile_place`), as
    `async_copy_scales_to_tmem` documents their preparation. `placed`, the scales' Explicit placement
    (`sharding.explicit_spec`) where an axis splits them, each device's share whole tiles: its rows' split
    the tiles' rows', its scales' the tiles' columns'."""
    *lead, rows, columns = scales.shape
    lanes = SCALE_TILE[0]
    *lead_p, rows_p, columns_p = (None,) * scales.ndim if placed is None else placed.spec
    split = scales.reshape(*lead, rows // SCALE_ROWS, SCALE_ROWS // lanes, lanes, columns // SCALES_A_ROW,
                           SCALES_A_ROW,
                           out_sharding=_placed(placed, *lead_p, rows_p, None, None, columns_p, None))
    return _in_tile_order(split, len(lead)).reshape(
        *lead, *scale_tiles(rows, columns),
        out_sharding=_placed(placed, *lead_p, rows_p, columns_p, None, None))


def scales_untiled(tiled: jax.Array, placed: jax.sharding.NamedSharding | None = None) -> jax.Array:
    """Block scales laid out in their tiles (`scales_tiled`'s `[..., rows // 128, scales // 4, 32, 16]`)
    back in their rows, `[..., rows, scales]`: the same order undone. `placed`, the tiles' Explicit
    placement where an axis splits them (`scales_tiled`'s)."""
    *lead, row_tiles, column_tiles, lanes, _ = tiled.shape
    *lead_p, rows_p, columns_p, _, _ = (None,) * tiled.ndim if placed is None else placed.spec
    split = tiled.reshape(*lead, row_tiles, column_tiles, lanes, SCALE_ROWS // lanes, SCALES_A_ROW,
                          out_sharding=_placed(placed, *lead_p, rows_p, columns_p, None, None, None))
    rows = _in_tile_order(split, len(lead))
    return rows.reshape(*lead, row_tiles * SCALE_ROWS, column_tiles * SCALES_A_ROW,
                        out_sharding=_placed(placed, *lead_p, rows_p, columns_p))


def _placed(placed: jax.sharding.NamedSharding | None, *partitions) -> jax.sharding.NamedSharding | None:
    """`partitions` on `placed`'s mesh, None where nothing is placed."""
    return None if placed is None else jax.sharding.NamedSharding(placed.mesh,
                                                                  jax.sharding.PartitionSpec(*partitions))


def scale_tile_place(row, scale, scales: int):
    """Where row `row`'s scale `scale` (ints or index arrays, broadcast together) of rows of `scales` scales
    each lies in their tiles (`scales_tiled`) read as rows of a tile's lane width, `[rows // 128 * scales //
    4 * 32, 16]`: its row and its column there, as a launch stores them (`rows.map_blocks`' `tiled`)."""
    lanes = SCALE_TILE[0]
    tile = row // SCALE_ROWS * (scales // SCALES_A_ROW) + scale // SCALES_A_ROW
    return (tile * lanes + row % lanes,
            row // lanes % (SCALE_ROWS // lanes) * SCALES_A_ROW + scale % SCALES_A_ROW)


def scale_memory(tiles: tuple[int, ...], stages: int) -> tuple[int, int]:
    """The tensor memory a ring of `stages` slots of block-scale tiles `tiles` (`scale_tiles`' shape) is
    copied to: a row a lane, each slot's scales its own columns (`ScaleRing._scales`); a slot of several
    tiles of rows (a 256-column product's matrix scales) its own tiles of rows, which lie each after the
    last along tensor memory's columns, so a slot's scales are contiguous columns either way."""
    rows, columns = tiles[0] * SCALE_ROWS, tiles[1] * SCALES_A_ROW
    return (rows, stages * columns) if rows == SCALE_ROWS else (stages * rows, columns)


@dataclasses.dataclass(frozen=True)
class ScaleRing(CommittedRing):
    """A block-scale stream's ring (`SCALE_TILE`): each slot's shared-memory tiles paired with the tensor
    memory its products read them from (`Tcgen05Issuer.scaled_products`), a step's columns of `tmem`. A step's
    scales are copied to its tensor memory by the product warp before its products (tcgen05.cp then
    tcgen05.mma, pipelined in issue order: PTX ISA 9.7.18.6.2), and again only once its products' commit has
    released the slot and the producer refilled it, so no copy overwrites scales a product still reads.

    With `span` steps a slot (`Tcgen05Rings.scale_spans`, row 16429), a shared-memory slot holds that many
    steps' tiles, which lie side by side in `scales_tiled`'s layout: loaded by one copy at its first step (a
    TMA copy's fixed occupancy of a step, two a step beside the operands', cost an MX step 67 to 119 ns on a
    B200) and given back by the commit after its last step's products. Its tensor memory stays a
    step's slot at the walk's depth (`stages`), the step's turn's, which the operands' rings' refill chain
    frees as it does at one step a slot. Its slots (`slots`) hold the steps the producer runs ahead of the
    products (`spanned_slots`). `ragged` (`mosaic.ScaleSpans.ragged`): each walk's slots from its own first
    step, its last given back at its last step however few of the span it holds, their turns the walks'
    carried (`persistent.Scheduled.spanned`), the ring bound to each tile's (`walk`, `on_tile`)."""

    tmem: Any = None
    span: int = 1
    ragged: bool = False
    walk: tuple | None = None
    """A ragged ring's tile: its first step's counter, its first slot's turn and its steps (`on_tile`)."""

    def on_tile(self, counter, turned, steps) -> "ScaleRing":
        """`rings.Ring.on_tile`: a ragged ring bound to the tile at step `counter`, its slots from turn
        `turned`, `steps` steps long."""
        if not self.ragged:
            return self
        if turned is None:
            raise ValueError("a ragged scale ring's walks carry their slots' turns (`persistent.tiled`'s "
                             "`spans`)")
        return dataclasses.replace(self, walk=(counter, turned, steps))

    def drained_turns(self, end, turned=None):
        """`rings.Ring.drained_turns`: the walks' carried turns where ragged, else whole spans of `end`."""
        return turned if self.ragged else (end + self.span - 1) // self.span

    @property
    def stages(self) -> int:
        """The walk's turns of it, a step's each: its tensor memory's slots (`scale_memory` of a step's
        tiles); its shared memory's slots where each holds a step (`span` one)."""
        if self.span == 1:
            return super().stages
        rows, columns = scale_memory(self._step_tiles(), 1)
        return self.tmem.shape[1] // columns if rows == SCALE_ROWS else self.tmem.shape[0] // rows

    def _step_tiles(self) -> tuple:
        """A step's tiles (`scale_tiles`' shape): spanned, one of a slot's `span` steps (`spanned_scales`'
        `[tiles, span, step, 32, 16]`)."""
        tiles, _, step, *tile = self.smem.shape[1:]
        return (tiles, step, *tile)

    def load(self, turn: rings.Turn, view, ahead: rings.Ahead | None = None) -> None:
        """`rings.Ring.load`; spanned, the ring's load of a slot's turn (`_placed`) at its first step: the
        copy of the slot's steps (`view`'s, `block_scale_views`) once its turn before is given back."""
        if self.span == 1:
            super().load(turn, view, ahead)
            return
        load, (held, within, _) = super().load, self._placed(turn)
        _when(within == 0, lambda: load(held, view, ahead))

    def acquire(self, turn: rings.Turn):
        if self.span == 1:
            return super().acquire(turn), self._scales(turn)
        loaded, (held, within, _) = super().loaded, self._placed(turn)
        _when(within == 0, lambda: loaded(held))
        return self._step(rings.opaque(held.slot), within), self._scales(turn)

    def slot(self, turn: rings.Turn):
        if self.span == 1:
            return super().slot(turn)
        held, within, _ = self._placed(turn)
        return self._step(rings.opaque(held.slot), within)

    def _step(self, slot, within):
        """A step's tiles of a spanned slot (`[1, span, step, 32, 16]`, one tile of rows,
        `Tcgen05Rings.spanned`) as tcgen05.cp reads them, a contiguous `[1, step, 32, 16]`."""
        return self.smem.at[slot, 0, pl.ds(within, 1)]

    def release(self, turn: rings.Turn) -> None:
        """`CommittedRing.release`; spanned, the slot's at its last step (its products' commit covering every
        step's before it)."""
        if self.span == 1:
            super().release(turn)
            return
        commit, (held, _, last) = super().release, self._placed(turn)
        _when(last, lambda: commit(held))

    def _placed(self, turn: rings.Turn) -> tuple:
        """Step `turn`'s place, the one mapping of a step to its slot (the ring's own loads, waits and
        give-backs `rings.Ring`'s at the slot's turn): its shared-memory slot's turn (`span` steps a turn of
        its `slots`), its place among the slot's steps (`_step`) and whether it is the slot's last. A ragged
        ring's from its tile's first step (`walk`), its walk's last step its slot's last too; else from the
        counter's, a Python int where the slot is known and `span` divides the walk's depth (an unrolled
        rotation, `rings.stepping`)."""
        if self.walk is not None:
            first, turned, steps = self.walk
            step = turn.counter - first
            within = step % self.span
            return (rings.Turn.of(turned + step // self.span, self.slots), within,
                    (within == self.span - 1) | (step == steps - 1))
        if self.ragged:
            raise ValueError("a ragged scale ring steps a tile it is bound to (`on_tile`)")
        within = (turn.slot % self.span if isinstance(turn.slot, int) and self.stages % self.span == 0
                  else turn.counter % self.span)
        return rings.Turn.of(turn.counter // self.span, self.slots), within, within == self.span - 1

    def _scales(self, turn: rings.Turn):
        """`turn`'s step's tensor memory (`scale_memory`): its columns of `tmem`, or its tiles of rows."""
        slot, slots, (rows, columns) = rings.opaque(turn.slot), self.stages, self.tmem.shape
        if rows == SCALE_ROWS:
            return self.tmem.at[:, pl.ds(slot * (columns // slots), columns // slots)]
        # Whole tiles of rows, the only rows a tensor-memory ref of scales slices: its first row a multiple of
        # a tile's, stated where its slot is traced.
        return self.tmem.at[pl.ds(pl.multiple_of(slot * (rows // slots), SCALE_ROWS), rows // slots), :]


def spanned_scales(scales: tuple, spans: mosaic.ScaleSpans, step: int, *, past: bool = False) -> tuple:
    """Block scales in `scales_tiled`'s layout (`[..., rows / 128, tiles, 32, 16]`), the rows' and the
    matrix's, each stream of several steps a slot (`spans`, its family's `scale_spans`) with its tiles split
    into steps of `step` tiles (`[rows / 128, steps, step, 32, 16]`), so a slot's span is one copy's box and
    each tile of rows' step a contiguous view (`ScaleRing._step`, `block_scale_views`): a free reshape, the
    depth whole steps (`mosaic_gpu.spanned_refused`), a matrix's groups and column tiles one axis, so a copy
    strides five dimensions at most (an NVFP4 matrix's six refused). `past`: a ragged span's box read past
    the last step padded with it, where no tensor copy's bounds read zeros there (an interpreted slice
    clamps)."""
    def split(each, span: int):
        if span == 1:
            return each
        stepped = each.reshape(-1, each.shape[-3] // step, step, *SCALE_TILE)
        if not past:
            return stepped
        return jnp.pad(stepped, [(0, 0), (0, span - 1)] + [(0, 0)] * 3, mode='edge')

    streams = (spans.a_scales, spans.b_scales)
    return tuple(split(each, span) for each, span in zip(scales, streams, strict=True))


def scale_spans(steps: int) -> tuple[int, ...]:
    """The scale spans a walk of `steps` steps every tile takes alike (`Tiles.scale_span`), widest first, its
    span axis at most a tensor map box's (`copies.BOX_ELEMENTS`: a slot's box `[1, span, step, 32, 16]`,
    `spanned_scales`), the launch's resources bounding it further (`grouped_mosaic._Mosaic._spanned`): each a
    whole divisor of its steps, so no slot holds two walks' steps. Walks whose slots are each their own
    (`mosaic.ScaleSpans.ragged`) take the spans their boxes do (`grouped_mosaic.SpanWalks.spans`)."""
    widest = min(steps, copies.BOX_ELEMENTS)
    return tuple(span for span in range(widest, 0, -1) if steps % span == 0)


def spanned_slots(stages: int, span: int) -> int:
    """The shared-memory slots of a block-scale ring of `span` steps a slot (`ScaleRing`) beside rings of
    `stages`: a step's refill waits for the products of the step `stages` before it, and a slot's for its
    turn before's last step, `span * (slots - 1) + 1` before, so as many slots as hold `stages - 1` steps
    past a slot's (its producer running no fewer steps ahead); `stages` at a step a slot."""
    return -(-(stages - 1) // span) + 1


@dataclasses.dataclass(frozen=True)
class PairedScaleRing(ScaleRing, PairedRing):
    """A pair's block-scale ring: each slot's tiles loaded as `PairedRing` loads a step (the rows' scales
    split, each CTA its own rows'; the matrix's replicated, each CTA the pair's columns', which the pair's
    product reads in each CTA's tensor memory), its tensor memory `ScaleRing`'s, allocated over the pair and
    filled on both CTAs by the leader's collective copies (`Tcgen05Issuer.scaled_products`; JAX's
    `tcgen05.async_copy_scales_smem_to_tmem` and its collective block-scaled MMA tests); its turns
    `ScaleRing`'s, a slot given back by `PairedRing`'s commit over the pair."""

    def _copied(self, tile) -> tuple:
        # The matrix's scales, a block of no pair's indices: each CTA loads it whole (`Topology.replicated`).
        if isinstance(tile, rings.Split):
            return super()._copied(tile)
        return tile, self.topology.replicated()


def block_scale_views(row_scales: Ref, matrix_scales: Ref, step: Callable[[jax.Array], jax.Array], *,
                      spans: mosaic.ScaleSpans, paired: bool = False) -> dict[str, tuple]:
    """A block-scaled product's scale rings' views (`ScaleRing`'s, `PairedScaleRing`'s, by their names): its
    rows' and its matrix's scale tiles at the tile's (`row_scales`, `matrix_scales`, `scales_tiled`'s), a
    step j's whole tiles at `step(j)`, or, a stream of several steps a slot (`spans`, its family's
    `scale_spans`, its scales split so: `spanned_scales`), the slot's of the span holding it (its ring
    copying them at the span's first step, `ScaleRing.load`; a ragged span's from its walk's own first
    step); a pair's rows' split as its rows are (`rings.Paired`), each CTA its own 128-row tile's, its
    matrix's loaded whole by each CTA."""
    def at(span: int):
        if span == 1:
            return lambda j: (0, step(j), 0, 0)
        if spans.ragged:
            # The slot's span from its walk's own first step: the steps from step `j`'s slot's first.
            return lambda j: (0, pl.ds(step(j - j % span), span), 0, 0, 0)
        return lambda j: (0, step(j) // span, 0, 0, 0)

    rows = at(spans.a_scales)
    return {'a_scales': (row_scales, (lambda j: rings.Paired(rows(j), 0)) if paired else rows),
            'b_scales': (matrix_scales, at(spans.b_scales))}


def _when(predicate, body: Callable[[], None]) -> None:
    """`body()` where `predicate` holds: at trace time where it is a Python bool, else at run time."""
    if isinstance(predicate, bool):
        if predicate:
            body()
        return
    pl.when(predicate)(body)


CHUNK_COLUMNS = 64
"""The accumulator columns an epilogue reads out of tensor memory at once: 64 fp32 registers a thread of its
warpgroup, the GEMM epilogue's chunk (`chunk_columns`)."""

LOAD_COLUMNS = 32
"""The fewest accumulator columns an epilogue reads out of tensor memory at once (`chunks`' `columns`): one
`tcgen05.ld` of 32 columns into its layout, a hook holding several tiles a chunk sharing `CHUNK_COLUMNS`'
registers among them (`Tcgen05Issuer.shared_chunk`)."""


class Tcgen05Issuer(mosaic.Issuer[Accumulator]):
    """tcgen05's issuer and home: products issued by one warp into fp32 accumulators in tensor memory
    (`Accumulator`), read from shared memory, asynchronous; an epilogue reads the accumulators out in column
    chunks (`chunks`, in an epilogue's register layout, `STORED`)."""

    name = "tcgen05"

    rows = 128  # a product's rows on one CTA (tcgen05's M without a CTA pair)

    role_rows = 128

    accumulator_rows = rows

    issues_in_consumers = False

    takes_register_left = False

    block_formats = (jnp.dtype(jnp.float8_e4m3fn), jnp.dtype(jnp.float8_e5m2), jnp.dtype(jnp.float4_e2m1fn))

    operands_in_registers = False

    staged_ordered = True

    products_overlap = True

    topology: Topology = SINGLE
    """The CTAs its products span (`Topology`): one, or a pair's whose leader issues each (`Tcgen05Rings`'
    pair)."""

    native_reads: bool = True
    """Whether a consumer may read its tiles in tensor memory's own layout (`TMEM`, a row a lane: `read`'s
    `layout`, `native_row`, `native_column`), any `LOAD_COLUMNS` of their columns at a time (a fused loss's
    rows reduced there, `linear_ce`): full-lane accumulators'; a half-lane tile's, read whole in the WGMMA
    layout (`Tcgen05Rings64`), none, its consumers reading it as its chunks give it (`chunks`)."""

    _HOME = "tcgen05's accumulators live in tensor memory, issued into by a walk's persist (`Tcgen05Rings`)"

    @property
    def layout(self) -> plgpu_core.SomeLayout:
        return STORED

    @property
    def row(self):
        return STORED.reduce(1)

    @property
    def column(self):
        return STORED.reduce(0)

    @property
    def native_row(self):
        """A vector over a tile's rows in tensor memory's own layout (`TMEM`, a row a lane), as a role that
        reads the tile there (`read`'s `layout`) scales its rows by it (a forward's rescale of its output)."""
        return TMEM.reduce(1)

    @property
    def native_column(self):
        """A vector over a tile's columns in tensor memory's own layout (`TMEM`), each lane holding all of
        it, as a role that reads the tile there takes it from each row: a keys-first backward's statistic of
        each query from its transposed scores, whose rows are keys (row 4839)."""
        return TMEM.reduce(0)

    @property
    def lane_columns(self) -> int:
        raise NotImplementedError(f"{self._HOME}, read out in chunks; no lane holds a column of one")

    def chunk_columns(self, columns: int) -> int:
        return min(columns, self.read_span)

    read_span: int

    def shared_chunk(self, columns: int, held: int) -> int:
        # A chunk's registers (`CHUNK_COLUMNS` fp32 a thread) shared among the tiles its hook holds of it.
        return max(LOAD_COLUMNS, self.chunk_columns(columns) // max(held, 1))

    def column_registers(self, columns: int, dtype) -> int:
        # An epilogue chunk's columns of the vector held at once (`chunk_columns`), in the epilogue's layout.
        return super().column_registers(self.chunk_columns(columns), dtype)

    def chunks(self, accumulators: tuple, columns: int | None = None) -> Iterator[tuple[int, tuple]]:
        # Each chunk's columns read from each accumulator's tensor memory (`read`) as its consumer asks for
        # it, after the chunk before it is stored: read all at once, every load was in flight together and a
        # thread held the tile's whole row, ptxas's least spill-free cap 144 at 128 columns and 208 at 192
        # where a chunk's model holds 112 (the compile gate's caps scan, EM-least). Fewer where its hook
        # takes fewer (`columns`, `gemm.pricing.hook_chunk`: a narrower stated staging's), never more; a
        # width no whole number of them its last chunk the rest (`stores.column_spans`: a 160-wide tile's 64,
        # 64 and 32, row 17930).
        width = accumulators[0].shape[1]
        for first, span in stores.column_spans(width, self._read_columns(width, columns)):
            yield first, tuple(self.read(acc, first=first, columns=span) for acc in accumulators)

    def rolled_chunks(self, accumulators: tuple, columns: int | None = None) -> tuple[int, int] | None:
        # Tensor memory read at a traced column (`column_span`, a multiple of the chunk's: Mosaic GPU's view
        # of it takes one it can prove divides its tiles), the chunks alike: a loop of them, one chunk's code.
        # A B300's gated pullback unrolled over its tile's chunks, 11K instructions, waited on fetching them
        # ten times as long as it issued (row 17762). An accumulator read whole (`Accumulator.whole`) or a
        # ragged last chunk stays unrolled.
        width = accumulators[0].shape[1]
        columns = self._read_columns(width, columns)
        if width == columns or width % columns or any(acc.whole is not None for acc in accumulators):
            return None
        return width // columns, columns

    def _read_columns(self, width: int, columns: int | None) -> int:
        """The columns a consumer reads out of a `width`-wide tile at once (`chunks`'): its chunk's, or its
        hook's where fewer."""
        return self.chunk_columns(width) if columns is None else min(columns, self.chunk_columns(width))

    def read(self, acc: Accumulator, *, first: int | jax.Array = 0, columns: int | None = None,
             pending: int = 0, layout: plgpu_core.SomeLayout = STORED) -> jax.Array:
        # Its columns out of tensor memory in `layout` (an epilogue's, `STORED`, or tensor memory's own,
        # `TMEM`), the load in flight until `wait_load_tmem` (`write` before overwriting tensor memory,
        # `Tensor.release` before releasing an accumulator); zeros for a tile that multiplies nothing. Its
        # products are awaited by a signal their commit arrives at (`signals`, `Tensor.ready`), not by
        # `pending`.
        del pending
        rows, width = acc.shape
        if columns is None:
            assert isinstance(first, int), "a read from a traced column states its columns"
            columns = width - first
        count = columns
        if acc.ref is None:
            return self.zeros((rows, count))
        if acc.whole is not None:
            # Its tensor memory takes no view of its columns (`Accumulator.whole`): read whole, in its layout.
            if (first, count) != (0, width):
                raise ValueError(f"a {acc.shape} accumulator in {acc.whole} reads whole, not {count} "
                                 f"columns from {first}")
            return plgpu.async_load_tmem(acc.ref, layout=acc.whole)
        return plgpu.async_load_tmem(column_span(acc.ref, first, count), layout=layout)

    def write(self, acc: Accumulator, value: jax.Array, *, first: int = 0) -> None:
        """`value` into the tile's columns from `first` in tensor memory, in its dtype (16-bit two to a
        column), from the layout it was read in, visible to a product once a signal publishes it
        (`Signal.published`):
        a softmax's narrowed weights for P·V, a keys-first backward's `Pᵀ` and `dSᵀ` for dV and dK, each the
        left operand of its product (`products`' TS form), a state rescaled in place. Awaits any in-flight
        `async_load_tmem` of this thread (`wait_load_tmem`) before overwriting tensor memory (row 8980)."""
        plgpu.wait_load_tmem()
        plgpu.async_store_tmem(column_span(_tensor_memory(acc), first, value.shape[-1]),
                               value.astype(jnp.dtype(acc.dtype)))

    def update(self, acc: Accumulator, fn: Callable[[jax.Array], jax.Array], *, first: int = 0,
               columns: int | None = None, layout=TMEM) -> None:
        """The tile's columns from `first` rewritten in place by `fn` (a correction's rescale of an output
        accumulator): read in `layout` and written back, the read awaited by its value's use. The products
        that last wrote them are the role's to await first (a signal their commit arrives at)."""
        self.write(acc, fn(self.read(acc, first=first, columns=columns, layout=layout)), first=first)

    def tensor_memory(self, shape: tuple[int, int], dtype=jnp.float32, layout=None):
        """A scoped allocation of a tile of `shape` in tensor memory (`pl.run_scoped`'s), 16-bit elements two
        to a column, in `layout` (a `plgpu.TMEMLayout` made for its columns, the accumulator's where None: a
        pair's 64-row product takes `TMEMLayout.M64_COLLECTIVE_LAYOUT(columns)`, read in
        `Layout.TCGEN05_M64_COLLECTIVE(columns)`); `Accumulator(ref, shape, dtype=dtype)` once scoped. Over a
        pair (`topology`) allocated together on both CTAs, as every tensor-memory allocation of a kernel whose
        products span the pair is: a kernel's tcgen05 instructions take one `.cta_group` (PTX ISA), so Mosaic
        GPU allocates its tensor memory all one way."""
        if layout is not None:
            # A layout states its packing itself (Mosaic GPU refuses both).
            return plgpu.TMEM(shape, dtype, layout=layout, collective=self.topology.paired)
        return plgpu.TMEM(shape, dtype, packed=jnp.dtype(dtype).itemsize < 4, collective=self.topology.paired)

    def signals(self, count: int = 1, *, by_products: bool = True) -> "Signals":
        """`count` barriers between a program's roles, one a turn, each arrived at once a turn by the product
        warp's commit (`by_products`: tensor-core ordered, as a role's tensor-memory writes before its
        arrival are) or by a role's threads (`Signals`; `.scratch()` scoped, `.opened(refs)` a `Signal`)."""
        return Signals(count, tensor_core=by_products)

    def started(self, shapes: tuple, initial: tuple | None = None) -> tuple:
        # A walk's accumulators are the tensor memory its persist gives it (`initial`, each an `Accumulator`);
        # a tile that walks no step has none, its chunks zeros (`persistent.unwalked`).
        if initial is not None:
            if tuple(acc.shape for acc in initial) != tuple(shapes):
                given = [acc.shape for acc in initial]
                raise ValueError(f"a walk of {shapes} was given tensor memory of {given}")
            return tuple(initial)
        return tuple(Accumulator(None, shape) for shape in shapes)

    def accumulated[C](self, segments, start: C, shapes: tuple, interpret: bool, initial: tuple | None = None
                       ) -> tuple[C, tuple]:
        # The accumulators stay in tensor memory, out of the loops' carries: a step's products add onto them
        # but at the walk's first step, which a flag the loops carry tells. A loop's index is no step's
        # counter where the walk takes a rotation of its ring a trip (`rings.stepping`: the rotation's), so
        # an index against the first step's counter restarted the sum at every rotation of a tile past the
        # first whose steps no rotation's end meets (a 576-deep product at four stages lost its second
        # tile's first three steps).
        del interpret
        accumulators = self.started(shapes, initial)
        if any(acc.ref is None for acc in accumulators):
            raise ValueError(f"{self._HOME}: a walk takes the tensor memory its persist gives it")
        # The flag counts no step before a walk's first and one after it.
        state = (start, jnp.zeros((), jnp.int32))
        for loop in segments:
            def stepped(index, state, step=loop.step):
                carry, taken = state
                at = tuple(dataclasses.replace(acc, accumulate=taken > 0) for acc in accumulators)
                return step(index, carry, at)[0], jnp.ones((), jnp.int32)

            state = lax.fori_loop(loop.lo, loop.hi, stepped, state)
            if loop.finish is not None:
                raise ValueError(f"{self._HOME}: a walk issues no deferred product (its products' "
                                 "barriers are its turn's)")
            if loop.then is not None:
                loop.then()
        return state[0], accumulators

    def products(self, acc: Accumulator, lhs, rhs, *, accumulate: bool = True, released=None,
                 support=None) -> Accumulator:
        """`Issuer.products`: the left operand from shared memory, or from tensor memory (an `Accumulator` a
        role wrote, tcgen05's TS form: FlashAttention 4's P·V), the right from shared memory, issued over its
        `topology`'s CTAs; `released`, where given, a barrier the product arrives at once it has read its
        operands (a stage's release, which a walk of its own gives back by it: attention's on Blackwell)."""
        mosaic.whole_products(self, support)
        issuer.issuing()
        left = _tensor_memory(lhs) if isinstance(lhs, Accumulator) else lhs
        plgpu.tcgen05_mma(_tensor_memory(acc), left, rhs, released,
                          accumulate=acc.accumulate if accumulate else False, **self.topology.issued())
        return dataclasses.replace(acc, accumulate=True)

    def issued_when(self, issuing, acc, issue):
        # Tensor memory its products write in place: issued under a branch on `issuing`, `acc` as it was (its
        # `accumulate` the walk's); a value (an interpreted walk's) by the issuer's own branch.
        if not isinstance(acc, Accumulator):
            return super().issued_when(issuing, acc, issue)
        return issuer.issued_in_place(issuing, acc, issue)

    def added_onto(self, acc, adds):
        # A sum's first step overwrites tensor memory (`accumulate` false), as a walk's first step does.
        return dataclasses.replace(acc, accumulate=adds) if isinstance(acc, Accumulator) else acc

    def scaled_products(self, acc: Accumulator, lhs, rhs, scales: tuple) -> Accumulator:
        """`products` of block-scaled operands (an MX product's: each 32 depths of `lhs`'s rows and `rhs`'s
        columns times its E8M0 scale), `scales` the step's two `ScaleRing` slots, each its shared-memory tiles
        and their tensor memory: both copied in, then the products read them (`tcgen05_mma`'s `a_scale`,
        `b_scale`)."""
        (a_tiles, a_scale), (b_tiles, b_scale) = scales
        issuer.issuing()
        # Over a pair, each copy is the leader's collective one: every CTA's tiles into its own tensor memory.
        plgpu.async_copy_scales_to_tmem(a_tiles, a_scale, **self.topology.issued())
        plgpu.async_copy_scales_to_tmem(b_tiles, b_scale, **self.topology.issued())
        plgpu.tcgen05_mma(_tensor_memory(acc), lhs, rhs, a_scale=a_scale, b_scale=b_scale,
                          accumulate=acc.accumulate, **self.topology.issued())
        return dataclasses.replace(acc, accumulate=True)

    def settled(self, pending: int = 0) -> None:
        # The walk's release of a step's slots is its products' commit (`CommittedRing`): nothing to await.
        del pending

    def zeros(self, shape: tuple[int, ...]) -> jax.Array:
        # In its epilogue's layout (`STORED`; a 64-row tile's WGMMA one, `Tcgen05Rings64`).
        return plgpu.layout_cast(jnp.zeros(shape, jnp.float32), self.layout)

    def added_into(self, acc, value, interpret: bool):
        raise NotImplementedError(f"{self._HOME}; nothing adds a register tile into one")

    def product_with[T](self, lhs, rhs, shape: tuple[int, int], between: Callable[[], T]
                        ) -> tuple[T, jax.Array]:
        del lhs, rhs, shape, between
        raise NotImplementedError(f"{self._HOME}; a fresh product takes the launch's, not its own")

    def registers_product(self, lhs, rhs):
        raise NotImplementedError(f"{self._HOME}; its operands are read from shared or tensor memory")

    def register_products(self, acc, parts, rhs):
        raise NotImplementedError(f"{self._HOME}; its operands are read from shared or tensor memory")

    def rescaled_products(self, acc, scale, parts, rhs, interpret: bool):
        raise NotImplementedError(f"{self._HOME}; its operands are read from shared or tensor memory")


@dataclasses.dataclass(frozen=True)
class Tcgen05Rings(Tcgen05Issuer, ring_family.RingFamily[Accumulator]):
    """tcgen05's bundle: its issuer and tensor-memory home (`Tcgen05Issuer`) on TMA rings a producer warpgroup
    fills (`ring_family.RingFamily`), whose slots its products release by their commit (`CommittedRing`). A
    persistent launch's tiles run three roles: the producer's load warp fills the rings, its product warp
    walks each tile's steps into one of two accumulator turns in tensor memory (`issue`), and the consumer
    warpgroup reads each finished tile's accumulators out in chunks and stores them (`finish`), freeing its
    turn for the tile after next, so a tile's epilogue runs while the next tile's products fill the other
    (JAX's `blackwell_ragged_dot_mgpu.py`'s schedule, CUTLASS's sm100 persistent GEMM). Over a pair of CTAs
    (`Tcgen05PairRings`), CUTLASS's 2-SM UMMA."""

    consumers = 1
    gathers_rows = True  # its load warp's TMA four-row gathers (`gathered.Committed`, row 1376)
    bounds_entries = True  # its load warps' entries read within the table (`gathered.Gathers`, `filled`)
    gathers_four_rows = True  # its load warps' TMA four-row gathers (`gathered.Gathers`)
    takes_pingpong = False  # its accumulators in tensor memory turn by tile (`persist`), one product warp
    claims_tiles = True  # its issuing warpgroup claims the tiles (`persist`'s `claimed`, `CLAIMING`)
    reads_settled = False  # its load warps' own `persist`
    fixes_up_in_tensor_memory = True  # its partials a chunk of tensor memory at a time (`moved_partials`)

    turns: int = 2
    """The accumulator turns a launch's tensor memory holds: an epilogue reads one while the products fill
    the other."""

    read_span: int = CHUNK_COLUMNS
    """The consumer's read-out in columns. A codec may require several tensor loads together."""

    def staging_chunks(self, staging: tuple[int, int] | None):
        if staging is None or staging[0] <= self.read_span or staging[0] % LOAD_COLUMNS:
            return self
        return _reading(self, staging[0])

    def turned(self, turns: int) -> "Tcgen05Rings | None":
        # Two turns, or one (CUTLASS's sm100 block-scaled builder's at a 256-column product, whose two turns
        # and scale rings outgrow tensor memory): its epilogue then reads a tile out before the next tile's
        # products issue (`Accumulators` of one). One family a count (`_turned`), as caches keyed by it ask;
        # its scale spans kept (`spanned`).
        if turns not in (1, 2):
            return None
        base = self.untuned or self
        turned = base if turns == base.turns else _turned(base, turns)
        return turned if turned.scale_spans == self.scale_spans else _spanned(turned, self.scale_spans)

    untuned: "Tcgen05Rings | None" = None
    """The family a turned one (`turned`) was made from; None for one at its own turns."""

    scale_spans: mosaic.ScaleSpans = mosaic.STEPPED
    """The steps a slot of each of its block-scale rings holds (`ScaleRing.span`), its tile's (`spanned`)."""

    def spanned(self, span: int, extents: tuple[int, int]) -> "Tcgen05Rings | None":
        """`mosaic.Family.spanned`: any span a slot's one copy boxes, its span axis at most a tensor map box's
        (`copies.BOX_ELEMENTS`; the walk's steps and the launch's resources bound it further: `scale_spans`,
        `mosaic_gpu.spanned_refused`), on each stream whose step's scales are one tile of rows (of
        `extents`, a CTA's rows and its products' columns), a step a slot where several (a 256-column pair's
        matrix scales): a spanned step of several tiles of rows would lie apart in its slot, copied to tensor
        memory a tcgen05.cp a tile (which reads a contiguous source alone), more issues a step than its
        stepped slot's one (row 16429 review). One family a layout (`_spanned`), as caches keyed by it ask."""
        if not 1 <= span <= copies.BOX_ELEMENTS:
            return None
        rows, columns = extents
        # TMA partitions a replicated copy along its leading non-singleton axis. For a spanned
        # column tile this is the span itself. The row copy already splits on the pair's rows.
        replicated = columns == SCALE_ROWS and span % self.topology.ctas == 0
        spans = mosaic.ScaleSpans(span if rows == SCALE_ROWS else 1, span if replicated else 1,
                                  self.scale_spans.ragged)
        return self if spans == self.scale_spans else _spanned(self, spans)

    def ragged_spans(self) -> "Tcgen05Rings":
        spans = self.scale_spans
        if spans.ragged or max(spans.a_scales, spans.b_scales) == 1:
            return self  # ragged already, or no ring of several steps a slot
        return _spanned(self, spans._replace(ragged=True))

    def moved_partials(self, summed, partials, opening, opened, first, gathered, store, combine, *,
                       interpret: bool, exchange) -> tuple[Callable, Callable] | None:
        """`Family.moved_partials` of a tile whose fp32 accumulator stays in tensor memory (`Accumulator`), a
        chunk of its columns at a time (`chunk_columns`), never the whole tile in a thread's registers: a
        program's partial left by its threads' stores, each chunk read out of tensor memory into its slot's
        columns, every chunk's before its one arrival (`fixed_up`); the last arriver's merge, each chunk's
        partials read back in the programs' order (the first program's from its slot, then each later one's)
        and combined, written back into the accumulator's columns, the accumulator then stored as a tile
        one program walked is (`store`), its epilogue reading it out as ever. A register value (a merged
        tile's) moves as a register family's does (None)."""
        del exchange, interpret
        if not isinstance(summed, Accumulator):
            return None
        width = summed.shape[1]
        spans = stores.column_spans(width, self.chunk_columns(width))

        def left(refs, at) -> None:
            for column, span in spans:
                chunk = self.read(summed, first=column, columns=span)
                plgpu.wait_load_tmem()
                plgpu.store(refs.at[at, :, pl.ds(column, span)], chunk, optimized=False)

        def merged() -> None:
            def read(refs, at, column, span):
                return plgpu.load(refs.at[at, :, pl.ds(column, span)], layout=STORED, optimized=False)

            for column, span in spans:
                running = lax.fori_loop(
                    first + 1, gathered, lambda other, running, column=column, span=span: combine(
                        running, read(partials, other, column, span)), read(opening, opened, column, span))
                self.write(summed, running, first=column)
            plgpu.commit_tmem()
            store(summed)

        return left, merged

    def held_area(self, consumers: int) -> int:
        # Its accumulators live in tensor memory, a tile's a turn of it (`turns`), its epilogue reading them
        # out in chunks (`chunks`): a turn's columns of its rows bound a tile, not a thread's registers, which
        # bounded no 128 x 256 tile (row 15420: a qkv input gradient's chain, whose replay narrows its columns
        # four ways, took none on tcgen05). A launch whose turns, running sums or programs outgrow tensor
        # memory is refused at its tile (`pricing.granular_tile`). A pair's products accumulate both CTAs'
        # columns in each CTA's turn (`pricing.cluster_columns`), so a CTA's own columns, the width its
        # derivation searches, are the turn's over the pair.
        columns = (generation.gpu_target().tmem_columns or 0) // self.turns
        return columns // (self.cluster if self.pairs_product else 1) * self.rows * consumers

    def column_unit(self, dtype) -> int:
        # A packed 4-bit operand's swizzled row spans 256 of them along its depth (K-major, as tcgen05 reads
        # E2M1), not along a tile's columns: the columns step by the 128 its block scales' tiles take.
        return min(super().column_unit(dtype), BLOCK_SCALED_COLUMNS)

    sums_in_persist = True  # each window's partial promoted by the epilogue warpgroup (`persist`'s `summed`)
    # Its FP8 products exactly summed a 128-deep window at a time, each window's partial scaled where the
    # launch states its scales (`persist`'s `scaled`: DeepSeek-V3's blockwise product on a B200, row 17541).
    fp8_formats = (jnp.dtype(jnp.float8_e4m3fn), jnp.dtype(jnp.float8_e5m2))

    rewrites_in_persist = True  # a rewriting warpgroup between the loads and the products (`prepared`)

    @property
    def rewriting(self) -> mosaic.Issuer:
        """The layouts a rewriting warpgroup reads a stage's tiles in (`persist`'s `prepared`): wgmma's, whose
        64-row tiles a swizzled stage loads natively; tcgen05's own is tensor memory's 128 lanes."""
        return mosaic_sm90.WGMMA

    sums_in_windows = True  # a window's partials a turn of tensor memory, its epilogue's to promote

    def tensor_columns(self, columns: int, accumulators: int, summed: bool = False) -> int:
        # Each turn holds every accumulator of a tile (`persist`); exactly summed, the turns hold a window's
        # partials and the tile's running sums take as many columns again.
        return (self.turns + summed) * columns * accumulators

    def stream_tensor_columns(self, blocks: dict, stages: int) -> int:
        # Each block-scale ring's tensor memory as `streams` allocates it (`scale_memory` in `SCALES_LAYOUT`,
        # its rows past 128 and its replication its own columns: `resources.tensor_memory_columns`); a slot
        # of several tiles of scale rows (a 256-column product's matrix scales) is its whole tiles' columns,
        # which a slice of its rows reads at its parent's row stride (`ScaleRing._scales`).
        memories = [(scale_memory(shape, stages), dtype) for shape, dtype in blocks.values()
                    if tuple(shape[-2:]) == SCALE_TILE]
        return resources.tensor_memory_columns([
            plgpu.TMEM(memory, dtype, layout=plgpu.TMEMLayout.SCALES_LAYOUT) for memory, dtype in memories])

    def streams(self, blocks: dict, stages: int, consumers: int, multicast: tuple[str, ...] = (),
                swizzles: dict[str, int] | None = None, copies: dict[str, int] | None = None,
                gathered: tuple[str, ...] = (), joined: tuple[str, ...] = (),
                depths: dict[str, int] | None = None) -> dict:
        del joined  # a pair a stream (`Family.streams`)
        stages = rings.one_depth(stages, depths)
        from dew.nn.kernels.templates import gathered as gathered_rows  # it builds on `rings.Ring`

        if multicast:
            raise NotImplementedError("tcgen05's pair of CTAs shares a product, not a multicast ring "
                                      "(`PAIR`: each CTA loads its half of a step's block)")
        if self.topology.paired and any(count > 1 for count in (copies or {}).values()):
            raise NotImplementedError("a pair's streams are its blocks whole, each CTA's half or the whole "
                                      "block (`PairedRing`), or each CTA's own gathered rows "
                                      "(`gathered.Committed`'s `topology`): no copies in pieces")
        # A gathered stream's rows are its load warp's four-row gathers (`gathered.Committed`).
        # Piecewise row copies address the logical view directly. Only a
        # whole operand has a physical staging layout for its half tiles.
        layouts: dict[str, int | None] = {**(swizzles or {})}
        for name, (shape, dtype) in blocks.items():
            if (copies or {}).get(name, 1) == 1:
                layouts[name] = self.stream_swizzle(shape, dtype, layouts.get(name))
        streams = {name: gathered_rows.ring(shape, dtype, stages, released_by_products=True,
                                            swizzle=layouts.get(name))
                   if name in gathered else
                   rings.ring(shape, dtype, stages, swizzle=layouts.get(name),
                               copies=(copies or {}).get(name, 1), released_by_products=True)
                   for name, (shape, dtype) in blocks.items()}
        # A block-scale stream's steps each pair with the tensor memory their products read them from
        # (`scale_memory`), a pair's allocated over both CTAs, as its product reads it; its `scale_spans`
        # steps a shared-memory slot (`ScaleRing.span`), its slots `spanned_slots`.
        for name, (shape, dtype) in blocks.items():
            if tuple(shape[-2:]) == SCALE_TILE:
                if (span := self.scale_spans.at(name)) > 1:
                    tiles, step, *tile = shape
                    streams[name] = rings.ring((tiles, span, step, *tile), dtype, spanned_slots(stages, span),
                                               released_by_products=True)
                streams[name]['tmem'] = plgpu.TMEM(scale_memory(shape, stages), dtype,
                                                   layout=plgpu.TMEMLayout.SCALES_LAYOUT,
                                                   collective=self.topology.paired)
        return streams

    def stream_swizzle(self, shape: tuple, dtype, stated: int | None) -> int | None:
        """A full-lane operand leaves its layout to Mosaic unless the walk specifies one."""
        return stated

    def opened(self, allocated: dict, views: dict | None = None) -> dict:
        from dew.nn.kernels.templates import gathered  # it builds on `rings.Ring`

        del views
        # A block-scale stream's slots its `scale_spans` steps each, as `streams` allocated them.
        def spanned(name: str) -> dict:
            span = self.scale_spans.at(name)
            return {'span': span, 'ragged': self.scale_spans.ragged and span > 1}

        if self.topology.paired:
            # A gathered stream's slots each CTA's own rows (`gathered.Committed`'s `topology`).
            return {name: PairedScaleRing(**scoped, topology=self.topology, **spanned(name))
                    if 'tmem' in scoped else PairedRing(**scoped, topology=self.topology)
                    if isinstance(scoped['full'].dtype, plgpu_core.BarrierType)
                    else gathered.Committed(**scoped, topology=self.topology)
                    for name, scoped in allocated.items()}
        # A gathered stream's load barriers are shared memory of its own (`gathered.ring`).
        return {name: ScaleRing(**scoped, **spanned(name)) if 'tmem' in scoped
                else CommittedRing(**scoped) if isinstance(scoped['full'].dtype, plgpu_core.BarrierType)
                else gathered.Committed(**scoped) for name, scoped in allocated.items()}

    def persist_schedule(self, consumers: int, width: int, *, summed: bool = False,
                         rewrites: bool = False, producer: int | None = None,
                         claims: int = 0, widths: tuple[int, ...] = ()) -> handoffs.Schedule:
        """A persistent walk's roles: its `consumers` epilogue warpgroups, a rewriting warpgroup where its
        steps' slots are rewritten (`persist`'s `prepared`), and the issuing warpgroup's warps, lowered to
        `producer` (`handoffs.Schedule.floor`), or the issuing warpgroup whole where its tiles are claimed
        (a grid index of `claims` places: `CLAIMING`, the claims it hands the epilogue); and its accumulator
        turns (`turns` of `width` columns, `Accumulators`, their running sums past them where exactly
        `summed`), which the product warp fills and the epilogue gives back."""
        if claims and (summed or rewrites or self.topology.paired):
            raise NotImplementedError("a claiming launch's tiles are one CTA's plain product's: no exact "
                                      "sums, rewritten steps or pair (the launch control claims a CTA's)")
        rewriting = (handoffs.Role("rewrite", 1),) if rewrites else ()
        roles = (handoffs.Role("epilogue", consumers), *rewriting, *((CLAIMING,) if claims else ISSUING))
        claimant = CLAIMING.name if claims else PRODUCTS.name
        claimed = ((handoffs.HandOff("claims", persistent.claims(claims), claimant, ("epilogue",)),)
                   if claims else ())
        accumulators = handoffs.HandOff("accumulators", Accumulators(
            self.turns, self.rows, width, self.topology, running=summed, widths=widths), claimant,
            ("epilogue",))
        return handoffs.Schedule(roles, (accumulators, *claimed), floor=producer)

    def persist_scratch(self, consumers: int, rewrites: tuple[int, ...] = (), *, pingpong: bool = False,
                        exchanged: bool = False, claimed: tuple = ()) -> tuple[tuple, int]:
        del exchanged  # its partials leave tensor memory as its threads' stores
        self.pingponged(pingpong)
        # Its accumulator turns' barriers, filled and drained (`persist`), each rewritten ring's slots'
        # publish barriers (`prepared`), a claiming launch's claims and its cluster launch control's answers
        # and barriers (`claimed`), and its tensor memory's address: what `persist` scopes.
        accumulators, *claims = self.persist_schedule(consumers, 0, claims=len(claimed)).stated()
        return ((*accumulators.barriers(), *(each.scratch() for each in claims),
                 *rings.publish_barriers(rewrites),
                 *(persistent.claiming_scratch(claimed).values() if claimed else ())),
                resources.TMEM_ADDRESS_BYTES)

    def persist(self, streams, tiles: tuple[int, ...], schedule: Callable, issue: Callable, finish: Callable,
                *, consumers: int, axis: str, outputs: tuple, interpret: bool, in_flight: int = 0,
                unrolled: bool = False, accumulators: tuple = (), summed: int = 0,
                prepared: Callable | None = None, producer: int | None = None,
                pingpong: bool = False, chunks: tuple[int, int] | None = None,
                once: dict | None = None, whole: bool = False, exchanged: bool = False,
                settled: frozenset = frozenset(), claimed: tuple = (),
                scaled: Callable | None = None) -> None:
        """`mosaic.Family.persist`, its tiles' accumulators turning in tensor memory, no ping-pong
        (`takes_pingpong`). With `claimed`, a grid's axis names, a program a tile, its tiles claimed as it
        runs by its issuing warpgroup (`CLAIMING`, `_claiming`) and handed to its epilogue. With `prepared`,
        `prepared(tile, index, slots)` rewrites each step's slots before its products read them (a kernel
        gradient's neighbouring groups' rows zeroed), run by a role of its own past the consumers
        (`warpgroups`: the launch's consumers one more): it waits for each step's loads, rewrites them,
        publishes them to the tensor cores and arrives at the step's `masked` barrier, which the product warp
        waits for in the loads' place (a ring of three parties: the producer's loads, the rewrite, the
        products). With `summed`, an exactly summed launch's (`exact_sums`): each tile's steps `summed` at a
        time, a window, each window's products into a turn's partials of their own (its first product not
        accumulating), which the epilogue warpgroup promotes into the tile's running sums in tensor memory
        (`promoted`: each chunk of the partial and the running sum out, an IEEE add, the sum back) once their
        commit arrives, freeing the turn for the window after next; the tile's store reads the running sums.
        Each window is a turn (`persistent.tiled`'s `turns`), so the products of a window run while the
        epilogue promotes the one before; with `scaled` (an exactly summed launch's), each window's partial
        scaled first: `scaled(index, tile, windows)`, called as the epilogue starts a tile of `windows`, gives
        each window's scaling `(start, columns, partial) -> partial` of each chunk of it from `start` (a
        blockwise-scaled product's, a window its 128-deep step, whose scales its template loads:
        `gemm.step_scales.persisted`). Its tiles hold no once streams: a tile's walk is its product warp's and
        its epilogue's apart, its accumulators in tensor memory, so no one role walks a tile's plan whole
        (`mosaic.Walk.persisted`)."""
        del exchanged, whole  # its partials leave tensor memory as its threads' stores, which read no window
        self.pingponged(pingpong)
        self.settling(settled)
        self._persisted_refused(once, accumulators, summed=bool(summed), rewritten=prepared is not None)
        del in_flight  # the products' commit releases each step's slots
        opened = self.opened(streams)
        for ring in opened.values():
            ring.initialized()
        staging = self.output_staging(outputs, consumers, chunks)
        forms = tuple(map(stores.Output.of, outputs))
        rewrites = () if prepared is None else tuple(ring.stages for ring in opened.values())
        width = sum(shape[1] for shape in accumulators)
        offsets = [sum(shape[1] for shape in accumulators[:index]) for index in range(len(accumulators))]
        def windows(steps):
            return 1 if not summed else (steps + summed - 1) // summed

        # Ragged scale spans' slot turns carried across the tiles (`mosaic.ScaleSpans.ragged`); no carry else.
        spans = self.scale_spans.turns if self.scale_spans.ragged else None

        roles = self.persist_schedule(consumers, width, summed=bool(summed), rewrites=prepared is not None,
                                      producer=producer, claims=len(claimed),
                                      widths=tuple(shape[1] for shape in accumulators))
        handed = len(roles.handoffs)

        def scoped(*allocated, **claiming):
            tensor, *claims = roles.opened(allocated[:handed])
            order = persistent.Order(tiles, schedule, axis, claims[0] if claims else None)
            # The product warp reads each step's slots once the rewrite publishes them (`prepared`): each
            # slot's `masked` barrier in its loads' place.
            masked = (dict(zip(opened, allocated[handed:handed + len(rewrites)], strict=True)) if rewrites
                      else {})
            smems = allocated[handed + len(rewrites):]
            issued = ({name: _published(ring, masked[name]) for name, ring in opened.items()} if masked
                      else opened)

            def held(turn: rings.Turn) -> tuple:
                # The turn's accumulators: each its columns of the turn's share of tensor memory.
                return tuple(Accumulator(tensor.columns(turn, offset, shape[1]), shape)
                             for offset, shape in zip(offsets, accumulators, strict=True))

            # An exactly summed tile's running sums: the columns past the turns'.
            running = tuple(Accumulator(tensor.running_columns(offset, shape[1]), shape)
                            for offset, shape in zip(offsets, accumulators, strict=True)) if summed else ()

            products = self._issued(issued, issue, tensor, held, running, summed=summed, interpret=interpret,
                                    unrolled=unrolled)

            def epilogue(index):
                visit = self._read_out(self._stores(smems, index, forms), index, tensor, held, running,
                                       issue, finish, summed=summed, accumulators=accumulators,
                                       scaled=None if scaled is None else functools.partial(scaled, index))
                order.walked(visit, windows)
                plgpu.wait_smem_to_gmem(0, wait_read_only=True)

            def load(index):
                # The rings this load warp issues into, each its share (`rings.Ring.issued_by`).
                count = roles.role("load").count
                issued_here = {name: shared for name, ring in opened.items()
                               if (shared := ring.issued_by(index, count)) is not None}
                loads = functools.partial(rings.loads, issued_here)
                loaded, _, *turned = persistent.tiled(tiles, schedule, loads, axis=axis, spans=spans)
                bodies.released(interpret)
                rings.drain(issued_here.values(), loaded, *turned)

            def issue_all(index):
                del index  # one product warp
                _, computed, *_ = persistent.tiled(tiles, schedule, products, axis=axis, turns=windows,
                                                   spans=spans)
                tensor.drain(computed)

            rewriting = {}
            if prepared is not None:
                rewritten = functools.partial(rings.rewritten, opened, masked, prepared)

                def rewrite(index):
                    del index
                    persistent.tiled(tiles, schedule, rewritten, axis=axis)

                rewriting["rewrite"] = rewrite
            if claimed:
                roles.run(epilogue=epilogue, issuing=lambda _: self._claiming(
                    claimed, claims[0], claiming, schedule, opened, products, tensor, (windows, spans),
                    interpret))
            else:
                roles.run(epilogue=epilogue, load=load, mma=issue_all, **rewriting)

        # Each ring's slots' rewrites published, a barrier of the ring's own (`prepared`); a claiming
        # launch's cluster launch control's (`persistent.claiming_scratch`).
        swizzling.run_scoped(scoped, *roles.scratch(generation.gpu_target()),
                             *rings.publish_barriers(rewrites), *staging, collective_axes="wg",
                             **(persistent.claiming_scratch(claimed) if claimed else {}))

    def _persisted_refused(self, once, accumulators: tuple, *, summed: bool, rewritten: bool) -> None:
        """`persist`'s refusal of a launch it does not walk: once streams (a tile's products and its read are
        two roles'), no accumulators stated, a pair's exact sums or rewritten steps, or accumulators of
        other than a CTA's rows."""
        if once is not None:
            raise NotImplementedError(f"{self.name}'s tiles hold no once streams: a tile's products and its "
                                      f"read are two roles'")
        if not accumulators:
            raise ValueError(f"{self._HOME}: a persistent launch states their shapes (`accumulators`)")
        if self.topology.paired and (summed or rewritten):
            raise NotImplementedError("a pair's tiles are a plain product's: no exact sums or rewritten "
                                      "steps")
        rows = {shape[0] for shape in accumulators}
        if rows != {self.rows}:
            raise ValueError(f"a tcgen05 accumulator is {self.rows} rows on one CTA, not {sorted(rows)}")

    def _claiming(self, claimed: tuple, claims, allocations, schedule: Callable, opened: dict,
                  products: Callable, tensor: "Tensor", turns: tuple, interpret) -> None:
        """A claiming launch's issuing warpgroup (`CLAIMING`): each tile claimed at a warpgroup's semantics
        and handed to the epilogue (`persistent.claiming`), its first load warp's loads and its product
        warp's products of it run in its warps, a warp map a tile (no warp reads a claim), then drained;
        `turns` the tiles' accumulator windows and ragged scale spans' slot turns (`persist`'s)."""
        windows, spans = turns
        load, mma = 0, ISSUING[0].count
        # The first load warp loads every ring whole (a ring spread over the load warps, its first's share).
        issued = {name: shared for name, ring in opened.items()
                  if (shared := ring.issued_by(0, 1)) is not None}
        loads = functools.partial(rings.loads, issued)

        def visit(counter, scheduled, done):
            @plgpu.warp_map
            def _(warp):
                pl.when(warp == load)(lambda: loads(counter, scheduled, done))
                pl.when(warp == mma)(lambda: products(counter, scheduled, done))

        loaded, computed, *turned = persistent.claiming(claimed, claims, allocations, schedule=schedule,
                                                        visit=visit, turns=windows, spans=spans)

        @plgpu.warp_map
        def drained(warp):
            def loads_drained():
                bodies.released(interpret)
                rings.drain(issued.values(), loaded, *turned)

            pl.when(warp == load)(loads_drained)
            pl.when(warp == mma)(lambda: tensor.drain(computed))

    def _read_out(self, store: Callable, index, tensor: "Tensor", held: Callable, running: tuple,
                  issue: Callable, finish: Callable, *, summed: int, accumulators: tuple,
                  scaled: Callable | None = None) -> Callable:
        """`persist`'s epilogue warpgroup's visit of a tile (`persistent.tiled`'s): an active tile's
        accumulators awaited (`_awaited`, each window scaled as `scaled(tile, windows)` gives where given) as
        its template's `issue` walks it, past what that issues ahead of its walk (its epilogue's side tiles'
        copies, under the products), its template's `finish` storing them by `store`, its turn then given
        back; an inactive tile finished from a walk of no steps."""
        def visit(counter, scheduled: persistent.Scheduled, done_turns):
            del counter
            active, steps, tile = scheduled.active, scheduled.steps, scheduled.tile

            def walked() -> None:
                windows = None if scaled is None else scaled(tile, (steps + summed - 1) // summed)
                awaited: list = []

                def walk(step, start, shapes, *, initial=None):
                    # The products issued it: the tile's accumulators (its running sums), done.
                    del step, initial
                    if tuple(shapes) != accumulators:
                        raise ValueError(f"a tile walks {shapes}, its launch stated {accumulators}")
                    awaited.append(self._awaited(tensor, held, running, done_turns, steps, summed, windows))
                    return start, awaited[-1][0]

                finish(index, tile, issue(index, tile, persistent.PersistentWalk(walk, whole=False),
                                          active=True), store, active=True)
                (_, turn), = awaited
                if turn is not None:
                    tensor.release(turn)
                else:
                    plgpu.wait_load_tmem()

            # One conditional of its two tiles, so a count takes the costlier tile once (row 16687).
            lax.cond(active, walked, lambda: finish(index, tile, issue(index, tile, persistent.unwalked(self),
                                                                        active=False), store, active=False))

        return visit

    def _issued(self, opened: dict, issue: Callable, tensor: "Tensor", held: Callable, running: tuple, *,
                summed: int, interpret: bool, unrolled: bool) -> Callable:
        """`persist`'s product warp's visit of a tile (`persistent.tiled`'s): each active tile's windows (its
        steps, where not `summed`) into a turn's accumulators once the window `turns` back has been read out
        of them, each window then a commit the epilogue waits on."""
        def products(counter, scheduled: persistent.Scheduled, done_turns):
            active, steps, tile = scheduled.active, scheduled.steps, scheduled.tile
            # Each ring at the tile (a ragged scale ring's slots from its first step, `rings.Ring.on_tile`).
            here = {name: ring.on_tile(counter, scheduled.spanned, steps) for name, ring in opened.items()}

            @pl.when(active)
            def _():
                # A tile not summed takes one turn, freed and held before its walk is issued.
                turn = None if summed else tensor.turn(done_turns)
                if turn is not None:
                    tensor.freed(turn)

                def walked(segments, start, shapes, accumulators: tuple):
                    return self.walk(here, persistent.at_counter(segments, counter), start, shapes,
                                     interpret, initial=accumulators, unrolled=unrolled)

                def walk(step, start, shapes, *, initial=None):
                    if initial is not None:
                        raise NotImplementedError(f"{self._HOME}; a walk starts it from no value")
                    segments = persistent.segmented(step, steps)
                    if turn is not None:
                        return walked(segments, start, shapes, held(turn))
                    if len(segments) != 1:
                        raise NotImplementedError("an exactly summed tile's windows walk its one step")
                    step = segments[0][0]

                    def window(index, carry):
                        each = tensor.turn(done_turns + index)
                        tensor.freed(each)
                        lo = index * summed
                        carry, _ = walked(((step, lo, jnp.minimum(lo + summed, steps)),), carry, shapes,
                                          held(each))
                        tensor.issued(each)
                        return carry

                    return lax.fori_loop(0, (steps + summed - 1) // summed, window, start), running

                # A pair's leader issues each product over both CTAs, its commit arriving at both; each CTA's
                # product warp waits for its own turn's read, so both keep the read barrier's phases.
                @pl.when(self.topology.leads())
                def _():
                    issue(0, tile, persistent.PersistentWalk(walk, whole=False, finishing=False), active=True)
                    if turn is not None:
                        tensor.issued(turn)

        return products

    def _awaited(self, tensor: "Tensor", held: Callable, running: tuple, done_turns, steps,
                 summed: int, scaled: Callable | None = None) -> tuple:
        """`persist`'s epilogue's wait for a tile's products: its turn's accumulators once their commit
        arrives, and the turn the epilogue gives back once it has read them; exactly summed (`summed`), each
        window's partials promoted into the running sums as its commit arrives (scaled first by
        `scaled(window)`'s scaling where given), each window's turn given back then, the running sums the
        tile's accumulators and no turn left to give back."""
        if not summed:
            turn = tensor.turn(done_turns)
            tensor.ready(turn)
            return held(turn), turn

        def window(at, carry):
            turn = tensor.turn(done_turns + at)
            tensor.ready(turn)
            self._promoted(held(turn), running, at == 0, None if scaled is None else scaled(at))
            tensor.release(turn)
            return carry

        lax.fori_loop(0, (steps + summed - 1) // summed, window, None)
        return running, None

    def _promoted(self, partials: tuple, totals: tuple, first, scale: Callable | None = None) -> None:
        """A window's `partials` added into the tile's running sums `totals` in tensor memory by an IEEE add
        (the first window's, where `first`, the running sums as they are), a chunk at a time, each scaled
        first by `scale(start, columns, partial)` where given, every load done and every store visible once
        it returns (`persist`'s `summed`)."""
        for partial, total in zip(partials, totals, strict=True):
            for start, span in stores.column_spans(total.shape[1], self.chunk_columns(total.shape[1])):
                part = plgpu.async_load_tmem(column_span(partial.ref, start, span), layout=STORED)
                part = part if scale is None else scale(start, span, part)
                into = column_span(total.ref, start, span)
                # The first window's partial is the sum; a later one's adds onto it (a branch: a scalar
                # selects no tile in warpgroup semantics, and the sum's columns hold nothing before it).
                pl.when(first)(lambda into=into, part=part: plgpu.async_store_tmem(into, part))
                pl.when(~first)(lambda into=into, part=part: plgpu.async_store_tmem(
                    into, plgpu.async_load_tmem(into, layout=STORED) + part))
        plgpu.commit_tmem()
        plgpu.wait_load_tmem()

class Tcgen05PairRings(Tcgen05Rings):
    """tcgen05's bundle over a pair of CTAs (`PAIRED`, CUTLASS's 2-SM UMMA): each step's blocks the pair's,
    each CTA loading its half (`PairedRing`); the leader's product warp issuing each product over both CTAs'
    rows into both's tensor memory, allocated together; each CTA's epilogue reading its own rows, a turn freed
    once both have (`Accumulators`' cluster read barrier). Its tile is twice a CTA's rows and twice its right
    operand's columns: a CTA stages half of the product's columns of the right operand (`widest_product`, a
    CTA's block of them) and holds all of them for its own rows in tensor memory, as the product it shares
    writes them. A block-scaled product's scales (`PairedScaleRing`): the rows' split as its rows are, the
    matrix's the pair's columns' in each CTA, both copied to tensor memory by the leader: at 128 columns a
    CTA two accumulator turns of the pair's 256 fill tensor memory before any scale ring. The planner
    weighs a single turn and narrower staged widths where the issuer can load them. A product's gathered
    rows each CTA's own (`gathered.Committed`'s `topology`: its load
    warps' gathers partitioned over the pair); a kernel gradient's gathered steps, a step's rows each CTA's
    columns of, none (`mosaic_gpu.pair_refuses`)."""

    name = "tcgen05.pair"
    topology = PAIRED
    cluster = PAIRED.ctas
    pairs_product = True
    widest_product = PRODUCT_COLUMNS // PAIRED.ctas
    # A step's block is its CTAs' halves, each copied whole (`PairedRing`): an operand's parts stream apart.
    copies_in_pieces = False


@functools.cache
def _reading(family: Tcgen05Rings, columns: int) -> Tcgen05Rings:
    return dataclasses.replace(family, read_span=columns)


@functools.cache
def _turned(family: Tcgen05Rings, turns: int) -> Tcgen05Rings:
    """`family` taking `turns` accumulator turns (`Tcgen05Rings.turned`): one copy a family and count."""
    return dataclasses.replace(family, turns=turns, untuned=family)


@functools.cache
def _spanned(family: Tcgen05Rings, spans: mosaic.ScaleSpans) -> Tcgen05Rings:
    """`family` holding `spans` steps a slot of each scale ring (`Tcgen05Rings.spanned`): one copy a family
    and layout."""
    return dataclasses.replace(family, scale_spans=spans)


def halves_swizzle(dtype, *extents: int) -> int:
    """The swizzle, in bytes, a 64-row tcgen05 product's right operand of `extents` in `dtype` is
    staged at (`Issuer.right_swizzle`): its N columns split between two lane groups, each reading whole
    tiles of it (Mosaic GPU: "the M or N MMA instruction size was chosen to be 96, which is not a multiple of
    the tiling of the non-contracting dimension 64" at 192 columns, jsf-trace100b), so 64 bf16 columns stage
    at 64 bytes, each half one 32-column tile."""
    return swizzling.swizzle_for(dtype, *(extent // 2 for extent in extents))


@dataclasses.dataclass(frozen=True)
class Tcgen05Rings64(mosaic_sm90.WgmmaLayout, Tcgen05Rings):
    """tcgen05's bundle at 64 rows a CTA (one CTA's M=64 product): the 128-row bundle's rings, persist,
    schedule and stores, its accumulators in half-lane tensor memory (`Accumulators.half_lane`: each its own
    allocation, one turn, a tile read out before the next tile's products issue) read out whole in the WGMMA
    layout (`_read`'s, as `Tcgen05Chunks`' 64-row tiles are), its epilogue that layout's (`WgmmaLayout`). A
    decode step's skinny groups issue half a 128-row tile's products for the rows they hold (row 17329). No
    pair, exact sums, balanced tail or block scales: each reads its tile's columns in parts."""

    name = "tcgen05.64"
    rows = 64
    role_rows = 64
    accumulator_rows = 64
    # One product a tile, at most tcgen05's widest one CTA issues (`PRODUCT_COLUMNS`): Mosaic lowers none
    # wider but 512 (a B200's 64 x 384 tile did not lower), whose tile read out whole into its warpgroup's
    # registers (`read`) is 256 fp32 registers a thread, past 255.
    widest_product = PRODUCT_COLUMNS
    turns: int = 1
    # Each half-lane accumulator's own tensor-memory address and its read's phase, as one CTA's 64-row
    # chunks hold theirs (`Tcgen05ChunksIssuer.product_control`): a B200's 64-token MoE gate and up at
    # 64 x 64, two programs, priced 128 of 128 registers without them and spilled 8 bytes.
    product_control = 8
    fixes_up = False
    fixes_up_in_tensor_memory = False
    takes_exact_sums = False
    native_reads = False
    block_formats = ()

    def turned(self, turns: int) -> "Tcgen05Rings | None":
        # One turn: its half-lane accumulators are allocated apart, none a slice a turn indexes.
        return self if turns == 1 else None

    def holds_columns(self, columns: int) -> bool:
        # Its whole tile one product (`widest_product`), however a pin or a stored pick states it.
        return columns <= PRODUCT_COLUMNS

    def right_swizzle(self, dtype, columns: int) -> int:
        # One CTA's M=64 product, as `Tcgen05Chunks`' 64-row tiles: its matrix's halves whole tiles.
        return halves_swizzle(dtype, columns)

    def stream_swizzle(self, shape: tuple, dtype, stated: int | None) -> int | None:
        # The shared tile may be read transposed. Both 96-column halves of
        # a 192-wide bf16 operand need whole 32-column swizzle units.
        if len(shape) != 2 or shape == SCALE_TILE:
            return stated
        swizzle = halves_swizzle(dtype, *shape)
        return swizzle if stated is None else min(stated, swizzle)

    def chunk_columns(self, columns: int) -> int:
        # A half-lane tile is read whole: no slice of its columns addresses tensor memory.
        return columns

    def shared_chunk(self, columns: int, held: int) -> int:
        # Its least read-out its whole tile, however many tiles a hook holds beside it: no narrower staging
        # is offered (`pricing.hook_stagings`) or read (`pricing.read_out_columns`), so its side tiles are
        # staged as wide as each chunk it reads (`allocations.side_columns`). Read out 32 columns at a time, a
        # B300's combined pullback staged its sides 32 wide beside its 64-column read.
        del held
        return self.chunk_columns(columns)

    def chunks(self, accumulators: tuple, columns: int | None = None) -> Iterator[tuple[int, tuple]]:
        # Each accumulator read whole, one chunk (`chunk_columns`), whatever narrower piece is asked.
        del columns
        yield 0, tuple(self.read(acc) for acc in accumulators)

    def read(self, acc: Accumulator, *, first: int | jax.Array = 0, columns: int | None = None,
             pending: int = 0, layout: plgpu_core.SomeLayout | None = None) -> jax.Array:
        # The whole tile out of half-lane tensor memory in the WGMMA layout, its load in flight until
        # `wait_load_tmem` (`Tensor.release`); zeros for a tile that multiplies nothing.
        del pending, layout
        rows, width = acc.shape
        if columns is None:
            assert isinstance(first, int), "a read from a traced column states its columns"
            columns = width - first
        count = columns
        if acc.ref is None:
            return self.zeros((rows, count))
        if (first, count) != (0, width):
            raise ValueError(f"a half-lane {acc.shape} accumulator is read whole, not {count} columns from "
                             f"{first}")
        return _read(acc.ref, awaited=False)

    def write(self, acc: Accumulator, value: jax.Array, *, first: int = 0) -> None:
        raise NotImplementedError(f"{self.name} writes no tensor memory: its fix-ups and sums are refused")


RINGS = Tcgen05Rings()
"""The tcgen05 bundle (`bundles.of` on sm100 and sm103)."""

RINGS_64 = Tcgen05Rings64()
"""The tcgen05 bundle at 64 rows a CTA: a launch's config names it ('tcgen05.64', `bundles`)."""

PAIR = Tcgen05PairRings()
"""The tcgen05 bundle over a pair of CTAs: a launch's config names it ('tcgen05.pair', `bundles`)."""


def _published(ring: rings.Ring, masked) -> CommittedRing:
    """`ring` as the product warp reads it where a role rewrites its slots (`Tcgen05Rings.persist`'s
    `prepared`): each slot awaited at `masked`, the rewrite's publish barrier, in its loads' place, and
    released by the products' commit; a gathered ring's (its loads' barriers its own mbarriers,
    `gathered.Committed`) a committed ring of its slots and release barrier."""
    if isinstance(ring, CommittedRing):
        return dataclasses.replace(ring, full=masked)
    return CommittedRing(smem=ring.smem, full=masked, consumed=ring.consumed)


class Tcgen05ChunksIssuer(mosaic_sm90.WgmmaLayout, mosaic.Issuer[Accumulator | jax.Array]):
    """tcgen05's issuer for 64-row tiles a consumer holds in registers (the recurrence's chunks, row 4747):
    each product into a scoped 64-row fp32 accumulator in tensor memory (one CTA's M=64 MMA, the half-lane
    layout `tcgen05.tmem_half_lane_layout`), its left operand from shared memory or, written there first,
    from tensor memory (the TS form, `products`' `Accumulator`), its right from shared memory; awaited by a
    tensor-core barrier its commit arrives at, then read into registers in the WGMMA layout, which a
    half-lane tile loads natively (`WgmmaLayout`). Its walks carry their sums in registers, as wgmma's
    consumers do: no accumulator outlives its product's read. Mosaic GPU's interpreter models tensor memory
    and tcgen05's products, so interpreted it runs the same."""

    name = "tcgen05.chunks"
    # fp32 operands read as .kind::tf32 where K-major (the fork's tcgen05-tf32, jax 0.12.0.1.post90): an fp32
    # product took two bf16 parts before it, 11% of a B200's Kimi Linear intra walk and twice its products'
    # commits (an emulated B200's line map at 37ef70629d7). JAX 0.12.2.post8's Mosaic refuses a transposed one
    # ('MMA with f32 inputs only supports K-fastest operands, but B is N-fastest': the hybrid step compiled
    # ahead for a B200), so a product of a transposed fp32 operand takes bf16 parts again.
    takes_tf32 = True
    fp8_formats = (jnp.dtype(jnp.float8_e4m3fn), jnp.dtype(jnp.float8_e5m2))
    takes_register_left = False
    # A B200's training forward on three consumers at 64 x 64, width 64, priced 158 of 160 registers with
    # its products read back twice and spilled 20 bytes (et-h1gate3): its products' addresses and phase.
    product_control = 8
    rows = 64
    role_rows = 64
    widest_product = 256
    operands_in_registers = False
    products_overlap = False  # each product is awaited where its value is read (`summed`)

    def narrowest_columns(self, dtype) -> int:
        # A 64-row product splits its N columns between two lane groups, each a whole tile of 16 (Mosaic
        # GPU: "the M or N MMA instruction size was chosen to be 24, which is not a multiple of the tiling of
        # the non-contracting dimension 16" at 48 columns, and a 16-column one's swizzle past its half's 8,
        # jsf-gate100b): a staged block's columns step in 32.
        return max(2 * 16, super().narrowest_columns(dtype))

    def takes_right(self, rows: int, columns: int) -> bool:
        # A right operand of fewer than `PADDED` columns is padded in the building role's tile of a 64-row
        # product's depth (`_padded`): a deeper one's is not (a 128-key tile's values at a 16-column block:
        # the B200 4B step's forward, a spill refused onto it, raised as it lowered).
        return columns >= PADDED or rows == self.rows

    def right_swizzle(self, dtype, columns: int) -> int:
        return halves_swizzle(dtype, columns)

    def product_scratch(self, consumers: int, widths: tuple[int, ...], lefts: tuple = (),
                        ahead: tuple[int, ...] = (), sums: tuple[int, ...] = (),
                        together: tuple[int, ...] = (),
                        tmem_limit: int | None = None) -> dict:
        # A role's accumulator of each product width: a half-lane tile's columns split between its two lane
        # groups, so a narrower product's is no column slice of a wider one's (Mosaic GPU's layout inference
        # refused one, jsf-tmem4). A 16-column product is issued 32 wide, its right operand padded
        # (`_padded`), its sum's first columns read (`summed`). A role's shared tile of each register left
        # operand's depth and dtype in `lefts` (`register_products` stages one there).
        # A product of each width in `ahead` two accumulators a role, the one a step's read and the next
        # step's issued, each its barrier (`issued_ahead`, `taken`). A walk's sums, each of `sums` an
        # accumulator a role in their order, held across the walk (`accumulated`), where every one is at
        # least an accumulator's least width (`keeps_sums`): one plan for them all, else each carried in
        # registers, a fresh accumulator its products'. The groups a role sums together (`summed_together`),
        # each of `together` at least `PADDED` wide an accumulator a role, a width's groups its accumulators
        # of that width in turn; a narrower group is summed in turn, in its width's one accumulator.
        # The padded tile only where a product is narrower than `PADDED` (a forward at width 256 over 64-key
        # tiles takes none: 8 KB its two consumers' training program needs for its split sums' stage).
        # Kept sums a correction warpgroup rescales (`corrects`, at the tensor memory all of it holds) take
        # its hand-off of each step's factors, a row of the sums' each (`factors`).
        narrow = min((*widths, *ahead, *sums, *together), default=PADDED) < PADDED
        kept = all(self.keeps_sums(width) for width in sums)
        alone = tuple(width for width in together if width < PADDED)
        widths = tuple(sorted({max(width, PADDED) for width in (*widths, *alone, *(() if kept else sums))}))
        ahead = tuple(sorted({max(width, PADDED) for width in ahead}))
        later = {"ahead": {width: tuple(tuple(accumulator_columns(self.rows, width) for _ in range(2))
                                        for _ in range(consumers)) for width in ahead},
                 "ahead_done": plgpu.Barrier(num_barriers=2 * consumers, orders_tensor_core=True)}
        held = tuple(tuple(accumulator_columns(self.rows, width) for _ in range(consumers))
                     for width in (sums if kept else ()))
        # A walk's kept sums take a barrier of a role's own for its step's settle (`settled`).
        settles = {"settles": plgpu.Barrier(num_barriers=consumers, orders_tensor_core=True)}
        concurrent = collections.Counter(width for width in together if width >= PADDED)
        grouped = {width: tuple(tuple(accumulator_columns(self.rows, width) for _ in range(count))
                                for _ in range(consumers))
                   for width, count in concurrent.items()}
        tmem = {width: tuple(accumulator_columns(self.rows, width) for _ in range(consumers))
                for width in widths}
        factors = {}
        if held and self.rescales_kept:
            columns = resources.tensor_memory_columns((tmem, later["ahead"] if ahead else {}, held, grouped))
            limit = (tmem_limit if tmem_limit is not None else generation.gpu_target().tmem_columns) or 0
            if self.corrects(consumers, columns, limit):
                factors = {"factors": corrections.factors(self.rows * len(held)).scratch()}
        return {**(later if ahead else {}), **({"sums": held, **settles} if held else {}),
                **({"together": grouped} if grouped else {}), **factors, "tmem": tmem,
                "padded": tuple(plgpu.SMEM((self.rows, PADDED), jnp.bfloat16,
                                           transforms=swizzling.swizzle_transforms(jnp.bfloat16, PADDED))
                                for _ in range(consumers if narrow else 0)),
                "lefts": {_left_key(depth, dtype): tuple(
                    plgpu.SMEM((self.rows, depth), dtype,
                               transforms=swizzling.swizzle_transforms(
                                   dtype, swizzling.swizzle_for(dtype, depth)))
                    for _ in range(consumers)) for depth, dtype in dict.fromkeys(lefts)},
                "done": plgpu.Barrier(num_barriers=consumers, orders_tensor_core=True)}

    def product_addresses(self, products: tuple | None) -> int:
        # Its accumulators' tensor memory keeps its address in a word: every launch's compile was those 4
        # bytes past its plan (the sm100 gate, jsf-g100fix).
        return 0 if products is None else resources.TMEM_ADDRESS_BYTES

    def product_shared(self, scratch) -> tuple:
        # Its accumulators are tensor memory: its padded right operands, its staged left operands and its
        # barriers are shared memory, as `product_scratch` allocates them.
        return (*scratch["padded"], *(tile for tiles in scratch["lefts"].values() for tile in tiles),
                scratch["done"], *(scratch[name] for name in ("ahead_done", "settles") if name in scratch),
                *scratch.get("factors", ()))

    issues_ahead = True

    def product_columns(self, products: tuple | None) -> int:
        if products is None:
            return 0
        scratch = self.product_scratch(*products)
        held = (scratch["tmem"], scratch.get("ahead", {}), scratch.get("sums", ()),
                scratch.get("together", {}))
        return resources.tensor_memory_columns(held)

    def _planned(self, name: str, width: int):
        """The building role's allocations of the `name` plan `width` columns wide (`PADDED` at least) in its
        program's product scratch (`product_scratch`'s `tmem`, `ahead`), refused where it plans none."""
        width = max(width, PADDED)
        if width not in (plan := self._scoped().get(name, {})):
            raise ValueError(f"{self.name} has no {width}-column {name} accumulator in its program's product "
                             f"scratch (`product_scratch`'s `{name}`)")
        return plan[width][mosaic.ROLE.get()]

    def _ahead(self, width: int, buffer):
        """The building role's two accumulators `width` columns wide (`PADDED` at least) of a product it
        issues ahead of its read, and accumulator `buffer`'s barrier (`product_scratch`'s `ahead`)."""
        tmems = tuple(_addressed_here(tmem, axis=1) for tmem in self._planned("ahead", width))
        return tmems, self._scoped()["ahead_done"].at[2 * mosaic.ROLE.get() + buffer]

    def issued_ahead(self, lhs, rhs, shape: tuple[int, int], buffer) -> None:
        # Committed to the accumulator's own barrier, a product pending behind the commit (the commit of row
        # 5671's wedge had none); the role's barrier of its awaited products (`done`) is not this one's.
        tmems, done = self._ahead(shape[1], buffer)

        def issue(tmem) -> None:
            self._issued(Accumulator(tmem, (shape[0], max(shape[1], PADDED)), accumulate=False), lhs, rhs)

        for index, tmem in enumerate(tmems):
            pl.when(buffer == index)(functools.partial(issue, tmem))
        plgpu.tcgen05_commit_arrive(done)

    def taken(self, shape: tuple[int, int], buffer, *, pending: int, first) -> jax.Array:
        # Awaited by its own barrier, whatever is in flight after it (`pending`, `first`).
        del pending, first
        tmems, done = self._ahead(shape[1], buffer)
        plgpu.barrier_wait(done)
        # Every warp past the wait before the next product ahead commits to it (`_waited`).
        mosaic.synced(bool(launches.interpreting()))
        found = lax.switch(buffer, [functools.partial(_read, tmem) for tmem in tmems])
        return found if shape[1] >= PADDED else found[:, :shape[1]]

    def products_in(self, refs):
        return _records.scoped(_PRODUCTS, refs)

    def _scoped(self) -> dict:
        """The program's product scratch (`product_scratch`'s, scoped, `products_in`)."""
        found = _PRODUCTS.get()
        if found is None:
            raise ValueError(f"{self.name}'s products take their program's product scratch (`products_in`)")
        return found

    def _scratch(self, width: int):
        """The building role's accumulator `width` columns wide (`PADDED` at least) and its barrier
        (`product_scratch`'s)."""
        return _addressed_here(self._planned("tmem", width), axis=1), self._done()

    def _done(self):
        """The building role's barrier of its awaited products (`product_scratch`'s `done`)."""
        return self._scoped()["done"].at[mosaic.ROLE.get()]

    def summed(self, shape: tuple[int, int], issue) -> jax.Array:
        return self._summed(shape, issue)

    def summed_together(self, shapes: tuple[tuple[int, int], ...], issues: tuple, *, apart: bool = False,
                        then: tuple[Callable | None, ...] | None = None) -> tuple[Callable, ...]:
        """Wide groups each own an accumulator. Narrow groups share one padded tile and
        run at their read. Only a group staging fresh operands requires its own wait."""
        readers = list(super().summed_together(shapes, issues, then=then))
        role = mosaic.ROLE.get()
        taken: collections.Counter = collections.Counter()
        for i, (rows, width) in enumerate(shapes):
            if width < PADDED:
                continue
            held = self._scoped().get("together", {}).get(width, ())
            kept = len(held[role]) if held else 0
            if taken[width] >= kept:
                raise ValueError(f"{self.name} sums {taken[width] + 1} groups {width} columns wide together; "
                                 f"its program's product scratch holds {kept} (`product_scratch`'s together)")
            tmem = _addressed_here(held[role][taken[width]], axis=1)
            taken[width] += 1
            with _records.scoped(_TOGETHER, value=True):
                issues[i](Accumulator(tmem, (rows, width), accumulate=False))
            if apart:
                self._waited(self._done())
            readers[i] = issuer.then_read(functools.partial(_read, tmem), None if then is None else then[i])
        if taken and not apart:
            self._waited(self._done())
        return tuple(readers)

    def keeps_sums(self, width: int) -> bool:
        # A sum at least an accumulator's least width: a narrower one's columns are no column slice of the
        # padded accumulator's half-lane tile (`product_scratch`), so its initial value has no place there.
        return width >= PADDED

    def corrects(self, consumers: int, tmem_columns: int, tmem_limit: int) -> bool:
        # A walk's kept sums (`keeps_sums`) rescaled in place by the correction warpgroup where its family
        # takes their rescales (`rescales_kept`: the recurrence's states walk, its decay a step's factor,
        # `CHUNKS_RESCALED`) at no cost to its launch's residency (`corrections.takes_correction`).
        return corrections.takes_correction(self, consumers, tmem_columns, tmem_limit)

    def write(self, acc: Accumulator, value: jax.Array, *, first: int = 0) -> None:
        """`value` into the tile's columns from `first` in tensor memory, from the WGMMA layout it was read
        in: the whole half-lane tile stored, read first where `value` is part of it (its columns are no
        column slice of the tile's tensor memory, `keeps_sums`), the rest of it as it lies. Awaits any
        in-flight load of this thread before overwriting tensor memory."""
        tmem = _tensor_memory(acc)
        if first or value.shape[-1] != acc.shape[1]:
            value = _spliced(_read(tmem), value, first)
        plgpu.wait_load_tmem()
        plgpu.async_store_tmem(tmem, value.astype(jnp.dtype(acc.dtype)))

    def update(self, acc: Accumulator, fn: Callable[[jax.Array], jax.Array], *, first: int = 0,
               columns: int | None = None) -> None:
        """The tile's columns from `first` rewritten in place by `fn` (`corrections.rescaled`'s rescale of a
        walk's kept sums by a step's factor), the whole tile read once its products are done, stored back
        with those columns replaced and committed before a later product adds onto it (`_updated`), once
        however many columns `fn` takes."""
        count = acc.shape[1] - first if columns is None else columns
        self._updated(acc, lambda whole: _spliced(whole, fn(*_columns(whole, first, first + count)), first),
                      interpret=False)

    def read(self, acc: Accumulator | jax.Array, *, first: int | jax.Array = 0, columns: int | None = None,
             pending: int = 0) -> jax.Array:
        # Sums kept in tensor memory read once their products are done (`_awaited`).
        if not isinstance(acc, Accumulator):
            return super().read(acc, first=first, columns=columns, pending=pending)
        value = _read(_tensor_memory(self._awaited(acc)))
        return value[:, first:first + (value.shape[1] - first if columns is None else columns)]

    def accumulated[C](self, segments, start: C, shapes: tuple, interpret: bool, initial: tuple | None = None
                       ) -> tuple[C, tuple]:
        # A walk's sums the program keeps in tensor memory (`product_scratch`'s `sums`) stay there across it,
        # its `initial` values (zeros where None) written there first, each step's products added onto them in
        # place and every step's products awaited at its end (`RingFamily.walk`'s `settled`, no product in
        # flight past its step), so a step takes them done; read once, after the walk. Elsewhere the walk
        # carries them in registers, each product read back onto them (`summed`).
        held = () if _PRODUCTS.get() is None else self._scoped().get("sums", ())
        # The program's sums, one accumulator each in their order (`product_scratch`'s plan), where the walk's
        # are they; else every one carried in registers.
        if not shapes or tuple(tile[0].shape[1] for tile in held) != tuple(columns for _, columns in shapes):
            return super().accumulated(segments, start, shapes, interpret, initial)
        accumulators = self.held_sums()
        initial = (None,) * len(shapes) if initial is None else initial
        for acc, value in zip(accumulators, initial, strict=True):
            plgpu.async_store_tmem(_tensor_memory(acc), self.zeros(acc.shape) if value is None else value)
        plgpu.commit_tmem()
        carry = rings.looped(segments, start, accumulators)
        return carry, tuple(_read(_tensor_memory(acc)) for acc in accumulators)

    def held_sums(self, role: int | None = None) -> tuple[Accumulator, ...]:
        """A role's walk sums kept in tensor memory (`product_scratch`'s `sums`, `accumulated`'s), the
        building role's where None, each a whole accumulator whose products are done at each step's end (the
        walk's settle): a consumer's sums as the correction warpgroup addresses them."""
        role = mosaic.ROLE.get() if role is None else role
        return tuple(Accumulator(_addressed_here(tiles[role], axis=1), (self.rows, tiles[role].shape[1]),
                                 accumulate=True, awaited=True) for tiles in self._scoped().get("sums", ()))

    def factors(self) -> handoffs.AsyncRef:
        """The correction warpgroup's hand-off of each step's factors (`product_scratch`'s `factors`, where
        its launch `corrects`): a row of the kept sums' each, the sums' rows in their order."""
        scoped = self._scoped()
        return corrections.factors(self.rows * len(scoped["sums"])).opened(*scoped["factors"])

    def _awaited(self, acc: Accumulator) -> Accumulator:
        """`acc` with every product issued into it done: committed and awaited, but where it is already
        (`awaited`), whose commit would have nothing pending behind the wait that took it (row 5671)."""
        if not acc.awaited:
            self._waited(self._done())
        return dataclasses.replace(acc, awaited=True)

    @staticmethod
    def _waited(done) -> None:
        """The building role's products committed to its barrier `done` and awaited: every wait on it is
        this one, refused while groups are issued together (`summed_together`), whose one wait follows them
        all; a group's own wait would leave that one behind nothing pending (row 5671)."""
        if _TOGETHER.get():
            raise ValueError("a group summed together awaits none of its own products (a register left "
                             "operand's, a value added into it, a sum read or settled): one wait for all")
        plgpu.tcgen05_commit_arrive(done)
        plgpu.barrier_wait(done)
        # Every warp past the wait before any commits to the barrier again: a warp lagging at this phase
        # would meet the next one completed too and wait forever (row 5671's wedge, row 5753's check).
        mosaic.synced(bool(launches.interpreting()))

    def _summed(self, shape: tuple[int, int], issue, carried: jax.Array | None = None) -> jax.Array:
        """`summed`'s products issued into the building role's fresh accumulator and read, onto the sum a walk
        `carried` in registers where given. Committed and awaited first, but where `issue` awaited its own
        (the accumulator it returns `awaited`): a commit with nothing pending right behind the role's wait
        completed its barrier's next phase before a lagging warp of the role had polled the last; the warp
        read that phase as the last again and waited for a third, which its role never committed (row 5671:
        a B200's forward wedged within 800 back-to-back calls). A carried sum at least `PADDED` wide is
        written into the accumulator first and the products accumulate onto it (the tensor core's `D = A·B +
        D`, a warpgroup MMA's own order), so the read holds one sum, not the carried one beside the
        products': both, with no wait before the read that ptxas schedules no load across, took a
        3-consumer forward at its deepest ring to 158 of its 160 registers and spilled its role index (12
        bytes, et-ringspill3)."""
        tmem, done = self._scratch(shape[1])
        onto = carried is not None and shape[1] >= PADDED
        if onto:
            plgpu.async_store_tmem(tmem, carried)
            plgpu.commit_tmem()
        issued = issue(Accumulator(tmem, (shape[0], max(shape[1], PADDED)), accumulate=onto))
        if not (isinstance(issued, Accumulator) and issued.awaited):
            self._waited(done)
        found = _read(tmem)
        found = found if shape[1] >= PADDED else found[:, :shape[1]]
        return found if carried is None or onto else carried + found

    def products(self, acc: Accumulator | jax.Array, lhs, rhs, *, accumulate: bool = True, support=None
                 ) -> Accumulator | jax.Array:
        mosaic.whole_products(self, support)
        if not isinstance(acc, Accumulator):
            # A sum the walk carries in registers: the product in a fresh accumulator, added to it.
            return self._summed((acc.shape[0], acc.shape[1]), lambda fresh: self.products(fresh, lhs, rhs),
                                carried=acc)
        return self._issued(acc, lhs, rhs, accumulate=accumulate)

    def _issued(self, acc: Accumulator, lhs, rhs, *, accumulate: bool = True) -> Accumulator:
        """`lhs @ rhs` issued into tensor memory's `acc` (`products`), not yet awaited."""
        issuer.issuing()
        left = _tensor_memory(lhs) if isinstance(lhs, Accumulator) else lhs
        if rhs.shape[1] < PADDED:
            rhs = self._padded(rhs)
        plgpu.tcgen05_mma(_tensor_memory(acc), left, rhs, accumulate=acc.accumulate if accumulate else False)
        return dataclasses.replace(acc, accumulate=True, awaited=False)

    def _padded(self, rhs):
        """A right operand of fewer than `PADDED` columns in the building role's padded tile, zeros past
        its columns: a 64-row product splits its columns between two lane groups, and 16's halves of 8 are
        whole tiles of no shared-memory tiling a transposed operand takes (Mosaic GPU's layout inference
        refused Kimi delta attention's 16-wide sub-chunk pairs on a B200; row 4747's debugging at
        0e5d3aa9df8: padded, they lower)."""
        rows, columns = rhs.shape
        if not self.takes_right(rows, columns):
            raise ValueError(f"{self.name} pads a {self.rows}-row right operand, not {rows} rows")
        padded = self._scoped()["padded"][mosaic.ROLE.get()]
        padded[...] = jnp.zeros((rows, PADDED), padded.dtype)
        plgpu.store(padded.at[:, :columns], plgpu.load(rhs, layout=plgpu.Layout.WGMMA, optimized=False),
                    optimized=False)
        plgpu.commit_smem()
        return padded

    def register_products(self, acc: Accumulator | jax.Array, parts, rhs) -> Accumulator | jax.Array:
        # A 64-row product takes no left operand from tensor memory (tcgen05.py: M=128 alone) nor registers:
        # each part is staged into the building role's shared tile of its depth and dtype
        # (`product_scratch`'s lefts), made visible to the tensor core's proxy, multiplied from there, and
        # its product's commit awaited before the next part, or the caller, may write the tile again (the
        # tensor core reads it as it runs). A sum the walk carries in registers takes the parts' products
        # in a fresh accumulator, added to it (`summed`).
        if not isinstance(acc, Accumulator):
            return self._summed((acc.shape[0], acc.shape[1]), lambda fresh: self.register_products(
                fresh, parts, rhs), carried=acc)
        done = self._done()
        for part in parts:
            tile = self._left(part)
            plgpu.store(tile, part, optimized=False)
            plgpu.commit_smem()
            acc = self._issued(acc, tile, rhs)
            self._waited(done)
            acc = dataclasses.replace(acc, awaited=True)
        return acc

    def _left(self, part: jax.Array):
        """The building role's shared tile for a register left operand like `part` (`register_products`)."""
        rows, depth = part.shape
        tiles = self._scoped()["lefts"].get(_left_key(depth, part.dtype))
        if tiles is None or rows != self.rows:
            raise ValueError(f"{self.name} stages a {self.rows}-row register left operand of its program's "
                             f"product scratch (`product_scratch`'s lefts), not {part.shape} {part.dtype}")
        return _addressed_here(tiles[mosaic.ROLE.get()], axis=0)

    def product_with[T](self, lhs, rhs, shape: tuple[int, int], between: Callable[[], T]
                        ) -> tuple[T, jax.Array]:
        held: list[T] = []

        def issue(acc: Accumulator) -> Accumulator:
            issued = self._issued(acc, lhs, rhs)
            held.append(between())
            return issued
        found = self.summed(shape, issue)
        return held[0], found

    def _updated(self, acc: Accumulator | jax.Array, update: Callable, interpret: bool):
        if not isinstance(acc, Accumulator):
            return update(acc)
        acc = self._awaited(acc)
        memory = _tensor_memory(acc)
        plgpu.async_store_tmem(memory, update(_read(memory)))
        plgpu.commit_tmem()
        return dataclasses.replace(acc, accumulate=True)

    def settled(self, pending: int = 0) -> None:
        # A product reads its shared-memory operands after its issue returns, until its commit arrives (PTX
        # ISA, tcgen05.mma: an operand is not written before then), so a buffer staged again under it (a
        # second value block's right operand, `operands._staged`) is read half overwritten: every product
        # the role issued committed and awaited. tcgen05 commits all or none: `pending` (warpgroup MMA's
        # groups left running) is none here. Outside its program's product scratch no product of it runs.
        # A walk whose sums the role keeps settles on a barrier of its own (`product_scratch`'s `settles`):
        # its step's last wait is its product of the weights' on the role's `done` (`register_products`), and
        # a commit there right behind it, with nothing pending and no warpgroup barrier between, completes
        # the next phase before a lagging warp of the role has polled the last; that warp reads the phase
        # after as the one it awaits, and the role waits on it for good (a 4B forward with its sums kept hung
        # so on a B200's simulated schedule). Each barrier's own commits are a step apart, a warpgroup
        # barrier between (the step's read of its logits).
        del pending
        if _PRODUCTS.get() is None:
            return
        scoped = self._scoped()
        self._waited(scoped["settles"].at[mosaic.ROLE.get()] if "settles" in scoped else self._done())


class Tcgen05Chunks(Tcgen05ChunksIssuer, ring_family.RingFamily):
    """The recurrence's bundle on Blackwell (row 4747): tcgen05's chunks issuer (`Tcgen05ChunksIssuer`) on TMA
    rings fed by a producer warpgroup (`ring_family.RingFamily`), as wgmma's bundle is: the one composition in
    which its products are the family's own, mma.sync's on TMA rings spilling its key-block, fp32 solve and
    scores' gradient launches at every geometry on a B200."""

    consumers = 3

    def streams(self, blocks: dict, stages: int, consumers: int, multicast: tuple[str, ...] = (),
                swizzles: dict[str, int] | None = None, copies: dict[str, int] | None = None,
                gathered: tuple[str, ...] = (), joined: tuple[str, ...] = (),
                depths: dict[str, int] | None = None) -> dict:
        del joined  # a pair a stream (`Family.streams`)
        stages = rings.one_depth(stages, depths)
        # A 64-row product reads a transposed operand as two halves of 32 rows and splits its columns
        # between two lane groups, each whole tiles of its swizzle: at 128 bytes the keys' (64, 8) transposed
        # tiling divides no half (Mosaic GPU's layout inference refused a 27B gated delta net's fp32 forward
        # on a B200; row 4747's debugging at 0e5d3aa9df8: at 64 bytes it lowers and compiles), a 96-column
        # operand's halves of 48 no 32-column tile (`right_swizzle`), a role's share of a stream's columns
        # (the SSD's values two roles read 32 of 64 each) whole tiles of its halves, and a stream read as a
        # transposed right operand (Kimi delta attention's memories, 32 of their rows its columns) whole
        # tiles of its narrower side's halves (the debugging's SSD and KDA cases).
        capped = {name: min((swizzles or {}).get(name, resources.widest_swizzle(dtype, shape[-1])),
                            swizzling.SWIZZLE_BYTES // 2, self.right_swizzle(dtype, shape[-1] // consumers),
                            self.right_swizzle(dtype, min(shape)))
                  for name, (shape, dtype) in blocks.items() if len(shape) == 2}
        return super().streams(blocks, stages, consumers, multicast, {**(swizzles or {}), **capped}, copies,
                               gathered)


PADDED = 32
"""The fewest columns a 64-row tcgen05 product takes (`Tcgen05ChunksIssuer._padded`)."""


def _spliced(whole: jax.Array, value: jax.Array, first: int) -> jax.Array:
    """`whole`, a tile read from tensor memory, its columns from `first` replaced by `value`'s: only the
    columns either side that exist sliced (Mosaic GPU lowers no zero-sized slice of a register array)."""
    end = first + value.shape[-1]
    pieces = [*_columns(whole, 0, first), value.astype(whole.dtype), *_columns(whole, end, whole.shape[1])]
    return pieces[0] if len(pieces) == 1 else jnp.concatenate(pieces, axis=1)


def _columns(tile: jax.Array, first: int, end: int) -> tuple[jax.Array, ...]:
    """`tile`'s columns from `first` to `end`: the tile itself where they are all of it, none where none."""
    if first >= end:
        return ()
    return (tile,) if (first, end) == (0, tile.shape[1]) else (tile[:, first:end],)


def _left_key(depth: int, dtype) -> str:
    """A staged left operand's tile's name in a program's product scratch (`product_scratch`'s lefts)."""
    return f"{depth}:{jnp.dtype(dtype).name}"


def _addressed_here(ref, *, axis: int):
    """`ref` whole, as a view at an offset the compiler cannot see through (`rings.opaque`), so its address
    (a tensor-memory column's, a shared tile's descriptor) is formed where each use reads it, not once when
    the role opens its scratch and held to its last product: a B200's forward at width 256 held its
    accumulators' and staged left tiles' addresses across its producer's register drop and spilled them
    (row 5466: 40 of its 52 bytes, the query index its rows are stored at the rest)."""
    size = ref.shape[axis]
    at = [slice(None)] * len(ref.shape)
    at[axis] = pl.ds(rings.opaque(0) * size, size)
    return ref.at[tuple(at)]

CHUNKS = Tcgen05Chunks()
"""tcgen05's bundle for the recurrence's 64-row chunks."""


class Tcgen05ChunksRescaled(Tcgen05Chunks):
    """tcgen05's chunks whose walk's kept sums take a step's factor in their tensor memory (`rescales_kept`,
    `update`), by a correction warpgroup where its launch's residency leaves it free (`corrects`): the
    recurrence's states walk, its decay a step's factor."""

    name = "tcgen05.chunks.rescaled"
    rescales_kept = True


CHUNKS_RESCALED = Tcgen05ChunksRescaled()
"""tcgen05's chunks for a walk rescaling the sums it keeps (`Tcgen05ChunksRescaled`)."""

_TOGETHER: contextvars.ContextVar[bool] = _cache.outside_pricing(
    contextvars.ContextVar("summed_together", default=False))
"""Whether groups summed together are being issued (`Tcgen05ChunksIssuer.summed_together`): a product that
awaits its own (`register_products`, `summed`) is refused there."""

_PRODUCTS: contextvars.ContextVar[dict | None] = _cache.outside_pricing(
    contextvars.ContextVar("products", default=None))
"""The program's product scratch while it is traced (`Tcgen05ChunksIssuer.products_in`)."""


def _read(tmem, *, awaited: bool = True) -> jax.Array:
    """A 64-row accumulator's value in registers, in the WGMMA layout its half-lane tile loads into, its load
    awaited where `awaited` (a 64-row GEMM tile's left in flight until its turn's release, `Tensor.release`:
    `Tcgen05Rings64.read`)."""
    value = plgpu.async_load_tmem(tmem, layout=plgpu.Layout.WGMMA)
    if awaited:
        plgpu.wait_load_tmem()
    return value


def _tensor_memory(acc: Accumulator) -> Ref:
    """A tile's tensor memory; a tile that multiplies nothing has none to issue into or write."""
    if acc.ref is None:
        raise ValueError("a tile that multiplies nothing holds no tensor memory")
    return acc.ref
