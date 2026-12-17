"""The template toolkit's TPU bundle (`MXU`): the shared mainloops on a TPU's TensorCore, through Pallas TPU.

A TPU core has no warps, warpgroups or registers a kernel budgets: its products are the MXU's, read from VMEM
blocks into fp32 values, and its operand blocks arrive in VMEM by DMA. So its issuer (`MxuIssuer`) multiplies
a step's VMEM blocks into an fp32 value, and its transport (`VmemRings`) holds the accumulators a persistent
launch states in scoped VMEM, each step's products added onto them in place (a walk over others, an exact
sum's or a launch's own, carries its values), streams each step's blocks into a ring of VMEM slots by
asynchronous copies a step ahead (two slots, double buffered, each awaited at its DMA semaphore), stores an
output tile's rows as one whole window of them from VMEM (a tile storing every row of its window as it
stands; another's window read back first and its rows past the tile's own kept: its DMAs start at whole
tiles of the layout, `copies_tiled_rows`), leaves a store's copy out of its landing tile in flight where the
store asks (`VmemRings.stored`'s `wait`), awaited before the tile is written again (`_Landings`), and runs a
persistent launch's tiles round-robin over the launch's programs, one a core. A program is one role: no
producer runs beside it, and nothing is multicast."""

import contextvars
import dataclasses
import functools
import math
from collections.abc import Callable, Sequence
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax
from jax._src.pallas.mosaic import core as tpu_core
from jax._src.state import indexing, types as state_types
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.xla_metadata import set_xla_metadata

from dew._rime.facts import Stated
from dew.nn.kernels import generation, launches, targets
from dew.nn.kernels.templates import (
    axes,
    emission,
    exponentials,
    handoffs,
    issuer,
    mosaic,
    outputs as stated_outputs,
    persistent,
    product,
    refusals,
    resources,
    rings,
    stores,
    swizzling,
)

STAGES = 2
"""The slots a stream's ring holds: a step's blocks arrive while the step before it multiplies (Pallas
TPU's own pipeline's double buffering)."""

VALUES = 2
"""The fp32 values of a tile's shape Mosaic TPU holds in VMEM beside a program's allocations for an
accumulator a walk carries as a loop's value: it and a step's product (`MxuIssuer.value_scratch`'s
`outputs`). One a persistent launch holds in VMEM in place is held once (`value_scratch`'s `held`;
`VmemRings.persist`, `walk`'s `held`), Mosaic TPU fusing each step's add into the MXU's accumulation as the
canonical Pallas TPU matmul's `acc_ref[...] += dot` does, its finish storing it with no tile-sized value
beside it (`persist`'s `store`, `_merged`): on a compile-only v6e and v5e, Qwen3.5-4B's up and down
projections held far less scoped VMEM with their accumulators held than carried, a v6e its buffers exactly,
as the canonical matmul does at the same tile (rows 10152, 14318)."""

COPY_DEPTH = 512
"""The deepest step whose left block a TPU core's matmul lowering holds at most once more (`MxuIssuer.
value_scratch`'s `blocks`): on a compile-only v5e, bisected over its scoped VMEM limit, a dense forward's and
input gradient's tiles held within their statement at steps to this depth and past it at deeper ones, a
4096-wide projection's derived 1024 x 1024 x 1024 tile refused at its statement's limit (row 10152)."""


def _copied(shape: tuple[int, int]) -> tuple[int, int]:
    """A left block's copy as a matmul lowering holds it (`MxuIssuer.value_scratch`'s `blocks`, each its rows
    by the depth they contract, `gemm.allocations.Allocations.copied`): its rows the target's
    `deep_left_copy` of themselves where that depth runs past `COPY_DEPTH`; elsewhere as it lies."""
    rows, depth = shape
    share = generation.gpu_target().deep_left_copy
    return (math.ceil(rows * share), depth) if depth > COPY_DEPTH else shape


_GRID_NAMES: contextvars.ContextVar[tuple[str, ...]] = contextvars.ContextVar("tpu_grid_names", default=())
"""The launch grid's axis names while its entry traces (`VmemRings.kernel`), which `program_index` reads."""


@dataclasses.dataclass(frozen=True)
class Streams:
    """A program's operand streams opened (`VmemRings.opened`): each stream's ring (its `slots`, `(STAGES,
    *block)` in VMEM, and their DMA semaphores, `sems`) and its view `(ref, block_indices)` by name, the
    operand in HBM its steps' blocks come from, block `block_indices(j)` of step `j`."""

    rings: dict
    views: dict

    def copy(self, name: str, step, slot):
        """Step `step`'s block of stream `name` into its ring's `slot`, by an asynchronous copy."""
        ref, block_indices = self.views[name]
        slots = self.rings[name]['slots']
        source = axes.blocked(ref, slots.shape[1:], block_indices(step))
        return pltpu.make_async_copy(source, slots.at[slot], self.rings[name]['sems'].at[slot])


@dataclasses.dataclass(frozen=True)
class Ahead:
    """A persistent tile's walk across its program's tiles (`VmemRings.persist`'s, `walk`'s `ahead`): whether
    the tile before it copied its first step's blocks (`primed`, traced) and into which ring slot (`slot`),
    and `following(slot)`, which copies the program's next tile's first blocks into `slot` where that tile
    walks a step, under this tile's last products, so no tile waits on its first copy but the program's
    first. `state`, the program's SMEM `[primed, slot, taken]` they are read from and the walk marks."""

    primed: jax.Array
    slot: jax.Array
    following: Callable[[jax.Array], None]
    state: Any

    @classmethod
    def read(cls, state, following: Callable[[jax.Array], None]) -> "Ahead":
        """The tile's, read from `state` and given up there: the next tile is primed by this one's walk."""
        ahead = cls(state[0] == 1, state[1], following, state)
        state[0], state[2] = 0, 0
        return ahead

    def took(self) -> None:
        """Its walk took the blocks the tile before it copied."""
        self.state[2] = 1

    def settle(self, opened: Streams) -> None:
        """A primed tile whose walk did not take its copied blocks (its issue walked none of its steps, a
        branch its data decided): their copies awaited, so every copy started is awaited once."""
        @pl.when(self.primed & (self.state[2] == 0))
        def _():
            for name in opened.views:
                opened.copy(name, 0, self.slot).wait()


def _following(family: "VmemRings", streams: dict, schedule: Callable, ahead, tiles: tuple, upcoming,
               total: int, slot) -> None:
    """`Ahead.following`: the program's next tile (`upcoming`, the launch's while before its `total` tiles),
    where it is active and walks a step, its first step's blocks copied into `slot` from where its schedule
    views them, and `ahead` (SMEM `[primed, slot, taken]`) stating them for its walk. Its schedule read at an
    index within the launch's tiles, whether or not the tile is the launch's (the last's next is none)."""
    scheduled = persistent.Scheduled(*schedule(_unravel(jnp.minimum(upcoming, total - 1), tiles)))
    walks = (upcoming < total) & jnp.asarray(scheduled.active, jnp.bool_) & (scheduled.steps > 0)

    @pl.when(walks)
    def _():
        # Its once streams none: a launch with them primes no tile (`persist`).
        opened, _, _ = family.walked_once(streams, scheduled.views, None, {})
        for name in opened.views:
            opened.copy(name, 0, slot).start()
        ahead[0] = 1
        ahead[1] = slot


_IN_FLIGHT: contextvars.ContextVar[bool] = contextvars.ContextVar("tpu_tiles_in_flight", default=False)
"""Whether a persistent launch's whole tiles copy out while its next tiles walk (`_Copies`), while its
tiles trace: a read-back or add into global memory (`VmemRings.added`, `stored`) beside them is refused."""


class _Copies:
    """A persistent launch's whole tiles copied out while the next tile walks (`VmemRings.persist`, where
    every store is a whole tile): each output's two staging slots (`staging`, `[2, rows, ...]`), each slot's
    copy's DMA semaphore (`semaphores`, by output and slot) and, by output, whether each slot's copy is in
    flight and the slot its next store takes (`state`, SMEM `[outputs, 3]`). A store's copy is awaited at the
    next store, after that one's copy starts (`start`): the slot a store takes is never in flight, so its
    tile is written as computed, no wait between them (one there held the tile once more in VMEM, a
    compile-only v5e's scoped VMEM bisected), and each copy runs under the next tile's walk. Every copy in
    flight is awaited before the launch's program ends (`settle`), so each started copy is awaited once."""

    def __init__(self, staging: tuple, semaphores, state, zero: jax.Array):
        self.staging, self.semaphores, self.state, self.zero = staging, semaphores, state, zero
        self.origins: dict[int, object] = {}
        for output in range(len(staging)):
            for column in range(3):
                state[output, column] = 0

    def _copy(self, output: int, slot, into):
        return pltpu.make_async_copy(self.staging[output].at[slot], into, self.semaphores.at[output, slot])

    def start(self, output: int, value: jax.Array, ref, into) -> None:
        """Output `output`'s tile `value` staged in its next slot, which no copy holds, and copied to `into`,
        a window of `ref`: in flight past the store where a wait can name `ref`'s array (`_origin`), the
        store before it then awaited (the other slot's, the next store's); else awaited at once."""
        staged = self.staging[output]
        slot = self.state[output, 2]
        origin = _origin(ref, staged.shape[1:], staged.dtype, self.zero)
        staged[slot] = value.astype(staged.dtype)
        copy = self._copy(output, slot, into)
        copy.start()
        if origin is None:
            copy.wait()
        else:
            self.origins.setdefault(output, origin)
            self.state[output, slot] = 1

        @pl.when(self.state[output, 1 - slot] == 1)
        def _():
            self._copy(output, 1 - slot, into).wait()
            self.state[output, 1 - slot] = 0

        self.state[output, 2] = 1 - slot

    def settle(self) -> None:
        """Every copy in flight awaited (each output's whose wait names its array, the only ones left in
        flight)."""
        for output, origin in self.origins.items():
            for slot in range(2):
                @pl.when(self.state[output, slot] == 1)
                def _(output=output, slot=slot, origin=origin):
                    self._copy(output, slot, origin).wait()
                    self.state[output, slot] = 0


def _origin(ref, shape: tuple[int, ...], dtype, zero: jax.Array):
    """A view of the array `ref` indexes, at its origin, of a staged tile's `shape`: what a wait on a copy
    into any window of it reads (its size), named outside the tile's trace, its leading axes at `zero`, a
    traced index (a constant one made in the kernel's trace is an array the kernel captures, which a launch
    refuses). None where `ref` is not its array indexed (a reshape or a bitcast of it), or the array holds
    no such view."""
    base, transforms = ((ref.ref, ref.transforms) if isinstance(ref, state_types.TransformedRef)
                        else (ref, ()))
    if (any(not isinstance(each, indexing.NDIndexer) for each in transforms)
            or jnp.dtype(base.dtype) != jnp.dtype(dtype) or len(base.shape) < len(shape)
            or any(have < need for have, need in zip(base.shape[-len(shape):], shape, strict=True))):
        return None
    return base.at[(*(zero,) * (len(base.shape) - len(shape)), *(pl.ds(0, size) for size in shape))]


def _refused_in_flight(verb: str) -> None:
    """Refuse a store or add into global memory beside a launch's whole tiles in flight (`_IN_FLIGHT`): one
    into a window a tile's copy writes would race it."""
    if _IN_FLIGHT.get():
        raise NotImplementedError(f"a TPU launch whose whole tiles copy out while its next tiles walk {verb} "
                                  "no other view of global memory")


class _LandingMemory(tpu_core.MemoryRef):
    """A store's landing tile in VMEM (`VmemRings.landing_memory`), which its program scope gives a DMA
    semaphore and an in-flight flag (`_Landings`); every other tile is scoped as it is."""


_LANDINGS: contextvars.ContextVar[tuple["_Landings", ...]] = contextvars.ContextVar("tpu_landings",
                                                                                     default=())
"""The landing tiles of the program scopes whose bodies trace (`VmemRings.program_scoped`), the innermost
last: where a store's tile (`VmemRings.stored`'s `smem`) was allocated, its copies out awaited there."""


class _Landings:
    """A program scope's landing tiles (`_LandingMemory`), each with a DMA semaphore of `semaphores` and an
    SMEM flag of `flags` set while a store's copy out of it is in flight (`VmemRings.stored`'s `wait`
    false). A tile defers its copies where the first store traced into it does (one of the tile whole into
    a view whose array `_origin` names, the view its waits read the size of, `origins`); every store into
    it then awaits the copy in flight before writing it (`landed`), a walk's next chunk's included,
    wherever the walk's own waits trace (a `store_wait` traced ahead of a store before the store names its
    tile), and the scope's end awaits every copy still in flight (`settle`), inside the scope that holds
    the tile, its semaphore and its flag: every copy started is awaited once, on the semaphore it started
    on, and no wait names a copy none started. A tile whose first store waits defers none (`waited`): a
    store traced into it ahead of a deferring one would write it under a copy it awaits none of. A copy
    left in flight orders no later read of the global memory it writes: a walk reads back none it stores
    so (a forked walk's table reads its own slots, stored and awaited, `Family.kept`)."""

    def __init__(self, tiles: list, semaphores, flags):
        self.tiles, self.semaphores, self.flags = tiles, semaphores, flags
        self.slots = {id(tile): slot for slot, tile in enumerate(tiles)}
        for slot in range(len(tiles)):
            flags[slot] = 0
        # A flag just cleared read back: a traced zero the waits' views index by (`_origin`).
        self.zero = flags[0]
        self.origins: dict[int, Any] = {}
        self.waited: set[int] = set()

    def defers(self, slot: int, smem, view, *, wanted: bool) -> bool:
        """Whether a store of `smem`, tile `slot`'s, into `view` leaves its last copy in flight: `wanted`
        (its `wait` false), `smem` the tile whole, the tile not `waited`, and `view`'s array named
        (`_origin`). The first store traced into a tile that does not leaves the tile `waited`."""
        origin = (_origin(view, smem.shape, smem.dtype, self.zero)
                  if wanted and slot not in self.waited and smem is self.tiles[slot] else None)
        if origin is None:
            if slot not in self.origins:
                self.waited.add(slot)
            return False
        self.origins.setdefault(slot, origin)
        return True

    def landed(self, slot: int) -> None:
        """Tile `slot`'s copy in flight, where its tile defers its copies, awaited: one started before."""
        if slot not in self.origins:
            return

        @pl.when(self.flags[slot] == 1)
        def _():
            pltpu.make_async_copy(self.tiles[slot], self.origins[slot], self.semaphores.at[slot]).wait()
            self.flags[slot] = 0

    def started(self, slot: int, view) -> None:
        """Tile `slot` copied into `view`, its copy left in flight (awaited at `landed`)."""
        pltpu.make_async_copy(self.tiles[slot], view, self.semaphores.at[slot]).start()
        self.flags[slot] = 1

    def settle(self) -> None:
        """Every copy in flight out of a tile awaited."""
        for slot in self.origins:
            self.landed(slot)


def _landing(smem) -> tuple[_Landings | None, int]:
    """The program scope whose landing tile `smem` is or views (`_Landings`), the innermost first, and the
    tile's slot there; `(None, 0)` where it is no scope's landing tile (staged as any tile, or a store's own
    scope's)."""
    base = smem
    while isinstance(base, state_types.TransformedRef):
        base = base.ref
    for landings in reversed(_LANDINGS.get()):
        if (slot := landings.slots.get(id(base))) is not None:
            return landings, slot
    return None, 0


@dataclasses.dataclass(frozen=True)
class MxuIssuer(mosaic.Issuer[jax.Array]):
    """A TPU core's issuer and home: products by the MXU from VMEM blocks into an fp32 value, synchronous,
    the value Mosaic TPU's to hold in vregs or VMEM; no register layout, so a row or a column of a tile is
    the tile's own axis."""

    name = "mxu"

    rows = 128  # an MXU's side on a v5e, the least rows a product fills (a v6e's is 256)

    role_rows = 128

    operand_dtypes = (jnp.dtype(jnp.bfloat16),)  # a v5e's MXU multiplies bf16, not fp16

    operands_in_registers = False

    products_overlap = False

    addresses_threads = False  # a core's vector units take whole tiles, no thread of its own

    column_scratch = 0  # its column sums take no scratch

    def fenced[T](self, values: T, interpret: bool) -> T:
        # Natively, Mosaic TPU lowers each operation as written, reassociating no floating-point arithmetic,
        # and refuses a barrier over values (it has no fence for one); interpreted, XLA's.
        return lax.optimization_barrier(values) if interpret else values

    _VALUES = "a TPU core holds no register layout: its values are Mosaic TPU's, in vregs or VMEM"

    @property
    def layout(self):
        raise NotImplementedError(self._VALUES)

    @property
    def row(self):
        raise NotImplementedError(self._VALUES)

    @property
    def column(self):
        raise NotImplementedError(self._VALUES)

    @property
    def lane_columns(self) -> int:
        raise NotImplementedError(self._VALUES)

    def formed(self, value: jax.Array, count: int, interpret: bool) -> tuple[jax.Array, ...]:
        """`product.formed`'s parts as Mosaic TPU lowers them: no register layout an inline form reads."""
        del interpret
        return product.formed(value, count)

    def held_area(self, consumers: int) -> int:
        # Its accumulator and each step's product beside it, both fp32 values Mosaic TPU holds in VMEM: the
        # scoped VMEM's of them (`value_scratch`), the derivation's planner then fitting its rings beside.
        _one(consumers)
        return targets.shared_budget(generation.gpu_target()) // (VALUES * 4)

    def value_scratch(self, blocks: dict, outputs: tuple, *, summed: tuple = (), held: tuple = ()) -> tuple:
        """VMEM scratch stand-ins for the operand `blocks` a product holds once more beside its rings (a left
        operand read as its block's transpose, which the MXU contracts over its columns alone, and a product's
        left block, which a v5e's matmul lowering holds up to once more, a v6e's none, and past `COPY_DEPTH`
        deep, its columns the contraction, the target's `deep_left_copy` of: `gemm.allocations.Allocations.
        copied`; every other block its rings' double buffer holds as loaded),
        fp32 `outputs` tiles a walk carries as values (each `VALUES` copies), and fp32 accumulators a
        persistent launch holds in VMEM in place (`held`, each once). An output a launch sums its products
        into in place (`summed`: a kernel gradient's fp32 tile, `tgmm`) holds one fp32 tile more. A
        compile-only TPU's scoped VMEM, bisected over its limit with its accumulators held, held a product's
        buffers and accumulator exactly on a v6e, and at most a left block more on a v5e at steps to
        `COPY_DEPTH` (Qwen3.5-4B's up and down projections); a dense kernel gradient's within its statement;
        a grouped one's, whose walk rewrites its stages, one fp32 tile more at every tile, which its statement
        counts in `summed` (`gemm.allocations.Allocations.apart`; rows 10152, 14266, 14318, 14327). Every
        other caller passes none, its scratch unchanged."""
        operands = tuple(jax.ShapeDtypeStruct(_copied(shape), dtype) for shape, dtype in blocks.values())
        values = tuple(jax.ShapeDtypeStruct(shape, jnp.float32)
                       for shape, _ in outputs for _ in range(VALUES))
        held_once = (*summed, *held)
        return operands + values + tuple(jax.ShapeDtypeStruct(shape, jnp.float32) for shape, _ in held_once)
    # A tile, a row and a column are values: the members the GPU's issuers lay out are plain reads.
    def zeros(self, shape: tuple[int, ...]) -> jax.Array:
        return jnp.zeros(shape, jnp.float32)

    def iota(self, shape: tuple[int, ...], dimension: int) -> jax.Array:
        return lax.broadcasted_iota(jnp.int32, shape, dimension)

    def column_offsets(self, shape: tuple[int, int]) -> tuple[jax.Array, jax.Array]:
        # No lane decides a column: the index is its own offset.
        return jnp.zeros((), jnp.int32), self.iota(shape, 1)

    # A launch's operands stay in HBM (`VmemRings.kernel`), which a core reads only through a copy; a VMEM ref
    # (a stage's slot, a staged side tile) is read where it lies (`_read`).
    def rows_of(self, ref, layout=None) -> jax.Array:
        del layout  # a core holds no register layout
        return _read(ref)

    def columns_of(self, ref, layout=None) -> jax.Array:
        del layout  # a core holds no register layout
        return _read(ref)

    def tile_of(self, ref, layout=None) -> jax.Array:
        del layout  # a core holds no register layout
        return _read(ref)

    def strided(self, shape: tuple[int, ...], vec_size: int) -> None:
        del shape, vec_size  # a core holds no register layout

    def cast(self, value: jax.Array, layout) -> jax.Array:
        del layout
        return value

    def row_shifted(self, tile, shift, *, period: int, interpret: bool) -> jax.Array:
        # The core's own rotation of its rows (`pltpu.roll`, Mosaic's `tpu.dynamic_rotate`), exact, each row
        # whose source leaves its `period`-row group (a power of two) zero; a 16-bit tile rotated as its fp32
        # values. A product with the shift's 0/1 matrix at fp32's whole precision took six MXU passes a
        # shift: Kimi delta attention's own pairs' backward, sixteen shifts a step, ran 7.6 ms of a v5e's
        # 24.9 ms training step so.
        del interpret
        assert period & (period - 1) == 0, period
        rows = tile.shape[0]
        amount = shift % rows if isinstance(shift, int) else jnp.asarray(shift, jnp.int32) % rows
        rotated = pltpu.roll(tile.astype(jnp.float32), amount, 0)
        row = lax.broadcasted_iota(jnp.int32, tile.shape, 0)
        kept = ((row - shift) & -period) == (row & -period)
        return jnp.where(kept, rotated, jnp.zeros_like(rotated)).astype(tile.dtype)

    def scalar_of(self, ref) -> jax.Array:
        # A scalar a core's scalar unit reads: its first entry copied into SMEM.
        return swizzling.run_scoped(lambda held: (pltpu.sync_copy(ref.at[pl.ds(0, 1)], held), held[0])[1],
                                    pltpu.SMEM((1,), ref.dtype))

    def keys_read(self, tile) -> tuple[jax.Array, int]:
        # A core's tile as it lies, its columns along its second axis.
        return tile[...], 1

    def column_sums(self, value: jax.Array, scratch, interpret: bool) -> jax.Array:
        del scratch, interpret
        return value.sum(axis=0)

    def as_row(self, vector: jax.Array) -> jax.Array:
        return vector

    def as_tile(self, value: jax.Array) -> jax.Array:
        return value

    def written(self, smem, value: jax.Array, *, optimized: bool = True, ordered: bool = False) -> None:
        del optimized, ordered  # a core's store is its one transfer, ordered by its program
        smem[...] = value.astype(smem.dtype)

    def products(self, acc: jax.Array, lhs, rhs, *, accumulate: bool = True, support=None) -> jax.Array:
        mosaic.whole_products(self, support)
        return acc + _product(lhs, rhs) if accumulate else _product(lhs, rhs)

    def descended(self, acc: jax.Array, lhs, rhs, *, support=None) -> jax.Array:
        # One product over the operands' contraction tiles last first (`_product`'s `descending`): the MXU
        # reads a product's whole depth, where a step a product would take a pass each.
        mosaic.whole_products(self, support)
        return acc + _product(lhs, rhs, descending=True)

    def settled(self, pending: int = 0) -> None:
        # Its products are synchronous: none is pending.
        del pending

    def added_into(self, acc: jax.Array, value: jax.Array, interpret: bool) -> jax.Array:
        del interpret
        return acc + value.astype(jnp.float32)

    def product_with[T](self, lhs, rhs, shape: tuple[int, int], between: Callable[[], T]
                        ) -> tuple[T, jax.Array]:
        return between(), _product(lhs, rhs)

    def registers_product(self, lhs: jax.Array, rhs) -> jax.Array:
        return _product(lhs, rhs)

    def register_products(self, acc: jax.Array, parts, rhs) -> jax.Array:
        return acc + sum(_product(part, rhs) for part in parts)

    def rescaled_products(self, acc: jax.Array, scale, parts, rhs, interpret: bool) -> jax.Array:
        # `scale` the factor's function of the held value (`Issuer.rescaled_products`), not a factor.
        return self.register_products(scale(acc), parts, rhs)


class VmemRings(mosaic.Family[dict, Streams, jax.Array]):
    """A TPU core's transport: each stream's blocks DMA'd into a ring of VMEM slots a step ahead
    (`STAGES`), its program one role, its outputs stored from VMEM by copies of static extents. Composed
    with the MXU's issuer (`MXU`)."""

    consumers = 1

    bounded_loads = False  # a DMA past its operand's rows is refused, not filled with zeros
    walks_once = True  # a once stream folded into its walked streams (`folded`), each step's block the one

    stores_through_registers = False

    copies_in_pieces = False

    copies_vectors = True

    walks_scoped = False

    budgets_registers = False

    atomic_adds = False
    """TPU HBM has no hardware atomic add: `added` emulates it with two blocking `pltpu.sync_copy`
    read-modify-write transfers over an `arbitrary` (serialized) grid."""

    ring_slots = STAGES

    copies_tiled_rows = True
    def registers(self, consumers: int, programs: int = 1, producer: int | None = None,
                  joined: tuple = ()) -> int:
        raise NotImplementedError("a TPU core budgets no registers: its values spill to VMEM")

    def column_unit(self, dtype) -> int:
        # A block's minor dimension in whole lanes (Mosaic TPU's tiling).
        del dtype
        return 128

    def narrowest_columns(self, dtype) -> int:
        """A staged block's minor dimension in whole 128-lane rows (`column_unit`): Mosaic TPU refuses a
        VMEM slice narrower ("Slice sizes along tiled dimensions must be aligned to tiles"), where a GPU's
        narrowest is a swizzle's row."""
        return self.column_unit(dtype)

    def narrowest_depth(self, dtype) -> int:
        """A contracted block's minor dimension in whole 128-lane rows, as `narrowest_columns`'."""
        return self.column_unit(dtype)

    def vector_unit(self, dtype) -> int:
        # Mosaic TPU lays a one-dimensional block out in rows of 128 32-bit lanes (`_check_block_mappings` in
        # jax's Pallas TPU lowering): 256 elements of a 16-bit vector.
        return 128 * 4 // jnp.dtype(dtype).itemsize

    def vector_of(self, ref) -> jax.Array:
        return _read(ref)

    def vector_written(self, ref, value: jax.Array) -> None:
        # A core writes global memory by a copy: the value staged in a scoped VMEM buffer, copied out.
        def written(held):
            held[...] = value
            pltpu.sync_copy(held, ref)

        swizzling.run_scoped(written, pltpu.VMEM(ref.shape, ref.dtype))

    def entry_of(self, row, index) -> jax.Array:
        # Start the DMA at a 4096-bit word boundary. An incomplete final word is not a full source
        # slice: a short or ragged document table is copied whole and indexed in SMEM instead.
        word = self.vector_unit(row.dtype)
        if row.shape[0] <= word or row.shape[0] % word:
            source, at = row, index
        else:
            start = pl.multiple_of(lax.div(index, word) * word, word)
            source, at = row.at[pl.ds(start, word)], index - start
        return swizzling.run_scoped(lambda held: (pltpu.sync_copy(source, held), held[at])[1],
                                    pltpu.SMEM(source.shape, row.dtype))

    def depths(self, dtype) -> tuple[int, ...]:
        # A step's depth in doublings of the MXU's side, widest first, as the launch this one replaced took
        # any dividing the contraction (a grid step's fixed cost spread over the deepest its VMEM holds): to
        # the deepest whose rings, at a role's rows of each operand, the scoped VMEM holds, the derivation's
        # planner then fitting each tile's.
        budget = targets.shared_budget(generation.gpu_target())
        deepest = budget // (STAGES * 2 * self.role_rows * jnp.dtype(dtype).itemsize)
        return tuple(128 << shift for shift in range(max(0, (deepest // 128).bit_length() - 1), -1, -1))

    def compiled_with(self, *, approx_math: bool) -> pltpu.CompilerParams:
        # Mosaic TPU's, which lower its special functions one way whatever `approx_math` (`kernel` drops it).
        del approx_math
        return pltpu.CompilerParams()

    def kernel(self, entry, *, out_type, grid: tuple, grid_names: tuple, consumers: int,
               interpret: bool, approx_math: bool = True, name: str | None = None,
               cluster: int = 1, cost: pl.CostEstimate | Stated | None = None,
               model_flops: int | None = None,
               reducing_warpgroups: int = 0, resident: int = 1, scalars: int = 0,
               prefetched: Callable | None = None, registers: resources.StatedRegisters = None,
               reduces: bool = True, producer: int | None = None, shared: int | None = None, tmem: int = 0,
               moves: bool | None = None, joined: tuple = (), roles: bool = False,
               emulated: exponentials.Emulation | None = None, settled: tuple[int, ...] = ()) -> Callable:
        handoffs.runs_alone(self.name, joined)
        # A program a core, its operands and outputs left in HBM for its walks' copies; no cluster, and no
        # view prefetched ahead of a wait (a GPU's dependent launch); its compiler holds its values, no
        # register budget (`budgets_registers`), and a TPU core's exponentials no special-function units to
        # share with its lanes (`emulated` none).
        del reducing_warpgroups, resident, registers, producer, tmem, moves, emulated
        del reduces
        if prefetched is not None or roles or settled:
            raise NotImplementedError("a TPU program has no dependent launch, role waits or early reads")
        _one(consumers, clustered=cluster > 1)
        # Its VMEM limit at the bytes its own plan states its program scopes (`shared`), else its launch's
        # statement (`refusals.staged`).
        limit = _scoped_limit(refusals.staged() if shared is None else shared, generation.gpu_target())

        def named(*refs):
            # The grid's axes by name while the entry traces (`program_index`): Pallas TPU numbers them.
            token = _GRID_NAMES.set(tuple(grid_names))
            try:
                return entry(*refs)
            finally:
                _GRID_NAMES.reset(token)

        def launch(program: Callable, made: tuple, aliases: dict[int, int], count: int) -> Callable:
            # A table its programs read an element at a time in scalar memory, every other operand in HBM. A
            # ref the launch adds into in place (`jax.new_ref`, `stacked.zeros`) goes in as its value
            # aliased to an output of its own (`launches.InPlace`). Programs with no such ref have
            # independent grid outputs ("parallel"); a launch with one runs its programs in turn
            # ("arbitrary"), so one's read-modify-write of a shared view (`added`) races no other's.
            spaces = [pltpu.SMEM if at < scalars else pl.ANY for at in range(count)]
            semantics = ("arbitrary" if aliases else "parallel",) * len(grid)
            return launches.pallas_call(
                program, name=name or self.name, out_shape=made, grid=grid,
                in_specs=[pl.BlockSpec(memory_space=space) for space in spaces],
                out_specs=[pl.BlockSpec(memory_space=pl.ANY)] * len(made), input_output_aliases=aliases,
                compiler_params=dataclasses.replace(self.compiled_with(approx_math=approx_math),
                                                    dimension_semantics=semantics, vmem_limit_bytes=limit),
                interpret=pltpu.InterpretParams() if interpret else False,
                cost_estimate=emission.built_with(cost))

        outputs, structure = jax.tree.flatten(stated_outputs.structs(out_type))
        launched = launches.InPlace(named, tuple(outputs), lambda made: jax.tree.unflatten(structure, made),
                                    launch)

        # An interpreted launch's cost is counted by none, as `mosaic.kernel`'s.
        costed = launched if interpret else emission.costed(launched, cost)
        if not (declared := mosaic.model_declared(model_flops)):
            return costed

        def declaring(*operands):
            # Its call declares the model's share of its work, as a GPU family's does (`mosaic.checked`).
            with set_xla_metadata(**declared):
                return costed(*operands)

        return declaring

    def program_index(self, name: str, *, fresh: bool = False) -> jax.Array:
        # Pallas TPU numbers a grid's axes: `name`'s place among the launch's (`kernel`'s `grid_names`), a
        # scalar its copies read where they are issued, fresh or not.
        del fresh
        return pl.program_id(_GRID_NAMES.get().index(name))

    def program_scoped(self, body, *allocations, streams):
        # Its landing tiles (`landing_memory`) each with a DMA semaphore and an SMEM flag beside them
        # (`_Landings`), the copies its stores leave in flight awaited before the scope ends.
        landed = [isinstance(kind, _LandingMemory) for kind in jax.tree.leaves(allocations)]
        if not any(landed):
            return swizzling.run_scoped(lambda *refs, **rings: body(*refs, streams=rings), *allocations,
                                        **streams)

        def scoped(*refs, **rings):
            *held, semaphores, flags = refs
            tiles = [ref for ref, landing in zip(jax.tree.leaves(held), landed, strict=True) if landing]
            landings = _Landings(tiles, semaphores, flags)
            token = _LANDINGS.set((*_LANDINGS.get(), landings))
            try:
                done = body(*held, streams=rings)
            finally:
                _LANDINGS.reset(token)
            landings.settle()
            return done

        return swizzling.run_scoped(scoped, *allocations, pltpu.SemaphoreType.DMA((sum(landed),)),
                                    pltpu.SMEM((sum(landed),), jnp.int32), **streams)

    names_lone_consumer = False  # a core's one consumer, no warpgroup axis (`roles`)

    def takes_consumers(self, consumers: int) -> None:
        _one(consumers)

    def streams(self, blocks: dict, stages: int, consumers: int, multicast: tuple[str, ...] = (),
                swizzles: dict[str, int] | None = None, copies: dict[str, int] | None = None,
                gathered: tuple[str, ...] = (), joined: tuple[str, ...] = (),
                depths: dict[str, int] | None = None) -> dict:
        del joined  # a pair a stream (`Family.streams`)
        # Each stream's ring of `STAGES` slots, whatever the stages asked: a DMA a step ahead hides a step's.
        rings.one_depth(stages, depths)
        del stages, swizzles
        if gathered:
            raise NotImplementedError("a TPU core's DMAs gather no rows (`gathers_rows`)")
        _one(consumers, clustered=bool(multicast))
        if any(count > 1 for count in (copies or {}).values()):
            raise ValueError("a TPU ring loads a step's block in one copy, not in pieces")
        return {name: {'slots': pltpu.VMEM((STAGES, *shape), dtype),
                       'sems': pltpu.SemaphoreType.DMA((STAGES,))}
                for name, (shape, dtype) in blocks.items()}

    def folded(self, allocated: dict, once: dict) -> dict:
        return {**allocated, **once}

    def lifetimes(self, streams: dict, steps: int | None = None) -> tuple[tuple, tuple]:
        del steps
        return tuple(ring['slots'] for ring in streams.values()), ()

    def output_staging(self, outputs: tuple, consumers: int, chunks: tuple[int, int] | None = None, *,
                       whole: bool = False) -> list:
        # Each output's tile staged in VMEM, whole, in no chunks, twice: where every store of the launch is a
        # whole tile from its window's first row (`whole`), two slots of it (`[2, rows, ...]`), a tile's copy
        # out leaving while the next tile walks and its slot rewritten two stores on, after its copy's wait;
        # else twice its rows, a store's window shifted back to the output's last rows holding the tile at the
        # shift beside the window read back (`persist`'s `store`, row 14327).
        _one(consumers)
        return [pltpu.VMEM((2, *shape) if whole else (2 * shape[0], *shape[1:]), dtype)
                for shape, dtype in mosaic.refuse_staging(self, chunks, outputs)]

    def opened(self, allocated, views: dict | None = None):
        if views is None:
            raise ValueError("a TPU ring's streams take their views where they open (its walk copies)")
        return Streams(allocated, views)

    def uniform(self, value: jax.Array) -> jax.Array:
        # A core's scalar is its own: no lanes to read alike.
        return value

    def stream(self, streams, views, lo, hi, *, again=None, counted=0) -> None:
        # No producer role: the walk issues its own copies.
        del streams, views, lo, hi, again, counted
    def persist(self, streams, tiles: tuple[int, ...], schedule: Callable, issue: Callable, finish: Callable,
                *, consumers: int, axis: str, outputs: tuple, interpret: bool, in_flight: int = 0,
                unrolled: bool = False, accumulators: tuple = (), producer: int | None = None,
                pingpong: bool = False, chunks: tuple[int, int] | None = None,
                once: dict | None = None, whole: bool = False, exchanged: bool = False,
                settled: frozenset = frozenset()) -> None:
        del producer  # no producer role of its own
        self.pingponged(pingpong)
        self.settling(settled)
        # A launch's tiles round-robin over its programs, its once streams folded into its walked ones as its
        # plain walk folds them (`walked_once`), each step's block the tile's one block. The fp32 accumulators
        # it states (`accumulators`) held in VMEM for the program, each tile's walk summing into them in place
        # and its finish reading them where they lie (`walk`'s `held`). A tile's last step copies the
        # program's next tile's first blocks while it multiplies (`Ahead`), so no tile but the program's first
        # waits on its first step's copy; a launch with once streams copies each tile's own, as it walks them.
        # A tile's issue walks its steps once (a second walk refused as it traces); a primed tile it walks
        # none of awaits its copies after its finish (`Ahead.settle`). Each tile's outputs staged in VMEM and
        # copied out: where every store is a whole tile (`whole`), while the next tile walks (`_Copies`),
        # else before it (`_tile_stored`).
        del in_flight, unrolled
        _one(consumers)
        program, programs = self.program_index(axis), pl.num_programs(_GRID_NAMES.get().index(axis))
        total = 1
        for extent in tiles:
            total *= extent
        primes = STAGES > 1 and not once
        staging_of = self.output_staging(outputs, consumers, chunks, whole=whole)
        copying = whole and bool(staging_of)
        state = (pltpu.SMEM((3,), jnp.int32), *(
            (pltpu.SemaphoreType.DMA((len(staging_of), 2)), pltpu.SMEM((len(staging_of), 3), jnp.int32))
            if copying else ()))

        def run(*allocated):
            staging = allocated[:len(staging_of)]
            homes = allocated[len(staging_of):len(staging_of) + len(accumulators)]
            ahead, *copied = allocated[len(staging_of) + len(accumulators):]
            ahead[0], ahead[1] = 0, 0
            # The program's index less itself: a traced zero its copies' waits index by (`_origin`).
            copies = _Copies(staging, *copied, zero=program - program) if copying else None
            store = stores.Stores(functools.partial(self._tile_stored, staging, copies, whole))

            def visit(turn, carry):
                # Its tile visit marked (`persistent.tile_index`), so a count takes what a tile waits once a
                # tile, not at each of its walk's steps (row 16684).
                index = _unravel(program + persistent.tile_index(turn) * programs, tiles)
                scheduled = persistent.Scheduled(*schedule(index))
                active, steps, views, tile, once_views = (scheduled.active, scheduled.steps, scheduled.views,
                                                          scheduled.tile, scheduled.once)
                opened, _, _ = self.walked_once(streams, views, once, once_views)
                coming = Ahead.read(ahead, functools.partial(
                    _following, self, streams, schedule, ahead, tiles, program + (turn + 1) * programs,
                    total)) if primes else None
                held_walks, walks = [], []

                def walked(step, start, shapes, *, initial=None):
                    # A walk over the accumulators the launch states sums into the ones the program holds,
                    # once a tile: a second would start over them before the tile's finish reads them. One
                    # over others (an exact sum's running sums, its launch stating none:
                    # `gemm.mosaic_gpu._summed`) carries its values.
                    stated = bool(accumulators) and tuple(shapes) == tuple(accumulators)
                    if stated:
                        if held_walks:
                            raise ValueError("a tile walks the accumulators its launch holds once, not twice")
                        held_walks.append(step)
                    if coming is not None and walks:
                        # Its first walk took the blocks its tile was copied, and copied the next tile's.
                        raise NotImplementedError("a TPU tile whose first blocks the tile before it copies "
                                                  "walks its steps once")
                    walks.append(step)
                    return self.walk(opened, persistent.segmented(step, steps), start, shapes, interpret,
                                     initial=initial, held=homes if stated else None, ahead=coming)

                def run_tile(walk, *, active: bool):
                    finish(0, tile, issue(0, tile, walk, active=active), store, active=active)

                # One conditional of the two, so a count takes the costlier tile once (row 16685: two `when`s
                # each stored a tile, its finish counted twice).
                lax.cond(active, lambda: run_tile(persistent.PersistentWalk(walked), active=True),
                         lambda: run_tile(persistent.unwalked(self), active=False))
                if coming is not None:
                    coming.settle(opened)
                return carry

            token = _IN_FLIGHT.set(copies is not None)
            try:
                lax.fori_loop(0, (total - program + programs - 1) // programs, visit, 0)
            finally:
                _IN_FLIGHT.reset(token)
            if copies is not None:
                copies.settle()

        swizzling.run_scoped(run, *staging_of, *(pltpu.VMEM(shape, jnp.float32) for shape in accumulators),
                             *state)

    def _tile_stored(self, staging: tuple, copies: "_Copies | None", whole: bool, output: int, value, ref,
                     place, within=None) -> None:
        """`persist`'s store of output `output`'s tile `value` into `ref` at `place`, staged in `staging`.
        A DMA's HBM rows start at whole tiles of the layout (`copies_tiled_rows`): a tile's rows of the output
        stored as a whole window of them, read back first and its rows outside `first`'s `stored` kept
        (another group's); a window past the output's last row shifted back to end there, the tile staged at
        the shift (the output's rows at least a tile's, `gemm.mosaic_gpu._walked_rows`)."""
        del within  # each tile stored whole, its stores no chunks' (`stores_chunks` off)
        row_start, first, stored, column, *_ = place
        staged = staging[output]
        rows = staged.shape[-2] if whole else staged.shape[0] // 2
        unit = self.tiled_rows(staged.dtype)
        if ref.shape[0] % unit:
            # A window shifted back to the output's end would start off its layout's tiles, and a launch's
            # outputs are whole tiles of it (`gemm.row_tiles.output_rows`, `_aligned`).
            raise ValueError(f"a TPU core stores whole {unit}-row tiles of a {staged.dtype} output, "
                             f"not {ref.shape[0]} rows")
        if _static(first, 0) and _static(stored, rows):
            # A tile storing every row of its window (a dense call's whole tile) stages and copies it whole,
            # nothing read back, its value written as computed: where a read-back ran first, the value waited
            # for it beside it in VMEM, its tile once more.
            into = ref.at[pl.ds(pl.multiple_of(row_start, unit), rows), pl.ds(column, staged.shape[-1])]
            if copies is not None:
                copies.start(output, value, ref, into)
                return
            staged[:rows] = value.astype(staged.dtype)
            pltpu.sync_copy(staged.at[:rows], into)
            return
        start = pl.multiple_of(jnp.minimum(row_start, ref.shape[0] - rows), unit)
        shift = pl.multiple_of(row_start - start, unit)
        window = ref.at[pl.ds(start, rows), pl.ds(column, staged.shape[1])]
        tile, back = staged.at[:rows], staged.at[rows:]
        tile[...] = value.astype(staged.dtype)
        pltpu.sync_copy(window, back)
        _merged(tile, back, shift, first, stored, unit)
        pltpu.sync_copy(back, window)

    def walk[C](self, streams, segments, start: C, shapes: tuple, interpret: bool, *,
                first: jax.Array | int = 0, in_flight: int = 0, initial: tuple | None = None,
                unrolled: bool = False, products: Sequence[mosaic.Product] = (), deferred: Sequence[str] = (),
                drain: Callable | None = None, held: tuple | None = None,
                ahead: "Ahead | None" = None) -> tuple[C, tuple[jax.Array, ...]]:
        # Each step's blocks awaited before it and the next step's copied while it multiplies; a segment
        # of no steps copies nothing. Its products are synchronous: no stage outlives its step. Its
        # accumulators, where `held` (VMEM refs of `shapes`, a persistent launch's, `persist`), each step's
        # read and written back in place, so the products it adds onto them accumulate there, Mosaic TPU
        # fusing the add into the MXU's accumulation as the canonical Pallas matmul's `acc_ref[...] += dot`
        # (`VALUES`); else carried as the loop's values, each step's product held beside them. A persistent
        # tile's walk (`ahead`) takes its first step's blocks where the tile before it copied them, and its
        # last step copies the next tile's (`Ahead`).
        if mosaic.ahead_streams(products) or deferred or drain is not None:
            raise NotImplementedError(f"{self.name}'s walk reads no stream ahead or late")
        del first, in_flight, unrolled, interpret
        segments = mosaic.stepped(segments)
        names = tuple(streams.views)
        started = self.started(shapes, initial)
        if held is not None:
            for ref, value in zip(held, started, strict=True):
                ref[...] = value.astype(ref.dtype)
        both = (start, () if held is not None else started)
        for at, (step, lo, hi) in enumerate(segments):
            # A segment's first step copied into the first slot, but the tile's first step, which the tile
            # before it copied into the slot it states (its segments take the tile's steps from the first).
            starts, base, following = hi > lo, 0, None
            if ahead is not None:
                taken = ahead.primed & (lo == 0)
                pl.when(starts & taken)(ahead.took)
                starts, base = starts & ~taken, jnp.where(taken, ahead.slot, 0)
                # The tile's last step: the next tile's first blocks into the slot this one's leaves.
                following = ahead.following if at == len(segments) - 1 else None

            @pl.when(starts)
            def _(lo=lo, base=base):
                for name in names:
                    streams.copy(name, lo, base).start()

            def body(index, both, step=step, lo=lo, hi=hi, base=base, following=following):
                slot = (index - lo + base) % STAGES

                @pl.when(index + 1 < hi)
                def _():
                    for name in names:
                        streams.copy(name, index + 1, 1 - slot).start()

                if following is not None:
                    pl.when(index + 1 == hi)(lambda: following(1 - slot))

                for name in names:
                    streams.copy(name, index, slot).wait()
                slots = rings.WholeSlots({name: streams.rings[name]['slots'].at[slot] for name in names})
                carry, accumulators = both
                if held is None:
                    return step(index, slots, carry, accumulators)
                carry, summed = step(index, slots, carry, tuple(ref[...] for ref in held))
                for ref, value in zip(held, summed, strict=True):
                    ref[...] = value.astype(ref.dtype)
                return carry, ()

            both = lax.fori_loop(lo, hi, body, both)
        carry, accumulators = both
        return carry, accumulators if held is None else tuple(ref[...] for ref in held)

    def walk_own[R](self, streams, views: dict, own: tuple, streamed: tuple, wg,
                    walk: Callable[..., R], *, between=None, counted=0, common: bool = False) -> R:
        # One role a core: no partner reads a step it passes, so it walks its own steps alone.
        del views, wg, between, common
        lo, hi = own
        return walk(streams, lo, hi, streamed[0] - counted)

    def passed(self, streams, lo, hi, *, first: jax.Array | int = 0, between=None) -> None:
        # Its walk copies only the steps it reads: a passed step loads nothing.
        del streams, lo, hi, first
        if between is not None:
            raise NotImplementedError("a TPU walk passes no steps between others")

    def loaded(self, copies, *, issued: jax.Array | bool = True, axes: tuple | None = None) -> None:
        self.loading(copies, issued=issued, axes=axes)()

    def loading(self, copies, *, issued: jax.Array | bool = True, axes: tuple | None = None
                ) -> Callable[[], None]:
        # Each copied whole into its VMEM ref: started at its semaphore here and awaited where the caller
        # awaits (`Family.loading`), one without a semaphore copied at once.
        del issued, axes
        started = []
        for view, ref, semaphore in copies:
            if semaphore is None:
                pltpu.sync_copy(view, ref)
            else:
                copy = pltpu.make_async_copy(view, ref, semaphore)
                copy.start()
                started.append(copy)

        def awaited() -> None:
            for copy in started:
                copy.wait()

        return awaited

    def load_barriers(self, count: int):
        return pltpu.SemaphoreType.DMA((count,))

    def staged_memory(self, shape: tuple[int, ...], dtype, swizzle: int | None = None):
        # Its one role's staging in VMEM (`staging` keeps the GPU's up to two roles' shape, so a template
        # indexes it alike), its copies' DMA semaphores its `load_barriers`; its compiler lays the tile
        # out, no swizzle.
        del swizzle
        return pltpu.VMEM(shape, dtype)

    def landing_memory(self, shape: tuple[int, ...], dtype):
        # A VMEM tile its program scope gives a DMA semaphore and an in-flight flag (`_Landings`).
        tile = pltpu.VMEM(shape, dtype)
        return _LandingMemory(tile.inner_aval, tile.memory_space)

    def schedule(self, consumers: int):
        # One role a core takes no turns (`turn` passes for one consumer): a semaphore it never signals, no
        # byte of its VMEM (`resources.scratch_bytes`).
        _one(consumers)
        return pltpu.SemaphoreType.REGULAR(())

    def meet(self, halves) -> None:
        raise NotImplementedError("a TPU program is one role: it meets no other")

    def published(self) -> None:
        # Its products read VMEM by its own loads: nothing to publish.
        pass

    def stored(self, parts, views, *, smem, wait: bool = True, pending: int | None = None) -> None:
        # Each part staged in `smem` and copied out, each copy awaited before the next part is staged, the
        # last left in flight where `wait` is false and `smem` is a tile its program scope defers the copies
        # of (`_Landings`), whose copy in flight is awaited before `smem` is written.
        if isinstance(smem, tuple):
            self.stored_apart(parts, views, smem, wait=wait, pending=pending)
            return
        if pending is not None:
            self.store_wait(pending)
        _refused_in_flight("stores")
        landings, slot = _landing(smem)
        started = None
        if landings is not None:
            if landings.defers(slot, smem, views[-1], wanted=not wait):
                started = functools.partial(landings.started, slot)
            landings.landed(slot)
        last = len(parts) - 1
        for index, (part, view) in enumerate(zip(parts, views, strict=True)):
            if isinstance(part, stores.StagedWriter):
                part.write(smem)
            else:
                smem[...] = part.astype(smem.dtype)
            if started is not None and index == last:
                started(view)
            else:
                pltpu.sync_copy(smem, view)

    def store_wait(self, pending: int, *, landed: bool = False) -> None:
        # A copy's wait is its writes' landing (`landed` its own).
        del landed
        # A store awaits its own tile's copy in flight before writing it (`stored`), wherever a wait traced:
        # at `pending` 0 every copy in flight out of the program scopes' tiles awaited (a walk's after its
        # last step, `mainloop.sequence_walk`), past it none, each running on under the work until its tile
        # is written again.
        if pending == 0:
            for landings in _LANDINGS.get():
                landings.settle()

    def kept(self, parts, views, interpret: bool, *, smem) -> None:
        # Stored whole by the program's one thread of control, each copy waited (`stored`), so its own later
        # copies read it back: no thread of its own to order past them, as a GPU's warpgroup barrier does.
        del interpret
        self.stored(parts, views, smem=smem)

    def added(self, value: jax.Array, view, interpret: bool, *, smem, pending: int = 0,
              drained: bool = False) -> None:
        # No atomic into HBM: the view read into VMEM, added to and written back, the launch's programs in
        # turn (`kernel`'s "arbitrary" grid), so no other program's add falls between.
        del interpret, smem, pending, drained
        _refused_in_flight("adds into")

        def add(held):
            pltpu.sync_copy(view, held)
            held[...] = held[...] + value.astype(held.dtype)
            pltpu.sync_copy(held, view)

        swizzling.run_scoped(add, pltpu.VMEM(view.shape, view.dtype))


@dataclasses.dataclass(frozen=True)
class Mxu(MxuIssuer, VmemRings):
    """A TPU core's bundle: the MXU's issuer on VMEM rings."""


MXU = Mxu()
"""The TPU bundle (`bundles.of` on a TPU)."""


def _scoped_limit(stated: int | None, target: targets.GpuTarget) -> int | None:
    """The VMEM limit a TPU kernel states (`CompilerParams.vmem_limit_bytes`) where its launch's statement
    (`refusals.staged`) passes XLA's default (`GpuTarget.scoped_vmem`), as the planner may plan it to
    (`targets.shared_budget`): the statement in whole MiB, within the core's VMEM, a tile its compile refuses
    there a statement short of what it holds. None where it stays within the default or no launch states
    one, so a kernel that fits it compiles as it did: a raised limit alone, the kernel otherwise the same,
    slowed an attention launch on a v5e."""
    default = target.scoped_vmem
    if stated is None or default is None or stated <= default:
        return None
    limit = -(-stated // 2 ** 20) * 2 ** 20
    return limit if target.vmem_bytes is None else min(limit, target.vmem_bytes)


def _read(ref) -> jax.Array:
    """`ref`'s whole value: loaded where it lies in VMEM (a ring's slot, read after its copy's wait in its
    walk; a scoped buffer, after the writes before it in program order), else through a scoped VMEM buffer of
    its shape it is copied into (`pltpu.sync_copy`: an operand left in HBM). A VMEM ref read through a copy of
    its own was a DMA within VMEM a read: a grouped kernel gradient's zeroing copied its two stages' column
    shares at each boundary step, a buffer of each at 512 x 512 x 1024."""
    if _in_vmem(ref):
        return ref[...]
    return swizzling.run_scoped(lambda held: (pltpu.sync_copy(ref, held), held[...])[1],
                                pltpu.VMEM(ref.shape, ref.dtype))


def _in_vmem(ref) -> bool:
    """Whether `ref` lies in a core's VMEM, its memory space its type's (`AbstractRef.memory_space`), a view's
    its underlying ref's."""
    space = ref.memory_space if isinstance(ref, state_types.TransformedRef) else jax.typeof(ref).memory_space
    return space == pltpu.VMEM


def _merged(tile, back, shift, first, stored, unit: int) -> None:
    """A stored tile's rows `first` to `first + stored` (`tile`'s) merged into the window of the output read
    back (`back`), the tile at row `shift` of the window: a slab of `unit` rows at a time (its layout's whole
    tiles), over the slabs those rows reach, each slab's rows outside them kept as read. Selected over the
    whole tile, its row indices, mask and kept rows were tile-sized values Mosaic TPU held in VMEM beside the
    staging: a v6e's 1152 x 1280 x 512 product held more with its accumulator in VMEM than carried."""
    rows = tile.shape[0]

    def slab(index, carry):
        at = pl.multiple_of(index * unit, unit)
        # The slab's rows of the tile, its read clamped within it where the slab holds none of them.
        tile_at = at - shift
        rows_of = lax.broadcasted_iota(jnp.int32, (unit, tile.shape[1]), 0) + tile_at
        held = (rows_of >= first) & (rows_of < first + stored)
        read = pl.multiple_of(jnp.clip(tile_at, 0, rows - unit), unit)
        back[pl.ds(at, unit)] = jnp.where(held, tile[pl.ds(read, unit)], back[pl.ds(at, unit)])
        return carry

    lax.fori_loop((shift + first) // unit, (shift + first + stored + unit - 1) // unit, slab, 0)


def _static(value, expected: int) -> bool:
    """Whether `value` is the Python int `expected`, known as the kernel traces (a store's first row and its
    rows)."""
    return isinstance(value, int) and value == expected


def _one(consumers: int, *, clustered: bool = False) -> None:
    """A TPU program is one role, and no cluster shares its blocks."""
    if consumers != 1 or clustered:
        raise NotImplementedError(f"a TPU program runs one role, not {consumers}, and no cluster")


def _operand(operand) -> tuple[jax.Array, bool]:
    """A product's operand as the MXU reads it: a value, or a VMEM block's (a ref, or a view of one read as
    the transpose of its stored block, its last transform `.transpose((1, 0))`), and whether it is that
    transpose, which the product contracts over rather than moving."""
    if isinstance(operand, jax.Array):
        return operand, False
    stored, transposed = issuer.stored_view(operand)
    return stored[...], transposed


def _tiles_reversed(value: jax.Array, axis: int) -> jax.Array:
    """`value`'s tiles along `axis` last first (a vreg's: its sublanes' rows, 32 bits each, along its rows;
    its 128 lanes along its columns), each as it is: whole vregs renamed, no sublane or lane moved."""
    tile = 8 * 4 // jnp.dtype(value.dtype).itemsize if axis == 0 else 128
    return jnp.concatenate([lax.slice_in_dim(value, start, start + tile, axis=axis)
                            for start in range(value.shape[axis] - tile, -1, -tile)], axis=axis)


def _product(lhs, rhs, *, descending: bool = False) -> jax.Array:
    """`lhs @ rhs` in fp32 on the MXU, either operand read as the transpose of its stored block where it is
    one (a contraction over its stored block's rows or columns, as the MXU takes it); where `descending`
    (`product.Descending`), its contraction read from its last tiles (`_tiles_reversed`), a tile's own rows
    in their order."""
    from dew.algebra.error import mosaic_tpu_dot_precision

    left, left_transposed = _operand(lhs)
    right, right_transposed = _operand(rhs)
    contracting = ((0 if left_transposed else 1,), (1 if right_transposed else 0,))
    if descending:
        left = _tiles_reversed(left, contracting[0][0])
        right = _tiles_reversed(right, contracting[1][0])
    precision = mosaic_tpu_dot_precision(
        left.dtype, right.dtype,
        left.shape[1 if left_transposed else 0], left.shape[0 if left_transposed else 1],
        right.shape[0 if right_transposed else 1])
    return lax.dot_general(left, right, (contracting, ((), ())), precision=precision,
                           preferred_element_type=jnp.float32)


def _unravel(flat, extents: tuple[int, ...]) -> tuple:
    """`flat`'s index in a grid of `extents`, its last axis fastest."""
    index = []
    for extent in reversed(extents):
        index.append(flat % extent)
        flat = flat // extent
    return tuple(reversed(index))
