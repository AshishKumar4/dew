"""The template toolkit's TPU bundle (`MXU`): the shared mainloops on a TPU's TensorCore, through Pallas TPU.

A TPU core has no warps, warpgroups or registers a kernel budgets: its products are the MXU's, read from and
accumulated into values Mosaic TPU keeps in vregs or spills to VMEM, and its operand blocks arrive in VMEM by
DMA. So its issuer (`MxuIssuer`) multiplies a step's VMEM blocks into an fp32 value, and its transport
(`VmemRings`) streams each step's blocks into a ring of VMEM slots by asynchronous copies a step ahead (two
slots, double buffered, each awaited at its DMA semaphore), stores an output tile's rows as one whole window
of them from VMEM, read back first and its rows past the tile's own kept (its DMAs start at whole tiles of
the layout, `copies_tiled_rows`), and runs a persistent launch's tiles round-robin over the launch's
programs, one a core. A program is one role: no producer runs beside it, and nothing is multicast."""

import contextvars
import dataclasses
from collections.abc import Callable, Sequence

import jax
import jax.numpy as jnp
from jax import lax
from jax._src.state import types as state_types
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.xla_metadata import set_xla_metadata

from dew.nn import programs
from dew.nn.kernels import generation, launches
from dew.nn.kernels.templates import (
    axes,
    emission,
    handoffs,
    mosaic,
    outputs as stated_outputs,
    persistent,
    product,
    rings,
    swizzling,
)
from dew.nn.kernels.templates.cost import Stated

STAGES = 2
"""The slots a stream's ring holds: a step's blocks arrive while the step before it multiplies (Pallas
TPU's own pipeline's double buffering)."""

VALUES = 2
"""The fp32 values of a tile's shape Mosaic TPU holds in VMEM beside a program's allocations: its accumulator
and a step's product (`MxuIssuer.value_scratch`)."""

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

    column_scratch = 0  # its column sums take no scratch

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
        return generation.shared_budget(generation.gpu_target()) // (VALUES * 4)

    def value_scratch(self, blocks: dict, outputs: tuple, *, summed: tuple = ()) -> tuple:
        """VMEM scratch stand-ins for operand `blocks` and fp32 `outputs` tiles (each live tile `VALUES`
        copies): a v5e refused 20.33 and 20.95 MiB at a 1024 x 512 x 2048 product and kernel gradient,
        16.12 at a 256 x 512 x 4096 gradient, whose buffers alone counted 16.00, 16.00 and 13.0. An output a
        launch sums its products into in place (`summed`: a kernel gradient's fp32 tile, `tgmm`) holds one
        fp32 value more: a compile-only v6e's scoped VMEM, bisected over its limit at seven tiles of the
        Qwen3.5-4B down projection's kernel gradient and product (8192 x 9216 by 2560), held 19.8 bytes an
        output element of a kernel gradient (its fp32 output twice, three values) against a product's 12.0
        (its bf16 output twice, two values), so the derivation's 16 put a 1152 x 1280 x 512 gradient's
        33.4 MiB at 29.6 and past a v6e's 32 MiB (row 14248, M-LF-5; probe/gemm-14248e). Every other
        caller passes none, its scratch unchanged."""
        operands = tuple(jax.ShapeDtypeStruct(shape, dtype) for shape, dtype in blocks.values())
        values = tuple(jax.ShapeDtypeStruct(shape, jnp.float32)
                       for shape, _ in outputs for _ in range(VALUES))
        return operands + values + tuple(jax.ShapeDtypeStruct(shape, jnp.float32) for shape, _ in summed)
    # A tile, a row and a column are values: the members the GPU's issuers lay out are plain reads.
    def zeros(self, shape: tuple[int, ...]) -> jax.Array:
        return jnp.zeros(shape, jnp.float32)

    def iota(self, shape: tuple[int, ...], dimension: int) -> jax.Array:
        return lax.broadcasted_iota(jnp.int32, shape, dimension)

    def column_offsets(self, shape: tuple[int, int]) -> tuple[jax.Array, jax.Array]:
        # No lane decides a column: the index is its own offset.
        return jnp.zeros((), jnp.int32), self.iota(shape, 1)

    # A launch's operands stay in HBM (`VmemRings.kernel`), which a core reads only through a copy: each read
    # copies its ref into a scoped buffer first (a VMEM ref's own copy is VMEM to VMEM).
    def rows_of(self, ref) -> jax.Array:
        return _read(ref)

    def columns_of(self, ref) -> jax.Array:
        return _read(ref)

    def tile_of(self, ref) -> jax.Array:
        return _read(ref)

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

    def written(self, smem, value: jax.Array) -> None:
        smem[...] = value.astype(smem.dtype)

    def products(self, acc: jax.Array, lhs, rhs, *, accumulate: bool = True, support=None) -> jax.Array:
        mosaic.whole_products(self, support)
        return acc + _product(lhs, rhs) if accumulate else _product(lhs, rhs)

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

    ring_slots = STAGES

    copies_tiled_rows = True
    def registers(self, consumers: int, programs: int = 1, producer: int | None = None,
                  joined: tuple = ()) -> int:
        raise NotImplementedError("a TPU core budgets no registers: its values spill to VMEM")

    def column_unit(self, dtype) -> int:
        # A block's minor dimension in whole lanes (Mosaic TPU's tiling).
        del dtype
        return 128

    def vector_unit(self, dtype) -> int:
        # Mosaic TPU lays a one-dimensional block out in rows of 128 32-bit lanes (`_check_block_mappings` in
        # jax's Pallas TPU lowering): 256 elements of a 16-bit vector.
        return 128 * 4 // jnp.dtype(dtype).itemsize

    def tiled_rows(self, dtype) -> int:
        """The rows of `dtype` one tile of its memory layout holds, where a DMA's HBM rows start
        (`copies_tiled_rows`): 8 sublanes of 32-bit words, packed, so 16 rows of a 16-bit dtype and 32 of an
        8-bit one (Mosaic TPU's native tiling)."""
        return 8 * 4 // jnp.dtype(dtype).itemsize

    def depths(self, dtype) -> tuple[int, ...]:
        # A step's depth in doublings of the MXU's side, widest first, as the launch this one replaced took
        # any dividing the contraction (a grid step's fixed cost spread over the deepest its VMEM holds): to
        # the deepest whose rings, at a role's rows of each operand, the scoped VMEM holds, the derivation's
        # planner then fitting each tile's.
        budget = generation.shared_budget(generation.gpu_target())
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
               prefetched: Callable | None = None, registers: int | None = None, reduces: bool = True,
               producer: int | None = None, shared: int | None = None, tmem: int = 0,
               moves: bool | None = None, joined: tuple = ()) -> Callable:
        handoffs.runs_alone(self.name, joined)
        # A program a core, its operands and outputs left in HBM for its walks' copies; no cluster, and no
        # view prefetched ahead of a wait (a GPU's dependent launch); its compiler holds its values, no
        # register budget (`budgets_registers`).
        del reducing_warpgroups, resident, registers, producer, shared, tmem, moves
        del reduces
        if prefetched is not None:
            raise NotImplementedError("a TPU program is launched after the last; nothing is prefetched ahead")
        _one(consumers, clustered=cluster > 1)

        def named(*refs):
            # The grid's axes by name while the entry traces (`program_index`): Pallas TPU numbers them.
            token = _GRID_NAMES.set(tuple(grid_names))
            try:
                return entry(*refs)
            finally:
                _GRID_NAMES.reset(token)

        def launched(*operands):
            # A table its programs read an element at a time in scalar memory, every other operand in HBM. A
            # ref the launch adds into in place (`jax.new_ref`, `stacked.zeros`) goes in as its value
            # aliased to an output of its own (`input_output_aliases`), which the program reads and writes as
            # the ref, and which is written back into the ref after the call. Its programs run in turn
            # ("arbitrary"), so one's read-modify-write of a shared view (`added`) races no other's.
            places = [at for at, operand in enumerate(operands)
                      if isinstance(jax.typeof(operand), state_types.AbstractRef)]
            values = [operand[...] if at in places else operand for at, operand in enumerate(operands)]
            outputs, structure = jax.tree.flatten(stated_outputs.structs(out_type))
            aliased = [jax.ShapeDtypeStruct(values[at].shape, values[at].dtype) for at in places]

            def program(*refs):
                given, made = list(refs[:len(values)]), refs[len(values):]
                for at, ref in zip(places, made[len(outputs):], strict=True):
                    given[at] = ref
                return named(*given, *made[:len(outputs)])

            spaces = [pltpu.SMEM if at < scalars else pl.ANY for at in range(len(values))]
            # Programs with no in-place aliased refs (`places`) have independent grid outputs (`parallel`);
            # launches with `added` refs stay `arbitrary` so read-modify-writes never race.
            semantics = ("arbitrary" if places else "parallel",) * len(grid)
            written = launches.pallas_call(
                program, name=name or self.name, out_shape=(*outputs, *aliased), grid=grid,
                in_specs=[pl.BlockSpec(memory_space=space) for space in spaces],
                out_specs=[pl.BlockSpec(memory_space=pl.ANY)] * (len(outputs) + len(aliased)),
                input_output_aliases={at: len(outputs) + k for k, at in enumerate(places)},
                compiler_params=dataclasses.replace(self.compiled_with(approx_math=approx_math),
                                                    dimension_semantics=semantics),
                interpret=pltpu.InterpretParams() if interpret else False,
                cost_estimate=emission.built_with(cost))(*values)
            for at, added in zip(places, written[len(outputs):], strict=True):
                operands[at][...] = added
            return jax.tree.unflatten(structure, written[:len(outputs)])

        costed = emission.costed(launched, cost)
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
        return swizzling.run_scoped(lambda *refs, **rings: body(*refs, streams=rings), *allocations,
                                    **streams)

    def roles(self, consumers: int, producer: int | None = None) -> handoffs.Schedule:
        _one(consumers)
        return handoffs.Schedule((handoffs.Role("consumer"),), axis=None)

    def streams(self, blocks: dict, stages: int, consumers: int, multicast: tuple[str, ...] = (),
                swizzles: dict[str, int] | None = None, copies: dict[str, int] | None = None,
                gathered: tuple[str, ...] = (), joined: tuple[str, ...] = ()) -> dict:
        del joined  # a pair a stream (`Family.streams`)
        # Each stream's ring of `STAGES` slots, whatever the stages asked: a DMA a step ahead hides a step's.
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

    def output_staging(self, outputs: tuple, consumers: int, chunks: tuple[int, int] | None = None) -> list:
        # Each output's tile staged in VMEM twice its rows: a store's window shifted back to the output's
        # last rows holds the tile at the shift (`persist`'s `store`), whole, in no chunks.
        _one(consumers)
        return [pltpu.VMEM((2 * shape[0], *shape[1:]), dtype)
                for shape, dtype in mosaic.refuse_staging(self, chunks, outputs)]

    def opened(self, allocated, views: dict | None = None):
        if views is None:
            raise ValueError("a TPU ring's streams take their views where they open (its walk copies)")
        return Streams(allocated, views)

    def uniform(self, value: jax.Array) -> jax.Array:
        # A core's scalar is its own: no lanes to read alike.
        return value

    def stream(self, streams, views, lo, hi, *, again=None) -> None:
        # No producer role: the walk issues its own copies.
        del streams, views, lo, hi, again
    def persist(self, streams, tiles: tuple[int, ...], schedule: Callable, issue: Callable, finish: Callable,
                *, consumers: int, axis: str, outputs: tuple, interpret: bool, in_flight: int = 0,
                unrolled: bool = False, accumulators: tuple = (), producer: int | None = None,
                pingpong: bool = False, chunks: tuple[int, int] | None = None,
                once: dict | None = None) -> None:
        del producer  # no producer role of its own
        self.pingponged(pingpong)
        # A launch's tiles round-robin over its programs, each tile's outputs staged in VMEM and copied out
        # before the next tile's walk, its once streams folded into its walked ones as its plain walk folds
        # them (`walked_once`), each step's block the tile's one block.
        del in_flight, unrolled, accumulators
        _one(consumers)
        program, programs = self.program_index(axis), pl.num_programs(_GRID_NAMES.get().index(axis))
        total = 1
        for extent in tiles:
            total *= extent

        def run(*staging):
            def store(output, value, ref, place, within=None):
                del within  # each tile stored whole, its stores no chunks' (`stores_chunks` off)
                # A DMA's HBM rows start at whole tiles of the layout (`copies_tiled_rows`): a tile's rows of
                # the output stored as a whole window of them, read back first and its rows outside
                # `first`'s `stored` kept (another group's); a window past the output's last row shifted
                # back to end there, the tile staged at the shift (the output's rows at least a tile's,
                # `gemm.mosaic_gpu._walked_rows`).
                row_start, first, stored, column, *_ = place
                staged = staging[output]
                rows, unit = staged.shape[0] // 2, self.tiled_rows(staged.dtype)
                start = pl.multiple_of(jnp.minimum(row_start, ref.shape[0] - rows), unit)
                shift = pl.multiple_of(row_start - start, unit)
                window, held = ref.at[pl.ds(start, rows), pl.ds(column, staged.shape[1])], staged.at[:rows]
                pltpu.sync_copy(window, held)
                kept = held[...]
                staged[pl.ds(shift, rows)] = value.astype(staged.dtype)
                tile_row = lax.broadcasted_iota(jnp.int32, kept.shape, 0) - shift
                held[...] = jnp.where((tile_row >= first) & (tile_row < first + stored), held[...], kept)
                pltpu.sync_copy(held, window)

            def visit(turn, carry):
                index = _unravel(program + turn * programs, tiles)
                active, steps, views, tile, once_views = persistent.Scheduled(*schedule(index))
                opened, _, _ = self.walked_once(streams, views, once, once_views)

                def walked(step, start, shapes, *, initial=None):
                    return self.walk(opened, persistent.segmented(step, steps), start, shapes, interpret,
                                     initial=initial)

                walk = persistent.PersistentWalk(walked)

                def run_tile(walk, *, active: bool):
                    finish(0, tile, issue(0, tile, walk, active=active), store, active=active)

                pl.when(active)(lambda: run_tile(walk, active=True))
                pl.when(~active)(lambda: run_tile(persistent.unwalked(self), active=False))
                return carry

            lax.fori_loop(0, (total - program + programs - 1) // programs, visit, 0)

        swizzling.run_scoped(run, *self.output_staging(outputs, consumers, chunks))

    def walk[C](self, streams, segments, start: C, shapes: tuple, interpret: bool, *,
                first: jax.Array | int = 0, in_flight: int = 0, initial: tuple | None = None,
                unrolled: bool = False, products: Sequence[mosaic.Product] = ()
                ) -> tuple[C, tuple[jax.Array, ...]]:
        # Each step's blocks awaited before it and the next step's copied while it multiplies; a segment
        # of no steps copies nothing. Its products are synchronous: no stage outlives its step.
        if mosaic.ahead_streams(products):
            raise NotImplementedError(f"{self.name}'s walk reads no stream ahead")
        del first, in_flight, unrolled, interpret
        segments = mosaic.stepped(segments)
        names = tuple(streams.views)
        carry = (start, self.started(shapes, initial))
        for step, lo, hi in segments:
            @pl.when(hi > lo)
            def _(lo=lo):
                for name in names:
                    streams.copy(name, lo, 0).start()

            def body(index, carry, step=step, lo=lo, hi=hi):
                slot = (index - lo) % STAGES

                @pl.when(index + 1 < hi)
                def _():
                    for name in names:
                        streams.copy(name, index + 1, 1 - slot).start()

                for name in names:
                    streams.copy(name, index, slot).wait()
                slots = rings.WholeSlots({name: streams.rings[name]['slots'].at[slot] for name in names})
                return step(index, slots, *carry)

            carry = lax.fori_loop(lo, hi, body, carry)
        return carry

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
        # Each copied whole into its VMEM ref, at its semaphore, and awaited.
        del issued, axes
        for view, ref, semaphore in copies:
            pltpu.sync_copy(view, ref) if semaphore is None else _awaited(view, ref, semaphore)

    def load_barriers(self, count: int):
        return pltpu.SemaphoreType.DMA((count,))

    def staged_memory(self, shape: tuple[int, ...], dtype, swizzle: int | None = None):
        # Its one role's staging in VMEM (`staging` keeps the GPU's up to two roles' shape, so a template
        # indexes it alike), its copies' DMA semaphores its `load_barriers`; its compiler lays the tile
        # out, no swizzle.
        del swizzle
        return pltpu.VMEM(shape, dtype)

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

    def stored(self, parts, views, *, smem, wait: bool = True) -> None:
        del wait
        for part, view in zip(parts, views, strict=True):
            if isinstance(part, mosaic.StagedWriter):
                part.write(smem)
            else:
                smem[...] = part.astype(smem.dtype)
            pltpu.sync_copy(smem, view)

    def added(self, value: jax.Array, view, interpret: bool, *, smem, pending: int = 0) -> None:
        # No atomic into HBM: the view read into VMEM, added to and written back, the launch's programs in
        # turn (`kernel`'s "arbitrary" grid), so no other program's add falls between.
        del interpret, smem, pending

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


def _read(ref) -> jax.Array:
    """`ref`'s whole value through a scoped VMEM buffer of its shape (`pltpu.sync_copy`)."""
    return swizzling.run_scoped(lambda held: (pltpu.sync_copy(ref, held), held[...])[1],
                                pltpu.VMEM(ref.shape, ref.dtype))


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
    transforms = operand.transforms if isinstance(operand, state_types.TransformedRef) else ()
    if transforms and isinstance(transforms[-1], state_types.TransposeTransform):
        if transforms[-1].permutation != (1, 0):
            raise NotImplementedError(f"a TPU product reads a block or its transpose, not {transforms[-1]}")
        return state_types.TransformedRef(operand.ref, transforms[:-1])[...], True
    return operand[...], False


def _product(lhs, rhs) -> jax.Array:
    """`lhs @ rhs` in fp32 on the MXU, either operand read as the transpose of its stored block where it is
    one (a contraction over its stored block's rows or columns, as the MXU takes it)."""
    left, left_transposed = _operand(lhs)
    right, right_transposed = _operand(rhs)
    contracting = ((0 if left_transposed else 1,), (1 if right_transposed else 0,))
    precision = programs.mosaic_tpu_dot_precision(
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


def _awaited(view, ref, semaphore) -> None:
    """`view` copied into `ref` at `semaphore`, and awaited."""
    copy = pltpu.make_async_copy(view, ref, semaphore)
    copy.start()
    copy.wait()
