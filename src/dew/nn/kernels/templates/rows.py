"""Elementwise maps, block transforms and reductions over complete rows.

Consumers supply array arithmetic. This module owns row ownership, tiling, launch geometry and
output placement. A reduction finishes before its map starts, including on rows wider than
one tile. Adjacent packed inputs and outputs are addressed within their own rows.
"""

import dataclasses
import math
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import mosaic_gpu as gpu, triton

from dew.nn.kernels import generation, launches, targets
from dew.nn.kernels.templates import bundles, mosaic, outputs, resources, scan
from dew.nn.kernels.templates.axes import whole
from dew.nn.sharding import varied_alike


def padded(width: int) -> int:
    """Smallest row that divides evenly across a warpgroup."""
    return whole(width, scan.THREADS)


def _target():
    return generation.gpu_target() if generation.backend() == "gpu" else generation.interpreted_target()


def _capacity(target, vectors: int) -> int:
    """Power-of-two tile under the register budget for the live fp32 vectors."""
    sm = target.multiprocessor
    share = min(sm.thread_registers, sm.block_registers // scan.THREADS)
    available = max(1, (share - resources.CONTROL_REGISTERS) // vectors)
    return scan.THREADS << (available.bit_length() - 1)


def _warpgroup(entry, operands, results, *, name, grid, width, interpret, scratch=()):
    target = _target()
    family = bundles.of(target.generation, jnp.bfloat16, scoped=True)
    if family is None:
        raise ValueError(f"{name} requires a GPU family for {target.generation}")
    # A vector occupies its thread's share of the width. Allow for one live set
    # of operands and results, and cap residency at the number of programs issued.
    vectors = len(operands) + len(results)
    words = resources.CONTROL_REGISTERS + pl.cdiv(width * vectors, scan.THREADS)
    reduction = scan.THREADS * jnp.dtype(jnp.float32).itemsize
    with generation.as_target(target):
        blocks = resources.thread_programs(target, scan.THREADS, words)
        shared = resources.scratch_bytes(family, resources.Scope(program=scratch))
        available = resources.shared_programs(blocks, shared + resources.allocated(reduction),
                                               targets.shared_budget(target))
    resident = max(1, min(available, pl.cdiv(math.prod(grid), target.multiprocessors or 1)))
    compiled = mosaic.compiler_params(reduction_scratch=reduction, resident=resident)
    return mosaic.kernel(entry, out_type=results, grid=grid, grid_names=("rows", "columns")[:len(grid)],
                         warpgroups=1, interpret=interpret, family=family.name, compiled=compiled,
                         scratch=scratch, name=name)(*operands)


@dataclasses.dataclass(frozen=True)
class Row:
    """One complete row in the register layout shared with a warpgroup scan."""

    held: Any
    interpret: bool

    def _laid(self, values):
        return values if self.interpret else gpu.layout_cast(values, scan.blocked(values.size))

    def iota(self, width: int):
        return self._laid(lax.broadcasted_iota(jnp.int32, (width,), 0))

    def full(self, width: int, scalar, dtype):
        return self._laid(jnp.full((width,), scalar, dtype))

    def argmax(self, values):
        """Largest element and first matching lane, with the NaN order of lax.top_k."""
        ranked = jnp.where(jnp.isnan(values), jnp.inf, values)
        best = jnp.max(ranked)
        return best, jnp.min(jnp.where(ranked == best, self.iota(values.size), values.size))

    def sum(self, values):
        """Accumulate fp32 by lane, then halve the active lanes at each rendezvous."""
        if self.interpret:
            return jnp.sum(values, dtype=jnp.float32)
        lanes = scan.THREADS
        indices = self.iota(lanes)
        zero = self.full(lanes, 0, jnp.float32)

        def exchange(x):
            mosaic.synced(False)
            gpu.store(self.held.at[pl.ds(0, x.size)], x, optimized=False)
            mosaic.synced(False)

        def read(offset):
            return gpu.load(self.held.at[pl.ds(offset, lanes)], layout=scan.blocked(lanes), optimized=False)

        exchange(values.astype(jnp.float32))
        total = read(0)
        for start in range(lanes, values.size, lanes):
            total += read(start)
        active = lanes // 2
        while active:
            exchange(total)
            total += jnp.where(indices < active, read(active), zero)
            active //= 2
        return jnp.sum(jnp.where(indices == 0, total, zero))


def map_rows(x, transform: Callable, *, out_type: Callable, name: str, pad=0):
    """Map one warpgroup per row. `out_type` receives the padded operand for axis provenance.
    A vector result is a whole-program output, so exactly one row can write it."""
    rows, size = x.shape
    width = padded(size)
    if width != size:
        x = jnp.pad(x, ((0, 0), (0, width - size)), constant_values=pad)
    results = out_type(x)
    if rows != 1 and any(len(out.shape) == 1 for out in results):
        raise ValueError("a vector output needs a single row to write it")
    interpret = generation.backend() != "gpu"

    def entry(source, *refs):
        *destinations, held = refs
        index = lax.axis_index("rows")
        values = gpu.load(source.at[index], layout=scan.blocked(width), optimized=False)
        answer = transform(Row(held, interpret), values)
        for output, value in zip(destinations, answer, strict=True):
            dest = output.at[index] if len(output.shape) == 2 else output
            gpu.store(dest, value, optimized=False)

    storage = gpu.SMEM((max(width, 2 * scan.THREADS),), jnp.float32)
    return tuple(_warpgroup(entry, (x,), results, name=name, grid=(rows,), width=width,
                            interpret=interpret, scratch=(storage,)))


def _masked(entry, operands, results, *, name, grid, warps, interpret):
    # Mosaic's GMEM load/store primitives have no lane mask. These tiles need
    # masked gathers or scatters, or a lane count different from a warpgroup.
    params = triton.CompilerParams(num_warps=warps, num_stages=1)
    return launches.pallas_call(entry, name=name, grid=grid, out_shape=results, interpret=interpret,
                                compiler_params=params)(*operands)


def _warps():
    return scan.THREADS // _target().multiprocessor.warp_threads


def block_shape(block: int) -> tuple[int, int]:
    """Fit whole scale groups on either axis. A tile has a contiguous row per warp."""
    target = _target()
    warp = target.multiprocessor.warp_threads
    width = max(block, scan.THREADS)
    return max(block, min(warp, _capacity(target, 2) // width)), width


def map_blocks(x, transform: Callable, *, block: int, name: str, transpose: bool, interpret: bool,
               code_dtype, pack: int = 1, tensor=None, live=None, decoded: bool = False,
               tile: tuple[int, int] | None = None, warps: int | None = None):
    """A masked block map. The hook sees fp32 rows in the blocked orientation and returns
    the codes and scale bytes in that orientation. A decoded hook returns only the values,
    which are placed back in source order. Packed codes occupy one byte per `pack` entries."""
    height, width = block_shape(block) if tile is None else tile
    if (height if transpose else width) % block or block % pack:
        raise ValueError("a tile must contain whole blocks and each block whole packed units")
    depth, total = x.shape[-1], math.prod(x.shape[:-1])
    period = x.shape[-2] if x.ndim > 1 else 1
    along = period if transpose else depth
    if along % block:
        raise ValueError(f"extent {along} leaves a partial block of {block}")
    source = x.reshape(total, depth)
    bound = jnp.reshape(jnp.asarray(period if live is None else live, jnp.int32), (1,))
    scale = () if tensor is None else (jnp.asarray(tensor, jnp.float32).reshape(1),)
    source, bound, *scale = varied_alike((source, bound, *scale))
    shape = (*x.shape[:-2], depth, period) if transpose else x.shape
    across = math.prod(shape[:-1])
    if decoded:
        results = (jax.ShapeDtypeStruct(source.shape, code_dtype),)
    else:
        results = (jax.ShapeDtypeStruct((across, along // pack), code_dtype),
                   jax.ShapeDtypeStruct((across, along // block), jnp.uint8))

    def entry(src, end, *refs):
        extra = (refs[0][0],) if scale else ()
        outputs_ = refs[len(scale):]
        r, c = pl.program_id(0) * height, pl.program_id(1) * width
        rows, cols = r + jnp.arange(height), c + jnp.arange(width)
        at = rows[:, None], cols[None, :]
        inside = (at[0] < total) & (at[1] < depth)
        valid = inside & ((at[0] % period) < end[0])
        data = triton.load(src.at[at], mask=valid, other=0).astype(jnp.float32)
        value = transform(data.T if transpose else data, *extra)
        if decoded:
            triton.store(outputs_[0].at[at], value.T if transpose else value, mask=inside)
            return
        for dest, array, stride in zip(outputs_, value, (pack, block), strict=True):
            if transpose:
                starts = r + stride * jnp.arange(height // stride)
                out = cols[:, None] + depth * (starts[None, :] // period)
                index = out, (starts[None, :] % period) // stride
                mask = (cols[:, None] < depth) & (starts[None, :] < total)
            else:
                starts = c // stride + jnp.arange(width // stride)
                index = rows[:, None], starts[None, :]
                mask = (index[0] < total) & (index[1] < depth // stride)
            triton.store(dest.at[index], array, mask=mask)

    grid = pl.cdiv(total, height), pl.cdiv(depth, width)
    result = _masked(entry, (source, bound, *scale), results, grid=grid, name=name,
                     warps=_warps() if warps is None else warps, interpret=interpret)
    if decoded:
        return result[0].reshape(x.shape)
    return tuple(a.reshape(*shape[:-1], along // k) for a, k in zip(result, (pack, block), strict=True))


def pointwise(operands: tuple, transform: Callable, *, name: str, parts: tuple[int, ...],
              results: tuple[int, ...], dtypes: tuple, interpret: bool, block: int | None = None,
              warps: int | None = None):
    """Map corresponding column ranges, splitting packed operands before and packing after the hook.
    `parts` and `results` count equal-width ranges in each matrix. Index the original 2-D
    views so the lowering widens row strides for matrices past four GiB."""
    inputs = tuple(varied_alike(operands))
    rows, packed = inputs[0].shape
    width = packed // parts[0]
    if any(a.shape != (rows, width * count) for a, count in zip(inputs, parts, strict=True)):
        raise ValueError("pointwise operands need the same rows and logical width")
    elements = _capacity(_target(), sum(parts) + sum(results)) if block is None else block
    columns = min(elements, pl.next_power_of_2(width))
    height = 1 if block is None and width % scan.THREADS == 0 else elements // columns
    threads = _warps() if warps is None else warps
    grid = (pl.cdiv(rows, height), pl.cdiv(width, columns))
    # A whole contiguous tile needs no masks. For a tail both reads and writes
    # need masking, including the last column of every packed range.
    direct = (not (rows % height or width % columns) and height == 1 and columns % scan.THREADS == 0
              and threads == _warps())
    m, n = outputs.axis(inputs[0], 0), outputs.axis(inputs[0], 1)
    out_type = tuple(outputs.output(dtype, m, n.sized(width * count))
                     for count, dtype in zip(results, dtypes, strict=True))

    def entry(*refs):
        if direct:
            r = lax.axis_index("rows")
            c = lax.axis_index("columns") * columns
            mask = None
        else:
            start, c = pl.program_id(0) * height, pl.program_id(1) * columns
            r = pl.ds(start, height)
            mask = ((start + jnp.arange(height)) < rows)[:, None] & (
                (c + jnp.arange(columns)) < width)[None, :]

        def spans(refs, counts):
            for ref, count in zip(refs, counts, strict=True):
                for at in range(count):
                    yield ref.at[r, pl.ds(at * width + c, columns)]

        values = tuple((gpu.load(ref, layout=scan.blocked(columns), optimized=False) if direct
                        else triton.load(ref, mask=mask, other=0))
                       for ref in spans(refs[:len(parts)], parts))
        mapped = transform(*values)
        for ref, value in zip(spans(refs[len(parts):], results), mapped, strict=True):
            if direct:
                gpu.store(ref, value.astype(ref.dtype), optimized=False)
            else:
                triton.store(ref, value.astype(ref.dtype), mask=mask)

    if direct:
        return _warpgroup(entry, inputs, out_type, name=name, grid=grid, width=columns, interpret=interpret)
    return _masked(entry, inputs, out_type, grid=grid, name=name, warps=threads, interpret=interpret)


def reduce_rows(operands: tuple, terms: Callable, finish: Callable, *, name: str, dtypes: tuple,
                interpret: bool, weight=None, statistics=None, row_block: int | None = None,
                warps: int | None = None, programs: int | None = None):
    """Reduce each row and map the result back over its columns.

    For each tile, terms(*operands, weight=..., statistic=..., mask=...) returns the fp32
    summands and a carry. finish(carry, sums) returns the row outputs followed by one saved
    statistic per row, or in reverse the weight-gradient contributions. Each reverse program
    owns one residue of a periodic weight and writes one row of fp32 partials.
    """
    *arrays, weight, statistics = varied_alike((*operands, weight, statistics))
    x = arrays[0]
    size, width = x.shape
    reverse = statistics is not None
    partial = reverse and weight is not None
    period = weight.shape[0] if weight is not None and weight.ndim == 2 else 1
    target = _target()
    live = sum(a is not None for a in arrays) + len(dtypes) + 1
    capacity = _capacity(target, live)
    height = row_block or max(1, min(capacity, scan.THREADS) // pl.next_power_of_2(width))
    threads = _warps() if warps is None else warps
    columns = min(pl.next_power_of_2(width), max(scan.THREADS, capacity // height))
    steps = pl.cdiv(width, columns)
    groups = pl.cdiv(size, height * period)
    if reverse:
        groups = min(groups, programs or (target.multiprocessors or 1))
    count = groups * period
    trips = pl.cdiv(size, count * height)
    direct = (height == 1 and size % count == 0 and width % columns == 0 and columns % scan.THREADS == 0
              and threads == _warps())
    m, n = outputs.axis(x, 0), outputs.axis(x, 1)
    side = (outputs.output(jnp.float32, m.sized(count), n) if partial else
            None if reverse else outputs.output(jnp.float32, m))
    result = (*(None if dt is None else outputs.output(dt, m, n) for dt in dtypes), side)

    def entry(*refs):
        *sources, scale, saved = refs[:len(arrays) + 2]
        *destinations, extra = refs[len(sources) + 2:]
        index = lax.axis_index("rows") if direct else pl.program_id(0)
        group, residue = index // period, index % period

        def write(ref, row, start, cols, valid, value):
            if direct:
                gpu.store(ref.at[row, pl.ds(start, columns)], value.astype(ref.dtype), optimized=False)
            else:
                triton.store(ref.at[row, cols], value.astype(ref.dtype), mask=valid)

        def load(ref, row, start, cols, valid):
            span = pl.ds(start, columns) if direct else cols
            source = ref.at[span] if row is None else ref.at[row, span]
            if direct:
                return gpu.load(source, layout=scan.blocked(columns), optimized=False)
            return triton.load(source, mask=valid, other=0)

        def step(i, accumulated):
            first = (i * groups + group) * height * period + residue
            row = first if direct else first + jnp.arange(height) * period
            statistic = None
            if reverse:
                statistic = (saved[row][None] if direct else
                             triton.load(saved.at[row], mask=row < size, other=1))

            def tile(c):
                start = c * columns
                cols = None if direct else start + jnp.arange(columns)
                at = None if direct else (row[:, None], cols[None, :])
                mask = True if direct else (at[0] < size) & (at[1] < width)

                def read(ref):
                    if ref is None:
                        return None
                    if direct:
                        value = load(ref, row, start, cols, mask)[None, :]
                    else:
                        value = triton.load(ref.at[at], mask=mask, other=0)
                    return value.astype(jnp.float32)

                weights = None
                if scale is not None:
                    at_weight = None if len(scale.shape) == 1 else residue
                    weights = load(scale, at_weight, start, cols, True if direct else cols < width)
                    weights = weights.astype(jnp.float32)
                values, carry = terms(*map(read, sources), weight=weights, statistic=statistic, mask=mask)
                summed = (jnp.sum(values, dtype=jnp.float32)[None] if direct else
                          jnp.sum(jnp.where(mask, values, 0), axis=1, dtype=jnp.float32))
                return summed, carry, start, at, mask

            single = tile(0) if steps == 1 else None

            def add(c, accumulator):
                return accumulator + tile(c)[0]

            total = (single[0] if single is not None else
                     lax.fori_loop(0, steps, add, jnp.zeros((height,), jnp.float32)))

            def store(c, held):
                _, carry, start, at, mask = single if single is not None else tile(c)
                values, other = finish(carry, total)
                for out, value in zip(destinations, values, strict=True):
                    if out is not None:
                        if direct:
                            write(out, row, start, None, True, value[0])
                        else:
                            triton.store(out.at[at], value.astype(out.dtype), mask=mask)
                if not reverse:
                    if direct:
                        extra[row] = other[0]
                    else:
                        triton.store(extra.at[row], other, mask=row < size)
                elif partial:
                    contribution = other if direct else jnp.where(mask, other, 0)
                    if single is not None:
                        return held + contribution
                    cols = None if direct else start + jnp.arange(columns)
                    valid = True if direct else cols < width
                    earlier = load(extra, index, start, cols, valid)
                    update = contribution[0] if direct else contribution.sum(axis=0)
                    write(extra, index, start, cols, valid, earlier + update)
                return held

            if single is not None:
                return store(0, accumulated)
            return lax.fori_loop(0, steps, store, accumulated)

        if partial and steps > 1:
            def clear(c, _):
                start = c * columns
                cols = None if direct else start + jnp.arange(columns)
                write(extra, index, start, cols, True if direct else cols < width,
                      jnp.zeros((columns,), jnp.float32))
            lax.fori_loop(0, steps, clear, None)
        initial = jnp.zeros((height, columns), jnp.float32) if partial and steps == 1 else None
        values = step(0, initial) if trips == 1 else lax.fori_loop(0, trips, step, initial)
        if initial is not None:
            cols = None if direct else jnp.arange(columns)
            write(extra, index, 0, cols, True if direct else cols < width,
                  values[0] if direct else values.sum(axis=0))

    args = (*arrays, weight, statistics)
    if direct:
        return _warpgroup(entry, args, result, name=name, grid=(count,), width=columns, interpret=interpret)
    return _masked(entry, args, result, grid=(count,), name=name, warps=threads, interpret=interpret)
