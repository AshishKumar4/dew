"""Elementwise maps, block transforms and reductions over complete rows, and sums of indexed rows.

Consumers supply array arithmetic. This module owns row ownership, tiling, launch geometry and
output placement. A reduction finishes before its map starts, including on rows wider than
one tile. Adjacent packed inputs and outputs are addressed within their own rows.
"""

import dataclasses
import functools
import itertools
import math
from collections.abc import Callable
from typing import Any, Literal, NamedTuple, overload

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import mosaic_gpu as gpu, triton

from dew._rime import facts as cost
from dew.nn.kernels import generation, launches, targets
from dew.nn.kernels.templates import across, bundles, copies, mosaic, outputs, resources, rings, scan
from dew.nn.kernels.templates.axes import whole
from dew.nn.sharding import varied_alike


def padded(width: int) -> int:
    """Smallest row that divides evenly across a warpgroup."""
    return whole(width, scan.THREADS)


def holds(width: int, rows: int) -> bool:
    """Whether a warpgroup holds `rows` rows of `width` 32-bit entries at once in its threads' registers
    (`map_rows`' layout, padded to its threads) on the target its launches derive for (`_capacity`): what a
    `map_rows` transform keeping them whole fits unspilled."""
    return padded(width) <= _capacity(generation.gpu_target(), rows)


def widest(rows: int) -> int:
    """The widest row of 32-bit entries whose `rows` rows a warpgroup holds at once (`holds`) on the target
    its launches derive for."""
    return _capacity(generation.gpu_target(), rows)


def _target():
    return generation.gpu_target() if generation.backend() == "gpu" else generation.interpreted_target()


def _capacity(target, vectors: int, reserved: int = 0) -> int:
    """All columns held by a warpgroup beside each thread's scalar registers."""
    return scan.THREADS * max(1, (_held(target, scan.THREADS) - reserved) // vectors)


def _power_tile(capacity: int) -> int:
    """The masked and block-map layouts need a power-of-two range."""
    return 1 << (capacity.bit_length() - 1)


def _held(target, threads: int) -> int:
    """The fp32 values a thread of a program of `threads` threads on `target` holds in registers beside its
    control's (`resources.CONTROL_REGISTERS`): its share of the block's registers, at most a thread's."""
    sm = target.multiprocessor
    return min(sm.thread_registers, sm.block_registers // threads) - resources.CONTROL_REGISTERS


def thread_registers(warps: int) -> int:
    """The fp32 values a thread of a `warps`-warp program on the call's target (`_target`) holds in registers
    (`_held`): what a launch holding a whole item a thread (a Sinkhorn matrix) fits its live values to."""
    target = _target()
    return _held(target, warps * target.multiprocessor.warp_threads)


def warp_threads() -> int:
    """The threads of a warp on the call's target (`_target`)."""
    return _target().multiprocessor.warp_threads


def held_programs(target, width: int, vectors: int, *, scalars: int = 0, scratch=()) -> int:
    """The programs of a warpgroup launch a multiprocessor of `target` holds at once: by its registers (a
    vector a thread's share of the `width`, a scalar a register whatever it, one live set of operands and
    results) and by its shared memory (its `scratch` beside a reduction's); none where a thread's registers
    are past the most one addresses (`thread_registers`: a 17-source read's reverse 279 at 2048 wide),
    whatever its multiprocessor's register file holds."""
    family = bundles.of(target.generation, jnp.bfloat16, scoped=True)
    if family is None:
        raise ValueError(f"a warpgroup launch requires a GPU family for {target.generation}")
    words = resources.peak_registers(width * vectors, overhead=resources.CONTROL_REGISTERS + scalars)
    if words > target.multiprocessor.thread_registers:
        return 0
    reduction = scan.THREADS * jnp.dtype(jnp.float32).itemsize
    with generation.as_target(target):
        blocks = resources.thread_programs(target, scan.THREADS, words)
        shared = resources.scratch_bytes(family, resources.Scope(program=scratch))
        return resources.shared_programs(blocks, shared + resources.allocated(reduction),
                                         targets.shared_budget(target))


def residency(target, grid, width, vectors, *, scalars=0, scratch=()):
    """Programs resident per SM, bounded by both the resources and the grid issued."""
    available = held_programs(target, width, vectors, scalars=scalars, scratch=scratch)
    return max(1, min(available, pl.cdiv(math.prod(grid), target.multiprocessors or 1)))


def _warpgroup(entry, operands, out_type, *, name, grid, width, vectors, interpret, scratch=(), cluster=1,
               scalars: int = 0, stated: "cost.Stated | None" = None, aliases: tuple = ()):
    target = _target()
    family = bundles.of(target.generation, jnp.bfloat16, scoped=True)
    if family is None:
        raise ValueError(f"{name} requires a GPU family for {target.generation}")
    reduction = scan.THREADS * jnp.dtype(jnp.float32).itemsize
    resident = residency(target, grid, width, vectors, scalars=scalars, scratch=scratch)
    compiled = mosaic.compiler_params(reduction_scratch=reduction, resident=resident)
    # A missing gate, weight or stream is a structural None. Only actual refs occupy
    # argument positions in the launch metadata and the shared-buffer check.
    given, inputs = jax.tree.flatten(operands)
    written, structure = jax.tree.flatten(out_type)

    def issue(*refs):
        boundary = len(given) + len(written)
        entry(*inputs.unflatten(refs[:len(given)]), *structure.unflatten(refs[len(given):boundary]),
              *refs[boundary:])

    axes = ("rows", "columns", "groups")[:len(grid)]
    # A program a step, its body counted (`emission.costed`): the cost XLA's analysis reads of the call.
    kernel = mosaic.kernel(issue, out_type=tuple(written), grid=grid, grid_names=axes, warpgroups=1,
                           interpret=interpret, family=family.name, compiled=compiled, scratch=scratch,
                           name=name, cluster=cluster, aliases=aliases,
                           cost=cost.Stated(math.prod(grid)) if stated is None else stated)
    return structure.unflatten(kernel(*given))


@dataclasses.dataclass(frozen=True)
class Row:
    """One complete row in the register layout shared with a warpgroup scan."""

    held: Any
    interpret: bool
    exchanged: Any = None
    """The shared memory its rank decisions' counts are exchanged through (`map_rows`' `ranked`), or None."""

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
        """Reduce with the same lane layout and scratch as a warpgroup scan."""
        return scan.summed(values.astype(jnp.float32), self.held, interpret=self.interpret)

    def radix_top_k(self, held, top_k: int, *, mask_least: bool = False):
        """Top-`k` `int8` selection mask of signed 32-bit order keys `held` via the shared radix pass
        scheduler (`scan.radix_top_k`)."""
        return scan.radix_top_k(held, top_k, self.exchanged, mask_least=mask_least, interpret=self.interpret)

    def radix_select_tiles(self, tiles, top_k: int, *, mask_least: bool = False) -> None:
        """Select top-`k` across multi-tile row `tiles` via the shared radix pass scheduler
        (`scan.radix_select_tiles`)."""
        scan.radix_select_tiles(tiles, top_k, self.exchanged, mask_least=mask_least, interpret=self.interpret)


def _padded_row(array, width: int, fill):
    """Pad a 2D array's columns to `width` with `fill` when narrower than `width`."""
    size = array.shape[1]
    return array if width == size else jnp.pad(array, ((0, 0), (0, width - size)), constant_values=fill)


def map_rows(x, transform: Callable, *, out_type: Callable, name: str, pad: float = 0, radix: bool = False,
             beside: tuple = (), held: int | None = None, scalars: int = 0):
    """Map one warpgroup per row. `out_type` receives the padded operand for axis provenance.
    A vector result is a whole-program output, so exactly one row can write it. With `radix`, allocates the
    256-bin shared histogram scratch (`scan.radix_scratch`). With
    `beside`, further rows each `(array, pad)` of `x`'s shape, loaded beside its own and handed to
    `transform` after them (a prologue's inputs the program forms its row from). `held`, the rows a program
    holds at once, which its residency is sized by: every operand's and output's where not given."""
    rows, size = x.shape
    width = padded(size)
    x = _padded_row(x, width, pad)
    given = (x, *(_padded_row(array, width, fill) for array, fill in beside))
    declared = out_type(x)
    if rows != 1 and any(len(out.shape) == 1 for out in declared):
        raise ValueError("a vector output needs a single row to write it")
    interpret = generation.backend() != "gpu"

    def entry(*refs):
        sources, refs = refs[:len(given)], refs[len(given):]
        destinations, (held, *exchanged) = refs[:len(declared)], refs[len(declared):]
        index = lax.axis_index("rows")
        values = [gpu.load(source.at[index], layout=scan.blocked(width), optimized=False)
                  for source in sources]
        answer = transform(Row(held, interpret, *exchanged), *values)
        for output, value in zip(destinations, answer, strict=True):
            dest = output.at[index] if len(output.shape) == 2 else output
            gpu.store(dest, value, optimized=False)

    scratch = (scan.scratch(), *((scan.radix_scratch(),) if radix else ()))
    vectors = len(given) + len(declared) if held is None else held
    return tuple(_warpgroup(entry, given, declared, name=name, grid=(rows,), width=width, vectors=vectors,
                            interpret=interpret, scratch=scratch, scalars=scalars))


@dataclasses.dataclass(frozen=True)
class Tiles:
    """A row's tiles as `map_row_tiles`' transform walks them: `count` tiles of `width` entries, each loaded
    whole into the warpgroup's registers (`load`) and its output's written whole (`store`), at a tile index
    a Python value or a runtime loop's (`lax.fori_loop`). With `form` and `extra`, forms the staged tile
    (e.g. order keys from scores and keep) on the fly when reading from global memory."""

    source: Any
    destination: Any
    staged: Any
    """The shared memory the row's tiles are kept in past its first pass, or None: a row wider than a
    block's shared memory holds beside its scratch reloaded from global memory at each pass."""
    width: int
    count: int
    extra: tuple = ()
    form: Callable | None = None

    def load(self, at, *, staging: bool = False):
        """Tile `at`, `[width]` in `scan.blocked`'s layout. The transform's first pass over the row reads it
        from the row and stages it where the row is staged (`staging`, as `_Reduction.tile`'s first pass
        does); every later pass reads the stage. Each thread reads and stages its own positions, so the stage
        takes no barrier."""
        if self.staged is not None and not staging:
            return gpu.load(self.staged.at[at], layout=scan.blocked(self.width), optimized=False)
        tile = gpu.load(self.source.at[pl.ds(at * self.width, self.width)], layout=scan.blocked(self.width),
                        optimized=False)
        if self.form is not None:
            others = [gpu.load(ref.at[pl.ds(at * self.width, self.width)], layout=scan.blocked(self.width),
                               optimized=False) for ref in self.extra]
            tile = self.form(tile, *others)
        if self.staged is not None:
            scan.owned_store(self.staged.at[at], tile)
        return tile

    def store(self, at, value) -> None:
        """Write `value` `[width]` as tile `at` of the row's output."""
        gpu.store(self.destination.at[pl.ds(at * self.width, self.width)], value, optimized=False)


def _row_tiles_scratch(size: int, *, tile: int, dtype, radix: bool = False) -> tuple[tuple, bool]:
    """Scratch allocation plan `(scratch, staging)` for `map_row_tiles`: allocates the row stage in shared
    memory beside the base/radix scratch whenever `_fits` admits it on the active GPU target."""
    count = pl.cdiv(size, tile)
    base = (scan.scratch(), *((scan.radix_scratch(),) if radix else ()))
    target = _target()
    family = bundles.of(target.generation, jnp.bfloat16, scoped=True)
    stage = gpu.SMEM((count, tile), dtype)
    staging = family is not None and _fits(family, target, (*base, stage))
    return ((*base, stage) if staging else base), staging


def stages_row_tiles(size: int, *, tile: int, dtype, radix: bool = False) -> bool:
    """Whether `map_row_tiles` stages a row of `size` `dtype` entries in shared memory beside its scratch
    on the active GPU target."""
    return _row_tiles_scratch(size, tile=tile, dtype=dtype, radix=radix)[1]


def map_row_tiles(x, transform: Callable, *, tile: int, out_dtype, name: str, pad, radix: bool = False,
                  beside: tuple = (), form: Callable | None = None, stage_dtype=None, held: int = 2,
                  scalars: int = 0):
    """Map one warpgroup per row of `x` `[R, T]` in tiles of `tile` entries: `transform(row, tiles)` walks
    the row's tiles as many passes as it needs (`Tiles.load`, its first pass `staging`), and writes its
    output's (`Tiles.store`), padding past `T` with `pad`. Stages the row (in `stage_dtype` when `form`
    transforms tiles on load) in shared memory where it fits beside `scratch`, avoiding global re-reads. With
    `radix`, allocates the 256-bin shared histogram scratch (`scan.radix_scratch`)."""
    rows, size = x.shape
    count = pl.cdiv(size, tile)
    width = count * tile
    x = _padded_row(x, width, pad)
    given = (x, *(_padded_row(array, width, fill) for array, fill in beside))
    declared = (outputs.output(out_dtype, outputs.axis(x, 0), outputs.axis(x, 1)),)
    interpret = generation.backend() != "gpu"
    staged_dtype = x.dtype if stage_dtype is None else stage_dtype
    all_scratch, staging = _row_tiles_scratch(size, tile=tile, dtype=staged_dtype, radix=radix)
    base_len = len(all_scratch) - int(staging)

    def entry(*refs):
        sources, rest = refs[:len(given)], refs[len(given):]
        destination, rest = rest[0], rest[1:]
        held_scratch, *exchanged = rest[:base_len]
        staged = rest[base_len] if staging else None
        index = lax.axis_index("rows")
        transform(Row(held_scratch, interpret, *exchanged),
                  Tiles(sources[0].at[index], destination.at[index], staged, tile, count,
                        tuple(src.at[index] for src in sources[1:]), form))

    (out,) = _warpgroup(entry, given, declared, name=name, grid=(rows,), width=tile, vectors=held,
                        interpret=interpret, scratch=all_scratch, scalars=scalars)
    return out[:, :size]


def radix_top_k(values, top_k: int, *, tile: int, pad, name: str = "top_k_mask", beside: tuple = (),
                form: Callable | None = None, mask_least: bool = False, stage_dtype=jnp.int32,
                held: int = 2, scalars: int = 24):
    """One toolkit radix top-`k` walk over rows `[R, T]` (row 17946): single-tile rows (`<= tile`) take the
    register-resident `map_rows` specialization (`Row.radix_top_k`), while wider rows walk `tile`-entry tiles
    via `map_row_tiles` (`Row.radix_select_tiles`, auto-staging in SMEM when `_row_tiles_scratch` fits)."""
    if values.shape[1] <= tile:
        def choose_single(row, loaded, *extra):
            keys = form(loaded, *extra) if form is not None else loaded
            return (row.radix_top_k(keys, top_k, mask_least=mask_least),)

        def out_type(padded_x):
            return (outputs.output(jnp.int8, outputs.axis(padded_x, 0), outputs.axis(padded_x, 1)),)

        (chosen,) = map_rows(values, choose_single, out_type=out_type, name=name, pad=pad, radix=True,
                             beside=beside, held=held, scalars=scalars)
        return chosen[:, :values.shape[1]]
    return map_row_tiles(
        values, lambda row, tiles: row.radix_select_tiles(tiles, top_k, mask_least=mask_least),
        tile=tile, out_dtype=jnp.int8, name=name, pad=pad, radix=True, beside=beside, form=form,
        stage_dtype=stage_dtype, held=held, scalars=scalars)


def _masked(entry, operands, out_type, *, name, grid, warps, interpret, aliases: tuple = ()):
    # Mosaic's GMEM load/store primitives have no lane mask. These tiles need
    # masked gathers or scatters, or a lane count different from a warpgroup.
    params = triton.CompilerParams(num_warps=warps, num_stages=1)
    return launches.pallas_call(entry, name=name, grid=grid, out_shape=out_type, interpret=interpret,
                                compiler_params=params, input_output_aliases=dict(aliases),
                                cost_estimate=_no_products(operands, out_type))(*operands)


def _no_products(operands, out_type) -> pl.CostEstimate:
    """A row launch's cost as its call states it (`launches.pallas_call`): no matrix product, so no FLOPs
    the step's count reads (its call's `cost_estimate_json`), and the bytes of its operands and outputs."""
    held = [leaf for leaf in jax.tree.leaves((operands, out_type)) if hasattr(leaf, "shape")]
    return pl.CostEstimate(flops=0, transcendentals=0, bytes_accessed=sum(
        math.prod(leaf.shape) * jnp.dtype(leaf.dtype).itemsize for leaf in held))


def _warps():
    return scan.THREADS // _target().multiprocessor.warp_threads


def warpgroups(target, mosaic: bool) -> bool:
    """Whether a whole tile may launch on `target`'s Mosaic warpgroups (`_warpgroup`): the caller's hooks
    lower there (`mosaic`, the caller's own admission of them) and the target has a Mosaic family. Else the
    masked Triton launch takes it, at the warps its caller asks (a one-row program's warpgroup launch at
    the default warps alone: `reduce_rows`)."""
    return mosaic and bundles.of(target.generation, jnp.bfloat16, scoped=True) is not None


def has_gpu_backend() -> bool:
    """Whether the current GPU target admits either Mosaic warpgroup walks or Pallas Triton (`sm80+`/ROCm),
    excluding targets like T4 (`sm75`) that have neither backend (row 17799)."""
    return warpgroups(_target(), mosaic=True) or generation.triton_runs()


def block_shape(block: int, outputs: int = 1) -> tuple[int, int]:
    """Fit whole scale groups on either axis, the tile the register budget of two live fp32 vectors an
    output coded holds (`_capacity`: the tile read and its coding, each further output's coding held beside
    the read tile): a warp's rows (at least a warpgroup's threads a row), its columns the budget's rest."""
    target = _target()
    capacity = _power_tile(_capacity(target, 2 * outputs))
    height = max(block, min(target.multiprocessor.warp_threads, capacity // max(block, scan.THREADS)))
    return height, max(block, capacity // height)


@dataclasses.dataclass(frozen=True)
class Coded:
    """One coded output a block map writes (`map_coded`): its blocks along the source's rows with the codes
    written transposed (`transpose`, a kernel gradient's contraction) or along its depth, and its scale bytes
    in Blackwell's block-scale tiles (`tiled`: `mosaic_sm100.scales_tiled`'s layout, each stored at its
    `scale_tile_place`) as its block-scaled products read them, no pass laying them out after; each matrix's
    rows of the laid orientation whole 128s and its scales a row whole 4s."""

    transpose: bool
    tiled: bool = False


@overload
def map_blocks(x, transform: Callable, *, block: int, name: str, transpose: bool, interpret: bool,
               code_dtype, pack: int = 1, tensor=None, live=None, decoded: Literal[True],
               tile: tuple[int, int] | None = None, warps: int | None = None,
               tiled: bool = False, parts: int = 1, kept=None) -> jax.Array: ...
@overload
def map_blocks(x, transform: Callable, *, block: int, name: str, transpose: bool, interpret: bool,
               code_dtype, pack: int = 1, tensor=None, live=None, decoded: Literal[False] = False,
               tile: tuple[int, int] | None = None, warps: int | None = None,
               tiled: bool = False, parts: int = 1, kept=None,
               copies: int = 1) -> tuple[jax.Array, ...]: ...
def map_blocks(x, transform: Callable, *, block: int, name: str, transpose: bool, interpret: bool,
               code_dtype, pack: int = 1, tensor=None, live=None, decoded: bool = False,
               tile: tuple[int, int] | None = None, warps: int | None = None, tiled: bool = False,
               parts: int = 1, kept=None, copies: int = 1):
    """A masked block map. The hook sees fp32 rows in the blocked orientation and returns
    the codes and scale bytes in that orientation, one `Coded` output (`transpose`, `tiled`). A decoded hook
    returns only the values, which are placed back in source order. Packed codes occupy one byte per `pack`
    entries. `parts`: the source
    `[..., rows, parts * depth]` its `parts` equal column ranges side by side (a joined product's gate and
    up), each tile read in each at its column, the hook given one fp32 tile a part and its codes and scales
    one part's wide, `depth`, in either orientation; none decoded. `kept`, a dtype: the hook returns the
    values it coded too, stored in `kept` in the source's layout one part wide (`[..., rows, depth]`, a gated
    MLP's hidden activation kept beside its codes), a third output; none decoded. With multiple `copies`
    the transform returns ordered code and scale tiles for each block along the contraction."""
    if tiled and decoded:
        raise ValueError("a decoded map stores values in the source's layout, no scales to tile")
    mapped = _mapped(x, transform, block=block, name=name, outputs=(Coded(transpose=transpose, tiled=tiled),),
                     interpret=interpret, code_dtype=code_dtype, pack=pack, tensor=tensor, live=live,
                     decoded=decoded, tile=tile, warps=warps, parts=parts, kept=kept, copies=copies)
    if decoded:
        return mapped
    ((codes, scales),), values = mapped
    return codes, scales, *values


def map_coded(x, transform: Callable, *, block: int, name: str, outputs: tuple[Coded, ...],
              interpret: bool, code_dtype, live=None, tile: tuple[int, int] | None = None,
              warps: int | None = None) -> tuple[tuple[jax.Array, jax.Array], ...]:
    """`map_blocks`' codes and scale bytes in each of `outputs` (`Coded`: a product's rows and its kernel
    gradient's transposed, of one source), in order: each tile read once and coded in each in turn, its
    codes and scale bytes a pair an output."""
    pairs, _ = _mapped(x, transform, block=block, name=name, outputs=outputs, interpret=interpret,
                       code_dtype=code_dtype, live=live, tile=tile, warps=warps)
    return pairs


def _mapped(x, transform: Callable, *, block: int, name: str, outputs: tuple[Coded, ...], interpret: bool,
            code_dtype, pack: int = 1, tensor=None, live=None, decoded: bool = False,
            tile: tuple[int, int] | None = None, warps: int | None = None, parts: int = 1, kept=None,
            copies: int = 1):
    """The one launch `map_blocks` and `map_coded` run: the source's values decoded in its layout, or each
    output's codes and scale bytes a pair with the values `kept` beside them."""
    from dew.nn.kernels.templates import mosaic_sm100

    height, width = block_shape(block, len(outputs)) if tile is None else tile
    if any((height if output.transpose else width) % block for output in outputs) or block % pack:
        raise ValueError("a tile must contain whole blocks and each block whole packed units")
    if decoded and len(outputs) > 1:
        raise ValueError("a decoded map stores one orientation's values in the source's layout")
    if kept is not None and decoded:
        raise ValueError("a decoded map's values are its one output: none kept beside codes")
    if parts < 1 or (parts > 1 and decoded) or x.shape[-1] % parts:
        raise ValueError(f"a map of {parts} column ranges reads whole ranges of a source {x.shape} "
                         f"(decoded={decoded}): its codes and scales stored, one range wide, no values "
                         "in the source's own layout")
    joined, total = x.shape[-1], math.prod(x.shape[:-1])
    depth = joined // parts
    period = x.shape[-2] if x.ndim > 1 else 1
    layouts = _orientations(x.shape, outputs, depth, block, copies)
    source = x.reshape(total, joined)
    # The rows of each period a load reads, where a caller states fewer than all: none read past them.
    bound = () if live is None else (jnp.reshape(jnp.asarray(live, jnp.int32), (1,)),)
    scale = () if tensor is None else (jnp.asarray(tensor, jnp.float32).reshape(1),)
    source, *rest = varied_alike((source, *bound, *scale))
    bound, scale = rest[:len(bound)], rest[len(bound):]
    if decoded:
        out_type = (jax.ShapeDtypeStruct(source.shape, code_dtype),)
    else:
        out_type = (*(each for layout in layouts for each in layout.out_types(code_dtype, pack, copies)),
                    *(() if kept is None else (jax.ShapeDtypeStruct((total, depth), kept),)))
    def entry(src, *refs):
        ends, refs = refs[:len(bound)], refs[len(bound):]
        extra = (refs[0][0],) if scale else ()
        outputs_ = refs[len(scale):]
        r, c = pl.program_id(0) * height, pl.program_id(1) * width
        rows, cols = r + jnp.arange(height), c + jnp.arange(width)
        at = rows[:, None], cols[None, :]
        inside = (at[0] < total) & (at[1] < depth)
        valid = inside if not ends else inside & ((at[0] % period) < ends[0][0])
        # Each part's tile at its own columns, one load a part (`parts`); the first at the tile's own.
        values = [triton.load(src.at[at if not part else (at[0], at[1] + part * depth)], mask=valid,
                              other=0).astype(jnp.float32) for part in range(parts)]
        def store(dest, array, stride: int, layout: _Laid, placed: bool):
            # One orientation's codes (`stride` the packing) or scale bytes (`stride` a block) of the tile.
            if layout.transpose:
                starts = r + stride * jnp.arange(height // stride)
                out = cols[:, None] + depth * (starts[None, :] // period)
                index = out, (starts[None, :] % period) // stride
                mask = (cols[:, None] < depth) & (starts[None, :] < total)
            else:
                starts = c // stride + jnp.arange(width // stride)
                index = rows[:, None], starts[None, :]
                mask = (index[0] < total) & (index[1] < depth // stride)
            row, column = index
            unit = block // stride
            for copy, part in enumerate(array if copies > 1 else (array,)):
                position = (column // unit * copies + copy) * unit + column % unit if copies > 1 else column
                cell = (mosaic_sm100.scale_tile_place(row, position, layout.scales) if placed
                        else (row, position))
                triton.store(dest.at[cell], part, mask=mask)

        for order, layout in enumerate(layouts):
            flipped = layout.transpose
            value = transform(*(each.T if flipped else each for each in values), *extra)
            if decoded:
                triton.store(outputs_[0].at[at], value.T if flipped else value, mask=inside)
                return
            if kept is not None:
                *value, coded = value
                if not order:  # the values coded, stored once in the source's layout
                    triton.store(outputs_[-1].at[at], (coded.T if flipped else coded).astype(kept),
                                 mask=inside)
            placed = (False, layout.tiles is not None)
            stored = outputs_[2 * order:2 * order + 2]
            for dest, array, stride, tiled_here in zip(stored, value, (pack, block), placed, strict=True):
                store(dest, array, stride, layout, tiled_here)

    grid = pl.cdiv(total, height), pl.cdiv(depth, width)
    mapped = _masked(entry, (source, *bound, *scale), out_type, grid=grid, name=name,
                     warps=_warps() if warps is None else warps, interpret=interpret)
    if decoded:
        return mapped[0].reshape(x.shape)
    pairs = tuple(layout.laid(mapped[2 * at], mapped[2 * at + 1], pack, copies)
                  for at, layout in enumerate(layouts))
    return pairs, tuple(each.reshape(*x.shape[:-1], depth) for each in mapped[2 * len(layouts):])


@dataclasses.dataclass(frozen=True)
class _Laid:
    """A `Coded` output as a block map lays it: blocked along the source's rows (`transpose`) or its depth,
    its codes' `shape` (`[..., rows, along]`), the extent its blocks run `along`, its `scales` a row, and
    their block-scale `tiles` where stored tiled."""

    transpose: bool
    shape: tuple[int, ...]
    along: int
    scales: int
    tiles: tuple[int, ...] | None

    @property
    def across(self) -> int:
        return math.prod(self.shape[:-1])

    def out_types(self, code_dtype, pack: int, copies: int) -> tuple[jax.ShapeDtypeStruct, ...]:
        """The launch's codes and scale bytes in this orientation; tiled, the scale bytes as rows of a tile's
        lanes' bytes (`mosaic_sm100.scale_tile_place`'s)."""
        from dew.nn.kernels.templates import mosaic_sm100

        lane = mosaic_sm100.SCALE_TILE[1]
        rows = (self.across, self.scales)
        scales = rows if self.tiles is None else (self.across * self.scales // lane, lane)
        return (jax.ShapeDtypeStruct((self.across, self.along // pack * copies), code_dtype),
                jax.ShapeDtypeStruct(scales, jnp.uint8))

    def laid(self, codes, scale_bytes, pack: int, copies: int) -> tuple[jax.Array, jax.Array]:
        """The launch's codes and scale bytes laid over the source's leading axes (`out_types`')."""
        return (codes.reshape(*self.shape[:-1], self.along // pack * copies),
                scale_bytes.reshape(*self.shape[:-1], self.scales) if self.tiles is None
                else scale_bytes.reshape(self.tiles))


def _orientations(shape: tuple[int, ...], outputs: tuple[Coded, ...], depth: int, block: int,
                  copies: int) -> list[_Laid]:
    """Each output a block map codes a source of `shape` in, laid (`_Laid`), one part `depth` wide: its
    codes `[..., rows, depth]`, or transposed `[..., depth, rows]`, whole blocks along the axis they run."""
    period = shape[-2] if len(shape) > 1 else 1
    layouts = []
    for output in outputs:
        along = period if output.transpose else depth
        if along % block:
            raise ValueError(f"extent {along} leaves a partial block of {block}")
        laid = (*shape[:-2], depth, period) if output.transpose else (*shape[:-1], depth)
        scales = along // block * copies
        layouts.append(_Laid(output.transpose, laid, along, scales,
                             _scale_tiles(laid, scales) if output.tiled else None))
    return layouts


def _scale_tiles(shape: tuple[int, ...], scales: int) -> tuple[int, ...]:
    """The shape `map_blocks`' tiled scale bytes take for a laid `shape` (`[..., rows, along]`), `scales` a
    row: its matrices' leading axes, then their block-scale tiles (`mosaic_sm100.scale_tiles`). Refused where
    a matrix's rows are no whole tiles of rows or its scales a row no whole tile's (partial tiles, which the
    products read whole: `mosaic_sm100.scales_tileable`)."""
    from dew.nn.kernels.templates import mosaic_sm100

    laid = jax.ShapeDtypeStruct((*shape[:-1], scales), jnp.uint8)
    if len(shape) < 2 or not mosaic_sm100.scales_tileable(laid):
        raise ValueError(f"block scales {laid.shape} lie in no whole tiles of {mosaic_sm100.SCALE_ROWS} rows "
                         f"and {mosaic_sm100.SCALES_A_ROW} scales a row, so none are stored tiled")
    *lead, rows, _ = laid.shape
    return (*lead, *mosaic_sm100.scale_tiles(rows, scales))


@dataclasses.dataclass(frozen=True)
class Planes:
    """`count` ranges of a pointwise operand or output laid along a leading axis, `[count, rows, width]`: a
    stack's planes, each read where it lies."""
    count: int


@dataclasses.dataclass(frozen=True)
class Scalars:
    """`count` values a row of a pointwise operand, `[rows, count]`, each spread along its row's width."""
    count: int


Part = int | Planes | Scalars
"""How a pointwise operand holds its ranges: an int, that many equal-width column ranges of `[rows, count *
width]`; `Planes`, along a leading axis; `Scalars`, a value a row spread along the width."""


def _counted(part: Part) -> int:
    return part if isinstance(part, int) else part.count


def _laid(part: Part, rows: int, width: int) -> tuple[int, ...]:
    """The shape an operand of `part` holds over `rows` rows `width` wide."""
    if isinstance(part, Planes):
        return part.count, rows, width
    return (rows, part.count) if isinstance(part, Scalars) else (rows, part * width)


def pointwise(operands: tuple, transform: Callable, *, name: str, parts: tuple[Part, ...],
              output_parts: tuple[int | Planes, ...], dtypes: tuple, interpret: bool,
              block: int | None = None, warps: int | None = None, mosaic: bool = True,
              aliases: tuple[tuple[int, int], ...] = ()):
    """Map corresponding column ranges, splitting packed operands before and packing after the hook.
    `parts` and `output_parts` count equal-width ranges in each matrix (`Part`): packed along its columns,
    stacked along a leading axis (`Planes`) or a value a row (`Scalars`), which the hook takes spread along
    the row. Index the original views so the lowering widens row strides for matrices past four GiB.
    `mosaic`, whether the hook lowers on Mosaic GPU (`_warpgroups`). Each `aliases` pair
    reuses an input buffer for an output with the same layout. Each program owns its
    ranges and reads them all before storing any of them."""
    inputs = tuple(varied_alike(operands))
    first = next(at for at, part in enumerate(parts) if not isinstance(part, Scalars))
    reference, held = inputs[first], parts[first]
    rows, packed = reference.shape[-2:]
    width = packed if isinstance(held, Planes) else packed // _counted(held)
    if any(a.shape != _laid(part, rows, width) for a, part in zip(inputs, parts, strict=True)):
        raise ValueError("pointwise operands need the same rows and logical width")
    live = sum(map(_counted, parts)) + sum(map(_counted, output_parts))
    target = _target()
    elements = _capacity(target, live) if block is None else block
    threads = _warps() if warps is None else warps
    # A row can span many whole warpgroup tiles even when it ends partway through the largest one.
    # Preserve a requested multi-row block and the masks it needs on a partial last row.
    whole = (block is None or pl.next_power_of_2(width) >= block) and threads == _warps()
    tile = pointwise_columns(width, elements, mosaic=mosaic) if whole else None
    direct = tile is not None
    if not direct and block is None:
        elements = _power_tile(elements)
    columns = tile or min(elements, pl.next_power_of_2(width))
    height = 1 if direct or (block is None and width % scan.THREADS == 0) else elements // columns
    grid = (pl.cdiv(rows, height), pl.cdiv(width, columns))
    m, n = outputs.axis(reference, -2), outputs.axis(reference, -1)
    out_type = tuple(outputs.output(dtype, part.count, m, n.sized(width)) if isinstance(part, Planes)
                     else outputs.output(dtype, m, n.sized(width * part))
                     for part, dtype in zip(output_parts, dtypes, strict=True))

    def entry(*refs):
        if direct:
            r = lax.axis_index("rows")
            c = lax.axis_index("columns") * columns
            within = mask = None
        else:
            start, c = pl.program_id(0) * height, pl.program_id(1) * columns
            r = pl.ds(start, height)
            within = ((start + jnp.arange(height)) < rows)[:, None]
            mask = within & ((c + jnp.arange(columns)) < width)[None, :]

        def spans(refs, counts):
            # Each range's ref and where in it this program's tile lies.
            for ref, part in zip(refs, counts, strict=True):
                for at in range(_counted(part)):
                    if isinstance(part, Scalars):
                        yield part, ref, (r, at) if direct else (r, pl.ds(at, 1))
                    elif isinstance(part, Planes):
                        # Its plane an index array: the interpreter discharges no literal int beside slices.
                        yield part, ref, (jnp.int32(at), r, pl.ds(c, columns))
                    else:
                        yield part, ref, (r, pl.ds(at * width + c, columns))

        def load(part, ref, index):
            if isinstance(part, Scalars):
                # A value a row, read as a row's statistic is and spread along the tile by its arithmetic.
                return ref[index] if direct else triton.load(ref.at[index], mask=within, other=0)
            return (gpu.load(ref.at[index], layout=scan.blocked(columns), optimized=False) if direct
                    else triton.load(ref.at[index], mask=mask, other=0))

        values = tuple(load(*span) for span in spans(refs[:len(parts)], parts))
        mapped = transform(*values)
        for (_, ref, index), value in zip(spans(refs[len(parts):], output_parts), mapped, strict=True):
            if direct:
                scan.owned_store(ref.at[index], value.astype(ref.dtype))
            else:
                triton.store(ref.at[index], value.astype(ref.dtype), mask=mask)

    if direct:
        return _warpgroup(entry, inputs, out_type, name=name, grid=grid, width=columns,
                          vectors=live, interpret=interpret, aliases=aliases)
    return _masked(entry, inputs, out_type, grid=grid, name=name, warps=threads, interpret=interpret,
                   aliases=aliases)


class _Span(NamedTuple):
    """A program's `columns` columns of a row, as either launch reads and writes them: a warpgroup's whole
    tile (`direct`, in `scan.blocked`'s layout), or a masked launch's, its columns past the row's width read
    as zeros and written none (`_masked`); its place and its predicate made once (`of`)."""

    direct: bool
    place: Any
    """The columns: a slice where `direct`, else their indices."""
    mask: Any
    """Which of `place` lie within the row's width; None where `direct`."""
    columns: int

    @classmethod
    def of(cls, direct: bool, start, columns: int, width: int) -> "_Span":
        """The `columns` columns of a `width`-wide row from `start`."""
        if direct:
            return cls(direct=True, place=pl.ds(start, columns), mask=None, columns=columns)
        at = start + jnp.arange(columns)
        return cls(direct=False, place=at, mask=at < width, columns=columns)

    def load(self, ref, row=None) -> jax.Array:
        """The span of `ref`'s row `row`, or of `ref` itself where None (a vector a row reads whole)."""
        source = ref.at[self.place] if row is None else ref.at[row, self.place]
        if self.direct:
            return gpu.load(source, layout=scan.blocked(self.columns), optimized=False)
        return triton.load(source, mask=self.mask, other=0)

    def store(self, ref, row, value: jax.Array) -> None:
        """`value` written as the span of `ref`'s row `row`, in `ref`'s dtype."""
        if self.direct:
            scan.owned_store(ref.at[row, self.place], value.astype(ref.dtype))
        else:
            triton.store(ref.at[row, self.place], value.astype(ref.dtype), mask=self.mask)


def _program(direct: bool, axis: int):
    """This program's index along its grid's `axis`, as a warpgroup's launch (`direct`) or a masked one names
    it."""
    return lax.axis_index(("rows", "columns")[axis]) if direct else pl.program_id(axis)


def gather_plan(target, width: int, tokens: int, routes: int, *, started=False, mosaic=True):
    """The gather's tile and live vectors, shared by the dot, sum and route price.
    The route loads overlap the sum and rounding, or the dot's row and product."""
    live = routes + 2 + started
    most = _capacity(target, live)
    columns = _dividing(width, most) if warpgroups(target, mosaic) else None
    tile = columns or min(_power_tile(most), pl.next_power_of_2(width))
    return columns is not None, tile, live, (tokens, pl.cdiv(width, tile))


def gather_sum(rows: jax.Array, table: jax.Array, weights: jax.Array | None = None, *,
               initial: jax.Array | None = None, dtype=None, name: str, interpret: bool,
               mosaic: bool = True) -> jax.Array:
    """Each output row the sum of the rows of `rows` its row of `table` names, each scaled by its weight where
    `weights` is given: `out[t] = sum_k rows[table[t, k]] * weights[t, k]`, each term widened to fp32 at
    least (and to the weights' dtype), summed in the order `k` runs, from 0, and rounded once to
    `dtype` (the rows' by default). Each output row written once by its program, whatever repeats the table
    holds: a routed combine (tokens summing the rows their routes name). With `initial` `[T, D]` (a shared
    expert's output beside the routed ones), the sum starts from its row, widened as the terms are (and to
    its dtype): `out[t] = initial[t] + sum_k ...`, its rows read once beside the routes', no second pass
    adding them. `rows` `[N, D]`, `table` `[T, K]` int32, each index in range (unchecked: an index past `N`
    reads past the rows), `weights` `[T, K]`. A program a tile of a row's
    columns, its `K` rows' loads issued together, on the warpgroup (`_warpgroup`, a tile of `scan.THREADS`
    columns per vector element dividing the width). A masked launch where none does or the warpgroup takes
    none (`warpgroups`, `mosaic` the caller's admission)."""
    scaled, started = weights is not None, initial is not None
    given = (*((weights,) if scaled else ()), *((initial,) if started else ()))
    operands = tuple(varied_alike((rows, table, *given)))
    _, width = operands[0].shape
    tokens, routes = operands[1].shape
    if (not routes or (scaled and operands[2].shape != (tokens, routes))
            or (started and operands[-1].shape != (tokens, width))):
        raise ValueError(f"a gathered sum takes one route a row at least, a weight a route and an initial "
                         f"row a token: table {operands[1].shape}, weights "
                         f"{None if weights is None else weights.shape}, initial "
                         f"{None if initial is None else initial.shape}")
    stored = operands[0].dtype if dtype is None else jnp.dtype(dtype)
    wide = functools.reduce(jnp.promote_types, (stored, operands[0].dtype, jnp.float32,
                                                *(each.dtype for each in operands[2:])))
    direct, tile, live, grid = gather_plan(_target(), width, tokens, routes, started=started, mosaic=mosaic)
    out_type = outputs.output(stored, outputs.axis(operands[1], 0), outputs.axis(operands[0], 1))

    def entry(source, table_ref, *refs):
        *inputs, out = refs
        scale, first = (inputs[0] if scaled else None), (inputs[-1] if started else None)
        t = _program(direct, 0)
        span = _Span.of(direct, _program(direct, 1) * tile, tile, width)

        def term(k: int) -> jax.Array:
            value = span.load(source, table_ref[t, k]).astype(wide)
            return value if scale is None else value * scale[t, k].astype(wide)

        # From the initial row where given, then route by route from the first: the sum the order of `k`
        # states, never a tree's.
        total = term(0) if first is None else span.load(first, t).astype(wide) + term(0)
        for k in range(1, routes):
            total = total + term(k)
        span.store(out, t, total)

    if direct:
        (summed_rows,) = _warpgroup(entry, operands, (out_type,), name=name, grid=grid, width=tile,
                                    vectors=live, interpret=interpret)
        return summed_rows
    return _masked(entry, operands, out_type, name=name, grid=grid, warps=_warps(), interpret=interpret)


def gather_dot(rows: jax.Array, table: jax.Array, against: jax.Array, *, dtype, name: str, interpret: bool,
               mosaic: bool = True) -> jax.Array:
    """Each route's dot of the row its table names with its own row of `against`: `out[t, k] = sum_d
    rows[table[t, k], d] * against[t, d]`, each product widened to fp32 at least (and to `against`'s and
    `dtype`'s), summed over the columns in fp32 and rounded once to `dtype`; each output row written once by
    the one program owning it, no atomics: a routed combine's weights' cotangent (each route's row against its
    token's cotangent), its rows read as `gather_sum` reads them. `rows` `[N, D]`, `table` `[T, K]` int32,
    each index in range (unchecked), `against` `[T, D]`; `[T, K]` of `dtype`. A program a row, its columns
    walked a tile at a time, each tile's `K` rows' loads issued together, on the warpgroup where a tile of
    `scan.THREADS` columns per vector element divides the width (`_warpgroup`), else a masked launch."""
    operands = tuple(varied_alike((rows, table, against)))
    _, width = operands[0].shape
    tokens, routes = operands[1].shape
    if not routes or operands[2].shape != (tokens, width):
        raise ValueError(f"a gathered dot takes one route a row at least, a row of `against` a table's row: "
                         f"table {operands[1].shape}, against {operands[2].shape}, rows {operands[0].shape}")
    wide = functools.reduce(jnp.promote_types, (operands[0].dtype, operands[2].dtype, dtype, jnp.float32))
    direct, tile, live, (_, tiles) = gather_plan(_target(), width, tokens, routes, mosaic=mosaic)
    out_type = outputs.output(dtype, outputs.axis(operands[1], 0), outputs.axis(operands[1], 1))

    def entry(source, table_ref, against_ref, out):
        t = _program(direct, 0)
        indices = [table_ref[t, k] for k in range(routes)]

        def walked(c, sums):
            span = _Span.of(direct, c * tile, tile, width)
            row = span.load(against_ref, t).astype(wide)
            return tuple(total + jnp.sum(span.load(source, index).astype(wide) * row)
                         for total, index in zip(sums, indices, strict=True))

        started = tuple(jnp.zeros((), wide) for _ in range(routes))
        sums = walked(0, started) if direct and tiles == 1 else lax.fori_loop(0, tiles, walked, started)
        for k, total in enumerate(sums):
            out[t, k] = total.astype(out.dtype)

    if direct:
        (dots,) = _warpgroup(entry, operands, (out_type,), name=name, grid=(tokens,), width=tile,
                             vectors=live, interpret=interpret)
        return dots
    return _masked(entry, operands, out_type, name=name, grid=(tokens,), warps=_warps(), interpret=interpret)


LEAF_CHUNK = 4096
"""The elements of one leaf a `leaves` program maps: a step's optimizer leaves, from a norm's thousands to an
expert bank's billions, each its own run of chunks in one launch."""


def leaves(groups, transform: Callable, *, dtypes: tuple, name: str, interpret: bool,
           aliases: tuple[tuple[int, int], ...] = (), group_scalars: jax.Array | None = None,
           call_scalars: tuple = (), partial: Callable | None = None):
    """One launch mapping each of `groups`, a leaf's operands of one shape each (its leaves' shapes their
    own, each operand position one dtype across them, integers too), elementwise by one `transform`:
    `transform(*tiles, *group_scalars, *call_scalars)` returns a tile of each of `dtypes`, its
    group's shape. `group_scalars`, `[groups, s]` fp32, gives each group's `s` values (a leaf's own
    learning rate or decay); `call_scalars`, values every group reads alike (a step's bias corrections). An
    output `aliases` names, `(operand, output)` positions, takes its operand's buffer in place. With
    `partial(*tiles, *outs)`, an fp32 tile, each group's sum of it beside (`[groups]`: a leaf's norm).
    Each leaf is cut into `LEAF_CHUNK` elements, one program each, its leaf found by the programs each leaf
    starts at (a table of a leaf a value, however many chunks): a step's 139 optimizer maps, a launch each,
    one launch. A leaf of whole chunks is read a chunk a
    row of its `[chunks, LEAF_CHUNK]` view, whose row strides the lowering widens past 32 bits (an expert
    bank of 2^31 elements); one with a tail, at its 32-bit element offsets, its tail masked, refused
    (`ValueError`, its map left its caller's) where they pass 2^31. `(outputs per group, partials or
    None)`."""
    groups = [tuple(group) for group in groups]
    taken = [jnp.dtype(operand.dtype) for operand in groups[0]]
    if any(len({operand.shape for operand in group}) != 1 for group in groups) or any(
            [jnp.dtype(operand.dtype) for operand in group] != taken for group in groups):
        raise ValueError("each leaf's operands one shape, each position one dtype across the leaves")
    count, width = len(groups), len(taken)
    sizes = [math.prod(group[0].shape) for group in groups]
    whole = [size % LEAF_CHUNK == 0 for size in sizes]
    if any(not chunked and size + LEAF_CHUNK > np.iinfo(np.int32).max
           for size, chunked in zip(sizes, whole, strict=True)):
        raise ValueError(f"a leaf with a tail past its {LEAF_CHUNK}-element chunks addresses at most 2^31 "
                         "elements")
    chunks = [pl.cdiv(size, LEAF_CHUNK) for size in sizes]
    starts = np.concatenate([[0], np.cumsum(chunks)])
    # The program each leaf starts at, padded past the last to a power of two with a start no program
    # reaches: a program's leaf is the count of starts past the first at or before it.
    table = jnp.asarray(np.pad(starts[1:], (0, pl.next_power_of_2(count) - count),
                               constant_values=np.iinfo(np.int32).max), jnp.int32)
    scalars = (jnp.zeros((count, 0), jnp.float32) if group_scalars is None
               else jnp.asarray(group_scalars, jnp.float32).reshape(count, -1))
    # The groups' own scalars an operand only where they have any: Triton's lowering divides by its size.
    held = (scalars,) if scalars.size else ()
    called = tuple(jnp.reshape(value, (1,)) for value in call_scalars)
    flat = [operand.reshape((-1, LEAF_CHUNK) if chunked else (-1,))
            for group, chunked in zip(groups, whole, strict=True) for operand in group]
    out_type = [jax.ShapeDtypeStruct((size // LEAF_CHUNK, LEAF_CHUNK) if chunked else (size,), dtype)
                for size, chunked in zip(sizes, whole, strict=True) for dtype in dtypes]
    if partial is not None:
        out_type.append(jax.ShapeDtypeStruct((sum(chunks),), jnp.float32))
    before = 1 + len(held) + len(called)
    aliased = {before + group * width + operand: group * len(dtypes) + output
               for group in range(count) for operand, output in aliases}

    def entry(table_ref, *refs):
        scalars_refs, refs = refs[:len(held)], refs[len(held):]
        call_refs, refs = refs[:len(called)], refs[len(called):]
        given, written = refs[:count * width], refs[count * width:]
        program = pl.program_id(0)
        leaf = jnp.sum((table_ref[...] <= program).astype(jnp.int32))
        chunk = program - jnp.where(leaf == 0, 0, table_ref[jnp.maximum(leaf - 1, 0)])

        def mapped(group: int):
            def run():
                if whole[group]:
                    mask, window = None, (chunk, pl.ds(0, LEAF_CHUNK))
                else:
                    start = chunk * LEAF_CHUNK
                    mask = start + jnp.arange(LEAF_CHUNK) < sizes[group]
                    window = (pl.ds(start, LEAF_CHUNK),)
                tiles = [triton.load(ref.at[window], mask=mask, other=None if mask is None else 0)
                         for ref in given[group * width:(group + 1) * width]]
                own = [ref[group, at] for ref in scalars_refs for at in range(scalars.shape[1])]
                outs = transform(*tiles, *own, *(ref[0] for ref in call_refs))
                for ref, value in zip(written[group * len(dtypes):(group + 1) * len(dtypes)], outs,
                                      strict=True):
                    triton.store(ref.at[window], value.astype(ref.dtype), mask=mask)
                if partial is not None:
                    term = partial(*tiles, *outs).astype(jnp.float32)
                    summed = jnp.sum(term if mask is None else jnp.where(mask, term, 0.0))
                    written[-1][pl.ds(program, 1)] = summed[None]
            return run

        lax.switch(leaf, [mapped(group) for group in range(count)])

    params = triton.CompilerParams(num_warps=_warps(), num_stages=1)
    operands = (table, *held, *called, *flat)
    made = launches.pallas_call(entry, name=name, grid=(sum(chunks),), out_shape=tuple(out_type),
                                interpret=interpret, compiler_params=params, input_output_aliases=aliased,
                                cost_estimate=_no_products(operands, out_type))(*operands)
    mapped_out = [tuple(made[group * len(dtypes) + at].reshape(groups[group][0].shape)
                        for at in range(len(dtypes))) for group in range(count)]
    if partial is None:
        return mapped_out, None
    # Each leaf's partial its own chunks' sum.
    return mapped_out, jnp.stack([made[-1][start:stop].sum()
                                  for start, stop in itertools.pairwise(starts)])


PARTED = ("rows", "values")
"""How an operand of a row reduction holds a row's parts (`reduce_rows`' `parted`): their columns side by side
(`[rows, parts * width]`, 'rows') or a value a row a part (`[rows, parts]`, 'values')."""


def _spread(array, size: int, width: int, role: str | None = None,
            parts: int = 1) -> tuple[int, bool, bool]:
    """How a row reduction over `size` rows `width` wide reads `array` (`reduce_rows`): `(n, scalar, parted)`,
    each of its rows `n` consecutive rows', `scalar` where it holds one value a row (`[size // n]`), else the
    row's own columns (`[size // n, width]`); `parted` where its `role` (`PARTED`) says it holds a row's
    `parts`, its columns side by side (`[size // n, parts * width]`) or a value a row a part (`[size // n,
    parts]`, `scalar` too), as its caller states, never read off its shape; `(1, False, False)` for None."""
    if array is None:
        return 1, False, False
    if role is not None and role not in PARTED:
        raise ValueError(f"an operand's parts lie as one of {PARTED}, not {role!r}")
    held = array.shape[0] if array.ndim in (1, 2) else 0
    columns = width if role is None else parts * width if role == "rows" else parts
    if (not held or size % held or (array.ndim == 2 and array.shape[1] != columns)
            or (role is not None and array.ndim != 2)):
        raise ValueError(f"a row operand of shape {array.shape} spreads over none of {size} rows {width} "
                         f"wide as {role or 'a row'}: its rows divide them, each a row's columns, its "
                         f"{parts} parts' or one value a row (a part)")
    return size // held, array.ndim == 1 or role == "values", role is not None


def _laid_rows(arrays: list, roles: tuple[str | None, ...], parts: int,
               formed: tuple[Callable, int] | None) -> tuple[jax.Array, str | None]:
    """The operand a row reduction's rows and each part's width are read from (`reduce_rows`), and its role:
    its first, a row's parts side by side where it states parts; a formed operand's (`formed`) first side
    holding a stream's parts side by side, else its first holding a row's own columns."""
    sides = 0 if formed is None else formed[1]
    if len(roles) != len(arrays) or (
            formed is None and roles[0] != "rows" and (parts != 1 or any(roles))) or (
            formed is not None and (parts < 1 or not 0 < sides <= len(arrays))):
        raise ValueError(f"a row reduction of {parts} parts states each operand's role, its first's 'rows' "
                         f"(or a formed operand's {sides} sides, of parts): {roles}")
    if formed is None:
        return arrays[0], "rows"
    lying = [(array, role) for array, role in zip(arrays[:sides], roles, strict=False)
             if array is not None and array.ndim == 2 and role != "values"]
    if not lying:
        raise ValueError(f"a formed operand's sides {roles[:sides]} hold no row's columns to form its rows "
                         "from")
    return next((each for each in lying if each[1] == "rows"), lying[0])


@dataclasses.dataclass(frozen=True)
class Parted:
    """A row reduction's output of a row's `parts` side by side (`reduce_rows`' `parts`): `[rows, parts *
    width]` of `dtype`, `finish` giving its value a tuple of a tile a part."""

    dtype: Any


@dataclasses.dataclass(frozen=True)
class Along:
    """An output of sums a row reduction's map holds along each of its rows (`reduce_rows`' `along`): `count`
    of `finish`'s summands a row, each summed in fp32 over the row's tiles and rounded once to `dtype` as the
    map writes its row, side by side `[rows, count]` (a value a row a part: each stream's weight's
    cotangent), or one a row `[rows]` where `count` is None (an injection's cotangent)."""

    dtype: Any = jnp.float32
    count: int | None = None

    @property
    def summands(self) -> int:
        """The summands of `finish` it sums."""
        return 1 if self.count is None else self.count


def reduce_rows(operands: tuple, terms: Callable, finish: Callable, *, name: str, dtypes: tuple,
                interpret: bool, weight=None, statistics=None, row_block: int | None = None,
                warps: int | None = None, programs: int | None = None, mosaic: bool = True,
                along: tuple[Along, ...] = (), grouped: bool = False,
                parts: int = 1, parted: tuple[str | None, ...] = (),
                formed: tuple[Callable, int] | None = None):
    """Reduce each row and map the result back over its columns.

    For each tile, terms(*operands, weight=..., statistic=..., mask=...) returns the fp32
    summands and a carry. finish(carry, sums) returns the row outputs followed by one saved
    statistic per row, or in reverse the weight-gradient contributions, and with `along` (`Along`) its
    outputs' tiles of summands more, each row's summed over its tiles as the map writes them, a value a row
    or several side by side in each's dtype (a reduction of the mapped rows: an injection's cotangent, of
    the input's; each stream's weight's). Each reverse program
    owns one residue of a periodic weight and writes one row of fp32 partials. `mosaic`, whether the hooks
    lower on Mosaic GPU (`warpgroups`). With `grouped`, hooks also take flattened rows with the
    statistic spread over each row and the weight repeated for each.

    The first operand holds every row. Another may hold fewer, each of its rows the next rows' in turn
    (`[rows // n, width]`: a branch every group of `n` rows of a grouped stream adds), or one value a row
    (`[rows // n]`), spread along it (`_spread`): each read where its row is, never materialized whole.
    With `parted`, each operand's role among a row's `parts` (`PARTED`, None for none, as the caller states
    it): the first's 'rows', its `parts` side by side (`[rows, parts * width]`: a token's streams), as
    another's may be, or 'values', a value a row a part (`[rows, parts]`), each read as a tuple of a tile (a
    value) a part; an output `Parted` is written alike, `finish` giving its value a tile a part.

    With `formed`, `(fn, count)`, the first operand is formed in the kernel, never read: the first `count`
    operands are its sides, each read as its role in `parted` says (a stream's parts, a value a row a part,
    a row's own tile or value), and `fn(*their reads)` gives the formed operand's `parts` tiles (a
    hyper-connection's mixed streams, formed from the streams it mixes), which `terms` takes as its first
    argument in their place, at each tile a phase reads: formed again where the map reads the row back, its
    sides staged as a source's are, so it is written to memory only where `finish` writes it.
    """
    *arrays, weight, statistics = varied_alike((*operands, weight, statistics))
    roles = parted or (None,) * len(arrays)
    x, role = _laid_rows(arrays, roles, parts, formed)
    size, width = x.shape[0], x.shape[1] // parts if role == "rows" else x.shape[1]
    spread = tuple(_spread(array, size, width, role, parts)
                   for array, role in zip(arrays, roles, strict=True))
    # The operands a row's tiles read, whose rows a program stages (a parted one's parts side by side); a
    # value a row is read alone.
    rowed = [(array, parts if parted else 1)
             for array, (_, scalar, parted) in zip(arrays, spread, strict=True)
             if array is not None and not scalar]
    reverse = statistics is not None
    partial = reverse and weight is not None
    period = weight.shape[0] if weight is not None and weight.ndim == 2 else 1
    target = _target()
    # A parted operand's tiles, and a parted output's, live a part each.
    held = sum(parts if parted else 1 for array, (_, scalar, parted) in zip(arrays, spread, strict=True)
               if array is not None and not scalar) + (parts if formed is not None else 0)
    live = held + sum(parts if isinstance(dt, Parted) else dt is not None for dt in (weight, *dtypes)) + int(
        partial) + int(reverse)
    capacity = _capacity(target, live)
    height = row_block or max(1, min(capacity, scan.THREADS) // pl.next_power_of_2(width))
    threads = _warps() if warps is None else warps
    if (grouped and height > 1 and threads == _warps() and not along and formed is None and parts == 1
            and all(entry == (1, False, False) for entry in spread)
            and height == grouped_height(target, size, width, period, x.dtype, mosaic=mosaic,
                                         interpret=interpret)):
        return _grouped_reduce_rows(
            arrays, weight, statistics, terms, finish, name=name, dtypes=dtypes, interpret=interpret,
            size=size, width=width, height=height, live=live, asked=programs if reverse else None)
    groups = pl.cdiv(size, height * period)
    one_row = height == 1 and threads == _warps()
    if reverse:
        # A stated grid launched whole (programs past the rows walk none, their partials zero); the rows
        # bound a derived count alone (row 17622).
        groups = programs if programs else min(groups, target.multiprocessors or 1)
    asked = programs if reverse else None
    # A warpgroup's launch, where it walks the rows (one a step) at the warps a caller asks (another count a
    # masked launch's: a spill's relief).
    warpgroup = one_row and whole_programs(target, size, width, period, groups, mosaic=mosaic) is not None
    columns, direct, scratch, staged, paired, staged_partial = _reduction_layout(
        target, rowed, width, capacity // height, warpgroup=warpgroup,
        partial=partial, pair=not (interpret or reverse or along))
    if direct:
        groups = _wave(target, size, width, period, columns, live, scratch, paired=paired,
                       asked=asked, mosaic=mosaic)
    count = groups * period
    # A warpgroup's programs each walk their residue's rows in turn, the first ones a row more where they
    # take them unevenly (`_Reduction.uneven`): one wave whatever the rows' count.
    trips = pl.cdiv(size // period, groups) if direct else pl.cdiv(size, count * height)
    uneven = direct and (size // period) % groups != 0
    m, joined = outputs.axis(x, 0), outputs.axis(x, 1)
    n = joined.sized(width)
    # A parted output a row's parts side by side, as a stream side lies, else sized so from a row's columns.
    joined = joined if role == "rows" else joined.sized(parts * width)
    side = (outputs.output(jnp.float32, m.sized(count), n) if partial else
            None if reverse else outputs.output(jnp.float32, m))
    out_type = (*(None if dt is None else outputs.output(dt.dtype, m, joined) if isinstance(dt, Parted)
                  else outputs.output(dt, m, n) for dt in dtypes),
                *(outputs.output(each.dtype, m) if each.count is None
                  else outputs.output(each.dtype, m, each.count) for each in along),
                side)
    entry = _Reduction(size, width, height, columns, groups, period, trips, direct, terms, finish,
                       staged=staged, scratched=len(scratch),
                       paired=paired, spread=spread, along=along, parts=parts, formed=formed,
                       uneven=uneven, staged_partial=staged_partial)
    args = (*arrays, weight, statistics)
    body = functools.partial(entry.run, len(arrays))
    if direct:
        # Its steps every row's, a pair's CTAs each its half (each a marked step, `_Reduction.run`), its
        # longest program's its trips: the walk's work as emission counts it, not a row a program (17654).
        stated = walked_rows(size * (2 if paired else 1), trips)
        return _warpgroup(body, args, out_type, name=name, grid=(count,), width=columns, vectors=live,
                          interpret=interpret, scratch=scratch, cluster=2 if paired else 1, stated=stated)
    return _masked(body, args, out_type, grid=(count,), name=name, warps=threads, interpret=interpret)


def _reduction_layout(target, rowed, width, capacity, *, warpgroup, partial, pair
                      ) -> tuple[int, bool, tuple, int, bool, bool]:
    """Choose a tile and the storage carrying its source rows through the reduction."""
    columns = min(pl.next_power_of_2(width), max(scan.THREADS, capacity))
    if warpgroup and (tile := _dividing(width, columns)) is not None:
        scratch, staged, paired, buffered = _reduction_scratch(
            target, rowed, width, tile, partial=partial, pair=pair)
        return tile, True, scratch, staged, paired, buffered
    return _power_tile(columns), False, (), 0, False, False


def rereads_row(target, source: jax.ShapeDtypeStruct, *, weighted: bool) -> bool:
    """Does a plain forward normalization have to load its input twice?
    A single tile keeps it in registers, and staged tiles replay shared memory."""
    count, width = source.shape
    direct = whole_programs(target, count, width, 1, 1, mosaic=True) is not None
    columns, _, _, staged, *_ = _reduction_layout(
        target, ((source, 1),), width, _capacity(target, 2 + weighted),
        warpgroup=direct, partial=False, pair=True)
    return columns < width and not staged


def _reduction_scratch(target, rowed, width, columns, *, partial: bool, pair: bool):
    """Stage the source rows between passes, and the weight partial between steps, where
    they fit. A wide forward without side reductions may split the row across two CTAs."""
    if width == columns:
        return (), 0, False, False
    family = bundles.of(target.generation, jnp.bfloat16, scoped=True)
    scratch = tuple(staged_row(width * n, a.dtype) for a, n in rowed)
    if not _fits(family, target, scratch):
        if pair and width % (2 * columns) == 0 and target.architecture.cluster >= 2:
            halves = (*(staged_row(width // 2 * n, a.dtype) for a, n in rowed),
                      *across.pair_totaling(PAIRED_TILE).values())
            if _fits(family, target, halves):
                return halves, len(rowed), True, False
        scratch = ()
    if partial:
        buffered = (*scratch, staged_row(width, jnp.float32))
        if _fits(family, target, buffered):
            return buffered, len(scratch), False, True
    return scratch, len(scratch), False, False


def grouped_height(target, size: int, width: int, period: int, dtype, *, mosaic: bool,
                   interpret: bool) -> int | None:
    """Rows reduced together with warp shuffles. Each lane loads up to a 128-bit vector, and
    each row must fit within a warp. The rows of a block share one weight vector."""
    # Interpreted executables are serializable only on the masked interpreter. Use the GPU
    # simulator's callbacks for an explicitly requested GPU interpretation. A later mesh
    # context looking up a stored host key cannot change the interpreter of that call.
    if interpret and generation.assumption() is None:
        return None
    if period != 1 or not size or not width or width & (width - 1) or not warpgroups(target, mosaic):
        return None
    packed = scan.THREADS * copies.ROW_BYTES // jnp.dtype(dtype).itemsize
    height = min(packed // width, scan.THREADS)
    if height < scan.THREADS // target.multiprocessor.warp_threads or height * width < scan.THREADS:
        return None
    return height


def _grouped_reduce_rows(arrays: list, weight, statistics, terms: Callable, finish: Callable, *, name: str,
                         dtypes: tuple, interpret: bool, size: int, width: int, height: int, live: int,
                         asked: int | None):
    """Multi-row persistent Mosaic GPU `reduce_rows` for narrow power-of-two rows (`grouped_height`): packs
    `height` rows into one `scan.blocked(height * width)` 128-bit vector per step, reduces each row via
    warp-shuffle `scan.grouped_summed` (zero SMEM, zero barriers), and accumulates weight gradients in
    registers before one final SMEM group reduction."""
    target = _target()
    blocks, total, group = pl.cdiv(size, height), height * width, scan.THREADS // height
    reverse = statistics is not None
    partial = reverse and weight is not None
    scratch = (gpu.SMEM((total,), jnp.float32),) if partial else ()
    groups = _wave(target, blocks, total, 1, total, live, scratch, paired=False, asked=asked, mosaic=True)
    trips = pl.cdiv(blocks, groups)
    x = arrays[0]
    m, n_flat = outputs.axis(x, 0), outputs.axis(x, 1)
    side = (outputs.output(jnp.float32, m.sized(groups), width) if partial else
            None if reverse else outputs.output(jnp.float32, m))
    out_type = (*(None if dt is None else outputs.output(dt, m, n_flat) for dt in dtypes), side)
    n_inputs = len(arrays)

    def entry(*refs):
        sources, scale, saved = refs[:n_inputs], refs[n_inputs], refs[n_inputs + 1]
        *written, extra = refs[n_inputs + 2:len(refs) - len(scratch)]
        index = lax.axis_index("rows")
        weights = None if scale is None else scan.tiled_vector(scale, height, interpret=interpret)

        def step(i, accumulated):
            block_idx = row_step(i) * groups + index
            def read(ref):
                return None if ref is None else scan.grouped_load(
                    ref, block_idx, height, total, interpret=interpret)
            mask = (True if size % height == 0 else gpu.layout_cast(
                jnp.arange(total) < (size - block_idx * height) * width, scan.blocked(total)))
            vals, carry = terms(*map(read, sources), weight=weights, statistic=read(saved), mask=mask)
            summed = scan.grouped_summed(vals, group, interpret=interpret)
            outs, other = finish(carry, summed)
            for out_ref, value in zip(written, outs, strict=True):
                if out_ref is not None:
                    scan.grouped_store(out_ref, block_idx, value, height, interpret=interpret)
            if saved is None:
                scan.grouped_store(extra, block_idx, other, height, interpret=interpret)
                return accumulated
            if not partial:
                return accumulated
            if size % height:
                other = jnp.where(mask, other, jnp.zeros_like(other))
            return accumulated + other

        initial = (gpu.layout_cast(jnp.zeros(total, jnp.float32), scan.blocked(total)) if partial else None)
        whole, rest = divmod(blocks, groups)
        walks = whole + (index < rest).astype(jnp.int32) if rest else whole
        final = step(0, initial) if blocks == groups else lax.fori_loop(0, walks, step, initial)
        if final is not None:
            scan.grouped_reduce_partial(final, refs[-1], extra, index, height, width, interpret=interpret)

    stated = walked_rows(blocks, trips)
    scale = None if weight is None else weight.reshape(width)
    saved = None if statistics is None else statistics.reshape(size)
    return _warpgroup(entry, (*arrays, scale, saved), out_type, name=name, grid=(groups,),
                      width=total, vectors=live, interpret=interpret, scratch=scratch, stated=stated)


def row_step(index):
    """A persistent row walk's step index through the walk-step mark (`mosaic.step_index`), so emission counts
    its loop's trip as one step of the launch's stated steps (`walked_rows`); a trip of one walks no loop, its
    index as given (row 17623)."""
    return index if isinstance(index, int) else mosaic.step_index(index)


def walked_rows(steps: int, longest: int) -> "cost.Stated":
    """A persistent row walk's launch cost statement: every program's row steps (`row_step`) summed, and its
    longest program's: the work emission counts a step, times the walk's own steps, not a row a program."""
    return cost.Stated(steps, longest=longest)


def _wave(target, size: int, width: int, period: int, columns: int, live: int, scratch: tuple, *,
          paired: bool, asked: int | None, mosaic: bool) -> int:
    """A warpgroup row walk's programs a residue of `period`: those its device holds at once, one wave, each
    reading its weight row once and walking its residue's rows (`_Reduction.run`), at most as many as they
    are: the device's CTA slots (`held_programs`), then a pair's two CTAs a program each (a pair staging half
    of a 65536-wide row's 128 KiB holds one CTA a multiprocessor: half its multiprocessors' programs), a
    residue's share of them; a reverse's grid its config states (`asked`, row 17622: a pinned 1024 clamped to
    one wave changed its partial sums' order unreported), a whole walk's of it."""
    if asked is not None:
        # A grid a config states (a pin's, a tuner's measured one) launches as stated, the walk taking it
        # (`whole_programs` of as many as the rows hold): its programs past the rows walk none.
        assert whole_programs(target, size, width, period, asked, mosaic=mosaic) is not None
        return asked
    slots = (target.multiprocessors or 1) * max(1, held_programs(target, columns, live, scratch=scratch))
    most = max(1, slots // (2 if paired else 1) // period)
    found = whole_programs(target, size, width, period, most, mosaic=mosaic)
    assert found is not None  # a warpgroup walk's (`reduce_rows`' `warpgroup`)
    return found


PAIRED_TILE = (64, 8)
"""The tile a row's sum crosses a CTA pair in (`across.total_across_pair`): a warpgroup's smallest tile in
the product layout distributed shared memory stores move whole (64 rows of 8 fp32 columns, 2 KiB)."""


def whole_programs(target, size: int, width: int, period: int, most: int, *, mosaic: bool) -> int | None:
    """The programs a residue of `period` at which `reduce_rows` walks `size` rows of `width` on the
    warpgroup, a row a step at the default warps: `most`, at most the residue's rows (a decode's few, a
    program each); on a warpgroup launch of `target` (`warpgroups`), a tile of `scan.THREADS` columns times
    a vector width dividing the row (`_dividing`), every residue's rows as many; None where it walks none.
    The one statement of that walk's eligibility, which a caller choosing its warps reads (a norm's
    reverse)."""
    if not (warpgroups(target, mosaic) and width % scan.THREADS == 0 and size % period == 0 and size):
        return None
    return max(1, min(most, size // period))


def _dividing(width: int, most: int) -> int | None:
    """Widest whole warpgroup tile within the register budget. The strided layout
    requires an equal vector per thread, including non-power-of-two vectors."""
    vectors = min(width, most) // scan.THREADS
    return next((n * scan.THREADS for n in range(vectors, 0, -1) if width % (n * scan.THREADS) == 0), None)


def pointwise_columns(width: int, most: int, *, mosaic: bool = True) -> int | None:
    """A whole warpgroup tile for one row of a pointwise operation, within its register budget."""
    return _dividing(width, most) if warpgroups(_target(), mosaic) else None


def staged_row(width: int, dtype):
    """A row of a source a warpgroup's reduction stages whole in shared memory (`reduce_rows`)."""
    return gpu.SMEM((1, width), dtype)


def _fits(family, target, scratch: tuple) -> bool:
    """Whether `scratch` (staged rows, a pair's buffers and barriers) fits one program's shared memory
    beside a warpgroup's reduction scratch, aligned as the launch allocates it."""
    reduction = scan.THREADS * jnp.dtype(jnp.float32).itemsize
    held = resources.shared_bytes(family, resources.Scope(program=scratch))
    return held + resources.allocated(reduction) <= targets.shared_budget(target)


def _staged_load(source, held, staging: bool, layout):
    """Each lane stages only the elements it reads back, requiring no barrier between passes."""
    value = gpu.load(source if held is None or staging else held, layout=layout, optimized=False)
    if held is not None and staging:
        scan.owned_store(held, value)
    return value


@dataclasses.dataclass(frozen=True)
class _Reduction:
    """One program visits the rows of one residue in order and owns one partial row. A row of several
    tiles a warpgroup reduces (`staged` sources, in shared memory) is read from device memory once: its sum
    stages each tile it reads, its map reads them back. A `paired` program is a CTA pair, each CTA its half
    of each row's tiles, the halves' sums totaled across the pair (`across.total_across_pair`); `scratched`,
    the launch's scratch refs past its outputs; `spread`, how each source is read along the rows
    (`_spread`); `along`, the outputs of the sums of its mapped rows `finish` states beside its outputs
    (`Along`), each written a value a row or several."""

    size: int
    width: int
    height: int
    columns: int
    groups: int
    period: int
    trips: int
    direct: bool
    terms: Callable
    finish: Callable
    spread: tuple[tuple[int, bool, bool], ...]
    staged: int = 0
    scratched: int = 0
    paired: bool = False
    along: tuple[Along, ...] = ()
    parts: int = 1
    formed: tuple[Callable, int] | None = None
    uneven: bool = False
    """Whether a warpgroup's programs walk their residue's rows unevenly: each its own count of them, the
    first ones a row more, its loop's bound the program's own (every thread of it, and a pair's CTAs, alike),
    so no program walks a row another does (`run`)."""
    staged_partial: bool = False
    """Whether multi-tile reverse weight-gradient partials accumulate in SMEM (`_HeldRows`) and flush once."""

    def span(self, start) -> _Span:
        """The tile of a row's columns from `start` (`_Span`)."""
        return _Span.of(self.direct, start, self.columns, self.width)

    def summed(self, values, mask):
        """A tile's summands summed along each of its rows in fp32, its masked columns none."""
        if mask is None:
            return jnp.sum(values, dtype=jnp.float32)[None]
        return jnp.sum(jnp.where(mask, values, 0), axis=1, dtype=jnp.float32)

    def tile(self, sources, scale, saved, row, residue, c, stages=None, staging: bool = False,
             held_from: jax.Array | int = 0, weights=None):
        start = c * self.columns
        span = self.span(start)
        if self.direct:
            # Keep the hook's [1, columns] tile at both boundaries. Reshaping each blocked
            # input to add a row exhausted Mosaic's layout search on a norm's reverse.
            at, mask = (pl.ds(row, 1), span.place), None
            statistic = None if saved is None else saved[row][None]
        else:
            at = row[:, None], span.place[None, :]
            mask = (at[0] < self.size) & span.mask[None, :]
            statistic = None if saved is None else triton.load(saved.at[row], mask=row < self.size, other=1)

        def loaded(ref, place, stage, column: int | jax.Array):
            # A warpgroup's tile of `ref` at `place`, staged at `column` of `stage` where it is given: each
            # thread writes its own elements and reads them back, no barrier between them.
            layout = gpu.Layout.WG_STRIDED((1, self.columns), vec_size=self.columns // scan.THREADS)
            held = None if stage is None else stage.at[pl.ds(0, 1), pl.ds(column, self.columns)]
            return _staged_load(ref.at[place], held, staging, layout)

        def read(ref, stage, spread):
            if ref is None:
                return None
            rows, scalar, parted = spread
            if parted:
                # Each part's own value a row, or its own columns, read as a source's are.
                return tuple(read_part(ref, stage, rows, scalar, part) for part in range(self.parts))
            if scalar:
                # One value a row, read as the row's statistic is and spread along its tile.
                value = (ref[row // rows][None] if self.direct
                         else triton.load(ref.at[row // rows], mask=row < self.size, other=0))
                return value.astype(jnp.float32)[:, None]
            # A source of fewer rows read at the row each of its rows serves.
            place = (at if rows == 1 else (pl.ds(row // rows, 1), at[1]) if self.direct
                     else (at[0] // rows, at[1]))
            if self.direct:
                value = loaded(ref, place, stage, start - held_from)
            else:
                value = triton.load(ref.at[place], mask=mask, other=0)
            return value.astype(jnp.float32)

        def read_part(ref, stage, rows, scalar, part):
            if scalar:
                value = (ref[row // rows, part][None] if self.direct
                         else triton.load(ref.at[row // rows, part], mask=row < self.size, other=0))
                return value.astype(jnp.float32)[:, None]
            shift = part * self.width
            if self.direct:
                place = (pl.ds(row // rows, 1), pl.ds(start + shift, self.columns))
                # Its stage the row's parts side by side, each the columns its program walks.
                walked = 0 if stage is None else stage.shape[1] // self.parts
                return loaded(ref, place, stage, part * walked + start - held_from).astype(jnp.float32)
            shifted = (start + shift + jnp.arange(self.columns))[None, :]
            return triton.load(ref.at[row[:, None] // rows, shifted], mask=mask, other=0).astype(jnp.float32)

        given = iter(stages or ())
        held_stages = [None if ref is None or scalar or not stages else next(given)
                       for ref, (_, scalar, _) in zip(sources, self.spread, strict=True)]
        if weights is None and scale is not None:
            weight_row = None if len(scale.shape) == 1 else residue
            weights = span.load(scale, weight_row).astype(jnp.float32)
        reads = tuple(map(read, sources, held_stages, self.spread))
        if self.formed is not None:
            # The formed operand's parts from its sides' reads, in fp32 as a read source is.
            form, sides = self.formed
            made = tuple(each.astype(jnp.float32) for each in form(*reads[:sides]))
            if len(made) != self.parts:
                raise ValueError(f"a formed operand gives {len(made)} tiles of its {self.parts} parts")
            reads = (made, *reads[sides:])
        values, carry = self.terms(*reads, weight=weights, statistic=statistic,
                                   mask=True if mask is None else mask)
        return self.summed(values, mask), carry, start, at, mask

    def held_weights(self, scale, saved, residue, steps: int):
        """A forward's weight row where its row is one tile, read once a program, its every row its own;
        None elsewhere (a reverse's registers hold its gradient's partial row beside it instead: held across
        its rows, the weight spilled a 2048-wide gated norm's reverse at its 128)."""
        if scale is None or steps != 1 or saved is not None:
            return None
        return self.span(0).load(scale, None if len(scale.shape) == 1 else residue).astype(jnp.float32)

    def wrote_along(self, alongs, sums, row) -> None:
        """The map's sums along a row (`along`) written at it: each rounded once to its output's dtype, at
        its row (and its place among the row's)."""
        sums = iter(sums)
        for out, each in zip(alongs, self.along, strict=True):
            for place in ((row,) if each.count is None else ((row, k) for k in range(each.count))):
                value = next(sums).astype(out.dtype)
                if self.direct:
                    out[place] = value[0]
                else:
                    triton.store(out.at[place], value, mask=row < self.size)

    def wrote_statistic(self, extra, row, statistic, rank) -> None:
        """A forward's saved statistic (`finish`'s) written once at its row: a pair's two CTAs hold it alike,
        its leader writes it."""
        if self.direct and self.paired:
            @pl.when(rank == 0)
            def leader_writes():
                extra[row] = statistic[0]
        elif self.direct:
            extra[row] = statistic[0]
        else:
            triton.store(extra.at[row], statistic, mask=row < self.size)

    def walks(self, group):
        """The trips a program of `group` walks: its residue's rows' share of the programs', the first
        `rest` a row more on an uneven walk (a bound uniform across the program and its pair)."""
        if not self.uneven:
            return self.trips
        whole, rest = divmod(self.size // self.period, self.groups)
        return whole + (group < rest).astype(jnp.int32)

    def buffers(self, scratch, steps):
        """Source rows followed by the pair's exchanges or the reverse's weight partial."""
        rest = scratch[self.staged:]
        totaling = dict(zip(across.pair_totaling(PAIRED_TILE), rest, strict=True)) if self.paired else None
        partial = _HeldRows(rest[0], self.columns, steps) if self.staged_partial else None
        return scratch[:self.staged] or None, totaling, partial

    def run(self, inputs, *refs):
        *sources, scale, saved = refs[:inputs + 2]
        *written, extra = refs[inputs + 2:len(refs) - self.scratched]
        cut = len(written) - len(self.along)
        destinations, alongs = written[:cut], written[cut:]
        index = lax.axis_index("rows") if self.direct else pl.program_id(0)
        group, residue = index // self.period, index % self.period
        steps = pl.cdiv(self.width, self.columns)
        partial = saved is not None and scale is not None
        stages, totaling, held_partial = self.buffers(refs[len(refs) - self.scratched:], steps)
        # A pair's CTA walks its half of each row's tiles, staged from the half's first column.
        rank = lax.axis_index(rings.CLUSTER) if self.paired else 0
        # Its tiles' count static whatever its rank, its first tile its own: a loop of the CTA's own trips,
        # which emission counts each (a rank's bounds left the count one trip, row 17654).
        walked = steps // 2 if self.paired else steps
        lo = rank * walked if self.paired else 0
        held_from = lo * self.columns

        weights = self.held_weights(scale, saved, residue, steps)

        def step(i, accumulated):
            # A row a walk step (`mosaic.step_index`): emission counts the loop's trip as one, the launch's
            # stated steps the rows.
            # A trip of one walks no loop: its row the program's alone, no step to mark.
            i = row_step(i) if self.direct else i
            first = (i * self.groups + group) * self.height * self.period + residue
            row = first if self.direct else first + jnp.arange(self.height) * self.period
            tile = functools.partial(self.tile, sources, scale, saved, row, residue, stages=stages,
                                     held_from=held_from, weights=weights)
            single = tile(0) if steps == 1 else None
            total = (single[0] if single is not None else lax.fori_loop(
                0, walked, lambda c, a: a + tile(lo + c, staging=True)[0],
                jnp.zeros((self.height,), jnp.float32)))
            if totaling is not None:
                # The pair's halves' sums, each spread over a tile a store across the pair moves whole.
                spread = gpu.layout_cast(jnp.full(PAIRED_TILE, total[0], jnp.float32), gpu.Layout.WGMMA)
                total = jnp.max(across.total_across_pair(spread, totaling))[None]

            def store(c, carried):
                held, sums, _ = carried
                _, carry, start, at, mask = single if single is not None else tile(c)
                values, other, *mapped = self.finish(carry, total)
                sums = tuple(s + self.summed(each, mask) for s, each in zip(sums, *mapped, strict=True))

                def outputs() -> None:
                    for out, value in zip(destinations, values, strict=True):
                        # A parted output's tile a part, each at its part's own columns.
                        for part, each in (enumerate(value) if isinstance(value, tuple) else ((0, value),)):
                            if out is None:
                                continue
                            shift = part * self.width
                            columns = (pl.ds(start + shift, self.columns) if self.direct
                                       else (start + shift + jnp.arange(self.columns))[None, :])
                            place = (at[0], columns) if part else at
                            if self.direct:
                                scan.owned_store(out.at[place], each.astype(out.dtype))
                            else:
                                triton.store(out.at[place], each.astype(out.dtype), mask=mask)

                outputs()
                if saved is None:
                    # A forward's statistic a row's, alike at every tile: carried out, written once a row.
                    return held, sums, other.astype(jnp.float32)
                if partial:
                    contribution = other if mask is None else jnp.where(mask, other, 0)
                    if single is not None:
                        return held + (contribution[0] if self.direct else contribution), sums, None
                    if held_partial is not None:
                        held_partial.added(0, c, contribution[0])
                    else:
                        span = self.span(start)
                        update = contribution[0] if self.direct else contribution.sum(axis=0)
                        span.store(extra, index, span.load(extra, index) + update)
                return held, sums, None

            summands = sum(each.summands for each in self.along)
            started = (accumulated, tuple(jnp.zeros((self.height,), jnp.float32) for _ in range(summands)),
                       None if saved is not None else jnp.zeros((self.height,), jnp.float32))
            held, sums, statistic = (store(0, started) if single is not None
                                     else lax.fori_loop(0, walked, lambda c, carried: store(lo + c, carried),
                                                        started))
            if statistic is not None:
                self.wrote_statistic(extra, row, statistic, rank)
            self.wrote_along(alongs, sums, row)
            return held

        if partial and steps > 1:
            if held_partial is not None:
                held_partial.cleared(1)
            else:
                def clear(c, _):
                    self.span(c * self.columns).store(extra, index, jnp.zeros((self.columns,), jnp.float32))
                lax.fori_loop(0, steps, clear, None)
        initial = None
        if partial and steps == 1:
            # The Mosaic store consumes one blocked vector. Carry that vector through
            # every trip, rather than a rank-two value that needs a layout change.
            initial = (gpu.layout_cast(jnp.zeros(self.columns, jnp.float32), scan.blocked(self.columns))
                       if self.direct else jnp.zeros((self.height, self.columns), jnp.float32))
        trips = self.walks(group)
        values = step(0, initial) if isinstance(trips, int) and trips == 1 else lax.fori_loop(
            0, trips, step, initial)
        if initial is not None:
            self.span(0).store(extra, index, values if self.direct else values.sum(axis=0))
        elif held_partial is not None:
            def flush_partial(c, _):
                self.span(c * self.columns).store(extra, index, held_partial.read(0, c))
            lax.fori_loop(0, steps, flush_partial, None)


@dataclasses.dataclass(frozen=True)
class ColumnWalk:
    """What a column walk's body reads and gives (`column_walk`): its `rowed` operands' parts, a row's tiles
    each (`[R, parts * width]`, its parts side by side); its `scalars`' values, a row's own (`[R_a, k]`,
    each of its rows serving `R // R_a` rows in turn); its `tables`' rows, each a column tile the program
    reads once (`[t, width]`); its outputs' parts (`outputs`, `[R, parts * width]` in their dtypes); its
    `sums`, each a value a row a column tile summed from the body's summands; its `accumulated` tables'
    rows (`[t, width]` each), each the program's sum over its rows of the body's contributions; the tiles
    its body `held` of its own beside its outputs (each a column tile of fp32, past its two); and its
    `groups`: the rowed operands' parts, the tables' and accumulated tables' rows and the outputs' parts
    each split into that many equal shares, a program a share (a walk whose parts are independent of one
    another, too many to hold at once), the scalars every share's, and each share's row sums placed in its
    own `[R, groups * tiles, sums]` slice."""

    rowed: tuple[int, ...]
    scalars: tuple[int, ...]
    tables: tuple[int, ...]
    outputs: tuple[tuple[int, Any], ...]
    sums: int
    accumulated: tuple[int, ...]
    held: int = 0
    groups: int = 1
    width: int | None = None

    def __post_init__(self) -> None:
        counts = (*self.rowed, *self.tables, *self.accumulated, *(parts for parts, _ in self.outputs))
        if any(count % self.groups for count in counts):
            raise ValueError(f"a column walk's parts and rows {counts} split into {self.groups} shares "
                             "unevenly")

    def share(self, counts: tuple[int, ...]) -> tuple[int, ...]:
        """`counts` a program's share of them (`groups`)."""
        return tuple(count // self.groups for count in counts)

    @property
    def vectors(self) -> int:
        """The tiles a row's step holds at once, each a column tile of fp32: its share's rowed parts, tables'
        rows, accumulators' rows and outputs' parts, and its body's own (`held`, and two besides)."""
        return (sum(self.share(self.rowed)) + sum(self.share(self.tables)) + sum(self.share(self.accumulated))
                + sum(self.share(tuple(parts for parts, _ in self.outputs))) + self.held + 2)

    def scalars_for(self, *, direct: bool) -> int:
        """Scalar registers held beside tiles: `sum(self.scalars)` on direct Mosaic column walks (which
        store totals in O(1) registers via `scan.store_summed_together`), plus `self.sums` where totals stay
        live across the step (masked Triton walks and `row_walk`)."""
        return sum(self.scalars) + (0 if direct else self.sums)

    @property
    def registers(self) -> int:
        """The scalar registers a column walk holds beside its tiles whatever their width (`scalars_for` on
        the current target's column-walk backend and `width`: direct Mosaic or masked Triton)."""
        return self.scalars_for(direct=direct_columns(self.width))

    @property
    def live(self) -> int:
        """The registers a thread holds at the narrowest tile, a value a tile (`column_tiles`'): its tiles'
        and its scalars'."""
        return self.vectors + self.registers


def direct_columns(width: int | None = None, *, mosaic: bool = True) -> bool:
    """Whether `column_walk` runs the direct Mosaic warpgroup schedule on the current target for `width`
    (`width` None queries target capability alone; a concrete `width` must divide a `scan.THREADS` tile)."""
    return warpgroups(_target(), mosaic) and (width is None or width % scan.THREADS == 0)


def _column_geometry(target, width: int, walk: ColumnWalk, *, size: int,
                     mosaic: bool) -> tuple[bool, int, int]:
    """`(direct, capacity, columns)` for `column_walk`: widest `_dividing` direct Mosaic tile before falling
    back to masked Triton with its full `walk.sums` reservation."""
    if warpgroups(target, mosaic) and size > 0:
        capacity = _capacity(target, walk.vectors, walk.scalars_for(direct=True))
        tile = _dividing(width, capacity)
        if tile is not None:
            return True, capacity, tile
    capacity = _power_tile(_capacity(target, walk.vectors, walk.scalars_for(direct=False)))
    return False, capacity, max(scan.THREADS, min(pl.next_power_of_2(width), capacity))


def column_tiles() -> int:
    """The most fp32 tiles a column walk's step holds in a thread's registers at its narrowest tile (a
    value a thread each, `scan.THREADS` columns): a walk whose `ColumnWalk.live` exceeds them takes its
    operands a part at a time (`dew.nn.kernels.mixed_sources`' groups)."""
    return _held(_target(), scan.THREADS)


class _RowPlan(NamedTuple):
    """A row walk's launch on the call's target (`row_walk`): its column tile, its shared memory (its sums'
    exchange, its accumulated rows, and optional staged source rows), its live vector peak, and the programs
    a multiprocessor holds of it at once."""

    columns: int
    scratch: tuple
    held: int
    vectors: int
    staged: int = 0


def _row_walk_vectors(walk: ColumnWalk, *, fused_outputs: bool = False) -> int:
    """Peak simultaneous fp32 tile vectors in `row_walk`: when `fused_outputs` is True (single-pass
    `finished is None` emitting tile outputs during the reduction walk), reduction `sums` and emitted
    `outputs` are live together (`walk.sums + outputs_v`); otherwise phases are disjoint
    (`max(walk.sums, outputs_v)`), while `accumulated` lives in SMEM (`_HeldRows`; row 18799)."""
    inputs = sum(walk.share(walk.rowed)) + sum(walk.share(walk.tables)) + walk.held + 2
    outputs_v = sum(walk.share(tuple(parts for parts, _ in walk.outputs)))
    return inputs + (walk.sums + outputs_v if fused_outputs else max(walk.sums, outputs_v))


def _row_plan(width: int, walk: ColumnWalk, *, kept: int, mosaic: bool,
              rowed: tuple = (), fused_outputs: bool = False) -> _RowPlan | None:
    """`row_walk`'s launch: the widest warpgroup tile dividing `width` (`_dividing`) whose live tiles fit a
    thread's registers beside its scalars and `kept` values, its scratch, and the programs a multiprocessor
    holds by its registers and its shared memory (`held_programs`); None where no warpgroup walks it."""
    target = _target()
    if not warpgroups(target, mosaic):
        return None
    row_scalars = walk.scalars_for(direct=False) + kept
    peak_vectors = _row_walk_vectors(walk, fused_outputs=fused_outputs)
    capacity = _capacity(target, peak_vectors, row_scalars)
    columns = _dividing(width, capacity)
    if columns is None:
        return None
    rows_summed = sum(walk.accumulated)
    scratch = (*((scan.together_scratch(walk.sums),) if walk.sums else ()),
               *((gpu.SMEM((rows_summed, width), jnp.float32),) if rows_summed else ()))
    held = held_programs(target, columns, peak_vectors, scalars=row_scalars, scratch=scratch)
    if rowed and width > columns and walk.sums and not fused_outputs:
        stages = tuple(staged_row(width * n, a.dtype) for a, n in zip(rowed, walk.rowed, strict=True))
        staged = held_programs(target, columns, peak_vectors, scalars=row_scalars,
                               scratch=(*scratch, *stages))
        # Two passes over the sources become one. Keep at least half the resident walks.
        if staged and 2 * staged >= held:
            return _RowPlan(columns, (*scratch, *stages), staged, peak_vectors, len(stages))
    return _RowPlan(columns, scratch, held, peak_vectors) if held else None


def row_walked(width: int, walk: ColumnWalk, *, kept: int = 0, mosaic: bool = True,
               fused_outputs: bool = False) -> int | None:
    """The columns a row walk's tile (`row_walk`, keeping `kept` values a row) takes on the call's target,
    None where no warpgroup walks it (`_row_plan`): the one admission its launch takes."""
    plan = _row_plan(width, walk, kept=kept, mosaic=mosaic, fused_outputs=fused_outputs)
    return None if plan is None else plan.columns


def _each_tile(tiles: int, body: Callable) -> None:
    """`body(c, None)` over a row's `tiles` column tiles: its one tile's alone, a loop of them past one."""
    if tiles == 1:
        body(0, None)
    else:
        lax.fori_loop(0, tiles, body, None)


@dataclasses.dataclass(frozen=True)
class _HeldRows:
    """A row walk's accumulated rows (`ColumnWalk.accumulated`) in shared memory (`held`, `[rows, width]`
    fp32), each its program's sum so far over its rows, each thread its own positions of a tile (no
    barrier): cleared before the walk, a row's contributions added a tile at a time, written to their
    partials' rows once it ends."""

    held: Any
    columns: int
    tiles: int

    def at(self, t: int, c):
        return self.held.at[t, pl.ds(c * self.columns, self.columns)]

    def read(self, t: int, c) -> jax.Array:
        return gpu.load(self.at(t, c), layout=scan.blocked(self.columns), optimized=False)

    def cleared(self, rows: int) -> None:
        def clear(c, _) -> None:
            zero = gpu.layout_cast(jnp.zeros(self.columns, jnp.float32), scan.blocked(self.columns))
            for t in range(rows):
                scan.owned_store(self.at(t, c), zero)

        _each_tile(self.tiles, clear)

    def added(self, t: int, c, contribution) -> None:
        scan.owned_store(self.at(t, c), self.read(t, c) + contribution)

    def written(self, slots: list, program) -> None:
        def write(c, _) -> None:
            for t, (out, place) in enumerate(slots):
                at = out.at[program, place, pl.ds(c * self.columns, self.columns)]
                scan.owned_store(at, self.read(t, c))

        _each_tile(self.tiles, write)


class RowWalked(NamedTuple):
    """A row walk's results (`row_walk`): its outputs (a tuple), each accumulated table's partials `[G, t,
    width]` (a program's each; a tuple), its kept values `[G, count]` (a program's sums) and its noted values
    `[R, count]` (a row's own), each None where it keeps or notes none."""

    outputs: tuple
    partials: tuple
    kept: jax.Array | None
    noted: jax.Array | None


def _row_outputs(rowed: tuple, weighted: tuple[jax.Array, tuple[jax.Array, ...]] | None,
                 walk: ColumnWalk, width: int, programs: int, kept: int, noted: int) -> tuple:
    """A row walk's outputs' types: its tiles' outputs (`walk.outputs`), each accumulated table's programs'
    partials, its kept values a program's and its noted values a row's, fp32."""
    if rowed:
        m, col = outputs.axis(rowed[0], 0), outputs.axis(rowed[0], 1)
    else:
        assert weighted is not None
        m, col = outputs.axis(weighted[0], 0), outputs.axis(weighted[1][0], 1)
    return (*(outputs.output(dtype, m, col.sized(parts * width))
              for parts, dtype in walk.outputs),
            *(outputs.output(jnp.float32, programs, count, width) for count in walk.accumulated),
            *((outputs.output(jnp.float32, programs, kept),) if kept else ()),
            *((outputs.output(jnp.float32, m, noted),) if noted else ()))


class _RowRefs(NamedTuple):
    """Unpacked Pallas refs for one `row_walk` launch."""

    sources: tuple
    given: tuple
    weighted: tuple
    written: tuple
    partials: tuple
    kept: Any
    noted: Any
    exchanged: Any
    summing: tuple
    stages: tuple


def _unpack_row_refs(refs: tuple, counts: tuple[int, int, int], walk: ColumnWalk,
                     kept: int, noted: int, scratched: int, staged: int = 0) -> _RowRefs:
    n_rowed, n_scalars, n_weighted = counts
    made = n_rowed + n_scalars + n_weighted
    extra = made + len(walk.outputs) + len(walk.accumulated)
    split = len(refs) - staged
    tail, stages = refs[len(refs) - scratched:split], refs[split:]
    exchanged, summing = (tail[0], tail[1:]) if walk.sums else (None, tail)
    return _RowRefs(
        sources=refs[:n_rowed], given=refs[n_rowed:n_rowed + n_scalars],
        weighted=refs[n_rowed + n_scalars:made], written=refs[made:made + len(walk.outputs)],
        partials=refs[made + len(walk.outputs):extra], kept=refs[extra] if kept else None,
        noted=refs[extra + bool(kept)] if noted else None, exchanged=exchanged, summing=summing,
        stages=stages)


@dataclasses.dataclass(frozen=True)
class TableMix:
    """In-tile access to compact `[r, parts * width]` tables gated by row weights `[R_a, r]` inside
    `row_walk` (row 17767): skips zero weights uniformly across the warpgroup (`row` is warpgroup-uniform,
    so sparse `TimeReads` hat weights read only their 2-4 active knots instead of all `r` rows)."""

    weights_ref: Any
    tables: tuple
    weight_row: Any
    count: int
    width: int
    at: "_Columns"
    zero: jax.Array

    def read(self, table: int, index, part: int = 0) -> jax.Array:
        return self.at.row(self.tables[table], index, part * self.width)

    def fold[T](self, initial: T, body: Callable) -> T:
        """Accumulate `body(k, w, acc)` over active weight indices `k` with nonzero `w`."""
        if self.count == 1:
            w0 = self.weights_ref[self.weight_row, 0].astype(jnp.float32)
            return body(0, w0, initial)

        def step(k, acc):
            w = self.weights_ref[self.weight_row, k].astype(jnp.float32)
            return lax.cond(w != 0.0, lambda a: body(k, w, a), lambda a: a, acc)

        return lax.fori_loop(0, self.count, step, initial)

    def mix(self, table: int, part: int = 0) -> jax.Array:
        """Weighted sum `Σ_k w_k * tables[table][k, part]` at the current tile."""
        return self.fold(self.zero, lambda k, w, acc: acc + w * self.read(table, k, part))


def _store_row_tile(refs: _RowRefs, walk: ColumnWalk, row, width: int, held_rows: _HeldRows | None,
                    at: "_Columns", c, tile_outs, tile_contributions) -> None:
    """Write one tile's outputs and accumulate any partial table rows for `row_walk`."""
    for ref, (parts, _), tiles_out in zip(refs.written, walk.outputs, tile_outs, strict=True):
        for part, value in zip(range(parts), tiles_out, strict=True):
            at.store(ref, row, part * width, value)
    for t, contribution in enumerate(tile_contributions):
        assert held_rows is not None
        held_rows.added(t, c, contribution)


def _row_walk_body(r: _RowRefs, walk: ColumnWalk, summed: Callable | None, finished: Callable | None,
                   keeping: tuple[int, Callable] | None, note: Callable | None, per_row: Callable | None,
                   *, size: int, width: int, columns: int, tiles: int, programs: int, rows_summed: int,
                   rpers: tuple[int, ...], pers: tuple[int, ...], wper: int, wcount: int,
                   interpret) -> None:
    """Warpgroup program body of `row_walk`: single-pass when `finished is None`, two-pass otherwise."""
    program = lax.axis_index("rows")

    def tiled(c) -> "_Columns":
        return _Columns(direct=True, size=size, width=width, columns=columns, start=c * columns)

    whole = tiled(0)
    held_rows = _HeldRows(r.summing[0], columns, tiles) if rows_summed else None
    if held_rows is not None:
        held_rows.cleared(rows_summed)
    whole_trips, rest = divmod(size, programs)
    first_row = program * whole_trips + jnp.minimum(program, rest)
    kept = 0 if keeping is None else keeping[0]

    def step(i, sums):
        row = first_row + row_step(i)
        values = tuple(tuple(whole.scalar(ref, row, per, k) for k in range(count))
                       for ref, per, count in zip(r.given, pers, walk.scalars, strict=True))
        zero = gpu.layout_cast(jnp.zeros(columns, jnp.float32), scan.blocked(columns))

        def mix(at: "_Columns") -> TableMix | None:
            if not r.weighted:
                return None
            return TableMix(r.weighted[0], r.weighted[1:], row if wper == 1 else row // wper,
                            wcount, width, at, zero)

        def read(c, *, staging: bool = False) -> tuple:
            at = tiled(c)
            stages = r.stages or (None,) * len(r.sources)
            return tuple(tuple(at.row(ref, row // per, part * width, stage=stage, staging=staging)
                               for part in range(parts))
                         for ref, per, parts, stage in zip(r.sources, rpers, walk.rowed, stages,
                                                           strict=True))

        single = read(0) if tiles == 1 and walk.sums else None
        if walk.sums:
            assert summed is not None and r.exchanged is not None
            sum_fn = summed

            def eval_sum(c, tile_parts):
                at = tiled(c)
                got = sum_fn(tile_parts, values, mix(at))
                if finished is None:
                    terms, tile_outs, tile_contributions = got
                    _store_row_tile(r, walk, row, width, held_rows, at, c, tile_outs, tile_contributions)
                    return terms
                return got

            def summing_tile(c, accumulated):
                terms = eval_sum(c, read(c, staging=finished is not None))
                return tuple(a + s for a, s in zip(accumulated, terms, strict=True))

            accumulated = (tuple(eval_sum(0, single)) if single is not None
                           else lax.fori_loop(0, tiles, summing_tile, (zero,) * walk.sums))
            totals = scan.summed_together(accumulated, r.exchanged, interpret=bool(interpret))
        else:
            totals = ()
        if per_row is not None:
            totals = per_row(totals, values)
        if note is not None and r.noted is not None:
            for k, value in enumerate(note(totals, values)):
                r.noted[row, k] = value
        kept_sums = (() if keeping is None
                     else tuple(s + k for s, k in zip(sums, keeping[1](totals, values), strict=True)))
        if finished is not None:
            finish_fn = finished

            def mapping(c, _) -> None:
                at = tiled(c)
                tile_outs, tile_contributions = finish_fn(
                    totals, single if single is not None else read(c), values, mix(at))
                _store_row_tile(r, walk, row, width, held_rows, at, c, tile_outs, tile_contributions)

            _each_tile(tiles, mapping)
        return kept_sums

    trips = whole_trips + (program < rest).astype(jnp.int32) if rest else whole_trips
    sums = lax.fori_loop(0, trips, step, tuple(jnp.float32(0.0) for _ in range(kept)))
    if r.kept is not None:
        for k, value in enumerate(sums):
            r.kept[program, k] = value
    if held_rows is not None:
        held_rows.written([(ref, t) for ref, count in zip(r.partials, walk.accumulated, strict=True)
                           for t in range(count)], program)


def row_walk(rowed: tuple, scalars: tuple, summed: Callable | None, finished: Callable | None,
             walk: ColumnWalk, *, width: int, name: str, interpret,
             keeping: tuple[int, Callable] | None = None,
             noting: tuple[int, Callable] | None = None, per_row: Callable | None = None,
             mosaic: bool = True,
             weighted: tuple[jax.Array, tuple[jax.Array, ...]] | None = None
             ) -> RowWalked:
    """One-launch warpgroup row reduction and/or map (`RowWalked`): each program walks a contiguous share of
    whole rows over column tiles (keeping document-local compact tables L1-hot). When `walk.sums > 0`,
    `summed(rows, scalars, tables)` yields `walk.sums` summand tiles exchanged once a row — or, when
    `finished is None`, returns `(terms, tile_outs, tile_contributions)` to emit totals-independent tile
    outputs during the single reduction walk without rereading operands or table mixes (row 18799)."""
    if finished is None and not walk.sums:
        raise ValueError("row_walk requires summed (with walk.sums > 0) or finished")
    if not rowed and weighted is None:
        raise ValueError("row_walk requires rowed or weighted operands")
    kept = 0 if keeping is None else keeping[0]
    noted, note = (0, None) if noting is None else noting
    fused_outputs = finished is None and walk.sums > 0
    plan = _row_plan(width, walk, kept=kept, mosaic=mosaic,
                     rowed=rowed if finished is not None else (), fused_outputs=fused_outputs)
    if plan is None:
        raise ValueError(f"no warpgroup walks a {width}-wide row of {walk}")
    if rowed:
        size = rowed[0].shape[0]
    else:
        assert weighted is not None
        size = weighted[0].shape[0]
    target = _target()
    columns, scratch, held, peak_vectors, staged_count = plan
    tiles, rows_summed = width // columns, sum(walk.accumulated)
    row_scalars = walk.scalars_for(direct=False) + kept
    programs = max(1, min(size, (target.multiprocessors or 1) * held))
    rpers = tuple(size // array.shape[0] for array in rowed)
    pers = tuple(size // array.shape[0] for array in scalars)
    if weighted is None:
        weight_args, wper, wcount = (), 0, 0
    else:
        w_arr, w_tbls = weighted
        weight_args = (w_arr, *w_tbls)
        wper, wcount = size // w_arr.shape[0], w_arr.shape[1]
    counts = (len(rowed), len(scalars), len(weight_args))

    def entry(*refs):
        _row_walk_body(
            _unpack_row_refs(refs, counts, walk, kept, noted, len(scratch), staged_count), walk, summed,
            finished, keeping, note, per_row, size=size, width=width, columns=columns, tiles=tiles,
            programs=programs, rows_summed=rows_summed, rpers=rpers, pers=pers, wper=wper, wcount=wcount,
            interpret=interpret)

    operands = tuple(varied_alike((*rowed, *scalars, *weight_args)))
    # Every program's row steps (each marked, `row_step`), its longest program's its trips.
    stated = walked_rows(size, pl.cdiv(size, programs))
    out_types = _row_outputs(rowed, weighted, walk, width, programs, kept, noted)
    launched = list(_warpgroup(entry, operands, out_types,
                               name=name, grid=(programs,), width=columns, vectors=peak_vectors,
                               scalars=row_scalars, interpret=interpret, scratch=scratch, stated=stated))
    made, summed_rows = len(walk.outputs), len(walk.accumulated)
    return RowWalked(tuple(launched[:made]), tuple(launched[made:made + summed_rows]),
                     launched[made + summed_rows] if kept else None, launched[-1] if noted else None)


@dataclasses.dataclass(frozen=True)
class _Columns:
    """A column walk's program's own column tile (`column_walk`): from `start`, `columns` wide, each of its
    rows' tiles read and written there; on Mosaic GPU's warpgroups (`direct`) a row's `[columns]` and a value
    a scalar, on the masked launch a block of rows' `[rows, columns]` and `[rows, 1]`, masked past the rows'
    `size` and the `width`."""

    direct: bool
    size: int
    width: int
    columns: int
    start: jax.Array

    @property
    def cols(self) -> jax.Array:
        return self.start + jnp.arange(self.columns)

    def _mask(self, row):
        return (row < self.size)[:, None] & (self.cols < self.width)[None, :]

    def row(self, ref, row, shift: int | jax.Array, *, stage=None, staging: bool = False) -> jax.Array:
        if self.direct:
            span = pl.ds(shift + self.start, self.columns)
            held = None if stage is None else stage.at[0, span]
            return _staged_load(ref.at[row, span], held, staging, scan.blocked(self.columns)).astype(
                jnp.float32)
        place = row[:, None], (shift + self.cols)[None, :]
        return triton.load(ref.at[place], mask=self._mask(row), other=0).astype(jnp.float32)

    def table(self, ref, t: int | jax.Array) -> jax.Array:
        if self.direct:
            return gpu.load(ref.at[t, pl.ds(self.start, self.columns)], layout=scan.blocked(self.columns),
                            optimized=False).astype(jnp.float32)
        return triton.load(ref.at[t, self.cols], mask=self.cols < self.width, other=0).astype(
            jnp.float32)[None, :]

    def scalar(self, ref, row, per: int, k: int):
        """Value `k` of row `row`'s scalars, their ref's row `row // per`; on the masked launch none past the
        rows' `size` (a padded row's place may lie past the scalars' rows)."""
        if self.direct:
            return ref[row // per, k].astype(jnp.float32)
        return triton.load(ref.at[row // per, k], mask=row < self.size, other=0).astype(jnp.float32)[:, None]

    def store(self, ref, row, shift: int | jax.Array, value) -> None:
        if self.direct:
            # Each thread's own positions of an output no thread of the launch reads: no barrier.
            scan.owned_store(ref.at[row, pl.ds(shift + self.start, self.columns)], value.astype(ref.dtype))
        else:
            place = row[:, None], (shift + self.cols)[None, :]
            triton.store(ref.at[place], value.astype(ref.dtype), mask=self._mask(row))

    def totals(self, ref, row, tile, summands, exchanged, *, interpret: bool) -> None:
        """A row's summands each summed along the tile, written at its tile's sums: on the warpgroups all
        through one exchange (`scan.store_summed_together`, `exchanged`), two barriers a row and O(1) live
        scalar registers whatever their count."""
        if self.direct:
            scan.store_summed_together(summands, exchanged, ref, row, tile, interpret=interpret)
            return
        for k, summand in enumerate(summands):
            summed = jnp.sum(jnp.where((self.cols < self.width)[None, :], summand, 0), axis=1)
            triton.store(ref.at[row, tile, k], summed, mask=row < self.size)

    def down(self, row, contribution) -> jax.Array:
        """A step's contribution to an accumulated tile: its rows' sum along them, none past the rows'
        size."""
        if self.direct:
            return contribution
        return jnp.sum(jnp.where((row < self.size)[:, None], contribution, 0), axis=0)

    def partial(self, ref, program, t: int | jax.Array, value) -> None:
        if self.direct:
            scan.owned_store(ref.at[program, t, pl.ds(self.start, self.columns)], value)
        else:
            triton.store(ref.at[program, t, self.cols], value, mask=self.cols < self.width)


def column_walk(rowed: tuple, scalars: tuple, tables: tuple, body: Callable, walk: ColumnWalk, *,
                width: int, name: str, interpret, mosaic: bool = True):
    """A row pass whose programs each own one column tile of a row's `width` and walk their share of the
    rows (every `G`-th row from their own), so a table's column tile (a row of `tables`) is read once a
    program and an accumulated table's tile summed in its registers across every row it walks.

    `body(rows, scalars, tables)` takes a row's tiles (a tuple of its parts' tiles an operand), its scalars'
    values (a tuple of `k` values an operand, each spread along the tile) and the tables' tiles (a tuple of
    a tile a row an operand), and gives its outputs' tiles (a tuple of its parts' tiles an output), its
    `walk.sums` summands (tiles, each summed along the program's columns to a value a row) and the
    accumulated tables' contributions (a tile a row of each in turn), all in fp32; the summands and the
    contributions each an iterable the walk takes a tile at a time, summing or adding each as it is made, so
    a body giving them lazily (a generator) holds none of them beside the others. On Mosaic GPU's warpgroups
    a step is a row, a tile `[columns]` and a value a scalar; on the masked launch, a block of rows,
    `[rows, columns]` and `[rows, 1]`.

    Returns the outputs (a tuple), the row sums `[R, tiles, sums]` (fp32, a column tile's each: the caller
    sums them along their tiles; None where it sums none) and each accumulated table's partials
    `[G, t, width]` (fp32, a program's each; a tuple). On the warpgroups every program walks the rows'
    count over the programs' and the first of them one row more, to a bound of its own, so no row count
    shrinks the grid (a prime count of rows its programs') and no program walks another's row. With
    `walk.groups`, the body takes and gives a program's share of the parts and rows (`ColumnWalk`)."""
    reference = rowed[0]
    size = reference.shape[0]
    target = _target()
    direct, capacity, columns = _column_geometry(target, width, walk, size=size, mosaic=mosaic)
    rowed_parts, table_rows, accumulated_rows = (walk.share(walk.rowed), walk.share(walk.tables),
                                                 walk.share(walk.accumulated))
    output_parts = walk.share(tuple(parts for parts, _ in walk.outputs))
    tiles = pl.cdiv(width, columns)
    wanted = max(1, (target.multiprocessors or 1) * 4 // tiles)
    # A row's sums exchanged and stored directly (`scan.store_summed_together`), two barriers a row.
    scratch = (scan.together_scratch(walk.sums),) if direct and walk.sums else ()
    height = 1 if direct else max(1, min(32, capacity // columns))
    blocks = pl.cdiv(size, height)
    programs = min(wanted, blocks)
    trips = pl.cdiv(blocks, programs)
    m = outputs.axis(reference, 0)
    out_type = (*(outputs.output(dtype, m, outputs.axis(reference, 1).sized(parts * width))
                  for parts, dtype in walk.outputs),
                *((outputs.output(jnp.float32, m, tiles * walk.groups, walk.sums),) if walk.sums else ()),
                *(outputs.output(jnp.float32, programs, rows, width) for rows in walk.accumulated))
    pers = tuple(size // array.shape[0] for array in scalars)

    def entry(*refs):
        given = len(rowed) + len(scalars) + len(tables)
        sources, held, read = (refs[:len(rowed)], refs[len(rowed):len(rowed) + len(scalars)],
                               refs[len(rowed) + len(scalars):given])
        written = refs[given:given + len(walk.outputs)]
        summing = given + len(walk.outputs)
        sums_ref = refs[summing] if walk.sums else None
        accumulators = refs[summing + bool(walk.sums):len(refs) - len(scratch)]
        exchanged = refs[-1] if scratch else None
        program = lax.axis_index("rows") if direct else pl.program_id(0)
        tile = lax.axis_index("columns") if direct else pl.program_id(1)
        group = 0 if walk.groups == 1 else lax.axis_index("groups") if direct else pl.program_id(2)
        at = _Columns(direct, size, width, columns, tile * columns)
        table_tiles = tuple(tuple(at.table(ref, group * rows + t) for t in range(rows))
                            for ref, rows in zip(read, table_rows, strict=True))

        def step(i, accumulated):
            i = row_step(i) if direct else i
            block = i * programs + program
            row = block if direct else block * height + jnp.arange(height)
            parts_read = tuple(tuple(at.row(ref, row, (group * parts + part) * width)
                                     for part in range(parts))
                               for ref, parts in zip(sources, rowed_parts, strict=True))
            values = tuple(tuple(at.scalar(ref, row, per, k) for k in range(count))
                           for ref, per, count in zip(held, pers, walk.scalars, strict=True))
            outs, summands, contributions = body(parts_read, values, table_tiles)
            for ref, parts, tiles_out in zip(written, output_parts, outs, strict=True):
                for part, value in zip(range(parts), tiles_out, strict=True):
                    at.store(ref, row, (group * parts + part) * width, value)
            if walk.sums:
                at.totals(sums_ref, row, group * tiles + tile, summands, exchanged, interpret=bool(interpret))
            return tuple(a + at.down(row, c) for a, c in zip(accumulated, contributions, strict=True))

        zero = (gpu.layout_cast(jnp.zeros(columns, jnp.float32), scan.blocked(columns)) if direct
                else jnp.zeros((columns,), jnp.float32))
        initial = tuple(zero for rows in accumulated_rows for _ in range(rows))
        flat_refs = [(ref, group * rows + t) for ref, rows in zip(accumulators, accumulated_rows, strict=True)
                     for t in range(rows)]
        if not direct:
            def guarded(i, accumulated):
                return lax.cond(i * programs + program < blocks, lambda: step(i, accumulated),
                                lambda: accumulated)
            final = lax.fori_loop(0, trips, guarded, initial)
        else:
            # Every program its rows' whole trips, the first `rest` of them one row more: a bound of its own.
            whole, rest = divmod(size, programs)
            walks = whole if not rest else whole + (program < rest).astype(jnp.int32)
            final = lax.fori_loop(0, walks, step, initial)
        for (ref, t), value in zip(flat_refs, final, strict=True):
            at.partial(ref, program, t, value)

    operands = tuple(varied_alike((*rowed, *scalars, *tables)))
    grid = (programs, tiles) if walk.groups == 1 else (programs, tiles, walk.groups)
    if direct:
        # Every program's row steps (each marked, `row_step`), a row a step a column tile and share.
        stated = walked_rows(size * tiles * walk.groups, pl.cdiv(size, programs))
        launched = _warpgroup(entry, operands, out_type, name=name, grid=grid, width=columns,
                              vectors=walk.vectors, scalars=walk.scalars_for(direct=True),
                              interpret=interpret, stated=stated, scratch=scratch)
    else:
        launched = _masked(entry, operands, out_type, grid=grid, name=name, warps=_warps(),
                           interpret=interpret)
    made = len(walk.outputs)
    return (tuple(launched[:made]), launched[made] if walk.sums else None,
            tuple(launched[made + bool(walk.sums):]))
