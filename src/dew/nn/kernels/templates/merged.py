"""A split walk's slices merged where its launch wrote them, beside an initial state where a call resumes one:
on a CUDA GPU one shared Pallas launch (`_on_cuda`), its lowering the merge choice's (`_uses_mosaic`:
Pallas Triton by default on generations in `MOSAIC_SLOWER`, Mosaic GPU elsewhere;
`generation.chosen(merge=...)` names one), and the law's own XLA path elsewhere and under differentiation.

A decode step's walk splits a row's keys across programs (`attention_decode`), each slice's output, maximum
and denominator padded to its launch's tile of rows. The law merges them (`attention_algebra.merged_state`:
`slice_state` of each, then `finished_merged`), which in XLA splits slicing, selection, and final reduction
across separate launches. `merged_padded` takes the launch's padded arrays in place; on a CUDA GPU it lowers
as one Pallas launch (`merged_mosaic`'s Mosaic GPU or Pallas Triton) that runs the law's own functions on each
row (`slice_state`, `finished_merged`), and on non-CUDA platforms and under differentiation as the law's path
(`_value`), which its derivative always is (bound to `_value` via `dew.nn.derivatives.bind`).

Each program merges a row's slices, a (batch, query, key head) row's, over a block of its channels
(`_planned_block`: all of them where one block holds the row's width, else blocks of it), each forming the
law's work on the row's states (its factors, total and maximum, which no channel changes) and storing its
block's outputs, the row's statistics stored by the first block alone. A call with an initial state merges it
beside the slices on the law's path (`merged_padded`)."""
import collections
import contextlib
import dataclasses
import functools
import math
from collections.abc import Callable, Sequence
from typing import ClassVar, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax._src import api_util, dispatch
from jax._src.interpreters import partial_eval as pe
from jax.experimental import pallas as pl
from jax.experimental.mosaic.gpu import utils as mgpu_utils
from jax.experimental.pallas import triton as pltriton
from jax.extend import core as jcore
from jax.interpreters import batching, mlir
from numpy.typing import DTypeLike

from dew import _cache
from dew._rime import facts as cost
from dew.algebra import windows
from dew.nn import programs
from dew.nn.decode_geometry import ungrouped_rows
from dew.nn.derivative_kinds import KernelGlue
from dew.nn.derivatives import Realization, Statement, bind
from dew.nn.kernels import generation, launches, selection, targets, tuning
from dew.nn.kernels.templates import (
    attention_algebra as algebra,
    emission,
    emitted,
    merged_mosaic,
    refusals,
    report,
)
from dew.nn.kernels.templates.attention import Initial, Kind, kept_dtype, kinds_of, output_hooked_rows
from dew.nn.kernels.templates.axes import whole
from dew.nn.kernels.templates.hooks import NO_HOOK, Hook, Side
from dew.nn.kernels.templates.inline_work import SECTOR

_OUTPUT_KINDS = (Kind.HEAD, Kind.QUERY, Kind.OUTPUT)


def output_hook_refusal(output: Hook) -> str | None:
    """Why `output` is inadmissible as a fused decode/merge output hook, or None where it is admissible (the
    single admission rule shared by `attention_decode.packable` and `merged_finished`): its side
    operands of the kinds a merge reads (`_OUTPUT_KINDS`)."""
    bad = [side.axes for side in output.sides if side.axes not in _OUTPUT_KINDS]
    if bad:
        return f"merged_finished supports {[kind.name for kind in _OUTPUT_KINDS]} output sides, got {bad}"
    return None


def _value(padded, stacked, *extra, units: windows.Units, queries: int, width: int,
           raw_scale: float | None = None, out_dtype=None, out_heads: int | None = None,
           output_mod: Callable | None = None, output_kinds: tuple[Kind, ...] = (),
           merge: str | None = None, normalized: bool = False, massless: bool = False):
    """The law's merge of a split walk's padded slices (`padded` `[B, S, R, H, Dv]` and `stacked`
    `[B, 2, H, S, R]` trimmed to `queries` rows and `width` columns), optional raw `Initial` state, and
    optional fused `output_mod`/`output_params`, delegated directly to `algebra.merged_state`, a row of no
    mass NaN where the call reads it so (`massless`, `algebra.merged_massless`). When `out_dtype` and
    `out_heads` are given, finishes, ungroups, applies `output_mod` with its parameters as a
    launch keeps them (`kept_dtype`, `template.padded_call`'s), and casts to `[B, T, out_heads, width]`."""
    init_args, out_args = merged_mosaic.split_extra(extra, output_kinds)
    initial = Initial(*init_args, normalized=normalized) if init_args else None
    state = algebra.merged_state(units, padded[:, :, :queries, :, :width], stacked[:, 0, ..., :queries],
                                 stacked[:, 1, ..., :queries], initial=initial, raw_scale=raw_scale)
    if massless:
        state = algebra.merged_massless(state)
    if out_dtype is None:
        return state.acc, state.m, state.total
    assert out_heads is not None
    ungrouped = ungrouped_rows(state.acc, out_heads)
    if output_mod is not None:
        # Its parameters in the dtype a launch's epilogue reads them (`kept_dtype`, `padded_call`'s), so a
        # single slice's fused hook and a merge's compute alike (an fp64 gate of 1 + 2^-25: 0 against 2^-25).
        params = tuple(Side(arg.astype(kept_dtype(arg.dtype)), kind)
                       for arg, kind in zip(out_args, output_kinds, strict=True))
        ungrouped = output_hooked_rows(ungrouped, output_mod, params)
    return (ungrouped.astype(out_dtype),)


merged_padded_p = jcore.Primitive("merged_padded")
merged_padded_p.multiple_results = True


@merged_padded_p.def_abstract_eval
def _abstract(*operands, **params):
    """Use the law's avals so shard_map keeps the operands' manual axes."""
    value = functools.partial(_value, **params)
    return pe.abstract_eval_fun(value, *operands,
                                debug_info=api_util.debug_info("merged_padded", value, operands, {}))


merged_padded_p.def_impl(functools.partial(dispatch.apply_primitive, merged_padded_p))
mlir.register_lowering(merged_padded_p, mlir.lower_fun(_value, multiple_results=True))


def _batched(args, dims, **params):
    """A batch of splits merged as one launch (`merged_padded_p` again, kept for a GPU's lowering): the
    batch folded into the splits' leading rows, `padded`'s `[N B, ...]`, `stacked`'s `[N B, 2, ...]`, any
    initial state's `[N B, ...]` and any output hook parameters, an operand the batch does not map (JAX's
    `not_mapped`) broadcast or kept shared along it; each result unfolded."""
    padded, _, *extra = args
    size = next(arg.shape[dim] for arg, dim in zip(args, dims, strict=True) if dim is not None)

    def lead(arg, dim):
        return jnp.broadcast_to(arg, (size, *arg.shape)) if dim is None else jnp.moveaxis(arg, dim, 0)

    batch = padded.shape[1 if dims[0] == 0 else 0]
    kinds = params.get("output_kinds", ())
    initial, _ = merged_mosaic.split_extra(extra, kinds)
    roles = (None,) * (2 + len(initial)) + kinds
    if any(kind is Kind.HEAD and dim is not None for kind, dim in zip(roles, dims, strict=True)):
        # A mapped head side must stay scalar per example, even for rank-sensitive hooks.
        mapped = jax.vmap(functools.partial(_value, **params), in_axes=dims)(*args)
        return mapped, (0,) * len(mapped)

    def fold(arg, dim, kind):
        if kind is Kind.HEAD or (kind is Kind.QUERY and dim is None and arg.shape[0] == 1):
            return arg
        moved = lead(arg, dim)
        if kind is not None and moved.shape[1] == 1:
            moved = jnp.broadcast_to(moved, (size, batch, *moved.shape[2:]))
        return moved.reshape(size * batch, *moved.shape[2:])

    folded = merged_padded_p.bind(*(fold(*row) for row in zip(args, dims, roles, strict=True)), **params)
    return tuple(merge.reshape(size, batch, *merge.shape[1:]) for merge in folded), (0,) * len(folded)


batching.primitive_batchers[merged_padded_p] = _batched


class _Merge(NamedTuple):
    """Static arguments shared by the primitive, its derivative and both GPU lowerings."""
    units: windows.Units
    queries: int
    width: int
    raw_scale: float | None = None
    out_dtype: np.dtype | None = None
    out_heads: int | None = None
    output_mod: Callable | None = None
    output_kinds: tuple[Kind, ...] = ()
    normalized: bool = False
    massless: bool = False

    def typed(self, padded, stacked, *extra) -> "MergeLaunch":
        initial, sides = merged_mosaic.split_extra(extra, self.output_kinds)
        return MergeLaunch(self, _typed(padded), _typed(stacked), tuple(map(_typed, initial)),
                           tuple(map(_typed, sides)))


def _typed(array) -> jax.ShapeDtypeStruct:
    return jax.ShapeDtypeStruct(array.shape, array.dtype)


class MergeLaunch(NamedTuple):
    """The merge and its operand signatures, including any initial state and output hook sides."""
    call: _Merge
    padded: jax.ShapeDtypeStruct
    stacked: jax.ShapeDtypeStruct
    initial: tuple[jax.ShapeDtypeStruct, ...] = ()
    sides: tuple[jax.ShapeDtypeStruct, ...] = ()

    @property
    def native(self) -> bool:
        """Only fp32 states and non-fp64 side operands lower to the native kernels."""
        return (self.stacked.dtype == jnp.float32 and all(x.dtype == jnp.float32 for x in self.initial)
                and all(x.dtype != jnp.float64 for x in self.sides))

    @property
    def slices(self) -> int:
        return self.padded.shape[1] + bool(self.initial)


def _call(spec: algebra.Forward, queries: int, width: int, initial: Initial | None,
          out_dtype: DTypeLike | None = None, out_heads: int | None = None,
          output: Hook = NO_HOOK) -> _Merge:
    """A finished empty row can read NaN before its hook. An unfinished state keeps zero mass."""
    if algebra.finished_form(spec) is not spec:
        raise ValueError("a split walk's merge takes its finished form's states (`finished_form`)")
    if (reason := output_hook_refusal(output)) is not None:
        raise ValueError(reason)

    raw_scale = spec.scale if initial is not None and spec.raw else None
    dtype = None if out_dtype is None else jnp.dtype(out_dtype)
    return _Merge(algebra.units_of(spec), queries, width, raw_scale, dtype, out_heads, output.fn,
                  kinds_of(output.sides), initial is not None and initial.normalized,
                  spec.massless_nan and initial is None and out_dtype is not None)


def merge_launch(spec: algebra.Forward, padded, stacked, *, queries: int, width: int,
                 initial: Initial | None = None, out_dtype: DTypeLike | None = None,
                 out_heads: int | None = None, output: Hook = NO_HOOK) -> MergeLaunch:
    """The operand signature of the merge priced for a decode walk."""
    call = _call(spec, queries, width, initial, out_dtype, out_heads, output)
    return call.typed(padded, stacked, *_extras(initial, output))


def _extras(initial: Initial | None, output: Hook = NO_HOOK) -> tuple:
    states = () if initial is None else (initial.m, initial.total, initial.acc)
    return (*states, *(side.value for side in output.sides))


def merged_padded(spec: algebra.Forward, padded: jax.Array, stacked: jax.Array, *, queries: int,
                  width: int, initial: Initial | None = None) -> algebra.Partial:
    """A split walk's slices as its launch wrote them, padded (`padded` `[B, S, R, H, Dv]`, its maxima and
    denominators stacked `[B, 2, H, S, R]`), merged with an optional raw `Initial` state (`[B, H, Q]` and
    `[B, H, Q, Dv]`, normalized inside the launch) into one finished state of their first `queries`
    rows and `width` columns (`merge_launch`)."""
    call = _call(spec, queries, width, initial)
    return algebra.Partial(*_merged(call, padded, stacked, *_extras(initial)))


def merged_finished(spec: algebra.Forward, padded: jax.Array, stacked: jax.Array, *, queries: int,
                    width: int, out_dtype, out_heads: int, initial: Initial | None = None,
                    output: Hook = NO_HOOK) -> jax.Array:
    """`merged_padded` finished, ungrouped to `[B, queries // (out_heads // KV), out_heads, width]`, passed
    through an optional fused output hook (`output`), and cast to `out_dtype` inside the same
    launch, avoiding post-merge finish/transpose/hook/cast XLA fusions on a split decode step."""
    call = _call(spec, queries, width, initial, out_dtype, out_heads, output)
    (out,) = _merged(call, padded, stacked, *_extras(initial, output))
    return out


def _launched(call: _Merge, *operands):
    """Keep the lowering selected at trace time when compiling outside the choice's scope."""
    merge = selection.forced(generation.Choice.MERGE)
    return tuple(merged_padded_p.bind(*operands, **call._asdict(), merge=merge))


def _meaning(call: _Merge, *operands):
    return _value(*operands, **call._asdict())


_merged = bind(
    Statement("test_a_padded_merges_derivatives_are_the_laws", meaning=_meaning, nondiff_argnums=(0,)),
    Realization(_launched, kind=KernelGlue(), differentiated_meaning=True))


def _sector_bytes(shape: tuple[int, ...], used: tuple[int, ...], element_bytes: int) -> int:
    """Distinct sector bytes in a dense array's origin-aligned rectangular slice. A gap in the
    query or channel extent need not span a whole sector. Count a sector shared by adjacent runs
    once. Only offsets modulo a sector differ, however many slices and heads the grid covers.
    """
    if not all(used):
        return 0
    pitch = extent = payload = element_bytes
    stripes = []
    for full, take in zip(reversed(shape), reversed(used), strict=True):
        if take > 1 and pitch != payload:
            stripes.append((take, pitch, extent))
        elif not stripes:
            payload *= take
        extent += (take - 1) * pitch
        pitch *= full

    @functools.cache
    def sectors(level: int, offset: int) -> int:
        if not level:
            return -(-(offset + payload) // SECTOR)
        runs, stride, span = stripes[level - 1]
        if stride % SECTOR == 0 and offset == 0:
            return runs * sectors(level - 1, 0)
        # All runs but the last: don't count a last sector that the following run also touches.
        period = SECTOR // math.gcd(SECTOR, stride)
        cycles, left = divmod(runs - 1, period)
        count = sectors(level - 1, (offset + (runs - 1) * stride) % SECTOR)
        for i in range(min(runs - 1, period)):
            start = (offset + i * stride) % SECTOR
            shared = (start + span - 1) // SECTOR == (start + stride) // SECTOR
            count += (cycles + (i < left)) * (sectors(level - 1, start) - shared)
        return count

    return sectors(len(stripes), 0) * SECTOR


def _merge_block_roles(launch: MergeLaunch, block: int, target: targets.GpuTarget,
                       family: str | None, epilogue: str | None) -> tuple[emitted.Role, ...]:
    """Reuse emission across split counts when the program's chunk geometry is unchanged."""
    from dew.algebra import fusion

    call, padded, stacked, initial, sides = launch
    _, slices, _, heads, read_width = padded.shape
    channels = 1 << (call.width - 1).bit_length()
    same = family is None or channels == block or (
        call.out_dtype is not None and 2 * block <= min(call.width, read_width))
    chunk = merged_mosaic.chunk_slices(launch.slices, mosaic=family is not None)
    chunks = -(-launch.slices // chunk)
    body_cols = min(call.width if family is not None else channels, read_width)
    role_key = (call._replace(output_mod=None), epilogue, family, target, block, same, chunk,
                min(slices, chunk),
                chunks > 1,
                body_cols, heads, padded.dtype, stacked.dtype, initial, sides, fusion.choice_context())

    def trace_roles() -> tuple[emitted.Role, ...]:
        kernel_fn = _launch if family is None else functools.partial(merged_mosaic.launch, family=family)
        lowered = functools.partial(kernel_fn, **call._asdict(), block=block)
        with generation.as_target(target):
            traced = jax.make_jaxpr(lowered)(padded, stacked, *initial, *sides)
            (kernel,) = (eq for eq in programs.equations(traced.jaxpr) if programs.opaque(eq))
            body = kernel.params["jaxprs"][0] if "jaxprs" in kernel.params else kernel.params["jaxpr"]
            return emission.emitted(body, 1 if same else 2, "block" if family is not None else None,
                                    device=range(len(body.invars)),
                                    forms=emission.forms_of(kernel.params.get("compiler_params"))).roles

    return _cache.holding(_MERGE_ROLES, role_key, trace_roles, PLANNED_HELD)


def _merge_role_work(role: emitted.Role, chunks: int) -> cost.Work:
    """Per-program emitted work of a merge role across `chunks` chunks: its walks (the anchors' join, the
    sums') each its first chunk in its fixed work and one a further chunk."""
    return role.fixed + sum((emission.repeated(walk, chunks - 1) for walk in role.walks), cost.Work())


class _BlockCandidate(NamedTuple):
    """Typed merge block candidate carrying work, grid, and ranked launch seconds."""

    block: int
    work: cost.Work
    programs: int
    seconds: float


def _block_work(launch: MergeLaunch, block: int, target: targets.GpuTarget, family: str | None,
                epilogue: str | None) -> tuple[cost.Work, int, tuple[emitted.Role, ...]]:
    """Expand emitted roles over the grid without ranking/pricing (row 18986), returning `(work, programs,
    roles)`. Mosaic masks at the logical width; Triton reads to the physical extent of its BlockSpec."""
    call, padded, stacked, extra_s, output_specs = launch
    queries, width = call.queries, call.width
    out_dtype, output_kinds = call.out_dtype, call.output_kinds
    batch, slices, _, heads, read_width = padded.shape
    total_slices = launch.slices

    channels = 1 << (width - 1).bit_length()
    chunks = -(-total_slices // merged_mosaic.chunk_slices(total_slices, mosaic=family is not None))
    blocks = channels // block
    rows = batch * queries * heads
    launched = rows * blocks
    if launched == 0:
        return cost.Work(), 0, ()
    block_roles = _merge_block_roles(launch, block, target, family, epilogue)

    pass_count = 2 if chunks > 1 else 1
    passes = pass_count * chunks
    padded_item, stacked_item = padded.dtype.itemsize, stacked.dtype.itemsize
    if family is not None:
        role0 = _merge_role_work(block_roles[0], chunks)
        role1 = role0 if len(block_roles) == 1 else _merge_role_work(block_roles[1], chunks)
        row_work = role0 + emission.repeated(role1, blocks - 1) if blocks > 1 else role0
        emitted_total = emission.repeated(row_work, rows)
        cols = min(width, read_width)  # Mosaic masks each lane past the logical width.
        stats_writers = (0 if out_dtype is not None else 1 if len(block_roles) == 1
                         or block_roles[0].fixed.device_bytes > block_roles[1].fixed.device_bytes else blocks)
    else:
        emitted_total = emission.repeated(_merge_role_work(block_roles[0], chunks), launched)
        cols = min(channels, read_width)  # Triton's BlockSpec stops at its physical extent.
        stats_writers = 0 if out_dtype is not None else 1
    padded_pass = rows * slices * cols * padded_item
    stacked_pass = rows * slices * blocks * 2 * stacked_item
    initial_bytes = rows * (width * padded_item + blocks * 2 * stacked_item) if extra_s else 0
    read_bytes = padded_pass + pass_count * stacked_pass + initial_bytes
    side_bytes = sum(rows * (width if kind is Kind.OUTPUT else blocks) * spec.dtype.itemsize
                     for kind, spec in zip(output_kinds, output_specs, strict=True))
    out_item = padded_item if out_dtype is None else jnp.dtype(out_dtype).itemsize
    written = rows * (width * out_item + stats_writers * 2 * stacked_item)
    total_device_bytes = read_bytes + side_bytes + written
    # A program's dependent passes each wait on chunk loads before the next (1 pass on one chunk, 2 passes
    # stats-then-values on several, `means.merged_state_chunked`).
    waited = cost.Chain(whole_copies=float(passes), whole_copy_bytes=read_bytes / launched)
    # A Triton launch's per-slot slope (`_triton_slot_span`), the copies' path's alternative rather than
    # added to its waits.
    slots = (() if family is not None
             else (cost.Chain(span=_triton_slot_span(block, total_slices, passes=pass_count)),))
    rereads = 0
    if target.l2_rate and target.l2_bytes:
        # Each partial value and stat is cold once; later passes and other channel blocks can reuse it
        # if the touched slices, inputs and outputs fit the part's L2 together. This assumes locality,
        # not guaranteed hits. No measured rate or insufficient capacity: keep all passes at DRAM.
        values = _sector_bytes(padded.shape, (batch, slices, queries, heads, cols), padded_item)
        stats = _sector_bytes(stacked.shape, (batch, 2, heads, slices, queries), stacked_item)
        other = whole(rows * width * out_item, SECTOR)
        if out_dtype is None:
            other += 2 * whole(rows * stacked_item, SECTOR)
        other += sum(whole(math.prod(spec.shape) * spec.dtype.itemsize, SECTOR)
                     for spec in (*extra_s, *output_specs))
        if values + stats + other <= target.l2_bytes:
            # Work.l2_bytes prices repeated payload only, not all L2 sector transfers: the cold fills
            # also pass through L2. Leave side reads, initial-state reads and stores at their old price.
            unique = rows * slices * (cols * padded_item + 2 * stacked_item)
            rereads = max(0, (read_bytes - initial_bytes) - unique)
            total_device_bytes = values + stats + initial_bytes + side_bytes + written
    total = emitted_total.replace(device_bytes=total_device_bytes, l2_bytes=rereads, kernels=1.0,
                                  span=float(passes), chains=(*emitted_total.chains, waited, *slots))
    return total, launched, block_roles


def _candidate_for_block(launch: MergeLaunch, block: int, target: targets.GpuTarget, family: str | None,
                         epilogue: str | None, *, calibrated: bool, warps: float) -> _BlockCandidate:
    """Price `_block_work` for `block` on `target`, quoting via `emission.quote_emitted` when Layer 2
    calibration is active for `(target, "rows")` and preserving the analytical baseline otherwise."""
    total, launched, block_roles = _block_work(launch, block, target, family, epilogue)
    if launched == 0:
        return _BlockCandidate(block, total, 0, 0.0)
    if calibrated:
        # Mosaic GPU `merged_mosaic` (`family is not None`) uses zero SMEM (`merged_mosaic.py:90`);
        # Triton (`family is None`) SMEM is compiler-internal.
        emitted_launch = cost.EmittedLaunch(
            "merge", total, launched, 1, warps, tuple(role.live for role in block_roles),
            shared_bytes_cta=0 if family is not None else None,
        )
        seconds = cost.quote_emitted((emitted_launch,), target).calibrated(target, "rows")
    else:
        seconds = cost.launch_seconds(total, launched, target)
    return _BlockCandidate(block, total, launched, seconds)


TRITON_THREADS = emission.TRITON_WARPS * mgpu_utils.WARP_SIZE
"""A Pallas Triton merge program's threads: Pallas Triton's default warps, its launch naming none (`_launch`,
`emission.TRITON_WARPS`)."""


def _triton_slot_span(block: int, total_slices: int, *, passes: int = 3) -> float:
    """A Pallas Triton merge's waited span across its dependent chunked `passes` (1 on one chunk, 2
    stats-then-values on several, `means.merged_state_chunked`), scaled by
    values-per-thread relative to 4 (`held / 4` above 4, `(held / 4) ** 0.27` below)."""
    width = merged_mosaic.chunk_slices(total_slices, mosaic=False)
    steps = float(passes * -(-total_slices // width) * width)
    held = block * width / TRITON_THREADS
    return steps * (held / 4 if held >= 4 else (held / 4) ** 0.27)


def priced_launch(
    launch: MergeLaunch, target: targets.GpuTarget, *, calibrated: bool = True,
) -> float | None:
    """Price a native merge with the lowering and channel block the call selects, or None when exhausted.
    Pass `calibrated=False` when combining with an uncalibrated caller launch on the analytical scale."""
    if not launch.native:
        return None
    merge = selection.forced(generation.Choice.MERGE)
    selected = _selected_candidate(launch, target, merge=merge)
    if selected is None:
        return None
    return selected.seconds if calibrated else cost.launch_seconds(selected.work, selected.programs, target)


def _mosaic_op(launch: MergeLaunch, target: targets.GpuTarget) -> "MergedPadded":
    """Construct the Mosaic `MergedPadded` op matching `_on_cuda` for `launch` on `target`."""
    return MergedPadded(
        **launch.call._asdict(), family=targets.family(target.generation) or "mma.sync",
        output_dtypes=tuple(kept_dtype(side.dtype) for side in launch.sides),
    )


def _selected_candidate(launch: MergeLaunch, target: targets.GpuTarget, *, merge: str | None
                        ) -> _BlockCandidate | None:
    """Resolve the channel block `_on_cuda` selects (honoring Mosaic pins, stored tuning picks, in-process
    refusals, and persisted assembler verdicts without compiling candidates), returning None if exhausted."""
    if not _uses_mosaic(target, merge):
        return _planned_candidate(launch, target, merge=merge)
    with generation.as_target(target):
        op = _mosaic_op(launch, target)
        ba = op.bind(launch.padded, launch.stacked, (*launch.initial, *launch.sides))
        selected = op.selected_config(ba)
    if selected is None:
        return None
    family = targets.family(target.generation)
    calibrated = cost.calibration_active(target, "rows")
    warps = float(merged_mosaic.THREADS // mgpu_utils.WARP_SIZE)
    tile = max(selected.block, 64)
    with generation.as_target(target):
        epilogue = _hook_program(launch.call.output_mod, launch.call.output_kinds, launch.sides, 2, tile)
    return _candidate_for_block(launch, selected.block, target, family, epilogue,
                                calibrated=calibrated, warps=warps)


def _candidate_blocks(width: int, total_slices: int, *, mosaic: bool) -> tuple[int, ...]:
    """Legal power-of-two channel blocks for `width` and `total_slices`, largest first."""
    channels = 1 << (width - 1).bit_length()
    chunk = merged_mosaic.chunk_slices(total_slices, mosaic=mosaic)
    blocks = tuple(block for block in (channels >> shift for shift in range(channels.bit_length()))
                   if block * chunk >= merged_mosaic.THREADS)
    return blocks or (channels,)


def _planned_candidate(launch: MergeLaunch, target: targets.GpuTarget, *, merge: str | None
                       ) -> _BlockCandidate:
    """Choose the fastest channel block, gating warp-aware `emission.quote_emitted` calibration on active
    `(target, "rows")` cells so uncalibrated targets retain their exact analytical baseline (rows 18914,
    18917)."""
    from dew.algebra import fusion

    call = launch.call
    family = targets.family(target.generation) if _uses_mosaic(target, merge) else None
    calibrated = cost.calibration_active(target, "rows")
    warps = float(merged_mosaic.THREADS // mgpu_utils.WARP_SIZE if family is not None
                  else emission.TRITON_WARPS)
    blocks = _candidate_blocks(call.width, launch.slices, mosaic=family is not None)
    rows = 2 if family is not None else 1
    tiles = {block: max(block, 64) if family is not None else block for block in blocks}
    with generation.as_target(target):
        hooks = {tile: _hook_program(call.output_mod, call.output_kinds, launch.sides, rows, tile)
                 for tile in dict.fromkeys(tiles.values())}
    # Hold program digests only. A hook may close over a model's arrays.
    key = (launch._replace(call=call._replace(output_mod=None)), tuple(hooks.items()), family,
           target, fusion.choice_context(), calibrated)

    def compute() -> _BlockCandidate:
        candidates = [
            _candidate_for_block(launch, block, target, family, hooks[tiles[block]],
                                 calibrated=calibrated, warps=warps)
            for block in blocks
        ]
        return min(candidates, key=lambda cand: (cand.seconds, -cand.block))

    return _cache.holding(_PLANNED, key, compute, PLANNED_HELD)


def _hook_program(hook, kinds: tuple[Kind, ...], sides: tuple, rows: int, width: int) -> str | None:
    """A merge hook at the backend's actual fragment, with floating sides read as fp32."""
    if hook is None or isinstance(hook, str):
        return hook
    shapes = {Kind.HEAD: (), Kind.QUERY: (rows, 1), Kind.OUTPUT: (rows, width)}
    params = (jax.ShapeDtypeStruct(shapes[kind], jnp.float32 if jnp.issubdtype(side.dtype, jnp.floating)
                                   else side.dtype) for kind, side in zip(kinds, sides, strict=True))
    return tuning.program(hook, jax.ShapeDtypeStruct((rows, width), jnp.float32), *params)


_PLANNED: collections.OrderedDict = collections.OrderedDict()
_MERGE_ROLES: collections.OrderedDict = collections.OrderedDict()
PLANNED_HELD = 256
"""The merge blocks `_planned_candidate` and emitted role tuples `_block_work` hold, LRU-evicted."""


def launch_work(equation, target: targets.GpuTarget) -> cost.Work | None:
    """Read a traced merge's actual operand shapes and selected lowering, including pins and fallbacks."""
    params = dict(equation.params)
    backend = params.pop("merge")
    launch = _Merge(**params).typed(*(arg.aval for arg in equation.invars))
    if not launch.native:
        return None
    selected = _selected_candidate(launch, target, merge=backend)
    return None if selected is None else selected.work


MOSAIC_SLOWER = frozenset({"sm80", "sm90", "sm120"})
"""The generations whose Mosaic GPU merge measured slower than its Pallas Triton launch, which serves them
by default (kernel-templates.md §7), hooked or unhooked, unless `generation.chosen(merge=...)` overrides
(`_uses_mosaic`)."""


def _uses_mosaic(target: targets.GpuTarget, merge: str | None = None) -> bool:
    """Whether `target` lowers `merged_padded` on Mosaic GPU (NVIDIA sm80+ instruction families) rather than
    the Pallas Triton launch, kept for pre-Ampere CUDA GPUs (`platform="cuda"`) and, by default, for a merge
    on the generations where Mosaic measured slower (`MOSAIC_SLOWER`, hooked or not); `merge`, the lowering
    `generation.chosen(merge=...)` named where the merge traced (`selection.forced`, held in its parameters),
    selects either backend on a Mosaic GPU family."""
    family = targets.family(target.generation)
    if family is None or family == "tpu":
        return False
    default = "triton" if target.generation in MOSAIC_SLOWER else "mosaic"
    return (merge or default) == "mosaic"


@dataclasses.dataclass(frozen=True)
class MergeConfig:
    """One Mosaic GPU merge launch's configuration: the channels a program merges."""

    block: int


@dataclasses.dataclass(frozen=True)
class MergedPadded(tuning.KernelOp):
    """A split walk's Mosaic GPU merge (`merged_mosaic.launch`) as a certified launch: its channel
    block derived by `_planned_block` and certified before its program lowers (`report.certified`)."""

    HOOKS: ClassVar[tuple[str, ...]] = ("output_mod",)
    calibration_family: ClassVar[str | None] = "rows"

    units: windows.Units = dataclasses.field(default_factory=windows.Units)
    queries: int = 1
    width: int = 1
    raw_scale: float | None = None
    out_dtype: np.dtype | None = None
    out_heads: int | None = None
    output_mod: Callable | None = None
    output_kinds: tuple[Kind, ...] = ()
    output_dtypes: tuple[str, ...] = ()
    family: str = "mma.sync"
    normalized: bool = False
    massless: bool = False

    config_cls: ClassVar[type[MergeConfig]] = MergeConfig

    def traced(self, name: str, value: Callable | str | None) -> str | None:
        del name
        sides = tuple(jax.ShapeDtypeStruct((), dtype) for dtype in self.output_dtypes)
        return _hook_program(value, self.output_kinds, sides, 2, self.width)

    def _call(self) -> _Merge:
        return _Merge(self.units, self.queries, self.width, self.raw_scale, self.out_dtype, self.out_heads,
                      self.output_mod, self.output_kinds, self.normalized, self.massless)

    def _planned(self, ba, target) -> tuple[MergeLaunch, MergeConfig]:
        launch = self._call().typed(ba.arguments["padded"], ba.arguments["stacked"],
                                    *ba.arguments.get("extra", ()))
        return launch, MergeConfig(_planned_candidate(launch, target, merge="mosaic").block)

    def _get_heuristics_config(self, ba) -> MergeConfig:
        return self._planned(ba, generation.gpu_target())[1]

    def selected_config(self, ba) -> MergeConfig | None:
        """Select the Mosaic channel block matching `taken` without compiling: explicit pin or admitted
        tuning pick, else the first `remaining` block not refused in-process or in persisted verdicts."""
        if (selected := self.chosen(ba)) is not None:
            return selected if isinstance(selected, MergeConfig) else None
        passed: list = []
        while True:
            with report.read_past(self, ba, passed) if passed else contextlib.nullcontext():
                candidate = self.remaining(ba)
            if candidate is None:
                return None
            if not (refused := report.refused_before(self, ba, candidate)):
                return candidate
            passed.append((candidate, refused))

    def remaining(self, ba) -> MergeConfig | None:
        target = generation.gpu_target()
        launch, derived = self._planned(ba, target)
        if not refusals.refused(self, ba, derived, target):
            return derived
        for block in _candidate_blocks(self.width, launch.slices, mosaic=True):
            candidate = MergeConfig(block)
            if not refusals.refused(self, ba, candidate, target):
                return candidate
        return None

    def pinnable(self, ba, config) -> bool:
        del ba
        if not isinstance(config, MergeConfig) or config.block <= 0:
            return False
        channels = 1 << (self.width - 1).bit_length()
        return (config.block & (config.block - 1)) == 0 and config.block <= channels

    def unpinnable(self, ba, config) -> str:
        del ba
        if not isinstance(config, MergeConfig):
            return f"it is no {self.config_cls.__name__}"
        channels = 1 << (self.width - 1).bit_length()
        return f"block {config.block} is not a positive power of two <= {channels}"

    def _fwd(self, padded: jax.Array, stacked: jax.Array, extra: tuple[jax.Array, ...] = (), *,
             config: MergeConfig, return_residuals: bool = False):
        del return_residuals
        return merged_mosaic.launch(padded, stacked, *extra, **self._call()._asdict(), block=config.block,
                                    family=self.family), None


def _triton_output_specs(out_args: Sequence, output_kinds: tuple[Kind, ...], *, group: int,
                         block: int) -> list[pl.BlockSpec]:
    """Pallas Triton `BlockSpec`s for `output_params` indexed at `(b, out_t, out_h, c)`."""
    specs: list[pl.BlockSpec] = []
    for arg, kind in zip(out_args, output_kinds, strict=True):
        if kind is Kind.HEAD:
            specs.append(pl.BlockSpec((None,), lambda b, q, h, c: (h * group + q % group,)))
        elif kind is Kind.QUERY:
            s0, s1 = arg.shape[0], arg.shape[1]
            specs.append(pl.BlockSpec(
                (None, None, None),
                lambda b, q, h, c, s0=s0, s1=s1: (0 if s0 == 1 else b,
                                                  0 if s1 == 1 else h * group + q % group, q // group)))
        else:
            s0 = arg.shape[0]
            specs.append(pl.BlockSpec(
                (None, None, None, block),
                lambda b, q, h, c, s0=s0: (0 if s0 == 1 else b, q // group, h * group + q % group, c)))
    return specs


def _launch(padded, stacked, *extra, units: windows.Units, queries: int, width: int, block: int,
            raw_scale: float | None = None, out_dtype=None, out_heads: int | None = None,
            output_mod: Callable | None = None, output_kinds: tuple[Kind, ...] = (),
            normalized: bool = False, massless: bool = False):
    """`_value` as one launch, a program a row's `block` of channels, its slices (plus any raw `Initial`
    state normalized in-kernel) read a chunk at a time by `finished_merged_chunked`. When `out_dtype` and
    `out_heads` are given, finishes, applies optional `output_mod`, casts and ungroups into
    `[B, T, out_heads, width]` directly in the store."""
    batch, slices, _, heads, _ = padded.shape
    init_args, out_args = merged_mosaic.split_extra(extra, output_kinds)
    has_initial = bool(init_args)
    total_slices = slices + int(has_initial)
    chunk = merged_mosaic.chunk_slices(total_slices, mosaic=False)
    tile = 1 << (whole(total_slices, chunk) - 1).bit_length()
    channels = 1 << (width - 1).bit_length()
    n_init = len(init_args)
    n_params = len(output_kinds)
    def merge(out_ref, maxima_ref, totals_ref, *rest):
        init_refs = rest[:n_init]
        param_refs = rest[n_init:n_init + n_params]
        out_refs = rest[n_init + n_params:]
        if has_initial:
            init_m_ref, init_t_ref, init_acc_ref = init_refs
            raw_t = init_t_ref[...].reshape(1, 1)
            raw_m = init_m_ref[...].reshape(1, 1)
            raw_acc = init_acc_ref[...].reshape(1, 1, block)
            init_state: algebra.Partial | None = algebra.initial_state(
                units, algebra.Partial(raw_acc, raw_m, raw_t), raw_scale=raw_scale, normalized=normalized)
        else:
            init_state = None

        def read(start, stats):
            at = pl.ds(start, chunk)
            maximum = maxima_ref[0, at].reshape(chunk, 1)
            total = totals_ref[0, at].reshape(chunk, 1)
            return None if stats else out_ref[at], maximum, total

        state = merged_mosaic.merge_chunks(units, slices, chunk, read, init_state, massless=massless)
        if out_dtype is not None:
            (merged_ref,) = out_refs
            acc = state.acc
            if output_mod is not None:
                vals = tuple(
                    (v.reshape((1, 1)) if kind is Kind.QUERY
                     else v.reshape((1, block)) if kind is Kind.OUTPUT else v)
                    for ref, kind in zip(param_refs, output_kinds, strict=True)
                    for v in (ref[...].astype(jnp.float32)
                              if jnp.issubdtype(ref.dtype, jnp.floating) else ref[...],))
                acc = output_mod(acc, *vals)
            merged_ref[...] = acc.astype(out_dtype)
        else:
            merged_ref, maximum_ref, total_ref = out_refs
            merged_ref[...] = state.acc

            @pl.when(pl.program_id(3) == 0)
            def _():
                maximum_ref[...] = state.m
                total_ref[...] = state.total

    rows = (batch, queries, heads)
    in_specs = [pl.BlockSpec((None, tile, None, 1, block), lambda b, q, h, c: (b, 0, q, h, c)),
                pl.BlockSpec((None, None, 1, tile, None), lambda b, q, h, c: (b, 0, h, 0, q)),
                pl.BlockSpec((None, None, 1, tile, None), lambda b, q, h, c: (b, 1, h, 0, q))]
    if has_initial:
        init_row = pl.BlockSpec((None, 1, None), lambda b, q, h, c: (b, h, q))
        in_specs.extend([init_row, init_row,
                         pl.BlockSpec((None, 1, None, block), lambda b, q, h, c: (b, h, q, c))])
    if out_dtype is not None:
        assert out_heads is not None
        group = out_heads // heads
        in_specs.extend(_triton_output_specs(out_args, output_kinds, group=group, block=block))
        out_specs = [pl.BlockSpec((None, None, 1, block),
                                  lambda b, q, h, c: (b, q // group, h * group + q % group, c))]
    else:
        row = pl.BlockSpec((None, None, 1), lambda b, q, h, c: (b, q, h))
        out_specs = [pl.BlockSpec((None, None, 1, block), lambda b, q, h, c: (b, q, h, c)), row, row]
    out_shape = merged_mosaic.result_shapes(padded, stacked, queries, width, out_dtype, out_heads)
    return tuple(launches.pallas_call(
        merge, name="merged_padded", grid=(*rows, channels // block),
        in_specs=in_specs, out_specs=out_specs, out_shape=list(out_shape),
        compiler_params=pltriton.CompilerParams(),
    )(padded, stacked, stacked, *extra))


def _on_cuda(padded, stacked, *extra, merge=None, **params):
    """Lower native states through the selected backend. Empty and wide calls keep the law's path."""
    launch = _Merge(**params).typed(padded, stacked, *extra)
    if not launch.native or not (padded.shape[0] and launch.call.queries and padded.shape[3]):
        return _value(padded, stacked, *extra, **params)
    target = generation.gpu_target()
    if _uses_mosaic(target, merge):
        return _mosaic_op(launch, target)(padded, stacked, tuple(extra))
    block = _planned_candidate(launch, target, merge=merge).block
    return _launch(padded, stacked, *extra, **params, block=block)


mlir.register_lowering(merged_padded_p, mlir.lower_fun(_on_cuda, multiple_results=True), platform="cuda")
