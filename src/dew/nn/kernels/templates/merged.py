"""A split walk's slices merged where its launch wrote them, beside an initial state where a call resumes one:
on a CUDA GPU one shared Pallas launch (`_kernel`), its lowering the merge choice's (`_uses_mosaic`:
Pallas Triton by default on generations in `MOSAIC_SLOWER`, Mosaic GPU elsewhere;
`generation.chosen(merge=...)` names one), and the law's own XLA path elsewhere and under differentiation.

A decode step's walk splits a row's keys across programs (`attention_decode`), each slice's output, maximum
and denominator padded to its launch's tile of rows. The law merges them (`attention_algebra.merged_state`:
`slice_state` of each, then `finished_merged`), which in XLA splits slicing, selection, and final reduction
across separate launches. `merged_padded` takes the launch's padded arrays in place; on a CUDA GPU it lowers
as one Pallas launch (`merged_mosaic`'s Mosaic GPU or Pallas Triton) that runs the law's own functions on each
row (`slice_state`, `finished_merged`), and on non-CUDA platforms and under differentiation as the law's path
(`_value`), which its derivative always is (a `jax.custom_jvp` whose rule is `jax.jvp` of `_value`).

Each program merges a row's slices, a (batch, query, key head) row's, over a block of its channels
(`_channel_block`: all of them where one block holds the row's width, else blocks of it), each forming the
law's work on the row's states (its factors, total and maximum, which no channel changes) and storing its
block's outputs, the row's statistics stored by the first block alone. A call with an initial state merges it
beside the slices on the law's path (`merged_split`)."""
import collections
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
from jax.custom_derivatives import SymbolicZero
from jax.experimental import pallas as pl
from jax.experimental.mosaic.gpu import utils as mgpu_utils
from jax.extend import core as jcore
from jax.interpreters import batching, mlir
from numpy.typing import DTypeLike

from dew import _cache
from dew.algebra import windows
from dew.nn import programs
from dew.nn.decode_geometry import ungrouped_rows
from dew.nn.derivative_kinds import KernelGlue
from dew.nn.derivatives import contracted, declared_tangent
from dew.nn.kernels import generation, launches, selection, targets, tuning
from dew.nn.kernels.templates import (
    after_walk,
    attention_algebra as algebra,
    cost,
    emission,
    emitted,
    merged_mosaic,
    mosaic,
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
    `[2, B, H, S, R]` trimmed to `queries` rows and `width` columns), optional raw `Initial` state, and
    optional fused `output_mod`/`output_params`, delegated directly to `algebra.merged_state`, a row of no
    mass NaN where the call reads it so (`massless`, `algebra.merged_massless`). When `out_dtype` and
    `out_heads` are given, finishes, ungroups, applies `output_mod` with its parameters as a
    launch keeps them (`kept_dtype`, `template.padded_call`'s), and casts to `[B, T, out_heads, width]`."""
    init_args, out_args = merged_mosaic.split_extra(extra, output_kinds)
    initial = Initial(*init_args, normalized=normalized) if init_args else None
    state = algebra.merged_state(units, padded[:, :, :queries, :, :width], stacked[0, ..., :queries],
                                 stacked[1, ..., :queries], initial=initial, raw_scale=raw_scale)
    if massless:
        state = algebra.merged_massless(state)
    if out_dtype is None:
        return tuple(state[:3])
    assert out_heads is not None
    ungrouped = ungrouped_rows(state.acc, out_heads)
    if output_mod is not None:
        # Its parameters in the dtype a launch's epilogue reads them (`kept_dtype`, `padded_call`'s), so a
        # single slice's fused hook and a merge's compute alike (an fp64 gate of 1 + 2^-25: 0 against 2^-25).
        params = tuple(Side(arg.astype(kept_dtype(arg.dtype)), kind)
                       for arg, kind in zip(out_args, output_kinds, strict=True))
        ungrouped = output_hooked_rows(ungrouped, output_mod, params)
    return (ungrouped.astype(out_dtype),)


def merged_split(spec: algebra.Forward, padded, stacked, *, queries: int, width: int,
                 initial: Initial | None = None) -> algebra.Partial:
    """A split walk's padded slices merged with the call's `initial` state where it has one, through
    `merged_padded` (one launch on a GPU, normalizing `initial` inside the launch)."""
    return merged_padded(spec, padded, stacked, queries=queries, width=width, initial=initial)


merged_padded_p = jcore.Primitive("merged_padded")
merged_padded_p.multiple_results = True


@merged_padded_p.def_abstract_eval
def _abstract(padded, stacked, *extra, units, queries, width, raw_scale=None, out_dtype=None,
              out_heads=None, output_mod=None, output_kinds=(), merge=None, normalized=False, massless=False):
    """The merge's result types, its value's (`_value`) as JAX types it: its shapes and dtypes, and the
    operands' shardings and manual axes (`shard_map`'s varying ones) as the law's own rules carry them.
    Types made fresh would drop them, causing `shard_map` manual-axis mismatches."""
    value = functools.partial(_value, units=units, queries=queries, width=width, raw_scale=raw_scale,
                              out_dtype=out_dtype, out_heads=out_heads, output_mod=output_mod,
                              output_kinds=output_kinds, normalized=normalized, massless=massless)
    operands = (padded, stacked, *extra)
    return pe.abstract_eval_fun(value, *operands,
                                debug_info=api_util.debug_info("merged_padded", value, operands, {}))
merged_padded_p.def_impl(functools.partial(dispatch.apply_primitive, merged_padded_p))
mlir.register_lowering(merged_padded_p, mlir.lower_fun(_value, multiple_results=True))


def _batched(args, dims, **params):
    """A batch of splits merged as one launch (`merged_padded_p` again, kept for a GPU's lowering): the
    batch folded into the splits' leading rows, `padded`'s `[N B, ...]`, `stacked`'s `[2, N B, ...]`, any
    initial state's `[N B, ...]` and any output hook parameters, an operand the batch does not map (JAX's
    `not_mapped`) broadcast or kept shared along it; each result unfolded."""
    padded, stacked, *extra = args
    size = next(arg.shape[dim] for arg, dim in zip(args, dims, strict=True) if dim is not None)

    def lead(arg, dim):
        return jnp.broadcast_to(arg, (size, *arg.shape)) if dim is None else jnp.moveaxis(arg, dim, 0)

    padded, stacked = lead(padded, dims[0]), lead(stacked, dims[1])
    # The extents folded and unfolded by name, so a batch of no splits (`size` 0) keeps its rows' count.
    batch = padded.shape[1]
    output_kinds = params.get("output_kinds", ())
    init_args, out_args = merged_mosaic.split_extra(extra, output_kinds)
    init_dims, out_dims = merged_mosaic.split_extra(dims[2:], output_kinds)
    if any(kind is Kind.HEAD and dim is not None for kind, dim in zip(output_kinds, out_dims, strict=True)):
        # Keep mapped `Kind.HEAD` scalar per example (rewriting it to `Kind.QUERY` changes its rank to
        # `[tokens, 1]` and breaks scalar-sensitive hooks).
        mapped = jax.vmap(functools.partial(_value, **params), in_axes=dims)(*args)
        return mapped, (0,) * len(mapped)
    folded_extra = []
    for arg, dim in zip(init_args, init_dims, strict=True):
        moved = lead(arg, dim)
        folded_extra.append(moved.reshape(size * batch, *moved.shape[2:]))
    for arg, dim, kind in zip(out_args, out_dims, output_kinds, strict=True):
        if kind is Kind.HEAD or (kind is Kind.QUERY and dim is None and arg.shape[0] == 1):
            folded_extra.append(arg)
        else:
            # Broadcast unmapped or size-1 leading axes across `(size, batch)` before folding.
            moved = lead(arg, dim)
            if kind is not Kind.QUERY or moved.shape[1] == 1:
                moved = jnp.broadcast_to(moved, (size, batch, *moved.shape[2:]))
            folded_extra.append(moved.reshape(size * batch, *moved.shape[2:]))
    folded = merged_padded_p.bind(padded.reshape(size * batch, *padded.shape[2:]),
                                  jnp.moveaxis(stacked, 0, 1).reshape(2, size * batch, *stacked.shape[3:]),
                                  *folded_extra, **params)
    return tuple(merge.reshape(size, batch, *merge.shape[1:]) for merge in folded), (0,) * len(folded)


batching.primitive_batchers[merged_padded_p] = _batched


class MergeLaunch(NamedTuple):
    """One `merged_padded` launch's signature (`merge_launch`), which its execution (`merged_padded`,
    `merged_finished`) launches and its price (`priced_launch`) reads alike: its walk's units, the rows and
    columns it keeps, the raw scale an initial state's logits take (`spec.raw`), the dtype and heads it
    writes finished (None where it writes a state), its output hook, whether its initial state holds its
    output (`Initial.normalized`), whether it reads a finished row of no mass NaN (`massless`), and its
    operands' types: the initial state's `(m, total, acc)`, the slices' `padded` and `stacked`."""

    units: windows.Units
    queries: int
    width: int
    raw_scale: float | None
    out_dtype: np.dtype | None
    out_heads: int | None
    output: Hook
    normalized: bool
    massless: bool
    initial: tuple[jax.ShapeDtypeStruct, ...]
    padded: jax.ShapeDtypeStruct
    stacked: jax.ShapeDtypeStruct

    @property
    def native(self) -> bool:
        """Whether a CUDA GPU merges it in one launch (`_on_cuda`), else by the law's path in XLA."""
        return _native(self.stacked.dtype, tuple(part.dtype for part in self.initial),
                       tuple(side.value.dtype for side in self.output.sides))


def merge_launch(spec: algebra.Forward, padded, stacked, *, queries: int, width: int,
                 initial: Initial | None = None, out_dtype: DTypeLike | None = None,
                 out_heads: int | None = None, output: Hook = NO_HOOK) -> MergeLaunch:
    """A split walk's merge's launch (`MergeLaunch`) of its slices `padded` `[B, S, R, H, Dv]` and their
    maxima and denominators `stacked` `[2, B, H, S, R]` (arrays or their types), with an optional raw
    `Initial` state, finished to `out_dtype` over `out_heads` through `output` where they are given: a
    finished row of no mass NaN before `output` reads it where the call, from no initial state, reads it so
    (`algebra.Forward.massless_nan`, `algebra.merged_massless`). A merge to a state keeps such a
    row's zero: its step is unfinished, the row's keys others' to come."""
    if algebra.finished_form(spec) is not spec:
        raise ValueError("a split walk's merge takes its finished form's states (`finished_form`)")
    if (reason := output_hook_refusal(output)) is not None:
        raise ValueError(reason)

    def typed(x) -> jax.ShapeDtypeStruct:
        return jax.ShapeDtypeStruct(x.shape, x.dtype)

    states = () if initial is None else tuple(typed(x) for x in (initial.m, initial.total, initial.acc))
    raw_scale = spec.scale if (initial is not None and spec.raw) else None
    massless = spec.massless_nan and initial is None and out_dtype is not None
    return MergeLaunch(algebra.units_of(spec), queries, width, raw_scale,
                       None if out_dtype is None else jnp.dtype(out_dtype), out_heads, output,
                       initial is not None and initial.normalized, massless, states, typed(padded),
                       typed(stacked))


def _launch_merge(launch: MergeLaunch, padded: jax.Array, stacked: jax.Array,
                  initial: Initial | None) -> tuple:
    """`launch` run on its operands (`_merged`): its outputs, a state's three or a finished output."""
    init_extra = () if initial is None else (initial.m, initial.total, initial.acc)
    out_extra = tuple(side.value for side in launch.output.sides)
    return _merged(launch.units, launch.queries, launch.width, launch.raw_scale, launch.out_dtype,
                   launch.out_heads, launch.output.fn, kinds_of(launch.output.sides), launch.normalized,
                   launch.massless, padded, stacked, *init_extra, *out_extra)


def merged_padded(spec: algebra.Forward, padded: jax.Array, stacked: jax.Array, *, queries: int,
                  width: int, initial: Initial | None = None) -> algebra.Partial:
    """A split walk's slices as its launch wrote them, padded (`padded` `[B, S, R, H, Dv]`, its maxima and
    denominators stacked `[2, B, H, S, R]`), merged with an optional raw `Initial` state (`[B, H, Q]` and
    `[B, H, Q, Dv]`, normalized inside the launch) into one finished state of their first `queries`
    rows and `width` columns (`merge_launch`)."""
    launch = merge_launch(spec, padded, stacked, queries=queries, width=width, initial=initial)
    return algebra.Partial(*_launch_merge(launch, padded, stacked, initial))


def merged_finished(spec: algebra.Forward, padded: jax.Array, stacked: jax.Array, *, queries: int,
                    width: int, out_dtype, out_heads: int, initial: Initial | None = None,
                    output: Hook = NO_HOOK) -> jax.Array:
    """`merged_padded` finished, ungrouped to `[B, queries // (out_heads // KV), out_heads, width]`, passed
    through an optional fused output hook (`output`), and cast to `out_dtype` inside the same
    launch, avoiding post-merge finish/transpose/hook/cast XLA fusions on a split decode step."""
    launch = merge_launch(spec, padded, stacked, queries=queries, width=width, initial=initial,
                          out_dtype=out_dtype, out_heads=out_heads, output=output)
    (out,) = _launch_merge(launch, padded, stacked, initial)
    return out


def _launched(units, queries, width, raw_scale, out_dtype, out_heads, output_mod, output_kinds, normalized,
              massless, *operands):
    """`merged_padded_p`'s value: one launch on a GPU (`_kernel`), the law's path elsewhere, its lowering
    the one `generation.chosen(merge=...)` names as it traces (`selection.forced`), held in its parameters
    so a lowering outside the `dew.kernels.use(merge=...)` scope still takes it."""
    return tuple(merged_padded_p.bind(*operands, units=units, queries=queries, width=width,
                                      raw_scale=raw_scale, out_dtype=out_dtype, out_heads=out_heads,
                                      output_mod=output_mod, output_kinds=output_kinds,
                                      merge=selection.forced(generation.Choice.MERGE), normalized=normalized,
                                      massless=massless))


def _tangent(units, queries, width, raw_scale, out_dtype, out_heads, output_mod, output_kinds, normalized,
             massless, primals, tangents):
    """The law's path's value and tangent (`jax.jvp` of `_value`) along the operands that move alone, one
    whose tangent is a symbolic zero held as the law's own rule holds it (`means._merged_state_jvp`): a
    differentiated step merges as the law does, keeping symbolic zeros uninstantiated so the law's
    ratio never moves along an exponential operand."""
    value = functools.partial(_value, units=units, queries=queries, width=width, raw_scale=raw_scale,
                              out_dtype=out_dtype, out_heads=out_heads, output_mod=output_mod,
                              output_kinds=output_kinds, normalized=normalized, massless=massless)
    live = [not isinstance(tangent, SymbolicZero) for tangent in tangents]
    if not any(live):
        out = value(*primals)
        return out, tuple(SymbolicZero(jax.typeof(x).to_tangent_aval()) for x in out)
    perturbed, fill = programs.holes(primals, live)
    moving = tuple(tangent for tangent, is_live in zip(tangents, live, strict=True) if is_live)
    return jax.jvp(lambda *active: value(*fill(active)), tuple(perturbed), moving)


_merged = contracted("test_a_padded_merges_derivatives_are_the_laws")(
    declared_tangent(KernelGlue(), _launched, _tangent, nondiff_argnums=(0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
                     symbolic_zeros=True))


def _chunks(slices: int, read: Callable[[jax.Array], tuple]) -> tuple[Callable, int]:
    """A row's `slices` as the law reads them a chunk at a time (`means.merged_state_chunked`), `(load,
    chunks)`: `read(start)` a chunk's outputs `[K, 1, C]`, maxima and denominators `[K, 1]` from slice
    `start`, `K` the law's width of a row of them (`windows.chunk_width`), its slots past the count held by
    none (`valid`)."""
    width = windows.chunk_width(slices)

    def load(c):
        start = mosaic.step_index(c) * width
        valid = start + jax.lax.broadcasted_iota(jnp.int32, (width, 1), 0) < slices
        return (*read(start), valid)

    return load, -(-slices // width)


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


def _merge_block_roles(units: windows.Units, padded: jax.ShapeDtypeStruct, stacked: jax.ShapeDtypeStruct,
                       extra_s: tuple[jax.ShapeDtypeStruct, ...], *, queries: int, width: int, block: int,
                       channels: int, blocks: int, total_slices: int, target: targets.GpuTarget,
                       has_initial: bool, raw_scale: float | None, out_dtype, out_heads: int | None,
                       family: str | None, output_mod: Callable | None, output_kinds: tuple[Kind, ...],
                       output_specs: tuple[jax.ShapeDtypeStruct, ...], normalized: bool,
                       massless: bool) -> tuple[emitted.Role, ...]:
    """Cached emitted body roles for `_launch_for_block`, shared across split counts of one chunk geometry."""
    from dew.algebra import fusion

    _, slices, _, heads, read_width = padded.shape
    same_blocks = (family is None or blocks == 1
                   or (out_dtype is not None and 2 * block <= min(width, read_width)))
    body_chunk = (max(windows.chunk_width(total_slices), 2) if family is not None
                  else windows.chunk_width(total_slices))
    body_chunks = -(-total_slices // body_chunk)
    chunk_key: bool | int = (body_chunks > 1) if algebra.fast_merge_eligible(units) else body_chunks
    first_chunk = min(slices, body_chunk)
    body_cols = min(width, read_width) if family is not None else min(channels, read_width)
    with generation.as_target(target):
        epilogue = _epilogue_programs(output_mod, output_kinds, output_specs, (block,),
                                      mosaic=family is not None)
    role_key = (units, body_chunk, first_chunk, chunk_key, same_blocks, block, width, body_cols,
                padded.dtype, stacked.dtype, has_initial, raw_scale, out_dtype, out_heads, heads,
                output_kinds, output_specs, epilogue, family, normalized, massless, target,
                fusion.choice_context())

    def trace_roles() -> tuple[emitted.Role, ...]:
        target_launch = (functools.partial(merged_mosaic.launch, family=family)
                         if family is not None else _launch)
        launch = functools.partial(
            target_launch, units=units, queries=queries, width=width, block=block, raw_scale=raw_scale,
            out_dtype=out_dtype, out_heads=out_heads, output_mod=output_mod, output_kinds=output_kinds,
            normalized=normalized, massless=massless)
        with generation.as_target(target):
            (kernel,) = (equation for equation in programs.equations(
                jax.make_jaxpr(launch)(padded, stacked, *extra_s, *output_specs).jaxpr)
                if programs.opaque(equation))
            body = kernel.params["jaxprs"][0] if "jaxprs" in kernel.params else kernel.params["jaxpr"]
            forms = emission.forms_of(kernel.params.get("compiler_params"))
            return emission.emitted(body, 1 if same_blocks else 2, "block" if family is not None else None,
                                    device=range(len(body.invars)), forms=forms).roles

    return _cache.holding(_MERGE_ROLES, role_key, trace_roles, PLANNED_HELD)


def _merge_role_work(role: emitted.Role, chunks: int, *, fast: bool) -> cost.Work:
    """Per-program emitted work of a merge role across `chunks` chunks on the fast or compensated path."""
    if fast:
        return role.fixed + sum((emission.repeated(walk, chunks - 1) for walk in role.walks), cost.Work())
    if len(role.walks) == 3:
        joining_walk, mean_walk, _ = role.walks
    elif role.walks:
        joining_walk, mean_walk = cost.Work(), role.walks[0]
    else:
        joining_walk = mean_walk = cost.Work()
    return role.fixed + emission.repeated(joining_walk, chunks - 1) + emission.repeated(mean_walk, 2 * chunks)


def _launch_for_block(units: windows.Units, padded: jax.ShapeDtypeStruct, stacked: jax.ShapeDtypeStruct,
                      queries: int, width: int, block: int, target: targets.GpuTarget,
                      has_initial: bool = False, raw_scale: float | None = None, out_dtype=None,
                      out_heads: int | None = None, family: str | None = None,
                      output_mod: Callable | None = None, output_kinds: tuple[Kind, ...] = (),
                      output_specs: tuple[jax.ShapeDtypeStruct, ...] = (), normalized: bool = False,
                      massless: bool = False) -> tuple[cost.Work, int]:
    """Full launch work and grid size at `block` channels for the selected backend (`merged_mosaic.launch`
    when `family` is set, else Pallas Triton `_launch`) on the common one-window path
    (`means.merged_state_chunked`): one anchor/hull joining pass plus one window's two dependent passes
    (`_placing` and `_summing`), for a span of `3 * chunks` steps; a Triton launch's path is priced per slot
    beside its copies' waits (`_triton_slot_span`). Device traffic charges
    `min(width, read_width)` channels per slice on Mosaic GPU (predicated loads) and `read_width` on Triton
    (physical ref bounds), `width` channels for output writes, initial-state reads, and `Kind.OUTPUT` hook
    reads, scalar hook reads per block, and row-stat stores once per row (`c_block == 0`, omitted when
    `out_dtype` finishes in-kernel)."""
    batch, slices, _, heads, read_width = padded.shape
    total_slices = slices + int(has_initial)
    channels = 1 << (width - 1).bit_length()
    chunks = -(-total_slices // windows.chunk_width(total_slices))
    blocks = channels // block
    rows = batch * queries * heads
    launched = rows * blocks
    if launched == 0:
        return cost.Work(), 0
    extra_s = ((jax.ShapeDtypeStruct((batch, heads, queries), stacked.dtype),
                jax.ShapeDtypeStruct((batch, heads, queries), stacked.dtype),
                jax.ShapeDtypeStruct((batch, heads, queries, width), padded.dtype)) if has_initial else ())
    block_roles = _merge_block_roles(
        units, padded, stacked, extra_s, queries=queries, width=width, block=block, channels=channels,
        blocks=blocks, total_slices=total_slices, target=target, has_initial=has_initial,
        raw_scale=raw_scale, out_dtype=out_dtype, out_heads=out_heads, family=family,
        output_mod=output_mod, output_kinds=output_kinds, output_specs=output_specs,
        normalized=normalized, massless=massless)
    fast = algebra.fast_merge_eligible(units)
    passes = chunks if fast else 3 * chunks
    padded_item, stacked_item = padded.dtype.itemsize, stacked.dtype.itemsize
    if family is not None:
        role0 = _merge_role_work(block_roles[0], chunks, fast=fast)
        role1 = role0 if len(block_roles) == 1 else _merge_role_work(block_roles[1], chunks, fast=fast)
        row_work = role0 + emission.repeated(role1, blocks - 1) if blocks > 1 else role0
        emitted_total = emission.repeated(row_work, rows)
        cols = min(width, read_width)  # Mosaic masks each lane past the logical width.
        stats_writers = (0 if out_dtype is not None else 1 if len(block_roles) == 1
                         or block_roles[0].fixed.device_bytes > block_roles[1].fixed.device_bytes else blocks)
    else:
        emitted_total = emission.repeated(_merge_role_work(block_roles[0], chunks, fast=fast), launched)
        cols = min(channels, read_width)  # Triton's BlockSpec stops at its physical extent.
        stats_writers = 0 if out_dtype is not None else 1
    padded_pass = rows * slices * cols * padded_item
    stacked_pass = rows * slices * blocks * 2 * stacked_item
    pass_bytes = padded_pass + stacked_pass
    initial_bytes = rows * (width * padded_item + blocks * 2 * stacked_item) if has_initial else 0
    read_bytes = ((padded_pass + (2 if chunks > 1 else 1) * stacked_pass if fast else 3 * pass_bytes)
                  + initial_bytes)
    side_bytes = sum(rows * (width if kind is Kind.OUTPUT else blocks) * spec.dtype.itemsize
                     for kind, spec in zip(output_kinds, output_specs, strict=True))
    out_item = padded_item if out_dtype is None else jnp.dtype(out_dtype).itemsize
    written = rows * (width * out_item + stats_writers * 2 * stacked_item)
    total_device_bytes = read_bytes + side_bytes + written
    # A program's passes each wait on its chunk's loads before the next (`means.merged_state_chunked`'s
    # joining, placing and summing passes, or the fast path's single value pass): the copies its dependent
    # path waits on, a part's copy latency each, over a program's reads and none of its stores.
    waited = cost.Chain(whole_copies=float(passes), whole_copy_bytes=read_bytes / launched)
    # A Triton launch's per-slot slope (`_triton_slot_span`), the copies' path's alternative rather than
    # added to its waits.
    slots = (() if family is not None
             else (cost.Chain(span=_triton_slot_span(block, total_slices, passes=1 if fast else 3)),))
    rereads = 0
    if target.l2_rate and target.l2_bytes:
        # Each partial value and stat is cold once; later passes and other channel blocks can reuse it
        # if the touched slices, inputs and outputs fit the part's L2 together. This assumes locality,
        # not guaranteed hits. No measured rate or insufficient capacity: keep all passes at DRAM.
        values = _sector_bytes(padded.shape, (batch, slices, queries, heads, cols), padded_item)
        stats = _sector_bytes(stacked.shape, (2, batch, heads, slices, queries), stacked_item)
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
    total = dataclasses.replace(emitted_total, device_bytes=total_device_bytes, l2_bytes=rereads, kernels=1.0,
                                span=float(passes), chains=(*emitted_total.chains, waited, *slots))
    return total, launched


TRITON_THREADS = emission.TRITON_WARPS * mgpu_utils.WARP_SIZE
"""A Pallas Triton merge program's threads: Pallas Triton's default warps, its launch naming none (`_launch`,
`emission.TRITON_WARPS`)."""


def _triton_slot_span(block: int, total_slices: int, *, passes: int = 3) -> float:
    """A Pallas Triton merge's waited span across its `passes` chunked passes (one on the guarded fast fold
    path, three on compensated `means.merged_state_chunked`), scaled by values-per-thread relative to 4
    (`held / 4` above 4, `(held / 4) ** 0.27` below)."""
    width = windows.chunk_width(total_slices)
    steps = float(passes * -(-total_slices // width) * width)
    held = block * width / TRITON_THREADS
    return steps * (held / 4 if held >= 4 else (held / 4) ** 0.27)


def priced_launch(launch: MergeLaunch, target: targets.GpuTarget) -> float | None:
    """The seconds of one native merge `launch` (`merge_launch`, the signature its execution launches) at its
    planned block (`_planned_block`), as that choice prices it (`cost.launch_seconds`: its programs' waves
    over the multiprocessors, each wave its programs' longest path), on the lowering, block and epilogue
    the launch takes (`_uses_mosaic`), at the lowering named where the merge traces
    (`selection.forced`); None where a CUDA GPU merges it by the law's path in XLA (`MergeLaunch.native`),
    which no launch's work prices."""
    if not launch.native:
        return None
    sides = launch.output.sides
    specs = tuple(jax.ShapeDtypeStruct(side.value.shape, side.value.dtype) for side in sides)
    _, work, launched = _planned_block(launch.units, launch.padded, launch.stacked, launch.queries,
                                       launch.width, target, bool(launch.initial), launch.raw_scale,
                                       launch.out_dtype, launch.out_heads, launch.output.fn, kinds_of(sides),
                                       specs, launch.normalized,
                                       merge=selection.forced(generation.Choice.MERGE),
                                       massless=launch.massless)
    return cost.launch_seconds(work, launched, target)


def _candidate_blocks(width: int, total_slices: int) -> tuple[int, ...]:
    """Legal power-of-two channel blocks for `width` and `total_slices`, largest first."""
    channels = 1 << (width - 1).bit_length()
    blocks = tuple(block for block in (channels >> shift for shift in range(channels.bit_length()))
                   if block * windows.chunk_width(total_slices) >= merged_mosaic.THREADS)
    return blocks or (channels,)


def _planned_block(units: windows.Units, padded: jax.ShapeDtypeStruct, stacked: jax.ShapeDtypeStruct,
                   queries: int, width: int, target: targets.GpuTarget, has_initial: bool = False,
                   raw_scale: float | None = None, out_dtype=None, out_heads: int | None = None,
                   output_mod: Callable | None = None, output_kinds: tuple[Kind, ...] = (),
                   output_specs: tuple[jax.ShapeDtypeStruct, ...] = (), normalized: bool = False,
                   merge: str | None = None, massless: bool = False
                   ) -> tuple[int, cost.Work, int]:
    """The channels a program of `_kernel` merges, that launch's total device work (`_launch_for_block`) and
    its programs, which its choice priced it at,
    on the lowering `merge` names (`_uses_mosaic`),
    held through `_cache.holding` (the one owner of what a process derives once and the facts it read) by the
    call's shapes, the target, the output hook as its epilogue computes it at each candidate
    block (`_epilogue_programs`) and the context a kernel of Dew's is chosen in (`fusion.choice_context`), the
    latest `PLANNED_HELD`."""
    from dew.algebra import fusion

    total_slices = padded.shape[1] + int(has_initial)
    blocks = _candidate_blocks(width, total_slices)
    # Traced for the target its launch is counted for (`_launch_for_block`), whatever the ambient one.
    mosaic = _uses_mosaic(target, merge)
    with generation.as_target(target):
        hooked = _epilogue_programs(output_mod, output_kinds, output_specs, blocks, mosaic=mosaic)
    key = (units, padded, stacked, queries, width, target, has_initial, raw_scale, out_dtype, out_heads,
           output_kinds, output_specs, hooked, mosaic, normalized, massless, fusion.choice_context())

    def compute() -> tuple[int, cost.Work, int]:
        family = targets.family(target.generation) if mosaic else None
        candidates = {block: _launch_for_block(
            units, padded, stacked, queries, width, block, target, has_initial, raw_scale, out_dtype,
            out_heads, family=family, output_mod=output_mod, output_kinds=output_kinds,
            output_specs=output_specs, normalized=normalized, massless=massless) for block in blocks}
        chosen = min(blocks, key=lambda block: (cost.launch_seconds(*candidates[block], target), -block))
        return chosen, *candidates[chosen]

    return _cache.holding(_PLANNED, key, compute, PLANNED_HELD)


def _epilogue_programs(output_mod: Callable | None, output_kinds: tuple[Kind, ...],
                       output_specs: tuple[jax.ShapeDtypeStruct, ...], blocks: tuple[int, ...], *,
                       mosaic: bool) -> tuple[str, ...] | None:
    """What an output hook computes in a merge's epilogue at each of its candidate `blocks` of channels
    (`tuning.program`), as the launch calls it: Mosaic GPU's `[2, max(block, 64)]` fragment
    (`merged_mosaic._mgpu_load_output_param`), Pallas Triton's `[1, block]` row (`_launch`), the
    parameters' 16-bit floats widened to fp32 in both. None where the merge has no hook."""
    if output_mod is None:
        return None
    rows = 2 if mosaic else 1

    def operand(kind: Kind, spec: jax.ShapeDtypeStruct, tile: int) -> jax.ShapeDtypeStruct:
        dtype = jnp.float32 if jnp.issubdtype(spec.dtype, jnp.floating) else spec.dtype
        return jax.ShapeDtypeStruct({Kind.HEAD: (), Kind.QUERY: (rows, 1), Kind.OUTPUT: (rows, tile)}[kind],
                                    dtype)

    tiles = sorted({max(block, 64) if mosaic else block for block in blocks})
    return tuple(tuning.program(output_mod, jax.ShapeDtypeStruct((rows, tile), jnp.float32),
                                *(operand(kind, spec, tile)
                                  for kind, spec in zip(output_kinds, output_specs, strict=True)))
                 for tile in tiles)


_PLANNED: collections.OrderedDict = collections.OrderedDict()
_MERGE_ROLES: collections.OrderedDict = collections.OrderedDict()
PLANNED_HELD = 256
"""The merge blocks `_planned_block` and emitted role tuples `_launch_for_block` hold, LRU-evicted."""


def _channel_block(units: algebra.Forward | windows.Units, padded: jax.ShapeDtypeStruct,
                   stacked: jax.ShapeDtypeStruct, queries: int, width: int, target: targets.GpuTarget,
                   has_initial: bool = False, raw_scale: float | None = None, out_dtype=None,
                   out_heads: int | None = None) -> int:
    """The channels a program of `_kernel` merges for operands `padded` and `stacked` (`_launch`): of the
    powers of two from a row's channels down to the least whose chunk of slices holds an element a thread
    (`merged_mosaic.THREADS`), the one whose launch the cost model prices least (`_planned_block`), splitting
    channels across programs when a decode step has too few rows to fill the GPU."""
    return _planned_block(algebra.units_of(units), padded, stacked, queries, width, target, has_initial,
                          raw_scale, out_dtype, out_heads, merge=selection.forced(generation.Choice.MERGE))[0]


def launch_work(units: algebra.Forward | windows.Units, padded: jax.ShapeDtypeStruct,
                stacked: jax.ShapeDtypeStruct, queries: int, width: int, target: targets.GpuTarget,
                has_initial: bool = False, raw_scale: float | None = None, out_dtype=None,
                out_heads: int | None = None, output_mod: Callable | None = None,
                output_kinds: tuple[Kind, ...] = (),
                output_specs: tuple[jax.ShapeDtypeStruct, ...] = (), normalized: bool = False, *,
                traced: bool = False, merge: str | None = None, massless: bool = False) -> cost.Work:
    """One native `merged_padded` launch's device work at `_channel_block`'s chosen block (`_planned_block`):
    common-path arithmetic across the grid, valid device traffic with row-stat stores counted once per row,
    span `3 * chunks` (a Triton launch's waited path priced per slot via `_triton_slot_span`), one kernel;
    its initial state its output where `normalized` (`template.Initial.normalized`); on the lowering `merge`
    names where `traced` (a traced merge's own, `merged_padded_p`'s `merge`), else the one named here
    (`selection.forced`); its row of no mass read NaN where `massless` (`merge_launch`)."""
    return _planned_block(algebra.units_of(units), padded, stacked, queries, width, target, has_initial,
                          raw_scale, out_dtype, out_heads, output_mod, output_kinds, output_specs,
                          normalized, merge=merge if traced else selection.forced(generation.Choice.MERGE),
                          massless=massless)[1]


MOSAIC_SLOWER = frozenset({"sm80", "sm90"})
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
        if value is None or isinstance(value, str):
            return value
        layouts = {Kind.HEAD: (), Kind.QUERY: (2, 1), Kind.OUTPUT: (2, self.width)}
        params = [jax.ShapeDtypeStruct(layouts[kind], dtype)
                  for kind, dtype in zip(self.output_kinds, self.output_dtypes, strict=True)]
        return tuning.program(value, jax.ShapeDtypeStruct((2, self.width), jnp.float32), *params)

    def _get_heuristics_config(self, ba) -> MergeConfig:
        padded, stacked = ba.arguments["padded"], ba.arguments["stacked"]
        extra = ba.arguments.get("extra", ())
        padded_s = jax.ShapeDtypeStruct(padded.shape, padded.dtype)
        stacked_s = jax.ShapeDtypeStruct(stacked.shape, stacked.dtype)
        init_args, out_args = merged_mosaic.split_extra(extra, self.output_kinds)
        out_specs = tuple(jax.ShapeDtypeStruct(arg.shape, arg.dtype) for arg in out_args)
        block, *_ = _planned_block(
            self.units, padded_s, stacked_s, self.queries, self.width, generation.gpu_target(),
            bool(init_args), self.raw_scale, self.out_dtype, self.out_heads, self.output_mod,
            self.output_kinds, out_specs, self.normalized, merge="mosaic", massless=self.massless)
        return MergeConfig(block)

    def remaining(self, ba) -> MergeConfig | None:
        target = generation.gpu_target()
        derived = self._get_heuristics_config(ba)
        if not report.refused(self, ba, derived, target):
            return derived
        init_args, _ = merged_mosaic.split_extra(ba.arguments.get("extra", ()), self.output_kinds)
        total_slices = ba.arguments["padded"].shape[1] + int(bool(init_args))
        for block in _candidate_blocks(self.width, total_slices):
            candidate = MergeConfig(block)
            if not report.refused(self, ba, candidate, target):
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
        return merged_mosaic.launch(
            padded, stacked, *extra, units=self.units, queries=self.queries, width=self.width,
            block=config.block, raw_scale=self.raw_scale, out_dtype=self.out_dtype,
            out_heads=self.out_heads, output_mod=self.output_mod, output_kinds=self.output_kinds,
            family=self.family, normalized=self.normalized, massless=self.massless), None


def _kernel(padded, stacked, *extra, units: windows.Units, queries: int, width: int,
            raw_scale: float | None = None, out_dtype=None, out_heads: int | None = None,
            output_mod: Callable | None = None, output_kinds: tuple[Kind, ...] = (),
            merge: str | None = None, normalized: bool = False, massless: bool = False):
    """`_value` as one CUDA launch (`MergedPadded` on sm80+ Mosaic GPU families, `_launch` Triton fallback
    on pre-Ampere CUDA GPUs), a program a row's block of channels (`_channel_block`)."""
    batch, _, _, heads, _ = padded.shape
    if batch == 0 or queries == 0 or heads == 0:
        return _value(padded, stacked, *extra, units=units, queries=queries, width=width,
                      raw_scale=raw_scale, out_dtype=out_dtype, out_heads=out_heads,
                      output_mod=output_mod, output_kinds=output_kinds, normalized=normalized,
                      massless=massless)
    init_args, out_args = merged_mosaic.split_extra(extra, output_kinds)
    target = generation.gpu_target()
    out_specs = tuple(jax.ShapeDtypeStruct(arg.shape, arg.dtype) for arg in out_args)
    if _uses_mosaic(target, merge):
        dtype = None if out_dtype is None else jnp.dtype(out_dtype)
        family = targets.family(target.generation) or "mma.sync"
        out_dtypes = tuple(kept_dtype(arg.dtype) for arg in out_args)
        return MergedPadded(
            units=units, queries=queries, width=width, raw_scale=raw_scale, out_dtype=dtype,
            out_heads=out_heads, output_mod=output_mod, output_kinds=output_kinds,
            output_dtypes=out_dtypes, family=family, normalized=normalized, massless=massless)(
                padded, stacked, tuple(extra))
    padded_s, stacked_s = (jax.ShapeDtypeStruct(operand.shape, operand.dtype)
                           for operand in (padded, stacked))
    block, *_ = _planned_block(units, padded_s, stacked_s, queries, width, target, bool(init_args),
                              raw_scale, out_dtype, out_heads, output_mod, output_kinds, out_specs,
                              normalized, merge=merge, massless=massless)
    return _launch(
        padded, stacked, *extra, units=units, queries=queries, width=width, block=block,
        raw_scale=raw_scale, out_dtype=out_dtype, out_heads=out_heads, output_mod=output_mod,
        output_kinds=output_kinds, normalized=normalized, massless=massless)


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
    chunk = windows.chunk_width(total_slices)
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

        def _with_initial(start, maximum, total, out=None):
            if init_state is None:
                return (maximum, total) if out is None else (out, maximum, total)
            slice_pos = start + jax.lax.broadcasted_iota(jnp.int32, (chunk, 1), 0)
            is_init = slice_pos == slices
            maximum = jnp.where(is_init, init_state.m, maximum)
            total = jnp.where(is_init, init_state.total, total)
            return (maximum, total) if out is None else (jnp.where(is_init[..., None], init_state.acc, out),
                                                         maximum, total)

        def read_stats(start):
            at = pl.ds(start, chunk)
            return _with_initial(start, maxima_ref[0, at].reshape(chunk, 1),
                                 totals_ref[0, at].reshape(chunk, 1))

        def read(start):
            at = pl.ds(start, chunk)
            return _with_initial(start, maxima_ref[0, at].reshape(chunk, 1),
                                 totals_ref[0, at].reshape(chunk, 1), out_ref[at])

        load_chunk, num_chunks = _chunks(total_slices, read)
        load_stats = _chunks(total_slices, read_stats)[0]
        state = algebra.finished_merged_chunked(
            units, load_chunk, num_chunks, load_stats=load_stats, rare=after_walk.rare)
        if massless:
            state = algebra.merged_massless(state)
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
                pl.BlockSpec((None, None, 1, tile, None), lambda b, q, h, c: (0, b, h, 0, q)),
                pl.BlockSpec((None, None, 1, tile, None), lambda b, q, h, c: (1, b, h, 0, q))]
    if has_initial:
        init_row = pl.BlockSpec((None, 1, None), lambda b, q, h, c: (b, h, q))
        in_specs.extend([init_row, init_row,
                         pl.BlockSpec((None, 1, None, block), lambda b, q, h, c: (b, h, q, c))])
    if out_dtype is not None:
        assert out_heads is not None
        group = out_heads // heads
        tokens = queries // group
        in_specs.extend(_triton_output_specs(out_args, output_kinds, group=group, block=block))
        out_specs = [pl.BlockSpec((None, None, 1, block),
                                  lambda b, q, h, c: (b, q // group, h * group + q % group, c))]
        out_shape = [jax.ShapeDtypeStruct((batch, tokens, out_heads, width), out_dtype)]
    else:
        row = pl.BlockSpec((None, None, 1), lambda b, q, h, c: (b, q, h))
        out_specs = [pl.BlockSpec((None, None, 1, block), lambda b, q, h, c: (b, q, h, c)), row, row]
        out_shape = [jax.ShapeDtypeStruct((*rows, width), padded.dtype),
                     jax.ShapeDtypeStruct(rows, stacked.dtype), jax.ShapeDtypeStruct(rows, stacked.dtype)]
    return tuple(launches.pallas_call(
        merge, name="merged_padded", grid=(*rows, channels // block),
        in_specs=in_specs, out_specs=out_specs, out_shape=out_shape,
    )(padded, stacked, stacked, *extra))


def _on_cuda(padded, stacked, *extra, units: windows.Units, queries: int, width: int,
             raw_scale: float | None = None, out_dtype=None, out_heads: int | None = None,
             output_mod: Callable | None = None, output_kinds: tuple[Kind, ...] = (),
             merge: str | None = None, normalized: bool = False, massless: bool = False):
    """The merge on a CUDA GPU: one launch (`_kernel`) of fp32 states (with bf16/fp16/fp32/int output hook
    parameters); the law's path (`_value`) of any other's, a float64 truth's among them, whose constants
    Triton's float32 kernel holds none of."""
    init_args, out_args = merged_mosaic.split_extra(extra, output_kinds)
    native = _native(stacked.dtype, tuple(a.dtype for a in init_args), tuple(a.dtype for a in out_args))
    run = _kernel if native else _value
    return run(padded, stacked, *extra, units=units, queries=queries, width=width, raw_scale=raw_scale,
               out_dtype=out_dtype, out_heads=out_heads, output_mod=output_mod, output_kinds=output_kinds,
               merge=merge, normalized=normalized, massless=massless)


def _native(stacked_dtype, initial_dtypes: tuple, output_dtypes: tuple) -> bool:
    """Whether a CUDA GPU's merge launch takes these operands (`_on_cuda`): fp32 states and initial state,
    output hook parameters of no float64 (a float64 truth's merge the law's path, whose constants Triton's
    float32 kernel holds none of)."""
    return (stacked_dtype == jnp.float32 and all(dtype == jnp.float32 for dtype in initial_dtypes)
            and all(dtype != jnp.float64 for dtype in output_dtypes))


mlir.register_lowering(merged_padded_p, mlir.lower_fun(_on_cuda, multiple_results=True), platform="cuda")
