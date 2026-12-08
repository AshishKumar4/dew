"""The Mamba-2 chunked SSD scan as one Pallas kernel, for TPU.

`dew.nn.mixers.mamba2.chunk_ssd` splits a sequence into chunks of `C` steps
and, per batch element and head, runs

    y_i = sum_{j <= i} (C_i . B_j) exp(segsum_ij) x_j            (intra-chunk)
        + exp(acs_i) C_i S^T                                     (the carry)
    S' = exp(acs_C-1) S + sum_j exp(segsum_C-1,j) x_j B_j^T      (the write)

with `segsum_ij = sum_{j < k <= i} A dt_k`, `acs` its cumulative sum and `x`
carrying its `dt`. XLA's six einsums send every chunk's `[C, C]` segment
sums and Gram matrix and its `[P, N]` state through HBM; the kernel keeps
them in one program and writes only `y`, the final state and, for a
gradient, each chunk's entering state. Mosaic's grid is ordered and a
revisited window survives a step, so `grid=(batch, heads, chunks)` runs the
chunk innermost with the state in the shared output window. It takes the
operands as the XLA scan does, `[B, T, H, ...]` (`_chunk_scan`); the
heads go ahead of the time inside it, the one layout Mosaic blocks.

The backward is the hand-written reverse recurrence, `dS_n = exp(acs_C-1)
dS_n+1 + dy^T (C exp(acs))`, since autodiff would keep every chunk's
intermediates. The XLA path is the oracle and the scan for CPU and refused
geometries; a GPU runs what the scan's selector routes it to
(`recurrence_chunk.SCAN`: the recurrence template, or the port of mamba_ssm's
kernels where a cell declares it). tests/test_ssd_kernel.py holds the kernel to
`chunk_ssd` and its `jax.grad`.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.typing import DTypeLike

from dew.nn import derivative_kinds, derivatives
from dew.nn.kernels import launches
from dew.nn.precision import accurate_exp, vanishing

from . import generation

MIN_WIDTH = 8
"""The narrowest chunk, head width or state width the kernel is chosen for.
Below it a tile is mostly padding: 8 is Mosaic's sublane count."""

TPU_SUBLANES = MIN_WIDTH
TPU_LANES = 128
"""Mosaic TPU's physical fp32 tile shape `(8, 128)` (sublanes x lanes): each `[P, N]` state slice staged in
VMEM (`_whole`, carry) is padded to multiples of `(TPU_SUBLANES, TPU_LANES)`."""

MIN_CHUNK = 64
"""The shortest chunk the kernel is chosen for: an admission heuristic, not a
measured crossover (no TPU timing below 64 is on record). The intra-chunk term
is `C` times the carry's work, so a short chunk's program spends more of itself
on its own state recurrence than on the products it exists for. Re-time on a
v5e and a v6e before changing it."""

TPU_PROGRAM_WORDS = 1 << 20
"""The most fp32 words of one program's blocks the kernel is chosen for,
4 MiB (`_program_words`, one set of its blocks): an admission heuristic, not the
scoped VMEM limit Mosaic enforces nor a peak-allocation or buffering bound, which
each target's limits model apart. Re-time on a v5e and a v6e before changing
it."""

def scan_widths(width: int) -> int:
    """A scan kernel's padded width for a head or state `width`: the power of two at or past it, at least
    16 (shared by TPU/port admission and launch)."""
    return max(16, 1 << (width - 1).bit_length())


def _tiled_words(rows: int, cols: int) -> int:
    """The physical fp32 words of a `[rows, cols]` window staged in `(TPU_SUBLANES, TPU_LANES)` tiles."""
    padded_rows = ((rows + TPU_SUBLANES - 1) // TPU_SUBLANES) * TPU_SUBLANES
    padded_cols = ((cols + TPU_LANES - 1) // TPU_LANES) * TPU_LANES
    return padded_rows * padded_cols


def _program_words(chunk_size: int, head_dim: int, state_size: int, *, tables: int = 0,
                   rotations: int = 0) -> int:
    """The fp32 words one program holds: a chunk's `[C, C]` segment sums, its `[C, P]` input block, its two
    `[C, N]` blocks, its `[P, N]` carry state, any `tables` whole `[P, N]` state slices, and any `rotations`
    whole `[1, N]` rotation slices staged in VMEM for a forked call, each charged its physical `(8, 128)`
    TPU tile size."""
    return (chunk_size * chunk_size + chunk_size * (head_dim + 2 * state_size)
            + (1 + tables) * _tiled_words(head_dim, state_size)
            + rotations * _tiled_words(1, state_size))


def forked_tables(given: int, held: int, entry, product: str) -> int:
    """Whole `[P, N]` state slices staged in VMEM for a forked TPU scan (`_whole` specs in `_forward` and
    `_backward`): `given` table slots, `held` stored slots, and materialized entry writes when `entry` has
    nonzero rank, doubled outside forward where backward stages both input and output gradient tables."""
    entries = 0 if entry is None or not entry[0].shape[2] else entry[0].shape[1]
    return (given + held + entries) * (1 if product == 'forward' else 2)


def forked_rotations(forked, turns: int) -> int:
    """Whole `[1, N]` rotation rows (`cos`, `sin` `[B, H, D, 1, N]` via `_whole`) staged in VMEM for a turned
    forked TPU scan: two slices per document when `turns` and `forked` are active."""
    if not turns or forked is None:
        return 0
    return 2 * forked.loads.shape[1]


def ssd_kernel_runs(chunk_size: int, head_dim: int, state_size: int, backend: str, *,
                    dtype: DTypeLike, tables: int = 0, rotations: int = 0) -> bool:
    """Return whether the SSD kernel is chosen for this geometry and the scan's `dtype`.

    The kernel needs a tpu backend, a float32 scan (a wider scan takes the
    XLA path in its own dtype), a chunk of at least `MIN_CHUNK`, three
    power-of-two widths so that Mosaic's tiling wastes no lanes, and its blocks
    (including any forked `tables` whole `[P, N]` slices and `rotations` whole
    `[1, N]` slices) within `TPU_PROGRAM_WORDS`: both admission heuristics. A
    GPU's route is the selector's (`recurrence_chunk.SCAN`). (Historical, for
    this kernel's one-program form only: as Triton on an RTX 4080 it ran 6x to
    12x slower than XLA and overflowed shared memory at chunks of 128 and 256,
    docs/performance.md.)
    """
    if backend != 'tpu' or jnp.dtype(dtype) != jnp.float32:
        return False
    widths = (chunk_size, head_dim, state_size)
    if any(width < MIN_WIDTH or width & (width - 1) for width in widths):
        return False
    return (chunk_size >= MIN_CHUNK
            and _program_words(*widths, tables=tables, rotations=rotations) <= TPU_PROGRAM_WORDS)


def ssd_kernel_platform(chunk_size: int, head_dim: int, state_size: int, *,
                        dtype: DTypeLike, tables: int = 0, rotations: int = 0) -> str | None:
    """Return the backend to build this `dtype` scan's kernel for, or None for the XLA path.

    The scan's route is the selector's to report (`recurrence_chunk.SCAN`, `generation`'s Route
    collection), where the kernel report reads it (row 971)."""
    backend = generation.backend()
    return backend if ssd_kernel_runs(chunk_size, head_dim, state_size, backend, dtype=dtype,
                                      tables=tables, rotations=rotations) else None


def _triangles(size: int):
    """`below[i, k] = i >= k` and `above[k, j] = k > j`, the two triangles a
    chunk's segment sums are a product of."""
    rows = jax.lax.broadcasted_iota(jnp.int32, (size, size), 0)
    cols = jax.lax.broadcasted_iota(jnp.int32, (size, size), 1)
    return rows >= cols, rows > cols


def _segment_sums(a, below, above):
    """`out[i, j] = sum_{j < k <= i} a[k]`, `segment_sum` (the XLA path's
    spelling) as the matmul `(below * a) @ above`.

    Each entry sums its own range, which is what the accuracy here rests on:
    the difference `acs_i - acs_j` of two cumulative sums loses the chunk's
    whole accumulated magnitude to cancellation, and `exp` turns that into a
    relative error on every decay. Measured over tests/fixtures/mamba2, the
    difference form sits 3.3e-05 from the XLA path where this sits 1.9e-06.
    """
    from dew.algebra.error import mosaic_tpu_fp32_precision

    # Segment sums multiply `A dt` by a 0/1 matrix: a bf16 or tf32 pass would round the exponent itself,
    # which `exp` then carries into every decay the chunk applies.
    spread = jnp.where(below, a[None, :], 0.0)
    return spread, jax.lax.dot_general(spread, above.astype(spread.dtype),
                                       (((1,), (0,)), ((), ())),
                                       precision=mosaic_tpu_fp32_precision())


def _bottom(size: int):
    """`mask[i, j] = (i == C - 1)`, the bottom row of a `[C, C]` tile. Reading
    and writing that row is a masked reduction here because neither backend
    lowers a slice of a value."""
    return jax.lax.broadcasted_iota(jnp.int32, (size, size), 0) == jnp.int32(size - 1)


def _last_row(matrix):
    """The bottom row of a `[C, C]` matrix: `acs_C-1 - acs_j`, the decay from
    every step of the chunk to the state leaving it."""
    return jnp.sum(jnp.where(_bottom(matrix.shape[0]), matrix, 0.0), axis=0)


def _mm(lhs, rhs):
    """`lhs @ rhs`, the chunk's fp32 operands multiplied at least as exactly as IEEE fp32
    (`dew.algebra.error.mosaic_tpu_fp32_precision`), where a TPU's Pallas matmul at JAX's default takes one
    bf16 pass, since a chunk's products carry the recurrent state, whose rounding every later chunk reads
    compounded (template numerics review 2026-10-26 follow-up, P1-1: every Mamba-2 layer's scan on a TPU)."""
    from dew.algebra.error import mosaic_tpu_fp32_precision

    return jnp.matmul(lhs, rhs, precision=mosaic_tpu_fp32_precision())

def _read_mask(size: int, apart: int, below, above):
    """Intra-chunk read mask `[C, C]`: `below` (`i >= j`) when `apart == 0`, `above` (`i > j`) when
    `apart == 1`, or strictly earlier `apart`-token groups `(i // apart) > (j // apart)` (Mamba-3 MIMO)."""
    if apart == 0:
        return below
    if apart == 1:
        return above
    rows = jax.lax.broadcasted_iota(jnp.int32, (size, size), 0)
    cols = jax.lax.broadcasted_iota(jnp.int32, (size, size), 1)
    return (rows // apart) > (cols // apart)


def _swap_matrix(width: int):
    """Bit-exact `[N, N]` skew-symmetric pair-swap matrix taking `(a, b) -> (-b, a)` along axis `-1` so
    load rotations lower cleanly on Mosaic TPU via `_mm` with zero stride-2 lane slices (row 7940)."""
    rows = jax.lax.broadcasted_iota(jnp.int32, (width, width), 0)
    cols = jax.lax.broadcasted_iota(jnp.int32, (width, width), 1)
    even_col = (cols & jnp.int32(1)) == jnp.int32(0)
    even_row = (rows & jnp.int32(1)) == jnp.int32(0)
    return jnp.where((rows == cols + 1) & even_col, -1.0,
                     jnp.where((rows + 1 == cols) & even_row, 1.0, 0.0))


def _rotate_memory(mem, cos_row, sin_row):
    """Rotate adjacent key pairs of `mem` `[P, N]` by `(cos_row, sin_row)` `[1, N]` (duplicated per pair,
    `(1, 0)` on unturned or padded columns)."""
    swapped = _mm(mem, _swap_matrix(mem.shape[1]))
    base = mem * cos_row
    return jnp.where(jnp.broadcast_to(sin_row, mem.shape) == 0.0, base, base + swapped * sin_row)


TURN_LOAD_SCALE = 4.0
"""Power-of-two scale carried out of a turned forked load (`_opened`) until `_chunk_forward` /
`_chunk_backward` applies the decay so rotating large summed slots (`<= FLT_MAX`) stays finite first."""

_SPLIT_FLOOR = -65.0
"""Per-factor log-decay floor for 3-factor carry decays: `exp(-65) ~= 5.9e-29` keeps query/state scales well
above fp32 `tiny`, while `exp(-195)` spans `FLT_MAX` down to fp32's least subnormal (row 9660)."""


def _split_exp(exponent, live):
    """Split `exp(exponent)` (`exponent <= 0`, live where `live > 0`) into 3 normal fp32 factors `(f1, f2,
    f3)` whose product equals `exp(exponent)` without premature underflow; returns `(0, 0, 0)` where cut."""
    floor = jnp.asarray(_SPLIT_FLOOR, exponent.dtype)
    active = live > 0.0
    masked = jnp.where(active, exponent, 0.0)
    first = jnp.maximum(masked, floor)
    second = jnp.maximum(masked - first, floor)
    third = masked - first - second
    return (jnp.where(active, accurate_exp(first), 0.0),
            jnp.where(active, accurate_exp(second), 0.0),
            jnp.where(active, accurate_exp(third), 0.0))


def _chunk_weights(a, *, apart: int):
    """A chunk's cut-aware segment decays, active pair mask, and 3-factor split carry decays (`entered`,
    `leaving`, `alpha`) with their float32 live flags (`1.0` where no reset/vanishing token cuts the span
    and the cumulative exponent stays above `2 * vanishing(fp32)`)."""
    below, above = _triangles(a.shape[0])
    mask = _read_mask(a.shape[0], apart, below, above)
    vanish = jnp.asarray(vanishing(a.dtype), a.dtype)
    walk_floor = jnp.asarray(2.0 * vanishing(a.dtype), a.dtype)
    is_cut = a <= vanish
    cut_f = is_cut.astype(a.dtype)
    a_live = jnp.where(is_cut, 0.0, a)
    spread, segments = _segment_sums(a_live, below, above)
    cut_spread, seg_cuts = _segment_sums(cut_f, below, above)

    pair_live = mask & (seg_cuts == 0.0)
    decay = jnp.where(pair_live, accurate_exp(jnp.where(pair_live, segments, 0.0)), 0.0)
    active = pair_live & (decay > 0.0)

    entered_exp = jnp.sum(spread, axis=-1)
    entered_live = ((jnp.sum(cut_spread, axis=-1) == 0.0) & (entered_exp > walk_floor)).astype(a.dtype)
    leaving_exp = _last_row(segments)
    leaving_live = ((_last_row(seg_cuts) == 0.0) & (leaving_exp > walk_floor)).astype(a.dtype)
    alpha_exp = jnp.sum(a_live)
    alpha_live = ((jnp.sum(cut_f) == 0.0) & (alpha_exp > walk_floor)).astype(a.dtype)
    return (below, above, cut_f, active, decay, entered_live, _split_exp(entered_exp, entered_live),
            leaving_live, _split_exp(leaving_exp, leaving_live),
            alpha_live, _split_exp(alpha_exp, alpha_live))


def _gate_rows(weights, target):
    """Zero rows of 2-D `target` `[C, W]` where 1-D `weights` `[C]` is zero, comparing in `target`'s 2-D
    layout so Mosaic TPU sees no 1-D `i1` reshape or `(C, 1)` `i1` select (`layout.h:253`)."""
    return jnp.where(jnp.broadcast_to(weights[:, None], target.shape) > 0.0, target, 0.0)


def _gate_matrix(weight, target):
    """Zero 2-D `target` `[P, N]` when scalar `weight` is zero, comparing in `target`'s 2-D layout."""
    return jnp.where(jnp.broadcast_to(weight, target.shape) > 0.0, target, 0.0)


def _entered_dot(reader, memory, live, first, second, third, scale):
    """A live reader contracts the entering state before decay. Only where that dot itself
    exceeds FP32 do we need to move its leading decay into the reader. The final scale belongs
    to the state representation, not to the reader before contraction.
    """
    decayed = _decayed_dot(_gate_rows(live, reader), memory, first)
    return _gate_rows(live, ((decayed * second[:, None]) * third[:, None]) * scale)


def _decayed_dot(rows, matrix, decay):
    """`(rows * decay[:, None]) @ matrix`, contracted first and decayed after, each row's decay a factor of
    its row alone: decayed first, a small row times a decay past fp32's least rounds to zero before the
    contraction that keeps it (2^-64 times exp(-65), row 15307). Where the contraction exceeds fp32, the
    decay moves into the rows before it, as `_entered_dot` moves the entered state's."""
    raw = _mm(rows, matrix)

    def rescued():
        return jnp.where(jnp.isfinite(raw), raw * decay[:, None], _mm(rows * decay[:, None], matrix))

    # The second contraction behind a tile's branch, run where some entry is not finite (row 15321).
    return jax.lax.cond(jnp.all(jnp.isfinite(raw)), lambda: raw * decay[:, None], rescued)


def _chunk_forward(x, b, c, a, state, *, apart: int = 0, load_scale: float | jax.Array = 1.0):
    """One chunk in fp32: `x` `[C, P]` already scaled by `dt`, `b` and `c`
    `[C, N]`, `a` `[C]` the per-step `A dt`, `state` `[P, N]` entering it.
    Returns the chunk's output `[C, P]` and the state leaving it."""
    (_, _, _, active, decay, entered_live, (ef1, ef2, ef3),
     leaving_live, (lf1, lf2, lf3), alpha_live, (af1, af2, af3)) = _chunk_weights(a, apart=apart)
    gram = jnp.where(active, _mm(c, b.T), 0.0)
    y_carry = _entered_dot(c, state.T, entered_live, ef1, ef2, ef3, load_scale)
    y = _mm(gram * decay, x) + y_carry
    carry_out = (((_gate_matrix(alpha_live, state) * af1) * load_scale) * af2) * af3
    b_leave = _gate_rows(leaving_live, b) * lf1[:, None]
    x_leave = (_gate_rows(leaving_live, x) * lf2[:, None]) * lf3[:, None]
    return y, carry_out + _mm(x_leave.T, b_leave)


def _chunk_backward(x, b, c, a, state, dy, dnext, *, apart: int = 0,
                    load_scale: float | jax.Array = 1.0):
    """The reverse of `_chunk_forward` at one chunk. `dy` `[C, P]` and `dnext`
    `[P, N]` are the gradients of the chunk's output and of the state leaving
    it; returns those of `x`, `b`, `c`, `a` and the unscaled gradient of the
    memory that entered (`load_scale * state`)."""
    from dew.algebra.error import mosaic_tpu_fp32_precision

    (below, above, cut_f, active, decay, entered_live, (ef1, ef2, ef3),
     leaving_live, (lf1, lf2, lf3), alpha_live, (af1, af2, af3)) = _chunk_weights(a, apart=apart)

    gram = jnp.where(active, _mm(c, b.T), 0.0)
    outer = jnp.where(active, _mm(dy, x.T), 0.0)
    dgram = outer * decay
    b_live = _gate_rows(leaving_live, b)
    x_live = _gate_rows(leaving_live, x)
    db_write = (_gate_rows(leaving_live, _decayed_dot(x_live, dnext, lf1)) * lf2[:, None]) * lf3[:, None]
    dx_write = (_gate_rows(leaving_live, _decayed_dot(b_live, dnext.T, lf1)) * lf2[:, None]) * lf3[:, None]
    c_live = _gate_rows(entered_live, c)
    dy_f1 = _gate_rows(entered_live, dy) * ef1[:, None]
    dc_carry = _entered_dot(dy, state, entered_live, ef1, ef2, ef3, load_scale)
    dx = _mm((gram * decay).T, dy) + dx_write
    db = _mm(dgram.T, c) + db_write
    dc = _mm(dgram, b) + dc_carry
    # Sum decaying chunk terms smallest-first in 8-row TPU-aligned tiles without `load_scale` so dstate
    # matches reverse tokenwise without `lax.rev` (unimplemented in Mosaic TPU lowering) and never overflows
    # `load_scale * dnext` before unscaling forked slots.
    wc = (c_live * ef2[:, None]) * ef3[:, None]
    step = 8 if dy_f1.shape[0] % 8 == 0 else dy_f1.shape[0]
    # The chunk's reads summed among themselves first, the decayed carry added after, as the GPU's reverse
    # walk takes them (`recurrence_algebra.reverse_carried`): seeded with the carry, reads cancelling at
    # +-2^127 overflowed against it (row 15306).
    last = dy_f1.shape[0] - step
    reads = _mm(dy_f1[last:].T, wc[last:])
    for k in range(last - step, -1, -step):
        reads = reads + _mm(dy_f1[k:k + step].T, wc[k:k + step])
    dnext_live = _gate_matrix(alpha_live, dnext)
    carry = ((dnext_live * af1) * af2) * af3
    dstate = reads + carry

    def rescued():
        # Past fp32's range, the reads and the carry summed at half (exact for all but subnormals) and
        # doubled after: reads of one sign past 2^128 that the carry brings back in range stay finite (review
        # of row 15306's fix); a second read walk, behind the tile's branch (row 15321).
        halved = jnp.float32(0.5)
        half_reads = _mm(dy_f1[last:].T * halved, wc[last:])
        for k in range(last - step, -1, -step):
            half_reads = half_reads + _mm(dy_f1[k:k + step].T * halved, wc[k:k + step])
        return jnp.where(jnp.isfinite(dstate), dstate, (half_reads + carry * halved) * 2)

    dstate = jax.lax.cond(jnp.all(jnp.isfinite(dstate)), lambda: dstate, rescued)

    dleaving = jnp.sum(db_write * b_live, axis=1)
    dsegments = (jnp.where(active, outer * gram * decay, 0.0)
                 + jnp.where(_bottom(below.shape[0]), dleaving[None, :], 0.0))
    dspread = jax.lax.dot_general(dsegments, above.astype(dy.dtype), (((1,), (1,)), ((), ())),
                                  precision=mosaic_tpu_fp32_precision())
    # Every live step of the chunk feeds `acs` and the chunk's total alike, so what reaches those two spreads
    # back over the live steps of `a` rather than a cut.
    entered_da = jnp.broadcast_to(jnp.sum(dc_carry * c_live, axis=1)[:, None], dspread.shape)
    dspread = dspread + _gate_rows(entered_live, entered_da)
    carry_da = jnp.sum(((_gate_matrix(alpha_live, state) * af1) * load_scale) * ((dnext_live * af2) * af3))
    da = jnp.where(cut_f > 0.0, 0.0, jnp.sum(jnp.where(below, dspread, 0.0), axis=0) + carry_da)
    return dx, db, dc, da, dstate


def _tpu_forward(x_ref, b_ref, c_ref, a_ref, state_ref, y_ref, final_ref, *saved, apart: int = 0):
    """`grid=(batch, heads, chunks)` with the chunk innermost. `final_ref`'s
    window does not move with the chunk, so it carries the state as well as
    returning it; on the chunk that opens a head it holds nothing yet, and the
    state the caller passed is read instead."""
    opening = pl.program_id(2) == 0
    carried = jnp.where(opening, state_ref[...], final_ref[...])
    for entered_ref in saved:
        entered_ref[...] = carried
    y, leaving = _chunk_forward(x_ref[...], b_ref[...], c_ref[...], a_ref[...], carried, apart=apart)
    y_ref[...] = y
    final_ref[...] = leaving


def _tpu_backward(x_ref, b_ref, c_ref, a_ref, entered_ref, dy_ref, dfinal_ref, dx_ref, db_ref, dc_ref, da_ref,
                  dstate_ref, *, apart: int = 0):
    """`_tpu_forward` read backwards. The grid still counts up; the index maps
    hand it the chunks in reverse, and `dstate_ref` carries as `final_ref`
    did."""
    opening = pl.program_id(2) == 0
    dnext = jnp.where(opening, dfinal_ref[...], dstate_ref[...])
    dx, db, dc, da, dstate = _chunk_backward(
        x_ref[...], b_ref[...], c_ref[...], a_ref[...], entered_ref[...], dy_ref[...], dnext, apart=apart)
    dx_ref[...], db_ref[...], dc_ref[...], da_ref[...] = dx, db, dc, da
    dstate_ref[...] = dstate

def _marked(loads_ref, t):
    """Whether token `t` of a chunk opens one of its segments: its first, or a document's first (its `load`
    past -1, `recurrence_chunk.Chunk.loads`), read from the chunk's loads in scalar memory."""
    return (t == jnp.int32(0)) | (loads_ref[0, t] >= jnp.int32(0))


def _segment_count(loads_ref, count: int):
    """The segments (documents) opening inside a chunk of `count` tokens (row 9078)."""
    return jax.lax.fori_loop(jnp.int32(0), jnp.int32(count),
                             lambda t, n: n + _marked(loads_ref, t).astype(jnp.int32), jnp.int32(0))


def _segment_after(loads_ref, origin, count: int):
    """The token after the segment opening at `origin`: the next token opening one, else the chunk's end."""
    end = jnp.int32(count)

    def found(t, after):
        return jnp.where((after == end) & _marked(loads_ref, t), t, after)

    return jax.lax.fori_loop(origin + jnp.int32(1), end, found, end)

def _windowed(x, b, c, a, origin, through):
    """A chunk's operands with every token outside `[origin, through]` the identity step: no input, read or
    write, a unit decay (`a` zero), as the portable math's window (`scan.Derived.prepare`'s `window`)."""
    rows = jax.lax.broadcasted_iota(jnp.int32, (x.shape[0], 1), 0)
    steps = jax.lax.broadcasted_iota(jnp.int32, a.shape, a.ndim - 1)
    inside = (rows >= origin) & (rows <= through)
    held = inside.astype(x.dtype)
    return (x * held, b * held, c * held, jnp.where((steps >= origin) & (steps <= through), a, 0.0)), inside


def _slot(given_ref, table, at, zero):
    """The memory at one-based table slot `at`: `given_ref`'s first, then the stored `table`'s; zero at slot
    zero."""
    count = given_ref.shape[0]
    taken = zero
    for slot in range(count):
        taken = jnp.where(at == jnp.int32(slot + 1), given_ref[slot], taken)
    if table is not None:
        for slot in range(table.shape[0]):
            taken = jnp.where(at == jnp.int32(count + slot + 1), table[slot], taken)
    return taken


def _entry_writes(entry: tuple[jax.Array, jax.Array, jax.Array]) -> jax.Array:
    """Each forked document's materialized entry write `[B, H, D, P, N]` (`chunked_launch.entry_write`),
    formed outside the Pallas kernels so Mosaic TPU keeps no aligned-sum scratch or cotangent tree in scoped
    VMEM (a v5e's 16 MiB OOM'd in `ssd_backward` at rank-7 cancelling writes, rows 12124, 12125)."""
    # Imported here: the kernels' package imports this module, and the launch's module reaches the run's
    # stated values (`dew._stated`) through its tuning, which a test imports before the package.
    from dew.nn.kernels.chunked_launch import entry_write

    key, value, weight = entry
    return entry_write(key, value, weight, values_first=True)


def _opened(given_ref, table, entries_ref, turning, load, add, document, zero):
    """The memory a document opening at a token enters: its one-based table slot's (`_slot`) and the slot
    it adds (`add`, `Chunk.adds`: zero, none), rotated by `turning` where given (scaled by
    `1 / TURN_LOAD_SCALE` so rotating large slots stays finite before the first decay), and its precomputed
    entry write added where the call gives one (`entries_ref`: `[D, P, N]`, `_entry_writes`)."""
    first, second = _slot(given_ref, table, load, zero), _slot(given_ref, table, add, zero)
    inv = jnp.float32(1.0 / TURN_LOAD_SCALE) if turning is not None else 1.0
    if turning is not None:
        first, second = jax.lax.optimization_barrier((first * inv, second * inv))
    taken = first + second
    if turning is not None:
        cos_ref, sin_ref = turning
        taken = _rotate_memory(taken, cos_ref[document], sin_ref[document])
    if entries_ref is None:
        return taken
    written = entries_ref[document]
    return taken + (written * inv if turning is not None else written)


def _tpu_forked_forward(loads_ref, stores_ref, begun_ref, adds_ref, x_ref, b_ref, c_ref, a_ref, state_ref,
                        given_ref, *refs, held: int, entered: bool, keep: bool, turned: bool = False,
                        apart: int = 0):
    """A forked call's chunk (`_forked_forward`), its documents walked in place: the chunk's segments in turn,
    a segment a document's tokens within it, each from the memory entering it, the chunk's own where its
    document continued from the chunk before, else its document's, taken up from its table at its first token
    (`_opened`, the stored slots as the segments before left them, so a document stores and a later one of the
    same chunk loads); each its window of the chunk (`_windowed`, `_chunk_forward`), its state left in its
    document's stored slot where the segment ends a storing document, and carried where it ends the chunk.
    Each token's load, store and document are the chunk's in scalar memory, its segments' bounds read from
    them."""
    entries = refs[0] if entered else None
    refs = refs[1:] if entered else refs
    turning, refs = (refs[:2], refs[2:]) if turned else (None, refs)
    y_ref, final_ref, *outputs = refs
    table = outputs.pop(0) if held else None
    count = x_ref.shape[0]
    opening = pl.program_id(2) == 0
    carried = jnp.where(opening, state_ref[...], final_ref[...])
    if table is not None:
        @pl.when(opening)
        def _():
            table[...] = jnp.zeros(table.shape, table.dtype)
    if keep:
        outputs[0][...] = carried
    x, b, c, a = x_ref[...], b_ref[...], c_ref[...], a_ref[...]
    segments = _segment_count(loads_ref, count)

    def segment(_, state):
        y, leaving, origin = state
        after = _segment_after(loads_ref, origin, count)
        through = after - jnp.int32(1)
        load = loads_ref[0, origin]
        memory = jnp.where(load < jnp.int32(0), carried,
                           _opened(given_ref, table, entries, turning, load, adds_ref[0, origin],
                                   begun_ref[0, origin], jnp.zeros_like(carried)))
        load_scale = (jnp.where(load < jnp.int32(0), jnp.float32(1.0), jnp.float32(TURN_LOAD_SCALE))
                      if turned else 1.0)
        operands, inside = _windowed(x, b, c, a, origin, through)
        out, left = _chunk_forward(*operands, memory, apart=apart, load_scale=load_scale)
        if table is not None:
            store = stores_ref[0, through]
            for slot in range(held):
                table[slot] = jnp.where(store == jnp.int32(slot + 1), left, table[slot])
        return jnp.where(inside, out, y), jnp.where(through == jnp.int32(count - 1), left, leaving), after

    y, leaving, _ = jax.lax.fori_loop(jnp.int32(0), segments, segment,
                                      (jnp.zeros(y_ref.shape, jnp.float32), carried, jnp.int32(0)))
    y_ref[...] = y
    final_ref[...] = leaving


def _tpu_forked_backward(loads_ref, stores_ref, begun_ref, adds_ref, x_ref, b_ref, c_ref, a_ref, entered_ref,
                         dy_ref, dfinal_ref, given_ref, *refs, held: int, entered: bool, turned: bool = False,
                         apart: int = 0):
    """`_tpu_forked_forward` read backwards, the chunks in reverse and each chunk's segments last first, the
    table the forward's last (`table`: each slot stored once, before every document that loads it): a
    segment's gradients from its window (`_chunk_backward`), the state it left's its slot's gradient where it
    stored one (each later document that took it up's) and the next chunk's where it ends the chunk; the
    gradient of the memory it entered the chunk before's where its document continued, else its slot's
    (`dgiven` for a given memory's, `dtable` for a stored one's) and its entry write's (`dentries`, pulled
    back to its operands outside the kernel in `_backward`)."""
    table, *refs = refs if held else (None, *refs)
    entries = refs[0] if entered else None
    refs = refs[1:] if entered else refs
    turning, refs = (refs[:2], refs[2:]) if turned else (None, refs)
    dx_ref, db_ref, dc_ref, da_ref, dstate_ref, dgiven, *outputs = refs
    dtable = outputs.pop(0) if held else None
    dentries = outputs[0] if entered else None
    count = x_ref.shape[0]
    opening = pl.program_id(2) == 0

    @pl.when(opening)
    def _():
        for ref in (dgiven, *(() if dtable is None else (dtable,)),
                    *(() if dentries is None else (dentries,))):
            ref[...] = jnp.zeros(ref.shape, ref.dtype)
    dnext = jnp.where(opening, dfinal_ref[...], dstate_ref[...])
    x, b, c, a, dy, start = x_ref[...], b_ref[...], c_ref[...], a_ref[...], dy_ref[...], entered_ref[...]
    segments = _segment_count(loads_ref, count)

    def origin_of(k):
        def counted(t, state):
            seen, origin = state
            marked = _marked(loads_ref, t)
            return seen + marked.astype(jnp.int32), jnp.where(marked & (seen == k), t, origin)

        return jax.lax.fori_loop(jnp.int32(0), jnp.int32(count), counted, (jnp.int32(0), jnp.int32(0)))[1]

    def segment(i, state):
        dx, db, dc, da, dprev = state
        k = segments - jnp.int32(1) - i
        origin = origin_of(k)
        through = _segment_after(loads_ref, origin, count) - jnp.int32(1)
        load, add = loads_ref[0, origin], adds_ref[0, origin]
        document = begun_ref[0, origin]
        memory = jnp.where(load < jnp.int32(0), start,
                           _opened(given_ref, table, entries, turning, load, add, document,
                                   jnp.zeros_like(start)))
        load_scale = (jnp.where(load < jnp.int32(0), jnp.float32(1.0), jnp.float32(TURN_LOAD_SCALE))
                      if turned else 1.0)
        dleft = jnp.where(through == jnp.int32(count - 1), dnext, 0.0)
        if dtable is not None:
            store = stores_ref[0, through]
            for slot in range(held):
                stored = store == jnp.int32(slot + 1)
                dleft = dleft + jnp.where(stored, dtable[slot], 0.0)
                dtable[slot] = jnp.where(stored, 0.0, dtable[slot])
        operands, inside = _windowed(x, b, c, a, origin, through)
        steps = jax.lax.broadcasted_iota(jnp.int32, a.shape, a.ndim - 1)
        within = (steps >= origin) & (steps <= through)
        wx, wb, wc, wa, dmemory = _chunk_backward(*operands, memory, jnp.where(inside, dy, 0.0), dleft,
                                                  apart=apart, load_scale=load_scale)
        dslot = (_rotate_memory(dmemory, turning[0][document], -turning[1][document])
                 if turning is not None else dmemory)
        count_given = given_ref.shape[0]
        # The slot a document loads and the one it adds (zero, none) each take its memory's gradient.
        for at in (load, add):
            for slot in range(count_given):
                dgiven[slot] = dgiven[slot] + jnp.where(at == jnp.int32(slot + 1), dslot, 0.0)
            if dtable is not None:
                for slot in range(held):
                    dtable[slot] = dtable[slot] + jnp.where(at == jnp.int32(count_given + slot + 1), dslot,
                                                            0.0)
        if dentries is not None:
            entries_grad = dentries
            # Accumulated only where the segment opens its document: a continuation's memory gradient is the
            # chunk's, never its entry write's (base review 13abb0d6b F1).
            @pl.when(load >= jnp.int32(0))
            def _():
                entries_grad[document] = entries_grad[document] + dmemory
        return (jnp.where(inside, dx + wx, dx), jnp.where(inside, db + wb, db),
                jnp.where(inside, dc + wc, dc), jnp.where(within, da + wa, da),
                jnp.where(load < jnp.int32(0), dmemory, dprev))
    zero = jnp.zeros
    dx, db, dc, da, dprev = jax.lax.fori_loop(
        jnp.int32(0), segments, segment,
        (zero(x.shape, jnp.float32), zero(b.shape, jnp.float32), zero(c.shape, jnp.float32),
         zero(a.shape, jnp.float32), zero(start.shape, jnp.float32)))
    dx_ref[...], db_ref[...], dc_ref[...], da_ref[...], dstate_ref[...] = dx, db, dc, da, dprev


def _specs(chunks: int, chunk_size: int, head_dim: int, state_size: int, *,
           reverse: bool = False):
    """The block specs of the arrays a chunk reads or writes, in the kernel's
    own layout: `[B, H, T, P]` for `x` and `y`, `[B, H, T, N]` for `b` and
    `c`, each chunk `chunk_size` steps of the time, `[B, H, NC, 1, C]` for
    `a`, `[B, H, NC, P, N]` for the state each chunk entered, and `[B, H, P, N]`
    for the state crossing the sequence. Returned in that order; a forked
    call's tokens (`_tokens_spec`) and whole tables (`_whole`) have their own.

    Mosaic blocks the last two dimensions or nothing, which is what puts the
    heads ahead of the time here (`_heads_first`), and `a`'s chunk in a
    dimension of its own. A program holds one chunk and the grid counts them,
    backwards when `reverse`.
    """
    def position(grid: tuple[int, ...]) -> tuple[int, int, int]:
        return grid[0], grid[1], chunks - 1 - grid[2] if reverse else grid[2]

    def indices(*values):
        # int32 whatever the process's integer width: under x64 a Python
        # int traces as int64, and Mosaic cannot return one from an index map.
        return tuple(jnp.asarray(value, jnp.int32) for value in values)

    def over_time(*grid):
        batch, head, chunk = position(grid)
        return indices(batch, head, chunk, 0)

    def over_chunk(*grid):
        batch, head, chunk = position(grid)
        return indices(batch, head, chunk, 0, 0)

    def over_carry(*grid):
        batch, head, _ = position(grid)
        return indices(batch, head, 0, 0)

    return (pl.BlockSpec((None, None, chunk_size, head_dim), over_time),
            pl.BlockSpec((None, None, chunk_size, state_size), over_time),
            pl.BlockSpec((None, None, chunk_size, state_size), over_time),
            pl.BlockSpec((None, None, None, None, chunk_size), over_chunk),
            pl.BlockSpec((None, None, None, head_dim, state_size), over_chunk),
            pl.BlockSpec((None, None, head_dim, state_size), over_carry))


def _heads_first(t):
    """`[B, T, H, ...] <-> [B, H, T, ...]`, the layout Mosaic can block."""
    return jnp.swapaxes(t, 1, 2)


def _decay_blocks(a, chunk_size: int):
    """`a` `[B, T, H]` as `[B, H, NC, 1, C]`, a chunk in each of its last two dimensions."""
    batch, total, heads = a.shape
    return _heads_first(a).reshape(batch, heads, total // chunk_size, 1, chunk_size)


def _interpreting(platform: str) -> bool:
    """Whether pallas runs its own interpreter instead of a Mosaic kernel:
    wherever the call's code is chosen for another platform than the kernel's
    (`generation.backend`). That is how CPU reads the kernel's numbers, while a
    step traced for an assumed TPU (`generation.assumed`) lowers the kernel
    itself on any host."""
    return generation.backend() != platform


def _call(body, name: str, platform: str, grid: tuple[int, ...], in_specs, out_specs, out_shape):
    """One Mosaic `pallas_call` named `name`, interpreted where the process holds no TPU."""
    params = pltpu.CompilerParams(dimension_semantics=("parallel", "parallel", "arbitrary"))
    return launches.pallas_call(body, grid=grid, in_specs=list(in_specs), out_specs=list(out_specs),
                                out_shape=out_shape, compiler_params=params,
                                interpret=_interpreting(platform), name=name)


def _prepare_forked(forked, chunk_size: int):
    """`_chunk_scan`'s `forked` `(given [B, S', H, P, N], tokens (loads, stores, documents, adds [B, T]
    int32), entry (keys [B, D, R, H, N], values [B, D, R, H, P], weights [B, D, H]) or None, turning? (cos,
    sin [B, D, H, N]) or None)` in the kernels' layout, with any nonzero-rank entry writes materialized once
    (`_entry_writes`) ahead of `_ssd_rule` so JAX differentiates `entry_write` and the layout transforms
    directly."""
    if forked is None:
        return None
    given, tokens, entry, *extra = forked
    turning = extra[0] if extra else None
    batch, total = tokens[0].shape
    chunked = tuple(jnp.asarray(t, jnp.int32).reshape(batch, total // chunk_size, 1, chunk_size)
                    for t in tokens)
    memories = jnp.swapaxes(given, 1, 2).astype(jnp.float32)
    turned = (tuple(jnp.moveaxis(part, 2, 1).astype(jnp.float32)[..., None, :] for part in turning)
              if turning is not None else None)
    if entry is None or not entry[0].shape[2]:
        return memories, chunked, None, turned
    key, value, weight = entry
    entries = _entry_writes((jnp.moveaxis(key, 3, 1).astype(jnp.float32),
                             jnp.moveaxis(jnp.swapaxes(value, 2, 4), 3, 1).astype(jnp.float32),
                             jnp.moveaxis(weight, 2, 1).astype(jnp.float32)[..., None, None]))
    return memories, chunked, entries, turned

def _tokens_spec(chunks: int, chunk_size: int, *, reverse: bool = False):
    """The block spec of a chunk's tokens' loads, stores or documents (`_prepare_forked`), in scalar memory,
    which the forked kernels read a token at a time: a row of one chunk's tokens `[1, C]`, the array's own
    last two dimensions, as the TPU lowering takes a block in scalar memory (a squeezed second-to-last
    dimension it refuses)."""
    def over_chunk(*grid):
        chunk = chunks - 1 - grid[2] if reverse else grid[2]
        return tuple(jnp.asarray(value, jnp.int32) for value in (grid[0], chunk, 0, 0))

    return pl.BlockSpec((None, None, 1, chunk_size), over_chunk, memory_space=pltpu.SMEM)


def _whole(shape: tuple[int, ...]):
    """The block spec of a head's whole `shape` (a table, materialized entry writes), not moving with the
    chunk."""
    def over_carry(*grid):
        return tuple(jnp.asarray(value, jnp.int32) for value in (grid[0], grid[1], *(0,) * len(shape)))

    return pl.BlockSpec((None, None, *shape), over_carry)


def _forward(x, b, c, a, state, chunk_size: int, platform: str, *, keep_entered: bool, forked=None,
             held: int = 0, apart: int = 0):
    """The forward kernel. Operands arrive as `_chunk_scan` takes them and
    the output leaves so; `keep_entered` also returns the state every chunk
    entered with, which is the residual the backward pass reads; a forked call's
    documents are walked in place (`forked`, `held` stored, `_tpu_forked_forward`),
    its stored slots returned beside."""
    batch, total, heads, head_dim = x.shape
    chunks, state_size = total // chunk_size, b.shape[-1]
    x_spec, b_spec, c_spec, a_spec, entered_spec, carry_spec = _specs(chunks, chunk_size, head_dim,
                                                                      state_size)
    chunked = jax.ShapeDtypeStruct((batch, heads, chunks, head_dim, state_size), jnp.float32)
    out_shape = [jax.ShapeDtypeStruct((batch, heads, total, head_dim), jnp.float32),
                 jax.ShapeDtypeStruct(state.shape, jnp.float32)]
    out_specs = [x_spec, carry_spec]
    operands = (_heads_first(x), _heads_first(b), _heads_first(c), _decay_blocks(a, chunk_size), state)
    in_specs = (x_spec, b_spec, c_spec, a_spec, carry_spec)
    body = functools.partial(_tpu_forward, apart=apart) if apart else _tpu_forward
    if forked is not None:
        given, tokens, written, turning = forked
        entries = () if written is None else (written,)
        turned = () if turning is None else turning
        operands = (*tokens, *operands, given, *entries, *turned)
        in_specs = ((_tokens_spec(chunks, chunk_size),) * 4 + in_specs
                    + tuple(_whole(part.shape[2:]) for part in (given, *entries, *turned)))
        if held:
            out_shape.append(jax.ShapeDtypeStruct((batch, heads, held, head_dim, state_size), jnp.float32))
            out_specs.append(_whole((held, head_dim, state_size)))
        body = functools.partial(_tpu_forked_forward, held=held, entered=written is not None,
                                 keep=keep_entered, turned=turning is not None, apart=apart)
    if keep_entered:
        out_shape.append(chunked)
        out_specs.append(entered_spec)
    y, final, *rest = _call(body, "ssd_forward", platform, (batch, heads, chunks), in_specs, out_specs,
                            out_shape)(*operands)
    return (_heads_first(y), final, *rest)


def _backward(x, b, c, a, states, dy, dfinal, chunk_size: int, platform: str, forked=None, table=None,
              held: int = 0, apart: int = 0):
    """The backward kernel, one reverse pass over the same blocks from the states each chunk entered
    (`states`); a forked call's (`forked`, its stored slots `table` the forward's, `held` of them) also gives
    its given memories' gradients `[B, S', H, P, N]` and its entry write's operands' where it gives them
    (`_tpu_forked_backward`)."""
    batch, total, heads, head_dim = x.shape
    chunks, state_size = total // chunk_size, b.shape[-1]
    x_spec, b_spec, c_spec, a_spec, entered_spec, carry_spec = _specs(
        chunks, chunk_size, head_dim, state_size, reverse=True)
    widths = (head_dim, state_size, state_size)
    out_shape = [jax.ShapeDtypeStruct((batch, heads, total, width), jnp.float32) for width in widths]
    out_shape.append(jax.ShapeDtypeStruct((batch, heads, chunks, 1, chunk_size), jnp.float32))
    out_shape.append(jax.ShapeDtypeStruct(dfinal.shape, jnp.float32))
    out_specs = [x_spec, b_spec, c_spec, a_spec, carry_spec]
    operands = (_heads_first(x), _heads_first(b), _heads_first(c), _decay_blocks(a, chunk_size), states,
                _heads_first(dy), dfinal)
    in_specs = (x_spec, b_spec, c_spec, a_spec, entered_spec, x_spec, carry_spec)
    body = functools.partial(_tpu_backward, apart=apart) if apart else _tpu_backward
    if forked is not None:
        given, tokens, written, turning = forked
        stored = () if table is None else (table,)
        entries = () if written is None else (written,)
        turned = () if turning is None else turning
        operands = (*tokens, *operands, given, *stored, *entries, *turned)
        in_specs = ((_tokens_spec(chunks, chunk_size, reverse=True),) * 4 + in_specs
                    + tuple(_whole(part.shape[2:]) for part in (given, *stored, *entries, *turned)))
        extra = (given, *stored, *entries)
        out_shape.extend(jax.ShapeDtypeStruct(part.shape, jnp.float32) for part in extra)
        out_specs.extend(_whole(part.shape[2:]) for part in extra)
        body = functools.partial(_tpu_forked_backward, held=held, entered=written is not None,
                                 turned=turning is not None, apart=apart)
    dx, db, dc, da, dstate, *dforked = _call(body, "ssd_backward", platform, (batch, heads, chunks), in_specs,
                                             out_specs, out_shape)(*operands)
    if forked is not None:
        # The stored slots' gradients are the walk's own (each joined its storing segment's).
        dforked = [dforked[0], *dforked[1 + bool(held):]]
    return (_heads_first(dx), _heads_first(db), _heads_first(dc),
            _heads_first(da.reshape(batch, heads, total)), dstate, *dforked)


def _ssd_scan(x, b, c, a, state, forked, chunk_size: int, platform: str,
              held: int = 0, apart: int = 0) -> tuple[jax.Array, ...]:
    """Run the chunked SSD scan on the Pallas kernel for `platform`.

    Operands arrive as `xla_chunk_scan` takes them, all fp32: `x`
    `[B, T, H, P]` already scaled by `dt`, `b` and `c` `[B, T, H, N]` with the
    groups expanded, `a` `[B, T, H]` the per-step `A dt`, the length whole
    chunks of `chunk_size`, `state` `[B, H, P, N]` entering the sequence, and
    `forked` None or a forked call's `(given [B, S', H, P, N] float32, tokens
    (loads, stores, documents, adds [B, T] int32), entry or None, turning?)`,
    its documents walked in place, each taking its memory up at its first token
    with its entry write added (`recurrence_chunk.Chunk.loads`, `held` stored
    slots). Returns the output `[B, T, H, P]` and the final state, the same pair
    `xla_chunk_scan` returns.
    """
    return tuple(_forward(x, b, c, a, state, chunk_size, platform, keep_entered=False,
                          forked=_prepare_forked(forked, chunk_size), held=held, apart=apart)[:2])


@functools.cache
def _ssd_rule(chunk_size: int, platform: str, held: int, apart: int = 0):
    """`_chunk_scan`'s first-order reverse-mode rule (a reverse law, `derivatives.Reverse`): its forward and
    backward the TPU Pallas kernels (`ssd_forward`, `ssd_backward`), taking any forked call's memories and
    materialized entry writes already in kernel layout (`_prepare_forked`). Forward mode and every higher
    order are its route's: the products' wrapper (`recurrence_chunk._per_product`) takes them through the
    portable chunked op, as it does every kernel's (row 9698)."""
    def primal(x, b, c, a, state, forked):
        return tuple(_forward(x, b, c, a, state, chunk_size, platform, keep_entered=False, forked=forked,
                              held=held, apart=apart)[:2])

    def forward(x, b, c, a, state, forked):
        y, final, *kept = _forward(x, b, c, a, state, chunk_size, platform, keep_entered=True,
                                   forked=forked, held=held, apart=apart)
        table, entered = (kept[0], kept[1]) if forked is not None and held else (None, kept[0])
        return (y, final), ((entered, table), (x, b, c, a, forked))

    def backward(saved, cotangent):
        (entered, table), (x, b, c, a, forked) = saved
        dy, dfinal = cotangent
        dx, db, dc, da, dstate, *dforked = _backward(x, b, c, a, entered, dy, dfinal, chunk_size, platform,
                                                     forked=forked, table=table, held=held, apart=apart)
        dtaken = None
        if forked is not None:
            _, tokens, written, turning = forked
            no_tokens = tuple(jnp.zeros(t.shape, jax.dtypes.float0) for t in tokens)
            dturning = None if turning is None else tuple(jnp.zeros_like(part) for part in turning)
            dtaken = (dforked[0], no_tokens, dforked[1] if written is not None else None, dturning)
        return dx, db, dc, da, dstate, dtaken

    return derivatives.bind(
        derivatives.Statement("test_the_tpu_ssd_scan_holds_its_orders",
                              law=derivatives.Reverse(forward, backward)),
        derivatives.Realization(primal, kind=derivative_kinds.KernelGlue()))


def _chunk_scan(x, b, c, a, state, forked, chunk_size: int, platform: str,
                held: int = 0, *, apart: int = 0) -> tuple[jax.Array, ...]:
    """Run the chunked SSD scan on the Pallas kernel for `platform`, reverse mode its own (`_ssd_rule`), every
    other order its route's (`recurrence_chunk._ssd_tpu` under `_per_product`)."""
    return _ssd_rule(chunk_size, platform, held, apart)(
        x, b, c, a, state, _prepare_forked(forked, chunk_size))


def tpu_documents(state, forked, length: int, chunk_size: int, work, widths: tuple[int, int]):
    """A forked call's documents as the TPU's Pallas scan walks them in place (`_ssd_scan`'s `forked`):
    `(given [B, S', H, P, N] float32, tokens, entry)` (plus `turning` `(cos, sin [B, D, H, N])` when
    `forked.turning` is given for a turned call, row 7940)."""
    from dew.nn.kernels.chunked_launch import zero_padded

    padding = -length % chunk_size
    loads, stores, begun = forked.tokens(length)
    adds = jnp.zeros_like(loads) if forked.adds is None else jnp.where(
        loads >= 0, jnp.take_along_axis(jnp.asarray(forked.adds, jnp.int32), begun, axis=1), 0)
    tokens = tuple(jnp.pad(t, ((0, 0), (0, padding)), constant_values=fill)
                   for t, fill in zip((loads, stores, begun, adds), (-1, 0, 0, 0), strict=True))
    given = zero_padded(zero_padded(jnp.swapaxes(state, -1, -2).astype(work), 3, widths[0]), 4, widths[1])
    entry = None
    if forked.entry is not None and forked.entry[0].shape[2] > 0:
        key, value, weight = forked.entry
        live = jnp.asarray(forked.firsts, jnp.int32) < length
        key = jnp.repeat(jnp.where(live[:, :, None, None, None], key.astype(work), 0.0),
                         value.shape[3] // key.shape[3], axis=3)
        entry = (zero_padded(key, 4, widths[1]),
                 zero_padded(jnp.where(live[:, :, None, None, None], value.astype(work), 0.0), 4, widths[0]),
                 jnp.where(live[:, :, None], weight.astype(work), 0.0))
    base = (given.astype(jnp.float32), tokens, entry)
    if forked.turning is None:
        return base
    cos, sin = forked.turning
    pad_n = widths[1] - 2 * cos.shape[-1]
    cos_n = jnp.pad(jnp.repeat(cos.astype(jnp.float32), 2, axis=-1),
                    ((0, 0), (0, 0), (0, 0), (0, pad_n)), constant_values=1.0)
    sin_n = jnp.pad(jnp.repeat(sin.astype(jnp.float32), 2, axis=-1),
                    ((0, 0), (0, 0), (0, 0), (0, pad_n)), constant_values=0.0)
    return (*base, (cos_n, sin_n))


def tpu_document_specs(documents, rows, heads):
    """`tpu_documents`' placements on a shard map (`manual_map`)."""
    from jax.sharding import PartitionSpec as P

    from dew.nn.kernels.chunked_launch import Forked

    if documents is None:
        return None
    _, tokens, entry, *extra = documents
    base = (P(rows, None, heads, None, None), (P(rows, None),) * len(tokens),
            None if entry is None else Forked.entry_specs(rows, heads))
    if not extra:
        return base
    turning = extra[0]
    return (*base, None if turning is None else (P(rows, None, heads, None),) * 2)


def _tpu_operands(x, b, c, a, chunk_size: int, starts=None):
    """Shared TPU SSD operand preparation: expand key/query groups over value heads, pad time to whole chunks
    of `chunk_size`, apply packed `starts` resets, and clamp vanishing decays (`<= RESET_DECAY`, `-inf` among
    them) to `RESET_DECAY` so `_segment_sums` never multiplies `-inf` by structural zeros."""
    from dew.algebra.scan import RESET_DECAY
    from dew.nn.attention_masks import repeat_kv_heads

    heads, length = x.shape[2], x.shape[1]
    b, c = repeat_kv_heads(b, heads), repeat_kv_heads(c, heads)
    pad = -length % chunk_size
    x, b, c = (jnp.pad(t, ((0, 0), (0, pad), (0, 0), (0, 0))) for t in (x, b, c))
    a = jnp.pad(a, ((0, 0), (0, pad), (0, 0)))
    if starts is not None:
        a = jnp.where(jnp.pad(starts, ((0, 0), (0, pad)))[..., None], RESET_DECAY, a)
    a = jnp.where(a <= RESET_DECAY, jnp.asarray(RESET_DECAY, a.dtype), a)
    return x, b, c, a


def _launch_tpu_scan(x, b, c, a, carried, documents, chunk_size: int, platform: str,
                     held: int = 0, apart: int = 0):
    """Launch `_chunk_scan` per shard of rows and heads (`ssd_specs` + `manual_map`)."""
    from dew.nn.sharding import manual_map

    def kernel(x_s, b_s, c_s, a_s, carried_s, docs_s):
        return _chunk_scan(x_s, b_s, c_s, a_s, carried_s, docs_s, chunk_size, platform, held, apart=apart)

    specs, out_specs = ssd_specs(x.shape, documents)
    return manual_map(kernel, specs, out_specs)(x, b, c, a, carried, documents)


def scan_layout(x, key, query, state, starts, forked, chunk_size, work):
    """Pad SSD feature axes once; lay out its entering memory or document table for the
    per-shard scan. The caller supplies the rated or unrated operands in their own dtype.
    """
    from dew.nn.kernels.chunked_launch import zero_padded
    from dew.nn.sharding import rows_like

    batch, length, heads, values = x.shape
    columns, rows = scan_widths(values), scan_widths(key.shape[-1])
    wide = zero_padded(x, 3, columns)
    docs = (None if state is None or forked is None else
            tpu_documents(state, forked, length, chunk_size, work, (columns, rows)))
    if state is None or docs is not None:
        carried = rows_like(jnp.zeros((batch, heads, columns, rows), work), x)
    else:
        carried = zero_padded(zero_padded(jnp.swapaxes(state, -1, -2).astype(work), 2, columns), 3, rows)
    return wide, zero_padded(key, 3, rows), zero_padded(query, 3, rows), carried, docs, (
        starts if docs is None else None)


def unrated_tpu_scan(query, key, value, g, beta, state, starts, forked, *, scale: float, chunk_size: int,
                     work, apart: int = 0):
    """Unrated scalar-decay non-delta recurrence (Mamba-3 turned calls and unrated scans) on the TPU Pallas
    scan (`_chunk_scan`, row 7940), per shard of rows and heads (`_launch_tpu_scan`)."""
    length, head_dim, state_size = value.shape[1], value.shape[-1], key.shape[-1]
    x, b, c, carried, documents, active_starts = scan_layout(
        value.astype(work) * beta.astype(work)[..., None], key.astype(work), query.astype(work) * scale,
        state, starts, forked, chunk_size, work)
    x, b, c, a = _tpu_operands(x, b, c, g.astype(work), chunk_size, active_starts)
    held = 0 if forked is None else forked.held
    out, final = _launch_tpu_scan(x, b, c, a, carried, documents, chunk_size, "tpu", held, apart=apart)
    out = out[:, :length, :, :head_dim].astype(work)
    return out, jnp.swapaxes(final[..., :head_dim, :state_size], -1, -2).astype(work)


def ssd_operands(x, dt, A, B, C, chunk_size: int, starts=None):
    """A layer's SSD operands as the chunk scan takes them (`_chunk_scan`): `(x dt, B, C, A dt)`, the groups
    of `B` and `C` expanded over the heads, the sequence padded to whole chunks of `chunk_size`, `x` scaled
    by its step and the log decay `A dt` a step, `RESET_DECAY` at each packed document's first token."""
    return _tpu_operands(x * dt[..., None], B, C, A[None, None, :] * dt, chunk_size, starts)


def ssd_specs(shape: tuple[int, ...], documents=None) -> tuple[tuple, tuple]:
    """The TPU scan's per-shard placements (`manual_map`) over chunk-scan operands of `shape` `[B, T, H, P]`
    (`ssd_operands`'): its operands' `(x, B, C, a, memory, documents)` and its outputs' `(scanned, memory)`,
    each shard its own rows and heads."""
    from jax.sharding import PartitionSpec as P

    from dew.nn.sharding import grouped_heads

    rows, split = grouped_heads(shape, shape[2])
    four, state = P(rows, None, split, None), P(rows, split, None, None)
    specs = (four, four, four, P(rows, None, split), state, tpu_document_specs(documents, rows, split))
    return specs, (four, state)


def rated_tpu_scan(x, dt, A, B, C, D, carried, chunk_size: int, starts, platform, work, documents=None,
                   held: int = 0):
    """The rated scan on a TPU's Pallas kernel (`_chunk_scan`), on its operands in `work` (`ssd_operands`),
    per shard of rows and heads (`_launch_tpu_scan`). The skip `D x` is added after."""
    length = x.shape[1]
    x, B, C = (jnp.asarray(t, work) for t in (x, B, C))
    skip = D[None, None, :, None] * x
    scaled, B, C, a = ssd_operands(x, dt, A, B, C, chunk_size, starts)
    scanned, final = _launch_tpu_scan(scaled, B, C, a, carried, documents, chunk_size, platform, held)
    return scanned[:, :length] + skip, final
