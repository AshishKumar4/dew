"""What the attention template's Mosaic GPU backward launches share (`attention_mosaic_backward`): a launch's
static choices (`_Backward`), and a step's hook parameters and its weights and score cotangents under the
forward's statistics (`_scores`)."""

import collections
import dataclasses
import functools
import itertools
from collections.abc import Callable
from types import MappingProxyType
from typing import TYPE_CHECKING, overload

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import mosaic_gpu as plgpu
from jax.extend import core as jax_core

from dew.nn import programs
from dew.nn.kernels import generation, launches
from dew.nn.kernels.templates import (
    attention_algebra as algebra,
    attention_gradient as gradient,
    mosaic,
    placed,
    resources,
    rings,
    stores,
    swizzling,
    walks,
)
from dew.nn.kernels.templates.attention import DQ_GRADS, LOG2E, Draw, Kind, by_power
from dew.nn.kernels.templates.attention_backward_algebra import (
    derived_cotangents,
    derived_from_weights,
    derived_weights,
    folded_cotangents,
    folded_weights,
)
from dew.nn.kernels.templates.attention_mosaic_program import (
    BackwardTiles,
    TileWalk,
    _param,
    _Program,
    _streamed,
    _views_of,
    alike_places,
    bundle,
    dense_estimate,
    estimated,
    head_slice,
    held_hook,
    indexed_views,
    modelled,
    params_read,
    reducing,
    riding,
    score_stream,
    score_views,
    stated,
    tile_lifetimes,
    tile_values,
)
from dew.nn.kernels.templates.attention_mosaic_registers import BackwardRegisters
from dew.nn.precision import scalar_power2

if TYPE_CHECKING:
    from dew.nn.rope import RotaryPullback

KEY_ROWS = MappingProxyType({Kind.KEY: lambda entries: entries.sum(axis=-1)})


@dataclasses.dataclass(frozen=True)
class RotarySpec:
    """Static geometry and scale of a backward inverse-RoPE store transform (`rotary_spec`)."""

    start: int
    count: int
    scale: float = 1.0


    @classmethod
    def from_tuple(cls, raw: tuple[int, int, float] | None) -> "RotarySpec | None":
        return None if raw is None else cls(*raw)


def rotary_spec(pullback: "RotaryPullback | None", width: int) -> RotarySpec | None:
    """Resolve `pullback` against logical head width `width`, or None when absent or out of range."""
    if pullback is None or pullback.pairs <= 0:
        return None
    start = 0 if pullback.span == "leading" else width - 2 * pullback.pairs
    if start < 0 or start + 2 * pullback.pairs > width:
        return None
    return RotarySpec(start, pullback.pairs, pullback.scale)


def pad_rotary(angles: tuple[jax.Array, jax.Array] | None, padded_tokens: int
               ) -> tuple[jax.Array, jax.Array] | None:
    """Pad `(cos, sin)` `[B or 1, T, 1, P]` along axis 1 to `padded_tokens`."""
    if angles is None:
        return None
    cos, sin = angles
    pad = padded_tokens - cos.shape[1]
    if pad <= 0:
        return cos, sin
    spec = ((0, 0), (0, pad), (0, 0), (0, 0))
    return jnp.pad(cos, spec), jnp.pad(sin, spec)


def rotary_stage_columns(spec: RotarySpec | None, share_width: int, dtype) -> int:
    """SMEM staging column width for a placed store applying `spec` (`_dq_allocations`, `_dkv_allocations`):
    derived from the fp32 rotary working dtype beside `dtype` via `stores.staged_columns` so rotary partner
    and angle tiles stay within one fp32 swizzle row."""
    dtypes = (dtype,) if spec is None else (dtype, jnp.float32)
    return stores.staged_columns(share_width, dtypes)


def owns_rotary(spec: RotarySpec | None, family: mosaic.Family, share: tuple[int, int]) -> bool:
    """Whether a GPU backward store over logical column slice `share` owns every rotated pair of `spec`
    (or is disjoint from them) and aligns with `family`'s fragment/slice column unit."""
    if spec is None or not family.budgets_registers:
        return False
    share_first, share_width = share
    share_end = share_first + share_width
    rot_start, rot_end = spec.start, spec.start + 2 * spec.count
    disjoint = rot_end <= share_first or rot_start >= share_end
    if not disjoint and not (share_first <= rot_start and rot_end <= share_end):
        return False
    unit = family.sliced_columns
    return spec.start % unit == 0 and spec.count % unit == 0


def _aligned_spans(count: int, *offsets: int) -> list[tuple[int, int]]:
    """Split `count` columns into maximal power-of-two spans aligned to every offset in `offsets` so every
    TMEM/GMEM slice is an aligned power-of-two load."""
    spans: list[tuple[int, int]] = []
    off = 0
    while off < count:
        rem = count - off
        bits = 0
        for first in offsets:
            bits |= first + off
        align = bits & -bits if bits else rem
        span = 1 << (min(align, rem).bit_length() - 1)
        spans.append((off, span))
        off += span
    return spans


def _splice_columns(tile: jax.Array, start: int, piece: jax.Array) -> jax.Array:
    """Replace `tile[:, start:start + piece.shape[1]]` with `piece` using static slices."""
    width = piece.shape[1]
    if start == 0 and width == tile.shape[1]:
        return piece
    parts = [piece]
    if start > 0:
        parts.insert(0, tile[:, :start])
    if start + width < tile.shape[1]:
        parts.append(tile[:, start + width:])
    return jnp.concatenate(parts, axis=1)


def rotary_register_chunk(family: mosaic.Family, tile: jax.Array, col_start: int, col_width: int,
                          spec: RotarySpec, cos_ref, sin_ref, row, first_pos, *,
                          share_first: int = 0) -> jax.Array:
    """Apply exact fp32 inverse RoPE + scale to columns `[col_start, col_start + col_width)` of register
    tile `[rows, share_width]`, splitting rotated spans into power-of-two loads so narrow store chunks stay
    within register budgets and handle non-power-of-two rotary pair counts."""
    logical = share_first + col_start
    end = logical + col_width
    rot_start, count, scale = spec.start, spec.count, spec.scale
    rot_end = rot_start + 2 * count
    if rot_end <= logical or rot_start >= end:
        chunk = (tile if (col_start == 0 and col_width == tile.shape[1])
                 else tile[:, col_start:col_start + col_width])
        return chunk if scale == 1.0 else chunk * jnp.float32(scale)
    rows = tile.shape[0]
    c_row = row if cos_ref.shape[0] > 1 else 0
    layout = family.prologue_home.layout if family.places_on_role else None
    cuts = sorted({logical, end, *(b for b in (rot_start, rot_start + count, rot_end) if logical < b < end)})
    pieces: list[jax.Array] = []
    for lo, hi in itertools.pairwise(cuts):
        h_off, sub_w = lo - share_first, hi - lo
        if rot_start <= lo < rot_start + count:
            for off, span in _aligned_spans(sub_w, lo - rot_start, h_off, h_off + count):
                first = tile[:, h_off + off:h_off + off + span]
                second = tile[:, h_off + count + off:h_off + count + off + span]
                c_col = pl.ds(lo - rot_start + off, span)
                c = family.tile_of(cos_ref.at[c_row, pl.ds(first_pos, rows), 0, c_col],
                                   layout).astype(jnp.float32)
                base = first * c
                s = family.tile_of(sin_ref.at[c_row, pl.ds(first_pos, rows), 0, c_col],
                                   layout).astype(jnp.float32)
                pieces.append(base + second * s)
        elif rot_start + count <= lo < rot_end:
            for off, span in _aligned_spans(sub_w, lo - rot_start - count, h_off, h_off - count):
                first = tile[:, h_off - count + off:h_off - count + off + span]
                second = tile[:, h_off + off:h_off + off + span]
                c_col = pl.ds(lo - rot_start - count + off, span)
                c = family.tile_of(cos_ref.at[c_row, pl.ds(first_pos, rows), 0, c_col],
                                   layout).astype(jnp.float32)
                base = second * c
                s = family.tile_of(sin_ref.at[c_row, pl.ds(first_pos, rows), 0, c_col],
                                   layout).astype(jnp.float32)
                pieces.append(base - first * s)
        else:
            pieces.append(tile[:, h_off:h_off + sub_w])
    out = pieces[0] if len(pieces) == 1 else jnp.concatenate(pieces, axis=1)
    return out if scale == 1.0 else out * jnp.float32(scale)


def rotary_register_tile(family: mosaic.Family, tile: jax.Array, spec: RotarySpec, cos_ref, sin_ref,
                         row, first_pos, *, share_first: int = 0) -> jax.Array:
    """Apply exact fp32 inverse RoPE + scale to register tile `[rows, share_width]` before store."""
    return rotary_register_chunk(family, tile, 0, tile.shape[1], spec, cos_ref, sin_ref, row, first_pos,
                                 share_first=share_first)


def _apply_staged_rotary(family: mosaic.Family, smem, cos_ref, sin_ref, c_row, first_pos,
                         rows: int, local: int, count: int, scale: float) -> None:
    """Apply exact fp32 inverse RoPE + scale in place on a swizzled SMEM stage (`acc.whole is not None`)
    using full swizzle-aligned physical loads/stores while supporting partial RoPE boundaries aligned to
    `family.sliced_columns`."""
    home = family.prologue_home
    width = smem.shape[1]
    unit = min(width, swizzling.swizzle_columns(smem.dtype, swizzling.swizzle_for(smem.dtype, width)))
    has_rot = local >= 0 and local + 2 * count <= width
    if has_rot:
        cuts = sorted({
            0, count,
            *(b - local for b in range(((local // unit) + 1) * unit, local + count, unit)),
            *(b - (local + count)
              for b in range((((local + count) // unit) + 1) * unit, local + 2 * count, unit)),
        })
        for lo, hi in itertools.pairwise(cuts):
            p1, p2 = local + lo, local + count + lo
            c1, c2 = (p1 // unit) * unit, (p2 // unit) * unit
            a1, a2 = p1 - c1, p2 - c2
            chunk1 = family.tile_of(smem.at[:, pl.ds(c1, unit)], home.layout).astype(jnp.float32)
            chunk2 = (chunk1 if c1 == c2 else family.tile_of(
                smem.at[:, pl.ds(c2, unit)], home.layout).astype(jnp.float32))
            updated1, updated2 = chunk1, chunk2
            for off, span in _aligned_spans(hi - lo, lo, a1, a2):
                s1, s2 = a1 + off, a2 + off
                first = chunk1 if (s1 == 0 and span == unit) else chunk1[:, s1:s1 + span]
                second = chunk2 if (s2 == 0 and span == unit) else chunk2[:, s2:s2 + span]
                c_col = pl.ds(lo + off, span)
                c = family.tile_of(cos_ref.at[c_row, pl.ds(first_pos, rows), 0, c_col],
                                   home.layout).astype(jnp.float32)
                first_c, second_c = first * c, second * c
                s = family.tile_of(sin_ref.at[c_row, pl.ds(first_pos, rows), 0, c_col],
                                   home.layout).astype(jnp.float32)
                out_first = first_c + second * s
                out_second = second_c - first * s
                if scale != 1.0:
                    out_first = out_first * jnp.float32(scale)
                    out_second = out_second * jnp.float32(scale)
                updated1 = _splice_columns(updated1, s1, out_first)
                if c1 == c2:
                    updated1 = _splice_columns(updated1, s2, out_second)
                else:
                    updated2 = _splice_columns(updated2, s2, out_second)
            smem[:, pl.ds(c1, unit)] = updated1.astype(smem.dtype)
            if c1 != c2:
                smem[:, pl.ds(c2, unit)] = updated2.astype(smem.dtype)
    if scale != 1.0:
        rot_lo, rot_hi = (local, local + 2 * count) if has_rot else (0, 0)
        for col in range(0, width, unit):
            end = col + unit
            if rot_lo <= col and end <= rot_hi:
                continue
            chunk = family.tile_of(smem.at[:, pl.ds(col, unit)], home.layout).astype(jnp.float32)
            if end <= rot_lo or col >= rot_hi:
                smem[:, pl.ds(col, unit)] = (chunk * jnp.float32(scale)).astype(smem.dtype)
            else:
                seg_cuts = sorted({col, end, *(b for b in (rot_lo, rot_hi) if col < b < end)})
                parts = [
                    chunk[:, a - col:b - col] if (rot_lo <= a and b <= rot_hi)
                    else chunk[:, a - col:b - col] * jnp.float32(scale)
                    for a, b in itertools.pairwise(seg_cuts)
                ]
                smem[:, pl.ds(col, unit)] = jnp.concatenate(parts, axis=1).astype(smem.dtype)


def rotary_kept(family: mosaic.Family, kept: walks.Kept, spec: RotarySpec, cos_ref, sin_ref, row,
                first_pos, *, share_first: int = 0) -> walks.Kept:
    """Attach exact fp32 inverse RoPE + scale to a placed TMEM `walks.Kept` store (either per read-out chunk
    for `acc.whole is None`, or in-place on staged SMEM in `WGMMA` chunks for `acc.whole is not None`)."""
    acc = kept.acc
    start, count, scale = spec.start, spec.count, spec.scale
    rows = acc.shape[0]
    c_row = row if cos_ref.shape[0] > 1 else 0
    if acc.whole is not None:
        local = start - share_first
        return kept.with_staged(lambda smem: _apply_staged_rotary(
            family, smem, cos_ref, sin_ref, c_row, first_pos, rows, local, count, scale))

    def _rotary_piece(piece: jax.Array, partner_first: int, angle_first: int, sign: float) -> jax.Array:
        c_col = pl.ds(angle_first, piece.shape[1])
        c = family.tile_of(cos_ref.at[c_row, pl.ds(first_pos, rows), 0, c_col],
                           layout=kept.layout).astype(jnp.float32)
        base = piece * c
        partner = family.read(acc, first=partner_first, columns=piece.shape[1])
        s = family.tile_of(sin_ref.at[c_row, pl.ds(first_pos, rows), 0, c_col],
                           layout=kept.layout).astype(jnp.float32)
        return base + partner * s if sign > 0 else base - partner * s

    def transform(value: jax.Array, column: int) -> jax.Array:
        width_chunk = value.shape[1]
        logical = share_first + column
        end = logical + width_chunk
        cuts = sorted({logical, end, *(b for b in (start, start + count, start + 2 * count)
                                       if logical < b < end)})
        pieces: list[jax.Array] = []
        for lo, hi in itertools.pairwise(cuts):
            local_off, sub_w = lo - logical, hi - lo
            if start <= lo < start + count:
                for off, span in _aligned_spans(sub_w, column + local_off, column + local_off + count):
                    part = (value if span == width_chunk
                            else value[:, local_off + off:local_off + off + span])
                    pieces.append(_rotary_piece(part, column + local_off + off + count,
                                                lo - start + off, 1.0))
            elif start + count <= lo < start + 2 * count:
                for off, span in _aligned_spans(sub_w, column + local_off, column + local_off - count):
                    part = (value if span == width_chunk
                            else value[:, local_off + off:local_off + off + span])
                    pieces.append(_rotary_piece(part, column + local_off + off - count,
                                                lo - start - count + off, -1.0))
            else:
                pieces.append(value if sub_w == width_chunk else value[:, local_off:local_off + sub_w])
        out = pieces[0] if len(pieces) == 1 else jnp.concatenate(pieces, axis=1)
        return out if scale == 1.0 else out * jnp.float32(scale)

    return kept.scaled(transform)


@overload
def rotary_stored(family: mosaic.Family, value: walks.Kept, spec: RotarySpec | None,
                  rotary_refs: tuple | None, row, first_pos, *, share_first: int = 0) -> walks.Kept: ...


@overload
def rotary_stored(family: mosaic.Family, value: jax.Array, spec: RotarySpec | None,
                  rotary_refs: tuple | None, row, first_pos, *, share_first: int = 0) -> jax.Array: ...


def rotary_stored(family: mosaic.Family, value: walks.Kept | jax.Array, spec: RotarySpec | None,
                  rotary_refs: tuple | None, row, first_pos, *, share_first: int = 0
                  ) -> walks.Kept | jax.Array:
    """Apply `spec` to a finalized backward sum (`walks.Kept` or register tile) when `spec` and
    `rotary_refs` are present."""
    if spec is None or rotary_refs is None:
        return value
    cos_ref, sin_ref = rotary_refs
    if isinstance(value, walks.Kept):
        return rotary_kept(family, value, spec, cos_ref, sin_ref, row, first_pos, share_first=share_first)
    return rotary_register_tile(family, value, spec, cos_ref, sin_ref, row, first_pos,
                                share_first=share_first)


def apply_paired_dq_rotary(family: mosaic.Family, smem, spec: RotarySpec, rotary_refs: tuple,
                           row, q_first, *, cta=None) -> None:
    """Apply exact fp32 inverse RoPE + scale in place on a paired Blackwell fused `dQᵀ` SMEM stage
    `[half, block_q]` (axis 0 = CTA-local head channels, axis 1 = query positions) using `WGMMA_TRANSPOSED`
    8-channel slices before TMA reduce."""
    cos_ref, sin_ref = rotary_refs
    c_row = row if cos_ref.shape[0] > 1 else 0
    half, block_q = smem.shape
    rot_cta = spec.start // half
    local, count, scale = spec.start - rot_cta * half, spec.count, spec.scale
    own_cta = mosaic.cluster_index(family.cluster) if cta is None else cta
    plgpu.commit_smem()

    def scale_channels(ch_start: int, ch_end: int, qs) -> None:
        def body(chunk, _):
            view = smem.at[pl.ds(ch_start + chunk * 8, 8), qs].T
            view[...] = family.tile_of(view, plgpu.Layout.WGMMA_TRANSPOSED) * jnp.float32(scale)

        lax.fori_loop(0, (ch_end - ch_start) // 8, body, None)

    def rotate_own() -> None:
        for q_col in range(0, block_q, 64):
            qs = pl.ds(q_col, 64)
            q_gmem = pl.ds(q_first + q_col, 64)

            def body(chunk, _, q_gmem=q_gmem, qs=qs):
                off = chunk * 8
                c_col = pl.ds(off, 8)
                v1 = smem.at[pl.ds(local + off, 8), qs].T
                v2 = smem.at[pl.ds(local + count + off, 8), qs].T
                c = plgpu.layout_cast(
                    family.tile_of(cos_ref.at[c_row, q_gmem, 0, c_col],
                                   plgpu.Layout.WGMMA).astype(jnp.float32),
                    plgpu.Layout.WGMMA_TRANSPOSED)
                if scale != 1.0:
                    c = c * jnp.float32(scale)
                fc = family.tile_of(v1, plgpu.Layout.WGMMA_TRANSPOSED) * c
                sc = family.tile_of(v2, plgpu.Layout.WGMMA_TRANSPOSED) * c
                s = plgpu.layout_cast(
                    family.tile_of(sin_ref.at[c_row, q_gmem, 0, c_col],
                                   plgpu.Layout.WGMMA).astype(jnp.float32),
                    plgpu.Layout.WGMMA_TRANSPOSED)
                if scale != 1.0:
                    s = s * jnp.float32(scale)
                out2 = sc - family.tile_of(v1, plgpu.Layout.WGMMA_TRANSPOSED) * s
                v1[...] = fc + family.tile_of(v2, plgpu.Layout.WGMMA_TRANSPOSED) * s
                v2[...] = out2

            lax.fori_loop(0, count // 8, body, None)
            if scale != 1.0:
                if local > 0:
                    scale_channels(0, local, qs)
                if local + 2 * count < half:
                    scale_channels(local + 2 * count, half, qs)

    def scale_other() -> None:
        for q_col in range(0, block_q, 64):
            scale_channels(0, half, pl.ds(q_col, 64))

    if isinstance(own_cta, int):
        if own_cta == rot_cta:
            rotate_own()
        elif scale != 1.0:
            scale_other()
    else:
        pl.when(own_cta == rot_cta)(rotate_own)
        if scale != 1.0:
            pl.when(own_cta != rot_cta)(scale_other)


def backward_rotary_ownership(op, ba, config: BackwardTiles, target,
                              q_spec: RotarySpec | None, k_spec: RotarySpec | None) -> tuple[bool, bool]:
    """Whether `config`'s backward stores legally own `dQ` (`q_spec`) and `dK` (`k_spec`) inverse-RoPE +
    scale pullbacks without cross-share splitting, sharing each schedule's store channel spans directly."""
    from dew.nn.kernels.templates.attention_mosaic_coop import coop_dq_spans
    from dew.nn.kernels.templates.attention_mosaic_dkv import dq_channel_spans
    from dew.nn.kernels.templates.attention_mosaic_fused import fused_dq_spans
    from dew.nn.kernels.templates.attention_mosaic_program import _width, bounding_keys, bundle_of
    from dew.nn.kernels.templates.attention_mosaic_registers import coop_geometry

    if op.accurate:
        return False, False
    query = ba.arguments["query"]
    dtype = jnp.dtype(query.dtype)
    family = bundle_of(config, dtype, target=target)
    width = _width(query.shape[-1], family, dtype)
    owns_q = False
    if q_spec is not None:
        if not config.fused:
            share_w = width // config.columns
            dq_family, q_spans = family, tuple((c * share_w, share_w) for c in range(config.columns))
        elif config.dkv_apart:
            dkv = config.dkv
            dq_family = bundle_of(dkv, dtype, target=target)
            q_spans = dq_channel_spans(dq_family, _width(query.shape[-1], dq_family, dtype))
        elif config.shared_keys:
            dq_family, q_spans = family, coop_dq_spans(family, config.consumers, width, dtype)
        else:
            key, value = ba.arguments["key"], ba.arguments["value"]
            start, query_ids, key_ids = (ba.arguments[n] for n in ("start", "query_ids", "key_ids"))
            score_params, drop = ba.arguments["score_params"], ba.arguments.get("drop")
            spec = op._spec(start.shape[1], key.shape[1], ids=query_ids is not None,
                            initial=ba.arguments["initial"] is not None, config=config)
            registered = op.registered(query, value, score_params, drop, config,
                                       ids=query_ids is not None and key_ids is not None)
            dq_family = family
            q_spans = fused_dq_spans(family, config, width, dtype,
                                     head=None if registered is None else registered.width,
                                     keys=bounding_keys(spec.form, spec.keys))
        owns_q = bool(q_spans) and all(owns_rotary(q_spec, dq_family, span) for span in q_spans)
    owns_k = False
    if not op.query_only and k_spec is not None:
        if config.queries_first:
            if config.shared_keys:
                columns = coop_geometry(family, config.consumers, width, dtype).columns
                owns_k = all(owns_rotary(k_spec, family, (col, columns)) for col in range(0, width, columns))
            else:
                owns_k = owns_rotary(k_spec, family, (0, width))
        else:
            dkv = config.dkv
            dkv_family = bundle_of(dkv, dtype, target=target)
            dkv_width = _width(query.shape[-1], dkv_family, dtype)
            share_w = dkv_width // dkv.columns
            owns_k = all(owns_rotary(k_spec, dkv_family, (c * share_w, share_w))
                         for c in range(dkv.columns))
    return owns_q, owns_k


def with_rotary_pullback(op, ba, query_rotary=None, key_rotary=None):
    """Attach `query_rotary`/`key_rotary` store pullbacks to `(op, ba)` when the derived schedule owns them
    and certifies cleanly (preserving the plain schedule on any refusal)."""
    import tokamax

    if (query_rotary is None and key_rotary is None) or op.accurate:
        return op, ba
    target = generation.gpu_target()
    config = op.pinned(ba) or op.derived(ba, target)
    if not isinstance(config, BackwardTiles):
        return op, ba
    q_spec = rotary_spec(query_rotary, ba.arguments["query"].shape[-1])
    k_spec = rotary_spec(key_rotary, ba.arguments["key"].shape[-1])
    owns_q, owns_k = backward_rotary_ownership(op, ba, config, target, q_spec, k_spec)
    if not (owns_q or owns_k):
        return op, ba
    interpret = bool(ba.arguments.get("interpret", False))
    rot_op = dataclasses.replace(
        op,
        query_rotary=(q_spec.start, q_spec.count, q_spec.scale) if owns_q and q_spec is not None else None,
        key_rotary=(k_spec.start, k_spec.count, k_spec.scale) if owns_k and k_spec is not None else None)
    rot_args = dict(ba.arguments)
    rot_args["query_rotary"] = ((query_rotary.cos, query_rotary.sin)
                                if owns_q and query_rotary is not None else None)
    rot_args["key_rotary"] = ((key_rotary.cos, key_rotary.sin)
                              if owns_k and key_rotary is not None else None)
    rot_ba = tokamax.BoundArguments(rot_op, rot_args)
    if rot_op.declined(rot_ba, target) is not None:
        return op, ba
    if not interpret and rot_op.uncertified(rot_ba, target, checked=True) is not None:
        return op, ba
    return rot_op, rot_ba


def backward_rotary_held(query: jax.Array, key: jax.Array, value: jax.Array, spans, hooks, *,
                         natural: bool, query_rotary=None, key_rotary=None) -> tuple[bool, bool]:
    """Whether the derived Mosaic backward schedule absorbs `(query_rotary, key_rotary)` in its stores
    without triggering compilation or allocating concrete buffers."""
    from dew.nn.kernels.templates import attention_mosaic
    from dew.nn.kernels.templates.attention import OutputResiduals

    target = generation.gpu_target()
    found: list[tuple[bool, bool]] = []

    def check(q, k, v, sp, hk):
        dout = jnp.zeros((*q.shape[:3], v.shape[3]), q.dtype)
        rows = jnp.zeros((q.shape[0], q.shape[2], q.shape[1]), jnp.float32)
        op, args = attention_mosaic._backward_call(
            q, k, v, sp, hk, dout, OutputResiduals(dout, rows, rows),
            scale=None, natural=natural, accurate=False, rounded=True)
        ba = op.bind(*args, interpret=False)
        config = op.pinned(ba) or op.derived(ba, target)
        if isinstance(config, BackwardTiles):
            q_spec = rotary_spec(query_rotary, q.shape[-1])
            k_spec = rotary_spec(key_rotary, k.shape[-1])
            found.append(backward_rotary_ownership(op, ba, config, target, q_spec, k_spec))
        return ()

    jax.eval_shape(check, query, key, value, spans, hooks)
    return found[0] if found else (False, False)


def tpu_backward_values(
    layout: mosaic.Family, tiles: BackwardTiles, *, is_dq: bool, queries_first: bool, fused: bool,
    width: int, value_width: int, dtype: jnp.dtype, accurate: bool, dropped: bool,
    score_mod, score_types: tuple, spec: algebra.Forward, runs: int,
) -> tuple[tuple[dict, tuple], tuple]:
    """TPU backward launch value/held-value descriptors for `MosaicBackward._scopes_with_bytes`."""
    from dew.nn.kernels.templates.attention_mosaic_dq import lane_partials

    share_w, share_v = width // tiles.columns, value_width // tiles.columns
    live = step_live_tiles(tiles.block_q, tiles.block_k, backward=True, accurate=accurate, dropped=dropped,
                           dtype=dtype, score_mod=score_mod, score_types=score_types, spec=spec,
                           keys_first=not (is_dq or queries_first), fused=fused, runs=runs)
    if is_dq:
        blocks = {"keys": ((tiles.block_k, width), dtype), "values": ((tiles.block_k, value_width), dtype)}
        lanes = lane_partials(layout)
        summed = () if lanes is None else (((tiles.block_q, lanes), jnp.float32),) * 2
        held_values = (((tiles.block_q, share_w), jnp.float32),) * (2 if accurate else 1) + summed
        return (blocks, live), held_values
    blocks = {"queries": ((tiles.block_q, width), dtype), "douts": ((tiles.block_q, value_width), dtype)}
    held_values = (((tiles.block_k, share_w), jnp.float32), ((tiles.block_k, share_v), jnp.float32))
    outputs = ((((tiles.block_q, width), jnp.float32),) if fused else ()) + live
    return (blocks, outputs), held_values


def dkv_scope_dtypes(op, query, key, value, dkv_family: mosaic.Family, dkv: BackwardTiles,
                     config: BackwardTiles, padded_k: int) -> tuple[jnp.dtype, jnp.dtype]:
    """Resolved `(dk_dtype, dv_dtype)` for `MosaicBackward._scopes_with_bytes`."""
    from dew.nn.kernels.templates import attention_mosaic_dkv as dkv_launch
    from dew.nn.kernels.templates.attention_mosaic_program import holders

    pair = holders(dkv_family, dkv.consumers) * dkv.block_k
    dkv_by_key = dkv_launch.key_head_walks(
        dkv_family, op.score_kinds, query.shape[2] // key.shape[2],
        query.shape[0] * key.shape[2] * (padded_k // pair), fused=config.fused)[2]
    return dkv_launch.dkv_output_dtype(
        dkv_family, key.dtype, value.dtype, sole_writer=dkv_by_key or query.shape[2] == key.shape[2],
        rounded=op.rounded, accurate=op.accurate)


def column_launches(columns: int, widths: tuple[int, ...], name: str,
                    run: Callable[[tuple[tuple[int, int], ...], str], tuple]) -> tuple:
    """Join the two column-wise outputs (dQ and optional keyed dQ, or dK and dV).
    Only the first launch contributes row statistics and parameter gradients.
    """
    if columns == 1:
        return run(tuple((0, width) for width in widths), name)
    parts = tuple(width // columns for width in widths)
    launched = [run(tuple((c * p, p) for p in parts), f"{name}_columns{c}") for c in range(columns)]
    first = launched[0]

    def join(index: int):
        return None if first[index] is None else jnp.concatenate([out[index] for out in launched], axis=-1)

    return join(0), join(1), *first[2:]


def walk_streams(family: mosaic.Family, blocks: dict, hooked: dict, stages: int, consumers: int,
                 swizzles: dict, products: tuple) -> dict:
    """Open `blocks` and `hooked` streams at `stages` slots, holding streams read only by ahead products
    (`placed.ahead_alone`) in one slot on `places_on_role` families."""
    once = ({name: blocks.pop(name) for name in placed.ahead_alone(products)}
            if family.places_on_role else {})
    streams = family.streams({**blocks, **hooked}, stages, consumers, swizzles=swizzles)
    if once:
        streams = {**streams, **family.streams(once, 1, consumers, swizzles=swizzles)}
    return streams


def uses_anchor_key(family: mosaic.Family, dropped: bool) -> bool:
    """Fast backwards that subtract the selected key's exact self-difference."""
    return dropped or family.copies_tiled_rows


def folds(family: mosaic.Family, dtype, *, accurate: bool, dropped: bool, hooked: bool) -> bool:
    """Whether a fused backward takes the folded fast form (`_Backward.folded`,
    `attention_backward_algebra.folded_rows`): a fast bf16 call of no hook, dropout or anchor key, its weights
    each score's power of two less its row's normalizer and its cotangents about its row's centre, two rows'
    statistics a score where the plain form reads four and divides by its total; a placed walk's
    (`placed.Tcgen05Walked`, its issuer's products ahead) as its consumers' own."""
    return not (accurate or dropped or hooked or jnp.dtype(dtype) != jnp.dtype(jnp.bfloat16)
                or uses_anchor_key(family, dropped))


@dataclasses.dataclass(frozen=True)
class _Backward:
    """Static choices for a Mosaic GPU backward launch."""

    program: _Program[BackwardTiles]
    spec: algebra.Forward
    accurate: bool
    consumers: int
    interpret: bool
    fused: bool
    kinds: tuple[Kind, ...]
    approx_math: bool
    hooked: tuple[bool, bool]
    dropped: bool
    reduces: bool
    rounded: bool = True
    registered: BackwardRegisters | None = None
    query_only: bool = False
    overlapped: bool = True
    inverted: bool = False
    prescaled_queries: bool = False
    folded: bool = False
    """The folded fast form (`attention_backward_algebra.folded_rows`): its rows' `peak` the log2 normalizer
    `L` and `anchor` the centre `D`, `total` and `delta` unread."""
    unscaled_logits: bool = False
    """Its queries as the call took them, not by its power (`spec.prescale`): each score taken by the power
    where it is scaled (`unscaled_factor`, in the folded form's multiplier), its dK of them as it is, so no
    pass over the queries runs ahead of the launch (`prescaled_queries`') nor any in it (`scaled`')."""
    query_rotary: RotarySpec | None = None
    """Optional inverse-RoPE + scale pullback fused into a split `attention_dq` store."""
    key_rotary: RotarySpec | None = None
    """Optional inverse-RoPE + scale pullback fused into a `dK` backward store."""

    def registers(self, *, dq: bool) -> int | None:
        if self.registered is None or not self.program.family.budgets_registers:
            return None
        return self.registered.at(self.program.tiles, dq=dq, family=self.program.family)

    def kernel(self, entry, query, *, out_type: tuple, grid: tuple, grid_names: tuple, name: str,
               tile_walk: TileWalk, widths: int, issued: int, asymmetric: bool = False, group: int = 1,
               reduced: int | None = None, reduces: bool = True, tmem: int = 0,
               joined: tuple = (), producer: int | None = None) -> Callable:
        """Charge each launch for the products it owns (`widths`, `modelled`) and the tiles its programs
        walk; a spans call's launch, whose walk its data decides (`stated` None), XLA's estimate of its
        dense tiles at the `issued` product columns it computes, of the operands it is called with (its
        gradients' buffers among them) and its outputs (`dense_estimate`), its count unsized (`estimated`)."""
        family = self.program.family
        batch, queries, heads, _ = query.shape
        # A walked placement's first compute warpgroup alone copies its resident tile and stores its sums
        # (`placed.Tcgen05Walked`): its warpgroups no class.
        alike = alike_places(family, self.consumers, asymmetric=asymmetric or family.places_on_role)
        cost = stated(self.spec, batch, heads, tile_walk=tile_walk, alike=alike,
                      on_role=family.places_on_role)
        # Grouped dK/dV walks query heads serially. Their total step count stays the same.
        if group > 1 and cost is not None and cost.longest is not None:
            cost = dataclasses.replace(cost, longest=cost.longest * group)
        if reduced is None:
            reduced = reducing(family, self.consumers, self.reduces)
        built = functools.partial(
            family.kernel, entry, out_type=out_type, grid=grid, grid_names=grid_names, name=name,
            consumers=self.consumers, cluster=family.cluster if family.pairs_product else 1,
            interpret=self.interpret, approx_math=self.approx_math, tmem=tmem, reduces=reduces,
            reducing_warpgroups=reduced, registers=resources.Counted(self.registers(dq=not tile_walk.keyed)),
            # Its joined warpgroups' and its lowered one's registers (`producer`) where its roles move them.
            joined=joined, producer=producer,
            model_flops=modelled(self.spec, batch, heads, self.spec.queries or queries, widths))
        if cost is not None:
            return built(cost=cost)

        def launch(*operands):
            return estimated(built(cost=dense_estimate(batch, heads, tile_walk, issued, operands, out_type)))(
                *operands)

        return launch

    def places_read(self, *, masked: bool | None = None) -> tuple[bool, bool]:
        return algebra.places_read(self.spec, masked=masked is not False, hooked=self.hooked,
                                   dropped=self.dropped,
                                   padded=self.spec.keys % self.program.tiles.block_k != 0)

    @property
    def how(self) -> algebra.Recompute:
        return algebra.recompute(self.spec)

    @property
    def scale(self) -> float:
        return self.spec.scale

    @property
    def grad_scale(self) -> float:
        return self.spec.scale * self.spec.prescale

    @property
    def scaled(self) -> bool:
        return self.spec.prescale != 1.0 and not self.prescaled_queries and not self.unscaled_logits

    @property
    def streams_logits(self) -> bool:
        """Whether a keys-first walk reads its logits' queries (by its power, `by_power`) from a stream of
        their own beside its queries: not where it takes each score by the power itself (`unscaled_logits`),
        its queries then its logits' too."""
        return not self.unscaled_logits

    @property
    def unscaled_factor(self) -> float:
        """The power a walk of unscaled logits (`unscaled_logits`) takes its scores by where it scales them,
        else 1: a power of two, so each score's product with it is the prescaled queries' score."""
        return self.spec.prescale if self.unscaled_logits else 1.0

    @property
    def summed(self) -> tuple[bool, ...]:
        return tuple(not self.query_only and kind in DQ_GRADS for kind in self.kinds)

def _relay_tiles(family: mosaic.Family, consumers: int, rows: int, depth: int, dtype) -> list:
    shape = family.relay_shape(rows, depth)
    return [family.staged_memory((consumers, *shape), dtype, family.relay_swizzle)] if shape else []


def _relayed(walk: _Backward, relay: list, index) -> _Backward:
    if not relay:
        return walk
    family = walk.program.family.relaying(relay[0].at[index])
    return dataclasses.replace(walk, program=dataclasses.replace(walk.program, family=family))


def _score_params(family: mosaic.Family, refs, kinds: tuple[Kind, ...], row, head, first, like,
                  k_first=None, *, keys_first: bool = False, held: tuple | None = None, slots=None,
                  streamed: tuple[int, ...] = (), at: tuple = (0, 0)) -> tuple:
    held = (None,) * len(kinds) if held is None else held
    return params_read(refs, kinds, lambda index, ref, kind, origins: _param(
        family, ref, kind, row, head, first, like, k_first, keys_first=keys_first, held=held[index],
        slot=slots[score_stream(index)] if slots is not None and index in streamed else None, at=at,
        origins=origins))

def _read(value):
    return value() if isinstance(value, functools.partial) else value


def splits_scores(family: mosaic.Family, *, accurate: bool, dropped: bool, hooked: bool) -> bool:
    """Whether a compiled walk of `family`'s whose consumers' scores are their own (`_Backward.overlapped`)
    splits `_scores` into overlapped `_score_weights` + `_score_cotangents`."""
    return (family.products_overlap and not family.operands_in_registers and not accurate and not dropped
            and not hooked)


def _splits_scores(walk: _Backward) -> bool:
    """Whether to split `_scores` into overlapped `_score_weights` + `_score_cotangents`."""
    return walk.overlapped and not walk.interpret and splits_scores(
        walk.program.family, accurate=walk.accurate, dropped=walk.dropped, hooked=bool(walk.kinds))


def _read_rows(walk: _Backward, rows: tuple) -> tuple:
    """Each row statistic of `rows` (`STATISTICS`' order) its walk reads, read once; the folded form's
    normalizer and centre alone (`_Backward.folded`: its total, delta and anchor key never read)."""
    read = (0, 2) if walk.folded else range(len(rows))
    return tuple(_read(row) if index in read else row for index, row in enumerate(rows))


def _tile_scores(walk: _Backward, slots: tuple, resident: tuple, rows: tuple,
                 coords: algebra.Coords | functools.partial[algebra.Coords], whole,
                 shape: tuple[int, int], *, masked: bool | None, whole_operands: bool = False,
                 on_weights: Callable | None = None, after_weights: Callable | None = None
                 ) -> tuple[jax.Array, jax.Array]:
    """Compute `(weights, cotangents)` for a queries-first fast-form backward tile."""
    family = walk.program.family
    (q_slot, do_slot), (keys, values) = slots, resident
    held, values_t = keys.transpose((1, 0)), values.transpose((1, 0))
    # S's products and dP's, issued together (`Issuer.summed_together`).
    score_products = (lambda acc: family.products(acc, q_slot, held),
                      lambda acc: family.products(acc, _read(do_slot), values_t))
    if not family.operands_in_registers:
        rows = _read_rows(walk, rows)
        if not walk.scaled:
            # Read ahead of the products; when queries prescale in registers (`scaled`), defer until after
            # `S` so document bounds/ids do not stay live beside the register query operand.
            coords = _read(coords)
    if _splits_scores(walk):
        # Read ahead of the products, or on a scaled walk bound after S's product (below).
        tile_coords = coords

        def prepare_weights(s):
            if masked is None:
                exps, w, sl = lax.cond(
                    whole,
                    lambda: _score_weights(
                        walk, _read(tile_coords), (), s, rows[0], rows[1], masked=False)[:3],
                    lambda: _score_weights(
                        walk, _read(tile_coords), (), s, rows[0], rows[1], masked=True)[:3],
                )
                sn = None
            else:
                exps, w, sl, sn = _score_weights(walk, _read(tile_coords), (), s, rows[0], rows[1],
                                                 masked=masked)
            if on_weights is not None and not whole_operands:
                on_weights(algebra.value_weights(exps, w, q_slot.dtype, walk.dropped))
            return w, sl, sn

        if walk.scaled or on_weights is not None:
            # Free S before allocating dP so peak registers hold at the deepest ring while overlapping dV
            # with dP and `_score_cotangents` via `product_with`.
            if walk.scaled:
                s = family.registers_product(by_power(family.left_of(q_slot), walk.spec.prescale), held)
                tile_coords = _read(coords)
            else:
                s = family.product(q_slot, held, shape)
            weights, slopes, seen = prepare_weights(s)
            if after_weights is not None and not whole_operands:
                _, dp = family.product_with(_read(do_slot), values_t, shape, after_weights)
            else:
                dp = family.product(_read(do_slot), values_t, shape)
        else:
            # S's weights made as dP runs on (`Issuer.summed_together`'s `then`), in shared-keys steps.
            (weights, slopes, seen), dp = (read() for read in family.summed_together(
                (shape, shape), score_products, then=(prepare_weights, None)))
            if after_weights is not None and not whole_operands:
                after_weights()
        exponentials = weights
        if masked is None:
            def pull_cotangents(*, is_masked: bool):
                coords_now = _read(tile_coords)
                sn = algebra.seen(walk.spec, coords_now, weights) if is_masked else None
                return gradient.pulled(_score_cotangents(coords_now, weights, dp, rows[2], rows[3], sn,
                                                         folded=walk.folded),
                                       slopes, sn, ())[0]
            cotangents = lax.cond(whole, functools.partial(pull_cotangents, is_masked=False),
                                  functools.partial(pull_cotangents, is_masked=True))
        else:
            cotangents = _score_cotangents(_read(tile_coords), weights, dp, rows[2], rows[3], seen,
                                           folded=walk.folded)
            cotangents = gradient.pulled(cotangents, slopes, seen, ())[0]
    else:
        if walk.scaled:
            s = family.registers_product(by_power(family.left_of(q_slot), walk.spec.prescale), held)
            dp = family.product(_read(do_slot), values_t, shape)
        else:
            s, dp = (read() for read in family.summed_together((shape, shape), score_products))

        def scores(*, is_masked: bool):
            # A tile every query sees whole (`is_masked` False) takes no mask (`_dq_step`'s choice).
            tile_coords = _read(coords)
            exps, w, cot, sl, sn = _scores(walk, tile_coords, (), s, dp, *rows, masked=is_masked)
            multiplier = algebra.drawn(tile_coords, tile_coords.q_pos, tile_coords.k_pos)
            if multiplier is not None:
                exps, w = exps * multiplier, w * multiplier
            return exps, w, gradient.pulled(cot, sl, sn, ())[0]
        if masked is None:
            # Read rows ahead of `lax.cond`: `rings.Slots` caches its first read, so reading inside one
            # branch would leak that branch's tracer into the other branch.
            rows = _read_rows(walk, rows)
            exponentials, weights, cotangents = lax.cond(whole, functools.partial(scores, is_masked=False),
                                                         functools.partial(scores, is_masked=True))
        else:
            exponentials, weights, cotangents = scores(is_masked=masked)
    if whole_operands:
        return weights, cotangents * walk.grad_scale
    if q_slot.dtype == jnp.bfloat16:
        # The fast form's one saturating part (`cotangent_parts`'), formed by the family (`Family.formed`:
        # natively a pair a `cvt.rn.satfinite`, the same bits).
        (part,) = family.formed(cotangents * walk.grad_scale, 1, walk.interpret)
    else:
        part = mosaic.unscaled_part(*algebra.cotangent_parts(cotangents * walk.grad_scale, q_slot.dtype,
                                                             accurate=False))
    return algebra.value_weights(exponentials, weights, _read(do_slot).dtype, walk.dropped), part


def _score_logits(walk: _Backward, coords: algebra.Coords, params: tuple, s, *, masked: bool):
    """Shared mask and hooked-logits prologue for `_score_weights` and `_scores`."""
    if walk.hooked[0]:
        # Hold query places in the accumulator's layout (matching `attention_mosaic_forward._step`) so
        # row-indexed hooks (`q_pos[:, :1]`) lower at 32-row tiles on `mma.sync`.
        coords = coords._replace(q_pos=walk.program.family.as_tile(coords.q_pos))
    seen = algebra.seen(walk.spec, coords, s) if masked else None
    how = walk.how
    logits, slopes = gradient.tile_logits(coords.hooked(walk.spec.score_mod), s, seen, coords.q_pos,
                                         coords.k_pos, params,
                                         scale=(walk.spec.scale if how.factor is None else 1.0)
                                         * walk.unscaled_factor, slopes=True)
    return logits, slopes, seen


def _score_weights(walk: _Backward, coords: algebra.Coords, params: tuple, s, peak, total, *,
                   masked: bool):
    """First half of `_scores`: mask, hooked logits + slopes, and derived unnormalized and normalized weights
    from `s`, `peak`, and `total` (runnable while `dP` is in flight); the folded form's from `s` and its
    rows' normalizer (`peak`'s place) alone, the call's scale in the multiplier."""
    if walk.folded:
        seen = algebra.seen(walk.spec, coords, s) if masked else None
        weights = folded_weights(s, _read(peak), seen, multiplier=walk.scale * walk.unscaled_factor * LOG2E,
                                 keys_first=bool(coords.keys_first))
        return weights, weights, None, seen
    logits, slopes, seen = _score_logits(walk, coords, params, s, masked=masked)
    exponentials, weights = derived_weights(
        keys_first=bool(coords.keys_first), how=walk.how, accurate=walk.accurate,
        inverted=walk.inverted).mapped({"logits": logits, "peak": _read(peak), "total": _read(total)})
    return exponentials, weights, slopes, seen


def _score_cotangents(coords: algebra.Coords, weights, dp, anchor, delta, seen, *, at_anchor=None,
                      folded: bool = False):
    """Second half of `_scores` for undropped fast-form walks: derived score cotangents from normalized
    `weights` and `dp`; the folded form's about its rows' centre (`anchor`'s place) alone."""
    if folded:
        return folded_cotangents(weights, dp, _read(anchor), seen, keys_first=bool(coords.keys_first))
    tiles = {"weights": weights, "products": dp, "anchor": _read(anchor), "delta": _read(delta)}
    if seen is not None:
        tiles["seen"] = seen
    if at_anchor is not None:
        tiles["at_anchor"] = at_anchor
    return derived_from_weights(keys_first=bool(coords.keys_first), masked=seen is not None,
                                anchored=at_anchor is not None).mapped(tiles)


def _scores(walk: _Backward, coords: algebra.Coords, params: tuple, s, dp, peak, total, anchor, delta,
            chosen, *, masked: bool):
    """Return `(exponentials, weights, cotangents, slopes, seen)` for a backward tile."""
    multiplier = algebra.drawn(coords, coords.q_pos, coords.k_pos)
    if not walk.accurate and multiplier is None:
        exponentials, weights, slopes, seen = _score_weights(walk, coords, params, s, peak, total,
                                                             masked=masked)
        # On the MXU, dP from a tiled matmul and its centre from a row dot can round differently even
        # when they are the very same inner product. Other keys keep their normal subtraction order.
        at_anchor = (algebra.at_key(coords, _read(chosen))
                     if uses_anchor_key(walk.program.family, walk.dropped) else None)
        cotangents = _score_cotangents(coords, weights, dp, anchor, delta, seen, at_anchor=at_anchor,
                                       folded=walk.folded)
        return exponentials, weights, cotangents, slopes, seen
    logits, slopes, seen = _score_logits(walk, coords, params, s, masked=masked)
    # A dropping anchor's centre can survive where its tile's product rounds to zero before the multiplier
    # joins it; take its self-difference as 0 as the accurate form does. The undropped fast form omits it.
    at_anchor = algebra.at_key(coords, _read(chosen))
    tiles = {"logits": logits, "products": dp, "peak": _read(peak), "total": _read(total),
             "anchor": _read(anchor), "delta": _read(delta), "at_anchor": at_anchor}
    if multiplier is not None:
        tiles["keep"] = multiplier
    if seen is not None:
        tiles["seen"] = seen
    forms = derived_cotangents(bool(coords.keys_first), multiplier is not None, seen is not None, walk.how,
                               walk.accurate, anchored=True, inverted=walk.inverted)
    exponentials, weights, cotangents = forms.mapped(tiles)
    return exponentials, weights, cotangents, slopes, seen
def _rescaled_parts(walk: _Backward, acc, shift, rhs, refs: tuple, staged: tuple = ()):
    """Rescale fp16 accumulator `acc` by `shift` and accumulate its two staged parts against `rhs`."""
    family = walk.program.family
    acc = family.rescaled_products(acc, lambda value: scalar_power2(value, shift), (), rhs,
                                   walk.interpret)
    for index, ref in enumerate(refs):
        if staged:
            family.staged(staged[index], ref)
        acc = family.products(acc, ref.transpose((1, 0)), rhs)
    return acc


def _parts_dq(walk: _Backward, refs: tuple, keys, shape: tuple[int, int], exponent) -> jax.Array:
    """Compute fp16 dQ from two staged cotangent parts and restore by `exponent`."""
    family = walk.program.family
    low, high = refs
    return algebra.running_restored(family.product(low, keys, shape) + family.product(high, keys, shape),
                                    exponent)


def _dq_added(walk: _Backward, dq_ref, out_smem, place: tuple, index, q_first, dq, *,
              columns: tuple[pl.Slice, int] | None = None, lent=None,
              q_rotary_refs: tuple | None = None) -> None:
    """Atomically add a consumer's dQ tile into `dq_ref` through rotating `out_smem` slots, or through its
    one slot and the `lent` buffer (`FusedStaging.lent`) in turn, every earlier add retired."""
    row, head = place
    rows = dq.shape[0]
    # Its share of the head's columns where its program's consumers share dQ (`columns`: the share and the
    # head's width).
    share, width = (None, dq.shape[1]) if columns is None else columns
    share_first = 0 if share is None else share.start
    assert isinstance(share_first, int)
    dq = rotary_stored(walk.program.family, dq, walk.query_rotary, q_rotary_refs, row, q_first,
                       share_first=share_first)
    view = dq_ref.at[index if walk.interpret else 0,
                     *head_slice(walk.program.family, row, head, pl.ds(q_first, rows), dq_ref.dtype,
                                 width=width)]
    if share is not None:
        view = view.at[:, share]
    if out_smem is None:
        walk.program.family.added(dq, view, walk.interpret, smem=None)
        return
    if out_smem.ndim == 4:
        walk.program.family.added(dq, view, walk.interpret, smem=out_smem.at[index, :, pl.ds(0, rows)])
        return
    if lent is not None:
        walk.program.family.added(dq, view, walk.interpret, smem=(out_smem.at[index, pl.ds(0, rows)], lent),
                                  drained=True)
        return
    slots = out_smem.shape[1] // rows
    slot = lax.rem(lax.div(q_first, rows), slots) if slots > 1 else 0
    walk.program.family.added(dq, view, walk.interpret, smem=out_smem.at[index, pl.ds(slot * rows, rows)],
                              pending=slots - 1)


def _query_program(program: _Program, streams, k_ref, v_ref, spans, *, score: tuple = ((), ()), heads: int,
                   kv_heads: int, queries: int, consumers: int, grid: tuple[int, ...] = (),
                   grid_names: tuple[str, ...] = ("heads",)) -> tuple:
    """Open query-program key/value/score streams -> `(row, head, views, streams, pair_first, streamed)`."""
    block_q, family = program.tiles.block_q, program.family
    row, head = batch_head(family, heads, grid, grid_names)
    pair = consumers * block_q
    refs, kinds = score
    views = _views_of(family, {"keys": k_ref, "values": v_ref}, row, lax.div(head, heads // kv_heads),
                      heads=kv_heads)
    if riding(family, kinds, "keys"):
        views |= score_views(family, refs, kinds, "keys", row, head, program.query_tile(queries // pair),
                             band=(pair, program.tiles.block_k))
    if spans is not None and spans.walk_count is not None:
        # Each step's key tiles, read through its pair's ranges where its walk is indexed
        # (`_Program.tile_of`).
        views = indexed_views(views, program.tile_of(program.query_tile(queries // pair) * pair, spans, row))
    streams = family.opened(streams, views)
    pair_first = program.query_tile(queries // pair) * pair
    streamed = _streamed([program.reach(pair_first + index * block_q, spans, row)[:2]
                          for index in range(consumers)])
    return row, head, views, streams, pair_first, streamed


def _query_tile_loaded(family: mosaic.Family, refs: tuple, smem: tuple, loaded: tuple, place: tuple, first,
                       index, *, issued=True) -> None:
    """Load each resident query-side `(ref, smem)` tile at `(row, head, first)` against its barrier: over a
    pair (`pairs_product`) the pair's rows from `first`, each CTA its own block of them (`rings.Split`)."""
    row, head = place
    pair = family.cluster if family.pairs_product else 1

    def view(ref, stage):
        found = ref.at[head_slice(family, row, head, pl.ds(first, pair * stage.shape[1]), ref.dtype,
                                  width=stage.shape[-1])]
        return rings.Split(found, 0) if pair > 1 else found

    family.loaded(tuple((view(ref, stage), stage.at[index], barrier.at[index])
                        for ref, stage, barrier in zip(refs, smem, loaded, strict=True)), issued=issued)


def _peak_live_tiles(jaxpr: jax_core.Jaxpr, tile: tuple[int, int]) -> int:
    """Peak live `tile`-shaped arrays across `jaxpr`, recursively counting nested-call transients beyond
    the inputs already live in the parent frame (`programs.live`)."""
    peak = len(tile_values(jaxpr.outvars, tile))
    for eqn, before, _, during in tile_lifetimes(jaxpr, tile):
        peak = max(peak, len(during))
        for sub in jax_core.jaxprs_in_params(eqn.params):
            used = tile_values(sub.outvars, tile)
            for inner in programs.live(sub.eqns, sub.outvars):
                used.update(tile_values(inner.invars, tile))
            shared_in = len(tile_values(sub.invars, tile) & used)
            peak = max(peak, len(before) + _peak_live_tiles(sub, tile) - shared_in)
    return peak


def _trace_step_tile_count(*, block_q: int, block_k: int, backward: bool, natural_form: bool,
                           scaled: bool, accurate: bool, dropped: bool, dtype: str,
                           score_mod: Callable | None, score_types: tuple[tuple[Kind, str], ...],
                           form: str, ids: bool, ragged_q: bool, ragged_k: bool, span_runs: int,
                           raw: bool, natural: bool, subtracted: bool,
                           keys_first: bool = False, fused: bool = False) -> int:
    """Trace the emitted step (`_scores` / `algebra.modify` + `peak` + `weights`) at its `(block_q, block_k)`
    geometry, orientation, pullback, `algebra.recompute` mode, and `algebra.seen` visibility (`span_runs`
    intervals) and return its peak live 2D score tiles."""
    tile = (block_k, block_q) if keys_first else (block_q, block_k)
    out_dtype = jnp.dtype(dtype)
    s_in, row = jax.ShapeDtypeStruct(tile, jnp.float32), jax.ShapeDtypeStruct((block_q,), jnp.float32)
    chosen_in = jax.ShapeDtypeStruct((block_q,), jnp.int32)
    q_pos, k_pos = jax.ShapeDtypeStruct(tile, jnp.int32), jax.ShapeDtypeStruct(tile, jnp.int32)
    param_avals = tuple(jax.ShapeDtypeStruct(() if kind is Kind.HEAD else tile, jnp.dtype(dt))
                        for kind, dt in score_types)
    kinds = tuple(kind for kind, _ in score_types)
    has_mask = form != "full" or ids or ragged_q or ragged_k
    spec = algebra.Forward(form, block_k - 1 if ragged_k else block_k, ids=ids, scale=1.0 / 8.0,
                           natural=natural_form or natural, headroom=scaled, score_mod=score_mod,
                           queries=block_q - 1 if ragged_q else None,
                           walked_keys=block_k if ragged_k else None,
                           subtracted=subtracted if raw else False)
    span_avals = ((jax.ShapeDtypeStruct((block_q,), jnp.int32),
                   jax.ShapeDtypeStruct((block_q,), jnp.int32)) * span_runs)
    id_avals = (jax.ShapeDtypeStruct((block_q,), jnp.int32),
                jax.ShapeDtypeStruct((block_k,), jnp.int32)) if span_runs and ids else ()
    drop_avals = ((jax.ShapeDtypeStruct((), jnp.uint32), jax.ShapeDtypeStruct((), jnp.uint32),
                   jax.ShapeDtypeStruct((), jnp.int32), jax.ShapeDtypeStruct((), jnp.int32))
                  if dropped else ())
    n_span, n_id, n_drop = len(span_avals), len(id_avals), len(drop_avals)
    extra_avals = (*span_avals, *id_avals, *drop_avals)
    n_extra = len(extra_avals)

    def build_coords(q, k, extra):
        span_args = (tuple((extra[2 * i], extra[2 * i + 1]) for i in range(span_runs))
                     if span_runs else None)
        id_args = extra[n_span:n_span + n_id] if n_id else None
        drop_args = extra[n_span + n_id:n_span + n_id + n_drop]
        draw = Draw((drop_args[0], drop_args[1]), drop_args[2], drop_args[3], 0.1) if drop_args else None
        return algebra.Coords(q, k, spans=span_args, ids=id_args, drop=draw, keys_first=keys_first)

    if backward:
        family = bundle("v5e", jnp.bfloat16)
        assert family is not None
        tiles = BackwardTiles(max(block_q, family.rows), max(block_k, family.rows), 2, 1,
                              fused=fused, family=family.name)
        prog = _Program(family, tiles, 1, 1, spec.keys, spec.form == "causal")
        walk = _Backward(prog, spec, accurate=accurate, consumers=1, interpret=False, fused=fused,
                         kinds=kinds, approx_math=not accurate, hooked=(False, False), dropped=dropped,
                         reduces=False, inverted=keys_first or fused)

        def backward_step(s, dp, peak, total, anchor, delta, q, k, chosen, carry_row, *rest):
            extra, params = rest[:n_extra], rest[n_extra:]
            coords = build_coords(q, k, extra)
            exps, weights, ds, slopes, seen = _scores(walk, coords, params, s, dp, peak, total, anchor,
                                                      delta, chosen, masked=has_mask)
            if keys_first:
                ds_out, param_grads = gradient.pulled(ds, slopes, seen, kinds, KEY_ROWS)
                kept = tuple(grad for grad in param_grads if grad is not None)
                weights_out = (algebra.value_weights(exps, weights, out_dtype, dropped) if fused
                               else algebra.value_parts(weights, out_dtype))
                return weights_out, ds_out.astype(out_dtype), *kept
            if fused:
                ds_out = gradient.pulled(ds, slopes, seen, ())[0]
                return algebra.value_weights(exps, weights, out_dtype, dropped), ds_out.astype(out_dtype)
            empty = jnp.zeros((), jnp.float32)
            summed = tuple(kind in DQ_GRADS for kind in kinds)
            sums = gradient.DqSums(empty, carry_row, carry_row, (carry_row,) * len(kinds),
                                   (carry_row,) * len(kinds), empty, carry_row, carry_row)
            terms, scaled_ds, keyed = gradient.dq_issued(
                sums, exps, ds, slopes, seen, out_dtype, total, scale=spec.scale,
                kinds=kinds, summed=summed, accurate=accurate, rows=True)
            parts = tuple(algebra.formed_parts(scaled_ds, out_dtype, accurate=accurate, rows=True))
            return (terms.residual, terms.mass, terms.grads, terms.weighed, terms.keyed_mass,
                    terms.keyed_shift, parts, keyed)

        jaxpr = jax.make_jaxpr(backward_step)(
            s_in, s_in, row, row, row, row, q_pos, k_pos, chosen_in, row, *extra_avals, *param_avals).jaxpr
    else:
        def forward_step(s, m, l_val, q, k, *rest):
            extra, params = rest[:n_extra], rest[n_extra:]
            coords = build_coords(q, k, extra)
            mod = algebra.modify(spec, s, coords, params, masked=has_mask)
            new_m, alpha = algebra.peak(spec, m, mod)
            w = algebra.weights(spec, mod, new_m)
            keep = algebra.drawn(coords, q, k)
            if keep is not None:
                w = w * keep
            if scaled:
                exp = jnp.ones((block_q,), jnp.int32)
                held = algebra.Scaled(exp, exp, algebra.raised_weights(spec, mod, lambda: new_m))
                return (*algebra.at_scale(w, held), new_m, alpha)
            return w.astype(out_dtype), algebra.total(l_val, alpha, w), new_m

        jaxpr = jax.make_jaxpr(forward_step)(
            s_in, row, row, q_pos, k_pos, *extra_avals, *param_avals).jaxpr
    return _peak_live_tiles(jaxpr, tile)


_STEP_TILE_CACHE: collections.OrderedDict = collections.OrderedDict()
_TRACE_Q, _TRACE_K = 128, 256


def step_live_tiles(block_q: int, block_k: int, *, spec: algebra.Forward, backward: bool = False,
                    natural_form: bool = False, scaled: bool = False, accurate: bool = False,
                    dropped: bool = False, dtype=jnp.bfloat16, score_mod: Callable | None = None,
                    score_types: tuple = (), keys_first: bool = False, fused: bool = False,
                    runs: int = 1) -> tuple:
    """Live score tiles in TPU VMEM derived by tracing the emitted step.
    Hookless calls are shape-invariant once visibility facts (`ragged_q`, `ragged_k`) are fixed and share one
    canonical non-square trace `(_TRACE_Q, _TRACE_K)`; hook-bearing calls trace at `(block_q, block_k)`
    so geometry-dependent score hooks reflect their actual tile live set."""
    dtype_name = jnp.dtype(dtype).name
    typed_scores = tuple((kind, jnp.dtype(dt).name) for kind, dt in score_types)
    ragged_q = algebra.padded_queries(spec) is not None
    ragged_k = spec.form != "spans" and (spec.keys % block_k != 0 or spec.walked_keys is not None)
    span_runs = max(1, runs) if spec.form == "spans" else 0
    trace_q, trace_k = (_TRACE_Q, _TRACE_K) if score_mod is None else (block_q, block_k)
    facts: dict = {
        "block_q": trace_q, "block_k": trace_k, "backward": backward, "natural_form": natural_form,
        "scaled": scaled, "accurate": accurate, "dropped": dropped, "dtype": dtype_name,
        "score_types": typed_scores, "form": spec.form, "ids": spec.ids, "ragged_q": ragged_q,
        "ragged_k": ragged_k, "span_runs": span_runs, "raw": spec.raw, "natural": spec.natural,
        "subtracted": spec.subtracted, "keys_first": keys_first, "fused": fused}
    count = held_hook(score_mod, (step_live_tiles, *facts.items()),
                      lambda: _trace_step_tile_count(score_mod=score_mod, **facts), store=_STEP_TILE_CACHE)
    tile = (block_k, block_q) if keys_first else (block_q, block_k)
    return ((tile, jnp.float32),) * count


def kv_working_bytes(keys: int, width: int, value_width: int, k_dtype, v_dtype, *, group: int) -> int:
    """Per-query-head K/V bytes streamed by a `q_tiles` launch (`group` query heads share one KV head)."""
    return keys * (width * jnp.dtype(k_dtype).itemsize + value_width * jnp.dtype(v_dtype).itemsize) // group


def k_working_bytes(queries: int, width: int, value_width: int, q_dtype, do_dtype, *, fused: bool) -> int:
    """Per-(batch, head) bytes streamed by a `k_tiles` backward program (Q, dO, four fp32/i32 row stats,
    and fp32 dQ when fused)."""
    return queries * (width * jnp.dtype(q_dtype).itemsize + value_width * jnp.dtype(do_dtype).itemsize
                      + 16 + (width * 4 if fused else 0))


def _l2_head_group(total: int, max_heads: int, unit: int = 1) -> int:
    """Largest divisor of `total` that is a multiple of `unit` and at most `max_heads` (`unit` if none)."""
    limit = min(total, max_heads) // unit * unit
    for group in range(limit, unit - 1, -unit):
        if group > 0 and total % group == 0:
            return group
    return unit if unit > 1 and total % unit == 0 else 1


def batch_head(family: mosaic.Family, heads: int, grid: tuple[int, ...],
               grid_names: tuple[str, ...]) -> tuple:
    """Program `(batch, head)` indices for a `launch_grid` launch, grouped along `groups`/`local_heads` or
    ungrouped along `batch`/`heads`."""
    if grid_names[0] != "groups":
        return family.program_index("batch"), family.program_index("heads")
    bh = family.program_index("groups") * grid[2] + family.program_index("local_heads")
    return lax.div(bh, heads), lax.rem(bh, heads)


def launch_grid(family: mosaic.Family, heads: int, batch: int, tiles: int, tile_name: str, *,
                causal: bool, working_bytes: int = 0, unit: int = 1
                ) -> tuple[tuple[int, int, int], tuple[str, str, str]]:
    """3D launch grid and axis names (L2-grouped head tiles on causal register-budgeted GPU launches)."""
    # Its tiles along z and its batch along y (Mosaic GPU's leading axes of a 3D grid), within CUDA's grid.
    most = launches.CUDA_GRID[2]
    if causal and family.budgets_registers and tiles <= most and batch <= most:
        l2 = generation.gpu_target().l2_bytes if working_bytes > 0 else None
        total = batch * heads
        if l2 is not None and total * working_bytes > l2:
            group_heads = _l2_head_group(total, l2 // working_bytes, unit)
            if group_heads > 1 and total // group_heads <= most:
                return (total // group_heads, tiles, group_heads), ("groups", tile_name, "local_heads")
            return (heads, batch, tiles), ("heads", "batch", tile_name)
        return (tiles, batch, heads), (tile_name, "batch", "heads")
    return (heads, batch, tiles), ("heads", "batch", tile_name)
