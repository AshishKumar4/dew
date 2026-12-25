"""Vocab-tiled distillation forward/backward kernels for `dew.objectives.lm.chunked`."""

from __future__ import annotations

import dataclasses
import functools
import math
from collections.abc import Callable

import jax
import jax.numpy as jnp
from jax.custom_derivatives import zero_from_primal

from dew.nn.categorical import TokenGate, entropy, label_logit, rescaled, target_loss
from dew.nn.derivative_kinds import FieldHook
from dew.nn.derivatives import Realization, Statement, bind, with_gradients_formed
from dew.nn.kernels.templates import hooks
from dew.nn.precision import at_least_fp32, capped_logits
from dew.nn.programs import narrower


def _distill_tile_terms(states, matrix, labels, first: int | jax.Array, cap, columns,
                        precision: jax.lax.PrecisionLike, excluded, work, *, predict: bool,
                        differentiable: bool = False):
    """One vocabulary tile's logits and row terms `(target, peak, mass, rest, best)` with local argmax column
    in `[0, tile_w)`: where `LINEAR_CE_OP` takes the head's form (`chunked._head_form`) and nothing
    differentiates the tile, `linear_ce.head_terms`' row terms beside the tile as its product rounds it
    (bf16), which each reader widens where it reads it, no widened copy of the tile held; at least `work`
    otherwise."""
    from .chunked import _head_form, _row_terms, _whole_logits, _widened, _without

    if not differentiable:
        from dew.nn.kernels import linear_ce

        # Its temperature scales the KL alone, which reads the tile as stored: the tile's form is its head's.
        stored = linear_ce.head_terms(states, matrix, labels - first, best=predict, precision=precision,
                                      form=_head_form(excluded, cap, 1.0, columns))
        if stored is not None:
            _, peak, mass, rest, col, held = stored
            target = label_logit(held, labels - first).astype(work)
            return held, target, peak, mass, rest, ((peak, col) if predict and col is not None else None)
    raw = _whole_logits(states, matrix, precision)
    logits = _without(capped_logits(columns.logits(_widened(raw)), cap), first, excluded)
    picked, _, top, (peak, mass, rest) = _row_terms(logits, predict, labels - first, picked=True)
    return logits, picked, peak, mass, rest, top


def _distill_merge_kl(st_pk, st_ms, tt_pk, tt_ms, kl_sum, s_sum, own, theirs, finite, s_p, s_m_t,
                      t_p_safe, t_m_safe, tau, kl_work, valid_col, *, unit_temp: bool):
    """Merge one vocabulary tile into the running shift-invariant forward KL accumulators, the student's and
    the teacher's tiles (`own`, `theirs`) as their products hold them, each widened to `kl_work` where it is
    read: a row whose teacher tile is not finite (`finite`, `_teacher_fin`) read as the uniform one its
    peak and mass are (`t_p_safe`, `t_m_safe`), and the columns past the vocabulary as -inf
    (`_teacher_safe`), in the same pass, no widened copy of either tile held."""
    zero = jnp.zeros((), kl_work)
    t_safe = _teacher_safe(theirs, finite, valid_col, kl_work)
    if unit_temp:
        s_k, t_k = own.astype(kl_work), t_safe
        st_p_t, st_m_t = s_p.astype(kl_work), s_m_t.astype(kl_work)
        tt_p_t, tt_m_t = t_p_safe.astype(kl_work), t_m_safe.astype(kl_work)
    else:
        s_k = own.astype(kl_work) / tau[:, None]
        t_k = t_safe / tau[:, None]
        # Each tile's maxima held, as the rows' own (`chunked._online_softmax`): the merged terms are the same
        # at any shift, so no maximum's tangent enters to cancel against its sums'.
        st_p_t = jax.lax.stop_gradient(jnp.max(s_k, axis=-1))
        st_p_safe = jnp.where(jnp.isfinite(st_p_t), st_p_t, zero)
        st_m_t = jnp.sum(jnp.exp(s_k - st_p_safe[:, None]), axis=-1)
        tt_p_t = jax.lax.stop_gradient(jnp.max(t_k, axis=-1))
        tt_p_safe = jnp.where(jnp.isfinite(tt_p_t), tt_p_t, zero)
        tt_m_t = jnp.sum(jnp.exp(t_k - tt_p_safe[:, None]), axis=-1)
    tt_p_ref = jnp.where(jnp.isfinite(tt_p_t), tt_p_t, zero)
    st_p_ref = jnp.where(jnp.isfinite(st_p_t), st_p_t, zero)
    st_m_t = jnp.where(jnp.isfinite(st_p_t), st_m_t, zero)
    tt_m_t = jnp.where(jnp.isfinite(tt_p_t), tt_m_t, zero)
    t_exp = jnp.exp(t_k - tt_p_ref[:, None])
    kl_diff = (t_k - tt_p_ref[:, None]) - (s_k - st_p_ref[:, None])
    kl_tile = jnp.sum(jnp.where(t_exp > 0, t_exp * kl_diff, zero), axis=-1)
    nst_pk, ntt_pk = jnp.maximum(st_pk, st_p_t), jnp.maximum(tt_pk, tt_p_t)
    nst_ms = rescaled(st_pk, st_ms, nst_pk) + rescaled(st_p_t, st_m_t, nst_pk)
    ntt_ms = rescaled(tt_pk, tt_ms, ntt_pk) + rescaled(tt_p_t, tt_m_t, ntt_pk)
    dt1 = jnp.where((tt_ms > 0) & jnp.isfinite(tt_pk), tt_pk - ntt_pk, zero)
    ds1 = jnp.where((st_ms > 0) & jnp.isfinite(st_pk), st_pk - nst_pk, zero)
    dt2 = jnp.where((tt_m_t > 0) & jnp.isfinite(tt_p_t), tt_p_t - ntt_pk, zero)
    ds2 = jnp.where((st_m_t > 0) & jnp.isfinite(st_p_t), st_p_t - nst_pk, zero)
    nkl = (jnp.where(tt_ms > 0, rescaled(tt_pk, kl_sum + (dt1 - ds1) * tt_ms, ntt_pk), zero)
           + jnp.where(tt_m_t > 0, rescaled(tt_p_t, kl_tile + (dt2 - ds2) * tt_m_t, ntt_pk), zero))
    s_valid = s_k if valid_col is None else jnp.where(valid_col[None, :], s_k, zero)
    return nst_pk, nst_ms, ntt_pk, ntt_ms, nkl, s_sum + jnp.sum(s_valid, axis=-1)


def _teacher_fin(theirs, valid_col) -> jax.Array:
    """Whether each row of the teacher's tile is finite at every column it scores (`valid_col`'s, all where
    None), read as the tile is held."""
    finite = jnp.isfinite(theirs)
    return jnp.all(finite if valid_col is None else finite | ~valid_col[None, :], axis=-1)


def _teacher_safe(theirs, finite, valid_col, dtype) -> jax.Array:
    """The teacher's tile widened to `dtype`, a row not `finite` read as zeros (the uniform teacher its
    divergence reads, `kl_unif`, whose exponentials stay finite at its row's peak of 0: a non-finite row's
    finite logits read at that peak overflowed, its KL's discarded branch differentiated to NaN) and its
    columns past the vocabulary (`valid_col` False) as -inf, which its exponentials read as none."""
    clean = jnp.where(finite[:, None], theirs.astype(dtype), jnp.zeros((), dtype))
    return clean if valid_col is None else jnp.where(valid_col[None, :], clean, jnp.asarray(-jnp.inf, dtype))


def _distill_gate(gate: TokenGate, s_tgt, s_pk, s_ms, extra, slot: int, k_top: int, work):
    """Detached per-token CE gate from the finished vocab-tiled summaries."""
    if gate == "probability":
        return jax.lax.stop_gradient(jnp.exp(s_tgt - s_pk) / s_ms).astype(work)
    if k_top <= 1:
        return jnp.zeros(s_tgt.shape, work)
    scale = jnp.asarray(1.0 / math.log(k_top), work)
    if gate == "entropy_top20":
        return jax.lax.stop_gradient(jnp.clip(entropy(extra[slot]).astype(work) * scale, 0.0, 1.0))
    ent = jnp.log(s_ms) - extra[slot] / s_ms
    return jax.lax.stop_gradient(jnp.clip(ent.astype(work) * scale, 0.0, 1.0))


def _slice_strided_table(table: jax.Array, groups: int, local_vocab: int,
                         local_start, local_w: int) -> jax.Array:
    """Read `[groups * local_w, features]` from a replicated `[groups * local_vocab, features]` table."""
    return jax.lax.dynamic_slice_in_dim(
        table.reshape(groups, local_vocab, table.shape[1]), local_start, local_w, axis=1
    ).reshape(groups * local_w, table.shape[1])


def _slice_strided_columns(columns, groups: int, local_vocab: int, local_start, local_w: int):
    """Read `[groups * local_w]` column terms aligned with `_slice_strided_table`."""
    return jax.tree.map(
        lambda terms: jax.lax.dynamic_slice_in_dim(
            terms.reshape(groups, local_vocab), local_start, local_w, axis=1
        ).reshape(groups * local_w),
        columns)


@dataclasses.dataclass(frozen=True)
class _DistillLayout:
    """Shared position-major token layout, streamed vocab-tile collectives, and coordinate mapping for
    `_distill_run` and `_distill_bwd`."""

    rows: int
    positions: int
    own_tokens: int
    local_vocab: int
    global_vocab: int
    features: int
    t_features: int
    total_tokens: int
    token_tile: int
    local_tile: int
    vocab_tile: int
    v_offset: jax.Array
    vocab_group: tuple[str, ...]
    vocab_group_size: int
    table_axes: tuple[tuple[str, ...], tuple[str, ...]]
    ref_axes: tuple[tuple[str, ...], tuple[str, ...]]
    stream_mode: str
    stream_group_size: int

    @classmethod
    def of(cls, targets, table, reference, ref_table, tile: tuple[int, int],
           table_axes: tuple[tuple[str, ...], tuple[str, ...]],
           ref_axes: tuple[tuple[str, ...], tuple[str, ...]],
           vocab_group: tuple[str, ...], vocab_group_size: int,
           table_group_size: int, ref_group_size: int) -> _DistillLayout:
        rows, positions = targets.shape
        own_tokens = rows * positions
        s_group, _ = table_axes
        r_group, _ = ref_axes
        if s_group == r_group:
            stream_mode = "paired"
            stream_group_size = table_group_size
            local_vocab = table.shape[0]
        elif s_group and not r_group:
            stream_mode = "student_sharded"
            stream_group_size = table_group_size
            local_vocab = table.shape[0]
        else:
            stream_mode = "teacher_sharded"
            stream_group_size = ref_group_size
            local_vocab = ref_table.shape[0]
        features = reference.shape[-1]
        global_vocab = local_vocab * stream_group_size * vocab_group_size
        total_tokens = own_tokens * vocab_group_size
        local_tile = max(1, min(local_vocab, max(1, tile[1] // stream_group_size)))
        v_offset = jax.lax.axis_index(vocab_group) * local_vocab if vocab_group else jnp.int32(0)
        return cls(
            rows=rows, positions=positions, own_tokens=own_tokens, local_vocab=local_vocab,
            global_vocab=global_vocab, features=table.shape[1], t_features=features,
            total_tokens=total_tokens, token_tile=max(1, min(total_tokens, tile[0])),
            local_tile=local_tile, vocab_tile=local_tile * stream_group_size, v_offset=v_offset,
            vocab_group=vocab_group, vocab_group_size=vocab_group_size, table_axes=table_axes,
            ref_axes=ref_axes, stream_mode=stream_mode, stream_group_size=stream_group_size,
        )

    def flatten(self, values: jax.Array, trailing: tuple[int, ...] = ()) -> jax.Array:
        flat = jnp.swapaxes(values, 0, 1).reshape(self.own_tokens, *trailing)
        return jax.lax.all_gather(flat, self.vocab_group, axis=0, tiled=True) if self.vocab_group else flat

    def unflatten(self, flat: jax.Array, trailing: tuple[int, ...] = ()) -> jax.Array:
        if self.vocab_group:
            start = jax.lax.axis_index(self.vocab_group) * self.own_tokens
            flat = jax.lax.dynamic_slice_in_dim(flat, start, self.own_tokens, axis=0)
        return jnp.swapaxes(flat.reshape(self.positions, self.rows, *trailing), 0, 1)

    def slice_student(self, table, columns, local_start, local_w: int, s_gather):
        """Stream one student table + columns tile without gathering the full vocabulary."""
        from .chunked import _gather_axes, _gather_columns

        s_group, s_widths = self.table_axes
        if self.stream_mode == "teacher_sharded":
            shard = _slice_strided_table(table, self.stream_group_size, self.local_vocab,
                                         local_start, local_w)
            s_tile = _gather_axes(shard.astype(s_gather), ((), s_widths))
            s_cols = _slice_strided_columns(columns, self.stream_group_size, self.local_vocab,
                                            local_start, local_w)
            return s_tile, s_cols
        shard = jax.lax.dynamic_slice_in_dim(table, local_start, local_w, axis=0).astype(s_gather)
        return _gather_axes(shard, self.table_axes), _gather_columns(
            columns.sliced(local_start, local_w), s_group)

    def slice_teacher(self, ref_table, ref_columns, local_start, local_w: int, t_gather, t_op):
        """Stream one teacher table + columns tile aligned with `slice_student`."""
        from .chunked import _gather_axes, _gather_columns

        r_group, r_widths = self.ref_axes
        if self.stream_mode == "student_sharded":
            shard = _slice_strided_table(ref_table, self.stream_group_size, self.local_vocab,
                                         local_start, local_w)
            t_tile = _gather_axes(shard.astype(t_gather), ((), r_widths)).astype(t_op)
            t_cols = _slice_strided_columns(ref_columns, self.stream_group_size, self.local_vocab,
                                            local_start, local_w)
            return t_tile, t_cols
        shard = jax.lax.dynamic_slice_in_dim(ref_table, local_start, local_w, axis=0).astype(t_gather)
        return (_gather_axes(shard, self.ref_axes).astype(t_op),
                _gather_columns(ref_columns.sliced(local_start, local_w), r_group))

    def tile_coords(self, local_start, local_w: int, excluded):
        """Coordinate mapping `(first_col, map_labels, tile_excluded, to_global_col)` for a vocab tile."""
        if self.stream_group_size == 1:
            v_global = self.v_offset + local_start
            return v_global, None, excluded, lambda col: col + v_global
        local_vocab, global_vocab = self.local_vocab, self.global_vocab

        def map_labels(values: jax.Array) -> jax.Array:
            shard, offset = jnp.divmod(values, local_vocab)
            in_tile = ((values >= 0) & (values < global_vocab)
                       & (offset >= local_start) & (offset < local_start + local_w))
            return jnp.where(in_tile, shard * local_w + (offset - local_start), -1)

        tile_excluded = None if excluded is None else map_labels(excluded)
        return 0, map_labels, tile_excluded, lambda col: (col // local_w) * local_vocab + local_start + (
            col % local_w)


def _merge_distill_group(summary, vocab_group: tuple[str, ...], group_size: int, k_top: int,
                         work, kl_work, *, predict: bool, use_top20: bool, use_full_ent: bool):
    """Associatively combine per-vocab-shard distillation summaries across `vocab_group`. Global log-sum-exp
    shifts are detached (`stop_gradient`) because log-sum-exp is shift-invariant and JAX has no `pmax` JVP."""
    (s_tgt, s_pk, s_ms, s_rs, t_tgt, t_pk, t_ms, t_fin,
     st_pk, st_ms, tt_pk, tt_ms, kl_sum, s_sum, extra) = summary
    g_s_pk = jax.lax.pmax(jax.lax.stop_gradient(s_pk), vocab_group)
    g_s_ms = jax.lax.psum(rescaled(s_pk, s_ms, g_s_pk), vocab_group)
    g_s_rs = jax.lax.psum(rescaled(s_pk, s_rs, g_s_pk), vocab_group)
    g_s_tgt = jax.lax.psum(s_tgt, vocab_group)
    g_t_fin = jax.lax.pmin(t_fin.astype(jnp.int32), vocab_group).astype(bool)
    g_t_pk = jax.lax.pmax(jax.lax.stop_gradient(t_pk), vocab_group)
    g_t_ms = jax.lax.psum(rescaled(t_pk, t_ms, g_t_pk), vocab_group)
    g_t_tgt = jax.lax.psum(t_tgt, vocab_group)
    g_st_pk = jax.lax.pmax(jax.lax.stop_gradient(st_pk), vocab_group)
    g_tt_pk = jax.lax.pmax(jax.lax.stop_gradient(tt_pk), vocab_group)
    g_st_ms = jax.lax.psum(rescaled(st_pk, st_ms, g_st_pk), vocab_group)
    g_tt_ms = jax.lax.psum(rescaled(tt_pk, tt_ms, g_tt_pk), vocab_group)
    zero_k = jnp.zeros((), kl_work)
    dt = jnp.where((tt_ms > 0) & jnp.isfinite(tt_pk), tt_pk - g_tt_pk, zero_k)
    ds = jnp.where((st_ms > 0) & jnp.isfinite(st_pk), st_pk - g_st_pk, zero_k)
    g_kl = jax.lax.psum(
        jnp.where(tt_ms > 0, rescaled(tt_pk, kl_sum + (dt - ds) * tt_ms, g_tt_pk), zero_k),
        vocab_group)
    g_s_sum = jax.lax.psum(s_sum, vocab_group)
    extra_out = list(extra)
    slot = 0
    if predict:
        vals = jax.lax.all_gather(extra_out[0], vocab_group, axis=0)
        cols = jax.lax.all_gather(extra_out[1], vocab_group, axis=0)
        best_v, best_c = vals[0], cols[0]
        for shard in range(1, group_size):
            better = (vals[shard] > best_v) | ((vals[shard] == best_v) & (cols[shard] < best_c))
            best_v = jnp.where(better, vals[shard], best_v)
            best_c = jnp.where(better, cols[shard], best_c)
        extra_out[0], extra_out[1] = best_v, best_c
        slot = 2
    if use_top20:
        gathered_top = jax.lax.all_gather(extra_out[slot], vocab_group, axis=1)
        extra_out[slot] = jax.lax.top_k(gathered_top.reshape(s_pk.shape[0], -1), k_top)[0]
    elif use_full_ent:
        zero_w = jnp.zeros((), work)
        ed = jnp.where((s_ms > 0) & jnp.isfinite(s_pk), s_pk - g_s_pk, zero_w)
        extra_out[slot] = jax.lax.psum(
            jnp.where(s_ms > 0, rescaled(s_pk, extra_out[slot] + ed * s_ms, g_s_pk), zero_w),
            vocab_group)
    return (g_s_tgt, g_s_pk, g_s_ms, g_s_rs, g_t_tgt, g_t_pk, g_t_ms, g_t_fin,
            g_st_pk, g_st_ms, g_tt_pk, g_tt_ms, g_kl, g_s_sum, tuple(extra_out))


def _distill_update_tok_summary(
    prior, s_h, t_h, tile_labels, tau, s_mat, t_mat, first_col, tile_excluded, valid_col,
    to_global_col, cap, s_cols_tile, ref_cap, t_cols_tile, products: tuple,
    work, t_work, kl_work, k_top: int, *, predict: bool, use_top20: bool, use_full_ent: bool,
    unit_temp: bool, differentiable: bool,
):
    """Merge one `(token_tile, vocab_tile)` block into a token slice's running summary."""
    (s_tgt, s_pk, s_ms, s_rs, t_tgt, t_pk, t_ms, t_fin,
     st_pk, st_ms, tt_pk, tt_ms, kl_sum, s_sum, extra) = prior
    tau_used = jax.lax.stop_gradient(tau) if differentiable else tau
    tile_w = s_mat.shape[0]
    own, s_t, s_p, s_m_t, s_r_t, s_top = _distill_tile_terms(
        s_h, s_mat, tile_labels, first_col, cap, s_cols_tile, products[0], tile_excluded,
        work, predict=predict, differentiable=differentiable)
    theirs, t_t, t_p, t_m_t, _, _ = _distill_tile_terms(
        t_h, t_mat, tile_labels, first_col, ref_cap, t_cols_tile, products[1], tile_excluded,
        t_work, predict=False, differentiable=differentiable)
    tile_fin = _teacher_fin(theirs, valid_col)
    s_m_t = jnp.where(jnp.isfinite(s_p), s_m_t, jnp.zeros((), work))
    s_r_t = jnp.where(jnp.isfinite(s_p), s_r_t, jnp.zeros((), work))
    t_m_t = jnp.where(jnp.isfinite(t_p), t_m_t, jnp.zeros((), t_work))
    t_p_safe = jnp.where(tile_fin, t_p, jnp.zeros((), t_work))
    t_m_safe = jnp.where(tile_fin, t_m_t, jnp.asarray(tile_w, t_work))
    t_t_safe = jnp.where(tile_fin, t_t, jnp.zeros((), t_work))
    ns_pk = jnp.maximum(s_pk, s_p)
    ns_ms = rescaled(s_pk, s_ms, ns_pk) + rescaled(s_p, s_m_t, ns_pk)
    ns_rs = rescaled(s_pk, s_rs, ns_pk) + rescaled(s_p, s_r_t, ns_pk)
    nt_pk = jnp.maximum(t_pk, t_p_safe)
    nt_ms = rescaled(t_pk, t_ms, nt_pk) + rescaled(t_p_safe, t_m_safe, nt_pk)
    kl_next = _distill_merge_kl(st_pk, st_ms, tt_pk, tt_ms, kl_sum, s_sum, own, theirs, tile_fin, s_p, s_m_t,
                                t_p_safe, t_m_safe, tau_used, kl_work, valid_col, unit_temp=unit_temp)
    extra_out, extra_slot = list(extra), 0
    if predict:
        assert s_top is not None
        top_col = to_global_col(s_top[1])
        better = (s_top[0] > extra_out[0]) | ((s_top[0] == extra_out[0]) & (top_col < extra_out[1]))
        extra_out[0] = jnp.where(better, s_top[0], extra_out[0])
        extra_out[1] = jnp.where(better, top_col, extra_out[1])
        extra_slot = 2
    if use_top20:
        tile_top, _ = jax.lax.top_k(own, min(k_top, tile_w))
        extra_out[extra_slot] = jax.lax.top_k(
            jnp.concatenate([extra_out[extra_slot], tile_top.astype(work)], axis=-1), k_top)[0]
    elif use_full_ent:
        wide = own.astype(work)
        s_p_ref = jnp.where(jnp.isfinite(s_p), s_p, jnp.zeros((), work))
        s_diff = jnp.where(jnp.isneginf(wide), jnp.zeros((), work), wide - s_p_ref[:, None])
        ent_t = jnp.sum(jnp.exp(wide - s_p_ref[:, None]) * s_diff, axis=-1)
        e_d1 = jnp.where((s_ms > 0) & jnp.isfinite(s_pk), s_pk - ns_pk, jnp.zeros((), work))
        e_d2 = jnp.where((s_m_t > 0) & jnp.isfinite(s_p), s_p - ns_pk, jnp.zeros((), work))
        extra_out[extra_slot] = (
            jnp.where(s_ms > 0, rescaled(s_pk, extra_out[extra_slot] + e_d1 * s_ms, ns_pk), 0.0)
            + jnp.where(s_m_t > 0, rescaled(s_p, ent_t + e_d2 * s_m_t, ns_pk), 0.0))
    return (s_tgt + s_t, ns_pk, ns_ms, ns_rs, t_tgt + t_t_safe, nt_pk, nt_ms, t_fin & tile_fin,
            *kl_next, tuple(extra_out))


def _finalize_distill_summary(summary, ran_mask, k_flat, excluded, global_vocab: int, label_dtype,
                              k_top: int, work, t_work, kl_work, *, predict: bool, gate: TokenGate,
                              unit_temp: bool):
    """Convert finished per-token distillation summaries into `(outs, norms)`, zeroing skipped slices."""
    (s_tgt, s_pk, s_ms, s_rs, t_tgt, t_pk, t_ms, t_fin,
     st_pk, st_ms, tt_pk, tt_ms, kl_sum, s_sum, extra) = summary
    z_w, o_w = jnp.zeros((), work), jnp.ones((), work)
    z_t, o_t = jnp.zeros((), t_work), jnp.ones((), t_work)
    z_k, o_k = jnp.zeros((), kl_work), jnp.ones((), kl_work)
    s_pk_s, s_ms_s = jnp.where(ran_mask, s_pk, z_w), jnp.where(ran_mask, s_ms, o_w)
    s_rs_s, s_tgt_s = jnp.where(ran_mask, s_rs, z_w), jnp.where(ran_mask, s_tgt, z_w)
    t_pk_s, t_ms_s = jnp.where(ran_mask, t_pk, z_t), jnp.where(ran_mask, t_ms, o_t)
    t_tgt_s = jnp.where(ran_mask, t_tgt, z_t)
    st_pk_s, st_ms_s = jnp.where(ran_mask, st_pk, z_k), jnp.where(ran_mask, st_ms, o_k)
    tt_pk_s, tt_ms_s = jnp.where(ran_mask, tt_pk, z_k), jnp.where(ran_mask, tt_ms, o_k)
    kl_sum_s, s_sum_s = jnp.where(ran_mask, kl_sum, z_k), jnp.where(ran_mask, s_sum, z_k)
    log_z = jnp.where(ran_mask, s_pk_s + jnp.log(s_ms_s), z_w)
    losses = jnp.where(ran_mask, target_loss(s_pk_s, s_ms_s, s_tgt_s), z_w)
    taught_raw = jax.lax.stop_gradient(target_loss(t_pk_s, t_ms_s, t_tgt_s))
    finite = jnp.where(ran_mask, k_flat & t_fin & jnp.isfinite(taught_raw), k_flat)
    taught = jnp.where(ran_mask & finite, taught_raw, z_t)
    kept_vocab = (jnp.asarray(global_vocab, kl_work) if excluded is None else
                  jnp.where((excluded >= 0) & (excluded < global_vocab),
                            global_vocab - 1, global_vocab).astype(kl_work))
    kl_fin = jnp.log(st_ms_s) - jnp.log(tt_ms_s) + kl_sum_s / tt_ms_s
    kl_unif = -jnp.log(kept_vocab) + (st_pk_s + jnp.log(st_ms_s)) - s_sum_s / kept_vocab
    divergence = jnp.where(ran_mask, jnp.where(finite, kl_fin, kl_unif), z_k)
    top = jnp.where(ran_mask, extra[1].astype(label_dtype), jnp.zeros((), label_dtype)) if predict else (
        jnp.zeros(ran_mask.shape, label_dtype))
    if gate == "none":
        outs = (losses, top, log_z, taught, divergence, finite)
    else:
        raw_gate = _distill_gate(gate, s_tgt_s, s_pk_s, s_ms_s, extra, 2 if predict else 0, k_top, work)
        outs = (losses, top, log_z, taught, divergence, jnp.where(ran_mask, raw_gate, z_w), finite)
    norms = ((s_pk_s, s_ms_s, s_rs_s, tt_pk_s, tt_ms_s, finite) if unit_temp
             else (s_pk_s, s_ms_s, s_rs_s, st_pk_s, st_ms_s, tt_pk_s, tt_ms_s, finite))
    return outs, norms


def _normalize_ref_sharding(table_axes, ref_axes, ref_group_size: int, ref_table, ref_columns):
    """Reduce mismatched non-empty `(s_group, r_group)` to replicated teacher so student still streams."""
    from .chunked import _gather_axes, _gather_columns

    s_group, _ = table_axes
    r_group, r_widths = ref_axes
    if s_group and r_group and s_group != r_group:
        return (((), r_widths), 1, _gather_axes(ref_table, (r_group, ())),
                _gather_columns(ref_columns, r_group))
    return ref_axes, ref_group_size, ref_table, ref_columns


def _distill_run(tile: tuple[int, int], products: tuple, ref_cap, predict: bool, gate: TokenGate,
                 unit_temp: bool, table_axes: tuple[tuple[str, ...], tuple[str, ...]],
                 ref_axes: tuple[tuple[str, ...], tuple[str, ...]], vocab_group: tuple[str, ...],
                 vocab_group_size: int, table_group_size: int, ref_group_size: int,
                 hidden, table, targets, weights, kept, temperatures, reference, excluded, cap,
                 columns, ref_table, ref_columns, *, differentiable: bool):
    """Shared outer-vocab / inner-token distillation runner streaming shard-aligned table collectives."""
    from .chunked import _operand_dtype, _over_tiles

    ref_axes, ref_group_size, ref_table, ref_columns = _normalize_ref_sharding(
        table_axes, ref_axes, ref_group_size, ref_table, ref_columns)
    work, t_work = at_least_fp32(hidden.dtype), at_least_fp32(reference.dtype)
    kl_work = jnp.promote_types(work, temperatures.dtype)
    s_op, t_op = _operand_dtype(products[0], work), _operand_dtype(products[1], t_work)
    s_gather = s_op if narrower(jnp.dtype(s_op), table.dtype) else table.dtype
    t_gather = t_op if narrower(jnp.dtype(t_op), ref_table.dtype) else ref_table.dtype
    layout = _DistillLayout.of(targets, table, reference, ref_table, tile, table_axes, ref_axes,
                               vocab_group, vocab_group_size, table_group_size, ref_group_size)
    h_flat = layout.flatten(hidden, (hidden.shape[-1],))
    r_flat = layout.flatten(reference, (reference.shape[-1],))
    t_flat, w_flat, k_flat, tau_flat = (layout.flatten(arr) for arr in (targets, weights, kept, temperatures))
    total_tokens, token_tile = layout.total_tokens, layout.token_tile
    k_top = min(20, layout.global_vocab)
    use_top20, use_full_ent = gate == "entropy_top20" and k_top > 1, gate == "entropy_full" and k_top > 1
    extra_init: list[jax.Array] = []
    if predict:
        extra_init.extend([jnp.full((total_tokens,), -jnp.inf, work), jnp.zeros((total_tokens,), jnp.int32)])
    if use_top20:
        extra_init.append(jnp.full((total_tokens, k_top), -jnp.inf, work))
    elif use_full_ent:
        extra_init.append(jnp.zeros((total_tokens,), work))
    summary_init = (jnp.zeros((total_tokens,), work), jnp.full((total_tokens,), -jnp.inf, work),
                    jnp.zeros((total_tokens,), work), jnp.zeros((total_tokens,), work),
                    jnp.zeros((total_tokens,), t_work), jnp.full((total_tokens,), -jnp.inf, t_work),
                    jnp.zeros((total_tokens,), t_work), jnp.ones((total_tokens,), bool),
                    jnp.full((total_tokens,), -jnp.inf, kl_work), jnp.zeros((total_tokens,), kl_work),
                    jnp.full((total_tokens,), -jnp.inf, kl_work), jnp.zeros((total_tokens,), kl_work),
                    jnp.zeros((total_tokens,), kl_work), jnp.zeros((total_tokens,), kl_work),
                    tuple(extra_init))
    ran_init = jnp.zeros((total_tokens,), bool)

    def vocab_step(local_start, carried, local_w):
        s_mat, s_cols_tile = layout.slice_student(table, columns, local_start, local_w, s_gather)
        s_mat = s_mat.astype(s_op)
        t_mat, t_cols_tile = layout.slice_teacher(
            ref_table, ref_columns, local_start, local_w, t_gather, t_op)
        first_col, map_labels, tile_excluded, to_global_col = layout.tile_coords(
            local_start, local_w, excluded)
        valid_col = (None if tile_excluded is None else
                     jnp.arange(s_mat.shape[0], dtype=jnp.int32) + first_col != tile_excluded)

        def tok_step(t_start, state, t_size):
            weighed = jnp.any(jax.lax.dynamic_slice_in_dim(w_flat, t_start, t_size, axis=0) != 0)

            def active(cur):
                summary, ran = cur
                s_h = jax.lax.dynamic_slice_in_dim(h_flat, t_start, t_size, axis=0).astype(s_op)
                t_h = jax.lax.dynamic_slice_in_dim(r_flat, t_start, t_size, axis=0).astype(t_op)
                raw_labels = jax.lax.dynamic_slice_in_dim(t_flat, t_start, t_size, axis=0)
                tile_labels = raw_labels if map_labels is None else map_labels(raw_labels)
                tau = jax.lax.dynamic_slice_in_dim(tau_flat, t_start, t_size, axis=0)
                prior = jax.tree.map(lambda a: jax.lax.dynamic_slice_in_dim(a, t_start, t_size, axis=0),
                                     summary)
                updated = _distill_update_tok_summary(
                    prior, s_h, t_h, tile_labels, tau, s_mat, t_mat, first_col, tile_excluded, valid_col,
                    to_global_col, cap, s_cols_tile, ref_cap, t_cols_tile, products, work, t_work, kl_work,
                    k_top, predict=predict, use_top20=use_top20, use_full_ent=use_full_ent,
                    unit_temp=unit_temp, differentiable=differentiable)
                next_summary = jax.tree.map(
                    lambda acc, piece: jax.lax.dynamic_update_slice_in_dim(acc, piece, t_start, axis=0),
                    summary, updated)
                next_ran = jax.lax.dynamic_update_slice_in_dim(
                    ran, jnp.ones((t_size,), bool), t_start, axis=0)
                return next_summary, next_ran

            return jax.lax.cond(weighed, active, lambda cur: cur, state)

        return _over_tiles(carried, total_tokens, token_tile, tok_step)

    with jax.named_scope("distill_tiled"):
        done_summary, ran_mask = _over_tiles((summary_init, ran_init), layout.local_vocab,
                                             layout.local_tile, vocab_step)
        if layout.vocab_group:
            done_summary = _merge_distill_group(
                done_summary, layout.vocab_group, layout.vocab_group_size, k_top, work, kl_work,
                predict=predict, use_top20=use_top20, use_full_ent=use_full_ent)
        outs, norms = _finalize_distill_summary(
            done_summary, ran_mask, k_flat, excluded, layout.global_vocab, targets.dtype, k_top,
            work, t_work, kl_work, predict=predict, gate=gate, unit_temp=unit_temp)
    return tuple(layout.unflatten(v) for v in outs), tuple(layout.unflatten(v) for v in norms)


def _distill_meaning(tile: tuple[int, int], products: tuple, ref_cap, predict: bool, gate: TokenGate,
                     unit_temp: bool, table_axes: tuple[tuple[str, ...], tuple[str, ...]],
                     ref_axes: tuple[tuple[str, ...], tuple[str, ...]], vocab_group: tuple[str, ...],
                     vocab_group_size: int, table_group_size: int, ref_group_size: int, *args):
    """Vocab-tiled, token-bounded differentiable meaning matching `_distill_fwd` and `_distill_bwd`."""
    return _distill_run(tile, products, ref_cap, predict, gate, unit_temp, table_axes, ref_axes,
                        vocab_group, vocab_group_size, table_group_size, ref_group_size, *args,
                        differentiable=True)[0]


def _distill_fwd(tile: tuple[int, int], products: tuple, ref_cap, predict: bool, gate: TokenGate,
                 unit_temp: bool, table_axes: tuple[tuple[str, ...], tuple[str, ...]],
                 ref_axes: tuple[tuple[str, ...], tuple[str, ...]], vocab_group: tuple[str, ...],
                 vocab_group_size: int, table_group_size: int, ref_group_size: int, *args):
    """Vocab-tiled distillation forward saving compact per-token normalizers for `_distill_bwd`."""
    return _distill_run(tile, products, ref_cap, predict, gate, unit_temp, table_axes, ref_axes,
                        vocab_group, vocab_group_size, table_group_size, ref_group_size, *args,
                        differentiable=False)


def _distill_kl_cotangent(own, t_h, t_mat, t_cols_tile, t_prec, ref_cap, first_col, tile_excluded,
                          global_excluded, global_vocab: int, sp, sm, stp, stm, tp, tm, fin, dd, tau,
                          t_work, kl_work, *, unit_temp: bool):
    """Per-tile forward KL cotangent `(d_div / tau) * (p_s - q_t)` in `kl_work`."""
    from .chunked import _tile_logits, _without

    raw_t = _tile_logits(t_h, t_mat, t_prec)
    theirs = _without(capped_logits(t_cols_tile.logits(raw_t), ref_cap), first_col, tile_excluded)
    t_clean = jnp.where(jnp.isfinite(theirs), theirs, jnp.zeros((), t_work))
    t_safe = _without(t_clean, first_col, tile_excluded)
    if unit_temp:
        p_s = jnp.exp(own.astype(kl_work) - sp.astype(kl_work)[:, None]) / sm.astype(kl_work)[:, None]
        q_fin = jnp.exp(t_safe.astype(kl_work) - tp[:, None]) / tm[:, None]
        scale_div = dd
    else:
        p_s = jnp.exp(own.astype(kl_work) / tau[:, None] - stp[:, None]) / stm[:, None]
        q_fin = jnp.exp(t_safe.astype(kl_work) / tau[:, None] - tp[:, None]) / tm[:, None]
        scale_div = dd / tau
    kept_vocab = (jnp.asarray(global_vocab, kl_work) if global_excluded is None else
                  jnp.where((global_excluded >= 0) & (global_excluded < global_vocab),
                            global_vocab - 1, global_vocab).astype(kl_work))
    q_t = jnp.where(fin[:, None], q_fin, jnp.asarray(1.0, kl_work) / kept_vocab)
    return _without(scale_div[:, None] * (p_s - q_t), first_col, tile_excluded, value=0.0)


@dataclasses.dataclass(frozen=True)
class _ForwardKL(FieldHook):
    """A student tile's logits' forward-KL cotangent at each element, `d_div / tau * (p_s - q_t)`, formed
    beside its cross entropy's in its product's epilogue (`linear_ce.head_tile_gradients`' `beside`):
    `logits` the student's as its bf16 product rounds them, the teacher's tile as its own product rounded it
    (bf16), its non-finite logits read as 0 (`x * 0 == 0`, which a template's element program reads), a row
    whose teacher tile held one reading the uniform `inv_vocab`; each row's peaks and masses the statistics
    the forward kept, the student's tempered ones and tau beside them where `tempered`."""

    inv_vocab: float
    tempered: bool

    def __call__(self, logits, theirs, s_peaks, s_masses, t_peaks, t_masses, finites, d_div,
                 *tempered) -> jax.Array:
        teacher = theirs.astype(jnp.float32)
        teacher = jnp.where(teacher * 0.0 == 0.0, teacher, 0.0)
        if self.tempered:
            st_peaks, st_masses, tau = tempered
            own = jnp.exp(logits / tau[:, None] - st_peaks[:, None]) / st_masses[:, None]
            their = jnp.exp(teacher / tau[:, None] - t_peaks[:, None]) / t_masses[:, None]
            scale = d_div / tau
        else:
            own = jnp.exp(logits - s_peaks[:, None]) / s_masses[:, None]
            their = jnp.exp(teacher - t_peaks[:, None]) / t_masses[:, None]
            scale = d_div
        return scale[:, None] * (own - jnp.where(finites[:, None] > 0.5, their, self.inv_vocab))


def _distill_bwd_vocab_tile(
    local_start, gradients, local_w: int, *, layout: _DistillLayout, table, ref_table,
    columns, ref_columns, table_dtype, table_live: bool, h_flat, w_flat, t_flat, r_flat, tau_flat,
    s_peaks, s_masses, s_rests, st_peaks, st_masses, tt_peaks, tt_masses, finites,
    d_loss, d_part, d_div, has_div: bool, cap, ref_cap, excluded,
    s_prec, t_prec, s_gather, t_gather, s_op, t_op, work, t_work, kl_work, unit_temp: bool, fused: bool,
):
    from .chunked import _accumulate_vocab_tile_bwd, _scatter_axes, _tile_logits

    s_tile, s_cols_tile = layout.slice_student(table, columns, local_start, local_w, s_gather)
    first_col, map_labels, tile_excluded, _ = layout.tile_coords(local_start, local_w, excluded)
    t_mat, t_cols_tile = (layout.slice_teacher(ref_table, ref_columns, local_start, local_w, t_gather, t_op)
                          if has_div else (None, None))
    s_group, s_widths = layout.table_axes

    def kl_cot(t_start, t_size, own, sp, sm):
        assert t_mat is not None and t_cols_tile is not None

        def sl(series):
            return jax.lax.dynamic_slice_in_dim(series, t_start, t_size, axis=0)

        t_h = sl(r_flat).astype(t_op)
        own_masked = own if tile_excluded is None else _mask_excluded(own, first_col, tile_excluded)
        return _distill_kl_cotangent(
            own_masked, t_h, t_mat, t_cols_tile, t_prec, ref_cap, first_col, tile_excluded, excluded,
            layout.global_vocab, sp, sm, sl(st_peaks), sl(st_masses), sl(tt_peaks), sl(tt_masses),
            sl(finites), sl(d_div), sl(tau_flat), t_work, kl_work, unit_temp=unit_temp,
        ).astype(work)

    def kl_beside(t_start, t_size) -> hooks.Hook:
        # The fused head's KL beside its cross entropy (`_ForwardKL`): the teacher's tile its bf16 product's,
        # as the forward's terms read it, each row's statistics an f32 row side.
        assert t_mat is not None

        def row(series) -> hooks.Side:
            taken = jax.lax.dynamic_slice_in_dim(series, t_start, t_size, axis=0)
            return hooks.Side(taken.astype(jnp.float32), ("rows",))

        t_h = jax.lax.dynamic_slice_in_dim(r_flat, t_start, t_size).astype(t_op)
        theirs = _tile_logits(t_h, t_mat.astype(t_op), t_prec).astype(jnp.bfloat16)
        tempered = () if unit_temp else (row(st_peaks), row(st_masses), row(tau_flat))
        return hooks.Hook(_ForwardKL(1.0 / layout.global_vocab, not unit_temp), (
            hooks.Side(theirs, ("rows", "columns")), row(s_peaks), row(s_masses), row(tt_peaks),
            row(tt_masses), row(finites), row(d_div), *tempered))

    write_table: Callable | None = None
    write_columns: Callable | None = None
    if layout.stream_mode == "teacher_sharded":
        scatter_table = (lambda part: _scatter_axes(part, ((), s_widths))) if s_widths else None
        scatter_columns = None
        groups = layout.stream_group_size

        def _write_table(whole, part, start):
            return jax.lax.dynamic_update_slice_in_dim(
                whole, part.reshape(groups, local_w, table.shape[1]), start, axis=1)

        def _write_columns(whole, part, start):
            return jax.tree.map(
                lambda acc, p: jax.lax.dynamic_update_slice_in_dim(
                    acc, p.reshape(groups, local_w), start, axis=1),
                whole, part)

        write_table, write_columns = _write_table, _write_columns
    else:
        scatter_table = ((lambda part: _scatter_axes(part, layout.table_axes))
                         if (s_group or s_widths) else None)
        scatter_columns = (
            (lambda cols: jax.tree.map(
                lambda p: jax.lax.psum_scatter(p, s_group, scatter_dimension=0, tiled=True), cols))
            if s_group else None)

    return _accumulate_vocab_tile_bwd(
        local_start, gradients, stored=s_tile, stored_dtype=table_dtype, table_live=table_live,
        flat=h_flat, labels=t_flat, peaks=s_peaks, masses=s_masses, rests=s_rests,
        d_loss=d_loss, d_partition=d_part, columns_tile=s_cols_tile, columns_template=columns,
        softcap=cap, precision=s_prec, temperature=1.0, excluded=tile_excluded, work=work, operands=s_op,
        count=layout.total_tokens, token_tile=layout.token_tile, first_col=first_col,
        weights=w_flat, map_labels=map_labels, fused=fused,
        extra_cotangent=kl_cot if has_div and not fused else None,
        beside=kl_beside if has_div and fused else None,
        scatter_table=scatter_table, scatter_columns=scatter_columns,
        write_table=write_table, write_columns=write_columns)


def _mask_excluded(logits, first_col, tile_excluded):
    from .chunked import _without

    return _without(logits, first_col, tile_excluded)


def _distill_bwd(tile: tuple[int, int], products: tuple, ref_cap, predict: bool, gate: TokenGate,
                 unit_temp: bool, table_axes: tuple[tuple[str, ...], tuple[str, ...]],
                 ref_axes: tuple[tuple[str, ...], tuple[str, ...]], vocab_group: tuple[str, ...],
                 vocab_group_size: int, table_group_size: int, ref_group_size: int,
                 saved, operands, cotangents, live):
    """Vocab-tiled, token-bounded distillation backward streaming shard-aligned table collectives into the
    local shard through `chunked._accumulate_vocab_tile_bwd`."""
    from .chunked import (
        BF16,
        _fused_gradients,
        _head_form,
        _live,
        _operand_dtype,
        _over_tiles,
        _token_sum,
        running_sum,
        running_total,
    )

    del predict, gate
    (hidden, table, targets, weights, _kept, temperatures, reference, excluded, cap,
     columns, ref_table, ref_columns) = operands
    ref_axes, ref_group_size, ref_table, ref_columns = _normalize_ref_sharding(
        table_axes, ref_axes, ref_group_size, ref_table, ref_columns)
    work, t_work = at_least_fp32(hidden.dtype), at_least_fp32(reference.dtype)
    kl_work = jnp.promote_types(work, temperatures.dtype)
    s_prec, t_prec = products
    s_op, t_op = _operand_dtype(s_prec, work), _operand_dtype(t_prec, t_work)
    s_gather = s_op if narrower(jnp.dtype(s_op), table.dtype) else table.dtype
    t_gather = t_op if narrower(jnp.dtype(t_op), ref_table.dtype) else ref_table.dtype
    layout = _DistillLayout.of(targets, table, reference, ref_table, tile, table_axes, ref_axes,
                               vocab_group, vocab_group_size, table_group_size, ref_group_size)
    d_loss_c, _, d_part_c, _, d_div_c, *_ = cotangents
    has_div, table_live = d_div_c is not None, 1 in live
    zero_r = jnp.zeros((layout.rows, layout.positions), work)
    d_loss = layout.flatten(zero_r if d_loss_c is None else d_loss_c)
    d_part = layout.flatten(zero_r if d_part_c is None else d_part_c)
    d_div = layout.flatten(jnp.zeros((layout.rows, layout.positions), kl_work) if not has_div else d_div_c)
    if unit_temp:
        s_peaks, s_masses, s_rests, tt_peaks, tt_masses, finites = (layout.flatten(v) for v in saved)
        st_peaks, st_masses = s_peaks, s_masses
    else:
        (s_peaks, s_masses, s_rests, st_peaks, st_masses, tt_peaks, tt_masses,
         finites) = (layout.flatten(v) for v in saved)
    h_flat = layout.flatten(hidden, (hidden.shape[-1],))
    r_flat = layout.flatten(reference, (reference.shape[-1],))
    t_flat, w_flat, tau_flat = (layout.flatten(arr) for arr in (targets, weights, temperatures))
    # A plain bf16 student head (`chunked._fused_gradients`): its gradients through the template's products,
    # no fp32 logits or cotangent of a tile held. Where the KL is pulled back, its cotangent is formed beside
    # the cross entropy's in the same epilogue in f32 (`_ForwardKL`), which takes a plain bf16 teacher head
    # (no cap or column terms) and a KL whose arithmetic is f32: a wider temperature's (`kl_work`) keeps its
    # own width off the template.
    # A vocabulary shard's tiles read the rows' whole terms the forward merged, so its share is no term of
    # the student's form (row 20138).
    fused = (_fused_gradients(h_flat, table, t_flat, s_op, excluded, cap, columns, s_prec, 1.0, picked=False)
             and (not has_div or (t_prec is BF16
                                  and not _head_form(None, ref_cap, 1.0, ref_columns).beyond(bias_taken=False)
                                  and jnp.dtype(kl_work) == jnp.float32)))
    vocabulary = functools.partial(
        _distill_bwd_vocab_tile, layout=layout, table=table, ref_table=ref_table, columns=columns,
        ref_columns=ref_columns, table_dtype=table.dtype, table_live=table_live, h_flat=h_flat,
        w_flat=w_flat, t_flat=t_flat, r_flat=r_flat, tau_flat=tau_flat, s_peaks=s_peaks,
        s_masses=s_masses, s_rests=s_rests, st_peaks=st_peaks, st_masses=st_masses,
        tt_peaks=tt_peaks, tt_masses=tt_masses, finites=finites, d_loss=d_loss, d_part=d_part,
        d_div=d_div, has_div=has_div, cap=cap, ref_cap=ref_cap, excluded=excluded, s_prec=s_prec,
        t_prec=t_prec, s_gather=s_gather, t_gather=t_gather, s_op=s_op, t_op=t_op, work=work,
        t_work=t_work, kl_work=kl_work, unit_temp=unit_temp, fused=fused)
    if layout.stream_mode == "teacher_sharded":
        d_table_shape = (layout.stream_group_size, layout.local_vocab, table.shape[1])
        d_cols_init = jax.tree.map(
            lambda terms: jnp.zeros((layout.stream_group_size, layout.local_vocab), work), columns)
    else:
        d_table_shape = table.shape
        d_cols_init = jax.tree.map(lambda terms: jnp.zeros(terms.shape, work), columns)

    with jax.named_scope("distill_tiled"):
        d_states, d_table, d_cap, d_columns = _over_tiles(
            (tuple(_token_sum((layout.total_tokens, hidden.shape[-1]), work,
                              layout.local_vocab, layout.local_tile)),
             jnp.zeros(d_table_shape, table.dtype) if table_live else None,
             None if cap is None else running_sum(jnp.shape(cap), work),
             d_cols_init),
            layout.local_vocab, layout.local_tile, vocabulary)
    d_table_out = (zero_from_primal(table) if d_table is None else d_table.reshape(table.shape))
    d_columns = jax.tree.map(lambda g, t: g.reshape(t.shape).astype(t.dtype), d_columns, columns)
    d_states = running_total(d_states)
    if vocab_group:
        d_states = jax.lax.psum_scatter(d_states, vocab_group, scatter_dimension=0, tiled=True)
    d_states = jnp.swapaxes(d_states.reshape(layout.positions, layout.rows, hidden.shape[-1]), 0, 1)
    # `cap` is a replicated `P()` operand of enclosing `manual_map`, whose unchecked transpose already psums
    # per-shard `d_cap` across `vocab_group`; return the local shard's contribution directly.
    d_cap = None if d_cap is None else running_total(d_cap).astype(jnp.asarray(cap).dtype)
    if table_live:
        d_states, (d_table_out, d_cap, d_columns) = with_gradients_formed(
            d_states.astype(hidden.dtype), (d_table_out, d_cap, d_columns))
    else:
        d_states, (d_cap, d_columns) = with_gradients_formed(
            d_states.astype(hidden.dtype), (d_cap, d_columns))
    zeros_ref_cols = jax.tree.map(zero_from_primal, ref_columns)
    return _live((d_states, d_table_out, zero_from_primal(targets), zero_from_primal(weights),
                  zero_from_primal(_kept), zero_from_primal(temperatures), zero_from_primal(reference),
                  zero_from_primal(excluded), d_cap, d_columns, zero_from_primal(ref_table),
                  zeros_ref_cols), live)


def _tiled_distillation(hidden, table, targets, weights, kept, temperatures, reference, excluded, cap,
                        columns, ref_table, ref_columns, *, tile: tuple[int, int],
                        products: tuple, ref_cap, predict: bool, gate: TokenGate, unit_temp: bool,
                        table_axes: tuple[tuple[str, ...], tuple[str, ...]] = ((), ()),
                        ref_axes: tuple[tuple[str, ...], tuple[str, ...]] = ((), ()),
                        vocab_group: tuple[str, ...] = (), vocab_group_size: int = 1,
                        table_group_size: int = 1, ref_group_size: int = 1):
    """Vocab-tiled distillation bound behind `derivatives.bind` (`_distill_fwd` / `_distill_bwd`)."""
    statics = (tile, products, ref_cap, predict, gate, unit_temp, table_axes, ref_axes,
               vocab_group, vocab_group_size, table_group_size, ref_group_size)
    meaning = functools.partial(_distill_meaning, *statics)
    forward = functools.partial(_distill_fwd, *statics)
    pulled = functools.partial(_distill_bwd, *statics)

    def impl(*args):
        return forward(*args)[0]

    return bind(Statement("test_the_lm_heads_hold_every_order_of_their_gradient", meaning=meaning),
                Realization(impl, launch=True, primal=impl, forward=forward, pulled=pulled,
                            zero_cotangents=True))(
        hidden, table, targets, weights, kept, temperatures, reference, excluded, cap,
        columns, ref_table, ref_columns)
