"""Explicit-sharded selected-vocabulary scoring for support and score-centering losses.

Scores a sparse subset of vocabulary columns (`support_log_probs`, `support_sums`) against an Explicitly
sharded output table without gathering the full vocabulary whenever ring `ppermute` traffic over overlapping
row/table axes beats one outer `all-gather`, while keeping primal ring/gather traffic narrow and accumulating
`d_states`, `d_table`, `d_scale`, and `d_bias` in `wide` across all hops, shards, and enclosing support scan
blocks before one final cast at the original operands (row 17804).
"""

from __future__ import annotations

import functools
import math
from collections.abc import Callable

import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P

from dew.mesh import mesh_axes, spec_axes
from dew.nn.precision import (
    at_least_fp32,
    bf16_einsum,
    bf16_logits,
    capped_logits,
    exact_float32,
    float32_einsum,
    head_product,
    rounds_to_bf16,
    scaled_logits,
)
from dew.nn.protocols import OutputTable
from dew.nn.sharding import explicit_placement, mapped_part, spec_partitions, with_partitions


def drop_explicit_axes(array: jax.Array | None, drop: frozenset[str], axis: int = 0) -> jax.Array | None:
    """Gather Explicit mesh axes `drop` off `array`'s `axis`, returning `array` when already unsplit."""
    if array is None or not drop:
        return array
    placed = explicit_placement(jax.typeof(array))
    if placed is None:
        return array
    parts = list(spec_partitions(placed.spec, array.ndim))
    target = axis if axis >= 0 else array.ndim + axis
    kept = tuple(a for a in mesh_axes(parts[target]) if a not in drop)
    new_part = None if not kept else (kept[0] if len(kept) == 1 else kept)
    if new_part == parts[target]:
        return array
    parts[target] = new_part
    return jax.sharding.reshard(array, jax.sharding.NamedSharding(placed.mesh, with_partitions(placed.spec,
                                                                                              tuple(parts))))


def wide_zeros_like(array: jax.Array, wide: jnp.dtype) -> jax.Array:
    """Zero array with `array`'s shape and Explicit sharding (if any), in `wide` dtype."""
    placed = explicit_placement(jax.typeof(array))
    return (jnp.zeros(array.shape, wide) if placed is None
            else jax.lax.broadcast_in_dim(jnp.zeros((), wide), array.shape, (), out_sharding=placed))


def drop_pull(grad_w: jax.Array, orig: jax.Array, drop_v: frozenset[str],
              drop_e: frozenset[str] = frozenset()) -> jax.Array:
    """Reduce a wide cotangent across Explicit axes dropped by `drop_explicit_axes` before casting."""
    if not drop_v and not drop_e:
        return grad_w
    proto = wide_zeros_like(orig, grad_w.dtype)
    _, pull = jax.vjp(
        lambda t: drop_explicit_axes(drop_explicit_axes(t, drop_e, axis=1), drop_v, axis=0), proto)
    return pull(grad_w)[0]


def pack_axes(axes: tuple[str, ...]) -> str | tuple[str, ...] | None:
    return None if not axes else (axes[0] if len(axes) == 1 else axes)


def _ring_visit(axes: tuple[str, ...], mesh: jax.sharding.AbstractMesh | jax.sharding.Mesh,
                visit: Callable, moving, stationary):
    """Visit every shard across `axes` via recursive ring `ppermute`, rotating `moving` while `stationary`
    stays on each device and returning `moving` to its origin shard after a full cycle."""
    if not axes:
        return visit(moving, stationary)
    axis, rest = axes[0], axes[1:]
    size = mesh.shape[axis]
    if size == 1:
        return _ring_visit(rest, mesh, visit, moving, stationary)
    perm = [(i, (i + 1) % size) for i in range(size)]

    def step(_step_i, carry):
        mov, stat = carry
        mov, stat = _ring_visit(rest, mesh, visit, mov, stat)
        return jax.tree.map(lambda x: jax.lax.ppermute(x, axis, perm), mov), stat

    return jax.lax.fori_loop(0, size, step, (moving, stationary))


def _aligned_leading(
    s_parts: tuple, c_parts: tuple, lead: int, explicit: set[str],
) -> tuple[tuple, tuple]:
    """Compute a valid shared Explicit placement for `lead` leading dimensions of `states` and `chosen`,
    reserving non-shared trailing `states` axes and tracking used mesh axes across the entire spec so no
    mesh axis is ever assigned twice (row 17804)."""
    used: set[str] = {a for part in s_parts[lead:] for a in mesh_axes(part)}
    s_lead_axes = [mesh_axes(s_parts[i]) for i in range(lead)]
    s_reserved = used | {a for axes in s_lead_axes for a in axes}
    aligned_list: list[str | tuple[str, ...] | None] = []
    for i in range(lead):
        if any(a in explicit for a in s_lead_axes[i]):
            picked = tuple(a for a in s_lead_axes[i] if a not in used)
        else:
            c_exp = tuple(a for a in mesh_axes(c_parts[i])
                          if a in explicit and a not in s_reserved and a not in used)
            picked = c_exp if c_exp else tuple(a for a in s_lead_axes[i] if a not in used)
        used.update(picked)
        aligned_list.append(pack_axes(picked))
    aligned = tuple(aligned_list)
    reserved_tail = ({a for part in aligned for a in mesh_axes(part)}
                     | {a for part in s_parts[lead:] for a in mesh_axes(part)})
    c_tail = tuple(pack_axes(tuple(a for a in mesh_axes(p) if a not in reserved_tail))
                   for p in c_parts[lead:])
    return aligned, c_tail


def coplace_leading(states: jax.Array, chosen: jax.Array, explicit: set[str],
                    lead: int | None = None) -> tuple[jax.Array, jax.Array]:
    """Align `states` and `chosen` on their `lead` shared leading row dimensions (default `states.ndim - 1`)
    so `shard_map` sees matching local shapes even when one operand was replicated or split on a different
    Explicit axis."""
    s_placed = explicit_placement(jax.typeof(states))
    c_placed = explicit_placement(jax.typeof(chosen))
    placed = s_placed or c_placed
    if placed is None:
        return states, chosen
    shared = states.ndim - 1 if lead is None else lead
    s_parts = (None,) * states.ndim if s_placed is None else spec_partitions(s_placed.spec, states.ndim)
    c_parts = (None,) * chosen.ndim if c_placed is None else spec_partitions(c_placed.spec, chosen.ndim)
    aligned, c_tail = _aligned_leading(s_parts, c_parts, shared, explicit)
    if s_parts[:shared] != aligned:
        new_s = (with_partitions(s_placed.spec, (*aligned, *s_parts[shared:]))
                 if s_placed is not None else P(*aligned, *s_parts[shared:]))
        states = jax.sharding.reshard(states, jax.sharding.NamedSharding(placed.mesh, new_s))
    if c_parts != (*aligned, *c_tail):
        new_c = (with_partitions(c_placed.spec, (*aligned, *c_tail))
                 if c_placed is not None else P(*aligned, *c_tail))
        chosen = jax.sharding.reshard(chosen, jax.sharding.NamedSharding(placed.mesh, new_c))
    return states, chosen


def _aligned_selected_term(
    term: jax.Array | None, manual: frozenset[str], v_part: str | tuple[str, ...] | None,
) -> tuple[jax.Array | None, P | None, bool, frozenset[str]]:
    """Place an optional 1D head `scale`/`bias` term for `shard_map`: keep vocab-aligned shards intact."""
    if term is None:
        return None, None, False, frozenset()
    tp = explicit_placement(jax.typeof(term))
    if tp is None:
        return term, P(), False, frozenset()
    spec = mapped_part(tp.spec, manual)
    if v_part is not None and spec == P(v_part):
        return term, spec, True, frozenset()
    if not spec_axes(spec):
        return term, P(), False, frozenset()
    return drop_explicit_axes(term, manual, axis=0), P(), False, manual


def _axis_rank(axes: tuple[str, ...], mesh: jax.sharding.AbstractMesh | jax.sharding.Mesh) -> jax.Array:
    """Linear shard rank along `axes` inside `shard_map`."""
    rank = jnp.asarray(0, jnp.int32)
    for axis in axes:
        rank = rank * mesh.shape[axis] + jax.lax.axis_index(axis)
    return rank


def _sum_optional_grad(
    term: jax.Array | None, sharded: bool, spec: P | None, grad_sharded: jax.Array | None,
    grad_epilogue: jax.Array | None, manual: frozenset[str], overlap: tuple[str, ...],
    c_sum: tuple[str, ...],
) -> jax.Array | None:
    """Reduce a 1D head `scale`/`bias` wide cotangent over its remaining non-owned axes."""
    if term is None:
        return None
    if sharded:
        assert grad_sharded is not None and spec is not None
        axes = tuple(sorted(manual - spec_axes(spec) - set(overlap)))
        return jax.lax.psum(grad_sharded, axes) if axes else grad_sharded
    assert grad_epilogue is not None
    return jax.lax.psum(grad_epilogue, c_sum) if c_sum else grad_epilogue


def _selected_local_terms(
    mesh: jax.sharding.AbstractMesh | jax.sharding.Mesh, vocab_axes: tuple[str, ...],
    embed_axes: tuple[str, ...], subscripts: str, slice_embed: bool, bf16_round: bool,
    wide: jnp.dtype, precision: jax.lax.PrecisionLike, scale_sharded: bool, bias_sharded: bool,
    loc_tbl: jax.Array,
):
    """Build the shard-local unrounded partial-contraction + optional scale/bias lookup callable."""
    v_rank, e_rank = _axis_rank(vocab_axes, mesh), _axis_rank(embed_axes, mesh)
    v_offset, e_offset = v_rank * loc_tbl.shape[0], e_rank * loc_tbl.shape[1]

    def partial_terms(st: jax.Array, ch: jax.Array, tbl: jax.Array,
                      sc: jax.Array | None, bs: jax.Array | None) -> tuple:
        if vocab_axes:
            local_idx = ch - v_offset
            mine = (local_idx >= 0) & (local_idx < tbl.shape[0])
            safe = jnp.where(mine, local_idx, 0)
        else:
            mine, safe = None, ch
        st_local = (jax.lax.dynamic_slice_in_dim(st, e_offset, tbl.shape[1], axis=-1)
                    if slice_embed else st)
        if bf16_round:
            raw = bf16_einsum(subscripts, st_local, tbl[safe])
        else:
            raw = float32_einsum(subscripts, st_local.astype(wide), tbl[safe],
                                 precision=exact_float32(precision), preferred_element_type=wide)
        dot_part = raw if mine is None else jnp.where(mine, raw, jnp.zeros((), raw.dtype))
        owner = (e_rank == 0) if mine is None else (mine & (e_rank == 0))
        s_part = (None if not scale_sharded or sc is None
                  else jnp.where(owner, sc[safe], jnp.zeros((), sc.dtype)))
        b_part = (None if not bias_sharded or bs is None
                  else jnp.where(owner, bs[safe], jnp.zeros((), bs.dtype)))
        return (dot_part, s_part, b_part)

    return partial_terms


def _plain_block_fwd(
    head: OutputTable, subscripts: str, temperature: float,
    st: jax.Array, ch: jax.Array, tbl: jax.Array, sc: jax.Array | None, bs: jax.Array | None,
) -> jax.Array:
    logits = head_product(subscripts, st, tbl[ch], head.precision, compute=head.compute)
    s_term = None if sc is None else sc[ch]
    b_term = None if bs is None else bs[ch]
    return capped_logits(scaled_logits(logits, s_term, b_term), head.softcap, temperature)


def _plain_block_bwd(
    head: OutputTable, subscripts: str, temperature: float, wide: jnp.dtype,
    st: jax.Array, ch: jax.Array, d_logits: jax.Array,
    tbl: jax.Array, sc: jax.Array | None, bs: jax.Array | None,
    acc_tbl: jax.Array, acc_sc: jax.Array | None, acc_bs: jax.Array | None,
) -> tuple[jax.Array, jax.Array, jax.Array | None, jax.Array | None]:
    """Wide-cotangent pullback for one unsharded/gathered selected block: scatters `d_table`, `d_scale`,
    and `d_bias` directly into the `wide` carry buffers without materializing wide tables in forward."""
    compute = st.dtype if head.compute is None else head.compute

    def block_fn(st_w, rows_w, s_w, b_w):
        logits = head_product(subscripts, st_w, rows_w, head.precision, compute=compute)
        return capped_logits(scaled_logits(logits, s_w, b_w), head.softcap, temperature)

    s_w = None if sc is None else sc[ch].astype(wide)
    b_w = None if bs is None else bs[ch].astype(wide)
    _, pull = jax.vjp(block_fn, st.astype(wide), tbl[ch].astype(wide), s_w, b_w)
    d_st_w, d_rows_w, d_s_w, d_b_w = pull(d_logits)
    acc_tbl = acc_tbl.at[ch].add(d_rows_w.astype(wide))
    if acc_sc is not None and d_s_w is not None:
        acc_sc = acc_sc.at[ch].add(d_s_w.astype(wide))
    if acc_bs is not None and d_b_w is not None:
        acc_bs = acc_bs.at[ch].add(d_b_w.astype(wide))
    return d_st_w.astype(wide), acc_tbl, acc_sc, acc_bs


def _sharded_local_fwd(
    head: OutputTable, subscripts: str, temperature: float,
    mesh: jax.sharding.AbstractMesh | jax.sharding.Mesh,
    table_axes: tuple[str, ...], overlap: tuple[str, ...], pure_table: tuple[str, ...],
    sharded_terms: tuple[bool, bool], local_terms: Callable[[jax.Array], Callable],
    apply_epilogue: Callable,
):
    """Build the shard-local forward callable for one selected block inside `shard_map`."""
    scale_sharded, bias_sharded = sharded_terms

    def local_fwd(loc_st, loc_ch, loc_tbl, loc_sc, loc_bs):
        if not table_axes:
            logits = _plain_block_fwd(head, subscripts, temperature, loc_st, loc_ch, loc_tbl, loc_sc, loc_bs)
            return logits, logits, None, None
        partial_terms = local_terms(loc_tbl)
        sc_in, bs_in = (loc_sc if scale_sharded else None), (loc_bs if bias_sharded else None)
        if overlap:
            shapes = jax.eval_shape(partial_terms, loc_st, loc_ch, loc_tbl, sc_in, bs_in)
            zeros = tuple(None if s is None else jnp.zeros(s.shape, s.dtype) for s in shapes)

            def fwd_visit(moving, stat):
                cur_st, cur_ch, acc_m = moving
                parts = partial_terms(cur_st, cur_ch, loc_tbl, sc_in, bs_in)
                nxt = tuple(None if a is None else a + p for a, p in zip(acc_m, parts, strict=True))
                return (cur_st, cur_ch, nxt), stat

            (_, _, assembled), _ = _ring_visit(overlap, mesh, fwd_visit, (loc_st, loc_ch, zeros), ())
        else:
            assembled = partial_terms(loc_st, loc_ch, loc_tbl, sc_in, bs_in)
        if pure_table:
            assembled = tuple(None if a is None else jax.lax.psum(a, pure_table) for a in assembled)
        dot, s_val, b_val = assembled
        assert dot is not None
        return apply_epilogue(dot, s_val, b_val, loc_ch, loc_sc, loc_bs), dot, s_val, b_val

    return local_fwd


def _sharded_block_bwd(
    head: OutputTable, subscripts: str, temperature: float, wide: jnp.dtype,
    mesh: jax.sharding.AbstractMesh | jax.sharding.Mesh,
    manual: frozenset[str], table_axes: tuple[str, ...], overlap: tuple[str, ...],
    specs: tuple[P, P, P, P | None, P | None], sharded_terms: tuple[bool, bool],
    local_terms: Callable[[jax.Array], Callable], apply_epilogue: Callable, local_fwd: Callable,
    operands: tuple[jax.Array, jax.Array, jax.Array, jax.Array | None, jax.Array | None,
                    jax.Array, jax.Array],
) -> tuple[jax.Array, jax.Array, jax.Array | None, jax.Array | None]:
    """Shard-mapped wide-cotangent pullback for one selected block across `manual` Explicit axes."""
    s_spec, c_spec, t_spec, scale_spec, bias_spec = specs
    scale_sharded, bias_sharded = sharded_terms

    def local_bwd(loc_st, loc_ch, loc_tbl, loc_sc, loc_bs, loc_dl, loc_at):
        if not table_axes:
            z_sc = None if loc_sc is None else jnp.zeros(loc_sc.shape, wide)
            z_bs = None if loc_bs is None else jnp.zeros(loc_bs.shape, wide)
            d_st_w, d_tbl_w, d_sc_w, d_bs_w = _plain_block_bwd(
                head, subscripts, temperature, wide, loc_st, loc_ch, loc_dl, loc_tbl, loc_sc, loc_bs,
                jnp.zeros(loc_tbl.shape, wide), z_sc, z_bs)
            sum_st = tuple(sorted(manual - spec_axes(s_spec)))
            d_st_w = jax.lax.psum(d_st_w, sum_st) if sum_st else d_st_w
            sum_t = tuple(sorted(manual))
            d_tbl_w = jax.lax.psum(d_tbl_w, sum_t)
            d_sc_w = None if d_sc_w is None else jax.lax.psum(d_sc_w, sum_t)
            d_bs_w = None if d_bs_w is None else jax.lax.psum(d_bs_w, sum_t)
            return d_st_w, loc_at + d_tbl_w, d_sc_w, d_bs_w

        _, loc_dot, loc_sv, loc_bv = local_fwd(loc_st, loc_ch, loc_tbl, loc_sc, loc_bs)
        sv_w = None if loc_sv is None else loc_sv.astype(wide)
        bv_w = None if loc_bv is None else loc_bv.astype(wide)
        sc_w = None if loc_sc is None else loc_sc.astype(wide)
        bs_w = None if loc_bs is None else loc_bs.astype(wide)
        _, vjp_ep = jax.vjp(lambda d, sv, bv, s, b: apply_epilogue(d, sv, bv, loc_ch, s, b),
                            loc_dot, sv_w, bv_w, sc_w, bs_w)
        d_dot, d_sv, d_bv, d_sc_ep, d_bs_ep = vjp_ep(loc_dl)
        partial_terms = local_terms(loc_tbl)
        sc_in, bs_in = (sc_w if scale_sharded else None), (bs_w if bias_sharded else None)

        def hop_vjp(cur_st, cur_ch, cur_dd, cur_ds, cur_db):
            _, vjp_pt = jax.vjp(lambda st_w, t_w, s, b: partial_terms(st_w, cur_ch, t_w, s, b),
                                cur_st.astype(wide), loc_tbl.astype(wide), sc_in, bs_in)
            return vjp_pt((cur_dd, cur_ds, cur_db))

        sum_tbl = tuple(sorted(manual - spec_axes(t_spec) - set(overlap)))
        if overlap:
            def bwd_visit(moving, stat):
                cur_st, cur_ch, cur_dd, cur_ds, cur_db, acc_st = moving
                cur_tbl, cur_sc, cur_bs = stat
                d_st, d_tbl, d_sc, d_bs = hop_vjp(cur_st, cur_ch, cur_dd, cur_ds, cur_db)
                next_stat = (cur_tbl + d_tbl,
                             None if cur_sc is None else cur_sc + d_sc.astype(wide),
                             None if cur_bs is None else cur_bs + d_bs.astype(wide))
                return (cur_st, cur_ch, cur_dd, cur_ds, cur_db, acc_st + d_st), next_stat

            moving0 = (loc_st, loc_ch, d_dot, d_sv, d_bv, jnp.zeros(loc_st.shape, wide))
            tbl0 = loc_at if not sum_tbl else jnp.zeros(loc_tbl.shape, wide)
            stat0 = (tbl0, None if sc_in is None else jnp.zeros(sc_in.shape, wide),
                     None if bs_in is None else jnp.zeros(bs_in.shape, wide))
            (*_, d_st_w), (d_tbl_w, d_sc_sh, d_bs_sh) = _ring_visit(overlap, mesh, bwd_visit, moving0, stat0)
        else:
            d_st_w, d_tbl_w, d_sc_sh, d_bs_sh = hop_vjp(loc_st, loc_ch, d_dot, d_sv, d_bv)
            if not sum_tbl:
                d_tbl_w = loc_at + d_tbl_w
        sum_st = tuple(sorted(manual - spec_axes(s_spec)))
        d_st_w = jax.lax.psum(d_st_w, sum_st) if sum_st else d_st_w
        out_at = loc_at + jax.lax.psum(d_tbl_w, sum_tbl) if sum_tbl else d_tbl_w
        c_sum = tuple(sorted(spec_axes(c_spec)))
        d_sc_w = _sum_optional_grad(loc_sc, scale_sharded, scale_spec, d_sc_sh, d_sc_ep,
                                    manual, overlap, c_sum)
        d_bs_w = _sum_optional_grad(loc_bs, bias_sharded, bias_spec, d_bs_sh, d_bs_ep,
                                    manual, overlap, c_sum)
        return d_st_w, out_at, d_sc_w, d_bs_w

    return jax.shard_map(
        local_bwd, mesh=mesh, axis_names=manual,
        in_specs=(s_spec, c_spec, t_spec, scale_spec, bias_spec, c_spec, t_spec),
        out_specs=(s_spec, t_spec, scale_spec, bias_spec), check_vma=False,
    )(*operands)


def _align_states(st: jax.Array, chosen: jax.Array, embed_axes: tuple[str, ...],
                  explicit: set[str]) -> jax.Array:
    """Co-place `st` with `chosen` on leading axes and drop any mismatched trailing embed split."""
    st_co, _ = coplace_leading(st, chosen, explicit)
    sp = explicit_placement(jax.typeof(st_co))
    parts = () if sp is None else spec_partitions(sp.spec, st_co.ndim)
    se = tuple(a for a in mesh_axes(parts[-1]) if a in explicit) if parts else ()
    if se and se != embed_axes:
        dropped = drop_explicit_axes(st_co, frozenset(se), axis=-1)
        assert dropped is not None
        return dropped
    return st_co


def selected_block_step(
    head: OutputTable, subscripts: str, temperature: float, wide: jnp.dtype,
    states: jax.Array, chosen: jax.Array, table: jax.Array, scale: jax.Array | None,
    bias: jax.Array | None, *, d_logits: jax.Array | None = None,
    acc: tuple[jax.Array, jax.Array | None, jax.Array | None] | None = None,
):
    """Score one selected block (`d_logits is None`) or accumulate its wide cotangents directly into `acc`
    (`d_logits is not None`), keeping primal ring/gather traffic narrow while reducing `d_states`, `d_table`,
    `d_scale`, and `d_bias` in `wide` across all hops, shards, and enclosing scan blocks (row 17804)."""
    placed = explicit_placement(jax.typeof(table))
    if placed is None:
        if d_logits is None:
            return _plain_block_fwd(head, subscripts, temperature, states, chosen, table, scale, bias)
        assert acc is not None
        return _plain_block_bwd(head, subscripts, temperature, wide, states, chosen, d_logits,
                                table, scale, bias, *acc)
    explicit = set(placed.mesh.explicit_axes)
    orig_states = states
    t_parts = spec_partitions(placed.spec, 2)
    vocab_axes = tuple(a for a in mesh_axes(t_parts[0]) if a in explicit)
    embed_axes = tuple(a for a in mesh_axes(t_parts[1]) if a in explicit)
    states, chosen = coplace_leading(states, chosen, explicit)
    s_placed = explicit_placement(jax.typeof(states))
    c_placed = explicit_placement(jax.typeof(chosen))
    s_parts = () if s_placed is None else spec_partitions(s_placed.spec, states.ndim)
    s_embed_axes = tuple(a for a in mesh_axes(s_parts[-1]) if a in explicit) if s_parts else ()
    if s_embed_axes and s_embed_axes != embed_axes:
        dropped_s = drop_explicit_axes(states, frozenset(s_embed_axes), axis=-1)
        assert dropped_s is not None
        states = dropped_s
        s_placed = explicit_placement(jax.typeof(states))
        s_parts = () if s_placed is None else spec_partitions(s_placed.spec, states.ndim)
        s_embed_axes = ()
    row_axes = (
        {a for part in s_parts[:-1] for a in mesh_axes(part) if a in explicit}
        | ({a for a in spec_axes(c_placed.spec) if a in explicit} if c_placed is not None else set())
    )
    table_axes = vocab_axes + embed_axes
    overlap = tuple(a for a in table_axes if a in row_axes)
    pure_table = tuple(a for a in table_axes if a not in row_axes)
    manual = frozenset(table_axes) | row_axes
    if not manual:
        if d_logits is None:
            return _plain_block_fwd(head, subscripts, temperature, states, chosen, table, scale, bias)
        assert acc is not None
        return _plain_block_bwd(head, subscripts, temperature, wide, states, chosen, d_logits,
                                table, scale, bias, *acc)
    v_part, e_part = pack_axes(vocab_axes), pack_axes(embed_axes)
    specs = (P() if s_placed is None else mapped_part(s_placed.spec, manual),
             P() if c_placed is None else mapped_part(c_placed.spec, manual), P(v_part, e_part))
    work_scale, scale_spec, scale_sharded, drop_sc = _aligned_selected_term(scale, manual, v_part)
    work_bias, bias_spec, bias_sharded, drop_bs = _aligned_selected_term(bias, manual, v_part)
    slice_embed = bool(embed_axes and not s_embed_axes)
    bf16_round = rounds_to_bf16(states.dtype if head.compute is None else head.compute, head.precision)
    local_terms = functools.partial(
        _selected_local_terms, placed.mesh, vocab_axes, embed_axes, subscripts, slice_embed,
        bf16_round, wide, head.precision, scale_sharded, bias_sharded)

    def _apply_epilogue(dot: jax.Array, s_val: jax.Array | None, b_val: jax.Array | None,
                        loc_ch: jax.Array, loc_sc: jax.Array | None, loc_bs: jax.Array | None) -> jax.Array:
        s_eff = loc_sc[loc_ch] if (loc_sc is not None and not scale_sharded) else s_val
        b_eff = loc_bs[loc_ch] if (loc_bs is not None and not bias_sharded) else b_val
        logits = bf16_logits(dot) if bf16_round else dot
        return capped_logits(scaled_logits(logits, s_eff, b_eff), head.softcap, temperature)

    local_fwd = _sharded_local_fwd(
        head, subscripts, temperature, placed.mesh, table_axes, overlap, pure_table,
        (scale_sharded, bias_sharded), local_terms, _apply_epilogue)

    all_specs = (*specs, scale_spec, bias_spec)
    if d_logits is None:
        return jax.shard_map(
            lambda st, ch, tbl, sc, bs: local_fwd(st, ch, tbl, sc, bs)[0],
            mesh=placed.mesh, axis_names=manual, in_specs=all_specs, out_specs=specs[1], check_vma=False,
        )(states, chosen, table, work_scale, work_bias)

    assert acc is not None and d_logits is not None
    acc_tbl, acc_sc, acc_bs = acc
    dl: jax.Array = (jax.sharding.reshard(d_logits, c_placed)
                     if explicit_placement(jax.typeof(d_logits)) != c_placed and c_placed is not None
                     else d_logits)
    d_st_w, acc_tbl, d_sc_w, d_bs_w = _sharded_block_bwd(
        head, subscripts, temperature, wide, placed.mesh, manual, table_axes, overlap, all_specs,
        (scale_sharded, bias_sharded), local_terms, _apply_epilogue, local_fwd,
        (states, chosen, table, work_scale, work_bias, dl, acc_tbl))
    if explicit_placement(jax.typeof(orig_states)) != s_placed:
        _, pull_st = jax.vjp(
            lambda st: _align_states(st, chosen, embed_axes, explicit), wide_zeros_like(orig_states, wide))
        (d_st_w,) = pull_st(d_st_w)
    if acc_sc is not None and d_sc_w is not None and scale is not None:
        acc_sc = acc_sc + drop_pull(d_sc_w, scale, drop_sc)
    if acc_bs is not None and d_bs_w is not None and bias is not None:
        acc_bs = acc_bs + drop_pull(d_bs_w, bias, drop_bs)
    return d_st_w, acc_tbl, acc_sc, acc_bs


def selected_scoring(
    head: OutputTable, hidden, *,
    state_positions: int, chosen_entries: int, chosen_sample: jax.Array, shared_lead: int,
):
    """Prepare `(states_out, table, scale, bias, wide, (drop_v, drop_e), gathered)` for sparse selected-row
    scoring, comparing aligned blocked ring traffic against gathering overlapping Explicit table axes once
    outside the block loop while keeping pure table axes sharded (row 17804)."""
    held = jnp.asarray(head.scored_matrix())
    table = held if head.vocab_major else held.T
    scale = None if head.scale is None else jnp.asarray(head.scale)
    bias = None if head.bias is None else jnp.asarray(head.bias)
    states_out = head.states(hidden)
    wide = at_least_fp32(jnp.result_type(
        states_out.dtype, table.dtype, *(x.dtype for x in (scale, bias) if x is not None)))
    drop_v: frozenset[str] = frozenset()
    drop_e: frozenset[str] = frozenset()

    t_placed = explicit_placement(jax.typeof(table))
    s_placed = explicit_placement(jax.typeof(states_out))
    c_placed = explicit_placement(jax.typeof(chosen_sample))
    if t_placed is not None and (s_placed is not None or c_placed is not None):
        explicit = set(t_placed.mesh.explicit_axes)
        t_parts = spec_partitions(t_placed.spec, 2)
        vocab_axes = tuple(a for a in mesh_axes(t_parts[0]) if a in explicit)
        embed_axes = tuple(a for a in mesh_axes(t_parts[1]) if a in explicit)
        s_parts = (None,) * states_out.ndim if s_placed is None else spec_partitions(
            s_placed.spec, states_out.ndim)
        c_parts = (None,) * chosen_sample.ndim if c_placed is None else spec_partitions(
            c_placed.spec, chosen_sample.ndim)
        aligned_lead, c_tail = _aligned_leading(s_parts, c_parts, shared_lead, explicit)
        st_row_axes = {a for part in aligned_lead for a in mesh_axes(part) if a in explicit}
        row_axes = st_row_axes | {a for part in c_tail for a in mesh_axes(part) if a in explicit}
        overlap = frozenset(a for a in (*vocab_axes, *embed_axes) if a in row_axes)
        if overlap:
            overlap_size = math.prod(t_placed.mesh.shape[a] for a in overlap)
            pure_size = math.prod(
                t_placed.mesh.shape[a] for a in (*vocab_axes, *embed_axes) if a not in overlap)
            st_row_size = math.prod(t_placed.mesh.shape[a] for a in st_row_axes)
            c_row_size = math.prod(t_placed.mesh.shape[a] for a in row_axes)
            table_over_pure_bytes = (table.size // pure_size) * table.dtype.itemsize
            gather_bytes = (2 * (overlap_size - 1) * table_over_pure_bytes) // overlap_size
            wide_item = wide.itemsize
            st_bytes = (state_positions * states_out.shape[-1] * states_out.dtype.itemsize) // st_row_size
            d_st_bytes = (state_positions * states_out.shape[-1] * wide_item) // st_row_size
            id_bytes = (chosen_entries * chosen_sample.dtype.itemsize) // c_row_size
            acc_bytes = (chosen_entries * wide_item) // c_row_size
            ring_bytes = (overlap_size - 1) * (2 * st_bytes + d_st_bytes + 2 * id_bytes + 3 * acc_bytes)
            if ring_bytes >= gather_bytes:
                drop_v = overlap & frozenset(vocab_axes)
                drop_e = overlap & frozenset(embed_axes)

    def gathered(tbl: jax.Array, sc: jax.Array | None, bs: jax.Array | None):
        g_tbl = drop_explicit_axes(drop_explicit_axes(tbl, drop_e, axis=1), drop_v, axis=0)
        assert g_tbl is not None
        return g_tbl, drop_explicit_axes(sc, drop_v, axis=0), drop_explicit_axes(bs, drop_v, axis=0)

    return states_out, table, scale, bias, wide, (drop_v, drop_e), gathered
