"""The attention template's Mosaic GPU backward (`attention_mosaic.MosaicBackward`'s launches): D about each
query's anchor from a training forward's split sums (`gradient.split_delta`), then a dQ launch and a dK/dV
launch, `dq_finish`'s refinement between them, in either form, or the fast form's one launch, the dK/dV
program adding each tile's dQ (`_launch_backward`). Each launch's programs walk the bundle's streams as the
forward's do (`attention_mosaic_program`), the algebra's steps between its products."""

import dataclasses
import functools
from collections.abc import Callable

import jax
import jax.numpy as jnp

from dew.nn.float_bits import stored_zero
from dew.nn.kernels import generation
from dew.nn.kernels.templates import (
    attention_algebra as algebra,
    attention_gradient as gradient,
    bundles,
    mosaic,
)
from dew.nn.kernels.templates.attention import (
    DQ_GRADS,
    Dropout,
    Hooks,
    Kind,
    PaddedCall,
    anchor_multipliers,
    by_power,
    interpreted_rows,
    kept,
)
from dew.nn.kernels.templates.attention_mosaic_coop import _coop_launch
from dew.nn.kernels.templates.attention_mosaic_dkv import _dkv_launch
from dew.nn.kernels.templates.attention_mosaic_dq import _dq_launch, dq_sums
from dew.nn.kernels.templates.attention_mosaic_fused import _fused_launch
from dew.nn.kernels.templates.attention_mosaic_program import (
    BackwardTiles,
    _block,
    _columns,
    _padded,
    _Program,
    _spans_of,
    approximate,
    backward_family,
    bundle_of,
    hook_reduces,
    padding_for,
    placed_draws,
    refused,
    score_places,
)
from dew.nn.kernels.templates.attention_mosaic_registers import BackwardRegisters
from dew.nn.kernels.templates.attention_mosaic_scores import _Backward
from dew.nn.kernels.templates.hooks import Hook, Side
from dew.nn.precision import correctly_rounded_divide

MIN_FUSED_PRESCALE = 2.0 ** -8
"""Smallest power-of-two `prescale` a fast-form fused launch applies ahead of the kernel
(`prescaled_queries`): covers standard head-width scales (1/8 at d64/d128, 1/16 at d256, down to 1/256)
while leaving tiny custom scales on the unscaled-dK path. Because the cutoff bounds the scale and not
operand exponents, extreme subnormal-borderline queries (such as `2^-126` under `scale = 2^-8`) flush
before dK restoration in the fast default; `accurate=True` retains the unscaled dK operand."""


def _prepared_rows(peak, total, *, accurate: bool):
    """Loop-invariant per-query row statistics for query-walked backward launches (`_Backward.inverted`):
    `safe_peak` (fast form only) and the IEEE reciprocal `1 / where(stored_zero(total), 1, total)` through
    `correctly_rounded_divide`, keeping subnormal reciprocals and subnormal totals even under XLA FTZ."""
    safe_total = jnp.where(stored_zero(total), jnp.float32(1.0), total)
    return (peak if accurate else gradient.safe_peak(peak),
            correctly_rounded_divide(jnp.float32(1.0), safe_total))


def _row_stats(walk: _Backward, peak, total):
    """Per-query row statistics and updated walk for a query-walked launch (`_prepared_rows`), skipping
    the hoist on `places_on_role` families where hoisting alters ptxas unrolling across `PART=16`."""
    if walk.program.family.places_on_role:
        return peak, total, walk
    return *_prepared_rows(peak, total, accurate=walk.accurate), dataclasses.replace(walk, inverted=True)


def _backward_delta(query, dout, peak0, total0, maximum, key_index, anchor_value, shift, others, own,
                    others_total, forward_total, *, value_width: int, interpret: bool,
                    drop: Dropout | None) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Compute `(anchor, delta, chosen, state_total)` for `_launch_backward`: direct fused `output_delta` on
    compact `OutputResiduals` (`anchor_value is None`), else `split_delta` over anchored split sums."""
    rows_fn = interpreted_rows if interpret else gradient.summed_rows
    if anchor_value is None:
        q_len, v_len = others.shape[1], others.shape[3]
        raw_delta = gradient.output_delta(others, dout[:, :q_len, :, :v_len], shift, rows=rows_fn)
        delta = jnp.pad(raw_delta, ((0, 0), (0, 0), (0, query.shape[1] - q_len)))
        return jnp.zeros_like(delta), delta, jnp.full(delta.shape, -1, jnp.int32), total0
    _, state_total = gradient.off_anchor_start(peak0, total0, maximum, value_width, shift)
    cotangent = jnp.swapaxes(dout, 1, 2).astype(jnp.float32)
    values = jnp.swapaxes(anchor_value, 1, 2)
    if drop is not None:
        # A dropping call's D from the forward's dropped split sums too, about its anchor's value where its
        # draw keeps it (`algebra.kept`; its multiplier `split_delta`'s, as the forward's output takes it).
        values = kept(values, anchor_multipliers(drop, key_index)[..., None])
    # D's and the anchor's products with dO, summed as the launch's issuer sums dP
    # (`gradient.off_anchor_delta`), the numerators that read the split sums in one product (`together`).
    # The forward's split sums hold its multiplier's reach (`algebra.Forward.units`).
    bound, reach = (1.0, 1.0) if drop is None else (drop.bound, drop.reach)
    anchor, delta, chosen = gradient.split_delta(
        others, own, others_total, forward_total, state_total, values, cotangent, key_index, shift,
        rows=rows_fn, dropped=bound, power=reach, together=True)
    return anchor, delta, chosen, state_total


def _launch_backward(query, key, value, dout, peak0, total0, initial_term, maximum, key_index, anchor_value,
                     shift, others, own, others_total, forward_total, offset, start, end, query_ids,
                     key_ids, score_params, *, score_mod, score_kinds, score_dtypes, scale: float,
                     prescale: float, spec: algebra.Forward, accurate: bool, tiles: BackwardTiles,
                     family: mosaic.Family, interpret: bool, drop: Dropout | None = None,
                     rounded: bool = True, registered: BackwardRegisters | None = None,
                     certify: bool = False, query_only: bool = False):
    """`gradients`' launch on this mainloop: D from the forward's split sums, each query's anchor key as the
    first pass chose it, or from a fast-form call's output where it hands that alone (`anchor_value` None,
    `_backward_delta`). Two launches: the dQ program's sums, their finish (`gradient.dq_finish`) and the
    dK/dV program under its refined D, whose cotangents sum to 0 where the first pass's do not, the accurate
    form's always, and a score hook's parameters', whose gradients need the refined D (`gradient.dq_issued`).
    The fast form's one launch (`tiles.fused`, a call whose score hook, if any, takes no parameters, an
    initial state's gradient from the first pass's D): the dK/dV program adding each tile's dQ atomically,
    under the first pass's D and the forward's denominator, the derived default of such a call
    (`MosaicBackward.derived`; in deterministic mode a full or causal one's, its adds in turn); two launches,
    in a fixed order, otherwise. Returns what `gradients` takes: dQ, the softmax's
    rows, each query's anchor key, the dQ parameters' gradients (`DQ_GRADS`; a head's as per-query sums `[1,
    B, H, 1]`, which `gradients` sums over the batch), then dK, dV and the dK/dV parameters' (`DKV_GRADS`).
    The query arrives the call's own: its logits are those of the query taken by `prescale` (`by_power`) at
    `scale`, the scale left (`gradients`), which `spec` takes; dK and dV leave fp32 where the caller takes
    them unrounded (`rounded`, `MosaicBackward.rounded`). Each launch states its registers by `registered`
    (`_Backward.registers`). Under `certify` (`MosaicBackward.certify`, off in production) it returns last the
    D about each query's anchor that `split_delta` took, which the dQ program's sums are about. An `offset`
    `[B, H, Q]` (`attention_route.attend`'s `stats`) comes off D before either launch reads it, at the dQ
    program's scale, and `dq_finish` keeps its refinement rounding's alone (`offset`)."""
    spec = dataclasses.replace(spec, scale=scale, prescale=prescale)
    width, value_width = query.shape[-1], value.shape[-1]
    # The accurate form's dQ program at its cotangents' unit scale (`gradient.unit_exponents`, row 6639),
    # its dO-linear outputs taken back after `dq_finish`; the dK/dV program the call's own dO's.
    unit = gradient.unit_exponents(dout, value, scale * prescale, accurate=accurate and not tiles.fused,
                                   keys=key.dtype, reach=1.0 if drop is None else drop.reach)
    queried = dout if unit is None else gradient.unit_scaled(dout, unit)
    anchor, delta, chosen, state_total = _backward_delta(
        query, queried, peak0, total0, maximum, key_index, anchor_value, shift, others, own, others_total,
        forward_total, value_width=value_width, interpret=interpret, drop=drop)
    if offset is not None:
        offset = offset if unit is None else gradient.unit_scaled(offset, jnp.swapaxes(unit, 1, 2))
        delta = delta - offset
    # The family's swizzled tiles hold whole rows (`Family.column_unit`).
    query, key, value, dout, queried = (_columns(array, family.column_unit(array.dtype))
                                        for array in (query, key, value, dout, queried))
    steps = key.shape[1] // tiles.block_k
    program = _Program(family, tiles, steps, min(tiles.stages, steps), spec.keys, spec.form == "causal",
                       spec.queries)
    hooks = Hooks(score=Hook(score_mod, tuple(map(Side, score_params, score_kinds))))
    # The accurate form's exponentials exact: hardware `ex2.approx` flushes subnormal weights to zero,
    # whose product with a large score cotangent the reference keeps.
    approx_math = not accurate and approximate(hooks, (tiles.block_q, tiles.block_k), value_width,
                                               differentiated=True)
    walk = _Backward(program, spec, accurate, tiles.consumers, interpret, tiles.fused, score_kinds,
                     approx_math, score_places(hooks), drop is not None, hook_reduces(hooks), rounded,
                     registered, query_only=query_only)
    padded = PaddedCall(query, key, value, start, end, query_ids, key_ids, (), (), query.shape[1], spec.keys)
    spans = _spans_of(spec, padded, tiles.block_q, tiles.block_k, readers=not query_only,
                      pair=tiles.consumers * tiles.block_q)
    # The queries taken by the call's power: the logits' operand of the two launches (`_dkv_step`).
    scaled = by_power(query, prescale)
    def key_gradient_walk():
        # The full result alone reads the dK/dV program's backward spans and layout.
        dkv = tiles.dkv
        layout = backward_family(bundles.named(dkv.family, query.dtype, generation.gpu_target()), dkv)
        key_walk = dataclasses.replace(walk, program=dataclasses.replace(program, family=layout, tiles=dkv),
                                       consumers=dkv.consumers)
        same = (dkv.block_q, dkv.block_k) == (tiles.block_q, tiles.block_k)
        return (spans if same else _spans_of(spec, padded, dkv.block_q, dkv.block_k, readers=True)), key_walk
    if walk.fused:
        if tiles.dkv_apart:
            dkv_spans, dkv_walk = key_gradient_walk()
            row_peak, inv_total, dkv_walk = _row_stats(dkv_walk, maximum, forward_total)
            # The fused launch keys first on its own layout (`BackwardTiles.dkv`): its consumers' shares of a
            # slot's queries each a warpgroup MMA's rows, dQ added a tile at a time.
            dq, dk, dv = _dkv_launch(query, key, value, dout, row_peak, inv_total, anchor, delta, chosen,
                                     dkv_spans, score_params, drop, scaled, walk=dkv_walk)
        else:
            row_peak, inv_total, fused_walk = _row_stats(walk, maximum, forward_total)
            prescaled_q = not accurate and MIN_FUSED_PRESCALE <= prescale < 1.0
            fused_query = scaled if prescaled_q else query
            fused_walk = dataclasses.replace(fused_walk, prescaled_queries=prescaled_q)
            dq, dk, dv = (_coop_launch(fused_query, key, value, dout, row_peak, inv_total, anchor, delta,
                                       chosen, spans, walk=fused_walk) if tiles.shared_keys else
                          _fused_launch(fused_query, key, value, dout, row_peak, inv_total, anchor, delta,
                                        chosen, spans, drop, walk=fused_walk))
        mass = (jnp.ones_like(delta) if anchor_value is None
                else gradient.split_mass(own, others_total, forward_total, shift))
        # The forward's D, no refinement of it, so nothing a rounding lost (`gradient.dq_finish`).
        return (dq[..., :width], delta, anchor, maximum, forward_total, mass, jnp.zeros_like(mass), chosen,
                dk[..., :width], dv[..., :value_width], *((delta,) if certify else ()))
    # The dQ program reads its queries for their logits alone.
    dq_sum, keyed, rows = _dq_launch(scaled, key, value, queried, maximum, forward_total,
                                     anchor, delta, chosen, spans, score_params, drop, walk=walk)
    if query_only and not accurate:
        _, ratio = gradient.dq_denominator(forward_total, state_total, rows[0])
        return (dq_sum[..., :width] * jnp.swapaxes(ratio, 1, 2)[..., None],)
    dq_swapped = jnp.swapaxes(dq_sum, 1, 2)
    # The fast form's keyed sums are never read (`dq_finish`): a placeholder there.
    keyed = jnp.zeros_like(dq_swapped) if keyed is None else jnp.swapaxes(keyed, 1, 2)
    sums = dq_sums(dq_swapped, keyed, rows, sum(walk.summed))
    dq, refined, lost, denominator, mass, dq_grads = gradient.dq_finish(
        sums, forward_total, state_total, peak0, (total0, initial_term), maximum, anchor, delta,
        accurate=accurate, offset=offset)
    if unit is not None:
        rows_unit = jnp.swapaxes(unit, 1, 2)
        dq, refined, lost, anchor, delta, *dq_grads = (gradient.unit_scaled(x, rows_unit, 1) for x in
                                                       (dq, refined, lost, anchor, delta, *dq_grads))
    if query_only:
        return (jnp.swapaxes(dq, 1, 2)[..., :width],)
    dkv_spans, dkv_walk = key_gradient_walk()
    row_peak, inv_denom, dkv_walk = _row_stats(dkv_walk, maximum, denominator)
    dk, dv, *key_tile = _dkv_launch(query, key, value, dout, row_peak, inv_denom, anchor, refined, chosen,
                                    dkv_spans, score_params, drop, scaled, walk=dkv_walk)
    summed_kinds = [kind for kind in score_kinds if kind in DQ_GRADS]
    head_query = tuple(grad.sum(axis=-1)[None, :, :, None] if kind == Kind.HEAD else grad
                       for grad, kind in zip(dq_grads, summed_kinds, strict=True))
    return (jnp.swapaxes(dq, 1, 2)[..., :width], refined, anchor, maximum, denominator, mass, lost, chosen,
            *head_query, dk[..., :width], dv[..., :value_width], *key_tile, *((delta,) if certify else ()))


def launch_gradients[Result](finish: Callable[..., Result], query, key, value, dout, spans, hooks, residuals,
                             *, interpret, config, spec, registered, accurate, rounded, query_only, certify,
                             offset=None) -> Result:
    """Run the configured walk and hand its padded outputs to their requested gradient form."""
    family = bundle_of(config, query.dtype)
    if reason := refused(query.dtype, query.shape[3], value.shape[3], hooks, backward=True, family=family):
        raise NotImplementedError(reason)
    padded_queries, padded_keys = _padded(spans.start.shape[1], key.shape[1], config)
    launch = functools.partial(_launch_backward, spec=spec, accurate=accurate, tiles=config, family=family,
                               interpret=interpret,
                               drop=placed_draws(hooks.drop, padded_queries, padded_keys),
                               rounded=rounded, registered=registered, query_only=query_only, certify=certify)
    return finish(launch, query, key, value, spans, hooks, dout, residuals, block=_block(config),
                  scale=spec.scale, prepare=padding_for(family), compact=True, offset=offset)
