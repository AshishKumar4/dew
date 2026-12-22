"""Mosaic GPU backward orchestration: delta calculation, fused single-pass or split dQ + dK/dV launches."""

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
    attention_program,
    bundles,
    mosaic,
)
from dew.nn.kernels.templates.attention import (
    DQ_GRADS,
    Dropout,
    Hooks,
    Kind,
    PaddedCall,
    by_power,
    head_width,
    interpreted_rows,
)
from dew.nn.kernels.templates.attention_backward_algebra import folded_rows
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
    holders,
    hook_reduces,
    indexed_readers,
    padding_for,
    placed_draws,
    refused,
    score_places,
)
from dew.nn.kernels.templates.attention_mosaic_registers import BackwardRegisters
from dew.nn.kernels.templates.attention_mosaic_scores import RotarySpec, _Backward, folds, pad_rotary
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
    `safe_peak` (fast form only) and the reciprocal `1 / where(stored_zero(total), 1, total)`, XLA's
    division as FlashAttention's backward takes its rows' (the accurate form's correctly rounded, keeping
    subnormal reciprocals and subnormal totals even under XLA FTZ)."""
    safe_total = jnp.where(stored_zero(total), jnp.float32(1.0), total)
    if accurate:
        return peak, correctly_rounded_divide(jnp.float32(1.0), safe_total)
    return gradient.safe_peak(peak), 1.0 / safe_total


def _row_stats(walk: _Backward, peak, total):
    """Per-query row statistics and updated walk for a query-walked launch (`_prepared_rows`), skipping
    the hoist on `places_on_role` families where hoisting alters ptxas unrolling across `PART=16`."""
    if walk.program.family.places_on_role:
        return peak, total, walk
    return *_prepared_rows(peak, total, accurate=walk.accurate), dataclasses.replace(walk, inverted=True)


def _folded_rows(walk: _Backward, dtype, peak, total, anchor, delta) -> tuple[jax.Array, jax.Array] | None:
    """A fused launch's folded fast form's rows `(normalizer, centre)` (`folded_rows`) where its walk takes
    the form (`folds`), else None."""
    if not folds(walk.program.family, dtype, accurate=walk.accurate, dropped=walk.dropped,
                 hooked=bool(walk.kinds) or walk.spec.score_mod is not None):
        return None
    factor = walk.how.factor
    peak_scale = 1.0 if factor is None else factor
    return folded_rows(peak, total, anchor, delta, peak_scale=peak_scale)


def _launch_backward(query, key, value, dout, start, end, query_ids, key_ids, score_params, peak0, total0,
                     initial_term, maximum, key_index, anchor_value, shift, others, own, others_total,
                     forward_total, offset, *, score_mod, score_kinds, score_dtypes, scale: float,
                     prescale: float, spec: algebra.Forward, accurate: bool, tiles: BackwardTiles,
                     family: mosaic.Family, interpret: bool, drop: Dropout | None = None,
                     rounded: bool = True, registered: BackwardRegisters | None = None,
                     certify: bool = False, query_only: bool = False, bits: jax.Array | None = None,
                     query_rotary: RotarySpec | None = None, key_rotary: RotarySpec | None = None,
                     query_angles: tuple | None = None, key_angles: tuple | None = None):
    """Run fused (`_coop_launch`/`_fused_launch`/`_dkv_launch`) or split (`_dq_launch` + `dq_finish` +
    `_dkv_launch`) Mosaic backward launches and return the gradient tuple for `attention.gradients`; `bits`
    a call's packed keys (`KeySpans.bits`, padded as its queries are)."""
    spec = dataclasses.replace(spec, scale=scale, prescale=prescale)
    width, value_width = query.shape[-1], value.shape[-1]
    queried, offset, restore_unit, restore_row = attention_program.unit_scaled_dq(
        dout, value, offset, scale=scale * prescale, accurate=accurate and not tiles.fused,
        keys_dtype=key.dtype, score_kinds=score_kinds, reach=1.0 if drop is None else drop.reach,
        dq_heads_first=True)
    anchor, delta, chosen, state_total = attention_program.backward_delta(
        queried, peak0, total0, maximum, key_index, anchor_value, shift, others, own, others_total,
        forward_total, offset, rows=interpreted_rows if interpret else gradient.summed_rows,
        drop=drop, together=True)
    # The family's swizzled tiles hold whole rows (`Family.column_unit`).
    query, key, value, dout, queried = (_columns(array, family.column_unit(array.dtype))
                                        for array in (query, key, value, dout, queried))
    steps = key.shape[1] // tiles.block_k
    program = _Program(family, tiles if tiles.fused else tiles.dq, steps, min(tiles.stages, steps),
                       spec.keys, spec.form == "causal", spec.queries)
    hooks = Hooks(score=Hook(score_mod, tuple(map(Side, score_params, score_kinds))))
    # The accurate form's exponentials exact: hardware `ex2.approx` flushes subnormal weights to zero,
    # whose product with a large score cotangent the reference keeps.
    approx_math = not accurate and approximate(hooks, (tiles.block_q, tiles.block_k), value_width,
                                               differentiated=True)
    walk = _Backward(program, spec, accurate, tiles.consumers, interpret, tiles.fused, score_kinds,
                     approx_math, score_places(hooks), drop is not None, hook_reduces(hooks), rounded,
                     registered, query_only=query_only, query_rotary=query_rotary, key_rotary=key_rotary)
    padded = PaddedCall(query, key, value, start, end, query_ids, key_ids, (), (), query.shape[1], spec.keys,
                        bits=bits)
    spans = _spans_of(spec, padded, tiles.block_q, tiles.block_k, family, readers=not query_only,
                      pair=tiles.consumers * tiles.block_q)
    def key_gradient_walk():
        # The full result alone reads the dK/dV program's backward spans and layout.
        dkv = tiles.dkv
        layout = backward_family(bundles.named(dkv.family, query.dtype, generation.gpu_target()), dkv)
        key_walk = dataclasses.replace(walk, program=dataclasses.replace(program, family=layout, tiles=dkv),
                                       consumers=dkv.consumers)
        same = (dkv.block_q, dkv.block_k) == (tiles.block_q, tiles.block_k)
        found = spans if same else _spans_of(spec, padded, dkv.block_q, dkv.block_k, layout, readers=True)
        # Its programs walk their blocks' reading query tiles alone where the call is read by its bits
        # (`indexed_readers`): a tile no query of which sees their keys none.
        return indexed_readers(found, dkv.block_q, dkv.block_k, padded.key_rows,
                               holders(layout, dkv.consumers)), key_walk
    if walk.fused:
        if tiles.dkv_apart:
            dkv_spans, dkv_walk = key_gradient_walk()
            row_peak, inv_total, dkv_walk = _row_stats(dkv_walk, maximum, forward_total)
            # The fused launch keys first on its own layout (`BackwardTiles.dkv`): its consumers' shares of a
            # slot's queries each a warpgroup MMA's rows, dQ added a tile at a time; in the folded fast form
            # where its walk takes it (`_fused_launch`'s), its logits its queries as the call took them, the
            # power in each score's multiplier (`unscaled_logits`), no stream of them by the power beside.
            folded = _folded_rows(dkv_walk, query.dtype, maximum, forward_total, anchor, delta)
            if folded is None:
                rows, logits = (row_peak, inv_total, anchor, delta), by_power(query, prescale)
            else:
                rows, logits = (folded[0], folded[0], folded[1], folded[1]), None
                dkv_walk = dataclasses.replace(dkv_walk, folded=True, unscaled_logits=True)
            dq, dk, dv = _dkv_launch(query, key, value, dout, *rows, chosen, dkv_spans, score_params, drop,
                                     logits, walk=dkv_walk, key_rotary=key_angles)
        else:
            row_peak, inv_total, fused_walk = _row_stats(walk, maximum, forward_total)
            # The folded fast form where its walk takes it, on the queries as the call took them, the power in
            # each score's scaling.
            folded = (None if tiles.shared_keys
                      else _folded_rows(fused_walk, query.dtype, maximum, forward_total, anchor, delta))
            prescaled_q = folded is None and not accurate and MIN_FUSED_PRESCALE <= prescale < 1.0
            fused_query = by_power(query, prescale) if prescaled_q else query
            fused_walk = dataclasses.replace(fused_walk, prescaled_queries=prescaled_q,
                                             unscaled_logits=folded is not None and prescale != 1.0)
            if tiles.shared_keys:
                dq, dk, dv = _coop_launch(fused_query, key, value, dout, row_peak, inv_total, anchor, delta,
                                          chosen, spans, walk=fused_walk, key_rotary=key_angles)
            else:
                dq, dk, dv = _fused_launch(fused_query, key, value, dout, row_peak, inv_total, anchor, delta,
                                           chosen, spans, drop, folded, walk=fused_walk,
                                           key_rotary=key_angles)
        mass = (jnp.ones_like(delta) if anchor_value is None
                else gradient.split_mass(own, others_total, forward_total, shift))
        # The forward's D, no refinement of it, so nothing a rounding lost (`gradient.dq_finish`).
        return (dq[..., :width], delta, anchor, maximum, forward_total, mass, jnp.zeros_like(mass), chosen,
                dk[..., :width], dv[..., :value_width], *((delta,) if certify else ()))
    # The queries taken by the call's power: the logits' operand of the two launches (`_dkv_step`); the dQ
    # program reads them for their logits alone.
    scaled = by_power(query, prescale)
    dq_sum, keyed, rows = _dq_launch(scaled, key, value, queried, maximum, forward_total,
                                     anchor, delta, chosen, spans, score_params, drop, walk=walk,
                                     query_rotary=query_angles)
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
    if restore_unit is not None and restore_row is not None:
        dq, refined, anchor, lost, dq_grads = restore_unit(dq, refined, anchor, lost, dq_grads)
        delta = restore_row(delta)
    if query_only:
        return (jnp.swapaxes(dq, 1, 2)[..., :width],)
    dkv_spans, dkv_walk = key_gradient_walk()
    row_peak, inv_denom, dkv_walk = _row_stats(dkv_walk, maximum, denominator)
    dk, dv, *key_tile = _dkv_launch(query, key, value, dout, row_peak, inv_denom, anchor, refined, chosen,
                                    dkv_spans, score_params, drop, scaled, walk=dkv_walk,
                                    key_rotary=key_angles)
    summed_kinds = [kind for kind in score_kinds if kind in DQ_GRADS]
    head_query = tuple(grad.sum(axis=-1)[None, :, :, None] if kind == Kind.HEAD else grad
                       for grad, kind in zip(dq_grads, summed_kinds, strict=True))
    return (jnp.swapaxes(dq, 1, 2)[..., :width], refined, anchor, maximum, denominator, mass, lost, chosen,
            *head_query, dk[..., :width], dv[..., :value_width], *key_tile, *((delta,) if certify else ()))


def launch_gradients[Result](finish: Callable[..., Result], query, key, value, dout, spans, hooks, residuals,
                             *, interpret, config, spec, registered, accurate, rounded, query_only, certify,
                             offset=None, query_rotary: RotarySpec | None = None,
                             key_rotary: RotarySpec | None = None, query_pullback=None,
                             key_pullback=None) -> Result:
    """Run the configured walk and hand its padded outputs to their requested gradient form."""
    family = bundle_of(config, query.dtype)
    if reason := refused(query.dtype, query.shape[3], value.shape[3], hooks, backward=True, family=family):
        raise NotImplementedError(reason)
    padded_queries, padded_keys = _padded(spans.start.shape[1], key.shape[1], config)
    q_angles = pad_rotary(query_pullback, padded_queries) if query_rotary is not None else None
    k_angles = pad_rotary(key_pullback, padded_keys) if key_rotary is not None else None
    launch = functools.partial(_launch_backward, spec=spec, accurate=accurate, tiles=config, family=family,
                               interpret=interpret,
                               drop=placed_draws(hooks.drop, padded_queries, padded_keys),
                               rounded=rounded, registered=registered, query_only=query_only, certify=certify,
                               query_rotary=query_rotary, key_rotary=key_rotary,
                               query_angles=q_angles, key_angles=k_angles)
    return finish(launch, query, key, value, spans, hooks, dout, residuals, block=_block(config),
                  scale=spec.scale, prepare=functools.partial(padding_for(family), widths=head_width),
                  compact=True, offset=offset)
