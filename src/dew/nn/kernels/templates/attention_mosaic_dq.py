"""The attention template's Mosaic GPU dQ launch (`attention_mosaic_backward`): each consumer's query tile
walked over the key tiles it reads, its dQ, and the row sums `dq_finish` refines between the two launches."""

import functools
import operator

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl

from dew.nn.kernels import tuning
from dew.nn.kernels.templates import (
    attention_algebra as algebra,
    attention_gradient as gradient,
    mosaic,
    mosaic_sm100,
    outputs,
    placed,
    stores,
    swizzling,
)
from dew.nn.kernels.templates.attention import Dropout
from dew.nn.kernels.templates.attention_mosaic_program import (
    BackwardTiles,
    TileWalk,
    _coords,
    _rows,
    _Spans,
    column_share,
    head_layout,
    head_slice,
    head_unlayout,
    held_params,
    issued_into,
    param_types,
    placed_scratch,
    riding,
    scheduled_roles,
    score_streams,
    staged_after,
    stages_after_walks,
    transposed_swizzles,
    walk_held,
)
from dew.nn.kernels.templates.attention_mosaic_scores import (
    RotarySpec,
    _Backward,
    _query_program,
    _query_tile_loaded,
    _relay_tiles,
    _relayed,
    _score_params,
    _scores,
    column_launches,
    kv_working_bytes,
    launch_grid,
    rotary_stage_columns,
    rotary_stored,
    walk_streams,
)
from dew.nn.kernels.templates.hooks import Side

DQ_ROWS = ("residual", "mass", "keyed_mass", "keyed_shift")
DQ_KERNEL = "attention_dq"


def dq_rows(named: dict, grads: tuple, weighed: tuple, summed: tuple, *, mass_only: bool) -> tuple:
    if mass_only:
        return (named["mass"],)
    return (*(named[name] for name in DQ_ROWS), *(part for part, on in zip(grads, summed, strict=True) if on),
            *(part for part, on in zip(weighed, summed, strict=True) if on))


def dq_sums(dq: jax.Array, keyed: jax.Array, rows, count: int) -> gradient.DqSums:
    named = dict(zip(DQ_ROWS, rows[:len(DQ_ROWS)], strict=True))
    params = tuple(rows[len(DQ_ROWS):])
    return gradient.DqSums(dq=dq, keyed=keyed, grads=params[:count], weighed=params[count:], **named)


def _dq_allocations(family: mosaic.Family, config: BackwardTiles, width: int, value_width: int, dtype,
                    stages: int, params: tuple = (), *, query_rotary: RotarySpec | None = None
                    ) -> tuple[list, dict, list]:
    """Scoped shared-memory, stream, and post-walk allocations for `_dq_launch`."""
    consumers, block_q, block_k = config.consumers, config.block_q, config.block_k
    # A family placing its products on a role reads dQ out of tensor memory a stage's columns at a time
    # (`placed.Tcgen05Placed.stored`): its stage that many columns.
    out_width = width // config.columns
    if family.places_on_role:
        out_width = rotary_stage_columns(query_rotary, out_width, jnp.float32)
    out = family.staged_memory((consumers, block_q, out_width), jnp.float32)
    after = [out] if stages_after_walks(family) else []
    scoped = [family.staged_memory((consumers, block_q, width), dtype),
              family.staged_memory((consumers, block_q, value_width), dtype),
              *([] if after else [out]),
              *family.vector_stage((consumers, block_q), jnp.float32),
              family.load_barriers(consumers), family.load_barriers(consumers),
              *_relay_tiles(family, consumers, block_q, block_k, dtype)]
    blocks = {"keys": ((block_k, width), dtype), "values": ((block_k, value_width), dtype)}
    hooked = score_streams(family, params, "keys", consumers * block_q, block_k)
    # The logits' and dP's products read the keys and values transposed.
    swizzles = {**transposed_swizzles(config, "keys", "values"),
                **dict.fromkeys(hooked, swizzling.UNSWIZZLED),
                **(placed.walked_swizzles(QUERIES_FIRST, dtype, block_k, blocks) if family.places_on_role
                   else {})}
    streams = walk_streams(family, blocks, hooked, stages, consumers, swizzles, QUERIES_FIRST)
    return scoped, streams, after


def _dq_step(walk: _Backward, operands: tuple, stats: tuple, coords_of, params_of, whole, share, tile, index,
             slots, rows, accumulators, *, masked: bool | None = None):
    """Accumulate dQ (and accurate keyed sums) and row sums for key tile `index`."""
    q, do = operands
    peak, prior, anchor, delta, chosen = stats
    family, tiles, empty = walk.program.family, walk.program.tiles, jnp.zeros((), jnp.float32)
    shape = (tiles.block_q, tiles.block_k)
    k_slot = slots["keys"]
    k_first = (index if tile is None else tile(index)) * tiles.block_k
    # S and dP issued together, each read as its own completes (`Issuer.summed_together`).
    s, dp = (read() for read in family.summed_together(
        (shape, shape), (lambda acc: family.products(acc, q, k_slot.transpose((1, 0))),
                         lambda acc: family.products(acc, do, slots["values"].transpose((1, 0))))))
    slots.release("values")
    params = params_of(s, k_first=k_first, slots=slots)
    residual, mass, grads, weighed, keyed_mass, keyed_shift = rows
    # dQ's and the keyed sums' places stay empty: their products go to the accumulators.
    sums = gradient.DqSums(empty, residual, mass, grads, weighed, empty, keyed_mass, keyed_shift)

    def issued(*, masked_step: bool):
        # A tile every query sees whole (`masked_step` False) takes no mask; the row sums and the parts are
        # taken where the mask is read (`gradient.pulled`).
        # Its places stay tiled on register-budgeted GPUs (`masked is None`), since scalar vector broadcasts
        # add latency without lowering register pressure. Only the segmented TPU walk (`masked is not None`)
        # passes `read` to skip unneeded coordinate tiles.
        coords = (coords_of(k_first) if masked is None
                  else coords_of(k_first, read=walk.places_read(masked=masked_step)))
        exponentials, _, cotangents, slopes, seen = _scores(
            walk, coords, params, s, dp, peak, prior, anchor, delta, chosen, masked=masked_step)
        lanes = lane_partials(family)
        terms, parts, keyed = gradient.dq_issued(
            sums, exponentials, cotangents, slopes, seen, k_slot.dtype, prior, scale=walk.grad_scale,
            kinds=walk.kinds, summed=walk.summed, accurate=walk.accurate, rows=True,
            row_sum=gradient.row_summed if lanes is None else functools.partial(lanes_summed, lanes=lanes))
        row_sums = (terms.residual, terms.mass, terms.grads, terms.weighed, terms.keyed_mass,
                    terms.keyed_shift)
        return row_sums, parts, keyed
    # one warpgroup accumulator, the first empty, faults on an H100 under jax 0.11.2); segmented on TPU mxu.
    if masked is None:
        rows, scaled, keyed = lax.cond(whole(index), functools.partial(issued, masked_step=False),
                                       functools.partial(issued, masked_step=True))
    else:
        rows, scaled, keyed = issued(masked_step=masked)
    dq_acc, *keyed_accs = accumulators
    # dQ's parts formed past the choice, as each product is issued (`algebra.formed_parts`): the choice's
    parts = algebra.formed_parts(scaled, k_slot.dtype, accurate=walk.accurate, rows=True)
    # dQ's (and the keyed sums') products against the program's share of the keys' columns (`share`).
    k_columns = k_slot.at[:, pl.ds(*share)]
    dq_acc = issued_into(family, dq_acc, parts, k_columns, walk.interpret)
    if keyed is None:
        return rows, (dq_acc,)
    factor, keyed_parts = keyed
    if factor is None:
        keyed_acc = issued_into(family, keyed_accs[0], keyed_parts, k_columns, walk.interpret)
    elif k_slot.dtype == jnp.float16:
        # fp16's parts scaled (`product.Scaled`): the keyed sums rescaled by their row factor first, the
        # tile's products then restored into them (`issued_into`).
        keyed_acc = family.rescaled_products(keyed_accs[0], functools.partial(algebra.rescale, alpha=factor),
                                             (), k_columns, walk.interpret)
        keyed_acc = issued_into(family, keyed_acc, keyed_parts, k_columns, walk.interpret)
    else:
        # The keyed sums rescaled by their row factor, then the tile's products added in place.
        keyed_acc = family.rescaled_products(keyed_accs[0], functools.partial(algebra.rescale, alpha=factor),
                                             keyed_parts, k_columns, walk.interpret)
    return rows, (dq_acc, keyed_acc)


def lane_partials(family: mosaic.Family) -> int | None:
    """The lanes a dQ walk's row sums (`gradient.DqSums.residual`, `mass`) stay apart over across its steps:
    a TPU core's (a family budgeting no registers), its tile's blocks of whole lanes added on its vector
    units each step (`lanes_summed`), their lanes summed once past the walk, where a sum across a tile's
    lanes each step held its walk on its cross-lane unit; None elsewhere, each step's row summed whole."""
    return None if family.budgets_registers else family.column_unit(jnp.float32)


def lanes_summed(values: jax.Array, *, lanes: int) -> jax.Array:
    """`values`' sums along their keys in `lanes` partials (`lane_partials`): their blocks of `lanes` keys
    added in order."""
    keys = values.shape[-1]
    if keys % lanes:
        raise ValueError(f"a tile of {keys} keys sums in no whole blocks of {lanes} lanes")
    return functools.reduce(operator.add, (values[..., at:at + lanes] for at in range(0, keys, lanes)))


QUERIES_FIRST = (mosaic.Product("keys", placed.SCORES, "queries", transposed=True, ahead=True),
                 mosaic.Product("values", placed.COTANGENTS, "douts", transposed=True, ahead=True),
                 mosaic.Product("keys", placed.DQ, placed.COTANGENTS, accumulate=True))


def _placed_dq_step(walk: _Backward, stats: tuple, coords_of, params_of, tile, index, slots, rows,
                    accumulators):
    """Placed-role queries-first dQ consumer step over `PART`-wide TMEM slices, its hook's parameters read a
    slice's keys at a time (`_score_params`), their slopes summed in its rows (`gradient.dq_issued`)."""
    family, tiles, empty = placed.walked(walk.program.family), walk.program.tiles, jnp.zeros((), jnp.float32)
    peak, prior, anchor, delta, chosen = stats
    k_first = (index if tile is None else tile(index)) * tiles.block_k
    scores, cotangents = family.awaited(slots)
    pulled = family.turn_of(placed.COTANGENTS, slots.turn, narrowed=True)
    residual, mass, grads, weighed, keyed_mass, keyed_shift = rows
    for first in range(0, tiles.block_k, placed.PART):
        s = family.read(scores, first=first, columns=placed.PART, layout=mosaic_sm100.TMEM)
        dp = family.read(cotangents, first=first, columns=placed.PART, layout=mosaic_sm100.TMEM)
        coords = coords_of(k_first + first, shape=(tiles.block_q, placed.PART))
        params = params_of(s, k_first=k_first + first)
        exponentials, _, scored, slopes, seen = _scores(walk, coords, params, s, dp, peak, prior, anchor,
                                                        delta, chosen, masked=True)
        sums = gradient.DqSums(empty, residual, mass, grads, weighed, empty, keyed_mass, keyed_shift)
        terms, part, _ = gradient.dq_issued(sums, exponentials, scored, slopes, seen, pulled.dtype, prior,
                                            scale=walk.grad_scale, kinds=walk.kinds, summed=walk.summed,
                                            accurate=False, rows=True)
        residual, mass, grads, weighed = terms.residual, terms.mass, terms.grads, terms.weighed
        keyed_mass, keyed_shift = terms.keyed_mass, terms.keyed_shift
        (narrowed,) = algebra.formed_parts(part, pulled.dtype, accurate=False, rows=True)
        family.write(pulled, mosaic.unscaled_part(narrowed), first=first)
    family.given(slots)
    return (residual, mass, grads, weighed, keyed_mass, keyed_shift), accumulators


def _dq_launch(query, key, value, dout, peak, prior, anchor, delta, key_index, spans: _Spans | None,
               score_params: tuple, drop: Dropout | None, *, walk: _Backward,
               query_rotary: tuple | None = None):
    """Launch `_dq_columns` across `walk.program.tiles.columns` and join column shares."""
    return column_launches(
        walk.program.tiles.columns, (query.shape[-1],), DQ_KERNEL,
        lambda shares, name: _dq_columns(query, key, value, dout, peak, prior, anchor, delta, key_index,
                                         spans, score_params, drop, query_rotary, walk=walk, share=shares[0],
                                         name=name))


@tuning.lowered_once(("walk", "share", "name"))
def _dq_columns(query, key, value, dout, peak, prior, anchor, delta, key_index, spans: _Spans | None,
                score_params: tuple, drop: Dropout | None, query_rotary: tuple | None, *, walk: _Backward,
                share: tuple[int, int], name: str):
    """Unfinished dQ sums over key tiles (`gradient.dq_issued`), optional accurate `DqSums.keyed`, and rows
    for `dq_finish`, over column `share` `(first, count)`."""
    batch, queries, heads, width = query.shape
    kv_heads, value_width = key.shape[2], value.shape[-1]
    program, consumers, kinds, family = walk.program, walk.consumers, walk.kinds, walk.program.family
    block_q, block_k = program.tiles.block_q, program.tiles.block_k
    pair, summed = consumers * block_q, walk.summed
    mass_only = walk.query_only and not walk.accurate
    rows_count = 1 if mass_only else len(DQ_ROWS) + 2 * sum(summed)
    leaves, treedef = jax.tree.flatten((spans, score_params, drop, query_rotary))
    group = heads // kv_heads
    grid, grid_names = launch_grid(
        family, heads, batch, queries // pair, "q_tiles", causal=walk.spec.form == "causal",
        working_bytes=kv_working_bytes(key.shape[1], width, value_width, key.dtype, value.dtype, group=group),
        unit=group)

    def body(*refs, streams, after=None):
        (q_ref, k_ref, v_ref, do_ref, peak_ref, prior_ref, anchor_ref, delta_ref, index_ref), refs = (
            refs[:9], refs[9:])
        (spans_of, score_refs, drop_of, q_rotary_refs), refs = (
            treedef.unflatten(refs[:len(leaves)]), refs[len(leaves):])
        dq_ref, refs = refs[0], refs[1:]
        keyed_ref, refs = (refs[0], refs[1:]) if walk.accurate else (None, refs)
        rows_ref, (q_smem, do_smem, *refs) = refs[0], refs[1:]
        out_smem, refs = (None, refs) if after is not None else (refs[0], refs[1:])
        row_smem, refs = (refs[0], refs[1:]) if family.stages_vectors else (None, refs)
        q_loaded, do_loaded, *relay = refs
        row, head, views, streams, pair_first, streamed = _query_program(
            program, streams, k_ref, v_ref, spans_of, score=(score_refs, kinds), heads=heads,
            kv_heads=kv_heads, queries=queries, consumers=consumers, grid=grid, grid_names=grid_names)

        def consumer(index):
            first = pair_first + index * block_q
            _query_tile_loaded(family, (q_ref, do_ref), (q_smem, do_smem), (q_loaded, do_loaded), (row, head),
                               first, index)
            stats = tuple(_rows(family, ref, row, head, first, block_q)
                          for ref in (peak_ref, prior_ref, anchor_ref, delta_ref, index_ref))
            lo, hi, whole, run, tile = program.reach(first, spans_of, row,
                                                     segments=not family.budgets_registers)
            nothing = family.zeros((block_q,))
            operands = family.held(q_smem.at[index]), family.held(do_smem.at[index])
            base_coords = functools.partial(
                _coords, family, spans_of, row, first,
                draw=None if drop_of is None else drop_of.draw(row, head))
            params_of = functools.partial(
                _score_params, family, score_refs, kinds, row, head, first,
                held=held_params(family, score_refs, kinds, row, head, first, block_q),
                streamed=riding(family, kinds, "keys"), at=(index * block_q, 0))
            relayed = _relayed(walk, relay, index)
            step = (functools.partial(_placed_dq_step, relayed, stats, base_coords, params_of, tile)
                    if family.places_on_role else functools.partial(
                        _dq_step, relayed, operands, stats,
                        functools.partial(base_coords, shape=(block_q, block_k)),
                        params_of, whole, share, tile))
            # The row sums its walk carries, a TPU core's in lane partials (`lane_partials`).
            lanes = lane_partials(family)
            summing = nothing if lanes is None else family.zeros((block_q, lanes))
            start = (summing, summing, (nothing,) * len(kinds), (nothing,) * len(kinds), nothing,
                     nothing + gradient.NO_SHIFT)
            if family.budgets_registers:
                run = None
            (residual, mass, grads, weighed, keyed_mass, keyed_shift), accumulated = family.walk_own(
                streams, views, (lo, hi), streamed, index,
                lambda streams, lo, hi, counted: walk_held(
                    family, streams, program.segmented(step, run, lo, hi), start,
                    ((block_q, share[1]),) * (2 if walk.accurate else 1),
                    walk.interpret, first=counted))
            dq, *keyed = accumulated
            dq = rotary_stored(family, dq, walk.query_rotary, q_rotary_refs, row, first,
                               share_first=share[0])
            if lanes is not None:
                residual, mass = residual.sum(axis=-1), mass.sum(axis=-1)
            rows = head_slice(family, row, head, pl.ds(first, block_q), dq_ref.dtype, width=dq.shape[1])
            written = [(dq, dq_ref.at[rows]),
                       *([] if keyed_ref is None else [(keyed[0], keyed_ref.at[rows])])]
            staged_after(after, out_smem, index,
                         lambda stage: family.stored(*zip(*written, strict=True), smem=stage))
            parts = dq_rows({"residual": residual, "mass": mass, "keyed_mass": keyed_mass,
                             "keyed_shift": keyed_shift}, grads, weighed, summed, mass_only=mass_only)
            family.stored(tuple(family.as_row(part) for part in parts),
                          tuple(rows_ref.at[place, row, head, pl.ds(first, block_q)]
                                for place in range(rows_count)),
                          smem=None if row_smem is None else row_smem.at[index])
        def issued(walked: placed.Tcgen05Walked) -> None:
            walked.issuing(streams, QUERIES_FIRST, *program.reach(pair_first, spans_of, row)[:2],
                           first=streamed[0], lefts=({"queries": q_smem.at[0], "douts": do_smem.at[0]},),
                           ready=(q_loaded.at[0], do_loaded.at[0]), shares={placed.DQ: share})
        scheduled_roles(family, consumers, consumer,
                        functools.partial(family.stream, streams, views, *streamed), issued)

    scoped, rings, after = _dq_allocations(family, program.tiles, width, value_width, query.dtype,
                                           program.stages, params=param_types(map(Side, score_params, kinds)),
                                           query_rotary=walk.query_rotary)
    products = placed_scratch(family, block_k, query.dtype, (), (share[1],))
    def entry(*refs):
        family.scoped(functools.partial(body, *refs), *scoped, streams=rings, after_walks=tuple(after),
                      **products)
    rows, positions, heads_of = (outputs.axis(query, index) for index in range(3))
    sums = outputs.output(jnp.float32, *head_slice(family, rows, heads_of, positions, jnp.float32),
                          column_share(query, share[1]))
    stats_shape = outputs.output(jnp.float32, rows_count, rows, heads_of, positions)
    out_type = (sums, sums, stats_shape) if walk.accurate else (sums, stats_shape)
    # Its logits' and dP's products, then dQ's share of the keys' columns in each of its cotangents' parts
    # (`algebra.formed_parts`) and an accurate walk's keyed sums' (`gradient.dq_issued`) against the same.
    against_keys = algebra.formed_part_count(key.dtype, accurate=walk.accurate) + (1 if walk.accurate else 0)
    launch = walk.kernel(
        entry, query, out_type=out_type, grid=grid, grid_names=grid_names, name=name, widths=share[1],
        issued=width + value_width + share[1] * against_keys,
        # Its walk's tensor memory where placed on a role, as `MosaicBackward` plans it (`_LaunchScope.tmem`).
        tmem=family.product_columns(products.get("products")),
        tile_walk=TileWalk((queries, key.shape[1]), (block_q, block_k), consumers,
                           common=family.feeds_itself))
    query, key, value, dout = (head_layout(family, arr) for arr in (query, key, value, dout))
    out = launch(query, key, value, dout, peak, prior, anchor, delta, key_index, *leaves)
    dq, keyed, rows = out if walk.accurate else (out[0], None, out[1])
    return (head_unlayout(family, dq, heads), None if keyed is None else head_unlayout(family, keyed, heads),
            rows)
