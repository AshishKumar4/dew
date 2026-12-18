"""The WY representation's backward on the recurrence mainloop (fla's prepare_wy_repr_bwd, the delta rule's
fast backward, `mainloop_backward.kept_backward`): the system's and values' gradients a chunk and value head
at a time (`_system_back`), then the keys' a key block of a chunk and key head at a time, a key head's value
heads summed in shared memory and the queries and keys launch's sums added, finished once (`_keys_back`),
the queries' finished beside them where it takes them (`_finishes_queries`)."""

import functools
from typing import Any

import jax.numpy as jnp
from jax.experimental import pallas as pl

from dew.nn.kernels import recurrence_algebra as algebra
from dew.nn.kernels.templates import mosaic, stores
from dew.nn.kernels.templates.operands import Issuer
from dew.nn.kernels.templates.recurrence.mainloop import (
    Call,
    Held,
    Operand,
    block_stored,
    chunk_liveness,
    column_tile,
    f32,
    finished_form,
    fp32_operand,
    held_tile,
    issuing,
    launch_kernel,
    lowered_once,
    masks,
    plain_memory,
    product_fragments,
    product_results,
    staging_tiles,
    stream_blocks,
    stream_tile,
    stream_views,
    summed_into,
    summed_issuer,
    summed_memory,
    summing_staging,
    walked_once,
)
from dew.nn.kernels.templates.recurrence.token_outputs import TokenLaid
from dew.nn.kernels.templates.resources import largest_live_set


@lowered_once
def _system_back(a, k, v, dw, du, prefix: tuple, beta, taken, call: Call):
    """`(dL [R, HV * C], dv [R, HV * Dv])` as `call.held` and `dbeta [HV, R]` fp32: the WY representation's
    backward's system and values parts a chunk and value head at a time (fla's prepare_wy_repr_bwd's,
    `algebra.system_gradient`, `algebra.values_gradient`) from `w`'s and `u`'s gradients `dw`, `du`
    (`call.held`) and the inverse `a` less its unit diagonal (`_solved`'s): the system's gradient, which
    `_keys_back` takes, then the values' gradient and beta's through `u` from the inverse, values and `du` the
    launch streamed for the system's, read once. Apart from `_keys_back`, whose tiles beside these a thread's
    registers do not hold."""
    call = issuing(call, _system_back)
    chunk, vb = call.chunk, call.value_block
    width, value_width, family = call.width, call.value_width, call.family
    held, given = call.held, call.given
    # The square's operand and a value tile's, each shape's tile one (a chunk as wide as a value tile): the
    # keys and values the inverse's gradient takes are read as they are streamed.
    shapes = (chunk, chunk), (chunk, vb)
    staged = list(dict.fromkeys(shapes))

    def program(at, a_ref, k_ref, v_ref, dw_ref, du_ref, *refs, streams, staging, landing):
        limbs = call.prefix_limbs
        prefix_refs, (beta_ref, *refs) = refs[:limbs], refs[limbs:]
        # The prefix and beta read as a row's vectors and again as a column's, each from an operand of its
        # own: one ref loaded in both layouts is refused by a cp.async family's layout inference (an A100's).
        column_refs, (beta_column_ref, _taken_ref, dl_ref, dv_ref, dbeta_ref) = refs[:limbs], refs[limbs:]
        n, h = at["chunks"], at["heads"]
        row, span = n * chunk, pl.ds(n * chunk, chunk)
        square, valued = (staging[staged.index(shape)] for shape in shapes)
        views = stream_views(lower=held.views(a_ref, row, chunk, h * chunk, chunk),
                             keys=given.views(k_ref, row, chunk, h // call.group * width, width),
                             values=given.views(v_ref, row, chunk, h * value_width, value_width),
                             w_grads=held.views(dw_ref, row, chunk, h * width, width),
                             u_grads=held.views(du_ref, row, chunk, h * value_width, value_width))

        def step(index, slots, carry, accumulators):
            del index

            column = functools.partial(column_tile, call, slots)
            value_column = functools.partial(column, width=vb)

            beta = family.rows_of(beta_ref.at[h, span])
            lower = stream_tile(slots, "lower", held)
            issue = Issuer(call, {"inverse_t": square, "inverse_l": square})
            d_l = algebra.system_gradient(
                lower, functools.partial(column, "keys", given),
                width // call.block, functools.partial(value_column, "values", given), value_width // vb,
                functools.partial(column, "w_grads", held), functools.partial(value_column, "u_grads", held),
                beta, tuple(family.rows_of(ref.at[h, span]) for ref in prefix_refs), held.dtype, issue,
                issue.summed_together, laid=tuple(family.columns_of(ref.at[h, span]) for ref in column_refs),
                laid_beta=family.columns_of(beta_column_ref.at[h, span]), plain=call.plain_decays)
            held.store(dl_ref, d_l, row, chunk, h * chunk, chunk, family=family, smem=landing["square"])
            stored = block_stored(call, dv_ref, row, h * value_width, landing["block"], width=vb)
            family.vector_written(dbeta_ref.at[h, span], algebra.values_gradient(
                lower, functools.partial(value_column, "values", given), value_width // vb,
                functools.partial(value_column, "u_grads", held), beta, held.dtype,
                Issuer(call, {"inverse_t": valued}), emit=stored))
            return carry, accumulators

        return mosaic.Walk(views, step)

    tiles = stream_blocks(lower=((chunk, chunk), held), keys=((chunk, width), given),
                          values=((chunk, value_width), given), w_grads=((chunk, width), held),
                          u_grads=((chunk, value_width), held))
    # The weighted keys' and values' products into the inverse's gradient, its products through it, and the
    # inverse's product into each value block's gradient: the model's.
    model = 2 * chunk * chunk * (width + 2 * value_width + 2 * chunk)
    # Where products overlap (warpgroup MMA's), the values' phase holds the write gates' and their gradient's
    # rows, and past two value blocks the next block's values loaded beside them (unstated, wide values
    # claim a residency whose cap spills).
    overlapping = ((held_tile(call.given, chunk, vb) if value_width // vb > 2 else []) + [f32(chunk, 4)] * 2
                   if call.family.products_overlap else [])
    held_tiles = Held(phases=(
        # In turn: the weights' and the values' gradients against the keys and values read transposed as
        # streamed, each sum its own accumulator ('inverse_dx', 'inverse_du'); then the masked gradient
        # against the inverse read transposed and the inverse read transposed against its product
        # ('inverse_l', 'inverse_t'; `algebra.system_gradient`).
        [f32(chunk, chunk)] * 2
        + largest_live_set(
            product_fragments(call, (held, chunk, call.block), (held, call.block, chunk),
                              rhs_transposed=True),
            product_fragments(call, (held, chunk, call.value_block), (held, call.value_block, chunk),
                              rhs_transposed=True)),
        # The adjoint's (`_wy_inverse_adjoint`): each product's fp32 sum beside the narrow one it read, then
        # its result beside the pairs' decays; four fp32 squares counted here overstate the need and refuse
        # the launch at every value block (row 13064).
        [f32(chunk, chunk)] * 2 + held_tile(held, chunk, chunk) + masks(chunk, chunk)
        + largest_live_set(
            product_fragments(call, (held, chunk, chunk), (held, chunk, chunk), rhs_transposed=True,
                              lhs_staged=True),
            product_fragments(call, (held, chunk, chunk), (held, chunk, chunk), rhs_staged=True)),
        # A value block's gradient in fp32 and narrow, the inverse read transposed against it ('inverse_t',
        # `algebra.values_gradient`), and the values in fp32.
        [f32(chunk, vb)] * 3 + held_tile(held, chunk, vb) + overlapping
        + product_fragments(call, (held, chunk, chunk), (held, chunk, vb))))
    out_type = (held.shape(call.heads * chunk), held.shape(call.heads * value_width),
                TokenLaid((call.heads, call.rows)))
    return launch_kernel(program, call, rows=1, out_type=out_type, grid=(call.chunks, call.heads),
                         grid_names=("chunks", "heads"), blocks=tiles, stages=1,
                         live=chunk_liveness(7 + 2 * len(prefix)), steps=1, model=model, held=held_tiles,
                         staging=staging_tiles(call.family, held, *staged), together=(chunk,) * 2,
                         landing={"square": held.landing(chunk, chunk), "block": held.landing(chunk, vb)})(
        a, k, v, dw, du, *prefix, beta, *prefix, beta, taken)


@lowered_once
def _keys_back(a, k, dw, dl, prefix: tuple, beta, taken, call: Call, summed, reads=None, queries=None):
    """`dk [R, H * Dk]` finished (`finished_form`: in the operands' dtype, the backward's keys' gradient) and
    `(dbeta, after, decay [blocks, HV, R])` fp32: the WY representation's backward's keys' part a key block of
    a chunk and key head at a time, a step each of its value heads (`algebra.keys_gradient`), given the
    system's gradient `dl` (`_system_back`'s): the keys' gradient through `w` and through the system, summed
    over the key head's value heads in fp32 in shared memory (`_keys_summed`) and added to the queries and
    keys launch's (`summed` `[R, H * Dk]` fp32, `_query_key`'s), stored once; beta's through both, the decay's
    range terms through `w`, and its gradient from the pair terms (`algebra.summed_pairs`, in the launch),
    each a key block's and value head's, which `gradients` sums (each linear in its block's terms). Each
    value head's keys' gradient stored apart (`[R, HV * Dk]`) took an XLA pass summing a key head's and adding
    the queries and keys launch's, the 27B gated delta net's 34 us on an H100. A program takes one key block:
    a program walking a chunk's key blocks holds each block's operand fragments across the walk, past 255
    registers. Under reads of their own (`reads` `[R, H * Dk]`, `recurrence.Hooks.erase` 'read'), `(dk,
    dreads, dbeta, after, decay)`: the keys' gradient through the system's columns alone, the reads' through
    `w` and its rows (`algebra.keys_gradient`'s `reads`), their key block streamed beside the keys' and summed
    alike. Its key block the call's, or narrower where a compile found it spilling (`Call.key_block`,
    `Tiles.keys`). Given the queries and keys launch's fp32 queries' gradient (`queries` `[R, H * Dk]`,
    `_finishes_queries`), the queries' finished beside the keys' and returned after theirs (`_keys_summed`).
    """
    chunk, block = call.chunk, call.key_block("recurrence_keys_back")
    width, family, group = call.width, call.family, call.group
    held, given, finished = call.held, call.given, finished_form(call, once=True)
    reading, finishing = reads is not None, queries is not None
    kinds = ("keys", "reads") if reading else ("keys",)
    # Its sums stored through the products' key block tile, which holds their finished form, else each
    # through its own tile, laid as its family's stores copy it (`_keys_summed`).
    lands = finished.stored == held.stored
    assert lands or not finishing, (finished, held)

    def program(at, a_ref, k_ref, dw_ref, dl_ref, *refs, streams, staging, landing):
        del landing
        prefix_refs, (beta_ref, _taken_ref, *refs) = refs[:len(prefix)], refs[len(prefix):]
        reads_ref, refs = (refs[0], refs[1:]) if reading else (None, refs)
        summed_ref, *refs = refs
        queries_ref, refs = (refs[0], refs[1:]) if finishing else (None, refs)
        outs, refs = refs[:len(kinds)], refs[len(kinds):]
        queries_out, (dbeta_ref, *decay_refs) = (refs[0], refs[1:]) if finishing else (None, refs)
        after_ref, decay_ref = decay_refs if call.decayed else (None, None)
        c, n, keyed = at["blocks"], at["chunks"], at["heads"]
        row, span, first = n * chunk, pl.ds(n * chunk, chunk), keyed * group
        # The step's squares and, where a chunk is wider than a key block, a block's apart: the products'
        # operands in registers (the rest are streamed); the decay's pair sums', the key head's sums last.
        sums: dict[str, Any] = dict(zip(kinds, staging[-len(kinds):], strict=True))
        square, *rest = staging[:-len(kinds)]
        blocked, summing = (rest[0], rest[1:]) if chunk != block else (square, rest)
        column = keyed * width + c * block
        views, once = _keys_views(call, (a_ref, dl_ref, dw_ref, k_ref, reads_ref, summed_ref), row=row,
                                  first=first, column=column, key_column=c * block)

        def zeroed():
            # In the accumulator's layout, as the walk adds into them: a splat stores into no tiled staging.
            for tile in sums.values():
                family.written(tile, family.as_tile(family.zeros((chunk, block))), optimized=False)

        def step(index, slots, carry, accumulators):
            h = first + index

            rowed = tuple(family.rows_of(ref.at[h, span]) for ref in prefix_refs)
            beta = family.rows_of(beta_ref.at[h, span])
            # Finish the system's pair reduction before forming the row gradients: no decay term
            # or key gradient needs to stay in registers across the three-part triangle product.
            system = stream_tile(slots, 'system', held)
            key = stream_tile(slots, 'keys', given)
            issue = Issuer(call, {"inverse_t": blocked, "keys_dlt": square})
            if decay_ref is not None:
                rows = stream_tile(slots, 'reads', given) if reading else key
                pairs = algebra.key_decay_pairs(system, key, rows, beta, issue)
                summed, columns = summed_issuer(tuple(summing), call)
                call.family.vector_written(decay_ref.at[c, h, span],
                                           algebra.summed_pairs(pairs, summed, columns))
            d_beta, after = algebra.keys_gradient(
                stream_tile(slots, "lower", held), key, stream_tile(slots, "w_grads", held), system, beta,
                rowed, held.dtype, issue, emit=lambda kind, grad: summed_into(call, sums[kind], grad),
                reads=stream_tile(slots, "reads", given) if reading else None, decayed=call.decayed,
                plain=call.plain_decays)
            call.family.vector_written(dbeta_ref.at[c, h, span], d_beta)
            if after_ref is not None and after is not None:
                call.family.vector_written(after_ref.at[c, h, span], after)

            @pl.when(index == group - 1)
            def _():
                # Stored through the products' key block tile, free at the walk's end, where it holds the
                # finished form, else through each sum's own tile: no landing tile of its own.
                _keys_summed(call, sums, slots, dict(zip(kinds, outs, strict=True)), row, column, block,
                             blocked[0] if lands else None,
                             queries=(queries_ref, queries_out) if finishing else None)

            return carry, accumulators

        return mosaic.Walk(views, step, steps=group, prologue=zeroed, once=once)

    tiles = stream_blocks(lower=((chunk, chunk), held), keys=((chunk, block), given),
                          w_grads=((chunk, block), held), system=((chunk, chunk), held),
                          summed=((chunk, block), fp32_operand(call)),
                          **({"reads": ((chunk, block), given)} if reading else {}))
    blocks = width // block
    terms = TokenLaid((blocks, call.heads, call.rows))
    out_type = (*(finished.shape(call.heads // group * width),) * (len(kinds) + finishing), terms,
                *((terms, terms) * call.decayed))
    # A value head's key block's products through `w` and the system, and (where decayed) its keys' own pairs.
    model = 2 * chunk * chunk * ((3 + call.decayed) * block) * group
    # A chunk and key head's key blocks adjacent in the launch's order (its last axis the fastest), each
    # reading its value heads' inverse and system gradient whole, the block after its first while L2 holds
    # them (`_query_key`'s order).
    grid, (streamed, once) = (call.chunks, call.heads // group, blocks), walked_once(call, tiles, _KEYED)
    # Each kind's sum at its fragments' swizzle (`summed_memory`) where it lands through the products' tile,
    # else plain, as a family copying rows out of it reads it (`_keys_summed`).
    sum_tile = (summed_memory(call.family, (chunk, block)) if lands
                else plain_memory(call.family, (chunk, block), jnp.float32))
    return launch_kernel(program, call, rows=1, out_type=out_type, grid=grid,
                         grid_names=("chunks", "heads", "blocks"), blocks=streamed, once=once or None,
                         stages=_keys_stages(call), live=chunk_liveness(5 + len(prefix)), steps=group,
                         model=model, held=_keys_back_held(call, block, reading),
                         staging=(staging_tiles(call.family, held,
                                                *dict.fromkeys(((chunk, chunk), (chunk, block))))
                                  + (summing_staging(call) if call.decayed else ())
                                  + (sum_tile,) * len(kinds)),
                         block=block)(
        a, k, dw, dl, *prefix, beta, taken, *(() if reads is None else (reads,)),
        summed.astype(jnp.float32), *(() if queries is None else (queries.astype(jnp.float32),)))


def _finishes_queries(call: Call, dq) -> bool:
    """Whether `_keys_back` finishes the queries' gradient `dq` beside the keys' (`_keys_summed`): where `dq`
    is fp32 (`_query_key_summed`'s under the delta rule, which adds to the keys' sums alone) and the keys'
    finished form is narrower and lands through the products' tile (`finished_form`). Rounded by XLA after,
    it took a pass of its own: a B200's packed 32k-token Qwen3-Next layer's training, 53 us of its 5.95 ms."""
    finished = finished_form(call, once=True)
    return (jnp.dtype(dq.dtype) == jnp.float32 and jnp.dtype(finished.stored) != jnp.float32
            and finished.stored == call.held.stored)


def _keys_stages(call: Call) -> int | tuple[int, int]:
    """The depth of `_keys_back`'s walk over its key head's value heads: the next head's blocks in flight
    beside the products where a TMA copy moves each (`Transport.loads_ahead` one), one head's at a time where
    its consumers' threads issue cp.async's copies between their products (`loads_ahead` past one): two in
    flight took the last of an A100's registers, its keys launch at a 64-wide key block spilling at 255
    where one held at 251 to 253 (Qwen3-Next's and Qwen3.5-27B's gated delta nets, a 192-wide value head)."""
    return (1, min(2, call.group)) if call.family.loads_ahead == 1 else 1


_KEYED = ("keys", "reads", "summed")
"""`_keys_back`'s streams of its key head's key block, which every value head's step reads alike: its keys,
its reads and the queries and keys launch's keys' gradient (`_keys_views`), loaded once a walk where its
family walks them (`walked_once`), else again a step."""


def _keys_views(call: Call, refs: tuple, *, row, first, column, key_column) -> tuple[dict, dict]:
    """`_keys_back`'s streams' views (`stream_views`) for a program's key block of chunk rows from `row`, its
    key head's first value head `first`, its keys' and the summed gradient's columns from `column`: step `i`
    the key head's `i`-th value head's inverse, system gradient (a chunk's columns a head) and weights'
    gradient (a value head's key block, `key_column` into it), the key head's keys, reads and summed keys'
    gradient alike each step (`_KEYED`), as those streamed and those loaded once (`walked_once`)."""
    chunk, width, block, group = call.chunk, call.width, call.key_block("recurrence_keys_back"), call.group
    held, given = call.held, call.given
    a_ref, dl_ref, dw_ref, k_ref, reads_ref, summed_ref = refs
    views = {**stream_views(lambda i: (0, i),
                            lower=held.views(a_ref, row, chunk, first * chunk, group * chunk),
                            system=held.views(dl_ref, row, chunk, first * chunk, group * chunk)),
             **stream_views(lambda i: (0, i * (width // block)),
                            w_grads=held.views(dw_ref, row, chunk, first * width + key_column,
                                               (group - 1) * width + block)),
             **stream_views(lambda i: (0, 0),
                            keys=given.views(k_ref, row, chunk, column, block),
                            summed=fp32_operand(call).views(summed_ref, row, chunk, column, block),
                            **({"reads": given.views(reads_ref, row, chunk, column, block)}
                               if reads_ref is not None else {}))}
    return walked_once(call, views, _KEYED)


def _keys_summed(call: Call, sums: dict, slots, outs: dict, row, column, block: int, landed, *,
                 queries: tuple | None = None) -> None:
    """`_keys_back`'s key head's sums over its value heads (`sums`, fp32 tiles in shared memory, by kind),
    the keys' with the queries and keys launch's keys' gradient added (the walk's `summed` slot), each stored
    once to `outs[kind]` in its finished form (`finished_form`), through `landed` in turn (`Family.stored`
    waits out the last one's read of it), or where None through its sum's own tile: a landing tile beside the
    sums' passed an fp32 call's keys launch's addresses past a thread's registers on an H100. A sum's own
    tile lies plainly (`plain_memory`), its parts written back as they lie, as the walk adds into it
    (`summed_into`): no optimized transfer takes the warpgroup's layout into an unswizzled tile, and an
    fp32 call's keys launch did not lower on an H100. With `queries` (`(given, out)`: the queries and keys
    launch's fp32 queries' gradient and its finished output, `_finishes_queries`), the key block's queries'
    read from global memory in the accumulator's layout and stored finished through `landed` after them."""
    family, finished = call.family, finished_form(call, once=True)
    added = {"keys": stream_tile(slots, "summed", fp32_operand(call)).value()}
    for kind, tile in sums.items():
        value = family.tile_of(tile) + added[kind] if kind in added else family.tile_of(tile)
        views = finished.views(outs[kind], row, call.chunk, column, block)
        if landed is None:
            # Each piece's write as it lies, ordered within the store's own barriers where the family's
            # store orders it (`Family.stage_output`'s `ordered`), its own Pallas's where not (cp.async's).
            written = [functools.partial(family.stage_output, piece, ordered=True, optimized=False)
                       for piece in finished.pieces(value)]
            family.stored([stores.StagedWriter(write, ordered=True) for write in written], views, smem=tile)
        else:
            family.stored(finished.pieces(value), views, smem=landed)
    if queries is not None:
        given, out = queries
        value = family.tile_of(given.at[pl.ds(row, call.chunk), pl.ds(column, block)])
        family.stored(finished.pieces(value), finished.views(out, row, call.chunk, column, block),
                      smem=landed)


def _keys_back_held(call: Call, block: int, reading: bool) -> Held:
    """`_keys_back`'s consumer thread at key block `block`: the system's gradient narrow and scaled by beta
    beside the key block's terms: through `w`, the keys in fp32, the product being issued and the sum it joins
    (`algebra.keys_gradient`: each term dies as the next forms); then its keys' own pairs, the pair terms, and
    the pairs' sums' masks and product; at its last value head its sums and the summed keys' gradient read
    for their store (`_keys_summed`). In turn (`algebra.keys_gradient`): the inverse read transposed against
    the weights' gradient ('inverse_t'), the system's gradient and its transpose against the keys ('keys_dl',
    'keys_dlt'). Under reads of their own a block's reads in fp32 beside its keys; the reads' gradient and the
    keys' are summed in turn, neither beside the other."""
    chunk, held = call.chunk, call.held
    keyed = largest_live_set(
        product_fragments(call, (held, chunk, chunk), (held, chunk, block)),
        product_fragments(call, (held, chunk, chunk), (call.given, chunk, block)))
    apart = [f32(chunk, block)] * reading
    first_phase = held_tile(held, chunk, chunk) * 2 + [f32(chunk, block)] * 4 + apart + keyed
    pair_phase = held_tile(held, chunk, chunk) + [f32(chunk, chunk)] * 4 + masks(chunk, chunk)
    stored = [f32(chunk, block)] * 2
    if held.parts > 1 and product_results(call) == "registers":
        # An fp32 call's on warpgroup MMA (without these, its stated registers short of its need): its row
        # outputs kept beside the gradient's phase, and the pair sums' three-part operand, its exact bf16
        # triangle and their partial sums.
        rows = f32(chunk, 4)
        first_phase = first_phase + [rows] * (2 + 2 * call.decayed)
        pair_phase = (held_tile(Operand(call.rows, 3, jnp.dtype(jnp.float32)), chunk, chunk)
                      + held_tile(Operand(call.rows, 1, jnp.dtype(jnp.bfloat16)), chunk, chunk)
                      + [f32(chunk, chunk)] * 4 + masks(chunk, chunk) + [rows] * 2)
    return Held(phases=(first_phase, pair_phase, stored) if call.decayed else (first_phase, stored))
