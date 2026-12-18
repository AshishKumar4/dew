"""The recurrence template's states launch (`_states`): each sequence's chunks walked in order, each chunk's
memory decayed and written from its keys and values (the delta rule's corrected values its own), the memory
entering each chunk stored for the output and backward launches, the last one leaving it; on the mainloop's
machinery (`mainloop`: its call, its walk, its streams and its launch)."""

import dataclasses
import functools
import math
from collections.abc import Callable

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

from dew.nn.kernels import recurrence_algebra as algebra
from dew.nn.kernels.templates import corrections, mosaic_sm100, operands, product
from dew.nn.kernels.templates.operands import Issuer
from dew.nn.kernels.templates.recurrence.mainloop import (
    Call,
    Held,
    Laying,
    Operand,
    Tiles,
    Walk,
    column_sums,
    column_sums_scratch,
    f32,
    final_memory_landing,
    held_tile,
    launch_kernel,
    lowered_once,
    memory_walking,
    product_fragments,
    program_walks,
    role_tiles,
    sequence_walk,
    staging_tiles,
    stored_unless,
    stream_blocks,
    stream_tile,
    stream_views,
    table_held,
    walk_lanes,
    walked_live,
)
from dew.nn.kernels.templates.recurrence.state_checkpoint import memory_landing, memory_parts, step_stored
from dew.nn.kernels.templates.recurrence.table import (
    Table,
    program_refs,
    stored_split,
    table_landing,
    table_stored,
    taken_by,
    turn_load_scale,
)
from dew.nn.kernels.templates.recurrence.token_outputs import TokenLaid
from dew.nn.kernels.templates.resources import largest_live_set


def _write_staging(call: Call, bv: int) -> tuple:
    """A walk's staged right operands of its memory's prediction ('corrected': a key slice of the memory
    `[block, bv]`) and of its write ('write': the gated values `[C, bv]`, or the gated keys `[C, block]`
    in their form (`Call.write_keys`) where the gate takes the keys' side, which no prediction reads): one
    tile where they are one shape."""
    if call.gated_keys:
        return staging_tiles(call.family, call.write_keys, (call.pair, call.block))
    return staging_tiles(call.family, call.held, *dict.fromkeys(((call.block, bv), (call.chunk, bv))))


def _prefetched(call: Call, prefix: tuple, beta_ref, head, n) -> tuple:
    """A head's scalar prefix and write gates for each block and for each state slice."""
    chunk, pair, family = call.chunk, call.pair, call.family
    last = n * chunk + chunk - 1
    spans = [pl.ds(n * chunk + b * pair, pair) for b in range(call.pair_blocks)]
    ends, memory = (tuple(jnp.full((rows,), family.entry_of(ref.at[head], last)) for ref in prefix)
                    for rows in (pair, call.block))
    rows = tuple(tuple(family.rows_of(ref.at[head, span]) for ref in prefix) for span in spans)
    betas = None if beta_ref is None else tuple(family.rows_of(beta_ref.at[head, span]) for span in spans)
    return ends, rows, betas, memory


def _prefetched_ends(call: Call, prefix: tuple, head, n) -> tuple:
    """`_states`' chunk `n`'s prefix under a decay a key dimension: its last token's halves for each key
    slice, as the memory's rows' vectors (`Call.block`: the memory's decay across the chunk,
    `_write_terms`), loaded a step ahead (`sequence_walk`'s `prefetch`): read in the step after the memory's
    stores, the next instruction waits on its load."""
    family, last = call.family, n * call.chunk + call.chunk - 1
    return tuple(tuple(family.rows_of(ref.at[last, pl.ds(head * call.width + i * call.block, call.block)])
                       for ref in prefix) for i in range(call.width // call.block))


def _write_terms(call: Call, loaded, *, load_scale=None):
    """The carried state's row factors and the token factors for its write.
    Per-key writes were gated in the weighting launch. A scalar write gates either the
    keys or the corrected values, at the precision of that side's product.
    """
    def remembered(limbs):
        factor = algebra.raised_decay(limbs, plain=call.plain_decays)[:, None]
        return factor if load_scale is None else factor * load_scale

    if call.per_key:
        return [remembered(limbs) for limbs in loaded], []
    ending, rows, betas, memory = loaded
    decay = algebra.plain_decay if call.plain_decays else algebra.range_decay
    factors = [decay(ending, prefix) for prefix in rows]
    if call.gated_keys:
        factors = [d * beta for d, beta in zip(factors, betas, strict=True)]
    return [remembered(memory)] * (call.width // call.block), factors


def _last_write(call: Call, keys: Operand, k_ref, key_tile, row, final_token, key_columns, columns,
                gated) -> tuple:
    """`algebra.carried`'s `last` for a chunk at `row` whose last real token is its `final_token`-th: that
    token's key slices as rows' vectors (its parts' rows summed, exactly, from `key_columns` on), its gated
    write's row as a column's (`columns`, `column_sums`), and its row, held to the fp32 recurrence outside the
    write product, as the portable math peels it (`_peeled_chunk_inputs`). A chunk past its document's end
    holds zeros after its tokens: its last slot's write would leave the last real one in the product, which
    loses the final memory's precision under a steep decay. On a family whose copies start at whole tiles of
    its layout (`copies_tiled_rows`, a TPU core's, which copies no row off a tile's first) the row is taken
    from the chunk's key slice in its ring slot (`key_tile(i)`): the tile of rows holding it, summed whole and
    the row selected, exactly."""
    family = call.family

    def key_rows(i):
        if family.copies_tiled_rows:
            unit = family.tiled_rows(keys.stored)
            start = pl.multiple_of(jax.lax.div(final_token, unit) * unit, unit)
            window = key_tile(i).rows(start, unit).value().astype(jnp.float32)
            picked = jax.lax.broadcasted_iota(jnp.int32, window.shape, 0) == final_token - start
            return jnp.sum(jnp.where(picked, window, 0.0), axis=0)
        views = keys.vectors(k_ref, row + final_token, key_columns + i * call.block, call.block)
        return product.whole([family.rows_of(view) for view in views])

    ends = family.iota(gated.shape, 0) == final_token
    return key_rows, columns(jnp.where(ends, gated, 0.0)), final_token


def _states_held(call: Call, values: Operand, keys: Operand, bv: int, *, kept: bool = False) -> Held:
    """What `_states`' consumer thread holds: the memory carried, its key slices in fp32, and the next
    chunk's prefix vectors (`prefetch`); a step's corrected and written values beside the values' block and
    a memory slice as a product's operand (and, where products read registers, a block of the weighted keys
    and of the keys); where the write's gate takes the keys' side (`Call.gated_keys`), a key block gated
    in fp32 and formed for its product (`Call.write_keys`) beside the values' block instead. Where products
    read shared memory and each is awaited where its value is read (tcgen05's in turn: neither
    `Family.products_overlap` nor `operands_in_registers`), a step's two phases are live apart
    (`_states_phases`). A walk that keeps the memory in its issuer's memory (`kept`, `_kept`) carries none:
    a step reads it as it starts, live beside its first phase, and its write's products add onto it there,
    no sum of theirs read back."""
    chunk, pair = call.chunk, call.pair
    memory = [] if kept else [f32(call.width, bv)]
    if call.gated_keys:
        # The memory, the last prefix's limbs and each block's rows' limbs and write gates (`_prefetched`,
        # `Call.prefix_limbs`).
        limbs = call.prefix_limbs
        carried = memory + [f32(pair, 1)] * (limbs + (limbs + 1) * call.pair_blocks)
        gated = call.write_keys
        # The write's gate on the keys' rows (`algebra.keys_gated_carried`): a key block in fp32 and formed
        # for its product, beside the values' block as they are, and the product's own fp32 sum `[K_i, BV]`
        # before it joins the decayed memory slice (unstated, a 128-wide value block spills); kept, the
        # memory read for its store in the sum's place.
        return Held(carried=carried, phases=([
            f32(pair, call.block), *([f32(call.width, bv)] if kept else [f32(call.block, bv)]),
            *held_tile(gated, pair, call.block), *held_tile(values, pair, bv),
            # A block's gated keys read transposed against its values (`keys_gated_carried`'s 'write').
            *product_fragments(call, (gated, call.block, pair), (values, pair, bv))],))
    # A decay a head's prefix limbs as the chunk's rows' vectors, and without the delta rule its write gates.
    rows = 0 if call.per_key else call.prefix_limbs + (not call.delta)
    carried = memory + [f32(chunk, 4)] * rows
    if call.per_key:
        # The next chunk's last prefix, a key slice's row a limb (`_prefetched_ends`), carried across the
        # step beside the one it reads.
        carried += [f32(call.block, 4)] * (call.width // call.block * call.prefix_limbs)
    return Held(carried=carried, phases=_states_phases(call, values, keys, bv, kept=kept))


def _states_phases(call: Call, values: Operand, keys: Operand, bv: int, *, kept: bool = False) -> tuple:
    """`_states_held`'s phases without a gate on the keys' side. As the lowered peak counts it: the corrected
    and written values, the values' block, a memory slice for the product, its fragments, the product's sums
    (a key block's, every block's where a family's products overlap), and in parts (an fp32 call's) the
    split's remainder, the peeled last write's row and column; under a decay a key dimension, its prefix and
    decay rows (their row vectors unstated understate the need). Where products read shared memory and each
    is awaited where read, ptxas holds two phases apart, each value formed in place of the one it reads: the
    values' block and the memory slice beside the sum the corrected values are formed in
    (`algebra.corrected`), then those values gated beside the write's sums (`algebra.carried`). Summed
    there, a two-walker states launch on tcgen05 stated past the registers its program launches with where
    ptxas held it within them, so its plan moved registers that bought nothing and its producer spilled at
    the drop (row 16015); warpgroup products, overlapping, hold both phases at once, and stated apart there
    a launch spills. Kept in the issuer's memory (`kept`), the memory read as a step starts lives beside
    its first phase, and the write's products add onto it there, their sums read back by none."""
    chunk, held = call.chunk, call.held
    # In turn: the weighted keys against the memory slice, the delta rule's (`algebra.corrected`); the keys
    # read transposed against the corrected values (`algebra.carried`'s 'write').
    written = product_fragments(call, (keys, call.block, chunk), (held, chunk, bv))
    weighted = (product_fragments(call, (held, chunk, call.block), (held, call.block, bv)) if call.delta
                else [])
    # The products' sums: a key block's, every block's where a family's products overlap, and where accurate
    # three-part products issue apart each term's fresh sum (`Issuer.apart`), as the output launch states
    # its: an fp32 write gate's lowered peak holds six (row 6233).
    apart = call.family.products_overlap and max(keys.parts, held.parts) > 2
    sums = (product.accumulators(keys.parts, held.parts, grouped=call.grouped_terms) if apart
            else 1 if call.per_key or not call.family.products_overlap else call.width // call.block)
    besides = [f32(chunk, bv), f32(call.block, 4), f32(32, bv)] if held.parts > 1 else []
    besides += [f32(call.block, 4)] * 7 if call.per_key else []
    memory = held_tile(held, call.block, bv)
    if call.family.products_overlap or call.family.operands_in_registers:
        products = largest_live_set(weighted, written) if call.delta else written
        return ([f32(chunk, bv)] * 2 + held_tile(values, chunk, bv) + memory + products
                + [f32(call.block, bv)] * sums + besides,)
    corrected = held_tile(values, chunk, bv) + [f32(chunk, bv)] + (memory + weighted if call.delta else [])
    if kept:
        return ([f32(call.width, bv), *corrected, *besides], [f32(chunk, bv), *written, *besides])
    return (corrected + besides, [f32(chunk, bv)] + written + [f32(call.block, bv)] * sums + besides)


def _split_keys(call: Call, tiles: Tiles) -> bool:
    """Whether the states walk takes a key block a program of a gated write under a decay a head: no delta
    rule, its values held as given in one part (a 16-bit call's under the fast forms), and either gated on its
    values (the identity inverse of `algebra.weighted`; each program's corrected values the same, its first
    key block's program storing them) or on its keys (`Call.gated_keys`, Mamba-2's SSD) in a forward alone
    (`Call.alone`), whose tiles the derivation then stages at the split, or where a training call's tiles
    split them (`Tiles.split_keys`, the derivation's choice: a split's grid regrouped speeds some shapes and
    slows others); each key block's memory its own, as an ungated write's. A forward alone's walk at its
    whole key head ran slower than split on an A100 at Nemotron-H's widths."""
    return (not call.delta and not call.per_key and call.held == call.given and call.held.parts == 1
            and (not call.gated_keys or call.alone or tiles.split_keys))


def walked_keys(call: Call, tiles: Tiles, table: Table | None) -> tuple[bool, int, Call]:
    """`_states`' keys a program walks, `(plain, key_width, walk_call)`: a key block of them where each key
    and value rectangle updates independently and no forked table's loads take the whole key head (an
    ungated additive write, `plain`: a decay a head's constant slope, a unit write, no delta rule, FLA's
    chunk_fwd_h; or a gated write, `_split_keys`, mamba_ssm's chunk_state); else the key head, `walk_call`
    the call at that width. The reverse walk takes the same keys (`mainloop_backward._reverse`): forming no
    values' gradient there, each key block's rows of the memory's gradient walk apart, as fla's chunk_bwd_dh
    splits its keys (its whole key head a program, a lightning layer's reverse walk ran 3.4 times its
    key-split states walk on a B200, where fla's ran 1.3 times its own)."""
    plain = (call.head_slope and call.unit_write and not call.delta and not call.per_key
             and call.held == call.given)
    key_width = call.block if (plain or _split_keys(call, tiles)) and table is None else call.width
    walk_call = dataclasses.replace(call, width=key_width) if key_width != call.width else call
    return plain, key_width, walk_call


def _kept(call: Call, tiles: Tiles, table: Table | None, keys: Operand, values: Operand, bv: int
          ) -> Call | None:
    """The call on the family rescaling the sums it keeps (`Issuer.rescales_kept`: tcgen05's chunks',
    `mosaic_sm100.CHUNKS_RESCALED`) where the states walk keeps the memory in its issuer's own memory
    (`Tiles.kept_states`, pinned), else None: taken on a family that keeps a walk's sums `bv` wide
    (`Issuer.keeps_sums`: tcgen05's tensor memory) in tiles of its key slices' rows, the memory, the values
    and the keys its write takes each one part (an accurate call's three-part terms sum apart,
    `Family.apart`, smallest first, where onto the memory a tensor core truncates their last bits), and no
    forked table, which takes the memory up between chunks. A pin it cannot run is refused, never run
    carrying the memory."""
    if not tiles.kept_states:
        return None
    written = call.write_keys if call.gated_keys else keys
    if not (table is None and call.family.keeps_sums(bv) and call.block == call.family.role_rows
            and call.held.parts == values.parts == written.parts == 1):
        raise NotImplementedError(
            f"a states walk keeps its memory in its issuer's memory (`Tiles.kept_states`) on a family "
            f"keeping a walk's sums {bv} wide in its key slices' rows, its operands one part each, no forked "
            f"table: "
            f"not {call.family.name}'s at {call.held.parts}, {values.parts} and {written.parts} parts"
            f"{' forked' if table is not None else ''}")
    family = mosaic_sm100.CHUNKS_RESCALED if call.family is mosaic_sm100.CHUNKS else call.family
    return dataclasses.replace(call, family=family)


def _kept_memory(family, sums: tuple) -> list:
    """The memory a walk keeps in its issuer's memory (`_kept`), its products done at the step before's end
    (the walk's settle), read for the step's stores and the delta rule's prediction."""
    return [family.read(acc) for acc in sums]


def _memory_row(call: Call, head, key_start, base, i):
    """The row of the memories `[.. * HV * Dk, Dv]` where chunk or row `base`'s key slice `i` of value head
    `head` starts, its key block from `key_start` (`_states`' stores and reads)."""
    return (base * call.heads + head) * call.width + key_start + i * call.block


def _corrected(call, state, slots, values, columns, *, held, issue, load_scale, delta, plain, betas):
    tile = stream_tile(slots, "values", values, columns=columns).value()
    if delta:
        def weight(i):
            return stream_tile(slots, "w", held, columns=pl.ds(i * call.block, call.block))

        return algebra.corrected(tile, weight, state, held.dtype, issue, state_scale=load_scale)
    if plain:
        return tile
    return algebra.weighted("apply_u", None, tile, betas(), issue)


def _kept_written(family, sums: tuple, decay, writes, issue: Issuer) -> tuple:
    """The memory leaving a chunk in the issuer's memory (`_kept`): each key slice's sums `sums[i]` taken by
    its decay in place (`corrections.rescaled`: `algebra.advance`'s `state[i] decay[i]`), then its write's
    products (`writes(i)`, `(name, left, right)` each) issued onto them, which the walk's settle awaits at the
    step's end. A product reads its staged operands until its commit arrives (`Issuer.settled`), so a slice
    whose products stage an operand waits for the slices' before it, whose staging it rewrites; one whose
    operands lie in shared memory already (`operands.in_memory`) issues behind them."""
    for acc, factor in zip(sums, decay, strict=True):
        corrections.rescaled(family, acc, lambda memory, factor=factor: memory * factor)
    written = []
    for i, acc in enumerate(sums):
        products = writes(i)
        if i and not all(map(operands.in_memory, (operand for _, *pair in products for operand in pair))):
            family.settled(0)
        written.append(issue.summed(products, acc.shape, into=acc))
    return tuple(written)


def _staged_writes(issue: Issuer, key_tile, gated, dtype):
    """`algebra.carried`'s write of a chunk's `gated` values onto a memory kept in the issuer's memory
    (`_kept_written`): staged once in `dtype` and read by every key slice's product (`key_tile(i)` read
    transposed against it)."""
    (buffers,) = issue.buffers["write"]
    values = operands.staged(issue.call, gated.astype(dtype), buffers)
    return lambda i: [("write", key_tile(i).T, values)]


@lowered_once
def _states(k, w, u, prefix: tuple, beta, h0, sequences, taken, call: Call, tiles: Tiles,
            table: Table | None = None):
    """Walk each sequence in fp32. Store its entering states and corrected values in
    the representation the output and reverse walks read. When the keys take the gate,
    the output reads the original values and this launch stores no corrected copy.
    A forked sequence also stores the slots needed by a later document and its gradient.
    """
    chunk, bv, held = call.chunk, tiles.block_v, call.held
    delta = w is not None
    values = held if delta else call.given
    # The keys the memory takes: a key head's, or a value head's decayed to their chunk's end.
    keys, keyed = (held, 1) if call.per_key else (call.given, call.group)
    kept_call = _kept(call, tiles, table, keys, values, bv)
    kept, call = kept_call is not None, kept_call or call
    width, value_width, family = call.width, call.value_width, call.family
    plain, key_width, walk_call = walked_keys(call, tiles, table)
    slices, walkers, walked_width = key_width // call.block, tiles.walkers, bv * tiles.walkers
    batch, initial = h0.shape[0] // (call.heads * width), Operand(h0.shape[0], 1, jnp.dtype(jnp.float32))
    # Where the keys take the write gate, the corrected values are the values as given: none stored.
    stores_corrected, bound = not (call.gated_keys or plain), sequences.shape[0]

    def program(lanes, tiled, at, k_ref, w_ref, u_ref, *refs, streams, staging, landing):
        prefix_refs, (beta_ref, h0_ref, seq_ref, taken_ref, *refs) = refs[:len(prefix)], refs[len(prefix):]
        table_refs, (h_ref, *outputs), stored_ref = program_refs(table, refs)
        corrected_ref, final_ref = outputs if stores_corrected else (None, *outputs)
        roled = role_tiles(staging, landing, walkers)
        entering = memory_walking(call, streams['once'], 'initial', initial, h0_ref, final_ref, walked_width,
                                  slices, bv)

        def walking(sequence, tile):
            # The walk's tile: its value head, its value block's columns and its key block's.
            h, walked = tile["heads"], tile["blocks"] * walked_width
            key_start = tile['key_blocks'] * key_width if key_width != width else 0
            memory = functools.partial(_memory_row, call, h, key_start)
            prefetch = (functools.partial(_prefetched_ends, call, prefix_refs, h) if call.per_key
                        else functools.partial(_prefetched, walk_call, prefix_refs,
                                               None if delta or plain else beta_ref, h))
            stored = functools.partial(_states_stored, call, (h_ref, corrected_ref), memory, bv,
                                       (h * value_width, key_start, key_width))
            walk, entered, out = entering(sequence, memory, walked)
            return Walk(walk, entered, out,
                        _state_streams(call, streams, k_ref, w_ref, u_ref, h, key_start, walked, key_width,
                                       walked_width, keys, keyed, held, values),
                        functools.partial(step, h, walked, stored), prefetch,
                        taken_by(table, table_refs, stored_ref, call, h, lambda role: walked + role * bv, bv,
                                 sequence.row, lambda role: roled(role)[1].get("table")))

        def step(h, walked, stored, role, sequence):
            (staged, scratch), lands = roled(role)
            # The write's set kept for each key slice's product of the same values (`Issuer`'s list of sets).
            issue = Issuer(call, {"corrected": staged[0], "write": [staged[-1]]})
            column = walked + role * bv
            return functools.partial(_states_step, h, stored, lands, issue, scratch, column, role, sequence)

        def _states_step(h, stored, lands, issue, scratch, column, role, sequence, n, slots, state,
                         accumulators, loaded):
            span = pl.ds(n * chunk, chunk)
            turned_loads = table_refs[1] if table is not None and table.turning is not None else None
            load_scale = turn_load_scale(family, turned_loads, n)
            state = _kept_memory(family, accumulators) if kept else state
            stepped = functools.partial(stored, lands, column, n, lambda: sequence.quiet_at(n), state)
            if not stores_corrected:
                stepped()
            decay, factors = _write_terms(walk_call, loaded, load_scale=load_scale)
            value_columns = pl.ds(role * bv, bv)

            def key_tile(i, b=None):
                return stream_tile(slots, "keys", keys, columns=pl.ds(i * call.block, call.block),
                                   rows=None if b is None else pl.ds(b * call.pair, call.pair))

            if call.gated_keys:
                def value_tile(b):
                    return stream_tile(slots, "values", values, rows=pl.ds(b * call.pair, call.pair),
                                       columns=value_columns)

                if kept:
                    return (), _kept_written(family, accumulators, decay, algebra.keys_gated_writes(
                        key_tile, value_tile, factors, call.write_keys.dtype), issue)
                return algebra.keys_gated_carried(state, key_tile, value_tile, factors, decay,
                                                  call.write_keys.dtype, issue, issue.summed), accumulators
            def betas():
                return family.rows_of(beta_ref.at[h, span]) if call.per_key else loaded[2][0]

            corrected = _corrected(call, state, slots, values, value_columns, held=held, issue=issue,
                                   load_scale=load_scale, delta=delta, plain=plain, betas=betas)
            if stores_corrected:
                # Stored with the memory it entered, which the delta rule's correction read just before and
                # the write reads after.
                stepped(corrected)
            gated = corrected if call.per_key else corrected * factors[0][:, None]
            if kept:
                return (), _kept_written(family, accumulators, decay,
                                         _staged_writes(issue, key_tile, gated, held.dtype), issue)
            # A chunk's last real token read where its peeled write takes it alone (`_last_write`).
            separate = (_last_write(call, keys, k_ref, key_tile, n * chunk, family.entry_of(taken_ref, n) - 1,
                                    h // keyed * width, column_sums(call, scratch), gated)
                        if held.parts > 1 else None)
            state = algebra.carried(state, key_tile, gated, decay, held.dtype, issue, last=separate)
            return state, accumulators

        sequence_walk(walk_call, initial, 'initial',
                      program_walks(seq_ref, at, lanes, tiled, family.entry_of, walking), bv, keeps=kept,
                      landing=lambda role: roled(role)[1].get('final'), walkers=walkers,
                      producer=call.producer(_states))

    inputs = (k, k if w is None else w, u, *prefix, beta, h0, sequences, taken)
    launched, stored = stored_split(table, _states_launched(
        program, call, tiles, delta, keys, values, batch, bound, stores_corrected, table,
        walks=len(inputs) - 2, walk_call=walk_call, kept=kept)(*inputs,
                                                              *(() if table is None else table.operands)))
    if stores_corrected:
        return (*launched, stored)
    assert held == call.given, "the values as given are held so (`Call.gated_keys`, `walked_keys`' plain)"
    h, final = launched
    return h, u, final, stored


def _states_stored(call: Call, refs: tuple, memory: Callable, bv: int, at: tuple, lands: dict, column, n,
                   quiet: Callable, state, corrected=None) -> None:
    """A `_states` step's stores (`step_stored`): the memory chunk `n` enters (`state`, its key slices),
    stored as the call's memories lie at `memory(n, 0)` of `refs`' first (a limbed call's second limb a head's
    rows on), every slice at once; with the values it corrects (`corrected`) at `refs`' second where its
    program stores them, `at`'s head's columns past the value block's `column`: a split key head's first key
    block alone does, the others the memory alone (`at`'s key start and width), one store group a step each,
    its parts formed where it stores them."""
    h_ref, corrected_ref = refs
    values_column, key_start, key_width = at

    def group(values=None):
        def run():
            entering = memory_parts(call, h_ref, state, memory(n, 0), column, bv, lands)
            also = () if values is None else (call.held.staged(
                corrected_ref, values, n * call.chunk, call.chunk, values_column + column, bv, lands,
                "corrected"),)
            step_stored(call.family, entering, *also)
        return run

    stored_unless(call, quiet, only=True if corrected is None else key_start == 0)(group(corrected))
    if corrected is not None and key_width != call.width:
        stored_unless(call, quiet, only=key_start != 0)(group())


def _state_streams(call, streams, k, w, u, head, key_start, walked, key_width, walked_width, keys, keyed,
                   held, values):
    """A state's time streams for this key/value rectangle, opened at their views."""
    operands = {'keys': keys.views(k, 0, call.rows, head // keyed * call.width + key_start, key_width),
                'values': values.views(u, 0, call.rows, head * call.value_width + walked, walked_width)}
    if call.delta:
        operands['w'] = held.views(w, 0, call.rows, head * call.width, call.width)
    operands = stream_views(**operands)
    return call.family.opened(streams['walked'], operands), operands


def _states_launched(program, call: Call, tiles: Tiles, delta: bool, keys: Operand, values: Operand,
                     batch: int, sequences: int, stores_corrected: bool, table: Table | None, *, walks: int,
                     walk_call: Call, kept: bool = False):
    """`_states`' `program(lanes, tiled, ...)` launched (`launch_kernel`): its outputs (the memories, the
    corrected values where it stores them, the final memories, and a forked call's stored slots where its
    `table` holds any), its streamed blocks and its initial memories' at `tiles`, its staging and landing
    tiles (a stored slot's, `table_landing`) and what its final memories' landing waits after
    (`final_memory_landing`), its walks of the table's `sequences` at each tile of `tiled` (`walk_lanes`: a
    wave of programs taking their turns of the live ones, `lane_walks`; a forked or kept walk a program a
    sequence and tile, its walks' table the `walks`-th operand, `sequence_live`) and its register model
    (`_states_held`, `table_held`); the memory its walk keeps in its issuer's memory where `kept` (`_kept`), a
    key slice's sums each (`sums`)."""
    chunk = call.chunk
    width, value_width, walked_width = call.width, call.value_width, tiles.block_v * tiles.walkers
    bv = tiles.block_v
    held, initial = call.held, Operand(batch * call.heads * width, 1, jnp.dtype(jnp.float32))
    out_type = (call.memories.shape(value_width),
                *((held.shape(call.heads * value_width),) if stores_corrected else ()),
                TokenLaid((batch * call.heads * width, value_width), 0), *table_stored(call, table, batch))
    blocks = stream_blocks(**({'w': ((chunk, width), held)} if delta else {}),
                           keys=((chunk, walk_call.width), keys),
                           values=((chunk, walked_width), values))
    initials = stream_blocks(**{f"initial{i}": ((call.block, walked_width), initial)
                                for i in range(walk_call.width // call.block)})
    staging = (_write_staging(walk_call, bv), column_sums_scratch(walk_call))
    final_landing, after = final_memory_landing(call, bv)
    landing = {**memory_landing(walk_call, bv),
               **(held.landings("corrected", chunk, bv) if stores_corrected else {}), **final_landing,
               **table_landing(call, table is not None and table.held > 0, bv)}
    # A sequence and head's walks adjacent (`lane_walks`' turns, or the launch's order where a program walks
    # one: their last axes the fastest), so its value blocks read its keys and its key blocks its values while
    # L2 holds them, as fla's chunk_fwd_h orders its grid (key blocks, value blocks, then heads).
    tiled = {'heads': call.heads, 'blocks': value_width // walked_width}
    if walk_call.width != width:
        tiled['key_blocks'] = width // walk_call.width
    sums = (bv,) * (walk_call.width // call.block) if kept else ()
    # Its last write's column sums an fp32 call's alone (`column_sums`).
    laying: Laying = {"blocks": blocks, "stages": tiles.stages, "consumers": tiles.walkers,
                      "staging": staging, "sums": sums, "once": initials, "landing": landing, "after": after,
                      "reduces": held.parts > 1}
    modelled = table_held(_states_held(walk_call, values, keys, bv, kept=kept), call, table, bv)
    grid, laid, lanes = walk_lanes(call, "recurrence_states", modelled, tiled, sequences, laying,
                                   loops=table is None and not kept)
    # A program's chunks, the mean over its walks'; two products a chunk.
    steps = call.chunks * math.prod(tiled.values()) / laid.programs
    model = (2 if call.unit_write and not stores_corrected else 4) * chunk * walk_call.width * walked_width
    return launch_kernel(functools.partial(program, lanes, tiled), call, name="recurrence_states", laid=laid,
                         rows=0, out_type=out_type, grid=tuple(grid.values()), grid_names=tuple(grid),
                         ringed=True, walks_roles=True, live=walked_live(call, walks, lanes is not None),
                         steps=steps, model=model * steps, held=modelled, **laying)
