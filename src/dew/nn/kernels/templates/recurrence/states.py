"""The recurrence template's states launch (`_states`): each sequence's chunks walked in order, each chunk's
memory decayed and written from its keys and values (the delta rule's corrected values its own), the memory
entering each chunk stored for the output and backward launches, the last one leaving it; on the mainloop's
machinery (`mainloop`: its call, its walk, its streams and its launch)."""

import dataclasses
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

from dew.nn.kernels import recurrence_algebra as algebra, tables
from dew.nn.kernels.templates import product
from dew.nn.kernels.templates.operands import Issuer
from dew.nn.kernels.templates.recurrence.mainloop import (
    Call,
    Held,
    Operand,
    Tiles,
    Walked,
    column_sums,
    column_sums_scratch,
    f32,
    final_memory_landing,
    held_tile,
    launch_kernel,
    lowered_once,
    product_fragments,
    role_tiles,
    sequence_live,
    sequence_walk,
    staging_tiles,
    stored_unless,
    stream_blocks,
    stream_tile,
    stream_views,
    table_held,
    walk_stores,
)
from dew.nn.kernels.templates.recurrence.state_checkpoint import memory_landing, memory_stored, memory_stores
from dew.nn.kernels.templates.recurrence.table import (
    Table,
    program_refs,
    stored_split,
    table_landing,
    table_stored,
    taken_by,
    turn_load_scale,
)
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
    """`_states`' chunk `n`'s prefix under a decay a head: its last's halves as a block of the chunk's rows'
    vectors (`Call.pair`) and as a key slice's (`Call.block`: the memory's decay across the chunk), Mosaic
    GPU's warpgroup lowering bitcasting no scalar (which `algebra.raised` does), and each block of its rows'
    halves and, where `beta_ref` is given (without the delta rule), write gates, a tuple a block."""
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
    `_gated_write`), loaded a step ahead (`sequence_walk`'s `prefetch`): read in the step after the memory's
    stores, the next instruction waits on its load."""
    family, last = call.family, n * call.chunk + call.chunk - 1
    return tuple(tuple(family.rows_of(ref.at[last, pl.ds(head * call.width + i * call.block, call.block)])
                       for ref in prefix) for i in range(call.width // call.block))


def _keys_gated_write(call: Call, slots, keys: Operand, values: Operand, loaded, state, issue, role: int,
                      bv: int, *, load_scale=None) -> list:
    """`_states`' step's memory where the write's gate takes the keys' side (`Call.gated_keys`): each key
    row gated by its write gate and decay to the chunk's end, in their form for the product
    (`Call.write_keys`), the values as they are (`algebra.keys_gated_carried`), from `loaded` (`_states`'
    prefetch, a step ahead)."""
    assert loaded is not None, "a decay a head's walk prefetches its prefix"
    (ending, ending_low), rows, betas, memory = loaded
    pair = call.pair
    decay = algebra.plain_decay if call.plain_decays else algebra.range_decay
    gates = [decay((ending, ending_low), halves) * beta for halves, beta in zip(rows, betas, strict=True)]
    decays = algebra.raised_decay(memory, plain=call.plain_decays)[:, None]
    if load_scale is not None:
        decays = decays * load_scale
    return algebra.keys_gated_carried(
        state, lambda i, b: stream_tile(slots, "keys", keys, rows=pl.ds(b * pair, pair),
                                        columns=pl.ds(i * call.block, call.block)),
        lambda b: stream_tile(slots, "values", values, rows=pl.ds(b * pair, pair),
                              columns=pl.ds(role * bv, bv)),
        gates, [decays] * (call.width // call.block), call.write_keys.dtype, issue, issue.summed)


def _gated_write(call: Call, corrected, loaded, *, load_scale=None) -> tuple:
    """`_states`' step's write gated to its chunk's end and each key slice's decay `[block, 1]` across the
    chunk, from `loaded` (`_states`' prefetch, a step ahead): under a decay a key dimension the corrected
    values as they are and each slice's rows' decays at the chunk's last token (`_prefetched_ends`); under
    one a head the chunk's write gated by `algebra.scalar_write` and its last prefix, a row's vector each
    slice's rows take (`_prefetched`)."""
    slices = call.width // call.block
    assert loaded is not None, "a states walk prefetches its prefix"
    if call.per_key:
        decays = [algebra.raised_decay(limbs, plain=call.plain_decays)[:, None] for limbs in loaded]
        return corrected, decays if load_scale is None else [d * load_scale for d in decays]
    # One block of rows: a call whose chunk is its pairs' (`Call.pair`), its values gated.
    (ending, ending_low), ((gate, low),), _, memory = loaded
    decays = algebra.raised_decay(memory, plain=call.plain_decays)[:, None]
    if load_scale is not None:
        decays = decays * load_scale
    return (algebra.scalar_write(corrected, ending, gate, ending_low, low, plain=call.plain_decays),
            [decays] * slices)


def _last_write(call: Call, keys: Operand, k_ref, row, final_token, key_columns, columns, gated) -> tuple:
    """`algebra.carried`'s `last` for a chunk at `row` whose last real token is its `final_token`-th: that
    token's key slices as rows' vectors (its parts' rows summed, exactly, from `key_columns` on), its gated
    write's row as a column's (`columns`, `column_sums`), and its row, held to the fp32 recurrence outside the
    write product, as the portable math peels it (`_peeled_chunk_inputs`). A chunk past its document's end
    holds zeros after its tokens: its last slot's write would leave the last real one in the product, which
    loses the final memory's precision under a steep decay."""
    family = call.family

    def key_rows(i):
        views = keys.vectors(k_ref, row + final_token, key_columns + i * call.block, call.block)
        return product.whole([family.rows_of(view) for view in views])

    ends = family.iota(gated.shape, 0) == final_token
    return key_rows, columns(jnp.where(ends, gated, 0.0)), final_token


def _states_held(call: Call, values: Operand, keys: Operand, bv: int) -> Held:
    """What `_states`' consumer thread holds: the memory carried, its key slices in fp32, and the next
    chunk's prefix vectors (`prefetch`); a step's corrected and written values beside the values' block and
    a memory slice as a product's operand (and, where products read registers, a block of the weighted keys
    and of the keys); where the write's gate takes the keys' side (`Call.gated_keys`), a key block gated
    in fp32 and formed for its product (`Call.write_keys`) beside the values' block instead. Where products
    read shared memory and each is awaited where its value is read (tcgen05's in turn: neither
    `Family.products_overlap` nor `operands_in_registers`), a step's two phases are live apart
    (`_states_phases`)."""
    chunk, pair = call.chunk, call.pair
    if call.gated_keys:
        # The memory, the last prefix's halves and each block's rows' halves and write gates (`_prefetched`).
        carried = [f32(call.width, bv)] + [f32(pair, 1)] * (2 + 3 * call.pair_blocks)
        gated = call.write_keys
        # The write's gate on the keys' rows (`algebra.keys_gated_carried`): a key block in fp32 and formed
        # for its product, beside the values' block as they are, and the product's own fp32 sum `[K_i, BV]`
        # before it joins the decayed memory slice (unstated, a 128-wide value block spills).
        return Held(carried=carried, phases=([
            f32(pair, call.block), f32(call.block, bv), *held_tile(gated, pair, call.block),
            *held_tile(values, pair, bv),
            # A block's gated keys read transposed against its values (`keys_gated_carried`'s 'write').
            *product_fragments(call, (gated, call.block, pair), (values, pair, bv))],))
    rows = 0 if call.per_key else (2 if call.delta else 3)
    carried = [f32(call.width, bv)] + [f32(chunk, 4)] * rows
    if call.per_key:
        # The next chunk's last prefix, a key slice's row a limb (`_prefetched_ends`), carried across the
        # step beside the one it reads.
        carried += [f32(call.block, 4)] * (call.width // call.block * call.prefix_limbs)
    return Held(carried=carried, phases=_states_phases(call, values, keys, bv))


def _states_phases(call: Call, values: Operand, keys: Operand, bv: int) -> tuple:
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
    a launch spills."""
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
    return (corrected + besides, [f32(chunk, bv)] + written + [f32(call.block, bv)] * sums + besides)


def _split_keys(call: Call, tiles: Tiles) -> bool:
    """Whether the states walk takes a key block a program of a gated write under a decay a head: no delta
    rule, its values held as given in one part (a 16-bit call's under the fast forms), and either gated on its
    values (the identity inverse of `algebra.weighted`; each program's corrected values the same, its first
    key block's program storing them) or on its keys (`Call.gated_keys`, Mamba-2's SSD) where its tiles split
    them (`Tiles.split_keys`, the derivation's choice: a split's grid regrouped speeds some shapes and slows
    others); each key block's memory its own, as an ungated write's."""
    return (not call.delta and not call.per_key and call.held == call.given and call.held.parts == 1
            and (not call.gated_keys or tiles.split_keys))


def _walked_keys(call: Call, tiles: Tiles, table: Table | None) -> tuple[bool, int, Call]:
    """`_states`' keys a program walks, `(plain, key_width, walk_call)`: a key block of them where each key
    and value rectangle updates independently and no forked table's loads take the whole key head (an
    ungated additive write, `plain`: a decay a head's constant slope, a unit write, no delta rule, FLA's
    chunk_fwd_h; or a gated write, `_split_keys`, mamba_ssm's chunk_state); else the key head, `walk_call`
    the call at that width."""
    plain = (call.head_slope and call.unit_write and not call.delta and not call.per_key
             and call.held == call.given)
    key_width = call.block if (plain or _split_keys(call, tiles)) and table is None else call.width
    walk_call = dataclasses.replace(call, width=key_width) if key_width != call.width else call
    return plain, key_width, walk_call


def _memory_row(call: Call, head, key_start, base, i):
    """The row of the memories `[.. * HV * Dk, Dv]` where chunk or row `base`'s key slice `i` of value head
    `head` starts, its key block from `key_start` (`_states`' stores and reads)."""
    return (base * call.heads + head) * call.width + key_start + i * call.block


@lowered_once
def _states(k, w, u, prefix: tuple, beta, h0, sequences, taken, call: Call, tiles: Tiles,
            table: Table | None = None):
    """`(h [chunks * HV * Dk, Dv], corrected [R, HV * Dv], final [B * HV * Dk, Dv], stored)`: the memory each
    chunk enters and the corrected values as `call.held`, and each row's final memory, fp32, each sequence's
    chunks in order over a value block (`algebra.corrected`, `carried`). Under the delta rule `u` is the
    weighted values and `w` the weighted keys (`_weighted`); without it (`w` None) `u` is the values, each
    chunk's write gated by `beta` (`algebra.weighted`'s identity inverse; on the keys' rows where
    `Call.gated_keys`, `algebra.keys_gated_carried`, the values themselves its corrected values, `u` returned
    for them, no copy stored) and nothing corrected. A decay a head gates each chunk's write to its end
    (`algebra.scalar_write`); under one a key dimension `k` is the keys decayed so (`_weighted`'s third) and
    the memory's rows take their own decays, each from the decay's `prefix` (`chunk_forward._Run`'s).
    `sequences` is the walks' table (`Walked`); `h0` `[B * HV * Dk, Dv]` fp32 each row's initial memory, a
    row's first walk taking it. A program walks `tiles.walkers` value blocks of its sequence and head, one a
    consumer role, its keys and weighted keys streamed once for all of them. A forked call's `table` gives
    each chunk that takes a document up its memory and keeps each storing document's (`Taking`): its stored
    slots `[B * held * HV * Dk, Dv]` fp32 (`stored`, None for another call), which the backward reads where
    it takes up a stored final (`key_backward._first_decays`)."""
    chunk = call.chunk
    width, value_width, bv, family = call.width, call.value_width, tiles.block_v, call.family
    plain, key_width, walk_call = _walked_keys(call, tiles, table)
    slices, walkers, walked_width = key_width // call.block, tiles.walkers, bv * tiles.walkers
    held = call.held
    batch = h0.shape[0] // (call.heads * width)
    initial = Operand(h0.shape[0], 1, jnp.dtype(jnp.float32))
    delta = w is not None
    values = held if delta else call.given
    # The keys the memory takes: a key head's, or a value head's decayed to their chunk's end.
    keys, keyed = (held, 1) if call.per_key else (call.given, call.group)

    # Where the keys take the write gate, the corrected values are the values as given: none stored.
    stores_corrected = not (call.gated_keys or plain)

    def program(at, k_ref, w_ref, u_ref, *refs, streams, staging, landing):
        prefix_refs, (beta_ref, h0_ref, seq_ref, taken_ref, *refs) = refs[:len(prefix)], refs[len(prefix):]
        table_refs, (h_ref, *outputs), stored_ref = program_refs(table, refs)
        corrected_ref, final_ref = outputs if stores_corrected else (None, *outputs)
        j, s, h = at["blocks"], at["sequences"], at["heads"]
        key_start = at['key_blocks'] * key_width if key_width != width else 0
        sequence = tables.unpacked(Walked, lambda i: family.entry_of(seq_ref.at[s], i))
        row = sequence.row
        roled = role_tiles(staging, landing, walkers)
        memory = functools.partial(_memory_row, call, h, key_start)
        walked = j * walked_width
        chunks, entering = _state_streams(call, streams, k_ref, w_ref, u_ref, h0_ref, h, key_start, walked,
                                         key_width, walked_width, lambda i: memory(row, i), slices,
                                         keys, keyed, held, values, initial)

        prefetch = (functools.partial(_prefetched_ends, call, prefix_refs, h) if call.per_key
                    else functools.partial(_prefetched, walk_call, prefix_refs,
                                           None if delta or plain else beta_ref, h))
        # Each key slice's part of the memory and, where stored, the corrected values, a store each in flight.
        before_store = walk_stores(family, memory_stores(walk_call) + int(stores_corrected))

        def step(role):
            (staged, scratch), lands = roled(role)
            issue = Issuer(call, {"corrected": staged[0], "write": staged[-1]})
            column = walked + role * bv
            return functools.partial(_states_step, lands, issue, scratch, column, role)

        def _states_step(lands, issue, scratch, column, role, n, slots, state, accumulators, loaded=None):
            span = pl.ds(n * chunk, chunk)
            turned_loads = table_refs[1] if table is not None and table.turning is not None else None
            load_scale = turn_load_scale(family, turned_loads, n)

            # Stored as the call's memories lie (a limbed call's second limb a head's rows on), each slice.
            @stored_unless(call, lambda: sequence.quiet_at(n))
            def _():
                for i, part in enumerate(state):
                    memory_stored(call, h_ref, part, i, memory(n, i), column, bv, lands, before_store)
            if call.gated_keys:
                return _keys_gated_write(walk_call, slots, keys, values, loaded, state, issue, role, bv,
                                         load_scale=load_scale), accumulators
            tile = stream_tile(slots, "values", values, columns=pl.ds(role * bv, bv)).value()
            if delta:
                corrected = algebra.corrected(
                    tile, lambda i: stream_tile(slots, "w", held, columns=pl.ds(i * call.block, call.block)),
                    state, held.dtype, issue, state_scale=load_scale)
            elif plain:
                corrected = tile
            else:
                # A decay a key dimension's prefetch its prefix's alone (`_prefetched_ends`).
                betas = (family.rows_of(beta_ref.at[h, span]) if call.per_key or loaded is None
                         else loaded[2][0])
                written = algebra.weighted("apply_u", None, tile, betas, issue)
                corrected = algebra.corrected(written, None, state, held.dtype, issue)
            if stores_corrected:
                # A split key head's first key block's program stores the values all its blocks share.
                @stored_unless(call, lambda: sequence.quiet_at(n), only=key_start == 0)
                def _():
                    before_store()
                    held.store(corrected_ref, corrected, n * chunk, chunk, h * value_width + column, bv,
                               family=family, smem=lands["corrected"], wait=False)
            gated, decay = _gated_write(walk_call, corrected, loaded, load_scale=load_scale)
            # A chunk's last real token read where its peeled write takes it alone (`_last_write`).
            separate = (_last_write(call, keys, k_ref, n * chunk, family.entry_of(taken_ref, n) - 1,
                                    h // keyed * width, column_sums(call, scratch), gated)
                        if held.parts > 1 else None)
            state = algebra.carried(
                state, lambda i: stream_tile(slots, "keys", keys, columns=pl.ds(i * call.block, call.block)),
                gated, decay, held.dtype, issue, last=separate)
            return state, accumulators

        sequence_walk(walk_call, initial, 'initial', entering, chunks, step, sequence,
                      lambda role, i: final_ref.at[pl.ds(memory(row, i), call.block),
                                                   pl.ds(walked + role * bv, bv)], bv,
                      prefetch=prefetch,
                      landing=lambda role: roled(role)[1].get('final'), walkers=walkers,
                      producer=call.producer(_states),
                      table=taken_by(table, table_refs, stored_ref, call, h, lambda role: walked + role * bv,
                                     bv, row, lambda role: roled(role)[1].get("table")))

    inputs = (k, k if w is None else w, u, *prefix, beta, h0, sequences, taken)
    launched, stored = stored_split(table, _states_launched(
        program, call, tiles, delta, keys, values, batch, sequences.shape[0], stores_corrected, table,
        walks=len(inputs) - 2, walk_call=walk_call)(*inputs, *(() if table is None else table.operands)))
    if stores_corrected:
        return (*launched, stored)
    assert jnp.dtype(u.dtype) == held.dtype, "the values as given are held so (`Call.gated_keys`)"
    h, final = launched
    return h, u, final, stored


def _state_streams(call, streams, k, w, u, h0, head, key_start, walked, key_width, walked_width,
                   first_row, slices, keys, keyed, held, values, initial):
    """A state's time stream and its single initial-memory stream for this key/value rectangle."""
    operands = {'keys': keys.views(k, 0, call.rows, head // keyed * call.width + key_start, key_width),
                'values': values.views(u, 0, call.rows, head * call.value_width + walked, walked_width)}
    if call.delta:
        operands['w'] = held.views(w, 0, call.rows, head * call.width, call.width)
    entering = {f'initial{i}': initial.views(h0, first_row(i), call.block, walked, walked_width)
                for i in range(slices)}
    operands, entering = stream_views(**operands), stream_views(**entering)
    return ((call.family.opened(streams['walked'], operands), operands),
            (call.family.opened(streams['once'], entering), entering))


def _states_launched(program, call: Call, tiles: Tiles, delta: bool, keys: Operand, values: Operand,
                     batch: int, sequences: int, stores_corrected: bool, table: Table | None, *, walks: int,
                     walk_call: Call):
    """`_states`' `program` launched (`launch_kernel`): its outputs (the memories, the corrected values where
    it stores them, the final memories, and a forked call's stored slots where its `table` holds any), its
    streamed blocks and its initial memories' at `tiles`, its staging and landing tiles (a stored slot's,
    `table_landing`) and what its final memories' landing waits after (`final_memory_landing`), its walk
    over `sequences` (its walks' table the `walks`-th operand, `sequence_live`) and its register model
    (`_states_held`, `table_held`)."""
    chunk = call.chunk
    width, value_width, walked_width = call.width, call.value_width, tiles.block_v * tiles.walkers
    bv = tiles.block_v
    held, initial = call.held, Operand(batch * call.heads * width, 1, jnp.dtype(jnp.float32))
    out_type = (call.memories.shape(value_width),
                *((held.shape(call.heads * value_width),) if stores_corrected else ()),
                jax.ShapeDtypeStruct((batch * call.heads * width, value_width), jnp.float32),
                *table_stored(call, table, batch))
    blocks = stream_blocks(**({'w': ((chunk, width), held)} if delta else {}),
                           keys=((chunk, walk_call.width), keys),
                           values=((chunk, walked_width), values))
    initials = stream_blocks(**{f"initial{i}": ((call.block, walked_width), initial)
                                for i in range(walk_call.width // call.block)})
    staging = (_write_staging(walk_call, bv), column_sums_scratch(walk_call))
    final_landing, after = final_memory_landing(call, bv)
    landing = {**memory_landing(walk_call, bv),
               **({"corrected": held.landing(chunk, bv)} if stores_corrected else {}), **final_landing,
               **table_landing(call, table is not None and table.held > 0, bv)}
    # A sequence's chunks, the mean over the laid sequences; two products a chunk.
    steps = call.chunks / sequences
    # A sequence and head's programs adjacent in the launch's order (its last axes the hardware's fastest), so
    # its value blocks read its keys and its key blocks its values while L2 holds them, as fla's chunk_fwd_h
    # orders its grid (key blocks, value blocks, then heads).
    grid = {'sequences': sequences, 'heads': call.heads, 'blocks': value_width // walked_width}
    if walk_call.width != width:
        grid['key_blocks'] = width // walk_call.width
    return launch_kernel(program, call, rows=0, out_type=out_type, grid=tuple(grid.values()),
                         grid_names=tuple(grid), blocks=blocks, stages=tiles.stages,
                         ringed=True, walks_roles=True,
                         live=sequence_live(walks),
                         steps=steps, model=(2 if call.unit_write and not stores_corrected else 4) * chunk
                         * walk_call.width * walked_width * steps,
                         consumers=tiles.walkers, staging=staging,
                         held=table_held(_states_held(walk_call, values, keys, bv), call, table, bv),
                         once=initials, landing=landing, after=after,
                         # Its last write's column sums an fp32 call's alone (`column_sums`).
                         reduces=held.parts > 1)
