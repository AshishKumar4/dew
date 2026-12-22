"""The recurrence template's output launch (`mainloop`'s list: output): each chunk's output from the memory
it entered and its own pairs (`algebra.chunk_output`, `key_decayed_output`), the memories and corrected
values the states walk wrote read back, on the mainloop's machinery."""

import dataclasses
import functools
from collections.abc import Callable, Sequence

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

from dew.nn.kernels import recurrence_algebra as algebra
from dew.nn.kernels.templates import mosaic, operands, product, resources, swizzling
from dew.nn.kernels.templates.operands import Issuer, Parts
from dew.nn.kernels.templates.recurrence.mainloop import (
    Call,
    Held,
    Tiles,
    addressed,
    building,
    chunk_liveness,
    f32,
    head_names,
    held_tile,
    launch_kernel,
    masks,
    prefix_reader,
    product_fragments,
    registers_fit,
    staging_tiles,
    stream_blocks,
    stream_tile,
    stream_views,
    triangle,
)
from dew.nn.kernels.templates.recurrence.table import turn_load_scale
from dew.nn.kernels.templates.recurrence.token_outputs import TokenLaid
from dew.nn.kernels.templates.resources import largest_live_set


@dataclasses.dataclass(frozen=True)
class Normed:
    """The output launch's epilogue: each token's value row of a head read back in `read` (its norm's
    `statistic` of each value block (and the `reads` of its sides) summed across the blocks, and its `fn`
    applying each block past the walk with every side, each side loaded at the block along its `axes`
    (`_sides`): a forward without a gradient's alone (a training call's norm follows its launches,
    `recurrence_chunk._normed`). The hook's static part: its side operands are the launch's inputs
    (`output_launch`'s `sides`)."""

    statistic: Callable
    fn: Callable | None
    axes: tuple[tuple[str, ...], ...]
    reads: tuple[int, ...]
    read: str

    @property
    def emits(self) -> bool:
        """Whether the epilogue emits its rows' totals (`templates.hooks.RowHook` of no `fn`): its blocks
        stored as computed, its statistic of each as stored, and each row's total a `[heads, rows]` fp32
        output beside the output (`_output_walk`)."""
        return self.fn is None

    @classmethod
    def of(cls, hook, read: str) -> "Normed":
        """`hook`'s (`templates.hooks.RowHook`) static part, read back in `read`."""
        return cls(hook.statistic, hook.fn, tuple(side.axes for side in hook.sides), hook.reads, read)


def _output_streams(call: Call, bv: int, *, looped: bool = False) -> tuple[dict, tuple]:
    """`output_launch`'s streamed blocks and its staging tiles at value blocks `bv` wide: a value block's
    memory entered (as the output reads it, `Call.entered`) and values; under a decay a head the queries and
    keys, the scores staged once for every value block's product (a block of pairs a tile, or where the
    output loops over its row blocks, `_looped`, one tile of them all, a block's rows at its place); under
    one a key dimension the intra launch's
    scores, and each key block's gated queries staged, their queries and prefix read from global memory at the
    first step alone (`_gated_queries`), no stream's slots held for the walk: streamed, the queries' and two
    fp32 prefixes' slots (a compensated prefix's halves) overflow a 99 KB part's block at every value
    block."""
    chunk = call.chunk
    width, held, memories = call.width, call.held, call.entered
    queries = {} if call.per_key else {"queries": ((chunk, width), call.given)}
    if call.per_key:
        given = {"scores": ((chunk, chunk), held)}
        # The local product's staged scores, then each key block's gated queries.
        staging = (staging_tiles(call.family, held, (chunk, chunk))
                   + staging_tiles(call.family, call.given, *[(chunk, call.block)] * (width // call.block)),)
    else:
        # The chunk's scores staged a block of its pairs `[pair, pair]` each, its lower triangle's
        # (`Call.pair`, `triangle`).
        given = {"keys": ((chunk, width), call.given)}
        blocks = call.pair_blocks
        paired = blocks * (blocks + 1) // 2
        staging = (staging_tiles(call.family, held, (paired * call.pair, call.pair)) if looped
                   else staging_tiles(call.family, held, *[(call.pair, call.pair)] * paired))
    blocks = stream_blocks(**queries, entered=((width, bv), memories), values=((chunk, bv), held), **given)
    return blocks, staging


def _looped(call: Call, normed: "Normed | None") -> bool:
    """Whether `_paired_output` walks a decay a head's row blocks, and each one's blocks of pairs, in loops
    (`Call.loops_pairs`): an output stored a block as it is produced (no epilogue, `normed`, which reads the
    chunk's rows whole or sums each block's apart)."""
    return not call.per_key and call.loops_pairs and normed is None


def _output_once(call: Call, steps: int) -> tuple[str, ...]:
    """`output_launch`'s streams loaded once a tile (`mosaic.Walk.once`): the blocks every value block's step
    reads alike, a decay a head's queries and keys, a decay a key dimension's scores, where the walk takes
    more than one step and its family holds once streams apart (`Family.walks_once`); none else. Streamed,
    each step loads them again through the ring, a chunk's queries and keys for every value block of a head,
    which at a narrow output block binds the launch on its L2 traffic."""
    if steps == 1 or not call.family.walks_once:
        return ()
    if call.per_key:
        return call.held.parted("scores").names
    return (*call.given.parted("queries").names, *call.given.parted("keys").names)


def _gated_queries(call: Call, refs: tuple, row, h, scale: float, staged, *, memory_scale=None) -> None:
    """Each key block's queries gated by their decays to the chunk's start and scaled (`algebra.key_gated`)
    into its staging tile of `staged`, a decay a key dimension's at the first step: the queries and the
    prefix (`refs`, the launch's queries and its prefix, `intra._prefix`'s) read from global memory in the
    accumulator's layout (`Family.tile_of`), every key block's before any is staged, each operand's parts
    summed as its tiles' (`Parts.value`), no slot held past the step, and staged as the parts the products
    read (`operands.staged`: an fp32 call's two under the fast forms, whose first alone staged left the
    second's buffer unwritten)."""
    family, width, chunk = call.family, call.width, call.chunk
    q_ref, *prefix_refs = refs

    def read(operand, ref, column):
        tiles = [family.tile_of(view) for view in operand.views(ref, row, chunk, column, call.block)]
        return tiles[0] if len(tiles) == 1 else product.whole(tiles)

    # Every key block's reads issued before any is gated and staged, so their latencies overlap, not each
    # waited on its own.
    read_blocks = [(read(call.given, q_ref, h // call.group * width + c * call.block),
                    tuple(read(call.gates, ref, h * width + c * call.block) for ref in prefix_refs))
                   for c in range(len(staged))]
    for (query, decays), tile in zip(read_blocks, staged, strict=True):
        operands.staged(call, algebra.key_gated(query, decays, scale, memory_scale=memory_scale,
                                                plain=call.plain_decays), tile)


def _output_swizzle(call: Call, bv: int, staging: tuple, landing: dict, *,
                    normed: Normed | None = None) -> int:
    """The swizzle `output_launch` stages its keys at under a decay a head (`Kᵀ` read transposed, each load a
    whole swizzle of its depth, `Family.rhs_fragment_depth`): the widest its key rows fill, and where products
    read their operands from shared memory the memory's value-block rows too, whose consumer thread's
    registers fit (`_output_held`, an epilogue's (`normed`) among them, beside its addresses into its
    `staging` and `landing` tiles), halved down
    to the narrowest Mosaic stages; the narrowest where none fits, which the launch then refuses (a bf16 key
    block's whole 64-column depth at 128 bytes spills an A100's narrow SSD output, row 2943). Warpgroup MMA
    reads
    a product's two operands at one transform, and the queries are the left operand of the scores' product
    and the memory's (`Q Kᵀ`, `Q H`): the keys' swizzle is the memory's, which a 32-wide bf16 block's rows
    fill at 64 bytes, and at the keys' 128 Mosaic GPU found no layout for the launch."""
    family = call.family
    swizzle = resources.widest_swizzle(call.given.stored, call.width)
    if not family.operands_in_registers:
        swizzle = min(swizzle, family.right_swizzle(call.entered.stored, bv))
    while swizzle > swizzling.NARROWEST_SWIZZLE_BYTES and not registers_fit(
            family, _output_held(call, bv, swizzle, normed=normed).registers(family,
                                                                            addressed(staging, landing))):
        swizzle //= 2
    return swizzle


def _normed_carried(rows: int, bv: int, steps: int, normed: Normed | None, blocks: int) -> list:
    """An epilogue's carried tiles (`_normed_step`): its rows' sums of squares, a row's vector, and where the
    row is one value block, the block read back itself; an emitting one's (`Normed.emits`) a row's vector
    for each of the chunk's `blocks` blocks of `rows` (`_output_walk`), none read back."""
    if normed is None:
        return []
    if normed.emits:
        return [(rows, 1, jnp.float32)] * blocks
    return [(rows, 1, jnp.float32), *([f32(rows, bv)] if steps == 1 else [])]


def _normed_phases(rows: int, bv: int, normed: Normed | None) -> tuple:
    """An epilogue's read (`_normed_read`): a block's read-back row, its gate and its normalized values, with
    the weight's column vector; an emitting one's (`Normed.emits`) its statistic of a block of rows as
    stored, the block widened beside each side the statistic reads, and no read past the walk."""
    if normed is None:
        return ()
    if normed.emits:
        return ([f32(rows, bv)] * (1 + len(normed.reads)),)
    return ([f32(rows, bv)] * 3 + [(1, bv, jnp.float32)],)


def _output_held(call: Call, bv: int, swizzle: int | None = None, *, normed: Normed | None = None) -> Held:
    """What `output_launch`'s consumer thread holds. Under a decay a head: a value block's phase, its output's
    fp32 sum (the memory's and the local product's, each its own accumulator where products overlap,
    `Family.products_overlap`), its values and one product's fragments (`product_fragments`); and the first
    step's scores' phase, their sum, their pairs' decays and their masks (an fp32 call's split into parts) and
    their product's fragments. The two phases apart: the scores staged in the first step's branch before the
    value block's products issue, whether the walk takes one value block or steps over several. Under a decay
    a key dimension the value block's phase, and apart from it the first step's: a key block's prefix, its
    decay raised from it and its queries widened, read from global memory and staged for every step
    (`_gated_queries`). An epilogue's (`normed`) rows' sums carried across the steps, and at the last its
    phase of a block's read-back row, gate and normalized values (`_normed_step`)."""
    chunk, rows = call.chunk, call.pair
    held, memories, given, family = call.held, call.entered, call.given, call.family
    products = largest_live_set(
        product_fragments(call, (given, rows, call.block), (memories, call.block, bv)),
        product_fragments(call, (held, rows, rows), (held, rows, bv)))
    if call.per_key:
        # One accumulator for every product (`Issuer.summed`) beside the values, the intra launch's scores
        # in fp32 and their masked narrow form; apart from it, at the first step, the key blocks' gated
        # queries, staged before any product.
        values = [f32(chunk, bv), *held_tile(held, chunk, bv), f32(chunk, chunk),
                  *held_tile(held, chunk, chunk),
                  *products]
        # Every key block's queries (their parts joined in fp32) and prefix read before any is gated
        # (`_gated_queries`), one block's gating at a time beside them.
        query = held_tile(given, chunk, call.block) if given.parts == 1 else [f32(chunk, call.block)]
        read = (query + [f32(chunk, call.block)] * call.prefix_limbs) * (call.width // call.block - 1)
        return Held(carried=_normed_carried(chunk, bv, call.value_width // bv, normed, call.pair_blocks),
                    phases=(values, [f32(chunk, call.block)] * (2 + call.prefix_limbs) + read,
                            *_normed_phases(chunk, bv, normed)))
    # Accurate three-part products each take a fresh accumulator (`Issuer.apart`), the memory's output
    # beside the local product's sums: two stated, an unrounded fp32 write gate's output was admitted where
    # ptxas serialized its warpgroup MMAs (C7512, sm90). Two parts issue
    # into one accumulator a product (`Issuer.__call__`), each key block's memory product its own beside
    # the local product's, all in flight at once (`algebra.chunk_output`): two stated, a 192-wide value
    # head's output stated 248 registers where its three accumulators alone held 288 and ptxas serialized
    # them (C7512, row 7151).
    grouped = call.grouped_terms
    fresh = (max(product.accumulators(given.parts, memories.parts, grouped=grouped),
                 product.accumulators(held.parts, held.parts, grouped=grouped))
             if family.products_overlap and max(given.parts, memories.parts, held.parts) > 2 else 1)
    memory = call.width // call.block if fresh == 1 else 1
    # Each key block's memory product and the local product a sum of its own where products overlap, or
    # where each is read back from its own accumulator (tcgen05's, `operands_in_registers` not, each awaited
    # where its value is read): every read live at the output's sum. One accumulator where products issue
    # into registers (mma.sync's). Stated one on a B300, the 27B gated delta net's output planned two
    # programs at 114 registers and spilled 1192 bytes at their 128, where ptxas held it at 186 at one.
    read_back = family.products_overlap or not family.operands_in_registers
    values = ([f32(rows, bv)] * (memory + fresh if read_back else 1)
              + held_tile(held, rows, bv))
    # The prologue's prefix limbs as a row's vectors (`Call.prefix_limbs`), read by the first step's scores
    # and by every value block's output (`algebra.chunk_output`'s decay), held across the walk (unstated, a
    # 192-wide head's understated need lets ptxas serialize its warpgroup MMAs, C7512). An fp32 call's, a
    # column's too, across the first step's envelope where products overlap (unstated, the planner claims a
    # residency whose cap spills).
    split = family.products_overlap and held.parts > 1
    prefixes = [f32(rows, 4)] * call.prefix_limbs + ([f32(32, rows)] * call.prefix_limbs if split else [])
    # A write gate on the keys' side scales the scores' columns (`chunk_scores`' `column_scale`): its vector
    # across a thread's columns, 16 fragments on a 64-wide tile (the lowered liveness of Nemotron-H 4B's SSD
    # output; row 2943).
    gated = [f32(rows, rows // 2)] if call.gated_keys else []
    parts = held_tile(held, rows, rows) if held.parts > 1 else []
    if family.products_overlap and given.parts > 2:
        # Accurate three-part products (`Issuer.apart`) overlap every term's fresh sum, then the decay and
        # mask apply, then the scores split into parts (`algebra.chunk_scores`), each stage's tiles dead
        # before the next's: one stage at a time (one sum priced understates the need and lets ptxas
        # serialize, C7512; every stage at once overstates it).
        sums = product.accumulators(given.parts, given.parts, grouped=call.grouped_terms)
        stages = ([f32(rows, rows)] * sums + gated, [f32(rows, rows)] * 3 + masks(rows, rows) + gated,
                  [f32(rows, rows)] * 2 + parts + gated)
    else:
        # A family whose products run as they issue (mma.sync's) forms each element's mask where it reads it,
        # a predicate, no lag tile held beside the scores: stated, an RTX PRO 6000's Mamba-3 output launch
        # stated 268 registers at every output block, past a thread's 255, where ptxas held it at 218.
        lags = masks(rows, rows) if family.products_overlap else []
        stages = ([f32(rows, rows)] * 3 + lags + parts + gated,)
    # The keys staged as they arrive, a token a row: `Kᵀ`'s depth its stage's columns, a whole swizzle of it
    # a load (`swizzle`, `_output_swizzle`'s, its fragments stated at that depth; row 2943).
    scored = product_fragments(call, (given, rows, call.block), (given, call.block, rows),
                               rhs_transposed=True, rhs_swizzle=swizzle)
    # The phases apart at every output width: the first step's scores staged (its branch) before the value
    # block's products issue, the step's order whether it walks one value block or many (joined, the need
    # is overstated and refused, row 6233); its compile certifies what this states (`tuning`'s spill
    # refusal).
    steps = call.value_width // bv
    return Held(carried=prefixes + _normed_carried(rows, bv, steps, normed, call.pair_blocks),
                phases=(values + products, *(stage + scored for stage in stages),
                        *_normed_phases(rows, bv, normed)))


def _normed_step(normed: Normed, family, out, index, carry, *, steps: int, bv: int, place: tuple, refs: tuple,
                 rows) -> tuple:
    """The epilogue's step (`Normed`): the value block's output `out` read back and its hook's statistic of
    it (and its block of the sides) summed into each row's sums (`carry`'s first), the block held for the
    walk's read (`_normed_read`): carried itself where the row is one block, else in the rows' own shared
    tile (`rows`, a head's whole value rows, staged apart from every store's landing). Returns the carry
    the next step takes."""
    read = out.astype(normed.read)
    wide = read.astype(jnp.float32)
    sides = _sides(normed, family, refs, place, index, bv, normed.reads)
    sums = carry[0] + normed.statistic(wide, *sides)
    if steps == 1:
        return sums, wide
    # Each block its own `[chunk, bv]` tile staged as layout inference stages a landing's (`swizzling.staged`
    # unstated): a product layout's store into a plain tile has no transfer plan on a Hopper.
    rows.at[index][...] = read
    return (sums,)


def _normed_read(normed: Normed, family, carry, *, steps: int, bv: int, columns, place: tuple, refs: tuple,
                 rows, landing) -> None:
    """The epilogue's read past the walk (`mosaic.Walk.read`): each block of each row through its hook's
    `fn` with the rows' totals (`carry`'s first) and its block of the sides, stored to the output (`refs`'
    first): the one block carried, or each read back from the rows' shared tile, each thread the entries it
    wrote."""
    out_ref, apply = refs[0], normed.fn
    assert apply is not None, "an emitting epilogue reads no row back (`Normed.emits`)"
    every = tuple(range(len(normed.axes)))
    for block in range(steps):
        row = carry[1] if steps == 1 else family.tile_of(rows.at[block])
        sides = _sides(normed, family, refs, place, block, bv, every)
        normalized = apply(row.astype(jnp.float32), carry[0], *sides)
        family.stored([normalized.astype(out_ref.dtype)], [out_ref.at[columns(block)]], smem=landing["out"])


def _sides(normed: Normed, family, refs: tuple, place: tuple, block, bv: int,
           taken: tuple[int, ...]) -> tuple:
    """The epilogue's sides `taken` at value block `block` (`_output_refs`' sides), fp32, each indexed along
    its axes by the program's `place` (`(rows, head)`: the chunk's rows and its value head) and the block's
    head-local columns, so a side names a head only where it holds one (a gate `[R, HV, Dv]`, a weight
    `[Dv]` every head shares): a tile where it has rows, else its columns' vector."""
    rows, head = place
    at = {'rows': rows, 'heads': head, 'columns': pl.ds(block * bv, bv)}

    def loaded(axes, ref):
        view = ref.at[tuple(at[axis] for axis in axes)]
        if 'rows' in axes:
            return family.tile_of(view)
        return family.columns_of(view)

    return tuple(loaded(normed.axes[side], refs[1 + side]).astype(jnp.float32) for side in taken)


def _output_walk(normed: Normed | None, family, views: dict, produced, *, prologue, chunk: int, steps: int,
                 bv: int, refs: tuple, rows, columns, place: tuple, landing, blocks: int = 1,
                 once: dict | None = None) -> mosaic.Walk:
    """`output_launch`'s walk of its `steps` value blocks, each step's output `produced(index, slots,
    loaded)` stored at its block's columns (`columns`, `refs`' first, `_output_refs`); under an epilogue
    (`normed`) its rows' sums of squares carried across the steps, zero as the chunk starts, with a row of
    one block itself (`_normed_step`), and the rows normalized past the walk (`_normed_read`,
    `mosaic.Walk.read`); an emitting one's (`Normed.emits`) each of the chunk's `blocks` blocks of rows
    (`Call.pair`) stored as produced, its rows' sums carried a block each and emitted past the walk. `once`
    the views of the streams it loads once a tile (`mosaic.Walk.once`)."""
    once = once or {}
    if normed is None:
        def step(index, slots, carry, accumulators, loaded=None):
            def store(rows, out):
                family.stored([out.astype(refs[0].dtype)], [refs[0].at[rows, columns(index)[1]]],
                              smem=landing["out"])

            produced(index, slots, loaded, store)
            return carry, accumulators

        return mosaic.Walk(views, step, steps=steps, prologue=prologue, once=once)
    norm = normed
    if norm.emits:
        pair = chunk // blocks
        span, head = place

        def emitting_step(index, slots, carry, accumulators, loaded=None):
            # Each block of rows stored as produced (`produced` gives them in order), its statistic the
            # norm's of what it stored (the layer's own norm reads the stored output).
            totals: list = []

            def store(rows, out):
                out = out.astype(refs[0].dtype)
                family.stored([out], [refs[0].at[rows, columns(index)[1]]], smem=landing["out"])
                sides = _sides(norm, family, refs, (rows, head), index, bv, norm.reads)
                totals.append(carry[len(totals)] + norm.statistic(out.astype(jnp.float32), *sides))

            produced(index, slots, loaded, store)
            assert len(totals) == blocks, f"{len(totals)} blocks of rows stored of {blocks}"
            return tuple(totals), accumulators

        def emitted(carry, sums):
            for block, total in enumerate(carry):
                family.stored([total], [refs[-1].at[head, pl.ds(span.start + block * pair, pair)]],
                              smem=landing["totals"])

        return mosaic.Walk(views, emitting_step, steps=steps, prologue=prologue,
                           carry=tuple(family.as_row(family.zeros((pair,))) for _ in range(blocks)),
                           read=emitted, once=once)
    epilogue = {"steps": steps, "bv": bv, "refs": refs, "rows": rows, "place": place}

    def normed_step(index, slots, carry, accumulators, loaded=None):
        # The chunk's rows whole, as the epilogue normalizes them (one block of rows: `chunk_forward` norms
        # a call of several after its launches).
        found: list = []
        produced(index, slots, loaded, lambda rows, out: found.append(out))
        (out,) = found
        return _normed_step(norm, family, out, index, carry, **epilogue), accumulators

    carry = (family.as_row(family.zeros((chunk,))), *((family.zeros((chunk, bv)),) if steps == 1 else ()))
    return mosaic.Walk(views, normed_step, steps=steps, prologue=prologue, carry=carry, once=once,
                       read=lambda carry, sums: _normed_read(norm, family, carry, columns=columns,
                                                             landing=landing, **epilogue))


def _columns(span, first: int, bv: int, block):
    """Value block `block`'s columns of a head's `[R, HV * Dv]` rows from its first column `first`, over the
    chunk's rows `span`."""
    return span, pl.ds(first + block * bv, bv)


def _output_refs(refs, normed: Normed | None) -> tuple:
    """The output launch's refs past its write gate's, `(skip's, outputs)`: the skip's (none or one), then
    the output's, and under an epilogue (`normed`) each side's, then an emitting one's totals
    (`Normed.emits`), as `output_launch` passes and returns them (`_normed_step`'s `refs`)."""
    if normed is None:
        return refs[:-1], (refs[-1],)
    sides, outputs = len(normed.axes), 1 + normed.emits
    skip_ref, ours = refs[:-(sides + outputs)], refs[-(sides + outputs):]
    side_refs, out_refs = ours[:sides], ours[sides:]
    return skip_ref, (out_refs[0], *side_refs, *out_refs[1:])


def _normed_staging(normed: Normed | None, chunk: int, bv: int, value_width: int, staging: tuple) -> tuple:
    """`output_launch`'s staging with its epilogue's (`normed`): the head's whole value rows read back across
    the steps a staged tile of their own where a row is more than one block (a row of one block carried), an
    emitting one's none (`Normed.emits`: its blocks stored as computed)."""
    if normed is None or normed.emits or bv == value_width:
        return staging
    return (*staging, swizzling.staged((value_width // bv, chunk, bv), jnp.dtype(normed.read)))


def _output_types(call: Call, bv: int, out_dtype, normed: Normed | None) -> tuple:
    """`output_launch`'s outputs' types and its stores' landing tiles: the output `[R, HV * Dv]` in
    `out_dtype`, landed a block of `Call.pair` rows and a value block at a time, and an emitting epilogue's
    rows' totals `[HV, R]` fp32 (`Normed.emits`), landed a block of rows at a time."""
    out_type = TokenLaid((call.rows, call.heads * call.value_width), 0, jnp.dtype(out_dtype))
    landing = {"out": ((call.pair, bv), out_dtype)}
    if normed is None or not normed.emits:
        return out_type, landing
    return ((out_type, TokenLaid((call.heads, call.rows))),
            {**landing, "totals": ((call.pair,), jnp.float32)})


def _paired_output(call: Call, slots, loaded: tuple, staged: Sequence, beta_ref, entered, store: Callable, *,
                   skip, h, first, index, scale: float, memory_scale=None, looped: bool = False) -> None:
    """`output_launch`'s step under a decay a head, a block of the chunk's rows at a time (`Call.pair`):
    the chunk's scores a block of pairs `(r, b)`, `b <= r`, staged once, at the first step (`triangle`,
    `algebra.chunk_scores`), then each row block's memory's and pairs' products (`algebra.chunk_output`),
    with `skip`'s `D v` where given, to `store(rows, out)` before the next block's, so registers hold a
    block's alone; its prefix `loaded` (`mainloop.prefix_reader`'s, read where it is used). `looped`
    (`_looped`): the row blocks a loop, each one's pairs' products a loop over its blocks into one
    accumulator, its staged pairs one tile (`_output_streams`) a block of `pair` rows each at its place."""
    pair, blocks, family, held = call.pair, call.pair_blocks, call.family, call.held
    rows_of, columns_of = loaded
    columns = call.width // call.block

    def tile(name, operand, b, c=None):
        return stream_tile(slots, name, operand, rows=pl.ds(b * pair, pair),
                           columns=None if c is None else pl.ds(c * call.block, call.block))

    def pairs(r, b):
        # Block `(r, b)`'s staged parts: its own tile, or its rows of the one tile.
        place = triangle(r, b)
        return (tuple(ref.at[pl.ds(place * pair, pair)] for ref in staged[0]) if looped
                else staged[place])

    def scored(r, b, behind: int, carry=None):
        gated = family.columns_of(beta_ref.at[h, pl.ds(first + b * pair, pair)]) if call.gated_keys else None
        operands.staged(call, algebra.chunk_scores(
            functools.partial(tile, "queries", call.given, r),
            functools.partial(tile, "keys", call.given, b), columns, rows_of(r), held.dtype,
            Issuer(call), laid=columns_of(b), column_scale=gated,
            apart=call.apart, behind=behind, plain=call.plain_decays), pairs(r, b))
        return carry

    @pl.when(index == 0)
    def _():
        if not looped:
            for r in range(blocks):
                for b in range(r + 1):
                    scored(r, b, (r - b) * pair)
            return
        # The blocks of pairs a diagonal at a time, `d` blocks below it, each a loop over its column blocks:
        # its rows' distance from its columns (`behind`) a constant of the scores' derived forms.
        for d in range(blocks):
            jax.lax.fori_loop(0, blocks - d, lambda b, carry, d=d: scored(b + d, b, d * pair, carry), None)

    issue = Issuer(call)

    def row_block(r, carry=None):
        def local(memory):
            def product(b):
                return Parts(pairs(r, b), held.dtype), tile("values", held, b)

            if looped:
                def one(b, acc):
                    return issue.summed([("local", *product(b))], into=acc)

                # Reuse the decayed memory's accumulator for a long row of score blocks.
                return jax.lax.fori_loop(0, r + 1, one, family.as_tile(memory)) * scale
            if r == 0:
                return algebra.readout(memory, *product(0), scale, issue)
            summed = issue.summed([("local", *product(b)) for b in range(r + 1)])
            return memory * scale + summed * scale

        decay = algebra.raised_decay(rows_of(r), plain=call.plain_decays)
        out = algebra.chunk_output(functools.partial(tile, "queries", call.given, r), entered, columns,
                                   decay, local, issue, memory_scale=memory_scale)
        if skip is not None:
            out = out + skip * tile("values", held, r).value().astype(jnp.float32)
        store(pl.ds(first + r * pair, pair), out)
        return carry

    if looped:
        jax.lax.fori_loop(0, blocks, row_block, None)
    else:
        for r in range(blocks):
            row_block(r)


@building(lambda launch: ("recurrence_output",))
def output_launch(q, k, h, corrected, prefix: tuple, taken, beta, call: Call, tiles: Tiles, *, scale: float,
                  out_dtype, scores=None, skip=None, normed: Normed | None = None, sides: tuple = (),
                  turn_loads=None):
    """Each chunk's output `[R, HV * Dv]` in `out_dtype`, a program a chunk and value head and a step each
    value block, under the decay's `prefix` (`chunk_forward._Run`'s): under a decay a head its own pairs'
    scores taken once, at the first step, and staged for every block's (`algebra.chunk_scores`,
    `chunk_output`), under one a key dimension the intra launch's (`scores`, `_intra`;
    `algebra.key_decayed_output`). Where the write gate takes the keys' side (`Call.gated_keys`) the scores'
    columns take `beta` `[HV, R]` before they are rounded, and a `skip` `[HV]` adds `D v` from the values the
    step holds (there the corrected ones). A `normed` call's rows leave through its row hook, its `sides`
    laid over the output's `[R, HV * Dv]` as their axes say (`_normed_step`, `_normed_staging`). The memories
    `h` are read as `Call.entered` gives them: a limbed call's leading limb alone. A decay a head's chunk
    walked a block of `Call.pair` rows at a time (`_paired_output`), its operands read once. An emitting
    epilogue's (`Normed.emits`) returns its rows' totals `[HV, R]` fp32 beside the output."""
    chunk, pair, blocks = call.chunk, call.pair, call.pair_blocks
    paired = blocks * (blocks + 1) // 2
    assert skip is None or call.gated_keys, "a skip reads the values a call whose keys take the gate holds"
    width, value_width, bv = call.width, call.value_width, tiles.output_block
    held, memories, family = call.held, call.entered, call.family
    steps = value_width // bv
    # A decay a head's prefix read as a row's vectors and as a column's, each from its own operand; a key
    # dimension's a key block at a time (`_gated_queries`).
    prefixes = prefix if call.per_key else (*prefix, *prefix)

    def program(at, q_ref, k_ref, h_ref, v_ref, *refs, streams, staging, landing):
        prefix_refs, (_taken_ref, beta_ref, *refs) = refs[:len(prefixes)], refs[len(prefixes):]
        loads_ref, refs = (refs[0], refs[1:]) if turn_loads is not None else (None, refs)
        skip_ref, outputs = _output_refs(refs, normed)
        n, h = at["chunks"], at["heads"]
        first = n * chunk
        span = pl.ds(first, chunk)
        tiles_staged = 1 if looped else paired
        staged, rows = ((staging[0], staging[1:]) if call.per_key
                        else (staging[:tiles_staged], staging[tiles_staged:]))
        load_scale = turn_load_scale(family, loads_ref, n)
        if call.per_key:
            given = {"scores": held.views(k_ref, first, chunk, h * chunk, chunk)}
        else:
            given = {name: call.given.views(ref, first, chunk, h // call.group * width, width)
                     for name, ref in (("queries", q_ref), ("keys", k_ref))}
        # Step `i` the `i`-th value block: its columns of the memory entered and of the values.
        entering = memories.views(h_ref, (n * call.heads + h) * width, width, 0, value_width)
        views = {**stream_views(lambda i: (0, 0), **given),
                 **stream_views(lambda i: (0, i), entered=entering,
                                values=held.views(v_ref, first, chunk, h * value_width, value_width))}
        # The blocks every value block's step reads alike loaded once a tile (`_output_once`).
        once_views = {name: view for name, view in views.items() if name in once}
        views = {name: view for name, view in views.items() if name not in once}
        # A decay a head's prefix a block of rows at a time (`mainloop.prefix_reader`), from global memory:
        # streamed, four more rings' bookkeeping spills a wide value block's output.
        prologue = None if call.per_key else functools.partial(prefix_reader(
            call, dict(zip(head_names(call) + head_names(call, column=True), prefix_refs, strict=True)), h,
            streamed=False, first=first), None)

        def produced(index, slots, loaded, store):
            def block(name, operand, c, *, along_rows=False):
                place = pl.ds(c * call.block, call.block)
                return stream_tile(slots, name, operand,
                                   **({"rows": place} if along_rows else {"columns": place}))

            entered = functools.partial(block, "entered", memories, along_rows=True)
            if not call.per_key:
                assert loaded is not None, "a decay a head's prefix loads in the prologue"
                _paired_output(call, slots, loaded, staged, beta_ref, entered, store,
                               # The head's `D` as its family reads an entry, the backward's alike (a TPU
                               # core's staged word: its operands lie in HBM, which no load reads).
                               skip=family.entry_of(skip_ref[0], h) if skip_ref else None,
                               h=h, first=first, index=index,
                               scale=scale, memory_scale=load_scale, looped=looped)
                return
            local, *gated = staged

            # Each key block's gated queries staged once, at the first step, for every value block's
            # product: computed each step, they were live across the walk's steps beside each one's sum.
            @pl.when(index == 0)
            def _():
                _gated_queries(call, (q_ref, *prefix_refs), first, h, scale, gated, memory_scale=load_scale)

            store(span, algebra.key_decayed_output(
                lambda c: Parts(gated[c], call.given.dtype), entered, width // call.block,
                stream_tile(slots, "scores", held).value().astype(jnp.float32),
                stream_tile(slots, "values", held), Issuer(call, {"local": local}).summed))

        return _output_walk(normed, family, views, produced, prologue=prologue, chunk=chunk, steps=steps,
                            bv=bv, refs=outputs, rows=rows[0] if rows else None, once=once_views,
                            columns=functools.partial(_columns, span, h * value_width, bv), place=(span, h),
                            landing=landing, blocks=call.pair_blocks)

    looped = _looped(call, normed)
    streamed, staging = _output_streams(call, bv, looped=looped)
    once = _output_once(call, steps)
    walked, held_once = ({name: block for name, block in streamed.items() if (name in once) == loaded}
                         for loaded in (False, True))
    out_type, landing = _output_types(call, bv, out_dtype, normed)
    # The chunk's scores once (the intra launch's under a decay a key dimension), then each value block's
    # memory and local products, a decay a head's a block of pairs each up to the diagonal: the model's.
    local = (2 * chunk * chunk * value_width if call.per_key
             else 2 * pair * pair * paired * (width + value_width))
    model = local + 2 * chunk * width * value_width
    staging = _normed_staging(normed, pair, bv, value_width, staging)
    swizzle = None if call.per_key else _output_swizzle(call, bv, staging, landing, normed=normed)
    keys = None if swizzle is None else call.given.parted("keys").swizzled(swizzle)
    # Its kernel named `recurrence_output` as the profiles and the gate know it (`launch_kernel` names a
    # launch for the function its program is defined in, here `output_launch`).
    inputs = (q, k if scores is None else scores, h, corrected, *prefixes, taken)
    # The memories charged as it streams them (`Call.entered`): a limbed call's leading limb alone.
    return launch_kernel(program, call, rows=0, out_type=out_type, grid=(call.chunks, call.heads),
                         name="recurrence_output", grid_names=("chunks", "heads"), blocks=walked,
                         once=held_once or None, stages=1,
                         live=chunk_liveness(len(inputs) - 1), steps=steps, model=model,
                         held=_output_held(call, bv, swizzle, normed=normed), staging=staging,
                        landing=landing,
                        # Persistent, an epilogue's rows normalized past each tile's walk (`Walk.read`).
                        persistent=True, reduces=held.parts > 1 or normed is not None,
                        swizzles=keys, read={2: memories.shape(value_width)})(
        *inputs, beta, *(() if turn_loads is None else (turn_loads,)),
        *(() if skip is None else (skip.astype(jnp.float32),)), *sides)
