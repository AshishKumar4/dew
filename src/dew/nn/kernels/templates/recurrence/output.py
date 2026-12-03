"""The recurrence template's output launch (`mainloop`'s list: output): each chunk's output from the memory
it entered and its own pairs (`algebra.chunk_output`, `key_decayed_output`), the memories and corrected
values the states walk wrote read back, on the mainloop's machinery."""

import dataclasses
import functools
from collections.abc import Callable

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import mosaic_gpu as plgpu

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
    held_tile,
    launch_kernel,
    masks,
    product_fragments,
    staging_tiles,
    stream_blocks,
    stream_tile,
    stream_views,
)
from dew.nn.kernels.templates.resources import largest_live_set


@dataclasses.dataclass(frozen=True)
class Normed:
    """The output launch's epilogue: each token's value row of a head read back in `read` (its norm's
    `read_in`, else fp32) through a row hook (`templates.hooks.RowHook`, `norms.norm_row_hook`): its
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


def _output_streams(call: Call, bv: int) -> tuple[dict, tuple]:
    """`output_launch`'s streamed blocks and its staging tiles at value blocks `bv` wide: a value block's
    memory entered (as the output reads it, `Call.entered`) and values; under a decay a head the queries and
    keys, the scores staged once for every value block's product; under one a key dimension the intra launch's
    scores, and each key block's gated queries staged, their queries and prefix read from global memory at the
    first step alone (`_gated_queries`), no stream's slots held for the walk: streamed, the queries' and two
    fp32 prefixes' slots (a compensated prefix's halves) staged Kimi delta attention's output at 147,456 bytes
    at every value block, past a 99 KB part's block (an sm86's, sm89's and sm120's: its call the port's there,
    jsf-kda-derive)."""
    chunk = call.chunk
    width, held, memories = call.width, call.held, call.entered
    queries = {} if call.per_key else {"queries": ((chunk, width), call.given)}
    if call.per_key:
        given = {"scores": ((chunk, chunk), held)}
        # The local product's staged scores, then each key block's gated queries.
        staging = (staging_tiles(held, (chunk, chunk)) + staging_tiles(call.given, *[(chunk, call.block)]
                                                                       * (width // call.block)),)
    else:
        given = {"keys": ((chunk, width), call.given)}
        staging = staging_tiles(held, (chunk, chunk))
    blocks = stream_blocks(**queries, entered=((width, bv), memories), values=((chunk, bv), held), **given)
    return blocks, staging


def _gated_queries(call: Call, refs: tuple, row, h, scale: float, staged) -> None:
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

    # Every key block's reads issued before any is gated and staged, so their latencies overlap: a block at a
    # time, each waited on its own, 15% of a GH200's Kimi Linear output launch's samples (M-JS-272).
    read_blocks = [(read(call.given, q_ref, h // call.group * width + c * call.block),
                    tuple(read(call.gates, ref, h * width + c * call.block) for ref in prefix_refs))
                   for c in range(len(staged))]
    for (query, decays), tile in zip(read_blocks, staged, strict=True):
        operands.staged(call, algebra.key_gated(query, decays, scale), tile)


def _output_swizzle(call: Call, bv: int, staging: tuple, landing: dict, *, normed: bool = False) -> int:
    """The swizzle `output_launch` stages its keys at under a decay a head (`Kᵀ` read transposed, each load a
    whole swizzle of its depth, `Family.rhs_fragment_depth`): the widest its key rows fill, and where products
    read their operands from shared memory the memory's value-block rows too, whose consumer thread's
    registers fit (`_output_held`, an epilogue's (`normed`) among them, beside its addresses into its
    `staging` and `landing` tiles), halved down
    to the narrowest Mosaic stages; the narrowest where none fits, which the launch then refuses.
    Nemotron-H 4B's SSD output held a bf16 key block's whole 64-column depth at 128 bytes, 255 registers
    and a spill on an A100; at 64 bytes, 32 columns, it compiled within them (row 2943). Warpgroup MMA reads
    a product's two operands at one transform, and the queries are the left operand of the scores' product
    and the memory's (`Q Kᵀ`, `Q H`): the keys' swizzle is the memory's, which a 32-wide bf16 block's rows
    fill at 64 bytes, and at the keys' 128 Mosaic GPU found no layout for the launch."""
    family = call.family
    swizzle = resources.widest_swizzle(call.given.stored, call.width)
    if not family.operands_in_registers:
        swizzle = min(swizzle, family.right_swizzle(call.entered.stored, bv))
    while swizzle > swizzling.NARROWEST_SWIZZLE_BYTES and (
            _output_held(call, bv, swizzle, normed=normed).registers(family, addressed(staging, landing))
            > family.registers(1)):
        swizzle //= 2
    return swizzle


def _normed_carried(chunk: int, bv: int, steps: int, normed: bool) -> list:
    """An epilogue's carried tiles (`_normed_step`): its rows' sums of squares, a row's vector, and where the
    row is one value block, the block read back itself."""
    if not normed:
        return []
    return [(chunk, 1, jnp.float32), *([f32(chunk, bv)] if steps == 1 else [])]


def _normed_phases(chunk: int, bv: int, normed: bool) -> tuple:
    """An epilogue's read (`_normed_read`): a block's read-back row, its gate and its normalized values, with
    the weight's column vector."""
    return ([f32(chunk, bv)] * 3 + [(1, bv, jnp.float32)],) if normed else ()


def _output_held(call: Call, bv: int, swizzle: int | None = None, *, normed: bool = False) -> Held:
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
    chunk = call.chunk
    held, memories, given, family = call.held, call.entered, call.given, call.family
    products = largest_live_set(
        product_fragments(call, (given, chunk, call.block), (memories, call.block, bv)),
        product_fragments(call, (held, chunk, chunk), (held, chunk, bv)))
    if call.per_key:
        # One accumulator for every product (`Issuer.summed`) beside the values, the intra launch's scores
        # in fp32 and their masked narrow form; apart from it, at the first step, the key blocks' gated
        # queries, staged before any product (an A100's held 64- and 128-wide value blocks at 247 registers,
        # an H100's 128-wide at 248).
        values = [f32(chunk, bv), *held_tile(held, chunk, bv), f32(chunk, chunk),
                  *held_tile(held, chunk, chunk),
                  *products]
        # Every key block's queries (their parts joined in fp32) and prefix read before any is gated
        # (`_gated_queries`), one block's gating at a time beside them.
        query = held_tile(given, chunk, call.block) if given.parts == 1 else [f32(chunk, call.block)]
        read = (query + [f32(chunk, call.block)] * call.prefix_limbs) * (call.width // call.block - 1)
        return Held(carried=_normed_carried(chunk, bv, call.value_width // bv, normed),
                    phases=(values, [f32(chunk, call.block)] * (2 + call.prefix_limbs) + read,
                            *_normed_phases(chunk, bv, normed)))
    # Accurate three-part products each take a fresh accumulator (`Issuer.apart`), the memory's output
    # beside the local product's sums: two stated, an unrounded fp32 write gate's output was admitted where
    # ptxas serialized its warpgroup MMAs (C7512, sm90; armada output-values-fresh-sums). Two parts issue
    # into one accumulator a product (`Issuer.__call__`), each key block's memory product its own beside
    # the local product's, all in flight at once (`algebra.chunk_output`): two stated, a 192-wide value
    # head's output stated 248 registers where its three accumulators alone held 288 and ptxas serialized
    # them (C7512, row 7151).
    fresh = (max(len(product.terms(given.parts, memories.parts)),
                 len(product.terms(held.parts, held.parts)))
             if family.products_overlap and max(given.parts, memories.parts, held.parts) > 2 else 1)
    memory = call.width // call.block if fresh == 1 else 1
    values = ([f32(chunk, bv)] * (memory + fresh if family.products_overlap else 1)
              + held_tile(held, chunk, bv))
    # The prologue's high and low prefixes as a row's vectors, read by the first step's scores and by every
    # value block's output (`algebra.chunk_output`'s decay), held across the walk: unstated, a 192-wide value
    # head's output stated 248 registers, its budget, where ptxas took 254 and serialized its warpgroup MMAs
    # (C7512; the resource gate's training forward, FS-GATEFWD-908471231). An fp32 call's, a column's too,
    # across the first step's envelope where products overlap: unstated, Qwen3.5's fp32 forward claimed 2
    # programs an H100 at 204 registers, whose cap spilled 16 bytes (jsf-owncap).
    split = family.products_overlap and held.parts > 1
    prefixes = [f32(chunk, 4)] * 2 + ([f32(32, chunk)] * 2 if split else [])
    # A write gate on the keys' side scales the scores' columns (`chunk_scores`' `column_scale`): its vector
    # across a thread's columns, 16 fragments on a 64-wide tile (the lowered liveness of Nemotron-H 4B's SSD
    # output, ssd-evidence5 at 97a10a66b; row 2943).
    gated = [f32(chunk, chunk // 2)] if call.gated_keys else []
    parts = held_tile(held, chunk, chunk) if held.parts > 1 else []
    if family.products_overlap and given.parts > 2:
        # Accurate three-part products (`Issuer.apart`) overlap every term's fresh sum, then the decay and
        # mask apply, then the scores split into parts (`algebra.chunk_scores`), each stage's tiles dead
        # before the next's: one stage at a time. One sum priced accepted an unrounded fp32 write gate whose
        # output ptxas serialized (C7512); every stage at once stated 384 registers where ptxas held an fp32
        # rated scan's output at 248 spilling none, least 240 (the six sums alone; armada
        # recurrence-disjoint-score-proof).
        sums = len(product.terms(given.parts, given.parts))
        stages = ([f32(chunk, chunk)] * sums + gated, [f32(chunk, chunk)] * 3 + masks(chunk, chunk) + gated,
                  [f32(chunk, chunk)] * 2 + parts + gated)
    else:
        stages = ([f32(chunk, chunk)] * 3 + masks(chunk, chunk) + parts + gated,)
    # The keys staged as they arrive, a token a row: `Kᵀ`'s depth its stage's columns, a whole swizzle of it
    # a load (`swizzle`, `_output_swizzle`'s; a 128-byte one's 64 bf16 columns held Nemotron-H 4B's SSD
    # output 48 registers past a model of 16, 255 and a spill on an A100, where it stated 216; row 2943).
    scored = product_fragments(call, (given, chunk, call.block), (given, call.block, chunk),
                               rhs_transposed=True, rhs_swizzle=swizzle)
    # The phases apart at every output width: the first step's scores staged (its branch) before the value
    # block's products issue, the step's order whether it walks one value block or many. Joined for a walk
    # of several, an A100's bf16 output with no delta rule was stated 304 registers at a 32-wide block and
    # 272 at 16 and taken at neither, where ptxas held them at 255 and 238 spilling none (row 6233); its
    # compile certifies what this states (`tuning`'s spill refusal).
    return Held(carried=prefixes + _normed_carried(chunk, bv, call.value_width // bv, normed),
                phases=(values + products, *(stage + scored for stage in stages),
                        *_normed_phases(chunk, bv, normed)))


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
    # unstated): a product layout's store into a plain tile has no transfer plan on a Hopper (M-JS-324c2's
    # GH200 lowering).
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
            return plgpu.load(view, layout=family.layout, optimized=False)
        return family.columns_of(view)

    return tuple(loaded(normed.axes[side], refs[1 + side]).astype(jnp.float32) for side in taken)


def _output_walk(normed: Normed | None, family, views: dict, produced, *, prologue, chunk: int, steps: int,
                 bv: int, refs: tuple, rows, columns, place: tuple, landing) -> mosaic.Walk:
    """`output_launch`'s walk of its `steps` value blocks, each step's output `produced(index, slots,
    loaded)` stored at its block's columns (`columns`, `refs`' first, `_output_refs`); under an epilogue
    (`normed`) its rows' sums of squares carried across the steps, zero as the chunk starts, with a row of
    one block itself (`_normed_step`), and the rows normalized past the walk (`_normed_read`,
    `mosaic.Walk.read`)."""
    if normed is None:
        def step(index, slots, carry, accumulators, loaded=None):
            out = produced(index, slots, loaded)
            family.stored([out.astype(refs[0].dtype)], [refs[0].at[columns(index)]], smem=landing["out"])
            return carry, accumulators

        return mosaic.Walk(views, step, steps=steps, prologue=prologue)
    norm = normed
    if norm.emits:
        def emitting_step(index, slots, carry, accumulators, loaded=None):
            # The block as stored, its statistic the norm's of what it reads back (the layer's own norm reads
            # the stored output).
            out = produced(index, slots, loaded).astype(refs[0].dtype)
            family.stored([out], [refs[0].at[columns(index)]], smem=landing["out"])
            sides = _sides(norm, family, refs, place, index, bv, norm.reads)
            return (carry[0] + norm.statistic(out.astype(jnp.float32), *sides),), accumulators

        def emitted(carry, sums):
            span, head = place
            family.stored([carry[0]], [refs[-1].at[head, span]], smem=landing["totals"])

        return mosaic.Walk(views, emitting_step, steps=steps, prologue=prologue,
                           carry=(family.as_row(family.zeros((chunk,))),), read=emitted)
    epilogue = {"steps": steps, "bv": bv, "refs": refs, "rows": rows, "place": place}

    def normed_step(index, slots, carry, accumulators, loaded=None):
        out = produced(index, slots, loaded)
        return _normed_step(norm, family, out, index, carry, **epilogue), accumulators

    carry = (family.as_row(family.zeros((chunk,))), *((family.zeros((chunk, bv)),) if steps == 1 else ()))
    return mosaic.Walk(views, normed_step, steps=steps, prologue=prologue, carry=carry,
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
    `out_dtype`, landed a value block at a time, and an emitting epilogue's rows' totals `[HV, R]` fp32
    (`Normed.emits`), landed a chunk's row at a time."""
    out_type = jax.ShapeDtypeStruct((call.rows, call.heads * call.value_width), out_dtype)
    landing = {"out": ((call.chunk, bv), out_dtype)}
    if normed is None or not normed.emits:
        return out_type, landing
    return ((out_type, jax.ShapeDtypeStruct((call.heads, call.rows), jnp.float32)),
            {**landing, "totals": ((call.chunk,), jnp.float32)})


@building(lambda launch: ("recurrence_output",))
def output_launch(q, k, h, corrected, prefix: tuple, taken, beta, call: Call, tiles: Tiles, *, scale: float,
                  out_dtype, scores=None, skip=None, normed: Normed | None = None, sides: tuple = ()):
    """Each chunk's output `[R, HV * Dv]` in `out_dtype`, a program a chunk and value head and a step each
    value block, under the decay's `prefix` (`chunk_forward._Run`'s): under a decay a head its own pairs'
    scores taken once, at the first step, and staged for every block's (`algebra.chunk_scores`,
    `chunk_output`), under one a key dimension the intra launch's (`scores`, `_intra`;
    `algebra.key_decayed_output`). Where the write gate takes the keys' side (`Call.gated_keys`) the scores'
    columns take `beta` `[HV, R]` before they are rounded, and a `skip` `[HV]` adds `D v` from the values the
    step holds (there the corrected ones). A `normed` call's rows leave through its row hook, its `sides`
    laid over the output's `[R, HV * Dv]` as their axes say (`_normed_step`, `_normed_staging`). The memories
    `h` are read as `Call.entered` gives them: a limbed call's leading limb alone. An emitting epilogue's
    (`Normed.emits`) returns its rows' totals `[HV, R]` fp32 beside the output."""
    chunk = call.chunk
    assert skip is None or call.gated_keys, "a skip reads the values a call whose keys take the gate holds"
    width, value_width, bv = call.width, call.value_width, tiles.output_block
    held, memories, family = dataclasses.replace(call.held, rows=call.rows), call.entered, call.family
    steps = value_width // bv
    # A decay a head's prefix read as a row's vectors and as a column's, each from its own operand; a key
    # dimension's a key block at a time (`_gated_queries`).
    prefixes = prefix if call.per_key else (*prefix, *prefix)

    def program(at, q_ref, k_ref, h_ref, v_ref, *refs, streams, staging, landing):
        prefix_refs, (_taken_ref, beta_ref, *refs) = refs[:len(prefixes)], refs[len(prefixes):]
        skip_ref, outputs = _output_refs(refs, normed)
        n, h = at["chunks"], at["heads"]
        row, span = n * chunk, pl.ds(n * chunk, chunk)
        staged, *rows = staging
        if call.per_key:
            given = {"scores": held.views(k_ref, row, chunk, h * chunk, chunk)}
        else:
            given = {name: call.given.views(ref, row, chunk, h // call.group * width, width)
                     for name, ref in (("queries", q_ref), ("keys", k_ref))}
        # Step `i` the `i`-th value block: its columns of the memory entered and of the values.
        entering = memories.views(h_ref, (n * call.heads + h) * width, width, 0, value_width)
        views = {**stream_views(lambda i: (0, 0), **given),
                 **stream_views(lambda i: (0, i), entered=entering,
                                values=held.views(v_ref, row, chunk, h * value_width, value_width))}

        def prologue():
            """A decay a head's prefix as a row's vectors and a column's, from global memory before the walk
            waits on its tiles. Not streamed: four more rings' stream bookkeeping spilled a value block 64
            wide's output (388 bytes on an H100's, 0a261aae0)."""
            rows, columns = prefix_refs[:len(prefix)], prefix_refs[len(prefix):]
            return (tuple(family.rows_of(ref.at[h, span]) for ref in rows),
                    tuple(family.columns_of(ref.at[h, span]) for ref in columns))

        def produced(index, slots, loaded=None):
            def block(name, operand, c, *, along_rows=False):
                place = pl.ds(c * call.block, call.block)
                return stream_tile(slots, name, operand,
                                   **({"rows": place} if along_rows else {"columns": place}))

            entered = functools.partial(block, "entered", memories, along_rows=True)
            value = stream_tile(slots, "values", held)
            if call.per_key:
                local, *gated = staged

                # Each key block's gated queries staged once, at the first step, for every value block's
                # product: computed each step, they were live across the walk's steps beside each one's sum.
                @pl.when(index == 0)
                def _():
                    _gated_queries(call, (q_ref, *prefix_refs), row, h, scale, gated)

                out = algebra.key_decayed_output(
                    lambda c: Parts(gated[c], call.given.dtype), entered, width // call.block,
                    stream_tile(slots, "scores", held).value().astype(jnp.float32), value,
                    Issuer(call, {"local": local}).summed)
            else:
                assert loaded is not None, "a decay a head's prefix loads in the prologue"
                (gate, low), laid = loaded
                # The tiles taken before the first step's branch: a slot is the stream's, every step's.
                queries, keys = ([block(name, call.given, c) for c in range(width // call.block)]
                                 for name in ("queries", "keys"))

                @pl.when(index == 0)
                def _():
                    gated = family.columns_of(beta_ref.at[h, span]) if call.gated_keys else None
                    scored = algebra.chunk_scores(
                        queries.__getitem__, keys.__getitem__, width // call.block, gate, low, held.dtype,
                        Issuer(call), laid=laid, column_scale=gated, apart=call.apart)
                    operands.staged(call, scored, staged)

                out = algebra.chunk_output(queries.__getitem__, entered, width // call.block, gate, low,
                                           Parts(staged, held.dtype), value, scale, Issuer(call))
            if skip_ref:
                out = out + skip_ref[0][h] * value.value().astype(jnp.float32)
            return out

        return _output_walk(normed, family, views, produced, prologue=None if call.per_key else prologue,
                            chunk=chunk, steps=steps, bv=bv, refs=outputs, rows=rows[0] if rows else None,
                            columns=functools.partial(_columns, span, h * value_width, bv), place=(span, h),
                            landing=landing)

    blocks, staging = _output_streams(call, bv)
    out_type, landing = _output_types(call, bv, out_dtype, normed)
    # The chunk's scores once (the intra launch's under a decay a key dimension), then each value block's
    # memory and local products: the model's.
    scored = 0 if call.per_key else 2 * chunk * chunk * width
    model = scored + 2 * chunk * (width + chunk) * value_width
    staging = _normed_staging(normed, chunk, bv, value_width, staging)
    swizzle = None if call.per_key else _output_swizzle(call, bv, staging, landing, normed=normed is not None)
    keys = None if swizzle is None else {f"keys{p}": swizzle for p in range(call.given.parts)}
    # Its kernel named `recurrence_output` as the profiles and the gate know it (`launch_kernel` names a
    # launch for the function its program is defined in, here `output_launch`).
    inputs = (q, k if scores is None else scores, h, corrected, *prefixes, taken)
    # The memories charged as it streams them (`Call.entered`): a limbed call's leading limb alone.
    return launch_kernel(program, call, out_type=out_type, grid=(call.chunks, call.heads),
                         name="recurrence_output", grid_names=("chunks", "heads"), blocks=blocks, stages=1,
                         live=chunk_liveness(len(inputs) - 1), steps=steps, model=model,
                         held=_output_held(call, bv, swizzle, normed=normed is not None), staging=staging,
                         landing=landing,
                         # A 16-bit call's takes no reduction (an A100's asked for its tiles' 49152 bytes
                         # alone), but its epilogue's rows' sums of squares. Persistent, an epilogue's rows
                         # normalized past each tile's walk (`mosaic.Walk.read`, which a persistent tile's
                         # plan runs after its last step, `Walk.persisted`).
                         persistent=True, reduces=held.parts > 1 or normed is not None,
                         swizzles=keys, read={2: memories.shape(value_width)})(
        *inputs, beta, *(() if skip is None else (skip.astype(jnp.float32),)), *sides)
