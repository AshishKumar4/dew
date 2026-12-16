"""Each sub-chunk's own pairs under a decay a key dimension, launches of their own beside the factored walks
(`intra._sub_chunk_walk`, `key_backward._key_pairs_back`): the forward's bands (`algebra.key_diagonal_bands`)
and the backward's transpose (`algebra.key_diagonal_pairs_back`), each pair its own decay on the CUDA cores,
as fla_kda's token-parallel diagonal (chunk_kda_fwd_intra_token_parallel) and its gradient; where the call's
layer bounds its decays (`anchored.anchoring`), the forward's one anchored product a key block on the tensor
cores instead, as fla_kda's safe-gate diagonal, each key block its guard failing its pairs each its own decay
(`anchored.step`). Launches of their own, not in the walks, whose registers they would fill (row
5281)."""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Callable, Sequence

import jax
import jax.numpy as jnp
from jax._src.lib.mlir.dialects import llvm
from jax.experimental import pallas as pl
from jax.experimental.mosaic.gpu import utils
from jax.experimental.pallas import mosaic_gpu as plgpu
from jax.extend.mlir import ir
from jax.extend.mlir.dialects import arith, memref, scf

from dew.algebra import scan as prefix_scan
from dew.nn.kernels import recurrence_algebra as algebra
from dew.nn.kernels.templates import gathered, mosaic, native, product, resources, scan
from dew.nn.kernels.templates.recurrence import anchored
from dew.nn.kernels.templates.recurrence.intra import (
    _named,
    copied_by_thread,
    inline_by_thread,
    intra_rows,
    inverse_form,
    own_at,
    own_shape,
    pair_streams,
    pair_views,
    placed_form,
)
from dew.nn.kernels.templates.recurrence.mainloop import (
    Call,
    Held,
    Operand,
    building,
    chunk_liveness,
    clamped_gradient,
    f32,
    finished_form,
    fp32_operand,
    held_tile,
    key_block,
    launch_kernel,
    limb_blocks,
    limb_tiles,
    masks,
    plain_memory,
    resident_key_block,
    stream_blocks,
    stream_tile,
    widest_layout,
)
from dew.nn.kernels.templates.recurrence.token_outputs import TokenLaid
from dew.nn.precision import compensated_add


def own_staging(call: Call, keys: int) -> tuple:
    """The plain tile a key block's keys and its tokens' own decays are staged in for their shifted reads
    (`shifted_keys`): `[2, SUB + C, keys]` fp32, each's block below `SUB` rows a shifted read takes in place
    of the tokens before the chunk (masked); a thread's own reads, which stay in their row's sub-chunk, take
    no pad (`_own_rows`: a pad costs a program a multiprocessor). Its rows are the block's own width apart:
    the accumulator's layout reads a plain tile only at strides whole tiles of 16 columns divide (a stride of
    24 does not lower). At a 16-column block a warp's rows alternate two runs of banks, two of its four rows a
    wavefront on one; at 32 or 64 columns every row starts on the same bank, its four rows a wavefront's
    conflict, which `key_block`'s choice (by registers and residency) does not weigh."""
    return (plain_memory(call.family, (2, algebra.SUB + call.chunk, keys), jnp.float32),)


def _own_rows(call: Call, keyed, decayed, keys: jax.Array, prefix: tuple) -> None:
    """A key block's keys and its tokens' own decays (`algebra.token_decays` of its prefix's limbs `prefix`
    in its decays' form, `algebra.decay_form`, each row against the row before, shifted in registers once a
    block) stored in `keyed` (in its dtype: exact) and `decayed`, the last block's reads of them done first
    and the writes seen before this block's (`mosaic.synced`): `own_bands`' tiles, and `shifted_keys`' rows
    of its staged tile."""
    whole = algebra.decay_form(prefix, plain=call.plain_decays)
    earlier = tuple(call.family.row_shifted(half, 1, period=algebra.SUB, interpret=call.interpret)
                    for half in whole)
    mosaic.synced(call.whole_tiles)
    # The decays formed before either store (formed between them, the own pairs' backward spills).
    decays = algebra.token_decays(whole, earlier, plain=call.plain_decays)
    call.family.written(keyed, keys.astype(keyed.dtype), optimized=False)
    call.family.written(decayed, decays, optimized=False)
    mosaic.synced(call.whole_tiles)



def own_zeroed(call: Call, staged) -> None:
    """`staged`'s (`own_staging`'s) rows below the chunk zeroed, which a shifted read takes for the tokens
    before it and nothing writes: once a program, before its walk, so a row's reads before its sub-chunk are
    finite (`algebra.key_diagonal_pairs_back` masks its strips, not its terms)."""
    pad = staged.shape[1] - call.chunk
    for index in range(2 if pad else 0):
        below = staged.at[index, pl.ds(0, pad)]
        call.family.written(below, call.family.zeros(below.shape), optimized=False)


def shifted_keys(call: Call, staged, keys: jax.Array, prefix: tuple):
    """A key block's keys and its tokens' own decays (`algebra.token_decays` of its prefix `prefix`
    (`intra._prefix`'s limbs) in its decays' form, each row against the row before, shifted in registers
    once a block), each
    offset's reads of them shifted by it (a sub-chunk a group: the pairs a sub-chunk's own), any value where a
    row's source precedes its sub-chunk (masked): stored once in `staged` (`own_staging`) and read at the
    offset's row, not shifted in registers at every offset (`Family.row_shifted`, a lane's two shuffles and
    a select a register for each)."""
    chunk, family = call.chunk, call.family
    width, pad = keys.shape[1], staged.shape[1] - call.chunk
    keyed, decayed = (staged.at[index, pl.ds(pad, chunk), pl.ds(0, width)] for index in range(2))
    _own_rows(call, keyed, decayed, keys, prefix)
    return lambda e: tuple(family.tile_of(staged.at[index, pl.ds(pad - e, chunk), pl.ds(0, width)])
                           for index in range(2))


QUARTERS = 4
"""The threads sharing a pair of rows in `own_bands`, each a run of the key block's columns."""

SPAN = 2 * scan.THREADS // QUARTERS
"""The rows `own_bands` takes at once, a pair a quad: a chunk's rows a whole number of them (`by_thread`)."""


def by_thread(call: Call) -> bool:
    """Whether `intra_own` forms its bands a thread's own words (`own_bands`): natively, a chunk a whole
    number of `SPAN`s; else (interpreted, or a narrower chunk) as tiles in the accumulator's layout
    (`algebra.key_diagonal_bands`)."""
    return not call.whole_tiles and call.chunk % SPAN == 0


def own_bands(queries, staged: tuple, betas, bands, *, products: tuple[str, ...], unit_pairs: bool,
              reads=None) -> None:
    """Each output's sub-chunks' own pairs of one key block added into `bands`, a plain fp32 shared tile
    `[outputs, C, SUB]` (`algebra.key_diagonal_bands`' form, a row's column its earlier token's place in its
    sub-chunk's diagonal block, an entry no thread writes zero), from the outputs' rows (`products`': the
    scores' the queries `queries` `[C, keys]`, the system's each key scaled by its write strength `betas`
    `[C]`, formed as its terms take it, `algebra.write_gated`'s one rounding) and the keys and the tokens' own
    decays `staged` (`_own_staged`'s two tiles, the keys in the operands' dtype, a chunk's row `r` at `r`), a
    thread's own words: each quad of
    the warpgroup's threads a sub-chunk's rows `p` and `SUB - 1 - p` and a quarter of the columns each, one
    loop of `SUB + 1` steps over both rows' pairs at or before them alone (`p + 1` and `SUB - p`, so every
    thread steps alike), its pair's decay the product of its tokens' own formed back from its own token as the
    token recurrence forms it, each term the row times the key, then times the decay (or, `unit_pairs`, the
    row times the key decayed once for every output, `algebra.gated`), summed over its columns and then
    the quad's (`utils.shfl_bfly`), the warpgroup met once when done. fla_kda's token-parallel diagonal
    (chunk_kda_fwd_intra_token_parallel) walks the pairs at or before a token alone, where a tile in the
    accumulator's layout takes every offset of every row, its shifted reads whole tiles and its sums over a
    key block's columns a warp's shuffles. The system's
    rows are `reads`' (staged as the keys) where given, each scaled by its write strength."""
    keyed, decayed = staged
    refs = tuple(ref for ref in (queries, keyed, decayed, betas, reads, bands) if ref is not None)
    # Every operand only read (`mosaic.READ`, as a launch's read-only input is declared), the bands written.
    plgpu.inline_mgpu(arg_types=(mosaic.READ,) * (len(refs) - 1) + (plgpu.RefType(),), return_type=())(
        OwnBands(tuple(products), unit_pairs, reads is not None))(*refs)


@dataclasses.dataclass(frozen=True)
class OwnBands:
    """`own_bands`' body (`plgpu.inline_mgpu`'s, `_own_bands`), its outputs (`products`), whether its keys
    are unit pairs and whether it reads reads of their own its fields. A form of its own type, so a launch
    holding it is keyed by its fields (`kept_lowerings`), not its identity."""

    products: tuple[str, ...]
    unit_pairs: bool
    reads: bool

    def __call__(self, ctx, *refs) -> None:
        del ctx
        _own_bands(*refs, products=self.products, unit_pairs=self.unit_pairs, reads=self.reads)


def _own_bands(*refs, products: tuple[str, ...], unit_pairs: bool, reads: bool = False) -> None:
    """`own_bands` in Mosaic GPU's terms, a `SPAN` of rows at a time: `refs` its queries (where it forms the
    scores), the staged keys and decays (two tiles), the write strengths (where it forms the system) and the
    bands."""
    f32_type = ir.F32Type.get()
    scored, system = "scores" in products, "system" in products
    queries_ref = refs[0] if scored else None
    keyed_ref, decayed_ref = refs[scored], refs[scored + 1]
    betas_ref, bands_ref = refs[scored + 2] if system else None, refs[-1]
    # The system's rows the reads' where given (`own_bands`' `reads`), else the keys'.
    rows_ref = refs[scored + 3] if reads else keyed_ref
    chunk, keys = ir.MemRefType(keyed_ref.type).shape
    pad = 0
    sub, run = algebra.SUB, keys // QUARTERS

    const, at = native.i32, native.indexed

    def row_words(name: str, row, columns) -> list:
        """An output's row's run of words: the queries', or each key times its write strength."""
        if name == "scores":
            return [_widened(memref.load(queries_ref, at(row, column))) for column in columns]
        strength = native.Word(memref.load(betas_ref, at(row)))
        keys = (native.Word(_widened(memref.load(rows_ref, at(arith.addi(row, const(pad)), column))))
                for column in columns)
        return [algebra.gated(key, strength).value for key in keys]

    thread = native.warpgroup_thread()
    quad, quarter = arith.divui(thread, const(QUARTERS)), arith.remui(thread, const(QUARTERS))
    pair_rows = sub // 2
    p = arith.remui(quad, const(pair_rows))
    columns = [arith.addi(arith.muli(quarter, const(run)), const(m)) for m in range(run)]
    one = arith.constant(f32_type, 1.0)
    leader = arith.cmpi(arith.CmpIPredicate.eq, quarter, const(0))
    for span in range(0, chunk, SPAN):
        first_row = arith.addi(arith.muli(arith.divui(quad, const(pair_rows)), const(sub)), const(span))
        short, long = arith.addi(first_row, p), arith.subi(arith.addi(first_row, const(sub - 1)), p)
        _own_span(row_words, (keyed_ref, decayed_ref), bands_ref, short, long, p, columns, leader, one, at,
                  const, products=products, unit_pairs=unit_pairs, pad=pad)
    utils.warpgroup_barrier()


def _widened(value):
    """A 16-bit word `value` as fp32 (exact), an fp32 one as it is: the staged keys' and queries' words in the
    operands' own dtype (`_own_staged`)."""
    f32_type = ir.F32Type.get()
    return value if value.type == f32_type else arith.extf(f32_type, value)


def _own_span(row_words, staged, bands_ref, short, long, p, columns, leader, one, at, const, *,
              products: tuple[str, ...], unit_pairs: bool, pad: int) -> None:
    """`_own_bands`' steps over one span's rows `short` and `long` of each quad (`own_bands`'), each
    output's row's words `row_words(name, row, columns)`, `staged` the staged keys' and decays' tiles, `pad`
    their rows before the chunk's."""
    i32, sub, run, outputs = ir.IntegerType.get_signless(32), algebra.SUB, len(columns), len(products)
    (keyed_ref, decayed_ref), widened = staged, _widened

    def placed(step):
        """A step's row, whether it is the short row, its pair's lag `e`, whether it is the row's own pair,
        and its reads' rows: token `i - e`'s keys and token `i - e + 1`'s own decay (any of the chunk's at a
        row's own pair)."""
        on_short = arith.cmpi(arith.CmpIPredicate.sle, step, p)
        row = arith.select(on_short, short, long)
        e = arith.select(on_short, step, arith.subi(arith.subi(step, const(1)), p))
        first = arith.cmpi(arith.CmpIPredicate.eq, e, const(0))
        source = arith.subi(arith.addi(row, const(pad)), e)
        return row, on_short, e, first, source, arith.select(first, source, arith.addi(source, const(1)))

    def read(step) -> list:
        """A step's words: its keys and its factors, a run of the quad's columns each."""
        *_, source, own = placed(step)
        return ([widened(memref.load(keyed_ref, at(source, column))) for column in columns]
                + [memref.load(decayed_ref, at(own, column)) for column in columns])

    # Each output's words of both rows, read once a span and held, a step selecting its row's: a row's words
    # are the same at every step of its pairs, and read a step ahead with the keys they were read again at
    # each (`p + 1` times the short row's, `SUB - p` the long's), as many shared reads a step for two
    # outputs as the keys' and factors' together.
    held_short, held_long = ([word for name in products for word in row_words(name, row, columns)]
                             for row in (short, long))

    # The steps a loop, carrying the pair's decay, one for every output, and the next step's words, read a
    # step ahead of the terms that take them: unrolled, ptxas holds later steps' reads across earlier ones and
    # spills; read in the step, each step's adds wait on its reads.
    state = run
    lower, upper, stride = at(0, sub + 1, 1)
    loop = scf.ForOp(lower, upper, stride, [one] * state + read(const(0)))
    with ir.InsertionPoint(loop.body):
        step = arith.index_cast(i32, loop.induction_variable)
        carried = list(loop.inner_iter_args)
        before, words = carried[:state], carried[state:]
        # The next step's words, the last step reading its own again.
        ahead = read(arith.minsi(arith.addi(step, const(1)), const(sub)))
        row, on_short, e, first, _, _ = placed(step)
        key, factor = words[:run], words[run:2 * run]
        # The pair's decay, one for every output, restarting at a row's own pair; under `unit_pairs` the key
        # decayed by it once for every output (`algebra.gated`).
        decays = [arith.select(first, one, arith.mulf(b, a)) for b, a in zip(before, factor, strict=True)]
        after = decays
        key = [native.Word(k) for k in key]
        pairs = [native.Word(d) for d in decays]
        if unit_pairs:
            key = [algebra.gated(k, d) for k, d in zip(key, pairs, strict=True)]
        for o in range(outputs):
            values = [arith.select(on_short, a, b) for a, b in zip(held_short[o * run:(o + 1) * run],
                                                                    held_long[o * run:(o + 1) * run],
                                                                    strict=True)]
            if unit_pairs:
                terms = [algebra.gated(native.Word(r), k).value for r, k in zip(values, key, strict=True)]
            else:
                terms = [algebra.band_term(native.Word(r), k, d).value
                         for r, k, d in zip(values, key, pairs, strict=True)]
            total = terms[0]
            for term in terms[1:]:
                total = arith.addf(total, term)
            for distance in (1, 2):
                total = arith.addf(total, utils.shfl_bfly(total, distance))
            # The pair's column in its sub-chunk's diagonal block: its earlier token's place there.
            _leader_added(bands_ref, (o, row, arith.subi(arith.remui(row, const(sub)), e)), total, leader)
        scf.yield_(after + ahead)


def _leader_added(bands_ref, place: tuple, total, leader) -> None:
    """`total` added to the bands' word at `place` `(output, row, column)` by the quad's `leader` alone, its
    shared-memory load and store predicated on it, no branch, whose divergence's instructions (BSSY/BSYNC/BRA)
    take issue slots in every program; the quad's four
    threads each adding it, a thread's store could precede another's load (independent thread scheduling),
    the total counted twice. `bands_ref` a plain fp32 tile, its rows contiguous."""
    _, rows, columns = ir.MemRefType(bands_ref.type).shape
    output, row, column = map(native.i32, place)
    word = arith.addi(arith.muli(arith.addi(arith.muli(output, native.i32(rows)), row), native.i32(columns)),
                      column)
    pointer = utils.getelementptr(utils.memref_ptr(bands_ref), [word], ir.F32Type.get())
    address = llvm.ptrtoint(ir.IntegerType.get_signless(64), pointer)
    ptx = "{ .reg .f32 w; @$0 ld.shared.f32 w, [$1]; add.f32 w, w, $2; @$0 st.shared.f32 [$1], w; }"
    llvm.inline_asm(ir.Type.parse("!llvm.void"), [leader, address, total], ptx, "b,l,f,~{memory}",
                    has_side_effects=True)


def shifted_up(call: Call, e, value: jax.Array) -> jax.Array:
    """`value`'s row `i` at row `i - e` (`algebra.key_diagonal_pairs_back`'s `lower`), in registers as
    `Family.row_shifted`, any value where a row's source leaves its sub-chunk (masked)."""
    return call.family.row_shifted(value, -e, period=algebra.SUB, interpret=call.interpret)


@building(lambda launch: ("recurrence_intra_own", "recurrence_intra_own_scores"))
def intra_own(q, k, prefix, beta, taken, call: Call, *, scale: float, products: tuple[str, ...],
              reads=None) -> tuple:
    """Each output of the intra walk's (`products`) sub-chunks' own pairs, each its own decay, a compact
    block a sub-chunk `[R, HV * SUB]` each (a row's columns its sub-chunk's diagonal block's; a TPU core's
    `[HV, R, SUB]`, `intra.own_shape`): the scores'
    blocks masked and scaled as the output takes them (`algebra.block_masked`) in their form, each entry
    rounded once, and the system's strict blocks `D` inverted, `(I + D)^-1` by forward substitution in fp32
    (fla_kda's chunk_intra.py, its diagonal blocks), in the form the walk's solve merges them in
    (`own_form`): a launch of their own ahead of the intra walk, which places the scores' blocks on its
    diagonal and merges the inverses into the chunk's (`intra._sub_chunk_walk`): each pair its own decay, as
    fla_kda's token-parallel diagonal is (chunk_kda_fwd_intra_token_parallel), or where the call `anchoring`
    one anchored product a key block (`anchored.step`). It walks each
    chunk's key blocks, the keys, queries and the stored prefix (`intra._prefix`) a block at a time, summing
    each output's blocks and storing them at its last step: apart from the walk, whose registers they would
    fill, and ahead of it, so the walk's solve merges them, as fla's fused inter-solve takes both. It issues
    by the layout whose programs a multiprocessor holds most (`mainloop.widest_layout`): its walk waits on
    its loads (row 5260)."""
    # The forms the walk reads them in, on its own bundle (`intra.placed_form`, `intra.inverse_form`).
    forms = {name: own_form(call, name) for name in products}
    call = dataclasses.replace(call, family=widest_layout(call))
    chunk, width, family = call.chunk, call.width, call.family
    if "system" in products and not by_thread(call) and not call.whole_tiles:
        raise NotImplementedError("the own pairs invert their system's blocks a thread a column, natively a "
                                  f"chunk a whole number of {SPAN} tokens, not {chunk}")
    scored = "scores" in products
    # The system's rows the reads where the call erases along them (`intra.intra_rows`), its columns the keys.
    reading = reads is not None and "system" in products
    anchors, keys = own_plan(call, products, reads=reads)
    steps = width // keys

    def program(at, q_ref, k_ref, *refs, streams, staging, landing):
        reads_ref, refs = (refs[0], refs[1:]) if reading else (None, refs)
        prefix_refs, (beta_ref, _taken_ref, *outs) = refs[:len(prefix)], refs[len(prefix):]
        n, h = at["chunks"], at["heads"]
        row, span = n * chunk, pl.ds(n * chunk, chunk)
        views = pair_views(call, row, h, k_ref, prefix_refs, q_ref=q_ref if scored else None,
                           reads_ref=reads_ref)
        # The anchored products' staged operands last where the call takes them (`_own_staged`).
        scaled, staging = (staging[-1], staging[:-1]) if anchors else ((), staging)
        shifts, *threaded = staging if not by_thread(call) else ((), *staging)

        def step(index, slots, bands, accumulators):
            slots.acquire_all()

            def operand(name):
                return stream_tile(slots, name, call.given).value().astype(jnp.float32)

            limbs = tuple(tile.value() for tile in limb_tiles(call, slots))

            def exact(bands):
                """The key block's own pairs each its own decay, by thread natively."""
                if by_thread(call):
                    _threaded_bands(call, threaded, operand, limbs, beta_ref.at[h, span], products=products,
                                    reads=reading)
                    return bands
                shifted = shifted_keys(call, shifts, operand("keys"), limbs)
                found = algebra.key_diagonal_bands(
                    [intra_rows(call, name, operand, beta_ref.at[h, span], reads=reading)
                     for name in products], shifted, unit_pairs=call.unit_pairs)
                return tuple(band + more for band, more in zip(bands, found, strict=True))

            if not anchors:
                return exact(bands), accumulators
            rows = [functools.partial(intra_rows, call, name, operand, beta_ref.at[h, span])
                    for name in products]
            at_token = functools.partial(anchored.prefix_at, call, prefix_refs, row, h * width + index * keys,
                                         keys)
            summed = None if not by_thread(call) else threaded[-1]
            return anchored.step(call, rows, operand("keys"), limbs, at_token, scaled, bands, exact,
                                 summed), accumulators

        def read(bands, totals):
            del totals
            _own_read(call, products, forms, outs, threaded, bands, landing, row=row, head=h, scale=scale)

        def prologue():
            # A staging of its own where the pairs are not taken by thread (`shifts`, `()` there): a ref, no
            # truth value of its own (JAX 0.12.1.post4's refs take theirs from their array, ambiguous).
            if not by_thread(call):
                own_zeroed(call, shifts)
            for summed in threaded[-1:]:
                for o in range(len(products)):
                    family.written(summed.at[o], family.as_tile(family.zeros((chunk, algebra.SUB))),
                                optimized=False)

        carry = (() if by_thread(call)
                 else tuple(family.as_tile(family.zeros((chunk, algebra.SUB))) for _ in products))
        return mosaic.Walk(views, step, steps=steps, carry=carry, prologue=prologue, read=read)

    blocks = pair_streams(call, keys, queries=scored, reads=reading)
    # Each output's pairs a key a term, a sub-chunk's offsets: the model's.
    model = len(products) * 3 * chunk * algebra.SUB * width
    staging, landing = _own_staged(call, keys, products=products, reads=reading, anchors=anchors)
    inputs = (q, k, *((reads,) if reading else ()), *prefix, beta, taken)
    out_type = tuple(own_shape(call, forms[name]) for name in products)
    return launch_kernel(program, call, rows=0, out_type=out_type, grid=(call.chunks, call.heads),
                         grid_names=("chunks", "heads"), blocks=blocks, stages=(1, 2),
                         live=chunk_liveness(len(inputs) - 1), steps=steps, model=model,
                         held=_own_held(call, keys, len(products), anchors),
                         staging=staging, landing=landing, name=_named("recurrence_intra_own", products),
                         issues=anchors, reducing=anchors,
                         # A program a tile: persistent (its carry, prologue and read each tile's,
                         # `mosaic.Walk.persisted`) is no faster.
                         swizzles={name: resources.widest_swizzle(dtype, keys)
                                   for name, (_, dtype) in blocks.items()})(*inputs)


def _own_read(call: Call, products: tuple[str, ...], forms: dict, outs: Sequence, threaded: list, bands,
              landing: dict, *, row, head, scale: float) -> None:
    """`intra_own`'s outputs' blocks a sub-chunk, compact (`[C, SUB]` at the head's place, `own_at`), once
    its walk is done (inside its last step, it spills): the
    system's inverted (`_inverses_written` by thread from the summed blocks, `threaded`'s last; else
    `_inverses_stored` from `bands`), the scores' masked and scaled, a one-part form copied from the summed
    blocks straight, scaled and rounded as each word is copied (no landing)."""
    chunk = call.chunk
    for o, (name, out) in enumerate(zip(products, outs, strict=True)):
        form = forms[name]
        ref, col = own_at(call, out, head)
        if name == "system":
            if threaded:
                _inverses_written(threaded[-1], o, ref, row, col, parts=form.parts, stride=form.rows)
            else:
                views = tuple(form.views(ref, row, chunk, col, algebra.SUB))
                _inverses_stored(call, bands[o], views, form, landing[name])
            continue
        if threaded and form.parts == 1:
            copied_by_thread(threaded[-1], ref, row_offset=row, col_offset=col, lead=o, scale=scale)
            continue
        block = call.family.tile_of(threaded[-1].at[o]) if threaded else bands[o]
        masked = algebra.block_masked(block, strict=False, scale=scale)
        _blocks_written(call, masked, ref, row, col, form, landing[name])


def _blocks_written(call: Call, blocks, ref, row, col, form, landing) -> None:
    """A chunk's own pairs' compact blocks `blocks` `[C, SUB]` (a row's columns its sub-chunk's diagonal
    block's) written to `ref` at `(row, col)`, `form`'s parts each through `landing`, a `[C, SUB]` tile of
    its stored dtype, from which each part is copied by its threads' own words (`intra.copied_by_thread`)."""
    pieces = product.formed(blocks.astype(jnp.float32), form.parts) if form.parts > 1 else (blocks,)
    views = tuple(form.views(ref, row, call.chunk, col, algebra.SUB)) if call.whole_tiles else ()
    for part, piece in enumerate(pieces):
        piece = piece.astype(form.stored)
        if call.whole_tiles:
            # Stored as the family stores (a TPU core's through VMEM: its outputs lie in HBM).
            call.family.stored([piece], [views[part]], smem=landing)
            continue
        call.family.written(landing, piece, optimized=False)
        mosaic.synced(call.whole_tiles)
        copied_by_thread(landing, ref, row_offset=part * form.rows + row, col_offset=col)
        mosaic.synced(call.whole_tiles)


def _inverses_stored(call: Call, bands, views: tuple, form, landing) -> None:
    """The system's bands `[C, SUB]` (`algebra.key_diagonal_bands`', unmasked) inverted a sub-chunk's block at
    a time, `(I + D)^-1` of each strict block `D` (`algebra.tril_inverse`), and stored to `views` in `form`:
    through `landing` as the family stores (`_inverses_written` natively by thread)."""
    sub = algebra.SUB
    strict = algebra.block_masked(bands, strict=True, scale=1.0)
    index = jnp.arange(sub)
    inverse = jnp.concatenate([algebra.tril_inverse(strict[s * sub:(s + 1) * sub], index)
                               for s in range(bands.shape[0] // sub)])
    pieces = product.formed(inverse, form.parts) if form.parts > 1 else (inverse,)
    for piece, view in zip(pieces, views, strict=True):
        call.family.stored([piece.astype(form.stored)], [view], smem=landing)


def _inverses_written(source, output: int, target, row, col, *, parts: int, stride: int) -> None:
    """Each sub-chunk's block of the system's summed bands `source[output]` `[C, SUB]` (fp32, a row's columns
    its sub-chunk's diagonal block's) inverted, `(I + D)^-1` of its strict block `D` by forward substitution,
    and written to `target` at `(row, col)` across `parts` stacked `stride` rows apart: a thread a column of
    a block (`_inverted`)."""
    inline_by_thread(source, target, row, col, Inverted(output, parts, stride))


@dataclasses.dataclass(frozen=True)
class Inverted:
    """`_inverses_written`'s body (`intra.inline_by_thread`'s, `_inverted`), its output, parts and their
    stride its fields."""

    output: int
    parts: int
    stride: int

    def __call__(self, ctx, source_ref, target_ref, row, col) -> None:
        del ctx
        _inverted(source_ref, target_ref, gathered.splat_value(row), gathered.splat_value(col),
                  output=self.output, parts=self.parts, stride=self.stride)


def _inverted(source_ref, target_ref, row_off, col_off, *, output: int, parts: int, stride: int) -> None:
    """`_inverses_written` in Mosaic GPU's terms: thread `s * SUB + c` (of the first `C`) column `c` of
    sub-chunk `s`'s inverse, `x_i = -sum_{m < i} D_im x_m` past its unit entry, zero above it, an fp32 sum in
    order of `m` (fla's forward substitution), each entry split into the parts it is stored in
    (`_parts_of`)."""
    f32 = ir.F32Type.get()
    _, chunk, sub = ir.MemRefType(source_ref.type).shape
    stored = ir.MemRefType(target_ref.type).element_type
    const, at = native.i32, native.indexed
    zero, one = arith.constant(f32, 0.0), arith.constant(f32, 1.0)
    out_idx = const(output)
    thread = native.warpgroup_thread()
    with utils.when(arith.cmpi(arith.CmpIPredicate.ult, thread, const(chunk))):
        block, column = arith.divui(thread, const(sub)), arith.remui(thread, const(sub))
        base = arith.muli(block, const(sub))
        found = []
        for i in range(sub):
            row = arith.addi(base, const(i))
            total = zero
            for m in range(i):
                entry = memref.load(source_ref, at(out_idx, row, const(m)))
                total = arith.addf(total, arith.mulf(entry, found[m]))
            # Zero above the column's unit entry, one at it, the substituted sum below.
            above = arith.cmpi(arith.CmpIPredicate.ult, const(i), column)
            unit = arith.cmpi(arith.CmpIPredicate.eq, const(i), column)
            found.append(arith.select(above, zero, arith.select(unit, one, arith.negf(total))))
        dst_col = arith.addi(col_off, column)
        for i, value in enumerate(found):
            dst_row = arith.addi(row_off, arith.addi(base, const(i)))
            for part_index, part in enumerate(_parts_of(value, parts, stored)):
                part_row = dst_row if part_index == 0 else arith.addi(const(part_index * stride), dst_row)
                memref.store(part, target_ref, at(part_row, dst_col))


def _parts_of(value, parts: int, stored) -> list:
    """fp32 `value` as the `parts` its form stores (`product.formed`'s: each part the last's remainder
    rounded, saturating at bf16's largest), or as one in `stored` (the value itself where fp32)."""
    if parts == 1:
        return [value if stored == value.type else arith.truncf(stored, value)]
    f32 = ir.F32Type.get()
    largest = arith.constant(f32, product.BF16_LARGEST)
    found, rest = [], value
    for part in range(parts):
        held = arith.minimumf(arith.maximumf(rest, arith.negf(largest)), largest)
        rounded = arith.truncf(stored, held)
        found.append(rounded)
        if part + 1 < parts:
            rest = arith.subf(rest, arith.extf(f32, rounded))
    return found


def own_form(call: Call, name: str) -> Operand:
    """The form an output's compact blocks are stored in (`intra_own`'s), as the intra walk reads them
    (`intra._sub_chunk_walk`): the scores' its placing product's (`intra.placed_form`), the system's
    inverses' its solve's (`intra.inverse_form`)."""
    return placed_form(call) if name == "scores" else inverse_form(call)


def _own_staged(call: Call, keys: int, *, products: tuple[str, ...], reads: bool = False,
                anchors: bool = False) -> tuple:
    """`intra_own`'s staging at key block `keys`: its shifted reads' tile (`own_staging`); or where a thread
    forms its own pairs (`by_thread`) the keys and the tokens' own decays (`_own_rows`), the scores' queries,
    the system's write strengths and the outputs' blocks summed (`own_bands`'), plain, the keys and queries in
    the operands' dtype, the rest fp32, and the system's reads where they are its rows (`reads`, staged as
    the keys); where its pairs are anchored products (`anchors`), last, `anchored.forward_staging`; and each
    output's blocks' landing."""
    outputs, chunk, given = len(products), call.chunk, call.given.dtype
    if not by_thread(call):
        staging = own_staging(call, keys)
    else:
        # The keys and queries in the operands' own dtype, exact, the tokens' own decays fp32 (all fp32
        # costs residency, row 5260).
        family = call.family
        staging = (plain_memory(family, (chunk, keys), given),
                   plain_memory(family, (chunk, keys), jnp.float32),
                   *((plain_memory(family, (chunk, keys), given),) if "scores" in products else ()),
                   *((plain_memory(family, (chunk,), jnp.float32),) if "system" in products else ()),
                   *((plain_memory(family, (chunk, keys), given),) if reads else ()),
                   plain_memory(family, (outputs, chunk, algebra.SUB), jnp.float32))
    # A landing where the scores' form of parts takes their blocks through registers (`_blocks_written`); a
    # one-part form's blocks copied from their sums straight (`intra.copied_by_thread`), the system's inverses
    # written a thread's column at a time (`_inverses_written`), or from registers through a landing of their
    # own where a call takes its tiles whole (`_inverses_stored`).
    landed = [name for name in products
              if (name == "scores" and (not by_thread(call) or own_form(call, name).parts > 1))
              or (name == "system" and call.whole_tiles)]
    if anchors:
        staging = (*staging, anchored.forward_staging(call, keys, outputs))
    return staging, {name: own_form(call, name).landing(chunk, algebra.SUB) for name in landed}


def _threaded_bands(call: Call, threaded: list, operand: Callable[[str], jax.Array], limbs: tuple, beta, *,
                    products: tuple[str, ...], reads: bool) -> None:
    """`intra_own`'s step by thread (`by_thread`): the scores' queries, the system's reads where they are its
    rows and its write strengths `beta` staged after the keys' and decays' (`_own_rows`; the system's rows
    the staged keys or reads scaled in the walk), then each thread its own pairs' words (`own_bands`), the
    bands summed in shared memory (`threaded`'s last)."""
    keyed, decayed, *rest = threaded
    queries, betas, read, summed = _threaded(rest, products, reads=reads)
    _own_rows(call, keyed, decayed, operand("keys"), limbs)
    for tile, name in ((queries, "queries"), (read, "reads")):
        if tile is not None:
            call.family.written(tile, operand(name).astype(tile.dtype), optimized=False)
    if betas is not None:
        call.family.written(betas, call.family.rows_of(beta), optimized=False)
    mosaic.synced(call.whole_tiles)
    own_bands(queries, (keyed, decayed), betas, summed, products=products, unit_pairs=call.unit_pairs,
              reads=read)


def _threaded(threaded: list, products: tuple[str, ...], *, reads: bool = False) -> tuple:
    """`_own_staged`'s by-thread scratch `(queries, betas, reads, bands)`, None where not taken."""
    found = iter(threaded)
    queries = next(found) if "scores" in products else None
    betas = next(found) if "system" in products else None
    read = next(found) if reads else None
    return queries, betas, read, next(found)


def _own_held(call: Call, block: int, outputs: int = 1, anchors: bool = False) -> Held:
    """`intra_own`'s consumer thread at key block `block` forming `outputs` outputs' bands, carried across
    the key blocks: as its staged reads are formed (`shifted_keys`), the separated prefix, its rows shifted,
    the tokens' own decays and the keys; at an offset the rows, the keys and decays read from their staged
    tile, the pair's decay and the decay following it carried across the offsets, and a term's two products;
    at the last step one output's bands masked and
    the lanes' index. Where its pairs are anchored products (`anchors`), `anchored.forward_held`'s phases
    beside the exact ones."""
    chunk = call.chunk
    scaled = anchored.forward_held(chunk, block, outputs) if anchors else ()
    if by_thread(call):
        # The bands summed in shared memory (`own_bands`): the keys' and decays' forming, then an
        # output's rows formed (its operand, its write strengths and the rows), then a thread's loop over its
        # own pairs (`_own_span`): its carried pairs' decays, a step's words (a run of the keys and the
        # factors) and the next step's, read ahead, and each output's run of the quad's two rows, held.
        run = block // QUARTERS
        state = run
        words, rows = 2 * run, 2 * outputs * run
        return Held(phases=([f32(chunk, block)] * 6, [f32(chunk, block)] * 3,
                            [f32(scan.THREADS, state + 2 * words + rows)], [f32(chunk, algebra.SUB)] * 2,
                            *scaled))
    return Held(carried=[f32(chunk, algebra.SUB)] * outputs, phases=(
        [f32(chunk, block)] * 6,
        [f32(chunk, block)] * (outputs + 6),
        [f32(chunk, algebra.SUB)] * 2, *scaled))


def pairs_back_stored(call: Call, refs: tuple, at: tuple, keys: int, smem, operands: tuple, grads: tuple,
                      diagonal=None, added: tuple = ((), (), ()), forms: tuple | None = None,
                      finished: tuple = (None, None, None), read=None, decayed: bool = True):
    """A key block's gradients through a chunk's pairs stored at `at` (its row and column) into `refs`
    (`dq`, `dk`, `dg`): the queries', the keys' through the gated keys (`beta k`) and their own, and the log
    decay's (`q dq + k (beta dk' - dk)`); returns the write gates' terms, each row's `sum(dk' k)`. Each
    gradient has the fp32 tiles of `added`'s refs at its own place added in turn before it is stored in its
    form (`forms`, fp32 each where None) through its landing (`smem`, one a gradient): the other launches'
    parts of a gradient it finishes (`key_backward._key_pairs_back`), then `finished`'s function of it where
    one is given (`key_pairs_own`'s decay gradient's suffix sums). Where
    `diagonal` gives a token's own scores pair's gradient `[C, 1]` (scaled), `grads` were summed without
    it and it joins the queries' and keys' gradients alone: the log decay's terms never take it, a token's
    write read by its own query undecayed, its two halves `q (dS k)` and `k (dS q)` equal, each the size of
    `q k dS` where their difference is none, which summed in leaves their rounding on every earlier token's
    suffix sum (row 7906). Under an erase
    along reads of their own (`read`, the key block's `[C, keys]` fp32: the system's rows), the gated rows'
    gradient is the reads' (`refs`' fourth, `dr`, with `added`'s, `forms`', `smem`'s and `finished`'s
    fourth), the keys' their columns' alone, the log decay's and the write gates' terms on the reads."""
    (query, key, betas), (d_query, d_keyed, d_key), (row, column) = operands, grads, at
    own_query, own_key = (0.0, 0.0) if diagonal is None else (diagonal * key, diagonal * query)
    square = fp32_operand(call)
    forms = (square,) * len(refs) if forms is None else forms
    through = d_keyed * betas[:, None]
    if read is None:
        # The keys' rows and columns one tile: their log decay's terms one product (`k (beta dk' - dk)`), a
        # register less live than apart (apart, the launch spills).
        rows = key
        grads = (d_query + own_query, through + d_key + own_key,
                 *((query * d_query + key * (through - d_key),) if decayed else ()))
    else:
        rows = read
        grads = (d_query + own_query, d_key + own_key,
                 *((query * d_query + read * through - key * d_key,) if decayed else ()), through)
    for ref, grad, others, form, landing, finish in zip(refs, grads, added, forms, smem, finished,
                                                        strict=True):
        for other in others:
            (view,) = square.views(other, row, call.chunk, column, keys)
            grad = grad + call.family.tile_of(view)
        grad = grad if finish is None else finish(grad)
        form.store(ref, grad, row, call.chunk, column, keys, family=call.family, smem=landing)
    return jnp.sum(d_keyed * rows, axis=1)


@building(lambda launch: ("recurrence_key_pairs_own",))
def key_pairs_own(q, k, prefix, beta, d_scores, d_system, taken, factored, memory, decays: tuple, decayed,
                  call: Call, *, scale: float, clamp=None, reads=None, read_grads: tuple = ()):
    """`(dq, dk, dg [R, HV * Dk], dbeta [HV, R])`: each chunk and value head's gradients through its
    sub-chunks' own pairs, each its own decay (`algebra.key_diagonal_pairs_back`), given the pairs'
    gradients `d_scores` and `d_system` `[R, HV * C]`: a launch of their own, no products on the tensor
    cores, as the forward's (`intra_own`), each key block's offsets reading the pairs' gradients' own
    bands (`square_bands`, taken once a program from the squares, laid an offset a row `[SUB, C]`: each
    offset's strip a row read as a row's vector) and the keys and the tokens' own decays shifted
    (`shifted_keys`), apart from `_key_pairs_back`'s walk, whose registers they would fill. The queries' and
    keys' it finishes: the factored pairs'
    `factored` (`key_backward._key_pairs_back`'s `(dq, dk)`) and then the memory's `memory`
    (`_key_memory_back`'s) added as it stores them, in `finished_form`'s form (stored once where a key head
    has one value head, nothing summed after); the log decay's and beta's fp32: not added in XLA, a pass of
    its own over the three fp32 parts, nor in the factored pairs' launch, whose residency the reads cost.
    The log decay's it finishes too, summed back over its chunk: the factored pairs' and the memory's terms
    (`decays`, `[R, HV * Dk]` fp32 each) added to its own, then each column's suffix sums from the chunk's
    last token down, each started at its memory decay's term (the last token's, `sum(h dh) exp2(g_last)`,
    `_memory_decay_started`: the reverse walk's value blocks' sums `decayed` `[Dv / BV, chunks * HV * Dk]`
    added and raised by the chunk's last prefix row), compensated (`scan.suffix_columns`; interpreted,
    `_suffix_summed`'s), not passes of their own in XLA. A clamped call's (`Call.clamped`) its clamp's
    derivative applied as it is stored, from the call's log decays laid `clamp` `[R, HV * Dk]`
    (`mainloop.clamped_gradient`), not a pass over it of its own. Under
    an erase along reads of their own (`reads` `[R, H * Dk]`), `(dq, dk, dr, dg, dbeta)`: the system's rows
    the reads, their gradient finished beside the keys' from the factored pairs' and the memory's parts
    (`read_grads`, `(dr_f, dr_m)`, `pairs_back_stored`'s `read`)."""
    chunk, width, family = call.chunk, call.width, call.family
    given, square = call.given, fp32_operand(call)
    reading, clamped = reads is not None, clamp is not None
    # The block a multiprocessor holds most programs of, at its registers and its shared memory: by its
    # registers alone, a 99 KB part's block holds no 32-key block's (row 5282). It issues no
    # products, so a product's depth steps it (`key_block`'s `contracted`), as the forward's.
    # The finished queries' and keys' form, one binding the block's fit and the launch read.
    summed = finished_form(call, once=call.group == 1)
    keys = key_block(call, functools.partial(_key_own_held, call, reads=reading),
                     functools.partial(_key_own_staged, call, summed=summed),
                     functools.partial(_keypair_streams, call, reads=reading), contracted=True)
    steps = width // keys

    def program(at, q_ref, k_ref, *refs, streams, staging, landing):
        reads_ref, prefix_refs, (beta_ref, ds_ref, da_ref, decayed_ref), clamp_ref, adds, outs, db_ref = (
            _own_back_refs(refs, len(prefix), clamped=clamped, reading=reading, decayed=call.decayed))
        shifts, bands, *suffix = staging
        n, h = at["chunks"], at["heads"]
        row, span = n * chunk, pl.ds(n * chunk, chunk)
        views = pair_views(call, row, h, k_ref, prefix_refs, q_ref=q_ref, reads_ref=reads_ref)

        def step(index, slots, d_betas, accumulators):
            slots.acquire_all()
            betas = family.rows_of(beta_ref.at[h, span])
            query = stream_tile(slots, "queries", given).value().astype(jnp.float32)
            key = stream_tile(slots, "keys", given).value().astype(jnp.float32)
            limbs = tuple(tile.value() for tile in limb_tiles(call, slots))
            strip = functools.partial(_strip, call, dict(zip(("scores", "system"), bands, strict=True)))

            # The scores' own pair (offset zero) summed apart (`pairs_back_stored`'s `diagonal`): its strip
            # scaled to zero there, a scalar's product (a select against a scalar lowers no broadcast).
            def scores(e):
                return strip("scores", scale, e) * (e != 0).astype(jnp.float32)

            strips = [scores, functools.partial(strip, "system", 1.0)]
            zero = jnp.zeros(key.shape, jnp.float32)
            def rows(name):
                return stream_tile(slots, name, given).value().astype(jnp.float32)

            (d_query, d_keyed), d_key = algebra.key_diagonal_pairs_back(
                strips,
                [functools.partial(rows, "queries"),
                 lambda: algebra.write_gated(rows("reads" if reading else "keys"), betas)],
                shifted_keys(call, shifts, key, limbs), functools.partial(shifted_up, call),
                (zero, zero), zero, sheared=reading)
            column = h * width + index * keys
            start = (_memory_decay_started(call, decayed_ref, prefix_refs, n, column, keys) if call.decayed
                     else None)
            suffix_fn = functools.partial(_suffix_summed, call, suffix, start) if call.decayed else None
            d_betas = d_betas + _own_finished(
                call, outs, adds, (row, column), keys, landing, summed, suffix_fn, clamp_ref,
                (query, key, betas), (d_query, d_keyed, d_key),
                diagonal=strip("scores", scale, 0)[:, None], read=rows("reads") if reading else None)

            @pl.when(index == steps - 1)
            def _():
                call.family.vector_written(db_ref.at[h, span], d_betas)

            return d_betas, accumulators

        def prologue():
            # The pairs' gradients' own bands once a program, an offset a row (`square_bands`).
            for square_ref, band in zip((ds_ref, da_ref), bands, strict=True):
                square_bands(call, square_ref, band, row, h * chunk)
            own_zeroed(call, shifts)

        return mosaic.Walk(views, step, steps=steps, carry=family.as_row(family.zeros((chunk,))),
                           prologue=prologue)

    tiles = _keypair_streams(call, keys, reads=reading)
    staging, landing = _key_own_staged(call, keys, summed=summed)
    fp32_rows, summed_rows = square.shape(call.heads * width), summed.shape(call.heads * width)
    betas = TokenLaid((call.heads, call.rows))
    out_type = (summed_rows, summed_rows, *((summed_rows,) if reading else ()),
                *((fp32_rows,) if call.decayed else ()), betas)
    # Each offset's two pairs' terms a key, forward and moved up: the model's.
    terms = 2 * 2 * 3 * chunk * algebra.SUB * width
    inputs = (q, k, *((reads,) if reading else ()), *prefix, beta, d_scores, d_system, taken)
    return launch_kernel(program, call, rows=0, out_type=out_type, grid=(call.chunks, call.heads),
                         grid_names=("chunks", "heads"), blocks=tiles, stages=(1, 2),
                         live=chunk_liveness(len(inputs) - 1), steps=steps, model=terms,
                         held=_key_own_held(call, keys, reads=reading), staging=staging, landing=landing,
                         name="recurrence_key_pairs_own", issues=False)(
        *inputs, *factored, *memory, *decays, *(() if decayed is None else (decayed,)),
        *(() if clamp is None else (clamp,)), *read_grads)


def own_plans(call: Call, products: tuple[str, ...], reads=None) -> Callable[..., tuple]:
    """`intra_own`'s plan at `anchors` (`plan(anchors=...)`): its held, staged and streamed callables."""
    scored, reading = "scores" in products, reads is not None and "system" in products

    def plan(*, anchors: bool) -> tuple:
        return (functools.partial(_own_held, call, outputs=len(products), anchors=anchors),
                functools.partial(_own_staged, call, products=products, reads=reading, anchors=anchors),
                functools.partial(pair_streams, call, queries=scored, reads=reading))

    return plan


def own_plan(call: Call, products: tuple[str, ...], reads=None) -> tuple[bool, int]:
    """`intra_own`'s `(anchors, keys)` (`anchored_plan`): fitted with the anchored products' reduction scratch
    it launches with, so a device whose block budget holds no anchored block keeps its pairs each their own
    decay (row 13495)."""
    reading = reads is not None and "system" in products
    return anchored_plan(call, anchored.anchoring(call, reading=reading), own_plans(call, products, reads))


def anchored_plan(call: Call, wanted: bool, plan: Callable[..., tuple]) -> tuple[bool, int]:
    """An own pairs launch's `(anchors, keys)`, one fit for its plan and its launch: its own pairs anchored
    products (`anchored.step`) and the key block their plan, `plan(anchors=True)`'s held, staged and
    streamed, holds most programs of with its one warpgroup's reduction scratch within the device's block
    budget (`resident_key_block`), where the call takes them (`wanted`) and a block holds a program; else
    each pair its own decay at its plan's key block (`key_block`)."""
    if wanted:
        block, programs = resident_key_block(call, *plan(anchors=True), contracted=True, reducing=1)
        if programs:
            return True, block
    return False, key_block(call, *plan(anchors=False), contracted=True)


def _own_back_refs(refs: tuple, prefixes: int, *, clamped: bool, reading: bool,
                   decayed: bool = True) -> tuple:
    """`key_pairs_own`'s program's refs past the queries' and keys': `(reads, prefix limbs, (beta, the
    scores' and system's squares, the reverse walk's memory decay sums), the clamp's (a tuple, empty where
    none), the other launches' parts each gradient adds, the gradients' outputs, the write gates')`, the
    reads' and their parts and gradient where `reading`."""
    reads, refs = (refs[0], refs[1:]) if reading else (None, refs)
    prefix, refs = refs[:prefixes], refs[prefixes:]
    (beta, ds, da, _taken, factored_q, factored_k, memory_q, memory_k), refs = refs[:8], refs[8:]
    if decayed:
        (factored_g, memory_g, memory_decays), refs = refs[:3], refs[3:]
    else:
        factored_g = memory_g = memory_decays = None
    clamp, refs = (refs[:1], refs[1:]) if clamped else ((), refs)
    read_parts, (dq, dk, *grads, db) = (refs[:2], refs[2:]) if reading else ((), refs)
    dr, grads = (grads[0], grads[1:]) if reading else (None, grads)
    dg = grads[0] if decayed else None
    adds = ((factored_q, memory_q), (factored_k, memory_k),
            *((factored_g, memory_g),) * decayed, *((tuple(read_parts),) if reading else ()))
    outs = (dq, dk, *((dg,) if decayed else ()), *(() if dr is None else (dr,)))
    return reads, prefix, (beta, ds, da, memory_decays), clamp, adds, outs, db

def _strip(call: Call, bands: dict, name: str, scaled: float, e) -> jax.Array:
    """An own pairs' gradient's band read at offset `e` (`key_pairs_own`'s, of its staged `bands` by name,
    `square_bands`'), its row (every token's pair `e` back) as a row's vector, scaled as the pairs were."""
    return call.family.rows_of(bands[name].at[e]) * scaled


def _memory_decay_started(call: Call, decayed_ref, prefix_refs: Sequence, n, column, keys: int) -> jax.Array:
    """Chunk `n`'s memory decay's term on its last token for a key block of `keys` columns from `column`
    (`key_pairs_own`'s suffix sums' start): the reverse walk's value blocks' sums `sum(h dh)` (`decayed_ref`
    `[Dv / BV, chunks * HV * Dk]`, `algebra.key_memory_decay`'s) added, times `exp2(g_last)`, the prefix's
    limbs at the chunk's last row raised (`algebra.raised_decay`), each a column's vector."""
    family, heads = call.family, call.heads * call.width
    sums = [family.columns_of(decayed_ref.at[block, pl.ds(n * heads + column, keys)])
            for block in range(decayed_ref.shape[0])]
    last = tuple(family.columns_of(ref.at[n * call.chunk + call.chunk - 1, pl.ds(column, keys)])
                 for ref in prefix_refs)
    return functools.reduce(jnp.add, sums) * algebra.raised_decay(last, plain=call.plain_decays)


def square_bands(call: Call, square, bands, row, column) -> None:
    """A head's chunk's own pairs' bands (`algebra.own_band_rows`) of its square at `(row, column)` of
    `square` `[R, HV * C]` (in global memory) into the plain shared tile `bands` `[SUB, C]`, once a program,
    the warpgroup met after: natively each thread's run of a band's entries, the token beside the next
    thread's, each its pair's word loaded where it lies (zero past the token's sub-chunk), every load before
    any store; as tiles where the call takes them whole. XLA's transpose of every chunk's bands
    (`[HV * SUB, R]`) took 32 us of Kimi Linear's 1.96 ms training step on a B200, reading every square
    whole."""
    if call.whole_tiles:
        pairs = call.family.tile_of(square.at[pl.ds(row, call.chunk), pl.ds(column, call.chunk)])
        call.family.written(bands, algebra.own_band_rows(pairs), optimized=False)
    else:
        inline_by_thread(square, bands, row, column, SquareBanded())
    mosaic.synced(call.whole_tiles)


@dataclasses.dataclass(frozen=True)
class SquareBanded:
    """`square_bands`' body (`inline_by_thread`'s, `_square_banded`): a form of its own type, so a launch
    holding it is keyed by its fields (`kept_lowerings`), not its identity."""

    def __call__(self, ctx, square_ref, bands_ref, row, column) -> None:
        del ctx
        _square_banded(square_ref, bands_ref, gathered.splat_value(row), gathered.splat_value(column))


def _square_banded(square_ref, bands_ref, row_off, col_off) -> None:
    """`square_bands` in Mosaic GPU's terms: entry `step * THREADS + thread` of the bands `[SUB, C]` a
    thread's each, offset `e` its row and token `i` its column, `(i, i - e)` of the square loaded where `e`
    is at most `i`'s place in its sub-chunk, else its own pair `(i, i)` loaded and zero stored."""
    const, at = native.i32, native.indexed
    thread = native.warpgroup_thread()
    sub, chunk = ir.MemRefType(bands_ref.type).shape
    zero = arith.constant(ir.F32Type.get(), 0.0)
    loaded = []
    for step in range(sub * chunk // scan.THREADS):
        entry = arith.addi(const(step * scan.THREADS), thread)
        offset, token = arith.divui(entry, const(chunk)), arith.remui(entry, const(chunk))
        own = arith.cmpi(arith.CmpIPredicate.ule, offset, arith.remui(token, const(sub)))
        pair = arith.select(own, arith.subi(token, offset), token)
        value = memref.load(square_ref, at(arith.addi(row_off, token), arith.addi(col_off, pair)))
        loaded.append((arith.select(own, value, zero), at(offset, token)))
    for value, place in loaded:
        memref.store(value, bands_ref, place)


def _own_finished(call: Call, outs: tuple, adds: tuple, at: tuple, keys: int, landing: dict, summed: Operand,
                  suffix, clamp: tuple, operands: tuple, grads: tuple, *, diagonal, read) -> jax.Array:
    """`key_pairs_own`'s key block's gradients finished and stored (`pairs_back_stored`): the queries' and
    keys' (and the reads', where `read`) in their form `summed` with the other launches' parts `adds`, the
    log decay's summed back over the chunk (`suffix`, `_suffix_summed` but the clamp's floor) in fp32; the
    write gates' terms returned. The clamp's log decays' view read once the sums are formed, not living
    through the queries' and keys' stores (which spills)."""
    square = fp32_operand(call)
    floor = square.views(clamp[0], at[0], call.chunk, at[1], keys)[0] if clamp else None
    finishing, reading = landing["summed"], read is not None
    landings = (finishing,) * 2 + (landing.get("block", finishing),) * call.decayed + (finishing,) * reading
    forms = (summed, summed, *((square,) if call.decayed else ()), *((summed,) if reading else ()))
    finished = (None, None, *((functools.partial(suffix, floor),) if call.decayed else ()),
                *((None,) if reading else ()))
    return pairs_back_stored(
        call, outs, at, keys, landings, operands, grads, diagonal=diagonal, added=adds, forms=forms,
        finished=finished, read=read, decayed=call.decayed)


def _keypair_streams(call: Call, keys: int, *, reads: bool = False) -> dict:
    """`key_pairs_own`'s streams at key block `keys`: the queries, keys (and `reads`, where the call erases
    along them) and prefix a block at a time."""
    chunk, given = call.chunk, call.given
    return stream_blocks(queries=((chunk, keys), given), keys=((chunk, keys), given),
                         **({"reads": ((chunk, keys), given)} if reads else {}),
                         **limb_blocks(call, chunk, keys))


def _key_own_staged(call: Call, keys: int, *, summed: Operand) -> tuple:
    """`key_pairs_own`'s staging at key block `keys`: its shifted reads' tile (`own_staging`; its moved
    gradients shifted in registers, `shifted_up`), and a key block's landings: the fp32 one every gradient
    but the finished queries' and keys' lands in, and theirs in their form `summed` where it is narrower
    (the fp32 one where it is not, each store waiting before the landing's next), what the launch allocates
    being what `key_block` fits (row 11953); the pairs' gradients' own bands (`square_bands`), plain, as
    their offsets' rows are read at a traced offset; natively, the decay gradient's suffix sums' tile."""
    square = fp32_operand(call)
    landing = {"summed": summed.landing(call.chunk, keys)}
    if call.decayed and summed.stored != square.stored:
        landing["block"] = square.landing(call.chunk, keys)
    # The decay gradient's suffix sums' tile natively, its terms' rows and each column's start
    # (`scan.suffix_columns`).
    suffix = (() if call.whole_tiles or not call.decayed
              else (plain_memory(call.family, (call.chunk + 1, keys), jnp.float32),))
    bands = tuple(plain_memory(call.family, (algebra.SUB, call.chunk), jnp.float32) for _ in range(2))
    return (*own_staging(call, keys), bands, *suffix), landing


def _doubled_suffix(call: Call, terms: jax.Array) -> tuple[jax.Array, jax.Array]:
    """`terms`' compensated suffix sums down their rows `(high, low)` on a TPU core, whose Pallas lowering
    takes no reversal (a reverse scan's `lax.rev`): `algebra.doubling_scan`, each step's pairs `shift` rows
    below moved up over the whole tile (`Family.row_shifted`, exact), zero past its last row, the reverse
    scan's sums to within its pairs' rounding."""
    rows = terms.shape[0]
    index = jax.lax.broadcasted_iota(jnp.int32, terms.shape, 0)

    def stage(pair):
        def below(shift):
            if shift == 0:
                return pair
            return tuple(jnp.where(index + shift < rows, call.family.row_shifted(
                half, -shift, period=rows, interpret=call.interpret), 0.0) for half in pair)
        return below

    return algebra.doubling_scan((terms, jnp.zeros_like(terms)), stage, rows)


def _suffix_summed(call: Call, suffix: list, start, floor, terms: jax.Array) -> jax.Array:
    """A key block's decay gradient `terms` `[C, keys]` summed back over its chunk, each column started at
    `start` (`key_pairs_own`'s), and where `floor` views its log decays `[C, keys]` (a clamped call's) the
    clamp's derivative applied (`clamped_gradient`), read once the sums are: natively through the staged tile
    `suffix` (its terms' rows, then the starts' row, `scan.suffix_columns`), read back in the terms' layout
    (`Family.tile_of`); interpreted, as a tile: the compensated suffix sums (`dew.algebra.scan.compensated`;
    a TPU core's by doubling, `_doubled_suffix`), each column's start added to its pair, each sum rounded
    once."""
    if call.whole_tiles:
        terms = terms.astype(jnp.float32)
        high, low = (prefix_scan.compensated(terms, axis=0, reverse=True) if call.family.addresses_threads
                     else _doubled_suffix(call, terms))
        started = (jnp.asarray(start, jnp.float32)[None], jnp.zeros_like(high[:1]))
        summed = compensated_add((high, low), started)[0]
    else:
        (tile,), chunk = suffix, call.chunk
        call.family.written(tile.at[pl.ds(0, chunk)], terms, optimized=False)
        tile[chunk, :] = start
        mosaic.synced(call.whole_tiles)
        scan.suffix_columns(tile)
        summed = call.family.tile_of(tile.at[pl.ds(0, chunk)])
    return summed if floor is None else clamped_gradient(call.family.tile_of(floor), summed)


def _key_own_held(call: Call, keys: int, *, reads: bool = False) -> Held:
    """`key_pairs_own`'s consumer thread at key block `keys`, as an sm100's lowered peak counts it (row
    5298): the write gates' terms carried, a row's vector; at an offset's shifted loads the
    three gradients carried, the pair's decay and the decay following it, the two shifted reads
    (`shifted_keys`, from their staged tile) and the block's keys and queries kept for the gradients'
    stores, the queries and keys as read, the masks and a row's vector; at its strips' reads seven of those
    tiles, the queries and keys and three row vectors, each strip read from its band's row in shared memory
    (a band `[C, SUB]` and its lanes' mask held where it was taken out of a token's band)."""
    chunk = call.chunk
    tile, given = f32(chunk, keys), held_tile(call.given, chunk, keys)
    row = f32(chunk, 4)
    banded = masks(chunk, keys)
    # Under `reads`, the block's reads in fp32 beside its keys where the system's rows are formed and stored.
    return Held(carried=[row], phases=([tile] * (8 + reads) + given * 2 + banded + [row],
                                       [tile] * (7 + reads) + given * 2 + banded + [row] * 3))
