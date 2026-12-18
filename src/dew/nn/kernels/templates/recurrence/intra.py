"""The recurrence template's intra launches under a decay a key dimension (Kimi delta attention's): each
chunk's pairs within it, the scores and the keys' system, walked a key block at a time on the mainloop's
skeleton (`mainloop.launch_kernel`), their factors formed once for both (the algebra's `key_block_pairs`),
and the system's inverse merged from its sub-chunks' blocks by forward substitution after the walk, as
fla_kda's fused inter-sub-chunk solve; each sub-chunk's own pairs, and their system's inverse, are
`own_pairs`'. A seam of the mainloop of its own: these launches read its primitives, and nothing of the
mainloop reads them."""

import dataclasses
import functools
import math
from collections.abc import Callable, Sequence

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import mosaic_gpu as plgpu
from jax.extend.mlir import ir
from jax.extend.mlir.dialects import arith, memref

from dew.nn.kernels import recurrence_algebra as algebra, targets
from dew.nn.kernels.templates import (
    bundles,
    gathered,
    mosaic,
    mosaic_sm80,
    native,
    operands,
    product,
    resources,
    scan,
    swizzling,
)
from dew.nn.kernels.templates.operands import Issuer
from dew.nn.kernels.templates.recurrence.mainloop import (
    Call,
    Held,
    Operand,
    _merged,
    building,
    bundle_dtype,
    chunk_liveness,
    clamped,
    f32,
    held_tile,
    key_block,
    launch_kernel,
    limb_blocks,
    limb_tiles,
    limb_views,
    lowered_once,
    masks,
    plain_memory,
    product_fragments,
    shared_allocation,
    staging_tiles,
    stream_blocks,
    stream_tile,
    stream_views,
)
from dew.nn.kernels.templates.recurrence.token_outputs import TokenLaid
from dew.nn.precision import compensated_add


def placed_form(call: Call) -> Operand:
    """The form the own pairs' scores (`own_pairs.intra_own`'s) take to the walk's read, which places them on
    their diagonal blocks (`_read_out`): one part in the held scores' dtype, as the walk stores the scores,
    copied as they are."""
    return Operand(call.rows, 1, jnp.dtype(call.held.dtype))


def inverse_form(call: Call) -> Operand:
    """The form the own pairs' inverted blocks (`own_pairs.intra_own`'s) and the walk's inverse take to the
    solve's products (`_sub_chunk_walk`): the doubling's merges' (`mainloop._merged`), on the walk's bundle
    (`sub_chunked`)."""
    return _merged(sub_chunked(call))


def own_shape(call: Call, form: Operand):
    """The own pairs' compact blocks' output in `form` (`own_pairs.intra_own`'s, a sub-chunk's `[C, SUB]`
    each): the heads side by side, `[R, HV * SUB]`; on a core whose bodies address no thread (a TPU core's)
    each head's apart, `[HV, R, SUB]` (`own_at`)."""
    if call.family.addresses_threads:
        return form.shape(call.heads * algebra.SUB)
    return TokenLaid((call.heads, form.parts * form.rows, algebra.SUB), 1, jnp.dtype(form.stored))


def own_at(call: Call, ref, head) -> tuple:
    """Head `head`'s own blocks in their output `ref` (`own_shape`) and their first column there: `ref` at
    the head's columns, or on a TPU core the head's own `[R, SUB]`, whose copies take whole rows of lanes (a
    16-column window at a head's columns starts at no whole lane tile, which no DMA of a core takes)."""
    if call.family.addresses_threads:
        return ref, head * algebra.SUB
    return ref.at[head], 0


@building(lambda launch: ("recurrence_intra", "recurrence_intra_scores"))
def _intra(q, k, prefix: tuple, beta, taken, own: tuple, call: Call, *, scale: float, products: tuple,
           reads=None):
    """`(Aqk [R, HV * C], (I + A)^-1 less its unit diagonal [R, HV * C] for a system)` of each
    chunk and value head under a decay a key dimension, as `call.held`, from the decay's `prefix` (`_prefix`'s
    limbs) and each sub-chunk's own blocks `own` (`own_pairs.intra_own`'s, compact: the scores' and the
    system's inverted), in one walk sharing every factor (`_sub_chunk_walk`): each pair of sub-chunks' decay
    factored (`algebra.key_block_pairs`), their products on the tensor cores (fla_kda's intra rows), then each
    sub-chunk's own scores placed on its diagonal and the system's inverse merged from its blocks, fla_kda's
    chunk_kda_fwd_kernel_inter_solve_fused (fla-core 0.5.2 ops/kda/chunk_intra.py). The system's rows are
    `reads`' `[R, H * Dk]` where given (`recurrence.Hooks.erase` 'read', `intra_rows`), its columns the
    keys'."""
    return _sub_chunk_walk(q, k, prefix, beta, taken, own, sub_chunked(call), scale=scale, products=products,
                           reads=reads)


def sub_chunked(call: Call) -> Call:
    """`call` on the bundle whose products take a sub-chunk's rows (`bundles.layouts` at `algebra.SUB`
    rows: mma.sync's on every target, an H100's and a B200's among them, as a decode step's 8 rows take it),
    the intra walk's: a sub-chunk's row of pairs a product, fla_kda's inter-sub-chunk blocks
    (chunk_kda_fwd_kernel_inter_solve_fused), not warpgroup MMA's 64 rows, each a whole chunk's rows masked
    to a sub-chunk's own. A core whose bodies address no thread (a TPU core's) keeps its own, which takes
    any rows (a GPU's bundle there, its registers read against a TPU's facts, raised: no CUDA
    multiprocessor)."""
    if not call.family.addresses_threads:
        return call
    family = pairs_family(call.target.generation, call.given.dtype) or call.family
    if family.rows <= algebra.SUB:
        # Its warps along a sub-chunk's row of pairs' columns, its sums' layout `[SUB, C]`'s (`specialized`).
        family = family.specialized(algebra.SUB, call.chunk)
    return call if family == call.family else dataclasses.replace(call, family=family)


def pairs_family(generation_name: str, dtype) -> mosaic.Family | None:
    """The bundle the intra walk's pairs issue by on `generation_name` (`sub_chunked`): the one whose products
    take a sub-chunk's rows, unspecialized; None where no bundle claims the target."""
    found = bundles.layouts(generation_name, bundle_dtype(dtype), algebra.SUB, scoped=True)
    return found[0] if found else None


def _later(call: Call) -> int:
    """The sub-chunks past a chunk's first, each a row of pairs (`algebra.key_block_pairs`' products)."""
    return call.chunk // algebra.SUB - 1


def pair_views(call: Call, row, h, k_ref, prefix_refs, *, q_ref=None, reads_ref=None) -> dict:
    """A key-pairs program's streams' views at chunk `row` and value head `h` (`stream_views`; `_intra`'s,
    `own_pairs`' forward and backward, `key_backward`'s): its keys and the prefix's limbs (`_prefix`), and
    its queries and its reads (where the call erases along them) where given, a key block a step."""
    keyed = h // call.group * call.width
    views = (("keys", k_ref), ("queries", q_ref), ("reads", reads_ref))
    return stream_views(lambda i: (0, i),
                        **{name: call.given.views(ref, row, call.chunk, keyed, call.width)
                           for name, ref in views if ref is not None},
                        **limb_views(call, prefix_refs, row, call.chunk, h * call.width, call.width))


def _named(launch: str, products: tuple[str, ...]) -> str:
    """The name of `launch`'s walk of `products`: its own where it walks every output (the scores and the
    system), else `<launch>_<output>`, so a walk of one output is a kernel of its own name beside the walk of
    both, which a training call's backward and forward each launch (a kernel's name is its identity,
    `launch_names.named`: two bodies under one name are read as one)."""
    return launch if len(products) > 1 else "_".join((launch, *products))


def _scan_zeroed(call: Call, scanned, keys: int) -> None:
    """`scanned`'s `C` zero rows of each half, below the rows the scan writes (`_intra_prefix`), which its
    shifts read and nothing writes again: once a program, before its walk, not every key block."""
    for half in (0, 1):
        call.family.written(scanned.at[half, pl.ds(0, call.chunk)], call.family.zeros((call.chunk, keys)),
                            optimized=False)


def _intra_prefix(call: Call, scanned, decays: jax.Array, keys: int) -> tuple:
    """A key block's prefix halves (`algebra.scanned_prefix`) of its `decays` `[C, keys]`, staged in `scanned`
    (each half's `C` zero rows, `_scan_zeroed`'s, then its running pair, which the shifts read), left there at
    rows `C` on and returned in the accumulator's layout. The scan's steps run in a row-major layout, each
    thread's columns consecutive, whose transfers at any row offset touch every bank once: in the
    accumulator's, a fragment's 8 rows `keys` words apart share 8 banks; the decay laid in and the prefix out
    once each."""
    chunk = call.chunk
    def half_at(half, rows):
        return scanned.at[half, rows]

    def stage(pair):
        _staged_rows(call, scanned, pair)
        return lambda shift: tuple(_rows_of(call.family, half_at(half, pl.ds(chunk - shift, chunk)), keys)
                                   for half in (0, 1))

    mosaic.synced(call.whole_tiles)
    call.family.written(half_at(0, pl.ds(chunk, chunk)), decays, optimized=False)
    mosaic.synced(call.whole_tiles)
    stage(algebra.scanned_prefix(_rows_of(call.family, half_at(0, pl.ds(chunk, chunk)), keys), stage,
                                 chunk=chunk))
    return tuple(call.family.tile_of(half_at(half, pl.ds(chunk, chunk))) for half in (0, 1))


def _staged_rows(call: Call, scanned, pair: tuple) -> None:
    """`pair`'s two `[C, keys]` tiles stored over the scan's rows (`scanned`'s rows `C` on,
    `_intra_prefix`'s): a thread reads other threads' rows, so their last reads are done before the rows are
    written again, and the writes made visible before they are read (`mosaic.synced`)."""
    chunk = call.chunk
    mosaic.synced(call.whole_tiles)
    for half, value in enumerate(pair):
        call.family.written(scanned.at[half, pl.ds(chunk, chunk)], value, optimized=False)
    mosaic.synced(call.whole_tiles)


def _rows_of(family: mosaic.Family, ref, keys: int) -> jax.Array:
    """A `[C, keys]` tile `ref` of plain shared rows read in a row-major layout (`Issuer.strided`): each
    thread its consecutive words, a warp's transfer a contiguous run."""
    rows = ref.shape[0]
    return family.tile_of(ref, family.strided((rows, keys), min(4, rows * keys // 128)))


def intra_block_stored(call: Call, name: str, block, ref, landing: dict, *, row, head) -> None:
    """The intra walk's sub-chunk row block `[SUB, C]` of output `name` (the scores, or the system's inverse)
    at `row`, a sub-chunk's rows of the chunk's square, as `call.held`, each through its own landing, after
    its own wait for every store still in flight (`pending` none: the block before's, through a landing it
    may share), its wait's barrier ordering its writes, and its last copy left in flight (`Family.stored`)."""
    call.held.store(ref, block, row, algebra.SUB, head * call.chunk, call.chunk, family=call.family,
                    smem=landing["square" if name == "scores" else "inverse"], wait=False, pending=0)


def _sum_index(call: Call, output: int, later: int) -> int:
    """`_sub_chunk_walk`'s sum of output `output`'s and the `later`-th sub-chunk past the first's."""
    return output * _later(call) + later


@lowered_once
def _prefix(g, taken, call: Call):
    """`[R, HV * Dk]` fp32: the laid decay `g`'s prefix within each chunk (`call.gates`), the compensated
    sum's high half (`algebra.prefix`'s pair rounded to one fp32), a program a chunk, value head and key block
    (`_running`), each its block's one load, scan and store: a running compensated sum down each column where
    the block fills the warpgroup's threads (`_running_prefix`), else the doubling scan (`_intra_prefix`).
    fla_kda's chunk_local_cumsum, a launch the sub-chunk walk and every later launch read (`_sub_chunk_walk`):
    a tuple of the halves its call keeps (`Call.prefix_limbs`), each `[R, HV * Dk]`. Where its layer bounds
    its decays, the high half alone, as fla_kda stores one fp32 cumulative sum: both halves stored, every
    launch reading the decay read twice fla's bytes of it, where the rounded sum alone holds check 1 against
    fla at every Kimi delta attention cell and stability regime; a plain fp32 cumulative sum, no
    compensation, does not (its final memory far past fla's distance from float64 at the stability
    regimes)."""
    chunk, width, gates, family = call.chunk, call.width, call.gates, call.family
    running = _running(call)
    keys = scan.THREADS if running else math.gcd(width, 2 * algebra.SUB)
    # The running sum's rows a block at a time, its running pairs carried between (`_running_prefix`).
    rows_a_step = _running_rows(chunk) if running else chunk
    steps = chunk // rows_a_step
    limbs = call.prefix_limbs

    def program(at, g_ref, taken_ref, *prefix_refs, streams, staging, landing):
        del taken_ref
        n, h, b = at["chunks"], at["heads"], at["blocks"]
        row, column = n * chunk, h * width + b * keys
        views = stream_views(decays=gates.views(g_ref, row, chunk, column, keys))
        rows, *carried = staging

        def zeroed():
            # Each column's running pair zero as the chunk starts.
            if call.whole_tiles:
                family.written(carried[0], jnp.zeros((2, keys), jnp.float32), optimized=False)
            else:
                scan.zeroed_columns(carried[0])

        def step(index, slots, carry, accumulators):
            slots.acquire_all()
            tile = stream_tile(slots, "decays", gates)
            found = None
            # A clamped call's decays clamped as they are read (`Call.clamped`): in XLA, a pass over
            # them of its own in Kimi Linear's forward.
            floored = clamped if call.clamped else (lambda decays: decays)
            if running:
                # Row-major from the slot, plain (`_plain_decays`), as a step's rows are fewer than a
                # warpgroup accumulator's tile takes (the gates one fp32 part).
                _running_prefix(call, rows, carried[0], floored(_rows_of(family, tile.refs[0], keys)), keys)
            else:
                _scan_zeroed(call, rows, keys)
                found = _intra_prefix(call, rows, floored(tile.value()), keys)
            for i, ref in enumerate(prefix_refs):
                # A running sum's halves read as each is stored, one tile held at a time (both at once
                # spill at two programs a multiprocessor). Row-major,
                # as a step's rows are fewer than a warpgroup accumulator's tile takes, and stored through
                # their own plain rows (fp32, the gates' form: a family's swizzled slot took no row-major
                # tile, an sm100's); the doubling's through their own landings.
                half = _rows_of(call.family, rows.at[i], keys) if found is None else found[i]
                gates.store(ref, half, row + index * rows_a_step, rows_a_step, column, keys, family=family,
                            smem=rows.at[i] if running else landing[f"prefix{i}"])
            return carry, accumulators

        return mosaic.Walk(views, step, steps=steps, prologue=zeroed if running else None)

    blocks = stream_blocks(decays=((rows_a_step, keys), gates))
    landing = {} if running else {f"prefix{i}": gates.landing(rows_a_step, keys) for i in range(limbs)}
    # The running sum's tiles: a block's decays, then a sub-chunk's rows of them and their terms; the
    # doubling's five.
    held = (Held(phases=([f32(rows_a_step, keys)], [f32(algebra.SUB, keys)] * 3)) if running
            else Held(phases=([f32(chunk, keys)] * 5,)))
    return launch_kernel(program, call, rows=0, out_type=(gates.shape(call.heads * width),) * limbs,
                         grid=(call.chunks, call.heads, width // keys),
                         grid_names=("chunks", "heads", "blocks"), blocks=blocks, stages=1,
                         live=chunk_liveness(1), steps=steps, model=chunk * keys, held=held,
                         staging=_prefix_staging(call.family, chunk, keys, running=running), landing=landing,
                         # A program a tile: persistent (its prologue each tile's, `mosaic.Walk.persisted`) is
                         # no faster.
                         issues=False, swizzles=_plain_decays(running=running))(g, taken)


def _plain_decays(*, running: bool) -> dict[str, int] | None:
    """The running sum's decays' slot unswizzled (`swizzling.UNSWIZZLED`): its rows read into registers alone,
    a step's fewer than a warpgroup accumulator's tile, which a family's swizzled slot takes in no layout;
    the doubling's the family's own."""
    return {"decays0": swizzling.UNSWIZZLED} if running else None


def _running_rows(chunk: int) -> int:
    """The rows `_prefix`'s running sum takes a step: half a chunk's, a whole number of sub-chunks,
    its running pairs carried between: a chunk's rows at once stage a program too large for the residency
    that hides the walk's latency."""
    return max(algebra.SUB, chunk // 2)


def _running(call: Call) -> bool:
    """Whether `_prefix` sums a key block a column a thread (`_running_prefix`): where the width takes
    the warpgroup's threads' worth of keys and the program's shared memory as its launch lays it (its
    decays' ring slot, which a TMA store lands through, else a landing of its own, the two halves' rows and
    their barriers, `shared_allocation`) fits the target's, else the doubling scan at two sub-chunks' worth of
    keys (a 99 KB part's block holds no whole-width program)."""
    if call.width % scan.THREADS:
        return False
    chunk, keys, gates = call.chunk, scan.THREADS, call.gates
    rows = _running_rows(chunk)
    _, scope, _, _ = shared_allocation(call, stream_blocks(decays=((rows, keys), gates)),
                                       _prefix_staging(call.family, chunk, keys, running=True), {},
                                       issues=False,
                                       swizzles=_plain_decays(running=True))
    return resources.shared_bytes(call.family, scope(1)) <= targets.shared_budget(call.target)


def _prefix_staging(family: mosaic.Family, chunk: int, keys: int, *, running: bool) -> tuple:
    """`_prefix`'s staging: the running sum's two halves' rows a step's `(2, _running_rows, keys)` and
    each column's running pair `(2, keys)`, or the doubling scan's, each half's zero rows before its own
    (`_scan_zeroed`)."""
    if running:
        return (plain_memory(family, (2, _running_rows(chunk), keys), jnp.float32),
                plain_memory(family, (2, keys), jnp.float32))
    return (plain_memory(family, (2, 2 * chunk, keys), jnp.float32),)


def _running_prefix(call: Call, rows, running, decays: jax.Array, keys: int) -> None:
    """A key block's prefix halves of a step's `decays` `[rows, keys]` (`keys` the warpgroup's threads) as a
    running compensated sum down each column from its pair in `running` `(2, keys)`, left there for the
    next step's rows, a column a thread (`scan.striped`): the decays staged in `rows` `(2, rows, keys)`, each
    token's term (`algebra.prefix_terms`) formed a sub-chunk's rows at a time in a row-major layout over them
    (`_rows_of`), then each row's pair added to the running one, a thread's own words
    (`scan.compensated_columns`; interpreted, `compensated_add` a row at a time), the halves left there.
    The doubling scan stages each of its steps' pairs through shared memory, more thread instructions an
    element than this walk, its stores bank conflicts; a position here takes more compensated adds, within
    the prefix's bound either way (the witness's `EXPONENT_BOUND`). The terms staged, and the threads met,
    before they are summed: a product held in registers into a sum was contracted into an FMA, its rounding
    counted twice (`algebra.scanned_prefix`)."""
    chunk, sub = decays.shape[0], algebra.SUB
    mosaic.synced(call.whole_tiles)
    call.family.written(rows.at[0], decays, optimized=False)
    mosaic.synced(call.whole_tiles)
    for start in range(0, chunk, sub):
        # Each thread its own elements of a sub-chunk's rows: read, formed and written back in one layout.
        terms = algebra.prefix_terms(_rows_of(call.family, rows.at[0, pl.ds(start, sub)], keys))
        for half, term in enumerate(terms):
            call.family.written(rows.at[half, pl.ds(start, sub)], term, optimized=False)
    mosaic.synced(call.whole_tiles)
    layout = scan.striped(keys)

    if call.whole_tiles:
        # Interpreted, a row at a time in XLA's terms.
        pair = tuple(call.family.tile_of(running.at[half], layout) for half in (0, 1))
        for t in range(chunk):
            terms = tuple(call.family.tile_of(rows.at[half, t], layout) for half in (0, 1))
            pair = compensated_add(pair, terms)
            for half, value in enumerate(pair):
                call.family.written(rows.at[half, t], value, optimized=False)
        for half, value in enumerate(pair):
            call.family.written(running.at[half], value, optimized=False)
    else:
        # The warpgroup met when it is done (`compensated_columns`' own barrier).
        scan.compensated_columns(rows, running)


def _sub_chunk_walk(q, k, prefix, beta, taken, own: tuple, call: Call, *, scale: float,
                    products: tuple[str, ...], reads=None):
    """The intra walk on a bundle whose products take a sub-chunk's rows (`sub_chunked`), each
    chunk's key blocks from the prefix stored (`_prefix`), no scan of its own:
    each step the block's prefix in its decays' form (`algebra.decay_form`) staged for its sub-chunks'
    references, each output's rows gated down and each sub-chunk's keys gated up (`algebra.key_block_pairs`),
    and its products `[SUB, keys] @ [keys, C]` issued into each output's and sub-chunk's sum (`_sum_index`),
    read a sub-chunk's rows at a time once the walk is done (`_read_out`): fla_kda's inter-sub-chunk blocks
    (chunk_kda_fwd_kernel_inter_solve_fused, fla-core 0.5.2 ops/kda/chunk_intra.py), each sub-chunk's own
    blocks `own` (`own_pairs.intra_own`'s, the scores' and the system's inverses) read once a chunk."""
    chunk, width, family = call.chunk, call.width, call.family
    scored, outputs, later = "scores" in products, len(products), _later(call)
    reading = reads is not None
    read_out = (_read_out_staged(call, products),)
    keys = key_block(call, functools.partial(_sub_chunk_held, call, outputs=outputs),
                     functools.partial(_sub_chunk_staged, call, products=products),
                     functools.partial(pair_streams, call, queries=scored, reads=reading), contracted=True,
                     after_walks=read_out)
    steps = width // keys
    shrinking = min(abs(scale), 1.0)
    growing = math.copysign(max(abs(scale), 1.0), scale)

    def program(at, q_ref, k_ref, *refs, streams, staging, landing, after):
        reads_ref, refs = (refs[0], refs[1:]) if reading else (None, refs)
        prefix_refs, (beta_ref, _taken_ref, *rest) = refs[:len(prefix)], refs[len(prefix):]
        own_refs, sums = rest[:len(own)], rest[len(own):]
        n, h = at["chunks"], at["heads"]
        row, span = n * chunk, pl.ds(n * chunk, chunk)
        views = pair_views(call, row, h, k_ref, prefix_refs, q_ref=q_ref if scored else None,
                           reads_ref=reads_ref)
        lefts, raised, formed = staging

        def step(index, slots, carry, accumulators):
            del index
            slots.acquire_all()
            # Laid in the family's layout (`Family.tile_of`), as the scan lays it.
            limbs = tuple(family.tile_of(tile.refs[0]) for tile in limb_tiles(call, slots))
            whole = algebra.decay_form(limbs, plain=call.plain_decays)
            mosaic.synced(call.whole_tiles)
            for half, value in enumerate(whole):
                family.written(formed.at[half], value, optimized=False)
            mosaic.synced(call.whole_tiles)

            def at_token(token):
                """The prefix at the chunk's `token` in its decays' form, a column's vectors, from its staged
                rows."""
                return tuple(family.columns_of(formed.at[half, token]) for half in range(len(whole)))

            def operand(name):
                return stream_tile(slots, name, call.given).value().astype(jnp.float32)

            def rows(name):
                return intra_rows(call, name, operand, beta_ref.at[h, span], reads=reading)

            issuer = Issuer(call)
            summed = list(accumulators)
            scales = [shrinking if name == "scores" else 1.0 for name in products]
            gated, gated_up = algebra.key_block_pairs([functools.partial(rows, name) for name in products],
                                                      operand("keys"), whole, at_token, chunk=chunk,
                                                      scales=scales, plain=call.plain_decays)
            held: list = []
            for j in range(later):
                first = (j + 1) * algebra.SUB
                # A sub-chunk's keys staged and published in one batch (`operands.staged_all`), the row sets'
                # gated rows with the first's, its products issued then: its first store's barrier keeps this
                # sub-chunk's keys from overwriting one buffer the last's products still read
                # (`_sub_chunk_staged`).
                batch = [(gated_up(j + 1), raised[j % len(raised)]),
                         *([] if held else [(value, lefts[r]) for r, value in enumerate(gated)])]
                staged = operands.staged_all(call, batch)
                keyed, held = staged[0].T, held or staged[1:]
                for r, tile in enumerate(held):
                    at = _sum_index(call, r, j)
                    pair = ("pairs", tile.rows(first, algebra.SUB), keyed)
                    summed[at] = issuer.summed([pair], into=summed[at])
            return carry, tuple(summed)

        def read(carry, totals):
            del carry
            after(lambda solve: _read_out(call, products, totals, own_refs, solve, landing, sums, row=row,
                                          head=h, growing=growing))

        return mosaic.Walk(views, step, steps=steps, sums=((algebra.SUB, chunk),) * (outputs * later),
                           read=read)

    blocks = pair_streams(call, keys, queries=scored, reads=reading)
    # Each stream its widest swizzle at `keys` columns, or unswizzled where an fp32 call takes mma.sync's
    # products (`mosaic_sm80.MmaIssuer`): Mosaic GPU synthesizes no shared-memory transfer from a 128-byte
    # swizzled fp32 tile into the register layout a TF32 product's operand takes (row 12647). The walk serves
    # a decay a key dimension alone, so no term of it states one (row 12853).
    plain = isinstance(call.family, mosaic_sm80.MmaIssuer) and call.given.stored == jnp.float32
    swizzles = {name: swizzling.UNSWIZZLED if plain else resources.widest_swizzle(dtype, keys)
                for name, (_, dtype) in blocks.items()}
    out_forms = [call.held] * outputs
    staging, landing = _sub_chunk_staged(call, keys, products=products)
    inputs = (q, k, *((reads,) if reading else ()), *prefix, beta, taken, *own)
    return launch_kernel(program, call, rows=0,
                         out_type=tuple(form.shape(call.heads * chunk) for form in out_forms),
                         grid=(call.chunks, call.heads), grid_names=("chunks", "heads"), blocks=blocks,
                         stages=(1, 2), live=chunk_liveness(len(prefix) + 3 + reading), steps=steps,
                         model=_sub_chunk_flops(call, keys, outputs),
                         held=_sub_chunk_held(call, keys, outputs), staging=staging, landing=landing,
                         name=_named("recurrence_intra", products), sums=(chunk,) * (outputs * later),
                         swizzles=swizzles, after_walks=read_out)(*inputs)


def _read_out(call: Call, products: tuple[str, ...], totals, own_refs: Sequence, solve: tuple, landing: dict,
              sums, *, row, head, growing: float) -> None:
    """The intra walk's outputs from its sums (`totals`, each a sub-chunk's row block `[SUB, C]` past the
    first's), a sub-chunk's rows at a time. The scores': the walk's (its first sub-chunk's none: no keys
    before it), scaled past one, beside each sub-chunk's own on its diagonal block, copied into its columns
    of a row block's tile (`wide`) and selected by column: a product against a shifted identity took an
    own score past fp32's range times the identity's zeros, NaN in a column the causal mask keeps, where
    the score is `+inf` (`test_an_own_score_past_fp32s_range_reads_as_it_is`). The system's inverse, where
    the walk solves: its rows
    of blocks by forward substitution, `X_b = X_bb (E_b - L_b X)` for each sub-chunk `b` in turn, `X_bb` its
    own block's inverse (`own_pairs.intra_own`'s), `L_b` the walk's sums of its rows' pairs before its
    sub-chunk (`algebra.columns_before`: a row whose write gate overflows times a zero factor is a NaN past
    them), `X` the rows of blocks before it (staged, zero past them), `E_b` the identity's rows: fla_kda's
    merges, each stored less its unit diagonal, as `weighted._weighted` takes it. The own blocks `own_refs`
    (base global refs, indexed at `row` and `head * SUB`) are read into their tiles at once, each thread its
    run of words (`own_loaded`): every sub-chunk's own scores in its columns of one row block's tile, which
    each row block reads its columns of. Each row block's stores stay in flight past it, its landing's reads
    waited for before the next writes it (`Family.store_wait`), not each waited out where it is issued."""
    sub, chunk, family = algebra.SUB, call.chunk, call.family
    wide, own_tiles = solve[:2]
    rows_of = jax.lax.broadcasted_iota(jnp.int32, (sub, chunk), 0)
    columns_of = jax.lax.broadcasted_iota(jnp.int32, (sub, chunk), 1)

    def identity(b):
        """The identity's rows of sub-chunk `b` `[SUB, C]`, laid as the sums are (`Family.as_tile`): where no
        sum meets them (the scores alone, `recurrence_intra_scores`), their indices take no layout the
        exact operand's staging and the product reading it both hold ("Failed to infer a possible set of
        layouts")."""
        return family.as_tile(jnp.where(columns_of == rows_of + b * sub, 1.0, 0.0))

    def stored(name, block, b):
        intra_block_stored(call, name, block, sums[0 if name == "scores" else 1], landing, row=row + b * sub,
                           head=head)

    blocks = chunk // sub
    solving = "system" in products
    # Each sub-chunk's own block in its columns of the row block's tile, and the own inverses' tiles.
    own_loaded(call, own_refs, wide, own_tiles[0] if solving else (), row=row, head=head)
    mosaic.synced(call.whole_tiles)
    own = (wide[...] if call.whole_tiles else family.tile_of(wide)).astype(jnp.float32)
    for b in range(blocks):
        # The row block's own block in its columns, the later ones' past them masked.
        placed = jnp.where(columns_of < (b + 1) * sub, own, 0.0)
        if b:
            # The walk's sums before the sub-chunk alone, scaled past one; its own block and the rest of the
            # row past it the own scores' (zero past the diagonal).
            walked = totals[_sum_index(call, 0, b - 1)] * growing
            placed = jnp.where(columns_of < b * sub, walked, placed)
        stored("scores", placed, b)
    if solving:
        _solved(call, totals, own_tiles[0], solve[2:], stored, identity)
    family.store_wait(0)


def _solved(call: Call, totals, inverse_tiles: tuple, solve: tuple, stored: Callable,
            identity: Callable) -> None:
    """`_read_out`'s system's inverse, a row block of blocks at a time by forward substitution, each stored
    (`stored(name, block, b)`)."""
    sub, chunk, family = algebra.SUB, call.chunk, call.family
    lower, solved, stacked = solve
    inverted = inverse_form(call)

    def rows_at(tile, b):
        return operands.Parts(tuple(ref.at[pl.ds(b * sub, sub)] for ref in tile.refs), tile.dtype)

    own_inverses = operands.Parts(inverse_tiles, inverted.dtype)
    issuer = Issuer(call, {"lower": lower, "solve": solved})
    # The rows of blocks staged zero, so a row block's sum over those not yet solved reads zero.
    for b in range(chunk // sub):
        zero = family.as_tile(family.zeros((sub, chunk)))
        operands.staged(call, zero, tuple(ref.at[pl.ds(b * sub, sub)] for ref in stacked))
    for b in range(chunk // sub):
        unit = identity(b)
        right = unit
        if b:
            pairs = algebra.columns_before(totals[_sum_index(call, 1, b - 1)], b * sub)
            right = unit - issuer.summed([("lower", pairs, operands.Parts(stacked, inverted.dtype))])
        found = issuer.summed([("solve", rows_at(own_inverses, b), right)])
        stored("inverse", found - unit, b)
        if b + 1 < chunk // sub:
            family.settled(0)
            operands.staged(call, found, tuple(ref.at[pl.ds(b * sub, sub)] for ref in stacked))


def _sub_chunk_held(call: Call, block: int, outputs: int = 1) -> Held:
    """`_sub_chunk_walk`'s consumer thread at key block `block`: its sums, a sub-chunk's row of pairs an
    output and later sub-chunk `[SUB, C]`, held across the walk; a step's prefix in its decays' form
    (`Call.decay_halves`), the rows' decay down and each output's gated rows `[C, block]`, then a sub-chunk's
    keys gated up and their masks beside a product's fragments (`[SUB, block]` against `[block, C]`)."""
    chunk, halves = call.chunk, call.decay_halves
    pairing = _pairing_operand(call)
    paired = product_fragments(call, (pairing, algebra.SUB, block), (pairing, block, chunk),
                               rhs_transposed=True)
    carried = [f32(algebra.SUB, chunk)] * (outputs * _later(call))
    # After the walk (`_read_out`): a row block's own scores read, its sum and the scores placed beside the
    # row and column indices; solving, the substitution's sum, its right side and its rows of the inverse.
    read = [f32(algebra.SUB, chunk)] * (3 + 3 * (outputs > 1)) + masks(algebra.SUB, chunk) * 2
    return Held(carried=carried, phases=(
        [f32(chunk, block)] * (halves + 1 + outputs),
        [f32(chunk, block)] * (halves + 1) + masks(chunk, block) + held_tile(pairing, chunk, block) + paired,
        read))


def own_loaded(call: Call, own_refs: Sequence, wide, inverse_tiles: tuple, *, row, head) -> None:
    """The own blocks (`own_pairs.intra_own`'s base refs at `row`, head `head`'s place in them, `own_at`: each
    sub-chunk's own scores and, where `inverse_tiles` is non-empty, each part of its own inverses) read into
    `wide` `[SUB, C]` and
    `inverse_tiles` (`[C, SUB]` a part), each thread its run of words, every source read before any tile is
    written: a launch's tiles read once, after its walk. Base refs and scalar offsets alone pass through
    `inline_mgpu`, leaving no mutable `NDIndexer` in the lowering cache key. The walk's products are
    mma.sync's (`sub_chunked`), whose operands load through the threads' own reads, so the warpgroup's
    barrier after the copy (`mosaic.synced`) is all their reads wait on. A load of the views into registers is
    no copy of them: a 16-column bf16 row is half of each 32-byte sector a warp's tiled load reads ("GMEM
    transfer does not access a whole number of complete 32 byte sectors", every Kimi Linear cell of the
    resource gate)."""
    chunk, sub = call.chunk, algebra.SUB
    inverted = inverse_form(call)
    if call.whole_tiles:
        # Read through the family (a TPU core's copy into VMEM: its operands lie in HBM, which no load
        # reads), each sub-chunk's block laid beside the last.
        family = call.family
        scores, col = own_at(call, own_refs[0], head)
        (scores_view,) = placed_form(call).views(scores, row, chunk, col, sub)
        family.written(wide, jnp.concatenate([family.tile_of(scores_view.at[pl.ds(b * sub, sub)])
                                              for b in range(chunk // sub)], axis=1), optimized=False)
        if inverse_tiles:
            inverses, col = own_at(call, own_refs[1], head)
            for view, tile in zip(inverted.views(inverses, row, chunk, col, sub), inverse_tiles, strict=True):
                family.written(tile, family.tile_of(view), optimized=False)
        return
    col = own_at(call, own_refs[0], head)[1]
    scalar = plgpu.Layout.WG_SPLAT(())
    refs = (own_refs[0], wide, *((own_refs[1], *inverse_tiles) if inverse_tiles else ()))
    # Each base ref only read (`mosaic.READ`, as a launch's read-only input is declared), each tile written.
    read, written = mosaic.READ, plgpu.RefType()
    kinds = (read, written, *((read, *(written,) * len(inverse_tiles)) if inverse_tiles else ()))
    plgpu.inline_mgpu(arg_types=(*kinds, scalar, scalar), return_type=())(
        OwnLoaded(chunk, sub, inverted.rows, bool(inverse_tiles)))(
        *refs, jnp.asarray(row, jnp.int32), jnp.asarray(col, jnp.int32))


@dataclasses.dataclass(frozen=True)
class OwnLoaded:
    """`own_loaded`'s body (`plgpu.inline_mgpu`'s, `_own_loaded`) over `(scores, wide, [inverses,
    *inverse_tiles,] row, col)`, the inverses' where `inverses`. A form of its own type, so a launch holding
    it is keyed by its fields (`kept_lowerings`), not its identity."""

    chunk: int
    sub: int
    stride: int
    inverses: bool

    def __call__(self, ctx, *args) -> None:
        del ctx
        _own_loaded(args[0], args[1], args[2] if self.inverses else None, args[3:-2] if self.inverses else (),
                    gathered.splat_value(args[-2]), gathered.splat_value(args[-1]), chunk=self.chunk,
                    sub=self.sub, stride=self.stride)


def _own_loaded(scores_ref, wide_ref, inv_ref, inv_tile_refs: tuple, row_off, col_off, *, chunk: int,
                sub: int, stride: int) -> None:
    """`own_loaded` in Mosaic GPU's terms: every source entry read before any shared tile is written."""
    const, at = native.i32, native.indexed
    thread = native.warpgroup_thread()
    loaded = []
    block_run = sub * sub // scan.THREADS
    for b in range(chunk // sub):
        base = const(b * sub)
        for step in range(block_run):
            entry = arith.addi(arith.muli(thread, const(block_run)), const(step))
            r, c = arith.divui(entry, const(sub)), arith.remui(entry, const(sub))
            src = at(arith.addi(row_off, arith.addi(base, r)), arith.addi(col_off, c))
            loaded.append((memref.load(scores_ref, src), wide_ref, at(r, arith.addi(base, c))))
    if inv_ref is not None:
        inv_run = chunk * sub // scan.THREADS
        for part, tile_ref in enumerate(inv_tile_refs):
            part_row = row_off if part == 0 else arith.addi(const(part * stride), row_off)
            for step in range(inv_run):
                entry = arith.addi(arith.muli(thread, const(inv_run)), const(step))
                r, c = arith.divui(entry, const(sub)), arith.remui(entry, const(sub))
                src = at(arith.addi(part_row, r), arith.addi(col_off, c))
                loaded.append((memref.load(inv_ref, src), tile_ref, at(r, c)))
    for value, target_ref, place in loaded:
        memref.store(value, target_ref, place)


def inline_by_thread(source, target, row_offset, col_offset, body: Callable) -> None:
    """Run `body(ctx, src, dst, row, col)` in `inline_mgpu` on unsliced `source` and `target` refs with
    scalar `(row_offset, col_offset)` splats (`gathered.splat_value` reads each), leaving no mutable
    `NDIndexer` in the lowering cache key: a body a form of its own type (`ThreadCopied`,
    `own_pairs.Inverted`), so a launch holding it is keyed by its fields (`kept_lowerings`)."""
    scalar = plgpu.Layout.WG_SPLAT(())
    # The source only read (`mosaic.READ`, as a launch's read-only input is declared), the target written.
    plgpu.inline_mgpu(arg_types=(mosaic.READ, plgpu.RefType(), scalar, scalar), return_type=())(body)(
        source, target, jnp.asarray(row_offset, jnp.int32), jnp.asarray(col_offset, jnp.int32))


def copied_by_thread(source, target, *, row_offset, col_offset, lead: int | None = None,
                     scale: float | None = None) -> None:
    """Plain shared tile `source` (`[rows, columns]`, or its `lead`-th slice along a leading axis) copied to
    `target` at `(row_offset, col_offset)`, each thread its run of entries, row by row, every entry read
    before any target entry is written, so loads wait once: as it is, or, given `scale`, each entry an fp32
    scaled by it and rounded once to `target`'s dtype (the own pairs' scores, `own_pairs.intra_own`).
    Natively alone: a Mosaic GPU program's threads' own words."""
    inline_by_thread(source, target, row_offset, col_offset, ThreadCopied(lead, scale))


@dataclasses.dataclass(frozen=True)
class ThreadCopied:
    """`copied_by_thread`'s body (`inline_by_thread`'s, `_thread_copied`), its source's `lead` slice and its
    `scale` its fields."""

    lead: int | None
    scale: float | None

    def __call__(self, ctx, source_ref, target_ref, row, col) -> None:
        del ctx
        _thread_copied(source_ref, target_ref, gathered.splat_value(row), gathered.splat_value(col),
                       lead=self.lead, scale=self.scale)


def _thread_copied(source_ref, target_ref, row_off, col_off, *, lead: int | None,
                   scale: float | None) -> None:
    """`copied_by_thread` in Mosaic GPU's terms: a thread's `rows * columns / THREADS` entries."""
    f32 = ir.F32Type.get()
    const, at = native.i32, native.indexed
    thread = native.warpgroup_thread()
    shape = ir.MemRefType(source_ref.type).shape
    rows, columns = shape[-2], shape[-1]
    stored = ir.MemRefType(target_ref.type).element_type
    run = rows * columns // scan.THREADS
    loaded = []
    for step in range(run):
        entry = arith.addi(arith.muli(thread, const(run)), const(step))
        r, c = arith.divui(entry, const(columns)), arith.remui(entry, const(columns))
        src = at(r, c) if lead is None else at(const(lead), r, c)
        value = memref.load(source_ref, src)
        if scale is not None:
            value = arith.mulf(value, arith.constant(f32, scale))
            value = value if stored == value.type else arith.truncf(stored, value)
        loaded.append((value, at(arith.addi(row_off, r), arith.addi(col_off, c))))
    for value, place in loaded:
        memref.store(value, target_ref, place)


def _sub_chunk_flops(call: Call, keys: int, outputs: int) -> int:
    """`_sub_chunk_walk`'s tensor FLOPs: each output's later sub-chunks' pairs a key block, and solving, the
    substitution's sums over the rows of blocks (`[SUB, C] @ [C, C]`) and each own inverse's product
    (`[SUB, SUB] @ [SUB, C]`)."""
    del keys
    chunk, sub, count = call.chunk, algebra.SUB, call.chunk // algebra.SUB
    walked = outputs * 2 * _later(call) * sub * chunk * call.width
    solved = (_later(call) * 2 * sub * chunk * chunk + count * 2 * sub * sub * chunk) if outputs > 1 else 0
    return walked + solved


def pair_streams(call: Call, keys: int, *, queries: bool, reads: bool = False) -> dict:
    """The walked streams of a launch forming a chunk's pairs at key block `keys` (`_sub_chunk_walk`'s,
    `own_pairs.intra_own`'s): the keys and the prefix a block at a time, the queries where it forms the
    scores, and the reads its system's rows are where it erases along them (`intra_rows`)."""
    chunk = call.chunk
    return stream_blocks(keys=((chunk, keys), call.given), **limb_blocks(call, chunk, keys),
                         **({"queries": ((chunk, keys), call.given)} if queries else {}),
                         **({"reads": ((chunk, keys), call.given)} if reads else {}))


def _sub_chunk_staged(call: Call, keys: int, *, products: tuple[str, ...]) -> tuple:
    """`_sub_chunk_walk`'s staging at key block `keys`: each output's gated rows once, the later sub-chunks'
    keys gated up (`algebra.key_block_pairs`), and the step's prefix in its decays' form
    (`Call.decay_halves`), plain (its rows read at the sub-chunks' first tokens); its landings a sub-chunk's
    row of pairs each output's
    (`intra_block_stored`). The keys gated up take one buffer every sub-chunk restages where the issuer's
    products are done when issued (mma.sync's, `Family.products_overlap` false), one a sub-chunk where its
    products may still read them as the next is staged: a buffer a sub-chunk held 32 KiB more a program at
    Kimi Linear's 64-key block in two parts. The tiles the walk's read-out takes are `_read_out_staged`'s."""
    chunk, pairing, sub = call.chunk, _pairing_operand(call), algebra.SUB
    held = call.held
    landing = {"square": held.landing(sub, chunk),
               **({"inverse": held.landing(sub, chunk)} if "system" in products else {})}
    lefts = tuple(staging_tiles(call.family, pairing, (chunk, keys))[0] for _ in products)
    raised = staging_tiles(call.family, pairing,
                           *((chunk, keys),) * (_later(call) if call.family.products_overlap else 1))
    formed = plain_memory(call.family, (call.decay_halves, chunk, keys), jnp.float32)
    return (lefts, raised, formed), landing


def _read_out_staged(call: Call, products: tuple[str, ...]) -> tuple:
    """The tiles `_read_out` takes past the walk, none of them at a key block (`launch_kernel`'s
    `after_walks`, in their own scope where the family scopes its walks apart): a row block's tile the own
    scores are copied into, plain, as a thread's copy addresses it; and solving, the own inverses' tiles
    (`own_loaded`, a part each, plain), the substitution's left and right operands and its rows of blocks,
    in the merges' form, scoped apart from the walk's staging so the two share no bytes (row 13507)."""
    chunk, sub = call.chunk, algebra.SUB
    inverted = inverse_form(call)
    wide = plain_memory(call.family, (sub, chunk), placed_form(call).stored)
    if "system" not in products:
        return wide, (), (), (), ()
    own = (tuple(plain_memory(call.family, (chunk, sub), inverted.stored) for _ in range(inverted.parts)),)
    return wide, own, *staging_tiles(call.family, inverted, (sub, chunk), (sub, chunk), (chunk, chunk))


def intra_rows(call: Call, name: str, operand: Callable[[str], jax.Array], beta, *,
               reads: bool = False) -> jax.Array:
    """An intra output's rows of a key block fp32: the scores' the queries; the system's each key, or each
    read where the call erases along reads of its own (`reads`: `recurrence.Hooks.erase` 'read', the
    system `beta b k^T`), scaled by its write strength (`beta`, the chunk's `[C]`), its pairs strict; each
    formed as its products are."""
    if name == "scores":
        return operand("queries")
    return algebra.write_gated(operand("reads" if reads else "keys"), call.family.rows_of(beta))


def pairing_parts(held: int) -> int:
    """The parts the factored pairs' fp32 operands take to their products (`algebra.key_block_pairs`) in a
    call holding its values in `held` parts: in a 16-bit call two bf16 parts, 16 of their bits, in the bytes
    one fp32 value stages in; an fp32 call's three. One TF32 part a pair, as fla's sub-chunk products take
    it, loses the outputs under tiny gates at the floor at a sub-chunk's first tokens, where pairs across its
    edge cancel; two parts hold them (row 10382)."""
    return product.bf16_part_count(jnp.float32, accurate=True) if held > 1 else 2


def _pairing_operand(call: Call) -> Operand:
    """The form the factored pairs' fp32 operands take (`pairing_parts`)."""
    return Operand(call.rows, pairing_parts(call.held.parts), jnp.dtype(jnp.float32),
                   stacked=call.family.copies_in_pieces)


