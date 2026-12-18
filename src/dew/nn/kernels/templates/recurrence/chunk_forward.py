"""The recurrence template's forward over a call's chunks: its operands laid in rows of sequences and padded
to whole blocks and chunks (`prepared`), its launches in turn (`templates.recurrence.mainloop`'s: the
inverse and the weighted keys and values, the states, then the output), and the values its fast backward
reads kept (`kept_forward`)."""

import contextlib
import contextvars
import dataclasses
from collections.abc import Callable, Iterator

import jax
import jax.numpy as jnp
import numpy as np

from dew.algebra import scan
from dew.nn import norms
from dew.nn.kernels import (
    chunked_launch,
    generation,
    recurrence,
    recurrence_algebra as algebra,
    tables,
    targets,
)
from dew.nn.kernels.chunked_launch import zero_padded
from dew.nn.kernels.templates import mosaic, product
from dew.nn.kernels.templates.recurrence import own_pairs
from dew.nn.kernels.templates.recurrence.intra import _intra, _prefix
from dew.nn.kernels.templates.recurrence.mainloop import (
    PLANNED,
    Call,
    Operand,
    Tiles,
    Walked,
    _parts,
    _solved,
    _solves_apart,
    family_of,
    issuing,
    multiplies,
    padded_widths,
    per_key_refusal,
    walks_table,
)
from dew.nn.kernels.templates.recurrence.output import Normed, output_launch
from dew.nn.kernels.templates.recurrence.states import _states
from dew.nn.kernels.templates.recurrence.table import Table, turning_rows
from dew.nn.kernels.templates.recurrence.weighted import _weighted, weighted_kernel

_OBSERVED: contextvars.ContextVar[list[Call] | None] = contextvars.ContextVar(
    "recurrence_observed_calls", default=None)
"""Dispatched `Call` records collected by `observed()` outside tile planning (`PLANNED`)."""


@contextlib.contextmanager
def observed() -> Iterator[list[Call]]:
    """Collect each dispatched `Call` constructed by `prepared()` outside tile planning (`PLANNED`)."""
    calls: list[Call] = []
    token = _OBSERVED.set(calls)
    try:
        yield calls
    finally:
        _OBSERVED.reset(token)


RESET = -1024.0
"""The log decay a token where a document starts in a packed row laid on its own chunks (`resets`): its
memory before the token decays to zero (base-2 exponents past -127 are `algebra.between`'s and `raised`'s
exact zero), so every pair, memory read and carry across the start is zero as a chunk's launches form them,
none masked: mamba_ssm's chunked scan masks its `seq_idx` pairs alike (`_chunk_scan_fwd`)."""


def resets(starts, length: int, chunk: int, *, decays: bool, forked: bool) -> bool:
    """Whether a packed call's rows keep their own chunks (`_layout`'s aligned runs), each document start a
    reset of its token's log decay (`RESET`) rather than a chunk of its own: its rows whole chunks, its
    decay a token's own (`decays`, a decay a head given a token: a decay a key dimension's own pairs factor
    their decays, which a reset's would overflow, `intra`), and no forked table, which loads and stores its
    documents' memories at chunks' edges (`chunked_launch.ForkedChunks`). Laid from each document's chunk
    edge instead, its rows take more chunks than their tokens fill and gather every operand in and out (row
    15426)."""
    return starts is not None and decays and not forked and length % chunk == 0


def _aligned_runs(starts, bound: int, chunk: int) -> jax.Array:
    """The walks' table (`Walked`, `[B * N, 8]`, `walks_table`) of a packed call laid on its rows' own
    chunks, its documents started by resets (`resets`): each row's runs, a run from a chunk a document starts
    in (and the row's first) to the chunk before the next such chunk, at most `N = min(bound + 1, chunks a
    row)` a row (a later start chunk walked through, its reset a decay). A reset kills the memory a chunk
    enters, so a run's walk need not take the memory the chunk before it left: it starts from none. Where
    its first chunk's first start lies past its first token, that chunk's rows before it read the memory the
    run before it leaves, which that run stores, walking the chunk as its last (`quiet_last`), and this run
    stores nothing there (`quiet_first`); its own memory at the chunk's end is the same either way, the
    reset having killed what entered. The row's first run takes its memory and its last gives it."""
    batch, length = starts.shape
    per_row = length // chunk
    count = min(bound + 1, per_row)
    by_chunk = jnp.asarray(starts, bool).reshape(batch, per_row, chunk)
    starting = jnp.any(by_chunk, axis=-1)
    # A chunk a document starts in past its first token: its rows before the start continue a document.
    split = jnp.concatenate((starting & ~by_chunk[..., 0], jnp.zeros((batch, 1), bool)), axis=1)
    heads = starting.at[:, 0].set(True)
    order = jnp.cumsum(heads, axis=1) - 1
    heads = heads & (order < count)
    rows = jnp.arange(batch)[:, None]
    placed = jnp.where(heads, order, count + 1)
    found = jnp.full((batch, count + 1), per_row, jnp.int32).at[rows, placed].set(
        jnp.broadcast_to(jnp.arange(per_row, dtype=jnp.int32), (batch, per_row)), mode="drop")
    first, after = found[:, :-1], found[:, 1:]
    live = first < per_row
    tail = jnp.take_along_axis(split, after, axis=1)
    last = jnp.where(after < per_row, after - 1 + tail, per_row - 1)
    index = jnp.arange(count)[None, :]
    return walks_table(*(x.reshape(-1) for x in (
        jnp.where(live, rows * per_row + first, 0), jnp.where(live, last - first + 1, 0),
        jnp.broadcast_to(rows, first.shape), live & (index == 0), live & (after >= per_row),
        live & (index > 0) & jnp.take_along_axis(split, jnp.minimum(first, per_row), axis=1), live & tail)))


def _layout(batch: int, length: int, starts, max_segments: int | None, firsts=None, *, chunk: int,
            forked: bool = False, aligned: bool = False):
    """A call's tokens `chunk` at a time: `(chunks, taken [chunks], sequences [N, 8], laid, unlaid, live)`,
    each chunk's tokens, each sequence's walk (`Walked`; `_states`), the maps from `[B, T, ...]` to the
    chunks' rows `[chunks * C, ...]` (a chunk's rows past its tokens zero) and back, and whether every
    sequence the table lays walks a chunk (`Call.walks_live`): an unpacked call's, one a row of its
    positive length, where a packed or forked call's table lays as many as its documents' bound, most of
    them empty. An aligned call's chunks are its
    rows' own, unmoved: one sequence a row, or, a packed call's whose starts are resets (`aligned`,
    `resets`), its rows' runs (`_aligned_runs`). A `forked` call's documents are laid as a packed call's
    are, each from a chunk's edge, and each row walks its documents' chunks in turn, one sequence a row, its
    documents taking their memories up from its table (`chunked_launch.ForkedChunks`)."""
    tokens = batch * length
    if (starts is None or aligned) and length % chunk == 0:
        chunks = tokens // chunk
        if aligned:
            bound = length if max_segments is None else max_segments
            sequences = _aligned_runs(starts, bound, chunk)
        else:
            # Each row one sequence, entering its memory and leaving it.
            none = np.zeros(batch)
            sequences = jnp.asarray(tables.packed(Walked(
                np.arange(batch) * (length // chunk), np.full(batch, length // chunk), np.arange(batch),
                np.ones(batch), np.ones(batch), none, none, np.full(batch, batch)), np), jnp.int32)
        return (chunks, jnp.full((chunks,), chunk, jnp.int32), sequences,
                lambda x: x.reshape(tokens, *x.shape[2:]), lambda x: x.reshape(batch, length, *x.shape[1:]),
                not aligned)
    if starts is None:
        spans = chunked_launch.sequences(batch, length, chunk=chunk)
    else:
        bound = length if max_segments is None else max_segments
        spans = chunked_launch.packed_sequences(starts, firsts, bound, chunk=chunk)
    table = tables.unpacked(chunked_launch.ChunkSpan, lambda i: jnp.asarray(spans.chunks)[:, i])
    span = tables.unpacked(chunked_launch.Span, lambda i: jnp.asarray(spans.spans)[:, i])
    chunks, taken = table.taken.shape[0], table.taken
    sizes = -(-span.tokens // chunk)
    live, firsts = span.tokens > 0, jnp.cumsum(sizes) - sizes
    if forked:
        # A row's documents' chunks follow one another (`cu_seqlens`' order): its walk their first's on.
        row = jnp.clip(span.memory, 0, batch - 1)
        opening = jax.ops.segment_min(jnp.where(live, firsts, chunks), row, num_segments=batch)
        walked = jax.ops.segment_sum(jnp.where(live, sizes, 0), row, num_segments=batch)
        ones, zeros = jnp.ones(batch, jnp.int32), jnp.zeros(batch, jnp.int32)
        sequences = walks_table(opening, walked, jnp.arange(batch), ones, ones, zeros, zeros)
    else:
        none = jnp.zeros_like(sizes)
        sequences = walks_table(firsts, sizes, span.memory, live & (span.takes == 1),
                                live & (span.gives == 1), none, none)
    place = jnp.arange(chunk)
    real = (place[None, :] < taken[:, None]).reshape(-1)
    index = jnp.where(real, (table.start[:, None] + place[None, :]).reshape(-1), tokens)
    rows = jnp.zeros((tokens,), jnp.int32).at[index].set(jnp.arange(chunks * chunk, dtype=jnp.int32),
                                                         mode="drop")

    def laid(x):
        # A host array taken as JAX's (a cotangent given as one), whose rows the traced index gathers.
        flat = jnp.asarray(x).reshape(tokens, *x.shape[2:])
        kept = real.reshape((-1,) + (1,) * (flat.ndim - 1))
        return jnp.where(kept, flat[jnp.minimum(index, tokens - 1)], jnp.zeros((), x.dtype))

    def unlaid(x):
        return x[rows].reshape(batch, length, *x.shape[1:])

    return chunks, taken, sequences, laid, unlaid, starts is None


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class ForkedTable:
    """A forked call's table as the template takes it, its documents laid as a packed call's are, each from a
    chunk's edge (`chunked_launch.ForkedChunks`): each row's given memories `given` `[B, S', HV, Dk, Dv]`
    fp32, the slot each chunk takes up and stores its memory in, `loads` and `stores` `[NC]`
    (`table.Table`), its entry write `entries` `[NC, HV, Dk, Dv]` fp32 where the call gives one, the row each
    chunk walks (`rows` `[NC]`), and the stored slots a row holds, `held` (static: its walks' outputs are
    shaped by it)."""

    given: jax.Array
    loads: jax.Array
    stores: jax.Array
    entries: jax.Array | None
    rows: jax.Array
    held: int = dataclasses.field(metadata={'static': True})
    adds: jax.Array | None = None
    turning: tuple | None = None
    """Each chunk's load rotation `(cos, sin)` `[NC, HV, A]` (`chunked_launch.ForkedChunks.turning`), where
    a turned call gives one."""


def tabled(forked: ForkedTable, width: int, columns: int) -> Table:
    """`forked` as the walks take it (`table.Table`): its memories padded to the call's key and value
    widths and laid as the memories are, a row past each end where it turns them (`Table.pad`), its slots
    a chunk's, its load rotation a key row's coefficients (`table.turning_rows`)."""
    pad = 0 if forked.turning is None else 1

    def laid(x):
        x = zero_padded(zero_padded(x.astype(jnp.float32), x.ndim - 2, width), x.ndim - 1, columns)
        return jnp.pad(x.reshape(-1, columns), ((pad, pad), (0, 0)))

    entries = None if forked.entries is None else laid(forked.entries)
    turning = None
    if forked.turning is not None:
        cos, sin = forked.turning
        turning = tuple(part.reshape(part.shape[0], -1).astype(jnp.float32)
                        for part in turning_rows(cos, sin, width))
    return Table(laid(forked.given), forked.loads.reshape(-1).astype(jnp.int32),
                 forked.stores.reshape(-1).astype(jnp.int32), entries, forked.rows, forked.given.shape[1],
                 forked.held, None if forked.adds is None else forked.adds.reshape(-1).astype(jnp.int32),
                 turning)


def forward(q, k, v, g, beta, h0=None, **options):
    """The chunked rule's forward on this mainloop: `(o [B, T, HV, Dv], final [B, HV, Dk, Dv])` for `q`, `k`
    `[B, T, H, Dk]`, `v` `[B, T, HV, Dv]`, the natural log decay `g`, a head's `[B, T, HV]` (the gated delta
    rule) or a key dimension's `[B, T, HV, Dk]` (Kimi delta attention), the write gate `beta` `[B, T, HV]` and
    each row's initial memory `h0` `[B, HV, Dk, Dv]` (zero where None), as `recurrence_chunk.fla_rule` takes
    them: `starts` `[B, T]` marks packed documents' first tokens, at most `max_segments` a row (the row's
    length where None, which the chunks' layout is sized by), each a sequence of its own from a zero memory
    but a row's first, which takes `h0` unless its first token begins a document; the queries scaled by
    `scale` (`Dk^-1/2` where None); the output in the operands' common dtype, fp32 where `wide`, the final
    memory fp32. Without the `delta` rule nothing is corrected and each token writes its values gated by
    `beta` (the identity inverse: Mamba2's SSD through its rated decay's log gates, the gated linear
    attentions, GLA's with a decay a key dimension). Keys and values padded to whole blocks (`block_of`), at
    any width whose launches the device holds (the template's legality, `template.planned`'s shared memory and
    registers a launch). Its states and output launches take `tiles` (the template's config,
    `templates.recurrence.template`), and its launches issue by `family`'s bundle (the device's, `family_of`,
    where None), interpreted where `interpret`. A `rounded` call takes the run's fast forms' numbers: without
    the delta rule (Mamba2's SSD, whose 16-bit numbers are mamba_ssm's, or fla's simple GLA, its write gated
    on the values where `values_gated`, `Call.values_gated`) it passes its values between launches in the
    operands' dtype, and an fp32 call's products take its operands as TF32 where its family's products
    take them transposed (mma.sync's), else in `FAST_PARTS` bf16 parts (`prepared`, `_parts`). A `ranged`
    16-bit delta rule, whose form proves no bound on its chunk inverse, solves it at fp32's range (`_merged`).
    A `skip` `[HV]` of a call without the delta rule adds `D v` to the output: in the output launch where the
    write gate takes the keys' side (`Call.gated_keys`, Mamba2's SSD), as mamba_ssm's output kernel adds it,
    else to the output after it, landed fp32 and rounded once, the launches holding the values gated. A
    `forked` call's documents, laid from chunks' edges, take their memories up from its table
    (`ForkedTable`). The delta rule's keys erase along reads of their own where `reads` `[B, T, H, Dk]` is
    given (`recurrence.Hooks.erase` 'read', the preconditioned delta rules'): `S' = (I - beta k b^T) D S +
    beta k v^T`, the system's rows and the weights the reads' (`beta b k^T`, `w = X (b beta exp g)`), the
    memory's writes and the scores the keys' (`prepared`). Where `normed` (`norms.OutputNorm`) is given,
    the output leaves through the gated
    RMS norm in the output launch's epilogue (`output.Normed`), its gate `gate` `[B, T, HV, Dv]` and `weight`
    `[Dv]`, in the operands' dtype; a norm over several heads (`norms.OutputNorm.heads`) the launch's
    statistics alone, each head's totals emitted beside the output and the group's norm finished from them
    (`norms.grouped_finished`)."""
    return kept_forward(q, k, v, g, beta, h0, keeps=False, **options)[:2]


def kept_forward(q, k, v, g, beta, h0=None, *, tiles: Tiles, starts=None, firsts=None,
                 max_segments: int | None = None,
                 scale: float | None = None, delta: bool = True, wide: bool = False,
                 family: mosaic.Family | None = None, interpret: bool = False,
                 keeps: bool = True,
                 rounded: bool = False, apart: int = 0, values_gated: bool = False, unit_pairs: bool = False,
                 decay_bound: float | None = None, unit_write: bool = False, ranged: bool = False,
                 skip=None, forked: ForkedTable | None = None,
                 reads=None, normed: norms.OutputNorm | None = None, gate=None,
                 weight=None) -> tuple:
    """`forward`'s `(o, final)` and what the fast backward takes rather than compute again
    (`mainloop_backward.gradients`' `inverse` and `kept`): each chunk's inverse under a decay a head
    (`_solved`'s, None otherwise or where the call `keeps` none, `forward`'s), as fla's backward keeps its
    `A`, and the launches' weighted keys, memories, corrected values, a forked call's stored slots and under
    a decay a key dimension its prefix, its scores and its keys gated to their chunks' ends, `(w, h,
    corrected, stored, prefix, scores, keys)`, which the port keeps unless a remat rung recomputes them
    (`residuals.RECOMPUTED`), the caller's choice: the prefix and the scores, kept as fla_kda keeps its
    decay's cumulative sum and its `Aqk`, spare the backward the prefix's launch and its two intra walks (the
    walks 218 us of a Kimi Linear layer's 2215 us training step on a B200), and the keys its keys' launch
    (`recurrence_decayed_keys`, 34 us there).
    Where `normed` is given (`forward`'s, a forward without a gradient's:
    a training call's norm follows its launches, `recurrence_chunk._normed`), the output is the
    epilogue's."""
    assert normed is None or skip is None or not delta, "an epilogue follows a skip the output launch adds"
    erasing = False
    if keeps:
        # A training forward, in the form its fast backward takes (`erased_form`).
        delta, reads, erasing = erased_form(delta, k, g, reads, rounded=rounded, skipped=skip is not None,
                                            apart=apart, values_gated=values_gated, unit_write=unit_write)
    run = prepared(q, k, v, g, beta, h0, starts=starts, max_segments=max_segments, scale=scale, delta=delta,
                   tiles=tiles, family=family, interpret=interpret, keeps=keeps, firsts=firsts,
                   rounded=rounded, apart=apart, values_gated=values_gated, unit_pairs=unit_pairs,
                   decay_bound=decay_bound, unit_write=unit_write, ranged=ranged, forked=forked,
                   out_dtype=jnp.float32 if wide else None, skipped=skip is not None, reads=reads,
                   erasing=erasing)
    call, tiles, out_dtype = run.call, run.tiles, run.landed
    # The skip in the launch that holds the values as given (`Call.gated_keys`); where they hold them gated,
    # added to the output after it, landed fp32 (the output rounded once).
    fused = skip if call.gated_keys else None
    epilogue, sides = None, ()
    # The epilogue in the launch where it follows the skip there and normalizes the rows the launch stores: a
    # row whole across its value blocks, but where a chunk walks a block of rows at a time (`Call.pair`), or
    # a group spanning several heads, whose launch emits its rows' sums a block at a time (`heads`). Else the
    # layers' norm follows the launch, the skip added first.
    in_launch = (normed is not None and (skip is None or fused is not None)
                 and (call.pair_blocks == 1 or normed.heads > 1))
    after = normed if normed is not None and not in_launch else None
    if in_launch:
        # The norm a row hook over the head's real values (`norms.norm_row_hook`): its gate laid as the
        # output's rows and heads are, its weight every head's, each padded to the launch's value width; a
        # group's over several heads reads no weight (its norm finished from the launch's sums).
        columns = call.value_width
        assert normed is not None and gate is not None and weight is not None, "an epilogue reads its sides"
        padded = None if normed.heads > 1 else zero_padded(weight, 0, columns).astype(jnp.float32)
        hook = norms.norm_row_hook(normed, run.value_width, out_dtype,
                                   run.laid(zero_padded(gate, 3, columns)).reshape(call.rows, call.heads,
                                                                                    columns), padded)
        epilogue = Normed.of(hook, jnp.dtype(normed.read_in or jnp.float32).name)
        sides = tuple(side.value for side in hook.sides)
    turn_loads = run.table.loads if run.table is not None and run.table.turning is not None else None
    # Read back by the norm after the launch, its rows land in the norm's read dtype, as the epilogue reads
    # the launch's fp32 sums; fp32 where the skip is added after it (the output rounded once).
    later = fused is None and skip is not None
    landed = (jnp.dtype(jnp.float32 if later else after.read_in or jnp.float32) if after is not None
              else out_dtype)
    o = output_launch(run.q, run.k, run.h, run.corrected, run.prefix, run.taken, run.beta, call, tiles,
                      scale=run.scale, out_dtype=landed, scores=run.scores, skip=fused, normed=epilogue,
                      sides=sides, turn_loads=turn_loads)
    grouped = epilogue is not None and epilogue.emits
    o, totals = o if grouped else (o, None)
    o = run.unlaid(o.reshape(call.rows, call.heads, call.value_width))[..., :run.value_width]
    returned = jnp.dtype(jnp.float32 if wide else run.dtype)
    if later:
        o = recurrence.skip_added(o, skip, v, jnp.float32).astype(returned)
    if normed is not None and totals is not None:
        o = norms.grouped_finished(normed, o, run.unlaid(totals.T), gate, weight, out_dtype, jnp.float32)
    elif after is not None:
        read = o.astype(after.read_in or jnp.float32)
        o = norms.output_normed(after, read, gate, weight, returned, jnp.float32)
    keyed = (run.prefix, run.scores, run.keys) if call.per_key and after is None else (None, None, None)
    return o, run.final, (run.a, (run.w, run.h, run.corrected, run.stored, *keyed))


@dataclasses.dataclass(frozen=True)
class _Run:
    """A call's operands laid a chunk at a time and the forward's values before the output (`prepared`):
    what the output launch and the backward's take."""

    call: Call
    tiles: Tiles
    dtype: jnp.dtype
    scale: float
    key_width: int
    value_width: int
    batch: int
    q: jax.Array
    k: jax.Array
    v: jax.Array
    prefix: tuple
    """The decay's prefix within each chunk, its limbs (`Call.prefix_limbs`): under a decay a head a head's
    row of vectors each `[HV, R]` (`_scalar_prefix`'s: a rounded call's one sum, else the compensated pair);
    under one a key dimension `[R, HV * Dk]` each (`intra._prefix`'s: its rounded sum alone where its decays
    are bounded)."""
    beta: jax.Array
    a: jax.Array | None
    w: jax.Array | None
    keys: jax.Array
    """The keys the memory takes: the laid keys under a decay a head, gated to each chunk's end
    (`algebra.key_decayed_write`, `_weighted`'s) under one a key dimension."""
    scores: jax.Array | None
    h: jax.Array | None
    corrected: jax.Array | None
    final: jax.Array | None
    taken: jax.Array
    sequences: jax.Array
    laid: Callable
    unlaid: Callable
    u: jax.Array | None = None
    """The states launch's values: the weighted values under the delta rule, else the values laid."""
    h0: jax.Array | None = None
    """Each row's entering memory `[B * HV * Dk, Dv]` fp32, as the states launch takes it."""
    table: Table | None = None
    """A forked call's table, as its walks take it (`tabled`)."""
    landed: jnp.dtype | None = None
    """The dtype the output launches land the output in (`prepared`'s)."""
    stored: jax.Array | None = None
    """A forked call's stored slots, the finals its storing documents left `[B * held * HV * Dk, Dv]` fp32
    (`states._states`'), where its table holds any."""
    reads: jax.Array | None = None
    """The reads the delta rule's keys erase along, laid as the keys are (`forward`'s `reads`), where the
    call takes them."""
    resets: bool = False
    """Whether its packed rows keep their own chunks, each document's start its token's decay's reset
    (`resets`, `RESET`): the gradient of a start's decay, which scales a memory reset to none, is zero."""

    def shaped(self, memory: jax.Array) -> jax.Array:
        """Memories `[B * HV * Dk, Dv]` as the call's `[B, HV, Dk, Dv]`."""
        width, columns = self.call.width, self.call.value_width
        return memory.reshape(self.batch, self.call.heads, width, columns)[:, :, :self.key_width,
                                                                            :self.value_width]


def _scalar_prefix(g, decays, taken, chunks, chunk, heads, *, rounded: bool, target: targets.GpuTarget):
    """Lay a decay a head's prefix's limbs out for each head's walkers, `[heads, chunks * chunk]` each
    (`mainloop.Call.prefix_limbs`), a token's decays laid a head's chunks a row before the prefix is summed,
    so it is written in the walkers' layout (transposing its outputs after it took launches of XLA's own). A
    `rounded` call's (the run's fast forms' numbers, fla's and mamba_ssm's) one plain fp32 cumulative sum of
    its base-2 decays within each chunk, as fla's chunk_local_cumsum and mamba_ssm's _chunk_cumsum sum them;
    else the compensated pair (`algebra.prefix`), whose reduce-window ran as launches of XLA's own in an
    SSD's forward. On a TPU (`target`) the pair is the compensated scan's (`scan.compensated`, each level a
    vector fusion): its XLA runs a variadic reduce-window's combine as scalar code, Mamba-3's 64 heads'
    prefix at 2,048 tokens 16.5 ms of a v5e's 24 ms forward. A slope a head (`g.ndim == 1`) takes its exact
    count's product's pair either way (`algebra.constant_prefix`)."""
    if g.ndim == 1:
        count = jnp.minimum(jnp.arange(1, chunk + 1), taken[:, None]).astype(g.dtype)
        return tuple(x.reshape(chunks * chunk, heads).T for x in algebra.constant_prefix(g, count))
    by_head = decays.reshape(chunks, chunk, heads).transpose(2, 0, 1)
    if rounded:
        return jnp.cumsum(by_head * np.float32(algebra.LOG2_E), axis=2).reshape(heads, chunks * chunk),
    if targets.tpu(target):
        scaled, error = algebra.prefix_terms(by_head)
        return tuple(x.reshape(heads, chunks * chunk) for x in scan.compensated(scaled, low=error, axis=2))
    return tuple(x.reshape(heads, chunks * chunk) for x in algebra.prefix(by_head[..., None]))


def _taken(dtype, family: mosaic.Family | None, *, per_key: bool, rounded: bool, delta: bool,
           skipped: bool) -> mosaic.Family:
    """The bundle a call of these forms issues by (`family`, the device's where None, `family_of`), refusing
    a call the mainloop does not take (`prepared`'s): a device no bundle claims, operands neither 16-bit nor
    fp32 or ones its products do not multiply (`mainloop.multiplies`), a decay a key dimension's form it
    refuses (`per_key_refusal`), and a skip beside the delta rule, whose gradient no launch of the delta rule
    takes (the chunked op adds it after the template)."""
    family = family_of(dtype) if family is None else family
    if family is None:
        raise NotImplementedError(f"the mainloop has no bundle for the "
                                  f"{targets.family(generation.device_generation())!r} family")
    if dtype not in (jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float16), jnp.dtype(jnp.float32)):
        raise NotImplementedError(f"the mainloop takes 16-bit and fp32 operands, not {dtype}")
    if not multiplies(family, dtype):
        raise NotImplementedError(f"the {family.name} bundle's products multiply no {dtype} operands")
    if per_key and (refused := per_key_refusal(dtype, rounded=rounded)):
        raise NotImplementedError(refused)
    if skipped and delta:
        raise NotImplementedError("the template takes the skip of a call without the delta rule alone, its "
                                  "local backward the skip's gradient (`mainloop_backward._local_back`); the "
                                  "delta rule's is added after it (`recurrence_chunk.chunk`)")
    return family


def erased(delta: bool, k, g, *, rounded: bool, skipped: bool = False, apart: int = 0,
           values_gated: bool = False, unit_write: bool = False) -> bool:
    """Whether a training call runs as the delta rule erasing along reads of zero (row 16678): a 16-bit
    decay a key dimension without the delta rule at its upstream release's rounding (`rounded`: RWKV6's,
    whose bar is fla's `chunk_rwkv6`, `recurrence_chunk.rwkv6`), `S' = D S + beta k v^T`, is exactly the read
    erase's `S' = (I - beta k 0^T) D S + beta k v^T` (`recurrence.Hooks.erase` 'read'), whose fast backward
    under a decay a key dimension (`key_backward`) takes it at fla's rounding; its write gate the call's own
    (`prepared`'s `erasing`), its zero reads' gradient no operand's. An fp32 call, one under the accurate
    forms, a skip, a readout apart or a unit write keeps its own launches."""
    return (not delta and g.ndim == 4 and rounded and jnp.dtype(k.dtype).itemsize == 2
            and not (skipped or apart or values_gated or unit_write))


def erased_form(delta: bool, k, g, reads, **form) -> tuple[bool, jax.Array | None, bool]:
    """A training call's `(delta, reads, erasing)` as its launches take them, `kept_forward`'s and
    `mainloop_backward.kept_backward`'s alike: the delta rule along reads of zero where it runs as the read
    erase's (`erased`, `form` its keywords), else as given."""
    if erased(delta, k, g, **form):
        return True, jnp.zeros_like(k), True
    return delta, reads, False


def _reads_taken(reads, k, *, delta: bool) -> None:
    """Refuses `reads` (`forward`'s) the mainloop takes none of: but of the keys' shape, under the delta
    rule."""
    if reads is not None and (not delta or reads.shape != k.shape):
        raise NotImplementedError("the mainloop's keys erase along reads of their own, of the keys' shape, "
                                  "under the delta rule alone: the portable math takes the rest")


def _padded(q, k, v, g, beta, h0, reads, width: int, columns: int, *, dtype, delta: bool) -> tuple:
    """`prepared`'s operands in the launches' dtypes and padded widths: `(q, k, v, g, beta, h0, reads)`, the
    queries, keys and reads `width` wide and the values `columns` in `dtype`, a decay a key dimension's
    `width` wide in fp32, the delta rule's write gate in the operands' dtype as fla's layer holds it (without
    the delta rule the reference's own fp32, Mamba-2's `dt`), and the entering memory fp32 `[B, HV, width,
    columns]` (zero where None); `reads` a list, empty where none are given."""
    batch, heads = v.shape[0], v.shape[2]
    given = () if reads is None else (reads,)
    q, k, *reads = (zero_padded(x.astype(dtype), 3, width) for x in (q, k, *given))
    v = zero_padded(v.astype(dtype), 3, columns)
    g = zero_padded(g.astype(jnp.float32), 3, width) if g.ndim == 4 else g.astype(jnp.float32)
    beta = (beta.astype(dtype) if delta else beta).astype(jnp.float32)
    h0 = (jnp.zeros((batch, heads, width, columns), jnp.float32) if h0 is None
          else zero_padded(zero_padded(h0.astype(jnp.float32), 2, width), 3, columns))
    return q, k, v, g, beta, h0, reads


def _decayed_keys(k, v, prefix, beta, taken, call: Call):
    """Under a decay a key dimension, the keys gated to their chunks' ends (`_weighted` without the delta
    rule, `recurrence_decayed_keys`): the memory's write's keys."""
    decaying = dataclasses.replace(call, delta=False)
    keys, = _weighted(k, v, None, prefix, beta, taken,
                      issuing(decaying, _weighted, name=weighted_kernel(decaying)))
    return keys


def _key_scores(q, k, prefix, beta, taken, call: Call, kept, *, scale: float, solves: bool, reads) -> tuple:
    """Under a decay a key dimension, `(scores, inverse)`: each chunk's scores and, where the call `solves`,
    its system's inverse (`own_pairs.intra_own`, `_intra`), else None; the scores the forward kept where it
    kept them (`kept`, `kept_forward`'s), as fla_kda's backward reads its `Aqk`, its intra walks not run
    again."""
    if kept is not None and kept[5] is not None:
        return kept[5], None
    products = ("scores", "system") if solves else ("scores",)
    own = own_pairs.intra_own(q, k, prefix, beta, taken, call, scale=scale, products=products, reads=reads)
    scores, *system = _intra(q, k, prefix, beta, taken, own, call, scale=scale, products=products,
                             reads=reads)
    return scores, system[0] if solves else None


def prepared(q, k, v, g, beta, h0, *, starts, max_segments, scale, delta, tiles, family, interpret,
             firsts=None, inverse=None, kept=None, keeps: bool = True, rounded: bool = False, apart: int = 0,
             values_gated: bool = False, unit_pairs: bool = False,
             decay_bound: float | None = None, ranged: bool = False, forked=None,
             out_dtype=None, skipped: bool = False, reads=None, unit_write: bool = False,
             erasing: bool = False) -> _Run:
    """`forward`'s operands checked, padded and laid, and its launches before the output run: under a decay a
    head the solve's but where its `inverse` is given, and the weighted and states launches' but where their
    `kept` values, `(w, h, corrected, stored, prefix, scores, keys)`, are (`kept_forward`'s; its final
    memory then None; under a decay a key dimension the prefix's launch where `prefix` is, its intra walks
    where `scores` are and its keys' where `keys` are), its output
    landing in `out_dtype` (the operands' where None), or in fp32 where a skip is added to it after the
    launches (`skipped`, `kept_forward`), so it rounds once (`_Run.landed`). A
    skip is a call's without the delta rule alone (`skipped` with `delta` refused). The solve stores its
    inverse where the call `keeps` it (`_solved`). A forked call's documents, laid as a packed call's are (its
    `starts`, `firsts` and `max_segments`), give `forked` (`tabled`): each row's walk takes up each document's
    memory from its table (`table.Table`). Where `reads` is given (`forward`'s), the solve and weighted
    launches form the system's rows and the weights from them (`_reads_taken`). Where `erasing` (`erased`),
    a call without the delta rule runs as the delta rule erasing along its zero `reads`: its write gate as
    given and its intermediates held as its own form holds them."""
    dtype, per_key = jnp.result_type(q, k, v), g.ndim == 4
    _reads_taken(reads, k, delta=delta)
    family = _taken(dtype, family, per_key=per_key, rounded=rounded, delta=delta, skipped=skipped)
    batch, length, _, key_width = k.shape
    heads, value_width = v.shape[2:]
    scale = key_width ** -0.5 if scale is None else scale
    width, columns = padded_widths(family, key_width, value_width, kept=keeps, per_key=per_key, tiles=tiles)
    q, k, v, g, beta, h0, reads = _padded(q, k, v, g, beta, h0, reads, width, columns, dtype=dtype,
                                          delta=delta and not erasing)
    if starts is not None:
        starts = jnp.asarray(starts, bool)
        h0 = jnp.where(starts[:, 0, None, None, None], 0.0, h0)
    aligned = resets(starts, length, tiles.chunk, decays=g.ndim == 3, forked=forked is not None)
    if aligned:
        # Each document's start a reset of its token's decay (`RESET`), its rows their own chunks.
        g = jnp.where(starts[..., None], RESET, g)
    chunks, taken, sequences, laid, unlaid, walks_live = _layout(
        batch, length, starts, max_segments, firsts, chunk=tiles.chunk, forked=forked is not None,
        aligned=aligned)
    rows = chunks * tiles.chunk
    given = Operand(rows, _parts(dtype, family, rounded), dtype, stacked=family.copies_in_pieces)
    # What the launches pass between them: the delta rule's in the operands' dtype, as fla's rounds it (the
    # port is its reference). Without it, a `rounded` call's (the SSD's under the run's fast forms, which its
    # route resolves, `recurrence_chunk.fast_rounding`) in the operands' dtype too, as mamba_ssm rounds its
    # scores and entered memories for its products (`_chunk_scan_fwd`'s `cb` and `prev_states`), its memory
    # summed and passed in fp32, a training call's boundaries in two limbs (`Call.limbed`), the port's pace
    # where fp32's three parts, three products a term, lose it; and fla's simple GLA's, its write gated on the
    # values (`values_gated`, `Call.values_gated`). Else, and under the accurate forms, fp32's three parts, as
    # the portable math holds them (a 16-bit call's rounded loses the output's and the final memory's
    # precision).
    held = (given if (delta and not erasing) or rounded
            else Operand(rows, product.bf16_part_count(), jnp.dtype(jnp.float32),
                         stacked=family.copies_in_pieces))
    if apart and (delta or per_key or tiles.chunk % apart):
        raise NotImplementedError("the mainloop reads a token's state apart from its group's writes under a "
                                  "decay a head without the delta rule alone, its chunk whole groups: the "
                                  "portable math takes the rest")
    # Interpreted, its bundle's target (`generation.interpreted_target`): a CPU's run plans as a GPU's.
    target = generation.interpreted_target() if interpret else generation.gpu_target()
    call = Call(heads, heads // k.shape[2], width, columns, rows, given, held, per_key, delta, family,
                interpret, target, tiles.chunk, ranged=ranged, apart=apart, values_gated=values_gated,
                unit_pairs=unit_pairs, decay_bound=decay_bound, producers=tiles.producers,
                residents=tiles.residents, keys=tiles.keys, issuers=tiles.issuers,
                rate_boundary=tiles.rate_boundary,
                local_scores=tiles.local_scores, head_slope=g.ndim == 1, unit_write=unit_write,
                grouped_terms=tiles.grouped_terms, claims=tiles.claims, alone=not keeps, runs=aligned,
                rounded=rounded, walks_live=walks_live, exact_sums=generation.exact_sums())
    # Recorded where an `observed()` block is active outside tile planning (`PLANNED`).
    if (observing := _OBSERVED.get()) is not None and PLANNED.get() is None:
        observing.append(call)
    table = None if forked is None else tabled(forked, width, columns)
    # A skip reads the values a launch holds as given (`Call.gated_keys`); else it is added after them.
    landed = jnp.dtype(jnp.float32 if skipped and not call.gated_keys else out_dtype or dtype)
    beta = laid(beta).reshape(rows, heads).T
    q, k, v, *reads = (given.split(laid(x).reshape(rows, -1)) for x in (q, k, v, *reads))
    reads = reads[0] if reads else None
    # Every product uses the same transition. Replaying it reuses the forward's inverse and, when
    # retained, its weights and states. Only a per-key decay needs a separate pairs launch.
    a, w, u, keys, scores = inverse, None, v, k, None
    solves = delta and inverse is None and kept is None
    decays = None if g.ndim == 1 else laid(g).reshape(rows, -1)
    if per_key:
        prefix = _prefix(decays, taken, call) if kept is None or kept[4] is None else kept[4]
        scores, solved = _key_scores(q, k, prefix, beta, taken, call, kept, scale=scale, solves=solves,
                                     reads=reads)
        a = solved if solves else a
    else:
        prefix = _scalar_prefix(g, decays, taken, chunks, call.chunk, heads, rounded=rounded,
                                target=call.target)
        if solves:
            separate = _solves_apart(call)
            a, *applied = _solved(k, v, prefix, beta, taken, call, applies=not separate,
                                  keeps=keeps or separate, reads=reads)
            if applied:
                w, u = applied
    if delta and kept is None and w is None:
        # The system erases along the reads. The memory always writes along the keys.
        rows_of = k if reads is None else reads
        w, u, *gated = _weighted(rows_of, v, a, prefix, beta, taken,
                                 issuing(call, _weighted, name=weighted_kernel(call)))
        if gated and reads is None:
            keys, = gated
    if per_key and (not delta or kept is not None or reads is not None):
        keys = kept[6] if kept is not None and kept[6] is not None else _decayed_keys(k, v, prefix, beta,
                                                                                      taken, call)
    h0 = h0.reshape(-1, columns)
    run = _Run(call, tiles, dtype, scale, key_width, value_width, batch, q, k, v, prefix, beta, a,
               w, keys, scores, None, None, None, taken, sequences, laid, unlaid, u=u, h0=h0,
               table=table, landed=landed, reads=reads, resets=aligned)
    if kept is not None:
        # The forward's saved states, with the delta rule's weights or without them (`w` None).
        (w, h, corrected, stored, *_) = kept
        return dataclasses.replace(run, w=w, h=h, corrected=corrected, stored=stored)
    # The states walk on the bundle its tiles take for it (`mainloop.issuing`).
    h, corrected, final, stored = _states(keys, w, u, prefix, beta, h0, sequences, taken,
                                          issuing(call, _states), tiles, run.table)
    return dataclasses.replace(run, h=h, corrected=corrected, final=run.shaped(final), stored=stored)
