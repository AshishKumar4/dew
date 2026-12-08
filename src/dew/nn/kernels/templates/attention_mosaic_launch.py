"""The attention template's Mosaic GPU forward launch (`attention_mosaic_forward`'s, split by concern): a
launch's grid and its program's place (`_placed`, `_program_views`), its key views (`_key_views`,
`_paged_views`), its allocations' layout and entry (`_entry`), its program (`_program_of`, `declared`), its
kernel body's roles (`_launch_body`: the consumers' walks and the producer's loads, `_per_role`, `_issuer`,
`_correction`) and the launch itself (`_launched`, `_launch`), with its stated cost (`_launch_flops`). The
consumers' walk and its steps are `attention_mosaic_forward`'s."""

from __future__ import annotations

import dataclasses
import functools
import math
from collections.abc import Callable

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import mosaic_gpu as plgpu

from dew.nn.kernels import generation, tuning
from dew.nn.kernels.templates import (
    attention_algebra as algebra,
    attention_mosaic_forward as fwd,
    handoffs,
    mosaic,
    persistent as persisting,
    placed as placed_mod,
    resources,
    rings,
)
from dew.nn.kernels.templates.attention import Hooks, kept_dtype, kinds_of
from dew.nn.kernels.templates.attention_mosaic_program import (
    BlockPlan,
    Tiles,
    TileWalk,
    _Hooked,
    _per_span,
    _Program,
    _Spans,
    _streamed,
    _views_of,
    approximate,
    forward_block_plan,
    forward_reduces,
    head_first,
    head_flat,
    head_layout,
    head_slice,
    hook_reduces,
    indexed_views,
    launch_scope,
    modelled,
    output_program,
    param_types,
    reducing,
    ref_width,
    riding,
    scopes_products,
    score_views,
    staged_after,
    stated,
)
from dew.nn.kernels.templates.attention_mosaic_registers import ForwardRegisters, staged_prologue_for
from dew.nn.kernels.templates.attention_mosaic_scores import launch_grid
from dew.nn.kernels.templates.attention_mosaic_trig import prologue_out_widths
from dew.nn.kernels.templates.cost import estimate
from dew.nn.kernels.templates.ring_family import RingFamily


def _key_views(family: mosaic.Family, named: dict, row, head, sources, table, *, page: int | None,
               block_k: int, column_block: jax.Array | None, kv_heads: int) -> dict:
    """The views a launch's rings read its keys and values from (`Family.opened`), at batch row `row` and key
    head `head`: a call's rows of keys at the row its `sources` name (`_views_of`; its own without), a paged
    pool's where its `table` maps them (`_paged_views`); the values' at their block of the columns where the
    launch walks one (`column_block`, the block's index among the columns' blocks), a step's block index
    the block's."""
    if page is None:
        views = _views_of(family, named, row if sources is None else sources[row], head, heads=kv_heads)
    else:
        views = _paged_views(named, table, row, head, page, block_k)
    if column_block is None or "values" not in views:
        return views
    ref, tile = views["values"]
    block = column_block

    def at_columns(j):
        # A paged tile's pages each at the column block (`rings.Rows`).
        indices = tile(j)
        if isinstance(indices, rings.Rows):
            return dataclasses.replace(indices, rest=(block,))
        return indices[0], block
    return {**views, "values": (ref, at_columns)}


def _paged_views(refs: dict, table, row, head, page: int, block_k: int) -> dict:
    """A paged call's streams' views (`_views_of`): each pool `[KV, P·page, D]`'s `[P·page, D]` at key head
    `head`, step `j` its key tile `j` where row `row`'s table maps it: of a page of several tiles, the
    tile's page `table[row, j // per]` and its place in it `j % per` (`per` tiles a page); of a tile of
    several pages (`count` a tile), each page's rows from its own (`rings.Rows`, a run a page)."""
    per, count = max(1, page // block_k), max(1, block_k // page)

    def tile(j):
        if count == 1:
            return (table[row, lax.div(j, per)] * per + lax.rem(j, per), 0)
        return rings.Rows(table.at[row], j * count, (0,), page)

    return {name: (ref.at[head], tile) for name, ref in refs.items()}


@tuning.one_call
def _launch(query, key, value, spans: _Spans | None, hooked: _Hooked, *,
            spec: algebra.Forward, hooks: Hooks, tiles: Tiles, family: mosaic.Family, training: bool,
            interpret: bool, columns: int | None = None, peaks: bool = False,
            anchors: tuple[jax.Array, jax.Array] | None = None, out_dtype=None, counted: bool = False,
            finishes: bool = False, splits: int = 1,
            table: tuple[jax.Array, int] | None = None, column_width: int | None = None,
            walks: fwd._Flags | None = None, sources: jax.Array | None = None, shared_by: int = 1,
            certified: bool = False, into: tuple | None = None,
            keeping: jax.Array | None = None, flags: bool = False, parts: int = 1,
            registered: ForwardRegisters | None = None, in_key: bool = False, decides: bool = False,
            tmem_columns: int | None = None, products: tuple | None = None,
            status=None, active: jax.Array | None = None, total_value_width: int | None = None):
    """The forward's launch in `spec`'s form: its rows' status `[B, 1, H, Qp]` fp32, their maxima in the
    walk's units (`algebra.walked_launches`' fold guard), and its output `[B, Qp, H, Dv]` in `out_dtype` (the
    query's by default). In `training`, at the `anchors` a peak walk found, its status and residuals
    (`_Residuals`) and no output: the rows `[B, 5, H, Qp]` fp32 (maxima, denominators, the anchor's own
    weight, the other keys' weights' sum and their shift, `algebra.split_residuals`), the anchor keys `[B, H,
    Qp]` int32 and the split sums `[B, H, Qp, Dv]` fp32, in `Split`'s layout, each block's rows one contiguous
    slab. A peak walk (`peaks`) reads the keys alone and gives each row's keys' largest logit `[B, H, Qp]`
    fp32 in the walk's units and its anchor key `[B, H, Qp]` int32 (`_peak_consumer`). With `finishes`, the
    output's launch also gives its rows' finished maxima and denominators `[B, 2, H, Qp]` fp32 (`Output`,
    `algebra.finish`). Its kernel is built once for every call of its static facts (`_launched`,
    `tuning.lowered_once`): a model's layers alike lower one. With `splits` (an inference launch's, no initial
    state), each query tile's keys are cut into that many slices (`_Program.splits`), each a program of its
    own, and every per-row output above is the slices' own, slice by slice along its query axis (`S·Qp` rows).
    With `table` (a paged call's page table and its pools' keys a page, `forward`'s), `key` and `value` are
    its pools flattened, `[KV, P·size, D]`, and a step's key tile is read where the table maps it; with
    `sources` (`forward`'s) batch row `b`'s keys and values are their row `sources[b]`. With `column_width`,
    it walks `value`'s columns `columns` to `columns + column_width` where they lie, its output that block's,
    the model's `Q K^T` its share among the `shared_by` blocks of an inference call's columns (each block's
    launch recomputes it whole). With `walks` (a masked launch's, `algebra.walked_launches`': `[B, Qp //
    block_q]` int32, nonzero at a query block holding a row it walks), a program none of whose query blocks it
    names loads and writes nothing, its outputs there unread. With `certified`, the certify form's
    (`certified_walk`): its plain walk's state after each key tile beside its outputs. With `into` (refs
    holding its outputs but its status, `_Read.into`), it writes its rows `keeping` (every row where None)
    into them in place and gives nothing: a masked rewalk's rows, every other row the plain launch's bits, no
    copy of the outputs and no select over them (`algebra.walked_launches`' `in_place`). Its kernel states its
    consumer's registers at its own tiles as its derivation counts them (`registered`'s,
    `ForwardRegisters.at`; none where None), its name and its register model one launch's facts. """
    if splits > 1 and (training or peaks or hooked.initial is not None):
        raise ValueError("a split launch walks an inference call, its initial state merged in XLA")
    # Each launch named apart, so its compile reports and profile rows say which it is; a launch over a block
    # of the value columns by the block's width, every block's one kernel (the name is a static of its
    # lowering, `_launched`: named by its first column, a width 256 compiled four, train 505's review).
    kind = "peaks" if peaks else "training" if training else "forward"
    block_width = column_width or value.shape[-1]
    value_columns = None
    if in_key:
        # Its values its keys' leading columns (`MosaicForward.in_key`): the block's columns a view of the key
        # slot's, from its first (`_Program.value_columns`), and the key itself the launch's operand in the
        # value's place, so no slice of it is a buffer of its own.
        value_columns, column_width, value = columns or 0, block_width, key
    # A scaled walk's launch (`algebra.SCALED_WALK`) named apart: a call compiles it beside its unscaled form
    # where some row can be scaled (`MosaicForward.scaled`).
    name = (f"attention_{kind}{fwd.NATURAL_NAME if spec.natural else ''}{'_scaled' if spec.headroom else ''}"
            f"{'' if columns is None else f'_columns{block_width}'}"
            f"{'_certified' if certified else ''}")
    # The hooks' functions and their arrays' shapes and dtypes static, their arrays the programs' operands.
    # A block of the values' columns its index a scalar the programs read, so every block's launch is one
    # kernel (`_key_views`): a static index compiled a kernel a block, four at width 256 (the forward's
    # resource gate's cases 50 to 150 s on a CPU).
    # A value of the keys' columns names its block statically (`_Program.value_columns`), no index read.
    if column_width is not None and value_columns is None:
        assert (columns or 0) % column_width == 0, (columns, column_width)
    block = (None if column_width is None or value_columns is not None
             else jnp.full((1,), (columns or 0) // column_width, jnp.int32))
    # An output narrowed to 16 bits settles at its overflow midpoint (`algebra.Forward.narrowed`); an fp32
    # call's parts' (`parts`) stays fp32.
    spec = dataclasses.replace(spec, narrowed=None if training or parts > 1
                               else algebra.narrowed_of(out_dtype or query.dtype), registered=True)
    query_trig = False
    if (callable(hooks.query.fn) and registered is not None and registered.prologue is not None
            and registered.prologue[4]):
        out_widths = prologue_out_widths(
            kinds_of(hooks.query.sides),
            tuple(ref.shape[-1] if ref.ndim else 0 for ref in hooked.query))
        query_trig = (tiles.block_q, query.shape[-1], out_widths) in registered.prologue[4]
    return _launched(query, key, value,
                     fwd._Read(spans, hooked, anchors, None if table is None else table[0],
                           None if walks is None else walks.blocks, sources, block, into, kept=keeping,
                           status=status, active=active),
                     hooks=jax.tree.map(lambda array: jax.ShapeDtypeStruct(array.shape, array.dtype), hooks),
                     spec=spec, tiles=tiles, family=family, training=training, interpret=interpret,
                     peaks=peaks, out_dtype=None if out_dtype is None else jnp.dtype(out_dtype),
                     counted=counted, finishes=finishes,
                     name=name if splits == 1 else f"{name}_split", splits=splits,
                     page=None if table is None else table[1],
                     column_width=column_width, shared_by=shared_by,
                     certified=certified, flags=flags,
                     walk_rows=None if walks is None else walks.granule, parts=parts,
                     registers=None if registered is None else registered.at(
                         family, tiles, peaks=peaks, columns=column_width, masked=keeping is not None),
                     value_columns=value_columns, decides=decides, tmem_columns=tmem_columns,
                     products=products, total_value_width=total_value_width, query_trig=query_trig)


def _extents(query, key, value, read: fwd._Read, *, page: int | None, column_width: int | None, parts: int
             ) -> tuple[int, ...]:
    """A forward launch's extents (`_launched`'s): its batch rows (an fp32 call's parts stacked along them,
    `MosaicForward.parts`), queries, heads and head width; its values' columns (a block's where it walks
    one in place, `_launch`'s `column_width`); its keys and key heads (a paged call's its table's slots of
    its pools `[KV, P·size, D]`)."""
    batch, queries, heads, width = query.shape
    value_width = value.shape[-1] if column_width is None else column_width
    keys_count, kv_heads = ((read.table.shape[1] * page, key.shape[0]) if read.table is not None and page
                            else (key.shape[1], key.shape[2]))
    return batch // parts, queries, heads, width, value_width, keys_count, kv_heads

def _query_barriers(barriers, index, parts: int):
    """A consumer `index`'s query load's barrier, or an fp32 call's `parts`' a barrier each
    (`MosaicForward.parts`)."""
    if parts == 1:
        return barriers.at[index]
    return tuple(barriers.at[index * parts + part] for part in range(parts))


def _query_view(family: mosaic.Family, q, row, rows, head, *, batch: int, parts: int, heads: int):
    """A consumer's query block's view (its batch `row`, `rows` and `head`), or an fp32 call's `parts`' views
    from each part's batch rows (`rings.Pieces`, `MosaicForward.parts`)."""
    width = ref_width(q, heads)
    if parts == 1:
        return q.at[head_slice(family, row, head, rows, q.dtype, width=width)]
    return rings.Pieces(q.at[head_slice(family, part * batch + row, head, rows, q.dtype, width=width)]
                        for part in range(parts))


def _parted_views(family: mosaic.Family, views: dict, named: dict, row, kv_head, *, batch: int,
                  parts: int, kv_heads: int) -> dict:
    """An fp32 call's stream views (`MosaicForward.parts`): each tile its parts' rows, a copy each from its
    part's batch rows (`rings.viewed`'s pieces of refs), at the views' own block indices."""
    return {name: (rings.Pieces(
        ref.at[head_slice(family, part * batch + row, kv_head, slice(None), ref.dtype,
                          width=ref_width(ref, kv_heads))]
        for part in range(parts)), index)
            for (name, (_, index)), ref in zip(views.items(), named.values(), strict=True)}
def _entry(program: _Program, layout: fwd._Layout, body: Callable, allocations: tuple, *refs,
           queries: int, walk_rows: int | None) -> None:
    """A forward launch's kernel entry (`_launched`'s): its `body` in its scoped allocations and rings, where
    a masked launch walks it alone (`_walked_program`: else its program loads and writes nothing; its
    `walk_rows` the walks' granule, which a masked launch states)."""
    scoped, rings, after, products = allocations

    def scoped_body():
        program.family.scoped(functools.partial(body, *refs), *scoped, streams=rings, products=products,
                              after_walks=tuple(after), over_rings=True)

    read = layout.read(refs)
    walks, active = read.walks, read.active
    if walks is None and active is None:
        scoped_body()
    elif walks is None:
        assert active is not None
        pl.when(program.family.scalar_of(active) != 0)(scoped_body)
    else:
        assert walk_rows is not None, "a masked launch states its walks' granule"

        def walked():
            pl.when(fwd._walked_program(program, walks, program.family.program_index("batch"),
                                        program.family.program_index("heads"), queries, walk_rows))(
                scoped_body)

        if active is None:
            walked()
        else:
            pl.when(program.family.scalar_of(active) != 0)(walked)


def _program_of(family: mosaic.Family, tiles: Tiles, spec: algebra.Forward, read: fwd._Read, key, steps: int,
                value_width: int, dtype, *, splits: int, peaks: bool, parts: int, training: bool,
                value_columns: int | None = None, tmem_columns: int | None = None,
                block_plan: BlockPlan | None = None, query_program: tuple | None = None) -> _Program:
    """A launch's program (`_Program`) over its `steps` stored tiles, with ring slots for the logical keys
    this walk can reach (`ring_stages`) and its keys read a step ahead where it issues its logits so
    (`logits_ahead`). Such a program's consumers take no turns on the tensor cores (FlashAttention 3's
    ping-pong, one's softmax under the other's products): on a B200's tcgen05 chunks, a simulator's model
    (row 5368) ran S ahead with turns slower than with neither, unmeasured on a GPU and on no other family.
    On an H100's wgmma, FlashAttention 3 runs both together; which of the four a Hopper walk takes is the
    native comparison's to settle (M-NA-83)."""
    stages = fwd.ring_stages(family, tiles, spec.keys)
    ahead = tiles.ahead is not False and fwd.logits_ahead(
        family, tiles, value_width, dtype, stages=stages, peaks=peaks, parts=parts,
        coded=fwd._codes_of(key, read.hooked.scales) is not None, scaled=spec.headroom, training=training,
        tmem_columns=tmem_columns)
    # A register family's PV deferred a step instead, on a walk keeping its weights whole (no drop).
    deferred = ahead and not scopes_products(family) and read.hooked.drop is None
    return _Program(family, tiles, steps, stages, spec.keys, spec.form == "causal", spec.queries, splits,
                    _per_span(spec, read.spans), parts=parts,
                    products=declared(ahead and scopes_products(family), peaks=peaks),
                    value_columns=value_columns, training=training, block_plan=block_plan,
                    query_program=query_program, deferred=deferred)




def declared(ahead: bool, *, peaks: bool = False) -> tuple[mosaic.Product, ...]:
    """A forward walk's products as data (`mosaic.Product`), which its family places: each key tile's
    logits `Q Kᵀ` from the query's stage, fresh each step and issued a step ahead where `ahead`
    (`logits_ahead`), and but on a peak walk the weighted values onto the sums, their left the weights the
    step gives (`Issuer.accumulating`)."""
    logits = mosaic.Product("keys", "logits", left="query", transposed=True, ahead=ahead)
    if peaks:
        return (logits,)
    return logits, mosaic.Product("values", "sums", accumulate=True)


def _launch_body(program: _Program, layout, spec: algebra.Forward, hooks: Hooks, *, heads: int,
                 kv_heads: int, group: int, page: int | None, batch: int, queries: int, kinds: tuple,
                 peaks: bool, training: bool, finishes: bool, certified: bool, interpret: bool,
                 value_width: int, joined: tuple = (), segmented: bool = False,
                 persistent: bool = False) -> Callable:
    """`_launched`'s kernel body: its rings opened, each consumer's walk over its query block and the
    producer's loads, the roles scheduled as its family runs them; a `persistent` launch's tiles each in
    turn on its program's roles (`_persisted`)."""
    family, tiles, parts = program.family, program.tiles, program.parts
    consumers, block_q = tiles.consumers, tiles.block_q

    def body(*refs, streams, after=None, walked=None):
        refs = layout.unpacked(program.family, *refs)
        read = refs.read

        def located_at(at: _Program, **given):
            return _program_views(at, refs, read, peaks=peaks, kv_heads=kv_heads, group=group, page=page,
                                  batch=batch, parts=parts, queries=queries, kinds=kinds, **given)

        located = functools.partial(located_at, program)
        # A deferring walk takes no turns at one barrier (a turn a step after issuing both products, a meeting
        # of the two, lost to the overlap alone on a GH200, 1.68 FA3's time against 1.31, M-NA-92); where
        # pinned it takes them in pairs (`mosaic.Turns`). Another walk's turns at the pair's first.
        turns = not program.deferred and (not program.ahead if tiles.turns is None else tiles.turns)
        paired = fwd.pairs_turns(family, tiles)
        schedule = refs.schedule.at[0] if paired else refs.schedule
        turn = functools.partial(family.turn, schedule, consumers if turns else 1)

        def placed(at: _Program = program):
            return _placed(at, functools.partial(located_at, at), read.spans, queries=queries)

        def consumer(index, at: _Program = program, walking=None, reach=None):
            if walking is not None:
                # The tile's stores before it reuse their stages (the output's through the query's own).
                plgpu.wait_smem_to_gmem(0, wait_read_only=True)
            row, head, column, views, pair_first, streamed = placed(at)
            block = fwd._Block.of(at, row, head, pair_first + index * block_q, queries)
            afresh = functools.partial(fwd._Block.afresh, at, row, head, index, queries)

            stages = (refs.q_smem.at[index], _query_barriers(refs.q_loaded, index, parts))
            # The query block's view, an fp32 call's its parts' (`_query_view`).
            q_view = _query_view(family, refs.q, row, pl.ds(block.first, block_q), head, batch=batch,
                                 parts=parts, heads=heads)
            row_smem = None if refs.row_smem is None else refs.row_smem.at[index]
            if peaks:
                fwd._peak_consumer(program, spec, index, q_view,
                               lambda: tuple(ref.at[afresh().state] for ref in refs.written), *stages,
                               row_smem, refs.stages[0].at[index] if refs.stages else None, streams, views,
                               turn, streamed, block.first, read.spans, read.hooked,
                               (row, head, lax.div(head, group)), hooks=hooks, interpret=interpret)
                return
            written = _written_refs(refs.written, read)
            # A block of the columns writes its own of the output's, the whole call's in place.
            column_offset = (pl.multiple_of(column * value_width, value_width)
                             if column is not None and read.into is not None else None)
            columns_at = None if column_offset is None else pl.ds(column_offset, value_width)
            viewed = functools.partial(fwd._written_views, family, written=written,
                                       stages=tuple(stage.at[index] for stage in refs.stages),
                                       heads=heads, training=training, finishes=finishes,
                                       columns_at=columns_at, certified=certified)
            # A certified walk's view read through the walk, formed with it; the output's and the rows' each
            # formed where it is stored (`afresh`).
            certificate = viewed(block).certify if certified else None
            out_stage = functools.partial(staged_after, after, None if after else refs.out_smem, index)
            fwd._consumer(at, spec, index, q_view,
                      lambda: viewed(afresh()), *stages, out_stage, row_smem, streams, views,
                      turn, streamed, block.first, read.spans, read.hooked,
                      (row, head, lax.div(head, group)), hooks=hooks, training=training,
                      anchors=read.anchors, interpret=interpret, certified=certificate,
                      kept=read.kept, first_at=lambda: afresh().first,
                      relay=None if refs.relay is None else refs.relay.at[index],
                      codes=None if refs.converted is None or read.hooked.scales is None else fwd._Codes.of(
                          family, tuple(tile.at[index] for tile in refs.converted), read.hooked.scales,
                          row if read.sources is None else read.sources[row], lax.div(head, group),
                              tiles.block_k, interpret), value_width=value_width, decided=refs.decided,
                      past_walks=walked, segmented=segmented, walking=walking, reach=reach,
                      column_offset=column_offset,
                      pingpong=(mosaic.Turns(family, refs.schedule, index, named=not interpret)
                                if paired and program.deferred else None))

        if persistent:
            _persisted(program, streams, located_at, consumer, heads=heads, batch=batch, queries=queries,
                       interpret=interpret)
            return
        # The rings opened once, before the roles' split (a gathered ring's barriers set once).
        streams = _opened(program, streams, located, read.spans, queries=queries)

        def producer():
            *_, views, _, own = placed()
            # Where its consumers decide a second walk, the same steps again once any takes it.
            family.stream(streams, views, *own, again=refs.decided)

        # Each role forms what it reads (`_placed`), one switch's branch (`exclusive`); a family scoping its
        # products each consumer a branch of its own, its index static, so no selector of it stays live
        # across the register move (a B200's dropping split forward's natural walk at width 128 spilled 20
        # bytes, its warpgroup selector and walk bound held across setmaxnreg; none so; row 9526).
        family.scheduled(consumers, _per_role(family, consumers, consumer), producer, exclusive=True,
                         static_consumers=scopes_products(family),
                         issuer=_issuer(program, streams, refs, placed),
                         joined=joined, bodies=_correction(program, placed, value_width, joined))
    return body


@tuning.lowered_once(("hooks", "spec", "tiles", "family", "training", "interpret", "peaks", "out_dtype",
                      "counted", "finishes", "name", "splits", "page", "column_width", "shared_by",
                      "certified", "flags", "walk_rows", "parts", "registers", "value_columns", "decides",
                      "tmem_columns", "products", "total_value_width", "query_trig"))
def _launched(query, key, value, read: fwd._Read, *, hooks: Hooks, spec: algebra.Forward, tiles: Tiles,
              family: mosaic.Family, training: bool, interpret: bool,
              peaks: bool, out_dtype, counted: bool, finishes: bool, name: str, splits: int = 1,
              page: int | None = None, column_width: int | None = None, shared_by: int = 1,
              certified: bool = False, flags: bool = False, walk_rows: int | None = None, parts: int = 1,
              registers: int | None = None, value_columns: int | None = None, decides: bool = False,
              tmem_columns: int | None = None, products: tuple | None = None,
              total_value_width: int | None = None, query_trig: bool = False):
    """`_launch`'s kernel launched on its operands and the arrays its programs read beside them (`read`, the
    hooks' among them, `_Hooked`), its static `hooks` holding their arrays' shapes and dtypes in their place
    (its functions a key's, which `tuning.holdable` reads), lowered once for every call of its static facts
    and its operands' shapes and dtypes (`tuning.lowered_once`); `name` its kernel's (`mosaic.kernel` reports
    it as the launch tracing it names it) and `registers` its consumer's, which it states with it
    (`Family.kernel`). Not the target its config is derived for: its emission reads none of it but what the
    launch's digest keys (`report._identity`'s generation and size), and a part's name and prices in its
    static facts named its kernels apart on every part of a generation (an H100's build and a GH200's run,
    row 8372)."""
    leaves, treedef = jax.tree.flatten(read)
    batch, queries, heads, width, value_width, keys_count, kv_heads = _extents(
        query, key, value, read, page=page, column_width=column_width, parts=parts)
    group, consumers = heads // kv_heads, tiles.consumers
    block_q, block_k = tiles.block_q, tiles.block_k
    # The launch's output hook traced once at the whole tile (`output_program`), which its approximate math
    # and its one plan (`forward_block_plan`, read by its epilogue, `_Program.block_plan`) both read.
    out_dtype = query.dtype if out_dtype is None else jnp.dtype(out_dtype)
    hook_width = value_width if total_value_width is None else total_value_width
    output = (hooks.output.fn, kinds_of(hooks.output.sides),
              tuple(kept_dtype(side.value.dtype) for side in hooks.output.sides))
    traced = output_program(*output, (block_q, hook_width))
    query_staged = (None if not callable(hooks.query.fn) else staged_prologue_for(
        block_q, width, jnp.dtype(query.dtype), hooks.query.fn, kinds_of(hooks.query.sides),
        tuple(jnp.dtype(ref.dtype).name for ref in read.hooked.query),
        tuple(ref.shape[-1] if ref.ndim else 0 for ref in read.hooked.query), rewrite_trig=query_trig))
    spec = dataclasses.replace(spec, approximate=approximate(
        hooks, (block_q, block_k), value_width, differentiated=False,
        query=None if query_staged is None else query_staged[0], output=traced))
    pair, steps = consumers * block_q, keys_count // block_k
    plan = forward_block_plan(hook_width, value_width if value_width < hook_width else None, out_dtype,
                              has_output_mod=hooks.output.fn is not None, training=training, output=output,
                              rows=block_q, program=traced)
    program = _program_of(family, tiles, spec, read, key, steps, value_width, query.dtype, splits=splits,
                          peaks=peaks, parts=parts, training=training, value_columns=value_columns,
                          tmem_columns=tmem_columns, block_plan=plan, query_program=query_staged)
    # The output stores through the query's stage where the two are as wide (its rows are read before the
    # store); else it takes a stage of its own beside the query's and the rings (`_forward_allocations`).
    reuse = fwd._stores_through_query(family, width, value_width, query.dtype, out_dtype)
    params = param_types(hooks.score.sides)
    kinds = tuple(kind for kind, _ in params)
    scoped, rings, after = fwd._forward_allocations(family, tiles, width, value_width, query.dtype, training,
                                         program.stages, peaks=peaks, out_dtype=out_dtype, page=page,
                                         certified=certified, codes=fwd._codes_of(key, read.hooked.scales),
                                         parts=parts, interpret=bool(interpret), params=params,
                                         in_key=value_columns is not None, decides=decides,
                                         deferred=program.deferred)
    heads_flat, heads_first = head_flat(family, out_dtype, value_width), head_first(family, out_dtype,
                                                                                    value_width)
    out_type = fwd._out_types(query, value, column_width, out_dtype, parts=parts, splits=splits,
                          peaks=peaks, training=training, finishes=finishes,
                          certified=steps if certified else 0, flags=flags,
                          in_place=read.into is not None, heads_first=heads_first, heads_flat=heads_flat)
    # The query loads' and turns' barriers last, a decided walk's verdicts and their barrier after them.
    verdicts = len(family.decided_scratch(tiles.consumers)) if decides else 0
    layout = fwd._Layout(treedef.num_leaves, treedef.unflatten, len(out_type), len(scoped) - 2 - verdicts,
                     peaks or (reuse and not training),
                     fwd.relays(family, tiles, peaks=peaks),
                     fwd._codes_of(key, read.hooked.scales) is not None, bool(after), decides)
    products = (products if products is not None else
                fwd.forward_products(family, tiles, value_width, query.dtype, peaks=peaks, parts=parts,
                                 ahead=bool(program.ahead), scaled=spec.headroom, training=training,
                                 tmem_columns=tmem_columns))
    tmem = family.product_columns(products) if scopes_products(family) else 0
    tmem_limit = (tmem_columns if tmem_columns is not None else generation.gpu_target().tmem_columns) or 0
    joined = placed_mod.correction_roles(family, consumers, tmem, tmem_limit)
    # Segment causal forwards into unmasked + masked loops whenever both segment bodies fit within the
    # family's register budget (plus loop-boundary coordinates), or unconditionally on TPU (row 11997).
    segmented = (not family.budgets_registers
                 or (registers is not None
                     and registers + 2 * family.row_registers(block_q, jnp.int32)
                     <= family.registers(consumers)))
    programs = _persistent_programs(program, read, key, kinds, layout, peaks=peaks, training=training,
                                    certified=certified, decides=decides, flags=flags, splits=splits,
                                    page=page, walk_rows=walk_rows)
    body = _launch_body(program, layout, spec, hooks, heads=heads, kv_heads=kv_heads, group=group, page=page,
                        batch=batch, queries=queries, kinds=kinds, peaks=peaks, training=training,
                        finishes=finishes, certified=certified, interpret=interpret, value_width=value_width,
                        joined=joined, segmented=segmented, persistent=programs is not None)
    entry = functools.partial(_entry, program, layout, body, (scoped, rings, after, products),
                              queries=queries, walk_rows=walk_rows)
    grid, grid_names = launch_grid(family, heads, batch, queries // pair * splits, "q_tiles",
                                   causal=spec.form == "causal" and splits == 1)
    if programs is not None:
        grid, grid_names = (min(math.prod(grid), programs),), ("tiles",)
    # Its walk's whole tiles a loop apart from its masked ones where its plain inference walk segments them
    # (the consumer's `walked`: `_Program.segmented` of a causal call's `forward_whole_run`; a peak walk's,
    # a decided one's and a certified one's walk theirs whole), stated so; a persistent launch's tiles one
    # loop of its count (`persistent.tiled`'s marker), its programs' visits stated (`stated`'s `programs`).
    cost, model = _launch_flops(spec, family, query, keys_count, value_width, tiles, peaks=peaks,
                                training=training, counted=counted, shared_by=shared_by, splits=splits,
                                segmented=(segmented and not (training or peaks or decides or certified
                                                              or programs is not None)
                                           and not program.ahead and spec.form == "causal"), parts=parts,
                                programs=grid[0] if programs is not None else None)
    reduced = reducing(family, consumers, hook_reduces(hooks) or hooks.output.fn is not None,
                       # A decided walk's second, scaled, reads its keys' magnitudes in the kernel too.
                       magnitudes=(spec.headroom or decides) and not peaks and read.hooked.magnitudes is None,
                       joined=joined)
    reduces = forward_reduces(family, reduced)
    shared = (resources.shared_bytes(family, launch_scope(family, (scoped, rings, after), reduced,
                                                          reduces=reduces, products=products,
                                                          over_rings=True))
              if family.budgets_registers else None)
    query = head_layout(family, query)
    if page is None:
        key, value = head_layout(family, key), head_layout(family, value)
    return family.kernel(entry, out_type=out_type, grid=grid, grid_names=grid_names, consumers=consumers,
                         interpret=interpret,
                         approx_math=spec.approximate, name=name, cost=cost, model_flops=model,
                         registers=registers, shared=shared, tmem=tmem, reducing_warpgroups=reduced,
                         reduces=reduces, joined=joined)(query, key, value, *leaves)

def _persistent_programs(program: _Program, read: fwd._Read, key, kinds: tuple, layout, *, peaks: bool,
                         training: bool, certified: bool, decides: bool, flags: bool, splits: int,
                         page: int | None, walk_rows: int | None) -> int | None:
    """A launch's programs where it runs a program a multiprocessor (`_persisted`): wherever its walk takes it
    (`persists`), unless its pin says not (`Tiles.persistent`); None where its grid is a program a tile."""
    tiles, family = program.tiles, program.family
    multiprocessors = generation.gpu_target().multiprocessors
    if tiles.persistent is False or multiprocessors is None:
        return None
    return multiprocessors if persists(
        program, peaks=peaks, training=training, certified=certified, decides=decides, flags=flags,
        splits=splits, page=page, into=read.into, walk_rows=walk_rows, spans=read.spans,
        coded=fwd._codes_of(key, read.hooked.scales) is not None, relayed=layout.relays,
        riding_keys=bool(riding(family, kinds, "keys")),
        turns=not program.deferred and (not program.ahead if tiles.turns is None else tiles.turns)) else None


def _per_role(family: mosaic.Family, consumers: int, consumer: Callable) -> Callable:
    """`consumer(index)` as `family`'s roles run it: each consumer built at its static role where its issuer
    scopes its product scratch, a role's own share (`Issuer.product_scratch`, tcgen05's)."""
    if not scopes_products(family):
        return consumer
    return functools.partial(mosaic.per_role, roles=consumers, run=lambda role, index: consumer(index))


def _issuer(program: _Program, streams, refs, placed: Callable) -> Callable | None:
    """The products' role where its family places them on one (`Issuer.places_on_role`): the walk's steps it
    streams (`_placed`), each product issued a step ahead of the consumer that reads it, each consumer's
    query stage its logits' left once its load is in; None where the consumers issue their own."""
    family = program.family
    if not family.places_on_role:
        return None

    def issuer():
        # Each consumer's query tile its logits' left and its own keys' reach within the program's walk.
        row, _, _, _, pair_first, own = placed()
        served = range(program.tiles.consumers)
        family.issuing(streams, program.products, *own, first=own[0],
                       lefts=tuple({"query": refs.q_smem.at[consumer]} for consumer in served),
                       ready=tuple(_query_barriers(refs.q_loaded, consumer, 1) for consumer in served),
                       # One consumer's reach the program's own walk.
                       reaches=None if len(served) == 1 else tuple(
                           program.reach(pair_first + consumer * program.tiles.block_q, refs.read.spans,
                                         row)[:2] for consumer in served))

    return issuer


def _correction(program: _Program, placed_at: Callable, value_width: int, joined: handoffs.Joined
                ) -> dict[str, Callable]:
    """The bodies of the planned `joined` correction roles (row 5368), each `Tcgen05Placed.correcting`, by
    their names (`Family.scheduled`'s, which refuses a role left without one: row 9785)."""
    family = program.family
    if not joined or not isinstance(family, placed_mod.Tcgen05Placed):
        return {}

    def body(_index):
        *_, (lo, hi) = placed_at()
        family.correcting(lo, hi, value_width)
    return {role.name: body for role, _ in joined}


def _written_refs(written: tuple, read: fwd._Read) -> tuple:
    """The refs a forward program writes its outputs into (`_Block`'s views read them by place): its
    launch's outputs, or the plain launch's held in place where it writes `into` them (its status place None,
    `_Block.status`)."""
    if read.into is not None:
        return (read.status, *read.into)
    return written


def _persisted(program: _Program, streams, located: Callable, consumer: Callable, *, heads: int, batch: int,
               queries: int, interpret: bool) -> None:
    """A persistent launch's program (`_launch_body`'s, `Tiles.persistent`): its query tiles, a causal call's
    longest first, each head of a batch row beside its siblings, walked in turn on its family's persist
    (`Family.persist`): its producer loads each tile's key tiles into the rings at a counter running across
    the tiles, so a tile's first loads go out while its consumers store the last, and each consumer walks the
    pair's key tiles (`_streamed`: its partner's past its own masked, as FlashAttention 3's two warpgroups
    share each tile's keys), its query block and its stores its own (`consumer`'s, at the tile's place,
    `_Program.place`). A dense call's alone (`persists`): each tile's key tiles from its first, no runs'
    index."""
    tiles = program.tiles
    pair = tiles.consumers * tiles.block_q
    count, width = queries // pair, heads * batch

    def place(index) -> _Program:
        (index,) = index if isinstance(index, tuple) else (index,)
        # The tile's index as its warp's lane 0 holds it (`Family.uniform`), so ptxas holds its place and
        # every address and mask bound a step forms from it in uniform registers, as a program a tile's are
        # from its grid coordinates: held lane by lane, an H100's d128 causal forward's step took 558
        # instructions a warp against the per-tile walk's 481 (IMAD 50 against 6, R2UR 36), 4-5% longer
        # (M-NA-129 at 6494d4441).
        index = program.family.uniform(index)
        rank, rest = lax.div(index, width), lax.rem(index, width)
        tile = count - 1 - rank if program.causal else rank
        return dataclasses.replace(program, place=(lax.div(rest, heads), lax.rem(rest, heads), tile))

    def reach(at: _Program, row):
        first = at.query_tile(count) * pair
        return _streamed([at.reach(first + index * tiles.block_q, None, row)[:2]
                          for index in range(tiles.consumers)])

    def schedule(index) -> persisting.Scheduled:
        (index,) = index if isinstance(index, tuple) else (index,)
        at = place(index)
        row, _, _, views = located(at)
        lo, hi = reach(at, row)
        # Its steps counted from its first key tile (`persistent.PersistentWalk`'s).
        views = indexed_views(views, lambda step: lo + step)
        return persisting.Scheduled(active=jnp.ones((), jnp.bool_), steps=hi - lo, views=views,
                                    tile=(index, lo, hi))

    def issue(wg, tile, walk, *, active):
        index, lo, hi = tile
        if active:
            consumer(wg, place(index), walk, (lo, hi))

    def finish(*_, **__):
        pass

    program.family.persist(streams, (count * width,), schedule, issue, finish, consumers=tiles.consumers,
                           axis="tiles", outputs=(), interpret=interpret)


def persists(program: _Program, *, peaks: bool, training: bool, certified: bool, decides: bool, flags: bool,
             splits: int, page: int | None, into, walk_rows: int | None, spans: _Spans | None, coded: bool,
             relayed: bool, riding_keys: bool, turns: bool) -> bool:
    """Whether a launch pinned `Tiles.persistent` runs so (`_persisted`): a ring family's plain inference walk
    (`RingFamily`, whose `persist` takes the walk's products, deferred steps and drain; mma.sync's and a TPU
    core's take none) of one slice of a dense call's query tiles, its consumers taking no turns and its key
    views its own, its tiles after the walk none of its rings' slots (`Family.stages_over_rings`: a
    persistent consumer primes its next tile's loads into slots its partner's stores still read,
    `after_walk.over_rings_scoped`)."""
    family = program.family
    if not isinstance(family, RingFamily) or family.stages_over_rings:
        return False
    return not (peaks or training or certified or decides or flags or splits > 1 or page is not None
                or into is not None or walk_rows is not None or spans is not None or coded or relayed
                or riding_keys or turns or program.parts > 1 or scopes_products(family)
                or program.value_columns is not None)


def _opened(program: _Program, streams, located: Callable, spans: _Spans | None, *, queries: int):
    """A forward program's rings opened (`Family.opened`) with the views a family whose walk loads them reads
    (`located`, `_program_views`; `indexed_views`: its pair's tiles where its walk is indexed)."""
    row, _, _, views = located()
    if spans is not None and spans.walk_count is not None:
        pair = program.tiles.consumers * program.tiles.block_q
        views = indexed_views(views, program.tile_of(program.query_tile(queries // pair) * pair, spans, row))
    return program.family.opened(streams, views)


def _placed(program: _Program, located: Callable, spans: _Spans | None, *, queries: int) -> tuple:
    """A role's place: its batch row, head, column block and key views (`located`, `_program_views`), its
    pair's first query and their streamed range, formed in the role that reads them, its grid coordinates
    read there (`Family.program_index`'s `fresh`): read before the roles' split, they were live across the
    producer's register drop (an H100's fp32 decode step's streamed range spilled 16 bytes, et-lowreg-m; a
    B200's forward at width 256, row 5466)."""
    tiles = program.tiles
    pair = tiles.consumers * tiles.block_q
    row, head, column, views = located(fresh=True)
    pair_first = program.query_tile(queries // pair, fresh=True) * pair
    streamed = _streamed([program.reach(pair_first + index * tiles.block_q, spans, row)[:2]
                          for index in range(tiles.consumers)])
    # Each step's key tiles, its own index but where the pair's walk is indexed (`_Program.tile_of`).
    views = indexed_views(views, program.tile_of(pair_first, spans, row))
    return row, head, column, views, pair_first, streamed


def _program_views(program: _Program, refs, read: fwd._Read, *, peaks: bool, kv_heads: int, group: int,
                   page: int | None, batch: int, parts: int, queries: int, kinds: tuple,
                   fresh: bool = False) -> tuple:
    """A forward program's place and the key views it streams (`_launched`'s): its batch row, the query head
    and column block of the values it walks (the block `read` names), and its key and value views
    (`_key_views`; a peak walk's keys alone, an fp32 call's its parts', `_parted_views`) beside its score
    hook's parameters' that ride them (`score_views`, of `kinds`: a tile's at the program's query tile); its
    grid coordinates read where they are used where `fresh` (`Family.program_index`)."""
    family, tiles = program.family, program.tiles
    row, head = (program.place[:2] if program.place is not None else
                 (family.program_index("batch", fresh=fresh), family.program_index("heads", fresh=fresh)))
    column = None if read.block is None else family.scalar_of(read.block)
    named = ({"keys": refs.k} if peaks or program.value_columns is not None
             else {"keys": refs.k, "values": refs.v})
    views = _key_views(family, named, row, lax.div(head, group), read.sources, read.table, page=page,
                       block_k=tiles.block_k, column_block=column, kv_heads=kv_heads)
    if parts > 1:
        views = _parted_views(family, views, named, row, lax.div(head, group), batch=batch, parts=parts,
                              kv_heads=kv_heads)
    if riding(family, kinds, "keys"):
        held = tiles.consumers * tiles.block_q
        tile = program.query_tile(queries // held, fresh=fresh)
        views = {**views, **score_views(family, read.hooked.score, kinds, "keys", row, head, tile,
                                        band=(held, tiles.block_k))}
    return row, head, column, views


def _launch_flops(spec: algebra.Forward, family: mosaic.Family, query, keys_count: int, value_width: int,
                  tiles: Tiles, *, peaks: bool, training: bool, counted: bool, shared_by: int,
                  splits: int = 1, segmented: bool = False, parts: int = 1, programs: int | None = None
                  ) -> tuple:
    """A launch's cost and the model's FLOPs it owns (`_launched`'s `cost` and `model_flops`): its walk's
    statement, its work and bytes its emission's (`stated`: each buffer its body touches once, a peak walk's
    no values, a launch whose values are its keys' columns the key buffer once, a paged launch's gather table
    and every launch's outputs), and the model's products it owns (`modelled`): the forward's two, a peak
    walk's `Q K^T`, a training walk's `P V` beside its `Q K^T` recomputed, a block of an inference call's
    columns its `P V` and its share of `Q K^T` (`shared_by`); a launch not `counted` none: a rerun (a guarded
    launch, the fold's natural walk), whose loop of at most one trip the FLOP count bounds by its trip, and a
    rare call's scaled op (`MosaicForward.scaled`), whose branch it takes where it is the larger, either
    counting work every step that runs at most rarely; its walk's segments' shares of its steps where it
    walks its whole tiles apart from its masked ones (`segmented`, `stated`). An fp32 call's walk and its
    model's products are its logical batch's, its `parts` stacked along the batch its steps' products
    (`MosaicForward.parts`): counted at the stacked batch, its every unit and its model's FLOPs were `parts`
    times its own. A persistent launch's `programs` visit its tiles in turn (`stated`'s)."""
    packed, queries, heads, width = query.shape
    batch = packed // parts
    owned_value = 0 if peaks else value_width
    owned_query = 0 if training and not peaks else width
    cost = (stated(spec, batch, heads,
                   tile_walk=TileWalk((queries, keys_count), (tiles.block_q, tiles.block_k), tiles.consumers,
                                      common=family.feeds_itself, splits=splits), segmented=segmented,
                   programs=programs)
            if counted else estimate(0))
    query_share = modelled(spec, batch, heads, spec.queries or queries, owned_query)
    value_share = modelled(spec, batch, heads, spec.queries or queries, owned_value)
    model = (0 if not counted else None if query_share is None or value_share is None
             else query_share // shared_by + value_share)
    return cost, model
