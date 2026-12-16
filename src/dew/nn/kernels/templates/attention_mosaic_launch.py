"""Mosaic GPU forward launch: grid/views, allocations, role scheduling, and cost statements."""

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

from dew._rime.facts import estimate
from dew.nn.kernels import generation, tuning
from dew.nn.kernels.templates import (
    attention_algebra as algebra,
    attention_mosaic_forward as fwd,
    axes,
    corrections,
    exponentials,
    handoffs,
    mosaic,
    persistent as persisting,
    placed as placed_mod,
    resources,
    rings,
)
from dew.nn.kernels.templates.attention import Hooks, kinds_of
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
    alike_places,
    approximate,
    dense_estimate,
    estimated,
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
from dew.nn.kernels.templates.attention_mosaic_trig import prologue_out_widths, prologue_rows
from dew.nn.kernels.templates.ring_family import RingFamily


def _key_views(family: mosaic.Family, named: dict, row, head, sources, table, *, page: int | None,
               block_k: int, column_block: jax.Array | None, kv_heads: int) -> dict:
    """Stream views for keys/values at `(row, head)` (dense, `sources`-indexed, or paged, optional block)."""
    if page is None:
        key_row = row if sources is None else family.entry_of(sources, row)
        views = _views_of(family, named, key_row, head, heads=kv_heads)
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
    """Paged stream views mapping key tile `j` through `table[row]` (`rings.Rows` if `block_k > page`)."""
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
    """Launch a Mosaic forward, peak, or training walk (`_launched`), naming scaled/column/split variants."""
    if splits > 1 and (training or peaks or hooked.initial is not None):
        raise ValueError("a split launch walks an inference call, its initial state merged in XLA")
    # Each launch named apart so compile reports and profiles distinguish them; a column-blocked launch is
    # named by its block width (the name is static in `_launched`), so every block shares one compiled kernel.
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
    named = Named(kind, spec.natural, spec.headroom, None if columns is None else block_width,
                  bool(certified), split=splits > 1)
    # The hooks' functions and their arrays' shapes and dtypes static, their arrays the programs' operands.
    # A column block passes its block index as a runtime scalar (`_key_views`) rather than a static offset so
    # every block compiles as one kernel instead of one per block.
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
        geometry = (prologue_rows(family, tiles.block_q), query.shape[-1], out_widths)
        query_trig = geometry in registered.prologue[4]
    return _launched(query, key, value,
                     fwd._Read(spans, hooked, anchors, None if table is None else table[0],
                           None if walks is None else walks.blocks, sources, block, into, kept=keeping,
                           status=status, active=active),
                     hooks=jax.tree.map(lambda array: jax.ShapeDtypeStruct(array.shape, array.dtype), hooks),
                     spec=spec, tiles=tiles.scheduled(), family=family,
                     training=training, interpret=interpret,
                     peaks=peaks, out_dtype=None if out_dtype is None else jnp.dtype(out_dtype),
                     counted=counted, finishes=finishes,
                     name=named.name, splits=splits,
                     page=None if table is None else table[1],
                     column_width=column_width, shared_by=shared_by,
                     certified=certified, flags=flags,
                     walk_rows=None if walks is None else walks.granule, parts=parts,
                     registers=None if registered is None else registered.at(
                         family, tiles, peaks=peaks, columns=column_width, masked=keeping is not None),
                     walk_registers=None if registered is None else registered.walk_at(
                         family, tiles, peaks=peaks, columns=column_width, masked=keeping is not None),
                     value_columns=value_columns, decides=decides, tmem_columns=tmem_columns,
                     products=products, total_value_width=total_value_width, query_trig=query_trig)


def _extents(query, key, value, read: fwd._Read, *, page: int | None, column_width: int | None, parts: int,
             query_multiple: int = 1) -> tuple[int, ...]:
    """Return `(batch, padded_queries, heads, width, value_width, keys_count, kv_heads)`."""
    batch, raw_queries, heads, width = query.shape
    queries = axes.whole(max(raw_queries, 1), query_multiple)
    value_width = value.shape[-1] if column_width is None else column_width
    keys_count, kv_heads = ((read.table.shape[1] * page, key.shape[0]) if read.table is not None and page
                            else (key.shape[1], key.shape[2]))
    return batch // parts, queries, heads, width, value_width, keys_count, kv_heads

def _query_barriers(barriers, index, parts: int):
    """Query load barrier(s) for consumer `index` (one per fp32 part when `parts > 1`)."""
    if parts == 1:
        return barriers.at[index]
    return tuple(barriers.at[index * parts + part] for part in range(parts))


def _prologue_released(program: _Program, barriers, index: int) -> Callable[[], None] | None:
    """Consumer `index`'s release of its issuer once it forms its query's prologue in place (`fwd._query_of`):
    an arrival at its `_query_ready` barrier; None where no issuer waits on it."""
    if program.query_program is None or not program.family.places_on_role:
        return None
    return functools.partial(plgpu.barrier_arrive, _query_ready(program, barriers, index))


def _query_ready(program: _Program, barriers, index: int):
    """The barrier a placed walk's issuer reads consumer `index`'s query tile past: its load's, or where its
    consumer forms the query's prologue in place (`fwd._query_of`), the one the consumer then arrives at,
    past every consumer's loads' (`fwd._forward_allocations`); None where its consumers read it themselves."""
    if not program.family.places_on_role:
        return None
    if program.query_program is None:
        return _query_barriers(barriers, index, 1)
    return barriers.at[program.tiles.consumers + index]


def _query_view(family: mosaic.Family, q, row, rows, head, *, batch: int, parts: int, heads: int,
                short_query: bool = False):
    """Query block view at `(row, rows, head)` (`rings.Pieces` if `parts > 1`; unpadded for `short_query`)."""
    if short_query:
        return q.at[row, head]
    width = ref_width(q, heads)
    if parts == 1:
        return q.at[head_slice(family, row, head, rows, q.dtype, width=width)]
    return rings.Pieces(q.at[head_slice(family, part * batch + row, head, rows, q.dtype, width=width)]
                        for part in range(parts))


def _entry(program: _Program, layout: fwd._Layout, body: Callable, allocations: tuple, *refs,
           queries: int, walk_rows: int | None) -> None:
    """Run `body` inside scoped allocations/rings, skipping inactive or unwalked masked programs."""
    scoped, rings, after, products = allocations

    def scoped_body():
        program.family.scoped(functools.partial(body, *refs), *scoped, streams=rings, products=products,
                              after_walks=tuple(after), over_rings=True)

    read = layout.read(refs)
    walks, active = read.walks, read.active
    if walks is not None:
        assert walk_rows is not None, "a masked launch states its walks' granule"

        def run():
            pl.when(fwd._walked_program(program, walks, program.family.program_index("batch"),
                                        program.family.program_index("heads"), queries, walk_rows))(
                scoped_body)
    else:
        run = scoped_body
    if active is not None:
        pl.when(program.family.scalar_of(active) != 0)(run)
    else:
        run()


@dataclasses.dataclass(frozen=True)
class Named:
    """A forward launch's kernel name (`_launch`'s) and what it states: its kind (`peaks`, `training` or
    `forward`), whether it walks the natural form or the scaled walk, its column block's width (None for the
    value's whole width), whether it is a certify form's, and whether it walks a slice of the keys (`split`,
    a split launch's). Read back from a traced kernel's name by `read`, so a price takes each launch as its
    launch named it."""

    kind: str
    natural: bool
    scaled: bool
    columns: int | None = None
    certified: bool = False
    split: bool = False

    @property
    def name(self) -> str:
        return (f"attention_{self.kind}{fwd.NATURAL_NAME if self.natural else ''}"
                f"{'_scaled' if self.scaled else ''}"
                f"{'' if self.columns is None else f'_columns{self.columns}'}"
                f"{'_certified' if self.certified else ''}{'_split' if self.split else ''}")

    @classmethod
    def read(cls, name: str) -> Named | None:
        """The launch a kernel `name` (its launch suffix stripped, `assembled.kernel_of`) names, or None for
        a kernel no forward launch names so."""
        rest = name.removeprefix("attention_")
        kind = next((kind for kind in ("peaks", "training", "forward") if rest.startswith(kind)), None)
        if rest == name or kind is None:
            return None
        rest = rest.removeprefix(kind)
        natural = rest.startswith(fwd.NATURAL_NAME)
        rest = rest.removeprefix(fwd.NATURAL_NAME)
        scaled = rest.startswith("_scaled")
        rest = rest.removeprefix("_scaled")
        columns = None
        if rest.startswith("_columns"):
            digits = rest.removeprefix("_columns").split("_", 1)[0]
            columns, rest = int(digits), rest.removeprefix(f"_columns{digits}")
        certified = rest.startswith("_certified")
        rest = rest.removeprefix("_certified")
        named = cls(kind, natural, scaled, columns, certified, split=rest == "_split")
        return named if named.name == name else None


def _program_of(family: mosaic.Family, tiles: Tiles, spec: algebra.Forward, read: fwd._Read, steps: int,
                value_width: int, dtype, *, splits: int, peaks: bool, parts: int, training: bool,
                coded: bool, value_columns: int | None = None, tmem_columns: int | None = None,
                block_plan: BlockPlan | None = None, query_program: tuple | None = None) -> _Program:
    """Build `_Program` with ring stages, ahead-logits/deferred flags, and declared products."""
    stages = fwd.ring_stages(family, tiles, spec.keys)
    ahead = tiles.ahead is not False and fwd.logits_ahead(
        family, tiles, value_width, dtype, stages=stages, peaks=peaks, parts=parts, coded=coded,
        scaled=spec.headroom, training=training, tmem_columns=tmem_columns)
    # A register family's PV deferred a step instead, on a walk keeping its weights whole (no drop).
    deferred = ahead and not scopes_products(family) and read.hooked.drop is None
    return _Program(family, tiles, steps, stages, spec.keys, spec.form == "causal", spec.queries, splits,
                    _per_span(spec, read.spans), parts=parts,
                    products=declared(ahead and scopes_products(family), peaks=peaks),
                    value_columns=value_columns, training=training, block_plan=block_plan,
                    query_program=query_program, deferred=deferred)


def declared(ahead: bool, *, peaks: bool = False) -> tuple[mosaic.Product, ...]:
    """Declared `mosaic.Product`s for a forward or peak walk."""
    logits = mosaic.Product("keys", "logits", left="query", transposed=True, ahead=ahead)
    if peaks:
        return (logits,)
    return logits, mosaic.Product("values", "sums", accumulate=True)


def _launch_body(program: _Program, layout, spec: algebra.Forward, hooks: Hooks, *, heads: int,
                 kv_heads: int, group: int, page: int | None, batch: int, queries: int, kinds: tuple,
                 peaks: bool, training: bool, finishes: bool, certified: bool, interpret: bool,
                 value_width: int, turns: bool, joined: tuple = (), segmented: bool = False,
                 persistent: bool = False, short_query: bool = False) -> Callable:
    """Build the forward kernel body scheduling consumers, producer, issuer, and correction roles."""
    family, tiles, parts = program.family, program.tiles, program.parts
    consumers, block_q = tiles.consumers, tiles.block_q

    def body(*refs, streams, after=None, walked=None):
        refs = layout.unpacked(program.family, *refs)
        read = refs.read

        def located_at(at: _Program, **given):
            return _program_views(at, refs, read, peaks=peaks, kv_heads=kv_heads, group=group, page=page,
                                  batch=batch, parts=parts, queries=queries, kinds=kinds, **given)

        located = functools.partial(located_at, program)
        # A deferring walk takes no single-barrier turns (which serialize the overlapped products); where
        # pinned it takes them in pairs (`mosaic.Turns`). Another walk's turns sit at the pair's first.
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
                                 parts=parts, heads=heads, short_query=short_query)
            row_smem = None if refs.row_smem is None else refs.row_smem.at[index]
            if peaks:
                fwd._peak_consumer(program, spec, index, q_view,
                               lambda: tuple(ref.at[afresh().state] for ref in refs.written), *stages,
                               row_smem, refs.stages[0].at[index] if refs.stages else None, streams, views,
                               turn, streamed, block.first, read.spans, read.hooked,
                               (row, head, lax.div(head, group)), hooks=hooks, interpret=interpret)
                return
            written = (read.status, *read.into) if read.into is not None else refs.written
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
                          row if read.sources is None else family.entry_of(read.sources, row),
                          lax.div(head, group), tiles.block_k, interpret), value_width=value_width,
                      decided=refs.decided,
                      past_walks=walked, segmented=segmented, walking=walking, reach=reach,
                      column_offset=column_offset,
                      pingpong=(mosaic.Turns(family, refs.schedule, index, named=not interpret)
                                if paired and program.deferred else None),
                      ready=_prologue_released(at, refs.q_loaded, index))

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

        # Each role forms what it reads (`_placed`) inside its exclusive branch; families scoping products
        # specialize each consumer at its static index so selectors and walk bounds stay off register moves.
        run_consumer = (functools.partial(mosaic.per_role, roles=consumers,
                                          run=lambda role, index: consumer(index))
                        if scopes_products(family) else consumer)
        family.scheduled(consumers, run_consumer, producer, exclusive=True,
                         static_consumers=scopes_products(family),
                         issuer=_issuer(program, streams, refs, placed),
                         joined=joined, bodies=_correction(program, placed, value_width, joined))
    return body


@tuning.lowered_once(("hooks", "spec", "tiles", "family", "training", "interpret", "peaks", "out_dtype",
                      "counted", "finishes", "name", "splits", "page", "column_width", "shared_by",
                      "certified", "flags", "walk_rows", "parts", "registers", "walk_registers",
                      "value_columns", "decides", "tmem_columns", "products", "total_value_width",
                      "query_trig"), at="tiles")
def _launched(query, key, value, read: fwd._Read, *, hooks: Hooks, spec: algebra.Forward, tiles: Tiles,
              family: mosaic.Family, training: bool, interpret: bool,
              peaks: bool, out_dtype, counted: bool, finishes: bool, name: str, splits: int = 1,
              page: int | None = None, column_width: int | None = None, shared_by: int = 1,
              certified: bool = False, flags: bool = False, walk_rows: int | None = None, parts: int = 1,
              registers: int | None = None, walk_registers: int | None = None,
              value_columns: int | None = None, decides: bool = False,
              tmem_columns: int | None = None, products: tuple | None = None,
              total_value_width: int | None = None, query_trig: bool = False):
    """Forward launch lowered once per static facts (`tuning.lowered_once`): `registers` its consumer's
    model, `walk_registers` its walk's alone (`ForwardRegisters.walk_at`)."""
    leaves, treedef = jax.tree.flatten(read)
    batch, queries, heads, width, value_width, keys_count, kv_heads = _extents(
        query, key, value, read, page=page, column_width=column_width, parts=parts,
        query_multiple=tiles.query_multiple)
    short_query = query.shape[1] < tiles.block_q
    group, consumers = heads // kv_heads, tiles.consumers
    block_q, block_k = tiles.block_q, tiles.block_k
    out_dtype = query.dtype if out_dtype is None else jnp.dtype(out_dtype)
    hook_width = value_width if total_value_width is None else total_value_width
    plan = forward_block_plan((block_q, hook_width), value_width, out_dtype, fwd._output_spec(hooks),
                              training=training)
    query_staged = (None if not callable(hooks.query.fn) else staged_prologue_for(
        prologue_rows(family, block_q), width, jnp.dtype(query.dtype), hooks.query.fn,
        kinds_of(hooks.query.sides),
        tuple(jnp.dtype(ref.dtype).name for ref in read.hooked.query),
        tuple(ref.shape[-1] if ref.ndim else 0 for ref in read.hooked.query), rewrite_trig=query_trig))
    spec = dataclasses.replace(spec, approximate=approximate(
        hooks, (block_q, block_k), value_width, differentiated=False,
        query=None if query_staged is None else query_staged[0], output=plan.program))
    pair, steps = consumers * block_q, keys_count // block_k
    codes = fwd._codes_of(key, read.hooked.scales)
    program = _program_of(family, tiles, spec, read, steps, value_width, query.dtype, splits=splits,
                          peaks=peaks, parts=parts, training=training, coded=codes is not None,
                          value_columns=value_columns, tmem_columns=tmem_columns, block_plan=plan,
                          query_program=query_staged)
    # The output stores through the query's stage where the two are as wide (its rows are read before the
    # store); else it takes a stage of its own beside the query's and the rings (`_forward_allocations`).
    reuse = fwd._stores_through_query(family, width, value_width, query.dtype, out_dtype)
    params = param_types(hooks.score.sides)
    kinds = tuple(kind for kind, _ in params)
    scoped, rings, after = fwd._forward_allocations(family, tiles, width, value_width, query.dtype, training,
                                         program.stages, peaks=peaks, out_dtype=out_dtype, page=page,
                                         certified=certified, codes=codes, parts=parts,
                                         interpret=bool(interpret), params=params,
                                         in_key=value_columns is not None, decides=decides,
                                         deferred=program.deferred, short_query=short_query,
                                         prologue=query_staged is not None)
    heads_flat = head_flat(family, out_dtype, value_width)
    heads_first = head_first(family, out_dtype, value_width)
    query_in = jnp.swapaxes(query, 1, 2) if short_query else head_layout(family, query)
    out_type = fwd._out_types(query_in if short_query else query, value, column_width, out_dtype,
                              parts=parts, splits=splits, peaks=peaks, training=training,
                              finishes=finishes, certified=steps if certified else 0, flags=flags,
                              in_place=read.into is not None, heads_first=heads_first,
                              heads_flat=heads_flat, queries_padded=queries, query_heads_first=short_query,
                              value_rows=(tiles.split_value_rows(family, spec, spec.queries)
                                          if splits > 1 and queries == block_q else None))
    # The query loads' and turns' barriers last, a decided walk's verdicts and their barrier after them.
    verdicts = len(family.decided_scratch(tiles.consumers)) if decides else 0
    layout = fwd._Layout(treedef.num_leaves, treedef.unflatten, len(out_type), len(scoped) - 2 - verdicts,
                     peaks or (reuse and not training), fwd.relays(family, tiles, peaks=peaks),
                     codes is not None, bool(after), decides)
    products = (products if products is not None else
                fwd.forward_products(family, tiles, value_width, query.dtype, peaks=peaks, parts=parts,
                                 ahead=bool(program.ahead), scaled=spec.headroom, training=training,
                                 tmem_columns=tmem_columns))
    tmem = family.product_columns(products) if scopes_products(family) else 0
    tmem_limit = (tmem_columns if tmem_columns is not None else generation.gpu_target().tmem_columns) or 0
    joined = corrections.joined(family, consumers, tmem, tmem_limit)
    # Segment causal forwards where the walk's loop bounds fit its registers beside its own state, a query
    # prologue's before it apart (skip multi-consumer collective walks_scoped).
    segmented = (not (consumers > 1 and family.walks_scoped)
                 and (not family.budgets_registers or (walk_registers is not None and walk_registers
                      + 2 * family.row_registers(block_q, jnp.int32) <= family.registers(consumers))))
    turns = (family.takes_pingpong and not program.deferred
             and (not program.ahead if tiles.turns is None else tiles.turns))
    programs = _persistent_programs(program, read, kinds, layout, peaks=peaks, training=training,
                                    certified=certified, decides=decides, flags=flags, splits=splits,
                                    page=page, walk_rows=walk_rows, coded=codes is not None, turns=turns)
    body = _launch_body(program, layout, spec, hooks, heads=heads, kv_heads=kv_heads, group=group, page=page,
                        batch=batch, queries=queries, kinds=kinds, peaks=peaks, training=training,
                        finishes=finishes, certified=certified, interpret=interpret, value_width=value_width,
                        turns=turns, joined=joined, segmented=segmented, persistent=programs is not None,
                        short_query=short_query)
    entry = functools.partial(_entry, program, layout, body, (scoped, rings, after, products),
                              queries=queries, walk_rows=walk_rows)
    grid, grid_names = launch_grid(family, heads, batch, queries // pair * splits, "q_tiles",
                                   causal=spec.form == "causal" and splits == 1)
    if programs is not None:
        grid, grid_names = (min(math.prod(grid), programs),), ("tiles",)
    # Whole tiles segment apart from masked ones on plain causal inference; persistent launches state visits.
    alike = alike_places(family, consumers, asymmetric=decides or bool(joined),
                         turning=turns or (fwd.pairs_turns(family, tiles) and program.deferred))
    cost, model, unsized = _launch_flops(
        spec, family, query, keys_count, value_width, tiles, peaks=peaks, training=training, counted=counted,
        shared_by=shared_by, splits=splits, moved=((query_in, key, value, *leaves), out_type),
        segmented=(segmented and not (training or peaks or decides or certified or programs is not None)
                   and not program.ahead and spec.form == "causal"), parts=parts,
        programs=grid[0] if programs is not None else None, queries=queries, alike=alike)
    reduced = reducing(family, consumers, hook_reduces(hooks) or hooks.output.fn is not None,
                       magnitudes=(spec.headroom or decides) and not peaks and read.hooked.magnitudes is None,
                       joined=joined)
    reduces = forward_reduces(family, reduced)
    shared = (resources.shared_bytes(family, launch_scope(family, (scoped, rings, after), reduced,
                                                          reduces=reduces, products=products,
                                                          over_rings=True))
              if family.budgets_registers else None)
    if page is None:
        key, value = head_layout(family, key), head_layout(family, value)
    launch = family.kernel(entry, out_type=out_type, grid=grid, grid_names=grid_names, consumers=consumers,
                           interpret=interpret, approx_math=spec.approximate, name=name, cost=cost,
                           model_flops=model, registers=resources.Counted(registers), shared=shared,
                           tmem=tmem, reducing_warpgroups=reduced, reduces=reduces, joined=joined,
                           emulated=emulated_unit(spec, family, query.dtype, parts, alike))
    return (estimated(launch) if unsized else launch)(query_in, key, value, *leaves)


EMULATED_UNIT = 16
"""The columns of a step's logits whose exponentials move onto the fp32 lanes together: a whole column group
of every family's accumulator layout."""


def emulated_unit(spec: algebra.Forward, family: mosaic.Family, dtype, parts: int,
                  alike: tuple[tuple[int, ...], ...] | None) -> exponentials.Emulation | None:
    """How a launch's exponentials split between the special-function units and the fp32 lanes
    (`exponentials.split_launch`, FlashAttention 4's mix), at `EMULATED_UNIT` columns, as many groups as its
    own step derives with its warpgroups' classes `alike` (`alike_places`, its cost's or not): a fast form's
    base-2 walk over 16-bit operands alone, whose weights its products read in 16 bits, on a family whose
    sums stay in tensor memory (`scopes_products`, tcgen05's); an accurate form, fp32 operands and their
    parts, and a family carrying its sums in registers keep the special-function units' exponential (None):
    an H100's width-256 training walk on three consumers asked ptxas 158 of its 128 registers once its lanes
    took the emulation's polynomial (C7602)."""
    held = (spec.approximate and spec.base2 and parts == 1 and jnp.dtype(dtype).itemsize == 2
            and scopes_products(family))
    return exponentials.Emulation(EMULATED_UNIT, alike) if held else None


def _persistent_programs(program: _Program, read: fwd._Read, kinds: tuple, layout, *, peaks: bool,
                         training: bool, certified: bool, decides: bool, flags: bool, splits: int,
                         page: int | None, walk_rows: int | None, coded: bool, turns: bool) -> int | None:
    """Persistent program count (SM count) when `persists` holds and `Tiles.persistent` is not False."""
    tiles, family = program.tiles, program.family
    multiprocessors = generation.gpu_target().multiprocessors
    if tiles.persistent is False or multiprocessors is None:
        return None
    return multiprocessors if persists(
        program, peaks=peaks, training=training, certified=certified, decides=decides, flags=flags,
        splits=splits, page=page, into=read.into, walk_rows=walk_rows, spans=read.spans, coded=coded,
        relayed=layout.relays, riding_keys=bool(riding(family, kinds, "keys")), turns=turns) else None


def _issuer(program: _Program, streams, refs, placed: Callable) -> Callable | None:
    """Product-issuer role body for `places_on_role` families, or None."""
    family = program.family
    if not family.places_on_role:
        return None

    def issuer():
        # Each consumer's query tile its logits' left and its own keys' reach within the program's walk.
        row, _, _, _, pair_first, own = placed()
        served = range(program.tiles.consumers)
        family.issuing(streams, program.products, *own, first=own[0],
                       lefts=tuple({"query": refs.q_smem.at[consumer]} for consumer in served),
                       ready=tuple(_query_ready(program, refs.q_loaded, consumer) for consumer in served),
                       # One consumer's reach the program's own walk.
                       reaches=None if len(served) == 1 else tuple(
                           program.reach(pair_first + consumer * program.tiles.block_q, refs.read.spans,
                                         row)[:2] for consumer in served))

    return issuer


def _correction(program: _Program, placed_at: Callable, value_width: int, joined: handoffs.Joined
                ) -> dict[str, Callable]:
    """Bodies for `joined` `Tcgen05Placed` correction roles."""
    family = program.family
    if not joined or not isinstance(family, placed_mod.Tcgen05Placed):
        return {}

    def body(_index):
        *_, (lo, hi) = placed_at()
        family.correcting(lo, hi, value_width)
    return {role.name: body for role, _ in joined}


def _persisted(program: _Program, streams, located: Callable, consumer: Callable, *, heads: int, batch: int,
               queries: int, interpret: bool) -> None:
    """Persistent-tile forward schedule over `Family.persist`, a causal walk's longest tiles first
    (`persistent.heaviest_first`)."""
    tiles = program.tiles
    pair = tiles.consumers * tiles.block_q
    count, width = queries // pair, heads * batch

    def place(index) -> _Program:
        # Hold the tile's coordinates as warp-uniform scalars (`Family.uniform`) so ptxas keeps them, the
        # addresses and mask bounds in uniform registers instead of per-lane registers.
        tile, rest = (program.family.uniform(each) for each in index)
        return dataclasses.replace(program, place=(lax.div(rest, heads), lax.rem(rest, heads), tile))

    def reach(at: _Program, row):
        first = at.query_tile(count) * pair
        return _streamed([at.reach(first + index * tiles.block_q, None, row)[:2]
                          for index in range(tiles.consumers)])

    def schedule(index) -> persisting.Scheduled:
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

    grid = (count, width)
    ordered = persisting.heaviest_first(schedule, grid, 0) if program.causal else schedule
    program.family.persist(streams, grid, ordered, issue, finish, consumers=tiles.consumers, axis="tiles",
                           outputs=(), interpret=interpret)


def persists(program: _Program, *, peaks: bool, training: bool, certified: bool, decides: bool, flags: bool,
             splits: int, page: int | None, into, walk_rows: int | None, spans: _Spans | None, coded: bool,
             relayed: bool, riding_keys: bool, turns: bool) -> bool:
    """Whether a plain dense inference `RingFamily` launch can run persistently (`_persisted`)."""
    family = program.family
    if not isinstance(family, RingFamily) or family.stages_over_rings:
        return False
    return not (peaks or training or certified or decides or flags or splits > 1 or page is not None
                or into is not None or walk_rows is not None or spans is not None or coded or relayed
                or riding_keys or turns or program.parts > 1 or scopes_products(family)
                or program.value_columns is not None)


def _opened(program: _Program, streams, located: Callable, spans: _Spans | None, *, queries: int):
    """Open forward rings on `located` views (wrapping indexed walks via `indexed_views`)."""
    row, _, _, views = located()
    if spans is not None and spans.walk_count is not None:
        pair = program.tiles.consumers * program.tiles.block_q
        views = indexed_views(views, program.tile_of(program.query_tile(queries // pair) * pair, spans, row))
    return program.family.opened(streams, views)


def _placed(program: _Program, located: Callable, spans: _Spans | None, *, queries: int) -> tuple:
    """Role-local coordinates and views formed with `fresh=True` so coordinates do not stay live across the
    producer's register drop."""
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
    """Return `(row, head, column, views)` for keys/values and key-riding score parameters."""
    family, tiles = program.family, program.tiles
    row, head = (program.place[:2] if program.place is not None else
                 (family.program_index("batch", fresh=fresh), family.program_index("heads", fresh=fresh)))
    column = None if read.block is None else family.scalar_of(read.block)
    named = ({"keys": refs.k} if peaks or program.value_columns is not None
             else {"keys": refs.k, "values": refs.v})
    kv_head = lax.div(head, group)
    views = _key_views(family, named, row, kv_head, read.sources, read.table, page=page,
                       block_k=tiles.block_k, column_block=column, kv_heads=kv_heads)
    if parts > 1:
        views = {name: (rings.Pieces(
            ref.at[head_slice(family, part * batch + row, kv_head, slice(None), ref.dtype,
                              width=ref_width(ref, kv_heads))]
            for part in range(parts)), index)
            for (name, (_, index)), ref in zip(views.items(), named.values(), strict=True)}
    if riding(family, kinds, "keys"):
        held = tiles.consumers * tiles.block_q
        tile = program.query_tile(queries // held, fresh=fresh)
        views = {**views, **score_views(family, read.hooked.score, kinds, "keys", row, head, tile,
                                        band=(held, tiles.block_k))}
    return row, head, column, views


def _launch_flops(spec: algebra.Forward, family: mosaic.Family, query, keys_count: int, value_width: int,
                  tiles: Tiles, *, peaks: bool, training: bool, counted: bool, shared_by: int,
                  splits: int = 1, segmented: bool = False, parts: int = 1, programs: int | None = None,
                  queries: int | None = None, alike: tuple[tuple[int, ...], ...] | None = None,
                  moved: tuple = ((), ())) -> tuple:
    """Forward launch cost statement (`stated`; a spans call's dense estimate, `dense_estimate`, of the
    operands and outputs it `moved`, its count unsized), owned model FLOPs (`modelled`) and whether its
    count is unsized."""
    packed, raw_queries, heads, width = query.shape
    queries = raw_queries if queries is None else queries
    batch = packed // parts
    owned_value = 0 if peaks else value_width
    owned_query = 0 if training and not peaks else width
    tile_walk = TileWalk((queries, keys_count), (tiles.block_q, tiles.block_k), tiles.consumers,
                         common=family.feeds_itself, splits=splits)
    cost = (stated(spec, batch, heads, tile_walk=tile_walk, segmented=segmented, programs=programs,
                   alike=alike, on_role=family.places_on_role) if counted else estimate(0))
    unsized = cost is None
    if unsized:
        cost = dense_estimate(batch, heads, tile_walk, width + (0 if peaks else value_width), *moved)
    query_share = modelled(spec, batch, heads, spec.queries or queries, owned_query)
    value_share = modelled(spec, batch, heads, spec.queries or queries, owned_value)
    model = (0 if not counted else None if query_share is None or value_share is None
             else query_share // shared_by + value_share)
    return cost, model, unsized
