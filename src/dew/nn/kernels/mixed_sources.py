"""A depth read's departure from the stream its sources sum to, its sources scored and weighed in one pass
over them (`mixed_sources`): each source's row scored by a query against its normalized row, the scores'
shares, and the sources weighed by them, each source read once a pass on a GPU (`rows.column_walk`), where
XLA's own lowering read every source a kernel a term (a LoopRes read's 46 kernels, its traffic ten times the
sources', row 17566).

A read's `kind`:

- `anchored`: the departure `Σ_s ((ω_s + β_s) alpha_s - ω_s) v_s` from the stream that gives each source
  the weight `starts` (`ω`), `alpha = n softmax_s(score_s)` over the sources it reads, `β` its bias, a row a
  source a table row (`attention_residuals.anchored_departure`);
- `mixture`: the softmax mixture replacing that stream, `Σ_s (softmax_s(score_s) - ω_s) v_s`.

`score_s = q · v_s rms(v_s) (/ √D) + q_known · k_s`, `q` the read's query rows weighed by `at`; a source a
read does not read (`valid` zero) is no term of it, its score minus infinity. Every value in float32; the
sources' cotangents in their dtype. On a mesh, each shard reads its own whole rows (`norm_swiglu.whole_rows`),
the tables whole on each and their gradients summed over the shards. A walk whose tiles (its sources', its
tables' and its gradients') a thread's registers do not hold at once takes its sources and its table rows a
share at a time (`_tiles`)."""

import dataclasses
import functools
from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp

from dew.nn.derivatives import Realization, Statement, bind
from dew.nn.kernels import generation
from dew.nn.kernels.norm_swiglu import whole_rows
from dew.nn.kernels.templates import rows
from dew.nn.sharding import automatic_axes, explicit_spec, manual_map

KINDS = ("anchored", "mixture")
"""The reads a call takes (`mixed_sources`' `kind`)."""


@dataclasses.dataclass(frozen=True)
class _Read:
    """A read's static facts: its kind, sources, query rows, width, row weights' period (`per`: rows a weight
    row serves), epsilon, whether its scores are over the root of the width and it returns the stream its
    starts weigh."""

    kind: str
    n: int
    r: int
    width: int
    per: int
    eps: float
    scaled: bool
    stream: bool
    interpret: object = None

    @property
    def factor(self) -> float:
        return self.width ** -0.5 if self.scaled else 1.0

    @property
    def anchored(self) -> bool:
        return self.kind == "anchored"


class _Operands(NamedTuple):
    sources: tuple
    at: jax.Array
    queries: jax.Array
    starts: jax.Array
    bias: jax.Array | None
    known: jax.Array | None
    valid: jax.Array | None


def mixed_sources(values, at, queries, *, kind: str, starts, bias=None, known=None, valid=None,
                  norm_eps: float, scaled: bool, stream: bool = False, axes=None,
                  interpret=None) -> tuple[jax.Array, ...]:
    """A read's departure from its sources' stream (`KINDS`), float32 `[..., D]`, a tuple of it and, where
    `stream`, beside it the stream `Σ_s ω_s v_s` its starts weigh (the adapters' input), from the same pass.

    `values`: a tuple of `n` sources `[..., D]`. `at`: the read's row weights, `[r]` (every row's) or `[...,
    r]` over the sources' leading axes (a unit axis where a weight row serves every row along it,
    `pass_rules.over_streams`), read where a row is, never spread per row. `queries` `[r, D]`; `starts` `[n]`;
    `bias` `[r, n, D]` (`anchored`); `known` `[r, n]`, each row's identity query against each source's key,
    weighed by `at` into the scores; `valid` `[n]`, one where the read reads a source, none of whose terms it
    takes where zero. `axes`: the sources' logical axes, which place their rows on a mesh where an automatic
    axis splits them (`norm_swiglu.whole_rows`)."""
    if kind not in KINDS:
        raise ValueError(f"a read is one of {KINDS}, not {kind!r}")
    if (kind == "anchored") != (bias is not None and bias.ndim == 3):
        raise ValueError("an anchored read takes a bias a row a source `[r, n, D]`, a mixture none")
    operands = (tuple(values), jnp.asarray(at), queries, jnp.asarray(starts),
                *(None if each is None else jnp.asarray(each) for each in (bias, known, valid)))
    walked = interpret is not None or generation.backend() == "gpu"
    read = functools.partial(_mixed, kind=kind, eps=norm_eps, scaled=scaled, stream=stream,
                             interpret=interpret, walked=walked)
    return _per_shard(read, operands, axes, 1 + stream) if walked else read(*operands)


def _per_shard(read, operands, axes, outputs: int) -> tuple:
    """`read(*operands)` on each shard's whole rows where an automatic mesh axis splits them (`manual_map`):
    the sources placed as the first's rows (`norm_swiglu.whole_rows`: a split of its features moved onto
    them, or gathered), the row weights as those rows where they hold a row's own and whole along a unit
    axis, each table whole on every shard (its gradient summed over the shards, the map's transpose); its
    outputs placed back as the sources were given."""
    if not automatic_axes():
        return read(*operands)
    sources, at = operands[:2]
    given = explicit_spec(sources[0])
    first, lead, _ = whole_rows(sources[0], axes, 1)
    place = jax.sharding.PartitionSpec
    weighed = place() if at.ndim == 1 else place(*(
        entry if extent == first.shape[axis] else None
        for axis, (entry, extent) in enumerate(zip(lead, at.shape[:-1], strict=False))), None)
    rowed = place(*lead, None)
    mapped = manual_map(read, (rowed, weighed, *(place(),) * 5), (rowed,) * outputs)(
        (first, *sources[1:]), *operands[1:])
    return mapped if given is None else tuple(jax.sharding.reshard(each, given) for each in mapped)


def _mixed(values, at, queries, starts, bias, known, valid, *, kind: str, eps: float, scaled: bool,
           stream: bool, interpret, walked: bool) -> tuple:
    """The read of a shard's (or a device's) operands: its walks (`_bound`) where `walked`, else its meaning
    (`_reference`); its outputs a tuple, each `[..., D]`."""
    lead, width, n = values[0].shape[:-1], values[0].shape[-1], len(values)
    sources = tuple(value.reshape(_count(lead), width) for value in values)
    wide = jnp.promote_types(sources[0].dtype, jnp.float32)
    weights, per = _row_weights(at.astype(wide), lead, queries.shape[0])
    read = _Read(kind, n, queries.shape[0], width, per, eps, scaled, stream, interpret)
    # Every table in the sources' float32 or wider dtype (a float64 truth's own).
    operands = _Operands(sources, weights, queries.astype(wide), starts.astype(wide).reshape(1, n),
                         None if bias is None else bias.astype(wide),
                         None if known is None else known.astype(wide),
                         None if valid is None else valid.astype(wide))
    out = _bound(read)(*operands) if walked else _reference(read, *operands)
    return tuple(each.reshape(*lead, width) for each in out)


def _wide(x) -> jax.Array:
    """`x` in at least float32 (a float64 truth's own)."""
    return x.astype(jnp.promote_types(x.dtype, jnp.float32))


def _row_weights(at, lead: tuple, r: int) -> tuple[jax.Array, int]:
    """`at` as `[R_a, r]` rows, each serving `per` of the sources' rows in turn: its leading axes the
    sources' first ones and units past them (a token's, a batch row's, every row's), else spread to a row's
    own (`r` values a row: never a width's)."""
    if at.ndim == 1:
        return at.reshape(1, r), max(1, _count(lead))
    leading = at.shape[:-1]
    if len(leading) > len(lead):
        raise ValueError(f"row weights {at.shape} have more leading axes than the sources' {lead}")
    padded = (*leading, *(1,) * (len(lead) - len(leading)))
    kept = len(padded)
    while kept and padded[kept - 1] == 1:
        kept -= 1
    if all(have in (1, want) for have, want in zip(padded, lead, strict=True)) and tuple(
            padded[:kept]) == tuple(lead[:kept]):
        return at.reshape(-1, r), _count(lead[kept:])
    return jnp.broadcast_to(at.reshape(*padded, r), (*lead, r)).reshape(-1, r), 1


def _count(shape) -> int:
    total = 1
    for extent in shape:
        total *= extent
    return total


def _expanded(read: _Read, values: jax.Array) -> jax.Array:
    """A value a weight row (`[R_a, k]`) as a value a row (`[R, k]`)."""
    return jnp.repeat(values, read.per, axis=0) if read.per > 1 else values


def _shares(read: _Read, scores: jax.Array, valid: jax.Array | None) -> jax.Array:
    """Each row's shares of its sources' scores `[R, n]` (`_scores`', a source it does not read minus
    infinity): `anchored`'s `n softmax` over those it reads (its exponents over their mean, their count a
    count of the sources `valid` marks, as the scores' mask reads them: no cotangent of it), a mixture's
    softmax; a source it does not read none."""
    shares = jnp.exp(scores - jax.lax.stop_gradient(jnp.max(scores, axis=-1, keepdims=True)))
    total = jnp.sum(shares, axis=-1, keepdims=True)
    if read.anchored:
        count = read.n if valid is None else jnp.sum((valid > 0).astype(shares.dtype))
        return shares / (total / count)
    return shares / total


def _scores(read: _Read, dots, squares, weights, known, valid) -> tuple[jax.Array, jax.Array]:
    """Each row's sources' scores `[R, n]` and their inverse root means of squares, from the sources' sums: a
    source the read does not read (`valid` zero) minus infinity, so it takes no share nor any cotangent
    through one."""
    inverse = jax.lax.rsqrt(squares / read.width + read.eps)
    scores = dots * inverse * read.factor
    if known is not None:
        scores = scores + _expanded(read, weights @ known)
    if valid is not None:
        scores = jnp.where(valid[None, :] > 0, scores, -jnp.inf)
    return scores, inverse


def _reference(read: _Read, sources, weights, queries, starts, bias, known, valid):
    """The read on XLA's arithmetic, float32: a CPU's or a TPU's, and every test's measure."""
    values = [_wide(source) for source in sources]
    query = _expanded(read, weights @ queries)
    squares = jnp.stack([jnp.sum(v * v, axis=-1) for v in values], axis=-1)
    dots = jnp.stack([jnp.sum(v * query, axis=-1) for v in values], axis=-1)
    scores, _ = _scores(read, dots, squares, weights, known, valid)
    shares = _shares(read, scores, valid)
    out = jnp.zeros_like(values[0])
    for s, v in enumerate(values):
        share = shares[:, s, None]
        if read.anchored:
            share = share * (starts[0, s] + _expanded(read, weights @ bias[:, s]))
        out = out + (share - starts[0, s]) * v
    if not read.stream:
        return (out,)
    return out, _weighed(starts[0], values)


# -- the walked read: its forward and reverse, each column walks and a row's arithmetic between them --


def _weighed(weights_row, tiles) -> jax.Array:
    """A row's weights' sum of `tiles`, a tile a weight."""
    total = weights_row[0] * tiles[0]
    for weight, tile in zip(weights_row[1:], tiles[1:], strict=True):
        total = total + weight * tile
    return total


@dataclasses.dataclass(frozen=True)
class _Tile:
    """A walk's share of a read (`_tiles`): its `sources` and its table rows (`rows`), the read's terms
    linear in its tables (its query's and its bias's, and their gradients) a share of the rows each, its
    others the first share's (`first`) alone."""

    sources: range
    rows: range

    @property
    def first(self) -> bool:
        return self.rows.start == 0

    @property
    def span(self) -> slice:
        return slice(self.sources.start, self.sources.stop)

    @property
    def table(self) -> slice:
        return slice(self.rows.start, self.rows.stop)


def _tiles(read: _Read, walk_of: Callable[[_Tile], rows.ColumnWalk]) -> list[_Tile]:
    """The read's sources and table rows a share at a time, in order: the most table rows a walk of one
    source and its tables holds in a thread's registers at its narrowest tile (`rows.column_tiles`), each
    share of them past one reading its sources again, then the most sources such a walk holds beside them,
    each read once a share of the rows; sized by the walk's counts alone (`walk_of`, its tiles')."""
    budget = rows.column_tiles()

    def fits(sources: int, table: int) -> bool:
        return walk_of(_Tile(range(sources), range(table))).live <= budget

    table = next((count for count in range(read.r, 0, -1) if fits(1, count)), 1)
    size = next((count for count in range(read.n, 0, -1) if fits(count, table)), 1)
    return [_Tile(range(first, min(first + size, read.n)), range(row, min(row + table, read.r)))
            for row in range(0, read.r, table) for first in range(0, read.n, size)]


def _tables(read: _Read, queries, bias, tile: _Tile, *, query: bool = True) -> tuple:
    """A tile's tables (`_Tile`): its rows of the queries and, where it reads them (`bias`), its sources'
    bias rows, row `i * len(tile.sources) + j` its `i`th table row's of its `j`th source."""
    found = (queries[tile.table],) if query else ()
    if bias is not None:
        found += (bias[tile.table, tile.span].reshape(len(tile.rows) * len(tile.sources), read.width),)
    return found


def _beta(weights_row, bias_tiles, j: int, count: int) -> jax.Array:
    """A row's bias tile of its tile's `j`th source of `count`: its weights' sum of its table rows' tiles."""
    return _weighed(weights_row, [bias_tiles[i * count + j] for i in range(len(weights_row))])


def _summed(tiles: list[_Tile], found: list[jax.Array], counts: Callable[[_Tile], tuple], name: str
            ) -> jax.Array:
    """`[R, n]` of the sums `name` each tile gives (`found`, a tile's `[R, k * len(sources)]` in the order
    `counts(tile)` names them), its sources' each, summed over the tiles of their table rows."""
    by_source: dict[int, list[jax.Array]] = {}
    for tile, sums in zip(tiles, found, strict=True):
        named = counts(tile)
        if name not in named:
            continue
        by_source.setdefault(tile.sources.start, []).append(
            sums.reshape(sums.shape[0], len(named), -1)[:, named.index(name)])
    return jnp.concatenate([functools.reduce(jnp.add, each) for _, each in sorted(by_source.items())], axis=1)


def _sums(read: _Read, sources, rests: Callable[[_Tile], tuple], weights, queries, bias,
          counts: Callable[[_Tile], tuple], terms, name: str) -> tuple[list[_Tile], list[jax.Array]]:
    """Each tile's row sums over its sources (`rows.column_walk`'s, summed along its column tiles),
    `[R, len(counts(tile)) * len(sources)]`: `terms(tile, values, rests, weights_row, query, bias_tiles)`'s
    summands of a row's tiles, made one at a time as the walk sums each (an iterator), its sources'
    `values`, its `rests(tile)` (`[R, D]` operands)' tiles, its query of its table rows and, where it reads
    them (`bias`), its bias rows' tiles; its launches `mixed_<kind>_<name>`."""
    biased = bias is not None

    def walk_of(tile: _Tile) -> rows.ColumnWalk:
        size, table = len(tile.sources), len(tile.rows)
        return rows.ColumnWalk(rowed=(1,) * (size + len(rests(tile))), scalars=(table,),
                               tables=(table, *((table * size,) if biased else ())), outputs=(),
                               sums=len(counts(tile)) * size, accumulated=(), held=1 + biased)

    tiles, found = _tiles(read, walk_of), []
    for tile in tiles:
        def body(parts_read, scalars, table_tiles, tile=tile):
            tiles_read = [operand[0] for operand in parts_read]
            count = len(tile.sources)
            query = _weighed(scalars[0], table_tiles[0])
            return (), terms(tile, tiles_read[:count], tiles_read[count:], scalars[0], query,
                             table_tiles[1] if biased else ()), ()

        _, sums, _ = rows.column_walk((*sources[tile.span], *rests(tile)), (weights[:, tile.table],),
                                      _tables(read, queries, bias, tile), body, walk_of(tile),
                                      width=read.width, name=f"mixed_{read.kind}_{name}",
                                      interpret=read.interpret)
        assert sums is not None  # a walk of its sums
        found.append(jnp.sum(sums, axis=1))
    return tiles, found


def _walked_forward(read: _Read, sources, weights, queries, starts, bias, known, valid):
    def counts(tile: _Tile) -> tuple:
        return ("squares", "dots") if tile.first else ("dots",)

    def terms(tile, values, rests, weights_row, query, bias_tiles):
        if tile.first:
            yield from (v * v for v in values)
        yield from (v * query for v in values)

    tiles, found = _sums(read, sources, lambda tile: (), weights, queries, None, counts, terms, "sums")
    squares, dots = (_summed(tiles, found, counts, name) for name in ("squares", "dots"))
    scores, _ = _scores(read, dots, squares, weights, known, valid)
    shares = _shares(read, scores, valid)

    def outputs(tile: _Tile) -> tuple:
        return ((1, jnp.float32),) * (2 if read.stream and tile.first else 1)

    def walk_of(tile: _Tile) -> rows.ColumnWalk:
        size, table = len(tile.sources), len(tile.rows)
        return rows.ColumnWalk(rowed=(1,) * size, scalars=(table, size, size),
                               tables=(table * size,) if read.anchored else (), outputs=outputs(tile), sums=0,
                               accumulated=(), held=1 if read.anchored else 0)

    # A mixture's walk reads no table: its one share of the rows, the first.
    tiles = [tile for tile in _tiles(read, walk_of) if tile.first or read.anchored]
    mixed, streamed = [], []
    for tile in tiles:
        def body(parts_read, scalars, table_tiles, tile=tile):
            count = len(tile.sources)
            values = [operand[0] for operand in parts_read]
            weights_row, shares_row, omega = scalars
            out = 0.0
            for j, v in enumerate(values):
                # A tile's share of `(alpha (omega + beta) - omega) v`: its table rows' bias, and the rest
                # its first's.
                share = (shares_row[j] * _beta(weights_row, table_tiles[0], j, count) if read.anchored
                         else 0.0)
                if tile.first:
                    share = share + (shares_row[j] - 1.0) * omega[j] if read.anchored else (
                        shares_row[j] - omega[j])
                out = out + share * v
            if read.stream and tile.first:
                return ((out,), (_weighed(omega, values),)), (), ()
            return ((out,),), (), ()

        held = (weights[:, tile.table], shares[:, tile.span], starts[:, tile.span])
        outs, _, _ = rows.column_walk(sources[tile.span], held,
                                      _tables(read, queries, bias, tile, query=False), body, walk_of(tile),
                                      width=read.width, name=f"mixed_{read.kind}", interpret=read.interpret)
        mixed.append(outs[0])
        streamed.extend(outs[1:])
    # Each tile's output its share: the read's their sum.
    out = functools.reduce(jnp.add, mixed)
    return (out, functools.reduce(jnp.add, streamed)) if read.stream else (out,)


def _bound(read: _Read):
    """The read on a GPU: its column walks (`_walked_forward`) bound to its meaning (`_reference`, XLA's
    arithmetic of it), so its first-order reverse is the walks' (`_reverse`) and every order past it, and any
    cotangent of its row weights or valid sources (which its walks form none of), the meaning's."""
    meaning = functools.partial(_reference, read)

    def value(*operands):
        return _walked_forward(read, *operands)

    def forward(*operands):
        return _walked_forward(read, *operands), operands

    def pulled(saved, operands, cotangent, live):
        del operands
        leaves = jax.tree.leaves(saved)
        held = _leaf_places(saved)
        if any(index in live for index in (*held[1], *held[6])):
            _, pull = jax.vjp(meaning, *saved)
            found = jax.tree.leaves(pull(cotangent))
        else:
            found = jax.tree.leaves(_reverse(read, saved, cotangent))
        assert len(found) == len(leaves)  # a cotangent a leaf, in the operands' order
        return tuple(found[index] for index in live)

    return bind(Statement("test_a_bound_launch_holds_every_order", meaning=meaning),
                Realization(value, launch=True, forward=forward, pulled=pulled))


def _leaf_places(operands) -> list[tuple[int, ...]]:
    """Each operand's places among the operands' leaves (none for an absent one)."""
    places, at = [], 0
    for operand in operands:
        count = len(jax.tree.leaves(operand))
        places.append(tuple(range(at, at + count)))
        at += count
    return places


def _zeroed(cotangent, shape) -> jax.Array:
    if cotangent is None:
        return jnp.zeros(shape, jnp.float32)
    return jnp.asarray(cotangent, jnp.float32)


def _reverse(read: _Read, operands, cotangents) -> tuple:
    """Each operand's cotangent (none for an absent one, zeros for the row weights and valid sources' leaves
    no caller reaches: `_bound` takes the meaning's where it does), from the mixed (and stream) cotangents."""
    sources, weights, queries, starts, bias, known, valid = operands
    n, shape = read.n, (sources[0].shape[0], read.width)
    mixed_bar = _zeroed(cotangents[0], shape)
    stream_bar = _zeroed(cotangents[1], shape) if read.stream else None

    def counts(tile: _Tile) -> tuple:
        if not tile.first:
            return ("dots", *(("biased",) if read.anchored else ()))
        return ("squares", "dots", "against", *(("biased",) if read.anchored else ()),
                *(("streamed",) if stream_bar is not None else ()))

    def rests(tile: _Tile) -> tuple:
        # The cotangents a tile's sums read: the stream's its first's alone, the mixed one where it sums
        # against it.
        if not tile.first:
            return (mixed_bar,) if read.anchored else ()
        return (mixed_bar, *(() if stream_bar is None else (stream_bar,)))

    def terms(tile, values, rest, weights_row, query, bias_tiles):
        if tile.first:
            yield from (v * v for v in values)
        yield from (v * query for v in values)
        if tile.first:
            yield from (v * rest[0] for v in values)
        if read.anchored:
            yield from (_beta(weights_row, bias_tiles, j, len(values)) * v * rest[0]
                        for j, v in enumerate(values))
        if tile.first and stream_bar is not None:
            yield from (v * rest[1] for v in values)

    tiles, found = _sums(read, sources, rests, weights, queries, bias, counts, terms, "reverse_sums")
    squares, dots, against = (_summed(tiles, found, counts, name) for name in ("squares", "dots", "against"))
    biased = _summed(tiles, found, counts, "biased") if read.anchored else None
    streamed = _summed(tiles, found, counts, "streamed") if stream_bar is not None else 0.0
    scores, inverse = _scores(read, dots, squares, weights, known, valid)
    shares = _shares(read, scores, valid)
    if read.anchored:
        gained = starts * against + biased
        omega_bar = (shares - 1.0) * against + streamed
    else:
        gained = against
        omega_bar = -against + streamed
    mean = jnp.sum(shares * gained, axis=-1, keepdims=True) / jnp.sum(shares, axis=-1, keepdims=True)
    score_bar = shares * (gained - mean)
    if valid is not None:
        score_bar = jnp.where(valid[None, :] > 0, score_bar, 0.0)
    scaled_bar = score_bar * read.factor
    dot_bar = scaled_bar * inverse
    rooted = -scaled_bar * dots * inverse ** 3 / read.width
    known_bar = None if known is None else weights.T @ score_bar.reshape(-1, read.per, n).sum(axis=1)
    starts_bar = jnp.sum(omega_bar, axis=0).reshape(1, n)
    source_bars, queries_bar, bias_bar = _reverse_walk(read, sources, weights, queries, starts, bias,
                                                       (mixed_bar, stream_bar), shares, dot_bar, rooted)
    return (source_bars, jnp.zeros_like(weights), queries_bar, starts_bar, bias_bar, known_bar,
            None if valid is None else jnp.zeros_like(valid))


def _reverse_walk(read: _Read, sources, weights, queries, starts, bias, bars, shares, dot_bar, rooted):
    """Each source's cotangent, in its dtype, and the queries' and bias's, from the mixed and stream
    cotangents (`bars`) and a row's terms of each source: its share (`shares`), its dot's cotangent
    (`dot_bar`) and its square sum's over the root (`rooted`); a tile at a time (`_tiles`), each its sources'
    share of their cotangents (their table rows' and, the first's, the rest) and its table rows' share of
    the queries' and its sources' bias's gradients, summed over the tiles."""
    mixed_bar, stream_bar = bars

    def rests(tile: _Tile) -> tuple:
        return (mixed_bar, *((stream_bar,) if tile.first and stream_bar is not None else ()))

    def walk_of(tile: _Tile, dtypes: tuple = ()) -> rows.ColumnWalk:
        size, table = len(tile.sources), len(tile.rows)
        biased = (table * size,) if read.anchored else ()
        return rows.ColumnWalk(rowed=(1,) * (size + len(rests(tile))), scalars=(table, 3 * size, size),
                               tables=(table, *biased),
                               outputs=tuple((1, dtype) for dtype in dtypes or (jnp.float32,) * size), sums=0,
                               accumulated=(table, *biased),
                               # Its query, its queries' cotangent and, anchored, its bias tiles a source.
                               held=2 + (size + 1) * read.anchored)

    tiles = _tiles(read, walk_of)
    # A source of one tile has its cotangent whole from it, in its dtype; of several, their fp32 shares.
    shared = any(not tile.first for tile in tiles)
    found: dict[int, list] = {}
    queries_bar, bias_bars = [], {}
    for tile in tiles:
        def body(parts_read, scalars, table_tiles, tile=tile):
            count = len(tile.sources)
            values = [operand[0] for operand in parts_read[:count]]
            out_bar = parts_read[count][0]
            weights_row, per_row, omega = scalars
            query = _weighed(weights_row, table_tiles[0])
            stream_tile = parts_read[count + 1][0] if tile.first and stream_bar is not None else None
            bars, query_bar, bias_contributions = [], 0.0, []
            for j, v in enumerate(values):
                share_j, dot_j, rooted_j = per_row[j], per_row[count + j], per_row[2 * count + j]
                # The tile's share of the source's cotangent: its table rows' query's and bias's terms, and
                # the first's the rest.
                term = dot_j * query
                if read.anchored:
                    term = term + share_j * _beta(weights_row, table_tiles[1], j, count) * out_bar
                    bias_contributions.append(share_j * v * out_bar)
                if tile.first:
                    rest = ((share_j - 1.0) * omega[j] if read.anchored else share_j - omega[j]) * out_bar
                    if stream_tile is not None:
                        rest = rest + omega[j] * stream_tile
                    term = term + rest + rooted_j * v
                bars.append(term)
                query_bar = query_bar + dot_j * v

            def contributions():
                # Each made as the walk adds it to its accumulator: none held beside the others.
                yield from (weights_row[i] * query_bar for i in range(len(weights_row)))
                if read.anchored:
                    yield from (weights_row[i] * bias_contributions[j] for i in range(len(weights_row))
                                for j in range(count))

            return tuple((bar,) for bar in bars), (), contributions()

        row = jnp.concatenate([shares[:, tile.span], dot_bar[:, tile.span], rooted[:, tile.span]], axis=-1)
        held = (weights[:, tile.table], row, starts[:, tile.span])
        dtypes = tuple(jnp.float32 if shared else source.dtype for source in sources[tile.span])
        made, _, partials = rows.column_walk((*sources[tile.span], *rests(tile)), held,
                                             _tables(read, queries, bias, tile), body, walk_of(tile, dtypes),
                                             width=read.width, name=f"mixed_{read.kind}_reverse",
                                             interpret=read.interpret)
        for j, cotangent in enumerate(made):
            found.setdefault(tile.sources.start + j, []).append(cotangent)
        if tile.sources.start == 0:
            queries_bar.append((tile.rows, []))
        queries_bar[-1][1].append(jnp.sum(partials[0], axis=0))
        if read.anchored:
            summed = jnp.sum(partials[1], axis=0).reshape(len(tile.rows), len(tile.sources), read.width)
            bias_bars.setdefault(tile.rows.start, []).append(summed)
    # Each source's cotangent its tiles' sum, rounded once to its dtype; each table row's gradient its own.
    source_bars = tuple(functools.reduce(jnp.add, found[s]).astype(sources[s].dtype) for s in range(read.n))
    queries_grad = jnp.concatenate([functools.reduce(jnp.add, each) for _, each in queries_bar], axis=0)
    bias_bar = (jnp.concatenate([jnp.concatenate(each, axis=1) for _, each in sorted(bias_bars.items())],
                                axis=0) if read.anchored else None)
    return source_bars, queries_grad, bias_bar
