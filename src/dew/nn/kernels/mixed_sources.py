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
sources' cotangents in their dtype. A read's last source may be a `Partial` (a stream less the one its
sub-block opened at), formed a tile at a time where its walks read it, and the read may hand on that stream
shifted by the departure (`shifted`), rounded once to its dtype. On a mesh, each shard reads its own whole
rows (`norm_swiglu.whole_rows`), the tables whole on each and their gradients summed over the shards. A walk
whose tiles (its sources', its tables' and its gradients') a thread's registers do not hold at once takes its
sources and its table rows a share at a time (`_tiles`). Wherever its walks do not run (`walks`: a CPU's, a
TPU's, a float64 read's) the read is XLA's arithmetic of it, its meaning (`_reference`)."""

import dataclasses
import functools
from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp

from dew.nn.derivatives import Realization, Statement, bind
from dew.nn.kernels import generation
from dew.nn.kernels.norm_swiglu import DTYPES, whole_rows
from dew.nn.kernels.templates import rows
from dew.nn.precision import rms_statistics
from dew.nn.sharding import automatic_axes, explicit_spec, manual_map

KINDS = ("anchored", "mixture")
"""The reads a call takes (`mixed_sources`' `kind`)."""


_FLOAT32 = jnp.dtype(jnp.float32)


class Partial(NamedTuple):
    """A read's source formed where its walks read it, `state - anchor` (a stream less the one its sub-block
    opened at, `attention_residuals.PeriodReads`), in float32 a tile at a time: never a whole array."""

    state: jax.Array
    anchor: jax.Array


def _leaves(source) -> tuple:
    """A source's rowed operands: itself, or a `Partial`'s state and anchor."""
    return tuple(source) if isinstance(source, Partial) else (source,)


def _rowed(sources) -> tuple:
    return tuple(leaf for source in sources for leaf in _leaves(source))


def _taken(sources, parts_read) -> tuple[list, tuple, jax.Array | None]:
    """A row's tiles of `sources` from a walk's reads (`_rowed`'s order), the reads past them, and a
    `Partial`'s state tile where it is among them (None where not)."""
    values, at, state = [], 0, None
    for source in sources:
        if isinstance(source, Partial):
            state = parts_read[at][0]
            # The difference rounded to the stream's dtype, as a stream's offset is wherever it is formed
            # (a watched read's `stream - opened`): one precision whichever path reads it.
            values.append((state - parts_read[at + 1][0]).astype(source.state.dtype).astype(jnp.float32))
            at += 2
        else:
            values.append(parts_read[at][0])
            at += 1
    return values, parts_read[at:], state


def _whole(source) -> jax.Array:
    """A source whole, in at least float32: a `Partial`'s difference in its stream's dtype, as its walks form
    it."""
    if isinstance(source, Partial):
        return _wide(source.state - source.anchor)
    return _wide(source)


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
    shifted: bool = False
    """Whether the read hands on its last source's (a `Partial`'s) state shifted by the departure."""
    dtype: jnp.dtype = _FLOAT32
    """Its outputs' dtype: the partial source's state's where it hands on the shifted stream (the stream's
    own, rounded once), else float32 (a departure and the adapters' stream, as every read's)."""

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
                  norm_eps: float, scaled: bool, stream: bool = False, shifted: bool = False, axes=None,
                  interpret=None) -> tuple[jax.Array, ...]:
    """A read's departure from its sources' stream (`KINDS`), float32 `[..., D]`, a tuple of it and, where
    `stream`, beside it the stream `Σ_s ω_s v_s` its starts weigh (the adapters' input), from the same pass.

    `values`: a tuple of `n` sources `[..., D]`. `at`: the read's row weights, `[r]` (every row's) or `[...,
    r]` over the sources' leading axes (a unit axis where a weight row serves every row along it,
    `pass_rules.over_streams`), read where a row is, never spread per row. `queries` `[r, D]`; `starts` `[n]`;
    `bias` `[r, n, D]` (`anchored`); `known` `[r, n]`, each row's identity query against each source's key,
    weighed by `at` into the scores; `valid` `[n]`, one where the read reads a source, none of whose terms it
    takes where zero. `axes`: the sources' logical axes, which place their rows on a mesh where an automatic
    axis splits them (`norm_swiglu.whole_rows`). The last of `values` may be a `Partial`, formed where the
    walks read it; with it, `shifted` hands on its state plus the departure (in place of the departure), and
    its shifted stream in its state's dtype, rounded once; its departure and stream in float32, as any
    read's."""
    if kind not in KINDS:
        raise ValueError(f"a read is one of {KINDS}, not {kind!r}")
    if (kind == "anchored") != (bias is not None and bias.ndim == 3):
        raise ValueError("an anchored read takes a bias a row a source `[r, n, D]`, a mixture none")
    values = tuple(values)
    if shifted and not isinstance(values[-1], Partial):
        raise ValueError("a read hands on a shifted stream of its partial source alone: its last source is "
                         "a Partial")
    operands = (values, jnp.asarray(at), queries, jnp.asarray(starts),
                *(None if each is None else jnp.asarray(each) for each in (bias, known, valid)))
    walked = walks(values, interpret)
    read = functools.partial(_mixed, kind=kind, eps=norm_eps, scaled=scaled, stream=stream, shifted=shifted,
                             interpret=interpret, walked=walked)
    return rows_per_shard(read, operands, axes, (True,) * (1 + stream)) if walked else read(*operands)


def adapter_inputs(values, at, queries, *, starts, bias=None, known=None, valid=None, norm_eps: float,
                   scaled: bool, dtype, axes=None, interpret=None) -> tuple[jax.Array, jax.Array]:
    """An adapted read's operands of its adapters' products (row 17674: the departure's terms formed in their
    second product's epilogue): each row's shares of its sources, `[..., n]` fp32 (`mixed_sources`' own:
    `_source_shares`, an anchored read's `n softmax`), and the stream its starts weigh, `Σ_s ω_s v_s` in
    fp32, RMS-normalized (`norms.residual_rmsnorm`'s arithmetic, `norm_eps`) and rounded once to `dtype`
    (the first product's compute dtype), `[..., D]`: its read's operands as `mixed_sources`' (its sources
    formed, none a `Partial`). One pass over the sources on a GPU (`rows.row_walk`) where a warpgroup
    walks their rows whole, else XLA's arithmetic, which its reverse is (`_adapted`)."""
    kind = "mixture" if bias is None else "anchored"
    operands = (tuple(values), jnp.asarray(at), queries, jnp.asarray(starts),
                *(None if each is None else jnp.asarray(each) for each in (bias, known, valid)))
    walked = walks(values, interpret)
    read = functools.partial(_adapted, kind=kind, eps=norm_eps, scaled=scaled, dtype=jnp.dtype(dtype),
                             interpret=interpret, walked=walked)
    # Its shares a value a row a source, its normalized stream a row's features.
    shares, normed = rows_per_shard(read, operands, axes, (False, True)) if walked else read(*operands)
    return shares, normed


def _adapted(values, at, queries, starts, bias, known, valid, *, kind: str, eps: float, scaled: bool, dtype,
             interpret, walked: bool) -> tuple[jax.Array, jax.Array]:
    """`adapter_inputs` of a shard's operands: its row walk (`_adapted_walk`, bound to its meaning, its
    reverse the meaning's) where `walked` and a warpgroup walks its rows, else its meaning."""
    read, operands, lead = _prepared(values, at, queries, starts, bias, known, valid, kind=kind, eps=eps,
                                     scaled=scaled, stream=False, shifted=False, interpret=interpret)
    meaning = functools.partial(_adapted_reference, read, dtype)
    walk = _adapted_walk_of(read, dtype, len(_rowed(operands.sources)), 1 + (known is not None) + (
        valid is not None))
    if walked and rows.row_walked(read.width, walk) is not None:
        value = functools.partial(_adapted_walk, read, walk)
        shares, normed = bind(Statement("test_a_bound_launch_holds_every_order", meaning=meaning),
                              Realization(value, launch=True))(*operands)
    else:
        shares, normed = meaning(*operands)
    return shares.reshape(*lead, read.n), normed.reshape(*lead, read.width)


def _adapted_reference(read: "_Read", dtype, sources, weights, queries, starts, bias, known, valid) -> tuple:
    """`adapter_inputs`' arithmetic on XLA, float32 to its rounding: each row's shares (`_read_shares`) and
    its normalized stream (`norms.residual_rmsnorm`'s: its mean square at the width's reciprocal, its
    inverse root multiplying the stream) in `dtype`."""
    values = [_whole(source) for source in sources]
    query = _expanded(read, weights @ queries)
    squares = jnp.stack([jnp.sum(v * v, axis=-1) for v in values], axis=-1)
    dots = jnp.stack([jnp.sum(v * query, axis=-1) for v in values], axis=-1)
    _, shares = _read_shares(read, dots, squares, weights, known, valid)
    stream = _weighed(starts[0], values)
    return shares, (stream * rms_statistics(stream, read.eps)[1]).astype(dtype)


def _adapted_walk_of(read: "_Read", dtype, leaves: int, held: int) -> rows.ColumnWalk:
    """`_adapted_walk`'s walk: its sources' `leaves` and its query rows a row's tiles, its `held` scalars
    (starts, known terms, valid marks) `n` a row each, its normalized stream its one output, its sums each
    source's square and query dot and its stream's square, its stream's tile its own."""
    return rows.ColumnWalk(rowed=(*(1,) * leaves, 1), scalars=(read.n,) * held, tables=(),
                           outputs=((1, dtype),), sums=2 * read.n + 1, accumulated=(), held=1)


def _adapted_walk(read: "_Read", walk: rows.ColumnWalk, sources, weights, queries, starts, bias, known,
                  valid) -> tuple[jax.Array, jax.Array]:
    """`adapter_inputs` in one launch where a warpgroup walks its rows whole (`rows.row_walk`, as
    `_adapted_walk_of` states it): a row's tiles read once for its sources' squares and query dots and its
    stream's square, summed together; its shares (`_row_shares`) and its stream's inverse root a row's
    scalars, its shares noted at its row; its normalized stream from its tiles read again, rounded once."""
    del bias  # an anchored read's shares read no bias: its departure's term, the adapters' epilogue's
    n, leaves = read.n, _rowed(sources)
    held = (starts, *((weights @ known,) if known is not None else ()),
            *((valid.reshape(1, n),) if valid is not None else ()))

    def summed(parts_read, scalars):
        values, rest, _ = _taken(sources, parts_read)
        query = rest[0][0]
        yield from (v * v for v in values)
        yield from (v * query for v in values)
        stream = _weighed(scalars[0], values)
        yield stream * stream

    def per_row(totals, scalars):
        # Its shares (`_row_shares`) and its stream's inverse root (`rms_statistics`').
        _, shares = _row_shares(read, totals, scalars, known is not None, valid is not None)
        return shares, jax.lax.rsqrt(totals[2 * n] * (1.0 / read.width) + read.eps)

    def finished(row, parts_read, scalars):
        values, _, _ = _taken(sources, parts_read)
        return (((_weighed(scalars[0], values) * row[1]).astype(walk.outputs[0][1]),),), ()

    walked = rows.row_walk((*leaves, weights @ queries), held, summed, finished, walk, width=read.width,
                           name=f"mixed_{read.kind}_adapted", interpret=read.interpret, per_row=per_row,
                           noting=(n, lambda row, scalars: row[0]))
    assert walked.noted is not None  # a walk noting its shares
    return walked.noted, walked.outputs[0]


def walks(values, interpret=None) -> bool:
    """Whether a read of `values` takes its walks: on a GPU (or interpreted, `interpret`), its sources each of
    a dtype the walks compute (`norm_swiglu.DTYPES`: each load widened to float32, each store rounded). Any
    other read is its meaning (`_reference`): a CPU's or a TPU's, and a float64 read's at its own width, which
    the walks' float32 loads would round (row 17743)."""
    placed = interpret is not None or generation.backend() == "gpu"
    return placed and all(jnp.dtype(leaf.dtype) in DTYPES for leaf in _rowed(values))


def rows_per_shard(read, operands, axes, featured: tuple[bool, ...], rowed: int = 0) -> tuple:
    """`read(*operands)` on each shard's whole rows where an automatic mesh axis splits them (`manual_map`):
    `operands` the sources, their row weights, then `rowed` operands of the sources' rows (a stream a read
    shifts, `attention_residuals._adapted_shift`'s), then the tables. The sources and the rowed operands
    placed as the first's rows (`norm_swiglu.whole_rows`: a split of its features moved onto them, or
    gathered), the row weights as those rows where they hold a row's own and whole along a unit axis, each
    table whole on every shard (its gradient summed over the shards, the map's transpose). Its outputs placed
    back by the role `featured` states each: a row's features (`[..., D]`) as the sources were given, else a
    value a row a source (`[..., n]`, an adapted read's shares) as their rows are, its sources whole; never
    by an extent, which `n == D` would confuse: the one placement every read of a stream's rows takes."""
    if not automatic_axes():
        return read(*operands)
    sources, at = operands[:2]
    leaf = _leaves(sources[0])[0]
    given = explicit_spec(leaf)
    placed, lead, _ = whole_rows(leaf, axes, 1)
    first = Partial(placed, sources[0].anchor) if isinstance(sources[0], Partial) else placed
    place = jax.sharding.PartitionSpec
    weighed = place() if at.ndim == 1 else place(*(
        entry if extent == placed.shape[axis] else None
        for axis, (entry, extent) in enumerate(zip(lead, at.shape[:-1], strict=False))), None)
    rows_of = place(*lead, None)
    tables = len(operands) - 2 - rowed
    mapped = manual_map(read, (rows_of, weighed, *(rows_of,) * rowed, *(place(),) * tables),
                        (rows_of,) * len(featured))((first, *sources[1:]), *operands[1:])
    if given is None:
        return mapped
    valued = jax.sharding.NamedSharding(given.mesh, place(*given.spec[:-1], None))
    return tuple(jax.sharding.reshard(each, given if features else valued)
                 for each, features in zip(mapped, featured, strict=True))


def _mixed(values, at, queries, starts, bias, known, valid, *, kind: str, eps: float, scaled: bool,
           stream: bool, shifted: bool, interpret, walked: bool) -> tuple:
    """The read of a shard's (or a device's) operands: its walks (`_bound`) where `walked`, else its meaning
    (`_reference`); its outputs a tuple, each `[..., D]`."""
    read, operands, lead = _prepared(values, at, queries, starts, bias, known, valid, kind=kind, eps=eps,
                                     scaled=scaled, stream=stream, shifted=shifted, interpret=interpret)
    out = _bound(read)(*operands) if walked else _reference(read, *operands)
    return tuple(each.reshape(*lead, read.width) for each in out)


def _prepared(values, at, queries, starts, bias, known, valid, *, kind: str, eps: float, scaled: bool,
              stream: bool, shifted: bool, interpret) -> tuple["_Read", "_Operands", tuple]:
    """A shard's read (`_Read`), its operands each source's rows flattened and every table in the sources'
    float32 or wider dtype (a float64 truth's own), and the sources' leading axes."""
    leaf = _leaves(values[0])[0]
    lead, width, n = leaf.shape[:-1], leaf.shape[-1], len(values)
    def flat(each: jax.Array) -> jax.Array:
        return each.reshape(_count(lead), width)

    sources = tuple(Partial(*map(flat, value)) if isinstance(value, Partial) else flat(value)
                    for value in values)
    wide = jnp.promote_types(leaf.dtype, jnp.float32)
    weights, per = _row_weights(at.astype(wide), lead, queries.shape[0])
    partial = values[-1] if isinstance(values[-1], Partial) else None
    dtype = jnp.dtype(partial.state.dtype if partial is not None and shifted else wide)
    read = _Read(kind, n, queries.shape[0], width, per, eps, scaled, stream, interpret, shifted, dtype)
    # Every table in the sources' float32 or wider dtype (a float64 truth's own).
    operands = _Operands(sources, weights, queries.astype(wide), starts.astype(wide).reshape(1, n),
                         None if bias is None else bias.astype(wide),
                         None if known is None else known.astype(wide),
                         None if valid is None else valid.astype(wide))
    return read, operands, lead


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


def _source_shares(read: _Read, dots: list, squares: list, known: list | None, reads: list | None, *,
                   traced: bool) -> tuple[list, list]:
    """Each source's inverse root mean square and share of a read (a value a source: a row's scalars in a
    row walk, every row's `[R]` in XLA's arithmetic), from its query dot and square sum: its score `dot x
    inverse x factor` plus its `known` term, minus infinity where `reads` marks it unread (so it takes no
    share nor any cotangent through one); its share `anchored`'s `n softmax` over those it reads (their
    exponents over their mean, their count those `reads` marks: no cotangent of it), a mixture's softmax;
    `traced`, XLA's arithmetic a reverse differentiates, its scores' maximum taking no cotangent (a launch's
    own, which no autodiff reads, binds no `stop_gradient` a kernel has no lowering of). The one statement
    of the read's scores and shares, every path's."""
    n = len(dots)
    inverse = [jax.lax.rsqrt(squares[s] / read.width + read.eps) for s in range(n)]
    scores = [dots[s] * inverse[s] * read.factor + (0.0 if known is None else known[s]) for s in range(n)]
    if reads is not None:
        scores = [jnp.where(reads[s], scores[s], -jnp.inf) for s in range(n)]
    top = functools.reduce(jnp.maximum, scores)
    top = jax.lax.stop_gradient(top) if traced else top
    exponents = [jnp.exp(score - top) for score in scores]
    total = functools.reduce(jnp.add, exponents)
    if read.anchored:
        total = total / (n if reads is None else functools.reduce(jnp.add, [jnp.where(r, 1.0, 0.0)
                                                                            for r in reads]))
    return inverse, [e / total for e in exponents]


def _read_shares(read: _Read, dots, squares, weights, known, valid) -> tuple[jax.Array, jax.Array]:
    """Each row's sources' inverse root means of squares and shares `[R, n]` (`_source_shares`'), from the
    sources' sums `[R, n]`, its known terms its weights' rows' and the sources `valid` marks read."""
    n = read.n
    known_rows = None if known is None else _expanded(read, weights @ known)
    inverse, shares = _source_shares(
        read, [dots[:, s] for s in range(n)], [squares[:, s] for s in range(n)],
        None if known_rows is None else [known_rows[:, s] for s in range(n)],
        None if valid is None else [valid[s] > 0 for s in range(n)], traced=True)
    return jnp.stack(inverse, axis=-1), jnp.stack(shares, axis=-1)


def _reference(read: _Read, sources, weights, queries, starts, bias, known, valid):
    """The read on XLA's arithmetic, float32: a CPU's or a TPU's, and every test's measure."""
    values = [_whole(source) for source in sources]
    query = _expanded(read, weights @ queries)
    squares = jnp.stack([jnp.sum(v * v, axis=-1) for v in values], axis=-1)
    dots = jnp.stack([jnp.sum(v * query, axis=-1) for v in values], axis=-1)
    _, shares = _read_shares(read, dots, squares, weights, known, valid)
    out = jnp.zeros_like(values[0])
    for s, v in enumerate(values):
        share = shares[:, s, None]
        if read.anchored:
            share = share * (starts[0, s] + _expanded(read, weights @ bias[:, s]))
        out = out + (share - starts[0, s]) * v
    if read.shifted:
        out = _wide(sources[-1].state) + out
    if not read.stream:
        return (out.astype(read.dtype),)
    return out.astype(read.dtype), _weighed(starts[0], values).astype(read.dtype)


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
    """The read's sources and table rows a share at a time, in order: the most table rows each source's walk
    beside them holds in a thread's registers at its narrowest tile (`rows.column_tiles`), each share of them
    past one reading its sources again, then the most sources a share's every walk holds beside them, each
    read once a share of the rows. Sized by every walk it emits (`walk_of`, a tile's counts), each share of
    the sources and rows at its own place: a later share's operands, and a `Partial`'s two and its two
    cotangents, beside the first's (row 17745: sized by the first share alone, a B300's last source, a
    partial offset, took 240 registers of 239)."""
    budget = rows.column_tiles()

    def emitted(size: int, table: int) -> list[_Tile]:
        return [_Tile(range(first, min(first + size, read.n)), range(row, min(row + table, read.r)))
                for row in range(0, read.r, table) for first in range(0, read.n, size)]

    def fits(size: int, table: int) -> bool:
        return all(walk_of(tile).live <= budget for tile in emitted(size, table))

    table = next((count for count in range(read.r, 0, -1) if fits(1, count)), 1)
    size = next((count for count in range(read.n, 0, -1) if fits(count, table)), 1)
    return emitted(size, table)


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
        return rows.ColumnWalk(rowed=(1,) * (len(_rowed(sources[tile.span])) + len(rests(tile))),
                               scalars=(table,),
                               tables=(table, *((table * size,) if biased else ())), outputs=(),
                               sums=len(counts(tile)) * size, accumulated=(), held=1 + biased)

    tiles, found = _tiles(read, walk_of), []
    for tile in tiles:
        def body(parts_read, scalars, table_tiles, tile=tile):
            values, rest, _ = _taken(sources[tile.span], parts_read)
            query = _weighed(scalars[0], table_tiles[0])
            return (), terms(tile, values, [operand[0] for operand in rest], scalars[0], query,
                             table_tiles[1] if biased else ()), ()

        _, sums, _ = rows.column_walk((*_rowed(sources[tile.span]), *rests(tile)), (weights[:, tile.table],),
                                      _tables(read, queries, bias, tile), body, walk_of(tile),
                                      width=read.width, name=f"mixed_{read.kind}_{name}",
                                      interpret=read.interpret)
        assert sums is not None  # a walk of its sums
        found.append(jnp.sum(sums, axis=1))
    return tiles, found


class _Roles(NamedTuple):
    """A forward tile's place among the read's tiles (`_walked_forward`): whether it adds to the fp32 sum of
    the tiles before it (`prior`), weighs the stream (`streams`, a first table-row tile's) adding to the
    stream's sum before it (`prior_stream`), and rounds the read's sum or the stream's (`last`,
    `last_stream`: the tile holding the last source, and the last table rows where the read reads them)."""

    prior: bool
    streams: bool
    prior_stream: bool
    last: bool
    last_stream: bool

    @classmethod
    def of(cls, read: _Read, tile: _Tile) -> "_Roles":
        streams = read.stream and tile.first
        whole = tile.sources.stop == read.n
        return cls(prior=tile.sources.start > 0 or (read.anchored and not tile.first), streams=streams,
                   prior_stream=streams and tile.sources.start > 0,
                   last=whole and (not read.anchored or tile.rows.stop == read.r),
                   last_stream=streams and whole)

    @classmethod
    def most(cls, read: _Read) -> "_Roles":
        """The most a tile reads beside its sources: a later tile's, both sums chained."""
        return cls(prior=True, streams=read.stream, prior_stream=read.stream, last=False, last_stream=False)


def _row_shares(read: _Read, totals, scalars, known: bool, valid: bool) -> tuple[list, list]:
    """A row walk's row's inverse roots and shares of its sources (`_source_shares`), from its sums (each
    source's square, then each's query dot, `totals`' first `2n`) and its scalars (its starts, then its
    known terms and valid marks where the read takes them)."""
    n = read.n
    _, *given = scalars
    known_row = given.pop(0) if known else None
    valid_row = given.pop(0) if valid else None
    return _source_shares(read, list(totals[n:2 * n]), list(totals[:n]),
                          None if known_row is None else [known_row[s] for s in range(n)],
                          None if valid_row is None else [valid_row[s] > 0 for s in range(n)], traced=False)


def _row_forward(read: _Read, sources, weights, queries, starts, bias, known, valid):
    """The read in one launch where a warpgroup walks its rows whole (`rows.row_walk`, `None` where none
    does): a row's tiles read once for its sources' squares and query dots, all of them summed together (one
    barrier pair a row), its scores and shares a row's own scalars, and its departure (or, `shifted`, its
    partial's state shifted by it, rounded once) from its tiles read again, from L2 where a row is wider
    than one tile. Its query (and its bias, anchored) a weight row's, formed from the tables beside the
    walk, read as a row of operands each weight row serves."""
    n, leaves = read.n, _rowed(sources)
    query_rows = weights @ queries
    tables = (query_rows, *((jnp.einsum("ar,rnd->and", weights, bias).reshape(-1, n * read.width),)
                            if read.anchored else ()))
    held = (starts, *((weights @ known,) if known is not None else ()),
            *((valid.reshape(1, n),) if valid is not None else ()))
    walk = rows.ColumnWalk(rowed=(*(1,) * len(leaves), 1, *((n,) if read.anchored else ())),
                           scalars=tuple(each.shape[1] for each in held), tables=(),
                           outputs=((1, read.dtype),), sums=2 * n, accumulated=(), held=2)
    if read.stream or rows.row_walked(read.width, walk) is None:
        return None

    def summed(parts_read, scalars):
        values, rest, _ = _taken(sources, parts_read)
        query = rest[0][0]
        yield from (v * v for v in values)
        yield from (v * query for v in values)

    def shared(totals, scalars):
        # A row's shares of its sources, once a row (`_row_shares`).
        return _row_shares(read, totals, scalars, known is not None, valid is not None)[1]

    def finished(shares, parts_read, scalars):
        values, rest, state = _taken(sources, parts_read)
        omega = scalars[0]
        out = functools.reduce(jnp.add, [
            (shares[s] * (omega[s] + rest[1][s]) - omega[s] if read.anchored else shares[s] - omega[s]) * v
            for s, v in enumerate(values)])
        if read.shifted:
            assert state is not None  # a shifted read's last source is a partial, its state read
            out = out + state
        return ((out,),), ()

    return rows.row_walk((*leaves, *tables), held, summed, finished, walk, width=read.width,
                         name=f"mixed_{read.kind}", interpret=read.interpret, per_row=shared).outputs


def _walked_forward(read: _Read, sources, weights, queries, starts, bias, known, valid):
    if (made := _row_forward(read, sources, weights, queries, starts, bias, known, valid)) is not None:
        return made

    def counts(tile: _Tile) -> tuple:
        return ("squares", "dots") if tile.first else ("dots",)

    def terms(tile, values, rests, weights_row, query, bias_tiles):
        if tile.first:
            yield from (v * v for v in values)
        yield from (v * query for v in values)

    tiles, found = _sums(read, sources, lambda tile: (), weights, queries, None, counts, terms, "sums")
    squares, dots = (_summed(tiles, found, counts, name) for name in ("squares", "dots"))
    _, shares = _read_shares(read, dots, squares, weights, known, valid)

    def walk_of(tile: _Tile, roles: "_Roles") -> rows.ColumnWalk:
        """A tile's walk: its sources' reads, the fp32 sums of the tiles before it it adds to (`roles`), its
        tables, and its outputs (the read's, the stream's where it weighs it), rounded where it is the
        last."""
        size, table = len(tile.sources), len(tile.rows)
        return rows.ColumnWalk(
            rowed=(1,) * (len(_rowed(sources[tile.span])) + roles.prior + roles.prior_stream),
            scalars=(table, size, size), tables=(table * size,) if read.anchored else (),
            outputs=((1, read.dtype if roles.last else jnp.float32),
                     *(((1, read.dtype if roles.last_stream else jnp.float32),)
                       if roles.streams else ())),
            sums=0, accumulated=(), held=1 if read.anchored else 0)

    # Tiles sized for the most a tile reads (a later one's chained sums), each walked at its own roles.
    tiles = [tile for tile in _tiles(read, lambda tile: walk_of(tile, _Roles.most(read)))
             if tile.first or read.anchored]
    mixed: jax.Array | None = None
    streamed: jax.Array | None = None
    for tile in tiles:
        # Each tile adds its share to the fp32 sum of the tiles before it; the last (which holds the last
        # source, a `Partial` among them) rounds it once, with `shifted` its state added first.
        roles = _Roles.of(read, tile)
        last, streams, prior, prior_stream = roles.last, roles.streams, roles.prior, roles.prior_stream
        chained = (*((mixed,) if prior and mixed is not None else ()),
                   *((streamed,) if prior_stream and streamed is not None else ()))

        def body(parts_read, scalars, table_tiles, tile: _Tile = tile, last: bool = last,
                 streams: bool = streams, prior: bool = prior, prior_stream: bool = prior_stream) -> tuple:
            count = len(tile.sources)
            values, rest, state = _taken(sources[tile.span], parts_read)
            rest = [operand[0] for operand in rest]
            weights_row, shares_row, omega = scalars
            out = rest.pop(0) if prior else 0.0
            stream_before = rest.pop(0) if prior_stream else None
            for j, v in enumerate(values):
                # A tile's share of `(alpha (omega + beta) - omega) v`: its table rows' bias, and the rest
                # its first's.
                share = (shares_row[j] * _beta(weights_row, table_tiles[0], j, count) if read.anchored
                         else 0.0)
                if tile.first:
                    share = share + (shares_row[j] - 1.0) * omega[j] if read.anchored else (
                        shares_row[j] - omega[j])
                out = out + share * v
            if last and read.shifted:
                assert state is not None  # a shifted read's last tile reads its partial's state
                out = out + state
            if not streams:
                return ((out,),), (), ()
            weighed = _weighed(omega, values)
            return ((out,), (weighed if stream_before is None else stream_before + weighed,)), (), ()

        held = (weights[:, tile.table], shares[:, tile.span], starts[:, tile.span])
        walk = walk_of(tile, roles)
        outs, _, _ = rows.column_walk((*_rowed(sources[tile.span]), *chained), held,
                                      _tables(read, queries, bias, tile, query=False), body, walk,
                                      width=read.width, name=f"mixed_{read.kind}", interpret=read.interpret)
        mixed = outs[0]
        streamed = outs[1] if streams else streamed
    assert mixed is not None  # a read walks its first tile at least
    return (mixed, streamed) if read.stream else (mixed,)


def _bound(read: _Read):
    """The read on a GPU: its walks (`_walked_forward`) bound to its meaning (`_reference`, XLA's arithmetic
    of it), so its first-order reverse is the walks' (`_reverse`), every cotangent a caller takes among it,
    and every order past it the meaning's. A caller taking its row weights' cotangent takes the walks'
    reverse where one row walk forms it (every row's weights, a looped model's time reads' hat weights: row
    17742, which had taken the whole reverse from the meaning), else the meaning's: the column reverse's
    shares of the table rows each form their sources' fp32 cotangents whole, which held 54 MB where XLA's
    reverse of the meaning held 7 MB (a B300's three sources and a partial offset of 64 table rows, 2048
    wide, row 17742's review)."""
    meaning = functools.partial(_reference, read)

    def value(*operands):
        return _walked_forward(read, *operands)

    def forward(*operands):
        return _walked_forward(read, *operands), operands

    def pulled(saved, operands, cotangent, live):
        del operands
        weighed = any(index in live for index in _leaf_places(saved)[1])
        found = _reverse(read, saved, cotangent, weighed=weighed)
        if found is None:
            found = jax.vjp(meaning, *saved)[1](cotangent)
        leaves = jax.tree.leaves(found)
        assert len(leaves) == len(jax.tree.leaves(saved))  # a cotangent a leaf, in the operands' order
        return tuple(leaves[index] for index in live)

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
    """An output's cotangent in its own dtype (the walks read it so, never a wide copy), zeros where none."""
    if cotangent is None:
        return jnp.zeros(shape, jnp.float32)
    return jnp.asarray(cotangent)


def _reverse(read: _Read, operands, cotangents, *, weighed: bool) -> tuple | None:
    """Each operand's cotangent from the mixed (and stream) cotangents: none for an absent one, zeros for the
    valid sources (a mask, none in its meaning either); the row weights' its row walk's (`_row_reverse`),
    zeros from its column walks, which a caller taking them (`weighed`) leaves to the meaning (None)."""
    sources, weights, queries, starts, bias, known, valid = operands
    n, shape = read.n, (_leaves(sources[0])[0].shape[0], read.width)
    mixed_bar = _zeroed(cotangents[0], shape)
    stream_bar = _zeroed(cotangents[1], shape) if read.stream else None
    if stream_bar is None and (made := _row_reverse(read, operands, mixed_bar)) is not None:
        return made
    if weighed:
        return None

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
    inverse, shares = _read_shares(read, dots, squares, weights, known, valid)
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


def _row_reverse(read: _Read, operands, mixed_bar) -> tuple | None:
    """`_reverse` in one launch where its row weights are every row's (`[1, r]`: a read's pass's) and a
    warpgroup walks its rows whole (`rows.row_walk`; None where not): a row's sums (each source's square,
    query dot, dot with the cotangent and, anchored, with its bias times the cotangent) summed together, its
    shares' and scores' cotangents a row's scalars, and each source's cotangent from its tiles read again; the
    query's and the bias's gradients (a source each) summed over a program's rows in shared memory (no
    atomics), the scores' and the starts' cotangents in its registers, the programs' partials summed after
    and spread over the table rows by their weights; the row weights' cotangent those sums against each
    table row and the scores' against the known terms (row 17742)."""
    sources, weights, queries, starts, bias, known, valid = operands
    if weights.shape[0] != 1:
        return None
    n, leaves, width = read.n, _rowed(sources), read.width
    tables = (weights @ queries, *((jnp.einsum("ar,rnd->and", weights, bias).reshape(1, n * width),)
                                   if read.anchored else ()))
    held = (starts, *((weights @ known,) if known is not None else ()),
            *((valid.reshape(1, n),) if valid is not None else ()))
    kinds = 4 if read.anchored else 3
    walk = rows.ColumnWalk(rowed=(*(1,) * len(leaves), 1, 1, *((n,) if read.anchored else ())),
                           scalars=tuple(each.shape[1] for each in held), tables=(),
                           outputs=tuple((1, leaf.dtype) for leaf in leaves), sums=kinds * n,
                           accumulated=(1, *((n,) if read.anchored else ())), held=3)
    if rows.row_walked(width, walk, kept=2 * n) is None:
        return None

    def taken(parts_read):
        values, rest, state = _taken(sources, parts_read)
        out_bar, query = rest[0][0], rest[1][0]
        return values, out_bar, query, rest[2] if read.anchored else (), state

    def summed(parts_read, scalars):
        values, out_bar, query, beta, _ = taken(parts_read)
        yield from (v * v for v in values)
        yield from (v * query for v in values)
        yield from (v * out_bar for v in values)
        if read.anchored:
            yield from (beta[s] * v * out_bar for s, v in enumerate(values))

    def terms(totals, scalars):
        """A row's scalars from its sums, once a row: each source's share (`_row_shares`), its dot's and its
        root's cotangents, its score's and its start's."""
        dots, against = totals[n:2 * n], totals[2 * n:3 * n]
        biased = totals[3 * n:]  # none unanchored
        inverse, shares = _row_shares(read, totals, scalars, known is not None, valid is not None)
        omega = scalars[0]
        if read.anchored:
            gained = [omega[s] * against[s] + biased[s] for s in range(n)]
            omega_bar = [(shares[s] - 1.0) * against[s] for s in range(n)]
        else:
            gained, omega_bar = list(against), [-a for a in against]
        mean = (functools.reduce(jnp.add, [shares[s] * gained[s] for s in range(n)])
                / functools.reduce(jnp.add, shares))
        score_bar = [shares[s] * (gained[s] - mean) for s in range(n)]
        if valid is not None:
            # Its valid marks its last scalars: a source it does not read no score's cotangent.
            score_bar = [jnp.where(scalars[-1][s] > 0, bar, 0.0) for s, bar in enumerate(score_bar)]
        dot_bar = [bar * read.factor * inverse[s] for s, bar in enumerate(score_bar)]
        rooted = [-bar * read.factor * dots[s] * inverse[s] ** 3 / width for s, bar in enumerate(score_bar)]
        return shares, dot_bar, rooted, score_bar, omega_bar

    def kept(row, scalars):
        _, _, _, score_bar, omega_bar = row
        return (*score_bar, *omega_bar)

    def finished(row, parts_read, scalars):
        values, out_bar, query, beta, _ = taken(parts_read)
        omega = scalars[0]
        shares, dot_bar, rooted, _, _ = row
        made, query_bar, bias_bars = [], None, []
        for s, v in enumerate(values):
            # The source's cotangent: its query's and bias's terms and the rest (`_reverse_walk`'s).
            term = dot_bar[s] * query + rooted[s] * v
            if read.anchored:
                term = term + (shares[s] * beta[s] + (shares[s] - 1.0) * omega[s]) * out_bar
                bias_bars.append(shares[s] * v * out_bar)
            else:
                term = term + (shares[s] - omega[s]) * out_bar
            query_bar = dot_bar[s] * v if query_bar is None else query_bar + dot_bar[s] * v
            if isinstance(sources[s], Partial):
                # A partial source's cotangent its state's and, negated, its anchor's: its state's also the
                # shifted stream's.
                made += [term + out_bar if read.shifted else term, -term]
            else:
                made.append(term)
        return tuple((bar,) for bar in made), (query_bar, *bias_bars)

    walked = rows.row_walk(
        (*leaves, mixed_bar, *tables), held, summed, finished, walk, width=width,
        name=f"mixed_{read.kind}_reverse", interpret=read.interpret, keeping=(2 * n, kept), per_row=terms)
    partials, kept_sums = walked.partials, walked.kept
    assert kept_sums is not None  # a walk keeping its score and start sums
    places = iter(walked.outputs)
    source_bars = tuple(Partial(next(places), next(places)) if isinstance(source, Partial) else next(places)
                        for source in sources)
    # The programs' partials summed, then spread over the table rows by their weights, and each table row's
    # against them the row weights' terms.
    query_sum = jnp.sum(partials[0], axis=0)
    tabled = query_sum @ queries.T
    bias_bar = None
    if read.anchored:
        bias_sum = jnp.sum(partials[1], axis=0)
        bias_bar = jnp.einsum("ar,nd->rnd", weights, bias_sum)
        tabled = tabled + jnp.einsum("nd,rnd->r", bias_sum, bias)[None]
    score_sum, omega_sum = jnp.split(jnp.sum(kept_sums, axis=0), 2)
    # The row weights' cotangent: their table rows' terms, and the known terms against the scores'.
    scores = score_sum[None]
    known_bar = None if known is None else weights.T @ scores
    weights_bar = tabled if known is None else tabled + scores @ known.T
    return (source_bars, weights_bar, weights.T @ query_sum, omega_sum.reshape(1, n), bias_bar, known_bar,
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
        made = len(_rowed(sources[tile.span]))  # a cotangent a rowed source: a partial's state's and anchor's
        return rows.ColumnWalk(rowed=(1,) * (made + len(rests(tile))), scalars=(table, 3 * size, size),
                               tables=(table, *biased),
                               outputs=tuple((1, dtype) for dtype in dtypes or (jnp.float32,) * made),
                               sums=0, accumulated=(table, *biased),
                               # Its query, its queries' cotangent and, anchored, its bias tiles a source.
                               held=2 + (size + 1) * read.anchored)

    tiles = _tiles(read, walk_of)
    # A source of one tile has its cotangent whole from it, in its dtype; of several, their fp32 shares.
    shared = any(not tile.first for tile in tiles)
    found: dict[tuple[int, int], list] = {}
    queries_bar, bias_bars = [], {}
    for tile in tiles:
        def body(parts_read, scalars, table_tiles, tile=tile):
            count = len(tile.sources)
            values, rest, _ = _taken(sources[tile.span], parts_read)
            out_bar = rest[0][0]
            weights_row, per_row, omega = scalars
            query = _weighed(weights_row, table_tiles[0])
            stream_tile = rest[1][0] if tile.first and stream_bar is not None else None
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

            # A partial source's cotangent its state's and, negated, its anchor's: its state's also the
            # shifted stream's, once (its first tile's).
            made = []
            for source, cotangent in zip(sources[tile.span], bars, strict=True):
                if isinstance(source, Partial):
                    made += [cotangent + out_bar if read.shifted and tile.first else cotangent, -cotangent]
                else:
                    made.append(cotangent)
            return tuple((bar,) for bar in made), (), contributions()

        row = jnp.concatenate([shares[:, tile.span], dot_bar[:, tile.span], rooted[:, tile.span]], axis=-1)
        held = (weights[:, tile.table], row, starts[:, tile.span])
        leaves = _rowed(sources[tile.span])
        dtypes = tuple(jnp.float32 if shared else leaf.dtype for leaf in leaves)
        made, _, partials = rows.column_walk(
            (*leaves, *rests(tile)), held, _tables(read, queries, bias, tile), body, walk_of(tile, dtypes),
            width=read.width, name=f"mixed_{read.kind}_reverse", interpret=read.interpret)
        places = [(s, part) for s in tile.sources for part in range(len(_leaves(sources[s])))]
        for place, cotangent in zip(places, made, strict=True):
            found.setdefault(place, []).append(cotangent)
        if tile.sources.start == 0:
            queries_bar.append((tile.rows, []))
        queries_bar[-1][1].append(jnp.sum(partials[0], axis=0))
        if read.anchored:
            summed = jnp.sum(partials[1], axis=0).reshape(len(tile.rows), len(tile.sources), read.width)
            bias_bars.setdefault(tile.rows.start, []).append(summed)
    # Each source's cotangent its tiles' sum, rounded once to its dtype; each table row's gradient its own.
    def total_of(s: int, part: int) -> jax.Array:
        return functools.reduce(jnp.add, found[s, part]).astype(_leaves(sources[s])[part].dtype)

    source_bars = tuple(Partial(total_of(s, 0), total_of(s, 1)) if isinstance(sources[s], Partial)
                        else total_of(s, 0) for s in range(read.n))
    queries_grad = jnp.concatenate([functools.reduce(jnp.add, each) for _, each in queries_bar], axis=0)
    bias_bar = (jnp.concatenate([jnp.concatenate(each, axis=1) for _, each in sorted(bias_bars.items())],
                                axis=0) if read.anchored else None)
    return source_bars, queries_grad, bias_bar
