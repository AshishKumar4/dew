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
tables' and its gradients') a thread's registers do not hold at once takes its sources a group at a time
(`_groups`)."""

import dataclasses
import functools
from collections.abc import Callable, Iterator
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
    infinity): `anchored`'s `n softmax` over those it reads (its exponents over their mean), a mixture's
    softmax; a source it does not read none."""
    shares = jnp.exp(scores - jax.lax.stop_gradient(jnp.max(scores, axis=-1, keepdims=True)))
    total = jnp.sum(shares, axis=-1, keepdims=True)
    if read.anchored:
        count = read.n if valid is None else jnp.sum(valid)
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


def _groups(read: _Read, walk_of: Callable[[range], rows.ColumnWalk]) -> list[range]:
    """The read's sources a group at a time, in order: the most of them whose walk (`walk_of(group)`) holds
    its tiles in a thread's registers at its narrowest tile (`rows.column_tiles`), each source read once
    whatever their count; refused where not even one source's does (its table rows alone past them)."""
    budget = rows.column_tiles()
    size = next((count for count in range(read.n, 0, -1) if walk_of(range(count)).live <= budget), None)
    if size is None:
        raise ValueError(f"a mixed read of {read.r} table rows holds more tiles than a thread's {budget} "
                         "registers even a source at a time")
    return [range(first, min(first + size, read.n)) for first in range(0, read.n, size)]


def _bias_rows(read: _Read, bias, group: range) -> tuple:
    """The anchored read's bias rows of a group's sources as a walk's table, row `i * len(group) + j` table
    row `i`'s of the group's `j`th source (none for a mixture)."""
    if not read.anchored:
        return ()
    return (bias[:, group.start:group.stop].reshape(read.r * len(group), read.width),)


def _beta(read: _Read, weights_row, bias_tiles, j: int, count: int) -> jax.Array:
    """A row's bias tile of its group's `j`th source of `count`: its weights' sum of its table rows' tiles."""
    return _weighed(weights_row, [bias_tiles[i * count + j] for i in range(read.r)])


def _sums(read: _Read, sources, rest: tuple, weights, queries, tables: Callable[[range], tuple], count: int,
          terms, name: str, *, held: int = 1) -> list[jax.Array]:
    """Each row's sums over its sources (`rows.column_walk`'s, summed along its column tiles), `count` a
    source, each group's `[R, count * len(group)]` (`_groups`): `terms(group, values, rest, weights_row,
    query, tables)`'s summands of a row's tiles, made one at a time as the walk sums each (an iterator), its
    group's sources' `values` and each of `rest` (`[R, D]` operands)'s tile; `tables(group)` the group's
    tables beside the queries; its launch `mixed_<kind>_<name>`."""
    def walk_of(group: range) -> rows.ColumnWalk:
        return rows.ColumnWalk(rowed=(1,) * (len(group) + len(rest)), scalars=(read.r,),
                               tables=(read.r, *(t.shape[0] for t in tables(group))), outputs=(),
                               sums=count * len(group), accumulated=(), held=held)

    found = []
    for group in _groups(read, walk_of):
        def body(parts_read, scalars, table_tiles, group=group):
            tiles = [operand[0] for operand in parts_read]
            weights_row = scalars[0]
            query = _weighed(weights_row, table_tiles[0])
            return (), terms(group, tiles[:len(group)], tiles[len(group):], weights_row, query,
                             table_tiles[1:]), ()

        _, sums, _ = rows.column_walk((*sources[group.start:group.stop], *rest), (weights,),
                                      (queries, *tables(group)), body, walk_of(group), width=read.width,
                                      name=f"mixed_{read.kind}_{name}", interpret=read.interpret)
        assert sums is not None  # a walk of its sums
        found.append(jnp.sum(sums, axis=1))
    return found


def _by_source(found: list[jax.Array], count: int, at: int) -> jax.Array:
    """The `at`th of `count` sums a source of each group's `found`, `[R, n]` in the sources' order."""
    return jnp.concatenate([sums.reshape(sums.shape[0], count, -1)[:, at] for sums in found], axis=1)


def _squares_and_dots(values, query) -> Iterator[jax.Array]:
    yield from (v * v for v in values)
    yield from (v * query for v in values)


def _walked_forward(read: _Read, sources, weights, queries, starts, bias, known, valid):
    found = _sums(read, sources, (), weights, queries, lambda group: (), 2, lambda group, values, rest,
                  weights_row, query, tables: _squares_and_dots(values, query), "sums")
    squares, dots = _by_source(found, 2, 0), _by_source(found, 2, 1)
    scores, _ = _scores(read, dots, squares, weights, known, valid)
    shares = _shares(read, scores, valid)
    outputs = ((1, jnp.float32),) * (2 if read.stream else 1)

    def walk_of(group: range) -> rows.ColumnWalk:
        size = len(group)
        return rows.ColumnWalk(rowed=(1,) * size, scalars=(read.r, size, size),
                               tables=(read.r * size,) if read.anchored else (), outputs=outputs, sums=0,
                               accumulated=(), held=1 if read.anchored else 0)

    parts = []
    for group in _groups(read, walk_of):
        def body(parts_read, scalars, table_tiles, group=group):
            count = len(group)
            values = [operand[0] for operand in parts_read]
            weights_row, shares_row, omega = scalars
            out = 0.0
            for j, v in enumerate(values):
                share = shares_row[j]
                if read.anchored:
                    share = share * (omega[j] + _beta(read, weights_row, table_tiles[0], j, count))
                out = out + (share - omega[j]) * v
            if read.stream:
                return ((out,), (_weighed(omega, values),)), (), ()
            return ((out,),), (), ()

        held = (weights, shares[:, group.start:group.stop], starts[:, group.start:group.stop])
        mixed, _, _ = rows.column_walk(sources[group.start:group.stop], held, _bias_rows(read, bias, group),
                                       body, walk_of(group), width=read.width,
                                       name=f"mixed_{read.kind}", interpret=read.interpret)
        parts.append(mixed)
    # A group's output its sources' share: the read's their sum.
    return tuple(functools.reduce(jnp.add, each) for each in zip(*parts, strict=True))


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
    rests = (mixed_bar, *(() if stream_bar is None else (stream_bar,)))
    count = 3 + read.anchored + (stream_bar is not None)

    def terms(group, values, rest, weights_row, query, tables):
        yield from _squares_and_dots(values, query)
        yield from (v * rest[0] for v in values)
        if read.anchored:
            yield from (_beta(read, weights_row, tables[0], j, len(group)) * v * rest[0]
                        for j, v in enumerate(values))
        if stream_bar is not None:
            yield from (v * rest[1] for v in values)

    found = _sums(read, sources, rests, weights, queries, functools.partial(_bias_rows, read, bias), count,
                  terms, "reverse_sums", held=1 + read.anchored)
    squares, dots, against = (_by_source(found, count, at) for at in range(3))
    biased = _by_source(found, count, 3) if read.anchored else None
    streamed = _by_source(found, count, 3 + read.anchored) if stream_bar is not None else 0.0
    scores, inverse = _scores(read, dots, squares, weights, known, valid)
    shares = _shares(read, scores, valid)
    if read.anchored:
        gained = starts * against + biased
        omega_bar = (shares - 1.0) * against + streamed
        coefficient = shares
    else:
        gained = against
        omega_bar = -against + streamed
        coefficient = shares - starts
    mean = jnp.sum(shares * gained, axis=-1, keepdims=True) / jnp.sum(shares, axis=-1, keepdims=True)
    score_bar = shares * (gained - mean)
    if valid is not None:
        score_bar = jnp.where(valid[None, :] > 0, score_bar, 0.0)
    scaled_bar = score_bar * read.factor
    dot_bar = scaled_bar * inverse
    rooted = -scaled_bar * dots * inverse ** 3 / read.width
    known_bar = None if known is None else weights.T @ score_bar.reshape(-1, read.per, n).sum(axis=1)
    starts_bar = jnp.sum(omega_bar, axis=0).reshape(1, n)
    source_bars, queries_bar, bias_bar = _reverse_walk(read, sources, weights, queries, starts, bias, rests,
                                                       coefficient, dot_bar, rooted)
    return (source_bars, jnp.zeros_like(weights), queries_bar, starts_bar, bias_bar, known_bar,
            None if valid is None else jnp.zeros_like(valid))


def _reverse_walk(read: _Read, sources, weights, queries, starts, bias, rests, coefficient, dot_bar, rooted):
    """Each source's cotangent, in its dtype, and the queries' and bias's, from a row's coefficients: its
    mixed cotangent's coefficient a source (`coefficient`), its dot's cotangent (`dot_bar`) and its square
    sum's over the root (`rooted`); its sources a group at a time (`_groups`), each group's walk summing its
    sources' share of the queries' cotangent and its own sources' bias rows'."""
    stream = len(rests) > 1

    def walk_of(group: range) -> rows.ColumnWalk:
        size = len(group)
        biased = (read.r * size,) if read.anchored else ()
        return rows.ColumnWalk(rowed=(1,) * (size + len(rests)), scalars=(read.r, 3 * size, size),
                               tables=(read.r, *biased),
                               outputs=tuple((1, source.dtype) for source in sources[group.start:group.stop]),
                               sums=0, accumulated=(read.r, *biased),
                               # Its query, its queries' cotangent and, anchored, its bias tiles a source.
                               held=2 + (size + 1) * read.anchored)

    source_bars, queries_bar, bias_bars = [], [], []
    for group in _groups(read, walk_of):
        def body(parts_read, scalars, table_tiles, group=group):
            count = len(group)
            values = [operand[0] for operand in parts_read[:count]]
            out_bar = parts_read[count][0]
            stream_bar = parts_read[count + 1][0] if stream else None
            weights_row, per_row, omega = scalars
            query = _weighed(weights_row, table_tiles[0])
            bars, query_bar, bias_contributions = [], 0.0, []
            for j, v in enumerate(values):
                coefficient_j, dot_j, rooted_j = per_row[j], per_row[count + j], per_row[2 * count + j]
                if read.anchored:
                    beta = _beta(read, weights_row, table_tiles[1], j, count)
                    term = (coefficient_j * (omega[j] + beta) - omega[j]) * out_bar
                    bias_contributions.append(coefficient_j * v * out_bar)
                else:
                    term = coefficient_j * out_bar
                if stream_bar is not None:
                    term = term + omega[j] * stream_bar
                bars.append(term + dot_j * query + rooted_j * v)
                query_bar = query_bar + dot_j * v

            def contributions():
                # Each made as the walk adds it to its accumulator: none held beside the others.
                yield from (weights_row[i] * query_bar for i in range(read.r))
                if read.anchored:
                    yield from (weights_row[i] * bias_contributions[j] for i in range(read.r)
                                for j in range(count))

            return tuple((bar,) for bar in bars), (), contributions()

        span = slice(group.start, group.stop)
        row = jnp.concatenate([coefficient[:, span], dot_bar[:, span], rooted[:, span]], axis=-1)
        held = (weights, row, starts[:, span])
        tables = (queries, *_bias_rows(read, bias, group))
        bars, _, partials = rows.column_walk((*sources[span], *rests), held, tables, body,
                                             walk_of(group), width=read.width,
                                             name=f"mixed_{read.kind}_reverse", interpret=read.interpret)
        source_bars.extend(bars)
        queries_bar.append(jnp.sum(partials[0], axis=0))
        if read.anchored:
            bias_bars.append(jnp.sum(partials[1], axis=0).reshape(read.r, len(group), read.width))
    bias_bar = jnp.concatenate(bias_bars, axis=1) if read.anchored else None
    return tuple(source_bars), functools.reduce(jnp.add, queries_bar), bias_bar
