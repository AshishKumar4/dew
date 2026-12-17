"""A depth read's score and mixture of its sources in one pass over them (`mixed_sources`): each source's
row scored by a query against its normalized row, the scores' shares, and the sources weighed by them, each
source read once a pass on a GPU (`rows.column_walk`), where XLA's own lowering read every source a kernel a
term (a LoopRes read's 46 kernels, its traffic ten times the sources', row 17566).

A read's `kind`:

- `anchored`: the departure `Σ_s ((ω_s + β_s) alpha_s - ω_s) v_s` from the stream that gives each source
  the weight `starts` (`ω`), `alpha = n softmax_s(score_s)` over the sources it reads, `β` its bias, a row a
  source a table row (`attention_residuals.anchored_departure`);
- `mixture`: the softmax mixture replacing that stream, `Σ_s (softmax_s(score_s) - ω_s) v_s`;
- `softmax`: the softmax mixture `Σ_s softmax_s(score_s) u_s` (`attention_residuals.depth_attended`);
- `rectified`: `Σ_s relu(score_s + b_s) u_s`, `b` a bias a feature a source (`depth_rectified`);

`score_s = q · v_s rms(v_s) (/ √D) + q_known · k_s`, `q` the read's query rows weighed by `at`, `u_s` the
source (a `softmax` or `rectified` read's normalized row where `normalize_values`); a source a read does not
read (`valid` zero) is no term of it, its score minus infinity. Every value in float32; the sources'
cotangents in their dtype. On a mesh, each shard reads its own rows (`manual_map`), the tables whole on
each and their gradients summed over the shards."""

import dataclasses
import functools
from collections.abc import Iterator
from typing import NamedTuple

import jax
import jax.numpy as jnp

from dew.nn.derivatives import Realization, Statement, bind
from dew.nn.kernels import generation
from dew.nn.kernels.norm_swiglu import shard_spec
from dew.nn.kernels.templates import rows
from dew.nn.sharding import automatic_axes, manual_map

KINDS = ("anchored", "mixture", "softmax", "rectified")
"""The reads a call takes (`mixed_sources`' `kind`)."""


@dataclasses.dataclass(frozen=True)
class _Read:
    """A read's static facts: its kind, sources, query rows, width, row weights' period (`per`: rows a weight
    row serves), epsilon, whether its scores are over the root of the width, its mixture sums normalized
    sources, it returns the stream its starts weigh, and its sources lie stacked (`[R, n * D]`)."""

    kind: str
    n: int
    r: int
    width: int
    per: int
    eps: float
    scaled: bool
    normalize_values: bool
    stream: bool
    stacked: bool
    interpret: object = None

    @property
    def factor(self) -> float:
        return self.width ** -0.5 if self.scaled else 1.0

    @property
    def starts(self) -> bool:
        return self.kind in ("anchored", "mixture")


class _Operands(NamedTuple):
    sources: tuple
    at: jax.Array
    queries: jax.Array
    starts: jax.Array | None
    bias: jax.Array | None
    known: jax.Array | None
    valid: jax.Array | None


def mixed_sources(values, at, queries, *, kind: str, starts=None, bias=None, known=None, valid=None,
                  norm_eps: float, scaled: bool, normalize_values: bool = False, stream: bool = False,
                  axes=None, interpret=None) -> tuple[jax.Array, ...]:
    """A read's mixture of its sources (`KINDS`), float32 `[..., D]`, a tuple of it and, where `stream`,
    beside it the stream `Σ_s ω_s v_s` its starts weigh (the adapters' input), from the same pass.

    `values`: a tuple of `n` sources `[..., D]`, or one `[..., n, D]` holding them stacked. `at`: the read's
    row weights, `[r]` (every row's) or `[..., r]` over the sources' leading axes (a unit axis where a weight
    row serves every row along it, `pass_rules.over_streams`), read where a row is, never spread per row.
    `queries` `[r, D]`; `starts` `[n]` (`anchored`, `mixture`); `bias` `[r, n, D]` (`anchored`) or `[n, D]`
    (`rectified`); `known` `[r, n]`, each row's identity query against each source's key, weighed by `at`
    into the scores; `valid` `[n]`, one where the read reads a source, none of whose terms it takes where
    zero. `normalize_values` sums a `softmax` or a `rectified` read's sources at unit RMS; an `anchored` or
    a `mixture` read departs from the stream its sources sum to as they are. `axes`: the sources' logical
    axes (each source's, or the stacked one's), which place their rows on a mesh where an automatic axis
    splits them (`norm_swiglu.shard_spec`)."""
    if kind not in KINDS:
        raise ValueError(f"a read is one of {KINDS}, not {kind!r}")
    if (kind == "anchored") != (bias is not None and bias.ndim == 3) and kind != "rectified":
        raise ValueError("an anchored read takes a bias a row a source `[r, n, D]`, any other none")
    if kind == "rectified" and (bias is None or bias.ndim != 2):
        raise ValueError("a rectified read takes a bias a source `[n, D]`")
    if (kind in ("anchored", "mixture")) != (starts is not None):
        raise ValueError(f"a{'n' if kind[0] in 'aeiou' else ''} {kind} read takes starts only where it "
                         "departs from a stream")
    if normalize_values and kind in ("anchored", "mixture"):
        raise ValueError(f"a{'n' if kind[0] in 'aeiou' else ''} {kind} read departs from the stream its "
                         "sources sum to as they are: it normalizes none (`normalize_values`)")
    operands = (values, jnp.asarray(at), queries, *(None if each is None else jnp.asarray(each)
                                                    for each in (starts, bias, known, valid)))
    walked = interpret is not None or generation.backend() == "gpu"
    read = functools.partial(_mixed, kind=kind, eps=norm_eps, scaled=scaled,
                             normalize_values=normalize_values, stream=stream, interpret=interpret,
                             walked=walked)
    return _per_shard(read, operands, axes, 1 + stream) if walked else read(*operands)


def _per_shard(read, operands, axes, outputs: int) -> tuple:
    """`read(*operands)` on each shard's rows where an automatic mesh axis splits them (`manual_map`), as
    the sources' `axes` or their Explicit type place them (`shard_spec`), each table whole on every shard
    (its gradient summed over the shards, the map's transpose) and the row weights split as the rows where
    they hold a row's own, whole along a unit axis; refused where nothing states the rows' placement, or
    the placement splits a row (its sources or its width, which every sum of a row reads whole)."""
    if not automatic_axes():
        return read(*operands)
    values, at = operands[:2]
    first = values if not isinstance(values, tuple | list) else values[0]
    leading = first.ndim - (1 if isinstance(values, tuple | list) else 2)
    spec = shard_spec(axes, first)
    if spec is None:
        raise ValueError(f"a mesh splits a mixed read's sources {first.shape} that no logical axes or "
                         "explicit placement states")
    entries = (*spec, *(None,) * first.ndim)[:first.ndim]
    if any(entries[leading:]):
        raise ValueError(f"a mixed read's sources {first.shape} placed {spec} split a row: each shard reads "
                         "its rows whole")
    lead = entries[:leading]
    place = jax.sharding.PartitionSpec
    weighed = place() if at.ndim == 1 else place(*(
        entry if extent == first.shape[axis] else None
        for axis, (entry, extent) in enumerate(zip(lead, at.shape[:-1], strict=False))), None)
    rowed = place(*lead, *(None,) * (first.ndim - leading))
    out = place(*lead, None)
    return manual_map(read, (rowed, weighed, *(place(),) * 5), (out,) * outputs)(*operands)


def _mixed(values, at, queries, starts, bias, known, valid, *, kind: str, eps: float, scaled: bool,
           normalize_values: bool, stream: bool, interpret, walked: bool) -> tuple:
    """The read of a shard's (or a device's) operands: its walks (`_bound`) where `walked`, else its meaning
    (`_reference`); its outputs a tuple, each `[..., D]`."""
    stacked = not isinstance(values, tuple | list)
    lead = values.shape[:-2] if stacked else values[0].shape[:-1]
    width = values.shape[-1] if stacked else values[0].shape[-1]
    n = values.shape[-2] if stacked else len(values)
    size = _count(lead)
    sources = ((values.reshape(size, n * width),) if stacked
               else tuple(value.reshape(size, width) for value in values))
    wide = jnp.promote_types(sources[0].dtype, jnp.float32)
    weights, per = _row_weights(at.astype(wide), lead, queries.shape[0])
    read = _Read(kind, n, queries.shape[0], width, per, eps, scaled, normalize_values, stream, stacked,
                 interpret)
    # Every table in the sources' float32 or wider dtype (a float64 truth's own).
    operands = _Operands(sources, weights, queries.astype(wide),
                         None if starts is None else starts.astype(wide).reshape(1, n),
                         None if bias is None else bias.astype(wide).reshape(-1, width),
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


def _parts(read: _Read, sources: tuple) -> list[jax.Array]:
    """The read's sources `[R, D]` each."""
    if read.stacked:
        (whole,) = sources
        return [whole[:, s * read.width:(s + 1) * read.width] for s in range(read.n)]
    return list(sources)


def _shares(read: _Read, scores: jax.Array, valid: jax.Array | None) -> jax.Array:
    """Each row's shares of its sources' scores `[R, n]` (`_scores`', a source it does not read minus
    infinity): `anchored`'s `n softmax` over those it reads (its exponents over their mean), every other
    kind's softmax; a source it does not read none."""
    shares = jnp.exp(scores - jax.lax.stop_gradient(jnp.max(scores, axis=-1, keepdims=True)))
    total = jnp.sum(shares, axis=-1, keepdims=True)
    if read.kind == "anchored":
        count = read.n if valid is None else jnp.sum(valid)
        return shares / (total / count)
    return shares / total


def _scores(read: _Read, dots, squares, weights, known, valid) -> tuple[jax.Array, jax.Array]:
    """Each row's sources' scores `[R, n]` and their inverse root means of squares, from the sources' sums: a
    source the read does not read (`valid` zero) minus infinity, so no kind takes a term of it (no share of a
    softmax, a rectified weight of zero) nor any cotangent through it."""
    inverse = jax.lax.rsqrt(squares / read.width + read.eps)
    scores = dots * inverse * read.factor
    if known is not None:
        scores = scores + _expanded(read, weights @ known)
    if valid is not None:
        scores = jnp.where(valid[None, :] > 0, scores, -jnp.inf)
    return scores, inverse


def _reference(read: _Read, sources, weights, queries, starts, bias, known, valid):
    """The read on XLA's arithmetic, float32: a CPU's or a TPU's, and every test's measure."""
    values = [_wide(part) for part in _parts(read, sources)]
    query = _expanded(read, weights @ queries)
    squares = jnp.stack([jnp.sum(v * v, axis=-1) for v in values], axis=-1)
    dots = jnp.stack([jnp.sum(v * query, axis=-1) for v in values], axis=-1)
    scores, inverse = _scores(read, dots, squares, weights, known, valid)
    used = [v * inverse[:, s, None] for s, v in enumerate(values)] if read.normalize_values else values
    out = jnp.zeros_like(values[0])
    if read.kind == "rectified":
        for s, u in enumerate(used):
            out = out + jax.nn.relu(scores[:, s, None] + bias[s][None, :]) * u
        return (out,)
    shares = _shares(read, scores, valid)
    for s, u in enumerate(used):
        share = shares[:, s, None]
        if read.kind == "anchored":
            beta = _expanded(read, weights @ bias.reshape(read.r, read.n, read.width)[:, s])
            share = share * (starts[0, s] + beta) - starts[0, s]
        elif read.kind == "mixture":
            share = share - starts[0, s]
        out = out + share * u
    if not read.stream:
        return (out,)
    return out, _weighed(starts[0], values)


# -- the walked read: its forward and reverse, each column walks and a row's arithmetic between them --


def _flat(parts_read) -> list:
    return [tile for operand in parts_read for tile in operand]


def _weighed(weights_row, tiles) -> jax.Array:
    """A row's weights' sum of `tiles`, a tile a weight."""
    total = weights_row[0] * tiles[0]
    for weight, tile in zip(weights_row[1:], tiles[1:], strict=True):
        total = total + weight * tile
    return total


def _query(weights_row, tables) -> jax.Array:
    """A row's query tile: its weights' sum of the query rows' tiles."""
    return _weighed(weights_row, tables)


def _beta(read: _Read, weights_row, bias_tiles, s: int) -> jax.Array:
    """A row's bias tile of source `s`: its weights' sum of the bias rows' tiles."""
    return _weighed(weights_row, [bias_tiles[i * read.n + s] for i in range(read.r)])


def _sums(read: _Read, sources, rest: tuple, held: tuple, weights, queries, tables: tuple, count: int,
          terms, name: str) -> jax.Array:
    """Each row's sums `[R, count]` over its sources (`rows.column_walk`'s, summed along its column tiles):
    `terms(values, rest, held, weights_row, query, tables)`'s summands of a row's tiles, made one at a time
    as the walk sums each (an iterator): its sources' `values`, each of `rest` (`[R, D]` operands)'s tile,
    each of `held` (`[R, k]` values a row)'s values; its launch `mixed_<kind>_<name>`."""
    parts = (read.n,) if read.stacked else (1,) * read.n

    def body(parts_read, scalars, table_tiles):
        values = _flat(parts_read[:len(sources)])
        rest_tiles = [operand[0] for operand in parts_read[len(sources):]]
        weights_row = scalars[0]
        query = _query(weights_row, table_tiles[0])
        return (), terms(values, rest_tiles, scalars[1:], weights_row, query, table_tiles[1:]), ()

    walk = rows.ColumnWalk(rowed=(*parts, *(1 for _ in rest)), scalars=(read.r, *(h.shape[1] for h in held)),
                           tables=(read.r, *(t.shape[0] for t in tables)), outputs=(), sums=count,
                           accumulated=())
    _, sums, _ = rows.column_walk((*sources, *rest), (weights, *held), (queries, *tables), body, walk,
                                  width=read.width, name=f"mixed_{read.kind}_{name}",
                                  interpret=read.interpret)
    assert sums is not None  # a walk of `count` sums
    return jnp.sum(sums, axis=1)


def _squares_and_dots(values, query) -> Iterator[jax.Array]:
    yield from (v * v for v in values)
    yield from (v * query for v in values)


def _walked_forward(read: _Read, sources, weights, queries, starts, bias, known, valid):
    sums = _sums(read, sources, (), (), weights, queries, (), 2 * read.n,
                 lambda values, rest, held, weights_row, query, tables: _squares_and_dots(values, query),
                 "sums")
    squares, dots = sums[:, :read.n], sums[:, read.n:]
    scores, inverse = _scores(read, dots, squares, weights, known, valid)
    if read.kind == "rectified":
        row = jnp.concatenate([scores, inverse], axis=-1)
    else:
        shares = _shares(read, scores, valid)
        row = shares * inverse if read.kind == "softmax" and read.normalize_values else shares
    tables = (bias,) if read.kind in ("anchored", "rectified") else ()
    held = (weights, row, *(() if starts is None else (starts,)))

    def body(parts_read, scalars, table_tiles):
        values = _flat(parts_read)
        weights_row, per_row = scalars[0], scalars[1]
        omega = scalars[2] if starts is not None else (0.0,) * read.n
        out = 0.0
        for s, v in enumerate(values):
            if read.kind == "rectified":
                u = v * per_row[read.n + s] if read.normalize_values else v
                out = out + jnp.maximum(per_row[s] + table_tiles[0][s], 0.0) * u
                continue
            if read.kind == "anchored":
                coefficient = per_row[s] * (omega[s] + _beta(read, weights_row, table_tiles[0], s)) - omega[s]
            elif read.kind == "mixture":
                coefficient = per_row[s] - omega[s]
            else:
                coefficient = per_row[s]
            out = out + coefficient * v
        if read.stream:
            return ((out,), (sum(omega[s] * v for s, v in enumerate(values)),)), (), ()
        return ((out,),), (), ()

    parts = (read.n,) if read.stacked else (1,) * read.n
    outputs = ((1, jnp.float32),) * (2 if read.stream else 1)
    counts = (read.r, row.shape[1], *(() if starts is None else (read.n,)))
    walk = rows.ColumnWalk(rowed=parts, scalars=counts, tables=tuple(t.shape[0] for t in tables),
                           outputs=outputs, sums=0, accumulated=())
    mixed, _, _ = rows.column_walk(sources, held, tables, body, walk, width=read.width,
                                   name=f"mixed_{read.kind}", interpret=read.interpret)
    return mixed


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
    anchored = read.kind == "anchored"

    def terms(values, rest, held, weights_row, query, tables):
        yield from _squares_and_dots(values, query)
        yield from (v * rest[0] for v in values)
        if anchored:
            yield from (_beta(read, weights_row, tables[0], s) * v * rest[0] for s, v in enumerate(values))
        if stream_bar is not None:
            yield from (v * rest[1] for v in values)

    count = n * (3 + anchored + (stream_bar is not None))
    sums = _sums(read, sources, rests, (), weights, queries, (bias,) if anchored else (), count, terms,
                 "reverse_sums")
    squares, dots, against = sums[:, :n], sums[:, n:2 * n], sums[:, 2 * n:3 * n]
    biased = sums[:, 3 * n:4 * n] if anchored else None
    streamed = sums[:, (3 + anchored) * n:] if stream_bar is not None else 0.0
    scores, inverse = _scores(read, dots, squares, weights, known, valid)
    omega_bar = None
    if read.kind == "rectified":
        rectified = _rectified_sums(read, sources, scores, inverse, bias, mixed_bar, weights, queries)
        score_bar, inverse_extra = rectified[:, :n], rectified[:, n:] if read.normalize_values else 0.0
        coefficient = jnp.concatenate([scores, inverse], axis=-1)
    else:
        shares = _shares(read, scores, valid)
        if anchored:
            gained = starts * against + biased
            omega_bar = (shares - 1.0) * against + streamed
            coefficient = shares
        elif read.kind == "mixture":
            gained = against
            omega_bar = -against + streamed
            coefficient = shares - starts
        else:
            gained = against * inverse if read.normalize_values else against
            coefficient = shares * inverse if read.normalize_values else shares
        mean = jnp.sum(shares * gained, axis=-1, keepdims=True) / jnp.sum(shares, axis=-1, keepdims=True)
        score_bar = shares * (gained - mean)
        inverse_extra = shares * against if read.kind == "softmax" and read.normalize_values else 0.0
    if valid is not None:
        score_bar = jnp.where(valid[None, :] > 0, score_bar, 0.0)
    scaled_bar = score_bar * read.factor
    dot_bar = scaled_bar * inverse
    inverse_bar = scaled_bar * dots + inverse_extra
    rooted = -inverse_bar * inverse ** 3 / read.width
    known_bar = None if known is None else weights.T @ score_bar.reshape(-1, read.per, n).sum(axis=1)
    starts_bar = None if omega_bar is None else jnp.sum(omega_bar, axis=0).reshape(1, n)
    source_bars, queries_bar, bias_bar = _reverse_walk(read, sources, weights, queries, starts, bias, rests,
                                                       coefficient, dot_bar, rooted)
    return (source_bars, jnp.zeros_like(weights), queries_bar, starts_bar, bias_bar, known_bar,
            None if valid is None else jnp.zeros_like(valid))


def _rectified_sums(read: _Read, sources, scores, inverse, bias, mixed_bar, weights, queries) -> jax.Array:
    """A rectified read's reverse sums a row `[R, n or 2n]`: each source's score's cotangent (its active
    features' sum of the mixed cotangent against its summed row) and, where it sums normalized rows, the
    cotangent of its inverse root mean square (its weights' sum against its raw row)."""
    n = read.n
    held = (jnp.concatenate([scores, inverse], axis=-1),)

    def terms(values, rest, held_rows, weights_row, query, tables):
        (row,) = held_rows
        for s, v in enumerate(values):
            u = v * row[n + s] if read.normalize_values else v
            yield jnp.where(row[s] + tables[0][s] > 0, u * rest[0], 0.0)
        if read.normalize_values:
            yield from (jnp.maximum(row[s] + tables[0][s], 0.0) * v * rest[0] for s, v in enumerate(values))

    count = n * (2 if read.normalize_values else 1)
    return _sums(read, sources, (mixed_bar,), held, weights, queries, (bias,), count, terms, "reverse_masks")


def _reverse_walk(read: _Read, sources, weights, queries, starts, bias, rests, coefficient, dot_bar, rooted):
    """Each source's cotangent, in its dtype, and the queries' and bias's, from a row's coefficients: its
    mixed cotangent's coefficient a source (`coefficient`, a rectified read's scores and inverse roots), its
    dot's cotangent (`dot_bar`) and its square sum's over the root (`rooted`)."""
    n, anchored, rectified = read.n, read.kind == "anchored", read.kind == "rectified"
    row = jnp.concatenate([coefficient, dot_bar, rooted], axis=-1)
    span = coefficient.shape[1]
    held = (weights, row, *(() if starts is None else (starts,)))
    tables = (queries, *((bias,) if anchored or rectified else ()))
    stream = len(rests) > 1

    def body(parts_read, scalars, table_tiles):
        values = _flat(parts_read[:len(sources)])
        out_bar = parts_read[len(sources)][0]
        stream_bar = parts_read[len(sources) + 1][0] if stream else None
        weights_row, per_row = scalars[0], scalars[1]
        omega = scalars[2] if starts is not None else (0.0,) * read.n
        query = _query(weights_row, table_tiles[0])
        bars, query_bar, bias_contributions = [], 0.0, []
        for s, v in enumerate(values):
            coefficient_s, dot_s, rooted_s = per_row[s], per_row[span + s], per_row[span + n + s]
            if anchored:
                beta = _beta(read, weights_row, table_tiles[1], s)
                term = (coefficient_s * (omega[s] + beta) - omega[s]) * out_bar
                bias_contributions.append(coefficient_s * v * out_bar)
            elif rectified:
                pre = coefficient_s + table_tiles[1][s]
                scale = per_row[n + s] if read.normalize_values else 1.0
                term = jnp.maximum(pre, 0.0) * scale * out_bar
                bias_contributions.append(jnp.where(pre > 0, v * scale * out_bar, 0.0))
            else:
                term = coefficient_s * out_bar
            if stream_bar is not None:
                term = term + omega[s] * stream_bar
            bars.append(term + dot_s * query + rooted_s * v)
            query_bar = query_bar + dot_s * v
        def contributions():
            # Each made as the walk adds it to its accumulator: none held beside the others.
            yield from (weights_row[i] * query_bar for i in range(read.r))
            if anchored:
                yield from (weights_row[i] * bias_contributions[s] for i in range(read.r) for s in range(n))
            elif rectified:
                yield from bias_contributions

        outs = (tuple(bars),) if read.stacked else tuple((bar,) for bar in bars)
        return outs, (), contributions()

    parts = (n,) if read.stacked else (1,) * n
    dtypes = ((n, sources[0].dtype),) if read.stacked else tuple((1, source.dtype) for source in sources)
    accumulated = (read.r, *((read.r * n,) if anchored else (n,) if rectified else ()))
    walk = rows.ColumnWalk(rowed=(*parts, *(1 for _ in rests)),
                           scalars=(read.r, row.shape[1], *(() if starts is None else (n,))),
                           tables=tuple(t.shape[0] for t in tables), outputs=dtypes, sums=0,
                           accumulated=accumulated)
    source_bars, _, partials = rows.column_walk((*sources, *rests), held, tables, body, walk,
                                                width=read.width, name=f"mixed_{read.kind}_reverse",
                                                interpret=read.interpret)
    queries_bar = jnp.sum(partials[0], axis=0)
    bias_bar = jnp.sum(partials[1], axis=0) if len(partials) > 1 else None
    return source_bars, queries_bar, bias_bar


