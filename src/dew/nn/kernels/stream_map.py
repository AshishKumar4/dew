"""The reverse of a hyper-connection's map of its streams (`hyper_connections.stream_mixes`' product, `mixes =
inverse * (flat @ table.T)`): each token's streams' cotangent and the map's gradient in one pass over the
streams (`mixes_reverse`), where XLA's own reverse wrote the flattened streams' cotangent in fp32 (a
`[tokens, parts * width]` product) and read the streams again for the map's gradient.

A token's cotangent of its mixes `dM` (`[mixes]`) reaches its flattened streams through the product and its
inverse deviation alike: `scaled = dM * inverse` and `coeff = -inverse^3 (dM . P) / (parts * width)`, `P` its
mixes before the inverse, both the caller's (a token's few values), so

    dstreams = scaled @ table + coeff * streams,    dtable = scaled.T @ streams,

column walks of the streams (`rows.column_walk`, `_plan`): a token's tiles and its scalars, the table's rows
a column tile read once a program and its gradient's rows summed in its registers across the program's
tokens. One walk makes both where a share of the parts holds its table and gradient rows in a thread's
registers (four streams' 24 mixes); else the cotangent and the gradient walk apart, each over its mixes a
share at a time as `mixed_sources` walks its table rows: the cotangent's shares in turn, each adding its
mixes' terms to the fp32 sum of the shares before it (the first the coefficient's term, the last rounding
once), and the gradient's, each its own mixes' rows. The streams' parts are a program's share at a time
within a walk (`ColumnWalk.groups`: each part's terms its own)."""

import dataclasses
import functools
import math

import jax
import jax.numpy as jnp

from dew.mesh import explicit_placement
from dew.nn.kernels import generation
from dew.nn.kernels.norm_swiglu import whole_rows
from dew.nn.kernels.templates import rows
from dew.nn.precision import float32_dot_general
from dew.nn.sharding import automatic_axes, explicit_spec, manual_map, typed_mesh, whole_spec


def mixes_reverse(streams, scaled, coeff, table, *, dtype=None, axes=None, gradient: bool = True,
                  interpret=None) -> tuple[jax.Array, jax.Array | None]:
    """`(dstreams, dtable)`: the streams' cotangent `[..., parts, width]` in `dtype` (the streams' own where
    None), rounded once, and the map's gradient `[mixes, parts * width]` in fp32, summed over every token (a
    mesh's shards' too); None without `gradient` (a frozen map's, or a reverse taken along the streams
    alone), whose walks then plan none of its sums, partial rows or writes (`_plan`).

    `streams` `[..., parts, width]`; `scaled` `[..., mixes]` and `coeff` `[...]` a token's (the module
    docstring's); `table` `[mixes, parts * width]`. On a GPU its walks (`_plan`), elsewhere XLA's arithmetic
    of the same. On a mesh, the context's or, outside any, the one the streams' type places them on, each
    shard walks its whole rows, those the streams' logical `axes` and their own placement place
    (`norm_swiglu.whole_rows`); the streams' cotangent placed as the streams are, the gradient whole. XLA's
    arithmetic runs over the mesh as it is (`_arithmetic`)."""
    parts, width = streams.shape[-2:]
    out = jnp.dtype(streams.dtype if dtype is None else dtype)
    walked = interpret is not None or generation.backend() == "gpu"
    reverse = functools.partial(_reverse, parts=parts, width=width, out=out, walked=walked,
                                gradient=gradient, interpret=interpret)
    if not walked:
        return reverse(streams, scaled, coeff, table)
    # The context's mesh, else the one the streams' type places them on (`sharding.typed_mesh`).
    with typed_mesh(streams):
        if not automatic_axes():
            return reverse(streams, scaled, coeff, table)
        return _per_shard(reverse, (streams, scaled, coeff, table), axes, gradient)


def _per_shard(reverse, operands, axes, gradient: bool) -> tuple[jax.Array, jax.Array | None]:
    """`reverse` on each shard's whole rows (`norm_swiglu.whole_rows` of the streams: a split of their parts
    or features moved onto their rows; the scalars placed as their rows, the table whole), the map's gradient
    (where `gradient`) summed over the shards in the map, the streams' cotangent placed back as the streams
    were."""
    streams, scaled, coeff, table = operands
    given = explicit_spec(streams)
    streams, entries, _ = whole_rows(streams, axes, 2)
    place = jax.sharding.PartitionSpec
    split = tuple(axis for entry in entries if entry
                  for axis in ((entry,) if isinstance(entry, str) else entry))

    def local(streams, scaled, coeff, table):
        dstreams, dtable = reverse(streams, scaled, coeff, table)
        if dtable is None:
            return (dstreams,)
        return dstreams, jax.lax.psum(dtable, split) if split else dtable

    rowed = place(*entries, None, None)
    specs = (rowed, place(*entries, None), place(*entries), place())
    dstreams, *summed = manual_map(local, specs, (rowed, place()) if gradient else (rowed,))(
        streams, scaled, coeff, table)
    dtable = summed[0] if summed else None
    return (dstreams if given is None else jax.sharding.reshard(dstreams, given)), dtable


def _reverse(streams, scaled, coeff, table, *, parts: int, width: int, out, walked: bool, gradient: bool,
             interpret) -> tuple[jax.Array, jax.Array | None]:
    """`mixes_reverse` on one shard's tokens: its walk where `walked`, else XLA's arithmetic
    (`_arithmetic`)."""
    if not walked:
        return _arithmetic(streams, scaled, coeff, table, out=out, gradient=gradient)
    lead = streams.shape[:-2]
    count = 1
    for extent in lead:
        count *= extent
    mixes = table.shape[0]
    flat = streams.reshape(count, parts * width)
    scaled = scaled.reshape(count, mixes).astype(jnp.float32)
    coeff = coeff.reshape(count, 1).astype(jnp.float32)
    table = table.astype(jnp.float32)
    dstreams, dtable = _walked(flat, scaled, coeff, table, parts=parts, width=width, out=out,
                               gradient=gradient, interpret=interpret)
    return dstreams.reshape(*lead, parts, width), dtable


def _arithmetic(streams, scaled, coeff, table, *, out, gradient: bool) -> tuple[jax.Array, jax.Array | None]:
    """`mixes_reverse` in XLA's arithmetic, its tokens' leading axes kept as the mesh places them (no merge of
    them, which JAX refuses of an Explicit split's, whichever of the streams and their cotangents' scalars
    it splits): each token's cotangent its weights' product with the map over its mixes alone, plus its
    coefficient's term, placed as the streams are; the map's gradient a contraction over every leading
    axis, which `float32_dot_general` places where the mesh splits them on both sides, whole (as the
    table, wherever an Explicit axis splits it or the streams' features: `whole_spec`)."""
    lead = tuple(range(streams.ndim - 2))
    mixes, (parts, width) = table.shape[0], streams.shape[-2:]
    wide, weights = streams.astype(jnp.float32), scaled.astype(jnp.float32)
    table = jax.lax.reshape(table.astype(jnp.float32), (mixes, parts, width),
                            out_sharding=whole_spec(table, 3))
    mapped = float32_dot_general(weights, table, (((len(lead),), (0,)), ((), ())))
    dstreams = (mapped + coeff.astype(jnp.float32)[..., None, None] * wide).astype(out)
    if (placed := explicit_placement(jax.typeof(streams))) is not None:
        dstreams = jax.sharding.reshard(dstreams, placed)
    if not gradient:
        return dstreams, None
    dtable = float32_dot_general(weights, wide, ((lead, lead), ((), ())))
    return dstreams, jax.lax.reshape(dtable, (mixes, parts * width), out_sharding=whole_spec(dtable, 2))


def _walked(flat, scaled, coeff, table, *, parts: int, width: int, out, gradient: bool, interpret
            ) -> tuple[jax.Array, jax.Array | None]:
    """The reverse's column walks in turn (`_plan`), each its mixes' table rows `[parts * mixes, width]`
    part-major (a part's rows a program's share's): a cotangent pass adds its mixes' terms to the shares'
    fp32 sum before it (`chained`), the first the coefficient's term, the last rounding to `out`; a gradient
    pass (where `gradient`) sums its mixes' rows of the map's gradient."""
    mixes = table.shape[0]
    cotangent, gradients = None, {}
    for walk in _plan(parts, mixes, out, gradient):
        count, taken = len(walk.mixes), slice(walk.mixes.start, walk.mixes.stop)
        # Row `p * count + k` the pass's `k`th mix's at part `p`'s columns: a part's rows one share's.
        laid = table[taken].reshape(count, parts, width).transpose(1, 0, 2).reshape(parts * count, width)

        def body(parts_read, values, table_tiles, walk=walk, count=count):
            streams, *prior = parts_read
            scaled_row, *coeff_row = values
            made = ()
            if walk.cotangent:
                made = (tuple(functools.reduce(jnp.add, [
                    *(scaled_row[k] * table_tiles[0][j * count + k] for k in range(count)),
                    *((coeff_row[0][0] * stream,) if walk.first else ()),
                    *((prior[0][j],) if walk.chained else ())]) for j, stream in enumerate(streams)),)

            def contributions():
                # Each made as the walk adds it to its accumulator: none held beside the others.
                for stream in streams:
                    yield from (scaled_row[k] * stream for k in range(count))

            return made, (), contributions() if walk.gradient else ()

        made, _, summed = rows.column_walk(
            (flat, *((cotangent,) if walk.chained else ())),
            (scaled[:, taken], *((coeff,) if walk.cotangent and walk.first else ())),
            (laid,) if walk.cotangent else (), body, walk.columns(parts, out), width=width,
            name="stream_map_reverse" if walk.cotangent else "stream_map_gradient", interpret=interpret)
        cotangent = made[0] if walk.cotangent else cotangent
        if walk.gradient:
            rows_of = jnp.sum(summed[0], axis=0).reshape(parts, count, width).transpose(1, 0, 2)
            gradients[walk.mixes.start] = rows_of.reshape(count, parts * width)
    assert cotangent is not None  # every plan writes the cotangent (`_plan`)
    if not gradient:
        return cotangent, None
    return cotangent, jnp.concatenate([gradients[start] for start in sorted(gradients)], axis=0)


@dataclasses.dataclass(frozen=True)
class _Pass:
    """One walk of a map's reverse (`_plan`): its `mixes`, whether it writes the streams' cotangent of them
    (`cotangent`: their table rows held, its `first` pass adding the coefficient's term, its `last` rounding
    to the cotangent's dtype, every other pass's fp32) and sums their rows of the map's gradient
    (`gradient`), its parts in `groups` shares."""

    mixes: range
    cotangent: bool
    gradient: bool
    first: bool = True
    last: bool = True
    groups: int = 1

    @property
    def chained(self) -> bool:
        """Whether the pass adds the fp32 sum of the cotangent's passes before it."""
        return self.cotangent and not self.first

    def columns(self, parts: int, out) -> rows.ColumnWalk:
        count = len(self.mixes)
        return rows.ColumnWalk(
            rowed=(parts, parts) if self.chained else (parts,),
            scalars=(count, 1) if self.cotangent and self.first else (count,),
            tables=(parts * count,) if self.cotangent else (),
            outputs=((parts, out if self.last else jnp.float32),) if self.cotangent else (), sums=0,
            accumulated=(parts * count,) if self.gradient else (), groups=self.groups)


def _plan(parts: int, mixes: int, out=jnp.float32, gradient: bool = True) -> tuple[_Pass, ...]:
    """The reverse's passes, each at the fewest shares of the parts (a divisor of them) whose tiles a
    thread's registers hold at its narrowest tile (`rows.column_tiles`): one pass making both where its
    every mix fits (four streams' 24 mixes); else the cotangent's passes and the gradient's, each over the
    most mixes a pass of one part holds (eight streams' 80 mixes a pass each), split evenly where they are
    fewer than the mixes (`HyperConnections(hc_mult=10)`'s 120, two passes each). Without `gradient`, the
    cotangent's alone: no pass holds a gradient row, sums one or writes one."""
    budget = rows.column_tiles()

    def fewest(walk: _Pass) -> _Pass | None:
        return next((shared for groups in range(1, parts + 1) if parts % groups == 0
                     for shared in (dataclasses.replace(walk, groups=groups),)
                     if shared.columns(parts, out).live <= budget), None)

    if (both := fewest(_Pass(range(mixes), cotangent=True, gradient=gradient))) is not None:
        return (both,)

    def passes(cotangent: bool) -> list[_Pass]:
        def one_part(count: int) -> bool:
            # A first and a chained pass of one part each: the coefficient's register or the sum's tile.
            alike = (_Pass(range(count), cotangent, not cotangent, first=first, groups=parts)
                     for first in (True, False))
            return all(walk.columns(parts, out).live <= budget for walk in alike)

        most = next(count for count in range(mixes, 0, -1) if one_part(count))
        shares = math.ceil(mixes / most)
        size = math.ceil(mixes / shares)
        starts = range(0, mixes, size)
        found = []
        for start in starts:
            walk = fewest(_Pass(range(start, min(start + size, mixes)), cotangent, not cotangent,
                                first=start == 0, last=start == starts[-1]))
            assert walk is not None  # it holds one part's at least (`one_part`)
            found.append(walk)
        return found

    return (*passes(cotangent=True), *(passes(cotangent=False) if gradient else ()))
