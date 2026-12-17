"""The reverse of a hyper-connection's map of its streams (`hyper_connections.stream_mixes`' product, `mixes =
inverse * (flat @ table.T)`): each token's streams' cotangent and the map's gradient in one pass over the
streams (`mixes_reverse`), where XLA's own reverse wrote the flattened streams' cotangent in fp32 (a
`[tokens, parts * width]` product) and read the streams again for the map's gradient.

A token's cotangent of its mixes `dM` (`[mixes]`) reaches its flattened streams through the product and its
inverse deviation alike: `scaled = dM * inverse` and `coeff = -inverse^3 (dM . P) / (parts * width)`, `P` its
mixes before the inverse, both the caller's (a token's few values), so

    dstreams = scaled @ table + coeff * streams,    dtable = scaled.T @ streams,

one column walk of the streams (`rows.column_walk`): a token's tiles and its scalars, the table's rows a
column tile read once a program and its gradient's rows summed in its registers across the program's tokens;
the streams' parts a program's share at a time where a part's table rows and gradient rows past them fill a
thread's registers (`ColumnWalk.groups`: each part's terms its own)."""

import functools

import jax
import jax.numpy as jnp

from dew.nn.kernels import generation
from dew.nn.kernels.norm_swiglu import whole_rows
from dew.nn.kernels.templates import rows
from dew.nn.precision import float32_matmul
from dew.nn.sharding import automatic_axes, explicit_spec, manual_map


def mixes_reverse(streams, scaled, coeff, table, *, dtype=None, axes=None, interpret=None
                  ) -> tuple[jax.Array, jax.Array]:
    """`(dstreams, dtable)`: the streams' cotangent `[..., parts, width]` in `dtype` (the streams' own where
    None), rounded once, and the map's gradient `[mixes, parts * width]` in fp32, summed over every token (a
    mesh's shards' too).

    `streams` `[..., parts, width]`; `scaled` `[..., mixes]` and `coeff` `[...]` a token's (the module
    docstring's); `table` `[mixes, parts * width]`. On a GPU one launch (`rows.column_walk`) where its walk
    fits (`fits`), elsewhere XLA's arithmetic of the same. `axes`, the streams' logical axes, which place
    each shard's whole rows where a mesh splits them (`norm_swiglu.whole_rows`)."""
    *lead, parts, width = streams.shape
    out = jnp.dtype(streams.dtype if dtype is None else dtype)
    walked = interpret is not None or generation.backend() == "gpu"
    if walked and not fits(parts, table.shape[0]):
        raise ValueError(f"a map's reverse of {table.shape[0]} mixes holds more tiles than a thread's "
                         "registers a part at a time (`fits`)")
    reverse = functools.partial(_reverse, parts=parts, width=width, out=out, walked=walked,
                                interpret=interpret)
    if not walked or not automatic_axes():
        return reverse(streams, scaled, coeff, table)
    return _per_shard(reverse, (streams, scaled, coeff, table), axes)


def fits(parts: int, mixes: int) -> bool:
    """Whether a map's reverse of `parts` streams and `mixes` mixes walks on a GPU: some share of its parts
    holds its tiles in a thread's registers (`_groups`)."""
    return _groups(parts, mixes) is not None


def _per_shard(reverse, operands, axes) -> tuple[jax.Array, jax.Array]:
    """`reverse` on each shard's whole rows (`norm_swiglu.whole_rows` of the streams: a split of their parts
    or features moved onto their rows; the scalars placed as their rows, the table whole), the map's gradient
    summed over the shards in the map, the streams' cotangent placed back as the streams were."""
    streams, scaled, coeff, table = operands
    given = explicit_spec(streams)
    streams, lead, _ = whole_rows(streams, axes, 2)
    place = jax.sharding.PartitionSpec
    split = tuple(axis for entry in lead if entry
                  for axis in ((entry,) if isinstance(entry, str) else entry))

    def local(streams, scaled, coeff, table):
        dstreams, dtable = reverse(streams, scaled, coeff, table)
        return dstreams, jax.lax.psum(dtable, split) if split else dtable

    rowed = place(*lead, None, None)
    specs = (rowed, place(*lead, None), place(*lead), place())
    dstreams, dtable = manual_map(local, specs, (rowed, place()))(streams, scaled, coeff, table)
    return (dstreams if given is None else jax.sharding.reshard(dstreams, given)), dtable


def _reverse(streams, scaled, coeff, table, *, parts: int, width: int, out, walked: bool, interpret
             ) -> tuple[jax.Array, jax.Array]:
    """`mixes_reverse` on one shard's tokens: its walk where `walked`, else XLA's arithmetic."""
    lead = streams.shape[:-2]
    count = 1
    for extent in lead:
        count *= extent
    mixes = table.shape[0]
    flat = streams.reshape(count, parts * width)
    scaled = scaled.reshape(count, mixes).astype(jnp.float32)
    coeff = coeff.reshape(count, 1).astype(jnp.float32)
    table = table.astype(jnp.float32)
    if not walked:
        wide = flat.astype(jnp.float32)
        dstreams = (float32_matmul(scaled, table) + coeff * wide).astype(out)
        return dstreams.reshape(*lead, parts, width), float32_matmul(scaled.T, wide)
    dstreams, dtable = _walked(flat, scaled, coeff, table, parts=parts, width=width, out=out,
                               interpret=interpret)
    return dstreams.reshape(*lead, parts, width), dtable


def _walked(flat, scaled, coeff, table, *, parts: int, width: int, out, interpret):
    """The reverse's column walk: a token's streams read a part's tile each, the table's rows `[parts * mixes,
    width]` part-major (a part's rows a program's share's), the streams' cotangent written and the table's
    gradient summed a program each, its parts a share at a time where they fill a thread's registers."""
    mixes = table.shape[0]
    # Row `p * mixes + k` the map's row `k` at part `p`'s columns: a part's rows one share's.
    laid = table.reshape(mixes, parts, width).transpose(1, 0, 2).reshape(parts * mixes, width)
    groups = _groups(parts, mixes)
    assert groups is not None  # `mixes_reverse` asked `fits` first
    walk = _walk(parts, mixes, groups, out)

    def body(parts_read, values, table_tiles):
        (streams,), (scaled_row, (coeff_row,)) = parts_read, values
        outs = tuple(functools.reduce(jnp.add, (scaled_row[k] * table_tiles[0][j * mixes + k]
                                                for k in range(mixes))) + coeff_row * stream
                     for j, stream in enumerate(streams))

        def contributions():
            # Each made as the walk adds it to its accumulator: none held beside the others.
            for stream in streams:
                yield from (scaled_row[k] * stream for k in range(mixes))

        return (outs,), (), contributions()

    (dstreams,), _, (partials,) = rows.column_walk((flat,), (scaled, coeff), (laid,), body, walk, width=width,
                                                   name="stream_map_reverse", interpret=interpret)
    dtable = jnp.sum(partials, axis=0).reshape(parts, mixes, width).transpose(1, 0, 2)
    return dstreams, dtable.reshape(mixes, parts * width)


def _walk(parts: int, mixes: int, groups: int, out=jnp.float32) -> rows.ColumnWalk:
    """The reverse's walk of `parts` streams and `mixes` mixes, its parts `groups` shares."""
    return rows.ColumnWalk(rowed=(parts,), scalars=(mixes, 1), tables=(parts * mixes,),
                           outputs=((parts, out),), sums=0, accumulated=(parts * mixes,), groups=groups)


def _groups(parts: int, mixes: int) -> int | None:
    """The fewest shares of the parts (a divisor of them) whose walk (`_walk`) holds its tiles in a thread's
    registers at its narrowest tile (`rows.column_tiles`); None where not even a part's does."""
    budget = rows.column_tiles()
    return next((groups for groups in range(1, parts + 1)
                 if parts % groups == 0 and _walk(parts, mixes, groups).live <= budget), None)
