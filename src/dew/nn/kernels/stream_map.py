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
from collections.abc import Callable, Sequence

import jax
import jax.numpy as jnp
from jax._src.interpreters import partial_eval
from jax.core import eval_jaxpr

from dew.mesh import explicit_placement
from dew.nn.kernels import formed_rows, generation
from dew.nn.kernels.norm_swiglu import whole_rows
from dew.nn.kernels.templates import rows
from dew.nn.precision import float32_dot_general
from dew.nn.sharding import (
    automatic_axes,
    explicit_spec,
    manual_map,
    reduced_by,
    sums_first,
    typed_mesh,
    whole_spec,
)


@sums_first
def mixes_reverse(streams, scaled, coeff, table, *, dtype=None, axes=None, gradient: bool = True,
                  interpret=None) -> tuple[jax.Array, jax.Array | None]:
    """`(dstreams, dtable)`: the streams' cotangent `[..., parts, width]` in `dtype` (the streams' own where
    None), rounded once, and the map's gradient `[mixes, parts * width]` in fp32, summed over every token (a
    mesh's shards' too); None without `gradient` (a frozen map's, or a reverse taken along the streams
    alone), whose walks then plan none of its sums, partial rows or writes (`_plan`).

    `streams` `[..., parts, width]`; `scaled` `[..., mixes]` and `coeff` `[...]` a token's (the module
    docstring's); `table` `[mixes, parts * width]`. On a GPU with a supported row backend
    (`rows.has_gpu_backend`), its walks (`_plan`), elsewhere XLA's arithmetic of the same. On a mesh, the
    context's or, outside any, the one the streams' type places them on, each shard walks its whole rows,
    those the streams' logical `axes` and their own placement place (`norm_swiglu.whole_rows`); the streams'
    cotangent placed as the streams are, the gradient whole. XLA's arithmetic runs over the mesh as it is
    (`_arithmetic`)."""
    parts, width = streams.shape[-2:]
    out = jnp.dtype(streams.dtype if dtype is None else dtype)
    walked = interpret is not None or (generation.backend() == "gpu" and rows.has_gpu_backend())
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
    # The rows' operands and the streams' cotangent `reduced` as the rows' types all are, on the map and
    # placed back alike (`sharding.reduced_by`).
    reduced = reduced_by(streams, scaled, coeff)
    streams, entries, _ = whole_rows(streams, axes, 2)
    place = functools.partial(jax.sharding.PartitionSpec, reduced=reduced)
    split = tuple(axis for entry in entries if entry
                  for axis in ((entry,) if isinstance(entry, str) else entry))

    def local(streams, scaled, coeff, table):
        dstreams, dtable = reverse(streams, scaled, coeff, table)
        if dtable is None:
            return (dstreams,)
        return dstreams, jax.lax.psum(dtable, split) if split else dtable

    rowed, whole = place(*entries, None, None), jax.sharding.PartitionSpec()
    specs = (rowed, place(*entries, None), place(*entries), whole)
    dstreams, *summed = manual_map(local, specs, (rowed, whole) if gradient else (rowed,))(
        streams, scaled, coeff, table)
    dtable = summed[0] if summed else None
    return (dstreams if given is None else jax.sharding.reshard(dstreams, jax.sharding.NamedSharding(
        given.mesh, given.spec.update(reduced=reduced)))), dtable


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


def fewest_groups(parts: int, walk_of: Callable[[int], rows.ColumnWalk], budget: int) -> int | None:
    """Fewest divisor `groups` of `parts` whose `walk_of(groups).live` fits `budget`, or None."""
    return next((groups for groups in range(1, parts + 1)
                 if parts % groups == 0 and walk_of(groups).live <= budget), None)


def bounded_mix_ranges(mixes: int, fits: Callable[[int], bool], *, start: int = 0) -> list[range]:
    """Split `mixes` (starting at `start`) evenly into the fewest contiguous ranges whose size satisfies
    `fits` (shared by `mixes_forward` and `_plan`, row 17784)."""
    most = next((count for count in range(mixes, 0, -1) if fits(count)), 1)
    shares = math.ceil(mixes / most)
    size = math.ceil(mixes / shares)
    return [range(start + offset, start + min(offset + size, mixes)) for offset in range(0, mixes, size)]


def _slice_cols(array: jax.Array, cols: tuple[int, ...]) -> jax.Array:
    """Slice `cols` along axis 1, using a contiguous slice when `cols` is a range to avoid a gather."""
    if cols == tuple(range(array.shape[1])):
        return array
    if cols == tuple(range(cols[0], cols[-1] + 1)):
        return array[:, cols[0]:cols[-1] + 1]
    return array[:, jnp.asarray(cols, jnp.int32)]


@dataclasses.dataclass(frozen=True)
class SlicePlan:
    """Verified DCE write plan for output slice `[lo, hi)` of a wide `formed_statistics` hook."""

    lo: int
    hi: int
    used: tuple[bool, ...]
    rowed_spec: tuple[tuple[int, tuple[int, ...]], ...]
    scalar_spec: tuple[tuple[int, tuple[int, ...]], ...]

    def walk(self, out, width: int | None = None) -> rows.ColumnWalk:
        return rows.ColumnWalk(
            rowed=tuple(len(cols) for _, cols in self.rowed_spec),
            scalars=tuple(len(cols) for _, cols in self.scalar_spec),
            tables=(), outputs=((self.hi - self.lo, out),), sums=1, accumulated=(), width=width)


@dataclasses.dataclass(frozen=True)
class WritePlan:
    """Verified hardware-budget write plan carried from `WRITTEN` route admission to `statistics_walk`:
    empty `slices` means the whole write fits without DCE; non-empty `slices` gives each verified slice."""

    slices: tuple[SlicePlan, ...] = ()


def _whole_write_walk(kinds: Sequence[str], parts: int, out, mixes: int = 0,
                      width: int | None = None) -> rows.ColumnWalk:
    """`ColumnWalk` for a whole-write `formed_statistics` launch with `mixes` fused table rows."""
    rowed_parts = tuple(parts if kind == "rows" else 1 for kind in kinds if kind in ("rows", "tile"))
    scalar_counts = tuple(1 if kind == "value" else parts for kind in kinds if kind not in ("rows", "tile"))
    return rows.ColumnWalk(rowed=rowed_parts, scalars=scalar_counts,
                           tables=(mixes * parts,) if mixes else (), outputs=((parts, out),),
                           sums=1 + mixes, accumulated=(), width=width)


def _slice_write_plan(jaxpr, operand_meta: Sequence[tuple[bool, int]], out_count: int, out, lo: int,
                      hi: int, width: int | None = None) -> tuple[SlicePlan, rows.ColumnWalk]:
    """Derive exact active inputs and `ColumnWalk` for output slice `[lo, hi)` of `jaxpr` via DCE."""
    _, used = partial_eval.dce_jaxpr(jaxpr, used_outputs=[lo <= k < hi for k in range(out_count)])
    rowed_spec: list[tuple[int, tuple[int, ...]]] = []
    scalar_spec: list[tuple[int, tuple[int, ...]]] = []
    flat_at = 0
    for at, (is_rowed, arity) in enumerate(operand_meta):
        active = tuple(i for i in range(arity) if used[flat_at + i])
        flat_at += arity
        if not active:
            continue
        if is_rowed:
            rowed_spec.append((at, active))
        else:
            scalar_spec.append((at, active))
    if not rowed_spec:
        rowed_spec.append((0, (0,)))
    spec = SlicePlan(lo, hi, tuple(used), tuple(rowed_spec), tuple(scalar_spec))
    return spec, spec.walk(out, width)


def _verified_part_slices(jaxpr, operand_meta: Sequence[tuple[bool, int]], out_count: int, out, budget: int,
                          refused: Callable[[str], Exception] | None = None,
                          width: int | None = None) -> tuple[SlicePlan, ...] | None:
    """Partition `range(out_count)` into the fewest contiguous slices whose DCE write plans all satisfy
    `walk.live <= budget`; refuses via `refused` (or returns None when `refused` is None) when even one output
    part exceeds the hardware budget."""
    cache: dict[tuple[int, int], tuple[SlicePlan, rows.ColumnWalk]] = {}

    def plan_of(lo: int, hi: int) -> tuple[SlicePlan, rows.ColumnWalk]:
        key = (lo, hi)
        if key not in cache:
            cache[key] = _slice_write_plan(jaxpr, operand_meta, out_count, out, lo, hi, width)
        return cache[key]

    def fits(lo: int, hi: int) -> bool:
        return plan_of(lo, hi)[1].live <= budget

    greedy: list[range] = []
    lo = 0
    while lo < out_count:
        hi = next((end for end in range(out_count, lo, -1) if fits(lo, end)), None)
        if hi is None:
            if refused is None:
                return None
            single = plan_of(lo, lo + 1)[1].live
            raise refused(
                f"formed_statistics output part {lo} needs {single} live registers, past budget {budget}")
        greedy.append(range(lo, hi))
        lo = hi
    shares = len(greedy)
    size = math.ceil(out_count / shares)
    balanced = [range(offset, min(offset + size, out_count)) for offset in range(0, out_count, size)]
    chosen = balanced if all(fits(span.start, span.stop) for span in balanced) else greedy
    return tuple(plan_of(span.start, span.stop)[0] for span in chosen)


def plan_formed_write(hook, *, parts: int, first: int, dtype,
                      width: int | None = None) -> WritePlan | None:
    """Derive a verified `WritePlan` for `hook` against `rows.column_tiles()` once for `WRITTEN` route
    selection and emission (row 17784): returns an empty `WritePlan` without DCE when the whole write already
    fits, a verified slice plan for wide writes, or `None` when even one output exceeds budget."""
    if hook.fn is None:
        return None
    out, budget = jnp.dtype(dtype), rows.column_tiles()
    kinds = formed_rows.kinds_of(hook, ValueError)
    order = formed_rows.ordered(first, len(kinds))
    expanded = tuple(kinds[at] for at in order for _ in range(formed_rows.operands(kinds[at], parts)))
    if _whole_write_walk(expanded, parts, out, width=width).live <= budget:
        return WritePlan()
    made = formed_rows.Formed(
        hook.fn, kinds, tuple(jnp.dtype(side.value.dtype).name for side in hook.sides), "float32", parts,
        first)
    operand_meta = tuple((kind in ("rows", "tile"), parts if kind in ("rows", "values", "pairs") else 1)
                         for kind in expanded)
    plan_jaxpr = jax.make_jaxpr(made)(*formed_rows.tile_reads(made)).jaxpr
    slices = _verified_part_slices(plan_jaxpr, operand_meta, parts, out, budget, width=width)
    return None if slices is None else WritePlan(slices=slices)


def _tiled_formed_write(made: formed_rows.Formed, sides: tuple, kinds: Sequence[str], *, out, width: int,
                        interpret: bool, round_tile: Callable, refused: Callable[[str], Exception],
                        plan: WritePlan | None = None) -> tuple[jax.Array, jax.Array]:
    """Tile a wide `formed_statistics` write across disjoint output slices using the verified `WritePlan`
    carried from admission (computing one only if an internal caller passed `plan=None`)."""
    budget, parts, rows_count = rows.column_tiles(), made.parts, sides[0].shape[0]
    operand_meta = tuple((kind in ("rows", "tile"), parts if kind in ("rows", "values", "pairs") else 1)
                         for kind in kinds)

    def trace_made(tile_shape: tuple[int, int], scalar_shape: tuple[int, int]):
        abstract = tuple(
            (jax.ShapeDtypeStruct(tile_shape if kind == "rows" else scalar_shape, jnp.float32),) * parts
            if kind in ("rows", "values", "pairs")
            else jax.ShapeDtypeStruct(tile_shape if kind == "tile" else scalar_shape, jnp.float32)
            for kind in kinds)
        return jax.make_jaxpr(made)(*abstract)

    if plan is not None and plan.slices:
        slices = plan.slices
    else:
        plan_jaxpr = jax.make_jaxpr(made)(*formed_rows.tile_reads(made)).jaxpr
        slices = _verified_part_slices(plan_jaxpr, operand_meta, parts, out, budget, refused, width=width)
        assert slices is not None
    offsets: list[int] = []
    offset = 0
    for _, arity in operand_meta:
        offsets.append(offset)
        offset += arity
    stream_parts: list[jax.Array] = []
    square_parts: list[jax.Array] = []
    for sp in slices:
        lo, hi, used_plan = sp.lo, sp.hi, sp.used
        rowed_spec, scalar_spec, walk = sp.rowed_spec, sp.scalar_spec, sp.walk(out, width)
        rowed_arrays = [
            _slice_cols(sides[at].reshape(rows_count, operand_meta[at][1], width), cols).reshape(
                rows_count, len(cols) * width)
            if operand_meta[at][1] > 1 and len(cols) < operand_meta[at][1] else sides[at]
            for at, cols in rowed_spec]
        scalar_arrays = [_slice_cols(sides[at].reshape(rows_count, -1), cols) for at, cols in scalar_spec]

        def body(parts_read, values, _table_tiles, lo=lo, hi=hi, used_plan=used_plan,
                 rowed_spec=rowed_spec, scalar_spec=scalar_spec):
            lifted = parts_read[0][0].ndim == 1
            tile_shape = (1, parts_read[0][0].shape[0]) if lifted else tuple(parts_read[0][0].shape)
            scalar_shape = (1, 1) if lifted else (tile_shape[0], 1)
            closed = trace_made(tile_shape, scalar_shape)
            body_jaxpr, used_body = partial_eval.dce_jaxpr(
                closed.jaxpr, used_outputs=[lo <= k < hi for k in range(parts)])
            assert tuple(used_body) == used_plan
            slots: dict[int, jax.Array] = {}
            for (at, cols), read in zip(rowed_spec, parts_read, strict=True):
                for col, tile in zip(cols, read, strict=True):
                    slots[offsets[at] + col] = tile.reshape(1, -1) if lifted else tile
            for (at, cols), read in zip(scalar_spec, values, strict=True):
                for col, entry in zip(cols, read, strict=True):
                    slots[offsets[at] + col] = entry.reshape(1, -1) if lifted else entry
            active_reads = [slots[idx] for idx, keep in enumerate(used_plan) if keep]
            written = tuple(round_tile(each.reshape(-1) if lifted else each, out, interpret)
                            for each in eval_jaxpr(body_jaxpr, closed.consts, *active_reads))
            wide = tuple(each.astype(jnp.float32) for each in written)
            return ((written,), (functools.reduce(jnp.add, map(jnp.square, wide)),), ())

        (chunk_streams,), chunk_sums, _ = rows.column_walk(
            tuple(rowed_arrays), tuple(scalar_arrays), (), body, walk, width=width,
            name="formed_statistics", interpret=interpret)
        stream_parts.append(chunk_streams)
        assert chunk_sums is not None
        square_parts.append(jnp.sum(chunk_sums, axis=1)[:, 0])
    streams = stream_parts[0] if len(stream_parts) == 1 else jnp.concatenate(stream_parts, axis=1)
    return streams, functools.reduce(jnp.add, square_parts)


def statistics_walk(sides: tuple, table, *, dtype, interpret: bool, formed, round_tile: Callable,
                    refused: Callable[[str], Exception], plan: WritePlan | None = None) -> tuple:
    """Streams formed from laid `sides` (`formed`) written in `dtype` beside each row's fp32 sum of squares
    and optional stream-map dots `table` (`[mixes, parts * width]`): derives forward mix and output-part
    tiling from `rows.column_tiles()`, keeping written streams and squares single-owner (row 17784)."""
    made = formed_rows.taken(formed)
    out, parts = jnp.dtype(dtype), made.parts
    kinds = tuple(made.kinds[at] for at in made.order
                  for _ in range(formed_rows.operands(made.kinds[at], parts)))
    rowed = [at for at, kind in enumerate(kinds) if kind in ("rows", "tile")]
    scalar = [at for at, kind in enumerate(kinds) if kind not in ("rows", "tile")]
    width = sides[0].shape[1] // parts
    mixes = 0 if table is None else table.shape[0]
    budget = rows.column_tiles()

    def walk_of(count: int) -> rows.ColumnWalk:
        return _whole_write_walk(kinds, parts, out, count, width=width)

    first_mixes = next((count for count in range(mixes, -1, -1) if walk_of(count).live <= budget), None)
    if first_mixes is None:
        streams, squares = _tiled_formed_write(
            made, sides, kinds, out=out, width=width, interpret=interpret, round_tile=round_tile,
            refused=refused, plan=plan)
        first_mixes, mix_parts = 0, []
    else:
        walk = walk_of(first_mixes)
        first_tables = () if not first_mixes else (
            table[:first_mixes].astype(jnp.float32).reshape(first_mixes * parts, width),)

        def body(parts_read, values, table_tiles):
            lifted = parts_read[0][0].ndim == 1
            reads: list = [None] * len(kinds)
            for at, read in [*zip(rowed, parts_read, strict=True), *zip(scalar, values, strict=True)]:
                tiles = tuple(each.reshape(1, -1) if lifted else each for each in read)
                reads[at] = tiles if kinds[at] not in ("tile", "value") else tiles[0]
            written = tuple(round_tile(each.reshape(-1) if lifted else each, out, interpret)
                            for each in made(*reads))
            wide = tuple(each.astype(jnp.float32) for each in written)

            def summands():
                yield functools.reduce(jnp.add, map(jnp.square, wide))
                for k in range(first_mixes):
                    yield functools.reduce(jnp.add, (table_tiles[0][k * parts + p] * tile
                                                     for p, tile in enumerate(wide)))

            return ((written,), summands(), ())

        (streams,), sums, _ = rows.column_walk(
            tuple(sides[at] for at in rowed),
            tuple(sides[at].reshape(sides[at].shape[0], -1) for at in scalar),
            first_tables, body, walk, width=width, name="formed_statistics", interpret=interpret)
        assert sums is not None
        summed = jnp.sum(sums, axis=1)
        squares = summed[:, 0]
        mix_parts = [summed[:, 1:]] if first_mixes else []
    if not mixes:
        return streams, squares, None
    if first_mixes < mixes:
        assert table is not None
        mix_parts.extend(mixes_forward(
            streams, table, parts=parts, width=width, start=first_mixes, interpret=interpret))
    return streams, squares, mix_parts[0] if len(mix_parts) == 1 else jnp.concatenate(mix_parts, axis=1)


def mixes_forward(streams: jax.Array, table: jax.Array, *, parts: int, width: int, start: int,
                  interpret: bool) -> list[jax.Array]:
    """Forward stream-map dots `streams @ table[start:].T` tiled across `(mixes, parts)` from the register
    budget (`bounded_mix_ranges`), sharing the same planner as `mixes_reverse` (row 17784)."""
    budget = rows.column_tiles()
    mixes = table.shape[0] - start

    def tail_walk(count: int, groups: int) -> rows.ColumnWalk:
        return rows.ColumnWalk(rowed=(parts,), scalars=(), tables=(parts * count,), outputs=(),
                               sums=count, accumulated=(), groups=groups, width=width)

    spans = bounded_mix_ranges(mixes, lambda count: tail_walk(count, parts).live <= budget, start=start)
    mix_sums = []
    for span in spans:
        count = len(span)
        groups = fewest_groups(parts, lambda g, c=count: tail_walk(c, g), budget) or parts
        # Part-major layout `[parts * count, width]` so each group owns `parts // groups` parts' rows.
        laid = (table[span.start:span.stop].astype(jnp.float32)
                .reshape(count, parts, width).transpose(1, 0, 2).reshape(parts * count, width))

        def body(parts_read, _values, table_tiles, count=count):
            wide = parts_read[0]

            def summands():
                for k in range(count):
                    yield functools.reduce(jnp.add, (table_tiles[0][p * count + k] * tile
                                                     for p, tile in enumerate(wide)))

            return (), summands(), ()

        _, tail_sums, _ = rows.column_walk(
            (streams,), (), (laid,), body, tail_walk(count, groups), width=width,
            name="formed_statistics_mixes", interpret=interpret)
        assert tail_sums is not None
        mix_sums.append(jnp.sum(tail_sums, axis=1))
    return mix_sums


def _plan(parts: int, mixes: int, out=jnp.float32, gradient: bool = True) -> tuple[_Pass, ...]:
    """The reverse's passes, each at the fewest shares of the parts (a divisor of them) whose tiles a
    thread's registers hold at its narrowest tile (`rows.column_tiles`): one pass making both where its
    every mix fits (four streams' 24 mixes); else the cotangent's passes and the gradient's, each over the
    most mixes a pass of one part holds (eight streams' 80 mixes a pass each), split evenly where they are
    fewer than the mixes (`HyperConnections(hc_mult=10)`'s 120, two passes each). Without `gradient`, the
    cotangent's alone: no pass holds a gradient row, sums one or writes one."""
    budget = rows.column_tiles()

    def fewest(walk: _Pass) -> _Pass | None:
        groups = fewest_groups(parts, lambda g: dataclasses.replace(walk, groups=g).columns(parts, out),
                               budget)
        return None if groups is None else dataclasses.replace(walk, groups=groups)

    if (both := fewest(_Pass(range(mixes), cotangent=True, gradient=gradient))) is not None:
        return (both,)

    def passes(cotangent: bool) -> list[_Pass]:
        def one_part(count: int) -> bool:
            # A first and a chained pass of one part each: the coefficient's register or the sum's tile.
            alike = (_Pass(range(count), cotangent, not cotangent, first=first, groups=parts)
                     for first in (True, False))
            return all(walk.columns(parts, out).live <= budget for walk in alike)

        def planned(span: range) -> _Pass:
            walk = fewest(_Pass(span, cotangent, not cotangent, first=span.start == 0,
                                last=span.stop == mixes))
            assert walk is not None  # it holds one part's at least (`one_part`)
            return walk

        return [planned(span) for span in bounded_mix_ranges(mixes, one_part)]

    return (*passes(cotangent=True), *(passes(cotangent=False) if gradient else ()))
