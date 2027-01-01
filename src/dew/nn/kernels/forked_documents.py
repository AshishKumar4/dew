"""A forked call's documents as its walks read them (`Forked`): each token's part in a walk
(`Forked.tokens`), the documents laid from chunks' edges (`AlignedDocuments`) and the entry write each opens
with (`entry_write`). The recurrences' portable walks and Rime's launches (`rime_delta`) read them alike; the
ported kernels' launches are `chunked_launch`'s, which these walks never load."""

import dataclasses

import jax
import jax.numpy as jnp

from dew.layout import document_firsts
from dew.mesh import logical_spec, mesh_axes
from dew.nn.aligned import aligned_sum
from dew.nn.documents import searched_rows
from dew.nn.kernels import generation
from dew.nn.precision import computed_einsum
from dew.nn.sharding import rows_like


def zero_padded(x, axis: int, size: int):
    """`x` padded with zeros on the end of `axis` to `size` (as it is where `axis` is that long already):
    the recurrence's routes' and its template's operands widened to whole tiles."""
    if x.shape[axis] == size:
        return x
    return jnp.pad(x, [(0, size - x.shape[axis]) if i == axis else (0, 0) for i in range(x.ndim)])


def entry_terms(key, value, weight, *, values_first: bool = False) -> list[tuple]:
    """A forked document's entry write's terms (`entry_write`'s) as the write lays them: from `key`
    `[..., R, Dk]` and `value` `[..., R, Dv]` each `(weight, key_r [..., Dk, 1], value_r [..., 1, Dv])`, or
    with `values_first` from `value` `[..., Dv, R]` each `(weight, value_r [..., Dv, 1], key_r [..., 1,
    Dk])` (the TPU forked scan's layout): the one layout the write's sum (`entry_write`) and its declared
    pullback (`dew.nn.aligned.aligned_sum`) take (row 8666). Of rank zero, none."""
    rank = key.shape[-2]
    if values_first:
        return [(weight, value[..., :, r:r + 1], key[..., r:r + 1, :]) for r in range(rank)]
    return [(weight, key[..., r, :, None], value[..., r, None, :]) for r in range(rank)]


def entry_write(key, value, weight, *, values_first: bool = False) -> jax.Array:
    """A forked document's entry write `weight sum_r key_r value_r^T` (`recurrence_chunk.Chunk.entry_key`):
    the write `[..., Dk, Dv]`, or with `values_first` `[..., Dv, Dk]` (`entry_terms`' layouts); `weight`
    broadcast against the write: the one form the portable walk's opening, the template's chunks
    and the TPU forked scan take. Under the fast forms one product of the keys and
    values at the run's precision summed in fp32 (`precision.computed_einsum`), weighed; under the accurate
    forms (`Numerics.accurate`) its terms summed aligned to the largest (`aligned.aligned_sum`), so a sum
    in range is its value though its terms leave fp32's range. Of rank zero it is zero, the memory it enters
    unchanged (row 8967: an aligned sum of no terms raised)."""
    dtype = jnp.result_type(jnp.float32, weight, key, value)
    if not key.shape[-2]:
        width = (value.shape[-2], key.shape[-1]) if values_first else (key.shape[-1], value.shape[-1])
        shape = jnp.broadcast_shapes(jnp.shape(weight), key.shape[:-2] + width)
        return jnp.zeros(shape, dtype)
    if generation.numerics().accurate:
        return aligned_sum(entry_terms(key, value, weight, values_first=values_first))
    contraction = '...vr,...rk->...vk' if values_first else '...rk,...rv->...kv'
    product = computed_einsum(contraction, *((value, key) if values_first else (key, value)), dtype=dtype)
    return jnp.asarray(weight, dtype) * product


def scatter_rows(base: jax.Array, at: jax.Array, values: jax.Array) -> jax.Array:
    """Scatter `values` `[B, D]` (or broadcastable array) into each row of `base` `[B, M]` at `at` `[B, D]`,
    dropping out-of-range indices, inside a per-row `shard_map` over any Auto row axes so XLA GSPMD never
    all-gathers 2D scatter indices across row shards."""
    def body(row_base, row_at, row_values):
        return jax.vmap(lambda row, where, written: row.at[where].set(written, mode="drop"))(
            row_base, row_at, row_values)

    entries = jnp.broadcast_to(jnp.asarray(values, base.dtype), at.shape)
    mesh = jax.sharding.get_abstract_mesh()
    spec_rows = logical_spec(("activation_batch",), (base.shape[0],))
    rows = spec_rows[0] if spec_rows else None
    auto_rows = tuple(axis for axis in mesh_axes(rows)
                      if axis in mesh.auto_axes and mesh.shape.get(axis, 1) > 1)
    if auto_rows and at.shape[0] == base.shape[0]:
        spec = jax.sharding.PartitionSpec(auto_rows, None)
        return jax.shard_map(
            body, in_specs=(spec, spec, spec), out_specs=spec, axis_names=set(auto_rows), check_vma=False,
        )(base, at, entries)
    return body(base, at, entries)


def chunk_owners(ends: jax.Array, index: jax.Array) -> tuple[jax.Array, jax.Array]:
    """The first end past each chunk identifies its document, skipping any empty ones.
    Padding has no such end, so give it the last index for gathers and mark it unused."""
    document = searched_rows(ends, index, "right")
    count = ends.shape[1]
    return jnp.minimum(document, count - 1), document < count


TURN_LOAD_SCALE = 4.0
"""The power of two a turned forked load carries out until each consumer applies its decay: scaled by `1 / 4`
before it rotates, two slots and any entry write stay within fp32 (`<= (2 sqrt(2) + 1) / 4 * FLT_MAX`), and
each chunk's decay times `4` restores the exact value, unturned calls untouched."""


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class Forked:
    """A forked call's documents as its walks read them (`recurrence_chunk.Chunk.loads`): each document's
    first slot (`firsts` `[B, D]`, `S` past a row's last), the table slot it enters and the stored slot it
    leaves its final in (`loads`, `stores` `[B, D]`), the stored slots' count (`held`), its entry write,
    where the call gives one (`entry`, its `[B, D, Hv, Dk, Dv]` never formed: each walk forms a chunk's
    own), the second slot each document adds to the one it enters, where the call gives them (`adds` `[B, D]`,
    `Chunk.adds`), and where a turned call gives it, the rotation `(cos, sin)` `[B, D, Hv, A]` each document
    turns the memory it takes up by as its walk loads it, its first `A` key pairs (`turning`,
    `recurrence_turned`: minus the document's own turns)."""

    firsts: jax.Array
    loads: jax.Array
    stores: jax.Array
    entry: tuple | None
    held: int = dataclasses.field(metadata={'static': True})
    adds: jax.Array | None = None
    turning: tuple | None = None
    leaves: bool = dataclasses.field(default=False, metadata={'static': True})
    """Whether the call returns the memories its documents leave (`recurrence_chunk.Chunk.leaves`)."""
    lane: int = dataclasses.field(default=0, metadata={'static': True})
    """The tokens each document's first slot is a multiple of (`recurrence_chunk.Chunk.lane`), 0 where it may
    be any."""
    independent: bool = dataclasses.field(default=False, metadata={'static': True})

    @classmethod
    def of(cls, operands, starts, firsts, work) -> "Forked":
        """`operands`' forked documents (a `recurrence_chunk.Chunk`'s, its `loads`), the entry write's
        operands in `work`."""
        if operands.state is None or operands.state.ndim != 5:
            raise ValueError("a forked call (`recurrence_chunk.Chunk.loads`) gives its table's given "
                             "memories, `state` `[B, S', Hv, Dk, Dv]`")
        loads = jnp.asarray(operands.loads, jnp.int32)
        documents = loads.shape[1]
        begins = document_firsts(starts, documents) if firsts is None else firsts[:, :documents]
        entry = None
        if operands.entry_key is not None:
            entry = tuple(jnp.asarray(t, work) for t in
                          (operands.entry_key, operands.entry_value, operands.entry_weight))
        adds = None if operands.adds is None else jnp.asarray(operands.adds, jnp.int32)
        return cls(begins, loads, jnp.asarray(operands.stores, jnp.int32), entry, operands.held, adds,
                   leaves=operands.leaves, lane=operands.lane, independent=operands.independent)

    @property
    def walked(self) -> tuple:
        """The operands a walk takes beside the call's (`carrying`, `specs`): its arrays in their fields'
        order, the documents' slots, entry write, added slots and load rotation."""
        return tuple(jax.tree.leaves(self))

    def carrying(self, *walked) -> "Forked":
        """This call's documents from the operands a product's walk was handed (`walked`)."""
        return jax.tree.unflatten(jax.tree.structure(self), walked)

    @staticmethod
    def entry_specs(rows, heads) -> tuple:
        """The entry write's placements on a shard map (`manual_map`), over the mesh axes that split the
        call's `rows` and value `heads`: its keys and values `[B, D, R, H, .]` and weights `[B, D, H]`
        (`specs`, `recurrence_chunk._shard_specs`)."""
        P = jax.sharding.PartitionSpec
        return (P(rows, None, None, heads, None),) * 2 + (P(rows, None, heads),)

    def specs(self, rows, heads) -> tuple:
        """`walked`'s placements on a launch's shard map (`manual_map`), in its order, over the mesh axes that
        split the call's `rows` and value `heads`: the documents' slots and their added slots a row's, the
        entry write's keys and values `[B, D, R, H, .]` and weights `[B, D, H]` (`entry_specs`), and a
        turned call's load rotation `[B, D, H, A]` its rows' and heads'. Each field's own: a field without one
        raises, so no launch's specs fall out of step with its operands (row 7973)."""
        P = jax.sharding.PartitionSpec
        placed = {'firsts': P(rows, None), 'loads': P(rows, None), 'stores': P(rows, None),
                  'adds': P(rows, None),
                  'entry': self.entry_specs(rows, heads),
                  'turning': (P(rows, None, heads, None),) * 2}
        return tuple(placed[path[0].name] if len(path) == 1 else placed[path[0].name][path[1].idx]
                     for path, _ in jax.tree_util.tree_flatten_with_path(self)[0])

    def tokens(self, length: int) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Each of a call's `length` tokens' part in its walk, `[B, S]` int each, the documents walked in
        place (a document's memory taken up at its first token, mid-chunk wherever it falls): the table slot
        a document's first token takes its memory up from (`Chunk.loads`' one-based, zero a zero memory; -1
        at every other token), the stored slot its last token leaves its memory in (`Chunk.stores`'; zero
        elsewhere), and the document a first token begins (its index into `loads`, the entry write's;
        zero elsewhere). Its sizes are the tokens', none the documents' bound's."""
        firsts = jnp.asarray(self.firsts, jnp.int32)
        held = firsts < length
        lasts = jnp.concatenate([firsts[:, 1:], jnp.full_like(firsts[:, :1], length)], axis=1)
        lasts = jnp.minimum(lasts, length) - 1
        began = jnp.where(held, firsts, length)
        # A row at a time, each row's buffer placed as `firsts`' rows: a row's tokens are its documents'
        # alone, so the maps are placed as the rows are, where scattered by a row index into whole buffers,
        # JAX refused indices and updates split on an Explicit axis (row 9690).
        def laid(fill: int, at, values):
            base = rows_like(jnp.full((firsts.shape[0], length), fill, jnp.int32), firsts)
            return scatter_rows(base, at, values)

        numbers = jnp.zeros_like(firsts) + jnp.arange(firsts.shape[1], dtype=jnp.int32)
        return (laid(-1, began, jnp.asarray(self.loads, jnp.int32)),
                laid(0, jnp.where(held, lasts, length), jnp.asarray(self.stores, jnp.int32)),
                laid(0, began, numbers))

    # A forked row's segment plan, which both portable walks read (`recurrence_forked.forked_steps`,
    # `dew.nn.mixers.mamba._forked_row`): a segment a document's tokens within one chunk, in token order.

    @staticmethod
    def segment_origins(loads: jax.Array, documents: int) -> jax.Array:
        """A forked row's segments' first token places in token order, from its tokens' table slots laid a
        chunk at a time (`loads` `[NC, C]`, `tokens`' first): each chunk's first token and each document's;
        past the row's segments a sentinel past its tokens (`NC C`), to one place past their most (the
        chunks and the documents), so each segment's end is the next origin."""
        chunks, count = loads.shape
        marks = ((loads >= 0) | (jnp.arange(count) == 0)).reshape(-1)
        return jnp.nonzero(marks, size=chunks + documents + 1, fill_value=chunks * count)[0]

    @staticmethod
    def segment_span(first, after, chunks: int, count: int) -> tuple:
        """The segment from token place `first` up to `after` (the next of `segment_origins`) of a row of
        `chunks` chunks of `count` tokens: its chunk and its first and last token places within it; a
        sentinel's (past the row's tokens) its last chunk's first token on."""
        chunk, origin = jnp.minimum(first // count, chunks - 1), first % count
        through = jnp.where(after // count == chunk, after % count - 1, count - 1)
        return chunk, origin, through

    @staticmethod
    def most_segments(loads: jax.Array) -> jax.Array:
        """The most segments any row (and head) of `loads` `[..., NC, C]` walks (`segment_origins`'): each
        chunk's first token and each document's. A walk skips its steps past them, the bound taken
        outside the rows' map so the skip is a branch, not a select."""
        marks = (loads >= 0) | (jnp.arange(loads.shape[-1]) == 0)
        return jnp.max(jnp.sum(marks, axis=(-2, -1)))


def first_tokens(firsts, length: int) -> jax.Array:
    """Each document's first token `[B, length]` bool of its first slots `firsts` `[B, D]` (one past a row's
    last, none), placed as `firsts`' rows are."""
    firsts = jnp.asarray(firsts, jnp.int32)
    return scatter_rows(rows_like(jnp.zeros((firsts.shape[0], length), bool), firsts), firsts,
                        jnp.ones_like(firsts, bool))


@dataclasses.dataclass(frozen=True)
class AlignedDocuments:
    """A forked call's documents laid from chunks' edges (`Forked`; the turned recurrence's adjoint's walk,
    `recurrence_turned`, where Mamba-1's portable scan walks its documents in place): each
    document's tokens moved past the tokens before it to the next multiple of the chunk, the slots between
    tokens zero (leaving the memory as it was), so a walk takes up each document's memory at its first
    chunk's edge and leaves its final at its last chunk's. At most `chunk - 1` slots a document, against a
    row of the call's length were each document laid out apart, and none where every document begins at a
    chunk's edge (`Forked.lane`): the call's own chunks."""

    start: jax.Array
    """Each chunk's first token on the original row, zero for unused chunks."""
    taken: jax.Array
    """How many consecutive tokens the chunk reads, zero for unused chunks."""
    loads: jax.Array
    """The table slot each aligned chunk takes up `[B, chunks]` (`recurrence_chunk.Chunk.loads`: one-based,
    zero a zero memory), -1 for none: the chunk continues the memory before it."""
    stores: jax.Array
    """The stored slot each aligned chunk leaves its memory in `[B, chunks]`
    (`recurrence_chunk.Chunk.stores`), zero for none."""
    document: jax.Array
    """Each aligned chunk's document index `[B, chunks]`, clipped to the last past a row's live chunks."""
    alive: jax.Array
    """Whether each aligned chunk belongs to a live document `[B, chunks]`."""
    last: jax.Array
    """Whether each aligned chunk is its document's last chunk `[B, chunks]`."""
    final: jax.Array
    """Whether each aligned chunk is the row's last live document's last chunk `[B, chunks]`."""
    within: jax.Array
    """Each chunk's first token's offset within its document, zero on padding chunks."""

    @classmethod
    def of(cls, forked: Forked, length: int, chunk: int) -> "AlignedDocuments":
        """`forked`'s documents (`Forked.firsts`, `S` past a row's last) of a call of `length` tokens on
        `chunk`."""
        firsts = jnp.asarray(forked.firsts, jnp.int32)
        ends = jnp.concatenate([firsts[:, 1:], jnp.full_like(firsts[:, :1], length)], axis=1)
        sizes = jnp.clip(jnp.minimum(ends, length) - jnp.minimum(firsts, length), 0)
        total = -(-length // chunk)
        if forked.lane and forked.lane % chunk == 0:
            chunk_starts = firsts // chunk
            chunk_ends = -(-jnp.minimum(ends, length) // chunk)
        else:
            # Each document starts after the whole chunks of its predecessors.
            chunks = -(-sizes // chunk)
            chunk_ends = jnp.cumsum(chunks, axis=1)
            chunk_starts = chunk_ends - chunks
            total += firsts.shape[1]
        chunk_idx = jnp.arange(total, dtype=jnp.int32)
        chunk_doc, alive = chunk_owners(chunk_ends, chunk_idx)

        def belonging(values):
            return jnp.take_along_axis(values, chunk_doc, axis=1)

        within = jnp.where(alive, (chunk_idx - belonging(chunk_starts)) * chunk, 0)
        start = jnp.where(alive, belonging(firsts) + within, 0)
        taken = jnp.where(alive, jnp.minimum(belonging(sizes) - within, chunk), 0)
        last = alive & (chunk_idx + 1 == belonging(chunk_ends))
        final = chunk_idx + 1 == chunk_ends[:, -1:]
        loads = jnp.where(alive & (within == 0), belonging(forked.loads), -1)
        stores = jnp.where(last, belonging(forked.stores), 0)
        return cls(start, taken, loads, stores, chunk_doc, alive, last, final, within)
