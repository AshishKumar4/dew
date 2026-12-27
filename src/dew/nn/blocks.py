"""The convolutional and embedding pieces the UNets and the DiT sandwich share."""

import functools
import math
from collections.abc import Callable, Collection
from functools import partial
from typing import TYPE_CHECKING, NamedTuple, overload

import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn
from flax.typing import Dtype, PrecisionLike
from jax.typing import DTypeLike

from dew.mesh import mesh_axes, spec_axes
from dew.nn.dense import Dense, DenseGeneral, lookup_table
from dew.nn.derivatives import Realization, Statement, bind
from dew.nn.dropout import Dropout
from dew.nn.kernels.formats import CodedRows

from . import activations
from .conv import Conv
from .flops import projection_flops
from .host_memory import decoded_whole, fetched, host_added, on_host, rows_at
from .norms import GroupNorm, RMSNorm
from .precision import at_least_fp32, exact_float32, float32_dot_general, float32_einsum
from .rope import sinusoid_frequencies, sinusoids
from .sharding import (
    LogicalAxes,
    automatic_axes,
    constrain,
    constrained,
    declared_axes,
    explicit_spec,
    manual_map,
    placed_on_mesh,
    rows_taken,
    spec_partitions,
    stored_path,
    typed_mesh,
    whole_spec,
)

if TYPE_CHECKING:
    from dew.nn.wrapping import HeadedModel


def normal_kernel(std: float | None, default: Callable | None = None) -> dict:
    """The `kernel_init` keyword for a normal draw of `std`, as lm-engine
    initialises its linears (`nn.init.normal_`, init_utils.py at 45b6b57b).

    None keeps `default`, or the module's own initializer when that is None
    too, so a model that states no std builds exactly what it built before.
    """
    if std is not None:
        return {"kernel_init": nn.initializers.normal(std)}
    return {} if default is None else {"kernel_init": default}


def _table_rows(table: jax.Array, ids: jax.Array, dtype: Dtype) -> jax.Array:
    """`table[ids]` in `dtype`, the table's rows gathered before the cast so
    the gradient accumulates in the table's dtype: casting the table first
    would scatter-add repeated tokens' cotangents in bf16. Under an Explicit
    axis splitting the ids, the rows are placed as the ids are (`rows_taken`);
    where the rows outweigh twice a device's shard of the vocabulary, each
    device takes them from its own shard (`_taken_apart`)."""
    with typed_mesh(table), typed_mesh(ids):
        rows = math.prod(ids.shape) * table.shape[-1] * jnp.dtype(dtype).itemsize
        vocabulary = _vocabulary_apart(rows, ids, table)
        if vocabulary is None:
            return rows_taken(table, ids).astype(dtype)
        return _taken_apart(table, ids, jnp.dtype(dtype), vocabulary)


def _table_axes(table: jax.Array) -> tuple[tuple[str, ...], jax.sharding.PartitionSpec]:
    """`table`'s vocabulary axes on dimension 0 and payload placement on dimensions 1.., taking Explicit
    axes strictly from `table`'s typed placement and Auto axes against remaining per-dimension capacity."""
    names = ("vocab", "embed", *(None,) * max(0, table.ndim - 2))[:table.ndim]
    parts = spec_partitions(placed_on_mesh(table, names), table.ndim)
    return mesh_axes(parts[0]), jax.sharding.PartitionSpec(*parts[1:])


def _taken_apart(table: jax.Array, ids: jax.Array, dtype: jnp.dtype,
                 vocabulary: tuple[str, ...]) -> jax.Array:
    """`table[ids]` in `dtype` with the table's rows left where they are (row 16021: GSPMD gathered a 9B's
    whole float32 table, 3.9 GB a device a step, to take a step's rows): each device takes, of its group's
    ids (gathered over the `vocabulary` axes alone, `_rows_placed`), the rows its shard holds,
    a zero selected for each row another shard holds, and the shards' rows are summed back to each device's
    own over the `vocabulary` axes: a sum of one row and zeros, the whole take's value for value (a negative
    zero summed to a positive one), a NaN or infinity elsewhere in the table never spread, as a product with
    a mask would spread it. Where its group's rows do not split evenly over those axes, every device keeps
    all its group's rows."""
    placed = _rows_placed(ids, vocabulary)
    _, tail = _table_axes(table)
    if spec_axes(tail) & spec_axes(placed):
        # One array places no axis twice: a table whose width an axis splits that the rows split too is taken
        # as GSPMD takes it (row 16039).
        return rows_taken(table, ids).astype(dtype)
    mesh = jax.sharding.get_abstract_mesh()
    first = mesh_axes(placed[0])
    shards = math.prod(mesh.shape[axis] for axis in vocabulary)
    # Never scatter onto an Explicit vocabulary axis when `ids` arrived replicated over it.
    scattered = (not (set(vocabulary) & set(mesh.explicit_axes))
                 and ids.shape[0] % (math.prod(mesh.shape[axis] for axis in first) * shards) == 0)
    ids = _from_the_first(ids, table.shape[0])

    def local(shard: jax.Array, ids: jax.Array) -> jax.Array:
        rows = _held_rows(shard, ids, vocabulary, dtype)
        if scattered:
            return jax.lax.psum_scatter(rows, vocabulary, scatter_dimension=0, tiled=True)
        return jax.lax.psum(rows, vocabulary)

    placed_parts, tail_parts = spec_partitions(placed), spec_partitions(tail)
    rows = jax.sharding.PartitionSpec((*first, *vocabulary) if scattered else placed_parts[0],
                                      *placed_parts[1:], *tail_parts)
    table_spec = jax.sharding.PartitionSpec(vocabulary, *tail_parts)
    return manual_map(local, in_specs=(table_spec, placed), out_specs=rows)(table, ids)


def _from_the_first(ids: jax.Array, rows: int) -> jax.Array:
    """`ids` of a table of `rows`, each counted from its first row before its shard is found: a negative id
    counts from the table's end, as the whole take and the gradient's scatter read it (row 16038), in a dtype
    that holds the table's rows (row 16042: an int8 -1 of a 256-row table)."""
    if jnp.issubdtype(ids.dtype, jnp.signedinteger):
        ids = ids.astype(jnp.promote_types(ids.dtype, jnp.int32))
    return jnp.where(ids < 0, ids + rows, ids)


def _held_rows(shard: jax.Array | CodedRows, ids: jax.Array, vocabulary: tuple[str, ...],
               dtype: DTypeLike) -> jax.Array:
    """In `dtype`, the rows at `ids` that this device's `shard` `[..., D]` of a table split over the
    `vocabulary` axes holds (`rows_at`, wherever it lies, a coded table's decoded), zeros at another shard's:
    what the shards sum to the lookup's rows."""
    size = math.prod(shard.shape[:-1])
    at = ids - jax.lax.axis_index(vocabulary) * size
    taken = rows_at(shard, jnp.clip(at, 0, size - 1))
    held = ((at >= 0) & (at < size))[..., None]
    return jnp.where(held, taken, jnp.zeros((), taken.dtype)).astype(dtype)


def host_rows(table: jax.Array | CodedRows, ids: jax.Array, dtype: DTypeLike, axes: LogicalAxes) -> jax.Array:
    """`table[ids]` in `dtype` of a `table` `[..., D]` its layout keeps in host memory
    (`Layout.host_parameters`), laid on the logical `axes`, its rows those its leading axes count in order:
    the rows asked for alone cross to the device (`rows_at`), on a mesh each device its own rows' from its own
    host shard, a table split over the vocabulary's axes summed over them (`_held_rows`); its reverse adds
    each token's cotangent into the device's own shard on the host (`_split_scattered`, row 19525). A table
    held as its rows' codes (`formats.CodedRows`, a frozen base's) crosses as its codes and scales, its scales
    split as its rows are."""
    if not automatic_axes():
        return rows_at(table, ids).astype(dtype)
    codes = table.codes if isinstance(table, CodedRows) else table
    *leading, width = spec_partitions(placed_on_mesh(codes, axes), codes.ndim)
    vocabulary = tuple(axis for part in leading for axis in mesh_axes(part))
    placed = _rows_placed(ids, (*vocabulary, *mesh_axes(width)))
    split = jax.sharding.PartitionSpec(*leading, width)
    held = _HeldSplit(vocabulary, jnp.dtype(dtype), split, placed,
                      jax.sharding.PartitionSpec(*spec_partitions(placed, ids.ndim), width))
    ids = _from_the_first(ids, math.prod(codes.shape[:-1]))
    if isinstance(table, CodedRows):
        # A coded table's codes split as a table's rows are, its scales as its rows alone; a frozen base's,
        # which takes no gradient.
        scales = jax.sharding.PartitionSpec(*leading, None)
        coded = jax.tree.unflatten(jax.tree.structure(table), [split, scales])
        return manual_map(held.local, in_specs=(coded, placed), out_specs=held.rows)(table, ids)
    gathered = functools.partial(_split_gathered, held)
    meaning = functools.partial(_split_fetched, held)
    return bind(Statement("test_a_split_host_tables_rows_hold_every_order", meaning=meaning),
                Realization(gathered, forward=functools.partial(_split_gathered_forward, held),
                            pulled=functools.partial(_split_scattered, held)))(table, ids)


class _HeldSplit(NamedTuple):
    """How a host table's rows are read over a mesh (`host_rows`): the `vocabulary` axes its rows split over,
    the rows' `dtype`, and the placements of the table (`split`), of its ids (`placed`) and of the rows read
    (`rows`)."""

    vocabulary: tuple[str, ...]
    dtype: np.dtype
    split: jax.sharding.PartitionSpec
    placed: jax.sharding.PartitionSpec
    rows: jax.sharding.PartitionSpec

    def local(self, shard: jax.Array | CodedRows, ids: jax.Array) -> jax.Array:
        """This device's rows of the lookup: its own shard's, summed over the vocabulary's axes."""
        if not self.vocabulary:
            return rows_at(shard, ids).astype(self.dtype)
        return jax.lax.psum(_held_rows(shard, ids, self.vocabulary, self.dtype), self.vocabulary)


def _split_gathered(held: _HeldSplit, table: jax.Array, ids: jax.Array) -> jax.Array:
    """`host_rows`' read of a host `table` split as `held` places it, each device its own rows'."""
    return manual_map(held.local, in_specs=(held.split, held.placed), out_specs=held.rows)(table, ids)


def _split_fetched(held: _HeldSplit, table: jax.Array, ids: jax.Array) -> jax.Array:
    """`_split_gathered`'s rows read from the table brought to the device whole, an id no row holds a zero
    row: the meaning of its forward mode and its orders past the first, each typed where its operand lies
    (JAX's reverse of the copy brings a cotangent back to host memory, where its reverse of the map would
    not), which no step's own reverse reads."""
    return jnp.take(fetched(table), ids, axis=0, mode="fill", fill_value=0).astype(held.dtype)


def _split_gathered_forward(held: _HeldSplit, table: jax.Array, ids: jax.Array
                            ) -> tuple[jax.Array, jax.Array]:
    return _split_gathered(held, table, ids), ids


def _split_scattered(held: _HeldSplit, ids: jax.Array, operands: tuple, cotangent: jax.Array,
                     live: tuple[int, ...]) -> tuple:
    """The cotangents of a split host table and its `ids` at `live` (`_split_gathered`'s): each device's ids
    and its rows' cotangents gathered over the axes the ids split, so every device holding a shard, or a copy
    of one, adds every token's cotangent into it, added into the rows of its own shard on the host
    (`host_added`), the map's output placed as the table is; the ids' float0's zero.
    JAX's transpose of the map would type the table's cotangent in device memory (row 19525)."""
    table, _ = operands
    untouched = jax.custom_derivatives.zero_from_primal(ids)
    if 0 not in live:
        return tuple(untouched for _ in live)
    mesh = jax.sharding.get_abstract_mesh()
    parts = spec_partitions(held.split, table.ndim)
    shard = tuple(size // math.prod(mesh.shape[axis] for axis in mesh_axes(part))
                  for size, part in zip(table.shape, parts, strict=True))
    apart = spec_partitions(held.placed, ids.ndim)

    def local(ids: jax.Array, cotangent: jax.Array) -> jax.Array:
        for axis, part in enumerate(apart):
            if names := mesh_axes(part):
                ids = jax.lax.all_gather(ids, names, axis=axis, tiled=True)
                cotangent = jax.lax.all_gather(cotangent, names, axis=axis, tiled=True)
        size = math.prod(shard[:-1])
        at = ids - jax.lax.axis_index(held.vocabulary) * size if held.vocabulary else ids
        within = ((at >= 0) & (at < size))[..., None]
        rows = jnp.where(within, cotangent, jnp.zeros((), cotangent.dtype))
        return host_added(shard, table.dtype, jnp.clip(at, 0, size - 1), rows)

    gradient = manual_map(local, in_specs=(held.placed, held.rows), out_specs=held.split)(ids, cotangent)
    return tuple(gradient if index == 0 else untouched for index in live)


def _rows_placed(x: jax.Array, apart: Collection[str]) -> jax.sharding.PartitionSpec:
    """Where a lookup's rows or their ids `x` (`[B, S, ...]`) are placed apart from `apart`, preserving
    typed Explicit axes and appending Auto axes only where they divide the remaining dimension capacity."""
    names = ("activation_batch", "activation_length", *(None,) * max(0, x.ndim - 2))[:x.ndim]
    return placed_on_mesh(x, names, apart=apart)


class TokenTable(NamedTuple):
    """The embedding table a token field indexes (`token_table`): its `rows`, the ids its model replaces
    wherever they occur (`replaced`), and whether it replaces the id at each slot a call's media fill
    (`media`, `dew.nn.inputs.media_slots`)."""

    rows: int
    replaced: frozenset[int]
    media: bool


def token_table(model: "nn.Module | HeadedModel") -> TokenTable | None:
    """The embedding table a model reads its tokens through, which a token field indexes
    (`dew.inputs.spec.Field.indexing`): the rows its declared vocabulary (`dew.nn.protocols.StatesVocabulary`,
    with or without a cache's capacity) builds, found on the model, the backbone a head reads
    (`dew.nn.wrapping.HeadedModel`) or the decoder a wrapper holds (`WrapsDecoder`), and what a
    multimodal model replaces before its table reads it, as it states (`ReplacesTokens`): ids wherever
    they occur, and the id at a slot media fill where it replaces those; None for a model of no stated
    vocabulary."""
    from dew.nn.protocols import ReplacesTokens, StatesVocabulary, WrapsDecoder
    from dew.nn.wrapping import HeadedModel

    replaced: set[int] = set()
    media = False
    while True:
        if isinstance(model, ReplacesTokens):
            replaced |= model.replaced_ids
            media = media or model.replaces_media
        if isinstance(model, StatesVocabulary) and isinstance(model.vocab_size, int):
            return TokenTable(model.vocab_size, frozenset(replaced), media)
        if isinstance(model, WrapsDecoder):
            model = getattr(model, model.wraps)
        elif isinstance(model, HeadedModel):
            model = model.backbone
        else:
            return None


def table_rows(table: jax.Array, ids: jax.Array, dtype: Dtype) -> jax.Array:
    """`table[ids]` in `dtype` (`_table_rows`) differentiated at every order (`bind`'s stated reverse):
    reverse mode adds each token's cotangent to its row in the table's dtype (`_table_rows_backward`), forward
    mode (`jax.jvp`, `jax.linearize`) takes the gather's own tangent, which a custom VJP alone refused (row
    1869, audit NN-06); the ids are not differentiable."""
    return _rows(jnp.dtype(dtype))(table, ids)


@functools.cache
def _rows(dtype: jnp.dtype) -> Callable:
    """The lookup in `dtype` as one function of the table and the ids (`table_rows`)."""
    def forward(table, ids):
        return _table_rows(table, ids, dtype), (table, ids)

    def looked_up(table, ids):
        return _table_rows(table, ids, dtype)

    return bind(Statement("test_an_embedding_lookup_holds_every_order", meaning=looked_up),
                Realization(looked_up, pulled=_table_rows_backward, forward=forward))


def _table_rows_backward(saved: tuple[jax.Array, jax.Array], operands: tuple, cotangent: jax.Array,
                         live: tuple[int, ...]) -> tuple:
    """The cotangents of the table and the ids at `live`, those a reverse pass differentiates: a frozen
    table's gradient is never formed."""
    del operands
    table, ids = saved
    # The ids are integers: their cotangent is float0's zero, as the lookup's own pullback gives it, typed as
    # the ids arrive, not as a reshard below holds them (an Explicit axis splitting them is in their type).
    untouched = jax.custom_derivatives.zero_from_primal(ids)
    if 0 not in live:
        return tuple(untouched for _ in live)
    with typed_mesh(table), typed_mesh(ids):
        # The gradient adds each token's cotangent to its row, its rows gathered first as their bytes and the
        # table's decide (`_gathering`).
        gathered = _gathering(cotangent, ids, table)
        if gathered is not None:
            cotangent, ids = gathered(cotangent), gathered(ids)
        rows = cotangent.astype(table.dtype)
        placed = explicit_spec(ids) or explicit_spec(table)
        if placed is None:
            gradient = jnp.zeros_like(table).at[ids].add(rows)
        else:
            # Each device scatters its own rows and the sums are added across the axis, the gradient placed as
            # the table is (a vocabulary an Explicit axis splits, row 17804).
            summed = jax.sharding.NamedSharding(placed.mesh, jax.typeof(table).sharding.spec)
            gradient = jnp.zeros_like(table).at[ids].add(rows, out_sharding=summed)
    return tuple(gradient if index == 0 else untouched for index in live)


def _gathering(cotangent: jax.Array, ids: jax.Array,
               table: jax.Array) -> Callable[[jax.Array], jax.Array] | None:
    """How a lookup's reverse pass gathers its rows (`cotangent` and `ids`) before it scatters them into
    `table`'s gradient, a choice of their shapes and the mesh in context alone. Under a batch split GSPMD
    scattered each device's tokens into a table-sized buffer and summed the buffers across devices, a
    table's worth of traffic decided by the rows: None, that, where the rows outweigh the table. Where the
    rows are the smaller, every device gathers them all (`_whole`) and scatters them into its copy of the
    table or its shard of the vocabulary, and the gradient needs no sum, where that costs less than summing a
    shard of the table across the axes that split the rows and not the table: where the rows' bytes are
    under twice a shard's, the vocabulary split as its rule (`vocab`) places it on the mesh. Past that the
    rows gather over the axes the vocabulary splits alone, the rest of their split kept (`_kept_apart`):
    each device scatters its group's rows into its own shard, and the shards' sums are added across the
    axes kept, one all-reduce (row 16021: a 9B's step on four nodes gathered 3 GB of rows a device over
    its data axis, its table's shard 0.5 GB). An Explicit axis splitting the rows is in their type, which a
    constraint leaves alone, so they are resharded whole wherever they are the smaller."""
    rows = cotangent.size * cotangent.dtype.itemsize
    if rows >= table.size * table.dtype.itemsize:
        return None
    vocabulary = _vocabulary_apart(rows, ids, table)
    return _whole if vocabulary is None else _kept_apart(frozenset(vocabulary))


def _vocabulary_apart(rows: int, ids: jax.Array, table: jax.Array) -> tuple[str, ...] | None:
    """The mesh axes splitting `table`'s vocabulary (`_table_axes`), over which alone a lookup of `rows`
    bytes of rows moves them (`_gathering`, `_taken_apart`): where they weigh less than the table and at
    least twice a device's shard of it, and no Explicit axis on `ids` overlaps the vocabulary axes."""
    whole = table.size * table.dtype.itemsize
    # A scalar id has no rows to split (row 16043).
    if rows >= whole or ids.ndim == 0:
        return None
    vocabulary, _ = _table_axes(table)
    if not vocabulary:
        return None
    ids_placed = explicit_spec(ids)
    if ids_placed is not None and (set(vocabulary) & spec_axes(ids_placed.spec)):
        return None
    shards = math.prod(jax.sharding.get_abstract_mesh().shape[axis] for axis in vocabulary)
    return vocabulary if rows * shards >= 2 * whole else None


def _kept_apart(gathered: frozenset[str]) -> Callable[[jax.Array], jax.Array]:
    """`x`, a lookup's rows or their ids, placed apart from the `gathered` axes (`_rows_placed`)."""
    def apart(x: jax.Array) -> jax.Array:
        return constrained(x, _rows_placed(x, gathered))
    return apart


def _whole(x: jax.Array) -> jax.Array:
    """`x` on every device: resharded where an Explicit axis splits it, and
    constrained over the Auto axes."""
    placed = whole_spec(x, x.ndim)
    return constrain(x if placed is None else jax.sharding.reshard(x, placed), (None,) * x.ndim)



def modulation(conditioning, features: int, pieces: int, *, name: str, silu: bool = True,
               bias: bool = True, zero_init: bool = False, dtype: Dtype | None = None,
               precision: PrecisionLike = None, kernel_axes: LogicalAxes | None = None) -> jax.Array:
    """The adaLN projection of `conditioning`, `[..., pieces * features]`: SiLU, then one linear map,
    named `name` in the calling module so each family keeps its checkpoint's path, its kernel's logical
    axes `kernel_axes` (none by default). `silu` False projects the conditioning as it is (FlaxDiff
    0.2's DiT); `zero_init` starts it at zero, adaLN-Zero's identity block at the start of training."""
    return Dense(pieces * features, use_bias=bias, dtype=dtype, precision=precision, name=name,
                 kernel_init=nn.initializers.zeros if zero_init else nn.initializers.lecun_normal(),
                 dot_general=float32_dot_general, kernel_axes=kernel_axes)(
        activations.silu(conditioning) if silu else conditioning)


class Modulation(nn.Module):
    """Projects the conditioning as the source's `AdaLayerNormZero` family does: SiLU, then one linear
    layer (`modulation`, named `linear`).

    The output is `pieces` chunks of the width, in the source's order.
    """

    features: int
    pieces: int
    bias: bool = True
    zero_init: bool = False
    """Whether the projection starts at zero, adaLN-Zero's identity block, which
    Dew's own MM-DiT trains from; the published families load their weights."""
    dtype: Dtype | None = None
    precision: PrecisionLike = None

    @property
    def output_features(self) -> int:
        return self.pieces * self.features

    @nn.nowrap
    def model_flops(self, lengths, input_features: int | None = None) -> float:
        return projection_flops(lengths, self.features if input_features is None else input_features,
                                self.output_features)

    @nn.compact
    def __call__(self, conditioning):
        # Its output, the pieces of the width, splits as an MLP's hidden width does.
        projected = modulation(conditioning, self.features, self.pieces, name="linear", bias=self.bias,
                               zero_init=self.zero_init, dtype=self.dtype, precision=self.precision,
                               kernel_axes=("embed", "mlp"))
        return jnp.split(projected, self.pieces, axis=-1)


def padded_row(padding_idx: int | None, rows: int) -> int | None:
    """The row of a table of `rows` that `padding_idx` names, as torch's `nn.Embedding` reads it: a
    negative id counts from the table's end, one outside the table is refused, and None names none."""
    if padding_idx is None:
        return None
    if not -rows <= padding_idx < rows:
        raise ValueError(f"padding_idx {padding_idx} is outside the table of {rows} rows")
    return padding_idx % rows


class TokenEmbedding(nn.Embed):
    """Token lookup with cotangent accumulation in the parameter dtype."""

    padding_idx: int | None = None
    """The id whose row this lookup reads but never trains, as torch's `nn.Embedding(padding_idx=...)`
    leaves it: the row's gradient takes nothing from the places that read that id. A negative id
    counts from the table's end, as torch counts it; one outside the table is refused. None trains
    every row it reads."""

    def setup(self):
        # A frozen table its run holds as its rows' codes (`dew.quantization.coded_tables`), or one its
        # placement holds padded, is read as it is held (`dense.lookup_table`), else the one `nn.Embed` draws.
        self.embedding = lookup_table(self, 'embedding', self.embedding_init,
                                      (self.num_embeddings, self.features), self.param_dtype)

    def contracted(self) -> jax.Array:
        """The table as a product over all its rows reads it (a tied head's, a soft lookup's), on the device:
        its parameter itself; or, a frozen table held as its rows' codes (`CodedRows`, row 19592: a tied head
        sliced the codes' holder as a table), its rows decoded where the product reads them
        (`host_memory.decoded_whole`), so the product's operands, and the roundings of the logits and their
        cotangents, are the decoded table's (row 19623: its rows' scales applied past a bf16 product's
        rounding rounded them otherwise). One in host memory is brought to the device whole, as such a
        product reads every row."""
        table = self.embedding
        if isinstance(table, CodedRows):
            return decoded_whole(table)
        # The parameter itself where it lies on the device, which a narrowing read takes a copy of.
        if not isinstance(table, jax.Array):
            return jnp.asarray(table)
        return fetched(table) if on_host(table) else table

    def held(self) -> jax.Array | CodedRows:
        """The table as a vocabulary head holds it (`decoder_head.head_table`): `contracted`'s, but one held
        as its rows' codes or in host memory kept so where it lies, which the head's reader reads at the rows
        it reads (`protocols.OutputTable`): a few labels' columns those rows alone, a host table's crossing
        alone (`host_memory.rows_at`), a product over every row the whole table once (rows 19631, 19660)."""
        table = self.embedding
        held_apart = isinstance(table, CodedRows) or (isinstance(table, jax.Array) and on_host(table))
        return table if held_apart else self.contracted()

    @property
    def rows_dtype(self) -> jnp.dtype:
        """The dtype its lookup reads its rows in where the module states none: float32 for a table held as
        its rows' codes (`rows_at` decodes them so), the table's own otherwise."""
        table = self.embedding
        return jnp.dtype(jnp.float32 if isinstance(table, CodedRows) else table.dtype)

    def __call__(self, inputs: jax.Array) -> jax.Array:
        if not jnp.issubdtype(inputs.dtype, jnp.integer):
            raise ValueError("Input type must be an integer or unsigned integer.")
        # Relative indices and padding_idx address the model's vocabulary. A shard
        # layout may keep additional rows which no input token can address.
        padding = padded_row(self.padding_idx, self.num_embeddings)
        valid = None
        if self.embedding.shape[0] != self.num_embeddings:
            inputs = _from_the_first(inputs, self.num_embeddings)
            valid = (inputs >= 0) & (inputs < self.num_embeddings)
            inputs = jnp.where(valid, inputs, 0)
        if on_host(self.embedding):
            path = tuple(jax.tree_util.DictKey(name) for name in ("params", *self.path, "embedding"))
            axes = declared_axes(stored_path(path), 2) or (None, None)
            ids = jnp.zeros_like(inputs) if self.num_embeddings == 1 else inputs
            rows = host_rows(self.embedding, ids, self.dtype or self.rows_dtype, axes)
        elif isinstance(self.embedding, CodedRows):
            rows = rows_at(self.embedding, inputs).astype(self.dtype or jnp.float32)
        elif self.num_embeddings == 1:
            values = jnp.broadcast_to(self.embedding, (*inputs.shape, self.features))
            rows, = self.promote_dtype(values, dtype=self.dtype, inexact=False)
            if rows is None:
                raise ValueError("Embedding dtype promotion must return an array")
        else:
            rows = table_rows(self.embedding, inputs, self.dtype or self.embedding.dtype)
        if valid is not None:
            rows = jnp.where(valid[..., None], rows, jnp.nan)
        if padding is None:
            return rows
        ids = inputs if valid is not None else _from_the_first(inputs, self.num_embeddings)
        return jnp.where((ids == padding)[..., None], jax.lax.stop_gradient(rows), rows)


class FourierEmbedding(nn.Module):
    """Random Fourier features of a scalar per example: `[B]` to `[B, features]`,
    sines then cosines of the input against fixed Gaussian frequencies.

    The frequencies, already multiplied by `scale`, are the `constants`
    variable `frequencies`, so a checkpoint carries the table its weights
    learned against. `init` draws it from numpy's RandomState(42), which gives
    the same table on every jax version. A checkpoint converted from
    elsewhere brings its own: FlaxDiff 0.2 (commit 3e3497e, the code flaxdiff
    0.2.8 shipped) drew its with `jax.random.normal`, whose stream changed in
    jax 0.5.0, and FlaxDiff's main branch draws numpy's, as Dew does (commit
    63f2427).
    """
    features: int
    scale: float = 16
    dtype: Dtype | None = None
    """The model's compute dtype; the features are computed in
    `at_least_fp32` of it."""

    def setup(self):
        self.frequencies = self.variable(
            "constants", "frequencies",
            lambda: jnp.asarray(np.random.RandomState(42).normal(size=(self.features // 2,)),
                                dtype=jnp.float32) * self.scale)

    def __call__(self, x):
        x = jax.lax.convert_element_type(x, at_least_fp32(self.dtype))
        # 2 pi times the table is one rounded vector, as it was when the table
        # was a trace-time constant. Without the barrier XLA folds the 2 pi
        # into whatever scalar the caller scaled `x` by (EDM's 1/4) and the
        # sin/cos arguments round differently. A fence against that reassociation, which no marking of a
        # multiply-add's contraction stands in for (`precision.uncontracted`'s), so the barrier itself.
        angular = jax.lax.optimization_barrier(2 * jnp.pi * self.frequencies.value)
        return sinusoids(x[:, None] * angular[None, :])


def sinusoidal_time(time, features: int, *, dtype: DTypeLike, shift: float = 0, cosine_first: bool = True):
    """Embed a scalar timestep as `features` sinusoids: `[B]` to `[B, features]`,
    computed in `dtype` (`at_least_fp32` of the model's).

    `cosine_first` puts the cosines in the leading half, as SD1/2 and SDXL
    store them. `shift` moves the lowest frequency, the reference's
    `freq_shift`.
    """
    half = features // 2
    if features % 2 or half <= shift:
        raise ValueError("Time embedding width must be even and exceed twice the frequency shift")
    frequencies = jnp.asarray(sinusoid_frequencies(half, half - shift, dtype=dtype, exponential=True))
    return sinusoids(jnp.asarray(time, dtype).reshape(-1, 1) * frequencies[None], cosine_first=cosine_first)


class TimeProjection(nn.Module):
    """Two dense layers with the activation after each."""
    features: int
    activation: Callable = activations.gelu_tanh
    dtype: Dtype | None = None
    precision: PrecisionLike = None

    @nn.nowrap
    def _mlp(self, input_features: int):
        from .mlp import GatedMLP  # mlp reads this module's initializers

        return GatedMLP(self.features, self.features, in_features=input_features,
                        activation=self.activation, activation_after=True, use_bias=True,
                        names=("DenseGeneral_0", "DenseGeneral_1"), dtype=self.dtype,
                        precision=self.precision)

    @nn.nowrap
    def model_flops(self, lengths, input_features: int) -> float:
        return self._mlp(input_features).model_flops(lengths)

    @nn.compact
    def __call__(self, x):
        mlp = self._mlp(x.shape[-1])
        nn.share_scope(self, mlp)
        return mlp(x)


def torch_nearest_resize(x, height: int, width: int):
    """Resample `[B, H, W, C]` to `height` by `width`, torch's nearest rule.

    PyTorch's 'nearest' reads source index `floor(dst * src / dst_size)`,
    not the half-pixel coordinates of `jax.image.resize`, so a converted
    checkpoint only reproduces its reference through this arithmetic.
    """
    rows = jnp.arange(height) * x.shape[1] // height
    columns = jnp.arange(width) * x.shape[2] // width
    return jnp.take(jnp.take(x, rows, axis=1), columns, axis=2)


@overload
def torch_cubic_weights(t: np.ndarray) -> np.ndarray: ...


@overload
def torch_cubic_weights(t: jax.Array) -> jax.Array: ...


def torch_cubic_weights(t: np.ndarray | jax.Array) -> np.ndarray | jax.Array:
    """The weights of torch's bicubic interpolation (a = -0.75, `upsample_bicubic2d`) on the four taps
    around a source coordinate whose distance past its floor is `t` (NumPy or JAX, its dtype kept): the
    taps at floor - 1, floor, floor + 1 and floor + 2, in that order, on a new last axis."""
    a = -0.75

    def near(x):
        return ((a + 2) * x - (a + 3)) * x * x + 1

    def far(x):
        return ((a * x - 5 * a) * x + 8 * a) * x - 4 * a

    taps = [far(t + 1), near(t), near(1 - t), far(2 - t)]
    return np.stack(taps, axis=-1) if isinstance(t, np.ndarray) else jnp.stack(taps, axis=-1)


def _torch_bicubic_weights(size_in: int, size_out: int, antialias: bool, dtype: np.dtype) -> np.ndarray:
    """The `[size_out, size_in]` matrix of torch's bicubic interpolation along
    one axis, `align_corners=False`, in `dtype`, the dtype its input computes in.

    Without antialiasing each output reads four taps at half-pixel source
    coordinates, clamped at the border, with the cubic's a = -0.75; the
    coordinate and the weights are computed in `dtype` as torch's CPU kernel
    computes them in its input's (float32 for a float32 input, float64 for a
    float64 one), since at 256 pixels float32's rounding moves a weight by
    1e-5. With antialiasing the kernel is a = -0.5, widened by the scale when
    shrinking, and normalized."""
    real = np.dtype(dtype).type
    scale = real(size_in) / real(size_out)
    matrix = np.zeros((size_out, size_in), np.float64)
    if antialias:
        stretch = max(float(scale), 1.0)
        for i in range(size_out):
            center = float(scale) * (i + 0.5)
            low, high = max(int(center - 2 * stretch + 0.5), 0), min(int(center + 2 * stretch + 0.5), size_in)
            x = np.abs((np.arange(low, high) - center + 0.5) / stretch)
            weights = np.where(
                x < 1, (1.5 * x - 2.5) * x * x + 1, np.where(x < 2, ((-0.5 * x + 2.5) * x - 4) * x + 2, 0)
            )
            matrix[i, low:high] = weights / weights.sum()
        return matrix.astype(dtype)
    for i in range(size_out):
        source = scale * (real(i) + real(0.5)) - real(0.5)
        index = int(np.floor(source))
        t = real(source - real(index))
        for tap, weight in zip(range(index - 1, index + 3), torch_cubic_weights(np.asarray(t)), strict=True):
            matrix[i, min(max(tap, 0), size_in - 1)] += weight
    return matrix.astype(dtype)


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
"""The ImageNet pixel statistics, per RGB channel, that encoders trained on ImageNet read their
inputs under: transformers' `IMAGENET_DEFAULT_MEAN` and `IMAGENET_DEFAULT_STD`, written out since
importing those runs `transformers.utils`, which imports torch where it is installed (transformers
5.16.1, utils/generic.py), and image sampling imports this module with neither
(tests/test_imports.py)."""


def torch_bicubic_resize(x, height: int, width: int, *, antialias: bool = False):
    """Resample `[B, H, W, C]` to `height` by `width` as torch's
    `F.interpolate(mode="bicubic", align_corners=False)` does.

    `jax.image.resize`'s cubic is Keys' a = -0.5 and always antialiases a
    shrink; torch's is a = -0.75 and antialiases only when asked, so a vision
    encoder that resizes its input or its position table reproduces its
    reference only through this arithmetic, its weights in the dtype `x`
    computes in, at least float32, as torch's are in its input's."""
    dtype = np.dtype(at_least_fp32(x.dtype))
    rows = _torch_bicubic_weights(x.shape[1], height, antialias, dtype)
    columns = _torch_bicubic_weights(x.shape[2], width, antialias, dtype)
    return float32_einsum("oh,bhwc,pw->bopc", rows, x, columns, precision=exact_float32(None))


class Upsample(nn.Module):
    """Nearest-neighbour upsampling by `scale`, then a 3x3 convolution to `features`, a module named `conv`
    (its parameters' path, as the model owning them publishes it: a UNet's `Conv_0`, a KL autoencoder's
    `conv`)."""
    features: int
    scale: int
    dtype: Dtype | None = None
    precision: PrecisionLike = None
    conv: str = "Conv_0"

    @nn.nowrap
    def _convolution(self, **scope):
        return Conv(self.features, (3, 3), dtype=self.dtype, precision=self.precision,
                    **({"name": self.conv} if "parent" not in scope else {}), **scope)

    @nn.nowrap
    def model_flops(self, lengths, input_features: int) -> float:
        return self._convolution(parent=None).model_flops(lengths, input_features)

    @nn.nowrap
    def spatial_shape(self, shape: tuple[int, ...]) -> tuple[int, ...]:
        enlarged = (*tuple(size * self.scale for size in shape[:-1]), shape[-1])
        return self._convolution(parent=None).spatial_shape(enlarged)

    @nn.compact
    def __call__(self, x):
        # Each pixel repeated `scale` times along each spatial axis: nearest-neighbour upsampling by an
        # integer factor, which moves values and computes no index (`jax.image.resize`'s nearest computes
        # its source indices in float32, whatever the array's dtype).
        out = jnp.repeat(jnp.repeat(x, self.scale, axis=1), self.scale, axis=2)
        return self._convolution()(out)


class Downsample(nn.Module):
    """A stride-2 3x3 convolution to `features`."""
    features: int
    dtype: Dtype | None = None
    precision: PrecisionLike = None

    @nn.nowrap
    def _convolution(self, **scope):
        return Conv(self.features, (3, 3), strides=(2, 2), dtype=self.dtype,
                    precision=self.precision, **scope)

    @nn.nowrap
    def model_flops(self, lengths, input_features: int) -> float:
        return self._convolution(parent=None).model_flops(lengths, input_features)

    @nn.nowrap
    def spatial_shape(self, shape: tuple[int, ...]) -> tuple[int, ...]:
        return self._convolution(parent=None).spatial_shape(shape)

    @nn.compact
    def __call__(self, x):
        return self._convolution()(x)


class ResidualBlock(nn.Module):
    """Norm, activation, convolution, the projected time embedding added
    where the call gives one (an AutoencoderKL's blocks take none), norm,
    activation, convolution, plus the input (through a 1x1 convolution when
    the width changes). `norm_groups` of 0 swaps the group norms for RMS
    norms."""
    features: int
    kernel_size: tuple = (3, 3)
    activation: Callable = activations.silu
    norm_groups: int = 8
    dtype: Dtype | None = None
    precision: PrecisionLike = None
    norm_epsilon: float = 1e-4
    dropout: float = 0.0
    shortcut: str = "residual_conv"
    """The 1x1 convolution's name: Dew's UNets' `residual_conv`, or an AutoencoderKL's
    `conv_shortcut`, under which diffusers' Flax checkpoints load and are written as they are."""

    @nn.nowrap
    def spatial_shape(self, shape: tuple[int, ...]) -> tuple[int, ...]:
        return Conv(self.features, self.kernel_size, parent=None).spatial_shape(shape)

    @nn.nowrap
    def model_flops(self, lengths, input_features: int, time_features: int) -> float:
        """The declared convolutions, one time map per row and any learned skip."""
        conv = Conv(self.features, self.kernel_size, parent=None)
        count = conv.model_flops(lengths, input_features) + conv.model_flops(lengths, self.features)
        count += projection_flops(np.ones(np.shape(lengths), np.int64), time_features, self.features)
        if input_features != self.features:
            count += Conv(self.features, (1, 1), parent=None).model_flops(lengths, input_features)
        return count

    def setup(self):
        if self.norm_groups > 0:
            norm = partial(GroupNorm, self.norm_groups, epsilon=self.norm_epsilon, activation=self.activation,
                           dtype=self.dtype)
        else:
            norm = partial(RMSNorm, epsilon=self.norm_epsilon, activation=self.activation, dtype=self.dtype)
        self.norm1 = norm()
        self.norm2 = norm()

    @nn.compact
    def __call__(self, x: jax.Array, temb: jax.Array | None = None, *, train: bool = False):
        conv = partial(Conv, features=self.features, kernel_size=self.kernel_size,
                       strides=(1, 1), dtype=self.dtype, precision=self.precision)
        out = conv(name="conv1")(self.norm1(x))

        if temb is not None:
            temb = DenseGeneral(features=self.features, name="temb_projection",
                                dtype=self.dtype, precision=self.precision,
                                dot_general=float32_dot_general)(temb)
            out = out + temb[:, None, None, :]

        out = self.norm2(out)
        if self.dropout:
            out = Dropout(self.dropout)(out, deterministic=not train)
        out = conv(name="conv2")(out)

        residual = x
        if residual.shape != out.shape:
            residual = conv(kernel_size=(1, 1), name=self.shortcut)(residual)
        return out + residual
