"""A grouped product's rows and groups as its calls read them (`gemm.gemm`, `gemm_t`): a table's rows
(`Gather`), its outputs scattered or summed into their tokens (`scattered`), its routed rows, and its
matrices as every launch reads them (`as_groups`: a dense matrix's one group, a bank's, a stack of banks'
layers' groups along one axis)."""

import dataclasses
import functools
from typing import overload

import jax
import numpy as np
from jax import lax, numpy as jnp

from dew.nn.sharding import explicit_spec


@functools.partial(jax.tree_util.register_dataclass, data_fields=['table'], meta_fields=['slots', 'in_range'])
@dataclasses.dataclass(frozen=True)
class Gather:
    """A grouped product's rows at a table's entries (`gemm.gemm`'s `gather`, either operand's of
    `gemm.gemm_t`), entry `e` reading row `e // slots` of the rows it gathers from: a mixture of experts'
    sorted slots (its sort's `order`, `slots` its top-k) read as their tokens where they lie, the quotient
    taken in the producer's lanes as each entry is read (`rings.Rows.slots`), no table of tokens formed
    apart. `in_range`, the caller's statement that every row it names lies in `[0, rows)` (a sort's order of
    `rows * slots` slots): the launch reads the table as given, where any other's rows are first normalized
    as `x[rows]` reads them (`mosaic_gpu._row_table`). A plain int32 table is one of a slot a row, its rows
    normalized."""

    table: jax.Array
    slots: int = 1
    in_range: bool = False

    @property
    def shape(self) -> tuple[int, ...]:
        """The rows it names: one an entry."""
        return self.table.shape

    @property
    def rows(self) -> jax.Array:
        """Each entry's row as XLA's gathers read it: `table // slots`, the truncating quotient where the
        entries are in range (nonnegative: the floor's, no sign correction formed)."""
        if self.slots == 1:
            return self.table
        if self.in_range:
            return lax.div(self.table, jnp.asarray(self.slots, self.table.dtype))
        return self.table // self.slots


def gather_rows(gather) -> jax.Array:
    """A gather's rows as an array (`Gather.rows`): a plain table as it is."""
    return gather.rows if isinstance(gather, Gather) else gather


def rows_permuted(x: jax.Array, permutation: jax.Array, axis: int = 0) -> jax.Array:
    """`x`'s rows along `axis` at `permutation`'s order, placed as `x` is where an Explicit axis splits it
    (a permutation of its rows, whose placement its own is): JAX takes no gather of a split axis without its
    output's placement."""
    placed = explicit_spec(x)
    if placed is None:
        return jnp.take(x, permutation, axis=axis)
    return x.at[(slice(None),) * axis + (permutation,)].get(out_sharding=placed)


def rows_gathered_wide(x: jax.Array, rows: jax.Array | Gather) -> jax.Array:
    """`x`'s rows at `rows` (`x[rows]`, a `Gather`'s at its `Gather.rows`), whose transpose sums the
    cotangents of every place a row is read at wide (at least fp32) and rounds once: a token's routes
    (`gemm`'s portable gather, the expert exchange's, row 12396). Its value gathers the rows as they are,
    no wide copy of `x` made (`_wide_rows`); a wide `x`'s gather is its own."""
    from dew.nn.precision import at_least_fp32

    rows = gather_rows(rows)
    if jnp.dtype(at_least_fp32(x.dtype)) == jnp.dtype(x.dtype):
        return x[rows]
    return _wide_rows()(x, rows)


@functools.cache
def _wide_rows():
    """`rows_gathered_wide`'s gather of narrow rows bound with its reverse (`bind`'s stated reverse): the
    rows as they are, their meaning the gather of `x` widened (exact either way), and their cotangents
    summed into each row in at least fp32 and rounded once, JAX's own transpose of that widened gather."""
    from dew.nn.derivatives import Realization, Statement, bind
    from dew.nn.precision import at_least_fp32

    def meaning(x, rows):
        return x.astype(at_least_fp32(x.dtype))[rows].astype(x.dtype)

    def value(x, rows):
        return x[rows]

    def pulled(saved, operands, cotangent, live):
        del saved
        x, rows = operands
        wide = at_least_fp32(x.dtype)

        def cotangent_of(index: int):
            if index == 1:
                return jax.custom_derivatives.zero_from_primal(rows)
            held = jax.ShapeDtypeStruct.like(x).update(dtype=wide)
            (summed,) = jax.linear_transpose(lambda wide_x: wide_x[rows], held)(cotangent.astype(wide))
            return summed.astype(x.dtype)

        return tuple(cotangent_of(index) for index in live)

    return bind(Statement("test_rows_gathered_wide_holds_every_order", meaning=meaning),
                Realization(value, pulled=pulled))


def scattered(outs, scatter):
    """`outs` (one output or a tuple), each row `i` written at row `scatter[i]` (a product's `scatter`, a
    permutation, so every row is written once), as XLA's program and a launch's stores give them; as they
    are without one. An output an Explicit axis splits along its rows is read at the inverse permutation
    instead, placed as it was (`rows_permuted`): the same rows, where JAX takes no scatter into a split axis
    without its output's placement; a `kernels.combined.Combined`'s rows weighed and summed into their
    tokens, after its initial addend where it holds one."""
    if scatter is None:
        return outs
    # A combined product's rows summed into their tokens as XLA sums them, a meaning no launch differentiates
    # (`kernels.combined.weighted`; that module imports this package).
    from dew.nn.kernels.combined import Combined, weighted

    if isinstance(scatter, Combined):
        return weighted(outs, scatter.table, scatter.weights, scatter.initial)

    def written(out):
        if explicit_spec(out) is None:
            return jnp.zeros_like(out).at[scatter].set(out, unique_indices=True)
        return rows_permuted(out, jnp.argsort(scatter))

    return jax.tree.map(written, outs)


def routed_rows(group_sizes: jax.Array, rows: int) -> jax.Array:
    """Whether each of `rows` rows belongs to a group (`[rows]` bool): a grouped call's routed rows, the rest
    its padding, which its pullbacks give zero cotangent."""
    return jnp.arange(rows) < jnp.sum(group_sizes)


def as_groups(matrix: jax.Array) -> jax.Array:
    """`matrix` as a launch reads its matrices, `[groups, depth, width]` (each transposed where its call
    transposes them): a dense product's one matrix its one group, a bank of groups and a stack of dense
    layers' matrices as they are, and a stack of layers' banks (`gemm`'s `layer`) every layer's groups along
    one axis. Formed inside a launch's derivative, never before it: what the derivative keeps of a weight
    is the weight as its caller holds it, which a scan over a model's layers forwards from its stacked
    weights, where it stacked a grouped copy of each layer's weight every step (row 14192: a large share of a
    cold Qwen3.5-4B start's peak on a GH200). A settled matrix's one group remains settled:
    an engine's dense weights read ahead of a launch's wait as a bank's are."""
    if matrix.ndim == 2:
        # Imported where it is read: a dense layer's import loads no launch body (Mosaic GPU's among them).
        from dew.nn import derivatives

        return derivatives.settled_view(matrix[None], matrix)
    return matrix if matrix.ndim == 3 else matrix.reshape(grouped_shape(matrix.shape))


def shares_matrix(matrices: int, groups: int, *, stacked: bool = False) -> bool:
    """Whether a grouped call's groups all read its one matrix (`matrices` as `as_groups` holds them, one;
    several `groups`): its groups an epilogue's coordinates alone (a batch row's columns beside a product of
    every row by one weight, `adapted_read.shifted`), its matrix read once a tile as any group's, its kernel
    gradient one sum over the routed rows (`routed_group`), never a matrix a group. A stack's layer read from
    its first matrix (`stacked`) never: a layer of one matrix every group shares is that matrix's call
    (`gemm.gemm` takes it so), each launch, price and pullback reading the one geometry its shape states."""
    return not stacked and matrices == 1 and groups > 1


def routed_group(group_sizes: jax.Array | np.ndarray) -> jax.Array | np.ndarray:
    """One group of every row `group_sizes` routes, on the host where they are: a call whose groups share one
    matrix as its products take it (`shares_matrix`), rows past the routed ones none of it."""
    if isinstance(group_sizes, np.ndarray):
        return np.sum(group_sizes, keepdims=True, dtype=np.int32)
    return jnp.sum(group_sizes, keepdims=True, dtype=jnp.int32)


def banks_shared(matrices: tuple) -> bool:
    """Whether each of a call's matrices side by side (`gemm.gemm`'s `beside`) is one matrix its groups share,
    so the call's groups are one of its routed rows with theirs (`product_sizes`, row 17888)."""
    return all(grouped_shape(each.shape)[0] == 1 for each in matrices)


@overload
def product_sizes(group_sizes: np.ndarray, matrices: int, *, stacked: bool = ...,
                  read: bool = ...) -> np.ndarray: ...


@overload
def product_sizes(group_sizes: jax.Array, matrices: int, *, stacked: bool = ...,
                  read: bool = ...) -> jax.Array: ...


def product_sizes(group_sizes: jax.Array | np.ndarray, matrices: int, *, stacked: bool = False,
                  read: bool = False) -> jax.Array | np.ndarray:
    """`group_sizes` as a call's products take them: one group of every routed row where its groups share its
    one matrix (`shares_matrix`; `stacked`, a stack's layer, never) and no hook reads them (`read`), the
    plain product every route takes (`routed_group`: CUTLASS's and XLA's products a matrix a group, rows
    17875 and 17892), packed or not; else as they are. Its hooks read the call's groups as given."""
    if not read and shares_matrix(matrices, group_sizes.shape[0], stacked=stacked):
        return routed_group(group_sizes)
    return group_sizes


def layer_matrices(rhs, paired, group_sizes, layer) -> tuple:
    """A grouped call's matrix and its pair's as its launches read them, and its stack's `layer` left: a
    stack's layer (`gemm.gemm`'s `[layers, matrices, depth, width]` at `layer`, a packed stack's each leaf's
    alike: `nvfp4_product`'s) of one matrix its groups all share (`shares_matrix`) that matrix's call (a
    slice of one matrix, its gradient the stack's at the layer, zero at every other), no layer left, so
    every launch, price and pullback reads its geometry from its operand, none a next layer's matrix for its
    next group (row 17892); every other call as it is. Refused where a
    stack's layer holds fewer matrices than its groups (they read its first, one each, the rest unread) or a
    bank's are not one a group, and are not one matrix its groups share, as XLA's product is."""
    if group_sizes is None:
        return rhs, paired, layer
    held, groups = rhs.shape[1] if layer is not None else grouped_shape(rhs.shape)[0], group_sizes.shape[0]
    if (held < groups if layer is not None else held != groups) and not shares_matrix(held, groups):
        raise ValueError(f"a grouped call of {groups} groups reads a matrix a group or one they share, not "
                         f"{held}")
    if layer is None or not shares_matrix(held, groups):
        return rhs, paired, layer
    layers = (None if matrix is None else jax.tree.map(
        lambda leaf: lax.dynamic_index_in_dim(leaf, layer, 0, keepdims=False), matrix)
        for matrix in (rhs, paired))
    return (*layers, None)


def gradient_groups(matrix, group_sizes, plain: dict) -> tuple:
    """The groups a kernel gradient of `matrix` sums over and whether its groups share it (`shares_matrix`, a
    stack's layer never: `layer_matrices`): none a dense call's (`plain['dense']`), one of the routed rows
    where they share it, else the call's."""
    if plain['dense']:
        return None, False
    if shares_matrix(matrix.shape[0], group_sizes.shape[0], stacked=plain['first'] is not None):
        return routed_group(group_sizes), True
    return group_sizes, False


def grouped_shape(shape: tuple[int, ...]) -> tuple[int, ...]:
    """The shape `as_groups` gives a matrix of `shape`: a dense matrix's one group, a bank's as it is, a
    stack of banks' every layer's groups by their count (not inferred: a stack of no depth or width holds no
    entries)."""
    if len(shape) == 2:
        return (1, *shape)
    if len(shape) == 3:
        return tuple(shape)
    layers, groups, *rest = shape
    return (layers * groups, *rest)


def group_offsets(sizes) -> jax.Array:
    """A grouped launch's group bounds, `[groups + 1]` int32: each group's rows from the running sum of
    `sizes`, as Rime's grouped GEMMs read their groups, int32 under x64 too (a sum's default type its
    widest integer's)."""
    ends = jnp.cumsum(jnp.asarray(sizes, jnp.int32), dtype=jnp.int32)
    return jnp.concatenate([jnp.zeros((1,), jnp.int32), ends])


def grouped_spec(array: jax.Array | jax.ShapeDtypeStruct | np.ndarray) -> jax.ShapeDtypeStruct:
    """`as_groups(array)`'s type, by `grouped_shape`, for a bank's matrices' leaves (two axes or more; a
    leaf of fewer, a scale, as it is): no program traced to read it (`jax.tree.map` of it over a bank)."""
    shape = tuple(int(extent) for extent in array.shape)
    return jax.ShapeDtypeStruct(grouped_shape(shape) if len(shape) >= 2 else shape, array.dtype)


def cotangent_aval(primal_or_aval):
    """Explicit cotangent aval for `primal_or_aval` (an array, tracer, `ShapeDtypeStruct`, or aval)."""
    from jax import core as jax_core

    if isinstance(primal_or_aval, jax.ShapeDtypeStruct):
        return jax_core.ShapedArray(
            primal_or_aval.shape, primal_or_aval.dtype, sharding=primal_or_aval.sharding).to_ct_aval()
    if isinstance(primal_or_aval, jax_core.ShapedArray):
        return primal_or_aval
    return jax.typeof(primal_or_aval).to_ct_aval()


def as_cotangent_placement(gradient: jax.Array, primal_or_aval) -> jax.Array:
    """Restore `gradient` to `primal_or_aval`'s Explicit cotangent placement (`to_ct_aval()`), delegating
    replicated/sharded-to-unreduced lowering directly to `jax.sharding.reshard` (`placed_like`)."""
    from ..sharding import placed_like

    return placed_like(gradient, cotangent_aval(primal_or_aval))


def align_cotangent_pair(first: jax.Array, second: jax.Array, target) -> tuple[jax.Array, jax.Array]:
    """Align two Explicit cotangent contributions to `target`'s cotangent placement when their full
    Explicit sharding specs (partitions or `unreduced`) disagree."""
    from dew.mesh import explicit_placement

    p0 = explicit_placement(jax.typeof(first))
    p1 = explicit_placement(jax.typeof(second))
    if p0 == p1:
        return first, second
    return as_cotangent_placement(first, target), as_cotangent_placement(second, target)


def compatible_added(prior: jax.Array, d: jax.Array, matrix: jax.Array, *,
                     transpose_rhs: bool, unreduced: frozenset[str]) -> bool:
    """Whether `prior` can fuse into `d @ matrix`'s `_added` epilogue without losing a requested
    partial contraction or clashing on Explicit free-axis partitions."""
    from dew.mesh import explicit_placement, mesh_axes, spec_partitions

    pp = explicit_placement(jax.typeof(prior))
    dp = explicit_placement(jax.typeof(d))
    mp = explicit_placement(jax.typeof(matrix))
    if pp is None and dp is None and mp is None:
        return True
    if pp is not None and pp.spec.unreduced:
        return False
    if dp is None or mp is None:
        return pp is None
    d_parts = spec_partitions(dp.spec, d.ndim)
    m_parts = spec_partitions(mp.spec, matrix.ndim)
    m_contract = -1 if transpose_rhs else -2
    m_free = -2 if transpose_rhs else -1
    if unreduced and (unreduced & set(mesh_axes(d_parts[-1])) & set(mesh_axes(m_parts[m_contract]))):
        return False
    if set(mesh_axes(d_parts[-2])) & set(mesh_axes(m_parts[m_free])):
        return False
    if pp is None:
        return True
    p_parts = spec_partitions(pp.spec, prior.ndim)
    return p_parts[-2] == d_parts[-2] and p_parts[-1] == m_parts[m_free]


def select_placed(mask: jax.Array, on_true: jax.Array, on_false: jax.Array | None = None) -> jax.Array:
    """`jnp.where(mask, on_true, on_false)` preserving Explicit `reduced`/`unreduced` metadata
    (bypassing `jnp.where`'s `broadcast_shardings`, which rejects `reduced`/`unreduced` specs)."""
    from dew.mesh import explicit_placement

    from ..sharding import placed_like

    placed = explicit_placement(jax.typeof(on_true))
    if placed is None or (not placed.spec.unreduced and not placed.spec.reduced):
        return jnp.where(mask, on_true, jnp.zeros((), on_true.dtype) if on_false is None else on_false)
    cond = jax.sharding.reshard(
        jnp.broadcast_to(mask, on_true.shape),
        jax.sharding.NamedSharding(placed.mesh, jax.sharding.PartitionSpec(*placed.spec.partitions)),
    )
    if on_false is None:
        other = placed_like(jnp.zeros_like(on_true), jax.typeof(on_true))
    elif on_false.shape != on_true.shape:
        other = jax.lax.broadcast_in_dim(
            on_false, on_true.shape, tuple(range(on_true.ndim)), out_sharding=jax.typeof(on_true).sharding)
    else:
        other = on_false
    return jax.lax.select(cond, on_true, other)


def as_given(gradient: jax.Array, matrix: jax.Array) -> jax.Array:
    """A kernel gradient of `as_groups(matrix)` in `matrix`'s own shape and Explicit cotangent placement."""
    if matrix.ndim == 2:
        shaped = jnp.squeeze(gradient, 0)
    else:
        shaped = gradient if matrix.ndim == 3 else gradient.reshape(matrix.shape)
    return as_cotangent_placement(shaped, matrix)


def grouped_call(lhs, rhs, paired, group_sizes, layer=None, *, groups_read: bool = True) -> tuple:
    """A call's matrix and its pair's as its launches read them, its group sizes (a dense product's one
    group of every row) and the first group's matrix index where stacked (`layer_matrices`)."""
    rhs, paired, layer = layer_matrices(rhs, paired, group_sizes, layer)
    sizes = jnp.full((1,), lhs.shape[0], jnp.int32) if group_sizes is None else group_sizes.astype(np.int32)
    if group_sizes is not None:
        sizes = product_sizes(sizes, grouped_shape(rhs.shape)[0], stacked=layer is not None, read=groups_read)
    stored = 1 if group_sizes is None else rhs.shape[1]
    return rhs, paired, sizes, None if layer is None else jnp.asarray(layer, jnp.int32) * stored


def held_sizes(group_sizes):
    """Return host NumPy group sizes where already static, else the traced sizes."""
    if isinstance(group_sizes, np.ndarray):
        return lambda traced: group_sizes
    return lambda traced: traced


def matrices_grouped(rhs, paired, beside: tuple) -> tuple:
    """A `gemm` call's matrices as its launches read them (`as_groups`): its own, its pair's, beside."""
    return as_groups(rhs), None if paired is None else as_groups(paired), tuple(map(as_groups, beside))
