"""A layer's projections through the GEMM template (`dot_general`, as flax's `Dense` takes a product): its
matrix product in the run's low-precision recipe where its role takes it (`recipe_projection`: the blockwise
FP8, MXFP8 and NVFP4 recipes, each quantizing its operands and differentiated by its own products, a surrogate
of the quantized product's derivative), else through the template's dense product (`gemm.gemm`) where a
launch takes any of its products, else XLA's own program."""

import collections
import contextlib
import contextvars
import enum
import functools
import itertools
import math
from collections.abc import Callable, Collection, Hashable, Iterator, Sequence
from typing import Literal, NamedTuple

import jax
import jax.numpy as jnp
from flax.typing import PrecisionLike
from jax.ad_checkpoint import checkpoint_name
from jax.typing import DTypeLike

from dew import _cache
from dew._facts import Held
from dew.algebra import bits
from dew.mesh import mesh_axes, spec_axes
from dew.nn.derivative_kinds import KernelGlue, Protected, Surrogate
from dew.nn.derivatives import Realization, Reverse, Statement, bind, marked, with_gradients_formed
from dew.nn.kernels import generation, selection
from dew.nn.kernels.formats import Laid, MxFp8, NvFp4Block, _row_scales, scales_in_tiles
from dew.nn.kernels.gemm import (
    BLOCKWISE_MX,
    MXFP8,
    NVFP4_BLOCK_OP,
    ScaledPlan,
    blockwise_fp8_finished,
    blockwise_fp8_kernel_gradient,
    blockwise_fp8_product,
    epilogue_capable,
    gemm,
    gemm_t,
    gradient_plan,
    scaled_plan,
)
from dew.nn.kernels.templates.gemm import as_given, as_groups, launched_whole
from dew.nn.kernels.templates.hooks import NO_HOOK, Hook, Side
from dew.nn.kernels.templates.product import MXFP8 as MX_BLOCKS, NVFP4 as NVFP4_BLOCKS, SCALE_DEPTH, declared
from dew.nn.precision import at_least_fp32, biased, biased_value, rounded_operand
from dew.nn.residuals import GATHERED_WEIGHTS, RETAINED, Residual, keeps_gathered, offer
from dew.nn.sharding import (
    auto_part,
    automatic_axes,
    constrained,
    explicit_placement,
    explicit_spec,
    on_shards,
    placed_layout,
    placed_like,
    reductions_dropped,
    rows_on_mesh,
    shard_shapes,
    spec_partitions,
    spread_apart,
    stacked_axes,
    stored_path,
    sums_taken,
    vmapped_axes,
    whole_first,
)


@whole_first
def blockwise_fp8_projection(x: jax.Array, w: jax.Array, group_blocks: jax.Array, *, out_dtype,
                             interpret_on_cpu: bool = False) -> jax.Array:
    """Each group's rows of `x` (`[rows, depth]`) times its matrix of `w` (`[groups, depth, width]`, or one
    group's `[depth, width]`, `as_groups`) in DeepSeek-V3's blockwise FP8 recipe (row 2513): `x` quantized to
    E4M3 a 1 x 128 tile at a time along the depth and `w` a 128 x 128 block at a time (power-of-two scales,
    `rows_quantized`, `blocks_quantized`), their product `blockwise_fp8_product`. Its gradients are the
    recipe's own FP8 products: the input's the cotangent quantized 1 x 128 along the width times the blocks
    transposed, the matrices' the rows and the cotangent each quantized 1 x 128 along the rows
    (`blockwise_fp8_kernel_gradient`), a surrogate of the quantized product's derivative (straight through
    each rounding). Group `g` holds `group_blocks[g]` whole 128-row blocks, in order: `rows` is 128 times
    their sum (a recipe pads each group's rows)."""
    return _blockwise_projection(x, w, group_blocks, jnp.dtype(out_dtype), interpret_on_cpu)


def recipe_refusal(depth: int, width: int) -> selection.Refusal | None:
    """Why the run's low-precision recipe (`dew.nn.numerics.recipe_role`) does not take a `depth` x `width`
    projection traced in its role, None where it takes it: the run trains in none, its role keeps the run's
    dtypes (a router's, a head's), or the widths hold no whole blocks of the recipe's. The one decision
    `recipe_projection` and a join of projections (`recipe_takes`, `dew.nn.joined.Projections.recipe`)
    read."""
    from dew.nn.numerics import recipe_role

    if (held := recipe_role()) is None:
        return selection.Refusal("no_recipe", "the run trains in no low-precision recipe", kind="handoff")
    recipe, role = held
    block = RECIPES[recipe.recipe].block
    if role not in recipe.roles:
        return selection.Refusal("kept_role", f"a {role or 'role-less'} projection keeps the run's dtypes "
                                 f"under {recipe.recipe}", kind="handoff")
    if depth % block or width % block:
        return selection.Refusal("block_shape", f"a {depth} x {width} projection holds no whole "
                                 f"{block}-wide blocks", kind="handoff")
    return None


def recipe_takes(depth: int, width: int) -> bool:
    """Whether the run's low-precision recipe takes a `depth` x `width` projection traced in its role
    (`recipe_refusal`)."""
    return recipe_refusal(depth, width) is None


def recipe_joins(shapes: Sequence[tuple[int, ...]]) -> bool | None:
    """Whether one recipe product of projections' columns side by side (`joined_columns`) quantizes them as
    each apart, by their matrices' `[..., depth, width]` `shapes`, under the run's recipe in the role traced
    (`recipe_takes`, of each and of their join): None where it takes none of them, joined or apart (each
    its plain product); True where it takes each and their join and scales them by their blocks alone, or
    by each one's own tensor scale (NVFP4's, `joined_columns`); False where it takes them unalike (train 928
    F1: two 16-wide gates no MXFP8 block takes, joined 32 wide, which one does) or reads delayed tensor
    scales, each projection's rows quantized at its own amax history's (`dense.amax_history`), which one
    product reads none of. The one decision a join of a layer's projections (`dew.nn.joined`) and an
    expert MLP's gate and up (`recipe_joined`) read."""
    from dew.nn.numerics import recipe_role

    joined = (shapes[0][-2], sum(shape[-1] for shape in shapes))
    takes = [recipe_takes(*shape[-2:]) for shape in (*shapes, joined)]
    if not any(takes):
        return None
    held = recipe_role()
    return all(takes) and held is not None and held[0].tensor_scaling != "delayed"


def recipe_keeps(depth: int, width: int, spans: Sequence[tuple[int, int]]) -> bool:
    """Whether a `depth` x `width` projection's output columns in `spans` (`[start, end)` each, side by side)
    multiplied alone are those columns of its whole product, forward and backward, under the run's
    low-precision recipe (`dew.nn.dense.column_product`, row 15047): where the recipe takes neither the whole
    nor the columns, each is the plain product; where it takes the whole, each span's edges on the recipe's
    blocks along the width (`Recipe.block`: blockwise FP8's 128-column weight blocks, MXFP8's and NVFP4's
    cotangent blocks of 32 and 16 the input's gradient quantizes along the width), NVFP4's weight tensor scale
    the whole matrix's (`kept_columns`). False where it takes one and not the other, or a span cuts its
    blocks."""
    from dew.nn.numerics import recipe_role

    held = recipe_role()
    whole = recipe_takes(depth, width)
    part = recipe_takes(depth, sum(end - start for start, end in spans))
    if held is None or not whole:
        return not part
    block = RECIPES[held[0].recipe].block
    return part and all(start % block == 0 and end % block == 0 for start, end in spans)


_JOINED: contextvars.ContextVar[tuple[int, ...] | None] = _cache.outside_pricing(
    contextvars.ContextVar("joined_columns", default=None))
"""The widths of the projections whose kernels the product traced within `joined_columns` holds side by side,
None outside one."""


@contextlib.contextmanager
def joined_columns(widths: Sequence[int]) -> Iterator[None]:
    """Within the block, the one recipe product traced (`recipe_projection`) holds the columns of projections
    `widths` wide each, side by side, as its matrix holds them (`dew.nn.joined`'s product of them): a recipe
    whose scales each tensor takes whole (NVFP4's) quantizes each one's columns and cotangent as its own
    (`nvfp4_projection`'s `spans`, row 16536); every other recipe's scales are its blocks', which no
    projection's columns straddle (`recipe_joins`)."""
    token = _JOINED.set(tuple(widths))
    try:
        yield
    finally:
        _JOINED.reset(token)


def recipe_joined(rows: jax.Array | MxFp8, matrices: tuple[jax.Array, ...],
                  group_sizes: jax.Array | None = None, *, out_dtype,
                  rounded_to: DTypeLike | None = None) -> tuple[jax.Array, ...] | None:
    """`recipe_projection` of the same `rows` by each of `matrices` (each `[in, out_i]`, or experts'
    `[groups, in, out_i]` its `group_sizes` count) as one product of their columns side by side
    (`joined_columns`: each its own tensor's under NVFP4, every other recipe's blocks none straddles), so the
    rows are laid in whole blocks and quantized once for them all, as are their kernel gradients' rows, and
    one launch takes each product: an expert MLP's gate and up projections. Each matrix's output apart; None
    where the one product would not quantize them as apart (`recipe_joins`), each its own then. `rounded_to`,
    `recipe_projection`'s."""
    if not recipe_joins([matrix.shape for matrix in matrices]):
        return None
    widths = [matrix.shape[-1] for matrix in matrices]
    with joined_columns(widths):
        out = recipe_projection(rows, jnp.concatenate(matrices, axis=-1), group_sizes, out_dtype=out_dtype,
                                rounded_to=rounded_to)
    return None if out is None else tuple(jnp.split(out, list(itertools.accumulate(widths))[:-1], axis=-1))


def kept_columns(matrix: jax.Array, columns: Callable[[jax.Array], jax.Array] | None
                 ) -> tuple[jax.Array, dict[str, jax.Array]]:
    """`columns(matrix)`, the columns a product keeps (`recipe_keeps`), and what the run's recipe takes of the
    whole `matrix` to quantize those columns as it quantizes them in it (`recipe_projection`'s keywords): an
    NVFP4 recipe's weight tensor scale, the whole matrix's largest magnitude's (`bits.nvfp4_tensor_scale`,
    `NvFp4Block.quantized`'s), a constant of the step; none for a recipe whose scales are its blocks' alone,
    nor without `columns`."""
    from dew.nn.numerics import recipe_role

    if columns is None:
        return matrix, {}
    held = recipe_role()
    if held is None or not RECIPES[held[0].recipe].tensor_scaled or not recipe_takes(*matrix.shape[-2:]):
        return columns(matrix), {}
    # The whole matrix's tensor scale alone (`NvFp4Block.quantized`'s, of its largest magnitude), no
    # quantization of it.
    matrix = reductions_dropped(sums_taken(matrix))
    largest = jnp.max(jnp.abs(matrix.astype(at_least_fp32(matrix.dtype))))
    return columns(matrix), {"weight_scale": jax.lax.stop_gradient(bits.nvfp4_tensor_scale(largest))}


def _recipe_map(rows: jax.Array) -> jax.sharding.PartitionSpec | None:
    """The placement a recipe's map runs `rows`' shards at (`[..., depth]`, a layer's tokens as they lie or a
    product's rows): their leading dimensions' (`sharding.rows_on_mesh`: their Explicit axes and the Auto
    axes their layout lays them on that divide what they leave, rows typed `P("fsdp")` beside an Auto data
    axis split on both, where each data shard's rows ran twice, row 17368; a sequence axis's tokens their
    own), every other active axis replicating a device's rows (four decode rows on fsdp and data, which a
    sequence axis splits no further), the first dimension's shards in the order their rows lie
    (`local_sizes`). Rows no axis splits are mapped whole where an enclosing vmap's axes are the only
    automatic ones (`_row_axes`: a pipeline stage's, each device its own lane's); None otherwise: no map."""
    split = rows_on_mesh(rows)
    return split if any(split) or (automatic_axes() and not _row_axes()) else None


def _row_count(rows: jax.Array | MxFp8) -> int:
    return rows.codes.shape[0] if isinstance(rows, MxFp8) else rows.shape[0]


def _zero_e8m0(shape: tuple[int, ...]) -> jax.Array:
    """Zero-row E8M0 scale bytes (`0x00`, matching `mxfp8_scale_bytes(0)`)."""
    return jax.lax.bitcast_convert_type(jnp.zeros(shape, jnp.uint8), MX_BLOCKS.scale)


def _padded_rows(rows: jax.Array | MxFp8) -> jax.Array | MxFp8:
    """Pad dense rows to whole scale blocks, preserving an already aligned MX operand."""
    count = _row_count(rows)
    extra = -count % SCALE_DEPTH if count else SCALE_DEPTH
    if not extra:
        return rows
    if not isinstance(rows, MxFp8):
        return jnp.pad(rows, ((0, extra), (0, 0)))
    scales = _row_scales(rows)
    codes = jnp.pad(rows.codes, ((0, extra), (0, 0)))
    return MxFp8(codes, jnp.concatenate([scales, _zero_e8m0((extra, scales.shape[1]))], axis=0))


def _mx_rows_operand(x: jax.Array | MxFp8, *, tiled: bool) -> MxFp8:
    """`x` as an `MxFp8` product operand: plain rows quantized once, or carried typed codes and scales kept
    without decoding or re-quantizing (tiling scales only when the selected product reads tiled scales;
    row 17855)."""
    if not isinstance(x, MxFp8):
        return MxFp8.quantized(x, tiled=tiled)
    if tiled and not x.tiled:
        return MxFp8(x.codes, scales_in_tiles(x.scales), tiled=True)
    if not tiled and x.tiled:
        return MxFp8(x.codes, _row_scales(x))
    return x


_SPLIT: contextvars.ContextVar[tuple[str, ...]] = _cache.outside_pricing(
    contextvars.ContextVar("rows_split", default=()))


@contextlib.contextmanager
def rows_split_over(axes: Collection[str]) -> Iterator[None]:
    """The recipe products called within: a map's body splitting their rows over the manual `axes` (no stage
    axis), each share's current NVFP4 scales the whole tensors' (`split`), as one device quantizes them."""
    token = _SPLIT.set(tuple(sorted(axes)))
    try:
        yield
    finally:
        _SPLIT.reset(token)


def _row_domain(spec: jax.sharding.PartitionSpec) -> tuple[str, ...]:
    """The axes splitting a recipe map's rows at `spec`: an enclosing map's stated ones and its own."""
    return tuple(sorted({*stated_row_axes(), *spec_axes(spec)}))


def stated_row_axes() -> tuple[str, ...]:
    """The manual axes an enclosing map states split its recipe products' rows (`rows_split_over`): none
    outside one or in an exchange's rounds. A vote among products spans them, so each member reaches them."""
    return _SPLIT.get()


def recipe_projection(rows: jax.Array | MxFp8, matrix: jax.Array, group_sizes: jax.Array | None = None, *,
                      out_dtype, bias: jax.Array | None = None, tensor_scale: jax.Array | None = None,
                      weight_scale: jax.Array | None = None, rounded_to: DTypeLike | None = None
                      ) -> jax.Array | None:
    """`rows @ matrix` in the run's low-precision recipe (`dew.nn.numerics.recipe_role`), where the
    projection's role takes it: a dense projection's (`matrix` `[in, out]`, every row its one group's) or
    experts' (`[groups, in, out]`, `group_sizes` counting each group's leading rows, any past their sum
    outside every group), each group's rows padded with zero rows to whole 128-row blocks, multiplied by the
    recipe's projection (`RECIPES`) and the padding dropped, a row outside every group zero; `bias`, each
    group's `[groups, out]`, added to its rows' fp32 sums, the output rounded once after. None where the run
    trains in no recipe or the recipe does not take the projection: its role keeps the run's dtypes (a
    router's, a head's) or its widths hold no whole blocks of the recipe's, each such projection's route
    reported with the reason. `tensor_scale`, the rows' NVFP4 tensor scale under the run's delayed scaling
    (`LowPrecision.tensor_scaling`, `delayed_tensor_scale` of the run's amax history), which it requires and
    no other recipe takes (row 12721). `weight_scale`, the matrix's NVFP4 tensor scale in place of its own,
    where it is columns of a matrix the recipe scales whole (`kept_columns`); no other recipe takes one.
    `rounded_to`, the dtype the matrix's values are taken in (a wider master's compute values,
    `precision.rounded_operand`'s, its gradient the master's dtype): rounded as MXFP8's quantization reads
    them, no copy of them made; every other recipe's quantization reads them rounded first."""
    return _recipe_projection(rows, matrix, group_sizes, out_dtype=out_dtype, bias=bias,
                              tensor_scale=tensor_scale, weight_scale=weight_scale, rounded_to=rounded_to,
                              split=stated_row_axes())


def _recipe_projection(rows: jax.Array | MxFp8, matrix: jax.Array, group_sizes: jax.Array | None = None, *,
                       out_dtype, bias: jax.Array | None = None, tensor_scale: jax.Array | None = None,
                       weight_scale: jax.Array | None = None, rounded_to: DTypeLike | None = None,
                       split: tuple[str, ...] = ()) -> jax.Array | None:
    """`recipe_projection`'s body, each device's share of rows a recipe's map splits over the manual `split`
    axes (`_projected_apart`, `recipe_general`'s): a current-scaled NVFP4 recipe's tensor scales of the
    shares the whole tensors' (`bits.nvfp4_own_scale`'s peak over every share), forward and reverse."""
    from dew.nn.numerics import recipe_role

    held, refusal = recipe_role(), recipe_refusal(*matrix.shape[-2:])
    if held is None or refusal is not None:
        if held is not None:  # a run's recipe that leaves this projection: its route reported
            generation.route(RECIPES[held[0].recipe].choice, kernel="unquantized", preferred=held[0].recipe,
                             refusal=refusal)
        return None
    recipe = held[0]
    if (recipe.tensor_scaling == "delayed") != (tensor_scale is not None):
        raise ValueError("a delayed-scaling NVFP4 recipe's projection takes its rows' tensor scale, and only "
                         "it does (`LowPrecision.tensor_scaling`)")
    taken = RECIPES[recipe.recipe]
    # Quantization and its zero padding see complete values, including a projection's
    # input formed from partial sums on an Explicit mesh. Decide the recipe first.
    rows, matrix, bias, tensor_scale, weight_scale = reductions_dropped(
        sums_taken((rows, matrix, bias, tensor_scale, weight_scale)))
    edge = SCALE_DEPTH
    spec = _recipe_map(rows.codes if isinstance(rows, MxFp8) else rows)
    if isinstance(rows, MxFp8) and (recipe.recipe != "mxfp8" or spec is not None):
        rows = rows.decoded(out_dtype)
    if weight_scale is not None and not taken.tensor_scaled:
        raise ValueError("a weight tensor scale is NVFP4's, and only its recipe takes one (`kept_columns`)")
    if rounded_to is not None and recipe.recipe != "mxfp8":
        # A quantization that reads no rounding of its own takes the rounded values.
        matrix, rounded_to = rounded_operand(matrix, rounded_to), None
    rounding = {} if rounded_to is None else {"rounded_to": rounded_to}
    if spec is not None:
        assert not isinstance(rows, MxFp8)
        return _projected_apart(rows, matrix, group_sizes, out_dtype=out_dtype, bias=bias, spec=spec,
                                tensor_scale=tensor_scale, weight_scale=weight_scale, **rounding)
    groups, count = (1 if matrix.ndim == 2 else matrix.shape[0]), _row_count(rows)
    # A biased product's sums stay fp32 through the bias, as the template's epilogue adds it (moe's
    # `_biased`): one rounding of the whole.
    summed_dtype = out_dtype if bias is None else jnp.float32
    scaled: dict[str, jax.Array | tuple[int, ...] | tuple[str, ...]] = {
        name: jnp.asarray(scale, jnp.float32)
        for name, scale in (("tensor_scale", tensor_scale), ("weight_scale", weight_scale))
        if scale is not None}
    if taken.tensor_scaled and (spans := _JOINED.get()) is not None:
        # Several projections' columns, each its own tensor's (`joined_columns`).
        if sum(spans) != matrix.shape[-1]:
            raise ValueError(f"a product of projections {list(spans)} wide side by side is "
                             f"{matrix.shape[-1]} wide, whose columns no projection's tensor scale states")
        scaled["spans"] = spans
    if taken.tensor_scaled and split:
        # Each share's current scales the whole tensors' (`bits.nvfp4_own_scale` over `split`).
        scaled["split"] = split
    if group_sizes is None and groups == 1:
        # A dense projection's rows its one group's, laid in whole blocks as `recipe_chain` lays them, one
        # block at least (an empty call's): the product at its own rows, its padding dropped.
        laid = _padded_rows(rows)
        product = taken.projection(laid, matrix, jnp.asarray([_row_count(laid) // edge], jnp.int32),
                                   out_dtype=summed_dtype, **scaled, **rounding)[:count]
        return (product if bias is None else product + bias[0].astype(jnp.float32)).astype(out_dtype)
    layout = _group_layout(count, group_sizes, groups)
    # The matrix as held, grouped inside the recipe's derivative (`as_groups`, row 14192).
    product = taken.projection(layout.laid(rows), matrix, layout.blocks, out_dtype=summed_dtype,
                               **scaled, **rounding)
    out = layout.restored(product)
    if bias is not None:
        out = out + bias.at[layout.group].get(mode="fill", fill_value=0).astype(jnp.float32)
    return out.astype(out_dtype)


class _GroupLayout(NamedTuple):
    """Mutually inverse row indices on the assigned part of an expert batch."""

    blocks: jax.Array
    group: jax.Array
    place: jax.Array
    source: jax.Array

    def laid(self, rows):
        from dew.nn.expert_routes import padded_rows

        if not isinstance(rows, MxFp8):
            return padded_rows(rows, self.source, self.place)
        # E8M0 has no numeric zero. A zero row carries exponent byte zero.
        exponents = jax.lax.bitcast_convert_type(_row_scales(rows), jnp.uint8)
        scales = padded_rows(exponents, self.source, self.place)
        return MxFp8(padded_rows(rows.codes, self.source, self.place),
                     jax.lax.bitcast_convert_type(scales, MX_BLOCKS.scale))

    def restored(self, rows):
        from dew.nn.expert_routes import padded_rows

        return padded_rows(rows, self.place, self.source)


def _group_layout(count: int, group_sizes: jax.Array | None, groups: int) -> _GroupLayout:
    """A group's rows shift by the padding before it. Invert that shift
    once per block, marking the gap after each group and the final slack."""
    edge = SCALE_DEPTH
    sizes = jnp.asarray([count] if group_sizes is None else group_sizes, jnp.int32)
    ends = jnp.cumsum(sizes)
    blocks = -(-sizes // edge)
    block_ends = jnp.cumsum(blocks)
    gap = (block_ends - blocks) * edge - (ends - sizes)
    # At most edge - 1 extra rows per group, and a whole number of blocks.
    total = max(1, (count + groups * (edge - 1)) // edge)
    rows = jnp.arange(count, dtype=jnp.int32)
    group = jnp.searchsorted(ends, rows, side="right")
    place = jnp.where(group < groups, rows + gap.at[group].get(mode="clip"), total * edge)
    # The last group owns every slack block past the other groups' ends.
    owner = jnp.searchsorted(block_ends[:-1], jnp.arange(total, dtype=jnp.int32), side="right")
    source = jnp.arange(total * edge, dtype=jnp.int32).reshape(total, edge) - gap[owner, None]
    source = jnp.where(source < ends[owner, None], source, count)
    # Unused blocks belong to the last bank and read only zero rows.
    return _GroupLayout(blocks.at[-1].add(total - block_ends[-1]), group, place, source.ravel())


def recipe_chain(rows: jax.Array | MxFp8, up: jax.Array, down: jax.Array, activation: Callable, *, out_dtype,
                 gate: jax.Array | None = None, tensor_scales: tuple | None = None,
                 names: tuple[str, ...] | None = None, group_sizes: jax.Array | None = None,
                 rounded_to: DTypeLike | None = None) -> jax.Array | None:
    """`recipe_projection(activation(recipe_projection(rows, up)), down)` of an ungated MLP's rows (`[...,
    in]`, a layer's tokens as they lie, held codes `[rows, in]`, any count; `up` `[in, hidden]`, `down`
    `[hidden, out]`, dense) as one chain where the run trains in
    DeepSeek-V3's blockwise FP8 recipe, MXFP8's, or NVFP4's under delayed tensor scaling, and its role takes
    both projections (`recipe_refusal`): the rows laid in whole 128-row blocks, zero rows after them dropped
    after (each row's quantization its own, so the real rows are the two apart's, bitwise), the down
    projection's rows quantized in the up projection's epilogue (`chain`; blockwise FP8's row 8547, NVFP4's
    row 12721); tokens a mesh splits each device's own chain, placed as they lie (`_recipe_map`, a sequence
    axis's beside the rows') and laid out as matrices there, the matrices whole and their gradients summed
    (`on_shards`, as `_projected_apart`). With `gate` (`up`'s shape), a gated MLP's: `activation(gate_rows,
    up_rows)`, the up projection's epilogue taking it (row 12689). `tensor_scales`, the rows' and the hidden
    activation's NVFP4 tensor scales under the run's delayed scaling (`delayed_tensor_scale` of the run's
    histories), as `recipe_projection`'s `tensor_scale`: the chain's there, refused under every other recipe.
    None elsewhere: the run's recipe another's (current NVFP4's: an activation's own tensor scale is known
    only once the activation is) or none, a delayed recipe's chain given no scales, no rows (each projection
    apart lays one zero block), or a projection its role keeps. Each product's route
    is its selector's (`BLOCKWISE_FP8`, `MXFP8`, `NVFP4_BLOCK_OP`). `names`, the checkpoint names of the
    gate's and the up projection's rounded products (`_chain_forward`), which a remat policy reads, as
    `GatedMLP` names them apart (row 12758); a third, the hidden activation's, a gated FP8 chain's alone
    (None for any other): the launch quantizing it stores it too, a residual its backward reads as the down
    projection's rows, which a policy retaining it saves (`Residual.GATED_PRODUCT`, row 17029), its forward's
    first projections one product as a grouped chain's, its reverse the chain's own. With `group_sizes`, a
    gated expert MLP's (`up` and `gate` `[groups, in, hidden]`, `down` `[groups, hidden, out]`, the sizes
    counting each group's leading rows as `recipe_projection`'s): its rows laid in each group's whole blocks
    (`_group_layout`), the gate and up projected together, their activation quantized in one pass on
    block-scaled tensor cores. The activation takes a zero up product to zero (a gated
    MLP's, as its groups' padding rows need); rows a mesh splits each device's own chain over its share of
    each group (`local_sizes`), the sizes counting every device's rows. `rounded_to`, `recipe_projection`'s:
    the matrices' masters taken in that dtype, each rounded as MXFP8's quantizations read it (a mesh-split
    chain's on each device), no copy made, their gradients the masters' dtype; every other recipe's
    quantization reads them rounded first."""
    from dew.nn.numerics import recipe_role

    held = recipe_role()
    grouped = group_sizes is not None
    tokens = rows.codes if isinstance(rows, MxFp8) else rows
    count = math.prod(tokens.shape[:-1])
    if (held is None or count == 0 or up.ndim != 2 + grouped or down.ndim != 2 + grouped
            or recipe_refusal(*up.shape[-2:]) is not None or recipe_refusal(*down.shape[-2:]) is not None
            or (gate is not None and gate.shape != up.shape)
            or ((grouped or _hidden_named(names)) and gate is None)):
        return None
    recipe = held[0]
    if tensor_scales is not None and recipe.tensor_scaling != "delayed":
        raise ValueError("a chain's tensor scales are a delayed-scaling NVFP4 recipe's alone "
                         "(`LowPrecision.tensor_scaling`)")
    # A current-scaled NVFP4 recipe's hidden activation's tensor scale is its own, known once it is whole;
    # a delayed one's chain without its scales a caller's probe its projections apart then take, each
    # given its own.
    chained = recipe.recipe
    if chained not in _CHAINS or (chained == "nvfp4" and tensor_scales is None):
        return None
    if (grouped or _hidden_named(names)) and _CHAINS[chained].joined is None:
        return None
    rows, up, down, gate, tensor_scales = reductions_dropped(
        sums_taken((rows, up, down, gate, tensor_scales)))
    spec = _recipe_map(rows.codes if isinstance(rows, MxFp8) else rows)
    if isinstance(rows, MxFp8) and chained != "mxfp8":
        rows = rows.decoded(out_dtype)
    # Each bank's own quantization drops a rounding to its own dtype (`formats._rounding`): the banks' dtypes
    # may differ.
    rounded = None if rounded_to is None else jnp.dtype(rounded_to)
    if rounded is not None and chained != "mxfp8":
        # A quantization that reads no rounding of its own takes the rounded values.
        up, down = rounded_operand(up, rounded), rounded_operand(down, rounded)
        gate, rounded = None if gate is None else rounded_operand(gate, rounded), None
    if spec is not None:
        # Each device's rows its own chain, the matrices whole, each local quantization rounding them as it
        # reads them (`rounded`), as the chain apart does.
        plain_rows = rows.decoded(out_dtype) if isinstance(rows, MxFp8) else rows
        domain = _row_domain(spec)
        if grouped:
            # Over its share of each group (`local_sizes`), as `_projected_apart` maps a projection's.
            axes = mesh_axes(spec[0])

            def grouped_each(rows, up, down, gate, group_sizes):
                sizes = local_sizes(group_sizes, rows.shape[0], axes)
                with rows_split_over(domain):
                    return _grouped_chain(chained, rows, up, down, gate, activation, sizes,
                                          out_dtype=out_dtype, names=names, rounded=rounded)

            return on_shards(grouped_each, spec, (plain_rows, up, down, gate, group_sizes),
                             whole=(1, 2, 3, 4))

        def each(rows, up, down, gate, *scales):
            with rows_split_over(domain):
                out = recipe_chain(rows, up, down, activation, out_dtype=out_dtype, gate=gate,
                                   tensor_scales=None if tensor_scales is None else scales, names=names,
                                   rounded_to=rounded)
            assert out is not None, "the recipe takes the chain on every device as on the whole"
            return out

        return on_shards(each, spec, (plain_rows, up, down, gate, *(tensor_scales or ())),
                         whole=(1, 2, 3, 4, 5))
    if grouped:
        return _grouped_chain(chained, rows, up, down, gate, activation, group_sizes,
                              out_dtype=out_dtype, names=names, rounded=rounded)
    # A layer's tokens laid out as matrices here, each a row, where the map above read them as they lie.
    laid = _padded_rows(rows if isinstance(rows, MxFp8) else rows.reshape(count, rows.shape[-1]))
    # Its padding zero rows the backward keeps out of every gradient (`_chain_pulled`'s live rows).
    # The matrices as held, each grouped inside the chain's derivative (`as_groups`, row 14192).
    out = _chained(chained, laid, up, down, activation, out_dtype=out_dtype, gate=gate, live=count,
                   interpret=False, tensor_scales=tensor_scales, names=names, rounded=rounded)[:count]
    return out.reshape(*tokens.shape[:-1], out.shape[-1])


def _grouped_chain(recipe, rows, up, down, gate, activation, group_sizes, *, out_dtype, names, rounded):
    """A gated expert MLP's chain, with its rows laid in each group's whole blocks
    (`_group_layout`), the chain run over them (`_chained`, its groups' blocks), its output's rows read back
    from their places, a row outside every group zero. Every row the chain reads is live (`_chain_pulled`):
    a group's padding rows are zero, their products zero and, a gated activation taking a zero up product
    to zero, their hidden activation zero, as the projections apart lay it; their cotangent is the read's
    own, zero."""
    layout = _group_layout(_row_count(rows), group_sizes, up.shape[0])
    out = _chained(recipe, layout.laid(rows), up, down, activation, out_dtype=out_dtype, gate=gate,
                   live=layout.source.size, interpret=False, names=names, group_blocks=layout.blocks,
                   rounded=rounded, grouped=True)
    return layout.restored(out)


def _projected_apart(rows, matrix, group_sizes, *, out_dtype, bias, spec, tensor_scale=None,
                     weight_scale=None, rounded_to=None) -> jax.Array:
    """`recipe_projection` of rows placed at `spec` (`_recipe_map`), split by Explicit axes (rows 4854, 4859)
    or automatic ones alone (row 6719): each device's rows its own projection (`on_shards`, whose map is
    unchecked as a Pallas launch's must be), laid in whole 128-row blocks of its own as a data-parallel recipe
    quantizes them, the matrix, the groups' sizes and the bias whole on every device and the matrix's and
    bias's gradients summed over the devices (the map's transpose). Experts' sizes count every device's rows
    together, each group's after the last's: a device's groups are its share of each (`local_sizes`). A
    delayed recipe's `tensor_scale` whole on every device too: the run's one scale, every device's rows
    quantized under it; and the matrix's `weight_scale` (`kept_columns`) whole as the matrix is; its values
    `rounded_to` as each device's quantization reads them, no rounded copy of it made."""

    names, split = mesh_axes(spec[0]), _row_domain(spec)

    def projected(rows, matrix, group_sizes, bias, tensor_scale, weight_scale):
        sizes = None if group_sizes is None else local_sizes(group_sizes, rows.shape[0], names)
        out = _recipe_projection(rows, matrix, sizes, out_dtype=out_dtype, bias=bias,
                                 tensor_scale=tensor_scale, weight_scale=weight_scale, rounded_to=rounded_to,
                                 split=split)
        assert out is not None, "the recipe takes the projection on every device as on the whole"
        return out

    return on_shards(projected, spec, (rows, matrix, group_sizes, bias, tensor_scale, weight_scale),
                     whole=(1, 2, 3, 4, 5))


def local_sizes(group_sizes: jax.Array, count: int, names: tuple) -> jax.Array:
    """A device's share of each group of `group_sizes` (counting every device's rows, each group's after the
    last's), its `count` rows the device's run of them (`names`' index along the rows): each group's rows
    within the device's, so the device's rows in groups are a prefix of its own, as `recipe_projection`
    takes them."""
    if not names:
        # No axis splits the rows (an enclosing vmap's lanes alone): the device holds every one.
        return group_sizes
    first = jax.lax.axis_index(names) * count
    ends = jnp.cumsum(group_sizes.astype(jnp.int32))
    starts = ends - group_sizes.astype(jnp.int32)
    return jnp.clip(ends - first, 0, count) - jnp.clip(starts - first, 0, count)


def rows_quantized(x: jax.Array) -> tuple[jax.Array, jax.Array]:
    """`x` (`[..., n]`) as E4M3 codes a 1 x 128 tile at a time along its last axis and each tile's
    power-of-two scale (`[..., n / 128]` fp32)."""
    from dew.nn import fake_quant

    blocks, scale = fake_quant.fp8_scaled_blocks(x, SCALE_DEPTH)
    return fake_quant.fp8_codes(blocks / scale).reshape(x.shape).astype(jnp.float8_e4m3fn), scale[..., 0]


@whole_first
def blocks_quantized(w: jax.Array, *, k_major: bool = False) -> tuple[jax.Array, jax.Array]:
    """`w` (`[groups, depth, width]`) as E4M3 codes a 128 x 128 block at a time and each block's power-of-two
    scale (`[groups, depth / 128, width / 128]` fp32); the codes K-major (`[groups, width, depth]`, as a
    step-scaled product streams its matrix) where `k_major`. Each block's largest magnitude reduced at `w`'s
    own width in two contiguous passes (`float_bits.largest_magnitude`: each row's 128 columns, then each
    block's 128 rows), apart from the codes, each value over its block's scale broadcast over the block, so
    no pass reads the matrix transposed but a K-major one's codes, written transposed as they are formed
    (row 4518: one reduction over a block's both axes shared the codes' fp32 matrix, which XLA then wrote
    through a transposing fusion that cost most of the quantization again). A depth an
    Explicit axis splits in whole blocks keeps its split: each reshape splits or merges one axis, as an
    Explicit placement's reshape takes it (the single 5-D reshape was refused there)."""
    from dew.nn import fake_quant
    from dew.nn.float_bits import largest_magnitude

    groups, depth, width = w.shape
    edge = SCALE_DEPTH
    read = fake_quant.fp8_scale_input(w)
    rows = largest_magnitude(read.reshape(groups, depth, width // edge, edge), -1)
    amax = largest_magnitude(rows.reshape(groups, depth // edge, edge, width // edge), 2)
    scale = fake_quant.fp8_block_scale(amax.astype(at_least_fp32(w.dtype)))
    tiles = read.reshape(groups, depth // edge, edge, width)
    tiles = tiles.reshape(groups, depth // edge, edge, width // edge, edge)
    spread = scale[:, :, None, :, None]
    if k_major:
        tiles, spread = tiles.transpose(0, 3, 4, 1, 2), spread.transpose(0, 3, 4, 1, 2)
    codes = fake_quant.fp8_codes(tiles.astype(at_least_fp32(w.dtype)) / spread, transposed=k_major)
    outer, inner = (width, depth) if k_major else (depth, width)
    codes = codes.reshape(groups, outer // edge, edge, inner).reshape(groups, outer, inner)
    return codes.astype(jnp.float8_e4m3fn), scale


def as_mx(codes: jax.Array, scales: jax.Array, per: int = 1, *, tiled: bool = False) -> MxFp8:
    """The blockwise FP8 recipe's E4M3 `codes` (`[..., n, depth]`, the depth last) under their power-of-two
    `scales` (`[..., n / per, depth / 128]` fp32: a 1 x 128 tile's, `per` 1, or a 128 x 128 block's, `per`
    128) as one MX operand (`MxFp8`): each 32 depths of a block its block's scale, as E8M0 its exponent field
    (`float_bits.raw_fields`: a power of two's biased exponent is the byte E8M0 stores), laid in their tiles
    where `tiled` (`MxFp8.tiled`: the pass forming them lays them out, none after). Blackwell's block-scaled
    products multiply each value by exactly the power its blockwise product scales its block by, so the
    recipe's FP8 products run there (`mxfp8_product`, `block_scaled_gradient`) where Hopper's step-scaled
    walk is warpgroup MMA's alone."""
    stored = jax.lax.bitcast_convert_type(_mx_scale_bytes(scales, per), MX_BLOCKS.scale)
    return MxFp8(codes, scales_in_tiles(stored) if tiled else stored, tiled)


def _mx_scale_bytes(scales, per):
    from dew.nn.float_bits import raw_fields

    exponent = raw_fields(scales.astype(jnp.float32))[2].astype(jnp.uint8)
    return jnp.repeat(jnp.repeat(exponent, per, axis=-2), SCALE_DEPTH // MX_BLOCKS.depth, axis=-1)


def _blockwise_mx_codes(values):
    """One activation tile in the down product's layout, sharing one scale across four MX blocks."""
    from dew.nn.kernels import mx_quantize
    from dew.nn.kernels.templates.gemm.quantized import blockwise_tile

    codes, scales = blockwise_tile(values.reshape(-1, SCALE_DEPTH), mx_quantize.e4m3)
    return codes.reshape(values.shape), _mx_scale_bytes(scales.reshape(values.shape[0], -1), 1)


def _blockwise_rows_product(rows, rows_scales, blocks, blocks_scales, group_blocks, out_dtype, interpret,
                            sources: tuple, *, epilogue: Hook | None = None) -> tuple[jax.Array, ...]:
    """A blockwise FP8 product of quantized rows (E4M3 codes `[rows, depth]` and their 1 x 128 scales
    `[depth / 128, rows]`) by quantized matrices (K-major codes `[groups, width, depth]` and their 128 x 128
    scales `[groups, depth / 128, width / 128]`), each group `group_blocks` whole 128-row blocks: on
    Blackwell's block-scaled tensor cores where the recipe's own selector takes them there (`BLOCKWISE_MX`,
    its choice and route the recipe's; the operands restated `as_mx`), else the blockwise product's own
    route (`blockwise_fp8_product`: Hopper's step-scaled walk, else XLA's). `sources`, the arrays the
    operands were quantized from, place the call with its group sizes (`launched_whole`)."""
    from dew.nn.kernels.templates.gemm import quantized

    dtypes = () if epilogue is None else (out_dtype, jnp.uint8, jnp.float32)
    forms = None if epilogue is None else (None, *quantized.rows_forms("blockwise_fp8"))
    plan = scaled_plan(MxFp8.laid(rows), MxFp8.laid(blocks), group_blocks,
                       whole=launched_whole(*sources, group_blocks), mx_op=BLOCKWISE_MX, interpret=interpret,
                       epilogue=epilogue, dtypes=dtypes or (out_dtype,), forms=forms,
                       dense=epilogue is not None)
    if not plan.tiled:
        sizes = (group_blocks * SCALE_DEPTH).astype(jnp.int32)
        if epilogue is None:
            return (blockwise_fp8_product(rows, blocks, sizes, rows_scales, blocks_scales,
                                          out_dtype=out_dtype, interpret_on_cpu=interpret),)
        return blockwise_fp8_finished(rows, blocks, sizes, rows_scales, blocks_scales,
                                      epilogue=epilogue, out_dtypes=dtypes, out_forms=forms,
                                      dense=True, interpret_on_cpu=interpret)
    lhs = as_mx(rows, rows_scales.T, tiled=True)
    matrices = as_mx(blocks, blocks_scales.swapaxes(1, 2), SCALE_DEPTH, tiled=True)
    return plan(lhs, matrices)


def _quantized_rows_product(rows, rows_scales, w, group_blocks, out_dtype, interpret) -> jax.Array:
    """A blockwise FP8 projection of rows already quantized (E4M3 codes and their 1 x 128 scales, `[depth /
    128, rows]`) by `w` (grouped, `as_groups`): the one statement a projection, a chain's gate and its down
    projection read (`_blockwise_rows_product`)."""
    blocks, scales = blocks_quantized(as_groups(w), k_major=True)
    (product,) = _blockwise_rows_product(rows, rows_scales, blocks, scales, group_blocks, out_dtype,
                                         interpret, (rows, w))
    return product


def _projection_value(x, w, group_blocks, out_dtype, interpret):
    rows, rows_scales = rows_quantized(x)
    return _quantized_rows_product(rows, rows_scales.T, w, group_blocks, out_dtype, interpret)


def _projection_forward(x, w, group_blocks, out_dtype, interpret):
    return _projection_value(x, w, group_blocks, out_dtype, interpret), (x, w, group_blocks)


def _block_banks(matrices, *, k_major=False):
    """Quantize before joining the gate and up banks so only their codes and scales move."""
    banks = [blocks_quantized(as_groups(w), k_major=k_major) for w in matrices]
    if len(banks) == 1:
        return banks[0]
    return (jnp.concatenate([v for v, _ in banks], axis=1 if k_major else 2),
            jnp.concatenate([s for _, s in banks], axis=2))


def _bank_dtype(matrices):
    """One gradient store for the joined banks. With different master
    dtypes each bank rounds from the accumulator after the split."""
    first = matrices[0].dtype
    return first if all(w.dtype == first for w in matrices) else at_least_fp32(
        first, *(w.dtype for w in matrices[1:]))


def _gated_transpose(gated, dtype, codec=None):
    """Form the hidden rows in the down gradient's quantizer. Grouped chains
    lay every expert in whole blocks, including its zero padding."""
    if gated is None:
        return None
    from dew.nn.kernels import mx_quantize

    product, activation = gated
    encoded = mx_quantize.gated(product, activation, out_dtype=dtype,
                                tiled=True, transpose=True, codec=codec)
    return None if encoded is None else MxFp8(*encoded, tiled=True)


def _blockwise_backward(x, matrices, group_blocks, cotangent, interpret, *, gated=None):
    dtype = _bank_dtype(matrices)
    dy, dy_scales = rows_quantized(cotangent)
    blocks, blocks_scales = _block_banks(matrices)
    # The matrices `[groups, depth, width]`: the input gradient's, K-major over the width it contracts.
    (d_x,) = _blockwise_rows_product(dy, dy_scales.T, blocks, jnp.swapaxes(blocks_scales, 1, 2),
                                     group_blocks, x.dtype, interpret, (cotangent, *matrices))
    dy_t, dy_t_scales = rows_quantized(cotangent.T)
    # One group is every row (its rows 128 times its blocks, `blockwise_fp8_projection`): a dense call's.
    dense = group_blocks.shape == (1,)
    grouped = gradient_plan(
        MxFp8.laid(x, transpose=True), MxFp8.laid(cotangent, transpose=True), group_blocks, BLOCKWISE_MX,
        whole=launched_whole(x, cotangent, group_blocks), out_dtype=dtype, dense=dense,
        interpret=interpret, banks=len(matrices))
    if grouped.tiled:
        # Blackwell's block-scaled kernel gradient over each group's rows, each 1 x 128 scale its four 32-row
        # blocks' (`as_mx`), on the recipe's own route, stored in the matrix's dtype.
        rows = _gated_transpose(gated, x.dtype, _blockwise_mx_codes)
        if rows is None:
            rows = as_mx(*rows_quantized(x.T), tiled=True)
        d_w = grouped(rows, as_mx(dy_t, dy_t_scales, tiled=True))
    else:
        rows_t, rows_t_scales = rows_quantized(x.T)
        d_w = blockwise_fp8_kernel_gradient(rows_t, dy_t, group_blocks, rows_t_scales.T, dy_t_scales.T,
                                            out_dtype=dtype, interpret_on_cpu=interpret)
    return with_gradients_formed(d_x, jax.tree.map(lambda dw: as_given(dw, matrices[0]), d_w))


def _projection_backward(out_dtype, interpret, residuals, cotangent):
    del out_dtype
    x, w, group_blocks = residuals
    return (*_blockwise_backward(x, (w,), group_blocks, cotangent, interpret), None)

# The recipe's gradient (`blockwise_fp8_projection`): a derivative of Dew's choosing (`Surrogate`).
_blockwise_projection = bind(
    Statement("test_a_recipe_projection_holds_every_reverse_order",
              law=Reverse(_projection_forward, _projection_backward), nondiff_argnums=(3, 4)),
    Realization(_projection_value, kind=Surrogate()))


def _blockwise_gated_value(rows, rows_scales, w_ins, w_down, group_blocks, activation, out_dtype,
                           interpret, kept) -> "_ChainValue":
    """Join the experts' codes, then quantize the joined result's gated halves in one pass. A grouped
    accumulator cannot hold a whole block, its gate and both stores beside its group schedule."""
    from dew.nn.kernels import mx_quantize

    codes, scales = _block_banks(w_ins, k_major=True)
    (joined,) = _blockwise_rows_product(rows, rows_scales, codes, scales, group_blocks, out_dtype,
                                         interpret, (rows, *w_ins))
    products = tuple(jnp.split(joined, len(w_ins), axis=-1))
    down = as_groups(w_down)
    plan = scaled_plan(MxFp8.laid(products[0]), MxFp8.laid(down, transpose=True), group_blocks,
                       dtypes=(out_dtype,), whole=launched_whole(joined, down, group_blocks),
                       interpret=interpret, mx_op=BLOCKWISE_MX)
    if plan.tiled:
        mapped = mx_quantize.gated(joined, activation, out_dtype=out_dtype, tiled=True, kept=kept,
                                   codec=_blockwise_mx_codes)
        if mapped is not None:
            hidden, scale, *saved = mapped
            weights, factors = blocks_quantized(down, k_major=True)
            matrix = as_mx(weights, factors.swapaxes(1, 2), SCALE_DEPTH, tiled=True)
            (out,) = plan(MxFp8(hidden, scale, tiled=True), matrix)
            return _ChainValue(out, (joined,), tuple(saved))
    value = activation(*products).astype(out_dtype)
    out = _projection_value(value, down, group_blocks, out_dtype, interpret)
    return _ChainValue(out, (joined,), (value,) if kept else ())


def _chain_value(x, w_ins, w_down, group_blocks, tensor_scales, activation, out_dtype, interpret, *,
                 grouped=False, kept=False):
    """The blockwise FP8 `chain`'s value and its first projections' rounded products: an ungated MLP's up, or
    a gated one's gate and up (the gate's its side tile, row 12689), the up projection's epilogue quantizing
    their activation as the down projection's rows (`_rows_hook`: codes and 1 x 128
    scales, `[width / 128, rows]`, as `blockwise_fp8_product` reads its rows' scales). No tensor scales:
    each tile's is its own."""
    del tensor_scales
    rows, rows_scales = rows_quantized(x)
    if grouped:
        return _blockwise_gated_value(rows, rows_scales.T, w_ins, w_down, group_blocks, activation,
                                      out_dtype, interpret, kept)
    *gate, w_up = w_ins
    up, up_scales = blocks_quantized(as_groups(w_up), k_major=True)
    # A gate's product stored rounded, the up product's epilogue reading it as a tile beside its own sum:
    # one accumulator a launch (two exact sums, each a running total and a step's partial, take a Hopper
    # consumer's 336 registers at FP8's least 128 columns; row 12689).
    gated = tuple(_quantized_rows_product(rows, rows_scales.T, matrix, group_blocks, out_dtype, interpret)
                  for matrix in gate)
    epilogue = _rows_hook("blockwise_fp8", activation, out_dtype, gated)
    product, codes, scales = _blockwise_rows_product(
        rows, rows_scales.T, up, up_scales, group_blocks, out_dtype, interpret,
        (rows, w_up, *gated), epilogue=epilogue)
    products = (*gated, product)
    # The codes cross the launch as their bytes (`quantized.encode_tile`, row 14235), E4M3 past it.
    codes = jax.lax.bitcast_convert_type(codes, jnp.float8_e4m3fn)
    return _ChainValue(_quantized_rows_product(codes, scales, w_down, group_blocks, out_dtype, interpret),
                       tuple(products))


def _chain(recipe, x, w_ins, w_down, group_blocks, tensor_scales, activation, out_dtype, interpret, live,
           names, rounded, grouped, split):
    del live, names, split  # a padded row's forward is its own row's, which the caller drops; no residuals
    return _CHAINS[recipe].value(x, w_ins, w_down, group_blocks, tensor_scales, activation, out_dtype,
                                 interpret, **_chain_options(rounded, grouped, None)).out


def _chain_options(rounded, grouped: bool, names, *, held: "_Holds | None" = None) -> dict:
    """A chain's `rounded` (the dtype its matrices' masters are taken in where its quantizations read them,
    MXFP8's alone: `recipe_chain`'s `rounded_to`), `grouped` (a gated expert MLP's, `recipe_chain`'s
    `group_sizes`, whatever its count of banks: its first projections one product, `_mx_gated_chain_value`),
    whether its `names` name a hidden activation it keeps (`_hidden_named`) and how its reverse reads the
    codes its forward holds (`held`, an MXFP8 chain's under a rung keeping them, `_Holds`) as its value's
    keywords, none where None or false."""
    kept = _hidden_named(names)
    # A kept hidden activation is the gated launch's (`_mx_gated_chain_value`), its first projections one
    # product whatever the chain's banks; its reverse the chain's own (a dense one's input gradient two
    # products summed, as the chain naming none forms it).
    return {**({} if rounded is None else {"rounded": rounded}),
            **({"grouped": True} if grouped or kept else {}), **({"kept": True} if kept else {}),
            **({"held": held} if held else {})}


def _hidden_named(names) -> bool:
    """Whether a chain's `names` name its hidden activation (a third, `recipe_chain`'s): the gated MXFP8
    chain's launch keeps it, a residual of its own."""
    return names is not None and len(names) == 3


def _chain_forward(recipe, x, w_ins, w_down, group_blocks, tensor_scales, activation, out_dtype, interpret,
                   live, names, rounded, grouped, split):
    del live, split
    # Its reverse reads its first matrices joined where its first projections run as one product, its rows'
    # codes held where its chain value's gradient reads them on the template (`_held_rows`), offered them
    # where its rung keeps none (`_offered_codes`).
    holds: _Holds = "joined" if grouped else "apart"
    held = holds if recipe == "mxfp8" and _codes_held(x) else None
    if recipe == "mxfp8" and held is None and not isinstance(x, MxFp8):
        def retained() -> tuple | None:
            options = _chain_options(rounded, grouped, names, held=holds)
            codes = _CHAINS[recipe].value(x, w_ins, w_down, group_blocks, tensor_scales, activation,
                                          out_dtype, interpret, **options)[3]
            # A chain whose kernel gradient reads its rows off the template holds none (`_held_rows`).
            return None if codes is None else (codes.rows, *codes.ins, codes.down)

        x, *offered = _offered_codes(retained, x, *w_ins, w_down)
        w_ins, w_down = type(w_ins)(offered[:-1]), offered[-1]
    out, products, hidden, codes = _CHAINS[recipe].value(
        x, w_ins, w_down, group_blocks, tensor_scales, activation, out_dtype, interpret,
        **_chain_options(rounded, grouped, names, held=held))
    # The codes its backward reads where it holds them, a residual a rung keeping them saves.
    codes = jax.tree.map(lambda leaf: checkpoint_name(leaf, Residual.MX_CODES), codes)
    # Keep the producer's packed output intact unless the two projections
    # have different destinations. Dense chains may use the grouped forward
    # while retaining independent products for their own backward.
    if len(products) != len(w_ins) and (not grouped or (names is not None and names[0] != names[1])):
        products = tuple(jnp.split(products[0], len(w_ins), axis=-1))
    if names is not None:
        # The residuals the backward reads, named as the projections apart name their outputs (`names`: the
        # gate's and the up's; an ungated chain's one product the up's), so a remat policy saving them keeps
        # the first projections and their quantizing epilogue out of the backward (row 12758); a kept hidden
        # activation its third's, the down projection's rows as stored (row 17029).
        products = tuple(checkpoint_name(product, name)
                         for product, name in zip(products, names[:2][-len(products):], strict=True))
        hidden = tuple(checkpoint_name(each, names[2]) for each in hidden)
    return out, (x, w_ins, w_down, group_blocks, products, hidden, codes)


def _chain_backward(recipe, activation, out_dtype, interpret, live, names, rounded, grouped, split, residuals,
                    cotangent):
    del names
    # No gradient through the group blocks or the tensor scales (constants of the step, the run's histories').
    # A grouped chain's first projections one product, as an expert layer's apart join them
    # (`recipe_joined`): their reverse mode that one's (`_Chain.joined`).
    chained, rounding = _CHAINS[recipe], ({} if rounded is None else {"rounded": rounded})
    # A map's share's cotangent scaled as the whole cotangent is (`split`), as its projections apart are.
    backward = functools.partial(chained.backward, **rounding,
                                 **({"split": split} if RECIPES[recipe].tensor_scaled else {}))
    joined = (functools.partial(chained.joined, **rounding) if grouped and chained.joined is not None
              else None)
    pulled = _chain_pulled(backward, activation, out_dtype, interpret, live, residuals, cotangent,
                           joined=joined)
    # Each gradient placed as its operand is: a product's cotangent lies as the product laid it, which
    # operands placed apart (a whole gate, an up split by its columns, the down its hidden rows follow) do
    # not share.
    x, w_ins, w_down, *_ = residuals
    return (*jax.tree.map(placed_like, pulled, (x, w_ins, w_down)), None, None)


def _chain_pulled(backward, activation, out_dtype, interpret, live, residuals, cotangent, *,
                  joined: Callable | None = None) -> tuple:
    """A recipe chain's gradients (`chain`'s; the rows', the first projections'
    matrices' and the down projection's): each projection's own reverse mode (`backward`, the recipe's
    surrogate: `_projection_backward`, `_nvfp4_backward`) through the activation's derivative at the first
    projections' rounded products, as they run apart, the rows' cotangent each first projection's added.
    Rows past the first `live` (a caller's padding, `recipe_chain`) hold zeros in its cotangent, the down
    projection's rows and the first projections' cotangents, as the projections apart pad them: the down
    kernel gradient and the first ones quantize their rows along the tokens, which an activation of the
    padding (nonzero, or of a nonfinite derivative at zero) would enter. Where its first projections run as
    one product (a grouped chain's), their reverse mode that one's (`joined`): the rows' cotangent
    one product of theirs side by side, as the joined
    projection apart forms it. A kept hidden activation (`_chain_forward`'s) the down projection's rows as
    the forward stored them, none formed again; held codes (`_ChainCodes`, an MXFP8 chain's) the ones its
    products read, none coded again."""
    x, w_ins, w_down, group_blocks, products, hidden, codes = residuals
    # Held codes reach each reverse mode beside its residuals (`_mx_backward`'s, `_mx_gradients`' `held`);
    # a chain holding none passes none, another recipe's reverse taking none.
    firsts = [()] * len(w_ins) if codes is None else [(codes.rows, each) for each in codes.ins]
    down_held = () if codes is None else (None, codes.down)

    def held(pair: tuple) -> dict:
        return {"held": pair} if pair else {}

    together = None
    if joined is not None:
        if len(products) == 1:
            together, = products
            products = tuple(jnp.split(together, len(w_ins), axis=-1))
        else:
            together = jnp.concatenate(products, axis=-1)

    def masked(value):
        if live == x.shape[0]:
            return value
        return jnp.where((jnp.arange(x.shape[0]) < live)[:, None], value, jnp.zeros((), value.dtype))

    # The padding's incoming cotangent held out too, whatever the caller gives it.
    cotangent = masked(cotangent)
    activated, pull = jax.vjp(lambda *values: activation(*values).astype(out_dtype), *products)
    activated = masked(hidden[0] if hidden else activated)
    if joined is not None and not hidden:
        # Rematerialize inside the transpose quantizer so no activation or
        # shared fp32 intermediate survives until the activation pullback.
        d_activated, d_w_down = joined(activated, (w_down,), group_blocks, cotangent, interpret,
                                       gated=(together, activation), **held(down_held))
    else:
        d_activated, d_w_down, *_ = backward(out_dtype, interpret,
                                            (activated, w_down, group_blocks, *down_held), cotangent)
    # Form the activation's derivative at the rounded projections. A
    # shared FP32 gate slope would otherwise live across both down dots.
    # The grouped chain keeps the two outputs in its joined layout.
    from dew.nn.kernels.templates.gemm import pulled

    gradients = pulled.launched(activation, out_dtype, d_activated, products[0], products[1:], None,
                                interpret_on_cpu=interpret, packed=together) if len(products) > 1 else None
    if joined is not None:
        dy = jnp.concatenate(pull(d_activated), axis=-1) if gradients is None else gradients[0]
        d_x, d_w = joined(x, w_ins, group_blocks, dy, interpret,
                          **held(() if codes is None else (codes.rows, codes.joined())))
        pieces = d_w if isinstance(d_w, tuple) else jnp.split(d_w, len(w_ins), axis=-1)
        return d_x, tuple(part.astype(w.dtype) for part, w in zip(pieces, w_ins, strict=True)), d_w_down
    if gradients is None:
        gradients = pull(d_activated)
    pulled_back = [backward(out_dtype, interpret, (x, w_in, group_blocks, *pair), masked(d_product))
                   for w_in, pair, d_product in zip(w_ins, firsts, gradients, strict=True)]
    d_x = functools.reduce(jnp.add, [d_rows for d_rows, *_ in pulled_back])
    return d_x, tuple(d_w for _, d_w, *_ in pulled_back), d_w_down


def chain(recipe: str, x: jax.Array, w_up: jax.Array, w_down: jax.Array, activation, *, out_dtype,
          tensor_scales: tuple | None = None, gate: jax.Array | None = None,
          names: tuple[str, ...] | None = None, interpret_on_cpu: bool = False) -> jax.Array:
    """`recipe`'s projection of `activation(projection(x, w_up))` through `w_down` (`RECIPES`') of `x`'s
    rows (`[rows, depth]`, whole 128-row blocks, one group of them; `w_up` `[1, depth, hidden]`, `w_down`
    `[1, hidden, width]`), each product rounded to `out_dtype`, the activation of the rounded up projection
    rounded again, as an MLP's projections run apart: the down projection's rows quantized in the up
    projection's epilogue (`quantized.QuantizedRows`), its codes and scales stored there, the scales
    transposed as the down product reads them, no pass of their own between the two (`_CHAINS`). With `gate`
    (`w_up`'s shape), a gated MLP's: `activation(gate_product, up_product)`, the gate's product stored and
    read by the up projection's epilogue (row 12689). NVFP4's at a delayed-scaling recipe's `tensor_scales`
    `(s, t)`, the rows' and the hidden activation's (`delayed_tensor_scale` of the run's histories), the up
    epilogue scaling its sums by both its operands' tensor scales (row 12721); every other recipe's takes
    none. Its gradients bitwise the projections apart (`_chain_pulled`: each projection's own surrogate, the
    activation XLA's in both); its value bitwise theirs where the kernel's activation computes as XLA's does
    (an exact one, ReLU's; any, interpreted), else its rows' codes those of the kernel's activation, within
    check 1 of theirs (a GELU's tanh moves a few codes; testing.md's kernel against the composition it
    replaces); `activation` is an elementwise function of `out_dtype` arrays, the MLP's. `names`,
    `recipe_chain`'s, a third a gated MXFP8 chain's alone."""
    if recipe not in _CHAINS or (recipe == "nvfp4") != (tensor_scales is not None):
        raise ValueError(f"a chain is {sorted(_CHAINS)}'s, NVFP4's alone at its delayed tensor scales, not "
                         f"{recipe} at {tensor_scales}")
    # Its next rows' scales stored transposed, each share's rows whole; an empty tile holds no block.
    if w_up.shape[0] != 1 or w_down.shape[0] != 1 or x.shape[0] == 0 or x.shape[0] % SCALE_DEPTH:
        raise ValueError("a recipe chain is one group's of one or more whole 128-row blocks: its rows' "
                         "quantized scales are stored transposed, each share's rows whole")
    if gate is not None and gate.shape != w_up.shape:
        raise ValueError(f"a gated chain's gate is its up projection's shape {w_up.shape}, not {gate.shape}")
    return _chained(recipe, x, w_up, w_down, activation, out_dtype=out_dtype, gate=gate, live=x.shape[0],
                    interpret=interpret_on_cpu, tensor_scales=tensor_scales, names=names)


def _chained(recipe: str, x, w_up, w_down, activation, *, out_dtype, gate, live: int, interpret: bool,
             tensor_scales: tuple | None = None, names: tuple[str, ...] | None = None,
             group_blocks: jax.Array | None = None, rounded: DTypeLike | None = None,
             grouped: bool = False) -> jax.Array:
    """The `recipe` chain's declared-derivative call (`_recipe_chain`) of `x`'s whole blocks, one group's or
    each group's `group_blocks` of them, its first `live` rows the caller's: a public chain's, every row;
    `recipe_chain`'s, the rows it padded. An NVFP4 chain's `tensor_scales` its operands, no gradient through
    them; every other recipe's none. `rounded`, an MXFP8 chain's matrices' compute dtype where they are
    masters (`recipe_chain`'s `rounded_to`); `grouped`, a gated expert MLP's chain (`recipe_chain`'s
    `group_sizes`), stated, not read from its count of groups: one bank's too. `names` naming its hidden
    activation (`_hidden_named`) a gated MXFP8 chain's alone, its forward the grouped chain's value
    (`_chain_options`)."""
    if group_blocks is None:
        group_blocks = jnp.full((1,), _row_count(x) // SCALE_DEPTH, jnp.int32)
    w_ins = (w_up,) if gate is None else (gate, w_up)
    from dew.algebra import bits

    # Each scale one scalar, refused before it reaches a product (`bits.nvfp4_given_scale`).
    scales = tuple(bits.nvfp4_given_scale(scale) for scale in tensor_scales or ())
    if names is not None and len(names) not in (2, 3):
        raise ValueError(f"a chain's names are its gate's, its up projection's and, kept, its hidden "
                         f"activation's, not {names}")
    if _hidden_named(names) and (_CHAINS[recipe].joined is None or gate is None):
        raise ValueError(f"{recipe} needs a gated chain with a joined gradient to keep its activation")
    if recipe == "mxfp8" and isinstance(x, MxFp8):
        # Pre-quantized wired MXFP8 rows only cross the non-differentiated generation boundary (row 17855).
        return _scaled_chain_value(recipe, x, w_ins, w_down, group_blocks, scales, activation,
                                   jnp.dtype(out_dtype), interpret, rounded=rounded, grouped=grouped).out
    return _recipe_chain(recipe, x, w_ins, w_down, group_blocks, scales, activation, jnp.dtype(out_dtype),
                         interpret, live, None if names is None else tuple(names), rounded, grouped,
                         stated_row_axes())


@whole_first
def mxfp8_projection(x: jax.Array | MxFp8, w: jax.Array, group_blocks: jax.Array, *, out_dtype,
                     interpret_on_cpu: bool = False, rounded_to: DTypeLike | None = None) -> jax.Array:
    """Each group's rows of `x` (`[rows, depth]`, plain or typed `MxFp8`) times its matrix of `w` (`[groups,
    depth, width]`, or one group's `[depth, width]`, `as_groups`) in the MXFP8 recipe (row 2513; OCP MX,
    arXiv 2506.08027: E4M3 every tensor, a power-of-two scale every 32 of each product's contraction): `x`
    quantized along the depth (or kept as typed `MxFp8` codes/scales on non-differentiated wired paths, row
    17855) and `w` along it too, their product `mxfp8_product`. Its gradients are the recipe's own MX
    products, a surrogate of the quantized product's derivative (straight through each rounding): the input's
    the cotangent quantized along the width times `w` quantized along it (`mxfp8_product`); the matrices' each
    group's rows and cotangent quantized along its tokens, their decoded values (exact in bfloat16) contracted
    over the group's rows in fp32 (`gemm_t`). Group `g` holds `group_blocks[g]` whole 128-row blocks, in
    order: `rows` is 128 times their sum. `rounded_to`, the dtype `w`'s values are taken in (a wider master's
    compute values, `precision.rounded_operand`'s), each rounded as its quantization reads it, no copy of
    them made; its gradient `w`'s own dtype."""
    rounded = None if rounded_to is None or jnp.dtype(rounded_to) == w.dtype else jnp.dtype(rounded_to)
    if isinstance(x, MxFp8):
        return _mx_value(x, w, group_blocks, jnp.dtype(out_dtype), interpret_on_cpu, rounded)
    return _mx_projection(x, w, group_blocks, jnp.dtype(out_dtype), interpret_on_cpu, rounded)


def _mx_value(x, w, group_blocks, out_dtype, interpret, rounded=None):
    row_dtype = x.codes.dtype if isinstance(x, MxFp8) else x.dtype
    return _mx_quantized_product(x, (as_groups(w),), group_blocks, transpose=True, rounded=rounded,
                                 out_dtype=out_dtype, interpret=interpret,
                                 decoded=_mx_decoded(row_dtype, w.dtype))


class _MxPlan(NamedTuple):
    """A block-scaled product's plan (`scaled_plan`) and whether its matrices' scales are stored in its
    tiles (`_mx_planned`)."""
    plan: ScaledPlan
    tiled: bool


def _mx_planned(x: jax.Array | MxFp8 | jax.ShapeDtypeStruct, matrices: tuple[jax.Array, ...], group_blocks, *,
                transpose: bool, out_dtype, interpret, decoded) -> _MxPlan:
    """`_mx_quantized_product`'s plan of its call, decided once from its operands' shapes (an operand's
    spec where its forward plans its backward's, `_held_codes`)."""
    from dew.nn.kernels.templates import mosaic_sm100

    lead = matrices[0].shape[:-1]
    joined = jax.ShapeDtypeStruct((*lead, sum(each.shape[-1] for each in matrices)), matrices[0].dtype)
    lhs = MxFp8.laid(x.codes if isinstance(x, MxFp8) else x)
    plan = scaled_plan(lhs, MxFp8.laid(joined, transpose=transpose), group_blocks,
                       dtypes=(out_dtype,), whole=launched_whole(x, *matrices, group_blocks),
                       interpret=interpret, decoded=decoded)
    return _MxPlan(plan, plan.tiled and all(
        mosaic_sm100.scales_tileable(MxFp8.laid(each, transpose=transpose).scales) for each in matrices))


def _mx_quantized_product(x: jax.Array | MxFp8, matrices: tuple[jax.Array, ...], group_blocks, *,
                          transpose: bool, rounded, out_dtype, interpret, decoded,
                          planned: _MxPlan | None = None, banks: MxFp8 | None = None) -> jax.Array:
    """`mxfp8_product` of `x`'s rows (plain or typed `MxFp8`) and `matrices` (each `[groups, ..., ...]`,
    blocked along their rows with `transpose`, their values first rounded to `rounded` where given)
    quantized, as its selector decides the call from their shapes (`scaled_plan`): where it runs the
    template, their scales written in its tiles by the quantizations themselves (`MxFp8.tiled`), no pass
    laying them out after. Several matrices (a gated MLP's gate and up), one product of them side by side
    along their columns: each quantized apart and their codes joined (`MxFp8.concatenated`: along their rows
    transposed, else along their depth), no copy of the matrices themselves made, their scales tiled where
    each one's lie in whole tiles. `planned`, its plan where its caller decided it (`_mx_planned`); `banks`,
    the one matrix's codes where its caller coded them (`_held_codes`), laid as the plan reads them."""
    plan, tiled = planned or _mx_planned(x, matrices, group_blocks, transpose=transpose, out_dtype=out_dtype,
                                         interpret=interpret, decoded=decoded)
    rows = _mx_rows_operand(x, tiled=plan.tiled)
    if banks is None:
        banks = MxFp8.concatenated([MxFp8.quantized(each, transpose=transpose, rounded_to=rounded,
                                                    tiled=tiled) for each in matrices], depth=not transpose)
    else:
        banks = _mx_rows_operand(banks, tiled=tiled)
    (product,) = plan(rows, banks)
    return product


def _mx_decoded(*dtypes) -> jnp.dtype:
    """The dtype an MX product of sources of `dtypes` decodes their codes in off its template
    (`mxfp8_product`'s `decoded`): bfloat16, each value exact in it, where every source is 16 bits or
    narrower, float32 otherwise (a master's, rounded or not, as its rounded copy decodes)."""
    narrow = all(jnp.dtype(each).itemsize <= 2 for each in dtypes)
    return jnp.dtype(jnp.bfloat16 if narrow else jnp.float32)


def _mx_forward(x, w, group_blocks, out_dtype, interpret, rounded=None):
    held = _held_codes(x, w, group_blocks, out_dtype, interpret, rounded)
    if held is None:
        if not isinstance(x, MxFp8):
            def retained() -> tuple | None:
                kept = _held_codes(x, w, group_blocks, out_dtype, interpret, rounded)
                return None if kept is None else kept[3]

            x, w = _offered_codes(retained, x, w)
        return _mx_value(x, w, group_blocks, out_dtype, interpret, rounded), (x, w, group_blocks)
    forward, rows, banks, kept = held
    value = _mx_quantized_product(rows, (as_groups(w),), group_blocks, transpose=True, rounded=rounded,
                                  out_dtype=out_dtype, interpret=interpret,
                                  decoded=_mx_decoded(x.dtype, w.dtype), planned=forward, banks=banks)
    named = jax.tree.map(lambda leaf: checkpoint_name(leaf, Residual.MX_CODES), kept)
    return value, (x, w, group_blocks, *named)


def _held_codes(x, w, group_blocks, out_dtype, interpret, rounded):
    """An MX projection's codes its backward reads, coded by its forward where the rung traced keeps them
    (`_codes_held`): its rows in both orientations and its matrix in both, one launch each reading it once
    (`MxFp8.quantized_both`), the forward's product reading one of each and the backward's the other
    (`kept`: the rows' transposed, the matrix's along its width), each laid as its product's plan reads it.
    None where no rung keeps them, the rows come coded, or the kernel gradient decodes its operands off the
    template (`_transposed_rows_tiled`)."""
    bank = as_groups(w)
    if not _codes_held(x) or not _transposed_rows_tiled(x, (bank,), group_blocks, out_dtype, interpret):
        return None
    forward = _mx_planned(x, (bank,), group_blocks, transpose=True, out_dtype=out_dtype, interpret=interpret,
                          decoded=_mx_decoded(x.dtype, w.dtype))
    rows, columns = MxFp8.quantized_both(x, tiled=(forward.plan.tiled, True))
    depth_blocked, (width_blocked,) = _both_coded((bank,), x.shape[0], group_blocks, out_dtype, x.dtype,
                                                  interpret, rounded, forward.tiled)
    return forward, rows, depth_blocked, (columns, width_blocked)


def _codes_held(x) -> bool:
    """Whether an MX product of rows `x` holds the codes its backward reads: the rung traced keeps them
    (`Residual.MX_CODES` retained, as a memory plan with the room for them asks) and the rows come plain;
    a rung keeping none is offered them where the product would hold them (`_offered_codes`)."""
    return not isinstance(x, MxFp8) and Residual.MX_CODES in RETAINED.value


def _offered_codes(retained: Callable[[], tuple | None], *operands) -> tuple:
    """`operands`, an MX product's rows and matrices, each offered the codes its backward reads of it where
    its rung kept them (`residuals.offer`), as its forward's own retention plan holds them (`retained`: the
    codes it holds of each operand, in order, or none, traced abstractly under a rung keeping them,
    `jax.eval_shape`, so no operation of it joins the step traced around it): each operand's codes' bytes,
    an operand coded already or one the plan holds none of offered none (rows 19356, 19385)."""
    with RETAINED(new_value=(*RETAINED.value, Residual.MX_CODES)):
        held = jax.eval_shape(retained)
    if held is None:
        return operands

    def offered(operand, codes):
        if codes is None or not isinstance(operand, jax.Array):
            return operand
        return offer(Residual.MX_CODES, operand, sum(math.prod(leaf.shape) * jnp.dtype(leaf.dtype).itemsize
                                                     for leaf in jax.tree.leaves(codes)))

    return tuple(map(offered, operands, held))


def _held_rows(x, matrices: tuple, group_blocks, out_dtype, interpret, held: "_Holds") -> jax.Array | None:
    """`x`, the plain rows of an MXFP8 chain with first `matrices`, where the chain holds the codes its
    backward reads (`_ChainCodes`): its first projections' kernel gradient reads its rows' codes on the
    template (`_transposed_rows_tiled`: their joined one's, or each one's apart, as `held` says). None for
    rows that come coded, or a gradient off the template."""
    if isinstance(x, MxFp8):
        return None
    read = matrices if held == "joined" else matrices[-1:]
    return x if _transposed_rows_tiled(x, read, group_blocks, out_dtype, interpret) else None


def _transposed_rows_tiled(x, matrices: tuple, group_blocks, out_dtype, interpret) -> bool:
    """Whether the kernel gradient of `x`'s product with `matrices` side by side (`_mx_gradients`', its
    cotangent `out_dtype`'s) reads its rows' codes on the template, transposed in its tiles, as a forward
    holding them codes them: else it decodes them off it, and a forward holds none."""
    width = sum(each.shape[-1] for each in matrices)
    bank = jax.ShapeDtypeStruct((*matrices[0].shape[:-1], width), _bank_dtype(matrices))
    cotangent = jax.ShapeDtypeStruct((x.shape[0], width), out_dtype)
    return _gradient_planned(x, bank, group_blocks, cotangent, interpret, banks=len(matrices)).plan.tiled


def _both_coded(matrices: tuple, rows: int, group_blocks, out_dtype, in_dtype, interpret, rounded,
                forward_tiled: bool, *, joined: bool = False) -> tuple[MxFp8, tuple[MxFp8, ...]]:
    """`matrices`' MX codes in both orientations, one launch each reading it once (`MxFp8.quantized_both`,
    their values rounded to `rounded` where given): blocked along their depth and joined side by side
    (`MxFp8.concatenated`) as a forward product laid `forward_tiled` reads them, and each along its width
    as its input gradient's plan reads it (`_mx_gradients`': a cotangent of `rows` rows of `out_dtype`, the
    gradient `in_dtype`'s), each matrix's own product's, or with `joined` the one product of them side by
    side, all laid alike as it joins them (`_ChainCodes.joined`)."""
    def planned(group: tuple) -> _MxPlan:
        cotangent = jax.ShapeDtypeStruct((rows, sum(each.shape[-1] for each in group)), out_dtype)
        decoded = _mx_decoded(out_dtype, *(each.dtype for each in group))
        return _mx_planned(cotangent, group, group_blocks, transpose=False, out_dtype=in_dtype,
                           interpret=interpret, decoded=decoded)

    plans = [planned(matrices)] * len(matrices) if joined else [planned((each,)) for each in matrices]
    coded = [MxFp8.quantized_both(each, rounded_to=rounded, tiled=(plan.tiled, forward_tiled))
             for each, plan in zip(matrices, plans, strict=True)]
    return MxFp8.concatenated([depth for _, depth in coded]), tuple(width for width, _ in coded)


class _ChainCodes(NamedTuple):
    """An MXFP8 chain's codes its backward reads, held by its forward (`_codes_held`): its rows' transposed
    (`rows`, its first projections' kernel gradients'), its first matrices' along their width (`ins`, each
    its own) and its down matrix's (`down`), each laid as its product's plan reads it."""
    rows: MxFp8
    ins: tuple[MxFp8, ...]
    down: MxFp8

    def joined(self) -> MxFp8:
        """The first matrices' codes side by side, as a joined reverse reads them (`_mx_gradients`), each laid
        as its plan lays them (`_both_coded`'s `joined`)."""
        return MxFp8.concatenated(self.ins, depth=True)


_Holds = Literal["apart", "joined"]
"""How a chain's reverse reads the first matrices' codes its forward holds (`_ChainCodes`): each projection's
apart (a dense chain's, `_chain_pulled`'s `backward`), or the one product of them side by side (a grouped
chain's, its `joined`)."""


class _ChainValue(NamedTuple):
    """A recipe chain's value (`_Chain.value`'s): its output, its first projections' rounded products, the
    hidden activation its gated launch stored (a chain keeping it, `kept`; none else) and the codes its
    backward reads where its forward holds them (`_ChainCodes`, an MXFP8 chain's under a rung keeping them;
    None else)."""
    out: jax.Array
    products: tuple[jax.Array, ...]
    hidden: tuple[jax.Array, ...] = ()
    codes: _ChainCodes | None = None


def _chain_codes(rows: MxFp8 | None, widths: Sequence[MxFp8 | None]) -> _ChainCodes | None:
    """A dense chain's held codes: its rows' transposed codes and its matrices' along their width in its
    products' order (its first projections', then its down projection's), each beside the product coding
    it; None where its forward holds none (`rows`)."""
    if rows is None:
        return None
    held = [each for each in widths if each is not None]
    return _ChainCodes(rows, tuple(held[:-1]), held[-1])


def _one_group_tokens(x: jax.Array, group_blocks: jax.Array) -> tuple[jax.Array, jax.Array] | None:
    """A one-group projection's kernel gradient as its recipe's own block-scaled product over the tokens
    (`_mx_backward`'s, `_nvfp4_backward`'s), `x`'s depth its rows: the group's rows (int32, the bound past
    which the cotangent's rows read as zeros) and the depth's 128-row blocks, the product's one group. None
    for several groups or a depth of no whole blocks, each group's product its own."""
    if group_blocks.shape != (1,) or x.shape[1] % SCALE_DEPTH:
        return None
    live = group_blocks[0].astype(jnp.int32) * SCALE_DEPTH
    return live, jnp.asarray([x.shape[1] // SCALE_DEPTH], jnp.int32)


def _mx_backward(out_dtype, interpret, residuals, cotangent, rounded=None):
    del out_dtype
    x, w, group_blocks, *held = residuals
    pulled = _mx_gradients(x, (w,), group_blocks, cotangent, interpret, rounded, held=tuple(held) or None)
    return (*pulled, None)


def _mx_gradients(x, matrices: tuple, group_blocks, cotangent, interpret, rounded=None, *, gated=None,
                  held: tuple[MxFp8 | None, MxFp8 | None] | None = None):
    """Both gradients use the same joined cotangent. Its columns are independent when quantizing and
    contracting over tokens. Where the kernel gradient reads its codes on the template, one launch codes the
    cotangent for both products (`MxFp8.quantized_both`), its rows the input gradient's and their transpose
    the kernel gradient's, reading it once. `held`, the rows' transposed codes and the matrices' along their
    width the forward kept (`_held_codes`, `_ChainCodes`; either None, coded here), none coded again."""
    banks = tuple(as_groups(w) for w in matrices)
    decoded = _mx_decoded(cotangent.dtype, *(w.dtype for w in matrices))
    shape = (*matrices[0].shape[:-1], cotangent.shape[-1])
    bank = jax.ShapeDtypeStruct(shape, _bank_dtype(matrices))
    product = _mx_planned(cotangent, banks, group_blocks, transpose=False, out_dtype=x.dtype,
                          interpret=interpret, decoded=decoded)
    gradient = _gradient_planned(x, bank, group_blocks, cotangent, interpret, banks=len(matrices))
    rows, coded = cotangent, None
    if gradient.plan.tiled:
        rows, coded = MxFp8.quantized_both(cotangent, live=gradient.live,
                                           tiled=(product.plan.tiled, gradient.plan.tiled))
    d_x = _mx_quantized_product(rows, banks, group_blocks, transpose=False, rounded=rounded,
                                out_dtype=x.dtype, interpret=interpret, decoded=decoded, planned=product,
                                banks=None if held is None else held[1])
    return with_gradients_formed(d_x, _matrix_gradient(x, bank, group_blocks, cotangent, interpret,
                                                       banks=len(matrices), gated=gated, planned=gradient,
                                                       coded=coded,
                                                       coded_rows=None if held is None else held[0]))


_UNSLICED = ((), ())
_CROSS_TERMS = ((0, 0, 1), (0, 1, 0))
"""Left and right slices along K. The contraction sums A₀B₀ + A₀B₁ + A₁B₀ in one accumulator."""


def _column_scales(width):
    return Side(jax.ShapeDtypeStruct((width,), jnp.float32), ("columns",))


class _GradientPlan(NamedTuple):
    """A kernel gradient's plan over its tokens (`_gradient_planned`): one group's as its recipe's own
    product (`one`, its live rows and blocks, `_one_group_tokens`) or each group's, and its epilogue."""
    plan: ScaledPlan
    one: tuple[jax.Array, jax.Array] | None
    finish: Hook

    @property
    def live(self) -> jax.Array | None:
        """The bound past which the cotangent's rows read as zeros, where one group's product reads them."""
        return None if self.one is None else self.one[0]


def _gradient_planned(x, w, group_blocks, cotangent, interpret, *, scales=(), order=_UNSLICED, spans=None,
                      banks=1) -> _GradientPlan:
    """`_matrix_gradient`'s plan of its call, decided once from its operands' shapes."""
    from dew.nn.kernels.templates.gemm import quantized
    from dew.nn.kernels.templates.gemm.hooks import ColumnLocal

    op, code = (NVFP4_BLOCK_OP, jnp.float4_e2m1fn) if scales else (MXFP8, jnp.float8_e4m3fn)
    one = _one_group_tokens(x, group_blocks)
    tokens = (cotangent if one is None else cotangent[None] if isinstance(cotangent, jax.Array)
              else jax.ShapeDtypeStruct((1, *cotangent.shape), cotangent.dtype))
    left, right = (Laid.of(v, code, transpose=True, slices=s)
                   for v, s in zip((x, tokens), order, strict=True))
    whole = launched_whole(x, tokens, group_blocks)
    if one is not None:
        decoded = jnp.bfloat16 if scales else _mx_decoded(x.dtype, cotangent.dtype)
        columns = None if spans is None else _column_scales(cotangent.shape[-1])
        return _GradientPlan(scaled_plan(left, right, one[1], interpret=interpret, whole=whole,
                                         dtypes=(w.dtype,), decoded=decoded, weight_factors=columns),
                             one, NO_HOOK)
    counts = group_blocks * len(order[0]) if order[0] else group_blocks
    finish = NO_HOOK
    if scales:
        vectors = (Side(jax.ShapeDtypeStruct((x.shape[1],), jnp.float32), ("rows",)),
                   _column_scales(cotangent.shape[1]))
        finish = Hook(ColumnLocal(quantized.tensor_scaled, rows_local=True), vectors)
    return _GradientPlan(gradient_plan(left, right, counts, op, interpret, whole, w.dtype, epilogue=finish,
                                       banks=banks), None, finish)


def _matrix_gradient(x, w, group_blocks, cotangent, interpret, *, scales=(), order=_UNSLICED, spans=None,
                     banks=1, gated=None, planned: _GradientPlan | None = None, coded: MxFp8 | None = None,
                     coded_rows: MxFp8 | None = None):
    """Contract over each group's tokens. A single bank can use the ordinary product with
    the unused rows masked. NVFP4 carries the tensor scales from the forward and input
    gradient. An off-template MXFP8 gradient quantizes directly to decoded values. `planned`, its plan
    where its caller decided it (`_gradient_planned`); `coded`, the cotangent's MXFP8 codes blocked along its
    rows as the plan reads them, where its caller coded them (`_mx_gradients`); `coded_rows`, `x`'s so
    (`_held_codes`)."""
    plan, one, finish = planned or _gradient_planned(x, w, group_blocks, cotangent, interpret, scales=scales,
                                                     order=order, spans=spans, banks=banks)
    tokens = cotangent if one is None else cotangent[None]
    decoded = jnp.bfloat16 if scales or one is None else _mx_decoded(x.dtype, cotangent.dtype)

    def encoded(tiled, live=None):
        if scales:
            rows = NvFp4Block.quantized(x, scales[0], transpose=True, slices=order[0], tiled=tiled)
            dy, _, sides = _nvfp4_columns(tokens, scales[1], spans, order[1], tiled, live=live)
            if one is None:
                sides = (rows.scale, *(sides or (dy.scale,)))
            return rows, dy, sides
        rows = _gated_transpose(gated, x.dtype)
        if rows is None:
            rows = (MxFp8.quantized(x, transpose=True, tiled=tiled) if coded_rows is None
                    else _mx_rows_operand(coded_rows, tiled=tiled))
        if coded is None:
            return rows, MxFp8.quantized(tokens, transpose=True, tiled=tiled, live=live), ()
        return rows, coded if one is None else jax.tree.map(lambda each: each[None], coded), ()

    if (scales or plan.tiled) and one is not None:
        rows, dy, sides = encoded(plan.tiled, one[0])
        (value,) = plan(rows, dy, *sides)
        return as_given(value[None], w)
    if scales or plan.tiled:
        rows, dy, factors = encoded(plan.tiled)
        sides = tuple(jnp.broadcast_to(factor, side.value.shape)
                      for factor, side in zip(factors, finish.sides, strict=True))
        return jax.tree.map(lambda dw: as_given(dw, w), plan(rows, dy, *sides))

    rows, dy = (MxFp8.dequantized(each, transpose=True, dtype=decoded) for each in (x, cotangent))
    sizes = (group_blocks * SCALE_DEPTH).astype(jnp.int32)
    d_w = gemm_t(rows, dy, sizes, out_dtype=w.dtype, precision=jax.lax.Precision.DEFAULT,
                 interpret_on_cpu=interpret)
    return as_given(d_w, w)


def _mx_rounded_backward(out_dtype, interpret, rounded, residuals, cotangent):
    """`_mx_backward` of a projection whose matrix is taken `rounded` (`mxfp8_projection`'s `rounded_to`)."""
    return _mx_backward(out_dtype, interpret, residuals, cotangent, rounded=rounded)

# The MXFP8 recipe's gradient (`mxfp8_projection`): a derivative of Dew's choosing (`Surrogate`).
_mx_projection = bind(
    Statement("test_a_recipe_projection_holds_every_reverse_order",
              law=Reverse(_mx_forward, _mx_rounded_backward), nondiff_argnums=(3, 4, 5)),
    Realization(_mx_value, kind=Surrogate()))


def _mx_gated_chain_value(x, w_ins, w_down, group_blocks, activation, out_dtype, interpret, rounded=None,
                          kept=False, held: _Holds | None = None) -> _ChainValue:
    """`_scaled_chain_value` of a gated expert MLP's groups (`recipe_chain`'s `group_sizes`), whose
    up epilogue would store the hidden activation's scales transposed from each group's first row, which a
    dense call's stores take alone: the gate's and up's products one product of their matrices side by side
    (their quantizations joined, `_mx_quantized_product`), the activation of its halves quantized in one
    launch reading both (`MxFp8.gated`), stored only where `kept`, its scales in the tiles the down product
    reads where the template takes it, then the down product. Its first projections' rounded products the
    joined product's halves, and where `kept` the hidden activation that launch stores beside its codes;
    with `held`, the codes its backward reads where its forward holds them (`_held_rows`), laid as its
    reverse reads them (`_both_coded`)."""
    gate, up = (as_groups(each) for each in w_ins)
    width = up.shape[-1]
    row_dtype = x.codes.dtype if isinstance(x, MxFp8) else x.dtype
    decoded = _mx_decoded(row_dtype, gate.dtype, up.dtype)
    plain = None if held is None else _held_rows(x, (gate, up), group_blocks, out_dtype, interpret, held)
    first, kept_first = {}, None
    if plain is not None:
        planned = _mx_planned(plain, (gate, up), group_blocks, transpose=True, out_dtype=out_dtype,
                              interpret=interpret, decoded=decoded)
        x, columns = MxFp8.quantized_both(plain, tiled=(planned.plan.tiled, True))
        banks, ins = _both_coded((gate, up), _row_count(x), group_blocks, out_dtype, row_dtype, interpret,
                                 rounded, planned.tiled, joined=held == "joined")
        first, kept_first = {"planned": planned, "banks": banks}, (columns, ins)
    joined = _mx_quantized_product(x, (gate, up), group_blocks, transpose=True, rounded=rounded,
                                   out_dtype=out_dtype, interpret=interpret, decoded=decoded, **first)
    down = as_groups(w_down)
    hidden_laid = MxFp8.laid(jax.ShapeDtypeStruct((_row_count(x), width), out_dtype))
    plan = scaled_plan(hidden_laid, MxFp8.laid(down, transpose=True), group_blocks,
                       dtypes=(out_dtype,), whole=launched_whole(joined, down, group_blocks),
                       interpret=interpret, decoded=_mx_decoded(out_dtype, w_down.dtype))
    tiled = plan.tiled
    if kept:
        hidden, *values = MxFp8.gated(joined, activation, out_dtype=out_dtype, tiled=tiled, kept=True)
    else:
        hidden, values = MxFp8.gated(joined, activation, out_dtype=out_dtype, tiled=tiled), []
    codes = None
    if kept_first is not None:
        bank, (down_rows,) = _both_coded((down,), _row_count(x), group_blocks, out_dtype, out_dtype,
                                         interpret, rounded, tiled)
        codes = _ChainCodes(*kept_first, down_rows)
    else:
        bank = MxFp8.quantized(down, transpose=True, tiled=tiled, rounded_to=rounded)
    (out,) = plan(hidden, bank)
    return _ChainValue(out, (joined,), tuple(values), codes)


def _scaled_chain_value(recipe, x, w_ins, w_down, group_blocks, tensor_scales, activation, out_dtype,
                        interpret, rounded=None, grouped=False, kept=False,
                        held: _Holds | None = None) -> _ChainValue:
    """Decide each product on its own operands. The first projections share rows, so those
    scales can be tiled only if every consumer reads tiles. A dense up projection stores its
    activation as the down projection's codes and transposed scales when the template spans
    that epilogue. Otherwise the plain up product and activation quantizer each run their
    selected route. NVFP4 uses the delayed scales, MXFP8 the block scales alone. With `held` (MXFP8's),
    the codes its backward reads where its forward holds them (`_held_rows`), each matrix's beside the
    product coding it."""
    from dew.nn.kernels.templates.gemm import quantized

    if grouped:
        return _mx_gated_chain_value(x, w_ins, w_down, group_blocks, activation, out_dtype, interpret,
                                     rounded, kept, held)
    nv = recipe == "nvfp4"
    code = jnp.float4_e2m1fn if nv else jnp.float8_e4m3fn
    raw = x.codes if isinstance(x, MxFp8) else x
    banks = tuple(map(as_groups, w_ins))

    def plan(rows, matrix, *sources, finish=False, dtype=None):
        epilogue = forms = None
        if finish:
            shape = (rows.shape[0], matrix.shape[-1])
            gates = tuple(jax.ShapeDtypeStruct(shape, out_dtype) for _ in banks[:-1])
            epilogue = _rows_hook(recipe, activation, out_dtype, gates)
            forms = (None, *quantized.rows_forms(recipe))
        dtypes = (out_dtype, jnp.uint8, jnp.uint8) if finish else (out_dtype,)
        decoded = jnp.bfloat16 if nv else _mx_decoded(rows.dtype if dtype is None else dtype, matrix.dtype)
        return scaled_plan(Laid.of(rows, code, transpose=False), Laid.of(matrix, code, transpose=True),
                           group_blocks, dtypes=dtypes, interpret=interpret, decoded=decoded,
                           whole=launched_whole(*sources, matrix, group_blocks), epilogue=epilogue,
                           forms=forms, scalars=tensor_scales[1:] if finish else (), dense=finish)

    plain = None if held is None or nv else _held_rows(x, banks, group_blocks, out_dtype, interpret, held)

    def product(taken, rows, matrix, *gates, in_dtype=raw.dtype):
        """`taken`'s outputs over `rows` and `matrix` coded transposed, and the matrix's codes along its
        width where the chain holds them (`plain`, `_both_coded`), else None."""
        if plain is None:
            bank = (NvFp4Block.quantized(matrix, transpose=True, tiled=taken.tiled) if nv else
                    MxFp8.quantized(matrix, transpose=True, rounded_to=rounded, tiled=taken.tiled))
            return taken(rows, bank, *gates), None
        bank, (width_blocked,) = _both_coded((matrix,), _row_count(x), group_blocks, out_dtype, in_dtype,
                                             interpret, rounded, taken.tiled)
        return taken(rows, bank, *gates), width_blocked

    *gate, up = banks
    fused = plan(raw, up, x, *gate, *tensor_scales, finish=True)
    first = [plan(raw, matrix, x) for matrix in gate]
    chosen = fused if fused.tiled else plan(raw, up, x)
    tiled = chosen.tiled and all(each.tiled for each in first)
    columns = None
    if plain is not None:
        rows, columns = MxFp8.quantized_both(plain, tiled=(tiled, True))
    else:
        rows = (NvFp4Block.quantized(raw, tensor_scales[0], tiled=tiled) if nv else
                _mx_rows_operand(x, tiled=tiled))
    firsts = [product(each, rows, matrix) for each, matrix in zip(first, gate, strict=True)]
    gated = tuple(outputs[0] for outputs, _ in firsts)
    if fused.tiled:
        (value, codes, scales), up_width = product(chosen, rows, up, *gated)
        factors = jax.lax.bitcast_convert_type(scales.T, jnp.float8_e4m3fn if nv else MX_BLOCKS.scale)
        hidden = (NvFp4Block.packed(codes, factors, tensor_scales[1]) if nv else
                  MxFp8(jax.lax.bitcast_convert_type(codes, code), factors))
    else:
        (value,), up_width = product(chosen, rows, up)
        activated = activation(*gated, value).astype(out_dtype)
        hidden = (NvFp4Block.quantized(activated, tensor_scales[1]) if nv else MxFp8.quantized(activated))
    down = as_groups(w_down)
    (out,), down_width = product(plan(hidden.codes, down, hidden, dtype=out_dtype), hidden, down,
                                 in_dtype=out_dtype)
    return _ChainValue(out, (*gated, value),
                       codes=_chain_codes(columns, [*(width for _, width in firsts), up_width, down_width]))


@whole_first
def nvfp4_projection(x: jax.Array, w: jax.Array, group_blocks: jax.Array, *, out_dtype,
                     tensor_scale: jax.Array | None = None, weight_scale: jax.Array | None = None,
                     spans: tuple[int, ...] | None = None, interpret_on_cpu: bool = False,
                     sliced: bool = False, split: tuple[str, ...] = ()) -> jax.Array:
    """Each group's rows of `x` (`[rows, depth]`) times its matrix of `w` (`[groups, depth, width]`, or one
    group's `[depth, width]`, `as_groups`) in the NVFP4 recipe (row 2513: E2M1 every tensor, an E4M3 scale
    every 16 of each product's contraction under a tensor scale): `x` and `w` quantized along the depth, their
    product `nvfp4_block_product`. Its gradients are the recipe's own NVFP4 products, a surrogate of the
    quantized product's derivative (straight through each rounding), as `mxfp8_projection`'s: the input's the
    cotangent and `w` quantized along the width; the matrices' each group's rows and cotangent quantized along
    its tokens, their decoded values contracted over the group's rows in fp32 (`gemm_t`). Group `g` holds
    `group_blocks[g]` whole 128-row blocks. `tensor_scale`, `x`'s tensor scale in place of its own (a
    delayed-scaling recipe's, row 12721); `weight_scale`, the matrices' in place of their own, where `w` is
    columns of a matrix the recipe scales whole (`kept_columns`, row 15047); the gradients' operands their
    own, each exactly as known when it is quantized. `spans`, where given, the widths of the projections
    whose matrices `w`'s columns hold side by side (`joined_columns`, row 16536): each quantized as its own
    matrix at its own tensor scale and its cotangent at its own, the forward one product of them all, each
    span's columns scaled by its own after the sums, and its gradients each span's own (`_nvfp4_columns`).
    With `sliced`, each operand contributes both its quantization and its quantized residual. The forward
    and both gradients include the two first-order corrections in the same product (`_CROSS_TERMS`). `split`,
    the manual axes a map splits `x`'s rows over (`_recipe_projection`'s): each share's own current scales,
    the rows' and the cotangent's, the whole tensors' (`bits.nvfp4_own_scale`), its weight gradient reading
    them alike."""
    if spans is not None and weight_scale is not None:
        raise ValueError("a matrix's columns joined as several projections' (`spans`) take each one's own "
                         "tensor scale, not one of a whole matrix (`kept_columns`)")
    return _nvfp4_projection(x, w, group_blocks, tensor_scale, weight_scale, spans,
                             _CROSS_TERMS if sliced else _UNSLICED, tuple(split), jnp.dtype(out_dtype),
                             interpret_on_cpu)


def _nvfp4_value(*args):
    return _nvfp4_forward(*args)[0]


@whole_first
def nvfp4_amax(x: jax.Array) -> jax.Array:
    """`x`'s largest finite magnitude in fp32 (0 for none: an empty `x`, or one all NaN or infinite), no
    gradient through it: the value a delayed-scaling NVFP4 run records in its amax history for the
    projection `x` is the rows of (row 12721), the max over devices its state's to take."""
    return jax.lax.stop_gradient(_finite_largest(jnp.abs(x.astype(jnp.float32))))


@whole_first
def delayed_tensor_scale(history: jax.Array) -> jax.Array:
    """The NVFP4 tensor scale of an amax `history` (its last steps' largest magnitudes): the scale of their
    largest finite one (`bits.nvfp4_tensor_scale`, 1 for none), as Transformer Engine's delayed scaling
    takes it (row 12721): an empty history, or a step's NaN or infinite record, leaves the scale the other
    steps' rather than infinite or reset to 1."""
    from dew.algebra import bits

    return bits.nvfp4_tensor_scale(_finite_largest(jnp.asarray(history, jnp.float32)))


def _finite_largest(values: jax.Array) -> jax.Array:
    """The largest of `values`' finite entries and 0: an amax's reduction, defined on none."""
    return jnp.max(jnp.where(jnp.isfinite(values), values, jnp.float32(0)), initial=jnp.float32(0))


class Recipe(NamedTuple):
    """A low-precision recipe's projection (`recipe_projection`): `projection(x, w, group_blocks, out_dtype=)`
    over whole 128-row blocks, the width `block` its operands' scales cover along each product's
    contraction (each of a projection's depth and width), and the `choice` its products' routes report."""

    projection: Callable
    block: int
    choice: generation.Choice

    @property
    def tensor_scaled(self) -> bool:
        return self.choice == generation.Choice.NVFP4_BLOCK


RECIPES = {"blockwise_fp8": Recipe(blockwise_fp8_projection, SCALE_DEPTH, generation.Choice.BLOCKWISE_FP8),
           "mxfp8": Recipe(mxfp8_projection, MX_BLOCKS.depth, generation.Choice.MXFP8),
           "nvfp4": Recipe(nvfp4_projection, NVFP4_BLOCKS.depth, generation.Choice.NVFP4_BLOCK),
           "nvfp4_sliced": Recipe(functools.partial(nvfp4_projection, sliced=True),
                                 NVFP4_BLOCKS.depth, generation.Choice.NVFP4_BLOCK)}
"""The low-precision recipes a run's projections train in (`dew.nn.numerics.LowPrecision.recipe`), by name:
the one declaration of them, each product's sums fp32 and its gradients the recipe's own products of
requantized operands. DeepSeek-V3's blockwise FP8, its operands E4M3 by 1 x 128 activation tiles and 128 x
128 weight blocks under power-of-two scales; MXFP8 (OCP MX), E4M3 under a power-of-two scale every 32 of
each product's contraction; NVFP4, E2M1 under an E4M3 scale every 16 of it and a tensor scale."""


def _nvfp4_plan(x, matrix, groups, out_dtype, interpret, order, *, transpose=True, weight_factors=None):
    """Select on the actual placement and expanded contraction before laying out the scales."""
    lhs = Laid.of(x, jnp.float4_e2m1fn, transpose=False, slices=order[0])
    rhs = Laid.of(matrix, jnp.float4_e2m1fn, transpose=transpose, slices=order[1])
    return scaled_plan(lhs, rhs, groups, whole=launched_whole(x, matrix, groups), interpret=interpret,
                       dtypes=(out_dtype,), weight_factors=weight_factors)


def _nvfp4_forward(x, w, group_blocks, tensor_scale, weight_scale, spans, order, split, out_dtype, interpret):
    """The NVFP4 projection's value and its residuals: the operands and the tensor scales its quantization
    took (`x`'s own where no delayed scale was given, `w`'s own where no whole matrix's was, each span's own
    where `w` joins several, `_nvfp4_columns`), which its backward quantizes the same tensors at again, each
    scale one reduction of its tensor a step, not one a quantization (row 14083); a map's share's own the
    whole rows' (`split`, `_whole_scale`), which its weight gradient reads (rows 19361, 19403)."""
    bank = as_groups(w)
    factors = None if spans is None else _column_scales(bank.shape[-1])
    plan = _nvfp4_plan(x, bank, group_blocks, out_dtype, interpret, order, weight_factors=factors)
    rows = NvFp4Block.quantized(x, _whole_scale(x, tensor_scale, split), slices=order[0], tiled=plan.tiled)
    x_scale = rows.scale if tensor_scale is None else None
    matrices, scales, sides = _nvfp4_columns(bank, weight_scale, spans, order[1], plan.tiled)
    (value,) = plan(rows, matrices, *sides)
    return value, (x, w, group_blocks, (x_scale, scales))


def _whole_scale(values: jax.Array, given: jax.Array | None, split: tuple[str, ...]) -> jax.Array | None:
    """An NVFP4 quantization's tensor scale: the one `given` (a delayed recipe's), else where `split` axes
    split the rows the whole tensor's own (`bits.nvfp4_own_scale`); None, the share's own, elsewhere."""
    if given is not None or not split:
        return given
    return jax.lax.stop_gradient(bits.nvfp4_own_scale(values.astype(at_least_fp32(values.dtype)), split))


def _span_edges(spans: Sequence[int]) -> list[tuple[int, int]]:
    """Each span's `[start, end)` columns, side by side in order (`nvfp4_projection`'s `spans`)."""
    ends = list(itertools.accumulate(spans))
    return list(zip([0, *ends[:-1]], ends, strict=True))


def _nvfp4_columns(matrices, scales, spans, right, tiled, *, live=None):
    """Encode the columns of a bank or its cotangent. Each joined member
    keeps its own tensor scale, broadcast over its columns in the epilogue."""
    from dew.nn.kernels.templates.mosaic_sm100 import SCALE_ROWS

    if spans is None:
        bank = NvFp4Block.quantized(matrices, scales, transpose=True, slices=right, tiled=tiled, live=live)
        return bank, bank.scale, ()
    tiled = tiled and all(width % SCALE_ROWS == 0 for width in spans)
    given = (None,) * len(spans) if scales is None else scales
    members = [NvFp4Block.quantized(matrices[..., start:end], scale, transpose=True, slices=right,
                                     tiled=tiled, live=live)
               for (start, end), scale in zip(_span_edges(spans), given, strict=True)]
    codes = jnp.concatenate([member.codes for member in members], axis=-2)
    factors = jnp.concatenate([member.scales for member in members], axis=-4 if tiled else -2)
    scales = tuple(member.scale for member in members)
    columns = jnp.concatenate([jnp.broadcast_to(scale, (width,))
                               for scale, width in zip(scales, spans, strict=True)])
    return NvFp4Block(codes, factors, jnp.float32(1), tiled), scales, (columns,)


def _nvfp4_backward(spans, order, split, out_dtype, interpret, residuals, cotangent):
    """Quantize each cotangent at its own scale. Input gradients round
    independently, then sum in reverse projection order. Weight gradients
    contract the common rows once, with the same scale per span of columns."""
    del out_dtype
    x, w, group_blocks, *held = residuals

    def input_gradient(matrix, scale, dy):
        bank = as_groups(matrix)
        dx = _nvfp4_plan(dy, bank, group_blocks, x.dtype, interpret, order, transpose=False)
        pulled = NvFp4Block.quantized(dy, _whole_scale(dy, None, split), slices=order[0], tiled=dx.tiled)
        weights = NvFp4Block.quantized(bank, scale, slices=order[1], tiled=dx.tiled)
        (gradient,) = dx(pulled, weights)
        return gradient, pulled.scale

    if spans is None:
        x_scale, w_scale = held[0] if held else (None, None)
        d_x, dy_scale = input_gradient(w, w_scale, cotangent)
    else:
        (x_scale, member_scales), = held
        gradients = (input_gradient(w[..., start:end], scale, cotangent[..., start:end])
                     for (start, end), scale in zip(_span_edges(spans), member_scales, strict=True))
        parts, dy_scale = zip(*gradients, strict=True)
        d_x = functools.reduce(jnp.add, reversed(parts))
    d_w = _matrix_gradient(x, w, group_blocks, cotangent, interpret, scales=(x_scale, dy_scale),
                           order=order, spans=spans)
    return (*with_gradients_formed(d_x, d_w), None, None, None)


# The NVFP4 recipe's gradient (`nvfp4_projection`): a derivative of Dew's choosing (`Surrogate`); its tensor
# scales constants of the step (a delayed recipe's, its history's; a whole matrix's), no gradient through
# them.
_nvfp4_projection = bind(
    Statement("test_a_recipe_projection_holds_every_reverse_order",
              law=Reverse(_nvfp4_forward, _nvfp4_backward), nondiff_argnums=(5, 6, 7, 8, 9)),
    Realization(_nvfp4_value, kind=Surrogate()))


def _rows_hook(recipe: str, activation, out_dtype, gated: tuple) -> Hook:
    """A `recipe` chain's up epilogue (`_CHAINS`): its activation of the gate's rounded products (`gated`, its
    side tiles) and its own, quantized as the down projection's rows (`quantized.QuantizedRows`)."""
    from dew.nn.kernels.templates.gemm import quantized

    return Hook(quantized.QuantizedRows(activation, out_dtype, recipe),
                tuple(Side(gate, ('rows', 'columns')) for gate in gated))


def _nvfp4_chain_backward(out_dtype, interpret, residuals, cotangent, *, split: tuple[str, ...] = ()):
    """An NVFP4 chain's projections' reverse (`_nvfp4_backward`), each share's cotangent scaled as one."""
    return _nvfp4_backward(None, _UNSLICED, split, out_dtype, interpret, residuals, cotangent)


class _Chain(NamedTuple):
    """A recipe chain's (`_recipe_chain`): its `value` (`(x, w_ins, w_down, group_blocks, tensor_scales,
    activation, out_dtype, interpret)` to its output and its first projections' rounded products), its
    projections' own reverse mode (`backward`, the recipe's surrogate, `_chain_pulled` reads) and, where its
    first projections run as one product (a grouped chain's), theirs (`joined`)."""

    value: Callable
    backward: Callable
    joined: Callable | None = None


_CHAINS = {"blockwise_fp8": _Chain(_chain_value, _projection_backward, _blockwise_backward),
           "mxfp8": _Chain(functools.partial(_scaled_chain_value, "mxfp8"), _mx_backward, _mx_gradients),
           "nvfp4": _Chain(functools.partial(_scaled_chain_value, "nvfp4"),
                            _nvfp4_chain_backward)}
"""The recipe chains (`recipe_chain`, `_chained`) by their recipe's name (`RECIPES`'): an MLP's projections
whose down projection's rows its up projection's epilogue quantizes, each block's scale its own columns'
(blockwise FP8's 128, MXFP8's 32, NVFP4's 16), whole in every tile an epilogue reads out. Current-scaled
NVFP4 takes none: an activation's tensor scale its own, known only once it is formed whole."""

# A recipe chain's gradient (`chain`): the recipe's surrogate of each projection
# (`Surrogate`), its tensor scales constants of the step.
_recipe_chain = bind(
    Statement("test_a_recipe_chain_holds_every_reverse_order", law=Reverse(_chain_forward, _chain_backward),
              nondiff_argnums=(0, 6, 7, 8, 9, 10, 11, 12, 13)),
    Realization(_chain, kind=Surrogate()))


def dot_general(xla, path: tuple | None = None, columns: Callable[[jax.Array], jax.Array] | None = None):
    """`xla`, a layer's product (a `jax.lax.dot_general`, as flax's `Dense` takes one), in the run's
    low-precision recipe where its role takes the matrix product (`recipe_projection`), else through the
    template's dense product (`gemm` of one group) where the call is a matrix product (`lhs`'s last axis
    against a matrix's first, no batch axes, both of one dtype), or its grouped product where it batches
    (each batch member a group, `grouped_rows`), and a launch takes any of its products: the forward, the
    input gradient or the kernel gradient (`launched`). A call no launch takes is `xla`'s own
    program, differentiated by JAX, each of its products' routes reported with the reason no launch takes
    it (a declared cell's old route, a mesh axis splitting the operands, a CPU), so a layer runs as it ran
    before wherever the template declares XLA faster; every other product is `xla`'s. On a mesh whose
    automatic axes split the rows alone, where a launch takes a device's rows' product, each device's rows
    are its own call (`mapped_shards`), its matrix, the parameter at its variables `path`, placed by the
    traced program's layout: a kernel launch per device on its own rows (testing.md; rows 1306 and 1923).

    A `bias`, shaped to broadcast over the product's trailing axes, is added as `precision.biased` adds
    it; XLA's own product takes it inside its rule, the input's cotangent returned only with the kernel's
    and the bias's gradients formed, one barrier for both where the bias's own rule would add two (row
    6740). A `tensor_scale`, the rows' tensor scale under the run's delayed NVFP4 scaling, goes to the
    recipe's product (`recipe_general`); a product the recipe leaves reads none.

    Whole and row-sharded products fuse a column bias where the launch accepts it. `widened` gives
    the caller's fp32 sums for a once-rounded bias (`dew.nn.dense._rounds_once`).
    `columns` selects a packed projection's columns after the full matrix is placed and gathered.
    Only a matrix product takes it. The bias already has those columns, and the recipe is asked once
    for that selection (`dew.nn.dense.column_product`)."""
    def product(lhs, rhs, dimension_numbers, precision=None, preferred_element_type=None, bias=None,
                tensor_scale=None, widened=None, **kwargs):
        given = (lhs, rhs)

        def added(out):
            # A product another rule takes, the bias added past it by its own (`precision.biased`).
            return out if bias is None else biased(out, bias)

        def summed(widened: Callable[[jax.Array, jax.Array], jax.Array], bias: jax.Array):
            # A bias wider than the output rounded once with the product, where no epilogue takes it: the
            # caller's fp32 sums of the operands as it gave them (`widened`), the bias added, rounded once.
            return biased(widened(*given), bias).astype(out_dtype)

        (contracted, against), batch = dimension_numbers
        out_dtype = jnp.dtype(preferred_element_type or lhs.dtype)
        # An empty product is the layer's plain dot: no launch takes zero work (`recipe_general` declines it).
        nonempty = lhs.size != 0 and rhs.size != 0
        if columns is not None and (jnp.ndim(rhs) != 2 or tuple(map(tuple, batch)) != ((), ())):
            raise ValueError("a product keeps columns of a matrix, and this one batches")

        def recipe(matrix, **whole):
            # The run's low-precision recipe takes the product where the projection's role takes it; kept
            # columns at the whole matrix's scales (`kept_columns`).
            return None if kwargs else recipe_general(lhs, matrix, dimension_numbers, out_dtype,
                                                      tensor_scale=tensor_scale, **whole)

        plain = (nonempty and not kwargs and jnp.ndim(rhs) == 2 and lhs.dtype == rhs.dtype
                 and tuple(contracted) == (lhs.ndim - 1,) and tuple(against) == (0,)
                 and tuple(map(tuple, batch)) == ((), ()))
        # The bias's epilogue, decided once on the whole product as given, before a recipe, a map or a
        # slice of columns (`_biased_whole`); a bias the caller rounds once with the product, where no
        # epilogue takes it, the caller's fp32 sums', a recipe's and kept columns' among them.
        if plain and columns is None and (out := _biased_whole(lhs, rhs, bias, out_dtype, precision, path,
                                                               widened)) is not None:
            return out
        if widened is not None:
            if bias is None:
                raise ValueError("a product rounded once with its bias is given one")
            return summed(widened, bias)
        # Kept columns are asked once, of the matrix they keep (below, inside the map where one maps it).
        if columns is None and (taken := recipe(rhs)) is not None:
            return added(taken)
        if plain and path is not None and (shards := mapped_shards(lhs, (rhs,), (path,), out_dtype,
                                                                     precision)) is not None:
            def local(lhs, rhs, tensor_scale, side):
                if side is not None:
                    hook = _column_hook(side, out_dtype, rounded_once=False)
                    hook = _supported_bias(lhs, rhs, hook, out_dtype, precision, laid=depth_contiguous(path))
                    if hook is not None:
                        return _launched(lhs, rhs, path, epilogue=hook, out_dtype=out_dtype,
                                         precision=precision)
                out = product(lhs, rhs, dimension_numbers, precision, preferred_element_type,
                              tensor_scale=tensor_scale)
                return out if side is None else biased(out, side)

            def mapped(lhs, rhs, side=None):
                split, gathered = shards
                return on_shards(local, split, (lhs, rhs, tensor_scale, side), whole=(2, 3),
                                 gathered=gathered)

            if (columns is None and bias is not None and bias.dtype == out_dtype
                    and _column_bias(bias, rhs.shape[1]) and explicit_spec(bias) is None):
                return _fused_bias(mapped, mapped, out_dtype, lhs, rhs, bias)
            return added(mapped(lhs, rhs))
        if plain and path is not None:
            (rhs,) = held_whole(lhs, (rhs,), (path,))
        if columns is not None:
            # Placed and gathered whole above, the columns the product keeps taken now, the recipe's scales of
            # the whole matrix beside them (`kept_columns`).
            rhs, whole = kept_columns(rhs, columns)
            if (taken := recipe(rhs, **whole)) is not None:
                return added(taken)
        if plain and rhs.size != 0:  # no launch takes no columns
            rows_shape = jax.ShapeDtypeStruct((math.prod(lhs.shape[:-1]), lhs.shape[-1]), lhs.dtype)
            if launches(rows_shape, jax.ShapeDtypeStruct(rhs.shape, rhs.dtype), out_dtype, precision,
                        whole=launched_whole(lhs, rhs), laid=depth_contiguous(path)):
                return added(_launched(lhs, rhs, path, out_dtype=out_dtype, precision=precision))
        elif (nonempty and not kwargs and lhs.dtype == rhs.dtype and batch[0] and not automatic_axes()
              and (out := _grouped_product(lhs, rhs, dimension_numbers, out_dtype, precision)) is not None):
            return added(out)
        # The kernel's gradient placed where the layout places the kernel (`shard_placement`), the bias's as
        # formed: the whole kernel's product alone, the layout's placement read at its stored shape; a kernel
        # held whole for the backward (`held_whole`) leaves as its constraint's transpose leaves it, and kept
        # columns (`kept_columns`, a packed layer's members apart) as formed.
        placeable = plain and path is not None and columns is None and not keeps_gathered()
        placement = shard_placement(lhs, (rhs,), (path,)) if placeable else None
        kernel = None if placement is None else placement[1][1]
        # A gathered parameter's gradient is already typed unreduced. Its primal's reduced
        # placement would force a sum before the gather's transpose.
        placed = () if kernel is None or kernel.reduced else (kernel, *(() if bias is None else (None,)))
        taken = _in_layer_product(xla, dimension_numbers, precision, preferred_element_type, placed,
                                  laid=plain and depth_contiguous(path), **kwargs)
        return taken(lhs, (rhs,) if bias is None else (rhs, bias))

    return product


def _biased_whole(lhs, rhs, bias, out_dtype, precision, path, widened) -> jax.Array | None:
    """`lhs @ rhs` and `bias` as one template launch where the launch takes the bias in its epilogue
    (`bias_hook`): its kernel placed as its layout holds it (`held_whole` at `path`), the recipe it is not
    reported (`declined_recipe`), in the arithmetic the layer's contract states: a bias of the output's dtype
    after the product's rounding, its derivatives the launch's; a bias the caller rounds once with the
    product (`widened`, its fp32 sums), its value the launch's and its tangent the widened product's
    (`_fused_bias`). None where no launch takes it."""
    hook = bias_hook(lhs, rhs, bias, out_dtype, precision, rounded_once=widened is not None,
                     laid=depth_contiguous(path))
    if hook is None:
        return None
    declined_recipe(*rhs.shape)
    if path is not None:
        (rhs,) = held_whole(lhs, (rhs,), (path,))
    if widened is None:
        return _launched(lhs, rhs, path, epilogue=hook, out_dtype=out_dtype, precision=precision)

    def launched(lhs, rhs, bias):
        hook = bias_epilogue(bias, rhs.shape[1], out_dtype, rounded_once=True)
        if hook is None:
            raise ValueError(f"a {jnp.shape(bias)} bias is no epilogue of a {rhs.shape[1]}-column product")
        return _launched(lhs, rhs, path, epilogue=hook, out_dtype=out_dtype, precision=precision)

    return _fused_bias(launched, widened, out_dtype, lhs, rhs, bias)


_SQUARES: collections.OrderedDict[Hashable, Held[bool]] = collections.OrderedDict()


def squared_product(rows, matrix, name, norm, *, precision, interpret_on_cpu=False,
                    prologue=NO_HOOK, epilogue=NO_HOOK, applied=None, applied_name=None):
    """The checkpointed rows and their sum of squares where that store wins.
    Else None leaves the caller its ordinary product and norm."""
    from dew.algebra.fusion import DECISIONS_HELD, choice_context
    from dew.nn.kernels import fused_gemm, gemm_route
    from dew.nn.kernels.templates.gemm.hooks import StatedEpilogue
    from dew.nn.norms import Squared

    dtype, finish = jnp.dtype(rows.dtype), epilogue.fn
    if matrix.shape[-1] % fused_gemm.SUMMED.divisor or dtype.itemsize > 2:
        return None

    def squared(acc, *sides):
        value = acc if finish is None else finish(acc, *sides)
        rounded = value.astype(dtype)
        return rounded, jnp.square(rounded.astype(jnp.float32))

    after = StatedEpilogue(squared, (), out_forms=(None, fused_gemm.SUMMED))
    outputs = (dtype, jnp.dtype(jnp.float32))
    inputs, weight, original, before, held = jax.tree.map(
        lambda v: jax.ShapeDtypeStruct(v.shape, v.dtype), (rows, matrix, epilogue, prologue, applied))
    key = inputs, weight, original, before, held, norm, precision, interpret_on_cpu, choice_context()

    def priced():
        from dew.nn.kernels import norm_swiglu

        # The complete rows of this device's projection, after its map has
        # gathered the weight. Its quoted norm reads these same rows.
        source = inputs.update(shape=(inputs.shape[0], weight.shape[-1]))
        with generation.probing():
            consumes = norm_swiglu.consumes_supplied_total(
                norm.norm.implementation, source, norm.scale, norm.norm.dtype or dtype,
                fp32_statistics=True)
        if not consumes:
            # Only a supplied-total norm consumer uses the GEMM sum-of-squares epilogue.
            return False
        return gemm_route.stores_consumer(inputs, weight, original, after, outputs, norm,
                                          prologue=before, applied=held, precision=precision,
                                          interpret_on_cpu=interpret_on_cpu)

    if not _cache.holding(_SQUARES, key, priced, DECISIONS_HELD):
        return None
    out, partials = gemm(rows, matrix, epilogue=Hook(after, epilogue.sides), out_dtype=dtype,
                         stages=(generation.Choice.GEMM_EPILOGUE,),
                         out_dtypes=outputs, summed_as=(dtype,), precision=precision, prologue=prologue,
                         interpret_on_cpu=interpret_on_cpu, applied=applied, applied_name=applied_name)
    # The norm reads both leaves. Saving or offloading the rows without
    # their total would replay the entire projection for that one scalar.
    value = Squared(out, jax.lax.stop_gradient(partials).sum(axis=0)[:, None])
    return value if name is None else jax.tree.map(lambda leaf: checkpoint_name(leaf, name), value)


def _launched(lhs, rhs, path, **options) -> jax.Array:
    """`lhs @ rhs` through the template's dense product (`gemm`'s `options`: an accepted bias epilogue), its
    rows `lhs`'s leading axes, the matrix read where the weight at `path` lies (`presented`)."""
    matrix, transposed = presented(rhs, path)
    out = gemm(lhs.reshape(-1, lhs.shape[-1]), matrix, transpose_rhs=transposed, **options)
    return out.reshape(*lhs.shape[:-1], rhs.shape[1])


def _biased_value(launch, product, out_dtype, lhs, rhs, bias):
    """The accepted launch adds the column bias directly to its output tile."""
    return launch(lhs, rhs, bias)


def _biased_meaning(launch, product, out_dtype, lhs, rhs, bias):
    """The caller's unhooked product, with the bias gradient summed over all its rows in fp32.

    A once-rounded projection leaves its product wide. A sharded projection returns its rounded
    product from the map, keeping the bias's reduction outside the kernel gradient's formation barrier.
    """
    return biased(product(lhs, rhs), bias).astype(out_dtype)


_fused_bias = bind(
    Statement("test_a_once_rounded_biased_layer_holds_every_order", meaning=_biased_meaning,
              nondiff_argnums=(0, 1, 2)),
    Realization(_biased_value, kind=KernelGlue()),
)


def _grouped_product(lhs, rhs, dimension_numbers, out_dtype, precision) -> jax.Array | None:
    """A batched projection's members as uniform groups (`grouped_rows`, Appendix C row 4): one grouped GEMM
    where a launch takes any of its products, as a dense one's (DeepSeek V4's `o_a_proj`, a `DenseGeneral`
    over its groups; spec alignment SA20261119pm F36); None where none does. One member is the dense product
    it is, probed and run as one: the dense product's cells, not one group's (head review of 0099a4701 F3),
    its bank of one handed on as held (row 14192)."""
    rows, matrices, count, shape = grouped_rows(lhs, rhs, dimension_numbers)
    one = matrices.shape[0] == 1
    probed = jax.ShapeDtypeStruct(matrices.shape[1:], matrices.dtype) if one else matrices
    sizes = None if one else jnp.full((matrices.shape[0],), count, jnp.int32)
    if not launched(rows, probed, out_dtype, precision):
        return None
    return gemm(rows, matrices, sizes, out_dtype=out_dtype, precision=precision).reshape(shape)


def _in_layer_product(xla, dimension_numbers, precision, preferred_element_type,
                      placed: tuple[jax.sharding.PartitionSpec | None, ...] = (), *, laid: bool = False,
                      **kwargs):
    """A projection's product no launch takes, XLA's own (`xla`, any of its forms: a batched one's, DeepSeek
    V4's grouped `o_a_proj`), of its rows and its parameters, its kernel and its bias where it has one
    (added as `precision.biased` adds it, a span the algebra pass keeps as that one is), through the rule
    as the template's is (`derivatives.bind`'s launch arm, bound here with its placements,
    `Realization.placed`): the input's cotangent returned only with the parameters' gradients formed, one
    barrier for both, each gradient formed where `placed` places its parameter (the kernel where the layout
    places it, `shard_placement`), so the partitioner reduce-scatters it there as a map's gather's
    transpose does (`on_shards`), never summing it whole on every device first (row 15877). A matrix that
    lies with its depth contiguous (`laid`, `presented`) is multiplied as its transposed view, so the
    program names the order it lies in to any pass that replays the product (`fusion.product_form`'s
    `transpose_rhs`)."""
    def portable(lhs, parameters):
        rhs, *bias = parameters
        numbers = dimension_numbers
        if laid:
            (contracted, _), batch = dimension_numbers
            rhs, numbers = jnp.swapaxes(rhs, 0, 1), ((contracted, (1,)), batch)
        out = xla(lhs, rhs, numbers, precision=precision, preferred_element_type=preferred_element_type,
                  **kwargs)
        return marked(Protected(), biased_value)(out, *bias) if bias else out

    return bind(Statement("test_a_bound_launch_holds_every_order", meaning=portable),
                Realization(portable, launch=True, placed=placed))


def rows_split(lhs: jax.Array | jax.ShapeDtypeStruct) -> jax.sharding.PartitionSpec | None:
    """A projection or router can run locally when every active mesh axis splits complete rows: its first two
    row dimensions split as they lie on Explicit and Auto axes alike (`sharding.rows_on_mesh`: an Explicit
    placement's axes and the logical batch and sequence layout's Auto axes, a mesh of both too), every
    later row dimension as its Explicit placement splits it (a router's `[B, H, W, D]` rows on `W`); an
    enclosing vmap's axis held by the map (`_row_axes`). A split feature axis or a partial sum needs its own
    arithmetic."""
    mesh = jax.sharding.get_abstract_mesh()
    if not automatic_axes() or lhs.ndim < 2:
        return None
    rows = tuple(rows_on_mesh(lhs))
    if (placed := explicit_placement(jax.typeof(lhs))) is not None:
        spec = placed.spec
        if spec.reduced or spec.unreduced or (len(spec) == lhs.ndim and spec[-1] is not None):
            return None
        rows += spec_partitions(spec, lhs.ndim)[len(rows):lhs.ndim - 1]
    split = jax.sharding.PartitionSpec(*rows)
    return split if _row_axes() == set(stacked_axes(mesh, spec_axes(split))) else None


def _row_axes() -> set[str]:
    """The automatic axes a projection's per-shard map splits its rows over (`rows_split`, `_recipe_map`):
    every one but an enclosing vmap's (`vmapped_axes`: a pipeline stage's), which the map's batching lays each
    device's own lane on, its rows whole there, as a row kernel's map does."""
    return set(automatic_axes()) - vmapped_axes()


def mapped_shards(lhs: jax.Array, matrices: tuple[jax.Array, ...], paths: tuple, out_dtype,
                  precision: PrecisionLike) -> tuple[jax.sharding.PartitionSpec, dict] | None:
    """Where a projection of `lhs` by `matrices` (one, or a joined projection's kernels side by side, each
    the parameter at its variables `path`) runs per shard, as fully sharded data parallelism defines one
    (`shard_placement`): the rows as `rows_split` splits them and each matrix where the traced program's
    layout places it (`placing`, `Layout.leaf_spec`), gathered whole in the map (`on_shards`' `gathered`),
    so its gradient leaves the map reduce-scattered back to that placement. This holds where a launch takes
    the device's rows or the direct dot wins their price (`launched`'s decision, reported inside the map),
    or where its layer is one
    its decoder stack tied a layer early (`dew.nn.sharding.tied_at_layer`), whose weights' reduce-scatters
    the stack binds a layer behind: a device's own product there XLA's where no launch takes it, its partial
    gradient formed in the map and its reduce-scatter the gather's transpose past it, as a launch's is (the
    partitioner's product forms its gradient and its reduce-scatter as one, which no boundary defers without
    deferring the product and holding its inputs, row 15881). None elsewhere, the product the partitioner's:
    no rows split alone, no layout traced under, or a product without a local choice (a CPU or a TPU)
    outside a tied layer, its matrices
    gathered whole before it where the step keeps its gathered weights (`held_whole`)."""
    placement = shard_placement(lhs, matrices, paths)
    if placement is None:
        return None
    split, gathered, rows = placement
    mesh = jax.sharding.get_abstract_mesh()
    decision = _gathered_projection(rows, matrices, paths, out_dtype, precision)
    # In a tied layer, a matrix the layout places apart, whose gather's transpose the boundary defers; a
    # replicated one has none to defer and stays the partitioner's (row 15908).
    apart = _cache.TIED_AT_LAYER.value and any(spread_apart(spec, mesh, matrices[index - 1])
                                               for index, spec in gathered.items())
    return (split, gathered) if decision is not _Placement.PARTITIONED or apart else None


def _gathered_projection(rows, matrices, paths, out_dtype, precision):
    """Price forward, dX and dW inside the map that gathers the weights, read as the weights at `paths` lie.
    The decision key includes this same manual mesh when the layer runs there."""
    from dew.nn.programs import within_map

    mesh = jax.sharding.get_abstract_mesh()
    with within_map(mesh, (*mesh.auto_axes, *mesh.explicit_axes), check_vma=False):
        width = sum(each.shape[1] for each in matrices)
        matrix = jax.ShapeDtypeStruct((rows.shape[-1], width), matrices[0].dtype)
        product = declared(rows.dtype, precision, outputs=(out_dtype,), operands=(rows.dtype, matrix.dtype))
        decision, _ = _decided(rows, matrix, jnp.dtype(out_dtype), product, whole=True,
                               laid=all(map(depth_contiguous, paths)))
        return decision


def held_whole(lhs: jax.Array, matrices: tuple[jax.Array, ...], paths: tuple) -> tuple[jax.Array, ...]:
    """`matrices` as the partitioner's product of `lhs` by them reads them: where the step keeps each layer's
    gathered weights for its backward (`dew.nn.residuals.keeping_gathered`) and the traced placement splits
    a matrix over devices the rows split alone (`shard_placement`), that matrix constrained whole, the
    gathered value named (`GATHERED_WEIGHTS`) for the backward to read rather than gather again; the product
    stays the partitioner's, its sums as they were. Each other matrix, and every one elsewhere, as it is."""
    placement = shard_placement(lhs, matrices, paths) if keeps_gathered() else None
    if placement is None:
        return matrices
    _, gathered, _ = placement
    return tuple(checkpoint_name(constrained(each, jax.sharding.PartitionSpec()), GATHERED_WEIGHTS)
                 if spec_axes(gathered[1 + index]) else each
                 for index, each in enumerate(matrices))


def shard_placement(lhs: jax.Array, matrices: tuple[jax.Array, ...], paths: tuple
                    ) -> tuple[jax.sharding.PartitionSpec, dict, jax.ShapeDtypeStruct] | None:
    """The row split, the specs of `matrices` by operand index, and flat local rows, if eligible:
    `matrices` the matrices and their `[features]` biases (a fused MLP's, `dew.nn.gated_mlp`), each placed
    by its spec. Ordinary FSDP gathers shards inside the map. A gathered loop already holds each
    matrix whole and reduced, and each vector whole and replicated (`sharding.gathered_over`). Carry
    that type into the map so its transpose leaves the device's partial gradient of a matrix unreduced
    until the loop's one reduce-scatter, and sums a vector's over the axes as an Auto axis would."""
    layout = placed_layout()
    if layout is None or (split := rows_split(lhs)) is None:
        return None
    mesh = jax.sharding.get_abstract_mesh()
    gathered = {}
    for index, (path, matrix) in enumerate(zip(paths, matrices, strict=True), start=1):
        # Each Explicit axis as the weight's type states it, partitioned (gathered in the map) or whole,
        # reduced where a gathered loop holds it (row 17369); a partial sum still to take is no weight's.
        typed = explicit_placement(jax.typeof(matrix)) if mesh.explicit_axes else None
        spec = jax.sharding.PartitionSpec() if typed is None else typed.spec
        if spec.unreduced or (typed is not None and matrix.ndim not in (1, 2)):
            return None
        if mesh.auto_axes:
            # Each Auto axis as the layout places it, read at the stored path (a scanned layer's run would
            # reshard its whole bank every iteration).
            spec = _placed_beside(spec, auto_part(layout.leaf_spec(mesh, stored_path(path), matrix), mesh),
                                  matrix.ndim)
        gathered[index] = spec
    held = shard_shapes((lhs,), (split,))[0]
    rows = jax.ShapeDtypeStruct((math.prod(held.shape[:-1]), held.shape[-1]), lhs.dtype)
    return split, gathered, rows


def _placed_beside(spec: jax.sharding.PartitionSpec, auto: jax.sharding.PartitionSpec,
                   ndim: int) -> jax.sharding.PartitionSpec:
    """`spec` (a weight's Explicit placement and its sums) with `auto` (its Auto axes' placement) beside each
    dimension's Explicit axes: the weight's one placement on a mesh of both, its sums kept."""
    def entry(dimension: int):
        axes = [*mesh_axes(spec[dimension] if dimension < len(spec) else None)]
        axes += [axis for axis in mesh_axes(auto[dimension] if dimension < len(auto) else None)
                 if axis not in axes]
        return None if not axes else axes[0] if len(axes) == 1 else tuple(axes)

    return spec.update(partitions=tuple(entry(dimension) for dimension in range(ndim)))


def depth_contiguous(path) -> bool:
    """Whether the weight at `path` (`kernel_path`'s, a module's own) lies with its depth contiguous in the
    program traced (`dew._cache.DEPTH_CONTIGUOUS`, a server's `parameter_formats`), read at its stored path
    (`stored_path`: a scanned run's layer at its bank)."""
    held = _cache.DEPTH_CONTIGUOUS.value
    return bool(held) and path is not None and tuple(entry.key for entry in stored_path(path)) in held


def presented(matrix, path) -> tuple[jax.Array, bool]:
    """`matrix` as a launch reads it where it lies, and whether that view is its transpose (`gemm`'s
    `transpose_rhs`): `[..., width, depth]` where the weight at `path` lies depth-contiguous
    (`depth_contiguous`), so a launch's copy reads its bytes in place, as XLA's own product does."""
    if depth_contiguous(path):
        return jnp.swapaxes(matrix, -1, -2), True
    return matrix, False


def kernel_path(layer) -> tuple:
    """The variables path of `layer`'s kernel (`('params', *its scope, 'kernel')`), as the layout reads a
    parameter's (`Layout.leaf_spec`)."""
    return tuple(jax.tree_util.DictKey(name) for name in ('params', *layer.scope.path, 'kernel'))


def extents(lhs_shape: tuple[int, ...], rhs_shape: tuple[int, ...], dimension_numbers) -> tuple[int, int]:
    """A layer's product's depth and width as matrices (`jax.lax.dot_general`'s `dimension_numbers` over
    operands of these shapes), the extents a recipe reads (`recipe_refusal`), `recipe_general`'s and a
    wrapped product's refusal's alike (`dew.nn.dense`): the depth the product of the left operand's
    contracting axes, the width the product of the kernel's free axes, neither contracting nor batch."""
    (contracted, against), (_, batched_rhs) = (tuple(map(tuple, pair)) for pair in dimension_numbers)
    return (math.prod(lhs_shape[axis] for axis in contracted),
            math.prod(rhs_shape[axis] for axis in range(len(rhs_shape)) if axis not in against + batched_rhs))


def _bias_added(acc: jax.Array, bias: jax.Array) -> jax.Array:
    """A 16-bit layer's fp32 bias added to its product in the GEMM's epilogue (`bias_epilogue`) and rounded
    once with it, as torch's addmm rounds them (`dew.nn.dense._rounds_once`, row 634): the `[1, N]` side
    spread over the rows at the accumulator's width, so JAX's derivative of the epilogue sums the bias's
    gradient over the rows at fp32 or wider, the sum rounded once to the output's dtype by the epilogue's
    store. Elementwise past that one spread of a column's value, so a launch runs it on its tile alone
    (`templates.gemm.locality`): `precision.biased_value`'s spread, a CPU branch of products by ones
    (`precision.spread`), is no tile's."""
    return acc + bias.astype(acc.dtype)


def _rounded_then_added(acc: jax.Array, bias: jax.Array, dtype) -> jax.Array:
    """A bias of the output's `dtype` added to its product as flax adds it (`precision.biased`): the
    accumulator rounded to `dtype`, the side (`bias_epilogue`'s, at least fp32) added at the side's width,
    the sum rounded to `dtype`. The two are values of `dtype`, whose fp32 sum rounded to `dtype` is their sum
    in `dtype` (fp32's 24 bits are at least 2p + 2 of bfloat16's and float16's p, so the second rounding is
    innocuous): the layer's values unchanged (kernel-templates.md, `dew.nn.dense`). Spread at fp32, the
    bias's gradient, JAX's derivative of the epilogue, sums the rows at fp32 and rounds once to the bias's
    dtype, as the layer's own rule sums it."""
    wide = at_least_fp32(bias.dtype)
    return (acc.astype(dtype).astype(wide) + bias.astype(wide)).astype(dtype)


# Stable function identities let equal bias hooks share their launch decision.
_ROUNDED_THEN_BIASED = {jnp.dtype(dtype): functools.partial(_rounded_then_added, dtype=dtype)
                        for dtype in (jnp.bfloat16, jnp.float16, jnp.float32)}


def _column_bias(bias: jax.Array, width: int) -> bool:
    return bool(bias.shape) and bias.shape[-1] == bias.size == width


def _column_hook(bias: jax.Array, out_dtype, *, rounded_once: bool) -> Hook | None:
    """A column side in the dtype held by the launch. A mapped value reads the stored bias directly."""
    added = _bias_added if rounded_once else _ROUNDED_THEN_BIASED.get(jnp.dtype(out_dtype))
    if added is None:
        return None
    return Hook(added, (Side(bias.reshape(1, bias.size), (None, "columns")),))


def bias_epilogue(bias: jax.Array, width: int, out_dtype, *, rounded_once: bool = False) -> Hook | None:
    """The template's epilogue adding `bias` to a dense product of `width` columns in `out_dtype`: the
    contract's arithmetic exactly (`_ROUNDED_THEN_BIASED`; `_bias_added` where the caller rounds the bias
    once with the product, `rounded_once`), the bias one value a column (`[width]`, or a DenseGeneral's
    `[1, ..., width]`) as a rank-equal `[1, N]` side over the columns (`(None, 'columns')`, folded to
    `('groups', 'columns')` `[B, N]` under vmap), held at least fp32, so its gradient sums at fp32 as the
    bias's own rule sums it (`precision.broadcast_summed`); None for one of other axes or none (a scalar),
    and for an output of a dtype no epilogue adds in."""
    if not _column_bias(bias, width):
        return None
    return _column_hook(bias.astype(at_least_fp32(bias.dtype)), out_dtype, rounded_once=rounded_once)


def bias_hook(lhs: jax.Array, rhs: jax.Array, bias: jax.Array | None, out_dtype, precision: PrecisionLike, *,
              rounded_once: bool = False, laid: bool = False) -> Hook | None:
    """The epilogue a whole dense product `lhs @ rhs` adds `bias` in, the one decision `dot_general`'s
    dispatch and a read of its columns (`dew.nn.dense.column_product`) both take: its hook (`bias_epilogue`)
    where the product's launch takes it (`gemm.epilogue_capable` of the hook itself: not a named CUTLASS, nor
    a named kernel refusing the product, nor XLA's route, where the bias is added after the product as
    before). None where the run's low-precision recipe takes the product (it adds its bias by its own rule,
    a once-rounded one in the caller's fp32 sums that quantize), a mesh splits the bias or the operands (a
    launch refuses a split side, `launched_whole`), or the bias is of another dtype than the output but the
    caller rounds it once with the product (`rounded_once`, `dew.nn.dense._rounds_once`), as flax's
    addition would promote it; a matrix lying depth-contiguous (`laid`) asked as its launch reads it."""
    if bias is None or lhs.size == 0 or rhs.size == 0 or jnp.ndim(rhs) != 2 or lhs.dtype != rhs.dtype:
        return None
    if not rounded_once and jnp.dtype(bias.dtype) != jnp.dtype(out_dtype):
        return None
    if recipe_takes(*rhs.shape) or not launched_whole(lhs, rhs, bias):
        return None
    hook = bias_epilogue(bias, rhs.shape[1], out_dtype, rounded_once=rounded_once)
    return _supported_bias(lhs, rhs, hook, out_dtype, precision, laid=laid)


def _supported_bias(lhs, rhs, hook: Hook | None, out_dtype, precision, *, laid: bool = False) -> Hook | None:
    """The bias epilogue a device's product accepts, its side as held there, its matrix as read (`laid`)."""
    if hook is None:
        return None
    # The rows, kernel and side as the launch reads them: whole (`launched_whole`), so placed nowhere; a
    # mesh's placement of the whole operands is no launch's.
    rows, kernel = (jax.ShapeDtypeStruct(shape, each.dtype)
                    for shape, each in (((math.prod(lhs.shape[:-1]), lhs.shape[-1]), lhs),
                                        (rhs.shape[::-1] if laid else rhs.shape, rhs)))
    probe = Hook(hook.fn, tuple(Side(jax.ShapeDtypeStruct(side.value.shape, side.value.dtype), side.axes)
                                for side in hook.sides))
    if not epilogue_capable(rows, kernel, out_dtype=out_dtype, precision=precision, epilogue=probe,
                            transpose_rhs=laid):
        return None
    return hook


def declined_recipe(depth: int, width: int) -> None:
    """The run's low-precision recipe's route for a `depth` x `width` projection it leaves (`recipe_refusal`),
    reported with its reason as `recipe_projection` reports it: what a product whose bias joins its launch's
    epilogue (`bias_hook`, past the recipe) publishes of the recipe it is not."""
    from dew.nn.numerics import recipe_role

    held, refusal = recipe_role(), recipe_refusal(depth, width)
    if held is not None and refusal is not None:
        generation.route(RECIPES[held[0].recipe].choice, kernel="unquantized", preferred=held[0].recipe,
                         refusal=refusal)


def recipe_general(lhs: jax.Array, rhs: jax.Array, dimension_numbers, out_dtype, *,
                   tensor_scale: jax.Array | None = None, weight_scale: jax.Array | None = None
                   ) -> jax.Array | None:
    """A layer's product (`jax.lax.dot_general`'s `dimension_numbers`) in the run's low-precision recipe
    (`recipe_projection`), as matrices (`grouped_rows`): a dense projection's free rows against its kernel's
    contracted axes, a batched one's (a grouped output projection's, DeepSeek V4's `o_a_proj`) each batch
    member a group of rows against its own matrix, the result in `dot_general`'s order; None where
    `recipe_projection` takes none of it, and where the run trains in no recipe before any operand is laid
    out as matrices: an operand an explicit mesh axis splits takes no reshape that does not state where its
    rows lie. `tensor_scale`, the rows' tensor scale under the run's delayed scaling, an operand of the
    product as `recipe_projection` takes it (a traced value: a scale held in no trace's key would serve a
    later scale's call the first one's program). `weight_scale`, `recipe_projection`'s (`kept_columns`)."""
    from dew.nn.numerics import recipe_role

    # An empty product is its layer's plain dot, whatever the recipe: no quantizer takes zero work, and no
    # empty operand lays out as matrices (row 13328).
    if recipe_role() is None or lhs.size == 0 or rhs.size == 0:
        return None
    # Complete operands, once, before a scale reads them or a map splits them (an input formed from partial
    # sums on an Explicit mesh, `recipe_projection`'s).
    lhs, rhs, tensor_scale, weight_scale = reductions_dropped(
        sums_taken((lhs, rhs, tensor_scale, weight_scale)))
    (contracted, _), (batch, _) = dimension_numbers
    if (not batch and tuple(contracted) == (lhs.ndim - 1,)
            and recipe_refusal(*extents(lhs.shape, rhs.shape, dimension_numbers)) is None
            and (spec := _recipe_map(lhs)) is not None):
        # A layer's tokens placed as they lie (a sequence axis's beside the rows'), each device's laid out as
        # matrices and multiplied in its own map, the matrix and the scales whole (`_recipe_map`).
        split = _row_domain(spec)

        def local(lhs, rhs, tensor_scale, weight_scale):
            out = _recipe_general(lhs, rhs, dimension_numbers, out_dtype, tensor_scale, weight_scale, split)
            assert out is not None, "the recipe takes the product on every device as on the whole"
            return out

        return on_shards(local, spec, (lhs, rhs, tensor_scale, weight_scale), whole=(1, 2, 3))
    return _recipe_general(lhs, rhs, dimension_numbers, out_dtype, tensor_scale, weight_scale,
                           stated_row_axes())


def _recipe_general(lhs, rhs, dimension_numbers, out_dtype, tensor_scale, weight_scale, split
                    ) -> jax.Array | None:
    """`recipe_general`'s product laid out as matrices (`grouped_rows`), each device's share's where its map
    splits the rows over `split` (`_recipe_projection`'s)."""
    rows, matrices, count, shape = grouped_rows(lhs, rhs, dimension_numbers)
    batched = bool(dimension_numbers[1][0])
    sizes = jnp.full((matrices.shape[0],), count, jnp.int32) if batched else None
    out = _recipe_projection(rows, matrices, sizes, out_dtype=out_dtype, tensor_scale=tensor_scale,
                             weight_scale=weight_scale, split=split)
    return None if out is None else out.reshape(shape)
def grouped_rows(lhs: jax.Array, rhs: jax.Array, dimension_numbers
                 ) -> tuple[jax.Array, jax.Array, int, tuple]:
    """A layer's product (`jax.lax.dot_general`'s `dimension_numbers`) laid out as a grouped GEMM's operands:
    its rows `[groups * count, depth]` (each batch member's free rows, `count` a member, in turn), its
    matrices `[groups, depth, width]` (a member's kernel each), or a product batching none its one matrix
    `[depth, width]`, the rows a group, and the result's shape in `dot_general`'s order (batch, `lhs`'s free
    axes, `rhs`'s): Appendix C row 4's batch axes as uniform groups, the one layout the recipe's and the
    template's products read. A kernel already so laid out is its matrices as it is, no copy of it made, which
    a scan over a model's layers then forwards from its stacked weights to the products' derivatives (row
    14192)."""
    (contracted, against), (batched, batched_rhs) = (tuple(map(tuple, pair)) for pair in dimension_numbers)
    free = [axis for axis in range(lhs.ndim) if axis not in contracted + batched]
    free_rhs = [axis for axis in range(rhs.ndim) if axis not in against + batched_rhs]
    groups = math.prod(lhs.shape[axis] for axis in batched)
    count = math.prod(lhs.shape[axis] for axis in free)
    depth, width = extents(lhs.shape, rhs.shape, dimension_numbers)
    rows = jnp.transpose(lhs, (*batched, *free, *contracted)).reshape(groups * count, depth)
    order = (*batched_rhs, *against, *free_rhs)
    laid = rhs if order == tuple(range(rhs.ndim)) else jnp.transpose(rhs, order)
    held = (groups, depth, width) if batched else (depth, width)
    matrices = laid if laid.shape == held else laid.reshape(held)
    shape = (*(lhs.shape[axis] for axis in (*batched, *free)), *(rhs.shape[axis] for axis in free_rhs))
    return rows, matrices, count, shape


def launched(rows: jax.Array, matrix: jax.Array | jax.ShapeDtypeStruct, out_dtype,
             precision: PrecisionLike) -> bool:
    """Whether a launch takes any of the product `rows @ matrix`'s products on the call's target
    (`grouped_matmul.GROUPED`), `matrix` one `[depth, width]` (a dense product) or `[groups, depth, width]`
    (a batched one's uniform groups of rows, `grouped_rows`): its forward, its input gradient or its kernel
    gradient, as `gemm` and its reverse mode make them, each read without its report (`selection.selected`).
    Where none does, the forward's route is reported, as XLA runs it. Decided once a key (`_decided`), its
    routes reported again at every call: a model's projections ask the same question at every layer's
    trace (row 3213: a warm start spent 10.9 of its 75.6 seconds selecting)."""
    rows_type, matrix_type = (jax.ShapeDtypeStruct(each.shape, each.dtype) for each in (rows, matrix))
    whole = not automatic_axes()
    return launches(rows_type, matrix_type, out_dtype, precision, whole=whole)


def launches(rows: jax.ShapeDtypeStruct, matrix: jax.ShapeDtypeStruct, out_dtype, precision: PrecisionLike, *,
             whole: bool, laid: bool = False) -> bool:
    """`launched` of a product's operands by their shapes and dtypes, where a launch sees them `whole` (no
    automatic mesh axis splits them): a product formed later in the call (a fused MLP's down product,
    `dew.nn.gated_mlp`), a matrix lying depth-contiguous (`laid`) decided as its launches read it."""
    product = declared(rows.dtype, precision, outputs=(out_dtype,), operands=(rows.dtype, matrix.dtype))
    placement, found = _decided(rows, matrix, jnp.dtype(out_dtype), product, whole, laid)
    generation.reported(found)
    return placement is _Placement.LAUNCH


class _Placement(enum.Enum):
    LAUNCH = enum.auto()
    LOCAL_DOT = enum.auto()
    PARTITIONED = enum.auto()


type _Decision = tuple[_Placement, tuple[generation.Route, ...]]
_DECISIONS: collections.OrderedDict[Hashable, Held[_Decision]] = collections.OrderedDict()


def _decided(rows: jax.ShapeDtypeStruct, matrix: jax.ShapeDtypeStruct, out_dtype: jnp.dtype, product,
             whole: bool, laid: bool) -> _Decision:
    """`launched`'s decision and the routes it found, held as every held kernel decision is
    (`_cache.holding`, `fusion.DECISIONS_HELD` of them, as the algebra's): by the operands' shapes
    and dtypes, the product and whether each is seen whole, in the context a kernel is chosen in
    (`fusion.choice_context`: the target, the kernels a block names or pins, a draw's, the refused launches),
    the facts it read recorded again wherever it is taken (row 12134: a hand-kept subset of that context
    missed a draw's). Traced as a probe, its routes collected apart (`generation.probing`),
    `launched` reporting them at every call."""
    from dew.algebra.fusion import DECISIONS_HELD, choice_context

    def made() -> _Decision:
        with generation.probing() as found:
            placement = _launched_once(rows, matrix, out_dtype, product, whole, laid)
        return placement, tuple(found)

    key = (rows, matrix, out_dtype, product, whole, laid, choice_context())
    return _cache.holding(_DECISIONS, key, made, DECISIONS_HELD)


def _launched_once(rows: jax.ShapeDtypeStruct, matrix: jax.ShapeDtypeStruct, out_dtype, product,
                   whole: bool, laid: bool) -> _Placement:
    """`launched`'s decision, its routes reported: each product of the matrix as its launches read it,
    transposed where it lies depth-contiguous (`laid`, `presented`), the input gradient's the opposite."""
    from dew.nn.kernels import grouped_matmul

    width = matrix.shape[-1]
    abstract = functools.partial(jax.ShapeDtypeStruct, dtype=rows.dtype)
    # Dense as `gemm` runs it: a `[depth, width]` matrix, never a stack of one group (row 9707).
    dense = matrix.ndim == 2
    held = matrix.shape if matrix.ndim == 3 else (1, *matrix.shape)
    matrices = abstract((*held[:-2], held[-1], held[-2]) if laid else held)
    sizes = jax.ShapeDtypeStruct((matrices.shape[0],), jnp.int32)
    calls = (grouped_matmul.gmm_call(rows, matrices, sizes, out_dtype=out_dtype, trans_rhs=laid,
                                     interpret=False, promoted=product.promoted, dense=dense),
             grouped_matmul.gmm_call(abstract((rows.shape[0], width)), matrices, sizes, out_dtype=rows.dtype,
                                     trans_rhs=not laid, interpret=False, promoted=product.promoted,
                                     dense=dense),
             grouped_matmul.tgmm_call(rows, abstract((rows.shape[0], width)), sizes, out_dtype=matrix.dtype,
                                      interpret=False, promoted=product.promoted, dense=dense))
    cases = [grouped_matmul.grouped_case(*call, product=product, whole=whole) for call in calls]
    forward = selection.decided(grouped_matmul.GROUPED, cases[0])
    if forward.kernel != grouped_matmul.XLA.name or any(
            selection.selected(grouped_matmul.GROUPED, case) is not grouped_matmul.XLA for case in cases[1:]):
        return _Placement.LAUNCH
    # No launch takes any of them: the product is XLA's dot, its forward reported here; its gradients are
    # XLA's own where a reverse pass runs (a decode's trace derives no plan for one it never takes).
    generation.published(forward)
    # Replanning a winning local dot at the global row count can select a
    # different product outside the map that gathers its matrix.
    if forward.forced is None and forward.preferred == grouped_matmul.XLA.name and not generation.draws():
        return _Placement.LOCAL_DOT
    return _Placement.PARTITIONED
