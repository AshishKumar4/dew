"""A product's input rows rounded to the narrow format a quantized release declares for them, at scales
formed of the rows as the model runs (`row_format`): an expert's (`dew.nn.backbones.decoder_block.Mixture`'s
`expert_inputs`) or a Linear's (`dew.quantization.InputQuantization`, by `rows_dot_general`). A launch over
the codes themselves scales each block's fp32 sum. A product here, in whatever dtype it multiplies, computes
that exactly where a scale is a whole row's, taken on the row's sums before their one rounding, or a power of
two, whose values bfloat16 holds. A value of a block scaled by any other fp32 number is multiplied as two
parts in that dtype, twice its bits (within 2^-16 of the value in bfloat16), by one product of twice the
rows: a block's sums apart would write an output for each 128 channels."""

from __future__ import annotations

import dataclasses
import functools
import math
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from flax.core import FrozenDict
from flax.typing import Dtype, PrecisionLike
from jax.sharding import PartitionSpec as P

from dew._cache import unintercepted
from dew.mesh import explicit_placement, mesh_axes, spec_axes, spec_partitions
from dew.nn.derivatives import contracted, surrogate
from dew.nn.fake_quant import (
    AMAX_FLOOR,
    FP8_ROWS,
    fp8_row_blocks,
    fp8_row_format,
    fp8_rows,
    fp8_rows_fit_bf16,
)
from dew.nn.kernels import bits
from dew.nn.kernels.product import SCALE_DEPTH, packed_declared
from dew.nn.precision import SumsNarrow, SumsWide, as_summed, asks_bf16, at_least_fp32, float32_dot_general

if TYPE_CHECKING:
    from dew.nn.activations import GatedActivation
    from dew.nn.backbones.layer_names import StoredRow
    from dew.nn.kernels.formats import Fp8Bank
    from dew.nn.kernels.grouped_rows import Gather


def row_format(name: str) -> str:
    """`name`, a format input rows round to: 'nvfp4', each row at a scale of its own
    (`bits.nvfp4_rows_coded`); 'mxfp8', E4M3 at a power of two for each 32 channels, the one at or above
    their largest's 448th, so none saturates (vLLM's Inkling 2 experts, `ops/mxfp8.py` at 627372b04); or one
    of FP8 rows ('fp8_128', `fake_quant.FP8_ROWS`). Any other name is refused."""
    if name in ("nvfp4", "mxfp8") or FP8_ROWS.fullmatch(name):
        return name
    raise ValueError(f"input rows round to 'nvfp4', 'mxfp8' or an FP8 format ('fp8', 'fp8_128', "
                     f"'fp8_128_ue8m0'), not {name!r}")


EXPERT_PROJECTIONS = ("gate_proj", "up_proj", "down_proj")
"""An expert MLP's projections by name, a gated one's three (a `relu2` one has the last two)."""

type ExpertForms = str | Mapping[str, str] | None
"""The formats an expert layer's projections round their input rows to (`expert_forms`), each projection's
held in a FrozenDict, so a module holding them hashes."""


def expert_forms(forms: str | Mapping[str, str | None] | None) -> ExpertForms:
    """An expert layer's input row formats as a mixture holds them (`Mixture.expert_inputs`): one format
    every projection's rows round to, each projection's own by name (`EXPERT_PROJECTIONS`), one it names
    none of or None reading its rows as they are, or None where none round. Each format is one `row_format`
    names; a projection no expert has is refused."""
    if forms is None or isinstance(forms, str):
        return None if forms is None else row_format(forms)
    if unknown := set(forms) - set(EXPERT_PROJECTIONS):
        raise ValueError(f"an expert's projections are {', '.join(EXPERT_PROJECTIONS)}, not "
                         f"{', '.join(sorted(unknown))}")
    named = {name: row_format(form) for name, form in sorted(forms.items()) if form is not None}
    return FrozenDict(named) if named else None


def projection_form(forms: ExpertForms, name: str) -> str | None:
    """The format an expert projection `name`'s input rows round to under its layer's `forms`
    (`expert_forms`), None where they stay as they are."""
    if forms is None or isinstance(forms, str):
        return forms
    return forms.get(name)


def expert_projections(activation: GatedActivation) -> tuple[str, ...]:
    """The projections an expert MLP of `activation` has (`EXPERT_PROJECTIONS`): a `relu2` one's up and down,
    a gated one's three."""
    return EXPERT_PROJECTIONS[1:] if activation == 'relu2' else EXPERT_PROJECTIONS


def projection_forms(forms: ExpertForms, projections: tuple[str, ...]) -> FrozenDict[str, str]:
    """Each of an expert layer's `projections`' formats under its `forms` (`expert_forms`), by name, one whose
    rows stay as they are named none: the one spelling of a layer's rounding whichever `forms` states it in (a
    format for every projection, or each named). A format named for a projection the experts do not have, or
    one no `row_format` names, is refused, as a mixture's are."""
    forms = expert_forms(forms)
    if isinstance(forms, Mapping) and (unknown := set(forms) - set(projections)):
        raise ValueError(f"these experts' projections are {', '.join(projections)}: no "
                         f"{', '.join(sorted(unknown))} rounds its rows")
    named = {name: projection_form(forms, name) for name in projections}
    return FrozenDict({name: form for name, form in named.items() if form is not None})


def layer_forms(forms: ExpertForms, projections: tuple[str, ...]) -> ExpertForms:
    """An expert layer's `forms` as the layer of `projections` runs them: one format where every projection
    rounds to it, however stated (a format, or each projection's named alike), which a launch coding the rows
    once takes (`coded_experts`); each projection's own where they differ or some stay as they are
    (`projection_forms`); None where none round. A format named for a projection it lacks is refused."""
    named = projection_forms(forms, projections)
    alike = set(named.values())
    return alike.pop() if len(named) == len(projections) and len(alike) == 1 else named or None


class CodedRows(NamedTuple):
    """Rows `[..., depth]` rounded to a narrow format, each entry `(values + rest) * scales`: `values`, each
    code times its block's scale; `scales` `[...]`, fp32, each row's own, or None where its blocks' are all it
    has; and `rest`, what `values` in their dtype leaves of the products of the codes and fp32 scales, or None
    where it holds them."""

    values: jax.Array
    scales: jax.Array | None = None
    rest: jax.Array | None = None


def coded_rows(x: jax.Array, form: str, compute: Dtype) -> CodedRows:
    """`x` `[..., depth]` rounded to `form` (`row_format`) from the dtype it comes in, its values in
    `compute`. A derivative passes the rounding straight through: the rows' own, over their scales."""
    return _CODED(x, row_format(form), jnp.dtype(compute))


def formed_in(form: str | None, compute: Dtype) -> Dtype:
    """The dtype an expert layer's hidden rows are formed in before they round to `compute`, which they are
    coded to `form` from: `compute`, as an FP8 release's layer takes them and as rows its down projection
    reads as they are (`form` None) are, or at least fp32, in which vLLM forms Inkling 2's activation and its
    routing weight and rounds the two to bfloat16 once (`models/inkling2/nvidia/ops/activation.py` `_situ` at
    627372b04)."""
    return compute if form is None or form.startswith("fp8") else at_least_fp32(compute)


def _coded(x: jax.Array, form: str, compute: jnp.dtype) -> CodedRows:
    if form == "mxfp8":
        return _fp8(x, fp8_row_format(32, power_of_two=True), compute, floor=_LEAST)
    if form == "nvfp4":
        return _nvfp4(x, compute)
    return _fp8(x, form, compute)


def _nvfp4(x: jax.Array, compute: jnp.dtype) -> CodedRows:
    wide = at_least_fp32(x.dtype)
    codes, blocks, scales = bits.nvfp4_rows_coded(x.astype(wide))
    each = jnp.repeat(blocks.astype(wide), x.shape[-1] // blocks.shape[-1], axis=-1)
    # A row the format scales to zero is one of zeros at a scale of one, whose derivative its product keeps.
    live = scales > 0
    values = jnp.where(live[..., None], bits.decoded(codes, bits.E2M1, wide) * each, 0)
    return CodedRows(values.astype(compute), jnp.where(live, scales, 1))


_LEAST = 448 * 2.0**-120
"""The least a block's largest magnitude counts as where its release states no floor: no real row's, and a
block of zeros divides by a scale."""


def _fp8(x: jax.Array, form: str, compute: jnp.dtype, floor: float = AMAX_FLOOR) -> CodedRows:
    depth = x.shape[-1]
    block, power = fp8_row_blocks(form, depth)
    per_row = block == depth and not power
    over = _depth_split(x)
    if over and depth // _size(x, over) % block:
        return _fp8_shares(x, block, power=power, per_row=per_row, compute=compute, floor=floor, over=over)
    codes, scales = fp8_rows(x, block, power_of_two=power, floor=floor)
    # A row's one scale where its block is the row, no block's read otherwise: an axis splitting the
    # blocks splits their scales, of which no device holds every row's first (row 21853).
    row = scales[..., 0] if per_row else None
    by = jnp.repeat(scales, block, axis=-1)[..., :depth]
    return _fp8_rows(codes, by, row, power=power, compute=compute)


def _fp8_rows(codes: jax.Array, by: jax.Array, row: jax.Array | None, *, power: bool,
              compute: jnp.dtype) -> CodedRows:
    """FP8 rows' codes' values (`fp8_rows`'), each code under its block's scale `by`, as `coded_rows` hands
    them: the codes apart from a row's one scale (`row`) where its block is the row, else the values, and
    where `compute` holds no product of a code and an fp32 scale, the part it rounds off."""
    if row is not None:
        return CodedRows(codes.astype(compute), row)
    wide = codes * by
    if power or wide.dtype == compute:
        return CodedRows(wide.astype(compute))
    # The part rounded off, which excess precision would find nothing of but for the barrier.
    values = jax.lax.optimization_barrier(wide.astype(compute))
    return CodedRows(values, rest=(wide - values.astype(wide.dtype)).astype(compute))


def _depth_split(x: jax.Array) -> tuple[str, ...]:
    """The Explicit axes `x`'s type splits its last dimension over (`dew.mesh.explicit_placement`), none
    where no Explicit axis does."""
    placed = explicit_placement(jax.typeof(x))
    return () if placed is None else mesh_axes(spec_partitions(placed.spec, x.ndim)[-1])


def _size(x: jax.Array, axes: tuple[str, ...]) -> int:
    """The devices the `axes` of `x`'s placement hold (`_depth_split`'s)."""
    return math.prod(jax.typeof(x).sharding.mesh.shape[axis] for axis in axes)


def _fp8_shares(x: jax.Array, block: int, *, power: bool, per_row: bool, compute: jnp.dtype, floor: float,
                over: tuple[str, ...]) -> CodedRows:
    """`_fp8` of rows whose depth an Explicit placement splits over `over` inside their blocks, as the whole
    rows round: each device rounds its share laid where it lies in the blocks it meets, zeros beside it, a
    block its shares cut at the largest magnitude over every device holding part of it (`agreed_blocks`,
    one value a row a cut block exchanged, as `fp8_share`'s), every other block at its own, and keeps its
    share."""
    from dew.nn.sharding import manual_map, sums_taken

    x = sums_taken(x)
    depth, lead, size = x.shape[-1], x.ndim - 1, _size(x, over)
    share, blocks = depth // size, -(-depth // block)
    spans, cut = min(-(-(share + block - 1) // block), blocks), cut_blocks(share, size, block)

    def local(x: jax.Array) -> tuple[jax.Array, jax.Array | None, jax.Array | None]:
        start = jax.lax.axis_index(over) * share
        first, offset = start // block, start % block
        laid = laid_in(x, spans * block, offset)

        def agreed(peaks: jax.Array) -> jax.Array:
            return agreed_blocks(peaks[..., 0], first, cut, blocks, over)[..., None]

        codes, scales = fp8_rows(laid, block, power_of_two=power, floor=floor, agreed=agreed)

        def held(values: jax.Array) -> jax.Array:
            return jax.lax.dynamic_slice_in_dim(values, offset, share, axis=-1)

        values, row, rest = _fp8_rows(held(codes), held(jnp.repeat(scales, block, axis=-1)),
                                      scales[..., 0] if per_row else None, power=power, compute=compute)
        return values, row, rest

    split, whole = P(*(None,) * lead, over), P(*(None,) * lead)
    parted = not per_row and not power and at_least_fp32(x.dtype) != compute  # a rest beside the values
    return CodedRows(*manual_map(local, split, (split, whole if per_row else None, split if parted else None),
                                 over=over)(x))


def laid_in(plane: jax.Array, width: int, offset: jax.Array) -> jax.Array:
    """`plane` `[..., share]` laid at `offset` along its last axis in `width` zeros, the zeros placed as
    `plane` lies over its other axes (`sharding.placed_zeros`, of its type's Explicit placement): a device's
    share of a split depth laid where it lies in the blocks or steps it spans, inside a map holding that
    split alone, the rows still split over any axis it leaves Explicit (row 21854)."""
    from dew.nn.sharding import placed_zeros

    placed = explicit_placement(jax.typeof(plane))
    zeros = placed_zeros((*plane.shape[:-1], width), plane.dtype, placed, plane)
    return jax.lax.dynamic_update_slice_in_dim(zeros, plane, offset, axis=-1)


def cut_blocks(share: int, size: int, block: int) -> np.ndarray:
    """The blocks of `block` inputs a boundary between `size` devices' shares of `share` inputs each cuts."""
    return np.unique(np.asarray([at // block for at in range(share, share * size, share) if at % block],
                                np.int64))


def agreed_blocks(own: jax.Array, first: jax.Array, cut: np.ndarray, blocks: int,
                  axes: tuple[str, ...]) -> jax.Array:
    """A device's largest magnitudes `own` `[..., held]` of the `held` blocks from its `first` (of `blocks`),
    as every device splitting the inputs over `axes` agrees them: each block a boundary between their
    shares cuts (`cut`, `cut_blocks`) its largest over every device holding part of it, one value a row a
    cut block each exchanges; every other block its own."""
    held = own.shape[-1]
    at = cut - first
    mine = jnp.where((at >= 0) & (at < held), own[..., jnp.clip(at, 0, held - 1)], 0)
    shared = jax.lax.pmax(mine, axes)
    # Each held block's place among the cut ones, none for a device's own.
    places = np.full(blocks + held, -1)
    places[cut] = np.arange(len(cut))
    place = jnp.asarray(places)[first + jnp.arange(held)]
    return jnp.where(place >= 0, shared[..., jnp.maximum(place, 0)], own)


def _straight(form: str, compute: jnp.dtype, primals: tuple, tangents: tuple, value: CodedRows) -> CodedRows:
    del form, primals
    (moved,) = tangents
    rest = None if value.rest is None else jnp.zeros_like(value.rest)
    if value.scales is None:
        return CodedRows(moved.astype(compute), None, rest)
    over = moved.astype(value.scales.dtype) / value.scales[..., None]
    return CodedRows(over.astype(compute), jnp.zeros_like(value.scales), rest)


_CODED = contracted("test_a_rounded_row_passes_its_derivatives_through")(
    surrogate(_coded, _straight, nondiff_argnums=(1, 2)))


class Sums(NamedTuple):
    """A Linear's product as rows rounded to a format take it (`sums_of`): the product `summed` in at least
    fp32, the dtype it multiplies its operands in, the one its sums round to once scaled, what the layer's own
    policy makes of them then (`SumsNarrow.narrowed`), and the precision its products are declared at, a
    launch over the layer's codes computing it or refusing it (`product.packed_declared`)."""

    summed: Callable[..., jax.Array]
    multiplied: jnp.dtype
    rounded_to: jnp.dtype
    settled: Callable[[jax.Array], jax.Array] = as_summed
    precision: PrecisionLike = None


def sums_of(product: Callable[..., jax.Array] | None, form: str, dtype: jnp.dtype,
            precision: PrecisionLike = None) -> Sums:
    """The `Sums` of a Linear's `product` (its `dot_general`, None for the layer's plain one) of operands in
    `dtype`, its rows rounded to `form`: rounded to `dtype`, or left as they are of a product that states them
    unrounded (`SumsWide`: a head's, an fp32 result's), at its own precision, which its policy declares in
    place of the layer's `precision` (row 21634). Any other callable's arithmetic is its own, which no sums
    here stand in for, and is refused."""
    wide, narrow = at_least_fp32(dtype), jnp.dtype(jnp.bfloat16)
    if isinstance(product, SumsWide):
        fits = form.startswith("fp8") and fp8_rows_fit_bf16(form)
        summed, settled = (product.narrowed() if fits and isinstance(product, SumsNarrow)
                           else (product.unrounded(), as_summed))
        return Sums(summed, narrow if asks_bf16(product.asked) else dtype, wide, settled, product.asked)
    if product not in (None, jax.lax.dot_general, float32_dot_general):
        raise ValueError(f"a source rounds a Linear's input rows to {form!r}, and the layer's dot_general, "
                         f"{product}, states no sums of its own to scale (dew.nn.precision.SumsWide)")
    summed = functools.partial(float32_dot_general, preferred_element_type=wide)
    if asks_bf16(precision):
        algorithm = jax.lax.DotAlgorithmPreset.BF16_BF16_F32
        return Sums(functools.partial(summed, precision=algorithm), narrow, dtype, precision=precision)
    return Sums(functools.partial(summed, precision=precision), dtype, dtype, precision=precision)


def rows_dot_general(form: str, product: Callable[..., jax.Array] | None, lhs: jax.Array, rhs: jax.Array,
                     dimension_numbers, precision: PrecisionLike = None) -> jax.Array:
    """A Linear's `product` (`lhs` contracted along its last axis alone) of its input rows `lhs` rounded to
    `form`: its sums (`sums_of`) of values the dtype it multiplies in holds, each row's times its own scale or
    its values' two parts' added, then rounded once."""
    summed, multiplied, rounded_to, settled, _ = sums_of(product, form, lhs.dtype, precision)
    (contracted, against), (batch, matched) = dimension_numbers
    coded = coded_rows(lhs, form, multiplied)
    if coded.rest is None:
        sums = summed(coded.values, rhs, dimension_numbers)
    else:
        # Both parts by one read of `rhs`, as rows of one product.
        past, beside = (tuple(axis + 1 for axis in axes) for axes in (contracted, batch))
        parts = jnp.moveaxis(summed(jnp.stack([coded.values, coded.rest]), rhs,
                                    ((past, against), (beside, matched))), len(batch), 0)
        sums = parts[0] + parts[1]
    if coded.scales is not None:
        kept = [axis for axis in range(coded.scales.ndim) if axis not in batch]
        by = jnp.transpose(coded.scales, (*batch, *kept))
        sums = sums * by.reshape(by.shape + (1,) * (sums.ndim - by.ndim))
    return settled(sums.astype(rounded_to))


class Fp8Rows(NamedTuple):
    """Rows as a launch over FP8 codes reads them: `codes` `[rows, K]` float8_e4m3fn, zeros past the rows'
    depth to `K`, whole steps of 128, and `scales` `[K / 128, rows]`, fp32."""

    codes: jax.Array
    scales: jax.Array


def codes_take(form: str, depth: int) -> bool:
    """Whether rows `depth` deep rounded to `form` multiply an FP8 release's codes as their own
    (`fp8_bank_product`): FP8 rows (`fake_quant.FP8_ROWS`) each 128-deep step's sum under one scale of the
    row's, their blocks whole steps ('fp8', 'fp8_128', 'fp8_256'). Blocks of another depth ('fp8_64',
    'fp8_192') scale parts of a step apart, which no step's sum takes, and rows of another format ('mxfp8',
    'nvfp4') are no FP8 release's: such rows multiply the release's values as a layer whose product states
    sums of its own multiplies them (`dense.Dense`, `coded_experts._coded_projection`)."""
    if not FP8_ROWS.fullmatch(form):
        return False
    block, _ = fp8_row_blocks(form, -(-depth // SCALE_DEPTH) * SCALE_DEPTH)
    return block % SCALE_DEPTH == 0


def fp8_row_codes(x: jax.Array, form: str, *, agreed: Callable | None = None) -> Fp8Rows:
    """`x` `[rows, depth]` rounded to `form`, a format of FP8 rows (`fake_quant.FP8_ROWS`), as its codes and
    each 128-deep step's scale, its block's: of the magnitudes `agreed` makes of the steps' own where given
    (`fake_quant.fp8_scaled_blocks`)."""
    depth = x.shape[-1]
    steps = -(-depth // SCALE_DEPTH)
    block, power = fp8_row_blocks(form, steps * SCALE_DEPTH)
    block = block if agreed is None else SCALE_DEPTH
    codes, scales = fp8_rows(_to_steps(x), block, power_of_two=power, agreed=agreed)
    each = jnp.repeat(scales, block // SCALE_DEPTH, axis=-1)[:, :steps]
    return Fp8Rows(codes.astype(jnp.float8_e4m3fn), each.astype(jnp.float32).T)


def _to_steps(x: jax.Array) -> jax.Array:
    """`x` with zeros past its last axis to whole steps of 128."""
    short = -x.shape[-1] % SCALE_DEPTH
    return jnp.pad(x, [(0, 0)] * (x.ndim - 1) + [(0, short)]) if short else x


def fp8_bank_product(x: jax.Array, rows: Fp8Rows, bank: Fp8Bank, group_sizes: jax.Array, *,
                     table: jax.Array | Gather | None = None, first: jax.Array | None = None,
                     out_dtype: Dtype | None = None, precision: PrecisionLike = None) -> jax.Array:
    """Each group's rows of `x` `[tokens, depth]`, rounded to `rows` (`fp8_row_codes`), those `table` names
    where given, times its matrix of `bank` `[bank, depth, width]` from the matrix `first` on: codes by codes,
    each 128-deep step's fp32 sum times its row's and its column's scale, rounded once to `out_dtype`, `x`'s
    where none is given (`gemm.blockwise_fp8_product`), as vLLM multiplies an FP8 release. Its derivative
    passes the rows' rounding straight through, `x`'s own product in `x`'s dtype, and the bank, a checkpoint's
    codes, has none. Each is its own to run, whatever a quantization provider over other layers takes of the
    call (`unintercepted`); a rule over the bank's own layer its caller refuses (`dense.refuse_rule`). A
    `precision` declaring another arithmetic (a dot algorithm stated, `product.packed_declared`) its selector
    resolves (`gemm.BLOCKWISE_FP8`), forward and back."""
    held = bank.admitted()
    # A bank read on the host holds NumPy arrays, which a loop over its steps cannot index.
    planes = jnp.asarray(held.codes), jnp.asarray(held.scales)
    return _FP8_BANK_PRODUCT(x, rows, planes, group_sizes, table, first, jnp.dtype(out_dtype or x.dtype),
                             precision)


def fp8_share(x: jax.Array, form: str, compute: Dtype, bank: Fp8Bank, axes: tuple[str, ...]
              ) -> tuple[jax.Array, Fp8Rows, Fp8Bank]:
    """The rows, their codes in `form` and the bank as `fp8_bank_product` takes them on a device whose map
    splits the inputs over `axes`: `x` `[rows, share]` and `bank` its share of the codes, under its share of
    the scales or, of a split that cuts a 128-deep step (`Shares.cut`), all of them. Such a share is laid
    where it lies in the whole steps it spans, zeros beside it, which add nothing to the device's sums. A
    block of the rows several devices hold takes its scale from its largest magnitude over all of them, the
    one value a row each exchanges of it; every other block's stays its device's own. A bank its placement
    laid for these shares (`Fp8Bank.laid`) is each device's share as it lies, laid once where each call laid
    its codes and their steps' scales anew (row 21502); the map's boundary hands it whole where it was laid
    for others (`expert_shares.laid_depth`, row 21772)."""
    from dew.nn.kernels.formats import fp8_share_steps

    share, size = x.shape[-1], math.prod(jax.sharding.get_abstract_mesh().shape[axis] for axis in axes)
    block, _ = fp8_row_blocks(form, -(-share * size // SCALE_DEPTH) * SCALE_DEPTH)
    if size == 1 or share % block == 0:
        # A bank laid for shares read whole here is its product's to read whole (`Fp8Bank.admitted`).
        return x, fp8_row_codes(x.astype(compute), form), bank
    if bank.laid is not None and bank.laid != (size, share * size):
        raise ValueError(f"an FP8 release's matrix laid for {bank.laid[0]} shares of its {bank.laid[1]} "
                         f"inputs is read in {size} of {share}")
    start = jax.lax.axis_index(axes) * share
    first, steps = start // SCALE_DEPTH, fp8_share_steps(share)
    if share % SCALE_DEPTH:
        x = share_laid(x, axes)
        bank = (dataclasses.replace(bank, laid=None) if bank.laid is not None else dataclasses.replace(
            bank, codes=share_laid(jnp.asarray(bank.codes), axes),
            scales=_steps_from(jnp.asarray(bank.scales), first, steps, axis=-2)))

    # The blocks a boundary between two shares cuts, and each step's block, counted from the device's first.
    cut = cut_blocks(share, size, block)
    spanned, blocks = block // SCALE_DEPTH, -(-share * size // block)
    of = (first + jnp.arange(steps)) // spanned - first // spanned
    held = min((steps + spanned - 2) // spanned + 1, blocks)

    def agreed(peaks: jax.Array) -> jax.Array:
        own = peaks[..., 0] if spanned > 1 else peaks[..., :held, 0]
        if spanned > 1:
            own = jnp.stack([jnp.max(jnp.where(of == at, own, 0), axis=-1) for at in range(held)], axis=-1)
        own = agreed_blocks(own, first // spanned, cut, blocks, axes)
        return own[..., jnp.minimum(of, held - 1)][..., None]

    return x, fp8_row_codes(jax.lax.stop_gradient(x).astype(compute), form, agreed=agreed), bank


def share_laid(plane: jax.Array, axes: tuple[str, ...]) -> jax.Array:
    """`plane` `[..., share]`, this device's share of an FP8 bank's depth a map splits evenly over `axes` (its
    rows, or its codes), laid where the share lies in the 128-deep steps it spans (`fp8_share_steps`), zeros
    beside it: as a bank laid for these shares lays it (`Fp8Bank.laid`), each device its own."""
    from dew.nn.kernels.formats import fp8_share_steps

    share = plane.shape[-1]
    start = jax.lax.axis_index(axes) * share
    return laid_in(plane, fp8_share_steps(share) * SCALE_DEPTH, start % SCALE_DEPTH)


def laid_fp8_shares(variables):
    """`variables` with each FP8 release's matrix laid once (`Fp8Bank.laid_where`) for the devices a served
    run splits its depth over, where each one's share cuts a 128-deep step (`Fp8Bank.lays`): those its
    placement splits its codes' depth over as a run kept whole reads them (`mesh.splitting_axes`, never the
    sequence axis, over which a server splits nothing, `sharding.whole`; row 21772), each product of a share
    otherwise laying its codes and their steps' scales anew (`fp8_share`, row 21502). Its codes stay where
    they lie and its scales split along their steps over those devices alone; one laid for as many already
    is kept as it lies, one laid for another count laid again. The one layout of each device copy a served
    bank is read from (a task's, `tasks._Held`; a source load's, `loading`; a prefill mesh's,
    `serving_apart`); a bank whole that none splits inside a step, and every other leaf, as it is."""
    def laid(bank):
        placed = getattr(bank.codes, "sharding", None) if _fp8_bank(bank) else None
        if not isinstance(placed, jax.sharding.NamedSharding):
            return bank
        spec = spec_partitions(placed.spec, bank.codes.ndim)
        depth, shares = _depth_shares(spec, placed.mesh)
        if bank.laid is not None and bank.laid[0] != shares:
            # Laid for another placement's devices: whole, placed as its codes' spec states, laid for these.
            bank = bank.whole()
        if not bank.lays(shares):
            return bank
        scales = jax.sharding.NamedSharding(placed.mesh, jax.sharding.PartitionSpec(
            *spec[:-2], depth[0] if len(depth) == 1 else depth, spec[-2]), memory_kind=placed.memory_kind)
        return bank.laid_where(shares, (placed, scales))

    return jax.tree.map(laid, variables, is_leaf=_fp8_bank)


def _depth_shares(spec, mesh) -> tuple[tuple[str, ...], int]:
    """The axes of `mesh` a bank's codes placed by `spec` (its partitions, one a dimension) split its depth
    over as a run kept whole reads them (`mesh.splitting_axes`), and the devices they make."""
    from dew.mesh import splitting_axes

    depth = splitting_axes(spec[-1], mesh, whole=True)
    return depth, math.prod(mesh.shape[axis] for axis in depth)


def fp8_moved_to(variables, mesh: jax.sharding.Mesh):
    """`variables` as they move to `mesh` keeping each leaf's spec (a server's copy on its prefill mesh,
    `serving_apart`): an FP8 release's matrix laid for as many devices as that spec splits its depth over
    there moved as it lies, and one laid for another count whole first (`Fp8Bank.whole`), which
    `laid_fp8_shares` lays for them once moved (row 21821: its planes laid for two devices moved onto eight
    by their spec, four rows of scales over eight, which no placement takes); every other leaf as it is."""
    def movable(bank):
        placed = getattr(bank.codes, "sharding", None) if _fp8_bank(bank) else None
        if not isinstance(placed, jax.sharding.NamedSharding) or bank.laid is None:
            return bank
        _, shares = _depth_shares(spec_partitions(placed.spec, bank.codes.ndim), mesh)
        return bank if shares == bank.laid[0] else bank.whole()

    return jax.tree.map(movable, variables, is_leaf=_fp8_bank)


def whole_fp8_shares(variables, *, shapes: bool = False):
    """`variables` with each FP8 release's matrix laid for its devices (`laid_fp8_shares`) as it lies whole:
    its arrays unlaid (`Fp8Bank.unlaid`), or where `shapes`, its planes' shapes alone, never traced or moved
    (`Fp8Bank.whole_shapes`); every other leaf as it is."""
    def as_whole(bank):
        if not _fp8_bank(bank):
            return bank
        return bank.whole_shapes() if shapes else bank.unlaid()

    return jax.tree.map(as_whole, variables, is_leaf=_fp8_bank)


def fp8_reloaded(incoming, served,
                 held: Callable[[jax.Array | np.ndarray | StoredRow], jax.Array | np.ndarray]) -> tuple:
    """A reload's weights `incoming` and the leaves they are placed onto, of `served` (the weights they
    replace, `engine.reloaded`): an FP8 release's bank laid alike on both sides (`Fp8Bank.laid`) placed plane
    for plane as it lies, however its planes are held (a row of a run's bank read only as it is read,
    `layer_names.StoredRow`; row 21773), and any other as it lies whole, `incoming`'s unlaid where it is
    laid, its planes read first, and `served`'s as its shapes (`Fp8Bank.whole_shapes`), which
    `fp8_laid_like` lays as the served one lies once placed (row 21771); every other leaf as it is. An
    incoming bank's planes are `held` (each where the reload's participants read it, a run's row cut out of
    its bank there, `engine`) before any is unlaid, so no program over a snapshot's devices runs past them
    (rows 21824, 21847: a run's row was read whole off its bank); a run's rows still to stack
    (`layer_names.Stacked`) are unlaid a row at a time, stacked as they are placed (row 21820: the stack's
    planes were unlaid whole, which reads no plane's dtype)."""
    from dew.nn.backbones.layer_names import Stacked

    news, tree = jax.tree.flatten(incoming, is_leaf=_fp8_bank)
    olds, served_tree = jax.tree.flatten(served, is_leaf=_fp8_bank)

    def whole(bank):
        codes, scales = bank.codes, bank.scales
        if isinstance(codes, Stacked) and isinstance(scales, Stacked):
            rows = [whole(dataclasses.replace(bank, codes=each, scales=scale))
                    for each, scale in zip(codes.rows, scales.rows, strict=True)]
            return dataclasses.replace(bank, codes=Stacked(tuple(row.codes for row in rows), codes.leading),
                                       scales=Stacked(tuple(row.scales for row in rows), scales.leading),
                                       laid=None)
        # A run's rows still to stack hold both planes so.
        assert not isinstance(codes, Stacked) and not isinstance(scales, Stacked)
        return dataclasses.replace(bank, codes=held(codes), scales=held(scales)).unlaid()

    def paired(new, old) -> tuple:
        if not _fp8_bank(old) or (_fp8_bank(new) and new.laid == old.laid):
            return new, old
        return (whole(new) if _fp8_bank(new) else new), old.whole_shapes()

    pairs = [paired(new, old) for new, old in zip(news, olds, strict=True)]
    return tree.unflatten([new for new, _ in pairs]), served_tree.unflatten([old for _, old in pairs])


def fp8_laid_like(variables, like):
    """`variables` with each FP8 release's matrix lying whole that `like` holds laid (the weights a reload
    replaces, as they serve) laid as that one lies and placed where its planes lie (`Fp8Bank.laid_where`), so
    every program compiled over those reads them (row 21771); every other leaf as it is."""
    banks, tree = jax.tree.flatten(variables, is_leaf=_fp8_bank)
    return tree.unflatten([
        bank.laid_where(old.laid[0], old.placements())
        if _fp8_bank(bank) and _fp8_bank(old) and bank.laid is None and old.laid is not None else bank
        for bank, old in zip(banks, jax.tree.leaves(like, is_leaf=_fp8_bank), strict=True)])


def _fp8_bank(leaf) -> bool:
    """Whether `leaf` is an FP8 release's bank (`formats.Fp8Bank`): a tree map's node (`is_leaf`)."""
    from dew.nn.kernels.formats import Fp8Bank

    return isinstance(leaf, Fp8Bank)


def _steps_from(plane: jax.Array, first: jax.Array, steps: int, *, axis: int) -> jax.Array:
    """`steps` of `plane`'s along `axis` from the step `first` on, zeros past its last."""
    past = [(0, 0)] * plane.ndim
    past[axis] = (0, steps)
    return jax.lax.dynamic_slice_in_dim(jnp.pad(plane, past), first, steps, axis=axis)


def fp8_linear_product(x: jax.Array, form: str, matrix: Fp8Bank, axes: tuple[str | None, ...] | None, *,
                       out_dtype: Dtype, precision: PrecisionLike = None) -> jax.Array:
    """`x` `[..., depth]`, rounded to `form`'s rows, times the one `matrix` of an FP8 release's Linear, its
    logical `axes` `[depth, width]` where it declares them (`fp8_bank_product`), in `out_dtype`. Under a mesh
    each device multiplies the rows it holds by its share of the matrix, their fp32 sums added over a split
    depth before their one rounding, as the parts of the rows' gradient are over a split width. An axis that
    splits the depth and the rows both hands each device every row's share of the depth and scatters their
    sums back to the rows it held. A split may cut a block (`fp8_share`). Its products are those the layer's
    `precision` declares (`fp8_bank_product`), a declaration whose sums no parts of a split depth add up to
    taking the depth whole on every device (`expert_shares.bank_shares`, row 21624)."""
    from dew.nn.expert_shares import block_shares, laid_depth, summed_shares
    from dew.nn.precision import widened
    from dew.nn.sharding import constrained, held_manual, manual_map, placed_for_map, rows_on_mesh

    compute = x.dtype
    bank = jax.tree.map(lambda plane: jnp.asarray(plane)[None], matrix)

    def product(x: jax.Array, bank: Fp8Bank, over: tuple[str, ...], out_dtype: Dtype) -> jax.Array:
        rows, codes, bank = fp8_share(x.reshape(-1, x.shape[-1]), form, compute, bank, over)
        out = fp8_bank_product(rows, codes, bank, jnp.full((1,), len(rows), jnp.int32), out_dtype=out_dtype,
                               precision=precision)
        return out.reshape(*x.shape[:-1], out.shape[-1])

    shares = block_shares(bank, (None, *(axes or (None, None))), SCALE_DEPTH, precision=precision)
    if shares is None:
        return product(x, bank, (), out_dtype)
    depth, width = shares.depth, shares.width
    # A bank its placement laid for another count of shares, whole (`expert_shares.laid_depth`).
    _, (bank,), _ = laid_depth(x, (bank,), shares)
    held = [mesh_axes(part) for part in spec_partitions(rows_on_mesh(x), x.ndim - 1)]
    # Each dimension's axes that split nothing of the matrix, and those its partial sums scatter over.
    apart = [tuple(axis for axis in over if axis not in depth + width) for over in held]
    scattered = [tuple(axis for axis in over if axis in depth) for over in held]

    def shared(x: jax.Array, bank: Fp8Bank) -> jax.Array:
        if not depth:
            return product(x, bank, (), out_dtype)
        sums = product(x, bank, depth, at_least_fp32(compute))
        for dimension, over in enumerate(scattered):
            if over:
                sums = jax.lax.psum_scatter(sums, over, scatter_dimension=dimension, tiled=True)
        left = tuple(axis for axis in depth if not any(axis in over for over in scattered))
        return summed_shares(sums, left, out_dtype).astype(out_dtype)

    entered = P(*(kept or None for kept in apart), depth or None)
    landed = P(*(kept + over or None for kept, over in zip(apart, scattered, strict=True)), width or None)
    # Placed in their own dtype, and widened where they lie: a split width leaves parts of their gradient,
    # which the map adds in fp32.
    x, = placed_for_map((entered,), (constrained(x, entered),), held_manual(spec_axes(entered)))
    return manual_map(shared, (entered, shares.placed(bank)), landed)(widened(x) if width else x, bank)


def _fp8_bank_value(x: jax.Array, rows: Fp8Rows, planes: tuple[jax.Array, jax.Array], group_sizes: jax.Array,
                    table: jax.Array | Gather | None, first: jax.Array | None, out_dtype: jnp.dtype,
                    precision: PrecisionLike) -> jax.Array:
    from dew.nn.kernels import gemm
    from dew.nn.kernels.grouped_rows import gather_rows
    from dew.nn.sharding import launched_whole

    del x
    codes, scales = planes
    row_table = None if table is None else gather_rows(table)
    return unintercepted(gemm.blockwise_fp8_product)(
        rows.codes, _to_steps(codes), group_sizes, rows.scales, scales, out_dtype=out_dtype,
        gather=row_table, first=first, whole=launched_whole(rows, planes, group_sizes, row_table),
        precision=precision)


def _fp8_bank_tangent(out_dtype: jnp.dtype, precision: PrecisionLike, primals: tuple, tangents: tuple,
                      value: jax.Array) -> jax.Array:
    from dew.nn.kernels._gemm.declared import held_values
    from dew.nn.kernels.formats import Fp8Bank
    from dew.nn.kernels.grouped_rows import gather_rows
    from dew.nn.kernels.xla_products import xla_ragged_dot

    x, _, planes, group_sizes, table, first = primals
    wide = at_least_fp32(x.dtype)

    def matrices(planes: tuple[jax.Array, jax.Array]) -> jax.Array:
        # The bank's matrices from `first` on, frozen, decoded in the product and again in its derivative
        # (`held_values`): what a derivative holds is the codes (rows 14220, 21626).
        codes, scales = (jax.lax.stop_gradient(plane if first is None else jax.lax.dynamic_slice_in_dim(
            plane, first, group_sizes.shape[0])) for plane in planes)
        return Fp8Bank(codes, scales).decoded(wide)

    # Widened before they are read, so a token's routes add their cotangents wide and round once; under the
    # product's declaration where it states another arithmetic than the codes' (`product.packed_declared`).
    declared = packed_declared(precision, out_dtype) is not None

    def product(moved: jax.Array, matrices: jax.Array) -> jax.Array:
        rows = moved if table is None else moved[gather_rows(table)]
        return unintercepted(xla_ragged_dot)(rows, matrices, group_sizes,
                                             precision=precision if declared else None,
                                             preferred_element_type=wide)

    # Its decode made for this product once the primal rows are (`held_values`' anchor), the tangent rows
    # linear.
    return held_values(product, tangents[0].astype(wide), planes, matrices, x).astype(value.dtype)


_FP8_BANK_PRODUCT = contracted("test_an_fp8_banks_product_holds_every_order")(
    surrogate(_fp8_bank_value, _fp8_bank_tangent, nondiff_argnums=(6, 7)))


class RoundedRows:
    """Rows `x` `[tokens, depth]` rounded to `form`, in the form each product of them reads, each made once:
    their `values` in `compute` (`coded_rows`), or their `codes` where a bank holds an FP8 release's own
    (`fp8_row_codes`), of the values in `compute` where `x`, whose dtype its gradient takes, is wider."""

    def __init__(self, x: jax.Array, form: str, compute: Dtype):
        self.x, self.form, self.compute = x, form, compute

    @functools.cached_property
    def values(self) -> CodedRows:
        return coded_rows(self.x, self.form, self.compute)

    @functools.cached_property
    def codes(self) -> Fp8Rows:
        return fp8_row_codes(self.x.astype(self.compute), self.form)


def by_row(sums: jax.Array, scales: jax.Array) -> jax.Array:
    """A product's fp32 `sums`, each row times its input row's scale (`CodedRows.scales`)."""
    return sums * scales[:, None]
