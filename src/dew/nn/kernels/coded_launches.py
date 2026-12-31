"""An expert layer's products over its input rows' own codes: a release that rounds its experts' inputs
(`dew.nn.coded_rows`) to the format it stores their banks in computes on a GPU whose tensor cores multiply the
two, each row coded once and each bank read where it lies. The gate and up banks are two halves of one grouped
product, and the hidden activation is formed and coded in one launch for the down product. A row's own scale
and a bank's factor are taken on each product's fp32 sums, before their one rounding."""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp

from dew._rime import composites, hooks, rows_dispatch
from dew._rime.hooks import Program
from dew.nn.derivatives import Realization, Statement, bind
from dew.nn.kernels import formats, generation, grouped_matmul, product, selection
from dew.nn.kernels._gemm.hooks import Hooks
from dew.nn.kernels.gemm import packed_declared
from dew.nn.kernels.grouped_rows import as_groups, group_offsets
from dew.nn.sharding import launched_whole

type Bank = formats.NvFp4 | formats.MxFp8Bank
type Rows = tuple[jax.Array, jax.Array, jax.Array | None]
"""Coded rows as a launch reads them: their codes (two a byte in NVFP4), their blocks' scales, and NVFP4's
rows' own fp32 scales."""


class Routes(NamedTuple):
    """The rows a layer's experts read of its tokens (`expert_routes.Gathered`): each row's token, and
    `by_token`, each token's rows where the dispatch states them, which the layer's reverse alone reads."""

    rows: jax.Array
    by_token: jax.Array | None


STORED = {'nvfp4': formats.NvFp4, 'mxfp8': formats.MxFp8Bank}
"""The packed bank a format's rows multiply as codes."""


@dataclasses.dataclass(frozen=True)
class Layer:
    """What an expert layer's launches are told of it: the `form` of its rows and banks, and the element
    program its `hidden` rows are formed by before they are coded (`_hidden_program`)."""

    form: str
    hidden: Program


WEIGHED = (('rows',),)
"""The axes of a hidden row's one side, its routing weight."""


@dataclasses.dataclass(frozen=True)
class _Weighed:
    """A gated `activation`'s hidden rows times their routing weights."""

    activation: Callable

    def __call__(self, gate: jax.Array, up: jax.Array, weight: jax.Array) -> jax.Array:
        return self.activation(gate, up) * weight[:, None]


def _hidden_program(activation: Callable, weights: jax.Array | None, shape: tuple[int, int]) -> Program | str:
    """The element program of `shape`'s hidden rows, formed in fp32 and rounded once to bfloat16, which their
    codes are formed from (`coded_rows.formed_in`): the gated `activation` of a joined product's halves,
    times its row's routing weight where `weights` are given; or why Rime's programs state none."""
    sides, stored = () if weights is None else (weights,), jnp.dtype(jnp.bfloat16)
    try:
        made = grouped_matmul.epilogue_program(
            Hooks(epilogue=_Weighed(activation) if sides else activation, epilogue_axes=WEIGHED[:len(sides)],
                  out_dtypes=(stored.name,)), sides, stored, shape, lanes=2)
    except hooks.Untranslatable as untranslatable:
        return f"no element program forms the hidden rows: {untranslatable}"
    assert made is not None, "an epilogue has a program"
    return made


def _coded(x: jax.Array, form: str, *sides: jax.Array, **options) -> Rows:
    """`x`'s rows coded to `form`, an element program of its column halves and `sides` formed first where
    `options` state one."""
    if form == 'nvfp4':
        codes, scales, by = composites.block_quantize(x, *sides, format=form, per_row_46_mae=True, **options)
        return codes, scales, by
    codes, scales = composites.block_quantize(x, *sides, format=form, ceil_pow2_scale=True, **options)
    return codes, jax.lax.bitcast_convert_type(scales, jnp.float8_e8m0fnu), None


def _held(rows: Rows, bank: Bank) -> Rows:
    """`rows` as deep as `bank` holds its matrices: past their own depth, zero codes under zero scales
    (`formats.NvFp4`'s whole stages)."""
    codes, scales, by = rows
    if isinstance(bank, formats.MxFp8Bank):
        return rows
    past = bank.words.shape[-1] * bank.words.dtype.itemsize - codes.shape[-1]
    if not past:
        return rows
    blocks = bank.scales.shape[-1] - scales.shape[-1]
    return jnp.pad(codes, ((0, 0), (0, past))), jnp.pad(scales, ((0, 0), (0, blocks))), by


def _codes(bank: Bank) -> jax.Array:
    """`bank`'s codes `[matrices, width, ...]` as the launch reads them, a stack's layers one axis of them."""
    if isinstance(bank, formats.MxFp8Bank):
        return as_groups(jnp.asarray(bank.codes))
    words = as_groups(jnp.asarray(bank.words))
    packed = jax.lax.bitcast_convert_type(words, jnp.uint8)
    return packed.reshape(*words.shape[:-1], words.shape[-1] * words.dtype.itemsize)


def _factors(banks: tuple[Bank, ...], first: jax.Array | None, groups: int) -> list[jax.Array]:
    """Each NVFP4 bank's factor of the matrix each group reads, a stack's from its `first` on."""
    held = [jnp.asarray(bank.scale).reshape(-1) for bank in banks if isinstance(bank, formats.NvFp4)]
    return held if first is None else [jax.lax.dynamic_slice_in_dim(each, first, groups) for each in held]


def _scaled(sums: jax.Array, row: jax.Array, factor: jax.Array) -> jax.Array:
    """A product's sums `[rows, columns]` times their row's scale and their group's factor, one a row each."""
    return sums * (row * factor)[:, None]


def _halves_scaled(sums: jax.Array, row: jax.Array, first: jax.Array, second: jax.Array,
                   later: jax.Array) -> jax.Array:
    """`_scaled` of two banks' sums side by side, each half's its own bank's factor (`later`, one over the
    second's columns)."""
    return sums * jnp.where(later > 0, row[:, None] * second[:, None], row[:, None] * first[:, None])


def _product(rows: Rows, banks: tuple[Bank, ...], sizes: jax.Array, first: jax.Array | None,
             table: jax.Array | None, stored: str = 'bfloat16') -> jax.Array:
    """Each group's `rows` (`table`'s of them where given) times its matrix of each of `banks`, side by side
    `[rows, banks * width]`, `stored` in bfloat16 or, a sum another adds to, float32."""
    codes, scales, by = _held(rows, banks[0])
    count = codes.shape[0] if table is None else table.shape[0]
    width = banks[0].shape[-1]
    sides, axes, epilogue = [], (), None
    if by is not None:
        sides = [by if table is None else by[table], *_factors(banks, first, sizes.shape[0])]
        axes, epilogue = (('rows',), ('groups',)), _scaled
        if len(banks) == 2:
            sides.append((jnp.arange(2 * width) >= width).astype(jnp.float32))
            axes, epilogue = (*axes, ('groups',), ('columns',)), _halves_scaled
    program = grouped_matmul.epilogue_program(
        Hooks(epilogue=epilogue, epilogue_axes=axes, out_dtypes=(stored,)), tuple(sides),
        jnp.dtype(stored), (count, len(banks) * width))
    made = composites.grouped_gmm(
        codes, _codes(banks[0]), group_offsets(sizes), scales,
        *(as_groups(jnp.asarray(bank.scales)) for bank in banks), *(() if table is None else (table,)),
        *(() if program is None else program.operands(tuple(sides), axes_of=axes)),
        w1=_codes(banks[1]) if len(banks) == 2 else None,
        scale_mode='block_scaled_nvfp4' if by is not None else 'block_scaled_mxfp8',
        gather_mode='none' if table is None else 'gathered_rows', output_dtype=jnp.dtype(stored),
        hook=None if program is None else program.text, first=first)
    assert isinstance(made, jax.Array), "a product of one output"
    return made


def _served(tokens: jax.Array, routes: Routes | None, weights: jax.Array | None, sizes: jax.Array,
            first: jax.Array | None, banks: tuple[Bank, Bank, Bank], *, layer: Layer,
            summed: Callable[[jax.Array], jax.Array] | None = None) -> jax.Array:
    """The down product's rows of the expert-sorted rows `routes` read of `tokens`, whose hidden rows take
    their `weights` where given: four of Rime's launches, beside which XLA gathers NVFP4's row scales where
    `routes` read the tokens, as no side of a launch is read through a table. Where a device computes its
    share of the hidden rows, their down product is float32, which `summed` adds over the devices and
    rounds."""
    gate, up, down = jax.lax.stop_gradient(banks)
    table = None if routes is None else routes.rows
    pair = _product(_coded(tokens, layer.form), (gate, up), sizes, first, table)
    sides = () if weights is None else layer.hidden.operands((weights,), axes_of=WEIGHED)
    hidden = _coded(pair, layer.form, *sides, prologue=layer.hidden.text, input_parts=2)
    if summed is None:
        return _product(hidden, (down,), sizes, first, None)
    return summed(_product(hidden, (down,), sizes, first, None, 'float32'))


@dataclasses.dataclass(frozen=True)
class Case:
    """A layer's launches as their selector reads them: Rime's planner's answer on all of them together, at
    their operands' shapes, or why no launch states the layer (`asked`), whether each operand is whole where
    it runs, and why the launches compute no product the layer declares, None where they do (`declared`)."""

    asked: composites.Launch | str
    whole: bool
    declared: str | None = None

    def refused(self) -> selection.Refusal | None:
        if isinstance(self.asked, str):
            return selection.Refusal('stated', self.asked, generation.INHERENT)
        return rows_dispatch.plan_refused(self.asked.declined, "GEMM")


CODED: selection.Op[Case] = selection.Op(generation.Choice.GROUPED_MATMUL, (
    selection.Kernel[Case]('rime', (
        selection.Requirement('placement', lambda case: case.whole, "a mesh axis splits the layer where no "
                              "device's share codes its rows as the whole does: an NVFP4 row's scale is its "
                              "whole hidden row's largest, which no launch is given, and MXFP8's shares hold "
                              "whole blocks of the hidden features alone", 'ledger 1306', kind='handoff'),
        selection.Requirement('precision', lambda case: case.declared is None,
                              lambda case: str(case.declared), generation.INHERENT, kind='handoff'),
        selection.analysed('rime', lambda case: case.refused(), generation.INHERENT, 'handoff')), rime=True),
    *(selection.Kernel[Case](kernel.name, (), generic=True, portable=True)
      for kernel in grouped_matmul.GROUPED.kernels if kernel.name != 'rime')))
"""An expert layer's products over its rows' codes, the grouped products' choice (an `ExpertMLP`'s
`implementation`): Rime's launches wherever its planner takes all of them and they compute the product the
layer declares, else each product over the same rows' values by its own selector
(`coded_experts.coded_experts`), as every other name the choice admits (`grouped_matmul.GROUPED`'s: its
products apart, XLA's program) has them."""


def _declared_refused(precision: jax.lax.PrecisionLike) -> str | None:
    """Why the launches compute no product a layer declaring `precision` asks, None where they do: bfloat16
    rows' codes multiplied, their sums in float32 rounded once to the layer's bfloat16 (a share's after
    they are added over the devices): a packed product's refusals (`gemm.packed_declared`), and a
    declaration promoting each depth step's sum, which the launches do not."""
    if (refused := packed_declared(precision, jnp.bfloat16)) is not None:
        return refused
    if product.declared(jnp.bfloat16, precision, outputs=(jnp.dtype(jnp.bfloat16),)).promoted:
        return "the layer asks each depth step's float32 sum added apart, which the launches do not"
    return None


def launches(form: str, activation: Callable, tokens: jax.Array, routes: Routes | None,
             weights: jax.Array | None, sizes: jax.Array, layer: jax.Array | None, banks: tuple,
             meaning: Callable[..., jax.Array], *, precision: jax.lax.PrecisionLike,
             summed: Callable[[jax.Array], jax.Array] | None = None) -> Callable[[], jax.Array] | None:
    """The layer's launches bound to its operands where the selector runs them, None where it hands the layer
    to its products apart: `tokens` in bfloat16 through three packed `banks` of the rows' own `form` (a gate,
    an up and a down, read at a stack's `layer` where given), the gated `activation`'s hidden rows taking
    their routing `weights` before they are coded where given, the products the layer's `precision` declares.
    Their derivatives are `meaning`'s, the same layer over the rows' values, of the same operands."""
    if (tokens.dtype != jnp.bfloat16
            or not all(isinstance(bank, STORED.get(form, ())) and bank.shape[-3] == sizes.shape[0]
                       for bank in banks)):
        return None
    rows = tokens.shape[0] if routes is None else routes.rows.shape[0]
    hidden = _hidden_program(activation, weights, (rows, banks[0].shape[-1]))
    first = None if layer is None else jnp.asarray(layer, jnp.int32) * banks[0].shape[1]
    operands = (tokens, routes, weights, sizes, first, banks)
    if any(isinstance(bank, formats.NvFp4) and bank.columned for bank in banks):
        hidden = "a bank holds a factor a column, and the launches take one a matrix"
    declared = _declared_refused(precision)
    if isinstance(hidden, str):
        selection.select(CODED, Case(hidden, launched_whole(operands), declared))
        return None
    served = functools.partial(_served, layer=Layer(form, hidden), summed=summed)
    if selection.select(CODED, Case(composites.launch(served, *operands), launched_whole(operands),
                                    declared)).kernel != 'rime':
        return None
    bound = bind(Statement("test_an_expert_layer_rounds_its_inputs_as_vllm_does", meaning=meaning),
                 Realization(served))
    return functools.partial(bound, *operands)
