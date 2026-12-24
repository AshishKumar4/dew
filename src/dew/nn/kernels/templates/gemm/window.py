"""A frozen bfloat16 matrix's lossless 13-bit window's product (`window_product`, row 5387): its words and
meta halves (`formats.Bf16Window`) streamed into the Mosaic GEMM mainloop and each stage decoded in place
into the bfloat16 weights it stores, bit for bit (`MosaicWindowPackedGmm`, `packed.weight_format('window')`),
where a receipt finds that faster than the decoded matrix's GEMM; else the decoded matrix's XLA dot."""

from __future__ import annotations

import dataclasses
from typing import ClassVar

import jax
import jax.numpy as jnp

from dew.nn.derivatives import Realization, Statement, bind
from dew.nn.kernels import gemm, gemm_words, grouped_quantized, xla_products
from dew.nn.kernels.formats import Bf16Window
from dew.nn.kernels.templates.gemm import grouped_spec, launched_whole

WINDOW_ROW = "ledger 5387"


@dataclasses.dataclass(frozen=True)
class MosaicWindowPackedGmm(grouped_quantized.MosaicWordPackedGmm):
    """`MosaicWordPackedGmm` of a lossless bfloat16 window (`formats.Bf16Window`, row 5387): its stages
    decoded in place, a staged matrix alone (its meta halves are its columns')."""
    DEFAULT_FMT: ClassVar[str] = "window"


WINDOW = gemm_words.word_packed_op(
    "Mosaic's window-decoding stages", "the decoded matrix's XLA product", WINDOW_ROW,
    behind={"sm80": "an A100's ran 2-11x XLA's at decode rows and ~8x at prefill (one 64x64 tile a call, row "
                    "13647)"})

WINDOW_COLUMNS = 64
"""The column unit a `MosaicWindowPackedGmm` tile takes whole: a window of a multiple of it takes the launch,
one of no whole multiple no legal Mosaic window-packed tile holds (widths 64, 128, 192 and 256 taken, 96 and
160 refused on an interpreted H100), its partial tile not padded."""


def takes_width(width: int) -> bool:
    """Whether a window of `width` output columns is one the launch's tiles take whole (`WINDOW_COLUMNS`): a
    product of some of a window's columns takes the route the whole window's does only where it is (row
    15047, `dew.nn.dense.column_product`)."""
    return width % WINDOW_COLUMNS == 0


@jax.checkpoint
def _decoded_dot(rows: jax.Array, window: Bf16Window, group_sizes: jax.Array | None) -> jax.Array:
    """The window's decoded matrix's XLA dot (`xla_products.decoded_dot`), decoded here and again in its
    derivative (`jax.checkpoint`): what the derivative holds is the window, packed, which a scan over layers
    forwards, where it stacked each step's decoded copy in bfloat16 (row 14220)."""
    return xla_products.decoded_dot(rows, gemm.decoded_matrix(window, rows), group_sizes)


def window_product(lhs: jax.Array, window: Bf16Window, group_sizes: jax.Array | None = None, *,
                   out_dtype=None, interpret_on_cpu: bool = False) -> jax.Array:
    """`lhs @ window` for a lossless bfloat16 window (`formats.Bf16Window`, row 5387: `[depth, width]`
    dense, or `[groups, depth, width]` grouped by `group_sizes`): `lhs` rounded to bfloat16, each product of
    a decoded weight (its stored bits again) exact, summed in fp32 and rounded once to `out_dtype` (`lhs`'s
    where None); decoded a stage at a time in the GEMM mainloop where the selector takes it (`WINDOW`), else
    the decoded matrix's XLA dot (`xla_products.decoded_dot`). Frozen: its gradient is the rows' alone."""
    rows = lhs.astype(jnp.bfloat16)
    meta = jnp.asarray(window.meta)
    launch = MosaicWindowPackedGmm()
    dense, words, sizes, bank, mosaic = gemm_words.word_packed(
        WINDOW, launch, window, lhs, group_sizes, grouped_spec(meta),
        lambda words, sizes: launched_whole(lhs, window, group_sizes), name="window_product",
        interpret_on_cpu=interpret_on_cpu)
    if mosaic:
        value, pulled, portable = gemm_words.word_packed_rules(launch, bank, interpret_on_cpu, dense=dense)
        product = bind(Statement("test_a_window_product_holds_every_order", meaning=portable),
                       Realization(value, launch=True, pulled=pulled))
        operands = (words, sizes, meta)
    else:
        product = _decoded_dot
        operands = (window, None if dense else sizes)
    summed = gemm._interpreted(product, interpret_on_cpu, rows, *operands)
    return summed.astype(lhs.dtype if out_dtype is None else out_dtype)
