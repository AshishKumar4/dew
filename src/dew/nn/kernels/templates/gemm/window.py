"""A frozen bfloat16 matrix's lossless 13-bit window's product (`window_product`, row 5387): its words and
meta halves (`formats.Bf16Window`) streamed into the Mosaic GEMM mainloop and each stage decoded in place
into the bfloat16 weights it stores, bit for bit (`MosaicWindowPackedGmm`, `packed.weight_format('window')`),
where a receipt finds that faster than the decoded matrix's GEMM; else the decoded matrix's XLA dot."""

from __future__ import annotations

import dataclasses
import functools
from typing import ClassVar

import jax
import jax.numpy as jnp

from dew.nn.derivatives import Realization, Statement, bind
from dew.nn.kernels import gemm, grouped_quantized, selection, xla_products
from dew.nn.kernels.formats import Bf16Window
from dew.nn.kernels.templates.gemm import grouped_spec, launched_whole

WINDOW_ROW = "ledger 5387"


@dataclasses.dataclass(frozen=True)
class MosaicWindowPackedGmm(grouped_quantized.MosaicWordPackedGmm):
    """`MosaicWordPackedGmm` of a lossless bfloat16 window (`formats.Bf16Window`, row 5387): its stages
    decoded in place, a staged matrix alone (its meta halves are its columns')."""
    DEFAULT_FMT: ClassVar[str] = "window"


WINDOW = gemm.word_packed_op("window", WINDOW_ROW, "M-NG-49")

WINDOW_COLUMNS = 64
"""The column unit a `MosaicWindowPackedGmm` tile takes whole: a window of a multiple of it takes the launch,
one of no whole multiple no legal Mosaic window-packed tile holds (widths 64, 128, 192 and 256 taken, 96 and
160 refused, run-tests/ig13-win-d540dba6e on an interpreted H100), its partial tile not padded."""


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
    return xla_products.decoded_dot(rows, window.decoded(), group_sizes)


def window_product(lhs: jax.Array, window: Bf16Window, group_sizes: jax.Array | None = None, *,
                   out_dtype=None, interpret_on_cpu: bool = False) -> jax.Array:
    """`lhs @ window` for a lossless bfloat16 window (`formats.Bf16Window`, row 5387: `[depth, width]`
    dense, or `[groups, depth, width]` grouped by `group_sizes`): `lhs` rounded to bfloat16, each product of
    a decoded weight (its stored bits again) exact, summed in fp32 and rounded once to `out_dtype` (`lhs`'s
    where None); decoded a stage at a time in the GEMM mainloop where the selector takes it (`WINDOW`), else
    the decoded matrix's XLA dot (`xla_products.decoded_dot`). Frozen: its gradient is the rows' alone."""
    window.admitted()
    dense = group_sizes is None
    if (dense and len(window.shape) != 2) or (not dense and len(window.shape) != 3):
        raise ValueError(f"window_product weight rank mismatch for dense={dense}: {window.shape}")
    rows = lhs.astype(jnp.bfloat16)
    # The launch's bank is grouped (a dense window its one group), by the launch alone (`as_groups`): its
    # planes held as given across the product's derivative, which a scan over layers forwards (row 14220).
    words, meta = jnp.asarray(window.words), jnp.asarray(window.meta)
    sizes = jnp.asarray([lhs.shape[0]], jnp.int32) if dense else group_sizes.astype(jnp.int32)
    launch = MosaicWindowPackedGmm()

    def _spec(operand):
        return jax.ShapeDtypeStruct(jnp.shape(operand), jnp.result_type(operand))

    # The bank planned and run alike: the call's own static fields (its form, its format) over its leaves, its
    # tree's structure alone held (a rule closing over the bank's planes would fingerprint them on the host).
    structure = jax.tree.structure(window)

    def bank(words, meta):
        return jax.tree.unflatten(structure, [words, meta])

    bank_spec = bank(grouped_spec(words), grouped_spec(meta))
    bound = launch.bind(_spec(rows), bank_spec, _spec(sizes), (), (), None, None, None, out_dtype="float32",
                        trans_rhs=False, interpret=interpret_on_cpu, dense=dense, exact_sums=False)
    with xla_products.interpreted_context(interpret_on_cpu):
        case = gemm.WordPackedCase(functools.partial(gemm._planned, launch, bound),
                                   launched_whole(lhs, window, group_sizes))
        mosaic = selection.select(WINDOW, case).kernel == "mosaic"
    if mosaic:
        value, pulled, portable = gemm._packed_weight_rules(launch, bank, interpret_on_cpu, dense=dense,
                                                            finite=False)
        product = bind(Statement("test_a_window_product_holds_every_order", meaning=portable),
                       Realization(value, launch=True, pulled=pulled))
        operands = (words, sizes, meta)
    else:
        product = _decoded_dot
        operands = (window, group_sizes)
    summed = gemm._interpreted(product, interpret_on_cpu, rows, *operands)
    return summed.astype(lhs.dtype if out_dtype is None else out_dtype)
