"""Products of word-packed matrices (a ternary bank's, a bf16 window's, FP8 codes converted as staged): the
selector, the call and the derivative rules `templates.gemm.ternary`, `window` and `converted` share, the
template's inline-decoding launch or XLA's product of the matrix decoded whole."""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
from jax.custom_derivatives import zero_from_primal

from dew.nn.kernels import generation, selection, xla_products
from dew.nn.kernels.gemm import _UNBUILT, _abstract, _planned, decoded_matrix, wide_transpose
from dew.nn.kernels.templates.gemm import as_groups, grouped_spec, product_sizes

if TYPE_CHECKING:
    from dew.nn.kernels import grouped_quantized
    from dew.nn.kernels.templates.gemm import tiling


@dataclasses.dataclass(eq=False)
class WordPackedCase:
    """Facts deciding whether a word-packed matrix's product (`ternary_weight_product`) runs the
    inline-decoding Mosaic GEMM mainloop: its tile (`plan`'s), planned only once the requirements before
    `launch` take the call; `whole`, whether its launch reads its operands whole (`launched_whole`)."""
    plan: Callable[[], tiling.Tiles | None]
    whole: bool

    @functools.cached_property
    def tile(self) -> tiling.Tiles | None:
        return self.plan()


def word_packed_op(stages: str, reference: str, row: str, *, behind: Mapping[str, str] | None = None
                   ) -> selection.Op[WordPackedCase]:
    """The selector of a product whose matrix the template's `stages` make in place (a word-packed format's
    words decoded inline, FP8 codes converted; ledger `row`): that Mosaic launch wherever its tile holds, but
    on a generation a receipt measured it behind `reference` (`behind`, each generation's receipt), else
    `reference`, XLA's product of the matrix made whole; a generation no receipt measured takes the launch."""
    def receipt() -> str | None:
        # The receipt that measured the launch behind on the call's target (its recorded generation's), None
        # where none did.
        target = generation.gpu_target().generation
        return next((reading for measured, reading in (behind or {}).items() if measured == target), None)

    measured = () if not behind else (selection.Requirement(
        'measured', lambda case: receipt() is None,
        lambda case: f"{stages} measured behind {reference}: {receipt()}", row, kind='measured'),)
    return selection.Op(generation.Choice.GROUPED_MATMUL, (
        selection.Kernel('mosaic', (
            selection.Requirement(
                'sharding', lambda case: case.whole,
                f"a mesh axis or its operands' placement splits them: {reference} partitions them, which a "
                "launch reads whole", row),
            *measured,
            selection.Requirement(
                'launch', lambda case: case.tile is not None,
                f"no legal tile of {stages} holds this shape on the target", row),
        )),
        selection.Kernel('xla', (), generic=True, portable=True),
    ))


def word_packed(op: selection.Op[WordPackedCase], launch: grouped_quantized.MosaicWordPackedGmm, packed, lhs,
                group_sizes: jax.Array | None, second, whole: Callable, *, name: str,
                interpret_on_cpu: bool) -> tuple:
    """A word-packed matrix's call (`ternary_weight_product`, `window_product`, `name`): `packed` admitted
    at its call's rank, and `(dense, words, sizes, bank, mosaic)`: its words and group sizes as its launch
    reads them (a dense matrix its one group), its bank of its words and `second` leaf (`bank(words,
    second)`: the call's own static fields over its leaves, its tree's structure alone held, so a rule
    closing over it fingerprints no plane on the host), and whether `op` takes `launch` (planned on the
    rows as bf16, `whole(words, sizes)` its `WordPackedCase.whole`); the sizes every route of it takes, a bank
    its groups share one group of the routed rows (`product_sizes`)."""
    packed.admitted()
    dense = group_sizes is None
    if len(packed.shape) != (2 if dense else 3):
        raise ValueError(f"{name} weight rank mismatch for dense={dense}: {packed.shape}")
    words = jnp.asarray(packed.words)
    # A bank its groups share, one group of the routed rows on every route (`product_sizes`, row 17892).
    sizes = (jnp.asarray([lhs.shape[0]], jnp.int32) if dense
             else product_sizes(group_sizes.astype(jnp.int32), packed.shape[0]))
    structure = jax.tree.structure(packed)

    def bank(words, second):
        return jax.tree.unflatten(structure, [words, second])

    bound = launch.bind(jax.ShapeDtypeStruct(lhs.shape, jnp.bfloat16), bank(grouped_spec(words), second),
                        *_abstract(sizes), (), (), None, None, None,
                        out_dtype="float32", trans_rhs=False, interpret=interpret_on_cpu, dense=dense,
                        exact_sums=False)
    with xla_products.interpreted_context(interpret_on_cpu):
        case = WordPackedCase(functools.partial(_planned, launch, bound), whole(words, sizes))
        mosaic = selection.select(op, case).kernel == "mosaic"
    return dense, words, sizes, bank, mosaic


def word_packed_rules(launch: grouped_quantized.MosaicWordPackedGmm, make_bank, interpret: bool, *,
                      dense: bool) -> tuple[Callable, Callable, Callable]:
    """`(value, pulled, portable)` of an inline-decoding packed weight product (`word_packed`'s Mosaic
    launch) of operands `(rows, words, sizes, *rest)`, its bank `make_bank(words, *rest)` (a window's meta
    among `rest`), held as given, grouped by the launch alone (`as_groups`, row 14220), which callers bind by
    its meaning (`derivatives.bind`: `portable`, its launch `value` stating its own pullback `pulled`). Its
    rows' cotangent is the decoded matrix's products of the cotangent's bfloat16 parts (`wide_transpose`)."""
    def decoded(rows: jax.Array, *bank) -> jax.Array:
        return decoded_matrix(make_bank(*bank), rows)

    def kernel(r: jax.Array, w: jax.Array, s: jax.Array, *rest, interpret: bool) -> jax.Array:
        bank = make_bank(*map(as_groups, (w, *rest)))
        return launch(r, bank, s, (), (), None, None, None, out_dtype='float32', trans_rhs=False,
                      interpret=interpret, dense=dense, exact_sums=False)

    def portable(r: jax.Array, w: jax.Array, s: jax.Array, *rest) -> jax.Array:
        return xla_products.decoded_dot(r, decoded(r, w, *rest), None if dense else s)

    def value(r: jax.Array, w: jax.Array, s: jax.Array, *rest):
        if _UNBUILT.get():
            return portable(r, w, s, *rest)
        with xla_products.interpreted_context(interpret):
            return xla_products.dispatched(kernel, portable, interpret, r, w, s, *rest)

    def backward(saved, operands, cotangent, live):
        del saved
        r, w, s, *rest = operands
        with xla_products.interpreted_context(interpret):
            d_rows = wide_transpose(cotangent, decoded(cotangent, w, *rest), None if dense else s,
                                    interpret_on_cpu=interpret)
        leaves = (d_rows.astype(r.dtype), *(zero_from_primal(each) for each in (w, s, *rest)))
        return tuple(leaves[index] for index in live)
    return value, backward, portable
