"""Products of word-packed matrices (a ternary bank's, a bf16 window's, FP8 codes widened): the selector,
the call and the derivative rules `templates.gemm.ternary`, `window` and `converted` share, Rime's GEMM
reading the matrix where it lies (`RimeRead`) or XLA's product of the matrix decoded whole."""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Callable

import jax
import jax.numpy as jnp
from jax.custom_derivatives import zero_from_primal

from dew.nn.kernels import generation, selection, xla_products
from dew.nn.kernels.gemm import RimeRead, _abstract, decoded_matrix, rime_read, wide_transpose
from dew.nn.kernels.grouped_rows import grouped_spec, product_sizes
from dew.nn.kernels.product import DECLARED


@dataclasses.dataclass(eq=False)
class WordPackedCase:
    """Facts deciding whether a word-packed matrix's product runs on Rime's GEMM reading it where it lies
    (`RimeRead`): the abstract `operands` `rime_read` takes and whether it is `dense`, planned only once the
    requirements before `rime` take the call; `whole`, whether its launch reads its operands whole
    (`launched_whole`); `declared`, why its launch computes no product the call declares, None where it does
    (`product.packed_declared`)."""
    read: RimeRead
    operands: tuple
    dense: bool
    whole: bool
    declared: str | None = None

    @functools.cached_property
    def rime(self) -> str | None:
        """Why Rime's GEMM does not read the matrix where it lies (`composites.common.declined_here`), None
        where it does."""
        from dew._rime.composites import common as rime_common

        launch = functools.partial(rime_read, read=self.read, dense=self.dense)
        return rime_common.declined_here(launch, *self.operands)


def word_packed_op(reference: str, row: str) -> selection.Op[WordPackedCase]:
    """The selector of a product of a word-packed matrix (ledger `row`): Rime's GEMM reading its words where
    they lie wherever it takes the call, else `reference`, XLA's product of the matrix made whole."""
    return selection.Op(generation.Choice.GROUPED_MATMUL, (
        selection.Kernel('rime', (
            DECLARED,
            selection.Requirement(
                'sharding', lambda case: case.whole,
                f"a mesh axis or its operands' placement splits them: {reference} partitions them, which a "
                "launch reads whole", row),
            selection.Requirement('rime', lambda case: case.rime is None, lambda case: str(case.rime), row),
        ), rime=True),
        selection.Kernel('xla', (), generic=True, portable=True),
    ))


def word_packed(op: selection.Op[WordPackedCase], read: RimeRead, packed, lhs, group_sizes: jax.Array | None,
                second, whole: Callable, *, name: str, interpret_on_cpu: bool, declared: str | None = None
                ) -> tuple:
    """A word-packed matrix's call (`ternary_weight_product`, `window_product`, `name`), `packed` admitted by
    its caller (`gemm`'s packed entry or the product's public one), at its call's rank: `(dense, words, sizes,
    bank, rime)`: its words and group sizes as its launch reads them (a dense matrix its one group), its bank
    of its words and `second` leaf (`bank(words, second)`: the call's own static fields over its leaves, its
    tree's structure alone held, so a rule closing over it fingerprints no plane on the host), and whether
    `op` takes Rime's read of it (`read`, asked of the rows as bf16, `whole(words, sizes)` its
    `WordPackedCase.whole`); the sizes every route of it takes, a bank its groups share one group of the
    routed rows (`product_sizes`). `declared` is `WordPackedCase`'s."""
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

    sides = jax.eval_shape(read.sides, second)
    operands = (jax.ShapeDtypeStruct(lhs.shape, jnp.bfloat16), grouped_spec(words), *_abstract(sizes),
                *(grouped_spec(side) for side in sides))
    with xla_products.interpreted_context(interpret_on_cpu):
        case = WordPackedCase(read, operands, dense, whole(words, sizes), declared)
        rime = selection.select(op, case).kernel == 'rime'
    return dense, words, sizes, bank, rime


def word_packed_rules(read: RimeRead, make_bank, interpret: bool, *,
                      dense: bool) -> tuple[Callable, Callable, Callable]:
    """`(value, pulled, portable)` of a word-packed matrix's product on Rime's GEMM (`word_packed`'s,
    `rime_read`) of operands `(rows, words, sizes, *rest)`, its bank `make_bank(words, *rest)` (a window's
    meta among `rest`), held as given, grouped by the launch alone (`as_groups`, row 14220), which callers
    bind by its meaning (`derivatives.bind`: `portable`, its launch `value` stating its own pullback
    `pulled`). Its rows' cotangent is the decoded matrix's products of the cotangent's bfloat16 parts
    (`wide_transpose`)."""
    def decoded(rows: jax.Array, *bank) -> jax.Array:
        return decoded_matrix(make_bank(*bank), rows)

    def kernel(r: jax.Array, w: jax.Array, s: jax.Array, *rest, interpret: bool) -> jax.Array:
        del interpret  # Rime's composite lowers its decomposition where no GPU takes it
        return rime_read(r, w, s, *read.sides(*rest), read=read, dense=dense)

    def portable(r: jax.Array, w: jax.Array, s: jax.Array, *rest) -> jax.Array:
        return xla_products.decoded_dot(r, decoded(r, w, *rest), None if dense else s)

    def value(r: jax.Array, w: jax.Array, s: jax.Array, *rest):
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
