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
from dew.nn.kernels.gemm import _UNBUILT, _abstract, decoded_matrix, rime_refusal, wide_transpose
from dew.nn.kernels.templates.gemm import as_groups, grouped_spec, product_sizes


@dataclasses.dataclass(frozen=True)
class RimeRead:
    """How Rime's GEMM reads a word-packed matrix where it lies (`word_packed`): its words' `packing`
    (`dew._rime.composites.packing`; None where its B is its own elements, each a lane), its element program
    (`program(grouped=...)`'s canonical text, `dew._rime.hooks.program`: each depth's codes its lanes, its
    sides the arrays `sides` makes of its bank's leaves past its words, each `[..., width, depth / span]`,
    a bank's led by its group), and of A's rows where they too are read through one (`rows`, the program
    the rows' elements are, None where they are bfloat16 as given). Its product is the decoded matrix's, a
    scale the caller applies after it."""

    packing: str | None
    program: Callable[..., str]
    sides: Callable[..., tuple[jax.Array, ...]] = lambda *leaves: ()
    rows: str | None = None


def rime_read(rows: jax.Array, words: jax.Array, sizes: jax.Array, *sides: jax.Array, read: RimeRead,
               dense: bool) -> jax.Array:
    """`rows` (bfloat16, or as `read.rows` reads them) times each group's matrix read from its words where
    they lie on Rime's GEMM (`RimeRead`), in fp32, frozen."""
    from dew._rime import composites as rime

    rows = rows if read.rows is not None else rows.astype(jnp.bfloat16)
    banks = [jax.lax.stop_gradient(as_groups(each)) for each in (words, *sides)]
    reads = {'prologue_a': read.rows, 'prologue_b': read.program(grouped=not dense),
             'prologue_b_packing': read.packing}
    if dense:
        made = rime.gemm(rows, banks[0][0], *(bank[0] for bank in banks[1:]), output_dtype=jnp.dtype(jnp.float32),
                         **reads)
    else:
        offsets = jnp.concatenate([jnp.zeros((1,), jnp.int32), jnp.cumsum(sizes.astype(jnp.int32))])
        made = rime.grouped_gmm(rows, banks[0], offsets, *banks[1:], output_dtype=jnp.dtype(jnp.float32),
                                **reads)
    assert isinstance(made, jax.Array), "an unpaired product has one output"
    return made


@dataclasses.dataclass(eq=False)
class WordPackedCase:
    """Facts deciding whether a word-packed matrix's product runs on Rime's GEMM reading it where it lies
    (`RimeRead`): the abstract `operands` `rime_read` takes and whether it is `dense`, planned only once the
    requirements before `rime` take the call; `whole`, whether its launch reads its operands whole
    (`launched_whole`)."""
    read: RimeRead
    operands: tuple
    dense: bool
    whole: bool

    @functools.cached_property
    def rime(self) -> str | None:
        """Why Rime's GEMM does not read the matrix where it lies (`gemm.rime_refusal`), None where it
        does."""
        return rime_refusal(functools.partial(rime_read, read=self.read, dense=self.dense), self.operands)


def word_packed_op(reference: str, row: str) -> selection.Op[WordPackedCase]:
    """The selector of a product of a word-packed matrix (ledger `row`): Rime's GEMM reading its words where
    they lie wherever it takes the call, else `reference`, XLA's product of the matrix made whole."""
    return selection.Op(generation.Choice.GROUPED_MATMUL, (
        selection.Kernel('rime', (
            selection.Requirement(
                'sharding', lambda case: case.whole,
                f"a mesh axis or its operands' placement splits them: {reference} partitions them, which a "
                "launch reads whole", row),
            selection.Requirement('rime', lambda case: case.rime is None, lambda case: str(case.rime), row),
        )),
        selection.Kernel('xla', (), generic=True),
    ))


def word_packed(op: selection.Op[WordPackedCase], read: RimeRead, packed, lhs, group_sizes: jax.Array | None,
                second, whole: Callable, *, name: str, interpret_on_cpu: bool) -> tuple:
    """A word-packed matrix's call (`ternary_weight_product`, `window_product`, `name`): `packed` admitted
    at its call's rank, and `(dense, words, sizes, bank, rime)`: its words and group sizes as its launch
    reads them (a dense matrix its one group), its bank of its words and `second` leaf (`bank(words,
    second)`: the call's own static fields over its leaves, its tree's structure alone held, so a rule
    closing over it fingerprints no plane on the host), and whether `op` takes Rime's read of it (`read`,
    asked of the rows as bf16, `whole(words, sizes)` its `WordPackedCase.whole`); the sizes every route of it
    takes, a bank its groups share one group of the routed rows (`product_sizes`)."""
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

    sides = jax.eval_shape(read.sides, second)
    operands = (jax.ShapeDtypeStruct(lhs.shape, jnp.bfloat16), grouped_spec(words), *_abstract(sizes),
                *(grouped_spec(side) for side in sides))
    with xla_products.interpreted_context(interpret_on_cpu):
        case = WordPackedCase(read, operands, dense, whole(words, sizes))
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
