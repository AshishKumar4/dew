"""LoRA's adapted product as one GEMM template product over the depth the rank extends (`low_rank`, Appendix C
row 26, ledger 1304), supporting both dense and grouped MoE adapters, and its selector (`LOW_RANK`)."""

from __future__ import annotations

import dataclasses
import functools

import jax
import jax.numpy as jnp
from flax.typing import PrecisionLike
from jax.custom_derivatives import zero_from_primal

from dew.nn.derivatives import Realization, Statement, bind, with_gradients_formed
from dew.nn.kernels import generation, selection, xla_products
from dew.nn.kernels.gemm import gemm_t, joined_depths
from dew.nn.numerics import refuse_recipe
from dew.nn.precision import EXACT_FLOAT32, at_least_fp32
from dew.nn.precision_values import effective_precision
from dew.nn.programs import dot_arithmetic
from dew.nn.sharding import excess_axes, summed_to

LOW_RANK_ROW = 'ledger 1304'
"""The adapted product's fused form (docs/design/kernel-templates.md, Appendix C row 26)."""

@dataclasses.dataclass(frozen=True)
class LowRankCase:
    """An adapted projection as its selector reads it: whether the run's recipe takes it
    (`projections.recipe_takes`), its operands' dtype as the layer promotes them, and whether every device
    reads them whole (`launched_whole`)."""

    quantized: bool
    dtype: jnp.dtype
    whole: bool = True


LOW_RANK: selection.Op[LowRankCase] = selection.Op(generation.Choice.LOW_RANK, (
    selection.Kernel('fused', (
        selection.Requirement(
            'host', lambda case: generation.backend() == 'gpu',
            "a host's: no template launches there, and the base product and the update apart are the "
            "adapter's own program", LOW_RANK_ROW, kind='measured'),
        selection.Requirement(
            'narrow', lambda case: case.dtype != jnp.dtype(jnp.float16),
            "an fp16 adapter's: the fused form rounds its scaled rank projection to fp16 before B, where a "
            "large x·A overflows and B's zeros make NaN; apart the update stays the adapter's", LOW_RANK_ROW,
            kind='measured'),
        selection.Requirement(
            'sharding', lambda case: case.whole,
            "a mesh axis or its operands' placement splits them (an Explicit axis over a contracted depth): "
            "the base product and the update apart partition them, which one joined product reads whole",
            LOW_RANK_ROW),
        selection.Requirement(
            'recipe', lambda case: not case.quantized,
            "the run's low-precision recipe takes this projection: its base product is the recipe's, the "
            "update apart", LOW_RANK_ROW)), portable=True),
    selection.Kernel('xla', (), generic=True, portable=True)))
"""An adapted projection's selector (`low_rank`'s caller, `dew.lora`, `LowRankCase`): one template product
over the depth the rank extends (`low_rank`), its rounding one product's, on a GPU for a bf16 or fp32 adapter
wherever the recipe takes none of it; else its base product and its update apart, the adapter's own
program."""


def low_rank(lhs: jax.Array, kernel: jax.Array, a: jax.Array, b: jax.Array, scale,
             group_sizes: jax.Array | None = None, *, out_dtype, precision: PrecisionLike = None,
             interpret_on_cpu: bool = False) -> jax.Array:
    """`lhs · kernel + scale · (lhs · a) · b`, LoRA's adapted product (Appendix C row 26, strategy (b)), for
    both dense (`group_sizes=None`: `kernel [depth, width]`, `a [depth, rank]`, `b [rank, width]`) and
    grouped MoE (`group_sizes [G]`: `kernel [G, depth, width]`, `a [G, depth, rank]`, `b [G, rank, width]`):
    one template product over the extended depth via `gemm.joined_depths` (zero-copy `chained` walk when
    Mosaic takes it, row 1304), forward and reverse, computing a frozen kernel's gradient only when
    perturbed."""
    refuse_recipe("an adapter's fused product (`gemm.low_rank`)", *kernel.shape[-2:])
    return _low_rank(lhs, kernel, a, b, jnp.asarray(scale, jnp.float32),
                     None if group_sizes is None else group_sizes.astype(jnp.int32), out_dtype, precision,
                     interpret_on_cpu)


def _rank_product(lhs: jax.Array, factor: jax.Array, scale: jax.Array, precision: PrecisionLike,
                  group_sizes: jax.Array | None = None) -> jax.Array:
    """`scale · (lhs · factor)`, summed and kept in at least fp32 (dense or grouped by `group_sizes`): the
    rank-wide operand an adapted product appends to its depth, rounded once to `lhs`'s dtype where it is
    appended (`_extended`)."""
    wide = at_least_fp32(lhs.dtype)
    if group_sizes is None:
        summed = jnp.dot(lhs, factor.astype(lhs.dtype), precision=precision, preferred_element_type=wide)
    else:
        summed = xla_products.xla_ragged_dot(lhs, factor.astype(lhs.dtype), group_sizes, precision=precision,
                                             preferred_element_type=wide)
    return scale.astype(wide) * summed


def _extended(lhs, kernel, a, b, scale, group_sizes, out_dtype, precision, interpret_on_cpu):
    """`low_rank`'s value and its appended operand `t`, in at least fp32: `[lhs | t] · [kernel ; b]`, `t`
    rounded once to `lhs`'s dtype where it joins the depth (`gemm.joined_depths`)."""
    t = _rank_product(lhs, a, scale, precision, group_sizes)
    out = joined_depths(((lhs, kernel), (t.astype(lhs.dtype), b)), group_sizes, out_dtype=out_dtype,
                        precision=precision, interpret_on_cpu=interpret_on_cpu)
    return out, t


def _gradients(precision, interpret_on_cpu, operands, t, live, cotangent) -> tuple:
    """The adapted product's first reverse order (`_launched`'s `pulled`): each live operand's cotangent
    (`live`, their positions), the others never formed (a frozen kernel's gradient never computed), `t` the
    forward's appended operand (`_extended`)."""
    lhs, kernel, a, b, scale, group_sizes = operands
    wants_lhs, wants_kernel, wants_a, wants_b, wants_scale = (index in live for index in range(5))
    # Every product takes the cotangent at its own precision where it is wider than the rows (an fp32
    # output's of fp16 rows), the rows' dtype otherwise, as the plain product's input and kernel gradients
    # do (`gemm._worked`): an fp32 cotangent past fp16's largest rounded to fp16 first would be inf.
    work = jnp.promote_types(cotangent.dtype, lhs.dtype)
    dy = cotangent.astype(work)
    wide = at_least_fp32(lhs.dtype)
    # The cotangent of `t` before its scale, dy · bᵀ (b as the forward multiplied it, in the rows' dtype),
    # summed wide, and after it: the scale taken before any product with it, as the adapter's own program
    # takes it (a product near float32's largest that the scale brings back in range never overflows first).
    matrix = b.astype(lhs.dtype).astype(work)
    # A product of the cotangent's width at a precision fp32 operands take (`_kept`), where it is fp32's.
    at_work = _kept(precision) if jnp.dtype(work).itemsize >= 4 else precision
    if group_sizes is None:
        through = xla_products.xla_dot(dy, matrix, transposed=True, precision=at_work,
                                       preferred_element_type=wide)
    else:
        through = xla_products.xla_ragged_dot(dy, matrix, group_sizes, precision=at_work,
                                              preferred_element_type=wide, transposed=True)
    scaled = scale.astype(wide) * through
    d_lhs = d_kernel = d_a = d_b = d_scale = None
    # Narrow rows' products take narrow operands where no digit is lost (row 1304: fp32 operands at an exact
    # precision made the factors' gradients the fused training's loss, growing with the rank);
    # `held`, whether the scaled update's cotangent is a normal value of the narrow width or zero, else the
    # input gradient's product of it takes the wide operands.
    narrow = jnp.dtype(work).itemsize < 4
    held = None
    if narrow and wants_lhs:
        size, limits = jnp.abs(scaled), jnp.finfo(work)
        held = jnp.all((size == 0) | ((size <= limits.max) & (size >= limits.tiny)))
    if wants_lhs:
        # The matrices as the forward multiplied them, in the rows' dtype, joined with the cotangents at the
        # cotangent's width; where the scaled update's cotangent (`scaled`, wide) is no normal value of that
        # width but zero (past fp16's largest at 2**16 or below its least normal, bf16's top binade), at
        # fp32, at a precision fp32 operands take (`_kept`): the narrow product is the fast one
        # every call in range takes.
        matrices = (kernel.astype(lhs.dtype), a.astype(lhs.dtype))

        def joined(dtype):
            wide_operands = jnp.dtype(dtype).itemsize >= 4
            return joined_depths(((dy.astype(dtype), matrices[0]), (scaled.astype(dtype), matrices[1])),
                                 group_sizes, transpose_rhs=True, out_dtype=lhs.dtype,
                                 precision=_kept(precision) if wide_operands else precision,
                                 interpret_on_cpu=interpret_on_cpu)

        d_lhs = (joined(work) if held is None
                 else jax.lax.cond(held, lambda: joined(work), lambda: joined(wide)))

    # A replicated operand's gradient inside a checked `shard_map` is each device's partial over the rows it
    # holds, summed over the axes the rows vary over and the operand does not (`sharding.summed_to`), each
    # partial kept wide until the sum is formed and rounded once to the operand's dtype.
    def formed_in(operand):
        summed = excess_axes(dy, operand) or excess_axes(lhs, operand)
        return jnp.promote_types(wide, operand.dtype) if summed else operand.dtype

    if wants_kernel:
        d_kernel = gemm_t(lhs.astype(work), dy, group_sizes, out_dtype=formed_in(kernel), precision=at_work,
                          interpret_on_cpu=interpret_on_cpu, derived=True)
        d_kernel = d_kernel[0] if group_sizes is None else d_kernel
    # The factors' gradients from `scaled` (the rank-wide product's cotangent) and from `t` as the forward
    # multiplied it, rounded to the rows' dtype: `b`'s under narrow rows a narrow product summed in fp32 (the
    # adapter apart's), else fp32 operands at a precision they take (`_kept`).
    kept = _kept(precision)

    def factor(left, right, dtype, at, operand):
        if group_sizes is None:
            return jnp.dot(left.T.astype(dtype), right.astype(dtype), precision=at,
                           preferred_element_type=wide)
        return gemm_t(left.astype(dtype), right.astype(dtype), group_sizes,
                      out_dtype=formed_in(operand), precision=at,
                      interpret_on_cpu=interpret_on_cpu, derived=True)

    if wants_a:
        # fp32 operands whatever the rows' width: `scaled` rounded to the rows'
        # dtype loses a cancellation its fp32 sum keeps, and a sum split into narrow terms rounds each term's
        # sum apart, off the one fp32 sum at a bf16 tie (row 1304's review).
        d_a = factor(lhs, scaled, wide, kept, a)
    if wants_b:
        # `t` holds the scale already: tᵀ · dy is the factor's gradient whole; `t` in the rows' dtype is the
        # operand the forward multiplied, in range wherever that product was.
        rank = t.astype(lhs.dtype)
        d_b = factor(rank, dy, work, precision, b) if narrow else factor(rank, dy, wide, kept, b)
    if wants_scale:
        d_scale = jnp.sum(through * _rank_product(lhs, a, jnp.ones((), wide), precision, group_sizes))
    gradients = tuple(None if d is None else summed_to(d, operand).astype(operand.dtype) for d, operand in
                      zip((d_kernel, d_a, d_b, d_scale), (kernel, a, b, scale), strict=True))
    d_lhs, gradients = with_gradients_formed(d_lhs, gradients)
    every = (d_lhs, *gradients, None if group_sizes is None else zero_from_primal(group_sizes))
    return tuple(every[index] for index in live)


def _kept(precision: PrecisionLike) -> PrecisionLike:
    """`precision` for a product of fp32 operands: as given (a run's configured one where it states none: TF32
    on a GPU by default, as XLA's own product of the adapter's update takes it, `HIGHEST` under the accurate
    forms), `HIGHEST` where the algorithm it names would round fp32 operands to a 16-bit type
    (`programs.dot_arithmetic`: an F16 or BF16 preset or `jax.lax.DotAlgorithm`, whose fp16 overflows an
    fp32 cotangent fp32 holds, row 1304) or where JAX refuses fp32 operands for it (an FP8 preset takes FP8
    operands alone)."""
    try:
        arithmetic = dot_arithmetic(effective_precision(precision), jnp.float32, jnp.float32)
    except ValueError:
        return EXACT_FLOAT32
    narrow = (arithmetic is not None and not arithmetic.tf32
              and arithmetic.digits < jnp.finfo(jnp.float32).nmant + 1)
    return EXACT_FLOAT32 if narrow else precision


def _low_rank(lhs, kernel, a, b, scale, group_sizes, out_dtype, precision, interpret_on_cpu):
    return _launched(jnp.dtype(out_dtype), precision, interpret_on_cpu)(lhs, kernel, a, b, scale, group_sizes)


@functools.cache
def _launched(out_dtype, precision: PrecisionLike, interpret_on_cpu: bool):
    """The adapted product at its statics, bound by its meaning (`derivatives.bind`'s launch): its value the
    fused launch's (`_extended`), its first reverse order its own (`_gradients`, reading the forward's `t`),
    every other derivative, forward mode's among them (a target's JVP through an adapted layer), XLA's of its
    meaning, the same joined product in JAX's arithmetic."""
    def value(lhs, kernel, a, b, scale, group_sizes):
        return _extended(lhs, kernel, a, b, scale, group_sizes, out_dtype, precision, interpret_on_cpu)[0]

    def forward(lhs, kernel, a, b, scale, group_sizes):
        return _extended(lhs, kernel, a, b, scale, group_sizes, out_dtype, precision, interpret_on_cpu)

    def pulled(saved, operands, cotangent, live):
        return _gradients(precision, interpret_on_cpu, operands, saved, live, cotangent)

    def meaning(lhs, kernel, a, b, scale, group_sizes):
        wide = at_least_fp32(lhs.dtype)
        t = _rank_product(lhs, a, scale, precision, group_sizes)
        rows = jnp.concatenate([lhs, t.astype(lhs.dtype)], axis=-1)
        matrix = jnp.concatenate([kernel.astype(lhs.dtype), b.astype(lhs.dtype)], axis=-2)
        if group_sizes is None:
            out = jnp.dot(rows, matrix, precision=precision, preferred_element_type=wide)
        else:
            out = xla_products.xla_ragged_dot(rows, matrix, group_sizes, precision=precision,
                                              preferred_element_type=wide)
        return out.astype(out_dtype)

    return bind(Statement("test_an_adapted_product_holds_every_reverse_order", meaning=meaning),
                Realization(value, launch=True, forward=forward, pulled=pulled))
