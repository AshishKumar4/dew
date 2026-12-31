"""LoRA's adapted product with base/adapter `prior=` epilogue fusion (`low_rank`, ledger 1304), supporting
both dense and grouped MoE adapters, and its selector (`LOW_RANK`)."""

from __future__ import annotations

import dataclasses
import functools

import jax
import jax.numpy as jnp
from flax.typing import PrecisionLike
from jax.custom_derivatives import zero_from_primal

from dew.mesh import explicit_placement, mesh_axes, spec_axes
from dew.nn.derivatives import Realization, Statement, bind, with_gradients_formed
from dew.nn.kernels import generation, selection, xla_products
from dew.nn.kernels.gemm import gemm, gemm_t
from dew.nn.kernels.hooks import Hook, Side
from dew.nn.numerics import refuse_recipe
from dew.nn.precision import EXACT_FLOAT32, at_least_fp32
from dew.nn.precision_values import effective_precision
from dew.nn.programs import dot_arithmetic
from dew.nn.sharding import excess_axes, spec_partitions, summed_to, typed_mesh

LOW_RANK_ROW = 'ledger 1304'
"""The adapted product's fused form (docs/design/kernel-templates.md, Appendix C row 26)."""

@dataclasses.dataclass(frozen=True)
class LowRankCase:
    """An adapted projection as its selector reads it: whether the run's recipe takes it
    (`projections.recipe_takes`), its operands' dtype as the layer promotes them, whether every device
    reads them whole (`launched_whole`), and whether base `kernel` and `b` share Explicit column sharding
    with unsharded depth (`column_sharding`)."""

    quantized: bool
    dtype: jnp.dtype
    whole: bool = True
    column_sharded: bool = False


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
            'sharding', lambda case: case.whole or case.column_sharded,
            "an Explicit axis splits the contracted depth or mismatches kernel/B column sharding: "
            "the base product and the update apart partition it",
            LOW_RANK_ROW),
        selection.Requirement(
            'recipe', lambda case: not case.quantized,
            "the run's low-precision recipe takes this projection: its base product is the recipe's, the "
            "update apart", LOW_RANK_ROW)), portable=True),
    selection.Kernel('xla', (), generic=True, portable=True)))
"""An adapted projection's selector (`low_rank`'s caller, `dew.lora`, `LowRankCase`): base GEMM + rank GEMM
with co-located `plus_prior` epilogue on a GPU for a bf16 or fp32 adapter (whole or column-sharded Explicit
TP) wherever the recipe takes none of it; else its base product and its update apart."""


def column_sharding(x: jax.Array, kernel: jax.Array, a: jax.Array, b: jax.Array,
                    bias: jax.Array | None = None) -> tuple[str, ...] | None:
    """Column-sharding Explicit mesh axes shared by 2D `kernel` and `b` when depth is unsharded and `x` is
    whole over those axes (allowing per-shard base+rank GEMMs with co-located `plus_prior`), else None."""
    if kernel.ndim != 2 or a.ndim != 2 or b.ndim != 2:
        return None
    k_p, b_p = explicit_placement(jax.typeof(kernel)), explicit_placement(jax.typeof(b))
    if (k_p is None or b_p is None or k_p.spec.reduced or k_p.spec.unreduced
            or b_p.spec.reduced or b_p.spec.unreduced):
        return None
    k_parts, b_parts = spec_partitions(k_p.spec, 2), spec_partitions(b_p.spec, 2)
    col_axes = mesh_axes(k_parts[1])
    if not col_axes or k_parts[0] is not None or b_parts[0] is not None or mesh_axes(b_parts[1]) != col_axes:
        return None
    if ((a_p := explicit_placement(jax.typeof(a))) is not None
            and (a_p.spec.reduced or a_p.spec.unreduced or spec_partitions(a_p.spec, 2) != (None, None))):
        return None
    if ((x_p := explicit_placement(jax.typeof(x))) is not None
            and (x_p.spec.reduced or x_p.spec.unreduced or spec_partitions(x_p.spec, x.ndim)[-1] is not None
                 or not set(col_axes).isdisjoint(spec_axes(x_p.spec)))):
        return None
    if (bias is not None and (bias_p := explicit_placement(jax.typeof(bias))) is not None
            and (bias_p.spec.reduced or bias_p.spec.unreduced
                 or mesh_axes(spec_partitions(bias_p.spec, 1)[0]) not in ((), col_axes))):
        return None
    return col_axes


def _can_split_prior(dtype: jnp.dtype, precision: PrecisionLike, wide: jnp.dtype) -> bool:
    """Whether splitting `[lhs, t] @ [kernel; b]` into base GEMM + `plus_prior` epilogue preserves the
    declared dot arithmetic (False when the declared algorithm accumulates narrower than `wide`, e.g.
    `F16_F16_F16`, or permits imprecise accumulation)."""
    algo = dot_arithmetic(effective_precision(precision), dtype, dtype)
    return algo is None or (algo.accumulation_bits >= jnp.finfo(wide).bits and not algo.imprecise)


def low_rank(lhs: jax.Array, kernel: jax.Array, a: jax.Array, b: jax.Array, scale,
             group_sizes: jax.Array | None = None, *, out_dtype, precision: PrecisionLike = None,
             interpret_on_cpu: bool = False) -> jax.Array:
    """`lhs · kernel + scale · (lhs · a) · b`, LoRA's adapted product (ledger 1304), for both dense
    (`group_sizes=None`: `kernel [depth, width]`, `a [depth, rank]`, `b [rank, width]`) and grouped MoE
    (`group_sizes [G]`: `kernel [G, depth, width]`, `a [G, depth, rank]`, `b [G, rank, width]`): keeps the
    base GEMM at aligned depth and fuses the base sum into the rank-wide adapter GEMM's store epilogue
    (`plus_prior`) when declared dot arithmetic allows splitting (or keeps one joined contraction for
    narrow-accumulator presets like `F16_F16_F16`), running per-shard on column-sharded Explicit TP."""
    refuse_recipe("an adapter's fused product (`gemm.low_rank`)", *kernel.shape[-2:])
    scale_f32 = jnp.asarray(scale, jnp.float32)
    sizes = None if group_sizes is None else group_sizes.astype(jnp.int32)
    compute_dt = jnp.dtype(lhs.dtype)
    col_axes = None if sizes is not None else column_sharding(lhs, kernel, a, b)
    if col_axes is not None:
        col_part: str | tuple[str, ...] = col_axes[0] if len(col_axes) == 1 else col_axes
        p_col = jax.sharding.PartitionSpec(None, col_part)
        p_rep = jax.sharding.PartitionSpec()
        # Widen replicated `lhs` and `a` before `shard_map` so its transpose reduces partial gradients across
        # `col_axes` in at least fp32 before one final rounding.
        lhs_w = lhs.astype(at_least_fp32(lhs.dtype))
        a_w = a.astype(at_least_fp32(a.dtype))

        def local(l_in, k_in, a_in, b_in, s_in):
            return _low_rank(l_in, k_in, a_in, b_in, s_in, None, compute_dt, out_dtype, precision,
                             interpret_on_cpu)

        with typed_mesh(kernel):
            return jax.shard_map(
                local, in_specs=(p_rep, p_col, p_rep, p_col, p_rep), out_specs=p_col,
                axis_names=set(col_axes), check_vma=False)(lhs_w, kernel, a_w, b, scale_f32)
    return _low_rank(lhs, kernel, a, b, scale_f32, sizes, compute_dt, out_dtype, precision, interpret_on_cpu)


def plus_prior(acc: jax.Array, prior: jax.Array) -> jax.Array:
    """Add base `prior` to GEMM accumulator `acc` in `acc.dtype` before one rounding."""
    return acc + prior.astype(acc.dtype)


def prior_hook(prior: jax.Array) -> Hook:
    """Store epilogue adding row/column-aligned `prior` to a GEMM's accumulator (`plus_prior`)."""
    return Hook(plus_prior, (Side(prior, ('rows', 'columns')),))


def _rank_product(lhs: jax.Array, factor: jax.Array, scale: jax.Array, precision: PrecisionLike,
                  group_sizes: jax.Array | None = None) -> jax.Array:
    """`scale · (lhs · factor)`, summed and kept in at least fp32 (dense or grouped by `group_sizes`),
    rounded once to `lhs`'s dtype where the adapter product reads it (`_extended`)."""
    wide = at_least_fp32(lhs.dtype)
    if group_sizes is None:
        summed = jnp.dot(lhs, factor.astype(lhs.dtype), precision=precision, preferred_element_type=wide)
    else:
        summed = xla_products.xla_ragged_dot(lhs, factor.astype(lhs.dtype), group_sizes, precision=precision,
                                             preferred_element_type=wide)
    return scale.astype(wide) * summed


def _extended(lhs, kernel, a, b, scale, group_sizes, compute_dtype, out_dtype, precision, interpret_on_cpu):
    """`low_rank`'s value and its rank projection `t`, in at least fp32: base `lhs · kernel` at aligned
    depth kept in `wide` with `t · b` adding it via `plus_prior` when `_can_split_prior` holds, or one joined
    contraction `[lhs, t] @ [kernel; b]` when the declared dot arithmetic requires single accumulation."""
    lhs_c = lhs.astype(compute_dtype)
    wide = at_least_fp32(compute_dtype, out_dtype)
    t = _rank_product(lhs_c, a, scale, precision, group_sizes)
    if _can_split_prior(compute_dtype, precision, wide):
        base = gemm(lhs_c, kernel.astype(compute_dtype), group_sizes, out_dtype=wide, precision=precision,
                    summed_as=(out_dtype,), interpret_on_cpu=interpret_on_cpu)
        out = gemm(t.astype(compute_dtype), b.astype(compute_dtype), group_sizes, out_dtype=out_dtype,
                   precision=precision, epilogue=prior_hook(base), interpret_on_cpu=interpret_on_cpu)
        return out, t
    joined_lhs = jnp.concatenate([lhs_c, t.astype(compute_dtype)], axis=-1)
    joined_rhs = jnp.concatenate([kernel.astype(compute_dtype), b.astype(compute_dtype)], axis=-2)
    out = gemm(joined_lhs, joined_rhs, group_sizes, out_dtype=out_dtype, precision=precision,
               interpret_on_cpu=interpret_on_cpu)
    return out, t


def _gradients(compute_dtype, precision, interpret_on_cpu, operands, t, live, cotangent) -> tuple:
    """The adapted product's first reverse order (`_launched`'s `pulled`): each live operand's cotangent
    (`live`, their positions), the others never formed (a frozen kernel's gradient never computed), `t` the
    forward's appended operand (`_extended`)."""
    lhs, kernel, a, b, scale, group_sizes = operands
    lhs_c = lhs.astype(compute_dtype)
    wants_lhs, wants_kernel, wants_a, wants_b, wants_scale = (index in live for index in range(5))
    work = jnp.promote_types(cotangent.dtype, compute_dtype)
    dy = cotangent.astype(work)
    wide = at_least_fp32(compute_dtype)
    matrix = b.astype(compute_dtype).astype(work)
    at_work = _kept(precision) if jnp.dtype(work).itemsize >= 4 else precision
    if group_sizes is None:
        through = xla_products.xla_dot(dy, matrix, transposed=True, precision=at_work,
                                       preferred_element_type=wide)
    else:
        through = xla_products.xla_ragged_dot(dy, matrix, group_sizes, precision=at_work,
                                              preferred_element_type=wide, transposed=True)
    scaled = scale.astype(wide) * through
    d_lhs = d_kernel = d_a = d_b = d_scale = None
    narrow = jnp.dtype(work).itemsize < 4
    held = None
    if work == jnp.float16 and wants_lhs:
        size, limits = jnp.abs(scaled), jnp.finfo(work)
        held = jnp.all((size == 0) | ((size <= limits.max) & (size >= limits.tiny)))
    if wants_lhs:
        adapter_matrix = a.astype(compute_dtype)
        kernel_w = kernel.astype(compute_dtype).astype(work)
        split_lhs = _can_split_prior(work, at_work, wide)

        def update_lhs(dtype):
            wide_operands = jnp.dtype(dtype).itemsize >= 4
            p_ad = _kept(precision) if wide_operands else precision
            if split_lhs:
                return gemm(scaled.astype(dtype), adapter_matrix.astype(dtype), group_sizes,
                            transpose_rhs=True, out_dtype=lhs.dtype, precision=p_ad,
                            epilogue=prior_epilogue, interpret_on_cpu=interpret_on_cpu)
            j_lhs = jnp.concatenate([dy.astype(dtype), scaled.astype(dtype)], axis=-1)
            j_rhs = jnp.concatenate([kernel.astype(compute_dtype).astype(dtype),
                                     adapter_matrix.astype(dtype)], axis=-1)
            return gemm(j_lhs, j_rhs, group_sizes, transpose_rhs=True, out_dtype=lhs.dtype,
                        precision=p_ad, interpret_on_cpu=interpret_on_cpu)

        if split_lhs:
            d_lhs_base = gemm(dy, kernel_w, group_sizes, transpose_rhs=True, out_dtype=wide,
                              precision=at_work, summed_as=(compute_dtype,),
                              interpret_on_cpu=interpret_on_cpu)
            prior_epilogue = prior_hook(d_lhs_base)
        d_lhs = (update_lhs(work) if held is None
                 else jax.lax.cond(held, lambda: update_lhs(work), lambda: update_lhs(wide)))

    def formed_in(operand):
        summed = excess_axes(dy, operand) or excess_axes(lhs, operand)
        return jnp.promote_types(wide, operand.dtype) if summed else operand.dtype

    if wants_kernel:
        d_kernel = gemm_t(lhs_c.astype(work), dy, group_sizes, out_dtype=formed_in(kernel),
                          precision=at_work, interpret_on_cpu=interpret_on_cpu, derived=True)
        d_kernel = d_kernel[0] if group_sizes is None else d_kernel
    kept = _kept(precision)

    def factor(left, right, dtype, at, operand):
        if group_sizes is None:
            return jnp.dot(left.T.astype(dtype), right.astype(dtype), precision=at,
                           preferred_element_type=wide)
        return gemm_t(left.astype(dtype), right.astype(dtype), group_sizes,
                      out_dtype=formed_in(operand), precision=at,
                      interpret_on_cpu=interpret_on_cpu, derived=True)

    if wants_a:
        d_a = factor(lhs_c, scaled, wide, kept, a)
    if wants_b:
        rank = t.astype(compute_dtype)
        d_b = factor(rank, dy, work, precision, b) if narrow else factor(rank, dy, wide, kept, b)
    if wants_scale:
        d_scale = jnp.sum(through * _rank_product(lhs_c, a, jnp.ones((), wide), precision, group_sizes))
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


def _low_rank(lhs, kernel, a, b, scale, group_sizes, compute_dtype, out_dtype, precision, interpret_on_cpu):
    return _launched(jnp.dtype(compute_dtype), jnp.dtype(out_dtype), precision, interpret_on_cpu)(
        lhs, kernel, a, b, scale, group_sizes)


@functools.cache
def _launched(compute_dtype, out_dtype, precision: PrecisionLike, interpret_on_cpu: bool):
    """The adapted product at its statics, bound by its meaning (`derivatives.bind`'s launch): its value the
    fused launch's (`_extended`), its first reverse order its own (`_gradients`, reading the forward's `t`),
    every other derivative, forward mode's among them (a target's JVP through an adapted layer), XLA's of its
    meaning, matching the declared dot arithmetic."""
    def value(lhs, kernel, a, b, scale, group_sizes):
        return _extended(lhs, kernel, a, b, scale, group_sizes, compute_dtype, out_dtype, precision,
                         interpret_on_cpu)[0]

    def forward(lhs, kernel, a, b, scale, group_sizes):
        return _extended(lhs, kernel, a, b, scale, group_sizes, compute_dtype, out_dtype, precision,
                         interpret_on_cpu)

    def pulled(saved, operands, cotangent, live):
        return _gradients(compute_dtype, precision, interpret_on_cpu, operands, saved, live, cotangent)

    def meaning(lhs, kernel, a, b, scale, group_sizes):
        lhs_c = lhs.astype(compute_dtype)
        wide = at_least_fp32(compute_dtype)
        t = _rank_product(lhs_c, a, scale, precision, group_sizes)
        if _can_split_prior(compute_dtype, precision, wide):
            if group_sizes is None:
                base = jnp.dot(lhs_c, kernel.astype(compute_dtype), precision=precision,
                               preferred_element_type=wide)
                delta = jnp.dot(t.astype(compute_dtype), b.astype(compute_dtype), precision=precision,
                                preferred_element_type=wide)
            else:
                base = xla_products.xla_ragged_dot(lhs_c, kernel.astype(compute_dtype), group_sizes,
                                                   precision=precision, preferred_element_type=wide)
                delta = xla_products.xla_ragged_dot(t.astype(compute_dtype), b.astype(compute_dtype),
                                                    group_sizes, precision=precision,
                                                    preferred_element_type=wide)
            return (base + delta).astype(out_dtype)
        joined_lhs = jnp.concatenate([lhs_c, t.astype(compute_dtype)], axis=-1)
        joined_rhs = jnp.concatenate([kernel.astype(compute_dtype), b.astype(compute_dtype)], axis=-2)
        if group_sizes is None:
            return xla_products.xla_dot(joined_lhs, joined_rhs, precision=precision,
                                        preferred_element_type=wide).astype(out_dtype)
        return xla_products.xla_ragged_dot(joined_lhs, joined_rhs, group_sizes, precision=precision,
                                           preferred_element_type=wide).astype(out_dtype)

    return bind(Statement("test_an_adapted_product_holds_every_reverse_order", meaning=meaning),
                Realization(value, launch=True, forward=forward, pulled=pulled))
