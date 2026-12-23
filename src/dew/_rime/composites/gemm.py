"""Dense GEMM, MoE grouped GEMM/TGMM, split-K GEMV, and fused Linear-CE `rime.*` composites."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax

from .common import (
    CompositeOut,
    _dtype_from_tag,
    _dtype_tag,
    _emit,
    _gelu_tanh_f32,
    _silu_f32,
    _take_optional,
)
from .rows import _quantize_blocks_f32


def _is_swiglu_epilogue(epilogue: str) -> bool:
    return epilogue in ("swiglu", "swiglu_packed")


def _is_geglu_epilogue(epilogue: str) -> bool:
    return epilogue in ("geglu", "geglu_packed")


def _has_bias_epilogue(epilogue: str) -> bool:
    return epilogue in ("bias", "bias_residual", "bias_residual_add")


def _has_residual_epilogue(epilogue: str) -> bool:
    return epilogue in ("residual", "residual_add", "bias_residual", "bias_residual_add")


def _apply_gemm_epilogue_f32(acc: jax.Array, epilogue: str, bias: jax.Array | None,
                             residual: jax.Array | None, out_dtype: jnp.dtype,
                             round_pre_act: bool = False) -> jax.Array:
    """Apply Stage 4 GEMM/GEMV epilogue in f32 (before final cast or block-quant)."""
    y = acc.astype(jnp.float32)
    if _is_swiglu_epilogue(epilogue):
        half = y.shape[-1] // 2
        gate, up = y[..., :half], y[..., half:]
        if round_pre_act:
            gate = gate.astype(out_dtype).astype(jnp.float32)
            up = up.astype(out_dtype).astype(jnp.float32)
            act = _silu_f32(gate).astype(out_dtype).astype(jnp.float32)
            y = act * up
        else:
            y = _silu_f32(gate) * up
    elif _is_geglu_epilogue(epilogue):
        half = y.shape[-1] // 2
        gate, up = y[..., :half], y[..., half:]
        if round_pre_act:
            gate = gate.astype(out_dtype).astype(jnp.float32)
            up = up.astype(out_dtype).astype(jnp.float32)
            act = _gelu_tanh_f32(gate).astype(out_dtype).astype(jnp.float32)
            y = act * up
        else:
            y = _gelu_tanh_f32(gate) * up
    else:
        if bias is not None:
            y = y + bias.astype(jnp.float32)
        if epilogue == "silu":
            y = _silu_f32(y)
        elif epilogue == "gelu":
            y = _gelu_tanh_f32(y)
        elif epilogue in ("relu_sq", "relusq"):
            r = jnp.maximum(y, jnp.float32(0.0))
            y = r * r
        elif epilogue in (
            "bias", "bias_residual", "bias_residual_add",
            "residual", "residual_add", "plain", "none",
        ):
            pass
        else:
            raise ValueError(f"Unsupported GEMM epilogue: {epilogue!r}")
    if residual is not None:
        y = y + residual.astype(jnp.float32)
    return y


def _apply_gemm_epilogue(acc: jax.Array, epilogue: str, bias: jax.Array | None,
                         residual: jax.Array | None, out_dtype: jnp.dtype,
                         round_pre_act: bool = False) -> jax.Array:
    return _apply_gemm_epilogue_f32(acc, epilogue, bias, residual, out_dtype, round_pre_act).astype(out_dtype)


_E2M1_LUT: tuple[float, ...] = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)


def _untile_scales_32x4(scales: jax.Array, rows: int, k_blocks: int) -> jax.Array:
    """Invert Blackwell 128×4 scale tiling to `[..., rows, k_blocks]`."""
    if scales.ndim == 2 or (scales.ndim == 3 and scales.shape[-1] == k_blocks):
        return scales
    if scales.ndim == 4 and scales.shape[-2:] == (32, 16):
        rt, kt = scales.shape[:2]
        return (scales.reshape(rt, kt, 32, 4, 4).transpose(0, 3, 2, 1, 4)
                .reshape(rt * 128, kt * 4)[:rows, :k_blocks])
    bsz, rt, kt = scales.shape[:3]
    return (scales.reshape(bsz, rt, kt, 32, 4, 4).transpose(0, 1, 4, 3, 2, 5)
            .reshape(bsz, rt * 128, kt * 4)[:, :rows, :k_blocks])


def _dequantize_gemm_operand(x: jax.Array, scales: jax.Array, scale_mode: str) -> jax.Array:
    """Dequantize a block-scaled or step-scaled GEMM operand (`[M, K]` or `[G, N, K]`) to FP32."""
    if scale_mode in ("step_scales_1x128", "step128"):
        xf = x.astype(jnp.float32)
        sf = scales.astype(jnp.float32)
        if sf.ndim == 2 and sf.shape[0] == xf.shape[-1] // 128 and sf.shape[1] == xf.shape[0]:
            sf = sf.T
        blocks = xf.reshape(*xf.shape[:-1], xf.shape[-1] // 128, 128)
        return (blocks * sf[..., None]).reshape(xf.shape)
    if scale_mode in ("mxfp8", "block_scaled_mxfp8"):
        xf = x.astype(jnp.float32)
        rows, cols = xf.shape[-2], xf.shape[-1]
        sb = _untile_scales_32x4(lax.bitcast_convert_type(scales, jnp.uint8), rows, cols // 32)
        s_u32 = sb.astype(jnp.uint32)
        sf = jnp.where(
            s_u32 == jnp.uint32(0xFF), jnp.float32(jnp.nan),
            jnp.where(s_u32 == jnp.uint32(0), jnp.float32(2.0 ** -127),
                      lax.bitcast_convert_type(s_u32 << jnp.uint32(23), jnp.float32)),
        )
        return (xf.reshape(*xf.shape[:-1], cols // 32, 32) * sf[..., None]).reshape(xf.shape)
    if scale_mode in ("nvfp4", "block_scaled_nvfp4"):
        raw = lax.bitcast_convert_type(x, jnp.uint8)
        lut = jnp.asarray(_E2M1_LUT, dtype=jnp.float32)
        lo = lut[raw & jnp.uint8(0x0F)]
        hi = lut[(raw >> jnp.uint8(4)) & jnp.uint8(0x0F)]
        xf = jnp.stack([lo, hi], axis=-1).reshape(*raw.shape[:-1], raw.shape[-1] * 2)
        rows, cols = xf.shape[-2], xf.shape[-1]
        sb = _untile_scales_32x4(lax.bitcast_convert_type(scales, jnp.uint8), rows, cols // 16)
        sf = lax.bitcast_convert_type(sb, jnp.float8_e4m3fn).astype(jnp.float32)
        return (xf.reshape(*xf.shape[:-1], cols // 16, 16) * sf[..., None]).reshape(xf.shape)
    raise ValueError(f"Unsupported GEMM scale_mode: {scale_mode!r}")


def _prepare_gemm_inputs(
    a: jax.Array, b: jax.Array, operands: tuple[jax.Array, ...], extra_start: int, *,
    epilogue: str, scale_mode: str, gather_mode: str, accumulate: bool,
    output_dtype: str | None,
) -> tuple[jax.Array, jax.Array, jax.Array | None, jax.Array | None, jax.Array | None, jnp.dtype]:
    out_dt = (_dtype_from_tag(output_dtype) if output_dtype is not None
              else (jnp.dtype(jnp.float32) if a.dtype == jnp.uint8 else a.dtype))
    has_scales = scale_mode != "none"
    (a_scales, b_scales, gather_idx, bias, residual, accum), _ = _take_optional(
        operands, extra_start, has_scales, has_scales, gather_mode in ("rows", "gathered_rows"),
        _has_bias_epilogue(epilogue), _has_residual_epilogue(epilogue), accumulate)
    if has_scales and a_scales is not None and b_scales is not None:
        a = _dequantize_gemm_operand(a, a_scales, scale_mode)
        b = _dequantize_gemm_operand(b, b_scales, scale_mode)
    a_eff = a[gather_idx] if gather_idx is not None else a
    return a_eff, b, bias, residual, accum, out_dt


def _side_count(program: str | None) -> int:
    """The side operands a program reads (`;s` items of its canonical text)."""
    return 0 if program is None else sum(statement.startswith("s ") for statement in program.split(";"))


def _programs_operands(operands: tuple[jax.Array, ...], hook: str | None, prologue_a: str | None,
                       prologue_b: str | None, first: bool, scatter: bool = False
                       ) -> tuple[tuple[jax.Array, ...], tuple[jax.Array, ...], tuple[jax.Array, ...],
                                  jax.Array | None, jax.Array | None]:
    """The operands past a GEMM's own the kernel reads after them, in their order: the epilogue program's
    sides, A's, B's (`dew._rime.hooks`), then a bank's `first` and the rows' `scatter` (`grouped_gmm`)."""
    counts = (_side_count(hook), _side_count(prologue_a), _side_count(prologue_b))
    tail = len(operands) - sum(counts) - int(first) - int(scatter)
    split, at = [], tail
    for count in counts:
        split.append(operands[at:at + count])
        at += count
    bank_first = operands[at] if first else None
    return split[0], split[1], split[2], bank_first, operands[at + int(first)] if scatter else None


def _read_through(matrix: jax.Array, program: str | None, sides: tuple[jax.Array, ...],
                  groups: jax.Array | None = None) -> jax.Array:
    """`matrix` (`[rows, K]`) read through its operand's program at each element (`dew._rime.hooks.apply`),
    as the product multiplies it: of the program's output type, zero past K never arises here."""
    if program is None:
        return matrix
    from dew._rime import hooks

    # A grouped matrix `[G, rows, K]` reads each group's at its group's place.
    lead = (1,) * (matrix.ndim - 2)
    rows = jnp.arange(matrix.shape[-2], dtype=jnp.int32).reshape(*lead, -1, 1)
    cols = jnp.arange(matrix.shape[-1], dtype=jnp.int32).reshape(*lead, 1, -1)
    if matrix.ndim == 3:
        groups = jnp.arange(matrix.shape[0], dtype=jnp.int32)[:, None, None]
    (made,) = hooks.apply(program, [matrix], sides, rows=rows, cols=cols, groups=groups)
    return made.astype(_program_type(program))


def _program_type(program: str) -> jnp.dtype:
    """The type a program's first output is stored as."""
    from dew._rime import hooks

    first = next(statement for statement in program.split(";") if statement.startswith("o "))
    return jnp.dtype(hooks._JNP_TYPES[first.split(" ")[2]])


def _epilogue_through(acc: jax.Array, epilogue: str, program: str, sides: tuple[jax.Array, ...],
                      accum: jax.Array | None, groups: jax.Array | None = None) -> tuple[jax.Array, ...]:
    """The output and further outputs of an epilogue program at each of `acc`'s elements: its lanes the
    accumulator, or a gated pair's halves; the initial accumulator added to the first after it."""
    from dew._rime import hooks

    half = acc.shape[-1] // 2
    gated = _is_swiglu_epilogue(epilogue) or _is_geglu_epilogue(epilogue)
    lanes = [acc[..., :half], acc[..., half:]] if gated else [acc]
    rows = jnp.arange(lanes[0].shape[0], dtype=jnp.int32)[:, None]
    cols = jnp.arange(lanes[0].shape[1], dtype=jnp.int32)[None, :]
    made = hooks.apply(program, lanes, sides, rows=rows, cols=cols, groups=groups)
    if accum is not None:
        made[0] = made[0] + accum.astype(jnp.float32)
    stored = [statement.split(" ")[2] for statement in program.split(";") if statement.startswith("o ")]
    return tuple(value.astype(hooks._JNP_TYPES[dtype]) for value, dtype in zip(made, stored, strict=True))


def _gemm_decomp(*operands: jax.Array, epilogue: str, scale_mode: str, gather_mode: str,
                 accumulate: bool, tiled_scales: bool, persistent: bool, uses_clc: bool,
                 uses_pdl: bool, accurate: bool, round_pre_act: bool = False,
                 b_layout: str = "nk", output_dtype: str | None = None,
                 out_tensor_scale: float | None = None, hook: str | None = None,
                 prologue_a: str | None = None, prologue_b: str | None = None) -> CompositeOut:
    del persistent, uses_clc, uses_pdl, accurate
    e_sides, a_sides, b_sides, _, _ = _programs_operands(operands, hook, prologue_a, prologue_b, first=False)
    a_eff, b, bias, residual, accum, out_dt = _prepare_gemm_inputs(
        operands[0], operands[1], operands, 2, epilogue=epilogue, scale_mode=scale_mode,
        gather_mode=gather_mode, accumulate=accumulate, output_dtype=output_dtype)
    a_eff = _read_through(a_eff, prologue_a, a_sides)
    b_rows = _read_through(b.T if b_layout == "kn" else b, prologue_b, b_sides)
    acc = lax.dot_general(a_eff, b_rows, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32)
    if hook is not None:
        made = _epilogue_through(acc, epilogue, hook, e_sides, accum)
        return made[0] if len(made) == 1 else made
    if accum is not None:
        acc = acc + accum.astype(jnp.float32)
    y_f32 = _apply_gemm_epilogue_f32(acc, epilogue, bias, residual, out_dt, round_pre_act=round_pre_act)
    if output_dtype in ("mxfp8", "nvfp4"):
        return _quantize_blocks_f32(
            y_f32, format=output_dtype, tensor_scale=out_tensor_scale, tiled_scales=tiled_scales,
        )
    return y_f32.astype(out_dt)


def _normalize_gemm_scale_operands(
    a: jax.Array, b: jax.Array, extra: tuple[jax.Array, ...], scale_mode: str,
) -> tuple[jax.Array, jax.Array, tuple[jax.Array, ...]]:
    """Bitcast block-scale inputs (`float8_e8m0fnu`, `float4_e2m1fn`) to `uint8` (0-cost view)."""
    if scale_mode in ("nvfp4", "block_scaled_nvfp4"):
        if a.dtype == jnp.float4_e2m1fn:
            a = lax.bitcast_convert_type(a.reshape(*a.shape[:-1], -1, 2), jnp.uint8)
        if b.dtype == jnp.float4_e2m1fn:
            b = lax.bitcast_convert_type(b.reshape(*b.shape[:-1], -1, 2), jnp.uint8)
    if scale_mode in ("mxfp8", "block_scaled_mxfp8", "nvfp4", "block_scaled_nvfp4") and len(extra) >= 2:
        a_s, b_s = extra[0], extra[1]
        if a_s.dtype != jnp.uint8 and jnp.dtype(a_s.dtype).itemsize == 1:
            a_s = lax.bitcast_convert_type(a_s, jnp.uint8)
        if b_s.dtype != jnp.uint8 and jnp.dtype(b_s.dtype).itemsize == 1:
            b_s = lax.bitcast_convert_type(b_s, jnp.uint8)
        extra = (a_s, b_s, *extra[2:])
    return a, b, extra


def gemm(a: jax.Array, b: jax.Array, *extra: jax.Array, epilogue: str = "plain",
         scale_mode: str = "none", gather_mode: str = "none", accumulate: bool = False,
         tiled_scales: bool = False, persistent: bool = True, uses_clc: bool = False,
         uses_pdl: bool = False, accurate: bool = False, round_pre_act: bool = False,
         b_layout: str = "nk", output_dtype: jnp.dtype | str | None = None,
         out_tensor_scale: float | None = None, hook: str | None = None, prologue_a: str | None = None,
         prologue_b: str | None = None) -> CompositeOut:
    """Emit `rime.gemm` for `A[M, K] @ B[N, K]^T` (`b_layout='nk'`) or `A[M, K] @ B[K, N]` (`'kn'`): its
    element programs (`dew._rime.hooks.program`'s canonical texts) `hook` at each element of its output, its
    further outputs its results past the first, and `prologue_a`/`prologue_b` at each element of A or B, which
    lie as their own types; each program's sides its operands after the product's own, in that order."""
    if b_layout not in ("nk", "kn"):
        raise ValueError(f"Unsupported b_layout: {b_layout!r} (expected 'nk' or 'kn')")
    a, b, extra = _normalize_gemm_scale_operands(a, b, extra, scale_mode)
    out_tag = (output_dtype if isinstance(output_dtype, str)
               else (_dtype_tag(output_dtype) if output_dtype is not None else None))
    return _emit(
        "rime.gemm", _gemm_decomp, a, b, *extra,
        epilogue=epilogue, scale_mode=scale_mode, gather_mode=gather_mode, accumulate=accumulate,
        tiled_scales=tiled_scales, persistent=persistent, uses_clc=uses_clc, uses_pdl=uses_pdl,
        accurate=accurate, round_pre_act=(True if round_pre_act else None),
        b_layout=("kn" if b_layout == "kn" else None), output_dtype=out_tag,
        out_tensor_scale=(float(out_tensor_scale)
                          if (out_tag == "nvfp4" and out_tensor_scale is not None) else None),
        hook=hook, prologue_a=prologue_a, prologue_b=prologue_b,
    )


def _ragged_out_sharding(
    a: jax.Array, w: jax.Array, sizes: jax.Array, *, w_col_axis: int = 1,
) -> jax.sharding.NamedSharding | None:
    """Derive `lax.ragged_dot` `out_sharding` on an Explicit mesh (JAX does not infer it)."""
    shardings = [jax.typeof(arr).sharding for arr in (a, w, sizes)]
    named = [s for s in shardings if isinstance(s, jax.sharding.NamedSharding) and s.mesh.explicit_axes]
    if named:
        mesh = named[0].mesh
    else:
        mesh = jax.sharding.get_abstract_mesh()
        if mesh.empty or not mesh.explicit_axes:
            return None
    a_sh, w_sh = shardings[0], shardings[1]
    row_ax = (a_sh.spec[0] if isinstance(a_sh, jax.sharding.NamedSharding) and len(a_sh.spec) > 0
              else None)
    col_ax = (w_sh.spec[w_col_axis]
              if isinstance(w_sh, jax.sharding.NamedSharding) and len(w_sh.spec) > w_col_axis
              else None)
    if col_ax is not None and row_ax is not None:
        used = {row_ax} if isinstance(row_ax, str) else set(row_ax)
        if isinstance(col_ax, str):
            col_ax = None if col_ax in used else col_ax
        else:
            kept = tuple(ax for ax in col_ax if ax not in used)
            col_ax = kept[0] if len(kept) == 1 else (kept or None)
    return jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(row_ax, col_ax))


def _row_groups(offsets: jax.Array, rows: int) -> tuple[jax.Array, jax.Array]:
    """Each of `rows` rows' group under half-open bounds (`offsets[g] <= row < offsets[g + 1]`), a valid
    index for every row, and whether a group holds it: a row before the first bound or past the last is
    none's, as the native kernels never read it."""
    row_ids = jnp.arange(rows, dtype=jnp.int32)
    found = jnp.searchsorted(offsets[1:], row_ids, side="right")
    routed = (row_ids >= offsets[0]) & (found < offsets.shape[0] - 1)
    return jnp.minimum(found, offsets.shape[0] - 2), routed


def _grouped_gmm_decomp(*operands: jax.Array, epilogue: str, scale_mode: str, gather_mode: str,
                        accumulate: bool, tiled_scales: bool, persistent: bool, uses_clc: bool,
                        uses_pdl: bool, accurate: bool, round_pre_act: bool = False,
                        b_layout: str = "nk", output_dtype: str | None = None, hook: str | None = None,
                        prologue_a: str | None = None, prologue_b: str | None = None,
                        first: bool = False, scatter: bool = False) -> CompositeOut:
    del tiled_scales, persistent, uses_clc, uses_pdl, accurate
    offsets = operands[2]
    e_sides, a_sides, b_sides, bank_first, rows_at = _programs_operands(
        operands, hook, prologue_a, prologue_b, first, scatter)
    a_eff, w, bias, residual, accum, out_dt = _prepare_gemm_inputs(
        operands[0], operands[1], operands, 3, epilogue=epilogue, scale_mode=scale_mode,
        gather_mode=gather_mode, accumulate=accumulate, output_dtype=output_dtype)
    groups = offsets.shape[0] - 1
    if accum is not None and rows_at is not None:
        # The output a scattered row accumulates into lies where it lands.
        accum = accum[rows_at]
    if bank_first is not None:
        # A bank's matrices from `first` on: group `g` multiplies matrix `first + g`, with its own bias.
        w = lax.dynamic_slice_in_dim(w, bank_first[0], groups, axis=0)
        bias = None if bias is None else lax.dynamic_slice_in_dim(bias, bank_first[0], groups, axis=0)
    group_ids, routed = _row_groups(offsets, a_eff.shape[0])
    a_eff = _read_through(a_eff, prologue_a, a_sides, group_ids[:, None])
    # Each group's matrix as `[N, K]` rows, as a program reads them (`_read_through`), whichever way it lies.
    w = _read_through(jnp.swapaxes(w, 1, 2) if b_layout == "kn" else w, prologue_b, b_sides)

    sizes = jnp.diff(offsets).astype(jnp.int32)
    acc = lax.ragged_dot(
        a_eff, jnp.swapaxes(w, 1, 2), sizes,
        preferred_element_type=jnp.float32,
        out_sharding=_ragged_out_sharding(a_eff, w, sizes, w_col_axis=1),
    )
    if hook is not None:
        made = _epilogue_through(acc, epilogue, hook, e_sides, accum, group_ids[:, None])
        # A row outside every group runs no program: its output is the one it accumulates into, or zero, and
        # each further output zero, as the kernel writes them.
        outside = [jnp.zeros((), value.dtype) for value in made]
        if accum is not None:
            outside[0] = accum.astype(made[0].dtype)
        pairs = zip(made, outside, strict=True)
        made = tuple(jnp.where(routed[:, None], value, rest) for value, rest in pairs)
        made = _scattered(made, rows_at)
        return made[0] if len(made) == 1 else made
    if bias is not None:
        bias = jnp.where(routed[:, None], bias[group_ids], jnp.zeros((), bias.dtype))
    if accum is not None:
        acc = acc + accum.astype(jnp.float32)
    made = _apply_gemm_epilogue(acc, epilogue, bias, residual, out_dt, round_pre_act=round_pre_act)
    if rows_at is None:
        return made
    (made,) = _scattered((made,), rows_at)
    return made


def _scattered(outputs: tuple[jax.Array, ...], rows_at: jax.Array | None) -> tuple[jax.Array, ...]:
    """`outputs`, each product row `r` at row `rows_at[r]` (`grouped_gmm`'s `scatter`, a permutation), as the
    kernel stores them."""
    if rows_at is None:
        return outputs
    return tuple(jnp.zeros_like(value).at[rows_at].set(value, unique_indices=True) for value in outputs)


def grouped_gmm(a: jax.Array, w: jax.Array, group_offsets: jax.Array, *extra: jax.Array,
                epilogue: str = "plain", scale_mode: str = "none", gather_mode: str = "none",
                accumulate: bool = False, tiled_scales: bool = False, persistent: bool = True,
                uses_clc: bool = False, uses_pdl: bool = False, accurate: bool = False,
                round_pre_act: bool = False, b_layout: str = "nk",
                output_dtype: jnp.dtype | None = None, hook: str | None = None, prologue_a: str | None = None,
                prologue_b: str | None = None, first: jax.Array | None = None,
                scatter: jax.Array | None = None) -> CompositeOut:
    """Emit `rime.grouped_gmm` over `W[G, N, K]` (`b_layout='nk'`) or `W[G, K, N]` (`'kn'`): its element
    programs as `gemm`'s; where `first` (an `int32[1]`) is given, `W` a bank whose matrix `first + g` group
    `g` multiplies; where `scatter` (an `int32[rows]` permutation) is given, the product's row `r` at the
    output's row `scatter[r]`, every output alike; both after every other operand, in that order."""
    if b_layout not in ("nk", "kn"):
        raise ValueError(f"Unsupported b_layout: {b_layout!r} (expected 'nk' or 'kn')")
    a, w, extra = _normalize_gemm_scale_operands(a, w, extra, scale_mode)
    return _emit(
        "rime.grouped_gmm", _grouped_gmm_decomp, a, w, group_offsets, *extra,
        *(() if first is None else (jnp.asarray(first, jnp.int32).reshape(1),)),
        *(() if scatter is None else (jnp.asarray(scatter, jnp.int32),)),
        epilogue=epilogue, scale_mode=scale_mode, gather_mode=gather_mode, accumulate=accumulate,
        tiled_scales=tiled_scales, persistent=persistent, uses_clc=uses_clc, uses_pdl=uses_pdl,
        accurate=accurate, round_pre_act=(True if round_pre_act else None),
        b_layout=("kn" if b_layout == "kn" else None),
        output_dtype=_dtype_tag(output_dtype) if output_dtype is not None else None,
        hook=hook, prologue_a=prologue_a, prologue_b=prologue_b, first=True if first is not None else None,
        scatter=True if scatter is not None else None)


def _grouped_tgmm_decomp(*operands: jax.Array, gather_mode: str, accumulate: bool,
                         uses_pdl: bool, accurate: bool, output_dtype: str | None = None) -> jax.Array:
    del uses_pdl, accurate
    a, b, offsets = operands[0], operands[1], operands[2]
    out_dt = _dtype_from_tag(output_dtype) if output_dtype is not None else a.dtype
    (gather_idx, accum), _ = _take_optional(
        operands, 3, gather_mode == "gathered_steps", accumulate)
    b_eff = b[gather_idx] if gather_idx is not None else b
    groups = offsets.shape[0] - 1
    group_ids, routed = _row_groups(offsets, a.shape[0])
    # Weight gradient: dW[g, n, k] = sum_{m in g} A[m, n] * B_eff[m, k], no row outside every group read.
    def group_grad(g: jax.Array) -> jax.Array:
        mask = ((group_ids == g) & routed).astype(jnp.float32)[:, None]
        am = a.astype(jnp.float32) * mask
        return lax.dot_general(am, b_eff.astype(jnp.float32), (((0,), (0,)), ((), ())))

    dw = jax.vmap(group_grad)(jnp.arange(groups, dtype=jnp.int32))
    if accum is not None:
        dw = dw + accum.astype(jnp.float32)
    return dw.astype(out_dt)


def grouped_tgmm(a: jax.Array, b: jax.Array, group_offsets: jax.Array, *extra: jax.Array,
                 gather_mode: str = "none", accumulate: bool = False, uses_pdl: bool = False,
                 accurate: bool = False, output_dtype: jnp.dtype | None = None) -> jax.Array:
    """Emit `rime.grouped_tgmm` expert weight-gradient GEMM `[G, N, K]`."""
    return _emit("rime.grouped_tgmm", _grouped_tgmm_decomp, a, b, group_offsets, *extra,
                 gather_mode=gather_mode, accumulate=accumulate, uses_pdl=uses_pdl,
                 accurate=accurate,
                 output_dtype=_dtype_tag(output_dtype) if output_dtype is not None else None)


def _splitk_gemv_decomp(*operands: jax.Array, epilogue: str, routed: bool, accumulate: bool,
                        round_pre_act: bool, requested_splits: int, uses_pdl: bool,
                        accurate: bool, output_dtype: str | None = None) -> jax.Array:
    del uses_pdl, accurate
    x, w = operands[0], operands[1]
    out_dt = _dtype_from_tag(output_dtype) if output_dtype is not None else x.dtype
    paired = _is_swiglu_epilogue(epilogue) or _is_geglu_epilogue(epilogue)
    (routes, raw_bias, residual, accum), _ = _take_optional(
        operands, 2, routed, requested_splits <= 1 and _has_bias_epilogue(epilogue),
        requested_splits <= 1 and _has_residual_epilogue(epilogue), requested_splits <= 1 and accumulate)
    if routes is not None:
        m_out = routes.shape[0]
        slots = m_out // x.shape[0]
        x_exp = jnp.repeat(x, slots, axis=0)
        valid = (routes >= 0) & (routes < w.shape[0])
        safe_r = jnp.where(valid, routes, jnp.int32(0))
        w_sel = w[safe_r]  # [M_out, N, K]
        acc = jnp.einsum("mk,mnk->mn", x_exp.astype(jnp.float32), w_sel.astype(jnp.float32))
        acc = jnp.where(valid[:, None], acc, jnp.float32(0.0))
    else:
        valid = None
        safe_r = None
        acc = lax.dot_general(x, w, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32)

    if requested_splits > 1:
        splits = requested_splits
        if paired:
            half = acc.shape[1] // 2
            full = jnp.zeros((acc.shape[0], splits, 2, half), dtype=jnp.float32)
            return full.at[:, 0, 0, :].set(acc[:, :half]).at[:, 0, 1, :].set(acc[:, half:])
        full = jnp.zeros((acc.shape[0], splits, acc.shape[1]), dtype=jnp.float32)
        return full.at[:, 0, :].set(acc)

    bias = None
    if raw_bias is not None:
        if routed and safe_r is not None and valid is not None and raw_bias.ndim == 2:
            bias = jnp.where(valid[:, None], raw_bias[safe_r], jnp.float32(0.0))
        else:
            bias = raw_bias
    if accum is not None:
        acc = acc + accum.astype(jnp.float32)
    return _apply_gemm_epilogue(acc, epilogue, bias, residual, out_dt, round_pre_act=round_pre_act)


def splitk_gemv(x: jax.Array, w: jax.Array, *extra: jax.Array, epilogue: str = "plain",
                routed: bool = False, accumulate: bool = False, round_pre_act: bool = False,
                requested_splits: int = 1, uses_pdl: bool = False, accurate: bool = False,
                output_dtype: jnp.dtype | None = None) -> jax.Array:
    """Emit `rime.splitk_gemv` for skinny-M dense `[N, K]` or routed `[E, N, K]` decode."""
    return _emit(
        "rime.splitk_gemv", _splitk_gemv_decomp, x, w, *extra,
        epilogue=epilogue, routed=routed, accumulate=accumulate, round_pre_act=round_pre_act,
        requested_splits=requested_splits, uses_pdl=uses_pdl, accurate=accurate,
        output_dtype=_dtype_tag(output_dtype) if output_dtype is not None else None)


def _splitk_gemv_merge_decomp(*operands: jax.Array, epilogue: str, routed: bool, accumulate: bool,
                              round_pre_act: bool, uses_pdl: bool, accurate: bool,
                              output_dtype: str, io_dtype: str | None = None,
                              groups: int | None = None) -> jax.Array:
    del uses_pdl, accurate, io_dtype, groups
    partials = operands[0]
    out_dt = _dtype_from_tag(output_dtype)
    paired = _is_swiglu_epilogue(epilogue) or _is_geglu_epilogue(epilogue)
    summed = jnp.sum(partials.astype(jnp.float32), axis=1)
    acc = jnp.concatenate([summed[:, 0, :], summed[:, 1, :]], axis=-1) if paired else summed
    has_bias = _has_bias_epilogue(epilogue)
    (routes, raw_bias, residual, accum), _ = _take_optional(
        operands, 1, has_bias and routed, has_bias, _has_residual_epilogue(epilogue), accumulate)
    bias = None
    if raw_bias is not None:
        if routes is not None:
            valid = (routes >= 0) & (routes < raw_bias.shape[0])
            safe_r = jnp.where(valid, routes, jnp.int32(0))
            bias = jnp.where(valid[:, None], raw_bias[safe_r], jnp.float32(0.0))
        else:
            bias = raw_bias
    if accum is not None:
        acc = acc + accum.astype(jnp.float32)
    return _apply_gemm_epilogue(acc, epilogue, bias, residual, out_dt, round_pre_act=round_pre_act)


def splitk_gemv_merge(partials: jax.Array, *extra: jax.Array, output_dtype: jnp.dtype,
                      epilogue: str = "plain", routed: bool = False, accumulate: bool = False,
                      round_pre_act: bool = False, io_dtype: jnp.dtype | None = None,
                      groups: int | None = None, uses_pdl: bool = False,
                      accurate: bool = False) -> jax.Array:
    """Emit `rime.splitk_gemv_merge` reducing FP32 split-K GEMV partials."""
    return _emit(
        "rime.splitk_gemv_merge", _splitk_gemv_merge_decomp, partials, *extra,
        epilogue=epilogue, routed=routed, accumulate=accumulate, round_pre_act=round_pre_act,
        uses_pdl=uses_pdl, accurate=accurate, output_dtype=_dtype_tag(output_dtype),
        io_dtype=_dtype_tag(io_dtype) if io_dtype is not None else None,
        groups=groups if routed else None)


def _linear_ce_decomp(*operands: jax.Array, has_bias: bool, round_logits: bool, emit_best: bool,
                      accurate: bool, uses_pdl: bool, requested_tile_n: int) -> tuple[jax.Array, ...]:
    del accurate, uses_pdl
    x, w, targets = operands[0], operands[1], operands[2]
    bias = operands[3] if has_bias else None
    logits = lax.dot_general(x, w, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32)
    if round_logits:
        logits = logits.astype(x.dtype).astype(jnp.float32)
    if bias is not None:
        logits = logits + bias.astype(jnp.float32)[None, :]
    rows, vocab = logits.shape
    col_tiles = (vocab + requested_tile_n - 1) // requested_tile_n
    padded_v = col_tiles * requested_tile_n
    pad = padded_v - vocab
    padded = (jnp.pad(logits, ((0, 0), (0, pad)), constant_values=jnp.float32(-jnp.inf))
              if pad else logits)
    tiled = padded.reshape(rows, col_tiles, requested_tile_n)  # [M, C, Tn]
    peak = jnp.max(tiled, axis=-1)  # [M, C]
    safe_peak = jnp.where(jnp.isfinite(peak), peak, jnp.float32(0.0))
    exps = jnp.where(jnp.isfinite(tiled), jnp.exp(tiled - safe_peak[:, :, None]), jnp.float32(0.0))
    mass = jnp.sum(exps, axis=-1)  # [M, C]
    t_idx = targets.astype(jnp.int32)
    col_ids = jnp.arange(padded_v, dtype=jnp.int32).reshape(1, col_tiles, requested_tile_n)
    is_target = (col_ids == t_idx[:, None, None]) & (col_ids < vocab)
    t_logit = jnp.sum(jnp.where(is_target, tiled, jnp.float32(0.0)), axis=-1)
    rest = jnp.sum(jnp.where(is_target, jnp.float32(0.0), exps), axis=-1)
    out: list[jax.Array] = [peak.T, mass.T, t_logit.T, rest.T]
    if emit_best:
        best_local = jnp.argmax(tiled, axis=-1).astype(jnp.int32)
        best_global = (jnp.arange(col_tiles, dtype=jnp.int32)[None, :] * requested_tile_n + best_local).T
        out.append(best_global)
    return tuple(out)


def linear_ce(x: jax.Array, w: jax.Array, targets: jax.Array, *, bias: jax.Array | None = None,
              round_logits: bool = False, emit_best: bool = False, accurate: bool = False,
              uses_pdl: bool = False, requested_tile_n: int | None = None) -> tuple[jax.Array, ...]:
    """Emit `rime.linear_ce` returning tile summary tensors `[col_tiles, M]`."""
    tile_n = int(requested_tile_n) if requested_tile_n is not None else (128 if w.shape[0] >= 128 else 64)
    ops = [a for a in (x, w, targets, bias) if a is not None]
    return _emit(
        "rime.linear_ce", _linear_ce_decomp, *ops,
        has_bias=bias is not None, round_logits=round_logits, emit_best=emit_best,
        accurate=accurate, uses_pdl=uses_pdl, requested_tile_n=tile_n)


def _linear_ce_merge_decomp(*operands: jax.Array, vocab_size: int, emit_best: bool,
                            accurate: bool, uses_pdl: bool,
                            keep_oob_logsumexp: bool = False) -> tuple[jax.Array, ...]:
    del accurate, uses_pdl
    in_m, in_l, in_t, in_r = operands[0], operands[1], operands[2], operands[3]
    in_b = operands[4] if emit_best else None
    targets = operands[5 if emit_best else 4].astype(jnp.int32)
    peak = jnp.max(in_m, axis=0)
    scale = jnp.exp(in_m - peak[None, :])
    mass = jnp.sum(in_l * scale, axis=0)
    rest = jnp.sum(in_r * scale, axis=0)
    t_logit = jnp.sum(in_t, axis=0)
    raw_loss = (peak - t_logit) + jnp.log(mass)
    loss = (raw_loss if keep_oob_logsumexp
            else jnp.where((targets >= 0) & (targets < vocab_size), raw_loss, jnp.float32(0.0)))
    if emit_best and in_b is not None:
        best_tile = jnp.argmax(in_m, axis=0)
        best = in_b[best_tile, jnp.arange(in_m.shape[1], dtype=jnp.int32)]
        return loss, peak, mass, rest, best
    return loss, peak, mass, rest


def linear_ce_merge(in_m: jax.Array, in_l: jax.Array, in_t: jax.Array, in_r: jax.Array,
                    targets: jax.Array, *, vocab_size: int, in_b: jax.Array | None = None,
                    keep_oob_logsumexp: bool = False, accurate: bool = False,
                    uses_pdl: bool = False) -> tuple[jax.Array, ...]:
    """Emit `rime.linear_ce_merge` reducing `[col_tiles, M]` summaries."""
    ops: list[jax.Array] = [
        in_m, in_l, in_t, in_r, *((in_b,) if in_b is not None else ()), targets.astype(jnp.int32),
    ]
    return _emit(
        "rime.linear_ce_merge", _linear_ce_merge_decomp, *ops, vocab_size=vocab_size,
        emit_best=in_b is not None, keep_oob_logsumexp=True if keep_oob_logsumexp else None,
        accurate=accurate, uses_pdl=uses_pdl)


def greedy(states: jax.Array, table: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    """A greedy draw at each row of `states` (`[rows, width]`) by the vocabulary `table` (`[vocab, width]`, as
    it lies): its best token (the first of equal peaks, a NaN logit taking it, as `jnp.argmax` takes it), that
    token's log-likelihood (`-log(mass)` at the peak) and whether the row was sound (its peak and mass
    finite). Two launches (`linear_ce`, `linear_ce_merge`), the logits rounded to bf16 before the softmax as a
    bf16 product rounds them, none written."""
    targets = jnp.zeros((states.shape[0],), jnp.int32)
    peaks, masses, picked, rests, bests = linear_ce(states, table, targets, round_logits=True, emit_best=True)
    _, peak, mass, _, best = linear_ce_merge(peaks, masses, picked, rests, targets, vocab_size=table.shape[0],
                                             in_b=bests, keep_oob_logsumexp=True)
    return best, -jnp.log(mass), jnp.isfinite(peak) & jnp.isfinite(mass)
