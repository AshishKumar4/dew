"""Dense GEMM, MoE grouped GEMM/TGMM, split-K GEMV, and fused Linear-CE `rime.*` composites."""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp
import rime as _rime
from jax import lax

from dew._devices import deterministic_ops_requested
from dew.nn.sharding import rows_taken

from .common import (
    AttrInput,
    CompositeOut,
    Work,
    _dtype_from_tag,
    _dtype_tag,
    _emit,
    _emit_inlined,
    _emit_working,
    _first_split,
    _gelu_tanh_f32,
    _silu_f32,
    _take_optional,
    bounded_products_work,
    products_work,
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


def _scales_in_rows(scales: jax.Array, rows: int, k_blocks: int) -> jax.Array:
    """Block scales `[..., rows, k_blocks]` as they lie, or in their tiles (rank 4 past a grouped operand's
    groups, `formats.scales_in_tiles`) back in their rows (`formats.scales_in_rows`, each device's tiles
    its own rows where an Explicit axis splits them)."""
    from dew.nn.kernels import formats

    if scales.ndim <= 3:
        return scales
    return formats.scales_in_rows(scales, (rows, k_blocks))


def _dequantize_gemm_operand(x: jax.Array, scales: jax.Array, scale_mode: str) -> jax.Array:
    """Dequantize a block-scaled or step-scaled GEMM operand (`[M, K]` or `[G, N, K]`) to FP32: E8M0 scales as
    `bits.e8m0_decoded` reads them, E2M1 codes as `bits.decoded` forms them."""
    from dew.nn.kernels import bits

    if scale_mode in ("step_scales", "step_scales_1x128", "step128"):
        # A scale each row's 128-deep step, laid `[..., K / 128, rows]` as the kernels read them
        # (or `[..., K / 128, ceil(rows / 128)]` for tiled 128×128 weight block scales).
        xf = x.astype(jnp.float32)
        sf = jnp.swapaxes(scales.astype(jnp.float32), -1, -2)
        if sf.shape[-2] != xf.shape[-2]:
            sf = jnp.repeat(sf, 128, axis=-2)[..., :xf.shape[-2], :]
        blocks = xf.reshape(*xf.shape[:-1], xf.shape[-1] // 128, 128)
        return (blocks * sf[..., None]).reshape(xf.shape)
    if scale_mode in ("mxfp8", "block_scaled_mxfp8"):
        xf = x.astype(jnp.float32)
        rows, cols = xf.shape[-2], xf.shape[-1]
        sb = _scales_in_rows(lax.bitcast_convert_type(scales, jnp.uint8), rows, cols // 32)
        sf = bits.e8m0_decoded(sb)
        return (xf.reshape(*xf.shape[:-1], cols // 32, 32) * sf[..., None]).reshape(xf.shape)
    if scale_mode in ("nvfp4", "block_scaled_nvfp4"):
        if x.dtype == jnp.float4_e2m1fn:
            xf = x.astype(jnp.float32)
        else:
            raw = lax.bitcast_convert_type(x, jnp.uint8).astype(jnp.uint32)
            # Each byte's two codes by integer arithmetic (`bits.decoded`): a table of their values would be a
            # constant the composite takes as an operand ahead of its own.
            codes = jnp.stack([raw & jnp.uint32(0x0F), raw >> jnp.uint32(4)], axis=-1)
            xf = bits.decoded(codes, bits.E2M1).reshape(*raw.shape[:-1], raw.shape[-1] * 2)
        rows, cols = xf.shape[-2], xf.shape[-1]
        sb = _scales_in_rows(lax.bitcast_convert_type(scales, jnp.uint8), rows, cols // 16)
        sf = lax.bitcast_convert_type(sb, jnp.float8_e4m3fn).astype(jnp.float32)
        return (xf.reshape(*xf.shape[:-1], cols // 16, 16) * sf[..., None]).reshape(xf.shape)
    raise ValueError(f"Unsupported GEMM scale_mode: {scale_mode!r}")


def _prepare_gemm_inputs(
    a: jax.Array, b: jax.Array, operands: tuple[jax.Array, ...], extra_start: int, *,
    epilogue: str, scale_mode: str, gather_mode: str, accumulate: bool,
    output_dtype: str | None, has_a_tensor_scale: bool = False, has_b_tensor_scale: bool = False,
    has_b_column_scales: bool = False, has_out_tensor_scale_buf: bool = False,
) -> tuple[jax.Array, jax.Array, tuple[jax.Array | None, jax.Array | None, jax.Array | None],
           jax.Array | None, jax.Array | None, jax.Array | None, jax.Array | None, jnp.dtype]:
    out_dt = (_dtype_from_tag(output_dtype) if output_dtype is not None
              else (jnp.dtype(jnp.float32) if a.dtype in (jnp.uint8, jnp.float4_e2m1fn) else a.dtype))
    weight_only = scale_mode in ("mxfp8_w", "weight_only_mxfp8", "nvfp4_w", "weight_only_nvfp4")
    has_a_scales = scale_mode != "none" and not weight_only
    has_b_scales = scale_mode != "none"
    (a_scales, b_scales, gather_idx, a_tscale, b_tscale, b_col_scales, out_tscale_buf,
     bias, residual, accum), _ = _take_optional(
        operands, extra_start, has_a_scales, has_b_scales, gather_mode in ("rows", "gathered_rows"),
        has_a_tensor_scale, has_b_tensor_scale, has_b_column_scales, has_out_tensor_scale_buf,
        _has_bias_epilogue(epilogue), _has_residual_epilogue(epilogue), accumulate)
    if weight_only and b_scales is not None:
        b_mode = "nvfp4" if scale_mode in ("nvfp4_w", "weight_only_nvfp4") else "mxfp8"
        b = _dequantize_gemm_operand(b, b_scales, b_mode)
    elif has_a_scales and a_scales is not None and b_scales is not None:
        a = _dequantize_gemm_operand(a, a_scales, scale_mode)
        b = _dequantize_gemm_operand(b, b_scales, scale_mode)
    a_eff = rows_taken(a, gather_idx) if gather_idx is not None else a
    return a_eff, b, (a_tscale, b_tscale, b_col_scales), out_tscale_buf, bias, residual, accum, out_dt


def _apply_epilogue_scales_f32(
    acc: jax.Array, ep_scales: tuple[jax.Array | None, jax.Array | None, jax.Array | None],
    group_ids: jax.Array | None = None, routed: jax.Array | None = None,
) -> jax.Array:
    """Apply optional device-buffer tensor and per-column epilogue scales before bias/activation."""
    a_ts, b_ts, b_col = ep_scales
    if a_ts is not None and b_ts is not None:
        acc = acc * (a_ts.astype(jnp.float32)[0] * b_ts.astype(jnp.float32)[0])
    elif a_ts is not None:
        acc = acc * a_ts.astype(jnp.float32)[0]
    elif b_ts is not None:
        acc = acc * b_ts.astype(jnp.float32)[0]
    if b_col is not None:
        col = b_col.astype(jnp.float32)
        if group_ids is not None and col.ndim == 2:
            col = rows_taken(col, group_ids)
            if routed is not None:
                col = jnp.where(routed[:, None], col, jnp.float32(1.0))
        acc = acc * col
    return acc


def _programs_operands(operands: tuple[jax.Array, ...], hook: str | None, prologue_a: str | None,
                       prologue_b: str | None, first: bool, scatter: bool = False
                       ) -> tuple[tuple[jax.Array, ...], tuple[jax.Array, ...], tuple[jax.Array, ...],
                                  jax.Array | None, jax.Array | None]:
    """The operands past a GEMM's own the kernel reads after them, in their order: the epilogue program's
    sides, A's, B's (`dew._rime.hooks`), then a bank's `first` and the rows' `scatter` (`grouped_gmm`)."""
    from dew._rime import hooks

    counts = tuple(0 if text is None else len(hooks.info(text)["sides"])
                   for text in (hook, prologue_a, prologue_b))
    tail = len(operands) - sum(counts) - int(first) - int(scatter)
    split, at = [], tail
    for count in counts:
        split.append(operands[at:at + count])
        at += count
    bank_first = operands[at] if first else None
    return split[0], split[1], split[2], bank_first, operands[at + int(first)] if scatter else None


def packing(group: int, words: int, *planes: tuple[int, int, int]) -> str:
    """A packed operand's packing as Rime reads it (`prologue_b_packing`, `gemm::Packing`): each `group`
    depths of a row in `words` 32-bit words, holding each stream's codes (`planes`, at most two, each `(bits,
    words, offset)`: codes of `bits` bits in blocks of `words` words, word `w` of a block holding its code `c`
    at depth `words * c + w` of the block, the stream's blocks of a group consecutive from word `offset` on).
    Each stream's code at a depth is a lane of the operand's program, unsigned (`hooks.program`'s
    `unsigned`)."""
    streams = " ".join(f"p{bits}.{held}.{offset}" for bits, held, offset in planes)
    return f"g{group} w{words} {streams}"


def _unpacked(words: jax.Array, packed: str) -> list[jax.Array]:
    """Each stream's code at each depth of `words` (`[..., rows, groups * words]` uint32, packed as `packed`
    states, `packing`'s): `[..., rows, groups * group]` uint32 each, as Rime's kernels stage them. A block of
    a stream's `held` words holds its depths `held * code + word` (`packing`), so each code is a shift of its
    word laid where its depth is, by reshapes and broadcasts: no table of words or shifts, which the
    composite would take as operands ahead of its own."""
    fields = packed.split(" ")
    group, per_group = int(fields[0][1:]), int(fields[1][1:])
    *lead, rows, width = words.shape
    grouped = words.reshape(*lead, rows, width // per_group, per_group)
    lanes = []
    for field in fields[2:]:
        bits, held, offset = (int(part) for part in field[1:].split("."))
        codes = 32 // bits
        blocks = group // (held * codes)
        stream = lax.slice_in_dim(grouped, offset, offset + blocks * held, axis=-1)
        stream = stream.reshape(*lead, rows, width // per_group, blocks, 1, held)
        shifts = (jnp.arange(codes, dtype=jnp.uint32) * jnp.uint32(bits)).reshape(codes, 1)
        lane = (stream >> shifts) & jnp.uint32((1 << bits) - 1)
        lanes.append(lane.reshape(*lead, rows, width // per_group * group))
    return lanes


def _read_through(matrix: jax.Array, program: str | None, sides: tuple[jax.Array, ...],
                  groups: jax.Array | None = None, packed: str | None = None) -> jax.Array:
    """`matrix` (`[rows, K]`) read through its operand's program at each element (`dew._rime.hooks.apply`),
    as the product multiplies it: of the program's output type, zero past K never arises here. A packed
    matrix (`packed`, `packing`'s) is its words, each stream's codes the program's lanes."""
    if program is None:
        return matrix
    from dew._rime import hooks

    lanes = [matrix] if packed is None else _unpacked(matrix, packed)
    # A grouped matrix `[G, rows, K]` reads each group's at its group's place.
    lead = (1,) * (lanes[0].ndim - 2)
    rows = jnp.arange(lanes[0].shape[-2], dtype=jnp.int32).reshape(*lead, -1, 1)
    cols = jnp.arange(lanes[0].shape[-1], dtype=jnp.int32).reshape(*lead, 1, -1)
    if lanes[0].ndim == 3 and groups is None:
        groups = jnp.arange(lanes[0].shape[0], dtype=jnp.int32)[:, None, None]
    (made,) = hooks.apply(program, lanes, sides, rows=rows, cols=cols, groups=groups)
    return made.astype(hooks.output_dtypes(program)[0])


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
    return tuple(value.astype(dtype) for value, dtype in zip(made, hooks.output_dtypes(program), strict=True))


def _gemm_decomp(*operands: jax.Array, epilogue: str, scale_mode: str, gather_mode: str,
                 accumulate: bool, tiled_scales: bool, persistent: bool, uses_clc: bool,
                 uses_pdl: bool, accurate: bool, round_pre_act: bool = False,
                 b_layout: str = "nk", b_parts: int = 1, output_dtype: str | None = None,
                 out_tensor_scale: float | None = None, has_a_tensor_scale: bool = False,
                 has_b_tensor_scale: bool = False, has_b_column_scales: bool = False,
                 has_out_tensor_scale_buf: bool = False, hook: str | None = None,
                 prologue_a: str | None = None, prologue_b: str | None = None,
                 prologue_b_packing: str | None = None, requested_splits: int = 0,
                 explicit: bool = False) -> CompositeOut:
    del persistent, uses_clc, uses_pdl, requested_splits, explicit
    past = b_parts - 1
    b_in = (jnp.concatenate([operands[1], operands[2]], axis=1 if b_layout == "kn" else 0)
            if b_parts == 2 else operands[1])
    e_sides, a_sides, b_sides, _, _ = _programs_operands(operands, hook, prologue_a, prologue_b, first=False)
    a_eff, b, ep_scales, out_tscale_buf, bias, residual, accum, out_dt = _prepare_gemm_inputs(
        operands[0], b_in, operands, 2 + past, epilogue=epilogue, scale_mode=scale_mode,
        gather_mode=gather_mode, accumulate=accumulate, output_dtype=output_dtype,
        has_a_tensor_scale=has_a_tensor_scale, has_b_tensor_scale=has_b_tensor_scale,
        has_b_column_scales=has_b_column_scales, has_out_tensor_scale_buf=has_out_tensor_scale_buf)
    a_eff = _read_through(a_eff, prologue_a, a_sides)
    b_rows = _read_through(b.T if b_layout == "kn" else b, prologue_b, b_sides, packed=prologue_b_packing)
    acc = lax.dot_general(a_eff, b_rows, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32)
    acc = _apply_epilogue_scales_f32(acc, ep_scales)
    if hook is not None:
        made = _epilogue_through(acc, epilogue, hook, e_sides, accum)
        return made[0] if len(made) == 1 else made
    if accum is not None:
        acc = acc + accum.astype(jnp.float32)
    y_f32 = _apply_gemm_epilogue_f32(acc, epilogue, bias, residual, out_dt, round_pre_act=round_pre_act)
    if output_dtype in ("mxfp8", "nvfp4"):
        tscale = out_tscale_buf[0] if out_tscale_buf is not None else out_tensor_scale
        return _quantize_blocks_f32(
            y_f32, format=output_dtype, tensor_scale=tscale, tiled_scales=tiled_scales,
            accurate=accurate,
        )
    return y_f32.astype(out_dt)


def _gemm_inlined(a: jax.Array, b: jax.Array, *extra: jax.Array, **attrs) -> CompositeOut:
    """`_gemm_decomp`'s value as XLA runs it on a GPU whose plain bf16 products Rime leaves to it: its library
    sums in fp32 and stores bf16 in one launch, where the decomposition's fp32 sums would be stored, read back
    and rounded by a second. A product `gemm_xla.direct_dtype` keeps wide stays the decomposition's."""
    from dew.nn.kernels.gemm_xla import direct_dtype

    at = 0 if attrs.get("b_layout") == "kn" else 1
    alone = (not extra and attrs["epilogue"] == "plain" and attrs.get("output_dtype") in (None, "bf16")
             and all(attrs.get(program) is None for program in ("hook", "prologue_a", "prologue_b")))
    if not alone or direct_dtype(a, 1, b, at, jnp.bfloat16, None, None) is None:
        return _gemm_decomp(a, b, *extra, **attrs)
    return lax.dot_general(a, b, (((1,), (at,)), ((), ())), preferred_element_type=jnp.bfloat16)


def _parts_asked() -> int | None:
    """The parts a product asks Rime to sum its depth in: one under deterministic ops
    (`deterministic_ops_requested`), where blocks each adding their own part to the output as they end would
    leave its sum no one order; else as many as Rime's planner takes (None)."""
    return 1 if deterministic_ops_requested() else None


def gemm(a: jax.Array, b: jax.Array, *extra: jax.Array, b1: jax.Array | None = None,
         epilogue: str = "plain", scale_mode: str = "none", gather_mode: str = "none",
         accumulate: bool = False, tiled_scales: bool = False, persistent: bool = True,
         uses_clc: bool = False, uses_pdl: bool = False, accurate: bool | None = None,
         round_pre_act: bool = False, b_layout: str = "nk", output_dtype: jnp.dtype | str | None = None,
         out_tensor_scale: float | None = None, has_a_tensor_scale: bool = False,
         has_b_tensor_scale: bool = False, has_b_column_scales: bool = False,
         has_out_tensor_scale_buf: bool = False, hook: str | None = None, prologue_a: str | None = None,
         prologue_b: str | None = None, prologue_b_packing: str | None = None,
         explicit: bool = False) -> CompositeOut:
    """Emit `rime.gemm` for `A[M, K] @ B[N, K]^T` (`b_layout='nk'`) or `A[M, K] @ B[K, N]` (`'kn'`): when
    `b1` is given (`b_parts=2`), `b` and `b1` are the two halves of a gated B side by side; its element
    programs (`dew._rime.hooks.program`'s canonical texts) `hook` at each element of its output, its further
    outputs its results past the first, and `prologue_a`/`prologue_b` at each element of A or B, which lie as
    their own types, or B packed in words as `prologue_b_packing` states (`packing`); each program's sides
    its operands after the product's own, in that order. Its depth's parts are `_parts_asked`'s. `explicit`
    keeps a plain product on Rime where Rime leaves it to XLA: a bf16 one alone in its launch, on an A100, an
    A10, a B200 or a B300."""
    if b_layout not in ("nk", "kn"):
        raise ValueError(f"Unsupported b_layout: {b_layout!r} (expected 'nk' or 'kn')")
    out_tag = (output_dtype if isinstance(output_dtype, str)
               else (_dtype_tag(output_dtype) if output_dtype is not None else None))
    return _emit_inlined(
        "rime.gemm", _gemm_decomp, _gemm_inlined, a, b, *(() if b1 is None else (b1,)), *extra,
        epilogue=epilogue, scale_mode=scale_mode, gather_mode=gather_mode, accumulate=accumulate,
        tiled_scales=tiled_scales, persistent=persistent, uses_clc=uses_clc, uses_pdl=uses_pdl,
        accurate=accurate, round_pre_act=(True if round_pre_act else None),
        b_layout=("kn" if b_layout == "kn" else None), b_parts=(2 if b1 is not None else None),
        output_dtype=out_tag,
        out_tensor_scale=(float(out_tensor_scale)
                          if (out_tag == "nvfp4" and out_tensor_scale is not None
                              and not has_out_tensor_scale_buf) else None),
        has_a_tensor_scale=(True if has_a_tensor_scale else None),
        has_b_tensor_scale=(True if has_b_tensor_scale else None),
        has_b_column_scales=(True if has_b_column_scales else None),
        has_out_tensor_scale_buf=(True if has_out_tensor_scale_buf else None),
        hook=hook, prologue_a=prologue_a, prologue_b=prologue_b, prologue_b_packing=prologue_b_packing,
        requested_splits=_parts_asked(), explicit=(True if explicit else None),
    )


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
                        b_layout: str = "nk", b_parts: int = 1, output_dtype: str | None = None,
                        has_a_tensor_scale: bool = False, has_b_tensor_scale: bool = False,
                        has_b_column_scales: bool = False, hook: str | None = None,
                        prologue_a: str | None = None, prologue_b: str | None = None,
                        prologue_b_packing: str | None = None, first: bool = False,
                        scatter: bool = False) -> CompositeOut:
    from dew.nn.kernels.xla_products import ragged_placement

    del tiled_scales, persistent, uses_clc, uses_pdl, accurate
    past = b_parts - 1
    offsets = operands[2 + past]
    w_in = (jnp.concatenate([operands[1], operands[2]], axis=2 if b_layout == "kn" else 1)
            if b_parts == 2 else operands[1])
    e_sides, a_sides, b_sides, bank_first, rows_at = _programs_operands(
        operands, hook, prologue_a, prologue_b, first, scatter)
    a_eff, w, ep_scales, _, bias, residual, accum, out_dt = _prepare_gemm_inputs(
        operands[0], w_in, operands, 3 + past, epilogue=epilogue, scale_mode=scale_mode,
        gather_mode=gather_mode, accumulate=accumulate, output_dtype=output_dtype,
        has_a_tensor_scale=has_a_tensor_scale, has_b_tensor_scale=has_b_tensor_scale,
        has_b_column_scales=has_b_column_scales)
    groups = offsets.shape[0] - 1
    if accum is not None and rows_at is not None:
        # The output a scattered row accumulates into lies where it lands.
        accum = rows_taken(accum, rows_at)
    if bank_first is not None:
        # A bank's matrices from `first` on: group `g` multiplies matrix `first + g`, with its own bias.
        w = lax.dynamic_slice_in_dim(w, bank_first[0], groups, axis=0)
        bias = None if bias is None else lax.dynamic_slice_in_dim(bias, bank_first[0], groups, axis=0)
        if ep_scales[2] is not None and ep_scales[2].ndim == 2:
            ep_scales = (ep_scales[0], ep_scales[1],
                         lax.dynamic_slice_in_dim(ep_scales[2], bank_first[0], groups, axis=0))
    group_ids, routed = _row_groups(offsets, a_eff.shape[0])
    a_eff = _read_through(a_eff, prologue_a, a_sides, group_ids[:, None])
    # Each group's matrix as `[N, K]` rows, as a program reads them (`_read_through`), whichever way it lies.
    # Grouped `prologue_b` sides are laid over the full bank (`W`'s dim 0) and indexed at `first + g`.
    b_groups = (None if bank_first is None
                else (bank_first[0] + jnp.arange(groups, dtype=jnp.int32))[:, None, None])
    w = _read_through(jnp.swapaxes(w, 1, 2) if b_layout == "kn" else w, prologue_b, b_sides,
                      groups=b_groups, packed=prologue_b_packing)

    sizes = jnp.diff(offsets).astype(jnp.int32)
    acc = lax.ragged_dot(
        a_eff, jnp.swapaxes(w, 1, 2), sizes,
        preferred_element_type=jnp.float32,
        out_sharding=ragged_placement(((a_eff, 0), (w, 1)), sizes),
    )
    acc = _apply_epilogue_scales_f32(acc, ep_scales, group_ids, routed)
    if hook is not None:
        # A row outside every group runs the program at a zero sum (the product's rows there), its sides the
        # nearest group's (`_row_groups`), as the kernel runs it.
        made = _epilogue_through(acc, epilogue, hook, e_sides, accum, group_ids[:, None])
        if rows_at is not None:
            from dew._rime import hooks

            made = tuple(_scatter_rows(output, rows_at, summed=span is not None)
                         for output, (_, _, span) in zip(made, hooks.info(hook)["outputs"], strict=True))
        return made[0] if len(made) == 1 else made
    if bias is not None:
        bias = jnp.where(routed[:, None], rows_taken(bias, group_ids), jnp.zeros((), bias.dtype))
    if accum is not None:
        acc = acc + accum.astype(jnp.float32)
    made = _apply_gemm_epilogue(acc, epilogue, bias, residual, out_dt, round_pre_act=round_pre_act)
    if rows_at is None:
        return made
    return _scatter_rows(made, rows_at)


def _scatter_rows(value: jax.Array, rows_at: jax.Array, *, summed: bool = False) -> jax.Array:
    """A summed output holds the partials for one row in a column."""
    index = (slice(None), rows_at) if summed else rows_at
    return jnp.zeros_like(value).at[index].set(value, unique_indices=True)


def grouped_gmm(a: jax.Array, w: jax.Array, group_offsets: jax.Array, *extra: jax.Array,
                w1: jax.Array | None = None, epilogue: str = "plain", scale_mode: str = "none",
                gather_mode: str = "none", accumulate: bool = False, tiled_scales: bool = False,
                persistent: bool = True, uses_clc: bool = False, uses_pdl: bool = False,
                accurate: bool | None = None, round_pre_act: bool = False, b_layout: str = "nk",
                output_dtype: jnp.dtype | None = None, has_a_tensor_scale: bool = False,
                has_b_tensor_scale: bool = False, has_b_column_scales: bool = False,
                hook: str | None = None, prologue_a: str | None = None,
                prologue_b: str | None = None, prologue_b_packing: str | None = None,
                first: jax.Array | None = None, scatter: jax.Array | None = None) -> CompositeOut:
    """Emit `rime.grouped_gmm` over `W[G, N, K]` (`b_layout='nk'`; `[G, N, words]` packed as
    `prologue_b_packing` states) or `W[G, K, N]` (`'kn'`): when `w1` is given (`b_parts=2`), `w` and `w1`
    are the two halves of a gated weight bank side by side; its element programs as `gemm`'s; where `first`
    (an `int32[1]`) is given, `W` a bank whose matrix `first + g` group `g` multiplies; where `scatter` (an
    `int32[rows]` permutation) is given, the product's row `r` at the output's row `scatter[r]`, every output
    alike; both after every other operand, in that order."""
    if b_layout not in ("nk", "kn"):
        raise ValueError(f"Unsupported b_layout: {b_layout!r} (expected 'nk' or 'kn')")
    # Its work its rows' products, each against its group's matrix, the most its groups' sizes take.
    return _emit_working(
        "rime.grouped_gmm", _grouped_gmm_decomp, bounded_products_work, a, w,
        *(() if w1 is None else (w1,)), group_offsets, *extra,
        *(() if first is None else (jnp.asarray(first, jnp.int32).reshape(1),)),
        *(() if scatter is None else (jnp.asarray(scatter, jnp.int32),)),
        epilogue=epilogue, scale_mode=scale_mode, gather_mode=gather_mode, accumulate=accumulate,
        tiled_scales=tiled_scales, persistent=persistent, uses_clc=uses_clc, uses_pdl=uses_pdl,
        accurate=accurate, round_pre_act=(True if round_pre_act else None),
        b_layout=("kn" if b_layout == "kn" else None), b_parts=(2 if w1 is not None else None),
        output_dtype=_dtype_tag(output_dtype) if output_dtype is not None else None,
        has_a_tensor_scale=(True if has_a_tensor_scale else None),
        has_b_tensor_scale=(True if has_b_tensor_scale else None),
        has_b_column_scales=(True if has_b_column_scales else None),
        hook=hook, prologue_a=prologue_a, prologue_b=prologue_b, prologue_b_packing=prologue_b_packing,
        first=True if first is not None else None, scatter=True if scatter is not None else None)


def _batched_gemm_decomp(*operands: jax.Array, epilogue: str, accumulate: bool, uses_pdl: bool,
                         accurate: bool, output_dtype: str | None = None) -> jax.Array:
    del uses_pdl, accurate
    a, b = operands[0], operands[1]
    out_dt = _dtype_from_tag(output_dtype) if output_dtype is not None else a.dtype
    (bias, residual, accum), _ = _take_optional(
        operands, 2, _has_bias_epilogue(epilogue), _has_residual_epilogue(epilogue), accumulate)
    acc = lax.dot_general(a, b, (((2,), (2,)), ((0,), (0,))), preferred_element_type=jnp.float32)
    if accum is not None:
        acc = acc + accum.astype(jnp.float32)
    return _apply_gemm_epilogue(acc, epilogue, bias, residual, out_dt)


def batched_gemm(a: jax.Array, b: jax.Array, *extra: jax.Array, epilogue: str = "plain",
                 accumulate: bool = False, uses_pdl: bool = False, accurate: bool | None = None,
                 output_dtype: jnp.dtype | None = None) -> jax.Array:
    """Emit `rime.batched_gemm` for `Y[B, M, N] = A[B, M, K] @ B[B, N, K]^T`."""
    return _emit(
        "rime.batched_gemm", _batched_gemm_decomp, a, b, *extra,
        epilogue=epilogue, accumulate=accumulate, uses_pdl=uses_pdl, accurate=accurate,
        output_dtype=_dtype_tag(output_dtype) if output_dtype is not None else None,
    )


def _grouped_tgmm_decomp(*operands: jax.Array, scale_mode: str = "none", gather_mode: str, accumulate: bool,
                         uses_pdl: bool, accurate: bool, output_dtype: str | None = None,
                         hook: str | None = None, requested_splits: int = 0) -> jax.Array:
    from dew.nn.kernels.xla_products import CONTRACTED_ROWS, ragged_placement

    del uses_pdl, accurate, requested_splits
    a, b, offsets = operands[0], operands[1], operands[2]
    out_dt = _dtype_from_tag(output_dtype) if output_dtype is not None else a.dtype
    has_scales = scale_mode != "none"
    gathers_a = gather_mode in ("gathered_rows", "gathered_both")
    gathers_b = gather_mode in ("gathered_steps", "gathered_both")
    (a_scales, b_scales, gather_a, gather_b, accum), cursor = _take_optional(
        operands, 3, has_scales, has_scales, gathers_a, gathers_b, accumulate)
    if a_scales is not None and b_scales is not None:
        a = _kernel_gradient_operand(a, a_scales, scale_mode)
        b = _kernel_gradient_operand(b, b_scales, scale_mode)
    a_eff = rows_taken(a, gather_a) if gather_a is not None else a
    b_eff = rows_taken(b, gather_b) if gather_b is not None else b
    groups = offsets.shape[0] - 1
    rows = a_eff.shape[0]
    # Weight gradient: dW[g, n, k] = sum_{m in [offsets[g], offsets[g+1])} A_eff[m, n] * B_eff[m, k].
    # Contract via `lax.ragged_dot_general` (`CONTRACTED_ROWS`) so memory stays O(1) instead of `vmap`'s
    # O(G * M * N) masked broadcast; prepending `clamped[:1]` skips rows before `offsets[0]` and leaves rows
    # past `clamped[-1]` unread.
    clamped = jnp.clip(offsets.astype(jnp.int32), 0, rows)
    sizes = jnp.concatenate([clamped[:1], jnp.maximum(jnp.diff(clamped), 0)])
    same_wide = (a_eff.dtype == b_eff.dtype
                 and a_eff.dtype in (jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float16), jnp.dtype(jnp.float32)))
    lhs = a_eff if same_wide else a_eff.astype(jnp.float32)
    rhs = b_eff if same_wide else b_eff.astype(jnp.float32)
    dw = lax.ragged_dot_general(
        lhs, rhs, sizes, CONTRACTED_ROWS,
        preferred_element_type=jnp.float32,
        out_sharding=ragged_placement((None, (lhs, 1), (rhs, 1)), sizes),
    )[1:]
    if hook is not None:
        from dew._rime import hooks

        # The epilogue program at each element of `[G, N, K]`, its sides the operands after every other.
        _, rows_n, cols_k = dw.shape
        (dw,) = hooks.apply(hook, [dw], operands[cursor:],
                            rows=jnp.arange(rows_n, dtype=jnp.int32)[None, :, None],
                            cols=jnp.arange(cols_k, dtype=jnp.int32)[None, None, :],
                            groups=jnp.arange(groups, dtype=jnp.int32)[:, None, None])
    if accum is not None:
        dw = dw + accum.astype(jnp.float32)
    return dw.astype(out_dt)


def _whole_tgmm_work(decomposition: Callable, operands: tuple[jax.ShapeDtypeStruct, ...], *,
                     hook: str | None = None, **attrs: AttrInput) -> Work:
    """`rime.grouped_tgmm`'s work where its groups hold every row (`whole`, a dense kernel gradient's one
    group): each row's product into its group's matrix once, its decomposition's over one group of every row
    (whose masks take every row's product once a group, `_grouped_tgmm_decomp`), its rows' codes decoded
    however laid or packed. Its epilogue program does no product."""
    del hook
    a, b, offsets, *rest = operands
    return products_work(decomposition, (a, b, jax.ShapeDtypeStruct((2,), offsets.dtype), *rest), **attrs)


def _grouped_tgmm_work(decomposition: Callable, operands: tuple[jax.ShapeDtypeStruct, ...], *,
                       hook: str | None = None, **attrs: AttrInput) -> Work:
    """`_whole_tgmm_work`, the most its groups take where their sizes are data (a routed bank's)."""
    return _whole_tgmm_work(decomposition, operands, hook=hook, **attrs)._replace(bounded=True)


def _kernel_gradient_operand(x: jax.Array, scales: jax.Array, scale_mode: str) -> jax.Array:
    """A scaled kernel gradient's operand in FP32, its rows first (`[M, N]`): blockwise FP8 codes `[M, N]`
    each 128-row step's scaled by its columns' (`scales`, `[M / 128, N]`); block-scaled codes transposed
    (`[N, M]`, the rows they contract their blocks' depth) decoded along their rows
    (`_dequantize_gemm_operand`) and turned."""
    if scale_mode in ("step_scales", "step_scales_1x128", "step128"):
        rows, columns = x.shape
        steps = x.astype(jnp.float32).reshape(rows // 128, 128, columns)
        return (steps * scales.astype(jnp.float32)[:, None, :]).reshape(rows, columns)
    return _dequantize_gemm_operand(x, scales, scale_mode).T


def _product_parts(target_sm: str, kind: str, m: int, n: int, k: int, dtype, output_dtype: str,
                   *, gather_mode: str = "none", groups: int = 1) -> int:
    """Ask the planner for a partition count with the same device facts as composite admission."""
    from dew._rime.rows_dispatch import target_facts

    sms, shared = target_facts(target_sm)
    plan = _rime.codegen_plan_gemm_launch(
        target_sm, m, n, k, kind=kind, dtype=_dtype_tag(dtype), output_dtype=output_dtype,
        gather_mode=gather_mode, groups=groups, persistent=kind != "splitk_gemv", allow_split_k=True,
        sm_count=sms, smem_per_block_optin=shared)
    splits = plan["splits"]
    assert isinstance(splits, int), plan
    return splits


def gemv_parts(target_sm: str, x, width: int, output_dtype: jnp.dtype) -> int:
    """Proposed partial count for the dense draw. Its explicit FP32 merge has a fixed sum order."""
    return _product_parts(target_sm, "splitk_gemv", x.shape[0], width, x.shape[1],
                          x.dtype, _dtype_tag(output_dtype))


def tgmm_parts(target_sm: str, a, b, groups: int, *, gather_mode: str) -> int:
    """The parts Rime's plan of `grouped_tgmm`'s FP32 sums of `a` (`[M, N]`) and `b` (`[M, K]`) over `groups`
    groups splits their rows into at `target_sm` (`codegen_plan_gemm_launch`), or those `grouped_tgmm`
    asks for (`_parts_asked`): Rime adds a gradient's parts up in FP32 alone, so a bf16 or f16 output of
    several takes its sums as FP32 and rounds them once after."""
    if (asked := _parts_asked()) is not None:
        return asked
    return _product_parts(target_sm, "tgmm", a.shape[0], a.shape[1], b.shape[1], a.dtype, "f32",
                          gather_mode=gather_mode, groups=groups)


def grouped_tgmm(a: jax.Array, b: jax.Array, group_offsets: jax.Array, *extra: jax.Array,
                 scale_mode: str = "none", gather_mode: str = "none", accumulate: bool = False,
                 uses_pdl: bool = False, accurate: bool | None = None, output_dtype: jnp.dtype | None = None,
                 hook: str | None = None, whole: bool = False) -> jax.Array:
    """Emit `rime.grouped_tgmm` expert weight-gradient GEMM `[G, N, K]`: each group's rows of `a` (`[M, N]`)
    transposed times its rows of `b` (`[M, K]`); scaled (`scale_mode`) by the two scale operands after the
    offsets, blockwise FP8's each 128-row step's (`[M / 128, N]`, `[M / 128, K]`), or block-scaled codes laid
    transposed (`[N, M]`, `[K, M]`) with their blocks' scales along the rows (`[N, M / 32]`, `[K, M / 32]`,
    NVFP4's sixteen; rank-4 where in their tiles); stored through the epilogue program `hook` where given
    (its one output, each group's sums whole at each element of `[G, N, K]`, its sides the operands after
    every other). Its launch states its work a bound, its groups' sizes data, but `whole`: its groups hold
    every row (a dense kernel gradient's one group). Its rows' parts are `_parts_asked`'s."""
    return _emit_working("rime.grouped_tgmm", _grouped_tgmm_decomp,
                         _whole_tgmm_work if whole else _grouped_tgmm_work, a, b, group_offsets, *extra,
                         scale_mode=None if scale_mode == "none" else scale_mode, gather_mode=gather_mode,
                         accumulate=accumulate, uses_pdl=uses_pdl, accurate=accurate,
                         output_dtype=_dtype_tag(output_dtype) if output_dtype is not None else None,
                         hook=hook, requested_splits=_parts_asked())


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
        w_sel = rows_taken(w, safe_r)  # [M_out, N, K]
        acc = jnp.einsum("mk,mnk->mn", x_exp.astype(jnp.float32), w_sel.astype(jnp.float32))
        acc = jnp.where(valid[:, None], acc, jnp.float32(0.0))
    else:
        valid = None
        safe_r = None
        acc = lax.dot_general(x, w, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32)

    if requested_splits > 1:
        return _first_split(acc.reshape(acc.shape[0], 2, -1) if paired else acc, requested_splits, 1)

    bias = None
    if raw_bias is not None:
        if routed and safe_r is not None and valid is not None and raw_bias.ndim == 2:
            bias = jnp.where(valid[:, None], rows_taken(raw_bias, safe_r), jnp.float32(0.0))
        else:
            bias = raw_bias
    if accum is not None:
        acc = acc + accum.astype(jnp.float32)
    return _apply_gemm_epilogue(acc, epilogue, bias, residual, out_dt, round_pre_act=round_pre_act)


def splitk_gemv(x: jax.Array, w: jax.Array, *extra: jax.Array, epilogue: str = "plain",
                routed: bool = False, accumulate: bool = False, round_pre_act: bool = False,
                requested_splits: int = 1, uses_pdl: bool = False, accurate: bool | None = None,
                output_dtype: jnp.dtype | None = None) -> jax.Array:
    """Emit `rime.splitk_gemv` for skinny-M dense `[N, K]` or routed `[E, N, K]` decode."""
    # A routed call's work its routes' products, the most its routes take (one past the bank runs none).
    return _emit_working(
        "rime.splitk_gemv", _splitk_gemv_decomp, bounded_products_work if routed else products_work, x, w,
        *extra, epilogue=epilogue, routed=routed,
        accumulate=accumulate, round_pre_act=round_pre_act,
        requested_splits=requested_splits, uses_pdl=uses_pdl,
        # A split's partials take no activation, whose forms its merge states (Rime refuses them here).
        accurate=accurate if requested_splits <= 1 else bool(accurate),
        output_dtype=_dtype_tag(output_dtype) if output_dtype is not None else None)


def _merge_gemv(partials: jax.Array, *, output_dtype: str, io_dtype: str, accurate: bool) -> jax.Array:
    del io_dtype, accurate
    return jnp.sum(partials, axis=1).astype(_dtype_from_tag(output_dtype))


def splitk_gemv_merge(partials: jax.Array, *, io_dtype: jnp.dtype, output_dtype: jnp.dtype) -> jax.Array:
    """Sum a dense GEMV's [rows, splits, width] FP32 partials and round once to the output type."""
    return _emit("rime.splitk_gemv_merge", _merge_gemv, partials,
                 io_dtype=_dtype_tag(io_dtype), output_dtype=_dtype_tag(output_dtype))


def _syrk_decomp(*operands: jax.Array, accumulate: bool, uses_pdl: bool, requested_tile: int = 0,
                 output_dtype: str | None = None) -> jax.Array:
    del uses_pdl, requested_tile
    a = operands[0]
    out_dt = _dtype_from_tag(output_dtype) if output_dtype is not None else a.dtype
    c = lax.dot_general(a, a, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32)
    if accumulate:
        c = c + operands[1].astype(jnp.float32)
    return c.astype(out_dt)


def syrk(a: jax.Array, *extra: jax.Array, accumulate: bool = False, uses_pdl: bool = False,
         output_dtype: jnp.dtype | None = None) -> jax.Array:
    """Emit `rime.syrk`: the symmetric `C[M, M] = A[M, K] @ A[M, K]^T`, its fp32 sums (plus the accumulator
    `extra[0]` where `accumulate`) rounded once to `output_dtype` (`a`'s by default). Rime's kernel forms each
    tile on and below the diagonal once and stores its mirror too, so `C` is whole."""
    return _emit("rime.syrk", _syrk_decomp, a, *extra, accumulate=accumulate, uses_pdl=uses_pdl,
                 output_dtype=_dtype_tag(output_dtype) if output_dtype is not None else None)


def _linear_ce_decomp(*operands: jax.Array, has_bias: bool, round_logits: bool, emit_best: bool,
                      accurate: bool, uses_pdl: bool, requested_tile_n: int,
                      store_logits: bool = False) -> tuple[jax.Array, ...]:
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
    if store_logits:
        out.append(logits.astype(x.dtype))
    return tuple(out)


def linear_ce(x: jax.Array, w: jax.Array, targets: jax.Array, *, bias: jax.Array | None = None,
              round_logits: bool = False, emit_best: bool = False, accurate: bool | None = None,
              uses_pdl: bool = False, requested_tile_n: int | None = None,
              store_logits: bool = False) -> tuple[jax.Array, ...]:
    """Emit `rime.linear_ce` returning tile summary tensors `[col_tiles, M]`, each vocabulary tile's best
    column too where `emit_best`, and where `store_logits` the `[M, V]` logits after them in `x`'s dtype,
    each as its softmax read it (rounded where `round_logits`, its bias added)."""
    tile_n = int(requested_tile_n) if requested_tile_n is not None else (128 if w.shape[0] >= 128 else 64)
    ops = [a for a in (x, w, targets, bias) if a is not None]
    return _emit(
        "rime.linear_ce", _linear_ce_decomp, *ops,
        has_bias=bias is not None, round_logits=round_logits, emit_best=emit_best,
        accurate=accurate, uses_pdl=uses_pdl, requested_tile_n=tile_n,
        store_logits=True if store_logits else None)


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
                    keep_oob_logsumexp: bool = False, accurate: bool | None = None,
                    uses_pdl: bool = False) -> tuple[jax.Array, ...]:
    """Emit `rime.linear_ce_merge` reducing `[col_tiles, M]` summaries."""
    ops: list[jax.Array] = [
        in_m, in_l, in_t, in_r, *((in_b,) if in_b is not None else ()), targets.astype(jnp.int32),
    ]
    return _emit(
        "rime.linear_ce_merge", _linear_ce_merge_decomp, *ops, vocab_size=vocab_size,
        emit_best=in_b is not None, keep_oob_logsumexp=True if keep_oob_logsumexp else None,
        accurate=accurate, uses_pdl=uses_pdl)
