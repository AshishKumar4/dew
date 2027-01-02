"""Dense GEMM, MoE grouped GEMM/TGMM, split-K GEMV, and fused Linear-CE `rime.*` composites."""

from __future__ import annotations

import functools
import operator
from collections.abc import Callable, Sequence
from typing import NamedTuple

import jax
import jax.numpy as jnp
import rime as _rime
from jax import lax

from dew._devices import deterministic_ops_requested
from dew.nn.sharding import concatenated, rows_taken

from .common import (
    SCHEMA,
    AttrInput,
    CompositeOut,
    Work,
    _dtype_from_tag,
    _dtype_tag,
    _emit_inlined,
    _emit_working,
    _first_split,
    _silu_f32,
    _take_optional,
    zero_work,
)

ROUTED_PROLOGUE_A: bool = any(
    attr["name"] == "routed_prologue_a" for attr in SCHEMA["composites"]["rime.grouped_gmm"]["attrs"])
"""Whether the installed Rime wheel supports `routed_prologue_a` on `rime.grouped_gmm`, indexing
`prologue_a` side operands by routed slot `[0, M_out)` rather than source row `[0, M_src)`."""

K_PARTS: bool = any(
    attr["name"] == "k_parts" for attr in SCHEMA["composites"]["rime.grouped_gmm"]["attrs"])
"""Whether the installed Rime wheel supports `k_parts=2` on `rime.grouped_gmm`."""


def _lanes(acc: jax.Array, epilogue: str) -> list[jax.Array]:
    """A product's sums as its epilogue reads them: whole (`plain`), or a gated pair's halves (`swiglu`)."""
    if epilogue == "plain":
        return [acc]
    if epilogue != "swiglu":
        raise ValueError(f"Unsupported GEMM epilogue: {epilogue!r} (expected 'plain' or 'swiglu')")
    half = acc.shape[-1] // 2
    return [acc[..., :half], acc[..., half:]]


def _rounded_sums(acc: jax.Array, epilogue: str, out_dtype: jnp.dtype) -> jax.Array:
    """The fp32 sums `acc` through their epilogue, a gated pair's SiLU of the gate times its up, rounded once
    to `out_dtype`."""
    first, *up = _lanes(acc.astype(jnp.float32), epilogue)
    return (_silu_f32(first) * up[0] if up else first).astype(out_dtype)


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
    `bits.e8m0_decoded` reads them, NVFP4's codes and scales as their format decodes them
    (`formats.nvfp4_values`)."""
    from dew.nn.kernels import bits, product as formats_of

    if scale_mode == "step_scales_1x128":
        # A scale each row's 128-deep step, laid `[..., K / 128, rows]` as the kernels read them
        # (or `[..., K / 128, ceil(rows / 128)]` for tiled 128×128 weight block scales).
        xf = x.astype(jnp.float32)
        sf = jnp.swapaxes(scales.astype(jnp.float32), -1, -2)
        if sf.shape[-2] != xf.shape[-2]:
            sf = jnp.repeat(sf, 128, axis=-2)[..., :xf.shape[-2], :]
        blocks = xf.reshape(*xf.shape[:-1], xf.shape[-1] // 128, 128)
        return (blocks * sf[..., None]).reshape(xf.shape)
    if scale_mode == "block_scaled_mxfp8":
        xf = x.astype(jnp.float32)
        rows, cols = xf.shape[-2], xf.shape[-1]
        block = formats_of.MXFP8.depth
        sb = _scales_in_rows(lax.bitcast_convert_type(scales, jnp.uint8), rows, cols // block)
        sf = bits.e8m0_decoded(sb)
        return (xf.reshape(*xf.shape[:-1], cols // block, block) * sf[..., None]).reshape(xf.shape)
    if scale_mode == "block_scaled_nvfp4":
        # The format's one decode of its block values, float4 or packed codes, scales in rows or tiles.
        from dew.nn.kernels.formats import nvfp4_values

        codes = x if x.dtype == jnp.float4_e2m1fn else lax.bitcast_convert_type(x, jnp.uint8)
        return nvfp4_values(codes, lax.bitcast_convert_type(scales, jnp.uint8), tiled=scales.ndim > 3)
    raise ValueError(f"Unsupported GEMM scale_mode: {scale_mode!r}")


_WEIGHT_ONLY = {"mxfp8_w": "block_scaled_mxfp8", "nvfp4_w": "block_scaled_nvfp4"}
"""The scale modes whose matrix alone is block-scaled, by the mode its codes decode as."""


class GemmOperands(NamedTuple):
    """A product composite's operands by name (`rime.gemm`'s, `rime.grouped_gmm`'s), as its emit lays them
    (`gemm`, `grouped_gmm`), in that order: rows `a`, matrices `b`; a K-pair's second rows `a1` and matrices
    `b1` (`k_parts=2`), or the gated second half `b1` beside `b` (`b_parts=2`); a grouped product's running
    `offsets`; A's block scales where its mode codes them, then each matrix's (`b_scales`); its rows' gather
    table; the operands' tensor scales; its element programs' sides, its epilogue's, A's and B's; a bank's
    `first` matrix and its rows' `scatter`. Rime's schema states every operand past the offsets as one slot
    (`rime-xla` `schema.rs`, `scales_gather_epilogue`), so this is the one reading of that order, which its
    decomposition, its inlined value and its work rule each take (`read`)."""

    a: jax.Array
    b: jax.Array
    a1: jax.Array | None
    b1: jax.Array | None
    offsets: jax.Array | None
    a_scales: jax.Array | None
    b_scales: tuple[jax.Array, ...]
    gather: jax.Array | None
    tensor_scales: tuple[jax.Array, ...]
    e_sides: tuple[jax.Array, ...]
    a_sides: tuple[jax.Array, ...]
    b_sides: tuple[jax.Array, ...]
    first: jax.Array | None
    scatter: jax.Array | None

    @classmethod
    def read(cls, operands: Sequence, *, grouped: bool, scale_mode: str = "none", gather_mode: str = "none",
             b_parts: int = 1, k_parts: int = 1, has_a_tensor_scale: bool = False,
             has_b_tensor_scale: bool = False, hook: str | None = None, prologue_a: str | None = None,
             prologue_b: str | None = None, first: bool = False, scatter: bool = False) -> GemmOperands:
        """`operands` by name, as a composite's attributes lay them."""
        from dew._rime import hooks

        scaled = scale_mode != "none"
        (a1, b1, offsets, a_scales), at = _take_optional(
            operands, 2, k_parts == 2, k_parts == 2 or b_parts == 2, grouped,
            scaled and scale_mode not in _WEIGHT_ONLY)
        coded = b_parts if scaled else 0
        b_scales, at = tuple(operands[at:at + coded]), at + coded
        (gather, *tensor_scales), at = _take_optional(operands, at, gather_mode == "gathered_rows",
                                                      has_a_tensor_scale, has_b_tensor_scale)
        sides = []
        for text in (hook, prologue_a, prologue_b):
            count = 0 if text is None else len(hooks.info(text)["sides"])
            sides.append(tuple(operands[at:at + count]))
            at += count
        e_sides, a_sides, b_sides = sides
        (bank_first, rows_at), _ = _take_optional(operands, at, first, scatter)
        return cls(operands[0], operands[1], a1, b1, offsets, a_scales, b_scales, gather,
                   tuple(scale for scale in tensor_scales if scale is not None), e_sides, a_sides, b_sides,
                   bank_first, rows_at)

    @property
    def depths(self) -> tuple[jax.Array, ...]:
        """The rows whose depths the product sums: `a`, and a K-pair's `a1`."""
        return (self.a,) if self.a1 is None else (self.a, self.a1)

    @property
    def halves(self) -> tuple[jax.Array, ...]:
        """The matrices whose columns the output lays side by side: `b`, and the gated second half `b1`."""
        return (self.b,) if self.b1 is None or self.a1 is not None else (self.b, self.b1)

    def decoded(self, a: jax.Array, b: jax.Array, b_scales: jax.Array | None, *, scale_mode: str,
                output_dtype: str | None) -> tuple[jax.Array, jax.Array, jnp.dtype]:
        """The product's rows `a` and matrices `b` (its own, or its parts joined) decoded (`scale_mode`), at
        `b_scales` where its matrices are coded, its rows gathered where it gathers them, and its output's
        dtype."""
        out_dt = (_dtype_from_tag(output_dtype) if output_dtype is not None
                  else (jnp.dtype(jnp.float32) if a.dtype in (jnp.uint8, jnp.float4_e2m1fn) else a.dtype))
        if self.a_scales is not None:
            a = _dequantize_gemm_operand(a, self.a_scales, scale_mode)
        if b_scales is not None:
            b = _dequantize_gemm_operand(b, b_scales, _WEIGHT_ONLY.get(scale_mode) or scale_mode)
        if self.gather is not None:
            from dew.nn.kernels.grouped_rows import rows_taken_oob

            a = rows_taken_oob(a, self.gather)
        return a, b, out_dt


class TgmmOperands(NamedTuple):
    """`rime.grouped_tgmm`'s operands by name, as its emit lays them (`grouped_tgmm`), in that order: the rows
    `a` (`[M, N]`) and `b` (`[M, K]`), each group's running `offsets`, both operands' scales where their mode
    codes them, each operand's gather table where `gather_mode` states one, then its epilogue program's
    `sides`: the one reading of them its decomposition and its work rule take (`read`)."""

    a: jax.Array
    b: jax.Array
    offsets: jax.Array
    a_scales: jax.Array | None
    b_scales: jax.Array | None
    gather_a: jax.Array | None
    gather_b: jax.Array | None
    sides: tuple[jax.Array, ...]

    @classmethod
    def read(cls, operands: Sequence, *, scale_mode: str = "none", gather_mode: str = "none") -> TgmmOperands:
        """`operands` by name, as a composite's attributes lay them."""
        scaled = scale_mode != "none"
        (a_scales, b_scales, gather_a, gather_b), at = _take_optional(
            operands, 3, scaled, scaled, gather_mode in ("gathered_rows", "gathered_both"),
            gather_mode in ("gathered_steps", "gathered_both"))
        return cls(operands[0], operands[1], operands[2], a_scales, b_scales, gather_a, gather_b,
                   tuple(operands[at:]))


def _joined(parts: tuple[jax.Array, ...], *, axis: int) -> jax.Array | None:
    """`parts` side by side along `axis` (`sharding.concatenated`), one part as it is, None of none."""
    return None if not parts else parts[0] if len(parts) == 1 else concatenated(parts, axis=axis)


def _tensor_scaled(acc: jax.Array, scales: tuple[jax.Array, ...]) -> jax.Array:
    """`acc` times the product of its operands' tensor scales (`float32[1]` each), before its epilogue."""
    factors = [scale.astype(jnp.float32)[0] for scale in scales]
    return acc * functools.reduce(operator.mul, factors) if factors else acc


def packing(group: int, words: int, *planes: tuple[int, int, int]) -> str:
    """A packed operand's packing as Rime reads it (`prologue_b_packing`, `gemm::Packing`): each `group`
    depths of a row in `words` 32-bit words, holding each stream's codes (`planes`, at most two, each `(bits,
    words, offset)`: codes of `bits` bits in blocks of `words` words, word `w` of a block holding its code `c`
    at depth `words * c + w` of the block, the stream's blocks of a group consecutive from word `offset` on).
    Each stream's code at a depth is a lane of the operand's program, unsigned (`hooks.program`'s
    `unsigned`). Validated and formatted through Rime's `Packing` codec (`rime.packing_format`)."""
    return _rime.packing_format(group, words, list(planes))


def _unpacked(words: jax.Array, packed: str) -> list[jax.Array]:
    """Each stream's code at each depth of `words` (`[..., rows, groups * words]` uint32, packed as `packed`
    states, `packing`'s): `[..., rows, groups * group]` uint32 each, as Rime's kernels stage them. A block of
    a stream's `held` words holds its depths `held * code + word` (`packing`), so each code is a shift of its
    word laid where its depth is, by reshapes and broadcasts: no table of words or shifts, which the
    composite would take as operands ahead of its own."""
    group, per_group, planes = _rime.packing_parse(packed)
    *lead, rows, width = words.shape
    grouped = words.reshape(*lead, rows, width // per_group, per_group)
    lanes = []
    for bits, held, offset in planes:
        codes = 32 // bits
        blocks = group // (held * codes)
        stream = lax.slice_in_dim(grouped, offset, offset + blocks * held, axis=-1)
        stream = stream.reshape(*lead, rows, width // per_group, blocks, 1, held)
        shifts = (jnp.arange(codes, dtype=jnp.uint32) * jnp.uint32(bits)).reshape(codes, 1)
        lane = (stream >> shifts) & jnp.uint32((1 << bits) - 1)
        lanes.append(lane.reshape(*lead, rows, width // per_group * group))
    return lanes


def _read_through(matrix: jax.Array, program: str | None, sides: tuple[jax.Array, ...],
                  groups: jax.Array | None = None, packed: str | None = None,
                  row_indices: jax.Array | None = None) -> jax.Array:
    """`matrix` (`[rows, K]`) read through its operand's program at each element (`dew._rime.hooks.apply`),
    as the product multiplies it: of the program's output type, zero past K never arises here. A packed
    matrix (`packed`, `packing`'s) is its words, each stream's codes the program's lanes. `row_indices`,
    when given (gathered source-row indexing, `routed_prologue_a=False`), supplies the row coordinates
    addressed by row-dependent sides."""
    if program is None:
        return matrix
    from dew._rime import hooks

    lanes = [matrix] if packed is None else _unpacked(matrix, packed)
    # A grouped matrix `[G, rows, K]` reads each group's at its group's place.
    lead = (1,) * (lanes[0].ndim - 2)
    rows = (jnp.arange(lanes[0].shape[-2], dtype=jnp.int32).reshape(*lead, -1, 1)
            if row_indices is None else row_indices.astype(jnp.int32).reshape(*lead, -1, 1))
    cols = jnp.arange(lanes[0].shape[-1], dtype=jnp.int32).reshape(*lead, 1, -1)
    if lanes[0].ndim == 3 and groups is None:
        groups = jnp.arange(lanes[0].shape[0], dtype=jnp.int32)[:, None, None]
    (made,) = hooks.apply(program, lanes, sides, rows=rows, cols=cols, groups=groups)
    return made.astype(hooks.output_dtypes(program)[0])


def _epilogue_lanes(lanes: list[jax.Array] | tuple[jax.Array, ...], program: str,
                    sides: tuple[jax.Array, ...],
                    groups: jax.Array | None = None) -> tuple[jax.Array, ...]:
    """The output and further outputs of an epilogue program at each element of `lanes`."""
    from dew._rime import hooks

    rows = jnp.arange(lanes[0].shape[0], dtype=jnp.int32)[:, None]
    cols = jnp.arange(lanes[0].shape[1], dtype=jnp.int32)[None, :]
    made = hooks.apply(program, lanes, sides, rows=rows, cols=cols, groups=groups)
    return tuple(value.astype(dtype) for value, dtype in zip(made, hooks.output_dtypes(program), strict=True))


def _epilogue_through(acc: jax.Array, epilogue: str, program: str, sides: tuple[jax.Array, ...],
                      groups: jax.Array | None = None) -> tuple[jax.Array, ...]:
    """The output and further outputs of an epilogue program at each of `acc`'s elements, its lanes
    `_lanes`'."""
    return _epilogue_lanes(_lanes(acc, epilogue), program, sides, groups=groups)


@functools.cache
def _lanes_rounded_bf16(program: str, count: int) -> bool:
    """Whether every lane node of `program` (over `count` accumulator lanes) is immediately rounded to
    bfloat16 at every consumer or stored directly as unspanned bfloat16, so a direct BF16 dot preserves the
    hook's rounding contract without materializing an FP32 accumulator tensor."""
    from dew._rime import hooks

    parsed = hooks.info(program)
    if parsed["unsigned"]:
        return False
    nodes = parsed["nodes"]
    lane_ids = {idx for idx, (op, args, _) in enumerate(nodes) if op == "lane" and args[0] < count}
    if not lane_ids:
        return False
    for op, args, tag_name in nodes:
        if op in ("lane", "side", "entry", "const", "int") or (op != "round" and not args):
            continue
        if op == "round" and tag_name == "bf16":
            continue
        if any(arg in lane_ids for arg in args):
            return False
    return not any(var in lane_ids and (dtype_tag != "bf16" or span is not None)
                   for var, dtype_tag, span in parsed["outputs"])


def _gemm_decomp(*operands: jax.Array, epilogue: str, scale_mode: str, accumulate: bool, uses_pdl: bool,
                 accurate: bool, b_layout: str = "nk", b_parts: int = 1, output_dtype: str | None = None,
                 has_a_tensor_scale: bool = False, has_b_tensor_scale: bool = False,
                 hook: str | None = None, prologue_a: str | None = None, prologue_b: str | None = None,
                 prologue_b_packing: str | None = None, requested_splits: int = 0,
                 explicit: bool = False) -> CompositeOut:
    del accumulate, uses_pdl, accurate, requested_splits, explicit
    view = GemmOperands.read(operands, grouped=False, scale_mode=scale_mode, b_parts=b_parts,
                             has_a_tensor_scale=has_a_tensor_scale, has_b_tensor_scale=has_b_tensor_scale,
                             hook=hook, prologue_a=prologue_a, prologue_b=prologue_b)
    b_in = view.b if view.b1 is None else jnp.concatenate(view.halves, axis=1 if b_layout == "kn" else 0)
    a_eff, b, out_dt = view.decoded(view.a, b_in, _joined(view.b_scales, axis=1), scale_mode=scale_mode,
                                    output_dtype=output_dtype)
    a_eff = _read_through(a_eff, prologue_a, view.a_sides)
    b_rows = _read_through(b.T if b_layout == "kn" else b, prologue_b, view.b_sides,
                           packed=prologue_b_packing)
    acc = lax.dot_general(a_eff, b_rows, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32)
    acc = _tensor_scaled(acc, view.tensor_scales)
    if hook is None:
        return _rounded_sums(acc, epilogue, out_dt)
    made = _epilogue_through(acc, epilogue, hook, view.e_sides)
    return made[0] if len(made) == 1 else made


def _gemm_inlined(a: jax.Array, b: jax.Array, *extra: jax.Array, **attrs) -> CompositeOut:
    """`_gemm_decomp`'s value as XLA runs it on a GPU whose bf16 dense products Rime leaves to it: direct
    bf16 cuBLASLt dots whenever the output or hook already rounds accumulator lanes to bf16, and separate
    gate/up dots for `b_parts=2` so XLA never concatenates weight matrices or materializes a wide FP32
    intermediate tensor."""
    from dew.nn.kernels.gemm_xla import direct_dtype

    scale_mode = attrs.get("scale_mode", "none")
    b_parts = attrs.get("b_parts", 1)
    epilogue = attrs.get("epilogue", "plain")
    hook = attrs.get("hook")
    out_tag = attrs.get("output_dtype")
    at = 0 if attrs.get("b_layout") == "kn" else 1
    plain_inputs = (
        not attrs.get("accurate") and scale_mode == "none"
        and not attrs.get("has_a_tensor_scale") and not attrs.get("has_b_tensor_scale")
        and all(attrs.get(p) is None for p in ("prologue_a", "prologue_b"))
    )
    if not plain_inputs:
        return _gemm_decomp(a, b, *extra, **attrs)
    if b_parts == 1:
        if (not extra and hook is None and epilogue == "plain" and out_tag in (None, "bf16")
                and direct_dtype(a, 1, b, at, jnp.bfloat16, None, None) == jnp.bfloat16):
            return lax.dot_general(a, b, (((1,), (at,)), ((), ())), preferred_element_type=jnp.bfloat16)
        if (hook is not None and epilogue == "plain" and _lanes_rounded_bf16(hook, 1)
                and direct_dtype(a, 1, b, at, jnp.bfloat16, None, None) == jnp.bfloat16):
            acc = lax.dot_general(a, b, (((1,), (at,)), ((), ())), preferred_element_type=jnp.bfloat16)
            made = _epilogue_lanes((acc,), hook, GemmOperands.read((a, b, *extra), grouped=False,
                                                                   hook=hook).e_sides)
            return made[0] if len(made) == 1 else made
        return _gemm_decomp(a, b, *extra, **attrs)
    if b_parts == 2:
        view = GemmOperands.read((a, b, *extra), grouped=False, b_parts=2, hook=hook)
        _, b1 = view.halves
        both_bf16 = (direct_dtype(a, 1, b, at, jnp.bfloat16, None, None) == jnp.bfloat16
                     and direct_dtype(a, 1, b1, at, jnp.bfloat16, None, None) == jnp.bfloat16)
        lane_count = 2 if epilogue != "plain" else 1
        can_bf16 = both_bf16 and (
            _lanes_rounded_bf16(hook, lane_count) if hook is not None
            else (epilogue == "plain" and out_tag in (None, "bf16"))
        )
        dot_dt = jnp.bfloat16 if can_bf16 else jnp.float32
        first = lax.dot_general(a, b, (((1,), (at,)), ((), ())), preferred_element_type=dot_dt)
        second = lax.dot_general(a, b1, (((1,), (at,)), ((), ())), preferred_element_type=dot_dt)
        if hook is None:
            out_dt = _dtype_from_tag(out_tag) if out_tag is not None else a.dtype
            if epilogue == "swiglu":
                return (_silu_f32(first.astype(jnp.float32)) * second.astype(jnp.float32)).astype(out_dt)
            return jnp.concatenate([first, second], axis=-1).astype(out_dt)
        lanes = (first, second) if lane_count == 2 else (jnp.concatenate([first, second], axis=-1),)
        made = _epilogue_lanes(lanes, hook, view.e_sides)
        return made[0] if len(made) == 1 else made
    return _gemm_decomp(a, b, *extra, **attrs)


def _parts_asked() -> int | None:
    """The parts a product asks Rime to sum its depth in: one under deterministic ops
    (`deterministic_ops_requested`), where blocks each adding their own part to the output as they end would
    leave its sum no one order; else as many as Rime's planner takes (None)."""
    return 1 if deterministic_ops_requested() else None


def _scaled_width(operand: jax.Array | jax.ShapeDtypeStruct, axis: int, scale_mode: str,
                  nvfp4_modes: tuple[str, ...]) -> int:
    """Operand extent along `axis`, accounting for packed 2-per-byte NVFP4 uint8 storage."""
    extent = operand.shape[axis]
    return extent * 2 if scale_mode in nvfp4_modes and operand.dtype == jnp.uint8 else extent


def _gemm_work(decomposition: Callable, operands: tuple[jax.ShapeDtypeStruct, ...], *,
               scale_mode: str = "none", b_layout: str = "nk", b_parts: int = 1,
               **attrs: AttrInput) -> Work:
    del decomposition, attrs
    view = GemmOperands.read(operands, grouped=False, scale_mode=scale_mode, b_parts=b_parts)
    return _product_work(view, view.a.shape[0], scale_mode, b_axis=1 if b_layout == "kn" else 0,
                         b_layout=b_layout, bounded=False)


def _product_work(view: GemmOperands, rows: int, scale_mode: str, *, b_axis: int, b_layout: str,
                  bounded: bool) -> Work:
    """A product's work of `rows` rows (`view`'s, or its gathered ones): each row's depths (`depths`, NVFP4's
    codes two to a byte) times the columns of each half it lays side by side (`halves`)."""
    k = sum(_scaled_width(part, 1, scale_mode, ("block_scaled_nvfp4",)) for part in view.depths)
    b_modes = ("block_scaled_nvfp4", "nvfp4_w") if b_layout == "kn" else ()
    n = sum(_scaled_width(part, b_axis, scale_mode, b_modes) for part in view.halves)
    flops = float(2 * rows * n * k)
    return Work(flops, flops, bounded=bounded)


def gemm(a: jax.Array, b: jax.Array, *extra: jax.Array, b1: jax.Array | None = None,
         epilogue: str = "plain", scale_mode: str = "none", uses_pdl: bool = False,
         accurate: bool | None = None, b_layout: str = "nk", output_dtype: jnp.dtype | None = None,
         has_a_tensor_scale: bool = False, has_b_tensor_scale: bool = False, hook: str | None = None,
         prologue_a: str | None = None, prologue_b: str | None = None,
         prologue_b_packing: str | None = None, explicit: bool = False) -> CompositeOut:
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
    # Rime infers an accumulator from the operands where none is stated.
    return _emit_inlined(
        "rime.gemm", _gemm_decomp, _gemm_inlined, a, b, *(() if b1 is None else (b1,)), *extra,
        work=_gemm_work, epilogue=epilogue, scale_mode=scale_mode, accumulate=False, uses_pdl=uses_pdl,
        accurate=accurate, b_layout=("kn" if b_layout == "kn" else None),
        b_parts=(2 if b1 is not None else None),
        output_dtype=_dtype_tag(output_dtype) if output_dtype is not None else None,
        has_a_tensor_scale=(True if has_a_tensor_scale else None),
        has_b_tensor_scale=(True if has_b_tensor_scale else None),
        hook=hook, prologue_a=prologue_a, prologue_b=prologue_b, prologue_b_packing=prologue_b_packing,
        requested_splits=_parts_asked(), explicit=(True if explicit else None),
    )


def _row_groups(offsets: jax.Array, rows: int) -> jax.Array:
    """Each of `rows` rows' group under half-open bounds (`offsets[g] <= row < offsets[g + 1]`), a valid
    index for every row: a row before the first bound or past the last, which no group holds and the native
    kernels never read, takes the nearest group's."""
    found = jnp.searchsorted(offsets[1:], jnp.arange(rows, dtype=jnp.int32), side="right")
    return jnp.minimum(found, offsets.shape[0] - 2)


def _grouped_gmm_decomp(*operands: jax.Array, epilogue: str, scale_mode: str, gather_mode: str,
                        accumulate: bool, uses_pdl: bool, accurate: bool, b_layout: str = "nk",
                        b_parts: int = 1, k_parts: int = 1, output_dtype: str | None = None,
                        has_a_tensor_scale: bool = False, has_b_tensor_scale: bool = False,
                        hook: str | None = None, prologue_a: str | None = None,
                        prologue_b: str | None = None, prologue_b_packing: str | None = None,
                        first: bool = False, scatter: bool = False,
                        routed_prologue_a: bool = False) -> CompositeOut:
    from dew.nn.kernels.xla_products import ragged_placement

    del accumulate, uses_pdl, accurate
    view = GemmOperands.read(operands, grouped=True, scale_mode=scale_mode, gather_mode=gather_mode,
                             b_parts=b_parts, k_parts=k_parts, has_a_tensor_scale=has_a_tensor_scale,
                             has_b_tensor_scale=has_b_tensor_scale, hook=hook, prologue_a=prologue_a,
                             prologue_b=prologue_b, first=first, scatter=scatter)
    # A K-pair's rows and matrices joined along their depth, a B-pair's halves along the output's columns, the
    # block scales of a coded bank a half each.
    if view.a1 is not None and view.b1 is not None:
        a_in = jnp.concatenate(view.depths, axis=1)
        w_in = jnp.concatenate([view.b, view.b1], axis=1 if b_layout == "kn" else 2)
    else:
        a_in = view.a
        w_in = view.b if view.b1 is None else concatenated(view.halves, axis=2 if b_layout == "kn" else 1)
    a_eff, w, out_dt = view.decoded(a_in, w_in, _joined(view.b_scales, axis=1), scale_mode=scale_mode,
                                    output_dtype=output_dtype)
    offsets, bank_first, rows_at, gather_idx = view.offsets, view.first, view.scatter, view.gather
    e_sides, a_sides, b_sides, tensor_scales = view.e_sides, view.a_sides, view.b_sides, view.tensor_scales
    assert offsets is not None
    groups = offsets.shape[0] - 1
    if bank_first is not None:
        # A bank's matrices from `first` on: group `g` multiplies matrix `first + g`.
        w = lax.dynamic_slice_in_dim(w, bank_first[0], groups, axis=0)
    group_ids = _row_groups(offsets, a_eff.shape[0])
    row_indices = None if routed_prologue_a else gather_idx
    a_eff = _read_through(a_eff, prologue_a, a_sides, group_ids[:, None], row_indices=row_indices)
    # Each group's matrix as `[N, K]` rows, as a program reads them (`_read_through`), whichever way it lies.
    # Grouped `prologue_b` sides are laid over the full bank (`W`'s dim 0) and indexed at `first + g`.
    b_groups = (None if bank_first is None
                else (bank_first[0] + jnp.arange(groups, dtype=jnp.int32))[:, None, None])
    w = _read_through(jnp.swapaxes(w, 1, 2) if b_layout == "kn" else w, prologue_b, b_sides,
                      groups=b_groups, packed=prologue_b_packing)

    sizes = jnp.diff(offsets).astype(jnp.int32)
    # A single matrix `[1, N, K]` shared across `G > 1` logical groups (`shared_matrix`, row 20922):
    # every routed row multiplies matrix 0 (leaving rows past `offsets[-1]` zero) while prologue/epilogue
    # hooks still index `[G, ...]` sides by each row's logical group `group_ids`.
    dot_sizes = (jnp.sum(sizes, keepdims=True)
                 if (bank_first is None and w.shape[0] == 1 and groups > 1) else sizes)
    acc = lax.ragged_dot(
        a_eff, jnp.swapaxes(w, 1, 2), dot_sizes,
        preferred_element_type=jnp.float32,
        out_sharding=ragged_placement(((a_eff, 0), (w, 1)), dot_sizes),
    )
    acc = _tensor_scaled(acc, tensor_scales)
    if hook is None:
        made = _rounded_sums(acc, epilogue, out_dt)
        return made if rows_at is None else _scatter_rows(made, rows_at)
    # A row outside every group runs the program at a zero sum (the product's rows there), its sides the
    # nearest group's (`_row_groups`), as the kernel runs it.
    made = _epilogue_through(acc, epilogue, hook, e_sides, group_ids[:, None])
    if rows_at is not None:
        from dew._rime import hooks

        made = tuple(_scatter_rows(output, rows_at, summed=span is not None)
                     for output, (_, _, span) in zip(made, hooks.info(hook)["outputs"], strict=True))
    return made[0] if len(made) == 1 else made


def _scatter_rows(value: jax.Array, rows_at: jax.Array, *, summed: bool = False) -> jax.Array:
    """A summed output holds the partials for one row in a column."""
    index = (slice(None), rows_at) if summed else rows_at
    return jnp.zeros_like(value).at[index].set(value, unique_indices=True)


def _grouped_gmm_work(decomposition: Callable, operands: tuple[jax.ShapeDtypeStruct, ...], *,
                      scale_mode: str = "none", gather_mode: str = "none", b_layout: str = "nk",
                      b_parts: int = 1, k_parts: int = 1, **attrs: AttrInput) -> Work:
    del decomposition, attrs
    view = GemmOperands.read(operands, grouped=True, scale_mode=scale_mode, gather_mode=gather_mode,
                             b_parts=b_parts, k_parts=k_parts)
    rows = (view.a if view.gather is None else view.gather).shape[0]
    return _product_work(view, rows, scale_mode, b_axis=2 if b_layout == "kn" else 1, b_layout=b_layout,
                         bounded=True)


def grouped_gmm(a: jax.Array, w: jax.Array, group_offsets: jax.Array, *extra: jax.Array,
                a1: jax.Array | None = None, w1: jax.Array | None = None, epilogue: str = "plain",
                scale_mode: str = "none", gather_mode: str = "none", uses_pdl: bool = False,
                accurate: bool | None = None, b_layout: str = "nk", output_dtype: jnp.dtype | None = None,
                has_a_tensor_scale: bool = False, has_b_tensor_scale: bool = False,
                hook: str | None = None, prologue_a: str | None = None,
                prologue_b: str | None = None, prologue_b_packing: str | None = None,
                first: jax.Array | None = None, scatter: jax.Array | None = None,
                routed_prologue_a: bool = False) -> CompositeOut:
    """Emit `rime.grouped_gmm` over `W[G, N, K]` (`b_layout='nk'`; `[G, N, words]` packed as
    `prologue_b_packing` states) or `W[G, K, N]` (`'kn'`), or a single matrix `W[1, ...]` shared across
    `G > 1` logical groups (`first is None`, `shared_matrix`, row 20922): when `w1` is given without `a1`
    (`b_parts=2`), `w` and `w1` are the two halves of a gated weight bank side by side, the block scales of a
    coded one a half each, `w`'s then `w1`'s, after A's; when both `a1` and `w1` are given (`k_parts=2`),
    computes `a @ w^T + a1 @ w1^T` in one accumulator with operand order `(a, w, a1, w1, group_offsets)`; its
    element programs as `gemm`'s; where `first` (an `int32[1]`) is given, `W` a bank whose matrix `first + g`
    group `g` multiplies; where `scatter` (an `int32[rows]` permutation) is given, the product's row `r` at
    the output's row `scatter[r]`, every output alike; both after every other operand, in that order."""
    if b_layout not in ("nk", "kn"):
        raise ValueError(f"Unsupported b_layout: {b_layout!r} (expected 'nk' or 'kn')")
    if gather_mode not in ("none", "gathered_rows"):
        raise ValueError(f"Unsupported gather_mode: {gather_mode!r} (expected 'none' or 'gathered_rows')")
    if a1 is not None and w1 is None:
        raise ValueError("k_parts=2 requires both a1 and w1")
    if a1 is not None and w1 is not None:
        k_parted, b_parted = True, False
        lead: tuple[jax.Array, ...] = (a, w, a1, w1)
    elif w1 is not None:
        k_parted, b_parted = False, True
        lead = (a, w, w1)
    else:
        k_parted, b_parted = False, False
        lead = (a, w)
    # Its work its rows' products, each against its group's matrix, the most its groups' sizes take.
    return _emit_working(
        "rime.grouped_gmm", _grouped_gmm_decomp, _grouped_gmm_work, *lead, group_offsets, *extra,
        *(() if first is None else (jnp.asarray(first, jnp.int32).reshape(1),)),
        *(() if scatter is None else (jnp.asarray(scatter, jnp.int32),)),
        epilogue=epilogue, scale_mode=scale_mode, gather_mode=gather_mode, accumulate=False,
        uses_pdl=uses_pdl, accurate=accurate,
        b_layout=("kn" if b_layout == "kn" else None), b_parts=(2 if b_parted else None),
        k_parts=(2 if k_parted else None),
        output_dtype=_dtype_tag(output_dtype) if output_dtype is not None else None,
        has_a_tensor_scale=(True if has_a_tensor_scale else None),
        has_b_tensor_scale=(True if has_b_tensor_scale else None),
        hook=hook, prologue_a=prologue_a, prologue_b=prologue_b, prologue_b_packing=prologue_b_packing,
        first=True if first is not None else None, scatter=True if scatter is not None else None,
        routed_prologue_a=True if routed_prologue_a else None)


def _batched_gemm_decomp(a: jax.Array, b: jax.Array, *, uses_pdl: bool, accurate: bool,
                         output_dtype: str | None = None) -> jax.Array:
    del uses_pdl, accurate
    out_dt = _dtype_from_tag(output_dtype) if output_dtype is not None else a.dtype
    return lax.dot_general(a, b, (((2,), (2,)), ((0,), (0,))),
                           preferred_element_type=jnp.float32).astype(out_dt)


def _batched_gemm_inlined(a: jax.Array, b: jax.Array, *, uses_pdl: bool, accurate: bool,
                          output_dtype: str | None = None) -> jax.Array:
    """Direct BF16 batched cuBLASLt dot when Rime defers a plain BF16 `rime.batched_gemm` to XLA."""
    from dew.nn.kernels.gemm_xla import direct_dtype

    if (not accurate and output_dtype in (None, "bf16")
            and direct_dtype(a, 2, b, 2, jnp.bfloat16, None, None, batch=((0,), (0,))) == jnp.bfloat16):
        return lax.dot_general(a, b, (((2,), (2,)), ((0,), (0,))), preferred_element_type=jnp.bfloat16)
    return _batched_gemm_decomp(a, b, uses_pdl=uses_pdl, accurate=accurate, output_dtype=output_dtype)


def _batched_gemm_work(decomposition: Callable, operands: tuple[jax.ShapeDtypeStruct, ...],
                       **attrs: AttrInput) -> Work:
    del decomposition, attrs
    a, b = operands[0], operands[1]
    flops = float(2 * a.shape[0] * a.shape[1] * b.shape[1] * a.shape[2])
    return Work(flops, flops, bounded=False)


def batched_gemm(a: jax.Array, b: jax.Array, *, uses_pdl: bool = False, accurate: bool | None = None,
                 output_dtype: jnp.dtype | None = None) -> jax.Array:
    """Emit `rime.batched_gemm` for `Y[B, M, N] = A[B, M, K] @ B[B, N, K]^T`."""
    return _emit_inlined("rime.batched_gemm", _batched_gemm_decomp, _batched_gemm_inlined, a, b,
                         work=_batched_gemm_work, uses_pdl=uses_pdl, accurate=accurate,
                         output_dtype=_dtype_tag(output_dtype) if output_dtype is not None else None)


def _grouped_tgmm_decomp(*operands: jax.Array, scale_mode: str = "none", gather_mode: str, accumulate: bool,
                         uses_pdl: bool, accurate: bool, output_dtype: str | None = None,
                         hook: str | None = None, requested_splits: int = 0) -> jax.Array:
    from dew.nn.kernels.xla_products import CONTRACTED_ROWS, ragged_placement

    del accumulate, uses_pdl, accurate, requested_splits
    view = TgmmOperands.read(operands, scale_mode=scale_mode, gather_mode=gather_mode)
    a, b, offsets, a_scales, b_scales = view.a, view.b, view.offsets, view.a_scales, view.b_scales
    out_dt = _dtype_from_tag(output_dtype) if output_dtype is not None else a.dtype
    if a_scales is not None and b_scales is not None:
        a = _kernel_gradient_operand(a, a_scales, scale_mode)
        b = _kernel_gradient_operand(b, b_scales, scale_mode)
    a_eff = rows_taken(a, view.gather_a) if view.gather_a is not None else a
    b_eff = rows_taken(b, view.gather_b) if view.gather_b is not None else b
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
        (dw,) = hooks.apply(hook, [dw], view.sides,
                            rows=jnp.arange(rows_n, dtype=jnp.int32)[None, :, None],
                            cols=jnp.arange(cols_k, dtype=jnp.int32)[None, None, :],
                            groups=jnp.arange(groups, dtype=jnp.int32)[:, None, None])
    return dw.astype(out_dt)


def _tgmm_work(operands: tuple[jax.ShapeDtypeStruct, ...], *, scale_mode: str = "none",
               gather_mode: str = "none", bounded: bool) -> Work:
    view = TgmmOperands.read(operands, scale_mode=scale_mode, gather_mode=gather_mode)
    a, b = view.a, view.b
    if scale_mode in ("block_scaled_mxfp8", "block_scaled_nvfp4"):
        a_rows = _scaled_width(a, 1, scale_mode, ("block_scaled_nvfp4",))
        n, k = a.shape[0], b.shape[0]
    else:
        a_rows, n, k = a.shape[0], a.shape[1], b.shape[1]
    m = a_rows if view.gather_a is None else view.gather_a.shape[0]
    flops = float(2 * m * n * k)
    return Work(flops, flops, bounded=bounded)


def _whole_tgmm_work(decomposition: Callable, operands: tuple[jax.ShapeDtypeStruct, ...], *,
                     scale_mode: str = "none", gather_mode: str = "none",
                     **attrs: AttrInput) -> Work:
    """`rime.grouped_tgmm`'s work where its groups hold every row (`whole`, a dense kernel gradient's one
    group): each row's product into its group's matrix once, its rows' codes decoded however laid."""
    del decomposition, attrs
    return _tgmm_work(operands, scale_mode=scale_mode, gather_mode=gather_mode, bounded=False)


def _grouped_tgmm_work(decomposition: Callable, operands: tuple[jax.ShapeDtypeStruct, ...], *,
                       scale_mode: str = "none", gather_mode: str = "none",
                       **attrs: AttrInput) -> Work:
    """`_whole_tgmm_work`, the most its groups take where their sizes are data (a routed bank's)."""
    del decomposition, attrs
    return _tgmm_work(operands, scale_mode=scale_mode, gather_mode=gather_mode, bounded=True)


def _kernel_gradient_operand(x: jax.Array, scales: jax.Array, scale_mode: str) -> jax.Array:
    """A scaled kernel gradient's operand in FP32, its rows first (`[M, N]`): blockwise FP8 codes `[M, N]`
    each 128-row step's scaled by its columns' (`scales`, `[M / 128, N]`); block-scaled codes transposed
    (`[N, M]`, the rows they contract their blocks' depth) decoded along their rows
    (`_dequantize_gemm_operand`) and turned."""
    if scale_mode == "step_scales_1x128":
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
                 scale_mode: str = "none", gather_mode: str = "none", uses_pdl: bool = False,
                 accurate: bool | None = None, output_dtype: jnp.dtype | None = None,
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
                         accumulate=False, uses_pdl=uses_pdl, accurate=accurate,
                         output_dtype=_dtype_tag(output_dtype) if output_dtype is not None else None,
                         hook=hook, requested_splits=_parts_asked())


def _splitk_gemv_decomp(x: jax.Array, w: jax.Array, *, epilogue: str, routed: bool, accumulate: bool,
                        requested_splits: int, uses_pdl: bool, accurate: bool,
                        output_dtype: str | None = None) -> jax.Array:
    del routed, accumulate, uses_pdl, accurate
    acc = lax.dot_general(x, w, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32)
    if requested_splits > 1:
        lanes = _lanes(acc, epilogue)
        return _first_split(jnp.stack(lanes, axis=1) if len(lanes) > 1 else acc, requested_splits, 1)
    out_dt = _dtype_from_tag(output_dtype) if output_dtype is not None else x.dtype
    return _rounded_sums(acc, epilogue, out_dt)


def _pair_nk_work(decomposition: Callable, operands: tuple[jax.ShapeDtypeStruct, ...],
                  **attrs: AttrInput) -> Work:
    del decomposition, attrs
    x, w = operands[0], operands[1]
    flops = float(2 * x.shape[0] * w.shape[0] * x.shape[1])
    return Work(flops, flops, bounded=False)


def splitk_gemv(x: jax.Array, w: jax.Array, *, epilogue: str = "plain", requested_splits: int = 1,
                uses_pdl: bool = False, accurate: bool | None = None,
                output_dtype: jnp.dtype | None = None) -> jax.Array:
    """Emit `rime.splitk_gemv` for skinny-M dense `[N, K]` decode."""
    # Rime infers routes and an accumulator from the operands where neither is stated.
    return _emit_working(
        "rime.splitk_gemv", _splitk_gemv_decomp, _pair_nk_work, x, w, epilogue=epilogue, routed=False,
        accumulate=False, requested_splits=requested_splits, uses_pdl=uses_pdl,
        # A split's partials take no activation, whose forms its merge states (Rime refuses them here).
        accurate=accurate if requested_splits <= 1 else bool(accurate),
        output_dtype=_dtype_tag(output_dtype) if output_dtype is not None else None)


def _merge_gemv(partials: jax.Array, *, output_dtype: str, io_dtype: str, accurate: bool) -> jax.Array:
    del io_dtype, accurate
    return jnp.sum(partials, axis=1).astype(_dtype_from_tag(output_dtype))


def splitk_gemv_merge(partials: jax.Array, *, io_dtype: jnp.dtype, output_dtype: jnp.dtype) -> jax.Array:
    """Sum a dense GEMV's [rows, splits, width] FP32 partials and round once to the output type."""
    return _emit_working("rime.splitk_gemv_merge", _merge_gemv, zero_work, partials,
                         io_dtype=_dtype_tag(io_dtype), output_dtype=_dtype_tag(output_dtype))


def _syrk_decomp(a: jax.Array, *, uses_pdl: bool, output_dtype: str | None = None) -> jax.Array:
    del uses_pdl
    out_dt = _dtype_from_tag(output_dtype) if output_dtype is not None else a.dtype
    return lax.dot_general(a, a, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32).astype(out_dt)


def _syrk_work(decomposition: Callable, operands: tuple[jax.ShapeDtypeStruct, ...],
               **attrs: AttrInput) -> Work:
    del decomposition, attrs
    a = operands[0]
    flops = float(2 * a.shape[0] * a.shape[0] * a.shape[1])
    return Work(flops, flops, bounded=False)


def syrk(a: jax.Array, *, uses_pdl: bool = False, output_dtype: jnp.dtype | None = None) -> jax.Array:
    """Emit `rime.syrk`: the symmetric `C[M, M] = A[M, K] @ A[M, K]^T`, its fp32 sums rounded once to
    `output_dtype` (`a`'s by default). Rime's kernel forms each tile on and below the diagonal once and
    stores its mirror too, so `C` is whole."""
    return _emit_working("rime.syrk", _syrk_decomp, _syrk_work, a, uses_pdl=uses_pdl,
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
    return _emit_working(
        "rime.linear_ce", _linear_ce_decomp, _pair_nk_work, *ops,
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
    return _emit_working(
        "rime.linear_ce_merge", _linear_ce_merge_decomp, zero_work, *ops, vocab_size=vocab_size,
        emit_best=in_b is not None, keep_oob_logsumexp=True if keep_oob_logsumexp else None,
        accurate=accurate, uses_pdl=uses_pdl)
