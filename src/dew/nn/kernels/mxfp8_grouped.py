"""Prepacked MXFP8 (`formats.MxFp8Bank`) grouped MoE kernels on Pallas Triton with a 1D valid-route tile
schedule: reads 1.03125 bytes/param (E4M3 codes + E8M0 scales per 32 depths) directly for arbitrary
`group_sizes` with zero 128-row padding waste, optional in-place layer indexing for scanned banks (zero
per-layer slicing), in-kernel zero-initialization of unwritten rows for EP/dropped routes, and fused
`gate_proj` + `up_proj` + gated activation in one shared launch driver (row 19342)."""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import math
import operator
from collections.abc import Sequence
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton
from jax.sharding import PartitionSpec as P

from dew.algebra.error import triton_dot
from dew.mesh import LogicalAxes, explicit_placement, logical_spec, mesh_axes, spec_partitions
from dew.nn import activations
from dew.nn.kernels import formats, generation, launches, selection
from dew.nn.kernels.formats import MxFp8Bank
from dew.nn.kernels.templates import outputs, product
from dew.nn.kernels.templates.gemm import Gather, gather_rows, launched_whole
from dew.nn.sharding import automatic_axes, manual_map, ordered_axes, typed_mesh

BLOCK_M = 16
BLOCK_N = 64
BLOCK_K = 64
MX_GROUP = product.MXFP8.depth
_NATIVE_DTYPES = (jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float16))
_DEFAULT_PRECISIONS = (None, jax.lax.Precision.DEFAULT)
_GATED_ACTIVATIONS = frozenset({"swiglu", "geglu", "geglu_exact"})
_NAMED_KERNELS = (None, "xla", "vector")


def _activated(values, dtype, activation, limit):
    """A paired tile's gated activation of its accumulators (`values`, the gate's and the up's) rounded to
    `dtype`, its hook's program inlined on the tile."""
    from dew.nn.kernels.fused_gemm import _inlined

    hook = activations.relu2 if activation == "relu2" else activations.gated_hook(activation, limit)
    args = tuple(value.astype(dtype) for value in values)
    program = jax.make_jaxpr(hook)(*(jax.ShapeDtypeStruct(v.shape, dtype) for v in args))
    return _inlined(program, *args)[0]


@dataclasses.dataclass(frozen=True)
class MxFp8GroupedCase:
    """Facts deciding whether a prepacked `MxFp8Bank` grouped projection runs on Pallas Triton or decoded
    XLA `ragged_dot` (`MXFP8_GROUPED`)."""

    compute_dt: jnp.dtype
    precision: Any
    whole: bool
    interpret: bool
    activation: str | None = None


MXFP8_VECTOR: selection.Kernel[MxFp8GroupedCase] = selection.Kernel(
    "vector",
    (
        selection.Requirement(
            "triton",
            lambda c: c.interpret or generation.triton_runs(),
            "Pallas Triton prepacked MXFP8 grouped GEMM requires CUDA sm80+ or ROCm; sm75/CPU run XLA",
            row="ledger 19342",
        ),
        selection.Requirement(
            "sharding",
            lambda c: c.whole,
            "a mesh axis or operand placement splits the call: decoded XLA ragged_dot partitions it, "
            "whereas Pallas Triton reads its operands whole",
            row="ledger 19342",
        ),
        selection.Requirement(
            "dtype",
            lambda c: c.compute_dt in _NATIVE_DTYPES,
            lambda c: f"prepacked MXFP8 Triton runs in bf16/fp16, not {c.compute_dt}",
            row="ledger 19342",
        ),
        selection.Requirement(
            "precision",
            lambda c: c.precision in _DEFAULT_PRECISIONS,
            "prepacked MXFP8 Triton requires default matmul precision; non-default precision runs XLA",
            row="ledger 19342",
        ),
        selection.Requirement(
            "activation",
            lambda c: c.activation is None or c.activation in _GATED_ACTIVATIONS,
            lambda c: f"fused MXFP8 gated kernel takes {sorted(_GATED_ACTIVATIONS)}, not {c.activation!r}",
            row="ledger 19342",
        ),
    ),
    generic=True,
)

MXFP8_GROUPED: selection.Op[MxFp8GroupedCase] = selection.Op(
    generation.Choice.GROUPED_MATMUL,
    (selection.Kernel("xla", (), generic=True, portable=True), MXFP8_VECTOR),
    preferred=lambda _: MXFP8_VECTOR.name,
)
"""Canonical grouped selector for prepacked `MxFp8Bank` projections: Pallas Triton on sm80+/ROCm whole-shard
16-bit default-precision calls, else decoded XLA `ragged_dot` (partitioned cleanly over remaining mesh axes
and supported on T4/sm75 and CPU)."""


def admits_named() -> bool:
    """Whether the active `GROUPED_MATMUL` selection targets `MXFP8_GROUPED` rather than another named
    grouped kernel (such as `'rime'` or `'mosaic'`)."""
    return generation.kernel_named(generation.Choice.GROUPED_MATMUL) in _NAMED_KERNELS


def gated_refusal(compute_dt, precision, whole: bool, activation: str | None) -> selection.Refusal | None:
    """Refusal reason for fused `mxfp8_grouped_gated` under the active target and `GROUPED_MATMUL` choice,
    consumed by `dew.nn.gated_mlp.GatedCase.launch_refusal` so `GATED_MLP` owns the fused/apart decision."""
    if not admits_named():
        return selection.Refusal("grouped_matmul", "explicitly named grouped kernel handles decoded weights")
    if generation.kernel_named(generation.Choice.GROUPED_MATMUL) == "xla":
        return selection.Refusal("grouped_matmul", "grouped_matmul='xla' runs decoded projections apart")
    return MXFP8_VECTOR.refused(
        MxFp8GroupedCase(jnp.dtype(compute_dt), precision, whole=whole, interpret=False,
                         activation=activation))


def _tile_schedule(
    group_sizes: jax.Array, total_rows: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Build static-shape 1D valid-route tile metadata `(tile_expert, tile_start, tile_end, total_tiles,
    live_rows)` so zero CTAs compute over empty experts while idle tail CTAs zero unwritten rows `[live_rows,
    total_rows)` in the same fixed CUDA-graph-safe grid."""
    num_experts = group_sizes.shape[0]
    counts = (group_sizes + (BLOCK_M - 1)) // BLOCK_M
    tile_ends = jnp.cumsum(counts, dtype=jnp.int32)
    tile_starts_by_e = tile_ends - counts
    row_ends_by_e = jnp.cumsum(group_sizes, dtype=jnp.int32)
    row_starts_by_e = row_ends_by_e - group_sizes
    max_tiles = (total_rows + BLOCK_M - 1) // BLOCK_M + num_experts
    tids = jnp.arange(max_tiles, dtype=jnp.int32)
    exp_ids = jnp.minimum(
        jnp.searchsorted(tile_ends, tids, side="right").astype(jnp.int32),
        num_experts - 1,
    )
    local_tile = tids - tile_starts_by_e[exp_ids]
    row_start = row_starts_by_e[exp_ids] + local_tile * BLOCK_M
    row_end = row_ends_by_e[exp_ids]
    return exp_ids, row_start, row_end, tile_ends[-1:], row_ends_by_e[-1:]


def _load_mx_tile(
    codes_ref, scales_ref, layer_idx, exp, n_offs, k_offs, ks_offs, n_mask, k_mask, ks_mask,
    compute_dt: jnp.dtype,
) -> jax.Array:
    """Load one `[BLOCK_N, BLOCK_K]` OCP MXFP8 weight tile (with optional leading `layer_idx` for scanned
    banks) and decode to `compute_dt` via canonical `formats.decode_mx_tile` (row 19578)."""
    prefix = () if layer_idx is None else (layer_idx,)
    c = triton.load(
        codes_ref.at[(*prefix, exp, n_offs[:, None], k_offs[None, :])],
        mask=n_mask[:, None] & k_mask[None, :],
        other=jnp.zeros((), jnp.float8_e4m3fn),
    )
    s = triton.load(
        scales_ref.at[(*prefix, exp, n_offs[:, None], ks_offs[None, :])],
        mask=n_mask[:, None] & ks_mask[None, :],
        other=jnp.uint8(127),
    )
    return formats.decode_mx_tile(c, s, compute_dt)


def _zero_tail_tile(out_ref, tid, total_tiles, live_rows, total_rows: int, n_offs, n_mask,
                    pad_dst: int, out_dt: jnp.dtype) -> None:
    """Zero one `BLOCK_M` slice of unwritten tail rows `[live_rows, total_rows)` using surplus grid CTAs."""
    z_start = live_rows + (tid - total_tiles) * BLOCK_M

    def write_zeros():
        m_offs = z_start + jnp.arange(BLOCK_M)
        m_mask = m_offs < total_rows
        dst_m = jnp.where(m_mask, m_offs, pad_dst)
        triton.store(
            out_ref.at[dst_m[:, None], n_offs[None, :]],
            jnp.zeros((BLOCK_M, BLOCK_N), out_dt),
            mask=m_mask[:, None] & n_mask[None, :],
        )

    pl.when(z_start < total_rows)(write_zeros)


def _xla_grouped_gemm(
    x: jax.Array, bank: MxFp8Bank, sizes_i32: jax.Array, *,
    compute_dt: jnp.dtype, out_dt: jnp.dtype, precision, layer: jax.Array | None,
    gather: jax.Array | None, scatter: jax.Array | None, bias: jax.Array | None, total_rows: int,
) -> jax.Array:
    """Portable decoded `xla_ragged_dot` path preserving Explicit sharding, precision rules, fp32 bias,
    and scatter (row 19527)."""
    from dew.nn.kernels import xla_products

    selected = launches.tied(bank.layer(layer) if layer is not None else bank, x)
    rows = x[gather] if gather is not None else x
    live_mask = jnp.arange(total_rows, dtype=jnp.int32) < jnp.sum(sizes_i32)
    summed = xla_products.xla_ragged_dot(
        rows.astype(compute_dt), selected.decoded(compute_dt), sizes_i32,
        precision=precision, preferred_element_type=jnp.float32,
    )
    if bias is not None:
        b_f32 = bias.astype(compute_dt).astype(jnp.float32)
        ids = jnp.repeat(
            jnp.arange(sizes_i32.shape[0], dtype=jnp.int32), sizes_i32, total_repeat_length=total_rows,
        )
        summed = summed + jnp.where(live_mask[:, None], b_f32[ids], jnp.float32(0.0))
    rounded = jnp.where(live_mask[:, None], summed.astype(out_dt), jnp.zeros((), out_dt))
    if scatter is not None:
        out = jnp.zeros_like(rounded)
        dst = jnp.where(
            live_mask & (scatter >= 0) & (scatter < total_rows),
            scatter.astype(jnp.int32),
            total_rows,
        )
        return out.at[dst].set(rounded, mode="drop")
    return rounded


def _unpack_optional(refs: Sequence, present: tuple[bool, ...]) -> list:
    unpacked, pos = [], 0
    for is_present in present:
        unpacked.append(refs[pos] if is_present else None)
        pos += int(is_present)
    return unpacked


def _launch_mxfp8_grouped(
    x: jax.Array, banks: tuple[MxFp8Bank, ...], sizes_i32: jax.Array, *,
    compute_dt: jnp.dtype, out_dt: jnp.dtype, total_rows: int, depth: int, width: int,
    layer: jax.Array | None, gather: jax.Array | None, scatter: jax.Array | None,
    bias: jax.Array | None, activation: str | None, limit: float | None, interpret: bool,
) -> jax.Array:
    """Shared Pallas Triton launch driver and 1D valid-route tile walker for single-bank (`len(banks) == 1`)
    and paired gated (`len(banks) == 2`) prepacked MXFP8 grouped projections."""
    paired = len(banks) == 2
    exp_ids, row_starts, row_ends, total_tiles, live_rows = _tile_schedule(sizes_i32, total_rows)
    bank_ops = tuple(
        plane for b in banks for plane in (b.codes, jax.lax.bitcast_convert_type(b.scales, jnp.uint8)))
    flags = (layer is not None, gather is not None, scatter is not None, bias is not None)
    n_tiles, k_steps = pl.cdiv(width, BLOCK_N), pl.cdiv(depth, BLOCK_K)
    n_bank_refs = 2 * len(banks)

    def kernel(x_ref, *refs):
        b_refs = refs[:n_bank_refs]
        exp_ref, rs_ref, re_ref, tot_ref, live_ref, *rest = refs[n_bank_refs:]
        out_ref = rest[-1]
        opt_refs = rest[:-2] if scatter is not None else rest[:-1]
        l_ref, g_ref, s_ref, b_ref = _unpack_optional(opt_refs, flags)
        tid, nb = pl.program_id(0), pl.program_id(1)
        pad_dst = total_rows if interpret else 0
        n_offs = nb * BLOCK_N + jnp.arange(BLOCK_N)
        n_mask, tot = n_offs < width, tot_ref[0]

        def run():
            layer_idx = l_ref[0] if l_ref is not None else None
            exp, r0, r1 = exp_ref[tid], rs_ref[tid], re_ref[tid]
            m_offs = r0 + jnp.arange(BLOCK_M)
            m_mask = (m_offs < r1) & (m_offs < total_rows)
            src_rows = triton.load(g_ref.at[m_offs], mask=m_mask, other=0) if g_ref is not None else m_offs

            def body(ki, accs):
                k_offs = ki * BLOCK_K + jnp.arange(BLOCK_K)
                k_mask = k_offs < depth
                a = triton.load(
                    x_ref.at[src_rows[:, None], k_offs[None, :]],
                    mask=m_mask[:, None] & k_mask[None, :], other=0,
                ).astype(compute_dt)
                ks_offs = ki * (BLOCK_K // MX_GROUP) + jnp.arange(BLOCK_K // MX_GROUP)
                ks_mask = ks_offs < (depth // MX_GROUP)
                return tuple(
                    acc + triton_dot(a, _load_mx_tile(
                        b_refs[2 * i], b_refs[2 * i + 1], layer_idx, exp, n_offs, k_offs, ks_offs,
                        n_mask, k_mask, ks_mask, compute_dt).T)
                    for i, acc in enumerate(accs))

            zero = jnp.zeros((BLOCK_M, BLOCK_N), jnp.float32)
            accs = jax.lax.fori_loop(0, k_steps, body, (zero,) * len(banks))
            if paired:
                assert activation is not None
                out_tile = _activated(accs, compute_dt, activation, limit).astype(out_dt)
            else:
                acc = accs[0]
                if b_ref is not None:
                    acc = acc + triton.load(b_ref.at[exp, n_offs], mask=n_mask, other=0).astype(
                        jnp.float32)[None]
                out_tile = acc.astype(out_dt)
            if s_ref is not None:
                dst_rows = triton.load(s_ref.at[m_offs], mask=m_mask, other=pad_dst)
                dst_valid = m_mask & (dst_rows >= 0) & (dst_rows < total_rows)
                dst_safe = jnp.where(dst_valid, dst_rows, pad_dst)
            else:
                dst_valid = m_mask
                dst_safe = jnp.where(m_mask, m_offs, pad_dst)
            triton.store(out_ref.at[dst_safe[:, None], n_offs[None, :]], out_tile,
                         mask=dst_valid[:, None] & n_mask[None, :])

        pl.when(tid < tot)(run)
        if scatter is None:
            pl.when(tid >= tot)(lambda: _zero_tail_tile(
                out_ref, tid, tot, live_ref[0], total_rows, n_offs, n_mask, pad_dst, out_dt))

    out_init = (launches.filled((total_rows + int(interpret), width), out_dt, x, jnp.asarray(banks[0].codes))
                if scatter is not None else None)
    operands = (
        x, *bank_ops, exp_ids, row_starts, row_ends, total_tiles, live_rows,
        *(() if layer is None else (jnp.asarray(layer, jnp.int32).reshape(1),)),
        *(() if gather is None else (gather.astype(jnp.int32),)),
        *(() if scatter is None else (scatter.astype(jnp.int32),)),
        *(() if bias is None else (bias.astype(compute_dt),)),
        *(() if out_init is None else (out_init,)),
    )
    aliases = {len(operands) - 1: 0} if out_init is not None else {}
    out = launches.pallas_call(
        kernel, name="mxfp8_grouped_gated" if paired else "mxfp8_grouped_gemm",
        grid=(exp_ids.shape[0], n_tiles),
        out_shape=outputs.output(out_dt, total_rows + int(interpret), width),
        input_output_aliases=aliases, interpret=interpret,
        compiler_params=triton.CompilerParams(num_warps=4, num_stages=3),
    )(*operands)
    return out[:total_rows] if interpret else out


def _grouped_setup(
    x: jax.Array, banks: tuple[MxFp8Bank, ...], group_sizes: jax.Array, *, compute, out_dtype,
    gather: jax.Array | None,
) -> tuple[jnp.dtype, jnp.dtype, int, int, int, jax.Array]:
    """Validate bank admission and resolve `(out_dt, compute_dt, total_rows, depth, width, sizes_i32)`."""
    for bank in banks:
        bank.admitted()
    out_dt = jnp.dtype(out_dtype)
    compute_dt = jnp.dtype(out_dt if compute is None else compute)
    total_rows = gather.shape[0] if gather is not None else x.shape[0]
    return out_dt, compute_dt, total_rows, x.shape[-1], banks[0].shape[-1], group_sizes.astype(jnp.int32)


class _ShardPlan(NamedTuple):
    """How `manual_map` splits a packed `MxFp8Bank` launch over remaining automatic mesh axes (such as
    `tensor` under `ExpertMLP(dispatch='global')`) without decoding or gathering weights: column-split
    gate/up shards `width` (`out_specs = P(None, width_spec)`), depth-split down shards `depth` in whole
    `MX_GROUP=32` blocks and reduces partial FP32 sums with `lax.psum` over `depth_axes`."""

    depth_spec: str | tuple[str, ...] | None
    width_spec: str | tuple[str, ...] | None
    depth_axes: tuple[str, ...]
    local_depth: int
    local_width: int


def _mesh_scope(*operands) -> contextlib.AbstractContextManager:
    """Enter the operand-carried Explicit mesh when tracing/running outside an ambient mesh context."""
    if jax.sharding.get_abstract_mesh().axis_names:
        return contextlib.nullcontext()
    for leaf in jax.tree.leaves(operands):
        if isinstance(leaf, jax.Array) and explicit_placement(jax.typeof(leaf)) is not None:
            return typed_mesh(leaf)
    return contextlib.nullcontext()


def _explicit_parts(
    leaf: jax.Array | np.ndarray, explicit: frozenset[str],
) -> tuple[tuple[str, ...], ...] | None:
    """Active Explicit mesh axes on each dimension of `leaf`; None when `leaf` carries partial/reduced
    reduction metadata (`unreduced` or `reduced`) that the packed launch does not preserve."""
    if not isinstance(leaf, jax.Array):
        return ((),) * leaf.ndim
    placed = explicit_placement(jax.typeof(leaf))
    if placed is None:
        return ((),) * leaf.ndim
    if placed.spec.unreduced or placed.spec.reduced:
        return None
    padded = spec_partitions(placed.spec, leaf.ndim)
    return tuple(tuple(a for a in mesh_axes(entry) if a in explicit) for entry in padded)


def _merge_axis_split(
    primary: tuple[str, ...], secondary: tuple[str, ...],
) -> tuple[str, ...] | None:
    """Combine two operand splits along one shared dimension: equal splits keep their order, a replicated
    operand adopts the sharded operand's split (local slice, zero collective), and conflicting splits
    decline: packed planes and banks keep the splits they are stored at."""
    if not primary:
        return secondary
    if not secondary or primary == secondary:
        return primary
    return None


def _activation_split(banks: tuple[str, ...], activation: tuple[str, ...], units: int,
                      mesh: jax.sharding.AbstractMesh, reserved: frozenset[str]) -> tuple[str, ...]:
    """The split of a dimension of `units` (`MX_GROUP` depth blocks or width entries) that the packed banks
    split `banks` and an activation (or bias) splits `activation` runs at: the banks' split whole as its
    prefix, every packed plane a local slice of it, then the activation's axes, in its order, that neither
    the banks' split nor the axes `reserved` for the banks' other dimension take and that divide the units
    the banks leave (`_fitting_axes`). Whatever the two splits' order and overlap, only the activation is
    resharded (`manual_map`), never a packed plane, and an axis whose cut would split an MX block, or that the
    banks own on their other dimension, is left out rather than the call declined to XLA."""
    left = units // math.prod(mesh.shape[axis] for axis in banks)
    return (*banks, *_fitting_axes(activation, left, frozenset((*banks, *reserved)), mesh))


def _axes_spec(axes: tuple[str, ...]) -> str | tuple[str, ...] | None:
    return None if not axes else axes[0] if len(axes) == 1 else axes


def _fitting_axes(
    candidates: tuple[str, ...], remaining: int, taken: frozenset[str],
    mesh: jax.sharding.AbstractMesh,
) -> tuple[str, ...]:
    """Keep the `candidates` axes, in order, whose shard counts divide the `remaining` units (width entries
    or `MX_GROUP` depth blocks) left by the axes `taken`: an activation's Explicit axes past the banks'
    (`_activation_split`), logical Auto axes past Explicit placement; axes that do not fit are omitted so
    `manual_map` replicates over them instead of declining an otherwise valid packed launch."""
    kept: list[str] = []
    used = set(taken)
    for axis in candidates:
        size = mesh.shape[axis]
        if axis in used or remaining % size != 0:
            continue
        kept.append(axis)
        used.add(axis)
        remaining //= size
    return tuple(kept)


def _shard_plan(
    x: jax.Array, banks: tuple[MxFp8Bank, ...], sizes_i32: jax.Array, layer: jax.Array | None,
    gather: jax.Array | None, scatter: jax.Array | None, bias: jax.Array | None,
    depth: int, width: int, weight_axes: LogicalAxes | None,
) -> tuple[_ShardPlan | None, bool]:
    """Resolve `(plan, whole)` for a packed MXFP8 launch: `(None, True)` when every operand is already whole
    (`launched_whole`), `(_ShardPlan, True)` when active Explicit operand `PartitionSpec`s and/or remaining
    Auto axes under `weight_axes` split width or `MX_GROUP`-aligned depth cleanly, else `(None, False)`."""
    if launched_whole(x, *banks, sizes_i32, layer, gather, scatter, bias):
        return None, True
    mesh = jax.sharding.get_abstract_mesh()
    auto = automatic_axes()
    if mesh.empty or not auto:
        return None, False
    explicit_active = frozenset(a for a in auto if a in mesh.explicit_axes)
    auto_active = frozenset(a for a in auto if a in mesh.auto_axes)
    for opt in (sizes_i32, layer, gather, scatter):
        if opt is not None:
            parts = _explicit_parts(opt, explicit_active)
            if parts is None or any(parts):
                return None, False
    exp_width: tuple[str, ...] = ()
    exp_depth: tuple[str, ...] = ()
    for bank in banks:
        for plane in (bank.codes, bank.scales):
            p_parts = _explicit_parts(plane, explicit_active)
            if p_parts is None or any(p_parts[:-2]):
                return None, False
            merged_w = _merge_axis_split(exp_width, p_parts[-2])
            merged_d = _merge_axis_split(exp_depth, p_parts[-1])
            if merged_w is None or merged_d is None:
                return None, False
            exp_width, exp_depth = merged_w, merged_d
    x_parts = _explicit_parts(x, explicit_active)
    if x_parts is None or x_parts[0]:
        return None, False
    # A paired launch (gated: gate and up banks) splits no depth, its epilogue joining their whole sums, so
    # the rows' depth axes are resharded away as the Auto fit leaves them (`auto_depth`).
    paired = len(banks) > 1
    exp_depth = _activation_split(exp_depth, () if paired else x_parts[1], depth // MX_GROUP, mesh,
                                  frozenset(exp_width))
    if bias is not None:
        bias_parts = _explicit_parts(bias, explicit_active)
        if bias_parts is None or bias_parts[0]:
            return None, False
        exp_width = _activation_split(exp_width, bias_parts[1], width, mesh, frozenset(exp_depth))
    if (set(exp_width) & set(exp_depth)) or (paired and exp_depth):
        return None, False
    exp_w_shards = math.prod(mesh.shape[a] for a in exp_width)
    exp_d_shards = math.prod(mesh.shape[a] for a in exp_depth)
    if width % exp_w_shards != 0 or depth % (exp_d_shards * MX_GROUP) != 0:
        return None, False
    logical_depth: tuple[str, ...] = ()
    logical_width: tuple[str, ...] = ()
    if weight_axes is not None and len(weight_axes) >= 2:
        auto_d_spec, auto_w_spec = (*logical_spec(weight_axes[-2:], (depth, width)), None, None)[:2]
        logical_depth = mesh_axes(auto_d_spec)
        logical_width = mesh_axes(auto_w_spec)
    auto_width = _fitting_axes(
        tuple(a for a in logical_width if a in auto_active),
        width // exp_w_shards, frozenset(exp_depth), mesh)
    auto_depth = (() if paired else _fitting_axes(
        tuple(a for a in logical_depth if a in auto_active),
        (depth // MX_GROUP) // exp_d_shards, frozenset((*exp_width, *auto_width)), mesh))
    depth_axes = ordered_axes(exp_depth, logical_depth, auto_depth)
    width_axes = ordered_axes(exp_width, logical_width, auto_width)
    w_shards = math.prod(mesh.shape[a] for a in width_axes)
    d_shards = math.prod(mesh.shape[a] for a in depth_axes)
    return _ShardPlan(
        _axes_spec(depth_axes),
        _axes_spec(width_axes),
        depth_axes,
        depth // d_shards,
        width // w_shards,
    ), True


def admits_sharding(
    x: jax.Array, banks: Sequence[object], group_sizes: jax.Array, layer: jax.Array | None,
    gather: jax.Array | None, scatter: jax.Array | None, bias: jax.Array | None,
    weight_axes: LogicalAxes | None,
) -> bool:
    """Whether `x` and `banks` can run packed through `_launch_mxfp8_grouped` (either whole or via
    `manual_map` over aligned Explicit/Auto mesh axes)."""
    mx_banks = tuple(b for b in banks if isinstance(b, MxFp8Bank))
    if len(mx_banks) != len(banks) or not mx_banks:
        return False
    with _mesh_scope(x, *mx_banks, group_sizes, layer, gather, scatter, bias):
        return _shard_plan(
            x, mx_banks, group_sizes, layer, gather, scatter, bias, x.shape[-1], mx_banks[0].shape[-1],
            weight_axes)[1]


def _run_packed(
    plan: _ShardPlan | None, x: jax.Array, banks: tuple[MxFp8Bank, ...], sizes_i32: jax.Array, *,
    compute_dt: jnp.dtype, out_dt: jnp.dtype, total_rows: int, depth: int, width: int,
    layer: jax.Array | None, gather: jax.Array | None, scatter: jax.Array | None,
    bias: jax.Array | None, activation: str | None, limit: float | None, interpret: bool,
) -> jax.Array:
    """Dispatch `_launch_mxfp8_grouped` directly when `plan is None`, or inside `manual_map` over aligned
    automatic axes (preserving packed weights across tensor-parallel shares and reducing depth-split partial
    FP32 outputs via `lax.psum`)."""
    if plan is None:
        return _launch_mxfp8_grouped(
            x, banks, sizes_i32, compute_dt=compute_dt, out_dt=out_dt, total_rows=total_rows, depth=depth,
            width=width, layer=layer, gather=gather, scatter=scatter, bias=bias, activation=activation,
            limit=limit, interpret=interpret)
    n_banks = len(banks)
    present = (layer is not None, gather is not None, scatter is not None, bias is not None)
    args: list[jax.Array] = [
        x, *(jnp.asarray(plane) for b in banks for plane in (b.codes, b.scales)), sizes_i32]
    specs: list[P] = [P(None, plan.depth_spec)]
    for bank in banks:
        b_spec = P(*(None,) * (bank.codes.ndim - 2), plan.width_spec, plan.depth_spec)
        specs.extend((b_spec, b_spec))
    specs.append(P())
    for opt, opt_spec in (
        (layer, P()), (gather, P()), (scatter, P()), (bias, P(None, plan.width_spec)),
    ):
        if opt is not None:
            args.append(opt)
            specs.append(opt_spec)

    def local(x_l, *rest):
        local_banks = tuple(MxFp8Bank(rest[2 * i], rest[2 * i + 1]) for i in range(n_banks))
        sizes_l = rest[2 * n_banks]
        l_l, g_l, s_l, b_l = _unpack_optional(rest[2 * n_banks + 1:], present)
        if plan.depth_axes:
            if b_l is not None:
                is_first = functools.reduce(
                    operator.and_, (jax.lax.axis_index(ax) == 0 for ax in plan.depth_axes))
                b_l = jnp.where(is_first, b_l, jnp.zeros_like(b_l))
            partial = _launch_mxfp8_grouped(
                x_l, local_banks, sizes_l, compute_dt=compute_dt, out_dt=jnp.dtype(jnp.float32),
                total_rows=total_rows, depth=plan.local_depth, width=plan.local_width,
                layer=l_l, gather=g_l, scatter=s_l, bias=b_l, activation=activation, limit=limit,
                interpret=interpret)
            return jax.lax.psum(partial, plan.depth_axes).astype(out_dt)
        return _launch_mxfp8_grouped(
            x_l, local_banks, sizes_l, compute_dt=compute_dt, out_dt=out_dt,
            total_rows=total_rows, depth=plan.local_depth, width=plan.local_width,
            layer=l_l, gather=g_l, scatter=s_l, bias=b_l, activation=activation, limit=limit,
            interpret=interpret)

    return manual_map(local, tuple(specs), P(None, plan.width_spec))(*args)


def mxfp8_grouped_gemm(
    x: jax.Array, bank: MxFp8Bank, group_sizes: jax.Array, *,
    compute=None, precision=None, layer: jax.Array | None = None, gather: jax.Array | None = None,
    scatter: jax.Array | None = None, bias: jax.Array | None = None, out_dtype=jnp.bfloat16,
    interpret: bool = False, weight_axes: LogicalAxes | None = None,
) -> jax.Array:
    """Grouped `x @ bank` (+ optional per-expert `bias` `[E, N]` added in fp32 before the single rounding
    and scatter) for prepacked `MxFp8Bank` (`[E, N, K]` or stacked `[L, E, N, K]` with `layer`). Routes
    through `MXFP8_GROUPED` (`vector` on sm80+/ROCm whole or `weight_axes`-sharded 16-bit default-precision
    calls, else decoded XLA `ragged_dot`). Unwritten rows are always zero-initialized."""
    out_dt, compute_dt, total_rows, depth, width, sizes_i32 = _grouped_setup(
        x, (bank,), group_sizes, compute=compute, out_dtype=out_dtype, gather=gather)
    if total_rows == 0 or width == 0:
        return jnp.zeros((total_rows, width), out_dt)
    with _mesh_scope(x, bank, sizes_i32, layer, gather, scatter, bias):
        plan, whole = _shard_plan(
            x, (bank,), sizes_i32, layer, gather, scatter, bias, depth, width, weight_axes)
        route = selection.select(MXFP8_GROUPED, MxFp8GroupedCase(compute_dt, precision, whole, interpret))
        if route.kernel == "xla":
            return _xla_grouped_gemm(
                x, bank, sizes_i32, compute_dt=compute_dt, out_dt=out_dt, precision=precision,
                layer=layer, gather=gather, scatter=scatter, bias=bias, total_rows=total_rows)
        return _run_packed(
            plan, x, (bank,), sizes_i32, compute_dt=compute_dt, out_dt=out_dt, total_rows=total_rows,
            depth=depth, width=width, layer=layer, gather=gather, scatter=scatter, bias=bias,
            activation=None, limit=None, interpret=interpret)


def mxfp8_grouped_gated(
    x: jax.Array, gate_bank: MxFp8Bank, up_bank: MxFp8Bank, group_sizes: jax.Array, *,
    activation: str, limit: float | None = None, compute=None, precision=None,
    layer: jax.Array | None = None, gather: jax.Array | None = None, out_dtype=jnp.bfloat16,
    interpret: bool = False, weight_axes: LogicalAxes | None = None,
) -> jax.Array:
    """Fused `activation(x @ gate_bank, x @ up_bank)` for prepacked `MxFp8Bank` pairs in ONE launch
    (`MXFP8_GROUPED`), reading `x` once, indexing stacked layers in place when `layer` is given, and
    zero-initializing unwritten tail rows `[sum(group_sizes), total_rows)`."""
    out_dt, compute_dt, total_rows, depth, width, sizes_i32 = _grouped_setup(
        x, (gate_bank, up_bank), group_sizes, compute=compute, out_dtype=out_dtype, gather=gather)
    if total_rows == 0 or width == 0:
        return jnp.zeros((total_rows, width), out_dt)
    with _mesh_scope(x, gate_bank, up_bank, sizes_i32, layer, gather):
        plan, whole = _shard_plan(
            x, (gate_bank, up_bank), sizes_i32, layer, gather, None, None, depth, width, weight_axes)
        route = selection.select(
            MXFP8_GROUPED, MxFp8GroupedCase(compute_dt, precision, whole, interpret, activation))
        if route.kernel == "xla":
            g_out = _xla_grouped_gemm(
                x, gate_bank, sizes_i32, compute_dt=compute_dt, out_dt=compute_dt, precision=precision,
                layer=layer, gather=gather, scatter=None, bias=None, total_rows=total_rows)
            u_out = _xla_grouped_gemm(
                x, up_bank, sizes_i32, compute_dt=compute_dt, out_dt=compute_dt, precision=precision,
                layer=layer, gather=gather, scatter=None, bias=None, total_rows=total_rows)
            return activations.gated_product(activation, implementation="xla")(
                *activations.swiglu_clamped(g_out, u_out, limit)
            ).astype(out_dt)
        return _run_packed(
            plan, x, (gate_bank, up_bank), sizes_i32, compute_dt=compute_dt, out_dt=out_dt,
            total_rows=total_rows, depth=depth, width=width, layer=layer, gather=gather, scatter=None,
            bias=None, activation=activation, limit=limit, interpret=interpret)


def project_or_decode(
    tokens: jax.Array, bank: MxFp8Bank, group_sizes: jax.Array | np.ndarray | None, *, compute, precision,
    layer: jax.Array | None, gather: jax.Array | Gather | None = None, scatter: jax.Array | None = None,
    bias: jax.Array | None = None, out_dtype=None, interpret: bool = False,
    weight_axes: LogicalAxes | None = None,
) -> tuple[jax.Array, bool]:
    """Single format-aware adapter shared by `moe.expert_projection` and `gemm.gemm`: runs
    `mxfp8_grouped_gemm` (normalizing `Gather` tables via `gather_rows`) when grouped and `GROUPED_MATMUL`
    targets `MXFP8_GROUPED` (returning `(out, True)`), else selects the single active layer and decodes into
    `compute` for these `tokens` alone (`launches.tied`) for handoff to ordinary `gemm` (dense or explicitly
    named grouped kernels)."""
    if group_sizes is not None and (interpret or admits_named()):
        gather_idx = None if gather is None else gather_rows(gather)
        return mxfp8_grouped_gemm(
            tokens, bank, jnp.asarray(group_sizes, jnp.int32), compute=compute, precision=precision,
            layer=layer, gather=gather_idx, scatter=scatter, bias=bias,
            out_dtype=compute if out_dtype is None else out_dtype, interpret=interpret,
            weight_axes=weight_axes,
        ), True
    selected = bank.layer(layer) if layer is not None else bank
    return launches.tied(selected.admitted(), tokens).decoded(compute), False
