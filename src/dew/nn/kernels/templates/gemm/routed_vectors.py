"""Vector decode over dense projections and active expert banks.
Each route and column strip can split into independent depth ranges.
Bank outputs round after the depth and tensor sums, before activation
or combination with the other routes of the same token.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton
from jax.sharding import PartitionSpec as P

from dew import _cache
from dew.mesh import TENSOR_AXIS, kept_axes, logical_spec
from dew.nn.kernels import combined, generation, launches, routed, tuning
from dew.nn.kernels.templates import copies, outputs, scan
from dew.nn.kernels.templates.mosaic_sm80 import MmaIssuer
from dew.nn.kernels.templates.product import declared
from dew.nn.precision import at_least_fp32, rounded_to
from dew.nn.sharding import manual_map, shard_shapes


def direct(target, tokens: int, slots: int, banks: tuple, shards: int) -> bool:
    """Compare extra bank reads to the sort and row-table launches avoided.

    Slots within a token are distinct. Across tokens, the probability that
    a given expert is absent is the product of the token probabilities.
    Give the grouped walk full reuse of every matrix it reads.
    """
    if not target.tmem_columns or not target.memory_rate:
        return False
    experts = banks[0].shape[-3]
    distinct = experts * (1 - (1 - slots / experts) ** tokens)
    bytes_per_expert = sum(math.prod(w.shape[-2:]) * w.dtype.itemsize for w in banks) / shards
    repeated = (tokens * slots - distinct) * bytes_per_expert
    # The sorted path needs the order and its inverse even with supplied counts.
    dependency = target.copy_latency[0] if target.copy_latency else 0.0
    return repeated <= 2 * max(dependency, target.launch_seconds or 0.0) * target.memory_rate


def _schedule(target, strips, depth, width, dtype, height, count, products):
    """Cover one coalesced warp transaction of columns across each matrix.
    Independent depth ranges fill the resident warp groups, bounded by
    complete input steps and the space for both passes over the partials.
    Several rows sharing a matrix already occupy an MMA fragment.
    """
    warp = target.multiprocessor.warp_threads
    elements = copies.ROW_BYTES // dtype.itemsize
    if height > 1:
        share = pl.cdiv(strips * width, target.multiprocessors)
        columns = min(pl.next_power_of_2(width), warp, pl.next_power_of_2(share))
        columns = max(columns, height)
        step = max(height, min(pl.next_power_of_2(depth), warp * elements // columns))
        return step, columns, 1, 1
    words = warp * jnp.dtype(jnp.float32).itemsize // dtype.itemsize
    columns = min(pl.next_power_of_2(width), words)
    threads = scan.THREADS
    warps = threads // warp
    step = min(pl.next_power_of_2(depth), threads * elements // columns)
    blocks = strips * pl.cdiv(width, columns)
    wanted = pl.cdiv(target.multiprocessors * warps, blocks)
    splits = min(pl.cdiv(depth, step), wanted)
    if target.l2_bytes:
        partial = count * width * products * jnp.dtype(jnp.float32).itemsize
        splits = min(splits, max(1, target.l2_bytes // (2 * partial)))
    return step, columns, warps, splits


def _contract(x, matrices, ids, layer, *, name, dtype, dropped=False):
    """One strip of every bank per program. A vector splits over depth,
    with every step visited once, even for non-divisible split counts.
    A dense vmap can fold onto multiple uniform groups of several strips.
    """
    from dew.algebra.error import triton_dot

    depth, width = x.shape[-1], matrices[0].shape[-1]
    experts = matrices[0].shape[-3]
    count = x.shape[0] if ids is None else ids.size
    groups = experts if ids is None else 1
    per_group = count // groups
    batch = ids is None and per_group > 1
    height = MmaIssuer.rows if batch else 1
    per_strip = pl.cdiv(per_group, height)
    strips = groups * per_strip
    copies_per_row = count // x.shape[0]
    step, columns, warps, splits = _schedule(
        generation.gpu_target(), strips, depth, width, matrices[0].dtype, height, count, len(matrices))
    tiles, steps = pl.cdiv(width, columns), pl.cdiv(depth, step)
    partial = splits > 1
    stored = jnp.dtype(jnp.float32 if partial else dtype)

    def kernel(rows, banks, routes, index, *outputs_):
        group = pl.program_id(0) // per_strip
        start_row = pl.program_id(0) % per_strip * height
        row, column = group * per_group + start_row, pl.program_id(1) * columns
        split = pl.program_id(2)
        tile = pl.ds(column, columns)
        live = column + jnp.arange(columns) < width
        present = start_row + jnp.arange(height) < per_group
        stack = () if index is None else (index[()],)
        expert = group if routes is None else routes[row]
        active = expert < experts
        bank = jnp.where(active, expert, 0) if dropped else expert
        source = row // copies_per_row

        def accumulate(i, totals):
            start = i * step
            k = pl.ds(start, step)
            valid = start + jnp.arange(step) < depth
            if batch:
                span = pl.ds(source, height)
                left = (rows[span, k] if depth % step == per_group % height == 0 else
                        triton.load(rows.at[span, k], mask=present[:, None] & valid[None, :], other=0))
            else:
                left = (rows[source, k] if depth % step == 0 else
                        triton.load(rows.at[source, k], mask=valid, other=0)).astype(jnp.float32)

            def update(total, matrix):
                position = (*stack, bank, k, tile)
                block = (matrix[position] if depth % step == width % columns == 0 else
                         triton.load(matrix.at[position], mask=valid[:, None] & live[None, :], other=0))
                if batch:
                    return total + triton_dot(left, block)
                return total + jnp.sum(left[:, None] * block.astype(jnp.float32), axis=0)

            return tuple(update(total, matrix) for total, matrix in zip(totals, banks, strict=True))

        zero = jnp.zeros((height, columns) if batch else (columns,), jnp.float32)
        start = split * steps // splits
        end = (split + 1) * steps // splits
        totals = jax.lax.fori_loop(start, end, accumulate, (zero,) * len(banks))
        at = pl.ds(row, height) if batch else row
        position = (at, split, tile) if partial else (at, tile)
        for out, total in zip(outputs_, totals, strict=True):
            value = (jnp.where(active, total, 0) if dropped else total).astype(stored)
            if width % columns or per_group % height:
                mask = present[:, None] & live[None, :] if batch else live
                triton.store(out.at[position], value, mask=mask)
            else:
                out[position] = value

    shape = outputs.output(stored, count, *((splits,) if partial else ()), width)
    read = count * depth * tiles * x.dtype.itemsize
    read += strips * depth * width * sum(bank.dtype.itemsize for bank in matrices)
    if ids is not None:
        read += ids.size * tiles * splits * ids.dtype.itemsize
    writes = count * width * len(matrices)
    estimate = pl.CostEstimate(flops=2 * writes * depth, transcendentals=0,
                               bytes_accessed=read + writes * stored.itemsize * splits)
    products = launches.pallas_call(
        kernel, name=name, grid=(strips, tiles, splits), interpret=routed.interpreted(),
        out_shape=(shape,) * len(matrices), compiler_params=triton.CompilerParams(num_warps=warps),
        cost_estimate=estimate,
    )(x, matrices, None if ids is None else ids.ravel(), layer)
    if partial:
        return tuple(jnp.sum(value, axis=1).astype(dtype) for value in products)
    return products


def dense(x, matrix, *, dtype):
    """One dense matrix or a uniform vmap batch in its existing rank-three view."""
    out, = _contract(x, (matrix,), None, None, name='dense_vector', dtype=dtype)
    return out


def _selected(grouped):
    """Consult the very same grouped bindings a sorted call would execute.
    A pin on another projection or a store miss leaves this call free."""
    from dew.nn.kernels import gemm, grouped_matmul

    if not _cache.KERNEL_PINS.value and not tuning.reads_picks():
        return False
    with gemm.unbuilt(), grouped_matmul.weighed() as calls, generation.routes(alone=True):
        grouped()
    return any(op.chosen(ba) is not None for call, _ in calls
               for op, ba in call.bound.values() if isinstance(op, grouped_matmul.MosaicGmm))


def projected(tokens, banks, indices, weights, initial, layer, *, activation, dropped: bool, dtype,
              precision, grouped):
    """Use the existing dispatch's local rows and split the hidden dimension
    over a remaining tensor axis. Return None where grouping is cheaper."""
    from dew.nn.kernels.generation import Choice

    # An existing launch pin, measured pick or named projection owns the
    # product. Do not replace the sort and both projections underneath it.
    if (any(generation.kernel_named(choice) is not None for choice in (
            Choice.GROUPED_MATMUL, Choice.GATE_UP, Choice.GEMM_EPILOGUE, Choice.GEMM_PROLOGUE,
            Choice.ROUTED_SUM)) or generation.kernel_named(Choice.GATED_MLP) not in (None, "fused")):
        return None
    if dtype not in (jnp.bfloat16, jnp.float16) or any(bank.dtype != dtype for bank in banks):
        return None
    extra = () if initial is None else (initial.dtype,)
    if (at_least_fp32(dtype, weights.dtype, *extra) != jnp.dtype(jnp.float32)
            or declared(dtype, precision, outputs=(dtype,)).refusal is not None):
        return None
    mesh = jax.sharding.get_abstract_mesh()
    hidden = banks[-1].shape[-2]
    tensor = mesh.shape.get(TENSOR_AXIS, 1) if TENSOR_AXIS not in mesh.manual_axes else 1
    shards = tensor if hidden % tensor == 0 else 1
    parts = TENSOR_AXIS if shards > 1 else None
    axes = ('activation_batch', 'activation_length')[:tokens.ndim - 1]
    batch = logical_spec(axes, tokens.shape[:-1])
    layout = kept_axes(batch, lambda name: name != parts and name not in mesh.manual_axes)
    local_ids, = shard_shapes((indices,), (layout,))
    slots = indices.shape[-1]
    if not direct(generation.gpu_target(), local_ids.size // slots, slots, banks, shards):
        return None
    if _selected(grouped):
        return None

    def local(x, matrices, ids, scales, prior, index):
        *inputs, down = matrices
        flat = x.reshape(-1, x.shape[-1])
        flat_ids = ids.reshape(-1, slots)
        pair = _contract(flat, tuple(inputs), flat_ids, index, name='expert_vectors_in', dtype=jnp.float32,
                         dropped=dropped)
        mid = activation(*(rounded_to(v, x.dtype).astype(x.dtype) for v in pair))
        products, = _contract(mid, (down,), flat_ids, index, name='expert_vectors_out', dtype=jnp.float32,
                              dropped=dropped)
        if parts is not None:
            products = jax.lax.psum(products, parts)
        ordered = rounded_to(products, x.dtype).astype(x.dtype).reshape(*ids.shape, down.shape[-1])
        return combined.weighted_slots(ordered, scales, prior)

    prefix = (None,) if layer is not None else ()
    specs = (*(P(*prefix, None, None, parts) for _ in banks[:-1]), P(*prefix, None, parts, None))
    placed = (layout, specs, layout, layout, None if initial is None else layout,
              None if layer is None else P())
    return manual_map(local, placed, layout)(tokens.astype(dtype), banks, indices, weights, initial, layer)
