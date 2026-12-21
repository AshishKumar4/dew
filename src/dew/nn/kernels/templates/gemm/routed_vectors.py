"""Matrix-vector products on the expert rows a decoding step actually visits.

Each program holds a strip of output columns. The first projection reads a
single token against every input bank of its route and applies their shared
activation. The last projection owns the same columns across all the token's
routes, so it rounds each expert output and combines it without a slot buffer.
A tensor split sums partial products before that rounding.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
from jax.core import eval_jaxpr
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton
from jax.sharding import PartitionSpec as P

from dew import _cache
from dew.mesh import TENSOR_AXIS, kept_axes, logical_spec
from dew.nn import programs
from dew.nn.kernels import combined, generation, launches, routed, tuning
from dew.nn.kernels.templates import copies, outputs, scan
from dew.nn.kernels.templates.mosaic_sm80 import MmaIssuer
from dew.nn.kernels.templates.product import declared
from dew.nn.precision import at_least_fp32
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


def _tile(target, rows: int, depth: int, width: int, dtype, *, height: int) -> tuple[int, int, int]:
    """One vector load per lane per matrix, covering at least one sector
    across a row and splitting the columns to fill the machine."""
    warp = target.multiprocessor.warp_threads
    # One warp owns an MMA fragment. A vector reduction instead
    # distributes the reduction axis across the whole warpgroup.
    threads = warp if height > 1 else scan.THREADS
    elements = copies.ROW_BYTES // dtype.itemsize
    share = pl.cdiv(rows * width, target.multiprocessors)
    columns = min(pl.next_power_of_2(width), warp, max(2 * elements, pl.next_power_of_2(share)))
    columns = max(columns, height)
    step = min(pl.next_power_of_2(depth), threads * elements // columns)
    return max(step, height), columns, threads // warp


def _estimate(x, matrices, ids, weights, initial, dtype, *, count, height, tiles):
    """A vector reread by every strip, a matrix shared by the rows of a dense tile."""
    depth, width = x.shape[-1], matrices[0].shape[-1]
    routes = x.shape[0] if ids is None else ids.size
    elements = routes * depth * width * len(matrices)
    read = routes * depth * tiles * x.dtype.itemsize
    read += pl.cdiv(routes, height) * depth * width * sum(bank.dtype.itemsize for bank in matrices)
    read += sum(a.size * a.dtype.itemsize * tiles for a in (ids, weights) if a is not None)
    if initial is not None:
        read += initial.size * initial.dtype.itemsize
    # Both gated products use one sigmoid per emitted element. The
    # single-bank projections (including squared ReLU) use none.
    gates = routes * width if len(matrices) == 2 else 0
    return pl.CostEstimate(flops=2 * elements, transcendentals=gates,
                           bytes_accessed=read + count * width * dtype.itemsize)


def project(x, matrices, ids=None, layer=None, *, activation=None, weights=None, initial=None, dtype,
            dropped=False):
    """Each route's projections or one dense tile. A single row uses
    vector reductions. Several rows sharing a matrix share an MMA."""
    from dew.algebra.error import triton_dot

    tokens, slots = (x.shape[0], 1) if ids is None else ids.shape
    depth, width = x.shape[-1], matrices[0].shape[-1]
    experts = 1 if ids is None else matrices[0].shape[-3]
    count = tokens if weights is not None else tokens * slots
    batch = ids is None and tokens > 1
    height = MmaIssuer.rows if batch else 1
    strips = pl.cdiv(count, height)
    step, columns, warps = _tile(generation.gpu_target(), strips, depth, width, matrices[0].dtype,
                                 height=height)
    dtype = jnp.dtype(dtype)
    n = pl.cdiv(width, columns)

    # Trace the layer's actual hook, including the activation's clamp, form
    # and rounding. Only its arithmetic enters the Pallas program.
    def finish(totals):
        if activation is None:
            return totals[0].astype(dtype)
        value = jax.ShapeDtypeStruct((columns,), x.dtype)
        traced = jax.make_jaxpr(activation)(*(value for _ in matrices))
        body, _, _ = programs.flattened(traced.jaxpr)
        rounded = tuple(v.astype(x.dtype) for v in totals)
        projected, = eval_jaxpr(body, traced.consts, *rounded)
        return projected

    def kernel(rows, banks, routes, index, scales, prior, out):
        row, column = pl.program_id(0) * height, pl.program_id(1) * columns
        tile = pl.ds(column, columns)
        live = column + jnp.arange(columns) < width
        present = row + jnp.arange(height) < count
        stack = () if index is None else (index[()],)

        def product(token, slot):
            expert = 0 if routes is None else routes[token, slot]
            active = expert < experts
            bank = jnp.where(active, expert, 0) if dropped else expert
            source = token if activation is not None else token * slots + slot

            def accumulate(i, totals):
                start = i * step
                k = pl.ds(start, step)
                valid = start + jnp.arange(step) < depth
                if batch:
                    span = pl.ds(source, height)
                    left = (rows[span, k] if depth % step == tokens % height == 0 else
                            triton.load(rows.at[span, k], mask=present[:, None] & valid[None, :], other=0))
                else:
                    left = (rows[source, k] if depth % step == 0 else
                            triton.load(rows.at[source, k], mask=valid, other=0)).astype(jnp.float32)

                def update(total, matrix):
                    position = (k, tile) if routes is None else (*stack, bank, k, tile)
                    block = (matrix[position] if depth % step == width % columns == 0 else
                             triton.load(matrix.at[position], mask=valid[:, None] & live[None, :], other=0))
                    if batch:
                        return total + triton_dot(left, block)
                    return total + jnp.sum(left[:, None] * block.astype(jnp.float32), axis=0)

                return tuple(update(total, matrix) for total, matrix in zip(totals, banks, strict=True))

            zero = jnp.zeros((height, columns) if batch else (columns,), jnp.float32)
            totals = jax.lax.fori_loop(0, pl.cdiv(depth, step), accumulate, (zero,) * len(banks))
            projected = finish(totals)
            return jnp.where(active, projected, 0) if dropped else projected

        if scales is None:
            stored = product(row // slots, row % slots)
        else:
            if prior is None:
                base = jnp.zeros((columns,), jnp.float32)
            else:
                base = (prior[row, tile] if width % columns == 0 else
                        triton.load(prior.at[row, tile], mask=live, other=0)).astype(jnp.float32)

            def combine(slot, total):
                term = product(row, slot).astype(jnp.float32)
                return total + term * scales[row, slot].astype(jnp.float32)

            stored = jax.lax.fori_loop(0, slots, combine, base).astype(dtype)
        if batch:
            span = pl.ds(row, height)
            if width % columns or tokens % height:
                triton.store(out.at[span, tile], stored, mask=present[:, None] & live[None, :])
            else:
                out[span, tile] = stored
        elif width % columns:
            triton.store(out.at[row, tile], stored, mask=live)
        else:
            out[row, tile] = stored

    estimate = _estimate(x, matrices, ids, weights, initial, dtype, count=count, height=height, tiles=n)
    name = ('dense_vector' if ids is None else
            'expert_vectors_in' if activation is not None else 'expert_vectors_out')
    return launches.pallas_call(
        kernel, name=name, grid=(strips, n), interpret=routed.interpreted(),
        out_shape=outputs.output(dtype, count, width), compiler_params=triton.CompilerParams(num_warps=warps),
        cost_estimate=estimate,
    )(x, matrices, ids, layer, weights, initial)


def projected(tokens, banks, indices, weights, initial, layer, *, activation, dropped: bool, dtype,
              precision):
    """Use the existing dispatch's local rows and split the hidden dimension
    over a remaining tensor axis. Return None where grouping is cheaper."""
    from dew.nn.kernels.generation import Choice
    from dew.nn.kernels.grouped_matmul import MosaicGmm

    # An existing launch pin, measured pick or named projection owns the
    # product. Do not replace the sort and both projections underneath it.
    pinned = any(key is MosaicGmm or (isinstance(key, tuple) and isinstance(key[0], MosaicGmm))
                 for key, _ in _cache.KERNEL_PINS.value)
    if (any(generation.kernel_named(choice) is not None for choice in (
            Choice.GROUPED_MATMUL, Choice.GATE_UP, Choice.GEMM_EPILOGUE, Choice.GEMM_PROLOGUE,
            Choice.ROUTED_SUM)) or generation.kernel_named(Choice.GATED_MLP) not in (None, "fused")
            or tuning.reads_picks() or pinned):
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

    def local(x, matrices, ids, scales, prior, index):
        *inputs, down = matrices
        flat = x.reshape(-1, x.shape[-1])
        ids, scales = ids.reshape(-1, slots), scales.reshape(-1, slots)
        if prior is not None:
            prior = prior.reshape(-1, prior.shape[-1])
        mid = project(flat, tuple(inputs), ids, index, activation=activation, dropped=dropped, dtype=x.dtype)
        if parts is None:
            out = project(mid, (down,), ids, index, weights=scales, initial=prior, dropped=dropped,
                          dtype=x.dtype)
        else:
            products = project(mid, (down,), ids, index, dtype=jnp.float32, dropped=dropped)
            summed = jax.lax.psum(products, parts).astype(x.dtype)
            out = combined.weighted_slots(summed.reshape(*ids.shape, down.shape[-1]), scales, prior)
        return out.reshape(*x.shape[:-1], down.shape[-1])

    prefix = (None,) if layer is not None else ()
    specs = (*(P(*prefix, None, None, parts) for _ in banks[:-1]), P(*prefix, None, parts, None))
    placed = (layout, specs, layout, layout, None if initial is None else layout,
              None if layer is None else P())
    return manual_map(local, placed, layout)(tokens.astype(dtype), banks, indices, weights, initial, layer)
