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
from dew.mesh import TENSOR_AXIS
from dew.nn import programs
from dew.nn.kernels import combined, generation, launches, routed, tuning
from dew.nn.kernels.templates import copies, outputs, scan
from dew.nn.kernels.templates.product import declared
from dew.nn.precision import at_least_fp32
from dew.nn.sharding import manual_map


def direct(target, tokens: int, slots: int, banks: tuple, shards: int) -> bool:
    """Compare extra bank reads to the sort and row-table launches avoided.

    Slots within a token are distinct. Across tokens, the probability that
    a given expert is absent is the product of the token probabilities.
    Give the grouped walk full reuse of every matrix it reads.
    """
    if not target.tmem_columns or not target.memory_rate or not target.launch_seconds:
        return False
    experts = banks[0].shape[-3]
    distinct = experts * (1 - (1 - slots / experts) ** tokens)
    bytes_per_expert = sum(math.prod(w.shape[-2:]) * w.dtype.itemsize for w in banks) / shards
    repeated = (tokens * slots - distinct) * bytes_per_expert
    # The sorted path needs the order and its inverse even with supplied counts.
    return repeated < 2 * target.launch_seconds * target.memory_rate


def _tile(target, rows: int, depth: int, width: int, dtype) -> tuple[int, int, int]:
    """One vector load per lane per matrix, covering at least one sector
    across a row and splitting the columns to fill the machine."""
    warp = target.multiprocessor.warp_threads
    warps = scan.THREADS // warp
    elements = copies.ROW_BYTES // dtype.itemsize
    share = pl.cdiv(rows * width, target.multiprocessors)
    columns = min(pl.next_power_of_2(width), warp, max(2 * elements, pl.next_power_of_2(share)))
    step = min(pl.next_power_of_2(depth), scan.THREADS * elements // columns)
    return step, columns, warps


def _project(x, matrices, ids, layer, *, activation=None, weights=None, initial=None, partial=False,
             dropped=False):
    """An expert product with a common left operand, each bank read at the same route."""
    tokens, slots = ids.shape
    depth, width = x.shape[-1], matrices[0].shape[-1]
    experts = matrices[0].shape[-3]
    count = tokens if weights is not None else tokens * slots
    step, columns, warps = _tile(generation.gpu_target(), count, depth, width, matrices[0].dtype)
    dtype = jnp.float32 if partial else x.dtype
    n = pl.cdiv(width, columns)
    # Trace the layer's actual hook, including the activation's clamp, form
    # and rounding. Only its arithmetic enters the Pallas program.
    if activation is not None:
        value = jax.ShapeDtypeStruct((columns,), x.dtype)
        traced = jax.make_jaxpr(activation)(*(value for _ in matrices))
        body, _, _ = programs.flattened(traced.jaxpr)

    def kernel(rows, banks, routes, index, scales, prior, out):
        row, column = pl.program_id(0), pl.program_id(1) * columns
        tile = pl.ds(column, columns)
        live = column + jnp.arange(columns) < width
        stack = () if index is None else (index[()],)

        def product(token, slot):
            expert = routes[token, slot]
            active = expert < experts
            bank = jnp.where(active, expert, 0) if dropped else expert
            source = token if activation is not None else token * slots + slot

            def accumulate(i, totals):
                start = i * step
                k = pl.ds(start, step)
                valid = start + jnp.arange(step) < depth
                vector = (rows[source, k] if depth % step == 0 else
                          triton.load(rows.at[source, k], mask=valid, other=0))
                vector = vector.astype(jnp.float32)

                def update(total, matrix):
                    position = (*stack, bank, k, tile)
                    block = (matrix[position] if depth % step == width % columns == 0 else
                             triton.load(matrix.at[position], mask=valid[:, None] & live[None, :], other=0))
                    return total + jnp.sum(vector[:, None] * block.astype(jnp.float32), axis=0)

                return tuple(update(total, matrix) for total, matrix in zip(totals, banks, strict=True))

            zero = jnp.zeros((columns,), jnp.float32)
            totals = jax.lax.fori_loop(0, pl.cdiv(depth, step), accumulate, (zero,) * len(banks))
            if activation is None:
                projected = totals[0].astype(dtype)
            else:
                rounded = tuple(v.astype(x.dtype) for v in totals)
                projected, = eval_jaxpr(body, traced.consts, *rounded)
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
        if width % columns:
            triton.store(out.at[row, tile], stored, mask=live)
        else:
            out[row, tile] = stored

    elements = tokens * slots * depth * width * len(matrices)
    read = tokens * slots * (depth * n * x.dtype.itemsize + depth * width * sum(
        bank.dtype.itemsize for bank in matrices))
    name = 'expert_vectors_in' if activation is not None else 'expert_vectors_out'
    return launches.pallas_call(
        kernel, name=name, grid=(count, n), interpret=routed.interpreted(),
        out_shape=outputs.output(dtype, count, width), compiler_params=triton.CompilerParams(num_warps=warps),
        cost_estimate=pl.CostEstimate(flops=2 * elements, transcendentals=0,
                                      bytes_accessed=read + count * width * dtype.itemsize),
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
    if not direct(generation.gpu_target(), *indices.shape, banks, shards):
        return None

    def local(x, matrices, ids, scales, prior, index):
        *inputs, down = matrices
        mid = _project(x, tuple(inputs), ids, index, activation=activation, dropped=dropped)
        if parts is None:
            return _project(mid, (down,), ids, index, weights=scales, initial=prior, dropped=dropped)
        slots = _project(mid, (down,), ids, index, partial=True, dropped=dropped)
        summed = jax.lax.psum(slots, parts).astype(x.dtype)
        return combined.weighted_slots(summed.reshape(*ids.shape, down.shape[-1]), scales, prior)

    prefix = (None,) if layer is not None else ()
    specs = (*(P(*prefix, None, None, parts) for _ in banks[:-1]), P(*prefix, None, parts, None))
    layout = (P(), specs, P(), P(), None if initial is None else P(), None if layer is None else P())
    return manual_map(local, layout, P())(tokens.astype(dtype), banks, indices, weights, initial, layer)
