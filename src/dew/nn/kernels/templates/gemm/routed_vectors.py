"""Vector decode over dense projections and active expert banks.
Each route and column strip can split into independent depth ranges.
Bank outputs round after the depth and tensor sums, before activation
or combination with the other routes of the same token.
"""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton
from jax.sharding import PartitionSpec as P

from dew.mesh import TENSOR_AXIS, kept_axes, logical_spec
from dew.nn.kernels import combined, generation, launches, routed
from dew.nn.kernels.templates import copies, outputs
from dew.nn.kernels.templates.inline_work import SECTOR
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


def _schedule(target, strips, depth, width, dtype, height, count, products, contiguous):
    """One column sector per vector and a pair of warps reducing depth.
    Split only far enough to fill the machine. Several rows can share
    an MMA fragment."""
    warp = target.multiprocessor.warp_threads
    elements = copies.ROW_BYTES // dtype.itemsize
    if height > 1:
        share = pl.cdiv(strips * width, target.multiprocessors)
        columns = min(pl.next_power_of_2(width), warp, pl.next_power_of_2(share))
        columns = max(columns, height)
        step = max(height, min(pl.next_power_of_2(depth), warp * elements // columns))
        return step, columns, 1, 1
    columns = min(pl.next_power_of_2(width), SECTOR // dtype.itemsize)
    warps = SECTOR // copies.ROW_BYTES
    # Contiguous depth fragments reduce in their own lanes, without
    # transposing a tile. Each lane can accumulate a warp's worth of terms.
    values = warp if contiguous else 2 * elements
    step = min(pl.next_power_of_2(depth), warps * warp * values // (columns * products))
    blocks = strips * pl.cdiv(width, columns)
    wanted = pl.cdiv(target.multiprocessors, blocks)
    steps = pl.cdiv(depth, step)
    splits = min(steps, wanted)
    if target.l2_bytes:
        partial = count * width * products * jnp.dtype(jnp.float32).itemsize
        splits = min(splits, max(1, target.l2_bytes // (2 * partial)))
    # A split that does not shorten the longest depth range only adds
    # scratch and a partial for the final reduction.
    return step, columns, warps, pl.cdiv(steps, pl.cdiv(steps, splits)) if splits > 1 else 1


def _activate(values, dtype, activation, limit, *, tile: bool):
    """The expert's rounding points in a native store or after a split reduction."""
    from dew.nn import activations
    from dew.nn.kernels.fused_gemm import _inlined

    if tile:
        hook = (activations.relu2 if activation == "relu2" else activations.gated_hook(activation, limit))
        args = tuple(value.astype(dtype) for value in values)
        program = jax.make_jaxpr(hook)(*(jax.ShapeDtypeStruct(v.shape, dtype) for v in args))
        return _inlined(program, *args)[0]
    args = tuple(rounded_to(value, dtype).astype(dtype) for value in values)
    if activation == "relu2":
        return activations.relu2(*args)
    gate, up = args
    product = activations.gated_product(activation, implementation="xla")
    return product(*activations.swiglu_clamped(gate, up, limit))


def _panel(matrix, bank, k, tile, valid, live, *, contiguous, aligned):
    """Address the matrix and its edge mask in the bank's physical order."""
    position = (*bank, tile, k) if contiguous else (*bank, k, tile)
    if aligned:
        return matrix[position]
    mask = valid[:, None] & live[None, :]
    return triton.load(matrix.at[position], mask=mask.T if contiguous else mask, other=0)


def _contract(x, matrices, ids, layer, *, name, dtype, dropped=False, activation=None, limit=None,
              contiguous: bool = False, prologue=None, epilogue=None):
    """One strip of every bank per program. A vector splits over depth,
    with every step visited once, even for non-divisible split counts.
    A dense vmap can fold onto multiple uniform groups of several strips.
    `contiguous` banks lie `[expert, column, depth]` and are read so.
    A dense row's entrywise `prologue` maps each loaded tile of its row and
    its `epilogue` the fp32 sums, in the store or after a split's sum.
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
        generation.gpu_target(), strips, depth, width, matrices[0].dtype, height, count, len(matrices),
        contiguous)
    tiles, steps = pl.cdiv(width, columns), pl.cdiv(depth, step)
    partial = splits > 1
    stored = jnp.dtype(jnp.float32 if partial else dtype)
    fused = activation is not None and not partial
    if contiguous:
        # A view of the resident [expert, column, depth] bank.
        matrices = tuple(jnp.swapaxes(matrix, -2, -1) for matrix in matrices)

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
                        triton.load(rows.at[source, k], mask=valid, other=0))
                if prologue is not None:
                    left = _hooked(prologue, left.reshape(1, step)).reshape(step).astype(x.dtype)
                left = left.astype(jnp.float32)

            def update(total, matrix):
                block = _panel(matrix, (*stack, expert), k, tile, valid, live, contiguous=contiguous,
                               aligned=depth % step == width % columns == 0)
                if batch:
                    return total + triton_dot(left, block)
                vector = left[None, :] if contiguous else left[:, None]
                return total + vector * block.astype(jnp.float32)

            return tuple(update(total, matrix) for total, matrix in zip(totals, banks, strict=True))

        held = (columns, step) if contiguous else (height if batch else step, columns)
        zero = jnp.zeros(held, jnp.float32)
        start = split * steps // splits
        end = (split + 1) * steps // splits
        if dropped:
            # Every lane sees the same route. A dropped one has no
            # matrix, so all its depth ranges have zero trips.
            end = jnp.where(expert < experts, end, start)
        totals = jax.lax.fori_loop(start, end, accumulate, (zero,) * len(banks))
        if not batch:
            totals = tuple(jnp.sum(value, axis=1 if contiguous else 0) for value in totals)
        if fused:
            totals = (_activate(totals, dtype, activation, limit, tile=True),)
        if epilogue is not None and not partial:
            totals = tuple(_hooked(epilogue, total.reshape(1, columns)).reshape(columns) for total in totals)
        at = pl.ds(row, height) if batch else row
        position = (at, split, tile) if partial else (at, tile)
        for out, total in zip(outputs_, totals, strict=True):
            value = total.astype(stored)
            if width % columns or per_group % height:
                mask = present[:, None] & live[None, :] if batch else live
                triton.store(out.at[position], value, mask=mask)
            else:
                out[position] = value

    shape = outputs.output(stored, count, *((splits,) if partial else ()), width)
    read = (count * depth * tiles * x.dtype.itemsize
            + strips * depth * width * sum(bank.dtype.itemsize for bank in matrices)
            + (0 if ids is None else ids.size * tiles * splits * ids.dtype.itemsize))
    stores = 1 if fused else len(matrices)
    values = count * width
    estimate = pl.CostEstimate(flops=2 * values * len(matrices) * depth,
                               transcendentals=values if fused and activation != "relu2" else 0,
                               bytes_accessed=read + values * stores * stored.itemsize * splits)
    products = launches.pallas_call(
        kernel, name=name, grid=(strips, tiles, splits), interpret=routed.interpreted(),
        out_shape=(shape,) * stores, compiler_params=triton.CompilerParams(num_warps=warps),
        cost_estimate=estimate,
    )(x, matrices, None if ids is None else ids.ravel(), layer)
    if partial:
        sums = tuple(jnp.sum(value, axis=1) for value in products)
        if activation is not None:
            return (_activate(sums, dtype, activation, limit, tile=False),)
        if epilogue is not None:
            return tuple(epilogue(value).astype(dtype) for value in sums)
        # The combine widens these rows. Keep the intermediate rounding
        # even when XLA places the multiply in the reduction's fusion.
        if dtype != jnp.float32:
            return tuple(rounded_to(value, dtype).astype(dtype) for value in sums)
        return sums
    return products


def dense(x, matrix, *, dtype, contiguous: bool = False, prologue=None, epilogue=None):
    """One dense matrix or a uniform vmap batch in its existing rank-three view, read with its depth
    contiguous where it lies so, a row's side-free hooks (`_contract`) in the launch."""
    out, = _contract(x, (matrix,), None, None, name='dense_vector', dtype=dtype, contiguous=contiguous,
                     prologue=prologue, epilogue=epilogue)
    return out


def _hooked(hook, tile):
    """A launch's entrywise hook on `tile`, its calls opened into the kernel's own arithmetic."""
    from dew.nn.kernels.fused_gemm import _inlined

    return _inlined(jax.make_jaxpr(hook)(jax.ShapeDtypeStruct(tile.shape, tile.dtype)), tile)[0]


def plan(tokens, banks, indices, weights, initial, layer, *, activation, limit, dropped: bool, dtype,
         precision, contiguous: bool = False):
    """Bind the local rows and split the hidden dimension over a remaining
    tensor axis. Return the launch without running it, or None for grouped dispatch.
    `contiguous` banks are read where they lie, each expert's depth contiguous."""
    from dew.nn.kernels.generation import Choice

    # A named projection owns its product and the sort feeding it.
    if any(generation.kernel_named(choice) is not None for choice in (
            Choice.GROUPED_MATMUL, Choice.GATE_UP, Choice.GEMM_EPILOGUE, Choice.GEMM_PROLOGUE,
            Choice.ROUTED_SUM, Choice.GATED_MLP)):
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
        flat = x.reshape(-1, x.shape[-1]).astype(dtype)
        flat_ids = ids.reshape(-1, slots)
        mid, = _contract(flat, tuple(inputs), flat_ids, index, name='expert_vectors_in', dtype=dtype,
                         dropped=dropped, activation=activation, limit=limit, contiguous=contiguous)
        products, = _contract(mid, (down,), flat_ids, index, name='expert_vectors_out',
                              dtype=jnp.float32 if parts is not None else dtype, dropped=dropped,
                              contiguous=contiguous)
        if parts is not None:
            products = jax.lax.psum(products, parts)
            products = rounded_to(products, dtype).astype(dtype)
        ordered = products.reshape(*ids.shape, down.shape[-1])
        return combined.weighted_slots(ordered, scales, prior)

    prefix = (None,) if layer is not None else ()
    specs = (*(P(*prefix, None, None, parts) for _ in banks[:-1]), P(*prefix, None, parts, None))
    placed = (layout, specs, layout, layout, None if initial is None else layout,
              None if layer is None else P())
    launch = manual_map(local, placed, layout)
    return functools.partial(launch, tokens, banks, indices, weights, initial, layer)
