"""mamba_ssm's group-major SSD read adjoints applied to the Mosaic state walk's saved boundaries."""

import jax.numpy as jnp
import numpy as np

from dew.nn.kernels import mamba_ssd
from dew.nn.precision import two_product


def read_gradients(run, dy, leaving):
    """Compute dB and dC in separate grouped programs, then add their shared d(C Bᵀ) products.

    Mosaic's chunks are contiguous here (one unpacked sequence). Split physical state planes
    without joining a residual before its BF16 product. Only the scalar dA consumes the
    boundary trace and the compensated natural-log prefix.
    """
    call = run.call
    heads, groups = call.heads, call.heads // call.group
    width, values, length = call.width, call.value_width, call.rows
    def tokens(x, count, columns):
        return x.reshape(1, length, count, columns)

    def planes(x, shape):
        return tuple(p.swapaxes(-1, -2)[None] for p in
                     x.reshape(shape.parts, call.chunks, heads, width, values))

    entered = planes(run.h, call.memories)
    future = planes(leaving, call.gradient_memories)
    q, k = tokens(run.q, groups, width), tokens(run.k, groups, width)
    x, do = tokens(run.v, heads, values), tokens(dy, heads, values)
    dt = run.beta[None]
    hi, lo = run.prefix
    ln2 = np.float32(np.log(2.))
    logs, err = two_product(hi, jnp.full_like(hi, ln2), bit_split=True)
    low = err + (hi * np.float32(np.log(2.) - float(ln2)) + lo * ln2)
    prefix = (logs[None], low[None])
    grads = mamba_ssd.grouped_read_grads(x, dt, prefix, k, q, do, entered, future,
                                         chunk=call.chunk, interpret=call.interpret)
    dc, db, dcb, prev, after, intra = grads
    ds = dcb.transpose(0, 1, 3, 2, 4).reshape(length, groups * call.chunk)
    # The gate prefix derivative across an entire chunk reads just the two leading state planes,
    # like the original memory reduction. Leave each key-block's partial for its existing sum.
    trace = (entered[0].astype(jnp.float32) * future[0].astype(jnp.float32)).sum(-2)
    memory = trace.reshape(call.chunks, heads, width // call.block, call.block).transpose(2, 1, 0, 3)
    return (dc.reshape(length, -1), db.reshape(length, -1), None, prev, after,
            memory.reshape(-1, heads, call.chunks * call.block), ds, intra.reshape(heads, length))
