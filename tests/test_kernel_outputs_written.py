"""Every output a launch declares is written on every path (the unwritten-output audit, Main 11-08: an output
some program skips trips `jax_debug_nans` wherever the launch runs alone, and holds whatever memory held).
The fused norms' and SiLU products' Triton launches, the TPU's GEMM launches, interpreted on a CPU over
finite operands, forward and reverse, at the shapes that take their less common paths: a row past the norm's
register tile, a residual stream, a gate, an activation after the norm, ragged groups with an empty one and
rows past them; and Mosaic GPU's grouped GEMM launches, the class's one gate. `kernel_outputs`'
`launched_outputs` runs each launch alone and reads every output it declares, those its caller slices away
too; an element it never wrote holds the interpreter's NaN."""


import jax
import jax.numpy as jnp
import numpy as np

from dew.nn.kernels import norm_swiglu
from dew.nn.norms import stream_rms_normalized


def pulled(function, *operands):
    """`function`'s value and its operands' gradients at an all-ones cotangent: its forward's launches
    and its reverse's."""
    value, pull = jax.vjp(function, *operands)
    return value, pull(jax.tree.map(jnp.ones_like, value))


def drawn(*shapes, dtype=jnp.bfloat16):
    rng = np.random.default_rng(4880)
    return tuple(jnp.asarray(rng.standard_normal(shape), dtype) for shape in shapes)


def seam(*, epilogue=None):
    def portable(x, branch, scale):
        return stream_rms_normalized(x, branch, scale, 1e-5, jnp.bfloat16, scale_offset=False,
                                     scale_after_cast=False, fp32_statistics=True, implementation="xla",
                                     activation=epilogue)

    return lambda x, branch, scale: norm_swiglu.stream_rms_norm(x, branch, scale, 1e-5, jnp.bfloat16,
                                                               offset=False, after_cast=False,
                                                               portable=portable, epilogue=epilogue)


