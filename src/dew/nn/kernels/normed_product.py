"""A pre-norm's RMS norm and the projection that reads it as one product (kernel-templates.md, the GEMM's row
15): `rms_normalized(x, scale) @ matrix`, the normalized rows never written to global memory.

The norm's row factor commutes with the product, `(x · r · w) @ W = r · ((x · w) @ W)`, so the product
takes it in its epilogue (each output row times its row's inverse root, `r = rsqrt(mean(x²) + ε)` in fp32;
the power of two of it in the prologue, exactly, so the sums keep the normalized rows' range,
`split_inverse`), and its depth factor, the norm's weight (or `1 + w`, `scale_offset`), in its prologue, the
operands in the rows' dtype: a bf16 product's packed multiplies (HMUL2.BF16), its tile held as loaded, no
widening and
narrowing of each element (FS-PACKED-PROLOGUE: the normed prologue's fp32 transform of each loaded tile,
repeated at every column tile, ran a GH200's 8B qkv projection at 338 us against the plain product's 254,
FS-PROLOGUE-PROF). The rounding points move (§13, question 2): the rows times the weight rounded once to
their dtype, the row factor applied to the fp32 sums, where the norm rounds the normalized rows (after
its weight, or before it as well, `scale_after_cast`); test_normed_product holds each form to check 1
against the norm and the projection as the layers run them.

Its derivative is the norm's and the projection's own: the fused launch is bound as a launch of its eager
twin's meaning, the norm then the product as the layers compose them (`derivatives.bind`'s launch), every
order JAX's of the twin, their products bf16 as theirs are."""

import jax.numpy as jnp

from dew.nn import norms
from dew.nn.derivatives import Realization, Statement, bind
from dew.nn.kernels import gemm
from dew.nn.kernels.templates.hooks import Hook, Side
from dew.nn.precision import rms_statistics


def depth_scaled(rows, power, scale):
    """A loaded tile of the product's rows times each row's power of two and the norm's weight along its
    depth, all in the rows' dtype (the prologue: packed multiplies, the tile as loaded; the power's exact)."""
    return rows * power[:, None] * scale[None, :]


def row_scaled(acc, remainder):
    """The product's fp32 sums times what of each row's inverse root its power of two left (the epilogue)."""
    return acc * remainder[:, None]


def split_inverse(inverse):
    """Each row's inverse root as an exact power of two and what it leaves in [1/2, 1) (`jnp.frexp`): the
    rows scaled by the power stay as near one as normalized rows (none of the product's sums past the plain
    norm's range, nor its products under the least normal where the norm's are not), exactly, and the rest
    applies to the fp32 sums. A row whose mean square overflows its statistics' dtype, its inverse zero,
    takes a power of zero, so its output is the norm's, zero, where a power of one left its rows whole and
    their products past the largest (the order contract's 2^63 draw: inf times zero, NaN)."""
    remainder, exponent = jnp.frexp(inverse)
    return jnp.where(inverse == 0, 0.0, jnp.ldexp(jnp.ones_like(inverse), exponent)), remainder


def normed_product(x, scale, matrix, *, epsilon: float, scale_offset: bool, scale_after_cast: bool,
                   out_dtype, transpose_rhs: bool = False):
    """`x` `[rows, depth]` through the RMS norm of weight `scale` `[depth]` (`norms.rms_normalized`'s
    `scale_offset` and `scale_after_cast`, its statistics fp32), in `x`'s dtype, times `matrix`
    `[depth, width]` (`[width, depth]` where `transpose_rhs`): `[rows, width]` in `out_dtype`, the norm's
    factors in the product's prologue and epilogue (the module's docstring), its derivative the norm's and
    the product's."""
    dtype = x.dtype

    def eager(x, parameters):
        scale, matrix = parameters
        normed = norms.rms_normalized(x, scale, epsilon, dtype, scale_offset, scale_after_cast,
                                      fp32_statistics=True, implementation='xla')
        return gemm.gemm(normed, matrix, None, out_dtype=out_dtype, transpose_rhs=transpose_rhs)

    def fused(x, parameters):
        scale, matrix = parameters
        power, remainder = split_inverse(rms_statistics(x, epsilon)[1][:, 0])
        weight = (1.0 + scale if scale_offset else scale).astype(dtype)
        return gemm.gemm(x, matrix, None, out_dtype=out_dtype, transpose_rhs=transpose_rhs,
                         prologue=Hook(depth_scaled, (Side(power.astype(dtype), ("rows",)),
                                                      Side(weight, ("depth",)))),
                         epilogue=Hook(row_scaled, (Side(remainder, ("rows",)),)))

    # The fused launch's value, its meaning the eager norm then product, whose derivatives JAX takes.
    return bind(Statement("test_a_normed_product_holds_every_order", meaning=eager),
                Realization(fused, launch=True))(x, (scale, matrix))
