"""What a GEMM epilogue's derivative reads, from its programs (`gemm`'s hooked backward): an accumulator read
through one rounding alone and whether a stored output holds that rounding exactly (a kept output standing in
for its accumulator, row 1376), and the widths its cotangents arrive in (a joined launch's operand dtype)."""

import jax
import jax.numpy as jnp

from dew.nn.precision_values import dtype_lossless_in
from dew.nn.programs import called, computed


def read_rounded_alone(jaxpr, var, width) -> bool:
    """Whether `jaxpr` reads `var` only through conversions to `width` (and calls whose programs do,
    `called`): every value it computes of `var` then a function of that rounding."""
    return all(dtype == width for dtype in _first_conversions(jaxpr, var))


def accumulator_dtype(jaxpr, result):
    """An accumulator read only through one narrowing is summed for that rounding. A later
    widening in the hook has the same effect as one made by the output store."""
    widths = set(_first_conversions(jaxpr, jaxpr.invars[0]))
    if len(widths) == 1:
        width = widths.pop()
        if width is not None and jnp.issubdtype(width, jnp.floating) and dtype_lossless_in(width, result):
            return width
    return result


def _first_conversions(jaxpr, var):
    """The dtype each use converts to before reading the value, or None for a full-width read."""
    if var in jaxpr.outvars:
        yield None
        return
    for eqn in jaxpr.eqns:
        if var not in eqn.invars:
            continue
        if eqn.primitive is jax.lax.convert_element_type_p:
            yield eqn.outvars[0].aval.dtype
            continue
        body = called(eqn)
        if body is None:
            yield None
            return
        for inner, outer in zip(body.invars, eqn.invars, strict=True):
            if outer is var:
                yield from _first_conversions(body, inner)


def rounding(jaxpr, var):
    """The value of `jaxpr` that is `var` rounded, where `var`'s one reader is that conversion, or a call
    whose program's is (`dew.nn.programs.called`: an epilogue its fused consumer's derivative declares,
    `fused_gemm._declared`), its output then the call's; None otherwise."""
    reading = [eqn for eqn in jaxpr.eqns if var in eqn.invars]
    if len(reading) != 1:
        return None
    (eqn,) = reading
    if eqn.primitive is jax.lax.convert_element_type_p:
        return eqn.outvars[0]
    body = called(eqn)
    if body is None or eqn.invars.count(var) != 1:
        return None
    inner = rounding(body, body.invars[eqn.invars.index(var)])
    return eqn.outvars[body.outvars.index(inner)] if inner in body.outvars else None


def passes_cotangent(vjp: tuple, at: int, dtypes: tuple, narrow) -> bool:
    """Whether the epilogue's VJP (`_epilogue_vjp`'s program) hands its accumulator `at` a cotangent whose
    values `narrow` holds exactly: one output's passed through unchanged (a bias's, a cast's) in a dtype
    `narrow` holds, or a value rounded to such a dtype and only widened since (a nonlinear epilogue's
    cotangent of a bf16 rounding of its accumulator: the rounding's transpose rounds it to bf16, its
    widening back holds it), read from the VJP's own program, its result traced back through conversions
    and calls (`converted_from`: a fused consumer's declared derivative transposes inside its call,
    `fused_gemm._declared`, row 14270)."""
    closed, cotangents = vjp
    chain = converted_from(closed.jaxpr, closed.jaxpr.outvars[at])
    narrow = jnp.dtype(narrow)

    def held(dtype) -> bool:
        return dtype_lossless_in(dtype, narrow)

    widened = True  # every conversion between a value of the chain and the result widens, exactly
    for value, source in zip(chain, (*chain[1:], None), strict=True):
        if widened and held(value.aval.dtype):
            return True
        if source is not None:
            widened = widened and dtype_lossless_in(source.aval.dtype, value.aval.dtype)
    if chain[-1] not in cotangents:
        return False
    # Its cotangent held only where every conversion since widened it exactly, the stored output's cast to
    # the epilogue's own output dtype (`gemm._pulled`'s, ahead of the VJP) among them: an fp16 cotangent
    # rounded to bf16 on its way (65504 to 65536) is no longer one fp16 holds.
    stored = dtypes[cotangents.index(chain[-1])]
    return widened and dtype_lossless_in(stored, chain[-1].aval.dtype) and held(stored)


def converted_from(jaxpr, var) -> list:
    """`var`, then each value it is converted from (a conversion's, value-preserving reshape's, or copy's
    operand) or passed out of a call as (`called`: a call's result is its program's, an operand of the call
    its program's parameter), back to a value `jaxpr` takes or computes otherwise: the chain a value's dtypes
    run through to it."""
    chain = [var]
    producers = {out: equation for equation in jaxpr.eqns for out in equation.outvars}
    while computed(var) and var in producers:
        equation = producers[var]
        if equation.primitive in (jax.lax.convert_element_type_p, jax.lax.reshape_p, jax.lax.copy_p):
            var = equation.invars[0]
            chain.append(var)
            continue
        body = called(equation)
        if body is None:
            break
        inner = converted_from(body, body.outvars[equation.outvars.index(var)])
        chain.extend(inner)
        if inner[-1] not in body.invars:
            break
        var = equation.invars[body.invars.index(inner[-1])]
        chain.append(var)
    return chain
