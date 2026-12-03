"""An operation is known by its object (dew.nn.programs): what JAX states of its own primitives each analysis
reads, and what each analysis does with a primitive it does not know, one of another library's or a user's
under any name."""

from jax.extend import core as jcore
from jax.interpreters import mlir


def named(name: str, function, operands: int = 1) -> jcore.Primitive:
    """A primitive of a user's under `name`, computing `function` over `operands` arrays of one shape."""
    made = jcore.Primitive(name)
    made.def_impl(function)
    made.def_abstract_eval(lambda first, *rest: first)
    mlir.register_lowering(made, mlir.lower_fun(function, multiple_results=False))
    return made


