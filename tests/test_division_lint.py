"""SLOP024: in the library, a JAX array is never divided by a compile-time constant no power of two
divides exactly by, which XLA computes as a product with the constant's rounded reciprocal, not correctly
rounded (rows 1402, 1403): a literal, a named constant, one computed from others or a format's, a module's
attribute or a dtype's scalar; by `/` or jax.numpy's division. `dew.nn.precision.divided` divides as IEEE
does. The rule reports only an operand it proves is a JAX array: a call of jax.numpy, jax.lax, jax.nn,
jax.random or jax.scipy, a method or a subscript of one, arithmetic with one, a parameter annotated as one,
or a name its function assigns one. A Python number, or a name it cannot prove, is no finding."""

import pytest
from tool_support import lint_codes


@pytest.mark.parametrize("first", ["a.py", "b.py"])
def test_a_constant_through_an_import_cycle_is_read_in_either_order(lint, tmp_path, first):
    """Two library modules importing each other's constants, read in either order, give each its
    constants: a division by one computed across the cycle is reported."""
    package = tmp_path / "src" / "dew"
    package.mkdir(parents=True)
    a = ("import jax.numpy as jnp\nBASE = 3\nfrom dew.b import SCALE\nSIX = SCALE\n"
         "def f(x):\n    return jnp.abs(x) / SIX")
    b = "from dew.a import BASE\nSCALE = BASE * 2\n"
    (package / "a.py").write_text(a)
    (package / "b.py").write_text(b)
    lint_codes(lint, tmp_path, ("src", "dew", first), (package / first).read_text())
    assert lint_codes(lint, tmp_path, ("src", "dew", "a.py"), a).count("SLOP024") == 1
