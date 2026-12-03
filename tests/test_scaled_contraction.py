"""The scaled contraction (`scaled_contraction_p`): a sum of contractions of products and quotients formed
apart from their binades, its every order the primitive again."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from dew.nn.kernels.templates.scaled_contraction import Form, contract


def test_a_subscript_naming_a_letter_twice_is_refused():
    """`ii ->`, a trace, is no form of the sum's: refused by name."""
    with pytest.raises(ValueError):
        contract(Form(("ii",), ((1, (((0, 1),),)),), ""), jnp.ones((2, 2), jnp.float32))


def test_a_batched_sum_shares_an_unbatched_terms_operand():
    """`x + y` (two terms) batched along `x` alone is each example's `x` plus the shared `y`."""
    form = Form(("i", "i"), ((1, (((0, 1),),)), (1, (((1, 1),),))), "i")
    x = jnp.arange(6.0, dtype=jnp.float32).reshape(3, 2)
    y = jnp.asarray([0.5, -2.0], jnp.float32)
    found = jax.vmap(lambda each: contract(form, each, y))(x)
    np.testing.assert_array_equal(np.asarray(found), np.asarray(x + y))


MEAN = Form(("k", "kd"), ((1, (((0, 1),), ((1, 1),))),), "d", divisor=((1, (((0, 1),),)),), divided="")
"""`sum_k m_k v_kd / sum_k m_k`: a mean whose divisor is its own operand's sum."""


DIVIDED = Form(("", ""), ((1, (((0, 1),),)),), "", divisor=((1, (((1, 1),),)),), divided="")
"""`x / y`, `y` the divisor's own sum."""


SPREAD = [[2.0 ** 127], [-(2.0 ** 127)], [2.0 ** -30], [0.0]]
"""Values that cancel past fp32's range beside a part far beneath them (row 12452's witness)."""


def test_a_part_beneath_values_that_cancel_survives_them_at_every_order():
    """A mean of four unit masses over values `[2^127, -2^127, 2^-30, 0]` is `2^-32`: the values contracted a
    band at a time into exponent bins (`scaled_contraction._banded`), where one exponent for the group
    (`2^127`) flushed `2^-30` and gave 0 (row 12452). So is the tangent of a mean of values all `2^127`
    along that direction (the reference's value-only tangent, the row's witness); the gradient along the
    masses is `(v_k - mean) / 4`, and its tangent along the values the same of the direction, at second
    order; each batch row's under `vmap` as alone."""
    masses = jnp.ones(4, jnp.float32)
    spread = jnp.asarray(SPREAD, jnp.float32)
    large = jnp.full((4, 1), 2.0 ** 127, jnp.float32)
    np.testing.assert_array_equal(np.asarray(contract(MEAN, masses, spread)), [2.0 ** -32])
    _, tangent = jax.jvp(lambda v: contract(MEAN, masses, v), (large,), (spread,))
    np.testing.assert_array_equal(np.asarray(tangent), [2.0 ** -32])
    pulled = np.asarray([2.0 ** 125, -(2.0 ** 125), 3 * 2.0 ** -34, -(2.0 ** -34)], np.float32)
    found = jax.grad(lambda m: contract(MEAN, m, spread)[0])(masses)
    np.testing.assert_array_equal(np.asarray(found), pulled)
    _, second = jax.jvp(lambda v: jax.grad(lambda m: contract(MEAN, m, v)[0])(masses), (large,), (spread,))
    np.testing.assert_array_equal(np.asarray(second), pulled)
    rows = jax.vmap(lambda v: contract(MEAN, masses, v))(jnp.stack([spread, large]))
    np.testing.assert_array_equal(np.asarray(rows), [[2.0 ** -32], [2.0 ** 127]])


ATTENTION_MEAN = Form(("bhgqk", "bkhd"), ((1, (((0, 1),), ((1, 1),))),), "bhgqd",
                      divisor=((1, (((0, 1),),)),), divided="bhgq")
"""The reference attention's mean (`attention._scaled_mean`): masses over keys `k` against values, divided by
the masses' own sum over `k`, which the result does not read."""


def test_a_transposed_letter_no_factor_reads_forms_no_product_over_the_others():
    """The masses' cotangent of the attention mean at the sm90 matrix cell's width (1024 queries and keys,
    256 channels, eight heads in four groups): the divisor's term reads `k` through the masses alone, its
    unit operand along `k` held apart from the cotangent's group it is a factor of (`Form.units`), so no
    array the lowered program forms is larger than a sum's operands or its terms' results, where held with
    it the group formed `bhgqdk`, 8 GiB, four held at once (row 12979). Lowered, never compiled or run."""
    from jax.extend.mlir import ir

    from dew.nn.kernels.lowered import read_operations

    masses = jax.ShapeDtypeStruct((1, 4, 2, 1024, 1024), jnp.float32)
    values = jax.ShapeDtypeStruct((1, 1024, 4, 256), jnp.float32)
    grad = jax.grad(lambda m, v: jnp.sum(contract(ATTENTION_MEAN, m, v)), argnums=(0, 1))

    def size(operation):
        ranked = [ir.RankedTensorType(result.type) for result in operation.results
                  if isinstance(result.type, ir.RankedTensorType)]
        return max((int(np.prod(kind.shape)) for kind in ranked), default=None)

    # What a sum forms beside its operands: its terms' results, one a term, stacked to join them.
    from reference_error import equations

    from dew.nn.kernels.templates.scaled_contraction import scaled_contraction_p

    sums = [equation for equation in equations(jax.make_jaxpr(grad)(masses, values))
            if equation.primitive is scaled_contraction_p]
    bound = max(max(*(int(np.prod(atom.aval.shape)) for atom in equation.invars),
                    len(equation.params["form"].terms) * int(np.prod(equation.outvars[0].aval.shape)))
                for equation in sums)
    largest = max(read_operations(jax.jit(grad).lower(masses, values), size))
    assert largest <= bound, (largest, bound)


