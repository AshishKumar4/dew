"""Regenerate the derived tangents and compare the emitted forms with their declarations and float64
truths."""

import importlib

import jax
import jax.numpy as jnp
import pytest
from reference_error import assert_as_exact, seeds_for

from dew.nn.derived import tangents
from tools.algebra import generate

importlib.import_module(generate.DECLARING)
FORMS = [(name, policy) for name, form in generate.DECLARATIONS.items() for policy in form.cases.policies]


@pytest.mark.parametrize(("name", "policy"), FORMS, ids=[f"{name}-{policy}" for name, policy in FORMS])
def test_each_generated_form_is_on_par_with_its_declaration(name, policy):
    """The generated tangent and its transpose, bound at twice the row count, hold check 1
    against JAX's derivative of its meaning or the site's former arithmetic, on each of its families."""
    form = generate.DECLARATIONS[name]
    for case in form.cases.operands:
        wide = any(jnp.dtype(primal.dtype) == jnp.float64 for primal in case)
        # A float64 case typed, and held, with 64-bit values on, as its generation chose it.
        with jax.enable_x64(new_val=wide):
            primals = tuple(jax.ShapeDtypeStruct((2 * primal.shape[0], *primal.shape[1:]), primal.dtype)
                            for primal in case)
            _check_tangent_case(name, form, policy, primals, wide=wide)


def _check_tangent_case(qualified, form, policy, primals, *, wide):
    name, count = qualified.rsplit(".", 1)[1], len(primals)
    axes = None if form.layout == "elementwise" else tuple(range(1, len(primals[0].shape)))

    def emitted(*found):
        held = found[2 * count:]
        return tangents.tangent(name, form.layout, found[:count], found[count:2 * count],
                                held[0] if len(held) == 1 else held, axes=axes,
                                chosen=policy if wide else None)

    if wide:
        # At float64 the truth has the same precision. The generator checks range and normal outputs.
        case = generate._TangentCase.of(qualified, form, primals, {})
        with generate._generating(policy):
            assert case.strict(emitted), (qualified, policy)
        return

    def baseline(*found):
        return form.baseline(*found[:2 * count])

    values = tuple(jax.ShapeDtypeStruct(leaf.shape, leaf.dtype)
                   for leaf in jax.tree.leaves(jax.eval_shape(form.meaning, *primals)))
    operands = (*primals, *primals, *values)
    written = tangents.derived_function(form.meaning, primals) if form.baseline is None else baseline
    results = tuple(jax.ShapeDtypeStruct(leaf.shape, leaf.dtype)
                    for leaf in jax.tree.leaves(jax.eval_shape(written, *operands)))
    pulled = (*operands, *results)
    truth = tangents.with_transpose(tangents.true_tangent(form.meaning, count, form.truth), count,
                                    len(values))
    with generate._generating(policy):
        ours = jax.jit(tangents.with_transpose(emitted, count, len(values)))
        reference = jax.jit(tangents.with_transpose(written, count, len(values)))
        for family, drawn in (("drawn", form.cases.draw), *form.cases.families.items()):
            draw = tangents.cotangents_drawn(tangents.drawn(form.meaning, drawn, count), len(results))
            label = f"{name} ({policy}), {family}"

            def drawn_at(seed, draw=draw):
                return draw(seed, pulled)

            # A baseline is the site's former arithmetic, as exact as the form to within its roundings'
            # order: their paired ratio resolves at the seeds it takes (`seeds_for`).
            seeds = (form.cases.seeds if form.baseline is None
                     else seeds_for(reference, drawn_at, label, truth_fn=truth, dew_fn=ours))
            assert_as_exact(ours, reference, drawn_at, label, seeds=seeds, truth_fn=truth)
