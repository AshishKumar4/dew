"""The generator (docs/design/algebra.md §6.11, `dew.algebra.generate`): each written module is what
generation writes (its `--check`, run here on every train), each generated form is on par with its
declaration (check 1), a printed program computes what its jaxpr does bit for bit and its compensated print
keeps what its sums round away (`dew.algebra.printed`), and §1.5's acceptance cases are generated as their
error decides (`dew.algebra.acceptance`)."""

import functools
import importlib

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from reference_error import assert_as_exact, seeds_for

from dew.algebra import (
    acceptance,
    attention_cases,
    format_cases,
    generate,
    recurrence_cases,
    tangent_cases,
    tangents,
)
from dew.sampling import guidance_cases

DECLARING = (acceptance, attention_cases, format_cases, recurrence_cases, tangent_cases, guidance_cases)
"""The declaring modules (`generate.DECLARING`), imported: `generate.DECLARATIONS` holds each declaration."""

FORMS = [(name, policy) for name, form in generate.DECLARATIONS.items() for policy in form.cases.policies]


def _derived(name: str):
    """The generated function of a declaration, from its module beside the declaring one."""
    module, function = name.rsplit(".", 1)
    return getattr(importlib.import_module(f"{module}_derived"), function)


@pytest.fixture
def on_its_platform():
    """The platform a generated module was measured on, which its header names and its regeneration
    measures on again: armada's CPU, the one CI pins."""
    if jax.default_backend() != "cpu":
        pytest.skip("a generated module was measured on the CPU, and regenerates as its header says there")


def test_the_written_modules_are_what_generation_writes(on_its_platform):
    """Every generated module is what generation writes with no product precision configured (`--check`,
    the texts a process kept for the same inputs, `generate._kept`, held as regenerated ones: one that
    differs refused): a changed rule, declaration or chooser lands as a reviewed diff of generated code."""
    with jax.default_matmul_precision(None):
        made = generate.generate(check=True)
    assert {name for found in made for name in found.declarations} == set(generate.DECLARATIONS)
    if (kept := generate._kept()) is not None and (record := generate._read_kept(kept)) is not None:
        with pytest.raises(ValueError):
            generate._compared([(generate._SOURCE / path, text + "\n", ())
                                for path, text, _ in record["writes"][:1]], record["rules"])


def test_a_compiled_ftz_replay_flushes_each_equation_before_the_next_reads_it():
    """A candidate as an FTZ target computes it, compiled as the range check runs it (`generate._flushing`
    under the compile point, the pass off): fp32's least normal halved is subnormal, flushed to zero, so
    doubled it stays zero, never the least normal again as a compiler fusing the halving into the doubling
    would leave it."""
    from dew import algebra
    from dew.nn.kernels import options

    least = jnp.full((4,), np.finfo(np.float32).tiny, jnp.float32)
    with algebra.passes(on=False):
        found = options.owned_program(generate._flushing(lambda x: (x * 0.5) * 2.0))(least)
    np.testing.assert_array_equal(np.asarray(found), np.zeros(4, np.float32))


def test_one_helper_shares_a_mask_whose_literal_is_typed_by_the_value_it_selects():
    """Component sharing (`_component_sharing.shared`) factors one helper of two forms whose operations are
    the same: one whose float literals are written over the dtype of the value it selects (`printed.DtypeOf`
    of that operand) and one over another operand. A literal's dtype anchor is a slot of its own, joined
    with another only where every copy fills them alike (row 15684: a second helper repeated a positive
    mask's whole body where its anchor was its selected value)."""
    from dew.algebra import _component_sharing, printed

    def masked(gate, value):
        spread = jax.lax.broadcast_in_dim(gate, (4, 3), (0,))
        return jnp.where(spread > 0, value, 0.0)

    def body(function, *operands):
        found, _ = printed.formed(jax.make_jaxpr(function)(*operands))
        return found

    gate, value = jnp.zeros((4,), jnp.float32), jnp.zeros((4, 3), jnp.float32)
    # Each form's literals take the dtype of its first float operand: the gate, else the selected value.
    apart = body(masked, gate, value)
    alike = body(lambda value, gate: masked(gate, value), value, gate)
    found = _component_sharing.shared({"apart": apart, "alike": alike})
    # One helper, the one callee each form calls.
    helpers = {name for name in found if name not in ("apart", "alike")}
    calls = {}
    for name in ("apart", "alike"):
        values = [getattr(statement, "value", None) for statement in found[name].statements]
        calls[name] = {value.callee for value in values
                       if isinstance(value, printed.Call) and value.callee in found}
    assert len(helpers) == 1 and calls == {"apart": helpers, "alike": helpers}, (helpers, calls)
    # Each form, emitted calling the helper, computes its mask on values of both signs.
    emitted = printed.loaded_module("\n\n".join(form.render(name) for name, form in found.items()), "shared")
    gate = jnp.asarray([1.0, -2.0, 0.0, 3.0], jnp.float32)
    value = jnp.arange(1.0, 13.0, dtype=jnp.float32).reshape(4, 3)
    for (made,), name in ((emitted["apart"](gate, value), "apart"), (emitted["alike"](value, gate), "alike")):
        np.testing.assert_array_equal(np.asarray(made), np.asarray(masked(gate, value)), err_msg=name)
    # A helper traced as a call of its own (`jax.jit`), one of whose outputs its caller never reads, prints
    # without the work only that output reads (`printed.formed`): no mask of its unread mantissa.
    fields = jax.jit(lambda x: (jax.lax.bitcast_convert_type(x, jnp.int32) >> 23,
                                jax.lax.bitcast_convert_type(x, jnp.int32) & 0x7FFFFF))
    read, _ = printed.formed(jax.make_jaxpr(lambda x: fields(x)[0])(jnp.zeros((4,), jnp.float32)))
    exponent = printed.loaded_module(read.render("form"), "fields")["form"]
    np.testing.assert_array_equal(exponent(gate)[0], fields(gate)[0])
    assert all(eq.primitive is not jax.lax.and_p for eq in jax.make_jaxpr(exponent)(gate).jaxpr.eqns)


def exponentials(x):
    """`exp(x)`, a stable form's declaration in miniature."""
    return jnp.exp(x)


def test_a_derived_tangents_second_order_is_refused_where_it_overflows_as_written():
    """The range gate (`generate.in_range`) refuses a derived tangent whose second order overflows as
    written though its float64 truth is finite: `a * da + barrier(b * db)` at zero primals and directions
    `[2^64, 2^64]` and `[2^63, -2^64]` (its second direction each rolled along its row) has the second-order
    term `2^64 * 2^64 - 2^127`, whose product overflows float32 before its sum. A multiply-add contracting
    the two rounds once to the finite `2^127`; the gate compiles the second order as op-by-op execution
    rounds it (`_as_written`), so it refuses the tangent as that execution did."""
    big = 2.0 ** 64

    def tangent(a, b, da, db, value):
        # Its operands a derived tangent's: its primals, their directions, its forward's value (unread).
        return a * da + jax.lax.optimization_barrier(b * db)

    operands = (jax.ShapeDtypeStruct((2,), jnp.float32),) * 5

    def draw(seed, operands):
        return (jnp.zeros(2, jnp.float32), jnp.zeros(2, jnp.float32), jnp.asarray([big, big], jnp.float32),
                jnp.asarray([big / 2, -big], jnp.float32), jnp.zeros(2, jnp.float32))

    held = generate.in_range(tangent, operands, generate.Cases(operands=(operands,), draw=draw, seeds=1),
                             truth=tangent, primals=2)
    assert not held(tangent)


@pytest.mark.parametrize(("name", "policy"), FORMS, ids=[f"{name}-{policy}" for name, policy in FORMS])
def test_each_generated_form_is_on_par_with_its_declaration(name, policy):
    """Each generated form at each of its declaration's cases is on par with the declaration as written
    against its float64 truth (check 1), on the declaration's own draws and each adversarial family it states
    (`Cases.judged`), each judged apart, as its admission judged it."""
    form = generate.DECLARATIONS[name]
    if isinstance(form, generate.TangentForm):
        _assert_tangent_on_par(name, form, policy)
        return
    assert isinstance(form, generate.StableForm | generate.ComponentForm)
    truth = form.truth if isinstance(form, generate.ComponentForm) else form.function
    for operands in form.cases.operands:
        for family, drawn in form.cases.judged():
            assert_as_exact(jax.jit(functools.partial(_derived(name), policy=policy)), jax.jit(form.function),
                            lambda seed, operands=operands, drawn=drawn: drawn(seed, operands),
                            f"{name} ({policy}), {family}", seeds=form.cases.seeds, truth_fn=truth)


def _assert_tangent_on_par(name: str, form: generate.TangentForm, policy: str) -> None:
    """A derived tangent's (`name`, its declaration's qualified name) generated form, run through its binder
    (`tangents.tangent`) at its declaration's extents with its rows doubled, beside its transpose, on par with
    its reference against the float64 truth (check 1): JAX's derivative of its meaning, or the site's former
    arithmetic where the declaration states it (`TangentForm.baseline`), on the declaration's draws and each
    of its families, as its admission judged it."""
    for case in form.cases.operands:
        wide = any(jnp.dtype(primal.dtype) == jnp.float64 for primal in case)
        # A float64 case typed, and held, with 64-bit values on, as its generation chose it.
        with jax.enable_x64(new_val=wide):
            primals = tuple(jax.ShapeDtypeStruct((2 * primal.shape[0], *primal.shape[1:]), primal.dtype)
                            for primal in case)
            if wide:
                _assert_tangent_case_in_range(name, form, policy, primals)
            else:
                _assert_tangent_case_on_par(name.rsplit(".", 1)[1], form, policy, primals)


def _assert_tangent_case_in_range(name: str, form: generate.TangentForm, policy: str, primals: tuple) -> None:
    """A float64 case's generated form, run through its binder at `primals`: finite, and no normal float
    flushed to zero, wherever its float64 truth is a normal float (`_TangentCase.strict`), on its
    declaration's draws, families and range holds, as its generation held it. Check 1 judges no float64
    form: its truth is of its own precision."""
    held = generate._TangentCase.of(name, form, primals, {})
    count = len(primals)

    axes = None if form.layout == "elementwise" else tuple(range(1, len(primals[0].shape)))

    def tangent(*found):
        held = found[2 * count:]
        return tangents.tangent(name.rsplit(".", 1)[1], form.layout, found[:count], found[count:2 * count],
                                held[0] if len(held) == 1 else held, axes=axes, chosen=policy)

    with generate._generating(policy, tangents.TARGET):
        assert held.strict(tangent), f"{name} ({policy}): not in range where its float64 truth is"


def _baseline_of(baseline, count: int, *found):
    """A declaration's baseline (`TangentForm.baseline`) over a tangent's operands `(*primals, *directions,
    *values)`."""
    return baseline(*found[:2 * count])


def _assert_tangent_case_on_par(name: str, form: generate.TangentForm, policy: str, primals: tuple) -> None:
    count = len(primals)
    values = tuple(jax.ShapeDtypeStruct(leaf.shape, leaf.dtype)
                   for leaf in jax.tree.leaves(jax.eval_shape(form.meaning, *primals)))
    operands = (*primals, *primals, *values)
    written = (tangents.derived_function(form.meaning, primals) if form.baseline is None
               else functools.partial(_baseline_of, form.baseline, count))
    axes = None if form.layout == "elementwise" else tuple(range(1, len(primals[0].shape)))

    def emitted(*found):
        held = found[2 * count:]
        return tangents.tangent(name, form.layout, found[:count], found[count:2 * count],
                                held[0] if len(held) == 1 else held, axes=axes)

    results = tuple(jax.ShapeDtypeStruct(leaf.shape, leaf.dtype)
                    for leaf in jax.tree.leaves(jax.eval_shape(written, *operands)))
    pulled = (*operands, *results)
    truth = tangents.with_transpose(tangents.true_tangent(form.meaning, count, form.truth), count,
                                    len(values))
    with generate._generating(policy, tangents.TARGET):
        for family, drawn in (("drawn", form.cases.draw), *form.cases.families.items()):
            draw = tangents.cotangents_drawn(tangents.drawn(form.meaning, drawn, count), len(results))
            ours = jax.jit(tangents.with_transpose(emitted, count, len(values)))
            reference = jax.jit(tangents.with_transpose(written, count, len(values)))
            label = f"{name} ({policy}), {family}"

            def drawn_at(seed, draw=draw):
                return draw(seed, pulled)

            # A baseline is the site's former arithmetic, as exact as the form to within its roundings'
            # order: their paired ratio resolves at the seeds it takes (`seeds_for`).
            seeds = (form.cases.seeds if form.baseline is None
                     else seeds_for(reference, drawn_at, label, truth_fn=truth, dew_fn=ours))
            assert_as_exact(ours, reference, drawn_at, label, seeds=seeds, truth_fn=truth)


def nested(x, y):
    """A jit within the program and a constant it closes over."""
    table = jnp.asarray(np.arange(16.0, dtype=np.float32).reshape(4, 4))
    return jax.jit(lambda a: jnp.tanh(a) @ table)(x) + y


PAYLOAD = np.frombuffer(np.uint32(0x7FC00001).tobytes(), np.float32)[0]
"""A float32 NaN of a payload of its own, not the canonical one."""


PROGRAMS = {
    "products and reductions": lambda x, y: (jnp.dot(x, y.T), jnp.sum(x * 2.5, axis=1), jnp.max(y, axis=0)),
    "a nested call and a constant": nested,
    "selection, powers and casts": lambda x, y: jnp.where(x > y, x ** 3,
                                                          x.astype(jnp.bfloat16).astype(jnp.float32)),
    "a sort's several results": lambda x, y: jax.lax.sort((x, y), num_keys=1),
    "a sort's one result": lambda x, y: jax.lax.sort(x),
    "no outputs": lambda x, y: (),
    "a NaN's payload": lambda x, y: jax.lax.bitcast_convert_type(jnp.full_like(x, PAYLOAD), jnp.int32),
}
