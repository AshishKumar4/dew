"""The generator (docs/design/algebra.md §6.11, `dew.algebra.generate`): each written module is what
generation writes (its `--check`, run here on every train), each generated form is on par with its
declaration (check 1), a printed program computes what its jaxpr does bit for bit and its compensated print
keeps what its sums round away (`dew.algebra.printed`), and §1.5's acceptance cases are generated as their
error decides (`dew.algebra.acceptance`)."""

import dataclasses
import functools
import importlib
import os
import subprocess
import sys
import types

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from reference_error import assert_as_exact

from dew import algebra
from dew.algebra import (
    _generated,
    acceptance,
    attention_cases,
    error,
    format_cases,
    generate,
    printed,
    recurrence_cases,
    tangent_cases,
    tangents,
    terms,
)
from dew.nn.kernels import generation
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
    """Every declaring module's generated module, regenerated in memory, is the one written (`--check`): a
    changed rule, declaration or chooser lands as a reviewed diff of generated code. Regenerated with no
    product precision configured, as a bare `python -m dew.algebra.generate` runs it: what is written does
    not depend on the suite's configured highest."""
    with jax.default_matmul_precision(None):
        made = generate.generate(check=True)
    assert {name for found in made for name in found.declarations} == set(generate.DECLARATIONS)


_ISOLATED = """
from dew.algebra.generate import ComponentForm, declare, float32_cases


def _affine(x):
    return x * 2 + 1


AFFINE = declare(__name__, "affine", ComponentForm(_affine, _affine, float32_cases(((8,),))))
"""

_COMMAND = ("import runpy; from dew.algebra import generate; generate.DECLARING = ('isolated.cases',); "
            "runpy.run_module('dew.algebra.generate', run_name='__main__', alter_sys=True)")
"""The command as `python -m dew.algebra.generate` runs it (its `__main__` handing over to the module the
declaring modules register with), that module's `DECLARING` the isolated one alone."""


def test_the_command_refuses_a_stale_module_and_generation_repairs_it(tmp_path, on_its_platform):
    """A fresh CLI process over one small declaring module of its own (`DECLARING` named alone): `--check`
    refuses its missing and then its stale generated module without writing either, and generation writes
    the module and its shared helpers, which `--check` then holds as written."""
    package = tmp_path / "isolated"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "cases.py").write_text(_ISOLATED)
    derived, shared = package / "cases_derived.py", package / "shared_derived.py"
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(tmp_path), os.environ.get("PYTHONPATH", "")])}

    def command(*arguments):
        return subprocess.run([sys.executable, "-c", _COMMAND, *arguments], check=False, capture_output=True,
                              text=True, env=env)

    refused = command("--check")
    assert refused.returncode != 0
    assert not derived.exists() and not shared.exists()
    written = command()
    assert written.returncode == 0, written.stderr
    assert "def affine(" in derived.read_text() and shared.exists()
    held = command("--check")
    assert held.returncode == 0, held.stderr
    derived.write_text(derived.read_text().replace("def affine(", "def affine_stale("))
    stale = derived.read_text()
    assert command("--check").returncode != 0 and derived.read_text() == stale
    assert command().returncode == 0 and command("--check").returncode == 0


def exponentials(x):
    """`exp(x)`, a stable form's declaration in miniature."""
    return jnp.exp(x)


def off_far_out(x):
    """`exponentials` as exact as it near zero and a thousandth off past fifty: a candidate one family of
    draws tells from it and the other does not."""
    return jnp.exp(x) * jnp.where(jnp.abs(x) > 50.0, np.float32(1.001), np.float32(1.0))


def test_a_candidate_is_admitted_only_where_every_family_admits_it():
    """`off_far_out` against `exponentials` (`generate.admits`): admitted on draws near zero alone, where it
    is exact, and refused once a family of draws past fifty is judged beside them, each family apart; so a
    form generation admits holds on every family it states, not on its declaration's own draw alone."""
    operands = (jax.ShapeDtypeStruct((64,), jnp.float32),)

    def near_zero(seed, operands):
        return (np.random.default_rng(seed).uniform(-4.0, 4.0, operands[0].shape).astype(np.float32),)

    def far_out(seed, operands):
        return (np.random.default_rng(seed).uniform(55.0, 80.0, operands[0].shape).astype(np.float32),)

    alone = generate.Cases((operands,), near_zero, seeds=8)
    with_family = generate.Cases((operands,), near_zero, seeds=8, families={"wide ranges": far_out})
    assert generate.admits(exponentials, operands, alone, "near zero")(off_far_out, exponentials)
    assert not generate.admits(exponentials, operands, with_family, "with far out")(off_far_out, exponentials)


@pytest.mark.parametrize(("name", "policy"), FORMS, ids=[f"{name}-{policy}" for name, policy in FORMS])
def test_each_generated_form_is_on_par_with_its_declaration(name, policy):
    """Each generated form at each of its declaration's cases is on par with the declaration as written
    against its float64 truth (check 1), on the declaration's own draws and each adversarial family it states
    (`Cases.judged`), each judged apart, as its admission judged it."""
    form = generate.DECLARATIONS[name]
    if isinstance(form, generate.TangentForm):
        _assert_tangent_on_par(name.rsplit(".", 1)[1], form, policy)
        return
    assert isinstance(form, generate.StableForm | generate.ComponentForm)
    truth = form.truth if isinstance(form, generate.ComponentForm) else form.function
    for operands in form.cases.operands:
        for family, drawn in form.cases.judged():
            assert_as_exact(jax.jit(functools.partial(_derived(name), policy=policy)), jax.jit(form.function),
                            lambda seed, operands=operands, drawn=drawn: drawn(seed, operands),
                            f"{name} ({policy}), {family}", seeds=form.cases.seeds, truth_fn=truth)


def _assert_tangent_on_par(name: str, form: generate.TangentForm, policy: str) -> None:
    """A derived tangent's generated form, run through its binder (`tangents.tangent`) at its declaration's
    extents with its rows doubled, beside its transpose, on par with JAX's derivative of its meaning against
    the float64 truth (check 1), on the declaration's draws and each of its families, as its admission
    judged it."""
    for case in form.cases.operands:
        _assert_tangent_case_on_par(name, form, policy, tuple(
            jax.ShapeDtypeStruct((2 * primal.shape[0], *primal.shape[1:]), primal.dtype) for primal in case))


def _assert_tangent_case_on_par(name: str, form: generate.TangentForm, policy: str, primals: tuple) -> None:
    count = len(primals)
    values = tuple(jax.ShapeDtypeStruct(leaf.shape, leaf.dtype)
                   for leaf in jax.tree.leaves(jax.eval_shape(form.meaning, *primals)))
    operands = (*primals, *primals, *values)
    written = tangents.derived_function(form.meaning, primals)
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
            assert_as_exact(jax.jit(tangents.with_transpose(emitted, count, len(values))),
                            jax.jit(tangents.with_transpose(written, count, len(values))),
                            lambda seed, draw=draw: draw(seed, pulled), f"{name} ({policy}), {family}",
                            seeds=form.cases.seeds, truth_fn=truth)


@pytest.mark.parametrize("name", ["query_weights", "key_weights", "query_dropped_cotangents",
                                  "key_dropped_cotangents", "selective_decay", "key_memory_decay",
                                  "softcap_tile", "sink_state", "sliding_visibility", "selective_adjoint",
                                  "kda_strict_band", "gdn_value_pullback", "ssd_chunk_forward",
                                  "ssd_chunk_pullback",
                                  "gemm_partial_scale", "fp8_epilogue", "mxfp8_scale", "mxfp8_epilogue",
                                  "nvfp4_scale", "nvfp4_payload", "rounded", "rounded_tangent",
                                  "rounded_fp16", "rounded_fp16_tangent", "query_walk_factors",
                                  "key_walk_factors", "walk_output", "quantized_ste", "quantized_ste_tangent",
                                  "encode_e4m3", "encode_e5m2", "encode_e2m1", "e8m0_decode",
                                  "decode_e4m3", "decode_e5m2", "selective_read", "e8m0_exponents",
                                  "mxfp8_block_decode", "mxfp8_block_decode_bf16", "selective_token",
                                  "selective_dx_scale", "selective_state_tangent", "nvfp4_block_decode",
                                  "skipped_back", "selective_lifted_adjoint",
                                  f"{guidance_cases.__name__}.guided",
                                  f"{guidance_cases.__name__}.guided_tangent"])
@pytest.mark.parametrize("arm", ["written", "generated"])
def test_new_template_components_certify_every_primitive_on_the_cpu(name, arm, on_its_platform):
    from certified import assert_certified

    qualified = name if "." in name else next(
        f"{module.__name__}.{name}" for module in (attention_cases, format_cases, recurrence_cases)
        if f"{module.__name__}.{name}" in generate.DECLARATIONS)
    declaration = generate.DECLARATIONS[qualified]
    assert isinstance(declaration, generate.StableForm | generate.ComponentForm)
    for policy in declaration.cases.policies:
        function = (declaration.function if arm == "written" else
                    functools.partial(_derived(qualified), policy=policy))
        for index, operands in enumerate(declaration.cases.operands):
            assert_certified(function, functools.partial(declaration.cases.draw, operands=operands),
                             f"{name} ({arm}, {policy}, {index})", seeds=declaration.cases.seeds)


def test_shared_component_preserves_layouts_constants_and_live_results():
    from dew.algebra import _component_sharing, terms

    def tile(value, row, *, axis, keep_product, bias):
        extended = jax.lax.broadcast_in_dim(row + bias, value.shape, (axis,))
        product = value * extended
        base = jnp.abs(product + value)
        root = jnp.sqrt(base)
        shifted = root + extended
        result = jax.lax.logistic(shifted)
        return (result, product) if keep_product else (result,)

    layouts = {"row_first": ((7, 13), 0, False, -0.5), "key_first": ((13, 7), 1, True, 0.5)}
    arguments, separate = {}, {}
    for name, (shape, axis, keep_product, shift) in layouts.items():
        arguments[name] = (jax.ShapeDtypeStruct(shape, jnp.bfloat16),
                           jax.ShapeDtypeStruct((shape[axis],), jnp.bfloat16))
        bias = (np.arange(shape[axis]) * 0.25 + shift).astype(jnp.bfloat16)
        fn = functools.partial(tile, axis=axis, keep_product=keep_product, bias=bias)
        separate[name] = printed.formed(jax.make_jaxpr(fn)(*arguments[name]), borrow_shapes=True)[0]
    # An existing emitted body and a public wrapper can both occupy the helper's preferred name.
    occupied = "shared_component_0"
    arguments[occupied] = (jax.ShapeDtypeStruct((7,), jnp.bfloat16),)
    separate[occupied] = printed.formed(jax.make_jaxpr(lambda x: (x * x,))(*arguments[occupied]),
                                        borrow_shapes=True)[0]
    reserved = "shared_component_1"
    shared = _component_sharing.shared(separate, reserved=(reserved,))
    assert len(shared) == len(separate) + 1 and reserved not in shared
    for name, operands in arguments.items():
        before = printed.loaded(separate[name].render(name), name)
        after = printed.loaded("\n\n".join(body.render(key) for key, body in shared.items()), name)
        original = jax.make_jaxpr(before)(*operands)
        composed = jax.make_jaxpr(after)(*operands)
        values = tuple(np.full(operand.shape, 0.75, operand.dtype) for operand in operands)
        for actual, expected in zip(jax.jit(after)(*values), jax.jit(before)(*values), strict=True):
            np.testing.assert_array_equal(actual, expected)
        assert terms.jaxpr_digest(original, in_process=True) == terms.jaxpr_digest(composed, in_process=True)


def test_shared_components_hold_only_what_their_copies_hold_alike():
    """Two bodies whose runs agree in every statement but their first (a product, a difference by the same
    constant): factored together (`_component_sharing.shared`), each computes what it did, its jaxpr's digest
    and its values the written body's, so no helper takes one body's first statement for the other's."""
    from dew.algebra import _component_sharing, terms

    def written(first):
        def run(x):
            a = first(x)
            b = jnp.sqrt(jnp.abs(a + x))
            c = jnp.exp(-(b * x)) + a
            return (jax.lax.logistic(c * b),)
        return run

    shape = jax.ShapeDtypeStruct((8,), jnp.float32)
    programs = {"product": written(lambda x: x * 3.0), "difference": written(lambda x: x - 3.0)}
    sources = {name: printed.formed(jax.make_jaxpr(run)(shape), borrow_shapes=True)[0]
               for name, run in programs.items()}
    factored = _component_sharing.shared(sources)
    value = np.linspace(-2.0, 2.0, shape.size, dtype=np.float32)
    for name, run in programs.items():
        loaded = printed.loaded("\n\n".join(body.render(key) for key, body in factored.items()), name)
        rebuilt = jax.make_jaxpr(loaded)(shape)
        assert terms.jaxpr_digest(rebuilt, in_process=True) == terms.jaxpr_digest(
            jax.make_jaxpr(run)(shape), in_process=True)
        np.testing.assert_array_equal(jax.jit(loaded)(value)[0], jax.jit(run)(value)[0])


def test_a_span_kept_from_an_earlier_search_is_shared_at_a_shorter_width():
    """Each body still computes its own result through shorter shared prefixes nested in longer ones."""
    from dew.algebra import _component_sharing, terms

    def prefix(x):
        a = x * x
        return jnp.exp(-jnp.sqrt(jnp.abs(a + x)))

    def eight(x):
        return (jnp.cos(jnp.sin(prefix(x))),)

    def twenty(x):
        f = jax.lax.integer_pow(prefix(x), 3)
        g = jnp.tanh(f) * f + x
        h = jnp.exp(-jnp.cos(jnp.sin(jnp.sqrt(jnp.abs(jnp.sin(g))))))
        return (jnp.tanh(h) * h + g,)

    shape = jax.ShapeDtypeStruct((8,), jnp.float32)
    programs = {"eight_a": eight, "eight_b": eight, "twenty_a": twenty, "twenty_b": twenty}
    sources = {name: printed.formed(jax.make_jaxpr(run)(shape), borrow_shapes=True)[0]
               for name, run in programs.items()}
    factored = _component_sharing.shared(sources)

    def emitted_bindings(bodies):
        return sum(isinstance(statement, printed.Binding) for body in bodies.values()
                   for statement in body.statements)

    separate = (
        _component_sharing.shared({name: body for name, body in sources.items() if name.startswith(kind)})
        for kind in ("eight", "twenty")
    )
    assert emitted_bindings(factored) < sum(map(emitted_bindings, separate))
    rendered = "\n\n".join(body.render(key) for key, body in factored.items())
    value = np.linspace(-2.0, 2.0, shape.size, dtype=np.float32)
    for name, run in programs.items():
        loaded = printed.loaded(rendered, name)
        assert terms.jaxpr_digest(jax.make_jaxpr(loaded)(shape), in_process=True) == terms.jaxpr_digest(
            jax.make_jaxpr(run)(shape), in_process=True)
        np.testing.assert_array_equal(jax.jit(loaded)(value)[0], jax.jit(run)(value)[0])


def test_shared_component_preserves_two_ordered_spans_in_one_body():
    from dew.algebra import _component_sharing, terms

    def phase(value, shift):
        amount = jax.lax.min(value, np.uint32(3))
        payload = jax.lax.add(value, np.uint32(5))
        shifted = shift(payload, amount)
        allowed = jax.lax.lt(value, np.uint32(8))
        retained = jax.lax.select(allowed, shifted, jax.lax.full_like(value, 0))
        return jax.lax.bitwise_xor(retained, value)

    def twice(value):
        first = phase(value, jax.lax.shift_left)
        return first, phase(first, jax.lax.shift_right_logical)

    shape = jax.ShapeDtypeStruct((8,), jnp.uint32)
    written = jax.make_jaxpr(twice)(shape)
    source, _ = printed.formed(written, borrow_shapes=True)
    factored = _component_sharing.shared({"twice": source})
    loaded = printed.loaded("\n\n".join(body.render(key) for key, body in factored.items()), "twice")
    rebuilt = jax.make_jaxpr(loaded)(shape)
    assert terms.jaxpr_digest(rebuilt, in_process=True) == terms.jaxpr_digest(written, in_process=True)
    value = np.arange(shape.size, dtype=np.uint32)
    for actual, expected in zip(jax.jit(loaded)(value), jax.jit(twice)(value), strict=True):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("kind", ["placed", "duplicate"])
def test_component_dispatch_refuses_cases_its_flat_key_cannot_distinguish(kind):
    form = dict(format_cases.ROUNDED.cases)[jnp.bfloat16,].forward
    (example,) = form.cases.operands[0]
    if kind == "placed":
        mesh = jax.make_mesh((1,), ("data",), devices=jax.devices()[:1])
        sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("data"))
        operands = ((jax.ShapeDtypeStruct(example.shape, example.dtype, sharding=sharding),),)
    else:
        operands = ((example,), (example,))
    cases = generate.Cases(operands, form.cases.draw, seeds=form.cases.seeds)
    form = generate.ComponentForm(form.function, form.truth, cases)
    with pytest.raises(ValueError):
        generate._chosen("bad.components", form)


def test_a_component_preserves_one_result_convention_across_cases():
    def changed(x):
        return x if x.shape == (1,) else (x, x + 1)

    def draw(seed, operands):
        return (np.full(operands[0].shape, seed, np.float32),)

    shapes = tuple((jax.ShapeDtypeStruct((n,), jnp.float32),) for n in (1, 2))
    cases = generate.Cases(shapes, draw, seeds=2)
    with pytest.raises(ValueError):
        generate._chosen("bad.component", generate.ComponentForm(changed, changed, cases))


def test_generated_query_cotangents_default_to_the_accurate_small_weight_order():
    from dew.algebra.attention_cases_derived import queries_cotangent

    cases = attention_cases.QUERIES_COTANGENT.cases
    inputs = cases.draw(1, cases.operands[0])
    _, weights, cotangents = jax.jit(queries_cotangent)(*inputs)
    assert weights[0, 1] == 0
    # The shared Check 1 draw also checks this value against independent float64 arithmetic.
    assert cotangents[0, 1] > jnp.finfo(cotangents.dtype).tiny


def test_generated_online_tiles_and_split_merge_compute_the_same_full_row():
    from dew.algebra.attention_cases_derived import online_softmax_step, split_kv_merge

    def empty(logits, values):
        rows = logits.shape[0]
        return (jnp.zeros((rows, values.shape[1]), logits.dtype),
                jnp.full((rows,), jnp.finfo(jnp.float32).min, logits.dtype), jnp.zeros((rows,), logits.dtype))

    def generated(left, left_values, right, right_values):
        start = empty(left, left_values)
        first = online_softmax_step(*start, left, left_values)
        second = online_softmax_step(*start, right, right_values)
        return split_kv_merge(*first, *second)

    def split(left, left_values, right, right_values):
        start = empty(left, left_values)
        first = attention_cases._online_truth(*start, left, left_values)
        second = attention_cases._online_truth(*start, right, right_values)
        return attention_cases._split_kv_truth(*first, *second)

    def whole(left, left_values, right, right_values):
        logits = jnp.concatenate((left, right), axis=1)
        values = jnp.concatenate((left_values, right_values), axis=0)
        return attention_cases._online_truth(*empty(logits, values), logits, values)

    def draw(seed):
        rng = np.random.default_rng(seed)
        left, right = rng.normal(size=(2, 32, 64)).astype(np.float32)
        left[0], right[0], right[1] = -np.inf, -np.inf, -np.inf
        right[2] += 12
        first, second = rng.normal(size=(2, 64, 64)).astype(np.float32)
        return left, first, right, second

    with jax.default_matmul_precision("highest"):
        assert_as_exact(jax.jit(generated), jax.jit(split), draw, "generated split-KV tile composition",
                        seeds=8, truth_fn=whole)


def _generated_inverse(system):
    from dew.algebra.recurrence_cases_derived import chunk_solve_level

    size = system.shape[0]
    place = jnp.arange(size)
    identity = jnp.eye(size, dtype=system.dtype)
    paired = (place[:, None] % 2 == 1) & (place[None, :] == place[:, None] - 1)
    inverse = identity - jnp.where(paired, system, 0)
    for level in range(1, size.bit_length() - 1):
        inverse = chunk_solve_level(system, inverse, jnp.asarray(level, jnp.int32))
    return inverse - identity


@pytest.mark.parametrize(("size", "columns"), [(16, 32), (32, 32), (64, 64)])
def test_the_generated_chunk_solve_and_application_satisfy_the_same_triangular_system(size, columns):
    from dew.algebra.recurrence_cases_derived import chunk_weighted
    from dew.nn.kernels import recurrence_algebra

    def generated(system, values, strengths):
        return chunk_weighted(_generated_inverse(system), values, strengths)

    def written(system, values, strengths):
        lower = recurrence_algebra.solved(system, recurrence_cases._carry_product)
        return recurrence_cases.CHUNK_WEIGHTED.function(lower, values, strengths)

    def truth(system, values, strengths):
        rhs = values * strengths[:, None]
        return jax.lax.linalg.triangular_solve(system, rhs, left_side=True, lower=True, unit_diagonal=True)

    def draw(seed):
        system = recurrence_cases._chunk_system(seed, size)
        rng = np.random.default_rng(seed)
        rhs = rng.uniform(-0.25, 0.25, (size, columns)).astype(np.float32)
        strength = rng.uniform(0.125, 0.5, size).astype(np.float32)
        strength[1] = 0
        return system, rhs, strength

    assert_as_exact(generated, written, draw, "generated recurrence solve and value application",
                    seeds=8, truth_fn=truth)


@pytest.mark.parametrize("size", [16, 32, 64])
def test_generated_inverse_adjoint_transposes_the_same_triangular_system(size):
    from dew.algebra.recurrence_cases_derived import chunk_inverse_pullback
    from dew.nn.kernels import recurrence_algebra

    def generated(system, cotangent):
        return chunk_inverse_pullback(_generated_inverse(system), cotangent)

    def written(system, cotangent):
        lower = recurrence_algebra.solved(system, recurrence_cases._carry_product)
        return recurrence_cases.CHUNK_INVERSE_PULLBACK.function(lower, cotangent)

    def truth(system, cotangent):
        identity = jnp.eye(size, dtype=system.dtype)

        def solve(a):
            return jax.lax.linalg.triangular_solve(
                a, identity, left_side=True, lower=True, unit_diagonal=True)

        _, pull = jax.vjp(solve, system)
        return pull(jnp.tril(cotangent, -1))[0]

    def draw(seed):
        rng = np.random.default_rng(seed)
        # Same-shape adversarial draws can also use the system as the cotangent. Keep the closed
        # solve and its transpose representable together; the component gate covers the isolated edge.
        system = np.tril(rng.uniform(-0.125 / size, 0.125 / size, (size, size)).astype(np.float32), -1)
        cotangent = rng.normal(size=system.shape).astype(np.float32)
        return system, cotangent

    assert_as_exact(generated, written, draw, "generated inverse VJP of a triangular solve",
                    seeds=8, truth_fn=truth)


def test_generated_value_gradient_accumulates_two_query_tiles():
    from dew.algebra.attention_cases_derived import values_gradient

    def generated(scores, cotangent, peak, total):
        return (values_gradient(scores[:32], cotangent[:32], peak[:32], total[:32])
                + values_gradient(scores[32:], cotangent[32:], peak[32:], total[32:]))

    def written(scores, cotangent, peak, total):
        return attention_cases.VALUES_GRADIENT.function(scores, cotangent, peak, total)

    def truth(scores, cotangent, peak, total):
        keep = jnp.isfinite(peak)
        weights = jnp.exp(jnp.where(keep[:, None], scores - peak[:, None], -jnp.inf))
        return weights.T @ (cotangent / jnp.where(total > 0, total, 1)[:, None])

    def draw(seed):
        case = attention_cases.VALUES_GRADIENT.cases
        left = case.draw(seed, case.operands[0])
        right = case.draw(seed + 19, case.operands[0])
        return tuple(np.concatenate((x, y)) for x, y in zip(left, right, strict=True))

    assert_as_exact(generated, written, draw, "generated dV across query tiles", seeds=8, truth_fn=truth)


def test_an_unhashable_static_surrogate_case_uses_the_written_primal_and_jvp():
    from dew.algebra import format_cases_derived as emitted
    from dew.nn import precision

    def dtype_of(spec):
        return spec["dtype"] if isinstance(spec, dict) else spec

    def forward(value, spec):
        return precision._rounded(value, dtype_of(spec))

    def tangent(spec, primals, directions, value):
        return precision._rounded_tangent(dtype_of(spec), primals, directions, value)

    paired = dataclasses.replace(format_cases.ROUNDED, forward=forward, tangent=tangent)
    composed = paired.assembled(emitted)
    options = {"dtype": jnp.bfloat16}
    x = jnp.full((16, 32), 1.003, jnp.float32)
    dx = jnp.full_like(x, 1.007)

    def fallback(value):
        return composed(value, options)

    primal = jax.jit(fallback)(x)
    value, direction = jax.jit(lambda x, dx: jax.jvp(fallback, (x,), (dx,)))(x, dx)
    expected = precision.rounded_operand(x, jnp.bfloat16)
    np.testing.assert_array_equal(primal, expected)
    np.testing.assert_array_equal(value, expected)
    np.testing.assert_array_equal(direction, dx)


def test_a_partial_symbolic_zero_uses_its_generated_tangent_and_the_original_value():
    from jax.custom_derivatives import SymbolicZero

    def value(operands):
        x, y = operands["x"], operands["y"]
        return {"difference": x - y, "sum": x + y} if x.shape == (8,) else (x - y, x + y)

    def tangent(primals, directions, written):
        (operands,), (directions_by_name,) = primals, directions
        dx, dy = (jnp.zeros_like(operands[name]) if isinstance(d, SymbolicZero) else d
                  for name, d in directions_by_name.items())
        if isinstance(written, tuple):
            difference, total = written
            return difference * (dx - dy), total * (dx + dy)
        return {"difference": written["difference"] * (dx - dy), "sum": written["sum"] * (dx + dy)}

    def flat_value(x, y):
        return x - y, x + y

    def active_tangent(x, y, dx, difference, total):
        return difference * dx, total * dx

    def draw(seed, operands):
        return tuple(np.random.default_rng(seed + i).standard_normal(part.shape).astype(np.float32)
                     for i, part in enumerate(operands))

    tile = jax.ShapeDtypeStruct((8,), jnp.float32)
    forward = generate.ComponentForm(flat_value, flat_value, generate.Cases(((tile, tile),), draw, 8))
    small = jax.ShapeDtypeStruct((4,), jnp.float32)
    active = generate.ComponentForm(active_tangent, active_tangent,
                                    generate.Cases(((tile,) * 5, (small,) * 5), draw, 8))
    case = generate.SurrogateCase("partial", forward, {(1,): active},
                                  input_tree=(jax.tree.structure(({"x": tile, "y": tile},)),),
                                  output_tree=(jax.tree.structure({"difference": tile, "sum": tile}),))
    declared = generate.SurrogateBodies(value, tangent, (), symbolic_zeros=True, cases=(((), case),))
    called = set()
    tables = {}
    # Every declared case in the module double, the tangent's small one too: its fallback below is the
    # forward's output tree's, never a missing row's.
    for name, component in ((case.name, forward), (case.tangent_name((1,)), active)):
        rows = {}
        for operands in component.cases.operands:
            _, body, _ = generate._component(component, operands, "default", "sm90", name)
            loaded = printed.loaded(body.render("form"), "form")

            def form(*values, name=name, loaded=loaded):
                called.add(name)
                return loaded(*values)
            rows |= {(policy, target, _generated.case_of(operands)): form
                     for policy in component.cases.policies for target in component.cases.targets}
        tables[_generated.table_name(name)] = _generated.Forms(single=False, cases=rows)

    composed = declared.assembled(types.SimpleNamespace(**tables))
    x = np.arange(8, dtype=np.float32)
    y = np.full_like(x, 3.5)
    dx = np.full_like(x, 2.25)

    def moved(x, y, dx):
        return jax.jvp(lambda z: composed({"x": z, "y": y}), (x,), (dx,))

    primal, direction = jax.jit(moved)(x, y, dx)
    np.testing.assert_array_equal(primal["difference"], x - y)
    np.testing.assert_array_equal(primal["sum"], x + y)
    np.testing.assert_array_equal(direction["difference"], (x - y) * dx)
    np.testing.assert_array_equal(direction["sum"], (x + y) * dx)
    assert called == {case.name, case.tangent_name((1,))}

    # The tangent key is valid at this size, but the forward fallback returns a different PyTree.
    called.clear()
    pair, direction = jax.jit(moved)(x[:4], y[:4], dx[:4])
    np.testing.assert_array_equal(pair[0], x[:4] - y[:4])
    np.testing.assert_array_equal(pair[1], x[:4] + y[:4])
    np.testing.assert_array_equal(direction[0], (x[:4] - y[:4]) * dx[:4])
    np.testing.assert_array_equal(direction[1], (x[:4] + y[:4]) * dx[:4])
    assert not called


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


@pytest.mark.parametrize("name", list(PROGRAMS))
def test_a_printed_program_computes_what_its_jaxpr_does_bit_for_bit(name):
    """A program printed as plain JAX (`printed.source`, each equation its primitive bound at its own
    parameters, a call's body inlined, a constant by its bytes) and loaded computes each output bit for bit
    as its jaxpr does."""
    rng = np.random.default_rng(0)
    operands = tuple(jnp.asarray(rng.standard_normal((4, 4)), jnp.float32) for _ in range(2))
    closed = jax.make_jaxpr(PROGRAMS[name])(*operands)
    text, compensated = printed.source(closed, "program")
    assert not compensated
    got = printed.loaded(text, "program")(*operands)
    expected = jax.core.eval_jaxpr(closed.jaxpr, closed.consts, *operands)
    assert len(got) == len(expected)
    for ours, theirs in zip(got, expected, strict=True):
        ours, theirs = np.asarray(ours), np.asarray(theirs)
        assert (ours.dtype, ours.shape) == (theirs.dtype, theirs.shape)
        assert ours.tobytes() == theirs.tobytes()


def test_a_compensated_print_keeps_what_its_sums_round_away():
    """A sum's terms that its float rounds away kept by its compensated print (`printed.source`'s
    `compensated`, the error-free derivation): `(a + b) - a` of `a = 1e8`, `b = 0.75` is `b` where its plain
    print gives zero, and a sum's reduction of `[1e8, 1, -1e8]` is one where its plain reduction's need not
    be."""
    def kept(a, b, row):
        return (a + b) - a, jnp.sum(row)

    a, b = jnp.float32(1e8), jnp.float32(0.75)
    row = jnp.asarray([1e8, 1.0, -1e8], jnp.float32)
    closed = jax.make_jaxpr(kept)(a, b, row)
    text, compensated = printed.source(closed, "kept", compensated=True)
    assert compensated
    difference, total = printed.loaded(text, "kept")(a, b, row)
    assert float(jax.jit(lambda a, b: (a + b) - a)(a, b)) == 0.0
    assert (float(difference), float(total)) == (0.75, 1.0)


def test_a_nested_program_called_twice_is_printed_with_each_calls_own_operands():
    """One nested program called on two operands (its one trace read by both calls), printed plain and
    compensated: each call adds one to its own operand, the second's never the first's (a name, a double
    word or a read of the first call's left bound to the second's)."""
    inner = jax.jit(lambda x: x + 1.0)

    def twice(a, b, c):
        return inner(a + b), inner(c)

    operands = (jnp.float32(2.0), jnp.float32(3.0), jnp.float32(7.0))
    closed = jax.make_jaxpr(twice)(*operands)
    for compensated in (False, True):
        text, _ = printed.source(closed, "twice", compensated=compensated)
        assert [float(value) for value in printed.loaded(text, "twice")(*operands)] == [6.0, 8.0]


def test_an_output_whose_weak_type_a_plain_call_cannot_keep_is_refused():
    """A program returning a Python float, a literal it holds weak: its printed literal is a typed array,
    strong, so the printed program's output is not the program's and it is refused, never printed with
    another type."""
    closed = jax.make_jaxpr(lambda x: (x, 1.0))(jnp.ones((4,), jnp.float32))
    with pytest.raises(printed.Unprintable):
        printed.source(closed, "weak")


def test_an_equation_no_plain_call_writes_is_refused():
    """A custom derivative's call (a ReLU's) is no value's equation a plain call writes as the jaxpr holds
    it, so its program is refused, never printed without its rule."""
    closed = jax.make_jaxpr(jax.nn.relu)(jnp.ones((4,), jnp.float32))
    with pytest.raises(printed.Unprintable):
        printed.source(closed, "relu")


def test_the_folded_probabilities_are_generated_without_the_saved_logarithm_under_the_accurate_policy():
    """§1.5's log-sum-exp case: under the accurate policy the generated probabilities never round the
    total's logarithm into a logit-sized value (no logarithm in its program), where the form as written
    takes one."""
    (operands,) = generate.DECLARATIONS[f"{acceptance.__name__}.lse_folded_probabilities"].cases.operands
    accurate = jax.make_jaxpr(functools.partial(_derived(f"{acceptance.__name__}.lse_folded_probabilities"),
                                                policy="accurate"))(*operands)
    written = jax.make_jaxpr(acceptance.lse_folded_probabilities)(*operands)
    assert [equation.primitive for equation in written.jaxpr.eqns].count(jax.lax.log_p) == 1
    assert jax.lax.log_p not in [equation.primitive for equation in accurate.jaxpr.eqns]


def test_dvs_normalization_is_proposed_on_either_side_of_its_contraction():
    """§1.5's dV case: the chooser proposes the normalization by each query's total before the contraction,
    as written, and moved onto the cotangent (the stable set's scale along a contraction), so the choice
    between them is the error's; the written form divides the probabilities alone."""
    (operands,) = generate.DECLARATIONS[f"{acceptance.__name__}.normalized_values_product"].cases.operands
    cotangent = operands[2].shape
    choice = error.choose(acceptance.normalized_values_product, operands, accurate=False,
                          saturation=algebra.SATURATION, admits=lambda candidate, reference: True)

    def divides_the_cotangent(candidate: error.Candidate) -> bool:
        closed = jax.make_jaxpr(candidate.form or candidate.function)(*operands)
        return any(equation.primitive is jax.lax.div_p and equation.outvars[0].aval.shape == cotangent
                   for equation in closed.jaxpr.eqns)

    found = [divides_the_cotangent(candidate) for candidate in choice.candidates]
    assert not found[[candidate.name for candidate in choice.candidates].index("as written")]
    assert any(found)


def test_the_chooser_measures_each_pair_of_distinct_programs_once():
    """§1.5: the log-sum-exp fold's second extraction prints as its form as written does. Under the accurate
    policy, whose gate is pairwise, no program is compared with itself and no pair is measured twice."""
    (operands,) = generate.DECLARATIONS[f"{acceptance.__name__}.lse_folded_probabilities"].cases.operands
    measured = []

    def admits(candidate, reference):
        measured.append((candidate, reference))
        return True

    choice = error.choose(acceptance.lse_folded_probabilities, operands, accurate=True,
                          saturation=algebra.SATURATION, admits=admits)

    def program(function) -> str:
        """The program `function` traces to, by the algebra's structural digest (`terms.jaxpr_digest`)."""
        return terms.jaxpr_digest(jax.make_jaxpr(function)(*operands), in_process=False)[0]

    pairs = [(program(candidate), program(reference)) for candidate, reference in measured]
    assert pairs and all(candidate != reference for candidate, reference in pairs)
    assert len(set(pairs)) == len(pairs)
    proposed = [program(candidate.function) for candidate in choice.candidates]
    assert len(set(proposed)) == len(proposed)


def test_a_stable_forms_cases_are_generated_under_their_policys_numerics():
    """A stable form's declaration is traced and chosen under each policy's numerics
    (`generation.run_precision`), as a component's is: one computing by `generation.numerics()` generates each
    policy's own program, its generated entrypoint (`_written`, loaded) three times its operand for "accurate"
    and twice for "default", where both were generated under the process's own numerics (row 14104)."""
    def scaled(x):
        return x * (3.0 if generation.numerics().forms == "accurate" else 2.0)

    cases = generate.Cases(((jax.ShapeDtypeStruct((8,), jnp.float32),),), generate.normal_operands, seeds=2)
    found = generate._chosen("modal.scaled", generate.StableForm(scaled, cases))
    emitted, factored = generate._emitted({"modal": found})
    _, admitted = generate._written("modal", found, ["modal.scaled"], emitted["modal"], factored)
    entry = printed.loaded_module(admitted, "modal")["scaled"]
    assert callable(entry)
    x = np.arange(8, dtype=np.float32)
    np.testing.assert_array_equal(entry(x, policy="default"), x * 2)
    np.testing.assert_array_equal(entry(x, policy="accurate"), x * 3)


def test_one_name_declared_in_two_modules_generates_each_body_apart():
    """A declaration's name two declaring modules both use (a `step` in each) names each one's body apart,
    where the sharing pass reads every module's in one namespace, and no body by a name another declaration
    holds (a second `_step_1`): each module's generated entrypoints run their own forms (`_written`), the
    two read under one name no longer refused (the 2026-11-27 audit's K03, and its fix's head review)."""
    declared = {"first": {"step": lambda x: x * 2.0 + 1.0},
                "second": {"step": lambda x: x * 3.0 - 1.0, "_step_1": lambda x: x * 5.0}}
    found = {module: [one for name, function in functions.items()
                      for one in generate._chosen(f"{module}.{name}", generate.ComponentForm(
                          function, function, generate.float32_cases(((8,),))))]
             for module, functions in declared.items()}
    emitted, factored = generate._emitted(found)
    assert not factored and not any(made.bound for made in emitted.values())
    x = np.arange(8, dtype=np.float32)
    for module, functions in declared.items():
        _, admitted = generate._written(module, found[module], [f"{module}.{name}" for name in functions],
                                        emitted[module], factored)
        loaded = printed.loaded_module(admitted, module)
        for name, function in functions.items():
            entry = loaded[name]
            assert callable(entry)
            np.testing.assert_array_equal(entry(x), function(x))


def test_a_name_declared_twice_is_refused_and_keeps_its_first_form():
    """Two forms of one declared name are refused, the first kept (`generate.declare`): a second surrogate
    case of one body name over the first ran the second's form for both. Declared under a module no
    generation writes (`DECLARING` names none of it), in a registry of the test's own."""
    first, second = (generate.ComponentForm(fn, fn, generate.float32_cases(((8,),)))
                     for fn in (lambda x: 2 * x, lambda x: 3 * x))
    registry = {}
    generate.declare(__name__, "gain", first, registry=registry)
    assert generate.declare(__name__, "gain", first, registry=registry) is first
    with pytest.raises(ValueError):
        generate.declare(__name__, "gain", second, registry=registry)
    assert registry == {f"{__name__}.gain": first}


def test_a_surrogate_whose_tangent_name_is_taken_registers_nothing():
    """A surrogate's bodies are registered together or not at all (`SurrogateBodies.declared`): where its
    tangent's name is another form's, its forward is not left registered alone."""
    operand = jax.ShapeDtypeStruct((8,), jnp.float32)
    form = generate.ComponentForm(lambda x: x, lambda x: x,
                                  generate.Cases(((operand,),), lambda seed, operands: operands, 1))
    tangent = generate.ComponentForm(lambda x, dx, value: dx, lambda x, dx, value: dx,
                                     generate.Cases(((operand,) * 3,), lambda seed, operands: operands, 1))
    registry = {}
    generate.declare(__name__, "lone_tangent", generate.ComponentForm(lambda x: 2 * x, lambda x: 2 * x,
                                                                      form.cases), registry=registry)
    case = generate.SurrogateCase("lone", form, {(): tangent}, output_tree=(jax.tree.structure(0),))
    before = dict(registry)
    with pytest.raises(ValueError):
        generate.SurrogateBodies(lambda x: x, lambda *values: values[1][0], (), symbolic_zeros=False,
                                 cases=(((), case),)).declared(__name__, registry=registry)
    assert before == registry
