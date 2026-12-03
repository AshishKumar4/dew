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
from reference_error import assert_as_exact

from dew.algebra import generate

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


"""The command as `python -m dew.algebra.generate` runs it (its `__main__` handing over to the module the
declaring modules register with), that module's `DECLARING` the isolated one alone."""


def exponentials(x):
    """`exp(x)`, a stable form's declaration in miniature."""
    return jnp.exp(x)


@pytest.mark.parametrize(("name", "policy"), FORMS, ids=[f"{name}-{policy}" for name, policy in FORMS])
def test_each_generated_form_is_on_par_with_its_declaration(name, policy):
    """Each generated form at each of its declaration's cases is on par with the declaration as written
    against its float64 truth (check 1), on the declaration's own draws and each adversarial family it states
    (`Cases.judged`), each judged apart, as its admission judged it."""
    form = generate.DECLARATIONS[name]
    truth = form.truth if isinstance(form, generate.ComponentForm) else form.function
    for operands in form.cases.operands:
        for family, drawn in form.cases.judged():
            assert_as_exact(jax.jit(functools.partial(_derived(name), policy=policy)), jax.jit(form.function),
                            lambda seed, operands=operands, drawn=drawn: drawn(seed, operands),
                            f"{name} ({policy}), {family}", seeds=form.cases.seeds, truth_fn=truth)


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


