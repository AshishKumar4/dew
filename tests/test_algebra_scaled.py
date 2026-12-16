"""The convex mean's second derivatives, jitted and op by op (§6.12)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from reference_error import ahead_arm

from dew.algebra import means, windows

NATURAL = windows.Units()
"""Natural anchors (`windows.Units`)."""


def _merge(outputs, totals, anchors):
    """The merge over natural anchors along the states' first axis."""
    return means.merged_state(outputs, totals, anchors, NATURAL, 0)[0]


def _ways(fn, label: str):
    """Run `fn` as the tier runs the merge (`WAYS`), op by op, eagerly and jitted ahead,
    each run before any is judged."""
    def eager(*args):
        with jax.disable_jit():
            return fn(*args)
    jitted = ahead_arm(jax.jit(fn), label)
    return {"jitted": jitted, "op by op": eager, "on a gpu": jitted, "on a tpu": jitted}


CPU_LANE = pytest.mark.cpu(reason="eager dispatch and the CPU lane's jit: a GPU's tier runs it on a gpu")
"""The ways the CPU lane alone takes (`WAYS`): op by op, whose eager dispatch no prepare compiles ahead, and
jitted here, which a GPU's tier takes as its own way."""

WAYS = [pytest.param("jitted", marks=CPU_LANE), pytest.param("op by op", marks=CPU_LANE),
        pytest.param("on a gpu", marks=pytest.mark.gpu(reason="the primitives on a GPU")),
        pytest.param("on a tpu", marks=pytest.mark.tpu(reason="the primitives on a TPU"))]
"""Each way a cell runs the merge: jitted and op by op on the CPU lane, jitted on a GPU and on a TPU on their
tiers, each from the programs its tier's prepare compiled ahead (`_ways`)."""


def _gradients_derivatives_along(o, w, along_outputs, along_masses):
    """The first channel's total gradient differentiated along outputs and masses, forward and
    reverse over reverse, one program for every case of its shapes."""
    def gradient(o, w):
        return jax.grad(lambda each: _merge(o, each, jnp.zeros_like(each))[0])(w)

    along_o = jax.jvp(lambda moved: gradient(moved, w), (o,), (along_outputs,))[1]
    forward = jax.jvp(lambda moved: gradient(o, moved), (w,), (along_masses,))[1]
    reverse = jax.grad(lambda moved: jnp.vdot(gradient(o, moved), along_masses))(w)
    return along_o, forward, reverse


GRADIENTS = {
    # Each: outputs, totals, an output direction, a mass direction; the jvp of the gradient as to the totals
    # along the outputs, then along the masses forward over reverse, then reverse over reverse.
    "a zero gap": ([[0.5], [0.5]], [1.0, 1.0], [[1.0], [0.0]], [1.0, 1.0], [0.25, -0.25], [0.0, 0.0]),
    "a zero mass": ([[0.5], [-0.5]], [1.0, 0.0], [[1.0], [0.0]], [1.0, 1.0], [0.0, -1.0], [1.0, 3.0]),
}


@pytest.mark.parametrize("case", list(GRADIENTS))
@pytest.mark.parametrize("way", WAYS)
def test_the_derivatives_of_the_merges_gradient_are_the_laws(case, way):
    """The mixed gradient along outputs and masses is 1/4 at a zero gap, a massless
    state moved by its own total and gap."""
    outputs, totals, along_outputs, along_masses, mixed, hessian = (np.asarray(x, np.float32)
                                                                    for x in GRADIENTS[case])
    along_o, forward, reverse = (np.asarray(x) for x in _ways(
        _gradients_derivatives_along, "the merge's gradient's derivatives")[way](
        outputs, totals, along_outputs, along_masses))
    assert along_o.tolist() == mixed.tolist()
    assert forward.tolist() == hessian.tolist() and reverse.tolist() == hessian.tolist()


def test_a_float64_operations_lowering_holds_its_callers_x64_answer():
    """A scaled operation lowered over float64 operands where its caller's x64 is off widens them within a
    block of its own (`scaled._alike`), whose x64 answers are its own: a value made reading x64
    (`_facts.x64`) around and within it holds on its caller's answer alone, taken again where x64 is off and
    never where it is on (the block's answer, recorded last, stood for its caller's)."""
    from dew import _facts
    from dew.algebra import scaled

    def computed(x):
        read.append(_facts.x64())
        return x

    with _facts.recording() as reads:
        read = [_facts.x64()]
        scaled._alike(computed)(np.zeros(3, np.float64))
    held_off = _facts.still(reads)
    with jax.enable_x64():
        held_on = _facts.still(reads)
    assert (read, held_off, held_on) == ([False, True], True, False)
