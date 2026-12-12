"""The convex mean's second derivatives and float64 cancellation, jitted and op by op (§6.12)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from reference_error import ahead_arm

from dew.algebra import means, windows

NATURAL = windows.Units()
"""Natural anchors, compensated: the accurate form's units (`windows.Units`)."""


def _merge(outputs, totals, anchors):
    """The law over natural anchors along the states' first axis."""
    return means.merged_output(outputs, totals, anchors, NATURAL, 0)


def _ways(fn, label: str):
    """`fn` each way a cell runs the law (`WAYS`): op by op, eagerly, and jitted as an arm a GPU tier part's
    prepare compiles ahead at its host inputs and its run runs from that program (`reference_error.ahead_arm`,
    `fn` jitted outside a part), under `label`, one program a label. A cell of several arms runs each before
    it judges any: a prepare's arm gives zeros, and a check between two would fail there, the arms after it
    never compiled ahead."""
    def eager(*args):
        with jax.disable_jit():
            return fn(*args)
    jitted = ahead_arm(jax.jit(fn), label)
    return {"jitted": jitted, "op by op": eager, "on a gpu": jitted, "on a tpu": jitted}


CPU_LANE = pytest.mark.cpu(reason="eager dispatch and the CPU lane's jit: a GPU's tier runs the law on a gpu")
"""The ways the CPU lane alone takes (`WAYS`): op by op, whose eager dispatch no prepare compiles ahead, and
jitted here, which a GPU's tier takes as its own way."""

WAYS = [pytest.param("jitted", marks=CPU_LANE), pytest.param("op by op", marks=CPU_LANE),
        pytest.param("on a gpu", marks=pytest.mark.gpu(reason="the primitives on a GPU")),
        pytest.param("on a tpu", marks=pytest.mark.tpu(reason="the primitives on a TPU"))]
"""Each way a cell runs the law: jitted and op by op on the CPU lane, jitted on a GPU and on a TPU on their
tiers, each from the programs its tier's prepare compiled ahead (`_ways`)."""

FLOAT64_WAYS = [way for way in WAYS if way.values != ("on a tpu",)]
"""The ways a float64 law runs (`WAYS`), a TPU's apart: a TPU keeps float64 as pairs of float32s within
float32's range (`arm_arithmetic.float64_host`), where 2^900 is none, and a float64 truth computes on its
host's CPU, the CPU lane's way (rows 10664, 10759: the TPU tiers' float64 merge was red on v5e and v6e)."""


def _gradients_derivatives_along(o, w, along_outputs, along_masses):
    """The gradient of the first merged channel as to the totals (anchors 0), differentiated along
    `along_outputs` and along `along_masses` forward over reverse and reverse over reverse: one program for
    every case of its shapes, its directions arguments, so a jit compiles it once."""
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
    "a subnormal gap": ([[0.0], [2.0 ** -130]], [1.0, 1.0], [[0.0], [1.0]], [0.0, 0.0], [-0.25, 0.25],
                        [0.0, 0.0]),
}


@pytest.mark.parametrize("case", list(GRADIENTS))
@pytest.mark.parametrize("way", WAYS)
def test_the_derivatives_of_the_merges_gradient_are_the_laws(case, way):
    """The gradient as to the totals, differentiated along the outputs and along the masses, forward over
    reverse and reverse over reverse, the law's (`merged_p`, its derivative and its terms' primitives of
    their own, which a reverse pass keeps): at a zero gap 1/4 where a reverse pass that inlined the
    derivative's primal differentiated its frexp to 2; a state of no mass moved by its own total and gap
    (-1, and the Hessian's product 1 and 3); a subnormal gap finite."""
    outputs, totals, along_outputs, along_masses, mixed, hessian = (np.asarray(x, np.float32)
                                                                    for x in GRADIENTS[case])
    along_o, forward, reverse = (np.asarray(x) for x in _ways(
        _gradients_derivatives_along, "the merge's gradient's derivatives")[way](
        outputs, totals, along_outputs, along_masses))
    assert along_o.tolist() == mixed.tolist()
    assert forward.tolist() == hessian.tolist() and reverse.tolist() == hessian.tolist()


@pytest.mark.parametrize("way", FLOAT64_WAYS)
def test_a_float64_merge_keeps_what_float64_holds(way):
    """A merge of float64 states (a truth's) sums its terms placed beneath float64's largest power, not
    float32's: outputs 2^900, -2^900 and 2^-900 at unit totals and one anchor merge to 2^-900 / 3, bit for
    bit, which a sum placed by float32's range shifted beneath float64's least, to zero."""
    with jax.enable_x64(new_val=True):
        outputs = np.asarray([[2.0 ** 900], [-(2.0 ** 900)], [2.0 ** -900]])
        merged = _ways(_merge, "a float64 merge")[way](outputs, np.ones(3), np.zeros(3))
        assert np.asarray(merged).tolist() == [2.0 ** -900 / 3]
