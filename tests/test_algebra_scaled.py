"""The scaled value and the convex mean over it (docs/design/algebra.md §6.12), by what each holds exactly:
the construct's arithmetic lands the float the reals' result is where its intermediates pass fp32's range; the
merge of finished states at fp32's edges (the cases of the five review rounds, the attention lane's
handoff/merge_cases.md) stays within its outputs' hull and finite where its value is, keeps what exactly
opposite terms leave, and its second derivative is the law's own, jitted and op by op. Its accuracy against
float64 is held through the gate (check 1: the finished merge's cells of tests/test_attention_algebra.py) and
every order's finiteness by its contract (tests/test_contracts_algebra.py)."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from reference_error import ahead_arm

from dew.algebra import means, windows

LARGEST = float(np.finfo(np.float32).max)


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


L = LARGEST
CASES = {
    "V1, outputs of both signs near fp32's largest, masses 1 and 1/3": ([[0.9 * L], [-0.8 * L]], [1.0, 1 / 3],
                                                                        [0.0, 0.0]),
    "V2, sixteen masses near 2^124": ([[1.0 + k / 16] for k in range(16)], [2.0 ** 124] * 16, [0.0] * 16),
    "V3, two masses near 2^127": ([[1.0], [1.2]], [1.5 * 2.0 ** 126, 1.9 * 2.0 ** 126], [0.0, 0.0]),
    "V5, masses in [2^126, 2^127]": ([[1.0], [1.0 + 2.0 ** -10]], [2.0 ** 126, 1.7 * 2.0 ** 126], [0.0, 0.0]),
    "V6, an anchor 100 below the joined one, its total 2^120": ([[1.0], [2.0]], [1.0, 2.0 ** 120],
                                                                [0.0, -100.0]),
    "V7, an empty state beside a mass of 2^127": ([[5.0], [1.0]], [0.0, 1.5 * 2.0 ** 126], [3.0, 0.0]),
    "two outputs at fp32's largest, shares 29/30 and 1/30": ([[L], [L]], [29.0, 1.0], [0.0, 0.0]),
}


MIXED = {
    # Each: outputs, totals, a mass direction, then an output direction; the mixed second derivative.
    "D13, equal outputs at unit masses, along 2^60 and 2^67": (
        [[0.0], [0.0]], [1.0, 1.0], [2.0 ** 60, 0.0], [[2.0 ** 67], [0.0]], 2.0 ** 125),
    "D13 at masses 1 and 3": (
        [[0.0], [0.0]], [1.0, 3.0], [2.0 ** 60, 0.0], [[2.0 ** 67], [0.0]], 3 * 2.0 ** 123),
    "a subnormal gap at unit masses": ([[0.0], [2.0 ** -130]], [1.0, 1.0], [1.0, 0.0], [[0.0], [1.0]], -0.25),
}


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
    (-1, and the Hessian's product 1 and 3); a subnormal gap finite (train 943's review)."""
    outputs, totals, along_outputs, along_masses, mixed, hessian = (np.asarray(x, np.float32)
                                                                    for x in GRADIENTS[case])
    along_o, forward, reverse = (np.asarray(x) for x in _ways(
        _gradients_derivatives_along, "the merge's gradient's derivatives")[way](
        outputs, totals, along_outputs, along_masses))
    assert along_o.tolist() == mixed.tolist()
    assert forward.tolist() == hessian.tolist() and reverse.tolist() == hessian.tolist()


def _batch(seed: int, count: int = 3) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`count` merges of four states of eight channels each: outputs, totals and anchors over fp32's range."""
    rng = np.random.default_rng(seed)
    outputs = (rng.standard_normal((count, 4, 8)) * 2.0 ** rng.integers(-60, 60, (count, 4, 1)))
    totals = 2.0 ** rng.integers(-100, 100, (count, 4)) * rng.uniform(1, 2, (count, 4))
    anchors = rng.uniform(-30, 0, (count, 4))
    return tuple(np.asarray(x, np.float32) for x in (outputs, totals, anchors))


@functools.cache
def _state(axis: int):
    """The merged state of states along `axis` (`means.merged_state`), one function an axis, so a program of
    it traced and compiled for one cell serves every other at its shapes (rows 9806 and on: the merged
    state's cells compiled each draw's arms again)."""
    return lambda outputs, totals, anchors: means.merged_state(outputs, totals, anchors, NATURAL, axis)


@pytest.mark.parametrize("way", FLOAT64_WAYS)
def test_a_float64_merge_keeps_what_float64_holds(way):
    """A merge of float64 states (a truth's) sums its terms placed beneath float64's largest power, not
    float32's: outputs 2^900, -2^900 and 2^-900 at unit totals and one anchor merge to 2^-900 / 3, bit for
    bit, which a sum placed by float32's range shifted beneath float64's least, to zero (the law's
    review)."""
    with jax.enable_x64(new_val=True):
        outputs = np.asarray([[2.0 ** 900], [-(2.0 ** 900)], [2.0 ** -900]])
        merged = _ways(_merge, "a float64 merge")[way](outputs, np.ones(3), np.zeros(3))
        assert np.asarray(merged).tolist() == [2.0 ** -900 / 3]


