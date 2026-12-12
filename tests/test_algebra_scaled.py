"""The convex mean's second derivatives and float64 cancellation, jitted and op by op (§6.12)."""

import re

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
    """Run `fn` as the tier runs the law (`WAYS`), op by op, eagerly and jitted ahead,
    each run before any is judged."""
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
"""The ways a float64 law runs, a TPU's apart: it keeps float64 as float32 pairs (rows 10664, 10759)."""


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
    "a subnormal gap": ([[0.0], [2.0 ** -130]], [1.0, 1.0], [[0.0], [1.0]], [0.0, 0.0], [-0.25, 0.25],
                        [0.0, 0.0]),
}


@pytest.mark.parametrize("case", list(GRADIENTS))
@pytest.mark.parametrize("way", WAYS)
def test_the_derivatives_of_the_merges_gradient_are_the_laws(case, way):
    """The mixed gradient along outputs and masses is 1/4 at a zero gap, a massless
    state moved by its own total and gap, a subnormal gap finite."""
    outputs, totals, along_outputs, along_masses, mixed, hessian = (np.asarray(x, np.float32)
                                                                    for x in GRADIENTS[case])
    along_o, forward, reverse = (np.asarray(x) for x in _ways(
        _gradients_derivatives_along, "the merge's gradient's derivatives")[way](
        outputs, totals, along_outputs, along_masses))
    assert along_o.tolist() == mixed.tolist()
    assert forward.tolist() == hessian.tolist() and reverse.tolist() == hessian.tolist()


@pytest.mark.parametrize("way", FLOAT64_WAYS)
def test_a_float64_merge_keeps_what_float64_holds(way):
    """A float64 merge places its terms beneath float64's largest power: 2^900, -2^900 and 2^-900 merge to
    2^-900 / 3, bit for bit."""
    with jax.enable_x64(new_val=True):
        outputs = np.asarray([[2.0 ** 900], [-(2.0 ** 900)], [2.0 ** -900]])
        merged = _ways(_merge, "a float64 merge")[way](outputs, np.ones(3), np.zeros(3))
        assert np.asarray(merged).tolist() == [2.0 ** -900 / 3]


@pytest.mark.parametrize("staged", ["merged state", "merged output"])
def test_a_merges_program_is_one_under_either_forms_wherever_it_lowers(staged):
    """A merge's quotient (a merged state's one operation, a merged output's ratio) divides by the backend's
    own division under either forms, its exact residual carrying the rounding (`windows._quotient`): the
    program it stages and lowers is one, whichever forms trace it and whichever lower it."""
    import contextlib

    from dew.nn.kernels.generation import run_precision
    from dew.nn.numerics import Numerics

    def merge(outputs, totals, anchors):
        if staged == "merged state":
            return means.merged_state(outputs, totals, anchors, windows.Units(), 0)
        return means.merged_output(outputs, totals, anchors, windows.Units(), 0)

    shapes = (jax.ShapeDtypeStruct((3, 4), jnp.float32), jax.ShapeDtypeStruct((3,), jnp.float32),
              jax.ShapeDtypeStruct((3,), jnp.float32))

    def scope(accurate: bool):
        return run_precision(Numerics(forms="accurate")) if accurate else contextlib.nullcontext()

    def lowered(*, traced_accurate: bool, lowered_accurate: bool) -> str:
        with scope(traced_accurate):
            traced = jax.jit(merge).trace(*shapes)
        with scope(lowered_accurate):
            # Its private functions' numbers are the lowering's count, not the program's.
            return re.sub(r"(@[A-Za-z_][\w.]*?)_\d+\b", r"\1", traced.lower().as_text())

    programs = {lowered(traced_accurate=traced, lowered_accurate=lowering)
                for traced in (False, True) for lowering in (False, True)}
    assert len(programs) == 1
