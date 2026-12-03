"""The merged state (`means.merged_state`, docs/design/algebra.md §6.12), split out of
`tests/test_algebra_scaled.py` so each file stays well under the CI wall bound (row 12434): value, single-
operand forward derivatives, batched parity, landed anchor, axis invariance, and broadcast anchors."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
from reference_error import as_given, assert_as_exact, dew_path
from test_algebra_scaled import NATURAL, _batch, _ways

from dew.algebra import means
from dew.parity import FEWEST_SEEDS


@functools.cache
def _apart(axis: int):
    """The merged output and the merged total and its landed anchor of states along `axis`, apart, one
    function an axis (`_state`)."""
    return lambda outputs, totals, anchors: (means.merged_output(outputs, totals, anchors, NATURAL, axis),
                                             *means.merged_total(totals, anchors, NATURAL, axis))


def _zero_massed(operands):
    """`operands` with each merge's second state of no total."""
    outputs, totals, anchors = operands
    return outputs, totals * np.asarray([1, 0, 1, 1], np.float32), anchors


def _on_par(state, apart, way: str, draw, label: str) -> None:
    """`state` held on par with `apart` from float64 (check 1, the gate's `assert_as_exact`, `apart` one of
    Dew's own paths), each run `way` (`_ways`; op by op both as given): two programs, which XLA promises no
    common bits, held so and not bit for bit (docs/design/testing.md; the merge P0's base review 11, F10).
    Each draw's arms read alike in every draw, so a pair of one value resolves at the fewest seeds."""
    if way == "op by op":
        state, apart = (as_given(_ways(fn, f"{label}, {role}")["op by op"])
                        for fn, role in ((state, "state"), (apart, "apart")))
    assert_as_exact(state, dew_path(apart), draw, f"{label}, {way}", seeds=FEWEST_SEEDS)


def _with_directions(draw):
    """`draw`'s operands and a direction along each, drawn from its seed (the draw holds what the claim
    varies)."""
    def drawn(seed):
        operands = draw(seed)
        rng = np.random.default_rng(seed + 1)
        return (*operands, *(np.asarray(rng.standard_normal(x.shape), np.float32) for x in operands))
    return drawn


@functools.cache
def _value(form):
    """`form`'s merged output and total at a draw's operands, its directions read by none; one function a
    form, as `_state`'s are, so each cell's arms reuse another's programs."""
    return lambda outputs, totals, anchors, *_: form(outputs, totals, anchors)[:2]


@functools.cache
def _moved(form, at: tuple[int, ...]):
    """`form`'s merged output and total moved along its operands `at` by a draw's directions (a forward
    derivative), one function a form and a choice of operands (`_value`)."""
    def ran(*xs):
        operands, along = xs[:3], xs[3:]

        def partial(*ys):
            placed = list(operands)
            for index, y in zip(at, ys, strict=True):
                placed[index] = y
            return form(*placed)[:2]
        return jax.jvp(partial, *(tuple(each[index] for index in at) for each in (operands, along)))[1]
    return ran


@functools.cache
def _second(form):
    """The forward derivative along the totals of the gradient of `form`'s output sum as to its totals, one
    function a form (`_value`)."""
    def ran(outputs, totals, anchors, _, along_totals, __):
        def gradient(totals):
            return jax.grad(lambda totals: jnp.sum(form(outputs, totals, anchors)[0]))(totals)
        return jax.jvp(gradient, (totals,), (along_totals,))
    return ran


MERGED_DRAWS = {"drawn": _batch, "a zero mass": lambda seed: _zero_massed(_batch(seed))}
"""The merged state's draws: three merges of four states over fp32's range (`_batch`), and the same with a
state of no total (the attention merge's zero-mass draw: an operand held is never moved by a zero, whose term
would be a zero mass's factor past the format, row 7124)."""

"""The merged state's lighter sites, each its form and its parts' (`_state`, `_apart`): a cell a site, its
draws in it, so each compiles its own programs once; heavier derivative sites live in
`tests/test_algebra_merged_state_derivatives.py`."""


def _assert_site_on_par(sites, way: str, site: str) -> None:
    """Hold `sites[site]`'s merged-state form on par with its separate parts over `MERGED_DRAWS`."""
    state, apart = sites[site]()
    for name, draw in MERGED_DRAWS.items():
        _on_par(state, apart, way, _with_directions(draw),
                f"a merged state against its output and its total, {site}, {name}")


