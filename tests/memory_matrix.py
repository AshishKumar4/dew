"""The in-context memories' check-1 matrix (tests/kernel_matrix.py): a linear memory's training step on its
mini-batched form (`dew.nn.memory.InContextMemory`'s `memory_form` "form", `dew.nn.kernels.recurrence_inner`)
on par with the same step on the memory's general path ("general").

Each cell runs a memory layer of one document as a model's block does, its forward and its reverse mode in one
program: TTT-Linear's or Titans' linear memory, over whole rows or rows padded left and right of their
document's tokens. The readouts at the real tokens and the gradients of the stream and every parameter
(`reference_error.with_gradients`, a drawn cotangent at the real tokens) are held to the same layer on its
general path (check 1), from the general path in float64 the truth, as tests/test_memory.py's gradient site
holds the form.

The kernel under test is the memory's form, named `form` where the cells run it; the general path is its
reference. What the route serves is read from the memory's own dispatch: the case's step traced with the form
named, which takes the call (the route its choice reports, `generation.route`'s "form", forced) or refuses it
(`KernelRefused`). The form is XLA's arithmetic, one program on every host, so the family has no GPU axis and
its cells run on the CPU (tests/test_memory.py).
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_flow import cell
from kernel_matrix import AXES
from memory_support import GRADIENT_SEEDS, LENGTH, PADDED, ROWS, WIDTH, drawn, layer
from reference_error import assert_as_exact, with_gradients

from dew.batch import coordinates
from dew.nn.inputs import PLAIN_CALL, AttentionMetadata, MixerCall
from dew.nn.kernels import generation
from dew.nn.kernels.selection import KernelRefused

CHOICE = generation.Choice.MEMORY_FORM.value
CHOICES = frozenset({CHOICE})
"""The `generation.CHOICES` entries the cells run: each cell names `memory_form`."""
KERNELS = {}
"""The kernels the cells run under test, by name: none, as `memory_form` is no `selection.Op`: a memory's own
choice of the path its call of one document takes, which has no kernels to list."""


def _call(rows: str) -> MixerCall:
    """The call of the case's `rows`: whole rows of one document, or rows padded left and right of it
    (`memory_support.PADDED`'s real tokens)."""
    if rows == "whole":
        return PLAIN_CALL
    return MixerCall(metadata=AttentionMetadata(coordinates=coordinates(valid=jnp.asarray(PADDED))))


def _real(rows: str) -> np.ndarray:
    """The case's real tokens `[ROWS, LENGTH]`."""
    return np.ones((ROWS, LENGTH), bool) if rows == "whole" else np.asarray(PADDED)


def _step(memory: str, rows: str, kernel: str, dtype=jnp.float32):
    """The case's layer in `dtype` on `kernel`'s path (`generation.chosen(memory_form=...)`): its readouts at
    the real tokens and the gradients of its stream and every parameter."""
    module, call, real = layer(memory, dtype=dtype), _call(rows), _real(rows)

    def readouts(x, params):
        with generation.chosen(**{CHOICE: kernel}):
            # A padding token's readout is neither path's to state.
            return jnp.where(real[..., None], module.apply(params, x, call), 0)

    return jax.jit(with_gradients(readouts))


def _drawn(memory: str, rows: str):
    """A seed's stream, the layer's weights and a cotangent at the real tokens."""
    draw, real = drawn(layer(memory)), _real(rows)

    def drawing(seed: int):
        cotangent = np.random.default_rng([14300, seed]).standard_normal((ROWS, LENGTH, WIDTH))
        return *draw(seed), np.where(real[..., None], cotangent, 0).astype(np.float32)
    return drawing


def routed(memory: str, rows: str, kernel: str) -> set[tuple[str, str, str | None]]:
    """The routes the case's step on `kernel`'s path reports, each its choice, kernel and forcing, traced
    abstractly (`jax.eval_shape`) over a draw made before the routes are read, so the draw's initialization,
    which runs the derived path, reports none of them (head review of 4dccae693a)."""
    operands = jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(np.shape(leaf), np.asarray(leaf).dtype),
                            _drawn(memory, rows)(0))
    with generation.routes() as found:
        jax.eval_shape(_step(memory, rows, kernel), *operands)
    return {(route.choice, route.kernel, route.forced) for route in found}


@functools.cache
def _taken(memory: str, rows: str) -> bool:
    """Whether the memory's dispatch takes the case's call onto its form, named (`routed`): its choice's route
    the form's, forced, where a call it does not take is refused."""
    try:
        return (CHOICE, "form", "form") in routed(memory, rows, "form")
    except KernelRefused:
        return False


def supported(case: dict[str, str]) -> bool:
    """Whether the memory's form serves `case` (tests/kernel_matrix.py, `_taken`)."""
    return _taken(case["memory"], case["rows"])


CASES = (
    ('ttt_linear', 'whole'),
    ('ttt_linear', 'padded'),
    ('titans_linear', 'whole'),
    ('titans_linear', 'padded'),
)
"""The cells' cases, each its axis values in `AXES`' order: every pair of axis values the form serves
(`kernel_matrix.covering("memory")`, regenerated where the axes or the form's support change)."""


@cell("memory", covers=lambda case: dict(zip(AXES["memory"], case, strict=True)))
@pytest.mark.parametrize("case", CASES, ids="-".join)
def a_memorys_training_step_is_on_par(case: tuple[str, ...]) -> None:
    """The case's memory layer's training step on its form, its route the form's (`_taken`), on par with its
    general path (check 1): the readouts at its real tokens and the gradients of its stream and every
    parameter, from the general path in float64, over its gradients' declared draws
    (`memory_support.GRADIENT_SEEDS`)."""
    named = dict(zip(AXES["memory"], case, strict=True))
    memory, rows = named["memory"], named["rows"]
    assert _taken(memory, rows), routed(memory, rows, "form")
    assert_as_exact(_step(memory, rows, "form"), _step(memory, rows, "general"), _drawn(memory, rows),
                    "-".join(case), seeds=GRADIENT_SEEDS[memory],
                    truth_fn=_step(memory, rows, "general", dtype=jnp.float64))
