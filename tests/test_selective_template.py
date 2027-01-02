"""Mamba's selective scan through its public route (`recurrence_selective.selective_scan`): its accurate
forms' gradients exact where a fast backward's states round below fp32's least normal, and a Mamba-2.8B
mixer's training step compiled for an A100 within its planned temporaries."""


import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from reference_error import with_gradients

from dew.nn.kernels import generation, recurrence_selective
from dew.nn.mixers.mamba import selective_scan as portable

pytestmark = pytest.mark.kernel


def scanned(fn, starts):
    """`fn`'s output alone, its documents' starts `starts`."""
    return lambda *inputs: fn(*inputs, starts=starts)[0]


def the_accurate_forms_hold_the_fast_backwards_least_normal_states() -> None:
    """The selective scan's gradients through the public route under the accurate forms (the selector's
    portable math there, `recurrence_selective.SELECTIVE`'s forms requirement) exact where the fast backward,
    its states walked at `selective.STATE_SCALE`, rounds a term below fp32's least normal as a subnormal
    (row 15894): (1) an entering state of `2^-125` read under an output cotangent of `2^126` (`dt = x = B =
    A = D = 0`, `C = 1`), its `dC = 2`; (2) a least-normal `C` under `x = 2^126` and `B = 2` at no step, its
    `ddt = g x B = 2`. Each is one product of its terms, exact in fp32 in any order. Runs on CPU and
    natively in `test_gpu_recurrence.selective_cells`, where the selector's choice is the GPU's."""
    def trained(*values):
        def scanned(*operands):
            return recurrence_selective.selective_scan(*operands, None, portable=portable)

        with generation.run_precision(dataclasses.replace(generation.numerics(), forms='accurate')):
            return with_gradients(scanned)(*values[:-1], values[-1])

    run = jax.jit(trained)
    # The channel walk's shapes, whole blocks of channels.
    rows, length, channels, states = 1, 32, 128, 4
    f32 = jnp.float32
    tokens, rates = jnp.zeros((rows, length, channels), f32), jnp.zeros((channels, states), f32)
    state_rows, skip = jnp.zeros((rows, length, states), f32), jnp.zeros((channels,), f32)
    h0 = jnp.zeros((rows, channels, states), f32)
    dfinal = jnp.zeros_like(h0)

    # (1) Channel 0's entering state `2^-125` held to the last token (no step), read there under `2^126`.
    dy = tokens.at[:, -1, 0].set(2.0 ** 126)
    ones = jnp.ones((rows, length, states), f32)
    *_, dc, _, _ = run(tokens, tokens, rates, state_rows, ones, skip, h0.at[:, 0, 0].set(2.0 ** -125),
                       (dy, dfinal))
    dc = np.asarray(dc, np.float64)
    assert np.all(np.isfinite(dc)), dc
    np.testing.assert_array_equal(dc[:, -1, 0], 2.0)
    np.testing.assert_array_equal(dc[:, -1, 1:], 0.0)

    # (2) The last token's write `x B` (`2^126 * 2`) read by a least-normal `C` under a unit cotangent.
    x = tokens.at[:, -1, 0].set(2.0 ** 126)
    b = state_rows.at[:, -1, 0].set(2.0)
    c = state_rows.at[:, -1, 0].set(2.0 ** -126)
    _, _, ddt, *_ = run(x, tokens, rates, b, c, skip, h0, (tokens.at[:, -1, 0].set(1.0), dfinal))
    ddt = np.asarray(ddt, np.float64)
    assert np.all(np.isfinite(ddt)), ddt
    np.testing.assert_array_equal(ddt[:, -1, 0], 2.0)


def test_the_accurate_forms_hold_the_fast_backwards_least_normal_states():
    """`the_accurate_forms_hold_the_fast_backwards_least_normal_states` on CPU."""
    the_accurate_forms_hold_the_fast_backwards_least_normal_states()
