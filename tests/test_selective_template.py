"""Mamba's selective scan through its public route (`recurrence_selective.selective_scan`): its accurate
forms' gradients exact where a fast backward's states round below fp32's least normal, and a Mamba-2.8B
mixer's training step compiled for an A100 within its planned temporaries."""


import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import COMPILES_ON_CPU, lowers
from reference_error import with_gradients

from dew.nn.kernels import generation, recurrence_selective
from dew.nn.mixers.mamba import Mamba, selective_scan as portable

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


MAMBA_STEP_TEMPORARIES = 14.1
"""Mamba-2.8B's mixer training step's planned temporaries on an A100 at eight rows of 2048 tokens
(`test_mamba_2_8bs_training_step_holds_no_fp32_step_on_an_a100`), in bf16 `[B, S, D]` tensors: 11.01 with
its step formed in the walks and its conv's output, the scan's input, in the layer's dtype (row 15339),
14.01 with that input and its gradient fp32, 20.25 with its step formed in fp32 before the scan: a tensor
of XLA's planner's own drift beside 11.01, the fp32 input's three past it. On Rime's GEMMs, every launch
bf16 in and out, the step plans 14.01, three tensors past the template's, which row 19967 brings back to
12. The selective walk sizes its checkpoint groups from the native plan and operand sizes."""


@COMPILES_ON_CPU
@lowers('sm80')
def test_mamba_2_8bs_training_step_holds_no_fp32_step_on_an_a100():
    """Mamba-2.8B's mixer training step (2560 wide, 5120 channels of 16 states, a rank-160 step) at eight
    rows of 2048 bf16 tokens, compiled for an A100: its planned temporaries within `MAMBA_STEP_TEMPORARIES`
    bf16 `[B, S, D]` tensors, its step formed inside the scan's walks from its pre-activation and bias
    (`selective.Scan.stepped`, mamba_ssm's `delta_bias` with `delta_softplus`): formed before the scan, the
    step `[B, S, D]` in fp32 was held in both the walks' layouts for the backward (row 15339)."""
    from kernel_compile import lowered_for

    layer = Mamba(emb_features=2560, intermediate_size=5120, state_size=16, time_step_rank=160,
                  dtype=jnp.bfloat16)
    rows, length, channels = 8, 2048, 5120
    x = jax.ShapeDtypeStruct((rows, length, 2560), jnp.bfloat16)
    with generation.assumed('sm80'):
        params = jax.eval_shape(layer.init, jax.random.key(0), x)

    def step(params, x):
        return jax.grad(lambda p, x: jnp.sum(jnp.asarray(layer.apply(p, x), jnp.float32)),
                        argnums=(0, 1))(params, x)

    held = lowered_for(step, (params, x), 'sm80').compile().memory_analysis().temp_size_in_bytes
    tensors = held / (rows * length * channels * jnp.dtype(jnp.bfloat16).itemsize)
    assert tensors <= MAMBA_STEP_TEMPORARIES, f"{tensors:.2f} bf16 [B, S, D] tensors of temporaries"
