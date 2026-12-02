"""FP32 range of a delta solve's inverse and the BF16 operands that represent it."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from reference_error import FEWEST_SEEDS, assert_as_exact
from test_recurrence_chunk import chunk_on, token_by_token

from dew.nn.kernels import generation, recurrence
from dew.nn.kernels.recurrence_chunk import Chunk
from dew.nn.kernels.templates import product

pytestmark = pytest.mark.kernel


def diverging(width: int = 64) -> Chunk:
    """One 64-token head of keys `2 e0` under a write gate of one and no decay, its first value alone
    nonzero: each write's transition `I - beta k k^T` has the eigenvalue -3, the chunk's inverse entries
    `-4 (-3)^(d-1)` at lag `d`, past fp16's largest at lag 10, and the output grows to about 5.7e29."""
    tokens = 64
    keys = jnp.zeros((1, tokens, 1, width), jnp.bfloat16).at[..., 0].set(2.0)
    values = jnp.zeros((1, tokens, 1, width), jnp.bfloat16).at[:, 0, 0, 1].set(1.0)
    return Chunk(keys, keys, values, log_decay=jnp.zeros((1, tokens, 1), jnp.float32),
                 beta=jnp.ones((1, tokens, 1), jnp.bfloat16),
                 state=jnp.zeros((1, 1, width, width), jnp.float32))


def test_a_16bit_delta_rule_whose_form_proves_no_range_solves_at_fp32s_range():
    """The diverging rule (`diverging`), its keys drawn within 1e-3 of `2 e0`, in a 16-bit call whose form
    proves no bound on its chunk's inverse (unnormalized keys, no declared write gate): the template's solve,
    whose fp16 merges gave NaN there where the portable math gave 5.7e29 (row 2381), merges at fp32's range
    in bf16 parts (`mainloop._merged`): its output on par from float64 with the portable math's, the token
    recurrence the truth (check 1); and the delta rule's selector on an H100 gives the call the template."""
    from dew.nn.kernels.recurrence_chunk import port_kernel

    hooks = recurrence.Hooks(decay='scalar', scale=diverging().key.shape[-1] ** -0.5)

    def draw(seed):
        drawn = diverging()
        noise = 1e-3 * jax.random.normal(jax.random.key(59 + seed), drawn.key.shape)
        return ((drawn.key.astype(jnp.float32) + noise).astype(jnp.bfloat16),)

    def output(rule):
        def run(key):
            drawn = diverging()
            found = rule(Chunk(key, key, drawn.value.astype(key.dtype), log_decay=drawn.log_decay,
                               beta=drawn.beta.astype(key.dtype),
                               state=drawn.state.astype(jnp.promote_types(key.dtype, jnp.float32))))
            return found[0] if isinstance(found, tuple) else found
        return run

    assert_as_exact(output(functools.partial(chunk_on, 'mosaic_gpu', hooks)),
                    output(functools.partial(chunk_on, 'xla', hooks)), draw,
                    "the template's solve at fp32's range", seeds=FEWEST_SEEDS,
                    truth_fn=output(functools.partial(token_by_token, hooks)))
    drawn = diverging()
    operands = (drawn.query, drawn.key, drawn.value, drawn.log_decay, drawn.beta, drawn.state)
    with generation.assumed('sm90'):
        assert port_kernel(*operands, report=False) == 'mosaic_gpu'


def test_an_fp32_operand_splits_into_finite_parts_summing_to_it():
    """An fp32 operand's three bf16 parts (`product.formed`) are finite and sum to it exactly, at fp32's
    largest finite values too, past bf16's: its first part saturates there, where rounding would make it
    infinite and its remainder NaN."""
    largest = float(jnp.finfo(jnp.float32).max)
    x = jnp.array([largest, -largest, 1.0 + 2.0 ** -20, -3.0e-30, 0.0], jnp.float32)
    parts = product.formed(x, product.bf16_part_count(jnp.float32, accurate=True))
    assert all(bool(jnp.all(jnp.isfinite(part))) for part in parts)
    total = sum(np.asarray(part, np.float64) for part in parts)
    np.testing.assert_array_equal(total, np.asarray(x, np.float64))
