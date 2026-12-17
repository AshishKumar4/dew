"""A module applied at its own scope over variables and streams a caller supplies (`dew.nn.scoped`)."""

import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn

from dew.nn.scoped import applied_in_scope


def test_a_module_applied_at_its_own_scope_draws_each_calls_masks_from_its_key_alone():
    """A module applied at its own scope over streams a caller supplies (`scoped.applied_in_scope`) draws a
    call's dropout masks from that call's key alone, its counters from zero: two calls of one key draw one
    mask, as the program a recomputed span's reverse replays, staged in a call of its own, draws its forward's
    (row 17115's review: Flax's packed scopes share one tree of counters, so a second call drew another)."""
    class Dropped(nn.Module):
        @nn.compact
        def __call__(self, x):
            return nn.Dropout(0.5, deterministic=False)(x)

    class Twice(nn.Module):
        def setup(self):
            self.inner = Dropped()

        def __call__(self, x, key):
            def body(apply):
                return apply({}, {"dropout": key}, x)[0], apply({}, {"dropout": key}, x)[0]
            return applied_in_scope(self.inner, body, writes=False)

    x = jnp.ones((64,), jnp.float32)
    one, two = Twice().apply({}, x, jax.random.key(17115))
    np.testing.assert_array_equal(np.asarray(one), np.asarray(two))
    assert 0 < int(np.sum(np.asarray(one) == 0)) < x.size
