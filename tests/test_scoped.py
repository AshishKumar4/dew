"""A module applied at its own scope over variables and streams a caller supplies (`dew.nn.scoped`)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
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


@pytest.mark.parametrize("rate", [0.0, 0.5], ids=["no row draws", "each row draws its dropout"])
def test_a_module_applied_over_rows_counts_the_draws_of_the_streams_its_rows_drew_alone(rate):
    """A module applied over rows at its own scope (`scoped.applied_in_scope` with `rows`), each row handed a
    key of each stream the module holds: a stream no row drew from leaves the module's next key of it the one
    it drew before the call, one a row drew from moves it on (row 17641: every stream held counted as drawn,
    and a loop's bounded backward window refused a step none of whose layers drew)."""
    class Drawn(nn.Module):
        rate: float

        @nn.compact
        def __call__(self, x):
            return nn.Dropout(self.rate, deterministic=False)(x)

        def key(self, name):
            return jax.random.key_data(self.make_rng(name))

    class Rows(nn.Module):
        rate: float
        scoped: bool

        def setup(self):
            self.inner = Drawn(self.rate)

        def __call__(self, x):
            if self.scoped:
                def body(apply, streams):
                    return jax.lax.scan(lambda _, keys: (None, apply({}, keys, x)[0]), None, streams)[1]
                applied_in_scope(self.inner, body, writes=False, rows=3)
            return {name: self.inner.key(name) for name in ("dropout", "stochastic_rounding")}

    streams = {"dropout": jax.random.key(1), "stochastic_rounding": jax.random.key(2)}
    x = jnp.ones((64,), jnp.float32)
    after, before = (Rows(rate, scoped).apply({}, x, rngs=streams) for scoped in (True, False))
    np.testing.assert_array_equal(after["stochastic_rounding"], before["stochastic_rounding"])
    if rate:
        assert not np.array_equal(after["dropout"], before["dropout"])
    else:
        np.testing.assert_array_equal(after["dropout"], before["dropout"])
