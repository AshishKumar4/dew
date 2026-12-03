"""The visible grouped epilogue's domain is every logical output row, including the unrouted tail."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from dew.nn.kernels import gemm, generation
from dew.nn.kernels.templates.hooks import Hook, Side


@pytest.mark.parametrize('legal', [False, True], ids=['invalid exact pin', 'valid exact pin'])
def test_a_local_epilogue_reads_the_exact_pin_of_its_restricted_launch(legal):
    """A grouped call's local epilogue reads the exact pin keyed by the launch it emits (its restricted
    program), an illegal one refused (`Unpinnable`), a legal one taken over its kind's pin."""
    import dataclasses

    from dew.nn.kernels import grouped_matmul, tuning

    x = jnp.ones((128, 128), jnp.bfloat16)
    w = jnp.ones((2, 128, 64), x.dtype)
    b = jnp.arange(64, dtype=jnp.float32)[None, :]
    sizes = jnp.array([64, 64])

    def run(x, w, b):
        h = Hook(lambda acc, bias: acc + bias, (Side(b, (None, 'columns')),))
        return gemm.gemm(x, w, sizes, epilogue=h, out_dtype=jnp.float32, interpret_on_cpu=True)

    with generation.assumed('sm90'), generation.chosen(grouped_matmul='mosaic'):
        with grouped_matmul.weighed() as calls, tuning.seen() as emitted:
            jax.jit(run)(x, w, b)
        call, name = calls[0]
        op, bound = call.bound[name]
        base = op.derived(bound, call.target)
        # grid_block_n changes the traversal without changing tile legality; split depth forbids this
        # hooked call.
        tile = dataclasses.replace(base, grid_block_n=1 if base.grid_block_n != 1 else 2,
                                   splits=1 if legal else 2)
        pins = {tuning._launch_key(obs.keyed): tile for obs in emitted}
        assert pins
        with tuning.pinned({type(op): base, **pins}), tuning.seen() as held:
            if not legal:
                with pytest.raises(tuning.Unpinnable):
                    jax.jit(run)(x, w, b)
                return
            got = jax.jit(run)(x, w, b)
        np.testing.assert_array_equal(got, np.broadcast_to(128 + np.asarray(b), got.shape))
        assert held and all(obs.config == tile for obs in held), held


def test_an_exact_pin_of_one_hooks_call_never_reaches_anothers():
    """Two grouped calls of the same operands, their epilogues `a + 1` and `2 a`: an exact pin taken for the
    first's launch, illegal for any hooked call (split depth), never refuses the second (row 15303: their
    unbound hooks keyed alike), and the first refuses it."""
    import dataclasses

    from dew.nn.kernels import grouped_matmul, tuning

    x = jnp.ones((128, 128), jnp.bfloat16)
    w = jnp.ones((2, 128, 64), x.dtype)
    sizes = jnp.array([64, 64])

    def run(x, w, hook):
        return gemm.gemm(x, w, sizes, epilogue=Hook(hook), out_dtype=jnp.float32, interpret_on_cpu=True)

    def first(x, w):
        return run(x, w, lambda a: a + 1)

    def second(x, w):
        return run(x, w, lambda a: 2 * a)

    with generation.assumed('sm90'), generation.chosen(grouped_matmul='mosaic'):
        with grouped_matmul.weighed() as calls, tuning.seen() as emitted:
            jax.jit(first)(x, w)
        call, name = calls[0]
        op, bound = call.bound[name]
        tile = dataclasses.replace(op.derived(bound, call.target), splits=2)
        pins = {tuning._launch_key(obs.keyed): tile for obs in emitted}
        with tuning.pinned(pins):
            got = jax.jit(second)(x, w)
            with pytest.raises(tuning.Unpinnable):
                jax.jit(first)(x, w)
    np.testing.assert_array_equal(np.asarray(got), np.full((128, 64), 256.0, np.float32))


