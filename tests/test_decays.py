"""A recurrence's decays over a chunk (`dew.nn.kernels.decays`, docs/design/algebra.md §6.9): a NaN key
read as NaN through a decay that underflows, as its recurrence reads it, by the chunk forms' dual
(`recurrence_forms`); the decays' tangents on par forward and backward; and a chunked compensated prefix of
rows an Explicit axis splits staying split."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from reference_error import assert_as_exact

from dew.nn.kernels import decays


def _plain_between(g):
    """A chunk's decays between positions with no compensation, every pair above the diagonal zero."""
    below = jnp.asarray(np.tril(np.ones((g.shape[0],) * 2, bool)))[..., None]
    prefix = jnp.cumsum(g, axis=0)
    return jnp.where(below, jnp.exp(jnp.where(below, prefix[:, None] - prefix[None, :], 0.0)), 0.0)


def test_the_decay_takes_the_same_tangent_forward_as_backward():
    """A chunk's decays take forward and reverse derivatives on par with JAX's of the plain decays (check 1),
    each batch row's and key's pairing its own (row 5858)."""
    rows, tokens, keys = 4, 64, 16

    def draw(seed):
        rng = np.random.default_rng([0x7A9E, seed])
        return tuple(jnp.asarray(x, jnp.float32) for x in (
            rng.uniform(-3, -1, (rows, tokens, keys)), rng.standard_normal((rows, tokens, keys)),
            rng.standard_normal((rows, tokens, tokens, keys))))

    def paired(between):
        between = jax.vmap(between)

        def run(g, tangent, cotangent):
            forward = jnp.sum(jax.jvp(between, (g,), (tangent,))[1] * cotangent, axis=(1, 2))
            backward = jnp.sum(tangent * jax.vjp(between, g)[1](cotangent)[0], axis=1)
            return {"forward": forward, "backward": backward}
        return run

    assert_as_exact(paired(decays.span_decays), paired(_plain_between), draw, "the decays' tangent paired",
                    seeds=8)


@pytest.mark.parametrize("restarted", [False, True])
def test_a_chunked_compensated_prefix_of_rows_an_explicit_axis_splits_stays_split(restarted):
    """A chunked compensated prefix (`decays.compensated(chunk=...)`, Mamba-3's turned frames) along a
    sequence whose rows an Explicit mesh axis splits, as a gathered loop's region splits a batch over fsdp,
    its documents' starts given whole where given (as the frames pass them), traces and makes its sums split
    as its values are: its walks carry sums typed as the values they sum, and select between them by flags
    placed as they are."""
    from jax.sharding import AbstractMesh, AxisType, NamedSharding, PartitionSpec

    mesh = AbstractMesh((4,), ("fsdp",), axis_types=(AxisType.Explicit,))
    split = NamedSharding(mesh, PartitionSpec("fsdp"))
    values = jax.ShapeDtypeStruct((4, 16, 8), jnp.float32, sharding=split)
    whole = NamedSharding(mesh, PartitionSpec())
    restarts = jax.ShapeDtypeStruct((4, 16, 1), jnp.bool_, sharding=whole) if restarted else None

    def prefixes(values, restarts):
        return decays.compensated(values, axis=1, restarts=restarts, chunk=4)

    with jax.sharding.use_abstract_mesh(mesh):
        high, low = jax.eval_shape(prefixes, values, restarts)
    assert high.sharding.spec == low.sharding.spec == PartitionSpec("fsdp", None, None), (high, low)
