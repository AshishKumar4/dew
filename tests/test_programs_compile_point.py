"""Dew's compile point (`dew.nn.kernels.options.OuterProgram`): a program returning a token, one whose
results' layouts and weak types its warm-up keeps, and functions closing over typed PRNG keys compile there
as `jax.jit` compiles them (row 5860)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from dew.nn.kernels import options


@pytest.mark.mesh(devices=8)
@pytest.mark.parametrize("returned", ["beside a token", "split astride two dimensions", "beside a cell"])
def test_a_program_lowered_over_a_mesh_states_its_results_where_a_live_call_leaves_them(returned):
    """A program lowered over a mesh (`options.lowering`) states each array it returns where a live call
    leaves it, so the next program of a bundle takes it there: beside a token, which lies nowhere; past a
    reshape that puts one axis's split astride two dimensions, which a compile gathers as it returns it; and
    beside a cell the program writes back, no result of its own (the review of row 20847's head: a token was
    asked its rank). Compiled from its lowering it computes, and writes the cell, as the live call does."""
    split = NamedSharding(Mesh(np.asarray(jax.devices()[:8]).reshape(4, 2), ("data", "fsdp")), P("data"))
    x = jax.device_put(np.arange(24, dtype=np.float32).reshape(8, 3), split)
    cell = jax.new_ref(jax.device_put(np.zeros((8, 3), np.float32), split))

    def counted(x):
        cell[...] = cell[...] + x
        return jnp.sin(x)

    program = options.owned_program({
        "beside a token": lambda x: (jnp.sin(x), jax.lax.create_token()),
        "split astride two dimensions": lambda x: jnp.cos(jnp.sin(x).reshape(2, 4, 3)),
        "beside a cell": counted}[returned])
    with options.lowering(("cpu",)) as lowerings:
        stated = program(x)
    ((_, lowered),) = lowerings
    np.testing.assert_array_equal(np.asarray(cell[...]), 0)
    trees = [stated]
    for call in (lowered.compile(), program):
        trees.append(call(x))
        # Each call writes the cell once, by the program its lowering holds as by the live one.
        times = len(trees) - 1 if returned == "beside a cell" else 0
        np.testing.assert_array_equal(np.asarray(cell[...]), times * np.asarray(x))
    assert jax.tree.structure(stated) == jax.tree.structure(trees[-1])
    for shape, compiled, value in zip(*map(jax.tree.leaves, trees), strict=True):
        if isinstance(value, jax.Array):
            assert shape.sharding.is_equivalent_to(value.sharding, value.ndim), shape.sharding
            assert compiled.sharding == shape.sharding
            np.testing.assert_array_equal(np.asarray(compiled), np.asarray(value))
