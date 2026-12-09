"""Run a reduction's derived forms over a sequence of tiles; place a product's gradient on an Explicit
mesh."""

import jax
import jax.numpy as jnp
import numpy as np

from dew.algebra.forms import Derived


def shaped(tile: dict) -> dict:
    return {name: (value.shape, value.dtype) for name, value in tile.items()}


def walked(forms: Derived, tiles: list[dict], product=None, stepped=None):
    state = forms.init(shaped(tiles[0]))
    for tile in tiles:
        state = forms.step(state, tile, product=product, stepped=stepped)
    return state


def assert_placed_as_its_operand(product) -> None:
    """Reverse mode through `product(x, scale)` on an Explicit two-device mesh, `x` ones `[2]` replicated and
    `scale` `[2, 3]` split over the devices: `x`'s gradient is the scales, placed replicated as `x` is, not
    the scale's split, which the transpose's check of a cotangent's type refuses."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    mesh = jax.make_mesh((2,), ("data",), axis_types=(AxisType.Explicit,), devices=jax.devices()[:2])
    with jax.set_mesh(mesh):
        x = jax.device_put(jnp.ones((2,), jnp.float32), NamedSharding(mesh, PartitionSpec(None)))
        scale = jax.device_put(jnp.asarray([2.0, 3.0], jnp.float32),
                               NamedSharding(mesh, PartitionSpec("data")))
        got = jax.jit(jax.grad(lambda x, scale: jnp.sum(product(x, scale))))(x, scale)
    assert got.sharding.spec == PartitionSpec(None), got.sharding
    np.testing.assert_array_equal(np.asarray(got), np.asarray([2.0, 3.0], np.float32))
