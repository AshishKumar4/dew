"""A declaration's tiles of one class of sizes (`dew.algebra.derive._classed`, docs/design/algebra.md §6.8):
one derivation a class, its canonical sizes', bound at each size of it whichever a process derives first, and
the tiles a class cannot take, derived at their own sizes."""

import jax
import jax.numpy as jnp
import numpy as np
from algebra_support import shaped
from test_algebra_derive import WIDTH, attention, declared

from dew.algebra import SATURATION, derive

CLASS = ((12, 24), (13, 20))
"""Two tiles of one class of sizes (`derive._shape_of`): 12 and 13 queries, of one power of two (16), and 24
and 20 keys beside the 32 a query is wide, of another (32), the keys the smaller: canonical sizes 16 queries
and 31 keys (`derive._canonical`)."""


def primed(order) -> tuple[derive.Derived, list]:
    """`attention`'s walk derived at `CLASS`'s tiles in `order`: its forms, and the reports each tile made."""
    from dew.nn.kernels.templates import report

    forms = derive.derive(declared(attention), accurate=False, saturation=SATURATION)
    with report.refusals():
        for rows, keys in order:
            forms.init(shaped({"q": jnp.zeros((rows, WIDTH)), "k": jnp.zeros((keys, WIDTH)),
                               "v": jnp.zeros((keys, WIDTH)), "rows": jnp.zeros((rows,), jnp.int32),
                               "keys": jnp.zeros((keys,), jnp.int32)}))
        return forms, report.rewrites()


def rowed(x, y):
    """A sum along the walk beside an unwalked operand's sum in three rows of it (a reshape of its own
    size)."""
    return jnp.sum(x) + jnp.sum(y.reshape(3, -1))


def flattened(x, y):
    """A sum along the walk beside an unwalked matrix's sum, flat (a reshape of its own sizes)."""
    return jnp.sum(x) + jnp.sum(y.reshape(-1))


def thirds(x, y):
    """A sum along the walk beside an unwalked operand's sum, which the declaration asserts comes in
    thirds."""
    assert y.shape[-1] % 3 == 0, y.shape
    return jnp.sum(x) + jnp.sum(y)


def integral(shape, seed: int = 0) -> jax.Array:
    """Small integers as float32 at `shape`: every partial sum of them exact, so a walk is its function bit
    for bit whatever its order."""
    return jnp.asarray(np.random.default_rng(seed).integers(-8, 9, shape), jnp.float32)


def walk_of(forms: derive.Derived, x: jax.Array, tile: int) -> jax.Array:
    """`forms` stepped over `x` in tiles of `tile` values, finished."""
    tiles = [{"x": x[at:at + tile]} for at in range(0, x.shape[0], tile)]
    state = forms.init(shaped(tiles[0]))
    for each in tiles:
        state = forms.step(state, each)
    return forms.finish(state, {"x": x}, shapes=shaped(tiles[0]))


