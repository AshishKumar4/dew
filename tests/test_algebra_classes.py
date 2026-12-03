"""A declaration's tiles of one class of sizes (`dew.algebra.derive._classed`, docs/design/algebra.md §6.8):
one derivation a class, its canonical sizes', bound at each size of it whichever a process derives first, and
the tiles a class cannot take, derived at their own sizes."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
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


@pytest.mark.parametrize(("function", "unwalked"), [(rowed, (12,)), (flattened, (11, 12)), (thirds, (12,))],
                         ids=["its canonical sizes refuse its reshape", "its reshape flattens past them",
                              "it asserts its own size"])
def test_a_tile_its_class_cannot_take_derives_at_its_own_sizes(function, unwalked):
    """A declaration at a tile its class's canonical sizes do not take: twelve unwalked values in three rows,
    whose canonical sixteen no three rows divide (the trace refusing); a matrix of eleven by twelve
    flattened to 132, where its canonical fifteen by sixteen flatten to 240, not its canonical 256 (a lookup
    of the class at those sizes would ask for them again); or twelve values the declaration asserts come in
    thirds, which sixteen do not: derived at its own sizes, and walked as its function."""
    forms = derive.derive(derive.Reduction(function, {"x": ("items",), "y": ("other",) * len(unwalked)},
                                           walked="items"), accurate=False, saturation=SATURATION)
    x, y = integral((8,)), integral(unwalked, 1)
    halves = [{"x": x[:4], "y": y}, {"x": x[4:], "y": y}]
    state = forms.init(shaped(halves[0]))
    for half in halves:
        state = forms.step(state, half)
    np.testing.assert_array_equal(forms.finish(state, {"x": x, "y": y}, shapes=shaped(halves[0])),
                                  function(x, y))


def walk_of(forms: derive.Derived, x: jax.Array, tile: int) -> jax.Array:
    """`forms` stepped over `x` in tiles of `tile` values, finished."""
    tiles = [{"x": x[at:at + tile]} for at in range(0, x.shape[0], tile)]
    state = forms.init(shaped(tiles[0]))
    for each in tiles:
        state = forms.step(state, each)
    return forms.finish(state, {"x": x}, shapes=shaped(tiles[0]))


def by_rank_promotion(x):
    """The sum of its values, or at sixteen their maximum where JAX raises on rank promotion: a declaration
    whose class's canonical trace reads a mode of JAX's its other sizes' do not."""
    return jnp.max(x) if x.shape[0] == 16 and jax.config.jax_numpy_rank_promotion == "raise" else jnp.sum(x)


def test_a_class_is_held_under_the_jax_modes_it_was_traced_in():
    """`by_rank_promotion` at twelve values a tile with rank promotion allowed (the class derived at sixteen,
    a sum, and twelve bound from it), then where JAX raises on it at twelve again and at thirteen, of the same
    class: the canonical trace now a maximum of another class, each derives at its own sizes, where forms or a
    class held without JAX's promotion modes (`derive.context`) bound the sum's record."""
    from dew.nn.kernels.templates import report

    forms = derive.derive(derive.Reduction(by_rank_promotion, {"x": ("items",)}, walked="items"),
                          accurate=False, saturation=SATURATION)
    made = []
    for promotion, size in (("allow", 12), ("raise", 12), ("raise", 13)):
        with jax.numpy_rank_promotion(promotion), report.refusals():
            forms.init(shaped({"x": jnp.zeros((size,))}))
            made.append([each.reused for each in report.rewrites()])
    assert made == [[False, True], [False], [False]], made


