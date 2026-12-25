"""The laws of every form a shipped declaration's derivation emits at a device's kernel tiles, certified
(`algebra_laws`, docs/design/algebra.md §6.9). Each declaration's forms take a few structures over the
mainloops' tiles (`laws.skeletons`: extraction is priced, so a tile's extents can choose another form), each
certified over the reals at a small tile of the same structure whose extents are equal and unequal as the
kernel tile's are (`witness`), so a form that confuses two axes of one extent shows it in its values (the
keys-first forward's broadcast did, at square tiles alone)."""

import contextlib
import dataclasses
import functools
import itertools

import algebra_laws as laws
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from dew.algebra import SATURATION, derive, walks
from dew.nn.kernels import recurrence_algebra

ROWS, KEYS = (16, 32, 48, 64, 128, 256), (16, 32, 64, 96, 128, 160, 192, 224, 256)


def _tiles(declaration, dtype=jnp.float32):
    def shapes(rows, keys, width):
        sizes = {"rows": rows, "keys": keys, "columns": keys, "width": width, "values": width}
        types = dict.fromkeys(("q", "k", "values", "dout"), dtype)
        types["seen"] = jnp.bool_
        return {name: (tuple(sizes[axis] for axis in axes), types.get(name, jnp.float32))
                for name, axes in declaration.operands.items()}

    return declaration, shapes


def _recurrence(name: str):
    return _tiles(recurrence_algebra.tile_declaration(name))


def _pattern(tile: tuple[int, ...]) -> tuple[tuple[int, ...], ...]:
    return tuple(tuple(index for index, other in enumerate(tile) if other == extent) for extent in tile)


# Two keys a tile, where a law's maxima compare every key of two tiles, and three, so a step lawful at two
# elements a tile alone shares no kernel's certificate (row 3518).
WALKED = (2, 3)


def small(walked: int) -> tuple[tuple[int, int, int], ...]:
    """A witness's candidate tiles, (rows, keys, width), every other axis past one, smallest first."""
    return tuple(sorted(itertools.product((2, 3, 4, 5), (walked,), (2, 3, 4, 5)),
                        key=lambda tile: (sum(tile), tile)))


def witness(skeleton, kernel_tile: tuple[int, int, int], found: tuple, walked: int) -> tuple[int, int, int]:
    """The smallest tile of `walked` keys of the kernel tile's equal extents whose structure is `found`."""
    for rows, keys, width in small(walked):
        tile = (rows, keys, width if kernel_tile[2] else 0)
        if _pattern(tile) == _pattern(kernel_tile) and skeleton(tile) == found:
            return tile
    raise AssertionError(f"no small tile takes the structure and the equal extents of {kernel_tile}")


@contextlib.contextmanager
def _greedy():
    """Use the greedy extractor while enumerating the structures to certify."""
    from dew._cache import ALGEBRA

    with ALGEBRA(dataclasses.replace(ALGEBRA.value, checked=False)):
        yield


def _certify_every_structure(declaration, shapes, tiles, walked: tuple[int, ...] = WALKED) -> None:
    """Each structure `declaration`'s forms take over the kernel `tiles` (the forms `walks.derive` binds
    there, one derivation a size class: a tile's skeleton read for each class whose record the walk holds,
    every size of it bound from that record, beside its opaque literals, each tile's class read once,
    `class_of`, `holds`, and every other tile's own), with each pattern of equal extents it takes it at,
    certified at its witness of each of `walked` keys a tile; and its greedy extraction held to the exact
    optimum (the oracle, `exact_oracle`) at the first kernel tile that takes it."""
    structures: dict = {}
    made, at, class_of, holds = walks._binding(declaration, accurate=False, saturation=SATURATION)
    skeleton = functools.cache(lambda tile: laws.skeletons(declaration, shapes(*tile), at))
    read: set = set()
    with _greedy():
        for tile in tiles:
            key = class_of(shapes(*tile))
            grouped = None if key is None else (key, _pattern(tile))
            if grouped in read:
                continue
            structures.setdefault((skeleton(tile), _pattern(tile)), tile)
            if grouped is not None and holds(key):
                read.add(grouped)
        witnesses = [witness(skeleton, tile, found, keys) for (found, _), tile in structures.items()
                     for keys in walked]
    for tile in structures.values():
        at(shapes(*tile))
    with _greedy():
        for tile in witnesses:
            laws.certified(declaration, shapes(*tile), made)


@pytest.mark.parametrize("name", list(recurrence_algebra.TILES))
def test_every_structure_of_the_recurrence_s_tiles_is_certified(name):
    declaration, shapes = _recurrence(name)
    chunks = (16, 32, 64)
    _certify_every_structure(declaration, shapes, tuple((rows, columns, 0) for rows, columns in
                                                        itertools.product(chunks, chunks)))


def _biased(start: int):
    """Attention plus a bias wider than the values by one, sliced from `start`: a form over an operand the
    walk does not read, its window's place a parameter."""
    def attention(logits, values, bias):
        p = jnp.exp(logits - jnp.max(logits, axis=-1)[:, None])
        return (p @ values) / jnp.sum(p, axis=-1)[:, None] + bias[:, start:start + values.shape[1]]

    declaration = derive.Reduction(attention, {"logits": ("rows", "keys"), "values": ("keys", "width"),
                                               "bias": ("rows", "wide")}, walked="keys", exponent="e")

    def shapes(rows, keys, width):
        return {"logits": ((rows, keys), jnp.float32), "values": ((keys, width), jnp.float32),
                "bias": ((rows, width + 1), jnp.float32)}

    return declaration, shapes


def test_a_step_lawful_at_two_keys_a_tile_alone_is_refused_at_three():
    """A sum's walk whose step reduces each tile by its maximum plus its minimum, its sum at two keys a tile
    and at no more, is refused at its witness of three keys (row 3518)."""
    declaration = derive.Reduction(lambda values: jnp.sum(values, axis=0), {"values": ("keys", "width")},
                                   walked="keys", exponent="e")
    forms = walks.derive(declaration, accurate=False, saturation=SATURATION)

    def two_only(state, tiles):
        return (state[0] + jnp.max(tiles["values"], axis=0) + jnp.min(tiles["values"], axis=0),)

    def certified(keys):
        return laws.certify(init=forms.init, step=two_only, merge=forms.merge, finish=forms.finish,
                            declared=declaration.function, shapes={"values": ((keys, 2), jnp.float32)},
                            walked={"values": 0})

    certified(min(WALKED))
    with pytest.raises(laws.Unlawful):
        certified(max(WALKED))


@jax.custom_jvp
def _scaled(bias, scale):
    return bias * scale


@_scaled.defjvp
def _scaled_jvp(primals, tangents):
    (bias, scale), (dbias, dscale) = primals, tangents
    return _scaled(bias, scale), dbias * scale + bias * dscale


def test_forms_whose_window_or_opaque_literal_differs_share_no_structure():
    """Two declarations slicing an operand one place apart take two structures at a kernel's tile (a window's
    place is no shape's, `laws.SHAPES`); and a declaration adding a bias through a custom JVP's equation
    whose literal scale changes with the tile's width takes two, an opaque equation's literal its own slot's,
    so the small tile's certificate is not the kernel tile's, and two kernel tiles of one class whose literal
    differs are read apart (`class_of`)."""
    (first, sliced), (second, _) = _biased(0), _biased(1)
    assert laws.skeletons(first, sliced(64, 64, 128)) != laws.skeletons(second, sliced(64, 64, 128))

    def declared(threshold: int):
        def function(logits, values, bias):
            p = jnp.exp(logits - jnp.max(logits, axis=-1)[:, None])
            scale = jnp.float32(2 if values.shape[-1] > threshold else 1)
            return (p @ values) / jnp.sum(p, axis=-1)[:, None] + _scaled(bias, scale)

        return derive.Reduction(function, {"logits": ("rows", "keys"), "values": ("keys", "width"),
                                           "bias": ()}, walked="keys", exponent="e")

    def shapes(rows, keys, width):
        return {"logits": ((rows, keys), jnp.float32), "values": ((keys, width), jnp.float32),
                "bias": ((), jnp.float32)}

    assert laws.skeletons(declared(4), shapes(3, 2, 4)) != laws.skeletons(declared(4), shapes(64, 32, 128))

    def barred(logits, values, bias):
        p = jnp.exp(logits - jnp.max(logits, axis=-1)[:, None])
        held, scale = jax.lax.optimization_barrier((bias, jnp.float32(2 if values.shape[-1] > 64 else 1)))
        return (p @ values) / jnp.sum(p, axis=-1)[:, None] + held * scale

    _, at, class_of, holds = walks._binding(derive.Reduction(barred, {"logits": ("rows", "keys"),
                                                              "values": ("keys", "width"), "bias": ()},
                                                     walked="keys", exponent="e"),
                                    accurate=False, saturation=SATURATION)
    tiles = [shapes(16, 32, width) for width in (64, 128)]
    for tile in tiles:
        at(tile)
    narrow, wide = map(class_of, tiles)
    assert narrow is not None and wide is not None and holds(narrow) and holds(wide)
    assert narrow[0] == wide[0] and narrow[1] != wide[1]


def test_the_oracle_proves_an_extremum_one_argument_of_which_dominates_another():
    """`max(exp(x), 0)` is `exp(x)` over the reals though an order of its arguments no real value takes leaves
    a residue (SymPy drops the dominated `0`); `max(x, 0)` against `x` is refuted."""
    from sympy.core.symbol import Symbol
    from sympy.functions.elementary.exponential import exp
    from sympy.functions.elementary.miscellaneous import Max

    x = Symbol("x", real=True)
    laws._equal("a dominated argument", np.asarray(laws._extremum(Max, exp(x), 0), object),
                np.asarray(exp(x), object))
    with pytest.raises(laws.Unlawful):
        laws._equal("an undominated argument", np.asarray(laws._extremum(Max, x, 0), object),
                    np.asarray(x, object))
