"""The laws of every form a shipped declaration's derivation emits at a GPU's kernel tiles, certified
(`algebra_laws`, docs/design/algebra.md §6.9). The mainloops' tile search spaces for an A100, an H100 and
an RTX PRO 6000 (sm80, sm90, sm120) lie in `ROWS`, `KEYS` and `WIDTHS`. Over them each declaration's forms
take a few distinct structures (`laws.skeletons`: extraction is priced, so a tile's extents can choose
another form), and each is certified at a small tile of the same structure (`witness`), proven over the
reals. A witness keeps every axis past one and its extents equal and unequal as the kernel tile's are, so a
form that confuses two axes of one extent shows it in its values (the keys-first forward's broadcast did, at
square tiles alone). The proofs are reduced-tile proofs, shared by the kernel tiles of their structure
(`algebra_laws`)."""


import contextlib
import dataclasses
import functools
import itertools

import algebra_laws as laws
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from map_judge import sharded

from dew.algebra import derive
from dew.nn.kernels import recurrence_algebra
from dew.nn.kernels.templates import (
    attention as template,
    attention_algebra,
    attention_backward_algebra,
    attention_mosaic_program,
    attention_triton,
    bundles,
)

ROWS, KEYS, WIDTHS = (16, 32, 64, 128), (16, 32, 64, 128, 192, 256), (16, 32, 64, 128, 256)
"""A kernel tile's extents: its queries, its keys (the walked axis) and its head widths, each mainloop's
(`test_every_mainloop_s_tiles_lie_in_the_kernel_extents`)."""


GPUS = ("sm80", "sm90", "sm120")


DTYPES = (jnp.bfloat16, jnp.float16, jnp.float32)


def _forward(base2: bool, keys_first: bool, dtype, factor: float | None = None):
    declared = attention_algebra.declaration(base2=base2, keys_first=keys_first, factor=factor)

    def shapes(rows, keys, width):
        tile = (keys, rows) if keys_first else (rows, keys)
        return {"logits": (tile, jnp.float32), "values": ((keys, width), dtype)}

    return declared, shapes


FACTORS = (None, 1.0, 0.125, float(np.float32(128 ** -0.5 * np.log2(np.e))), -0.125)
"""The forward's logits as the mainloop gives them (`Keys.products`, `logits_of`): its formed logits (None,
under a hook), or its raw products and their factor (`Forward.factor`): one where the accurate form keeps them
raw, a power of two's scale, a scale times log2(e) folded (an fp32's), and a negative scale, whose order no
maximum keeps."""


def _backward(walked: str, hooked: bool, dropped: bool, dtype, width: int):
    declared = attention_backward_algebra.backward_declaration(scale=width ** -0.5, walked=walked,
                                                               hooked=hooked, dropped=dropped)

    def shapes(rows, keys, columns):
        tile = ((rows, keys), jnp.float32)
        given = {"logits": tile, "q": ((rows, columns), dtype), "k": ((keys, columns), dtype),
                 "values": ((keys, columns), dtype), "dout": ((rows, columns), dtype), "seen": ((rows, keys),
                                                                                            jnp.bool_)}
        given |= dict.fromkeys(("peak", "total", "anchor", "delta"), ((rows,), jnp.float32))
        return given | ({"slope": tile} if hooked else {}) | ({"keep": tile} if dropped else {})

    return declared, shapes


def _recurrence(name: str):
    axes = {"products": ("rows", "columns"), "decays": ("rows", "columns"),
            "scales": ("rows",) if name == "pairs" else ("columns",)}
    declaration = derive.Reduction(recurrence_algebra.TILES[name], axes, walked="columns", exponent="e")

    def shapes(rows, columns, width):
        del width
        extents = {"rows": rows, "columns": columns}
        return {name: (tuple(extents[axis] for axis in named), jnp.float32) for name, named in axes.items()}

    return declaration, shapes


def _pattern(tile: tuple[int, ...]) -> tuple[tuple[int, ...], ...]:
    """Which of a tile's axes have equal extents."""
    return tuple(tuple(index for index, other in enumerate(tile) if other == extent) for extent in tile)


WALKED = (2, 3)
"""The walked extents each structure is proven at: two, where a law's maxima compare every key of two tiles,
and three, so a step that holds its laws at two elements a tile and breaks them at more (a sum as its
maximum plus its minimum) shares no kernel's certificate (row 3518)."""


def small(walked: int) -> tuple[tuple[int, int, int], ...]:
    """A witness's candidate tiles at `walked` keys a tile, (rows, keys, width): every other axis past one (an
    axis of one broadcasts as a kept axis does), smallest first."""
    return tuple(sorted(itertools.product((2, 3, 4, 5), (walked,), (2, 3, 4, 5)),
                        key=lambda tile: (sum(tile), tile)))


def witness(declaration, shapes, kernel_tile: tuple[int, int, int], found: tuple,
            walked: int = 2) -> tuple[int, int, int]:
    """The smallest tile of `walked` keys whose extents are equal and unequal as the kernel tile's are (an
    unused axis, 0, apart) and whose forms' structure is `found`, the kernel tile's."""
    for rows, keys, width in small(walked):
        tile = (rows, keys, width if kernel_tile[2] else 0)
        if _pattern(tile) == _pattern(kernel_tile) and laws.skeletons(declaration, shapes(*tile)) == found:
            return tile
    raise AssertionError(f"no small tile takes the structure and the equal extents of {kernel_tile}")


@contextlib.contextmanager
def _greedy():
    """Derivations extracted greedily alone, the extractor's oracle off (`dew._cache.Passes.checked`): the
    forms are the greedy extraction's whether or not the oracle holds it to the exact optimum, which a
    structure's first kernel tile has it do (`_certify_every_structure`). The oracle's exact optimum, a
    HiGHS solve each derivation, took most of a forward case's scan of its kernel tiles."""
    from dew._cache import ALGEBRA

    with ALGEBRA(dataclasses.replace(ALGEBRA.value, checked=False)):
        yield


def _certify_every_structure(declaration, shapes, tiles, walked: tuple[int, ...] = WALKED) -> None:
    """Each distinct structure `declaration`'s forms take over the kernel `tiles`, with each pattern of equal
    extents it takes it at, certified at its witness of each of `walked` keys a tile, and its extraction
    held to the exact optimum at the first kernel tile that takes it (the oracle, `exact_oracle`), whose
    forms are the greedy extraction's it holds: the witnesses, no kernel's tiles, derived greedily alone."""
    structures: dict = {}
    with _greedy():
        for tile in tiles:
            structures.setdefault((laws.skeletons(declaration, shapes(*tile)), _pattern(tile)), tile)
        witnesses = [witness(declaration, shapes, tile, found, keys)
                     for (found, _), tile in structures.items() for keys in walked]
    for tile in structures.values():
        laws.skeletons(declaration, shapes(*tile))
    with _greedy():
        for tile in witnesses:
            laws.certified(declaration, shapes(*tile))


@functools.cache
def emitted(dtype) -> tuple[tuple[int, int, int], ...]:
    """The forward's tiles a mainloop emits at `dtype`: the Pallas-Triton mainloop's (its extents along its
    queries and keys, each head width's power of two) and on every family of each GPU the Mosaic mainloop's
    (its rows, its walked extents, each head width's staging), each within the kernel extents
    (`test_every_mainloop_s_tiles_lie_in_the_kernel_extents`)."""
    widths = {template.power_of_two(width) for width in range(1, 257)}
    found = set(itertools.product(attention_triton.EXTENTS, attention_triton.EXTENTS, widths))
    for name in GPUS:
        for family in bundles.layouts(name, dtype):
            extents = attention_mosaic_program.extents(family, dtype, max(KEYS))
            staged = {attention_mosaic_program._width(width, family, dtype) for width in range(1, 257)}
            found |= set(itertools.product((extents[-1],), extents, staged))
    return tuple(sorted(found))


FORWARD_CASES = tuple(itertools.product((False, True), (False, True), FACTORS, DTYPES))
"""The forward's cases (`test_every_structure_of_the_forward_is_certified`): its base, its order, its
logits' factor and its operands' dtype, the dtypes of one declaration together: their forms compute the same
reals, so a map task of them proves each law once (`algebra_laws._PROVEN`)."""


BACKWARD_CASES = tuple(itertools.product(("keys", "rows"), (False, True), (False, True), WIDTHS, DTYPES))
"""The backward's cases (`test_every_structure_of_the_backward_is_certified`): its walked axis, whether it
is hooked and dropping, its head width and its operands' dtype, the dtypes of one declaration together, as
the forward's are."""


def _certified_in_shards(label: str, cases: tuple, units: int, certify) -> None:
    """Each of `cases` certified (`certify`), the cases the units of armada's map tasks (the test's `shards`
    mark, `units` of them): each map task certifies its cases and records how many (`map_judge`), failing on
    the first that is not lawful, and the judge holds that every case was; run whole, every case in turn. A
    case certifies its structures at their witnesses whatever task it runs in."""
    assert len(cases) == units, "the shards mark counts each case"

    def certified(start: int, stop: int) -> int:
        for case in cases[start:stop]:
            certify(*case)
        return stop - start

    sharded(label, certified, units)


@pytest.mark.shards(units=60, per_task=3)
def test_every_structure_of_the_forward_is_certified():
    """The forward's softmax walk (`attention_algebra.declaration`), in either base, queries or keys first,
    over its formed logits or its raw products and each regime of their factor, at every dtype, each case a
    unit: its structures over the kernel tiles found once, each certified at every walked extent (`WALKED`),
    a declaration's three dtypes a map task, which proves their shared laws once."""
    def certify(base2, keys_first, factor, dtype):
        _certify_every_structure(*_forward(base2, keys_first, dtype, factor), emitted(dtype))

    _certified_in_shards("the forward's structures", FORWARD_CASES, 60, certify)


@pytest.mark.shards(units=120, per_task=6)
def test_every_structure_of_the_backward_is_certified():
    """The backward (`attention_backward_algebra.backward_declaration`) at the scale of each head width,
    walked over keys or queries, hooked and dropping or not, at every dtype: two widths' three dtypes a map
    task."""
    def certify(walked, hooked, dropped, width, dtype):
        declaration, shapes = _backward(walked, hooked, dropped, dtype, width)
        tiles = tuple((rows, keys, width) for rows, keys in itertools.product(ROWS, KEYS))
        _certify_every_structure(declaration, shapes, tiles)

    _certified_in_shards("the backward's structures", BACKWARD_CASES, 120, certify)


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


@jax.custom_jvp
def _scaled(bias, scale):
    return bias * scale
