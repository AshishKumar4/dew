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
from dew.nn.kernels import decode_attention, recurrence_algebra
from dew.nn.kernels.templates import (
    attention as template,
    attention_algebra,
    attention_backward_algebra,
    attention_mosaic_derivation,
    attention_mosaic_program,
    attention_triton,
)

ROWS, KEYS = (16, 32, 48, 64, 128, 256), (16, 32, 64, 96, 128, 160, 192, 224, 256)
WIDTHS = (16, 32, 64, 128, 256)
# The devices whose issuers name the Mosaic mainloop's families (`targets.architecture`).
DEVICES = ("sm80", "sm90", "sm100", "sm120", "v5e", "v6e")
DTYPES = (jnp.bfloat16, jnp.float16, jnp.float32)


def test_every_mainloop_s_tiles_lie_in_the_kernel_extents():
    for dtype in DTYPES:
        outside = [tile for tile in emitted(dtype)
                   if tile[0] not in ROWS or tile[1] not in KEYS or tile[2] not in WIDTHS]
        assert not outside, (jnp.dtype(dtype).name, outside)


def _tiles(declaration, dtype=jnp.float32):
    def shapes(rows, keys, width):
        sizes = {"rows": rows, "keys": keys, "columns": keys, "width": width, "values": width}
        types = dict.fromkeys(("q", "k", "values", "dout"), dtype)
        types["seen"] = jnp.bool_
        return {name: (tuple(sizes[axis] for axis in axes), types.get(name, jnp.float32))
                for name, axes in declaration.operands.items()}

    return declaration, shapes


def _forward(base2: bool, keys_first: bool, dtype, factor: float | None = None):
    return _tiles(attention_algebra.declaration(base2=base2, keys_first=keys_first, factor=factor), dtype)


# The forward's logits as the mainloop gives them: formed (None, under a hook), or raw products and their
# factor (`Forward.factor`): one, a power of two, and a scale times log2(e) folded.
FACTORS = (None, 1.0, 0.125, float(np.float32(128 ** -0.5 * np.log2(np.e))))


def _backward(walked: str, hooked: bool, dropped: bool, dtype, width: int):
    declared = attention_backward_algebra.backward_declaration(scale=width ** -0.5, walked=walked,
                                                               hooked=hooked, dropped=dropped)

    return _tiles(declared, dtype)


def _cotangents(keys_first: bool, dropped: bool, masked: bool):
    tile = ("keys", "rows") if keys_first else ("rows", "keys")
    axes = {"logits": tile, "products": tile, "peak": ("rows",), "total": ("rows",), "anchor": ("rows",),
            "delta": ("rows",), **({"keep": tile} if dropped else {}), **({"seen": tile} if masked else {})}
    declared = functools.partial(attention_backward_algebra.softmax_cotangents, keys_first=keys_first)
    return _tiles(derive.Reduction(declared, axes, walked="keys"))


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


@functools.cache
def emitted(dtype) -> tuple[tuple[int, int, int], ...]:
    """The forward's tiles `(rows, keys, width)` a mainloop emits at `dtype`: the Pallas-Triton mainloop's
    (the plain-JAX mainloop's `BLOCK` among them), the Mosaic mainloop's on each of `DEVICES` and the decode
    loop's."""
    widths = {template.power_of_two(width) for width in range(1, 257)}
    found = set(itertools.product(attention_triton.EXTENTS, attention_triton.EXTENTS, widths))
    for name in DEVICES:
        found |= mosaic_tiles(name, dtype)
    return tuple(sorted(found | decode_tiles(dtype)))


def mosaic_tiles(name: str, dtype) -> set[tuple[int, int, int]]:
    """The Mosaic forward mainloop's tiles on device `name` at `dtype`: on each family its launch takes, a
    consumer's query block (the family's unit, the issuer's rows a decode step pads to, twice the unit where a
    register-budgeted family widens its tile, every extent where registers bound none, the issuer's rows where
    a family places its products on a role), its walked keys (a parted fp32 head's too), and each head
    width's staging and its column-split launches' shares of it."""
    program = attention_mosaic_program
    found: set[tuple[int, int, int]] = set()
    for family in program.layouts(name, dtype, rows=1):
        extents = program.extents(family, dtype, max(KEYS))
        unit = extents[-1]
        rows = {unit, *(each for each in range(family.rows, family.role_rows, family.rows)
                        if family.specialized(each, family.role_rows) != family)}
        if (family.budgets_registers and (family.shared_consumers == 1 or family.operands_in_registers)
                and 2 * unit in program.extents(family, dtype, 2 * unit)):
            rows.add(2 * unit)
        if not family.budgets_registers:
            rows |= set(extents)
        if family.places_on_role:
            rows.add(family.rows)
        parts = (1, 2) if jnp.dtype(dtype) == jnp.float32 else (1,)
        keys = {each for part in parts
                for each in program.walked_extents(family, dtype, max(KEYS), parts=part)}
        staged = {program._width(width, family, dtype) for width in range(1, 257)}
        # A column-split launch's value tiles (wgmma's, tcgen05's), each a share of its staged width.
        staged |= {each for width in range(1, 257)
                   for each in attention_mosaic_derivation._column_blocks_of(family, dtype, width) if each}
        found |= set(itertools.product(rows, keys, staged))
    return found


def decode_tiles(dtype) -> set[tuple[int, int, int]]:
    """The decode loop's tiles at `dtype`: its packed queries, each power of two head width from 16, and a
    step's keys (whole `BLOCK`s up to a step's bytes)."""
    tiles = set()
    for width in {template.power_of_two(width) for width in range(16, 257)}:
        most = decode_attention.step_keys(dtype, width)
        steps = range(decode_attention.BLOCK, most + 1, decode_attention.BLOCK)
        tiles |= {(decode_attention.QUERIES, keys, width) for keys in steps}
    return tiles


FORWARD_LAWS = tuple(itertools.product((False, True), (False, True), FACTORS))
BACKWARD_LAWS = tuple(itertools.product(("keys", "rows"), (False, True), (False, True)))


@pytest.mark.parametrize(("base2", "keys_first", "factor"), FORWARD_LAWS,
                         ids=[f"{'2' if base2 else 'e'}-{'keys' if keys_first else 'rows'}-{factor}"
                              for base2, keys_first, factor in FORWARD_LAWS])
def test_every_structure_of_the_forward_is_certified(base2, keys_first, factor):
    """The forward's softmax walk in base `base2`, queries or keys first, over formed logits or raw products
    at `factor`, at every dtype over its kernel tiles; the dtypes' forms compute the same reals, so a case
    proves each of its laws once (`algebra_laws._PROVEN`)."""
    for dtype in DTYPES:
        _certify_every_structure(*_forward(base2, keys_first, dtype, factor), emitted(dtype))


@pytest.mark.parametrize(("walked", "hooked", "dropped"), BACKWARD_LAWS,
                         ids=[f"{walked}-{'hooked' if hooked else 'plain'}-{'dropped' if dropped else 'kept'}"
                              for walked, hooked, dropped in BACKWARD_LAWS])
def test_every_structure_of_the_backward_is_certified(walked, hooked, dropped):
    """The backward walked over keys or queries, hooked and dropping or not, at each head width's scale and
    every dtype, at the Pallas-Triton mainloop's tiles (the plain-JAX `BLOCK` among them) that take its forms;
    the Mosaic backward issues its own sums."""
    extents = attention_triton.EXTENTS
    for width, dtype in itertools.product(WIDTHS, DTYPES):
        declaration, shapes = _backward(walked, hooked, dropped, dtype, width)
        tiles = tuple((rows, keys, width) for rows, keys in itertools.product(extents, extents))
        _certify_every_structure(declaration, shapes, tiles)


@pytest.mark.parametrize(("keys_first", "dropped", "masked"),
                         list(itertools.product((False, True), repeat=3)), ids=lambda value: str(value))
def test_every_structure_of_the_backward_tile_is_certified(keys_first, dropped, masked):
    declaration, shapes = _cotangents(keys_first, dropped, masked)
    _certify_every_structure(declaration, shapes, tuple((rows, keys, 0) for rows, keys in
                                                        itertools.product(ROWS, KEYS)))


@pytest.mark.parametrize("name", list(recurrence_algebra.TILES))
def test_every_structure_of_the_recurrence_s_tiles_is_certified(name):
    declaration, shapes = _recurrence(name)
    chunks = (16, 32, 64)
    _certify_every_structure(declaration, shapes, tuple((rows, columns, 0) for rows, columns in
                                                        itertools.product(chunks, chunks)))


def test_a_lagging_maximums_walk_is_lawful_up_to_its_anchor():
    """The forward walked with a lagging maximum (`derive.Reduction.lag`) is certified at a witness tile, its
    states' laws read by what each finishes to (`algebra_laws.certify`'s `anchored`)."""
    declaration, shapes = _forward(base2=True, keys_first=False, dtype=jnp.float32, factor=0.125)
    lagged = dataclasses.replace(declaration, lag=8.0)
    made, *_ = walks._binding(lagged, accurate=False, saturation=SATURATION)
    with _greedy():
        laws.certified(lagged, shapes(2, 3, 2), made)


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


def test_forms_that_break_a_law_are_refused():
    """The certifier refuses a forward whose merge keeps its first state (the identity breaks), forms of a
    declaration that slices one place on certified against the one that slices where they should, and the
    forward's output reshaped from rows by width to width by rows, its elements in the same order (the
    declared function's law breaks for both)."""
    declaration, shapes = _forward(base2=False, keys_first=False, dtype=jnp.float32)
    forward = walks.derive(declaration, accurate=False, saturation=SATURATION)
    (declared, biased), (shifted, _) = _biased(0), _biased(1)
    sliced = walks.derive(shifted, accurate=False, saturation=SATURATION)

    def kept(a, b, operands=None, *, shapes):
        del b, operands, shapes
        return a

    def reshaped(*args, **kwargs):
        output = forward.finish(*args, **kwargs)
        return jnp.reshape(output, output.shape[::-1])

    for law, forms, changed, function, tile in (
            ("identity", forward, {"merge": kept}, declaration.function, shapes),
            ("declared", sliced, {}, declared.function, biased),
            ("declared", forward, {"finish": reshaped}, declaration.function, shapes)):
        parts = {"init": forms.init, "step": forms.step, "merge": forms.merge,
                 "finish": forms.finish, **changed}
        with pytest.raises(laws.Unlawful) as raised:
            laws.certify(**parts, declared=function, shapes=tile(3, 2, 4), walked={"logits": 1, "values": 0},
                         mapped=forms.mapped)
        assert raised.value.law == law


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
