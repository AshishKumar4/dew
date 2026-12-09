"""The laws of every form a shipped declaration's derivation emits at a device's kernel tiles, certified
(`algebra_laws`, docs/design/algebra.md §6.9). The mainloops' tile search spaces on each device whose issuers
name families of their own (`DEVICES`) lie in `ROWS`, `KEYS` and `WIDTHS`. Over them each declaration's forms
take a few distinct structures (`laws.skeletons`: extraction is priced, so a tile's extents can choose
another form), and each is certified at a small tile of the same structure (`witness`), proven over the
reals. A witness keeps every axis past one and its extents equal and unequal as the kernel tile's are, so a
form that confuses two axes of one extent shows it in its values (the keys-first forward's broadcast did, at
square tiles alone). The proofs are reduced-tile proofs, shared by the kernel tiles of their structure
(`algebra_laws`)."""

import collections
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
"""A kernel tile's extents: its queries, its keys (the walked axis) and its head widths, each mainloop's
(`test_every_mainloop_s_tiles_lie_in_the_kernel_extents`)."""

DEVICES = ("sm80", "sm90", "sm100", "sm120", "v5e", "v6e")
"""The devices whose issuers name the Mosaic mainloop's families (`targets.architecture`): an A100's mma.sync
(an sm86's and an sm89's alike), an H100's wgmma (and its fed mma.sync), a B200's tcgen05 rows and chunks (a
B300's alike), an RTX PRO 6000's mma.sync, and a TPU core's MXU."""
DTYPES = (jnp.bfloat16, jnp.float16, jnp.float32)


def test_every_mainloop_s_tiles_lie_in_the_kernel_extents():
    """No mainloop emits a forward tile outside `ROWS`, `KEYS` and `WIDTHS` (`emitted`'s, at every dtype)."""
    for dtype in DTYPES:
        outside = [tile for tile in emitted(dtype)
                   if tile[0] not in ROWS or tile[1] not in KEYS or tile[2] not in WIDTHS]
        assert not outside, (jnp.dtype(dtype).name, outside)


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


def _cotangents(keys_first: bool, dropped: bool, masked: bool):
    tile = ("keys", "rows") if keys_first else ("rows", "keys")
    axes = {"logits": tile, "products": tile, "peak": ("rows",), "total": ("rows",), "anchor": ("rows",),
            "delta": ("rows",), **({"keep": tile} if dropped else {}), **({"seen": tile} if masked else {})}
    declared = functools.partial(attention_backward_algebra.softmax_cotangents, keys_first=keys_first)
    declaration = derive.Reduction(declared, axes, walked="keys", exponent="e")

    def shapes(rows, keys, width):
        del width
        extents = {"rows": rows, "keys": keys}
        return {name: (tuple(extents[axis] for axis in named), jnp.bool_ if name == "seen" else jnp.float32)
                for name, named in axes.items()}

    return declaration, shapes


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


def witness(declaration, shapes, kernel_tile: tuple[int, int, int], found: tuple, walked: int = 2,
            classes: collections.OrderedDict | None = None) -> tuple[int, int, int]:
    """The smallest tile of `walked` keys whose extents are equal and unequal as the kernel tile's are (an
    unused axis, 0, apart) and whose forms' structure is `found`, the kernel tile's (the declaration's size
    classes held in `classes`, `laws.skeletons`)."""
    for rows, keys, width in small(walked):
        tile = (rows, keys, width if kernel_tile[2] else 0)
        if (_pattern(tile) == _pattern(kernel_tile)
                and laws.skeletons(declaration, shapes(*tile), classes) == found):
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
    forms are the greedy extraction's it holds: the witnesses, no kernel's tiles, derived greedily alone.
    Each tile's forms are the ones `walks.derive` binds there, one derivation a size class of the
    declaration's (`laws.skeletons`)."""
    structures: dict = {}
    classes: collections.OrderedDict = collections.OrderedDict()
    with _greedy():
        for tile in tiles:
            structure = laws.skeletons(declaration, shapes(*tile), classes)
            structures.setdefault((structure, _pattern(tile)), tile)
        witnesses = [witness(declaration, shapes, tile, found, keys, classes)
                     for (found, _), tile in structures.items() for keys in walked]
    for tile in structures.values():
        laws.skeletons(declaration, shapes(*tile), classes)
    with _greedy():
        for tile in witnesses:
            laws.certified(declaration, shapes(*tile))


@functools.cache
def emitted(dtype) -> tuple[tuple[int, int, int], ...]:
    """The forward's tiles a mainloop emits at `dtype`, each `(rows, keys, width)` its declaration's forms
    walk: the Pallas-Triton mainloop's (its extents along its queries and keys, the plain-JAX mainloop's
    `BLOCK` among them, each head width's power of two), the Mosaic mainloop's on each of `DEVICES`
    (`mosaic_tiles`) and the decode loop's (`decode_tiles`)."""
    widths = {template.power_of_two(width) for width in range(1, 257)}
    found = set(itertools.product(attention_triton.EXTENTS, attention_triton.EXTENTS, widths))
    for name in DEVICES:
        found |= mosaic_tiles(name, dtype)
    return tuple(sorted(found | decode_tiles(dtype)))


def mosaic_tiles(name: str, dtype) -> set[tuple[int, int, int]]:
    """The Mosaic forward mainloop's tiles on device `name` at `dtype`: on each family its launch takes
    (`attention_mosaic_program.layouts` of a launch's rows, every issuer's group), a consumer's query block
    (each consumer walks its own; their count multiplies the launch's rows alone): the family's unit (its
    least extent), the issuer's rows a decode step's few rows pad to (`few_rows`), twice the unit where a
    register-budgeted family widens its tile, every extent where registers bound none (a TPU core's), the
    issuer's rows where a family places its products on a role (tcgen05's rows); its walked keys
    (`walked_extents`, a parted fp32 head's too); each head width's staging (`_width`) and its column-split
    launches' shares of it (`_column_blocks_of`)."""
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
    """The decode loop's tiles at `dtype` (`decode_attention.step_keys`): its packed queries, each power of
    two head width from 16, and a step's keys: a compensated walk's one chain where it compensates, else
    any whole `BLOCK`s up to those a step's bytes hold (the most that divide its cache)."""
    tiles = set()
    for width in {template.power_of_two(width) for width in range(16, 257)}:
        most = decode_attention.step_keys(dtype, width)
        steps = ((most,) if attention_algebra.compensates(dtype)
                 else range(decode_attention.BLOCK, most + 1, decode_attention.BLOCK))
        tiles |= {(decode_attention.QUERIES, keys, width) for keys in steps}
    return tiles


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


@pytest.mark.shards(units=60, per_task=6)
def test_every_structure_of_the_forward_is_certified():
    """The forward's softmax walk (`attention_algebra.declaration`), in either base, queries or keys first,
    over its formed logits or its raw products and each regime of their factor, at every dtype, each case a
    unit: its structures over the kernel tiles found once, each certified at every walked extent (`WALKED`),
    two declarations' three dtypes a map task, which proves each one's shared laws once and pays a task's
    start (its imports, the code's digest) once for six units."""
    def certify(base2, keys_first, factor, dtype):
        _certify_every_structure(*_forward(base2, keys_first, dtype, factor), emitted(dtype))

    _certified_in_shards("the forward's structures", FORWARD_CASES, 60, certify)


@pytest.mark.shards(units=120, per_task=12)
def test_every_structure_of_the_backward_is_certified():
    """The backward (`attention_backward_algebra.backward_declaration`) at the scale of each head width,
    walked over keys or queries, hooked and dropping or not, at every dtype: four widths' three dtypes a map
    task, a task's start paid once for twelve units. At the tiles the mainloops that take its forms
    (`derived_backward`, through `attention_program`'s sums) walk: the Pallas-Triton mainloop's extents along
    its queries and its keys (`attention_triton.EXTENTS`), the plain-JAX mainloop's `BLOCK` among them; the
    Mosaic backward issues its own sums (`attention_mosaic_dq`)."""
    def certify(walked, hooked, dropped, width, dtype):
        declaration, shapes = _backward(walked, hooked, dropped, dtype, width)
        extents = attention_triton.EXTENTS
        tiles = tuple((rows, keys, width) for rows, keys in itertools.product(extents, extents))
        _certify_every_structure(declaration, shapes, tiles)

    _certified_in_shards("the backward's structures", BACKWARD_CASES, 120, certify)


@pytest.mark.parametrize(("keys_first", "dropped", "masked"),
                         list(itertools.product((False, True), repeat=3)), ids=lambda value: str(value))
def test_every_structure_of_the_backward_tile_is_certified(keys_first, dropped, masked):
    """The backward tile's softmax algebra (`attention_backward_algebra.softmax_cotangents`)."""
    declaration, shapes = _cotangents(keys_first, dropped, masked)
    _certify_every_structure(declaration, shapes, tuple((rows, keys, 0) for rows, keys in
                                                        itertools.product(ROWS, KEYS)))


@pytest.mark.parametrize("name", list(recurrence_algebra.TILES))
def test_every_structure_of_the_recurrence_s_tiles_is_certified(name):
    """The recurrence's tile declarations (`recurrence_algebra.TILES`), at its chunks' extents."""
    declaration, shapes = _recurrence(name)
    chunks = (16, 32, 64)
    _certify_every_structure(declaration, shapes, tuple((rows, columns, 0) for rows, columns in
                                                        itertools.product(chunks, chunks)))


def test_a_form_that_breaks_a_law_is_refused():
    """The certifier refuses forms that break a law: a forward whose merge keeps its first state whatever
    the second holds breaks the identity (a merge of the empty state and a state is the state)."""
    declaration, shapes = _forward(base2=False, keys_first=False, dtype=jnp.float32)
    forms = walks.derive(declaration, accurate=False, saturation=SATURATION)

    def kept(a, b, operands=None, *, shapes):
        del b, operands, shapes
        return a

    with pytest.raises(laws.Unlawful) as raised:
        laws.certify(init=forms.init, step=forms.step, merge=kept, finish=forms.finish,
                     declared=declaration.function, shapes=shapes(3, 2, 4), walked={"logits": 1, "values": 0})
    assert raised.value.law == "identity"


def test_a_step_lawful_at_two_keys_a_tile_alone_is_refused_at_three():
    """A sum's walk whose step reduces each tile by its maximum plus its minimum, its sum at two keys a tile
    and at no more, is refused by its certificate at its witness of three keys (`WALKED`), which a law proven
    at two would share with a kernel's tile (row 3518)."""
    def summed(values):
        return jnp.sum(values, axis=0)

    declaration = derive.Reduction(summed, {"values": ("keys", "width")}, walked="keys", exponent="e")
    forms = walks.derive(declaration, accurate=False, saturation=SATURATION)

    def two_only(state, tiles):
        values = tiles["values"]
        return (state[0] + jnp.max(values, axis=0) + jnp.min(values, axis=0),)

    def certified(keys):
        return laws.certify(init=forms.init, step=two_only, merge=forms.merge, finish=forms.finish,
                            declared=declaration.function, shapes={"values": ((keys, 2), jnp.float32)},
                            walked={"values": 0})

    certified(min(WALKED))
    with pytest.raises(laws.Unlawful):
        certified(max(WALKED))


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


def test_forms_sliced_at_two_places_share_no_certificate():
    """Two declarations that slice an operand one place apart have forms of two structures at a kernel's
    tile, so neither's certificate is the other's: a window's place is no shape's (`laws.SHAPES`)."""
    (first, shapes), (second, _) = _biased(0), _biased(1)
    assert laws.skeletons(first, shapes(64, 64, 128)) != laws.skeletons(second, shapes(64, 64, 128))


def test_forms_sliced_off_by_one_are_refused():
    """The forms of a declaration that slices one place on, certified against the declaration that slices
    where they should: the declared function's law breaks."""
    (declared, shapes), (shifted, _) = _biased(0), _biased(1)
    forms = walks.derive(shifted, accurate=False, saturation=SATURATION)
    with pytest.raises(laws.Unlawful) as raised:
        laws.certify(init=forms.init, step=forms.step, merge=forms.merge, finish=forms.finish,
                     declared=declared.function, shapes=shapes(3, 2, 4), walked={"logits": 1, "values": 0},
                     mapped=forms.mapped)
    assert raised.value.law == "declared"


def test_forms_whose_output_is_laid_out_otherwise_are_refused():
    """The forward's forms with their output reshaped from rows by width to width by rows, its elements the
    same in the same order: the declared function's law breaks on the output's shape."""
    declaration, shapes = _forward(base2=False, keys_first=False, dtype=jnp.float32)
    forms = walks.derive(declaration, accurate=False, saturation=SATURATION)

    def reshaped(*args, **kwargs):
        output = forms.finish(*args, **kwargs)
        return jnp.reshape(output, output.shape[::-1])

    with pytest.raises(laws.Unlawful) as raised:
        laws.certify(init=forms.init, step=forms.step, merge=forms.merge, finish=reshaped,
                     declared=declaration.function, shapes=shapes(3, 2, 4), walked={"logits": 1, "values": 0},
                     mapped=forms.mapped)

    assert raised.value.law == "declared"


@jax.custom_jvp
def _scaled(bias, scale):
    return bias * scale


@_scaled.defjvp
def _scaled_jvp(primals, tangents):
    (bias, scale), (dbias, dscale) = primals, tangents
    return _scaled(bias, scale), dbias * scale + bias * dscale


def test_forms_whose_opaque_literal_differs_share_no_structure():
    """A declaration adding a bias through an equation outside the language (a custom JVP's) whose literal
    scale changes with the tile's width (1 at a small one, 2 at a kernel's) has two structures: an opaque
    equation's literal is its own slot's, so the small tile's certificate is not the kernel tile's."""
    def function(logits, values, bias):
        p = jnp.exp(logits - jnp.max(logits, axis=-1)[:, None])
        scale = jnp.float32(2 if values.shape[-1] >= 8 else 1)
        return (p @ values) / jnp.sum(p, axis=-1)[:, None] + _scaled(bias, scale)

    declaration = derive.Reduction(function, {"logits": ("rows", "keys"), "values": ("keys", "width"),
                                              "bias": ()}, walked="keys", exponent="e")

    def shapes(rows, keys, width):
        return {"logits": ((rows, keys), jnp.float32), "values": ((keys, width), jnp.float32),
                "bias": ((), jnp.float32)}

    assert laws.skeletons(declaration, shapes(3, 2, 4)) != laws.skeletons(declaration, shapes(64, 32, 128))


def test_the_oracle_proves_an_extremum_one_argument_of_which_dominates_another():
    """The laws oracle's equality (`algebra_laws._equal`) over an extremum as it builds one (`_extremum`,
    every argument kept): `max(exp(x), 0)` is `exp(x)` over the reals, though an order of its arguments no
    real value takes (`exp(x) < 0`) leaves a residue, as SymPy's own evaluation drops the dominated `0`;
    `max(x, 0)` against `x` is refuted."""
    from sympy.core.symbol import Symbol
    from sympy.functions.elementary.exponential import exp
    from sympy.functions.elementary.miscellaneous import Max

    x = Symbol("x", real=True)
    laws._equal("a dominated argument", np.asarray(laws._extremum(Max, exp(x), 0), object),
                np.asarray(exp(x), object))
    with pytest.raises(laws.Unlawful):
        laws._equal("an undominated argument", np.asarray(laws._extremum(Max, x, 0), object),
                    np.asarray(x, object))
