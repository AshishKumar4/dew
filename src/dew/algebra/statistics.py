"""A row's sum of squares of a value a launch forms of its parts, the value written once beside it.

A hyper-connection's write (`hyper_connections.mix_streams`: each stream the comb's mix of the streams plus
its weight of the sublayer's output) makes the streams the next site's mapping reads its statistic of
(`stream_mixes`: each token's streams flattened, widened and squared, summed over every stream and column).
XLA writes the mix's product whole, for its sum with the output alone to read, then that sum and its
squares' row sums in one fusion beside it: the streams read twice and the mix written and read once more
than the statistic needs. One launch (`norm_swiglu.formed_statistics`) forms the streams on its tiles from
what the mix and the sum read (`parted.forming`: a row's parts, a pair of them, a value a part or a row's own
columns), writes them once and sums each row's squares of them as rounded (`written`). The mapping's
product of the same widened row with its learned map (`stream_mixes`' `[mixes, parts * columns]` table,
`_tabled`) runs in that launch too, its sums beside the squares', where the program reads the row nowhere
else: the streams read once, by the collapse that follows.
"""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp
from jax.extend import core as jcore

from dew.algebra import forms, parted
from dew.algebra.fusion import LOWERED_AS_REWRITTEN, Index, Written
from dew.nn.programs import shape_of


def written(index: Index, held: set[int], base) -> list[Written]:
    """Each row sum of squares in `index`'s body (`_summed`) of a value of a row's parts and columns that a
    region `parted` binds makes by a mix of its parts (`parted.Forming.contracts`), none of its equations
    `held`: the value and its rows' sums one launch's, where the program lowers as rewritten
    (`LOWERED_AS_REWRITTEN`: the launch states no derivative of its own) and the launch takes its sides
    (`fusion._held_trace`, a `KernelRefused` keeping the program as written)."""
    from dew.algebra import fusion
    from dew.nn.kernels.selection import KernelRefused

    if not LOWERED_AS_REWRITTEN.get():
        return []
    found = []
    for place, equation in enumerate(index.jaxpr.eqns):
        if place in held or equation.primitive is not jax.lax.reduce_sum_p or (
                region := _summed(index, place, held)) is None:
            continue
        try:
            fusion._held_trace(region, base)
        except KernelRefused:
            continue
        held.update(region.places)
        found.append(region)
    return found


def _summed(index: Index, place: int, held: set[int]) -> Written | None:
    """The reduction at `place` as the launch's (`Written`): a sum over every dimension past a value's rows
    of the squares (`jnp.square`'s, a power of two's or a product of one value with itself) of that value
    widened (`[*rows, parts, columns]` of a narrower float, its parts and columns flattened or not), the value
    formed by a region that mixes its parts; the square kept as written where another reads it; the widened
    row's product with a table run beside it where that alone reads the row too (`_tabled`). None where any
    of that fails, or where a reader of what it makes comes before every value it reads is made."""
    jaxpr = index.jaxpr
    summed = jaxpr.eqns[place]
    square = _producer(index, summed.invars[0])
    if square is None or not _squares(jaxpr.eqns[square]):
        return None
    widened = _producer(index, jaxpr.eqns[square].invars[0])
    if widened is None or jaxpr.eqns[widened].primitive is not jax.lax.convert_element_type_p:
        return None
    value = jaxpr.eqns[widened].invars[0]
    flattened = _producer(index, value)
    if flattened is None or jaxpr.eqns[flattened].primitive is not jax.lax.reshape_p:
        flattened = None
    elif jaxpr.eqns[flattened].params.get("dimensions") is not None:
        # A reshape transposing first (`dimensions`) lays another row's values in each row's place.
        return None
    else:
        value = jaxpr.eqns[flattened].invars[0]
    shape, wide = shape_of(value), shape_of(summed.invars[0])
    if not isinstance(value, jcore.Var) or len(shape) < 3 or not _narrower(value, summed.invars[0]):
        return None
    rows, (parts, columns) = len(shape) - 2, shape[-2:]
    if (wide[:rows] != shape[:rows] or math.prod(wide[rows:]) != parts * columns
            or tuple(sorted(summed.params["axes"])) != tuple(range(rows, len(wide)))):
        return None
    formed = parted.forming(index, value, set(), rows, parts, columns, held, written=True)
    from dew.algebra import shards

    if formed is None or not formed.contracts(jaxpr) or (split := shards.value_split(value, rows)) is None:
        return None
    squared = jaxpr.eqns[square].outvars[0]
    alone = squared not in index.escaping and index.readers.get(squared, set()) == {place}
    tabled = _tabled(index, widened, square, held, (*shape[:rows], parts * columns))
    product, table, laid = (None, None, None) if tabled is None else tabled
    places = tuple(sorted({*formed.places, place, *((square,) if alone else ()),
                           *(step for step in (product, laid) if step is not None)}))
    outputs = (value, summed.outvars[0], *(() if product is None else jaxpr.eqns[product].outvars))
    inputs = (*formed.sides, *(() if table is None else (table,)))
    at = max((index.producer[var] + 1 for var in inputs if var in index.producer), default=0)
    if any(reader < at for var in outputs for reader in index.readers.get(var, ()) if reader not in places):
        return None
    call = functools.partial(_call, formed, forms.aval(value).dtype, split,
                             None if product is None else jaxpr.eqns[product], laid is not None)
    # Its identity: the forming region and the statistic's whole chain over the region's sides, the value's
    # widening (and its flattening) kept as written where another reads it.
    chain = {*formed.places,
             *(step for step in (flattened, widened, square, place, product, laid)
               if step is not None)}
    return Written(places, inputs, outputs, at, call,
                   ("statistics", index.structure(inputs, tuple(sorted(chain)), outputs)))


def _tabled(index: Index, widened: int, square: int, held: set[int],
            flat: tuple[int, ...]) -> tuple[int, jcore.Var, int | None] | None:
    """The product of the widened row (`widened`'s, the streams flattened `flat`: `[*rows, parts * columns]`)
    with a table (`stream_mixes`' learned map, `[parts * columns, mixes]` as the product reads it) the launch
    runs beside the squares: a float32 product over the row's whole width of no batch, each of its products
    whole (`precision.exact_products`: a TF32 product's table rounded first, which the launch multiplies
    whole), its row read by it and the square alone; its
    place, its table, and the place of the transpose the product alone reads it through where it does
    (`stream_mixes`' `fn.T`, traced after the row's statistic): the region's too, its table the map itself,
    laid `[mixes, parts * columns]` as the launch takes it, which no transpose then precedes. None where the
    row has no such reader."""
    jaxpr = index.jaxpr
    row = jaxpr.eqns[widened].outvars[0]
    readers = index.readers.get(row, set()) - {square}
    if len(readers) != 1 or row in index.escaping:
        return None
    (at,) = readers
    equation = jaxpr.eqns[at]
    if at in held or equation.primitive is not jax.lax.dot_general_p or equation.invars[0] is not row:
        return None
    from dew.nn.precision import exact_products

    (contracted, taken), batches = equation.params["dimension_numbers"]
    table = equation.invars[1]
    held_shape, laid_shape = shape_of(row), shape_of(table)
    if (any(batches) or held_shape != flat or tuple(contracted) != (len(flat) - 1,) or tuple(taken) != (0,)
            or len(laid_shape) != 2 or laid_shape[0] != flat[-1]
            or shape_of(equation.outvars[0]) != (*flat[:-1], laid_shape[1])
            or not isinstance(table, jcore.Var) or forms.aval(equation.outvars[0]).dtype != jnp.float32
            or forms.aval(table).dtype != jnp.float32
            or not exact_products(equation.params.get("precision"), jnp.dtype(jnp.float32))):
        return None
    laid = _producer(index, table)
    if (laid is not None and laid not in held and jaxpr.eqns[laid].primitive is jax.lax.transpose_p
            and tuple(jaxpr.eqns[laid].params["permutation"]) == (1, 0)
            and table not in index.escaping and index.readers.get(table, set()) == {at}
            and isinstance(mapped := jaxpr.eqns[laid].invars[0], jcore.Var)):
        return at, mapped, laid
    return at, table, None


def _producer(index: Index, atom) -> int | None:
    return index.producer.get(atom) if isinstance(atom, jcore.Var) else None


def _squares(equation: jcore.JaxprEqn) -> bool:
    """Whether `equation` squares its operand: `jnp.square`, a power of two, or a product of it with
    itself (`precision.rms_statistics`' under a mark)."""
    if equation.primitive is jax.lax.square_p:
        return True
    if equation.primitive is jax.lax.integer_pow_p:
        return equation.params["y"] == 2
    return equation.primitive is jax.lax.mul_p and equation.invars[0] is equation.invars[1]


def _narrower(value: jcore.Var, widened) -> bool:
    """Whether `value` is a float narrower than its widened form, which squares and sums each element of it
    exactly as the launch reads it (a bf16 stream in fp32)."""
    narrow, wide = forms.aval(value).dtype, forms.aval(widened).dtype
    return (jnp.issubdtype(narrow, jnp.floating) and wide == jnp.float32
            and jnp.finfo(narrow).bits < jnp.finfo(wide).bits)


def _call(formed: parted.Forming, dtype, split: jax.sharding.PartitionSpec,
          product: jcore.JaxprEqn | None, major: bool, *values):
    """The launch over the region's sides (`values`, the table its `product` reads last where it runs one,
    laid `[mixes, parts * columns]` where `major`, else as the product reads it),
    on each device's own rows where `split` splits them (`shards.value_split`, `sharding.on_shards`), the
    table whole on each, else over them whole, each side read by the axes it follows
    (`parted.Forming.laid`): the value and its rows' sums of squares, then the product's sums, its table
    `[mixes, parts * columns]` as `norm_swiglu.formed_statistics` takes it."""
    from dew.nn.kernels import norm_swiglu
    from dew.nn.kernels.templates.hooks import Hook

    sides = values if product is None else values[:-1]

    def launched(*own):
        hook = Hook(formed.program, formed.laid(own[:len(sides)]))
        if product is None:
            return norm_swiglu.formed_statistics(hook, dtype=dtype)
        return norm_swiglu.formed_statistics(hook, dtype=dtype, table=own[-1] if major else own[-1].T)

    if not split:
        return launched(*values)
    from dew.nn.sharding import on_shards

    # Each output led by the rows, as `split` places them; the table whole on every shard.
    return on_shards(launched, split, values, whole=() if product is None else (len(sides),),
                     out_specs=(split,) * (2 if product is None else 3))
