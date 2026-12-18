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

The mapping's reverse (`_reversed`) XLA writes as the widened row's cotangent, `[*rows, parts * columns]` in
fp32 (its cotangent's product with the map plus its norm's term in the row), then reads the row again for
the map's gradient: one launch (`stream_map.mixes_reverse`) walks the streams once for both, the row's
cotangent rounded once to the streams' dtype as the program rounds it.
"""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp
import numpy as np
from jax._src import ad_util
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
        recognized = (_summed if equation.primitive is jax.lax.reduce_sum_p
                      else _reversed if equation.primitive is jax.lax.dot_general_p else None)
        if place in held or recognized is None or (region := recognized(index, place, held)) is None:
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
    else:
        value = jaxpr.eqns[flattened].invars[0]
    shape, wide = shape_of(value), shape_of(summed.invars[0])
    if not isinstance(value, jcore.Var) or len(shape) < 3 or not _narrower(value, summed.invars[0]):
        return None
    rows, (parts, columns) = len(shape) - 2, shape[-2:]
    if (flattened is not None and not _flattens_rows(jaxpr.eqns[flattened], rows)) or (
            wide[:rows] != shape[:rows] or math.prod(wide[rows:]) != parts * columns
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
    (contracted, taken), batches = equation.params["dimension_numbers"]
    table = equation.invars[1]
    held_shape, laid_shape = shape_of(row), shape_of(table)
    if (any(batches) or held_shape != flat or tuple(contracted) != (len(flat) - 1,) or tuple(taken) != (0,)
            or len(laid_shape) != 2 or laid_shape[0] != flat[-1]
            or shape_of(equation.outvars[0]) != (*flat[:-1], laid_shape[1])
            or not isinstance(table, jcore.Var) or not _whole_fp32(equation)):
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


def _flattens_rows(equation: jcore.JaxprEqn, rows: int) -> bool:
    """Whether a reshape (`equation`) lays a value's `[*rows, parts, columns]` as its rows' `[*rows, parts *
    columns]`, parts-major, or that row back: no `dimensions` (a reshape transposing first lays another
    row's values, or another feature's, in each one's place), the rows kept."""
    if equation.primitive is not jax.lax.reshape_p or equation.params.get("dimensions") is not None:
        return False
    held, laid = shape_of(equation.invars[0]), shape_of(equation.outvars[0])
    parted, flat = (held, laid) if len(held) > len(laid) else (laid, held)
    return (len(parted) == rows + 2 and len(flat) == rows + 1 and parted[:rows] == flat[:rows]
            and math.prod(parted[rows:]) == flat[rows])


def _only_reader(index: Index, var) -> int | None:
    """The one equation reading `var`, where the program returns it nowhere and nothing else reads it."""
    readers = index.readers.get(var, set())
    if not isinstance(var, jcore.Var) or var in index.escaping or len(readers) != 1:
        return None
    (at,) = readers
    return at


def _scaled_by(index: Index, value, held: set[int]) -> tuple[jcore.Var, float, jcore.Var, list[int]] | None:
    """`value` as a row's vector times a constant times a widened row (`vector * c * row`, as JAX transposes
    a norm's mean square of it): the vector of the rows, the constant, the row and the places of the
    equations making it that read nothing else; None where it is no such product (`_reversed`)."""
    jaxpr = index.jaxpr
    at = _producer(index, value)
    if at is None or at in held or jaxpr.eqns[at].primitive is not jax.lax.mul_p:
        return None
    places, scale, vector, row = [at], 1.0, None, None
    for operand in jaxpr.eqns[at].invars:
        made = _producer(index, operand)
        if made is None or not isinstance(operand, jcore.Var):
            row = operand if isinstance(operand, jcore.Var) else row
            continue
        equation, alone = jaxpr.eqns[made], made not in held and _only_reader(index, operand) == at
        constant = next((each for each in equation.invars if isinstance(each, jcore.Literal)
                         and np.ndim(each.val) == 0), None)
        if equation.primitive is jax.lax.broadcast_in_dim_p and isinstance(equation.invars[0], jcore.Var):
            # A row's value spread along its own row alone: its dimensions the leading ones, in order.
            spread = shape_of(equation.invars[0])
            if (tuple(equation.params["broadcast_dimensions"]) != tuple(range(len(spread)))
                    or shape_of(operand)[:len(spread)] != spread):
                return None
            vector = equation.invars[0]
        elif equation.primitive is jax.lax.mul_p and constant is not None:
            scale *= float(constant.val)
            row = next(each for each in equation.invars if each is not constant)
        else:
            row = operand
            continue
        if alone:
            places.append(made)
    if vector is None or not isinstance(row, jcore.Var):
        return None
    return vector, scale, row, places


def _reversed(index: Index, place: int, held: set[int]) -> Written | None:
    """The reverse of the next site's map of a widened row at `place` (`stream_mixes`' as JAX transposes
    it): its cotangent `scaled @ table` (`[*rows, mixes]` against `[mixes, parts * columns]`, the table as
    the product reads it: the forward's `fn.T`, which the launch takes laid back) plus a row's vector times
    the widened row (its norm's term), rounded to the
    streams' dtype and laid `[*rows, parts, columns]`, beside the map's gradient `scaled.T @ row` summed over
    the rows (and any transposes of it), one launch (`stream_map.mixes_reverse`); None where any of that
    fails."""
    jaxpr = index.jaxpr
    product = jaxpr.eqns[place]
    scaled, laid = product.invars
    (contracted, taken), batches = product.params["dimension_numbers"]
    rows = len(shape_of(scaled)) - 1
    # The table `[mixes, parts * columns]`, or its transpose (`flipped`), which the forward product reads.
    flipped = tuple(taken) == (1,)
    if (any(batches) or tuple(contracted) != (rows,) or tuple(taken) not in ((0,), (1,))
            or len(shape_of(laid)) != 2 or not isinstance(scaled, jcore.Var)
            or not isinstance(laid, jcore.Var) or not _whole_fp32(product)):
        return None
    summed = _only_reader(index, product.outvars[0])
    if summed is None or summed in held or jaxpr.eqns[summed].primitive not in _ADDS:
        return None
    # The product beside another term, once (`y + y` reads it twice, one reader all the same).
    first, second = jaxpr.eqns[summed].invars
    if (first is product.outvars[0]) == (second is product.outvars[0]):
        return None
    term = second if first is product.outvars[0] else first
    rounded = _only_reader(index, jaxpr.eqns[summed].outvars[0])
    if rounded is None or jaxpr.eqns[rounded].primitive is not jax.lax.convert_element_type_p:
        return None
    laid_out = _only_reader(index, jaxpr.eqns[rounded].outvars[0])
    if (laid_out is None or not _flattens_rows(jaxpr.eqns[laid_out], rows)
            or (found := _scaled_by(index, term, held)) is None):
        return None
    vector, scale, row, made = found
    widened = _producer(index, row)
    flattened = None if widened is None else _producer(index, jaxpr.eqns[widened].invars[0])
    if (widened is None or flattened is None
            or jaxpr.eqns[widened].primitive is not jax.lax.convert_element_type_p
            or not _flattens_rows(jaxpr.eqns[flattened], rows)):
        return None
    streams, out = jaxpr.eqns[flattened].invars[0], jaxpr.eqns[laid_out].outvars[0]
    held_shape, wide = shape_of(streams), shape_of(laid)[0 if flipped else 1]
    if (not isinstance(streams, jcore.Var) or held_shape != shape_of(out) or len(held_shape) != rows + 2
            or forms.aval(streams).dtype != forms.aval(out).dtype or shape_of(vector) != held_shape[:rows]
            or math.prod(held_shape[rows:]) != wide):
        return None
    from dew.algebra import shards

    # The kernel places the launch by the streams' own type where every axis splitting values automatically
    # is Explicit (each device's rows whole however the type splits them, a replicated stream's too); under
    # an Auto axis, which no type states, by the rows' split the program's layout gives (`value_split`).
    typed = _placed_by_type(streams)
    if (split := None if typed else shards.value_split(streams, rows)) is None and not typed:
        return None
    gradient = _gradient(index, scaled, row, rows, held)
    places = tuple(sorted({place, summed, rounded, laid_out, *made,
                           *(() if gradient is None else gradient[0])}))
    outputs = (out, *(() if gradient is None else (gradient[1],)))
    # The widened row too, which the region's equations read and its launch reads none of (it walks the
    # streams themselves).
    inputs = (streams, scaled, vector, laid, row)
    at = max((index.producer[var] + 1 for var in inputs if var in index.producer), default=0)
    if any(reader < at for var in outputs for reader in index.readers.get(var, ()) if reader not in places):
        return None
    call = functools.partial(_reverse_call, scale, forms.aval(out).dtype, split, flipped,
                             None if gradient is None else gradient[2])
    return Written(places, inputs, outputs, at, call,
                   ("mixes reverse", scale, flipped, index.structure(inputs, places, outputs)))


def _placed_by_type(value: jcore.Var) -> bool:
    """Whether every axis of `value`'s mesh splitting values automatically (`sharding.automatic_axes`) is
    Explicit, so its type states how they place it (`placement.explicit_axes`)."""
    from dew.distributed.placement import explicit_axes
    from dew.nn.sharding import automatic_axes

    with forms.meshed((value,)):
        return set(automatic_axes()) <= set(explicit_axes(jax.sharding.get_abstract_mesh()))


def _whole_fp32(product: jcore.JaxprEqn) -> bool:
    """Whether a product (`dot_general`) of fp32 operands and result multiplies them whole, as the reverse's
    launch does (`precision.exact_products`: no TF32 or bf16 parts its program states)."""
    from dew.nn.precision import exact_products

    f32 = jnp.dtype(jnp.float32)
    return (all(forms.aval(var).dtype == f32 for var in (*product.invars, *product.outvars))
            and exact_products(product.params.get("precision"), f32))


_ADDS = (jax.lax.add_p, ad_util.add_jaxvals_p)
"""The sums a reverse's two terms take: an add, or JAX's own of two cotangents (`add_any`)."""


def _gradient(index: Index, scaled, row, rows: int, held: set[int]
              ) -> tuple[tuple[int, ...], jcore.Var, bool] | None:
    """The map's gradient `scaled.T @ row` summed over every row (its places, its last value and whether
    that is transposed, `[parts * columns, mixes]`), through any transposes of it each read alone; None where
    the program makes none."""
    jaxpr = index.jaxpr
    for at in index.readers.get(scaled, ()):
        equation = jaxpr.eqns[at]
        if (at in held or equation.primitive is not jax.lax.dot_general_p
                or tuple(equation.invars) != (scaled, row) or not _whole_fp32(equation)):
            continue
        (lhs, rhs), batches = equation.params["dimension_numbers"]
        if any(batches) or not tuple(lhs) == tuple(rhs) == tuple(range(rows)):
            continue
        places, value, transposed = [at], equation.outvars[0], False
        while (after := _only_reader(index, value)) is not None and after not in held and (
                jaxpr.eqns[after].primitive is jax.lax.transpose_p):
            places.append(after)
            value, transposed = jaxpr.eqns[after].outvars[0], not transposed
        return tuple(places), value, transposed
    return None


def _reverse_call(scale: float, dtype, split: jax.sharding.PartitionSpec | None, flipped: bool,
                  transposed: bool | None, *values):
    """The map's reverse over the region's values (`_reversed`: the streams, the scaled cotangent, the rows'
    vector, the table as the product reads it, laid back where `flipped`, and the widened row, which the
    launch walks the streams in place of): the streams' cotangent and, where the program makes it
    (`transposed` not None), the map's gradient as it lays it (`[parts * columns, mixes]` where
    `transposed`), one launch planning that alone (`stream_map.mixes_reverse`'s `gradient`) on each device's
    own rows, the table whole on each and its gradient summed over them: placed by the streams' type, or
    where an Auto axis splits them by `split`, their rows' split (its `rows`)."""
    from dew.nn.kernels import stream_map

    streams, scaled, vector, laid = values[:4]
    dstreams, dtable = stream_map.mixes_reverse(streams, scaled, vector * scale, laid.T if flipped else laid,
                                                dtype=dtype, gradient=transposed is not None, rows=split)
    if dtable is None:
        return (dstreams,)
    return dstreams, dtable.T if transposed else dtable
