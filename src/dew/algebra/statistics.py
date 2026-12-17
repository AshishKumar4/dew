"""A row's sum of squares of a value a launch forms of its parts, the value written once beside it.

A hyper-connection's write (`hyper_connections.mix_streams`: each stream the comb's mix of the streams plus
its weight of the sublayer's output) makes the streams the next site's mapping reads its statistic of
(`stream_mixes`: each token's streams flattened, widened and squared, summed over every stream and column).
XLA writes the mix's product whole, for its sum with the output alone to read, then that sum and its
squares' row sums in one fusion beside it: the streams read twice and the mix written and read once more
than the statistic needs. One launch (`norm_swiglu.formed_statistics`) forms the streams on its tiles from
what the mix and the sum read (`parted.forming`: a row's parts, a pair of them, a value a part or a row's own
columns), writes them once and sums each row's squares of them as rounded (`written`).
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
    formed by a region that mixes its parts; the square kept as written where another reads it. None where
    any of that fails, or where a reader of what it makes comes before every value it reads is made."""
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
    places = tuple(sorted({*formed.places, place, *((square,) if alone else ())}))
    outputs = (value, summed.outvars[0])
    at = max((index.producer[var] + 1 for var in formed.sides if var in index.producer), default=0)
    if any(reader < at for var in outputs for reader in index.readers.get(var, ()) if reader not in places):
        return None
    call = functools.partial(_call, formed, forms.aval(value).dtype, split)
    # Its identity: the forming region and the statistic's whole chain over the region's sides, the value's
    # widening (and its flattening) kept as written where another reads it.
    chain = {*formed.places, *(step for step in (flattened, widened, square, place) if step is not None)}
    return Written(places, formed.sides, outputs, at, call,
                   ("statistics", index.structure(formed.sides, tuple(sorted(chain)), outputs)))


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


def _call(formed: parted.Forming, dtype, split: jax.sharding.PartitionSpec, *values):
    """The launch over the region's sides (`values`), on each device's own rows where `split` splits them
    (`shards.value_split`, `sharding.on_shards`), else over them whole, each side read by the axes it
    follows (`parted.Forming.laid`): the value and its rows' sums."""
    from dew.nn.kernels import norm_swiglu
    from dew.nn.kernels.templates.hooks import Hook

    def launched(*own):
        return norm_swiglu.formed_statistics(Hook(formed.program, formed.laid(own)), dtype=dtype)

    if not split:
        return launched(*values)
    from dew.nn.sharding import on_shards

    return on_shards(launched, split, values, out_specs=(split, split))
