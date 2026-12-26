"""A recurrence's chunk form derived by rules (docs/design/algebra.md §6.9, `linear_scan`): the token update
the declaration states read as an affine map of its state by rules (`parts`), then the token loop over a
chunk rewritten by identities of affine scans into every equal chunk algorithm they reach, and the cheapest
by the work-span model extracted (`derive`).

The token's update and readout enter an e-graph as their jaxprs' algebra (`Token`): the state `h` (keys by
values), the values free of it, broadcast as numpy broadcasts them (a scalar, a vector along the keys or the
values), their products, sums and exponentials, and a vector's contraction with a matrix over the keys
(`read`); a value free of the state whose equation no constructor states is a leaf. The rules are identities
of that algebra: products and sums commute and associate, products distribute over sums (and factor back), a
broadcast distributes over a product or a sum, and a contraction is linear in each operand, a scalar or a
key's weight passing through it. Where the update's class holds a decayed state plus a rank-one input along
`B` whose values `U` may read the decayed state once more (`U + X^T D h`), each part free of the state, it
is affine (`Affine.decayed`, `Affine.corrected`): `h_t = A_t h_{t-1} + B_t U_t^T` with the transition
`A_t = (I - s_t B_t C_t^T) D_t`, `D_t = exp(z_t)` (or `exp2`) a scalar's or each key's, `C = -X` and `s = 1`
where a token corrects the state. Its correction may read the state the token enters instead, before its
decay (`Affine.corrected_before`, `A_t = D_t - s_t B_t C_t^T`), or run along a vector of its own beside the
write (`Affine.erased_before`, `A_t = D_t - s_t A_t' C_t^T`, RWKV7's erase, `A'` the token's "A"). The
readout is `o_t = Q_t^T h_t + R_t` (`Affine.readout`) or the state applied to a vector along its values
(`Affine.applied`). Any other update or readout reaches no such form and is refused.

The affine token update enters a second e-graph as its chunk's token loop, `Chunk.loop`, which runs its
tokens in turn. Each identity holds of every chunk, its side condition a fact of the declaration:

- `wy` (the compact WY form): where tokens correct the state, the loop of corrected transitions is the loop
  of plain ones over the corrected inputs `W`, which solve the unit lower-triangular system
  `(I + diag(s) strictly_lower(gram(C, B))) W = U - diag(s) (C * gamma) h_in`, a correction of token `i`
  reading each earlier token `j`'s write decayed between them (a correction reading the state a token enters,
  through the decays a token back); an erase of its own's loop is the plain loop of its writes less the
  erases `A^T W`, its erased values `W = diag(s) C^T h` solving
  `(I + diag(s) strictly_lower(gram(C, A))) W = diag(s) ((C * gamma') h_in + strictly_lower(gram(C, B)) U)`,
  `gamma'` and the pairs' decays a token back;
- `dual` (the state-space dual): the loop of plain transitions is its outputs
  `(Q * gamma) h_in + lower(gram(Q, B)) U + R` and its state
  `gamma_last h_in + sum_t (B_t * exp(G_last - G_t)) U_t^T`, its decays the exponentials of its exponents'
  prefix sums `G` (`gamma = exp(G)`, and each pair's `exp(G_i - G_j)` inside `gram`);
- `solve`: a unit lower-triangular solve is the given values plus the inverse's strictly lower part applied
  (its inverse by doubling, `doubled`), or a forward substitution (`substituted`), the two side by side; a
  substitution of values that read the entering state (`stateful`) is priced past every form, its row walk
  over the state no equation of the program's language and so no carry split's (`scan`'s);
- `linear`: a solve of a difference whose second part is a product with the entering state is the
  difference of two solves, the second a solve of the product's left operand, so a solve reads no state.

Every node's work (`templates.cost.Work`) is priced at the chunk's extents, its span its dependent steps (the
loop's tokens, a substitution's rows), and a candidate costs the work-span model's time
(`dew.algebra.cost.fused`: the larger of its work at its units' rates and its critical path's steps at a
dependent step's latency, `GpuTarget.step_seconds`). The e-graph holds every candidate the identities reach;
each is drawn from it whole (`EGraph.extract_multiple`), priced with its shared nodes counted once and its
critical path summed along its chains, and the cheapest is the chunk's form, which `scan` evaluates.
"""

from __future__ import annotations

import dataclasses
import functools
import operator
import time
from collections.abc import Callable, Iterator

import jax
import jax.numpy as jnp
import numpy as np
import rime as _rime
from jax.extend import core as jcore

from dew._cache import ALGEBRA
from dew._rime import op_work as _rime_op_work
from dew._rime.algebra import Affine, Chunk, Token, TypedJobBuilder, decode_checked_dag
from dew.algebra import cost, engine, extract, terms
from dew.algebra.forms import Program, Refused, aval
from dew.telemetry import derivations

_MINUS_ONE = Token.scalar(Token.literal(-1.0))


@dataclasses.dataclass(frozen=True, slots=True)
class _TokenSource:
    traced: Program
    atom: jcore.Var | jcore.Literal
    index: tuple[int | slice, ...] | None
    narrow_power: bool


@dataclasses.dataclass(frozen=True)
class Parts:
    """A token's update and readout as the affine map the rules reach (`parts`): the decay `exp(exponent)`
    (`exp2` where `base2`), a scalar's or each key's (`per_key`), on the state; the input `left right^T`;
    the corrections' sum `left (correction^T (D h))^T`, or where `before` `left (correction^T h)^T` (reading
    the state the token enters), None where none corrects; the decay along the values
    `exp(across)` (`exp2` where `base2`), `D h E`, None where none decays them; the readout
    `reader_scale reader^T h + free`, or where `values_read` `reader_scale h reader + free` (the state read
    along its values, Oja's rule on its transposed state). Each source in `atoms` names the traced value
    of a token factor and its projection where a row or column was broadcast before it rounded."""

    update: Program
    readout: Program
    atoms: tuple[_TokenSource, ...]
    base2: bool
    per_key: bool
    exponent: Token
    left: Token
    right: Token
    correction: Token | None
    reader: Token
    free: Token
    values_read: bool = False
    reader_scale: float | np.floating = 1.0
    across: Token | None = None
    before: bool = False
    erase: Token | None = None
    """An erase's own vector beside the write's (`Affine.erased_before`: `erase (correction^T h)^T`, its
    corrections reading the state the token enters), None where the corrections run along `left`."""


def _chain(traced: Program) -> int:
    """The longest chain of `traced`'s equations, each reading the one before it."""
    levels: dict = {}
    for equation in traced.jaxpr.eqns:
        level = 1 + max((levels.get(atom, 0) for atom in equation.invars if isinstance(atom, jcore.Var)),
                        default=0)
        levels.update(dict.fromkeys(equation.outvars, level))
    return max(levels.values(), default=0)


def parts(update: Program, readout: Program, saturation: engine.Saturation) -> Parts:
    """The token's update and readout (each a traced program whose first input is the state) as an affine
    map of the state (`Parts`, the module's account), their e-graph saturated within `saturation`'s limits
    for its size as registered (its rows before a rule runs, the two programs' terms) and their longer
    chain, the saturation reported with the kernels' rewrites (`engine.reported`); refused where either
    reaches no affine form (the refusal says so where a limit stopped the saturation first), or reads the
    state through an equation whose algebra no constructor states."""
    made, read, atoms, stopped = _extracted(update, readout, saturation, pair=False)
    erase = None
    if made is None:
        raise Refused("the update is not a decayed state, exp(z) a scalar's or each key's, plus a rank-one "
                      "input and corrections of the decayed state or the state entering along the input's "
                      f"vector or an erase's own{stopped}")
    if (erased := terms.args_of(made, Affine.erased_before)) is not None:
        base2, per_key, exponent, erase, correction, left, right = erased
        erased = (base2, per_key, exponent, left, right, correction)
    before = erased if erased is not None else terms.args_of(made, Affine.corrected_before)
    corrected = before if before is not None else terms.args_of(made, Affine.corrected)
    args = corrected if corrected is not None else terms.args_of(made, Affine.decayed)
    across = None
    if args is None and (two_sided := terms.args_of(made, Affine.decayed_across)) is not None:
        base2, per_key, exponent, across, left, right = two_sided
        args = (base2, per_key, exponent, left, right)
    if args is None:
        raise Refused("the update is not a decayed state, exp(z) a scalar's or each key's, plus a rank-one "
                      "input and corrections of the decayed state or the state entering along the input's "
                      f"vector or an erase's own{stopped}")
    if read is None:
        raise Refused("the readout is not the state contracted with a vector over its keys or its values "
                      f"plus a part free of it{stopped}")
    readout_args = terms.args_of(read, Affine.readout)
    values_read = readout_args is None
    found = terms.args_of(read, Affine.applied) if values_read else readout_args
    if found is None:
        raise Refused("the readout is not the state contracted with a vector over its keys or its values "
                      f"plus a part free of it{stopped}")
    reader, free, reader_scale = _reader(found, atoms, update)
    base2, per_key, exponent, left, right, *correction = args
    if across is not None and values_read:
        raise Refused("a decay along the values beside a readout along them has no chunk form here")
    return Parts(update, readout, tuple(atoms), bool(terms.integer(base2)),
                 bool(terms.integer(per_key)), exponent, left, right,
                 correction[0] if correction else None, reader, free, values_read=values_read,
                 reader_scale=reader_scale, across=across, before=before is not None, erase=erase)


def _extracted(
    update: Program, readout: Program, saturation: engine.Saturation, *, pair: bool
) -> tuple[Affine | None, Affine | None, list, str]:
    """Translate both programs against one set of operands and extract their affine forms natively in Rust."""
    atoms: list = []
    made = _translated(update, atoms, pair=pair, outputs=2 if pair else 1)
    read = _translated(readout, atoms, pair=pair)
    began = time.perf_counter()
    builder = TypedJobBuilder()
    builder.emit_root("update", builder.bind_form_of(made))
    builder.emit_root("readout", builder.bind_form_of(read))
    nodes, seeds, root_bindings = builder.build()
    raw = _rime.native_algebra_derive_scan_token(
        pair,
        nodes,
        seeds,
        root_bindings,
        max(_chain(update), _chain(readout)),
        ["update", "readout"],
        growth=saturation.growth,
        iter_depth=saturation.depth,
    )
    report = engine.report_from_rust(raw["report"], began)
    derivations.record_rewrite(report)
    stopped = (f" (its saturation stopped at its limits, {report.limits[0]} nodes and "
               f"{report.limits[1]} iterations, short of its fixpoint)" if report.limited else "")
    dags = raw["dags"]
    made_raw = None if dags[0] is None else decode_checked_dag(dags[0])
    read_raw = None if dags[1] is None else decode_checked_dag(dags[1])
    made_affine = made_raw if isinstance(made_raw, Affine) else None
    read_affine = read_raw if isinstance(read_raw, Affine) else None
    return made_affine, read_affine, atoms, stopped


def _reader(found, atoms: list, update: Program):
    from dew.nn.precision import at_least_fp32

    reader, free = found
    reader, scale = _reader_scale(reader, atoms, at_least_fp32(aval(update.jaxpr.invars[0]).dtype))
    return reader, free, scale


@dataclasses.dataclass(frozen=True)
class Coupled:
    """A pair's token update and readout as the coupled map the rules reach (`coupled_parts`): the second
    state `m' = exp(second) m + left (right + correction^T h)^T`, its rank-one input reading the first state
    `h` as the token enters it, and the first `h' = exp(first) h + lam m'` (`exp2` where `base2`), the
    transition `[[exp(first), lam exp(second)], [0, exp(second)]]` of scalars on the two states beside the
    input's rank one; the readout `reader_scale reader^T h' + free`, of the first state alone. Each a term
    free of the states over the traced programs' values `atoms`, as `Parts`' are."""

    update: Program
    readout: Program
    atoms: tuple[_TokenSource, ...]
    base2: bool
    first: Token
    second: Token
    lam: Token
    left: Token
    right: Token
    correction: Token
    reader: Token
    free: Token
    reader_scale: float | np.floating = 1.0


def coupled_parts(update: Program, readout: Program, saturation: engine.Saturation) -> Coupled:
    """A pair's token update and readout (each a traced program whose two first inputs are the states, the
    update's two outputs their values after the token) as the coupled map (`Coupled`), their e-graph
    saturated as `parts`' is under `_coupled_rules`; refused, named, where the update reaches no coupled form
    (any other pair's), or the readout is not the first state contracted with a vector over its keys plus a
    part free of the states."""
    made, read, atoms, stopped = _extracted(update, readout, saturation, pair=True)
    args = None if made is None else terms.args_of(made, Affine.coupled)
    if args is None:
        raise Refused("a pair's update is not its second state decayed by a scalar plus a rank-one input "
                      "reading the first state the token enters, and its first decayed by a scalar plus a "
                      f"scalar times that second value{stopped}")
    found = None if read is None else terms.args_of(read, Affine.readout)
    if found is None:
        raise Refused("a pair's readout is not its first state contracted with a vector over its keys plus a "
                      f"part free of the states{stopped}")
    reader, free, reader_scale = _reader(found, atoms, update)
    base2, first, lam, second, left, right, correction = args
    return Coupled(update, readout, tuple(atoms), bool(terms.integer(base2)), first, second, lam, left, right,
                   correction, reader, free, reader_scale)


def _reader_scale(reader: Token, atoms: list, dtype: np.dtype) -> tuple[Token, float | np.floating]:
    """A shrinking literal factored once with its dtype. A magnifying one stays on the reader, so its
    transpose never magnifies the memory before a small cotangent."""
    def factored(term):
        scalar = terms.args_of(term, Token.scalar)
        if scalar is not None:
            literal = terms.args_of(scalar[0], Token.literal)
            if literal is not None:
                literal_value = np.dtype(dtype).type(terms.real(literal[0]))
                if abs(literal_value) <= 1.0:
                    return None, literal_value
            leaf = terms.args_of(scalar[0], Token.value)
            if leaf is not None:
                atom = atoms[terms.integer(leaf[0])].atom
                if isinstance(atom, jcore.Literal):
                    literal_value = np.asarray(atom.val).dtype.type(atom.val)
                    if isinstance(literal_value, np.floating) and abs(literal_value) <= 1.0:
                        return None, literal_value
        product = terms.args_of(term, Token.times)
        if product is not None:
            left, ls = factored(product[0])
            right, rs = factored(product[1])
            vector = right if left is None else left if right is None else left.times(right)
            scale = rs if ls is None else ls if rs is None else ls * rs
            return vector, scale
        return term, None

    vector, scale = factored(reader)
    return (Token.scalar(Token.literal(1.0)) if vector is None else vector,
            1.0 if scale is None else scale)


_KEEPING = (jax.lax.copy_p,)
"""Equations that keep a value's elements, dtype and shape."""


def _translated(traced: Program, atoms: list, *, pair: bool = False, outputs: int = 1) -> Token:
    """`traced`'s output (its first input the state) as a term (`Token`): each equation its constructor's,
    a value free of the state whose equation has none a leaf (`Token.value`, its place in `atoms`); refused
    where the state is read through such an equation. A `pair`'s two first inputs are its states
    (`Token.state`, `Token.second`), and an update of `outputs` two its first and second values
    (`Token.pair`)."""
    jaxpr = traced.jaxpr
    states = jaxpr.invars[:2] if pair else jaxpr.invars[:1]
    held: dict = dict(zip(states, (Token.state(), Token.second()), strict=False))
    reads = set(states)

    def leaf(atom, index=None, *, narrow_power: bool = False) -> Token:
        atoms.append(_TokenSource(traced, atom, index, narrow_power))
        return Token.value(len(atoms) - 1)

    def term(atom) -> Token:
        # A literal is a leaf of its own at each use, read at its dtype (`Parts.atoms`): a float64 1e100 is no
        # float32's.
        if isinstance(atom, jcore.Var) and atom in held:
            return held[atom]
        value = leaf(atom)
        if aval(atom).ndim == 0:
            value = Token.scalar(value)
        if isinstance(atom, jcore.Var):
            held[atom] = value
        return value

    for equation in jaxpr.eqns:
        reading = any(isinstance(atom, jcore.Var) and atom in reads for atom in equation.invars)
        made = None
        if len(equation.outvars) == 1:
            operands = [term(atom) for atom in equation.invars]
            if not reading:
                made = _rounded_factor(equation, operands, leaf)
            if made is None:
                made = _algebra(equation, operands)
        if made is None and reading:
            raise Refused(f"the state read through {equation.primitive.name}, which no chunk form here holds")
        if made is not None:
            held[equation.outvars[0]] = made
        if reading:
            reads.update(equation.outvars)
    if outputs == 2:
        return Token.pair(term(jaxpr.outvars[0]), term(jaxpr.outvars[1]))
    return term(jaxpr.outvars[0])


def _rounded_factor(equation, operands: list[Token], leaf) -> Token | None:
    """Keep a narrow factor's written arithmetic without opening its rounding in the affine rules.

    A laid row or column stays that factor even if broadcast over the matrix. A column times a row is
    the rank-one write itself, not one factor; keep its structure, including for a singleton state.
    """
    if equation.primitive not in (jax.lax.mul_p, jax.lax.add_p, jax.lax.sub_p, jax.lax.neg_p,
                                  jax.lax.dot_general_p, jax.lax.exp_p, jax.lax.exp2_p):
        return None
    (atom,) = equation.outvars
    typed = aval(atom)
    if typed.dtype.itemsize >= 4:
        return None
    def source(index=None):
        # A decay needs its exponent visible to the affine rules. When this power is a numeric factor
        # instead, apply it at the input precision, then widen the completed factor (scan.token_terms).
        if equation.primitive in (jax.lax.exp_p, jax.lax.exp2_p):
            power = Token.exp if equation.primitive is jax.lax.exp_p else Token.exp2
            return power(leaf(equation.invars[0], index, narrow_power=True))
        return leaf(atom, index)

    if typed.ndim == 0:
        return Token.scalar(source())
    if typed.ndim == 1:
        return source()
    if typed.ndim != 2 or 0 in typed.shape or equation.primitive is jax.lax.dot_general_p:
        return None
    varying = [term for term in operands if terms.args_of(term, Token.scalar) is None]
    if not varying:
        return Token.scalar(source((0, 0)))
    for wrap, index in ((Token.column, (slice(None), 0)), (Token.row, (0, slice(None)))):
        if all(terms.args_of(term, wrap) is not None for term in varying):
            return wrap(source(index))
    return None


def _algebra(equation: jcore.JaxprEqn, operands: list[Token]) -> Token | None:
    """One equation's output as its constructor states it over its operands' terms, None where none does."""
    primitive = equation.primitive
    shapes = [np.shape(atom.val) if isinstance(atom, jcore.Literal) else aval(atom).shape
              for atom in equation.invars]
    after = aval(equation.outvars[0]).shape
    if primitive in _KEEPING:
        return operands[0]
    if primitive is jax.lax.convert_element_type_p:
        # A float widened keeps every value, so its term is its operand's; any other conversion rounds (an
        # integer's truncation), so its output is no term here: a leaf where it reads no state, refused where
        # it does.
        before, after = aval(equation.invars[0]).dtype, jnp.dtype(equation.params["new_dtype"])
        widened = (jnp.issubdtype(before, jnp.floating) and jnp.issubdtype(after, jnp.floating)
                   and jnp.promote_types(before, after) == after)
        return operands[0] if widened else None
    if primitive in (jax.lax.mul_p, jax.lax.add_p):
        return operands[0].times(operands[1]) if primitive is jax.lax.mul_p else operands[0].plus(operands[1])
    if primitive is jax.lax.sub_p:
        return operands[0].plus(_MINUS_ONE.times(operands[1]))
    if primitive is jax.lax.neg_p:
        return _MINUS_ONE.times(operands[0])
    if primitive in (jax.lax.exp_p, jax.lax.exp2_p):
        return (Token.exp if primitive is jax.lax.exp_p else Token.exp2)(operands[0])
    if primitive in (jax.lax.broadcast_in_dim_p, jax.lax.reshape_p):
        return _laid(operands[0], shapes[0], after, equation.params.get("broadcast_dimensions"))
    if primitive is jax.lax.dot_general_p:
        (contracted, batch) = equation.params["dimension_numbers"]
        contracted, ranks = tuple(map(tuple, contracted)), [len(shape) for shape in shapes]
        if tuple(map(tuple, batch)) != ((), ()):
            return None
        if contracted == ((0,), (0,)) and ranks == [1, 2]:
            return Token.read(operands[0], operands[1])
        if contracted == ((0,), (0,)) and ranks == [2, 1]:
            return Token.read(operands[1], operands[0])
        if contracted == ((1,), (0,)) and ranks == [2, 1]:
            return Token.applied(operands[0], operands[1])
    return None


def _laid(operand: Token, before: tuple, after: tuple, dimensions) -> Token | None:
    """A value broadcast (along `dimensions`) or reshaped from `before` to `after`: a scalar as itself, a
    vector to a column of the keys or a row of the values, a value of its own shape or a matrix's unit axes
    broadcast as itself; None for any other."""
    if len(before) == 0 or tuple(before) == tuple(after) or (len(before) == len(after) == 2 and
                                                               tuple(dimensions or ()) == (0, 1)):
        return operand
    if len(before) != 1 or len(after) != 2:
        return None
    if dimensions is None:
        # A reshape of a vector to a matrix: its axis is the one of its extent.
        dimensions = {(before[0], 1): (0,), (1, before[0]): (1,)}.get(tuple(after))
        if dimensions is None or before[0] == 1:
            return None
    if len(dimensions) != 1:
        return None
    return (Token.column, Token.row)[dimensions[0]](operand)


def _token_power(power: Callable, exponent):
    from dew.nn.precision import at_least_fp32

    factor = power(exponent)
    return factor.astype(at_least_fp32(factor.dtype))


_APPLIED: tuple[tuple[Callable, Callable], ...] = (
    (Token.scalar, lambda value: value),
    (Token.column, lambda value: jnp.reshape(value, (-1, 1)) if jnp.ndim(value) == 1 else value),
    (Token.row, lambda value: jnp.reshape(value, (1, -1)) if jnp.ndim(value) == 1 else value),
    (Token.times, operator.mul),
    (Token.plus, operator.add),
    (Token.exp, functools.partial(_token_power, jnp.exp)),
    (Token.exp2, functools.partial(_token_power, jnp.exp2)),
)
"""Each elementwise or broadcasting constructor of a free value as numpy computes it."""


def _read(vector, matrix, keys: int) -> jax.Array:
    """`vector^T matrix` over the state's `keys`, each operand broadcast along them (a scalar reader reads
    every key alike, a row is every key's)."""
    product = jnp.reshape(vector, (-1, 1)) * matrix
    return jnp.sum(jnp.broadcast_to(product, (keys, jnp.shape(product)[-1])), axis=0)


def _applied(matrix, vector, keys: int) -> jax.Array:
    """`matrix vector` over the state's `keys`, the values contracted, each operand broadcast along them."""
    product = matrix * jnp.reshape(vector, (1, -1))
    return jnp.sum(jnp.broadcast_to(product, (keys, jnp.shape(product)[-1])), axis=1)


def value_of(term: Token, read: Callable[[int], jax.Array], keys: int, dtype) -> jax.Array:
    """A free term's value over a state of `keys` keys, its leaves `read(index)` (`Token.value`'s), its
    constants in the computation's `dtype`."""
    if (args := terms.args_of(term, Token.value)) is not None:
        return read(terms.integer(args[0]))
    if (args := terms.args_of(term, Token.literal)) is not None:
        return jnp.asarray(terms.real(args[0]), dtype)
    if terms.args_of(term, Token.zero) is not None:
        return jnp.zeros((), dtype)
    if (args := terms.args_of(term, Token.read)) is not None:
        vector, matrix = args
        return _read(value_of(vector, read, keys, dtype), value_of(matrix, read, keys, dtype), keys)
    if (args := terms.args_of(term, Token.applied)) is not None:
        matrix, vector = args
        return _applied(value_of(matrix, read, keys, dtype), value_of(vector, read, keys, dtype), keys)
    for constructor, applied in _APPLIED:
        if (args := terms.args_of(term, constructor)) is not None:
            return applied(*(value_of(arg, read, keys, dtype) for arg in args))
    raise Refused("a part of the token's affine map that reads the state")


def decayed_by(part: str) -> Chunk:
    """The chunk's decay `part` (`Chunk.decay`), of the chunk's one prefix."""
    return Chunk.decay(part, Chunk.prefix())


def shifted_back(part: str) -> Chunk:
    """The chunk's decay `part` ("entering" or "between") a token back (`scan._back`): a shift of that decay,
    which a form reading both prices once."""
    return Chunk.decay(f"{part}_before", decayed_by(part))


def readout_decayed_by(part: str) -> Chunk:
    """The chunk's decay `part` ("entering" or "between") at its readout rows (`stride - 1::stride`, row
    9715): a static slice of that decay, priced once beside it."""
    return Chunk.decay(f"{part}_readout", decayed_by(part))


def across_by(part: str) -> Chunk:
    """The chunk's decay `part` along the state's values (`Chunk.across`) of the shared prefix."""
    return Chunk.across(part, Chunk.across_prefix())


@dataclasses.dataclass(frozen=True)
class Extents:
    """A chunk's extents: its tokens, the state's keys and values, the decays' keys (1 for a scalar's), and
    whether its readout reads the state along its values (`Parts.values_read`)."""

    tokens: int
    keys: int
    values: int
    decay_keys: int
    values_read: bool = False
    apart: int = 0
    """The tokens of the group a readout reads apart from (`scan.Scan.group`), 0 for none."""
    across: bool = False
    """Whether its update decays the state along its values too (`Parts.across`)."""
    before: bool = False
    """Whether its corrections read the state a token enters, before its decay (`Parts.before`)."""
    erased: bool = False
    """Whether its corrections erase along a vector of their own beside the write's (`Parts.erase`)."""
    readout_stride: int = 1
    """Every `readout_stride`-th update row emits an output (`scan.Scan.readout_stride`, row 9715)."""


@dataclasses.dataclass(frozen=True)
class Form:
    """A chunk's extracted form: its outputs' and its state's terms, and its price."""

    outputs: Chunk
    state: Chunk
    price: cost.Seconds
    apart: int = 0
    """Its extents' `apart`, by which its token loop reads (`scan._looped`)."""
    across: bool = False
    """Its extents' `across`, by which its token loop decays the state along its values too."""
    before: bool = False
    """Its extents' `before`, by which its token loop's corrections read the state a token enters."""
    erased: bool = False
    """Its extents' `erased`, by which its token loop's corrections erase along their own vector."""
    readout_stride: int = 1
    """Its extents' `readout_stride`, by which its readout and token loop select output rows."""


READING = (Chunk.entering, Chunk.loop, Chunk.plain)
"""The constructors that read the chunk's entering state themselves (`reads_state`, `stateful`): the state,
and a token loop's, which walks it."""


def _leaf_shapes(extents: Extents) -> dict[Chunk, tuple[int, int]]:
    """The leaves' shapes, stated before saturation."""
    c, k, v, d = extents.tokens, extents.keys, extents.values, extents.decay_keys
    r = c // extents.readout_stride
    read, out = (v, k) if extents.values_read else (k, v)
    return {Chunk.token("B"): (c, k), Chunk.token("C"): (c, k), Chunk.token("Q"): (r, read),
            Chunk.token("U"): (c, v), Chunk.token("R"): (r, out), Chunk.token("s"): (c, 1),
            Chunk.entering(): (k, v), Chunk.prefix(): (c, d), decayed_by("entering"): (c, d),
            decayed_by("to_last"): (c, d), decayed_by("whole"): (d, 1), decayed_by("between"): (c, c),
            **({readout_decayed_by("entering"): (r, d), readout_decayed_by("between"): (r, c)}
               if extents.readout_stride > 1 else {}),
            **({shifted_back("entering"): (c, d), shifted_back("between"): (c, c)}
               if extents.before else {}),
            **({Chunk.token("A"): (c, k)} if extents.erased else {}),
            **({Chunk.token("E"): (c, v), Chunk.across_prefix(): (c, v), across_by("entering"): (c, v),
                across_by("to_last"): (c, v), across_by("whole"): (v, 1), across_by("between"): (c, c)}
               if extents.across else {})}


def derive(extents: Extents, *, corrects: bool, schedule: cost.Schedule, precision: jax.lax.PrecisionLike,
           saturation: engine.Saturation, checked: bool = False) -> Form:
    """The chunk's cheapest form (the module's account) under `schedule`, its products at `precision`:
    saturated, priced natively in Rust (`rime_algebra::engine::derive_scan_chunk`), and extracted with
    shared nodes counted once and critical-path span summed along its chains."""
    if extents.readout_stride < 1 or extents.tokens % extents.readout_stride:
        raise Refused(f"a chunk of {extents.tokens} tokens is not divisible by "
                      f"readout_stride={extents.readout_stride}")
    if extents.readout_stride > 1 and (extents.values_read or extents.across or extents.apart):
        raise Refused(
            f"readout_stride={extents.readout_stride} beside values_read, across or apart has no chunk form")
    if extents.values_read and extents.apart:
        raise Refused("a readout along the state's values apart from its group's writes has no chunk form "
                      "here")
    if extents.across and (corrects or extents.values_read):
        raise Refused("a decay along the state's values beside corrections or a readout along them has no "
                      "chunk form here")
    began = time.perf_counter()
    values = Chunk.token("U")
    loop = Chunk.loop(values) if corrects else Chunk.plain(values)
    root = Chunk.pair(loop.outputs(), loop.state())
    builder = TypedJobBuilder()
    builder.emit_root("root", root)
    for value, (rows, columns) in _leaf_shapes(extents).items():
        builder.emit_set("rows_of", (value,), rows)
        builder.emit_set("columns_of", (value,), columns)
    nodes, seeds, root_bindings = builder.build()
    dot_arith, dot_tpu_preset, precision_names, asks_default = _rime_op_work._dot_mode_inputs(
        precision, jnp.float32, jnp.float32
    )
    writable_dir, fallback_dirs = extract.verdict_cache_dirs()
    raw = _rime.native_algebra_derive_scan_chunk(
        corrects,
        extents.values_read,
        extents.apart,
        extents.across,
        extents.before,
        extents.erased,
        extents.tokens,
        extents.keys,
        extents.values,
        extents.decay_keys,
        extents.readout_stride,
        schedule.facts,
        cost.schedule_name(schedule),
        precision_names,
        asks_default,
        dot_arith,
        nodes,
        seeds,
        root_bindings,
        _depth(root),
        dot_tpu_preset=dot_tpu_preset,
        growth=saturation.growth,
        iter_depth=saturation.depth,
        checked=checked,
        oracle_options=list(ALGEBRA.value.oracle),
        verdict_writable_dir=writable_dir,
        verdict_fallback_dirs=fallback_dirs,
    )
    extracted, critical_work = extract.resolve_native_chunk_outcome(raw)
    parts = terms.args_of(extracted, Chunk.pair)
    outputs, state = parts if parts is not None else (extracted.outputs(), extracted.state())
    price = cost.Seconds(critical_work, schedule)
    derivations.record_rewrite(engine.report_from_rust(raw["report"], began, after=price.value))
    return Form(outputs, state, price, extents.apart, extents.across, extents.before, extents.erased,
                extents.readout_stride)


def _depth(node: Chunk) -> int:
    """The longest chain of nodes from `node` down to a leaf."""
    return 1 + max(map(_depth, _children(node)), default=0)


def _nodes(roots: tuple[Chunk, ...]) -> Iterator[Chunk]:
    """Each distinct node under `roots`, children first."""
    seen: set = set()

    def visit(node: Chunk) -> Iterator[Chunk]:
        if terms.key(node) in seen:
            return
        seen.add(terms.key(node))
        for child in _children(node):
            yield from visit(child)
        yield node

    for root in roots:
        yield from visit(root)


def _children(node: Chunk) -> list[Chunk]:
    return [arg for arg in terms.args_of(node, _CONSTRUCTED) or () if isinstance(arg, Chunk)]


CONSTRUCTORS = (
    Chunk.token, Chunk.entering, Chunk.prefix, Chunk.decay, Chunk.loop, Chunk.plain, Chunk.pair,
    Chunk.outputs, Chunk.state, Chunk.gram, Chunk.spread, Chunk.applied, Chunk.rows, Chunk.times,
    Chunk.matmul, Chunk.plus, Chunk.minus, Chunk.decayed, Chunk.written, Chunk.solve, Chunk.doubled,
    Chunk.substituted, Chunk.across_prefix, Chunk.across, Chunk.weighed, Chunk.columns)
"""Every constructor of the chunk's language."""

_CONSTRUCTED = frozenset(map(terms.ref, CONSTRUCTORS))
"""`CONSTRUCTORS` by reference, as `terms.args_of` matches a node's constructor."""


def looped(roots: tuple[Chunk, ...]) -> bool:
    """Whether a form under `roots` runs the token loop (`Chunk.loop`, `Chunk.plain`): the chunk's tokens a
    step each, in sequence."""
    return any(terms.args_of(node, constructor) is not None for node in _nodes(roots)
               for constructor in (Chunk.loop, Chunk.plain))


def reads_state(node: Chunk) -> bool:
    """Whether `node` reads the entering state (`READING`)."""
    return any(terms.args_of(each, constructor) is not None for each in _nodes((node,))
               for constructor in READING)


def prepared(roots: tuple[Chunk, ...]) -> list[Chunk]:
    """The nodes under `roots` a chunk's walk prepares before its carry, as no equation of the program's
    language computes them: each solve's inverse (`doubled`) and each substitution that reads no state."""
    return [node for node in _nodes(roots)
            if terms.args_of(node, Chunk.doubled) is not None
            or (terms.args_of(node, Chunk.substituted) is not None and not reads_state(node))]


def inverse(node: Chunk) -> bool:
    """Whether `node` is a solve's inverse (`doubled`), which the solve's entries' bound bounds."""
    return terms.args_of(node, Chunk.doubled) is not None
