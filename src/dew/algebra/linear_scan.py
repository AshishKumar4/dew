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

import contextlib
import dataclasses
import functools
import math
import operator
import time
from collections.abc import Callable, Iterator

import jax
import jax.numpy as jnp
import numpy as np
from egglog import (
    DagCostModel,
    EGraph,
    Expr,
    StringLike,
    birewrite,
    eq,
    f64,
    f64Like,
    function,
    i64,
    i64Like,
    method,
    relation,
    rewrite,
    rule,
    ruleset,
    set_,
    union,
    var,
    vars_,
)
from jax.extend import core as jcore

from dew.algebra import cost, extract, program, terms
from dew.algebra.cost import Work
from dew.algebra.forms import Program, Refused, aval
from dew.nn.kernels.templates import report as kernel_report


class Token(Expr):
    """A value of a token's update or readout over the state (keys by values), as numpy broadcasts it: the
    state, a value of the traced programs free of it, a scalar, a vector along the keys (`column`, a
    `(keys, 1)` value) or along the values (`row`), and the algebra of their equations; and the affine map's
    forms the rules reach (`affine`, `corrected`, `readout`)."""

    @classmethod
    def state(cls) -> Token: ...

    @classmethod
    def second(cls) -> Token: ...
    """A pair's second state (`scan.Scan.state` a pair), of the first's shape."""

    @classmethod
    def pair(cls, first: Token, second: Token) -> Token: ...
    """A pair's update: its first state's value and its second's."""

    @classmethod
    def value(cls, index: i64Like) -> Token: ...
    """The traced programs' value `index` (`Parts.atoms`), free of the state: an input, a constant, or an
    equation's whose algebra no constructor states."""

    @classmethod
    def literal(cls, value: f64Like) -> Token: ...

    @classmethod
    def zero(cls) -> Token: ...

    @classmethod
    def scalar(cls, value: Token) -> Token: ...
    """A scalar, broadcast to any shape."""

    @classmethod
    def column(cls, vector: Token) -> Token: ...

    @classmethod
    def row(cls, vector: Token) -> Token: ...

    @method(cost=1)
    def times(self, other: Token) -> Token: ...

    @method(cost=1)
    def plus(self, other: Token) -> Token: ...

    @classmethod
    def read(cls, vector: Token, matrix: Token) -> Token: ...
    """`vector^T matrix`, the keys contracted: a vector along the values."""

    @classmethod
    def applied(cls, matrix: Token, vector: Token) -> Token: ...
    """`matrix vector`, the values contracted: a vector along the keys."""

    @classmethod
    def exp(cls, value: Token) -> Token: ...

    @classmethod
    def exp2(cls, value: Token) -> Token: ...



class Affine(Expr):
    """A token's update or readout as an affine map of the state, over its parts free of it (`form_of`)."""

    @classmethod
    def decayed(cls, base2: i64Like, per_key: i64Like, exponent: Token, left: Token,
                right: Token) -> Affine: ...
    """`D h + left right^T`, `D` the decay `exp(exponent)` (`exp2` where `base2`), a scalar's or each key's
    (`per_key`)."""

    @classmethod
    def decayed_across(cls, base2: i64Like, per_key: i64Like, exponent: Token, across: Token, left: Token,
                       right: Token) -> Affine: ...
    """`D h E + left right^T`, `E` the decay `exp(across)` (`exp2` where `base2`) along the values: a decay
    on both sides of the state (two-sided GLA's value gates)."""

    @classmethod
    def corrected(cls, base2: i64Like, per_key: i64Like, exponent: Token, left: Token, right: Token,
                  correction: Token) -> Affine: ...
    """`D h + left (right + correction^T (D h))^T`: an input and the corrections along one vector."""

    @method(cost=3)
    @classmethod
    def erased_before(cls, base2: i64Like, per_key: i64Like, exponent: Token, erase: Token, correction: Token,
                      left: Token, right: Token) -> Affine: ...
    """`D h + erase (correction^T h)^T + left right^T`: an erase along its own vector reading the state the
    token enters beside a write along another (RWKV7's, `D S - (kk a) (kk^T S) + k v^T`), a rank-two token
    whose erased values one triangular system solves, its writes known (`_identities`' `erased`). Priced past
    `corrected_before`, so a correction along the write's own vector keeps its one-vector form."""

    @method(cost=2)
    @classmethod
    def corrected_before(cls, base2: i64Like, per_key: i64Like, exponent: Token, left: Token, right: Token,
                         correction: Token) -> Affine: ...
    """`D h + left (right + correction^T h)^T`: `corrected`'s, its corrections reading the state the token
    enters, before its decay (the read RWKV7's erase takes, `erased_before`). Priced past `corrected`, so an
    update a scalar decay lets read either way (`D` commuting into the read) keeps the after-decay form."""

    @classmethod
    def coupled(cls, base2: i64Like, first: Token, lam: Token, second: Token, left: Token, right: Token,
                correction: Token) -> Affine: ...
    """A pair's update under a 2x2 triangular transition of scalars: the second state `m' = exp(second) m +
    left (right + correction^T h)^T`, its rank-one input reading the first state as the token enters it, and
    the first `h' = exp(first) h + lam m'` (`exp2` where `base2`)."""

    @classmethod
    def readout(cls, reader: Token, free: Token) -> Affine: ...
    """`reader^T h + free`."""

    @classmethod
    def applied(cls, reader: Token, free: Token) -> Affine: ...
    """`h reader + free`: the state read along its values."""


@function(cost=2**40)
def form_of(value: Token) -> Affine: ...
"""A value's affine forms, each equal to it: priced past any of them, so a value with one is drawn as it."""


free = relation("free", Token)
"""A value that reads no state."""

_MINUS_ONE = Token.scalar(Token.literal(-1.0))


@functools.cache
def _token_rules():
    """The algebra's identities, freeness, and the affine forms (the module's account): built once, so a
    saturation's e-graph declares them once a thread (`program.fresh_graph`)."""
    return ruleset(*_token_rule_list(), name="token_affine")


@functools.cache
def _coupled_rules():
    """`_token_rules`' and a pair's coupled form (`Affine.coupled`): its second state's decayed value plus a
    rank-one input reading the first state the token enters, its first's decayed value plus a scalar times
    that second value, the very value the pair's second place holds. Built once, as `_token_rules`."""
    y, z, lam, a, b, c, s, t = vars_("y z lam a b c s t", Token)
    h, m = Token.state(), Token.second()
    found = []
    for base2, power in ((0, Token.exp), (1, Token.exp2)):
        written = Token.column(a).times(Token.row(b.plus(Token.read(c, h))))
        second = Token.scalar(power(z)).times(m).plus(written)
        first = Token.scalar(power(y)).times(h).plus(Token.scalar(lam).times(s))
        found.append(rule(eq(t).to(Token.pair(first, s)), eq(s).to(second), free(y), free(z), free(lam),
                          free(a), free(b), free(c)).then(
            union(form_of(t)).with_(Affine.coupled(base2, y, lam, z, a, b, c))))
    return ruleset(*_token_rule_list(), *found, name="token_affine_coupled")


def _token_rule_list() -> list:
    """`_token_rules`' rules."""
    a, b, c, e, m, x, z, t = vars_("a b c e m x z t", Token)
    (index,), (number,) = vars_("index", i64), vars_("number", f64)
    h = Token.state()
    found = [
        birewrite(a.times(b)).to(b.times(a)),
        birewrite(a.times(b).times(c)).to(a.times(b.times(c))),
        birewrite(a.plus(b)).to(b.plus(a)),
        birewrite(a.plus(b).plus(c)).to(a.plus(b.plus(c))),
        birewrite(a.times(b.plus(c))).to(a.times(b).plus(a.times(c))),
        birewrite(Token.read(c, a.plus(b))).to(Token.read(c, a).plus(Token.read(c, b))),
        birewrite(Token.read(a.plus(b), m)).to(Token.read(a, m).plus(Token.read(b, m))),
        birewrite(Token.read(c, Token.scalar(x).times(m))).to(Token.scalar(x).times(Token.read(c, m))),
        birewrite(Token.read(Token.scalar(x).times(c), m)).to(Token.scalar(x).times(Token.read(c, m))),
        birewrite(Token.read(c, Token.column(a).times(m))).to(Token.read(c.times(a), m)),
        birewrite(Token.read(c, Token.row(a).times(m))).to(a.times(Token.read(c, m))),
        birewrite(Token.applied(Token.scalar(x).times(m), c)).to(Token.scalar(x).times(Token.applied(m, c))),
        birewrite(Token.applied(m, Token.scalar(x).times(c))).to(Token.scalar(x).times(Token.applied(m, c))),
        birewrite(Token.applied(Token.row(a).times(m), c)).to(Token.applied(m, c.times(a))),
        birewrite(Token.applied(Token.column(a).times(m), c)).to(a.times(Token.applied(m, c))),
    ]
    for wrap in (Token.scalar, Token.column, Token.row):
        found += [birewrite(wrap(a.times(b))).to(wrap(a).times(wrap(b))),
                  birewrite(wrap(a.plus(b))).to(wrap(a).plus(wrap(b))),
                  birewrite(Token.exp(wrap(a))).to(wrap(Token.exp(a))),
                  birewrite(Token.exp2(wrap(a))).to(wrap(Token.exp2(a)))]
    found += [birewrite(wrap(Token.scalar(x))).to(Token.scalar(x)) for wrap in (Token.column, Token.row)]
    found += [rule(eq(t).to(leaf)).then(free(t))
              for leaf in (Token.value(index), Token.literal(number), Token.zero())]
    found += [rule(eq(t).to(made(a)), free(a)).then(free(t))
              for made in (Token.scalar, Token.column, Token.row, Token.exp, Token.exp2)]
    found += [rule(eq(t).to(made), free(a), free(b)).then(free(t))
              for made in (a.times(b), a.plus(b), Token.read(a, b), Token.applied(a, b))]
    for base2, power in ((0, Token.exp), (1, Token.exp2)):
        for per_key, wrap in ((0, Token.scalar), (1, Token.column)):
            decayed = wrap(power(z)).times(h)
            found += [
                rule(eq(t).to(decayed.plus(Token.column(a).times(Token.row(b)))),
                     free(z), free(a), free(b)).then(
                    union(form_of(t)).with_(Affine.decayed(base2, per_key, z, a, b))),
                rule(eq(t).to(decayed.times(Token.row(power(x))).plus(Token.column(a).times(Token.row(b)))),
                     free(z), free(x), free(a), free(b)).then(
                    union(form_of(t)).with_(Affine.decayed_across(base2, per_key, z, x, a, b))),
                rule(eq(t).to(decayed.plus(Token.column(a).times(Token.row(b.plus(Token.read(c, decayed)))))),
                     free(z), free(a), free(b), free(c)).then(
                    union(form_of(t)).with_(Affine.corrected(base2, per_key, z, a, b, c))),
                rule(eq(t).to(decayed.plus(Token.column(a).times(Token.row(b.plus(Token.read(c, h)))))),
                     free(z), free(a), free(b), free(c)).then(
                    union(form_of(t)).with_(Affine.corrected_before(base2, per_key, z, a, b, c))),
                rule(eq(t).to(decayed.plus(Token.column(e).times(Token.row(Token.read(c, h))))
                              .plus(Token.column(a).times(Token.row(b)))),
                     free(z), free(a), free(b), free(c), free(e)).then(
                    union(form_of(t)).with_(Affine.erased_before(base2, per_key, z, e, c, a, b))),
            ]
    found += [rule(eq(t).to(Token.read(a, h)), free(a)).then(
                  union(form_of(t)).with_(Affine.readout(a, Token.zero()))),
              rule(eq(t).to(Token.read(a, h).plus(b)), free(a), free(b)).then(
                  union(form_of(t)).with_(Affine.readout(a, b))),
              rule(eq(t).to(Token.applied(h, a)), free(a)).then(
                  union(form_of(t)).with_(Affine.applied(a, Token.zero()))),
              rule(eq(t).to(Token.applied(h, a).plus(b)), free(a), free(b)).then(
                  union(form_of(t)).with_(Affine.applied(a, b)))]
    return found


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


def parts(update: Program, readout: Program, saturation: program.Saturation) -> Parts:
    """The token's update and readout (each a traced program whose first input is the state) as an affine
    map of the state (`Parts`, the module's account), their e-graph saturated within `saturation`'s limits
    for its size as registered (its rows before a rule runs, the two programs' terms) and their longer
    chain, the saturation reported with the kernels' rewrites (`program.reported`); refused where either
    reaches no affine form (the refusal says so where a limit stopped the saturation first), or reads the
    state through an equation whose algebra no constructor states."""
    atoms: list = []
    made, read = _translated(update, atoms), _translated(readout, atoms)
    with _saturated(made, read, update, readout, saturation, _token_rules(), "a scan's token") as (
            graph, stopped):
        made, read = graph.extract(form_of(made)), graph.extract(form_of(read))
    erase = None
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
    readout_args = terms.args_of(read, Affine.readout)
    values_read = readout_args is None
    found = terms.args_of(read, Affine.applied) if values_read else readout_args
    if found is None:
        raise Refused("the readout is not the state contracted with a vector over its keys or its values "
                      f"plus a part free of it{stopped}")
    from dew.nn.precision import at_least_fp32

    reader, free = found
    reader, reader_scale = _reader_scale(reader, atoms, at_least_fp32(aval(update.jaxpr.invars[0]).dtype))
    base2, per_key, exponent, left, right, *correction = args
    if across is not None and values_read:
        raise Refused("a decay along the values beside a readout along them has no chunk form here")
    return Parts(update, readout, tuple(atoms), bool(terms.integer(base2)),
                 bool(terms.integer(per_key)), exponent, left, right,
                 correction[0] if correction else None, reader, free, values_read=values_read,
                 reader_scale=reader_scale, across=across, before=before is not None, erase=erase)


@contextlib.contextmanager
def _saturated(made: Token, read: Token, update: Program, readout: Program, saturation: program.Saturation,
               rules, name: str) -> Iterator[tuple[EGraph, str]]:
    """An e-graph of a token's update `made` and readout `read` saturated by `rules` within `saturation`'s
    limits for its size and the programs' longer chain, reported as `name`, and the refusal's note where a
    limit stopped it short of its fixpoint: the saturation's own (`program.fresh_graph`, `rules` declared
    once a thread), read within the block."""
    began = time.perf_counter()
    with program.fresh_graph(rules) as graph:
        graph.register(made, read)
        sized = program.node_count(graph)
        limits = saturation.sized(sized, max(_chain(update), _chain(readout)))
        saturated = program.run_within(graph, rules, limits, name)
        kernel_report.record_rewrite(program.reported(graph, sized, saturated, began))
        stopped = (f" (its saturation stopped at its limits, {limits[0]} nodes and {limits[1]} iterations, "
                   f"short of its fixpoint)" if saturated.limited else "")
        yield graph, stopped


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


def coupled_parts(update: Program, readout: Program, saturation: program.Saturation) -> Coupled:
    """A pair's token update and readout (each a traced program whose two first inputs are the states, the
    update's two outputs their values after the token) as the coupled map (`Coupled`), their e-graph
    saturated as `parts`' is under `_coupled_rules`; refused, named, where the update reaches no coupled form
    (any other pair's), or the readout is not the first state contracted with a vector over its keys plus a
    part free of the states."""
    atoms: list = []
    made, read = _translated(update, atoms, pair=True, outputs=2), _translated(readout, atoms, pair=True)
    with _saturated(made, read, update, readout, saturation, _coupled_rules(), "a coupled scan's token") as (
            graph, stopped):
        made, read = graph.extract(form_of(made)), graph.extract(form_of(read))
    args = terms.args_of(made, Affine.coupled)
    if args is None:
        raise Refused("a pair's update is not its second state decayed by a scalar plus a rank-one input "
                      "reading the first state the token enters, and its first decayed by a scalar plus a "
                      f"scalar times that second value{stopped}")
    found = terms.args_of(read, Affine.readout)
    if found is None:
        raise Refused("a pair's readout is not its first state contracted with a vector over its keys plus a "
                      f"part free of the states{stopped}")
    from dew.nn.precision import at_least_fp32

    reader, free = found
    reader, reader_scale = _reader_scale(reader, atoms, at_least_fp32(aval(update.jaxpr.invars[0]).dtype))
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


class Chunk(Expr):
    """One value of a chunk's computation: a token value along the chunk, the entering state, the chunk's
    decays, a loop, or the linear algebra of a chunk form."""

    @classmethod
    def token(cls, name: StringLike) -> Chunk: ...
    """A token value along the chunk (`scan._token`'s): "B", "U", "s", "C", "Q" or "R"."""

    @classmethod
    def entering(cls) -> Chunk: ...
    """The state entering the chunk."""

    @classmethod
    def prefix(cls) -> Chunk: ...
    """The tokens' exponents' compensated prefix, which every decay is an exponential of (`scan._decays`):
    one pass, shared by the decays a form reads."""

    @classmethod
    def decay(cls, part: StringLike, prefix: Chunk) -> Chunk: ...
    """The chunk's decays (`scan._Decays`): "entering" `gamma`, "to_last" `exp(G_last - G_t)`, "whole"
    `gamma_last`, "between" each pair's, each an exponential of the shared `prefix` (`decayed_by`); and
    "entering_before" and "between_before", "entering"'s and "between"'s a token back, each a shift of the
    decay it is shifted from (`shifted_back`), its `prefix` that decay."""

    @classmethod
    def across_prefix(cls) -> Chunk: ...
    """The compensated prefix of the tokens' exponents along the state's values (`Parts.across`, the token
    "E"), as `prefix` the keys'."""

    @classmethod
    def across(cls, part: StringLike, prefix: Chunk) -> Chunk: ...
    """The chunk's decays along the state's values (`scan._Decays` of `prefix`, `across_prefix`):
    "entering", "to_last", "whole", "between" as `decay`'s, each a value's."""

    @classmethod
    def loop(cls, values: Chunk) -> Chunk: ...
    """The token loop the declaration states over the chunk, its inputs' values `values`, each token's
    transition corrected: its outputs and the state it leaves (`pair`)."""

    @classmethod
    def plain(cls, values: Chunk) -> Chunk: ...
    """The token loop with no token correcting the state, its inputs' values `values`."""

    @classmethod
    def pair(cls, outputs: Chunk, state: Chunk) -> Chunk: ...

    @method(cost=1)
    def outputs(self) -> Chunk: ...

    @method(cost=1)
    def state(self) -> Chunk: ...

    @classmethod
    def gram(cls, left: Chunk, right: Chunk, apart: i64Like, between: Chunk) -> Chunk: ...
    """Each pair's decayed contraction `sum_k left_ik right_jk between_ijk`, `j // apart < i // apart` where
    `apart` (a strict pairing's, `j < i`, groups of one; a readout's apart from its group's writes,
    `scan.Scan.group`), else `j <= i` (`scan._paired`). The decay it reads is its operand
    (`decay("between")`), as every node's that reads one is: a form's price holds each decay's exponentials
    once, shared by the nodes that read it."""

    @method(cost=1)
    def rows(self, scale: Chunk) -> Chunk: ...
    """`diag(scale) @ self`."""

    @method(cost=1)
    def times(self, other: Chunk) -> Chunk: ...
    """Elementwise, a token vector times a per-token decay along its keys."""

    @method(cost=1)
    def matmul(self, other: Chunk) -> Chunk: ...

    @method(cost=1)
    def plus(self, other: Chunk) -> Chunk: ...

    @method(cost=1)
    def minus(self, other: Chunk) -> Chunk: ...

    @classmethod
    def spread(cls, readers: Chunk, values: Chunk, keys: Chunk, between: Chunk) -> Chunk: ...
    """`sum_{j <= i} (readers_i . values_j) keys_jk between_ijk`: each token's earlier writes, their values
    read by its reader along the state's values, decayed to it along the keys by `between`
    (`decay("between")`; `scan.spread`)."""

    @classmethod
    def weighed(cls, scores: Chunk, values: Chunk, between: Chunk) -> Chunk: ...
    """`sum_{j <= i} scores_ij values_jv between_ijv`: each token's earlier writes, read by `scores`, their
    values decayed to it along the values by `between` (`across("between")`)."""

    @classmethod
    def columns(cls, state: Chunk, whole: Chunk) -> Chunk: ...
    """The state decayed along its values, `h whole` each value's column (`across("whole")`)."""

    @classmethod
    def applied(cls, state: Chunk, readers: Chunk) -> Chunk: ...
    """`readers state^T`: each token's reader contracted with the state along its values."""

    @classmethod
    def decayed(cls, state: Chunk, whole: Chunk) -> Chunk: ...
    """The entering state decayed across the whole chunk, `gamma_last * h` along its keys, `gamma_last`
    its operand `whole` (`decay("whole")`)."""

    @classmethod
    def written(cls, keys: Chunk, values: Chunk, to_last: Chunk) -> Chunk: ...
    """`sum_t (keys_t * exp(G_last - G_t)) values_t^T`, the decays to the chunk's last token its operand
    `to_last` (`decay("to_last")`)."""

    @classmethod
    def solve(cls, lower: Chunk, given: Chunk) -> Chunk: ...
    """`(I + lower)^-1 given`, `lower` strictly lower-triangular."""

    @classmethod
    def doubled(cls, lower: Chunk) -> Chunk: ...
    """`(I + lower)^-1 - I` by doubling (`scan._lowered`)."""

    @classmethod
    def substituted(cls, lower: Chunk, given: Chunk) -> Chunk: ...
    """`(I + lower)^-1 given` by forward substitution, a row a step."""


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


def _identities(corrects: bool, scalar: bool, values_read: bool = False, apart: int = 0,
                across: bool = False, before: bool = False, erased: bool = False, readout_stride: int = 1):
    """The identities of the module's account, `wy` where tokens correct the state. A `scalar` decay's
    memory is read and then decayed, `(Q h) exp(G)`, as the template's output (`recurrence_algebra.
    chunk_output`): a memory past fp32's range reads finite, within 2.5 times the fp32 recurrence's distance
    from float64 (1.50e-1 at 2^124 against its 6.1e-2), where its queries decayed first read six times it
    (ledger 2344, 12e501086c8). A decay a key's decays each key before the read. A readout along the state's
    `values_read` takes each output along the keys: the entering state read and decayed along them, and each
    earlier write's keys decayed to the token, scaled by its values' read (`spread`). A readout `apart` from
    its group's writes (`scan.Scan.group`) pairs each token with the earlier groups' writes alone. A decay
    `across` the state's values (`Parts.across`) decays each read pair's values to the reader along them
    (`weighed`), the entering state's reads and the state left along its values too (`columns`). Corrections
    reading the state a token enters, `before` its decay (`Parts.before`), read each earlier write and the
    entering state through the decays up to the token before (`entering_before`, `between_before`); an erase
    along a vector of its own beside the write's (`erased`, `Parts.erase`: `D h - s A (C^T h)^T + B U^T`)
    solves its erased values `W` in one system, `(I + s gram(C, A)) W = s (C entering) h + s gram(C, B) U`,
    its writes known, and its outputs and state are both rank-one sums, the writes' less the erases'."""
    if readout_stride < 1:
        raise Refused(f"a readout stride of {readout_stride} must be at least 1")
    if readout_stride > 1 and (values_read or across or apart):
        raise Refused(
            f"readout_stride={readout_stride} beside values_read, across or apart has no chunk form")
    values = Chunk.token("U")
    given, other, lower, left, right = vars_("given other lower left right", Chunk)
    h = Chunk.entering()
    entering, between = decayed_by("entering"), decayed_by("between")
    readout_entering = entering if readout_stride == 1 else readout_decayed_by("entering")
    readout_between = between if readout_stride == 1 else readout_decayed_by("between")
    queries = Chunk.token("Q")
    if values_read:
        memory = Chunk.applied(h, queries).times(readout_entering)
    else:
        memory = (queries.matmul(h).times(readout_entering) if scalar
                  else queries.times(readout_entering).matmul(h))
    found = []
    if corrects and not erased:
        read, through = ((shifted_back("entering"), shifted_back("between")) if before
                         else (entering, between))
        system = Chunk.gram(Chunk.token("C"), Chunk.token("B"), 1, through).rows(Chunk.token("s"))
        corrected = Chunk.solve(system, values.minus(
            Chunk.token("C").times(read).rows(Chunk.token("s")).matmul(h)))
        found.append(rewrite(Chunk.loop(values)).to(Chunk.plain(corrected)))
    if values_read and apart:
        raise Refused("a readout along the state's values apart from its group's writes has no chunk form "
                      "here")
    if across and (corrects or values_read):
        raise Refused("a decay along the state's values beside corrections or a readout along them has no "
                      "chunk form here")
    scores = Chunk.gram(queries, Chunk.token("B"), apart, readout_between)
    if across:
        local = Chunk.weighed(scores, given, across_by("between"))
        memory = memory.times(across_by("entering"))
        carried = Chunk.columns(Chunk.decayed(h, decayed_by("whole")), across_by("whole"))
        written = given.times(across_by("to_last"))
    else:
        local = (Chunk.spread(queries, given, Chunk.token("B"), readout_between) if values_read
                 else scores.matmul(given))
        carried, written = Chunk.decayed(h, decayed_by("whole")), given
    if erased:
        erase, strength, through = Chunk.token("A"), Chunk.token("s"), shifted_back("between")
        system = Chunk.gram(Chunk.token("C"), erase, 1, through).rows(strength)
        erased_values = Chunk.solve(system, Chunk.token("C").times(shifted_back("entering")).rows(
            strength).matmul(h).plus(Chunk.gram(Chunk.token("C"), Chunk.token("B"), 1, through).rows(
                strength).matmul(values)))
        found += [
            rewrite(Chunk.loop(values)).to(Chunk.pair(
                memory.plus(scores.matmul(values)).minus(
                    Chunk.gram(queries, erase, apart, readout_between).matmul(erased_values)
                ).plus(Chunk.token("R")),
                carried.plus(Chunk.written(Chunk.token("B"), values, decayed_by("to_last"))).minus(
                    Chunk.written(erase, erased_values, decayed_by("to_last"))))),
            rewrite(Chunk.solve(lower, other.matmul(h).plus(given))).to(
                Chunk.solve(lower, other).matmul(h).plus(Chunk.solve(lower, given)))]
    found += [
        rewrite(Chunk.plain(given)).to(Chunk.pair(
            memory.plus(local).plus(Chunk.token("R")),
            carried.plus(Chunk.written(Chunk.token("B"), written, decayed_by("to_last"))))),
        rewrite(Chunk.pair(left, right).outputs()).to(left),
        rewrite(Chunk.pair(left, right).state()).to(right),
        rewrite(Chunk.solve(lower, given)).to(given.plus(Chunk.doubled(lower).matmul(given))),
        rewrite(Chunk.solve(lower, given)).to(Chunk.substituted(lower, given)),
        rewrite(Chunk.solve(lower, given.minus(other.matmul(h)))).to(
            Chunk.solve(lower, given).minus(Chunk.solve(lower, other).matmul(h))),
    ]
    return ruleset(*found, name="linear_scan")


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


@function(merge=lambda old, new: old)
def rows_of(value: Chunk) -> i64: ...
"""A value's rows at the chunk's extents (each value a matrix: a vector a column)."""


@function(merge=lambda old, new: old)
def columns_of(value: Chunk) -> i64: ...
"""A value's columns at the chunk's extents."""


@function(merge=lambda old, new: old)
def stateful(value: Chunk) -> i64: ...
"""1 where a value reads the chunk's entering state (`Chunk.entering`, a token loop's), in any of its
forms."""


READING = (Chunk.entering, Chunk.loop, Chunk.plain)
"""The constructors that read the chunk's entering state themselves (`reads_state`, `stateful`): the state,
and a token loop's, which walks it."""


@functools.cache
def _stateful():
    """Which values read the entering state (`stateful`): a constructor of `READING`'s, and any value of the
    language (`CONSTRUCTORS`, each by its declared signature, `terms.propagated`) any of whose operands reads
    it. Run after saturation, so it adds no fact a saturation's limits count, for extraction alone
    (`derive`)."""
    t = var("t", Chunk)
    seeds = [rule(eq(t).to(terms.pattern_of(Chunk, constructor, f"r{index}")[0]))
             .then(set_(stateful(t)).to(i64(1))) for index, constructor in enumerate(READING)]
    return ruleset(*seeds, *terms.propagated(Chunk, CONSTRUCTORS, stateful, "s"), name="chunk_stateful")


def _shapes(token_count: int, key_count: int, value_count: int, apart: int, values_read: bool,
            readout_stride: int = 1):
    """Each value's shape (`rows_of`, `columns_of`) from its operands', as the e-graph grows, at a chunk's
    extents (`Extents`: its tokens, keys and values, its readout's `apart`, `values_read` and
    `readout_stride`)."""
    a, b, t, d, e = vars_("a b t d e", Chunk)
    r, c = vars_("r c", i64)
    tokens, keys, values = i64(token_count), i64(key_count), i64(value_count)
    readouts = i64(token_count // readout_stride)

    def fixed(made, rows, columns):
        return rule(eq(t).to(made)).then(set_(rows_of(t)).to(rows), set_(columns_of(t)).to(columns))

    found = [rule(eq(t).to(a.matmul(b)), eq(r).to(rows_of(a)), eq(c).to(columns_of(b))).then(
        set_(rows_of(t)).to(r), set_(columns_of(t)).to(c))]
    # A value of its first operand's shape: an elementwise one, a row scaling, a solve's of its given values.
    found += [rule(eq(t).to(made), eq(r).to(rows_of(a)), eq(c).to(columns_of(a))).then(
        set_(rows_of(t)).to(r), set_(columns_of(t)).to(c))
        for made in (a.rows(b), a.times(b), a.plus(b), a.minus(b), Chunk.solve(b, a),
                     Chunk.substituted(b, a))]
    found += [rule(eq(t).to(Chunk.gram(a, b, part, d)), eq(r).to(rows_of(a)), eq(c).to(rows_of(b))).then(
        set_(rows_of(t)).to(r), set_(columns_of(t)).to(c)) for part in {0, 1, apart}]
    found.append(fixed(Chunk.doubled(a), tokens, tokens))
    found += [fixed(made, keys, values)
              for made in (Chunk.decayed(a, d), Chunk.written(a, b, d), a.state(), Chunk.columns(a, d))]
    found += [fixed(made, readouts, keys) for made in (Chunk.spread(a, b, e, d), Chunk.applied(a, b))]
    found.append(fixed(Chunk.weighed(a, b, d), readouts, values))
    found.append(fixed(a.outputs(), readouts, keys if values_read else values))
    return ruleset(*found, name="chunk_shapes")


@functools.lru_cache(maxsize=32)
def _chunk_rules(corrects: bool, scalar: bool, values_read: bool, apart: int, across: bool, before: bool,
                 erased: bool, tokens: int, keys: int, values: int, readout_stride: int = 1):
    """A chunk's identities and its values' shapes (`_identities`, `_shapes`), built once for the facts that
    define them, so a saturation's e-graph declares them once a thread (`program.fresh_graph`): the latest
    32 kept, a prepared graph's sets as many as a thread keeps idle and more."""
    return (_identities(corrects, scalar, values_read, apart, across, before, erased, readout_stride)
            | _shapes(tokens, keys, values, apart, values_read, readout_stride))


def _leaves(extents: Extents) -> list:
    """The leaves' shapes, stated before saturation."""
    c, k, v, d = extents.tokens, extents.keys, extents.values, extents.decay_keys
    r = c // extents.readout_stride
    read, out = (v, k) if extents.values_read else (k, v)
    shapes = {Chunk.token("B"): (c, k), Chunk.token("C"): (c, k), Chunk.token("Q"): (r, read),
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
    return [fact for value, (rows, columns) in shapes.items()
            for fact in (set_(rows_of(value)).to(i64(rows)), set_(columns_of(value)).to(i64(columns)))]


def derive(extents: Extents, *, corrects: bool, schedule: cost.Schedule, precision: jax.lax.PrecisionLike,
           saturation: program.Saturation, checked: bool = False) -> Form:
    """The chunk's cheapest form (the module's account) under `schedule`, its products at `precision`: the
    e-graph saturated under the identities within `saturation`'s limits for its size as registered (its rows
    before a rule runs: the root term and its leaves' shapes) and the root's chain (a graph a limit stops
    holds the forms reached, each the chunk's own, and its report says it stopped, `program.reported`),
    extracted by each node's work (`_work`; a solve, which
    no node computes until an identity rewrites it, costs past every form), and the extracted form priced
    exactly, its shared nodes once and its critical path along its chains (`_priced`)."""
    if extents.readout_stride < 1 or extents.tokens % extents.readout_stride:
        raise Refused(f"a chunk of {extents.tokens} tokens is not divisible by "
                      f"readout_stride={extents.readout_stride}")
    began = time.perf_counter()
    values = Chunk.token("U")
    loop = Chunk.loop(values) if corrects else Chunk.plain(values)
    root = Chunk.pair(loop.outputs(), loop.state())
    rules = _chunk_rules(corrects, extents.decay_keys == 1, extents.values_read, extents.apart,
                         extents.across, extents.before, extents.erased, extents.tokens, extents.keys,
                         extents.values, extents.readout_stride)
    with program.fresh_graph(rules, _stateful()) as graph:
        graph.register(root, *_leaves(extents))
        sized = program.node_count(graph)
        saturated = program.run_within(graph, rules, saturation.sized(sized, _depth(root)), "a scan's chunk")
        # The saturation's own rows, before the facts extraction reads (`stateful`) are added.
        nodes = program.node_count(graph)
        graph.run(_stateful().saturate())

        held: dict = {}

        def marginal(egraph: EGraph, node) -> cost.Seconds:
            if terms.args_of(node, Chunk.solve) is not None:
                return cost.Seconds(Work(), schedule, math.inf)
            # A forward substitution whose given values read the entering state walks its rows over the
            # state, which no equation of the program's language computes, so no carry split takes it
            # (`carry.split`): the `linear` identity's two solves are its form, the state's a product.
            substituted = terms.args_of(node, Chunk.substituted)
            if (substituted is not None
                    and cost.fact_holds(egraph, stateful, substituted[1], "stateful", held)):
                return cost.Seconds(Work(), schedule, math.inf)
            return cost.Seconds(_work(node, extents, lambda child: _shape_of(egraph, child, held), precision),
                                schedule)

        model = DagCostModel(marginal_cost=marginal, identity=cost.Seconds(Work(), schedule))
        extracted, _ = extract.cheapest(graph, root, model, checked=checked)
        # The pair of its two parts, or one algorithm that gives both (the token loop, where the target
        # prices its steps past every other form's work), read by its projections.
        parts = terms.args_of(extracted, Chunk.pair)
        outputs, state = parts if parts is not None else (extracted.outputs(), extracted.state())
        shape_of = functools.partial(_shape_of, graph, held=held)
        price = cost.Seconds(_priced((outputs, state), extents, shape_of, precision), schedule)
        kernel_report.record_rewrite(program.reported(graph, sized, saturated, began, price.value,
                                                      nodes=nodes))
    return Form(outputs, state, price, extents.apart, extents.across, extents.before, extents.erased,
                extents.readout_stride)


def _shape_of(graph: EGraph, value: Chunk, held: dict | None = None) -> tuple[int, int]:
    """A value's shape from the e-graph's facts (`rows_of`, `columns_of`), kept in `held` where given."""
    named = ("shape", terms.key(value))
    if held is not None and named in held:
        return held[named]
    rows, columns = (graph.lookup_function_value(fact(value)) for fact in (rows_of, columns_of))
    found = (terms.integer(rows) if rows is not None else 0,
             terms.integer(columns) if columns is not None else 0)
    if held is not None:
        held[named] = found
    return found


def _priced(roots: tuple[Chunk, ...], extents: Extents, shape_of, precision: jax.lax.PrecisionLike) -> Work:
    """The candidate's work, each distinct node once (`terms`' keys), and its span, its critical path's
    dependent steps, each node's own along its longest chain of operands."""
    work, spans = Work(), {}
    for node in _nodes(roots):
        own = _work(node, extents, shape_of, precision)
        work = work + dataclasses.replace(own, span=0.0)
        spans[terms.key(node)] = own.span + max((spans[terms.key(child)] for child in _children(node)),
                                                default=0.0)
    return dataclasses.replace(work, span=max(spans[terms.key(root)] for root in roots))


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


def _work(node: Chunk, extents: Extents, shape_of, precision: jax.lax.PrecisionLike) -> Work:
    """A node's own work and dependent steps at the chunk's extents: products as fp32 products at `precision`
    (`product.product_mode`), elementwise work on the CUDA cores, exponentials on the special-function units,
    a reduction's and a product's kernel (each a root of XLA's fusion, `cost.work`'s) and its result kept on
    chip (`cost.kept`, at a lane's bytes; a token step's state so too), and a loop's and a substitution's
    rows a step each, whose launches the step's latency holds (`GpuTarget.step_seconds`, a loop iteration's,
    measured with its kernels)."""
    c, k, v, d = extents.tokens, extents.keys, extents.values, extents.decay_keys
    r = c // extents.readout_stride
    product = functools.partial(cost.product_work, precision=precision)
    kept = cost.kept

    if terms.args_of(node, Chunk.loop) is not None or terms.args_of(node, Chunk.plain) is not None:
        corrected = terms.args_of(node, Chunk.loop) is not None
        # A token's step: the state decayed, read by its correction (a contraction over keys) and corrected,
        # written, and read out (every `readout_stride` updates), each over the state's keys and values; its
        # dependent steps a reduction and the update that reads it (two launches a token on XLA's path).
        # A decay along the values too scales the state's columns, each token's gates its own (`across`).
        update_ops = k * v * (6.0 if corrected else 3.0) + (k * v if extents.across else 0.0)
        # Its states a token: the state, and where a token reads apart from its group's writes the state its
        # group entered too (`scan._looped`'s `held`), a group of one token's the current state's.
        states = 2 if extents.apart > 1 else 1
        return Work(operations=c * update_ops + r * 2.0 * k * v,
                    exponentials=c * (d + (v if extents.across else 0)),
                    span=2.0 * c, kept_bytes=kept(c * states * k * v))
    # A decay's prefix and spans, along the keys (`decay_keys` wide) or the values (`across`, theirs).
    for prefix, decay, width in ((Chunk.prefix, Chunk.decay, d), (Chunk.across_prefix, Chunk.across, v)):
        if terms.args_of(node, prefix) is not None:
            # The compensated prefix (`scan._decays`): one pass over the tokens' exponents, one kernel.
            return Work(operations=12.0 * c * width, kernels=1.0, kept_bytes=kept(c * width))
        if (args := terms.args_of(node, decay)) is not None:
            # Its pairs' exponentials of the prefix's differences, fused with the prefix's pass; a decay a
            # value takes alone three a span (`scan._Split`: its factors each normal).
            part = terms.text(args[0])
            if part.endswith("_readout"):
                # A static slice of the chunk's own decays (`scan._evaluated`), priced beside them.
                return Work()
            elements = {"entering": c * width, "to_last": c * width, "whole": width, "between": c * c * width,
                        "entering_before": c * width, "between_before": c * c * width}
            # A span's factors (`scan._Split`'s, read where a price is asked: scan reads this module), a
            # pair's one.
            from dew.algebra.scan import _Split

            factors = elements[part] * (1 if part.startswith("between") else len(_Split._fields))
            if part.endswith("_before"):
                # A token back: a shift of the decay it reads (`shifted_back`, priced once beside it), each
                # factor selected at a document's start and kept (`scan._back`).
                return Work(operations=factors, kept_bytes=kept(factors))
            return Work(operations=factors, exponentials=factors)
    if (args := terms.args_of(node, Chunk.gram)) is not None:
        rows, cols = shape_of(args[0])[0], shape_of(args[1])[0]
        if d == 1:
            return product(rows, k, cols) + Work(operations=2.0 * rows * cols)
        return Work(operations=3.0 * rows * cols * k, kernels=1.0, kept_bytes=kept(rows * cols))
    if terms.args_of(node, Chunk.spread) is not None:
        # The reads `Q U^T`, then each pair's keys decayed and applied: a scalar decay's a product, a decay a
        # key's elementwise over the pairs' keys.
        reads = product(c, v, c)
        return reads + (product(c, c, k) if d == 1
                        else Work(operations=3.0 * c * c * k, kernels=1.0, kept_bytes=kept(c * k)))
    if terms.args_of(node, Chunk.applied) is not None:
        return product(c, v, k)
    if terms.args_of(node, Chunk.weighed) is not None:
        # Each pair's score times its values decayed along them, summed over the earlier tokens.
        return Work(operations=3.0 * c * c * v, kernels=1.0, kept_bytes=kept(c * v))
    if terms.args_of(node, Chunk.columns) is not None:
        return Work(operations=k * v)
    if terms.args_of(node, Chunk.doubled) is not None:
        # log2(C) levels, each squaring the power and applying it: two products of C by C.
        levels = max(math.ceil(math.log2(max(c, 2))), 1)
        return product(c, c, c, count=2 * levels) + Work(operations=levels * c * c)
    if (args := terms.args_of(node, Chunk.substituted)) is not None:
        # A row a step: its contraction with the rows before it, then its row set (two launches a row), its
        # solved rows carried on chip, read and written each step as a token loop's state is.
        columns = shape_of(args[1])[-1]
        return Work(operations=2.0 * c * c * columns, span=2.0 * c, kept_bytes=c * kept(c * columns))
    if (args := terms.args_of(node, Chunk.matmul)) is not None:
        left, right = shape_of(args[0]), shape_of(args[1])
        return product(left[0], left[-1], right[-1])
    if terms.args_of(node, Chunk.written) is not None:
        return product(k, c, v) + Work(operations=c * k)
    if terms.args_of(node, Chunk.decayed) is not None:
        return Work(operations=k * v)
    for constructor in (Chunk.rows, Chunk.times, Chunk.plus, Chunk.minus):
        if (args := terms.args_of(node, constructor)) is not None:
            return Work(operations=math.prod(shape_of(args[0])))
    return Work()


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


# egglog keeps a language's defining frame, and through it every importer's, until its declarations are
# first read (`dew/__init__` imports egglog on its own frame for its builtins'): read here, at import, they
# hold none of the locals of a call that compiles a process's first program through the algebra pass, which
# imports this module and never derives a scan.
_DECLARATIONS = tuple(map(terms.declarations, (Token, Affine, Chunk)))
