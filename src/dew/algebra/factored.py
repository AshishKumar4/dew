"""The exact factored view of an elementwise term region (docs/design/algebra.md §1.3): each term a quotient
of a polynomial over the reals by a product of the region's own divisor terms, its coefficients exact
rationals, its atoms the terms the view reads no further (a leaf, an exponential, a magnitude). A tangent's
quotient rule `(N' D - N D') / D^2` is a sum of two such quotients; in this view its numerator's terms that
cancel over the reals cancel exactly, before any rounding: a squash's `(1 + |r|) - |r|` is 1, a flow's time
shift's `s (s t + 1 - t) - s t (s - 1)` is `s`. The normalized form is written back as terms over the region's
own atoms and divisors (`normalized`), each squared divisor divided by twice, a candidate extraction admits
or refuses as it does any other (`error.choose`): the view proves equality over the reals, never accuracy.

The view is bounded (`MONOMIALS`, `DEGREE`): a region past it is read as an atom. Its one relation beside
the field's is a magnitude's, `r sign(r) = |r|` over the reals, a sign being JAX's derivative of a
magnitude (`select(r >= 0, 1, -1)`, one at zero, or `sign(r)`, zero there): each holds it at every real `r`,
and only the selection's squares to one."""

from __future__ import annotations

import dataclasses
import itertools
from collections.abc import Hashable, Mapping, Sequence
from fractions import Fraction

import jax
import numpy as np

from dew.algebra import terms
from dew.algebra.terms import Term

MONOMIALS = 64
"""The most monomials a numerator holds: a region whose quotient passes it is read as an atom."""

DEGREE = 8
"""The highest total degree of a monomial the view holds, and of a quotient's divisors together
(`_divisors`)."""

type Monomial = tuple[tuple[Hashable, int], ...]
"""Atoms' keys and their powers, sorted by key text."""

type Polynomial = Mapping[Monomial, Fraction]


class Unbounded(Exception):
    """A region past the view's bounds (`MONOMIALS`, `DEGREE`) or outside its arithmetic."""


@dataclasses.dataclass(frozen=True)
class Quotient:
    """A polynomial `numerator` over a product of divisor terms, each by its key with its multiplicity."""

    numerator: Polynomial
    divisors: tuple[tuple[Hashable, int], ...] = ()


@dataclasses.dataclass(frozen=True)
class _Sign:
    """A sign atom of `operand` (its key): the selection's, one at zero (`unit`), or `sign`'s, zero there."""

    operand: Hashable
    unit: bool


def _ordered(keyed) -> tuple:
    """`keyed` pairs (an atom and its power, a monomial and its coefficient) in one order, by their keys."""
    return tuple(sorted(keyed, key=lambda pair: str(pair[0])))


def _divisors(powers: Mapping[Hashable, int]) -> tuple[tuple[Hashable, int], ...]:
    """A quotient's divisors, each by its key with its multiplicity (`powers`), in `_ordered`'s order:
    `Unbounded` where their total degree passes `DEGREE`, as a monomial's does, so a quotient's written form
    divides at most that often (16 squarings of `1 / x` wrote 65,536 nested divisions before any candidate
    was judged, row 15818)."""
    if sum(powers.values()) > DEGREE:
        raise Unbounded
    return _ordered(powers.items())


def _constant(value: Fraction) -> dict[Monomial, Fraction]:
    return {(): value} if value else {}


def _atom(name: Hashable) -> dict[Monomial, Fraction]:
    return {((name, 1),): Fraction(1)}


class _View:
    """The factored view of one region: each term's quotient by key, the atoms and divisors it reads."""

    def __init__(self, region: terms.Region[Term], aliases: Mapping[Hashable, Term] | None = None):
        self.region = region
        self.aliases = dict(aliases or {})
        """Each term the region reads in place of a computation equal to it in the reals, by its key, to that
        computation (`normalized`'s `aliases`): a derived tangent's saved forward value its recomputed one."""
        self.quotients: dict[Hashable, Quotient | None] = {}
        self.atoms: dict[Hashable, Term] = {}
        self.divisors: dict[Hashable, tuple[Term | None, dict[Monomial, Fraction]]] = {}
        self.signs: dict[Hashable, _Sign] = {}
        self.magnitudes: dict[Hashable, Hashable] = {}
        """Each operand's key to its magnitude atom's (`|r|`'s), where the region holds one."""
        self.selections: dict[Hashable, Term] = {}
        """Each selected sign atom's predicate (`r >= 0`): the sign is no term of the region's, so a monomial
        holding it is written as that selection of the rest and its negation."""

    # The polynomial arithmetic, the magnitude relation applied to every product.

    def _bounded(self, polynomial: dict[Monomial, Fraction]) -> dict[Monomial, Fraction]:
        if len(polynomial) > MONOMIALS or any(sum(power for _, power in monomial) > DEGREE
                                              for monomial in polynomial):
            raise Unbounded
        return polynomial

    def _related(self, monomial: Monomial) -> Monomial:
        """`monomial` with each `r sign(r)` as `|r|` and each unit sign squared as one."""
        powers = dict(monomial)
        changed = True
        while changed:
            changed = False
            for name, sign in self.signs.items():
                if powers.get(name, 0) and powers.get(sign.operand, 0) and sign.operand in self.magnitudes:
                    for held in (name, sign.operand):
                        powers[held] -= 1
                    magnitude = self.magnitudes[sign.operand]
                    powers[magnitude] = powers.get(magnitude, 0) + 1
                    changed = True
                elif sign.unit and powers.get(name, 0) >= 2:
                    powers[name] -= 2
                    changed = True
            powers = {name: power for name, power in powers.items() if power}
        return _ordered(powers.items())

    def related(self, polynomial: Polynomial) -> dict:
        """`polynomial` with the magnitude relation applied to each monomial and its like terms collected: a
        sign read before its operand's magnitude (`magnitudes`) relates once the whole region is read."""
        found: dict[Monomial, Fraction] = {}
        for monomial, coefficient in polynomial.items():
            related = self._related(monomial)
            total = found.get(related, Fraction(0)) + coefficient
            if total:
                found[related] = total
            else:
                found.pop(related, None)
        return found

    def add(self, left: Polynomial, right: Polynomial, scale: Fraction = Fraction(1)) -> dict:
        found = dict(left)
        for monomial, coefficient in right.items():
            total = found.get(monomial, Fraction(0)) + scale * coefficient
            if total:
                found[monomial] = total
            else:
                found.pop(monomial, None)
        return self._bounded(found)

    def multiply(self, left: Polynomial, right: Polynomial) -> dict:
        found: dict[Monomial, Fraction] = {}
        for (one, a), (other, b) in itertools.product(left.items(), right.items()):
            powers = dict(one)
            for name, power in other:
                powers[name] = powers.get(name, 0) + power
            monomial = self._related(_ordered(powers.items()))
            total = found.get(monomial, Fraction(0)) + a * b
            if total:
                found[monomial] = total
            else:
                found.pop(monomial, None)
        return self._bounded(found)

    def expanded(self, divisors: Sequence[tuple[Hashable, int]]) -> dict:
        found: dict[Monomial, Fraction] = {(): Fraction(1)}
        for name, power in divisors:
            for _ in range(power):
                found = self.multiply(found, self.divisors[name][1])
        return found

    def summed(self, left: Quotient, right: Quotient, scale: Fraction = Fraction(1)) -> Quotient:
        """`left + scale right` over the least common product of their divisors."""
        mine, theirs = dict(left.divisors), dict(right.divisors)
        common = _divisors({name: max(mine.get(name, 0), theirs.get(name, 0)) for name in {*mine, *theirs}})
        lifted = self.multiply(left.numerator, self.expanded(
            [(name, power - mine.get(name, 0)) for name, power in common]))
        raised = self.multiply(right.numerator, self.expanded(
            [(name, power - theirs.get(name, 0)) for name, power in common]))
        return Quotient(self.add(lifted, raised, scale), common)

    def product(self, left: Quotient, right: Quotient) -> Quotient:
        divisors = dict(left.divisors)
        for name, power in right.divisors:
            divisors[name] = divisors.get(name, 0) + power
        return Quotient(self.multiply(left.numerator, right.numerator), _divisors(divisors))

    def divided(self, numerator: Quotient, divisor: Term, power: int = 1) -> Quotient:
        """`numerator` over `divisor` to `power`: the divisor's own term a divisor where its view is a
        polynomial, its view's numerator where that is a quotient (its divisors then multiplying
        `numerator`: `a / (b / c)` is `a c / b`), read as an atom where the view holds none of it."""
        held = self.of(divisor)
        name = terms.key(divisor)
        if held is None:
            self.atoms.setdefault(name, divisor)
            self.divisors.setdefault(name, (divisor, _atom(name)))
            return self.product(numerator, Quotient(_constant(Fraction(1)), ((name, power),)))
        if not held.numerator:
            raise Unbounded  # A division by zero over the reals: no quotient.
        if not held.divisors:
            self.divisors.setdefault(name, (divisor, dict(held.numerator)))
            return self.product(numerator, Quotient(_constant(Fraction(1)), ((name, power),)))
        # The divisor's numerator divides, a polynomial of no term of the region's (written as one).
        polynomial = _ordered(held.numerator.items())
        self.divisors.setdefault(polynomial, (None, dict(held.numerator)))
        inverse = Quotient(self.expanded(held.divisors), ((polynomial, 1),))
        found = numerator
        for _ in range(power):
            found = self.product(found, inverse)
        return found

    def cancelled(self, quotient: Quotient) -> Quotient:
        """`quotient` with each divisor that is one atom (`t`, its polynomial `t` itself) cancelled against
        the numerator as often as every monomial of the numerator holds that atom; a constant divisor
        folded into the coefficients."""
        numerator, divisors = dict(quotient.numerator), dict(quotient.divisors)
        for name, power in list(divisors.items()):
            polynomial = self.divisors[name][1]
            if len(polynomial) != 1:
                continue
            ((monomial, coefficient),) = polynomial.items()
            if not monomial:
                numerator = {held: value / coefficient ** power for held, value in numerator.items()}
                del divisors[name]
                continue
            if coefficient != 1 or len(monomial) != 1 or monomial[0][1] != 1:
                continue
            atom = monomial[0][0]
            common = min([power, *(dict(held).get(atom, 0) for held in numerator)])
            if not common:
                continue
            lowered = ({**dict(held), atom: dict(held)[atom] - common} for held in numerator)
            numerator = {_ordered((each, times) for each, times in powers.items() if times): value
                         for powers, value in zip(lowered, numerator.values(), strict=True)}
            divisors[name] = power - common
        return Quotient(numerator, _ordered((name, power) for name, power in divisors.items() if power))

    # Terms read into the view.

    def atom(self, term: Term) -> Quotient:
        name = terms.key(term)
        self.atoms.setdefault(name, term)
        return Quotient(_atom(name))

    def of(self, term: Term) -> Quotient | None:
        """`term`'s quotient, None where the view holds none of it (past its bounds)."""
        name = terms.key(term)
        if name not in self.quotients:
            try:
                self.quotients[name] = self._read(term)
            except Unbounded:
                self.quotients[name] = None
        return self.quotients[name]

    def _read(self, term: Term) -> Quotient:
        region = self.region
        if (computed := self.aliases.get(terms.key(term))) is not None:
            if (found := self.of(computed)) is None:
                raise Unbounded
            return found
        if (args := terms.args_of(term, Term.literal)) is not None:
            value = np.asarray(region.literals[terms.integer(args[0])])
            if value.ndim == 0 and np.issubdtype(value.dtype, np.floating) and np.isfinite(value):
                return Quotient(_constant(Fraction(float(value))))
            return self.atom(term)
        if (args := terms.args_of(term, Term.shaped)) is not None:
            primitive, _ = region.params[terms.integer(args[2])]
            # A scalar constant broadcast to the region's elements is the constant.
            inner = self.of(args[0])
            if (primitive is jax.lax.broadcast_in_dim_p and inner is not None and not inner.divisors
                    and all(not monomial for monomial in inner.numerator)):
                return inner
            return self.atom(term)
        if (args := terms.args_of(term, Term.binary)) is not None:
            name, left, right = terms.text(args[1]), args[0], args[2]
            if name in ("add", "sub", "mul"):
                mine, theirs = self.of(left), self.of(right)
                if mine is None or theirs is None:
                    return self.atom(term)
                if name == "mul":
                    return self.product(mine, theirs)
                return self.summed(mine, theirs, Fraction(1 if name == "add" else -1))
            if name == "div" and (mine := self.of(left)) is not None:
                return self.divided(mine, right)
            return self.atom(term)
        if (args := terms.args_of(term, Term.unary)) is not None:
            name, operand = terms.text(args[1]), args[0]
            primitive, params = region.params[terms.integer(args[2])]
            inner = self.of(operand)
            if inner is None:
                return self.atom(term)
            if name == "neg":
                return Quotient(self.add({}, inner.numerator, Fraction(-1)), inner.divisors)
            if name == "integer_pow" and params["y"] != 0 and abs(params["y"]) <= DEGREE:
                power = params["y"]
                if power > 0:
                    found = Quotient(_constant(Fraction(1)))
                    for _ in range(power):
                        found = self.product(found, inner)
                    return found
                return self.divided(Quotient(_constant(Fraction(1))), operand, -power)
            if name == "abs":
                self.magnitudes[terms.key(operand)] = terms.key(term)
                return self.atom(term)
            if name == "sign":
                self.signs[terms.key(term)] = _Sign(terms.key(operand), unit=False)
                return self.atom(term)
            return self.atom(term)
        if (args := terms.args_of(term, Term.select)) is not None and (sign := self._selected_sign(*args)):
            operand, true = sign
            name = ("sign", terms.key(args[0]))
            self.signs[name] = _Sign(terms.key(operand), unit=True)
            self.selections[name] = args[0]
            held = self.of(true)
            if held is None:
                return self.atom(term)
            return self.product(Quotient(_atom(name)), held)
        return self.atom(term)

    def _selected_sign(self, predicate: Term, false: Term, true: Term) -> tuple[Term, Term] | None:
        """`select(r >= 0, -x, x)`'s operand `r` and its `x`: the sign of `r` (one at zero) times `x`."""
        compared = terms.args_of(predicate, Term.compare)
        negated = terms.args_of(false, Term.unary)
        if compared is None or negated is None or terms.text(compared[1]) != "ge":
            return None
        zero = self.of(compared[2])
        if zero is None or zero.numerator or zero.divisors:
            return None
        if terms.text(negated[1]) != "neg" or terms.key(negated[0]) != terms.key(true):
            return None
        return compared[0], true


def normalized(region: terms.Region[Term], roots: Sequence[Term], *,
               aliases: Mapping[Hashable, Term] | None = None,
               linear: Sequence[Term] = ()) -> list[Term] | None:
    """Each of `roots` written back from its factored quotient (`_View`), its numerator's cancelling
    monomials cancelled and each divisor divided by as often as it divides; the root itself where the view
    holds none of it, or its quotient is its own written form. None where no root changes. `aliases` maps a
    term the region reads (by its key) to a computation equal to it in the reals, read in its place (a
    derived tangent's saved forward value, whose recomputation cancels against its divisors); `linear` are
    the terms the roots are linear in (a tangent's directions), each divided down before its coefficient
    multiplies it (`_Writer.quotient`)."""
    view = _View(region, aliases)
    written = _Writer(view, tuple(terms.key(term) for term in linear))
    found, changed = [], False
    for root in roots:
        dtype = region.dtypes.get(terms.key(root))
        if dtype is None or not np.issubdtype(dtype, np.floating):
            found.append(root)
            continue
        quotient = view.of(root)
        if quotient is not None:
            quotient = view.cancelled(Quotient(view.related(quotient.numerator), quotient.divisors))
        if quotient is None or not quotient.divisors or not quotient.numerator:
            found.append(root)
            continue
        try:
            made = written.quotient(quotient, root)
        except Unbounded:
            made = root
        changed |= terms.key(made) != terms.key(root)
        found.append(made)
    return found if changed else None


class _Writer:
    """Quotients written back as the region's terms: its atoms and divisors themselves, new arithmetic at
    each primitive's defaults (`terms.Region.stock`), each coefficient a scalar literal of the root's
    dtype."""

    def __init__(self, view: _View, linear: tuple[Hashable, ...] = ()):
        self.view = view
        self.region = view.region
        self.linear = linear
        self.made: dict[Hashable, Term] = {}

    def _binary(self, name: str, left: Term, right: Term) -> Term:
        return left.binary(name, right, self.region.stock[name])

    def _literal(self, value: Fraction, dtype) -> Term:
        self.region.literals.append(np.asarray(float(value), dtype))
        made = Term.literal(len(self.region.literals) - 1)
        self.region.shaped(made, ())
        return made

    def _monomial(self, monomial: Monomial, coefficient: Fraction, dtype) -> tuple[Term, bool]:
        """The monomial's term and whether it is negated (its coefficient's sign, a subtraction's): its
        atoms' product, each selected sign the selection of that product and its negation."""
        selected = [self.view.selections[name] for name, power in monomial if name in self.view.selections
                    for _ in range(power)]
        factors = [self.view.atoms[name] for name, power in monomial if name not in self.view.selections
                   for _ in range(power)]
        if selected and not factors:
            raise Unbounded  # A sign alone selects between scalars, of no elements' shape.
        size = abs(coefficient)
        if size != 1 or not factors:
            factors.insert(0, self._literal(size, dtype))
        made = factors[0]
        for factor in factors[1:]:
            made = self._binary("mul", made, factor)
        for predicate in selected:
            made = predicate.select(made.unary("neg", self.region.stock["neg"]), made)
        return made, coefficient < 0

    def quotient(self, quotient: Quotient, root: Term) -> Term:
        """`quotient` as `root`'s dtype's arithmetic: where its numerator is linear in the writer's linear
        terms, each monomial one of them once, the sum of each one divided by each divisor in turn, then
        times its coefficient, so a direction is divided down before it meets its coefficient (a time
        shift's `shift dt` past float32's largest before its division by `(shift t + 1 - t)^2`) and no
        coefficient is divided alone (a squash's `1 / (1 + |r|)^2` past float32's least normal where
        `|r|` passes 2^64, which its direction `dr / (1 + |r|) / (1 + |r|)` holds); else its numerator
        divided by each divisor in turn."""
        dtype = self.region.dtypes[terms.key(root)]
        if (parts := self._coefficients(quotient.numerator)) is not None:
            made = None
            for name, coefficient in parts.items():
                term = self._divided(self.view.atoms[name], quotient.divisors, dtype)
                if coefficient != {(): Fraction(1)}:
                    term = self._binary("mul", self.polynomial(coefficient, dtype), term)
                made = term if made is None else self._binary("add", made, term)
            assert made is not None
            return made
        return self._divided(self.polynomial(quotient.numerator, dtype), quotient.divisors, dtype)

    def _coefficients(self, numerator: Polynomial) -> dict[Hashable, Polynomial] | None:
        """`numerator` by each linear term's coefficient (`quotient`), where every monomial reads exactly one
        linear term once; None otherwise."""
        if not self.linear:
            return None
        parts: dict[Hashable, dict[Monomial, Fraction]] = {}
        for monomial, coefficient in numerator.items():
            moving = [(name, power) for name, power in monomial if name in self.linear]
            if len(moving) != 1 or moving[0][1] != 1:
                return None
            ((name, _),) = moving
            rest = tuple((atom, power) for atom, power in monomial if atom != name)
            parts.setdefault(name, {})[rest] = coefficient
        return {name: parts[name] for name in self.linear if name in parts}

    def _divided(self, numerator: Polynomial | Term, divisors: tuple[tuple[Hashable, int], ...],
                 dtype) -> Term:
        """`numerator` (a polynomial, or its written term) divided by each of `divisors` as often as it
        divides."""
        made = numerator if isinstance(numerator, Term) else self.polynomial(numerator, dtype)
        for name, power in divisors:
            divisor, polynomial = self.view.divisors[name]
            if divisor is None:
                divisor = self.polynomial(polynomial, dtype)
            for _ in range(power):
                made = self._binary("div", made, divisor)
        return made

    def polynomial(self, polynomial: Polynomial, dtype) -> Term:
        """`polynomial` written grouped (`_grouped`), each written once a writer (`made`)."""
        name = _ordered(polynomial.items())
        if name not in self.made:
            self.made[name] = self._grouped(polynomial, dtype)
        return self.made[name]

    def _grouped(self, polynomial: Polynomial, dtype) -> Term:
        """`polynomial` with a factor every monomial shares written once beside the rest (`t (1 - t)`, where
        `t - t^2` cancels near one), and a positive constant's differences taken from it before its sums are
        added (`1 - t` rounded once); else the sum of its monomials (`_summed`)."""
        if len(polynomial) > 1:
            monomials = [dict(monomial) for monomial in polynomial]
            shared = {atom: min(monomial.get(atom, 0) for monomial in monomials) for atom in monomials[0]
                      if atom not in self.view.selections}
            if shared := {atom: power for atom, power in shared.items() if power}:
                rest = {_ordered((atom, power - shared.get(atom, 0)) for atom, power in monomial
                                 if power > shared.get(atom, 0)): coefficient
                        for monomial, coefficient in polynomial.items()}
                return self._binary("mul", self._summed({_ordered(shared.items()): Fraction(1)}, dtype),
                                    self.polynomial(rest, dtype))
        constant = polynomial.get((), Fraction(0))
        if constant > 0 and any(coefficient < 0 for coefficient in polynomial.values()):
            made = self._summed({(): constant}, dtype)
            added = {}
            for monomial, coefficient in _ordered(polynomial.items()):
                if monomial and coefficient < 0:
                    made = self._binary("sub", made, self._summed({monomial: -coefficient}, dtype))
                elif monomial:
                    added[monomial] = coefficient
            return self._binary("add", self._summed(added, dtype), made) if added else made
        return self._summed(polynomial, dtype)

    def _summed(self, polynomial: Polynomial, dtype) -> Term:
        """`polynomial` written as a sum of its monomials, those added before those subtracted."""
        ordered = _ordered(polynomial.items())
        signed = sorted((self._monomial(monomial, coefficient, dtype) for monomial, coefficient in ordered),
                        key=lambda written: written[1])
        made, negated = signed[0]
        if negated:
            made = made.unary("neg", self.region.stock["neg"])
        for term, minus in signed[1:]:
            made = self._binary("sub" if minus else "add", made, term)
        return made
