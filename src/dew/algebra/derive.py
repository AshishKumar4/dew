"""Template forms derived from a declaration through the e-graph (docs/design/algebra.md §6.9): a reduction's
math stated on whole operands becomes the state a kernel carries along its walked axis, that state's empty
value, one tile's step into it, the merge of two states (a split walk's, the work scheduler's fix-up), the
outputs a finished state gives and the outputs along the walked axis a tile gives alone.

The declaration, traced at one tile, enters the e-graph as terms (`terms.region`). Facts the rules read are
saturated first (`_walking`): each value's walked axis (from each operand's, through the layouts, reductions
and products that move it), which values read no walked reduction (`local`), which reductions sum or take
the maximum along the walked axis (`summed`, `peaked`), which values are functions of walked maxima alone
(`anchor`), and which scale as `exp(-k)` with such a value `k` (`scales`: `exp(x - k)` and what multiplies,
selects or sums it). The derivation's rules (`_decoupled`) then say what a step, a merge, a finish and a
carried state read of each value (`Term.stepped`, `merged`, `finished`, `held`): each distributes over the
language, and at a walked reduction a monoid's identity holds (the maximum of the carried and the tile's; a
sum's carried plus the tile's), a sum that scales with an anchor rescaled by `exp(k_carried - k_new)` first
(Neptune's correction terms: online softmax and its split-walk merge, derived rather than written). A
carried state is `Term.state` (its reduction's index, the side of a merge). The engine's rule sets the
numerics admit (`rules.admitted`) saturate in the same e-graph, and extraction under the program's cost
(`cost.model`) picks each form from both; the derivation's own constructors cost without bound, so a value no
rule rewrites (a sum that reads a maximum otherwise, an output along the walked axis that reads a reduction)
leaves its form unpriced, and the declaration is refused (`Refused`). Dew's products in a declaration
(`float32_einsum`, under a wide arithmetic a choice by platform) enter as their default branch's product and
are evaluated as Dew's (`float32_dot_general`). The decoupling reorders rounding.

The forms are terms, stored and keyed by this module's code (`stored.key`); the functions a template calls
evaluate them where they run (`dew.algebra.walks.derive`), apart from it, so no change to how a form is
evaluated keys a stored entry.
"""

from __future__ import annotations

import collections
import dataclasses
import functools
import itertools
import logging
import math
import numbers
import time
from collections.abc import Callable, Hashable, Mapping, Sequence
from typing import Literal, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from egglog import (
    DagCostModel,
    EGraph,
    Schedule,
    String,
    Unit,
    Vec,
    eq,
    function,
    i64,
    rewrite,
    rule,
    ruleset,
    seq,
    set_,
    union,
    var,
    vars_,
)
from egglog.bindings import EggSmolError
from jax.extend import core as jcore

from dew import _cache
from dew._cache import ALGEBRA, unintercepted
from dew._facts import Facts, recording, replay
from dew.algebra import _bind, cost, derive_moments, engine, extract, records, rules, stored, terms
from dew.algebra.cost import Work
from dew.algebra.forms import Refused, inlined
from dew.algebra.terms import Term
from dew.nn.kernels.targets import GpuTarget

Axes = tuple[str, ...]


@dataclasses.dataclass(frozen=True)
class Reduction:
    """A walk whose state is monoids' (attention): `function(**operands)` on whole operands in plain JAX,
    each operand's axes by name (`operands`), the axis the kernel walks in tiles (`walked`), and the
    exponent's base the template takes (`exponent`: 2 where it folds `log2(e)` into its logits, `"e"`
    otherwise), which the derivation keeps; `ranges` bounds operands' magnitudes by name, the range facts a
    reordering's new intermediates are held under (docs/design/algebra.md §6.3), an operand it names none
    of unbounded."""

    function: Callable
    operands: Mapping[str, Axes]
    walked: str
    exponent: Literal[2, "e"] = "e"
    ranges: Mapping[str, float | tuple[float, float]] = dataclasses.field(default_factory=dict)
    exact: bool = False
    """Whether its forms are extracted exactly (`extract.cheapest`): a declaration whose greedy extraction the
    test suite's oracle finds dearer than the optimum (`dew._cache.Passes.checked`)."""
    exponential: Callable[..., jax.Array] | None = None
    """The implementation of its exponential (`exponent`'s base), `exponential(x, scale=1.0)`, `exp(x scale)`
    in the reals, which its walk's every exponential of that base evaluates by, an exponential of a
    difference times a literal taking the literal as its `scale` (raw logits', `walks._scaled`): a numerics
    choice of the declaration's (attention's accurate form's `natural_exp`, as exact as the reference's on
    every backend), equal to the plain one in the reals; None for JAX's."""
    rescale: Callable[[jax.Array, jax.Array], jax.Array] | None = None
    """The factor a carried state takes from its anchor `carried` to the walk's new one `now`, the walk's
    weights' exponential of their difference: `exp(carried - now)` in the reals, or `exp((carried - now) c)`
    where the weights are `exp((x - b) c)` (raw logits, `c` the declaration's literal, which the rescale
    carries itself: only a declaration that states its rescale walks scaled weights, `WALKING_SCALED`),
    which the walk's rescale evaluates by where given (attention's accurate form's `carried`, its exponent's
    rounding compensated); None for the plain exponential of the difference."""
    quotient: Callable[[jax.Array, jax.Array], jax.Array] | None = None
    """The division its finish evaluates each of its quotients by, `quotient(a, b)`, `b` broadcastable to `a`
    (a row's total, its other axes one, `walks.evaluator`): `a / b` in IEEE arithmetic, bit for bit, wherever
    the declaration's finish divides (attention's: a total of at least one, finite weighted values), a
    numerics choice of the declaration's implementation (a kernel's reciprocal of the row and a corrected
    product, `dew.nn.division.row_quotient`, fewer live registers than a division of each element); None
    for JAX's division. Its walk's steps and merges divide as JAX does."""
    undifferentiated: bool = False
    """Whether nothing differentiates its forms (a template's own walk, whose backward is the template's), so
    its derivation takes the rewrites only such forms may (`rules.UNDIFFERENTIATED`: a positive scale out of
    an extremum, the same bits, whose rounded ties a derivative would share)."""
    lag: float | None = None
    """How far past its carried value a tile's maximum must reach before a walked maximum's step moves it (in
    the walk's exponent's units): the step keeps the carried maximum unless the tile's exceeds it by more than
    `lag`, so most steps rescale nothing (their factor is exactly one) and the weights reach at most
    `exponent ** lag` (FlashAttention-4's rescale threshold); a merge still takes the larger, and the finish,
    a quotient of sums at one anchor, is the same. A walk whose output reads the maximum any other way (the
    maximum itself, its log-sum) is refused (`_lag_cancels`). None steps to every tile's maximum."""

    @property
    def walked_axes(self) -> dict[str, int]:
        return {name: axes.index(self.walked) for name, axes in self.operands.items() if self.walked in axes}

    @property
    def indexed_ranges(self) -> dict:
        return {index: self.ranges[name] for index, name in enumerate(self.operands) if name in self.ranges}


# The facts the derivation reads (§6.3), each registered from a parameter's own values or saturated by
# `_walking`'s rules.


@function(merge=lambda old, new: old)
def walked(term: Term) -> i64: ...
"""The position of the walked axis in a value."""


@function
def keeps(params: i64) -> Unit: ...
"""An elementwise equation's parameters: the walked axis where its operand's is."""


@function
def lays(params: i64, axis: i64, to: i64) -> Unit: ...
"""A layout change moving its operand's `axis` to `to`."""


@function
def reduces(params: i64, axis: i64, to: i64) -> Unit: ...
"""A reduction over axes other than `axis`, which it moves to `to`."""


@function
def left_of(params: i64, axis: i64, to: i64) -> Unit: ...
"""A product keeping its left operand's `axis` at `to`."""


@function
def right_of(params: i64, axis: i64, to: i64) -> Unit: ...
"""A product keeping its right operand's `axis` at `to`."""


@function
def contracts_left(params: i64, axis: i64) -> Unit: ...
"""A product contracting its left operand's `axis`."""


@function
def contracts_right(params: i64, axis: i64) -> Unit: ...
"""A product contracting its right operand's `axis`."""


@function
def local(term: Term) -> Unit: ...
"""A value that reads no walked reduction: a tile's own."""


@function
def unwalked(term: Term) -> Unit: ...
"""A value with no walked axis that reads no walked reduction."""


@function
def summed(term: Term) -> Unit: ...
"""A sum along the walked axis (a reduction, or a product contracting it) of local values."""


@function
def peaked(term: Term) -> Unit: ...
"""A maximum along the walked axis of a local value."""


@function
def anchor(term: Term) -> Unit: ...
"""A value of walked maxima and local values alone (`k`, which a decoupled sum subtracts in its exponent)."""


@function
def scales(term: Term, by: Term, name: String, exponent: i64, difference: i64, at: i64) -> Unit: ...
"""A value that scales as `exp(-by)` (`name` the exponential, `exponent` and `difference` its and its
subtraction's parameters): `exp(x - by)` with `x` local, and what multiplies, selects or sums it with local
values; `at` the value's axis along which the anchor's own lies (-1 for a scalar anchor), as its broadcast
placed it and each equation since moved it."""


@function(merge=lambda old, new: old)
def anchored(term: Term) -> i64: ...
"""The axis of a walked sum (`summed`) along which its anchor's lies (-1 for a scalar anchor): where its
correction broadcasts (`lifts`)."""


@function
def zero(term: Term) -> Unit: ...
"""A value of zeros (a literal, or a layout of one)."""


@function(merge=lambda old, new: old)
def lifts(given: Vec[i64], to: Vec[i64], at: i64) -> i64: ...
"""The parameters of a broadcast of an anchor of shape `given` to `to`, its axis at `to`'s `at` (none for a
scalar anchor's, -1)."""


@function(merge=lambda old, new: old)
def retype(slot: i64) -> i64: ...
"""The parameters of a conversion to a walked reduction's dtype, by its index (`slot`): a sum's correction,
of its anchor's dtype, converted to its accumulator's (a narrow exponent summed in float32, as JAX sums a
narrow value) before it scales the carried sum."""


@function(merge=lambda old, new: old)
def least(anchor: Term) -> i64: ...
"""The literal of an anchor's dtype's least finite value (`Region.literals`), each anchor its own dtype's: a
correction's shift `max(k_now, least)` keeps `exp(k_carried - k_now)` zero, not `exp(-inf + inf)`, where
nothing is seen yet."""


@function(merge=lambda old, new: old)
def rescaled_by(step: Term) -> Term: ...
"""The row factor a sum's step rescales its carried state by (`state * lift(factor) + weights @ values`), as
the rule that wrote the step states it: a mainloop takes such a step into its own accumulator."""


@function(merge=lambda old, new: old)
def weighed(step: Term) -> Term: ...
"""The weights of the tile's product a sum's step adds (`rescaled_by`'s)."""


@function(merge=lambda old, new: old)
def weighted(step: Term) -> Term: ...
"""The values of the tile's product a sum's step adds (`rescaled_by`'s)."""


@function(merge=lambda old, new: old)
def summand(step: Term) -> Term: ...
"""The tile's sum a reduction's step adds to its rescaled state (`state * lift(factor) + sum`, `rescaled_by`'s
factor): a mainloop's own addition takes it, as its accumulator takes a product's parts."""


@function(merge=lambda old, new: old)
def merge_factors(merge: Term) -> Term: ...
"""The factor a merge of two rescaled sums takes its first state by (its maximum to the joined one), as the
rule writes the merge: a mainloop's own merge takes it (`Merged`)."""


@function(merge=lambda old, new: old)
def merge_second(merge: Term) -> Term: ...
"""The factor the same merge takes its second state by."""


@function(merge=lambda old, new: old)
def summed_terms(step: Term) -> Term: ...
"""The tile's terms `summand` sums, before their reduction: a mainloop's addition that takes them apart (a
guard's shift on each) reads them."""


@function(merge=lambda old, new: old)
def slot(term: Term) -> i64: ...
"""A walked reduction's index among the walk's, its carried state's (`Term.state`)."""


@function(merge=lambda old, new: old)
def at_least(term: Term) -> i64: ...
"""A floor `term` is at least (`floor_of`'s class): a floored maximum's carried state (`_floors`), and a
maximum of a value at least it."""


@function(merge=lambda old, new: old)
def floor_of(literal: Term) -> i64: ...
"""The class of a literal's value among the walk's floors (`_floors`): literals of one value one class."""


_log = logging.getLogger(__name__)

EXPONENTIALS = {"e": "exp", 2: "exp2"}
"""The language's exponential of each base a declaration states (`Reduction.exponent`): the exponentials a
walk's weights scale by (`_exponentials`, `scales`), whose parameters a declaration's own rescale reads."""


def _exponentials(scaled: bool = False) -> list:
    """The rules that find what scales as `exp(-k)` of an anchor `k` (`scales`), from its exponential; and
    `scaled`, as `exp(-c k)`, an exponential of a difference times a positive literal `c` (raw logits, the
    scale after the subtraction), which a declaration's own rescale alone carries (`Reduction.rescale`)."""
    x, y, z, k, t, base, c_ = vars_("x y z k t base c_", Term)
    name = var("name", String)
    p, q, c, d, e, s, f = vars_("p q c d e s f", i64)
    axes = var("axes", Vec[i64])
    found = []
    # An exponential of a local value less an anchor's broadcast, with the axis along which the anchor's own
    # lies (`at`, -1 for a scalar anchor's), as its broadcast placed it. The same where the largest value's
    # exponent is held to 0 by a select, `exp(where(x < b, x - b, 0))`, `b` the broadcast of a bound of every
    # `x` (so the two are equal in the reals): attention's accurate form's weights over scaled logits, its
    # largest weighing exactly 1 against a compiler's contraction.
    for power in EXPONENTIALS.values():
        difference = x.binary(String("sub"), base, s)
        held = x.compare(String("lt"), base, d).select(y, difference)
        broadcast = (local(x), eq(base).to(k.shaped(String("broadcast_in_dim"), q)), anchor(k),
                     eq(name).to(String(power)))
        # `b` at least every `x` (its own maximum, or that maximum floored, `max(max(x), z)`), so that where
        # `x < b` fails the difference is 0 too.
        bounds = (eq(k).to(x.reduce(String("max"), axes, p)),
                  eq(k).to(x.reduce(String("max"), axes, p).binary(String("max"), z, f)),
                  eq(k).to(z.binary(String("max"), x.reduce(String("max"), axes, p), f)))
        forms = ((difference.unary(name, e), ()),
                 *((held.unary(name, e), (zero(y), bound)) for bound in bounds))
        if scaled:
            forms = tuple((product.unary(name, e), (rules.positive_scale(c_), eq(c_).to(Term.literal(f))))
                          for product in (difference.binary(String("mul"), c_, d),
                                          c_.binary(String("mul"), difference, d)))
        for exponential, conditions in forms:
            found += [
                rule(eq(t).to(exponential), *broadcast, *conditions, lays(q, i64(0), c)).then(
                    scales(t, k, name, e, s, c)),
                rule(eq(t).to(exponential), *broadcast, *conditions, eq(rules.shape(k)).to(Vec[i64]())).then(
                    scales(t, k, name, e, s, i64(-1))),
            ]
    return found


def _ternary_walking(ternary, t: Term, x: Term, y: Term, z: Term, a) -> list:
    """`_walking`'s rules of a term of three operands made by `ternary` (`Term.select`, `Term.clamp`)."""
    made = eq(t).to(ternary(x, y, z))
    return [
        *(rule(made, eq(walked(held)).to(a)).then(set_(walked(t)).to(a)) for held in (x, y, z)),
        rule(made, local(x), local(y), local(z)).then(local(t)),
        rule(made, unwalked(x), unwalked(y), unwalked(z)).then(unwalked(t)),
        *(rule(made, *(kind(held) for kind, held in zip(kinds, (x, y, z), strict=True))).then(anchor(t))
          for kinds in itertools.product((local, anchor), repeat=3) if anchor in kinds),
    ]


def _walking(scaled: bool = False):
    """The facts' rules (the module's account); `scaled`, with an exponential of a difference times a positive
    literal among what scales (`_exponentials`)."""
    x, y, z, k, t = vars_("x y z k t", Term)
    name, layout = vars_("name layout", String)
    p, q, a, b, c, d, e, s = vars_("p q a b c d e s", i64)
    axes = var("axes", Vec[i64])
    walking = []
    for constructor in ("binary", "compare"):
        def made(left, right, params, constructor=constructor):
            return getattr(left, constructor)(name, right, params)
        walking += [
            rule(eq(t).to(made(x, y, p)), eq(walked(x)).to(a), keeps(p)).then(set_(walked(t)).to(a)),
            rule(eq(t).to(made(x, y, p)), eq(walked(y)).to(a), keeps(p)).then(set_(walked(t)).to(a)),
            rule(eq(t).to(made(x, y, p)), local(x), local(y)).then(local(t)),
            rule(eq(t).to(made(x, y, p)), unwalked(x), unwalked(y)).then(unwalked(t)),
            rule(eq(t).to(made(x, y, p)), anchor(x), anchor(y)).then(anchor(t)),
            rule(eq(t).to(made(x, y, p)), anchor(x), local(y)).then(anchor(t)),
            rule(eq(t).to(made(x, y, p)), local(x), anchor(y)).then(anchor(t)),
        ]
    for one in ("unary", "convert", "shaped"):
        def single(operand, params, one=one):
            return operand.unary(name, params) if one == "unary" else (
                operand.convert(params) if one == "convert" else operand.shaped(name, params))
        walking += [
            rule(eq(t).to(single(x, p)), local(x)).then(local(t)),
            rule(eq(t).to(single(x, p)), unwalked(x)).then(unwalked(t)),
            rule(eq(t).to(single(x, p)), anchor(x)).then(anchor(t)),
        ]
    walking += [
        rule(eq(t).to(x.unary(name, p)), eq(walked(x)).to(a)).then(set_(walked(t)).to(a)),
        rule(eq(t).to(x.convert(p)), eq(walked(x)).to(a)).then(set_(walked(t)).to(a)),
        rule(eq(t).to(x.shaped(name, p)), eq(walked(x)).to(a), lays(p, a, b)).then(set_(walked(t)).to(b)),
        # A selection and a clamp, each of three operands: walked where one is, local or unwalked where all
        # are, an anchor where one is and every other is local or an anchor.
        *(each for ternary in (Term.select, Term.clamp) for each in _ternary_walking(ternary, t, x, y, z, a)),
        # Reductions: over other axes the walked axis moves; over the walked axis alone a walked one.
        rule(eq(t).to(x.reduce(name, axes, p)), eq(walked(x)).to(a), reduces(p, a, b)).then(
            set_(walked(t)).to(b)),
        rule(eq(t).to(x.reduce(name, axes, p)), eq(walked(x)).to(a), reduces(p, a, b), local(x)).then(
            local(t)),
        rule(eq(t).to(x.reduce(name, axes, p)), unwalked(x)).then(unwalked(t), local(t)),
        rule(eq(t).to(x.reduce(String("sum"), axes, p)), eq(walked(x)).to(a), eq(axes).to(Vec[i64](a)),
             local(x)).then(summed(t)),
        rule(eq(t).to(x.reduce(String("max"), axes, p)), eq(walked(x)).to(a), eq(axes).to(Vec[i64](a)),
             local(x)).then(peaked(t), anchor(t)),
        # Products: a kept axis moves to its place in the product; a contracted walked axis is a walked sum.
        rule(eq(t).to(x.dot(y, p)), eq(walked(x)).to(a), left_of(p, a, b)).then(set_(walked(t)).to(b)),
        rule(eq(t).to(x.dot(y, p)), eq(walked(y)).to(a), right_of(p, a, b)).then(set_(walked(t)).to(b)),
        rule(eq(t).to(x.dot(y, p)), unwalked(x), unwalked(y)).then(unwalked(t), local(t)),
        rule(eq(t).to(x.dot(y, p)), eq(walked(x)).to(a), left_of(p, a, b), local(x), unwalked(y)).then(
            local(t)),
        rule(eq(t).to(x.dot(y, p)), eq(walked(y)).to(a), right_of(p, a, b), local(y), unwalked(x)).then(
            local(t)),
        rule(eq(t).to(x.dot(y, p)), eq(walked(x)).to(a), left_of(p, a, b), eq(walked(y)).to(q),
             right_of(p, q, b), local(x), local(y)).then(local(t)),
        rule(eq(t).to(x.dot(y, p)), eq(walked(x)).to(a), contracts_left(p, a), local(x), local(y)).then(
            summed(t)),
        rule(eq(t).to(x.dot(y, p)), eq(walked(y)).to(a), contracts_right(p, a), local(x), local(y)).then(
            summed(t)),
        # Zeros, through their layouts and casts.
        rule(eq(t).to(x.shaped(name, p)), zero(x)).then(zero(t)),
        rule(eq(t).to(x.convert(p)), zero(x)).then(zero(t)),
    ]
    # What scales as exp(-k) (`_exponentials`), and what multiplies, divides, selects against zeros, sums,
    # casts or lays it out with local values, each equation moving the anchor's axis.
    walking += _exponentials() + (_exponentials(scaled=True) if scaled else [])
    for side in (0, 1):
        def product(scaled, other, params, side=side):
            return scaled.binary(String("mul"), other, params) if side == 0 else other.binary(
                String("mul"), scaled, params)
        moved = left_of(p, c, d) if side == 0 else right_of(p, c, d)
        walking.append(rule(eq(t).to(product(x, y, p)), scales(x, k, name, e, s, c), local(y)).then(
            scales(t, k, name, e, s, c)))
        walking.append(rule(eq(t).to(x.dot(y, p) if side == 0 else y.dot(x, p)), scales(x, k, name, e, s, c),
                            local(y), moved).then(scales(t, k, name, e, s, d)))
    walking += [
        rule(eq(t).to(x.binary(String("div"), y, p)), scales(x, k, name, e, s, c), local(y)).then(
            scales(t, k, name, e, s, c)),
        rule(eq(t).to(x.binary(String("add"), y, p)), scales(x, k, name, e, s, c),
             scales(y, k, name, e, s, c)).then(scales(t, k, name, e, s, c)),
        rule(eq(t).to(z.select(y, x)), scales(x, k, name, e, s, c), zero(y), local(z)).then(
            scales(t, k, name, e, s, c)),
        rule(eq(t).to(z.select(x, y)), scales(x, k, name, e, s, c), zero(y), local(z)).then(
            scales(t, k, name, e, s, c)),
        rule(eq(t).to(x.convert(p)), scales(x, k, name, e, s, c)).then(scales(t, k, name, e, s, c)),
        rule(eq(t).to(x.shaped(layout, p)), scales(x, k, name, e, s, c), lays(p, c, d)).then(
            scales(t, k, name, e, s, d)),
        rule(eq(t).to(x.reduce(String("sum"), axes, p)), scales(x, k, name, e, s, c), eq(walked(x)).to(a),
             reduces(p, a, b), reduces(p, c, d)).then(scales(t, k, name, e, s, d)),
        rule(eq(t).to(x.reduce(String("sum"), axes, p)), eq(walked(x)).to(a), eq(axes).to(Vec[i64](a)),
             scales(x, k, name, e, s, c), reduces(p, c, d)).then(summed(t), set_(anchored(t)).to(d)),
        rule(eq(t).to(x.dot(y, p)), eq(walked(x)).to(a), contracts_left(p, a), scales(x, k, name, e, s, c),
             local(y), left_of(p, c, d)).then(summed(t), set_(anchored(t)).to(d)),
        rule(eq(t).to(x.dot(y, p)), eq(walked(y)).to(a), contracts_right(p, a), scales(y, k, name, e, s, c),
             local(x), right_of(p, c, d)).then(summed(t), set_(anchored(t)).to(d)),
    ]
    return ruleset(*walking, name="walking scaled" if scaled else "walking")


def _shapes():
    """The shapes of the values the derivation's rules make: a carried state its reduction's, a value a step,
    merge, finish or carried state reads its own, a comparison its operands', a select its operands', a clamp
    its operand's, a lifted correction or broadcast its target."""
    x, y, z, w = vars_("x y z w", Term)
    name = var("name", String)
    side, at, p = vars_("side at p", i64)
    extent = var("extent", Vec[i64])
    given, to = vars_("given to", Vec[i64])
    shape = rules.shape
    return ruleset(
        rule(eq(extent).to(shape(x)), eq(y).to(x.held(side))).then(set_(shape(y)).to(extent)),
        rule(eq(extent).to(shape(x)), eq(y).to(x.stepped())).then(set_(shape(y)).to(extent)),
        rule(eq(extent).to(shape(x)), eq(y).to(x.merged())).then(set_(shape(y)).to(extent)),
        rule(eq(extent).to(shape(x)), eq(y).to(x.finished())).then(set_(shape(y)).to(extent)),
        rule(eq(w).to(x.compare(name, y, p)), eq(extent).to(shape(x)), eq(shape(y)).to(extent)).then(
            set_(shape(w)).to(extent)),
        rule(eq(extent).to(shape(y)), eq(w).to(x.select(y, z))).then(set_(shape(w)).to(extent)),
        rule(eq(extent).to(shape(y)), eq(w).to(x.clamp(y, z))).then(set_(shape(w)).to(extent)),
        rule(eq(y).to(x.shaped(String("broadcast_in_dim"), lifts(given, to, at)))).then(
            set_(shape(y)).to(to)),
        name="derived shapes")


def _floored():
    """The floors' rules (the module's account): a maximum is at least what either side is, and a maximum
    of a value at least a floor with that floor's literal is the value."""
    x, y, t = vars_("x y t", Term)
    c, p = vars_("c p", i64)
    return ruleset(
        rule(eq(t).to(x.binary(String("max"), y, p)), eq(at_least(x)).to(c)).then(set_(at_least(t)).to(c)),
        rule(eq(t).to(y.binary(String("max"), x, p)), eq(at_least(x)).to(c)).then(set_(at_least(t)).to(c)),
        rule(eq(t).to(x.binary(String("max"), y, p)), eq(at_least(x)).to(c), eq(floor_of(y)).to(c)).then(
            union(t).with_(x)),
        rule(eq(t).to(y.binary(String("max"), x, p)), eq(at_least(x)).to(c), eq(floor_of(y)).to(c)).then(
            union(t).with_(x)),
        name="floored")


def _decoupled(rescaling: bool = False):
    """The derivation's rules (the module's account): each reading distributes over the language, and a walked
    reduction's step, merge and finish are its monoid's, a sum that scales with an anchor rescaled first, by
    the plain exponential of the anchors' difference, or `rescaling` by the declaration's own rescale
    (`Reduction.rescale`, the language's binary `rescale` of the two anchors, which no rule rewrites)."""
    x, y, z, k, t = vars_("x y z k t", Term)
    name = var("name", String)
    p, e, s, side, a, b, at, along, lift, added, multiplied, largest, i, floor, typed = vars_(
        "p e s side a b at along lift added multiplied largest i floor typed", i64)
    axes = var("axes", Vec[i64])
    given, to = vars_("given to", Vec[i64])
    stock = rules.stock
    shape = rules.shape
    readings = [lambda term: term.stepped(), lambda term: term.merged(), lambda term: term.finished(),
                lambda term: term.held(side)]
    derived = []
    for read in readings:
        derived += [
            rewrite(read(Term.leaf(p))).to(Term.leaf(p)),
            rewrite(read(Term.literal(p))).to(Term.literal(p)),
            rewrite(read(x.binary(name, y, p))).to(read(x).binary(name, read(y), p)),
            rewrite(read(x.compare(name, y, p))).to(read(x).compare(name, read(y), p)),
            rewrite(read(x.unary(name, p))).to(read(x).unary(name, p)),
            rewrite(read(x.convert(p))).to(read(x).convert(p)),
            rewrite(read(x.shaped(name, p))).to(read(x).shaped(name, p)),
            rewrite(read(x.select(y, z))).to(read(x).select(read(y), read(z))),
            rewrite(read(x.clamp(y, z))).to(read(x).clamp(read(y), read(z))),
            # A reduction over other axes, or of no walked value, and a product contracting no walked axis.
            rewrite(read(x.reduce(name, axes, p))).to(read(x).reduce(name, axes, p), eq(walked(x)).to(a),
                                                      reduces(p, a, b)),
            rewrite(read(x.reduce(name, axes, p))).to(read(x).reduce(name, axes, p), unwalked(x)),
            rewrite(read(x.dot(y, p))).to(read(x).dot(read(y), p), unwalked(x), unwalked(y)),
            rewrite(read(x.dot(y, p))).to(read(x).dot(read(y), p), eq(walked(x)).to(a), left_of(p, a, b),
                                          unwalked(y)),
            rewrite(read(x.dot(y, p))).to(read(x).dot(read(y), p), eq(walked(y)).to(a), right_of(p, a, b),
                                          unwalked(x)),
            rewrite(read(x.dot(y, p))).to(read(x).dot(read(y), p), eq(walked(x)).to(a), left_of(p, a, b),
                                          eq(walked(y)).to(e), right_of(p, e, b)),
        ]

    slotted = eq(i).to(slot(t))
    # A walked sum of local products states its weights and values as it writes them (no factor: it takes no
    # rescale), which a mainloop's own accumulator takes (`Accumulated`).
    stepped, merged = vars_("stepped merged", Term)
    derived.append(rule(eq(stepped).to(t.stepped()), eq(t).to(x.dot(y, p)), summed(t), local_of(t),
                        slotted).then(set_(weighed(stepped)).to(x.stepped()),
                                      set_(weighted(stepped)).to(y.stepped())))
    for combined, which, index, stepping in (("max", peaked, largest, (prompt(t),)),
                                             ("add", summed, added, ())):
        stocked = eq(index).to(stock(combined))
        derived += [
            rewrite(t.stepped()).to(Term.state(i, 0).binary(combined, t, index), which(t), local_of(t),
                                    stocked, slotted, *stepping),
            rewrite(t.merged()).to(Term.state(i, 0).binary(combined, Term.state(i, 1), index), which(t),
                                   local_of(t), stocked, slotted),
        ]
    # A lagging maximum (`Reduction.lag`): the carried value kept unless the tile's passes it by the lag.
    lag, greater = vars_("lag greater", i64)
    carried = Term.state(i, 0)
    derived.append(rewrite(t.stepped()).to(
        t.compare(String("gt"), carried.binary(String("add"), Term.literal(lag), added), greater).select(
            carried, carried.binary(String("max"), t, largest)),
        peaked(t), local_of(t), eq(lag).to(lagging(t)), eq(greater).to(stock("gt")),
        eq(added).to(stock("add")), eq(largest).to(stock("max")), slotted))
    derived += [
        rewrite(t.finished()).to(Term.state(i, 0), peaked(t), slotted),
        rewrite(t.finished()).to(Term.state(i, 0), summed(t), local_of(t), slotted),
        rewrite(t.held(side)).to(Term.state(i, side), peaked(t), slotted),
        rewrite(t.held(side)).to(Term.state(i, side), summed(t), local_of(t), slotted),
    ]

    # A sum along the walked axis of values that scale with an anchor `k`: its carried value rescaled by
    # exp(k carried - k now), lifted to its shape, beside the tile's sum at the anchor now; the anchor now
    # at least the least finite value, so a state that has seen nothing (both -inf) rescales by 0.
    def correction(carried_side, now):
        shifted = now.binary(String("max"), Term.literal(floor), largest)
        if rescaling:
            return k.held(carried_side).binary(String(terms.RESCALE), shifted, e).convert(typed)
        return k.held(carried_side).binary(String("sub"), shifted, s).unary(name, e).convert(typed)

    def rescaled(carried_side, now):
        lifted = correction(carried_side, now).shaped(String("broadcast_in_dim"), lift)
        return Term.state(i, carried_side).binary(String("mul"), lifted, multiplied)

    lifted = (eq(given).to(shape(k)), eq(to).to(shape(t)), eq(along).to(anchored(t)),
              eq(lift).to(lifts(given, to, along)),
              eq(added).to(stock("add")), eq(multiplied).to(stock("mul")), eq(largest).to(stock("max")),
              eq(floor).to(least(k)), eq(typed).to(retype(i)), slotted)
    for summed_term, tile in ((x.reduce(String("sum"), axes, p), x.stepped().reduce(String("sum"), axes, p)),
                              (x.dot(y, p), x.stepped().dot(y.stepped(), p)),
                              (y.dot(x, p), y.stepped().dot(x.stepped(), p))):
        conditions = (eq(t).to(summed_term), summed(t), scales(x, k, name, e, s, at), *lifted)
        # A step states its parts as it writes them, whatever form extraction then picks of the step: the
        # factor (`rescaled_by`) and a product's weights and values a mainloop's own accumulator takes, or a
        # reduction's tile sum its own addition takes (`summand`).
        product = terms.args_of(tile, Term.dot)
        parts = (set_(rescaled_by(stepped)).to(correction(0, k.stepped())),
                 *((set_(summand(stepped)).to(tile), set_(summed_terms(stepped)).to(x.stepped()))
                   if product is None else
                   (set_(weighed(stepped)).to(product[0]), set_(weighted(stepped)).to(product[1]))))
        derived += [
            rule(eq(stepped).to(t.stepped()), *conditions).then(
                union(stepped).with_(rescaled(0, k.stepped()).binary(String("add"), tile, added)), *parts),
            rule(eq(merged).to(t.merged()), *conditions).then(
                union(merged).with_(rescaled(0, k.merged()).binary(String("add"), rescaled(1, k.merged()),
                                                                   added)),
                set_(merge_factors(merged)).to(correction(0, k.merged())),
                set_(merge_second(merged)).to(correction(1, k.merged()))),
            rewrite(t.finished()).to(Term.state(i, 0), *conditions),
        ]
    return ruleset(*derived, name="decoupled rescaled" if rescaling else "decoupled")


@function
def local_of(term: Term) -> Unit: ...
"""A walked reduction whose operands are local (its monoid alone, no rescaling)."""


@function
def prompt(term: Term) -> Unit: ...
"""A walked maximum whose step takes every tile's maximum (a declaration of no `Reduction.lag`)."""


@function(merge=lambda old, new: old)
def lagging(term: Term) -> i64: ...
"""The literal slot of a walked maximum's lag (`Reduction.lag`): its step moves past it alone."""


def _plain():
    x, y, t = vars_("x y t", Term)
    name = var("name", String)
    p, a = vars_("p a", i64)
    axes = var("axes", Vec[i64])
    return ruleset(
        rule(eq(t).to(x.reduce(name, axes, p)), local(x), eq(walked(x)).to(a), eq(axes).to(Vec[i64](a))).then(
            local_of(t)),
        rule(eq(t).to(x.dot(y, p)), local(x), local(y), summed(t)).then(local_of(t)),
        name="plain walked")


_DECOUPLED_RECEIPT = ("docs/design/algebra.md §6.9; tests/test_algebra_derive.py; measured on the derived "
                      "attention forward against the hand forms it replaced (GH200): at parity, and bitwise")
_DECOUPLED_RESCALED_RECEIPT = ("docs/design/algebra.md §6.9; tests/test_algebra_derive.py; "
                               "measured on the accurate form's derived training step on the route "
                               "(GH200) and on its kernels at the stability entries (A100 and GH200)")


class _DerivationSchedule(NamedTuple):
    """Coherent bundle of walking, shape, and decoupling schedules with whether moment facts/resources run."""

    walking: Schedule
    shapes: Schedule
    decoupled: rules.Rules
    moments: bool


class _Sets(NamedTuple):
    """The derivation's own rulesets (`_sets`): its schedules, base or moment-extended and plain or
    rescaled (`_schedule_for`), its plain walked reductions' (`_plain`'s) and its floored maxima's."""

    core_plain: _DerivationSchedule
    core_rescaled: _DerivationSchedule
    full_plain: _DerivationSchedule
    full_rescaled: _DerivationSchedule
    plain: Schedule
    """A walked reduction whose operands are local: its monoid alone (`local_of`)."""
    floored: Schedule
    """A floored maximum's readings: its floor taken once, at its identity (`_floors`)."""


@functools.cache
def _sets() -> _Sets:
    """The derivation's rulesets, built at a process's first derivation, not at import: their egglog
    construction took about a second of every process importing the algebra (each test file's collection,
    `import dew.nn`), most of it the moments' (`derive_moments.moment_decoupled`). The walking rules
    saturate first: each value's walked axis; the decoupled ones then say what a step, a merge and a finish
    of each walked reduction is; a declaration that states its own rescale (`Reduction.rescale`) walks and
    decouples with the scaled exponential's factor carried (`_walking(scaled=True)`,
    `_decoupled(rescaling=True)`)."""
    walking, walking_scaled, shapes = _walking(), _walking(scaled=True), _shapes()
    moment_walking = ruleset(*derive_moments.moment_walking(local, summed, walked, zero),
                             name="moment walking")
    moment_shapes = ruleset(*derive_moments.moment_shapes(), name="moment shapes")
    decoupled, decoupled_rescaled = _decoupled(), _decoupled(rescaling=True)
    moment_decoupled = ruleset(*derive_moments.moment_decoupled(slot), name="moment decoupled")

    def schedule(walks, decouples, receipt: str, name: str, *, moments: bool) -> _DerivationSchedule:
        return _DerivationSchedule(walks | moment_walking if moments else walks,
                                   shapes | moment_shapes if moments else shapes,
                                   rules.Rules(name, "reorders", decouples | moment_decoupled if moments
                                               else decouples, receipt=receipt), moments=moments)

    return _Sets(schedule(walking, decoupled, _DECOUPLED_RECEIPT, "decoupled", moments=False),
                 schedule(walking_scaled, decoupled_rescaled, _DECOUPLED_RESCALED_RECEIPT,
                          "decoupled rescaled", moments=False),
                 schedule(walking, decoupled, _DECOUPLED_RECEIPT, "decoupled", moments=True),
                 schedule(walking_scaled, decoupled_rescaled, _DECOUPLED_RESCALED_RECEIPT,
                          "decoupled rescaled", moments=True),
                 _plain(), _floored())


def _schedule_for(region: terms.Region, *, rescaled: bool) -> _DerivationSchedule:
    """Select base or moment-extended derivation schedules once from `derive_moments.may_have_moments`."""
    sets = _sets()
    if derive_moments.may_have_moments(region):
        return sets.full_rescaled if rescaled else sets.full_plain
    return sets.core_rescaled if rescaled else sets.core_plain


_REDUCE = terms.ref(Term.reduce)
_DOT = terms.ref(Term.dot)
_READINGS = frozenset(map(terms.ref, (Term.stepped, Term.merged, Term.finished, Term.held)))
"""The derivation's readings by constructor (`terms.made_by`): a form that keeps one is no form."""


def _walked_reductions(graph: EGraph, region: terms.Region, ref: Callable[[Term], Term]) -> tuple[Term, ...]:
    """Walked `sum`/`max` reductions and walked-contracting products in `region`, in program order."""
    found = []
    seen: set[Hashable] = set()
    for term, _ in region.shapes:
        made = terms.made_by(term)
        if made == _DOT:
            named = terms.key(term)
            if named not in seen and _holds(graph, summed(ref(term))):
                seen.add(named)
                found.append(term)
        elif made == _REDUCE:
            named = terms.key(term)
            if named in seen:
                continue
            args = terms.args_of(term, Term.reduce)
            monoid = None if args is None else terms.text(args[1])
            if ((monoid == "sum" and _holds(graph, summed(ref(term))))
                    or (monoid == "max" and _holds(graph, peaked(ref(term))))):
                seen.add(named)
                found.append(term)
    return tuple(found)


def _priced(timed: DagCostModel[cost.Seconds], schedule) -> DagCostModel[cost.Seconds]:
    """The template's tile walk's price of each node (`timed`, `cost.model` under `cost.walk`: a form the
    template's algebra takes runs between its mainloop's products, not as XLA fuses it), each of the
    derivation's readings infinite in every schedule (`cost.Seconds.extra`: a form that keeps one is no form,
    whatever rates the target states)."""

    def marginal(graph: EGraph, node) -> cost.Seconds:
        if terms.made_by(node) in _READINGS:
            return cost.Seconds(Work(), schedule, math.inf)
        return timed.marginal_cost(graph, node)

    return DagCostModel(marginal_cost=marginal, identity=cost.Seconds(Work(), schedule))


@dataclasses.dataclass(frozen=True)
class _Forms:
    """A declaration's derived forms at one tile: its region, its walked reductions in order, each one's step
    and merge, each output's finish (None for one along the walked axis) and whether it is mapped (a tile's
    alone), the leaves' values given (the tile's operands), the region's leaves the walked operands occupy,
    and the report of the rewrite that chose the forms."""

    region: terms.Region
    reductions: tuple[Term, ...]
    steps: tuple[Term, ...]
    merges: tuple[Term, ...]
    finishes: tuple[Term | None, ...]
    mapped: tuple[bool, ...]
    outputs: tuple[Term | None, ...]
    walked_leaves: frozenset[int]
    consts: tuple
    report: engine.AlgebraReport
    accumulated: tuple[tuple[Term | None, Term, Term] | None, ...] = ()
    """Each reduction's step as a mainloop's accumulator takes it (`rescaled_by`): its row factor (None for a
    sum that takes no rescale), the tile product's weights and values, extracted with the forms; None for a
    step of no such rule."""
    added: tuple[tuple[Term, Term, Term] | None, ...] = ()
    """Each reduction's step as a mainloop's own addition takes it (`summand`): its row factor, the tile's sum
    and the terms it sums (`summed_terms`), extracted with the forms; None for a step of no such rule."""
    merged: tuple[tuple[Term, Term] | None, ...] = ()
    """Each reduction's merge as a mainloop's own merge takes it (`merge_factors`): the factors its first and
    second states take, extracted with the forms; None for a merge of no such rule."""
    floors: tuple[float | None, ...] = ()
    """Each reduction's floor, the identity it is carried from where the declaration reads it only floored
    (`_floors`); None for every other."""


FORMS_HELD = 64
"""The derived forms one declaration keeps, its least recently traced dropped past them: a process's distinct
meshes, targets, numerics and tile shapes, each a saturation's seconds to derive again."""


def _role(reduction: Term) -> str:
    """A walked reduction's role in the carried state, as the declaration's reduction is made: a maximum's
    `max`, a sum's `sum`, a product's contracting the walked axis `contraction` (each the constructor that
    made it, `terms.reduce_of`)."""
    if terms.args_of(reduction, Term.dot) is not None:
        return "contraction"
    found = terms.reduce_of(reduction)
    if found is None or found[0] not in ("max", "sum"):
        raise Refused(f"{reduction} is no walked maximum, sum or contraction")
    return found[0]


def _traced(declaration: Reduction, names: tuple[str, ...], shapes: Mapping, context: tuple,
            traces: collections.OrderedDict) -> tuple:
    """Keep the trace and its typed terms together. Extraction and record binding append
    to the three output tables, so each use starts with fresh copies of just those tables."""
    ranges = declaration.indexed_ranges

    def traced():
        def named(*values):
            return declaration.function(**dict(zip(names, values, strict=True)))

        avals = [jax.ShapeDtypeStruct(*shapes[name]) for name in names]
        with jax.disable_jit():
            closed = jax.make_jaxpr(unintercepted(inlined(named, ranges=ranges)))(*avals)
        return closed, terms.region(closed, ranges)

    operands = tuple((name, tuple(shapes[name][0]), np.dtype(shapes[name][1])) for name in names)
    closed, region = _cache.holding(traces, (operands, context), traced, FORMS_HELD)
    return closed, dataclasses.replace(region, params=list(region.params), literals=list(region.literals),
                                       shapes=list(region.shapes))


def _derived(declaration: Reduction, names: tuple[str, ...], walked_axes: Mapping[str, int],
             shapes: Mapping, accurate: bool, saturation: engine.Saturation, *, context: tuple,
             target: GpuTarget, classes: collections.OrderedDict, traces: collections.OrderedDict) -> _Forms:
    """The forms at one tile's `shapes` (the module's account), derived in `context` (what the caller read
    where it runs, `setting.context`, which keys them) and priced for `target` (`setting.target`): its
    class's (`_classed`: the forms derived at the class's canonical sizes, held in `classes` by the class,
    bound at these), where a caller holds its classes, else stored or derived afresh (`_held`)."""
    tile, admitted = _tile_of(declaration, names, walked_axes, shapes, accurate, saturation, context=context,
                              target=target, traces=traces)
    classed = _classed(tile, admitted, classes)
    return classed if classed is not None else _held(tile, admitted)[0]


def _tile_of(declaration: Reduction, names: tuple[str, ...], walked_axes: Mapping[str, int], shapes: Mapping,
             accurate: bool, saturation: engine.Saturation, *, context: tuple, target: GpuTarget,
             traces: collections.OrderedDict) -> tuple[_Tile, tuple[rules.Rules, ...]]:
    """`declaration` traced at `shapes` (`_traced`, held in `traces`) and the rule sets its forms admit."""
    began = time.perf_counter()
    with recording() as facts:
        closed, region = _traced(declaration, names, shapes, context, traces)
    admitted = rules.admitted(accurate)
    # The fast class's alone: an accurate form holds its largest weight by a comparison of its scaled logits
    # (`softmax_of`'s `held`), so its scaled tile is formed anyway and its maximum's taken from it at no cost.
    if declaration.undifferentiated and not accurate and rules.admits(rules.UNDIFFERENTIATED):
        admitted = (*admitted, rules.UNDIFFERENTIATED)
    return _Tile(declaration, names, walked_axes, shapes, closed, region, accurate, saturation, began, facts,
                 context, target, traces), admitted


def class_key(declaration: Reduction, names: tuple[str, ...], walked_axes: Mapping[str, int], shapes: Mapping,
              accurate: bool, saturation: engine.Saturation, *, context: tuple, target: GpuTarget,
              traces: collections.OrderedDict) -> tuple[Hashable, Hashable] | None:
    """The key `_classed` holds the record of `declaration`'s class at `shapes` by (`_shape_of`'s, beside the
    context and the rule sets it admits), from its trace alone, and the literals its opaque equations read,
    which a class's key does not hold (each tile's own, `Opaque.literals`); None where the sizes are no
    class's (`_classed` derives them on their own)."""
    tile, admitted = _tile_of(declaration, names, walked_axes, shapes, accurate, saturation, context=context,
                              target=target, traces=traces)
    if not rules.sourced(admitted):
        return None
    shaped = _shape_of(tile, (tile.context, tuple(sets.name for sets in admitted)))
    if shaped is None or _canonical(shaped) is None:
        return None
    return shaped.key, tuple(tuple(None if value is None else terms.parameter_key(value)
                                   for value in opaque.literals) for opaque in tile.region.opaque)


@dataclasses.dataclass(frozen=True)
class _Tile:
    """A declaration traced at one tile (`_derived`): what derives its forms there, stores them, and binds a
    record over its region."""

    declaration: Reduction
    names: tuple[str, ...]
    walked_axes: Mapping[str, int]
    shapes: Mapping
    closed: jcore.Jaxpr
    region: terms.Region
    accurate: bool
    saturation: engine.Saturation
    began: float
    facts: Facts
    """The facts the tile's trace read (`_facts.recording`): what a class its own sizes seed holds."""
    context: tuple
    """What its caller read where it runs (`setting.context`), which keys its forms."""
    target: GpuTarget
    """The device its forms are priced for (`setting.target`), whose pricing facts `context` holds."""
    traces: collections.OrderedDict
    traced: tuple[int, int, int] = dataclasses.field(init=False)

    def __post_init__(self):
        # Capture the table sizes before extraction or binding appends entries.
        object.__setattr__(self, "traced", (len(self.region.params), len(self.region.literals),
                                            len(self.region.shapes)))

    @functools.cached_property
    def inventory(self):
        return stored.inventory(self.region)

    @property
    def rescaled(self) -> frozenset[str]:
        """The exponentials a stored rescale may read (`stored._operated`)."""
        return frozenset() if self.declaration.rescale is None else frozenset(EXPONENTIALS.values())

    def assembled(self, spent: float = 0.0) -> Callable[..., _Forms]:
        """The forms a record's decoded terms assemble over the region (`_assembled`), timed from the tile's
        trace less `spent` (a class's canonical derivation the tile waited on, its own report's)."""
        return functools.partial(_assembled, region=self.region, closed=self.closed,
                                 walked_leaves=_walked_leaves(self.closed, self.names, self.walked_axes),
                                 began=self.began + spent)


def _held(tile: _Tile, admitted: tuple[rules.Rules, ...]) -> tuple[_Forms, dict | None]:
    """The forms at `tile`, stored or derived afresh and stored, and the record the store read or wrote
    (none where it reads and writes none). Under the extractor's oracle (`Passes.checked`, which `context`
    keys) an entry is one a derivation the oracle held wrote, keyed by the oracle's own inputs too
    (`extract.oracle`): its verdict, a function of the e-graph the key derives and of those, is the same
    evidence read as derived; a derivation it refuses (`extract.Dearer`, a solve HiGHS ends short) writes
    none."""
    declaration, names, shapes = tile.declaration, tile.names, tile.shapes
    # Stored across processes, keyed by everything the forms read (`stored.key`), its sets by their names
    # where the source registers them all (`rules.sourced`). Both derive from the one live set of rules.
    sourced = [sets.name for sets in admitted]
    name = None if not rules.sourced(admitted) else stored.key(tile.closed, tile.inventory, sourced, (
        names, tuple(sorted(tile.walked_axes.items())),
        tuple((n, tuple(shapes[n][0]), np.dtype(shapes[n][1]).name) for n in names), tile.accurate,
        (tile.saturation.growth, tile.saturation.depth), declaration.walked, declaration.exponent,
        tuple(sorted(declaration.ranges.items())), declaration.exact, declaration.rescale is None,
        declaration.lag, tile.context, extract.solver(exact=declaration.exact)))
    if name is not None and (
            read := stored.loaded(name, tile.region, tile.assembled(), rescaled=tile.rescaled)) is not None:
        return read
    made = _derived_afresh(tile, admitted)
    if name is None:
        records.record_stored("unstorable")
        return made, None
    return made, stored.stored(name, made.region, *tile.traced, _encoded(made))


def _derived_afresh(tile: _Tile, admitted: tuple[rules.Rules, ...]) -> _Forms:
    """Declare each schedule once per thread and saturate a fresh graph for the tile."""
    derivation = _schedule_for(tile.region, rescaled=tile.declaration.rescale is not None)
    own = _sets()
    with engine.fresh_graph(derivation.walking, own.plain, rules.FACTS, derivation.shapes, own.floored,
                             derivation.decoupled.ruleset, *(sets.ruleset for sets in admitted)) as graph:
        return _derived_on(graph, tile, admitted, derivation)


def _derived_on(graph: EGraph, tile: _Tile, admitted: tuple[rules.Rules, ...],
                derivation: _DerivationSchedule) -> _Forms:
    region, closed, names, walked_axes = tile.region, tile.closed, tile.names, tile.walked_axes
    bound = _register(graph, region, closed, names, walked_axes, moments=derivation.moments)

    def ref(term: Term) -> Term:
        return bound.get(terms.key(term), term)

    graph.run(derivation.walking.saturate())
    _register_local_opaques(graph, region, derivation.walking, bound)
    graph.run(_sets().plain.saturate())
    reductions = _walked_reductions(graph, region, ref)
    if tile.declaration.lag is not None and not _lag_cancels(region, reductions, tile.declaration.lag):
        raise Refused(f"a walk lagging its maximum by {tile.declaration.lag} returns that maximum, or reads "
                      "it in an output other than a quotient of two of its walked sums, which its lagging "
                      "anchor leaves stale")
    _register_reduction_slots(graph, region, reductions, bound, moments=derivation.moments,
                              lag=tile.declaration.lag)
    outputs = list(region.outputs)
    along = [term is not None and _walked(graph, ref(term)) for term in outputs]
    for term, is_along in zip(outputs, along, strict=True):
        if is_along and term is not None and not _holds(graph, local(ref(term))):
            raise Refused("an output along the walked axis reads a walked reduction: no tile holds it")
    def derivation_roots(sub: Callable[[Term], Term]) -> list[Term]:
        states = list(map(sub, reductions))
        return [*(state.stepped() for state in states), *(state.merged() for state in states),
                *(sub(term).finished() for term, is_along in zip(outputs, along, strict=True)
                  if term is not None and not is_along)]

    roots = derivation_roots(ref)
    bundle = Term.bundle(Vec[Term](*roots) if roots else Vec[Term].empty())
    graph.register(bundle)
    schedule = cost.walk(tile.target)
    floors = _floors(graph, region, reductions)
    facts = seq(rules.FACTS.saturate(), derivation.shapes.saturate(), derivation.walking.saturate(),
                _sets().floored.saturate())
    _decoupled_through(graph, region, facts, derivation.decoupled)
    saturated = engine.saturate(graph, region, (*admitted, derivation.decoupled),
                                 tile.saturation, facts)
    # Each step a rule wrote as a mainloop's accumulator or its own addition takes it, its parts extracted
    # with the forms.
    def stated(part, reduction: Term) -> bool:
        return graph.lookup_function_value(part(ref(reduction).stepped())) is not None

    accumulating = [index for index, reduction in enumerate(reductions) if stated(weighed, reduction)]
    adding = [index for index, reduction in enumerate(reductions) if stated(summand, reduction)]
    rescaling = [index for index, reduction in enumerate(reductions) if stated(rescaled_by, reduction)]
    parts = [part(ref(reductions[index]).stepped()) for index in range(len(reductions))
             for part in ((*((rescaled_by,) if index in rescaling else ()), weighed, weighted)
                          if index in accumulating
                          else (rescaled_by, summand, summed_terms) if index in adding else ())]
    merging = [index for index, reduction in enumerate(reductions)
               if graph.lookup_function_value(merge_factors(ref(reduction).merged())) is not None]
    parts += [part(ref(reductions[index]).merged()) for index in merging
              for part in (merge_factors, merge_second)]
    if parts:
        bundle = Term.bundle(Vec[Term](*roots, *parts))
        graph.register(bundle)
    chosen, after = engine.extracted(graph, bundle, _priced(cost.model(region, schedule), schedule),
                                     exact=tile.declaration.exact, checked=ALGEBRA.value.checked)
    held = iter(chosen[len(roots):])
    accumulated, added = [], []
    for index in range(len(reductions)):
        accumulated.append(((next(held) if index in rescaling else None), next(held), next(held))
                           if index in accumulating else None)
        added.append((next(held), next(held), next(held)) if index in adding else None)
    merged = [(next(held), next(held)) if index in merging else None for index in range(len(reductions))]
    chosen = chosen[:len(roots)]
    if not math.isfinite(after.value):
        # The first root whose form keeps one of the derivation's readings: none in the language.
        unwritten = next(root for root, form in zip(derivation_roots(lambda term: term), chosen, strict=True)
                         if any(terms.made_by(term) in _READINGS for term in terms.subterms(form)))
        raise Refused(f"no rule writes {unwritten} in the language: a walked reduction read other than by a "
                      "monoid or a decoupled exponent")
    report = engine.reported(graph, region.equations, saturated, tile.began, after.value)
    count = len(reductions)
    steps, merges, finished = chosen[:count], chosen[count:2 * count], iter(chosen[2 * count:])
    finishes = tuple(None if term is None or is_along else next(finished)
                     for term, is_along in zip(outputs, along, strict=True))
    walked_leaves = _walked_leaves(closed, names, walked_axes)
    if (unread := _unread(finishes, merges, walked_leaves)) is not None:
        raise Refused(unread)
    return _Forms(region, reductions, tuple(steps), tuple(merges), finishes, tuple(along), tuple(outputs),
                  walked_leaves, tuple(closed.consts), report, tuple(accumulated), tuple(added),
                  tuple(merged), floors)


def _walked_leaves(closed, names: tuple[str, ...], walked_axes: Mapping[str, int]) -> frozenset[int]:
    """The region's leaves the walked operands occupy (`_Forms.walked_leaves`), past its captured
    constants."""
    first = len(closed.consts)
    return frozenset(first + index for index, name in enumerate(names) if name in walked_axes)


def _unread(finishes: Sequence[Term | None], merges: Sequence[Term],
            walked_leaves: frozenset[int]) -> str | None:
    """Why a finish or a merge reads a walked operand, which no tile holds there; None where none does."""
    if any(form is not None and _reads_leaves(form) & walked_leaves for form in finishes):
        return "an output reads a walked operand outside every walked reduction"
    if any(_reads_leaves(form) & walked_leaves for form in merges):
        return "a merge reads a walked operand: no tile is there to read"
    return None


_TERMS = ("reductions", "steps", "merges")
"""The forms' fields of terms (`_Forms`), each a tuple of them."""
_PARTS = ("accumulated", "added", "merged")
"""The forms' fields of a reduction's mainloop parts (`_Forms`), each a tuple of a part's terms or None."""


def _encoded(made: _Forms) -> Callable[..., Mapping[str, object]]:
    """`made`'s forms as the store writes them (`stored.stored`), given its codec: each term by `term` (its
    index in the entry's table), a term or None by `maybe`, a value by `value`; its region traced again on
    reading."""
    def encoded(*, term: Callable, maybe: Callable, value: Callable) -> Mapping[str, object]:
        report = made.report
        return {**{field: [term(form) for form in getattr(made, field)] for field in _TERMS},
                "finishes": [maybe(form) for form in made.finishes],
                **{field: [None if part is None else [maybe(form) for form in part]
                           for part in getattr(made, field)] for field in _PARTS},
                "floors": [value(floor) for floor in made.floors],
                "mapped": list(made.mapped),
                "report": [report.equations, list(report.admitted),
                           [list(pair) for pair in sorted(report.fired.items())],
                           list(report.limits), report.iterations, report.nodes, report.limited,
                           value(report.before), value(report.after)]}
    return encoded


def _assembled(record: Mapping, *, decoded: stored._Decoded, value: Callable, region: terms.Region, closed,
               walked_leaves: frozenset[int], began: float) -> _Forms:
    """The forms a stored `record` holds (`stored.loaded`) over `region`, `closed`'s region (its appended
    parameters, literals and terms already decoded beside it): each form by its term's index, reading only
    the states its form reads (`decoded`'s sides: a region's term none, a step's, a step's parts' and a
    finish's the walk's own, a merge's and its factors' either walk's), each count, part's arity and report's
    field the forms state, a finish for each output a tile's walk finishes (none for a literal or a mapped
    one) and no finish or merge reading a walked operand (`_unread`, of `walked_leaves`), as a derivation
    holds them (`ValueError` otherwise); its report the derivation's as stored, reused
    (`AlgebraReport.reused`), its seconds the reading's."""
    count = len(record["reductions"])
    outputs = len(region.outputs)
    counts = (len(record["steps"]), len(record["merges"]), *(len(record[field]) for field in _PARTS))
    if (counts != (count,) * 5 or (len(record["finishes"]), len(record["mapped"])) != (outputs, outputs)
            or len(record["floors"]) != len(record["reductions"])
            or not all(isinstance(mapped, bool) and not (mapped and output is None)
                       for mapped, output in zip(record["mapped"], region.outputs, strict=True))):
        raise ValueError("an entry whose forms' counts are not its region's")
    equations, admitted, fired, limits, iterations, nodes, limited, before, after = record["report"]
    if not (all(isinstance(held, list) for held in (admitted, fired, limits))
            and all(stored.integral(number) for number in (equations, iterations, nodes, *limits))
            and len(limits) == 2 and isinstance(limited, bool)
            and all(isinstance(name, str) for name in admitted)
            and all(isinstance(pair, list) and len(pair) == 2 and isinstance(pair[0], str)
                    and stored.integral(pair[1]) for pair in fired)):
        raise ValueError("an entry whose report is not a derivation's")
    floors = tuple(map(value, record["floors"]))
    before, after = value(before), value(after)
    if not all(number is None or isinstance(number, numbers.Real) for number in (*floors, before, after)):
        raise ValueError("an entry whose floors or costs are not numbers")
    report = engine.AlgebraReport(equations, tuple(admitted), dict(fired), tuple(limits), iterations, nodes,
                                   limited, before, after, time.perf_counter() - began, reused=True)

    def parts(field: str, sides: tuple[int, ...], arity: int, optional: frozenset[int]) -> tuple:
        # Each part of a reduction's, None or `arity` terms, the ones `optional` places may be None.
        made = []
        for part in record[field]:
            if part is not None and len(part) != arity:
                raise ValueError(f"a {field} part of {len(part)} terms, not {arity}")
            made.append(None if part is None else tuple(
                decoded.maybe(form, sides=sides) if at in optional else decoded(form, sides=sides)
                for at, form in enumerate(part)))
        return tuple(made)

    reductions = tuple(decoded(form, sides=()) for form in record["reductions"])
    merges = tuple(decoded(form, sides=(0, 1)) for form in record["merges"])
    finishes = tuple(decoded.maybe(form, sides=(0,)) for form in record["finishes"])
    if any((form is None) != (output is None or mapped)
           for form, output, mapped in zip(finishes, region.outputs, record["mapped"], strict=True)):
        raise ValueError("an entry whose finishes are not its outputs'")
    if (unread := _unread(finishes, merges, walked_leaves)) is not None:
        raise ValueError(unread)
    return _Forms(region, reductions, tuple(decoded(form, sides=(0,)) for form in record["steps"]),
                  merges, finishes, tuple(record["mapped"]), tuple(region.outputs), walked_leaves,
                  tuple(closed.consts), report, parts("accumulated", (0,), 3, frozenset({0})),
                  parts("added", (0,), 3, frozenset()), parts("merged", (0, 1), 2, frozenset()),
                  floors)


SIZED_PARAMETERS = ("shape", "new_sizes", "slice_sizes")
"""The parameters an equation states extents by (a broadcast's, a reshape's, a dynamic slice's): symbols in a
class's key (`_shape_of`), and its canonical sizes' mapped to another size of the class (`_classed`); every
other parameter's value its own."""


@dataclasses.dataclass(frozen=True)
class _Shape:
    """A traced region's structure as a class of its sizes keys it (`_shape_of`): its key, the extents past
    one it holds in the order they are first read (each a symbol in the key), and whether a fact a derivation
    states reads each one's power (`_summed`), which the key then holds."""

    key: Hashable
    sizes: tuple[int, ...]
    summed: tuple[bool, ...]


class Diverged(AssertionError):
    """A class's forms bound at sizes of it state tables a derivation afresh there does not (`_checked`): the
    facts its key reads of the sizes (`_shape_of`) do not hold every fact a derivation states of them."""


def _shape_of(tile: _Tile, parts: Hashable) -> _Shape | None:
    """`region`'s structure (`closed`'s, read beside `parts`, held as they are) with each extent past one a
    symbol, numbered as first read, and what the facts a derivation states read of its sizes beside them:
    the power of two (`rules.log2_of`) of each symbol a reduction or a product sums along (`_summed`: no
    rule reads another's), the order of their values (a table built in it, `engine._products`, and what
    an extraction weighs one extent against another by), each reduction's length's power and whether it
    counts exactly, and each product's contracted length's power and whether it is at most 256
    (`engine.reduced`, `engine.contracted`, the facts' own); every other value its own.
    Two regions of one key differ in their sizes alone, and a derivation states of each the same facts but
    for its extents (an extent of none or one its own in the key), each rule reading an extent only as one
    (equal to another, ordered, a summed one's power): forms derived at one compute the declaration at the
    other (`_classed`). An equation outside the language is keyed by its primitive and its parameters as
    they are (a platform's index, which a wide CPU sum's switch reads), so two regions of one key hold it
    alike. None where such a parameter is a part a key holds by identity, as any other, or where a captured
    constant is one no host holds (an outer trace's)."""
    closed, region = tile.closed, tile.region
    if not all(isinstance(const, (np.ndarray, np.generic, bool, int, float)) for const in closed.consts):
        return None
    written = tile.inventory
    if written is None:
        return None
    inventory, at = written

    def named(key) -> tuple[int, int | str]:
        # A term by its index in the inventory's table, read in no text (a term's text is its whole tree's).
        return (0, at[key]) if key in at else (1, repr(key))

    sizes: dict[int, int] = {}

    def symbol(size) -> int | tuple[str, int]:
        size = int(size)
        return size if size < 2 else ("extent", sizes.setdefault(size, len(sizes)))

    table, outputs, opaque, shaped, params = inventory
    shaped = [[term, [symbol(size) for size in extent]] for term, extent in shaped]
    params = [(name, {field: (tuple(symbol(size) for size in value)
                              if field in SIZED_PARAMETERS and value is not None else value)
                      for field, value in values.items()}) for name, values in params]
    coarse = [(engine.reduced(region, term), engine.contracted(region, term)) for term, _ in region.shapes]
    held = list(sizes)
    summed = _summed(region)
    outside = [(each.equation.primitive.name, each.equation.params) for each in region.opaque]
    stated = terms.plain_key((
        stored.written_digest(table, outputs, opaque), outside, shaped, params, coarse,
        [max(size - 1, 0).bit_length() if size in summed else None for size in held],
        sorted(range(len(held)), key=held.__getitem__), region.leaves, region.depth, region.equations,
        [stored.encoded_value(np.asarray(value)) for value in region.literals],
        [stored.encoded_value(np.asarray(value)) for value in region.literal_outputs],
        sorted((named(key), np.dtype(dtype).name) for key, dtype in region.dtypes.items()),
        sorted((named(key), repr(held_bound)) for key, held_bound in region.magnitudes.items()),
        sorted((named(key), repr(apart)) for key, apart in region.floors.items()),
        sorted(map(named, region.nonnegative)), sorted(map(named, region.unplaced_full_fp32)),
        [(terms.key(narrow), terms.key(original)) for narrow, original in region.exact_roundtrips],
        sorted((index, repr(product)) for index, product in region.products.items()),
        sorted(region.stock.items()), len(closed.jaxpr.constvars),
        [stored.encoded_value(np.asarray(const)) for const in closed.consts]))
    return None if stated is None else _Shape((stated, parts), tuple(held),
                                              tuple(size in summed for size in held))


def _summed(region: terms.Region) -> set[int]:
    """The extents a reduction of `region` reduces along or a product of it contracts: the ones whose power a
    fact a derivation states reads (a sum's or a contraction's length, `engine.reduced`, `engine.contracted`,
    and `rules.log2_of` of a sum's or a contraction's axis, as a rule's new sum or product sums along one of
    them), every other extent read by a rule only as itself (equal to another or not)."""
    found: set[int] = set()
    for term, _ in region.shapes:
        if (args := terms.args_of(term, Term.reduce)) is not None:
            axes = region.params[terms.integer(args[3])][1]["axes"]
        elif (args := terms.args_of(term, Term.dot)) is not None:
            (axes, _), _ = region.params[terms.integer(args[2])][1]["dimension_numbers"]
        else:
            continue
        operand = region.shape(args[0])
        found.update(int(operand[axis]) for axis in axes)
    return found


def _canonical(shaped: _Shape) -> tuple[int, ...] | None:
    """The canonical sizes of a class (`_shape_of`'s, of its extents past one), each above the one below it,
    so their order holds: a summed extent (`_Shape.summed`) the top of its power of two's range (`2**p`, `p`
    its `rules.log2_of`), less one for each summed extent of its power above it; any other the greatest power
    of two below the extent above it, or past the largest summed one the least power of two above the extent
    below it, so a class of powers of two derives at sizes it holds. None where a summed extent falls out of
    its range or the order does not hold. A function of the class alone: every size of it derives at the
    same sizes, whichever the process derives first."""
    order = sorted(zip(shaped.sizes, shaped.summed, strict=True))
    above: collections.Counter[int] = collections.Counter()
    canonical: dict[int, int] = {}
    for size, summed in reversed(order):
        if summed:
            power = (size - 1).bit_length()
            canonical[size] = (1 << power) - above[power]
            above[power] += 1
    top = max((place for place, (_, summed) in enumerate(order) if summed), default=-1)
    floor = canonical[order[top][0]] if top >= 0 else 1
    for size, _ in order[top + 1:]:
        canonical[size] = floor = 1 << floor.bit_length()
    ceiling = 1
    for size, summed in reversed(order[:top + 1]):
        if not summed:
            if ceiling <= 2:
                # No power of two past one under it: the class's order holds at no canonical sizes.
                return None
            canonical[size] = 1 << ((ceiling - 1).bit_length() - 1)
        ceiling = canonical[size]
    floor = 1
    for size, summed in order:
        if canonical[size] <= floor or (summed and canonical[size] <= 1 << ((size - 1).bit_length() - 1)):
            return None
        floor = canonical[size]
    return tuple(canonical[size] for size in shaped.sizes)


def _resized(values: Mapping, sizes: Mapping[int, int]) -> dict:
    """A parameter's `values` with each extent of its sized fields (`SIZED_PARAMETERS`) its size in `sizes`
    (one past none its own)."""
    return {field: (tuple(int(size) if int(size) < 2 else sizes[int(size)] for size in value)
                    if field in SIZED_PARAMETERS and value is not None else value)
            for field, value in values.items()}


def _classed(tile: _Tile, admitted: tuple[rules.Rules, ...], classes: collections.OrderedDict
             ) -> _Forms | None:
    """The forms at `tile` its class's canonical sizes hold (`_canonical`), bound over its region as a stored
    entry's are (`stored.bound`, each appended parameter's extents mapped to its sizes, `_resized`): the same
    forms for every size of a class however a process came to them, one derivation a class. A class's record
    is held in `classes` by the class's key (its traced structure and parts, `_shape_of`, `context` among
    them: never by the canonical sizes alone, whose trace may read what a shape does not), through
    `_cache.holding`, with the facts its canonical trace read checked where it is taken; a size of a known
    class traces nothing more, an unknown one derives its class (`_class_record`). A size other than the
    canonical ones is held by the oracle to a derivation afresh there (`_checked`). None where the class has
    no canonical sizes or record; where a set the source does not register is admitted (a set registered at
    run time states no class's contract, `rules.sourced`)."""
    if not rules.sourced(admitted):
        return None
    parts = (tile.context, tuple(sets.name for sets in admitted))
    shaped = _shape_of(tile, parts)
    sizes = None if shaped is None else _canonical(shaped)
    if shaped is None or sizes is None:
        return None
    # The canonical sizes asked themselves derive in the making, their own forms taken as they are.
    own: list[_Forms] = []
    began = time.perf_counter()
    record = _cache.holding(classes, shaped.key,
                            lambda: _class_record(tile, admitted, parts, shaped, sizes, own), FORMS_HELD)
    if own:
        return own[0]
    if record is None:
        return None
    spent = time.perf_counter() - began
    back = dict(zip(sizes, shaped.sizes, strict=True))
    made = stored.bound(record, tile.region, tile.assembled(spent), rescaled=tile.rescaled,
                        resized=None if sizes == shaped.sizes else functools.partial(_resized, sizes=back))
    if ALGEBRA.value.checked and sizes != shaped.sizes:
        # A size the class's record was derived at binds it unresized: nothing for the oracle to hold.
        _checked(record, back, tile, admitted)
    return made


def _class_record(tile: _Tile, admitted: tuple[rules.Rules, ...], parts: Hashable, shaped: _Shape,
                  sizes: tuple[int, ...], own: list[_Forms]) -> dict | None:
    """A class's record (`stored.record_of`'s, the one the store read or wrote where it did), its forms
    derived at its canonical `sizes` (`_held`): `tile`'s own where they are its sizes (its forms put in
    `own`, the facts its trace read recorded as this making's), else the declaration traced there (a probe of
    sizes no caller asked for: whatever it raises leaves the class to each size's own derivation), held to
    the class's key and to those sizes, its report recorded as a derivation's and timed apart. None where it
    does not hold or the codec states no record."""
    there = tile
    if sizes == shaped.sizes:
        replay(tile.facts)
    else:
        to = dict(zip(shaped.sizes, sizes, strict=True))
        shapes = {name: (tuple(int(size) if int(size) < 2 else to[int(size)] for size in shape), dtype)
                  for name, (shape, dtype) in tile.shapes.items()}
        began = time.perf_counter()
        try:
            # Within the class's making, whose recording holds what this trace reads. A declaration's own
            # code may refuse sizes it was never written for (a shape JAX's ops reject, an index past one).
            closed, region = _traced(tile.declaration, tile.names, shapes, tile.context, tile.traces)
        except (TypeError, ValueError, IndexError) as untraced:
            _log.info("a class's canonical sizes do not trace, derived at its own: %s", untraced)
            return None
        there = dataclasses.replace(tile, shapes=shapes, closed=closed, region=region, began=began, facts={})
        traced_there = _shape_of(there, parts)
        if traced_there is None or traced_there.key != shaped.key or traced_there.sizes != sizes:
            return None
    made, record = _held(there, admitted)
    if there is tile:
        own.append(made)
    else:
        records.record_rewrite(made.report)
    if record is not None:
        return record
    try:
        return stored.record_of(made.region, *there.traced, _encoded(made))
    except stored.Unstated as unstated:
        _log.info("a class's forms not bound past its canonical sizes: %s", unstated)
        return None


def _checked(record: Mapping, back: Mapping[int, int], tile: _Tile,
             admitted: tuple[rules.Rules, ...]) -> None:
    """The oracle's hold of a class's `record` bound at `tile` (`_classed`'s, its extents mapped by `back`)
    to a derivation of its own there (`_held`: stored where the oracle held one, else derived afresh): the
    tables it appends are the ones the class's bound (each fact it states of these sizes the one the class's
    canonical sizes stated, mapped); `Diverged` otherwise."""
    _, original = _traced(tile.declaration, tile.names, tile.shapes, tile.context, tile.traces)
    own = dataclasses.replace(tile, region=original)
    made, fresh = _held(own, admitted)
    if fresh is None:
        try:
            fresh = stored.record_of(made.region, *own.traced, _encoded(made))
        except stored.Unstated as unstated:
            _log.info("a class's tables not held to a derivation's: %s", unstated)
            return
    bound = [stored.encoded_parameter(primitive, _resized(values, back))
             for primitive, values in map(stored.parameter, record["params"])]
    if (fresh["params"], fresh["literals"]) != (bound, record["literals"]):
        raise Diverged(f"a class's tables at {tile.shapes} are not a derivation's there")


def _decoupled_through(graph: EGraph, region: terms.Region, facts: Schedule, decoupled: rules.Rules) -> None:
    """The derivation's readings run through `region`'s terms alone first (`decoupled`, its facts saturated
    after each pass): each reading meets the language at the region's depth, before the engine's sets grow
    the graph toward their limits, so a limit the engine reaches never stops a form."""
    for _ in range(4 * max(region.depth, 1) + 8):
        graph.run(facts)
        if not graph.run(decoupled.ruleset).updated:
            break
    graph.run(facts)


def _register_reduction_slots(graph: EGraph, region: terms.Region, reductions: tuple[Term, ...],
                              bound: Mapping[Hashable, Term], *, moments: bool = True,
                              lag: float | None = None) -> None:
    """Assign each walked reduction its state slot, retype, state shapes and broadcast layouts, and the moment
    rules' resources where a walked sum reads the walk beyond its tile (a central moment)."""
    def ref(term: Term) -> Term:
        return bound.get(terms.key(term), term)

    facts: list = []
    sides = (_bind.int_lit(0), _bind.int_lit(1))
    for index, term in enumerate(reductions):
        handle, place = ref(term), _bind.int_lit(index)
        facts.append(_bind.sets(slot, handle, to=place))
        region.params.append((jax.lax.convert_element_type_p, {
            "new_dtype": region.dtypes[terms.key(term)], "weak_type": False, "sharding": None}))
        facts.append(_bind.sets(retype, place, to=len(region.params) - 1))
        extent = _bind.shape_vec(region.shape(term))
        facts.extend(_bind.sets(rules.shape, Term.state(place, side), to=extent) for side in sides)
        if _role(term) == "max":
            facts.extend(_lag_facts(region, term, handle, lag))
    facts.extend(_lift_facts(graph, region, reductions, bound))
    _bind.register(graph, *facts)
    if moments and any(_holds(graph, summed(ref(reduction))) and not _holds(graph, local_of(ref(reduction)))
                       and graph.lookup_function_value(anchored(ref(reduction))) is None
                       for reduction in reductions):
        derive_moments.register_moment_resources(graph, region, reductions, walked, bound)


def _axis_moves(primitive, params: Mapping, layout: tuple | None) -> tuple[list[int | None], ...] | None:
    """Where each axis of each operand of an equation of `primitive` at `params` lies in its output, its
    operands' `layout` (`Region.layouts`): a layout's (a broadcast's, a transpose's, a squeeze's or reshape's
    moving unit axes alone, None for each axis it moves otherwise), a reduction's (None where it reduces), a
    product's (its batch axes, then each operand's free axes, None where it contracts); None for an operation
    that moves no axis (an entrywise one's), one stated nowhere, or one whose operands' layout is not held.
    The one statement of these moves, which the rules' facts (`_param_move_facts`) and a lag's placement of
    its scales (`_Anchored`) read."""
    declared = terms.OPERATIONS.get(primitive)
    kind = None if declared is None else declared.kind
    if primitive is jax.lax.broadcast_in_dim_p:
        return ([int(axis) for axis in params["broadcast_dimensions"]],)
    if primitive is jax.lax.transpose_p:
        permutation = list(params["permutation"])
        return ([permutation.index(axis) for axis in range(len(permutation))],)
    if layout is None:
        return None
    if primitive in (jax.lax.squeeze_p, jax.lax.reshape_p):
        pairs = dict(_moved(primitive, params, layout))
        return ([pairs.get(axis) for axis in range(len(layout))],)
    if kind == "reduction":
        reduced = {int(axis) for axis in params["axes"]}
        return ([None if axis in reduced else axis - sum(other < axis for other in reduced)
                 for axis in range(layout[0])],)
    if kind == "product":
        contracted, batch = params["dimension_numbers"]
        free = [[axis for axis in range(rank) if axis not in contracted[at] and axis not in batch[at]]
                for at, rank in enumerate(layout)]
        return tuple([batch[at].index(axis) if axis in batch[at] else None if axis in contracted[at]
                      else len(batch[at]) + sum(map(len, free[:at])) + free[at].index(axis)
                      for axis in range(rank)] for at, rank in enumerate(layout))
    return None


def _param_move_facts(region: terms.Region) -> list:
    """Build facts for how each parameter in `region.params` moves, reduces, or contracts axes, each of
    indices alone (`_bind.fact`), as `_axis_moves` states them."""
    fact = _bind.fact
    facts = []
    layouts = region.layouts
    for index, (primitive, params) in enumerate(region.params):
        declared = terms.OPERATIONS.get(primitive)
        kind = None if declared is None else declared.kind
        if kind in ("binary", "unary", "comparison", "cast"):
            facts.append(fact(keeps, index))
            continue
        moves = _axis_moves(primitive, params, layouts.get(index))
        if moves is None:
            continue
        if kind == "product":
            sides = ((left_of, contracts_left), (right_of, contracts_right))
            for side, (placed, contracting) in enumerate(sides):
                facts.extend(fact(contracting, index, axis) if to is None else fact(placed, index, axis, to)
                             for axis, to in enumerate(moves[side]))
        else:
            moving = reduces if kind == "reduction" else lays
            facts.extend(fact(moving, index, axis, to) for axis, to in enumerate(moves[0]) if to is not None)
    return facts


def _register(graph: EGraph, region: terms.Region, closed, names, walked_axes, *,
              moments: bool = True) -> dict[Hashable, Term]:
    """The facts the rules read that each parameter's own values state (the engine's, `engine.stated`, and
    the derivation's own), and each input's walked axis."""
    bound = engine.stated(graph, region)
    int_, holds = _bind.int_lit, _bind.holds

    def ref(term: Term) -> Term:
        return bound.get(terms.key(term), term)

    facts = _least_facts(region, bound)
    facts.extend(_param_move_facts(region))
    # A scalar anchor's axis (`scales`' -1) is none, through every equation.
    facts.extend(_bind.fact(moves, index, -1, -1)
                 for index in range(len(region.params)) for moves in (lays, reduces, left_of, right_of))
    for index in range(len(closed.jaxpr.constvars)):
        leaf = ref(Term.leaf(int_(index)))
        facts.extend((holds(local, leaf), holds(unwalked, leaf)))
    first = len(closed.jaxpr.constvars)
    for index, input_name in enumerate(names):
        leaf = ref(Term.leaf(int_(first + index)))
        facts.append(holds(local, leaf))
        if input_name in walked_axes:
            facts.append(_bind.sets(walked, leaf, to=walked_axes[input_name]))
        else:
            facts.append(holds(unwalked, leaf))
    for index, value in enumerate(region.literals):
        literal = ref(Term.literal(int_(index)))
        facts.extend((holds(local, literal), holds(unwalked, literal)))
        if not terms.typed_key(value) and np.all(np.asarray(value) == 0):
            facts.append(holds(zero, literal))
    if moments:
        facts.extend(derive_moments.moment_facts(region, bound))
    _bind.register(graph, *facts)
    return bound


def _least_facts(region: terms.Region, bound: Mapping[Hashable, Term]) -> list:
    """Each floating value's dtype's least finite value (`least`), stated of every value a walked maximum
    may anchor (its own, or one made from it: a broadcast, a difference), one literal a dtype: maxima of two
    dtypes are each corrected by their own, where one value for the whole program refused them."""
    int_, empty = _bind.int_lit, _bind.shape_vec(())
    floors: dict[np.dtype, int] = {}
    facts = []
    seen: set[Hashable] = set()
    for term, _ in list(region.shapes):
        named = terms.key(term)
        if named in seen:
            continue
        seen.add(named)
        dtype = region.dtypes.get(named)
        if dtype is None or not jnp.issubdtype(dtype, jnp.floating):
            continue
        if dtype not in floors:
            region.literals.append(np.asarray(jnp.finfo(dtype).min, dtype))
            floors[dtype] = len(region.literals) - 1
            literal = Term.literal(int_(floors[dtype]))
            region.shaped(literal, ())
            facts.append(_bind.sets(rules.shape, literal, to=empty))
        facts.append(_bind.sets(least, bound.get(named, term), to=floors[dtype]))
    return facts


def _moved(primitive, params, before: tuple) -> list[tuple[int, int]]:
    """The surviving axes of a squeeze or a reshape that only moves unit axes."""
    if primitive is jax.lax.squeeze_p:
        kept = [axis for axis in range(len(before)) if axis not in params["dimensions"]]
        return list(zip(kept, range(len(kept)), strict=True))
    after = params["new_sizes"]
    order = params["dimensions"] if params.get("dimensions") is not None else range(len(before))
    source = [axis for axis in order if before[axis] != 1]
    target = [axis for axis, size in enumerate(after) if size != 1]
    if [before[axis] for axis in source] != [after[axis] for axis in target]:
        return []
    return list(zip(source, target, strict=True))


def _laid_off(term: Term) -> Term:
    """`term` past the casts and layouts that make it, which change nothing it holds (`_peeled`'s term)."""
    return _peeled(term)[0]


def _guarded_total(term: Term, sums: set[Hashable], zero: Callable[[Term], bool]) -> Term | None:
    """The total an empty row's guard (`term`) selects: `jnp.where(total == 0, 1, total)` (or `total != 0`,
    its cases the other way), the total a walked sum (of `sums`, by key) of exponentials alone, which is zero
    only where its row is empty at any anchor (its largest weight 1 at the true maximum, at least 1 at one
    lagging within the lag), its exact comparison with zero (`zero`) of the very value it selects, laid out
    alike (`_peeled`: each entry compares the entry it selects), and the literal taken just where it is
    zero; None for any other term. A comparison with another value (`total > 2`), of another layout of the
    total (`where(A.T == 0, 1, A)`: another row's), or a total of other values (a contraction zero over zero
    values), reads the anchor's scale: the lag would move its rows."""
    selected = terms.args_of(term, Term.select)
    if selected is None:
        return None
    condition, outer = _peeled(selected[0])
    compared = terms.args_of(condition, Term.compare)
    if compared is None:
        return None
    otherwise, chosen = selected[1:]
    left, right = compared[0], compared[2]
    tested = right if zero(_laid_off(left)) else left if zero(_laid_off(right)) else None
    taken = {"eq": (chosen, otherwise), "ne": (otherwise, chosen)}.get(terms.text(compared[1]))
    if tested is None or taken is None or terms.made_by(_laid_off(taken[0])) != terms.ref(Term.literal):
        return None
    (total, laid), (held, inner) = _peeled(taken[1]), _peeled(tested)
    if terms.key(total) not in sums or terms.key(held) != terms.key(total) or laid != outer + inner:
        return None
    reduced = terms.args_of(total, Term.reduce)
    if reduced is None or terms.text(reduced[1]) != "sum":
        return None
    exponential = terms.args_of(_laid_off(reduced[0]), Term.unary)
    return taken[1] if exponential is not None and terms.text(exponential[1]) in ("exp", "exp2") else None


def _peeled(term: Term) -> tuple[Term, tuple]:
    """`term` past the casts and layouts that make it, and each of them, outermost first: two values of one
    term laid out by the same steps hold it alike at every entry."""
    steps = []
    while True:
        if (converted := terms.args_of(term, Term.convert)) is not None:
            steps.append(("convert", terms.integer(converted[1])))
            term = converted[0]
        elif (laid := terms.args_of(term, Term.shaped)) is not None:
            steps.append(("shaped", terms.text(laid[1]), terms.integer(laid[2])))
            term = laid[0]
        else:
            return term, tuple(steps)


def _lag_cancels(region: terms.Region, reductions: tuple[Term, ...], lag: float) -> bool:
    """Whether a walk may lag its maxima (`Reduction.lag`): every output that reads one is a quotient of two
    of its walked sums carrying one scale of the lagging anchor at each entry, which cancels: each side reads
    the maxima through the same exponentials alone, as factors, each exponential's axes placed alike in the
    quotient (`_Anchored.scale`), the denominator past an empty row's guard (`_guarded_total`); a maximum
    returned, read by an output any other way (its log-sum, an unnormalized sum), or sums of different
    anchors, exponents, scales or rows (`S(x) / S(y)`, `s[:, None] / s[None, :]`) would read the stale
    anchor. A cast on a side holds its scale where it holds the side's values where the anchor lags (by
    `lag`, `_Anchored.holds`): a narrowing one of a walked sum would overflow there."""
    anchored = _Anchored(region, reductions, lag)

    def cancels(output: Term) -> bool:
        if not anchored.reads(output):
            return True
        quotient = terms.args_of(_laid_off(output), Term.binary)
        if quotient is None or terms.text(quotient[1]) != "div":
            return False
        numerator = anchored.side(quotient[0], denominator=False)
        return bool(numerator) and numerator == anchored.side(quotient[2], denominator=True)

    return all(cancels(output) for output in region.outputs if output is not None)


def _placed(found: collections.Counter | None, axes: Sequence[int | None]) -> collections.Counter | None:
    """`found` (`_Anchored.scale`'s), each exponential's axes moved by `axes` (each axis's place after)."""
    if found is None:
        return None
    return collections.Counter({(named, tuple(None if axis is None else axes[axis] for axis in held)): count
                                for (named, held), count in found.items()})


class _Anchored:
    """What a walk's terms read of its maxima (`_lag_cancels`): whether a term reads one (`reads`), and the
    scale a lagging anchor leaves on it (`scale`, `side`)."""

    def __init__(self, region: terms.Region, reductions: tuple[Term, ...], lag: float):
        self.region = region
        self.lag = lag
        self.maxima = {terms.key(term) for term in reductions if _role(term) == "max"}
        self.sums = {terms.key(term) for term in reductions if _role(term) != "max"}
        self.shapes = {terms.key(term): shape for term, shape in region.shapes}
        self.layouts = region.layouts
        self.held: dict[Hashable, bool] = {}
        self.scales: dict[Hashable, collections.Counter | None] = {}

    def reads(self, term: Term) -> bool:
        named = terms.key(term)
        if named not in self.held:
            self.held[named] = named in self.maxima or any(
                self.reads(argument) for argument in terms.arguments(term) if isinstance(argument, Term))
        return self.held[named]

    def zero(self, term: Term) -> bool:
        literal = terms.args_of(term, Term.literal)
        return literal is not None and not np.any(np.asarray(self.region.literals[terms.integer(literal[0])]))

    def moved(self, term: Term) -> tuple[Term, list[int | None] | None] | None:
        """A cast's or a layout's operand, with where each of its axes lands in `term` (`_axis_moves`; None
        where the layout moves one of more than one entry otherwise, or the cast holds not its operand's
        range scaled by the lag, `holds`); None for any other term."""
        if (converted := terms.args_of(term, Term.convert)) is not None:
            axes: list[int | None] = list(range(len(self.shapes[terms.key(term)])))
            return converted[0], axes if self.holds(converted[0], term) else None
        if (laid := terms.args_of(term, Term.shaped)) is None:
            return None
        operand, (moves,) = laid[0], self.moves(terms.integer(laid[2])) or ([],)
        before = self.shapes[terms.key(operand)]
        if len(moves) != len(before) or any(to is None and size != 1
                                            for to, size in zip(moves, before, strict=True)):
            return operand, None
        return operand, moves

    def holds(self, operand: Term, cast: Term) -> bool:
        """Whether `cast` holds every value `operand` takes where the anchor lags: to a float as wide (its
        largest value at least the operand's), or `operand` an anchored weight (`weighed`: at most 1 at the
        true maximum, at most the lag's powers past it where the anchor lags) cast to a float whose reach
        holds those powers. A walked sum, or any value made of one, is a whole walk's accumulation no tile
        bounds: a narrowing cast of it may overflow where the anchor lags (`s / s.astype(float16)`)."""
        source, target = (self.region.dtypes.get(terms.key(each)) for each in (operand, cast))
        if target is None or not jnp.issubdtype(target, jnp.floating):
            return False
        if source is not None and jnp.issubdtype(source, jnp.floating) and (
                jnp.finfo(target).max >= jnp.finfo(source).max):
            return True
        powers = self.weighed(_laid_off(operand))
        return powers is not None and math.ceil(powers) + 1 <= engine.reach_of(target)

    def weighed(self, term: Term) -> float | None:
        """The powers of two past 1 the anchored weight `term` reaches where the anchor lags: an exponential
        of a value less the maximum it is walked against along its own rows (`exp(x - max(x))`, the maximum
        floored at a literal or not: at most 1 at the true maximum), times a positive literal `c` or not,
        reaching `lag c` of the exponential's units past 1; None for any other term (`exp((x + 4) -
        max(x))` reaches past 1 at the true maximum)."""
        exponential = terms.args_of(term, Term.unary)
        if exponential is None or terms.text(exponential[1]) not in ("exp", "exp2"):
            return None
        argument, factor = _laid_off(exponential[0]), 1.0
        product = terms.args_of(argument, Term.binary)
        if product is not None and terms.text(product[1]) == "mul":
            scaled = [(self.positive(scale), other) for scale, other in ((product[2], product[0]),
                                                                         (product[0], product[2]))]
            found, other = next((each for each in scaled if each[0] is not None), (None, argument))
            if found is None:
                return None
            factor, argument = found, _laid_off(other)
        difference = terms.args_of(argument, Term.binary)
        if difference is None or terms.text(difference[1]) != "sub":
            return None
        value, anchor = difference[0], difference[2]
        axes: list[int | None] = list(range(len(self.shapes[terms.key(anchor)])))
        while (step := self.moved(anchor)) is not None and step[1] is not None:
            anchor, axes = step[0], [None if axis is None else axes[axis] for axis in step[1]]
        floored = terms.args_of(anchor, Term.binary)
        if floored is not None and terms.text(floored[1]) == "max":
            anchor = next((side for side, other in ((floored[0], floored[2]), (floored[2], floored[0]))
                           if terms.made_by(_laid_off(other)) == terms.ref(Term.literal)), None)
            if anchor is None:
                return None
        reduced = terms.args_of(anchor, Term.reduce)
        if (reduced is None or terms.key(anchor) not in self.maxima or terms.text(reduced[1]) != "max"
                or terms.key(reduced[0]) != terms.key(value)):
            return None
        summed = set(terms.integers(reduced[2]))
        if axes != [axis for axis in range(len(self.shapes[terms.key(value)])) if axis not in summed]:
            return None
        units = 1.0 if terms.text(exponential[1]) == "exp2" else math.log2(math.e)
        return self.lag * factor * units

    def positive(self, term: Term) -> float | None:
        """The largest value of `term`, a literal of positive values alone; None for any other term."""
        literal = terms.args_of(_laid_off(term), Term.literal)
        if literal is None:
            return None
        values = np.asarray(self.region.literals[terms.integer(literal[0])], np.float64)
        held = values.size and np.all(values > 0) and np.all(np.isfinite(values))
        return float(values.max()) if held else None

    def moves(self, index: int) -> tuple[list[int | None], ...] | None:
        primitive, params = self.region.params[index]
        return _axis_moves(primitive, params, self.layouts.get(index))

    def scale(self, term: Term) -> collections.Counter | None:
        """The exponentials of a maximum `term` carries as factors, each with where its axes lie in `term`
        (None where reduced), counted: the scale a lag leaves on each entry of it, where it reads the maxima
        through them alone; None where it reads one otherwise."""
        named = terms.key(term)
        if named in self.maxima:
            return None
        if not self.reads(term):
            return collections.Counter()
        if named not in self.scales:
            self.scales[named] = None
            self.scales[named] = self._scaled(term, named)
        return self.scales[named]

    def _scaled(self, term: Term, named: Hashable) -> collections.Counter | None:
        if (step := self.moved(term)) is not None:
            return None if step[1] is None else _placed(self.scale(step[0]), step[1])
        if (unary := terms.args_of(term, Term.unary)) is not None:
            # An exponential held to 0 at its bound (`exp(where(x < m, x - m, 0))`) holds that bound at every
            # entry, which a lagging anchor is not: its entries past the anchor would weigh 1.
            if (terms.text(unary[1]) not in ("exp", "exp2")
                    or terms.args_of(_laid_off(unary[0]), Term.select) is not None):
                return None
            return collections.Counter({(named, tuple(range(len(self.shapes[named])))): 1})
        if (binary := terms.args_of(term, Term.binary)) is not None:
            left, right = (None if self.reads(side) and self.shapes[terms.key(side)] != self.shapes[named]
                           else self.scale(side) for side in (binary[0], binary[2]))
            if left is None or right is None:
                return None
            alike = left if left == right else None
            return {"mul": left + right, "div": None if right else left, "add": alike,
                    "sub": alike}.get(terms.text(binary[1]))
        if (reduced := terms.args_of(term, Term.reduce)) is not None and terms.text(reduced[1]) == "sum":
            moves = self.moves(terms.integer(reduced[3]))
            return None if moves is None else _placed(self.scale(reduced[0]), moves[0])
        if (dotted := terms.args_of(term, Term.dot)) is not None:
            moves = self.moves(terms.integer(dotted[2]))
            if moves is None:
                return None
            left, right = (_placed(self.scale(side), moves[at]) for at, side in enumerate(dotted[:2]))
            return None if left is None or right is None else left + right
        return None

    def side(self, term: Term, *, denominator: bool) -> collections.Counter | None:
        """A quotient's side's scale as the quotient holds it: a walked sum past its casts and layouts, or the
        denominator's empty row's guard of one (`_guarded_total`)."""
        axes: list[int | None] = list(range(len(self.shapes[terms.key(term)])))
        while (step := self.moved(term)) is not None and step[1] is not None:
            term, axes = step[0], [None if axis is None else axes[axis] for axis in step[1]]
        if step is not None:
            return None
        if terms.key(term) not in self.sums:
            total = _guarded_total(term, self.sums, self.zero) if denominator else None
            if total is None:
                return None
            term = total
        return _placed(self.scale(term), axes)


def _lag_facts(region: terms.Region, term: Term, handle: Term, lag: float | None) -> list:
    """A walked maximum's step's facts: it takes every tile's maximum (`prompt`), or, with a `lag`, the
    literal slot of the lag in the maximum's dtype (`lagging`), shaped and typed as a scalar of it."""
    if lag is None:
        return [_bind.holds(prompt, handle)]
    dtype = np.dtype(region.dtypes[terms.key(term)])
    region.literals.append(np.asarray(lag, dtype))
    index = len(region.literals) - 1
    literal = Term.literal(_bind.int_lit(index))
    region.shaped(literal, ())
    return [_bind.sets(lagging, handle, to=index), _bind.sets(rules.shape, literal, to=_bind.shape_vec(())),
            _bind.sets(rules.dtype, literal, to=dtype.name)]


def _register_local_opaques(graph: EGraph, region: terms.Region, walking: Schedule,
                            bound: Mapping[Hashable, Term]) -> None:
    """The outputs of equations outside the language (`terms.Opaque`), each over local, unwalked inputs alone:
    local themselves, in program order, so an equation over an earlier one's outputs reads them as local. An
    equation outside the language over a value the walk reads is refused: over a walked value its axis is
    unknown, and over one a walked reduction gave (a total's `log2`) no form computes it from the walk's
    state, where evaluating it from the operands would read them whole."""
    for opaque in region.opaque:
        inputs = [bound.get(terms.key(term), term) for term in opaque.inputs if term is not None]
        name = opaque.equation.primitive.name
        if any(_walked(graph, term) for term in inputs):
            raise Refused(f"{name}: an equation outside the language over a walked value")
        if not all(_holds(graph, local(term)) and _holds(graph, unwalked(term)) for term in inputs):
            raise Refused(f"{name}: an equation outside the language over a value a walked reduction gave")
        facts = [_bind.holds(fact, bound.get(terms.key(leaf), leaf))
                 for index in opaque.outputs
                 for leaf in (Term.leaf(i64(index)),)
                 for fact in (local, unwalked)]
        if facts:
            _bind.register(graph, *facts)
            graph.run(walking.saturate())


def _lift_facts(graph: EGraph, region: terms.Region, reductions: Sequence[Term],
                bound: Mapping[Hashable, Term]) -> list:
    """Each broadcast a rescaled sum may need (`lifts`), its parameters added to the region's table: a scalar
    anchor's to the sum's shape along no axis, a vector's along each of the sum's axes of its extent, of which
    the rules take the one its anchor's lies along (`anchored`). An anchor of more axes has none: its sum's
    correction is no broadcast of these, and the declaration is refused."""
    if not any(_role(reduction) == "max" for reduction in reductions):
        return []
    # In the region's order, which no size changes (a set's of their extents a hash's).
    anchors: dict[tuple[int, ...], None] = {}
    for term, extent in region.shapes:
        if (len(extent) <= 1 and extent not in anchors
                and _holds(graph, anchor(bound.get(terms.key(term), term)))):
            anchors[extent] = None
    if not anchors:
        return []
    lifted = set()
    facts = []
    for reduction in reductions:
        to = region.extents.get(terms.key(reduction))
        if to is None:
            continue
        for given in anchors:
            for at in ((-1,) if not given else tuple(axis for axis, extent in enumerate(to)
                                                      if extent == given[0])):
                if (given, tuple(to), at) in lifted:
                    continue
                lifted.add((given, tuple(to), at))
                dimensions = () if at < 0 else (at,)
                params = {"shape": tuple(to), "broadcast_dimensions": dimensions, "sharding": None}
                region.params.append((jax.lax.broadcast_in_dim_p, params))
                facts.append(set_(lifts(Vec[i64](*(i64(size) for size in given)),
                                        Vec[i64](*(i64(size) for size in to)), i64(at))).to(
                    i64(len(region.params) - 1)))
    return facts


def _walked(graph: EGraph, term: Term) -> bool:
    """Whether a value has a walked axis (`walked`)."""
    return graph.lookup_function_value(walked(term)) is not None


def _holds(graph: EGraph, fact) -> bool:
    try:
        graph.check(fact)
    except EggSmolError:
        return False
    return True


def _floors(graph: EGraph, region: terms.Region, reductions: Sequence[Term]) -> tuple[float | None, ...]:
    """Each walked maximum's floor where the declaration reads it only floored, `max(m, c)` at one finite
    literal value `c` (attention's `max(m, least)`), else None: the walk carries it floored from `c` (its
    identity, `init`), so each of its states is at least `c` (`at_least`) and a floor of one is the state
    itself (`_floored`), the per-step floor and the correction's shift dropped (row 3520: the hand walk
    carries its maximum floored from the least finite value)."""
    places = {terms.key(reduction): index for index, reduction in enumerate(reductions)
              if _role(reduction) == "max"}
    if not places:
        return (None,) * len(reductions)
    floors: dict[int, float] = {}
    barred = {places[terms.key(term)] for term in region.outputs
              if term is not None and terms.key(term) in places}

    def literal_of(term: Term) -> float | None:
        if (args := terms.args_of(term, Term.literal)) is None:
            return None
        value = np.asarray(region.literals[terms.integer(args[0])])
        return value.item() if value.shape == () and np.isfinite(value) else None

    for term, _ in region.shapes:
        if (args := terms.args_of(term, terms.LANGUAGE_REFS)) is None:
            continue
        for child in (arg for arg in args if isinstance(arg, Term)):
            if (index := places.get(terms.key(child))) is None:
                continue
            binary = terms.args_of(term, Term.binary)
            floor = None
            if binary is not None and terms.text(binary[1]) == "max":
                other = binary[2] if terms.key(binary[0]) == terms.key(child) else binary[0]
                floor = literal_of(other)
            if floor is None or floors.setdefault(index, floor) != floor:
                barred.add(index)
    held = {index: floor for index, floor in floors.items() if index not in barred}
    classes = {floor: number for number, floor in enumerate(dict.fromkeys(held.values()))}
    facts = []
    for literal, value in enumerate(region.literals):
        value = np.asarray(value)
        if value.shape == () and value.item() in classes:
            facts.append(set_(floor_of(Term.literal(i64(literal)))).to(i64(classes[value.item()])))
    facts.extend(set_(at_least(Term.state(i64(index), i64(side)))).to(i64(classes[floor]))
                 for index, floor in held.items() for side in (0, 1))
    _bind.register(graph, *facts)
    return tuple(held.get(index) for index in range(len(reductions)))


def _reads_leaves(form: Term) -> set[int]:
    """The region's leaves `form` reads."""
    return {terms.integer(args[0]) for term in terms.subterms(form)
            if (args := terms.args_of(term, Term.leaf)) is not None}
