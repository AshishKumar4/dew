"""Chan, Golub and LeVeque's walk of central second moments (`dew.algebra.derive`, docs/design/algebra.md
§6.9): the rules recognizing a weighted or masked variance or covariance along the walked axis, the rules
decoupling it (each side's count, first sums and central sum joined as references join them) and the
resources those rules read.

Split from `dew.algebra.derive` along the central-moment seam, taking `derive`'s shared walking predicates
(`local`, `summed`, `walked`, `zero`, `slot`) as parameters to keep imports one-way."""

from __future__ import annotations

from collections.abc import Hashable, Mapping

import jax
import jax.numpy as jnp
import numpy as np
from egglog import EGraph, String, Unit, Vec, eq, function, i64, rewrite, rule, set_, var, vars_

from dew.algebra import _bind, rules, terms
from dew.algebra.terms import Term


@function
def unit_array(term: Term) -> Unit: ...
"""A value of ones (a literal 1, or a layout or cast of one)."""


@function
def boolean(term: Term) -> Unit: ...
"""A boolean value (a mask)."""


@function
def nonnegative(term: Term) -> Unit: ...
"""A value proven nonnegative (`terms.Region.nonnegative`: declared or computed `>= 0`)."""


@function
def is_square(params: i64) -> Unit: ...
"""An `integer_pow` of exponent 2."""


@function
def inserts_axis(params: i64, axis: i64) -> Unit: ...
"""A broadcast or reshape inserting `axis` while keeping every other axis in order."""


@function
def identity_broadcast(params: i64) -> Unit: ...
"""A `broadcast_in_dim` keeping every axis in place (`broadcast_dimensions == range(rank)`)."""


@function(merge=lambda old, new: old)
def zero_of(term: Term) -> i64: ...
"""The literal index of 0 in `term`'s floating dtype."""


@function(merge=lambda old, new: old)
def one_of(term: Term) -> i64: ...
"""The literal index of 1 in `term`'s floating dtype."""


@function(merge=lambda old, new: old)
def filled(to: Vec[i64]) -> i64: ...
"""The `broadcast_in_dim` parameters lifting a scalar to shape `to`."""


@function(merge=lambda old, new: old)
def unreduced(to: Vec[i64], axis: i64) -> i64: ...
"""The `broadcast_in_dim` parameters lifting a shape without `axis` back to `to`."""


@function(merge=lambda old, new: old)
def comp_gt() -> i64: ...
"""The parameters index of `lax.gt_p`."""


@function
def positive_guard(term: Term) -> Unit: ...
"""A finite strictly positive constant (or a layout/cast of one), safe as a zero-count denominator guard."""


@function
def indicator(term: Term, mask: Term) -> Unit: ...
"""A 0/1 indicator of boolean `mask` (`mask.astype(dtype)` or `where(mask, 1, 0)`)."""


@function
def counts(total: Term, weight: Term, axis: i64) -> Unit: ...
"""`total` is the walked sum of local `weight` along `axis`."""


@function
def masked_counts(total: Term, mask: Term, axis: i64) -> Unit: ...
"""`total` is the walked sum of `mask`'s 0/1 indicator along `axis`."""


@function
def first_sum(total: Term, value: Term, weight: Term, axis: i64) -> Unit: ...
"""`total` is the walked sum of `weight * value` along `axis`."""


@function
def masked_first_sum(total: Term, value: Term, mask: Term, axis: i64) -> Unit: ...
"""`total` is the walked sum of `where(mask, value, 0)` along `axis`."""


@function
def safe_count(term: Term, count: Term) -> Unit: ...
"""`term` equals `count` wherever `count > 0` (`count` itself, or guarded against zero)."""


@function
def guarded_count(term: Term, count: Term) -> Unit: ...
"""`term` equals `count` wherever `count > 0` and a finite positive constant where `count == 0`."""


@function
def count_lifted(term: Term, count: Term, axis: i64) -> Unit: ...
"""`term` is `count` lifted across `axis` (`keepdims`)."""


@function
def safe_count_lifted(term: Term, count: Term, axis: i64) -> Unit: ...
"""`term` is a zero-safe `count` lifted across `axis` (`keepdims`)."""


@function
def guarded_count_lifted(term: Term, count: Term, axis: i64) -> Unit: ...
"""`term` is a zero-guarded `count` lifted across `axis` (`keepdims`)."""


@function
def first_lifted(term: Term, total: Term, value: Term, weight: Term, axis: i64) -> Unit: ...
"""`term` is `first_sum` `total` lifted across `axis` (`keepdims`)."""


@function
def masked_first_lifted(term: Term, total: Term, value: Term, mask: Term, axis: i64) -> Unit: ...
"""`term` is `masked_first_sum` `total` lifted across `axis` (`keepdims`)."""


@function
def mean_of(mu: Term, total: Term, count: Term, value: Term, weight: Term, axis: i64) -> Unit: ...
"""`mu` is the weighted mean `total / count` of `value` under `weight` along `axis`."""


@function
def masked_mean_of(mu: Term, total: Term, count: Term, value: Term, mask: Term, axis: i64) -> Unit: ...
"""`mu` is the masked mean `total / count` of `value` under `mask` along `axis`."""


@function
def mean_lifted(mu: Term, total: Term, count: Term, value: Term, weight: Term, axis: i64) -> Unit: ...
"""`mu` is `mean_of` broadcast along `axis` keeping all other axes in order."""


@function
def masked_mean_lifted(mu: Term, total: Term, count: Term, value: Term, mask: Term, axis: i64) -> Unit: ...
"""`mu` is `masked_mean_of` broadcast along `axis` keeping all other axes in order."""


@function
def centered(diff: Term, value: Term, total: Term, count: Term, weight: Term, axis: i64,
             sign: i64) -> Unit: ...
"""`diff` is `sign * (value - mean)` along `axis` under `weight`."""


@function
def masked_centered(diff: Term, value: Term, total: Term, count: Term, mask: Term, axis: i64,
                    sign: i64) -> Unit: ...
"""`diff` is `sign * (value - mean)` along `axis` under `mask`."""


@function
def centered_pair(term: Term, sx: Term, sy: Term, count: Term, x: Term, y: Term, weight: Term, axis: i64,
                  sign: i64) -> Unit: ...
"""`term` is `sign * (x - mu_x) * (y - mu_y)` along `axis` under `weight`."""


@function
def masked_centered_pair(term: Term, sx: Term, sy: Term, count: Term, x: Term, y: Term, mask: Term, axis: i64,
                         sign: i64) -> Unit: ...
"""`term` is `sign * (x - mu_x) * (y - mu_y)` along `axis` under `mask`."""


@function
def weighted_central(term: Term, sx: Term, sy: Term, count: Term, x: Term, y: Term, weight: Term, axis: i64,
                     sign: i64) -> Unit: ...
"""`term` is `sign * weight * (x - mu_x) * (y - mu_y)` along `axis`."""


@function
def masked_weighted_central(term: Term, sx: Term, sy: Term, count: Term, x: Term, y: Term, mask: Term,
                            z: Term, axis: i64, sign: i64) -> Unit: ...
"""`term` is `where(mask, sign * (x - mu_x) * (y - mu_y), z)` along `axis` (`z` zero)."""


@function
def central_moment(term: Term, sx: Term, sy: Term, count: Term, x: Term, y: Term, weight: Term, axis: i64,
                   sign: i64) -> Unit: ...
"""`term` is the walked central second moment `sum(weight * (x - mu_x) * (y - mu_y))` along `axis`."""


@function
def masked_central_moment(term: Term, sx: Term, sy: Term, count: Term, x: Term, y: Term, mask: Term,
                          z: Term, axis: i64, sign: i64) -> Unit: ...
"""`term` is the walked masked central second moment `sum(where(mask, (x - mu_x) * (y - mu_y), z))`."""


@function
def moment_second_of(term: Term, sx: Term, sy: Term, count: Term, axis: i64, sign: i64) -> Unit: ...
"""`term` is a shape-validated central second moment (weighted or masked)."""


def _zero_guarded(kept, n, z, c, p) -> tuple:
    """`kept` where a count `n` is nonzero, else `c`, each way it is written (`where(n > 0, kept, c)`,
    `where(0 < n, kept, c)`, `where(n != 0, kept, c)`, `where(n == 0, c, kept)`, `where(0 == n, c, kept)`),
    `z` its zero."""
    return (n.compare(String("gt"), z, p).select(c, kept),
            z.compare(String("lt"), n, p).select(c, kept),
            n.compare(String("ne"), z, p).select(c, kept),
            n.compare(String("eq"), z, p).select(kept, c),
            z.compare(String("eq"), n, p).select(kept, c))


def _moment_counts(local, walked, zero) -> list:
    """Rules recognizing indicators, counts, first sums, zero-safe denominators, and keepdims lifts."""
    x, z, w, mask, ind, t, n, s, d, c = vars_("x z w mask ind t n s d c", Term)
    layout = var("layout", String)
    p, q, a = vars_("p q a", i64)
    axes = var("axes", Vec[i64])
    found = [
        # Ones and booleans through layouts and casts; 0/1 mask indicators.
        rule(eq(t).to(x.shaped(layout, p)), unit_array(x)).then(unit_array(t)),
        rule(eq(t).to(x.convert(p)), unit_array(x)).then(unit_array(t)),
        rule(eq(t).to(x.shaped(layout, p)), positive_guard(x)).then(positive_guard(t)),
        rule(eq(t).to(x.convert(p)), positive_guard(x)).then(positive_guard(t)),
        rule(eq(t).to(x.shaped(layout, p)), boolean(x)).then(boolean(t)),
        rule(eq(t).to(mask.convert(p)), boolean(mask)).then(indicator(t, mask)),
        rule(eq(t).to(mask.select(z, x)), boolean(mask), zero(z), unit_array(x)).then(indicator(t, mask)),
        # Counts and first sums along the walked axis.
        rule(eq(n).to(w.reduce(String("sum"), axes, p)), local(w), nonnegative(w), eq(walked(w)).to(a),
             eq(axes).to(Vec[i64](a))).then(counts(n, w, a), safe_count(n, n)),
        rule(eq(n).to(ind.reduce(String("sum"), axes, p)), indicator(ind, mask), local(mask),
             eq(walked(mask)).to(a), eq(axes).to(Vec[i64](a))).then(masked_counts(n, mask, a),
                                                                    safe_count(n, n)),
        rule(eq(s).to(w.binary(String("mul"), x, q).reduce(String("sum"), axes, p)), local(x), local(w),
             eq(walked(x)).to(a), eq(walked(w)).to(a), eq(axes).to(Vec[i64](a))).then(first_sum(s, x, w, a)),
        rule(eq(s).to(x.binary(String("mul"), w, q).reduce(String("sum"), axes, p)), local(x), local(w),
             eq(walked(x)).to(a), eq(walked(w)).to(a), eq(axes).to(Vec[i64](a))).then(first_sum(s, x, w, a)),
        rule(eq(s).to(mask.select(z, x).reduce(String("sum"), axes, p)), boolean(mask), zero(z), local(x),
             local(mask), eq(walked(x)).to(a), eq(walked(mask)).to(a),
             eq(axes).to(Vec[i64](a))).then(masked_first_sum(s, x, mask, a)),
        # Keepdims lifts (inserting the walked axis at its exact place before dividing).
        rule(eq(t).to(n.shaped(layout, p)), counts(n, w, a), inserts_axis(p, a)).then(
            count_lifted(t, n, a), safe_count(t, t)),
        rule(eq(t).to(n.shaped(layout, p)), masked_counts(n, mask, a), inserts_axis(p, a)).then(
            count_lifted(t, n, a), safe_count(t, t)),
        rule(eq(t).to(d.shaped(layout, p)), safe_count(d, n), inserts_axis(p, a)).then(
            safe_count_lifted(t, n, a)),
        rule(eq(t).to(d.shaped(layout, p)), guarded_count(d, n), inserts_axis(p, a)).then(
            guarded_count_lifted(t, n, a)),
        rule(count_lifted(c, n, a), safe_count(d, c)).then(safe_count_lifted(d, n, a)),
        rule(count_lifted(c, n, a), guarded_count(d, c)).then(guarded_count_lifted(d, n, a)),
        rule(eq(d).to(c.shaped(String("squeeze"), p)), count_lifted(c, n, a),
             eq(rules.shape(d)).to(rules.shape(n))).then(safe_count(d, n)),
        rule(eq(d).to(c.shaped(String("squeeze"), p)), guarded_count_lifted(c, n, a),
             eq(rules.shape(d)).to(rules.shape(n))).then(guarded_count(d, n)),
        rule(eq(t).to(s.shaped(layout, p)), first_sum(s, x, w, a), inserts_axis(p, a)).then(
            first_lifted(t, s, x, w, a)),
        rule(eq(t).to(s.shaped(layout, p)), masked_first_sum(s, x, mask, a), inserts_axis(p, a)).then(
            masked_first_lifted(t, s, x, mask, a)),
    ]
    # Zero-safe count denominators, each way the guard is written; guarded where its fallback is positive.
    for guard in _zero_guarded(n, n, z, c, p):
        found += [rule(eq(d).to(guard), safe_count(n, n), zero(z)).then(safe_count(d, n)),
                  rule(eq(d).to(guard), safe_count(n, n), zero(z), positive_guard(c)).then(
                      guarded_count(d, n))]
    return found


def _moment_means(zero) -> list:
    """Recognize both kinds of means with the same denominator and layout rules."""
    x, z, w, mask, t, n, s, d, c, mu = vars_("x z w mask t n s d c mu", Term)
    layout = var("layout", String)
    p, a = vars_("p a", i64)
    shape = rules.shape
    found = []
    for ref, count, first, lifted, mean, expanded in (
            (w, counts, first_sum, first_lifted, mean_of, mean_lifted),
            (mask, masked_counts, masked_first_sum, masked_first_lifted, masked_mean_of, masked_mean_lifted)):
        given = mean(mu, s, n, x, ref, a)
        broadcast = expanded(mu, s, n, x, ref, a)
        placed = expanded(t, s, n, x, ref, a)
        same = eq(shape(s)).to(shape(n))
        found.extend((
            rule(eq(mu).to(s.binary("div", d, p)), first(s, x, ref, a), count(n, ref, a),
                 safe_count(d, n), same).then(given),
            rule(given, eq(shape(mu)).to(Vec[i64].empty())).then(broadcast),
            rule(eq(t).to(mu.shaped(layout, p)), given, inserts_axis(p, a)).then(placed),
            rule(eq(mu).to(c.binary("div", d, p)), lifted(c, s, x, ref, a), safe_count_lifted(d, n, a),
                 count(n, ref, a), same).then(broadcast),
            rule(eq(t).to(mu.shaped("broadcast_in_dim", p)), broadcast, identity_broadcast(p),
                 eq(shape(t)).to(shape(x))).then(placed),
        ))
        found.extend(rule(eq(t).to(guard), given, zero(z), zero(c)).then(mean(t, s, n, x, ref, a))
                     for guard in _zero_guarded(mu, n, z, c, p))
    return found


def _moment_centered(summed, zero) -> list:
    """Rules recognizing centered differences, squares/products, weighted terms, and second central sums."""
    x, y, z, w, mask, t, n, s, sx, sy, mu, dx, dy, pair, m = vars_(
        "x y z w mask t n s sx sy mu dx dy pair m", Term)
    p, q, a, sign = vars_("p q a sign", i64)
    axes = var("axes", Vec[i64])
    shape = rules.shape

    def mul(left, right, params):
        return left.binary(String("mul"), right, params)

    found = [
        rule(eq(t).to(mask.select(z, dx)), eq(pair).to(t.unary(String("square"), p)),
             boolean(mask), zero(z), masked_centered(dx, x, sx, n, mask, a, sign)).then(
            masked_weighted_central(pair, sx, sx, n, x, x, mask, z, a, i64(1))),
    ]
    # Each centered fact, weighted and masked alike: `x - mu` and `mu - x` (its sign), its square (`square`
    # or `x ** 2`), and the product of two.
    for lifted, centered_fact, pair_fact, ref in ((mean_lifted, centered, centered_pair, w),
                                                  (masked_mean_lifted, masked_centered, masked_centered_pair,
                                                   mask)):
        for difference, sign_of in ((x.binary(String("sub"), mu, p), 1),
                                    (mu.binary(String("sub"), x, p), -1)):
            found.append(rule(eq(dx).to(difference), lifted(mu, s, n, x, ref, a), eq(shape(dx)).to(shape(x))
                              ).then(centered_fact(dx, x, s, n, ref, a, i64(sign_of))))
        for squared, guard in ((dx.unary(String("square"), p), ()),
                               (dx.unary(String("integer_pow"), p), (is_square(p),))):
            found.append(rule(eq(pair).to(squared), *guard, centered_fact(dx, x, sx, n, ref, a, sign)).then(
                pair_fact(pair, sx, sx, n, x, x, ref, a, i64(1))))
        found.extend(rule(eq(pair).to(mul(dx, dy, p)), centered_fact(dx, x, sx, n, ref, a, i64(s1)),
                          centered_fact(dy, y, sy, n, ref, a, i64(s2))).then(
            pair_fact(pair, sx, sy, n, x, y, ref, a, i64(s1 * s2))) for s1 in (1, -1) for s2 in (1, -1))
    # A weighted product of two centered differences in each order its multiplications are written.
    found.extend(rule(eq(t).to(product), centered(dx, x, sx, n, w, a, i64(s1)),
                      centered(dy, y, sy, n, w, a, i64(s2))).then(
        weighted_central(t, sx, sy, n, x, y, w, a, i64(s1 * s2)))
        for s1 in (1, -1) for s2 in (1, -1)
        for product in (mul(mul(w, dx, q), dy, p), mul(mul(dx, w, q), dy, p), mul(dx, mul(w, dy, q), p),
                        mul(dx, mul(dy, w, q), p)))
    found += [
        rule(eq(t).to(w.binary(String("mul"), pair, p)),
             centered_pair(pair, sx, sy, n, x, y, w, a, sign)).then(
            weighted_central(t, sx, sy, n, x, y, w, a, sign)),
        rule(eq(t).to(pair.binary(String("mul"), w, p)),
             centered_pair(pair, sx, sy, n, x, y, w, a, sign)).then(
            weighted_central(t, sx, sy, n, x, y, w, a, sign)),
        rule(eq(t).to(mask.select(z, pair)), boolean(mask), zero(z),
             masked_centered_pair(pair, sx, sy, n, x, y, mask, a, sign)).then(
            masked_weighted_central(t, sx, sy, n, x, y, mask, z, a, sign)),
        rule(eq(m).to(t.reduce(String("sum"), axes, p)), eq(axes).to(Vec[i64](a)),
             weighted_central(t, sx, sy, n, x, y, w, a, sign)).then(
            summed(m), central_moment(m, sx, sy, n, x, y, w, a, sign)),
        rule(eq(m).to(t.reduce(String("sum"), axes, p)), eq(axes).to(Vec[i64](a)),
             masked_weighted_central(t, sx, sy, n, x, y, mask, z, a, sign)).then(
            summed(m), masked_central_moment(m, sx, sy, n, x, y, mask, z, a, sign)),
        rule(central_moment(m, sx, sy, n, x, y, w, a, sign), eq(shape(w)).to(shape(x)),
             eq(shape(y)).to(shape(x))).then(moment_second_of(m, sx, sy, n, a, sign)),
        rule(masked_central_moment(m, sx, sy, n, x, y, mask, z, a, sign), eq(shape(mask)).to(shape(x)),
             eq(shape(y)).to(shape(x))).then(moment_second_of(m, sx, sy, n, a, sign)),
    ]
    return found


def moment_walking(local, summed, walked, zero) -> list:
    """The facts' rules recognizing weighted and masked central second moments (variance and covariance)
    along the walked axis, for Chan, Golub and LeVeque's decoupling (`moment_decoupled`)."""
    return [*_moment_counts(local, walked, zero), *_moment_means(zero), *_moment_centered(summed, zero)]


_REDUCE = terms.ref(Term.reduce)


_BINARY = terms.ref(Term.binary)


def may_have_moments(region: terms.Region) -> bool:
    """Whether `region` holds the minimum equations `moment_walking` needs to match a central moment: at
    least two distinct `sum` reductions (count/first-sum and central sum), a division (mean), and a
    subtraction (centered difference)."""
    sum_reduces: set[Hashable] = set()
    has_div = has_sub = False
    for term, _ in region.shapes:
        made = terms.made_by(term)
        if (made == _REDUCE and (args := terms.args_of(term, Term.reduce)) is not None
                and terms.text(args[1]) == "sum"):
            sum_reduces.add(terms.key(term))
        elif made == _BINARY and (args := terms.args_of(term, Term.binary)) is not None:
            op = terms.text(args[1])
            if op == "div":
                has_div = True
            elif op == "sub":
                has_sub = True
    return len(sum_reduces) >= 2 and has_div and has_sub


def moment_shapes() -> list:
    """Shape propagation rules for the moment rules' broadcasts: a scalar lifted to a shape (`filled`) and a
    reduction's value lifted back along its walked axis (`unreduced`)."""
    x, y = vars_("x y", Term)
    at = var("at", i64)
    to = var("to", Vec[i64])
    shape = rules.shape
    return [
        rule(eq(y).to(x.shaped(String("broadcast_in_dim"), filled(to)))).then(set_(shape(y)).to(to)),
        rule(eq(y).to(x.shaped(String("broadcast_in_dim"), unreduced(to, at)))).then(set_(shape(y)).to(to)),
    ]


def moment_facts(region: terms.Region, bound: Mapping[Hashable, Term]) -> list:
    """Parameter, term, and literal facts read exclusively by `moment_walking`."""
    int_, holds = _bind.int_lit, _bind.holds

    def ref(term: Term) -> Term:
        return bound.get(terms.key(term), term)

    facts: list = []
    layouts = region.layouts
    for index, (primitive, params) in enumerate(region.params):
        if primitive is jax.lax.integer_pow_p and params.get("y") == 2:
            facts.append(holds(is_square, index))
        elif primitive is jax.lax.broadcast_in_dim_p:
            if tuple(params["broadcast_dimensions"]) == tuple(range(len(params["shape"]))):
                facts.append(holds(identity_broadcast, index))
            elif (inserted := terms.inserted_axis(params)) is not None:
                facts.append(holds(inserts_axis, index, inserted))
        elif primitive is jax.lax.reshape_p and params.get("dimensions") is None:
            after = tuple(params["new_sizes"])
            facts.extend(holds(inserts_axis, index, axis) for axis, size in enumerate(after)
                         if size == 1 and layouts[index] == after[:axis] + after[axis + 1:])
    for term, _ in region.shapes:
        named = terms.key(term)
        if region.dtypes.get(named) == np.bool_:
            facts.append(holds(boolean, ref(term)))
        if named in region.nonnegative:
            facts.append(holds(nonnegative, ref(term)))
    for index, value in enumerate(region.literals):
        if terms.typed_key(value):
            continue
        literal_array = np.asarray(value)
        if np.all(literal_array == 0):
            continue
        literal = ref(Term.literal(int_(index)))
        if np.all(literal_array == 1):
            facts.extend((holds(unit_array, literal), holds(positive_guard, literal)))
        elif (literal_array.dtype != np.bool_ and np.all(np.isfinite(literal_array))
              and np.all(literal_array > 0)):
            facts.append(holds(positive_guard, literal))
    return facts


def moment_decoupled(slot) -> list:
    """Step, merge and finish rules for a weighted or masked central second moment `t`
    (`moment_second_of`), Chan, Golub and LeVeque's: each side holds its count `n`, its first sums `sx`, `sy`
    and its central sum `t`, each in its own monoid's slot (the counts and first sums walk as the plain sums
    they are), and two sides join as

        t = t_0 + t_1 + sign ((rx_1 - rx_0) (ry_1 - ry_0) (n_0 / n) n_1 - e_0 - e_1),   n = n_0 + n_1,

    each side's mean its first sum over its count (one where the count is zero) and `rx_k` that mean, or the
    other side's where side `k` holds no mass. An empty side adds nothing, and its recentering `e_k = rx sy_k
    + ry sx_k - rx ry n_k` about the other side's mean (zero there, its sums zero) gives a finite observation
    of zero weight the one-sided weight derivative the written law gives it, `(x - rx)(y - ry)`. A tile's own
    central sum is taken about its own means, a masked entry's centered factors selected out before they
    multiply, so its NaN reaches no derivative."""
    t, u, sx, sy, n, x, y, w, mask, z = vars_("t u sx sy n x y w mask z", Term)
    axes = var("axes", Vec[i64])
    to_x, to_n = vars_("to_x to_n", Vec[i64])
    p, a, sign = vars_("p a sign", i64)
    i, i_n, i_sx, i_sy, z_n, o_n, fill_n, lift_x = vars_("i i_n i_sx i_sy z_n o_n fill_n lift_x", i64)
    added, subtracted, multiplied, divided, greater = vars_("added subtracted multiplied divided greater",
                                                            i64)
    shape, stock = rules.shape, rules.stock
    zero_n, one_n = (Term.literal(at).shaped(String("broadcast_in_dim"), fill_n) for at in (z_n, o_n))
    slots = (eq(i).to(slot(t)), eq(i_n).to(slot(n)), eq(i_sx).to(slot(sx)), eq(i_sy).to(slot(sy)),
             eq(z_n).to(zero_of(n)), eq(o_n).to(one_of(n)), eq(to_n).to(shape(n)),
             eq(fill_n).to(filled(to_n)), eq(added).to(stock("add")), eq(subtracted).to(stock("sub")),
             eq(multiplied).to(stock("mul")), eq(divided).to(stock("div")), eq(greater).to(comp_gt()))

    def plus(left: Term, right: Term) -> Term:
        return left.binary(String("add"), right, added)

    def minus(left: Term, right: Term) -> Term:
        return left.binary(String("sub"), right, subtracted)

    def times(left: Term, right: Term) -> Term:
        return left.binary(String("mul"), right, multiplied)

    def massive(count: Term) -> Term:
        return count.compare(String("gt"), zero_n, greater)

    def mean(total: Term, count: Term) -> Term:
        return total.binary(String("div"), massive(count).select(one_n, count), divided)

    def state(side: int) -> tuple[Term, ...]:
        return tuple(Term.state(at, side) for at in (i, i_n, i_sx, i_sy))

    def joined(first: tuple[Term, ...], second: tuple[Term, ...], signs: int) -> Term:
        (t0, n0, x0, y0), (t1, n1, x1, y1) = first, second
        own0, own1 = (mean(x0, n0), mean(y0, n0)), (mean(x1, n1), mean(y1, n1))
        r0 = tuple(massive(n0).select(theirs, mine) for mine, theirs in zip(own0, own1, strict=True))
        r1 = tuple(massive(n1).select(theirs, mine) for mine, theirs in zip(own1, own0, strict=True))
        dx, dy = (minus(right, left) for left, right in zip(r0, r1, strict=True))
        cross = times(times(dx, dy), times(mean(n0, plus(n0, n1)), n1))

        def recentered(reference: tuple[Term, ...], sum_x: Term, sum_y: Term, count: Term) -> Term:
            rx, ry = reference
            return minus(plus(times(rx, sum_y), times(ry, sum_x)), times(times(rx, ry), count))

        empty = plus(massive(n0).select(recentered(r1, x0, y0, n0), zero_n),
                     massive(n1).select(recentered(r0, x1, y1, n1), zero_n))
        both, joint = plus(t0, t1), minus(cross, empty)
        return plus(both, joint) if signs == 1 else minus(both, joint)

    def lifted(total: Term) -> Term:
        return mean(total, n).shaped(String("broadcast_in_dim"), lift_x)

    made = [rewrite(t.finished()).to(Term.state(i, 0), moment_second_of(t, sx, sy, n, a, sign),
                                     eq(i).to(slot(t)))]
    for signs in (1, -1):
        shared = (moment_second_of(t, sx, sy, n, a, i64(signs)), *slots)
        tiled = (eq(t).to(u.reduce(String("sum"), axes, p)), eq(to_x).to(shape(x)), eq(shape(y)).to(to_x),
                 eq(lift_x).to(unreduced(to_x, a)), *shared)
        dx = minus(x, lifted(sx))
        dy = minus(y, lifted(sy)) if signs == 1 else minus(lifted(sy), y)
        signed = i64(signs)
        tiles = ((times(times(w, dx), dy), central_moment(t, sx, sy, n, x, y, w, a, signed),
                  eq(shape(w)).to(to_x)),
                 (times(mask.select(z, dx), mask.select(z, dy)),
                  masked_central_moment(t, sx, sy, n, x, y, mask, z, a, signed), eq(shape(mask)).to(to_x)))
        for summand, fact, placed in tiles:
            tile = (summand.reduce(String("sum"), axes, p), n, sx, sy)
            made.append(rewrite(t.stepped()).to(joined(state(0), tile, signs), fact, placed, *tiled))
        made.append(rewrite(t.merged()).to(joined(state(0), state(1), signs), *shared))
    return made


def register_moment_resources(graph: EGraph, region: terms.Region, reductions: tuple[Term, ...],
                              walked, bound=None) -> None:
    """Register what the moment rules read beside the region's own, each parameter slot in the order it is
    first reached: `lax.gt_p` (`comp_gt`), each floating reduction's 0 and 1 in its dtype (`zero_of`,
    `one_of`), a scalar lifted to each reduction's shape (`filled`) and each walked value's shape from its
    walked axis's reduction (`unreduced`)."""
    def ref(term: Term) -> Term:
        return term if bound is None else bound.get(terms.key(term), term)

    facts: list = []

    def registered(function, primitive, params: dict) -> None:
        """`function` set to the slot of `primitive` bound with `params`, appended to the region's."""
        region.params.append((primitive, params))
        facts.append(set_(function).to(i64(len(region.params) - 1)))

    registered(comp_gt(), jax.lax.gt_p, {})
    held: dict[np.dtype, tuple[int, ...]] = {}
    filled_shapes: set[tuple[int, ...]] = set()
    for reduction in reductions:
        dtype = region.dtypes.get(terms.key(reduction))
        if dtype is not None and jnp.issubdtype(dtype, jnp.floating):
            if dtype not in held:
                for value in (0.0, 1.0):
                    region.literals.append(np.asarray(value, dtype))
                    literal = Term.literal(i64(len(region.literals) - 1))
                    region.shaped(literal, ())
                    facts.append(set_(rules.shape(literal)).to(Vec[i64]()))
                held[dtype] = (len(region.literals) - 2, len(region.literals) - 1)
            handle = ref(reduction)
            facts.extend(set_(relation(handle)).to(i64(index))
                         for relation, index in zip((zero_of, one_of), held[dtype], strict=True))
        if (to := tuple(region.shape(reduction))) not in filled_shapes:
            filled_shapes.add(to)
            registered(filled(Vec[i64](*map(i64, to))), jax.lax.broadcast_in_dim_p,
                       {"shape": to, "broadcast_dimensions": (), "sharding": None})
    lifted: set[tuple[tuple[int, ...], int]] = set()
    for term, extent in list(region.shapes):
        axis_val = graph.lookup_function_value(walked(ref(term)))
        if axis_val is None:
            continue
        to, axis = tuple(extent), terms.integer(axis_val)
        if (to, axis) in lifted:
            continue
        lifted.add((to, axis))
        registered(unreduced(Vec[i64](*map(i64, to)), i64(axis)), jax.lax.broadcast_in_dim_p,
                   {"shape": to, "broadcast_dimensions": tuple(p for p in range(len(to)) if p != axis),
                    "sharding": None})
    if facts:
        graph.register(*facts)
