"""The generator (docs/design/algebra.md §6.11): each declared derivative (`TangentForm`) traced at each of
its cases, saturated with every rule set dev time runs (`error.term_sets`), its candidates measured against
its float64 truth on its cases' draws (check 1, `dew.parity.judge`) and the cheapest its policy admits chosen
(`tools.algebra.error.select`, §1.5) under each policy, priced for each target; the choices written as
ordinary Python into Dew's derived table (`dew.nn.derived.tangent_cases`, `printed.formed`). The generated
module uses only `dew.nn.derived._generated` for case dispatch, not the registry, rules or extractor. Its
header names the declarations, rule sets and receipts. `python -m tools.algebra.generate [--check]`;
`--check` regenerates in memory, or reads the text a process kept for the same inputs (the generator's code
and the code it can import, the libraries' releases, the backend: `_kept`), and fails where the written
module differs, which tests/test_algebra_generate.py runs on every train.

A declaration's choice is the platform's that measures it: the draws are seeded and fixed, so generation is
deterministic on one platform, and the module records the platform it was measured on."""

from __future__ import annotations

import argparse
import collections
import contextlib
import dataclasses
import difflib
import functools
import importlib
import importlib.metadata
import itertools
import logging
import sys
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax.extend import core as jcore

from dew import _cache, parity
from dew.nn import programs
from dew.nn.derived import _generated
from dew.nn.kernels import generation
from dew.nn.numerics import Numerics
from dew.nn.precision import EXACT_FLOAT32, configured_precision
from tools.algebra import error, printed, unit_norm

_log = logging.getLogger(__name__)

POLICIES = ("default", "accurate")
"""The precision policies a declaration is generated for (§1.5): under default numerics a candidate is
admitted against the form as written, under the accurate numerics against every other candidate."""

DECLARING = "tools.algebra.tangent_cases"
"""The module that declares the derived tangents, imported before generation reads `DECLARATIONS`."""


type Draw = Callable[[int, tuple[jax.ShapeDtypeStruct, ...]], tuple]
"""A case's operands by seed (`Cases.draw`)."""


@dataclasses.dataclass(frozen=True)
class Cases:
    """Where a declaration is generated and checked: each case's operands, by shape and dtype; the draw of a
    case's operands by seed (`draw(seed, operands)`, the declaration's own domain), and its adversarial
    families (`families`, by name: the gate's cancellation, wide ranges, near-equal operands and one-key rows
    as the declaration's domain holds them), each judged on its own (`judged`); the seeds its check 1 judges
    over; the policies it is generated for (`POLICIES`); and the targets it is priced for
    (`dew.nn.kernels.setting.target`'s names)."""

    operands: tuple[tuple[jax.ShapeDtypeStruct, ...], ...]
    draw: Draw
    seeds: int
    policies: tuple[str, ...] = POLICIES
    targets: tuple[str, ...] = ("sm90",)
    families: Mapping[str, Draw] = dataclasses.field(default_factory=dict)

    def judged(self) -> tuple[tuple[str, Draw], ...]:
        """Each draw a candidate is judged on, labelled: the declaration's own first, then each adversarial
        family (each judged whatever its label, none in place of another)."""
        return (("drawn", self.draw), *self.families.items())


LAYOUTS = ("elementwise", "rows")
"""The layouts a derived tangent's form is generated in (`TangentForm.layout`), as a call maps it over its
operands' other axes (`dew.nn.derived.tangents.tangent`): elementwise, over one axis; rows, over a row axis
and the axes a row's reduction reads after it, a form a count of them (its case's rank)."""


@dataclasses.dataclass(frozen=True)
class TangentForm:
    """A derivative the engine derives (`dew.nn.derived.tangents`): `meaning`, the function as written, whose
    JAX derivative is the tangent's meaning, its value the forward's (`tangents.derivative`); generated over
    `(*primals, *directions, *values)` at `cases` (each case its primals' types, in `layout`'s rank, the draw
    its primals'), each value the meaning's in float64 rounded once to its dtype (an accurate forward's) and
    each direction standard normal; printed over its operands' own extents, one form a dtype signature
    (`_generated.Forms.shaped` False), which every shape of its layout runs."""

    meaning: Callable
    cases: Cases
    layout: str = "elementwise"
    excused: bool = True
    """Whether a position where the meaning's own JAX derivative is not finite excuses a candidate that is
    not, where no candidate is finite wherever the float64 truth is (the every-order contract's plain
    formula, tests/contract_support.py's `plain_fn`): a candidate finite there too is always chosen first."""
    truth: Callable | None = None
    """The tangent's float64 truth over `(*primals, *directions)`, where the meaning's own JAX derivative
    rounds it away even in float64 (a logistic's `s (1 - s)` past `s` rounding to one); None reads that
    derivative (`tangents.true_tangent`)."""
    ranges: Mapping[str, Draw] = dataclasses.field(default_factory=dict)
    """Families its candidates are held in range on alone (`in_range`), each a draw of its primals: where its
    tangent passes the dtype's largest at some directions, which check 1's error does not judge, and an order
    of its products overflows where the truth is finite at others (an exponential's top binade, row 15212)."""
    baseline: Callable | None = None
    """The arithmetic the site computed its tangent with before the engine derived it, over `(*primals,
    *directions)`: the reference check 1 holds every candidate to in place of the meaning's own derivative,
    which loses what its truth keeps (a squash's quotient rule cancels to zero where `1 + |r|` rounds to
    `|r|`), beside the float64 truth (`_TangentCase.chosen`); None where the meaning's own derivative is
    that reference. A qualification baseline alone, never run at a site."""

    def __post_init__(self):
        if self.layout not in LAYOUTS:
            raise ValueError(f"a derived tangent's layout is one of {LAYOUTS}, not {self.layout!r}")
        for operands in self.cases.operands:
            ranks = {len(operand.shape) for operand in operands}
            if len(ranks) != 1 or (self.layout == "elementwise") != (ranks == {1}) or ranks == {0}:
                raise ValueError("an elementwise tangent's case holds rank-one operands, a rows one's "
                                 f"operands of one rank past one, its rows first: {operands}")
            (rank,) = ranks
            if len({extent for operand in operands for extent in operand.shape if extent != 1}) != rank:
                raise ValueError(f"a {self.layout} tangent's case names each axis by one extent of its own, "
                                 f"so its form reads each from its operands: {operands}")


DECLARATIONS: dict[str, TangentForm] = {}
"""The derived tangents by their declaring module and name (`declare`), in the order they are declared: each
is generated over those before it (`_bootstrap`), a logistic's after the exponential its forward reads."""


def declare(module: str, name: str, form: TangentForm) -> TangentForm:
    """`form` registered under its declaring `module` and `name`, generated into Dew's derived table as that
    name's forms; a name already declared refused, never overwritten."""
    qualified = f"{module}.{name}"
    if DECLARATIONS.get(qualified, form) is not form:
        raise ValueError(f"{qualified} is declared twice: each form needs a name of its own")
    DECLARATIONS[qualified] = form
    return form


def admits(operands: tuple[jax.ShapeDtypeStruct, ...], cases: Cases, label: str, *,
           truth: Callable) -> Callable[[Callable, Callable], bool]:
    """The gate a candidate is admitted by (`error.select`'s `admits`): whether it is as exact as a
    reference from the float64 `truth` over each of the cases' draws of `operands` (`Cases.judged`: the
    declaration's own and each adversarial family, judged apart; check 1, `dew.parity.judge`: a site over or
    left unresolved admits none), each compiled through Dew's compile point (`options.owned_program`)."""
    from dew.nn.kernels import options

    truth = options.owned_program(truth)
    program = functools.cache(options.owned_program)

    def sample(drawn: Draw, seed: int):
        values = drawn(seed, operands)
        with jax.enable_x64(new_val=True):
            return values, truth(*map(_widened, values))

    # Every family keeps its own draws, including any additional seeds a close comparison requires.
    checks = [parity.comparisons(functools.partial(sample, drawn), cases.seeds, f"{label}, {family}")
              for family, drawn in cases.judged()]

    def admitted(candidate: Callable, reference: Callable) -> bool:
        ours, theirs = program(candidate), program(reference)
        try:
            for check in checks:
                check(ours, theirs)
        except parity.GateFailure:
            return False
        return True
    return admitted


def in_range(operands: tuple[jax.ShapeDtypeStruct, ...], cases: Cases, *, truth: Callable, primals: int,
             plain: Callable | None = None) -> Callable[..., bool]:
    """Whether a candidate over `(*primals, *directions, *values)` (`primals`, the count of its primals) is
    finite wherever `truth` (float64) is, over every draw of every family of `cases` at its seeds: a value
    not finite where the truth's is, a default kernel's P0 (docs/design/testing.md), refuses a candidate, the
    form as written with it (`error.select`'s `in_range`). It is held at its second order too, as JAX
    differentiates its rule: along a second direction of its primals, its values moving as the candidate
    itself states (`_second_order`), against its truth's own derivative. With `plain` (the plain formula, as
    the every-order contract's `plain_fn`), a position where its own value is not finite is held by none.
    Asked with `kept`, a value zero or subnormal where its truth is a normal number refuses a candidate on
    every family, as the least normals' family refuses one an FTZ target flushes (`_flushed_away`): the
    accurate numerics' float64 case, whose ratio of roundings check 1 does not judge (`_TangentCase.chosen`),
    never takes a form rounding its whole tangent away (the logistic's `s (1 - s)` past 37)."""
    from dew.nn.derived import tangents
    from dew.nn.kernels import options

    true_of = options.owned_program(truth)
    plain_of = None if plain is None else options.owned_program(plain)
    # What no candidate changes at a draw (its values, its second direction, the plain formula's and the
    # truth's values and second orders), computed once for every candidate `error.choose` asks of in turn:
    # held only while none has read a form standing in for a site (`tangents.stood_read`), the candidate
    # under judgement's own (`_TangentCase.chosen`). A compiled truth reads one only as it traces, a call of
    # the trace after it reading none, so one draw that read one holds none from then on.
    fixed: dict[tuple[str, int], tuple] = {}
    standing = False

    def drawn_at(label: str, drawn: Draw, seed: int) -> tuple:
        nonlocal standing
        if (found := fixed.get((label, seed))) is not None:
            return found
        along = base = None
        with tangents.stood_read() as read:
            values = drawn(seed, operands)
            with jax.enable_x64(new_val=True):
                true = true_of(*map(_widened, values))
            if label != LEAST_NORMAL:
                base = None if plain_of is None else plain_of(*values)
                # The second direction at the first's magnitudes, its entries moved along each row.
                along = tuple(np.roll(np.asarray(value), 1, axis=-1)
                              for value in values[primals:2 * primals])
                if plain is not None:
                    base = (base, _second_order(plain, values, along, primals))
                with jax.enable_x64(new_val=True):
                    true = (true, _second_order(truth, tuple(map(_widened, values)),
                                                tuple(map(_widened, along)), primals, reads=False))
        found = (values, along, base, true)
        if read:
            standing = True
            fixed.clear()
        elif not standing:
            fixed[label, seed] = found
        return found

    def held(candidate: Callable, *, kept: bool = False) -> bool:
        ours = options.owned_program(candidate)
        # Its second order compiled once, not run op by op at every draw (JAX's per-operation dispatch of each
        # such call took much of the regeneration on a CI worker), and compiled as written
        # (`_as_written`): each operation rounds where op-by-op execution rounds it, so a product that
        # overflows before its sum is refused here as there, never contracted into a finite multiply-add.
        second = options.owned_program(
            _as_written(functools.partial(_second_order, candidate, primals=primals)))
        flushing = None
        for label, drawn in cases.judged():
            for seed in range(cases.seeds):
                values, along, base, true = drawn_at(label, drawn, seed)
                if label == LEAST_NORMAL:
                    # As an FTZ target computes it: no normal truth flushed to zero. Compiled once for every
                    # draw as the second order is (op-by-op dispatch of its every equation and flush took most
                    # of the range checks' time at each draw), where a case's families hold the least normals.
                    if flushing is None:
                        flushing = options.owned_program(_flushing(candidate))
                    mine = flushing(*values)
                    if _flushed_away(mine, true):
                        return False
                    continue
                first = ours(*values)
                if _escapes((first, second(values, along)), true, base) or (
                        kept and _flushed_away(first, true[0])):
                    return False
        return True
    return held


TANGENT_VARIANTS = 16
"""A derived tangent's forms proposed a root (`error.proposed`'s `variants`): its range filter reads one
grouping of a product in range among others of one price (exact GELU's coefficient before its direction, row
15213)."""

LEAST_NORMAL = "directions near the least normal"
"""An elementwise derived tangent's range family (`in_range`) of normal directions one to a few times its
dtype's least normal, each candidate computed as an FTZ target computes it (`_flushing`): a normal tangent its
form flushes to zero (exact GELU's halved direction, row 15213) refuses it."""


def _as_written(function: Callable) -> Callable:
    """`function` as op-by-op execution computes it, when compiled: its program's every equation (its calls
    opened, `programs.flattened`) a computation of its own, each output held by an optimization barrier, so
    the compiler fuses no two operations and contracts no product into a sum (a multiply-add rounds once
    where the product and the sum round apart: `2^64 * 2^64 - 2^127` overflows as written, and is `2^127`
    contracted)."""
    return _by_equation(function, lambda leaf: leaf, jax.lax.optimization_barrier)


def _flushing(function: Callable) -> Callable:
    """`function` as an FTZ target computes it: its program's every floating value (an input, each
    equation's output) with a subnormal flushed to zero, its calls opened (`programs.flattened`). Compiled,
    it computes each equation as op-by-op execution does (`_as_written`): each output held by an
    optimization barrier before its flush, so the compiler fuses no two operations and contracts no product
    into a sum."""
    def flushed(value):
        value = jnp.asarray(value)
        if not jnp.issubdtype(value.dtype, jnp.floating):
            return value
        return jnp.where(jnp.abs(value) < jnp.finfo(value.dtype).tiny, jnp.zeros_like(value), value)

    return _by_equation(function, flushed,
                        lambda found: tuple(map(flushed, jax.lax.optimization_barrier(found))))


def _by_equation(function: Callable, entered: Callable, made: Callable[[tuple], Sequence]) -> Callable:
    """`function` evaluated one equation of its program at a time, its calls opened (`programs.flattened`):
    each input leaf as `entered` gives it, each equation's results (a tuple, in their order) as `made` gives
    them, its outputs in `function`'s structure (`_as_written`'s barriers, `_flushing`'s flush)."""
    def run(*values):
        flat, tree = jax.tree.flatten(values)
        closed, shape = jax.make_jaxpr(lambda *leaves: function(*jax.tree.unflatten(tree, leaves)),
                                       return_shape=True)(*flat)
        outs = programs.interpreted(
            programs.flattened(closed.jaxpr)[0], closed.consts, list(map(entered, flat)),
            lambda equation, operands: made(tuple(programs.bound(equation, operands))))
        return jax.tree.unflatten(jax.tree.structure(shape), outs)

    return run


def _flushed_away(ours, truth) -> bool:
    """Whether a leaf of `ours` is zero or subnormal where `truth`'s, rounded to that leaf's dtype, is a
    normal number."""
    for mine, true in zip(jax.tree.leaves(ours), jax.tree.leaves(truth), strict=True):
        mine = np.asarray(mine)
        tiny = float(jnp.finfo(mine.dtype).tiny)
        rounded = np.abs(np.asarray(jnp.asarray(true).astype(mine.dtype)).astype(np.float64))
        if np.any((rounded >= tiny) & np.isfinite(rounded) & (np.abs(mine.astype(np.float64)) < tiny)):
            return True
    return False


def _second_order(tangent: Callable, values: tuple, along: tuple, primals: int, *, reads: bool = True):
    """A derived tangent's derivative along `along`, its primals' second direction: its directions held,
    and, where it `reads` its values (a candidate's, not a truth's), each value moving as the tangent itself
    states along `along` (the forward's own derivative)."""
    count = len(values)
    moved = tangent(*values[:primals], *along, *values[2 * primals:]) if reads else ()
    moved = (moved,) if reads and not isinstance(moved, tuple) else moved
    zeros = tuple(jnp.zeros_like(value) for value in values[primals:2 * primals])
    rest = tuple(moved) if reads else tuple(jnp.zeros_like(value) for value in values[2 * primals:count])
    return jax.jvp(tangent, tuple(values), (*along, *zeros, *rest))[1]


def _escapes(ours, truth, plain=None) -> bool:
    """Whether a leaf of `ours` is not finite where `truth`'s is, rounded to that leaf's dtype (a truth past
    the dtype's largest is no value a form of it holds), and where `plain`'s, where given, is finite too."""
    plains = jax.tree.leaves(truth) if plain is None else jax.tree.leaves(plain)
    for mine, true, base in zip(jax.tree.leaves(ours), jax.tree.leaves(truth), plains, strict=True):
        mine = np.asarray(mine)
        held = np.isfinite(np.asarray(jnp.asarray(true).astype(mine.dtype)))
        if plain is not None:
            held &= np.isfinite(np.asarray(base))
        if np.any(held & ~np.isfinite(mine)):
            return True
    return False


def _widened(value) -> jax.Array:
    """A truth's operand: a real float's in float64, a complex one's in complex128, any other as it is."""
    value = jnp.asarray(value)
    if jnp.issubdtype(value.dtype, jnp.complexfloating):
        return value.astype(jnp.complex128)
    return value.astype(jnp.float64) if jnp.issubdtype(value.dtype, jnp.floating) else value


@dataclasses.dataclass(frozen=True)
class _Chosen:
    """One checked source body and its declared dispatch key."""

    name: str
    policy: str
    target: str
    case: int
    operands: tuple[jax.ShapeDtypeStruct, ...]
    body: printed.Body
    ranked: bool = True
    """Whether its key holds its operands' ranks, else the form runs at every rank
    (`_generated.Forms.ranked`)."""


def _chosen(qualified: str, form: TangentForm) -> list[_Chosen]:
    """A derived tangent's forms (`TangentForm`): at each case, its derivative (`tangents.derivative`) chosen
    by error and price from the float64 truth of the meaning's own derivative, every candidate finite wherever
    that truth is (`in_range`), and printed over its operands' own extents; one form a dtype signature, a
    second case of one signature refused (the form already runs at every shape of its layout). A float64
    case is generated with JAX's 64-bit types on."""
    found: list[_Chosen] = []
    signatures: set[tuple] = set()
    # The forms chosen so far, each standing in for the site at its own signature while the rest are chosen:
    # a 16-bit case's derivative reads the site in float32 (`_provisional`).
    made: dict[tuple, Callable] = {}
    for case, primals in enumerate(form.cases.operands):
        with jax.enable_x64(new_val=any(np.dtype(primal.dtype) == np.float64 for primal in primals)):
            found += _tangent_case(qualified, form, case, primals, signatures, made)
    return _rank_free(qualified, found) if form.layout == "rows" else found


def _rank_free(qualified: str, found: Sequence[_Chosen]) -> list[_Chosen]:
    """A rows tangent's forms, one a policy, target and dtypes whatever its rank (`_generated.Forms.ranked`):
    its cases' forms, each printed over its operands' rank (`printed.formed`'s `rows`: a parameter printed so
    is its rank's own value there), one text at every declared rank, which then runs at any. Forms that differ
    by rank are refused: a table of ranks would refuse the next one a call reaches."""
    kept: dict[tuple, _Chosen] = {}
    for chosen in found:
        group = chosen.policy, chosen.target, _generated.dtypes_of(chosen.operands, ranked=False)
        first = kept.setdefault(group, dataclasses.replace(chosen, ranked=False))
        if first.body.render("form") != chosen.body.render("form"):
            raise ValueError(f"{qualified}: its rows forms at {chosen.policy}, {chosen.target} differ by "
                             f"rank (cases {first.case} and {chosen.case}); one form runs every rank")
    return list(kept.values())


def _tangent_case(qualified: str, form: TangentForm, case: int, primals, signatures: set,
                  made: dict) -> list[_Chosen]:
    """One case of `_chosen`, its forms by policy and target (`_TangentCase`)."""
    held = _TangentCase.of(qualified, form, primals, made)
    if held.signature in signatures:
        raise ValueError(f"{qualified}: a second case of the dtype signature {held.signature}")
    signatures.add(held.signature)
    found = []
    for target in form.cases.targets:
        for policy in form.cases.policies:
            candidate, closed = held.chosen(policy, target, f"{qualified} ({policy}, {target}, {case})")
            made[held.key(policy)] = tangents_sliced(candidate.function, held.count)
            body, _ = printed.formed(closed, compensated=candidate.compensated, borrow_shapes=True,
                                     borrow_placement=True, rows=form.layout == "rows")
            printed.held(printed.loaded(body.render("form"), "form"), closed)
            found.append(_Chosen(held.name, policy, target, case, held.operands, body))
    return found


def tangents_sliced(function: Callable, count: int) -> Callable:
    """`dew.nn.derived.tangents.sliced`, imported where it runs."""
    from dew.nn.derived import tangents

    return tangents.sliced(function, count)


@dataclasses.dataclass
class _TangentCase:
    """A derived tangent's case as its forms are chosen (`_tangent_case`): its derivative over
    `(*primals, *directions, *values)` (`whole`, the meaning's outputs after its tangents; `function`, its
    tangents), its truth, its draws, its range holds and its gate's operands, a cotangent of each tangent
    beside them (`tangents.with_transpose`)."""

    name: str
    form: TangentForm
    primals: tuple
    values: tuple
    operands: tuple
    whole: Callable
    function: Callable
    count: int
    truth: Callable
    cases: Cases
    strict: Callable
    excused: Callable
    pulled: tuple
    pulled_cases: Cases
    made: dict
    boths: dict = dataclasses.field(default_factory=dict, repr=False, compare=False)
    """Each function `both` made, by the candidate it made it of."""

    @classmethod
    def of(cls, qualified: str, form: TangentForm, primals, made: dict) -> _TangentCase:
        from dew.nn.derived import tangents

        values = tuple(jax.ShapeDtypeStruct(leaf.shape, leaf.dtype)
                       for leaf in jax.tree.leaves(jax.eval_shape(form.meaning, *primals)))
        operands = (*primals, *primals, *values)
        # An elementwise tangent's coefficients formed whole before its directions multiply them
        # (`tangents.derivative`'s `coefficients`).
        whole = tangents.derived_function(form.meaning, primals, values=True,
                                          coefficients=form.layout == "elementwise")
        count = len(values)
        function = tangents.sliced(whole, count)
        truth = tangents.true_tangent(form.meaning, len(primals), form.truth)

        def drawn(draw, **scaled):
            return tangents.drawn(form.meaning, draw, len(primals), **scaled)

        cases = dataclasses.replace(form.cases, operands=(operands,), draw=drawn(form.cases.draw), families={
            label: drawn(draw) for label, draw in form.cases.families.items()})
        # Held in range on check 1's families, the declaration's range-only ones, the domain's at a sixteenth
        # of the dtype's largest (the every-order contract's edge) and, elementwise, at its least normals as
        # an FTZ target computes them (a reduction's sum of least normals can cancel into subnormals any
        # order flushes).
        edged = dataclasses.replace(cases, families={
            **cases.families, **{label: drawn(draw) for label, draw in form.ranges.items()},
            "directions near the largest": drawn(form.cases.draw, largest=True),
            **({LEAST_NORMAL: drawn(form.cases.draw, least=True)} if form.layout == "elementwise" else {})})
        tangent_types = tuple(jax.ShapeDtypeStruct(leaf.shape, leaf.dtype)
                              for leaf in jax.tree.leaves(jax.eval_shape(function, *operands)))
        return cls(
            qualified.rsplit(".", 1)[1], form, tuple(primals), values, operands, whole, function, count,
            truth, cases,
            # Finite wherever the truth is; where no candidate is, excused where the meaning's own derivative
            # is not finite either (`TangentForm.excused`).
            in_range(operands, edged, truth=truth, primals=len(primals)),
            in_range(operands, edged, truth=truth, primals=len(primals), plain=function),
            (*operands, *tangent_types),
            dataclasses.replace(cases, operands=((*operands, *tangent_types),),
                                draw=tangents.cotangents_drawn(cases.draw, len(tangent_types)),
                                families={label: tangents.cotangents_drawn(draw, len(tangent_types))
                                          for label, draw in cases.families.items()}),
            made)

    @property
    def signature(self) -> tuple:
        return _generated.dtypes_of(self.operands)

    def key(self, policy: str) -> tuple:
        from dew.nn.derived import tangents

        return policy, tangents.TARGET, self.signature

    @property
    def outgoing(self) -> Callable | None:
        """The declaration's baseline (`TangentForm.baseline`) over `whole`'s operands, its tangents as
        `whole` lays them; None where it states none."""
        baseline, primals = self.form.baseline, len(self.primals)
        if baseline is None:
            return None

        def outgoing(*operands):
            return tuple(jax.tree.leaves(baseline(*operands[:2 * primals])))

        return outgoing

    def both(self, found: Callable) -> Callable:
        """`found` (a candidate of `whole`'s outputs) sliced to its tangents, beside their transpose: one
        function for each `found` (`boths`), so the gate holds one reference's values and truth at a draw
        for every candidate judged against it (`admits`' `fixed`, which a new function each call missed)
        and compiles it once."""
        from dew.nn.derived import tangents

        if (made := self.boths.get(found)) is None:
            sliced = tangents.sliced(found, self.count)
            made = self.boths[found] = tangents.with_transpose(sliced, len(self.primals), len(self.values))
        return made

    def standing(self, policy: str, function: Callable):
        """`function` (of the tangents alone) standing in for the site at this case while a form is chosen,
        beside the forms chosen before it (`_provisional`)."""
        return _provisional(self.name, {**self.made, self.key(policy): function})

    def transposable(self, candidate: Callable, policy: str, label: str) -> bool:
        """Whether JAX transposes `candidate` (`jax.linear_transpose`), its own form standing in for its site:
        one no longer linear in its directions as JAX reads it (a selection by a direction's value, its own
        site's compensated arithmetic over its directions) is no rule a gradient can read."""
        try:
            with self.standing(policy, tangents_sliced(candidate, self.count)):
                jax.eval_shape(self.both(candidate), *self.pulled)
        except (NotImplementedError, AssertionError) as untransposed:
            # JAX's refusals to transpose, the ones generation meets: a primitive of no transpose rule
            # (NotImplementedError), and its backward pass's assertion on a value read nonlinearly in the
            # directions (an undefined primal it cannot accumulate).
            _log.debug("%s: a candidate does not transpose: %s", label, repr(untransposed))
            return False
        return True

    def chosen(self, policy: str, target: str, label: str) -> tuple[error.Candidate, jcore.Jaxpr]:
        """The candidate chosen for `policy` and `target`, judged beside its transpose (reverse mode's
        accuracy is the rule's too), in range strictly or, failing that, excused; and its live program."""
        from dew.nn.derived import tangents

        checked = admits(self.pulled, self.pulled_cases, label,
                         truth=tangents.with_transpose(self.truth, len(self.primals), len(self.values)))
        wide = any(jnp.dtype(operand.dtype) == jnp.float64 for operand in self.operands)

        @functools.cache
        def transposes(candidate: Callable) -> bool:
            return self.transposable(candidate, policy, label)

        def gate(candidate: Callable, reference: Callable) -> bool:
            # A float64 case is held in range alone (`own`): check 1 judges no float64 form, its truth of
            # its own precision, where a ratio of two forms' roundings decides nothing. A reference JAX does
            # not transpose (one never admitted, `error.select`'s `bars`) holds no candidate against it.
            if not transposes(candidate):
                return False
            return wide or (transposes(reference) and checked(self.both(candidate), self.both(reference)))

        # The accurate numerics' float64 case keeps every normal value of its truth (`in_range`'s `kept`).
        kept = wide and policy == "accurate"

        def own(candidate: Callable, held: Callable) -> bool:
            # A candidate reading the site it derives (a logistic's tangent through Dew's logistic)
            # differentiates as itself; one JAX cannot transpose is none, so no reference a range filter
            # leaves is one either.
            if not transposes(candidate):
                return False
            candidate = tangents.sliced(candidate, self.count)
            with self.standing(policy, candidate):
                return held(candidate, kept=kept)

        # The strict and excused checks use the same traced candidates, prices and transpose rules.
        with _generating(policy), self.standing(policy, self.function), jax.enable_x64(new_val=wide):
            proposals = error.proposed(
                self.whole, self.operands, equal=self.equal,
                linear=range(len(self.primals), 2 * len(self.primals)),
                laws=unit_norm.laws(self.form.meaning, self.primals), variants=TANGENT_VARIANTS,
                target=target)

            def chose(held: Callable) -> error.Choice:
                return error.select(*proposals, accurate=policy == "accurate", admits=gate,
                                    in_range=functools.partial(own, held=held), baseline=self.outgoing)

            try:
                choice = chose(self.strict)
            except error.OutOfRange as strictly:
                if not self.form.excused:
                    raise error.OutOfRange(f"{label}: {strictly}") from strictly
                try:
                    choice = chose(self.excused)
                except error.OutOfRange as excusing:
                    raise error.OutOfRange(f"{label}: {excusing}") from excusing
            candidate = choice.chosen
            # An evaluated candidate computes terms no root reads, which its printing drops
            # (`printed.formed`'s liveness).
            return candidate, jax.make_jaxpr(tangents.sliced(candidate.form or candidate.function,
                                                             self.count))(*self.operands)

    @property
    def equal(self) -> list[tuple[int, int]]:
        """Each recomputed meaning output equal to its forward value operand (`error.choose`'s `equal`)."""
        return [(self.count + index, 2 * len(self.primals) + index) for index in range(len(self.values))]


@contextlib.contextmanager
def _generating(policy: str) -> Iterator[None]:
    """The context a declaration's case is traced and chosen in: under the run's numerics `policy` names
    (`generation.run_precision`: the accurate forms for "accurate", the fast ones for "default"), which a
    declaration reading `generation.numerics()` traces by."""
    with generation.run_precision(Numerics(forms="accurate" if policy == "accurate" else "fast")):
        yield


@contextlib.contextmanager
def _bootstrapping() -> Iterator[None]:
    """A scope for generation's own derived tangents (`_bootstrap`), each standing in for the generated
    module's (`tangents.overridden`) until it ends."""
    from dew.nn.derived import tangents

    with tangents.overridden({}):
        yield


def _provisional(name: str, entries: Mapping[tuple, Callable]):
    """`entries` (each a form by its policy, target and dtype signature) as the derived tangent `name`'s forms
    while a form of it is chosen (`_chosen`): a context (`tangents.overridden`)."""
    from dew.nn.derived import tangents

    def flat(function: Callable) -> Callable:
        def flattened(*values):
            found = function(*values)
            return found if isinstance(found, tuple) else (found,)
        return flattened

    cases = {key: flat(function) for key, function in entries.items()}
    return tangents.overridden({name: _generated.Forms(cases)})


def _bootstrap(chosen: Sequence[_Chosen]) -> None:
    """The derived tangents chosen so far, loaded from their generated module's text, standing in for the
    written module's within generation's scope (`_bootstrapping`), so a later declaration whose candidates
    differentiate an earlier one's site (a logistic's through Dew's accurate exponential) runs its generated
    form, as a run of the written module does."""
    from dew.nn.derived import tangents

    loaded = printed.loaded_module(_written(chosen), f"{DECLARING}_derived")
    tables: dict[str, _generated.Forms] = {}
    for name in {one.name for one in chosen}:
        if not isinstance(table := loaded[_generated.table_name(name)], _generated.Forms):
            raise TypeError(f"the generated {name} holds no table of forms")
        tables[name] = table
    tangents.stand_in(tables)


def _bodies(chosen: Sequence[_Chosen]) -> tuple[dict[str, printed.Body], dict[tuple[str, printed.Body], str]]:
    """The distinct bodies of `chosen`, each by its private function's name (its declaration's, numbered), and
    that name by its declaration and body."""
    named: dict[tuple[str, printed.Body], str] = {}
    numbered: collections.Counter[str] = collections.Counter()
    for found in chosen:
        if (found.name, found.body) not in named:
            named[found.name, found.body] = f"_{found.name}_{numbered[found.name]}"
            numbered[found.name] += 1
    return {function: body for (_, body), function in named.items()}, named


_MEASURED = (
    "measured on four diffusion training steps (GH200) and on six GPU flows' training and decode "
    "programs and a DPO step (GH200 and A100): within each cell's A/A"
)
_RECEIPTS: Mapping[str, str] = {
    "identities": f"docs/design/algebra.md §1; {_MEASURED}",
    "contracted": f"docs/design/algebra.md §6.5; the scaled softmax's maximum, ledger 3721; {_MEASURED}",
    "stable": (
        "docs/design/algebra.md §1.5; the log-sum-exp fold; a dev-time set, each form it proposes "
        "measured from the float64 truth before it is taken (tools.algebra.error.choose)"
    ),
    "linear": (
        "docs/design/algebra.md §1; ledger 1308; measured on six GPU flows' training and decode "
        "programs (GH200 and A100): within each cell's A/A"
    ),
    "reuse": (
        "docs/design/algebra.md §1.4; guarded reciprocal reuse; measured on GH200 diffusion training "
        "(row 9777); dev-only"
    ),
    "joined": (
        "docs/design/algebra.md §1; ledger 1308; a survey of the rule sets: it changes no shipped "
        "program, and the pass runs slower without it"
    ),
    "summed": (
        "a hyper-connections step's mix of four streams padded by CublasPadForGemms; as its float32 "
        "sums, one fusion reading the streams once"
    ),
}
"""Each rule set's receipt (`error.term_sets`), as the generated module's header states it."""


def _header(chosen: Sequence[_Chosen]) -> list[str]:
    sets = error.term_sets()
    names = dict.fromkeys(f"{DECLARING}.{found.name}" for found in chosen)
    lines = [f'"""Generated by `python -m tools.algebra.generate` from {DECLARING}; do not edit.', "",
             f"Declarations: {', '.join(names)}.",
             f"Rule sets: {', '.join(sets)}.",
             f"Measured on {jax.default_backend()}.",
             "", "Receipts:", *(f"- {name}: {_RECEIPTS[name]}" for name in sets)]
    return [*_flowed(lines), '"""', ""]


def _written(chosen: Sequence[_Chosen]) -> str:
    """The generated module's text: its header, each chosen form printed (`printed.formed`), and each
    declaration's table (`_generated.Forms`), which picks its form by policy, target and its operands'
    dtypes."""
    bodies, named = _bodies(chosen)
    body: list[str] = []
    for function, form in bodies.items():
        body += ["", "", *form.render(function).splitlines()]
    for name in sorted({found.name for found in chosen}):
        own = [found for found in chosen if found.name == name]
        body += ["", "", f"{_generated.table_name(name)} = _generated.Forms(cases={{"]
        for found in own:
            operands = _runs(repr(operand) for operand in _generated.dtypes_of(
                found.operands, ranked=found.ranked))
            body += printed.wrapped(f"    ({found.policy!r}, {found.target!r}, (", operands,
                                    ",)):" if len(operands) == 1 else ")):")
            body.append(f"        {named[found.name, found.body]},")
        body.append("})" if own[0].ranked else "}, ranked=False)")
    return "\n".join([*_header(chosen), *printed.imports("\n".join(body)), *body]) + "\n"


def _runs(keys: Iterable[str]) -> list[str]:
    """A case key's operand entries, each run of one repeated entry starred once (`*(key,) * count`)."""
    return [key if count == 1 else f"*({key},) * {count}"
            for key, count in ((key, len(list(run))) for key, run in itertools.groupby(keys))]


def _flowed(lines: list[str]) -> list[str]:
    """`lines` with the header's long ones wrapped at a space within `printed.WIDTH`."""
    flowed = []
    for line in lines:
        while len(line) > printed.WIDTH and " " in line[:printed.WIDTH]:
            cut = line.rindex(" ", 0, printed.WIDTH)
            flowed.append(line[:cut])
            line = "  " + line[cut + 1:]
        flowed.append(line)
    return flowed


def _path() -> Path:
    """The generated module's path (`dew.nn.derived.tangent_cases`)."""
    from dew.nn import derived

    return Path(derived.__file__).parent / f"{DECLARING.rsplit('.', 1)[1]}.py"


GENERATION_MATMUL = EXACT_FLOAT32
"""The precision of a product that states none while generation selects, prints and admits forms
(`configured_precision`): the precision the written module states, whatever the generating process's
default. A product that states its own precision keeps it."""


def generate(*, check: bool = False) -> Path:
    """Every declaration generated into the one generated module, its path returned, or, with `check`, that
    module compared with what generation writes: the text kept for the inputs it reads (`_kept`) where some
    process regenerated it, else regenerated in memory and kept. Raises where the written module is not what
    generation writes."""
    importlib.import_module(DECLARING)
    path = _path()
    kept = _kept() if check else None
    if (text := None if kept is None else _read_kept(kept)) is None:
        text = _generated_now()
        if kept is not None:
            _cache.keep(kept, {"text": text}, "the text generation writes", once=True)
    if check:
        _compared(path, text)
    else:
        path.write_text(text)
    return path


def _inputs() -> list | None:
    """What generation reads, the key of the text it writes (`_kept`): the code of the generator and its
    declaring module (every module beside this one, `_tools`), every module of Dew's they can import and
    what they take of Rime (`_code.code_digest`), the libraries that compute (their releases), Python's and
    the backend measured on. None where no closure of that code bounds it (`_code.Unscoped`)."""
    import hashlib

    from dew import _code

    tools = _tools()
    try:
        digest = _code.scoped_digest(*sorted({name for path in tools for name in _dews(path)}))
    except _code.Unscoped as unscoped:
        _log.info("generation's inputs hold no closure, its text kept for none: %s", str(unscoped))
        return None
    own = hashlib.blake2b(b"".join(path.name.encode() + path.read_bytes() for path in tools)).hexdigest()
    releases = [(name, importlib.metadata.version(name)) for name in ("jax", "jaxlib", "numpy")]
    return [own, digest, releases, sys.version, jax.default_backend()]


def _tools() -> list[Path]:
    """The generator's modules and its declaring module, every module beside this one, in name order."""
    return sorted(Path(__file__).resolve().parent.glob("*.py"))


def _dews(path: Path) -> set[str]:
    """The modules of Dew's the module at `path` imports, by name."""
    import ast

    found = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.split(".")[0] == "dew":
            found.add(node.module)
        elif isinstance(node, ast.Import):
            found |= {alias.name for alias in node.names if alias.name.split(".")[0] == "dew"}
    return found


def _kept() -> Path | None:
    """Where the text generation writes for its inputs is kept (`_inputs`): in `DEW_DERIVED_DIR` where it is
    set (a directory processes on many machines may share), else beside the compilation cache as every
    sidecar is (`_cache.kept_beside`, `dew-derived`), else in Dew's own cache, its record named by those
    inputs; None where no closure bounds them."""
    import hashlib
    import json

    from dew._builds import dew_cache_dir

    inputs = _inputs()
    if inputs is None:
        return None
    name = hashlib.blake2b(json.dumps(inputs).encode(), digest_size=20).hexdigest()
    kept = _cache.kept_beside("dew-derived", variable="DEW_DERIVED_DIR")
    directory = Path(dew_cache_dir()) / "algebra" / "derived" if kept is None else kept
    return directory / "generated" / f"{name}.json"


def _read_kept(path: Path) -> str | None:
    """The text kept at `path` (`_kept`), None where none is or it cannot be read (`_cache.read_kept`)."""
    found = _cache.read_kept(path)
    text = found.get("text") if isinstance(found, dict) else None
    return text if isinstance(text, str) else None


def _compared(path: Path, text: str) -> None:
    """The written module at `path` compared with the `text` generation writes: raises where it differs, with
    its first lines of difference."""
    written = path.read_text() if path.exists() else ""
    if written != text:
        difference = itertools.islice(difflib.unified_diff(
            written.splitlines(), text.splitlines(), "written", "generated", lineterm=""), 40)
        raise ValueError("the generated module differs from what generation writes; run `python -m "
                         "tools.algebra.generate`:\n" + "\n".join([str(path), *difference]))


def _generated_now() -> str:
    """`generate`'s generation proper: every declaration generated now, each over those before it
    (`_bootstrap`), as the generated module's text."""
    chosen: list[_Chosen] = []
    with configured_precision(GENERATION_MATMUL), _bootstrapping():
        for qualified, form in DECLARATIONS.items():
            chosen += _chosen(qualified, form)
            _bootstrap(chosen)
    return _written(chosen)


def main(argv: Sequence[str] | None = None) -> int:
    """The generator's command: generate the derived table, or `--check` it."""
    parser = argparse.ArgumentParser(prog="python -m tools.algebra.generate", description=__doc__)
    parser.add_argument("--check", action="store_true",
                        help="regenerate in memory (or read the text kept for the same inputs) and compare")
    arguments = parser.parse_args(argv)
    sys.stderr.write(f"{'checked' if arguments.check else 'wrote'} {generate(check=arguments.check)}\n")
    return 0


if __name__ == "__main__":
    # Run as a script this file is `__main__`, a module of its own beside the one the declaring module
    # registers with: the command is that module's.
    from tools.algebra import generate as declared

    sys.exit(declared.main())
