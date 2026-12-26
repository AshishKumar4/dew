"""The generator (docs/design/algebra.md §6.11): each declared stable form (`StableForm`) traced at each of
its cases, saturated with every rule set dev time runs (`rules.admitted(dev=True)`), its candidates measured
against its float64 truth on its cases' draws (check 1, `dew.parity.judge`) and the cheapest its policy
admits chosen (`tools.algebra.error.choose`, §1.5) under each policy, priced for each target; the choices
written as ordinary Python into Dew's derived tables, a module a declaring module (`dew.nn.derived.<module>`,
`printed.source`). The generated module uses only `dew.nn.derived._generated` for case dispatch, not the
registry, rules or extractor. Its header names the declarations, rule sets, receipts and Rime algebra version.
`python -m tools.algebra.generate [--check]`; `--check` regenerates in memory, or reads the texts a process
kept for the same inputs (the generator's code and the code it can import, the libraries' releases, the
backend: `_kept`), and fails where a written module differs, which tests/test_algebra_generate.py runs on
every train.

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
import importlib.util
import itertools
import logging
import sys
from collections.abc import Callable, Collection, Hashable, Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from types import ModuleType

import jax
import jax.numpy as jnp
import numpy as np
from jax.core import ShapedArray
from jax.extend import core as jcore

from dew import _cache, parity
from dew.algebra import rules
from dew.nn import programs
from dew.nn.derived import _generated
from dew.nn.derived._generated import case_of
from dew.nn.kernels import generation
from dew.nn.numerics import Numerics
from dew.nn.precision import EXACT_FLOAT32, configured_precision
from tools.algebra import _component_sharing, error, printed, unit_norm

_log = logging.getLogger(__name__)

POLICIES = ("default", "accurate")
"""The precision policies a declaration is generated for (§1.5): under default numerics a candidate is
admitted against the form as written, under the accurate numerics against every other candidate."""

TESTS = "tests/test_algebra_generate.py"
"""The suite every generated module is held by: its forms on par with their declarations (check 1) and the
written module what generation writes (`--check`)."""

DECLARING = ("tools.algebra.acceptance", "tools.algebra.format_cases", "tools.algebra.tangent_cases",
             "tools.algebra.guidance_cases")
"""Modules that declare generated functions, imported before generation reads `DECLARATIONS`, in the order
generation walks them (`_generated_now`): their shared helpers are numbered in it."""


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


@dataclasses.dataclass(frozen=True)
class StableForm:
    """A numeric function of Dew's own: its math as written (the form as written and, at float64, the
    truth) and the cases it is generated at."""

    function: Callable
    cases: Cases


@dataclasses.dataclass(frozen=True)
class ComponentForm:
    """A flat template or surrogate component. The surrounding wrapper, static arguments and initializer
    stay with their owner. A separate fixture is required for each bound static form."""

    function: Callable
    truth: Callable
    cases: Cases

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


def normal_operands(seed: int, operands: tuple[jax.ShapeDtypeStruct, ...]) -> tuple[np.ndarray, ...]:
    """A case's draw of standard normal operands, each at its shape and dtype: a component's ordinary
    family."""
    rng = np.random.default_rng(seed)
    return tuple(np.asarray(rng.standard_normal(a.shape), dtype=a.dtype) for a in operands)


def float32_cases(*shapes: tuple[tuple[int, ...], ...]) -> Cases:
    """A component's float32 cases, operands at each of `shapes`' cells drawn normal (`normal_operands`) over
    eight seeds under default numerics."""
    return Cases(tuple(tuple(jax.ShapeDtypeStruct(shape, jnp.float32) for shape in cell) for cell in shapes),
                 normal_operands, seeds=8, policies=("default",))


_Tree = tuple[jax.tree_util.PyTreeDef]


@dataclasses.dataclass(frozen=True)
class SurrogateCase:
    """One static argument tuple's flat value and tangent bodies, the latter keyed by inactive slots."""

    name: str
    forward: ComponentForm
    tangents: Mapping[tuple[int, ...], ComponentForm]
    output_tree: _Tree
    input_tree: _Tree | None = None

    def restore(self, flat):
        leaves = flat if isinstance(flat, tuple) else (flat,)
        return jax.tree.unflatten(self.output_tree[0], leaves)

    def tangent_name(self, inactive: tuple[int, ...]) -> str:
        suffix = "_zero_" + "_".join(map(str, inactive)) if inactive else ""
        return self.name + "_tangent" + suffix


@dataclasses.dataclass(frozen=True)
class SurrogateBodies:
    """A written surrogate and its opt-in checked body cases. Production keeps using the written rule."""

    forward: Callable
    tangent: Callable
    nondiff_argnums: tuple[int, ...]
    symbolic_zeros: bool
    cases: tuple[tuple[tuple, SurrogateCase], ...]
    """Each case beside its static arguments, as pairs: a mapping would join `0.0` and `-0.0`, or `True` and
    `1`, before `_exact_key` reads them."""
    _keyed: dict[Hashable, SurrogateCase] = dataclasses.field(init=False, repr=False, compare=False)
    """Each case by its static arguments' exact key (`_exact_key`)."""

    def __post_init__(self):
        # Checked whole before any registration (`declared`): one exact static key a case, hashable, and a
        # name of its own for each body, so no case is registered half or over another.
        keyed: dict[Hashable, SurrogateCase] = {}
        for fixed, case in self.cases:
            key = _exact_key(fixed)
            if key is None:
                raise ValueError(f"surrogate case {case.name}: static arguments {fixed!r} are unhashable")
            if key in keyed:
                raise ValueError(f"surrogate cases {keyed[key].name} and {case.name}: one key, {fixed!r}")
            keyed[key] = case
        names = [name for name, _ in self._bodies()]
        if len(set(names)) != len(names):
            raise ValueError(f"surrogate cases share a body's name: {sorted(names)}")
        object.__setattr__(self, "_keyed", keyed)

    def _bodies(self) -> list[tuple[str, ComponentForm]]:
        """Each case's forward and tangent bodies by their names: what is checked, registered and held to a
        generated module alike."""
        return [(name, form) for _, case in self.cases
                for name, form in ((case.name, case.forward),
                                   *((case.tangent_name(inactive), tangent)
                                     for inactive, tangent in case.tangents.items()))]

    def declared(self, module: str, *,
                 registry: dict[str, StableForm | ComponentForm | TangentForm] | None = None
                 ) -> SurrogateBodies:
        """Register each case's forward and tangent bodies, each under its own name (`declare`, in
        `registry`, `DECLARATIONS` where none is given): every name checked free (or already this body's)
        before any is registered, so a collision leaves the registry as it was."""
        bodies = self._bodies()
        for name, form in bodies:
            _free(f"{module}.{name}", form, registry)
        for name, form in bodies:
            declare(module, name, form, registry=registry)
        return self

    def _case(self, fixed: tuple) -> SurrogateCase | None:
        # Static arguments of no exact key (an unhashable one) match no declared case: the written body runs.
        key = _exact_key(fixed)
        return None if key is None else self._keyed.get(key)

    def _held_by(self, emitted: ModuleType) -> None:
        """Refuse a generated module whose tables are not this declaration's: each body's table holds
        exactly its declared policies, targets and cases, so a call's one lookup finds a declared case's form
        and nothing else (a stale module: generate it again)."""
        for name, form in self._bodies():
            declared = {(policy, target, case_of(operands)) for operands in form.cases.operands
                        for policy in form.cases.policies for target in form.cases.targets}
            if set(_generated.table(emitted, name).cases) != declared:
                raise ValueError(f"the generated table of {name} is not its declaration's: run `python -m "
                                 "tools.algebra.generate`")

    def assembled(self, emitted: ModuleType, *, policy: str = "default", target: str = "sm90"):
        """Opt into the generated module `emitted`'s cases, using the original surrogate rule's argument and
        value dependency: `emitted` held to the declaration once (`_held_by`), a call whose case its table
        holds (`_generated.found`, one lookup) runs that form, any other the written rule."""
        from jax.custom_derivatives import SymbolicZero

        from dew.nn.derivatives import contracted, surrogate

        self._held_by(emitted)
        fixed_at = sorted(self.nondiff_argnums)

        @functools.wraps(self.forward)
        def forward(*values):
            fixed = tuple(values[index] for index in fixed_at)
            case = self._case(fixed)
            dynamic = tuple(value for index, value in enumerate(values) if index not in fixed_at)
            if (case is not None and (flat := _case_leaves(case, dynamic)) is not None
                    and (form := _generated.found(_generated.table(emitted, case.name), flat, policy,
                                                  target)) is not None):
                return case.restore(form(*flat))
            return self.forward(*values)

        def tangent(*values):
            *fixed, primals, directions, value = values
            case = self._case(tuple(fixed))
            leaves = jax.tree.leaves(directions, is_leaf=lambda leaf: isinstance(leaf, SymbolicZero))
            inactive = tuple(i for i, leaf in enumerate(leaves) if isinstance(leaf, SymbolicZero))
            if case is None or jax.tree.structure(value) != case.output_tree[0]:
                return self.tangent(*values)
            component = case.tangents.get(inactive)
            if component is not None and (flat := _case_leaves(case, primals)) is not None:
                active = tuple(leaf for leaf in leaves if not isinstance(leaf, SymbolicZero))
                operands = (*flat, *active, *jax.tree.leaves(value))
                name = case.tangent_name(inactive)
                if (form := _generated.found(_generated.table(emitted, name), operands, policy,
                                             target)) is not None:
                    return case.restore(form(*operands))
            return self.tangent(*values)

        return contracted("test_generated_rounded_bodies_keep_the_written_surrogate_law")(
            surrogate(forward, tangent, nondiff_argnums=self.nondiff_argnums,
                      symbolic_zeros=self.symbolic_zeros))


_BITS = (float, complex, np.float16, np.float32, np.float64, np.complex64, np.complex128,
         np.dtype(jnp.bfloat16).type)
"""The number types `_exact_key` reads by their bytes: these exactly (by identity, never by a type's hash), a
subclass keeping its own equality."""
_PADDED = (np.longdouble, np.clongdouble)
"""The number types whose bytes hold padding no value sets (x87's 80 bits in 16): read by each part's value
bytes alone (`_value_bytes`)."""


_LONG_BITS = (1 + np.finfo(np.longdouble).nexp + np.finfo(np.longdouble).nmant
              + (np.finfo(np.longdouble).nmant == 63))
"""The bits a long double's value sets: its sign, exponent and significand, x87's explicit integer bit among
them (80 of x86's 128; every bit of a double or IEEE quad)."""


def _value_bytes(part) -> bytes:
    """A long double's bytes its value sets (`_LONG_BITS`, from the low end, as x86 lays them out), every
    payload and sign among them, without the padding beyond, which no value sets."""
    return np.asarray(part).tobytes()[:_LONG_BITS // 8]


def _exact_key(value) -> Hashable | None:
    """`value` as a surrogate's static arguments key it, two values one key only where they are one: a float
    of `_BITS` by its type and bytes (`-0.0` no `0.0`, each NaN its own sign and payload), one of `_PADDED` by
    its parts' value bytes, a plain tuple by its parts, any other hashable value by its type and itself
    (its own equality: a callable by identity, a subclass by its own), each type by its identity
    (`_cache.Same`). None where it is unhashable, which no declared case is."""
    kind = type(value)
    held = _cache.Same(kind)  # The type by identity: a metaclass's hash or equality is no part of the key.
    if any(kind is number for number in _BITS):
        return held, np.asarray(value).tobytes()
    if any(kind is number for number in _PADDED):
        parts = (value.real, value.imag) if kind is np.clongdouble else (value,)
        return held, tuple(_value_bytes(part) for part in parts)
    if kind is tuple:
        parts = tuple(_exact_key(part) for part in value)
        return None if None in parts else (held, parts)
    try:
        hash(value)
    except TypeError:
        _log.debug("a surrogate's unhashable static argument %s keys no case: its written body runs", kind)
        return None
    return held, value


def _case_leaves(case: SurrogateCase, dynamic: tuple) -> tuple | None:
    if case.input_tree is None:
        return dynamic  # The array admission below rejects a nested value in a flat declaration.
    leaves, tree = jax.tree.flatten(dynamic)
    return tuple(leaves) if tree == case.input_tree[0] else None


@dataclasses.dataclass(frozen=True)
class Generated:
    """A generated module: the declarations it holds, its path, the suite that holds it (`TESTS`) and the rule
    sets it was saturated with."""

    declarations: tuple[str, ...]
    module: str
    tests: str
    rules: tuple[str, ...]


DECLARATIONS: dict[str, StableForm | ComponentForm | TangentForm] = {}
"""Generated functions by their declaring module and name (`declare`)."""


def declare[Form: (StableForm, ComponentForm, TangentForm)](
        module: str, name: str, form: Form, *,
        registry: dict[str, StableForm | ComponentForm | TangentForm] | None = None) -> Form:
    """`form` registered under its declaring `module` and `name` in `registry` (`DECLARATIONS`, which
    generation reads, where none is given), generated into Dew's derived tables (`dew.nn.derived.<module>`,
    `_path`) as a function of that name; a name already declared another form refused, never overwritten."""
    qualified = f"{module}.{name}"
    _free(qualified, form, registry)
    (DECLARATIONS if registry is None else registry)[qualified] = form
    return form


def _free(qualified: str, form,
          registry: dict[str, StableForm | ComponentForm | TangentForm] | None = None) -> None:
    """Refuse `qualified` where another form is declared under it in `registry` (`declare`)."""
    held = (DECLARATIONS if registry is None else registry).get(qualified)
    if held is not None and held is not form:
        raise ValueError(f"{qualified} is declared twice: each form, and each surrogate case's static "
                         "arguments and tangent activity, needs a name of its own")


def admits(function: Callable, operands: tuple[jax.ShapeDtypeStruct, ...], cases: Cases,
           label: str, *, truth: Callable | None = None) -> Callable[[Callable, Callable], bool]:
    """The gate a candidate is admitted by (`error.choose`'s `admits`): whether it is as exact as a
    reference from `function`'s float64 truth over each of the cases' draws of `operands` (`Cases.judged`:
    the declaration's own and each adversarial family, judged apart; check 1, `dew.parity.judge`: a site
    over or left unresolved admits none), each compiled through Dew's compile point
    (`options.owned_program`). `truth` is the float64 truth where it is no `function` at
    float64 (a derived tangent's, whose program is traced at its working dtypes)."""
    from dew.nn.kernels import options

    truth = options.owned_program(function if truth is None else truth)
    # What no candidate changes at a draw: its values and its truth's, computed once whatever reference a
    # candidate is held against, and each reference's value, once for every candidate held against it
    # (`error.choose` asks of each in turn).
    fixed: dict[tuple[str, int], tuple] = {}
    referenced: dict[tuple[Callable, str, int], object] = {}
    # Each form compiled once, however many forms it is held against or held as the reference of: under
    # the accurate numerics `error.choose` holds each admitted candidate against every other.
    compiled: dict[Callable, Callable] = {}

    def program(form: Callable) -> Callable:
        if (held := compiled.get(form)) is None:
            held = compiled[form] = options.owned_program(form)
        return held

    def admitted(candidate: Callable, reference: Callable) -> bool:
        ours, theirs = program(candidate), program(reference)

        # Each form computed as it is, as the gate holds it for a reference and the truth.
        def judged(family: str, drawn: Draw) -> Callable[[int], tuple]:
            def draw(seed: int):
                if (found := fixed.get((family, seed))) is None:
                    values = drawn(seed, operands)
                    with jax.enable_x64(new_val=True):
                        true = truth(*map(_widened, values))
                    found = fixed[family, seed] = (values, true)
                values, true = found
                if (other := referenced.get((reference, family, seed))) is None:
                    other = referenced[reference, family, seed] = theirs(*values)
                mine = ours(*values)
                return mine, other, true
            return draw

        # On each family apart, as the gate judges a rule's (`rules.Drawn.adversarial`): one family's
        # errors are no other's population.
        try:
            for family, drawn in cases.judged():
                parity.judge(judged(family, drawn), cases.seeds, f"{label}, {family}")
        except parity.GateFailure:
            return False
        return True
    return admitted


def in_range(function: Callable, operands: tuple[jax.ShapeDtypeStruct, ...], cases: Cases, *,
             truth: Callable, primals: int | None = None,
             plain: Callable | None = None) -> Callable[..., bool]:
    """Whether a candidate is finite wherever `truth` (float64) is, over every draw of every family of
    `cases` at its seeds: a value not finite where the truth's is, a default kernel's P0
    (docs/design/testing.md), refuses a candidate, the form as written with it (`error.choose`'s
    `in_range`). A derived tangent's (`primals`, the count of its primals, its operands
    `(*primals, *directions, *values)`) is held at its second order too, as JAX differentiates its rule:
    along a second direction of its primals, its values moving as the candidate itself states
    (`_second_order`), against its truth's own derivative. With `plain` (the plain formula, as the
    every-order contract's `plain_fn`), a position where its own value is not finite is held by none. Asked
    with `kept`, a value zero or subnormal where its truth is a normal number refuses a candidate on every
    family, as the least normals' family refuses one an FTZ target flushes (`_flushed_away`): the accurate
    numerics' float64 case, whose ratio of roundings check 1 does not judge (`_TangentCase.chosen`), never
    takes a form rounding its whole tangent away (the logistic's `s (1 - s)` past 37)."""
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
                if primals is not None:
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
        second = (None if primals is None else options.owned_program(
            _as_written(functools.partial(_second_order, candidate, primals=primals))))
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
                first = mine = ours(*values)
                if second is not None:
                    mine = (mine, second(values, along))
                if _escapes(mine, true, base) or (kept and _flushed_away(
                        first, true if second is None else true[0])):
                    return False
        return True
    return held


TANGENT_VARIANTS = 16
"""A derived tangent's forms proposed a root (`error.choose`'s `variants`): its range filter reads more than
a stable form's, one grouping of a product in range among others of one price (exact GELU's coefficient
before its direction, row 15213)."""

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
    """One checked source body and its declared dispatch key and return convention."""

    name: str
    policy: str
    target: str
    case: int
    operands: tuple[jax.ShapeDtypeStruct, ...]
    body: str | printed.Body = dataclasses.field(hash=False, compare=False)
    single: bool = dataclasses.field(hash=False, compare=False)
    """Whether the declaration returns one array (its form's one output), else a tuple of them."""
    written: jcore.Jaxpr | None = dataclasses.field(default=None, hash=False, compare=False)
    shaped: bool = dataclasses.field(default=True, hash=False, compare=False)
    """Whether its table keys it by shapes and dtypes, else by dtypes alone (`_generated.Forms.shaped`)."""
    ranked: bool = dataclasses.field(default=True, hash=False, compare=False)
    """Whether a dtypes key holds its operands' ranks, else the form runs at every rank
    (`_generated.Forms.ranked`)."""


def _tangent_chosen(qualified: str, form: TangentForm) -> list[_Chosen]:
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
        if _rendered_body(first.body) != _rendered_body(chosen.body):
            raise ValueError(f"{qualified}: its rows forms at {chosen.policy}, {chosen.target} differ by "
                             f"rank (cases {first.case} and {chosen.case}); one form runs every rank")
    return list(kept.values())


def _rendered_body(body: str | printed.Body) -> str:
    return body.render("form") if isinstance(body, printed.Body) else body


def _tangent_case(qualified: str, form: TangentForm, case: int, primals, signatures: set,
                  made: dict) -> list[_Chosen]:
    """One case of `_tangent_chosen`, its forms by policy and target (`_TangentCase`)."""
    held = _TangentCase.of(qualified, form, primals, made)
    if held.signature in signatures:
        raise ValueError(f"{qualified}: a second case of the dtype signature {held.signature}")
    signatures.add(held.signature)
    found = []
    for target in form.cases.targets:
        for policy in form.cases.policies:
            candidate, closed = held.chosen(policy, target, f"{qualified} ({policy}, {target}, {case})")
            made[held.key(policy)] = tangents_sliced(candidate.function, held.count)
            # A body of bindings (`printed.formed`), a compensated one's sums kept as pairs, whose spans the
            # module's other forms share factor into helpers (`_component_sharing`).
            rows = form.layout == "rows"
            text, _ = printed.formed(closed, compensated=candidate.compensated, borrow_shapes=True,
                                     borrow_placement=True, rows=rows)
            printed.held(printed.loaded(text.render("form"), "form"), closed)
            found.append(_Chosen(held.name, policy, target, case, held.operands, text,
                                 len(closed.jaxpr.outvars) == 1, shaped=False))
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
            in_range(function, operands, edged, truth=truth, primals=len(primals)),
            in_range(function, operands, edged, truth=truth, primals=len(primals), plain=function),
            (*operands, *tangent_types),
            dataclasses.replace(cases, operands=((*operands, *tangent_types),),
                                draw=tangents.cotangents_drawn(cases.draw, len(tangent_types)),
                                families={label: tangents.cotangents_drawn(draw, len(tangent_types))
                                          for label, draw in cases.families.items()}),
            made)

    @property
    def signature(self) -> tuple:
        return _generated.dtypes_of(self.operands)

    @property
    def single(self) -> bool:
        return not isinstance(jax.eval_shape(self.function, *self.operands), tuple)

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
        return _provisional(self.name, self.single, {**self.made, self.key(policy): function})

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
        from dew import algebra
        from dew.nn.derived import tangents

        checked = admits(self.both(self.whole), self.pulled, self.pulled_cases, label,
                         truth=tangents.with_transpose(self.truth, len(self.primals), len(self.values)))
        wide = any(jnp.dtype(operand.dtype) == jnp.float64 for operand in self.operands)

        # Each candidate's transpose and its transposability read once, however many forms it is held
        # against: the gate compiles a form once by the function it is given (`admits`).
        both = functools.cache(self.both)

        @functools.cache
        def transposes(candidate: Callable) -> bool:
            return self.transposable(candidate, policy, label)

        def gate(candidate: Callable, reference: Callable) -> bool:
            # A float64 case is held in range alone (`own`): check 1 judges no float64 form, its truth of
            # its own precision, where a ratio of two forms' roundings decides nothing. A reference JAX does
            # not transpose (one never admitted, `error._chosen`'s `bars`) holds no candidate against it.
            if not transposes(candidate):
                return False
            return wide or (transposes(reference) and checked(both(candidate), both(reference)))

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

        def chose(held: Callable) -> error.Choice:
            # A float64 case chosen with 64-bit values on, its operands' dtype (its form the engine's, where a
            # float64 call's tangent would otherwise be the meaning's own derivative, `tangents._truth`).
            with jax.enable_x64(new_val=wide):
                return _chosen_case(held)

        def _chosen_case(held: Callable) -> error.Choice:
            return error.choose(self.whole, self.operands, accurate=policy == "accurate",
                                saturation=algebra.SATURATION, admits=gate,
                                in_range=functools.partial(own, held=held), baseline=self.outgoing,
                                equal=self.equal,
                                linear=range(len(self.primals), 2 * len(self.primals)),
                                laws=unit_norm.laws(self.form.meaning, self.primals),
                                variants=TANGENT_VARIANTS)

        # Anywhere else the site is differentiated while its form is chosen, the form as written stands in.
        with _generating(policy, target), self.standing(policy, self.function):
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


def _chosen(qualified: str, form: StableForm | ComponentForm | TangentForm) -> list[_Chosen]:
    """Stable forms are selected by error and price; components preserve the traced arithmetic."""
    from dew import algebra

    if isinstance(form, TangentForm):
        return _tangent_chosen(qualified, form)
    name = qualified.rsplit(".", 1)[1]
    if isinstance(form, ComponentForm):
        _check_cases(form.cases)
    found = []
    for target in form.cases.targets:
        for case, operands in enumerate(form.cases.operands):
            for policy in form.cases.policies:
                label = f"{qualified} ({policy}, {target}, {case})"
                written = None
                if isinstance(form, ComponentForm):
                    single, text, written = _component(form, operands, policy, target, label)
                else:
                    gate = admits(form.function, operands, form.cases, label)
                    with _generating(policy, target):
                        choice = error.choose(form.function, operands, accurate=policy == "accurate",
                                              saturation=algebra.SATURATION, admits=gate)
                        candidate = choice.chosen
                        single = _single_result(jax.eval_shape(form.function, *operands))
                        closed = jax.make_jaxpr(candidate.form or candidate.function)(*operands)
                    text, _ = printed.source(closed, "form", compensated=candidate.compensated)
                if found and found[0].single != single:
                    raise ValueError(f"{label}: a declaration must keep its array or tuple result convention")
                found.append(_Chosen(name, policy, target, case, operands, text, single, written))
    return found


def _check_cases(cases: Cases) -> None:
    if any(arg.sharding is not None or arg.weak_type for operands in cases.operands for arg in operands):
        raise printed.Unprintable("a flat component case must be unplaced and strongly typed")
    for variants in (tuple(map(case_of, cases.operands)), cases.policies, cases.targets):
        if len(set(variants)) != len(variants):
            raise ValueError("a component has duplicate dispatch keys")


@contextlib.contextmanager
def _generating(policy: str, target: str) -> Iterator[None]:
    """The context a declaration's case is traced and chosen in (`_chosen`), a stable form's and a
    component's alike: priced for `target` (`_cache.ALGEBRA`'s), and the run's numerics `policy` names
    (`generation.run_precision`: the accurate forms for "accurate", the fast ones for "default"), which a
    declaration reading `generation.numerics()` traces by."""
    with (_cache.ALGEBRA(dataclasses.replace(_cache.ALGEBRA.value, target=target)),
          generation.run_precision(Numerics(forms="accurate" if policy == "accurate" else "fast"))):
        yield


def _component(form: ComponentForm, operands, policy: str, target: str, label: str
               ) -> tuple[bool, printed.Body, jcore.Jaxpr]:
    with _generating(policy, target):
        closed, shaped = jax.make_jaxpr(form.function, return_shape=True)(*operands)
    if closed.effects:
        raise printed.Unprintable(f"{label}: a component has effects")
    for atom in (*closed.jaxpr.invars, *closed.jaxpr.outvars):
        if not isinstance(aval := atom.aval, ShapedArray) or not aval.sharding.mesh.empty:
            raise printed.Unprintable(f"{label}: a flat component cannot preserve placement")
    flattened, _ = printed.formed(closed, borrow_shapes=True)
    return _single_result(shaped), flattened, closed


def _admit_components(module: str, chosen: Sequence[_Chosen], text: str) -> None:
    if not any(found.written is not None for found in chosen):
        return
    emitted = printed.loaded_module(text, module)
    for found in chosen:
        if found.written is None:
            continue
        qualified = f"{module}.{found.name}"
        form = DECLARATIONS[qualified]
        assert isinstance(form, ComponentForm)
        label = f"{qualified} ({found.policy}, {found.target}, {found.case})"
        entry = emitted[found.name]
        assert callable(entry)
        candidate = functools.partial(entry, policy=found.policy, target=found.target)
        reference = jcore.jaxpr_as_fun(found.written)
        single = found.single

        def written(*values, reference=reference, single=single):
            output = reference(*values)
            return output[0] if single else tuple(output)

        def flat(*values, candidate=candidate, single=single):
            value = candidate(*values)
            return (value,) if single else value

        printed.held(flat, found.written)
        if not admits(form.truth, found.operands, form.cases, label)(candidate, written):
            raise ValueError(f"{label}: the emitted entrypoint did not pass Check 1")


@contextlib.contextmanager
def _bootstrapping() -> Iterator[None]:
    """A scope for generation's own derived tangents (`_bootstrap`), each standing in for the generated
    module's (`tangents.overridden`) until it ends."""
    from dew.nn.derived import tangents

    with tangents.overridden({}):
        yield


def _provisional(name: str, single: bool, entries: Mapping[tuple, Callable]):
    """`entries` (each a form by its policy, target and dtype signature) as the derived tangent `name`'s forms
    while a form of it is chosen (`_tangent_chosen`): a context (`tangents.overridden`)."""
    from dew.nn.derived import tangents

    def flat(function: Callable) -> Callable:
        def flattened(*values):
            found = function(*values)
            return found if isinstance(found, tuple) else (found,)
        return flattened

    cases = {key: flat(function) for key, function in entries.items()}
    return tangents.overridden({name: _generated.Forms(single=single, cases=cases, shaped=False)})


def _bootstrap(module: str, chosen: Sequence[_Chosen], declared: Sequence[str]) -> None:
    """The derived tangents chosen so far, loaded from their generated module's text, standing in for the
    written module's within generation's scope (`_bootstrapping`), so a later declaration whose candidates
    differentiate an earlier one's site (a logistic's through Dew's accurate exponential) runs its generated
    form, as a run of the written module does: each tangent is generated over those before it, in its
    declaring module's order."""
    from dew.nn.derived import tangents

    emitted, factored = _emitted({module: chosen})
    made = {one.name for one in chosen}
    names = [qualified for qualified in declared if qualified.rsplit(".", 1)[1] in made]
    _, text = _written(module, chosen, names, emitted[module], factored)
    loaded = printed.loaded_module(text, f"{module}_derived")
    tables: dict[str, _generated.Forms] = {}
    for name in made:
        if not isinstance(table := loaded[_generated.table_name(name)], _generated.Forms):
            raise TypeError(f"{module}'s generated {name} holds no table of forms")
        tables[name] = table
    tangents.stand_in(tables)


def _bodies(chosen: Sequence[_Chosen], numbered: collections.Counter[str], reserved: Collection[str]):
    """A declaring module's distinct bodies, each by its private function's name, and each case's: a
    declaration's `name` numbered by `numbered`, which counts each name's bodies across every module
    generated together, so a name two modules declare (a `step` in two of them) names each one's apart
    where the sharing pass reads them in one namespace (`_component_sharing.shared`), and no number naming a
    declaration (`reserved`: a module's `step` and `_step_1`), whose function its module writes."""
    active: dict[_Chosen, str] = {}
    by_body: dict[tuple[str, str | printed.Body], str] = {}
    bodies: dict[str, str | printed.Body] = {}
    for found in chosen:
        key = found.name, found.body
        if key not in by_body:
            while (function := f"_{found.name}_{numbered[found.name]}") in reserved:
                numbered[found.name] += 1
            numbered[found.name] += 1
            by_body[key] = function
            bodies[function] = found.body
        active[found] = by_body[key]
    return bodies, active


SHARED = "dew.nn.derived.shared"
"""The generated module of the component helpers every generated module shares (`_component_sharing`): one
helper wherever a span recurs, in one declaring module or across several, so a module splits along its own
seams without writing a helper twice."""


@dataclasses.dataclass(frozen=True)
class _Emitted:
    """A declaring module's generated bodies (`_bodies`) once shared: each body it keeps, and each case a
    shared helper's call alone answers, bound in its table (`_component_sharing.bound_call`)."""

    bodies: dict[str, str | printed.Body]
    named: dict[_Chosen, str]
    bound: dict[_Chosen, printed.Call]


def _emitted(by_module: Mapping[str, Sequence[_Chosen]]
             ) -> tuple[dict[str, _Emitted], dict[str, printed.Body]]:
    """Each module's bodies with the spans its components share with any other's factored into helpers
    (`_component_sharing.shared`, over every sharing module at once), and those helpers. A module holding a
    stable form's compensated text (a body of no bindings to share) keeps its bodies as they are."""
    declared = sorted({found.name for chosen in by_module.values() for found in chosen})
    numbered: collections.Counter[str] = collections.Counter()
    per = {module: _bodies(chosen, numbered, declared) for module, chosen in by_module.items()}
    branches: dict[printed.Body, str] = {}
    per = {module: ({name: _hoisted(body, branches) for name, body in bodies.items()}, named)
           for module, (bodies, named) in per.items()}
    sharing = [module for module, (bodies, _) in per.items()
               if not any(isinstance(body, str) for body in bodies.values())]
    # The branches shared too: two alike but for an extent (a form's at each width) one helper's calls.
    hoisted = {name: body for body, name in branches.items()}
    components = {**hoisted, **{name: body for module in sharing for name, body in per[module][0].items()
                                if isinstance(body, printed.Body)}}
    shared = _component_sharing.shared(components, reserved=declared) if components else {}
    factored = {**{name: shared[name] for name in hoisted},
                **{name: body for name, body in shared.items() if name not in components}}
    made = {}
    for module, (bodies, named) in per.items():
        if module not in sharing:
            made[module] = _Emitted(bodies, named, {})
            continue
        bound = {}
        for found, name in named.items():
            # A shape-general form's call binds no extent of its case (`_Chosen.shaped`).
            call = None if not found.shaped else _component_sharing.bound_call(
                shared[name], factored, tuple(arg.shape for arg in found.operands))
            if call is not None:
                bound[found] = call
        needed = {name for found, name in named.items() if found not in bound}
        made[module] = _Emitted({name: shared[name] for name in bodies if name in needed}, named, bound)
    return made, factored


def _hoisted(body: str | printed.Body, branches: dict[printed.Body, str]) -> str | printed.Body:
    """`body` with each branch a switch of it chooses (`printed.Switch`) a shared helper's call, `branches`
    naming each distinct branch once (`shared_branch_<n>`, its own switches hoisted first): the same range
    rescue chosen in several forms (the SSD chunk's forward and pullback at each policy) printed once."""
    return body if not isinstance(body, printed.Body) else _hoisted_body(body, branches)


def _hoisted_body(body: printed.Body, branches: dict[printed.Body, str]) -> printed.Body:
    """`_hoisted` of a printed body."""
    def named(branch: printed.Body | None, label: str) -> tuple[str, None]:
        if branch is None:
            return label, None
        return branches.setdefault(_hoisted_body(branch, branches), f"shared_branch_{len(branches)}"), None

    def lifted(statement):
        if not (isinstance(statement, printed.Binding) and isinstance(statement.value, printed.Switch)):
            return statement
        switch = statement.value
        chosen = tuple(named(branch, label) for label, branch in switch.branches)
        return dataclasses.replace(statement, value=dataclasses.replace(switch, branches=chosen))

    return dataclasses.replace(body, statements=tuple(map(lifted, body.statements)))


def _header(first: str, names: Sequence[str]) -> list[str]:
    sets = rules.admitted(accurate=False, dev=True)
    lines = [f'"""Generated by `python -m tools.algebra.generate` {first}; do not edit.', ""]
    if names:
        lines.append(f"Declarations: {', '.join(names)}.")
    lines += [f"Rule sets: {', '.join(found.name for found in sets)}.",
              f"Measured on {jax.default_backend()}.",
              "", "Receipts:"]
    lines += [f"- {found.name}: {found.receipt}" for found in sets]
    return [*_flowed(lines), '"""', ""]


def _rendered(sources: Mapping[str, str | printed.Body]) -> list[str]:
    body: list[str] = []
    for name, source in sources.items():
        text = source.render(name) if isinstance(source, printed.Body) else source.replace(
            "def form(", f"def {name}(", 1)
        body += ["", "", *text.splitlines()]
    return body


def _helpers_written(factored: Mapping[str, printed.Body]) -> str:
    """The shared helpers' module: its header and each helper printed."""
    body = _rendered(factored)
    return "\n".join([*_header("for every generated module's shared spans", ()),
                      *printed.imports("\n".join(body)), *body]) + "\n"


def _helper_reads(sources: Iterable[str | printed.Body | printed.Call],
                  factored: Mapping[str, printed.Body]) -> list[str]:
    """The shared helpers `sources` (bodies and bound table calls) call, read off their typed calls, in the
    helpers' module's order. A body of printed text (a compensated form's) shares nothing."""
    found: set[str] = set()

    def visit(value) -> None:
        if isinstance(value, printed.Switch):
            found.update(label for label, branch in value.branches if branch is None and label in factored)
            for part in (value.index, *value.operands):
                visit(part)
        elif isinstance(value, printed.Call):
            if isinstance(value.callee, str) and value.callee in factored:
                found.add(value.callee)
            for part in (*value.operands, *(operand for _, operand in value.keywords)):
                visit(part)
        elif isinstance(value, printed.StaticTuple):
            for part in value.values:
                visit(part)

    for source in sources:
        if isinstance(source, printed.Body):
            for statement in source.statements:
                if isinstance(statement, printed.Binding):
                    visit(statement.value)
            for output in source.outputs:
                visit(output)
        elif isinstance(source, printed.Call):
            visit(source)
    return [name for name in factored if name in found]


def _written(module: str, chosen: Sequence[_Chosen], names: Sequence[str], emitted: _Emitted,
             factored: Mapping[str, printed.Body]) -> tuple[str, str]:
    """The generated module's text: its header, each chosen form printed (`printed.source`), the shared
    helpers it calls imported (`_shared`), and each declaration's function, which picks its form by policy,
    target and its operands' shapes and dtypes; and the same module with those helpers written in place of
    their import, which admission loads before the helpers' module is written (`_admit_components`)."""
    body = _rendered(emitted.bodies)
    declared = sorted({found.name for found in chosen})
    for name in declared:
        own = [found for found in chosen if found.name == name]
        single = own[0].single
        policy, target = own[0].policy, own[0].target
        table = _generated.table_name(name)
        shaped, ranked = own[0].shaped, own[0].ranked
        keyed = case_of if shaped else functools.partial(_generated.dtypes_of, ranked=ranked)
        body += ["", "", f"{table} = _generated.Forms(single={single}, cases={{"]
        for found in own:
            operands = _runs(repr(operand) for operand in keyed(found.operands))
            body += printed.wrapped(f"    ({found.policy!r}, {found.target!r}, (", operands,
                                    ",)):" if len(operands) == 1 else ")):")
            binding = emitted.bound.get(found)
            if binding is None:
                body.append(f"        {emitted.named[found]},")
            elif not binding.keywords:
                body.append(f"        {binding.callee},")
            else:
                args = [str(binding.callee), *(f"{key}={printed.expression(value)}"
                                               for key, value in binding.keywords)]
                body += printed.wrapped("        functools.partial(", args, "),")
        keys = ("" if shaped else ", shaped=False") + ("" if ranked else ", ranked=False")
        body += ["}" + keys + ")", "", "",
                 f"def {name}(*operands, policy: str = {policy!r}, target: str = {target!r}):",
                 f'    """{name}\'s generated form for `policy` and `target` at its operands\' case."""',
                 f"    return _generated.call({table}, operands, policy, target)"]
    header = _header(f"from {module}", names)
    reads = _helper_reads([*emitted.bodies.values(), *emitted.bound.values()], factored)
    imports = printed.imports("\n".join(body))
    if reads:
        one = f"from {SHARED} import {', '.join(reads)}"
        lines = [one] if len(one) <= printed.WIDTH else [
            f"from {SHARED} import (", *(f"    {name}," for name in reads), ")"]
        # Last in Dew's section, in module order: after `dew.nn.derived`'s dispatch.
        imports += lines
    text = "\n".join([*header, *imports, *body]) + "\n"
    inlined = _rendered({name: factored[name] for name in _closure(reads, factored)})
    admitted = "\n".join([*header, *printed.imports("\n".join([*inlined, *body])), *inlined, *body]) + "\n"
    return text, admitted


def _closure(names: Sequence[str], factored: Mapping[str, printed.Body]) -> list[str]:
    """`names` and every helper they call in turn, in the helpers' module order."""
    held, pending = set(), list(names)
    while pending:
        if (name := pending.pop()) in held:
            continue
        held.add(name)
        pending += _helper_reads([factored[name]], factored)
    return [name for name in factored if name in held]


def _runs(keys: Iterable[str]) -> list[str]:
    """A case key's operand entries, each run of one repeated entry starred once (`*(key,) * count`)."""
    return [key if count == 1 else f"*({key},) * {count}"
            for key, count in ((key, len(list(run))) for key, run in itertools.groupby(keys))]


def _single_result(shaped) -> bool:
    """Whether a function's result `shaped` (`jax.eval_shape`'s) is one array, else a tuple of them; another
    structure is refused, a generated form returning its outputs as a tuple."""
    if isinstance(shaped, jax.ShapeDtypeStruct):
        return True
    if isinstance(shaped, tuple) and all(isinstance(leaf, jax.ShapeDtypeStruct) for leaf in shaped):
        return False
    raise ValueError(f"a declaration returns an array or a tuple of arrays, not {jax.tree.structure(shaped)}")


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


def _path(module: str) -> Path:
    """The generated module's path: the module of Dew's derived tables named as the declaring module
    (`dew.nn.derived.<module>`)."""
    return _derived() / f"{module.rsplit('.', 1)[1]}.py"


def _derived() -> Path:
    """The directory of Dew's derived tables (`dew.nn.derived`)."""
    from dew.nn import derived

    return Path(derived.__file__).parent


GENERATION_MATMUL = EXACT_FLOAT32
"""The precision of a product that states none while generation selects, prints and admits forms
(`configured_precision`): the precision the written modules state, whatever the generating
process's default. A product that states its own precision keeps it."""


def generate(*, check: bool = False) -> tuple[Generated, ...]:
    """Every declaring module's declarations generated into its module, all together (their components share
    one helper module, `_shared`), or, with `check`, compared with what generation writes: the texts kept
    for the inputs it reads (`_kept`) where some process regenerated them, else regenerated in memory and
    kept. Raises where a written module is not what generation writes."""
    for module in DECLARING:
        importlib.import_module(module)
    kept = _kept() if check else None
    if kept is not None and (record := _read_kept(kept)) is not None:
        writes = [(_SOURCE / path, text, tuple(declared)) for path, text, declared in record["writes"]]
        return _compared(writes, record["rules"])
    return _generated_now(check, kept)


_SOURCE = Path(__file__).resolve().parents[2]
"""The checkout's root, holding the generator and Dew's package, the written modules' paths kept relative to
it (`_kept`): a record kept on one checkout serves another."""


def _inputs() -> list | None:
    """What generation reads, the key of the texts it writes (`_kept`): the code of the generator and its
    declaring modules (every module beside this one, `_tools`), every module of Dew's they can import and
    what they take of Rime (`_code.code_digest`), the libraries that compute (their releases), Python's and
    the backend measured on. None where no closure of that code bounds it (`_code.Unscoped`)."""
    import hashlib

    from dew import _code

    tools = _tools()
    try:
        digest = _code.scoped_digest(*sorted({name for path in tools for name in _dews(path)}))
    except _code.Unscoped as unscoped:
        _log.info("generation's inputs hold no closure, its texts kept for none: %s", str(unscoped))
        return None
    own = hashlib.blake2b(b"".join(path.name.encode() + path.read_bytes() for path in tools)).hexdigest()
    releases = [(name, importlib.metadata.version(name)) for name in ("jax", "jaxlib", "numpy")]
    return [own, digest, releases, sys.version, jax.default_backend()]


def _tools() -> list[Path]:
    """The generator's modules and its declaring modules, every module beside this one, in name order."""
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
    """Where the texts generation writes for its inputs are kept (`_inputs`): in the derivations' store
    (`stored.directory`, a directory processes on many machines may share), its record named by those
    inputs; None where no closure bounds them."""
    import hashlib
    import json

    from dew.algebra import stored

    inputs = _inputs()
    if inputs is None:
        return None
    name = hashlib.blake2b(json.dumps(inputs).encode(), digest_size=20).hexdigest()
    return Path(stored.directory()) / "generated" / f"{name}.json"


def _read_kept(path: Path) -> dict | None:
    """The record kept at `path` (`_kept`), None where none is or it cannot be read (`_cache.read_kept`)."""
    found = _cache.read_kept(path)
    return found if isinstance(found, dict) else None


def _compared(writes: Sequence[tuple[Path, str, tuple[str, ...]]], sets: Sequence[str]
              ) -> tuple[Generated, ...]:
    """Each written module compared with what generation writes (`writes`: its path, text and declarations):
    raises naming each that differs, its first lines of difference."""
    stale = []
    for path, text, _ in writes:
        written = path.read_text() if path.exists() else ""
        if written != text:
            stale.append("\n".join([str(path), *itertools.islice(difflib.unified_diff(
                written.splitlines(), text.splitlines(), "written", "generated", lineterm=""), 40)]))
    if stale:
        raise ValueError("generated modules differ from what generation writes; run `python -m "
                         "tools.algebra.generate`:\n" + "\n".join(stale))
    return tuple(Generated(declared, str(path), TESTS, tuple(sets))
                 for path, _, declared in writes)


def _generated_now(check: bool, kept: Path | None) -> tuple[Generated, ...]:
    """`generate`'s generation proper: every declaration generated now, its texts written, or, with `check`,
    compared (`_compared`) and kept at `kept` for every later check of the same inputs."""
    if not DECLARATIONS:
        raise ValueError(f"no declarations: none of {DECLARING} declared a stable form here (a registry "
                         f"other than the declaring modules' own reads none)")
    # The declaring modules' own declarations alone, in `DECLARING`'s order, each's by name: one another
    # module's import made writes nothing, and where a module lies orders none.
    by_module: dict[str, list[str]] = {module: [] for module in DECLARING}
    for qualified in sorted(DECLARATIONS):
        if (module := qualified.rsplit(".", 1)[0]) in by_module:
            by_module[module].append(qualified)
    by_module = {module: declared for module, declared in by_module.items() if declared}
    # A module's derived tangents in the order it declares them: each is generated over those before it
    # (`_bootstrap`), a logistic's after the exponential its forward reads.
    for module, declared in by_module.items():
        if any(isinstance(DECLARATIONS[qualified], TangentForm) for qualified in declared):
            by_module[module] = [qualified for qualified in DECLARATIONS if qualified in declared]
    sets = tuple(found.name for found in rules.admitted(accurate=False, dev=True))
    with configured_precision(GENERATION_MATMUL), _bootstrapping():
        found: dict[str, list[_Chosen]] = {}
        for module, declared in by_module.items():
            found[module] = []
            for qualified in declared:
                found[module] += _chosen(qualified, DECLARATIONS[qualified])
                if isinstance(DECLARATIONS[qualified], TangentForm):
                    _bootstrap(module, found[module], declared)
        emitted, factored = _emitted(found)
        texts = {module: _written(module, found[module], by_module[module], emitted[module], factored)
                 for module in by_module}
        for module, (_, admitted) in texts.items():
            _admit_components(module, found[module], admitted)
    writes = [(_path(module), text, tuple(by_module[module])) for module, (text, _) in texts.items()]
    writes.append((_derived() / f"{SHARED.rsplit('.', 1)[1]}.py", _helpers_written(factored), ()))
    if check:
        if kept is not None:
            record = {"writes": [[str(path.resolve().relative_to(_SOURCE)), text, list(declared)]
                                 for path, text, declared in writes], "rules": list(sets)}
            _cache.keep(kept, record, "the texts generation writes", once=True)
        return _compared(writes, sets)
    for path, text, _ in writes:
        path.write_text(text)
    return tuple(Generated(declared, str(path), TESTS, sets)
                 for path, _, declared in writes)


def main(argv: Sequence[str] | None = None) -> int:
    """The generator's command: generate every declaration, or `--check`."""
    parser = argparse.ArgumentParser(prog="python -m tools.algebra.generate", description=__doc__)
    parser.add_argument("--check", action="store_true",
                        help="regenerate in memory (or read the texts kept for the same inputs) and compare")
    arguments = parser.parse_args(argv)
    for found in generate(check=arguments.check):
        sys.stderr.write(f"{'checked' if arguments.check else 'wrote'} {found.module}\n")
    return 0


if __name__ == "__main__":
    # Run as a script this file is `__main__`, a module of its own beside the one the declaring modules
    # register with: the command is that module's.
    from tools.algebra import generate as declared

    sys.exit(declared.main())
