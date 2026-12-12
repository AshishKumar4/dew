"""The program pass (docs/design/algebra.md §6.7): a function's jaxpr held as terms (`terms.region`), the
admitted rule sets run to their fixpoint or the region's limits, and its roots' cheapest forms under the cost
model extracted together and evaluated in place of the program's own. The bodies of its nested programs,
scans, loops, conditionals, checkpoints and custom derivatives' primal calls are rewritten in place, each a
region of its own, and kept bodies, never unrolled. Each rewrite is recorded in the one kernel report
(`dew.nn.kernels.templates.report.rewrites`)."""

from __future__ import annotations

import collections
import contextlib
import dataclasses
import functools
import hashlib
import itertools
import math
import threading
import time
import weakref
from collections.abc import Callable, Collection, Hashable, Iterable, Iterator, Mapping, Sequence
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax._src import api_util, config as jax_config
from jax._src.interpreters import partial_eval
from jax.core import ShapedArray, eval_jaxpr
from jax.extend import core as jcore

from dew import _cache, _code
from dew._cache import ALGEBRA
from dew._facts import Held
from dew.algebra import (
    carry,
    cost,
    engine,
    extract,
    forms,
    fusion,
    records,
    rules,
    setting,
    stored,
    terms,
    walks,
)
from dew.nn.derivative_kinds import Activation, Algebra, KernelGlue, Surrogate, marked_call_p
from dew.nn.kernels import generation, targets
from dew.nn.programs import (
    called,
    control_flow,
    inlined,
    is_inlined_call,
    live,
    platform_branch,
    with_bodies,
    with_bodies_of,
    with_equations,
)


@dataclasses.dataclass(frozen=True)
class Rewrite:
    """A region's terms (`terms.region`), each root's cheapest form by its key (`terms.key`; `picked`, empty
    where none is cheaper than the region as traced), and the report of the rewrite that chose them."""

    region: terms.Region
    picked: Mapping[Hashable, terms.Term]
    report: engine.AlgebraReport


ARMS = (rules.UNDIFFERENTIATED, carry.CARRIED)
"""Each derivation's own set a receipt's arm may leave out (`passes`' `without`) beside the registered sets:
one whose derivation still makes a program without it (`carry.CARRIED`: the split's traced forms). A
derivation's defining set (`derive._sets`' decoupled ones, a scan's own identities, `linear_scan`'s, which no
`Rules` holds) makes its program, which no arm has without it, and a dev-time set runs at dev time alone:
neither is an arm's."""


def nameable() -> frozenset[str]:
    """The sets a receipt's arm may leave out: every registered set but a dev-time one, and each of `ARMS`."""
    registered = frozenset(name for name, sets in rules.RULES.items() if not sets.dev)
    return registered | {sets.name for sets in ARMS}


@contextlib.contextmanager
def passes(on: bool = True, target: str | None = None, without: Collection[str] = ()) -> Iterator[None]:
    """Within the block, the programs Dew compiles are rewritten (`on`) or not, priced for the GPU `target`
    names (None: the process's own), by every rule set but those `without` names (a receipt's arm, §1.6,
    `nameable`: a name no arm may leave out is refused, as an arm without it would measure nothing): a
    context of JAX's trace, so a program held across the switch traces afresh (`dew._cache.ALGEBRA`). The
    accuracy gate holds it off for a reference arm and the float64 truth."""
    if unknown := sorted(set(without) - nameable()):
        raise ValueError(f"no arm leaves out {unknown}: an arm may leave out {sorted(nameable())}; a "
                         "dev-time set runs at dev time alone, and a derivation's defining set (decoupled, a "
                         "scan's own identities) makes its program, which no arm has without it")
    with ALGEBRA(dataclasses.replace(ALGEBRA.value, on=on, target=target, without=frozenset(without))):
        yield


def rewritten(fn: Callable, *, saturation: engine.Saturation = engine.SATURATION,
              static_argnums: int | tuple[int, ...] | None = None,
              static_argnames: str | tuple[str, ...] | None = None, kernels: bool = False) -> Callable:
    """`fn` with its program rewritten where the switch is on (`passes`): its static arguments bound as the
    jit around it binds them (`static_argnums`, `static_argnames`), traced over the others, its terms
    saturated under the rule sets the run's numerics admit (`rules.admitted`: the `exact` sets alone under
    the accurate forms, `generation.numerics`, which the trace context keys) and its values evaluated in
    their cheapest forms; with `kernels` (the compile point's, `options.program`), its regions written as
    Dew's kernels where they take them (`fusion.fused_program`), which a program a kernel itself traces (a
    fused prologue's producer, a score mod) never is. Its arguments, outputs and their structure are
    `fn`'s."""
    # The static positions and names as jit resolves them, by JAX's own inference: the spelling omitted is
    # read from the signature, and where both are given each is taken as given (a union of the two made a
    # static of an argument jit traces, passed the other way).
    numbers, names = static_argnums, static_argnames
    signature = api_util.fun_signature(fn)
    if signature is not None:
        numbers, names = api_util.infer_argnums_and_argnames(signature, numbers, names)
    numbers = set(() if numbers is None else (numbers,) if isinstance(numbers, int) else numbers)
    names = set(() if names is None else (names,) if isinstance(names, str) else names)

    @functools.wraps(fn)
    def run(*args, **kwargs):
        # Under `jax.disable_jit` a program runs as Python, its values concrete, so nothing is traced to
        # rewrite.
        if not ALGEBRA.value.on or jax_config.disable_jit.value:
            return fn(*args, **kwargs)
        accurate = generation.numerics().forms == "accurate"
        statics = _statics(args, numbers)
        fixed = {name: value for name, value in kwargs.items() if name in names}
        dynamic, named = _dynamic(args, kwargs, numbers, names)

        def bound(dynamic_args, dynamic_kwargs):
            given = iter(dynamic_args)
            whole = [args[number] if number in statics else next(given) for number in range(len(args))]
            return fn(*whole, **fixed, **dynamic_kwargs)

        closed, shaped = jax.make_jaxpr(bound, return_shape=True)(dynamic, named)
        done = rewrite(closed, jax.tree.leaves((dynamic, named)), accurate=accurate, saturation=saturation,
                       kernels=kernels)
        return jax.tree.unflatten(jax.tree.structure(shaped), done)
    return run


def rewritten_program(closed: jcore.Jaxpr, *,
                      saturation: engine.Saturation = engine.SATURATION) -> jcore.Jaxpr:
    """`closed`, a jit's own trace of a program at the compile point, its bodies and its own math rewritten
    and its regions written as Dew's kernels where the switch is on (`passes`, `rewrite`'s walks,
    `kernels`): `closed` itself where no rule changes it, so the trace jit made lowers as it is, never
    staged again (a Dory-4B training step's replay of its unchanged program, 1.8 seconds of its
    compile). The pass's whole seconds are recorded (`_passed`)."""
    if not ALGEBRA.value.on:
        return closed
    # Lowered as rewritten: no transformation differentiates past it (`fusion.LOWERED_AS_REWRITTEN`).
    token = fusion.LOWERED_AS_REWRITTEN.set(True)
    try:
        return _passed(closed, generation.numerics().forms == "accurate", saturation, kernels=True)
    finally:
        fusion.LOWERED_AS_REWRITTEN.reset(token)


@dataclasses.dataclass(frozen=True)
class _Scope:
    """Pass-scoped keys computed once outside `shard_map` contexts (`_passed`, `_within`)."""

    deriving: Hashable
    kernels_key: tuple | None
    fusion_base: tuple[Hashable, Hashable] | None

    @functools.cached_property
    def structural_safe(self) -> bool:
        """Walk the context only if a body actually tries cross-trace reuse."""
        return not _holds_retained_object(self.fusion_base)

    @functools.cached_property
    def store_key(self) -> bytes | None:
        """The part of every body's persistent key shared by the pass. Runtime rule sets carry
        identity keys, so they stop here along with other process-local choices."""
        from dew.algebra.fusion_prices import stated_context

        chosen = None
        if self.fusion_base is not None:
            chosen = stated_context(self.fusion_base)
            if chosen is None:
                return None
        # The kernel key's leading entry is already in the stated choice context.
        rest = None if self.kernels_key is None else self.kernels_key[1:]
        stated = terms.plain_key((self.deriving, rest, chosen))
        if stated is None:
            return None
        return repr((stated, stored.versions(), _code.code_digest(__name__))).encode()


def _holds_retained_object(value) -> bool:
    """Whether a trace key would keep an array or an identity-pinned object alive."""
    visited: dict[int, object] = {}

    def contains(part) -> bool:
        # A scope repeats large trees of immutable option values. Do not ask the ABC and
        # dataclass machinery about each scalar, or traverse a shared subtree twice.
        kind = type(part)
        if kind in (str, int, float, bool, bytes, type(None)):
            return False
        if isinstance(part, (jax.Array, _cache.Same)):
            return True
        identity = id(part)
        if identity in visited:
            return False
        if isinstance(part, (tuple, list, frozenset, set)):
            visited[identity] = part
            return any(map(contains, part))
        if isinstance(part, Mapping):
            visited[identity] = part
            return any(contains(k) or contains(v) for k, v in part.items())
        if dataclasses.is_dataclass(part) and not isinstance(part, type):
            visited[identity] = part
            return any(contains(getattr(part, field.name)) for field in dataclasses.fields(part))
        return False

    return contains(value)


_SCOPES_HELD = 64
"""How many structurally safe scopes `_scope_for` holds, the least recently made dropped past it."""

_SCOPES: collections.OrderedDict[_Scope, _Scope] = collections.OrderedDict()
"""Each structurally safe scope (`_Scope.structural_safe`) by its keys, so every body entered under one
context (each manual mesh's body made a scope of its own) takes one scope, its context walked once. A scope
whose context holds an array or an identity-pinned object is never held: holding it would keep that
alive."""


def _scope_for(accurate: bool, saturation: engine.Saturation, kernels: bool) -> _Scope:
    """Compute derivation and kernel-choice keys once for the current trace and mesh context: a scope alike in
    every key the one held for them (`_SCOPES`)."""
    made = _scope_of(accurate, saturation, kernels)
    if not kernels:
        return made
    with _HOLDING:
        held = _SCOPES.get(made)
        if held is not None:
            _SCOPES.move_to_end(made)
            return held
    if made.structural_safe:
        with _HOLDING:
            _SCOPES[made] = made
            if len(_SCOPES) > _SCOPES_HELD:
                _SCOPES.popitem(last=False)
    return made


_HOLDING = threading.Lock()
"""The lock `_SCOPES` and `_MAPPED` are read and written under: compiles trace on several threads."""

_MAPPED: collections.OrderedDict[Hashable, _Scope] = collections.OrderedDict()
"""Each manual mesh's body's scope (`_mapped_scope`) by the context it is entered in: the enclosing scope and
what `_entering` enters from it (the map's equation's interned context, its mesh, its newly manual axes and
its variance check), so a step's every map of one mesh from one scope takes one scope, made once."""


def _mapped_scope(enclosing: _Scope | None, mapping: jcore.JaxprEqn, accurate: bool,
                  saturation: engine.Saturation, kernels: bool) -> _Scope:
    """The scope of `mapping`'s body (a manual mesh's map), called in the context `_entering` enters it in:
    `_scope_for`'s there, held by that context (`_MAPPED`), which the enclosing scope and the map's own
    entries determine; a structurally unsafe one (`_Scope.structural_safe`) made anew each time, never
    held."""
    if enclosing is None or not enclosing.structural_safe:
        return _scope_for(accurate, saturation, kernels)
    params = mapping.params
    key = (enclosing, accurate, saturation, kernels, mapping.ctx, params["mesh"], params["newly_manual_axes"],
           params["check_vma"])
    with _HOLDING:
        held = _MAPPED.get(key)
        if held is not None:
            _MAPPED.move_to_end(key)
            return held
    made = _scope_for(accurate, saturation, kernels)
    if kernels and made.structural_safe:
        with _HOLDING:
            _MAPPED[key] = made
            if len(_MAPPED) > _SCOPES_HELD:
                _MAPPED.popitem(last=False)
    return made


def _scope_of(accurate: bool, saturation: engine.Saturation, kernels: bool) -> _Scope:
    """The scope of the current trace and mesh context (`_scope_for`), made anew."""
    deriving = _deriving(accurate, saturation)
    if not kernels:
        return _Scope(deriving, None, None)
    from dew._cache import FORWARD_MODE_ATTENTION, KERNEL_CHOICES, KERNEL_PINS
    from dew._devices import deterministic_ops_requested

    base = fusion.choice_context()
    # Whether a reverse-only kernel may take a recognized call (`recognize._traced_taken`) is a kernel choice:
    # a body rewritten at the compile point or under forward-mode attention is no as-traced body's.
    kernels_key = (base[0], generation.backend(), generation.assumption(), KERNEL_CHOICES.value,
                   KERNEL_PINS.value, generation.draws(), deterministic_ops_requested(),
                   fusion.LOWERED_AS_REWRITTEN.get(), FORWARD_MODE_ATTENTION.value)
    return _Scope(deriving, kernels_key, base)


def _passed(closed: jcore.Jaxpr, accurate: bool, saturation: engine.Saturation, kernels: bool) -> jcore.Jaxpr:
    """One program's pass (`_rewritten`), its whole seconds, its walks of the program among them, recorded
    beside the regions' own (`records.record_pass`): where both entries run it, a jit's trace at the compile
    point (`rewritten_program`) and a function's own (`rewritten`'s `rewrite`)."""
    began = time.perf_counter()
    made = closed
    if closed.eqns:
        # Import tuning (and its tokamax trace-context states) before `_scope_for` captures
        # `trace_context()` so a fresh process's first rewrite holds a complete snapshot.
        storing = None
        if kernels:
            from dew.nn.kernels.tuning import storing_choices

            storing = storing_choices
        scope = _scope_for(accurate, saturation, kernels)
        with storing() if storing is not None else contextlib.nullcontext():
            # A compile point may lower the same trace for multiple candidates. A
            # closed body without captures can replay its rewrites and launch reports.
            if kernels and not closed.constvars and _rewritable(closed) and scope.structural_safe:
                made = _closed(closed, accurate, saturation, kernels, _scope=scope)
            else:
                made = _rewritten(closed, accurate, saturation, kernels, _scope=scope)
    records.record_pass(time.perf_counter() - began)
    return made


def traced_as(traced: jax.stages.Traced, closed: jcore.Jaxpr) -> jax.stages.Traced:
    """jit's own trace `traced` of a program, its program `closed` (its rewritten one, `rewritten_program`, of
    the same arguments and results): what it lowers, compiles and runs is `closed`, never traced again (row
    6977: a replay of the rewritten program was a whole second trace)."""
    return jax.stages.Traced(traced._meta_tys_flat, {**traced._params, "jaxpr": closed}, traced._in_tree,
                             traced.out_tree, traced._consts, traced._fun_sourceinfo)


def replaying(closed: jcore.Jaxpr, structure, numbers: Iterable[int],
              names: Iterable[str]) -> Callable:
    """A function of a program's arguments computing `closed` (its rewritten program, `rewritten_program`)
    over its dynamic ones (`_dynamic`, as jit reads them), its outputs in `structure`: what a jit of it
    traces is `closed`'s program."""
    numbers, names = tuple(numbers), frozenset(names)

    def run(*args, **kwargs):
        dynamic, named = _dynamic(args, kwargs, numbers, names)
        return jax.tree.unflatten(structure, eval_jaxpr(closed.jaxpr, closed.consts,
                                                        *jax.tree.leaves((dynamic, named))))
    return run


def _saturating(accurate: bool) -> bool:
    """Whether the pass saturates a program's math: the run's numerics admitting a set past saturation aids
    (`Rules.aid`: the accurate forms' commutativity), where saturation would leave its math as it is."""
    return not all(sets.aid for sets in rules.admitted(accurate, post_ad=fusion.LOWERED_AS_REWRITTEN.get()))


def _statics(args: tuple, numbers: Iterable[int]) -> set[int]:
    """The positions among `args` the static `numbers` name, one from the end where negative, as jit reads
    them."""
    return {number % len(args) for number in numbers if -len(args) <= number < len(args)}


def _dynamic(args: tuple, kwargs: Mapping, numbers: Iterable[int],
             names: Iterable[str]) -> tuple[list, dict]:
    """A call's dynamic arguments, positional and named, its static ones (`numbers`, `names`) dropped: the
    values jit traces over, in its order."""
    statics, names = _statics(args, numbers), frozenset(names)
    return ([arg for number, arg in enumerate(args) if number not in statics],
            {name: value for name, value in kwargs.items() if name not in names})


def rewrite(closed: jcore.Jaxpr, arguments: list, *, accurate: bool, saturation: engine.Saturation,
            kernels: bool = False) -> list:
    """The outputs of `closed` (a jaxpr and its constants) over `arguments` (flattened), its bodies rewritten
    in place first (`_within`), then its own math (`_windowed`), then, with `kernels`, its regions written as
    Dew's kernels (`fusion.fused_program`)."""
    # Even inside a final program rewrite, a hook traced here can still be differentiated by its kernel.
    token = fusion.LOWERED_AS_REWRITTEN.set(False)
    try:
        rewritten = _passed(closed, accurate, saturation, kernels)
        return eval_jaxpr(rewritten, rewritten.consts, *arguments)
    finally:
        fusion.LOWERED_AS_REWRITTEN.reset(token)


WINDOW = 3
"""How deep a window reaches below the head a rule reads (`rules.heads`): a sum of two reductions of
products under a broadcast, the deepest left side the rule sets hold."""

CLUSTER = 64
"""The most equations windows that share one join into, so no term is deeper than a few hundred frames of
egglog's recursion however a program chains its heads: windows past it are held apart, the values one reads
of another read from outside it."""


def _windowed(jaxpr: jcore.Jaxpr, accurate: bool, saturation: engine.Saturation,
              spliced: dict[int, list[jcore.JaxprEqn]] | None = None, *,
              _deriving_key: Hashable | None = None) -> jcore.Jaxpr:
    """`jaxpr` with the values its windows yield (`_window_clusters`) computed in their cheapest forms, where
    those are cheaper than the windows as traced: each cluster saturated in an e-graph of its own (one e-graph
    of every window's terms grew its extraction with the program, a gemma3n training step's without bound),
    each cheaper value's form traced and spliced in where its equation stood, the rest of the program kept as
    traced, so a body is never traced again. Two clusters whose union passes `CLUSTER` stay apart though they
    share an equation: a value both yield is made by the first's form (`_splices`' `taken`), each form
    writing the value it replaces under its own name, so readers of either read one value. Its splices are
    kept in `spliced`, by the id of the equation each replaces, where given (`_reclosed` reads them)."""
    windows = _window_clusters(jaxpr, post_ad=fusion.LOWERED_AS_REWRITTEN.get())
    if not windows:
        return jaxpr
    made_by = {var: equation for equation in jaxpr.eqns for var in equation.outvars}
    spliced = {} if spliced is None else spliced
    deriving = _deriving(accurate, saturation) if _deriving_key is None else _deriving_key
    # The facts the windows read (`_declared`: their inputs and their equations' values) and nothing else.
    held = fusion.proven_ranges(jaxpr, {var for window, _, origins in windows for var in (*window.invars, *origins)})
    for window, yielded, origins in windows:
        began = time.perf_counter()
        done, reused = _derived(window, accurate, saturation, deriving, _declared(window, held, origins))
        seconds = time.perf_counter() - began
        landed = _splices(window, yielded, done, made_by, spliced) if done.picked else {}
        spliced.update(landed)
        # Recorded once its splice lands: what the program took, not what the extraction picked.
        records.record_rewrite(dataclasses.replace(done.report, spliced=len(landed), seconds=seconds,
                                                         reused=reused))
    if not spliced:
        return jaxpr
    # Without the equations a spliced form left behind, which nothing reads.
    landed = [kept for equation in jaxpr.eqns for kept in spliced.get(id(equation), [equation])]
    return with_equations(jaxpr, live(landed, jaxpr.outvars))


WINDOWS_HELD = 4096
"""The windows' derivations a process keeps (`_derived`), its least recently read dropped past them: the
distinct windows of the steps it compiles (a UNet's planner traced far more windows than it held distinct,
each dear to derive again; row 3764)."""

_DERIVED: collections.OrderedDict[Hashable, Held[Rewrite]] = collections.OrderedDict()
"""Each window's rewrite by what derived it (`_derived`, held through `_cache.holding`), the least recently
read first."""


def structure_of(invars: Sequence[jcore.Var], eqns: Sequence[jcore.JaxprEqn],
                 outvars: Sequence) -> tuple:
    """Structural key over `(invars, eqns, outvars)` without allocating a synthetic `Jaxpr`."""
    position = {var: index for index, var in enumerate(invars)}

    def operand(atom) -> Hashable:
        if isinstance(atom, jcore.Literal):
            dtype, value = terms.held_bits(atom.val)
            return dtype, value.shape, value.tobytes(), terms.parameter_key(atom.aval)
        return position[atom]

    equations = []
    for equation in eqns:
        primitive, params = equation.primitive, equation.params
        signature: Hashable = terms.parameters_key(primitive, params)
        if (primitive is jax.lax.convert_element_type_p or (primitive is jax.lax.dot_general_p
                and params.get("precision") == jax.lax.DotAlgorithmPreset.F32_F32_F32)):
            # Empty operand meshes do not imply a site was traced outside an explicit scope.
            signature = (signature, terms.unplaced_equation(equation))
        equations.append((signature,
                          tuple(map(operand, equation.invars)),
                          tuple(terms.parameter_key(var.aval) for var in equation.outvars)))
        for var in equation.outvars:
            position[var] = len(position)
    return (tuple(terms.parameter_key(var.aval) for var in invars), tuple(equations),
            tuple(map(operand, outvars)))


def structure(window: jcore.Jaxpr) -> Hashable:
    """What a window's derivation (`_region`) reads of it: each input's type (its aval: shape, dtype, weak
    type and placement, the sharding and memory its forms' values take, as `terms.parameter_key` encodes an
    abstract value); each equation's primitive, its
    parameters as a region holds them (`terms.parameters_key`), its operands (an input's or an earlier
    output's position, or a literal's value and type), its outputs' types, and a full-fp32 dot's placement
    admission in its recorded equation context; and which values it yields.
    Two windows of one structure, their values named apart, derive one rewrite: every layer of a stack's,
    every compile's of one step."""
    return structure_of(window.invars, window.eqns, window.outvars)


def _deriving(accurate: bool, saturation: engine.Saturation) -> Hashable:
    """What a rewrite's derivation reads beside its program, which keeps every rewrite the pass holds
    (`_derived`, `_closed`): the numerics' forms, the saturation, the device it is priced for
    (`setting.target`, resolved: a named target, an assumed generation or the process's own), the matmul
    precision a product of none stated is priced at (`product_modes.product_mode`) and the rule sets the
    registry admits for those numerics (`rules.admitted_key`), and the options an exact extraction's
    solves run under (`Passes.oracle`: a window whose rules shared a node extracts exactly), so a target
    assumed, a precision set, a solver's option or a set registered later derives afresh."""
    return (accurate, saturation, cost.pricing_key(setting.target()),
            str(jax.config.jax_default_matmul_precision), ALGEBRA.value.oracle,
            rules.admitted_key(accurate, post_ad=fusion.LOWERED_AS_REWRITTEN.get()))


def _declared(
    window: jcore.Jaxpr,
    proven: tuple[dict[jcore.Var, terms.Magnitude | None], dict[jcore.Var, terms.Apart]] | None,
    eq_origins: Sequence[jcore.Var] = (),
) -> dict[int, terms.Proven]:
    """What the window's inputs and internal equations hold: input positions, then equation positions.
    The enclosing program's range proofs survive even when their origin is outside this window (e.g.
    a softmax's reduce_max -> sub -> exp -> reduce_sum)."""
    declared: dict[int, terms.Proven] = {}
    if proven is None:
        return declared
    held, apart = proven

    def entry_for(var: jcore.Var) -> terms.Proven:
        bound = held.get(var)
        magnitude = (None if bound is None or bound >= 1024
                     else 0.0 if bound == terms.NOTHING else math.ldexp(1.0, bound))
        return terms.Proven(magnitude, apart.get(var, terms.NOWHERE))

    for index, var in enumerate(window.invars):
        declared[index] = entry_for(var)
    base = len(window.invars)
    for eq_idx, orig_var in enumerate(eq_origins):
        entry = entry_for(orig_var)
        if entry.bound is not None or entry.apart.floor is not None or entry.apart.sign != 0:
            declared[base + eq_idx] = entry
    return declared


def _derived(window: jcore.Jaxpr, accurate: bool, saturation: engine.Saturation, deriving: Hashable,
             ranges: Mapping[int, terms.Proven]) -> tuple[Rewrite, bool]:
    """`window`'s rewrite (`_region`, its inputs' `ranges`) and whether an earlier window derived it: one
    derivation for each structure (`structure`), its inputs' ranges and what else it reads (`deriving`,
    `_deriving`), the process's latest `WINDOWS_HELD` kept. The planner's candidates and a resumed run's
    relowering trace one step's program again and again, each window of it as the last trace's."""
    key = (structure(window), tuple(sorted(ranges.items())), deriving)
    derived = []

    def deriving_once() -> Rewrite:
        derived.append(True)
        return _region(window, accurate=accurate, saturation=saturation, ranges=ranges)
    done = _cache.holding(_DERIVED, key, deriving_once, WINDOWS_HELD)
    return done, not derived


def _splices(window: jcore.Jaxpr, yielded: list[jcore.Var], done: Rewrite,
             made_by: Mapping[jcore.Var, jcore.JaxprEqn], taken: Mapping[int, list]) -> dict[int, list]:
    """The equations each value `window` yields (`yielded`, as the program names them, in program order) is
    made by in its cheapest form (`done`), by the id of the program's equation they stand in for (`made_by`):
    a value another window's form made already (`taken`) kept as that one made it. The forms are traced
    together, each term the roots share made once (`walks.forms_value`), and each equation spliced in at the
    first root that reads it, so a value two roots read is computed once, as extraction priced the roots
    together (spec alignment, 8995: each root traced apart emitted a shared product twice); a root of the
    form an earlier root makes is that root's value (`_placed`)."""
    # Each input as the window holds it (`forms.typed`): in a manual mesh's body the axes it varies over too,
    # so a form traced over them varies as the values it replaces do.
    leaves = [forms.typed(var, placed=False, weak=True) for var in window.invars
              if isinstance(var.aval, ShapedArray)]
    if len(leaves) != len(window.invars):
        return {}
    changed_forms: list[terms.Term] = []
    for out, root in zip(yielded, done.region.outputs, strict=True):
        made_at = id(made_by[out])
        if root is None or made_at in taken:
            continue
        form = done.picked.get(terms.key(root))
        if form is not None and terms.key(form) != terms.key(root):
            changed_forms.append(form)
    shared = ({terms.key(sub) for form in changed_forms for sub in terms.subterms(form)}
              if changed_forms else set())
    chosen = []
    seen_at: set[int] = set()
    for out, root in zip(yielded, done.region.outputs, strict=True):
        made_at = id(made_by[out])
        if root is None or made_at in taken or made_at in seen_at:
            continue
        form = done.picked.get(terms.key(root))
        if form is None:
            continue
        if terms.key(form) == terms.key(root) and terms.key(root) not in shared:
            continue
        seen_at.add(made_at)
        chosen.append((out, form, made_at))
    while chosen:
        traced = jax.make_jaxpr(lambda *values, forms=tuple(form for _, form, _ in chosen):
                                walks.forms_value(done.region, forms, values))(*leaves)
        kept = [(out, form, made_at, made) for (out, form, made_at), made, aval
                in zip(chosen, traced.jaxpr.outvars, traced.out_avals, strict=True)
                if isinstance(made, jcore.Var) and made not in traced.jaxpr.invars
                and aval.strip_weak_type() == out.aval.strip_weak_type()]
        if traced.consts or len(kept) != len(chosen):
            chosen = [(out, form, made_at) for out, form, made_at, _ in kept] if not traced.consts else []
            continue
        return _placed(window, traced.jaxpr, kept)
    return {}


def _placed(window: jcore.Jaxpr, traced: jcore.Jaxpr, kept: list) -> dict[int, list]:
    """`traced`'s equations (the window's forms made together, `_splices`) each placed at the first of
    `kept`'s roots (in program order) that reads it, renamed to the program's values: its inputs the
    window's, each root's value the one it replaces; a root whose value an earlier root's form made already
    (two roots of one form) that value, held as it is (a conversion to its own type, which compiles to
    nothing)."""
    producer = {var: place for place, equation in enumerate(traced.eqns) for var in equation.outvars}
    named: dict[jcore.Var, jcore.Var] = {}
    aliases: dict[int, list[jcore.JaxprEqn]] = {}
    for out, _, made_at, made in kept:
        if made in named:
            aliases[made_at] = [jcore.new_jaxpr_eqn(
                [named[made]], [out], jax.lax.convert_element_type_p,
                {"new_dtype": out.aval.dtype, "weak_type": out.aval.weak_type, "sharding": None},
                jcore.no_effects)]
        else:
            named[made] = out
    kept = [each for each in kept if each[2] not in aliases]
    first: dict[int, int] = {}
    for spot, (_, _, _, made) in enumerate(kept):
        frontier = [producer[made]] if made in producer else []
        while frontier:
            place = frontier.pop()
            if place in first:
                continue
            first[place] = spot
            frontier += [producer[atom] for atom in traced.eqns[place].invars
                         if not isinstance(atom, jcore.Literal) and atom in producer]
    renamed: dict[jcore.Var, jcore.Var] = {**dict(zip(traced.invars, window.invars, strict=True)), **named}

    def renaming(atom: jcore.Var | jcore.Literal) -> jcore.Var | jcore.Literal:
        return atom if isinstance(atom, jcore.Literal) else renamed.get(atom, atom)

    spliced: dict[int, list[jcore.JaxprEqn]] = {made_at: [] for _, _, made_at, _ in kept}
    for place, equation in enumerate(traced.eqns):
        if place in first:
            spliced[kept[first[place]][2]].append(
                equation.replace(invars=[renaming(atom) for atom in equation.invars],
                                 outvars=[renamed.get(var, var) for var in equation.outvars]))
    return {**spliced, **aliases}


def _window_clusters(jaxpr: jcore.Jaxpr, *, post_ad: bool
                     ) -> list[tuple[jcore.Jaxpr, list[jcore.Var], list[jcore.Var]]]:
    """`jaxpr`'s windows, each cluster a jaxpr of its own: each head a rule may lower the price at
    (`rules.heads`) with the equations of the language that make its operands, `WINDOW` deep, windows that
    share an equation joined up to `CLUSTER` equations; its inputs each value it reads from outside it, its
    outputs each value it makes that the program reads outside it (the values the rewrite may compute anew),
    in program order; those values as `jaxpr` names them; and each internal equation's original output var."""
    active = rules.head_primitives(post_ad=post_ad)
    candidates = [(equation, name) for equation in jaxpr.eqns
                  if (name := terms.spoken_as(equation)) is not None
                  and (name in active or equation.primitive is jax.lax.convert_element_type_p)]
    if not candidates:
        return []
    made = {var: equation for equation in jaxpr.eqns for var in equation.outvars}
    divisions = [eqn for eqn, name in candidates if name == "div"] if "div" in active else ()
    rsqrts, reciprocals, fma_readers = _reuse_siblings(jaxpr, divisions)

    def maker(atom) -> jcore.JaxprEqn | None:
        equation = None if isinstance(atom, jcore.Literal) else made.get(atom)
        return equation if equation is not None and terms.spoken_as(equation) is not None else None

    def made_as(atom) -> str | None:
        """The symbol of the language's equation that makes `atom`, None for a value from outside it."""
        operand = maker(atom)
        return None if operand is None else terms.spoken_as(operand)

    def starts(equation, name):
        if equation.primitive is not jax.lax.convert_element_type_p:
            held = (equation.primitive is jax.lax.div_p and bool(reciprocals)
                    and any(var in reciprocals for var, _ in _laid_sources(equation.invars[1], maker)))
            return rules.heads(name, [made_as(atom) for atom in equation.invars], post_ad=post_ad,
                               held_reciprocal=held)
        wide = maker(equation.invars[0])
        return (wide is not None and terms.cast_roundtrip_source(equation, wide) is not None
                and terms.unplaced_equation(wide) and terms.unplaced_equation(equation))

    heads = [equation for equation, name in candidates if starts(equation, name)]
    if not heads:
        return []
    order = {id(equation): index for index, equation in enumerate(jaxpr.eqns)}
    live_clusters: list[dict[int, jcore.JaxprEqn] | None] = []
    owners: dict[int, set[int]] = {}
    capped: set[int] = set()
    for head in heads:
        window, frontier = {id(head): head}, [(head, WINDOW)]
        while frontier:
            equation, levels = frontier.pop()
            # A round trip needs both casts and its narrow producer's local witnesses. Do not grow
            # unrelated windows; the extra look-through applies only along the written pair.
            if (equation.primitive is jax.lax.convert_element_type_p and len(window) < CLUSTER
                    and (wide := maker(equation.invars[0])) is not None
                    and (source := terms.cast_roundtrip_source(equation, wide)) is not None):
                window.setdefault(id(wide), wide)
                if (len(window) < CLUSTER and (origin := maker(source)) is not None
                        and id(origin) not in window):
                    window[id(origin)] = origin
                    frontier.append((origin, WINDOW))
            if levels > 1:
                for atom in equation.invars:
                    operand = maker(atom)
                    if operand is not None and id(operand) not in window and len(window) < CLUSTER:
                        window[id(operand)] = operand
                        frontier.append((operand, levels - 1))
        if head.primitive is jax.lax.div_p:
            _pull_reuse_siblings(head, maker, rsqrts, reciprocals, fma_readers, window)
        _merge_cluster(live_clusters, owners, capped, window)
    clusters = [cluster for cluster in live_clusters if cluster is not None]
    read: dict[jcore.Var, set[int]] = {}
    for equation in jaxpr.eqns:
        for atom in equation.invars:
            if not isinstance(atom, jcore.Literal):
                read.setdefault(atom, set()).add(id(equation))
    returned = {atom for atom in jaxpr.outvars if not isinstance(atom, jcore.Literal)}
    windows = []
    for cluster in clusters:
        outside: dict[jcore.Var, None] = {}
        equations: list[jcore.JaxprEqn] = []
        outputs: list[jcore.Var] = []
        yielded: list[jcore.Var] = []
        fresh: dict[jcore.Var, jcore.Var] = {}
        members = sorted(cluster.values(), key=lambda member: order[id(member)])
        for equation in members:
            for atom in equation.invars:
                if not isinstance(atom, jcore.Literal) and atom not in fresh:
                    outside[atom] = None
            invars = [atom if isinstance(atom, jcore.Literal) else fresh.get(atom, atom)
                      for atom in equation.invars]
            fresh.update({var: jcore.Var(var.aval) for var in equation.outvars})
            outvars = [fresh[var] for var in equation.outvars]
            equations.append(equation.replace(invars=invars, outvars=outvars))
        for equation in members:
            out = equation.outvars[0]
            readers = read.get(out, ())
            if out in returned or len(readers) > len(cluster) or any(r not in cluster for r in readers):
                outputs.append(fresh[out])
                yielded.append(out)
        win_debug = (jaxpr.debug_info._replace(arg_names=None, result_paths=None)
                     if jaxpr.debug_info is not None
                     else jcore.DebugInfo("algebra_window", "window", None, None))
        origins = [member.outvars[0] for member in members]
        windows.append((jcore.Jaxpr([], list(outside), outputs, equations, debug_info=win_debug),
                        yielded, origins))
    return windows


def _merge_cluster(live_clusters: list[dict[int, jcore.JaxprEqn] | None],
                   owners: dict[int, set[int]], capped: set[int],
                   window: dict[int, jcore.JaxprEqn]) -> None:
    """Join `window` into any live clusters sharing an equation where the union stays within `CLUSTER`,
    keeping live owner links directly and marking keys whose combined owners already exceed `CLUSTER` in
    `capped` so high-fanout shared producers stay O(1) per head."""
    if not any(key in capped for key in window):
        shared_ids: set[int] = set()
        union_keys = set(window)
        overflow = False
        for key in window:
            for cid in owners.get(key, ()):
                if cid in shared_ids:
                    continue
                shared = live_clusters[cid]
                if shared is None:
                    continue
                shared_ids.add(cid)
                union_keys.update(shared)
                if len(union_keys) > CLUSTER:
                    overflow = True
                    break
            if overflow:
                break
        if shared_ids and not overflow:
            merged: dict[int, jcore.JaxprEqn] = {}
            for cid in sorted(shared_ids):
                shared = live_clusters[cid]
                if shared is not None:
                    merged.update(shared)
                    live_clusters[cid] = None
                    for key in shared:
                        if (owned := owners.get(key)) is not None:
                            owned.discard(cid)
            merged.update(window)
            window = merged
    new_id = len(live_clusters)
    live_clusters.append(window)
    for key in window:
        if key in capped:
            continue
        owned = owners.setdefault(key, set())
        owned.add(new_id)
        if len(owned) > 1:
            key_union: set[int] = set()
            for cid in owned:
                if (member := live_clusters[cid]) is not None:
                    key_union.update(member)
                    if len(key_union) > CLUSTER:
                        capped.add(key)
                        owners.pop(key, None)
                        break


def _is_unit_literal(atom) -> bool:
    """Whether `atom` is a scalar floating literal equal to 1."""
    if not isinstance(atom, jcore.Literal):
        return False
    value = np.asarray(atom.val)
    return value.ndim == 0 and jnp.issubdtype(value.dtype, jnp.inexact) and bool(value == 1)


def _reuse_siblings(
    jaxpr: jcore.Jaxpr, heads: Sequence[jcore.JaxprEqn],
) -> tuple[dict[jcore.Var, list[jcore.JaxprEqn]], dict[jcore.Var, list[jcore.JaxprEqn]],
           dict[jcore.Var, list[jcore.JaxprEqn]]]:
    """Index sibling reciprocal roots, both spellings of reciprocal, and immediate FMA-eligible
    add/sub consumers in jaxpr when any window head is a division."""
    rsqrts: dict[jcore.Var, list[jcore.JaxprEqn]] = {}
    reciprocals: dict[jcore.Var, list[jcore.JaxprEqn]] = {}
    fma_readers: dict[jcore.Var, list[jcore.JaxprEqn]] = {}
    div_outs = {head.outvars[0] for head in heads if head.primitive is jax.lax.div_p}
    if div_outs:
        for equation in jaxpr.eqns:
            if equation.primitive is jax.lax.rsqrt_p and isinstance(equation.invars[0], jcore.Var):
                rsqrts.setdefault(equation.invars[0], []).append(equation)
            elif (equation.primitive is jax.lax.div_p and isinstance(equation.invars[1], jcore.Var)
                  and _is_unit_literal(equation.invars[0])):
                reciprocals.setdefault(equation.invars[1], []).append(equation)
            elif (equation.primitive is jax.lax.integer_pow_p and equation.params["y"] == -1
                  and isinstance(equation.invars[0], jcore.Var)):
                reciprocals.setdefault(equation.invars[0], []).append(equation)
            elif equation.primitive is jax.lax.add_p:
                for atom in equation.invars:
                    if isinstance(atom, jcore.Var) and atom in div_outs:
                        fma_readers.setdefault(atom, []).append(equation)
            elif (equation.primitive is jax.lax.sub_p and isinstance(equation.invars[0], jcore.Var)
                  and equation.invars[0] in div_outs):
                fma_readers.setdefault(equation.invars[0], []).append(equation)
    return rsqrts, reciprocals, fma_readers


def _laid_sources(atom, maker: Callable) -> Iterator[tuple[jcore.Var, tuple[jcore.JaxprEqn, ...]]]:
    """The value and its sources through broadcasts, with the equations connecting each source to it."""
    chain = ()
    while isinstance(atom, jcore.Var):
        yield atom, chain
        made = maker(atom)
        if made is None or made.primitive is not jax.lax.broadcast_in_dim_p:
            break
        atom, chain = made.invars[0], (*chain, made)


def _pull_reuse_siblings(head: jcore.JaxprEqn, maker: Callable,
                         rsqrts: Mapping[jcore.Var, Sequence[jcore.JaxprEqn]],
                         reciprocals: Mapping[jcore.Var, Sequence[jcore.JaxprEqn]],
                         fma_readers: Mapping[jcore.Var, Sequence[jcore.JaxprEqn]],
                         window: dict[int, jcore.JaxprEqn]) -> None:
    """Pull sibling `rsqrt(v)` and `1 / y` equations sharing a division head's radicand or divisor (directly
    or through chained `broadcast_in_dim`s), connecting chain equations beyond `WINDOW`, and any immediate
    FMA-eligible `add`/`sub` consumer of a matched division head into `window` up to `CLUSTER`."""
    div_chain = list(_laid_sources(head.invars[1], maker))
    if not div_chain:
        return
    divisor, chain = div_chain[-1]
    root = maker(divisor)

    def _add(eqs: Iterable[jcore.JaxprEqn]) -> None:
        for eq_item in eqs:
            if id(eq_item) not in window and len(window) < CLUSTER:
                window[id(eq_item)] = eq_item

    matched = False
    if root is not None and root.primitive is jax.lax.sqrt_p:
        for rad, needed in _laid_sources(root.invars[0], maker):
            if siblings := rsqrts.get(rad):
                matched = True
                _add((*chain, root, *needed, *siblings))
    for div_var, needed in div_chain:
        siblings = reciprocals.get(div_var, ())
        if siblings:
            matched = True
            _add((*needed, *siblings))
    if matched:
        _add(fma_readers.get(head.outvars[0], ()))


def _region(closed: jcore.Jaxpr, *, accurate: bool, saturation: engine.Saturation,
            ranges: terms.Ranges = None) -> Rewrite:
    """`closed`'s roots' forms, its bodies already rewritten, chosen together from its terms saturated under
    the admitted rule sets where they are cheaper than the region as traced (`cost.cheaper`), and the report
    of the rewrite. A region no admitted set may change (`rules.firing`: one no reordering may touch, where
    no exact set past the saturation aids is admitted) builds no e-graph. The saturated
    graph's forms are extracted first; only where one differs from its root is the region as traced
    extracted too, from the graph as it stood (egglog's `push`, `pop`): a region whose forms are its roots'
    (commutativity's alone) takes one extraction."""
    began = time.perf_counter()
    admitted = rules.admitted(accurate, post_ad=fusion.LOWERED_AS_REWRITTEN.get())
    # A window's structure decides first, its egglog terms built only where a rule may fire.
    skeleton = terms.region(closed, ranges, forms=terms.Skeleton)
    firing = rules.firing(admitted, skeleton)
    if not firing:
        fired = dict.fromkeys((sets.name for sets in admitted), 0)
        report = engine.AlgebraReport(skeleton.equations, tuple(fired), fired, saturation.limits(skeleton),
                                      iterations=0, nodes=0, limited=False, before=None, after=None,
                                      seconds=time.perf_counter() - began)
        return Rewrite(skeleton, {}, report)
    region = terms.region(closed, ranges)
    priced = cost.model(region, cost.fused(setting.target()))
    # Every admitted set declared, the ones that may fire run: one prepared graph a numerics' windows.
    with engine.fresh_graph(rules.FACTS, *(sets.ruleset for sets in admitted)) as graph:
        bundle, roots = engine.graphed(region, graph)
        graph.push()
        saturated = engine.saturate(graph, region, firing, saturation, facts_settled=True)
        nodes = engine.node_count(graph)
        # Cross-root sharing (`reuse`: `a / sqrt(v)` sharing a sibling `rsqrt(v)`) ties greedy per-class
        # extraction (`sqrt` and `rsqrt` price alike per class); exact DAG extraction sees the shared node.
        forms, after = engine.extracted(graph, bundle, priced, exact=saturated.fired.get("reuse", 0) > 0)
        changed = any(terms.key(form) != terms.key(root) for root, form in zip(roots, forms, strict=True))
        graph.pop()
        before = after
        if changed:
            _, before = extract.cheapest(graph, bundle, priced)
    picked = ({terms.key(root): form for root, form in zip(roots, forms, strict=True)}
              if changed and cost.cheaper(after, before) else {})
    # Every admitted set is reported, one that could not fire here (`rules.firing`) at no match.
    fired = {**dict.fromkeys((sets.name for sets in admitted), 0), **saturated.fired}
    report = engine.AlgebraReport(region.equations, tuple(fired), fired, saturated.limits,
                                  saturated.iterations, nodes, saturated.limited, before.value, after.value,
                                  time.perf_counter() - began)
    return Rewrite(region, picked, report)


def _mapped(equation: jcore.JaxprEqn) -> bool:
    """Whether `equation` is a manual mesh's (`jax.shard_map`'s): its body, each device's program, is a region
    of its own the pass rewrites in the map's context (`_manual`), as a layer mapped per shard (a projection's
    product, `dew.nn.sharding.on_shards`) runs its epilogue's math and products within it (row 6578)."""
    from jax._src import shard_map

    return equation.primitive is shard_map.shard_map_p


@contextlib.contextmanager
def _manual(params: Mapping) -> Iterator[None]:
    """The context a manual mesh's body is traced in (`jax.shard_map`'s staging, jax/_src/shard_map.py): its
    newly manual axes bound, its abstract mesh with them manual, and its variance checked as the map checks
    it. A body rewritten in it (`_within`) traces its new values, a written region's call among them, as the
    map traced the body's own."""
    from jax._src import shard_map

    mesh, manual = params["mesh"], params["newly_manual_axes"]
    with (shard_map._extend_axis_env(mesh, manual),
          jax.sharding.use_abstract_mesh(shard_map._as_manual_mesh(mesh, manual)),
          jax_config._check_vma(params["check_vma"])):
        yield


def _holds_regions(equation: jcore.JaxprEqn) -> bool:
    """Whether the pass rewrites `equation`'s bodies in place, each a region of its own (§1.2): a call's
    program (`dew.nn.programs.is_inlined_call`, `called`'s: a nested program, a checkpoint, a custom
    derivative's or batching rule's primal call, its rules kept) and control flow's
    (`dew.nn.programs.control_flow`: a scan's, a loop's predicate and body, a conditional's branches; nothing
    moves across a body's boundary or a loop's carry). A marked span is read by its kind (`WITHIN`); a manual
    mesh's body in its own context (`_mapped`); any other holder of a program (a native kernel's) is an opaque
    leaf."""
    primitive = equation.primitive
    return (is_inlined_call(primitive) and primitive is not marked_call_p) or control_flow(primitive)


def _entry(equation: jcore.JaxprEqn) -> str | None:
    """How the pass enters `equation`'s bodies (`_within`): each a region of its own ("region": a call's,
    control flow's, a marked span's of `WITHIN`, an Algebra span's it does not open; "mapped": a manual
    mesh's, in the map's context), or only its body's own bodies ("opened": an Algebra span opened into the
    region around it, `_opening`); None for an opaque leaf (a protected span's, a native kernel's, any
    other's)."""
    if _mapped(equation):
        return "mapped"
    if _holds_regions(equation) or _marked(equation, WITHIN) or (
            _marked(equation, (Algebra,)) and _opening(equation) is None):
        return "region"
    return "opened" if _opening(equation) is not None else None


def _entered(equation: jcore.JaxprEqn,
             region: Callable[[jcore.Jaxpr, int, bool, jcore.JaxprEqn | None], jcore.Jaxpr],
             opened: Callable[[jcore.Jaxpr, int], jcore.Jaxpr]) -> dict:
    """`equation`'s parameters with each body the pass enters (`_entry`) rebuilt, in the context it enters
    them in (`_entering`), one slot at a time in the order `with_bodies` reads them, each by its slot's
    number among them (one body two slots hold, two numbers): one the pass rewrites as a region of its own by
    `region(body, number, cleaned, mapping)` (`cleaned`: its caller's dead-code elimination entered it,
    `_read`; `mapping`: `equation` where it is a manual mesh's map, its body's scope its own, else None),
    where the pass rewrites it at all (`_rewritable`, else kept as it is); an opened Algebra span's by
    `opened(body, number)`, its math left to the region it opens into (`_opened`). The parameters themselves
    for an opaque leaf. The one dispatch the pass's rewrite (`_within`) and a search's walk of its bodies
    (`fused_bodies`) enter bodies by."""
    entry = _entry(equation)
    if entry is None:
        return equation.params
    cleaned = equation.primitive in partial_eval.dce_rules
    slots = itertools.count()

    def entered(body: jcore.Jaxpr) -> jcore.Jaxpr:
        number = next(slots)
        if entry == "opened":
            return opened(body, number)
        mapping = equation if entry == "mapped" else None
        return region(body, number, cleaned, mapping) if _rewritable(body) else body

    with _entering(equation, entry):
        return with_bodies(equation.params, entered)


def fused_bodies[Weighed](jaxpr: jcore.Jaxpr,
                          weigh: Callable[[tuple[tuple[str, int, int], ...], jcore.Jaxpr], Weighed], *,
                          platform: str | None = None) -> list[Weighed]:
    """`weigh` of each body the pass with kernels weighs product regions in (`fusion.fused_program`,
    `_rewritten`), each called in the context the pass weighs it in (a manual mesh's body and those within it
    in the map's): `jaxpr` where it holds equations (`_passed`), and each body within it the pass rewrites as
    a region of its own, entered as the pass enters it (`_entered`), each by its path from `jaxpr` (each step
    its equation's primitive's name, its place and the body's number among its equation's bodies) and as the
    pass reads it (`_read`: its unread work dropped, which the places a path names are of). An Algebra span
    opened into its caller weighs no body of its own, its bodies' own walked; nor does an opaque leaf, nor a
    body the pass keeps as it is. Windows are not derived: an Algebra span a window's form lands across stays
    open in its caller, its products weighed there, which this walk does not see. With `platform` (a
    lowering's, `programs.lowering_platform`), a platform choice's branches but the one a program lowered for
    it runs (`programs.platform_branch`) are passed by: the pass weighs every branch, a launch runs one."""
    weighed: list[Weighed] = []

    def walk(body: jcore.Jaxpr, path: tuple, *, cleaned: bool, own: bool) -> None:
        read = body if cleaned or not own else _read(body)
        if own:
            weighed.append(weigh(path, read))
        for place, equation in enumerate(read.eqns):
            if _entry(equation) is not None:
                enter(equation, path, place)

    def enter(equation: jcore.JaxprEqn, path: tuple, place: int) -> None:
        # A platform choice's branch a lowering for `platform` runs, by its slot (its branches' own), the
        # others passed by.
        platforms = (equation.params.get("branches_platforms") if equation.primitive is jax.lax.cond_p
                     else None)
        runs = None if platform is None or platforms is None else platform_branch(platforms, platform)

        def region(inner: jcore.Jaxpr, number: int, cleaned: bool, _mapping: jcore.JaxprEqn | None
                   ) -> jcore.Jaxpr:
            if runs is None or number == runs:
                walk(inner, (*path, (equation.primitive.name, place, number)), cleaned=cleaned, own=True)
            return inner

        def opened(inner: jcore.Jaxpr, number: int) -> jcore.Jaxpr:
            walk(inner, (*path, (equation.primitive.name, place, number)), cleaned=True, own=False)
            return inner

        _entered(equation, region, opened)

    if jaxpr.eqns:
        walk(jaxpr, (), cleaned=False, own=True)
    return weighed


@contextlib.contextmanager
def _entering(equation: jcore.JaxprEqn, entry: str) -> Iterator[None]:
    """The context the pass enters `equation`'s bodies in (`_entered`, its `entry`): a manual mesh's within
    the context the equation was recorded in (its abstract mesh among it: a map staged on a mesh of its own
    beside the caller's, JAX's replay of an equation, `JaxprEqn.ctx`) and the map's own (`_manual`); any
    other's in the caller's."""
    if entry != "mapped":
        yield
        return
    with equation.ctx.manager, _manual(equation.params):
        yield


def _within(jaxpr: jcore.Jaxpr, accurate: bool, saturation: engine.Saturation, kernels: bool, *,
            _scope: _Scope | None = None) -> jcore.Jaxpr:
    """`jaxpr`, its constants kept, with each body (`_holds_regions`) of its equations rewritten, the equation
    itself kept: `jaxpr` itself, and each equation itself, where no body changes. A program's identity is what
    JAX shares its lowering by: every call site of one jitted function holds one body, lowered once (one
    function of the module, its kernels compiled once), so a pass that rebuilt an unchanged body at each call
    site lowered and compiled every layer's apart (a Qwen3.5-4B training step's compile 52 to 487 seconds on
    an H100, nothing rewritten)."""
    changed = False
    equations = []
    # A region's body rewritten in place (a manual mesh's in its own scope, `_entered`), an opened Algebra
    # span's own bodies rewritten, its math left to the region it opens into (`_opened`).
    def region(body: jcore.Jaxpr, _number: int, cleaned: bool, mapping: jcore.JaxprEqn | None) -> jcore.Jaxpr:
        scope = _scope if mapping is None else _mapped_scope(_scope, mapping, accurate, saturation, kernels)
        return _closed(body, accurate, saturation, kernels, _cleaned=cleaned, _scope=scope)

    def opened(body: jcore.Jaxpr, _number: int) -> jcore.Jaxpr:
        return _within(body, accurate, saturation, kernels, _scope=_scope)

    for equation in jaxpr.eqns:
        params = _entered(equation, region, opened)
        if any(params[name] is not value for name, value in equation.params.items()):
            equation = with_bodies_of(equation, params)
            changed = True
        equations.append(equation)
    return with_equations(jaxpr, equations) if changed else jaxpr


WITHIN = (Surrogate, KernelGlue, Activation)
"""The marked spans' kinds (`dew.nn.derivatives.marked`) whose body the pass rewrites within its call, as it
rewrites a body (`_holds_regions`): a surrogate's bodies, a kernel derivative's glue, and an activation's
gated or ungated product (the fusion seam its epilogue reads) (docs/design/algebra.md §1.2).
A protected span is an opaque leaf, its body untouched; an Algebra span opens into the region around it
(`_opened`)."""


def _marked(equation: jcore.JaxprEqn, kinds: tuple[type, ...]) -> bool:
    """Whether `equation` is a marked span of one of `kinds`."""
    return equation.primitive is marked_call_p and isinstance(equation.params["kind"], kinds)


def _reclosed(jaxpr: jcore.Jaxpr, spans: Sequence[_Span], spliced: Mapping[int, list]) -> jcore.Jaxpr:
    """`jaxpr`, the windowed program (`_windowed`, `spliced` its splices by the id of the equation each
    replaced), with each opened span (`spans`) no splice crosses called again as it was: none of its body's
    equations replaced, none of their values read by a spliced form but its outputs, its outputs each a value
    its body made and no two of them one value (one value twice would bind one name twice), so an Algebra
    marker stands wherever no rewrite lands across its boundary (spec alignment, 8998: one splice anywhere
    kept every span of the program opened). The program is indexed once and written once."""
    read = {atom for made in spliced.values() for equation in made for atom in equation.invars
            if not isinstance(atom, jcore.Literal)}
    position = {id(equation): place for place, equation in enumerate(jaxpr.eqns)}
    calls: dict[int, jcore.JaxprEqn] = {}
    removed: set[int] = set()
    for span in spans:
        # A splice of any of its equations keeps it open: a replaced equation is in the program no more.
        if span.inlined & spliced.keys():
            continue
        inlined = {made for made in span.inlined if made in position}
        if not inlined or inlined & removed:
            continue
        inside = {var for made in inlined for var in jaxpr.eqns[position[made]].outvars}
        returned = span.returned
        if ((read & inside) - set(returned) or len(set(map(id, returned))) != len(returned)
                or not all(isinstance(atom, jcore.Var) and atom in inside for atom in returned)):
            continue
        calls[min(position[made] for made in inlined)] = span.call.replace(outvars=list(returned))
        removed |= inlined
    if not calls:
        return jaxpr
    equations = []
    for place, equation in enumerate(jaxpr.eqns):
        if place in calls:
            equations.append(calls[place])
        if id(equation) not in removed:
            equations.append(equation)
    return with_equations(jaxpr, equations)


def _opening(equation: jcore.JaxprEqn) -> jcore.Jaxpr | None:
    """The body of an Algebra span the pass opens into the region around it (`_opened`), the program its
    call runs on its operands one for one (`called`), None for any other equation: a span of no effects
    over arrays alone, whose renamed variables no effect names (a reference's would). Any other Algebra
    span is rewritten within its call."""
    opens = (_marked(equation, (Algebra,)) and not equation.effects
             and all(isinstance(var.aval, ShapedArray) for var in (*equation.invars, *equation.outvars)))
    body = called(equation) if opens else None
    # A span whose body holds constants (an array it closes over) opens not: inlined, they would be the
    # enclosing program's, which a manual mesh's body and a checkpoint's bind none of (JAX stages both without
    # constants, and their replay and lowering pass none), and a form reading them is no splice's
    # (`_splices`); it is rewritten within its call, as any other marked span (row 6578).
    return body if body is not None and not body.consts else None


def _rewritten(closed: jcore.Jaxpr, accurate: bool, saturation: engine.Saturation, kernels: bool,
               *, _cleaned: bool = False, _scope: _Scope | None = None) -> jcore.Jaxpr:
    """`closed`'s bodies rewritten in place (`_within`), then its own math (`_windowed`) with each Algebra
    span's body opened into it (`_opened`), so a window reaches across the span's boundary, where the run's
    numerics admit a rewrite of it (`_saturating`), then, with `kernels`, its products fused with their
    consumers where the GEMM template takes them and its attention and norms written as Dew's where a kernel
    of Dew's takes them (`fusion.fused_program`), whatever the numerics admit: accurate forms limit
    reassociation alone (row 4730). The program with its spans kept as traced where no window's form lands
    (`closed` itself where nothing changed). The pass reads the program without its unread work (`_read`),
    so nothing it discards is derived, written as a kernel, certified or built; nested bodies visited after
    an enclosing `_read` (`_cleaned`) skip redundant recursive DCE passes."""
    read = closed if _cleaned else _read(closed)
    base = None if _scope is None else _scope.fusion_base
    # A launch of XLA's arithmetic a product's region takes opened first (`fusion.opened_launches`): its
    # bodies, rewritten within, would hold its statement no more.
    made = _within(fusion.opened_launches(read, _base=base) if kernels else read, accurate, saturation,
                   kernels, _scope=_scope)
    if _saturating(accurate):
        spans: list[_Span] = []
        opened = _opened(made, spans)
        spliced: dict[int, list[jcore.JaxprEqn]] = {}
        windowed = _windowed(opened, accurate, saturation, spliced,
                             _deriving_key=None if _scope is None else _scope.deriving)
        made = made if windowed is opened else _reclosed(windowed, spans, spliced)
    made = fusion.fused_program(made, _base=base) if kernels else made
    return closed if made is read else made


def _read(jaxpr: jcore.Jaxpr) -> jcore.Jaxpr:
    """`jaxpr`'s equations without the work none of its outputs reads, its binders as its callers bind them:
    JAX's dead-code elimination (`partial_eval.dce_jaxpr`), whose rules enter every region, a call, a marked
    span (`create_call_primitive`'s), a checkpoint, a custom derivative, a loop, and keep of it what is read
    and every effect. A start's model forward is such work: flax makes the parameters inside it, so a block's
    region both makes what the start keeps and computes what it never reads, which a walk of the program's
    own equations alone keeps whole (row 6783: lm-moe's start certified and built two grouped launches of
    its forward, 7.9 s of its compile, which XLA then dropped)."""
    kept, _ = partial_eval.dce_jaxpr(jaxpr, used_outputs=True, instantiate=True)
    # JAX reboxes even an unchanged body. Preserve its admitted key and equation provenance in that case.
    before, after = jaxpr.eqns, kept.eqns
    if len(before) == len(after) and all(old is new for old, new in zip(before, after, strict=True)):
        return jaxpr
    return jaxpr.replace(eqns=after)


class _Span(NamedTuple):
    """An Algebra span `_opened` opened: its call as the program reads it, the ids of the equations its body
    was inlined as, and the values its outputs became."""

    call: jcore.JaxprEqn
    inlined: frozenset[int]
    returned: list


def _opened(jaxpr: jcore.Jaxpr, spans: list[_Span] | None = None) -> jcore.Jaxpr:
    """`jaxpr` with each Algebra span's call it opens (`_opening`, one of no constants) replaced by its body's
    equations, nested spans opened too, over the call's operands, and each reader of the call's results
    reading what its body computes them as; `jaxpr` itself where it holds none. Each span it opens recorded
    in `spans` (`_Span`), where given, so one no rewrite crosses is closed again (`_reclosed`)."""
    if all(_opening(equation) is None for equation in jaxpr.eqns):
        return jaxpr
    computed: dict[jcore.Var, jcore.Var | jcore.Literal] = {}
    equations: list[jcore.JaxprEqn] = []

    def outer(atom: jcore.Var | jcore.Literal) -> jcore.Var | jcore.Literal:
        return atom if isinstance(atom, jcore.Literal) else computed.get(atom, atom)

    for equation in jaxpr.eqns:
        equation = equation.replace(invars=[outer(atom) for atom in equation.invars])
        opening = _opening(equation)
        if opening is None:
            equations.append(equation)
            continue
        made, returned = inlined(_opened(opening), equation.invars)
        equations += made
        computed.update(zip(equation.outvars, returned, strict=True))
        if spans is not None:
            spans.append(_Span(equation, frozenset(map(id, made)), list(returned)))
    return with_equations(jaxpr, equations, outvars=[outer(atom) for atom in jaxpr.outvars])


@dataclasses.dataclass(frozen=True)
class _Body:
    """A body's rewrite as `_closed` holds it: its program (None where nothing changed), what its rewrite
    reported (`fusion.Recorded`), replayed where it is written again, and its regions' rewrites."""

    made: jcore.Jaxpr | None
    record: fusion.Recorded | None
    rewrites: tuple
    provenance: str | None = None


_AS_WRITTEN = _Body(None, None, ())

_REWRITTEN: weakref.WeakKeyDictionary[jcore.Jaxpr, collections.OrderedDict[Hashable, Held[_Body]]] = (
    weakref.WeakKeyDictionary())
"""Each body's rewrites (`_closed`) by what a rewrite read (the numerics' forms, the saturation, the
switch's target), held while the body lives: every call site of one body, and every retrace that holds it
(JAX's tracing cache gives a function's one body), takes one rewritten object, which JAX lowers once. A body
nothing changes holds None, not itself, which would keep it alive."""

STRUCTURAL_HELD = 1024
"""Bounded LRU of const-free body rewrites keyed by structural `terms.jaxpr_digest` (`_STRUCTURAL_CLOSED`),
so identical bodies freshly traced across layers or search candidates reuse rewrites without re-walking. A
body the pass leaves as written, its rewrite reporting nothing and reading no fact, is kept in the derivation
store too (`stored.keep_as_written`, by `_as_written_name`), so a process starting cold walks it no more: most
of a start's closings leave their body as it is."""

_STRUCTURAL_CLOSED: collections.OrderedDict[Hashable, Held[_Body]] = collections.OrderedDict()


def _rewritable(closed: jcore.Jaxpr) -> bool:
    """Whether the pass rewrites a region's body `closed` (`_entered`, `_closed`): not a body whose constants
    another holds (an open jaxpr) or that reads a value of no shape, which it keeps as it is."""
    return (len(closed.consts) == len(closed.constvars)
            and all(isinstance(aval, ShapedArray) for aval in closed.in_avals))


def _closed(closed: jcore.Jaxpr, accurate: bool, saturation: engine.Saturation, kernels: bool,
            *, _cleaned: bool = False, _scope: _Scope | None = None) -> jcore.Jaxpr:
    """A body's program rewritten, over the same inputs, weak types included, and the same outputs, the same
    object for every call site and retrace of one body (`_REWRITTEN`), the body itself where nothing
    changes: one the pass rewrites (`_rewritable`, which `_entered` reads before it calls here)."""
    scope = _scope_for(accurate, saturation, kernels) if _scope is None else _scope
    rewrites = _REWRITTEN.setdefault(closed, collections.OrderedDict())
    # With kernels, the context the substitutions are decided in too (the derivation's: the mesh, the target
    # and the numerics; the kernel choices a call names; the tiles a tuning pins, row 12169: two legal pins of
    # one launch's tile are two bodies), so a body rewritten under one choice is none of another's (spec
    # alignment, 8994); the launches its decisions read the refusals of are facts its making read
    # (`_cache.holding`), not its key (row 12296). Not fusion's whole choice context: its trace context holds
    # every context variable set, a call's arrays among them, which this cache, held as long as the body is,
    # would keep alive.
    key = (scope.deriving, kernels, scope.kernels_key, _cleaned)
    fresh = False

    def rewrite() -> _Body:
        nonlocal fresh
        fresh = True
        with records.recording(records.Recorded()) as regions:
            made, record = fusion.recorded(
                lambda: _rewritten(closed, accurate, saturation, kernels, _cleaned=_cleaned, _scope=scope))
        prov = None if made is closed else terms.provenance_key(closed)
        return _Body(None if made is closed else made, record, tuple(regions.rewritten), prov)

    def resolve() -> _Body:
        if not scope.structural_safe:
            return rewrite()
        body_digest = terms.body_key(closed)
        if body_digest is None:
            return rewrite()
        struct_key = (body_digest, key, scope.fusion_base)
        name = None

        def kept_or_rewritten() -> _Body:
            nonlocal name
            name = _as_written_name(closed, scope, _cleaned)
            return _AS_WRITTEN if name is not None and stored.as_written(name) else rewrite()

        hit = _cache.holding(_STRUCTURAL_CLOSED, struct_key, kept_or_rewritten, STRUCTURAL_HELD)
        if hit.made is None:
            # Rewritten here (not held, not read from the store), it reported nothing and read no fact: kept
            # for other processes.
            held = _STRUCTURAL_CLOSED.get(struct_key)
            if (name is not None and hit.record is not None and not hit.rewrites and not any(hit.record)
                    and held is not None and held[0] is hit and not held[1]):
                stored.keep_as_written(name)
            return hit
        prov = terms.provenance_key(closed)
        if hit.provenance == prov:
            return hit
        return _cache.holding(_STRUCTURAL_CLOSED, (struct_key, prov), rewrite, STRUCTURAL_HELD)
    # Held with the facts its rewrite read while each answers alike (`_cache.holding`).
    body = _cache.holding(rewrites, key, resolve, fusion.DECISIONS_HELD)
    reused = not fresh
    # Reported where it is written, as its rewrite reported it, and on a reuse its regions' reports too, so a
    # report around the program holds the body's however often it is written (`fusion._traced`'s, a
    # region's).
    if body.record is not None:
        body.record.replay()
    if reused:
        for made_report in body.rewrites:
            records.record_rewrite(dataclasses.replace(made_report, reused=True))
    return closed if body.made is None else body.made


def _as_written_name(closed: jcore.Jaxpr, scope: _Scope, cleaned: bool) -> str | None:
    """A constant-free body's structural digest is portable only when each primitive's name is unique."""
    if not stored.named_primitives(closed) or scope.store_key is None:
        return None
    digest, opaques = terms.jaxpr_digest(closed, in_process=False)
    if opaques:
        return None
    key = scope.store_key + bytes([cleaned]) + digest.encode()
    return hashlib.blake2b(key, digest_size=20).hexdigest()


def priced(closed: jcore.Jaxpr, target: targets.GpuTarget) -> cost.Seconds:
    """`closed` as XLA's fusion runs it on `target`: the equations its outputs read (`_read`: none it leaves
    dead) as terms (`terms.region`) in their e-graph (`engine.graphed`), extracted greedily at XLA's schedule
    (`cost.fused`), which on a graph no rule rewrote is the program as written, each shared value priced
    once: its leaves' bytes read, its reductions and products each a kernel, its elementwise and
    special-function work per element (`cost.work`), and one kernel at least, its outputs' fusion, which an
    elementwise program's launch is (a producer formed whole before a GEMM). The one price the algebra
    gives an XLA program it does not rewrite (a fused GEMM's prologue sides, `fused_gemm.priced`); its
    `Seconds`, whose work no rate of `target` prices its schedule tells (`Schedule.unpriced`)."""
    region = terms.region(_read(closed))
    schedule = cost.fused(target)
    with engine.fresh_graph(rules.FACTS) as graph:
        bundle, _ = engine.graphed(region, graph)
        found = extract.cheapest(graph, bundle, cost.model(region, schedule))[1]
    launched = cost.Work(kernels=max(0.0, 1.0 - found.work.kernels))  # its outputs' fusion, at least one
    return found + cost.Seconds(launched, schedule)

