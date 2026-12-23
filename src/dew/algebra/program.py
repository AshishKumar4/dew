"""The program pass (docs/design/algebra.md §6.7): a function's jaxpr held as terms (`terms.region`), the
admitted rule sets run to their fixpoint or the region's limits, and its roots' cheapest forms under the cost
model extracted together and evaluated in place of the program's own. The bodies of its nested programs,
scans, loops, conditionals, checkpoints and custom derivatives' primal calls are rewritten in place, each a
region of its own, and kept bodies, never unrolled. Each rewrite is recorded in the one kernel report
(`dew.algebra.records.rewrites`)."""

from __future__ import annotations

import collections
import contextlib
import dataclasses
import functools
import hashlib
import heapq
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
from jax._src import api_util, config as jax_config, source_info_util
from jax._src.interpreters import partial_eval
from jax.core import ShapedArray, eval_jaxpr
from jax.extend import core as jcore

from dew import _cache, _code
from dew._cache import ALGEBRA
from dew._facts import Held
from dew._rime.algebra import TypedJobBuilder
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
    least_held,
    live,
    platform_branch,
    with_bodies,
    with_bodies_of,
    with_equations,
    within_map,
)


@dataclasses.dataclass(frozen=True)
class Rewrite:
    """A region's terms (`terms.region`), each root's cheapest form by its key (`terms.key`; `picked`, empty
    where none is cheaper than the region as traced), and the report of the rewrite that chose them."""

    region: terms.Region | None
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
        accurate = setting.accurate()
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
    compile). The pass's whole seconds are recorded (`_passed`). Every jitted body it calls alike is one
    object (`_interned`)."""
    if not ALGEBRA.value.on:
        return closed
    # Lowered as rewritten: no transformation differentiates past it (`fusion.LOWERED_AS_REWRITTEN`).
    token = fusion.LOWERED_AS_REWRITTEN.set(True)
    try:
        made = _passed(closed, setting.accurate(), saturation, kernels=True)
        return made if made is closed else _interned(made)
    finally:
        fusion.LOWERED_AS_REWRITTEN.reset(token)


def _interned(closed: jcore.Jaxpr) -> jcore.Jaxpr:
    """`closed` (a compile point's rewritten program) with each jitted body its calls hold, at any depth, one
    object per body alike and of one provenance (`terms.body_key`, its constants by value, and
    `terms.provenance_key`, each equation's source information: a call's own scope kept, row 13020): JAX
    lowers a body once an object, and a rewrite held across traces (`_closed`'s, a twin's) holds the bodies
    of the trace it was made in beside this trace's own, which lowered twice made its text another than a
    fresh rewrite's (a later phase's step compiled ahead, then not taken by the run that prepared it beside
    its first step). Keyed only where two objects share a call's name and counts, which bodies alike do; each
    body rebuilt only where one within it changed, so a body two calls share stays one."""
    first: dict[tuple, jcore.Jaxpr] = {}
    keyed: dict[tuple, dict[tuple, jcore.Jaxpr]] = {}
    done: dict[int, jcore.Jaxpr] = {}
    held: list[jcore.Jaxpr] = []  # Each walked body alive while its identity keys `done`.

    def one(body: jcore.Jaxpr, name: str) -> jcore.Jaxpr:
        # Bodies alike share a name and as many operands, results and equations: a bucket's first body held
        # unkeyed, the bucket indexed by its bodies' keys from its second on.
        bucket = (name, len(body.invars), len(body.outvars), len(body.eqns))
        if (earlier := first.setdefault(bucket, body)) is body:
            return body
        if (index := keyed.get(bucket)) is None:
            index = keyed[bucket] = {}
            if (key := _held_as(earlier)) is not None:
                index[key] = earlier
        return body if (key := _held_as(body)) is None else index.setdefault(key, body)

    def walked(value: jcore.Jaxpr, name: str | None = None) -> jcore.Jaxpr:
        # `value` with each body within it walked, itself a jit's (`name`) interned; itself where none
        # changed.
        if (made := done.get(id(value))) is None:
            equations = [equation if (params := walked_params(equation)) is None
                         else equation.replace(params=params) for equation in value.eqns]
            same = all(new is old for new, old in zip(equations, value.eqns, strict=True))
            made = value if same else value.replace(eqns=equations)
            made = done[id(value)] = made if name is None else one(made, name)
            held.append(value)
        return made

    def walked_params(equation: jcore.JaxprEqn) -> dict | None:
        # Its parameters with each body walked, a jit's interned by its name; None where none changed.
        name = equation.params.get("name") if equation.primitive is jcore.primitives.jit_p else None
        params = with_bodies(equation.params, lambda body: walked(body, name))
        return params if any(params[key] is not value for key, value in equation.params.items()) else None

    return walked(closed)


def _held_as(body: jcore.Jaxpr) -> tuple | None:
    """What `_interned` holds a body by: its structure and its provenance (`terms.body_key`,
    `terms.provenance_key`); None where it holds none (a device array among its constants)."""
    key = terms.body_key(body)
    return None if key is None else (key, terms.provenance_key(body))


class _Kernels(NamedTuple):
    """What a body's kernel choices read beside its derivation (`_scope_of`): the derivation's part of the
    choice context (`fusion.choice_context`'s first), the device assumed (`generation.assumption`) and the
    choices, pins and modes the process's kernels are chosen under."""

    context: Hashable
    assumed: generation.Assumption | None
    choices: tuple


@dataclasses.dataclass(frozen=True)
class _Scope:
    """Pass-scoped keys computed once outside `shard_map` contexts (`_passed`, `_within`)."""

    deriving: Hashable
    kernels_key: _Kernels | None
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
        # The kernel key's choice context and its assumption are the stated choice context's already (the
        # assumption as `price_context`'s generation and modes and the target priced for, its facts among
        # it), which no plain key holds whole (its target's tables): a compile-only GPU's run (a start
        # compiled ahead) kept no body.
        rest = None if self.kernels_key is None else self.kernels_key.choices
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
    from dew._cache import FORWARD_MODE_ATTENTION, KERNEL_CHOICES, KERNEL_PINS, NAMED_DECISIONS
    from dew._devices import deterministic_ops_requested

    base = fusion.choice_context()
    # Whether a reverse-only kernel may take a recognized call (`recognize._traced_taken`) is a kernel choice:
    # a body rewritten at the compile point or under forward-mode attention is no as-traced body's; one whose
    # regions left as written are named by their decisions (`region_names`) no unnamed one's.
    kernels_key = _Kernels(base[0], generation.assumption(), (
        generation.backend(), KERNEL_CHOICES.value, KERNEL_PINS.value, generation.draws(),
        deterministic_ops_requested(), fusion.LOWERED_AS_REWRITTEN.get(), FORWARD_MODE_ATTENTION.value,
        NAMED_DECISIONS.value))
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
            from dew.nn.kernels.verdict_store import storing_choices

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
    Dew's kernels (`fusion.fused_program`); within a launch's body (`launches.interpreting`: a hook's
    program, a fused producer's), its Algebra spans open (`_opened`: derivatives written only to restructure
    algebra, which its kernel lowers as their bodies) and in the order holding the fewest bytes live
    (`programs.least_held`), which the body is emitted in: a span's results made apart as their readers
    need them (a linearization's `s (1 - s)` beside its sigmoid, made where the cotangent reads it)."""
    from dew.nn.kernels import launches

    # Even inside a final program rewrite, a hook traced here can still be differentiated by its kernel.
    token = fusion.LOWERED_AS_REWRITTEN.set(False)
    try:
        rewritten = _passed(closed, accurate, saturation, kernels)
        if launches.interpreting() is not None:
            rewritten = rewritten.replace(jaxpr=least_held(_opened(rewritten.jaxpr)))
        return eval_jaxpr(rewritten, rewritten.consts, *arguments)
    finally:
        fusion.LOWERED_AS_REWRITTEN.reset(token)


CLUSTER = 64
"""The most equations windows that share one join into, so no term grows past a bounded depth however a
program chains its heads: windows past it are held apart, the values one reads of another read from outside
it."""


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
    required = {var for window in windows for var in window.invars}
    required.update(eqn.outvars[0] for window in windows for eqn in window.eqns)
    held = fusion.proven_ranges(jaxpr, required)
    for window in windows:
        began = time.perf_counter()
        done, reused = _derived(window, accurate, saturation, deriving, _declared(window, held))
        seconds = time.perf_counter() - began
        landed = _splices(window, done, made_by, spliced) if done.picked else {}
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
    proven: tuple[dict[jcore.Var, terms.Magnitude | None], dict[jcore.Var, terms.Apart]],
) -> dict[int, terms.Proven]:
    """What the window's inputs and internal equations hold: input positions, then equation positions.
    The enclosing program's range proofs survive even when their origin is outside this window (e.g.
    a softmax's reduce_max -> sub -> exp -> reduce_sum)."""
    declared: dict[int, terms.Proven] = {}
    held, apart = proven

    def entry_for(var: jcore.Var) -> terms.Proven:
        bound = held.get(var)
        magnitude = (None if bound is None or bound >= 1024
                     else 0.0 if bound == terms.NOTHING else math.ldexp(1.0, bound))
        return terms.Proven(magnitude, apart.get(var, terms.NOWHERE))

    for index, var in enumerate(window.invars):
        declared[index] = entry_for(var)
    base = len(window.invars)
    for eq_idx, equation in enumerate(window.eqns):
        entry = entry_for(equation.outvars[0])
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


def _splices(window: jcore.Jaxpr, done: Rewrite, made_by: Mapping[jcore.Var, jcore.JaxprEqn],
             taken: Mapping[int, list]) -> dict[int, list]:
    """Trace the changed roots together with any unchanged roots they use.
    A root already written by an overlapping window keeps that window's definition."""
    region = done.region
    if region is None or not all(isinstance(var.aval, ShapedArray) for var in window.invars):
        return {}
    leaves = [forms.typed(var, placed=False, weak=True) for var in window.invars]
    candidates = []
    shared = set()
    for out, root in zip(window.outvars, region.outputs, strict=True):
        if not isinstance(out, jcore.Var) or root is None or id(made_by[out]) in taken:
            continue
        name = terms.key(root)
        if (form := done.picked.get(name)) is not None:
            candidates.append((out, form, id(made_by[out]), name))
            if terms.key(form) != name:
                shared.update(map(terms.key, terms.subterms(form)))
    chosen = [(out, form, place) for out, form, place, name in candidates
              if name in shared or terms.key(form) != name]
    while chosen:
        traced = jax.make_jaxpr(lambda *values, forms=tuple(form for _, form, _ in chosen):
                                walks.forms_value(region, forms, values))(*leaves)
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
                     ) -> list[jcore.Jaxpr]:
    """`jaxpr`'s windows, each cluster a jaxpr of its own: each head a rule may lower the price at
    (`rules.heads`) with the equations of the language that make its operands, as deep as the deepest left
    side of the active rule sets (`rules.window_depth`), windows that share an equation joined up to
    `CLUSTER` equations; its inputs each value it reads from outside it, its outputs each value it makes
    that the program reads outside it (the values the rewrite may compute anew), in program order, with
    their original binders."""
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
    depth = rules.window_depth(post_ad=post_ad)
    order = {id(equation): index for index, equation in enumerate(jaxpr.eqns)}
    live_clusters: list[dict[int, jcore.JaxprEqn] | None] = []
    owners: dict[int, set[int]] = {}
    capped: set[int] = set()
    for head in heads:
        window, frontier = {id(head): head}, [(head, depth)]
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
                    frontier.append((origin, depth))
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
        places = sorted(order[identity] for identity in cluster)
        inputs = fusion.region_inputs(jaxpr, places)
        outputs = [out for place in places for out in jaxpr.eqns[place].outvars
                   if out in returned or any(reader not in cluster for reader in read.get(out, ()))]
        windows.append(fusion.window(jaxpr, inputs, places, outputs))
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
    or through chained `broadcast_in_dim`s), connecting chain equations beyond a window's depth
    (`rules.window_depth`), and any immediate FMA-eligible `add`/`sub` consumer of a matched division head
    into `window` up to `CLUSTER`."""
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
    extracted too, from the graph as it stood (via `push`, `pop`): a region whose forms are its roots'
    (commutativity's alone) takes one extraction."""
    began = time.perf_counter()
    admitted = rules.admitted(accurate, post_ad=fusion.LOWERED_AS_REWRITTEN.get())
    proof = terms.analyze(closed, ranges)
    firing = rules.firing(admitted, proof)
    if not firing:
        fired = dict.fromkeys((sets.name for sets in admitted), 0)
        count = len(proof.equations)
        report = engine.AlgebraReport(count, tuple(fired), fired, saturation.sized(count, proof.depth()),
                                      iterations=0, nodes=0, limited=False, before=None, after=None,
                                      seconds=time.perf_counter() - began)
        return Rewrite(None, {}, report)
    region = terms.materialized(proof)
    target = setting.target()
    schedule = cost.fused(target)
    builder = TypedJobBuilder()
    _, roots = engine.emit_bundle(builder, region, root_name="main", include_summed=True)
    nodes, seeds, root_bindings = builder.build()
    leaves_payload, params_payload = cost.region_payload(region, target)
    literals_contract, expected_roots = cost.region_contract(region, roots=roots)
    writable_dir, fallback_dirs = extract.verdict_cache_dirs()
    outcome = engine.saturate_and_extract_native(
        nodes,
        seeds,
        root_bindings,
        region,
        firing,
        target,
        "fused",
        leaves_payload,
        params_payload,
        saturation=saturation,
        exact_if_fired="reuse",
        root_name="main",
        compute_before=False,
        literals=literals_contract,
        expected_roots=expected_roots,
        oracle_options=list(ALGEBRA.value.oracle),
        verdict_writable_dir=writable_dir,
        verdict_fallback_dirs=fallback_dirs,
    )
    chosen_bundle, _, total_work, _, total_extra = extract.resolve_native_outcome(outcome)
    forms_out = engine.extract_bundle_forms(chosen_bundle)
    after = cost.Seconds(total_work, schedule, total_extra)
    changed = any(terms.key(form) != terms.key(root) for root, form in zip(roots, forms_out, strict=True))
    if changed:
        before = engine.price_traced_fused_native(
            nodes, seeds, root_bindings, target, leaves_payload, params_payload,
            literals=literals_contract, expected_roots=expected_roots,
        )
    else:
        before = after
    picked = ({terms.key(root): form for root, form in zip(roots, forms_out, strict=True)}
              if changed and cost.cheaper(after, before) else {})
    report = engine.report_from_rust(
        outcome["report"],
        began,
        before=before.value,
        after=after.value,
        admitted_all=[sets.name for sets in admitted],
    )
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
    with within_map(params["mesh"], params["newly_manual_axes"], check_vma=params["check_vma"]):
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
    region around it, `opening`); None for an opaque leaf (a protected span's, a native kernel's, any
    other's)."""
    if _mapped(equation):
        return "mapped"
    if _holds_regions(equation) or _marked(equation, WITHIN) or (
            _marked(equation, (Algebra,)) and opening(equation) is None):
        return "region"
    return "opened" if opening(equation) is not None else None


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
            _scope: _Scope | None = None, _settled: frozenset[jcore.Var] = frozenset()) -> jcore.Jaxpr:
    """`jaxpr`, its constants kept, with each body (`_holds_regions`) of its equations rewritten, the equation
    itself kept: `jaxpr` itself, and each equation itself, where no body changes. A program's identity is what
    JAX shares its lowering by: every call site of one jitted function holds one body, lowered once (one
    function of the module, its kernels compiled once), so a pass that rebuilt an unchanged body at each call
    site lowered and compiled every layer's apart (a Qwen3.5-4B training step's compile 52 to 487 seconds on
    an H100, nothing rewritten)."""
    from dew.algebra import shards

    changed = False
    equations = []
    # A region's body rewritten in place (a manual mesh's in its own scope, `_entered`), an opened Algebra
    # span's own bodies rewritten, its math left to the region it opens into (`_opened`).
    def region(equation: jcore.JaxprEqn, body: jcore.Jaxpr, _number: int, cleaned: bool,
               mapping: jcore.JaxprEqn | None) -> jcore.Jaxpr:
        scope = (_scope if mapping is None
                 else _mapped_scope(_scope, mapping, accurate, saturation, kernels))
        inner_settled = shards.inner_settled_places(equation, body, _settled) if kernels else ()
        return _closed(body, accurate, saturation, kernels, _cleaned=cleaned, _scope=scope,
                       _settled=inner_settled)

    def opened(equation: jcore.JaxprEqn, body: jcore.Jaxpr, _number: int) -> jcore.Jaxpr:
        inner_places = shards.inner_settled_places(equation, body, _settled) if kernels else ()
        inner_vars = frozenset(body.invars[i] for i in inner_places if i < len(body.invars))
        return _within(body, accurate, saturation, kernels, _scope=_scope, _settled=inner_vars)

    for equation in jaxpr.eqns:
        params = _entered(equation, functools.partial(region, equation), functools.partial(opened, equation))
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


def opening(equation: jcore.JaxprEqn) -> jcore.Jaxpr | None:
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
               *, _cleaned: bool = False, _scope: _Scope | None = None,
               _settled: tuple[int, ...] = ()) -> jcore.Jaxpr:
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
    settled = frozenset()
    if kernels:
        from dew.algebra import gated_read, shards

        read = gated_read.rewritten(read, _base=base)
        outer_settled = frozenset(read.invars[i] for i in _settled if i < len(read.invars))
        settled = shards.settled_vars(read, outer_settled)
        # A bound launch, an Algebra span or a laid call a product's region reaches across opened first
        # (`fusion.opened_launches`): its bodies, rewritten within, would hold its statement no more.
        opened_read = fusion.opened_launches(read, _base=base, settled=settled)
        if opened_read is not read:
            read = opened_read
            settled = shards.settled_vars(read, settled)
    made = _within(read, accurate, saturation, kernels, _scope=_scope, _settled=settled)
    if _saturating(accurate):
        spans: list[_Span] = []
        opened = _opened(made, spans)
        spliced: dict[int, list[jcore.JaxprEqn]] = {}
        windowed = _windowed(opened, accurate, saturation, spliced,
                             _deriving_key=None if _scope is None else _scope.deriving)
        made = made if windowed is opened else _reclosed(windowed, spans, spliced)
    if kernels:
        from dew.algebra import shards

        fused_settled = shards.settled_vars(made, settled) if (made is not read and settled) else settled
        made = fusion.fused_program(made, _base=base, settled=fused_settled)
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
    """`jaxpr` with each Algebra span's call it opens (`opening`, one of no constants) replaced by its body's
    equations, nested spans opened too, over the call's operands, and each reader of the call's results
    reading what its body computes them as; `jaxpr` itself where it holds none. Each span it opens recorded
    in `spans` (`_Span`), where given, so one no rewrite crosses is closed again (`_reclosed`)."""
    if all(opening(equation) is None for equation in jaxpr.eqns):
        return jaxpr
    computed: dict[jcore.Var, jcore.Var | jcore.Literal] = {}
    equations: list[jcore.JaxprEqn] = []

    def outer(atom: jcore.Var | jcore.Literal) -> jcore.Var | jcore.Literal:
        return atom if isinstance(atom, jcore.Literal) else computed.get(atom, atom)

    for equation in jaxpr.eqns:
        equation = equation.replace(invars=[outer(atom) for atom in equation.invars])
        body = opening(equation)
        if body is None:
            equations.append(equation)
            continue
        made, returned = inlined(_opened(body), equation.invars)
        # Each at this call its own (`records.derived_source`): one body's equations inlined at every call.
        made = [each.replace(source_info=records.derived_source(
            source_info_util.SourceInfo(each.source_info.traceback, each.source_info.name_stack),
            each.source_info, via=equation.source_info)) for each in made]
        equations += made
        computed.update(zip(equation.outvars, returned, strict=True))
        if spans is not None:
            spans.append(_Span(equation, frozenset(map(id, made)), list(returned)))
    return with_equations(jaxpr, equations, outvars=[outer(atom) for atom in jaxpr.outvars])


class _Provenance(NamedTuple):
    """A body's provenance as its rewrite holds it, the body itself not (held by its rewrite, a body the pass
    holds weakly would live as long): its debug information, each equation's identity (which a rewrite
    keeping that equation holds) and source information, and for each equation each body within it (its
    identity, which a rewrite keeping that body holds, and its own provenance)."""

    debug: jcore.DebugInfo
    equations: tuple[int, ...]
    infos: tuple[source_info_util.SourceInfo, ...]
    nested: tuple[tuple[tuple[int, _Provenance], ...], ...]

    @classmethod
    def of(cls, body: jcore.Jaxpr, made: dict[int, _Provenance] | None = None) -> _Provenance:
        made = {} if made is None else made
        if (found := made.get(id(body))) is None:
            nested = tuple(tuple((id(inner), cls.of(inner, made)) for inner in jcore.jaxprs_in_params(
                each.params)) for each in body.eqns)
            found = made[id(body)] = cls(body.debug_info, tuple(map(id, body.eqns)),
                                         tuple(each.source_info for each in body.eqns), nested)
        return found


@dataclasses.dataclass(frozen=True)
class _Body:
    """A body's rewrite as `_closed` holds it: its program (None where nothing changed), what its rewrite
    reported (`fusion.Recorded`), replayed where it is written again, its regions' rewrites, the provenance
    it was made at (`terms.provenance_key`, `_Provenance`) and the source information its rewrite derived
    of its equations' (`records.sources_derived`), against which a twin's own is stamped on it (`stamped`);
    and its twins' stamps, each held while its twin's rewrite is, none outliving this rewrite."""

    made: jcore.Jaxpr | None
    record: fusion.Recorded | None
    rewrites: tuple
    provenance: str | None = None
    source: _Provenance | None = None
    lineage: records.DerivedSources = dataclasses.field(default_factory=dict, compare=False, repr=False)
    twins: weakref.WeakValueDictionary[str, _Body] = dataclasses.field(
        default_factory=weakref.WeakValueDictionary, compare=False, repr=False)

    def stamped(self, closed: jcore.Jaxpr, provenance: str) -> _Body:
        """This rewrite as one of `closed`, a twin of the body it was made of (`terms.body_key` alike) of
        another provenance: every equation the rewrite kept, or made of one, and every body it holds, at any
        depth, with `closed`'s own provenance (`_Stamps`), as a rewrite of `closed` itself would state it
        (row 13020); itself where nothing changed. Raises `_Unstamped` where an equation it made states the
        body's provenance no one way of the twin's. A rewrite made again (a fact its making read answering
        otherwise, `_cache.holding`) holds no stamp of this one's."""
        if self.made is None or self.source is None:
            return self
        if (twin := self.twins.get(provenance)) is None:
            lineage: records.DerivedSources = {}
            made = _Stamps(self.source, self.lineage, closed, lineage).applied(self.made)
            twin = self.twins[provenance] = dataclasses.replace(
                self, made=made, provenance=provenance, source=_Provenance.of(closed), lineage=lineage,
                twins=weakref.WeakValueDictionary())
        return twin


type _Sourced = tuple[source_info_util.SourceInfo, source_info_util.SourceInfo]
"""An equation's source information and another's it is stated by: a twin's, or the one it was made of."""


def _held_origin(made: source_info_util.SourceInfo, held: Sequence[_Sourced]) -> source_info_util.SourceInfo:
    """Of the body's equations holding `made`'s traceback (`held`, one equation's and those a transformation
    traced of it under it, each with its twin's), the one whose name stack leads `made`'s longest: its
    origin, where every one of that stack states its twin alike."""
    stack = made.name_stack.stack
    leading = [pair for pair in held if stack[:len(pair[0].name_stack.stack)] == pair[0].name_stack.stack]
    if not leading:
        raise _Unstamped
    longest = max(len(mine.name_stack.stack) for mine, _ in leading)
    origins = [(mine, theirs) for mine, theirs in leading if len(mine.name_stack.stack) == longest]
    if len({(id(theirs.traceback), theirs.name_stack) for _, theirs in origins}) != 1:
        raise _Unstamped
    return origins[0][0]


class _Unstamped(Exception):
    """An equation a rewrite made holds its body's provenance by no one equation's: a traceback and name
    stack two of the body's equations share whose twins state them apart, two occurrences of one body
    inlined with no call to tell them by, or a name stack its origin's does not lead."""


class _Stamps:
    """One occurrence of a body (its `_Provenance`, a program's or one call's of a body within it) as its
    twin's occurrence states it (`terms.body_key` alike: one structure, equation for equation), which
    `applied` puts on the body's rewrite in place of its own: each equation the rewrite kept the twin's
    (its parameters, a call's body or a span's kind, and its source information); one it made of one of
    the body's that one's twin's, its origin the equation the rewrite derived its source information of
    (`records.derived_source`: a launch's meaning opened in its scope, a declined region renamed, a span's
    body inlined at its call), else the one whose traceback it holds (a transformation's), that one's name
    stack its prefix and that one's traceback its own; each body a call of the body holds its occurrence's
    own (`calls`: a body two calls share stamped twice, by each call's twin, slot for slot), so one rewrite
    of a body every call shares takes each twin's call's provenance, one object a twin body's calls share
    (`stamped`, by the body, the twin and the rewrite); one walker a body's provenance and its twin
    (`walkers`), made once however many calls hold the pair, before any is entered. The source information
    it states derived as its rewrite's was (`lineage`, the stamped rewrite's)."""

    def __init__(self, source: _Provenance, derived: records.DerivedSources, twin: jcore.Jaxpr,
                 lineage: records.DerivedSources, body: int | None = None,
                 stamped: dict[tuple[int | None, int, int], tuple[jcore.Jaxpr, jcore.Jaxpr, jcore.Jaxpr]]
                 | None = None, walkers: dict[tuple[int, int, int | None], _Stamps] | None = None):
        self.derived, self.twin, self.body, self.lineage = derived, twin, body, lineage
        self.stamped = {} if stamped is None else stamped
        walkers = {} if walkers is None else walkers  # Construction's alone: no walker holds it after.
        self.debug = source.debug
        self.equations: dict[int, jcore.JaxprEqn] = {}
        self.infos: dict[int, source_info_util.SourceInfo | None] = {}
        self.tracebacks: dict[int, list[_Sourced]] = {}
        self.calls: dict[int, list[_Stamps]] = {}
        self.stated: dict[int, _Sourced] = {}
        for equation, mine, nested, theirs in zip(source.equations, source.infos, source.nested, twin.eqns,
                                                  strict=True):
            stated = theirs.source_info
            self.equations[equation] = theirs
            # One source information two of the body's equations hold, stated apart by their twins: none.
            self.infos[id(mine)] = (stated if self.infos.get(id(mine), stated) is stated else None)
            if mine.traceback is not None:
                self.tracebacks.setdefault(id(mine.traceback), []).append((mine, stated))
            self.calls[id(mine)] = [self._walker(inner, other, kept, walkers) for (kept, inner), other
                                    in zip(nested, jcore.jaxprs_in_params(theirs.params), strict=True)]

    def _walker(self, source: _Provenance, twin: jcore.Jaxpr, body: int | None,
                walkers: dict[tuple[int, int, int | None], _Stamps]) -> _Stamps:
        """The walker of a body's occurrence (`source`, its identity `body`) as `twin` states it, one a pair
        (`walkers`, the construction's): a nested body every call of a shared one holds walked once."""
        key = (id(source), id(twin), body)
        if (found := walkers.get(key)) is None:
            found = walkers[key] = _Stamps(source, self.derived, twin, self.lineage, body, self.stamped,
                                           walkers)
        return found

    def applied(self, made: jcore.Jaxpr) -> jcore.Jaxpr:
        """`made`, a rewrite of this occurrence's body, with the twin's provenance: the body itself where the
        rewrite kept it, the twin's own."""
        if self.body is not None and id(made) == self.body:
            return self.twin
        # One stamp a (body, twin, rewrite) triple across the stamp's occurrences (`stamped`): two calls of
        # one twin body sharing the rewrite of one body take one object, which JAX lowers once.
        key = (self.body, id(self.twin), id(made))
        if (done := self.stamped.get(key)) is None:
            equations = [equation.replace(source_info=theirs.source_info, params=theirs.params)
                         if (theirs := self.equations.get(id(equation))) is not None else
                         equation.replace(source_info=self._stated(equation.source_info),
                                          params=self._bodies(equation))
                         for equation in made.eqns]
            done = self.stamped[key] = (made, self.twin, made.replace(
                eqns=equations, debug_info=self.twin.debug_info if made.debug_info is self.debug
                else made.debug_info))
        return done[2]

    def _bodies(self, equation: jcore.JaxprEqn) -> dict:
        """`equation`'s parameters with each body it holds at the twin's occurrence of the call it rewrites
        (the body's equation whose source information it holds, `calls`), slot for slot in the order
        `with_bodies` reads them (one body two slots hold, a branch's, stamped by each slot's own, as
        `_entered` enters them); as they are where it rewrites none."""
        bodies, call = list(jcore.jaxprs_in_params(equation.params)), equation.source_info
        while id(call) not in self.calls and (derived := self.derived.get(id(call))) is not None:
            call = derived.parent
        calls = self.calls.get(id(call), [])
        if not bodies or len(calls) != len(bodies):
            return equation.params
        slots = iter(calls)
        return with_bodies(equation.params, lambda body: next(slots).applied(body))

    def _stated(self, made: source_info_util.SourceInfo) -> source_info_util.SourceInfo:
        """The twin's source information for `made`, an equation's of the rewrite (`_found`); `made` itself
        where it holds none of the body's provenance."""
        found = self._found(made)
        return made if found is None else found

    def _found(self, made: source_info_util.SourceInfo) -> source_info_util.SourceInfo | None:
        """The twin's source information for `made`: one of this occurrence's equations', its twin's; one made
        of one (its origin), its name stack past its origin's and its traceback where its origin's is not,
        on its origin's twin's (at the twin's call `via` names); one of an occurrence's of a body within,
        that occurrence's; None for one of none."""
        if id(made) in self.infos:
            if (stated := self.infos[id(made)]) is None:
                raise _Unstamped
            return stated
        if (done := self.stated.get(id(made))) is not None:
            return done[1]
        if (derived := self.derived.get(id(made))) is not None:
            origin = derived.parent
            if derived.via is not None and id(derived.via) in self.calls:
                theirs = self._within(origin, self.calls[id(derived.via)])
            else:
                theirs = self._found(origin)
        elif made.traceback is not None and (held := self.tracebacks.get(id(made.traceback))):
            origin = _held_origin(made, held)
            theirs = self._found(origin)
        else:
            return self._within(made, [stamps for calls in self.calls.values() for stamps in calls])
        if theirs is None or theirs is origin:
            return None
        led, stack = origin.name_stack.stack, made.name_stack.stack
        if stack[:len(led)] != led:
            raise _Unstamped
        stated = made.replace(
            traceback=theirs.traceback if made.traceback is origin.traceback else made.traceback,
            name_stack=dataclasses.replace(theirs.name_stack,
                                           stack=theirs.name_stack.stack + stack[len(led):]))
        self.stated[id(made)] = (made, stated)
        self.lineage[id(stated)] = records.SourceLineage(stated, theirs, None)
        return stated

    @staticmethod
    def _within(made: source_info_util.SourceInfo, occurrences: Sequence[_Stamps]
                ) -> source_info_util.SourceInfo | None:
        """The twin's source information for `made`, one of a body's within (an inlined span's equation):
        the one of `occurrences` that holds it, each that does alike; None where none does."""
        found = {id(each): each for stamps in occurrences if (each := stamps._found(made)) is not None}
        if len(found) > 1:
            raise _Unstamped
        return next(iter(found.values()), None)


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
            *, _cleaned: bool = False, _scope: _Scope | None = None,
            _settled: tuple[int, ...] = ()) -> jcore.Jaxpr:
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
    # The collections around it too (`_cache.collectors_key`): a rewrite made where none collected replays no
    # weighing's facts.
    key = (scope.deriving, kernels, scope.kernels_key, _cleaned, _settled, _cache.collectors_key())
    fresh = False

    def rewrite() -> _Body:
        nonlocal fresh
        fresh = True
        with records.recording(records.Recorded()) as regions, records.sources_derived() as derived:
            made, record = fusion.recorded(
                lambda: _rewritten(closed, accurate, saturation, kernels, _cleaned=_cleaned, _scope=scope,
                                   _settled=_settled))
        if made is closed:
            return _Body(None, record, tuple(regions.rewritten))
        return _Body(made, record, tuple(regions.rewritten), terms.provenance_key(closed),
                     _Provenance.of(closed), derived)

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
            name = _as_written_name(closed, scope, _cleaned, _settled)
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
        # A twin of another provenance (a layer's body in another's scope, a retrace from another site):
        # the rewrite held now with its own provenance stamped on it (row 13020), rewritten itself where
        # none states it one way.
        try:
            return hit.stamped(closed, prov)
        except _Unstamped:
            return rewrite()
    # Held with the facts its rewrite read while each answers alike (`_cache.holding`); made afresh where a
    # block collects the calls it binds (`_cache.binding`).
    body = rewrite() if _cache.binding() else _cache.holding(rewrites, key, resolve, fusion.DECISIONS_HELD)
    reused = not fresh
    # Reported where it is written, as its rewrite reported it, and on a reuse its regions' reports too, so a
    # report around the program holds the body's however often it is written (`fusion._traced`'s, a
    # region's).
    if body.record is not None:
        body.record.replay()
    records.noted_sources(body.lineage)
    if reused:
        for made_report in body.rewrites:
            records.record_rewrite(dataclasses.replace(made_report, reused=True))
    return closed if body.made is None else body.made


def _as_written_name(closed: jcore.Jaxpr, scope: _Scope, cleaned: bool,
                     settled: tuple[int, ...] = ()) -> str | None:
    """A constant-free body's structural digest is portable only when each primitive's name is unique: a
    body's constants are no part of it (`terms.jaxpr_digest`), so a body holding one is named none."""
    if closed.consts or settled or not stored.named_primitives(closed) or scope.store_key is None:
        return None
    digest, opaques = terms.jaxpr_digest(closed, in_process=False)
    if opaques:
        return None
    key = scope.store_key + bytes([cleaned]) + digest.encode()
    return hashlib.blake2b(key, digest_size=20).hexdigest()


def _splice_graph(jaxpr: jcore.Jaxpr, regions: Sequence[fusion.Written],
                  index: fusion.Index | None = None):
    """Build node priorities, adjacency sets, and indegrees for surviving original equations and spliced
    `regions` by projecting `index`'s producer/reader maps (`fusion.Index`), enforcing SSA producer-consumer
    edges, effect ordering, and WAR anti-dependencies for in-place aliased region inputs (`Written.aliased`,
    row 19538)."""
    if index is None:
        index = fusion.Index(jaxpr)
    removed = {place for region in regions for place in region.places}
    kept_places = [place for place in range(len(jaxpr.eqns)) if place not in removed]
    kept_count = len(kept_places)
    total = kept_count + len(regions)
    surviving_node = {place: node for node, place in enumerate(kept_places)}
    priorities: list[tuple[int, int, int]] = [(place, 1, place) for place in kept_places]
    effectful: list[tuple[int, int]] = [
        (place, node) for node, place in enumerate(kept_places) if jaxpr.eqns[place].effects
    ]
    owner: dict[jcore.Var, int] = {
        var: node for var, prod in index.producer.items()
        if (node := surviving_node.get(prod)) is not None
    }
    region_readers: dict[jcore.Var, list[int]] = collections.defaultdict(list)
    for region_index, region in enumerate(regions):
        node = kept_count + region_index
        priorities.append((region.at, 0, region_index))
        for var in region.outputs:
            owner[var] = node
        for var in region.inputs:
            region_readers[var].append(node)
        if any(jaxpr.eqns[place].effects for place in region.places):
            effectful.append((min(region.places), node))
    edges: list[set[int]] = [set() for _ in range(total)]
    indegree = [0] * total

    def link(source: int, target: int) -> bool:
        if source == target:
            return False
        if target not in edges[source]:
            edges[source].add(target)
            indegree[target] += 1
        return True

    for var, source in owner.items():
        for reader_place in index.readers.get(var, ()):
            if (target := surviving_node.get(reader_place)) is not None and not link(source, target):
                return None
        for target in region_readers.get(var, ()):
            if not link(source, target):
                return None
    for region_index, region in enumerate(regions):
        writer = kept_count + region_index
        for var in region.aliased:
            for reader_place in index.readers.get(var, ()):
                if (reader := surviving_node.get(reader_place)) is not None and not link(reader, writer):
                    return None
            for reader in region_readers.get(var, ()):
                if reader != writer and not link(reader, writer):
                    return None
    if len(effectful) > 1:
        effectful.sort()
        for (_, prev_node), (_, next_node) in itertools.pairwise(effectful):
            if not link(prev_node, next_node):
                return None
    return kept_places, priorities, edges, indegree


def splice_order(jaxpr: jcore.Jaxpr, regions: Sequence[fusion.Written],
                 index: fusion.Index | None = None
                 ) -> tuple[list[tuple[bool, int]] | None, set[int]]:
    """Topologically order surviving original equations of `jaxpr` and spliced `regions` by data, effect,
    and in-place alias anti-dependencies, preserving each item's preferred slot (`region.at` before
    `jaxpr.eqns[place]`) whenever dependencies permit. Returns `(order, empty)` when acyclic (each entry
    `(is_region, index)`), or `(None, stuck_region_indices)` when a cycle prevents scheduling."""
    built = _splice_graph(jaxpr, regions, index=index)
    if built is None:
        return None, set(range(len(regions)))
    kept_places, priorities, edges, indegree = built
    kept_count, total = len(kept_places), len(priorities)
    ready = [(priorities[node], node) for node in range(total) if indegree[node] == 0]
    heapq.heapify(ready)
    order: list[tuple[bool, int]] = []
    while ready:
        _, node = heapq.heappop(ready)
        is_region = node >= kept_count
        order.append((is_region, node - kept_count if is_region else kept_places[node]))
        for next_node in edges[node]:
            indegree[next_node] -= 1
            if indegree[next_node] == 0:
                heapq.heappush(ready, (priorities[next_node], next_node))
    if len(order) == total:
        return order, set()
    stuck = {node - kept_count for node in range(kept_count, total) if indegree[node] > 0}
    return None, stuck or set(range(len(regions)))


def plan_splice(jaxpr: jcore.Jaxpr, regions: Sequence[fusion.Written],
                index: fusion.Index | None = None
                ) -> tuple[list[fusion.Written], list[tuple[bool, int]]]:
    """Select an acyclic subset of `regions` in priority order and return `(accepted, order)` in one pass so
    `_spliced` reuses `order` directly whenever all accepted regions trace cleanly."""
    if not regions:
        return [], [(False, place) for place in range(len(jaxpr.eqns))]
    if index is None:
        index = fusion.Index(jaxpr)
    order, stuck = splice_order(jaxpr, regions, index=index)
    if order is not None:
        return list(regions), order
    accepted = [region for region_index, region in enumerate(regions) if region_index not in stuck]
    best_order, _ = splice_order(jaxpr, accepted, index=index)
    assert best_order is not None
    for region_index in sorted(stuck):
        candidate = [*accepted, regions[region_index]]
        cand_order, _ = splice_order(jaxpr, candidate, index=index)
        if cand_order is not None:
            accepted, best_order = candidate, cand_order
    return accepted, best_order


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
    found = engine.price_fused_unsaturated(region, target)
    launched = cost.Work(kernels=max(0.0, 1.0 - found.work.kernels))  # its outputs' fusion, at least one
    return found + cost.Seconds(launched, found.schedule)

