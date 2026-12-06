"""A check-1 site's arms compiled ahead into a store of programs (`truths_ahead.CompiledTruths`, a GPU tier's
prepare) and run from it (`_routed_arms`): each arm's program traced as its run traces it and compiled as the
gate compiles it (`arm_forms._compiled`), its references' twins as written (`arm_forms._written_twin`) held
apart."""

import contextlib
import dataclasses
import functools
import hashlib
import os
import warnings
from collections.abc import Callable, Iterable, Mapping, Sequence

import jax
import numpy as np
from arm_arithmetic import as_written, drawn_on_the_host, products_held, summed_as_run, unrewritten, widened
from arm_forms import (
    _compile_for,
    _declared,
    _given,
    _holds_program,
    _LibraryChecked,
    _own_function,
    _refuse_numpy_arms,
    _RunToRun,
    _Windowed,
    _written_references,
    _written_role,
    own_options,
    with_own_options,
)
from check1_wire import QUALIFY
from float64_terms import POWER, evaluated, evaluated_on, static, traced
from jax.extend import core as jcore
from reference_error import _of_float64, _site, _SiteTerms, _sizing_seeds, _truth_program
from store_wire import AT_RUN_CELL, COMPILED
from tier_wire import stop_past_cap
from truths_ahead import AT_RUN, CompiledTruths, arm_role, library_call, named

from dew.parity_stages import staged_units


def armed(label: str, written: bool = False) -> str:
    """The label a site's arms are held under in a store of programs compiled ahead (`_compile_arms`), apart
    from its truths' (`compile_site`): each set compiled in its own arithmetic, the arms'
    without x64, and its references' twins as written (`written`) apart from its arms compiled alike."""
    return f"{label}, its arms as written" if written else f"{label}, its arms"


def _unlowered_arm(arms: str, role: str) -> str:
    """The label one arm `role` of a site's `arms` (`armed`) is written at run under where this host lowers
    none of it (`selection.Unlowerable`), apart from the site's arms compiled ahead."""
    return f"{arms}, {role} at run"


def _arm_compile(compile: Callable, written: dict | None) -> Callable:
    """How the gate compiles a site's arms (`arm_forms._arms`), its results placed
    (`dew.training.ahead.compile_programs`' `compiled`): by `compile` (`arm_forms._compile_for`'s: as Dew's
    users compile them, `jax.jit`, beside an arm run as given, else without YNNPACK's fusions, `without_ynn`),
    with the `written` options where they are a twin's (`arm_forms._written_twin`), its products held
    (`arm_arithmetic.products_held`). Its `shared_as` names that compile for `shared_compile`'s keys."""
    def compiled(function, *, out_shardings):
        # An arm held whole (`Whole`) is a jit of its own compiler options, lowered as itself: no other jit
        # may hold it.
        if isinstance(function, Whole):
            return function
        own = own_options(function) if written is not None else None
        options = written if own is None else {**written, **own}
        return compile(function if written is None else products_held(function), out_shardings=out_shardings,
                       compiler_options=options)

    compiled.shared_as = (repr(compile), repr(sorted((written or {}).items())), written is not None)
    return compiled


@dataclasses.dataclass(eq=False)
class SharedPrograms:
    """The executables `shared_compile` wrote, each by its program's key (`_program_key`) with the build it
    came from, released with Dew's programs (`dew.nn.kernels.options.release`, a GPU tier family's end), as
    `compiling.compiled_once`'s are; held by identity, as the release's weak set holds it."""

    executables: dict = dataclasses.field(default_factory=dict)
    registered: bool = False

    def released(self) -> None:
        self.executables.clear()


_SHARED = SharedPrograms()


def _program_key(store: CompiledTruths, function, shapes: Sequence, entry: Mapping, compiled,
                 host: bool) -> tuple | None:
    """What decides the executable a store compiles a held program (`Held`, or a truth's terms walk,
    `_held_walk`) to: what it computes of its traced program (`shared_kind`), that program's text (every
    equation and every parameter, a kernel's own jaxpr, grid and compiler options, each static argument a
    literal or a parameter of it), its constants' and inputs' types, its outputs' tree, the routes and
    launches its trace took, its library call, the compile that makes it (`compiled`'s `shared_as`; a truth's
    Dew's compile point), its own compiler options, the settings its lowering reads (x64, the default matmul
    precision), the store's target and the device it places its calls on (the host's CPU where `host`). None
    for a program held whole (`Whole`), whose trace is its compile's alone: never shared."""
    traced_ = getattr(function, "traced", None)
    if traced_ is None or isinstance(function, Whole):
        return None
    text = hashlib.sha256(str(traced_.jaxpr).encode()).hexdigest()
    device = jax.devices("cpu")[0] if host else store.device()
    return (getattr(function, "shared_kind", "program"), text, tuple(str(shape) for shape in shapes),
            str(getattr(function, "tree", "")), repr(entry.get("routes")), repr(entry.get("launches")),
            repr(entry.get("library_call")),
            getattr(compiled, "shared_as", None if compiled is None else repr(compiled)),
            repr(sorted((own_options(function) or {}).items())), jax.config.jax_enable_x64,
            str(jax.config.jax_default_matmul_precision), repr(store.target), device.platform,
            device.device_kind, host)


def shared_compile(store: CompiledTruths, label: str, programs: Mapping, held: Mapping, *,
                   compiled: Callable | None = None, **options) -> None:
    """`store.compile_site(label, programs, held, ...)` with each program another site of this process
    compiled already, the same program by its key (`_program_key`: a family's regimes sharing their arms at
    one shape, each regime's site its own functions), taken as that site's executable rather than lowered
    and compiled again (`CompiledTruths.compile_site`'s `ready`); JAX keys a trace and a lowering by its
    function, so each site lowered every Mosaic kernel again, 79 of a recurrence stability family's 427
    prepare-seconds (`compiling.compiled_once` shares the XLA compile alone). A program whose compile
    lowered it again past a spill (its held constants replaced, `_arm_program`'s `again`) is not kept for
    another: its launches are its compile's, which a site taking it would not hold."""
    from dew.nn.kernels.options import held_until_release

    if not _SHARED.registered:
        held_until_release(_SHARED)
        _SHARED.registered = True
    host = options.get("host", False)
    keys = {name: _program_key(store, function, shapes, held.get(name, {}), compiled, host)
            for name, (function, shapes) in programs.items()}
    ready = {name: _SHARED.executables[key] for name, key in keys.items()
             if key is not None and key in _SHARED.executables}
    constants = {name: held.get(name, {}).get("constants") for name in programs}
    built = store.compile_site(label, programs, held, compiled=compiled, ready=ready, **options)
    if built is None:
        return
    shell = dataclasses.replace(built, programs={})
    for name, key in keys.items():
        if key is not None and name not in ready and held.get(name, {}).get("constants") is constants[name]:
            _SHARED.executables[key] = (built.programs[name], shell)


_CONCRETE = (jax.errors.ConcretizationTypeError, jax.errors.TracerArrayConversionError,
             jax.errors.TracerIntegerConversionError, jax.errors.TracerBoolConversionError)
"""What a draw raises traced abstractly (`jax.eval_shape`) where it reads a concrete value of what it draws:
its shapes decided on the host by those values, which only its real draw gives."""


class ConcreteDraws(UserWarning):
    """A prepared site whose draws read a concrete value of what they draw (`_CONCRETE`), each of them drawn
    in full to learn its shapes: its programs are right, its prepare's time spent on those draws."""


def _first_draws(draw, seeds: Iterable[int], label: str) -> list:
    """The real draw (`drawn_on_the_host`) of each of `seeds` whose shapes no earlier seed's draw had, in seed
    order: each seed's shapes read from its draw traced abstractly (`jax.eval_shape`: no array made), its real
    draw made for a new one alone, so site `label`'s programs are those of these draws, each its first seed's,
    as every draw's would be (row 12431: a Gemma vocabulary's 1,280 draws of a 64 MiB head, all for one
    program). The seeds drawn in full to learn their shapes are counted, a `ConcreteDraws` warning."""
    firsts, concrete, seen = [], 0, set()
    for seed in seeds:
        # A dry prepare past its cap stops before a draw (`tier_wire.stop_past_cap`).
        stop_past_cap()
        try:
            shapes = jax.eval_shape(functools.partial(drawn_on_the_host, draw, seed))
        except _CONCRETE:
            # A draw that reads a concrete value decides its shape on the host: its real draw keys it.
            concrete += 1
            firsts.append(drawn_on_the_host(draw, seed))
            continue
        leaves, tree = jax.tree.flatten(shapes)
        key = (str(tree), tuple((leaf.shape, str(leaf.dtype), leaf.weak_type) for leaf in leaves))
        if key not in seen:
            seen.add(key)
            firsts.append(drawn_on_the_host(draw, seed))
    if concrete:
        warnings.warn(f"{label}: {concrete} of its draws read a concrete value of what they draw, each drawn "
                      f"in full to learn its shapes", ConcreteDraws, stacklevel=2)
    return firsts


def _compile_arms(store: CompiledTruths, arms: Mapping[str, tuple[Callable, bool]], draw, label: str, *,
                  firsts: Sequence, orders, compile: Callable, written: bool = False) -> None:
    """A site's `arms` (each a role's function and whether it is a reference, unrewritten) compiled ahead into
    `store` at the shapes of every draw of its stages and each of its `orders`, and of every sizing seed where
    a qualification run sizes the site (`reference_error._qualified`, `reference_error._sizing_seeds`): their
    first draws (`firsts`, `_first_draws`: its site's one walk of its draws), each traced as its run traces
    it, for the store's devices (`CompiledTruths.tracing`, in the arithmetic arms run in, `summed_as_run`),
    and compiled as the gate compiles it (`_arm_compile`, by `compile`; as written where `written`, its
    references' twins, held apart, `armed`): its run calls each draw's executable (`_ahead_arm`), tracing,
    lowering and compiling none, its sizing too. An arm the gate runs as given, or one running Dew's own
    programs (`dew_programs`, a host loop), holds no program. A site its target's compile refuses
    (`compiling.CompiledOnDevice`: a convolution's algorithm, which its GPU picks) is written at run
    (`compile_site`'s `at_run`): its run compiles every arm on its GPU, as given (`_stored_arm`). An arm whose
    trace this host refuses (`selection.Unlowerable`) is written at run alone, its refusal its reason
    (`_unlowered_arm`), the site's other arms compiled ahead."""
    # Each arm named as each process first finds it, before any call of it here (`arm_role`); one no
    # statement holds runs unprepared in its run.
    named_arms = {role: (named_role, fn, reference) for role, (fn, reference) in arms.items()
                  if fn is not None and _holds_program(fn)
                  and (named_role := arm_role(role, fn, label)) is not None}
    if not named_arms:
        return
    if store.target is None:
        # An arm computing in NumPy refused as a run refuses it, by a call on a draw; for a GPU's store the
        # prepare computes nothing on host (testing.md, GPU landing); its trace refuses an untraceable arm.
        _refuse_numpy_arms(draw, *(fn for _, fn, _ in named_arms.values()))
    inputs: dict[str, tuple] = {}
    for drawn in firsts:
        for ordered in (drawn,) if orders is None else orders(drawn):
            inputs.setdefault(named("arms", ordered), ordered)
    from dew.nn.kernels.selection import Unlowerable

    programs: dict = {}
    held: dict = {}
    unlowered: dict[str, str] = {}
    by_role: dict[str, tuple[set, set]] = {}
    # The arithmetic arms run in on the store's devices (`summed_as_run`, read where the store places its
    # calls: a GPU's own on a target's compile-only GPU, whatever the host the prepare runs on).
    with store.tracing(), summed_as_run():
        for role, fn, reference in named_arms.values():
            arm_programs, arm_held = {}, {}
            try:
                for drawn in inputs.values():
                    _arm_program(arm_programs, arm_held, role, fn, drawn, reference=reference,
                                 written=written)
            except Unlowerable as refused:
                # A kernel only its GPU lowers (cuDNN's plan under a generation's portable compile): this arm
                # compiles in its run, the site's others ahead (`_stored_arm`).
                unlowered[role] = str(refused)
                continue
            programs.update(arm_programs)
            held.update(arm_held)
            by_role[role] = (set(arm_programs), set(arm_held))
    compiled = _arm_compile(compile, as_written(store.device().platform) if written else None)
    if programs:
        from dew.nn.kernels.templates import compiling

        with summed_as_run():
            at_run = None
            while programs:
                try:
                    shared_compile(store, armed(label, written), programs, held, compiled=compiled, arms=True,
                                   at_run=at_run)
                except compiling.CompiledOnDevice as refused:
                    # Check 1 measures the arms as their GPU compiles them, a choice no compile without it
                    # holds: every arm of the site compiles in its run, as the prepare states (`_stored_arm`),
                    # their memory read offline as they lower, a refused one's dropped as below.
                    if at_run is not None:
                        raise
                    at_run = str(refused)
                    continue
                except Unlowerable as refused:
                    # A kernel staged for its run alone (`attention.unlowered_launch`: an arm whose trace
                    # holds it, refused as it lowers): that arm compiles in its run, the others ahead.
                    role = next((role for role, (names, _) in by_role.items() if refused.program in names),
                                None)
                    if role is None:
                        raise
                    unlowered[role] = str(refused)
                    names, kept = by_role.pop(role)
                    for name in names:
                        programs.pop(name, None)
                    for name in kept:
                        held.pop(name, None)
                    continue
                break
    for role, why in unlowered.items():
        with summed_as_run():
            store.compile_site(_unlowered_arm(armed(label, written), role), {}, {}, compiled=compiled,
                               arms=True, at_run=why)


def _arm_program(programs: dict, held: dict, role: str, fn, inputs, *, reference: bool,
                 written: bool = False):
    """Into `programs` and `held`, arm `fn`'s program at a draw's `inputs` as the gate compiles it
    (`arm_forms._compiled`): within a run-to-run declaration and a window loop (at one window's inputs), a
    reference unrewritten but one of Dew's own paths (an arm that holds a program, `_holds_program`). Traced
    as its run traces it, and again where its compile lowers it (a launch a spill refused derived at its next
    config), its constants the first trace's, by place (`_hold`), and the routes that trace reported; held
    under `role`, its name with its fingerprint (`arm_role`). Its outputs' shapes and dtypes at `inputs`, its
    trace's (a window loop's at one window's). A twin compiled as written (`written`,
    `arm_forms._written_twin`) traces a `without_ynn` program's own function (`arm_forms._own_function`), as
    its run compiles it."""
    # The kernels' records read where an arm is prepared, never at load: a test of the gate imports no kernel
    # (the test cache keys a row on every module it loads).
    from dew.nn.kernels import generation, tuning

    if isinstance(fn, _RunToRun):
        return _arm_program(programs, held, role, fn.fn, inputs, reference=reference, written=written)
    if isinstance(fn, _Windowed):
        return _arm_program(programs, held, role, fn.fn, jax.tree.map(lambda leaf: leaf[0], inputs),
                            reference=reference, written=written)
    own = own_options(fn) if written else None
    # Its library's call, its twin's too (`truths_ahead.library_arm`), read before a twin's own function.
    call = library_call(fn)
    fn = _own_function(fn) if written else fn
    name = named(role, inputs)
    traced_fn = unrewritten(fn) if reference and not _declared(fn) else fn
    if getattr(fn, "without_ynn", False) and hasattr(fn, "trace"):
        # A jit of its own compiler options (`without_ynn`'s: a library arm's cuBLAS,
        # `generation_support.cublas_compiled`), which JAX lowers only as a top-level program: held whole
        # (`Whole`), never traced inside another, as the gate runs it as it is (`arm_forms._compiled`), a
        # reference's trace and lowering unrewritten as its call is (`Unrewritten`'s).
        leaves = jax.tree.leaves(inputs)
        if list(inputs) != leaves:
            raise ValueError(f"{name}: an arm compiled with its own compiler options is held whole, over its "
                             "inputs as arrays, and these inputs are a tree of them")
        with generation.routes() as reported, tuning.seen() as launched:
            out = traced_fn.trace(*inputs).out_info
        held[name] = {"constants": [], "tree": jax.tree.structure(out), "routes": list(reported),
                      "launches": launched.held(), "library_call": call}
        programs[name] = (Whole(traced_fn, held[name]), [*map(jax.typeof, leaves)])
        return out
    with generation.routes() as reported, tuning.seen() as launched:
        closed, shapes = jax.make_jaxpr(traced_fn, return_shape=True)(*inputs)
    structure = jax.tree.structure(inputs)
    schema = [jax.typeof(constant) for constant in closed.consts]
    first = [closed]

    def again(flat):
        # Its first lowering's program the first trace's, traced in the context its compile lowers it in
        # (`truths_ahead.CompiledTruths.tracing`), its constants and launches held already: traced again, it
        # is the same program, retraced in full (a fresh `tuning.seen` keys no trace JAX holds), a third of
        # a GPU tier prepare's arm seconds. A lowering after it traces its own (a relowering's, past a spill,
        # derives its launches afresh: a halved chunk's sequence table), whose constants are the program's
        # held; refused where they are other arguments than the program was compiled to take.
        if first:
            return first.pop()
        with tuning.seen() as relaunched:
            retraced = jax.make_jaxpr(traced_fn)(*jax.tree.unflatten(structure, flat))
        if [jax.typeof(constant) for constant in retraced.consts] != schema:
            raise ValueError(f"{name}: relowered, its program holds other constants than its first trace's, "
                             "which its compile ahead takes as its arguments")
        # The launches of the lowering compiled, which its run reports (`CompiledTruths.ran`): a relowering
        # past a spill takes another config than the first trace's.
        held[name]["constants"] = [*map(np.asarray, retraced.consts)]
        held[name]["launches"] = relaunched.held()
        return retraced

    # The routes its trace reported and the launches it took, which its run, calling the program and tracing
    # none, reports at each call (`truths_ahead.CompiledTruths.ran`), until a lowering of it takes its own
    # (`again`).
    held_now = {"routes": list(reported), "launches": launched.held(), "library_call": call}
    _hold(programs, held, name, closed, jax.tree.structure(shapes), inputs, again)
    with_own_options(programs[name][0], own)
    held[name].update(held_now)
    return shapes


@dataclasses.dataclass(frozen=True)
class Whole:
    """An arm's program held whole (`_arm_program`): `fn`, a jit of its own compiler options, which the
    store's compile lowers as itself (`_arm_compile`) over its inputs' leaves, each lowering's launches into
    its `record` (`lower`): its run reports the kept lowering's, as an arm's relowering does (`again`)."""

    fn: Callable
    record: dict = dataclasses.field(compare=False, hash=False)

    def __call__(self, *leaves):
        return self.fn(*leaves)

    def trace(self, *args):
        """Its program traced as itself, a top-level jit's trace (what the store reads of its program before
        compiling it: `truths_ahead._calls_the_host`), never inside another trace, which its compiler
        options refuse (row 12062, #8613's receipt)."""
        return self.fn.trace(*args)

    def lower(self, *args, **options):
        from dew.nn.kernels import tuning

        with tuning.seen() as found:
            lowered = self.fn.lower(*args, **options)
        self.record["launches"] = found.held()
        return lowered


@dataclasses.dataclass(frozen=True, eq=False)
class Held:
    """A traced program (`traced`, its outputs' `tree`) as a function of its constants and its inputs' leaves,
    flat (`_hold`), its program `again(inputs' leaves)`'s where its compile traces it; its first trace what
    the store reads of it before compiling it (`truths_ahead._calls_the_host`), traced no second time for
    that."""

    traced: jcore.ClosedJaxpr
    tree: jax.tree_util.PyTreeDef
    again: Callable

    def __call__(self, *flat):
        count = len(self.traced.consts)
        return self.tree.unflatten(jax.core.eval_jaxpr(self.again(flat[count:]).jaxpr, flat[:count],
                                                       *flat[count:]))


def _hold(programs: dict, held: dict, name: str, closed, tree, inputs, again: Callable) -> None:
    """Into `programs` and `held` under `name`, a traced program (`closed`, its outputs' `tree`) held
    (`Held`), its constants and tree held beside it: no executable serializes an array its program closed
    over (`truths_ahead`)."""
    programs[name] = (Held(closed, tree, again),
                      [*map(jax.typeof, closed.consts), *map(jax.typeof, jax.tree.leaves(inputs))])
    held[name] = {"constants": [*map(np.asarray, closed.consts)], "tree": tree}


def _routed_arms(store: CompiledTruths | None, label: str, dew_fn, reference_fn, also: Mapping,
                 compiled: tuple):
    """A site's arms as compiled (`arm_forms._arms_with`'s `compiled`), each as its run calls it
    (`_routed_arm`): the run's verdict's and a qualification run's sizing's (`reference_error._qualified`)
    alike."""
    return (_routed_arm(store, label, dew_fn, compiled[0], "dew"),
            _routed_arm(store, label, reference_fn, compiled[1], "reference"),
            [_routed_arm(store, label, fn, arm, f"further {name}")
             for (name, fn), arm in zip(also.items(), compiled[2], strict=True)])


def _routed_arm(store: CompiledTruths | None, label: str, given_fn, arm, role: str, *, written: bool = False):
    """A site's arm `role` as its run calls it, the one route of every arm of a site's (Dew's, its
    references', their twins as written, a library's): with `store`, a store its prepare reached the site in,
    each call its draw's program its prepare compiled (`_stored_arm`); with none (no store, or a prepare that
    did not reach the site), its run's own compile, a library arm held to its call (`_library_checked`)."""
    if store is None:
        return _library_checked(arm, given_fn, f"{label}: its {role} arm")
    return _stored_arm(store, label, given_fn, arm, role, written=written)


def _stored_arm(store: CompiledTruths, label: str, given_fn, arm, role: str, *, written: bool = False):
    """A site's arm `role` (`given_fn` as the site passed it, `arm` as compiled) whose every call is its
    draw's program its prepare compiled into `store` (`_ahead_arm`), named as its prepare named it; one no
    statement holds, or whose site's arms its prepare did not finish (its truths written, a failure before
    its arms': a flow's cell its prepare deferred, `gpu_flow.run_cells`), runs unprepared, named, and one
    that holds no program as it is (`_routed_arms`). One of a site its prepare wrote at run (`at_run`, before
    `holds`) runs as given, compiled on its GPU, named (`truths_ahead.AT_RUN`), nothing unprepared. A twin
    compiled as written (`written`) is held apart from the arms compiled alike (`armed`)."""
    if not _holds_program(given_fn):
        return arm
    named_role = arm_role(role, given_fn, label)
    if named_role is None:
        store.unprepared(f"{label}: its {role} arm has no statement of what it computes",
                         site=f"{label} [{role}]")
        return _library_checked(arm, given_fn, f"{label}: its {role} arm")
    at_run = store.at_run(_unlowered_arm(armed(label, written), named_role)) or store.at_run(
        armed(label, written))
    if at_run is not None:
        # Compiled on its GPU in the run, as its prepare stated (`_compile_arms`).
        store.unprepared(f"{label}: its {role} arm: {at_run}", AT_RUN, site=f"{label} [{role}]")
        return _library_checked(arm, given_fn, f"{label}: its {role} arm")
    if not store.holds(armed(label, written)):
        store.unprepared(f"{label}: its {role} arm ran unprepared: its prepare wrote the site's truths and "
                         "compiled none of its arms", site=f"{label} [{role}]")
        return _library_checked(arm, given_fn, f"{label}: its {role} arm")
    return _ahead_arm(given_fn, arm, functools.partial(store.ran, armed(label, written)), named_role)


def _library_checked(arm, given_fn, label: str):
    """`arm`, a site's arm its run compiles (none prepared: no store, a site its prepare did not reach, an
    unnamed or at-run arm), held to its library's call where `given_fn`'s program (`_adapted`) is a library
    arm (`truths_ahead.library_arm`): checked on the executable it runs (`arm_forms._LibraryChecked`) where
    that runs on the platform that makes the call (row 14096, train 1472's review); `arm` as it is
    otherwise."""
    def checked(given, compiled):
        mark = library_call(given)
        return compiled if mark is None else _LibraryChecked(compiled, mark, label)

    return _adapted(given_fn, arm, checked)


def _adapted(given, compiled, leaf: Callable):
    """A site's arm (`given`, as the site passed it; `compiled`, as the gate runs it) with `leaf(given,
    compiled)` in place of the program it holds, within a run-to-run declaration and a window loop, which
    keep their meaning: the one walk of the arm's adapters, for its prepared calls (`_ahead_arm`) and its
    run's checks (`_library_checked`) alike."""
    if isinstance(given, _RunToRun):
        return _RunToRun(_adapted(given.fn, compiled.fn, leaf), given.why)
    if isinstance(given, _Windowed):
        return _Windowed(_adapted(given.fn, compiled.fn, leaf))
    return leaf(given, compiled)


def _ahead_arm(given, compiled, call: Callable, role: str):
    """A site's arm (`given`, as the site passed it) whose programs a store compiled ahead (`_compile_arms`),
    as the gate runs it (`compiled`, `arm_forms._compiled`'s): each plain program's call its draw's executable
    (`call(role, inputs)`, `truths_ahead.CompiledTruths.ran`), within a run-to-run declaration and a window
    loop (an arm that holds a program, `_holds_program`, `_adapted`)."""
    return _adapted(given, compiled, lambda _, leaf: _Ahead(leaf, functools.partial(call, role)))


class _Ahead:
    """A compiled arm (`compiled`) whose every call is its draw's executable compiled ahead (`run(inputs)`,
    `_ahead_arm`), its other attributes the arm's (its marks, its mode)."""

    def __init__(self, compiled, run: Callable):
        self.compiled, self.run = compiled, run

    def __call__(self, *inputs):
        return self.run(inputs)

    def __getattr__(self, name):
        return getattr(self.compiled, name)


def _ahead(programs: dict, held: dict, label: str, truth, terms_fn, *, terms, wide) -> None:
    """Into `programs` and `held` (`truths_ahead.CompiledTruths.compile_site`), the programs a site's draw of
    widened inputs `wide` takes: its truth's (`truth`; a window loop's on one window, its every window's
    shapes), unless the gate runs it as given or replays it (`_given`); its own terms program's
    (`_SiteTerms`), or the float64 walk of its truth its rows may be sized by (`terms`, unless False: the walk
    a site's first draw decides on, `_cancelling_terms`), where the walk is static: one that takes a branch
    or loop its values pick is read as it runs, so its run walks it on its GPU where it needs it, named
    (`float64_terms._termed`). Each traced as written, its constants arguments held beside it."""
    if isinstance(truth, _Windowed):
        # Its truth window by window; its terms on the whole draw, as its run reads them: a site's own
        # program, or the walk of its window's function (`terms=True`, `_site`).
        window = jax.tree.map(lambda leaf: leaf[0], wide)
        _ahead(programs, held, label, truth.fn, None, terms=False, wide=window)
        if isinstance(terms_fn, _SiteTerms):
            _held_program(programs, held, "site terms", terms_fn.fn, wide)
        elif terms is True and not _given(truth):
            _held_walk(programs, held, truth.fn, wide)
        return
    if not _given(truth):
        _held_program(programs, held, "truth", truth, wide)
    if isinstance(terms_fn, _SiteTerms):
        _held_program(programs, held, "site terms", terms_fn.fn, wide)
    elif terms is not False and not _given(truth):
        _held_walk(programs, held, truth, wide)


def _held_walk(programs: dict, held: dict, fn, wide) -> None:
    """`fn`'s float64 terms walk at `wide` (`float64_terms`) as a program of its constants and inputs, flat,
    its terms alone, beside `fn`'s truth at `wide` (`_held_program`), which its values are: two programs a
    draw runs in turn, each within a GPU part's memory where the walk's values and terms together were not
    (a sinks flow's training step: 1.33 GiB and 1.71 GiB against 2.86 GiB, its worker's 2.84). Where the
    walk is static; held as one its run walks as it runs where its values steer it."""
    closed, _ = traced(fn, wide)
    name = named(f"terms {POWER.get()}", wide)
    if not static(closed.jaxpr):
        held[name] = {"walked": "its truth takes a branch or loop its values pick, which its terms' walk "
                                "reads as it runs"}
        return
    if named("truth", wide) not in programs:
        _held_program(programs, held, "truth", fn, wide)
    count = len(closed.consts)

    def walked(*flat):
        return evaluated(closed.jaxpr, flat[:count], list(flat[count:]))[1]

    # What `shared_compile` keys it by: its terms of that traced program.
    walked.traced, walked.shared_kind = closed, f"terms {POWER.get()}"
    programs[name] = (walked, [*map(jax.typeof, closed.consts), *map(jax.typeof, jax.tree.leaves(wide))])
    held[name] = {"constants": [*map(np.asarray, closed.consts)]}


def _held_program(programs: dict, held: dict, role: str, fn, wide) -> None:
    """`fn` at `wide` as a program of its constants and inputs, flat (`truths_ahead.CompiledTruths`), traced
    as written (`float64_terms.traced`)."""
    closed, tree = traced(fn, wide)
    _hold(programs, held, named(role, wide), closed, tree, wide, lambda flat: closed)


def _shaped_truth(truth, wide):
    """`truth` (a traced one, not one the gate runs as given) on widened inputs `wide` as `_of_float64` reads
    it, its leaves' dtypes and sizes: its shapes alone (a window loop's on one window), no float64
    computed."""
    if isinstance(truth, _Windowed):
        return jax.eval_shape(unrewritten(truth.fn), *jax.tree.map(lambda leaf: leaf[0], wide))
    return jax.eval_shape(unrewritten(truth), *wide)


def compile_site(store: CompiledTruths, dew_fn, reference_fn, draw, label: str, *, seeds: int, truth_fn,
                  terms, also, orders, plain: bool, library_fn=None) -> None:
    """`assert_as_exact`'s site prepared into `store` (`truths_ahead.compiled_truths`): every program its
    truths and terms take (`_ahead`), at each shape the draws of its stages take, compiled for the devices its
    run computes on, and its truth held to float64 on its first draw's shapes (`_of_float64`); and each of its
    arms' (`_compile_arms`), at a qualification run's sizing draws too where its verdict is the `plain` pair's
    (`_qualified`); no truth computed and no arm run. A truth the gate runs as given or replays (a
    recording) has no program."""
    with store.preparing(label, armed(label)):
        terms_fn, also = _site(dew_fn, reference_fn, label, seeds=seeds, truth_fn=truth_fn, library_fn=None,
                               library_row=None, library_leaves=(), also=also, terms=terms)
        truth = truth_fn if truth_fn is not None else reference_fn
        # One draw of each shapes' (`_first_draws`), widened to name its truth's program: widening is its
        # draw's shapes' alone, so the programs are the ones every draw widened would name, each the first
        # draw of its shapes', with no float64 copy of every staged draw made. The site's one walk of its
        # stages' draws, its arms' too (`_compile_arms`): a draw's shapes are learned by making it on the host
        # (NumPy's work runs whole under `jax.eval_shape`), so a walk an arm's pass made again drew every seed
        # again (a Qwen3.5-4B MLP cell's three walks of forty draws, 348 of its prepare's 455 s).
        firsts = _first_draws(draw, range(staged_units(seeds)), label)
        shaped = {}
        for inputs in firsts:
            shaped.setdefault(named("truth", widened(inputs)), inputs)

        # The algebra's switch and the kernels' report read where a site prepares, never at load: a test of
        # the gate imports no kernel (the test cache keys a row on every module it loads).
        from dew.algebra import passes
        from dew.nn.kernels.templates import compiling

        programs, held = {}, {}
        with (jax.enable_x64(new_val=True), passes(on=False), jax.default_device(store.device()),
              evaluated_on([])):
            for index, inputs in enumerate(shaped.values()):
                wide = widened(inputs)
                # A truth the gate runs as given has its value alone to read, held to float64 in its run on
                # its first draw (`_drawn`): the prepare computes none (testing.md, GPU landing; on its
                # default device, a compile-only GPU, its eager operations raised "'Executable' object has no
                # attribute 'local_devices'", row 4881's class).
                if index == 0 and not _given(truth):
                    _of_float64(label, _truth_program(truth), inputs, _shaped_truth(truth, wide))
                _ahead(programs, held, label, truth, terms_fn, terms=terms, wide=wide)
            try:
                shared_compile(store, label, programs, held)
            except compiling.CompiledOnDevice as refused:
                # A truth its target's GPU would leave a choice of to run time (a convolution's algorithm,
                # `compiling.at_run_time`), which no compile without that GPU holds: its run compiles its
                # truths on the GPU, their float64 on its FP64 units, as its arms (`_compile_arms`), named
                # (`truths_ahead.running`); the choice moves a float64 truth by float64's rounding alone (row
                # 8576).
                store.compile_site(label, programs, held, at_run=str(refused))
        # A qualification run sizes a plain site first (`_qualified`), on its sizing draws through its arms,
        # beside its stages' (an arm's program named once a shape, `_compile_arms`).
        sizing = _sizing_seeds(dew_fn, reference_fn) if os.environ.get(QUALIFY) and plain else range(0)
        firsts = [*firsts, *(_first_draws(draw, sizing, label) if sizing else ())]
        compile = _compile_for(dew_fn, reference_fn)
        # A library arm (`library_fn`) one of them, run on Dew's own inputs as a further reference is (row
        # 8468).
        _compile_arms(store, {"dew": (dew_fn, False), "reference": (reference_fn, True),
                              **({} if library_fn is None else {"library": (library_fn, True)}),
                              **{f"further {name}": (fn, True) for name, fn in also.items()}},
                      draw, label, firsts=firsts, orders=orders, compile=compile)
        # Each reference its accuracy claim holds Dew's arm against as written, compiled so (`_written_twin`).
        twins = {_written_role(name): (fn, True) for name, fn in _written_references(reference_fn, also)}
        _compile_arms(store, twins, draw, label, firsts=firsts, orders=orders, compile=compile, written=True)


def stored_call(fn: Callable, label: str, inputs, *, host: bool, unprepared: Callable):
    """`reference_error.ahead_arm`'s call of `fn` at `inputs` within a store (`store_wire.COMPILED`): in a
    prepare traced and compiled as a site's arms are and its zeros given, in a run its stored executable, one
    no statement holds or its prepare did not reach `unprepared(*inputs)`, recorded: unprepared, or, within a
    flow's cell that compiles at its run (`store_wire.AT_RUN_CELL`), compiled at run as declared."""
    store = COMPILED.get()
    role = arm_role("dew", fn, label)
    if role is None:
        store.unprepared(f"{label}: its arm has no statement of what it computes", site=f"{label} [dew]")
        return unprepared(*inputs)
    # Its placement is its program's too: a host's arm and a device's of one function are two programs.
    role = f"{role} on the host" if host else role
    if store.prepare:
        if armed(label) in store.arms:
            return store.arm_again(armed(label), named(role, inputs))
        programs: dict = {}
        held: dict = {}
        # A host-placed arm traced, and retraced where its compile lowers it, on the host's CPU.
        with (store.preparing(armed(label)),
              jax.default_device(jax.devices("cpu")[0]) if host else contextlib.nullcontext()):
            with contextlib.nullcontext() if host else store.tracing():
                shapes = _arm_program(programs, held, role, fn, inputs, reference=False)
            store.compile_site(armed(label), programs, held, compiled=_arm_compile(jax.jit, None),
                               arms=True, host=host)
        name = named(role, inputs)
        store.arms[armed(label)] = (name, shapes, held[name]["launches"])
        return store.arm_again(armed(label), name)
    if not store.holds(armed(label)):
        if (at_run := AT_RUN_CELL.get()) is not None:
            # A flow's cell its prepare passed by, compiling at its run (`gpu_flow.Cell.at_run`): its arm
            # compiled on its GPU as its prepare declared (`truths_ahead.AT_RUN`), nothing unprepared.
            store.unprepared(f"{label}: its {role} arm: {at_run}", AT_RUN, site=f"{label} [{role}]")
        else:
            store.unprepared(f"{label}: its prepare did not reach this arm", site=f"{label} [{role}]")
        return unprepared(*inputs)
    return store.ran(armed(label), role, inputs)
