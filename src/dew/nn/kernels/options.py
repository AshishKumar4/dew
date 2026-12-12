"""The XLA options a program compiles with, and the one place a program over a run's models is compiled
(`program`).

`dew.nn.kernels.generation` stays free of Dew's imports (benchmark environments load its target table
without Dew or JAX); this reads its facts with the run's own XLA flags.
"""

from __future__ import annotations

import collections
import contextlib
import contextvars
import dataclasses
import enum
import functools
import hashlib
import importlib
import json
import logging
import threading
import types
import weakref
from collections.abc import Callable, Hashable, Iterator, Mapping, Sequence
from concurrent.futures import Future
from typing import TYPE_CHECKING, ClassVar, NamedTuple, Protocol, TypedDict, Unpack

import jax
import numpy as np
from jax._src import api_util, config as jax_config, core as jax_core
from jax._src.array import ArrayImpl
from jax._src.interpreters import pxla
from jax._src.layout import AutoLayoutSingleton
from jax._src.named_sharding import UnspecifiedValue
from jax.experimental.layout import Format
from jax.sharding import AbstractMesh, NamedSharding, Sharding

from dew import _cache, _environment, _facts, _records, _stated, _xla_flags, algebra, communicators
from dew._devices import backend_option, deviceless, run_flag, xla_flag
from dew._facts import Facts, stated
from dew._stated import Unestablished
from dew.nn.kernels.generation import Assumption, route_marks, withdrawn
from dew.nn.nested import staged
from dew.telemetry.benchmark import UNGRAPHED_FLAG, options_of
from dew.telemetry.compiles import Span, measured, spanning

if TYPE_CHECKING:
    from _typeshed import DataclassInstance

    from dew.nn.kernels.templates.report import ReadingRefused


type Option = bool | int | str
"""An XLA compiler option's value, as `jax.jit(..., compiler_options=)` takes it."""

_COMPILED_WITH: contextvars.ContextVar[tuple[Mapping[str, Option], ...]] = contextvars.ContextVar(
    "compiled_with", default=())
"""The options `compiled_with` holds open in this context, innermost last."""


@contextlib.contextmanager
def compiled_with(options: Mapping[str, Option]) -> Iterator[None]:
    """Every program Dew compiles while this is open adds `options` to its XLA options
    (`compiler_options`), except those the run's XLA_FLAGS sets itself: the accuracy gate's seam
    (`dew_programs`), so an arm running Dew's own compiled programs compiles them as the gate
    compiles a Dew arm it compiles itself. A program compiled before it opened keeps its own options.
    The options are the context's (a `ContextVar`): another thread, or a worker not handed this
    context, compiles without them."""
    with _records.scoped(_COMPILED_WITH, (*_COMPILED_WITH.get(), dict(options))):
        yield


def compiler_options() -> dict[str, Option]:
    """The XLA options a program Dew compiles takes beyond its target's (`compiling.targeted`), for its
    `jax.jit(..., compiler_options=)`: those `compiled_with` holds open, save those the run's XLA_FLAGS
    sets itself (`run_flag`; Dew's own policy sets none of them there). JAX takes compiler options on a
    program's outermost jit alone, so a module's own jitted method runs under its calling program's
    options. It reads no device: a process may form a program's options before joining its peers
    (`jax.distributed.initialize`)."""
    return merged(*({name: value for name, value in opened.items() if run_flag(name) is None}
                     for opened in _COMPILED_WITH.get()))


DISABLED_PASSES = "xla_disable_hlo_passes"
"""XLA's option naming the passes a program compiles without, a comma-separated list (`merged`)."""

BACKEND_OPTIONS = "xla_backend_extra_options"
"""XLA's option of its backend's own options, a map of comma-separated `key=value` entries (`merged`), as
Dew's JAX build applies it per compile: a key it already holds taking the new value."""


def merged(*options: Mapping[str, Option] | None) -> dict[str, Option]:
    """`options` in order, a later one's value of an option over an earlier one's, but for the passes a
    program compiles without (`DISABLED_PASSES`), to which each adds its own: the union never re-enables a
    pass, a later option adding passes to those disabled and removing none; and for the backend's options
    (`BACKEND_OPTIONS`), each entry its own, a later one's value of a key over an earlier one's, as XLA merges
    them."""
    found: dict[str, Option] = {}
    for given in options:
        for name, value in (given or {}).items():
            if name == DISABLED_PASSES and name in found:
                passes = (*str(found[name]).split(","), *str(value).split(","))
                value = ",".join(dict.fromkeys(each for each in passes if each))
            elif name == BACKEND_OPTIONS and name in found:
                entries = [each.split("=", 1) for each in (*str(found[name]).split(","),
                                                           *str(value).split(",")) if each]
                value = ",".join("=".join(entry) for entry in {entry[0]: entry for entry in entries}.values())
            found[name] = value
    return found


type Placements = (Sharding | Format | None | tuple[Placements, ...] | Mapping[str, Placements]
                   | DataclassInstance)
"""Where a program's arguments or results sit, as `jax.jit` takes them: one sharding, one format (a
sharding and a layout), none (where they are), or a tree of them, one for each, a registered dataclass's
among them (a server's resident slots)."""


class JitArguments(TypedDict, total=False):
    """The arguments of `jax.jit` a program takes (`program`): its static arguments, and its placements,
    whose trees `program` holds by their structure and leaves, each hashable."""

    static_argnums: int | tuple[int, ...]
    static_argnames: str | tuple[str, ...]
    donate_argnums: int | tuple[int, ...]
    donate_argnames: str | tuple[str, ...]
    in_shardings: Placements
    out_shardings: Placements


_log = logging.getLogger("dew.kernels")

class Releasing(Protocol):
    """What keeps compiled programs alive for the process, or lowerings whose live modules key JAX's
    loaded executables of them: a program (`OuterProgram`) or a cache of lowerings
    (`dew.training._candidates`), which `release` asks to let them go."""

    def released(self) -> None: ...


_HOLDERS: weakref.WeakSet[Releasing] = weakref.WeakSet()
"""Every holder alive (`held_until_release`), whose executables and lowerings `release` drops."""
_HOLDERS_LOCK = threading.Lock()
"""Held as a holder is added and as `release` takes its snapshot of them: a set walked as another thread adds
to it raises (row 8411's review)."""


def held_until_release(holder: Releasing) -> None:
    """Register `holder` for `release`, held weakly: a program as it is made, a cache as it first keeps a
    lowering."""
    with _HOLDERS_LOCK:
        _HOLDERS.add(holder)

type Taken = Mapping[str, Callable[[], jax.stages.Compiled]]
"""Executables compiled ahead or kept by another process (`dew.training.ahead`), each loaded on demand, by
the fingerprint of the program it runs: its digest under the options it compiled with (`program_digest`)."""

_TAKEN: contextvars.ContextVar[Taken | None] = _cache.untraced(
    contextvars.ContextVar("dew_taken_programs", default=None))


@dataclasses.dataclass
class _Identity:
    """Expensive fingerprints shared by all readers of one lowering. Never retain the lowering."""
    lock: threading.Lock = dataclasses.field(default_factory=threading.Lock)
    text: str | None = None
    program: Hashable | None = None
    constants: str | None = None


_IDENTITIES: weakref.WeakKeyDictionary[jax.stages.Lowered, _Identity] = weakref.WeakKeyDictionary()
_KEYING = threading.Lock()


def _identity(lowered: jax.stages.Lowered) -> _Identity:
    with _KEYING:
        if (held := _IDENTITIES.get(lowered)) is None:
            held = _IDENTITIES[lowered] = _Identity()
        return held


def program_key(lowered: jax.stages.Lowered) -> Hashable:
    """The process-local program. Keep argument types and trees even where JAX prunes an argument.
    Callbacks and hoisted constants are named only by position in the text, so keep their identities."""
    held = _identity(lowered)
    if held.program is None:
        types = tuple((a.shape, str(a.dtype), a.weak_type) for a in jax.tree.leaves(lowered.in_avals))
        held.program = (text_digest(lowered), lowered.in_tree, lowered.out_tree, types,
                        host_callbacks(lowered), tuple(_cache.Same(value) for value in constants(lowered)))
    return held.program


def known_program_key(lowered: jax.stages.Lowered) -> Hashable | None:
    """Return only a key previously read, without rendering a program for eviction."""
    with _KEYING:
        return held.program if (held := _IDENTITIES.get(lowered)) is not None else None


def constants(lowered: jax.stages.Lowered) -> tuple:
    """The arrays JAX hoisted out of `lowered`'s program as arguments ahead of its own (closed-over arrays:
    `const_args`), which its executable runs with: its text takes them by place alone, so two programs of one
    text may run over other constants."""
    return tuple(lowered._lowering.const_args)


def host_callbacks(lowered: jax.stages.Lowered) -> tuple:
    """The host callbacks `lowered`'s executable calls, as JAX's own compile reads them from the lowering:
    its text names each by its place in the program alone, so programs of one text may call other callbacks.
    JAX's jit keys them by the function traced; its persistent cache keeps no program that calls one."""
    return tuple(lowered._lowering.compile_args.get("host_callbacks", ()))


def text_digest(lowered: jax.stages.Lowered) -> str:
    """Hash StableHLO once without source locations, which can differ across hosts."""
    held = _identity(lowered)
    with held.lock:
        if held.text is None:
            held.text = hashlib.sha256(lowered.as_text().encode()).hexdigest()
        return held.text


def program_digest(lowered: jax.stages.Lowered, options: jax.stages.CompilerOptions | None = None) -> str:
    """A program's fingerprint across processes, what a program handed an executable another process compiled
    is held to before it runs (`taken`): its text's digest beside its arguments' and results' trees and its
    arguments' types (as `program_key`), its stated XLA options (`options`), and the constants JAX hoisted
    out of it by content (`constants`, `_constants_digest`), since its text takes them by place alone and its
    serialized executable holds them compiled (`jax.experimental.serialize_executable`). Lowerings of one
    program over any devices of one target agree; two agreeing only as JAX prunes an argument neither reads
    do not. Refused (`dew._stated.Unestablished`) where a tree holds a node no process names or the program
    calls a host callback (`host_callbacks`), which its text names by place alone: no file holds it, and each
    reader takes it as absent (`taken`) or, where it must keep it, refuses it naming why."""
    from dew.nn.kernels.templates import compiling

    if called := host_callbacks(lowered):
        raise Unestablished(f"the program calls {len(called)} host callbacks (`jax.pure_callback`, "
                            "`jax.debug.callback`), which no executable serializes, as JAX's persistent "
                            "cache keeps no program that calls one")
    # Its trees node by node, each node's data by value as an identity states it (`dew._stated.stated`), never
    # by the printed form JAX holds, which can differ by process (a checkified program's error tree holds a
    # traceback printed by its address). A handed executable gives its results in its own output tree, so a
    # node's data that labels its leaves is part of the program.
    types = jax.tree.map(lambda aval: (aval.shape, str(aval.dtype), aval.weak_type), lowered.in_avals)
    trees = json.dumps([_stated.stated(lowered.in_tree, "a program's arguments' tree"),
                        _stated.stated(lowered.out_tree, "a program's results' tree")], sort_keys=True)
    stated = compiling.option_key(lowered, options)
    held = "" if not constants(lowered) else f"\n{_constants_digest(lowered)}"
    return hashlib.sha256(f"{text_digest(lowered)}\n{trees}\n{types}{stated}{held}".encode()).hexdigest()


def _constants_digest(lowered: jax.stages.Lowered) -> str:
    """The digest of the constants JAX hoisted out of `lowered` (`constants`) by content: each its dtype,
    shape and values (a key's, its data), read once a lowering. Refused (`dew._stated.Unestablished`)
    where one spans devices of other hosts, whose values this process cannot read."""
    held = _identity(lowered)
    if held.constants is not None:
        return held.constants
    digest = hashlib.sha256()
    for constant in constants(lowered):
        if isinstance(constant, jax.Array) and not constant.is_fully_addressable:
            raise Unestablished("the program runs over a constant JAX hoisted out of it that spans other "
                                "hosts' devices, whose values this process cannot read to state it")
        keyed = jax.numpy.issubdtype(constant.dtype, jax.dtypes.prng_key)
        values = np.asarray(jax.random.key_data(constant) if keyed else constant)
        digest.update(f"{constant.dtype}{values.shape}".encode())
        digest.update(np.ascontiguousarray(values).tobytes())
    held.constants = digest.hexdigest()
    return held.constants


def program_name(lowered: jax.stages.Lowered) -> str:
    """A program's one name where it is counted rather than kept (a step no device run has tuned,
    `dew.training.ahead.CompiledAhead.untuned`): its digest as a file holds it (`stated_digest`), or its
    text's where its trees state no form."""
    return stated_digest(lowered) or text_digest(lowered)


def stated_digest(lowered: jax.stages.Lowered,
                  options: jax.stages.CompilerOptions | None = None) -> str | None:
    """`lowered`'s digest under `options` as a file of programs holds it (`program_digest`); None (logged,
    with the tree) where its trees hold a node no process names: a program no file holds, so no file's
    digest is it, which a reader handed a file compiles (`taken`)."""
    try:
        return program_digest(lowered, options)
    except Unestablished as refusal:
        _log.info("a program no file of programs states is none a file holds: %s", refusal)
        return None


def taken(lowered: jax.stages.Lowered,
          options: jax.stages.CompilerOptions | None) -> Callable[[], jax.stages.Compiled] | None:
    """The executable a block hands (`taking`) for the program `lowered` is under `options`, by its
    fingerprint (`program_digest`) on the devices it was lowered over (`placed`), or by its fingerprint
    alone where handed so (a step compiled ahead, loaded onto its run's devices); None where the block
    hands or holds none for it: a program whose trees no file can hold (`stated_digest`) among them."""
    if not (programs := _TAKEN.get()):
        return None
    with measured("verified"):
        digest = stated_digest(lowered, options)
        if digest is None:
            return None
        return programs.get(placed(digest, lowered_devices(lowered))) or programs.get(digest)


def placed(digest: str, devices: Sequence[int] | None) -> str:
    """A program's fingerprint (`program_digest`) beside the ids of the devices an executable of it runs on,
    in their order: what a kept executable is handed by (`dew.training.ahead.kept`), as it is loaded onto
    those devices alone. The fingerprint holds no device, so one program lowered over another device of one
    target is another executable."""
    return digest if devices is None else f"{digest}@{','.join(map(str, devices))}"


def lowered_devices(lowered: jax.stages.Lowered) -> tuple[int, ...] | None:
    """The ids of the devices `lowered` compiles for, in their order; None where it states none."""
    from dew.nn.kernels.templates import compiling

    devices = compiling.devices_of(lowered)
    return None if devices is None else tuple(device.id for device in devices)


@contextlib.contextmanager
def taking(programs: Taken) -> Iterator[None]:
    """Within the block, a program compiled through `OuterProgram.compiled` whose fingerprint
    (`program_digest` under its options) is one of `programs` runs that executable in place of compiling it,
    its own trace and lowering what proves it the same program: a run handed its start's programs
    (`dew.training.ahead.AheadOfTime.starts`) or another's kept ones (`dew.training.ahead.kept`) compiles
    none of them on its devices; one the block holds none of compiles as without it."""
    with _records.scoped(_TAKEN, {**(_TAKEN.get() or {}), **programs}):
        yield


type Kept = Callable[["OuterProgram", jax.stages.Lowered, jax.stages.Compiled], None]
"""What hears each program the compile point compiles (`keeping`): the program, the lowering it compiled
(its last relowering's, past a spill) and its executable."""

_KEEPING: contextvars.ContextVar[tuple[Kept, ...]] = _cache.untraced(
    contextvars.ContextVar("dew_keeping_programs", default=()))


@contextlib.contextmanager
def keeping(kept: Kept) -> Iterator[None]:
    """Notify listeners after a program compiles or relowers. Cached calls do not notify."""
    with _records.scoped(_KEEPING, (*_KEEPING.get(), kept)):
        yield


def _heard(program: OuterProgram, lowered: jax.stages.Lowered, executable: jax.stages.Compiled) -> None:
    """`executable`, `program`'s compile of `lowered`, heard by every `keeping` block this thread is in."""
    for kept in _KEEPING.get():
        kept(program, lowered, executable)


@dataclasses.dataclass(frozen=True)
class Compiling:
    """A program's first compile running in a thread of its own (`compiling`): the program, what its call
    lowered from (`OuterProgram.abstract_of`, None for a plain jit) and its lowering, which Dew's compile
    point takes where it compiles the same program over the same, lowering nothing again, else where it
    lowers the same program (`program_key`) (`attempting`); and whether a call has taken its lowering
    (`taken`), exposing a start that lowered again (its algebra passed twice)."""

    program: Callable
    abstract: Hashable | None
    lowered: jax.stages.Lowered
    attempt: Future
    weak_types: tuple[bool, ...]
    """Its trace's outputs' weak types, which its lowering's `out_info` drops (`_weak_types`)."""
    offline: bool
    taken: threading.Event = dataclasses.field(default_factory=threading.Event, compare=False)
    refused: tuple | None = None
    """The launches refused as its trace traced (`report.refusal_snapshot`), a Dew program's; None for
    another's."""
    reads: Facts = dataclasses.field(default_factory=dict)
    """The facts its trace read (`_facts.recording`), a Dew program's."""


@functools.cache
def pallas_backends_imported() -> None:
    """Import, once a process, every Pallas backend a Dew trace may lower to (`jax.experimental.pallas`'s
    `mosaic_gpu`, `tpu` and `triton`), before compile threads (`compiling`'s, `compiling.attempts`' and a
    block certifying aside) trace beside each other: each import adds its effects to JAX's global effect
    sets, which a thread tracing a `cond` iterates, so a backend imported lazily as another thread traces
    raises `RuntimeError: Set changed size during iteration`. Not at import: `import dew.config` reads none
    of them (row 5556)."""
    importlib.import_module("jax.experimental.pallas.mosaic_gpu")
    importlib.import_module("jax.experimental.pallas.tpu")
    importlib.import_module("jax.experimental.pallas.triton")


def _division_context(targeted: bool, options: jax.stages.CompilerOptions | None):
    """Only NVFP4 uses the distinction. Preserve shared traces for other recipes."""
    policy = _cache.NUMERICS.value
    if policy is None or policy.low_precision is None or policy.low_precision.recipe != "nvfp4":
        return contextlib.nullcontext()
    from dew.nn.kernels.templates.compiling import EXACT_DIVISION

    name, required = EXACT_DIVISION
    # Rounding to nearest alone does not preserve a subnormal tensor scale.
    ftz = (options or {}).get("xla_gpu_ftz", xla_flag("xla_gpu_ftz"))
    gradual = ftz is None or str(ftz).lower() in ("0", "false")
    # An explicit process mode leaves the program's own backend settings untouched.
    program = _xla_flags.backend_entries(str((options or {}).get(BACKEND_OPTIONS, "")))
    nearest = all(mode in (None, required) for mode in (backend_option(name), program.get(name)))
    return _cache.TARGETED_DIVISION(targeted and gradual and nearest)


def compiling(program: OuterProgram, *args, **kwargs) -> Compiling:
    """`program` lowered here over these arguments (arrays or shapes), its first compile begun in a daemon
    thread of its own (`compiling.attempted`: XLA's compile alone, which releases the GIL) so it compiles
    while this thread runs on. `attempting` takes it; the process's exit waits for it where it still runs,
    saying so (`dew._coordination.stop_at_exit`), so a run refused or stopped before taking it exits once the
    compile ends, never through a compile XLA's exit tears down under it."""
    from dew.nn.kernels.templates import compiling

    pallas_backends_imported()
    # Dew's program's trace beside the launches refused as it traced and the facts it read, by which its
    # begun lowering is taken (`_holds`).
    traced, refused, reads = (program._snapshot_trace(args, kwargs) if isinstance(program, OuterProgram)
                              else (program.trace(*args, **kwargs), None, {}))
    lowered = traced.lower()
    attempt: Future = Future()
    # In this thread's context: the compile's target reads it (`compiling.for_devices`).
    context = contextvars.copy_context()

    # Its compile runs inside jaxlib: the process's exit waits for it (`stop_at_exit`), so neither JAX's exit
    # cleanup nor the C runtime's exit tears XLA down under it.
    from dew._coordination import stop_at_exit

    def said() -> None:
        _log.warning("the process waits to exit for a program's compile it began beside its work, still "
                     "running")

    def attempted() -> None:
        attempt.set_running_or_notify_cancel()
        try:
            attempt.set_result(context.run(compiling.attempted, lowered, None, background=True))
        except BaseException as error:
            # Its reader raises it (`attempting`).
            attempt.set_exception(error)
        finally:
            withdraw()

    thread = threading.Thread(target=attempted, name="dew-compile-ahead", daemon=True)
    withdraw = stop_at_exit(thread, said, timeout=None)
    thread.start()
    abstract = program.abstract_of(args, kwargs) if isinstance(program, OuterProgram) else None
    offline = compiling.offline(compiling.devices_of(lowered) or ())
    return Compiling(program, abstract, lowered, attempt, _weak_types(traced), offline, refused=refused,
                     reads=reads)


_ATTEMPTING: contextvars.ContextVar[Compiling | None] = _cache.untraced(
    contextvars.ContextVar("dew_attempting", default=None))


@contextlib.contextmanager
def attempting(begun: Compiling | None) -> Iterator[None]:
    """Within the block, a program compiled through Dew's compile point whose lowering is `begun`'s takes
    its first compile from that thread (`compiling`), waiting for it there, and keeps it as one it compiled
    itself (`report.compiled`'s `first`): the same program over the same abstract inputs takes the begun
    lowering too, tracing nothing again; any other compiles as it would. None begins nothing."""
    with _records.scoped(_ATTEMPTING, begun):
        yield


class _Collection(dict[str, jax.stages.Compiled]):
    """Executables used by this pass and the subset a file can name."""

    def __init__(self):
        super().__init__()
        self.live: dict[int, jax.stages.Compiled] = {}

    def add(self, digest: str | None, executable: jax.stages.Compiled) -> None:
        self.live[id(executable)] = executable
        if digest is not None:
            self[digest] = executable


_COLLECTED: contextvars.ContextVar[_Collection | None] = _cache.untraced(
    contextvars.ContextVar("dew_collected_programs", default=None))


def shapes_of(tree, *, inferred: Sharding | None = None):
    """`tree`'s arrays or shapes as their shapes, dtypes, shardings and weak types, as a call over arrays of
    those shardings lowers (`collecting`): an uncommitted array as an unplaced shape, which jit places as it
    places the array (JAX's `pjit` lowers an uncommitted array's sharding as unspecified); a committed
    array's or a shape's device-local layout where not its devices' default (`_stated_layout`), which jit
    lowers as the array's own and its dispatcher holds the call to (a program compiled over another layout
    refuses the array, JAX's `check_array_xla_sharding_layout_match`), the default left unstated as an
    array's own."""
    def placed(leaf, layout):
        sharding = inferred if leaf.sharding is None else leaf.sharding
        return sharding if layout is None else Format(layout, sharding)

    def shaped(leaf):
        if isinstance(leaf, jax_core.AbstractToken):
            return leaf
        if not isinstance(leaf, jax.Array):
            layout = _stated_layout(leaf.format.layout, leaf.sharding, leaf.shape, leaf.dtype)
            return jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, sharding=placed(leaf, layout),
                                        weak_type=leaf.weak_type)
        if not leaf.committed:
            # Its abstract value's weak type: a key array states none of its own.
            return jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, sharding=None, weak_type=leaf.aval.weak_type)
        # A typed key array states no layout (`_signature`).
        layout = (_stated_layout(leaf.format.layout, leaf.sharding, leaf.shape, leaf.dtype)
                  if isinstance(leaf, ArrayImpl) else None)
        return jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, sharding=placed(leaf, layout),
                                    weak_type=leaf.aval.weak_type)

    return jax.tree.map(shaped, tree)


def _single_device(inputs) -> Sharding | None:
    """A call over committed single-device inputs commits its inferred results to that same device.
    The trace and lowering can omit this placement, which a later program reading the results needs."""
    placed = {leaf.sharding for leaf in jax.tree.leaves(inputs)
              if (isinstance(leaf, jax.Array) and leaf.committed)
              or (isinstance(leaf, jax.ShapeDtypeStruct) and leaf.sharding is not None)}
    if len(placed) == 1:
        sharding, = placed
        if not isinstance(sharding, NamedSharding) and sharding.num_devices == 1:
            return sharding
    return None


def _stated_layout(layout, sharding, shape, dtype):
    """`layout`, a device-local layout of an array of `shape` and `dtype` placed by `sharding`, where it is
    not those devices' default; None where it is or none is stated (`pxla.is_default_layout`'s reading, as
    JAX's dispatcher takes a default layout as unstated)."""
    if layout is None or pxla.is_default_layout(layout, sharding, jax_core.ShapedArray(shape, dtype)):
        return None
    return layout


@contextlib.contextmanager
def collecting() -> Iterator[_Collection]:
    """Within the block, a call of a program through Dew's compile point (`OuterProgram`) compiles it over
    its arguments (shapes where a caller hands `jax.ShapeDtypeStruct`) and answers with its results' shapes
    (`shapes_of`), running nothing: the yielded mapping holds each executable by its program's digest
    (`program_digest`). A run compiled ahead compiles the programs it runs on its step's results by calling
    the code that runs them as the run calls it (`dew.training.ahead.started`)."""
    collected = _Collection()
    with _records.scoped(_COLLECTED, collected):
        yield collected


_LOWERING: contextvars.ContextVar[tuple[tuple[str, ...], list[tuple[str, jax.stages.Lowered]]] | None] = (
    _cache.untraced(contextvars.ContextVar("dew_lowering_programs", default=None)))


@contextlib.contextmanager
def lowering(platforms: tuple[str, ...]) -> Iterator[list[tuple[str, jax.stages.Lowered]]]:
    """Within the block, a call of a program through Dew's compile point (`OuterProgram`) traces and lowers
    it over its arguments (shapes where a caller hands shapes) and answers with its results' shapes,
    compiling and running nothing: one whose arguments sit on an abstract mesh (devices of a target this
    host is not) lowers for `platforms`, any other for its own devices' backend. The list it yields holds
    each lowering, in the order of the calls, with its program's name (`OuterProgram.called`)."""
    lowered: list[tuple[str, jax.stages.Lowered]] = []
    with _records.scoped(_LOWERING, (platforms, lowered)):
        yield lowered


type Around = Callable[["OuterProgram", jax.stages.Compiled, tuple, dict], contextlib.AbstractContextManager]
"""What `running` runs each call's executable inside: given its program, the executable and the call's
arguments (its static ones among them), a context."""

_RUNNING: contextvars.ContextVar[tuple[Around, ...]] = _cache.untraced(
    contextvars.ContextVar("dew_running_programs", default=()))


def _ran(program: OuterProgram, executable: jax.stages.Compiled, args: tuple, kwargs: dict
         ) -> contextlib.AbstractContextManager:
    """The contexts every enclosing `running` block runs `executable` (`program`'s, for these arguments)
    inside, outermost first: each entered here, at the call, not at the caller's `with`, which leaves them;
    none outside any."""
    stack = contextlib.ExitStack()
    with stack:
        for around in _RUNNING.get():
            stack.enter_context(around(program, executable, args, kwargs))
        return stack.pop_all()


@contextlib.contextmanager
def running(around: Around) -> Iterator[None]:
    """Within the block, each executable a call through Dew's compile point runs over arrays (one its program
    keeps, compiled over shapes, taken, or compiled at the call) runs inside
    `around(program, executable, args, kwargs)`, and inside every enclosing block's, the outermost first; an
    admission refuses it by raising as it enters, and an executable fetched to be called later
    (`OuterProgram.executable`) enters as it is handed over. Nothing else of the call changes, and a call
    within `lowering`, which runs nothing, enters none."""
    with _records.scoped(_RUNNING, (*_RUNNING.get(), around)):
        yield


type Relowered = list[tuple[jax.stages.Wrapped, jax.stages.Lowered, tuple, Facts]]
"""The relowerings a spill made of a call (`OuterProgram.compiled`'s), each with the jit it traced by, the
launches refused when it traced (`report.refusal_snapshot`) and the facts its trace read
(`_facts.recording`)."""

@dataclasses.dataclass
class _Lowering:
    """A call lowered within `compiled_together`: its program, the reservation its executable is kept by
    (its call's key and the refusals it began under, `OuterProgram._reserved`) and the compile it owns there
    (`OuterProgram._kept`'s future), its lowering, its arguments, and the relowerings a spill made of it."""

    program: OuterProgram
    key: tuple[Hashable, tuple]
    pending: Future[_Kept]
    lowered: jax.stages.Lowered
    args: tuple
    kwargs: dict
    refused: tuple
    """The launches refused as its lowering traced (`report.refusal_snapshot`)."""
    reads: Facts
    """The facts its lowering's trace read (`_facts.recording`)."""
    relowered: Relowered = dataclasses.field(default_factory=list)
    kept_from: list[jax.stages.Lowered] = dataclasses.field(default_factory=list)
    """The lowering its compile kept (`report.compiled`'s `kept_from`)."""
    ahead: Callable[[], jax.stages.Compiled] | None = None


_TOGETHER: contextvars.ContextVar[dict[tuple[int, Hashable], _Lowering] | None] = _cache.untraced(
    contextvars.ContextVar("dew_programs_compiled_together", default=None))


class CompiledCall(NamedTuple):
    """One warmed invocation, with the objects its neighbouring calls receive as inputs."""
    executable: jax.stages.Compiled
    inputs: tuple
    outputs: object


_REQUESTED: contextvars.ContextVar[list[Callable[[], CompiledCall]] | None] = _cache.untraced(
    contextvars.ContextVar("dew_request_executables", default=None))


def calls_staged() -> int:
    """Number of calls so far in the current measured pass, for separating alternative branches."""
    return len(_REQUESTED.get() or ())


def compiled_passes[Output](passes: Sequence[Callable[[], Output]], *,
                            publishing: Callable = contextlib.nullcontext) -> list[list[CompiledCall]]:
    """Warm several passes as one batch. Resolve each call in order only once this batch has
    published every lowering, using the ordinary dispatch lookup for cached and shared programs."""
    if compiling_together():
        raise ValueError("a measured pass must own its compilation block to read its executables")
    pending: list[list[Callable[[], CompiledCall]]] = []
    with _batched(publishing):
        for warm in passes:
            pending.append([])
            with _records.scoped(_REQUESTED, pending[-1]):
                warm()
    return [[resolve() for resolve in calls] for calls in pending]


@contextlib.contextmanager
def compiled_together() -> Iterator[None]:
    """Lower unique shapes on the calling thread and compile them in parallel at block exit.
    Nested blocks share their enclosing batch. A concurrent owner supplies traced output shapes
    without waiting. Only a batch that compiles successfully publishes its owned reservations."""
    if _TOGETHER.get() is not None:
        yield
        return
    with _batched(contextlib.nullcontext):
        yield


@contextlib.contextmanager
def _batched(publishing: Callable) -> Iterator[None]:
    """Keep all owned reservations pending until compilation, loads and any pool vote succeed.
    Foreign reservations stay with their owners, and are only read once our own are published."""
    from dew.nn.kernels.templates import report

    lowerings: dict[tuple[int, Hashable], _Lowering] = {}
    try:
        with _records.scoped(_TOGETHER, lowerings), publishing():
            yield
        with publishing():
            held = [call for call in lowerings.values() if call.ahead is None]
            executables = report.compiled_at_once([
                (call.lowered, None, functools.partial(call.program._relowered, call.args, call.kwargs,
                                                       call.relowered))
                for call in held], [call.kept_from for call in held])
            for call in lowerings.values():
                if call.ahead is not None:
                    executables.append(call.ahead())
                    held.append(call)
    except BaseException as failure:
        for call in lowerings.values():
            call.program._released(call.key, call.pending, failure)
        raise
    for call, executable in zip(held, executables, strict=True):
        settled = _accepted(call.kept_from, call.lowered, call.relowered, call.refused, call.reads)
        call.program._settle(call.key, call.pending, executable, settled, call.args, call.kwargs)
    # Heard once every compile is settled, so a listener that raises leaves no call waiting.
    for call, executable in zip(held, executables, strict=True):
        if call.ahead is None:
            _heard(call.program, call.kept_from[-1] if call.kept_from else call.lowered, executable)


def compiling_together() -> bool:
    """Whether calls here compile as a block ends (`compiled_together`), none before: one open in this
    context, its own or the one a thread's copied context carries."""
    return _TOGETHER.get() is not None

@dataclasses.dataclass
class _Kept:
    """An executable a program keeps (`OuterProgram._kept`) with what it was kept by: the facts its trace read
    (`reads`), the refusals it was last found to hold under (`under`, `report.refusal_snapshot`), the compile
    that settled it (`reserved`, `OuterProgram._compiles`), whose bound lets it go, and, compiled within
    `collecting`, the digest a collection holds it by and its outputs' weak types as its trace gave them.
    Every compile's future answers with one (`_reserved`), so its facts go wherever it does."""

    executable: jax.stages.Compiled
    reads: Facts
    under: tuple
    reserved: tuple[Hashable, tuple]
    outputs: object
    """The lowering's output tree before partitioning. A compiled executable states even an
    uncommitted output's physical device, which would change the next call's input signature."""
    digest: str | None = None
    weak_types: tuple[bool, ...] = ()
    others: Facts = dataclasses.field(init=False, repr=False)
    """The facts of `reads` but the refusals' (`_apart`), which a call under the refusals it was found
    holding under asks again (`_holding`)."""

    def __post_init__(self):
        self.others = _apart(self.reads)[1]


def _apart(reads: Facts) -> tuple[Facts, Facts]:
    """`reads` as the refusals of the launches a trace read (`report.refusals_of`) and every other fact."""
    from dew.nn.kernels.templates import report

    refused = _facts.of(report.refusals_of, reads)
    return refused, {key: fact for key, fact in reads.items() if key not in refused}


def _holds(reads: Facts, refusals: tuple) -> bool:
    """Whether a program whose trace read `reads` runs a call under `refusals` (a `report.refusal_snapshot`):
    the refusals of each launch it read (`report.refusals_of`) are those `refusals` hold, asked of the
    snapshot itself (`report.reading`), never of the registry a compile adds to as it is judged; and every
    other fact it read answers now as it did (`_facts.still`). Of an executable, a begun compile or a program
    compiled over shapes of it: a refusal of another launch compiles none of it again; any other fact that
    moved compiles it again."""
    from dew.nn.kernels.templates import report

    refused, others = _apart(reads)
    with report.reading(refusals):
        if not _facts.still(refused):
            return False
    return _facts.still(others)


def _holding(kept: Sequence[_Kept], refusals: tuple) -> _Kept | None:
    """The one of `kept`, a key's, that a call under `refusals` (`report.refusal_snapshot`) runs: one found
    to hold under them whose other facts answer still (`_Kept.others`), else one its trace's facts hold
    under them (`_holds`), found so from here on; None where none does. A key keeps one a refusal scope its
    calls ran in, so two scopes in turn compile none again. Asked outside the program's lock, whose fact
    readers may call the program."""
    for each in kept:
        if each.under == refusals and _facts.still(each.others):
            return each
    for each in kept:
        if _holds(each.reads, refusals):
            each.under = refusals
            return each
    return None


@dataclasses.dataclass(frozen=True)
class _Shapes:
    """An abstract call signature shared by a warm-up over shapes and its live calls. A collection
    also needs the executable's digest and weak types, which only its own compiles record."""

    abstract: Hashable
    collected: bool = False


class _Resettled(Exception):
    """A compile reserved under one key kept under another (`OuterProgram._settle`): the key of the refusals
    its kept program traced under, which its waiters, joined on the reservation's, look past."""


class _Accepted(NamedTuple):
    fresh: jax.stages.Wrapped | None
    refused: tuple
    reads: Facts
    outputs: object


def _visible_outputs(stage: jax.stages.Lowered | jax.stages.Compiled):
    """Keep tokens as abstract tokens and exclude buffers written back to references.
    JAX's stage.out_info assumes that every result, including a token, has an array shape."""
    if isinstance(stage, jax.stages.Lowered):
        args = stage._lowering.compile_args
        avals, mutation = args["global_out_avals"], args.get("mut")
        formats = (Format(None if isinstance(layout, AutoLayoutSingleton) else layout,
                          None if isinstance(sharding, UnspecifiedValue) else sharding)
                   for layout, sharding in zip(args["out_layouts"], args["out_shardings"], strict=True))
    else:
        executable = stage._executable
        if not isinstance(executable, pxla.MeshExecutable):
            return stage.out_info
        avals, mutation = executable.out_avals, executable._mut
        formats = iter(stage._output_formats_flat)
    outputs = [jax.ShapeDtypeStruct(aval.shape, aval.dtype, sharding=placement)
               if isinstance(aval, jax_core.ShapedArray) else aval
               for aval, placement in zip(avals, formats, strict=True)]
    return stage.out_tree.unflatten(outputs if mutation is None else _ordinary(outputs, mutation))


def _ordinary(leaves, mutation):
    return [leaf for leaf, slot in zip(leaves, mutation.out_mut, strict=True) if slot is None]


def compiled_output_shapes(step: jax.stages.Compiled):
    """Preserve layout and weak typing for consumers of a step, including after Ref discharge."""
    executable = step._executable
    if not isinstance(executable, pxla.MeshExecutable):
        raise ValueError("an ahead step needs a JAX mesh executable to determine its result types")
    avals = executable.out_avals
    if executable._mut is not None:
        avals = _ordinary(avals, executable._mut)
    return _outputs(_visible_outputs(step), _weak_types_of(avals))


def _accepted(kept_from: list[jax.stages.Lowered], lowered: jax.stages.Lowered, relowered: Relowered,
              refused: tuple, reads: Facts) -> _Accepted:
    """The jit, refusals and facts read of the lowering a compile kept (`kept_from`'s, else `lowered`): a
    relowering's, or None, `refused` and `reads`, those `lowered` traced under and read, where it kept
    `lowered` (a relowering it discarded is no program it runs)."""
    accepted = kept_from[-1] if kept_from else lowered
    for fresh, relowering, under, read in relowered:
        if relowering is accepted:
            return _Accepted(fresh, under, read, _visible_outputs(accepted))
    return _Accepted(None, refused, reads, _visible_outputs(lowered))


_PASSING: contextvars.ContextVar[bool] = contextvars.ContextVar("outer_program_passing", default=False)
"""Whether an `OuterProgram`'s trace, which the algebra pass reads whole, encloses the current call."""


def release() -> None:
    """Drop every live program's compiled executables (`OuterProgram.released`), what else keeps a lowering
    whose live module keys JAX's loaded executable of it (`held_until_release`), and the programs `program`
    made: XLA:CPU maps each executable's code into the process, and a program keeps up to
    `OuterProgram.CACHED` of them while it lives, past `jax.clear_caches`. Frees the mappings of a process
    that compiles on and on; each program compiles again at its next call. No executable is held past its
    owner: a later trainer of the process reads its step back from the persistent compilation cache."""
    # Snapshot under the lock, each holder asked outside it: a holder registers under its own lock
    # (`candidate_for` takes `_HOLDERS_LOCK` within `_KEEPING`), so asking it within ours inverts that order.
    with _HOLDERS_LOCK:
        holders = list(_HOLDERS)
    for holder in holders:
        holder.released()
    _program.cache_clear()


class OuterProgram:
    """`function` jitted (`jax.jit`, under `arguments`), every compile read through the kernel templates'
    reports (`dew.nn.kernels.templates.report.compiled`): where a launch's kernel spills, its config is
    refused and the function traced afresh (a new jit of a new callable, past JAX's trace cache) and
    compiled again, the launch's derivation taking the next config. Called as its jit is, it runs the
    executable `CACHED` latest compiled under what jit keys its own on (`key_of`: static arguments, the
    others' structure, shapes, dtypes and placements, the trace context); `lower` and `trace` are its
    jit's. Called within another trace, it is its jit, which the enclosing program compiles as its own."""

    CACHED: ClassVar[int] = 4096
    """The compiles a program keeps, in flight or settled, the least recently used let go first, so its cache
    is bounded as jit's is (row 3326)."""

    def __init__(self, function: Callable, **arguments):
        self.function, self.arguments = function, arguments
        # Its jits, each by the abstract key of the one call its trace was validated for (`abstract_of`: its
        # shapes, trace context and the refusals it read), the most recent `JITS_HELD` (`_held_jit`).
        self._jits: collections.OrderedDict[Hashable, jax.stages.Wrapped] = collections.OrderedDict()
        # Facts each program its jits traced read, by the program's jaxpr, the one JAX's trace cache answers
        # a later trace by the jit with (`_stable_trace`): held once its trace returns, so a trace
        # answered by a program whose facts are not held (another thread's, between JAX's cache taking it and
        # its trace returning) is no program a call takes.
        self._programs: weakref.WeakKeyDictionary[jax_core.Jaxpr, Facts] = weakref.WeakKeyDictionary()
        # Its jits within another trace and under an eager transformation, one each (`_held_call`), which
        # every layer calling it shares: one program, lowered once.
        self._nested_jits: dict[Hashable, jax.stages.Wrapped] = {}
        # The static positions and names as jit resolves them, the ones given and those it infers.
        numbers, names = arguments.get("static_argnums"), arguments.get("static_argnames")
        signature = api_util.fun_signature(function)
        if signature is not None:
            numbers, names = api_util.infer_argnums_and_argnames(signature, numbers, names)
        self.numbers, self.names = _given_tuple(numbers), frozenset(_given_tuple(names))
        # Every compile, in flight or settled, by its call's key and the refusals it began under
        # (`_reserved`), its future answering with what it kept (`_Kept`), the least recently used first and
        # at most `CACHED` (`_bounded`).
        self._compiles: collections.OrderedDict[tuple[Hashable, tuple], Future[_Kept]] = (
            collections.OrderedDict())
        # What each call's key runs, read without the lock: a call of a signature compiled before costs its
        # key and a lookup (row 3326) and, where a refusal moved the registry since, the refusals its trace
        # read (`_holding`). Live and warmed calls share one reservation per abstract signature. Each
        # live call keeps its own fast dispatch key as an alias (`_resolved`).
        self._kept: dict[Hashable, tuple[_Kept, ...]] = {}
        self._compiling = threading.Lock()
        held_until_release(self)

    def released(self) -> None:
        """Drop every executable it keeps (`release`), each compiled again at its next call."""
        with self._compiling:
            self._compiles.clear()
            self._kept.clear()

    def _jitted(self) -> jax.stages.Wrapped:
        """Its jit, of a callable of its own, past JAX's trace cache (a relowering's, `compiled`)."""
        return jax.jit(_fresh(self.function), **self.arguments)

    JITS_HELD = 8
    """The jits it holds, each the one call's it was validated for (`_validated`), the least recently taken
    let go past it."""

    def _held_jit(self, key: Hashable) -> jax.stages.Wrapped | None:
        """The jit whose trace was validated for the call of abstract key `key` (`_validated`), None where
        none was: read, never claimed, so a call at another key traces by a jit of its own and a held jit
        only answers its own call, from JAX's trace cache (traced at a new shape it would cache the program
        another thread's refusal made)."""
        with self._compiling:
            held = self._jits.get(key)
            if held is not None:
                self._jits.move_to_end(key)
            return held

    def _held_key(self, args: tuple, kwargs: dict) -> Hashable | None:
        """The key a jit is held by for a call of `args` and `kwargs` (`abstract_of`); None for a call within
        another trace: its trace is the enclosing one's, whose key it cannot read (its values tracers, and
        JAX's concrete mesh refused within it). A refusal is none of it: a trace its cache answers is taken
        where its program's facts hold (`_programs`)."""
        if not jax_core.trace_state_clean():
            return None
        return self.abstract_of(args, kwargs)

    def _validated(self, key: Hashable, made: jax.stages.Wrapped) -> None:
        """`made`, a jit whose trace of the call of `key` read its refusals alone, the one that call takes
        from here on, where none is yet; the most recent `JITS_HELD` held."""
        with self._compiling:
            self._jits.setdefault(key, made)
            self._jits.move_to_end(key)
            while len(self._jits) > self.JITS_HELD:
                self._jits.popitem(last=False)

    def _invalidated(self, key: Hashable, held: jax.stages.Wrapped) -> None:
        """`held`, the jit validated for `key`, let go where a trace by it read other refusals (JAX's trace
        cache dropped its program and its trace raced, or its settle retraced past one)."""
        with self._compiling:
            if self._jits.get(key) is held:
                del self._jits[key]

    def _traced(self, held: tuple[jax.stages.Wrapped, tuple], args: tuple, kwargs: dict, *, frozen: bool
                ) -> tuple[jax.stages.Traced, tuple[jax.stages.Wrapped, tuple], jax_core.Jaxpr] | (
                    ReadingRefused):
        """Its trace of a call by `held`'s jit, its program the algebra pass's (`algebra.rewritten_program`):
        its trace, lowering, executable and every relowering read one program, lowered as jit traced it or,
        rule-changed, from its rewritten program, never retraced (`program.traced_as`). Its switch is in JAX's
        trace context, so a held program traces afresh as it changes; a program it calls is part of it, read
        whole (`_nested`). Within a block certifying aside, an outermost program's launches settle before it
        lowers, retraced past a refused config by its own jit, past JAX's trace cache (`report.settled_trace`;
        `_jitted`), so it lowers once; a nested one settles nothing mid-trace. Beside it, its jit, its refused
        launches (`report.refusals_held`) and the pre-pass program JAX's cache returns (`_stable_trace`).
        Each trace reads only those refusals and its own (`report.reading`), never another thread's, so a
        jit's cache keeps the program they make; a held jit (`frozen`) reads `held`'s, none of its own, its
        cache only its key's: one its trace records ends it, taking nothing (`report.ReadingRefused`)."""
        from dew.nn.kernels.templates import report

        outermost = not _PASSING.get()
        token = _PASSING.set(True)
        made, reads = held, list[report.Reading]()

        def traced_by(by: tuple[jax.stages.Wrapped, tuple], *, frozen: bool) -> jax.stages.Traced:
            with report.reading(by[1], frozen=frozen) as read:
                reads.append(read)
                return by[0].trace(*args, **kwargs)

        def retraced() -> jax.stages.Traced:
            nonlocal made
            made = (self._jitted(), report.refusal_snapshot())
            return traced_by(made, frozen=False)

        try:
            trace = functools.partial(traced_by, held, frozen=frozen)
            traced = report.settled_trace(trace, retraced) if outermost else trace()
            if (after := report.refusals_held(made[1], reads[-1], traced.jaxpr)) is not None:
                made = (made[0], after)
            rewritten = algebra.rewritten_program(traced.jaxpr)
            if rewritten is traced.jaxpr:
                return traced, made, traced.jaxpr
            return algebra.program.traced_as(traced, rewritten), made, traced.jaxpr
        except report.ReadingRefused as refused:
            # Its own freeze's alone: an enclosing held jit's, which this trace's reading inherits, is that
            # trace's to retrace past, its snapshot one this trace's retrying never moves.
            if not frozen:
                raise
            return refused
        finally:
            _PASSING.reset(token)

    @functools.cached_property
    def _rewriting(self) -> Callable:
        """The function rewritten as it traces (`algebra.rewritten`): where no trace of it is read first, the
        pass reads the program it makes there."""
        @functools.wraps(self.function)
        def traced(*args, **kwargs):
            return algebra.rewritten(self.function, static_argnums=self.numbers,
                                     static_argnames=tuple(self.names), kernels=True)(*args, **kwargs)
        return traced

    def _eager(self) -> jax.stages.Wrapped:
        """A jit of it called under an eager transformation, which traces it where no trace of it can be read
        first: the function rewritten as it traces (`_rewriting`), one program as its compiles'."""
        return jax.jit(_fresh(self._rewriting), **self.arguments)

    def _nested(self, whole: bool) -> jax.stages.Wrapped:
        """A jit of it within another trace, compiling under the enclosing program's options (JAX takes
        compiler options on the outermost jit alone): as written where the pass reads the enclosing program
        whole (`_PASSING`; `_traced` one of these); rewritten as it traces where it does not, so a
        transformation outside it reads the pass's program, templates' derivatives among it (row 3450)."""
        arguments = {name: value for name, value in self.arguments.items() if name != "compiler_options"}
        return jax.jit(_fresh(self.function if whole else self._rewriting), **arguments)

    def _held_call(self, mode: Hashable, made: Callable[[], jax.stages.Wrapped], args: tuple, kwargs: dict):
        """A call within another trace or under an eager transformation by the jit it holds for `mode`
        (`made`'s, `_nested_jits`), so every call alike shares one program. Its trace is taken first, its
        facts by the program it made (`_programs`): those it read recorded into the recordings open where its
        function ran, a cache-answered trace's read again; the call binds that program (`_bound`), never its
        jit's cache looked up again, which a concurrent trace at its signature may have answered otherwise
        between. A cached program whose facts are not held, answer otherwise now, or were another signature's
        (row 12296) answers no call: the call runs a jit of its own, the held one let go. A trace that ran is
        taken as it ran: a fact it read under a context of its own answers otherwise outside it."""
        with self._compiling:
            held = self._nested_jits.get(mode)
            if held is None:
                held = self._nested_jits[mode] = made()
        traced, reads = _read_by(lambda: held.trace(*args, **kwargs))
        program = traced.jaxpr
        if reads is None:
            with self._compiling:
                reads = self._programs.get(program)
            if reads is None or not _facts.still(reads):
                with self._compiling:
                    if self._nested_jits.get(mode) is held:
                        self._nested_jits[mode] = made()
                return made()(*args, **kwargs)
            _facts.replay(reads)
        else:
            with self._compiling:
                self._programs[program] = reads
        return self._bound(traced, args, kwargs)

    def _bound(self, traced: jax.stages.Traced, args: tuple, kwargs: dict):
        """`traced`'s program called at `args` and `kwargs` in the trace around it, bound as its jit's call
        binds it (`Traced.call`), at its dynamic arguments alone, a static position counted from the end as
        jit counts it."""
        static = {at + len(args) if at < 0 else at for at in self.numbers}
        dynamic = tuple(arg for at, arg in enumerate(args) if at not in static)
        named = {name: value for name, value in kwargs.items() if name not in self.names}
        return traced.call(*dynamic, **named)

    def __call__(self, *args, **kwargs):
        from dew.nn.kernels.templates import report

        # Within a staging trace the enclosing program compiles this one as part of its own, under its
        # own options (`_nested`); under an eager transformation alone, or `jax.disable_jit`, its jit
        # compiles itself with its options, or runs the function as Python.
        if jax_config.disable_jit.value:
            # Its function run as Python, every fact it reads read as it runs: as written where the pass reads
            # an enclosing program whole, else rewritten (`_nested`, `_eager`).
            return (self.function if staged() and _PASSING.get() else self._rewriting)(*args, **kwargs)
        if staged():
            whole = _PASSING.get()
            return self._held_call(("nested", whole), lambda: self._nested(whole), args, kwargs)
        if not jax_core.trace_state_clean():
            return self._held_call(("eager",), self._eager, args, kwargs)
        if (lowering := _LOWERING.get()) is not None:
            platforms, lowerings = lowering
            traced = self.trace(*args, **kwargs)
            # Its platforms named where a leaf sits on an abstract mesh, a target's devices this process holds
            # none of.
            abstract = any(isinstance(getattr(leaf, "sharding", None), NamedSharding)
                           and isinstance(leaf.sharding.mesh, AbstractMesh)
                           for leaf in jax.tree.leaves((args, kwargs)))
            lowered = traced.lower(lowering_platforms=platforms if abstract else None)
            lowerings.append((self.called, lowered))
            return _outputs(_visible_outputs(lowered), _weak_types(traced))
        # The launches refused, read once a call: the executable it runs is found holding under one snapshot.
        refusals = report.refusal_snapshot()
        if (collected := _COLLECTED.get()) is not None:
            shapes = _Shapes(self.abstract_of(args, kwargs), collected=True)
            # Compiled once over these shapes: a later pass over them takes the one kept where its trace's
            # facts hold (`_holding`), and its collection records it as the compile recorded it in the first.
            kept = _holding(self._kept.get(shapes, ()), refusals)
            if kept is None:
                executable, digest, weak_types, accepted = self._compiled_digested(*args, **kwargs)
                kept = _Kept(executable, accepted.reads, accepted.refused, (shapes, accepted.refused),
                             accepted.outputs, digest, weak_types)
                settled: Future[_Kept] = Future()
                settled.set_result(kept)
                with self._compiling:
                    self._compiles[kept.reserved] = settled
                    self._kept_under(shapes, kept)
                    self._bounded()
            _facts.replay(kept.reads)
            executable = kept.executable
            collected.add(kept.digest, executable)
            # Each result with the weak type its compile's own trace gave it, never a trace again:
            # a trace after a settle's own misses JAX's cache.
            return _outputs(_visible_outputs(executable), kept.weak_types)
        if (together := _TOGETHER.get()) is not None:
            abstract, dynamic, named = self._keyed(args, kwargs, _abstract_signature)
            outputs, pending = self._together(together, (_Shapes(abstract), refusals), args, kwargs)
            inferred = None if self.arguments.get("out_shardings") is not None else _single_device(
                (dynamic, named))
            values = shapes_of(outputs, inferred=inferred)
            if (requested := _REQUESTED.get()) is not None:
                context = contextvars.copy_context()
                context.run(_TOGETHER.set, None)
                context.run(_REQUESTED.set, None)

                def resolved():
                    try:
                        executable = pending.result().executable
                    except _Resettled:
                        executable = context.run(self.resolved, *args, **kwargs)[0]
                    return CompiledCall(executable, (dynamic, named), values)

                requested.append(resolved)
            return values
        key, dynamic, named = self.key_of(args, kwargs)
        return self.invoked(self._resolved(key, args, kwargs, refusals), args, kwargs, *dynamic, **named)

    def resolved(self, *args, **kwargs) -> tuple[jax.stages.Compiled, tuple, dict]:
        """The executable a call with these arguments runs and its operands, its dynamic arguments
        (`key_of`), both what an ordinary call takes (`_resolved`): a caller running it on its own
        (`invoked`, `dew.telemetry.benchmark`) runs the program a call would, one a compile within
        `collecting` kept (row 14273: fetched by its key alone, it compiles again)."""
        from dew.nn.kernels.templates import report

        refusals = report.refusal_snapshot()
        key, dynamic, named = self.key_of(args, kwargs)
        return self._resolved(key, args, kwargs, refusals), dynamic, named

    def _resolved(self, key: Hashable, args: tuple, kwargs: dict, refusals: tuple) -> jax.stages.Compiled:
        """The executable a call runs. On a dispatch miss join its shape's compilation, whichever
        caller reserved it first. The executable and its dispatch aliases share one lifetime."""
        kept = _holding(self._kept.get(key, ()), refusals)
        if kept is None:
            abstract = self.abstract_of(args, kwargs)
            shapes = _Shapes(abstract)
            kept = (_holding(self._kept.get(_Shapes(abstract, collected=True), ()), refusals)
                    or _holding(self._kept.get(shapes, ()), refusals)
                    or self._kept_for(shapes, args, kwargs, refusals))
            with self._compiling:
                if kept in self._kept.get(kept.reserved[0], ()):
                    self._compiles.move_to_end(kept.reserved)
                    self._kept_under(key, kept)
                    self._bounded()
        _facts.replay(kept.reads)
        return kept.executable

    def _bounded(self) -> None:
        """Hold no more than `CACHED` compiles, the least recently used let go first with what they kept
        (`_let_go`), and no more than twice as many keys reaching them: a handed program reached under many
        keys holds no index without bound. Called with `_compiling` held."""
        while len(self._compiles) > self.CACHED:
            self._let_go(self._compiles.popitem(last=False)[0])
        while len(self._kept) > 2 * self.CACHED:
            self._kept.pop(next(iter(self._kept)))

    def _let_go(self, reserved: tuple[Hashable, tuple]) -> None:
        """Let go of what the compile `reserved` kept (`_Kept.reserved`), under every key reaching it. Called
        with `_compiling` held."""
        for key in [key for key, kept in self._kept.items()
                    if any(each.reserved == reserved for each in kept)]:
            left = tuple(each for each in self._kept[key] if each.reserved != reserved)
            if left:
                self._kept[key] = left
            else:
                del self._kept[key]

    def _kept_under(self, key: Hashable, kept: _Kept) -> None:
        """Keep `kept` under `key` (`_kept`), first, past any it replaces (its executable's or its
        compile's). Called with `_compiling` held."""
        self._kept[key] = (kept, *(each for each in self._kept.get(key, ()) if each.executable is not
                                   kept.executable and each.reserved != kept.reserved))

    @property
    def options(self) -> jax.stages.CompilerOptions | None:
        """The XLA options every compile of the program takes (`jax.jit`'s `compiler_options`), part of the
        fingerprint an executable is handed by (`program_digest`)."""
        return self.arguments.get("compiler_options")

    @property
    def called(self) -> str:
        """The program's function by its module and name, a callable object's by its class's: what a record
        of its compiles names it by."""
        function = self.function
        named = (function if isinstance(function, types.FunctionType | types.MethodType | type)
                 else type(function))
        return f"{named.__module__}.{named.__qualname__}"

    def executable(self, *args, **kwargs) -> jax.stages.Compiled:
        """The executable a call with these arguments runs (`resolved`), compiled at the first: called with
        the dynamic arguments alone, building no dispatch key, each call within the contexts of the
        `running` blocks it runs in (`ran`)."""
        return self.resolved(*args, **kwargs)[0]

    def invoked(self, executable: jax.stages.Compiled, args: tuple, kwargs: dict, /, *dynamic, **named):
        """Call `executable`, fetched for these arguments (`executable`), on `dynamic` and `named` inside
        every enclosing `running` block's contexts, entered here as a call through the program enters them;
        its first run taken as run once it completes (`dew.communicators.called`): the one call of a fetched
        executable."""
        with _ran(self, executable, args, kwargs):
            return communicators.called(executable, lambda: executable(*dynamic, **named))

    def _reserved(self, key: tuple[Hashable, tuple]) -> tuple[Future[_Kept], bool]:
        """Reserve a compile once. Existing callers share its future until release or invalidation."""
        while True:
            with self._compiling:
                pending = self._compiles.get(key)
                if pending is None:
                    pending = self._compiles[key] = Future()
                    # One bound over every compile it keeps (`_bounded`): this one, the most recently used,
                    # is never the one it lets go.
                    self._bounded()
                    return pending, True
                self._compiles.move_to_end(key)
            if not (pending.done() and pending.exception() is None) or _holds(pending.result().reads, key[1]):
                return pending, False
            with self._compiling:
                if self._compiles.get(key) is pending:
                    self._compiles.pop(key)
                    self._let_go(key)

    def _kept_for(self, key: Hashable, args: tuple, kwargs: dict, refusals: tuple) -> _Kept:
        """What a call of `key` under `refusals` runs, compiled where nothing is (`compiled`), by the caller
        owning its reservation (`_reserved`, of the key and the refusals)."""
        from dew.nn.kernels.templates import report

        reserved = (key, refusals)
        pending, owner = self._reserved(reserved)
        if owner:
            try:
                executable, _, weak_types, settled = self._compiled_digested(*args, **kwargs)
            except BaseException as error:
                self._released(reserved, pending, error)
            else:
                return self._settle(reserved, pending, executable, settled, args, kwargs, weak_types)
        try:
            kept = pending.result()
        except _Resettled:
            # Kept under other refusals than this call's (`_settle`): looked up, or compiled, under its own.
            return self._kept_for(key, args, kwargs, report.refusal_snapshot())
        # Another caller's compile, settled where a fact its trace read may answer otherwise now: taken where
        # it holds, else compiled again (`_reserved` lets it go).
        return kept if _holds(kept.reads, refusals) else self._kept_for(key, args, kwargs, refusals)

    def _lowered_aside(self, args: tuple, kwargs: dict, relowered: Relowered, *, targeted: bool = True
                       ) -> tuple[jax.stages.Lowered, tuple[bool, ...], tuple, Facts]:
        """The call's program lowered, its launches certified aside while it traces
        (`report.certifying_aside`), and lowered afresh (`_relowered`) while it launches a refused config
        (`report.refused_in`), each refused launch's derivation stepping past its config to certify the next:
        its own certifications' refusals or another caller's committed after its trace took the config
        (row 8603). A relowering launching a refused config again (a derivation reading no refusal, a pin's)
        is its compile's to read (`report.settled`). Beside it, its outputs' weak types, the launches refused
        as its program traced and the facts it read (its last relowering's, else its trace's)."""
        from dew.nn.kernels.templates import report

        traces: list[tuple[jax.stages.Traced, tuple, Facts]] = []

        def lowered() -> jax.stages.Lowered:
            traces.append(self._snapshot_trace(args, kwargs, targeted=targeted))
            return traces[-1][0].lower()

        retry = functools.partial(self._relowered, args, kwargs, relowered, targeted=targeted)
        program = report.lowered_aside(lowered, retry, lambda lowered: lowered)
        # Its outputs' weak types, its first trace's: a relowering steps a launch's config, which changes
        # no output. Its refusals and facts the program's own: a relowering's, else its trace's.
        under, reads = next(((refused, reads) for _, relowering, refused, reads in relowered
                             if relowering is program), traces[-1][1:])
        return program, _weak_types(traces[0][0]), under, reads

    def _relowered(self, args: tuple, kwargs: dict, relowered: Relowered, *,
                   targeted: bool = True) -> jax.stages.Lowered:
        """A call's program traced afresh past a spill's refused config (`report.compiled`'s `relower`), on
        the thread that keeps it, each relowering with its jit and the launches refused as it traced kept in
        `relowered`."""
        with _division_context(targeted, self.options):
            traced, refused, fresh, reads = self._stable_trace(args, kwargs, fresh=True)
        relowering = traced.lower()
        relowered.append((fresh, relowering, refused, reads))
        return relowering

    def _together(self, together: dict[tuple[int, Hashable], _Lowering], key: tuple[Hashable, tuple],
                  args: tuple, kwargs: dict):
        """Keep at most one lowering per reservation. Recheck facts on a cached or repeated call.
        Return both the inferred results and the reservation that will answer it."""
        if (lowering := together.get((id(self), key))) is not None:
            if _holds(lowering.reads, key[1]):
                _facts.replay(lowering.reads)
                return _visible_outputs(lowering.lowered), lowering.pending
            # A fact its lowering's trace read answers otherwise now: the call lowered afresh, the lowering
            # the block compiles under its reservation.
            traced, refused, reads = self._snapshot_trace(args, kwargs)
            lowered = traced.lower()
            together[id(self), key] = dataclasses.replace(
                lowering, lowered=lowered, args=args, kwargs=kwargs, refused=refused, reads=reads,
                relowered=[], kept_from=[], ahead=None)
            return _visible_outputs(lowered), lowering.pending
        pending, owner = self._reserved(key)
        if not owner:
            # Another's compile, done or not: its shapes as the call traces, none waited for; a done one's
            # where its trace's facts hold (`_holds`), read again.
            if pending.done() and pending.exception() is None and _holds((kept := pending.result()).reads,
                                                                          key[1]):
                _facts.replay(kept.reads)
                return kept.outputs, pending
            return self.trace(*args, **kwargs).out_info, pending
        try:
            traced, refused, reads = self._snapshot_trace(args, kwargs)
            lowered = traced.lower()
            outputs = _visible_outputs(lowered)
        except BaseException as failure:
            self._released(key, pending, failure)
            raise
        # A program compiled ahead or kept for this target runs as it was compiled (`taking`).
        call = _Lowering(self, key, pending, lowered, args, kwargs, refused, reads)
        together[id(self), key] = call
        call.ahead = taken(lowered, self.options)
        return outputs, pending

    def _settle(self, reserved: tuple[Hashable, tuple], pending: Future[_Kept],
                executable: jax.stages.Compiled, settled: _Accepted,
                args: tuple, kwargs: dict, weak_types: tuple[bool, ...] = ()) -> _Kept:
        """Publish only under the refusal snapshot and facts of the lowering the compiler accepted.
        If its snapshot changed, tell waiters to resolve in their own context. Later calls replay
        the accepted trace's facts."""
        fresh, refused, reads, outputs = settled
        if fresh is not None and (held := self._held_key(args, kwargs)) is not None:
            self._validated(held, fresh)
        key = reserved[0]
        accepted = (key, refused)
        kept = _Kept(executable, reads, refused, accepted, outputs, weak_types=weak_types)
        with self._compiling:
            # Release can retire this reservation while XLA is running. Finish for its waiters
            # without publishing over a subsequent compile of the same signature.
            owns = self._compiles.get(reserved) is pending
            if owns and accepted != reserved:
                del self._compiles[reserved]
                owns = accepted not in self._compiles
                if owns:
                    answered: Future[_Kept] = Future()
                    answered.set_result(kept)
                    self._compiles[accepted] = answered
            if owns:
                self._kept_under(key, kept)
                self._bounded()
        # Its waiters, joined on its reservation, once it is kept where it is: given it where it is kept
        # under its refusals, else sent to look up or compile under their own (`_Resettled`), so none is
        # given a program traced past refusals its scope holds none of.
        if accepted == reserved:
            pending.set_result(kept)
        else:
            pending.set_exception(_Resettled(accepted))
        return kept

    def keeps(self) -> bool:
        """Whether it keeps an executable a call over arrays runs: none before its first call and once
        released (`released`). It says that one is kept, not that it is the one a call over given arguments
        runs: a caller reads it of a program called over one shape alone (a kept start's,
        `dew.training.distributed.start_compiling`)."""
        with self._compiling:
            return any(self._kept.values())

    def guided(self, executable: jax.stages.Compiled, replacement: jax.stages.Compiled) -> None:
        """`executable`, one this program holds, replaced by `replacement`, its compile again guided by a
        profile of its runs (AutoPGLE's, `dew.training.planning.guided_compile`), wherever the program holds
        it (kept, ready to run, or compiled over shapes) under the same key: its calls run the guided one
        from here on. A replacement of other inputs' or outputs' types, placements or layouts, leaf by leaf,
        is refused, as a guided compile is the same program. A collection (`collecting`) holding `executable`
        by its digest keeps it."""
        # Their leaves: a tree's static data may hold a closure each trace makes anew,
        # the same function of another object.
        def stated(compiled):
            outputs = _visible_outputs(compiled)
            return {name: jax.tree.leaves(tree) for name, tree in (
                ("inputs", compiled.in_avals), ("input formats", compiled.input_formats),
                ("outputs", outputs),
                ("output formats", [leaf.format for leaf in jax.tree.leaves(outputs)
                                    if isinstance(leaf, jax.ShapeDtypeStruct)]))}
        differs = {name: (held, guided) for (name, held), guided in zip(
            stated(executable).items(), stated(replacement).values(), strict=True) if held != guided}
        if differs:
            raise ValueError(f"{self.called}'s guided compile states other {', '.join(differs)} than the "
                             f"executable it replaces: {differs}")
        # Each record keeping it, which its compile's future and every key reaching it answer with.
        with self._compiling:
            for kept in (kept for kept_all in self._kept.values() for kept in kept_all):
                if kept.executable is executable:
                    kept.executable = replacement

    def _released(self, key: tuple[Hashable, tuple], pending: Future[_Kept], failure: BaseException) -> None:
        """Fail the compile reserved under `key` (`_reserved`: a call's key and the refusals it began under),
        the program keeping none."""
        with self._compiling:
            if self._compiles.get(key) is pending:
                del self._compiles[key]
        if not pending.done():
            pending.set_exception(failure)

    def compiled(self, *args, **kwargs) -> jax.stages.Compiled:
        """Compile a call or use a kept executable with the same digest and replay its trace's facts."""
        executable, _, _, accepted = self._compiled_digested(*args, **kwargs)
        _facts.replay(accepted.reads)
        return executable

    def _compiled_digested(self, *args, **kwargs
                           ) -> tuple[jax.stages.Compiled, str | None, tuple[bool, ...], _Accepted]:
        """`compiled`, the digest its collection holds it by within `collecting` (None elsewhere, and for a
        program none can state), its trace's outputs' weak types, its kept program's jit, the launches
        refused as it traced (`_accepted`), which its reservation is kept under (`_settle`), and the facts
        its trace read: its tracing, lowering and compile one compile's work in JAX's events
        (`telemetry.compiles.spanning`), the backend its executable targets stated on the span once it is
        compiled, which `dew.training.compiler.HostStartup` reads by backend."""
        with spanning(self.called) as span:
            executable, digest, weak_types, settled = self._compiled_spanned(span, args, kwargs)
            span.executable = executable
        return executable, digest, weak_types, settled

    def _compiled_spanned(self, span: Span, args: tuple, kwargs: dict
                          ) -> tuple[jax.stages.Compiled, str | None, tuple[bool, ...], _Accepted]:
        """`_compiled_digested`'s compile, its `span` told whether it built its executable."""
        from dew.nn.kernels.templates import compiling, report

        relowered: Relowered = []
        # A call whose first compile was begun in a thread of its own (`compiling`), the same program over
        # the same abstract inputs, lowers nothing again: the begun lowering is its.
        begun = _ATTEMPTING.get()
        if (begun is not None and begun.program is self and begun.abstract == self.abstract_of(args, kwargs)
                and _holds(begun.reads, report.refusal_snapshot())):
            lowered, weak_types = begun.lowered, begun.weak_types
            refused = report.refusal_snapshot() if begun.refused is None else begun.refused
            reads = begun.reads
            begun.taken.set()
        else:
            lowered, weak_types, refused, reads = self._lowered_aside(args, kwargs, relowered)
        # A program compiled ahead or kept for this target runs as it was compiled (`taking`).
        if (ahead := taken(lowered, self.options)) is not None:
            return ahead(), None, weak_types, _accepted([], lowered, relowered, refused, reads)
        # Its first compile from that thread, where it lowers the program begun there.
        first = None
        if (begun is not None and begun.offline == compiling.offline(compiling.devices_of(lowered) or ())
                and (lowered is begun.lowered or compiling.CompiledOnce.key(begun.lowered, None)
                     == compiling.CompiledOnce.key(lowered, None))):
            first = begun.attempt.result()
        kept_from: list[jax.stages.Lowered] = []
        executable = report.compiled(lowered,
                                     relower=functools.partial(self._relowered, args, kwargs, relowered),
                                     first=first, kept_from=kept_from)
        span.built = True
        # The program kept, a relowering's past the trace its refused config is in, or its own.
        settled = _accepted(kept_from, lowered, relowered, refused, reads)
        lowered = kept_from[-1] if kept_from else lowered
        # A program no file can hold (its trees hold a node no process names) is collected by no digest;
        # a call over arrays alike still runs it (`_Shapes`).
        digest = None
        if (collected := _COLLECTED.get()) is not None:
            digest = stated_digest(lowered, self.options)
            collected.add(digest, executable)
        _heard(self, lowered, executable)
        return executable, digest, weak_types, settled

    def lower(self, *args, **kwargs) -> jax.stages.Lowered:
        """The call's program lowered as its compile lowers it (`_lowered_aside`): its launches certified
        aside while it traces, on the compile threads, and lowered afresh past a refused config (traced and
        lowered alone, each launch would be certified in turn on the tracing thread)."""
        return self._lowered_aside(args, kwargs, [], targeted=False)[0]

    def trace(self, *args, **kwargs) -> jax.stages.Traced:
        return self._snapshot_trace(args, kwargs, targeted=False)[0]

    def _targeted_trace(self, *args, **kwargs) -> jax.stages.Traced:
        """The trainer's trace, whose executable takes the same options as an ordinary Dew call."""
        return self._snapshot_trace(args, kwargs)[0]

    def _snapshot_trace(self, args: tuple, kwargs: dict, *,
                        targeted: bool = True) -> tuple[jax.stages.Traced, tuple, Facts]:
        """A call's trace, the launches refused as it traced (`report.refusal_snapshot`) and the facts it
        read, its jit their own call's (`_held_jit`), as JAX's trace cache keys on none of them: a trace
        after a seeded refusal derives past it (row 12165)."""
        with _division_context(targeted, self.options):
            traced, refused, made, reads = self._stable_trace(args, kwargs, fresh=False)
            if (key := self._held_key(args, kwargs)) is not None:
                self._validated(key, made)
        return traced, refused, reads

    def _stable_trace(self, args: tuple, kwargs: dict, *, fresh: bool
                      ) -> tuple[jax.stages.Traced, tuple, jax.stages.Wrapped, Facts]:
        """A trace whose launches read one snapshot of the refusals, its jit and the facts it read (a held
        jit's trace JAX's cache answered: its program's, `_programs`, replayed into every open recording,
        `_facts.replay`, if held and answering alike, else retraced by a jit of its own), retraced until no
        other thread refused a launch as it traced, refusals only adding of finitely many; a settle's
        retrace's (`_traced`) its own. The jit the one validated for this call under the snapshot
        (`_held_jit`), else its own, always under `fresh` (past JAX's trace cache). A raced trace's routes
        are withdrawn (`withdrawn`), a validated jit whose trace read other refusals let go (`_invalidated`);
        a held jit's trace recording a refusal takes nothing (`report.ReadingRefused`), likewise retraced."""
        from dew.nn.kernels.templates import report

        # Past a held jit's trace that refused, a jit of its own each time, so its retrying ends.
        unheld = fresh
        while True:
            refusals = report.refusal_snapshot()
            key = None if unheld else self._held_key(args, kwargs)
            held = None if key is None else self._held_jit(key)
            marks = route_marks()
            outcome, reads = _read_by(functools.partial(
                self._traced, (self._jitted() if held is None else held, refusals), args, kwargs,
                frozen=held is not None))
            if isinstance(outcome, report.ReadingRefused):
                # A held jit's trace recorded a refusal (its cached program dropped): it took nothing, and
                # the next trace, under the refusals with it, takes a jit of its own.
                withdrawn(marks)
                unheld = True
                continue
            traced, (made, under), program = outcome
            if reads is None:
                with self._compiling:
                    reads = self._programs.get(program)
                if reads is None or not _facts.still(reads):
                    # JAX's trace cache answered the held jit with a program whose facts are not held
                    # (another thread's trace not yet returned) or answer otherwise now: let go, traced by
                    # a jit of its own. A trace that ran is taken as it ran: a fact it read under a context
                    # of its own answers otherwise outside it.
                    if held is not None:
                        self._invalidated(key, held)
                    withdrawn(marks)
                    unheld = True
                    continue
                _facts.replay(reads)
            else:
                with self._compiling:
                    self._programs[program] = reads
            raced = report.refusal_snapshot() != under
            if held is not None and (raced or under != refusals):
                self._invalidated(key, held)
            if not raced:
                return traced, under, made, reads
            withdrawn(marks)

    def key_of(self, args: tuple, kwargs: dict) -> tuple[Hashable, tuple, dict]:
        """The key of the executables a call runs, and the arguments the executable takes, static ones
        dropped. It holds what jit keys on: the trace context, with its abstract mesh, and the concrete
        mesh in place (`jax.sharding.get_mesh`), so a same-shape mesh over other devices compiles its own
        executable. Refused launches are not part of it: a kept executable holds the refusals of the launches
        its trace read (`_holding`), so refusing another launch leaves it standing (rows 12311, 12328)."""
        return self._keyed(args, kwargs, _signature)

    def abstract_of(self, args: tuple, kwargs: dict) -> Hashable:
        """What a call over these arguments, arrays or their shapes alike, lowers from: `key_of`'s key with
        each array or shape as its shape, dtype, weak type and sharding (`shapes_of`). Two calls of the
        program alike in it lower one program, so a begun compile's lowering serves both (`attempting`)."""
        return self._keyed(args, kwargs, _abstract_signature)[0]

    def _keyed(self, args: tuple, kwargs: dict, signature: Callable[..., Hashable]
               ) -> tuple[Hashable, tuple, dict]:
        """`key_of`'s key with each dynamic leaf as `signature` states it."""
        if not self.numbers and not self.names:
            leaves, structure = jax.tree.flatten((args, kwargs))
            return (len(args), ((), ()), structure, tuple(map(signature, leaves)),
                    jax_config.trace_context(), jax.sharding.get_mesh()), args, kwargs
        numbers = {number % len(args) for number in self.numbers if -len(args) <= number < len(args)}
        dynamic = tuple(arg for number, arg in enumerate(args) if number not in numbers)
        named = {name: value for name, value in kwargs.items() if name not in self.names}
        leaves, structure = jax.tree.flatten((dynamic, named))
        # A static value keys by its type too, as jit's do: True and 1 are two programs.
        statics = (tuple((number, type(args[number]), args[number]) for number in sorted(numbers)),
                   tuple(sorted(((name, type(value), value) for name, value in kwargs.items()
                                 if name in self.names), key=lambda static: static[0])))
        return (len(args), statics, structure, tuple(map(signature, leaves)),
                jax_config.trace_context(), jax.sharding.get_mesh()), dynamic, named


def _given_tuple(given) -> tuple:
    """jit's argnums or argnames as a tuple: none, one (an int or a str) or several."""
    return () if given is None else (given,) if isinstance(given, int | str) else tuple(given)


type TraceContext = tuple[tuple, jax.sharding.Mesh, tuple, tuple, tuple, tuple, bool]


def trace_context(*, facts_apart: bool = False) -> TraceContext:
    """This thread's context a trace reads beside its function and argument types: the key of a trace kept
    outside the compile point. What JAX keys a trace on (its configuration's traced states, meshes and
    contexts, and Dew's contexts but `_cache.RECORDING`, which a trace records into); the concrete mesh in
    place, read even in a trace, unlike `jax.sharding.get_mesh`; what a model reads from the step's own
    entry, by value (`dew.nn.sharding.trace_context`, not what the entry sets anew, `sharding.STATED`); every
    other context variable set but those no trace reads (`_cache.untraced`); Flax's logical axis rules; Dew's
    environment variables, each by its contents (`_facts.stated`); whether XLA's flags ask for deterministic
    operations (`_devices.deterministic_ops_requested`), which no `DEW_` variable holds and kernel selection
    reads outside the trace's target. The process's facts (`_facts.traced_fact`) are no part of it: each is
    answered under the asking trace's target, maybe none outside one; a caller whose trace reads one names it
    beside this key. A value it leaves out costs a trace, never a program traced under other state. With
    `facts_apart`, the key of a trace held with the facts it read (`_cache.holding`: a marked span's), the
    contexts it reads only as facts leave it too (`_cache.READ_AS_FACTS`):
    its holding asks each fact again where it is taken."""
    import decimal
    import os

    from flax import linen as nn
    from jax._src import mesh as mesh_lib

    from dew._devices import deterministic_ops_requested
    from dew.nn import sharding

    # Read as no trace records into (`_cache.unrecorded`, the one owner of `RECORDING`'s defaults), so the key
    # holds alike under any enclosing recording.
    with _cache.unrecorded():
        traced = jax_config.trace_context()
    apart = _cache.UNTRACED | sharding.STATED | (_cache.READ_AS_FACTS if facts_apart else set())
    variables = sorted(((variable, stated(value)) for variable, value in contextvars.copy_context().items()
                        if variable not in apart and not isinstance(value, decimal.Context)),
                       key=lambda pair: (pair[0].name, id(pair[0])))
    entry = (sharding.trace_context(), tuple(sorted(sharding.current_boxes().items(), key=repr)),
             sharding.stage_sites())
    return (traced, mesh_lib.get_concrete_mesh(), entry, tuple(variables),
            tuple(map(stated, nn.get_logical_axis_rules())),
            tuple(sorted((name, value) for name, value in os.environ.items() if name.startswith("DEW_"))),
            deterministic_ops_requested())


@dataclasses.dataclass(frozen=True)
class PriceContext:
    """An across-process price context, not an executable key.

    JAX states are named typed values, including manual axis sizes; mesh gives axis types and devices.
    Placement holds logical links, parameter layouts and stage-local sites. Assumption holds generation and
    lowering mode. Selector holds named compiler and certification options; environment holds Dew's variable
    values.
    """

    jax_states: tuple
    mesh: tuple
    placement: tuple
    logical_axes: tuple
    assumption: tuple | None
    selector: tuple
    environment: tuple
    deterministic: bool


_UNSET_CONTEXT = object()


def price_context(*, _trace: TraceContext | None = None) -> PriceContext | None:
    """Portable selector options and semantic placement, or None where any live state is unknown.

    The optional trace snapshot is the process price's already captured one; a snapshot captured
    before JAX registered additional traced states is declined (None). No refusal registry keys
    this state: a saved price re-asks the launch facts that its own trace read.
    """
    trace = trace_context() if _trace is None else _trace
    names = tuple(jax_config.trace_context_names())
    if len(trace[0]) != len(names):
        return None
    return _price_context_from(trace, names)


@functools.lru_cache(maxsize=64)
def _price_context_from(trace: TraceContext, names: tuple[str, ...]) -> PriceContext | None:
    from dew.algebra.fusion import LOWERED_AS_REWRITTEN
    from dew.nn.kernels import generation
    from dew.nn.kernels.templates import report

    traced, mesh, placement, scoped, axes, environ, deterministic = trace
    # A name is not a ContextVar identity. Admit only the actual selector settings, never another
    # library's variable of the same name or a live callback in one of the settings.
    settings = (LOWERED_AS_REWRITTEN, _COMPILED_WITH, _PASSING, *report.price_settings())
    # A held trace's naming state is no setting a price states (`report.naming_settings`).
    naming = report.naming_settings()
    unknown = [(variable, value) for variable, value in scoped if variable not in settings + naming]
    if unknown:
        empty = contextvars.Context()
        if any(empty.run(variable.get, _UNSET_CONTEXT) is not value for variable, value in unknown):
            return None
    active = dict(scoped)
    assumed = generation.assumption()
    assumed = None if assumed is None else (assumed.generation, assumed.interpreted, assumed.portable)
    # Of the trace's Dew variables, those Dew reads (`dew._environment.VARIABLES`): a variable no Dew code
    # reads changes no price (row 15720).
    read = tuple((name, value) for name, value in environ if name in _environment.VARIABLES)
    try:
        states = tuple((name, _price_state(value)) for name, value in zip(names, traced, strict=True))
        selector = tuple((setting.name, _price_state(active.get(setting))) for setting in settings)
        return PriceContext(states, _price_mesh(mesh), tuple(map(_price_state, placement)),
                            tuple(map(_price_state, axes)), assumed, selector, read, deterministic)
    except Unestablished as refused:
        _log.debug("selector context is not portable: %s", refused)
        return None


def _price_state(value):
    """Only typed selector data; an unknown extension value or a callable cannot name a store entry, but a
    class its module defines (a pinned op's, `tuning.pinned`), named by where it is defined."""
    if value is jax_config.config_ext.unset:
        return ("jax unset",)
    if type(value) is object:
        from tokamax._src.config import _DEFAULT

        if value is _DEFAULT:
            return ("tokamax default",)
    if value is None or type(value) in (bool, int, float, str):
        return value
    if isinstance(value, enum.Enum):
        return type(value).__module__, type(value).__qualname__, value.name
    if isinstance(value, type) and "<locals>" not in value.__qualname__:
        return "class", value.__module__, value.__qualname__
    if isinstance(value, Assumption):
        # Target capacities and rates have their own key; this slot states only the lowering mode.
        return ("assumption", value.generation, value.interpreted, value.portable)
    if isinstance(value, jax_core.AxisEnv):
        return ("axis environment", _price_state(value.axis_sizes), _price_state(value.spmd_axis_names),
                _price_state(value.explicit_mesh_axis_names))
    if isinstance(value, jax.Device):
        return _price_device(value)
    if isinstance(value, jax.sharding.Mesh):
        return _price_mesh(value)
    if isinstance(value, AbstractMesh):
        dev = value.abstract_device
        device = None if dev is None else (dev.platform, dev.device_kind, dev.num_cores)
        return ("abstract mesh", _price_state(value.shape), _price_state(value.axis_types), device)
    if isinstance(value, Mapping):
        entries = ((_price_state(k), _price_state(v)) for k, v in value.items())
        return ("mapping", tuple(sorted(entries, key=repr)))
    if isinstance(value, (tuple, list)):
        return tuple(map(_price_state, value))
    if isinstance(value, (set, frozenset)):
        return ("set", tuple(sorted(map(_price_state, value), key=repr)))
    if isinstance(value, np.dtype):
        return "dtype", value.name
    if not callable(value) and dataclasses.is_dataclass(value) and type(value).__module__.startswith("dew."):
        return (type(value).__module__, type(value).__qualname__, tuple(
            (field.name, _price_state(getattr(value, field.name))) for field in dataclasses.fields(value)))
    raise Unestablished(f"cannot state {type(value).__qualname__} in a fusion price")


def _price_mesh(mesh: jax.sharding.Mesh) -> tuple:
    devices = () if mesh.empty else tuple(map(_price_device, mesh.devices.flat))
    return "concrete mesh", _price_state(mesh.shape), _price_state(mesh.axis_types), devices


def _price_device(device) -> tuple:
    location = device.platform, device.device_kind, device.process_index, device.id
    return "device", *location, deviceless(device)


def held_context(*, facts_apart: bool = False) -> Hashable:
    """The key a trace kept outside the compile point is held by: the state a trace reads of this thread's
    context (`trace_context`) and the launches the compiles refused, which a template's legality reads as
    the call traces (`report.refusal_snapshot`, a process's fact a caller names beside the trace's state).
    A step's candidates (`dew.training._candidates`) and the algebra's held kernel decisions
    (`fusion.choice_context`, the derivation's context beside it) are each held by it, so a fact added to
    it reaches both; a launch's derived config is keyed by what its derivation reads
    (`report.derivation_inputs`, `templates.base`). With `facts_apart`, a trace's held with the facts it
    read (`trace_context`'s)."""
    from dew.nn.kernels.templates import report

    return trace_context(facts_apart=facts_apart), report.refusal_snapshot()


def _signature(leaf) -> Hashable:
    """What jit keys an argument on: an array's abstract value (shape, dtype, weak type), placement
    and layout (its `format`, which holds its sharding; a key array's sharding), another value's type,
    shape and dtype."""
    if isinstance(leaf, ArrayImpl):
        return leaf.aval, leaf.format, leaf.committed
    if isinstance(leaf, jax.Array):
        # A typed key array states no format: its placement is its sharding.
        return leaf.aval, leaf.sharding, leaf.committed
    return type(leaf), np.shape(leaf), np.result_type(leaf)


def abstract_signature(tree) -> Hashable:
    """`tree`'s arguments as a lowering reads them (`OuterProgram.abstract_of`): its structure and each
    leaf's abstract signature (`_abstract_signature`), arrays and their shapes alike: what a pass over shapes
    and the calls over arrays it compiles for are keyed by (`dew.training.compiler.HostRun`)."""
    leaves, structure = jax.tree.flatten(tree)
    return structure, tuple(_abstract_signature(leaf) for leaf in leaves)


def _abstract_signature(leaf) -> Hashable:
    """What a lowering reads of an argument (`OuterProgram.abstract_of`): an array's or a shape's shape,
    dtype and weak type (a key array's among them), its sharding and its device-local layout where it is no
    default, each as its shape (`shapes_of`), so a call over arrays and one over their shapes share it, an
    uncommitted array lowering as an unplaced shape does, and a lowering over one layout is never taken for
    an array of another; another value's type, shape and dtype. A float0 (a zero tangent's) is its shape
    alone, a host value or its shape: no device holds one, and JAX hands a program's float0 result back as
    a host value, which a pass over shapes knows by its shape."""
    if isinstance(leaf, np.ndarray | jax.ShapeDtypeStruct) and leaf.dtype == jax.dtypes.float0:
        return jax.dtypes.float0, np.shape(leaf)
    if isinstance(leaf, jax.Array | jax.ShapeDtypeStruct):
        shaped = shapes_of(leaf)
        return shaped.shape, shaped.dtype, shaped.weak_type, shaped.sharding, shaped.format.layout
    return type(leaf), np.shape(leaf), np.result_type(leaf)


UNGRAPHED_OPTIONS: Mapping[str, Option] = options_of(UNGRAPHED_FLAG)
"""The XLA options of a program compiled without CUDA command buffers (`program`'s `step`), as a process
given `dew.telemetry.benchmark.UNGRAPHED_FLAG` runs: a timed one's, whose command buffers CUPTI does not read
whole (`dew.telemetry.benchmark.Ungraphed`), and a server's admitting step's, whose fresh inputs update a
command buffer before it can replay (`dew.inference.serving_kernel.decode_programs`)."""


def program[**P, R](function: Callable[P, R], *, step: Mapping[str, Option] | None = None,
                    **arguments: Unpack[JitArguments]) -> OuterProgram:
    """`function` jitted with the XLA options a program compiles with (`compiler_options`), and, in a
    training step, the step's own beside them (`step`, `dew.training.memory.step_compiler_options`), with the
    rest of `jax.jit`'s `arguments`, compiled through the kernel templates' reports (`OuterProgram`), which
    choose each lowering's GEMM backend from its own dots (`compiling.targeted`): one program for each
    function, options and arguments, which every call with the same reuses. Every outer program Dew compiles
    is one of these, but those whose owner keeps them: an objective's (`Objective.program`, for what runs its
    modules) and a closure's or a bound method's a run makes (`owned_program`)."""
    options = merged(compiler_options(), step)
    return _program(
        function, tuple(sorted(options.items())),
        static_argnums=arguments.get("static_argnums"),
        static_argnames=arguments.get("static_argnames"), donate_argnums=arguments.get("donate_argnums"),
        donate_argnames=arguments.get("donate_argnames"),
        in_shardings=_Placed.of(arguments["in_shardings"]) if "in_shardings" in arguments else None,
        out_shardings=_Placed.of(arguments["out_shardings"]) if "out_shardings" in arguments else None)


def _fresh[**P, R](function: Callable[P, R]) -> Callable[P, R]:
    """`function` as a callable of its own: JAX keys its trace cache on the function a jit wraps, so a jit
    of it traces afresh where one of `function` would reuse a held trace. Each run of it marks where a call
    reads its facts (`_read_by`), so a traced run is told from one JAX's cache answered."""
    @functools.wraps(function)
    def called(*args: P.args, **kwargs: P.kwargs) -> R:
        if (ran := _RAN.get()) is not None:
            ran.append(True)
        return function(*args, **kwargs)
    return called


_RAN: contextvars.ContextVar[list[bool] | None] = _cache.untraced(
    contextvars.ContextVar("outer_program_trace_ran", default=None))
"""Where a call of one of a program's jits marks its function's run (`_fresh`, `_read_by`)."""


def _read_by[R](call: Callable[[], R]) -> tuple[R, Facts | None]:
    """`call()`, a call of a jit of a program's (`_fresh`), and the facts its trace read, recorded as every
    open recording records them; None where JAX's trace cache answered it (its function not run), whose
    caller replays those its cached trace read (`_facts.replay`)."""
    ran: list[bool] = []
    with _records.scoped(_RAN, ran), _facts.recording() as reads:
        returned = call()
    return returned, reads if ran else None


def _weak_types(traced: jax.stages.Traced) -> tuple[bool, ...]:
    """A trace's outputs' weak types, in their leaves' order: what an executable's `out_info` drops and its
    results over arrays keep (`_outputs`); none for an output of no array (a token's)."""
    return _weak_types_of(traced.out_avals)


def _weak_types_of(avals) -> tuple[bool, ...]:
    return tuple(isinstance(aval, jax_core.ShapedArray) and aval.weak_type
                 for aval in jax.tree.leaves(avals))


def _outputs(out_info, weak_types: tuple[bool, ...]):
    """The results' shapes a program's `out_info` states, each with its trace's weak type (`_weak_types`):
    what a pass over shapes returns, so a later call over them keys as one over its arrays does."""
    shapes = shapes_of(out_info)
    # Its whole format kept (`update`), a stated layout among it, as a call over its arrays keys it.
    leaves = [shape.update(weak_type=weak) if isinstance(shape, jax.ShapeDtypeStruct) else shape
              for shape, weak in zip(jax.tree.leaves(shapes), weak_types, strict=True)]
    return jax.tree.unflatten(jax.tree.structure(shapes), leaves)


def owned_program[**P, R](function: Callable[P, R], *, step: Mapping[str, Option] | None = None,
                          **arguments: Unpack[JitArguments]) -> OuterProgram:
    """`function` compiled as `program` compiles it, through Dew's compile point, but kept by no cache of
    Dew's: its caller holds it, and it goes with its caller's last reference. A closure or bound method a
    run makes takes this one, as `program`'s process-wide cache would keep it and the run it closes over
    for good."""
    return OuterProgram(function, compiler_options=merged(compiler_options(), step), **arguments)


def jit[**P, R](function: Callable[P, R], **arguments: Unpack[JitArguments]) -> OuterProgram:
    """`function` compiled through Dew's compile point, as `jax.jit` compiles it (static arguments, donated
    arguments, placements): a plain JAX or Flax program's products, alone or with their elementwise
    consumers, run the kernel templates where their selectors give them (`dew.algebra.fusion`;
    `dew.kernels.use` names a choice), under the algebra pass, its gradients' too, whichever order `jax.grad`
    and it take. Its caller holds the program (`owned_program`)."""
    return owned_program(function, **arguments)


class Fetched:
    """`program`, of no static argument, as a host loop that calls it every step runs it: the executable of
    its first call in each trace context it is called in (`OuterProgram.executable`), which each later call
    in that context runs, so none builds the dispatch key a call reads from every argument
    (`OuterProgram.key_of`). A step of the loop keeps the first's shapes, dtypes and placements: its
    executable refuses other arguments, where the program would compile for them."""

    def __init__(self, program: OuterProgram):
        if program.numbers or program.names:
            raise ValueError("an executable takes the arguments that are not static: a program with static "
                             "arguments is fetched as `OuterProgram.executable` is, by its caller")
        self.program = program
        self._executables: dict[Hashable, jax.stages.Compiled] = {}

    def __call__(self, *args, **kwargs):
        context = jax_config.trace_context()
        executable = self._executables.get(context)
        if executable is None:
            executable = self._executables[context] = self.program.executable(*args, **kwargs)
        return self.program.invoked(executable, args, kwargs, *args, **kwargs)


_Structure = tuple[jax.tree_util.PyTreeDef]
"""A tree's structure (`jax.tree.flatten`'s second result) in a one-element tuple: JAX declares
`PyTreeDef` as a value, which a type admits only inside another, as `training.distributed.Signature`'s."""


class _Placed(NamedTuple):
    """A tree of placements (`Placements`) as a program's cache holds it: its structure and its
    leaves, each hashable where a mapping of them is not."""
    structure: _Structure
    leaves: tuple

    @classmethod
    def of(cls, tree: Placements) -> _Placed:
        leaves, structure = jax.tree.flatten(tree)
        return cls((structure,), tuple(leaves))

    def tree(self) -> Placements:
        return jax.tree.unflatten(self.structure[0], self.leaves)


@functools.cache
def _program[**P, R](function: Callable[P, R], options: tuple[tuple[str, Option], ...], *,
                     static_argnums: int | tuple[int, ...] | None = None,
                     static_argnames: str | tuple[str, ...] | None = None,
                     donate_argnums: int | tuple[int, ...] | None = None,
                     donate_argnames: str | tuple[str, ...] | None = None,
                     in_shardings: _Placed | None = None, out_shardings: _Placed | None = None
                     ) -> OuterProgram:
    # Arguments `program`'s caller left out are left to jit (an explicit None placement is a `_Placed`):
    # jit reads static positions from static names only where it is given no positions.
    arguments: JitArguments = {}
    if static_argnums is not None:
        arguments["static_argnums"] = static_argnums
    if static_argnames is not None:
        arguments["static_argnames"] = static_argnames
    if donate_argnums is not None:
        arguments["donate_argnums"] = donate_argnums
    if donate_argnames is not None:
        arguments["donate_argnames"] = donate_argnames
    if in_shardings is not None:
        arguments["in_shardings"] = in_shardings.tree()
    if out_shardings is not None:
        arguments["out_shardings"] = out_shardings.tree()
    return OuterProgram(function, compiler_options=dict(options), **arguments)
