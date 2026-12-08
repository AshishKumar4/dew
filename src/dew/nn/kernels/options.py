"""The XLA options a program compiles with, and the one place a program over a run's models is compiled
(`program`).

`dew.nn.kernels.generation` stays free of Dew's imports, since benchmark
environments load its target table without Dew or JAX; this reads its
facts with the run's own XLA flags.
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
from jax.experimental.layout import Format
from jax.sharding import AbstractMesh, NamedSharding, Sharding

from dew import _cache, _environment, _facts, _stated, algebra, communicators
from dew._devices import deviceless, run_flag
from dew._facts import Facts, stated
from dew._stated import Unestablished
from dew.nn.kernels.generation import Assumption, route_marks, withdrawn
from dew.nn.nested import staged
from dew.telemetry.benchmark import UNGRAPHED_FLAG, options_of
from dew.telemetry.compiles import Span, spanning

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
    (`compiler_options`), each but those the run's XLA_FLAGS sets itself: the accuracy gate's seam,
    through which an arm that runs Dew's own compiled programs (a trainer's step, a task's forward)
    compiles them as the gate compiles a Dew arm it compiles itself (tests/reference_error.py,
    `dew_programs`). A program compiled before it opened keeps its own options. The options are the
    context's (a `ContextVar`): another thread, or a worker not handed this context, compiles
    without them."""
    token = _COMPILED_WITH.set((*_COMPILED_WITH.get(), dict(options)))
    try:
        yield
    finally:
        _COMPILED_WITH.reset(token)


def compiler_options() -> dict[str, Option]:
    """The XLA options a program Dew compiles takes beyond its target's (`compiling.targeted`, where a GEMM's
    backend is chosen from the program's own dots and the device it compiles for), for its
    `jax.jit(..., compiler_options=)`: those `compiled_with` holds open, each but those the run's
    XLA_FLAGS sets itself (`run_flag`: Dew's own policy setting there none of them). JAX takes compiler
    options on a program's outermost jit alone, so a module's own jitted method runs under the options of
    the program that calls it. It reads no device: a process may form a program's options before it joins
    its peers (`jax.distributed.initialize`)."""
    return merged(*({name: value for name, value in opened.items() if run_flag(name) is None}
                     for opened in _COMPILED_WITH.get()))


DISABLED_PASSES = "xla_disable_hlo_passes"
"""XLA's option naming the passes a program compiles without, a comma-separated list (`merged`)."""


def merged(*options: Mapping[str, Option] | None) -> dict[str, Option]:
    """`options` in order, a later one's value of an option over an earlier one's, but for the passes a
    program compiles without (`DISABLED_PASSES`), to which each adds its own: a step's
    (`dew.training.memory.COLLECTIVES`' rematerialization) beside the compile seam's (`compiled_with`: the
    accuracy gate's fusion), neither dropping the other. The union never re-enables a pass: a later option
    adds passes to those disabled and removes none."""
    found: dict[str, Option] = {}
    for given in options:
        for name, value in (given or {}).items():
            if name == DISABLED_PASSES and name in found:
                passes = (*str(found[name]).split(","), *str(value).split(","))
                value = ",".join(dict.fromkeys(each for each in passes if each))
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
    loaded executables of them: a program (`OuterProgram`) or a cache of lowerings (a trainer's kept traced
    steps, `dew.training._candidates`), which `release` asks to let them go."""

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


def program_key(lowered: jax.stages.Lowered) -> Hashable:
    """A program as `lowered` holds it, within this process: its text's digest, its arguments' and results'
    trees as JAX holds them (a node's type the class itself, its data by equality), its arguments' types, the
    host callbacks it calls and the constants JAX hoisted out of it (`constants`), the objects themselves. Two
    lowerings of one program agree, whichever devices of one target they were lowered over, and two whose
    texts agree only as JAX prunes an argument neither reads do not, nor two that call other callbacks from
    one text (an Optax update's `jax.pure_callback` over another closure), nor two closing over other arrays
    that one text takes as arguments (an executable of one runs with its own constants); any tree has one, a
    class made inside a function among its nodes. The key of every match within a process (the executables
    it holds across trainers, a begun compile's lowering); `program_digest` is the one a file of programs
    holds. Rendered once a lowering, which holds one program for as long as it lives
    (`known_program_key`)."""
    with _KEYING:
        if (known := _PROGRAM_KEYS.get(lowered)) is not None:
            return known
    types = tuple((aval.shape, str(aval.dtype), aval.weak_type) for aval in jax.tree.leaves(lowered.in_avals))
    key = (_text_digest(lowered), lowered.in_tree, lowered.out_tree, types, host_callbacks(lowered),
           tuple(_cache.Same(constant) for constant in constants(lowered)))
    with _KEYING:
        _PROGRAM_KEYS[lowered] = key
    return key


def known_program_key(lowered: jax.stages.Lowered) -> Hashable | None:
    """`lowered`'s `program_key` where one was read of it, None where none was, its text never rendered
    here: a lowering whose key no one read keys no executable held by it."""
    with _KEYING:
        return _PROGRAM_KEYS.get(lowered)


_PROGRAM_KEYS: weakref.WeakKeyDictionary[jax.stages.Lowered, Hashable] = weakref.WeakKeyDictionary()
_KEYING = threading.Lock()


def constants(lowered: jax.stages.Lowered) -> tuple:
    """The arrays JAX hoisted out of `lowered`'s program as arguments ahead of its own (a closed-over array:
    `const_args`, docs.jax.dev's internals/constants), the objects its executable runs with: its text takes
    them by place alone, so two programs of one text may run over other constants."""
    return tuple(lowered._lowering.const_args)


def host_callbacks(lowered: jax.stages.Lowered) -> tuple:
    """The host callbacks `lowered` calls (`jax.pure_callback`, `jax.debug.callback`, an `io_callback`), the
    objects its executable calls, as JAX's own compile reads them from the lowering: its text names each by
    its place in the program alone, so two programs of one text may call other callbacks. JAX's jit keys
    them by the function traced, and its persistent cache keeps no program that calls one."""
    return tuple(lowered._lowering.compile_args.get("host_callbacks", ()))


def _text_digest(lowered: jax.stages.Lowered) -> str:
    """The digest of `lowered`'s program, rendered once a lowering, which holds one program for as long as
    it lives: its process-local key (`program_key`) and every fingerprint a file of programs holds it by
    (`program_digest`, a step handed an executable compiled ahead checked against it once its key was read,
    row 13555) read the one digest. Its StableHLO module as JAX prints it without debug locations
    (`Lowered.as_text`), which hold the paths a program was traced from, another on every host that reads a
    file of programs (its bytecode holds them)."""
    with _KEYING:
        if (known := _TEXT_DIGESTS.get(lowered)) is not None:
            return known
    digest = hashlib.sha256(lowered.as_text().encode()).hexdigest()
    with _KEYING:
        _TEXT_DIGESTS[lowered] = digest
    return digest


_TEXT_DIGESTS: weakref.WeakKeyDictionary[jax.stages.Lowered, str] = weakref.WeakKeyDictionary()


def program_digest(lowered: jax.stages.Lowered, options: jax.stages.CompilerOptions | None = None) -> str:
    """A program as `lowered` holds it, as a file of programs holds it across processes: its text's digest
    beside its arguments' and results' trees and its arguments' types, as `program_key` holds them within
    one, and the XLA options it compiles under where it states any (`options`): its fingerprint, the one
    thing a program handed an executable another process compiled is held to before it runs (`taken`). Two
    lowerings of one program agree, whichever devices of one target they were lowered over, and two whose
    texts agree only as JAX prunes an argument neither reads, which their executables take in other trees,
    do not (a step's commit with its sample's summaries and without). Refused (`dew._stated.Unestablished`)
    where a tree holds a node no process names (a class made inside a function), or the program calls a host
    callback (`host_callbacks`), an object of this process its text names by place alone: no file can hold
    that program, and each reader of a file's programs takes it as one the file holds none of (`taken`), or
    refuses it, naming why, where it must keep it (a step compiled ahead). The constants JAX hoisted out of
    it (`constants`), which its text takes by place alone and its serialized executable holds as compiled
    (`jax.experimental.serialize_executable`), by their content (`_constants_digest`): a file's executable
    runs over the constants it was compiled with, so a program over others is another."""
    if called := host_callbacks(lowered):
        raise Unestablished(f"the program calls {len(called)} host callbacks (`jax.pure_callback`, "
                            "`jax.debug.callback`), which no executable serializes, as JAX's persistent "
                            "cache keeps no program that calls one")
    # Its trees node by node, each node's data by value as an identity states it (`dew._stated.stated`), never
    # as JAX prints them, which holds a node's data by its printed form: a checkified program's error tree
    # holds a traceback printed by its address, another in every process. A handed executable gives its
    # results in its own output tree, so a node's data that labels its leaves (a key of no plain form) is
    # part of the program.
    types = jax.tree.map(lambda aval: (aval.shape, str(aval.dtype), aval.weak_type), lowered.in_avals)
    trees = json.dumps([_stated.stated(lowered.in_tree, "a program's arguments' tree"),
                        _stated.stated(lowered.out_tree, "a program's results' tree")], sort_keys=True)
    stated = "" if not options else json.dumps(sorted((name, repr(value)) for name, value in options.items()))
    held = "" if not constants(lowered) else f"\n{_constants_digest(lowered)}"
    return hashlib.sha256(f"{_text_digest(lowered)}\n{trees}\n{types}{stated}{held}".encode()).hexdigest()


def _constants_digest(lowered: jax.stages.Lowered) -> str:
    """The digest of the constants JAX hoisted out of `lowered` (`constants`) by their content, each its
    dtype, shape and values (a key's, its data), read once a lowering. Refused (`dew._stated.Unestablished`)
    where one spans devices of other hosts, whose values this process cannot read."""
    with _KEYING:
        if (known := _CONSTANT_DIGESTS.get(lowered)) is not None:
            return known
    digest = hashlib.sha256()
    for constant in constants(lowered):
        if isinstance(constant, jax.Array) and not constant.is_fully_addressable:
            raise Unestablished("the program runs over a constant JAX hoisted out of it that spans other "
                                "hosts' devices, whose values this process cannot read to state it")
        keyed = jax.numpy.issubdtype(constant.dtype, jax.dtypes.prng_key)
        values = np.asarray(jax.random.key_data(constant) if keyed else constant)
        digest.update(f"{constant.dtype}{values.shape}".encode())
        digest.update(np.ascontiguousarray(values).tobytes())
    with _KEYING:
        _CONSTANT_DIGESTS[lowered] = digest.hexdigest()
    return digest.hexdigest()


_CONSTANT_DIGESTS: weakref.WeakKeyDictionary[jax.stages.Lowered, str] = weakref.WeakKeyDictionary()


def program_name(lowered: jax.stages.Lowered) -> str:
    """A program's one name where it is counted rather than kept (a step no device run has tuned,
    `dew.training.ahead.CompiledAhead.untuned`): its digest as a file holds it (`stated_digest`), or its
    text's where its trees state no form (a host step's VJP results)."""
    return stated_digest(lowered) or _text_digest(lowered)


def stated_digest(lowered: jax.stages.Lowered,
                  options: jax.stages.CompilerOptions | None = None) -> str | None:
    """`lowered`'s digest under `options` as a file of programs holds it (`program_digest`), None (logged,
    with the tree) where its trees hold a node no process names: a program no file holds, so one no file's
    is, which a reader handed a file compiles (`taken`)."""
    try:
        return program_digest(lowered, options)
    except Unestablished as refusal:
        _log.info("a program no file of programs states is none a file holds: %s", refusal)
        return None


def taken(lowered: jax.stages.Lowered,
          options: jax.stages.CompilerOptions | None) -> Callable[[], jax.stages.Compiled] | None:
    """The executable a block hands (`taking`) for the program `lowered` is under `options`, by its
    fingerprint (`program_digest`) on the devices it was lowered over (`placed`), or by its fingerprint
    alone where it was handed so (a step compiled ahead, loaded onto its run's devices); None where the
    block hands none or holds none for it: a program whose trees no file can hold (`stated_digest`) among
    them."""
    if (programs := _TAKEN.get()) is None or (digest := stated_digest(lowered, options)) is None:
        return None
    return programs.get(placed(digest, lowered_devices(lowered))) or programs.get(digest)


def placed(digest: str, devices: Sequence[int] | None) -> str:
    """A program's fingerprint (`program_digest`) beside the ids of the devices an executable of it runs on,
    in their order: what a kept executable is handed by (`dew.training.ahead.kept`), as it is loaded onto
    those devices alone. The fingerprint holds no device, so one program lowered over another device of one
    target is another executable (row 13168: two one-device placements of a two-device host ran the kept
    executable of the first on its device)."""
    return digest if devices is None else f"{digest}@{','.join(map(str, devices))}"


def lowered_devices(lowered: jax.stages.Lowered) -> tuple[int, ...] | None:
    """The ids of the devices `lowered` compiles for, in their order; None where it states none."""
    from jax._src.interpreters import pxla

    lowering = lowered._lowering
    devices = lowering._device_list if isinstance(lowering, pxla.MeshComputation) else None
    return None if devices is None else tuple(device.id for device in devices)


@contextlib.contextmanager
def taking(programs: Taken) -> Iterator[None]:
    """Within the block, a program compiled through Dew's compile point (`OuterProgram.compiled`) whose
    fingerprint is one of `programs` (`program_digest` under its options) runs that executable in place of
    compiling it, its own trace and lowering what proves it the same program: a run handed its start's
    programs (`dew.training.ahead.AheadOfTime.starts`), or a process handed the programs another kept
    (`dew.training.ahead.kept`), compiles none of them on its devices. One the block holds none of
    compiles as without it."""
    token = _TAKEN.set({**(_TAKEN.get() or {}), **programs})
    try:
        yield
    finally:
        _TAKEN.reset(token)


type Kept = Callable[["OuterProgram", jax.stages.Lowered, jax.stages.Compiled], None]
"""What hears each program the compile point compiles (`keeping`): the program, the lowering it compiled
(its last relowering's, past a spill) and its executable."""

_KEEPING: contextvars.ContextVar[tuple[Kept, ...]] = _cache.untraced(
    contextvars.ContextVar("dew_keeping_programs", default=()))


@contextlib.contextmanager
def keeping(kept: Kept) -> Iterator[None]:
    """Within the block, `kept` hears each executable Dew's compile point compiles (`OuterProgram.compiled`,
    `compiled_together`), with its lowering, on the thread that keeps it: what a save of a process's
    programs reads (`dew.training.ahead.keeping`). One taken, compiled elsewhere, is not heard. A block
    within another is heard by both, the outer first (`_heard`): a run's programs kept within a save of its
    process's are kept by each."""
    token = _KEEPING.set((*_KEEPING.get(), kept))
    try:
        yield
    finally:
        _KEEPING.reset(token)


def _heard(program: OuterProgram, lowered: jax.stages.Lowered, executable: jax.stages.Compiled) -> None:
    """`executable`, `program`'s compile of `lowered`, heard by every `keeping` block this thread is in."""
    for kept in _KEEPING.get():
        kept(program, lowered, executable)


@dataclasses.dataclass(frozen=True)
class Compiling:
    """A program's first compile running in a thread of its own (`compiling`): the program, what its call
    lowered from (`OuterProgram.abstract_of`, None for a plain jit) and its lowering, which the program's
    compile through Dew's compile point takes where it compiles the same program over the same, lowering
    nothing again, else where it lowers the same program (`program_key`) (`attempting`), and whether
    a call has taken its lowering (`taken`): a start that lowered again, its algebra passed twice, says
    so."""

    program: Callable
    abstract: Hashable | None
    lowered: jax.stages.Lowered
    attempt: Future
    weak_types: tuple[bool, ...]
    """Its trace's outputs' weak types, which its lowering's `out_info` drops (`_weak_types`)."""
    taken: threading.Event = dataclasses.field(default_factory=threading.Event, compare=False)
    refused: tuple | None = None
    """The launches refused as its trace traced (`report.refusal_snapshot`), a Dew program's; None for
    another's."""
    reads: Facts = dataclasses.field(default_factory=dict)
    """The facts its trace read (`_facts.recording`), a Dew program's."""


@functools.cache
def pallas_backends_imported() -> None:
    """Import, once a process, every Pallas backend a Dew trace may lower to (`jax.experimental.pallas`'s
    `mosaic_gpu`, `tpu` and `triton`), before its compile threads trace beside each other (`compiling`'s,
    `compiling.attempts`' and a block certifying aside): each import adds its effects to JAX's global effect
    sets, which a thread tracing a `cond` iterates, so a backend one thread imported lazily as another traced
    raised `RuntimeError: Set changed size during iteration` (jax/_src/effects.py:123; a host step prepared
    for GPUs, test_host_training, at 9002782fa). Not at import: `import dew.config` reads none of them (row
    5556)."""
    importlib.import_module("jax.experimental.pallas.mosaic_gpu")
    importlib.import_module("jax.experimental.pallas.tpu")
    importlib.import_module("jax.experimental.pallas.triton")


def compiling(program: OuterProgram, *args, **kwargs) -> Compiling:
    """`program` over these arguments (arrays or shapes) lowered here and its first compile begun in a
    daemon thread of its own (`compiling.attempted`: XLA's compile alone, which releases the GIL), so it
    compiles while this thread runs on: a run's start beside its step's planning, which does not read it.
    `attempting` takes it; the process's exit waits for it where it still runs, saying so
    (`dew._coordination.stop_at_exit`), so a run refused or stopped before it takes its start exits once the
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
    # cleanup nor the C runtime's exit tears XLA down under it (row 6837: 12 of 48 refused runs' exits ended
    # by a segmentation fault).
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
    return Compiling(program, abstract, lowered, attempt, _weak_types(traced), refused=refused, reads=reads)


_ATTEMPTING: contextvars.ContextVar[Compiling | None] = _cache.untraced(
    contextvars.ContextVar("dew_attempting", default=None))


@contextlib.contextmanager
def attempting(begun: Compiling | None) -> Iterator[None]:
    """Within the block, a program compiled through Dew's compile point whose lowering is `begun`'s takes
    its first compile from that thread (`compiling`), waiting for it there, and keeps it as one it compiled
    itself (`report.compiled`'s `first`): the same program over the same abstract inputs takes the begun
    lowering too, tracing nothing again; any other compiles as it would. None begins nothing."""
    token = _ATTEMPTING.set(begun)
    try:
        yield
    finally:
        _ATTEMPTING.reset(token)


_COLLECTED: contextvars.ContextVar[dict[str, jax.stages.Compiled] | None] = _cache.untraced(
    contextvars.ContextVar("dew_collected_programs", default=None))


def shapes_of(tree):
    """`tree`'s arrays or shapes as their shapes, dtypes, shardings and weak types, as a call over arrays of
    those shardings lowers (`collecting`): an array no one committed to its devices (a fresh
    `jax.random.key`) as an unplaced shape, which jit places as it places the array (JAX's `pjit` lowers an
    uncommitted array's sharding as unspecified); a committed array's or a shape's device-local layout
    where it is not its devices' default (`_stated_layout`), which jit lowers as the array's own and its
    dispatcher holds the call to (a program compiled over another layout refuses the array, JAX's
    `check_array_xla_sharding_layout_match`), the default left unstated as an array's own."""
    def placed(leaf, layout):
        return leaf.sharding if layout is None else Format(layout, leaf.sharding)

    def shaped(leaf):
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


def _stated_layout(layout, sharding, shape, dtype):
    """`layout`, a device-local layout of an array of `shape` and `dtype` placed by `sharding`, where it is
    not those devices' default; None where it is, or none is stated (JAX's own reading,
    `pxla.is_default_layout`, as its dispatcher takes a default layout as unstated)."""
    if layout is None or pxla.is_default_layout(layout, sharding, jax_core.ShapedArray(shape, dtype)):
        return None
    return layout


@contextlib.contextmanager
def collecting() -> Iterator[dict[str, jax.stages.Compiled]]:
    """Within the block, a call of a program through Dew's compile point (`OuterProgram`) compiles it over
    its arguments, shapes where a caller hands shapes (`jax.ShapeDtypeStruct`), and answers with its
    results' shapes (`shapes_of`), running nothing: the mapping it yields holds each executable by its
    program's digest (`program_digest`). A run compiled ahead compiles so the programs it runs on its
    step's results, the code that runs them called as the run calls it (`dew.training.ahead.started`)."""
    collected: dict[str, jax.stages.Compiled] = {}
    token = _COLLECTED.set(collected)
    try:
        yield collected
    finally:
        _COLLECTED.reset(token)


_LOWERING: contextvars.ContextVar[tuple[tuple[str, ...], list[tuple[str, jax.stages.Lowered]]] | None] = (
    _cache.untraced(contextvars.ContextVar("dew_lowering_programs", default=None)))


@contextlib.contextmanager
def lowering(platforms: tuple[str, ...]) -> Iterator[list[tuple[str, jax.stages.Lowered]]]:
    """Within the block, a call of a program through Dew's compile point (`OuterProgram`) traces and lowers
    it over its arguments, shapes where a caller hands shapes, and answers with its results' shapes, as a
    call within `collecting` does, compiling and running nothing: one whose arguments sit on an abstract
    mesh (the devices of a target this host is not, `generation.gpu_mesh`) lowers for `platforms`, any
    other for its own devices' backend. The list it yields holds each lowering, in the order of the calls,
    with its program's name (`OuterProgram.called`): a step lowered for another target whose programs are
    several (a host step's, `TrainerAdvanced(lower_for=)`)."""
    lowered: list[tuple[str, jax.stages.Lowered]] = []
    token = _LOWERING.set((platforms, lowered))
    try:
        yield lowered
    finally:
        _LOWERING.reset(token)


type Around = Callable[["OuterProgram", jax.stages.Compiled, tuple, dict], contextlib.AbstractContextManager]
"""What `running` runs each call's executable inside: given its program, the executable and the call's
arguments (its static ones among them), a context."""

_RUNNING: contextvars.ContextVar[tuple[Around, ...]] = _cache.untraced(
    contextvars.ContextVar("dew_running_programs", default=()))


def _ran(program: OuterProgram, executable: jax.stages.Compiled, args: tuple, kwargs: dict
         ) -> contextlib.AbstractContextManager:
    """The contexts every enclosing `running` block runs `executable`, `program`'s for these arguments,
    inside, the outermost first, each entered here, at the call, not at the caller's `with`, which leaves
    them; none outside any."""
    stack = contextlib.ExitStack()
    with stack:
        for around in _RUNNING.get():
            stack.enter_context(around(program, executable, args, kwargs))
        return stack.pop_all()


@contextlib.contextmanager
def running(around: Around) -> Iterator[None]:
    """Within the block, each executable a call through Dew's compile point runs over arrays (one its
    program keeps, one compiled over shapes, one taken, or one compiled at the call) runs inside
    `around(program, executable, args, kwargs)`, and inside every enclosing block's, the outermost first: an
    admission that refuses it by raising as it enters (a host run's rollout's, `dew.training.rollout
    .programs_admitted`), or a profiled trial's record of what it ran (`dew.training.planning.Trials
    .profiled_programs`); an executable fetched to be called later (`OuterProgram.executable`) as it is
    handed over. Nothing else of the call changes, and a call within `lowering`, which runs nothing, enters
    none."""
    token = _RUNNING.set((*_RUNNING.get(), around))
    try:
        yield
    finally:
        _RUNNING.reset(token)


def _abstractly_placed(tree) -> bool:
    """Whether a leaf of `tree` sits on an abstract mesh: a target's devices this process holds none of."""
    return any(isinstance(getattr(leaf, "sharding", None), NamedSharding)
               and isinstance(leaf.sharding.mesh, AbstractMesh) for leaf in jax.tree.leaves(tree))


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


_TOGETHER: contextvars.ContextVar[dict[tuple[int, Hashable], _Lowering] | None] = _cache.untraced(
    contextvars.ContextVar("dew_programs_compiled_together", default=None))


@contextlib.contextmanager
def compiled_together() -> Iterator[None]:
    """Within the block, a call of a program through Dew's compile point (`OuterProgram`) answers with its
    results' shapes (`shapes_of`), running nothing, and one whose executable the program keeps none of is
    traced and lowered on this thread, under its contexts, as the call would be; as the block ends,
    every lowering is compiled at once (`report.compiled_at_once`: XLA's compiles in threads of their
    own, a spill's refusal relowered here) and kept by its program under its call's key, so the same
    call after the block runs it, compiling nothing: a scoring task's programs compiled before its
    passes (`dew.decision.task.Decide.compile_scoring`). Each call's compile is its program's as `_kept`
    reserves it, and a call of a key this block already lowered lowers it once; a block waits on no
    compile it does not own (a key another thread reserved answers its call's traced shapes), and a block
    within another is the outer one's, so no two blocks wait on each other. A block that raises compiles
    nothing, and a compile that fails fails every call waiting for it, the program keeping none of them."""
    from dew.nn.kernels.templates import report

    if _TOGETHER.get() is not None:
        yield
        return
    lowerings: dict[tuple[int, Hashable], _Lowering] = {}
    token = _TOGETHER.set(lowerings)
    try:
        try:
            yield
        finally:
            _TOGETHER.reset(token)
        held = list(lowerings.values())
        executables = report.compiled_at_once([
            (call.lowered, None, functools.partial(call.program._relowered, call.args, call.kwargs,
                                                   call.relowered))
            for call in held], [call.kept_from for call in held])
    except BaseException as failure:
        for call in lowerings.values():
            call.program._released(call.key, call.pending, failure)
        raise
    for call, executable in zip(held, executables, strict=True):
        settled = _accepted(call.kept_from, call.lowered, call.relowered, call.refused, call.reads)
        call.program._settle(call.key, call.pending, executable, settled, call.args, call.kwargs)
    # Heard once every compile is settled, so a listener that raises leaves no call waiting.
    for call, executable in zip(held, executables, strict=True):
        _heard(call.program, call.kept_from[-1] if call.kept_from else call.lowered, executable)

@dataclasses.dataclass
class _Kept:
    """An executable a program keeps (`OuterProgram._kept`) with what it was kept by: the facts its trace read
    (`reads`), the refusals it was last found to hold under (`under`, `report.refusal_snapshot`), the compile
    that settled it (`reserved`, `OuterProgram._compiles`), whose bound lets it go, and, compiled within
    `collecting`, the digest a collection holds it by and its outputs' weak types as its compile's trace gave
    them. Every compile's future answers with one (`_reserved`), so its facts go wherever it does."""

    executable: jax.stages.Compiled
    reads: Facts
    under: tuple
    reserved: tuple[Hashable, tuple]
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
    other fact it read answers now as it did (`_facts.still`). What an executable, a begun compile or a
    program compiled over shapes of it is taken by: a refusal of another launch none of it (rows 12311,
    12328: the whole registry keyed every program, so any refusal compiled each again, an evaluation's spill
    the training step), any other fact that moved compiling it again, as the registry's key did (their
    review's P0s: judged by the live registry, and by the refusals alone)."""
    from dew.nn.kernels.templates import report

    refused, others = _apart(reads)
    with report.reading(refusals):
        if not _facts.still(refused):
            return False
    return _facts.still(others)


def _holding(kept: Sequence[_Kept], refusals: tuple) -> _Kept | None:
    """The one of `kept`, a key's, that a call under `refusals` (`report.refusal_snapshot`) runs: one found
    to hold under them whose other facts answer still (`_Kept.others`, none for most programs), else one its
    trace's facts hold under them (`_holds`), found so from here on; None where none does. A key keeps one a
    refusal scope its calls ran in, so two scopes in turn compile none again. Asked outside the program's
    lock, whose fact readers may call the program."""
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
    """The key a compile within `collecting` is kept by beside a call's (`OuterProgram._kept`): its call's
    abstract signature (`OuterProgram.abstract_of`), which a later call over arrays alike in it reaches,
    tracing nothing (`OuterProgram._shaped_for`)."""

    abstract: Hashable


class _Resettled(Exception):
    """A compile reserved under one key kept under another (`OuterProgram._settle`): the key of the refusals
    its kept program traced under, which its waiters, joined on the reservation's, look past."""


def _accepted(kept_from: list[jax.stages.Lowered], lowered: jax.stages.Lowered, relowered: Relowered,
              refused: tuple, reads: Facts) -> tuple[jax.stages.Wrapped | None, tuple, Facts]:
    """The jit, refusals and facts read of the lowering a compile kept (`kept_from`'s, else `lowered`): a
    relowering's, or None, `refused` and `reads`, those `lowered` traced under and read, where it kept
    `lowered` (a relowering it discarded, one launching every refused config again, is no program it runs:
    theme K01-e's review P0)."""
    accepted = kept_from[-1] if kept_from else lowered
    return next(((fresh, under, read) for fresh, relowering, under, read in relowered
                 if relowering is accepted), (None, refused, reads))


_PASSING: contextvars.ContextVar[bool] = contextvars.ContextVar("outer_program_passing", default=False)
"""Whether an `OuterProgram`'s trace, which the algebra pass reads whole, encloses the current call."""


def release() -> None:
    """Drop every live program's compiled executables (`OuterProgram.released`), as `jax.clear_caches`
    drops jit's own, what else keeps a lowering whose live module keys JAX's loaded executable of it
    (`held_until_release`), and the programs `program` made: XLA:CPU maps each executable's code into the
    process, and a program keeps up to `OuterProgram.CACHED` of them for as long as it lives, past a cache
    JAX clears. A process that compiles on and on (a test suite) frees the mappings this way; each program
    compiles again at its next call. No executable is held past its owner (a plan's step, a fit search's
    programs until it settles): a later trainer of the process reads its step back from the persistent
    compilation cache."""
    # A snapshot taken under the lock, each holder asked outside it: a holder registers under its own lock
    # (`candidate_for` takes `_HOLDERS_LOCK` within `_KEEPING`), so a release that asked it within ours
    # would take the two the other way round.
    with _HOLDERS_LOCK:
        holders = list(_HOLDERS)
    for holder in holders:
        holder.released()
    _program.cache_clear()


class OuterProgram:
    """`function` jitted (`jax.jit`, under `arguments`), every compile of it read through the kernel
    templates' reports (`dew.nn.kernels.templates.report.compiled`): where a launch's kernel spills, its
    config is refused and the function traced afresh, by a new jit of a new callable past JAX's trace
    cache, and compiled once more, the launch's derivation taking the next config. Called as its jit
    is, it runs the executable that what jit keys its own on chooses (`key_of`): the static arguments,
    the others' structure, shapes, dtypes and placements, and the trace context, the `CACHED` latest compiled;
    `lower` and `trace` are its jit's. Called within another trace (a `jax.grad`, a `jax.vmap`, an
    enclosing jit), it is its jit, which the enclosing program compiles as its own."""

    CACHED: ClassVar[int] = 4096
    """The compiles a program keeps, in flight or settled, the least recently used let go first, so its cache
    is bounded as jit's is (row 3326)."""

    def __init__(self, function: Callable, **arguments):
        self.function, self.arguments = function, arguments
        # Its jits, each by the abstract key of the one call its trace was validated for (`abstract_of`: its
        # shapes, trace context and the refusals it read), the most recent `JITS_HELD` (`_held_jit`).
        self._jits: collections.OrderedDict[Hashable, jax.stages.Wrapped] = collections.OrderedDict()
        # The facts each program its jits traced read, by the program's jaxpr, the one JAX's trace cache
        # answers a later trace by the jit with (`_stable_trace`): held once its trace returns, so a trace
        # answered by a program whose facts are not held (another thread's, between JAX's cache taking it and
        # its trace returning) is no program a call takes (row 12296's review P0).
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
        # key and a lookup (row 3326), and where a refusal moved the registry since, the refusals its trace
        # read (`_holding`). A compile within `collecting` is kept by its call's abstract signature too
        # (`_Shapes`), which a later call over arrays alike in it runs, tracing nothing (`_shaped_for`): a
        # run's startup compiles a host step's programs over its state's shapes, and its steps run them (a
        # host step compiled ahead, `dew.training.compiler`). A call whose arrays differ in any of it (a
        # sharding the shapes did not state) misses and traces; it never runs another program's executable.
        self._kept: dict[Hashable, tuple[_Kept, ...]] = {}
        self._collected = False
        self._compiling = threading.Lock()
        held_until_release(self)

    def released(self) -> None:
        """Drop every executable it keeps (`release`), each compiled again at its next call."""
        with self._compiling:
            self._compiles.clear()
            self._kept.clear()
            self._collected = False

    def _jitted(self) -> jax.stages.Wrapped:
        """Its jit, of a callable of its own, past JAX's trace cache (a relowering's, `compiled`)."""
        return jax.jit(_fresh(self.function), **self.arguments)

    JITS_HELD = 8
    """The jits it holds, each the one call's it was validated for (`_validated`), the least recently taken
    let go past it."""

    def _held_jit(self, key: Hashable) -> jax.stages.Wrapped | None:
        """The jit whose trace was validated for the call of abstract key `key` (`_validated`), None where
        none was: read, never claimed, so a call at another key traces by a jit of its own and a held jit
        only ever answers its own call, from JAX's trace cache (theme K01-e's reviews' P0s: a held jit traced
        at a new shape cached the program another thread's refusal made, for every call it answered)."""
        with self._compiling:
            held = self._jits.get(key)
            if held is not None:
                self._jits.move_to_end(key)
            return held

    def _held_key(self, args: tuple, kwargs: dict) -> Hashable | None:
        """The key a jit is held by for a call of `args` and `kwargs` (`abstract_of`), None for a call within
        another trace, which holds none: its trace is the enclosing one's, whose key it cannot read (its
        values tracers, and JAX's concrete mesh refused within it). A refusal is none of it: a trace its
        cache answers is taken where its program's facts hold (`_programs`)."""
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
        """Its trace of a call by `held`'s jit, its program the algebra pass's (`algebra.rewritten_program`),
        so its lowering, its trace, its executable and every relowering read one program
        (docs/design/algebra.md §6.7): the pass reads the trace jit made, which lowers as it is where no
        rule changes it; a program a rule changes lowers from its rewritten program, never traced again
        (`program.traced_as`). Its switch is in JAX's trace context, so a held program traces afresh as it
        changes. A program called within the trace is part of this one, which the pass reads whole
        (`_nested`). Within a block certifying aside, the launches an outermost program's trace reaches
        settle before it is lowered, the program traced afresh past a refused config by a jit of its own,
        past JAX's trace cache (`_jitted`; `report.settled_trace`), so it lowers once; a program traced
        within another's (a launch's own, as its capture traces it) settles nothing mid-trace. Beside its
        trace, the jit that made it and the launches refused as it traced (`held`'s, a settle's own retrace's,
        or, where its settle refused only configs their derivations offer again, the refusals after it; with
        those its derivations refused and stepped past as they took their configs, `report.refusals_read`),
        and the program its jit traced, before the pass reads it (the one JAX's trace cache
        answers that jit with again, `_stable_trace`). Each trace reads those refusals alone and its own
        (`report.reading`), never another thread's recorded as it traces, so the program a jit's trace cache
        keeps is the one they make; `held`'s, where it is a held jit (`frozen`), none of its own, its cache
        only ever its key's: where its trace recorded one, the refusal that ended it taking nothing
        (`report.ReadingRefused`)."""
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
            if made is held and (after := report.kept_since(held[1])) is not None:
                # Its settle refused only configs their derivations offer again (`report.keep_refusal`): the
                # trace is the one a trace under those refusals makes, its jit made under them.
                made = (held[0], after)
            elif (stepped := report.refusals_read(reads[-1], traced.jaxpr)) is not None:
                # Its derivations stepped past refusals of their own as they took their configs: the trace is
                # the one a trace under them makes, raced by no other thread's (`_stable_trace`).
                made = (made[0], stepped)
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
        """A jit of it within another trace, the enclosing program's own options the ones it compiles under,
        as JAX takes compiler options on the outermost jit alone: as written where the pass reads the
        enclosing program whole (`_PASSING`; one of these, `_traced`); rewritten as it traces where it does
        not, so a transformation outside it (`jax.grad` of it within a plain `jax.jit`) reads the pass's
        program, the templates' derivatives among it (row 3450)."""
        arguments = {name: value for name, value in self.arguments.items() if name != "compiler_options"}
        return jax.jit(_fresh(self.function if whole else self._rewriting), **arguments)

    def _held_call(self, mode: Hashable, made: Callable[[], jax.stages.Wrapped], args: tuple, kwargs: dict):
        """A call within another trace or under an eager transformation by the jit it holds for `mode`
        (`made`'s, `_nested_jits`), so every call alike shares one program, which lowers once however many
        layers call it. Its trace is taken first, its facts by the program it made (`_programs`): those its
        trace read where its function ran, recorded into the recordings open there; those a trace JAX's cache
        answered with read when it was made, read again; and that program is the one the call binds
        (`_bound`), never its jit's cache looked up again, which a concurrent trace at its signature may have
        answered otherwise between. A program JAX's cache answers with whose facts are not held (another
        thread's trace not yet returned) or answer otherwise now (a refusal it read moved, its launches
        reading the enclosing trace's) answers no call: the call runs a jit of its own, and the held one is
        let go for the next; a trace that ran is taken as it ran (a fact it read under a context of its own
        answers otherwise outside it). A trace whose facts were another signature's, or not yet held where a
        second caller took it, answers no call (row 12296's reviews' P0s)."""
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
        binds it (`jax._src.pjit`'s: its constants, then its dynamic arguments flattened as its trace took
        them, a static position counted from the end as jit counts it, its placements and options its own)."""
        from jax._src import pjit as jax_pjit

        static = {at + len(args) if at < 0 else at for at in self.numbers}
        dynamic = tuple(arg for at, arg in enumerate(args) if at not in static)
        named = {name: value for name, value in kwargs.items() if name not in self.names}
        outputs = jax_pjit.jit_p.bind(*traced._consts, *jax.tree.leaves((dynamic, named)), **traced._params)
        return jax.tree.unflatten(traced.out_tree, outputs)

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
            target = platforms if _abstractly_placed((args, kwargs)) else None
            lowered = traced.lower(lowering_platforms=target)
            lowerings.append((self.called, lowered))
            return _outputs(lowered.out_info, _weak_types(traced))
        # The launches refused, read once a call: the executable it runs is found holding under one snapshot
        # (theme K01-e's review P0).
        refusals = report.refusal_snapshot()
        if (collected := _COLLECTED.get()) is not None:
            shapes = _Shapes(self.abstract_of(args, kwargs))
            # Compiled once over these shapes: a pass over shapes again (a host step's next step's, whose
            # state its first returned; another collection's in this process) takes the one it keeps where
            # its trace's facts hold (`_holding`), and its collection records it as the compile recorded it
            # in the first.
            kept = _holding(self._kept.get(shapes, ()), refusals)
            if kept is None:
                executable, digest, weak_types, (_, refused, reads) = self._compiled_digested(*args, **kwargs)
                kept = _Kept(executable, reads, refused, (shapes, refused), digest, weak_types)
                settled: Future[_Kept] = Future()
                settled.set_result(kept)
                with self._compiling:
                    self._compiles[kept.reserved] = settled
                    self._kept_under(shapes, kept)
                    self._collected = True
                    self._bounded()
            _facts.replay(kept.reads)
            executable = kept.executable
            if kept.digest is not None:
                collected[kept.digest] = executable
            # Each result with the weak type its compile's own trace gave it, never a trace again (row 11766:
            # a trace after a settle's own missed JAX's cache and traced every program twice).
            return _outputs(executable.out_info, kept.weak_types)
        key, dynamic, named = self.key_of(args, kwargs)
        if (together := _TOGETHER.get()) is not None:
            return self._together(together, (key, refusals), args, kwargs)
        return self.invoked(self._resolved(key, args, kwargs, refusals), args, kwargs, *dynamic, **named)

    def resolved(self, *args, **kwargs) -> tuple[jax.stages.Compiled, tuple, dict]:
        """The executable a call with these arguments runs and the operands it runs it on, its dynamic
        arguments (`key_of`): what an ordinary call takes (`_resolved`), so a caller that runs it on its own
        (`invoked`; a TPU timer, `dew.telemetry.benchmark`) runs the program a call would, one a compile
        within `collecting` kept among them (row 14273: fetched by its key alone, it compiled again)."""
        from dew.nn.kernels.templates import report

        refusals = report.refusal_snapshot()
        key, dynamic, named = self.key_of(args, kwargs)
        return self._resolved(key, args, kwargs, refusals), dynamic, named

    def _resolved(self, key: Hashable, args: tuple, kwargs: dict, refusals: tuple) -> jax.stages.Compiled:
        """The executable a call under `key` runs: the one kept under it, else one a compile within
        `collecting` kept for a call alike in its abstract signature (`_shaped_for`), else compiled
        (`_kept_for`); the facts its trace read replayed, which no trace of this call reads (`_settle`), its
        executable read once, so what its `running` blocks admit is what runs, a guided replacement past it
        (`guided`)."""
        kept = _holding(self._kept.get(key, ()), refusals)
        if kept is None:
            kept = (self._shaped_for(key, args, kwargs, refusals)
                    or self._kept_for(key, args, kwargs, refusals))
        _facts.replay(kept.reads)
        return kept.executable

    def _shaped_for(self, key: Hashable, args: tuple, kwargs: dict, refusals: tuple) -> _Kept | None:
        """What a compile within `collecting` kept for a call alike in its abstract signature (`_Shapes`),
        kept from here on under this call's `key` too and run, tracing nothing; None where none was, or its
        trace's facts hold no longer under `refusals` (`_holding`). A later call alike in it under another
        key (an array its last step committed where the first call's was not, or placed under an equal
        sharding of another object) runs it, where it compiled the program again (a host step's EMA update at
        its second step)."""
        if not self._collected:
            return None
        shapes = _Shapes(self.abstract_of(args, kwargs))
        kept = _holding(self._kept.get(shapes, ()), refusals)
        if kept is None:
            return None
        with self._compiling:
            if kept not in self._kept.get(shapes, ()):
                return None
            self._compiles.move_to_end(kept.reserved)
            self._kept_under(key, kept)
            self._bounded()
        return kept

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
        the dynamic arguments alone, as a caller that calls it every step does, building no dispatch key,
        each call within the contexts of the `running` blocks it runs in (`ran`)."""
        return self.resolved(*args, **kwargs)[0]

    def invoked(self, executable: jax.stages.Compiled, args: tuple, kwargs: dict, /, *dynamic, **named):
        """Call `executable`, fetched for these arguments (`executable`), on `dynamic` and `named` inside
        every enclosing `running` block's contexts, entered here, as a call through the program enters them
        (row 8480: a rollout's executables fetched once and called each step, `dew.rl.simulator`, `Fetched`,
        a server's `dispatched`, ran past its admission and a trial's record), its first run taken as run
        once it completes (`dew.communicators.called`): the one call of a fetched executable."""
        with _ran(self, executable, args, kwargs):
            return communicators.called(executable, lambda: executable(*dynamic, **named))

    def _reserved(self, key: tuple[Hashable, tuple]) -> tuple[Future[_Kept], bool]:
        """The compile kept under `key` (a call's key and the refusals it began under) and whether this caller
        owns it: a future its owner settles (`_keep`, `_released`), reserved where none is, or where the one
        settled holds no longer under them (`_holds`: a fact its trace read answering otherwise), let go with
        the executable it kept; the bound `CACHED` held over everything it keeps (`_bounded`); the map alone
        held, so calls of other keys compile at once. A settled compile is judged outside the lock, whose fact
        readers may call the program (its review's P0), and let go where it is still the reservation."""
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

    def _lowered_aside(self, args: tuple, kwargs: dict, relowered: Relowered
                       ) -> tuple[jax.stages.Lowered, tuple[bool, ...], tuple, Facts]:
        """The call's program lowered, its launches certified aside while it traces
        (`report.certifying_aside`), and lowered afresh (`_relowered`) for as long as it launches a refused
        config (`report.refused_in`), each refused launch's derivation stepping past its config and certifying
        the next in turn: its own certifications' refusals, or another caller's committed after its trace took
        the config (row 8603: another thread's drain left this program compiling at it). A relowering that
        launches a config refused before again (a derivation reading no refusal, a pin's) is its compile's to
        read (`report.settled`). Beside it, its outputs' weak types and the launches refused as its program
        traced and the facts it read (its last relowering's, else its trace's)."""
        from dew.nn.kernels.templates import report

        traces: list[tuple[jax.stages.Traced, tuple, Facts]] = []

        def lowered() -> jax.stages.Lowered:
            traces.append(self._snapshot_trace(args, kwargs))
            return traces[-1][0].lower()

        program = report.lowered_aside(lowered, lambda: self._relowered(args, kwargs, relowered),
                                       lambda lowered: lowered)
        # Its outputs' weak types, its first trace's: a relowering steps a launch's config, which changes
        # no output. Its refusals and facts the program's own: a relowering's, else its trace's.
        under, reads = next(((refused, reads) for _, relowering, refused, reads in relowered
                             if relowering is program), traces[-1][1:])
        return program, _weak_types(traces[0][0]), under, reads

    def _relowered(self, args: tuple, kwargs: dict, relowered: Relowered) -> jax.stages.Lowered:
        """A call's program traced afresh past a spill's refused config (`report.compiled`'s `relower`), on
        the thread that keeps it, each relowering with its jit and the launches refused as it traced kept in
        `relowered`."""
        traced, refused, fresh, reads = self._stable_trace(args, kwargs, fresh=True)
        relowering = traced.lower()
        relowered.append((fresh, relowering, refused, reads))
        return relowering

    def _together(self, together: dict[tuple[int, Hashable], _Lowering], key: tuple[Hashable, tuple],
                  args: tuple, kwargs: dict):
        """A call within `compiled_together`: its results' shapes, its executable reserved (`_reserved`) and
        its lowering kept for the block's compile where it owns the reservation; the
        shapes of a compile another owns, once it is done; one this block lowered, its lowering's."""
        if (lowering := together.get((id(self), key))) is not None:
            if _holds(lowering.reads, key[1]):
                _facts.replay(lowering.reads)
                return shapes_of(lowering.lowered.out_info)
            # A fact its lowering's trace read answers otherwise now (its review's P0): the call lowered
            # afresh, the lowering the block compiles under its reservation.
            traced, refused, reads = self._snapshot_trace(args, kwargs)
            lowered = traced.lower()
            together[id(self), key] = dataclasses.replace(
                lowering, lowered=lowered, args=args, kwargs=kwargs, refused=refused, reads=reads,
                relowered=[], kept_from=[])
            return shapes_of(lowered.out_info)
        pending, owner = self._reserved(key)
        if not owner:
            # Another's compile, done or not: its shapes as the call traces, none waited for; a done one's
            # where its trace's facts hold (`_holds`), read again.
            if pending.done() and pending.exception() is None and _holds((kept := pending.result()).reads,
                                                                          key[1]):
                _facts.replay(kept.reads)
                return shapes_of(kept.executable.out_info)
            return shapes_of(self.trace(*args, **kwargs).out_info)
        try:
            traced, refused, reads = self._snapshot_trace(args, kwargs)
            lowered = traced.lower()
        except BaseException as failure:
            self._released(key, pending, failure)
            raise
        # A program compiled ahead or kept for this target runs as it was compiled (`taking`).
        if (ahead := taken(lowered, self.options)) is not None:
            self._settle(key, pending, ahead(), (None, refused, reads), args, kwargs)
        else:
            together[id(self), key] = _Lowering(self, key, pending, lowered, args, kwargs, refused, reads)
        return shapes_of(lowered.out_info)

    def _settle(self, reserved: tuple[Hashable, tuple], pending: Future[_Kept],
                executable: jax.stages.Compiled, settled: tuple[jax.stages.Wrapped | None, tuple, Facts],
                args: tuple, kwargs: dict, weak_types: tuple[bool, ...] = ()) -> _Kept:
        """Settle the compile reserved under `reserved` (a call's key and the refusals it began under,
        `_reserved`) with `executable`, its waiters given it, and keep it under the call's key with the facts
        its kept program's trace read and the refusals it traced under (`settled`'s, `_accepted`), reserved
        under them: the reservation's where they are its, else theirs alone, a compile that refused a
        launch's config relowering past it, which a call after it, of those refusals, runs (row 12165), and
        no call of the reservation's refusals runs a program traced past others (theme K01-e's review P0).
        Its jit (`settled`'s, a relowering's) traces under its refusals from here on; the facts its kept
        program's trace read are read again by every call it answers. What it kept (`_Kept`)."""
        fresh, refused, reads = settled
        if fresh is not None and (held := self._held_key(args, kwargs)) is not None:
            self._validated(held, fresh)
        key = reserved[0]
        accepted = (key, refused)
        kept = _Kept(executable, reads, refused, accepted, weak_types=weak_types)
        answered: Future[_Kept] = Future()
        answered.set_result(kept)
        with self._compiling:
            if accepted == reserved:
                if reserved in self._compiles:
                    self._kept_under(key, kept)
            else:
                if self._compiles.get(reserved) is pending:
                    self._compiles.pop(reserved)
                if accepted not in self._compiles:
                    self._compiles[accepted] = answered
                    self._kept_under(key, kept)
            self._bounded()
        # Its waiters, joined on its reservation: given it where it is kept under its refusals, else sent to
        # look up or compile under their own (`_Resettled`), once it is kept where it is (theme K01-e's
        # review P0: a waiter given a program traced past refusals its scope holds none of).
        if accepted == reserved:
            pending.set_result(kept)
        else:
            pending.set_exception(_Resettled(accepted))
        return kept

    def keeps(self) -> bool:
        """Whether it keeps an executable a call over arrays runs (one compiled at a call, or taken from a
        compile over shapes at one): none before its first call and once released (`released`). It says that
        one is kept, not that it is the one a call over given arguments runs: a caller reads it of a program
        called over one shape alone (a kept start's, `dew.training.distributed.start_compiling`)."""
        with self._compiling:
            return any(self._kept.values())

    def guided(self, executable: jax.stages.Compiled, replacement: jax.stages.Compiled) -> None:
        """`executable`, one this program holds, replaced by `replacement`, its compile again guided by a
        profile of its runs (AutoPGLE's, `dew.training.planning.guided_compile`), wherever the program holds
        it (kept, ready to run, or compiled over shapes) under the same key: its calls run the guided one
        from here on. A replacement of other inputs' or outputs' types, placements or layouts, leaf by leaf,
        is refused, as a guided compile is the same program. A collection (`collecting`) holding `executable`
        by its digest keeps it."""
        # Their leaves: a tree's static data may hold a closure each trace makes anew (a forward's pullback,
        # `jax.vjp`'s), the same function of another object.
        def stated(compiled):
            return {name: jax.tree.leaves(tree) for name, tree in (
                ("inputs", compiled.in_avals), ("input formats", compiled.input_formats),
                ("outputs", compiled.out_info), ("output formats", compiled.output_formats))}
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
            self._compiles.pop(key, None)
        if not pending.done():
            pending.set_exception(failure)

    def compiled(self, *args, **kwargs) -> jax.stages.Compiled:
        """The program over these arguments, compiled through the kernel templates' reports, lowered afresh
        where a kernel spills; one a block hands by its fingerprint (`taking`) runs that executable, its
        lowering what proves it the program: a caller that compiles a call itself (a server choosing its
        state's layout) is handed it as a call is; the facts its kept program's trace read read again, a
        compile begun aside (`compiling`) tracing none here."""
        executable, _, _, (_, _, reads) = self._compiled_digested(*args, **kwargs)
        _facts.replay(reads)
        return executable

    def _compiled_digested(self, *args, **kwargs) -> tuple[jax.stages.Compiled, str | None, tuple[bool, ...],
                                                           tuple[jax.stages.Wrapped | None, tuple, Facts]]:
        """`compiled`, the digest its collection holds it by where it compiles within `collecting` (None
        elsewhere, and for a program none can state), and its trace's outputs' weak types: its
        tracing, lowering and compile one compile's work in JAX's events (`telemetry.compiles.spanning`), the
        backend its executable targets stated on the span once it is compiled, which a ledger of what a block
        compiled reads by backend (`dew.training.compiler.HostStartup`); and its kept program's jit, the
        launches refused as it traced (`_accepted`), which its reservation is kept under (`_settle`), and the
        facts its trace read."""
        with spanning(self.called) as span:
            executable, digest, weak_types, settled = self._compiled_spanned(span, args, kwargs)
            span.executable = executable
        return executable, digest, weak_types, settled

    def _compiled_spanned(self, span: Span, args: tuple, kwargs: dict
                          ) -> tuple[jax.stages.Compiled, str | None, tuple[bool, ...],
                                     tuple[jax.stages.Wrapped | None, tuple, Facts]]:
        """`_compiled_digested`'s compile, its `span` told whether it built its executable."""
        from dew.nn.kernels.templates import report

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
        if begun is not None and (lowered is begun.lowered
                                  or program_key(begun.lowered) == program_key(lowered)):
            first = begun.attempt.result()
        kept_from: list[jax.stages.Lowered] = []
        executable = report.compiled(lowered,
                                     relower=functools.partial(self._relowered, args, kwargs, relowered),
                                     first=first, kept_from=kept_from)
        span.built = True
        # The program kept, a relowering's past the trace its refused config is in, or its own.
        settled = _accepted(kept_from, lowered, relowered, refused, reads)
        lowered = kept_from[-1] if kept_from else lowered
        # A program no file can hold (its trees hold a node no process names: a pullback's closure) is
        # collected by no digest; a call over arrays alike still runs it (`_Shapes`).
        digest = None
        if (collected := _COLLECTED.get()) is not None and (
                digest := stated_digest(lowered, self.options)) is not None:
            collected[digest] = executable
        _heard(self, lowered, executable)
        return executable, digest, weak_types, settled

    def lower(self, *args, **kwargs) -> jax.stages.Lowered:
        """The call's program lowered as its compile lowers it (`_lowered_aside`): its launches certified
        aside while it traces, on the compile threads, and lowered afresh past a refused config. Traced and
        lowered alone, each launch certified in turn on the tracing thread: a prepare's lowerings took 64 s
        of a tiny GPT-OSS's 246 s that way (row 5556, `tests/test_gpu_flows.py` sinks, sinks-probe3)."""
        return self._lowered_aside(args, kwargs, [])[0]

    def trace(self, *args, **kwargs) -> jax.stages.Traced:
        return self._snapshot_trace(args, kwargs)[0]

    def _snapshot_trace(self, args: tuple, kwargs: dict) -> tuple[jax.stages.Traced, tuple, Facts]:
        """A call's trace, the launches refused as it traced (`report.refusal_snapshot`) and the facts it
        read, its jit their own call's (`_held_jit`), as JAX's trace cache keys on none of them: a trace
        after a seeded refusal derives past it (row 12165)."""
        traced, refused, made, reads = self._stable_trace(args, kwargs, fresh=False)
        if (key := self._held_key(args, kwargs)) is not None:
            self._validated(key, made)
        return traced, refused, reads

    def _stable_trace(self, args: tuple, kwargs: dict, *, fresh: bool
                      ) -> tuple[jax.stages.Traced, tuple, jax.stages.Wrapped, Facts]:
        """A trace whose launches read one snapshot of the refusals, the jit that made it and the facts it
        read beside it (a held jit's trace JAX's cache answered, which reads none anew, those of the program
        it answered with, `_programs`, read again into every open recording, `_facts.replay`; one answered
        with a program whose facts are not held, or answer otherwise now, traced again by a jit of its own):
        traced again where another thread refused a launch as it traced, until none did, refusals only adding
        of finitely many; a settle's retrace's (`_traced`) its own. Its jit the one validated for this call
        under the snapshot (`_held_jit`), else one of its own, which `fresh` takes always (a relowering's,
        past JAX's trace cache). A raced trace's routes are withdrawn (`withdrawn`), and a validated jit
        whose trace read other refusals let go (`_invalidated`); a held jit's trace that records a refusal
        ends taking nothing (`report.ReadingRefused`), traced again by a jit of its own."""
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
                    # JAX's trace cache answered the held jit (a jit of its own traces always) with a
                    # program whose facts are not held (another thread's trace not yet returned) or answer
                    # otherwise now: let go, traced by a jit of its own. A trace that ran is taken as it
                    # ran: a fact it read under a context of its own (a GPU it assumes) answers otherwise
                    # outside it.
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
        """The key of the executables a call runs, and the arguments the executable takes, the static
        ones dropped. It holds what jit keys on: the trace context, with its abstract mesh, and the
        concrete mesh in place (`jax.sharding.get_mesh`), so a mesh of the same shape over other devices
        compiles its own executable. The launches refused are none of it: an executable it keeps holds
        the refusals of the launches its trace read (`_holding`), so a refusal of another launch leaves it
        standing (rows 12311, 12328)."""
        return self._keyed(args, kwargs, _signature)

    def abstract_of(self, args: tuple, kwargs: dict) -> Hashable:
        """What a call over these arguments lowers from, arrays or their shapes alike: `key_of`'s key with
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


def trace_context() -> TraceContext:
    """What a trace reads of this thread's context beside its function and its arguments' types: the key a
    trace kept outside the compile point is held by (a step's candidates, `dew.training._candidates`; a
    fused region's written program, `dew.algebra.fusion`). What JAX keys a trace on (its configuration's
    traced states, Dew's own run precision among them, its meshes and contexts, and Dew's contexts but those
    a trace records into, `_cache.RECORDING`), and the concrete mesh in place, read as it stands within a
    trace too (where `jax.sharding.get_mesh` refuses); what a model reads from the step's own entry, by value
    (`dew.nn.sharding.trace_context`, the declared axes' table frozen and the stage-local sites, in place of
    the variables that entry sets anew, `sharding.STATED`); every other context variable set in this context
    but those no trace reads (`_cache.untraced`, and Python's decimal context); the logical axis rules Flax
    holds; the environment's variables of Dew's own, each value by its contents (`_facts.stated`); and whether
    XLA's flags ask for deterministic operations (`_devices.deterministic_ops_requested`), which no `DEW_`
    variable holds and kernel selection reads where it selects (FlashAttention's and cuDNN's eligibility),
    not under the trace's target, so a trace kept under one setting would serve the other. The process's
    facts a trace reads (`_facts.traced_fact`) are no part of it: each is answered where a trace asks
    it, under the trace's own target, and one read outside a trace may have no answer (a compile-only GPU
    mesh's devices hold no memory statistics); a caller whose trace reads one names it beside this key (the
    compiles' refusals, `report.refusal_snapshot`). A value it leaves out costs a trace, never a program
    traced under other state."""
    import decimal
    import os

    from flax import linen as nn
    from jax._src import mesh as mesh_lib

    from dew._devices import deterministic_ops_requested
    from dew.nn import sharding

    # Read as no trace records into (`_cache.unrecorded`, the one owner of `RECORDING`'s defaults), so the key
    # holds alike under every receipt around it.
    with _cache.unrecorded():
        traced = jax_config.trace_context()
    variables = sorted(((variable, stated(value)) for variable, value in contextvars.copy_context().items()
                        if variable not in _cache.UNTRACED | sharding.STATED
                        and not isinstance(value, decimal.Context)),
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
    unknown = [(variable, value) for variable, value in scoped if variable not in settings]
    if unknown:
        empty = contextvars.Context()
        if any(empty.run(variable.get, _UNSET_CONTEXT) is not value for variable, value in unknown):
            return None
    active = dict(scoped)
    assumed = generation.assumption()
    assumed = None if assumed is None else (assumed.generation, assumed.interpreted, assumed.portable)
    # Of the trace's Dew variables, those Dew reads (`dew._environment.VARIABLES`): a variable no code of
    # Dew's reads, a probe's or a process's own, changes no price (row 15720).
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
    """Only typed selector data; an unknown extension value or a callable cannot name a store entry."""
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


def held_context() -> Hashable:
    """The key a trace kept outside the compile point is held by, beside what it is of: the state a trace
    reads of this thread's context (`trace_context`) and the launches the compiles refused, which a
    template's legality reads as the call traces (`report.refusal_snapshot`, a process's fact a trace reads
    and a caller names beside the trace's state). A step's candidates (`dew.training._candidates`) and the
    algebra's held kernel decisions (`fusion.choice_context`, the derivation's context beside it) are each
    held by it, so a fact added to it reaches both; a launch's derived config is keyed by what its
    derivation reads (`report.derivation_inputs`, `templates.base`)."""
    from dew.nn.kernels.templates import report

    return trace_context(), report.refusal_snapshot()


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
    dtype and weak type (its abstract value, a key array's among them), its sharding and its device-local
    layout where it is no default, each as its shape (`shapes_of`), so a call over arrays and one over their
    shapes share it, an array no one committed to its devices lowering as an unplaced shape does, and a
    lowering over one layout is never taken for an array of another (the morning audit of 2026-11-16: a
    begun compile over a default layout taken for a column-major array, which its executable refused);
    another value's type, shape and dtype. A float0 (a zero tangent's) is its shape alone, a host value or
    its shape: no device holds one, and JAX hands a program's float0 result back as a host value, which a
    pass over shapes knows by its shape (a host step's pullback's cotangent, `dew.training.compiler`)."""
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
    """`function` jitted with the XLA options a program compiles with (`compiler_options`), and, where it is
    part of a training step, the step's own beside them (`step`, `dew.training.memory.step_compiler_options`),
    with the rest of `jax.jit`'s `arguments` (its static arguments, the arguments it donates, its placements,
    a tree of formats among them), compiled through the kernel templates' reports (`OuterProgram`), which
    choose each lowering's GEMM backend from its own dots (`compiling.targeted`): one program for each
    function, options and arguments, which every call with the same reuses. Every outer program Dew compiles
    is one of these, a task's, an autoencoder's, a metric's, a load's, a server's (its steps,
    `dew.inference.serving_kernel.decode_programs`, their own options as `step`) or a simulator's, but those
    whose owner keeps them: an objective's (`Objective.program`, for what runs its modules, a rollout over an
    environment included), and a closure's or a bound method's a run makes (`owned_program`)."""
    options = merged(compiler_options(), step)
    return _program(
        function, tuple(sorted(options.items())),
        static_argnums=arguments.get("static_argnums"),
        static_argnames=arguments.get("static_argnames"), donate_argnums=arguments.get("donate_argnums"),
        donate_argnames=arguments.get("donate_argnames"),
        in_shardings=_Placed.of(arguments["in_shardings"]) if "in_shardings" in arguments else None,
        out_shardings=_Placed.of(arguments["out_shardings"]) if "out_shardings" in arguments else None)


def _fresh[**P, R](function: Callable[P, R]) -> Callable[P, R]:
    """`function` as a callable of its own, which JAX's trace cache keys anew (it keys a trace on the function
    a jit wraps): a jit of it traces afresh where one of `function` would read a trace held from before. Each
    run of it marked where a call reads its facts (`_read_by`), so a trace run is told from one JAX's cache
    answered."""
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
    open recording records them; None where JAX's trace cache answered it, its function run by none, whose
    caller reads again those its cached trace read (`_facts.replay`)."""
    ran: list[bool] = []
    token = _RAN.set(ran)
    try:
        with _facts.recording() as reads:
            returned = call()
    finally:
        _RAN.reset(token)
    return returned, reads if ran else None


def _weak_types(traced: jax.stages.Traced) -> tuple[bool, ...]:
    """A trace's outputs' weak types, in their leaves' order: what an executable's `out_info` drops and its
    results over arrays keep (`_outputs`); none for an output of no array (a token's)."""
    return tuple(isinstance(aval, jax_core.ShapedArray) and aval.weak_type
                 for aval in jax.tree.leaves(traced.out_avals))


def _outputs(out_info, weak_types: tuple[bool, ...]):
    """The results' shapes a program's `out_info` states, each with its trace's weak type (`_weak_types`):
    what a pass over shapes returns, so a later call over them keys as one over its arrays does."""
    shapes = shapes_of(out_info)
    leaves = [jax.ShapeDtypeStruct(shape.shape, shape.dtype, sharding=shape.sharding, weak_type=weak)
              for shape, weak in zip(jax.tree.leaves(shapes), weak_types, strict=True)]
    return jax.tree.unflatten(jax.tree.structure(shapes), leaves)


def owned_program[**P, R](function: Callable[P, R], *, step: Mapping[str, Option] | None = None,
                          **arguments: Unpack[JitArguments]) -> OuterProgram:
    """`function` compiled as `program` compiles it, through Dew's compile point, but kept by no cache of
    Dew's: its caller holds it, and it goes with its caller's last reference. A closure or a bound method
    a run makes (its placement's, its host phases') takes this one, as `program`'s process-wide cache
    would keep it and the run it closes over (a trainer, its objective and their arrays) for good."""
    return OuterProgram(function, compiler_options=merged(compiler_options(), step), **arguments)


def jit[**P, R](function: Callable[P, R], **arguments: Unpack[JitArguments]) -> OuterProgram:
    """`function` compiled through Dew's compile point, as `jax.jit` compiles it (its static arguments, the
    arguments it donates, its placements): a plain JAX or Flax program's products, alone or with their
    elementwise consumers, run the kernel templates where their selectors give them (`dew.algebra.fusion`;
    `dew.kernels.use` names a choice), under the algebra pass, its gradients' too, whichever order
    `jax.grad` and it take. Its caller holds the program (`owned_program`)."""
    return owned_program(function, **arguments)


class Fetched:
    """`program`, of no static argument, as a host loop that calls it every step runs it: the executable of
    its first call in each trace context it is called in (`OuterProgram.executable`; a reference arm's run
    with the algebra pass off is another context), which each call after it in that context runs, so none
    builds the dispatch key a call reads from every argument (`OuterProgram.key_of`, which jit read in C++).
    A step of the loop keeps the first's shapes, dtypes and placements: its executable refuses other
    arguments, where the program would compile for them. A server's step, one executable for each size of its
    admission, runs as this does (`dew.inference.serving_kernel.dispatched`)."""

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
    # Each argument `program`'s caller left out is left to jit (an explicit placement of None is a
    # `_Placed`): jit reads static positions from static names only where it is given no positions.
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
