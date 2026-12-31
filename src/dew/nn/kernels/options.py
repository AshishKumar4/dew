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
import decimal
import enum
import functools
import importlib
import logging
import os
import secrets
import threading
import types
import weakref
from collections.abc import Callable, Collection, Hashable, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, ClassVar, NamedTuple, Protocol, TypedDict, Unpack

import jax
import numpy as np
import rime as _rime
from jax._src import api_util, config as jax_config, core as jax_core, mesh as mesh_lib, xla_metadata_lib
from jax._src.array import ArrayImpl
from jax._src.interpreters import pxla
from jax._src.layout import AutoLayoutSingleton
from jax._src.named_sharding import UnspecifiedValue
from jax.experimental.layout import Format, Layout
from jax.sharding import (
    AbstractMesh,
    NamedSharding,
    Sharding,
    is_single_device_sharding,
    make_single_device_sharding,
)

from dew import _cache, _environment, _facts, _records, _stated, communicators
from dew._coordination import Produced
from dew._devices import deterministic_ops_requested, deviceless, run_flag, xla_flag
from dew._facts import Facts, stated
from dew._interrupts import interrupts_held, interrupts_let_compiling
from dew._rime import facts as _rime_facts
from dew._stated import Unestablished
from dew.nn.kernels import refusals
from dew.nn.kernels.generation import Assumption, route_marks, withdrawn
from dew.nn.nested import staged
from dew.nn.programs import pruned, returning, traced_as
from dew.nn.qwix_rules import qwix_entry
from dew.telemetry.benchmark import UNGRAPHED_FLAG, options_of
from dew.telemetry.compiles import Span, made, measured, spanned, spanning, tracing

if TYPE_CHECKING:
    from _typeshed import DataclassInstance
    from jaxlib._jax import Device

    from dew.nn.kernels.refusals import ReadingRefused
    from dew.nn.kernels.restarts import Restart


type Option = bool | int | str
"""An XLA compiler option's value, as `jax.jit(..., compiler_options=)` takes it."""

_COMPILED_WITH: contextvars.ContextVar[tuple[Mapping[str, Option], ...]] = _cache.elided_at_default(
    contextvars.ContextVar("compiled_with", default=()))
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


DISABLED_PASSES = "xla_disable_hlo_passes"
"""XLA's option naming the passes a program compiles without, a comma-separated list (`merged`)."""

RIME_FUSION_PASS = "rime-fusion-rewriter"
"""XLA:GPU's in-process Stage 5 plain-HLO fusion pass (`DISABLED_PASSES`), separate from explicit `rime.*`
composite lowering (`RIME_COMPOSITE_PASS`)."""

RIME_COMPOSITE_PASS = "rime-composite-rewriter"
"""XLA:GPU's in-process explicit `rime.*` composite lowering pass (`DISABLED_PASSES`)."""

RIME_REWRITER_PASS = f"{RIME_FUSION_PASS},{RIME_COMPOSITE_PASS}"
"""Both in-process Rime XLA:GPU passes (`DISABLED_PASSES`), disabled together when compiling a program as
XLA writes it (a reference's truth, a library call's probe, a dense program's peak)."""


def without_pass(options: Mapping[str, Option] | None, pass_name: str) -> dict[str, Option]:
    """`options` with `pass_name` added to `DISABLED_PASSES`, preserving any passes disabled by `XLA_FLAGS`
    (`run_flag`) or `options` itself (`merged`): a program compiled as XLA writes it takes
    `without_pass(None, RIME_REWRITER_PASS)`, both Rime passes off."""
    return merged(_run_passes(), options, {DISABLED_PASSES: pass_name})


def _run_passes() -> dict[str, Option]:
    """The passes the run's own XLA_FLAGS disables (`DISABLED_PASSES`), which a program's option would
    replace; none where it names none."""
    existing = run_flag(DISABLED_PASSES)
    return {DISABLED_PASSES: existing} if isinstance(existing, str) and existing else {}


def effective_compiler_options(
    base: Mapping[str, Option] | None = None, *, gpu: bool = False,
) -> dict[str, Option]:
    """Complete effective XLA compiler options for the current scope: `base` merged with active
    `compiled_with` options (`compiler_options()`), plus `RIME_FUSION_PASS` disabled on GPU targets
    when any active kernel choice forces `'xla'`. Returns `{}` when none apply so default compile
    and dispatch keys stay unchanged."""
    values = merged(base, compiler_options())
    if gpu and any(kernel == "xla" for _, kernel in _cache.KERNEL_CHOICES.value):
        values = without_pass(values, RIME_FUSION_PASS)
    return values


def rime_passes_disabled() -> str | None:
    """The effective disabled HLO pass list for the current GPU compile scope, or None."""
    value = effective_compiler_options(gpu=True).get(DISABLED_PASSES)
    return str(value) if value else None


def compiler_options() -> dict[str, Option]:
    """The XLA options a program Dew compiles takes beyond its target's (`compiling.targeted`), for its
    `jax.jit(..., compiler_options=)`: those `compiled_with` holds open, save those the run's XLA_FLAGS
    sets itself (`run_flag`; Dew's own policy sets none of them there), but for the passes a block disables
    (`DISABLED_PASSES`), which join the run's own (`without_pass`: a block compiling as XLA writes it,
    Rime's passes off). Explicit `xla` kernel choices disable `RIME_FUSION_PASS` in `compiling.targeted`
    while keeping `RIME_COMPOSITE_PASS` active. JAX takes compiler options on a program's outermost jit
    alone, so a module's own jitted method runs under its calling program's options. It reads no device: a
    process may form a program's options before joining its peers (`jax.distributed.initialize`)."""
    scoped = [{name: value for name, value in opened.items()
               if name == DISABLED_PASSES or run_flag(name) is None} for opened in _COMPILED_WITH.get()]
    found = merged(*scoped)
    return merged(_run_passes(), found) if DISABLED_PASSES in found else found


@_facts.traced_fact
def compiler_setting(name: str) -> Option | None:
    """The option a nested trace inherits from the program compiling it."""
    value = compiler_options().get(name)
    return xla_flag(name) if value is None else value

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
            if name in (DISABLED_PASSES, BACKEND_OPTIONS) and name in found:
                entries = (entry for entry in f"{found[name]},{value}".split(",") if entry)
                # Preserve first position. Only backend entries carry replaceable values.
                value = ",".join({(entry.partition("=")[0] if name == BACKEND_OPTIONS else entry): entry
                                  for entry in entries}.values())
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
    keep_unused: bool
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
    with interrupts_held(), _HOLDERS_LOCK:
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
    constants: tuple[str, ...] | None = None
    contexts: frozenset[KernelContext] = frozenset()


type _ProgramStage = jax.stages.Lowered | jax.stages.Compiled
_IDENTITIES: weakref.WeakKeyDictionary[_ProgramStage, _Identity] = weakref.WeakKeyDictionary()
_KEYING = threading.Lock()


def _identity(lowered: _ProgramStage) -> _Identity:
    with _KEYING:
        if (held := _IDENTITIES.get(lowered)) is None:
            held = _IDENTITIES[lowered] = _Identity()
        return held


def retain_contexts(program: _ProgramStage, contexts: set[KernelContext] | frozenset[KernelContext]) -> None:
    """Keep opaque launch names valid while the lowering or its executable can report spills."""
    if contexts:
        held = _identity(program)
        with held.lock:
            held.contexts |= contexts


def compiled_contexts(lowered: jax.stages.Lowered, executable: jax.stages.Compiled) -> None:
    with _KEYING:
        held = _IDENTITIES.get(lowered)
    if held is not None:
        retain_contexts(executable, held.contexts)


def _argument_type(aval) -> tuple:
    return aval.shape, str(aval.dtype), aval.weak_type


def _untold(lowered: jax.stages.Lowered) -> tuple:
    """What `lowered`'s executable is built from that its text states nowhere: the arguments its program
    reads (`kept_var_idx`: JAX prunes one it never reads, so `x * 2` and `y * 2` of `(x, y)` are one text,
    each handed the other's executable answering the other's sum), and its results' types as JAX states
    them (a weak-typed result, `1.0`'s `~float32[]`, and a strong one, `jnp.float32(1.0)`'s, are one text
    too; an executable answers by its own program's; a token among them)."""
    kept = tuple(sorted(lowered._lowering.compile_args["kept_var_idx"]))
    return kept, tuple(str(aval) for aval in lowered._lowering.compile_args["global_out_avals"])


def program_key(lowered: jax.stages.Lowered) -> Hashable:
    """The process-local program. Keep argument types and trees even where JAX prunes an argument, and
    what its text leaves untold (`_untold`). Callbacks and hoisted constants are named only by position in
    the text, so keep the callbacks' identities and each constant's (`_constant_key`)."""
    held = _identity(lowered)
    if held.program is None:
        types = tuple(map(_argument_type, jax.tree.leaves(lowered.in_avals)))
        held.program = (text_digest(lowered), lowered.in_tree, lowered.out_tree, types, _untold(lowered),
                        host_callbacks(lowered), tuple(map(_constant_key, constants(lowered))))
    return held.program


def _constant_key(value) -> Hashable:
    """A hoisted constant (`constants`) as `program_key` holds it: a host's array (a NumPy value, which JAX
    holds as a `TypedNdArray` as it traces) by its content, which each trace computes anew (a table of
    positions: two traces of one step were two programs to every match), the executable running over its
    own equal one; a device's by its identity, whose content only a transfer reads."""
    if isinstance(value, jax.Array):
        return _cache.Same(value)
    host = np.asarray(value)
    return _fingerprint(host.dtype, host)


def _fingerprint(dtype, values: np.ndarray) -> str:
    """An array's fingerprint by its dtype (a key's own, where `values` are its data), shape and content."""
    values = np.ascontiguousarray(values)
    return _rime.blake3_array_fingerprint(str(dtype), [int(d) for d in values.shape], values.tobytes())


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
    """Hash StableHLO once without source locations, which can differ across hosts: as bytecode written
    from a copy of its module stripped of them (`mlir.location_free_bytecode`), the lowering's own untouched.
    Printing it as text cost a hundred times as much (a training step's: 168 ms against 1.4 ms)."""
    held = _identity(lowered)
    with held.lock:
        if held.text is None:
            from jax._src.interpreters import mlir

            module = lowered._lowering.stablehlo()
            with module.context:
                written = mlir.location_free_bytecode(module.operation.clone(ip=False))
            held.text = _rime.blake3_domain_bytes("dew.program.bytecode.v1", written)
        return held.text


def program_digest(lowered: jax.stages.Lowered, options: jax.stages.CompilerOptions | None = None) -> str:
    """A program's fingerprint across processes, what a program handed an executable another process compiled
    is held to before it runs (`taken`): its text's digest beside its arguments' and results' trees and its
    arguments' types (as `program_key`), its stated XLA options (`options`), and the constants JAX hoisted
    out of it by content (`constants`, `_constants_digest`), since its text takes them by place alone and its
    serialized executable holds them compiled (`jax.experimental.serialize_executable`), and what its text
    leaves untold (`_untold`). Lowerings of one program over any devices of one target agree; two agreeing
    only as JAX prunes an argument neither reads do not. Refused (`dew._stated.Unestablished`) where a tree
    holds a node no process names or the program calls a host callback (`host_callbacks`), which its text
    names by place alone: no file holds it, and each reader takes it as absent (`taken`) or, where it must
    keep it, refuses it naming why."""
    from dew.nn.kernels import compiling

    if called := host_callbacks(lowered):
        raise Unestablished(f"the program calls {len(called)} host callbacks (`jax.pure_callback`, "
                            "`jax.debug.callback`), which no executable serializes, as JAX's persistent "
                            "cache keeps no program that calls one")
    kept, global_out_avals = _untold(lowered)
    arg_types = [
        f"{shape}|{dtype}|{int(weak)}"
        for shape, dtype, weak in (_argument_type(aval) for aval in jax.tree.leaves(lowered.in_avals))
    ]
    in_tree_digest = str(_stated.stated(lowered.in_tree, "a program's arguments' tree"))
    out_tree_digest = str(_stated.stated(lowered.out_tree, "a program's results' tree"))
    untold_attrs = [
        ("kept_var_idx", ",".join(map(str, kept))),
        *((f"global_out_aval.{idx}", str(aval)) for idx, aval in enumerate(global_out_avals)),
    ]
    stated_opts = compiling.option_key(lowered, options)
    compiler_opts = [("option_key", stated_opts)] if stated_opts else []
    # JAX lowers a program for Rime's PJRT plugin as for XLA's CUDA backend, and both number their devices
    # from 0, so the compiler is the executable's: XLA's, as every fingerprint before Rime's, states none.
    devices = compiling.devices_of(lowered)
    if devices is not None and (build := _cache.rime_build(next(iter(devices)))) is not None:
        compiler_opts.append(("rime_pjrt", build))
    const_digests = _constant_fingerprints(lowered) if constants(lowered) else ()
    return _rime.derive_program_binding_key(text_digest(lowered), in_tree_digest, out_tree_digest, arg_types,
                                            untold_attrs, compiler_opts, const_digests)


def _constant_fingerprints(lowered: jax.stages.Lowered) -> tuple[str, ...]:
    """Per-constant BLAKE3 fingerprints of constants JAX hoisted out of `lowered` by content
    (dtype, shape, and values; PRNG keys by key data), cached once per lowering. Refused
    (`dew._stated.Unestablished`) where a constant spans other hosts' devices."""
    held = _identity(lowered)
    if held.constants is not None:
        return held.constants
    parts: list[str] = []
    for constant in constants(lowered):
        if isinstance(constant, jax.Array) and not constant.is_fully_addressable:
            raise Unestablished("the program runs over a constant JAX hoisted out of it that spans other "
                                "hosts' devices, whose values this process cannot read to state it")
        keyed = jax.numpy.issubdtype(constant.dtype, jax.dtypes.prng_key)
        parts.append(_fingerprint(constant.dtype, np.asarray(jax.random.key_data(constant) if keyed
                                                             else constant)))
    held.constants = tuple(parts)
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
        _log.info("a program no file of programs states is none a file holds: %s", str(refusal))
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
    """A program's fingerprint (`program_digest`) bound to the ordered ids of the devices an executable
    of it runs on (`rime-canon::PlacedProgramKey`): what a kept executable is handed by
    (`dew.training.ahead.kept`), as it is loaded onto those devices alone. The fingerprint holds no
    device, so one program lowered over another device or device order of one target is another
    executable."""
    if devices is None:
        return digest
    return _rime.derive_placed_program_key(digest, [int(device) for device in devices])


def lowered_devices(lowered: jax.stages.Lowered) -> tuple[int, ...] | None:
    """The ids of the devices `lowered` compiles for, in their order; None where it states none."""
    from dew.nn.kernels import compiling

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


def compiler_policy(explicit: Mapping | None = None) -> tuple:
    """JAX's effective effort overrides and the settings it applies separately to build options.
    Keep the default policy out of digests so existing default-policy artifacts remain readable."""
    effort = tuple((name, value) for name, value, default in (
        ("optimization_level", jax_config.optimization_level.value, "UNKNOWN"),
        ("memory_fitting_level", jax_config.memory_fitting_level.value, "O2"),
    ) if value != default and (not explicit or name not in explicit))
    settings = (jax_config.enable_remat_opt_pass.value, jax_config.cpu_flush_subnormals.value,
                jax_config.jax_xla_profile_version.value)
    return effort, () if settings == (True, True, 0) else settings


@functools.cache
def pallas_backends_imported() -> None:
    """Import, once a process, every Pallas backend a Dew trace may lower to (`jax.experimental.pallas`'s
    `tpu` and `triton`), before compile threads (`compiling`'s, `compiling.attempts`' and a
    block certifying aside) trace beside each other: each import adds its effects to JAX's global effect
    sets, which a thread tracing a `cond` iterates, so a backend imported lazily as another thread traces
    raises `RuntimeError: Set changed size during iteration`. Not at import: `import dew.config` reads none
    of them (row 5556)."""
    importlib.import_module("jax.experimental.pallas.tpu")
    importlib.import_module("jax.experimental.pallas.triton")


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


def shapes_of(tree):
    """`tree`'s arrays or shapes as their shapes, dtypes, shardings and weak types, as a call over arrays of
    those shardings lowers (`collecting`): an uncommitted array as an unplaced shape, which jit places as it
    places the array (JAX's `pjit` lowers an uncommitted array's sharding as unspecified); a committed
    array's or a shape's device-local layout where not its devices' default (`_stated_layout`), which jit
    lowers as the array's own and its dispatcher holds the call to (a program compiled over another layout
    refuses the array, JAX's `check_array_xla_sharding_layout_match`), the default left unstated as an
    array's own."""
    def placed(leaf, layout):
        return leaf.sharding if layout is None else Format(layout, leaf.sharding)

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


def unlaid(shardings):
    """A jit's `in_shardings` or `out_shardings` without the layouts its caller's compile chooses."""
    return jax.tree.map(lambda each: each.sharding if isinstance(each, Format) else each, shardings,
                        is_leaf=lambda each: each is None or isinstance(each, Format))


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


def collected() -> bool:
    """Whether a program called through Dew's compile point answers with its results' shapes, running nothing
    (`collecting`): what a caller reading a program's results on the host reads none of then."""
    return _COLLECTED.get() is not None


_LOWERING: contextvars.ContextVar[tuple[tuple[str, ...], list[tuple[str, jax.stages.Lowered]]] | None] = (
    _cache.untraced(contextvars.ContextVar("dew_lowering_programs", default=None)))


@contextlib.contextmanager
def lowering(platforms: tuple[str, ...]) -> Iterator[list[tuple[str, jax.stages.Lowered]]]:
    """Within the block, a call of a program through Dew's compile point (`OuterProgram`) traces and lowers
    it over its arguments (shapes where a caller hands shapes) and answers with its results' shapes,
    compiling and running nothing: one whose arguments sit on an abstract mesh (devices of a target this
    host is not) lowers for `platforms`, any other for its own devices' backend; each states where its results
    lie (`laid_lowering`). The list it yields holds each lowering, in the order of the calls, with its
    program's name (`OuterProgram.called`)."""
    lowered: list[tuple[str, jax.stages.Lowered]] = []
    with _records.scoped(_LOWERING, (platforms, lowered)):
        yield lowered


def laid_lowering(traced: jax.stages.Traced, platforms: tuple[str, ...] | None = None):
    """`traced` lowered, for `platforms` where given, stating over a mesh where each of its results lies
    (`lowered.laid_results`); and those results' shapes, placed there. So a program that reads another's takes
    them where that one leaves them, whichever compiler compiles each."""
    from dew.nn.kernels.lowered import laid_results

    lowered = traced.lower(lowering_platforms=platforms)
    if (laid := laid_results(lowered)) is not None:
        lowered = returning(traced, laid).lower(lowering_platforms=platforms)
    return lowered, shapes_of(_visible_outputs(lowered))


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
launches refused when it traced (`refusals.refusal_snapshot`) and the facts its trace read
(`_facts.recording`)."""

def _carried_context() -> Callable[[], contextlib.AbstractContextManager[None]]:
    """Compile, relower and fingerprint each staged call under its own links and compiler options."""
    from dew.nn.sharding import LINKS, measured_links

    carried, scoped, links = _cache.carried(), _COMPILED_WITH.get(), LINKS.get()

    @contextlib.contextmanager
    def enter() -> Iterator[None]:
        with carried(), _records.scoped(_COMPILED_WITH, scoped), measured_links(links):
            yield

    return enter


@dataclasses.dataclass
class _Lowering:
    """A call lowered within `compiled_together`: its program, the reservation its executable is kept by
    (its call's key and the refusals it began under, `OuterProgram._reserved`) and the compile it owns there
    (`OuterProgram._kept`'s future), its lowering, its arguments, and the relowerings a spill made of it."""

    program: OuterProgram
    key: tuple
    pending: Produced[_Kept | None]
    lowered: jax.stages.Lowered
    args: tuple
    kwargs: dict
    refused: tuple
    """The launches refused as its lowering traced (`refusals.refusal_snapshot`)."""
    reads: Facts
    """The facts its lowering's trace read (`_facts.recording`)."""
    enter: Callable[[], contextlib.AbstractContextManager[None]]
    span: Span
    """The work JAX does for it, its lowering's here and its compile's on a thread of its own (`within`)."""
    relowered: Relowered = dataclasses.field(default_factory=list)
    kept_from: list[jax.stages.Lowered] = dataclasses.field(default_factory=list)
    """The lowering its compile kept (`compiling.compiled`'s `kept_from`)."""
    restart: Restart | None = None
    """Where the call is kept for the next process (`OuterProgram._restart`)."""
    ahead: Callable[[], jax.stages.Compiled] | None = None
    collectors: dict[int, _Collection] = dataclasses.field(default_factory=dict)
    outputs: object = None

    @contextlib.contextmanager
    def within(self) -> Iterator[None]:
        """The contexts its compile runs in: its call's own (`enter`), JAX's work there its `span`'s."""
        with self.enter(), spanned(self.span):
            yield


@dataclasses.dataclass
class _Batch:
    """Staged lowerings and post-settle hooks of one `compiled_together` batch."""

    lowerings: dict[tuple[int, Hashable], list[_Lowering]] = dataclasses.field(default_factory=dict)
    waiters: list[Callable[[], None]] = dataclasses.field(default_factory=list)
    callbacks: list[Callable[[], None]] = dataclasses.field(default_factory=list)


type _Trace = tuple[jax.stages.Traced, tuple, Facts]

type _Whole = tuple[jax.stages.Lowered, tuple, Facts, Restart | None]
"""A call's lowering, the launches refused as it traced, the facts it read and where it is kept."""


_TOGETHER: contextvars.ContextVar[_Batch | None] = _cache.untraced(
    contextvars.ContextVar("dew_programs_compiled_together", default=None))


class CompiledCall(NamedTuple):
    """One warmed invocation, with the objects its neighbouring calls receive as inputs, and the program that
    keeps its executable (`OuterProgram.forgotten`)."""
    executable: jax.stages.Compiled
    inputs: tuple
    outputs: object
    program: OuterProgram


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


def on_compiled_together(callback: Callable[[], None]) -> None:
    """Run `callback` once the enclosing `compiled_together` batch settles, or immediately outside one."""
    if (batch := _TOGETHER.get()) is not None:
        batch.callbacks.append(callback)
    else:
        callback()


def _defer_untuned(called: str, untuned) -> None:
    """Record an `Untuned` program on the active `picks_read` deferral list, or re-raise when none is open."""
    from dew.nn.kernels import compiling

    if (deferred := compiling.deferred_picks()) is None:
        raise untuned
    deferred.append(called)


@contextlib.contextmanager
def _batched(publishing: Callable) -> Iterator[None]:
    """Keep all owned reservations pending until compilation, loads and any pool vote succeed.
    Foreign reservations stay with their owners, and are only read once our own are published."""
    from dew.nn.kernels import admission, compiling

    batch = _Batch()

    def staged_calls() -> Iterator[_Lowering]:
        for variants in batch.lowerings.values():
            yield from variants

    try:
        with _records.scoped(_TOGETHER, batch), publishing():
            yield
        untuned: dict[int, compiling.Untuned] = {}
        deferred = compiling.deferred_picks()
        with publishing():
            held = [call for call in staged_calls() if call.ahead is None]
            executables: list[jax.stages.Compiled | None] = compiling.compiled_batch([
                (call.lowered, None, functools.partial(call.program._relowered, call.args, call.kwargs,
                                                       call.relowered, call.restart))
                for call in held], [call.kept_from for call in held], contexts=[call.within for call in held],
                on_untuned=None if deferred is None else untuned.__setitem__)
            for call in staged_calls():
                if call.ahead is not None:
                    with call.enter():
                        executables.append(call.ahead())
                    held.append(call)
        # Every staged call settled with interrupts held, within the abort, which lets go what none
        # settled (row 20854's review).
        settled: list[tuple[_Lowering, jax.stages.Compiled, _Accepted]] = []
        with interrupts_held():
            for index, (call, executable) in enumerate(zip(held, executables, strict=True)):
                if executable is None:
                    call.program._released(call.key, call.pending, untuned[index])
                    _defer_untuned(call.program.called, untuned[index])
                    continue
                with call.enter():
                    lowered = call.kept_from[-1] if call.kept_from else call.lowered
                    digest = (None if call.ahead is not None or not call.collectors
                              else stated_digest(lowered, None))
                    accepted = _accepted(call.kept_from, call.lowered, call.relowered, call.refused,
                                         call.reads)
                    call.program._settle(call.key, call.pending, executable, accepted, call.args,
                                         call.kwargs, digest)
                for collector in call.collectors.values():
                    collector.add(digest, executable)
                settled.append((call, executable, accepted))
    except BaseException as failure:
        with interrupts_held():
            for call in staged_calls():
                call.program._released(call.key, call.pending, failure)
        raise
    took = made([(call.span, None if call.restart is None else call.restart.made) for call, _, _ in settled],
                admission.compile_slots().slot_limit())
    for (call, executable, accepted), seconds in zip(settled, took, strict=True):
        lowered = call.kept_from[-1] if call.kept_from else call.lowered
        with call.enter():
            if call.ahead is None:
                _heard(call.program, lowered, executable)
            if call.restart is not None:
                call.restart.keep(lowered, accepted.refused, accepted.reads, seconds)
    for hook in (*batch.waiters, *batch.callbacks):
        hook()


def compiling_together() -> bool:
    """Whether calls here compile as a block ends (`compiled_together`), none before: one open in this
    context, its own or the one a thread's copied context carries."""
    return _TOGETHER.get() is not None

@dataclasses.dataclass
class _Kept:
    """A program, the facts its trace read and the reservation owning every dispatch alias."""

    executable: jax.stages.Compiled
    reads: Facts
    under: tuple
    reserved: tuple
    outputs: object
    """The lowering's output tree before partitioning. A compiled executable states even an
    uncommitted output's physical device, which would change the next call's input signature."""
    digest: str | None = None
    checked: tuple[Facts, Facts] = dataclasses.field(init=False, repr=False)

    def __post_init__(self):
        self.reads = _facts.copied(self.reads)
        self.checked = _apart(self.reads)


def _apart(reads: Facts) -> tuple[Facts, Facts]:
    captured = _facts.copied(reads)
    refused = {**_facts.of(refusals.refusals_of, captured), **_facts.of(refusals.refusal_snapshot, captured)}
    return (types.MappingProxyType(refused),
            types.MappingProxyType({key: fact for key, fact in captured.items() if key not in refused}))


def _holds(reads: Facts, snapshot: tuple) -> bool:
    return _current(_apart(reads), snapshot)


def _current(checked: tuple[Facts, Facts], snapshot: tuple) -> bool:
    """Check refusal facts against the call's snapshot, other facts in the calling context."""
    refused, others = checked
    if refused:
        with refusals.reading(snapshot):
            if not _facts.still(refused):
                return False
    return _facts.still(others)


def _holding(kept: Sequence[_Kept], snapshot: tuple) -> _Kept | None:
    """Prefer exact snapshots before considering variants from other refusal scopes."""
    for each in kept:
        if each.under == snapshot and _facts.still(each.checked[1]):
            return each
    # A peer can update the last matching snapshot between passes. Check the
    # immutable facts of every candidate here, regardless of that hint.
    for each in kept:
        if _current(each.checked, snapshot):
            each.under = snapshot
            return each
    return None


@dataclasses.dataclass(frozen=True)
class _Shapes:
    """An abstract call signature shared by a warm-up over shapes and its live calls. A collection
    also needs the executable's digest, which only its own compiles record."""

    abstract: Hashable
    collected: bool = False


class _Accepted(NamedTuple):
    fresh: jax.stages.Wrapped | None
    refused: tuple
    reads: Facts
    outputs: object


def _visible_outputs(stage: jax.stages.Lowered | jax.stages.Compiled, *,
                     laid: Sequence[Sharding | UnspecifiedValue] | None = None):
    """Keep tokens as abstract tokens and exclude buffers written back to references.
    JAX's stage.out_info assumes that every result, including a token, has an array shape."""
    if isinstance(stage, jax.stages.Lowered):
        args, device = stage._lowering.compile_args, _committed_to(stage)
        avals, mutation = args["global_out_avals"], args.get("mut")
        shardings = args["out_shardings"]
        if laid is not None:
            laid_iter = iter(laid)
            shardings = [sharding if mutation is not None and mutation.out_mut[at] is not None
                         else next(laid_iter) for at, sharding in enumerate(shardings)]
        formats = (Format(None if isinstance(layout, AutoLayoutSingleton) else layout,
                          _laid_on(device, aval) if isinstance(sharding, UnspecifiedValue) else sharding)
                   for aval, layout, sharding in zip(avals, args["out_layouts"], shardings, strict=True))
    else:
        executable = stage._executable
        if not isinstance(executable, pxla.MeshExecutable):
            return stage.out_info
        avals, mutation = executable.out_avals, executable._mut
        formats = iter(stage._output_formats_flat)
    outputs = [jax.ShapeDtypeStruct(aval.shape, aval.dtype, sharding=placement, weak_type=aval.weak_type)
               if isinstance(aval, jax_core.ShapedArray) else aval
               for aval, placement in zip(avals, formats, strict=True)]
    if mutation is not None:
        outputs = [leaf for leaf, slot in zip(outputs, mutation.out_mut, strict=True) if slot is None]
    return stage.out_tree.unflatten(outputs)


def _committed_to(lowered: jax.stages.Lowered) -> Device | None:
    """The one device a program commits the results it places nowhere itself to, which its lowering leaves
    unsaid and a later program staged over its results reads. JAX commits a program's results where an
    argument is committed, and those of any that calls an exported one (`restarts`), as it lists the memory
    each lies in (`pxla.jaxpr_transfer_mem_kinds`). None where it commits none, or a mesh places them."""
    from dew.nn.kernels import compiling

    args, devices = lowered._lowering.compile_args, compiling.devices_of(lowered)
    mesh, placed = args["context_mesh"], [*args["in_shardings"], *args["intermediate_shardings"]]
    if (not args["committed"] or devices is None or len(devices) != 1 or (mesh is not None and not mesh.empty)
            or not all(isinstance(each, UnspecifiedValue) or is_single_device_sharding(each)
                       for each in placed)):
        return None
    return devices[0]


def _laid_on(device: Device | None, returned: jax_core.AbstractValue) -> Sharding | None:
    """Where `device` (`_committed_to`) holds what a program `returned`: in the memory its type names, else
    the device's own."""
    if device is None or not isinstance(returned, jax_core.ShapedArray):
        return None
    hosted = returned.memory_space is jax.memory.Space.Host
    return make_single_device_sharding(device, memory_kind=jax_core.mem_space_to_kind(
        returned.memory_space) if hosted else device.default_memory().kind)


def compiled_output_shapes(step: jax.stages.Compiled):
    """Preserve layout and weak typing for consumers of a step, including after Ref discharge."""
    if not isinstance(step._executable, pxla.MeshExecutable):
        raise ValueError("an ahead step needs a JAX mesh executable to determine its result types")
    return shapes_of(_visible_outputs(step))


def _lowered_for(restart: Restart | None, traced: jax.stages.Traced) -> jax.stages.Lowered:
    """`traced` lowered: through the program the next process calls where the call is kept for it."""
    return traced.lower() if restart is None else restart.lowered(traced)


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
"""Whether an `OuterProgram`'s trace encloses the current call."""


def release() -> None:
    """Drop every live program's compiled executables (`OuterProgram.released`), what else keeps a lowering
    whose live module keys JAX's loaded executable of it (`held_until_release`), and the programs `program`
    made: XLA:CPU maps each executable's code into the process, and a program keeps up to
    `OuterProgram.CACHED` of them while it lives, past `jax.clear_caches`. Frees the mappings of a process
    that compiles on and on; each program compiles again at its next call. No executable is held past its
    owner: a later trainer of the process reads its step back from the persistent compilation cache."""
    # Snapshot under the lock, each holder asked outside it: a holder registers under its own lock
    # (`candidate_for` takes `_HOLDERS_LOCK` within `_KEEPING`), so asking it within ours inverts that order.
    with interrupts_held(), _HOLDERS_LOCK:
        holders = list(_HOLDERS)
    for holder in holders:
        holder.released()
    _program.cache_clear()


class OuterProgram:
    """`function` jitted (`jax.jit`, under `arguments`), every compile read through the kernel templates'
    reports (`dew.nn.kernels.compiling.compiled`): where a launch's kernel spills, its config is
    refused and the function traced afresh (a new jit of a new callable, past JAX's trace cache) and
    compiled again, the launch's derivation taking the next config. Called as its jit is, it runs the
    executable `CACHED` latest compiled under what jit keys its own on (`key_of`: static arguments, the
    others' structure, shapes, dtypes and placements, the trace context); `lower` and `trace` are its
    jit's. Called within another trace, it is its jit, which the enclosing program compiles as its own.
    One `restarted` a process runs as an earlier one traced it (`restarts`)."""

    CACHED: ClassVar[int] = 4096
    """The compiles a program keeps, in flight or settled, the least recently used let go first, so its cache
    is bounded as jit's is (row 3326)."""

    def __init__(self, function: Callable, *, restarted: bool = False, **arguments):
        self.function, self.restarted, self.arguments = function, restarted, arguments
        # Its jits, each by the abstract key of the one call its trace was validated for (`abstract_of`: its
        # shapes, trace context and the refusals it read), the most recent `JITS_HELD` (`_held_jit`).
        self._jits: collections.OrderedDict[Hashable, jax.stages.Wrapped] = collections.OrderedDict()
        # Facts each program its jits traced read, by the program's jaxpr, the one JAX's trace cache answers
        # a later trace by the jit with (`_stable_trace`): held once its trace returns, so a trace
        # answered by a program whose facts are not held (another thread's, between JAX's cache taking it and
        # its trace returning) is no program a call takes.
        self._programs: weakref.WeakKeyDictionary[jax_core.Jaxpr, Facts] = weakref.WeakKeyDictionary()
        # Its jits within another trace and under an eager transformation, one for each answer of the facts
        # their traces read, the latest first (`_held_call`), which every layer calling it shares.
        self._nested_jits: dict[Hashable, tuple[jax.stages.Wrapped, ...]] = {}
        # The static positions and names as jit resolves them, the ones given and those it infers.
        numbers, names = arguments.get("static_argnums"), arguments.get("static_argnames")
        signature = api_util.fun_signature(function)
        if signature is not None:
            numbers, names = api_util.infer_argnums_and_argnames(signature, numbers, names)
        self.numbers, self.names = _given_tuple(numbers), frozenset(_given_tuple(names))
        # Every compile in flight by its call's key and the refusals it began under (`_reserved`), and every
        # one settled by the variant it kept (`_Kept.reserved`: its key, refusals and other facts' answers),
        # its future answering with it, the least recently used first and at most `CACHED` (`_bounded`).
        self._compiles: collections.OrderedDict[tuple, Produced[_Kept | None]] = collections.OrderedDict()
        # The compiles in flight a settle publishes (`_settle`), none a release or the bound let go since.
        self._flying: set[Produced[_Kept | None]] = set()
        # What each call's key runs, read without the lock: a call of a signature compiled before costs its
        # key and a lookup (row 3326) and, where a refusal moved the registry since, the refusals its trace
        # read (`_holding`). Live and warmed calls share one reservation per abstract signature. Each
        # live call keeps its own fast dispatch key as an alias (`_resolved`).
        self._kept: dict[Hashable, tuple[_Kept, ...]] = {}
        self._compiling = threading.Lock()
        held_until_release(self)

    def released(self) -> None:
        """Drop every executable it keeps (`release`), each compiled again at its next call."""
        with interrupts_held(), self._compiling:
            self._compiles.clear()
            self._flying.clear()
            self._kept.clear()

    def _targets_gpu(self, args: tuple, kwargs: dict) -> bool:
        from dew.nn.kernels import compiling

        _, dynamic, named = self._arguments(args, kwargs)
        shardings = tuple(unlaid(self.arguments.get(k)) for k in ("in_shardings", "out_shardings"))
        return compiling.args_target_gpu(jax.tree.leaves((dynamic, named)), shardings)

    def _effective_arguments(self, *, exported: bool = False, gpu: bool | Callable[[], bool] = False) -> dict:
        if exported:
            return {name: unlaid(value) if name == "in_shardings" else value
                    for name, value in self.arguments.items() if name.startswith(("static_", "in_"))}
        want_gpu = rime_passes_disabled() and (gpu() if callable(gpu) else gpu)
        ambient = effective_compiler_options(gpu=True) if want_gpu else compiler_options()
        if not ambient:
            return self.arguments
        return {**self.arguments, "compiler_options": merged(self.arguments.get("compiler_options"), ambient)}

    def _jitted(self, *, gpu: bool | Callable[[], bool] = False) -> jax.stages.Wrapped:
        return jax.jit(_fresh(self.function), **self._effective_arguments(gpu=gpu))

    def jitted(self, function: Callable, *, exported: bool = False,
               gpu: bool | Callable[[], bool] = False) -> jax.stages.Wrapped:
        return jax.jit(functools.wraps(self.function)(function),
                       **self._effective_arguments(exported=exported, gpu=gpu))

    @contextlib.contextmanager
    def _captured_options(self, ambient: Mapping[str, Option] | None = None):
        """Expose this jit's effective options (construction options merged with active
        `compiled_with`) to its planners, including nested traces."""
        current = compiler_options() if ambient is None else ambient
        options = merged(self.arguments.get("compiler_options"), current)
        captured = (options,) if options else ()
        with _facts.answering(compiler_setting), _records.scoped(_COMPILED_WITH, captured):
            yield

    JITS_HELD = 8
    """The jits it holds, each the one call's it was validated for (`_validated`), the least recently taken
    let go past it."""

    def _held_jit(self, key: Hashable) -> jax.stages.Wrapped | None:
        """The jit whose trace was validated for the call of abstract key `key` (`_validated`), None where
        none was: read, never claimed, so a call at another key traces by a jit of its own and a held jit
        only answers its own call, from JAX's trace cache (traced at a new shape it would cache the program
        another thread's refusal made)."""
        with interrupts_held(), self._compiling:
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
        with interrupts_held(), self._compiling:
            self._jits.setdefault(key, made)
            self._jits.move_to_end(key)
            while len(self._jits) > self.JITS_HELD:
                self._jits.popitem(last=False)

    def _invalidated(self, key: Hashable, held: jax.stages.Wrapped) -> None:
        """`held`, the jit validated for `key`, let go where a trace by it read other refusals (JAX's trace
        cache dropped its program and its trace raced, or its settle retraced past one)."""
        with interrupts_held(), self._compiling:
            if self._jits.get(key) is held:
                del self._jits[key]

    def _traced(self, held: tuple[jax.stages.Wrapped, tuple], args: tuple, kwargs: dict, *, frozen: bool
                ) -> tuple[jax.stages.Traced, tuple[jax.stages.Wrapped, tuple], jax_core.Jaxpr] | (
                    ReadingRefused):
        """Give an outer trace one refusal snapshot and settle its launches before rewriting.
        A retrace after a spill owns a fresh jit. Nested programs settle with their caller."""
        made = held
        reads: list[refusals.Reading] = []

        def traced_by(*, fresh: bool = False):
            nonlocal made
            if fresh:
                made = (self._jitted(gpu=lambda: self._targets_gpu(args, kwargs)), refusals._snapshot())
            with refusals.reading(made[1], frozen=frozen and not fresh) as read:
                reads.append(read)
                return made[0].trace(*args, **kwargs)

        outermost = not _PASSING.get()
        try:
            with (self._captured_options() if outermost else contextlib.nullcontext(),
                  _records.scoped(_PASSING, value=True)):
                traced = (refusals.settled_trace(traced_by, functools.partial(traced_by, fresh=True))
                          if outermost else traced_by())
                program = traced.jaxpr
                if (after := refusals.refusals_held(made[1], reads[-1], program)) is not None:
                    made = made[0], after
                # Lowered without the work none of its outputs reads: a derivation's probe of a launch it
                # never takes binds such work (a candidate's operands padded), as much as the verdicts a
                # process holds leave it to probe, so a cold start and a warm one traced one program apart
                # in it alone (row 16621).
                read = pruned(program)
                if read is not program:
                    traced = traced_as(traced, read)
                return traced, made, program
        except refusals.ReadingRefused as refused:
            # Only the reader owning a frozen snapshot can retry past its refusal.
            if not frozen:
                raise
            return refused

    def _eager(self, ambient: Mapping[str, Option] | None = None) -> jax.stages.Wrapped:
        """A jit of it called under an eager transformation, which traces it where no trace of it can be read
        first, one program as its compiles'."""
        options = {"compiler_options": merged(self.options, ambient)} if ambient else {}
        return jax.jit(_fresh(self.function), **{**self.arguments, **options})

    def _nested(self) -> jax.stages.Wrapped:
        """A jit of it within another trace, compiling under the enclosing program's options (JAX takes
        compiler options on the outermost jit alone)."""
        arguments = {name: value for name, value in self.arguments.items() if name != "compiler_options"}
        return jax.jit(_fresh(self.function), **arguments)

    def _trace_facts(self, program: jax_core.Jaxpr, reads: Facts | None) -> Facts | None:
        """A fresh trace recorded its own facts. A JAX cache hit must replay the facts of
        exactly that program. A racing writer may not have published them yet."""
        with interrupts_held(), self._compiling:
            if reads is not None:
                if _facts.reusable(reads):
                    self._programs[program] = reads
                return reads
            found = self._programs.get(program)
        if found is None or not _facts.still(found):
            return None
        _facts.replay(found)
        return found

    def _held_call(self, mode: Hashable, made: Callable[[], jax.stages.Wrapped], args: tuple, kwargs: dict):
        """Bind the exact nested trace whose facts held: the first of `mode`'s jits whose trace's facts answer
        as they did, else a new one, traced before it is kept first (the latest `JITS_HELD`). Looking up the
        jit again could bind a concurrent trace of another signature, or a stale program after a refusal."""
        from dew.nn.sharding import link_context

        def traced_by(jit: jax.stages.Wrapped) -> tuple[jax.stages.Traced, bool]:
            traced, reads = _read_by(lambda: jit.trace(*args, **kwargs))
            return traced, self._trace_facts(traced.jaxpr, reads) is not None

        mode = mode, link_context()
        for jit in self._nested_jits.get(mode, ()):
            traced, holds = traced_by(jit)
            if holds:
                break
        else:
            jit = made()
            traced, _ = traced_by(jit)
            with interrupts_held(), self._compiling:
                self._nested_jits[mode] = (jit, *self._nested_jits.get(mode, ()))[:self.JITS_HELD]
        _, dynamic, named = self._arguments(args, kwargs)
        return traced.call(*dynamic, **named)

    def __call__(self, *args, **kwargs):
        # Within a staging trace the enclosing program compiles this one as part of its own, under its
        # own options (`_nested`); under an eager transformation alone, or `jax.disable_jit`, its jit
        # compiles itself with its options, or runs the function as Python.
        if jax_config.disable_jit.value:
            # Its function run as Python, every fact it reads read as it runs.
            return self.function(*args, **kwargs)
        if staged():
            return self._held_call(("nested",), self._nested, args, kwargs)
        if not jax_core.trace_state_clean():
            ambient = effective_compiler_options(gpu=True)
            mode: Hashable = ("eager",) if not ambient else (
                "eager", tuple(sorted((k, repr(v)) for k, v in ambient.items())),
            )
            with self._captured_options(ambient):
                return self._held_call(mode, functools.partial(self._eager, ambient), args, kwargs)
        if (lowering := _LOWERING.get()) is not None:
            platforms, lowerings = lowering
            traced = self.trace(*args, **kwargs)
            # Its platforms named where a leaf sits on an abstract mesh, a target's devices this process holds
            # none of.
            abstract = any(isinstance(getattr(leaf, "sharding", None), NamedSharding)
                           and isinstance(leaf.sharding.mesh, AbstractMesh)
                           for leaf in jax.tree.leaves((args, kwargs)))
            lowered, returned = laid_lowering(traced, platforms if abstract else None)
            lowerings.append((self.called, lowered))
            return returned
        # The launches refused, read once a call: the executable it runs is found holding under one snapshot.
        snapshot = refusals._snapshot()
        if (together := _TOGETHER.get()) is not None:
            collected, requested = _COLLECTED.get(), _REQUESTED.get()
            abstract, dynamic, named = self._keyed(args, kwargs, _abstract_signature)
            if collected is not None and (kept := _holding(
                    self._kept.get(_Shapes(abstract, collected=True), ()), snapshot)) is not None:
                _facts.replay(kept.reads)
                collected.add(kept.digest, kept.executable)
                return shapes_of(_visible_outputs(kept.executable))
            shapes = _Shapes(abstract, collected=collected is not None)
            enter = _carried_context()
            outputs, pending, joined = self._together(
                together, (shapes, snapshot), args, kwargs, enter, collected)
            values = shapes_of(outputs)
            if requested is not None or (collected is not None and joined is not None):
                context = contextvars.copy_context()
                context.run(_TOGETHER.set, None)
                context.run(_REQUESTED.set, None)
                if collected is not None and joined is not None:
                    def collect_foreign() -> None:
                        from dew.nn.kernels import compiling

                        try:
                            answer = pending.result()
                            with enter():
                                context.run(self._joined, shapes, answer, joined, args, kwargs, collected)
                        except compiling.Untuned as untuned:
                            context.run(_defer_untuned, self.called, untuned)
                    together.waiters.append(collect_foreign)
                if requested is not None:
                    def resolved():
                        answer = pending.result()
                        if joined is None and answer is not None:
                            executable = answer.executable
                        else:
                            with enter():
                                executable = (context.run(self.resolved, *args, **kwargs)[0] if joined is None
                                              else context.run(self._joined, shapes, answer, joined, args,
                                                               kwargs))
                        return CompiledCall(executable, (dynamic, named), values, self)
                    requested.append(resolved)
            return values
        if (collected := _COLLECTED.get()) is not None:
            from dew.nn.kernels import compiling

            shapes = _Shapes(self.abstract_of(args, kwargs), collected=True)
            try:
                kept = self._kept_for(shapes, args, kwargs, snapshot)
            except compiling.Untuned as untuned:
                _defer_untuned(self.called, untuned)
                return shapes_of(_visible_outputs(untuned.lowered))
            _facts.replay(kept.reads)
            collected.add(kept.digest, kept.executable)
            return shapes_of(_visible_outputs(kept.executable))
        key, dynamic, named = self.key_of(args, kwargs)
        return self.invoked(self._resolved(key, args, kwargs, snapshot), args, kwargs, *dynamic, **named)

    def _joined(self, shapes: _Shapes, answer: _Kept | None, joined: _Whole, args: tuple, kwargs: dict,
                collected: _Collection | None = None):
        """A foreign owner may have staged several variants in one slot. Use the one matching the
        joining trace, or compile that trace itself. A fresh trace could read different facts."""
        def publish(digest: str | None, executable: jax.stages.Compiled) -> jax.stages.Compiled:
            if collected is not None:
                collected.add(digest, executable)
            return executable

        _, refused, reads, _ = joined
        if refused != refusals._snapshot() and not _facts.still(_apart(reads)[0]):
            if collected is not None:
                kept = self._kept_for(shapes, args, kwargs, refusals._snapshot())
                return publish(kept.digest, kept.executable)
            return self.resolved(*args, **kwargs)[0]
        captured = _facts.copied(reads)
        for kept in (answer, *self._kept.get(shapes, ())):
            if kept is None:
                continue
            kept_reads = _facts.copied(kept.reads)
            if not _facts.reusable(kept_reads) or kept_reads.keys() != captured.keys():
                continue
            if all(_facts.alike(kept_reads[key][1], value) for key, (_, value) in captured.items()):
                return publish(kept.digest, kept.executable)
        executable, digest, accepted = self._compiled_digested(args, kwargs, joined)
        _facts.replay(accepted.reads)
        return publish(digest, executable)

    def resolved(self, *args, **kwargs) -> tuple[jax.stages.Compiled, tuple, dict]:
        """The executable a call with these arguments runs and its operands, its dynamic arguments
        (`key_of`), both what an ordinary call takes (`_resolved`): a caller running it on its own
        (`invoked`, `dew.telemetry.benchmark`) runs the program a call would, one a compile within
        `collecting` kept (row 14273: fetched by its key alone, it compiles again)."""
        snapshot = refusals._snapshot()
        key, dynamic, named = self.key_of(args, kwargs)
        return self._resolved(key, args, kwargs, snapshot), dynamic, named

    def _resolved(self, key: Hashable, args: tuple, kwargs: dict, snapshot: tuple) -> jax.stages.Compiled:
        """The executable a call runs. On a dispatch miss join its shape's compilation, whichever
        caller reserved it first. The executable and its dispatch aliases share one lifetime."""
        kept = _holding(self._kept.get(key, ()), snapshot)
        if kept is None:
            abstract = self.abstract_of(args, kwargs)
            shapes = _Shapes(abstract)
            kept = (_holding(self._kept.get(_Shapes(abstract, collected=True), ()), snapshot)
                    or self._kept_for(shapes, args, kwargs, snapshot))
            with interrupts_held(), self._compiling:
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
            reserved, produced = self._compiles.popitem(last=False)
            self._flying.discard(produced)
            self._let_go(reserved)
        while len(self._kept) > 2 * self.CACHED:
            self._kept.pop(next(iter(self._kept)))

    def _let_go(self, reserved: tuple) -> None:
        """Let go of what the compile `reserved` kept (`_Kept.reserved`), under every key reaching it. Called
        with `_compiling` held."""
        for key in [key for key, kept in self._kept.items()
                    if any(each.reserved == reserved for each in kept)]:
            left = tuple(each for each in self._kept[key] if each.reserved != reserved)
            if left:
                self._kept[key] = left
            else:
                del self._kept[key]

    def forgotten(self, executable: jax.stages.Compiled) -> None:
        """Keep `executable` no more, under any key reaching it: a call it ran compiles again. It is how a
        process gives up what a peer of its pool failed to compile, so both compile it next."""
        with interrupts_held(), self._compiling:
            for reserved in {kept.reserved for held in self._kept.values() for kept in held
                             if kept.executable is executable}:
                self._compiles.pop(reserved, None)
                self._let_go(reserved)

    def _kept_under(self, key: Hashable, kept: _Kept) -> None:
        """Keep `kept` under `key` (`_kept`), first, past any it replaces (its executable's or its
        compile's), none where its trace read what no fact states (`_facts.reusable`). Called with
        `_compiling` held."""
        if not _facts.reusable(kept.reads):
            return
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
        return self.invoke_with(executable, args, kwargs, lambda: executable(*dynamic, **named))

    def invoke_with[T](self, executable: jax.stages.Compiled, args: tuple, kwargs: dict,
                       call: Callable[[], T]) -> T:
        """Charge the admitted executable even when a caller binds a constant argument prefix."""
        with _ran(self, executable, args, kwargs):
            return communicators.called(executable, call)

    def _reserved(self, key: tuple, seen: tuple[_Kept, ...]) -> tuple[Produced[_Kept | None], bool]:
        """Reserve a compile once. Existing callers share its future until release or invalidation, and one
        that waits on it waits on the work behind the steps that owns it (`admission.Behind`); a miss where
        the variants its caller found none holding in (`seen`) moved since. Called with interrupts held, by
        an owner whose release of it is armed (`_kept_for`, `_together`)."""
        from dew.nn.kernels import admission

        while True:
            with self._compiling:
                if (pending := self._compiles.get(key)) is None:
                    if self._kept.get(key[0], ()) is not seen:
                        return Produced.settled(None), False
                    pending = self._compiles[key] = admission.reserved()
                    self._flying.add(pending)
                    self._bounded()  # One bound over every compile it keeps, never letting this one go.
                    return pending, True
                self._compiles.move_to_end(key)
            if (not pending.done() or pending.exception() is not None
                    or ((answer := pending.result()) is not None and _current(answer.checked, key[1]))):
                return pending, False
            with self._compiling:
                if self._compiles.get(key) is pending:
                    self._compiles.pop(key)

    def _kept_for(self, key: Hashable, args: tuple, kwargs: dict, snapshot: tuple) -> _Kept:
        """What a call of `key` under `snapshot` runs, compiled where nothing is (`compiled`) by the caller
        owning its reservation (`_reserved`), reserved with interrupts held: its compile let in, a failure
        there letting the reservation go, and its settling held whole (row 20854's review)."""
        while True:
            if (kept := _holding(seen := self._kept.get(key, ()), snapshot)) is not None:
                return kept
            reserved = key, snapshot
            with interrupts_held():
                pending, owner = self._reserved(reserved, seen)
                if owner:
                    try:
                        executable, digest, settled = interrupts_let_compiling(
                            lambda: self._compiled_digested(args, kwargs))
                    except BaseException as error:
                        self._released(reserved, pending, error)
                        raise
                    return self._settle(reserved, pending, executable, settled, args, kwargs, digest)
            if (kept := pending.result()) is None:
                snapshot = refusals._snapshot()
            elif _current(kept.checked, snapshot):
                return kept

    def _lowered_aside(self, args: tuple, kwargs: dict, relowered: Relowered,
                       restart: Restart | None = None) -> tuple[jax.stages.Lowered, tuple, Facts]:
        """The call's program lowered, its launches certified aside while it traces
        (`refusals.certifying_aside`), and lowered afresh (`_relowered`) while it launches a refused config
        (`refusals.refused_in`), each refused launch's derivation stepping past its config to certify the
        next: its own certifications' refusals or another caller's committed after its trace took the config
        (row 8603). A relowering launching a refused config again (a derivation reading no refusal, a pin's)
        is its compile's to read (`report.settled`). Keep the refusal snapshot and facts of that program.
        Lowered for the next process too where it is kept (`restart`, `restarts.Restart.lowered`)."""
        traces: list[_Trace] = []

        def lowered() -> jax.stages.Lowered:
            traces.append(self._snapshot_trace(args, kwargs))
            return _lowered_for(restart, traces[-1][0])

        retry = functools.partial(self._relowered, args, kwargs, relowered, restart)
        program = refusals.lowered_aside(lowered, retry, lambda lowered: lowered)
        under, reads = next(((refused, reads) for _, relowering, refused, reads in relowered
                             if relowering is program), traces[-1][1:])
        return program, under, reads

    def _relowered(self, args: tuple, kwargs: dict, relowered: Relowered,
                   restart: Restart | None = None) -> jax.stages.Lowered:
        """A call's program traced afresh past a spill's refused config (`compiling.compiled`'s `relower`), on
        the thread that keeps it, each relowering with its jit and the launches refused as it traced kept in
        `relowered`."""
        traced, refused, fresh, reads = self._stable_trace(args, kwargs, fresh=True)
        relowering = _lowered_for(restart, traced)
        relowered.append((fresh, relowering, refused, reads))
        return relowering

    def _together(self, together: _Batch, key: tuple, args: tuple, kwargs: dict, enter,
                  collected: _Collection | None = None):
        """Warm one executable per signature and set of trace facts. An earlier invocation still
        needs its own result if a later one observes different facts under the same signature."""
        from dew.nn.kernels.lowered import laid_results

        variants = together.lowerings.setdefault((id(self), key), [])

        def visible(low: jax.stages.Lowered):
            laid = None if collected is None else interrupts_let_compiling(lambda: laid_results(low))
            return _visible_outputs(low, laid=laid)

        def traced() -> tuple[jax.stages.Lowered, tuple, Facts, Restart | None]:
            restart = self._restart(args, kwargs)
            if (found := None if restart is None else restart.found()) is not None:
                lowered, refused, reads = found
                _facts.replay(reads)
                return lowered, refused, reads, restart
            trace, refused, reads = self._snapshot_trace(args, kwargs)
            return _lowered_for(restart, trace), refused, reads, restart

        made = None
        with interrupts_held():
            try:
                # A settled variant answering as this call does is taken before another is staged (row 21770).
                found = _holding(seen := self._kept.get(key[0], ()), key[1])
                if found is not None or not variants:
                    pending, owner = (self._reserved(key, seen) if found is None
                                      else (Produced.settled(found), False))
                    if not owner:
                        if pending.done() and pending.exception() is None:
                            kept = pending.result()
                            if kept is not None and _current(kept.checked, key[1]):
                                _facts.replay(kept.reads)
                                if collected is not None:
                                    collected.add(kept.digest, kept.executable)
                                return kept.outputs, pending, None
                        # Traced and lowered here, no restart's cross-process lookup taken for a compile
                        # this batch does not own.
                        trace, refused, reads = interrupts_let_compiling(
                            lambda: self._snapshot_trace(args, kwargs))
                        restart = self._restart(args, kwargs)
                        lowered = interrupts_let_compiling(lambda: _lowered_for(restart, trace))
                        return visible(lowered), pending, (lowered, refused, reads, restart)
                    made = pending
                else:
                    held = next((call for call in reversed(variants) if _holds(call.reads, key[1])), None)
                    pending = held.pending if held is not None else Produced()
                    made = None if held is not None else pending
                    if held is None or len(variants) > 1:
                        with self._compiling:
                            if any(self._compiles.get(key) is call.pending for call in variants):
                                self._compiles[key] = pending
                                self._flying.add(pending)
                    if held is not None:
                        if collected is not None:
                            held.collectors[id(collected)] = collected
                        _facts.replay(held.reads)
                        return held.outputs, pending, None
                with spanned(Span(self.called)) as span:
                    lowered, refused, reads, restart = interrupts_let_compiling(traced)
                    outputs = visible(lowered)
                    ahead = taken(lowered, None)
                variants.append(_Lowering(self, key, pending, lowered, args, kwargs, refused, reads, enter,
                                          span, restart=restart, ahead=ahead,
                                          collectors={} if collected is None else {id(collected): collected},
                                          outputs=outputs))
            except BaseException as failure:
                if made is not None:
                    self._released(key, made, failure)
                raise
            return outputs, pending, None

    def _settle(self, reserved: tuple, pending: Produced[_Kept | None], executable: jax.stages.Compiled,
                settled: _Accepted, args: tuple, kwargs: dict, digest: str | None = None) -> _Kept:
        """Publish only under the refusal snapshot and facts of the lowering the compiler accepted, as the
        variant it is: beside one traced under other answers (`_kept_under`), not over it. If its snapshot
        changed, tell waiters to resolve in their own context. Later calls replay its trace's facts."""
        fresh, refused, reads, outputs = settled
        if fresh is not None and (held := self._held_key(args, kwargs)) is not None:
            self._validated(held, fresh)
        key = reserved[0]
        accepted = (key, refused, _facts.recorded(_apart(reads)[1]))
        kept = _Kept(executable, reads, refused, accepted, outputs, digest)
        with interrupts_held(), self._compiling:
            # Release can retire this compile while XLA is running (`_flying`). Finish for its waiters
            # without publishing, nor over a variant settled alike.
            if self._compiles.get(reserved) is pending:
                del self._compiles[reserved]
            if pending in self._flying and accepted not in self._compiles:
                self._compiles[accepted] = Produced.settled(kept)
                self._kept_under(key, kept)
                self._bounded()
            self._flying.discard(pending)
        pending.set_result(kept if accepted[:2] == reserved else None)
        return kept

    def keeps(self) -> bool:
        """Whether it keeps an executable a call over arrays runs: none before its first call and once
        released (`released`). It says that one is kept, not that it is the one a call over given arguments
        runs: a caller reads it of a program called over one shape alone (a kept start's,
        `dew.training.distributed.start_compiling`)."""
        with interrupts_held(), self._compiling:
            return any(self._kept.values())

    def guided(self, executable: jax.stages.Compiled, replacement: jax.stages.Compiled) -> None:
        """`executable`, one this program holds, replaced by `replacement`, its compile again guided by a
        profile of its runs (AutoPGLE's, `dew.training.guided.guided_compile`), wherever the program holds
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
        with interrupts_held(), self._compiling:
            for kept in (kept for kept_all in self._kept.values() for kept in kept_all):
                if kept.executable is executable:
                    kept.executable = replacement

    def _released(self, key: tuple, pending: Produced[_Kept | None], failure: BaseException) -> None:
        """Fail the compile reserved under `key` (`_reserved`: a call's key and the refusals it began under),
        the program keeping none; one settled (`_settle`, done) is committed, and left as it is."""
        with interrupts_held():
            if pending.done():
                return
            with self._compiling:
                if self._compiles.get(key) is pending:
                    del self._compiles[key]
                self._flying.discard(pending)
            pending.set_exception(failure)

    def compiled(self, *args, **kwargs) -> jax.stages.Compiled:
        """Compile a call or use a kept executable with the same digest and replay its trace's facts."""
        executable, _, accepted = self._compiled_digested(args, kwargs)
        _facts.replay(accepted.reads)
        return executable

    def compiled_with(
        self, args: tuple, kwargs: dict, *,
        lower_with: Callable[[Callable[[], jax.stages.Lowered]], jax.stages.Lowered],
        pool_gather: Callable[[_records.JSON], list] | None = None,
    ) -> jax.stages.Compiled:
        """`compiled` lowering (and any spill relowering) through `lower_with` (e.g. `tuning_run.tune`)
        without importing `tuning_run` into `options.py`'s store digest closure (rows 18968, 19211)."""
        executable, _, accepted = self._compiled_digested(
            args, kwargs, lower_with=lower_with, pool_gather=pool_gather)
        _facts.replay(accepted.reads)
        return executable

    def _compiled_digested(
        self, args: tuple, kwargs: dict, joined: _Whole | None = None, *,
        lower_with: Callable[[Callable[[], jax.stages.Lowered]], jax.stages.Lowered] | None = None,
        pool_gather: Callable[[_records.JSON], list] | None = None,
    ) -> tuple[jax.stages.Compiled, str | None, _Accepted]:
        """`compiled`, the digest its collection holds it by within `collecting` (None elsewhere, and for a
        program none can state), its kept program's jit, the launches refused as it traced
        (`_accepted`), which its reservation is kept under (`_settle`), and the facts
        its trace read: its tracing, lowering and compile one compile's work in JAX's events
        (`telemetry.compiles.spanning`), the backend its executable targets stated on the span once it is
        compiled, which `dew.training.compiler.HostStartup` reads by backend."""
        with spanning(self.called) as span:
            executable, digest, settled = self._compiled_spanned(
                span, args, kwargs, joined, lower_with=lower_with, pool_gather=pool_gather)
            span.executable = executable
        return executable, digest, settled

    def _compiled_spanned(
        self, span: Span, args: tuple, kwargs: dict, joined: _Whole | None, *,
        lower_with: Callable[[Callable[[], jax.stages.Lowered]], jax.stages.Lowered] | None = None,
        pool_gather: Callable[[_records.JSON], list] | None = None,
    ) -> tuple[jax.stages.Compiled, str | None, _Accepted]:
        """`_compiled_digested`'s compile, its `span` told whether it built its executable."""
        from dew.nn.kernels import compiling
        from dew.nn.kernels.begun import attempted_here

        relowered: Relowered = []
        restart: Restart | None = None
        # A call whose first compile was begun in a thread of its own (`compiling`), the same program over
        # the same abstract inputs, lowers nothing again: the begun lowering is its.
        begun = attempted_here()
        if joined is not None:
            lowered, refused, reads, restart = joined
        elif lower_with is not None:
            settled_lower: list[_Whole] = []

            def lower_settled() -> jax.stages.Lowered:
                relowered.clear()
                built = self._lowered_once(args, kwargs, relowered)
                settled_lower.append(built)
                return built[0]

            lowered = lower_with(lower_settled)
            _, refused, reads, restart = settled_lower[-1]
        elif (begun is not None and begun.program is self and begun.abstract == self.abstract_of(args, kwargs)
              and _holds(begun.reads, refusals._snapshot())):
            lowered = begun.lowered
            refused = refusals._snapshot() if begun.refused is None else begun.refused
            reads = begun.reads
            begun.taken.set()
        else:
            lowered, refused, reads, restart = self._lowered_once(args, kwargs, relowered)
        # A program compiled ahead or kept for this target runs as it was compiled (`taking`).
        if (ahead := taken(lowered, None)) is not None:
            return ahead(), None, _accepted([], lowered, relowered, refused, reads)
        # Its first compile from that thread, where it lowers the program begun there.
        first = None
        if (begun is not None and begun.offline == compiling.offline(compiling.devices_of(lowered) or ())
                and begun.policy == compiler_policy(compiling.overrides(begun.lowered, None))
                and begun.options_key == compiling.option_key(lowered, None)
                and (lowered is begun.lowered or compiling.CompiledOnce.key(begun.lowered, None)
                     == compiling.CompiledOnce.key(lowered, None))):
            first = begun.attempt.result()
        kept_from: list[jax.stages.Lowered] = []

        def relower_fn() -> jax.stages.Lowered:
            if lower_with is None:
                return self._relowered(args, kwargs, relowered, restart)
            return lower_with(lambda: self._relowered(args, kwargs, relowered, restart))

        executable = compiling.compiled(
            lowered, relower=relower_fn, first=first, kept_from=kept_from, pool_gather=pool_gather)
        span.built = True
        # The program kept, a relowering's past the trace its refused config is in, or its own.
        settled = _accepted(kept_from, lowered, relowered, refused, reads)
        lowered = kept_from[-1] if kept_from else lowered
        took, = made([(span, None if restart is None else restart.made)])
        if restart is not None:
            restart.keep(lowered, settled.refused, settled.reads, took)
        # A program no file can hold (its trees hold a node no process names) is collected by no digest;
        # a call over arrays alike still runs it (`_Shapes`).
        digest = None
        if (collected := _COLLECTED.get()) is not None:
            digest = stated_digest(lowered, None)
            collected.add(digest, executable)
        _heard(self, lowered, executable)
        return executable, digest, settled

    def shapes(self, *args, **kwargs):
        """The shapes a call returns, its function traced for them alone (`jax.eval_shape`), or as an earlier
        process kept them (`restarts.Restart.shapes`), outside a trace, whose own values no key names."""
        numbers, dynamic, named = self._arguments(args, kwargs)
        # Its static arguments alone: JAX's caches keep what a traced function closes over.
        count, fixed = len(args), {at: args[at] for at in numbers}
        fixed_named = {name: value for name, value in kwargs.items() if name in self.names}

        def called(dynamic: tuple, named: dict):
            given = iter(dynamic)
            positional = [fixed[at] if at in fixed else next(given) for at in range(count)]
            return self.function(*positional, **fixed_named, **named)

        evaluated = functools.partial(jax.eval_shape, called, dynamic, named)
        restart = self._restart(args, kwargs) if jax_core.trace_state_clean() else None
        return evaluated() if restart is None else restart.shapes(evaluated)

    def is_kept(self, *args, **kwargs) -> bool:
        """Whether an earlier process kept the program a call's compile here lowers, which then reads it
        (`restarts.Restart.read`): asked under what that compile lowers it under, as its key holds that."""
        restart = self._restart(args, kwargs)
        return restart is not None and restart.read() is not None

    def _restart(self, args: tuple, kwargs: dict) -> Restart | None:
        """Where a call of a `restarted` program is kept for the next process (`restarts.place`), whatever
        block it is lowered in: the program says it alone, so each process compiles one module of a call. A
        run that measures the launches its trace makes keeps none (`tuning_evidence.measuring`), which its
        first process alone may do, and says so to the others (`restarts.Restart.found`)."""
        from . import restarts, tuning_evidence

        if not self.restarted:
            return None
        return restarts.place(self, args, kwargs, measured=tuning_evidence.captures())

    def _lowered_once(self, args: tuple, kwargs: dict, relowered: Relowered) -> _Whole:
        """The call's program lowered (`_lowered_aside`), or as an earlier process kept it, traced here no
        more (`restarts.Restart.found`), with where it is kept."""
        restart = self._restart(args, kwargs)
        if restart is None or (held := restart.found()) is None:
            return (*self._lowered_aside(args, kwargs, relowered, restart), restart)
        _facts.replay(held[2])
        return (*held, restart)

    def lower(self, *args, **kwargs) -> jax.stages.Lowered:
        """The call's program lowered as its compile lowers it (`_lowered_aside`): its launches certified
        aside while it traces, on the compile threads, and lowered afresh past a refused config (traced and
        lowered alone, each launch would be certified in turn on the tracing thread)."""
        return self._lowered_aside(args, kwargs, [], self._restart(args, kwargs))[0]

    def trace(self, *args, **kwargs) -> jax.stages.Traced:
        return self._snapshot_trace(args, kwargs)[0]

    def _snapshot_trace(self, args: tuple, kwargs: dict) -> _Trace:
        """A call's trace, the launches refused as it traced (`refusals.refusal_snapshot`) and the facts it
        read, its jit their own call's (`_held_jit`), as JAX's trace cache keys on none of them: a trace
        after a seeded refusal derives past it (row 12165)."""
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
        a held jit's trace recording a refusal takes nothing (`refusals.ReadingRefused`), likewise
        retraced."""
        # Past a held jit's trace that refused, a jit of its own each time, so its retrying ends.
        unheld = fresh
        while True:
            snapshot = refusals._snapshot()
            key = None if unheld else self._held_key(args, kwargs)
            held = None if key is None else self._held_jit(key)
            marks = route_marks()
            jit = held if held is not None else self._jitted(gpu=lambda: self._targets_gpu(args, kwargs))
            outcome, reads = _read_by(functools.partial(
                self._traced, (jit, snapshot), args, kwargs, frozen=held is not None))
            if isinstance(outcome, refusals.ReadingRefused):
                # A held jit's trace recorded a refusal (its cached program dropped): it took nothing, and
                # the next trace, under the refusals with it, takes a jit of its own.
                withdrawn(marks)
                unheld = True
                continue
            traced, (made, under), program = outcome
            reads = self._trace_facts(program, reads)
            if reads is None:
                if held is not None:
                    self._invalidated(key, held)
                withdrawn(marks)
                unheld = True
                continue
            raced = refusals._snapshot() != under
            if held is not None and (raced or under != snapshot):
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

    def _arguments(self, args: tuple, kwargs: dict) -> tuple[Collection[int], tuple, dict]:
        """Split arguments the same way for direct dispatch and calls inside another trace."""
        if not self.numbers and not self.names:
            return (), args, kwargs
        numbers = {n % len(args) for n in self.numbers if -len(args) <= n < len(args)}
        dynamic = tuple(arg for at, arg in enumerate(args) if at not in numbers)
        named = {name: value for name, value in kwargs.items() if name not in self.names}
        return numbers, dynamic, named

    def _keyed(self, args: tuple, kwargs: dict, signature: Callable[..., Hashable]
               ) -> tuple[Hashable, tuple, dict]:
        numbers, dynamic, named = self._arguments(args, kwargs)
        # Include static types, as jit does. True and 1 are two programs.
        positional = tuple((n, type(args[n]), args[n]) for n in sorted(numbers)) if numbers else ()
        keywords = (tuple((k, type(kwargs[k]), kwargs[k]) for k in sorted(kwargs) if k in self.names)
                    if self.names else ())
        leaves, structure = jax.tree.flatten((dynamic, named))
        return (len(args), (positional, keywords), structure, tuple(map(signature, leaves)),
                self.execution_context(), jax.sharding.get_mesh()), dynamic, named

    def execution_context(self) -> tuple:
        """A dispatch checks this before lowering. Include measured links and ambient compiler
        options, which JAX's trace context omits."""
        from dew.nn.sharding import link_context

        policy = compiler_policy(self.options)
        ambient = effective_compiler_options(gpu=True)
        links = link_context()
        if not ambient and not links:
            return jax_config.trace_context(), policy
        scoped = tuple(sorted((k, repr(v)) for k, v in ambient.items()))
        return jax_config.trace_context(), policy, scoped, links


def _given_tuple(given) -> tuple:
    """jit's argnums or argnames as a tuple: none, one (an int or a str) or several."""
    return () if given is None else (given,) if isinstance(given, int | str) else tuple(given)


type TraceContext = tuple[tuple, jax.sharding.Mesh, tuple, tuple, tuple, tuple, bool]


_KEYED_ENV = tuple(sorted(_environment.KEYED))


def trace_context(*, facts_apart: bool = False, launch: bool = False,
                  collecting_stated: bool = False) -> TraceContext:
    """This thread's context a trace reads beside its function and argument types: the key of a trace kept
    outside the compile point. What JAX keys a trace on (its configuration's traced states, meshes and
    contexts, and Dew's contexts but the launches and routes a trace records, `_cache.unrecorded`); the
    concrete mesh in place, read even in a trace, unlike `jax.sharding.get_mesh`; what a model reads from the
    step's own entry, by value (`dew.nn.sharding.trace_context`, not what the entry sets anew,
    `sharding.STATED`); every other context variable set but those no trace reads (`_cache.untraced`), one of
    Dew's read with no fallback holding its default as one unset (`_cache.elided_at_default`); Flax's logical
    axis rules; Dew's environment variables that may change a computation (`dew._environment.KEYED`); whether
    XLA's flags ask for deterministic operations (`_devices.deterministic_ops_requested`). With `facts_apart`,
    contexts read only as facts or fact scopes leave it (`_cache.READ_AS_FACTS`, `_cache.FACT_STATES`,
    `_cache.SCOPE_STATES`). With `collecting_stated`, active `_cache.COLLECTING` contexts state as
    `_cache.COLLECTS` directly. A Rime launch verdict excludes `OUTSIDE_LAUNCH`."""
    from dew.nn import sharding

    traced = _cache.unrecorded_trace_context(facts_apart=facts_apart, collecting_stated=collecting_stated)
    apart = _cache.apart_contexts(sharding.STATED, facts_apart=facts_apart, launch=launch)
    collecting = _cache.COLLECTING if collecting_stated else ()
    defaulted = _cache.DEFAULTED_STATED
    variables = []
    for variable, value in contextvars.copy_context().items():
        if variable in apart or isinstance(value, decimal.Context):
            continue
        held = (_cache.COLLECTS if (collecting_stated and value is not None and variable in collecting)
                else stated(value))
        if variable not in defaulted or defaulted[variable] != held:
            variables.append((variable, held))
    if len(variables) > 1:
        variables.sort(key=lambda pair: (pair[0].name, id(pair[0])))
    env_get = os.environ.get
    return (traced, mesh_lib.get_concrete_mesh(), sharding.trace_context(), tuple(variables),
            _facts.stated_rules(_cache._flax_nn().get_logical_axis_rules()),
            tuple((name, value) for name in _KEYED_ENV if (value := env_get(name)) is not None),
            deterministic_ops_requested())


@dataclasses.dataclass(frozen=True)
class PriceContext:
    """An across-process price context, not an executable key.

    JAX states are named typed values, including manual axis sizes; mesh gives axis types and devices.
    Placement holds logical links, parameter layouts and stage-local sites. Assumption holds generation and
    lowering mode. Selector holds named compiler and certification options; environment holds the values of
    Dew's variables that may change a computation (`dew._environment.KEYED`).
    """

    jax_states: tuple
    mesh: tuple
    placement: tuple
    logical_axes: tuple
    assumption: tuple | None
    selector: tuple
    environment: tuple
    deterministic: bool


@dataclasses.dataclass(frozen=True)
class KernelContext:
    """The caller's state for one kernel. A process-local name never enters a shared store."""
    key: PriceContext | str
    emitted: PriceContext | None = None
    """Known selector facts without opaque client values. Never authorizes a shared lookup."""

    @property
    def portable(self) -> PriceContext | None:
        return self.key if isinstance(self.key, PriceContext) else None

    @property
    def symbol(self) -> KernelContext:
        """The selector facts that distinguish emitted code, independent of local client names."""
        if self.portable is not None and self.emitted is None:
            return self
        return KernelContext(self.emitted or "")


_LOCAL_KERNELS: weakref.WeakValueDictionary[TraceContext, KernelContext] = weakref.WeakValueDictionary()


def kernel_context() -> KernelContext:
    """The state a launch's kernels are traced in, as their names key it (`launch_names.named`), whether a
    program traces them or certification replays them alone: inside a program (`_PASSING`), which changes no
    kernel's body but its hooks', whose traced programs their names hold (`launch_names.called_name`), and
    under no route choices, pins, stored picks read, or outer
    settings (`generation.chosen`, `tuning.pinned`, `tuning.reading`; a tuned pick's count no price states,
    `_cache.KERNEL_TUNES`), which choose a program's
    launches and their configs, each a part of its kernels' names, never a launch's body;
    recording into none of a trace's collections (`_cache.RECORDING`: a certification's capture, a routes
    block), which a trace records its launches into, the program the same under any of them; and certified
    on no device, for no run's devices, read for no binaries (`refusals.certifying`, `refusals.targeting`,
    `compiling.for_devices`, `compiling.kernels_read`), which pick the device a launch's configs are
    certified and compiled on, whose capacities its launch's identity holds (`refusals._identity`), never what
    a kernel's body is (a kernel named while a compile-only GPU certified it and again in a program on no
    certifying device was two contexts, which no store keyed from then on); and its devices stated as a
    lowering worker rebuilds its parent's (`lowering_workers.Placement.mesh`), by their kind and ids, never
    by where they run (`_price_device`'s `provenance`): a kernel's body is one lowered for an attached GPU
    and for a compile-only one of its kind, where a parent on its own GPUs named every kernel its workers
    lowered on their compile-only ones apart from theirs, and lowered each again."""
    from dew.nn.kernels import compiling

    with (_records.scoped(_PASSING, value=True), _cache.TUNING_READS(0),
          _cache.KERNEL_CHOICES(()), _cache.KERNEL_PINS(()), _cache.unrecorded(),
          _records.scoped(refusals._CERTIFYING, None),
          _records.scoped(refusals._TARGETED, None), _records.scoped(compiling._FOR_DEVICES, value=False),
          _records.scoped(compiling._KERNELS_READ, value=False)):
        trace = trace_context(launch=True)
        if (portable := price_context(_trace=trace, provenance=False)) is not None:
            # External JAX contexts are last. They still key the cache, even when their
            # values are portable, but never name launch sites in a distributed module.
            if portable.jax_states and portable.jax_states[-1][0] == "user_context":
                return KernelContext(portable, _symbol_context(trace))
            return KernelContext(portable)
        # Neither a repr nor a hash distinguishes arbitrary clients' context values. Match them
        # by equality here and keep the opaque trace out of the process's launch and verdict tables.
        with refusals.guarded():
            context = _local_kernel(trace)
            if (scope := refusals._SCOPE.get()) is not None:
                scope.contexts.add(context)
            if (settlement := refusals._SETTLING.get()) is not None:
                settlement.contexts.add(context)
            return context


DECISIONS_HELD = 256
"""How many of a kernel's held decisions (`choice_context`'s) a cache holds, the least recently taken
dropped past them: a model's distinct projections, each shape once."""


def _symbol_context(trace: TraceContext) -> PriceContext | None:
    return _price_context_from(trace, tuple(jax_config.trace_context_names()), provenance=False, symbol=True)


@functools.lru_cache(maxsize=DECISIONS_HELD)
def _local_kernel(trace: TraceContext) -> KernelContext:
    """Name an opaque trace, retaining it across eviction while a scope or settle still uses it."""
    if (name := _LOCAL_KERNELS.get(trace)) is None:
        name = _LOCAL_KERNELS[trace] = KernelContext(secrets.token_hex(), _symbol_context(trace))
    return name


def choice_context(base: tuple[Hashable, Hashable] | None = None) -> tuple[Hashable, Hashable]:
    """The context a kernel of Dew's is chosen in, which every held kernel decision keys (`_cache.holding`:
    a grouped product's fusion, a squared product's, a projection's launch): the derivation's
    (`setting.context`: the mesh, the target priced for, the numerics and precision) beside the thread's
    trace context less the contexts a trace reads only as facts (`trace_context`'s `facts_apart`: the
    device a launch is certified on), reusing a precomputed `base` where given. Those facts and the
    individual launch refusals are recorded and validated per entry by `_cache.holding`
    (`_facts.traced_fact`, `refusals.refusals_of`), so a refusal on one launch invalidates only entries that
    read that launch's refusals."""
    if base is not None:
        return base
    from dew.nn.kernels import setting

    # Whether a block around it collects what its traces select or price, never which collection: a held
    # decision collects again where taken (`_cache.collecting`), each weighing a collection apart.
    return setting.context(), trace_context(facts_apart=True, collecting_stated=True)


def price_context(*, _trace: TraceContext | None = None, provenance: bool = True) -> PriceContext | None:
    """Portable selector options and semantic placement, or None where any live state is unknown; its devices
    with where they run (`_price_device`'s `provenance`), or without, as a kernel's context states them.

    The optional trace snapshot is the process price's already captured one; a snapshot captured
    before JAX registered additional traced states is declined (None). No refusal registry keys
    this state: a saved price re-asks the launch facts that its own trace read.
    """
    trace = trace_context() if _trace is None else _trace
    names = tuple(jax_config.trace_context_names())
    if len(trace[0]) != len(names):
        return None
    return _price_context_from(trace, names, provenance)


@dataclasses.dataclass(frozen=True)
class _TracedSelector:
    """One traced `_cache` context serialized directly into `PriceContext.selector` with its stable label
    and normalization rule."""

    label: str
    context: object
    normalize: Callable[[object], Hashable]


def _selector_schema() -> tuple[contextvars.ContextVar | _TracedSelector, ...]:
    """Single ordered selector schema: stable label, value source (`ContextVar` or traced `_cache` context),
    and normalization rule, preserving exact `price_context` and `kernel_context` entries."""
    from dew.nn.kernels import compiling, generation

    return (
        _COMPILED_WITH, _PASSING, generation.LOWERED_FOR,
        _TracedSelector("dew_reading_picks", _cache.TUNING_READS,
                        lambda raw: None if raw is None else bool(raw)),
        *refusals.price_settings(), *compiling.price_settings(),
    )


def price_settings() -> tuple[contextvars.ContextVar, ...]:
    """The `ContextVar` selector settings carried by `_selector_schema()`."""
    return tuple(entry for entry in _selector_schema() if isinstance(entry, contextvars.ContextVar))


@functools.cache
def _told_unstated(names: tuple[str, ...]) -> None:
    """Warn, once a process, that kernels traced where the context variables `names` are set are priced and
    lowered afresh in each: no price states them (`price_context`), nor were they registered as none's
    (`dew._cache.outside_pricing`, a variable of Dew's)."""
    _log.warning("kernels traced while the context variables %s are set are priced and lowered again in "
                 "every process, as Dew cannot tell what a kernel reads of them: it costs compile time, no "
                 "result, and a trace outside the code that sets them keeps its kernels", ", ".join(names))


@functools.lru_cache(maxsize=64)
def _price_context_from(trace: TraceContext, names: tuple[str, ...], provenance: bool, *,
                        symbol: bool = False) -> PriceContext | None:
    traced, mesh, placement, scoped, axes, environ, deterministic = trace
    # A name is not a ContextVar identity. Admit only the actual selector settings, never another
    # library's variable of the same name or a live callback in one of the settings.
    schema = _selector_schema()
    settings = tuple(entry for entry in schema if isinstance(entry, contextvars.ContextVar))
    active = dict(scoped)
    if not symbol and (unstated := [key.name for key in active if key not in settings
                                  and key not in _cache.OUTSIDE_PRICING]):
        _told_unstated(tuple(unstated))
        return None
    assumed = _lowering_mode()
    try:
        priced = functools.partial(_price_state, provenance=provenance)
        states = price_states(traced, names, provenance=provenance, symbol=symbol)
        selector = tuple(
            (entry.label, entry.normalize(traced[_cache.STATE_INDEX[entry.context]]))
            if isinstance(entry, _TracedSelector)
            else (entry.name, priced(active.get(entry)))
            for entry in schema
        )
        return PriceContext(states, _price_mesh(mesh, provenance), tuple(map(priced, placement)),
                            tuple(map(priced, axes)), assumed, selector, environ, deterministic)
    except Unestablished as refused:
        _log.debug("selector context is not portable: %s", str(refused))
        return None


def price_states(traced: tuple, names: tuple[str, ...], *,
                 provenance: bool = True, symbol: bool = False) -> tuple[tuple[str, Hashable], ...]:
    """JAX's trace states `traced` (named `names`) as a price states them, the same in every process whatever
    order its modules registered them in: each named state by its name and each of Dew's contexts by its
    label (`_cache.STATE_LABELS`), in the order of those; then each other library's context, in its order,
    where it is configured (tokamax's unset configuration, its ops' `user_context`, configures nothing: as no
    context); none Dew leaves unpriced (`_cache.UNPRICED_STATES`). Its devices with where they run, or
    without (`_price_device`'s `provenance`)."""
    named, others = [], []
    for at, (name, value) in enumerate(zip(names, traced, strict=True)):
        if at in _cache.UNPRICED_STATES:
            continue
        label = _cache.STATE_LABELS.get(at, name)
        if label != "user_context":
            named.append((label, _price_state(value, provenance=provenance)))
        elif not symbol and not unconfigured(value):
            others.append((label, _price_state(value, provenance=provenance)))
    return (*sorted(named, key=lambda state: state[0]), *others)


def _lowering_mode() -> tuple[str, bool, bool] | None:
    """The mode a kernel lowers in, as its price context states it (`_price_context_from`): an assumption's
    generation, `interpreted` and `portable`, or, with none, the GPU the call is placed on, its own lowering
    neither interpreted nor portable, as an assumption of that GPU states it; None off a GPU. A lowering
    worker assuming the target its parent's own GPU states (`lowering_workers`) names its kernels as its
    parent does, where the parent's unassumed context stated none and every kernel it was sent was lowered
    again."""
    from dew.nn.kernels import generation

    found = generation.assumption()
    if found is not None:
        return found.generation, found.interpreted, found.portable
    return (generation.device_generation(), False, False) if generation.backend() == "gpu" else None


def unconfigured(value) -> bool:
    """Whether `value` is tokamax's unset configuration (its `_DEFAULT`, the `user_context` a tokamax op
    traces under), which no kernel's body reads: a kernel named under it and under no user context is one."""
    if type(value) is not object:
        return False
    from tokamax._src.config import _DEFAULT

    return value is _DEFAULT


def _price_state(value, *, provenance: bool = True):
    """Only typed selector data; an unknown extension value or a callable cannot name a store entry, but a
    class its module defines (a pinned op's, `tuning.pinned`), named by where it is defined. Its devices with
    where they run, or without (`_price_device`'s `provenance`)."""
    priced = functools.partial(_price_state, provenance=provenance)
    if value is jax_config.config_ext.unset:
        return ("jax unset",)
    if unconfigured(value):
        return ("tokamax default",)
    if value is None or type(value) in (bool, int, float, str):
        return value
    if isinstance(value, xla_metadata_lib.XlaMetadata):
        # The attributes a block marks its operations with (`jax.experimental.xla_metadata.set_xla_metadata`):
        # none left (a mark lifted within it) as none set.
        return priced(value.val) if value.val else None
    if isinstance(value, enum.Enum):
        return type(value).__module__, type(value).__qualname__, value.name
    if isinstance(value, type) and "<locals>" not in value.__qualname__:
        return "class", value.__module__, value.__qualname__
    if isinstance(value, Assumption):
        # Target capacities and rates have their own key; this slot states only the lowering mode.
        return ("assumption", value.generation, value.interpreted, value.portable)
    if isinstance(value, jax_core.AxisEnv):
        return ("axis environment", priced(value.axis_sizes), priced(value.spmd_axis_names),
                priced(value.explicit_mesh_axis_names))
    if isinstance(value, jax.Device):
        return _price_device(value, provenance)
    if isinstance(value, jax.sharding.Mesh):
        return _price_mesh(value, provenance)
    if isinstance(value, AbstractMesh):
        dev = value.abstract_device
        device = None if dev is None else (dev.platform, dev.device_kind, dev.num_cores)
        return ("abstract mesh", priced(value.shape), priced(value.axis_types), device)
    if isinstance(value, Mapping):
        entries = ((priced(k), priced(v)) for k, v in value.items())
        return ("mapping", tuple(sorted(entries, key=repr)))
    if isinstance(value, (tuple, list)):
        return tuple(map(priced, value))
    if isinstance(value, (set, frozenset)):
        return ("set", tuple(sorted(map(priced, value), key=repr)))
    if isinstance(value, np.dtype):
        return "dtype", value.name
    if (handle := _rime_facts.target_handle_of(value)) is not None:
        return type(value).__module__, type(value).__qualname__, handle.semantic_key()
    if not callable(value) and dataclasses.is_dataclass(value) and type(value).__module__.startswith("dew."):
        return (type(value).__module__, type(value).__qualname__, tuple(
            (field.name, priced(getattr(value, field.name))) for field in dataclasses.fields(value)))
    raise Unestablished(f"cannot state {type(value).__qualname__} in a fusion price")


def _price_mesh(mesh: jax.sharding.Mesh, provenance: bool = True) -> tuple:
    devices = () if mesh.empty else tuple(_price_device(device, provenance) for device in mesh.devices.flat)
    return "concrete mesh", _price_state(mesh.shape), _price_state(mesh.axis_types), devices


def _price_device(device, provenance: bool = True) -> tuple:
    """A device by its platform, kind and id; with `provenance`, by where it runs too: the process it is in
    and whether it is compile-only (`deviceless`), as a program's price states it, whose XLA compile tunes
    on an attached GPU alone. A kernel's context states neither (`kernel_context`): a lowering worker
    rebuilds its parent's devices compile-only and in its own process, each of its kind and id, and lowers
    them the body its parent would."""
    stated = device.platform, device.device_kind
    if provenance:
        return "device", *stated, device.process_index, device.id, deviceless(device)
    return "device", *stated, device.id


def held_context() -> Hashable:
    """A whole program's state, including its refusal snapshot. A span held with
    recorded facts can instead check just the launch identities it queried."""
    return trace_context(), refusals.refusal_snapshot()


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
        layout = shaped.format.layout
        # XLA reports an untiled layout with an empty tuple. JAX's Layout constructor defaults
        # to None. Normalize the signature only, preserving the declared layout and packed sizes.
        if (isinstance(layout, Layout) and layout.tiling == () and not layout.sub_byte_element_size_in_bits
                and not (jax.numpy.issubdtype(shaped.dtype, np.integer)
                         and jax.numpy.iinfo(shaped.dtype).bits < 8)):
            layout = layout.update(tiling=None)
        return shaped.shape, shaped.dtype, shaped.weak_type, shaped.sharding, layout
    return type(leaf), np.shape(leaf), np.result_type(leaf)


UNGRAPHED_OPTIONS: Mapping[str, Option] = options_of(UNGRAPHED_FLAG)
"""The XLA options of a program compiled without CUDA command buffers (`program`'s `step`), as a process
given `dew.telemetry.benchmark.UNGRAPHED_FLAG` runs: a timed one's, whose command buffers CUPTI does not read
whole (`dew.telemetry.benchmark.Ungraphed`), and a server's admitting step's, whose fresh inputs update a
command buffer before it can replay (`dew.inference.serving_kernel.decode_programs`)."""


def program[**P, R](function: Callable[P, R], *, step: Mapping[str, Option] | None = None,
                    restarted: bool = False, **arguments: Unpack[JitArguments]) -> OuterProgram:
    """`function` jitted with the XLA options a program compiles with (`compiler_options`), and, in a
    training step, the step's own beside them (`step`, `dew.training.memory.step_compiler_options`), with the
    rest of `jax.jit`'s `arguments`, compiled through the kernel templates' reports (`OuterProgram`), which
    choose each lowering's GEMM backend from its own dots (`compiling.targeted`): one program for each
    function, options and arguments, which every call with the same reuses. Every outer program Dew compiles
    is one of these, but those whose owner keeps them: an objective's (`Objective.program`, for what runs its
    modules) and a closure's or a bound method's a run makes (`owned_program`). One `restarted` a process
    started again runs as an earlier one traced it (`answering`)."""
    options = merged(compiler_options(), step)
    return _program(
        function, tuple(sorted(options.items())), restarted=restarted,
        static_argnums=arguments.get("static_argnums"),
        keep_unused=arguments.get("keep_unused", False),
        static_argnames=arguments.get("static_argnames"), donate_argnums=arguments.get("donate_argnums"),
        donate_argnames=arguments.get("donate_argnames"),
        in_shardings=_Placed.of(arguments["in_shardings"]) if "in_shardings" in arguments else None,
        out_shardings=_Placed.of(arguments["out_shardings"]) if "out_shardings" in arguments else None)


answering = functools.partial(program, restarted=True)
"""`program` of what a request's answer waits on, a server's, a scorer's or a generation's: a process started
again runs each as an earlier one traced it (`dew.nn.kernels.restarts`)."""


def _fresh[**P, R](function: Callable[P, R]) -> Callable[P, R]:
    """`function` as a callable of its own: JAX keys its trace cache on the function a jit wraps, so a jit
    of it traces afresh where one of `function` would reuse a held trace. Each run of it marks where a call
    reads its facts (`_read_by`), so a traced run is told from one JAX's cache answered, and the compile it
    runs in (`telemetry.compiles.tracing`)."""
    @functools.wraps(function)
    def called(*args: P.args, **kwargs: P.kwargs) -> R:
        if (ran := _RAN.get()) is not None:
            ran.append(True)
        tracing()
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
        qwix_entry()
        returned = call()
    return returned, reads if ran else None


def owned_program[**P, R](function: Callable[P, R], *, step: Mapping[str, Option] | None = None,
                          restarted: bool = False, **arguments: Unpack[JitArguments]) -> OuterProgram:
    """`function` compiled as `program` compiles it, through Dew's compile point, but kept by no cache of
    Dew's: its caller holds it, and it goes with its caller's last reference. A closure or bound method a
    run makes takes this one, as `program`'s process-wide cache would keep it and the run it closes over
    for good."""
    return OuterProgram(function, restarted=restarted, compiler_options=merged(compiler_options(), step),
                        **arguments)


def jit[**P, R](function: Callable[P, R], **arguments: Unpack[JitArguments]) -> OuterProgram:
    """`function` compiled through Dew's compile point, as `jax.jit` compiles it (static arguments, donated
    arguments, placements), its gradients' too, whichever order `jax.grad` and it take. Its caller holds the
    program (`owned_program`)."""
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
        context = self.program.execution_context()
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
def _program[**P, R](function: Callable[P, R], options: tuple[tuple[str, Option], ...], *, restarted: bool,
                     static_argnums: int | tuple[int, ...] | None = None,
                     static_argnames: str | tuple[str, ...] | None = None,
                     donate_argnums: int | tuple[int, ...] | None = None,
                     donate_argnames: str | tuple[str, ...] | None = None,
                     keep_unused: bool = False,
                     in_shardings: _Placed | None = None, out_shardings: _Placed | None = None
                     ) -> OuterProgram:
    # Arguments `program`'s caller left out are left to jit (an explicit None placement is a `_Placed`):
    # jit reads static positions from static names only where it is given no positions.
    arguments: JitArguments = {"keep_unused": keep_unused}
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
    return OuterProgram(function, restarted=restarted, compiler_options=dict(options), **arguments)
