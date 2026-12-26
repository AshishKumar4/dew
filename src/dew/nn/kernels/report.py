"""What Mosaic GPU's compiles say of each kernel, what the templates' resource models are checked against.
A compile (`compiled`, kernel-templates.md §7) reads each kernel's registers a thread and spilled bytes from
its executable's binary (`binaries`): a launch whose kernel spills is refused (`refused`), its program
lowered again with the next config its derivation's own rule takes, until none spills or none is left
(`settled`), each refusal a model miss (`misses`). The CPU suite's compile gate (tests/kernel_compile.py)
reads the binaries too. Each kernel's name carries the launch that traced it (`named`), so a binary names
its launch and config."""

import contextlib
import contextvars
import dataclasses
import functools
import hashlib
import json
import logging
from collections.abc import Callable, Hashable, Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from typing import TYPE_CHECKING

import jax

from dew import _cache, _facts, _records
from dew._code import op_provenance, provenance_code
from dew.nn.kernels import (
    assemblers,
    compiling,
    generation,
    lowering_workers,
    lowerings,
    targets,
    verdict_store,
)
from dew.nn.kernels.assembled import (
    SERIALIZED,
    Binary,
    BlockNeed,
    binaries,
    carried_entries,
    decoded_entries,
    executable_thunks,
)
from dew.nn.kernels.kernel_names import callers, kernel_of
from dew.nn.kernels.refusals import (
    _ASIDE,
    _CERTIFYING,
    _GUARD,
    _SETTLING,
    _TARGETED,
    Aside,
    Exhausted,
    Launch,
    Miss,
    Refused,
    _Certificate,
    _certification_name,
    _identity,
    _kept,
    _kept_launch,
    _new_miss,
    _program_calls,
    _proposing,
    _record,
    _refused_launch,
    _registry,
    _reported_in,
    _reporting,
    _Settlement,
    _withdrawn_captures,
    called,
    names,
    refusals_of,
    spilled,
    unblocked,
)
from dew.telemetry import derivations

if TYPE_CHECKING:
    import tokamax

    from dew.nn.kernels.options import PriceContext
    from dew.nn.kernels.tuning import KernelOp

_log = logging.getLogger("dew.kernels")


class Uninspected(RuntimeError):
    """A program XLA compiled whose kernels' binaries could not be read (`_refused_binaries`), its cause the
    reading's error: never a program found spilling nothing, nor a refusal of its compile (a device memory
    miss among them), so a caller weighing whether a program fits reads only its compile's own failures."""


@dataclasses.dataclass(frozen=True)
class Certification:
    """Executable kernel entries for one launch configuration, with the source of its verdict."""
    op: str
    config: Hashable
    kernels: dict[str, tuple[str, "Binary"]]
    stored: bool
    device: Hashable
    """The GPU it was certified on (`_certifying_device`, a `jax.Device`), whose assembler's answer it is."""

    @property
    def refused(self) -> tuple["Binary", ...]:
        """Its kernels the GPU's assembler refuses (`Binary.refused`)."""
        return tuple(binary for _, binary in self.kernels.values() if binary.refused)


_CERTIFIED: dict[tuple, Certification] = {}
"""Each launch certified (`certified`), by its identity, config, device and product."""

_UNCERTIFIED: dict[tuple, str] = {}
"""Each launch certification could not compile alone (`certified`), by its identity, config, device and
product: why."""


@dataclasses.dataclass(frozen=True)
class _AsideLaunch:
    """A launch certified aside (`certifying_aside`): what `certified` read of it, each reporting scope it
    was taken in (`_reporting`; its queueing's, then one per scope that took it again, each recording
    its one replay's verdict, row 12007), and its replay's kernels to come once its call was reached
    (`_capture`), from a lowering the block reserved (`owned`) or another caller's it reads."""
    op: "KernelOp"
    arguments: "tokamax.BoundArguments"
    config: Hashable
    device: Hashable
    stored: str | None
    reporting: list[tuple]
    target: "targets.GpuTarget"
    """The GPU it was queued for, its identity's (`_identity`), which its derivation is read for as it
    settles (`_offered_again`), whatever GPU is in effect as the block drains."""
    placement: lowering_workers.Certifying
    """The placement at certification, shared by the worker and the local replay."""
    kernels: Future | None = None
    owned: bool = False
    shipped: Future | None = None
    """What a lowering worker made of it (`lowering_workers.shipped`), which its lowering here reads."""


def _submitted(aside: Aside, key: _Certificate, work: Callable[[], tuple[dict, str | None, bool]]) -> None:
    """Run a replay or a launch for another target beside the trace of `aside`'s block. Carry the calling
    thread's JAX settings as well as its Python contexts. Nested launches certify inline so no worker has
    to wait for another slot in this pool."""
    context, held = contextvars.copy_context(), _cache.carried()

    def isolated():
        with held(), unblocked():
            return work()

    with _GUARD:
        if key in _CERTIFIED or key in _UNCERTIFIED:
            return
        lowering, mine = lowerings.reserved(key, functools.partial(context.run, isolated))
        aside.pending[key] = dataclasses.replace(aside.pending[key], kernels=lowering.future, owned=mine)
    if mine and aside.closed:
        lowerings.ran(key, lowering)
    elif mine:
        _pool(aside).submit(lowerings.ran, key, lowering)


def _pool(aside: Aside) -> ThreadPoolExecutor:
    """The compile threads of `aside`'s block (`compile_threads`), opened here at the first launch it
    certifies."""
    from dew.nn.kernels.options import pallas_backends_imported

    with _GUARD:
        if aside.opened is None:
            # Every Pallas backend imported before its threads trace beside this one.
            pallas_backends_imported()
            aside.opened = ThreadPoolExecutor(compiling.compile_threads(), thread_name_prefix="dew-certify")
        return aside.opened


def settled_aside(aside: Aside, settlement: _Settlement) -> frozenset[tuple]:
    """Keep or refuse the launches submitted beside this trace in their original order."""
    with _GUARD:
        captured = list(aside.pending.items())
    try:
        return _settled_captures(aside, captured, settlement)
    except BaseException:
        # Every capture it took withdrawn where it raised (a replay's ValueError): none holds its replay's
        # closure, the next asking lowers afresh (a trace leaves its block first).
        _withdrawn_captures(captured)
        raise


def _alone(each: _AsideLaunch) -> tuple[dict, str | None, bool]:
    """`each`'s launch lowered alone where its call was taken and its kernels assembled (`certified`'s, for a
    launch no trace's call is replayed for), for the GPU it was queued for."""
    with generation.as_target(each.target), lowering_workers.awaited(each.shipped):
        return _assembled_launch(
            lowered_launch(each.op, each.arguments, each.config, each.placement), each.device)


def _settled_captures(aside: Aside, captured: list[tuple[_Certificate, _AsideLaunch]], settlement: _Settlement
                      ) -> frozenset[tuple]:
    """`_settled_aside`'s keeping of each of `captured`, in order, the keys of those refused."""
    refused = set()
    for key, each in captured:
        with _GUARD:
            aside.pending.pop(key, None)
            # One certified meanwhile (a refusal's ladder, `tuning.KernelOp._certified`; another caller's
            # drain): its verdict is this block's to apply to its own scopes, which that caller never held.
            done = _CERTIFIED.get(key)
        if done is not None:
            spilling = _outcome(key, done)
        elif each.kernels is not None:
            spilling = _result(key, each.op, each.device, each.stored, each.kernels)
        else:
            continue
        if spilling:
            with _GUARD:
                scopes = tuple(each.reporting)
            kept = True
            launch = Launch(key.identity, type(each.op).__name__, each.config, shared=key.launch[0])
            refused_kernels = spilled(spilling)
            for reporting in scopes:
                # Refused in each scope its call was taken in, whatever scope drains it.
                with _reported_in(reporting):
                    _refused_launch(key.identity, each.config, refused_kernels)
                    kept = _offered_again(key.identity, each) and kept
                # Held by the settle (`settling`) until a retry, under its own context, steps past it (row
                # 11786).
                with _GUARD:
                    settlement.deferred.append((key, launch, spilling, reporting))
            # A trace afresh would take a kept one again (`keep_refusal`): none is asked for it.
            if not kept:
                refused.add((key.launch, key.config))
    settlement.refused.update(refused)
    return frozenset(refused)


def _offered_again(identity: str, each: _AsideLaunch) -> bool:
    """Whether `each`'s launch, refused at its config in this context's registry, has its derivation offer
    that config again (`tuning.KernelOp.keeps`), read for the GPU it was queued for; kept where so."""
    with generation.as_target(each.target):
        offered = each.op.keeps(each.arguments, each.config, identity=identity)
    if offered:
        _kept_launch(identity, each.config)
    return offered


def _certifying_key(op, arguments: "tokamax.BoundArguments", config: Hashable
                    ) -> tuple[_Certificate, object] | None:
    """Keep certificates separate by program, configuration, device and portable context."""
    device = _certifying_device() if certifying_kind() is not None else None
    if device is None or arguments.arguments.get("interpret"):
        return None
    from dew.nn.kernels import options

    context = options.kernel_context()
    target, selector = generation.gpu_target(), context.symbol
    identity = _identity(op, arguments, target, context=context)
    shared = identity if selector is context else _identity(op, arguments, target, context=selector)
    return _Certificate(identity, config, (shared, device.id, device.device_kind), context.portable), device


def _stored_certification(op, arguments: "tokamax.BoundArguments", key: _Certificate, device) -> tuple:
    """The key the launch certified as `key` keeps its verdict under for `device`'s generation, and that
    verdict where its store holds one (`verdict_store.stored_verdict`), else None."""
    from dew.nn.kernels import verdict_store

    target = verdict_target(device)
    stored = _verdict_key(key.identity, key.config, key.context, op_provenance(op, arguments.arguments),
                           target)
    return stored, None if stored is None else verdict_store.stored_verdict(target, stored)


def certified(op, arguments: "tokamax.BoundArguments", config: Hashable, *,
              tracing: bool = False) -> tuple[Binary, ...] | Callable | None:
    """The binaries the assembler refused, empty on success or pending, None for a launch
    that must compile in its enclosing program. A caller tracing this config may receive
    a callback to certify the traced program. A standalone offer ships immediately with
    the same target, placement and trace state that informed its selection."""
    if _cache.KERNEL_TRIAL.value is not None or (found := _certifying_key(op, arguments, config)) is None:
        return ()
    key, device = found
    aside = _ASIDE.get()
    reporting = _reporting()
    with _GUARD:
        held = _CERTIFIED.get(key)
        if held is None:
            if key in _UNCERTIFIED:
                return None
            if aside is not None and (taken := aside.pending.get(key)) is not None:
                if not any(scope is reporting[0] and records is reporting[1]
                           for scope, records in taken.reporting):
                    taken.reporting.append(reporting)
                return ()
    if held is not None:
        return _outcome(key, held)
    stored, verdict = _stored_certification(op, arguments, key, device)
    if verdict is not None:
        return _kept_certification(key, op, verdict, (), device, read=True)

    # A fresh local alias cannot read an earlier alias's verdict. Certify that tile
    # inline so this trace can take relief immediately if its own binary spills too.
    settlement = _SETTLING.get()
    repeated = settlement is not None and (key.launch, config) in settlement.refused
    if aside is not None and not repeated and not refusals_of(key.identity):
        placement = _certifying_placement(device)
        target = generation.gpu_target()
        sent = lowering_workers.shipped(op, arguments, config, target, placement, len(aside.pending) + 1)
        each = _AsideLaunch(op, arguments, config, device, stored, [reporting], target, placement,
                            shipped=sent)
        aside.pending[key] = each
        if tracing and _traced_for(device):
            return functools.partial(_capture, aside, key)
        _submitted(aside, key, functools.partial(_alone, each))
        return ()

    def lowered_here() -> tuple[dict, str | None, bool]:
        lowered = lowered_launch(op, arguments, config, _certifying_placement(device))
        return _assembled_launch(lowered, device)

    # Lowered once a process (`lowerings`): another's lowering under way read (a block's capture still queued
    # run here), else this one's, reserved here before any other thread asks.
    with _GUARD:
        held = _CERTIFIED.get(key)
        reservation = lowerings.reserved(key) if held is None and key not in _UNCERTIFIED else None
    if reservation is None:
        return None if held is None else _outcome(key, held)
    lowering, mine = reservation
    if mine:
        lowerings.finished(key, lowering, lowered_here)
    else:
        lowerings.ran(key, lowering)
    return _result(key, op, device, stored, lowering.future)


def _result(key: _Certificate, op, device, stored: str | None, future: Future) -> tuple[Binary, ...] | None:
    """Publish a completed certification under the launch key and, if compiled here, its IR key."""
    try:
        kernels, lowered_key, read = future.result()
    except jax.errors.JaxRuntimeError as error:
        _uncertified_launch(key, op, key.config, error)
        return None
    unstored = (stored,) if read else (stored, lowered_key)
    return _kept_certification(key, op, kernels, unstored, device, read=read)


def _blocked(name: str, asked: Mapping[str, int], kind: str) -> "Binary":
    """Kernel `name`'s (`launch_name`'s) binary where XLA refused its launch, compiled alone, for asking past
    a block what `asked` states of each resource (`compiling.resources_asked`, `certified`): refused for the
    first (`Binary.blocked`), its shared bytes its `shared` where stated."""
    kernel, launch, index = kernel_of(name)
    return Binary(kernel, launch, registers=0, frame=0, kind=kind, shared=asked.get("SHARED_MEMORY_BYTES"),
                  index=index, blocked=BlockNeed(*next(iter(asked.items()))))


def _traced_for(device) -> bool:
    """Whether the trace calling a launch lowers its Mosaic GPU kernels for `device`: the capability its
    kernels lower for (`generation.lowering_capability`, as Mosaic GPU infers it where the trace runs) is the
    device's, so its call is replayed for `device` (`_capture`). A trace lowering for another needs a fresh
    trace on the target (`lowered_launch`). Read from the trace's target and placement, never from MLIR's
    insertion point, whose block a lowering's `mlir.lower_fun` holds detached (row 17282: Mosaic GPU's
    `get_arch` raised there, a split decode attention's launches uncompiled)."""
    capability = targets.capability(generation.device_target(device).generation)
    if capability is None:  # no GPU's: a TPU's launches lower for the device the trace names
        return True
    return generation.lowering_capability() == capability


def _uncertified_launch(key: tuple, op, config: Hashable, error: Exception) -> None:
    """XLA refuses the launch alone (a collective's devices): its program's compile reads it as it did
    before certification (`settled`), and the gate names it (`uncertified`)."""
    _log.warning("launch %s at %s is not certified: XLA does not compile it alone (%s)",
                 type(op).__name__, config, str(error)[:200])
    with _GUARD:
        _UNCERTIFIED[key] = str(error)[:400]
        lowerings.withdrawn(key)


def _kept_certification(key: _Certificate, op, kernels: dict, stored: tuple[str | None, ...], device, *,
                        read: bool) -> tuple["Binary", ...]:
    """Publish a verdict once per process, preserving the first result of concurrent callers."""
    kernels = _published(verdict_target(device), stored, kernels)
    found = Certification(type(op).__name__, key.config, kernels, read, device)
    with _GUARD:
        if found.refused:
            _CERTIFIED[key] = found
        else:
            found = _CERTIFIED.setdefault(key, found)
        lowerings.withdrawn(key)
    return _outcome(key, found)


def _published(target: str, keys: tuple[str | None, ...], measured: dict) -> dict:
    """`measured`, a launch's kernels as certified, stored for `target` under each of `keys` stated (its
    tree's, its kernels' IR's), never another key's held verdict: a tree's refusal under the IR key refuses
    every tree of that IR unassembled (row 15489). It takes a refusal any key holds, else its first key's."""
    from dew.nn.kernels import verdict_store

    held = [verdict_store.store_verdict(target, key, measured) for key in keys if key is not None]
    refusing = [each for each in held if any(binary.refused for _, binary in each.values())]
    return (refusing or held or [measured])[0]


def _outcome(key: _Certificate, found: Certification) -> tuple["Binary", ...]:
    """Every passing verdict steps the current scope, including a concurrent publisher's."""
    refused = found.refused
    if not refused and (settlement := _SETTLING.get()) is not None and settlement.deferred:
        settlement.record(key)
    return refused


def verdict_target(device) -> str:
    """The compile target whose verdicts a certification on `device` stores and reads
    (`verdict_store.stored_verdict`): its generation (`generation.device_target`), not its GPU model, since
    the generation names what the assembler builds a launch's kernels for, the verdict's one hardware input.
    An H100, a GH200 and a compile-only H100 share sm90's, so a build certifying for a compile-only GPU
    stores the verdicts a run on its GPU reads."""
    return generation.device_target(device).generation


def _lowered_verdict_key(calls) -> str | None:
    """Key lowered Triton calls by their IR, launch settings and the installed compiler."""
    def stated() -> tuple | None:
        kernels = sorted((call.kind, call.name, hashlib.sha256(call.ir).hexdigest(), call.config)
                         for call in calls if call.kind == "triton")
        if (assembling := assemblers.triton()) is None:
            return None
        return "triton entries", assembling, _verdict_fields(), kernels

    return verdict_store.sealed_key(stated)


def _verdict_key(identity: str, config: Hashable, context: "PriceContext | None",
                 provenance: frozenset[str] | None, target: str) -> str | None:
    """What decides a launch's certification for a compile target (`verdict_target`'s `target`,
    `verdict_store.stored_verdict`) before it traces: its code's provenance, as a stored decision's
    (`verdict_store.sealed_key`), the verdict fields and the CUDA assemblers its launch uses.
    A TPU needs no GPU binding. Only a sealed installation with known assemblers shares verdicts."""
    from dew.nn.kernels.tuning import encoded

    if context is None:
        return None

    def stated() -> tuple | None:
        assembling = assemblers.triton() if targets.capability(target) else ()
        if assembling is None:
            return None
        return (provenance_code(__name__, provenance), assembling, _verdict_fields(), identity,
                encoded(config))

    return verdict_store.sealed_key(stated)


def _verdict_fields() -> list[str]:
    """What a stored verdict states of a kernel, its `Binary`'s fields: a field added keys every verdict
    afresh, where one stored before it decoded without it (row 11796: `Binary.spilled`)."""
    return [field.name for field in dataclasses.fields(Binary)]


def certifications() -> tuple[Certification, ...]:
    """Each launch certified in this process (`certified`)."""
    with _GUARD:
        return tuple(_CERTIFIED.values())


def uncertified() -> dict[tuple, str]:
    """Each launch certification did not compile alone in this process (`certified`), and why."""
    with _GUARD:
        return dict(_UNCERTIFIED)


def missed(op, arguments: "tokamax.BoundArguments", config: Hashable, refused: Sequence["Binary"],
           *, stepped: bool) -> None:
    """Each of `refused`'s kernels (`certified`'s, at `config`) recorded as a miss (`misses`): `stepped`
    where its launch's derivation took another config after its refusal (`refuse_launch`), not where it
    had none left."""
    launch = Launch(_identity(op, arguments, generation.gpu_target()), type(op).__name__, config)
    _recorded([(None, binary, launch) for binary in refused], stepped=stepped)


@_facts.traced_fact
def certifying_kind() -> str | None:
    """The kind of the device a launch is certified on (`_certifying_device`), None where it certifies on
    none: what a certification's verdict reads of the device, one assembler a kind, so a trace reading it (a
    launch's derivation, `certified`) is held by it (`dew._facts.traced_fact`) and not by the device the block
    names (`certifying`, a context read as a fact, `dew._cache.read_as_fact`): a marked span traced certifying
    on one compile-only GPU holds on another of its kind."""
    device = _certifying_device()
    return None if device is None else device.device_kind


def _certifying_device():
    """The device a launch is certified on (`certified`): a block's (`certifying`), else the GPU the trace's
    program runs on: the concrete mesh's (`jax.set_mesh`; a compile-only GPU's where a run's start compiles
    ahead, `dew.training.ahead`), else the mesh's its run targets (`targeting`), else JAX's default device;
    either only where it compiles for that GPU's own generation (`generation.device_target`, whatever
    `assumed` says: Mosaic refuses an assumed generation's TMA copies compiled on another's GPU), else none.
    Certifying on the host's own GPU under a compile-only GPU's mesh, or a run's trace outside it, would
    certify each launch a second time, apart from the start's compile certifying it on the mesh's."""
    from jax._src import mesh as mesh_lib

    named = _CERTIFYING.get()
    if named is not None:
        return named
    placed = mesh_lib.get_concrete_mesh()
    if placed.empty:
        placed = _TARGETED.get()
    if placed is None:
        # JAX's own default for a plain call: the device named, else this process's first of the platform
        # named (`jax.local_devices`), never another process's, which this process cannot address.
        default = jax.config.jax_default_device
        devices = [default] if isinstance(default, jax.Device) else jax.local_devices(backend=default)[:1]
    else:
        devices = [device for device in placed.devices.flat if device.process_index == jax.process_index()]
    # A device of another generation (a CPU's, an A100's under an assumed sm90) certifies nothing.
    if not devices or generation.device_target(devices[0]).generation != generation.gpu_target().generation:
        return None
    return devices[0]


def lowered_launch(op, arguments: "tokamax.BoundArguments", config: Hashable,
                   placement: lowering_workers.Certifying) -> jax.stages.Lowered:
    """Lower the launch alone at the caller's placement."""
    from jax.sharding import AbstractMesh, NamedSharding, PartitionSpec

    from dew.nn.kernels.options import owned_program
    from dew.nn.kernels.replay import typed_map
    from dew.nn.programs import meshless, within_map

    mesh, manual, concrete, checked = placement
    # A program of its own (`meshless`) on its call's mesh (`_certifying_placement`, JAX's concrete one where
    # the call's was), operands whole on each device: the launch as its call runs it on a device's own values
    # in its call's map, each of its type there (`typed_map`), as in `replay.replayed`.
    with meshless(mesh if concrete else None):
        run, shapes = op.lowering(arguments, config)
        # Whole on its call's concrete mesh; where its call's trace held none, on no axis of its device: the
        # kernels its workers lower keyed on that device as its call's, and no reshape a kernel's body
        # transposes stating a placement on it (JAX drops one on an empty mesh), which Mosaic GPU refuses.
        held = mesh if concrete else AbstractMesh((), (), abstract_device=mesh.abstract_mesh.abstract_device)
        whole = NamedSharding(held, PartitionSpec())
        mapped = typed_map(run, list(map(jax.typeof, shapes)), mesh, manual, checked) if manual else None
        program, specs = (mapped.program, mapped.arguments) if mapped else (run, [
            jax.ShapeDtypeStruct(shape.shape, shape.dtype, weak_type=shape.weak_type, sharding=whole)
            for shape in shapes])

        def certified(*operands):
            return program(*operands)

        # Its identity as its call reads it, in its call's map (`programs.within_map`): its hooks' sides typed
        # there (a fused epilogue's scalar a step's map made), as the call's own trace took them.
        with (contextlib.nullcontext() if mapped is None
              else within_map(mapped.mesh, manual, check_vma=mapped.checked)):
            identity = _identity(op, arguments, generation.gpu_target())
        certified.__name__ = certified.__qualname__ = _certification_name(type(op).__name__, identity, config)
        # Of no block (`unblocked`): its trace drains none of the block's captures while its caller holds
        # its lowering (`lowerings`), which one of them may read.
        with unblocked():
            traced = owned_program(certified).trace(*specs)
            # On no concrete mesh, lowered for the device its placement names.
            with contextlib.nullcontext() if concrete else jax.default_device(mesh.devices.flat[0]):
                return traced.lower()


def _assembled_launch(lowered: jax.stages.Lowered, device) -> tuple[dict, str | None, bool]:
    """Key and require the same live inventory across all branches. XLA can erase zero-trip loops."""
    from dew.nn.kernels import verdict_store
    from dew.nn.kernels.lowered import reached_calls

    calls = reached_calls(lowered)
    key = _lowered_verdict_key(calls)
    if key is not None and (verdict := verdict_store.stored_verdict(verdict_target(device), key)) is not None:
        return verdict, key, True
    triton = {call.name for call in calls if call.kind == "triton"}
    return _launch_binaries(lowered, triton), key, False


def _capture(aside: Aside, key: _Certificate, closed) -> None:
    """The launch certified aside under `key` (`certified`), its call as its block's trace made it
    (`closed`, its `ClosedJaxpr`: at the operands' own abstract values, a shard's inside a shard_map),
    replayed and compiled on the block's pool (`replay.replayed`) on the mesh it was traced on
    (`replay.replay_mesh`): no kernel body traced a second time, and its kernels lowered as its program
    lowers them, which the lowering cache then holds once. A launch whose operands are placed on meshes
    of two shapes certifies by its program's compile (`settled`)."""
    from dew.nn.kernels.replay import replay_mesh, replayed

    with _GUARD:
        each = aside.pending.get(key)
    if each is None or each.kernels is not None:
        return
    mesh = replay_mesh(closed, each.device)
    if mesh is None:
        with _GUARD:
            aside.pending.pop(key, None)
            _UNCERTIFIED[key] = "its trace placed its operands on meshes of two shapes"
        return
    name = _certification_name(type(each.op).__name__, key.identity, each.config)
    def replayed_here() -> tuple[dict, str | None, bool]:
        with lowering_workers.awaited(each.shipped):
            return _assembled_launch(replayed(closed, each.placement._replace(mesh=mesh), name),
                                     each.device)

    _submitted(aside, key, replayed_here)


_COMPILING_ALONE: list[Callable] = []
"""The compiles blocks named for certification's compile of a launch alone (`compiling_alone`), the last
taken."""


@contextlib.contextmanager
def compiling_alone(compile_alone: Callable) -> Iterator[None]:
    """Within the block, certification compiles each launch alone through `compile_alone(lowered, compiled)`,
    `compiled(lowered)` its own compile's thunks (`executable_thunks`), which `compile_alone` answers for with
    thunks of its own. Held for every thread the block's certifications run in."""
    with _GUARD:
        _COMPILING_ALONE.append(compile_alone)
    try:
        yield
    finally:
        with _GUARD:
            _COMPILING_ALONE.remove(compile_alone)


def _add_entry(entries: dict, binary: Binary) -> None:
    """Keep distinct executable entries even when XLA compiled the same symbol twice."""
    entries[f"{binary.kind}:{len(entries)}:{binary.entry}"] = ("", binary)


def _launch_binaries(lowered: jax.stages.Lowered, triton: set[str]) -> dict[str, tuple[str, "Binary"]]:
    """A launch `lowered_launch` lowered, compiled: its kernels' modules (`modules`) and binaries, by name
    and launch, none for a launch of none. A launch XLA refuses for a Pallas-Triton kernel asking more of a
    block than its GPU's (shared bytes, or a Blackwell's tensor memory columns past its 512: XLA names
    Triton's figure, no kernel, `compiling.resources_asked`): each of its kernels refused at that figure
    (`Binary.blocked`), so its derivation steps down as from a spill before its program's compile, which
    would refuse the whole program (row 19543: Qwen3.5-27B's dqkwg at 32-wide value blocks asked 960
    columns)."""
    if not triton:
        return {}
    entries = {}
    # Compiled to be read, never run (`kernels_read`): states its kernels' binaries; a prepare for untuned
    # devices (`for_devices`) certifies as any compile does, fusions untuned, and an attached GPU's
    # certification is the compile a deviceless build of its generation made (row 8372).
    def compiled(lowered: jax.stages.Lowered) -> list[tuple[str, bytes]]:
        return executable_thunks(compiling.xla_compiled(lowered, None))

    with _GUARD:
        alone = _COMPILING_ALONE[-1] if _COMPILING_ALONE else None
    try:
        with compiling.kernels_read():
            thunks = compiled(lowered) if alone is None else alone(lowered, compiled)
    except jax.errors.JaxRuntimeError as error:
        if not (asked := compiling.resources_asked(error.payloads)):
            raise
        for name in sorted(triton):
            _add_entry(entries, _blocked(name, asked, "triton"))
        return entries
    emitted = carried_entries(thunks, named=triton)
    for binary in decoded_entries(emitted, decoded=False, spills=True):
        if binary.kind == "triton" and binary.traced in triton:
            _add_entry(entries, binary)
    if missing := triton - {binary.traced for _, binary in entries.values()}:
        raise Uninspected(f"no executable binary for {sorted(missing)}")
    return entries


def _certifying_placement(device) -> lowering_workers.Certifying:
    """Where certification lowers a launch taken on `device` (`lowered_launch`, `Certifying`): its program's
    mesh (`jax.set_mesh`'s) where that holds `device` and the call holds every axis of more than one device
    manual (`sharding.per_shard`), so the launch lowers to the jaxpr and mesh its call does and the program
    reads its kernels' lowerings back (`kept_lowerings`); a map staged on no concrete mesh holding every such
    axis manual, its abstract mesh on `device`'s GPU (`lowering_workers.Placement.mapped`), as no concrete
    mesh; else a mesh of its own on `device`, held as no concrete one, as its call's trace held none: the
    kernels its workers lower named as its call's, each read back where it would be lowered again (a served
    step's every grouped product, on its own thread). Its map's check of variance as its call's trace
    recorded it."""
    from jax._src import config as jax_config, mesh as mesh_lib

    placed = mesh_lib.get_concrete_mesh()
    held = jax.sharding.get_abstract_mesh()
    manual = frozenset(held.manual_axes)
    checked = bool(manual) and jax_config._check_vma.value
    if (not placed.empty and device in placed.devices.flat
            and all(size == 1 or name in manual for name, size in placed.shape.items())):
        return lowering_workers.Certifying(placed, manual, concrete=True, checked=checked)
    if (placed.empty and manual and not held.empty
            and all(size == 1 or name in manual for name, size in held.shape.items())):
        mapped = lowering_workers.Placement.mapped(device, held, checked).mesh()
        return lowering_workers.Certifying(mapped, manual, concrete=False, checked=checked)
    return lowering_workers.Certifying(jax.sharding.Mesh([device], ("launch",)), frozenset(), concrete=False,
                                       checked=False)


type _Key = tuple[str, Hashable]
type _Decision = tuple[_Key, Refused]


@dataclasses.dataclass(frozen=True)
class _Site:
    """A tile in the emitted program, independent of process-local tracing contexts."""
    shared: str | None
    config: Hashable
    calls: tuple

    def wire(self) -> str:
        from dew.nn.kernels.tuning import encoded

        return json.dumps([self.shared, encoded(self.config), self.calls], sort_keys=True)


class _Sites:
    """One lowering's correspondence between physical tiles and each local name for them.

    A peer may trace two sites as one launch while an opaque context gives them separate local
    identities here. A fresh trace on this same process can change that partition again.
    """

    def __init__(self, program: jax.stages.Lowered):
        self.program = program
        calls: dict[tuple, list] = {}
        aliases: dict[tuple, dict] = {}
        for index, call, launch in _program_calls(program):
            group = launch.shared, launch.config
            calls.setdefault(group, []).append((index, launch.op, call.name, call.signature))
            aliases.setdefault(group, {})[launch.identity, launch.config] = None
        self.aliases = {_Site(shared, config, tuple(locations)): tuple(aliases[shared, config])
                        for (shared, config), locations in calls.items()}
        self.local = {key: site for site, keys in self.aliases.items() for key in keys}

    def agreed(self, refusals: list[_Decision], pool_gather: Callable[[_records.JSON], list] | None,
               past: set[tuple[_Site, str]]) -> dict[_Decision, _Site]:
        """Every new vote, resolved to this trace's names in pool order. Compare progress only
        after agreeing on the physical sites, so one process's kept aliases never split the pool."""
        if pool_gather is None or jax.process_count() <= 1:
            votes = [(self.local[key], refused) for key, refused in refusals]
        else:
            votes = self._pooled(refusals, pool_gather)
        decisions = {(key, refused): site for site, refused in votes if (site, refused[0]) not in past
                     for key in self.aliases[site]}
        past.update((site, kernel) for (_, (kernel, _)), site in decisions.items())
        return decisions

    def _pooled(self, refusals: list[_Decision], gather: Callable[[_records.JSON], list]
                ) -> list[tuple[_Site, Refused]]:
        encoded = {site: site.wire() for site in self.aliases}
        decoded = {wire: site for site, wire in encoded.items()}
        local = {key: encoded[site] for key, site in self.local.items()}
        wire: list[_records.JSON] = [[local.get(key), kernel, None if roles is None else [*roles]]
                                     for key, (kernel, roles) in refusals]
        votes = []
        unresolved = []
        for rank_items in gather(wire):
            for name, kernel, roles in rank_items:
                if name not in decoded:
                    unresolved.append(name)
                else:
                    votes.append((decoded[name], (kernel, None if roles is None else tuple(roles))))
        if any(gather(bool(unresolved))):
            raise RuntimeError(f"a pooled spill vote names launches some process's program makes at no such "
                               f"config ({unresolved[:3]} here): the pool compiled apart, and none retunes")
        return votes


def kept(lowered: jax.stages.Lowered, options: jax.stages.CompilerOptions | None = None, *,
         relower: Callable[[], jax.stages.Lowered], first: compiling.Attempt | None = None,
         read: Callable[[jax.stages.Compiled], list["Binary"]] | None = None,
         kept_from: list[jax.stages.Lowered] | None = None,
         pool_gather: Callable[[_records.JSON], list] | None = None) -> jax.stages.Compiled:
    """`lowered` compiled and kept (`settled`), its first compile `first` or one in this thread."""
    return settled(lowered, options, relower,
                   compiling.attempted(lowered, options) if first is None else first, read=read,
                   kept_from=kept_from, pool_gather=pool_gather)


def settled(lowered: jax.stages.Lowered, options: jax.stages.CompilerOptions | None,
            relower: Callable[[], jax.stages.Lowered], first: compiling.Attempt, *,
            read: Callable[[jax.stages.Compiled], list["Binary"]] | None = None,
            kept_from: list[jax.stages.Lowered] | None = None,
            pool_gather: Callable[[_records.JSON], list] | None = None) -> jax.stages.Compiled:
    """The program kept of `lowered`'s first compile (`first`), read through its kernels' binaries (`read`,
    `binaries` where None): where a template launch's kernel spills, its config is refused (`refused`), the
    miss recorded (`misses`, logged), and the program `relower`ed and compiled, again while a launch spills
    at an unrefused config. `relower` traces afresh, so each refused launch derives the next config by its
    own rule through each composition of its device (`bundles.groups`); one whose every legal config spilled
    derives none, its call taking the next route (it leaves the template only so). Each relowering's refused
    launches compile alone until none spills (`_stepped_alone`), then the whole program once. Refusals commit
    only as a replacement compiles; the last compile's spills are recorded, neither refused nor stepped, so
    every process derives the program kept here. A relowering finding no config left (`Exhausted`: a launch
    a call pins) raises, misses recorded as not stepped: a derived kernel never spills and a pin is legal, so
    no program found spilling is kept. A relowering relaunching every refused config keeps the program just
    compiled, its spills misses not stepped, each untaken refusal named. A program from the
    persistent compilation cache carries its kernels' binaries likewise; one XLA refuses raises its refusal.
    `kept_from` given, the kept executable's lowering (`lowered` or the relowering) is appended to it."""
    if first.error is not None:
        raise first.error
    executable = first.executable
    assert executable is not None
    found, compiled_from = _misses_of(_refused_binaries(lowered, executable, read)), lowered
    # The refusals this compile relowered past: a spill at a config another caller refused after this
    # program's trace took it is relowered past as any, never read as held (row 8603).
    past: set[tuple[_Site, str]] = set()
    sites = None
    while True:
        # Each step refuses a config no step of this compile did, of the finitely many its launches derive,
        # none its derivation offers again (`keep_refusal`): its spill is the kept program's miss.
        kept_set = _kept()
        local = [(refusal, (report.kernel, report.spilled_in)) for refusal, report, _ in found
                 if refusal is not None and refusal not in kept_set]
        if not local and pool_gather is None:
            break
        sites = sites or _Sites(compiled_from)
        refusals = sites.agreed(local, pool_gather, past)
        if not refusals:
            break
        try:
            with _proposing(list(refusals)) as proposal:
                retraced, alone, isolated = _stepped_alone(
                    relower, options, {site.shared for site in refusals.values()}, past,
                    pool_gather=pool_gather)
                program = retraced.program
                # Fresh local names on an unchanged program are not a replacement.
                proposed = {(site, kernel) for (_, (kernel, _)), site in refusals.items()}
                untaken = {(site, kernel) for site, kernel in proposed if site in retraced.aliases}
                replacement, spilling = None, []
                take = untaken != proposed
                if pool_gather is not None and jax.process_count() > 1:
                    take = any(pool_gather(take))
                if take:
                    replacement = compiling.xla_compiled(program, options)
                    spilling = _refused_binaries(program, replacement, read)
        except Exhausted as failed:
            _recorded(found, stepped=False)
            kernels = ", ".join(sorted({report.kernel for _, report, _ in found}))
            raise Exhausted(f"kernels {kernels} are refused (a spill, or warpgroup MMAs serialized) and "
                            f"their launches have no config left: {failed}") from failed
        # Kept, as one offered again is, a refusal its derivation did not take: named once (row 16057).
        for site, kernel in untaken:
            _log.warning("kernel %s's refusal at %s did not take: the program relowered under it launches it "
                         "again, its launch's derivation not reading it", kernel, site.config)
            for alias in {*sites.aliases[site], *retraced.aliases[site]}:
                _kept_launch(*alias)
        if replacement is None:
            break
        derivations.commit(proposal)
        for refusal, kernel in (*refusals, *isolated):
            _record(refusal, frozenset({kernel}))
        _held(found)
        _held(alone)
        _recorded([*found, *alone], stepped=True)
        sites = retraced
        executable, found, compiled_from = replacement, _misses_of(spilling), program
    # The kept program's own spills are misses alone: refused, they would have every process seeded with
    # them derive another program, not the one this compile keeps and runs.
    _recorded(found, stepped=False)
    if kept_from is not None:
        kept_from.append(compiled_from)
    from dew.nn.kernels.options import compiled_contexts

    compiled_contexts(lowered, executable)
    return executable


def _stepped_alone(
    relower: Callable[[], jax.stages.Lowered],
    options: jax.stages.CompilerOptions | None,
    stepped: set[str | None],
    past: set[tuple[_Site, str]],
    *,
    pool_gather: Callable[[_records.JSON], list] | None = None,
) -> tuple[_Sites, list, list[_Decision]]:
    """The program `relower`ed past the refusals in scope (`_proposing`'s), the launches `stepped` names (by
    identity) relowered again past each config whose kernel spills compiled alone (`lowered.compiled_alone`)
    until none spills alone, the local binary evidence and the agreed refusals to commit. A kernel
    stepped alone costs its own compile, not the whole program's; a stepped launch whose call cannot compile
    alone steps at the whole program's compile; the whole compile after these is the net (`settled`)."""
    from dew.nn.kernels.lowered import compiled_alone

    missed: list = []
    decisions = []
    while True:
        sites = _Sites(relower())

        def wanted(call) -> bool:
            launch = called(call)
            return launch is not None and launch.shared in stepped

        alone = compiled_alone(sites.program, options, wanted)
        stop = alone is None or any(each.error is not None for each in alone.values())
        found: list = []
        if not stop:
            assert alone is not None
            held = _registry().refused
            refused = [binary for each in alone.values() for binary in each.binaries if binary.refused]
            found = [(refusal, report, launch) for refusal, report, launch in _misses_of(refused)
                     if refusal is not None and report.kernel not in names(held.get(refusal, ()))]
        if pool_gather is not None and jax.process_count() > 1:
            stop = any(pool_gather(stop))
        if stop:
            return sites, missed, decisions
        local = [(refusal, (report.kernel, report.spilled_in)) for refusal, report, _ in found]
        agreed = sites.agreed(local, pool_gather, past)
        if not agreed:
            return sites, missed, decisions
        for refusal, kernel in agreed:
            _record(refusal, frozenset({kernel}))
        decisions.extend(agreed)
        missed.extend(found)


def _held(found: list) -> None:
    """Keep the executable's refusal under the same identity used by standalone certification."""
    from dew.nn.kernels import verdict_store

    device = _certifying_device()
    if device is None:
        return
    verdicts: dict[tuple, dict[str, tuple[str, Binary]]] = {}
    for refusal, binary, launch in found:
        if refusal is None or launch is None:
            continue
        identity, config = refusal
        entries = verdicts.setdefault((identity, config, launch.context, launch.provenance), {})
        _add_entry(entries, binary)
    target = verdict_target(device)
    for (identity, config, context, provenance), kernels in verdicts.items():
        if (key := _verdict_key(identity, config, context, provenance, target)) is not None:
            verdict_store.store_verdict(target, key, kernels)


def _misses_of(refused: list["Binary"]
               ) -> list[tuple[tuple[str, Hashable] | None, "Binary", Launch | None]]:
    """Each refused kernel's refusal (its launch's identity and config, None for a kernel no launch of this
    process traced), its report and its launch."""
    found = []
    for report in refused:
        launch = called(report)
        found.append((None if launch is None else (launch.identity, launch.config), report, launch))
    return found


def _recorded(found: list, *, stepped: bool) -> None:
    """Each of `found`'s misses recorded and logged, stepped down where `stepped` and its kernel a
    launch's."""
    for _, report, launch in found:
        miss = Miss(report.kernel, None if launch is None else launch.op,
                    None if launch is None else launch.config, report.registers, report.spills,
                    stepped and launch is not None, blocked=report.blocked,
                    serialized=tuple(note.code for note in report.notes if note.code in SERIALIZED))
        if _new_miss(miss):
            _log.warning("kernel %s %s (roles %s, allocated %s, drop %s, raise %s) "
                         "(%s at %s); %s", report.traced, miss.reason, report.spilled_in, miss.registers,
                         report.decreased, report.raised, miss.op, miss.config,
                         "its launch steps down" if miss.stepped else "no step-down")


def _refused_binaries(lowered: jax.stages.Lowered, executable: jax.stages.Compiled,
                      read: Callable[[jax.stages.Compiled], list["Binary"]] | None = None) -> list["Binary"]:
    """The kernels of `executable`, `lowered` compiled, its assembler refuses (`Binary.refused`), read by
    `read` (`binaries` where None), where it runs a template's (`reads_binaries`)."""
    named = compiling.triton_names(lowered)
    if not named:
        return []
    try:
        read_binaries = binaries(executable, spills=True, named=named) if read is None else read(executable)
    except Exception as error:
        raise Uninspected(f"the compiled program's kernel binaries could not be read: {error}") from error
    refused = [found for found in read_binaries if found.refused]
    if not refused or not callers(lowered):
        return refused
    # XLA may deduplicate identical calls from several local client contexts.
    # All such sites must step past the same spilling tile.
    owners: dict[str, set[str]] = {}
    for _, call, _ in _program_calls(lowered):
        if call.kind == "triton" and call.launched is not None:
            owners.setdefault(call.name, set()).add(call.launched)
    return [dataclasses.replace(binary, caller=owner) for binary in refused
            for owner in owners.get(binary.traced, (binary.caller,))]
