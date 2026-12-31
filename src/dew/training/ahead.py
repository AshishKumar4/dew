"""A training step compiled ahead of time for GPUs this process does not have.

MaxText's `train_compile` compiles a run's step for a topology it is not running on, from that
topology's compile-only devices, saves the executable and prints what it will cost; this is Dew's
form of it. `compile_only_gpus` gives a CUDA generation's devices with none attached, which XLA's
CUDA backend compiles for on any host that has the CUDA plugin (the `kernel-compile` extra on a host
with no GPU): a `Trainer` whose mesh is built over them (`MeshSpec.build(devices)`) compiles its step
as on those GPUs, the same planning, kernels and collectives, and `compile_ahead` returns it with
XLA's own reading of its cost and of each device's memory, and serialized as JAX serializes an
executable (`jax.experimental.serialize_executable`), for a host of that topology to load and run
(`AheadOfTime.loaded`) or read before booking it.

    devices = compile_only_gpus("h100", 8, 80 * 2**30)
    trainer = Trainer(objective, adamw(3e-4), mesh=MeshSpec(fsdp=8).build(devices))
    ahead = compile_ahead(trainer, batch)
    ahead.peak_bytes, ahead.flops.hardware
    ahead.save("step.dew-aot")

A configured run does both ends: `dew lower run.json target:ahead --target.generation sm90 --target.devices 8
--target.path step.dew-aot` compiles its first step for eight H100s and exits (`AheadTarget`,
`RunConfig.lower`), and `--trainer.ahead step.dew-aot` on a host of that topology runs it in place of
compiling its first step, where it is the very program the run compiles first (`AheadOfTime.taken`).

A run's plan is the fewest microbatches that fit at the first rung its search admits (the remat rungs at
its own head first, a tight cold start's second compile: docs/design/training.md), which memory decides; which
plan steps fastest, a rung that recomputes more at fewer microbatches or the plan's own, the GPUs alone
tell. `--target.frontier`, with each GPU's memory stated, lists past the plan each rung
above it that fits at fewer microbatches than every plan before it, at the fewest that fit there, and,
where the ladder's top ('full') is reached, its sibling that offloads the residuals 'minimal' saves
('minimal_offloaded') at the same split (`compile_ahead`'s `frontier`, `FitSearch.above`), and below the
plan each lighter rung the run's remat-first search passed over that fits, at the coarsest split it fits at
(the plan's `lighter`, `FitSearch.below`: a head's tile, XLA's defaults or no copies at less recomputation);
tools/benchmark_step.py times each on the GPUs, a case at its remat and head tile, a plan of s
microbatches as its microbatch's rows accumulated s times (`accumulation`), the time it reports a
microbatch's, s of them an update; and the run names the fastest by its model's remat, `--trainer.split`
and `LMObjective.head_tile`. No run times plans itself."""

from __future__ import annotations

import concurrent.futures
import contextlib
import contextvars
import copyreg
import dataclasses
import functools
import hashlib
import importlib.metadata
import io
import itertools
import json
import logging
import os
import pickle
import platform
import threading
import time
from collections.abc import Callable, Hashable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import Future
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple, Protocol

import jax
import jax.experimental.topologies as topologies
import numpy as np
import rime as _rime
from jax._src import cache_key
from jax.experimental import serialize_executable
from jax.extend.backend import backends
from jaxlib import xla_client

from dew import _xla_flags, communicators
from dew._builds import tpu_compiler_identity
from dew._cache import cuda_libraries, outside_pricing, plugin_builds, rime_build, topology_digest
from dew._devices import DEW_SHARE, RIME_PLATFORMS, STATED_GPUS, StatedGpu, device_memory, is_gpu, xla_flag
from dew._pool import XLA_GPU_PLATFORMS
from dew._records import JSON, boolean, record, scoped
from dew._stated import HeldTraceback, Unestablished, traceback_frames
from dew.batch import Batch, Variables
from dew.nn.kernels import compiling, options, refusals
from dew.nn.kernels.begun import attempting
from dew.nn.kernels.generation import (
    assumed,
    built_target,
    compile_only_gpus,
    compile_only_tpus,
    device_target,
    gpu_target,
    positive_memory,
)
from dew.nn.kernels.options import (
    OuterProgram,
    collecting,
    compiled_output_shapes,
    compiled_together,
    on_compiled_together,
    owned_program,
    program_digest,
    program_name,
    shapes_of,
    stated_digest,
    taking,
)
from dew.nn.kernels.selection import Unlowerable
from dew.nn.kernels.targets import GpuTarget, capability, tpu
from dew.nn.sharding import Link, measured_links
from dew.runtime_calls import Libraries, handing, libraries, probes_compiled
from dew.telemetry.compiles import DUMP_FLAGS, Ledger, measured
from dew.telemetry.hlo import modules_held
from dew.telemetry.instrumentation import CompiledMemory, StepFlops, compiled_memory
from dew.training.memory import unlimited
from dew.training.profiling import pgle_runs
from dew.training.targets import AheadTarget

if TYPE_CHECKING:
    from jaxlib._jax import Traceback

    from dew.checkpoints import Resume
    from dew.data.dataset import DataPartition, Loader
    from dew.data.handed import Handed
    from dew.data.pipeline import Dataset
    from dew.state import TrainState
    from dew.training._fit import FitArguments, FitPlan, Resumed, Start
    from dew.training.candidate import ProgramRole
    from dew.training.compiler import HostStartup
    from dew.training.planning import Companion, Planned
    from dew.training.trainer import Trainer

_log = logging.getLogger(__name__)

UNTUNED = ("this step was compiled ahead into a file for %s GPUs without their tuned choices, XLA's "
           "untuned program, whose products ran up to 48 times slower on a GH200 (UB-4792-AHEAD-TIME): a run "
           "handed it compiles its step on its GPUs as a run without a file does, and keeps their tuned "
           "choices beside its compilation cache. To train from a file, compile it ahead over the GPU host's "
           "own topology (--target.topology $DEW_NODE_TOPOLOGY) with that host's compilation "
           "cache, once a run there has tuned the step")
"""What a step file compiled without its GPU kind's tuned choices (`AheadOfTime.tuned`) is said as, where it
is saved and where a run is handed it (`dew.training.trainer.Trainer`)."""

AT_RUN = ("this step was compiled ahead into a file for %s GPUs without them, leaving a convolution's "
          "algorithm to run time (dew.nn.kernels.compiling.DEVICELESS_CONVOLUTION_PICKS): a run "
          "handed it compiles its step on its GPUs as a run without a file does")
"""What a step file leaving a choice to run time (`AheadOfTime.at_run`) is said as, where a run takes it."""


@contextlib.contextmanager
def stand_in_gpus(devices: Sequence, memory: int, share: float = DEW_SHARE) -> Iterator[tuple]:
    """`devices`, a host's own CPU devices (`jax.devices("cpu")`), each stated to hold a GPU's `memory`, its
    total bytes as the GPU states them, at `share`, the pool's share in the run they stand in for (Dew's
    own, `DEW_SHARE`, where none is given, as `compile_only_gpus` and `host_gpus` take it, never this
    process's), while the block runs: every
    layout check and admission on them reads the allocator's limit derived from them
    (`dew._devices.allocator_limit`, `StatedGpu`), as `compile_only_gpus`' do, where JAX's CUDA plugin,
    which those need, does not install. `Trainer.validate` checks a run's layout on them against the GPUs'
    limits; a program compiles for the CPU."""
    positive_memory(memory)
    devices = tuple(devices)
    STATED_GPUS.update(dict.fromkeys(devices, StatedGpu(memory, share)))
    try:
        yield devices
    finally:
        for device in devices:
            del STATED_GPUS[device]


_HOSTS_GPUS: set = set()
"""The compile-only GPUs of hosts' own topologies (`host_gpus`): a step compiled over them is that host's
GPUs' program (`compile_ahead`'s `portable` where its mesh holds others)."""


def host_gpus(generation: str, topology: str | Path, count: int, share: float = DEW_SHARE,
              platform: str = "cuda") -> tuple:
    """`count` compile-only devices of the CUDA `generation`'s GPUs a host serialized its own topology of
    (`jax.experimental.topologies.get_attached_topology(platform).serialize()`, written to `topology`), none
    attached: `platform`'s plugin, XLA's or Rime's, compiles over them as over that host's GPUs, the SKU's
    memory, clocks and multiprocessors its own, so a program compiled here keys the persistent cache as that
    host's compile of it does, and the host's run reads it. A canonical target (`compile_only_gpus`) keys
    another entry: the least memory of the generation's parts (an A100's 40 GB, `GpuTarget.memory`) against
    an 80 GB host's. Each is admitted at `share`, the pool's share in the host's run (`StatedGpu`)."""
    # The plugin a serialized topology deserializes through, initialized with no client and no GPU.
    compile_only_gpus(generation, 1, platform=platform)
    serialized = Path(topology).read_bytes()
    devices = topologies.TopologyDescription.deserialize(serialized).devices
    if (wrote := devices[0].platform if devices[0].platform in RIME_PLATFORMS else "cuda") != platform:
        raise ValueError(f"the topology at {topology} is {wrote}'s, and its step is asked of {platform}")
    _HOSTS_GPUS.update(devices)
    memory = devices[0].memory_bytes if platform in RIME_PLATFORMS else topology_memory(serialized)
    if memory is not None:
        STATED_GPUS.update(dict.fromkeys(devices, StatedGpu(memory, share)))
    if len(devices) < count:
        raise ValueError(f"the topology at {topology} holds {len(devices)} GPUs, not {count}")
    held = gpu_target(host_kind(devices[:count])).generation
    if held != gpu_target(generation).generation:
        raise ValueError(f"the topology at {topology} holds {devices[0].device_kind} GPUs ({held}), not "
                         f"{generation}")
    return tuple(devices[:count])


def topology_memory(serialized: bytes) -> int | None:
    """The memory each GPU of a serialized GPU topology states, its total bytes, as XLA reads them for its
    target (`device_memory_size`): `PjRtTopologyDescriptionProto.platform_specific_topology` (9,
    xla/pjrt/proto/topology_description.proto), an `Any` whose value (2) is a `GpuTopologyProto`, its
    `gpu_target_config` (8, xla/service/gpu_topology.proto), a `GpuTargetConfigProto`, its `gpu_device_info`
    (1), a `GpuDeviceInfoProto`, its `device_memory_size` (14, xla/stream_executor/device_description.proto),
    read through Dew's one reader of XLA's protos (`proto_fields`); jaxlib's topology hands no accessor of
    it. None where the topology states none."""
    from dew.nn.kernels import assembled

    message = serialized
    for field in (9, 2, 8, 1):
        found = assembled.proto_fields(message).get(field, [])
        if len(found) != 1 or not isinstance(found[0], bytes):
            return None
        message = found[0]
    stated = assembled.proto_fields(message).get(14, [])
    return stated[0] if len(stated) == 1 and isinstance(stated[0], int) and stated[0] > 0 else None


def _held_traceback(traceback: Traceback) -> tuple[type[HeldTraceback], tuple[tuple[str, ...]]]:
    """A traceback of JAX's reduced to its frames (`HeldTraceback`, `dew._stated.traceback_frames`), as a
    program file holds it."""
    return HeldTraceback, (tuple(traceback_frames(traceback)),)


def filed(value: Executable | AheadPrograms | AheadOfTime) -> bytes:
    """`value` as a program file holds it: pickled, a traceback of JAX's as its frames (`HeldTraceback`)."""
    held = io.BytesIO()
    pickler = pickle.Pickler(held, protocol=pickle.HIGHEST_PROTOCOL)
    pickler.dispatch_table = {**copyreg.dispatch_table, xla_client.Traceback: _held_traceback}
    pickler.dump(value)
    return held.getvalue()


@dataclasses.dataclass(frozen=True)
class Executable:
    """A program compiled ahead, serialized, and the trees of its inputs and outputs, as
    `serialize_executable.serialize` gives them, and its memory as XLA analysed it where it was compiled
    (`compiled_memory`), so a run's need is read before any device loads it (the GPU tier's workers sized
    by their parts' programs); None where its backend states none, and for one filed before it was
    recorded."""

    executable: bytes
    trees: tuple
    memory: CompiledMemory | None = None
    device_ids: tuple[int, ...] | None = None
    """The physical device IDs JAX serialized, in program order. A metric can use a subset."""

    @functools.cached_property
    def digest(self) -> str:
        """Identity of the finished code, including XLA's selected algorithms."""
        digest = _rime.blake3_domain_bytes("dew.ahead.executable.v1", self.executable)
        return options.placed(digest, self.device_ids)

    @staticmethod
    def of(compiled: jax.stages.Compiled, *, target: Sequence | None = None) -> Executable:
        """`compiled` serialized with its trees and its memory, as a file holds them (`filed`); refused
        (ValueError) where a tree holds what no file holds, so a file that would hold it is never written
        short."""
        executable, in_tree, out_tree = serialize_executable.serialize(compiled)
        device_ids = None
        if target is not None:
            from dew.distributed.regions import in_order

            shardings = jax.tree.leaves((compiled.input_shardings, compiled.output_shardings))
            assigned = (in_order(shardings[0]) if shardings and shardings[0].num_devices < len(target)
                        else target)
            device_ids = tuple(device.id for device in assigned)
        held = Executable(executable, (in_tree, out_tree), compiled_memory(compiled), device_ids)
        try:
            filed(held)
        except (TypeError, pickle.PicklingError) as refusal:
            raise ValueError(f"its trees hold what no file holds: {refusal}") from refusal
        return held

    def loaded(self, devices: Sequence) -> jax.stages.Compiled:
        """The executable, loaded onto `devices` (the ones it was compiled for, which its loader checks:
        `BuildTarget.held`) and admitted as a compiled one is (`dew.communicators.admit`), the installed
        Dew kernel wheels' FFI targets registered first (`_wheel_targets_registered`). Devices with no memory
        for it refuse it as they do one compiled (`compiling.OutOfDeviceMemory`)."""
        if self.device_ids is not None:
            devices = _program_devices(devices, self.device_ids)
        with measured("deserialized"):
            _wheel_targets_registered()
            in_tree, out_tree = self.trees
            with compiling.refusals_told(devices):
                loaded = serialize_executable.deserialize_and_load(
                    self.executable, in_tree, out_tree, backend=devices[0].client, execution_devices=devices)
        communicators.admit(loaded)
        return loaded


def _program_devices(devices: Sequence, ids: Sequence[int]) -> list:
    """Match the device identities JAX serialized with the program, in program order."""
    held = {device.id: device for device in devices}
    if missing := [number for number in ids if number not in held]:
        raise ValueError(f"a program runs on devices {list(ids)}, and this process holds none of {missing}")
    return [held[number] for number in ids]


@functools.cache
def _wheel_targets_registered() -> None:
    """Registers every installed Dew kernel wheel's FFI targets with jax, through the callable each names in
    the `dew.kernel_wheels` entry-point group (dew-flash-attn's attention). A
    process that loads a program compiled ahead traces no call that would register them."""
    for wheel in importlib.metadata.entry_points(group="dew.kernel_wheels"):
        wheel.load()()


def _fingerprint(lowered: jax.stages.Lowered, options: jax.stages.CompilerOptions | None) -> str:
    """A program compiled ahead's fingerprint (`program_digest`): its program under the XLA options it
    compiles under, a compile's limit aside (`unlimited`), the limit admission's alone, so a run whose own
    compile would send XLA another option takes another program (row 13553: one compiled under none of a
    scoped option the run sends was loaded for it). Refused (`Unestablished`) for a program no file holds,
    which no step compiled ahead can be; a run's lowering of one is no step compiled ahead (`_lowered_as`)."""
    return program_digest(lowered, unlimited(options))


def _lowered_as(lowered: jax.stages.Lowered, options: jax.stages.CompilerOptions | None) -> str | None:
    """A run's step's fingerprint as `_fingerprint` takes it, None where no file can hold its program
    (`stated_digest`)."""
    with measured("verified"):
        return stated_digest(lowered, unlimited(options))


class NotTheStepCompiledAhead(ValueError):
    """A run handed a step compiled ahead (`AheadOfTime`) lowers its step, or its sampled step, to another
    program than the one compiled: another config, data shape, rung or Dew, which the executable would not
    run as the run's step (`AheadOfTime.taken`)."""


@dataclasses.dataclass(frozen=True)
class AheadProgram:
    """A program compiled ahead beside a step (`AheadOfTime.sampled`): its executable (`Executable`) and the
    program it was compiled from under its options (`_fingerprint`), which a run that takes it lowers too
    (`taken`)."""

    program: str
    executable: Executable

    @staticmethod
    def of(program: str, compiled: jax.stages.Compiled) -> AheadProgram:
        """`compiled`, the executable `program` (`_fingerprint`) compiled to, as a program compiled ahead."""
        return AheadProgram(program, Executable.of(compiled))

    def taken(self, lowered: jax.stages.Lowered, devices: Sequence,
              options: jax.stages.CompilerOptions | None) -> jax.stages.Compiled:
        """The executable, loaded onto `devices`, for a run whose program lowered as `lowered` and compiles
        under `options`: refused where that is another program than this one or compiles under other options
        (`_fingerprint`), and admitted as a compiled one is (`dew.communicators.admit`)."""
        if _lowered_as(lowered, options) != self.program:
            raise NotTheStepCompiledAhead(
                "the sampled step compiled ahead is another program than the one this run compiles, or "
                "compiled under other XLA options: compile it ahead from this run's config and options, with "
                "its inspection")
        return self.executable.loaded(devices)


_BINDING_VERSION = 1
"""Canonical program-binding format version (`rime-canon::ProgramBindingKey` + `PlacedProgramKey`)
persisted on `AheadOfTime` step/companion/starts archives and keyed `AheadPrograms` archives so
pre-cutover `dew.program.digest.v3` files fail loudly at load instead of silently missing lookups
(rows 19163, 19240)."""


@dataclasses.dataclass(frozen=True)
class AheadOfTime:
    """A training step compiled for `devices` devices of `generation` (`compile_ahead`), compile-only
    GPUs of a CUDA generation or a TPU topology's of its chip ('v5e'): the executable, serialized, the
    program it was compiled from (`program`, `program_digest`), and what it costs. `flops` are its
    matmuls' and convolutions' on one device, read off its optimized program as a run's are
    (`dew.telemetry.instrumentation.step_flops`, which counts the cuBLAS and cuDNN calls XLA's own cost
    analysis cannot see into), None where it runs a loop of unstated length; the byte counts are XLA's
    memory analysis of one device: the arguments it reads (the state and the batch's share), the outputs it
    writes, those that alias an argument (the donated state), its temporaries and its code."""

    generation: str
    devices: int
    mesh: dict[str, int]
    program: str
    """The digest the live lowering must match."""
    executable: Executable
    flops: StepFlops | None
    argument_bytes: int
    output_bytes: int
    alias_bytes: int
    temp_bytes: int
    code_bytes: int
    links: dict[str, Link]
    """The links used by projections while building the step. A live run traces with these links."""
    live_bytes: int | None = None
    """XLA's maximum live storage, separate from the allocation reserved for all temporaries."""
    target: GpuTarget | None = None
    """The launch target retained for live verification. The device must run the target's launches."""
    plan: JSON = None
    """All probes and the selected plan."""
    planned_seconds: float | None = None
    """The seconds that search took, its derivations and every compile: the time a run spends planning
    before its first step on those GPUs."""
    planned_parts: Mapping[str, float] = dataclasses.field(default_factory=dict)
    """Seconds by phase across all worker threads, with the state initializer recorded separately."""
    capacity: int | None = None
    """Capacity used in the allocator check, or None for a TPU."""
    sampled: AheadProgram | None = None
    """The inspection variant, sharing the step's XLA options."""
    prepare: AheadProgram | None = None
    """The split `DeviceStep` + admission companion, sharing the step's XLA options (row 18939)."""
    commit: AheadProgram | None = None
    """The window's commit, of a step that runs it apart (`_candidates.commits_apart`): one a run compiled for
    itself and kept (`dew.training.kept_steps`). None where the step's own program commits, as one compiled
    ahead does."""
    built: BuildTarget | None = None
    """Compatibility facts checked before loading."""
    refusals: tuple = ()
    """Launch choices ruled out during compilation and excluded from verification."""
    at_run: bool = False
    """Whether an executable leaves a choice to runtime that a native compile would fix."""
    starts: dict[str, Executable] = dataclasses.field(default_factory=dict)
    """Supporting programs keyed by their lowered computation, signature and compiler options."""
    probes: dict[str, Executable] | None = None
    """The runtime's probes of a GPU of its target, by their fingerprints (`probes_built`): what its run takes
    in place of compiling each as it readies (`dew._process.ready_process`) and admits its programs; None
    for a file saved before they were built with it, or a target the runtime probes none of."""
    calls: tuple[str, ...] | None = None
    """The runtime's library calls its programs make (`probes_built`), the handles its run readies alone
    (`runtime_calls.hand_probes`); None for a file saved before it said them, whose run readies every one."""
    pretrace_key: dict[str, JSON] | None = None
    """Validated pre-trace cache key (`rungs.step_digest` + topology + autotune digest + links + gathered
    threshold + plan rung) allowing a matching live run to load `executable` directly without re-tracing
    JAX, Rime, or Mosaic (row 18761); None on artifacts saved before pre-trace caching."""
    copies: tuple[tuple[tuple[str, ...], str], ...] = ()
    """Narrowed compute-copy `(path, dtype_name)` table captured alongside `pretrace_key` so pre-trace loads
    reconstruct `Candidate.copies` without tracing the loss."""
    binding_version: int = _BINDING_VERSION
    """Program-binding digest format version (`_BINDING_VERSION`) for `program`, companions, and `starts`
    (row 19240)."""

    def artifact_key(self, *, has_sampled: bool = True, has_prepare: bool = False) -> str:
        """Canonical `rime-canon::AheadArtifactKey` binding this compiled artifact to its target,
        ordered mesh shape, build-target compatibility digest, lowered step program, companion and
        startup bundle digests, topology, and ordered XLA flags."""
        from dew import _stated

        build_digest = (
            self.built.compatibility_digest()
            if self.built is not None
            else _stated.config_key(
                "dew.ahead.target_fallback.v1",
                {
                    "generation": self.generation,
                    "devices": self.devices,
                    "target": None if self.target is None else self.target._rime_handle.semantic_key(),
                },
                "AheadOfTime.target",
            )
        )
        def identity(program: AheadProgram | None):
            return None if program is None else (program.program, program.executable.digest)

        # The ranks must agree on the picks in the code they will run. Two compilations of the
        # same lowering can take different picks, even from the same mutable cache directory.
        bundle_digest = _stated.config_key(
            "dew.ahead.bundle.v2",
            {
                "step": self.executable.digest,
                "sampled": identity(self.sampled) if has_sampled else None,
                "prepare": identity(self.prepare) if has_prepare else None,
                "commit": identity(self.commit),
                "starts": sorted((key, exe.digest) for key, exe in self.starts.items()),
                "copies": self.copies,
                "refusals": sorted(map(str, self.refusals)),
            },
            "AheadOfTime.bundle",
        )
        program_hex = self.program
        if len(program_hex) != 64 or any(ch not in "0123456789abcdefABCDEF" for ch in program_hex):
            program_hex = _rime.blake3_domain_bytes("dew.ahead.program_compat.v1", program_hex.encode())
        mesh_shape = [(str(axis), int(size)) for axis, size in self.mesh.items()]
        topology = None if self.built is None else self.built.topology
        xla_flags = (
            [] if self.built is None else [span for span in self.built.flags if span.startswith("-")]
        )
        return _rime.derive_ahead_artifact_key(
            self.generation,
            int(self.devices),
            mesh_shape,
            build_digest,
            program_hex,
            bundle_digest,
            topology,
            xla_flags,
        )

    def taking(self, devices: Sequence | None = None) -> contextlib.AbstractContextManager[None]:
        """A fit's startup programs on its mesh in mesh order. Verify the shared target once on first use."""
        @functools.cache
        def admitted() -> list:
            return self.held(devices)

        @functools.cache
        def load(digest: str) -> jax.stages.Compiled:
            with self.holding():
                return self.starts[digest].loaded(admitted())

        return taking({digest: functools.partial(load, digest) for digest in self.starts})

    @property
    def peak_bytes(self) -> int:
        """The bytes one device holds at the step's peak, as the trainer's own fit check reads a
        step's memory (`dew.training.memory.step_admitted`): its arguments, resident, its outputs that
        alias none of them, and its temporaries."""
        return self.argument_bytes + self.output_bytes - self.alias_bytes + self.temp_bytes

    def over(self, stated: Mapping[str, Link]) -> dict[str, Link]:
        """The links a run handed this step traces with, for every program it compiles: the step's own
        (`links`), which the run's `stated` ones give way to, as it says once where they differ."""
        def figures(link: Link) -> tuple[float | None, float | None]:
            return link.bytes_per_second, link.flops_per_second

        differ = {axis: link for axis, link in stated.items() if axis in self.links
                  and figures(self.links[axis]) != figures(link)}
        if differ:
            _log.warning("this run states links %s, and the step compiled ahead traced with %s; the run "
                         "traces with the step's", differ, {axis: self.links[axis] for axis in differ})
        return self.links

    @property
    def tuned(self) -> bool:
        """Whether its compile took the GPU kind's tuned choices, as the device's own compile makes them, as
        its plan records it (`autotuned`, `compiling.autotuned`): a step compiled on compile-only GPUs outside
        a prepare is XLA's untuned program there, which its save says, and a run handed it compiles its
        step on its devices in its place (`runnable`); a TPU's is the device's own."""
        return boolean(record(self.plan, "plan")["autotuned"], "autotuned")

    def runnable(self, devices: Sequence) -> AheadOfTime | None:
        """Verify the target first. Use an untuned step only where the local compile would not tune."""
        self.held(devices)
        if compiling.compiled_as_here(devices, tuned=self.tuned, at_run=self.at_run):
            return self
        _log.warning(UNTUNED if not self.at_run else AT_RUN, self.generation)
        return None

    def save(self, path: str | Path) -> None:
        """Write the step to `path`, for `load` on a host of its topology."""
        if not self.tuned or self.at_run:
            _log.warning(AT_RUN if self.at_run else UNTUNED, self.generation)
        Path(path).write_bytes(filed(self))

    @staticmethod
    def load(path: str | Path) -> AheadOfTime:
        """The step `save` wrote to `path`."""
        return AheadOfTime.read(Path(path).read_bytes(), path)

    @staticmethod
    def read(whole: bytes, path: str | Path) -> AheadOfTime:
        """The step a file at `path` holds as `whole` (`filed`)."""
        step = _saved(whole, path, AheadOfTime, "step")
        if step.binding_version != _BINDING_VERSION:
            raise ValueError(
                f"{path} holds a step with program binding version {step.binding_version!r} "
                f"(expected {_BINDING_VERSION}): compile it ahead again"
            )
        if "autotuned" not in record(step.plan, "plan"):
            raise ValueError(f"{path} holds a step compiled ahead before its plan said whether XLA tuned it "
                             "(`autotuned`); compile it ahead again")
        companions: list[Executable] = []
        for companion, label in ((step.sampled, "a sampled step"), (step.prepare, "a prepare companion"),
                                 (step.commit, "a window's commit")):
            if companion is not None:
                _same_fields(path, companion, label)
                companions.append(companion.executable)
        _current(path, "step", [step.executable, *companions])
        _bound(path, [step.executable, *(step.probes or {}).values()])
        return step

    def loaded(self, devices: Sequence | None = None) -> jax.stages.Compiled:
        """The executable, loaded onto its recorded assignment, and admitted as a
        compiled one is (`dew.communicators.admit`, its probes held: `holding`), which runs the step. Refused
        where it would not run as its devices' own compile of it (`compiling.compiled_as_here`: untuned where
        they tune, or a choice left to run time, `at_run`; rows 8957, 8986)."""
        found = self.held(devices)
        if not compiling.compiled_as_here(found, tuned=self.tuned, at_run=self.at_run):
            raise ValueError((AT_RUN if self.at_run else UNTUNED) % self.generation)
        with self.holding():
            return self.executable.loaded(found)

    def holding(self) -> contextlib.AbstractContextManager[None]:
        """The block its runtime probes are held in, for its run's readying and loads (`probes_handed`)."""
        return probes_handed(self.probes, self.built, self.calls)

    def _assigned(self, devices: Sequence) -> bool:
        """JAX serializes the device IDs in the shardings as well as the compiled executable."""
        return self.executable.device_ids == tuple(device.id for device in devices)

    def held(self, devices: Sequence | None = None) -> list:
        """The exact ordered assignment checked against the build. A process can host several meshes."""
        if self.built is None:
            raise ValueError("this step was compiled ahead before steps recorded the target they were built "
                             "for, which a process loading it must be; compile it ahead again")
        found = self.built.loaded_devices(self.executable.device_ids) if devices is None else list(devices)
        with measured("verified"):
            self.built.held(found)
            if not self._assigned(found):
                raise ValueError(f"the step was compiled for devices {self.executable.device_ids}, "
                                 f"but the mesh uses {tuple(device.id for device in found)}")
        return found

    def _supports_device(self, device: GpuTarget) -> bool:
        """Whether `device` runs launches derived for `self.target` (`derived_for`, `load_pretraced`)."""
        if self.target is None or device.generation != self.target.generation:
            return False
        return tpu(self.target) or (
            device.shared_limit is not None and self.target.shared_limit is not None
            and device.shared_limit >= self.target.shared_limit
            and device.multiprocessors == self.target.multiprocessors)

    def derived_for(self, device: GpuTarget) -> GpuTarget:
        """The facts a run on a device of `device`'s facts derives its launches for while it reproduces
        this program (`handed`): the target it was compiled for (`target`), which the device runs where
        it is of its generation and, a GPU, of its multiprocessors (`BuildTarget`) and holds at least the
        shared memory a block of its launches takes, both known. Refused for any other, on which the
        program's launches are not known to run."""
        if self.target is None:
            raise ValueError("this step was compiled ahead before steps recorded the GPU their launches were "
                             "derived for, which a run reproduces it under; compile it ahead again")
        if not self._supports_device(device):
            raise ValueError(f"the step was compiled ahead for {self.target.device_kind} "
                             f"({self.target.generation}, {self.target.multiprocessors} multiprocessors, "
                             f"{self.target.shared_limit} bytes of shared memory a block), whose launches "
                             f"this {device.device_kind} ({device.generation}, {device.multiprocessors}, "
                             f"{device.shared_limit} bytes) does not run (`BuildTarget`); compile it ahead "
                             "for this GPU")
        return self.target

    def taken(self, lowered: jax.stages.Lowered, options: jax.stages.CompilerOptions | None, *,
              devices: Sequence | None = None) -> jax.stages.Compiled:
        """The executable, loaded (`loaded`), for a run whose step lowered as `lowered` and compiles under
        `options`: refused where that is another program than the one compiled ahead, a config, a data
        shape, a rung or a Dew that differs, or other XLA options than it compiled under (`_fingerprint`),
        which the executable would not run as the run's step."""
        if _lowered_as(lowered, options) != self.program:
            raise NotTheStepCompiledAhead(
                "the step compiled ahead is another program than the one this run compiles first, or "
                "compiled under other XLA options: compile it ahead from this run's config, data and options "
                "(dew lower, target:ahead), with this Dew, and no plan recorded for another rung")
        return self.loaded(devices)

    def pretrace_admits(self, live_key: dict[str, JSON] | None, *, devices: Sequence,
                        has_sampled: bool, has_prepare: bool = False) -> bool:
        """Whether this artifact's local pre-trace key, target, and build facts match `live_key` and
        `devices` without deserializing executables (checked across ranks before loading, rows 18790,
        18876, 18939)."""
        if self.pretrace_key is None or live_key is None:
            return False
        if (live_key != self.pretrace_key
                or self.built is None or (has_sampled and self.sampled is None)
                or (has_prepare != (self.prepare is not None))):
            return False
        found = list(devices)
        if not self._assigned(found) or not compiling.compiled_as_here(
                found, tuned=self.tuned, at_run=self.at_run):
            return False
        live = BuildTarget.of(found)
        if self.built.differences(live):
            return False
        if found and found[0].platform == "tpu" and (
                self.built.tpu_compiler is None or live.tpu_compiler is None):
            return False
        return not (found and is_gpu(found[0].platform) and not self._supports_device(gpu_target()))

    def load_pretraced(
        self, *, devices: Sequence, has_sampled: bool, has_prepare: bool = False,
        load_exe: Callable[[Executable, list], jax.stages.Compiled | None] | None = None,
    ) -> dict[ProgramRole, jax.stages.Compiled] | None:
        """Deserialize the step and its admitted companions, each by its role, after `pretrace_admits` was
        agreed across every rank (rows 18790, 18939, 18941); None where one is missing or does not load."""
        if (has_prepare and self.prepare is None) or not self._assigned(devices):
            return None
        companions: dict[ProgramRole, AheadProgram | None] = {
            "sampled": self.sampled if has_sampled else None,
            "prepare": self.prepare if has_prepare else None, "commit": self.commit}
        asked: dict[ProgramRole, Executable] = {"step": self.executable, **{
            role: held.executable for role, held in companions.items() if held is not None}}
        found, loaded = list(devices), {}
        for role, held in asked.items():
            executable = held.loaded(found) if load_exe is None else load_exe(held, found)
            if executable is None:
                return None
            loaded[role] = executable
        return loaded


def autotune_digest(devices: Sequence) -> str:
    """The run's tuning mode and explicit results file. The per-fusion cache supplies a compile,
    never a load. The picks it supplied are sealed in each executable (`AheadOfTime.artifact_key`)."""
    found = list(devices)
    tuned = bool(found) and found[0].platform == "gpu" and compiling.autotuned(found)
    parts: list[object] = [tuned]
    if tuned and (path := xla_flag("xla_gpu_load_autotune_results")):
        with Path(path).open("rb") as picks:
            digest = hashlib.file_digest(picks, "sha256").hexdigest()
            parts.append(("--xla_gpu_load_autotune_results", digest))
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()


def pretrace_key_for(digest: str | None, *, target: GpuTarget, devices: Sequence,
                     mesh_shape: Mapping[str, int], links: Mapping[str, Link],
                     gathered: int | None, inspection: bool, sampled_passes: bool,
                     staging_sites: Sequence[str], split: int,
                     rung: Mapping[str, JSON], examples: int | None = None
                     ) -> dict[str, JSON] | None:
    """Build the validated pre-trace cache key stored on `AheadOfTime` and compared before tracing
    (rows 18761, 18875). TPU compiler sealing lives solely on `BuildTarget.tpu_compiler` (row 18994)."""
    if digest is None:
        return None
    found = list(devices)
    mesh_record: dict[str, JSON] = {axis: int(size) for axis, size in mesh_shape.items()}
    topology_record: dict[str, JSON] = {
        "generation": target.generation,
        "multiprocessors": target.multiprocessors,
        "devices": len(found),
        "mesh": mesh_record,
        "chips": tpu_chips(found),
    }
    link_records: list[JSON] = [
        [axis, link.bytes_per_second, link.flops_per_second] for axis, link in sorted(links.items())
    ]
    sites_record: list[JSON] = [*sorted(staging_sites)]
    return {
        "version": 1,
        "program": digest,
        "xla_flags": " ".join(computation_flags(gpu=xla_cuda(target, found[0] if found else None))),
        "topology": topology_record,
        "autotune": autotune_digest(found),
        "links": link_records,
        "gathered": gathered,
        "examples": examples,
        "inspection": inspection,
        "sampled_passes": sampled_passes,
        "staging_sites": sites_record,
        "split": split,
        "rung": dict(rung),
    }


PHASE_FLAGS = (*DUMP_FLAGS, "--xla_gpu_load_autotune_results",
               "--xla_gpu_require_complete_aot_autotune_results", "--xla_gpu_per_fusion_autotune_cache_dir")
"""XLA_FLAGS of one phase's own (where a run dumps, what a build loads), which compute nothing a program
does."""
GPU_FLAGS = "--xla_gpu_"
"""The prefix of XLA's GPU compiler's flags, which no other device's program reads (`computation_flags`)."""

HOST_FLAGS = ("--xla_force_host_platform_device_count",)
"""XLA_FLAGS of a process's own host, which size its CPU client and compute nothing a program compiled in it
does, its own devices compared apart (`BuildTarget`): JAX's compilation cache leaves them out of its key
too (jax/_src/cache_key.py, `xla_flags_to_exclude_from_cache_key`). A GPU tier part's prepare sees no GPU
and its run the GPUs it holds, each its host devices (tests/lane_environment.py)."""


def xla_cuda(target: GpuTarget, device=None) -> bool:
    """Whether XLA's CUDA compiler compiles `target`'s programs on `device` (its attested compiler: none of
    Rime's PJRT plugin, `rime_build`; XLA's where none is given): the one reader of XLA's GPU flags a build
    and its pretrace key state (`computation_flags`), so a Rime build holds alike where a process holds Dew's
    CUDA loop default and where one strips it (row 21720)."""
    return capability(target.generation) is not None and (device is None or rime_build(device) is None)


def computation_flags(flags: str | None = None, *, gpu: bool = True) -> tuple[str, ...]:
    """The XLA flags, `XLA_FLAGS` by default, that decide what a program of a GPU (`gpu`) or of another
    device computes (Dew's rounding and division, dew/__init__.py, among them): every one but a phase's own
    (`PHASE_FLAGS`) and its host's (`HOST_FLAGS`), and for another device's none of XLA's GPU compiler's
    (`GPU_FLAGS`), which decide nothing it computes, so its build holds alike on a host with JAX's CUDA
    plugin and one without (row 21720); in their order, as XLA reads a flag given twice by its last value;
    text XLA reads past them, which states nothing (a flags file's comment), none of them."""
    given = os.environ.get("XLA_FLAGS", "") if flags is None else flags
    apart = (*PHASE_FLAGS, *HOST_FLAGS) if gpu else (*PHASE_FLAGS, *HOST_FLAGS, GPU_FLAGS)
    # Each flag read whole as XLA reads it (`dew._xla_flags`): a quoted dump path naming a flag is no flag.
    return tuple(span for name, span in _xla_flags.spans(given) if name and not name.startswith(apart))


@dataclasses.dataclass(frozen=True)
class BuildTarget:
    """What programs compiled ahead (a step, `compile_ahead`, or named programs, `compile_programs`) were
    built for and with, which a process loading them must be (`held`), the one rule of every loader: the
    generation whose facts XLA compiled for and their launches derived for (`target_config`), its
    multiprocessors among them, which a launch's grid and XLA's fusions read, and how many devices; the
    JAX and jaxlib that compiled them, the XLA flags that decide what they compute (`computation_flags`),
    and the host architecture their host code was built for (a Mosaic kernel carries host code beside its
    cubin). A GPU of the generation (its compute capability) with as many multiprocessors runs them: an
    A100 of 40 GB as one of 80 (2026-11-02, GS-compile-programs3-a100 was refused on the kind's name
    alone); an H100 PCIe (114) does not run an SXM's (132): a persistent launch's grid is the target's
    multiprocessors times its programs. A GPU whose multiprocessors are shared (MPS limits, MIG) holds
    fewer than it states, and runs none of them. For a CUDA GPU, the plugin that compiled them and the cuBLAS
    and cuDNN the compile loaded are part of it (`plugin`, `libraries`): JAX's own persistent-cache key
    holds the plugin's build, and a compile writes its GEMM algorithms for that cuBLAS and serializes its
    cuDNN graphs, so a program carries both. One run of sm90
    programs a CUDA 12 plugin built, under a CUDA 13 plugin, matched the jitted programs bit for bit
    (2026-11-02, GS-compileahead-pilot-h100), which one program's run does not extend to every graph a
    library serializes. The topology a compile was placed on (`topology`) names the compile, and the
    persistent cache and a shared bundle key by it, but no loader holds it: a program compiled over a
    generation's canonical GPUs runs on a host's own of that generation and multiprocessors."""

    generation: str
    multiprocessors: int | None
    devices: int
    jax: str
    jaxlib: str
    flags: tuple[str, ...]
    host: str
    memory: int | None = None
    """The allocator's limit a device must hold to admit every program built (`programs_need`), each as
    XLA analysed its memory where it compiled it, or, a target's own (`of`), the limit its devices hold: a
    device whose limit is lower than a build's need is refused, naming both. Not the room the plan was
    allowed (`AheadOfTime.capacity`): a step built for a whole GPU runs on a smaller one that admits it
    (the GPU tier's part, its pool sized by its tests' peaks, refused a tiny step built for 80 GiB, rows
    8094 and 8371). A build stating none planned for the least of its target's parts."""
    cpu: str | None = None
    """A CPU target's own processor (`host_cpu`): XLA compiles a CPU's program to the instruction sets of
    the host that compiles it, so its executable runs on a host of the same ones. None for a GPU's or a
    TPU's, whose program is its devices' (a TPU's target is its kind's generation and its devices), and for
    a CPU host that states no processor, for which no program is kept (`cpu_stated`)."""
    plugin: str = ""
    """The standalone Rime PJRT client's build (`rime_build`) or XLA's CUDA plugins (`plugin_builds`).
    Empty for a CPU or TPU."""
    libraries: tuple[tuple[str, int | None], ...] = ()
    """The cuBLAS and cuDNN versions the compile loaded (`dew._cache.cuda_libraries`), None for one it
    could not load, which then wrote none of its state; empty for a target of no CUDA GPU."""
    chips: str | None = None
    """A TPU target's physical layout (`tpu_chips`): each device's chip coordinates and core, which a TPU's
    executable is partitioned over, so a build for a 2x2 slice is refused on a 1x4 one of as many chips of
    its kind (row 9064). None for a GPU's or a CPU's, and for a build that recorded none."""
    topology: str | None = None
    """The digest of the GPU topology the programs were compiled over (`dew._cache.topology_digest`): a
    host's own GPUs as a file serialized them (`host_gpus`), None for a generation's canonical ones
    (`compile_only_gpus`), for the GPUs attached and for any other platform's. The attached GPUs'
    serialization differs call to call (two calls on one A100 differ from byte 207 on, probe UB-TOPO,
    2026-11-11), so its digest names nothing. It names the compile, which no loader holds
    (`differences`)."""
    device_kind: str | None = None
    """The kind of GPU the programs were compiled for where a build states one (a host's own topology's, a
    GH200's against the canonical H100's), whose own facts its launches derived from (`built_target`): a
    device of another kind is refused (`differences`). None for a generation's canonical GPUs, which stand
    for any of its parts, and for any other platform's (row 13252)."""
    tpu_compiler: str | None = None
    """The mapped TPU compiler identity (`dew._builds.tpu_compiler_identity`) a TPU build compiled under,
    enforced at `BuildTarget.differences` across every executable load boundary (`loaded`, `taken`, `taking`,
    `runnable`, `pretrace_admits`; row 18876). None for non-TPU builds or unsealed legacy files."""
    compiler: str = "xla"
    """What compiled the programs: 'xla', any of XLA's backends, or 'rime', Rime's PJRT
    plugin (`RIME_PLATFORMS`), which serializes executables of its own. A CUDA GPU's programs read the same
    generation under both, so this alone keeps one's executables from the other's loader. A file an earlier
    Dew saved, which states none, was XLA's: the class's default reads for it."""

    @staticmethod
    def built(target: GpuTarget, devices: int, memory: int | None = None, *,
              topology: bytes | None = None, chips: str | None = None,
              device_kind: str | None = None, require_tpu_compiler: bool = True,
              compiled_on=None) -> BuildTarget:
        """The build for `devices` devices of the GPU `target` (its generation and multiprocessors), each
        holding the `memory` its plan states, over the serialized `topology` of a host's own GPUs where it
        was given one, under this process's JAX, jaxlib, computing XLA flags and host, and for a CUDA GPU
        (one of a compute capability) its CUDA plugin and libraries. The device `compiled_on` names the
        actual compiler where known, otherwise XLA. Publishing a new TPU build requires a
        verifiable `libtpu` compiler identity (row 18876)."""
        cuda = capability(target.generation) is not None
        rime = None if compiled_on is None else rime_build(compiled_on)
        tpu_compiler = tpu_compiler_identity() if tpu(target) else None
        if require_tpu_compiler and tpu(target) and tpu_compiler is None:
            raise ValueError(f"cannot publish a {target.generation} TPU ahead-of-time build without "
                             "a verifiable libtpu library on disk")
        return BuildTarget(target.generation, target.multiprocessors, devices,
                           importlib.metadata.version("jax"), importlib.metadata.version("jaxlib"),
                           computation_flags(gpu=xla_cuda(target, compiled_on)), platform.machine(), memory,
                           plugin=rime if rime is not None else plugin_builds() if cuda else "",
                           libraries=cuda_libraries() if cuda and rime is None else (),
                           topology=None if topology is None else topology_digest(topology), chips=chips,
                           device_kind=device_kind, tpu_compiler=tpu_compiler,
                           compiler="rime" if rime is not None else "xla")

    @staticmethod
    def of(devices: Sequence) -> BuildTarget:
        """The target `devices` are, each by its own facts whatever `assumed` says (`device_target`), the
        least allocator limit among them its memory where they state one (`device_memory`: an attached
        device's own, a compile-only GPU's derived from its stated memory), a CPU's with its host's
        processor (`host_cpu`), under this process's JAX, XLA flags and host; refused where they are not
        all of one generation and multiprocessors."""
        targets = tuple(map(device_target, devices))
        found = {(target.generation, target.multiprocessors) for target in targets}
        if len(found) != 1:
            raise ValueError(f"these devices are of several targets, {sorted(found, key=str)}: programs "
                             "compiled ahead load onto devices of one")
        limits = [limit for device in devices
                  if (limit := device_memory(device).get("bytes_limit")) is not None]
        own = targets[0]
        # No topology: the attached GPUs' serialization differs call to call (`topology`).
        built = BuildTarget.built(own, len(devices), min(limits, default=None), chips=tpu_chips(devices),
                                  device_kind=held_kind(devices), require_tpu_compiler=False,
                                  compiled_on=devices[0])
        # A CPU's program is its host's code (`cpu`).
        return dataclasses.replace(built, cpu=host_cpu()) if devices[0].platform == "cpu" else built

    def differences(self, other: BuildTarget) -> list[str]:
        """Each field `other` holds otherwise, said as this one's and other's: its flags XLA reads (`flags`,
        named alone); memory where other's is known and below this one's (a device holding more than a
        build planned for runs it), a library where this build loaded it and other's version is another (a
        build that loaded none wrote none of its state), and never the topology, which names the compile
        and binds no loader."""
        named = [field.name for field in dataclasses.fields(self)
                 if field.name not in ("memory", "topology", "libraries", "chips", "device_kind", "flags",
                                       "tpu_compiler")]
        found = [f"{name} {getattr(self, name)!r}, not {getattr(other, name)!r}" for name in named
                 if getattr(self, name) != getattr(other, name)]
        # The flags that decide what a program computes (`computation_flags`), in their order: text XLA reads
        # past them (a flags file's comment, its span beginning with no flag's `-`, `_xla_flags.spans`), which
        # a build an earlier Dew saved holds, decides nothing (row 14299).
        mine, given = (tuple(span for span in target.flags if span.startswith("-"))
                       for target in (self, other))
        if mine != given:
            found.append(f"flags {mine!r}, not {given!r}")
        theirs = dict(other.libraries)
        found += [f"libraries {name} {version}, not {theirs.get(name)}" for name, version in self.libraries
                  if version is not None and theirs.get(name) != version]
        if self.memory is not None and other.memory is not None and other.memory < self.memory:
            found.append(f"memory {self.memory} bytes, not {other.memory}")
        if self.chips is not None and other.chips != self.chips:
            found.append(f"TPU chips {self.chips}, not {other.chips}")
        # A kind where the build states one (a host's own GPUs'), which a canonical build never does.
        if self.device_kind is not None and other.device_kind != self.device_kind:
            found.append(f"device kind {self.device_kind}, not {other.device_kind}")
        if self.tpu_compiler is not None and other.tpu_compiler != self.tpu_compiler:
            found.append(f"TPU compiler {self.tpu_compiler!r}, not {other.tpu_compiler!r}")
        return found

    def compatibility_digest(self) -> str:
        """Portable `rime-canon::ConfigKey` over this target's binary-compatibility facts (excluding
        device memory limit and compile-only topology, matching `differences`)."""
        from dew import _stated

        flags = tuple(span for span in self.flags if span.startswith("-"))
        libraries = {name: version for name, version in self.libraries if version is not None}
        return _stated.config_key(
            "dew.ahead.build_target.v2",
            {
                "generation": self.generation,
                "multiprocessors": self.multiprocessors,
                "devices": self.devices,
                "jax": self.jax,
                "jaxlib": self.jaxlib,
                "flags": flags,
                "host": self.host,
                "cpu": self.cpu,
                "plugin": self.plugin,
                "libraries": libraries,
                "chips": self.chips,
                "device_kind": self.device_kind,
                "tpu_compiler": self.tpu_compiler,
                "compiler": self.compiler,
            },
            "BuildTarget",
        )

    def own_devices(self) -> list:
        """This process's devices of the build's platform, which its loaders load onto and check (`held`):
        the host's CPUs for a CPU's build (`cpu`), which a GPU's process holds beside its GPUs; else those
        of the backend its compiler is (`compiler`): Rime's plugin's for Rime's, and for XLA's its CUDA
        backend's for a CUDA GPU's build (one of a compute capability), whichever backend is the process's
        default, else the process's own."""
        return jax.devices(self.own_backend)

    @property
    def in_process(self) -> bool:
        """Whether this process has the backend whose devices are its own (`own_backend`)."""
        return (backend := self.own_backend) is None or backend in backends()

    def loaded_devices(self, ids: Sequence[int] | None = None) -> list:
        """Select the recorded assignment on its own backend. Named programs target its first devices."""
        if not self.in_process:
            raise ValueError(f"these programs were compiled for devices of {self.own_backend}, which this "
                             "process has none of")
        devices = self.own_devices()
        return devices[:self.devices] if ids is None else _program_devices(devices, ids)

    @property
    def own_backend(self) -> str | None:
        """The backend whose devices are its own (`own_devices`): the host's for a CPU's build, Rime's
        plugin's for Rime's, CUDA's for a CUDA GPU's build, the TPU's for a TPU's (whose compiler it seals,
        `tpu_compiler`, or whose chips it lays out, `chips`); None for the process's default."""
        if self.cpu is not None:
            return "cpu"
        if self.compiler == "rime":
            return RIME_PLATFORMS[0]
        if self.tpu_compiler is not None or self.chips is not None:
            return "tpu"
        return "cuda" if capability(self.generation) is not None else None

    def held(self, devices: Sequence) -> None:
        """Refused, naming what differs, where `devices` under this process's JAX, XLA flags and host are not
        this target."""
        if differences := self.differences(BuildTarget.of(devices)):
            raise ValueError(f"these programs were compiled for another target than this process's: "
                             f"{'; '.join(differences)}")


def tpu_chips(devices: Sequence) -> str | None:
    """`devices`' physical layout where they are TPUs: each device's chip coordinates and its core on the
    chip, in order, as one string a record holds as it is; None for any other platform."""
    if not devices or devices[0].platform != "tpu":
        return None
    return ";".join(f"{','.join(map(str, device.coords))}:{device.core_on_chip}"
                    for device in sorted(devices, key=lambda device: (tuple(device.coords),
                                                                      device.core_on_chip)))


def programs_need(device, programs: Iterable[tuple[CompiledMemory | None, int, int]]) -> int | None:
    """The least allocator limit a GPU like `device` must hold to admit each of `programs`, the most of
    them: each a program's memory as XLA analysed it, the bytes a loop keeps beside it and those of them its
    first call builds, admitted as the planner admits a step (`room.admission`) and read
    as a limit of that GPU's pool (`least_limit`, whatever share takes it). None for a device of no GPU
    pool (a TPU's, whose topology states its own; a CPU's, but one standing in for a GPU, `stand_in_gpus`)
    and where a program states no memory. A GPU of XLA's or of Rime's plugin (`is_gpu`) alike."""
    from dew.telemetry.room import admission
    from dew.training.memory import least_limit

    programs = list(programs)
    stated = [(memory, held, built) for memory, held, built in programs if memory is not None]
    gpu = is_gpu(device.platform) or device in STATED_GPUS
    if not gpu or not programs or len(stated) < len(programs):
        return None
    return least_limit(device, [admission(memory, held, built) for memory, held, built in stated])


@dataclasses.dataclass(frozen=True)
class AheadPrograms:
    """Named programs compiled ahead for GPUs this process need not have (`compile_programs`): each program's
    executable (`AheadProgram`) and the target they were built for (`BuildTarget`). A process of that target
    loads them (`loaded`) and runs them with no tracing, lowering or compile
    (`dew.telemetry.compiles.executable_only`): a GPU node then spends its time on its device's work
    alone (ledger 2716)."""

    target: BuildTarget
    programs: dict[str, Executable]
    tuned: bool
    """Whether their compile took the GPU kind's tuned choices, as the device's own compile makes them
    (`compiling.autotuned`): one on a device, or for a node's topology within `compiling.for_devices`; a
    compile for a generation's canonical GPUs is XLA's untuned program (`compile_programs`), which `loaded`
    refuses where the process's own compile would tune (row 8422: untuned convolutions left cuDNN's runtime
    heuristic to pick a non-deterministic algorithm). Stated by every constructor, and a file saved
    without it refused at its load (row 8459)."""
    at_run: tuple[str, ...]
    """The programs leaving a choice to run time their device's own compile makes (`Libraries.at_run`: a
    convolution compiled without its GPU, as `compile_programs` reads one for its memory alone), which
    `loaded` refuses on any GPU (row 8688)."""
    kept: dict[str, KeptProgram] | None = None
    """The programs a process compiled at Dew's compile point, each by its fingerprint on its devices
    (`options.placed`; `KeptProgram`, `keeping`): a process of their target runs each for a call that lowers
    to that program under those options over those devices (`kept`); None for a file of named programs
    alone."""
    kept_binding_version: int | None = None
    """Format version of `kept`'s `options.placed` keys (`_BINDING_VERSION` for `keeping().save()`,
    `None` for named `compile_programs` archives). Refused at load if missing or mismatched on a keyed
    archive so pre-cutover archives never silently miss every lookup (row 19163)."""
    probes: dict[str, Executable] | None = None
    """The runtime's probes of a GPU of their target, by their fingerprints (`probes_built`), which their
    load takes in place of compiling each as it admits them; None for programs kept (`keeping`), or a file
    saved before they were built with it."""
    calls: tuple[str, ...] | None = None
    """The runtime's library calls the programs make (`probes_built`), the handles a process loading them
    readies alone (`runtime_calls.hand_probes`); None for programs kept or filed before it was said."""

    def save(self, path: str | Path) -> None:
        """Write the programs to `path`, for `load` in a process of their target."""
        Path(path).write_bytes(filed(self))

    @staticmethod
    def load(path: str | Path) -> AheadPrograms:
        """The programs `save` wrote to `path`."""
        programs = _saved(Path(path).read_bytes(), path, AheadPrograms, "programs")
        if programs.kept is not None and programs.kept_binding_version != _BINDING_VERSION:
            raise ValueError(
                f"{path} holds kept programs with binding key version {programs.kept_binding_version!r} "
                f"(expected {_BINDING_VERSION}): rebuild and save them again with keeping()"
            )
        _current(path, "programs", [*programs.programs.values(),
                                    *(each.executable for each in (programs.kept or {}).values())])
        _bound(path, (programs.probes or {}).values())
        return programs

    def loaded(self) -> dict[str, jax.stages.Compiled]:
        """Each program, by its name, loaded onto this process's first `BuildTarget.devices` devices of its
        platform (`BuildTarget.own_devices`), the ones it was compiled for: each called with the arguments it
        was compiled for runs it. Refused, naming what differs, where those devices, this JAX, its XLA flags
        or its host are not the target they were built for, and where they would not run as this process's
        own compile of them (`compiling.compiled_as_here`: untuned where it tunes, or a choice left to run
        time, `at_run`); each is admitted as a compiled program is (`dew.communicators.admit`)."""
        devices = self.target.loaded_devices()
        self.target.held(devices)
        if not compiling.compiled_as_here(devices, tuned=self.tuned, at_run=bool(self.at_run)):
            raise ValueError(
                f"programs {', '.join(self.at_run)} were compiled without their GPU and leave a "
                "convolution's algorithm to run time (compiling.DEVICELESS_CONVOLUTION_PICKS): compile them "
                "on this GPU"
                if self.at_run else
                f"these programs were compiled for {self.target.generation}'s canonical GPUs, untuned (XLA's "
                "defaults where a device's compile tunes its convolutions and GEMMs): compile them for this "
                "node's topology (compile_programs' topology, $DEW_NODE_TOPOLOGY), or run with the autotuner "
                "off (xla_gpu_autotune_level 0)")
        with probes_handed(self.probes, self.target, self.calls):
            return {name: program.loaded(devices) for name, program in self.programs.items()}


_OPTIONAL_AHEAD_FIELDS = frozenset({"pretrace_key", "copies", "commit", "probes", "calls"})
"""Optional `AheadOfTime` fields added after initial release, which prior artifacts migrate with defaults
(`None`, `()`, `False`), still reaching trace-and-fingerprint admission (row 18795)."""


def _saved[Saved: (AheadOfTime, AheadPrograms)](whole: bytes, path: str | Path, kind: type[Saved], what: str
                                                ) -> Saved:
    """What a `save` of `kind` wrote to `path`, the file's `whole`, refused where it is not one (`what` it
    holds), or where it was saved by a Dew whose `kind` held other fields than this one's (`_same_fields`),
    migrating optional fields of the supported binding format. Steps referencing the former native
    target module predate that format and must be compiled again."""
    try:
        loaded = pickle.loads(whole)
    except (ModuleNotFoundError, AttributeError, ValueError, TypeError, pickle.UnpicklingError) as err:
        raise ValueError(
            f"{path} holds {what} saved by an incompatible Dew ({err}): compile it ahead again"
        ) from err
    if not isinstance(loaded, kind):
        raise ValueError(f"{path} holds no {what} compiled ahead of time")
    if isinstance(loaded, AheadOfTime) and kind is AheadOfTime:
        # Early v1 steps distinguished a restart's picks from another process's and repeated a
        # compiler identity that BuildTarget already checks.
        vars(loaded).pop("own", None)
        if loaded.pretrace_key is not None:
            loaded.pretrace_key.pop("tpu_compiler", None)
        held = set(vars(loaded))
        known = {field.name for field in dataclasses.fields(AheadOfTime)}
        if "binding_version" not in held:
            raise ValueError(
                f"{path} holds {what} saved with pre-cutover program binding keys "
                f"(expected binding format v{_BINDING_VERSION}): compile it ahead again"
            )
        if not (held - known) and (known - held) and (known - held) <= _OPTIONAL_AHEAD_FIELDS:
            rebuilt = kind(**vars(loaded))
            _same_fields(path, rebuilt, what)
            return rebuilt
    if isinstance(loaded, AheadPrograms) and kind is AheadPrograms:
        held = set(vars(loaded))
        known = {field.name for field in dataclasses.fields(AheadPrograms)}
        missing = known - held
        if not (held - known) and missing and missing <= {"kept_binding_version", "probes", "calls"}:
            if "kept_binding_version" in missing and loaded.kept is not None:
                raise ValueError(
                    f"{path} holds kept programs saved with pre-cutover binding keys "
                    f"(expected binding format v{_BINDING_VERSION}): "
                    "rebuild and save them again with keeping()"
                )
            rebuilt = kind(**{**vars(loaded), **dict.fromkeys(missing)})
            _same_fields(path, rebuilt, what)
            return rebuilt
    _same_fields(path, loaded, what)
    return loaded


def _same_fields(path: str | Path, loaded: AheadOfTime | AheadPrograms | AheadProgram, what: str) -> None:
    """Refuse `loaded`, a dataclass a pickle restored, where the Dew that saved it held other fields than this
    one's: fewer, as a pickle restores those it held alone and a field's class default would stand in for what
    it never said (rows 8459, 8759), or more, which this Dew reads otherwise (a step's program fingerprinted
    apart from its XLA options, `_fingerprint`, which an earlier Dew saved beside it)."""
    held, known = set(vars(loaded)), {field.name for field in dataclasses.fields(type(loaded))}
    if held != known:
        differ = ", ".join(sorted(held ^ known))
        raise ValueError(f"{path} holds {what} compiled ahead by another Dew, whose files held other fields "
                         f"({differ}): compile it ahead again")


def _current(path: str | Path, what: str, held: Sequence[object]) -> None:
    """Refuse the `what` saved at `path` where its executables `held` are not this Dew's one form
    (`Executable`): saved by an earlier Dew, they are compiled again."""
    if not all(isinstance(executable, Executable) for executable in held):
        raise ValueError(f"{path} holds {what} saved by an earlier Dew, whose executables this one does not "
                         "load: compile them ahead again")


def _bound(path: str | Path, held: Iterable[Executable]) -> None:
    """Refuse the file at `path` where an executable it loads onto its recorded devices (a step, a runtime
    probe, `held`) was saved without them, by an earlier Dew: it is compiled again (`probes_handed`)."""
    if any(executable.device_ids is None for executable in held):
        raise ValueError(f"{path} holds a step or runtime probe saved without its device assignment; compile "
                         "it ahead again")


def host_cpu() -> str | None:
    """This host's processor as a CPU target states it (`BuildTarget.cpu`): as XLA's CPU compile, which
    chooses a program's code by it, reads it to key its own persistent programs
    (`jax._src.cache_key.host_cpu`), the first processor's vendor, family, model and instruction sets
    (an Arm part's), from Linux's `/proc/cpuinfo`. None where that reading names the platform alone (no
    readable `/proc/cpuinfo`, or one stating neither), which hosts of other instruction sets share: no
    CPU program is kept for such a host or handed on one (`cpu_stated`)."""
    described = cache_key.host_cpu()
    if described == " ".join((platform.system(), platform.machine(), platform.processor())):
        return None
    return hashlib.sha256(described.encode()).hexdigest()[:16]


def cpu_stated(target: BuildTarget, devices: Sequence) -> None:
    """Refuse to keep programs for a CPU whose host states no processor (`host_cpu`): two such hosts of
    other instruction sets would read as one target."""
    if devices[0].platform == "cpu" and target.cpu is None:
        raise ValueError("this host states no processor features (no /proc/cpuinfo), so a CPU program "
                         "cannot be kept for it")


@dataclasses.dataclass(frozen=True)
class KeptProgram:
    """A program a process compiled at Dew's compile point, kept for a later process (`keeping`) by its
    fingerprint (`dew.nn.kernels.options.program_digest` under the options it compiled with): its
    function's name (`OuterProgram.called`), its executable and the ids of the devices it runs on, as its
    executable states them."""

    called: str
    executable: Executable
    devices: tuple[int, ...]
    """The ids of the devices it runs on, among the devices of its file's target (`jax.devices()`)."""

    def loaded(self, devices: Sequence) -> jax.stages.Compiled:
        """The executable, loaded onto those of `devices`, its file's target's own (`own_devices`), of the
        ids it was compiled for; refused, naming them, where `devices` hold none of an id."""
        return self.executable.loaded(_program_devices(devices, self.devices))


class Keeping:
    """The programs Dew's compile point compiles while `keeping` is open, each kept by its fingerprint, for
    `save`. `refused` names each it could not keep and why (a tree no file states, an executable XLA does
    not serialize): those compile again where the file is handed."""

    def __init__(self) -> None:
        self.kept: dict[str, KeptProgram] = {}
        self.refused: dict[str, str] = {}
        self.platform: str | None = None
        """The platform the programs kept run on, the first's, whatever the default: the file's (`save`)."""

    def heard(self, program: OuterProgram, lowered: jax.stages.Lowered,
              executable: jax.stages.Compiled) -> None:
        """Keep `executable`, which `program` compiled from `lowered`
        (`dew.nn.kernels.options.keeping`)."""
        named = f"{program.called} ({len(self.refused)})"
        try:
            # Stated before it is serialized: a tree of a node no process names (a class made inside a
            # function) is a program no file holds, which pickling its trees refuses by no error of its own
            # (an AttributeError on Python 3.12).
            fingerprint = program_digest(lowered, None)
        except Unestablished as refusal:
            self.refused[named] = str(refusal)
            return
        loaded = communicators.loaded_program(executable)
        if loaded is None:
            # Compiled for devices this process has not loaded (a compile-only GPU's), refused before it is
            # serialized: no program any of its backends runs.
            self.refused[named] = "it was compiled for devices this process has not loaded (a compile-only " \
                                  "target's)"
            return
        try:
            serialized = Executable.of(executable)
        except (NotImplementedError, ValueError) as refusal:
            # As `compile_programs` reads it: an array a program closed over is a constant of its
            # program, which no executable serializes.
            self.refused[named] = f"its executable does not serialize: {refusal}"
            return
        ran = loaded.devices
        if self.platform not in (None, ran[0].platform):
            self.refused[named] = f"it runs on {ran[0].platform} devices, beside programs kept for " \
                                  f"{self.platform} ones, the file's target"
            return
        self.platform = ran[0].platform
        devices = tuple(device.id for device in ran)
        # By its devices too (`options.placed`): one program kept for two of a host's devices is two.
        self.kept[options.placed(fingerprint, devices)] = KeptProgram(program.called, serialized, devices)

    def save(self, path: str | Path) -> AheadPrograms:
        """Write the programs kept so far to `path` with the target of the devices they run on (`platform`),
        for `kept` in a process of it; returns what it wrote. Each program it could not keep is logged with
        its reason (`refused`). The target states what its programs need of a device (`programs_need`), not
        the limit of the GPU that kept them, so a smaller GPU that admits them loads them (row 8711, as rows
        8094 and 8371 for a build compiled ahead)."""
        for named, reason in self.refused.items():
            _log.warning("the program %s is not kept, and compiles where the file is handed: %s", named,
                         reason)
        devices = jax.devices(self.platform)
        need = programs_need(devices[0], [(kept.executable.memory, 0, 0) for kept in self.kept.values()])
        target = dataclasses.replace(BuildTarget.of(devices), memory=need)
        cpu_stated(target, devices)
        # Each compiled on this process's devices, which made its every choice itself.
        programs = AheadPrograms(
            target, {}, tuned=True, at_run=(), kept=dict(self.kept),
            kept_binding_version=_BINDING_VERSION,
        )
        programs.save(path)
        return programs


@contextlib.contextmanager
def keeping() -> Iterator[Keeping]:
    """Within the block, every program this thread compiles at Dew's compile point
    (`dew.nn.kernels.options.OuterProgram`: a scoring task's passes, a server's steps, an evaluation's
    programs) is kept by its fingerprint, and the `Keeping` it yields saves them:

        with keeping() as programs:
            server = ScoringServer.from_task(task, variables, ahead=True)
        programs.save("scoring.dew-aot")

    A later process of the same target hands them back (`kept`). A program compiled before the block, or
    taken within it, is not among them. The block reads JAX's persistent cache as any compile does: an
    executable the cache serves serializes whole, a CPU's kernels among it from JAX 0.12.2.post53 as a
    GPU's Pallas kernels (rows 6641 and 20835: served, saved and run in a third process), and one that ran
    a sort as well from post54."""
    kept = Keeping()
    with options.keeping(kept.heard):
        yield kept


@contextlib.contextmanager
def kept(path: str | Path) -> Iterator[AheadPrograms]:
    """Within the block, a call at Dew's compile point runs the executable kept at `path` (`keeping`) for
    the program it lowers to under its options, loaded onto the devices it was compiled for: the call
    traces and lowers as it would, and its fingerprint (`dew.nn.kernels.options.program_digest`) finds the
    kept executable, which runs in place of its compile (`options.taking`). Nothing is trusted but that
    fingerprint and the target: a call whose code, arguments, settings or the facts its trace read lower to
    another program finds none, and compiles as without the file, never running a stale executable. As
    JAX's own persistent cache does, keyed by the same lowered program, options and target; a file carries
    them where no cache is shared.

    A file kept for another target (its devices, JAX, jaxlib, XLA flags or host, `BuildTarget.differences`)
    hands nothing, said once: every call compiles. A file of programs compiled ahead by name, none kept by
    their programs (`compile_programs`), is refused as it is handed."""
    programs = AheadPrograms.load(path)
    if programs.kept is None:
        raise ValueError(f"{path} holds programs compiled ahead by name, none kept by its program "
                         "(`keeping`)")
    # Its own backend's devices (`own_devices`), which a process holding several runs its programs on; a
    # process without that backend compiles every call.
    if not programs.target.in_process:
        _log.warning("the programs kept at %s were compiled for devices of %s, which this process has none "
                     "of, and every call compiles", path, programs.target.own_backend)
        yield programs
        return
    devices = programs.target.own_devices()
    here = BuildTarget.of(devices)
    differences = ([] if here.cpu is not None or devices[0].platform != "cpu"
                   else ["this host states no processor"]) + programs.target.differences(here)
    if differences:
        _log.warning("the programs kept at %s were compiled for another target than this process's, and "
                     "every call compiles: %s", path, "; ".join(differences))
        yield programs
        return
    # Each entry carries its native `PlacedProgramKey` (`options.placed`) straight from save to load,
    # so a call matches only when lowered to the same program over those exact devices in order.
    loaders = {key: functools.partial(each.loaded, devices) for key, each in programs.kept.items()}
    with options.taking(loaders):
        yield programs


def probes_built(devices: Sequence, programs: Sequence[Libraries]
                 ) -> tuple[dict[str, Executable] | None, tuple[str, ...]]:
    """Compile each requested probe once per device. JAX serializes the device ID in a single-device
    sharding, so these probes cannot be handed across GPUs. Share probes across all programs that
    request them, excluding algorithms the device must pick at run time."""
    called = [program.calls for program in programs]
    calls = tuple(sorted({call for each in called for call in each}))
    if not calls or devices[0].platform not in XLA_GPU_PLATFORMS:
        return None, calls
    requests = (dict.fromkeys(calls, ()), *called)

    def on(device):
        inspect = functools.cache(libraries)
        with collecting() as collected:
            probes_compiled(device, requests, inspect)
        return {options.placed(digest, [device.id]): Executable.of(executable, target=[device])
                for digest, executable in collected.items() if not inspect(executable).at_run}

    return {key: probe for group in compiling.independent(devices, on) for key, probe in group.items()}, calls


def probes_handed(probes: Mapping[str, Executable] | None = None, target: BuildTarget | None = None,
                  calls: Sequence[str] | None = None) -> contextlib.AbstractContextManager[None]:
    """The block a run of programs compiled ahead holds their runtime probes (`probes_built`) and readies
    their library calls (`calls`) alone in (`runtime_calls.handing`), each GPU a probe runs on taking them,
    opening no backend: loaded onto it by their fingerprints there (`options.placed`) where it is one of
    `target`'s (`BuildTarget.differences` of it none). A file stating no calls, saved before probes were
    admitted as programs are (a convolution's left to run time among them), hands none."""
    if calls is None or target is None:
        return contextlib.nullcontext()
    one = dataclasses.replace(target, devices=1)

    def on(device) -> dict[str, Callable[[], jax.stages.Compiled]]:
        if one.differences(BuildTarget.of([device])):
            return {}
        return {key: functools.partial(probe.loaded, [device])
                for key, probe in (probes or {}).items() if probe.device_ids == (device.id,)}

    return handing(on, calls)


class Compile(Protocol):
    """A program's compile, as `compile_programs` makes each (`compiled`): `function` a program whose results
    it places (`out_shardings`), which `lower` lowers: Dew's compile point (`owned_program`), or `jax.jit`
    where the program's run compiles it so."""

    def __call__(self, function: Callable, /, *,
                 out_shardings: jax.sharding.Sharding) -> OuterProgram | jax.stages.Wrapped: ...


def host_kind(devices: Sequence) -> str:
    """The one kind a host's own GPUs (`host_gpus`) state, which a build over them is pinned to and its
    launches derive from (`built_target`); refused where they state several, however alike their
    generation and multiprocessors (an H100's and an H200's, 132 each): a build of one kind over them would
    not load on the mesh it was built over (row 13276)."""
    kind = held_kind(devices)
    if kind is None:
        kinds = sorted({device.device_kind for device in devices})
        raise ValueError(f"these GPUs are of several kinds, {kinds}: a build over a host's own GPUs is for "
                         "one kind; compile over GPUs of one")
    return kind


def held_kind(devices: Sequence) -> str | None:
    """The kind every GPU of `devices` states (`device_kind`), None where they are not all GPUs of one kind,
    XLA's or Rime's plugin's (`is_gpu`): what a build that pins a kind is held to on each device it runs on
    (`BuildTarget.device_kind`), a list of an H100 and an H200, both of 132 multiprocessors, pinning none
    (row 13276)."""
    kinds = {device.device_kind for device in devices}
    gpus = all(is_gpu(device.platform) for device in devices)
    return next(iter(kinds)) if gpus and len(kinds) == 1 else None


@contextlib.contextmanager
def lowering_for(generation: str, multiprocessors: int | None = None,
                 devices: Sequence | None = None) -> Iterator[None]:
    """Within the block, programs trace and lower as `compile_programs` lowers them for one GPU of the CUDA
    `generation`: over `devices` where given, else the generation's compile-only GPUs, on their first's
    mesh, certified on that device (`refusals.certifying`), their launches derived for its facts
    (`assumed`): a host's own topology's (`host_gpus`) its kind's own (`built_target`), its programs for that
    GPU alone, a cuDNN plan among them (row 13275); a canonical GPU's any of the generation's (`portable`).
    A program traced in it holds the arrays a compile of it ahead holds (a prepare's,
    `tests/truths_ahead.py`)."""
    gpus = compile_only_gpus(generation, multiprocessors=multiprocessors) if devices is None else devices
    mesh = jax.sharding.Mesh(np.asarray(list(gpus)[:1]), ("devices",))
    host = set(gpus) <= _HOSTS_GPUS
    target = built_target(generation, multiprocessors, device_kind=host_kind(gpus) if host else None)
    # Match the one-device certification replay so both lower the same Mosaic kernel on the same mesh.
    with assumed(target, portable=not host), jax.set_mesh(mesh), refusals.certifying(mesh.devices.flat[0]):
        yield


def compile_programs(programs: Mapping[str, tuple[Callable, Sequence[jax.ShapeDtypeStruct]]],
                     generation: str, multiprocessors: int | None = None, *,
                     compiled: Compile = owned_program, topology: str | Path | None = None,
                     memory_only: bool = False) -> AheadPrograms:
    """`programs`, each a function and its arguments' shapes, dtypes and weak types (each a
    `ShapeDtypeStruct` or an abstract value), by its name, compiled ahead for
    one GPU of the CUDA `generation`, of the `multiprocessors` it states (`built_target`), on any host holding
    the CUDA plugin (`compile_only_gpus`), its launches derived for that GPU's facts (`lowering_for`), and
    serialized: a CPU host builds what a GPU node then
    only loads and runs (`AheadPrograms.loaded`, ledger 2716). Arguments and results are placed whole on that
    GPU, whatever the function reads. A function takes and returns arrays (a backward is a program of its own
    over its residuals); one whose program holds arrays it closed over is refused, named, as no executable
    serializes them, as is one holding a kernel this host cannot lower for any GPU of the generation
    (`selection.Unlowerable`: cuDNN's, whose plan holds to its GPU's model). Each is lowered in turn and all
    compile at once (`compiling.compiled_at_once`). `compiled(function, out_shardings=)` makes each program
    lowered: Dew's compile point (`owned_program`), or the compile the program's run takes where that is
    another (check 1's arms, `jax.jit`). Over a node's own `topology` (`host_gpus`, a job's prepare) the
    compile takes every tuned choice the GPU kind's runs left beside the compilation cache
    (`compiling.for_devices`), a choice none has tuned refused, named; over the generation's canonical GPUs
    it is XLA's untuned program, which its file says (`AheadPrograms.tuned`) and a tuning process refuses
    to load (row 8422). A program holding a choice only its GPU makes (`compiling.at_run_time`: a convolution)
    is refused before any compiles (`compiling.CompiledOnDevice`, naming each): no GPU's load would take it.
    With `memory_only` every program compiles read offline (`compiling.read_offline`), refused for none, for
    its memory alone (`Executable.memory`, a convolution's workspace XLA's default where its device's
    compile may pick another): programs no process loads, which a prepare sizes a run by."""
    gpus = (compile_only_gpus(generation, multiprocessors=multiprocessors) if topology is None
            else host_gpus(generation, topology, 1))
    # A node's own topology states its GPUs' kind, whose facts its launches derive from as its run's do
    # (row 13252); a canonical target's stand for any of the generation.
    kind = None if topology is None else host_kind(gpus)
    target = built_target(generation, multiprocessors, device_kind=kind)
    mesh = jax.sharding.Mesh(np.asarray(gpus[:1]), ("devices",))
    placed = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    lowerings = []
    for name, (function, arguments) in programs.items():
        shapes = tuple(jax.ShapeDtypeStruct(argument.shape, argument.dtype, sharding=placed,
                                            weak_type=argument.weak_type)
                       for argument in arguments)

        def lowered(function=function, shapes=shapes, name=name) -> jax.stages.Lowered:
            """The program lowered for the target, afresh at each call (a relowering's, past a spill)."""
            try:
                with lowering_for(generation, multiprocessors, None if topology is None else gpus):
                    return compiled(function, out_shardings=placed).lower(*shapes)
            except Unlowerable as refused:
                raise refused.refusing(name) from refused
        lowerings.append((lowered(), None, lowered))
    # Through Dew's compile point, as a run compiles them, at once (`compiling.compiled_at_once`): a launch
    # whose kernel spills there is derived again at its next config; for a node, tuned or refused.
    at_run = tuple(name for name, (lowered, _, _) in zip(programs, lowerings, strict=True)
                   if compiling.at_run_time(lowered))
    if at_run and not memory_only:
        # Their run compiles them on its GPU, whose choices they would leave to run time here.
        raise compiling.CompiledOnDevice(lowerings[0][0], at_run)
    with (compiling.read_offline() if memory_only else compiling.for_devices() if topology is not None
          else contextlib.nullcontext()):
        tuned = (all(compiling.autotuned(gpus[:1], compiling.overrides(low, opts))
                     for low, opts, _ in lowerings)
                 if lowerings else compiling.autotuned(gpus[:1]))
        try:
            executables = compiling.compiled_at_once(lowerings)
        except compiling.Untuned as untuned:
            raise ValueError("a program is not preparable for this node until a run on its GPU has tuned "
                             f"it, leaving its choices beside the compilation cache: {untuned}") from untuned
    built = {}
    for name, compiled in zip(programs, executables, strict=True):
        try:
            built[name] = Executable.of(compiled)
        except (NotImplementedError, ValueError) as refused:
            raise ValueError(f"program {name!r} cannot be compiled ahead (an array it closed over is a "
                             "constant of its program, which no executable serializes: pass it as an "
                             f"argument): {refused}") from refused
    need = programs_need(gpus[0], [(executable.memory, 0, 0) for executable in built.values()])
    uses = [libraries(executable) for executable in executables]
    left = tuple(name for name, usage in zip(programs, uses, strict=True) if usage.at_run)
    # The runtime's probes beside them, which their load takes in place of compiling (none a memory's build).
    probes, calls = (None, None) if memory_only else probes_built(gpus[:1], uses)
    return AheadPrograms(BuildTarget.built(target, 1, need, device_kind=kind, compiled_on=gpus[0]),
                         built, tuned=tuned, at_run=left, probes=probes, calls=calls)


@contextlib.contextmanager
def handed(ahead: AheadOfTime | None) -> Iterator[None]:
    """Within the block, a run reproduces the step compiled ahead (`ahead`) as its compile made it: the
    kernel launch configs refused are its compiles' alone (`AheadOfTime.refusals`), in a scope of their
    own (`refusals.scope`), whatever this process or its cache refused of other programs, each launch
    derives for the GPU it was compiled for (`AheadOfTime.derived_for`), whatever this GPU's own facts,
    and its window commits in its step's program (`stepping_whole`), its probes held (`holding`).
    Without one, the process's own refusals and facts."""
    if ahead is None:
        yield
        return
    with refusals.scope(), reproducing(ahead.derived_for(gpu_target())), ahead.holding():
        refusals.refuse(ahead.refusals)
        yield


@contextlib.contextmanager
def reproducing(target: GpuTarget) -> Iterator[None]:
    """Within the block, a step is traced and stated as a run handed it reproduces it (`handed`): its launches
    derived for `target`, its window committed in its own program."""
    with assumed(target), stepping_whole():
        yield


_WHOLE: contextvars.ContextVar[bool] = outside_pricing(
    contextvars.ContextVar("stepping_whole", default=False))


def whole_steps() -> bool:
    """Whether a step lowered now commits its window in its own program, never in one of its own beside it
    (`dew.training._candidates.commits_apart`): one compiled ahead or reproduced from one (`handed`), or
    lowered for other GPUs (`dew.training._candidates.lowered_for`), whose saved and reported form is its
    step's one program (row 15740)."""
    return _WHOLE.get()


def stepping_whole() -> contextlib.AbstractContextManager[None]:
    """Within the block, every step commits its window in its own program (`whole_steps`)."""
    return scoped(_WHOLE, value=True)


def target_devices(target: AheadTarget) -> tuple:
    """The compile-only devices the run's mesh is built over: the host's own GPUs where it names their
    `topology` (`host_gpus`), the TPU topology's, which must hold `devices`, or `devices` GPUs of the
    generation at the stated capacity."""
    if target.topology is not None:
        if target.multiprocessors is not None or target.capacity_gib is not None:
            raise ValueError("a host's topology states its GPUs' memory and multiprocessors; set neither "
                             "capacity_gib nor multiprocessors with it")
        return host_gpus(target.generation, target.topology, target.devices, target.share, target.platform)
    if ":" not in target.generation:
        return compile_only_gpus(target.generation, target.devices, target.memory, target.multiprocessors,
                                 target.share, platform=target.platform)
    if target.multiprocessors is not None:
        raise ValueError(f"a TPU topology ({target.generation}) states its own cores; set no "
                         "multiprocessors")
    if target.capacity_gib is not None:
        raise ValueError(f"a TPU topology ({target.generation}) states its own memory; set no capacity")
    devices = compile_only_tpus(target.generation)
    if len(devices) != target.devices:
        raise ValueError(f"the TPU topology {target.generation} holds {len(devices)} devices, not "
                         f"{target.devices}")
    return devices


def compiled_for[LossT, EffectsT](target: AheadTarget, trainer: Trainer[LossT, EffectsT], loader: Loader,
                                  steps: int | None, examples: int | None = None,
                                  resume: Resume = "auto", plan: FitPlan | None = None) -> CompiledAhead:
    """`trainer`, built over this target's devices (`compile_only`), its first step compiled ahead
    (`compile_ahead`) and saved, as what ends the run, over the batch `fit` would start it on
    (`first_step_batch`), at the rung the checkpoint a run resumes under `resume` left it, with its
    evaluations' programs where `plan` is what its `fit` is asked for (`Trainer._fit_plan`). A run whose
    step reads a rollout's batches, which it makes as it trains, is refused. A run that keeps its
    variables on the host (`Layout(host=("variables",))`) compiles each program its step calls into the
    persistent cache its run's startup reads (`prepare_host_step`): many programs, saved to no file
    (row 8380: the configured run reached none of them)."""
    if trainer.rollout is not None:
        raise ValueError("compile_ahead lowers the step over the loader's batches; this run's step reads "
                         "its rollout's, which it makes only as it trains")
    if (target.path is None or target.phases) and target.topology is None and ":" not in target.generation:
        # A canonical target keys another entry than a host's run (`host_gpus`): no run reads it.
        raise ValueError(f"steps compiled ahead for {target.generation} GPUs into the persistent cache are "
                         "keyed as a host's run reads them only over that host's own topology: name it "
                         "(--target.topology $DEW_NODE_TOPOLOGY), or save the step to a "
                         "file (--target.path)")
    if trainer.host_master and (target.path is not None or target.phases):
        raise ValueError("a step that keeps its variables on the host compiles its programs into the "
                         "persistent cache its run reads, whole: name no path and no phases")
    # Refused before its first batch is read and its state traced, where its GPUs state no memory.
    stated_limit(list(trainer.device_mesh.devices.flat))
    # The first batch read where a step is built over it, or the input declared from it: named phases each
    # read their own, and a model that declares its inputs reads none (row 16562).
    first, known = _first_step(trainer, loader, steps, examples, resume)
    if trainer.host_master:
        # Into a cache a device run reads as tuned, as a device step's (below): a program no device run
        # has tuned is counted, its run compiling it on its GPU, never a traceback (row 9693).
        try:
            return CompiledAhead(None, None, startup=prepare_host_step(trainer, first(), known=known))
        except compiling.Untuned as refused:
            # Named as every untuned program is (`program_name`), a host step's VJP results stating no
            # form.
            _log.warning("a host step is not preparable here: %s", str(refused))
            return CompiledAhead(None, None, (program_name(refused.lowered),))
    topology = None if target.topology is None else Path(target.topology).read_bytes()
    if target.path is not None and not target.phases:
        # Over a host's own GPUs (`topology`), as its run compiles it: every tuned choice the GPU kind's
        # runs left beside the compilation cache, all or none (`compiling.for_devices`), so its run takes
        # it. Over a generation's canonical GPUs, XLA's untuned program, read for its plan and its
        # kernels, which its record and its save say and a run compiles in its place (`runnable`).
        with compiling.for_devices() if target.topology is not None else contextlib.nullcontext():
            try:
                ahead = _compiled_ahead(trainer, first(), frontier=target.frontier, plan=plan,
                                        topology=topology, known=known)
            except compiling.CompiledOnDevice as refused:
                raise ValueError(f"this step is compiled on its GPU, not ahead: {refused}") from refused
            except compiling.Untuned as untuned:
                raise ValueError(
                    "this step is not preparable on this host until a run on such a GPU has tuned it, "
                    "leaving its choices beside the compilation cache: run it there once, then compile "
                    f"it ahead again ({untuned})") from untuned
        ahead.save(target.path)
        return CompiledAhead(target.path, ahead)
    # Into the persistent cache the run reads alone: the steps of the phases named, or the first step
    # and each later phase's, as a job's prepare compiles its node's run (`topology`, row 5460), each over
    # the first batch its own reader delivers (`phase_batch`). A phase's step is planned afresh at the split
    # the run was given, as its run plans it at its boundary; the evaluations' programs compile with the
    # first step's.
    from dew.mesh import bound_rules
    from dew.training.phase_passes import phase_of

    with bound_rules(trainer.layout.axis_rules):
        partition = trainer._stream_partition(loader)
    if target.phases:
        phased: Iterable[tuple[int, Batch | None]] = ((phase, phase_batch(loader, partition, phase))
                                                      for phase in target.phases)
    else:
        start, key = phase_of(first()), phase_key(trainer, partition, first())[0]
        phased = ((phase, delivered)
                  for phase, _, delivered in later_phases(trainer, loader, partition, start, key))
    # Each later phase's batch read as its step is compiled, none held past it.
    batches = itertools.chain([] if target.phases else [first()], _delivered(phased))
    ahead, untuned = None, []
    for index, stepped in enumerate(batches):
        first_step = not index and not target.phases
        if not first_step:
            trainer._planned_afresh()
        try:
            # Into a cache a device run reads as tuned: every choice the GPU kind's runs tuned, or none.
            with compiling.for_devices():
                ahead = _compiled_ahead(trainer, stepped, frontier=False, plan=plan if first_step else None,
                                        topology=topology, known=known)
        except compiling.Untuned as refused:
            # Its run compiles it on the device, which tunes it (and the next prepare finds it), or makes
            # the choice a compile without it cannot (`compiling.CompiledOnDevice`).
            _log.warning("a step is not preparable here: %s", str(refused))
            untuned.append(program_name(refused.lowered))
            continue
        _log.info("a step compiled ahead into the cache in %.1f s", ahead.planned_seconds)
    return CompiledAhead(None, ahead, tuple(untuned))


def _delivered(phased: Iterable[tuple[int, Batch | None]]) -> Iterator[Batch]:
    """The batch of each phase of `phased` that delivers one, a phase that delivers none said and passed over:
    it has no step to compile."""
    for phase, delivered in phased:
        if delivered is None:
            _log.warning("data phase %d delivers no batch, so it has no step to compile ahead", phase)
        else:
            yield delivered


def stated_limit(devices: Sequence) -> int | None:
    """The allocator's limit a step compiled ahead for `devices` is planned against: the least their stated
    memory gives (`device_memory`); None for a TPU topology's, which states its own. Compile-only GPUs that
    state none are refused, before anything traces, naming how to state it once."""
    if {device.platform for device in devices} == {"tpu"}:
        return None
    limits = [device_memory(device).get("bytes_limit") for device in devices]
    if None in limits:
        generation = gpu_target(devices[0].device_kind).generation
        raise ValueError(f"the {generation} GPUs this step compiles for state no memory, which every plan "
                         "for them is made against: state it once, with each GPU's memory "
                         "(--target.capacity-gib, compile_only_gpus' memory), or a host's own "
                         "serialized topology (--target.topology), which states its GPUs' own")
    return min(limit for limit in limits if limit is not None)


def first_step_batch[LossT, EffectsT](trainer: Trainer[LossT, EffectsT], loader: Loader, steps: int | None,
                                      examples: int | None = None, resume: Resume = "auto") -> Batch:
    """Read the first batch as fit would, including a relaxed restart and any phase skipped by committed
    tokens (`_first_step`)."""
    return _first_step(trainer, loader, steps, examples, resume)[0]()


def _first_step[LossT, EffectsT](trainer: Trainer[LossT, EffectsT], loader: Loader, steps: int | None,
                                 examples: int | None = None, resume: Resume = "auto"
                                 ) -> tuple[Callable[[], Batch], Resumed]:
    """The first batch as fit would read it, including a relaxed restart and any phase skipped by committed
    tokens, read on first use and once, and the step the run resumes, chosen and admitted here (its rung
    installed, `admit_checkpoint`) for every start traced after it to take (`Trainer._started`'s `known`). The
    objective's input is declared over that batch and its optimizer's horizon set by `steps`; the start that
    builds the step validates its state, under its target (row 16562: validated here too, its state was
    traced twice)."""
    from dew.mesh import bound_rules
    from dew.training._fit import Resumed, committed_place, first_batch, resumed_first
    from dew.training.interval import committed_tokens
    from dew.training.restoring import admit_checkpoint, reset_objective, resuming
    from dew.training.startup import resumed_step

    checkpoints = trainer.checkpoints
    resumed = resumed_step(trainer, resume)
    if resumed is not None and steps is not None and resumed >= steps:
        raise ValueError(f"the run is complete at step {resumed}, its last checkpoint written, so it has no "
                         "step to take")
    reset_objective(trainer)
    if resumed is not None:
        trainer.phase_passes.resumed(admit_checkpoint(trainer, resumed))
    trainer._reading(loader, examples=examples, steps=steps)
    with bound_rules(trainer.layout.axis_rules):
        partition = trainer._stream_partition(loader)

    @functools.cache
    def first() -> Batch:
        with bound_rules(trainer.layout.axis_rules):
            if checkpoints is None or resumed is None:
                return first_batch(loader, partition)
            held, step = checkpoints, resumed

            def placed(position: bytes) -> bytes:
                # Its phases its checkpoint's commits reached ended, as the run's resume ends them.
                return committed_place(loader, partition, position, committed_tokens(held.control(step)))

            return resumed_first(loader, partition, resuming(trainer, step), placed=placed)

    trainer._declare_input(first)
    trainer._horizon(None if steps is None else steps // trainer.accumulation)
    return first, Resumed(resumed)


class CompiledAhead(SystemExit):
    """Raised by a configured run under `compile_ahead` once its first step is compiled and saved
    (`AheadTarget.compiled`), or its later phases' steps compiled into its cache (`AheadTarget.phases`).
    Compiling was the whole run, so uncaught it ends the program with status 0 and no traceback, the
    step's cost logged; `ahead` is the step (the last phase's) and `path` where it was saved, if it was;
    `untuned` the digests (`program_digest`) of the programs no device run has tuned yet, each of a step not
    preparable (`compiling.Untuned`); `startup` what a host step's programs compiled into the cache
    (`prepare_host_step`), its step none."""

    def __init__(self, path: str | None, ahead: AheadOfTime | None, untuned: tuple[str, ...] = (), *,
                 startup: HostStartup | None = None):
        super().__init__(0)
        self.path, self.ahead, self.untuned, self.startup = path, ahead, untuned, startup
        if startup is not None:
            _log.info("a host step's %d programs compiled ahead into the compilation cache in %.1f s (%s)",
                      startup.programs, startup.seconds, startup.by_backend)
            return
        if ahead is None:
            _log.info("no step compiled ahead: none was preparable until a device run has tuned it")
            return
        _log.info("the step compiled ahead for %s %s GPUs holds %s bytes a device at its peak; saved to "
                  "%s", ahead.devices, ahead.generation, ahead.peak_bytes, path or "the compilation cache")
        if ahead.plan is not None:
            probes = record(ahead.plan, "plan")["probes"]
            assert isinstance(probes, list)
            _log.info("planned on them in %.1f s, %d programs compiled, the plan %s", ahead.planned_seconds,
                      len(probes), json.dumps(ahead.plan))


def phase_batch(loader: Loader, partition: DataPartition, phase: int) -> Batch | None:
    """The first batch data phase `phase` of `loader` delivers to `partition`, as its own loader reads it
    (`Loader.phases`) on a reader of its own, apart from the run's stream, which it neither reads nor moves:
    the fields, rows, widths and dtypes that phase's step compiles over, its own where its chain's differ
    from another phase's; marked read in it (`dew.batch.PHASE`), so its step is built at that phase's pass
    count and device steps (`PhasePasses`). Its work is uncounted, as a loader delivers it. None for a phase
    that delivers none, which no step reads. No metadata states a phase's batch whole (its chain fixes some
    fields' shapes, `Loader.fields`, none their dtypes), so it is read."""
    from dew.batch import PHASE, Phase
    from dew.data.dataset import closed

    own = loader.phases[phase] if loader.phases else loader
    stream = own.train(partition)
    try:
        delivered = next(stream, None)
    finally:
        closed(stream)
    return None if delivered is None else {**delivered, PHASE: Phase(phase)}


def phase_key[LossT, EffectsT](trainer: Trainer[LossT, EffectsT], partition: DataPartition, batch: Batch
                               ) -> tuple[Hashable, Batch]:
    """`batch`, a batch as a loader delivers it to `partition` (`phase_batch`), as the loop hands it its
    step (its work counted and its rows marked, `marked`), and the key of the step it runs
    (`PhasePasses.key_of`: the shapes of its device fields, the pass count and device steps of the phase it
    was read in), which the loop compiles it, a step planned off the loop for it is kept (`LaterPlans`) and
    its boundary finds it by, alike."""
    from dew.distributed.batches import batch_signature, split_fields
    from dew.training.distributed import marked

    counted = marked(partition, trainer._counted_batch)(batch)
    return trainer.phase_passes.key_of(counted, batch_signature(split_fields(counted)[0])), counted


def laid_like[LossT, EffectsT](trainer: Trainer[LossT, EffectsT], batch: Batch, phase: int) -> Batch:
    """`batch`, the run's first step's as its loop read it (its work counted, its rows marked), as data phase
    `phase` delivers one of its fields: marked read in it (`dew.batch.PHASE`), so its step is built at that
    phase's pass count and device steps (`PhasePasses`), and holding that phase's rows (`RunShape.rows`, a
    phase each, as its loader states them), each row field's rows the first's taken in turn. Laid out from
    no reader: no source's or step's code runs, so planning a later phase off the loop (`LaterPlans`) waits
    on no read the run may never make. A phase whose reader delivers other fields, widths or dtypes keys
    another step (`phase_key`), which its boundary compiles."""
    from dew.batch import PHASE, Phase

    rows = trainer._shape.rows
    held = next(len(leaf) for name, leaf in batch.items() if name != PHASE and np.ndim(leaf))
    wanted = held if not rows or len(rows) == 1 else rows[phase]

    def resized(leaf):
        return np.resize(leaf, (wanted, *np.shape(leaf)[1:])) if np.ndim(leaf) and len(leaf) == held else leaf

    return {**{name: jax.tree.map(resized, leaf) for name, leaf in batch.items() if name != PHASE},
            PHASE: Phase(phase)}


def _new_step[LossT, EffectsT](trainer: Trainer[LossT, EffectsT], loader: Loader, partition: DataPartition,
                               phase: int, seen: set[Hashable]) -> tuple[Hashable, Batch, Batch] | None:
    """Data phase `phase`'s step where `seen`, the keys of the steps of the phases before it, holds not its
    key (`phase_key`), added there: its key, the first batch its reader delivers (`phase_batch`) and that
    batch counted as the loop hands it, each read and counted once; None for a phase whose step is among
    them or that delivers no batch."""
    delivered = phase_batch(loader, partition, phase)
    if delivered is None:
        return None
    key, counted = phase_key(trainer, partition, delivered)
    if key in seen:
        return None
    seen.add(key)
    return key, delivered, counted


def later_phases[LossT, EffectsT](trainer: Trainer[LossT, EffectsT], loader: Loader, partition: DataPartition,
                                  first: int, key: Hashable) -> Iterator[tuple[int, Hashable, Batch]]:
    """The data phases of `loader` after `first`, the one the run's first step reads, whose steps it has no
    step of yet, each as it is reached, with its key and its first batch as its loader delivers it
    (`_new_step`): those whose step's key (`phase_key`: its batch's shapes, its pass count and device steps)
    neither `key`, the run's first step's, nor a phase before it holds, each by its first phase, a phase of
    the same program and other rows among them; a phase that delivers no batch passed over. Each phase's
    reader is run, its source's and steps' code among it, as the caller of an explicit compile ahead asks
    (`compiled_for`). None for a run whose phases differ in neither pass count nor device steps
    (`PhasePasses.phased`), whose phases of other rows compile at their boundaries."""
    if not trainer.phase_passes.phased:
        return
    seen = {key}
    for phase in range(first + 1, len(loader.phases)):
        if (step := _new_step(trainer, loader, partition, phase, seen)) is not None:
            yield phase, step[0], step[1]


class LaterPlans:
    """The later data phases' steps of a run, each planned and compiled on a thread of this process once the
    run's first step is dispatched, over the run's first batch laid out as that phase delivers one of its
    fields (`laid_like`: its rows, pass count and device steps), so no later phase's reader, nor any source's
    or step's code, runs before the run enters that phase, and over its state's shapes as they stand at an
    update's end, at the split the run was given or the planner's own, its objective a copy at its pass count
    (`PhasePasses.apart`), so the loop's objectives and plan are never touched. Each is the step of its key
    (`phase_key`), planned once, by the first phase of it, which its boundary takes only where the batch it
    reads is of that key (`waited`), a phase of other fields compiling its own there: it holds every
    executable it compiled, those that missed on the devices the running phase holds among them
    (`FitSearch.provisional`), so the boundary's plan, made there against the devices' allocators as they
    stand, finds each candidate's trace (`candidate_for`) and executable (`FitSearch.executables`, the run's
    compiler's) made: the GPUs no longer idle while it compiles. One thread, joined: each phase's at its
    boundary, every phase's as the run ends, however it ends, those not begun then never begun. A phase whose
    plan failed off the loop says so at its boundary, which plans it as it would have. A pooled run, a
    host-master or rollout run, one that tunes its kernels or runs PGLE plans its phases at their
    boundaries."""

    def __init__(self, futures: Mapping[int, Future[Speculated]],
                 stop: threading.Event, pool: concurrent.futures.ThreadPoolExecutor) -> None:
        self.futures, self._stop, self._pool = dict(futures), stop, pool

    @classmethod
    def started[LossT, EffectsT](cls, trainer: Trainer[LossT, EffectsT], phases: int, batch: Batch,
                                 key: Hashable, state: TrainState) -> LaterPlans | None:
        """The thread planning the later of `trainer`'s run's `phases` data phases whose steps are other
        than the step of `batch`, its first as its loop read it, whose key is `key`, over the shapes of
        `state`, the state its first step returned; None where it plans none, as for a run whose phases
        differ in neither pass count nor device steps. A read of one batch whose records mark their own
        phase (`dew.batch.PHASE`) states none of its loader's: its phases are those its pass counts or device
        steps name (`PhasePasses`)."""
        from dew.distributed.batches import batch_signature, split_fields
        from dew.training.phase_passes import phase_of

        passes = trainer.phase_passes
        phases = max(phases, len(passes.counts), len(passes.devices))
        # A loader that marks no phase reads its one phase's batches (row 15192: read off the batch as marked,
        # a one-phase fit over such a loader raised after its first step).
        first = phase_of(batch)
        if (not trainer.phase_passes.phased or first + 1 >= phases or jax.process_count() > 1
                or trainer.host_master or trainer.rollout is not None or trainer.tune_kernels or pgle_runs()
                or state.inner is not None):
            return None
        from dew.training._candidates import _shapes
        from dew.training.compiler import fresh
        from dew.training.startup import submit

        shapes, stop, seen = _shapes(fresh(state)), threading.Event(), {key}

        def planned(phase: int) -> Speculated:
            # `seen` is this one thread's alone, its phases planned in their order.
            if stop.is_set():
                return None
            try:
                laid = laid_like(trainer, batch, phase)
                device = split_fields(laid)[0]
                held = trainer.phase_passes.key_of(laid, batch_signature(device))
            except Exception as unlaid:
                # The first batch laid out as the phase's (`laid_like`) is a guess its own steps may not take
                # (a field the phase alone supplies): it keys no step, so no boundary takes its failure.
                return None, unlaid
            if held in seen:
                return None
            seen.add(held)
            try:
                return held, _phase_plan(trainer, shapes, device, phase)
            except Exception as failed:
                return held, failed

        later = range(first + 1, phases)
        pool = concurrent.futures.ThreadPoolExecutor(1, thread_name_prefix="dew-later-phases")
        try:
            futures = {phase: submit(pool, functools.partial(planned, phase)) for phase in later}
        finally:
            pool.shutdown(wait=False)
        _log.info("planning the steps of data phases %s off the loop", list(later))
        return cls(futures, stop, pool)

    def waited(self, phase: int, key: Hashable) -> Release | None:
        """The plan of data phase `phase`'s step waited for where it is the step of `key` (`phase_key`), the
        one its boundary compiles, so the executables it compiled, which the run's compiler holds
        (`FitSearch.executables`), are there for the boundary's plan: what drops every one of them but those
        the boundary's plan takes, which the boundary calls once it takes one
        (`FitSearch.released_unplanned`). None where the phase's step was planned by an earlier phase of it,
        or is not of `key` (its programs dropped, or its failure: a guess at another step's). A plan of `key`
        that failed raises its failure here, at the boundary that would have planned it: planning it again
        there would fail alike or hide why it failed."""
        future = self.futures.pop(phase, None)
        if future is None:
            return None
        made = future.result()
        if made is None:
            return None
        held, planned = made
        if held != key:
            if not isinstance(planned, BaseException):
                planned(None)
            return None
        if isinstance(planned, BaseException):
            raise planned
        return planned

    def stopped(self) -> None:
        """Every phase's plan waited for as the run ends, one not begun never begun, one that failed said,
        every program a phase the run never reached compiled dropped (`Release`), and the planning thread
        joined, so none outlives the run's fit."""
        self._stop.set()
        for phase, future in self.futures.items():
            if future.cancel():
                continue
            if (made := future.result()) is None:
                continue
            if isinstance(failed := made[1], BaseException):
                _log.warning("planning data phase %d's step off the loop failed: %s", phase, repr(failed))
            else:
                failed(None)
        self.futures.clear()
        self._pool.shutdown(wait=True)


type Release = Callable[[Planned | None], None]

type Speculated = tuple[Hashable | None, Release | Exception] | None
"""A later phase's plan off the loop (`LaterPlans`): its key and what drops its programs, or the failure that
planned it none, the key None where its batch, laid out from the first, keyed no step; None where an earlier
phase of its key planned it or the run stopped first."""
"""What drops every program a later phase's plan off the loop held (`FitSearch.released_unplanned`) but the
plan its boundary took, all of them where none (a phase its run never reached)."""


def _kept(planned: Planned | None) -> None:
    """The release of a phase planned off the loop by nothing: nothing to drop."""


def _phase_plan[LossT, EffectsT](trainer: Trainer[LossT, EffectsT], state: TrainState, batch: Batch,
                                 phase: int) -> Release:
    """A plan of `trainer`'s step of data phase `phase`, at its pass count and device steps, over `state`'s
    shapes and `batch` (`LaterPlans`), on a compiler and objective of its own, its FLOP count waited for here
    (`kept_after`), its executables held by the run's compiler (`FitSearch.executables`), a search's
    none of whose candidates fit the devices off the loop among them, which the boundary judges again."""
    from dew.mesh import FSDP_AXIS
    from dew.training.compiler import StepCompiler
    from dew.training.planning import PlanRefused

    phases = trainer.phase_passes.apart(phase)
    # The links its trace reads, measured, beside the FSDP link the run states, which its search prices by.
    stated = trainer._compiler.stated_links
    links = {**trainer._compiler.links(trainer.device_mesh),
             **({FSDP_AXIS: stated[FSDP_AXIS]} if FSDP_AXIS in stated else {})}
    compiler = StepCompiler(phases.base, links, None, phases,
                            trainer.fit_policy.remat, executables=trainer._compiler._executables,
                            remat_stated=trainer._compiler.remat_stated, run=trainer._compiler.run)
    stepping = dataclasses.replace(trainer._stepping(phases.base, compiler), shape=trainer._afresh_shape())
    try:
        compiler.kept_after(lambda: compiler._plan(stepping, state, batch, None, provisional=True))
    except PlanRefused as refused:
        _log.info("the step of data phase %d fits no plan off the loop; its boundary plans it: %s", phase,
                  str(refused))
    except BaseException:
        # Its search's programs dropped where it raised otherwise, its error the boundary's to plan past.
        if (settle := compiler._provisional()) is not None:
            settle(None)
        raise
    settle = compiler._provisional()
    return _kept if settle is None else settle

def step_batch[LossT, EffectsT](trainer: Trainer[LossT, EffectsT], batch: Batch,
                                 partition: DataPartition | None = None) -> Batch:
    """`batch`, the rows a loader gives this process, its share `partition` of the step's (the mesh's,
    `DataPartition.of`, where None), as `fit` hands it to its step: its work counted
    (`Trainer._counted_batch`), each row marked with its place among the step's records
    (`dew.training.distributed.marked`), its host fields set apart (`split_fields`), and on the examples
    clock whether it closes its update window (`closes_window`). A batch of every row, read whole on
    each process, is `DataPartition()`'s."""
    from dew.data.dataset import DataPartition
    from dew.training._fit import handed
    from dew.training.distributed import marked

    partition = DataPartition.of(trainer.device_mesh) if partition is None else partition
    return handed(marked(partition, trainer._counted_batch)(batch), trainer._shape.examples)


def compile_ahead[LossT, EffectsT](trainer: Trainer[LossT, EffectsT], batch: Batch, *, frontier: bool = False,
                                   fit: FitArguments | None = None, topology: bytes | None = None,
                                   resume: Resume = "auto") -> AheadOfTime:
    """`trainer`'s first step over a batch of `batch`'s shapes, compiled for the compile-only devices its
    mesh is built over, GPUs of one CUDA generation (`compile_only_gpus`) or a TPU topology's
    (`compile_only_tpus`), and never run. The planner `Trainer.compile` uses
    (`Trainer._compiled_plan`) selects and compiles the step once; that executable is serialized, not compiled
    again. Its batch is what `fit` hands to its step (`step_batch`), its fresh state abstract, and
    tracing reads the target's kernel choices (`assumed`). The plan reports every compile and the
    time the search took, and with `frontier` each rung above it that fits at fewer microbatches than
    every plan before it (`FitSearch.above`) and each lighter rung below it its search passed over that fits
    (`lighter`, `FitSearch.below`), compiled and not saved: the plans a run's speed is chosen
    among (the module's docstring). With `fit`, what the run's `Trainer.fit` over `batch` is asked for, its
    evaluations' programs compile with its start's (`started`). The GPUs' memory is the one their
    compile-only devices carry (`compile_only_gpus`' `memory`, a host topology's own), the plan made against
    the allocator's limit derived from it; GPUs that state none are refused before anything traces. The
    GPU it compiles for is the one the mesh's
    compile-only GPUs state, as XLA compiles over them: their generation and multiprocessors
    (`compile_only_gpus`' `multiprocessors`, `built_target`), which the step's launches derive for and it
    records. `topology` is the serialized topology of a host's own GPUs the mesh's devices were read from
    (`host_gpus`), which the saved build names (`BuildTarget.topology`); None for a generation's canonical
    GPUs. Profiling, tuning and rollout require execution and are refused."""
    return _compiled_ahead(trainer, batch, frontier=frontier,
                           plan=None if fit is None else fit_plan(trainer, batch, fit), topology=topology,
                           resume=resume)


def fit_plan[LossT, EffectsT](trainer: Trainer[LossT, EffectsT], dataset: Dataset | Loader | Handed,
                              fit: FitArguments) -> FitPlan:
    """What `trainer.fit(dataset, **fit)` runs (`Trainer._fit_plan`, which states `fit`'s defaults)."""
    trainer._ready()
    return trainer._fit_plan(dataset, ahead=True, **fit)


def _compiled_ahead[LossT, EffectsT](trainer: Trainer[LossT, EffectsT], batch: Batch, *, frontier: bool,
                                     plan: FitPlan | None, topology: bytes | None = None,
                                     known: Resumed | None = None, resume: Resume = "auto") -> AheadOfTime:
    """`compile_ahead`'s step and programs, the evaluations' with `plan`, what the run's `fit` is asked for
    (`Trainer._fit_plan`), over its own data or a configured run's loader (`AheadTarget.compiled`), with its
    planning's seconds by their parts (`AheadOfTime.planned_parts`)."""
    from dew.training.distributed import START_PROGRAM

    def planned() -> tuple[AheadOfTime, Ledger]:
        with Ledger(None) as work, stepping_whole(), modules_held():
            return _planned_ahead(trainer, batch, frontier=frontier, plan=plan, topology=topology,
                                  known=known, resume=resume), work
    ahead, work = trainer._compiler.kept_after(planned)
    parts = {"start": 0.}
    for event in work.programs:
        key = "start" if event.called == START_PROGRAM else event.kind
        parts[key] = parts.get(key, 0.) + event.seconds
    return dataclasses.replace(ahead, planned_parts=parts)


class _Targeted(NamedTuple):
    """What a step compiled ahead is targeted at (`_targeted`): its devices, their generation and the
    allocator limit they state, and the run's start."""

    devices: list
    generation: str
    capacity: int | None
    start: Start
    kind: str | None
    """The kind the step's launches derive from and its build is pinned to: its devices' where they are a
    host's own (`host_kind`), else None, a canonical GPU's standing for any of its generation."""


@contextlib.contextmanager
def _targeted[LossT, EffectsT](trainer: Trainer[LossT, EffectsT], batch: Batch, *, what: str,
                               platforms: tuple[frozenset[str], ...],
                               known: Resumed | None = None, resume: Resume = "auto") -> Iterator[_Targeted]:
    """Select a compile-only target for a step or host companion. Hold the same numerics, phase,
    saved rung, device generation and shardings that a live run uses for verification: the resume `known`
    where its caller chose and admitted it (`_first_step`), its rung installed, else chosen here."""
    if pgle_runs():
        raise ValueError(f"{what} cannot run AutoPGLE on absent GPUs")
    devices = list(trainer.device_mesh.devices.flat)
    generations = {gpu_target(device.device_kind).generation for device in devices}
    found = frozenset(device.platform for device in devices)
    # GPUs of XLA's backend or of Rime's plugin (`is_gpu`), one compiler for all.
    kinds = frozenset("gpu" if is_gpu(platform) else platform for platform in found)
    if kinds not in platforms or len(found) != 1 or len(generations) != 1:
        raise ValueError(f"{what} compiles for the compile-only devices of one generation a trainer's mesh "
                         "is built over (MeshSpec.build(compile_only_gpus(generation, count)), or a TPU "
                         f"topology's, compile_only_tpus(topology)); this mesh holds "
                         f"{sorted({device.device_kind for device in devices})}")
    (generation,) = generations
    on_tpus = found == {"tpu"}
    # The allocator's limit the plan is made against, from the memory the GPUs' devices carry.
    capacity = stated_limit(devices)
    # The GPU XLA compiles for, as its compile-only devices state it.
    # Its kind where the devices are a host's own (`_HOSTS_GPUS`), whose launches derive from that part's
    # facts as its run does (row 13252); a canonical GPU's stands for any of its generation.
    kind = None if on_tpus or not set(devices) <= _HOSTS_GPUS else host_kind(devices)
    stated = None if on_tpus else built_target(generation, devices[0].core_count, capacity, device_kind=kind)
    if trainer.tune_kernels:
        from dew.nn.kernels import tuning_run

        if (
            on_tpus
            or tuning_run.tuning_mode(physical=False, target=stated) != "oracle"
        ):
            raise ValueError(
                f"{what} cannot run kernel tuning on absent GPUs without a compatible nvgpu-lean oracle"
            )
    on = generation if stated is None else stated
    # A canonical target's devices stand for any GPU of the generation; a host's own topology's, for its own.
    portable = not on_tpus and not set(devices) <= _HOSTS_GPUS
    # Each launch's derived config certified on one of the compile-only devices it compiles for
    # (`report.certified`), as a run on that GPU certifies it: the cache it prepares holds that run's.
    certifying = contextlib.nullcontext() if on_tpus else refusals.certifying(devices[0])
    # A library that reads the GPU it is traced for (JAX's cuDNN attention gates, row 5894) reads the
    # target's from the concrete mesh the step traces on (`Trainer._traced_on`); made the process's default
    # device besides, the compile-only GPU changed the program a run on that GPU compiles first, which then
    # refused the step (row 6163). The start is traced within it too, as a run on that GPU traces it: traced
    # before, in a build that sees no GPU, its initializer's launches took the CPU's routes and certified
    # nothing, so the run certified them on its GPU (rows 7322, 8299: five init-shape launches).
    # A host step's start runs on its CPU companion (`Trainer._started`), traced as that run traces it.
    # The trainer's numerics hold over all of it, its start's draw among it, as over a run's (`numbered`).
    from dew.training._fit import Resumed
    from dew.training.distributed import trainer_scope
    from dew.training.restoring import admit_checkpoint, reset_objective, resume_shape
    from dew.training.startup import resumed_step

    if known is None:
        reset_objective(trainer)
        step = resumed_step(trainer, resume)
        if step is not None and trainer.checkpoints is not None:
            trainer.phase_passes.resumed(admit_checkpoint(trainer, step))
        known = Resumed(step)
    with trainer_scope(trainer):
        start = trainer._started(known=known) if trainer.host_master else None
    # Rime's plugin lowers none of XLA's kernel languages.
    rime = not on_tpus and rime_build(devices[0]) is not None
    with trainer_scope(trainer), assumed(on, portable=portable, rime=rime), certifying:
        start = trainer._started(known=known) if start is None else start
        if start.resume is not None and trainer.checkpoints is not None:
            resume_shape(trainer, start)
        # The first step's pass count, the phase its batch was read in (`Trainer`'s `phase_passes`).
        trainer.phase_passes.at(batch)
        with trainer.phase_passes.scoped(trainer, trainer._compiler):
            yield _Targeted(devices, generation, capacity, start, kind)


def _planned_ahead[LossT, EffectsT](trainer: Trainer[LossT, EffectsT], batch: Batch, *, frontier: bool,
                                    plan: FitPlan | None, topology: bytes | None,
                                    known: Resumed | None = None, resume: Resume = "auto") -> AheadOfTime:
    """`_compiled_ahead`'s planning and compile: the step's plan, its programs and their record."""
    if trainer.host_master or trainer.rollout is not None or trainer.lower_for is not None:
        raise ValueError("compile-ahead needs a device-resident step over its loader, with no lower_for")
    began = time.perf_counter()
    try:
        with _targeted(trainer, batch, what="compile_ahead", known=known, resume=resume,
                       platforms=(frozenset({"gpu"}), frozenset({"tpu"}))) as targeted:
            devices, start = targeted.devices, targeted.start
            target = gpu_target()
            # A fresh run's start compiles beside its step's planning, which reads none of it.
            from dew.training.distributed import start_compiling

            begun = None if start.resume is not None or trainer.host_master else start_compiling(
                start.placing, start.initializer, shapes_of(start.key),
                start.abstract, start.shardings, trainer.device_mesh)
            stepped = step_batch(trainer, batch)
            # Its layers' gathers sized over the variables as placed, as a run's own start sizes them; record
            # pre-trace packaging metadata only for this compile-ahead build (row 18880).
            with trainer._compiler.recording_pretrace():
                planned = trainer._compiled_plan(start.abstract, stepped, None, frontier,
                                                 start.placed_variables)
            with attempting(begun):
                starts = started(trainer, start, planned, plan)
    except Unlowerable as refused:
        raise refused.refusing("step") from refused
    built = BuildTarget.built(target, len(devices), None, topology=topology, chips=tpu_chips(devices),
                              device_kind=targeted.kind, compiled_on=devices[0])
    return _packaged(trainer, targeted, planned, starts, built, target, began)


def _packaged[L, E](trainer: Trainer[L, E], targeted: _Targeted, planned: Planned, starts: Started,
                    built: BuildTarget, target: GpuTarget, began: float) -> AheadOfTime:
    """Size and save the same executable inventory. A split window commits inside its step."""
    from dew.distributed.placement import placed_shapes

    devices, generation, capacity, start, _ = targeted
    # The plan's trace has ended. Fingerprint its step and companions under the same measured links.
    with measured_links(trainer.links):
        sampled = _companion_ahead(planned.sampled, planned.options, "a sampled step")
        prepare = _companion_ahead(planned.prepare, planned.options, "a prepare companion")
        fingerprint = _fingerprint(planned.candidate.lowered, planned.options)
    seconds = time.perf_counter() - began
    compiled, taken = planned.executable, trainer._compiled
    assert taken is not None and taken.counted is not None, "a device step's plan counts it (`plan_flops`)"
    memory = compiled_memory(compiled)
    if memory is None:
        raise ValueError(f"XLA states no memory of the step it compiled for {generation}")
    programs = _step_programs(planned, starts, placed_shapes(start.abstract, start.shardings))
    need = programs_need(devices[0], [(compiled_memory(executable), held, built)
                                      for executable, held, built in programs])
    pretrace_info, mesh = trainer._compiler._last_pretrace, trainer.device_mesh
    pretrace_key = None if pretrace_info is None else pretrace_info.key(
        target=target, mesh=mesh, links=trainer._compiler.links(mesh), split=planned.split)
    copies = tuple((tuple(path), jax.numpy.dtype(dtype).name)
                   for path, dtype in sorted(planned.candidate.copies.items()))
    uses = [libraries(executable) for executable, _, _ in programs]
    probes, calls = probes_built(devices, uses)
    return AheadOfTime(
        generation, len(devices), dict(trainer.device_mesh.shape),
        fingerprint, Executable.of(compiled, target=devices), flops=taken.counted.count.result(),
        argument_bytes=memory.argument, output_bytes=memory.output, alias_bytes=memory.alias,
        temp_bytes=memory.temp, code_bytes=memory.generated_code, live_bytes=memory.live, plan=trainer.plan,
        planned_seconds=seconds,
        capacity=capacity, links=dict(trainer.links), target=target,
        built=dataclasses.replace(built, memory=need),
        refusals=refusals.refused_launches(), sampled=sampled, prepare=prepare,
        at_run=any(usage.at_run for usage in uses),
        starts={digest: Executable.of(executable, target=devices)
                for digest, (executable, _) in starts.items()},
        pretrace_key=pretrace_key, copies=copies,
        probes=probes, calls=calls)


def _step_programs(planned: Planned, starts: Started, placed: TrainState
                   ) -> list[tuple[jax.stages.Compiled, int, int]]:
    """Pair each executable with its external held/built bytes via shared `role_memory` (18939, 18942)."""
    from dew.distributed.placement import placed_bytes
    from dew.training.candidate import role_memory

    candidate = planned.candidate
    memory = compiled_memory(planned.executable)
    assert memory is not None
    state_resident = candidate.state_resident or placed_bytes(placed, memory="device")
    unread = _unread(planned.executable, placed, candidate.built)
    resident = memory.argument - candidate.built + candidate.held + unread
    inventory = [
        (executable, *role_memory(role, candidate.held, candidate.built, candidate.prepared_live,
                                  unread=unread, state_resident=state_resident,
                                  prepared_arg=candidate.prepared_arg, simulated=True, placed=True))
        for role, executable in planned.inventory()
    ]
    return [*inventory,
            *((executable, 0 if among is None else max(0, resident - among), 0)
              for executable, among in starts.values())]


def _unread(step: jax.stages.Compiled, placed: TrainState, built: int) -> int:
    """The bytes of the run's placed state (`placed`, each leaf in a device's own memory) the step's
    arguments hold none of: its state as its arguments carry it (its moving and frozen trees,
    `step_program`'s first two), each leaf XLA kept there (a leaf it drops holds no sharding,
    `Compiled.input_shardings`), less its first call's builds (`built`), which the placed state holds none
    of. A frozen leaf no step reads is among them, held by the devices all the same (row 8710's review: a
    need read off the step's arguments left out a leaf the run holds, which its evaluation may read)."""
    from dew.distributed.placement import placed_bytes

    (arguments, _), (shardings, _) = step.in_avals, step.input_shardings
    # Each kept leaf beside its sharding, a dropped one beside None, by the arguments' own structure (a field
    # the state holds none of, its window's, a node of neither).
    read = [jax.ShapeDtypeStruct(aval.shape, aval.dtype, sharding=sharding)
            for tree, laid in zip(arguments[:2], shardings[:2], strict=True)
            for aval, sharding in zip(jax.tree.leaves(tree), jax.tree.structure(tree).flatten_up_to(laid),
                                      strict=True)
            if sharding is not None]
    return max(0, placed_bytes(placed, memory="device") - (placed_bytes(read, memory="device") - built))


def _companion_ahead(companion: Companion | None, options: jax.stages.CompilerOptions | None,
                     label: str) -> AheadProgram | None:
    """Package an admitted companion (`sampled` or `prepare`) alongside the step (row 18939)."""
    if companion is None:
        return None
    if companion.lowered is None:
        raise ValueError(f"{label}'s plan was released before it was compiled ahead")
    return AheadProgram.of(_fingerprint(companion.lowered, options), companion.executable)


def prepare_host_step[LossT, EffectsT](trainer: Trainer[LossT, EffectsT], batch: Batch, *,
                                       known: Resumed | None = None,
                                       resume: Resume = "auto") -> HostStartup:
    """Compile the programs `trainer`'s host step calls (`Layout(host=("variables",))`) for the GPUs its mesh
    is built over (compile-only GPUs of a generation, or a host's own topology's, `host_gpus`), over its
    fresh state's and `batch`'s shapes as its run's startup does (`StepCompiler._compile_host`), its CPU
    companion this process's CPUs: JAX's persistent cache, keyed by what each program lowers to under its
    options and target, then holds each, and the run's startup on those GPUs reads them, compiling none
    (training.md's warm start; row 7908: no file, the shared cache). Its GPU programs are
    compiled for the devices to run (`compiling.for_devices`), each taking the tuned choices a run of the GPU
    left, `compiling.Untuned` where none has and the run tunes. What the pass compiled, by backend
    (`HostStartup`)."""
    if not trainer.host_master:
        raise ValueError("prepare_host_step prepares a step that keeps its variables on the host "
                         "(Layout(host=('variables',))); compile a device step ahead with compile_ahead")
    # For a device to run, as its run compiles them there (`compiling.for_devices`): every option a device's
    # compile takes, so each program keys the persistent cache alike (rows 8372, 8446: compiled as read
    # offline, its programs took no CUB sort mode, which the run's took, and the run missed them).
    with compiling.for_devices(), _targeted(trainer, batch, what="prepare_host_step", known=known,
                                         resume=resume, platforms=(frozenset({"gpu"}),)) as targeted:
        return trainer._compiler.prepared_host(trainer._stepping(), targeted.start.abstract,
                                               step_batch(trainer, batch))


type Started = dict[str, tuple[jax.stages.Compiled, int | None]]
"""The programs a run compiles besides its step (`started`), each by its digest with the bytes of the run's
state among its arguments, None for one run before any state is placed."""


def started[LossT, EffectsT](trainer: Trainer[LossT, EffectsT], start: Start, planned: Planned,
                             plan: FitPlan | None = None) -> Started:
    """Collect the programs for placement, compute copies, counters and evaluation in parallel. A fit uses
    the same builders on real arrays. Each entry states how much resident state it already reads so
    the planner charges only the remainder beside it."""
    from dew.training.distributed import start_compiled
    from dew.training.narrow import handed_in, narrowing

    candidate, programs = planned.candidate, {}
    handed = handed_in(candidate.shardings.compute)
    with compiled_together():
        if candidate.copies or handed is not None:
            variables = jax.tree.map(
                lambda leaf, sharding: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, sharding=sharding),
                start.abstract.variables, start.shardings.variables)
            with _collected(programs, _arguments):
                narrowing(candidate.copies, candidate.shardings.compute, handed)(variables)
        _results_programs(trainer, start, planned, plan, programs)
    if start.resume is None and not trainer.host_master:
        with _collected(programs, lambda executable: None):
            start_compiled(start.placing, start.initializer, shapes_of(start.key),
                           start.abstract, start.shardings, trainer.device_mesh)
    return programs


@contextlib.contextmanager
def _collected(programs: Started, among: Callable[[jax.stages.Compiled], int | None]) -> Iterator[None]:
    """Record every program collected inside the block into `programs` once settled, keeping the minimum
    resident state bytes across overlapping blocks."""
    with collecting() as collected:
        yield

    def record() -> None:
        for digest, executable in collected.items():
            state = among(executable)
            if digest in programs:
                earlier = programs[digest][1]
                state = earlier if state is None else state if earlier is None else min(state, earlier)
            programs[digest] = (executable, state)

    on_compiled_together(record)


def _arguments(executable: jax.stages.Compiled) -> int:
    """The bytes of the run's state among the arguments of a program over the state alone: its arguments',
    as XLA analysed them, those it reads (`compiled_memory`: a program's unread arguments are no part of
    it). A program XLA states no memory of states no need (`programs_need`), whatever this reads."""
    memory = compiled_memory(executable)
    return 0 if memory is None else memory.argument


def _weights_among(evaluated: Variables) -> Callable[[jax.stages.Compiled], int]:
    """The bytes of the run's state among an evaluation program's arguments: where its first argument is the
    weights it scores by (`evaluated`, as the state places them, `Objective._pipeline_weights`: its variables,
    or the average it keeps beside them), each leaf of them it reads (a leaf it drops holds no sharding,
    `Compiled.input_shardings`) that the state holds in a device's own memory; else none. Its batches and
    other arguments are none of the state, nor is an average the run keeps in host memory, which its
    evaluation fetches to the device beside the live variables (`fetched_state`): new bytes there, counted
    beside the state as its batches are (row 8710: an evaluation counted beside the whole state counted the
    weights it holds on the device twice, and refused a GPU it fitted; its review: a fetched average read as
    the state's)."""
    from dew.distributed.placement import placed_bytes

    signature = _signature(evaluated)

    def among(executable: jax.stages.Compiled) -> int:
        (arguments, _), (shardings, _) = executable.in_avals, executable.input_shardings
        if not arguments or _signature(arguments[0]) != signature:
            return 0
        placed = jax.tree.leaves(shardings[0], is_leaf=lambda leaf: leaf is None)
        read = [leaf for leaf, sharding in zip(jax.tree.leaves(evaluated), placed, strict=True)
                if sharding is not None]
        return placed_bytes(read, memory="device")

    return among


def _signature(tree) -> tuple:
    """`tree`'s structure and each leaf's shape and dtype: what an argument and the state's weights share
    where the one is the other."""
    return jax.tree.structure(tree), tuple((tuple(leaf.shape), leaf.dtype)
                                           for leaf in jax.tree.leaves(tree))


def _results_programs[LossT, EffectsT](trainer: Trainer[LossT, EffectsT], start: Start, planned: Planned,
                                       plan: FitPlan | None, programs: Started) -> None:
    """The programs a run's steps run on their results and its state, and with its `fit`'s `plan` its
    evaluations' warming pass over its first state, compiled where the run's own code calls them over
    shapes (`collecting`), joining `programs` by digest (`_collected`): `started`'s last part. A window's
    allocation and a log's copies take the state alone; the programs over a step's results take none of it,
    and an evaluation's take the weights the run holds beside their batches (`_weights_among`)."""
    from dew.distributed.placement import allocated_bytes, placed_shapes
    from dew.state import apart, taken, together
    from dew.training._windows import allocated_window
    from dew.training._written import saved_programs
    from dew.training.interval import book_shapes, booked, bookkeep, copied, latest, streak_of

    candidate, split = planned.candidate, planned.split
    placed = placed_shapes(start.abstract, start.shardings)
    frozen = apart(placed)[1]
    # A sampled step's results hold its summaries (`Committed.inspected`), which its programs read too.
    steps = [planned.executable] + ([] if planned.sampled is None else [planned.sampled.executable])
    if (pending := candidate.new_window(placed)) is not None:
        # Built before the window it builds is: beside the run's state less the window's fresh leaves, which
        # the steady state the need holds keeps (`Candidate.held`) and the builder's own outputs are here,
        # those it takes over from a donor aliasing its buffers (row 8710's review: charged twice).
        fresh = allocated_bytes(taken(placed.window, pending)[0])
        with _collected(programs, lambda executable: _arguments(executable) + fresh):
            allocated_window(pending, candidate.shardings.window, placed.window)
    with _collected(programs, lambda executable: 0):
        for step in steps:
            moving, loss, aux, finite, accepted, committed = compiled_output_shapes(step)
            # As the step runs it: its whole where it is split (`StepCompiler.runner`).
            if split > 1:
                with trainer._traced_on(trainer.device_mesh):
                    loss, aux, finite, accepted, committed = trainer._compiler.whole_program()(
                        [(loss, aux, finite, accepted, committed)] * split)
            book = book_shapes(loss)
            counted = bookkeep(*booked(book, book, loss, finite, committed, aux or {}))
            streak_of(counted)
            if committed is not None and committed.inspected is not None:
                latest((committed.count, committed.inspected), (committed.count, committed.inspected))
            with _collected(programs, _arguments):
                copied(together(moving, frozen))
    returned = together(compiled_output_shapes(planned.executable)[0], frozen)
    with _collected(programs, _arguments):
        if trainer.checkpoints is not None:
            saved_programs(returned)
        returned = dataclasses.replace(returned, compute=None)
        if trainer._staging.stages == 1:
            # One stage's fit unstacks its returned state onto its stored layers (`Trainer.fit`, row 7322).
            returned = trainer._staging.unstacked(returned, consumed=True)
    if plan is not None:
        if plan.after_programs is not None:
            with _collected(programs, _weights_among(trainer.objective._pipeline_weights(returned, None))):
                plan.after_programs(returned)
        with _collected(programs, _weights_among(trainer.objective._pipeline_weights(placed, None))):
            trainer._evaluator().warmed_ahead(plan, placed, start.shardings,
                                              trainer._compiler.links(trainer.device_mesh))
