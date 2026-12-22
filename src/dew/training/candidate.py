"""A step lowered for a plan's search (`Candidate`): the state, placement and storage it needs beside its
program, which the search judges and a plan admits (`dew.training.planning.FitSearch`)."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Hashable, Mapping, Sequence
from typing import TYPE_CHECKING, Literal, NamedTuple

import jax
import jax.extend.core as jcore

from dew.batch import Batch
from dew.distributed.placement import Placement
from dew.nn.kernels.options import program_key
from dew.nn.kernels.templates import compiling
from dew.state import Accumulation, TrainState, kept_window

if TYPE_CHECKING:
    from dew.training._lowering import KernelReport


class ExecutableKey(NamedTuple):
    """An executable's key among those a run's searches hold (`compiled_key`): its program within this process
    (`program_key`), its options as text and the devices it loads on."""

    program: Hashable
    options: str
    devices: tuple


def compiled_key(lowered: jax.stages.Lowered, options: jax.stages.CompilerOptions | None,
                 devices: Sequence) -> ExecutableKey:
    """The key of the executable a plan compiles from `lowered` under `options` for `devices`."""
    return ExecutableKey(program_key(lowered), compiling.option_key(lowered, options), tuple(devices))


ProgramRole = Literal["step", "sampled", "prepare", "commit"]


def is_simulated_pool(mesh) -> bool:
    """Whether `mesh` targets simulated compile-only devices (`STATED_GPUS`) whose allocator snapshot is
    synthesized from executable argument bytes rather than live attached device memory (rows 18939, 19021)."""
    from dew._devices import STATED_GPUS
    from dew.training.memory import local_devices

    return any(device in STATED_GPUS for device in local_devices(mesh))


def role_memory(role: ProgramRole, held: int, built: int, prepared_live: int, *,
                unplaced: int = 0, unread: int = 0, state_resident: int = 0,
                prepared_arg: int = 0, simulated: bool = True, placed: bool = True) -> tuple[int, int]:
    """External `(held, built)` bytes charged to each execution-plan role (rows 18939, 18942, 19021).
    `prepare` takes only the raw batch, so persistent state (`state_resident` on simulated placed pools,
    or `unplaced`) is external and `built` is never subtracted. `step`/`sampled` hold all `split` prepared
    microbatches live: on simulated pools the active microbatch (`prepared_arg`) is already counted in
    `stats.argument`, while attached live allocator stats hold zero prepared outputs yet. `commit` runs
    after releasing the active microbatch, with up to `prepared_live` sibling slots."""
    if role == "prepare":
        return held + unplaced + (state_resident if simulated and placed else 0), 0
    prepared = prepared_live if (simulated or role == "commit") else (prepared_live + prepared_arg)
    return held + unplaced + unread + prepared, built + unplaced


@dataclasses.dataclass(frozen=True)
class Candidate:
    """A lowered step with the state, placement and storage it needs. Admission releases its lowering."""
    micro: Batch
    shapes: object
    copies: dict
    shardings: Placement[TrainState]
    prepared: TrainState
    held: int
    built: int
    """The bytes the step's arguments hold of what `held` charges, as XLA counts them, one allocation's
    rounding short of their charge (`allocated_bytes`): the copies and accumulator its first call builds."""
    program: jax.stages.Lowered | None
    kernels: KernelReport
    sampled: Callable[[], jax.stages.Lowered] | None = None
    """Lower the inspection path, if the run samples it."""
    commit: Callable[[], jax.stages.Lowered] | None = None
    """Lower the optimizer commit if the step pools microbatches in a separate executable."""
    prepare: Callable[[], jax.stages.Lowered] | None = None
    """Lower whole-step `DeviceStep` + admission preparation when `split > 1` (row 18804)."""
    spread: tuple[str, ...] = ()
    """Spread restored on links when reusing a trace."""
    joined: int = 0
    """Bytes of joined Newton-Schulz stacks, used to order grouping trials only."""
    head_product: jax.lax.PrecisionLike | None = None
    """The precision of the head's table product, when known and unique."""
    resident: Mapping[Hashable, int] = dataclasses.field(default_factory=dict)
    """Per-device argument bytes already resident, credited towards the compile limit."""
    arguments: Mapping[Hashable, int] = dataclasses.field(default_factory=dict)
    """Total argument bytes including the placed batch, by device."""
    traced: jcore.Jaxpr | None = None
    """Trace supplying named residuals for the forecast."""
    offered: frozenset[str] = frozenset()
    """The names its trace's producers make only where kept and would have made at a rung keeping them
    (`dew.nn.residuals.offered`): what a walk may price keeping beside its saves (`keeping.unmade`)."""
    share: float = 1.0
    """The share of a microbatch's rows a device holds, its batch's leading leaf as placed."""
    queued: int = 0
    """The part of held reserved for full prefetched batches, independent of split and rung."""
    prepared_live: int = 0
    """Per-device bytes of sibling prepared microbatches held live while a split step executes (row 18942)."""
    prepared_arg: int = 0
    """Per-device bytes of the active prepared microbatch argument (`step_prepared`; row 19021)."""
    state_resident: int = 0
    """Per-device persistent state bytes (`placed_bytes`) shared by compile-only admission and packaging."""
    prepare_signature: tuple[object, object] | None = None
    """Abstract `(micro_aval, admitted_aval)` traced once in `_candidate` when `prepares_apart`."""
    once: frozenset[tuple[str, ...]] = frozenset()
    """The copies one narrowing read reads once (`dew.training.narrow.Reads.once`), whose gradients the
    step takes at them (`dew.training.narrow.at_copies`): its sampled companion takes them alike."""

    def new_window(self, state: TrainState) -> Accumulation | None:
        """Only a fresh or empty, incompatible window needs the planned allocation."""
        pending = self.prepared.window
        return pending if pending is not None and not kept_window(state.window, pending, read=True) else None

    @property
    def lowered(self) -> jax.stages.Lowered:
        """The program, which a plan's search and its guided compile read before it is released."""
        assert self.program is not None, "a plan's program is released once the plan is admitted"
        return self.program
