"""A step lowered for a plan's search (`Candidate`): the state, placement and storage it needs beside its
program, which the search judges and a plan admits (`dew.training.planning.FitSearch`)."""

from __future__ import annotations

import collections
import contextlib
import dataclasses
from collections.abc import Callable, Hashable, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Literal, NamedTuple

import jax
import jax.extend.core as jcore

from dew._records import JSON
from dew.batch import Batch
from dew.distributed.placement import Placement, placed_bytes
from dew.nn.kernels.options import program_key
from dew.nn.kernels.templates import compiling, refusals
from dew.nn.protocols import GATHERED_COPY
from dew.state import Accumulation, TrainState, kept_window
from dew.telemetry.compiles import Costs, called_name, owning
from dew.training.narrow import dict_keys

if TYPE_CHECKING:
    from dew.newton_schulz import JoinedSet
    from dew.training._lowering import KernelReport


class ProbeCosts(Costs):
    """A candidate's backend work, including the certifications carried out on compile threads."""

    def __init__(self):
        super().__init__()
        self.roles: dict[str, Costs] = collections.defaultdict(Costs)
        self.whole = True
        """Whether each program the candidate took was built in this process, by this probe (`compiling`) or
        the one whose executable it took (`Held.whole`)."""

    @contextlib.contextmanager
    def measuring(self):
        with owning() as self.owner, self:
            yield

    def backend_call(self, seconds: float, metadata: Mapping[str, str | int], cache: str | None) -> None:
        super().backend_call(seconds, metadata, cache)
        called = called_name(str(metadata.get("fun_name")))
        role = ("certification" if refusals.is_certification(called) else
                {"step": "step", "committing": "commit"}.get(called, "other"))
        self.roles[role].heard("compiled", seconds, metadata, cache)

    @contextlib.contextmanager
    def compiling(self, programs: int) -> Iterator[None]:
        """A block that compiles `programs`: `whole` holds past it where it heard as many built. JAX's cache
        may hold one, or JAX itself, from an earlier compile of this process, of which it says nothing."""
        built, hits = self._own()
        yield
        built_since, hits_since = self._own()
        self.whole &= hits_since == hits and built_since - built >= programs

    def _own(self) -> tuple[int, int]:
        """The programs built and loaded so far, certifications aside."""
        rows = [row for role, row in list(self.roles.items()) if role != "certification"]
        return sum(row.built for row in rows), sum(row.hits for row in rows)

    def backend(self) -> dict[str, JSON]:
        return {name: {"built": row.built, "hits": row.hits, "misses": row.misses,
                       "seconds": row.elapsed["compiled"], "load_seconds": row.elapsed.get("loaded", 0.)}
                for name, row in self.roles.items()}


class ExecutableKey(NamedTuple):
    """An executable's key among those a run's searches hold (`compiled_key`): its program within this process
    (`program_key`), its options as text and the devices it loads on."""

    program: Hashable
    options: str
    devices: tuple


class Held(NamedTuple):
    """An executable a run's searches hold for each other, and whether this process built the programs of the
    plan it was compiled in (`dew.training.planning.Probe.whole`): a search that takes it hears no compile."""

    executable: jax.stages.Compiled
    whole: bool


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
    joined: tuple[JoinedSet, ...] = ()
    """The Newton-Schulz stacks its updates join, a set each (`dew.newton_schulz.JoinedSet`), which order a
    plan's release and the stacks it joins at a time (`dew.training.planning.Parting`)."""
    head_product: jax.lax.PrecisionLike | None = None
    """The precision of the head's table product, when known and unique."""
    resident: Mapping[Hashable, int] = dataclasses.field(default_factory=dict)
    """Per-device argument bytes already resident, credited towards the compile limit."""
    arguments: Mapping[Hashable, int] = dataclasses.field(default_factory=dict)
    """Total argument bytes including the placed batch, by device."""
    traced: jcore.Jaxpr | None = None
    """Trace supplying named residuals for the forecast, and the residuals its producers offered
    (`keeping.priced_saves`)."""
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
    def freed(self) -> int:
        """What releasing its narrow copies frees beside its batch's preparation (`FitSearch.banked`): their
        own bytes, less what a looped block's gathered copy, cast with them, grows by back at each matrix's
        own master's dtype (`narrow.forward_variables`; none where it grows by more): no copies, none."""
        compute = dict(self.prepared.compute or {}) if self.copies else {}
        gathered = compute.pop(GATHERED_COPY, None)
        if gathered is None:
            return placed_bytes(compute, memory="device")
        masters = {dict_keys(path): leaf.dtype
                   for path, leaf in jax.tree_util.tree_leaves_with_path(self.prepared.variables["params"])}
        widened = jax.tree_util.tree_map_with_path(lambda path, leaf: jax.ShapeDtypeStruct(
            leaf.shape, masters[dict_keys(path)], sharding=leaf.sharding), gathered)
        growth = placed_bytes(widened, memory="device") - placed_bytes(gathered, memory="device")
        return max(0, placed_bytes(compute, memory="device") - growth)

    @property
    def lowered(self) -> jax.stages.Lowered:
        """The program, which a plan's search and its guided compile read before it is released."""
        assert self.program is not None, "a plan's program is released once the plan is admitted"
        return self.program
