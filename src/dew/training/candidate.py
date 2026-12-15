"""A step lowered for a plan's search (`Candidate`): the state, placement and storage it needs beside its
program, which the search judges and a plan admits (`dew.training.planning.FitSearch`)."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Hashable, Mapping
from typing import TYPE_CHECKING

import jax
import jax.extend.core as jcore

from dew.batch import Batch
from dew.distributed.placement import Placement
from dew.state import Accumulation, TrainState, kept_window

if TYPE_CHECKING:
    from dew.training._lowering import KernelReport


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
    spread: tuple[str, ...] = ()
    """Spread restored on links when reusing a trace."""
    joined: int = 0
    """Bytes of joined Newton-Schulz stacks, used to order grouping trials only."""
    head_product: jax.lax.PrecisionLike | None = None
    """The precision of the head's table product, when known and unique."""
    head_templated: bool = False
    """Whether every head its trace scored whole would take the template's gradients tiled (`tiled_start`)."""
    resident: Mapping[Hashable, int] = dataclasses.field(default_factory=dict)
    """Per-device argument bytes already resident, credited towards the compile limit."""
    arguments: Mapping[Hashable, int] = dataclasses.field(default_factory=dict)
    """Total argument bytes including the placed batch, by device."""
    traced: jcore.Jaxpr | None = None
    """Trace supplying named residuals for the forecast."""
    share: float = 1.0
    """The share of a microbatch's rows a device holds, its batch's leading leaf as placed."""
    queued: int = 0
    """The part of held reserved for full prefetched batches, independent of split and rung."""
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
