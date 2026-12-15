"""The refs a kernel body's count holds by what they are (`emission.emitted`): the barriers a kernel
allocates (a TPU core's DMA semaphores among them), a warpgroup's cp.async groups in flight and the buffers
of data it reads and writes; and what a loop's trips land on those barriers and groups that the count's next
roles read as arriving (`Arrivals`)."""

import dataclasses
from collections.abc import Mapping

import jax
import jax.numpy as jnp
from jax._src import core as jax_core
from jax._src.pallas.mosaic import core as tpu_core
from jax._src.pallas.mosaic_gpu import core as gpu_core
from jax._src.state import types as state_types

from dew.nn import programs
from dew.nn.kernels.templates import transfer_work
from dew.nn.kernels.templates.cost import Chain, Work


@dataclasses.dataclass(frozen=True)
class Barrier:
    """A barrier array a kernel allocates (its own operand or its scope's, `run_scoped`), or a TPU core's DMA
    semaphores, as every warpgroup's count holds it: one allocation however each role's branch or a loop's
    body names it, so what one warpgroup lands on it another's wait reads (`Arrivals`)."""

    allocated: jax_core.Var


@dataclasses.dataclass(frozen=True)
class Groups:
    """The cp.async groups a warpgroup has in flight (`plgpu.copy_gmem_to_smem` with no barrier, an sm80
    walk's), which its next `plgpu.wait_gmem_to_smem` drains: what lands on them kept as a barrier's is
    (`emission._Counting.landing`), so what a walk's trip leaves in flight its next trip's wait reads
    (`Arrivals`). Its warpgroup's own (`role`, its places): another's wait drains none of them."""

    role: tuple


@dataclasses.dataclass(frozen=True)
class Buffer:
    """A buffer a launch takes or makes as the count holds its kernel body's ref to it: its place `at` among
    the body's inputs, so an access of it names it (`emitted.Emitted.touched`) and a copy reading it counts
    its reads as its own (`Work.device_reads`)."""

    at: int


def buffer_of(var: jax_core.Var, at: int) -> Buffer | None:
    """`var` at `at` as a count holds it where it is a ref of data (`Buffer`): a GPU's in device memory,
    a TPU core's in HBM or scalar memory, as its call places it; None for any other (a semaphore's,
    a barrier's, a value)."""
    inner = var.aval.inner_aval if isinstance(var.aval, state_types.AbstractRef) else None
    held = isinstance(inner, jax_core.ShapedArray) and not jnp.issubdtype(inner.dtype, jax.dtypes.extended)
    return Buffer(at) if held else None


def barrier_of(var: jax_core.Var) -> Barrier | None:
    """`var` as a count holds it where it is a barrier array (`Barrier`: a ref of a barrier type), None for
    any other operand."""
    aval = var.aval
    inner = aval.inner_aval if isinstance(aval, state_types.AbstractRef) else None
    if isinstance(inner, jax_core.ShapedArray) and isinstance(
            inner.dtype, gpu_core.BarrierType | gpu_core.ClusterBarrierType | tpu_core.DMASemaphore):
        return Barrier(var)
    return None


def dma_slot(equation, values: list) -> tuple:
    """The semaphore slot a TPU copy's start or its destination's wait names: the semaphores' allocation as
    the count holds it (`Barrier`) or its variable, and its index as its transforms' leaves name it
    (`transfer_work.slot`), so a step's own slot and the one it prefetches are apart, by value where the count
    holds it."""
    _, _, semaphore, _, _ = equation.params["tree"].unflatten(list(range(len(equation.invars))))
    transformed = isinstance(semaphore, state_types.TransformedRef)
    at, transforms = (semaphore.ref, semaphore.transforms) if transformed else (semaphore, ())
    allocation = values[at] if isinstance(values[at], Barrier) else equation.invars[at]
    # An index the count holds concretely by its value (a scan's trip's slot, a prologue's literal one).
    named = [int(values[leaf]) if programs.integral_scalar(values[leaf]) else equation.invars[leaf]
             for leaf in jax.tree.leaves(transforms)]
    return allocation, transfer_work.slot(named)


class Arrivals:
    """What a loop's trips land on each barrier a kernel allocates (`Barrier`) that their count never waits
    on, collected as a count of the kernel's roles runs (`left`); and read as the next count prices a wait
    no landing of its own answers (`arriving`): its paths, each one no other outlasts (`Work.__add__`). What
    lands outside a loop's trip arrives for none, its wait a round trip."""

    def __init__(self):
        self.landed: dict[Barrier | Groups, dict[jax_core.Jaxpr | None, Work]] = {}
        self.waits: set = set()
        self.ready = False

    def left(self, landing: Mapping, loop: jax_core.Jaxpr | None) -> None:
        """Freeze arrivals after the first traversal. Replayed roles read that same snapshot."""
        if not self.ready:
            self.joined({barrier: {loop: Work(chains=(chain,))} for barrier, chain in landing.items()
                         if isinstance(barrier, Barrier | Groups)})

    def joined(self, landed: Mapping) -> None:
        """`landed`'s paths (each barrier's, by the loop whose trips left them) joined with what each loop
        left on its barrier before: each path no other outlasts (`Work.__add__`), as `left` joins one."""
        for barrier, loops in landed.items():
            held = self.landed.setdefault(barrier, {})
            for loop, work in loops.items():
                held[loop] = held[loop] + work if loop in held else work

    def apart(self) -> dict | None:
        """What counts have left (`left`) set aside, so what the next leave is collected from none and
        `rejoined` to it after (a scan's count's own, which its replay joins again, `scan_counts`); None once
        ready, when none leaves any and its waits read what was left."""
        if self.ready:
            return None
        aside, self.landed = self.landed, {}
        return aside

    def rejoined(self, aside: dict | None) -> dict:
        """What counts left since `apart` set `aside` aside, returned, and joined with it (`joined`)."""
        if aside is None:
            return {}
        own, self.landed = self.landed, aside
        self.joined(own)
        return own

    def arriving(self, barrier, loop: jax_core.Jaxpr | None) -> tuple[Chain, ...]:
        """The paths that arrive on `barrier` for a wait within a trip of the loop of body `loop`: what that
        loop's own trips left on it where they left any (its last trip's), else what any loop did (a
        producer's copies, a prologue's fills before a walk that refills none); none where the count took
        none. A walk refilling its slot each trip waited a prologue's fills at every trip's wait, each its
        own copies' or the prologue's in turn: a path through every one of them whole."""
        if not self.ready:
            self.waits.add(barrier)
            return ()
        loops = self.landed.get(barrier)
        if not loops:
            return ()
        if loop is not None and loop in loops:
            return loops[loop].chains
        return sum(loops.values(), Work()).chains
