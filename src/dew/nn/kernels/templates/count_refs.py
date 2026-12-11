"""The refs a kernel body's count holds by what they are (`emission.emitted`): the barriers a kernel
allocates, a warpgroup's cp.async groups in flight and the buffers of data it reads and writes; and what a
loop's trips land on those barriers and groups that the count's next roles read as arriving (`Arrivals`)."""

import dataclasses
from collections.abc import Mapping

import jax
import jax.numpy as jnp
from jax._src import core as jax_core
from jax._src.pallas.mosaic_gpu import core as gpu_core
from jax._src.state import types as state_types

from dew.nn.kernels.templates.cost import Chain, Work


@dataclasses.dataclass(frozen=True)
class Barrier:
    """A barrier array a kernel allocates (its own operand or its scope's, `run_scoped`), as every
    warpgroup's count holds it: one allocation however each role's branch names it, so what one warpgroup
    lands on it another's wait reads (`Arrivals`)."""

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
            inner.dtype, gpu_core.BarrierType | gpu_core.ClusterBarrierType):
        return Barrier(var)
    return None


class Arrivals:
    """What a loop's trips land on each barrier a kernel allocates (`Barrier`) that their count never waits
    on, collected as a count of the kernel's roles runs (`left`); and read as the next count prices a wait
    no landing of its own answers (`arriving`): its paths, each one no other outlasts (`Work.__add__`). What
    lands outside a loop's trip arrives for none, its wait a round trip."""

    def __init__(self):
        self.landed: dict[tuple[Barrier | Groups, jax_core.Jaxpr | None], tuple[Chain, ...]] = {}
        self.arrived: dict[tuple[Barrier | Groups, jax_core.Jaxpr | None], tuple[Chain, ...]] = {}

    def left(self, landing: Mapping, loop: jax_core.Jaxpr | None) -> None:
        """Collect what a trip of the loop of body `loop` left unwaited (`landing`)."""
        for barrier, chain in landing.items():
            if isinstance(barrier, Barrier | Groups):
                held = Work(chains=self.landed.get((barrier, loop), ()))
                self.landed[(barrier, loop)] = (held + Work(chains=(chain,))).chains

    def collected(self) -> bool:
        """Take what the count left as what arrives on each barrier; whether anything does."""
        self.arrived = dict(self.landed)
        return bool(self.arrived)

    def arriving(self, barrier, loop: jax_core.Jaxpr | None) -> tuple[Chain, ...]:
        """The paths that arrive on `barrier` for a wait within a trip of the loop of body `loop`: what that
        loop's own trips left on it where they left any (its last trip's), else what any loop did (a
        producer's copies, a prologue's fills before a walk that refills none); none where the count took
        none. A walk refilling its slot each trip waited a prologue's fills at every trip's wait, each its
        own copies' or the prologue's in turn: a path through every one of them whole."""
        own = self.arrived.get((barrier, loop), ()) if loop is not None else ()
        if own:
            return own
        return sum((Work(chains=chains) for (held, _), chains in self.arrived.items() if held == barrier),
                   Work()).chains
