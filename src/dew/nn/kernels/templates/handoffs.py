"""A program's roles and the buffers between them (`Schedule`): its warpgroup roles (`Role`), each its share
of the registers, and the hand-offs between them (`HandOff`: tensor-core signals, tensor-memory accumulators,
shared-memory buffers between compute roles: `Buffers`), whose barriers count the arrivals of the roles that
fill and give back each."""

from __future__ import annotations

import dataclasses
import functools
import itertools
from collections.abc import Callable, Sequence
from typing import Any, Self

from jax import lax, numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.mosaic.gpu.utils import WARPS_IN_WARPGROUP as WARPS
from jax.experimental.pallas import mosaic_gpu as plgpu

from dew.nn.kernels import targets
from dew.nn.kernels.templates import resources, rings, sass, swizzling
from dew.nn.kernels.templates.bodies import MOVED, MOVES, RESIDENT


@dataclasses.dataclass(frozen=True)
class Role:
    """One of a program's roles (`Schedule`): `count` units, warpgroups or (`warp`) warps of the program's
    last warpgroup (`places`), each running the body `Schedule.run` binds to `name` at its index among them;
    `weight` its warpgroups' share of the registers the program's raises divide (`resources.role_registers`),
    a fraction of a consumer's where a role holds fewer, 0 lowering them to setmaxnreg's least (the last
    warpgroup's). Warp roles share their warpgroup, so its least too. `registers` the registers a thread of
    its warpgroups needs where the role states them (a dQ reader's: its block of dQ twice and a step), which
    its program's register move reads (`resources.moves_registers`)."""
    name: str
    count: int = 1
    warp: bool = False
    weight: float = 1
    registers: int | None = None

    @property
    def arrivals(self) -> int:
        """A barrier's arrivals this role makes at it in a turn: one a warpgroup, where a role's threads
        arrive; one, where a warp's copy or a product's commit does."""
        return 1 if self.warp else self.count


Joined = tuple[tuple[Role, int], ...]
"""A program's roles beside its consumers, its producer and its issuer, each with its count
(`Schedule.joined`): the one value its launch sizes its warpgroups and registers by (`Family.kernel`,
`Family.programs`) and its schedule runs (`Family.scheduled`), a body named for each (stated to the two
apart, a warpgroup launched beside no body runs nothing and its hand-offs wait)."""


DQ_READER = Role("dq_reader", weight=0.25)
"""A fused placed walk's dQ reader: a warpgroup (its four warps the tensor memory's four lane quarters)
reading each step's dQ from tensor memory once its products are done, freeing the step's turn for the
issuer's next products and staging it for its role's reducer, so no compute warpgroup waits on dQ's
products (`attention_mosaic_dkv._PlacedDq.read`); its registers a quarter of a compute warpgroup's share."""

REDUCER = Role("reducer", warp=True, weight=0)
"""A launch's reducers: a warp of its last warpgroup a compute role, each issuing the TMA adds its role stages
into a ring for it (`Family.scheduled`'s `reducer`), so no compute role waits on its own adds' reads, nor on
another role's."""


@dataclasses.dataclass(frozen=True)
class HandOff:
    """A buffer between a program's roles (`Schedule`): `shape`, an allocation that states its barriers'
    arrivals (`arrived(produced, released)`, then `scratch(target)` and `opened(*refs)`: tensor-core
    signals, tensor-memory accumulators), filled by the role `producer` and given back by the roles
    `released_by` (none for a signal, which is only filled)."""
    name: str
    shape: Any
    producer: str
    released_by: tuple[str, ...] = ()


@dataclasses.dataclass(frozen=True)
class Slots:
    """A ring of `count` shared-memory buffers of `block` `dtype` one role fills and others give back, its
    barriers' arrivals stated by those roles (`HandOff`, `arrived`): `produced` a turn's fill, `released`
    its give-back; `tensor_core` orders its barriers with the tensor core."""
    count: int
    block: tuple[int, ...]
    dtype: Any
    produced: int = 1
    released: int = 1
    tensor_core: bool = False

    def arrived(self, produced: int, released: int) -> Self:
        """These slots with their arrivals stated (`Schedule.stated`): the ring of its own kind, `Buffers` or
        `PeerBuffers`, which allocate and open it."""
        return dataclasses.replace(self, produced=produced, released=released)


@dataclasses.dataclass(frozen=True)
class Buffers(Slots):
    """A `HandOff`'s shape for values one compute role gives another (Tawa's asynchronous reference: FA4's
    softmax handing its scales to its correction, a GEMM's epilogue its staged tile): `Slots`, a full
    barrier each, which the producing role arrives at once a turn's value is stored, and an empty barrier
    each, which the roles that give the turn back arrive at once they have read it. `tensor_core` orders its
    barriers with the tensor core, the producer's tensor-memory stores before a put committed with it
    (`mosaic_sm100.Signal.published`'s), where the put passes on work in tensor memory too (FA4's factor, its
    step's weights written beside it)."""

    def scratch(self, target: targets.GpuTarget | None = None) -> tuple:
        del target
        return (plgpu.SMEM((self.count, *self.block), self.dtype),
                plgpu.Barrier(num_arrivals=self.produced, num_barriers=self.count,
                              orders_tensor_core=self.tensor_core),
                plgpu.Barrier(num_arrivals=self.released, num_barriers=self.count,
                              orders_tensor_core=self.tensor_core))

    def opened(self, slots, full, empty) -> AsyncRef:
        return AsyncRef(self, slots, full, empty)


@dataclasses.dataclass(frozen=True)
class AsyncRef:
    """Opened buffers (`Buffers.opened`): the producing role stores a turn's value (an array, or a tuple of
    scalars a place each) once the turn `count` before is given back (`put`); a reading role waits for it
    (`get`), reads the buffer it answers, in its threads or by an asynchronous unit (a product, a TMA store:
    `put` fences the stores for them), and gives it back (`release`); past its last put the producer drains
    the give-backs (`drain`). A turn is a counter round the ring (`rings.Turn`), its buffer its remainder."""
    shape: Slots
    slots: Any
    full: Any
    empty: Any

    def turn(self, counter) -> rings.Turn:
        return rings.Turn.of(counter, self.shape.count)

    def put(self, turn: rings.Turn, value) -> None:
        pl.when(turn.counter >= self.shape.count)(lambda: plgpu.barrier_wait(
            self.empty.at[turn.slot], phase=turn.rotation - 1))
        if isinstance(value, tuple):
            # Scalars, one a place of the buffer (a grid index's).
            for place, each in enumerate(value):
                self.slots[turn.slot, place] = each
        else:
            self.slots[turn.slot] = value
        plgpu.commit_smem()
        if self.shape.tensor_core:
            plgpu.commit_tmem()
        plgpu.barrier_arrive(self.full.at[turn.slot])

    def get(self, turn: rings.Turn):
        return _slot_once(self.full, self.slots, turn)

    def release(self, turn: rings.Turn) -> None:
        plgpu.barrier_arrive(self.empty.at[turn.slot])

    def given_back(self, turn: rings.Turn) -> None:
        """The producing role's wait for `turn`'s buffer given back (`release`), where what it does next reads
        what the reading role did before it gave it back (the recurrence's write product onto the sums its
        correction warpgroup rescaled); a later `put` or `drain` waits on that phase done."""
        plgpu.barrier_wait(self.empty.at[turn.slot], phase=turn.rotation)

    def drain(self, turns) -> None:
        """The producing role's wait, past its last of `turns` puts, for the give-backs no later put waited
        for (`rings.drained`), so every empty barrier ends at the phase its waiters saw and a later scope's
        barriers over the same shared memory start clean."""
        rings.drained((self.empty,), turns, self.shape.count)


def _slot_once(barrier, slots, turn: rings.Turn):
    """`turn`'s slot of `slots` once `barrier`'s slot for it completes the turn's phase."""
    plgpu.barrier_wait(barrier.at[turn.slot], phase=turn.rotation)
    return slots.at[turn.slot]


@dataclasses.dataclass(frozen=True)
class PeerBuffers(Slots):
    """Buffers a CTA pair's compute roles fill together for the leader's collective products to read
    (`Slots`' ring of `count` slots of `block` `dtype`): each CTA's producing role writes a part of its
    own CTA's slot and the same part of its peer's (Mosaic GPU's `async_store_smem`, st.async, its bytes
    landing on the peer's barrier: a 2-CTA backward's dS, each CTA's query half of both CTAs' slots).
    A slot's full barrier, its CTA's own, tensor-core ordered so a peer's store arrives at it once a
    warpgroup, completes at both CTAs' `produced` roles' arrivals, each giving one locally and one through
    its peer store (`given`); one role of each CTA then states its slot filled on the leader's barrier
    (`filled`, a leader-tracked cluster barrier), which the leader's issuer waits on before its products read
    both CTAs' slots (`get`); its products' commit gives the slot back on both CTAs at once (`release`, the
    `released` arrivals of the issuing role), so neither CTA rewrites a slot a product still reads."""
    tensor_core: bool = True

    def scratch(self, target: targets.GpuTarget | None = None) -> tuple:
        del target
        # A peer's store is a swizzled tile's (`async_store_smem` stores a tiled, swizzled ref).
        swizzle = swizzling.swizzle_for(self.dtype, self.block[-1])
        return (plgpu.SMEM((self.count, *self.block), self.dtype,
                           transforms=swizzling.swizzle_transforms(self.dtype, swizzle)),
                plgpu.Barrier(num_arrivals=2 * self.produced, num_barriers=self.count,
                              orders_tensor_core=self.tensor_core),
                plgpu.Barrier(num_arrivals=self.released, num_barriers=self.count,
                              orders_tensor_core=self.tensor_core),
                plgpu.ClusterBarrier(collective_axes=(rings.CLUSTER,), num_arrivals=1,
                                     num_barriers=self.count, orders_tensor_core=self.tensor_core,
                                     leader_tracked=True))

    def opened(self, slots, full, empty, ready) -> PeerRef:
        return PeerRef(self, slots, full, empty, ready)


@dataclasses.dataclass(frozen=True)
class PeerRef(AsyncRef):
    """Opened peer buffers (`PeerBuffers.opened`): each CTA's producing roles give a turn their CTA's part
    and their peer's (`given`), one role of each CTA states its slot filled (`filled`), the leader's issuer
    waits for both (`get`) and its products' commit gives the slot back on both CTAs (`release`); past
    their last turn the producing roles drain the give-backs (`drain`)."""
    ready: Any

    def given(self, turn: rings.Turn, own, peer, *, at: tuple = (), peer_index,
              cluster_axis: str = rings.CLUSTER) -> None:
        """`own` into part `at` of this CTA's slot and `peer` into the same part of its peer's (`peer_index`
        along `cluster_axis`), once the turn `count` before is given back (by the leader's commit, on both
        CTAs at once): its own stores fenced for the tensor core and arrived, the peer's landing with their
        bytes on the peer's full barrier."""
        pl.when(turn.counter >= self.shape.count)(lambda: plgpu.barrier_wait(
            self.empty.at[turn.slot], phase=turn.rotation - 1))
        part = self.slots.at[(turn.slot, *at)]
        part[...] = own
        plgpu.commit_smem()
        plgpu.barrier_arrive(self.full.at[turn.slot])
        plgpu.async_store_smem(peer, part, self.full.at[turn.slot], cluster_idx=peer_index,
                               cluster_dim=cluster_axis)

    def filled(self, turn: rings.Turn) -> None:
        """One role of each CTA's statement, on the leader's barrier, that its CTA's slot holds both CTAs'
        parts (its full barrier's phase complete)."""
        _slot_once(self.full, self.slots, turn)
        plgpu.barrier_arrive(self.ready.at[turn.slot])

    def get(self, turn: rings.Turn):
        """The leader's issuer's wait for both CTAs' slots filled (`filled`), its own slot then, which its
        collective products read beside its peer's."""
        return _slot_once(self.ready, self.slots, turn)

    def release(self, turn: rings.Turn) -> None:
        """The leader's issuer's give-back of the slot once the products it issued have read it: their commit,
        arriving on both CTAs' empty barriers."""
        plgpu.tcgen05_commit_arrive(self.empty.at[turn.slot], collective_axis=rings.CLUSTER)


@dataclasses.dataclass(frozen=True)
class Schedule:
    """A program's roles and the buffers between them: warpgroup roles in turn, each its `count` warpgroups
    and register budget raised to its weight's share (`registers`); then one warpgroup at setmaxnreg's least
    holding a weight-0 role or the warp roles (tcgen05 load/product warps, each its `count` warps, `places`).
    A one-role program runs it on every warpgroup, moving no registers. Hand-off barriers count arrivals by
    the roles filling and giving back each (`HandOff`), so no template states an arrival count."""
    roles: tuple[Role, ...]
    handoffs: tuple[HandOff, ...] = ()
    axis: str | None = "wg"
    """The axis a program's warpgroups index along (`kernel`'s); None for a program with none (an sm80
    program's, a TPU core's), whose one role runs at index 0."""
    floor: int | None = None
    """The registers a thread of its lowered warpgroup holds: setmaxnreg's least where None
    (`resources.producer_floor`), a launch's own where its producer's issue loop holds more
    (`Family.roles`)."""

    def __post_init__(self):
        raised = [role for role in self.roles if role.weight]
        lowered = [role for role in self.roles if not role.weight]
        if raised and lowered and not (all(role.warp for role in lowered)
                                        or (len(lowered) == 1 and lowered[0].count == 1)):
            raise ValueError(f"a schedule's last warpgroup holds one role of weight 0 or its warp roles, not "
                             f"{[role.name for role in lowered]}")
        if any(role.warp and role.weight for role in self.roles):
            raise ValueError("a warp role shares its warpgroup's least registers (weight 0)")
        if self.roles[:len(raised)] != tuple(raised):
            raise ValueError("a schedule's raised roles come before its last warpgroup's")

    @property
    def raised(self) -> tuple[Role, ...]:
        return tuple(role for role in self.roles if role.weight)

    def role(self, name: str) -> Role:
        return next(role for role in self.roles if role.name == name)

    def joined(self, role: Role, count: int, *handoffs: HandOff) -> Schedule:
        """The schedule with `count` units of `role` and the `handoffs` it fills or gives back: a warp role
        among its last warpgroup's warp roles; a warpgroup role of a weight after its raised roles, before
        its last warpgroup's, its registers its weight's share of the raise (`registers`). A warpgroup role
        of weight 0 has no warpgroup to join: the last is the lowered one."""
        placed = dataclasses.replace(role, count=count)
        if role.warp:
            if not any(other.warp for other in self.roles):
                raise ValueError(f"{role.name} joins a schedule's warp roles, which {self.roles} holds "
                                 f"none of")
            roles = (*self.roles, placed)
        elif role.weight:
            raised = self.raised
            roles = (*raised, placed, *self.roles[len(raised):])
        else:
            raise ValueError(f"{role.name}, a warpgroup role of weight 0, has no warpgroup of a schedule "
                             f"to join")
        return dataclasses.replace(self, roles=roles, handoffs=(*self.handoffs, *handoffs))

    def warpgroups(self) -> int:
        """The warpgroups a program of this schedule runs (`kernel`'s `warpgroups`)."""
        return sum(role.count for role in self.roles if not role.warp) + any(role.warp for role in self.roles)

    def registers(self, programs: int = 1) -> dict[str, int]:
        """Each role's registers a thread, `programs` programs held by a multiprocessor at once
        (`resources.role_registers`); a warp role's its warpgroup's."""
        weights = tuple(role.weight for role in self.raised for _ in range(role.count))
        budgets = resources.role_registers(weights + (0,) * (len(self.raised) < len(self.roles)), programs,
                                           floor=self.floor)
        held, first = {}, 0
        for role in self.roles:
            held[role.name] = budgets[first] if role.weight else budgets[-1]
            first += role.count if role.weight else 0
        return held

    def stated(self) -> tuple:
        """Each hand-off's shape with its barriers' arrivals stated by its roles (`HandOff`), in turn."""
        return tuple(handoff.shape.arrived(self.role(handoff.producer).arrivals,
                                           sum(self.role(name).arrivals for name in handoff.released_by))
                     for handoff in self.handoffs)

    def scratch(self, target: targets.GpuTarget) -> tuple:
        """Each hand-off's allocations (`stated`), in turn."""
        return tuple(shape.scratch(target) for shape in self.stated())

    def opened(self, refs: Sequence) -> tuple:
        """Each hand-off opened over its scoped `refs` (`scratch`'s), in turn, as `scratch` allocates them:
        each its shape's own opened type (a tensor-core `Signal`, a `Tensor` of accumulators)."""
        return tuple(shape.opened(*(ref if isinstance(ref, tuple) else (ref,)))
                     for shape, ref in zip(self.stated(), refs, strict=True))

    def places(self) -> dict[str, int]:
        """Each warp role's first warp of the last warpgroup: the warp roles in turn, each its `count` warps
        (`run`'s; at most a warpgroup's together)."""
        warp_roles = [role for role in self.roles if role.warp]
        starts = itertools.accumulate((role.count for role in warp_roles), initial=0)
        places = dict(zip((role.name for role in warp_roles), starts, strict=False))
        if sum(role.count for role in warp_roles) > WARPS:
            raise ValueError(f"warp roles of {[role.count for role in warp_roles]} warps hold more than a "
                             f"warpgroup's {WARPS}")
        return places

    def run[R](self, *, exclusive: bool = False, static: str | None = None,
               **bodies: Callable[..., R]) -> R | None:
        """Each role's body by its name, at its index among its role's units: on a schedule of one role,
        `body(index)` on every warpgroup, its index along `axis`, its value returned; otherwise each raised
        role's `body(index)` on its warpgroups raised to its register share at the launch's residency
        (`registers`, `bodies.RESIDENT`), and the last warpgroup's, lowered to the least, its role's
        `body(0)` or each warp role's `body(index)` on each of its warps (`places`, each traced at its own
        index), each body its register instruction first. Each role is a conditional of its own, which can
        spill values held across the producer's register drop, or, `exclusive`, a branch of one switch on
        the warpgroup for bodies forming every value they read within themselves, as a switch commons a
        value both read above their register instructions, spilling it. `static` names a role with a branch
        per warpgroup, selected by its static index alone, none of it carried across the register move."""
        if set(bodies) != {role.name for role in self.roles}:
            raise ValueError(f"a schedule of {[role.name for role in self.roles]} given bodies for "
                             f"{sorted(bodies)}")
        if len(self.roles) == 1:
            role = self.roles[0]
            return bodies[role.name](0 if self.axis is None else lax.axis_index(self.axis))
        wg = lax.axis_index(self.axis)
        programs = RESIDENT.get()
        # The registers its warps launch with in setmaxnreg's steps: two warpgroups' 255 a thread launch at
        # the 248 their consumers' raise asks, which ptxas states as the kernel's count.
        entry = resources.facts().raises().below(resources.entry_registers(self.warpgroups(), programs))
        # Registers move between the roles only where the consumers need more than the program's entry share
        # (`MOVES`): a drop that buys nothing holds the values both sides of it form across it. A program
        # moving none splits nothing, so a split that would not hold refuses none of it.
        moving = MOVES.get()
        budgets = self.registers(programs) if moving else {}
        if moving and (moved_to := MOVED.get()) is not None:
            # The role each count is moved to for: the lowered warpgroup's the producer's, whichever way it
            # moves, and a raised role's the consumers' (`sass.spilled_roles` names a spill's role by it).
            for role in self.roles:
                moved_to.setdefault(budgets[role.name], set()).add(
                    sass.CONSUMERS if role.weight else sass.PRODUCER)

        def moved(name: str) -> None:
            # Each warpgroup moves one way from the share it launches with, to its own budget: setmaxnreg.inc
            # to one at or above it, .dec to one below (PTX ISA 9.7.21.5: an increase below a warp's count is
            # undefined, as is a decrease above it), whichever role holds it: a correction warpgroup's or a dQ
            # reader's fraction of a consumer's share below it, a lowered warpgroup whose warps hold more
            # above it (a fused pair's issuer under cuda13's assembler).
            if moving:
                action = "increase" if budgets[name] >= entry else "decrease"
                plgpu.set_max_registers(budgets[name], action=action)

        branches, bounds, first = [], [], 0
        for role in self.raised:
            def raised(role=role, first=first, index=None):
                moved(role.name)
                # The first role's warpgroups are those below its count, each its own index: no bound and no
                # shift is traced for it (keeps an attention forward's registers spill-free on an H100).
                bodies[role.name]((wg if first == 0 else wg - first) if index is None else index)

            if role.name == static and role.count > 1:
                branches.extend(functools.partial(raised, index=index) for index in range(role.count))
                bounds.extend(range(first + 1, first + role.count + 1))
            else:
                branches.append(raised)
                bounds.append(first + role.count)
            first += role.count
        lowered = [role for role in self.roles if not role.weight]

        def lower():
            moved(lowered[0].name)
            if not lowered[0].warp:
                bodies[lowered[0].name](0)
                return
            places = self.places()

            @plgpu.warp_map
            def _(warp):
                for role in lowered:
                    for index in range(role.count):
                        def each(body=bodies[role.name], index=index) -> None:
                            body(index)

                        pl.when(warp == places[role.name] + index)(each)

        if not exclusive:
            for (start, bound), branch in zip(itertools.pairwise((0, *bounds)), branches, strict=True):
                pl.when(wg < bound if start == 0 else (wg >= start) & (wg < bound))(branch)
            if lowered:
                # Where registers move, the warpgroup read again past the raised roles' bodies: held across
                # them it takes one of the consumers' raised registers, which their budget counts none of
                # (tcgen05's chunked solve at two programs a multiprocessor spilled it). Where none move, the
                # read held (a B300's attention key-value backward spilled its re-read).
                pl.when((lax.axis_index(self.axis) if moving else wg) == first)(lower)
            return None
        index = sum((wg >= bound).astype(jnp.int32) for bound in bounds[:-1])
        if lowered:
            # The lowered role's branch first: Mosaic lowers a switch's first branch twice (once for its
            # results' types), the producer's the cheaper.
            branches.insert(0, lower)
            index = jnp.where(wg >= first, 0, index + 1)
        lax.switch(index, branches)
        return None


def runs_alone(family: str, joined: tuple) -> None:
    """Refuse `joined` roles (`Family.role_schedule`'s) to `family`, whose program runs its own roles alone:
    one warpgroup, or a core, moving no registers between roles."""
    if joined:
        raise ValueError(f"{family} runs its own roles alone, no {[role.name for role, *_ in joined]}")
