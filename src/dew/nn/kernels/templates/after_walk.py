"""What a Mosaic GPU program does past its walks: where tiles it scopes after them lie (`scoped`: a scope
of their own, the program's, or over its drained rings' slots)."""

import functools

from jax.experimental.pallas import mosaic_gpu as plgpu

from dew.nn import derivative_kinds, derivatives


def uses_over_rings(family, after_walks: tuple, *, over_rings: bool) -> bool:
    """Whether `after_walks` aliases the ring slots via `over_rings_plan` (row 8800): one decision shared by
    `scoped` and resource accounting."""
    return bool(after_walks) and over_rings and family.stages_over_rings and not family.walks_scoped


def over_rings_plan(streams: dict, after_walks: tuple) -> tuple[tuple, dict, tuple[str, ...]]:
    """The single allocation description for staging `after_walks` over `streams`' ring slots (row 8800):
    `(added, rest, names)` where `added` is `(RefUnion(slots, after_walks), Barrier(readers))` and `rest`
    holds each ring's non-slot refs (its barriers). Shared by `over_rings_scoped` and resource accounting."""
    names = tuple(streams)
    slots = tuple(streams[name]["smem"] for name in names)
    rest = {name: {key: value for key, value in streams[name].items() if key != "smem"} for name in names}
    readers = streams[names[0]]["consumed"].num_arrivals
    return (plgpu.RefUnion(slots, tuple(after_walks)), plgpu.Barrier(num_arrivals=readers)), rest, names


def scoped(family, body, allocations: tuple, streams: dict, after_walks: tuple, *, over_rings: bool):
    """`family.scoped`'s `body` with tiles `after_walks` no walk reads, which `body` takes as `after`:
    `after(fn)` runs `fn(*refs)` of them once a role's walks have ended, in a scope of their own where the
    family scopes its walks apart (`Family.walks_scoped`: the walks' slots reused, as
    `resources.Scope.after` counts them), over its rings' slots where the launch asks it (`over_rings`) and
    the family stages so (`over_rings_scoped`), the program's otherwise."""
    if uses_over_rings(family, after_walks, over_rings=over_rings):
        return over_rings_scoped(family, body, allocations, streams, after_walks)
    if family.walks_scoped:
        # The after-walks scope is the program's own kind (`program_scoped`: collective where its
        # consumers share one).
        def after(fn):
            return family.program_scoped(lambda *refs, streams: fn(*refs), *after_walks, streams=streams)

        return family.program_scoped(functools.partial(body, after=after), *allocations, streams=streams)
    held = len(allocations)

    def program(*refs, streams):
        return body(*refs[:held], streams=streams, after=lambda fn: fn(*refs[held:]))

    return family.program_scoped(program, *allocations, *after_walks, streams=streams)


def over_rings_scoped(family, body, allocations: tuple, streams: dict, after_walks: tuple):
    """`scoped` where the tiles after the walks share the rings' slots (`Family.stages_over_rings`): every
    ring's slots and those tiles one union (`over_rings_plan`), the rings' barriers apart, and `body` given
    `after` and `walked`. The order a tile is written in: a consumer's last product reads its slot
    (mma.sync's loads are its own; a warpgroup MMA's awaited before its accumulator finishes), then it
    arrives at `walked`'s barrier, of as many arrivals as a ring's slot has readers; a tile is written only
    after every consumer's arrival, so after every read of every slot, and no load lands past a
    consumer-fed walk's last step. Each consumer passes `walked` once, before its first write `after`. A
    program of one tile alone: a persistent launch (`Transport.persist`) would prime its next tile's loads
    into the union, which no barrier here orders after the stores' reads of its tiles. This order is the
    union's proof obligation."""
    added, rest, names = over_rings_plan(streams, after_walks)
    held = len(allocations)

    def program(*refs, streams):
        (ring_slots, staged), passed = refs[held], refs[held + 1]
        rings = {name: {**streams[name], "smem": slot} for name, slot in zip(names, ring_slots, strict=True)}

        def walked():
            plgpu.barrier_arrive(passed)
            plgpu.barrier_wait(passed)

        return body(*refs[:held], streams=rings, after=lambda fn: fn(*staged), walked=walked)

    return family.program_scoped(program, *allocations, *added, streams=rest)


class Stepwise(derivative_kinds.Rare):
    """A rare decision one role makes alone at a step (`stepwise`), where a rare verdict
    (`derivative_kinds.Rare`'s) is every role's at once: a role's own order of them is its own, a consumer
    moving its sums at a step its partner keeps them, or after a step it kept them (row 8814)."""


stepwise = derivatives.marked(Stepwise(), lambda decision: decision)
"""A role's own rare decision at a step, marked so (`Stepwise`): a step's move of its sums
(`placed.Tcgen05Placed`'s rescale), which a count of the kernel's work reads as not taken, as a rare
verdict's."""
