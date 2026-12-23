"""How much of an admission a server's devices have room for (`dew.inference.serving.Server._sized`): how many
times over they hold the workspace of a program they compiled, what one they did not would take, and the
piece a prompt too long for them is cut to."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, NamedTuple

from dew._devices import device_memory
from dew.inference.serving_kernel import AdmittedSize
from dew.telemetry.instrumentation import compiled_memory
from dew.telemetry.room import admission, spare_bytes, unclaimed

if TYPE_CHECKING:
    import jax
    from jaxlib._jax import Device

type Terms = tuple[int, int, int] | None
"""What a compiled admission holds and places, as the allocator admits it (`dew.telemetry.room.admission`);
None where its compile states none."""


def times_over(devices: Sequence[Device], memory: Sequence[Mapping[str, int]],
               grows: Sequence[int | None], terms: Terms, ample: float) -> float:
    """How many times over `devices`, whose allocators state `memory` (`dew._devices.device_memory`) and whose
    pools can still take what `grows` says (`dew.telemetry.room.unclaimed`), have room for what the program of
    `terms` places, 1 or more where it fits: `ample` at most, and where it places nothing."""
    if terms is None:
        return ample
    _, beside, temporaries = terms
    placed = beside + temporaries
    spare = spare_bytes(devices, memory, beside, temporaries, grows=grows)
    assert spare is not None, "the devices state their memory"
    if not placed:
        return ample if spare >= 0 else 0.0
    return max(0.0, min(ample, (placed + spare) / placed))


def placed_after(executable: jax.stages.Compiled | None, sent: int) -> Terms:
    """What `executable` places once the room for it is read, `sent` of the bytes it takes among them: those
    each device is sent for the call."""
    stats = None if executable is None else compiled_memory(executable)
    if stats is None:
        return None
    resident, beside, temporaries = admission(stats)
    return max(0, resident - sent), beside + sent, temporaries


class Fit(NamedTuple):
    """A compiled admission on the devices of one mesh it runs on, every process's, now: how many `times` over
    they have room for its workspace (`times_over`), the least of any, and the bytes it places (`placed`), the
    most of any."""

    times: float
    placed: int


def fits_now(meshes: Sequence[Sequence[Device]], bounded: Sequence[bool],
             terms: Mapping[str, Sequence[Terms]], ample: float) -> dict[str, list[Fit]]:
    """What room this process's devices have now for each admission of `terms`, by name, whose programs place
    those on each of `meshes`: one reading of each device, at the most any of them holds resident, and
    `ample` times over on a mesh whose devices state no memory (`bounded`)."""
    fits: dict[str, list[Fit]] = {name: [] for name in terms}
    for mesh, devices in enumerate(meshes):
        there = {name: held[mesh] for name, held in terms.items()}
        resident = max((held[0] for held in there.values() if held is not None), default=0)
        memory = [device_memory(device, resident) for device in devices]
        grows = [unclaimed(device, held) for device, held in zip(devices, memory, strict=True)
                 ] if bounded[mesh] else []
        for name, held in there.items():
            fits[name].append(Fit(times_over(devices, memory, grows, held, ample) if bounded[mesh] else ample,
                                  0 if held is None else sum(held[1:])))
    return fits


def agreed_fits(sizes: Iterable[AdmittedSize], said: Sequence[Mapping[str, Sequence[Sequence[float]]]]
                ) -> dict[AdmittedSize, list[Fit]]:
    """What every process says of each admission of `sizes` that all have compiled (`fits_now`, by its name),
    in one order on each: on every mesh the least room of any, and the most it places."""
    fits: dict[AdmittedSize, list[Fit]] = {}
    for size in sorted(sizes):
        name = repr(size)
        of = [held[name] for held in said if name in held]
        if len(of) == len(said):
            fits[size] = [Fit(min(times for times, _ in there), int(max(placed for _, placed in there)))
                          for there in zip(*of, strict=True)]
    return fits


def smaller_sizes(size: AdmittedSize, known: Iterable[AdmittedSize]) -> list[AdmittedSize]:
    """The admissions of `known` that `size` is no smaller than in anything, and else alike: it fits nowhere
    one of them does not."""
    return [held for held in known if held[2:] == size[2:] and held.rows <= size.rows
            and all(own <= other for own, other in zip(held.piece, size.piece, strict=True))]


def passes_room(size: AdmittedSize, known: Mapping[AdmittedSize, Sequence[Fit]]) -> bool:
    """Whether an admission of `size` is no smaller than one `known` that no device has room for."""
    return any(least_times(known[held]) < 1 for held in smaller_sizes(size, known))


def least_times(fits: Sequence[Fit]) -> float:
    """How many times over an admission fits, on the mesh with the least room for it."""
    return min(fit.times for fit in fits)


def expected_times(size: AdmittedSize, known: Mapping[AdmittedSize, Sequence[Fit]]) -> float | None:
    """How many times over the devices would have room for an admission of `size`, by those `known`, each by
    its fit on every mesh it runs on: by what each row adds there between the two counts of rows nearest its
    own that its pieces were compiled at; else as its workspace grows with its tokens from the one that says
    most of it. None where none says anything. Read alike whatever order `known` lists them in, as every
    process compiles what it says."""
    alike = sorted((held for held in known if held[1:] == size[1:]),
                   key=lambda held: (abs(held.rows - size.rows), held))
    near = alike or sorted(smaller_sizes(size, known),
                           key=lambda held: (-held.rows * held.piece.width, held))
    if not near:
        return None
    times = []
    for mesh, first in enumerate(known[near[0]]):
        if len(alike) > 1:
            each = (known[alike[1]][mesh].placed - first.placed) / (alike[1].rows - alike[0].rows)
            takes = first.placed + each * (size.rows - alike[0].rows)
        else:
            takes = first.placed * size.rows * size.piece.width / (near[0].rows * near[0].piece.width)
        times.append(first.times * first.placed / takes if takes > 0 else first.times)
    return min(times)


def next_size(candidates: Sequence[AdmittedSize], known: Mapping[AdmittedSize, Sequence[Fit]]
              ) -> AdmittedSize | None:
    """Which of `candidates`, one step's admission at each count of rows it could take, the most first, to
    run, where it is `known`, or to compile and judge next, where it is not; None where one row is too much.
    The largest known to fit runs, but for a larger one that comes to fit (`expected_times`); none is compiled
    that is no smaller than one known not to; and once one row of a piece is known two are compiled whatever
    is expected of them, as what a row adds, beside the rows that draw, is read from two counts alone."""
    for size in candidates:
        if size in known:
            if least_times(known[size]) >= 1:
                return size
            continue
        if passes_room(size, known):
            continue
        counts = [held.rows for held in known if held[1:] == size[1:]]
        expected = expected_times(size, known)
        if size.rows == 1 or (size.rows == 2 and counts == [1]) or (expected is not None and expected >= 1):
            return size
    return None


def cut_piece(ends: Callable[..., int], start: int, end: int, cut: int) -> int:
    """`cut`, the tokens the piece from `start` to `end` is cut to (`shorter`), or where so many end it no
    sooner, in a group it goes on past, those of the shortest piece there is. `ends` is its `piece_end`."""
    return cut if end - start <= cut or ends(cut=cut) < end else ends(cut=1) - start


def shorter(size: AdmittedSize, least: int, known: Mapping[AdmittedSize, Sequence[Fit]]) -> int | None:
    """The tokens a row's next piece is cut and padded to where one row of `size` passes the devices' room, by
    what is `known` of rows alone: the greatest power of two that comes to fit on every mesh, so a room that
    moves from step to step comes to a handful of programs. What a mesh places grows with the tokens by what
    two widths say, and in proportion to them where one alone is known: a workspace that is mostly the rows
    that draw, as on a server's own devices beside a prefill mesh, is not cut for in vain, width after width.
    A piece that goes on is lent as many slots as its row holds, so each kind is read by its own, one that
    goes on by those lent no more than it. Where none comes to fit, `least`, the shortest piece there is,
    which a step then judges by its own program; and None where it is that one already."""
    width = size.piece.width
    if width <= least:
        return None
    smaller = smaller_sizes(size, known)
    alike = [held for held in known if held.rows == 1 and held[2:] == size[2:]
             and held.piece.continues == size.piece.continues
             and (not size.piece.continues or held.piece.slots <= size.piece.slots)]
    lone = sorted(alike or smaller, key=lambda held: (held != size, abs(held.piece.width - width), held))
    first, second = lone[0], next((held for held in lone if held.piece.width != lone[0].piece.width), None)

    def fits(cut: int) -> bool:
        for mesh, held in enumerate(known[first]):
            tokens, near = cut - first.piece.width, held.placed / first.piece.width
            if second is not None:
                near = (known[second][mesh].placed - held.placed) / (second.piece.width - first.piece.width)
            if held.placed + near * tokens > held.times * held.placed:
                return False
        return True

    passing = min((held.piece.width for held in smaller if least_times(known[held]) < 1), default=width)
    cuts = (1 << power for power in range((min(width, passing) - 1).bit_length() - 1, -1, -1))
    return next((cut for cut in cuts if cut > least and fits(cut)), least)
