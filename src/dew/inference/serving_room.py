"""How much of an admission a server's devices have room for (`dew.inference.serving.Server._sized`): how many
times over they hold the workspace of a program they compiled, what one they did not would take, and the
piece a prompt too long for them is cut to."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, NamedTuple

from dew._devices import device_memory
from dew.inference.serving_kernel import AdmittedSize
from dew.telemetry.room import spare_bytes

if TYPE_CHECKING:
    from jaxlib._jax import Device

type Terms = tuple[int, int, int] | None
"""What a compiled admission holds and places, as the allocator admits it (`dew.telemetry.room.admission`);
None where its compile states none."""


def times_over(devices: Sequence[Device], terms: Terms, ample: float) -> float:
    """How many times over `devices` have room now for what the program of `terms` places, 1 or more where it
    fits: `ample` at most, and where they state no memory or it places nothing."""
    if terms is None:
        return ample
    resident, beside, temporaries = terms
    placed = beside + temporaries
    spare = spare_bytes(devices, [device_memory(device, resident) for device in devices], beside, temporaries)
    if spare is None or (spare >= 0 and not placed):
        return ample
    return max(0.0, min(ample, (placed + spare) / placed)) if placed else 0.0


class Fit(NamedTuple):
    """A compiled admission on every process's devices now: how many `times` over they have room for its
    workspace (`times_over`), the least of any, and the bytes it places (`placed`), the most of any."""

    times: float
    placed: int


def smaller_sizes(size: AdmittedSize, known: Iterable[AdmittedSize]) -> list[AdmittedSize]:
    """The admissions of `known` that `size` is no smaller than in anything, and else alike: it fits nowhere
    one of them does not."""
    return [held for held in known if held[2:] == size[2:] and held.rows <= size.rows
            and all(own <= other for own, other in zip(held.piece, size.piece, strict=True))]


def expected_times(size: AdmittedSize, known: Mapping[AdmittedSize, Fit]) -> float | None:
    """How many times over the devices would have room for an admission of `size`, by those `known`: by what
    each row adds between the two counts of rows nearest its own that its pieces were compiled at; else as its
    workspace grows with its tokens from the one that says most of it. None where none says anything."""
    alike = sorted((held for held in known if held[1:] == size[1:]),
                   key=lambda held: abs(held.rows - size.rows))
    near = alike or sorted(smaller_sizes(size, known), key=lambda held: -held.rows * held.piece.width)
    if not near:
        return None
    first = known[near[0]]
    if len(alike) > 1:
        each = (known[alike[1]].placed - first.placed) / (alike[1].rows - alike[0].rows)
        takes = first.placed + each * (size.rows - alike[0].rows)
    else:
        takes = first.placed * size.rows * size.piece.width / (near[0].rows * near[0].piece.width)
    return first.times * first.placed / takes if takes > 0 else first.times


def next_size(candidates: Sequence[AdmittedSize], known: Mapping[AdmittedSize, Fit]) -> AdmittedSize | None:
    """Which of `candidates`, one step's admission at each count of rows it could take, the most first, to
    run, where it is `known`, or to compile and judge next, where it is not; None where one row is too much.
    The largest known to fit runs, but for a larger one that comes to fit (`expected_times`); none is compiled
    that is no smaller than one known not to; and once one row of a piece is known two are compiled whatever
    is expected of them, as what a row adds, beside the rows that draw, is read from two counts alone."""
    for size in candidates:
        if size in known:
            if known[size].times >= 1:
                return size
            continue
        if any(known[held].times < 1 for held in smaller_sizes(size, known)):
            continue
        counts = [held.rows for held in known if held[1:] == size[1:]]
        expected = expected_times(size, known)
        if size.rows == 1 or (size.rows == 2 and counts == [1]) or (expected is not None and expected >= 1):
            return size
    return None


def cut_piece(ends: Callable[..., int], start: int, end: int, cut: int, spans: Sequence[tuple[int, int]]
              ) -> int:
    """`cut`, the tokens the piece from `start` to `end` is cut to (`shorter`); or where so many end it no
    sooner, a group of `spans` lying across the cut, those before that group, and where there are none those
    of the shortest piece there is. `ends` is its `piece_end`."""
    if end - start <= cut or ends(cut=cut) < end:
        return cut
    return max((first - start for first, _ in spans if start < first <= start + cut
                and ends(cut=first - start) == first), default=ends(cut=1) - start)


def shorter(width: int, least: int, room: float) -> int | None:
    """The tokens a row's next piece is cut and padded to where one padded to `width` passes its devices'
    room, `room` of its workspace: the greatest power of two that fits, the workspace taken to grow with them,
    so a room that moves from step to step comes to a handful of programs; no fewer than `least`, the shortest
    piece there is, and None where it is that one already."""
    if width <= least:
        return None
    return max(least, 1 << (max(1, min(int(width * room), width - 1)).bit_length() - 1))
