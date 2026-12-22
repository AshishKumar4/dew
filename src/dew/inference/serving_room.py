"""How much of an admission a server's devices have room for (`dew.inference.serving.Server._sized`): how many
times over they hold the workspace of a program they compiled, what one they did not would take, and the
piece a prompt too long for them is cut to."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence

import jax

from dew._devices import device_memory
from dew.inference.serving_kernel import AdmittedSize
from dew.telemetry.room import spare_bytes

type Terms = tuple[int, int, int] | None
"""What a compiled admission holds and places, as the allocator admits it (`dew.telemetry.room.admission`);
None where its compile states none."""


def times_over(devices: Sequence[jax.Device], terms: Terms, ample: float) -> float:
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


def smaller_sizes(size: AdmittedSize, compiled: Iterable[AdmittedSize]) -> list[AdmittedSize]:
    """The admissions of `compiled` that `size` is no smaller than in anything, and else alike: it fits
    nowhere one of them does not."""
    return [held for held in compiled if held[2:] == size[2:] and held.rows <= size.rows
            and all(own <= other for own, other in zip(held.piece, size.piece, strict=True))]


def nearest_size(size: AdmittedSize, smaller: Sequence[AdmittedSize]) -> AdmittedSize:
    """The one of `smaller` that says most of what `size` takes: of the most rows of its own pieces, else of
    the most tokens."""
    return max(smaller, key=lambda held: (held.piece == size.piece, held.rows * held.piece.width))


def comes_to(size: AdmittedSize, smaller: Sequence[AdmittedSize], terms: Mapping[AdmittedSize, Terms]
             ) -> float:
    """What an admission of `size` places, in what the nearest of `smaller` does (`nearest_size`), by their
    `terms`: grown by what each row added between two programs of its own pieces, or else with its tokens."""
    def placed(held: AdmittedSize) -> int:
        stated = terms[held]
        return 0 if stated is None else stated[1] + stated[2]

    nearest = nearest_size(size, smaller)
    if not placed(nearest):
        return 0.0
    fewer = [held for held in smaller if held.piece == size.piece and held.rows < nearest.rows]
    if nearest.piece == size.piece and fewer:
        before = max(fewer, key=lambda held: held.rows)
        each = (placed(nearest) - placed(before)) / (nearest.rows - before.rows)
        return (placed(nearest) + each * (size.rows - nearest.rows)) / placed(nearest)
    return size.rows * size.piece.width / (nearest.rows * nearest.piece.width)


def cut_piece(ends: Callable[..., int], start: int, end: int, cut: int) -> int:
    """`cut`, the tokens the piece from `start` to `end` is cut to (`shorter`); those of the shortest piece
    there is where so many end it no sooner, a group lying across the cut. `ends` is its `piece_end`."""
    return cut if end - start <= cut or ends(cut=cut) < end else ends(cut=1) - start


def shorter(width: int, least: int, room: float) -> int | None:
    """The tokens a row's next piece is cut and padded to where one padded to `width` passes its devices'
    room, `room` of its workspace: the greatest power of two that fits, the workspace taken to grow with them,
    so a room that moves from step to step comes to a handful of programs; no fewer than `least`, the shortest
    piece there is, and None where it is that one already."""
    if width <= least:
        return None
    return max(least, 1 << (max(1, min(int(width * room), width - 1)).bit_length() - 1))
