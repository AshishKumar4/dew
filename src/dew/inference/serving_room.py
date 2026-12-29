"""How much of an admission a server's devices have room for (`dew.inference.serving.Server._sized`): how many
times over they hold the workspace of a program they compiled, what one they did not would take, the piece a
prompt too long for them is cut to, and which compiled one takes the prompts whose own compiles."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, NamedTuple

from dew._devices import device_memory
from dew.distributed.placement import placed_bytes
from dew.inference.pages import laid
from dew.inference.serving_kernel import AdmittedSize, Piece
from dew.telemetry.instrumentation import compiled_memory
from dew.telemetry.room import admission, available, spare_bytes, stated, unclaimed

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


def least_spare(devices: Sequence[Device]) -> int:
    """The bytes the allocator of each of `devices` has to give (`dew.telemetry.room.available`), the least of
    any; 0 where one states no memory."""
    memory = [device_memory(device) for device in devices]
    if not stated(memory):
        return 0
    return min(available(held, unclaimed(device, held)) for device, held in zip(devices, memory, strict=True))


def _rooms(devices: Sequence[Device], host: int, pool, state) -> list[tuple[int, int, int]]:
    """Each room a server's state lies in, with the bytes `pool` and `state` take of it (`pages_held`'s
    terms): its devices' (what each allocator has to give, the least) and its host's (the device's part of
    the `host` bytes this process may take of it) where its devices state their memory, else its host's
    alone, in which everything lies (a CPU's)."""
    def lying(tree) -> tuple[int, int]:
        """The bytes of `tree` on a device and in its host's memory."""
        near = placed_bytes(tree, memory="device")
        return near, placed_bytes(tree) - near

    host //= len(devices)
    pages, every = lying(pool), lying(state)
    if stated([device_memory(device) for device in devices]):
        return [(least_spare(devices), pages[0], every[0]), (host, pages[1], every[1])]
    return [(host, sum(pages), sum(every))]


def _capacity(devices: Sequence[Device], capacity: int) -> int:
    """The bytes one of `devices` holds in all as stated, whatever its allocator gives now: the least
    allocator limit of any (`bytes_limit`) where they state their memory, else its part of the `capacity`
    bytes this process may hold of its host (a CPU's). What the steps' workspace is sized by, so it is the
    same at every start and in a compile made ahead (`dew._cache.WORKSPACE`), a compiled step's peak
    against what its allocator gives judged where it runs."""
    memory = [device_memory(device) for device in devices]
    if stated(memory):
        return min(held["bytes_limit"] for held in memory)
    return capacity // len(devices)


def steps_room(devices: Sequence[Device], *, host: int, capacity: int, state) -> int:
    """The bytes `devices` hold for a server's steps' temporaries beside its `state` (trees of arrays or of
    placed shapes) where it sizes no pool to them (`pages_held`'s): their stated capacity (`_capacity`) less
    the state that lies in it (`_rooms`' first room's)."""
    _, _, taken = _rooms(devices, host, (), state)[0]
    return _capacity(devices, capacity) - taken


def pages_held(devices: Sequence[Device], most: int, *, host: int, capacity: int, pool,
               state) -> tuple[int, int]:
    """The pages a pool on each of `devices` holds for as long as its server lives: the `most` its rows could
    come to, or as many as fit where that is fewer, by the room each allocator has to give now; and the
    bytes its devices hold for the steps' temporaries beside it, their stated capacity (`_capacity`) less
    the rest of the state and the pool at those pages that lie there (`_rooms`' first room's), the steps'
    workspace (`dew._cache.WORKSPACE`), the same at every start that holds as many. `pool` is the pool laid
    at the most (`laid`), and `state` all a server places beside its weights, the pool among it: trees of
    arrays or of placed shapes. The pool takes two thirds at most of the room that the rest of the state and
    its null page leave, the last third the steps' (row 20318). Devices with no such room for one page, or
    none for the state beside it, are refused."""
    rooms = _rooms(devices, host, pool, state)
    held = most
    for room, whole, taken in rooms:
        page = whole // laid(most)
        left = room - (taken - page * most)
        if page:
            held = min(held, 2 * left // (3 * page))
        if left < 0 or held < 1:
            raise ValueError(f"a server's pool has no room for a page of {page} bytes and the steps over it: "
                             f"of {room} bytes beside the weights, the rest of its state leaves {left}")
    _, whole, taken = rooms[0]
    page = whole // laid(most)
    return held, _capacity(devices, capacity) - (taken - page * most) - page * held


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
    they have room for its workspace (`times_over`), the least of any, and the bytes it places, the most of
    any."""

    times: float
    placed: int | None
    """None for one a compile refused for the devices' memory (`PoolPrograms.refused`), which fits no times
    over and says nothing of what fewer rows place."""


def fits_now(meshes: Sequence[Sequence[Device]], bounded: Sequence[bool],
             terms: Mapping[str, Sequence[Terms] | None], ample: float) -> dict[str, list[Fit]]:
    """What room this process's devices have now for each admission of `terms`, by name, whose programs place
    those on each of `meshes`, none for one of no terms, which its compile refused: one reading of each
    device, at the most any of them holds resident, and `ample` times over on a mesh whose devices state no
    memory (`bounded`)."""
    fits = {name: [Fit(0.0, None) for _ in meshes] if held is None else [] for name, held in terms.items()}
    for mesh, devices in enumerate(meshes):
        there = {name: held[mesh] for name, held in terms.items() if held is not None}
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
            fits[size] = [Fit(min(times for times, _ in there), None if any(
                placed is None for _, placed in there) else int(max(placed for _, placed in there)))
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


def measured(known: Mapping[AdmittedSize, Sequence[Fit]]) -> dict[AdmittedSize, list[tuple[float, int]]]:
    """Those of `known` that say what they place, none a compile refused: how many times over each mesh has
    room for it, and its bytes there."""
    return {size: [(fit.times, fit.placed) for fit in fits if fit.placed is not None]
            for size, fits in known.items() if all(fit.placed is not None for fit in fits)}


def expected_times(size: AdmittedSize, known: Mapping[AdmittedSize, Sequence[Fit]]) -> float | None:
    """How many times over the devices would have room for an admission of `size`, by those `known`, each by
    its fit on every mesh it runs on: by what each row adds there between the two counts of rows nearest its
    own that its pieces were compiled at; else as its workspace grows with its tokens from the one that says
    most of it. None where none says anything (`measured`). Read alike whatever order `known` lists them in,
    as every process compiles what it says."""
    held_to = measured(known)
    alike = sorted((held for held in held_to if held[1:] == size[1:]),
                   key=lambda held: (abs(held.rows - size.rows), held))
    near = alike or sorted(smaller_sizes(size, held_to),
                           key=lambda held: (-held.rows * held.piece.width, held))
    if not near:
        return None
    found = []
    for mesh, (times, placed) in enumerate(held_to[near[0]]):
        if len(alike) > 1:
            each = (held_to[alike[1]][mesh][1] - placed) / (alike[1].rows - alike[0].rows)
            takes = placed + each * (size.rows - alike[0].rows)
        else:
            takes = placed * size.rows * size.piece.width / (near[0].rows * near[0].piece.width)
        found.append(times * placed / takes if takes > 0 else times)
    return min(found)


def next_size(candidates: Sequence[AdmittedSize], known: Mapping[AdmittedSize, Sequence[Fit]]
              ) -> AdmittedSize | None:
    """Which of `candidates`, one step's admission at each count of rows it could take, the most first, to
    run, where it is `known`, or to compile and judge next, where it is not; None where one row is too much.
    The largest known to fit runs, but for a larger one that comes to fit (`expected_times`), and where
    nothing is known the most rows compile first, which run where they fit: a step of fewer compiled to judge
    them by had a cold server's first tokens wait two compiles, one after the other. None is compiled that is
    no smaller than one known not to fit. What a row adds, beside the rows that draw, is read from two counts
    alone, so where one count is known a second is compiled whatever is expected of it: one row after more
    that did not fit, or that a compile refused, two after one."""
    held_to = measured(known)
    for size in candidates:
        if size in known:
            if least_times(known[size]) >= 1:
                return size
            continue
        if passes_room(size, known):
            continue
        alike = [held for held in known if held[1:] == size[1:]]
        said = [held.rows for held in alike if held in held_to]
        # One count that did not fit says of fewer rows only what they take in proportion to it, and one a
        # compile refused nothing.
        unread = bool(alike) and len(said) < 2 and all(
            held.rows > size.rows and least_times(known[held]) < 1 for held in alike)
        expected = expected_times(size, known)
        if size.rows == 1 or (size.rows == 2 and said == [1]) or (
                not unread and (expected is None or expected >= 1)):
            return size
    return None


class Waiting(NamedTuple):
    """The prompt pieces that wait for a step, by what a program takes to prefill them (`stand_in`): the
    `tokens` of the longest; `least`, the most of the shortest that each could be instead; `on`, the piece of
    a program that prefills them and what their prompts hold after them, each piece going on from the last;
    whether each ends its prompt (`ending`); and what they and the rows beside them lose where steps read a
    count of them at a width (`serving_sizes.Padding`), None where a step takes as many as it may."""

    tokens: int
    least: int
    on: Piece
    ending: bool
    lost: Callable[[int, int], float] | None = None

    def lasting(self, size: AdmittedSize) -> AdmittedSize:
        """The admission of `size`'s rows and width that every later piece of their prompts can run in too:
        what a server compiles that has nothing compiled for them (`stand_in`), so their first tokens wait
        for one compile."""
        if self.ending:
            return size
        return size._replace(piece=self.on._replace(width=size.piece.width), alone=False)


class Lacking(NamedTuple):
    """The admission of prompts that wait worth compiling behind the steps (`Programs.fitting`), and the share
    of the running step's time by which it would lose them less (`Waiting.lost`), None where
    the tokens it computes say it (`StepSizes.spared`)."""

    size: AdmittedSize
    share: float | None = None


def stand_in(size: AdmittedSize, waiting: Waiting, compiled: Iterable[AdmittedSize]) -> AdmittedSize | None:
    """Which of `compiled` prefills the pieces `waiting` for the admission of `size` while that compiles, with
    more rows or fewer, and each piece padded to its width or cut to it, the rest a later step's: the one that
    loses them least (`Waiting.lost`), or where nothing says what they lose computes the fewest tokens for
    them, padding among them, in the fewest steps. None where none takes them: each prefills the fields
    it was compiled for, and one a cut goes on in is compiled for pieces that do."""
    def takes(held: AdmittedSize) -> bool:
        piece = size.piece if held.piece.width >= waiting.tokens else waiting.on
        return (held.fields == size.fields and held.counted == size.counted and held.laned == size.laned
                and held.alone <= size.alone
                and held.piece.width >= waiting.least and held.piece.slots >= piece.slots
                and held.piece.continues >= piece.continues)

    def computes(held: AdmittedSize) -> tuple[float, int, AdmittedSize]:
        steps = -(-size.rows // held.rows) * -(-waiting.tokens // held.piece.width)
        if waiting.lost is not None:
            return waiting.lost(held.rows, held.piece.width), steps, held
        return steps * held.rows * held.piece.width, steps, held

    return min(filter(takes, compiled), key=computes, default=None)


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
    goes on by those lent no more than it. Where compiles alone say of it, refusing it for memory, the
    greatest power of two short of what they refused. Where none comes to fit, `least`, the shortest piece
    there is, which a step then judges by its own program; and None where it is that one already."""
    width = size.piece.width
    if width <= least:
        return None
    smaller, held_to = smaller_sizes(size, known), measured(known)
    alike = [held for held in held_to if held.rows == 1 and held[2:] == size[2:]
             and held.piece.continues == size.piece.continues
             and (not size.piece.continues or held.piece.slots <= size.piece.slots)]
    lone = sorted(alike or smaller_sizes(size, held_to),
                  key=lambda held: (held != size, abs(held.piece.width - width), held))

    def fits(cut: int) -> bool:
        if not lone:
            return True
        first, second = lone[0], next((held for held in lone if held.piece.width != lone[0].piece.width),
                                      None)
        for mesh, (times, placed) in enumerate(held_to[first]):
            tokens, near = cut - first.piece.width, placed / first.piece.width
            if second is not None:
                near = (held_to[second][mesh][1] - placed) / (second.piece.width - first.piece.width)
            if placed + near * tokens > times * placed:
                return False
        return True

    passing = min((held.piece.width for held in smaller if least_times(known[held]) < 1), default=width)
    cuts = (1 << power for power in range((min(width, passing) - 1).bit_length() - 1, -1, -1))
    return next((cut for cut in cuts if cut > least and fits(cut)), least)
