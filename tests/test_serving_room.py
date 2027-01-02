"""What a server holds and what its devices have room for: a pool of pages its rows outgrow, the programs
compiled behind its steps, the rows and pieces a step admits beside a prefill mesh or none, and a server over
several processes; each request drawing what it draws alone."""

import dataclasses
import functools
from pathlib import Path

import jax
import pytest
from model_support import moved, serving_task
from process_support import compiled_while, run_pool, run_pools
from serving_support import admission_bytes, assert_drawn_alone, drawn_alone, drew, flow_task, served

from dew.inference import TextGeneration
from dew.inference.serving import DenseKV, PagedKV, Server
from dew.inference.serving_kernel import AdmittedSize
from dew.nn.kernels import options
from dew.sampling import Sampling
from dew.training.ahead import stand_in_gpus

WORKER = Path(__file__).with_name("serving_worker.py")


def task(sampling: Sampling, capacity: int) -> TextGeneration:
    """The serving tests' task over weights moved from where they are drawn, so a draw hangs on the keys it
    reads and not on the token before it alone."""
    lone = serving_task(sampling, capacity=capacity)
    return lone.bind(moved(lone.variables, jax.random.key(1), 0.3))


@pytest.fixture
def unshared() -> None:
    """The process's compiled programs let go, for a test that holds, refuses or counts what its own server
    compiles: every server of a model and shapes in a process runs one program
    (`serving_kernel.decode_programs`), so a test before it in the same process may have compiled them all."""
    options.release()


def sizes_run(server: Server) -> list[AdmittedSize]:
    """The admissions `server`'s steps have run."""
    return [call.size for call in server.programs.calls.values() if call.size is not None]


# --- over several processes, and between meshes -------------------------------------------------------------

@pytest.mark.distributed
@pytest.mark.parametrize("kind", ["interleaved", "paged", "paged, apart, stored"])
def test_a_server_over_a_pool_draws_what_each_request_draws_alone(tmp_path, kind):
    """One server over a mesh that spans two processes, each seating and reading its own groups of rows and
    the pool stepping it together: a round of requests on the second process alone, then one on both with the
    widest on the second, serves every request what one process serving them all draws. Over a dense cache on
    a mesh that takes the processes' devices in turn, and so again once it reloads weights a trainer lays over
    other meshes (row 19632), weights one process alone holds refused on both before either moves one; over a
    hybrid stack's paged cache sharing prompt pages and the recurrent states kept at them, repeatable, its
    rounds one batch and then a batch each; and with its prompts prefilled on a second mesh over the same
    processes, its prefixes kept in a store a second server over the pool reads back on both. An engine, which
    steps one process's kinds, refuses the pooled server (ledger 1423)."""
    paged, apart = kind != "interleaved", "apart" in kind
    flags = {"script": WORKER, "paged": paged or None, "interleaved": not paged or None}
    pool, [single] = run_pools(
        ("pooled_server", tmp_path / "pool", 2, {**flags, "devices": 4 if apart else 2, "fsdp_size": 4,
                                                 "prefill": apart or None, "store": apart or None}),
        ("pooled_server", tmp_path / "single", 1, {**flags, "devices": 1, "fsdp_size": 1}), timeout=300)
    again = {"interleaved": "reloaded", "paged": "anew"}.get(kind, "again")
    for drawn, alone in (("drawn", "drawn"), (again, "drawn" if again == "again" else again)):
        assert {**pool[0][drawn], **pool[1][drawn]} == single[alone], drawn
    assert all(report.get("refused") for report in pool) == (not paged)
    assert [report["engine"] for report in (*pool, single)] == ["refuses it", "refuses it", "takes it"]
    # The last process's second round read its first round's prefix pages and the states kept at them.
    assert (pool[1]["shared"] > 0) == paged
    assert not apart or all(report["shared_again"] > report["shared"] for report in pool)
    # While the last process waits for its store's read (rows 19762, 19768): the first's work.
    assert not apart or [{name: report[name] for name in ("taken", "meanwhile", "refused", "heard")
                          if name in report} for report in pool] == [
        {"taken": True, "meanwhile": True, "refused": True}, {"heard": True}]


def kept_programs(tmp_path):
    return {"JAX_COMPILATION_CACHE_DIR": str(tmp_path / "kept"),
            "JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS": "0",
            "JAX_RAISE_PERSISTENT_CACHE_ERRORS": "true",
            "JAX_AGREE_CACHE_READS_BETWEEN_HOSTS": "true"}


@pytest.mark.distributed
def test_a_restarted_pool_traces_no_program_and_draws_as_before(tmp_path):
    """A server over two processes started again over the cache its first run left: neither process traces one
    of the programs both run, nor one the other ran on its own devices, and each draws what it drew. The
    first compiles none either (a CPU pool's others key an executable by their own devices, which JAX's
    cache keeps the first process's of: `dew._cache.persist_compilations`). Where one process holds none, both
    trace each program they share, and draw the same. Where one's read fails, of kept shapes or of a program,
    and JAX is asked to raise it, both raise, neither waiting for the other's vote (row 19840), but where it
    starts a server of its own, which raises there (row 19880)."""
    kept = kept_programs(tmp_path)
    first, again, bare = (
        run_pool(mode, tmp_path / f"run{turn}", 2, timeout=300, script=WORKER, devices=2, fsdp_size=4,
                 interleaved=True, environment=kept)
        for turn, mode in enumerate(("pooled_server", "pooled_server", "bare_server")))
    compiled = [report.pop("compiled") for report in again]
    assert all(report["traced"] for report in (*first, *bare))
    assert ([report.pop("traced") for report in again], compiled[0]) == ([0, 0], 0)
    for run in (first, bare):
        assert again == [{name: report[name] for name in again[0]} for report in run]
    # Within less than the four minutes a process waits for a vote its peer never casts.
    unread = run_pool("unread_server", tmp_path / "unread", 2, timeout=150, script=WORKER, devices=2,
                      fsdp_size=4, interleaved=True, environment=kept)
    assert [report["raised"] for report in unread] == [["RuntimeError"] * 2, ["IsADirectoryError"] * 2]
    assert [report["alone"] for report in unread] == [None, "IsADirectoryError"]


# --- what it compiles before it serves ----------------------------------------------------------------------

@pytest.mark.parametrize("kind", ["sampled", "biased"], ids=["one forward", "prompts in their own"])
@pytest.mark.usefixtures("unshared")
def test_a_prepared_server_compiles_the_width_it_is_told_and_waits_on_no_other(kind):
    """A server told of prompts of one length compiles admissions of that width alone: of one prompt and a
    burst, and where prompts prefill in a forward of their own of every second count between, one prompt's
    and a burst's again with no row drawing. Prompts that go on from cached pages, and rows preempted from a
    pool they outgrow, whose replays are wider than any prompt, prefill in those, and no step compiles."""
    server = Server.from_task(flow_task(kind), slots=8, capacity=128, cache=PagedKV(page_size=4, pages=56))
    apart = server.sizes.two_forwards
    assert apart == (kind == "biased")
    server.prepare([56])
    ready = {alone: {size.rows for size in server.programs.over.admits if size.alone == alone}
             for alone in (False, True)}
    assert {size.piece.width for size in server.programs.over.admits} == {64}
    if apart:
        assert ready == {False: {1, 2, 8}, True: {1, 8}}
    else:
        assert ready == {False: {1, max(ready[False])}, True: set()}
    system = tuple(1 + at * 5 % 11 for at in range(48))
    opening, *rest = [((*system, *(1 + (at + place) % 11 for place in range(8))), 30) for at in range(8)]
    with compiled_while(Server, "step") as compiled:
        tickets = served(server, [opening])
        tickets += served(server, rest, first=1)
    assert not compiled, compiled
    assert server.prefix_hits and server.preempted
    for key, (ticket, (prompt, budget)) in enumerate(zip(tickets, [opening, *rest], strict=True)):
        assert drew(ticket.result(), budget) == drew(drawn_alone(kind, prompt, budget, key, 56), budget), key


def test_a_server_prepares_one_width_after_another(caplog):
    """A server told of prompts of two widths compiles the narrower one's steps, the decoding step's with
    them, then the wider one's, and logs each round: none holds both, which crashed a B300's server."""
    server = Server.from_task(flow_task("sampled"), slots=4, capacity=128, cache=DenseKV())
    with caplog.at_level("INFO", "dew.inference.serving_programs"):
        server.prepare([100, 56])
    rounds = [{None if size is None else size.piece.width for size in record.args[-1]}
              for record in caplog.records if record.funcName == "prepare"]
    assert rounds == [{None, 64}, {128}]


# --- what its devices have room for -------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class Room:
    """Requests to a server on a device that states less memory than their steps take at once: the server's
    cache and slots, `between`, two admissions, each a count of rows by a width, whose mean bytes the device
    holds, whether it compiles every program it runs, those an earlier test's compiled let go first, and the
    slots of a row."""

    requests: tuple[tuple[str, int], ...]
    between: tuple[tuple[int, int], tuple[int, int]]
    slots: int = 8
    cache: DenseKV | PagedKV = dataclasses.field(default_factory=DenseKV)
    unshared: bool = False
    capacity: int = 1024


LONG = (("1234567" * 80, 6), *((str(digit) * 40, 9) for digit in range(1, 5)))
BRIEF = (("1234567" * 20, 6), ("89" * 20, 9))
OUTGROWING = "1234567" * 8, "89" * 28
ROOMS = {
    "a long prompt": Room(LONG, ((1, 560), (1, 64))),
    "a long prompt, paged": Room(LONG, ((1, 560), (1, 64)), cache=PagedKV(page_size=64)),
    "below a tile": Room(BRIEF, ((0, 0), (1, 64)), slots=2),
    "below a tile, paged": Room(BRIEF, ((0, 0), (1, 64)), slots=2, cache=PagedKV(page_size=16, pages=64)),
    # Two rows outgrow their pool, and the one preempted replays in a step narrower than the widest a replay
    # could take, which has no room (row 21954), or in pieces.
    "a replay": Room(tuple((prompt, 200) for prompt in OUTGROWING), ((1, 384), (1, 256)), slots=2,
                     cache=PagedKV(page_size=64, pages=6, prefix_cache=False), unshared=True, capacity=384),
    "a replay in pieces": Room(tuple((prompt, 420) for prompt in OUTGROWING), ((1, 512), (1, 256)), slots=2,
                               cache=PagedKV(page_size=64, pages=10, prefix_cache=False), unshared=True),
    "two of six": Room(tuple((str(1 + at) * 40, 4) for at in range(6)), ((2, 40), (4, 40)), slots=6),
    # Its room is judged by a step of two rows, which then serves the last eight (row 20157: whose keys'
    # program compiled as it first ran).
    "16 of 24": Room(tuple((str(1 + at % 9) * 40, 4) for at in range(24)), ((16, 40), (24, 40)), slots=24,
                     unshared=True),
}


@pytest.mark.parametrize("name", ROOMS)
def test_a_server_admits_what_its_devices_have_room_for(name):
    """On a device with room for less than its prompts' step takes, a server prepared for them prefills a
    prompt too long for it in the pieces it has room for, below the 64 tokens a prompt is padded to and down
    to a token (row 19425), and as many short ones together as fit, whether its slots are a power of two or
    not: no admission passes its room, no step compiles to serve them, to replay one preempted or to find
    what does not fit, and every request draws what it draws alone."""
    room = ROOMS[name]
    lone = task(Sampling(), capacity=room.capacity)
    if room.unshared:
        options.release()
    serving = functools.partial(Server.from_task, lone, slots=room.slots, capacity=room.capacity,
                                admission=room.slots, cache=room.cache)
    roomy = serving()
    limit = (admission_bytes(roomy, 1, 64) - 1 if "tile" in name
             else sum(admission_bytes(roomy, *each) for each in room.between) // 2)
    with stand_in_gpus(jax.devices()[:1], limit, share=1.0):
        server = serving()
        server.prepare({len(prompt) for prompt, _ in room.requests})
        with compiled_while(Server, "step") as compiled:
            tickets = served(server, room.requests)
    assert not compiled, compiled
    assert bool(server.preempted) == ("replay" in name)
    assert_drawn_alone(tickets, lone, room.requests)
    ran = sizes_run(server)
    assert all(sum(server.programs.over.placed[size][0]) <= limit for size in ran)
    widest, most = max(size.piece.width for size in ran), max(size.rows for size in ran)
    if " of " in name:
        assert most == room.between[0][0], ran
    else:
        assert widest < room.between[0][1] or widest < 64
        assert most > 1 or "tile" in name
