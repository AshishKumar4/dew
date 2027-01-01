"""What a server holds and what its devices have room for: a pool of pages its rows outgrow, the programs
compiled behind its steps, the rows and pieces a step admits beside a prefill mesh or none, and a server over
several processes; each request drawing what it draws alone."""

import contextlib
import dataclasses
import functools
import threading
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from model_support import decoder, initialized, moved, serving_task
from process_support import compiled_while, run_pool, run_pools
from serving_support import (
    MESHES,
    PROMPTS,
    admission_bytes,
    assert_drawn_alone,
    narrowing,
    paged_rows,
    placed,
    served,
    submitted,
)

from dew.inference import TextGeneration, serving_caches, serving_sizes
from dew.inference.serving import DenseKV, PagedKV, Server
from dew.inference.serving_kernel import AdmittedSize
from dew.nn.kernels import options
from dew.sampling import Sampling
from dew.training import MeshSpec
from dew.training.ahead import stand_in_gpus

GREEDY = Sampling(temperature=0.0)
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
    cache keeps the first process's of: `dew._cache.persist_compilations`). Where one process reads none, as
    one that measures its launches, both trace each program they share, and draw the same. Where one's read
    fails, of kept shapes or of a program, and JAX is asked to raise it, both raise, neither waiting for the
    other's vote (row 19840), but where it starts a server of its own, which raises there (row 19880)."""
    kept = kept_programs(tmp_path)
    first, again, measured = (
        run_pool(mode, tmp_path / f"run{turn}", 2, timeout=300, script=WORKER, devices=2, fsdp_size=4,
                 interleaved=True, environment=kept)
        for turn, mode in enumerate(("pooled_server", "pooled_server", "measured_server")))
    compiled = [report.pop("compiled") for report in again]
    assert all(report["traced"] for report in (*first, *measured))
    assert ([report.pop("traced") for report in again], compiled[0]) == ([0, 0], 0)
    for run in (first, measured):
        assert again == [{name: report[name] for name in again[0]} for report in run]
    # Within less than the four minutes a process waits for a vote its peer never casts.
    unread = run_pool("unread_server", tmp_path / "unread", 2, timeout=150, script=WORKER, devices=2,
                      fsdp_size=4, interleaved=True, environment=kept)
    assert [report["raised"] for report in unread] == [["RuntimeError"] * 2, ["IsADirectoryError"] * 2]
    assert [report["alone"] for report in unread] == [None, "IsADirectoryError"]


# --- the pool's size, and what compiles behind the steps ----------------------------------------------------

@pytest.fixture
def crossover(monkeypatch) -> int:
    """The capacity a server pages its rows by itself from, short enough to serve past."""
    for module in (serving_sizes, serving_caches):
        monkeypatch.setattr(module, "SHARED_PAGES_FROM", 256)
    return 256


def long_rows(slots: int, crossover: int):
    """A greedy task over rows of twice the crossover's capacity, a server of `slots` of them whose caller
    names no cache, one prompt admitted a step, and a request a slot: a prompt a little short of the
    crossover, whose draws reach past every slot's first pages."""
    lone = task(GREEDY, capacity=2 * crossover)
    server = Server.from_task(lone, slots=slots, capacity=2 * crossover, decode_steps=4, admission=1)
    return lone, server, [(str(key + 1) * (crossover - 8), 24) for key in range(slots)]


@pytest.mark.parametrize("repeatable", [False, True])
def test_a_server_pages_long_rows_itself_and_a_repeatable_ones_batches_run_alike(repeatable, crossover):
    """A server whose caller names no cache, over rows past the crossover, pages them itself, its pool every
    page its two rows could come to: each request draws what it draws alone, and prepared for its prompts no
    step compiles, nor over fewer rows as they end among a repeatable server's (row 19702). A repeatable
    server runs each round's requests again by the same steps to the same likelihoods, after a round that
    left its prefixes and after a release (rows 19700 and 19701), its requests reading each other's prefixes
    within a `Server.batch` alone. A stack of recurrent mixers alone, which keeps no keys to page, holds its
    rows whole."""
    # The first pieces read fewer slots than any of the named prompts reaches.
    lone, rounds = task(GREEDY, capacity=1024), [(400, 400), (800, 800)] * (2 if repeatable else 1)
    server = Server.from_task(lone, slots=2, capacity=1024, decode_steps=4, admission=1, chunk=128,
                              cache=PagedKV(prefix_cache=True) if repeatable else None, repeatable=repeatable)
    assert paged_rows(server).count == 32
    server.prepare({length for lengths in rounds for length in lengths})
    steps, drew, ran = [], [], server.programs.run

    def watched(call, variables, resident, carried, **options):
        steps[-1].append((call.placement, call.size))
        return ran(call, variables, resident, carried, **options)

    server.programs.run = watched
    with compiled_while(Server, "step") as compiled:
        for lengths in rounds:
            if len(steps) == 3:
                server.release()
                server.reload(lone.variables)
            steps.append([])
            requests = [(str(key + 1) * length, 24) for key, length in enumerate(lengths)]
            tickets = served(server, requests)
            drew.append([np.asarray(ticket.result().raw_log_probs) for ticket in tickets])
            assert_drawn_alone(tickets, lone, requests)
    assert not server.preempted and not compiled, compiled
    for again in range(2, len(rounds)):
        assert steps[again] == steps[again - 2]
        jax.tree.map(np.testing.assert_array_equal, drew[again], drew[again - 2])
    if not repeatable:
        recurrent = decoder("recurrent").clone(max_seq_len=crossover)
        laid = serving_caches.served_layout(TextGeneration(recurrent, initialized(recurrent)), crossover)
        assert laid is not None and laid.page_size is None
        return
    # One batch of two turns: the second reads the first's pages, as no batch does another's.
    assert not server.prefix_hits
    with server.batch():
        for _ in range(2):
            assert_drawn_alone(served(server, requests), lone, requests)
        server.submit(*requests[0], key=0)
        with pytest.raises(ValueError), server.batch():
            pass
        server.run()
    assert server.prefix_hits


@pytest.mark.usefixtures("unshared")
def test_a_server_stops_its_rows_and_frees_its_weights_while_a_step_compiles_behind_it(crossover):
    """A server whose smaller step still compiles behind the others: rows withdrawn stop at the next step,
    which waits for no step's compile; `Server.release` frees the server's copy of its weights, a compile
    taking their shapes alone; and the server, handed weights again, serves on."""
    import gc
    import weakref

    compiling, released = threading.Event(), threading.Event()
    lone, server, requests = long_rows(2, crossover)
    narrowing(server)

    def held(event: str, seconds: float, **named: object) -> None:
        """Keeps the thread that compiled a step behind the others until the release."""
        if (event == "/jax/core/compile/backend_compile_duration" and "_stepped" in str(named.get("fun_name"))
                and threading.current_thread() is not threading.main_thread()):
            compiling.set()
            released.wait()

    server.variables = jax.tree.map(jnp.copy, server.variables)
    weights = [weakref.ref(leaf) for leaf in jax.tree.leaves(server.variables)]
    jax.monitoring.register_event_duration_secs_listener(held)
    # A step that waited for the compile held here ends once this lets it go, and is seen below.
    overdue = threading.Timer(300, released.set)
    overdue.start()
    try:
        tickets = submitted(server, requests)
        while server.programs.behind is None:
            server.step()
        _, smaller = server.programs.behind
        assert compiling.wait(300)
        for ticket in tickets:
            server.cancel(ticket)
        while server.busy:
            server.step()
        assert not released.is_set() and server.occupancy == 0
        server.release()
        gc.collect()
        alive = [leaf().shape for leaf in weights if leaf() is not None]
    finally:
        overdue.cancel()
        released.set()
        jax.monitoring.unregister_event_duration_listener(held)
    smaller.result()
    assert not alive, alive
    server.reload(lone.variables)
    assert_drawn_alone(served(server, requests[:1]), lone, requests[:1])


@pytest.mark.mesh(devices=3)
@pytest.mark.parametrize("place", ["one device", "groups", "apart"])
def test_preparing_a_server_runs_no_program_and_leaves_its_steps_none_to_compile(place):
    """A server prepared for its prompts, on one device, its rows split over two, or its prompts prefilled on
    two of their own, whose requests come with keys on either device and with a seed, admitted together:
    preparing runs no program (rows 19422, 19695) and hands its compiles no weight, only shapes (row 19583: a
    compile behind the steps kept a prefill mesh's copy past a release), no step compiles, and each request
    draws by its own key."""
    lone = task(GREEDY, capacity=64)
    bound = placed(lone, MESHES["groups"]()) if place == "groups" else lone
    apart = {"prefill_mesh": MeshSpec(fsdp=2).build(jax.devices()[1:3])} if place == "apart" else {}
    server, ran, handed = Server.from_task(bound, slots=4, capacity=64, **apart), [], []

    @contextlib.contextmanager
    def watched(program, *_):
        ran.append(program.called)
        yield

    with contextlib.ExitStack() as stack:
        if apart:
            program, prepared = server.programs.apart.program, server.programs.apart.program.prepared
            stack.callback(setattr, program, "prepared", prepared)
            program.prepared = lambda *given: (handed.append(given), prepared(*given))[1]
        stack.enter_context(options.running(watched))
        server.prepare([len(prompt) for prompt in PROMPTS[:3]])
    assert not ran, ran
    assert bool(handed) == bool(apart)
    assert not [leaf for leaf in jax.tree.leaves(handed) if isinstance(leaf, jax.Array)]
    keys = [*(jax.device_put(jax.random.key(at), jax.devices()[at]) for at in range(2)), 2]
    with compiled_while(Server, "step") as compiled:
        tickets = [server.submit(prompt, 5, key=key) for key, prompt in zip(keys, PROMPTS[:3], strict=True)]
        server.run()
    assert not [name for name in compiled if not apart or "step" in name or "prefill" in name], compiled
    assert_drawn_alone(tickets, lone, [(prompt, 5) for prompt in PROMPTS[:3]])


# --- what its devices have room for -------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class Room:
    """Requests to a server on a device that states less memory than their steps take at once: the server's
    cache and slots, `between`, two admissions, each a count of rows by a width, whose mean bytes the device
    holds, and whether it compiles every program it runs, those an earlier test's compiled let go first."""

    requests: tuple[tuple[str, int], ...]
    between: tuple[tuple[int, int], tuple[int, int]]
    slots: int = 8
    cache: DenseKV | PagedKV = dataclasses.field(default_factory=DenseKV)
    unshared: bool = False


LONG = (("1234567" * 80, 6), *((str(digit) * 40, 9) for digit in range(1, 5)))
BRIEF = (("1234567" * 20, 6), ("89" * 20, 9))
ROOMS = {
    "a long prompt": Room(LONG, ((1, 560), (1, 64))),
    "a long prompt, paged": Room(LONG, ((1, 560), (1, 64)), cache=PagedKV(page_size=64)),
    "below a tile": Room(BRIEF, ((0, 0), (1, 64)), slots=2),
    "below a tile, paged": Room(BRIEF, ((0, 0), (1, 64)), slots=2, cache=PagedKV(page_size=16, pages=64)),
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
    not: no admission passes its room, no step compiles to serve them or to find what does not fit, and every
    request draws what it draws alone."""
    room, lone = ROOMS[name], task(Sampling(), capacity=1024)
    if room.unshared:
        options.release()
    serving = functools.partial(Server.from_task, lone, slots=room.slots, capacity=1024,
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
    assert_drawn_alone(tickets, lone, room.requests)
    ran = sizes_run(server)
    assert all(sum(server.programs.over.placed[size][0]) <= limit for size in ran)
    widest, most = max(size.piece.width for size in ran), max(size.rows for size in ran)
    if " of " in name:
        assert most == room.between[0][0], ran
    else:
        assert widest < room.between[0][1] or widest < 64
        assert most > 1 or "tile" in name


# --- the rules a step's size is settled by ------------------------------------------------------------------
