"""What a server holds and what its devices have room for: a pool of pages its rows outgrow, the programs
compiled behind its steps, the rows and pieces a step admits beside a prefill mesh or none, and a server over
several processes; each request drawing what it draws alone."""

import contextlib
import dataclasses
import functools
import itertools
import json
import math
import threading
import time
import types
from collections.abc import Callable, Iterable, Iterator, Mapping
from pathlib import Path
from typing import ClassVar

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from model_support import allocated_cache, decoder, initialized, moved, serving_task
from process_support import compiled_on_this_thread, compiled_while, run_pool, run_pools
from serving_support import (
    MESHES,
    PROMPTS,
    admission_bytes,
    assert_drawn_alone,
    clocked,
    flow_task,
    hybrid_model,
    hybrid_task,
    narrowing,
    paged_rows,
    placed,
    served,
    stepped,
    steps_run,
    submitted,
)

from dew import _cache
from dew.inference import TextGeneration, serving_caches, serving_sizes
from dew.inference.serving import DenseKV, PagedKV, Server
from dew.inference.serving_kernel import AdmittedSize, Dispatched, Held, Piece
from dew.inference.serving_room import (
    Fit,
    Waiting,
    cut_piece,
    expected_times,
    least_times,
    next_size,
    pages_held,
    shorter,
    stand_in,
)
from dew.inference.serving_rows import NextPiece
from dew.inference.serving_sizes import Padding
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.kernels import options
from dew.nn.kv_cache import CURSOR, KVCache, leaf_name, pooled_in
from dew.sampling import Sampling, Speculative
from dew.telemetry.compiles import Compiles, making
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


@pytest.fixture
def unkept(unshared, tmp_path) -> Iterator[None]:
    """`unshared`, over a persistent cache of the test's own: a server reads the steps an earlier process kept
    as soon as it wants them."""
    from jax.experimental.compilation_cache import compilation_cache

    before = jax.config.jax_compilation_cache_dir
    jax.config.update("jax_compilation_cache_dir", str(tmp_path / "kept"))
    compilation_cache.reset_cache()
    yield
    jax.config.update("jax_compilation_cache_dir", before)
    compilation_cache.reset_cache()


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
def test_a_restarted_submesh_reuses_programs_without_process_zero(tmp_path):
    first, again = (run_pool("submesh", tmp_path / name, 3, script=WORKER, devices=1,
                             environment=kept_programs(tmp_path))[1:] for name in ("first", "again"))
    assert [r["traced"] for r in again] == [0, 0]
    for cold, warm in zip(first, again, strict=True):
        assert cold["traced"]
        assert cold["tokens"] and warm["tokens"] == cold["tokens"]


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


@pytest.mark.distributed
@pytest.mark.parametrize("prefill", [False, True])
def test_a_step_one_process_of_a_pool_has_no_room_for_is_refused_on_every_one(tmp_path, prefill):
    """A server over two processes, the second's devices alone refusing each program that takes two prompts a
    group for their memory as it compiles, their step, or their prefill on a mesh of its own, of another
    shape, before it: both hold the steps that admit one and have the narrower of those refused, before
    either compiles another (row 19898), and ask for no wider one of two. Where the second's room comes, and
    is gone as the step is asked for again in it, neither compiles it: the first waited in its compile's votes
    for one that had skipped it. Once the room stays both compile what was refused, and admit two, though the
    first, which refused nothing, has no byte to spare: held as a shortage of none, it kept the step refused
    (row 20105). Each prompt draws what it draws alone."""
    # Within less than the four minutes a process waits for a vote its peer never casts.
    pool = run_pool("refused_server", tmp_path, 2, timeout=150, script=WORKER,
                    **({"devices": 3, "prefill": True} if prefill else {"devices": 1}))
    lone = serving_task(capacity=192)
    lone = lone.bind(initialized(lone.model, key=3))
    for rank, report in enumerate(pool):
        assert (report["held"], report["refused"]) == ([[1, 64], [1, 128]], [[2, 64]]), pool
        assert (report["going"], report["most"]) == (1, 2), pool
        for turn, tokens in enumerate(report["drawn"]):
            key = turn % 2
            alone = lone([str(1 + 2 * rank + key) * 40], 4, key=key).host()
            assert tokens[-4:] == alone.tokens[0].tolist()[-4:], (rank, key)


@pytest.mark.distributed
def test_a_process_moves_what_it_holds_between_its_meshes_without_its_peers(tmp_path):
    """Arrays over a mesh of half of each of two processes' devices moved onto a mesh of the other half
    (`regions.moved`, a server's weights and rows to its prefill mesh and back): where each process holds what
    the move places on it, one process makes the move while the other takes no part, and lands a host array
    over the pool; an array whose parts lie with the other process, and a leaf, a bank's rows and a packed
    leaf's members a trainer lays over other meshes than the server's (row 19632), arrive with both moving
    them. Two programs over both processes compile on two threads of each, begun in opposite orders where each
    compiles one at a time."""
    first, last = run_pool("moved", tmp_path, 2, timeout=300, script=WORKER, devices=4)
    both = dict.fromkeys(("across processes", "a trainer's leaf", "a trainer's turned leaf",
                          "a trainer's bank", "a trainer's packed", "programs compiled crosswise"), True)
    alone = dict.fromkeys(("the same parts", "whole", "parts joined", "parts cut and joined",
                           "in host memory", "reloaded from the host", "held beside a mesh's"), True)
    assert (first, last) == (alone | both, both)


@pytest.mark.mesh(devices=4)
def test_each_group_of_a_mesh_moves_its_pages_and_states_on_its_own_devices():
    """The programs that copy a paged server's prefix pages and row states off the devices and back, restore
    and capture its rows' states and fill in their tables, over a mesh of four groups of rows: each group's
    places lie on its own devices, so none holds a collective."""
    from sharded import collectives

    from dew.inference.serving_kernel import entry_shapes

    mesh = MeshSpec().build(jax.devices()[:4])
    server = Server.from_task(placed(hybrid_task(), mesh), slots=8, capacity=64, cache=PagedKV(
        page_size=4, pages=64, prefix_cache=True, prefix_states=8, host_pages=64))
    programs, share = server.programs, paged_rows(server).width
    made, calls = programs._mover_programs(programs.over.formats), programs._mover_calls(*programs.over.state)
    places = jax.ShapeDtypeStruct((4, share), jnp.int32)
    held = jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(
        (4, *leaf.shape), leaf.dtype, sharding=programs._admitted), entry_shapes(programs.states, share))
    calls |= {"read_entries": (programs.states, places), "written_entries": (programs.states, places, held)}
    assert server.groups == 4 and made.keys() == calls.keys() >= {"restored", "captured", "read_pages"}
    for name, arguments in calls.items():
        assert not collectives(made[name].executable(*arguments)), name


@pytest.mark.mesh(devices=3)
def test_a_server_prepares_a_prompt_alike_whatever_prompts_its_pages_hold(monkeypatch):
    """The steps a hybrid's server prepares for a prompt, in the order it compiles them, once its pages hold
    half of it, read with another prompt: those it prepares with none read. Each process of a pool has read
    prompts of its own, and all compile the same steps together; one that cut the prompt where it parts from
    the other, too, compiled a step the rest never asked for (row 20222). Its prompts prefill on a mesh of
    their own, whose steps are of the slots their pieces end by as well."""
    server = Server.from_task(hybrid_task(), slots=2, capacity=128, prefill_mesh=MeshSpec(fsdp=2).build(
        jax.devices()[1:3]), cache=PagedKV(page_size=4, pages=64, prefix_cache=True))
    (pool,), asked = paged_rows(server).pages, []
    monkeypatch.setattr(server.programs, "judged", lambda sizes: asked.append([*sizes]))
    monkeypatch.setattr(server.programs, "prepare", lambda sizes: asked[-1].append([*sizes]))
    prompt = np.arange(120, dtype=np.int32) % 11 + 1
    server.prepare([prompt])
    other = np.where(np.arange(120) < 60, prompt, 12)
    reserved = pool.reserve(other, 120)
    assert reserved is not None
    pool.publish(other, reserved.pages)
    assert pool.parting(prompt) == 15
    server.prepare([prompt])
    assert asked[0] == asked[1]


def test_a_prepared_chunk_can_part_from_a_prefix_at_an_intermediate_page(crossover):
    """The second prompt parts from the first at 256, with no recurrent state kept there. Its
    second piece spans 192 to 256, shorter and earlier than the piece ending the first prompt."""
    task = flow_task("hybrid depths")
    lone = dataclasses.replace(task, model=task.model.clone(max_seq_len=2 * crossover))
    server = Server.from_task(lone, slots=1, capacity=2 * crossover, repeatable=True, chunk=192,
                              cache=PagedKV(page_size=128, pages=8, prefix_cache=True))
    prompt = np.arange(448, dtype=np.int32) % 11 + 1
    requests = [(prompt, 5), (np.where(np.arange(len(prompt)) < 320, prompt, 12), 5)]
    server.prepare([len(prompt)])
    with server.batch(), compiled_while(Server, "step") as compiled:
        answers = [served(server, [request], first=key)[0] for key, request in enumerate(requests)]
    assert not compiled, compiled
    assert_drawn_alone(answers, lone, requests)


def test_prepared_prompts_replayed_with_their_draws_need_no_wider_compile():
    """Two rows fill the pool. When the second starts again it holds its 64 tokens and draws."""
    lone = task(GREEDY, capacity=128)
    server = Server.from_task(lone, slots=2, capacity=128, repeatable=True,
                              cache=PagedKV(page_size=8, pages=18, prefix_cache=False))
    requests = [("1" * 64, 32), ("2" * 64, 32)]
    server.prepare([64])
    with compiled_while(Server, "step") as compiled:
        answers = served(server, requests)
    assert server.preempted and not compiled, compiled
    assert_drawn_alone(answers, lone, requests)
    # Reload also returns drawing rows to the queue, including whole rows without a page pool.
    dense = Server.from_task(lone, slots=1, capacity=128, cache=DenseKV(), repeatable=True)
    dense.prepare([64])
    answers = submitted(dense, requests[:1])
    dense.step()
    dense.step()
    dense.reload(lone.variables)
    with compiled_while(Server, "step") as compiled:
        dense.run()
    assert not compiled, compiled
    assert_drawn_alone(answers, lone, requests[:1])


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


def test_a_call_that_copies_places_to_the_host_pads_itself_by_no_more_than_the_call_costs():
    """A copy's call moves the page's or row state's places its host link carries while it is called, one at
    least and no more than a step may owe, whatever context the server takes: a recurrent state of 64 MiB goes
    alone over PCIe, where a call of a place for each of a row's 2048 pages moved 128 GiB (row 19819). A Grace
    host's link carries several times what PCIe does (row 19906)."""
    from dew.inference.serving_moves import call_bytes, call_shapes
    from dew.nn.kernels import generation

    def carried(kind):
        with generation.assumed(generation.gpu_target(kind)):
            return call_bytes()

    pcie = carried("NVIDIA H100 80GB HBM3")
    with jax.default_device(jax.devices("cpu")[0]):
        linkless = call_bytes()
    assert carried("NVIDIA GH200 480GB") > 4 * pcie > 0 == linkless

    def place(size):
        return {"kept": jax.ShapeDtypeStruct((1, size // 4), jnp.float32),
                "flags": jax.ShapeDtypeStruct((1, 2), jnp.bool_)}

    for size, most, share in ((64 << 20, 2048, 1), (pcie // 4 // 4 * 4, 2048, 3), (256, 8, 8)):
        shapes = call_shapes(place(size), most, pcie)
        assert (shapes["kept"].shape, shapes["flags"].shape) == ((share, size // 4), (share, 2))


def test_a_place_spilled_and_read_back_in_one_step_comes_back_as_it_was():
    """A step whose seating takes a cached prefix's page for one prompt and reads it back for the next copies
    the page out and back at once: the copy back holds what that copy out read, whether its host slot was
    empty or held another prefix's page before (row 19819)."""
    from dew.inference.pages import Transfers
    from dew.inference.serving_moves import Places

    pool = np.arange(8.0, dtype=np.float32)[:, None]
    places = Places("page", 1, [0], {"keys": jax.ShapeDtypeStruct((2, 1), jnp.float32)}, None)

    def written(at, held):
        for place, keys in zip(at[0], np.asarray(held["keys"])[0], strict=True):
            if place < len(pool):
                pool[place] = keys

    for spilled, back in ((3, 5), (4, 6)):
        kept = pool[spilled].copy()
        places.move(*places.owed({0: Transfers(spills={0: spilled}, uploads=[(0, back)])}),
                    read=lambda at: {"keys": jnp.asarray(pool[np.minimum(at, len(pool) - 1)])},
                    home=list, write=written, placed=list)
        np.testing.assert_array_equal(pool[back], kept)


@pytest.mark.parametrize("processes", [1, 2])
def test_a_copy_back_waits_for_the_copy_out_that_fills_its_slot_and_no_other(processes):
    """Pages on their way to the host as one is read back: only the copy out that fills its slot is waited for
    (row 19899), and a slot two were sent to keeps the later one's page, though the earlier lands after it.
    Over several processes the pages read are computed, and their copies' array says so, before the part of
    them this process holds has landed."""
    from dew.inference.pages import Transfers
    from dew.inference.serving_moves import Places

    waited, written = [], []

    class Late:
        """A copy out still on its way, which reading it waits for."""

        is_fully_addressable, shape, dtype = True, (1, 1, 1), np.dtype(np.float32)

        def __init__(self, page):
            self.page = page

        def is_ready(self):
            return False

        def __array__(self, dtype=None, copy=None):
            waited.append(self.page)
            return np.full((1, 1, 1), self.page, np.float32)

    class Spanning:
        """The array over two processes this one's part of the pages is, computed already."""

        is_fully_addressable, shape, dtype = False, (2, 1, 1), np.dtype(np.float32)

        def __init__(self, page):
            self.addressable_shards = [types.SimpleNamespace(
                index=(slice(0, 1), slice(None), slice(None)), data=Late(page))]

        def is_ready(self):
            return True

    places = Places("page", 1, [0], {"keys": jax.ShapeDtypeStruct((1, 1), jnp.float32)}, None)
    leaf = Late if processes == 1 else Spanning

    def step(**owed):
        places.move(*places.owed({0: Transfers(**owed)}), read=lambda at: {"keys": leaf(int(at[0, 0]))},
                    home=list, write=lambda at, held: written.append(float(held["keys"][0][0, 0, 0])),
                    placed=lambda rows: [rows])

    step(spills={0: 3})
    step(spills={0: 4, 1: 4}, uploads=[(1, 6)])
    assert (waited, written) == ([4], [4.0])
    step(uploads=[(0, 7)])
    places.land()
    step(uploads=[(0, 7)])
    assert (waited, written) == ([4, 3], [4.0] * 3)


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


@pytest.mark.parametrize("room, count, length, states", [
    (20, 13, 380, 0), (7, 4, 120, 0), (20, 13, 380, 24)],
    ids=["a part of what its rows could take", "a few pages", "beside its prefixes' states"])
def test_a_pool_takes_no_more_pages_than_its_device_has_room_for(room, count, length, states, crossover):
    """On a device with `room` for fewer than the 32 pages two rows could come to, beside the rest of the
    state, a server whose caller names no pages opens its pool at two thirds of them, the rest its steps'
    (rows 20303 and 20318: 77 GB of pages on an 80 GB GPU, refused), and keeps it: the row seated last gives
    way to the first, each request draws what it draws alone, and one longer than the pool is refused. A pool
    of named pages is the one named, and a device with no room for a page, or for the state beside the pool,
    is refused as the server opens. A stack of recurrent and attention layers keeps `states` of its prompts'
    prefixes beside its rows' own, which the pool leaves room for, and a prompt that goes on from one reads
    it (row 20331); where the pool lies in the host's memory they lie on the device still, and one with no
    room for them is refused."""
    from dew.distributed.placement import placed_bytes

    lone = dataclasses.replace(hybrid_task(lambda: hybrid_model().clone(max_seq_len=1024)),
                               sampling=GREEDY) if states else task(GREEDY, capacity=1024)
    opening = functools.partial(Server.from_task, lone, slots=2, capacity=1024, **(
        {"cache": PagedKV(prefix_cache=True, prefix_states=states)} if states else {}))

    def held(server):
        return placed_bytes((server.programs.over.state, server.programs.states))

    roomy = opening()
    (pool,), cache = paged_rows(roomy).pages, roomy.cache
    pooled = pooled_in(cache)
    page = sum(leaf.nbytes for path, leaf in jax.tree_util.tree_leaves_with_path(cache) if pooled(path)
               ) // pool.pool
    limit = held(roomy) + page * (room - pool.count)
    with stand_in_gpus(jax.devices()[:1], limit, share=1.0):
        server, named = opening(), opening(cache=PagedKV(pages=32))
    requests = [("1" * length, 40), ("2" * length, 40)]
    assert (pool.count, paged_rows(server).count, paged_rows(named).count) == (32, count, 32)
    # What the steps place beside the state has the rest of the room.
    assert held(server) + page * (room - count) <= limit
    server.prepare([length])
    assert_drawn_alone(served(server, requests), lone, requests)
    assert server.preempted
    if states:
        onward = [(requests[1][0] + "34", 8)]
        assert_drawn_alone(served(server, onward), lone, onward)
        assert server.prefix_hits
    with pytest.raises(ValueError):
        server.submit("3" * 64 * count, 40, key=0)
    with stand_in_gpus(jax.devices()[:1], limit - page * room, share=1.0), pytest.raises(ValueError):
        opening()
    if states:
        offloaded = PagedKV(layout=KVCache(page_size=64, offloaded=True), prefix_cache=True,
                            prefix_states=states)
        with stand_in_gpus(jax.devices()[:1], limit, share=1.0):
            assert paged_rows(opening(cache=offloaded)).count == 32
        with (stand_in_gpus(jax.devices()[:1], limit - page * (room + 2), share=1.0),
              pytest.raises(ValueError)):
            opening(cache=offloaded)


@pytest.mark.mesh(devices=2)
def test_a_pool_in_the_hosts_memory_takes_no_more_than_its_part_of_it(monkeypatch):
    """Of pages a sixth each of what this process may take of its host's memory, a pool on a device that
    states none (a CPU's, whose arrays lie in the host's), one offloaded to the host's and one of both take
    two thirds of what their null page leaves of the device's part: three, one where two devices share the
    host, two beside a quarter of it that another leaf takes, and none, which is refused, beside most. A
    server that two processes of one host span takes half of it for each, though neither recorded its share of
    the host (a pool that JAX's own initialization joined); its steps' room is what it may hold less its
    weights and its state, a megabyte more of weights a megabyte less of room, its pool as many pages."""
    from jax.sharding import Mesh, NamedSharding, PartitionSpec

    from dew.distributed.placement import placed_bytes

    here, host, most = NamedSharding(Mesh(np.asarray(jax.devices()[:1]), ("rows",)), PartitionSpec()), 6000, 8

    def held(devices: int, near: int, far: int, beside: int = 0) -> int:
        """The pages of a pool whose page is `near` bytes on the device and `far` in the host's memory."""
        pool = [jax.ShapeDtypeStruct((most + 1, size), jnp.uint8, sharding=lies)
                for size, lies in ((near, here), (far, here.with_memory_kind("pinned_host")))]
        other = jax.ShapeDtypeStruct((beside,), jnp.uint8, sharding=pool[1].sharding)
        return pages_held(jax.devices()[:devices], most, host=host, pool=pool, state=(pool, other))

    for near, far in ((1000, 0), (0, 1000), (500, 500)):
        assert (held(1, near, far), held(2, near, far), held(1, near, far, 1500)) == (3, 1, 2)
        with pytest.raises(ValueError):
            held(1, near, far, 4500)

    server = Server.from_task(task(GREEDY, capacity=64), slots=2, capacity=64, cache=PagedKV(page_size=8))
    programs, rows, (pool,) = server.programs, paged_rows(server), paged_rows(server).pages
    state, whole, pooled = placed_bytes(programs.over.state), rows.count, pooled_in(server.cache)
    page = sum(leaf.nbytes for path, leaf in jax.tree_util.tree_leaves_with_path(server.cache) if pooled(path)
               ) // pool.pool
    available = state * 6 // 5
    monkeypatch.setattr("psutil.virtual_memory", lambda: types.SimpleNamespace(available=available))
    taken = []
    for processes in (1, 2):
        # Each says of itself what this one does.
        programs.agreed = lambda phase, operation, said, processes=processes: (
            (outcome := operation()), [said(outcome)] * processes)
        rows.held_to(whole)
        programs.fitted(server.model, server.variables)
        taken.append(rows.count * page)
        # The pool two thirds at most of the room the rest leaves, the last third at least the steps': half
        # the pool's bytes at least, every step traced within it (`dew._cache.WORKSPACE`).
        with programs.context():
            assert _cache.WORKSPACE.value == programs.workspace
        assert programs.workspace is not None and 2 * programs.workspace >= rows.count * page
    alone, shared = taken
    assert 3 * 2 * shared <= 2 * available < 3 * 2 * alone
    ballast, rooms = 1 << 20, []
    for weights in (server.variables,
                    {**server.variables, "ballast": {"bytes": jnp.zeros((ballast,), jnp.uint8)}}):
        rows.held_to(whole)
        programs.fitted(server.model, weights)
        rooms.append((programs.workspace, rows.count))
    (light, pages), (heavy, heavy_pages) = rooms
    assert (light - heavy, heavy_pages) == (ballast, pages)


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


def test_a_step_is_timed_no_shorter_than_it_ran():
    """A step's seconds count from the read before it only where that read waited for its draws. One the host
    came late to, busy with a launch, had left the next step running since: a step of 291 ms read as 10. Its
    time is the median of what it lately took, as one such reading, the least it ever ran for, stayed its time
    and sent prompts where it said."""
    ledger, whole, reads = Padding(), Held(384, 1, 64), []
    draw, read = (None, whole), (AdmittedSize(16, Piece(256)), whole)
    # Each launched as the one before it runs, which takes 10, 291 and 10; the host reads the first 280 late.
    for step, launched, now, waited in ((draw, 0, 290, False), (read, 5, 301, True), (draw, 295, 311, True)):
        ledger.ran(step, launched, now, waited=waited)
        assert ledger.last is not None
        reads.append(ledger.last)
    assert reads == [(draw, 290), (read, 296), (draw, 10)]
    # Nor is it as short as the one after a read its host woke late for.
    for seconds in (8.5, 3.9, 8.6, 8.4):
        ledger.timed(draw, seconds)
    assert ledger.took[draw] == 8.4


@pytest.mark.usefixtures("unkept")
@pytest.mark.parametrize("read_picks", [False, True])
def test_a_step_is_looked_for_as_its_compile_lowers_it(read_picks):
    """A step is known as kept once a process has compiled it, whether or not it lowers under the picks stored
    for its launches, as a GPU's does: what is kept is named by that, and one looked for outside it was never
    found."""
    ones = jnp.ones(3)
    for kept in (False, True):
        options.release()
        # A library's function, as nothing is kept of a caller's own code.
        step = Dispatched(options.answering(optax.huber_loss), varying=(0,), read_picks=read_picks)
        assert step.is_kept(ones) == kept
        step.prepared(ones)


@pytest.mark.usefixtures("unkept")
def test_a_kept_program_says_what_its_own_making_took():
    """A program read as an earlier process kept it says what that one's trace and compile took (`making`),
    its own alone: of three compiled together, the quick one's not the block's, which waited for the slow
    ones; and several read in a block one after another take what each does (row 20209)."""
    def scored(length: int) -> tuple:
        """A loss slow to compile, over logits `length` long."""
        return options.answering(optax.ctc_loss), (
            jnp.ones((2, length, 5)), jnp.zeros((2, length)), jnp.ones((2, 3), jnp.int32), jnp.zeros((2, 3)))

    quick, slow = (options.answering(optax.huber_loss), (jnp.ones(3),)), (scored(8), scored(9))
    began = time.perf_counter()
    with options.compiled_together():
        for program, given in (quick, *slow):
            program(*given)
    together = time.perf_counter() - began

    def read(*programs) -> float:
        options.release()
        with making() as block:
            for program, given in programs:
                program.executable(*given)
        return block.seconds

    each = [read(program) for program in slow]
    assert read(quick) < together / 2
    assert read(*slow) > max(each) + min(each) / 2


@pytest.mark.usefixtures("unkept")
def test_a_smaller_step_compiles_once_running_a_larger_in_its_place_has_cost_its_compile(crossover):
    """What a server compiles behind its steps pays for itself (`serving_sizes.Padding`): of the steps a
    larger one runs in place of, the one that would have saved a compile's time by now, the soonest first,
    each from what it alone would have saved, and one its rows pass through never. What a smaller step saves
    is what it computes less, or where its pieces take several of the larger, all but one of those. A server
    times its own steps and compiles so: a few requests' steps, which cost less than a compile, leave none
    behind them, and once a compile costs less than they did the next ones do. A server started again over
    what one kept knows what a compile takes by what it took that one: by its own read of it, a tenth of
    that, it compiled steps the first had run without. A step the first compiled it reads at once."""
    lone = task(GREEDY, capacity=2 * crossover)
    server = Server.from_task(lone, slots=2, capacity=2 * crossover, admission=1,
                              cache=PagedKV(prefix_cache=False))
    sizes, whole = server.sizes, server.sizes.whole
    decoding, half = (None, whole), (None, whole._replace(slots=whole.slots // 2))
    quarter = (None, half[1]._replace(rows=1))
    assert [sizes.spared(decoding, step) for step in (decoding, half, quarter)] == [0, 0.5, 0.75]
    narrow, wide = ((AdmittedSize(1, Piece(width)), whole) for width in (64, 256))
    assert sizes.spared(narrow, wide) == 0.75 > sizes.spared(wide, narrow) > 0

    ledger = Padding(compile_s=1.0)
    # A pause of the thread that steps is no step's time.
    for seconds in (2.0 ** -6, 9.0):
        ledger.timed(decoding, seconds)
    runs = [ledger.paid(decoding, {half: 0.5, quarter: 0.75} if at < 90 else {half: 0.5})
            for at in range(200)]
    paid = [(at, step) for at, step in enumerate(runs, 1) if step is not None]
    assert paid == [(86, quarter), (128, half)]

    requests = [("12" * 20, 12), ("34" * 20, 12)]

    def ran(server: Server) -> tuple[int, int]:
        """The fewest slots a step `server` compiled reads, once it has served the requests, and how many
        programs it traced meanwhile (each compile whose program's function it traced, `Span.traced`)."""
        over = server.programs.over
        with Compiles(None) as heard:
            tickets = served(server, requests)
            server.programs.drained()
        traced = len({each.span for each in heard.programs if each.span is not None and each.span.traced})
        assert_drawn_alone(tickets, lone, requests)
        return min({*over.decodes}.union(*over.admits.values())).slots, traced

    def again() -> Server:
        """The server as another process starts it, over what is kept."""
        options.release()
        return Server.from_task(lone, slots=2, capacity=2 * crossover, admission=1,
                                cache=PagedKV(prefix_cache=False))

    assert ran(server)[0] == whole.slots
    ledger, restarted = server.programs.padding, again()
    assert 0 < min(ledger.took.values()) < ledger.compile_s / 2 < restarted.programs.padding.compile_s
    assert ran(restarted) == (whole.slots, 0)
    ledger.compile_s = min(ledger.took.values())
    assert ran(server)[0] < whole.slots
    slots, traced = ran(again())
    assert slots < whole.slots and not traced


def lost_by(steps: Iterable[tuple[float, int]], drawing: float, beside: int) -> float:
    """What prompts and the `beside` rows that draw lose over `steps`, each the seconds one takes and how many
    prompts end in it: each prompt's wait for its first token, the draws it misses in the steps before that
    one, and what every step takes past a draw, which each row that draws and each prompt's last token waits
    out."""
    steps, clock, lost = list(steps), 0.0, 0.0
    rows = beside + sum(ended for _, ended in steps)
    for before, (seconds, ended) in enumerate(steps):
        clock += seconds
        lost += ended * (clock + before * drawing) + rows * (seconds - drawing)
    return lost


def doubled(count: int) -> int:
    """The least power of two that holds `count`."""
    return 1 << (max(1, count) - 1).bit_length()


def test_a_step_takes_the_lanes_that_lose_its_prompts_and_the_rows_that_draw_least():
    """What prompts laid end to end in lanes lose (`Padding.lost_in_lanes`) is what playing their steps out
    comes to (`lost_by`), for any prompts, over one group of rows or two. Where a draw lasts as long as its
    weights take to read, a few lanes beside 64 rows cost next to nothing: a prompt of five goes two a step
    beside 63 of them, and alone in two steps rather than one of eight. A server that has timed only a full
    step tries the fewer lanes that might cost less and goes by what they take: it comes to the best count,
    where few are cheap and where every step that reads any takes long. Where the requests that end are each
    followed by another like it, it reads no fewer lanes than come: a few a step left a queue of prompts
    behind the one it read, and half the rows idle."""
    drawing, lane, whole = 300.0, serving_sizes.LEAST_PIECE, Held(4096, 1, 64)

    def floored(lanes: int) -> float:
        """A step whose products compute no faster than its weights are read."""
        return max(drawing, 1.5 * (64 + lanes * lane)) + 40 * bool(lanes)

    def started(lanes: int) -> float:
        """A step that takes twice a draw's time more to read any prompt."""
        return drawing + 600 + lanes * lane

    def step(lanes: int) -> tuple[AdmittedSize, Held]:
        return AdmittedSize(lanes, Piece(lane)), whole

    def told(ledger: Padding, groups: list[list[int]], rows: int) -> Callable[[int], float]:
        lost = ledger.lost_in_lanes([list(itertools.accumulate(prompts)) for prompts in groups], rows, 256, 1)
        return lambda lanes: lost(lanes, lane)

    def played(groups: list[list[int]], lanes: int) -> Iterator[tuple[float, int]]:
        """The steps of `lanes` lanes a group that read `groups`' prompts, each of so many lanes."""
        left, size = [list(prompts) for prompts in groups], lanes
        while any(left):
            ended = 0
            for prompts in left:
                room = size
                while prompts and room:
                    taken = min(room, prompts[0])
                    room, prompts[0] = room - taken, prompts[0] - taken
                    if not prompts[0]:
                        prompts.pop(0)
                        ended += 1
            yield floored(size), ended
            # What is left goes in as many lanes, or in the fewest that hold it.
            size = min(lanes, doubled(max(map(sum, left))))

    rng, timed = np.random.default_rng(0), Padding(took={(None, whole): drawing, **{
        step(1 << power): floored(1 << power) for power in range(7)}})
    for groups, rows in ((1, 0), (1, 63), (2, 5), (2, 200)):
        laid = [rng.integers(1, 9, rng.integers(1, 7)).tolist() for _ in range(groups)]
        for lanes in (1, 2, 4, 8, 16, 64):
            lost = told(timed, laid, rows)(lanes)
            assert round(lost) == round(lost_by(played(laid, lanes), drawing, rows)), (laid, lanes, rows)
    for rows, best in ((0, 4), (63, 2)):
        assert min((8, 4, 2, 1), key=told(timed, [[5]], rows)) == best

    for takes, best in ((floored, 2), (started, 4)):
        ledger, tried = Padding(took={(None, whole): drawing, step(64): takes(64)}), []
        for _ in range(6):
            tried.append(min((4, 2, 1), key=told(ledger, [[4]], 63)))
            ledger.timed(step(tried[-1]), takes(tried[-1]))
        assert tried[0] < 4 and set(tried[-3:]) == {best}, (takes, tried)

    # Rows that end are followed: prompts of 32 lanes, one an iteration to every 160 its row draws, fill two
    # lanes a step no slower than those are read, so as many go as keep every row drawing.
    assert min((32, 16, 8, 4, 2, 1), key=told(timed, [[32]], 63)) == 2
    timed.completed(160, 64, [(0, 32 * lane, 160, 160)] * 8, {0: 64})
    assert min((32, 16, 8, 4, 2, 1), key=told(timed, [[32]], 63)) > 63 * 32 / 160

    # A call draws eight times but the short request stops on its first iteration. Another
    # such call can already be in flight when the host sees the finish.
    server = Server.from_task(task(GREEDY, capacity=128), slots=8, capacity=128, decode_steps=8)
    tickets = submitted(server, [("1234", 48)] * 7 + [("5678", 2)])
    while not tickets[-1].done():
        server.step()
    server.step()
    assert [(read, drew) for read, drew, _ in server.programs.padding.served[0]] == [(64, 2)]
    server.run()


def test_a_group_that_cannot_keep_up_uses_its_own_refill_rate():
    """Eight requests in four iterations fill four lanes a group if shared evenly. When only one
    group receives them, four lanes leave its queue growing even though the other group has room."""
    lane, whole = serving_sizes.LEAST_PIECE, Held(1024, 1, 64)
    small, large = (AdmittedSize(count, Piece(lane)) for count in (4, 64))
    for sources, expected in (((0, 1), small), ((0, 0), large)):
        ledger = Padding(took={(None, whole): 9.0, (small, whole): 20.0, (large, whole): 108.0})
        ledger.completed(4, 64, [(group, 4 * lane, 1, at) for at in range(1, 5) for group in sources],
                         {0: 64, 1: 64})
        lost = ledger.lost_in_lanes([list(range(4, 33, 4))], 120, 4 * lane, 1)
        waiting = Waiting(lane, lane, Piece(lane), ending=True, lost=lost)
        assert stand_in(AdmittedSize(32, Piece(lane)), waiting, (small, large)) == expected

    # Equal total tokens and request rate. A padded row cannot reuse the end of a short
    # prompt's piece for the next long one, so only the uniform stream fits one row a step.
    small, large = (AdmittedSize(count, Piece(256)) for count in (1, 16))
    for lengths, expected in (((256, 256), small), ((64, 448), large)):
        ledger = Padding(took={(None, whole): 9.0, (small, whole): 20.0, (large, whole): 108.0})
        ledger.completed(8, 64, [(0, read, 1, at) for at, read in enumerate(lengths * 4, 1)], {0: 64})
        lost = ledger.lost_in_rows([[256] * 8], 56, 256, 1)
        waiting = Waiting(256, 256, Piece(256), ending=True, lost=lost)
        assert stand_in(AdmittedSize(8, Piece(256)), waiting, (small, large)) == expected


def test_a_step_takes_the_prompts_and_as_much_of_each_as_lose_the_least():
    """What prompts padded a row each lose (`Padding.lost_in_rows`) is what playing their steps out comes to
    (`lost_by`), whatever their lengths, the count a step reads and the width it cuts them to; and where they
    prefill in a forward of their own, that and every second its steps take, once for each row that waits
    them out, the prompts still queued among them. By the seconds
    a server's steps have taken it settles on the count that loses them least: sixty-four prompts of 256
    tokens in one step each waited 850 ms for the last one's; eight a step, their last tokens came later than
    all at once; and sixteen went one a step, at 33 ms each. A server that has timed nothing takes an
    iteration for as long as a prompt, whose count loses them less than a third more than the best."""
    whole = Held(384, 1, 64)

    def played(groups: list[list[int]], rows: int, width: int, takes: Callable[[int], float]
               ) -> Iterator[tuple[float, int]]:
        """The steps that read `groups`' prompts, each of so many tokens, `rows` a group and `width` of each,
        where one that reads so many `takes` those seconds."""
        left, size = [list(prompts) for prompts in groups], rows * width
        while any(left):
            ended = 0
            for prompts in left:
                prompts[:rows] = [tokens - width for tokens in prompts[:rows]]
                ended += sum(tokens <= 0 for tokens in prompts)
                prompts[:] = [tokens for tokens in prompts if tokens > 0]
            yield takes(size), ended
            # The fewest rows that hold what goes on, at the least width that does.
            size = min(rows, doubled(max(map(len, left)))) * max(
                (min(width, max(64, doubled(tokens))) for prompts in left for tokens in prompts[:rows]),
                default=0)

    def floored(tokens: int) -> float:
        """A step whose products compute no faster than its weights are read."""
        return max(300.0, 1.5 * (64 + tokens)) + 40

    rng, timed = np.random.default_rng(0), Padding(took={(None, whole): 300.0, **{
        (AdmittedSize(1, Piece(1 << power)), whole): floored(1 << power) for power in range(6, 13)}})
    for groups, beside in ((1, 0), (1, 63), (2, 5)):
        prompts = [rng.integers(1, 600, rng.integers(1, 12)).tolist() for _ in range(groups)]
        lost = timed.lost_in_rows(prompts, beside, 512, 1)
        apart = timed.lost_in_rows(prompts, beside, 512, 1, apart=True, queued=3)
        waiting = sum(map(len, prompts)) + beside + 3
        for rows, width in itertools.product((1, 2, 4, 8), (64, 128, 256, 512)):
            steps = list(played(prompts, rows, width, floored))
            loses_them = lost_by(steps, 300.0, beside)
            assert round(lost(rows, width)) == round(loses_them), (prompts, rows, width)
            held = waiting * sum(seconds for seconds, _ in steps)
            assert round(apart(rows, width)) == round(loses_them + held), (prompts, rows, width)

    def loses(count: int, waiting: int, drawing: float, prompt: float, start: float = 0) -> float:
        """What `waiting` prompts of 256 tokens lose `count` a step, one that reads any taking `start` past a
        draw and `prompt` for each."""
        return lost_by(played([[256] * waiting], count, 256, lambda tokens: (
            drawing + start + prompt * tokens / 256)), drawing, 0)

    def counts(waiting: int) -> list[int]:
        return [1 << power for power in reversed(range(doubled(waiting).bit_length()))]

    def best(waiting: int, drawing: float, prompt: float, start: float = 0) -> int:
        return min(counts(waiting), key=lambda count: loses(count, waiting, drawing, prompt, start))

    def taken(ledger: Padding, waiting: int, iterations: int = 1) -> int:
        lost = ledger.lost_in_rows([[256] * waiting], 0, 256, iterations)
        return min(counts(waiting), key=lambda rows: lost(rows, 256))

    for waiting in (1, 2, 3, 4, 15, 24, 64, 256):
        assert (count := taken(Padding(), waiting)) == best(waiting, 1, 1)
        for drawing in (0.5, 1, 2, 3):
            least = loses(best(waiting, drawing, 1), waiting, drawing, 1)
            assert loses(count, waiting, drawing, 1) < 4 / 3 * least, (waiting, drawing)

    def settled(waiting: int, start: float) -> int:
        """The count a server comes to that times each step it takes, one that reads any `start` past a draw:
        a call that draws eight tokens a row takes eight iterations' seconds, an admitting one's iteration
        one."""
        ledger = Padding()
        for step, seconds in (((None, whole), 8 * 0.03), ((None, whole._replace(rows=1)), 0.016),
                              ((AdmittedSize(64, Piece(256)), whole), 0.03 + start + 64 * 0.0025),
                              # A lone short prompt's step, over fewer slots than any drawing one timed.
                              ((AdmittedSize(1, Piece(64)), whole._replace(slots=64, rows=1)), 0.004)):
            ledger.timed(step, seconds)
        for _ in range(12):
            count = taken(ledger, waiting, 8)
            ledger.timed((AdmittedSize(count, Piece(256)), whole), 0.03 + start + count * 0.0025)
        return count

    for waiting, start in itertools.product((4, 16, 64), (0, 0.05)):
        assert settled(waiting, start) == best(waiting, 0.03, 0.0025, start), (waiting, start)
    assert settled(64, 0.05) > settled(64, 0) > taken(Padding(), 64)
    # Three left over go one at a time, not padded to a step of eight, but where drawing is dear beside them;
    # sixteen all in one step, where one a step takes twice as long for each.
    for left, held, drawing, took, rows in ((3, (1, 8), 1, {1: 2}, 1), (3, (1, 8), 20, {1: 21}, 8),
                                            (4, (1, 16), 10, {1: 25, 16: 100}, 1),
                                            (16, (1, 16), 8, {1: 33, 16: 291}, 16)):
        lost = Padding(took={(None, whole): drawing, **{
            (AdmittedSize(count, Piece(256)), whole): seconds for count, seconds in took.items()}}
                       ).lost_in_rows([[256] * left], 0, 256, 1)
        stands = stand_in(AdmittedSize(2, Piece(256)), Waiting(256, 1, Piece(256), ending=True, lost=lost),
                          [AdmittedSize(count, Piece(256)) for count in held])
        assert stands is not None and stands.rows == rows, (left, took)


def test_a_server_reads_its_prompts_as_loses_them_the_least():
    """`prepare` compiles the count of prompts a full burst takes a step (`Padding`), and a server runs the
    best it has compiled until a better has paid for its compile. One whose caller names its `admission` takes
    as many as that. A short prompt beside a long one prefilled in pieces draws before that ends, whatever the
    seconds say; and one of 300 tokens beside seven rows that draw goes in 256 of them and 64, not in 512.
    Each draws what it draws alone."""
    # Each draws long enough that few prompts come while eight are read.
    lone, requests = task(GREEDY, capacity=128), [(str(at) * (1 + at % 3), 40) for at in range(8)]
    server, named = (Server.from_task(lone, slots=8, capacity=128, admission=admission)
                     for admission in (None, 8))
    for each, compiled in ((server, {1, 4}), (named, {1, 8})):
        each.prepare([3])
        assert {size.rows for size in each.programs.over.admits} == compiled

    def drew(drawing: float, prompt: float | Mapping[int, float], server: Server = server) -> list[int]:
        """How many of the eight requests, come together, have drawn, each time more have."""
        tickets, drawn = submitted(clocked(server, drawing, prompt), requests), []
        while server.busy:
            server.step()
            drawn.append(sum(bool(ticket.tokens) for ticket in tickets))
        assert_drawn_alone(tickets, lone, requests)
        return [count for count, _ in itertools.groupby(drawn) if count]

    assert (drew(64, 1), drew(1, 64), drew(1, 64, named)) == ([4, 8], [*range(1, 9)], [8])
    # All eight at once, which `prepare` compiled no step for: the best it did, while that compiles.
    server.programs.padding.compile_s = 0.0
    assert drew(10_000, 1) == [4, 8]
    server.programs.drained()
    assert drew(10_000, 1) == [8]
    # Three prompts lose 39 s one a step, 43 two and 40.5 at once: the least lies past a worse count.
    requests = requests[:3]
    assert drew(1, {64: 2, 128: 5, 256: 6.25}) == [1, 2, 3]

    # The pieces of a long prompt come back for each next step, and hold no short one to wait for them all.
    requests = [("1234567" * 12, 4), ("89", 4)]
    pieces = clocked(Server.from_task(lone, slots=2, capacity=128, chunk=16), 1, 64)
    tickets = long, short = submitted(pieces, requests)
    while not short.tokens:
        pieces.step()
    assert not long.tokens
    pieces.run()
    assert_drawn_alone(tickets, lone, requests)

    lone, requests = task(GREEDY, capacity=512), [*[(str(at), 40) for at in range(1, 8)], ("123" * 100, 4)]
    cuts = narrowing(Server.from_task(lone, slots=8, capacity=512, cache=DenseKV()))
    tickets = submitted(cuts, requests[:7])
    while not all(ticket.tokens for ticket in tickets):
        cuts.step()
    tickets += submitted(cuts, requests[7:], first=7)
    while not tickets[-1].done():
        stepped(cuts)
    # The short request was the only one to finish. The other seven keep drawing: its four
    # draws are not the lifetime of all eight. A second such prompt should take five lanes in
    # five calls, not pay for sixteen at once while its own program compiles.
    for _ in range(8):
        stepped(cuts)
    ledger, lane, held = cuts.programs.padding, serving_sizes.LEAST_PIECE, cuts.sizes.whole
    small, large = (AdmittedSize(rows, Piece(lane)) for rows in (1, 16))
    ledger.took.update({(None, held): 1.0, (small, held): 2.0, (large, held): 17.0})
    ledger.occupied = {0: cuts.slots}
    lost = ledger.lost_in_lanes([[5]], 7, 320, 1)
    waiting = Waiting(lane, lane, Piece(lane), ending=True, lost=lost)
    assert stand_in(AdmittedSize(8, Piece(lane)), waiting, (small, large)) == small
    while cuts.busy:
        stepped(cuts)
    # Both its pieces in one step's program, so it waited for one compile.
    assert {size.piece for size in sizes_run(cuts)} == {Piece(64), Piece(256, continues=True)}
    # What the next prompts' share of a step is told by: the tokens read of the one that ended, and its draws.
    assert (320, 4) in [(read, draws) for read, draws, _ in ledger.served[0]]
    assert_drawn_alone(tickets, lone, requests)


def test_prompts_in_a_forward_of_their_own_go_together_by_width_and_draw_at_once():
    """Prompts whose layers take no mixed step (`biased`, Inkling 2's attention) prefill in a forward of their
    own. Eight come together to a server prepared for them, short and long in turn: where a forward's fixed
    seconds outweigh its tokens', the four short go in the first step, none padded to a long one's width, and
    draw their first tokens in it, no row beside them fed; the long go in the next. Every count of rows a
    step could take of them is prepared, and the stepping thread compiles neither. A server whose caller
    names an admission of eight takes all eight in its first step, as it says it does.
    Each request draws what it draws alone, as it does admitted one a step."""
    lone = flow_task("biased")
    requests = [(tuple(1 + (at + place) % 9 for place in range(70 if at % 2 else 3 + at % 3)), 5)
                for at in range(8)]

    server = Server.from_task(lone, slots=8, capacity=128, cache=DenseKV())
    assert server.sizes.two_forwards
    server.prepare([3, 70])
    assert {(size.rows, size.piece.width, size.alone) for size in server.programs.over.admits} == set(
        itertools.product((1, 2, 4), (64, 128), (False, True)))
    clocked(server, 100, {64: 100, 128: 101, 256: 103, 512: 107, 1024: 115})
    with compiled_on_this_thread() as compiled:
        tickets = submitted(server, requests)
        server.step()
        server.step()
        assert [bool(ticket.tokens) for ticket in tickets] == [True, False] * 4
        server.step()
        assert all(ticket.tokens for ticket in tickets)
        server.run()
    assert not [name for name in compiled if "step" in name], compiled
    assert {(size.rows, size.piece.width, size.alone) for size in sizes_run(server)} == {
        (4, 64, True), (4, 128, False)}
    assert_drawn_alone(tickets, lone, requests)

    # Three slots seat a burst of three, a count no power of two is: a step of two whole prompts is ready too.
    odd = Server.from_task(lone, slots=3, capacity=128, cache=DenseKV())
    odd.prepare([3])
    assert {(size.rows, size.alone) for size in odd.programs.over.admits} == set(
        itertools.product((1, 2, 3), (False, True)))
    pair = requests[0:4:2]
    with compiled_on_this_thread() as compiled:
        tickets = submitted(odd, pair)
        odd.run()
    assert not [name for name in compiled if "step" in name], compiled
    assert (2, 64, True) in {(size.rows, size.piece.width, size.alone) for size in sizes_run(odd)}
    assert_drawn_alone(tickets, lone, pair)

    # A pool of pages too few for every row at capacity replays a preempted prompt wider than it began: a
    # short prompt is whole at its own width as at its replay's, every count of it prepared at both.
    paged = Server.from_task(lone, slots=8, capacity=128, cache=PagedKV(page_size=16, pages=32))
    paged.prepare([60])
    assert {size.rows for size in paged.programs.over.admits if size.piece.width == 64} == {1, 2, 4, 8}

    named = Server.from_task(lone, slots=8, capacity=128, admission=8, cache=DenseKV())
    tickets = submitted(named, requests)
    named.step()
    named.step()
    assert all(ticket.tokens for ticket in tickets)
    named.run()
    assert {(size.rows, size.piece.width) for size in sizes_run(named)} == {(8, 128)}
    assert_drawn_alone(tickets, lone, requests)

    one = Server.from_task(lone, slots=8, capacity=128, admission=1, cache=DenseKV())
    assert_drawn_alone(served(one, requests), lone, requests)
    assert {size.rows for size in sizes_run(one)} == {1}


def test_the_prompt_seated_first_sets_a_steps_width_whichever_process_seated_it():
    """Each process of a server counts the rows it seats itself, so the seats of one that seated few are low.
    The step takes the width of the prompt that has waited longest by the count the processes share: a long
    one of a busy process goes before a short one an idle process seated after it, which rides along where
    rows are left over, and is not passed over by every such prompt the idle process seats. The count is of
    the rounds they seat in: a step that reads part of a long prompt and draws nothing is one, so a prompt
    seated after it comes after."""
    sizes = Server.from_task(flow_task("biased"), slots=2, capacity=128, cache=DenseKV()).sizes

    def waits(tokens: int, seat: int, turn: tuple[int, int]) -> list[NextPiece]:
        return [NextPiece(0, tokens, tokens, 0, tokens, (), seat, turn)]

    idle, busy = waits(3, seat=2, turn=(9, 0)), waits(70, seat=500, turn=(4, 1))
    assert sizes.bucketed({0: idle, 1: busy}) == ({0: idle, 1: busy}, {0: 0, 1: 1})
    # Seated in one round, each the first its process seated in it: the lower group's goes first.
    assert sizes.bucketed({0: waits(3, 2, (4, 0)), 1: waits(70, 500, (4, 0))})[1] == {0: 1}

    server = Server.from_task(flow_task("depths"), slots=2, capacity=128, chunk=16, repeatable=True,
                              cache=DenseKV())
    submitted(server, [(tuple(1 + at % 9 for at in range(60)), 2)])
    server.step()
    assert server.steps == 0
    submitted(server, [((1, 2, 3), 2)], first=1)
    server.step()
    long, short = sorted(server._rows.values(), key=lambda row: len(row.prompt), reverse=True)
    assert long.prefilled < len(long.prompt) and long.turn < short.turn


def test_a_policy_that_reads_its_rows_tokens_beside_others_alone_is_handed_their_prompts():
    """A caller's transform may take one path for one row and another for several. One that draws each row's
    first prompt token again, where it draws several, does so from its first draw to its last: the server
    writes the prompts into its rows' histories though a step of one row reads none."""
    def opening(state, logits):
        if state.rows == 1:
            return logits
        rows = jnp.arange(state.rows)
        first = state.tokens[rows, jnp.argmax(state.valid, axis=1)]
        return jnp.full_like(logits, -jnp.inf).at[rows, first].set(0.0)

    server = Server.from_task(task(Sampling(logits=(opening,)), 64), slots=2, capacity=64, cache=DenseKV())
    tickets = served(server, [((3, 1, 2), 6), ((5, 6, 7, 8), 4)])
    assert [list(ticket.tokens) for ticket in tickets] == [[3] * 6, [5] * 4]


class ToldForwards(CausalTransformer):
    """A decoder that tells the tokens `[rows, width]` of each forward as it is traced, on any thread."""

    traced: ClassVar[list[tuple[int, ...]]] = []

    def hidden_and_mtp_inputs(self, tokens, *args, **kwargs):
        self.traced.append(tokens.shape)
        return super().hidden_and_mtp_inputs(tokens, *args, **kwargs)


def test_a_server_that_prepared_nothing_comes_to_run_lone_prompts_alone(unkept):
    """The first prompt of a server that prepared nothing waits for one compile, of a step that prompts beside
    drawing rows take too, whose rows' forward feeds none where none draws. Once those forwards have come to a
    compile's seconds, a step that holds none compiles behind it, and the lone prompts after run in that: its
    program, as it runs, forwards their pieces alone and feeds none of the rows, which the step it took the
    place of feeds. Each request draws what it draws alone."""
    lone, request = flow_task("biased"), ((1, 2, 3), 2)
    model = ToldForwards(**{field.name: getattr(lone.model, field.name) for field in dataclasses.fields(
        lone.model) if field.init and field.name not in ("parent", "name")})
    # Half of each step's 200 s are the rows' own; a compile takes 250 s.
    drawing, compile_s = 100.0, 250.0
    server = clocked(Server.from_task(dataclasses.replace(lone, model=model), slots=8, capacity=128,
                                      cache=DenseKV()), drawing, {64: 100, 128: 101, 256: 103})
    tickets, ran, saved = [], [], []
    steps = steps_run(server)
    model.traced.clear()
    for key in range(6):
        before = len(steps)
        tickets += served(server, [request], first=key)
        # The admitting steps this prompt's submission ran, each whether its pieces ran alone.
        ran.append({size.alone for size, _ in steps[before:] if size is not None})
        # What a lone step would have saved so far of the steps that ran in its place (`Padding.paid`): none
        # before its first, and none once its savings come to a compile's seconds, paid for and compiled.
        saved.append(sum(seconds for (size, _), seconds in server.programs.padding.spent.items()
                         if size is not None and size.alone))
        server.programs.drained()
        if not key:
            # The first prompt's step forwards the rows beside it, each its last draw: `[8, 1]`.
            assert (8, 1) in model.traced, model.traced
            model.traced.clear()
        server.programs.padding.compile_s = compile_s
    paid = next((at for at in range(1, len(saved)) if saved[at - 1] and not saved[at]), None)
    # Each prompt after the first saves the rows' own seconds by the clock, until the first whose savings come
    # to a compile's: paid there, neither sooner nor later, its step compiled behind it and run at the next
    # prompt and every one after, none padded in its place.
    assert paid == math.ceil(compile_s / drawing), saved
    assert saved[:paid] == [at * drawing for at in range(paid)], saved
    assert ran == [{at > paid} for at in range(len(ran))], (saved, ran)
    # What compiled after the first step, the lone prompts' step that ran: its forwards the pieces' alone,
    # none feeding the rows.
    assert model.traced and (8, 1) not in model.traced, model.traced
    assert_drawn_alone(tickets, lone, [request] * 6)


def test_a_prompt_that_reads_pages_a_wider_one_writes_waits_for_it():
    """Three prompts together over shared pages: a short one, a long one, and one that begins with the long
    one's first pages and goes on for a few tokens. The third is padded to the first's width, and goes no
    sooner than the long one that writes the pages it reads: each request draws what it draws alone."""
    lone, shared = flow_task("biased"), tuple(1 + place % 9 for place in range(64))
    requests = [((3, 1, 2), 5), ((*shared, 9, 8, 7, 6, 5, 4), 5), ((*shared, 2, 4), 5)]
    server = clocked(Server.from_task(lone, slots=4, capacity=128, cache=PagedKV(
        page_size=4, pages=128, prefix_cache=True)), 100, {64: 100, 128: 101, 256: 103, 512: 107})
    assert server.sizes.two_forwards
    tickets = served(server, requests)
    assert server.prefix_hits == len(shared)
    assert_drawn_alone(tickets, lone, requests)


@pytest.mark.parametrize("kind", ["plain", "biased"])
def test_a_server_makes_no_call_past_the_one_its_rows_budgets_end_in(kind):
    """Requests that end by their budgets alone take as many iterations as the longest of them draws: the
    host knows as it makes the call whose draws spend the last of them, and launches none behind it. A
    request that waits is seated once that call is read, in the same step."""
    lone = flow_task(kind)
    server = Server.from_task(lone, slots=2, capacity=64, admission=2, cache=DenseKV())
    requests = [((1, 2, 3), 6), ((4, 5, 6), 3)]
    tickets = served(server, requests)
    assert server.steps == 6
    behind = [((7, 8), 2), ((9, 1), 2), ((2, 3), 2)]
    tickets += served(server, behind, first=len(requests))
    assert server.steps == 6 + 2 + 2
    assert_drawn_alone(tickets, lone, [*requests, *behind])


def test_rows_draw_on_while_the_step_a_longer_one_needs_compiles_behind_them(crossover):
    """A server that prepared nothing: a row that draws past the slots its first decoding steps read runs the
    step of every slot, already compiled, until the shorter one it needs has compiled behind it; and beside a
    prompt longer than any step has admitted, the rows seated draw on as the step that takes it compiles, the
    stepping thread compiling none. A lone prompt beside them of a length two were admitted together at waits
    on none: the step that took the two takes it, its own compiling behind. Every request draws what it draws
    alone."""
    lone, server, [(prompt, budget)] = long_rows(1, crossover)
    read_to, waited = narrowing(server).sizes.read_to, []

    def watched(said, *, counted):
        """What the next decoding step reads, kept where a step waits on it."""
        held = read_to(said, counted=counted)
        if held not in {*server.programs.over.decodes, server.sizes.whole}:
            waited.append(held)
        return held

    server.sizes.read_to = watched
    for text in (prompt, prompt[:100]):
        tickets = submitted(server, [(text, budget)])
        while server.busy:
            stepped(server)
        assert_drawn_alone(tickets, lone, [(text, budget)])
    assert not waited
    reaches = {call.placement.reach for call in server.programs.calls.values() if call.admission is None}
    assert None in reaches and len(reaches) > 1

    lone, requests = task(GREEDY, capacity=128), [("12", 100), ("7" * 100, 8)]
    server = Server.from_task(lone, slots=2, capacity=128, admission=1)
    tickets = submitted(server, requests[:1])
    server.step()
    server.step()
    tickets += submitted(server, requests[1:], first=1)
    ran = server.steps
    with compiled_on_this_thread() as compiled:
        server.step()
        waiting = [row for row in server._rows.values() if row.prefilled < len(row.prompt)]
        assert server.steps == ran + 1 and len(waiting) == 1
        server.run()
    assert not [name for name in compiled if "step" in name], compiled
    assert_drawn_alone(tickets, lone, requests)

    requests = [("12", 60), ("34", 60), ("56", 8)]
    server = Server.from_task(lone, slots=4, capacity=128, admission=2)
    tickets = submitted(server, requests[:2])
    server.step()
    server.step()
    tickets += submitted(server, requests[2:], first=2)
    with compiled_on_this_thread() as compiled:
        server.step()
        assert [row.prefilled == len(row.prompt) for row in server._rows.values()] == [True] * 3
        server.run()
    assert not [name for name in compiled if "step" in name], compiled
    assert_drawn_alone(tickets, lone, requests)


@pytest.mark.usefixtures("unshared")
@pytest.mark.mesh(devices=2)
def test_a_pools_steps_run_the_rows_that_are_busy_and_move_the_last_ones_down():
    """Four drafted rows of a recurrent stack over a pool split between two groups, the first two ending long
    before the last: those move down to their group's first slots, a call in flight as they do, and the steps
    then run a row a group; prompts that come one at a time later are admitted in steps of one. The stepping
    thread compiles no move. Every request draws what it draws alone, its key, its recurrent state and its
    drafter's moved with it."""
    lone = flow_task("hybrid depths")
    requests = [([1 + key, 2, 3], 3 if key < 2 else 40) for key in range(4)]
    later = [([9, 8, 7, 6], 3), ([5, 4], 3), ([3, 1, 2], 3), ([6], 3)]
    server = narrowing(Server.from_task(placed(lone, MESHES["groups"]()), slots=4, capacity=64,
                                        cache=PagedKV(page_size=4, pages=80, prefix_cache=False)))

    def ended() -> list[list[int]]:
        """The slots its rows held after each step to their end, each step's compile behind it waited for."""
        held = []
        while server.busy:
            stepped(server)
            held.append(sorted(row.slot for row in server._rows.values()))
        return held

    tickets = submitted(server, requests)
    with compiled_on_this_thread() as compiled:
        assert [slots for slots in ended() if len(slots) == 2][-1] == [0, 2]
        for key, request in enumerate(later, len(requests)):
            tickets += submitted(server, [request], first=key)
            ended()
    assert compiled and not [name for name in compiled if "moved" in name]
    # Rows at their own counts of a loop's passes run every row.
    said = [{"reach": 5, "deepest": 1, "rows": 1, "running": 1, "decodes": []}]
    assert server.sizes.read_to(said, counted=True).rows == server.sizes.group
    calls = {(call.size is not None, call.placement.rows) for call in server.programs.calls.values()}
    assert calls >= {(False, None), (False, 1), (True, 1)}, calls
    assert_drawn_alone(tickets, lone, [*requests, *later])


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


def test_a_server_reads_its_devices_room_at_each_admission():
    """Four prompts a server admitted together, which compiled the one step that takes them whole and none to
    judge its room by; the memory its device had then taken by another since: the next four go in fewer at a
    time (row 19435), and one too long for what is left in pieces, every request drawing what it draws alone;
    and once it is given back, four together and the long one whole again."""
    lone = task(GREEDY, capacity=1024)
    server = Server.from_task(lone, slots=4, capacity=1024, admission=4)
    four, long = [(str(digit) * 40, 4) for digit in range(1, 5)], [("1234567" * 80, 4)]

    def admitted(requests) -> list[AdmittedSize]:
        server.programs.calls.clear()
        assert_drawn_alone(served(server, requests), lone, requests)
        return sizes_run(server)

    def together() -> int:
        return max(size.rows for size in admitted(four))

    def widest() -> int:
        return max(size.piece.width for size in admitted(long))

    with stand_in_gpus(jax.devices()[:1], 1 << 40, share=1.0):
        assert {(size.rows, size.piece.continues) for size in admitted(four)} == {(4, False)}
        assert {size.rows for size in server.programs.over.placed} == {4}
    for measured, whole, sizes in ((together, 4, ((1, 40), (4, 40))), (widest, 560, ((1, 64), (1, 560)))):
        assert measured() >= whole
        limit = sum(admission_bytes(server, *size) for size in sizes) // 2
        with stand_in_gpus(jax.devices()[:1], limit, share=1.0):
            assert measured() < whole
        assert measured() >= whole


def admits(lowered: jax.stages.Lowered, rows: int, width: int = 64) -> bool:
    """Whether `lowered` is a step that admits `rows` prompts of `width` tokens."""
    return any(leaf.shape == (rows, width) for leaf in jax.tree.leaves(lowered.args_info))


def refused_for_memory(monkeypatch, refuses) -> tuple[type[Exception], dict]:
    """XLA's compiler refusing each lowering that `refuses` says for the devices' memory, as a TPU's does
    before the program runs, and after the votes its process takes with a pool's others to compile it: the
    error, and what it states of its cause."""
    from dew.nn.kernels import compiling

    compiled = jax.stages.Lowered.compile
    failure = compiling.payload_type(compiling.MEMORY_ALLOCATION_FAILURE)(
        device_ordinal=-1, requested_bytes=0, host=False, allocator="BFC")
    stated = {compiling.MEMORY_ALLOCATION_FAILURE: failure.SerializeToString()}

    class Refused(jax.errors.JaxRuntimeError):
        """XLA's refusal of a program, as it states it."""

        error_code_string = "RESOURCE_EXHAUSTED"
        payloads = property(lambda self: stated)

    def refusing(lowered, *args, **options):
        executable = compiled(lowered, *args, **options)
        if refuses(lowered):
            raise Refused("the program does not fit")
        return executable

    monkeypatch.setattr(jax.stages.Lowered, "compile", refusing)
    return Refused, stated


@pytest.mark.usefixtures("unshared")
def test_a_step_too_large_for_its_devices_to_compile_admits_fewer_rows(monkeypatch):
    """Four prompts, on devices whose compiler refuses the step that takes them all for the devices' memory,
    as a TPU's does before the step runs: the server goes on with fewer at a time, each request drawing what
    it draws alone, and prepares for more prompts without that step. It asks for that one again only where its
    devices have more to give than it was ever refused in, and runs it once it compiles. A compile that fails
    otherwise raises."""
    lone, four = task(GREEDY, capacity=128), [(str(digit) * 40, 4) for digit in range(1, 5)]
    asked, short, turned, stepping = [0], [True], threading.Event(), threading.get_ident()

    def refuses(lowered):
        if admits(lowered, 4):
            asked[-1] += 1
            return bool(short)
        if threading.get_ident() != stepping:
            assert turned.wait(240)
        return False

    refused, stated = refused_for_memory(monkeypatch, refuses)
    on = functools.partial(stand_in_gpus, jax.devices()[:1], share=1.0)
    with on(1 << 40):
        server = narrowing(Server.from_task(lone, slots=4, capacity=128, admission=4))
        assert_drawn_alone(served(server, four), lone, four)
    # Room that comes and goes, as a step's own arrays do, asks for it again, once no other compiles behind
    # the steps: that one ends as the room is gone, so it compiles as the room comes back, once, and not in
    # room it was refused in already (row 19998).
    for more in (1 << 30, 0, 1 << 30, 0):
        asked.append(0)
        with on((1 << 40) + more):
            assert_drawn_alone(served(server, four), lone, four)
            turned.set()
            server.programs.drained()
    assert max(size.rows for size in sizes_run(server)) < 4
    assert [compiles > 0 for compiles in asked] == [True, False, False, True, False], asked
    with on(1 << 40):
        server.prepare([40])
        assert {size.rows for size in server.programs.over.admits} == {1, 2}
        stated.clear()
        failing = Server.from_task(lone, slots=4, capacity=128, admission=4)
        submitted(failing, four)
        with pytest.raises(refused):
            failing.run()
    short.clear()
    for _ in range(2):
        with on(1 << 41):
            assert_drawn_alone(served(server, four), lone, four)
            server.programs.drained()
    assert max(size.rows for size in sizes_run(server)) == 4
    _check_promoted_overlapping_subsets()


def _check_promoted_overlapping_subsets() -> None:
    """Overlapping subsets on cap=1: A on (0,1,2) behind on 0/1 & awaited on 2, foreground B on (0,1);
    deliver B's vote first on rank 0 and A's first on rank 1 so both must enter XLA without deadlock."""
    from dew.nn.kernels import admission

    ranks = [admission.CompileSlots(lambda: 1, available_memory=lambda: 100) for _ in range(3)]
    a_reserved = [threading.Event(), threading.Event()]
    b0_committed, a1_committed = threading.Event(), threading.Event()
    vote_a_bar, vote_b_bar, xla_a_bar, xla_b_bar = (threading.Barrier(n) for n in (3, 2, 3, 2))
    failures: list[BaseException] = []

    def held_on(rank_slots, key, vote, *, xla_bar: threading.Barrier,
                entered: threading.Event | None = None, awaited: bool = False) -> None:
        try:
            ctx = admission.behind(aw := admission.Behind[None]()) if awaited else contextlib.nullcontext()
            if awaited:
                aw.awaited = True
            with ctx, rank_slots.held_collective(reserved=30, order_key=key, agree_all=vote):
                assert rank_slots._waited + rank_slots._tentative_waited <= 1
                assert rank_slots._behind + rank_slots._tentative_behind <= 1
                if entered is not None:
                    entered.set()
                xla_bar.wait(timeout=5)
        except BaseException as exc:
            failures.append(exc)

    def make_vote(bar: threading.Barrier, mark: threading.Event | None = None,
                  hold: threading.Event | None = None):
        def _vote(_phase: str, word: str) -> list[str]:
            assert json.loads(word[2:])[0]
            if mark is not None:
                mark.set()
            bar.wait(timeout=5)
            assert hold is None or hold.wait(5), "opposite delivery gate timed out"
            return [word, "= [true, true, false, true]"]
        return _vote

    workers = [threading.Thread(target=fn, daemon=True) for fn in (
        lambda: held_on(ranks[0], (1, "ov-a", "a"), make_vote(vote_a_bar, a_reserved[0], b0_committed),
                        xla_bar=xla_a_bar),
        lambda: held_on(ranks[1], (1, "ov-a", "a"), make_vote(vote_a_bar, a_reserved[1]),
                        xla_bar=xla_a_bar, entered=a1_committed),
        lambda: held_on(ranks[0], (0, "ov-b", "b"), make_vote(vote_b_bar),
                        xla_bar=xla_b_bar, entered=b0_committed),
        lambda: held_on(ranks[1], (0, "ov-b", "b"), make_vote(vote_b_bar, hold=a1_committed),
                        xla_bar=xla_b_bar),
        lambda: held_on(ranks[2], (1, "ov-a", "a"), make_vote(vote_a_bar),
                        xla_bar=xla_a_bar, awaited=True))]
    workers[0].start()
    workers[1].start()
    assert a_reserved[0].wait(5) and a_reserved[1].wait(5)
    assert ranks[0]._tentative_behind == 1 and ranks[1]._tentative_behind == 1
    for worker in workers[2:]:
        worker.start()
    for worker in workers:
        worker.join(5)
        assert not worker.is_alive(), "overlapping-subset promoted collective deadlocked on opposite delivery"
    assert not failures and all(s._total_active() == 0 and s._total_reserved() == 0 for s in ranks)
    # When the foreground lane is free on unanimous promotion, the ticket transfers into `_waited` cleanly.
    free_in, free_rel, step_in, step_rel = (threading.Event() for _ in range(4))
    free_counts: list[tuple[int, int]] = []
    solo = admission.CompileSlots(lambda: 1)

    def run_free() -> None:
        with solo.held_collective(reserved=0, order_key=(1, "", "free"),
                                  agree_all=lambda _p, word: [word, "= [true, true, false, true]"]):
            free_counts.append((solo._waited, solo._behind))
            free_in.set()
            assert free_rel.wait(5)

    def run_step() -> None:
        with solo.held(reserved=0):
            step_in.set()
            step_rel.wait(5)

    t_free, t_step = (threading.Thread(target=fn, daemon=True) for fn in (run_free, run_step))
    try:
        t_free.start()
        assert free_in.wait(5) and free_counts == [(1, 0)]
        t_step.start()
        time.sleep(0.05)
        assert not step_in.is_set()
        free_rel.set()
        t_free.join(5)
        assert step_in.wait(5)
        step_rel.set()
        t_step.join(5)
    finally:
        free_rel.set()
        step_rel.set()
    assert solo._total_active() == 0
    _check_anchor_failure_and_late_awaited(admission)


def _wait_enrolled(slots) -> None:
    """Block until one waiter has enrolled in `slots._waiting`."""
    deadline = time.monotonic() + 5
    while slots._waiting < 1 and time.monotonic() < deadline:
        time.sleep(0.002)
    assert slots._waiting == 1


def _two_peer_barrier():
    """Return `(exchange, peer1_entered)` for a two-peer ordered word exchange."""
    entered, lock, done = threading.Event(), threading.Lock(), threading.Event()
    words, arrived = ["", ""], [0]

    def exchange(slot: int, word: str) -> list[str]:
        with lock:
            words[slot] = word
            arrived[0] += 1
            if slot == 1:
                entered.set()
            if arrived[0] == 2:
                done.set()
        assert done.wait(5), "two-peer admission rendezvous deadlocked"
        return list(words)

    return exchange, entered


def _check_rank_local_anchor_failure(admission) -> None:
    """Rank-local anchor failures unwind all peers through `_coordination.agreed_values` on both the pool
    `_round` path and an injected round transport, preserving noncontiguous `peers` identity (21599)."""
    from dew import _coordination

    peers = (2, 5)

    def fail_mem() -> int:
        raise OSError("cgroup memory unavailable")

    def run_case(*, injected: bool) -> None:
        r0 = admission.CompileSlots(lambda: 1, available_memory=fail_mem)
        r1 = admission.CompileSlots(lambda: 1, available_memory=lambda: 100)
        exchange, r1_in_vote = _two_peer_barrier()
        local_slot = threading.local()
        outcomes: list[BaseException | None] = [None, None]

        def run_peer(slot: int, slots) -> None:
            local_slot.slot = slot
            transport = (lambda _p, word, s=slot: exchange(s, word)) if injected else None
            try:
                with slots.held_collective(reserved=30, order_key=(1, "", "boom"),
                                           peers=peers, agree_all=transport):
                    pass
            except BaseException as failure:
                outcomes[slot] = failure

        with pytest.MonkeyPatch.context() as mp:
            if not injected:
                mp.setattr(_coordination, "publish_failure", lambda *_a, **_k: False)
                mp.setattr(_coordination, "_round",
                           lambda word, _phase, *, published=False: exchange(local_slot.slot, word))
            t1 = threading.Thread(target=run_peer, args=(1, r1), daemon=True)
            t0 = threading.Thread(target=run_peer, args=(0, r0), daemon=True)
            t1.start()
            assert r1_in_vote.wait(5) and r1._tentative_behind == 1 and r1._tentative_reserved == 30
            t0.start()
            t0.join(5)
            t1.join(5)
        peer_err = outcomes[1]
        assert isinstance(outcomes[0], OSError) and isinstance(peer_err, _coordination.PeerFailure)
        assert peer_err.rank == 2
        with _coordination.within(peers):
            assert _coordination._heard(outcomes[0])
        assert all(s._tentative_behind == 0 and s._tentative_waited == 0
                   and s._total_active() == 0 and s._total_reserved() == 0
                   and not s._pending_collective for s in (r0, r1))

    run_case(injected=False)
    run_case(injected=True)
    _check_replace_rss_failure_unwinds_and_wakes(admission, peers)


def _check_clean_pooled_release_nonfallible(admission, slots, fail_once: list[bool]) -> None:
    """Clean pooled `compiled_behind(..., collective=True)` completion followed by `Admission.close()`
    release under a failing `_process_memory` sampler succeeds cleanly without failing the future (21622)."""
    from dew.inference.engine import compiled_behind
    from dew.nn.kernels import compiling

    def clean_work() -> str:
        compiling._ordered_attempts(
            ["p"], (contextlib.nullcontext,), [0], [], lambda _t: compiling.Attempt(None),
            collective_bytes=20)
        fail_once[0] = True
        return "compiled"

    with admission.using_slots(slots):
        t_clean, f_clean = compiled_behind(
            contextlib.nullcontext, clean_work, name="pooled-clean-release", collective=True)
        assert f_clean.result(timeout=10) == "compiled"
        t_clean.join(10)
    assert fail_once[0], "Admission.close() release must not invoke _process_memory()"
    fail_once[0] = False


def _check_replace_rss_failure_unwinds_and_wakes(admission, peers: tuple[int, int]) -> None:
    """Release invalidates `_rss_baseline` without calling `_process_memory()` (keeping release non-fallible
    across pooled `Admission.close()`), wakes blocked waiters, and refreshes the baseline on the next agreed
    admission while unwinding peers via `_coordination.agreed_values` if that admission's sample fails
    (rows 21613, 21622)."""
    from dew import _coordination
    avail, rss, fail_once = [100], [0], [False]

    def sample_rss() -> int:
        if fail_once[0]:
            fail_once[0] = False
            raise OSError("proc statm unavailable")
        return rss[0]

    r0 = admission.CompileSlots(lambda: 2, available_memory=lambda: avail[0], process_memory=sample_rss)
    r1 = admission.CompileSlots(lambda: 2, available_memory=lambda: 100)
    sibling = r0.acquire(reserved=20)
    retired = r0.acquire(reserved=20)
    rss[0], avail[0], fail_once[0] = 20, 28, True
    retired.release()
    assert fail_once[0], "release() must not call _process_memory()"
    fail_once[0] = False
    with admission._CHANGED:
        assert r0._rss_baseline is None and not r0._fits_memory(20) and r0._rss_baseline == 20
    avail[0] = 100
    extra = r0.acquire(reserved=0)
    direct_in = threading.Event()
    t_dir = threading.Thread(target=lambda: (r0.acquire(reserved=0).release(), direct_in.set()), daemon=True)
    t_dir.start()
    _wait_enrolled(r0)
    assert not direct_in.is_set()
    fail_once[0] = True
    extra.release()
    assert direct_in.wait(5) and fail_once[0]
    fail_once[0] = False
    t_dir.join(5)
    _check_clean_pooled_release_nonfallible(admission, r0, fail_once)

    # 4. Two-peer `replace` where release wakes waiter immediately (non-fallibly) and the subsequent
    # agreed `_fits_budget_locked()` RSS sample fails unwinds peer with `PeerFailure(rank=peers[0])`.
    replaced = r0.acquire(reserved=20)
    waiter_in, hold_vote, vote_seen = threading.Event(), threading.Event(), threading.Event()
    exchange, r1_in_vote = _two_peer_barrier()
    outcomes: list[BaseException | None] = [None, None]

    def run_peer(slot: int, slots, prior=None) -> None:
        key = (1, "", "replace-rss")

        def transport(_p: str, word: str) -> list[str]:
            if slot == 0:
                vote_seen.set()
                assert hold_vote.wait(5), "vote release gate timed out"
            return exchange(slot, word)

        vote = admission._collective_vote(key, peers=peers, agree_all=transport)
        try:
            ticket = slots.acquire_collective(reserved=40, order_key=key, vote=vote, replace=prior)
            ticket.release()
        except BaseException as failure:
            outcomes[slot] = failure

    waiter = threading.Thread(target=lambda: (r0.acquire(reserved=20).release(), waiter_in.set()),
                              daemon=True)
    t1 = threading.Thread(target=run_peer, args=(1, r1), daemon=True)
    t0 = threading.Thread(target=run_peer, args=(0, r0, replaced), daemon=True)
    try:
        waiter.start()
        _wait_enrolled(r0)
        assert not waiter_in.is_set()
        fail_once[0] = True
        t1.start()
        assert r1_in_vote.wait(5) and r1._tentative_behind == 1
        t0.start()
        assert vote_seen.wait(5)
        assert waiter_in.wait(5), "replace release must wake waiter while rank 0 is still inside vote()"
        waiter.join(5)
        hold_vote.set()
        t0.join(5)
        t1.join(5)
    finally:
        fail_once[0] = False
        hold_vote.set()
        sibling.release()
        replaced.release()
    peer_err = outcomes[1]
    assert isinstance(outcomes[0], OSError) and isinstance(peer_err, _coordination.PeerFailure)
    assert peer_err.rank == peers[0]
    assert all(s._tentative_behind == 0 and s._tentative_waited == 0
               and s._total_active() == 0 and s._total_reserved() == 0
               and not s._pending_collective for s in (r0, r1))


def _check_anchor_failure_and_late_awaited(admission) -> None:
    """Mid-vote and post-commit local `Behind.awaited` transitions retain foreground occupancy (21600)."""
    _check_rank_local_anchor_failure(admission)

    def assert_blocks_foreground(slot_owner, release: threading.Event) -> None:
        gate = threading.Event()

        def probe() -> None:
            with slot_owner.held(reserved=0):
                gate.set()

        contender = threading.Thread(target=probe, daemon=True)
        contender.start()
        time.sleep(0.05)
        assert not gate.is_set()
        release.set()
        assert gate.wait(5)
        contender.join(5)

    mid, mid_leaves = admission.CompileSlots(lambda: 1), admission.Behind[None]()
    mid_in, mid_rel = threading.Event(), threading.Event()
    mid_counts: list[tuple[int, int, int]] = []

    def mid_vote(_p: str, word: str) -> list[str]:
        assert json.loads(word[2:])[0]
        mid_leaves.awaited = True
        return [word]

    def run_mid() -> None:
        with admission.behind(mid_leaves), mid.held_collective(
                reserved=0, order_key=(1, "", "mid"), agree_all=mid_vote):
            mid_counts.append((mid._waited, mid._behind, mid._promoted_behind))
            mid_in.set()
            assert mid_rel.wait(5)

    t_mid = threading.Thread(target=run_mid, daemon=True)
    try:
        t_mid.start()
        assert mid_in.wait(5) and mid_counts == [(1, 0, 0)]
        assert_blocks_foreground(mid, mid_rel)
        t_mid.join(5)
    finally:
        mid_rel.set()
    assert mid._total_active() == 0 and mid._promoted_behind == 0

    late, late_leaves = admission.CompileSlots(lambda: 1), admission.Behind[None]()
    late_in, late_rel = threading.Event(), threading.Event()

    def run_late() -> None:
        with admission.behind(late_leaves), late.held_collective(
                reserved=0, order_key=(1, "", "late"), agree_all=lambda _p, word: [word]):
            late_in.set()
            assert late_rel.wait(5)

    t_late = threading.Thread(target=run_late, daemon=True)
    try:
        t_late.start()
        assert late_in.wait(5) and late._behind == 1 and late._promoted_behind == 0
        late_leaves._waited_on()
        assert late._promoted_behind == 1 and not late_leaves._tickets
        assert_blocks_foreground(late, late_rel)
        t_late.join(5)
    finally:
        late_rel.set()
    assert late._total_active() == 0 and late._promoted_behind == 0 and not late_leaves._tickets


@pytest.mark.usefixtures("unshared")
def test_a_step_refused_among_several_leaves_the_others_to_serve(monkeypatch):
    """Devices whose compiler refuses every step of several prompts for their memory, where several compile
    together: a server prepares for prompts of two widths, one that has compiled nothing takes two prompts in
    pieces of two widths, each with the steps that take one prompt."""
    widths = (64, 128, 256)
    refused_for_memory(monkeypatch, lambda lowered: any(
        admits(lowered, rows, width) for rows in (2, 4) for width in widths))
    with stand_in_gpus(jax.devices()[:1], 1 << 40, share=1.0):
        lone = task(GREEDY, capacity=192)
        prepared = Server.from_task(lone, slots=4, capacity=192)
        prepared.prepare([40, 100])
        compiled = {(size.rows, size.piece.width) for size in prepared.programs.over.admits}
        assert compiled == {(1, 64), (1, 128)}
        cold = Server.from_task(lone, slots=4, capacity=192, chunk=128)
        pieces = [(str(digit) * 140, 4) for digit in (1, 2)]
        assert_drawn_alone(served(cold, pieces), lone, pieces)


def test_a_server_that_has_served_prepares_a_step_of_one_row_and_of_every_one():
    """`Server.prepare` once a burst of four has compiled the step that takes them: it compiles the step of
    one row and that of as many as its `admission` names, neither passed over for the one that could take its
    rows."""
    lone, four = task(GREEDY, capacity=128), [(str(digit) * 40, 4) for digit in range(1, 5)]
    with stand_in_gpus(jax.devices()[:1], 1 << 40, share=1.0):
        server = Server.from_task(lone, slots=8, capacity=128, admission=8)
        served(server, four)
        server.prepare([40])
        whole = {size.rows for size, held in server.programs.over.admits.items()
                 if server.sizes.whole in held}
    assert whole == {1, 4, 8}


@pytest.mark.usefixtures("unshared")
@pytest.mark.parametrize("stated", [True, False], ids=["memory-stated", "none-stated"])
def test_lone_prompts_after_a_burst_run_in_its_step_while_their_own_compiles(stated, monkeypatch):
    """Two prompts together, then two one after the other, each alone on the server: both run at once in the
    step that took the two, the step of one row compiling behind them all the while, on devices that state
    their memory and on ones that state none."""
    # Rows of a length of its own, so neither case's steps are compiled by the other.
    capacity = 128 if stated else 192
    lone, compiled, released = task(GREEDY, capacity=capacity), jax.stages.Lowered.compile, threading.Event()
    stepping = threading.get_ident()

    def slow(lowered, *args, **options):
        if admits(lowered, 1) and threading.get_ident() != stepping:
            released.wait(120)
        return compiled(lowered, *args, **options)

    monkeypatch.setattr(jax.stages.Lowered, "compile", slow)
    burst, turns = [("12" * 20, 8), ("34" * 20, 8)], [("56" * 20, 8), ("78" * 20, 8)]
    with stand_in_gpus(jax.devices()[:1], 1 << 40, share=1.0) if stated else contextlib.nullcontext():
        server = narrowing(Server.from_task(lone, slots=4, capacity=capacity, admission=4))
        served(server, burst)
        if server.programs.behind is not None:
            server.programs.behind[1].result()
        try:
            tickets = [served(server, [turn], first=key)[0] for key, turn in enumerate(turns)]
            assert server.programs.behind is not None and not server.programs.behind[1].done()
            assert {size.rows for size in sizes_run(server)} == {2}
        finally:
            released.set()
        server.programs.drained()
    assert_drawn_alone(tickets, lone, turns)


@pytest.mark.usefixtures("unshared")
@pytest.mark.parametrize("served_first, then", [(40, 200), (200, 40)], ids=["cut", "padded"])
def test_a_prompt_runs_in_a_compiled_step_of_another_width_while_its_own_compiles(
        served_first, then, monkeypatch):
    """A prompt whose own step is not compiled runs in the one an earlier prompt's width compiled, a longer
    one in pieces of that width and a shorter one padded to it, while every compile behind the steps is held
    back; once its own step has compiled, the next prompt of its length runs in that. Each draws what it draws
    alone."""
    lone, compiled, released = task(GREEDY, capacity=512), jax.stages.Lowered.compile, threading.Event()
    stepping = threading.get_ident()

    def slow(lowered, *args, **options):
        if threading.get_ident() != stepping:
            released.wait(120)
        return compiled(lowered, *args, **options)

    def turn(length, digits):
        return (digits * 100)[:length], 6

    def widths():
        return {size.piece.width for size in sizes_run(server)}

    monkeypatch.setattr(jax.stages.Lowered, "compile", slow)
    turns = [turn(served_first, "12"), *(turn(then, digits) for digits in ("34", "56", "78"))]
    server = narrowing(Server.from_task(lone, slots=2, capacity=512,
                                        cache=PagedKV(page_size=16, prefix_cache=True)))
    try:
        tickets = [served(server, [each], first=key)[0] for key, each in enumerate(turns[:2])]
        own, other = 256 if served_first > 64 else 64, 256 if then > 64 else 64
        assert widths() == {own}
    finally:
        released.set()
    server.programs.drained()
    for key in (2, 3):
        tickets += served(server, [turns[key]], first=key)
        server.programs.drained()
    assert widths() == {own, other}
    assert_drawn_alone(tickets, lone, turns)


def test_a_prompt_cancelled_before_its_prefill_leaves_none_reading_the_pages_it_was_to_write():
    """Three prompts seated together on a device with room to prefill one a step, the last two sharing their
    first two pages, which the third names as the second is to write them in the same step: the second
    cancelled once it is put off, the third writes those pages itself and draws what it draws alone."""
    from concurrent.futures import CancelledError

    lone, shared = task(Sampling(), capacity=1024), "1234567" * 20
    requests = [("9" * 130, 4), (shared + "1", 6), (shared + "2", 12)]
    serving = functools.partial(Server.from_task, lone, slots=4, capacity=1024,
                                cache=PagedKV(page_size=64, pages=64, prefix_cache=True))
    limit = sum(admission_bytes(serving(), rows, 141) for rows in (1, 2)) // 2
    with stand_in_gpus(jax.devices()[:1], limit, share=1.0):
        server = serving()
        tickets = submitted(server, requests)
        server.step()
        assert server.occupancy == 3 and server.rows.chunk is None
        server.cancel(tickets[1])
        server.run()
    with pytest.raises(CancelledError):
        tickets[1].result()
    for key in (0, 2):
        assert_drawn_alone([tickets[key]], lone, [requests[key]], first=key)


def test_pieces_that_end_no_prompt_are_admitted_by_the_room_their_own_step_takes():
    """A prompt's first piece, on a device a byte short of the step that drafts and verifies beside it, and
    with room for the one that runs it alone: the server runs it whole, no iteration after it, where it was
    priced by the step it does not run and cut shorter. The rest prefills once the device has room, in as many
    steps as where it always had, and the request draws what the lone call draws."""
    lone, requests = flow_task("depths"), [([*range(1, 10), 1, 2, 3, 4, 5], 9)]
    serving = functools.partial(Server.from_task, lone, slots=2, capacity=64, chunk=5,
                                cache=PagedKV(page_size=4, pages=40, prefix_cache=True))
    whole = serving()
    iterating, alone = (admission_bytes(whole, 1, 5, alone=held) for held in (False, True))
    assert alone < iterating

    def steps_to_draw(server, ticket) -> int:
        """The steps `server` takes until `ticket`'s first token is read."""
        taken = 0
        while not ticket.tokens:
            server.step()
            taken += 1
        return taken

    with stand_in_gpus(jax.devices()[:1], iterating - 1, share=1.0):
        server = serving()
        (ticket,) = submitted(server, requests)
        server.step()
        assert server.occupancy == 1 and server.steps == 0
    assert 1 + steps_to_draw(server, ticket) == steps_to_draw(whole, *submitted(whole, requests))
    server.run()
    assert_drawn_alone([ticket], lone, requests)


@pytest.mark.mesh(devices=2)
@pytest.mark.usefixtures("unshared")
@pytest.mark.parametrize("apart", [True, False], ids=["on devices of its own", "on the decoding device"])
def test_a_servers_steps_and_its_prefills_compile_within_the_room_their_own_devices_hold(apart):
    """A server prefilling on a mesh of its own, on GPUs of a gigabyte (`stand_in_gpus`): every program it
    compiles as it opens (its decoding step, `resident_formats`), from its first within the steps' room it
    sized on (`Programs.fitted`, `dew._cache.WORKSPACE`), traces within it, never the unbounded room of
    before it knew it, and its prefills within their own mesh's (`PrefillMesh.workspace`): what each of that
    mesh's devices holds less what of the server lies on it (`steps_room`), more than the decoding mesh's
    on a device of its own, which holds its copy of the weights alone, and the decoding mesh's own on the
    decoding device, which holds the weights, both copies, and the rows' cache. Each request draws what it
    draws alone."""
    rooms: list = []

    def heard(event: str, seconds: float, **named: object) -> None:
        if event == "/jax/core/compile/backend_compile_duration":
            rooms.append(_cache.WORKSPACE.value)

    lone, requests = task(GREEDY, capacity=128), [("1" * 40, 4)]
    jax.monitoring.register_event_duration_secs_listener(heard)
    try:
        with stand_in_gpus(jax.devices()[:2], 1 << 30, share=1.0):
            server = Server.from_task(lone, slots=2, capacity=128, prefill_mesh=MeshSpec().build(
                jax.devices()[1:2] if apart else jax.devices()[:1]))
            opened = list(rooms)
            assert_drawn_alone(served(server, requests), lone, requests)
    finally:
        jax.monitoring.unregister_event_duration_listener(heard)
    programs = server.programs
    assert programs.apart is not None and programs.workspace is not None
    # Every program it compiles from its first within the steps' room on (its opening steps), within it.
    assert programs.workspace in opened and None not in opened[opened.index(programs.workspace):], opened
    assert programs.apart.workspace in rooms[len(opened):]
    assert (programs.apart.workspace > programs.workspace) if apart else (
        programs.apart.workspace == programs.workspace)


@pytest.mark.mesh(devices=2)
def test_a_server_beside_a_prefill_mesh_admits_what_its_own_devices_have_room_for():
    """Prompts on a prefill mesh with room for them all, beside devices with room to seat fewer: the rows the
    prefill hands back, and the step that seats them, are judged where they land, so a step admits as many as
    fit there and each request draws what it draws alone; and a prompt whose rows they have no room for
    however short its piece fails for want of room once the piece was judged whole, cut and at its shortest,
    not at each half between. A piece that goes on over what its row holds counts those slots with what the
    step places on the prefill mesh, not with what the mesh holds already, though its copy of the weights has
    some the prefill never reads."""
    lone = task(GREEDY, capacity=1024)
    unread = {"params": {**lone.variables["params"], "unread": jnp.zeros((1 << 22,), jnp.float32)}}
    serving = functools.partial(Server.from_task, lone.bind(unread), slots=4, capacity=1024,
                                prefill_mesh=MeshSpec().build(jax.devices()[1:2]))
    roomy = serving()

    def lands(rows: int, width: int, *continues) -> tuple:
        return roomy.programs.terms(AdmittedSize(rows, Piece(width, *(continues or (width,)))))

    one, four, shortest = (sum(lands(*size)[1]) for size in ((1, 64), (4, 64), (1, 1)))
    assert shortest <= one < four
    requests = [(str(1 + at) * 40, 4) for at in range(4)]
    with stand_in_gpus(jax.devices()[:1], four - 1, share=1.0):
        server = serving()
        tickets = served(server, requests)
    assert max(size.rows for size in sizes_run(server)) < 4
    assert_drawn_alone(tickets, lone, requests)
    with stand_in_gpus(jax.devices()[:1], shortest - 1, share=1.0):
        server = serving()
        (ticket,) = served(server, [("7" * 500, 4)])
        with pytest.raises(MemoryError):
            ticket.result()
    assert len({size.piece.width for size in server.programs.over.placed}) <= 3

    (fresh, _), (going_on, _) = (roomy.programs.terms(AdmittedSize(1, piece)) for piece in (
        Piece(64, 64), Piece(64, 1024, continues=True)))
    held = jax.tree_util.tree_leaves_with_path(allocated_cache(lone.model, lone.variables, 1))
    lent = sum(leaf.nbytes for path, leaf in held if leaf_name(path) in ("cached_key", "cached_value"))
    assert 0 < lent < 1 << 24 and going_on[1] - fresh[1] >= lent


@pytest.mark.mesh(devices=2)
@pytest.mark.usefixtures("unshared")
def test_a_prefill_refused_on_a_mesh_of_its_own_is_asked_for_again_as_that_mesh_has_room(monkeypatch):
    """Two prompts whose prefill together the devices of a mesh of its own refuse for their memory, beside a
    server's with less to give throughout: the step that admits both runs once the prefill mesh has more. What
    was refused was held by the least room of either mesh, which none freed on the prefill's raised (row
    20035)."""
    lone, two, short = task(GREEDY, capacity=128), [(str(digit) * 40, 4) for digit in (1, 2)], [True]
    refused_for_memory(monkeypatch, lambda lowered: bool(short) and admits(lowered, 2))
    own, beside = jax.devices()[:1], jax.devices()[1:2]
    with stand_in_gpus(own, 1 << 39, share=1.0):
        with stand_in_gpus(beside, 1 << 40, share=1.0):
            server = narrowing(Server.from_task(lone, slots=2, capacity=128, admission=2,
                                                prefill_mesh=MeshSpec().build(beside)))
            assert_drawn_alone(served(server, two), lone, two)
            server.programs.drained()
        assert {size.rows for size in sizes_run(server)} == {1}
        short.clear()
        with stand_in_gpus(beside, 1 << 41, share=1.0):
            for _ in range(2):
                assert_drawn_alone(served(server, two), lone, two)
                server.programs.drained()
    assert max(size.rows for size in sizes_run(server)) == 2


@pytest.mark.mesh(devices=3)
def test_a_reload_that_cannot_place_its_weights_leaves_the_server_on_those_it_had():
    """A reload whose copy on the prefill mesh fails to place (row 19428) leaves both meshes on the weights
    they had: a row it found running, and requests after it admitted together as none was before, whose step
    is compiled and handed the weights then, draw what those weights draw; and the next reload serves the new
    ones."""
    from dew.inference.serving_apart import PrefillMesh

    class Full(PrefillMesh):
        """A prefill mesh with room for the weights it opens with alone."""

        opened = False

        def copied(self, variables):
            if self.opened:
                raise MemoryError("no room for a second copy")
            self.opened = True
            return super().copied(variables)

    lone = task(GREEDY, capacity=64)
    # Weights of zero draw token 0 whatever they read, where a tied decoder's drawn ones repeat its last.
    new = lone.bind(jax.tree.map(jnp.zeros_like, lone.variables))
    mesh = MeshSpec(fsdp=2).build(jax.devices()[1:3])
    server = Server.from_task(lone, slots=4, capacity=64, prefill_mesh=mesh)
    requests = [(PROMPTS[0], 12), *((prompt, 6) for prompt in PROMPTS[1:3])]
    tickets = submitted(server, requests[:1])
    for _ in range(4):
        server.step()
    held, server.programs.apart = server.programs.apart, Full(mesh, None, server.variables)
    with pytest.raises(MemoryError):
        server.reload(new.variables)
    server.programs.apart = held
    assert_drawn_alone(tickets + served(server, requests[1:], first=1), lone, requests)
    server.reload(new.variables)
    assert_drawn_alone(served(server, requests[1:2], first=1), new, requests[1:2], first=1)


def timed_depths(server, *, kept=False) -> dict[int, list]:
    """The tokens each row drafts in every block of the steps `server` times, by the steps' width."""
    from dew.inference.serving_kernel import joined
    ran, depths = server.programs.run, {}

    def watched(call, variables, resident, carried, **options):
        first = np.array(joined(resident, carried).decoder.acceptance)[None] if not kept else None
        failed, (*state, told) = ran(call, variables, resident, carried, **options)
        _, drawn = told.read(np.asarray(told.words))
        counts = (drawn.drawn.sum(axis=-1) if kept else
                  np.concatenate([first, drawn.acceptance[:-1]])[..., 2])
        depths.setdefault(call.placement.width or server.sizes.block, []).append(counts.tolist())
        return failed, (*state, told)

    server.programs.run = watched
    server.draft_price()
    server.programs.run = ran
    for runs in depths.values():
        assert all(run == runs[0] for run in runs)
    return {width: runs[0] for width, runs in depths.items()}


def priced(price: float, **options) -> TextGeneration:
    """The `depths` flow's task drafting blocks of three at `price` a further token (`Speculative.price`)."""
    lone = flow_task("depths")
    return dataclasses.replace(lone, sampling=dataclasses.replace(lone.sampling, strategy=Speculative(
        block=3, price=price, **options)))


def test_a_server_prices_a_draft_by_the_time_its_own_steps_take():
    """A server prices a further drafted token at its share of a step's time: it times its steps over a full
    cache, every row drafting as many tokens as the step is wide in every block of it (row 19706), on either
    side of a cache rebuild, writes none of the pages a prompt left, draws as before, and refuses to while a
    request runs or once released; a step whose device checks fail raises (row 19654)."""
    from jax.experimental import checkify

    from dew.inference.serving_kernel import joined

    lone = priced(0.3)
    server = Server.from_task(lone, slots=2, capacity=64,
                              cache=PagedKV(page_size=1, pages=60, prefix_cache=True))
    # Two prompts of 40 tokens over 60 pages: the second's begin where the first's end, over the pool's last.
    prompts = np.random.default_rng(0).integers(1, 10, (2, 40)).tolist()
    for prompt in prompts:
        served(server, [(prompt, 2)])
    left, hits = [(prompts[1], 16)], server.prefix_hits

    assert timed_depths(server) == {1: [[1, 1]], 3: [[3, 3]]}
    cache = joined(server._resident, server._carried).decoder.cache
    # Each row's furthest: a prediction depth's cache holds a token fewer.
    reached = np.max([np.reshape(leaf, (-1, 2)).max(0) for path, leaf in
                      jax.tree_util.tree_leaves_with_path(cache) if leaf_name(path) == CURSOR], axis=0)
    assert (reached > 64 - server.sizes.written).all(), reached
    assert_drawn_alone(served(server, left), lone, left)
    assert server.prefix_hits > hits
    from test_speculative import longrope_predictor

    model = longrope_predictor()
    same = jax.tree.map(jnp.zeros_like, initialized(model, jnp.ones((1, 4), jnp.int32)))
    crossing = TextGeneration(model, same, sampling=Sampling(temperature=0, strategy=Speculative(block=4)))
    rope = Server.from_task(crossing, slots=1, capacity=16, cache=DenseKV())
    assert timed_depths(rope, kept=True) == {1: [[1]], 4: [[4]]}
    timed, took = server.programs.seconds, {1: 1.0, server.sizes.block: 1.5}
    server.programs.seconds = lambda held, variables, resident, carried: (
        took[held.tokens], resident, carried, checkify.checkify(int)()[0])
    assert server.draft_price() == 0.25  # Two tokens past the first add half a step.
    server.programs.seconds = timed
    server.reload(jax.tree.map(lambda leaf: leaf * jnp.nan, lone.variables))
    with pytest.raises(checkify.JaxRuntimeError):
        server.draft_price()
    assert server.released
    server.reload(lone.variables)
    tickets = submitted(server, left)
    with pytest.raises(ValueError):
        server.draft_price()
    server.run()
    assert_drawn_alone(tickets, lone, left)
    server.release()
    with pytest.raises(ValueError):
        server.draft_price()


def test_a_server_drafts_as_deep_as_its_price_pays():
    """A row that kept every candidate drafts its whole block at a price below a token's worth, one that kept
    none feeds its first token alone, and a free draft is always worth its block. A server whose price and
    schedule leave no candidate worth drafting compiles and runs its one-token steps alone, and still times
    both of its steps' blocks whole; one whose price is so low that a row rejecting every offer drafts
    compiles no one-token step; and the timed steps run beside the live ones a server prepared."""
    from dew.sampling.decoding import MaxNewTokens
    from dew.sampling.strategies import draft_depth

    plan = Speculative(block=5, price=0.3)
    kept, tested = np.array([40.0, 0.0, 20.0]), np.array([40.0, 40.0, 40.0])
    paid, dear, free = (np.asarray(draft_depth(kept, tested, dataclasses.replace(plan, price=price)))
                        for price in (0.3, 0.9, 0.0))
    assert paid[0] == 5 and paid[1] == 1 and dear[2] < paid[2] < 5 and (free == 5).all()

    # No candidate is worth drafting at this price. Timing still feeds every slot of both blocks,
    # even where the two-row schedule allows none. Identical logits make every offered candidate stick.
    dear = priced(1.2, schedule=((2, 1),))
    dear = dataclasses.replace(dear, sampling=dataclasses.replace(dear.sampling, stopping=(MaxNewTokens(2),)))
    dear = dear.bind(jax.tree.map(np.zeros_like, dear.variables))
    costly = Server.from_task(dear, slots=2, capacity=64, decode_steps=22, repeatable=True)
    requests = [((1, 2, 3), 7)]
    costly.prepare([3])
    answers = served(costly, requests)
    assert len(answers[0].tokens) == 2
    assert_drawn_alone(answers, dear, requests)
    assert {call.placement.width for call in costly.programs.calls.values()} == {1}
    pool = costly.programs.over
    assert {held.tokens for held in pool.decodes.union(*pool.admits.values())} == {1}
    # The cache holds 21 complete blocks of three and the pending draw.
    assert timed_depths(costly, kept=True) == {width: [[width, width]] * 21 for width in (1, 3)}
    # Even rejecting every offer forever leaves the first candidate worth drafting at this price.
    cheap = priced(0.05)
    eager = Server.from_task(cheap, slots=1, capacity=64, repeatable=True)
    eager.prepare([3])
    assert_drawn_alone(served(eager, requests), cheap, requests)
    compiled = eager.programs.over
    assert min(h.tokens for h in compiled.decodes.union(*compiled.admits.values())) >= 2
    # With no schedule the timed and live one-token steps have the same placement, but only
    # the live step has a stopping pytree. Both must still run after preparation.
    short = priced(0.3)
    short = dataclasses.replace(short, sampling=dataclasses.replace(
        short.sampling, stopping=(MaxNewTokens(2),)))
    prepared = Server.from_task(short, slots=1, capacity=64, repeatable=True)
    prepared.prepare([3])
    assert timed_depths(prepared) == {1: [[1]], 3: [[3]]}
    assert_drawn_alone(served(prepared, requests), short, requests)


# --- the rules a step's size is settled by ------------------------------------------------------------------

def test_a_room_that_moves_cuts_a_prompt_to_a_handful_of_widths():
    """A piece padded to 4096 tokens, cut to what its devices have room for, whatever share of it that is: the
    widths it comes to are the powers of two, so a server beside a program whose memory comes and goes
    compiles a handful of steps, and the shortest piece there is where that is longer. What two widths say of
    each mesh, beside what a step places there whatever the piece's, sends it to the width that fits, or at
    once to the shortest where none comes to."""
    def one(width: int) -> AdmittedSize:
        return AdmittedSize(1, Piece(width))

    whole = one(4096)
    known = [{whole: [Fit(share / 4096, 4096)]} for share in range(4096)]
    assert {shorter(whole, 1, held) for held in known} == {1 << power for power in range(12)}
    assert {shorter(whole, 300, held) for held in known} == {300, 512, 1024, 2048}
    assert shorter(one(300), 300, {one(300): [Fit(0.5, 300)]}) is None
    # A mesh of its own with room to spare; the server's places 800 bytes whatever the piece, and 50 a 1024. A
    # piece that starts there runs over as many slots as it is wide.
    for starting in (one, lambda width: AdmittedSize(1, Piece(width, width))):
        for room, cut in ((850, 1024), (820, 256), (799, 1)):
            halves = {starting(width): [Fit(9.0, width), Fit(room / held, held)]
                      for width, held in ((4096, 1000), (2048, 900))}
            assert shorter(starting(2048), 1, halves) == cut, (starting(2048), room)
    # A row's last piece, lent the slots of all before it, says nothing of a prompt that starts, nor does a
    # starting piece that fits of one its own width that goes on and does not.
    starts, tail = AdmittedSize(1, Piece(4096, 4096)), AdmittedSize(1, Piece(64, 32768, continues=True))
    assert shorter(starts, 1, {starts: [Fit(0.9, 1000)], tail: [Fit(0.6, 1500)]}) == 2048
    goes_on = AdmittedSize(1, Piece(4096, 32768, continues=True))
    assert shorter(goes_on, 1, {starts: [Fit(2.0, 1000)], goes_on: [Fit(0.3, 4000)]}) == 1024
    # Where a compile refused each piece judged, the next is half the least of them, down to the shortest.
    refused = {AdmittedSize(1, Piece(width)): [Fit(0.0, None)] for width in (2048, 1024)}
    assert [shorter(size, 1, refused) for size in refused] == [512, 512]
    assert shorter(AdmittedSize(1, Piece(64)), 64, {AdmittedSize(1, Piece(64)): [Fit(0.0, None)]}) is None


def test_a_step_takes_the_rows_its_devices_come_to_have_room_for():
    """Which admission a step runs or compiles next, of eight rows down to one: the most rows compile first
    and run where they fit, with none compiled to judge them by. Where they do not, one row says what a step
    takes beside its rows, so a step whose workspace is mostly the rows that draw takes as many as fit, and
    none more that is not to fit is compiled. One row known first, the second says what a row adds, compiled
    though twice the first would not fit. One a compile refused for memory says nothing of fewer rows."""
    eight, four, two, one = candidates = [AdmittedSize(rows, Piece(64)) for rows in (8, 4, 2, 1)]

    def settled(needs: dict[AdmittedSize, int | None], room: int, *compiled: AdmittedSize):
        """The size that runs in `room` of steps that take `needs`, None for one no compile takes, and those
        compiled to settle it."""
        known = dict.fromkeys(compiled)

        def fit(size: AdmittedSize) -> list[Fit]:
            return [Fit(0.0, None) if (takes := needs[size]) is None else Fit(room / takes, takes)]

        while (size := next_size(candidates, {held: fit(held) for held in known})
               ) is not None and size not in known:
            known[size] = None
        return size, [held for held in known if held not in compiled]

    beside = {one: 100, two: 104, four: 112, eight: 128}
    assert settled(beside, 150) == (eight, [eight])
    assert settled(beside, 120) == (four, [eight, one, four])
    assert settled(beside, 101) == (one, [eight, one])
    assert settled(beside, 99) == (None, [eight, one])
    assert settled(beside, 150, one) == (eight, [two, eight])
    assert settled(beside, 150, eight) == (eight, [])
    assert settled(beside, 120, one, eight) == (four, [four])
    alike = {one: 100, two: 200, four: 400, eight: 800}
    assert settled(alike, 1000, one) == (eight, [eight])
    assert settled(alike, 250, one, two) == (two, [])
    assert settled({**beside, eight: None}, 150) == (four, [eight, one, two, four])
    assert settled({**beside, eight: None, four: None}, 150) == (two, [eight, one, two, four])
    assert settled(dict.fromkeys(candidates), 150) == (None, [eight, one])
    # Two that say as much of a third, which place different bytes: every process reads the same, whatever
    # order it lists them in.
    wide = AdmittedSize(4, Piece(256))
    tied = [(AdmittedSize(1, Piece(128)), [Fit(3.0, 100)]), (two, [Fit(5.0, 60)])]
    assert expected_times(wide, dict(tied)) == expected_times(wide, dict(reversed(tied)))
    # Of two meshes, the one with the least room for a size says what fits, by its own rows' growth.
    meshes = {one: [Fit(8.0, 100), Fit(2.0, 1000)], two: [Fit(4.0, 200), Fit(1.9, 1050)]}
    assert expected_times(four, meshes) == 1.9 * 1050 / 1150
    assert next_size(candidates, meshes) == eight and least_times(meshes[two]) == 1.9


def test_a_cut_that_falls_in_a_block_ends_the_piece_before_it():
    """A piece cut to 64 tokens where a block of 200 begins at the 30th: it ends where the block begins and
    keeps the cut as the most it is padded to; from the block on, no shorter piece holds it than its 200; and
    a server's own `chunk` reads on past the block, as its pieces are planned."""
    from dew.inference.serving_rows import piece_end

    ends = functools.partial(piece_end, 300, chunk=None, least=1, spans=[(30, 229)], kept=())
    whole, block = functools.partial(ends, 0), functools.partial(ends, 30)
    assert (cut_piece(whole, 0, whole(), 64), whole(cut=64)) == (64, 30)
    assert (cut_piece(block, 30, block(cut=64), 64), block(cut=200)) == (200, 230)
    assert piece_end(300, 0, chunk=64, least=1, spans=[(30, 229)], kept=()) == 230
