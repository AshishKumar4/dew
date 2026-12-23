"""What a server holds and what its devices have room for: a pool of pages its rows outgrow, the programs
compiled behind its steps, the rows and pieces a step admits beside a prefill mesh or none, and a server over
several processes; each request drawing what it draws alone."""

import contextlib
import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from model_support import allocated_cache, decoder, initialized, serving_task as task
from serving_support import (
    admission_bytes,
    assert_drawn_alone,
    assert_same_draws,
    paged_rows,
    served,
    submitted,
)
from test_serving import PROMPTS

from dew._rime import composites
from dew.inference import TextGeneration
from dew.inference.loading import place
from dew.inference.serving import DenseKV, PagedKV, Server
from dew.interop.decoder_parts import decoder_axes
from dew.nn.kv_cache import leaf_name
from dew.nn.sharding import boxed
from dew.sampling import Sampling
from dew.training import Layout, MeshSpec


@pytest.mark.mesh(devices=3)
def test_a_server_prepares_its_prefills_on_a_mesh_of_their_own_running_none():
    """A server that prefills on a mesh of its own, prepared for a prompt (`Server.prepare`), compiles that
    prefill and the step that takes its rows and runs neither (row 19422: it ran a prefill of empty rows and
    moved them to know their shapes); the prompt served then compiles no step and draws what it draws
    alone."""
    from process_support import compiled_while

    lone = task(capacity=64)
    server = Server.from_task(lone, slots=2, capacity=64, admission=1,
                              prefill_mesh=MeshSpec(fsdp=2).build(jax.devices()[1:3]))
    apart = server.programs.apart
    assert apart is not None
    prefilled, runs = apart.prefilled, []

    def watched(*call, onto):
        """The prefill, each run of it kept."""
        runs.append(call)
        return prefilled(*call, onto=onto)

    apart.prefilled = watched
    server.prepare([len(PROMPTS[0])])
    assert not runs
    with compiled_while(Server, "step") as compiled:
        tickets = served(server, [(PROMPTS[0], 8)])
    assert len(runs) == 1
    assert not [name for name in compiled if "step" in name or "prefill" in name], compiled
    assert_drawn_alone(tickets, lone, [(PROMPTS[0], 8)])


@pytest.mark.mesh(devices=2)
def test_a_prefill_compiled_behind_the_steps_holds_none_of_its_mesh_weights():
    """A server that prefills on a mesh of its own compiles that prefill over its weights' shapes: a compile
    behind the steps holds no array, so a release frees the mesh's copy of the weights at once (row 19583:
    the compile kept them until it ended)."""
    server = Server.from_task(task(capacity=64), slots=1, capacity=64,
                              prefill_mesh=MeshSpec().build(jax.devices()[1:2]))
    apart = server.programs.apart
    assert apart is not None
    prepared, handed = apart.program.prepared, []

    def watched(*arguments):
        handed.append(arguments)
        return prepared(*arguments)

    apart.program.prepared = watched
    server.prepare([8])
    assert handed
    assert not [leaf for leaf in jax.tree.leaves(handed) if isinstance(leaf, jax.Array)]


@pytest.mark.distributed
@pytest.mark.parametrize("paged, interleaved, prefill",
                         [(False, False, False), (True, False, False), (False, True, False),
                          (True, False, True)],
                         ids=["dense", "paged", "interleaved", "paged, prefilled on a mesh of their own"])
def test_a_server_over_a_pool_draws_what_each_request_draws_alone(tmp_path, paged, interleaved, prefill):
    """One server over a mesh that spans two processes, each seating and reading its own groups of rows and
    the pool stepping it together, each step's admission, captures and restores agreed: a round of requests on
    the second process alone, then one on both with the widest on the second, serves every request what one
    process serving them all draws, over a dense cache and a hybrid stack's paged one sharing prompt pages and
    the recurrent states kept at them, and over a mesh that takes the processes' devices in turn, as a slice's
    ring may, so neither's lie together in it, and so again once it reloads weights a trainer lays over other
    meshes, whose parts lie with the other process (row 19632), weights one process alone holds refused on
    both before either moves one, and where its prompts prefill on a second mesh over the same processes; the
    paged one repeatable (`Server.from_task`), its rounds one batch and then a batch each; and
    an engine, which steps one process's kinds, refuses the pooled server (ledger 1423)."""
    from pathlib import Path

    from process_support import run_pools

    worker = Path(__file__).with_name("serving_worker.py")
    reports, [single] = run_pools(
        ("pooled_server", tmp_path / "pool", 2,
         {"script": worker, "devices": 4 if prefill else 2, "fsdp_size": 4, "paged": paged or None,
          "interleaved": interleaved or None, "prefill": prefill or None}),
        ("pooled_server", tmp_path / "single", 1,
         {"script": worker, "devices": 1, "fsdp_size": 1, "paged": paged or None,
          "interleaved": interleaved or None}),
        timeout=300)
    for drawn in ("drawn", *(["reloaded"] if interleaved else ["anew"] if paged and not prefill else [])):
        assert {**reports[0][drawn], **reports[1][drawn]} == single[drawn], drawn
    assert all(report.get("refused") for report in reports) == interleaved
    assert [report["engine"] for report in (*reports, single)] == ["refuses it", "refuses it", "takes it"]
    # The last process's second round read its first round's prefix pages and the states kept at them.
    assert (reports[1]["shared"] > 0) == paged


@pytest.mark.distributed
def test_a_pools_prefixes_go_to_its_store_and_come_back(tmp_path):
    """A server over two processes that keeps its prompts' prefixes in a store, each process reading its own
    groups' pages and row states off its own devices (each was sent to every host whole): a second server
    over the pool and the store reads them back on both processes, and either draws what one process serving
    every request draws."""
    from pathlib import Path

    from process_support import run_pools

    worker = Path(__file__).with_name("serving_worker.py")
    reports, [single] = run_pools(
        ("pooled_server", tmp_path / "pool", 2,
         {"script": worker, "devices": 2, "fsdp_size": 4, "paged": True, "store": True}),
        ("pooled_server", tmp_path / "single", 1,
         {"script": worker, "devices": 1, "fsdp_size": 1, "paged": True}),
        timeout=300)
    for drawn in ("drawn", "again"):
        assert {**reports[0][drawn], **reports[1][drawn]} == single["drawn"], drawn
    assert all(report["shared_again"] > report["shared"] for report in reports)


@pytest.mark.distributed
def test_a_process_moves_what_it_holds_between_its_meshes_without_its_peers(tmp_path):
    """Arrays over a mesh of half of each of two processes' devices moved onto a mesh of the other half
    (`regions.moved`, a server's weights and rows to its prefill mesh and back): where each process
    holds what the move places on it, the parts the same, joined or cut, on the devices or in host memory,
    one process makes the move while the other takes no part (each such array was sent to every device and
    every host whole), and lands a host array over the pool (put there by JAX, each process's copy went to
    every device to check that they agree); an array whose parts lie with the other process, and one its
    server laid out for its own steps, arrive with both moving them, as do a leaf, a bank's rows and a packed
    leaf's members a trainer lays over other meshes than the server's (row 19632). Two programs over both
    processes compile on two threads of each, begun in opposite orders where each compiles one at a time: a
    server's step compiled behind the others waited for ever for the other process, whose thread held its
    one compile slot for another program."""
    from pathlib import Path

    from process_support import run_pool

    first, last = run_pool("moved", tmp_path, 2, timeout=300,
                           script=Path(__file__).with_name("serving_worker.py"), devices=4)
    both = dict.fromkeys(("across processes", "laid by columns", "a trainer's leaf",
                          "a trainer's turned leaf", "a trainer's bank", "a trainer's packed",
                          "programs compiled crosswise"), True)
    assert first == dict.fromkeys(("the same parts", "whole", "parts joined", "parts cut and joined",
                                   "in host memory", "reloaded from the host", "held beside a mesh's"),
                                  True) | both
    assert last == both


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("elsewhere", [True, False], ids=["another device", "the same device"])
def test_a_weight_laid_for_its_servers_steps_arrives_in_the_default_layout(elsewhere):
    """A weight its server laid with its depth contiguous, copied onto a prefill mesh
    (`serving_moves.on_mesh`, as a reload copies the weights it serves): it arrives with its axes in order,
    as the prefill, compiled over the weights before they were laid, reads it (a copy between devices keeps
    its source's layout), a weight never laid beside it."""
    from jax.experimental.layout import Format, Layout

    from dew.inference.serving_moves import on_mesh

    served, other = jax.devices()[:2]
    lies = jax.sharding.make_single_device_sharding(served)
    values = {"laid": np.arange(32, dtype=np.float32).reshape(8, 4), "plain": np.ones((3, 5), np.float32)}
    held = {"laid": jax.device_put(values["laid"], Format(Layout((1, 0)), lies)),
            "plain": jax.device_put(values["plain"], lies)}
    assert held["laid"].format.layout.major_to_minor == (1, 0)
    copied = on_mesh(held, MeshSpec().build([other if elsewhere else served]))
    for name, leaf in copied.items():
        assert leaf.format.layout.major_to_minor == (0, 1), name
        assert leaf.devices() == {other if elsewhere else served}
        np.testing.assert_array_equal(leaf, values[name])


@pytest.mark.mesh(devices=4)
def test_each_group_of_a_mesh_moves_its_pages_and_states_on_its_own_devices():
    """The programs that copy a paged server's prefix pages and row states off the devices and back, restore
    and capture its rows' states and fill in their tables, over a mesh of four groups of rows: each group's
    places lie on its own devices, so none holds a collective."""
    from sharded import collectives
    from test_serving import hybrid_task

    from dew.inference.serving_kernel import entry_shapes

    bound = hybrid_task()
    with boxed(decoder_axes(bound.model)):
        bound = bound.bind(place(bound.variables, MeshSpec().build(jax.devices()[:4]),
                                 Layout(min_shard=1, tolerance=1.0)))
    server = Server.from_task(bound, slots=8, capacity=64, cache=PagedKV(
        page_size=4, pages=64, prefix_cache=True, prefix_states=8, host_pages=64))
    assert server.groups == 4
    programs = server.programs
    made, calls = programs._mover_programs(programs.over.formats), programs._mover_calls(*programs.over.state)
    share = paged_rows(server).width
    places = jax.ShapeDtypeStruct((server.groups, share), jnp.int32)
    calls["read_entries"] = (programs.states, places)
    held = jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(
        (server.groups, *leaf.shape), leaf.dtype, sharding=programs._admitted),
        entry_shapes(programs.states, share))
    calls["written_entries"] = (programs.states, places, held)
    assert made.keys() == calls.keys() >= {"restored", "captured", "read_pages", "read_entries"}
    for name, arguments in calls.items():
        assert not collectives(made[name].executable(*arguments)), name


def long_rows(slots: int, **options):
    """A greedy task over rows of twice the measured crossover's capacity (`SHARED_PAGES_FROM`), a server of
    `slots` of them whose caller names no cache, one prompt admitted a step, and a request a slot: a prompt a
    little short of the crossover, whose draws reach past every slot's first pages."""
    from dew.inference.serving_caches import SHARED_PAGES_FROM

    capacity = 2 * SHARED_PAGES_FROM
    lone = task(Sampling(temperature=0.0), capacity=capacity)
    server = Server.from_task(lone, slots=slots, capacity=capacity, decode_steps=4, admission=1, **options)
    return lone, server, [(str(key + 1) * (SHARED_PAGES_FROM - 8), 24) for key in range(slots)]


def test_a_server_pages_long_rows_itself_its_pool_growing_and_its_steps_reading_them_to_their_reach():
    """A server whose caller names no cache, over rows of twice the measured crossover's capacity
    (`SHARED_PAGES_FROM`), pages its rows itself (`_laid`): its pool begins at every slot's crossover of
    pages and doubles as its rows' draws reach past them (`Server._grow_pool`), each decoding step reading its
    rows to the power of two their slots reach (`Dense.reach`), and every request draws what it draws alone.
    Prepared for its prompts' length (`Server.prepare`), no step compiles, the ones that grow the pool among
    them (row 19337: each growth compiled every step again as its rows waited); a stack of recurrent mixers
    alone, which keeps no keys to page, holds its rows whole."""
    from process_support import compiled_while

    from dew.inference.serving_caches import SHARED_PAGES_FROM, served_layout

    lone, server, requests = long_rows(2)
    (pool,) = paged_rows(server).pages
    begun = pool.count
    server.prepare([len(prompt) for prompt, _ in requests])
    with compiled_while(Server, "step") as compiled:
        tickets = served(server, requests)
    assert begun < pool.count and not server.preempted
    assert not compiled, compiled
    assert_drawn_alone(tickets, lone, requests)
    recurrent = decoder("recurrent").clone(max_seq_len=SHARED_PAGES_FROM)
    laid = served_layout(TextGeneration(recurrent, initialized(recurrent)), SHARED_PAGES_FROM)
    assert laid is not None and laid.page_size is None


@pytest.mark.parametrize("rounds, sizes, prepared, repeatable",
                         [([(300, 300), (800, 800)], (16, 32), True, False),
                          ([(300, 800)], (32,), True, False),
                          ([(300, 300), (800, 800)], (16, 32), False, False),
                          ([(200, 200), (800, 800), (200, 200), (800, 800)], (8, 32, 8, 32), True, True)],
                         ids=["a-size-at-a-time", "past-a-size", "compiled-behind", "repeatable"])
def test_a_pool_grows_through_every_size_its_rows_reach(rounds, sizes, prepared, repeatable, monkeypatch):
    """A pool of two rows that begins at eight pages and may hold 32 grows to 16 and then to 32 as its rounds'
    prompts lengthen, or to 32 at once where one round needs it, its rows' state moved from the size it held:
    each request draws what it draws alone. Prepared for its prompts (`Server.prepare`), no step compiles at
    any size, over fewer rows as they end among a repeatable server's (row 19702); prepared for none, each
    next size compiles behind the steps in turn. A repeatable server runs each round's requests again by the
    same steps over the same pools to the same likelihoods, after a round that grew the pool and left its
    prefixes, and after a release (rows 19700 and 19701: it kept the pool, and prefilled what they left), its
    requests reading each other's prefixes within a `Server.batch` alone."""
    from process_support import compiled_while

    from dew.inference import serving_caches, serving_sizes

    for module in (serving_sizes, serving_caches):
        monkeypatch.setattr(module, "SHARED_PAGES_FROM", 256)
    lone = task(Sampling(temperature=0.0), capacity=1024)
    server = Server.from_task(lone, slots=2, capacity=1024, decode_steps=4, admission=1,
                              cache=PagedKV(prefix_cache=True) if repeatable else None, repeatable=repeatable)
    (pool,) = paged_rows(server).pages
    assert (pool.count, paged_rows(server).most) == (8, 32)
    if repeatable:
        # Its pool grown as it prepares: a batch begins at the size it opened with all the same.
        served(server, [("3" * 600, 4)])
        assert pool.count > 8
    if prepared:
        server.prepare({length for lengths in rounds for length in lengths})
    grown, steps, drew, ran = [], [], [], server.programs.run

    def watched(call, variables, resident, carried):
        steps[-1].append((call.placement, call.size, pool.count))
        return ran(call, variables, resident, carried)

    server.programs.run = watched
    with compiled_while(Server, "step") as compiled:
        for lengths in rounds:
            if len(steps) == 3:
                server.release()
                server.reload(lone.variables)
            steps.append([])
            requests = [(str(key + 1) * length, 24) for key, length in enumerate(lengths)]
            tickets = submitted(server, requests)
            # The first row seated and drawing, the size compiling behind it, if any, waited for: the second
            # row then takes its pages of the larger pool.
            server.step()
            server.step()
            if server.programs.ahead is not None:
                server.programs.ahead[1].join()
            server.run()
            grown.append(pool.count)
            drew.append([np.asarray(ticket.result().raw_log_probs) for ticket in tickets])
            assert_drawn_alone(tickets, lone, requests)
    assert tuple(grown) == sizes and not server.preempted
    assert not prepared or not compiled, compiled
    for again in range(2, len(rounds)):
        assert steps[again] == steps[again - 2]
        jax.tree.map(np.testing.assert_array_equal, drew[again], drew[again - 2])
    if repeatable:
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


def test_a_released_server_frees_its_weights_while_a_larger_pool_compiles():
    """`Server.release` frees the server's copy of its weights with the pool's next size still compiling
    behind its steps: that compile takes their shapes alone (it held the arrays until it ended, on the device
    beside a trainer's step); and the server, handed weights again, serves on."""
    import gc
    import threading
    import weakref

    compiling, released = threading.Event(), threading.Event()

    lone, server, requests = long_rows(2)
    made = server.programs.made

    def paused(model, shapes, weights):
        """The programs over a larger pool, whose compile, holding what it was given, waits for a release."""
        if threading.current_thread().name == "serving-pool-ahead":
            compiling.set()
            released.wait()
        return made(model, shapes, weights)

    server.programs.made = paused
    server.variables = jax.tree.map(jnp.copy, server.variables)
    held = [weakref.ref(leaf) for leaf in jax.tree.leaves(server.variables)]
    server.programs.compile_ahead(2 * paged_rows(server).pages[0].count)
    assert server.programs.ahead is not None and compiling.wait(60)
    _, behind, _ = server.programs.ahead
    (ticket,) = served(server, [(requests[0][0][:200], 4)])
    ticket.result()
    server.release()
    gc.collect()
    alive = [leaf().shape for leaf in held if leaf() is not None]
    released.set()
    behind.join()
    assert not alive, alive
    server.reload(lone.variables)
    assert_drawn_alone(served(server, requests[:1]), lone, requests[:1])


def test_a_growing_pools_next_size_compiles_behind_the_steps_and_a_row_alone_waits_for_it():
    """A server prepared for nothing compiles its pool's next size on a thread of its own once its rows hold
    half the pool, and the steps after take it as it is ready: the stepping thread compiles nothing more, the
    pool grown and every request drawing what it draws alone, one that waited for a slot with a prompt of a
    length no step had admitted among them (row 19418). A request whose prompt alone outgrows the first pool,
    with no row to run beside it, waits for the size that holds it and draws so too."""
    from process_support import compiled_on_this_thread

    from dew.inference.serving_caches import SHARED_PAGES_FROM

    lone, server, requests = long_rows(2)
    requests.append(("3" * 300, 8))
    (pool,) = paged_rows(server).pages
    begun = pool.count
    tickets = submitted(server, requests)
    # Both rows seated, one a step: the pool is held whole.
    server.step()
    server.step()
    assert server.programs.ahead is not None
    _, _, compiled_ahead = server.programs.ahead
    compiled_ahead.result()
    with compiled_on_this_thread() as compiled:
        server.run()
    assert begun < pool.count and not server.preempted
    assert not [name for name in compiled if "step" in name or "grown" in name], compiled
    assert_drawn_alone(tickets, lone, requests)

    lone, server, _ = long_rows(1)
    outgrowing = [("12" * (SHARED_PAGES_FROM // 2 + 32), 4)]
    assert_drawn_alone(served(server, outgrowing), lone, outgrowing)


def test_a_row_reaching_further_waits_on_no_decoding_step_to_compile():
    """A server that prepared nothing, whose row draws past the slots its first decoding steps read: each step
    runs one already compiled, that of every slot until the shorter one its rows need has compiled behind it
    (`Programs.call_ahead`), and the row draws what it draws alone."""
    lone, server, requests = long_rows(1)
    read_to, waited = server.sizes.read_to, []

    def watched(said, *, counted):
        """What the next decoding step reads, kept where a step waits on it."""
        held = read_to(said, counted=counted)
        if held not in {*server.programs.over.decodes, server.sizes.whole}:
            waited.append(held)
        return held

    server.sizes.read_to = watched
    prompt, budget = requests[0]
    for text in (prompt, prompt[:100]):
        assert_drawn_alone(served(server, [(text, budget)]), lone, [(text, budget)])
        if server.programs.behind is not None:
            server.programs.behind[1].result()
    assert not waited
    reaches = {call.placement.reach for call in server.programs.calls.values() if call.admission is None}
    assert None in reaches and len(reaches) > 1


@pytest.mark.parametrize("kind", ["hybrid", pytest.param("grouped", marks=pytest.mark.mesh(devices=2))])
def test_a_pools_steps_run_the_rows_that_are_busy_and_move_the_last_ones_down(kind):
    """Four rows over a pool, the first two ending long before the last: those move down to their group's
    first slots, a call in flight as they do, and the steps then run two rows (`Paged.rows`); prompts that
    come one at a time later are admitted in steps of one. The stepping thread compiles no move. Every
    request draws what it draws alone, its key, its recurrent state and its drafter's moved with it; on a mesh
    of two groups of rows, each group's own. Rows at their own counts of a loop's passes run every row."""
    from process_support import compiled_on_this_thread
    from test_serving_drafts import drafting

    lone = drafting("hybrid") if kind == "hybrid" else task(Sampling(), capacity=64)
    with boxed(decoder_axes(lone.model)):
        bound = lone if kind != "grouped" else lone.bind(place(
            lone.variables, MeshSpec().build(jax.devices()[:2]), Layout(min_shard=1, tolerance=1.0)))
    requests = [([1 + key, 2, 3], 3 if key < 2 else 40) for key in range(4)]
    later = [([9, 8, 7, 6], 6), ([5, 4], 6), ([3, 1, 2], 6), ([6], 6)]
    server = Server.from_task(bound, slots=4, capacity=64,
                              cache=PagedKV(page_size=4, pages=80, prefix_cache=False))

    def ended() -> list[list[int]]:
        """The slots its rows held after each step to their end, each step's compile behind it waited for."""
        held = []
        while server.busy:
            server.step()
            held.append(sorted(row.slot for row in server._rows.values()))
            if server.programs.behind is not None:
                server.programs.behind[1].result()
        return held

    tickets = submitted(server, requests)
    with compiled_on_this_thread() as compiled:
        pairs = [slots for slots in ended() if len(slots) == 2]
        assert pairs[-1] == ([0, 2] if kind == "grouped" else [0, 1])
        for key, request in enumerate(later, len(requests)):
            tickets += submitted(server, [request], first=key)
            ended()
    assert compiled and not [name for name in compiled if "moved" in name]
    said = [{"reach": 5, "deepest": 1, "rows": 1, "decodes": []}]
    assert server.sizes.read_to(said, counted=True).rows == server.sizes.group
    calls = [(call.size, call.placement.rows) for call in server.programs.calls.values()]
    # Of two groups each holds one of the last two rows.
    fewer = {1} if kind == "grouped" else {2, 1}
    assert {rows for size, rows in calls if size is None} >= {None, *fewer}
    assert 1 in {rows for size, rows in calls if size is not None}
    assert_drawn_alone(tickets, lone, [*requests, *later])


def test_a_row_seated_again_as_it_is_preempted_keeps_none_of_the_draws_in_flight():
    """Two rows drawing blocks over a pool of one-token pages too few for both, with prompts of several
    lengths in turn: a step that lacks pages preempts the row seated last, and where a page or two were spare,
    what it held for its blocks seats it again in the free slot at once, the call in flight having drawn a
    block for its old seat. The row draws those tokens again, once, and both draw what they draw alone."""
    from test_serving_drafts import drafting

    lone = drafting("depths")
    server = Server.from_task(lone, slots=3, capacity=64,
                              cache=PagedKV(page_size=1, pages=26, prefix_cache=False))
    for length in range(1, 7):
        requests = [([1, 2, 3, 4], 14), ([5, 6, 7, 8, 9, 1][:length], 14)]
        assert_drawn_alone(served(server, requests), lone, requests)
    assert server.preempted


def test_a_prompt_of_a_new_length_waits_for_its_step_while_the_rows_beside_it_draw_on():
    """A prompt longer than any step has admitted, seated beside a row that draws: the row draws on as the
    step that takes the prompt compiles behind it (`Programs.call_ahead`), the stepping thread compiling
    none, and both draw what they draw alone."""
    from process_support import compiled_on_this_thread

    lone = task(Sampling(temperature=0.0), capacity=256)
    requests = [("12", 200), ("7" * 100, 8)]
    server = Server.from_task(lone, slots=2, capacity=256, admission=1)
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


def test_a_prompt_cancelled_before_its_prefill_leaves_none_reading_the_pages_it_was_to_write():
    """Three prompts seated together on a device with room to prefill one a step, the last two sharing their
    first two pages, which the third names as the second is to write them in the same step: the second
    cancelled once it is put off, the third writes those pages itself and draws what it draws alone."""
    from concurrent.futures import CancelledError

    from dew.training.ahead import stand_in_gpus

    lone, shared = task(Sampling(), capacity=1024), "1234567" * 20
    requests = [("9" * 130, 4), (shared + "1", 6), (shared + "2", 12)]

    def seating() -> Server:
        return Server.from_task(lone, slots=4, capacity=1024,
                                cache=PagedKV(page_size=64, pages=64, prefix_cache=True))

    roomy = seating()
    limit = sum(admission_bytes(roomy, rows, 141) for rows in (1, 2)) // 2
    with stand_in_gpus(jax.devices()[:1], limit, share=1.0):
        server = seating()
        tickets = submitted(server, requests)
        server.step()
        assert server.occupancy == 3 and server.rows.chunk is None
        server.cancel(tickets[1])
        server.run()
    with pytest.raises(CancelledError):
        tickets[1].result()
    for key in (0, 2):
        assert_same_draws(tickets[key].result(), lone(*requests[key], key=key))


@pytest.mark.parametrize("cache", [DenseKV(), PagedKV(page_size=64)], ids=["dense", "paged"])
def test_a_server_admits_what_its_devices_have_room_for_and_cuts_a_prompt_too_long_for_them(cache):
    """On a device that states less memory than one long prompt's step takes, a server prefills that prompt in
    the pieces it has room for and as many short ones together as fit, launching no admission past its room,
    and every request draws what it draws alone; with no memory stated the same server takes each whole."""
    from dew.training.ahead import stand_in_gpus

    lone = task(Sampling(temperature=0.0), capacity=1024)
    requests = [("1234567" * 80, 6), *((str(digit) * 40, 9) for digit in range(1, 5))]

    def serving() -> Server:
        server = Server.from_task(lone, slots=8, capacity=1024, cache=cache)
        assert_drawn_alone(served(server, requests), lone, requests)
        return server

    whole = serving()
    assert whole.rows.chunk is None
    limit = sum(admission_bytes(whole, 1, width) for width in (560, 64)) // 2
    with stand_in_gpus(jax.devices()[:1], limit, share=1.0):
        tight = serving()
    sizes = {call.size for call in tight.programs.calls.values() if call.size is not None}
    assert max(size.piece.width for size in sizes) < 560
    assert all(sum(tight.programs.over.placed[size][0]) <= limit for size in sizes)
    assert max(size.rows for size in sizes) > 1


@pytest.mark.parametrize("cache", [None, PagedKV(page_size=16, pages=64)], ids=["dense", "paged"])
def test_a_server_cuts_its_pieces_below_a_tile_where_its_devices_have_room_for_no_more(cache):
    """On a device with room for less than one row's step at 64 tokens, the least width a prompt is padded to,
    a server prefills its prompts in shorter pieces, down to a token (row 19425: it stopped at 64 and launched
    the step it knew to pass its room), and each request draws what it draws alone."""
    from dew.training.ahead import stand_in_gpus

    lone = task(Sampling(temperature=0.0), capacity=1024)
    requests = [("1234567" * 20, 6), ("89" * 20, 9)]
    whole = Server.from_task(lone, slots=2, capacity=1024, cache=cache)
    with stand_in_gpus(jax.devices()[:1], admission_bytes(whole, 1, 64) - 1, share=1.0):
        server = Server.from_task(lone, slots=2, capacity=1024, cache=cache)
        tickets = served(server, requests)
    assert max(call.size.piece.width for call in server.programs.calls.values() if call.size is not None) < 64
    assert_drawn_alone(tickets, lone, requests)


def test_a_server_reads_its_devices_room_at_each_admission():
    """Four prompts a server admitted together, the memory its device had then taken by another since: the
    next four go in fewer at a time (row 19435: the room was read once a size, and the step that passed it
    launched), and one too long for what is left in pieces, every request drawing what it draws alone; and
    once it is given back, four together and the long one whole again."""
    from dew.training.ahead import stand_in_gpus

    lone = task(Sampling(temperature=0.0), capacity=1024)
    server = Server.from_task(lone, slots=4, capacity=1024)

    def together() -> int:
        """The most prompts one step admitted of four that wait."""
        server.programs.calls.clear()
        requests = [(str(digit) * 40, 4) for digit in range(1, 5)]
        assert_drawn_alone(served(server, requests), lone, requests)
        return max(call.size.rows for call in server.programs.calls.values() if call.size is not None)

    assert together() == 4
    limit = sum(admission_bytes(server, rows, 40) for rows in (1, 4)) // 2
    with stand_in_gpus(jax.devices()[:1], limit, share=1.0):
        assert together() < 4
    assert together() == 4

    prompt = "1234567" * 80

    def widest() -> int:
        """The widest piece one long prompt went in."""
        server.programs.calls.clear()
        assert_drawn_alone(served(server, [(prompt, 4)]), lone, [(prompt, 4)])
        return max(call.size.piece.width for call in server.programs.calls.values() if call.size is not None)

    limit = sum(admission_bytes(server, 1, width) for width in (64, len(prompt))) // 2
    with stand_in_gpus(jax.devices()[:1], limit, share=1.0):
        assert widest() < len(prompt)
    assert widest() >= len(prompt)


@pytest.mark.parametrize("slots, fits, more", [(8, 2, 4), (6, 2, 4), (24, 16, 24)])
def test_a_prepared_server_compiles_nothing_to_learn_that_its_prompts_do_not_fit_together(slots, fits, more):
    """A prompt a slot, all at once, on a device with room to admit `fits` of them a step and not `more`, the
    next count of rows an admission takes, where the slots are a power of two or not: a server prepared for
    them admits as many as fit, no step compiles, neither to serve them nor to find what does not fit, and
    each request draws what it draws alone."""
    from process_support import compiled_while

    from dew.training.ahead import stand_in_gpus

    lone = task(Sampling(temperature=0.0), capacity=1024)
    requests = [(str(1 + at % 9) * 40, 4) for at in range(slots)]
    roomy = Server.from_task(lone, slots=slots, capacity=1024)
    limit = sum(admission_bytes(roomy, rows, 40) for rows in (fits, more)) // 2
    with stand_in_gpus(jax.devices()[:1], limit, share=1.0):
        server = Server.from_task(lone, slots=slots, capacity=1024)
        server.prepare([40])
        with compiled_while(Server, "step") as compiled:
            tickets = served(server, requests)
    assert not compiled, compiled
    assert max(call.size.rows for call in server.programs.calls.values() if call.size is not None) == fits
    assert_drawn_alone(tickets, lone, requests)


def test_a_room_that_moves_cuts_a_prompt_to_a_handful_of_widths():
    """A piece padded to 4096 tokens, cut to what its devices have room for, whatever share of it that is:
    the widths it comes to are the powers of two, so a server beside a program whose memory comes and goes
    compiles a handful of steps, and the shortest piece there is where that is longer. What two widths say of
    each mesh, beside what a step places there whatever the piece's, sends it to the width that fits, or at
    once to the shortest where none comes to."""
    from dew.inference.serving_kernel import AdmittedSize, Piece
    from dew.inference.serving_room import Fit, shorter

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
            halves = {starting(width): [Fit(9.0, width), Fit(room / placed, placed)]
                      for width, placed in ((4096, 1000), (2048, 900))}
            assert shorter(starting(2048), 1, halves) == cut, (starting(2048), room)
    # A row's last piece, lent the slots of all before it, says nothing of a prompt that starts, nor does a
    # starting piece that fits of one its own width that goes on and does not.
    starts, tail = AdmittedSize(1, Piece(4096, 4096)), AdmittedSize(1, Piece(64, 32768, continues=True))
    assert shorter(starts, 1, {starts: [Fit(0.9, 1000)], tail: [Fit(0.6, 1500)]}) == 2048
    goes_on = AdmittedSize(1, Piece(4096, 32768, continues=True))
    assert shorter(goes_on, 1, {starts: [Fit(2.0, 1000)], goes_on: [Fit(0.3, 4000)]}) == 1024


def beside_a_prefill_device(lone, slots: int) -> Server:
    """A server of `lone`'s on the first device whose prompts prefill on the second."""
    mesh = MeshSpec().build(jax.devices()[1:2])
    return Server.from_task(lone, slots=slots, capacity=1024, prefill_mesh=mesh)


@pytest.mark.mesh(devices=2)
def test_a_prompt_no_cut_makes_room_for_beside_a_prefill_mesh_fails_after_few_steps_compiled():
    """A prompt whose rows no device of the server's own has room for however short its piece, beside a
    prefill mesh that has: the request fails for want of room once the piece was judged whole, cut and at its
    shortest, not at each half between."""
    from dew.inference.serving_kernel import AdmittedSize, Piece
    from dew.training.ahead import stand_in_gpus

    lone = task(Sampling(temperature=0.0), capacity=1024)
    serving = functools.partial(beside_a_prefill_device, lone, slots=2)
    shortest = sum(serving().programs.terms(AdmittedSize(1, Piece(1, 1)))[1])
    with stand_in_gpus(jax.devices()[:1], shortest - 1, share=1.0):
        server = serving()
        (ticket,) = served(server, [("7" * 500, 4)])
        with pytest.raises(MemoryError):
            ticket.result()
    assert len({size.piece.width for size in server.programs.over.placed}) <= 3


def test_a_step_takes_the_rows_its_devices_come_to_have_room_for():
    """Which admission a step runs or compiles next (`serving_room.next_size`), of eight rows down to one:
    the first row says what one takes, and the second what a row adds, compiled though twice the first would
    not fit, so a step whose workspace is mostly the rows that draw takes as many as fit; none that is not to
    fit is compiled; and one already compiled that fits runs with no smaller one compiled to judge it by."""
    from dew.inference.serving_kernel import AdmittedSize, Piece
    from dew.inference.serving_room import Fit, expected_times, least_times, next_size

    eight, four, two, one = candidates = [AdmittedSize(rows, Piece(64)) for rows in (8, 4, 2, 1)]

    def settled(needs: dict[AdmittedSize, int], room: int, *compiled: AdmittedSize):
        """The size that runs in `room` of steps that take `needs`, and those compiled to settle it."""
        known = dict.fromkeys(compiled)
        while (size := next_size(candidates, {
                held: [Fit(room / needs[held], needs[held])] for held in known})
               ) is not None and size not in known:
            known[size] = None
        return size, [held for held in known if held not in compiled]

    beside = {one: 100, two: 104, four: 112, eight: 128}
    assert settled(beside, 150) == (eight, [one, two, eight])
    assert settled(beside, 120) == (four, [one, two, four])
    assert settled(beside, 101) == (one, [one, two])
    assert settled(beside, 99) == (None, [one])
    assert settled(beside, 150, eight) == (eight, [])
    assert settled(beside, 120, one, eight) == (four, [four])
    # Two that say as much of a third, which place different bytes: every process reads the same, whatever
    # order it lists them in.
    wide = AdmittedSize(4, Piece(256))
    tied = [(AdmittedSize(1, Piece(128)), [Fit(3.0, 100)]), (two, [Fit(5.0, 60)])]
    assert expected_times(wide, dict(tied)) == expected_times(wide, dict(reversed(tied)))
    # Of two meshes, the one with the least room for a size says what fits, by its own rows' growth.
    meshes = {one: [Fit(8.0, 100), Fit(2.0, 1000)], two: [Fit(4.0, 200), Fit(1.9, 1050)]}
    assert expected_times(four, meshes) == 1.9 * 1050 / 1150
    assert next_size(candidates, meshes) == eight and least_times(meshes[two]) == 1.9
    alike = {one: 100, two: 200, four: 400, eight: 800}
    assert settled(alike, 1000) == (eight, [one, eight])
    assert settled(alike, 250, one, two) == (two, [])


def test_a_larger_pools_first_burst_compiles_nothing_its_smaller_one_had():
    """Two prompts a step on devices that state their memory, over a pool that grows as they serve: the
    larger pool's programs are compiled behind the steps with the sizes the smaller one judged, so prompts
    that come together after it grew, and one alone, compile no step where they are served."""
    from process_support import compiled_on_this_thread

    from dew.inference.serving_caches import SHARED_PAGES_FROM
    from dew.training.ahead import stand_in_gpus

    capacity = 2 * SHARED_PAGES_FROM
    lone = task(Sampling(temperature=0.0), capacity=capacity)
    short = ("3" * 40, 4)
    with stand_in_gpus(jax.devices()[:1], 1 << 40, share=1.0):
        server = Server.from_task(lone, slots=2, capacity=capacity, decode_steps=4)
        (pool,) = paged_rows(server).pages
        opened = pool.count
        served(server, [(str(key + 1) * 40, 4) for key in range(2)])
        submitted(server, [(str(key + 1) * (SHARED_PAGES_FROM - 8), 24) for key in range(2)])
        # Both rows seated, which hold the pool whole: its next size compiles behind the steps.
        while server.programs.ahead is None:
            server.step()
        _, _, compiled_ahead = server.programs.ahead
        compiled_ahead.result()
        server.run()
        assert pool.count > opened
        with compiled_on_this_thread() as compiled:
            tickets = served(server, [short] * 2) + served(server, [short], first=2)
    assert not [name for name in compiled if "step" in name], compiled
    assert_drawn_alone(tickets, lone, [short] * 3)


@pytest.mark.skipif(not composites.rime_composites_supported(), reason="routes to Rime's launches")
@pytest.mark.parametrize("stack, devices", [("plain", 1), ("scanned", 1), ("plain", 2)])
def test_a_server_lays_its_weights_while_a_devices_rows_take_rimes_gemv(stack, devices):
    """What a server holds its matrices in on B300s, compile-only: depth-contiguous where a device decodes
    four rows, which Rime's split GEMV reads so where they lie, and as stored where it decodes 64, past that
    launch's rows; so at both where a block names Rime's GEMMs, which read no other order, though a mesh
    splits its prompts' rows. A bank of a scanned stack is laid as the layers it stacks (row 19336)."""
    from jax.sharding import Mesh, NamedSharding, PartitionSpec
    from kernel_compile import compiling_for

    from dew.inference import serving_kernel
    from dew.nn.kernels import generation, readers
    from dew.nn.sharding import FORWARD, held_by_stage, placing

    model = decoder().clone(emb_features=1024, num_layers=2, num_heads=8, num_kv_heads=8, head_dim=128,
                            mlp_features=2048, max_seq_len=1024, dtype="bfloat16")
    params = jax.tree.map(lambda leaf: leaf.astype(jnp.bfloat16), initialized(model))
    mesh = Mesh(np.array(generation.compile_only_gpus("sm103", devices)), ("data",))
    on_gpu = NamedSharding(mesh, PartitionSpec())

    def laid(rows: int, **named) -> set[str]:
        with generation.chosen(layer_scan=stack):
            server = Server.from_task(TextGeneration(model, params, sampling=Sampling(temperature=0.0)),
                                      slots=rows * devices, capacity=1024)
            shapes = server.programs.shapes(server.model, server.variables)
        variables = jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, sharding=on_gpu),
                                 server.variables)
        with compiling_for("sm103", mesh), placing(FORWARD), generation.chosen(layer_scan=stack, **named):
            with held_by_stage(server._scanned[0]):
                groups = serving_kernel.layable(variables)
            found = readers.readers_layout(server.programs._steps(server.model, shapes, variables), groups)
        with held_by_stage(server._scanned[0]):
            assert serving_kernel.contiguous_paths(serving_kernel.depth_formats(variables, found)) == found
        assert not found or found == frozenset().union(*groups)
        return {path[1] for path in found}

    assert laid(4) == {"layers_0", "layers_1"} and not laid(64)
    assert laid(4, grouped_matmul="rime") == laid(64, grouped_matmul="rime") == {"layers_0", "layers_1"}


@pytest.mark.mesh(devices=2)
def test_a_prefill_mesh_counts_the_rows_it_is_lent_as_placed_there():
    """A piece that goes on, on a prefill mesh, over what its row holds: those slots reach the mesh once the
    step is admitted, so they count with what the step places and not with what the mesh holds already,
    though its copy of the weights has some the prefill never reads, more of them than the slots take."""
    from dew.inference.serving_kernel import AdmittedSize, Piece

    lone = task(Sampling(temperature=0.0), capacity=1024)
    unread = {"params": {**lone.variables["params"], "unread": jnp.zeros((1 << 22,), jnp.float32)}}
    server = Server.from_task(lone.bind(unread), slots=2, capacity=1024, chunk=64,
                              prefill_mesh=MeshSpec().build(jax.devices()[1:2]))
    (fresh, _), (going_on, _) = (server.programs.terms(AdmittedSize(1, piece)) for piece in (
        Piece(64, 64), Piece(64, 1024, continues=True)))
    held = jax.tree_util.tree_leaves_with_path(allocated_cache(lone.model, lone.variables, 1))
    lent = sum(leaf.nbytes for path, leaf in held if leaf_name(path) in ("cached_key", "cached_value"))
    assert 0 < lent < 1 << 24
    assert going_on[1] - fresh[1] >= lent


@pytest.mark.mesh(devices=2)
def test_a_server_beside_a_prefill_mesh_admits_what_its_own_devices_have_room_for():
    """Four prompts at once on a prefill mesh with room for them all, beside devices with room to seat fewer:
    the rows the prefill hands back, and the step that seats them, are judged where they land, so a step
    admits as many as fit there and each request draws what it draws alone."""
    from dew.inference.serving_kernel import AdmittedSize, Piece
    from dew.training.ahead import stand_in_gpus

    lone = task(Sampling(temperature=0.0), capacity=1024)
    requests = [(str(1 + at) * 40, 4) for at in range(4)]
    serving = functools.partial(beside_a_prefill_device, lone, slots=4)
    roomy = serving()
    one, four = (sum(roomy.programs.terms(AdmittedSize(rows, Piece(64, 64)))[1]) for rows in (1, 4))
    assert one < four
    with stand_in_gpus(jax.devices()[:1], four - 1, share=1.0):
        server = serving()
        tickets = served(server, requests)
    assert max(call.size.rows for call in server.programs.calls.values() if call.size is not None) < 4
    assert_drawn_alone(tickets, lone, requests)


def test_a_cut_that_falls_in_a_block_ends_the_piece_before_it():
    """A piece cut to 64 tokens where a block of 200 begins at the 30th: it ends where the block begins and
    keeps the cut as the most it is padded to; from the block on, no shorter piece holds it than its 200; and
    a server's own `chunk` reads on past the block, as its pieces are planned."""
    from dew.inference.serving_room import cut_piece
    from dew.inference.serving_rows import piece_end

    ends = functools.partial(piece_end, 300, chunk=None, least=1, spans=[(30, 229)], kept=())
    whole, block = functools.partial(ends, 0), functools.partial(ends, 30)
    assert (cut_piece(whole, 0, whole(), 64), whole(cut=64)) == (64, 30)
    assert (cut_piece(block, 30, block(cut=64), 64), block(cut=200)) == (200, 230)
    assert piece_end(300, 0, chunk=64, least=1, spans=[(30, 229)], kept=()) == 230


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("meshed", [False, True], ids=["one device", "two devices"])
def test_a_prepared_server_compiles_nothing_wherever_its_requests_keys_lie(meshed):
    """A server prepared for its prompts, on one device or its rows split over two, whose requests come with
    keys on either device and with a seed, admitted together: preparing runs no program (row 19695: it made
    the keys of rows of no request), none of its steps compiles, the program that makes an admission's keys
    among them, and each request draws by its own."""
    from process_support import compiled_while

    from dew.nn.kernels import options

    lone = task(Sampling(temperature=0.0), capacity=64)
    served = lone
    if meshed:
        with boxed(decoder_axes(lone.model)):
            served = lone.bind(place(lone.variables, MeshSpec().build(jax.devices()[:2]),
                                     Layout(min_shard=1, tolerance=1.0)))
    server, ran = Server.from_task(served, slots=4, capacity=64), []

    @contextlib.contextmanager
    def watched(program, *_):
        ran.append(program.called)
        yield

    with options.running(watched):
        server.prepare([len(prompt) for prompt in PROMPTS[:3]])
    assert not ran, ran
    keys = [*(jax.device_put(jax.random.key(at), jax.devices()[at]) for at in range(2)), 2]
    with compiled_while(Server, "step") as compiled:
        tickets = [server.submit(prompt, 5, key=key) for key, prompt in zip(keys, PROMPTS[:3], strict=True)]
        server.run()
    assert not compiled, compiled
    assert_drawn_alone(tickets, lone, [(prompt, 5) for prompt in PROMPTS[:3]])


@pytest.mark.mesh(devices=3)
def test_a_reload_that_cannot_place_its_weights_leaves_the_server_on_those_it_had():
    """A reload whose copy on the prefill mesh fails to place (row 19428: the decoding mesh's weights were
    replaced before it) leaves both meshes on the weights they had: a row it found running, and requests
    after it admitted together as none was before, whose step is compiled and handed the weights then, draw
    what those weights draw; and the next reload serves the new ones."""
    from dew.inference.serving_apart import PrefillMesh

    class Full(PrefillMesh):
        """A prefill mesh with room for the weights it opens with alone."""

        opened = False

        def copied(self, variables):
            if self.opened:
                raise MemoryError("no room for a second copy")
            self.opened = True
            return super().copied(variables)

    lone = task(Sampling(temperature=0.0), capacity=64)
    # Weights of zero draw token 0 whatever they read, where a tied decoder's drawn ones repeat its last.
    new = lone.bind(jax.tree.map(jnp.zeros_like, lone.variables))
    mesh = MeshSpec(fsdp=2).build(jax.devices()[1:3])
    server = Server.from_task(lone, slots=4, capacity=64, prefill_mesh=mesh)
    running = submitted(server, [(PROMPTS[0], 12)])
    for _ in range(4):
        server.step()
    held, full = server.programs.apart, Full(mesh, None, server.variables)
    assert held is not None
    server.programs.apart = full
    with pytest.raises(MemoryError):
        server.reload(new.variables)
    server.programs.apart = held
    requests = [(PROMPTS[0], 12), *((prompt, 6) for prompt in PROMPTS[1:3])]
    after = served(server, requests[1:], first=1)
    assert_drawn_alone(running + after, lone, requests)
    server.reload(new.variables)
    fresh = served(server, requests[1:2], first=1)
    assert_drawn_alone(fresh, new, requests[1:2], first=1)
    assert not np.array_equal(fresh[0].result().host().tokens, after[0].result().host().tokens)


def test_a_server_prepared_as_a_larger_pool_compiles_takes_that_pool():
    """`Server.prepare` as the pool's next size compiles behind the steps waits for that compile and takes it
    (row 19433: it compiled the same programs beside it, on some processes of a pool and not on others), and a
    prompt that grows the pool to it then draws what it draws alone, compiling no step."""
    from process_support import compiled_while

    lone, server, requests = long_rows(2)
    (pool,) = paged_rows(server).pages
    part = 2 * pool.count
    server.programs.compile_ahead(part)
    assert server.programs.ahead is not None
    _, _, ahead = server.programs.ahead
    server.prepare([len(prompt) for prompt, _ in requests])
    assert server.programs.ahead is None and server.programs.ready[part] is ahead.result()
    with compiled_while(Server, "step") as compiled:
        tickets = served(server, requests)
    assert not compiled, compiled
    assert_drawn_alone(tickets, lone, requests)


def test_a_servers_programs_launch_the_picks_stored_for_their_launches():
    """A server's program (`serving_kernel.Dispatched`), compiled for an A100, launches the config stored for
    one of its launches where its server tunes (`read_picks`), alone or as one of a pool, as a program with
    that config pinned does, and its launches' own where it does not, before and after (row 18968: a tuned
    lowering was dropped for the untuned program's executable; row 19117: a pool's steps read none)."""
    import tokamax
    from jax.sharding import Mesh, NamedSharding, PartitionSpec
    from kernel_compile import compiling_for
    from test_tuning import _shapes, loss

    from dew import _cache
    from dew.inference.serving_kernel import Dispatched
    from dew.nn.kernels import generation, options, tuning, tuning_run
    from dew.nn.kernels.templates.assembled import binaries

    mesh = Mesh(np.array(generation.compile_only_gpus("sm80")), ("data",))
    arguments = [jax.ShapeDtypeStruct(arg.shape, arg.dtype, sharding=NamedSharding(mesh, PartitionSpec()))
                 for arg in _shapes(15)]

    def step(x, branch, scale, gate, up, settled):
        del settled
        return jax.grad(loss, argnums=(0, 1, 2, 3, 4))(x, branch, scale, gate, up)

    program = options.program(step, static_argnums=(5,))

    def compiled(**tuned) -> set[tuple[str, str | None]]:
        """The kernels the program's executable carries, each with the launch it was made for."""
        executable, *_ = Dispatched(program, varying=(), **tuned).prepared(*arguments)
        return {(each.kernel, each.launch) for each in binaries(executable)}

    def timed(config) -> tuning.Timings:
        return tuning.Timings({config: tokamax.BenchmarkData(
            compile_time_ms=0.0, lower_time_ms=0.0, evaluation_times_ms=(1.0,), metadata={})})

    with compiling_for("sm80", mesh):
        with tuning.seen() as found:
            own = compiled()
        # In one order on every run: a launch's configs are a set.
        launch, pick = next((each, held) for each in found
                            for config in sorted(each.keyed.autotuning_configs, key=repr)
                            if config != each.config
                            and (held := tuning_run._usable(timed(config), [each])) is not None)
        with tuning.pinned({type(launch.op): next(iter(pick))}):
            pinned = compiled()
        stored = launch.op.get_autotuning_cache(tuning_run._mesh_kind(launch.placed))
        key = launch.keyed.autotuning_cache_key
        stored[key] = pick
        _cache.KERNEL_TUNES.set_global(_cache.KERNEL_TUNES.get_global() + 1)
        try:
            read = [compiled(read_picks=True, pooled=pooled) for pooled in (False, True)]
            assert compiled() == own != pinned
        finally:
            del stored[key]
            _cache.KERNEL_TUNES.set_global(_cache.KERNEL_TUNES.get_global() + 1)
    assert read == [pinned, pinned]


@pytest.mark.parametrize("target", ["sm90", "sm100", "sm103"])
def test_a_servers_mixed_admitting_step_over_short_pages_reads_the_pool_through_its_table(target):
    """A server's admitting step of a prompt piece beside its decoding rows (five rows, a span a query), over
    16-key pages, compiled for `target`: its forward reads the pool through its table, each key tile whole
    pages its cp.async row copies gather, on a B200's or B300's 64-row tcgen05 tiles at the swizzle their
    products' halves read (row 19742: at the widest, Mosaic's layout inference found none)."""
    from jax.sharding import Mesh, NamedSharding, PartitionSpec
    from kernel_compile import compiling_for

    from dew.inference import serving_kernel
    from dew.inference.serving_kernel import AdmittedSize, Piece
    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.nn.kernels import generation, options
    from dew.telemetry import hlo

    model = CausalTransformer(vocab_size=1024, emb_features=1024, num_layers=1, num_heads=16, num_kv_heads=4,
                              head_dim=128, mlp_features=2048, max_seq_len=1024, dtype="bfloat16")
    params = jax.tree.map(lambda leaf: leaf.astype(jnp.bfloat16), initialized(model))
    server = Server.from_task(TextGeneration(model, params, sampling=Sampling(temperature=1.0)), slots=4,
                              capacity=1024, admission=2, cache=PagedKV(page_size=16, prefix_cache=True))
    mesh = Mesh(np.array(generation.compile_only_gpus(target)), ("data",))
    on_gpu = NamedSharding(mesh, PartitionSpec())

    def placed(tree):
        return jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, sharding=on_gpu), tree)

    variables = placed(server.variables)
    shapes = placed(serving_kernel.joined(server._resident, server._carried))
    held = server.programs
    rest = held.transforms, held.stopping, server.grammar, server.progress, server.sampling.head
    with compiling_for(target, mesh):
        formats, _ = serving_kernel.resident_formats(
            server.model, variables, server.pad_id, server.rows.placement, 1, shapes,
            serving_kernel.state_shardings(mesh, shapes), None, *rest)
        _, admitting = serving_kernel.decode_programs(formats, None, options.compiler_options())
        call = held.admitting_calls({AdmittedSize(1, Piece(128)): [server.sizes.whole]})[0]
        compiled, _ = serving_kernel.settled_executable(admitting.executable, (
            server.model, variables, server.pad_id, call.placement, 1, *serving_kernel.split_donated(shapes),
            placed(call.admission), *rest))
    # The forward reading the pool through its table takes each row's keys' slots, 1024 a row of five.
    (module,) = compiled.runtime_executable().hlo_modules()
    ops = list(hlo.instructions(module))
    shape = {(each.computation, each.name): (each.proto.shape.element_type, (*each.proto.shape.dimensions,))
             for each in ops}
    table = (4, (5, 1024))  # XLA's S32 (`PrimitiveType`) of five rows' 1024 slots
    launches = [call for call in ops if (call.custom_call_target or "").startswith("mosaic_gpu")]
    assert any(table in [shape[call.computation, at] for at in call.operands] for call in launches), target


def test_the_step_that_lays_a_servers_state_launches_the_pick_stored_for_its_split_decode(monkeypatch):
    """A server's first compile (`resident_formats`), of eight rows of 32768 slots on a B200, whose attention
    runs each head's keys in several launched parts: a config stored for that split launch changes what it
    launches there and no other kernel of the step (row 18968: the pick was read by a lowering that the
    compile dropped, and a pick of a launch in parts is keyed apart from a whole one's)."""
    import itertools

    import tokamax
    from jax.sharding import Mesh, NamedSharding, PartitionSpec
    from kernel_compile import compiling_for

    from dew import _cache
    from dew.inference import serving_kernel
    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.nn.kernels import generation, options, tuning, tuning_run
    from dew.nn.kernels.templates.assembled import binaries

    compile_, compiled = jax.stages.Lowered.compile, []

    def kept(lowered, *arguments, **named):
        compiled.append(compile_(lowered, *arguments, **named))
        return compiled[-1]

    monkeypatch.setattr(jax.stages.Lowered, "compile", kept)
    slots, capacity = 8, 32768
    model = CausalTransformer(vocab_size=128, emb_features=256, num_layers=1, num_heads=32, num_kv_heads=8,
                              head_dim=128, mlp_features=256, max_seq_len=capacity, dtype="bfloat16")
    small = model.with_cache_capacity(64)
    params = jax.tree.map(lambda leaf: leaf.astype(jnp.bfloat16), initialized(small))
    server = Server.from_task(TextGeneration(small, params, sampling=Sampling(temperature=0.0)), slots=slots,
                              capacity=64, cache=DenseKV())
    mesh = Mesh(np.array(generation.compile_only_gpus("sm100")), ("data",))
    held, on_gpu = server.programs, NamedSharding(mesh, PartitionSpec())

    def placed(tree):
        return jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, sharding=on_gpu), tree)

    variables, placement = placed(server.variables), server.rows.placement
    shapes = placed(jax.eval_shape(functools.partial(
        serving_kernel.opened, model, pad_id=server.pad_id, slots=slots, capacity=capacity,
        plan=placement.plan, impl=server.prng, types=held.types), variables))

    rest = held.transforms, held.stopping, server.grammar, server.progress, server.sampling.head

    def laid() -> tuple[serving_kernel.Formats, set[tuple[str, str | None]]]:
        """The formats the step that chooses them leaves, and the kernels its executable carries, each with
        the launch it was made for; none where it compiled nothing."""
        compiled.clear()
        formats, _ = serving_kernel.resident_formats(
            model, variables, server.pad_id, placement, 1, shapes,
            serving_kernel.state_shardings(mesh, shapes), None, *rest)
        return formats, {(each.kernel, each.launch) for held in compiled[-1:] for each in binaries(held)}

    with compiling_for("sm100", mesh), generation.chosen(decode="template"):
        formats, own = laid()
        program, _ = serving_kernel.decode_programs(formats, None, options.compiler_options())
        with tuning.seen() as found:
            program.lower(model, variables, server.pad_id, placement, 1,
                          *serving_kernel.split_donated(shapes), None, *rest)
        launch = [each for each in found if getattr(each.op, "splits", 1) > 1][-1]
        picks = (kept for each in sorted(launch.keyed.autotuning_configs, key=repr) if each != launch.config
                 if (kept := tuning_run._usable(tuning.Timings({each: tokamax.BenchmarkData(
                     compile_time_ms=0.0, lower_time_ms=0.0, evaluation_times_ms=(1.0,), metadata={})}),
                     [launch])) is not None)
        stored = launch.op.get_autotuning_cache(tuning_run._mesh_kind(launch.placed))
        key = launch.keyed.autotuning_cache_key

        def reading(pick: tuning.Timings) -> set[tuple[str, str | None]]:
            """What the step launches with `pick` stored for the split decode."""
            stored[key] = pick
            _cache.KERNEL_TUNES.set_global(_cache.KERNEL_TUNES.get_global() + 1)
            try:
                return laid()[1]
            finally:
                del stored[key]
                _cache.KERNEL_TUNES.set_global(_cache.KERNEL_TUNES.get_global() + 1)

        # A pick's tile is fitted to the walk before it launches, where it may be the server's own again.
        read = next((names for pick in itertools.islice(picks, 4) if (names := reading(pick)) != own), own)
    assert {kernel for kernel, _ in read ^ own} == {"attention_forward_split"}, (own, read)


def test_a_pools_spilled_launches_are_one_list_on_every_process(monkeypatch):
    """The launches a pool's compile lowers again are every process's spills together (`_agreed_refusals`, row
    19211): one that found none takes the launch its peer reports, of the two configs its program launches
    alike the one the peer names, with the roles that spilled; a spill either process's program launches
    nowhere is refused on both; and a process compiling alone keeps its own list."""
    import itertools

    from kernel_compile import lowered_for
    from test_tuning import _shapes, step

    from dew.nn.kernels import norm_swiglu, tuning
    from dew.nn.kernels.templates import refusals, report

    def twice(*given):
        own = step()(*given)
        with tuning.pinned({norm_swiglu.RmsForward: norm_swiglu.RowsConfig(1, 1)}):
            return own, step()(*given)

    lowered = lowered_for(twice, _shapes(15), "sm80")
    spilled = next(first for first, second in itertools.permutations(refusals._launches(lowered), 2)
                   if first[0] == second[0])
    vote = [spilled[0], tuning.encoded(spilled[1]), "kernel", ["consumer"]]

    def beside(peer, lost=False):
        """A pool of this process and one that votes `peer`, and says whether it `lost` a launch."""
        return lambda ours: [ours, peer if isinstance(ours, list) else lost]

    monkeypatch.setattr(jax, "process_count", lambda: 2)
    assert report._agreed_refusals([], lowered, beside([vote])) == [(spilled, ("kernel", ("consumer",)))]
    assert report._agreed_refusals([], lowered, None) == []
    for pool in (beside([["another launch", *vote[1:]]]), beside([vote], lost=True)):
        with pytest.raises(RuntimeError):
            report._agreed_refusals([], lowered, pool)
