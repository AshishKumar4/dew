"""A prefix cache's pages kept in files (`PagedKV.prefix_store`): a server reads what an earlier one computed
from the same weights and nothing computed from others, each request drawing what it draws over the pages the
server itself holds."""

import contextlib
import dataclasses
import functools
import gc
import operator
import os
import shutil
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from model_support import attending, decoder, initialized
from process_support import compiled_on_this_thread
from serving_support import assert_same_draws, assert_same_generation, paged_rows

from dew import kernels
from dew.inference import PagedKV, Server, TextGeneration
from dew.inference.prefix_store import PrefixStore, store_identity
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.kernels.generation import run_precision
from dew.nn.numerics import Numerics
from dew.nn.progress import END, Progress
from dew.sampling import Sampling, Speculative

SHARED = [1 + 5 * place % 12 for place in range(20)]
"""Five pages of four prompt tokens the requests begin with."""
FIRST, SECOND, THIRD = ([*SHARED, *tail] for tail in ((10, 11), (12, 3, 4), (6, 7)))
BUDGET = 6


class Scaled(CausalTransformer):
    """A user's decoder that holds a function of its own."""

    scale: Callable[[jax.Array], jax.Array] = jnp.negative


def served(kind: str, key: int = 0) -> TextGeneration:
    """A greedy task over weights drawn from `key`: a decoder of attention alone (`attention`), one that keeps
    a recurrent state a row beside its pages (`parallel`), or one drafting speculative blocks with two
    prediction depths, whose pages hold its drafter's keys too (`drafting`)."""
    depths = 2 if kind == "drafting" else 0
    model = decoder("parallel" if kind == "parallel" else "attention").clone(
        max_seq_len=128, num_nextn_predict_layers=depths)
    return TextGeneration(model, initialized(model, jnp.ones((1, 4), jnp.int32), key=key), sampling=Sampling(
        temperature=0.0, strategy=Speculative(block=3) if depths else None))


def opened(task: TextGeneration, path, *, pages: int = 40, page_size: int = 4, slots: int = 2,
           capacity: int = 64, **cache) -> Server:
    """A server of `task` that keeps its prefixes under `path`, over a pool of `pages` pages."""
    return Server.from_task(task, slots=slots, capacity=capacity, cache=PagedKV(
        page_size=page_size, pages=pages, prefix_cache=True, prefix_store=path, **cache))


def drawn(server: Server, *prompts: list[int]) -> list:
    """`prompts`' generations, submitted together."""
    tickets = [server.submit(prompt, BUDGET, key=key) for key, prompt in enumerate(prompts)]
    server.run()
    return [ticket.result() for ticket in tickets]


PAGE = {"page": {"key": jax.ShapeDtypeStruct((1, 4, 4), np.uint8)}}
"""What a store alone keeps in these tests: pages of sixteen bytes."""
SIZE = 4 * 4 + 4
"""The bytes of such a page's file."""


def store_of(path: Path, most: int | None, name: str = "0") -> PrefixStore:
    """A store under `path` bounded at `most` bytes, writing pages of `PAGE` in the directory `name` names."""
    store = PrefixStore(path, most, room=8)
    store.use(store.opening(name * 32, PAGE))
    return store


def put(store: PrefixStore, *entries: int) -> None:
    """`store` handed the page each of `entries` names, filled with it, each on disk before the next."""
    for entry in entries:
        store.put("page", bytes([entry]), [np.full((4, 4), entry, np.uint8)])
        store.flush()


def written(server: Server) -> PrefixStore:
    """`server`'s store once all it offered is on disk."""
    store = paged_rows(server).pages[0].store
    assert store is not None
    store.flush()
    return store


def filled(task: TextGeneration, path: Path):
    """`SECOND`'s generation by a server that stored the prefix it shares with `FIRST` under `path`."""
    server = opened(task, path)
    drawn(server, FIRST)
    (second,) = drawn(server, SECOND)
    written(server)
    return second


@attending("reference")
@pytest.mark.parametrize("kind", ["attention", "parallel", "drafting"])
def test_a_server_reads_the_prefixes_an_earlier_one_stored(kind, tmp_path):
    """Requests of a server just opened, with nothing else to do, read a prefix an earlier server stored as
    its second request read it, each drawing to the bit what the earlier one's drew from its own pages: over
    attention alone, over a recurrent state read with the pages, and over a drafter's keys beside the
    model's, and whether it opened after the earlier one wrote it or before (row 19696). A server of other
    weights reads none of it, nor does one whose weights are replaced, until it serves the first weights
    again."""
    task = served(kind)
    later, earlier = opened(task, tmp_path), opened(task, tmp_path)
    drawn(earlier, FIRST)
    assert earlier.prefix_hits == 0
    expected = drawn(earlier, SECOND, THIRD)
    hits = earlier.prefix_hits
    assert hits >= 2 * 16, hits
    assert written(earlier).dropped == 0
    for own, theirs in zip(drawn(later, SECOND, THIRD), expected, strict=True):
        assert_same_generation(own, theirs)
    assert later.prefix_hits == hits

    others = served(kind, key=1)
    stranger = opened(others, tmp_path)
    (alone,) = drawn(stranger, SECOND)
    assert stranger.prefix_hits == 0
    later.reload(others.variables)
    (own,) = drawn(later, SECOND)
    assert_same_generation(own, alone)
    assert later.prefix_hits == hits
    later.reload(task.variables)
    for own, theirs in zip(drawn(later, SECOND, THIRD), expected, strict=True):
        assert_same_generation(own, theirs)
    assert later.prefix_hits == 2 * hits


@attending("reference")
@pytest.mark.parametrize("kind, host_pages", [("attention", 0), ("parallel", 4)],
                         ids=["pages-no-host-tier", "states-a-small-host-tier"])
def test_a_reclaimed_prefix_comes_back_from_the_store(kind, host_pages, tmp_path):
    """A pool of ten pages, whose one row's prompt fills six, reclaims a prompt's pages as others run, past
    what its host tier holds: the prompt's repeat reads its whole prefix back from the store, with its row's
    state where it keeps one, and draws to the bit what it draws over pages that never left the device."""
    task = served(kind)
    others = [[(token + shift) % 12 + 1 for token in FIRST] for shift in range(1, 4)]
    roomy = opened(task, tmp_path / "roomy", slots=1)
    drawn(roomy, FIRST)
    (expected,) = drawn(roomy, FIRST)
    assert roomy.prefix_hits == 20

    server = opened(task, tmp_path / "small", pages=10, slots=1, host_pages=host_pages)
    for prompt in (FIRST, *others):
        drawn(server, prompt)
    written(server)
    assert server.prefix_hits == 0
    (again,) = drawn(server, FIRST)
    assert server.prefix_hits == 20
    assert_same_generation(again, expected)


@attending("reference")
def test_a_state_comes_back_from_the_store_to_pages_that_never_left(tmp_path):
    """A server that keeps one row state gives a prompt's up as another prompt's takes its place, both
    prompts' pages still on the device: the first one's repeat reads the state alone back from the store and
    shares every page, drawing to the bit what it draws where the state never left."""
    task = served("parallel")
    other = [token % 12 + 1 for token in FIRST]
    roomy = opened(task, tmp_path / "roomy", slots=1, prefix_states=2)
    server = opened(task, tmp_path / "one", slots=1, prefix_states=1)
    for each in (roomy, server):
        drawn(each, FIRST)
        drawn(each, other)
        written(each)
        assert each.prefix_hits == 0
    assert not list(tmp_path.glob("one/*/page-*"))
    assert len(list(tmp_path.glob("one/*/state-*"))) == 1
    (expected,), (again,) = drawn(roomy, FIRST), drawn(server, FIRST)
    assert roomy.prefix_hits == server.prefix_hits == 20
    assert_same_generation(again, expected)


@attending("reference")
@pytest.mark.parametrize("harm", ["gone", "cut short", "a bit flipped", "refused"])
def test_a_harmed_entry_is_computed_again(harm, tmp_path, caplog):
    """A stored page another server evicted, a crash cut short or a disk changed a bit of is a miss: a request
    reads the pages before it, computes it and those after it again, and draws what it draws alone; and so of
    one the disk refuses to read (here a directory in its place), which is counted and logged as an error,
    where none of the others is (row 19693: it passed for one evicted)."""
    task = served("attention")
    filled(task, tmp_path)
    later = opened(task, tmp_path)
    third = paged_rows(later).pages[0].names(np.asarray(SECOND, np.int32), 3)[-1]
    (path,) = tmp_path.glob(f"*/page-{third.hex()}")
    if harm == "gone":
        path.unlink()
    elif harm == "cut short":
        os.truncate(path, path.stat().st_size // 2)
    elif harm == "refused":
        path.unlink()
        path.mkdir()
    else:
        held = bytearray(path.read_bytes())
        held[len(held) // 3] ^= 1
        path.write_bytes(held)
    (own,) = drawn(later, SECOND)
    assert later.prefix_hits == 8
    assert_same_draws(own, task([SECOND], BUDGET, key=0))
    assert any(record.levelname == "ERROR" for record in caplog.records) == (harm == "refused")
    assert written(later).refused == (harm == "refused")


@attending("reference")
def test_no_page_of_replaced_weights_is_stored_under_the_next(tmp_path):
    """A request that shares an earlier prompt's pages is cancelled as it waits, so its step owes the store
    those pages and runs nothing, and the weights are replaced: a later server of the new weights reads none
    of them, and draws what those weights draw alone."""
    task, others = served("attention"), served("attention", key=1)
    server = opened(task, tmp_path)
    drawn(server, FIRST)
    withdrawn = server.submit(SECOND, BUDGET, key=0)
    server.cancel(withdrawn)
    server.step()
    server.reload(others.variables)
    drawn(server, THIRD)
    written(server)
    later = opened(others, tmp_path)
    (own,) = drawn(later, SECOND)
    assert later.prefix_hits == 0
    assert_same_draws(own, others([SECOND], BUDGET, key=0))


@attending("reference")
def test_a_burst_after_a_restart_reads_its_shared_prefix_from_the_store(tmp_path):
    """More requests at once than the store reads ahead for one by one, all sharing one stored prefix, on a
    server just opened: its pages are read once for them all, and none computes the prefix again."""
    task = served("attention")
    filled(task, tmp_path)
    later = opened(task, tmp_path, pages=80, slots=8)
    prompts = [[*SHARED, 1 + at, 2 + at] for at in range(8)]
    for key, (own, prompt) in enumerate(zip(drawn(later, *prompts), prompts, strict=True)):
        assert_same_draws(own, task([prompt], BUDGET, key=key))
    assert later.prefix_hits == len(prompts) * len(SHARED)


def longer(task: TextGeneration, capacity: int) -> TextGeneration:
    """`task` over its model at `capacity` positions."""
    return TextGeneration(task.model.clone(max_seq_len=capacity), task.variables, sampling=task.sampling)


@attending("reference")
@pytest.mark.parametrize("kind, read", [("attention", 15), ("attention", 12), ("parallel", 12)],
                         ids=["whole", "a page damaged", "a state partway"])
def test_a_request_whose_prefix_is_stored_is_seated_over_a_grown_pool_by_a_step_compiled_behind(
        kind, read, tmp_path):
    """A pool's next size compiles behind the steps before the store looks for a waiting request's prefix.
    The request is seated over the larger pool by a step compiled there, wherever its prefix's read ends: at
    its last page, at a page before one that proves damaged (row 19582), or, its pages all stored, at the
    deepest row state an earlier prompt left. The thread that serves compiles none."""
    # A pool that grows begins at 2048 slots of pages a row: eight pages, then the row's sixteen.
    task, size = longer(served(kind), 4096), 256
    opening = functools.partial(opened, task, tmp_path, slots=1, capacity=4096, page_size=size)
    prompt, beside = ([1 + step * place % 12 for place in range(length)] for step, length in (
        (7, 15 * size + 1), (5, 1100)))
    # Two states at once: one a prompt reads, and the one it leaves.
    earlier, stored = opening(prefix_states=2), []
    for pages in (12, 13, 15) if kind == "attention" else (12, 15):
        # A page is stored once a second request reads it.
        drawn(earlier, prompt[:pages * size + 1])
        drawn(earlier, prompt[:pages * size + 1])
        written(earlier)
        stored.append(set(tmp_path.glob("*/page-*")))
        assert len(stored[-1]) == pages
    if kind == "attention" and read == 12:
        page, = stored[1] - stored[0]
        page.write_bytes(page.read_bytes()[:-1])
    if kind == "parallel":
        # Its fourteen pages are stored, and of the states kept, after twelve pages and fifteen, it reads one.
        prompt = prompt[:14 * size + 1]

    server = opening(pages=None)
    pool, = paged_rows(server).pages
    begun = pool.count
    server.submit(beside, BUDGET, key=0)
    waiting = server.submit(prompt, BUDGET, key=1)
    while server.programs.ahead is None:
        server.step()
    server.programs.ahead[1].result()
    with compiled_on_this_thread() as compiled:
        server.run()
    assert not [name for name in compiled if "step" in name or "grown" in name], compiled
    assert begun < pool.count and server.prefix_hits == read * size
    assert_same_draws(waiting.result(), task([prompt], BUDGET, key=1))


@attending("reference")
def test_a_pool_compiled_ahead_counts_the_pages_a_waiting_request_still_reads(tmp_path):
    """A larger pool is compiled for a waiting prompt whose stored pages are still being read, by all it may
    have left once the read ends: its last token, or its tokens from any page's end where one proves gone."""
    task, size = longer(served("attention"), 4096), 256
    opening = functools.partial(opened, task, tmp_path, slots=2, capacity=4096, page_size=size)
    prompt, beside = ([1 + step * place % 12 for place in range(length)] for step, length in (
        (7, 15 * size + 1), (5, 2100)))
    earlier = opening()
    drawn(earlier, prompt)
    drawn(earlier, prompt)
    written(earlier)
    server = opening(pages=None)
    with unread(tmp_path):
        for key, each in enumerate((beside, prompt)):
            server.submit(each, BUDGET, key=key)
        while server.programs.ahead is None:
            server.step()
        larger = server.programs.ahead[1].result()
        assert server.occupancy == 1 and server.queued == 1
    assert {each.piece.width for each in larger.admits} == {64, 512, 1024, 2048, 4096}
    server.run()


@attending("reference")
def test_a_pool_compiled_ahead_counts_the_pages_a_row_beside_still_writes():
    """A larger pool is compiled for a waiting prompt whose first pages a row seated before it is to write in
    a later step: its 1900 tokens now, its last 204 once they are written."""
    first, second = ([place % 11 + start for place in range(1700)] for start in (1, 2))
    # Two such rows hold more than half the pages the pool begins at, 2048 slots of them a row.
    server = Server.from_task(longer(served("attention"), 4096), slots=3, capacity=4096, admission=1,
                              cache=PagedKV(page_size=32, prefix_cache=True))
    for prompt in (first, second, [*second, *first[:200]]):
        server.submit(prompt, BUDGET, key=0)
    while server.programs.ahead is None:
        server.step()
    assert server.occupancy == 2 and server.queued == 1
    larger = server.programs.ahead[1].result()
    assert {size.piece.width for size in larger.admits} == {2048, 256}


@attending("reference")
def test_a_reload_whose_store_cannot_open_leaves_the_server_on_the_weights_it_had(tmp_path):
    """A reload whose directory in the store cannot be made (its path a file by then) raises before anything
    is replaced: the server draws on by the weights it had."""
    task, path = served("attention"), tmp_path / "prefixes"
    server = opened(task, path)
    shutil.rmtree(path)
    path.write_text("")
    with pytest.raises(OSError):
        server.reload(served("attention", key=1).variables)
    (own,) = drawn(server, FIRST)
    assert_same_draws(own, task([FIRST], BUDGET, key=0))


def test_a_stores_directory_is_named_by_all_that_its_keys_depend_on():
    """A model's settings, the precision, the kernels named for its ops, the kind of its devices and the point
    of its run it is served at, its weights' values, the tokens past a page its keys read, the
    implementation its rounding keys are of and the shapes a page takes each name another directory, as
    does a function the model holds by what it closes over, and an equal model over equal weights the same
    one, whatever pool its cache is laid in."""
    def scaled(by):
        return lambda value: value * by

    task = served("attention")
    shapes = {"page": {"key": jax.ShapeDtypeStruct((1, 4, 4), np.float32)}}
    wider = {"page": {"key": jax.ShapeDtypeStruct((1, 8, 4), np.float32)}}
    named = functools.partial(store_identity, task.model, task.variables, shapes, progress=END, prng=None,
                              lookahead=0, devices=jax.devices(), alone=True)
    of = functools.partial(store_identity, shapes=shapes, progress=END, prng=None, lookahead=0,
                           devices=jax.devices(), alone=True)
    gpus = [SimpleNamespace(platform="gpu", device_kind=kind) for kind in ("NVIDIA H100", "NVIDIA B200")]
    nudged = jax.tree.map(lambda leaf: leaf.at[(0,) * leaf.ndim].add(1e-3), task.variables)
    pooled = served("attention").model
    pooled = pooled.with_kv_cache(dataclasses.replace(pooled.kv_cache, page_size=4, pages=80, groups=2))
    paged = task.model.with_kv_cache(dataclasses.replace(task.model.kv_cache, page_size=4, pages=40))
    assert of(paged, task.variables) == of(pooled, jax.tree.map(jnp.copy, task.variables))
    names = [named(), *(of(model, task.variables) for model in (
        task.model.clone(rope_theta=5000.0), task.model.clone(dtype=jnp.bfloat16),
        *(Scaled(vocab_size=16, scale=scale) for scale in (jnp.negative, scaled(2.0), scaled(3.0))))),
        named(progress=Progress(jnp.int32(1))), named(progress=Progress(jnp.int32(2))),
        named(prng="threefry2x32"), named(lookahead=2), *(named(devices=[gpu]) for gpu in gpus), of(
            task.model, task.variables, shapes=wider), of(task.model, nudged)]
    with run_precision(Numerics(forms="accurate")):
        names.append(named())
    for scan in ("plain", "scanned"):
        with kernels.use(layer_scan=scan):
            names.append(named())
    # Another than the tests' own processes run at (`lane_environment`'s "highest").
    with jax.default_matmul_precision("tensorfloat32"):
        names.append(named())
    assert len(set(names)) == len(names), names


def test_a_quantized_models_directory_is_its_recipes():
    """A model whose weights alone Qwix quantizes, and one whose activations it quantizes too, over the same
    weights: each names a directory of its own, and neither the plain model's."""
    pytest.importorskip("qwix")
    from dew.quantization import Quantization

    task = served("attention")
    shapes = {"page": {"key": jax.ShapeDtypeStruct((1, 4, 4), np.float32)}}
    models = [task.model, *(Quantization(weight_only=only).apply(task.model) for only in (True, False))]
    names = {store_identity(model, task.variables, shapes, progress=END, prng=None, lookahead=0,
                            devices=jax.devices(), alone=True) for model in models}
    assert len(names) == 3


@attending("reference")
def test_servers_built_under_other_numerics_or_kernels_share_no_directory(tmp_path):
    """Three servers of one task, which states neither, over one store, the second built inside a run's
    accurate forms and the third inside a block that names a kernel: each keeps a directory of its own, since
    its steps trace under what was in effect as it was built (row 19529: the third read the first's pages,
    another kernel's)."""
    task = served("attention")
    opened(task, tmp_path)
    with run_precision(Numerics(forms="accurate")):
        opened(task, tmp_path)
    with kernels.use(layer_scan="plain"):
        opened(task, tmp_path)
    assert len([path for path in tmp_path.iterdir() if path.is_dir()]) == 3


@pytest.mark.distributed
def test_a_server_of_one_process_opens_its_store_asking_no_other(tmp_path):
    """In a job of three processes the first alone serves over its own devices, with a store: it opens it,
    reloads, draws and refuses weights that lie over the others' devices, while they take part in nothing."""
    from process_support import run_pools

    (served_alone, *idle), = run_pools(
        ("lone_store", tmp_path / "pool", 3,
         {"script": Path(__file__).with_name("serving_worker.py"), "devices": 1}), timeout=300)
    assert served_alone["directories"] == 2 and served_alone["shared"] > 0 and served_alone["refused"]
    assert idle == [{}, {}]


def test_a_store_keeps_its_bytes_and_evicts_the_least_recently_read(tmp_path):
    """A store bounded at five entries' bytes, given a sixth, evicts those read longest ago, whichever
    server's directory holds them, and keeps one a request read since; what it holds stays within its
    bytes. An entry two servers of one directory both offer is written and counted once (row 19696: its second
    write took its bytes again, and evicted what there was room for)."""
    put(store_of(tmp_path, None), *b"a")
    store = store_of(tmp_path, 5 * SIZE, "1")
    put(store, *b"bcde")
    paths = {name: tmp_path / (("0" if name == ord("a") else "1") * 32) / f"page-{name:02x}"
             for name in b"abcdef"}
    for age, name in enumerate(b"abcde"):
        os.utime(paths[name], (1 + age, 1 + age))
    asked, lacked = [b"b", b"none"], functools.partial(operator.contains, ())
    found = store.find(asked, lacked, stateful=False).result()
    (entry,) = store.fetch(asked, 0, lacked, found, stateful=False).entries
    np.testing.assert_array_equal(entry.reading.result()[0], np.full((4, 4), ord("b"), np.uint8))

    put(store, *b"f")
    left = {name for name, path in paths.items() if path.exists()}
    assert {ord("b"), ord("f")} <= left and ord("a") not in left, left
    assert sum(path.stat().st_size for path in tmp_path.glob("*/*")) <= 5 * SIZE
    assert store.wants("page", b"c") and not store.wants("page", b"b")

    both = [store_of(tmp_path / "shared", 2 * SIZE) for _ in range(2)]
    for each, entry in zip([*both, both[0]], (1, 1, 2), strict=True):
        put(each, entry)
    assert {path.name for path in tmp_path.glob("shared/*/page-*")} == {"page-01", "page-02"}


def test_a_write_in_flight_takes_its_room_from_every_server_and_none_takes_it_back(tmp_path, monkeypatch):
    """Two stores bounded by their disk alone, which has room for one entry and a half beyond the headroom:
    while the one writes, the other finds its room taken, stores nothing and leaves the write as it is, which
    is then there whole. The disk's free bytes are those its files' blocks leave, as a filesystem counts them
    (row 19528: a file made longer took no block until it was written, so each found the room free)."""
    from dew.data.retention import DISK_HEADROOM

    page = np.arange(1 << 16, dtype=np.uint8)
    shapes = {"page": {"key": jax.ShapeDtypeStruct((1, *page.shape), np.uint8)}}
    real = shutil.disk_usage

    def disk(path):
        used = sum(file.stat().st_blocks * 512 for file in tmp_path.rglob("*") if file.is_file())
        return real(path)._replace(free=DISK_HEADROOM + 3 * page.size // 2 - used)

    monkeypatch.setattr(shutil, "disk_usage", disk)
    one, another = (PrefixStore(tmp_path, None, room=8) for _ in range(2))
    for index, store in enumerate((one, another)):
        store.use(store.opening(f"{index}" * 32, shapes))
    first, second = tmp_path / ("0" * 32) / "page-61", tmp_path / ("1" * 32) / "page-62"
    with one._claimed(first, page.size) as file:
        assert file is not None
        another.put("page", b"b", [page])
        another.flush()
        assert not second.exists()
        file.write(page.tobytes())
    assert first.read_bytes() == page.tobytes()


def test_a_write_a_crash_left_gives_way_to_an_entry(tmp_path):
    """A store a server opens full of what one that died was writing evicts it for the next entry."""
    left = tmp_path / ("0" * 32) / ".dew-00.tmp"
    left.parent.mkdir()
    left.write_bytes(bytes(5 * SIZE))
    put(store_of(tmp_path, 5 * SIZE), *b"a")
    assert [path.name for path in left.parent.iterdir()] == ["page-61"]


def test_a_write_that_took_its_room_before_a_lower_bound_is_held_to_it(tmp_path):
    """An entry of six pages' bytes is being written as a server that bounds the store at five opens beside
    its writer: the pages there give way at once and the entry as it is published, no server having written
    since (row 19593), so the store has room for the next."""
    free, path = store_of(tmp_path, None), tmp_path / ("0" * 32) / "page-ff"
    put(free, *range(3))
    with free._claimed(path, 6 * SIZE) as file:
        assert file is not None
        bounded = store_of(tmp_path, 5 * SIZE, "1")
        assert not list(path.parent.glob("page-*"))
        file.write(bytes(6 * SIZE))
    assert not path.exists()
    put(bounded, 1)
    assert [each.name for each in tmp_path.glob("*/page-*")] == ["page-01"]


def test_an_entry_that_gives_way_as_it_is_published_is_written_again_once_there_is_room(tmp_path):
    """An entry offered to a store that names no bound, and a server of smaller pages that bounds the store
    below that entry's bytes opening once it took its room: it gives way as it is published, and its store
    wants it again (row 19621: it counted the entry stored, and never wrote it after); the bounded server
    gone, it is written."""
    free, bounded = store_of(tmp_path, None), []
    cleared = free._cleared

    def then_bounded(size, file) -> None:
        cleared(size, file)
        smaller = PrefixStore(tmp_path, SIZE // 2, room=8)
        smaller.use(smaller.opening("1" * 32, {"page": {"key": jax.ShapeDtypeStruct((1, 2, 2), np.uint8)}}))
        bounded.append(smaller)

    free._cleared = then_bounded
    put(free, 1)
    assert bounded and not list(tmp_path.glob("*/page-*"))
    assert free.wants("page", bytes([1]))
    free._cleared = cleared
    bounded.pop()
    gc.collect()
    put(free, 1)
    assert [each.name for each in tmp_path.glob("*/page-*")] == ["page-01"]


def test_a_store_of_one_entry_holds_the_last_one_written(tmp_path):
    """A store with room for one entry and a little more: each entry written takes the place of the one
    before, and is not itself what gives way."""
    store = store_of(tmp_path, SIZE + 1)
    for entry in range(3):
        put(store, entry)
        assert [path.name for path in (tmp_path / ("0" * 32)).iterdir()] == [f"page-{entry:02x}"]


@contextlib.contextmanager
def unread(path: Path) -> Iterator[None]:
    """Each page stored under `path` a pipe nobody writes while the block runs, so a read of it waits; then
    gone, a miss to its readers, whether they have opened it or are still to."""
    files = list(path.glob("*/page-*"))
    assert files
    for file in files:
        file.unlink()
        os.mkfifo(file)
    try:
        yield
    finally:
        ends = [os.open(file, os.O_RDWR | os.O_NONBLOCK) for file in files]
        for file, end in zip(files, ends, strict=True):
            file.unlink()
            os.close(end)


@pytest.mark.parametrize("larger", [None, 40, 5], ids=["one names none", "one names more", "both the same"])
def test_a_store_holds_at_most_what_every_server_that_shares_it_allows(larger, tmp_path):
    """Two stores over one directory, one bounded at five entries' bytes and the other at more, the same or
    nothing but its disk (row 19574: the other filled the directory past the first's bound): what the other
    holds is within the five as soon as the bounded one opens, which writes nothing (row 19593), and neither
    writes it past them while both serve; once the bounded one is gone the other's own bound holds, and the
    number a store that crashed left there bounds nobody. Neither evicts a file of anyone else's under that
    path, however old and however many bytes it takes."""
    others = [tmp_path / "datasets" / "images" / "page-00", tmp_path / "datasets" / "page-00",
              tmp_path / ("2" * 32) / "notes.txt"]
    for path in others:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(bytes(10 * SIZE))
        os.utime(path, (1, 1))

    def held() -> int:
        """The entries' bytes."""
        return sum(path.stat().st_size for name in "01" for path in tmp_path.glob(f"{name * 32}/page-*"))

    free = store_of(tmp_path, None if larger is None else larger * SIZE)
    put(free, *range(12))
    bounded = store_of(tmp_path, 5 * SIZE, "1")
    assert 0 < held() <= 5 * SIZE
    for stores in ([free] * 12, [bounded] * 12, [free, bounded] * 8):
        for entry, store in enumerate(stores):
            put(store, entry)
            assert 0 < held() <= 5 * SIZE

    del bounded, stores, store
    gc.collect()
    (tmp_path / f".prefix.most-{SIZE}-{'0' * 16}").touch()
    put(free, *range(16, 28))
    assert SIZE < held() <= 5 * SIZE if larger == 5 else held() >= 12 * SIZE
    assert all(path.stat().st_size == 10 * SIZE for path in others)


def test_a_server_awaits_the_look_for_a_waiting_requests_pages_and_then_their_read(tmp_path, monkeypatch):
    """The server awaits the look for a waiting request's prefix in the store, however many steps meet it
    running, then the read of what it found, told of the look's end only once a step has taken that."""
    task = longer(served("attention"), 512)

    opening = functools.partial(opened, task, tmp_path, slots=1, capacity=512, page_size=32)
    prompt = [1 + 7 * place % 12 for place in range(481)]
    earlier = opening()
    drawn(earlier, prompt)
    drawn(earlier, prompt)
    written(earlier)
    server = opening()
    (pages,) = paged_rows(server).pages
    assert pages.store is not None
    tell, told = pages.store.read_ended, threading.Event()
    stat, looks = os.stat, threading.Event()

    def held(path, *args, **kwargs):
        assert not str(path).startswith(str(tmp_path)) or looks.wait(120)
        return stat(path, *args, **kwargs)

    def late() -> None:
        # The look's end alone: a read may end once its row is seated.
        while row.fetch is None and not told.is_set():
            time.sleep(1e-3)
        tell()
        told.set()

    with unread(tmp_path):
        pages.store.read_ended = late
        server.submit(prompt, BUDGET, key=0)
        (row,) = server._waiting.queue
        with monkeypatch.context() as looking:
            looking.setattr(os, "stat", held)
            for _ in range(2):
                server.step()
                assert server.awaiting
            looks.set()
        while row.fetch is None:
            server.step()
        assert told.wait(120) and server.awaiting
    server.run()


@attending("reference")
def test_a_server_that_waits_for_its_store_holds_up_no_other_on_its_engine(tmp_path):
    """Two servers on one engine, one with nothing to do but wait for a prefix its store reads, its file a
    pipe nobody writes: the other's requests are drawn meanwhile (row 19576: the engine's one thread waited
    for the read), one submitted to the waiting server that reads nothing is too, and once the read ends its
    request draws what it draws where the prefix is there."""
    from dew.inference import Engine

    task = served("attention")
    expected = filled(task, tmp_path)
    waiting = opened(task, tmp_path)
    other = Server.from_task(task, slots=1, capacity=64)
    engine = Engine(waiting, other)
    engine.start()
    try:
        with unread(tmp_path):
            held = waiting.submit(SECOND, BUDGET, key=0)
            for key in range(3):
                other.submit([3, 1, 4], BUDGET, key=key).result(timeout=120)
            waiting.submit([2, 7], BUDGET, key=0).result(timeout=120)
            assert not held.done()
    finally:
        engine.close()
    assert_same_draws(held.result(), expected)


def test_a_request_withdrawn_while_its_prefix_is_read_ends_its_servers_run(tmp_path):
    """A server run for one request, whose prefix its store reads from a pipe nobody writes: the request
    cancelled, the run ends with the read still held."""
    task = served("attention")
    filled(task, tmp_path)
    server = opened(task, tmp_path)
    with unread(tmp_path):
        ticket = server.submit(SECOND, BUDGET, key=0)
        running = threading.Thread(target=server.run, daemon=True)
        running.start()
        until = time.monotonic() + 120
        while not server.awaiting and time.monotonic() < until:
            time.sleep(0.01)
        assert server.awaiting
        server.cancel(ticket)
        running.join(timeout=60)
        assert not running.is_alive() and not server.busy
    assert ticket.cancelled()
