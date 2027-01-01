"""A prefix cache's pages kept in files (`PagedKV.prefix_store`): a server reads what an earlier one computed
from the same weights and nothing computed from others, each request drawing what it draws over the pages the
server itself holds."""

import functools
import operator
import os
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from model_support import attending, decoder, initialized
from serving_support import assert_same_draws, assert_same_generation, paged_rows

from dew import kernels
from dew.inference import PagedKV, Server, TextGeneration
from dew.inference.prefix_store import PrefixStore
from dew.nn.kernels.generation import run_precision
from dew.nn.numerics import Numerics
from dew.sampling import Sampling, Speculative

SHARED = [1 + 5 * place % 12 for place in range(20)]
"""Five pages of four prompt tokens the requests begin with."""
FIRST, SECOND, THIRD = ([*SHARED, *tail] for tail in ((10, 11), (12, 3, 4), (6, 7)))
BUDGET = 6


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


def longer(task: TextGeneration, capacity: int) -> TextGeneration:
    """`task` over its model at `capacity` positions."""
    return TextGeneration(task.model.clone(max_seq_len=capacity), task.variables, sampling=task.sampling)


@attending("reference")
@pytest.mark.parametrize("kind, read", [("attention", 15), ("attention", 12), ("parallel", 12)],
                         ids=["whole", "a page damaged", "a state partway"])
def test_a_request_goes_on_from_wherever_the_read_of_its_stored_prefix_ends(kind, read, tmp_path):
    """A request that waits for its seat as the store reads its prefix goes on from where that read ends: at
    its last page, at a page before one that proves damaged (row 19582), or, its pages all stored, at the
    deepest row state an earlier prompt left."""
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
    server.submit(beside, BUDGET, key=0)
    waiting = server.submit(prompt, BUDGET, key=1)
    server.run()
    assert server.prefix_hits == read * size
    assert_same_draws(waiting.result(), task([prompt], BUDGET, key=1))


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
