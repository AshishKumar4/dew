"""A prefix cache's pages kept in files (`PagedKV.prefix_store`): a server reads what an earlier one computed
from the same weights and nothing computed from others, each request drawing what it draws over the pages the
server itself holds."""

import functools
import os
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import linen as nn
from model_support import attending, decoder, initialized
from serving_support import assert_same_draws, assert_same_generation
from test_serving import paged_rows

from dew.inference import PagedKV, Server, TextGeneration
from dew.inference.prefix_store import PrefixStore, store_identity
from dew.sampling import Sampling, Speculative

SHARED = [1 + 5 * place % 12 for place in range(20)]
"""Five pages of four prompt tokens the requests begin with."""
FIRST, SECOND, THIRD = ([*SHARED, *tail] for tail in ((10, 11), (12, 3, 4), (6, 7)))
BUDGET = 6


class Holding(nn.Module):
    """A user's model that computes with a function it is given."""

    function: Callable


def served(kind: str, key: int = 0) -> TextGeneration:
    """A greedy task over weights drawn from `key`: a decoder of attention alone (`attention`), one that keeps
    a recurrent state a row beside its pages (`parallel`), or one drafting speculative blocks with two
    prediction depths, whose pages hold its drafter's keys too (`drafting`)."""
    depths = 2 if kind == "drafting" else 0
    model = decoder("parallel" if kind == "parallel" else "attention").clone(
        max_seq_len=128, num_nextn_predict_layers=depths)
    return TextGeneration(model, initialized(model, jnp.ones((1, 4), jnp.int32), key=key), sampling=Sampling(
        temperature=0.0, strategy=Speculative(block=3) if depths else None))


def opened(task: TextGeneration, path, *, pages: int = 40, slots: int = 2, **cache) -> Server:
    """A server of `task` that keeps its prefixes under `path`, over a pool of `pages` pages."""
    return Server.from_task(task, slots=slots, capacity=64, cache=PagedKV(
        page_size=4, pages=pages, prefix_cache=True, prefix_store=path, **cache))


def drawn(server: Server, *prompts: list[int]) -> list:
    """`prompts`' generations, submitted together."""
    tickets = [server.submit(prompt, BUDGET, key=key) for key, prompt in enumerate(prompts)]
    server.run()
    return [ticket.result() for ticket in tickets]


def written(server: Server) -> PrefixStore:
    """`server`'s store once all it offered is on disk."""
    store = paged_rows(server).pages[0].store
    assert store is not None
    store.flush()
    return store


@attending("reference")
@pytest.mark.parametrize("kind", ["attention", "parallel", "drafting"])
def test_a_server_reads_the_prefixes_an_earlier_one_stored(kind, tmp_path):
    """Requests of a server just opened, with nothing else to do, read a prefix an earlier server stored as
    its second request read it, each drawing to the bit what the earlier one's drew from its own pages: over
    attention alone, over a recurrent state read with the pages, and over a drafter's keys beside the
    model's. A server of other weights reads none of it, nor does one whose weights are replaced, until it
    serves the first weights again."""
    task = served(kind)
    earlier = opened(task, tmp_path)
    drawn(earlier, FIRST)
    assert earlier.prefix_hits == 0
    expected = drawn(earlier, SECOND, THIRD)
    hits = earlier.prefix_hits
    assert hits >= 2 * 16, hits
    assert written(earlier).dropped == 0

    later = opened(task, tmp_path)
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
@pytest.mark.parametrize("host_pages", [0, 4], ids=["no-host-tier", "a-small-host-tier"])
@pytest.mark.parametrize("kind", ["attention", "parallel"])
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
@pytest.mark.parametrize("harm", ["gone", "cut short", "a bit flipped"])
def test_a_harmed_entry_is_computed_again(harm, tmp_path):
    """A stored page another server evicted, a crash cut short or a disk changed a bit of is a miss: a request
    reads the pages before it, computes it and those after it again, and draws what it draws alone."""
    task = served("attention")
    earlier = opened(task, tmp_path)
    drawn(earlier, FIRST)
    drawn(earlier, SECOND)
    written(earlier)
    later = opened(task, tmp_path)
    third = paged_rows(later).pages[0].names(np.asarray(SECOND, np.int32), 3)[-1]
    (path,) = tmp_path.glob(f"*/page-{third.hex()}")
    if harm == "gone":
        path.unlink()
    elif harm == "cut short":
        os.truncate(path, path.stat().st_size // 2)
    else:
        held = bytearray(path.read_bytes())
        held[len(held) // 3] ^= 1
        path.write_bytes(held)
    (own,) = drawn(later, SECOND)
    assert later.prefix_hits == 8
    assert_same_draws(own, task([SECOND], BUDGET, key=0))


def test_a_stores_directory_is_named_by_all_that_its_keys_depend_on():
    """A model's settings, its weights' values, the tokens past a page its keys read and the shapes a page
    takes each name another directory, and an equal model over equal weights the same one; a model holding a
    function made within another, which nothing outside this process can tell from its like, is refused."""
    def made_here(value):
        return value

    task = served("attention")
    shapes = {"page": {"key": jax.ShapeDtypeStruct((1, 4, 4), np.float32)}}
    wider = {"page": {"key": jax.ShapeDtypeStruct((1, 8, 4), np.float32)}}
    named = functools.partial(store_identity, task.model, task.variables, 0, shapes)
    nudged = jax.tree.map(lambda leaf: leaf.at[(0,) * leaf.ndim].add(1e-3), task.variables)
    assert named() == store_identity(served("attention").model, jax.tree.map(jnp.copy, task.variables), 0,
                                     shapes)
    names = [named(), store_identity(task.model.clone(rope_theta=5000.0), task.variables, 0, shapes),
             store_identity(task.model.clone(dtype=jnp.bfloat16), task.variables, 0, shapes),
             store_identity(task.model, nudged, 0, shapes),
             store_identity(task.model, task.variables, 2, shapes),
             store_identity(task.model, task.variables, 0, wider)]
    assert len(set(names)) == len(names), names
    with pytest.raises(ValueError):
        store_identity(Holding(made_here), {}, 0, shapes)


def test_a_store_keeps_its_bytes_and_evicts_the_least_recently_read(tmp_path):
    """A store bounded at five entries' bytes, given a sixth, evicts those read longest ago, whichever
    server's directory holds them, and keeps one a request read since; what it holds stays within its
    bytes."""
    shapes = {"page": {"key": jax.ShapeDtypeStruct((1, 4, 4), np.uint8)}}
    size = 4 * 4 + 4
    leaves = {name: [np.full((4, 4), index, np.uint8)] for index, name in enumerate(b"abcdef")}
    another = PrefixStore(tmp_path, None, room=8)
    another.open("others", shapes)
    another.put("page", b"a", leaves[ord("a")])
    another.flush()
    store = PrefixStore(tmp_path, 5 * size, room=8)
    store.open("mine", shapes)
    for name in b"bcde":
        store.put("page", bytes([name]), leaves[name])
    store.flush()
    paths = {name: tmp_path / ("others" if name == ord("a") else "mine") / f"page-{name:02x}"
             for name in b"abcdef"}
    for age, name in enumerate(b"abcde"):
        os.utime(paths[name], (1 + age, 1 + age))
    fetch = store.fetch([b"b", b"none"], 0, lambda digest: False, stateful=False)
    (entry,) = fetch.entries
    np.testing.assert_array_equal(entry.reading.result()[0], leaves[ord("b")][0])

    store.put("page", b"f", leaves[ord("f")])
    store.flush()
    left = {name for name, path in paths.items() if path.exists()}
    assert {ord("b"), ord("f")} <= left and ord("a") not in left, left
    assert sum(path.stat().st_size for path in tmp_path.glob("*/*")) <= 5 * size
    assert store.wants("page", b"c") and not store.wants("page", b"b")
