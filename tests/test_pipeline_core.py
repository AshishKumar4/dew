"""The pipeline's observable order, branch scope and exact positions."""

import contextlib
import dataclasses

import grain.python as grain
import numpy as np
import pytest
from data_support import WideDraw, listed

from dew.data.compile import compile
from dew.data.dataset import DataPartition, Loading
from dew.data.pipeline import Pipeline, Rejected, mix
from dew.data.plan import Environment, Manifest, Plan, fingerprint
from dew.data.sources import Memory

READ = Loading(workers=0, threads=1, read_buffer=0, worker_buffer=1)


@dataclasses.dataclass(frozen=True)
class Odd(grain.MapTransform):
    rejects = True

    def map(self, element):
        return element if int(element["id"]) % 2 else Rejected("even")


def source(count=24):
    return Memory(tuple({"id": np.int32(index)} for index in range(count)))


@dataclasses.dataclass(frozen=True)
class Member:
    """A record marked with the mixture member it came from."""

    index: int

    def __call__(self, element):
        return {**element, "member": np.int32(self.index)}


def member(name, index):
    """A mixture member of eight records, each marked with `index` and drawing as the member draws."""
    return Pipeline(source(8), name=name).map(Member(index)).random_map(WideDraw()).repeat(1)


def test_a_mixture_members_draws_stay_as_they_were_when_another_member_joins():
    """A random step in a mixture member draws by the name the member goes by, not by its place among
    the members: a member joining before it leaves its draws as they were, and two members of one
    name draw apart."""
    def draws(members):
        data = compile(mix(members).batch(4), read="indexed", loading=READ, seed=5)
        with contextlib.closing(data.train(DataPartition())) as stream:
            return {(int(index), int(of)): int(draw) for batch in stream
                    for index, of, draw in zip(batch["id"], batch["member"], batch["draw"], strict=True)}

    alone = draws([member("kept", 1)])
    joined = draws([member("joining", 0), member("kept", 1)])
    assert {key: draw for key, draw in joined.items() if key[1] == 1} == alone
    twins = draws([member("twin", 0), member("twin", 1)])
    assert [twins[index, 0] for index in range(8)] != [twins[index, 1] for index in range(8)]


def assert_resumes(data, reader, saved) -> None:
    """A reader of `data` opened again and set to `saved`, where `reader` stood, reads the four
    batches `reader` reads on from there; both are closed."""
    with contextlib.closing(reader):
        rest = listed(reader, 4)
    with contextlib.closing(data.train(DataPartition())) as resumed:
        resumed.set_state(saved)
        assert listed(resumed, 4) == rest


def test_rejection_iterator_resumes_exactly_and_refuses_topology_change():
    data = compile(Pipeline(source()).shuffle(2).repeat().filter_map(Odd()).batch(3), loading=READ, seed=2)
    reader = data.train(DataPartition())
    listed(reader, 3)
    saved = reader.get_state()
    assert_resumes(data, reader, saved)
    changed = data.train(DataPartition(0, 3))
    with pytest.raises(ValueError):
        changed.set_state(saved)
    changed.close()


def test_dependency_change_preserves_global_resume_only_when_derived_order_matches():
    manifest = Manifest({"name": "test"}, environment=Environment(revision="before"))
    plan = Plan("global", manifest, {"seed": 0}, {"accepted_ids": fingerprint([1, 3, 5])})
    # Dew's revision is the checkpoint step's, not the position's (row 5862): nothing the position holds
    # changed.
    changed = dataclasses.replace(plan, manifest=dataclasses.replace(
        manifest, environment=Environment(revision="after")))
    assert changed.check(plan.record()) == ()
    changed = dataclasses.replace(changed, derived={"accepted_ids": fingerprint([1, 3, 7])})
    with pytest.raises(ValueError):
        changed.check(plan.record())


@dataclasses.dataclass(frozen=True)
class PhysicalMemory(Memory):
    physical: tuple[int, ...] = (4, 6, 10)

    def locality(self):
        return self.physical, False


def test_block_shuffle_is_a_complete_bounded_physical_order_and_resumes():
    stored = PhysicalMemory(source(20).values)
    configured = Pipeline(stored).shuffle(11, block_shards=2).repeat().batch(4)
    data = compile(configured, read="memory", loading=READ)
    reader = data.train(DataPartition())
    first = listed(reader, 5)
    ids = [value for batch in first for value in batch["id"]]
    assert sorted(ids) == list(range(20))
    state = reader.get_state()
    assert_resumes(data, reader, state)
    from dew.data.ordering import BlockShuffle

    blocked = BlockShuffle(grain.MapDataset.source(stored.values), stored.physical, 2, 11)
    order, blocks = blocked._epoch(0)
    assert len(order) == 3
    start = 0
    original_ends = np.cumsum(stored.physical)
    for end in blocks.ends:
        selected = {int(np.searchsorted(original_ends, blocked.placed(index), side="right"))
                    for index in range(start, int(end))}
        assert len(selected) <= 2
        start = int(end)
    changed = compile(Pipeline(stored).shuffle(11, block_shards=3).repeat().batch(4),
                      read="memory", loading=READ).train(DataPartition())
    with pytest.raises(ValueError):
        changed.set_state(state)
    changed.close()


def test_a_window_shuffle_gives_grains_order_and_resumes_grains_saved_position():
    """A window shuffle over a streamed read (`dew.data.ordering.WindowShuffle`) gives its records in the
    order Grain's own window shuffle gives them (`grain.experimental.WindowShuffleIterDataset`), windows of 4
    over 11 records, the last short; and a position Grain's saves part way through a window resumes in it to
    the same records, as one it saves resumes in Grain's (row 15461: it subclassed Grain's private
    iterator, now Grain's public one)."""
    from grain import experimental

    from dew.data.ordering import WindowShuffle

    def stream() -> grain.IterDataset:
        return grain.MapDataset.range(11).to_iter_dataset()

    ours = WindowShuffle(stream(), window=4, seed=7)
    theirs = experimental.WindowShuffleIterDataset(stream(), window_size=4, seed=7)
    assert list(ours) == list(theirs) and sorted(ours) == list(range(11))
    # Six records in, two into the second window: both save the same position, field for field.
    reading = {"ours": iter(ours), "theirs": iter(theirs)}
    given = {name: [next(each) for _ in range(6)] for name, each in reading.items()}
    held = {name: dict(each.get_state()) for name, each in reading.items()}
    assert given["ours"] == given["theirs"] and held["ours"] == held["theirs"], held
    for saved, resumed in (("theirs", ours), ("ours", theirs)):
        # Into an iterator part way already, Dew's holding a window read ahead that the restore drops.
        rest = iter(resumed)
        next(rest)
        rest.set_state(held[saved])
        assert given[saved] + list(rest) == list(theirs), saved
