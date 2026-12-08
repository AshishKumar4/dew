"""Phases on the step clock over reads cut per share (row 5480(a)): a decision run's rows are batched by their
token budget after steps that drop the rows that do not fit, so its order is each share's own, and its phases
read each its own stream (`dew.data.dataset.StepPhases`), opened at the step the phase before it ends, its
position saved and resumed as its own; every batch says the phase it was read in (`dew.batch.PHASE`)."""

import contextlib
import dataclasses
import itertools
import json
import threading
import tracemalloc
from collections.abc import Callable, Iterator
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import phase_device_worker
import pytest
from affine_run import FEATURES, Affine
from test_chain_compile import Tokens
from test_data_mixtures import (
    READ,
    Indexed,
    Regression,
    assert_same,
    checkpointed_trainer,
    ids as batch_ids,
    parameters,
    taken,
)

from dew import _position
from dew.batch import PHASE, VALID_ROWS, Phase
from dew.data import Memory, Phase as DataPhase, Steps, Tokens as Committed, mix, phases
from dew.data.compile import compile
from dew.data.dataset import Checkpointable, Closeable, DataPartition, Loader, PhasedStream, Ramp, StepPhases
from dew.data.pipeline import DeviceStep, Pipeline
from dew.data.plan import PlanChanged
from dew.data.ramp import RampedStream, ramped
from dew.mesh import LayoutRefused
from dew.objectives.base import Aux, Objective
from dew.training import Checkpoints, Layout, Trainer, TrainerAdvanced


def fits(row) -> bool:
    """Whether a row fits its window: a decision run's step drops the rows that do not."""
    return int(row["length"]) % 5 != 0


def source(tag: int):
    """A corpus of 48 rows whose ids say they are the `tag`th source's, of uneven lengths, some dropped,
    batched by a budget of 128 tokens (eight rows, which a mesh of eight devices divides): read per
    share."""
    return _budget(tag, 128)


def chain(*ends):
    """Two sources read in two phases on the step clock, the first's to `ends[0]`, the second's on."""
    return phases(DataPhase(source(1), Steps(ends[0])), DataPhase(source(2)))


def resumes_as_read(loader, whole, stops) -> None:
    """A read of `loader` stopped at each of `stops`, saved and resumed, reads `whole` (an unstopped read's
    steps) on from where it stopped."""
    for stop in stops:
        head, stopped = read(loader, stop)
        saved = stopped.get_state()
        stopped.close()
        resumed = loader.train(DataPartition())
        resumed.set_state(saved)
        rest, resumed = read(loader, len(whole) - stop, resumed)
        resumed.close()
        assert head + rest == whole, stop


def read(loader, steps: int, stream=None):
    """`steps` batches of `loader`'s training read, each its real rows' ids and its phase; and the stream."""
    stream = stream if stream is not None else loader.train(DataPartition())
    batches = []
    for batch in itertools.islice(stream, steps):
        keep = batch.get(VALID_ROWS, np.ones(len(batch["id"]), bool))
        batches.append((np.asarray(batch["id"])[keep].tolist(), batch[PHASE]))
    return batches, stream


@pytest.mark.parametrize("read_as", ["indexed", "streamed"])
def test_phases_over_reads_cut_per_share_each_read_their_own_rows_and_resume_as_read(read_as):
    """Two sources in two phases on the step clock, each batched by its tokens after a step that drops
    rows: every batch of phase p holds rows of its own source alone and says its phase, and a read stopped
    at any step, inside either phase or at their boundary, resumed reads what the read never stopped
    reads."""
    loader = compile(chain(3), read=read_as, loading=READ)
    whole, stream = read(loader, 7)
    stream.close()
    assert [phase for _, phase in whole] == [Phase(0)] * 3 + [Phase(1)] * 4
    assert all(ids and {row // 1000 for row in ids} == {phase.index + 1} for ids, phase in whole)
    resumes_as_read(loader, whole, range(1, 7))


def test_a_resume_into_phases_that_moved_an_end_the_run_passed_is_refused():
    """A run saved in its second phase resumes only into phases whose first ends where the saved run's did:
    a phase the run has read cannot change under it."""
    _, stopped = read(compile(chain(3), read="indexed", loading=READ), 5)
    saved = stopped.get_state()
    stopped.close()
    moved = compile(chain(2), read="indexed", loading=READ).train(DataPartition())
    with pytest.raises(ValueError):
        moved.set_state(saved)
    moved.close()


def member(tag: int, endless: bool = False, rows: int = 48):
    """A corpus of `rows` rows whose ids say they are the `tag`th source's, in id order, of uneven lengths,
    some dropped as too long: a mix's member, which its mix reads again from its start where it runs out,
    or `endless` itself."""
    held = [{"id": np.int32(1000 * tag + index), "length": np.int32(3 + index % 11)} for index in range(rows)]
    chain = Memory(held).map(Tokens()).filter(fits, reason="too_long")
    return chain.repeat() if endless else chain


SHARED_ROWS = 192

SHARED = member(1, rows=SHARED_ROWS)
"""The corpus phases share: its ids in its order, those that fit (`KEPT`)."""

KEPT = [1000 + index for index in range(SHARED_ROWS) if (3 + index % 11) % 5 != 0]


def first_pass(batches, records: int):
    """`batches`' steps until they trained more than `records` of `SHARED`, short of its mix reading it a
    second time: what a read trains of it across its phases' boundaries, each record once."""
    kept, seen = [], 0
    for ids, phase in batches:
        seen += sum(row // 1000 == 1 for row in ids)
        if seen > records:
            break
        kept.append((ids, phase))
    return kept


def shared_phases(elastic: bool = False):
    """Two phases on the step clock sharing `SHARED`, each its own mix: the first with another corpus, its
    draws shuffled within windows of six after the mix and batched by 128 tokens, to step 3; the second
    with a third corpus at other weights, unshuffled and batched by 64 tokens, on; each
    read elastically where asked (`Pipeline.elastic`)."""
    first = mix([SHARED, member(2, endless=True)], weights=(0.5, 0.5)).shuffle(1, streamed=6)
    second = mix([SHARED, member(3, endless=True)], weights=(0.25, 0.75))
    if elastic:
        first, second = first.elastic(), second.elastic()
    return phases(DataPhase(first.batch(tokens=128), Steps(3)), DataPhase(second.batch(tokens=64)))


def shared_ids(batches) -> tuple[list[int], list[int]]:
    """The ids of `SHARED` each phase of `batches` trains, in order."""
    by_phase: tuple[list[int], list[int]] = ([], [])
    for ids, phase in batches:
        by_phase[phase.index].extend(row for row in ids if row // 1000 == 1)
    return by_phase


@pytest.mark.parametrize("read_as", ["indexed", "streamed"])
def test_phases_that_share_a_corpus_train_each_of_its_records_once_across_their_boundary(read_as):
    """Two phases on their own streams sharing a corpus, the first shuffling its draws after its mix and the
    second batching them otherwise: the second continues the corpus where the run left it, so each of its
    records is trained once, none lost, the ones the first phase's shuffle still held trained by the
    second, until its mix reads it again; and a read stopped at any step, in either phase or at their
    boundary, resumed reads what the read never stopped reads."""
    loader = compile(shared_phases(), read=read_as, loading=READ)
    whole, stream = read(loader, 24)
    stream.close()
    first, second = shared_ids(first_pass(whole, len(KEPT)))
    assert first and second and not set(first) & set(second)
    trained = sorted(first + second)
    assert trained == KEPT[:len(trained)]
    assert first != sorted(first), "the first phase's shuffle reorders the draws it trains"
    resumes_as_read(loader, whole, (2, 3, 4, 6))


@pytest.mark.parametrize("read_as", ["indexed", "streamed"])
def test_phases_that_share_a_concat_continue_its_join_across_their_boundary(read_as):
    """Two phases on their own streams sharing a concatenation, a member of each one's mix: the second
    continues the join where the run left it, so each of its records is trained once across the boundary,
    in the join's order (the first dataset's, then the second's), until its mix reads it again; and a read
    stopped in either phase or at their boundary, resumed, reads what the read never stopped reads."""
    from dew.data import concat

    joined = concat([member(1, rows=96), member(4, rows=96)])
    kept = [1000 * tag + index for tag in (1, 4) for index in range(96) if (3 + index % 11) % 5 != 0]
    first = mix([joined, member(2, endless=True)], weights=(0.5, 0.5))
    second = mix([joined, member(3, endless=True)], weights=(0.25, 0.75))
    loader = compile(phases(DataPhase(first.batch(tokens=128), Steps(3)),
                            DataPhase(second.batch(tokens=64))), read=read_as,
                     loading=READ)
    whole, stream = read(loader, 24)
    stream.close()
    by_phase: tuple[list[int], list[int]] = ([], [])
    for ids, phase in whole:
        by_phase[phase.index].extend(row for row in ids if row // 1000 in (1, 4))
    trained = (by_phase[0] + by_phase[1])[:len(kept)]
    assert by_phase[0] and by_phase[1] and trained == kept[:len(trained)]
    resumes_as_read(loader, whole, (2, 3, 4, 6))


def test_three_phases_sharing_a_corpus_through_a_short_shuffled_middle_train_each_record_once():
    """Three phases sharing a corpus, the first two shuffling their draws after their mixes and the middle one
    a single step, which ends before it draws past every pull the first trained ahead: the third continues
    from those too, so each record is trained once, none lost; one of the first's members is itself a mix,
    which draws nothing the run carries; and a read stopped in the middle or the last phase, resumed, reads
    what the read never stopped reads."""
    nested = mix([member(4, endless=True), member(5, endless=True)])
    first = mix([SHARED, nested], weights=(0.5, 0.5)).shuffle(1, streamed=6).batch(tokens=128)
    middle = mix([SHARED, member(2, endless=True)], weights=(0.5, 0.5)).shuffle(2, streamed=4)
    middle = middle.batch(tokens=64)
    last = mix([SHARED, member(3, endless=True)], weights=(0.25, 0.75)).batch(tokens=64)
    loader = compile(phases(DataPhase(first, Steps(3)), DataPhase(middle, Steps(4)), DataPhase(last)),
                     read="indexed", loading=READ)
    whole, stream = read(loader, 24)
    stream.close()
    passed = first_pass(whole, len(KEPT))
    trained = [row for ids, _ in passed for row in ids if row // 1000 == 1]
    assert {phase.index for _, phase in passed} == {0, 1, 2}
    assert len(trained) == len(set(trained)) and sorted(trained) == KEPT[:len(trained)]
    resumes_as_read(loader, whole, (3, 4, 5))


def test_phases_that_share_a_corpus_continue_it_on_every_share_of_their_reads():
    """Two shares of phases sharing a corpus each continue their own cut of it: on each, every record of
    the corpus the share reads is trained once across the boundary, and no share trains another's."""
    loader = compile(shared_phases(), read="indexed", loading=READ)
    held: list[list[int]] = []
    for index in range(2):
        batches, stream = read(loader, 16, loader.train(DataPartition(index, 2)))
        stream.close()
        # Short of the share's own cut of the corpus read again.
        first, second = shared_ids(first_pass(batches, len(KEPT) // 2 - 4))
        # Each phase of the share trains the corpus, the second past the first.
        assert first and second and not set(first) & set(second)
        held.append(first + second)
    assert not set(held[0]) & set(held[1])
    assert all(len(ids) == len(set(ids)) for ids in held)


@pytest.mark.parametrize("resumed", [1, 4])
def test_elastic_phases_that_share_a_corpus_resume_inside_the_second_on_another_share_count(resumed):
    """Elastic phases sharing a corpus, saved by two shares inside the second phase, resume on another count
    of shares: between them they read the next steps' rows one reader reads, the shared corpus continued
    where the run left it, as every reader of an elastic read names its draws alike."""
    loader = compile(shared_phases(elastic=True), read="indexed", loading=READ)
    whole = [ids for ids, _ in read(loader, 7, loader.train(DataPartition()))[0]]
    shares = [loader.train(DataPartition(index, 2)) for index in range(2)]
    for share in shares:
        list(itertools.islice(share, 5))
    (state,) = {share.get_state() for share in shares}
    again = [loader.train(DataPartition(index, resumed)) for index in range(resumed)]
    for share in again:
        share.set_state(state)
    for step in (5, 6):
        held = sorted(itertools.chain.from_iterable(_ids(next(share)) for share in again))
        assert held == sorted(whole[step])


@pytest.mark.parametrize("read_as", ["indexed", "streamed"])
def test_phases_that_read_a_corpus_alone_continue_it_across_their_boundary(read_as):
    """Two phases on their own streams each reading a corpus alone, in batches of their own: the second
    continues it where the run left it, each record trained once and in order, as phases reading it as the
    one member of a mix of their own do (`_alone_mixed`), where they were refused (row 5400); and a read
    stopped in either phase or at their boundary, resumed, reads what the read never stopped reads."""
    alone = phases(DataPhase(SHARED.repeat().batch(tokens=128), Steps(3)),
                   DataPhase(SHARED.repeat().batch(tokens=64)))
    loader = compile(alone, read=read_as, loading=READ)
    whole, stream = read(loader, 24)
    stream.close()
    first, second = shared_ids(first_pass(whole, len(KEPT)))
    assert first and second
    assert first + second == KEPT[:len(first) + len(second)]
    resumes_as_read(loader, whole, (2, 3, 4, 6))


def read_each_its_own(corpus, read_as: str = "streamed") -> None:
    """Two phases on the step clock, the first two steps reading `corpus(1)` and the next two `corpus(2)`
    (ids 1000 and 2000 on), read `read_as` (streamed, or in one global order: indexed, or held in memory,
    whose staged phases read the rows the read made of each store): each phase its own records, the
    second's from its own start, where one cursor or one tally for both continued past the records the
    first phase read."""
    loader = compile(phases(DataPhase(corpus(1), Steps(2)), DataPhase(corpus(2))), read=read_as,
                     loading=READ)
    batches, stream = read(loader, 4)
    assert isinstance(stream, Closeable)
    stream.close()
    assert {id_ // 1000 for ids, phase in batches[:2] for id_ in ids} == {1}
    assert {id_ // 1000 for ids, phase in batches[2:] for id_ in ids} == {2}
    assert batches[2][0][0] == 2000


def test_phases_reading_two_unnamed_grain_corpora_of_one_length_read_each_its_own():
    """Two phases on the step clock each reading its own unnamed Grain corpus, of one length and alike in
    every stated field, read streamed: each phase its own records, the two no shared corpus (row 14119:
    keyed alike by their fingerprints, the second read as continuing the first and refused)."""
    import grain.python as grain

    from dew.data import from_grain

    def corpus(tag: int):
        held = [{"id": np.int32(1000 * tag + index), "length": np.int32(4)} for index in range(48)]
        return from_grain(grain.MapDataset.source(held)).map(Tokens()).repeat().batch(tokens=64)

    read_each_its_own(corpus)


@pytest.mark.parametrize("read_as", ["streamed", "indexed", "memory"])
def test_phases_reading_two_unnamed_torch_corpora_of_one_class_read_each_its_own(read_as):
    """Two phases on the step clock each reading its own unnamed torch dataset, of one class and length and
    alike in every stated field, their descriptions alike (an unnamed store's is its type's), read streamed
    or in one global order, indexed or held in memory: each phase its own records, the two no shared corpus
    (train 1490's P-F7: read as one corpus by their descriptions, the second phase continuing the first's;
    train 1504's F5: the global order's tally by description)."""
    import torch

    from dew.data import from_torch

    class Rows(torch.utils.data.Dataset):
        def __init__(self, first: int):
            self.first = first

        def __len__(self):
            return 48

        def __getitem__(self, index):
            return {"id": np.int32(self.first + index), "length": np.int32(4)}

    def corpus(tag: int):
        return from_torch(Rows(1000 * tag)).map(Tokens()).repeat().batch(tokens=64)

    read_each_its_own(corpus, read_as)


@pytest.mark.parametrize(("before", "fingerprinted"), [(0, False), (1, False), (0, True)],
                         ids=["first", "after-another", "fingerprinted"])
def test_phases_reading_one_unindexed_file_provisioned_as_they_read_continue_it(tmp_path, before,
                                                                                fingerprinted):
    """Two phases on the step clock reading one JSON-lines file that holds no offset index yet, each its own
    copy of the store, read indexed and provisioned as the run is prepared, the first of the run's phases
    or after one (`before`) reading another file, the second's copy fingerprinted before the run is compiled
    or not: the second continues the file where the first left it, each corpus keyed once its store is
    prepared (train 1504's F5 review: looked up again by its provisioned content, the first's store was no
    key; keyed before it, the second's copy stated another content than the first's); and a read stopped in
    the last phase, resumed by a run compiled again over the indexed files (a resume's, its stores prepared
    already), reads on as the read never stopped does (train 1519's P-F1: after another phase, the last's
    copy, its facts taken as the run keyed its corpora before the file was indexed, stated no index and its
    plan changed on resuming; its review: a copy fingerprinted first was another corpus, read from its
    start)."""
    from dew.data import Files

    (tmp_path / "rows.jsonl").write_text("".join(f'{{"id": {index}}}\n' for index in range(16)))
    (tmp_path / "other.jsonl").write_text("".join(f'{{"id": {100 + index}}}\n' for index in range(16)))

    def compiled():
        def corpus(name: str = "rows.jsonl"):
            return Pipeline(Files(str(tmp_path / name))).repeat().batch(2)

        first = (DataPhase(corpus("other.jsonl"), Steps(1)),) * before
        last = Files(str(tmp_path / "rows.jsonl"))
        if fingerprinted:
            last.fingerprint()
        return compile(phases(*first, DataPhase(corpus(), Steps(2 + before)),
                              DataPhase(Pipeline(last).repeat().batch(2))),
                       read="indexed", provision=True, loading=READ)

    loader = compiled()
    whole, stream = read(loader, 4 + before)
    assert isinstance(stream, Closeable)
    stream.close()
    assert [ids for ids, _ in whole] == [[100, 101]] * before + [[0, 1], [2, 3], [4, 5], [6, 7]]
    head, stopped = read(loader, 3 + before)
    assert isinstance(stopped, Checkpointable) and isinstance(stopped, Closeable)
    saved = stopped.get_state()
    stopped.close()
    warm = compiled()
    resumed = warm.train(DataPartition())
    assert isinstance(resumed, Checkpointable) and isinstance(resumed, Closeable)
    resumed.set_state(saved)
    rest, _ = read(warm, 1, resumed)
    resumed.close()
    assert head + rest == whole


def reused_unnamed_phases(appended: bool = False):
    """Three phases on the step clock, the first and the last reading one unnamed Grain corpus of 48 rows
    (ids 1000 on), alone and repeated, the middle another corpus (ids 2000 on), each batched by 64 tokens:
    the first to step 2, the middle to step 4; `appended`, the third to step 6 and a fourth reading another
    unnamed Grain corpus alike in every stated field (ids 3000 on)."""
    import grain.python as grain

    from dew.data import from_grain

    def unnamed(first: int):
        held = [{"id": np.int32(first + index), "length": np.int32(4)} for index in range(48)]
        return from_grain(grain.MapDataset.source(held)).map(Tokens()).repeat().batch(tokens=64)

    reused = unnamed(1000)
    head = (DataPhase(reused, Steps(2)), DataPhase(member(2, endless=True).batch(tokens=64), Steps(4)))
    if not appended:
        return phases(*head, DataPhase(reused))
    return phases(*head, DataPhase(reused, Steps(6)), DataPhase(unnamed(3000)))


SAVED = Path(__file__).parent / "fixtures" / "step_phases"
"""Positions main saved: reused_unnamed_at_3.json by main at 51ef7d0cae, and reused_unnamed_at_3_rows.json by
that revision's source with test_chain_compile.py as it now stands, its token rows alone (written on
2026-12-04, when the module's cut tests went: its bytes moved, which the first's resume reads)."""


@pytest.mark.parametrize("appended", [False, True], ids=["as-saved", "phase-appended"])
def test_a_position_main_saved_of_one_unnamed_corpus_two_phases_read_resumes_it(appended):
    """A read of three phases whose first and last read one unnamed Grain corpus, saved at step 3 (in the
    middle phase) by main at 51ef7d0cae's source, its cursor keyed by the corpus's content: resumed, as saved
    or with a phase appended reading another unnamed corpus alike in every stated field, it reads on as the
    read never stopped, the third phase continuing the corpus at its ninth record (1008), where keying it by
    its place in the process, or moving its key for the later corpus, read it again from its start (train
    1484's P-F2; its review)."""
    saved = (SAVED / "reused_unnamed_at_3_rows.json").read_bytes()
    loader = compile(reused_unnamed_phases(appended), read="streamed", loading=READ)
    whole, stream = read(loader, 8 if appended else 6)
    assert isinstance(stream, Closeable)
    stream.close()
    if appended:
        # The appended phase its own corpus, apart from the one the first and third share.
        assert {id_ // 1000 for ids, phase in whole if phase.index == 3 for id_ in ids} == {3}
    resumed = loader.train(DataPartition())
    assert isinstance(resumed, Checkpointable)
    resumed.set_state(saved)
    rest, _ = read(loader, len(whole) - 3, resumed)
    assert isinstance(resumed, Closeable)
    resumed.close()
    assert rest == whole[3:]
    assert next(ids for ids, phase in rest if phase.index == 2)[0] == 1008


def test_a_position_saved_over_a_step_whose_module_changed_is_refused():
    """The position main at 51ef7d0cae saved when test_chain_compile.py held its tests beside the corpus's
    token rows (reused_unnamed_at_3.json): a plan states an external step by its module's bytes, so a read
    whose rows' module has changed since, as their code may have, is refused (`PlanChanged`)."""
    resumed = compile(reused_unnamed_phases(appended=False), read="streamed", loading=READ).train(
        DataPartition())
    assert isinstance(resumed, Checkpointable) and isinstance(resumed, Closeable)
    with pytest.raises(PlanChanged):
        resumed.set_state((SAVED / "reused_unnamed_at_3.json").read_bytes())
    resumed.close()


def test_phases_that_share_a_corpus_otherwise_than_as_one_member_each_are_refused():
    """A phase that reads a corpus another reads other than alone or as a member of its own mix (a member
    of a mix inside it), whose position no key names, phases that read it through other steps before their
    mixes, where the one's draws are no draws of the other's, and phases that read it under other keys,
    which draw and shuffle it otherwise, are refused, as the run could not continue the corpus where it
    left it."""
    nested = mix([mix([SHARED.repeat(), member(2, endless=True)]), member(3, endless=True)])
    with pytest.raises(ValueError):
        compile(phases(DataPhase(SHARED.repeat().batch(tokens=128), Steps(3)),
                       DataPhase(nested.batch(tokens=64))),
                read="indexed", loading=READ)
    other = mix([SHARED.map(lambda row: row), member(3, endless=True)]).batch(tokens=64)
    with pytest.raises(ValueError):
        compile(phases(DataPhase(mix([SHARED, member(2, endless=True)]).batch(tokens=128), Steps(3)),
                       DataPhase(other)),
                read="indexed", loading=READ)
    # Moved to another place among the unnamed, it is drawn and shuffled under another key.
    moved = mix([member(3, endless=True), SHARED]).batch(tokens=64)
    with pytest.raises(ValueError):
        compile(phases(DataPhase(mix([SHARED, member(2, endless=True)]).batch(tokens=128), Steps(3)),
                       DataPhase(moved)),
                read="indexed", loading=READ)


@pytest.mark.parametrize(("repeats", "ends"), [(None, "never"), (1, "apart")])
def test_phases_say_where_they_end_before_any_is_read(repeats, ends):
    """A read of phases each on its own stream says where it ends before it reads a batch, as the run asks
    it as it opens: never where every phase's corpus repeats, apart where one may run out on a share."""
    def finite(tag):
        rows = [{"id": np.int32(1000 * tag + index), "length": np.int32(3 + index % 11)}
                for index in range(48)]
        return Memory(rows).map(Tokens()).filter(fits, reason="too_long").repeat(repeats).batch(tokens=128)

    stream = compile(phases(DataPhase(finite(1), Steps(3)), DataPhase(finite(2))), read="indexed",
                     loading=READ).train(
        DataPartition())
    assert stream.ends == ends
    stream.close()


class Counted(Objective):
    """Squared error of an affine map of each row's first tokens against twice its first two."""

    def __init__(self):
        self.model = Affine()

    def fresh_variables(self, key, held):
        return self.model.init(key, jnp.zeros((1, FEATURES)))

    def loss(self, variables, batch, step):
        rows = batch["tokens"][:, :FEATURES].astype(jnp.float32) / 1000.0
        return jnp.mean((self.model.apply(variables, rows) - 2 * rows[:, :2]) ** 2), Aux({})


def trainer(directory: Path) -> Trainer:
    return checkpointed_trainer(Counted(), 0.1, directory)


def test_a_run_over_phases_cut_per_share_stopped_in_either_phase_lands_where_the_uninterrupted_one_does(
        tmp_path):
    """A run over two phases of reads cut per share, stopped inside its first phase and again inside its
    second, each time resumed from its checkpoint, lands where the run nobody stopped lands."""
    data = compile(chain(3), read="indexed", loading=READ)
    whole = trainer(tmp_path / "whole").fit(data, steps=6, log_every=100, checkpoint_every=None)
    for stop in (2, 4, 6):
        resumed = trainer(tmp_path / "resumed").fit(data, steps=stop, log_every=100, checkpoint_every=1)
    assert int(resumed.step) == 6
    assert_same(parameters(whole), parameters(resumed), "the resumed phases did not land on the whole run")


def test_a_run_over_phases_of_other_batches_lays_each_update_out_in_its_own_phase(tmp_path):
    """Phases of other token budgets, sixteen rows then eight, under updates of two steps: the run lays each
    update's window out in its phase's batch, the second phase beginning where an update does, and stopped
    in it and resumed lands where the run nobody stopped lands. A later phase whose batch the mesh cannot
    divide is refused before any step trains."""
    data = compile(phases(DataPhase(_budget(1, 256), Steps(2)), DataPhase(_budget(2, 128))), read="indexed",
                   loading=READ)

    def accumulating(directory):
        return Trainer(Counted(), optax.sgd(0.1), key=jax.random.key(0), accumulation=2,
                       advanced=TrainerAdvanced(layout=Layout(min_shard=1, tolerance=1.0)),
                       checkpoints=Checkpoints(str(directory), keep=8))

    whole = accumulating(tmp_path / "whole").fit(data, steps=6, log_every=100, checkpoint_every=None)
    accumulating(tmp_path / "resumed").fit(data, steps=4, log_every=100, checkpoint_every=2)
    resumed = accumulating(tmp_path / "resumed").fit(data, steps=6, log_every=100, checkpoint_every=2)
    assert int(resumed.step) == 6
    assert_same(parameters(whole), parameters(resumed), "the resumed phases did not land on the whole run")
    indivisible = compile(phases(DataPhase(_budget(1, 128), Steps(2)), DataPhase(_budget(2, 64))),
                          read="indexed", loading=READ)
    with pytest.raises(LayoutRefused):
        trainer(tmp_path / "indivisible").fit(indivisible, steps=4, log_every=100, checkpoint_every=1)
    assert not (tmp_path / "indivisible").exists() or not any((tmp_path / "indivisible").iterdir())


@pytest.mark.parametrize("read_as", ["per-share", "global"])
def test_a_phase_beginning_inside_an_update_is_refused_whatever_it_shares_with_the_one_before(read_as):
    """Two phases of one batch and no device step, the second beginning one step in, inside an update of
    two steps: refused at the read's first batch, before any is trained, as a phase of another batch is,
    whether each share cuts its order (a budget of tokens after steps that drop rows) or one global order
    holds it; begun where an update does, it reads. Carried across the boundary, the update lost the first
    phase's batch, or replayed it through the next phase's program."""
    for end, refused in ((2, False), (1, True)):
        stream = unaligned(read_as, end).train(DataPartition(window=2))
        assert isinstance(stream, Closeable)
        with contextlib.closing(stream), pytest.raises(ValueError) if refused else contextlib.nullcontext():
            next(stream)


def unaligned(read_as: str, end: int | None = None) -> Loader:
    """Two phases of one batch and no device step, the first `end` steps, read per share (a budget of tokens
    after steps that drop rows) or in one global order; the second phase's read alone where `end` is None."""
    if read_as == "per-share":
        firsts, read = (source(1), source(2)), "indexed"
    else:
        firsts = tuple(Pipeline(Memory(Indexed(tag, 64))).shuffle(tag).repeat().batch(8) for tag in (1, 2))
        read = "memory"
    if end is None:
        return compile(firsts[1], read=read, loading=READ)
    return compile(phases(DataPhase(firsts[0], Steps(end)), DataPhase(firsts[1])), read=read, loading=READ)


@pytest.mark.parametrize("read_as", ["per-share", "global"])
def test_a_phase_inside_an_update_an_earlier_dew_saved_resumes_staged_as_it_trained(read_as):
    """The phases of `unaligned`, the second beginning inside an update, whose position at their boundary
    the main before every phase staged its run saved (tests/fixtures/positions/main-e22056aa1ae): restored,
    they read the second phase's first batch, as that Dew read on, where a fresh read is refused, and stage
    the run as it did, a global order's phases of one batch and device steps one stage and a share's each
    its own; saved again they name its rule still, so a second resume reads the next batch staged alike
    (row 15638: the run that rule began was refused at its resume)."""
    saved = SAVED_BY_MAIN.with_name("main-e22056aa1ae") / f"unaligned_{read_as.replace('-', '_')}.position"
    alone = unaligned(read_as).train(DataPartition())
    expected = [_ids(batch) for batch in itertools.islice(alone, 2)]
    first, second = (unaligned(read_as, 1).train(DataPartition(window=2)) for _ in range(2))
    assert isinstance(first, PhasedStream | StepPhases) and isinstance(second, PhasedStream | StepPhases)
    first.set_state(saved.read_bytes())
    read = [_ids(next(first))]
    second.set_state(first.get_state())
    read.append(_ids(next(second)))
    staged = [[stage.records for stage in stream.stages] for stream in (first, second)]
    for stream in (alone, first, second):
        assert isinstance(stream, Closeable)
        stream.close()
    assert read == expected
    assert staged == [[0] if read_as == "global" else [0, 8]] * 2


def test_a_single_orders_position_an_earlier_dew_saved_resumes_into_phases_by_this_dews_rule():
    """A position of one global order an earlier Dew saved, which records no staging rule (an earlier Dew's
    phases' would), resumed into the global phases of `unaligned`, the second beginning inside an update:
    refused at its first batch, as a fresh read is, its phases staged each its own; the earlier Dew staged
    no phases of it to go on from (review of row 15638)."""
    first = Pipeline(Memory(Indexed(1, 64))).shuffle(1).repeat().batch(8)
    single = compile(first, read="memory", loading=READ).train(DataPartition())
    assert isinstance(single, Checkpointable) and isinstance(single, Closeable)
    next(single)
    saved = json.loads(single.get_state())
    single.close()
    saved[_position.ENVELOPE].pop("stages", None)
    stream = unaligned("global", 1).train(DataPartition(window=2))
    assert isinstance(stream, PhasedStream)
    stream.set_state(json.dumps(saved).encode())
    with contextlib.closing(stream), pytest.raises(ValueError):
        next(stream)
    assert [stage.records for stage in stream.stages] == [0, 8]


def test_a_run_an_earlier_dew_saved_inside_an_update_at_a_phase_start_resumes_the_update_whole(tmp_path):
    """A run over the global phases of `unaligned`, updates of two steps, saved after its first step at the
    boundary of its phases (the position main e22056aa1ae saved there, beside the step's state, its update
    open on its first batch): resumed, its update takes the second phase's first batch as that Dew's did,
    one stage for both phases of one batch and device steps, so the run lands where one handed the same four
    batches in one stream lands (row 15638: the stage this Dew begins at every phase dropped the open
    update's first batch, where its read was not refused)."""
    import grain.python as grain

    def batches(loader: Loader, count: int) -> list[dict]:
        stream = loader.train(DataPartition())
        held = [{"id": np.asarray(batch["id"])} for batch in itertools.islice(stream, count)]
        assert isinstance(stream, Closeable)
        stream.close()
        return held

    first = Pipeline(Memory(Indexed(1, 64))).shuffle(1).repeat().batch(8)
    handed = [*batches(compile(first, read="memory", loading=READ), 1), *batches(unaligned("global"), 3)]

    def accumulating(checkpoints: Checkpoints | None = None) -> Trainer:
        return Trainer(Regression(), optax.sgd(0.5), key=jax.random.key(0), accumulation=2,
                       advanced=TrainerAdvanced(layout=Layout(min_shard=1, tolerance=1.0)),
                       checkpoints=checkpoints)

    whole = accumulating().fit(grain.MapDataset.source(handed), steps=4, log_every=100)
    opened = accumulating().fit(grain.MapDataset.source(handed[:1]), steps=1, log_every=100)
    saved = (SAVED_BY_MAIN.with_name("main-e22056aa1ae") / "unaligned_global.position").read_bytes()
    with Checkpoints(str(tmp_path / "run")) as checkpoints:
        checkpoints.save(1, opened, saved, share=DataPartition())
    resumed = accumulating(Checkpoints(str(tmp_path / "run"))).fit(unaligned("global", 1), steps=4,
                                                                    log_every=100)
    assert int(resumed.step) == 4
    assert_same(parameters(resumed), parameters(whole), "the resumed update across the phases' boundary")


def _budget(tag: int, tokens: int):
    """`source(tag)`'s rows batched by a budget of `tokens` tokens."""
    rows = [{"id": np.int32(1000 * tag + index), "length": np.int32(3 + index % 11)} for index in range(48)]
    return Memory(rows).map(Tokens()).filter(fits, reason="too_long").repeat().batch(tokens=tokens)


def test_phases_name_what_each_shares_reader_reads_as_a_pool_agrees_it():
    """A read of phases each on its own stream names each phase as that phase's reader names itself, its
    plan as this share reads it, its loading workers among it: shares whose streamed phases are read in other
    workers, and so in other orders, name other reads, as a share of a read of one phase does, where the
    loader's own plan, which states no workers, named them alike."""
    def named(workers: int) -> tuple[str, str]:
        loading = dataclasses.replace(READ, workers=workers)
        phased = compile(chain(3), read="streamed", loading=loading).train(DataPartition())
        alone = compile(source(1), read="streamed", loading=loading).train(DataPartition())
        try:
            return phased.identity(), alone.identity()
        finally:
            phased.close()
            alone.close()

    (phased_none, alone_none), (phased_two, alone_two) = named(0), named(2)
    assert alone_none != alone_two, "a share's read names its workers"
    assert phased_none != phased_two
    assert alone_none in phased_none and alone_two in phased_two


def _unthird(row) -> bool:
    """Keeps a record whose id three does not divide: a filter, which makes the order a share's own."""
    return bool(int(row["id"]) % 3)


def _elastic(tag: int):
    """A shuffled, filtered corpus read elastically (`Pipeline.elastic`): one order every share reads,
    each keeping its share of each batch, so its position is every share's."""
    from dew.data.pipeline import Pipeline

    rows = tuple({"id": np.int64(1000 * tag + index)} for index in range(96))
    return (Pipeline(Memory(rows)).shuffle(5).repeat().filter(_unthird)
            .batch(8).elastic())


def _ids(batch) -> list[int]:
    keep = batch.get(VALID_ROWS, np.ones(len(batch["id"]), bool))
    return np.asarray(batch["id"])[keep].tolist()


@pytest.mark.parametrize(("saved", "resumed"), [(2, 1), (2, 4)])
def test_phases_of_elastic_reads_resume_on_another_share_count(saved, resumed):
    """Phases on the step clock over elastic reads, each its own stream: after three steps, the second
    phase's first read, every share holds one position, which a checkpoint lets another share count read
    (`dew._position.translates`, as the phase's own elastic position is), and the shares of another count
    restored from it read the next steps' rows one reader reads, between them."""
    from dew import _position

    def loader():
        return compile(phases(DataPhase(_elastic(1), Steps(2)), DataPhase(_elastic(2))), loading=READ, seed=3)

    shares = [loader().train(DataPartition(index, saved)) for index in range(saved)]
    for share in shares:
        list(itertools.islice(share, 3))
    (state,) = {share.get_state() for share in shares}
    assert _position.translates(state)
    whole = [_ids(batch) for batch in itertools.islice(loader().train(DataPartition()), 5)][3:]
    again = [loader().train(DataPartition(index, resumed)) for index in range(resumed)]
    for share in again:
        share.set_state(state)
    for step in range(2):
        held = itertools.chain.from_iterable(_ids(next(share)) for share in again)
        assert sorted(held) == sorted(whole[step])


SAVED_BY_MAIN = Path(__file__).with_name("fixtures") / "positions" / "main-0c8cf2384"
"""Positions main saved at 0c8cf2384, under plan 14, of the chains `saved_positions_support` builds
(`tools/positions_saved_by_main.py`): phases on their own streams inside the first, and a bounded mixture's
read while its layout or its held shuffle holds counts."""


@pytest.mark.parametrize("saved", ["step_phases", "step_phases_later", "bounded_mixture_strided",
                                   "bounded_mixture_held"])
def test_a_position_main_saved_under_plan_14_resumes_as_it_was_read(saved):
    """A position main saved under plan 14, which described its order's stages in place, of phases on their
    own streams, in the first or past it (its finished phase named by its plan's identity, which held 14's
    version, `saved_identity`), or of a bounded mixture read while its layout or its held shuffle holds
    counts, resumes, and reads what a read of the same chain stopped where it stopped reads after it."""
    from resumed_support import resumed_as_read
    from saved_positions_support import SAVED

    loader, steps = SAVED[saved]
    # The rest of each read, the stopped one's and the restored one's, batch by batch, eight steps on.
    stopped, restored = resumed_as_read(loader, steps, (SAVED_BY_MAIN / f"{saved}.position").read_bytes(),
                                        _ids, 8)
    assert restored == stopped and stopped


def test_a_position_main_saved_under_plan_15_resumed_and_saved_again_resumes_again():
    """A position main saved under plan 15 past the first of two phases, that phase's rows through a step
    whose field no repr shows (`hidden_step.Hidden`), which plan 15 did not describe and this Dew does:
    resumed, read a step on and saved again, the position names the finished phase as this Dew describes it,
    the rule its phase's reader writes its plan by, so a second resume from it reads what the read never
    stopped reads (it named the phase as plan 15 did, which the second resume refused)."""
    from saved_positions_support import SAVED

    loader, steps = SAVED["hidden_phases"]
    unstopped = loader().train(DataPartition())
    whole = [_ids(batch) for batch in itertools.islice(unstopped, steps + 4)]
    first, second = loader().train(DataPartition()), loader().train(DataPartition())
    assert isinstance(first, Checkpointable) and isinstance(second, Checkpointable)
    first.set_state((SAVED_BY_MAIN.with_name("main-ecb9577e7") / "hidden_phases.position").read_bytes())
    assert _ids(next(first)) == whole[steps]
    second.set_state(first.get_state())
    rest = [_ids(batch) for batch in itertools.islice(second, 3)]
    for stream in (unstopped, first, second):
        assert isinstance(stream, Closeable)
        stream.close()
    assert rest == whole[steps + 1:]


def test_a_profile_window_in_a_phase_that_reads_an_earlier_phases_batches_names_that_program(tmp_path):
    """A run over phases of batches of sixteen rows, then eight, then sixteen again, profiled in its third
    phase, names the step its window ran: the one compiled for the first phase's batches, which the third
    reuses with no compile of its own (`ProfileTraced.signature`, `StepCompiled.signature`). The latest
    compile before the window, the second phase's, was the one a profile reported (row 6822)."""
    pytest.importorskip("xprof.convert.raw_to_tool_data", reason="optional profile extra")
    from recording import RecordingTracker

    from dew.telemetry.records import ProfileTraced, StepCompiled
    from dew.training import ProfileWindow

    data = compile(phases(DataPhase(_budget(1, 256), Steps(2)), DataPhase(_budget(2, 128), Steps(4)),
                          DataPhase(_budget(3, 256))),
                   read="indexed", loading=READ)
    tracker = RecordingTracker()
    Trainer(Counted(), optax.sgd(0.1), key=jax.random.key(0),
            advanced=TrainerAdvanced(layout=Layout(min_shard=1, tolerance=1.0),
                                     profile=ProfileWindow(str(tmp_path / "window"), steps=1, warmup=4)),
            tracker=tracker).fit(
                data, steps=6, log_every=100)
    compiled = [value for _, value in tracker.artifacts if isinstance(value, StepCompiled)]
    (window,) = [value for _, value in tracker.artifacts if isinstance(value, ProfileTraced)]
    assert len(compiled) == 2 and compiled[0].signature != compiled[1].signature
    assert window.signature == compiled[0].signature


def _endless_ids(chain, count: int) -> list[list[int]]:
    """The ids of the first `count` batches a run reads of `chain`, read on past its end (`fitted`)."""
    from dew.data.compile import fitted
    from dew.data.pipeline import ObjectiveData

    loader, _ = fitted(chain, None, objective=ObjectiveData())
    stream = loader.train(DataPartition())
    assert isinstance(stream, Closeable)
    try:
        return batch_ids(itertools.islice(stream, count))
    finally:
        stream.close()


def test_a_phase_batched_inside_itself_reads_on_as_a_single_stream_does():
    """A phase that batches its own records, read on past its end by a run, reads as the same chain read
    alone does, its repeat before its batch: a pass that holds a batch and a half continues its last into
    the next pass, where a repeat after the batch dropped it and read the pass again from its start."""
    first, second = Memory(Indexed(1, 12)), Memory(Indexed(2, 12))
    phased = phases(DataPhase(Pipeline(first).batch(8), Steps(2)), DataPhase(Pipeline(second).batch(8)))
    expected = (_endless_ids(Pipeline(first).batch(8), 2) + _endless_ids(Pipeline(second).batch(8), 2))
    assert _endless_ids(phased, 4) == expected
    assert expected[1] == [1008, 1009, 1010, 1011, 1000, 1001, 1002, 1003]


def test_a_phase_whose_pass_holds_less_than_a_batch_reads_whole_batches():
    """A phase that batches its own records, each pass fewer than a batch, reads whole batches of its records
    on past its end, its repeat before its batch: a repeat after it made every pass one short batch, its
    last rows padded (and a batch that drops its short last one never yielded one, the run hanging)."""
    from dew.data.compile import fitted
    from dew.data.pipeline import ObjectiveData

    phased = phases(DataPhase(Pipeline(Memory(Indexed(1, 6))).batch(8, drop_remainder=False), Steps(1)),
                    DataPhase(Pipeline(Memory(Indexed(2, 6))).batch(8, drop_remainder=False)))
    loader, _ = fitted(phased, None, objective=ObjectiveData())
    stream = loader.train(DataPartition())
    assert isinstance(stream, Closeable)
    try:
        read = list(itertools.islice(stream, 2))
    finally:
        stream.close()
    assert [int(np.sum(batch.get(VALID_ROWS, np.ones(8, bool)))) for batch in read] == [8, 8]
    assert batch_ids(read) == [[1000, 1001, 1002, 1003, 1004, 1005, 1000, 1001],
                               [2000, 2001, 2002, 2003, 2004, 2005, 2000, 2001]]


def test_phases_batched_outside_themselves_read_as_they_did():
    """Phases that batch outside themselves, one stating a repeat of its own and the chain taking from both,
    read as a run always read them: the first phase's two passes read on to its end, and the second
    continues the corpus past what the first read of it."""
    corpus = Pipeline(Memory(Indexed(1, 64)))
    shared = _endless_ids(phases(DataPhase(corpus, Steps(6)), DataPhase(corpus)).take(16).batch(4), 8)
    assert shared[6] == [1024, 1025, 1026, 1027]
    finite = Pipeline(Memory(Indexed(1, 8)))
    second = Pipeline(Memory(Indexed(2, 8)))
    repeated = _endless_ids(phases(DataPhase(finite.repeat(2), Steps(10)), DataPhase(second)).batch(8), 11)
    assert len(repeated) == 11 and repeated[2][0] // 1000 == 1 and repeated[10][0] // 1000 == 2
    # A chain that states its own repeat reads as it states it, its phases batched inside themselves too.
    once = phases(DataPhase(Pipeline(Memory(Indexed(1, 16))).batch(8), Steps(1)),
                  DataPhase(Pipeline(Memory(Indexed(2, 16))).batch(8)))
    assert _endless_ids(once.repeat(1), 4) == [list(range(1000, 1008)), list(range(2000, 2008)),
                                               list(range(2008, 2016))]


@pytest.mark.parametrize("read", ["memory", "indexed"])
def test_a_store_mixed_under_two_names_is_two_corpora_each_continued_past_its_own_draws(read):
    """One store mixed under two names, each read on from its start, its first phase a batch of two: each
    name drew its first record, so the next phase, reading it alone under one of them, continues that one
    at its second, the other's draw none of its own (train 1504's F5 review: keyed by the store alone, the
    two names' draws were summed and its second record lost)."""
    rows = Memory(Indexed(1, 16))
    first = mix([Pipeline(rows, name="left").repeat(), Pipeline(rows, name="right").repeat()]).batch(2)
    again = Pipeline(rows, name="left").repeat().batch(2)
    loader = compile(phases(DataPhase(first, Steps(1)), DataPhase(again)), read=read, loading=READ)
    steps = taken(loader.train(DataPartition()), 2)
    assert sorted(steps[0]) == [1000, 1000]
    assert steps[1] == [1001, 1002]


@pytest.mark.parametrize("read", ["memory", "indexed"])
def test_a_corpus_its_phases_batch_unrepeated_continues_in_the_next_from_its_records(read):
    """One corpus its two phases each batch with no repeat of their own: the next phase continues it from
    the first record the first left, its continuation repeated and sliced before its batch, in records
    (train 1504's F5 review: written after the batch, it was refused at the start, a slice after a
    batch)."""
    rows = Memory(Indexed(1, 8))
    loader = compile(phases(DataPhase(Pipeline(rows, name="a").batch(2), Steps(1)),
                            DataPhase(Pipeline(rows, name="a").batch(2))), read=read, loading=READ)
    assert taken(loader.train(DataPartition()), 3) == [[1000, 1001], [1002, 1003], [1004, 1005]]


@pytest.mark.parametrize("read", ["memory", "indexed"])
def test_a_corpus_a_phase_reads_a_prefix_of_continues_in_the_next_where_the_prefix_left_it(read):
    """One corpus its first phase reads the first four records of (`take`), a step of two, and its next
    phase reads whole: the next continues it at its third record, a prefix's places its whole's (train 1504's
    F5 review: keyed by the steps before its placement, the prefix was another corpus, read again from its
    start)."""
    rows = Memory(Indexed(1, 8))
    loader = compile(phases(DataPhase(Pipeline(rows, name="a").take(4).batch(2), Steps(1)),
                            DataPhase(Pipeline(rows, name="a").batch(2))), read=read, loading=READ)
    assert taken(loader.train(DataPartition()), 3) == [[1000, 1001], [1002, 1003], [1004, 1005]]


@pytest.mark.parametrize("read", ["memory", "indexed"])
def test_a_corpus_read_through_two_passes_of_a_prefix_continues_in_the_next_phase_at_each_pass_of_it(read):
    """One corpus of eight records its first phase reads two passes of the first two of (`take(2).repeat()`),
    a step of two each, and its next phase reads whole, repeated: each pass of the prefix is its records in
    that pass of the whole, so the next phase reads the first pass on from its third record and the second
    pass past its first two, every record of each pass trained once (row 15073: the prefix's four rows were
    four places of the whole, and the next phase read on from its fifth record, its third and fourth never
    trained)."""
    rows = Memory(Indexed(1, 8))
    loader = compile(phases(DataPhase(Pipeline(rows, name="a").take(2).repeat().batch(2), Steps(2)),
                            DataPhase(Pipeline(rows, name="a").repeat().batch(2))), read=read, loading=READ)
    assert taken(loader.train(DataPartition()), 9) == [
        [1000, 1001], [1000, 1001], [1002, 1003], [1004, 1005], [1006, 1007], [1002, 1003], [1004, 1005],
        [1006, 1007], [1000, 1001]]


@pytest.mark.parametrize("read", ["memory", "indexed"])
def test_a_corpus_read_through_prefixes_spelled_otherwise_continues_at_the_pass_each_left(read):
    """One corpus of eight records read two passes of its first two (`take(2)`), then one pass of them
    spelled `take(4).take(2)`, which reads the same two a pass, then whole: the second phase reads the third
    pass of the two, the fewest any of its bounds keeps, and the whole read then trains the rest of each of
    the three passes and the fourth from its start (review of row 15073: by its first bound's four, the
    second phase read the second pass again, and the whole read the first pass's third and fourth as
    trained)."""
    rows = Memory(Indexed(1, 8))
    loader = compile(phases(DataPhase(Pipeline(rows, name="a").take(2).repeat().batch(2), Steps(2)),
                            DataPhase(Pipeline(rows, name="a").take(4).take(2).repeat().batch(2), Steps(3)),
                            DataPhase(Pipeline(rows, name="a").repeat().batch(2))), read=read, loading=READ)
    rest = [[1002, 1003], [1004, 1005], [1006, 1007]]
    assert taken(loader.train(DataPartition()), 13) == [[1000, 1001]] * 3 + rest * 3 + [[1000, 1001]]


def test_a_prefix_read_pass_after_pass_is_continued_from_one_run_of_its_passes():
    """One corpus of a thousand records its first phase reads through its first hundred pass after pass
    (`take(100).repeat()`), then whole: what the compile holds of the first phase's places, to continue the
    second from, takes no more memory over ten million records than over ten thousand, one run of passes
    for them all (row 15589: a place apiece, ten million of them, built and sorted where the compile staged
    the second phase)."""
    rows = Memory(Indexed(1, 1000))

    def held(steps: int) -> int:
        tracemalloc.start()
        try:
            compile(phases(DataPhase(Pipeline(rows, name="a").take(100).repeat().batch(10), Steps(steps)),
                           DataPhase(Pipeline(rows, name="a").repeat().batch(10))),
                    read="indexed", loading=READ)
            return tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()

    assert held(1_000_000) < held(1_000) + 2**20


@pytest.mark.parametrize(("bounds", "steps", "expected"), [
    # The first three of the first four a pass, four rows (a pass and a row of the second), then whole.
    ((4, -1), 2, [[1000, 1001], [1002, 1000], [1003, 1004], [1005, 1006], [1007, 1001], [1002, 1003]]),
    # All but one of a take of more than it holds: seven a pass, eight rows, then whole from the eighth.
    ((12, -1), 4, [[1000, 1001], [1002, 1003], [1004, 1005], [1006, 1000], [1007, 1001], [1002, 1003]]),
], ids=["of a take", "of a take past its records"])
def test_a_corpus_read_through_a_take_of_all_but_one_continues_past_each_record_it_read(bounds, steps,
                                                                                        expected):
    """One corpus of eight records read through a take of all but one of what reaches it, after a take of
    four or of twelve, past its first pass, then whole: the whole read goes on at the first record of its
    first pass the bound left and passes over those of its second pass the bound read, each record of each
    pass trained once (review of row 15073: a bound that keeps all but some of what reaches it keeps those
    that reach it less them, of the whole's records where a bound before keeps more, not a count of its
    own)."""
    rows = Memory(Indexed(1, 8))
    bounded = Pipeline(rows, name="a")
    for bound in bounds:
        bounded = bounded.take(bound)
    whole = Pipeline(rows, name="a").repeat().batch(2)
    loader = compile(phases(DataPhase(bounded.repeat().batch(2), Steps(steps)), DataPhase(whole)),
                     read="indexed", loading=READ)
    assert taken(loader.train(DataPartition()), len(expected)) == expected


def _texts(stream, steps: int) -> list[list[int]]:
    """The one-token records of each of `steps` batches of `stream`, by their token."""
    return [np.asarray(batch["text"])[:, 0].tolist() for batch in itertools.islice(stream, steps)]


def resumes_at_its_boundary(loader, first: list[list[int]], then: list[list[int]]) -> None:
    """A read of `loader` whose first step reads `first`, saved there and resumed: it reads `then` next."""
    stopped = loader.train(DataPartition())
    assert isinstance(stopped, Checkpointable) and isinstance(stopped, Closeable)
    assert _texts(stopped, 1) == first
    saved = stopped.get_state()
    stopped.close()
    resumed = loader.train(DataPartition())
    assert isinstance(resumed, Checkpointable) and isinstance(resumed, Closeable)
    resumed.set_state(saved)
    assert _texts(resumed, 1) == then
    resumed.close()


@pytest.mark.parametrize("read", ["memory", "indexed"])
@pytest.mark.parametrize("split", ["tokens", "records"])
def test_a_named_corpus_held_out_in_halves_continues_each_half_in_its_own_places(read, split):
    """Eight named one-token records (each record its token, 0 to 7) held out in halves, by their tokens
    or by their records, the held half the first, and a phase of one step reading a half `.repeat().batch(2)`:
    the trained half, then the held, reads 4 5 then 0 1, none of the held half's places the trained half's
    (row 14641: one name and one store, the held half was continued past the trained half's two places and
    read 2 3); the trained half read in both phases continues its own places, 4 5 then 6 7. Each read saved
    at the boundary resumes there."""
    named = Pipeline(Memory([{"text": np.array([place], np.int32)} for place in range(8)]), name="a")
    trained, held = named.holdout(tokens=0.5) if split == "tokens" else named.holdout(records=4)

    def loader(first, second):
        return compile(phases(DataPhase(first.repeat().batch(2), Steps(1)),
                              DataPhase(second.repeat().batch(2))), read=read, loading=READ)

    for second, read_on in ((held, [0, 1]), (trained, [6, 7])):
        both = loader(trained, second)
        assert _texts(both.train(DataPartition()), 2) == [[4, 5], read_on]
        resumes_at_its_boundary(both, [[4, 5]], [read_on])


@pytest.mark.parametrize("read", ["memory", "indexed"])
def test_a_token_holdout_of_a_prefix_is_a_view_apart_from_the_wholes_holdout(read):
    """Eight named one-token records (each record its token, 0 to 7): a phase of one step reading the trained
    half of the first four's tokens (`take(4).holdout(tokens=0.5)`, records 2 and 3) `.repeat().batch(1)`,
    and the next the trained half of the whole's (records 4 to 7): the first reads 2 and the next 4, its own
    start, the prefix's cut another order's tokens than the whole's (train 1573's F1: keyed by the holdout
    alone, the two halves were one view and the next went on at 5); a read saved at the boundary resumes
    there."""
    named = Pipeline(Memory([{"text": np.array([place], np.int32)} for place in range(8)]), name="a")
    loader = compile(phases(DataPhase(named.take(4).holdout(tokens=0.5)[0].repeat().batch(1), Steps(1)),
                            DataPhase(named.holdout(tokens=0.5)[0].repeat().batch(1))),
                     read=read, loading=READ)
    assert _texts(loader.train(DataPartition()), 2) == [[2], [4]]
    resumes_at_its_boundary(loader, [[2]], [[4]])


def lengthened(times: int):
    """A step on each record that writes the records 0 and 1 `times` tokens long, each its token repeated,
    and every other record as it is: a function this factory makes, over what it closes over."""
    def wide(row):
        text = np.asarray(row["text"])
        return {**row, "text": np.repeat(text, times if int(text[0]) < 2 else 1)}
    return wide


@pytest.mark.parametrize("read", ["memory", "indexed"])
@pytest.mark.parametrize(("second", "read_on"), [(1, 4), (3, 3)], ids=["other lengths", "rebuilt alike"])
def test_a_holdout_after_a_step_of_one_factory_is_one_view_where_its_steps_are_one(read, second, read_on):
    """Eight named one-token records (each record its token, 0 to 7), a phase of one step reading the
    trained half of their tokens once the records 0 and 1 are 3 tokens long (`lengthened(3)`, the half from
    record 2) `.repeat().batch(1)`, and the next the trained half once they are `second` long, its step built
    anew from the factory: at 1 the half from record 4, another view, read from its own start, 4 (train
    1575's F1: the two steps told apart by a description that leaves out what they close over, the next went
    on at 5); at 3 the same view, its step's identity stating its code and what it closes over alike, read on
    past the first's record, 3. A read saved at the boundary resumes there."""
    named = Pipeline(Memory([{"text": np.array([place], np.int32)} for place in range(8)]), name="a")

    def half(times: int):
        return named.map(lengthened(times)).holdout(tokens=0.5)[0].repeat().batch(1)

    loader = compile(phases(DataPhase(half(3), Steps(1)), DataPhase(half(second))), read=read, loading=READ)
    assert _texts(loader.train(DataPartition()), 2) == [[2], [read_on]]
    resumes_at_its_boundary(loader, [[2]], [[read_on]])


@pytest.mark.parametrize("read", ["memory", "indexed"])
def test_a_named_corpus_read_whole_after_its_held_tokens_reads_from_its_start(read):
    """Four named documents of two tokens (0 1, 2 3, 4 5, 6 7) whose first three tokens are held out
    (`holdout(tokens=0.375)`: the second document cut in two), a phase of two steps reading the held part
    `.repeat().batch(1)` (0 1, then 2) and the next reading the whole: the whole reads from its start, 0 1
    and then the cut document whole, 2 3. Places count records, and the held part's records are spans of
    the store's documents, none of the whole's places, so the whole reads again the tokens the held part
    trained, as it reads its own records, where two disjoint views (the halves) each go on from their own
    start (row 14641's review: read as the whole's prefix, the whole went on at its third document, 4 5,
    and the cut document's token 3 was never trained)."""
    named = Pipeline(Memory([{"text": np.array([2 * place, 2 * place + 1], np.int32)} for place in range(4)]),
                     name="a")
    _, held = named.holdout(tokens=0.375)
    loader = compile(phases(DataPhase(held.repeat().batch(1), Steps(2)), DataPhase(named.repeat().batch(1))),
                     read=read, loading=READ)
    stream = loader.train(DataPartition())
    rows = [np.asarray(batch["text"])[0].tolist() for batch in itertools.islice(stream, 4)]
    assert rows == [[0, 1], [2], [0, 1], [2, 3]]


@pytest.mark.parametrize("read", ["memory", "indexed"])
def test_a_store_two_phases_batch_and_then_repeat_under_two_names_reads_each_from_its_start(read):
    """One store two phases read under two names, each batching it and then repeating its batches: two
    corpora, the next phase reading its own from its start (train 1504's F5 review: keyed by the store
    alone, the next was continued by a slice of records past its batches' repeat, refused)."""
    rows = Memory(Indexed(1, 8))
    loader = compile(phases(DataPhase(Pipeline(rows, name="a").batch(2).repeat(), Steps(1)),
                            DataPhase(Pipeline(rows, name="b").batch(2).repeat())), read=read, loading=READ)
    assert taken(loader.train(DataPartition()), 3) == [[1000, 1001], [1000, 1001], [1002, 1003]]


@pytest.mark.parametrize("read", ["memory", "indexed"])
def test_a_phase_continuing_a_corpus_under_a_repeat_its_phases_share_reads_it_on(read):
    """Two phases under steps they share, `.shuffle(0).repeat()` above them as recipes/lm/rigel.py writes its
    phases: the first mixes two corpora (ids 1000 and 2000 on), the second reads the first alone, continued
    past what the first trained, its read endless before the shared repeat, which repeats it as it is: the
    second reads that corpus's records alone (train 1504's F5 review: the continuation's repeat under the
    shared one was refused by Grain, an endless read repeated)."""
    first, second = Memory(Indexed(1, 16)), Memory(Indexed(2, 16))
    read_as = phases(DataPhase(mix([Pipeline(first, name="a"), Pipeline(second, name="b")]), Steps(1)),
                     DataPhase(Pipeline(first, name="a"))).shuffle(0).repeat().batch(2)
    loader = compile(read_as, read=read, loading=READ)
    steps = taken(loader.train(DataPartition()), 3)
    assert all(1000 <= record < 1016 for step in steps[1:] for record in step), steps


def tagged(row: dict) -> dict:
    """`row` as the second phase reads it, its id ten thousand on."""
    return {**row, "id": row["id"] + 10_000}


def ramped_phases(case: str, until: int) -> Loader:
    """Two phases under a batch ramp from two records a step to four over the first eight: one corpus read
    in batches of four, the second phase's records tagged (`tagged`), the first until `until` steps; or, for
    `case` "mix", four corpora mixed in turn until `until` steps, then the third alone."""
    if case == "mix":
        members = [Pipeline(Memory(Indexed(tag, 64)), name=name) for tag, name in enumerate("abcd", start=1)]
        first, second = mix(members).batch(4), members[2].batch(4)
    else:
        corpus = Pipeline(Memory(Indexed(1, 64)), name="a")
        first, second = corpus.batch(4), corpus.map(tagged).batch(4)
    loader = compile(phases(DataPhase(first, until=Steps(until)), DataPhase(second)), read="memory",
                     loading=READ)
    return ramped(loader, Ramp(start=2, increment=2, samples=8))


def read_steps(build, state: bytes | None, steps: int, processes: int = 1) -> tuple[list, list[bytes]]:
    """`steps` global steps a pool of `processes` reads from `state` (None, the start), each its records' ids
    in the global order and its phase, and the position after it, which every share saves alike."""
    shares = [build(DataPartition(index, processes)) for index in range(processes)]
    for share in shares:
        assert isinstance(share, RampedStream)
        if state is not None:
            share.set_state(state)
    read, saved = [], []
    for _ in range(steps):
        batches = [next(share) for share in shares]
        ids = (batch["id"] for batch in batches)
        rows = [int(value) for held in zip(*ids, strict=True) for value in held]
        assert len({batch[PHASE].index for batch in batches}) == 1
        read.append((rows, batches[0][PHASE].index))
        states = {share.get_state() for share in shares}
        assert len(states) == 1
        saved.append(states.pop())
    return read, saved


@pytest.mark.parametrize(("case", "until", "expected", "shortened"), [
    # Ending inside the ramp's first stage, two records into a batch of four its order read: the phase's
    # last step cut out of that batch, the rest of it none of the run's; the second phase reads the corpus
    # on from record six, two a step until the ramp's eighth record, then four. A step shorter, the first
    # phase ends at record four, and a restart after the third step reads the second from there, two a step.
    ("corpus", 3, [([1000, 1001], 0), ([1002, 1003], 0), ([1004, 1005], 0), ([11006, 11007], 1),
                   ([11008, 11009, 11010, 11011], 1), ([11012, 11013, 11014, 11015], 1)],
     ([11004, 11005], 1)),
    # Ending where the ramp reaches the run's batch, at its eighth record; a step shorter, at record six, and
    # a restart after the fourth step reads the second phase from there, four a step.
    ("corpus", 4, [([1000, 1001], 0), ([1002, 1003], 0), ([1004, 1005], 0), ([1006, 1007], 0),
                   ([11008, 11009, 11010, 11011], 1), ([11012, 11013, 11014, 11015], 1)],
     ([11006, 11007, 11008, 11009], 1)),
    # The mix's first step draws one record of each of its first two corpora, none of the third, which the
    # second phase reads from its first (its batch of four drew one of each).
    ("mix", 1, [([1000, 2000], 0), ([3000, 3001], 1), ([3002, 3003], 1), ([3004, 3005], 1),
                ([3006, 3007, 3008, 3009], 1)], None),
], ids=["inside a stage", "with the ramp", "a corpus the steps drew none of"])
def test_phases_under_a_ramp_end_after_the_ramps_steps(case, until, expected, shortened):
    """Phases under a batch ramp (`ramped_phases`): the first ends after its steps as the ramp cuts them,
    not after that many batches of four, and the second reads its corpora on from the records the first
    read, at the ramp's own stage, no step reading two phases' records (row 5401). One process or two read
    those steps, every share saving one position after each: its records, the phases it finished with
    their ends, no restart's shift. Saved after any step, a read resumes there exactly, the phase of each
    step its own, and saved again once restored, before a read, it is the same place (not that of the
    batch start a resume reopens its phase at). A restart at a step (the relaxed contract, `restarted`)
    reads the phase the run stands in again from its start, at the ramp's own steps. A run whose first
    phase ends before a saved position refuses it, and restarts there in its second phase; a ramp over
    phases of other batches is refused. An epoch of the first phase's corpus takes the ramp's steps: eight
    records two a step, then four a step (the review of 415455000f, F7: it took the phases' batch's)."""
    loader = ramped_phases(case, until)
    build = loader.train
    if case == "corpus":
        assert loader.epoch_steps() == 8 // 2 + (64 - 8) // 4
    read, saved = read_steps(build, None, len(expected))
    assert read == expected
    assert read_steps(build, None, len(expected), processes=2)[0] == expected
    end = sum(len(rows) for rows, phase in expected if phase == 0)
    for steps, state in enumerate(saved[:-1], start=1):
        place = _position.read(state)
        finished = expected[steps - 1][1]
        assert place.records == sum(len(rows) for rows, _ in expected[:steps])
        assert [record for _, record in place.completed] == [end] * finished and place.origin == 0
        for processes in (1, 2):
            assert read_steps(build, state, len(expected) - steps, processes)[0] == expected[steps:]
        restored = build(DataPartition())
        assert isinstance(restored, RampedStream)
        restored.set_state(state)
        assert restored.get_state() == state
        restarting = build(DataPartition())
        assert isinstance(restarting, RampedStream)
        again, _ = read_steps(build, restarting.restarted(steps), len(expected) - steps)
        assert [(len(rows), phase) for rows, phase in again] == [(len(rows), phase)
                                                                 for rows, phase in expected[steps:]]
        reread = [row for rows, phase in again if phase == finished for row in rows]
        assert reread == [row for rows, phase in expected if phase == finished for row in rows][:len(reread)]
        assert ([step for step in again if step[1] != finished]
                == [step for step in expected[steps:] if step[1] != finished])
    if shortened is not None:
        # Its first phase a step shorter: the position after that phase's last step stands past its end.
        shorter = ramped_phases(case, until - 1).train
        refusing = shorter(DataPartition())
        assert isinstance(refusing, RampedStream)
        with pytest.raises(_position.PlanChanged):
            refusing.set_state(saved[until - 1])
        restarting = shorter(DataPartition())
        assert isinstance(restarting, RampedStream)
        assert read_steps(shorter, restarting.restarted(until), 1)[0] == [shortened]
    corpus = Pipeline(Memory(Indexed(1, 64)), name="a")
    other = compile(phases(DataPhase(corpus.batch(4), until=Steps(until)), DataPhase(corpus.batch(8))),
                    read="memory", loading=READ)
    with pytest.raises(TypeError):
        ramped(other, Ramp(start=2, increment=2, samples=8)).train(DataPartition())


def test_a_ramped_last_phase_of_a_short_order_ends_with_its_records():
    """A phase of one step of a corpus, then a last phase of one record read once (`repeat(1)`) in batches
    of four kept short (`drop_remainder=False`), under a batch ramp from two records a step: the last phase's
    step holds its one record and a repeat marked as none, and the read ends there, on one process or two,
    no step of repeats alone after it (as a ramp over one order ends at its records, `Loader.order_records`;
    the review of 5c671b04e4, F3)."""
    corpus, last = Pipeline(Memory(Indexed(1, 64)), name="a"), Pipeline(Memory(Indexed(5, 1)), name="e")
    loader = compile(phases(DataPhase(corpus.batch(4), until=Steps(1)),
                            DataPhase(last.repeat(1).batch(4, drop_remainder=False))), read="memory",
                     loading=READ)
    build = ramped(loader, Ramp(start=2, increment=2, samples=8)).train
    for processes in (1, 2):
        shares = [build(DataPartition(index, processes)) for index in range(processes)]
        steps = [[next(share) for share in shares] for _ in range(2)]
        held = [[(int(row), bool(valid)) for batch in step
                 for row, valid in zip(batch["id"], batch.get(VALID_ROWS, [True] * len(batch["id"])),
                                       strict=True)] for step in steps]
        assert sorted(held[0]) == [(1000, True), (1001, True)]
        assert sorted(row for row, valid in held[1] if valid) == [5000] and len(held[1]) == 2
        for share in shares:
            with pytest.raises(StopIteration):
                next(share)


def assert_trained_by_their_phases(report: dict) -> None:
    """Each run of `phase_device_worker.runs` landed where plain SGD in NumPy lands over the batches its
    phases read, each through its own phase's device step (`phase_device_worker.expected`: exact, every sum
    the run takes exact in float32), and each run stopped and resumed where the run nobody stopped did."""
    whole = {name: np.asarray(value) for name, value in report["whole"].items()}
    expected = phase_device_worker.expected(list(whole))
    assert_same(whole, {name: value.astype(np.float32) for name, value in expected.items()}, "NumPy's steps")
    for run in (name for name in report if name.startswith("resumed")):
        assert_same({name: np.asarray(value) for name, value in report[run].items()}, whole, run)


@pytest.mark.parametrize("host", [False, True], ids=["devices", "host"])
def test_phases_ending_in_their_own_device_steps_each_train_through_their_own(tmp_path, host):
    """Three phases of batches of one shape, the first and the last ending in one device step that reads `a`
    and crops `x`, the middle one in a step that reads `b` and keeps `x` whole: each phase's steps train
    through its own device step, the step's variables on the devices or the host, as NumPy's steps over the
    same batches do, two steps compiled for the three phases; stopped on either side of the first boundary,
    the run resumes where the run nobody stopped lands (the pool's run, a field a phase's step reads placed
    for it alone: `test_phases_ending_in_their_own_device_steps_each_train_through_their_own_in_a_pool`)."""
    from recording import RecordingTracker

    from dew.telemetry.records import StepCompiled

    tracker = RecordingTracker()
    report = phase_device_worker.runs(tmp_path, host=host, stops=() if host else phase_device_worker.STOPS,
                                      tracker=tracker)
    assert_trained_by_their_phases(report)
    assert len([value for _, value in tracker.artifacts if isinstance(value, StepCompiled)]) == 2


def test_phases_ending_in_their_own_device_steps_each_train_through_their_own_in_a_pool(tmp_path):
    """The run of three phases ending in their own device steps on two processes, each placing its share of
    each batch's rows, the next batches prefetched as each step runs: a batch of the next phase is placed
    for its own phase's step, whose field the step before it never read, so each phase trains as NumPy's
    steps do, the run nobody stopped and each run stopped on either side of the first boundary alike."""
    from process_support import run_pool

    for report in run_pool("phase_device_fit", tmp_path / "pool", 2,
                           script=Path(phase_device_worker.__file__)):
        assert_trained_by_their_phases(report)


@dataclasses.dataclass(frozen=True)
class _Holds:
    """A row step that states each row holds `field`, one value a row (`Declares`), which its chain then fixes
    (`Loader.fields`)."""

    field: str

    def declared(self, facts):
        from dew.data.facts import shaped

        return shaped(facts, self.field, [])

    def __call__(self, row):
        return row


def test_a_later_phase_of_its_own_fields_fits_compiles_ahead_and_resumes_through_its_own_steps(tmp_path):
    """Two phases whose chains fix other fields, the second's holding `b` and no `a`, the field the first
    one's device step reads: each phase's batches are held to their own chain's fields (`Produced`), the run
    compiling the second phase's step at its boundary, as no step planned over the first's fields is of its
    key; the second phase's step compiled ahead, as its caller asks, is laid out over the first batch its own
    reader delivers (`later_phases`, `phase_batch`), holding `b` and no `a`; and a run stopped inside the
    second phase and resumed checks its state against the batch it reads through the second phase's device
    step, landing where the run nobody stopped lands."""
    from dew.training.ahead import first_step_batch, later_phases, phase_key, step_batch

    first = Memory({name: phase_device_worker.columns(0)[name] for name in ("x", "a")},
                   identity="first").map(_Holds("a"), identity="holds-a@1").repeat().batch(8)
    second = Memory({name: phase_device_worker.columns(1)[name] for name in ("x", "b")},
                    identity="second").map(_Holds("b"), identity="holds-b@1").repeat().batch(8)
    data = compile(phases(DataPhase(first.map(phase_device_worker.Scaled()), Steps(2)),
                          DataPhase(second.map(phase_device_worker.Shifted()))), read="indexed", loading=READ)

    def run(name: str) -> Trainer:
        return checkpointed_trainer(phase_device_worker.Pooled(), 0.1, tmp_path / name)

    whole = run("whole").fit(data, steps=5, log_every=100, checkpoint_every=None)
    run("resumed").fit(data, steps=3, log_every=100, checkpoint_every=1)
    resumed = run("resumed").fit(data, steps=5, log_every=100, checkpoint_every=None)
    assert int(resumed.step) == 5
    assert_same(parameters(whole), parameters(resumed), "resumed inside the second phase")

    ahead, share = run("ahead"), DataPartition()
    batch = first_step_batch(ahead, data, 5)
    ((later, _, delivered),) = later_phases(ahead, data, share, 0, phase_key(ahead, share, batch)[0])
    assert later == 1 and "b" in delivered and "a" not in delivered
    state, _, _ = ahead.place()
    ahead.phase_passes.at(delivered)
    stepped = step_batch(ahead, delivered, share)
    assert np.isfinite(float(ahead.compile(state, stepped)(state, stepped)[1]))


def test_a_batch_is_placed_by_the_step_of_the_phase_it_was_read_in():
    """Two phases' batches of one placed shape, a step compiled for the first phase's alone, which reads `a`
    and not `b`: placement finds that step's mask by the phase a batch says it was read in, before it sets
    the batch's host fields apart, so the first phase's batch leaves `b` on the host and the second's,
    whose step has not compiled, is placed whole (`FitRun.placing`), whatever phase the loop stands in."""
    from dew.distributed.batches import batch_signature, shard_batch, split_fields
    from dew.training import MeshSpec
    from dew.training._fit import FitRun
    from dew.training.distributed import step_reads
    from dew.training.phase_passes import PhasePasses
    from dew.training.startup import Startup

    mesh = MeshSpec().build()
    rows = jax.device_count()
    held = {name: phase_device_worker.columns(0)[name][:rows] for name in ("x", "a", "b")}
    first, second = {**held, PHASE: Phase(0)}, {**held, PHASE: Phase(1)}
    selected = PhasePasses(phase_device_worker.Pooled())
    selected.read([(phase_device_worker.Scaled(),), (phase_device_worker.Shifted(),)])
    device, _ = split_fields(shard_batch(mesh, first))
    # A step's arguments as the trainer's: the moving state, the frozen tree, then the batch.
    step = jax.jit(lambda state, frozen, batch, part: state + frozen + part + jnp.sum(
        batch["x"][:, :2] * batch["a"][:, None, None]))
    compiled = step.lower(jnp.zeros(()), jnp.zeros(()), device, jnp.int32(0)).compile()
    # Published as the trainer publishes it, under the key of the step the loop selected for its batch.
    run, signature = FitRun(0.0, Startup()), batch_signature(device)
    selected.at(first)
    run.reads[selected.key(signature)] = step_reads(compiled, signature)
    kept, whole = (shard_batch(mesh, batch, run.placing(selected)) for batch in (first, second))
    assert isinstance(kept["b"], np.ndarray) and isinstance(kept["a"], jax.Array)
    assert all(isinstance(whole[name], jax.Array) for name in held)
    assert kept[PHASE] == Phase(0) and whole[PHASE] == Phase(1)


def committed_phases(first: int = 10**6, second: int = 10**6 + 1, *, elastic: bool = False):
    """Three phases on the committed-token clock sharing `SHARED`, read each on its own stream (`StepPhases`):
    the first with another corpus, its draws shuffled within windows of six after the mix, to `first`
    committed tokens; the second with a third corpus, to `second`; the last with a fourth, on; each read
    elastically where asked (`Pipeline.elastic`)."""
    opening = mix([SHARED, member(2, endless=True)], weights=(0.5, 0.5)).shuffle(1, streamed=6)
    middle = mix([SHARED, member(5, endless=True)], weights=(0.5, 0.5))
    closing = mix([SHARED, member(3, endless=True)], weights=(0.25, 0.75))
    if elastic:
        opening, middle, closing = opening.elastic(), middle.elastic(), closing.elastic()
    return phases(DataPhase(opening.batch(tokens=128), Committed(first)),
                  DataPhase(middle.batch(tokens=128), Committed(second)), DataPhase(closing.batch(tokens=64)))


@pytest.mark.parametrize("shares", [1, 2])
def test_phases_on_the_committed_token_clock_read_per_share_end_where_a_commit_reaches_them(shares):
    """Phases on the committed-token clock read per share, ended at the step whose commit reaches the first's
    and the second's tokens at once, from the position that step's batch left, after the share had read two
    batches past it (`StepPhases.ending`, as the trainer ends them): on every share the second phase reads
    nothing, the third reads on, and each draw of the shared corpus the share trained is trained once
    across the boundary, none lost to the batches read past it, whatever each share's own draws; the ended
    position, saved again before any read, resumes as the read it was ended on; and it is refused by phases
    that ended the second at other tokens, where the first's position before the end restores under them."""
    from dew._position import STEP_PHASES, PlanChanged

    loader = compile(committed_phases(), read="indexed", loading=READ)
    held: list[list[int]] = []
    for index in range(shares):
        share = DataPartition(index, shares)
        with own_streams(loader, share) as stream:
            before, _ = read(loader, 4, stream)
            place = stream.get_state()
            read(loader, 2, stream)  # read past the step the run's commit ends the phases at, never trained
        with own_streams(loader, share) as ending:
            ended = ending.ending(ending.ending(place))
            after, _ = read(loader, 20, ending)
        saved = json.loads(ended)[STEP_PHASES]
        assert [saved[name] for name in ("phase", "steps", "ends", "tokens")] == [2, 4, [4, 4],
                                                                                   [10**6, 10**6 + 1]]
        assert {phase for _, phase in before} == {Phase(0)} and {phase for _, phase in after} == {Phase(2)}
        with own_streams(loader, share) as resumed:
            resumed.set_state(ended)
            assert json.loads(resumed.get_state()) == json.loads(ended), "saved again before any read"
            assert read(loader, 20, resumed)[0] == after
            # Rewound to the boundary on the stream that read on past it, it reads the third phase again.
            resumed.set_state(ended)
            assert read(loader, 20, resumed)[0] == after
        first, _, last = shared_by_phase(first_pass(before + after, len(KEPT) // shares - 4))
        assert first and last and not set(first) & set(last)
        held.append(first + last)
        with own_streams(compile(committed_phases(second=10**6 + 2), read="indexed", loading=READ),
                         share) as moved, pytest.raises(PlanChanged):
            moved.set_state(ended)
        earlier = compile(committed_phases(first=10**5, second=10**5 + 1), read="indexed", loading=READ)
        with own_streams(earlier, share) as before_its_end:
            before_its_end.set_state(place)
        # No reader's position inside a phase it has read, or at a boundary that states no tokens its
        # finished phases ended by: damaged, whatever its plan.
        inside, untokened = json.loads(place), json.loads(ended)
        inside[STEP_PHASES]["position"] = None
        del untokened[STEP_PHASES]["tokens"]
        for damage in (inside, untokened):
            with own_streams(loader, share) as damaged, pytest.raises(_position.MalformedPosition):
                damaged.set_state(json.dumps(damage).encode())
    trained = sorted(itertools.chain(*held))
    assert len(trained) == len(set(trained))
    if shares == 1:
        assert trained == KEPT[:len(trained)]


@contextlib.contextmanager
def own_streams(loader, share: DataPartition) -> Iterator[StepPhases]:
    """`loader`'s training read of `share`, phases read each on its own stream, closed after."""
    stream = loader.train(share)
    assert isinstance(stream, StepPhases)
    try:
        yield stream
    finally:
        stream.close()


def shared_by_phase(batches) -> tuple[list[int], list[int], list[int]]:
    """The ids of `SHARED` each of three phases of `batches` trains, in order."""
    by_phase: tuple[list[int], list[int], list[int]] = ([], [], [])
    for ids, phase in batches:
        by_phase[phase.index].extend(row for row in ids if row // 1000 == 1)
    return by_phase


def assert_switched_where_committed(report: dict) -> None:
    """A run of `phase_device_worker.token_runs`: its commit at its step `reach` reached both its first and
    its second phase's tokens, so its saved position ended both there, the second reading nothing; it landed
    where phases switching from its first to its last at that step on the step clock land, and each run
    stopped before, at or after that step and resumed where the run nobody stopped landed, bit for bit; one
    resumed by phases whose first ends at tokens its commits had passed starts its data again, the first
    phase ended where it resumes, not a step later."""
    reach, end, committed = report["reach"], report["end"], report["committed"]
    assert committed[reach - 2] < end - 1 <= end <= committed[reach - 1]
    # Resumed by phases whose first ends past where the run's commits stood, its data started again there.
    assert report["moved"]["ends"][0] == report["moved"]["stop"]
    # Resumed exactly at that step: by phases whose third, which it never read, mixes another corpus; and
    # refused by phases whose first ends at other tokens, or whose second, which it passed, reads otherwise.
    assert report["swapped"][0] == report["swapped"][1]
    assert len(report["refused"]) == 2
    assert report["saved"]["ends"] == [reach, reach] and report["saved"]["tokens"] == [end - 1, end]
    whole = {name: np.asarray(value) for name, value in report["whole"].items()}
    assert_same(whole, {name: np.asarray(value) for name, value in report["switched"].items()},
                "the schedule against phases switching where its commits did")
    for run in (name for name in report if name.startswith("resumed")):
        assert_same({name: np.asarray(value) for name, value in report[run].items()}, whole, run)


@pytest.mark.parametrize("accumulation", [1, 2])
def test_phases_on_the_committed_token_clock_read_per_share_train_as_phases_switching_where_commits_did(
        tmp_path, accumulation):
    """Three phases on the committed-token clock read each on its own stream, sharing a corpus, the first
    ending in a device step that reads `a`, the others in one that reads `b`, whose second ends a token after
    the first: the step whose commit reaches the first's tokens ends both, under updates of one or two steps,
    and the run lands where phases switching at that step on the step clock land; stopped an update before
    it, at it, or an update after it, and resumed, it lands where the run nobody stopped does, its start
    reading the batch of the phase it reads on in, through that phase's device step, its input named from
    it (`Committing`) (`phase_device_worker.token_runs`)."""
    assert_switched_where_committed(phase_device_worker.token_runs(tmp_path, accumulation))


def test_phases_on_the_committed_token_clock_read_per_share_switch_together_in_a_pool(tmp_path):
    """`phase_device_worker.token_runs` on two processes, each reading its own share, so each share's draws
    stand apart: every process ends its phases at the step the pool's commit reaches their tokens, and lands
    where phases switching there do, resumed or not."""
    from process_support import run_pool

    script = Path(phase_device_worker.__file__)
    for report in run_pool("token_phase_fit", tmp_path / "pool", 2, script=script):
        assert_switched_where_committed(report)


def assert_made_where_entered(report: dict) -> None:
    """A process's runs of `phase_device_worker.lazy_runs`: the run of two steps made the first phase's reader
    alone; the run of seven, saving every two steps, made each phase's it entered once, in order, the second's
    among them, none made again after it left it; a pool refused phases another process reads otherwise at
    its start, having made none of its later phases' readers."""
    assert report["short"] == {"step": 2, "made": [0]}
    long = report["long"]
    assert long["step"] == 7 and long["made"][:2] == [0, 1] and long["made"] == sorted(set(long["made"]))
    if "refused" in report:
        assert report["refused"]["error"] is not None and set(report["refused"]["made"]) <= {0}


def test_a_run_of_phases_read_per_share_makes_a_phases_reader_where_it_enters_it(tmp_path):
    """A run of three phases read each on its own stream, each phase's reader its loader's own made through
    a factory the test lists (`phase_device_worker.made_where_entered`): where the phases end and what they
    read are their loaders' statements (`Loader.stated`), so a run of two steps makes no later phase's
    reader, and a run that enters the second makes its reader once there and the first's not again, saving
    every two steps (`phase_device_worker.lazy_runs`)."""
    assert_made_where_entered(phase_device_worker.lazy_runs(tmp_path))


def test_a_pool_of_phases_read_per_share_agrees_what_each_reads_before_it_makes_their_readers(tmp_path):
    """`phase_device_worker.lazy_runs` on two processes: the pool agrees what every phase reads off their
    loaders' statements, with no later phase's reader made, so each process's runs make the readers of the
    phases it enters alone; and phases whose third reads another corpus on each process are refused at the
    start, none of their later phases' readers made."""
    from process_support import run_pool

    script = Path(phase_device_worker.__file__)
    for report in run_pool("lazy_phase_fit", tmp_path / "pool", 2, script=script):
        assert "refused" in report
        assert_made_where_entered(report)


def test_a_phases_loader_states_what_its_opened_read_states(tmp_path):
    """Each phase's loader states, before its reader is made, what that reader states once made
    (`Loader.stated`): its identity and where it ends, read per share and in one global order, ending and
    endless, through a host step, on one share and on each of two."""
    from dew.data.dataset import stream_ends, stream_identity

    records = {"x": np.arange(64.0)}
    loaders = [*compile(shared_phases(), read="indexed", loading=READ).phases,
               *compile(committed_phases(), read="streamed", loading=READ).phases,
               compile(Memory(records, identity="global").batch(8), read="indexed", loading=READ),
               compile(Memory(records, identity="endless").repeat().batch(8).map(phase_device_worker.handed),
                       read="indexed", loading=READ)]
    shares = (DataPartition(), DataPartition(0, 2), DataPartition(1, 2))
    for loader, share in itertools.product(loaders, shares):
        assert loader.stated is not None
        reader = loader.train(share)
        try:
            assert loader.stated(share) == (stream_identity(reader), stream_ends(reader)), (loader, share)
        finally:
            if isinstance(reader, Closeable):
                reader.close()


def test_phases_read_per_share_around_one_in_one_order_resume_on_their_own_shares_as_read(tmp_path):
    """Two processes reading phases each on its own stream, the first per share and the third continuing the
    corpus they share from each share's own draws, around a second read in one global order: a position
    saved inside the second phase holds each share's draws apart, so read back as a checkpoint reads it each
    share resumes its own and reads on as the read nobody stopped does, through the third phase, and a share
    of one process is refused it as a topology another than the one that wrote it
    (`phase_positions_worker`)."""
    import phase_positions_worker
    from process_support import run_pool

    reports = run_pool("mixed_order_positions", tmp_path / "pool", 2,
                       script=Path(phase_positions_worker.__file__))
    assert reports[0]["whole"][-1][1] == 2, "the read reaches its third phase"
    assert reports[0]["whole"] != reports[1]["whole"], "the shares read apart"
    for report in reports:
        assert "refused" not in report, report.get("refused")
        assert report["head"] + report["rest"] == report["whole"]
        assert report["one process"] == ["topology"]


@pytest.mark.parametrize("elastic", [False, True], ids=["per share", "elastic"])
def test_phases_on_the_token_clock_saved_at_a_boundary_resume_on_another_process_count_where_elastic(
        tmp_path, elastic):
    """Two processes reading phases on the committed-token clock, ended at the step whose commit reaches the
    first's and the second's tokens and saved there, the third read nothing of: read back as a checkpoint
    reads it, each process's share resumes its own, and a share of one process resumes it where every phase
    read elastically, reading on in the third phase, and is refused it as another topology where the first
    was read per share (`phase_positions_worker.boundary_positions`)."""
    import phase_positions_worker
    from process_support import run_pool

    mode = "elastic_boundary_positions" if elastic else "boundary_positions"
    reports = run_pool(mode, tmp_path / "pool", 2, script=Path(phase_positions_worker.__file__))
    for report in reports:
        assert report["own"]
        assert report["one process"] == ([2, 2] if elastic else ["topology"])


def test_a_boundary_rewound_on_a_stream_that_read_past_it_keeps_its_own_process_count():
    """A phase read per share, then one read in one global order, on the committed-token clock, ended after
    three steps: the boundary's position, holding no reader's, is its share's (`dew._position.translates`),
    as the per-share phase it left was; rewound to it on the stream that read a batch of the global phase,
    and saved again before any read, it is the same position, its share's still, not the global reader's it
    retired."""
    from dew._position import translates

    middle = Pipeline(Memory(Indexed(7, 64)), name="middle").repeat().batch(8)
    loader = compile(phases(DataPhase(source(1), Committed(10**6)), DataPhase(middle)), read="indexed",
                     loading=READ)
    with own_streams(loader, DataPartition()) as stream:
        read(loader, 3, stream)
        place = stream.get_state()
    with own_streams(loader, DataPartition()) as stream:
        boundary = stream.ending(place)
        read(loader, 1, stream)
        stream.set_state(boundary)
        resaved = stream.get_state()
    assert json.loads(resaved) == json.loads(boundary) and not translates(resaved)


class _RejectedOn(phase_device_worker.Pooled):
    """`phase_device_worker.Pooled` whose loss is not finite on a batch holding the record `rejected`, as a
    dynamic loss scale rejects an overflowing step."""

    def __init__(self, rejected: int):
        super().__init__()
        self.rejected = rejected

    def loss(self, variables, batch, step):
        loss, aux = super().loss(variables, batch, step)
        return jnp.where(jnp.any(batch["id"] == self.rejected), jnp.inf, loss), aux


@pytest.mark.parametrize("second", ["other steps", "the same steps"])
def test_a_window_a_rejection_shifted_is_dropped_where_a_ramped_phase_begins(second):
    """Two phases of one batch under a batch ramp, the second beginning at step 2 while the ramp still reads
    eight rows, cropping no positions where the first crops to two or running the first's own step object: a
    rejected step 0 leaves step 1 alone in its window, which the second phase's first step drops as a stage
    of its own begins there whatever its steps (`RampedStream.stages`, `PhasedStream.staged_at`), so no
    update is made through step 2, steps 2 and 3 make one and 4 and 5, of sixteen rows, the next, no update
    pooling two phases' microbatches."""
    scaled = phase_device_worker.Scaled()
    later = phase_device_worker.Shifted() if second == "other steps" else scaled

    def chain(tag: int, step: DeviceStep) -> Pipeline:
        # Each phase's records its own, so the rejected record is the first phase's alone.
        columns = {name: phase_device_worker.columns(tag, 64, tag)[name] for name in ("x", "a", "b", "id")}
        return Memory(columns, identity=f"corpus{tag}").repeat().batch(16).map(step)

    def data() -> Loader:
        return ramped(compile(phases(DataPhase(chain(0, scaled), Steps(2)), DataPhase(chain(1, later))),
                              read="indexed", loading=READ), Ramp(start=8, increment=8, samples=32))

    stream = data().train(DataPartition(window=2))
    assert isinstance(stream, RampedStream)
    try:
        first = next(stream)
    finally:
        stream.close()
    def trainer() -> Trainer:
        return Trainer(_RejectedOn(int(first["id"][0])), optax.sgd(0.125), key=jax.random.key(0),
                       accumulation=2, advanced=TrainerAdvanced(dynamic_scale=True,
                                                                layout=Layout(min_shard=1, tolerance=1.0)))

    # Through step 2, no update: step 1's window was dropped where the second phase began.
    assert int(trainer().fit(data(), steps=3, log_every=100).updates) == 0
    state = trainer().fit(data(), steps=6, log_every=100)
    assert (int(state.step), int(state.updates)) == (6, 2)


def test_each_later_phase_planned_off_the_loop_is_the_step_its_boundary_takes_whatever_its_rows():
    """Three phases on one process, the first cropping `x`, the second and the third shifting it with one
    step object, at eight rows and then sixteen: each later phase's step is planned on a thread of its own,
    over the run's first batch laid out at its rows (`laid_like`), by its own key, its batch's shapes beside
    its pass count and device steps (`LaterPlans`, `phase_key`), and each boundary takes the executable
    planned for it, the loop's thread compiling none of
    those programs once the planning began, the planning thread joined as the fit returns (row 5400: a plan
    kept by its program alone served the second phase's rows, the third compiling at its boundary)."""
    heard: list[tuple[str, str | None]] = []

    def compiled(event: str, seconds: float, **fields) -> None:
        if event == "/jax/core/compile/backend_compile_duration":
            heard.append((threading.current_thread().name, fields.get("fun_name")))

    def chain(tag: int, step: DeviceStep, rows: int) -> Pipeline:
        columns = {name: phase_device_worker.columns(tag, 64, tag)[name] for name in ("x", "a", "b", "id")}
        return Memory(columns, identity=f"corpus{tag}").repeat().batch(rows).map(step)

    shifted = phase_device_worker.Shifted()
    data = compile(phases(DataPhase(chain(0, phase_device_worker.Scaled(), 8), Steps(2)),
                          DataPhase(chain(1, shifted, 8), Steps(4)), DataPhase(chain(2, shifted, 16))),
                   read="indexed", loading=READ)
    trainer = Trainer(phase_device_worker.Pooled(), optax.sgd(0.125), key=jax.random.key(0),
                      advanced=TrainerAdvanced(layout=Layout(min_shard=1, tolerance=1.0)))
    jax.monitoring.register_event_duration_secs_listener(compiled)
    try:
        assert int(trainer.fit(data, steps=6, log_every=100).step) == 6
    finally:
        jax.monitoring.unregister_event_duration_listener(compiled)
    off = [index for index, (thread, _) in enumerate(heard) if thread.startswith("dew-later-phases")]
    assert off, "the later phases' steps are planned off the loop"
    assert not [thread for thread in threading.enumerate() if thread.name.startswith("dew-later-phases")]
    planned = {name for thread, name in heard if thread.startswith("dew-later-phases")}
    assert [name for thread, name in heard[off[0]:]
            if not thread.startswith("dew-later-phases") and name in planned] == []


class _Gate:
    """A gate the test holds: what is asked through it (`asked`) waits until it opens (`opened`), as a stream
    that has not sent its next record, or a host step waiting on a store, does."""

    def __init__(self):
        self.asked, self.opened = threading.Event(), threading.Event()

    def passed(self) -> None:
        self.asked.set()
        self.opened.wait()


def _gated_rows(gate: _Gate | None, tag: int) -> Callable[[], Iterator[dict]]:
    """An iterator factory of `phase_device_worker.columns`' rows, endless, each through `gate` if given."""
    columns = {name: phase_device_worker.columns(tag, 64, tag)[name] for name in ("x", "a", "b")}

    def rows() -> Iterator[dict]:
        for index in itertools.count():
            if gate is not None:
                gate.passed()
            yield {name: column[index % 64] for name, column in columns.items()}

    return rows


@dataclasses.dataclass(frozen=True)
class _GatedStep:
    """A host step that waits on its `gate` before it hands its batch on."""

    gate: _Gate

    def __call__(self, batch):
        self.gate.passed()
        return batch


@pytest.mark.parametrize("fed", ["iterator", "host step"])
def test_a_run_ending_before_a_phase_that_waits_reads_none_of_it_and_returns(fed):
    """Two phases, the second ending in other device steps and waiting on a gate the test holds before it
    hands anything, fed by an iterator that waits on it, or by records in memory through a host step that
    does; a phase the run of two steps never enters: the run runs no reader, source or step of it, its step
    planned off the loop over the first batch laid out at its rows (`laid_like`), so it returns, leaving no
    planning thread; a plan that read the phase's own first batch would have waited on the gate, holding
    the run's end."""
    from dew.data import from_iter

    gate = _Gate()
    first = from_iter(_gated_rows(None, 0)).batch(8).map(phase_device_worker.Scaled())
    if fed == "iterator":
        second = from_iter(_gated_rows(gate, 1)).batch(8)
    else:
        second = Memory({name: phase_device_worker.columns(1, 64, 1)[name] for name in ("x", "a", "b")},
                        identity="gated").repeat().batch(8).map(_GatedStep(gate))
    data = compile(phases(DataPhase(first, Steps(100)),
                          DataPhase(second.map(phase_device_worker.Shifted()))), loading=READ)
    trainer = Trainer(phase_device_worker.Pooled(), optax.sgd(0.125), key=jax.random.key(0),
                      advanced=TrainerAdvanced(layout=Layout(min_shard=1, tolerance=1.0)))
    returned, steps = threading.Event(), []

    def fit() -> None:
        try:
            steps.append(int(trainer.fit(data, steps=2, log_every=100).step))
        finally:
            returned.set()
            gate.asked.set()

    running = threading.Thread(target=fit)
    running.start()
    try:
        gate.asked.wait()
        read = not returned.is_set()
    finally:
        # Opened whichever came first, so a run that waits on it ends too.
        gate.opened.set()
        running.join()
    assert not read, "the run ran a reader of the phase it never entered"
    assert steps == [2]
    assert not [thread for thread in threading.enumerate() if thread.name.startswith("dew-later-phases")]
