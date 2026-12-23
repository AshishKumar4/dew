"""Phases on the step clock over reads cut per share (row 5480(a)): a decision run's rows are batched by their
token budget after steps that drop the rows that do not fit, so its order is each share's own, and its phases
read each its own stream (`dew.data.dataset.StepPhases`), opened at the step the phase before it ends, its
position saved and resumed as its own; every batch says the phase it was read in (`dew.batch.PHASE`)."""

import base64
import contextlib
import dataclasses
import functools
import itertools
import json
import threading
import tracemalloc
from collections.abc import Callable, Iterator
from pathlib import Path

import grain.python as pygrain
import jax
import jax.numpy as jnp
import numpy as np
import optax
import phase_device_worker
import pytest
from affine_run import FEATURES, Affine
from process_support import run_pool
from recording import RecordingTracker
from resumed_support import positioned, resumed_as_read, resumed_pass
from saved_steps import Tokens
from test_data_mixtures import READ, Indexed, assert_same, ids as batch_ids, parameters, taken, trainer_of

from dew import _position
from dew.batch import PHASE, VALID_ROWS, Phase
from dew.data import (
    Files,
    Memory,
    Phase as DataPhase,
    Steps,
    Tokens as Committed,
    concat,
    from_grain,
    from_iter,
    from_torch,
    mix,
    phases,
)
from dew.data.compile import compile, fitted
from dew.data.dataset import Closeable, DataPartition, Loader, PhasedStream, Ramp, StepPhases
from dew.data.pipeline import DeviceStep, ObjectiveData, Pipeline
from dew.data.plan import PLAN_VERSION, PlanChanged
from dew.data.ramp import RampedStream, ramped
from dew.mesh import LayoutRefused
from dew.objectives.base import Aux, Objective
from dew.telemetry.records import ProfileTraced, StepCompiled
from dew.training import Layout, ProfileWindow, Trainer, TrainerAdvanced


def fits(row) -> bool:
    """Whether a row fits its window: a decision run's step drops the rows that do not."""
    return int(row["length"]) % 5 != 0


def member(tag: int, endless: bool = False, rows: int = 48):
    """A corpus of `rows` rows whose ids say they are the `tag`th source's, in id order, of uneven lengths,
    some dropped as too long, read on past its end where `endless`."""
    held = [{"id": np.int32(1000 * tag + index), "length": np.int32(3 + index % 11)} for index in range(rows)]
    chain = Memory(held).map(Tokens()).filter(fits, reason="too_long")
    return chain.repeat() if endless else chain


def source(tag: int, tokens: int = 128):
    """The `tag`th source read on, batched by a budget of tokens (128: eight rows, which a mesh of eight
    devices divides): read per share."""
    return member(tag, endless=True).batch(tokens=tokens)


def chain(*ends):
    """Two sources read in two phases on the step clock, the first's to `ends[0]`, the second's on."""
    return phases(DataPhase(source(1), Steps(ends[0])), DataPhase(source(2)))


def _ids(batch) -> list[int]:
    ids = np.asarray(batch["id"])
    return (ids[batch[VALID_ROWS]] if VALID_ROWS in batch else ids).tolist()


def phase_batch(batch):
    return _ids(batch), batch[PHASE]


def read(loader, steps: int, stream=None):
    """`steps` batches of `loader`'s training read, each its real rows' ids and its phase; and the stream."""
    stream = stream if stream is not None else loader.train(DataPartition())
    return [phase_batch(batch) for batch in itertools.islice(stream, steps)], stream


@contextlib.contextmanager
def own_streams(loader, share: DataPartition) -> Iterator[StepPhases]:
    """`loader`'s training read of `share`, phases read each on its own stream, closed after."""
    stream = loader.train(share)
    assert isinstance(stream, StepPhases)
    try:
        yield stream
    finally:
        stream.close()


def compiled(read_as: str, *entries, **settings) -> Loader:
    """Phases of each `(chain, end)` of `entries`, `end` in steps or None, read as `read_as`."""
    return compile(phases(*(DataPhase(held, None if end is None else Steps(end)) for held, end in entries)),
                   read=read_as, loading=READ, **settings)


@pytest.mark.parametrize("read_as", ["indexed", "streamed"])
def test_phases_over_reads_cut_per_share_each_read_their_own_rows_and_resume_as_read(read_as):
    """Two sources in two phases on the step clock, each batched by its tokens after a step that drops rows:
    every batch of phase p holds rows of its own source alone and says its phase, a read stopped at any step
    resumes, and a run saved in its second phase is refused by phases whose first ends elsewhere."""
    loader = compile(chain(3), read=read_as, loading=READ)
    whole = resumed_pass(loader, 7, range(1, 7), phase_batch)
    assert [phase for _, phase in whole] == [Phase(0)] * 3 + [Phase(1)] * 4
    assert all(ids and {row // 1000 for row in ids} == {phase.index + 1} for ids, phase in whole)
    with own_streams(loader, DataPartition()) as stopped:
        read(loader, 5, stopped)
        saved = stopped.get_state()
    moved = compile(chain(2), read=read_as, loading=READ)
    with own_streams(moved, DataPartition()) as stream, pytest.raises(ValueError):
        stream.set_state(saved)


SHARED_ROWS = 192

SHARED = member(1, rows=SHARED_ROWS)
"""The corpus phases share: its ids in its order, those that fit (`KEPT`)."""

KEPT = [1000 + index for index in range(SHARED_ROWS) if (3 + index % 11) % 5 != 0]


def first_pass(batches, records: int):
    """`batches`' steps until they trained more than `records` of `SHARED`, short of its mix reading it a
    second time: what a read trains of it across its phases' boundaries, each record once."""
    held, seen = [], 0
    for ids, phase in batches:
        seen += sum(row // 1000 == 1 for row in ids)
        if seen > records:
            break
        held.append((ids, phase))
    return held


def shared_entries(joined=SHARED, *, elastic: bool = False) -> tuple:
    """Two phases sharing `joined`, each its own mix: the first with another corpus, its draws shuffled within
    windows of six after the mix, to step 3; the second with a third corpus at other weights and by another
    budget, on; each read elastically where asked."""
    first = mix([joined, member(2, endless=True)], weights=(0.5, 0.5)).shuffle(1, streamed=6)
    second = mix([joined, member(3, endless=True)], weights=(0.25, 0.75))
    if elastic:
        first, second = first.elastic(), second.elastic()
    return (first.batch(tokens=128), 3), (second.batch(tokens=64), None)


JOINED = concat([member(1, rows=96), member(4, rows=96)])
"""A concatenation phases share: its first dataset's records, then its second's."""

SHARING = {
    "shuffled": shared_entries(),
    "a concat": ((mix([JOINED, member(2, endless=True)], weights=(0.5, 0.5)).batch(tokens=128), 3),
                 (mix([JOINED, member(3, endless=True)], weights=(0.25, 0.75)).batch(tokens=64), None)),
    # As phases reading it as the one member of a mix do (row 5400).
    "alone": ((SHARED.repeat().batch(tokens=128), 3), (SHARED.repeat().batch(tokens=64), None)),
    # A middle phase of one step ends before it draws past every pull the first trained ahead; one of the
    # first's members is itself a mix, which draws nothing the run carries.
    "three": ((mix([SHARED, mix([member(4, endless=True), member(5, endless=True)])], weights=(0.5, 0.5))
               .shuffle(1, streamed=6).batch(tokens=128), 3),
              (mix([SHARED, member(2, endless=True)], weights=(0.5, 0.5)).shuffle(2, streamed=4)
               .batch(tokens=64), 4),
              (mix([SHARED, member(3, endless=True)], weights=(0.25, 0.75)).batch(tokens=64), None)),
}


@pytest.mark.parametrize("read_as", ["indexed", "streamed"])
@pytest.mark.parametrize("case", SHARING)
def test_phases_that_share_a_corpus_train_each_of_its_records_once_across_their_boundaries(case, read_as):
    """Phases on their own streams sharing a corpus, in mixes and batches of their own: each later one
    continues it where the run left it, the draws an earlier shuffle still held among them, so each record is
    trained once and none lost, until its mix reads it again; and a read stopped in any phase or at a
    boundary resumes."""
    loader = compiled(read_as, *SHARING[case])
    whole = resumed_pass(loader, 24, (2, 3, 4, 5, 6), phase_batch)
    kept = (KEPT if case != "a concat" else
            [1000 * tag + index for tag in (1, 4) for index in range(96) if (3 + index % 11) % 5 != 0])
    given = [[row for ids, phase in whole if phase.index == index for row in ids if row in set(kept)]
             for index in range(len(SHARING[case]))]
    assert all(given)
    trained = list(itertools.chain(*given))[:len(kept)]
    assert len(trained) == len(set(trained)) and sorted(trained) == kept[:len(trained)]
    assert (trained == kept[:len(trained)]) == (case in ("a concat", "alone"))


def test_phases_that_share_a_corpus_continue_it_on_every_share_of_their_reads():
    """Two shares of phases sharing a corpus each continue their own cut of it: every record the share reads
    is trained once across the boundary, and no share trains another's."""
    loader, held = compiled("indexed", *shared_entries()), []
    for index in range(2):
        with own_streams(loader, DataPartition(index, 2)) as stream:
            batches = first_pass(read(loader, 16, stream)[0], len(KEPT) // 2 - 4)
        by_phase = [[row for ids, phase in batches if phase.index == at for row in ids if row // 1000 == 1]
                    for at in (0, 1)]
        assert all(by_phase)
        held.append(by_phase[0] + by_phase[1])
    assert not set(held[0]) & set(held[1]) and all(len(ids) == len(set(ids)) for ids in held)


def unnamed_grain(first: int):
    """An unnamed Grain corpus of 48 rows, their ids `first` on, alike another in every stated field."""
    held = [{"id": np.int32(first + index), "length": np.int32(4)} for index in range(48)]
    return from_grain(pygrain.MapDataset.source(held)).map(Tokens()).repeat().batch(tokens=64)


@functools.cache
def _torch_rows() -> type:
    """One torch dataset class, both phases' corpora its instances."""
    import torch

    class Rows(torch.utils.data.Dataset):
        def __init__(self, first: int):
            self.first = first

        def __len__(self):
            return 48

        def __getitem__(self, index):
            return {"id": np.int32(self.first + index), "length": np.int32(4)}

    return Rows


def unnamed_torch(first: int):
    return from_torch(_torch_rows()(first)).map(Tokens()).repeat().batch(tokens=64)


@pytest.mark.parametrize(("corpus", "read_as"), [(unnamed_grain, "streamed"), (unnamed_torch, "streamed"),
                                                 (unnamed_torch, "indexed"), (unnamed_torch, "memory")])
def test_phases_reading_two_unnamed_corpora_alike_in_every_stated_field_read_each_its_own(corpus, read_as):
    """Two phases reading two unnamed corpora whose descriptions are alike (an unnamed store's is its type's):
    each its own records, the second's from its own start, where one cursor or one tally for both continued
    past the first's (row 14119)."""
    loader = compiled(read_as, (corpus(1000), 2), (corpus(2000), None))
    with contextlib.closing(loader.train(DataPartition())) as stream:
        batches = [ids for ids, _ in read(loader, 4, stream)[0]]
    assert [{row // 1000 for row in ids} for ids in batches] == [{1}, {1}, {2}, {2}] and batches[2][0] == 2000


@pytest.mark.parametrize(("before", "fingerprinted"), [(0, False), (1, False), (0, True)],
                         ids=["first", "after-another", "fingerprinted"])
def test_phases_reading_one_unindexed_file_provisioned_as_they_read_continue_it(tmp_path, before,
                                                                                fingerprinted):
    """Two phases reading one JSON-lines file that holds no offset index yet, each its own copy of the store,
    provisioned as the run is prepared, first or after a phase reading another file, the second's copy
    fingerprinted before or not: each corpus is keyed once its store is prepared, so the second continues the
    file where the first left it; and a read stopped in the last phase resumes in a run compiled again over
    the indexed files."""
    for name, first in (("rows", 0), ("other", 100)):
        (tmp_path / f"{name}.jsonl").write_text("".join(f'{{"id": {first + at}}}\n' for at in range(16)))

    def prepared() -> Loader:
        def corpus(name: str, *, stated: bool = False):
            files = Files(str(tmp_path / f"{name}.jsonl"))
            if stated:
                files.fingerprint()
            return Pipeline(files).repeat().batch(2)

        return compiled("indexed", *((corpus("other"), 1),) * before, (corpus("rows"), 2 + before),
                        (corpus("rows", stated=fingerprinted), None), provision=True)

    loader = prepared()
    with positioned(loader.train) as stream:
        whole = read(loader, 3 + before, stream)[0]
        saved = stream.get_state()
        whole += read(loader, 1, stream)[0]
    assert [ids for ids, _ in whole] == [[100, 101]] * before + [[0, 1], [2, 3], [4, 5], [6, 7]]
    warm = prepared()
    with positioned(warm.train, state=saved) as resumed:
        assert read(warm, 1, resumed)[0] == whole[-1:]


def reused_unnamed_phases(appended: bool = False):
    """Three phases on the step clock, the first and the last reading one unnamed Grain corpus (ids 1000 on),
    the middle another corpus: the first to step 2, the middle to step 4; `appended`, the third to step 6 and
    a fourth reading another unnamed corpus alike in every stated field (ids 3000 on)."""
    reused = unnamed_grain(1000)
    head = (DataPhase(reused, Steps(2)), DataPhase(source(2, 64), Steps(4)))
    if not appended:
        return phases(*head, DataPhase(reused))
    return phases(*head, DataPhase(reused, Steps(6)), DataPhase(unnamed_grain(3000)))


SAVED_BY_MAIN = Path(__file__).with_name("fixtures") / "positions"
"""Positions a main saved, each under that main's sha (`tools/positions_saved_by_main.py`): of the chains
`saved_positions_support` builds, and of `reused_unnamed_phases` at step 3."""


@pytest.mark.parametrize("appended", [False, True], ids=["as-saved", "phase-appended"])
def test_a_position_main_saved_of_one_unnamed_corpus_two_phases_read_resumes_it(appended):
    """A position saved at 3113005df in the middle of three phases whose first and last read one unnamed
    corpus, its cursor keyed by the corpus's content: resumed as saved, or with a phase appended reading
    another unnamed corpus, it reads on, the third phase continuing the corpus at its ninth record."""
    saved = (SAVED_BY_MAIN / "main-3113005df" / "reused_unnamed_phases.position").read_bytes()
    loader = compile(reused_unnamed_phases(appended), read="streamed", loading=READ)
    with own_streams(loader, DataPartition()) as stream:
        whole = read(loader, 8 if appended else 6, stream)[0]
    assert {row // 1000 for ids,
            phase in whole if phase.index == 3 for row in ids} == ({3} if appended else set())
    with own_streams(loader, DataPartition()) as resumed:
        resumed.set_state(saved)
        rest = read(loader, len(whole) - 3, resumed)[0]
    assert rest == whole[3:] and next(ids for ids, phase in rest if phase.index == 2)[0] == 1008


def test_phases_that_share_a_corpus_otherwise_than_as_one_member_each_are_refused():
    """A phase that reads a corpus another reads as a member of a mix inside its own, whose position no key
    names, through other steps before its mix, or at another place among the unnamed, which draws and
    shuffles it under another key, is refused: the run could not continue the corpus where it left it."""
    third = member(3, endless=True)
    first = mix([SHARED, member(2, endless=True)]).batch(tokens=128)
    for before, after in (
            (SHARED.repeat().batch(tokens=128),
             mix([mix([SHARED.repeat(), member(2, endless=True)]), third])),
            (first, mix([SHARED.map(lambda row: row), third])), (first, mix([third, SHARED]))):
        with pytest.raises(ValueError):
            compiled("indexed", (before, 3), (after.batch(tokens=64), None))


def test_phases_say_where_they_end_and_what_each_shares_reader_reads_before_any_is_read():
    """A read of phases each on its own stream says where it ends as it opens: never where every phase's
    corpus repeats, apart where one may run out on a share; and names each phase as that phase's own reader
    does, its loading workers among it, so shares read in other workers name other reads."""
    for endless, ends in ((True, "never"), (False, "apart")):
        held = [member(tag).repeat(None if endless else 1).batch(tokens=128) for tag in (1, 2)]
        with own_streams(compiled("indexed", (held[0], 3), (held[1], None)), DataPartition()) as stream:
            assert stream.ends == ends

    def named(held, workers: int) -> str:
        loader = compile(held, read="streamed", loading=dataclasses.replace(READ, workers=workers))
        with contextlib.closing(loader.train(DataPartition())) as stream:
            return stream.identity()

    alone = [named(source(1), workers) for workers in (0, 2)]
    phased = [named(chain(3), workers) for workers in (0, 2)]
    assert alone[0] != alone[1] and phased[0] != phased[1]
    assert all(mine in theirs for mine, theirs in zip(alone, phased, strict=True))


class Counted(Objective):
    """Squared error of an affine map of each row's first tokens against twice its first two."""

    def __init__(self):
        self.model = Affine()

    def fresh_variables(self, key, held):
        return self.model.init(key, jnp.zeros((1, FEATURES)))

    def loss(self, variables, batch, step):
        rows = batch["tokens"][:, :FEATURES].astype(jnp.float32) / 1000.0
        return jnp.mean((self.model.apply(variables, rows) - 2 * rows[:, :2]) ** 2), Aux({})


def trainer(directory: Path, **settings) -> Trainer:
    return trainer_of(Counted(), directory, rate=0.1, **settings)


@pytest.mark.parametrize(("budgets", "stops", "accumulation"),
                         [((128, 128), (2, 4, 6), 1), ((256, 128), (4, 6), 2)],
                         ids=["one batch", "other batches, two steps an update"])
def test_a_run_over_phases_cut_per_share_stopped_in_either_phase_lands_where_the_uninterrupted_one_does(
        budgets, stops, accumulation, tmp_path):
    """A run over phases cut per share, stopped in the first phase, at the boundary or in the second, each
    time resumed from its checkpoint, lands where the run nobody stopped lands, each update's window laid out
    in its own phase's batch. A later phase whose batch the mesh cannot divide is refused before any step
    trains."""
    data = compiled("indexed", (source(1, budgets[0]), 3 if accumulation == 1 else 2),
                    (source(2, budgets[1]), None))
    whole = trainer(tmp_path / "whole", accumulation=accumulation).fit(data, steps=6, log_every=100,
                                                                      checkpoint_every=None)
    for stop in stops:
        resumed = trainer(tmp_path / "resumed", accumulation=accumulation).fit(
            data, steps=stop, log_every=100, checkpoint_every=accumulation)
    assert int(resumed.step) == 6
    assert_same(parameters(whole), parameters(resumed), "the resumed phases")
    indivisible = compiled("indexed", (source(1), 2), (source(2, 64), None))
    with pytest.raises(LayoutRefused):
        trainer(tmp_path / "indivisible").fit(indivisible, steps=4, log_every=100, checkpoint_every=1)
    assert not (tmp_path / "indivisible").exists() or not any((tmp_path / "indivisible").iterdir())


def test_a_stage_that_drops_a_part_filled_update_reopens_the_window_a_stopped_run_rolls_back_to(tmp_path):
    """Three steps to an update. A run bounded in examples over a streamed read, which no plan counts ahead,
    ends on a shortened update off the steps' grid, and its state is handed to a run with checkpoints
    over two phases on the step clock, the second from the next step of the grid: that run's first update,
    part filled, is dropped where the second phase begins (`Trainer._staged`), and its window opens again
    there. Stopped one step later, inside that window, the run ends and saves where the window opened with
    the batch it consumed (`FitRun.window_opening`), and a longer run resumes there to that update's end."""
    from dew.checkpoints import Checkpoints

    streamed = member(1, endless=True).read("streamed").batch(tokens=128)
    handed = trainer_of(Counted(), rate=0.1, accumulation=3).fit(streamed, examples=16, log_every=100)
    ended = int(handed.step)
    assert ended % 3, ended
    stage = ended + 3 - ended % 3
    data = compiled("indexed", (source(1), stage), (source(2), None))
    stopped = trainer(tmp_path, accumulation=3).fit(data, steps=stage + 1, log_every=100, state=handed)
    assert int(stopped.step) == Checkpoints(str(tmp_path)).latest == stage
    resumed = trainer(tmp_path, accumulation=3).fit(data, steps=stage + 3, log_every=100)
    assert int(resumed.step) == stage + 3


@pytest.mark.parametrize("read_as", ["per-share", "global"])
def test_a_phase_beginning_inside_an_update_and_a_run_staged_otherwise_are_refused(read_as):
    """Two phases of one batch, the second beginning one step in, inside an update of two steps, are refused
    at the read's first batch, whether each share cuts its order or one global order holds it; begun where an
    update does, they read. A position whose run was staged by no rule (row 15638) is refused by that rule,
    and the read it was given to reads on as it stood."""
    def staged(end: int) -> Loader:
        if read_as == "per-share":
            return compile(chain(end), read="indexed", loading=READ)
        firsts = [Pipeline(Memory(Indexed(tag, 64))).shuffle(tag).repeat().batch(8) for tag in (1, 2)]
        return compiled("memory", (firsts[0], end), (firsts[1], None))

    for end in (2, 1):
        with (contextlib.closing(staged(end).train(DataPartition(window=2))) as stream,
              pytest.raises(ValueError) if end == 1 else contextlib.nullcontext()):
            next(stream)
    with contextlib.closing(staged(1).train(DataPartition())) as reference:
        expected = [_ids(batch) for batch in itertools.islice(reference, 3)]
    with contextlib.closing(staged(1).train(DataPartition())) as stream:
        assert _ids(next(stream)) == expected[0]
        held = json.loads(stream.get_state())
        held[_position.ENVELOPE if read_as == "global" else _position.STEP_PHASES]["stages"] = None
        assert _ids(next(stream)) == expected[1]
        with pytest.raises(PlanChanged) as refused:
            stream.set_state(json.dumps(held).encode())
        assert refused.value.differs == ("stages",) and _ids(next(stream)) == expected[2]


@pytest.mark.parametrize("shared", [False, True], ids=["separate", "shared"])
def test_phases_of_elastic_reads_resume_on_another_share_count(shared):
    """Two readers of phases read elastically (`Pipeline.elastic`) save one position in the second; one and
    four read the uninterrupted global batches on from it, whether the second continues a corpus of the first
    or starts its own."""
    def filtered(tag: int):
        rows = tuple({"id": np.int64(1000 * tag + index)} for index in range(96))
        return (Pipeline(Memory(rows)).shuffle(5).repeat().filter(lambda row: bool(int(row["id"]) % 3))
                .batch(8).elastic())

    entries, stop = ((shared_entries(elastic=True), 5) if shared
                     else (((filtered(1), 2), (filtered(2), None)), 3))
    train = compiled("indexed" if shared else None, *entries, seed=3).train

    def readers(stack, count):
        return [stack.enter_context(contextlib.closing(train(DataPartition(i, count)))) for i in range(count)]

    with contextlib.closing(train(DataPartition())) as reference, contextlib.ExitStack() as stack:
        whole = [_ids(batch) for batch in itertools.islice(reference, stop + 2)][stop:]
        saving = readers(stack, 2)
        for share in saving:
            for _ in range(stop):
                next(share)
        state, = {share.get_state() for share in saving}
    assert _position.translates(state)
    for count in (1, 4):
        with contextlib.ExitStack() as stack:
            shares = readers(stack, count)
            for share in shares:
                share.set_state(state)
            for expected in whole:
                assert sorted(i for share in shares for i in _ids(next(share))) == sorted(expected)


@pytest.mark.parametrize("saved", ["step_phases", "step_phases_later", "bounded_mixture_strided",
                                   "bounded_mixture_held", "conditioned_phases", "conditioned_phases_earlier",
                                   "conditioned_mixture"])
def test_a_position_main_saved_resumes_as_it_was_read(saved):
    """A position main saved at 3113005df, of phases on their own streams, in the first or past it, or of a
    bounded mixture read while its layout or its held shuffle holds counts, reads on as a read of the same
    chain does; so do phases and a mix whose steps depend on a condition encoder, the phases' digests in
    either form this Dew's plan version was published in (`dew.data.plan.PUBLISHED_FORMS`; rows 17385 and
    17465). One of the plan version before is refused by its version, not as phases read otherwise."""
    from saved_positions_support import SAVED

    loader, steps = SAVED[saved.removesuffix("_earlier")]
    position = (SAVED_BY_MAIN / "main-3113005df" / f"{saved}.position").read_bytes()
    stopped, restored = resumed_as_read(loader, steps, position, _ids, 8)
    assert restored == stopped and stopped
    if saved != "step_phases_later":
        return
    held = json.loads(position)
    phase = held[_position.STEP_PHASES]
    own = json.loads(base64.b64decode(phase["position"]))
    own[_position.PLAN]["version"] = PLAN_VERSION - 1
    phase["position"] = base64.b64encode(json.dumps(own).encode()).decode()
    phase["identities"][0] += " as that version wrote it"
    with own_streams(loader(), DataPartition()) as stream, pytest.raises(PlanChanged) as refused:
        stream.set_state(json.dumps(held).encode())
    assert refused.value.differs == ("version",)


def test_a_profile_window_in_a_phase_that_reads_an_earlier_phases_batches_names_that_program(tmp_path):
    """A run over batches of sixteen rows, then eight, then sixteen again, profiled in its third phase, names
    the step its window ran: the one compiled for the first phase's batches, which the third reuses, not the
    latest compile before the window (row 6822)."""
    pytest.importorskip("xprof.convert.raw_to_tool_data", reason="optional profile extra")
    tracker = RecordingTracker()
    trainer_of(Counted(), rate=0.1, tracker=tracker, advanced={
        "profile": ProfileWindow(str(tmp_path / "window"), steps=1, warmup=4)}).fit(
            compiled("indexed", (source(1, 256), 2), (source(2), 4), (source(3, 256), None)), steps=6,
            log_every=100)
    first, second = [value for _, value in tracker.artifacts if isinstance(value, StepCompiled)]
    (window,) = [value for _, value in tracker.artifacts if isinstance(value, ProfileTraced)]
    assert window.signature == first.signature != second.signature


# --- a corpus continued in one global order -------------------------------------------------


def _endless(held, count: int) -> list:
    """The first `count` batches a run reads of `held`, read on past its end (`fitted`)."""
    loader, _ = fitted(held, None, objective=ObjectiveData())
    with contextlib.closing(loader.train(DataPartition())) as stream:
        return list(itertools.islice(stream, count))


def test_phases_batched_inside_or_outside_themselves_read_on_as_a_single_stream_does():
    """A phase that batches its own records, read on past its end by a run, reads as that chain read alone
    does, its repeat before its batch: a pass of a batch and a half continues into the next, and one short of
    a batch reads whole batches. Phases batched outside themselves, one stating a repeat of its own and the
    chain taking from both, read as written, the second continuing the corpus past the first; and a chain that
    states its own repeat reads as it states it."""
    def corpus(tag: int, records: int):
        return Pipeline(Memory(Indexed(tag, records)))

    first, second = (corpus(tag, 12).batch(8) for tag in (1, 2))
    phased = batch_ids(_endless(phases(DataPhase(first, Steps(2)), DataPhase(second)), 4))
    assert phased == batch_ids(_endless(first, 2) + _endless(second, 2))
    assert phased[1] == [*range(1008, 1012), *range(1000, 1004)]
    short = [corpus(tag, 6).batch(8, drop_remainder=False) for tag in (1, 2)]
    batches = _endless(phases(DataPhase(short[0], Steps(1)), DataPhase(short[1])), 2)
    assert [int(np.sum(batch.get(VALID_ROWS, np.ones(8, bool)))) for batch in batches] == [8, 8]
    assert batch_ids(batches) == [[*range(start, start + 6), start, start + 1] for start in (1000, 2000)]
    one = corpus(1, 64)
    shared = batch_ids(_endless(phases(DataPhase(one, Steps(6)), DataPhase(one)).take(16).batch(4), 8))
    assert shared[6] == list(range(1024, 1028))
    repeated = batch_ids(_endless(phases(DataPhase(corpus(1, 8).repeat(2), Steps(10)),
                                         DataPhase(corpus(2, 8)))
                                  .batch(8), 11))
    assert len(repeated) == 11 and repeated[2][0] // 1000 == 1 and repeated[10][0] // 1000 == 2
    once = phases(DataPhase(corpus(1, 16).batch(8), Steps(1)), DataPhase(corpus(2, 16).batch(8))).repeat(1)
    assert batch_ids(_endless(once, 4)) == [list(range(start, start + 8)) for start in (1000, 2000, 2008)]


def named(name: str = "a", records: int = 8) -> Pipeline:
    return Pipeline(Memory(Indexed(1, records)), name=name)


WHOLE_AFTER = [[1002, 1003], [1004, 1005], [1006, 1007]]
"""What a whole read of eight records trains of a pass whose first two are trained."""

CONTINUED = {
    # One store mixed under two names, each its own corpus by its name: the next phase, reading it under one,
    # continues that one at its second record.
    "two names in a mix": (lambda: ((mix([named("left", 16).repeat(), named("right", 16).repeat()]).batch(2),
                                     1),
                                    (named("left", 16).repeat().batch(2), None)),
                           [[1000, 1000], [1001, 1002]]),
    "unrepeated": (lambda: ((named().batch(2), 1), (named().batch(2), None)),
                   [[1000, 1001], [1002, 1003], [1004, 1005]]),
    "a prefix": (lambda: ((named().take(4).batch(2), 1), (named().batch(2), None)),
                 [[1000, 1001], [1002, 1003], [1004, 1005]]),
    "another name": (lambda: ((named().batch(2).repeat(), 1), (named("b").batch(2).repeat(), None)),
                     [[1000, 1001], [1000, 1001], [1002, 1003]]),
    # Each pass of a prefix is its records in that pass of the whole, however it is spelled: the whole read
    # then trains the rest of each of the three passes, and the fourth from its start (row 15073).
    "prefixes pass after pass": (
        lambda: ((named().take(2).repeat().batch(2), 2), (named().take(4).take(2).repeat().batch(2), 3),
                 (named().repeat().batch(2), None)),
        [[1000, 1001]] * 3 + WHOLE_AFTER * 3 + [[1000, 1001]]),
    # A bound that keeps all but one of what reaches it keeps those less it, past its first pass: of a take of
    # four, three a pass; of a take of more than it holds, seven.
    "all but one of a take": (
        lambda: ((named().take(4).take(-1).repeat().batch(2), 2), (named().repeat().batch(2), None)),
        [[1000, 1001], [1002, 1000], [1003, 1004], [1005, 1006], [1007, 1001], [1002, 1003]]),
    "all but one of a take past its records": (
        lambda: ((named().take(12).take(-1).repeat().batch(2), 4), (named().repeat().batch(2), None)),
        [[1000, 1001], [1002, 1003], [1004, 1005], [1006, 1000], [1007, 1001], [1002, 1003]]),
}


@pytest.mark.parametrize("read_as", ["memory", "indexed"])
@pytest.mark.parametrize("case", CONTINUED)
def test_a_corpus_continues_in_its_next_phase_where_each_view_of_it_left(case, read_as):
    """One corpus read in phases of one global order, through no repeat of its own, a prefix or a take of it,
    or a mix: the next phase continues it from the first record the run left, every record of each pass
    trained once; a store under another name is another corpus, read from its start."""
    entries, expected = CONTINUED[case]
    assert taken(compiled(read_as, *entries()).train(DataPartition()), len(expected)) == expected


@pytest.mark.parametrize("read_as", ["memory", "indexed"])
def test_a_phase_continuing_a_corpus_under_a_repeat_its_phases_share_reads_it_on(read_as):
    """Phases under steps they share, `.shuffle(0).repeat()` above them: the second reads the first's corpus
    alone, continued, its endless read not repeated again by the shared one."""
    shared = phases(DataPhase(mix([named("a", 16), Pipeline(Memory(Indexed(2, 16)), name="b")]), Steps(1)),
                    DataPhase(named("a", 16))).shuffle(0).repeat().batch(2)
    steps = taken(compile(shared, read=read_as, loading=READ).train(DataPartition()), 3)
    assert all(1000 <= record < 1016 for step in steps[1:] for record in step), steps


def test_a_prefix_read_pass_after_pass_is_continued_from_one_run_of_its_passes():
    """What the compile holds of a first phase's places, to continue the second from, takes no more memory
    over ten million records of a prefix's passes than over ten thousand (row 15589: a place apiece). Measured
    past a process's first compile, which reads once what every later one reuses."""
    def held(steps: int) -> int:
        tracemalloc.start()
        try:
            compiled("indexed", (named(records=1000).take(100).repeat().batch(10), steps),
                     (named(records=1000).repeat().batch(10), None))
            return tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()

    held(1_000)
    assert held(1_000_000) < held(1_000) + 2**20


@pytest.mark.parametrize("read_as", ["memory", "indexed"])
def test_a_named_corpus_held_out_in_halves_continues_each_half_in_its_own_places(read_as):
    """A phase continues an equal view of a corpus; another selection, prefix or upstream transform starts
    afresh, and so does the whole after a part held out by tokens, whose records are spans of its documents
    and none of its places."""
    texts = Pipeline(Memory([{"text": np.array([place], np.int32)} for place in range(8)]), name="a")

    def boundary(first, second, *expected) -> None:
        batch = len(expected[0])
        resumed_pass(loader := compiled(read_as, (first.repeat().batch(batch), 1),
                                        (second.repeat().batch(batch), None)), 2, (1,),
                     lambda batch: batch["text"].tolist())
        with contextlib.closing(loader.train(DataPartition())) as stream:
            assert [np.asarray(batch["text"])[:, 0].tolist() for batch in itertools.islice(stream, 2)] == [
                *expected]

    for trained, left in (texts.holdout(records=4), texts.holdout(tokens=0.5)):
        boundary(trained, left, [4, 5], [0, 1])
        boundary(trained, trained, [4, 5], [6, 7])
    boundary(texts.take(4).holdout(tokens=0.5)[0], texts.holdout(tokens=0.5)[0], [2], [4])

    def lengthened(times: int):
        def wide(row):
            text = np.asarray(row["text"])
            return {**row, "text": np.repeat(text, times if int(text[0]) < 2 else 1)}
        return texts.map(wide).holdout(tokens=0.5)[0]

    # A rebuilt closure with the same captured lengths is the same view; another length changes its cut.
    boundary(lengthened(3), lengthened(1), [2], [4])
    boundary(lengthened(3), lengthened(3), [2], [3])

    pairs = Pipeline(Memory([{"text": np.array([2 * at, 2 * at + 1], np.int32)} for at in range(4)]),
                     name="a")
    _, left = pairs.holdout(tokens=0.375)
    loader = compiled(read_as, (left.repeat().batch(1), 2), (pairs.repeat().batch(1), None))
    with contextlib.closing(loader.train(DataPartition())) as stream:
        assert [np.asarray(batch["text"])[0].tolist() for batch in itertools.islice(stream, 4)] == [
            [0, 1], [2], [0, 1], [2, 3]]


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
    """Phases under a batch ramp (`ramped_phases`): the first ends after its steps as the ramp cuts them, not
    after that many batches of four, and the second reads its corpora on from the records the first read, no
    step reading two phases' records (row 5401), on one process or two. Saved after any step, a read resumes
    there exactly, and saved again before a read it is the same place. A restart at a step (`restarted`) reads
    the phase the run stands in again from its start, at the ramp's own steps, the phases after it continuing
    past what it read after the restart (row 17112). A run whose first phase ends before a saved position
    refuses it, and restarts there in its second phase; a ramp over phases of other batches is refused. An
    epoch of the first phase's corpus takes the ramp's steps: eight records two a step, then four a step."""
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
        before = [row for rows, phase in expected[:steps] if phase == finished for row in rows]
        moved = len(before) if reread else 0
        assert ([step for step in again if step[1] != finished]
                == [([row - moved for row in rows], phase) for rows, phase in expected[steps:]
                    if phase != finished])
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
    """A phase of one step, then a last phase of one record read once in batches of four kept short, under a
    batch ramp from two records a step: the last phase's step holds its one record and a repeat marked as
    none, and the read ends there, on one process or two, no step of repeats alone after it."""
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


def pooled(mode: str, directory: Path) -> list[dict]:
    """The report of each of two processes running `phase_device_worker`'s `mode`."""
    return run_pool(mode, directory / "pool", 2, script=Path(phase_device_worker.__file__))


@pytest.mark.parametrize("where", ["devices", "host", "pool"])
def test_phases_ending_in_their_own_device_steps_each_train_through_their_own(tmp_path, where):
    """Three phases of batches of one shape, the first and the last ending in one device step that reads `a`
    and crops `x`, the middle one in a step that reads `b` and keeps `x` whole: each phase trains through its
    own, the step's variables on the devices or the host, or on two processes each placing its share of each
    batch's rows (a field a phase's step reads placed for it alone), as NumPy's steps over the same batches
    do, two steps compiled for the three phases; stopped on either side of the first boundary, the run resumes
    where the run nobody stopped lands."""
    if where == "pool":
        for report in pooled("phase_device_fit", tmp_path):
            assert_trained_by_their_phases(report)
        return
    tracker, stops = RecordingTracker(), phase_device_worker.STOPS if where == "devices" else ()
    assert_trained_by_their_phases(
        phase_device_worker.runs(tmp_path, host=where == "host", stops=stops, tracker=tracker))
    assert len([value for _, value in tracker.artifacts if isinstance(value, StepCompiled)]) == 2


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
    """Resume inside the second phase with its own inputs. Each reader seeks the saved order once."""
    from dew.training.ahead import first_step_batch, later_phases, phase_key, step_batch

    first = Memory({name: phase_device_worker.columns(0)[name] for name in ("x", "a")},
                   identity="first").map(_Holds("a"), identity="holds-a@1").repeat().batch(8)
    second = Memory({name: phase_device_worker.columns(1)[name] for name in ("x", "b")},
                    identity="second").map(_Holds("b"), identity="holds-b@1").repeat().batch(8)
    data = compile(phases(DataPhase(first.map(phase_device_worker.Scaled()), Steps(2)),
                          DataPhase(second.map(phase_device_worker.Shifted()))), read="indexed", loading=READ)

    def run(name: str) -> Trainer:
        return trainer_of(phase_device_worker.Pooled(), tmp_path / name, rate=0.1)

    whole = run("whole").fit(data, steps=5, log_every=100, checkpoint_every=None)
    run("resumed").fit(data, steps=3, log_every=100, checkpoint_every=1)
    seeks = []

    class Observed(PhasedStream):
        def set_state(self, state):
            seeks.append(self)
            super().set_state(state)

    def readers(share):
        return Observed([(lambda *_: data.phases[0].train(share), 16),
                         (lambda *_: data.phases[1].train(share), None)], READ.stop_seconds,
                        batches=(8, 8), steps=(2, None))

    run("resumed").fit(dataclasses.replace(data, train=readers), steps=4, checkpoint_every=None,
                       checkpoint_final=False)
    assert seeks and len(seeks) == len(set(seeks))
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
    and not `b`: placement finds that step's mask by the phase a batch says it was read in, so the first
    phase's batch leaves `b` on the host and the second's, whose step has not compiled, is placed whole
    (`FitRun.placing`), whatever phase the loop stands in."""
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


def test_a_task_beside_the_start_traces_under_its_callers_states():
    """A task run beside the start (`Startup.beside`) runs under its caller's trace states and logical axes,
    so what it traces is what the run traces, by the same keys (row 16720)."""
    from flax import linen as nn

    from dew.training.startup import Startup

    rules = (("batch", "data"),)

    def seen():
        return tuple(nn.get_logical_axis_rules()), jax.config.jax_default_matmul_precision

    with (nn.logical_axis_rules(rules), jax.default_matmul_precision("float32"),
          Startup().beside("probe", seen) as future):
        assert future.result() == (rules, "float32")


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


def test_phases_on_the_committed_token_clock_read_per_share_end_where_a_commit_reaches_them():
    """Phases on the committed-token clock read per share, ended where a commit reaches the first's and the
    second's tokens at once, after the share had read two batches past it (`StepPhases.ending`): the second
    reads nothing, the third reads on, and each draw of the shared corpus is trained once across the boundary,
    whatever each share's own draws; the ended position resumes, saved again before any read or rewound to;
    and it is refused by phases that ended the second at other tokens, where the first's position before the
    end restores under them. A position of no reader's, or a boundary's that states no tokens, is damaged."""
    def planned(**ends):
        return compile(committed_phases(**ends), read="indexed", loading=READ)

    loader, moved, earlier = planned(), planned(second=10**6 + 2), planned(first=10**5, second=10**5 + 1)
    for shares in (1, 2):
        held: list[list[int]] = []
        for index in range(shares):
            share = DataPartition(index, shares)
            with own_streams(loader, share) as stream:
                before, _ = read(loader, 4, stream)
                place = stream.get_state()
                read(loader, 2, stream)  # Read-ahead after the commit is never trained.
            with own_streams(loader, share) as ending:
                ended = ending.ending(ending.ending(place))
                after, _ = read(loader, 20, ending)
            saved = json.loads(ended)[_position.STEP_PHASES]
            assert [saved[name] for name in ("phase", "steps", "ends", "tokens")] == [2, 4, [4, 4],
                                                                                       [10**6, 10**6 + 1]]
            assert saved["version"] == PLAN_VERSION
            # Saved under another version, or before the boundary stated one: its phases' identities, which
            # name none, read alike (row 19680).
            for other in ({**saved, "version": PLAN_VERSION - 1},
                          {name: value for name, value in saved.items() if name != "version"}):
                with own_streams(loader, share) as refusing, pytest.raises(PlanChanged) as refused:
                    refusing.set_state(json.dumps({_position.STEP_PHASES: other}).encode())
                assert refused.value.differs == ("version",)
            assert {phase for _, phase in before} == {Phase(0)}
            assert {phase for _, phase in after} == {Phase(2)}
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
            with own_streams(moved, share) as changed, pytest.raises(PlanChanged):
                changed.set_state(ended)
            with own_streams(earlier, share) as before_its_end:
                before_its_end.set_state(place)
            inside, untokened = json.loads(place), json.loads(ended)
            inside[_position.STEP_PHASES]["position"] = None
            del untokened[_position.STEP_PHASES]["tokens"]
            for damage in (inside, untokened):
                with own_streams(loader, share) as damaged, pytest.raises(_position.MalformedPosition):
                    damaged.set_state(json.dumps(damage).encode())
        trained = sorted(itertools.chain(*held))
        assert len(trained) == len(set(trained))
        if shares == 1:
            assert trained == KEPT[:len(trained)]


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


@pytest.mark.parametrize("run", ["alone", "two steps an update", "pool"])
def test_phases_on_the_committed_token_clock_read_per_share_train_as_phases_switching_where_commits_did(
        tmp_path, run):
    """One update crosses both token boundaries: stopped around it and resumed, the run lands where the
    uninterrupted one does and where phases switching at that step do, also where each update spans two steps,
    and on two processes whose shares draw apart, each ending its phases at the pool's commit."""
    reports = (pooled("token_phase_fit", tmp_path) if run == "pool" else
               [phase_device_worker.token_runs(tmp_path, 1 if run == "alone" else 2)])
    for report in reports:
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


@pytest.mark.parametrize("pool", [False, True], ids=["alone", "pool"])
def test_a_run_of_phases_read_per_share_makes_a_phases_reader_where_it_enters_it(tmp_path, pool):
    """Where phases read each on its own stream end and what they read are their loaders' statements
    (`Loader.stated`), so a run of two steps makes no later phase's reader, and one that enters the second
    makes its reader once there, saving every two steps (`phase_device_worker.lazy_runs`). A pool agrees what
    every phase reads off the statements, and refuses phases whose third reads another corpus on each process
    at the start, none of their later phases' readers made."""
    for report in pooled("lazy_phase_fit", tmp_path) if pool else [phase_device_worker.lazy_runs(tmp_path)]:
        assert ("refused" in report) == pool
        assert_made_where_entered(report)


def test_a_phases_loader_states_what_its_opened_read_states(tmp_path):
    """Each phase's loader states, before its reader is made, what that reader states once made
    (`Loader.stated`): its identity and where it ends, read per share and in one global order, ending and
    endless, through a host step, on one share and on each of two."""
    from dew.data.dataset import stream_ends, stream_identity

    records = {"x": np.arange(64.0)}
    loaders = [*compiled("indexed", *shared_entries()).phases,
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
    """Two processes reading a phase per share, a second in one global order, and a third continuing the
    first's corpus from each share's own draws: a position saved inside the second holds each share's draws
    apart, so each share resumes its own through the third phase, and a share of one process is refused it as
    another topology's (`phase_positions_worker`)."""
    import phase_positions_worker

    reports = run_pool("mixed_order_positions", tmp_path / "pool", 2,
                       script=Path(phase_positions_worker.__file__))
    assert reports[0]["whole"][-1][1] == 2 and reports[0]["whole"] != reports[1]["whole"]
    for report in reports:
        assert "refused" not in report, report.get("refused")
        assert report["head"] + report["rest"] == report["whole"]
        assert report["one process"] == ["topology"]


@pytest.mark.parametrize("elastic", [False, True], ids=["per share", "elastic"])
def test_phases_on_the_token_clock_saved_at_a_boundary_resume_on_another_process_count_where_elastic(
        tmp_path, elastic):
    """Two processes' phases on the committed-token clock, saved where a commit ended the first and the
    second: each process's share resumes its own, and a share of one process reads on in the third phase where
    every phase read elastically, and is refused it as another topology's where the first was read per
    share."""
    import phase_positions_worker

    mode = "elastic_boundary_positions" if elastic else "boundary_positions"
    for report in run_pool(mode, tmp_path / "pool", 2, script=Path(phase_positions_worker.__file__)):
        assert report["own"]
        assert report["one process"] == ([2, 2] if elastic else ["topology"])


def test_a_boundary_rewound_on_a_stream_that_read_past_it_keeps_its_own_process_count():
    """A phase read per share, then one in one global order, ended after three steps on the committed-token
    clock: the boundary's position is its share's (`dew._position.translates`); rewound to it on the stream
    that read a batch of the global phase, and saved again before any read, it is the same position."""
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
    assert json.loads(resaved) == json.loads(boundary) and not _position.translates(resaved)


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
def test_a_window_a_rejection_emptied_still_closes_where_a_ramped_phase_begins(second):
    """Two phases of one batch under a batch ramp, the second beginning at step 2 while the ramp still reads
    eight rows, through other device steps or the first's own: a rejected step 0 leaves step 1 alone in its
    window, which still closes there (`Accumulation.spanned`), an update of its own, so the second phase
    begins where an update ends: steps 2 and 3 make the next update and 4 and 5, of sixteen rows, the third,
    none pooling two phases' microbatches."""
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

    # Through step 2, one update: step 1's, alone in the window the rejection emptied.
    assert int(trainer().fit(data(), steps=3, log_every=100).updates) == 1
    state = trainer().fit(data(), steps=6, log_every=100)
    assert (int(state.step), int(state.updates)) == (6, 3)


def test_each_later_phase_planned_off_the_loop_is_the_step_its_boundary_takes_whatever_its_rows():
    """Three phases on one process, the second and the third through one step object at eight rows and then
    sixteen: each later phase's step is planned on a thread of its own, over the run's first batch laid out at
    its rows, by its own key (`LaterPlans`, `phase_key`), and each boundary takes the executable planned for
    it, the loop's thread compiling none of those programs once the planning began, the planning thread joined
    as the fit returns (row 5400)."""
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


def test_a_later_phases_plan_that_failed_off_the_loop_raises_its_failure_at_its_boundary():
    """A later phase's plan that failed on its planning thread raises its own failure at the boundary that
    takes its step (`LaterPlans.waited`); a failure keyed to another step is no boundary's, which plans its
    own."""
    import concurrent.futures

    from dew.training.ahead import LaterPlans

    def later(planned) -> LaterPlans:
        future: concurrent.futures.Future = concurrent.futures.Future()
        future.set_result(planned)
        return LaterPlans({1: future}, threading.Event(), concurrent.futures.ThreadPoolExecutor(1))

    failure = RuntimeError("the phase's own failure")
    failed = later(("its key", failure))
    with pytest.raises(RuntimeError) as raised:
        failed.waited(1, "its key")
    assert raised.value is failure
    failed.stopped()
    guessed = later((None, KeyError("a field the phase alone supplies")))
    assert guessed.waited(1, "its key") is None
    guessed.stopped()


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
    """Two phases, the second waiting on a gate the test holds, in its iterator or in a host step over records
    in memory: a run that ends before it runs no reader, source or step of it, its step planned off the loop
    over the first batch laid out at its rows (`laid_like`), so the run returns, leaving no planning
    thread."""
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


@pytest.mark.parametrize("damage", ["unbased", "null", "unmapped"])
def test_a_checkpoints_damaged_phases_position_is_refused_on_another_share_count(damage):
    """A phases' position whose reader's position is no base64, whose envelope holds nothing, or whose stream
    position is JSON of no mapping, in a checkpoint's position table read on another process count, is refused
    as damage (`ValueError`), as the phases' own restore refuses it, never taken for a change of topology
    (`PlanChanged`), which a relaxed resume starts the data again past (rows 17501, 17543)."""
    from saved_positions_support import SAVED

    from dew.checkpoints._step_records import read_position

    loader, steps = SAVED["step_phases"]
    with contextlib.closing(loader().train(DataPartition())) as written:
        for _ in range(steps):
            next(written)
        held = json.loads(written.get_state())
    if damage == "unbased":
        held[_position.STEP_PHASES]["position"] = "AAAA!AAAA"
    elif damage == "unmapped":
        held[_position.STEP_PHASES].update(encoded=False, position=base64.b64encode(b"[]").decode())
    else:
        held[_position.STEP_PHASES] = None
    saved = json.dumps(held).encode()
    table = {"rows": np.frombuffer(saved, np.uint8)[None], "lengths": np.asarray([len(saved)]),
             "shares": np.asarray([[0, 1]])}
    with pytest.raises(ValueError) as refused:
        read_position(table, "a checkpoint", DataPartition(0, 2))
    assert not isinstance(refused.value, PlanChanged)
