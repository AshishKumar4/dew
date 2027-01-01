"""Phases on the step clock over reads cut per share (row 5480(a)): a decision run's rows are batched by their
token budget after steps that drop the rows that do not fit, so its order is each share's own, and its phases
read each its own stream (`dew.data.dataset.StepPhases`), opened at the step the phase before it ends, its
position saved and resumed as its own; every batch says the phase it was read in (`dew.batch.PHASE`)."""

import contextlib
import dataclasses
import functools
import itertools
import threading
from collections.abc import Iterator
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
from resumed_support import resumed_as_read, resumed_pass
from saved_steps import Tokens
from test_data_mixtures import READ, assert_same, parameters, trainer_of

from dew import _position
from dew.batch import PHASE, VALID_ROWS
from dew.data import Memory, Phase as DataPhase, Steps, Tokens as Committed, concat, from_grain, mix, phases
from dew.data.compile import compile
from dew.data.dataset import DataPartition, Loader, PhasedStream, StepPhases
from dew.data.pipeline import DeviceStep, Pipeline
from dew.data.plan import PlanChanged
from dew.mesh import LayoutRefused
from dew.objectives.base import Aux, Objective
from dew.telemetry.records import StepCompiled
from dew.training import Checkpoints, Layout, Trainer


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


SHARED_ROWS = 192

SHARED = member(1, rows=SHARED_ROWS)
"""The corpus phases share: its ids in its order, those that fit (`KEPT`)."""

KEPT = [1000 + index for index in range(SHARED_ROWS) if (3 + index % 11) % 5 != 0]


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


def unnamed_grain(first: int):
    """An unnamed Grain corpus of 48 rows, their ids `first` on, alike another in every stated field."""
    held = [{"id": np.int32(first + index), "length": np.int32(4)} for index in range(48)]
    return from_grain(pygrain.MapDataset.source(held)).map(Tokens()).repeat().batch(tokens=64)


def reused_unnamed_phases(appended: bool = False):
    """Three phases on the step clock, the first and the last reading one unnamed Grain corpus (ids 1000 on),
    the middle another corpus: the first to step 2, the middle to step 4; `appended`, the third to step 6 and
    a fourth reading another unnamed corpus alike in every stated field (ids 3000 on)."""
    reused = unnamed_grain(1000)
    head = (DataPhase(reused, Steps(2)), DataPhase(source(2, 64), Steps(4)))
    if not appended:
        return phases(*head, DataPhase(reused))
    return phases(*head, DataPhase(reused, Steps(6)), DataPhase(unnamed_grain(3000)))


POSITIONS = Path(__file__).with_name("fixtures") / "positions"
"""Positions saved by `tools/positions_saved_by_main.py` of the chains
`saved_positions_support` builds, and of `reused_unnamed_phases` at step 3."""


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
                                   "bounded_mixture_held", "conditioned_phases", "conditioned_mixture"])
def test_a_position_main_saved_resumes_as_it_was_read(saved):
    """A saved position of phases on their own streams, in the first or past it, or of a
    bounded mixture read while its layout or its held shuffle holds counts, reads on as a read of the same
    chain does, as do phases and a mix whose steps depend on a condition encoder. An earlier format
    is refused by its version before the reader tries to compare its phase digests."""
    from saved_positions_support import SAVED

    loader, steps = SAVED[saved]
    position = (POSITIONS / "v20" / f"{saved}.position").read_bytes()
    stopped, restored = resumed_as_read(loader, steps, position, _ids, 8)
    assert restored == stopped and stopped
    if saved != "step_phases_later":
        return
    previous = (POSITIONS / "main-3113005df" / f"{saved}.position").read_bytes()
    with own_streams(loader(), DataPartition()) as stream, pytest.raises(PlanChanged) as refused:
        stream.set_state(previous)
    assert refused.value.differs == ("version",)


# --- a corpus continued in one global order -------------------------------------------------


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


@dataclasses.dataclass(frozen=True, eq=False)
class _Lifted(DeviceStep):
    """A device step: `x` shifted by `c`, which one phase alone holds."""

    def __call__(self, batch):
        return {**batch, "x": batch["x"] + batch["c"][:, None, None]}


def test_later_phases_take_the_steps_planned_off_the_loop_and_resume_as_read(tmp_path):
    """Three phases, each through its own device step: the second reads another field at twice the rows, the
    third a field no batch before it holds. The second's step is planned and compiled on a thread of its own
    and its boundary takes that executable (`LaterPlans`, row 5400); the third, which no earlier batch can be
    laid out as, compiles once at its boundary; the thread is joined as the fit returns. Stopped inside the
    second phase and resumed, the run lands where the whole one does, each reader seeking once. Compiled
    ahead, a later phase's step is its own reader's batch's: the third's, which holds neither field of the
    phases before it, compiles and steps over what it delivers (row 19838)."""
    from dew.training.ahead import first_step_batch, later_phases, phase_key, step_batch

    heard: list[tuple[bool, str | None]] = []
    seeks: list[PhasedStream] = []

    def compiled(event: str, seconds: float, **fields) -> None:
        if event == "/jax/core/compile/backend_compile_duration":
            heard.append((threading.current_thread().name.startswith("dew-later-phases"),
                          fields.get("fun_name")))

    def chain(tag: int, step: DeviceStep, rows: int, *fields: str) -> Pipeline:
        held = phase_device_worker.columns(tag, 64, tag)
        columns = {name: held["b" if name == "c" else name] for name in ("x", *fields)}
        rows_held = Memory(columns, identity=f"corpus{tag}").map(_Holds(fields[-1]), identity=f"holds{tag}@1")
        return rows_held.repeat().batch(rows).map(step)

    data = compile(phases(DataPhase(chain(0, phase_device_worker.Scaled(), 8, "a", "b"), Steps(2)),
                          DataPhase(chain(1, phase_device_worker.Shifted(), 16, "a", "b"), Steps(4)),
                          DataPhase(chain(2, _Lifted(), 8, "c"))), read="indexed", loading=READ)

    def run(name: str) -> Trainer:
        return Trainer(phase_device_worker.Pooled(), optax.sgd(0.125), key=jax.random.key(0),
                       checkpoints=Checkpoints(str(tmp_path / name)),
                       layout=Layout(min_shard=1, tolerance=1.0))

    jax.monitoring.register_event_duration_secs_listener(compiled)
    try:
        whole = run("whole").fit(data, steps=6, log_every=100, checkpoint_every=None)
    finally:
        jax.monitoring.unregister_event_duration_listener(compiled)
    assert not [thread for thread in threading.enumerate() if thread.name.startswith("dew-later-phases")]
    planned = {name for off, name in heard if off}
    assert planned, "the second phase's step is planned off the loop"
    began = [off for off, _ in heard].index(True)
    again = [name for off, name in heard[began:] if not off and name in planned]
    assert len(again) == 1, again

    class Sought(PhasedStream):
        def set_state(self, state):
            seeks.append(self)
            super().set_state(state)

    def readers(share):
        return Sought([(functools.partial(lambda phase, *_: phase.train(share), phase), end)
                       for phase, end in zip(data.phases, (16, 48, None), strict=True)], READ.stop_seconds,
                      batches=(8, 16, 8), steps=(2, 4, None))

    run("resumed").fit(data, steps=3, log_every=100, checkpoint_every=1)
    resumed = run("resumed").fit(dataclasses.replace(data, train=readers), steps=6, log_every=100,
                                 checkpoint_every=None)
    assert seeks and len(seeks) == len({id(stream) for stream in seeks})
    assert (int(whole.step), int(resumed.step)) == (6, 6)
    assert_same(parameters(whole), parameters(resumed), "resumed inside the second phase")

    ahead, share = run("ahead"), DataPartition()
    first = phase_key(ahead, share, first_step_batch(ahead, data, 6))[0]
    later = {phase: batch for phase, _, batch in later_phases(ahead, data, share, 0, first)}
    assert sorted(later) == [1, 2] and "c" in later[2] and not {"a", "b"} & later[2].keys(), later
    state, _, _ = ahead.place()
    ahead.phase_passes.at(later[2])
    stepped = step_batch(ahead, later[2], share)
    assert np.isfinite(float(ahead.compile(state, stepped)(state, stepped)[1]))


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
