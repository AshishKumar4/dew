"""A fit's Python heap: the collection that walks what a start made runs where the step is compiled, never
inside the loop (row 6739)."""

import gc
import sys

import pytest
from affine_run import dataset
from recording import RecordingTracker
from test_trainer import make_trainer

from dew.telemetry.records import StepCompiled
from dew.training import Observe

pytestmark = pytest.mark.usefixtures("interpreters_collector")


class Reported(RecordingTracker):
    """A tracker noting, in `events`, each step's report as compiled."""

    def __init__(self) -> None:
        super().__init__()
        self.events: list[tuple[str, int]] = []

    def artifact(self, value, step):
        if isinstance(value, StepCompiled):
            self.events.append(("compiled", step))
        super().artifact(value, step)


def _fit_events(trainer, tracker: Reported, steps: int) -> list[tuple[str, int]]:
    """A fit's own events, in order: each collection as the collector starts it (`gc.callbacks`), with its
    generation, the step's report as compiled, and each step."""
    tracker.events = events = []

    def collecting(phase, info):
        if phase == "start":
            events.append(("collection", info["generation"]))

    gc.callbacks.append(collecting)
    try:
        trainer.fit(dataset(), steps=steps, log_every=1,
                    observe=Observe(1, lambda state: events.append(("step", 0))))
    finally:
        gc.callbacks.remove(collecting)
    return events


def pending() -> list[list[int]]:
    """Objects made pending, more than a quarter of the heap the last full collection left, which the
    collector is kept from collecting while they are made: a fit after them meets what a start's compiles
    make, whatever this process held before (row 8771: a fit whose step the shared XLA cache served made
    too few for its start to collect in a task beside other tests' heaps)."""
    gc.collect()
    gc.disable()
    try:
        return [[index] for index in range(sys.getallocatedblocks() // 2)]
    finally:
        gc.enable()


def test_no_full_collection_runs_among_a_fits_steps_and_a_held_steps_fit_forces_none():
    """No full collection runs among a fit's steps (row 6739: one walking what the start made ran inside a 4B
    fit's loop, 0.75 to 0.9 s): a fresh trainer's first fit, its heap grown by more than a quarter since the
    last full collection (`pending`, as a start's compiles grow it), collects before its step is reported
    compiled. A second fit of the same trainer, whose step the process holds and whose heap grew little,
    forces none, and none of the collector's own runs among its steps either; one after objects made between
    fits collects them before its steps, not among them, the collector enabled throughout (rows 8511, 8545:
    the growth read against the last full collection, a plan's compile and an earlier fit's counted)."""
    tracker = Reported()
    trainer = make_trainer(tracker=tracker)
    made = pending()
    first = _fit_events(trainer, tracker, 12)
    del made
    compiled = first.index(("compiled", 0))
    steps = [index for index, event in enumerate(first) if event[0] == "step"]
    assert len(steps) == 12 and steps[0] > compiled
    assert ("collection", 2) in first[:compiled], first[:compiled]
    assert ("collection", 2) not in first[compiled:], first[compiled:]
    again = _fit_events(trainer, tracker, 3)
    assert ("collection", 2) not in again, again
    made = pending()
    grown = _fit_events(trainer, tracker, 3)
    first_step = grown.index(("step", 0))
    assert ("collection", 2) in grown[:first_step], grown
    assert ("collection", 2) not in grown[first_step:], grown
    del made


def test_a_compile_mid_fit_collects_before_the_steps_after_it():
    """A ramped fit compiles its step again where its ramp's full batch begins: objects made among the first
    stage's steps, more than a quarter of the heap the last full collection left, are collected at that
    compile, before the steps after it, none of the collector's own full collections among those either
    (row 8760: only a fit's first compile collected, so they waited for the collector among the steps)."""
    import numpy as np

    from dew.data import Loading, Memory
    from dew.data.compile import compile
    from dew.data.dataset import Ramp
    from dew.data.pipeline import Pipeline
    from dew.data.ramp import ramped

    rng = np.random.default_rng(0)
    x = rng.normal(size=(128, 3)).astype(np.float32)
    # Its rows a multiple of the devices' at every stage: eight, then sixteen.
    loader = ramped(compile(Pipeline(Memory({"x": x, "y": 2 * x[:, :2]})).repeat().batch(16),
                            loading=Loading(workers=0)), Ramp(start=8, increment=8, samples=16))
    tracker = Reported()
    trainer = make_trainer(tracker=tracker)
    tracker.events = events = []
    made: list[list[int]] = []

    def stepped(state):
        events.append(("step", 0))
        if not made:
            made.extend(pending())

    def collecting(phase, info):
        if phase == "start":
            events.append(("collection", info["generation"]))

    gc.callbacks.append(collecting)
    try:
        trainer.fit(loader, steps=4, log_every=1, observe=Observe(1, stepped))
    finally:
        gc.callbacks.remove(collecting)
    compiled = [index for index, event in enumerate(events) if event[0] == "compiled"]
    assert len(compiled) == 2, events
    first_step = events.index(("step", 0))
    assert ("collection", 2) in events[first_step:compiled[1]], events
    assert ("collection", 2) not in events[compiled[1]:], events


def test_a_held_start_ends_at_its_first_fits_steps_which_collect_as_the_process_did():
    """Within a process's held start (`_heap.starting`) the collector's youngest threshold is raised, and a
    fit's steps run under the thresholds the process came with, as does what follows; without one a fit
    raises none. A start within another ends its own hold alone."""
    from dew._heap import starting

    came = gc.get_threshold()

    def at_the_steps() -> tuple[int, int, int]:
        seen: list[tuple[int, int, int]] = []
        make_trainer().fit(dataset(), steps=2, log_every=1, observe=Observe(
            1, lambda state: seen.append(gc.get_threshold())))
        assert len(seen) == 2 and seen[0] == seen[1]
        return seen[0]

    assert at_the_steps() == came

    def refused() -> None:
        raise LookupError

    def held_start() -> None:
        held = gc.get_threshold()
        assert held[0] > came[0] and held[1:] == came[1:]
        with pytest.raises(LookupError):
            starting(refused)
        assert gc.get_threshold() == held
        assert at_the_steps() == came

    starting(held_start)
    assert gc.get_threshold() == came


@pytest.mark.parametrize("within", [False, True], ids=["the process came with", "set within the start"])
@pytest.mark.parametrize("own", [
    pytest.param((701, None, None), id="a youngest"), pytest.param((None, 21, 9), id="older ones"),
    pytest.param((0, None, None), id="no collector"),
    pytest.param((90_000, None, None), id="a higher youngest")])
def test_the_thresholds_a_program_chose_outlast_a_held_start(own, within):
    """What a program chose of the collector's thresholds, before its start is held (`_heap.starting`) or
    within it, one generation's or all, are its thresholds once the start ends, the others as they were; and a
    held start lowers no youngest one, nor turns on a collector the program turned off."""
    from dew._heap import started, starting

    came = gc.get_threshold()

    def chosen() -> None:
        # As a program sets some of them: the others as it reads them, a held start's raised one among them.
        gc.set_threshold(*(now if mine is None else mine
                           for mine, now in zip(own, gc.get_threshold(), strict=True)))

    expected = tuple(was if mine is None else mine for mine, was in zip(own, came, strict=True))

    def held_start() -> None:
        if within:
            chosen()
        elif own[0] in (0, 90_000):
            assert gc.get_threshold() == expected
        started()
        assert gc.get_threshold() == expected

    try:
        if not within:
            chosen()
        starting(held_start)
        assert gc.get_threshold() == expected
    finally:
        gc.set_threshold(*came)


@pytest.mark.parametrize("trains", [True, False], ids=["train", "lower"])
def test_a_dew_command_that_trains_loads_its_run_in_a_held_start_and_no_other_does(
        trains, tmp_path, monkeypatch):
    """`dew train` as a process of its own (`main.command`) loads its run's file with the collector's youngest
    threshold raised, and puts back the process's as it ends, on an error too. A command that trains nothing
    leaves the collector alone, and so does `main` called in a program's own process."""
    from dew._cli.main import command, main

    came, told = gc.get_threshold(), tmp_path / "told"
    # A name of each case's own: a process loads one run file of a name.
    run = tmp_path / f"held_start_{'trains' if trains else 'lowers'}.py"
    run.write_text("import gc\nfrom pathlib import Path\n\n"
                   f"Path({str(told)!r}).write_text(str(gc.get_threshold()[0]))\nraise SystemExit(7)\n")
    stated = ["train", str(run)] if trains else ["lower", str(run), "target:check", "--target.generation",
                                                 "sm80"]
    with pytest.raises(SystemExit) as ended:
        main(stated)
    assert ended.value.code == 7 and int(told.read_text()) == came[0]
    monkeypatch.setattr(sys, "argv", ["dew", *stated])
    with pytest.raises(SystemExit) as ended:
        command()
    assert ended.value.code == 7 and (int(told.read_text()) > came[0]) == trains
    assert gc.get_threshold() == came


def test_an_interrupt_anywhere_in_a_held_start_leaves_the_collector_and_its_guard_as_they_were():
    """A process's start held (`_heap.starting`), the threshold raised, ended early as its fit's steps begin
    (`started`), within it a plan search's own hold (`held_objects`): an interrupt landing at each point of
    the module's code in turn, entering, ending early or leaving, leaves the guard free, no hold counted open
    or listed and the threshold the process had (row 21557: from Python 3.14 one landing as the guard's
    `with` took it left it taken for ever, or one landing as a block's exit began left the count raised and
    the threshold never restored)."""
    import inspect
    import itertools

    from process_support import interrupted_at

    from dew import _heap

    code = [each for each in vars(_heap).values()
            if inspect.isfunction(each) and each.__module__ == _heap.__name__]
    code += [_heap._Start.__init__, _heap._Start.close]

    def search_then_steps() -> None:
        _heap.held_objects(lambda: None)
        _heap.started()

    before = gc.get_threshold()
    for landing in itertools.count():
        interrupted = interrupted_at(landing, code, _heap.starting, search_then_steps)
        assert not _heap._HELD_GUARD.locked() and _heap._HELD == 0 and not _heap._STARTS, landing
        assert gc.get_threshold() == before, (landing, gc.get_threshold(), before)
        if not interrupted:
            break
