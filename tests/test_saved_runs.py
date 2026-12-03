"""Runs saved by earlier mains, read at this one (row 2282).

The corpus (tests/fixtures/saved_runs, written by tools/saved_runs_reference.py) holds, for each main that
recorded it, a saved run of each run kind (`saved_run_kinds.SAVED_KINDS`): its run.json and its last
checkpoint, a recording that is committed or pinned in the fetched store (`reference_error.recording`), and
the inputs its runs read that the repo has since changed (`INPUTS`), read as they were (`checkout_of`).
This main reads each as a user's process would: the record rebuilds its run (`RunConfig.load`), the
checkpoint's inference declaration pins (`SavedRun.pinned`) where its objective declares a saved task,
which loads it (`from_run`) and answers one request, and the run resumes from its checkpoint for one step
more. Its data is the kind's own, written here, since a record names its data where the run that wrote it
read them. What a run serialized, recorded beside it where its main recorded it (`evidence`: its
parameters' and compute dtypes, its loss scale, the examples it consumed and its step's rung), is what
this main reads back: the record's compute, and the resumed run's parameters, scale, clock and rung."""

import dataclasses
import io
import itertools
import json
import tarfile
from collections.abc import Callable
from pathlib import Path

import jax
import pytest
from model_support import attending
from process_support import assert_exits_cleanly
from reference_error import recording
from saved_run_kinds import SAVED_KINDS, answered
from witnessed import witnessed

from dew.checkpoints import ONE_ITEM, Checkpoints
from dew.config import RunConfig
from dew.data.plan import PLAN_VERSIONS
from dew.inference.tasks import SavedRun
from dew.interop.release import computed_in
from dew.registry import objectives

CORPUS = Path(__file__).with_name("fixtures") / "saved_runs"
SAVED = [(recorded.name, kind) for recorded in sorted(CORPUS.iterdir()) if recorded.is_dir()
         for kind in json.loads((recorded / "source.json").read_text())["kinds"]]
"""Each saved run: the main that recorded it, by its abbreviated commit, and its kind."""


def saved(*ids: str) -> list:
    """The saved runs `ids` names, each one that went red in CI (Nov 6 to Dec 3; `witnessed`)."""
    return witnessed([pytest.param(recorded, kind, id=f"{recorded}-{kind}") for recorded, kind in SAVED], ids)


RESUMED = saved("0b4eb412be35-decision-lettered-context", "495ef4e0eacb-decision", "7fb2637f6b36-decision",
                "cfe46a741b15-decision-lettered", "f1f9eecff06a-decision-segments")
"""Of the event in which every saved decision run's resume went red at once, one run of each decision kind
and each main that saved one."""


def computes_in(task) -> str:
    """The dtype a loaded task's model states it computes in (`dew.nn.protocols.ComputesIn`), by name, or
    where it states none its parameters' (`dew.interop.release.computed_in`)."""
    return computed_in(None, task.model, task.variables)


def evidence(recorded: str, kind: str) -> dict | None:
    """What `kind`'s run the main `recorded` saved serialized (`saved_runs_reference.evidence`), None
    where that main's generation records none: one recorded before it stated an evidence version
    (`source.json`'s `evidence`). A generation that states one holds every kind's."""
    source = json.loads((CORPUS / recorded / "source.json").read_text())
    if "evidence" not in source:
        return None
    return json.loads((CORPUS / recorded / f"{kind}.evidence.json").read_text())


def resumed_by_its_format(run: Path, objective, resume: Callable[[], object]) -> bool:
    """Whether `run`'s last checkpoint is of a format this Dew resumes, the current one or the one before it,
    `resume` run on it then; else, a step that holds its whole state as one item (`dew.checkpoints.ONE_ITEM`)
    as an older Dew wrote it, or a decision backbone's projections packed as one before ledger 2299's fix
    stored them (`laid_out_otherwise`, of `objective`'s model), `resume` refused, naming it."""
    with Checkpoints(str(run)) as checkpoints:
        whole = (Path(checkpoints.path(checkpoints.latest)) / ONE_ITEM).is_dir()
    if whole or laid_out_otherwise(run, objective):
        with pytest.raises(ValueError):
            resume()
        return False
    resume()
    return True


def resumes_one_step(run: Path, last: int, built, kind: str) -> None:
    """`built`, `run`'s run built again, prepared and trained relaxed, the default: refused before a step
    where this Dew reads none of its checkpoint's format (`resumed_by_its_format`), else its fit started at
    `last`, from that step's checkpoint, whatever data plan it was saved under."""
    prepared = built.prepare()
    if not resumed_by_its_format(run, prepared.objective, lambda: prepared.train(kind)):
        return
    records = [json.loads(line) for line in (run / "tracking" / "records.jsonl").read_text().splitlines()]
    started = [row["value"] for row in records if row["type"] == "FitStarted"][-1]
    assert (started["start_step"], started["resumed_from"] is not None) == (last, True)


def archived(recorded: str, kind: str) -> tarfile.TarFile:
    """The archive of `kind`'s run the main `recorded` saved (`tools/saved_runs_reference.py`)."""
    stored = recording(f"tests/fixtures/saved_runs/{recorded}/{kind}.npz")["run"]
    return tarfile.open(fileobj=io.BytesIO(stored.tobytes()), mode="r:xz")


INPUTS = "inputs"
"""A generation's directory of the inputs its runs read that the repo has since changed, each at its path
in the checkout (the Gemma 3 fixture's tokenizer, which the repair of its mask token's row changed after
8a7909b0f068 trained over it): what was saved with a run, as it read them, is part of its record."""


def checkout_of(tmp_path: Path, recorded: str) -> Path:
    """The checkout as the main `recorded` read its runs' sources: this one, where its generation keeps no
    inputs of its own (`INPUTS`); else a mirror of it under `tmp_path`, every entry the checkout's own but
    those inputs, each its generation's copy. A record names a source by its path in the repo, which a
    run reads from the checkout's root."""
    root = Path(__file__).resolve().parents[1]
    kept = CORPUS / recorded / INPUTS
    if not kept.is_dir():
        return root
    mirror = tmp_path / "checkout"
    if mirror.is_dir():
        return mirror

    def opened(directory: Path, original: Path) -> None:
        # A directory of the mirror whose every entry is the checkout's, to replace one at a time.
        directory.mkdir()
        for entry in original.iterdir():
            (directory / entry.name).symlink_to(entry)

    opened(mirror, root)
    for given in sorted(path for path in kept.rglob("*") if path.is_file()):
        place = given.relative_to(kept)
        here, there = mirror, root
        for part in place.parts[:-1]:
            here, there = here / part, there / part
            if here.is_symlink():
                here.unlink()
                opened(here, there)
        (here / place.name).unlink(missing_ok=True)
        (here / place.name).write_bytes(given.read_bytes())
    return mirror


def laid_out_otherwise(run: Path, objective) -> bool:
    """Whether `run`'s last checkpoint holds a decision backbone's projections packed, as a run trained from
    a loaded task stored them before ledger 2299's fix: a group the backbone declares
    (`dew.nn.projections.declared_groups`) stored as its packed leaf in place of its members. A
    resume refuses such a checkpoint (Dew continues no earlier Dew's layout); the run's weights still load
    (`Decide.from_run`)."""
    from dew.batch import part, thaw
    from dew.decision.objective import DecisionObjective
    from dew.nn.projections import declared_groups

    if not isinstance(objective, DecisionObjective):
        return False
    with Checkpoints(str(run)) as checkpoints:
        stored = checkpoints.stored()["variables"]["params"]["backbone"]
    today = part(thaw(jax.eval_shape(objective.init, jax.random.key(0))), "backbone")

    def held(tree, path):
        for key in path:
            if key not in tree:
                return False
            tree = tree[key]
        return True

    return any(held(stored, (*group.path, group.packed)) and not held(stored, (*group.path, group.members[0]))
               for group in declared_groups(objective.model.backbone, today))


def extracted(tmp_path: Path, recorded: str, kind: str) -> Path:
    """The run directory of `kind`'s saved run, unpacked under `tmp_path`."""
    with archived(recorded, kind) as packed:
        packed.extractall(tmp_path / "runs", filter="data")
    return tmp_path / "runs" / kind


@pytest.mark.shared_setup("saved_run", by=r"[0-9a-f]{12}-[a-z0-9-]+?(?=-(?:None|another)-|$)")
@pytest.mark.parametrize(("recorded", "kind"), saved("26f9931ecb11-masked-diffusion"))
def test_a_run_an_earlier_main_saved_loads_and_answers(tmp_path, monkeypatch, recorded, kind):
    """A kind's run saved at an earlier main rebuilds from its record, in the compute it recorded, and,
    where its objective declared a saved task then and the run recorded that declaration, pins its last
    checkpoint and loads as that task, which answers a request. A run whose objective declared none at its
    main recorded none (the corpus's JEPA runs, saved before a JEPA encoder had a release: row 4313,
    `dew.inference.models.SavedModel`), so pinning it is refused; resuming it saves a step that declares
    one (`test_a_run_an_earlier_main_saved_resumes_from_its_checkpoint`)."""
    run = extracted(tmp_path, recorded, kind)
    monkeypatch.chdir(checkout_of(tmp_path, recorded))
    recorded_run = RunConfig.load(str(run))
    seen = evidence(recorded, kind)
    task = objectives[recorded_run.objective.name].saved_task
    with Checkpoints(str(run)) as checkpoints:
        last = checkpoints.latest
        declared = checkpoints.artifact(last) is not None
    if seen is not None:
        assert recorded_run.compute_dtype() == seen["compute"]
    if declared:
        saved = SavedRun.pinned(str(run))
        assert saved.step == last
        loaded = task.from_run(str(run))
        # The task loaded computes in the dtype its run did, as its model and numerics state it.
        assert computes_in(loaded) == recorded_run.compute_dtype()
        answered(loaded)
    else:
        with pytest.raises(ValueError):
            SavedRun.pinned(str(run))


@pytest.mark.shared_setup("saved_run", by=r"[0-9a-f]{12}-[a-z0-9-]+?(?=-(?:None|another)-|$)")
@pytest.mark.parametrize(("recorded", "kind"), saved("f1f9eecff06a-multimodal",
                                                     "26f9931ecb11-masked-diffusion"))
def test_a_run_an_earlier_main_saved_exports_and_loads_back_answering_as_its_run(tmp_path, recorded, kind):
    """A kind's run saved at an earlier main, exported by `dew export` where its checkpoint declared its task,
    loads back through `dew.pipeline` as the task its run loads (`from_run`) and answers one request as that
    task does, leaf for leaf (MF01). A run that declared none (the corpus's JEPA runs, saved before a JEPA
    encoder had a release) is refused by the export, as `SavedRun.pinned` refuses it."""
    from option_witness import answered_alike, answers

    from dew._cli.main import main
    from dew.inference.loading import pipeline

    run = extracted(tmp_path, recorded, kind)
    task = objectives[RunConfig.load(str(run)).objective.name].saved_task
    with Checkpoints(str(run)) as checkpoints:
        declared = checkpoints.artifact(checkpoints.latest) is not None
    release = tmp_path / "release"
    if not declared:
        with pytest.raises(ValueError):
            main(["export", str(run), str(release)])
        return
    assert main(["export", str(run), str(release)]) == 0
    assert answered_alike(answers(pipeline(str(release))), answers(task.from_run(str(run))))


def rebuilt(tmp_path: Path, monkeypatch, recorded: str, kind: str, **stated) -> tuple[Path, int, object]:
    """`kind`'s saved run of `recorded` unpacked, its last step, and the run that made it built again, as
    `dew train` builds it from its Python or its flags (`SAVED_KINDS`), not read back from its record,
    `stated` set on it, to resume that step and train one more: a source the repo holds named by its
    path in the repo, as the corpus records it, read from the checkout's root."""
    run = extracted(tmp_path, recorded, kind)
    recorded_run = RunConfig.load(str(run))
    with Checkpoints(str(run)) as checkpoints:
        last = checkpoints.latest
    monkeypatch.chdir(checkout_of(tmp_path, recorded))
    clocked = recorded_run.trainer.examples is not None
    trainer = dataclasses.replace(recorded_run.trainer, checkpoint_dir=str(tmp_path / "runs"), stop=None,
                                  **({} if clocked else {"steps": last + 1}),
                                  resume="require",
                                  compilation_cache_dir=None, multi_host=False)
    here = SAVED_KINDS[kind](tmp_path, drawn=False)
    sourced = {"pretrained": recorded_run.pretrained} if hasattr(recorded_run, "pretrained") else {}
    return run, last, dataclasses.replace(here, trainer=trainer, **sourced, **stated)


@attending("xla")
@pytest.mark.shared_setup("saved_run", by=r"[0-9a-f]{12}-[a-z0-9-]+?(?=-(?:None|another)-|$)")
@pytest.mark.parametrize(("recorded", "kind"), RESUMED)
def test_a_run_an_earlier_main_saved_resumes_when_its_command_runs_again(tmp_path, monkeypatch, recorded,
                                                                         kind):
    """A kind's run saved at an earlier main resumes from its last checkpoint when the run that made it is
    built again from its command (`rebuilt`): every field it leaves for its build to resolve takes the
    saved run's value (`RunConfig.BUILT`: a decision run's option text, its rows' writing, row 3848, and
    its source's storage), so the resume compares alike and fits the one step past its checkpoint. A run
    whose checkpoint is of an older format than the one before the current is refused instead
    (`resumed_by_its_format`); one whose data plan version this Dew reads none of resumes relaxed, the
    default, its data started again."""
    run, last, built = rebuilt(tmp_path, monkeypatch, recorded, kind)
    resumes_one_step(run, last, built, kind)


# The name `train` is given and the data's form are apart from each other and from the main that saved the
# run: the runs resume through both forms in turn, one under its trainer's name and one under another's.
@attending("xla")
@pytest.mark.shared_setup("saved_run", by=r"[0-9a-f]{12}-[a-z0-9-]+?(?=-(?:None|another)-|$)")
@pytest.mark.parametrize(("recorded", "kind", "named", "given"), [
    pytest.param(*case.values, named, given, id=f"{case.id}-{named}-{given}")
    for case, (named, given) in zip(RESUMED, itertools.cycle([(None, "chain"), ("another", "loader")]))])
def test_a_run_an_earlier_main_saved_resumes_through_its_python_train(tmp_path, monkeypatch, recorded, kind,
                                                                      named, given):
    """A kind's run saved at an earlier main resumes from its last checkpoint as a Python experiment trains
    it: its objective built, then handed to `RunConfig.train` with its data, the chain it states uncompiled
    as the examples hand it (`run.data`), or the loader its build compiled (`given`), the run naming no data
    plan version, as one written in Python does. The train resolves it itself, the saved run's (`resumed`,
    which `readied` asks whatever it is handed), so the resume
    compares alike and fits the one step past its checkpoint, and the record it writes names the version
    the saved run states (train 589's review: a run trained so read by this Dew's version and recorded
    none, so a saved run's resume was refused; train 627's: the chain's path was not the one proven). The
    run it resumes is the one `train` is given the name of, whatever its trainer names, none or another
    (`named`). A run whose checkpoint is of an older format than the one before the current is refused
    instead (`resumed_by_its_format`)."""
    run, last, built = rebuilt(tmp_path, monkeypatch, recorded, kind)
    stated = RunConfig.load(str(run)).data_plan_version

    def train() -> None:
        prepared = built.prepare()
        python = dataclasses.replace(prepared.run, data_plan_version=None,
                                     trainer=dataclasses.replace(prepared.run.trainer, name=named))
        data, validation = ((built.chain(), built.validation) if given == "chain"
                            else (prepared.dataset, prepared.validation))
        python.train(prepared.objective, data, name=kind, metrics=prepared.metrics, rollout=prepared.rollout,
                     summary=prepared.summary, validation=validation, after=prepared.after)

    if not resumed_by_its_format(run, built.prepare().objective, train):
        return
    records = [json.loads(line) for line in (run / "tracking" / "records.jsonl").read_text().splitlines()]
    started = [row["value"] for row in records if row["type"] == "FitStarted"][-1]
    assert (started["start_step"], started["resumed_from"] is not None) == (last, True)
    # A plan version this Dew reads none of is read by its own where the run resumes relaxed (`resumed`).
    readable = stated if stated in PLAN_VERSIONS else PLAN_VERSIONS[-1]
    assert RunConfig.load(str(run)).data_plan_version == readable


def test_reading_a_saved_run_opens_no_device_before_its_process_is_prepared(tmp_path):
    """`dew train run.json` reads the run before it prepares its process (`RunConfig.run`'s
    `prepare_process`, which joins a pool of processes before any device is opened), so reading a saved
    decision run's record opens none, whatever its record leaves to its checkpoints: the writing a run saved
    before row 3867 left to its layout is read where the run resumes (`resumed`, `check_resumed`), after
    the process is prepared, in a fresh interpreter (train 589's review)."""
    # A saved decision run's record as main before row 3867 wrote it, its writing left to its layout.
    run = extracted(tmp_path, *next((recorded, kind) for recorded, kind in SAVED if kind == "decision"))
    record = json.loads((run / "run.json").read_text())
    (run / "run.json").write_text(json.dumps({**record, "fields": {**record["fields"], "option_text": None}}))
    assert_exits_cleanly(f"""
import socket

import jax
from dew.config import RunConfig

RunConfig.load({str(run)!r})
# A pool of one process joined after the read, as `prepare_process` joins one: refused once a device is open.
with socket.socket() as free:
    free.bind(("localhost", 0))
    port = free.getsockname()[1]
jax.distributed.initialize(f"localhost:{{port}}", num_processes=1, process_id=0)
jax.distributed.shutdown()
""")
