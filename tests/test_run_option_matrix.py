"""The rest of the common run layer's options, each set on `dew train` for every kind of run and
observed where it acts, in the steps, checkpoints, scalars, records, traces and W&B files the run
writes (row 1901): a pause, a plateau, a split, a ranking, a cooldown, the final save, the run's length
in epochs, examples and tokens, a batch ramp, a profiler window, quantized training, microbatches
through a pipeline's stages, an update's token budget, a lowering for a GPU, a step compiled ahead and
one handed to the run, W&B tracking and publishing, a kernel tuner on a GPU, and the options a kind's
data, model or mesh refuses. The options each kind takes from Python and the rest of the command line
are tests/test_run_options.py's, its runs tests/run_kinds.py's. Nothing here reads a config's fields back."""

import dataclasses
import json
import os
import shutil
from pathlib import Path

import pytest
from model_support import attending
from run_kinds import KINDS, cli_settings, saved_record, scalars, set_record, trained_record

from dew.config import RunConfig

pytestmark = pytest.mark.mesh(devices=8)

COUNTED = {"lm", "decision"}
"""The kinds whose objectives count tokens (`Objective.counts_tokens`), which a token budget reads."""

COUNTED_RECORDS = {"lm", "diffusion", "jepa"}
"""The kinds whose training data states its record count, which an epoch reads; a decision run's
questions stream through a filter, whose count no read states before it ends, so its epoch is a pass
over its source examples, which it counts ahead (`Loader.pass_examples`)."""

EXAMPLES = {"lm": (2, 4), "decision": (8, 32), "diffusion": (16, 32), "jepa": (16, 32)}
"""The examples two runs of each kind read in a few steps, the second a multiple of the first: an LM's
example is a document, many windows long; the other kinds' are a batch's rows. A decision run reads one
batch, its steps seconds on a CPU (row 13576), then four, past its 25 source examples into a second pass,
which an example bound repeats its source for (`bounds`)."""

GLOBAL_ORDER = {"lm", "diffusion", "jepa"}
"""The kinds whose training data is compiled to one global record order, which a batch ramp cuts
its growing batches out of; a decision run's shares cut their own."""

STAGED = {"lm", "decision"}
"""The kinds whose models run in pipeline stages: a decoder's layers, an LM's built and a decision's
loaded backbone's."""

# Each option is a trainer's, apart from the kind it trains: a test of one runs it on one kind, the kinds
# taken in turn, and on a kind on each side of a class of kinds it reads (`COUNTED`, `COUNTED_RECORDS`,
# `GLOBAL_ORDER`, `STAGED`); a step compiled for other devices was refused on every kind at once
# (Nov 6 to Dec 3), as one event.
MESH = {"tensor": 2}
"""Eight devices, two a tensor and four row shards of a batch of eight (`MeshSpec`'s data axis takes
the rest): two rows each, which a split in two and a ramp's first batch of four still divide."""


def train_record(kind: str, root: Path, name: str, run: RunConfig | None = None,
                 **settings: object) -> tuple[Path, dict[str, object]]:
    """`kind`'s run under `root`, or `run` where given, saved for `dew train` (`saved_record`), and its
    options `settings` over the matrix's (`cli_settings`: a log every step, its mesh, no metric), at most
    as many steps as it is given."""
    data = root / name
    data.mkdir()
    record = saved_record(run or KINDS[kind](data, drawn=False), root, name)
    given = cli_settings(root, name, {"trainer.log_every": "1", "trainer.mesh": MESH, "val_metrics": "[]",
                                      **settings})
    if "trainer.steps" not in settings:
        # The run's own steps, as it states them.
        del given["trainer.steps"]
    return record, given


def trained(kind: str, root: Path, name: str, run: RunConfig | None = None, **settings: object) -> Path:
    """`dew train` here over `train_record`: the run's directory."""
    return trained_record(*train_record(kind, root, name, run, **settings))


def lowered(kind: str, root: Path, name: str, *target: str, **settings: object) -> None:
    """`dew lower` here over `train_record` for the target its flags name (`target:check --target.generation
    sm80`), which ends by raising what it did."""
    from dew._cli.main import main

    record, given = train_record(kind, root, name, None, **settings)
    main(["lower", str(set_record(record, given) / "run.json"), *target])


def saved(run: Path) -> list[int]:
    """The steps the run saved a checkpoint at."""
    return sorted(int(path.name) for path in run.iterdir() if path.name.isdigit())


def recorded(run: Path, kind: str) -> list[dict]:
    """The values of the records of `kind` the run wrote (`tracking/records.jsonl`)."""
    rows = [json.loads(line) for line in (run / "tracking" / "records.jsonl").read_text().splitlines()]
    return [row["value"] for row in rows if row["type"] == kind]


@attending("xla")
@pytest.mark.parametrize("kind", ["decision"])
def test_a_kinds_run_is_as_long_as_its_epochs_and_examples(kind, tmp_path):
    """A run of two epochs ends at twice the step one epoch ends at (`epochs`), where the kind's data
    states its record count, and consumes twice the source examples one epoch does where it states none,
    an epoch a pass over them (row 1902); one of a multiple of the examples ends at that multiple of the
    step (`examples`), and consumes them where they are source examples, past a pass of them."""
    if kind in COUNTED_RECORDS:
        once = saved(trained(kind, tmp_path, "once", **{"trainer.epochs": 1}))[-1]
        twice = saved(trained(kind, tmp_path, "twice", **{"trainer.epochs": 2}))[-1]
        assert twice == 2 * once
    else:
        def consumed(epochs: int) -> int:
            logged = scalars(trained(kind, tmp_path, f"epochs-{epochs}",
                                     **{"trainer.epochs": epochs}))
            return int(logged[max(logged)]["train/examples_consumed"])
        assert consumed(2) == 2 * consumed(1) > 0
    examples, more = EXAMPLES[kind]
    few = saved(trained(kind, tmp_path, "few", **{"trainer.examples": examples}))[-1]
    longer = trained(kind, tmp_path, "more", **{"trainer.examples": more})
    assert saved(longer)[-1] == more // examples * few
    if kind not in COUNTED_RECORDS:
        logged = scalars(longer)
        assert int(logged[max(logged)]["train/examples_consumed"]) == more


@attending("xla")
@pytest.mark.parametrize("kind", ["jepa"])
def test_a_kinds_run_handed_a_step_compiled_ahead_for_other_devices_refuses_it(kind, tmp_path):
    """A kind's run compiled ahead for eight 80 GB A100s it lacks (`dew lower ... target:ahead`) writes its
    first step and
    ends with status 0; the same run handed that step (`ahead`) on this host's CPUs is refused it as its fit
    starts, the step another target's (`AheadOfTime.held`), before the run trains, saving and stepping
    nothing (train 286's review). Which refusal is the program's is tests/test_compile_ahead.py's to show,
    on the GPU a step runs on."""
    from dew.training.ahead import CompiledAhead

    step = tmp_path / "step.dew-aot"
    with pytest.raises(CompiledAhead) as ended:
        lowered(kind, tmp_path, "ahead", "target:ahead", "--target.generation", "sm80", "--target.devices",
                "8", "--target.capacity-gib", "80", "--target.path", str(step),
                **{"trainer.steps": 2})
    assert ended.value.code == 0 and step.exists()
    from dew._cli.main import main

    record = set_record(*train_record(kind, tmp_path, "handed", **{"trainer.steps": 2}))
    with pytest.raises(ValueError):
        main(["train", str(record / "run.json"), "--ahead", str(step)])
    assert not any(path.name.isdigit() for path in (tmp_path / "runs" / "handed").iterdir())


@attending("xla")
@pytest.mark.parametrize("kind", ["jepa"])
def test_a_kinds_run_moved_whole_resumes_where_it_lies(kind, tmp_path):
    """A run's directory moved whole, under another name, resumes there from its record (`dew train
    moved/run.json`), nothing written where its record names (row 15382: the run started afresh in the
    directory its record named, its first one gone)."""
    from dew._cli.main import main

    run = trained(kind, tmp_path, "first", **{"trainer.steps": 1})
    moved = tmp_path / "elsewhere" / "copied"
    moved.parent.mkdir()
    shutil.move(run, moved)
    record = json.loads((moved / "run.json").read_text())
    record["fields"]["trainer"]["steps"] = 2
    (moved / "run.json").write_text(json.dumps(record))
    assert main(["train", str(moved / "run.json")]) == 0
    assert saved(moved)[-1] == 2 and not run.exists()


@attending("xla")
@pytest.mark.parametrize("kind", ["jepa"])
def test_a_fork_of_a_run_found_where_it_was_moved_trains_under_its_own_name(kind, tmp_path):
    """A run found where it was moved whole (`dew train moved/run.json`, `RunConfig.found`), forked under
    another name, trains in that name's directory under its root, the found run's left as it was (the review
    of row 15382: the found directory followed the record into the renamed run, which resumed there)."""
    run = trained(kind, tmp_path, "first", **{"trainer.steps": 1})
    moved = tmp_path / "elsewhere" / "copied"
    moved.parent.mkdir()
    shutil.move(run, moved)
    found = RunConfig.load(str(moved / "run.json")).found(str(moved))
    found.override({"trainer.name": "fork"}).run()
    assert saved(tmp_path / "runs" / "fork") == [1] and saved(moved) == [1]


@attending("xla")
@pytest.mark.parametrize("kind", ["jepa"])
def test_a_kinds_run_resumes_from_its_record_with_its_step_compiled_ahead_gone(kind, tmp_path):
    """A run whose launch handed it a step compiled ahead resumes from its saved record once that file is
    gone, compiling its own step: a record an earlier Dew saved naming the file, and the record of a run
    holding one (`RunConfig.save`), which names none (row 15386: a checkpoint copied alone, or its scratch
    disk cleaned, kept `dew train run.json` from continuing the run)."""
    from dew._cli.main import main

    run = trained(kind, tmp_path, "kept", **{"trainer.steps": 1})
    gone = str(tmp_path / "gone.dew-aot")
    earlier = json.loads((run / "run.json").read_text())
    earlier["fields"]["trainer"].update(ahead=gone, steps=2)
    (run / "run.json").write_text(json.dumps(earlier))
    assert main(["train", str(run / "run.json")]) == 0
    assert saved(run)[-1] == 2
    resumed = RunConfig.load(str(run))
    handed = dataclasses.replace(resumed, trainer=dataclasses.replace(resumed.trainer, ahead=gone, steps=3))
    handed.save(str(run))
    assert not {"ahead", "location"} & set(json.loads((run / "run.json").read_text())["fields"]["trainer"])
    assert main(["train", str(run / "run.json")]) == 0
    assert saved(run)[-1] == 3


@attending("xla")
@pytest.mark.parametrize("kind", ["jepa"])
def test_a_kinds_record_saved_beside_a_numbered_entry_trains_where_it_names(kind, tmp_path):
    """A run's record saved apart from its run, beside an entry named by a number that is no checkpoint (a
    file of a recipe's own), trains where the record names (`dew train record/run.json`): no committed
    step there makes it a run found moved (the review of row 15382: the numbered entry did)."""
    from dew._cli.main import main

    record = set_record(*train_record(kind, tmp_path, "named", **{"trainer.steps": 1}))
    (record / "7").write_text("a recipe's own")
    assert main(["train", str(record / "run.json")]) == 0
    assert saved(tmp_path / "runs" / "named") == [1]


def an_lm_run_measures_its_kernel_launches_as_set(tmp_path):
    """An LM run whose attention takes Dew's attention template (`diagnostics.kernels`' attention,
    `AttentionLaunch`), a launch of configs to measure, that measures its step's launches on this GPU
    (`tune_kernels`) adds what it picked to the picks of this GPU's kind beside the compilation cache
    (`dew._cache.kernel_picks_path`), where a later run reads them: the tuner measures Dew's own launches
    (`tuning.KernelOp`), not tokamax's ops, which keep their heuristic (row 2661). Every kind's trainer is
    built through the one `RunConfig.built`, which hands it the option. The suite's GPUs run
    deterministic ops, under which no process keeps picks (`dew._cache.keeps_picks`), and a job beside
    others on its GPU reads its node's picks and measures none (`READ_ONLY`, `dew._cache.measures_picks`),
    which keeps that cache's timings fair; the run here does neither. It runs as `dew train` in a process of
    its own, whose compilation cache is its own (JAX_COMPILATION_CACHE_DIR), so what it measures beside
    others reaches no other run's picks: no run before it measured into that cache, and no picks this
    process holds reach it."""
    import jax
    from lane_environment import DETERMINISTIC_OPS, without_flags
    from process_support import READ_ONLY, REPO_ROOT, dew_train

    from dew._cache import kernel_picks_path

    compiled = tmp_path / "compiled"
    cached = jax.config.jax_compilation_cache_dir
    jax.config.update("jax_compilation_cache_dir", str(compiled))
    try:
        picks = Path(kernel_picks_path(jax.devices()[0].device_kind))
    finally:
        jax.config.update("jax_compilation_cache_dir", cached)
    # This process holds its share of the GPU; the run takes memory as it needs it, not the 95% a
    # training process preallocates (`dew._devices`), which a 40 GB card cannot give beside it.
    measuring = without_flags(os.environ.get("XLA_FLAGS", ""),
                              *(flag.split("=")[0] for flag in (DETERMINISTIC_OPS, READ_ONLY)))
    environment = {**os.environ, "JAX_COMPILATION_CACHE_DIR": str(compiled),
                   "PYTHONPATH": str(REPO_ROOT / "src"), "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
                   "XLA_FLAGS": measuring}
    record, settings = train_record("lm", tmp_path, "tuned", **{
        "trainer.steps": 1, "diagnostics.tune_kernels": "True", "trainer.mesh": {},
        "trainer.compilation_cache_dir": str(compiled), "diagnostics.kernels": {"attention": "template"},
        "model.head_dim": 16})
    dew_train(tmp_path, environment, str(set_record(record, settings) / "run.json"))
    assert json.loads(picks.read_text())["data"]


def an_lm_run_whose_launches_are_tokamaxs_refuses_to_tune(tmp_path):
    """An LM run whose attention takes tokamax's Triton kernel (`diagnostics.kernels`' attention), no launch
    of Dew's in its step, that asks to measure its launches (`tune_kernels`) is refused before it trains,
    naming the kernels it cannot measure (`tuning.Untunable`): the tuner measures Dew's own launches alone
    (row 2661), and a run that asked for measured configs gets none silently no longer."""
    import subprocess
    import sys

    from lane_environment import without_deterministic_ops
    from process_support import REPO_ROOT, raised

    environment = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "src"),
                   "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
                   "XLA_FLAGS": without_deterministic_ops(os.environ.get("XLA_FLAGS", ""))}
    record, settings = train_record("lm", tmp_path, "untuned", **{
        "trainer.steps": 1, "diagnostics.tune_kernels": "True", "trainer.mesh": {},
        "diagnostics.kernels": {"attention": "triton"}, "model.head_dim": 16})
    arguments = [str(set_record(record, settings) / "run.json")]
    done = subprocess.run([sys.executable, "-m", "dew._cli.main", "train", *arguments], cwd=tmp_path,
                          env=environment, capture_output=True, text=True, timeout=900)
    assert done.returncode != 0
    assert any(error.endswith("Untunable") for error in raised(done)), done.stderr[-2000:]
