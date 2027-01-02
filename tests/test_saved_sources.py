"""A run that starts from a saved Dew run (`--pretrained <run directory>`, ledger 2713): its source is the
release `dew export` writes of the run's checkpoint (`dew.interop.saved_sources`), or a diffusion run's
own sampling task, at the step its selection pins, which its record names."""

import contextlib
import dataclasses
import functools
import json
import shutil
import subprocess
import sys
from pathlib import Path

import jax
import numpy as np
import pytest
from model_support import Doubled, Shifted, attending
from run_kinds import SEQ, captioned, decision, diffusion, lm, pictures, trained

from dew.batch import FROZEN
from dew.config import ObjectiveConfig, SourceOptions
from dew.config.diffusion import DEFAULT_MODEL_CONFIG, DiffusionRunConfig
from dew.decision.config import DecisionRunConfig
from dew.inference import TextToImage
from dew.inference.tasks import SavedRun
from dew.interop.pretrained import Pretrained, load_diffusion_source
from dew.interop.saved_sources import export_run, released_run
from dew.lora import LoRA
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.backbones.unet import Unet
from dew.objectives.diffusion.objective import DiffusionObjective
from dew.registry import ModelConfig
from dew.sampling.solvers import Euler


def saved(run, root: Path, name: str):
    """`run` trained a step under `name` and saved, its config and its directory: a source several cells
    start their runs from, trained once for them, which their mark keeps in one group (`shared_setup`),
    each copying it under its own root (`copied`), as a host moves a run, and resuming it under its name."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("XDG_CACHE_HOME", str(root / "cache"))
        trained(run, root, name, trainer={"name": name, "checkpoint_final": True})
    return run, root / "runs" / name


@pytest.fixture(scope="module")
def saved_decision_run(tmp_path_factory):
    """`decision`'s run, saved (`saved`)."""
    root = tmp_path_factory.mktemp("saved-decision")
    return saved(decision(root, drawn=False), root, "first")


@pytest.fixture(scope="module")
def saved_diffusion_run(tmp_path_factory):
    """`diffusion`'s run, saved (`saved`)."""
    root = tmp_path_factory.mktemp("saved-diffusion")
    return saved(diffusion(root, drawn=False), root, "first")


def started(run):
    """The variables `run` starts from, before any step."""
    return run.prepare().objective.init(jax.random.key(0))


def copied(held, tmp_path: Path):
    """A saved run (`saved`) copied under `tmp_path`'s runs, its config and its directory there."""
    run, directory = held
    shutil.copytree(directory, tmp_path / "runs" / directory.name)
    return run, tmp_path / "runs" / directory.name


@pytest.mark.mesh(devices=8)
@pytest.mark.shared_setup("saved_decision_run")
def test_a_run_started_from_a_saved_run_resumes_and_serves_on_hosts_lacking_its_releases_and_its_source(
        tmp_path, monkeypatch, saved_decision_run):
    """A decision run started from a saved decision run (`--pretrained <run>`) reads its tokenizer within its
    source's release, a key under its training host's Dew cache, and holds that tokenizer's copy itself
    (`tokenizer_files`, `hold_tokenizer`), so its steps list no release (`RELEASE_SOURCES`): resumed on
    another host, whose cache lacks it, the run trains on, and every step serves on a third host lacking it,
    by each reader of a run (`Decide.from_run`, `dew.pipeline`), as it served where it trained. On a host
    that lacks the saved run too, each step serves still, its tokenizer read from the run (row 15377: the
    release was rebuilt from the whole saved run first, 30 GB on a fresh host), and a step an earlier save
    wrote listing the release (`releases_here`) resolves there without the saved run alike; a reader of the
    weights alone (`dew.checkpoints.averaged`) reads them. An export of it to a store is refused before its
    pin writes any release (train 1478's review, P-F3)."""
    from dew.checkpoints import averaged
    from dew.data.text import HFTokenizer, tokenizer_for
    from dew.decision import Choice, Decide
    from dew.inference.loading import pipeline
    from dew.interop.saved_sources import HELD_FILE, RELEASE_SOURCES, RELEASES, releases_here

    def cache(name: str) -> Path:
        monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / name))
        return tmp_path / name / "dew" / RELEASES

    trained_on = cache("training_host")
    first, source = copied(saved_decision_run, tmp_path)
    run = DecisionRunConfig.cli(["--pretrained", str(source), "--source.step", "latest"], default=first)
    tiers = {"name": "second", "remat": "full", "local_directory": str(tmp_path / "local"), "local_every": 1}
    trained(run, tmp_path, "second", trainer={**tiers, "checkpoint_final": True})
    second = str(tmp_path / "runs" / "second")
    exported = tmp_path / "exported"
    export_run(SavedRun.pinned(str(source)), exported)
    from_export = DecisionRunConfig.cli(["--pretrained", str(exported)], default=first)
    leaves_alike(started(run), started(from_export))
    recorded = DecisionRunConfig.load(second)
    assert recorded.pretrained == str(source) and recorded.source.step == SavedRun.pinned(str(source)).step
    assert released_run(source, step="latest") == released_run(source)
    with pytest.raises(ValueError):
        released_run(exported, step="latest")
    with pytest.raises(ValueError):
        load_diffusion_source(str(source))
    joint = DecisionRunConfig.cli(["--pretrained", str(source), "--source.step", "latest",
                                   *joint_flags()[2:]], default=first)
    leaves_alike(started(joint)["params"]["backbone"], started(run)["params"]["backbone"])
    held = {"run": str(source), "step": SavedRun.pinned(str(source)).step, "ema": None}
    record = SavedRun.at(second, 1).record
    # Its tokenizer within the source's release, which the run holds a copy of, so it lists no release.
    (release,) = [path for path in Path(str(record["tokenizer"])).parents if path.parent == trained_on]
    assert json.loads((release / HELD_FILE).read_text()) == held
    assert RELEASE_SOURCES not in record
    # A step as a save before the run held its tokenizer's release apart listed it.
    listed = {**record, RELEASE_SOURCES: {str(release): held}}
    team = Choice("Which team?", {"billing": "payments", "technical": "outages", "sales": "pricing"})

    def answered(task) -> np.ndarray:
        return np.asarray(task("charged twice", {"team": team})["team"].probabilities)

    served = answered(Decide.from_run(second, step=1))
    # A cold host has only the local checkpoint: no saved source or release to read or export.
    shutil.move(trained_on.parent.parent, tmp_path / "kept")
    shutil.move(source, tmp_path / "moved")
    shutil.move(Path(second) / "1", tmp_path / "persistent-step")
    resumed_on = cache("resuming_host")
    trained(run, tmp_path, "second", trainer={**tiers, "steps": 2, "checkpoint_final": True})
    assert not resumed_on.exists() or not any(resumed_on.iterdir())
    shutil.move(tmp_path / "persistent-step", Path(second) / "1")
    assert RELEASE_SOURCES not in SavedRun.at(second, 2).record
    stepped = answered(Decide.from_run(second, step=2))
    # A third host can reach the source but lacks both releases; each reader still serves its own step.
    shutil.move(tmp_path / "moved", source)
    cache("serving_host")
    np.testing.assert_array_equal(answered(Decide.from_run(second, step=1)), served)
    np.testing.assert_array_equal(answered(pipeline(second, step=2)), stepped)
    # A fourth host, lacking both releases (the resuming host's cache gone too), exporting the run to a store:
    # refused before the run is pinned, whose pin would write its release of the saved run into this host's
    # cache (train 1478's review, P-F3).
    from dew._cli.main import main

    exporting = cache("exporting_host")
    with pytest.raises(ValueError):
        main(["export", second, "memory://refused-export"])
    assert not exporting.exists() or not any(exporting.iterdir())
    # The readers, including an earlier save listing the release, work with the source gone as well.
    shutil.move(source, tmp_path / "moved")
    bare = cache("bare_host")
    np.testing.assert_array_equal(answered(Decide.from_run(second, step=1)), served)
    np.testing.assert_array_equal(answered(pipeline(second, step=2)), stepped)
    resolved = releases_here(listed, run=second)
    assert resolved["tokenizer"] == record["tokenizer"]
    tokenizer = tokenizer_for(str(resolved["tokenizer"]), files=resolved["tokenizer_files"], held=second)
    assert isinstance(tokenizer, HFTokenizer) and tokenizer.pinned.files == record["tokenizer_files"]
    assert not bare.exists() or not any(bare.iterdir())
    # The run averaged with itself: its weights in fp32.
    soup = averaged([second, second], step=1)
    leaves_alike(soup.variables["params"], jax.tree.map(lambda leaf: np.asarray(leaf, np.float32),
                                                        SavedRun.at(second, 1).variables(ema=None)["params"]))


LOAD_RELEASE = """
import sys
import jax
import numpy as np
from dew.interop import Pretrained

shapes = Pretrained.load("local/native", weights=False).variables["params"]
assert all(isinstance(leaf, jax.ShapeDtypeStruct) for leaf in jax.tree.leaves(shapes))
held = jax.tree.leaves(jax.tree.map(lambda leaf: np.empty(leaf.shape, leaf.dtype), shapes))
if sys.argv[2] == "weights":
    held = jax.tree.leaves(Pretrained.load("local/native").variables["params"])
np.savez(sys.argv[1], *map(np.asarray, held))
"""
"""A process that loads the Hub repository `local/native`, its shapes, then its weights where asked, and
writes its parameters' leaves in order, an unread one's values none."""


def _loads_from_the_hub(tmp_path, trained) -> None:
    """The native release `tmp_path`'s cache holds, served as a Hub repository, loads by its ID
    (`Pretrained.load`) as it does from its directory: its shapes with no weight file downloaded, its weights
    the run's `trained` ones."""
    from local_hub import LocalHub, hub_environment

    (record,) = (tmp_path / "cache").rglob("dew_release.json")
    files = {path.relative_to(record.parent).as_posix(): path
             for path in record.parent.rglob("*") if path.is_file()}
    client = tmp_path / "client"
    expected = [np.asarray(leaf) for leaf in jax.tree.leaves(trained)]
    with LocalHub({"local/native": files}) as hub:
        for asked in ("shapes", "weights"):
            done = subprocess.run([sys.executable, "-c", LOAD_RELEASE, str(tmp_path / f"{asked}.npz"), asked],
                                  env=hub_environment(hub, client), capture_output=True, text=True,
                                  check=False)
            assert done.returncode == 0, done.stderr
            with np.load(tmp_path / f"{asked}.npz") as loaded:
                held = [loaded[name] for name in loaded.files]
            assert [(leaf.shape, leaf.dtype) for leaf in held] == [
                (leaf.shape, leaf.dtype) for leaf in expected]
            assert bool([*(client / "hub").rglob("*.safetensors")]) == (asked == "weights")
    for leaf, own in zip(held, expected, strict=True):
        np.testing.assert_array_equal(leaf, own)


def _serves_with_its_table_on_the_host(tmp_path, trained) -> None:
    """The native release `tmp_path`'s cache holds, its dense weights placed under the axes its decoder
    declares, keeps the token table its layout names in host memory, its `trained` rows there."""
    from dew.inference import TextGeneration
    from dew.inference.loading import pipeline
    from dew.training import Layout, MeshSpec

    (record,) = (tmp_path / "cache").rglob("dew_release.json")
    task = pipeline(str(record.parent), mesh=MeshSpec(), layout=Layout(
        min_shard=1, tolerance=1.0, host_parameters=("params/embed_tokens/embedding",)))
    assert isinstance(task, TextGeneration)
    hosted = {jax.tree_util.keystr(path): leaf
              for path, leaf in jax.tree_util.tree_leaves_with_path(task.variables["params"])
              if leaf.sharding.memory_kind == "pinned_host"}
    assert [*hosted] == ["['embed_tokens']['embedding']"]
    leaves_alike(hosted, trained["embed_tokens"])


@attending("xla")
@pytest.mark.mesh(devices=8)
def test_a_language_model_run_starts_from_a_saved_run_no_familys_layout_writes(tmp_path, monkeypatch):
    """A language model run whose decoder no family's layout holds (GPT-J's parallel layout under a gated
    MLP, its positions a learned table) exports as its native release, and loads (`Pretrained.load(run)`,
    at the attention a run asks and twice the context, its learned table keeping its rows, as every
    task resizes a cache) as its model in Dew's own layout on JAX's default device, its parameters the
    run's final ones, whose own export refuses, stating why; asked no weights, it reads their shapes and
    dtypes alone; on the host, its
    weights as host arrays read from storage, nothing transferred to a device on the way; a second run
    naming it (`--pretrained <run>`) starts from it and trains its step (row 4785: a token run's native
    release declared no task a run starts from)."""
    from flax import linen as nn

    from dew.config.lm import LMRunConfig
    from dew.inference.tasks import saved_model
    from dew.interop.decoder_parts import ExportRefused
    from dew.interop.layouts import source_layout

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    gated = ModelConfig(functools.partial(CausalTransformer, emb_features=16,
                                          num_layers=1, num_heads=2, dtype="float32", parallel_residual=True,
                                          shared_parallel_norm=True, head_bias=True, attention_bias=False,
                                          mlp="swiglu", position_embedding="learned"))
    first = dataclasses.replace(lm(tmp_path, drawn=False), model=gated)
    state, _ = trained(first, tmp_path, "first", trainer={"checkpoint_final": True})
    source = tmp_path / "runs" / "first"
    assert not source_layout(saved_model(SavedRun.pinned(str(source)).record, None).build())
    with counted_builds(monkeypatch) as builds:
        loaded = Pretrained.load(str(source), max_seq_len=2 * SEQ)
    # Built once to tell the run's kind and write its release, and once at the cache asked (row 19551).
    assert loaded.model.max_seq_len == 2 * SEQ and len(builds) == 2
    # Asked no mesh, its weights lie on JAX's default device, as a family's load places them, not on
    # every device of a default mesh (ledger 4798).
    assert {frozenset(leaf.sharding.device_set) for leaf in jax.tree.leaves(loaded.variables)} == {
        frozenset({jax.devices()[0]})}
    leaves_alike(loaded.variables["params"], state.variables["params"])
    # The model built at the larger context holds the parameters the run trained, its table's rows kept.
    ids = jax.ShapeDtypeStruct((1, 2), "int32")
    built = nn.unbox(jax.eval_shape(loaded.model.init, jax.random.key(0), ids))
    assert jax.tree.map(lambda leaf: leaf.shape, built["params"]) == jax.tree.map(
        lambda leaf: leaf.shape, loaded.variables["params"])
    with pytest.raises(ExportRefused):
        loaded.export()
    shapes = Pretrained.load(str(source), weights=False)
    assert all(isinstance(leaf, jax.ShapeDtypeStruct) for leaf in jax.tree.leaves(shapes.variables))
    assert jax.tree.map(lambda leaf: (leaf.shape, leaf.dtype), shapes.variables["params"]) == jax.tree.map(
        lambda leaf: (leaf.shape, leaf.dtype), state.variables["params"])
    # On the host, its weights read from storage as host arrays, no device holding them on the way (a
    # load placed them on the accelerator and fetched them back).
    with jax.transfer_guard_host_to_device("disallow_explicit"):
        host = Pretrained.load(str(source), on_host=True)
    assert all(isinstance(leaf, np.ndarray) for leaf in jax.tree.leaves(host.variables))
    leaves_alike(host.variables["params"], state.variables["params"])
    _loads_from_the_hub(tmp_path, state.variables["params"])
    _serves_with_its_table_on_the_host(tmp_path, state.variables["params"])
    run = dataclasses.replace(first, pretrained=str(source), source=SourceOptions(step="latest"),
                              model=ModelConfig(
                                  functools.partial(CausalTransformer, dtype="float32")))
    second, _ = trained(run, tmp_path, "second", trainer={"checkpoint_final": True})
    assert int(second.step) == 1
    assert LMRunConfig.load(str(tmp_path / "runs" / "second")).pretrained == str(source)


@attending("xla")
@pytest.mark.mesh(devices=8)
def test_a_language_model_run_of_a_decoder_subclass_loads_as_its_native_release(tmp_path, monkeypatch):
    """A language model run of a decoder subclass, one declaring a field of its own (`Shifted`) and one
    declaring none whose code computes otherwise (`Doubled`), has no family's layout (`source_layout`), so it
    loads (`Pretrained.load(run)`) as its native release: its model the subclass, its parameters the run's
    final ones, its own export refused; a run training an adapter over the subclass loads so too, its
    adapter carried (row 15940: the export's check read the subclass's fields off the class its config
    builds and raised, and the native release's load took no decoder but the registered class itself)."""
    from dew.inference.tasks import saved_model
    from dew.interop.decoder_parts import ExportRefused
    from dew.interop.layouts import source_layout

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    run = lm(tmp_path, drawn=False)
    for subclass, own in ((Shifted, {"shift": 1.0}), (Doubled, {})):
        model = ModelConfig(functools.partial(subclass, emb_features=16, num_layers=1, num_heads=2,
                                              dtype="float32", **own))
        name = subclass.__name__.lower()
        state, _ = trained(dataclasses.replace(run, model=model), tmp_path, name,
                           trainer={"checkpoint_final": True})
        source = str(tmp_path / "runs" / name)
        assert not source_layout(saved_model(SavedRun.pinned(source).record, None).build())
        loaded = Pretrained.load(source)
        assert type(loaded.model) is subclass
        leaves_alike(loaded.variables["params"], state.variables["params"])
        with pytest.raises(ExportRefused):
            loaded.export()
    # The last subclass's run again, training an adapter over it.
    trained(dataclasses.replace(run, model=model), tmp_path, "adapted", trainer={"checkpoint_final": True},
            lora=LoRA(rank=2, modules=("q_proj",)))
    adapted = Pretrained.load(str(tmp_path / "runs" / "adapted"))
    assert isinstance(adapted.model, Doubled) and adapted.adapter is not None
    with pytest.raises(ExportRefused):
        adapted.export()


@contextlib.contextmanager
def counted_builds(monkeypatch):
    """The models built of their records meanwhile (`ModelConfig.build`)."""
    builds, build = [], ModelConfig.build
    with monkeypatch.context() as counted:
        counted.setattr(ModelConfig, "build",
                        lambda config, **derived: builds.append(config) or build(config, **derived))
        yield builds


def test_a_run_whose_step_declares_no_model_resumes_from_its_source(tmp_path):
    """A run started from a source whose step declares no model to rebuild (its objective records no
    inference declaration) resumes from its source as it started, not from that step's declaration
    (`resumed_own` is None; row 15507: its resume refused the step), its source pinned as its record pinned
    it, a branch it names resolved to the commit its start read and no Hub asked (row 15536: resolved
    afresh, a moved branch's commit refused the resume)."""
    from dew.checkpoints import Checkpoints
    from dew.config.lm import LMRunConfig

    pinned = "a" * 40
    run = dataclasses.replace(lm(tmp_path, drawn=False), pretrained=f"org/decoder@{pinned}")
    run = dataclasses.replace(run, trainer=dataclasses.replace(run.trainer, name="named",
                                                               checkpoint_dir=str(tmp_path / "runs")))
    run.save(str(tmp_path / "runs" / "named"))
    with Checkpoints(str(tmp_path / "runs" / "named")) as checkpoints:
        checkpoints.save(1, {"variables": {"params": {"kernel": np.zeros((2, 2), np.float32)}}},
                         artifact=None)
        checkpoints.wait()
    assert run.resumed_own() is None
    resumed = run.override({"pretrained": "org/decoder@main"}).pinned()
    assert isinstance(resumed, LMRunConfig) and resumed.pretrained == f"org/decoder@{pinned}"
    # A run no record states pins its source as it starts: a pin of a commit is its own.
    (tmp_path / "runs" / "named" / "run.json").unlink()
    started = run.pinned()
    assert isinstance(started, LMRunConfig) and started.pretrained == f"org/decoder@{pinned}"


def test_a_resumes_source_named_by_a_branch_resolves_to_the_commit_its_record_pinned(tmp_path):
    """A resume naming its source by a branch (`--revision main`, `repo@main`) resolves it to the commit its
    run's record pinned at its start, as one naming no revision does, so it resumes (row 15514: compared
    with the recorded commit, `main` was refused); one naming another commit keeps it, for its resume to
    refuse, as does a directory's source named at a revision, which no commit pinned."""
    from dew.config.lm import LMRunConfig

    pinned, other = "a" * 40, "b" * 40
    lm_run = dataclasses.replace(lm(tmp_path, drawn=False), pretrained=f"org/decoder@{pinned}")
    decision_run = dataclasses.replace(decision(tmp_path, drawn=False), pretrained="org/backbone",
                                       revision=pinned)
    for run, path, spelled in ((lm_run, "pretrained", "org/decoder@{}"), (decision_run, "revision", "{}")):
        directory = tmp_path / path
        run.save(str(directory))
        for asked, resolved in (("main", pinned), (pinned, pinned), (other, other)):
            resumed = run.override({path: spelled.format(asked)}).pinned_as_resumed(str(directory), path)
            assert getattr(resumed, path) == spelled.format(resolved), (path, asked)
    source = tmp_path / "source"
    dataclasses.replace(lm_run, pretrained=str(source)).save(str(tmp_path / "local"))
    resumed = lm_run.override({"pretrained": f"{source}@main"}).pinned_as_resumed(str(tmp_path / "local"),
                                                                                  "pretrained")
    assert isinstance(resumed, LMRunConfig) and resumed.pretrained == f"{source}@main"


def joint_flags() -> list[str]:
    """A chat-format decision run's flags: a joint head over Qwen 3.5's chat backbone, its rows framed as a
    conversation by the backbone's chat template."""
    from run_kinds import QWEN_TINY

    return ["--pretrained", str(QWEN_TINY), "head:joint-shape", "--head.width", "16",
            "--head.routing-layers", "1", "--head.layers", "1", "--head.heads", "2",
            "--head.feedforward", "32", "--rows.max-len", "768"]


TEAM = {"billing": "payments", "technical": "outages", "sales": "pricing"}
"""The question the chat-format decision runs answer, `Choice("Which team?", TEAM)`."""


@pytest.fixture(scope="module")
@attending("xla")
def saved_chat_run(tmp_path_factory):
    """A chat-format decision run (`joint_flags`), trained and saved: its root, its config, its directory
    and its state, trained once a process: its export and the runs starting from it share a group."""
    root = tmp_path_factory.mktemp("saved-chat")
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("XDG_CACHE_HOME", str(root / "cache"))
        first = DecisionRunConfig.cli(joint_flags(), default=decision(root, drawn=False))
        state, _ = trained(first, root, "first", trainer={"checkpoint_final": True})
    return root, first, root / "runs" / "first", state


@attending("xla")
@pytest.mark.mesh(devices=8)
@pytest.mark.shared_setup("saved_chat_run")
def test_a_saved_chat_format_decision_runs_release_answers_as_its_run(saved_chat_run, tmp_path, monkeypatch):
    """Both exports serve the original probabilities."""
    from dew._cli.main import main
    from dew.decision import Choice, Decide
    from dew.decision.sources import PretrainedDecision

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    source = saved_chat_run[2]
    team = {"team": Choice("Which team?", TEAM)}
    task = Decide.from_run(str(source))
    assert main(["export", str(source), str(tmp_path / "exported")]) == 0
    task.save_pretrained(tmp_path / "saved")
    served = Decide.of(PretrainedDecision.of(dataclasses.replace(task, variables=jax.tree.map(
        np.asarray, task.variables))))
    expected = {text: served(text, team)["team"].probabilities
                for text in ("charged twice", "is the site down?")}
    for written in ("exported", "saved"):
        reloaded = Decide.from_pretrained(tmp_path / written)
        for text, probabilities in expected.items():
            np.testing.assert_array_equal(reloaded(text, team)["team"].probabilities, probabilities)


@pytest.mark.mesh(devices=8)
@pytest.mark.shared_setup("saved_diffusion_run")
def test_a_run_started_from_a_saved_run_resumes_its_step_after_that_run_trains_on(tmp_path,
                                                                                  saved_diffusion_run):
    """A named run started from a saved Dew run (`--pretrained <run>`) at the step its selection names by
    default (a diffusion run's, its latest) records that step; when the saved run has trained on, so that
    its selection names a later one, the same command resuming takes the step it read before it pins
    (`RunConfig.BUILT`, `source.step`, `resumed`), and its source compares alike with the record's, so
    it trains on past its checkpoint, sampling by the policy it recorded (row 3864); the command naming
    the later step keeps it, and its resume is refused."""
    from dew.config import run_record

    first, source = copied(saved_diffusion_run, tmp_path)
    read = SavedRun.pinned(str(source)).step
    command = dataclasses.replace(first, pretrained=str(source), text=None,
                                  model=ModelConfig(
                                      functools.partial(Unet,
                                                        **dict(DEFAULT_MODEL_CONFIG))),
                                  objective=ObjectiveConfig(functools.partial(DiffusionObjective)))
    trained(command, tmp_path, "after", trainer={"name": "after", "checkpoint_final": True})
    trained(first, tmp_path, "first", trainer={"name": "first", "steps": 2,
                                               "checkpoint_final": True})
    later = SavedRun.pinned(str(source)).step
    assert later != read
    again = dataclasses.replace(command, trainer=dataclasses.replace(
        first.trainer, name="after", checkpoint_dir=str(tmp_path / "runs")))
    saved = run_record(json.loads((tmp_path / "runs" / "after" / "run.json").read_text()))
    recorded = DiffusionRunConfig.read(saved)
    assert recorded.source.step == read
    assert again.resumed().pinned().source == recorded.source
    stated = dataclasses.replace(again, source=SourceOptions(step=later))
    assert stated.resumed().pinned().source.step == later
    with pytest.raises(ValueError):
        dataclasses.replace(recorded, source=SourceOptions(step=later)).check_resume(saved)
    trained(command, tmp_path, "after", trainer={"name": "after", "steps": 2,
                                                 "checkpoint_final": True})
    assert "2" in {path.name for path in (tmp_path / "runs" / "after").iterdir()}


def leaves_alike(tree, alike) -> None:
    for leaf, other in zip(jax.tree.leaves(jax.device_get(tree)), jax.tree.leaves(jax.device_get(alike)),
                           strict=True):
        np.testing.assert_array_equal(np.asarray(leaf), np.asarray(other), strict=True)


def named_leaves(tree) -> dict[str, np.ndarray]:
    """Each leaf of `tree` on the host, by its path in the tree."""
    return {jax.tree_util.keystr(path): np.asarray(leaf)
            for path, leaf in jax.tree_util.tree_leaves_with_path(tree)}


@pytest.mark.mesh(devices=8)
@pytest.mark.shared_setup("saved_diffusion_run")
def test_a_diffusion_run_starts_from_a_saved_diffusion_run_as_from_its_task(tmp_path, saved_diffusion_run):
    """A diffusion run that starts from a saved diffusion run (`--pretrained <run>`, `--source.step latest`)
    starts from the weights the run's own task restores (`TextToImage.from_run`), bit for bit, and samples
    by that task's policy where it states none. It trains a step, and its record names the run it started
    from and the step it read; an adapter over it trains its factors over the run's frozen weights. The
    source binds at the run's own size and at another, from which a run over larger pictures trains (ledger
    2792, where another size was refused), and a language model's loader refuses a diffusion run, which has
    no release. Its adapted run starts another with the base frozen and the same factor count."""
    first, source = copied(saved_diffusion_run, tmp_path)
    run = dataclasses.replace(first, pretrained=str(source), source=SourceOptions(step="latest"), text=None,
                              model=ModelConfig(
                                  functools.partial(Unet, **dict(DEFAULT_MODEL_CONFIG))),
                              objective=ObjectiveConfig(functools.partial(DiffusionObjective)))
    task = TextToImage.from_run(str(source))

    objective = run.build()
    leaves_alike(objective.variables["params"], task.variables["params"])
    assert (objective.steps, objective.solver) == (task.steps, task.solver) == (2, Euler())
    trained(run, tmp_path, "from_run")
    recorded = DiffusionRunConfig.load(str(tmp_path / "runs" / "from_run"))
    assert recorded.pretrained == str(source)
    assert recorded.source.step == SavedRun.pinned(str(source)).step
    adapted, _ = trained(run, tmp_path, "adapted", lora=LoRA(rank=2, modules=("ada_proj",)),
                        trainer={"checkpoint_final": True})
    assert FROZEN in adapted.variables
    factors = sum(leaf.size for leaf in jax.tree.leaves(adapted.variables["params"]))
    assert 0 < factors < sum(leaf.size for leaf in jax.tree.leaves(task.variables["params"]))
    continuation = dataclasses.replace(run, pretrained=str(tmp_path / "runs" / "adapted"))
    continued, _ = trained(continuation, tmp_path, "from_adapted")
    assert FROZEN in continued.variables
    assert sum(leaf.size for leaf in jax.tree.leaves(continued.variables["params"])) == factors

    sized = load_diffusion_source(str(source), dtype="float32", size=task.inputs.sample.shape[:-1])
    assert sized.inputs.sample == task.inputs.sample
    larger = load_diffusion_source(str(source), dtype="float32", size=(8, 8))
    assert larger.inputs.sample == dataclasses.replace(task.inputs.sample, shape=(8, 8, 3))
    train, held = pictures()
    state, _ = trained(dataclasses.replace(run, data=captioned(train, 8, drawn=False),
                                           validation=captioned(held, 8, drawn=False)), tmp_path, "larger")
    assert int(state.step) == 1
    with pytest.raises(ValueError):
        released_run(source)


@pytest.fixture(scope="module")
def adapted_loop_run(tmp_path_factory):
    """A language model's run that trained an adapter over an implicitly looped decoder of two passes and
    saved: its root, its config and its state, trained once for the runs each cell reading it starts from
    it, under a root of their own each, which their mark keeps in one group (`shared_setup`)."""
    from dew.nn.backbones.decoder_stack import Loop

    root = tmp_path_factory.mktemp("adapted-loop")
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("XDG_CACHE_HOME", str(root / "cache"))
        # A fresh decoder states its loop in its model (a run's loop runs a checkpoint's block).
        looped = ModelConfig(functools.partial(CausalTransformer, emb_features=16, num_layers=1, num_heads=2,
                                               dtype="float32", loop=Loop(2, implicit=True, step_norm=False)))
        first = dataclasses.replace(lm(root, drawn=False), model=looped)
        adapter, _ = trained(first, root, "adapted", trainer={"checkpoint_final": True},
                             lora=LoRA(rank=2, modules=("q_proj",)))
    return root, first, adapter


@pytest.mark.shared_setup("adapted_loop_run")
@pytest.mark.parametrize("removed", [True, False], ids=["removed", "changed"])
def test_an_adapted_run_trains_its_factors_over_its_new_loop(adapted_loop_run, tmp_path, monkeypatch,
                                                             removed):
    """Removing the loop drops its theta; changing it broadcasts theta over the new later passes.
    The remaining base weights are frozen and unchanged; the new run updates the adapter alone."""
    from dew.config import REMOVED
    from dew.nn.backbones.decoder_stack import Loop

    root, first, adapter = adapted_loop_run
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    loop = None if removed else Loop(3, implicit=True, step_norm=False, theta_passes=3)
    run = dataclasses.replace(first, pretrained=str(root / "runs" / "adapted"),
                              source=SourceOptions(step="latest"),
                              loop=REMOVED if removed else loop,
                              model=ModelConfig(functools.partial(CausalTransformer, dtype="float32")))
    assert run.prepare().objective.model.loop == loop
    moved, _ = trained(run, tmp_path, "restarted")
    before, after = (named_leaves(state.variables[FROZEN]) for state in (adapter, moved))
    expected = {key: np.broadcast_to(value, (loop.steps - 1, *value.shape))
                if loop is not None and "loop_theta" in key else value
                for key, value in before.items() if loop is not None or "loop_theta" not in key}
    assert after.keys() == expected.keys()
    for key, values in expected.items():
        np.testing.assert_array_equal(after[key], values, err_msg=key)
    old, new = (named_leaves(state.variables["params"]) for state in (adapter, moved))
    assert old.keys() == new.keys() and any(np.any(new[key] != leaf) for key, leaf in old.items())
