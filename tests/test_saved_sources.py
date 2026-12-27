"""A run that starts from a saved Dew run (`--pretrained <run directory>`, ledger 2713): its source is the
release `dew export` writes of the run's checkpoint (`dew.interop.saved_sources`), or a diffusion run's
own sampling task, at the step its selection pins, which its record names."""

import contextlib
import dataclasses
import functools
import json
import shutil
from pathlib import Path

import jax
import numpy as np
import pytest
import run_kinds
from model_support import Doubled, Shifted, attending
from run_kinds import SEQ, captioned, decision, diffusion, lm, pictures, read, trained
from test_lm_recipe import write_token_files
from token_support import write_token_corpus

from dew.batch import FROZEN
from dew.config import Diagnostics, ObjectiveConfig, SourceOptions
from dew.config.diffusion import DEFAULT_MODEL_CONFIG, DiffusionRunConfig
from dew.data import presets
from dew.data.sources.tokens import TokenFiles
from dew.decision import Decide
from dew.decision.config import DecisionRunConfig, RowBudgets
from dew.inference import TextToImage
from dew.inference.tasks import SavedRun
from dew.interop.pretrained import Pretrained, load_diffusion_source
from dew.interop.releases import ReleasePlan
from dew.interop.saved_sources import export_run, released_run, run_plan
from dew.kernels import Kernels
from dew.lora import LoRA
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.backbones.unet import Unet
from dew.objectives.diffusion.objective import DiffusionObjective
from dew.registry import ModelConfig
from dew.sampling.solvers import Euler

QWEN = "tests/fixtures/hf/qwen38-dense-tiny"
"""A tiny causal source a fresh decision head and an LM run read, by its path in the repo."""


def windows(path):
    """An LM run's windows of a token store, eight a batch."""
    return read(TokenFiles(path).pipe(presets.lm, None, seq_len=SEQ, batch=None, pack=None).batch(8))


def over(source: str, root: Path, drawn: bool):
    """An LM run over `source`, its windows token files in the source's own tokenizer."""
    corpus = write_token_files(root / "source-tokens", 40 * SEQ, 8 * SEQ, tokenizer=source)
    model = ModelConfig(functools.partial(CausalTransformer, dtype="float32"))
    return dataclasses.replace(lm(root, drawn), model=model, pretrained=source, tokenizer=source,
                               data=windows(corpus.train), validation=windows(corpus.val))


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


@pytest.fixture(scope="module")
def native_release_run(tmp_path_factory):
    """A decision run whose head's format holds no backbone of its own family (Laya's fresh head, whose
    format holds ModernBERT alone, over Qwen 3.5's MoE text decoder), trained a step and saved: its root,
    its config, its directory and its state, trained once for the cells reading it, which their mark keeps
    in one group (`shared_setup`, row 11722: one cell training it and the run from it took 131 s cold)."""
    root = tmp_path_factory.mktemp("native-release")
    decoder = Path(__file__).parent / "fixtures" / "hf" / "qwen38-moe-tiny"
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("XDG_CACHE_HOME", str(root / "cache"))
        # A ticket and all three options fit in one short row. The step-specific calibration test
        # below fits temperatures, which neither native-release round trip uses.
        first = dataclasses.replace(decision(root, drawn=False), pretrained=str(decoder),
                                    rows=RowBudgets(max_len=256), validation=None, calibrate=False)
        state, _ = trained(first, root, "first", trainer={"checkpoint_final": True})
    return root, first, root / "runs" / "first", state


def continue_native(run, root, source, state):
    """Read the native weights once. Check the start of the very run that takes the next step."""
    trainer = dataclasses.replace(DecisionRunConfig.load(str(source)).trainer, name="second",
                                  checkpoint_dir=str(root / "runs"))
    prepared = dataclasses.replace(run, trainer=trainer).prepare()
    leaves_alike(prepared.objective.init(jax.random.key(0))["params"], state.variables["params"])
    second = prepared.train("second")
    assert int(second.step) == 1


@pytest.mark.shared_setup("native_release_run")
def test_a_decision_run_whose_head_holds_no_backbone_of_its_family_exports_as_its_native_release(
        native_release_run, monkeypatch, tmp_path):
    """Such a run exports as its native release, which a run naming it (`--pretrained <run>`) starts from
    as from the run's own task: its head and backbone the first run's final ones; loaded without its
    weights, it holds their shapes, its projections packed as its weights are (row 4776: the release's
    record states no dtypes a family's load reads, and the start raised KeyError)."""
    import uuid

    from dew._cli.main import main
    from dew.data.storage import Store
    from dew.decision import Choice, Decide
    from dew.decision.formats import format_unstated
    from dew.inference.tasks import saved_model

    root, first, source, state = native_release_run
    # The fixture's own cache, which its run and the run from it publish their release in.
    monkeypatch.setenv("XDG_CACHE_HOME", str(root / "cache"))
    assert format_unstated("laya", saved_model(SavedRun.pinned(str(source)).record, None).build()) is not None
    shapes = Pretrained.load(str(source), weights=False)
    assert all(isinstance(leaf, jax.ShapeDtypeStruct) for leaf in jax.tree.leaves(shapes.variables))
    run = DecisionRunConfig.cli(["--pretrained", str(source), "--source.step", "latest"], default=first)
    continue_native(run, root, source, state)
    recorded = DecisionRunConfig.load(str(root / "runs" / "second"))
    assert recorded.pretrained == str(source) and recorded.source.step == SavedRun.pinned(str(source)).step
    team = Choice("Which team?", {"billing": "payments", "technical": "outages", "sales": "pricing"})
    answer = Decide.from_run(str(root / "runs" / "second"))("charged twice", {"team": team})["team"]
    assert answer.probabilities.shape == (3,) and np.all(answer.probabilities > 0)

    # A remote destination has no atomic publish. Refusal must leave both stores empty.
    monkeypatch.chdir(tmp_path)
    remote = f"memory://export-{uuid.uuid4().hex}"
    with pytest.raises(ValueError):
        main(["export", str(source), remote])
    fs, path = Store(remote).resolve()
    assert not fs.exists(path) and not list(tmp_path.iterdir())
    assert main(["export", str(source), str(tmp_path / "local")]) == 0
    assert (tmp_path / "local").is_dir()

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


class Named(Decide):
    """A decision task whose reader names its encoder."""

    @classmethod
    def from_saved(cls, run, **placing):
        return dataclasses.replace(super().from_saved(run, **placing), named_encoder="named")


class ReadByPlugin(Exception):
    """A plugin's own bundle asked to read a run."""


class PluginBundle(Pretrained):
    """A plugin's kind of source, with a loader of its own."""

    @classmethod
    def from_saved(cls, run, **placing):
        raise ReadByPlugin


class SourceTask:
    """A plugin's saved task that names the bundle a run starts from its native release as, and publishes no
    release of its own."""

    @classmethod
    def from_saved(cls, run, **placing):
        return cls()

    @classmethod
    def source_kind(cls, run):
        return PluginBundle


class PluginTask(SourceTask):
    """One that publishes a release of its own too (`plan`)."""

    plan = ReleasePlan.__new__(ReleasePlan)

    @classmethod
    def unstated(cls, run):
        return None

    def release_plan(self):
        return self.plan


@contextlib.contextmanager
def counted_builds(monkeypatch):
    """The models built of their records meanwhile (`ModelConfig.build`)."""
    builds, build = [], ModelConfig.build
    with monkeypatch.context() as counted:
        counted.setattr(ModelConfig, "build",
                        lambda config, **derived: builds.append(config) or build(config, **derived))
        yield builds


@pytest.mark.shared_setup("native_release_run")
def test_a_decision_run_of_a_decoder_subclass_continues_from_its_native_release(native_release_run, tmp_path,
                                                                                 monkeypatch):
    """A decision run whose backbone is a looped decoder subclass (`Doubled` over the run's decoder, a loop
    of two passes), which no family's layout holds, loop or none, exports as its native release, which
    loads as the source a run continuing it starts from (`PretrainedDecision.from_saved`): its backbone the
    subclass, its loop kept, with its weights and as their shapes alone; a run started from it holds the
    run's final parameters, its head's among them, and trains; and its export is refused, no format holding
    the subclass (row 16008: the release laid the backbone out without its loop and took it through the
    bundle of a family's layout, which refused the subclass, so no run continued it). The run itself reads as
    the same kind of source, built by its own task's reader, a subclass's among them, and is refused as
    another kind before it exports. Under a plugin's task it is exported by that task's own plan and read by
    the bundle that task names (row 19550: a renamed method left such a task a generic release); under one
    that publishes no release, its release is its model's in its family's layout, which that bundle is refused
    before anything is exported (row 19567). A load at another cache size builds its backbone once, at that
    size (row 19569)."""
    from dew.decision import DecisionObjective
    from dew.decision.sources import PretrainedDecision
    from dew.inference.models import ReleasedRun
    from dew.inference.tasks import saved_model
    from dew.interop import PretrainedDecoder
    from dew.interop.saved_sources import RELEASES
    from dew.nn.backbones.decoder_stack import Loop
    from dew.registry import to_record

    root, first, source, state = native_release_run
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "unwritten"))
    for reader in (PretrainedDecoder.from_run, PretrainedDecoder.load):
        with pytest.raises(TypeError):
            reader(str(source))
    assert not (tmp_path / "unwritten" / "dew" / RELEASES).exists()
    with monkeypatch.context() as patch:
        patch.setattr(DecisionObjective, "saved_task", Named)
        read_back = Pretrained.from_run(str(source))
        patch.setattr(DecisionObjective, "saved_task", PluginTask)
        assert run_plan(SavedRun.pinned(str(source))) is PluginTask.plan
        with pytest.raises(ReadByPlugin):
            Pretrained.from_run(str(source))
        patch.setattr(DecisionObjective, "saved_task", SourceTask)
        with pytest.raises(ReadByPlugin):
            Pretrained.from_run(str(source))
        with pytest.raises(TypeError):
            PluginBundle.load(str(source))
        assert not (tmp_path / "unwritten" / "dew" / RELEASES).exists()
    assert isinstance(read_back, PretrainedDecision) and read_back.named_encoder == "named"
    monkeypatch.setenv("XDG_CACHE_HOME", str(root / "cache"))
    saved = SavedRun.pinned(str(source))
    subclass = ModelConfig(functools.partial(Doubled, **{**saved_model(saved.record, None).fields,
                                                         "loop": Loop(2)}))
    release = tmp_path / "release"
    export_run(dataclasses.replace(saved, record={**saved.record, "model": to_record(subclass, ModelConfig)}),
               release)
    run = ReleasedRun.of(str(release))
    shapes = PretrainedDecision.from_saved(dataclasses.replace(run, shapes=True))
    assert type(shapes.model) is Doubled
    capacity = 2 * shapes.model.max_seq_len
    with counted_builds(monkeypatch) as builds:
        loaded = PretrainedDecision.load(str(release), max_seq_len=capacity)
    assert type(loaded.model) is Doubled and loaded.model.loop == Loop(2)
    assert loaded.model.max_seq_len == capacity and len(builds) == 1
    assert all(isinstance(leaf, jax.ShapeDtypeStruct) for leaf in jax.tree.leaves(shapes.variables))
    with pytest.raises(ValueError):
        loaded.export()
    continued = DecisionRunConfig.cli(["--pretrained", str(release)], default=first)
    continue_native(continued, tmp_path, source, state)
    # Asked for as another kind of source, it is refused off its record: no weight is left here to read.
    for weights in release.glob("*.safetensors"):
        weights.unlink()
    with pytest.raises(TypeError):
        PretrainedDecoder.load(release)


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


def test_a_steps_release_carries_each_source_its_run_holds_a_copy_of(tmp_path):
    """The files a native release of a step carries (`step_records`) hold the run's copy of each source its
    declaration names the files of, a media processor's whose files are not its tokenizer's (one that runs
    its source's own code holds those modules too) as its tokenizer's, so its release reloads the processor
    with its source gone (row 15512: they held the tokenizer's copy alone)."""
    from dew._records import JSON, record
    from dew.data.text import held_place, pin_files
    from dew.inference.tasks import hold_sources
    from dew.interop.saved_sources import step_records
    from dew.interop.sources import SourceReference
    from dew.registry import to_record

    source = tmp_path / "processor"
    source.mkdir()
    (source / "preprocessor_config.json").write_text(json.dumps({"image_processor_type": "Custom"}))
    (source / "processing_custom.py").write_text("PROCESSED = True\n")
    pinned, _ = pin_files(str(source), ("*.json", "*.py"))
    files = {str(name): str(digest) for name, digest in record(pinned["files"], "files").items()}
    artifact: dict[str, JSON] = {
        "objective": "decision", "processor_files": dict(files),
        "processor": to_record(SourceReference(str(source), remote_code=True), SourceReference)}
    run = str(tmp_path / "run")
    hold_sources(artifact, run, None)
    carried = {str(path) for path in step_records(artifact, run, 1)}
    assert {str(held_place(run, files) / name) for name in files} <= carried


def joint_flags() -> list[str]:
    """A chat-format decision run's flags: a joint head over Qwen 3.5's chat backbone, its rows framed as a
    conversation by the backbone's chat template."""
    from run_kinds import QWEN_TINY

    return ["--pretrained", str(QWEN_TINY), "head:joint-shape", "--head.width", "16",
            "--head.routing-layers", "1", "--head.layers", "1", "--head.heads", "2",
            "--head.feedforward", "32", "--rows.max-len", "768"]


TEAM = {"billing": "payments", "technical": "outages", "sales": "pricing"}
"""The question the chat-format decision runs answer, `Choice("Which team?", TEAM)`."""


@attending("xla")
def test_a_media_decision_run_resumes_and_serves_with_its_release_gone(tmp_path, monkeypatch):
    """A decision run started from a release whose backbone ships a media processor (a joint head beside
    Qwen 3.5's chat backbone, its image processor with it) holds that processor's files as it holds its
    tokenizer's, so with the release gone it resumes and trains its second step, and its task loads, its
    processor read from the run's copy (row 15383: the processor was read from the release it recorded,
    which a resume and a load needed in place). Its weights average with a copy of it saved as runs were
    before they recorded the processor's files (`processor_files` absent), and with a copy recording the
    processor at another path holding the same files: one processor, its files read from the source the copy
    records, wherever that is (row 15501: the records differed, the soup refused them as two models); a
    copy recording another folder of those files is another processor, refused.
    """
    from run_kinds import QWEN_TINY

    from dew.checkpoints import NotOneModel
    from dew.decision import Decide

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    release = tmp_path / "release"
    release.mkdir()
    joint = Path(__file__).parent / "fixtures" / "joint_checkpoint" / "tiny"
    for part in [*QWEN_TINY.iterdir(), joint / "joint_head_config.json", joint / "joint_head.safetensors"]:
        (release / part.name).symlink_to(part.resolve())
    run = DecisionRunConfig.cli(["--pretrained", str(release), "--rows.max-len", "768"],
                                default=decision(tmp_path, drawn=False))
    trained(run, tmp_path, "media", trainer={"name": "media", "checkpoint_final": True})
    assert Decide.from_run(str(tmp_path / "runs" / "media")).processor is not None
    earlier = tmp_path / "runs" / "earlier"
    shutil.copytree(tmp_path / "runs" / "media", earlier)
    [metadata] = earlier.glob("*/_CHECKPOINT_METADATA")
    stated = json.loads(metadata.read_text())
    assert stated["custom_metadata"]["artifact"].pop("processor_files")
    metadata.write_text(json.dumps(stated))
    # And with a copy whose processor is the same files at another path, as a run started from a copy of
    # the release records it: one processor, wherever its source is.
    elsewhere = tmp_path / "runs" / "elsewhere"
    shutil.copytree(tmp_path / "runs" / "media", elsewhere)
    copied = shutil.copytree(release, tmp_path / "copied-release")
    [metadata] = elsewhere.glob("*/_CHECKPOINT_METADATA")
    stated = json.loads(metadata.read_text())
    stated["custom_metadata"]["artifact"]["processor"]["name"] = str(copied)
    metadata.write_text(json.dumps(stated))
    soup = Decide.averaged([str(tmp_path / "runs" / "media"), str(earlier), str(elsewhere)])
    assert soup.processor is not None
    # A copy recording the processor of another folder of the same files is another processor.
    stated["custom_metadata"]["artifact"]["processor"]["subfolder"] = "other"
    metadata.write_text(json.dumps(stated))
    with pytest.raises(NotOneModel):
        Decide.averaged([str(tmp_path / "runs" / "media"), str(elsewhere)])
    shutil.move(release, tmp_path / "moved")
    trained(run, tmp_path, "media", trainer={"name": "media", "steps": 2, "checkpoint_final": True})
    task = Decide.from_run(str(tmp_path / "runs" / "media"))
    assert task.weights.step == 2 and task.processor is not None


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


@attending("xla")
@pytest.mark.mesh(devices=8)
@pytest.mark.shared_setup("saved_chat_run")
def test_a_run_from_a_saved_chat_format_decision_run_loads_its_head_or_draws_a_new_one(saved_chat_run,
                                                                                      monkeypatch):
    """A continuation of a saved chat-format decision run starts at its head and its backbone, trains a step,
    records the run it started from, and answers; one requesting a new head starts at the backbone and at
    that head as drawn over the base."""
    from dew.decision import Choice, Decide

    root, first, source, state = saved_chat_run
    monkeypatch.setenv("XDG_CACHE_HOME", str(root / "cache"))
    trainer = dataclasses.replace(DecisionRunConfig.load(str(source)).trainer, name="inherited")

    def continuing(*flags: str):
        return dataclasses.replace(DecisionRunConfig.cli(
            ["--pretrained", str(source), "--source.step", "latest", *flags],
            default=decision(root, drawn=False)), trainer=trainer)

    inherited = continuing("--rows.max-len", "768")
    for run, head in ((inherited, state.variables), (continuing(*joint_flags()[2:]), started(first))):
        start = started(run)["params"]
        leaves_alike(start["backbone"], state.variables["params"]["backbone"])
        leaves_alike(start["head"], head["params"]["head"])
    assert int(inherited.prepare().train("inherited").step) == 1
    directory = source.with_name("inherited")
    recorded = DecisionRunConfig.load(str(directory))
    assert recorded.pretrained == str(source) and recorded.source.step == SavedRun.pinned(str(source)).step
    team = {"team": Choice("Which team?", TEAM)}
    probabilities = Decide.from_run(str(directory))("charged twice", team)["team"].probabilities
    assert probabilities.shape == (3,) and np.all(probabilities > 0)


@attending("reference")
@pytest.mark.mesh(devices=3)
@pytest.mark.parametrize("component", ["backbone", "head"])
def test_a_joint_head_preserves_its_ternary_projections_and_calibration(tmp_path, component):
    """The release keeps the activation rule in either component, even without the run. A task over a live
    state, whose three devices hold its host token table padded past the vocabulary, releases the table's
    own rows, and that release answers alike."""
    import jax.numpy as jnp
    import optax
    from decision_support import brief_joint_row, fitted

    from dew.batch import unboxed
    from dew.checkpoints import Checkpoints
    from dew.data.text import HFTokenizer
    from dew.decision import Choice, DecisionObjective, Example, JointSchemaHead, Specials
    from dew.decision.calibration import Calibration, Temperatures
    from dew.distributed.placement import Layout, MeshSpec
    from dew.nn.kernels.formats import TernaryWeights
    from dew.quantization import QUANTIZATION
    from dew.state import TrainState
    from dew.training import Trainer, TrainerAdvanced

    fixtures = Path(__file__).parent / "fixtures" / "hf"
    tokenizer = HFTokenizer(str(fixtures / "qwen38-dense-tiny"), local_files_only=True)
    decoder = Pretrained.load(fixtures / "qwen3-tiny", dtype="bfloat16")
    question = {"team": Choice("Team?", {"A": "fees", "B": "sales"})}
    layout = fitted(brief_joint_row(), tokenizer, Specials.of(tokenizer),
                    [Example("refund", question, {"team": "A"})])
    model = decoder.model.clone(emb_features=256, head_dim=64, vocab_size=tokenizer.vocab_size,
                                max_seq_len=layout.max_len)
    deciding = functools.partial(
        DecisionObjective, model, tokenizer=tokenizer, layout=layout,
        head=JointSchemaHead(256, width=16, routing_layers=1, layers=1, heads=2, feedforward=32))
    objective = deciding()
    variables = unboxed(objective.init(jax.random.key(1)))
    params = variables["params"][component]
    if component == "backbone":
        key = TernaryWeights.of(params["layers_0"]["self_attn"].pop("k_proj")["kernel"])
        packed = {"layers_0": {"self_attn": {"k_proj": {"kernel": key}}}}
    else:
        memory = TernaryWeights.of(params.pop("memory_projection")["kernel"])
        packed = {"memory_projection": {"kernel": memory}}
    variables[QUANTIZATION] = {component: packed}
    one = jnp.asarray(1, jnp.int32)
    state = TrainState(step=one, microstep=one, updates=one, variables=variables, opt_state=(),
                       ema=None, key=jax.random.key(0), scale=None, window_size=one)
    root, release = tmp_path / "run", tmp_path / "release"
    with Checkpoints(str(root)) as checkpoints:
        checkpoints.save(1, state, artifact=objective.inference_record(), tokenizer=tokenizer)
    saved = SavedRun.pinned(str(root))
    # Compare both tasks on the same device. A run's default placement
    # spans the mesh while a release without a mesh uses one device.
    task = Decide.from_saved(saved, dtype="bfloat16", on_host=True)
    if component == "backbone":
        export_run(saved, release)
    else:
        task = dataclasses.replace(task, calibration=Calibration(Temperatures(default=1.75)))
        task.save_pretrained(release)
    expected = task("refund", question)["team"].probabilities
    shutil.rmtree(root)
    restored = Decide.from_pretrained(release, dtype="bfloat16")
    np.testing.assert_array_equal(restored("refund", question)["team"].probabilities, expected)

    trained = deciding(variables=variables)
    hosted = Layout(min_shard=1, tolerance=1.0, host_parameters=("params/backbone/embed_tokens/embedding",))
    placed = Trainer(trained, optax.sgd(0.1), key=3, mesh=MeshSpec(fsdp=3).build(jax.devices()[:3]),
                     advanced=TrainerAdvanced(layout=hosted)).place()[0]

    def rows(tree) -> int:
        return tree["params"]["backbone"]["embed_tokens"]["embedding"].shape[0]

    assert (rows(variables), rows(placed.variables)) == (289, 291)
    dataclasses.replace(trained.pipeline(placed), calibration=task.calibration).save_pretrained(
        tmp_path / "live")
    live = Decide.from_pretrained(tmp_path / "live", dtype="bfloat16")
    assert rows(live.variables) == 289
    np.testing.assert_array_equal(live("refund", question)["team"].probabilities, expected)


@pytest.mark.mesh(devices=8)
def test_a_run_whose_mixture_no_family_writes_exports_and_loads_back_answering_as_its_run(tmp_path):
    """A language model run whose decoder routes one layer of two through a mixture of experts exports
    through `dew export`, in its family's source layout where one states the model and as its native
    release, stating why, where none does (export review #1), and `dew.pipeline` loads the release back
    answering as the run's own task, where the export was refused."""
    from option_witness import answered_alike, answers

    from dew._cli.main import main
    from dew.inference.loading import pipeline
    from dew.inference.models import ReleasedRun
    from dew.inference.tasks import SavedRun, TextGeneration, saved_model
    from dew.interop.layouts import source_layout

    routed = ModelConfig(functools.partial(CausalTransformer, emb_features=16,
                                           num_layers=2, num_heads=2, mlp_features=32, dtype="float32",
                                           mixture={"experts": 4, "top_k": 2, "layers": [1]}))
    trained(dataclasses.replace(lm(tmp_path, drawn=False), model=routed), tmp_path, "routed",
            trainer={"checkpoint_final": True})
    run, release = tmp_path / "runs" / "routed", tmp_path / "release"
    assert main(["export", str(run), str(release)]) == 0
    # The release is the one the family's layout answers for the model: its source layout, or the native
    # release stating the layout's reason.
    layout = source_layout(saved_model(SavedRun.pinned(str(run)).record, None).build())
    if layout:
        assert (release / "config.json").is_file()
    else:
        assert ReleasedRun.of(release).unstated == layout.reason
    assert answered_alike(answers(pipeline(str(release))), answers(TextGeneration.from_run(str(run))))


@pytest.mark.mesh(devices=8)
def test_a_lettered_run_over_a_qwen35_backbone_exports_a_release_a_run_starts_from(tmp_path, monkeypatch):
    """`dew export` of a lettered decision run over a Qwen3.5 text backbone (qwen3_5_text, its delta
    nets' geometry and its rotary's fraction the generic export writes none of) writes a release that
    loads: a run started from it starts at every leaf a run started from the saved run does, bit for bit
    (ledger 4533's repro through its public path, row 4563)."""
    monkeypatch.chdir(Path(__file__).resolve().parents[1])
    first = dataclasses.replace(run_kinds.lettered(tmp_path, drawn=False), pretrained=QWEN)
    trained(first, tmp_path, "first", trainer={"checkpoint_final": True})
    source = tmp_path / "runs" / "first"
    exported = tmp_path / "exported"
    export_run(SavedRun.pinned(str(source)), exported)
    assert json.loads((exported / "config.json").read_text())["model_type"] == "qwen3_5_text"

    def starting(pretrained, *flags: str):
        run = DecisionRunConfig.cli(["--pretrained", str(pretrained), *flags], default=first)
        # The saved run and its release are each the run's decision task whole, its head among it and its
        # backbone no wrapper's: a run from either reads it as it is (no fresh head, no text_only).
        return started(dataclasses.replace(run, head=None, source=dataclasses.replace(run.source,
                                                                                      text_only=False)))

    leaves_alike(starting(source, "--source.step", "latest"), starting(exported))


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


def test_a_run_resumes_under_another_kernel_choice_and_refuses_its_experts_packed_otherwise(tmp_path):
    """A run over an MXFP4 GPT-OSS source, its experts decoded, resumes on another kernel for its attention
    (`RunConfig.kernels`, overridable on whatever hardware the resume lands on, training.md) and trains a
    step past its saved one (`RESUMABLE`); a resume asking its experts packed, whose banks are no trainable
    parameters and hold no optimizer moments, is refused before it restores or writes its record
    (`check_resume`; the promotion's review: it passed the check and failed at restore)."""
    from test_hf_decoder_moe import _mxfp4_gpt_oss

    source = _mxfp4_gpt_oss(tmp_path / "source")
    # A tokenizer whose ids fit the source's 96, which its fixture carries none of, as its own, and windows
    # of ids it holds.
    for name in ("tokenizer.json", "tokenizer_config.json"):
        shutil.copy(Path(__file__).parent / "fixtures" / "hf" / "dory-tiny" / name, source / name)
    ids = np.random.default_rng(0).integers(1, 56, (2, 40 * SEQ))
    corpus = write_token_corpus(tmp_path / "held-tokens", ids[0], ids[1, :8 * SEQ], tokenizer=str(source),
                                vocab_size=96)
    first = dataclasses.replace(over(str(source), tmp_path, drawn=False), data=windows(corpus.train),
                                validation=windows(corpus.val),
                                diagnostics=Diagnostics(kernels=Kernels(attention="reference")))
    trained(first, tmp_path, "run", trainer={"name": "run", "checkpoint_final": True})
    rerun = dataclasses.replace(first, diagnostics=Diagnostics(kernels=Kernels(attention="xla")))
    again, _ = trained(rerun, tmp_path, "run",
                       trainer={"name": "run", "steps": 2, "checkpoint_final": True})
    assert int(again.step) == 2
    record = (tmp_path / "runs" / "run" / "run.json").read_text()
    packed = dataclasses.replace(first, source=dataclasses.replace(first.source, packed_weights=True))
    with pytest.raises(ValueError):
        trained(packed, tmp_path, "run", trainer={"name": "run", "steps": 3,
                                                  "checkpoint_final": True})
    assert (tmp_path / "runs" / "run" / "run.json").read_text() == record


@pytest.mark.mesh(devices=8)
@pytest.mark.shared_setup("saved_decision_run")
def test_a_saved_decision_runs_step_reads_the_calibration_fitted_on_it_after_a_later_one_is(
        tmp_path, saved_decision_run):
    """A decision run calibrated at its first step and trained on, calibrated again at its second, reads
    each step with the calibration fitted on it (`Decide.save` keeps each, `CALIBRATIONS`, and a latest an
    earlier Dew kept alone by its own weights before replacing it): a reader pinned to the first step, a
    run started from it among them, loads it after the second was fitted, where only the latest was kept
    and refused it (rows 3865, 3877)."""
    import shutil

    from dew.decision.calibration import Calibration
    from dew.decision.task import Decide
    from dew.registry import from_record

    first, source = copied(saved_decision_run, tmp_path)
    read = SavedRun.pinned(str(source)).step
    # The run as a Dew that kept no calibration by step left it: its latest alone, which the next fit
    # keeps by its own weights before it replaces it (row 3877).
    shutil.rmtree(source / "calibrations")
    trained(first, tmp_path, "first", trainer={"name": "first", "steps": 2,
                                               "checkpoint_final": True})
    later = SavedRun.pinned(str(source)).step
    assert later != read
    tasks = {step: Decide.from_saved(SavedRun.pinned(str(source), step)) for step in (read, later)}
    from dew.decision.task import step_calibrations

    for step, task in tasks.items():
        assert task.weights is not None and task.weights.step == step
        (kept,) = step_calibrations(str(source), step)
        assert task.calibration == from_record(Calibration, json.loads(kept.read_text())["calibration"])
    # A run started from the first step trains, as `dew train --pretrained <run> --source.step` starts it
    # (row 3880).
    pinned = DecisionRunConfig.cli(["--pretrained", str(source), "--source.step", str(read)], default=first)
    trained(pinned, tmp_path, "from_first", trainer={"checkpoint_final": True})
    assert DecisionRunConfig.load(str(tmp_path / "runs" / "from_first")).source.step == read
    # The release of the first step is written again where its own calibration changes, the run's latest
    # as it was (`released_run`'s fingerprint holds the step's calibrations).
    release = released_run(source, step=read)
    (kept,) = step_calibrations(str(source), read)
    changed = json.loads(kept.read_text())
    changed["name"] = "recalibrated"
    kept.write_text(json.dumps(changed))
    assert released_run(source, step=read) != release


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


def test_a_gated_runs_resume_keeps_the_exit_weight_its_record_states(tmp_path):
    """A fresh gate trains even without an explicit exit weight. Resume honors the saved weight,
    whether absent, derived, or named explicitly by an earlier writer."""
    from run_kinds import scalars, trained_record

    from dew.config import RunConfig
    from dew.config.lm import LMRunConfig
    from dew.nn.backbones.decoder_stack import Loop
    from dew.nn.backbones.looping import EXIT_ENTROPY
    from dew.objectives.lm.objective import LMObjective
    from dew.objectives.rl.preference import DPOObjective

    gated = ModelConfig(functools.partial(CausalTransformer, emb_features=16, num_layers=1, num_heads=2,
                                          dtype="float32", loop=Loop(2, exit_gate=True, step_norm=False)))
    run = dataclasses.replace(lm(tmp_path, drawn=False), model=gated)
    later = tmp_path / "runs" / "later"
    state, _ = trained(run, tmp_path, "later", trainer={"name": "later", "checkpoint_final": True})
    assert np.any(np.asarray(state.variables["params"]["early_exit_gate"]["kernel"]) != 0)
    recorded = RunConfig.load(str(later)).objective
    assert "exit_entropy" not in recorded.fields and recorded.defaults["exit_entropy"] == EXIT_ENTROPY
    weighed = ObjectiveConfig(functools.partial(LMObjective, pass_weights="mean"))
    assert int(trained(dataclasses.replace(run, objective=weighed), tmp_path, "weighed")[0].step) == 1
    assert isinstance(run, LMRunConfig)
    model = CausalTransformer(vocab_size=64, **dict(gated.fields))
    preferring = dataclasses.replace(run, objective=ObjectiveConfig(functools.partial(DPOObjective)))
    assert preferring.fresh_gate(model) == {}

    earlier = later.with_name("earlier")
    unweighed = ObjectiveConfig(functools.partial(LMObjective, exit_entropy=None))
    trained(dataclasses.replace(run, objective=unweighed), tmp_path, "earlier",
            trainer={"checkpoint_final": True})
    record = RunConfig.load(str(earlier))
    dataclasses.replace(record, objective=record.objective.without_fields("exit_entropy")).save(str(earlier))
    for name in ("named", "stated"):
        directory = later.with_name(name)
        shutil.copytree(later, directory)
        record = RunConfig.load(str(directory))
        objective = (record.objective.with_fields(exit_entropy=EXIT_ENTROPY) if name == "stated"
                     else record.objective)
        named = dataclasses.replace(record.trainer, name=name)
        dataclasses.replace(record, objective=objective, trainer=named).save(str(directory))
        resumed, _ = trained(run, tmp_path, name,
                             trainer={"name": name, "steps": 2, "checkpoint_final": True})
        assert int(resumed.step) == 2
    for directory in (earlier, later):
        assert max(scalars(trained_record(directory, {"trainer.steps": 2}))) == 2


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


def test_a_removed_loops_own_modules_leave_its_adapter_and_its_other_targets_stay(tmp_path, monkeypatch):
    """An adapter over a looped decoder targeting a projection besides the loop's own exit gate, its loop
    removed (`_unlooped`): the gate's target leaves with the gate and the other stays, bound to the decoder
    without the loop; an adapter targeting the gate alone is refused, none of its targets left to train
    (#5449's confirm pass: the gate's binding refused the source, its other target trainable)."""
    from dew.config import _unlooped
    from dew.nn.backbones.decoder_stack import Loop

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    gated = Loop(2, implicit=True, exit_gate=True, step_norm=False)
    looped = ModelConfig(functools.partial(CausalTransformer, emb_features=16, num_layers=1, num_heads=2,
                                           dtype="float32", loop=gated))
    trained(dataclasses.replace(lm(tmp_path, drawn=False), model=looped), tmp_path, "gated",
            trainer={"checkpoint_final": True})
    loaded = Pretrained.load(str(tmp_path / "runs" / "gated"))
    adapted = loaded.adapt(LoRA(rank=2, modules=("q_proj", "early_exit_gate")), key=0)
    assert adapted.adapter is not None and ("params", "early_exit_gate") in adapted.adapter.targets
    unlooped = _unlooped(adapted)
    assert unlooped.model.loop is None and unlooped.adapter is not None
    targets = sorted(unlooped.adapter.targets)
    assert targets and all(path[-1] == "q_proj" for path in targets), targets
    held = [jax.tree_util.keystr(path) for path, _ in jax.tree_util.tree_leaves_with_path(unlooped.variables)]
    assert not any("early_exit_gate" in name or "loop_theta" in name for name in held)
    with pytest.raises(ValueError):
        _unlooped(loaded.adapt(LoRA(rank=2, modules=("early_exit_gate",)), key=0))


def test_a_looped_decision_adapter_run_and_the_runs_it_starts_train_its_factors_and_leave_its_base_unmoved(
        tmp_path, monkeypatch):
    """A decision run training a LoRA adapter over a fresh looped backbone (an implicit loop, its θ drawn
    fresh) holds its backbone's base weights frozen apart (`FROZEN`): a training step leaves every base weight
    as the checkpoint holds it and moves the adapter's factors; and so does a run started from that run
    (`--pretrained <run>`, naming no adapter of its own), its backbone looped as the run's or its loop
    removed (REMOVED). Its loop no family's layout writes, the run starts from its native release, its task's
    bundle carrying the adapter (`PretrainedDecision.of`; row 15718: the bundle thawed its backbone, so the
    run trained its base); an unlooped run's release is its family's, the factors merged."""
    from dew.config import REMOVED
    from dew.nn.backbones.decoder_stack import Loop

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    adapted_loop = Loop(2, implicit=True, step_norm=False)
    first = dataclasses.replace(decision(tmp_path, drawn=False), lora=LoRA(rank=2, modules=("q_proj",)),
                                loop=adapted_loop, calibrate=False)

    def stepped(run, name: str, **fields):
        # The run's first variables and its state after a training step: the base unmoved, the factors
        # moved.
        started = run.prepare().objective.init(jax.random.key(0))
        state, _ = trained(run, tmp_path, name, **fields)
        assert FROZEN in started and FROZEN in state.variables, (started.keys(), state.variables.keys())
        base, held = named_leaves(started[FROZEN]), named_leaves(state.variables[FROZEN])
        assert base and set(held) == set(base), sorted(set(held) ^ set(base))[:8]
        trains = named_leaves(state.variables["params"])
        assert not [each for each in trains
                    if "backbone" in each and "lora_" not in each and "loop_theta" not in each]
        for each, leaf in base.items():
            np.testing.assert_array_equal(held[each], leaf, err_msg=each)
        factors = {each: leaf for each, leaf in trains.items() if "lora_B" in each}
        drawn = named_leaves(started["params"])
        assert factors and all(np.any(leaf != drawn[each]) for each, leaf in factors.items()), sorted(factors)
    stepped(first, "adapted", trainer={"checkpoint_final": True})
    for loop in (None, REMOVED):
        later = DecisionRunConfig.cli(["--pretrained", str(tmp_path / "runs" / "adapted"), "--source.step",
                                       "latest"], default=dataclasses.replace(first, loop=loop, lora=None))
        backbone = later.prepare().objective.model.backbone
        assert backbone.loop == (adapted_loop if loop is None else None)
        stepped(later, f"from_adapted_{loop}")


def test_a_fresh_run_adapting_a_looped_decoders_exit_gate_trains_its_factors(tmp_path):
    """A fresh language model's run training LoRA on a looped decoder's exit gate, a one-feature kernel
    ([emb, 1]), beside a projection, draws the gate's factors at the shapes its adapted module declares
    (`lora_A` [emb, rank], `lora_B` [rank, 1]) and trains them, its base frozen (row 15728: the draw read
    the kernel as all input, `lora_A` [emb, 1, rank], and the run was refused at its first draw)."""
    from dew.nn.backbones.decoder_stack import Loop
    from dew.nn.backbones.looping import EXIT_ENTROPY
    from dew.objectives.lm.objective import LMObjective

    gated = ModelConfig(functools.partial(CausalTransformer, emb_features=16, num_layers=1, num_heads=2,
                                          dtype="float32", loop=Loop(2, exit_gate=True, step_norm=False)))
    # The exit objective, which trains the gate, stated: a fresh model's loop is its own, not the run's.
    objective = ObjectiveConfig(functools.partial(LMObjective, exit_entropy=EXIT_ENTROPY))
    state, _ = trained(dataclasses.replace(lm(tmp_path, drawn=False), model=gated, objective=objective),
                       tmp_path, "gated", lora=LoRA(rank=2, modules=("q_proj", "early_exit_gate")))
    assert FROZEN in state.variables
    gate = state.variables["params"]["early_exit_gate"]
    assert (np.shape(gate["lora_A"]), np.shape(gate["lora_B"])) == ((16, 2), (2, 1))
    assert np.any(np.asarray(gate["lora_B"]) != 0)


def test_a_decision_run_whose_backbone_loops_starts_the_next_with_or_without_its_loop_and_refuses_its_export(
        tmp_path, monkeypatch):
    """A decision run whose backbone runs a loop no family's layout holds (an implicit loop over its whole
    stack, its θ a parameter of its own, which Laya's config cannot state) starts a run naming it
    (`--pretrained <run>`) from its native release as from its task (`PretrainedDecision.of`): the backbone
    looped as it trained, every parameter the first run's final one, its loop's trained θ among them. Its
    release bundle is laid out as the decoder the loop repeats, carrying the looped model
    (`PretrainedDecoder.carrying`), and its export, which would write that decoder without its loop, is
    refused, the decoder alone being one a family writes. A bundle of a looped backbone was refused as it
    was built, so no run could start from such a run. A run that removes the loop (REMOVED) starts from the
    decoder it repeats, the loop's θ dropped and every other parameter the first run's, trains, and exports
    as that decoder: no setting removed it, `loop=None` keeping it and one pass keeping its θ."""
    from flax.traverse_util import flatten_dict, unflatten_dict

    from dew.config import REMOVED
    from dew.decision.sources import PretrainedDecision
    from dew.inference.tasks import saved_model
    from dew.interop.decoder_parts import ExportRefused
    from dew.interop.layouts import Unwritable, source_layout
    from dew.nn.backbones.decoder_stack import Loop

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    loop = Loop(2, implicit=True, step_norm=False)
    first = dataclasses.replace(decision(tmp_path, drawn=False), loop=loop, calibrate=False)
    state, _ = trained(first, tmp_path, "first", trainer={"checkpoint_final": True})
    source = tmp_path / "runs" / "first"
    looped = saved_model(SavedRun.pinned(str(source)).record, None).build()
    assert looped.loop == loop and isinstance(source_layout(looped), Unwritable)
    (theta,) = [leaf for path, leaf in jax.tree_util.tree_leaves_with_path(state.variables["params"])
                if "loop_theta" in jax.tree_util.keystr(path)]
    assert np.any(np.asarray(theta) != 0)
    # The run states no loop of its own: its backbone loops as its start does.
    run = DecisionRunConfig.cli(["--pretrained", str(source), "--source.step", "latest"],
                                default=dataclasses.replace(first, loop=None))
    started = run.prepare()
    assert started.objective.model.backbone.loop == loop
    leaves_alike(started.objective.init(jax.random.key(0))["params"], state.variables["params"])
    released = Pretrained.load(str(source))
    assert isinstance(released, PretrainedDecision) and released.model.loop == loop
    with pytest.raises(ExportRefused):
        released.export()
    assert not isinstance(source_layout(released.model.with_loop(None)), Unwritable)
    # A run that removes the loop: its record keeps the choice, and its backbone runs its stack once.
    plain = DecisionRunConfig.cli(["--pretrained", str(source), "--source.step", "latest"],
                                  default=dataclasses.replace(first, loop=REMOVED))
    started = plain.prepare()
    assert started.objective.model.backbone.loop is None
    kept = {path: leaf for path, leaf in flatten_dict(dict(state.variables["params"])).items()
            if "loop_theta" not in path}
    leaves_alike(started.objective.init(jax.random.key(0))["params"], unflatten_dict(kept))
    trained(plain, tmp_path, "unlooped", trainer={"checkpoint_final": True})
    assert DecisionRunConfig.load(str(tmp_path / "runs" / "unlooped")).loop == REMOVED
    unlooped = Pretrained.load(str(tmp_path / "runs" / "unlooped"))
    assert unlooped.model.loop is None and unlooped.export()


def test_a_source_takes_a_model_holding_a_field_no_record_writes_in_its_place():
    """A source's model replaced by one alike that holds a field no record writes (a callable initializer)
    and no wrapper is taken in its place (`Pretrained.with_model`), its adapter, none, read off the
    wrappers its class was made in alone (row 15840: the boundary recorded every field of the model and
    refused it)."""
    import jax.numpy as jnp
    from flax import linen as nn

    from dew.interop.pretrained import Pretrained

    model = nn.Dense(1)
    variables = model.init(jax.random.key(0), jnp.zeros((1, 1), jnp.int32))
    source = Pretrained(model, variables, None, {}, None, {})
    replaced = nn.Dense(1, kernel_init=lambda key, shape, dtype: jnp.zeros(shape, dtype))
    taken = source.with_model(replaced, key=0)
    assert taken.model is replaced and taken.adapter is None


@pytest.mark.mesh(devices=8)
@pytest.mark.shared_setup("saved_decision_run")
def test_a_source_held_packed_takes_a_looped_model_in_its_place(tmp_path, monkeypatch, saved_decision_run):
    """A saved decision run's backbone held as it serves (`Pretrained.packed`: its projections packed,
    `qkv_proj`, `gate_up_proj`) takes a model looping its layers in its place (`with_model`, as a run that
    states a loop on a saved run starts): the source is read as training reads it, the model's own tree
    (`projections.unpacked`), so every parameter it held is the looped source's, each packed group's
    members split back, and the loop's own θ drawn fresh beside them, where its packed groups, which the
    looped model declares none of, refused it, as they refused the loaded model itself."""
    from flax.traverse_util import flatten_dict

    from dew.nn.backbones.decoder_stack import Loop

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    _, source = saved_decision_run
    loaded = Pretrained.load(str(source))
    served = loaded.packed()
    held = {"/".join(path) for path in flatten_dict(dict(served.variables["params"]))}
    assert any("qkv_proj" in name or "gate_up_proj" in name for name in held), sorted(held)[:8]
    assert served.with_model(served.model, key=0).variables.keys() == loaded.variables.keys()
    loop = Loop(2, implicit=True, step_norm=False)
    looped = served.with_model(served.model.with_loop(loop), key=0)
    params, before = (flatten_dict(dict(source.variables["params"])) for source in (looped, loaded))
    drawn = set(params) - set(before)
    assert drawn and all("loop_theta" in "/".join(path) for path in drawn), sorted(drawn)[:8]
    for path, leaf in before.items():
        np.testing.assert_array_equal(np.asarray(params[path]), np.asarray(leaf), err_msg="/".join(path))


def test_a_release_record_of_another_shape_is_refused():
    from dew.interop.saved_sources import Held

    held = Held("/runs/first", 3, None)
    record = {"run": "/runs/first", "step": 3, "ema": None}
    assert held.record() == record and Held.read(record) == held
    for invalid in ("latest", True, None, [3], {"function": "dew.registry:to_record"}):
        with pytest.raises(ValueError):
            Held.read({**record, "step": invalid})
    for invalid_record in ({**record, "ema": "false"}, {"run": "/runs/first", "step": 3}):
        with pytest.raises(ValueError):
            Held.read(invalid_record)
