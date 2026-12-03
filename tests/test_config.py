"""RunConfig: the typed record of a run, its round trip, and what it builds."""

import dataclasses
import functools
import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from affine_run import Counting
from diffusion_support import images_of

from dew import registry
from dew.config import RunConfig, TrainerConfig
from dew.data.dataset import Loader
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.backbones.uvit import UViT
from dew.optim import Adam, AdamW, OptimConfig
from dew.registry import Aliases, ModelConfig
from dew.training import Checkpoints, Layout, MeshSpec, TrainerAdvanced


def test_the_cli_parses_the_mesh_and_the_layout_over_a_runs_model_and_chain():
    default = RunConfig(data=images_of("tfds://oxford_flowers102", 64),
                        model=ModelConfig(functools.partial(UViT, emb_features=32)))
    config = RunConfig.cli(["--trainer.mesh.fsdp", "2", "--trainer.layout.min-shard", "8",
                            "--trainer.steps", "5"], default=default)
    assert config.trainer.mesh == MeshSpec(fsdp=2)
    assert config.trainer.layout.min_shard == 8
    assert config.model.fields == {"emb_features": 32}
    assert config.data is not None and config.data.facts()["fields"]["image"] == [64, 64, 3]
    assert RunConfig.from_dict(config.to_dict()).to_dict() == config.to_dict()


# --------------------------------------------------------------------------
# A record builds a value
# --------------------------------------------------------------------------
if TYPE_CHECKING:
    class Unavailable:
        pass


@dataclasses.dataclass(frozen=True)
class Kind:
    window: int | None = None
    rope_theta: float = 10_000.0


@dataclasses.dataclass(frozen=True)
class Shape:
    width: int = 8
    mix: Kind | None = None
    kinds: Mapping[str, Kind] = dataclasses.field(default_factory=dict)
    layers: tuple[Kind, ...] = ()
    size: tuple[int, int] = (1, 1)
    stages: tuple = ()
    dtype: Any = None


def shapes() -> Aliases:
    return Aliases("shape", {"shape": f"{__name__}:Shape"})


def _data(records=48, batch=8):
    """A Loader value with nothing behind it: the intervals read only its
    record count and its batch."""
    return Loader(train=lambda partition: iter(()), val=None, records=records, batch=batch)


class StaleRevision(ValueError):
    """`RevisionedRun`'s refusal of a resume across its data's revisions."""


@dataclasses.dataclass(frozen=True)
class RevisionedRun(RunConfig):
    """An outside project's run (docs/key-concepts.md: a `RunConfig` subclass `dew train` runs) whose data an
    outside store keeps by revision, outside Dew's record: its own resume check refuses a resume across
    revisions (`check_resume` overridden, its base's check kept), the revision read here (`moved`)."""

    moved: ClassVar[list[bool]] = [False]

    def check_resume(self, saved: Mapping[str, object], *, numerics_stated: bool = False) -> None:
        super().check_resume(saved, numerics_stated=numerics_stated)
        if self.moved[0]:
            raise StaleRevision("the run's data moved to another revision since it was saved")


class Tagged(Counting):
    """A stream whose saved position carries `tag` beside its count, each restored one's tag kept in
    `restored`, and `on_restore` taken at the first restore."""

    tag = "A"
    restored: ClassVar[list[str]] = []
    on_restore: ClassVar[list[Callable[[], None]]] = []

    def get_state(self):
        return json.dumps({"index": self.index, "tag": Tagged.tag}).encode()

    def set_state(self, state):
        held = json.loads(state)
        Tagged.restored.append(held["tag"])
        while Tagged.on_restore:
            Tagged.on_restore.pop()()
        super().set_state(state)


class _Bucket:
    """The calls a run record makes on a path, recorded, and backed by a local
    directory: a real gs:// write needs credentials and a network, and what is
    under test is that a URI is never taken apart with os.path."""

    def __init__(self, uri, root, seen):
        self.uri, self.root, self.seen = str(uri), root, seen

    def __truediv__(self, name):
        return _Bucket(f"{self.uri}/{name}", self.root, self.seen)

    def _local(self):
        return self.root / self.uri.replace("gs://", "")

    def mkdir(self, parents=False, exist_ok=False):
        self.seen.append(("mkdir", self.uri))
        self._local().mkdir(parents=parents, exist_ok=exist_ok)

    def exists(self):
        self.seen.append(("exists", self.uri))
        return self._local().exists()

    def write_text(self, text):
        self.seen.append(("write", self.uri))
        self._local().write_text(text)

    def read_text(self):
        self.seen.append(("read", self.uri))
        return self._local().read_text()

    def unlink(self, missing_ok=False):
        self.seen.append(("unlink", self.uri))
        self._local().unlink(missing_ok=missing_ok)

    def __str__(self):
        return self.uri


def test_every_kind_of_run_scores_its_own_metrics_unless_it_names_each_splits(tmp_path):
    """`val_metrics` and `suites` are every run's (`RunConfig`). Where neither names any, each split
    scores the kind's own (`default_metrics`): a language model its perplexity, a decision run its
    held-out suite, a JEPA run its probes. `val_metrics` names what every split scores, a split's suite
    (`Suite`) what it scores in their place, a suite of no metrics none, and a suite of a split the run
    does not validate is refused, as are metrics named where no split is validated; the record round
    trips through the command line and run.json alike, and a run saved with a split named on a metric,
    its shared ones' null as an earlier serializer wrote it, loads with it as that split's suite (row
    11935)."""
    import types

    from dew.config import MetricConfig, Suite
    from dew.config.jepa import JepaRunConfig
    from dew.config.lm import LMRunConfig
    from dew.decision.config import DecisionRunConfig
    from dew.decision.metrics import AURC, ECE, Accuracy, MacroF1, ScoredQuestions
    from dew.decision.scoring import Brier, LogLoss
    from dew.objectives.jepa.probes import KnnProbe, LinearProbe
    from dew.objectives.lm.objective import Perplexity

    def kinds(metrics):
        return [type(metric) for metric in metrics]

    assert kinds(LMRunConfig().validation_metrics(validates=True)) == [Perplexity]
    assert LMRunConfig().validation_metrics(validates=False) == ()
    assert kinds(DecisionRunConfig().validation_metrics(validates=True)) == [
        Accuracy, MacroF1, ECE, AURC, LogLoss, Brier, ScoredQuestions]
    assert kinds(JepaRunConfig(probe_classes=7).validation_metrics(validates=True)) == [LinearProbe, KnnProbe]
    linear, knn = JepaRunConfig(probe_classes=7, knn_k=5).validation_metrics(validates=False)
    assert (linear.num_classes, knn.num_classes, knn.k) == (7, 7, 5)
    splits = {"val": object(), "test": object()}
    stream = types.SimpleNamespace(val=None)
    assert LMRunConfig().evaluation_suites(stream, splits) is None
    named = DecisionRunConfig.cli(["--val-metrics", '[{"name": "accuracy"}]', "--suites",
                                   '{"test": {"metrics": [{"name": "accuracy"}, {"name": "brier"}]}}'])
    assert named.val_metrics == (MetricConfig(functools.partial(Accuracy)),)
    assert named.suites == {"test": Suite(metrics=(MetricConfig(functools.partial(
        registry.metrics["accuracy"])), MetricConfig(functools.partial(Brier))))}
    suites = named.evaluation_suites(stream, splits)
    assert {split: (suite.data, kinds(suite.metrics)) for split, suite in suites.items()} == {
        "val": (splits["val"], [Accuracy]), "test": (splits["test"], [Accuracy, Brier])}
    assert DecisionRunConfig.from_dict(named.to_dict()) == named
    record = named.record()
    # As an earlier serializer wrote them: every metric's split, a shared one's null.
    saved = {**record["fields"], "val_metrics": [{"name": "accuracy", "split": None},
                                                 {"name": "brier", "split": "test"}]}
    del saved["suites"]
    (tmp_path / "run.json").write_text(json.dumps({**record, "fields": saved}))
    assert DecisionRunConfig.load(str(tmp_path)) == named
    only = LMRunConfig(val_metrics=[],
                       suites={"test": Suite(metrics=(MetricConfig(functools.partial(
                           registry.metrics["perplexity"])),))})
    scored = only.evaluation_suites(stream, splits)
    assert {split: kinds(suite.metrics) for split, suite in scored.items()} == {
        "val": [], "test": [Perplexity]}
    assert LMRunConfig(val_metrics=[]).evaluation_suites(types.SimpleNamespace(val=None), None) == {}
    # Metrics named where no split is validated would score nothing: refused.
    with pytest.raises(ValueError):
        LMRunConfig(val_metrics=[MetricConfig(functools.partial(Perplexity))]).evaluation_suites(
            types.SimpleNamespace(val=None), None)
    with pytest.raises(ValueError):
        LMRunConfig(suites={"holdout": Suite(metrics=())}).evaluation_suites(stream, splits)


@pytest.mark.parametrize("kind", ["lm", "decision", "diffusion"])
def test_every_run_kind_reads_its_source_options_from_the_command_line(kind):
    """`--source.text-only`, `--source.prediction-depths` and `--source.attention` are every run kind's,
    and its source's load reads them beside where it reads the source (`RunConfig.source_keywords`): the
    attention as the load's `modeling_overrides`."""
    from dew.config import SourceOptions
    from dew.config.diffusion import DiffusionRunConfig
    from dew.config.lm import LMRunConfig
    from dew.decision.config import DecisionRunConfig

    kinds = {"lm": LMRunConfig, "decision": DecisionRunConfig, "diffusion": DiffusionRunConfig}
    run = kinds[kind].cli(["--source.text-only", "--source.prediction-depths", "0",
                           "--source.attention", "full_attention", "block_bidirectional",
                           "--trainer.multi-host", "False"])
    assert run.source == SourceOptions(text_only=True, prediction_depths=0,
                                       attention={"full_attention": "block_bidirectional"})
    keywords = run.source_keywords(frozen=False)
    assert keywords["text_only"] is True and keywords["prediction_depths"] == 0 and keywords["on_host"]
    # A source the run trains is stored in its master weights' dtype, one it keeps frozen as stored.
    assert keywords["param_dtype"] == "float32" and run.source_keywords(frozen=True)["param_dtype"] == "auto"
    assert keywords["modeling_overrides"] == {"attention": {"full_attention": "block_bidirectional"}}
    assert type(run).from_dict(run.to_dict()).source == run.source


def test_a_trainers_cadences_may_be_shares_of_the_run_on_the_command_line():
    """`--trainer.log-every`, `--trainer.eval-every` and `--trainer.checkpoint-every` each take a share
    of the run such as 5%, which reaches fit as written for it to resolve against the run's length;
    a value that is neither steps, a share, epoch nor a duration is refused."""
    from dew.config.lm import LMRunConfig

    run = LMRunConfig.cli(["--trainer.log-every", "1%", "--trainer.eval-every", "5%",
                           "--trainer.checkpoint-every", "10%", "--trainer.multi-host", "False"])
    trainer = run.trainer
    assert (trainer.log_every, trainer.eval_every, trainer.checkpoint_every) == ("1%", "5%", "10%")
    for flags in (["--trainer.eval-every", "5x"], ["--trainer.log-every", "epoch"]):
        with pytest.raises((ValueError, SystemExit)):
            LMRunConfig.cli([*flags, "--trainer.multi-host", "False"])


def test_a_decision_run_chooses_its_head_by_its_subcommand():
    """`head:letters` and `head:joint-shape` choose a decision run's head on its command line, each with
    its own flags, and none keeps Laya's."""
    from dew.decision.config import DecisionRunConfig, JointShape, Letters

    run = DecisionRunConfig.cli(["--trainer.multi-host", "False", "head:letters", "--head.count", "4"])
    assert run.head == Letters(count=4)
    joint = DecisionRunConfig.cli(["--trainer.multi-host", "False", "head:joint-shape", "--head.layers", "2"])
    assert joint.head == JointShape(layers=2)
    assert DecisionRunConfig.cli(["--trainer.multi-host", "False"]).head is None


def test_a_decision_run_trains_its_backbone_beside_its_context_layers_on_the_command_line():
    """`context:cross-context --context.layers` reads a decision run's context through those layers, the
    backbone frozen beside their blocks by default, trained whole with `--context.no-frozen`."""
    from dew.decision.config import DecisionRunConfig

    flags = ["--trainer.multi-host", "False", "context:cross-context", "--context.layers", "0", "1"]
    held = DecisionRunConfig.cli(flags).context
    assert held is not None and held.layers == (0, 1) and held.frozen
    trained = DecisionRunConfig.cli([*flags, "--context.no-frozen"]).context
    assert trained is not None and not trained.frozen


def test_a_run_branches_into_the_cooldowns_its_command_line_names():
    """`--trainer.cooldowns.at` and its length and shape choose a run's cooldown branches, which its
    record holds and reads back."""
    from dew.config.lm import LMRunConfig
    from dew.training.cooldown import Cooldowns

    run = LMRunConfig.cli(["--trainer.cooldowns.at", "20%", "40%", "--trainer.cooldowns.length", "10%",
                           "--trainer.cooldowns.shape", "linear", "--trainer.multi-host", "False"])
    assert run.trainer.cooldowns == Cooldowns(at=("20%", "40%"), length="10%", shape="linear")
    assert LMRunConfig.from_dict(run.to_dict()).trainer.cooldowns == run.trainer.cooldowns
    assert LMRunConfig.cli(["--trainer.multi-host", "False"]).trainer.cooldowns is None


MASKED = json.loads((Path(__file__).parent / "fixtures" / "optimizers" / "masked-decay-65609490a.json")
                    .read_text())
"""Optimizers an earlier Dew (main 65609490a) built with their decay masked among their options, off
(`optimizer_opts={"mask": False}`) or by a tree of booleans (`{"mask": {"w": False, "b": True}}`), over
`OptimConfig(lr=1e-2)`'s other settings, each with the state its first step held, its tree's
structure (`treedef`, every node a checkpoint's metadata holds, empty ones among them) and each leaf's path,
shape and dtype, and that step's updates of two parameters with unit gradients, recorded by that Dew's own
`OptimConfig.build`."""


def _saved_optimizer(tmp_path, earlier):
    """The optimizer a language run saved with the optimizer config `earlier` (its earlier fields, over
    `OptimConfig(lr=1e-2)`'s others) loads, its record written in `tmp_path` (`run.json`)."""
    from dew.config.lm import LMRunConfig
    from dew.registry import to_record

    today = LMRunConfig().record()
    fields = today["fields"]
    held = to_record(OptimConfig(lr=1e-2), OptimConfig)
    assert isinstance(fields, dict) and isinstance(held, dict)
    optim = {key: value for key, value in held.items() if key != "optimizer"}
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / "run.json"
    path.write_text(json.dumps({**today, "fields": {**fields, "optim": {**optim, **earlier}}}))
    return LMRunConfig.load(str(path)).optim


def _named(directory) -> TrainerConfig:
    """A trainer whose run is `directory`, its name and its checkpoints' directory, which a resume of it
    reads (`RunConfig.resumed`)."""
    return TrainerConfig(name=directory.name, checkpoint_dir=str(directory.parent))


def _typed(step) -> None:
    """Mark the saved step `step` as an intermediate Dew saved it, its optimizer state its typed optimizer's
    (`typed_optimizer`)."""
    written = step / "_CHECKPOINT_METADATA"
    metadata = json.loads(written.read_text())
    metadata["custom_metadata"] = {**(metadata.get("custom_metadata") or {}), "typed_optimizer": True}
    written.write_text(json.dumps(metadata))


def _checkpointed(directory, optimizer, steps, local=None, persistent: bool = True):
    """A tiny language run of `optimizer` fitted to `steps`, checkpointed each step in `directory` where
    `persistent`, and on this host in `local` where given (`local_every`), which resumes from its latest
    checkpoint in either."""
    from dew.data.dataset import Loader, replayed
    from dew.objectives.lm import LMObjective
    from dew.training import Trainer

    model = CausalTransformer(vocab_size=32, emb_features=8, num_layers=2, num_heads=1, mlp_features=16,
                              max_seq_len=8)
    batch = {"text": jnp.arange(40, dtype=jnp.int32).reshape(8, 5) % 32}
    tiers = {} if local is None else {"local_directory": str(local), "local_every": 1}
    trainer = Trainer(LMObjective(model, seq_len=4), optimizer, key=jax.random.key(0),
                      advanced=TrainerAdvanced(layout=Layout(min_shard=1, tolerance=1.0)),
                      checkpoints=Checkpoints(str(directory), **tiers))
    state = trainer.fit(Loader(train=replayed(lambda partition: iter([batch] * 4)), val=None, records=8,
                               batch=8), steps=steps, log_every=1, checkpoint_every=1 if persistent else None,
                        checkpoint_final=persistent)
    trainer.checkpoints.wait()
    return state


@pytest.mark.parametrize("optimizer", ["adamw", "adam"], ids=["adamw", "adam-coupled"])
def test_a_checkpoint_whose_decay_its_options_masked_by_a_tree_restores_into_the_optimizer_its_record_loads(
        tmp_path, optimizer):
    """A checkpoint an earlier Dew wrote of a run whose options masked its decay by a tree of booleans
    (unspared: here its matrices alone) holds its decay step masked as a spared decay's is, the tree of
    `MASKED`'s `treedef` node for node: the optimizer its record now loads decays where that tree says
    (`OptimConfig.decay_mask`), so the checkpoint restores through Orbax as it was written, every leaf as
    written, and the run steps on (review of API01: the tree was refused, a run that trained refused its own
    record)."""

    spec = AdamW if optimizer == "adamw" else Adam
    case = MASKED[f"{optimizer}-tree-unspared"]
    # The earlier optimizer's state, a masked decay step's: the tree a spared decay holds.
    written = OptimConfig(optimizer=spec(weight_decay=0.1), lr=1e-2)
    params = {"w": jnp.arange(4.0).reshape(2, 2) / 10, "b": jnp.arange(2.0) / 10}
    assert str(jax.tree.structure(written.build(None).init(params))) == case["treedef"]
    run = tmp_path / "run"
    saved = _checkpointed(run, written, 1)
    # The earlier run's mask, by the names of the parameters its optimizer stepped (its first moment's).
    mask = jax.tree.map(lambda moment: moment.ndim > 1, optax.tree_utils.tree_get(saved.opt_state, "mu"))
    assert {False, True} == set(jax.tree.leaves(mask)), mask
    loaded = _saved_optimizer(run, {**case["optim"], "optimizer_opts": {"mask": mask}})
    assert loaded.decay_mask == mask and loaded.decay_norms_and_biases
    resumed = _checkpointed(run, loaded, 1)
    assert jax.tree.structure(resumed.opt_state) == jax.tree.structure(saved.opt_state)
    for got, want in zip(jax.tree.leaves(resumed.opt_state), jax.tree.leaves(saved.opt_state), strict=True):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(want))
    assert int(_checkpointed(run, loaded, 2).step) == 2
