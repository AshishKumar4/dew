"""RunConfig: the typed record of a run, its round trip, and what it builds."""

import functools

import pytest
from diffusion_support import images_of

from dew import registry
from dew.config import RunConfig
from dew.nn.backbones.uvit import UViT
from dew.registry import ModelConfig
from dew.training import MeshSpec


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
def test_every_kind_of_run_scores_its_own_metrics_unless_it_names_each_splits(tmp_path):
    """`val_metrics` and `suites` are every run's (`RunConfig`). Where neither names any, each split
    scores the kind's own (`default_metrics`): a language model its perplexity, a decision run its
    held-out suite, a JEPA run its probes. `val_metrics` names what every split scores, a split's suite
    (`Suite`) what it scores in their place, a suite of no metrics none, and a suite of a split the run
    does not validate is refused, as are metrics named where no split is validated; the record round
    trips through the command line and run.json alike. A suite's cadence reads as `trainer.eval_every`'s
    does (`config.trainer.cadence`): its committed updates listed, any string no cadence spells refused at
    the suite as at the trainer (row 19678: a suite's `update:2,4` ran at each pass's end)."""
    import types

    from dew.config import MetricConfig, Suite, TrainerConfig
    from dew.config.jepa import JepaRunConfig
    from dew.config.lm import LMRunConfig
    from dew.decision.config import DecisionRunConfig
    from dew.decision.metrics import AURC, ECE, Accuracy, MacroF1, ScoredQuestions
    from dew.decision.scoring import Brier, LogLoss
    from dew.objectives.jepa.probes import KnnProbe, LinearProbe
    from dew.objectives.lm.objective import Perplexity
    from dew.training.cadence import AtSteps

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
    named.save(str(tmp_path))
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
    listed = "updates:2,4"
    assert Suite(every=listed).every == TrainerConfig(eval_every=listed).eval_every == AtSteps((2, 4))
    for unspelled in (lambda: Suite(every="update:2,4"), lambda: TrainerConfig(eval_every="update:2,4")):
        with pytest.raises(ValueError):
            unspelled()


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


def test_a_run_an_earlier_dew_saved_loads_as_this_one_reads_it(tmp_path):
    """A run's step list held as its clocked record (`AtSteps`): the command line's `steps:2,4` and
    `updates:2,4` each saved with its clock and loaded as written; a list an earlier Dew saved without its
    clock (a `steps:` literal, or an `AtSteps` record holding none) loads stating none, whatever the run's
    accumulation, as a batch that commits no update (no target tokens, a loss scale's rejected step) sets a
    run's batches apart from its updates at any (row 19499: it loaded as committed updates whatever its run
    counted; row 19531: as committed updates where one batch made an update), and saves as it loaded. Its
    kernel pins an earlier Dew saved of kernels since retired from their choices (the router's 'fused',
    Sinkhorn's, SwiGLU's and the norm's 'pallas', the recurrences' 'mosaic_gpu' (the short conv's, the
    diagonal and selective scans', RWKV4's, the delta rule's and the rated scan's), the decode's 'step',
    the grouped product's 'cutlass', the lightning indexer's 'triton', the retired symmetric product's choice
    and the unrolled
    layer loop a run named, which a live run's config refuses, `_records.RETIRED_KERNELS`) load as no pin,
    every other pin as written:
    the loaded run's selectors choose as an unpinned run's (no route forced), so where Rime refuses a call (a
    JAX build without composite support) its route states the refusal and takes XLA's, where
    a pin read as Rime's launch forced it and refused the call."""
    import itertools
    import json

    import jax
    import jax.numpy as jnp
    import numpy as np

    from dew.config import Diagnostics
    from dew.config.lm import LMRunConfig
    from dew.kernels import Kernels
    from dew.nn.kernels import generation, norm_swiglu, router, selection
    from dew.training.cadence import AtSteps

    def pins(record):  # the saved kernel pins' fields, wherever the run's record holds them
        if isinstance(record, dict):
            if record.get("attention") == "xla":
                return record
            return next((found for each in record.values() if (found := pins(each)) is not None), None)
        return None

    LMRunConfig(pretrained="decoder", diagnostics=Diagnostics(kernels=Kernels(attention="xla"))).save(
        str(tmp_path / "pinned"))
    pinned = json.loads((tmp_path / "pinned" / "run.json").read_text())
    held = pins(pinned)
    assert held is not None, pinned
    held.update(router="fused", sinkhorn="pallas", swiglu="pallas", rms_norm="pallas",
                short_conv="mosaic_gpu", diagonal_scan="mosaic_gpu", selective_scan="mosaic_gpu",
                gated_delta_rule="mosaic_gpu", ssd="mosaic_gpu", delta_decode="step", wkv4="mosaic_gpu",
                grouped_matmul="cutlass", gated_mlp="wide", syrk="mosaic", layer_scan="plain",
                indexer_scores="triton")
    (tmp_path / "pinned" / "run.json").write_text(json.dumps(pinned))
    loaded = LMRunConfig.load(str(tmp_path / "pinned"))
    assert loaded.diagnostics.kernels == Kernels(attention="xla")
    case = router.RouterCase(whole=True, own=True, dtype=np.dtype(np.float32))
    rows = jax.ShapeDtypeStruct((8, 128), jnp.bfloat16)
    logits = jax.ShapeDtypeStruct((8, 4, 4), jnp.float32)
    with generation.assumed("sm90"), loaded.traced(), generation.routes() as routes:
        selection.select(router.ROUTER, case)
        norm_swiglu.swiglu_kernel("auto", rows, rows)
        norm_swiglu.sinkhorn_kernel("auto", logits, 4, 1e-6)
    chosen = {route.choice: route.forced for route in routes}
    assert {chosen.get(choice, "unrouted") for choice in (router.ROUTER.choice, generation.Choice.SWIGLU,
                                                          generation.Choice.SINKHORN)} == {None}, routes

    for given, clock in (("steps:2,4", "steps"), ("updates:2,4", "updates")):
        run = RunConfig.cli(["--trainer.eval-every", given])
        assert run.trainer.eval_every == AtSteps((2, 4), clock)
        run.save(str(tmp_path / clock))
        assert RunConfig.load(str(tmp_path / clock)).trainer.eval_every == AtSteps((2, 4), clock)
    saved = json.loads((tmp_path / "updates" / "run.json").read_text())
    clockless = {"class": "dew.training.cadence:AtSteps", "fields": {"steps": [2, 4]}}
    earlier_records = itertools.product(("steps:2,4", clockless), (None, 2))
    for index, (earlier, accumulation) in enumerate(earlier_records):
        trainer = saved["fields"]["trainer"]
        inner = trainer.get("fields", trainer)
        held = {**inner, "eval_every": earlier, "accumulation": accumulation}
        stated = {**trainer, "fields": held} if "fields" in trainer else held
        record = {**saved, "fields": {**saved["fields"], "trainer": stated}}
        (tmp_path / str(index)).mkdir()
        (tmp_path / str(index) / "run.json").write_text(json.dumps(record))
        loaded = RunConfig.load(str(tmp_path / str(index)))
        assert loaded.trainer.eval_every == AtSteps((2, 4), None), (earlier, accumulation)
        loaded.save(str(tmp_path / f"again-{index}"))
        assert RunConfig.load(str(tmp_path / f"again-{index}")).trainer.eval_every == AtSteps((2, 4), None)


def test_a_resumed_sweep_goes_on_by_the_search_and_the_order_it_started(tmp_path):
    """A sweep run again with its space's fields in another order trains each of the grid's points once, as
    the sweep nobody stopped does; another search, or the same one from another seed, is refused. A ledger
    written before ledgers named their search goes on."""
    import json

    from recording import RecordingTracker

    from dew.config import TrainerConfig
    from dew.config.sweep import GridSearch, RandomSearch

    run = RunConfig(trainer=TrainerConfig(name="swept", checkpoint_dir=str(tmp_path)))
    space = {"optim.lr": [0.01, 0.003], "trainer.steps": [1, 2, 3]}
    other = dict(reversed(space.items()))

    def swept(name, space, trials, search):
        return [trial.overrides for trial in run.sweep(
            space, train=lambda config: config.optim.lr * config.trainer.steps, trials=trials,
            ledger=tmp_path / name, tracker=RecordingTracker(), search=search)]

    whole = swept("whole.json", space, 6, GridSearch())
    assert len({tuple(sorted(point.items())) for point in whole}) == 6
    assert swept("stopped.json", space, 2, GridSearch()) == whole[:2]
    assert swept("stopped.json", other, 6, GridSearch()) == whole

    swept("drawn.json", space, 1, RandomSearch(1))
    for search in (GridSearch(), RandomSearch(2)):
        with pytest.raises(ValueError):
            swept("drawn.json", space, 2, search)
    older = json.loads((tmp_path / "drawn.json").read_text())
    del older["search"]
    (tmp_path / "older.json").write_text(json.dumps(older))
    assert swept("older.json", space, 3, RandomSearch(1)) == swept("drawn.json", space, 3, RandomSearch(1))


def turning(space, finished, *, start):
    """A search drawing each field's values in turn from the one at `start`."""
    return {path: values[(start + len(finished)) % len(values)] for path, values in space.items()}


def staying(space, finished, *, start):
    """A search drawing each field's value at `start`, every trial alike."""
    return {path: values[start] for path, values in space.items()}


class Turning:
    """`turning` as an object that holds where it starts."""

    def __init__(self, start):
        self.start = start

    def __call__(self, space, finished):
        return turning(space, finished, start=self.start)


def test_a_resumed_sweep_tells_a_callers_searches_and_values_apart(tmp_path):
    """A caller's own search is the one that started the sweep only where its code and all it was given are:
    a partial's function and arguments, a callable object's state. One whose class a function made, which no
    later process can tell from another, runs and resumes nothing. A value is the one the sweep drew only in
    its own type: the sweep's 1 is neither the 1.0 nor the True a rerun asks."""
    import functools
    import json

    from recording import RecordingTracker

    from dew.config import TrainerConfig

    run = RunConfig(trainer=TrainerConfig(name="swept", checkpoint_dir=str(tmp_path)))

    class Made(Turning):
        pass

    def swept(name, values, trials, search):
        return [trial.overrides["optim.lr"] for trial in run.sweep(
            {"optim.lr": values}, train=lambda config: config.optim.lr, trials=trials,
            ledger=tmp_path / name, tracker=RecordingTracker(), search=search)]

    values, bound = [0.01, 0.02, 0.03], functools.partial
    for name, started, others in (("bound", bound(turning, start=1), (bound(turning, start=2),
                                                                     bound(staying, start=1))),
                                  ("held", Turning(1), (Turning(2),))):
        assert swept(name, values, 1, started) == [0.02]
        for other in others:
            with pytest.raises(ValueError):
                swept(name, values, 2, other)
        assert swept(name, values, 2, started) == [0.02, 0.03]
    assert swept("made", values, 1, Made(1)) == [0.02]
    for other in (Made(1), Made(2), Turning(1)):
        with pytest.raises(ValueError):
            swept("made", values, 2, other)
    # A ledger an earlier Dew wrote names no search: it goes on by the one given.
    earlier = json.loads((tmp_path / "made").read_text())
    del earlier["search"]
    (tmp_path / "earlier").write_text(json.dumps(earlier))
    assert swept("earlier", values, 2, Made(1)) == [0.02, 0.03]
    only = bound(staying, start=0)
    assert swept("typed", [1], 1, only) == [1]
    for other in ([1.0], [True]):
        with pytest.raises(ValueError):
            swept("typed", other, 2, only)
