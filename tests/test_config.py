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


def test_a_tracked_run_previews_by_default_only_an_objective_that_draws_one():
    """A run whose tracker takes previews previews its validation by default (`RunConfig.skipped_preview`
    None) where its objective draws one: an LM objective that names samples of new tokens, a masked
    diffusion objective that draws rows; one naming none, a budget of none or no rows draws nothing, and the
    run skips its preview, saying why (row 17286)."""
    from dew.config import TrainerConfig
    from dew.diffusion.discrete import MDLM
    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.objectives.diffusion.masked import MaskedDiffusionObjective
    from dew.objectives.lm import LMObjective, Samples
    from dew.training import Wandb

    model = CausalTransformer(vocab_size=64, emb_features=32, num_layers=1, num_heads=2, mlp_features=64,
                              max_seq_len=16)
    tracked = RunConfig(trainer=TrainerConfig(name="previewed", wandb=Wandb("dew", offline=True)))
    for samples in (None, Samples(prompt=[1, 2], max_new_tokens=0)):
        assert "draws no preview" in tracked.skipped_preview(LMObjective(model, seq_len=16, samples=samples))
    assert tracked.skipped_preview(LMObjective(model, seq_len=16, samples=Samples([1, 2], 4))) is None
    bidirectional = CausalTransformer(vocab_size=64, emb_features=32, num_layers=1, num_heads=2,
                                      mlp_features=64, max_seq_len=16, causal=False)
    for samples, skipped in ((0, True), (2, False)):
        masked = MaskedDiffusionObjective(bidirectional, MDLM(mask_id=63)(), 16, samples=samples)
        assert (tracked.skipped_preview(masked) is not None) == skipped
    assert RunConfig(trainer=TrainerConfig(name="untracked")).skipped_preview(
        LMObjective(model, seq_len=16)) is None


def test_a_runs_loop_read_gathered_or_where_it_lies_resumes_a_run_that_read_it_otherwise():
    """A run's loop's block read gathered once or where it lies (`Loop.gathered`), memory alone as its
    passes' recompute is, resumes the record of a run that read it otherwise (`RunConfig.check_resume` of
    the run's saved `record`), where a loop of other passes is refused (row 17557: a run stating its block
    gathered could not resume one whose plan read it where it lay)."""
    from dew.config.lm import LMRunConfig
    from dew.nn.backbones.decoder_stack import Loop

    def run(loop: Loop) -> LMRunConfig:
        # A run's loop runs a pretrained decoder's block.
        return LMRunConfig(pretrained="decoder", loop=loop)

    saved = run(Loop(2, layers=(0, 1))).record()
    for gathered in (True, "sharded"):
        run(Loop(2, layers=(0, 1), gathered=gathered)).check_resume(saved)
    with pytest.raises(ValueError):
        run(Loop(3, layers=(0, 1))).check_resume(saved)


def test_a_runs_looped_model_resumes_a_record_written_before_its_loops_added_field():
    """A run's model whose loop leaves a field added after runs were saved with it at its default
    (`Loop.pass_kv_window`, `dew._records.ADDED`) resumes the record of the same run written before the field
    was, which holds none of it, and that record's run resumes its record; a loop setting the field is
    refused, its model another."""
    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.nn.backbones.decoder_stack import Loop

    def run(loop: Loop) -> RunConfig:
        return RunConfig(model=ModelConfig(functools.partial(
            CausalTransformer, vocab_size=64, emb_features=32, num_layers=2, num_heads=2, mlp_features=64,
            max_seq_len=16, loop=loop)))

    def written_before(record):
        # The record as a Dew before the field wrote it: the field nowhere in it.
        if isinstance(record, dict):
            return {name: written_before(value) for name, value in record.items() if name != "pass_kv_window"}
        return [written_before(value) for value in record] if isinstance(record, list) else record

    plain = run(Loop(3, layers=(0, 2)))
    legacy = written_before(plain.record())
    plain.check_resume(legacy)
    RunConfig.read(legacy).check_resume(plain.record())
    with pytest.raises(ValueError):
        run(Loop(3, layers=(0, 2), pass_kv_window=1)).check_resume(legacy)


def test_a_runs_loop_leaving_its_passes_to_its_search_parses_reads_back_and_resumes_either_way():
    """A run's loop leaving its passes' recomputation to its fit search (`Loop(remat="auto")`, row 17771):
    a point's `loop.remat` of 'auto' sets it (`RunConfig.override`, a sweep's and a saved point's way in),
    its record reads back to it (`RunConfig.read`), and, as how its passes recompute is memory alone, it
    resumes a run whose loop kept or recomputed them, as theirs resume it."""
    from dew.config.lm import LMRunConfig
    from dew.nn.backbones.decoder_stack import Loop

    def run(*, remat) -> LMRunConfig:
        return LMRunConfig(pretrained="decoder", loop=Loop(2, layers=(0, 1), remat=remat))

    parsed = run(remat=False).override({"loop.remat": "auto"})
    assert parsed.loop == Loop(2, layers=(0, 1), remat="auto"), parsed.loop
    assert LMRunConfig.read(parsed.record()).loop == parsed.loop
    for remat in (False, True):
        parsed.check_resume(run(remat=remat).record())
        run(remat=remat).check_resume(parsed.record())


@pytest.mark.parametrize(("field", "value"), [
    ("checkpoint_faults", "continue"), ("checkpoint_faults", "raise"), ("checkpoint_codec", "planes")])
def test_a_run_saved_with_a_retired_trainer_setting_loads_and_resumes_as_one_now(tmp_path, field, value):
    """A run's record an earlier Dew saved with a trainer setting it retired since: `checkpoint_faults`, which
    every record held, its default among them, until a save its storage fails never ended a run, or the
    `checkpoint_codec` alias "planes" of the default "plane": the run loads (`RunConfig.load`) and its named
    resume reads its record (`check_resume`) as one saved now, while a live record naming it is refused, as
    it is read or as its checkpoints are built of it (row 21719: the saved run's load and resume refused
    it)."""
    import json

    from dew.config import TrainerConfig

    run = RunConfig(trainer=TrainerConfig(checkpoint_dir=str(tmp_path), steps=3))
    run.save(str(tmp_path / "now"))
    record = json.loads((tmp_path / "now" / "run.json").read_text())
    trainer = record["fields"]["trainer"]
    inner = trainer.get("fields", trainer)
    inner[field] = value
    (tmp_path / "earlier").mkdir()
    (tmp_path / "earlier" / "run.json").write_text(json.dumps(record))
    assert RunConfig.load(str(tmp_path / "earlier")) == RunConfig.load(str(tmp_path / "now"))
    run.check_resume(record)
    with pytest.raises(ValueError):
        RunConfig.read(record).trainer.checkpoints("now")


@pytest.mark.parametrize("retired", [("indexer_scores", "triton"), ("attention", "triton")],
                         ids=["the indexer's Pallas Triton scores", "the attention's Triton route"])
def test_a_saved_steps_and_a_releases_retired_pin_read_as_no_pin(retired):
    """A kernel since retired from its choice, pinned by a step or a release an earlier Dew saved: the
    lightning indexer's Pallas Triton scores (`indexer_scores='triton'`, Rime's since) and the attention's
    Triton route (`attention='triton'`, tokamax's kernel, retired with tokamax; row 21849). Each reads as no
    pin (`_records.retired_kernels`: `SavedRun.kernels`, `ReleaseTask.read`), every other pin as written."""
    from dew.inference.tasks import SavedRun
    from dew.interop.release import ReleaseTask

    kept = {"decode": "xla"}
    pinned = {retired[0]: retired[1], **kept}
    assert SavedRun("", {"kernels": pinned}, 0).kernels == (("decode", "xla"),)
    assert ReleaseTask.read({"kernels": pinned}) == ReleaseTask.read({"kernels": kept})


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
