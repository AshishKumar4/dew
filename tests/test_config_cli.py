"""The run classes' command lines: the registries as subcommands, and a run
that rebuilds from what it logged."""

import dataclasses
import functools
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated

import pytest
from diffusion_support import images_of
from model_support import attending

from dew.config import RunConfig
from dew.config.diffusion import DiffusionRunConfig
from dew.config.jepa import JepaRunConfig
from dew.config.lm import LMRunConfig
from dew.data.dataset import Loader
from dew.diffusion.presets import CosineContinuous, CosineGeneral, Exp, Flow
from dew.nn.backbones.dit import SimpleDiT
from dew.nn.backbones.jepa import JepaEncoder, JepaPredictor
from dew.objectives.jepa.objective import JepaObjective
from dew.optim import ScheduleSpec
from dew.registry import ModelConfig, import_path, record_argument
from dew.sampling import Heun
from dew.training import MeshSpec
from dew.training.budget import Plateau

pytestmark = pytest.mark.mesh

REPO_ROOT = Path(__file__).resolve().parents[1]


def parse(cls, args, default=None):
    return cls.cli(args, default=default)


def test_the_flags_set_a_runs_own_settings_and_none_of_what_it_trains():
    """The command line sets a run's own settings (`RunConfig.cli`): its preset and its trainer's; what it
    trains, its model and its objective, is built in Python, and their flags are refused, the run kept as
    its default holds them."""
    default = DiffusionRunConfig(
        model=ModelConfig(functools.partial(SimpleDiT, scan_order="hilbert")))
    config = parse(DiffusionRunConfig, ["preset:flow", "--preset.shift", "3.0", "--trainer.steps",
                                        "10",
                                        "--trainer.mesh.fsdp", "2"], default=default)
    assert config.preset == Flow(shift=3.0)
    assert config.trainer.mesh == MeshSpec(fsdp=2)
    assert config.model == default.model and config.objective == default.objective
    for flags in (["--model.scan_order", "raster"], ["--objective.solver", '{"class": "heun"}'],
                  ["--set", "trainer.steps=2"]):
        with pytest.raises(SystemExit):
            parse(DiffusionRunConfig, flags, default=default)
    # A recipe's own stop rule takes its flags: its Plateau's, not the field's first member's (row 16198).
    stopped = dataclasses.replace(default.trainer, stop=Plateau("val/loss"))
    plateau = parse(DiffusionRunConfig, ["--trainer.stop.evals", "3"],
                    default=dataclasses.replace(default, trainer=stopped))
    assert plateau.trainer.stop == Plateau("val/loss", evals=3)
    solved = default.override({"objective.solver": {"class": "heun"}})
    solver = solved.objective.fields["solver"]
    assert isinstance(solver, Mapping) and solver["class"] == import_path(Heun)
    # The data's settings are its chain's calls', set by name (`dew.data.records.override`).
    chained = dataclasses.replace(config, data=images_of("tfds://oxford_flowers102", 32, batch=16))
    set_ = chained.override({"data.images.size": 64, "data.images.batch": 8})
    assert set_.data.facts()["fields"]["image"] == [64, 64, 3] and set_.data.facts()["batch"] == 8


def profiled(report_file: Path) -> dict:
    """A profile's report, held to the capture it names: the steps the capture's training annotations
    hold are exactly the two after its warmup of two, the steps its log covers; its kernels the plan's
    record of the program its window ran, the run's latest compiled before it (rows 6665, 6715); its
    losses at most three of the step's shares, disjoint, largest first: where the capture holds a device
    track, the device's own idle shares in place of the loop's input wait (row 6714)."""
    from dew.training.profiling import traced_steps

    report = json.loads(report_file.read_text())
    (records,) = Path(report["directory"]).glob("*/tracking/records.jsonl")
    compiled = [entry for entry in map(json.loads, records.read_text().splitlines())
                if entry["type"] == "StepCompiled" and entry["step"] <= 3]
    assert report["kernels"] == (compiled[-1]["value"]["plan"] or {}).get("kernels")
    values = [value for _, value in report["losses"]]
    assert len(values) <= 3 and values == sorted(values, reverse=True) and all(value > 0 for value in values)
    assert len({name for name, _ in report["losses"]}) == len(values)
    assert traced_steps(Path(report["capture"])) == (2, 3) and tuple(report["traced"]) == (2, 3)
    assert (report["steps"], report["warmup"]) == (2, 2)
    assert report["step_ms"] > 0 and report["input_wait_ms"] >= 0 and report["compile_s"] > 0
    # Device figures where the capture holds every device's track, else unknown, None, never 0, and why.
    measured = [report[name] for name in ("device_window_ms", "compute_ms", "device_idle_ms")]
    assert (report["device"] is None) == all(value is not None and value >= 0 for value in measured)
    assert (Path(report["capture"]) / "reports").is_dir()
    return report


def test_a_spec_field_the_dataset_lacks_is_a_command_line_error():
    with pytest.raises(SystemExit):
        parse(RunConfig, ["--data.seq-len", "8"])


@pytest.mark.parametrize("name", ["diffusion", "lm", "jepa"])
def test_a_run_config_round_trips_through_its_json_record(name):
    from dew.data import presets
    from dew.data.sources.tokens import TokenFiles

    cls = {"diffusion": DiffusionRunConfig, "lm": LMRunConfig, "jepa": JepaRunConfig}[name]
    args = {"diffusion": ["preset:karras", "--preset.sigma-data", "0.6"],
            "lm": ["--max-new-tokens", "4"], "jepa": ["--probe-classes", "7"]}[name]
    objective = {"diffusion": {"objective.unconditional_prob": 0.2}, "lm": {"objective.ema_decay": 0.9},
                 "jepa": {"objective.momentum": [0.9, 0.99]}}[name]
    data = (TokenFiles("d").pipe(presets.lm, None, seq_len=64, batch=8, pack=None) if name == "lm"
            else images_of("tfds://oxford_flowers102", 32))
    config = dataclasses.replace(parse(cls, [*args, "--trainer.steps", "5"]).override(objective),
                                 data=data)

    record = json.loads(json.dumps(config.record()))

    assert RunConfig.read(record).record() == record
    preset = "lm" if name == "lm" else "images"
    assert record["fields"]["data"]["stages"][-1]["pipe"] == f"dew.data.presets:{preset}"


@pytest.mark.parametrize("args, preset", [
    (["preset:cosine_general", "--preset.kappa", "2.0"], CosineGeneral(kappa=2.0)),
    (["preset:cosine_continuous", "--preset.min-snr-gamma", "5.0"], CosineContinuous(min_snr_gamma=5.0)),
    (["preset:exp", "--preset.timesteps", "500"], Exp(timesteps=500)),
], ids=["cosine_general", "cosine_continuous", "exp"])
def test_flaxdiffs_schedules_are_a_runs_presets_rebuilt_from_its_record(args, preset):
    """FlaxDiff's tangent grid, continuous cosine and exponential table are a configured run's presets
    (row 1928): named on the command line, their arguments in the run's record, and the run read back
    from that record holds the preset they describe, which builds its process (`Preset`)."""
    config = dataclasses.replace(parse(DiffusionRunConfig, [*args, "--trainer.steps", "5"]),
                                 data=images_of("tfds://oxford_flowers102", 32))
    record = json.loads(json.dumps(config.record()))
    rebuilt = RunConfig.read(record)

    assert config.preset == rebuilt.preset == preset


def test_steps_and_epochs_are_one_choice():
    with pytest.raises(SystemExit):
        parse(RunConfig, ["--trainer.steps", "5", "--trainer.epochs", "1"])
    config = parse(RunConfig, ["--trainer.epochs", "2"])
    data = Loader(train=lambda partition: iter(()), val=None, records=100, batch=10)
    assert config.trainer.total_steps(data) == 20
    with pytest.raises(ValueError):
        config.trainer.total_steps(
            Loader(train=lambda partition: iter(()), val=None, records=None, batch=10)
        )


def test_the_cli_sets_a_token_budget_the_datas_token_batches_divide():
    config = parse(RunConfig, ["--trainer.update-tokens", "98304", "--trainer.steps", "1"])
    assert config.trainer.update_tokens == 98304
    assert RunConfig.from_dict(json.loads(json.dumps(config.to_dict()))) == config


@attending("xla")
def test_a_jepa_run_trains_its_lora_factors_and_ramps_their_momentum_over_its_updates(tmp_path):
    """`--lora` adapts the run's encoder: its factors train under `params` over a frozen draw of it.
    The target's momentum ramps over the run's updates, its steps over its accumulation: falling from
    1 to 0 over four steps of two, it holds the first update's target where it starts and averages the
    second's halfway, so a factor that starts at zero ends half the online one."""
    import jax
    import numpy as np

    from dew.batch import FROZEN
    from dew.config import ObjectiveConfig, TrainerConfig
    from dew.data import TFDS, Loading, presets
    from dew.lora import LoRA
    from dew.registry import ModelConfig

    images = TFDS("dew_images", path=str(REPO_ROOT / "tests" / "fixtures" / "tfds" / "dew_images" / "1.0.0"),
                  split="all")
    run = JepaRunConfig(
        model=ModelConfig(functools.partial(JepaEncoder, patch_size=2, emb_features=16,
                                            num_layers=1, num_heads=2, mlp_ratio=2, dtype="float32")),
        objective=ObjectiveConfig(functools.partial(JepaObjective, momentum=(1.0, 0.0))),
        predictor=functools.partial(JepaPredictor, num_layers=1, predictor_features=8), num_target_blocks=2,
        lora=LoRA(rank=2, modules=("up_proj",)),
        data=images.pipe(presets.images, 16, batch=8).read("memory").loading(Loading(workers=0)),
        trainer=TrainerConfig(checkpoint_dir=str(tmp_path), steps=4,
                              accumulation=2, log_every=1, eval_every=None,
                              checkpoint_every=None))
    trained = run.prepare().train("jepa-lora")
    assert int(trained.updates) == 2
    factors = trained.variables["params"]["context_encoder"]
    assert factors and all(path[-1].key in ("lora_A", "lora_B")
                           for path, _ in jax.tree_util.tree_leaves_with_path(factors))
    assert jax.tree.leaves(trained.variables[FROZEN]["context_encoder"])
    for path, online in jax.tree_util.tree_leaves_with_path(factors):
        if path[-1].key == "lora_B":
            target = trained.ema["params"]["context_encoder"]
            for key in path:
                target = target[key.key]
            assert np.any(np.asarray(online))
            np.testing.assert_array_equal(np.asarray(target), 0.5 * np.asarray(online))


def test_param_groups_on_the_command_line_read_their_schedules_as_records():
    """A group's schedule is the record that names it, as the run's record writes it (a list of records has
    no flat form), and the config's own schedule is a subcommand of its own flags, here one that steps per
    epoch by its `every`, its peak the config's rate (`OptimConfig.lr`)."""
    from dew.optim import Cosine, OneCycle, ParamGroup
    groups = [{"name": "delays", "patterns": ["*/delay"], "bounds": [0, 24],
               "schedule": {"class": "cosine",
                            "fields": {"peak_value": 0.1, "warmup_steps": 0, "every": 40}}},
              {"name": "rest", "patterns": ["*"],
               "b1": {"class": "one_cycle",
                      "fields": {"peak_value": 0.85, "init_value": 0.95, "end_value": 0.95}}}]
    config = parse(RunConfig, ["--optim.param-groups", json.dumps(groups), "--optim.lr", "5e-3",
                               "optim.schedule:one-cycle", "--optim.schedule.every", "40"])
    assert (config.optim.lr, config.optim.rate) == (5e-3, OneCycle(peak_value=5e-3, every=40))
    assert parse(RunConfig, ["--optim.lr", "3e-4"]).optim.rate == 3e-4
    assert config.optim.param_groups == (
        ParamGroup("delays", ("*/delay",), schedule=Cosine(peak_value=0.1, warmup_steps=0, every=40),
                   bounds=(0.0, 24.0)),
        ParamGroup("rest", ("*",), b1=OneCycle(peak_value=0.85, init_value=0.95, end_value=0.95)))


@dataclasses.dataclass(frozen=True)
class _Schedules(RunConfig):
    """A recipe with a named set of schedules, as sparx's surrogate and delay widths."""

    schedules: Annotated[Mapping[str, ScheduleSpec], record_argument(Mapping[str, ScheduleSpec])] = \
        dataclasses.field(default_factory=dict)


def test_a_mapping_of_class_records_reads_from_one_flag_and_round_trips_its_record():
    """#45: each schedule is the record that names it, read from one JSON
    object on the command line and written back by the run's record."""
    from dew.optim import Exponential, Linear

    given = {"sigma": {"class": "linear", "fields": {"peak_value": 0.5, "warmup_steps": 0, "end_value": 0.1}},
             "delay": {"class": "exponential", "fields": {"init_value": 10.0, "end_value": 1.0, "every": 4}}}
    config = parse(_Schedules, ["--schedules", json.dumps(given)])

    assert config.schedules == {"sigma": Linear(peak_value=0.5, warmup_steps=0, end_value=0.1),
                                "delay": Exponential(init_value=10.0, end_value=1.0, every=4)}
    assert _Schedules.from_dict(json.loads(json.dumps(config.to_dict()))) == config
    assert parse(_Schedules, []).schedules == {}


def test_a_run_record_at_a_buckets_url_is_read_there_by_the_command_line(tmp_path, monkeypatch):
    """`dew train gs://bucket/run/run.json` (and lower, profile and inspect, which read a run alike) reads
    the record at that URL whole: the bucket here a local directory its URLs resolve to, the run read back
    as the one saved there (row 15387: the URL was taken apart as a local path, gs:/bucket/...)."""
    from etils import epath

    import dew.config
    from dew._cli.main import run_named
    from dew.data import presets
    from dew.data.sources.tokens import TokenFiles

    run = dataclasses.replace(parse(LMRunConfig, ["--trainer.steps", "5"]),
                              data=TokenFiles("d").pipe(presets.lm, None, seq_len=64, batch=8, pack=None))
    run.save(str(tmp_path / "bucket" / "run"))
    local = epath.Path

    def bucket(path):
        # A gs:// URL resolves into the local bucket; any other path is the filesystem's.
        text = str(path)
        return local(tmp_path / "bucket" / text.removeprefix("gs://bucket/")) if text.startswith("gs://") \
            else local(text)

    monkeypatch.setattr(dew.config.epath, "Path", bucket)
    assert run_named("gs://bucket/run/run.json", ()).record() == run.record()
