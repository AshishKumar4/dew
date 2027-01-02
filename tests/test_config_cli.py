"""The run classes' command lines: the registries as subcommands, and a run
that rebuilds from what it logged."""

import dataclasses
import functools
import json
from collections.abc import Mapping
from typing import Annotated

import pytest
from diffusion_support import images_of

from dew.config import RunConfig
from dew.config.diffusion import DiffusionRunConfig
from dew.config.jepa import JepaRunConfig
from dew.config.lm import LMRunConfig
from dew.diffusion.presets import CosineContinuous, CosineGeneral, Exp, Flow
from dew.nn.backbones.dit import SimpleDiT
from dew.optim import ScheduleSpec
from dew.registry import ModelConfig, import_path, record_argument
from dew.sampling import Heun
from dew.training import MeshSpec
from dew.training.budget import Plateau

pytestmark = pytest.mark.mesh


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


def test_a_python_files_run_is_recorded_once_before_it_trains(tmp_path):
    """`dew train file.py` reads the file's run back from one record of it. Recording a chain prepares it
    again, its sources looked up and its configured steps called, so the file's run is prepared as often as
    building it, recording it and reading the record back prepare it, each once; and a chain no record
    describes trains as Python built it."""
    import sys

    from dew._cli.main import run_named

    (tmp_path / "counted_run.py").write_text("""
from dew.config import RunConfig
from dew.data import Memory

PREPARED = []


def halves(rows):
    PREPARED.append(rows)
    return rows.batch(2)


run = RunConfig(data=Memory({"x": [1, 2, 3, 4]}).pipe(halves))
unrecorded = RunConfig(data=Memory({"x": [1, 2]}).map(lambda row: row))
""")
    read = run_named(str(tmp_path / "counted_run.py"), ())
    held = sys.modules["counted_run"]
    total = len(held.PREPARED)
    held.PREPARED.clear()
    record = held.run.record()
    recorded = len(held.PREPARED)
    again = RunConfig.read(record, trust=("counted_run",))
    both = len(held.PREPARED)
    assert read.trainer.name == "counted_run" and read.data == again.data
    assert recorded > 0 and total == 1 + both, (total, recorded, both)

    path = tmp_path / "unrecorded_run.py"
    path.write_text("from counted_run import unrecorded as run\n")
    assert run_named(str(path), ()).data is held.unrecorded.data
