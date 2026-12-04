"""Classes from packages outside Dew, named by their import paths: built,
recorded and loaded back with nothing registered, each checked in a fresh
process against a toy package on the path. A record imports such a package
only once it is imported or the loader trusts it."""

import json
import os
import subprocess
import sys
from pathlib import Path

from process_support import device_flags

ROOT = Path(__file__).resolve().parents[1]


def _install(site: Path, package: str, source: str) -> None:
    """Lay `package` out under `site`, its `models` module holding `source`."""
    (site / package).mkdir(parents=True)
    (site / package / "__init__.py").write_text("")
    (site / package / "models.py").write_text(source)


PACKAGE_RUN = '''
import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn
from flax import struct

from dew.config import Prepared, RunConfig, TrainerConfig
from dew.data import Loading, Memory
from dew.mesh import DEFAULT_RULES
from dew.objectives.base import Objective, mean_of_totals, merge_totals
from dew.training import Layout, MeshSpec


@struct.dataclass
class Activity:
    """The package's own scoring artifact: each row's mean firing rate."""

    rates: jax.Array


@dataclasses.dataclass(frozen=True)
class MeanRate:
    """The pass's mean rate, read from the package's artifact by its type."""

    name = "mean_rate"
    reads = Activity

    def __call__(self, artifact, batch, /):
        return float(np.sum(artifact.rates)), float(np.shape(artifact.rates)[0])

    merge = staticmethod(merge_totals)
    finalize = staticmethod(mean_of_totals)


class Population(nn.Module):
    """Neurons whose weights split along the package's own logical axis."""

    neurons: int = 64

    @nn.compact
    def __call__(self, x):
        init = nn.with_logical_partitioning(nn.initializers.normal(), ("inputs", "neurons"))
        return jax.nn.sigmoid(x @ self.param("w", init, (x.shape[-1], self.neurons)))


class Rate(Objective):
    """Drives every neuron's rate toward `target`."""

    def __init__(self, model, target):
        self.model, self.target = model, target

    def init(self, key, variables=None):
        return self.model.init(key, jnp.zeros((1, 8)))

    def loss(self, variables, batch, step):
        return jnp.mean((self.model.apply(variables, batch["x"]) - self.target) ** 2)

    def evaluate(self, params, batch, step):
        return Activity(jnp.mean(self.model.apply(params, batch["x"]), axis=-1))


@dataclasses.dataclass(frozen=True)
class ActivityRun(RunConfig):
    """The package's own kind of run, whose layout places its axis."""

    target: float = 0.25
    trainer: TrainerConfig = dataclasses.field(default_factory=lambda: TrainerConfig(
        mesh=MeshSpec(fsdp=2), layout=Layout(rules=(*DEFAULT_RULES, ("neurons", "fsdp")), min_shard=0)))

    def prepare(self):
        rows = np.random.default_rng(0).normal(size=(64, 8)).astype(np.float32)
        loading = Loading(workers=0, threads=1, read_buffer=1)
        data = Memory({"x": rows}).read("memory").shuffle().repeat().batch(8).loading(loading)
        held = Memory({"x": rows[:20]}).read("memory").batch(8).loading(loading)
        objective = Rate(self.model.build(), self.target)
        return Prepared(self, objective, data, metrics=(MeanRate(),), validation=held)
'''

TRAIN_RUN = '''
import dataclasses, functools, sys
from dew.config import TrainerConfig
from dew.registry import ModelConfig
from toypackage.models import ActivityRun, Population
default = ActivityRun().trainer
run = ActivityRun(model=ModelConfig(functools.partial(Population, neurons=64)),
                  trainer=dataclasses.replace(default, steps=4, eval_every=4, log_every=1,
                                              checkpoint_dir=sys.argv[1], name="activity",
                                              compilation_cache_dir=None, multi_host=False))
state = run.run()
print(tuple(state.variables["params"]["w"].sharding.spec))
'''


def test_a_packages_own_run_artifact_metric_and_axis_train_from_its_record_in_a_new_process(tmp_path):
    """A package's run class builds its objective and data in `prepare`, its
    objective scores into an artifact of its own that its metric reads by
    type, and its layout places the package's own logical axis on the mesh,
    with nothing in Dew naming any of it. A new process trains the run again
    from its `run.json` alone once it trusts the package, to the same losses,
    and refuses it until then."""

    _install(tmp_path, "toypackage", PACKAGE_RUN)
    devices = {**os.environ, "XLA_FLAGS": device_flags(2)}
    path = os.pathsep.join([str(ROOT / "src"), str(tmp_path)])

    def run(*argv):
        return subprocess.run([sys.executable, *argv], capture_output=True, text=True, timeout=600,
                              check=False, cwd=tmp_path,
                              env={**devices, "JAX_PLATFORMS": "cpu", "PYTHONPATH": path})

    def scalars(directory, name):
        from dew.training import LocalTracker

        reports = LocalTracker(directory / "activity" / "tracking").scalars()
        return [values[name] for _, values in reports if name in values]

    trained = run("-c", TRAIN_RUN, str(tmp_path / "first"))
    assert trained.returncode == 0, trained.stderr[-3000:]
    assert trained.stdout.splitlines()[-1] == "(None, 'fsdp')"
    assert len(scalars(tmp_path / "first", "train/loss")) == 4
    assert 0.0 < scalars(tmp_path / "first", "val/mean_rate")[-1] < 1.0

    # The run's record as a user edits it, its checkpoints elsewhere, read by a command that imports nothing
    # the record names before it trusts it.
    written = json.loads((tmp_path / "first" / "activity" / "run.json").read_text())
    written["fields"]["trainer"]["checkpoint_dir"] = str(tmp_path / "again")
    (tmp_path / "again-record").mkdir()
    (tmp_path / "again-record" / "run.json").write_text(json.dumps(written))
    again = ("-m", "dew._cli.main", "train", str(tmp_path / "again-record" / "run.json"))
    refused = run(*again)
    # Refused before anything trains: the run writes nothing of its own.
    assert refused.returncode != 0 and not (tmp_path / "again").exists()
    retrained = run(*again, "--trust", "toypackage")
    assert retrained.returncode == 0, retrained.stderr[-3000:]
    assert scalars(tmp_path / "again", "train/loss") == scalars(tmp_path / "first", "train/loss")
    assert scalars(tmp_path / "again", "val/mean_rate") == scalars(tmp_path / "first", "val/mean_rate")
