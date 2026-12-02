"""Runs over data phases each ending in device steps of its own (`Loader.phase_device`), on one process or as
a rank of a pool, each run's parameters reported.

`runs`: three phases on the step clock, the first and the last one step object that reads `a` and crops `x`
to its first two positions, the middle one a step that reads `b` and shifts `x` whole. Each phase's step
reads a field the other's never does, so a batch placed by the other step's reads (`shard_batch`'s `reads`)
trains on a stand-in of a field it never received, in a pool where each process places a share of its
rows. The run is trained whole and stopped on either side of its first boundary and resumed, each against
a NumPy reading of the same steps (`expected`). Its values are multiples of powers of two and its loss is
linear in its model, from parameters of zero at a rate of a power of two, so every sum it takes is exact
in float32 and the NumPy reading in float64 is its exact value.

"""

from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import linen as nn
from process_support import serve_mode, worker_parser

from dew.data import Loading, Memory, Phase, Steps, phases
from dew.data.compile import compile
from dew.data.pipeline import DeviceStep
from dew.objectives.base import Aux, Objective
from dew.training import Checkpoints, Layout, Trainer, TrainerAdvanced

RECORDS = 16
"""The records of each phase's corpus, two batches of them a pass."""
BATCH = 8
POSITIONS = 4
FEATURES = 3
ENDS = (3, 5)
"""The steps the first and the second phase end at; the third runs on."""
STEPS = 7
RATE = 0.125
STOPS = (2, 4)
"""The steps a run is stopped at and resumed from: inside the first phase and inside the second."""
READ = Loading(workers=0, threads=1, read_buffer=8, worker_buffer=1)


def columns(phase: int, records: int = RECORDS, tag: int = 0) -> dict[str, np.ndarray]:
    """Phase `phase`'s corpus of `records` records whose ids are the `tag`th source's: each record's `x` of
    POSITIONS positions, quarters from -2 to 2, and the `a` (a half, one or two) and `b` (quarters from -1 to
    1) the phases' device steps read."""
    rng = np.random.default_rng(phase)
    return {"x": (rng.integers(-8, 9, (records, POSITIONS, FEATURES)) / 4).astype(np.float32),
            "a": rng.choice(np.float32([0.5, 1.0, 2.0]), records),
            "b": (rng.integers(-4, 5, records) / 4).astype(np.float32),
            "id": np.arange(1000 * tag, 1000 * tag + records, dtype=np.int32),
            "length": (3 + np.arange(records) % 11).astype(np.int32)}


def phase_of(step: int) -> tuple[int, int]:
    """The phase step `step` reads, and the step it is of that phase's."""
    begins = (0, *ENDS)
    phase = sum(step >= end for end in ENDS)
    return phase, step - begins[phase]


def expected(names: list[str]) -> dict[str, np.ndarray]:
    """The parameters, by their `names`, plain SGD at RATE reaches from zero over the STEPS batches `runs`
    reads, each its phase's records in order, each phase's own device step applied in NumPy: a crop to two
    positions scaled by `a` in the first and the last phase, a shift by `b` in the second."""
    (kernel_name,) = [name for name in names if name.endswith("['kernel']")]
    (bias_name,) = [name for name in names if name.endswith("['bias']")]
    kernel, bias = np.zeros((FEATURES, 2)), np.zeros(2)
    for step in range(STEPS):
        phase, index = phase_of(step)
        rows = {name: column[BATCH * (index % 2):BATCH * (index % 2 + 1)].astype(np.float64)
                for name, column in columns(phase).items()}
        x = (rows["x"] + rows["b"][:, None, None] if phase == 1 else
             rows["x"][:, :2] * rows["a"][:, None, None]).mean(axis=1)
        # The mean of the model's BATCH x 2 outputs: its gradient is each feature's sum over the rows over
        # BATCH x 2 for every output, and one half for each output's bias.
        kernel = kernel - RATE * np.repeat(x.sum(axis=0)[:, None], 2, axis=1) / (2 * BATCH)
        bias = bias - RATE * np.full(2, 0.5)
    return {kernel_name: kernel, bias_name: bias}


class Scaled(DeviceStep):
    """A device step: `x`'s first two positions scaled by `a`."""

    def __call__(self, batch):
        return {**batch, "x": batch["x"][:, :2] * batch["a"][:, None, None]}


class Shifted(DeviceStep):
    """A device step: `x` shifted by `b`."""

    def __call__(self, batch):
        return {**batch, "x": batch["x"] + batch["b"][:, None, None]}


class Pooled(Objective):
    """The mean of an affine map, from zero, of each row's `x` averaged over its positions, of any number of
    them: a loss linear in the model, whose every gradient is exact in float32 over these values."""

    def __init__(self):
        self.model = nn.Dense(2, kernel_init=nn.initializers.zeros, bias_init=nn.initializers.zeros)

    def fresh_variables(self, key, held):
        return self.model.init(key, jnp.zeros((1, FEATURES)))

    def loss(self, variables, batch, step):
        return jnp.mean(self.model.apply(variables, batch["x"].mean(axis=1))), Aux({})


def trained(state) -> dict[str, list]:
    """`state`'s parameters by their paths, as plain lists, gathered from every process of a pool."""
    from multiprocess_worker import params_dict

    return {name: leaf.tolist() for name, leaf in params_dict(state.variables).items()}


def runs(directory: Path, *, host: bool = False, stops=STOPS, tracker=None) -> dict:
    """The parameters the run trains whole (`tracker` its tracker) and those of the run stopped at each of
    `stops` and resumed, each run's checkpoints its own under `directory`, its variables on the host where
    `host`. The first and the last phase run one step object, so they share one compiled step."""
    scaled = Scaled()
    corpora = [Memory({name: columns(phase)[name] for name in ("x", "a", "b")}, identity=f"phase{phase}"
                      ).repeat().batch(BATCH).map(step)
               for phase, step in enumerate((scaled, Shifted(), scaled))]
    data = compile(phases(Phase(corpora[0], Steps(ENDS[0])), Phase(corpora[1], Steps(ENDS[1])),
                          Phase(corpora[2])), read="indexed", loading=READ)
    layout = Layout(host=("variables",)) if host else Layout()

    def trainer(name: str, tracked=None) -> Trainer:
        return Trainer(Pooled(), optax.sgd(RATE), key=jax.random.key(0), tracker=tracked,
                       advanced=TrainerAdvanced(layout=layout),
                       checkpoints=Checkpoints(str(directory / name), keep=8))

    report = {"whole": trained(trainer("whole", tracker).fit(data, steps=STEPS, log_every=100,
                                                              checkpoint_every=None, device_prefetch=2))}
    for stop in stops:
        trainer(f"stopped{stop}").fit(data, steps=stop, log_every=100, checkpoint_every=1, device_prefetch=2)
        report[f"resumed{stop}"] = trained(trainer(f"stopped{stop}").fit(
            data, steps=STEPS, log_every=100, checkpoint_every=None, device_prefetch=2))
    return report


def phase_device_fit(args) -> dict:
    """`runs` as a rank of a pool, every rank's checkpoints in the pool's one directory."""
    return runs(args.out.parent / "runs")


MODES = {"phase_device_fit": phase_device_fit}


def main(argv=None) -> None:
    serve_mode(MODES, worker_parser(MODES, __doc__).parse_args(argv))


if __name__ == "__main__":
    main()
