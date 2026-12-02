"""A run over three data phases on the step clock, each ending in device steps of its own
(`Loader.phase_device`), on one process or as a rank of a pool: the first and the last run one step object
that reads `a` and crops `x` to its first two positions, the middle one a step that reads `b` and shifts
`x` whole. Each phase's step reads a field the other's never does, so a batch placed by the other step's
reads (`shard_batch`'s `reads`) trains on a stand-in of a field it never received, in a pool where each
process places a share of its rows. The run is trained whole and stopped on either side of its first
boundary and resumed; each run's parameters, and the trainer's start, are reported to be checked against a
NumPy reading of the same steps (`expected`).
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
RATE = 0.1
STOPS = (2, 4)
"""The steps a run is stopped at and resumed from: inside the first phase and inside the second."""


def columns(phase: int) -> dict[str, np.ndarray]:
    """Phase `phase`'s corpus: each record's `x` of POSITIONS positions, its target `y`, and the `a` and `b`
    the phases' device steps read."""
    rng = np.random.default_rng(phase)
    return {"x": rng.normal(size=(RECORDS, POSITIONS, FEATURES)).astype(np.float32),
            "y": rng.normal(size=(RECORDS, 2)).astype(np.float32),
            "a": rng.uniform(0.5, 2.0, RECORDS).astype(np.float32),
            "b": rng.uniform(-1.0, 1.0, RECORDS).astype(np.float32)}


def phase_of(step: int) -> tuple[int, int]:
    """The phase step `step` reads, and the step it is of that phase's."""
    begins = (0, *ENDS)
    phase = sum(step >= end for end in ENDS)
    return phase, step - begins[phase]


def expected(initial: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The parameters plain SGD at RATE reaches from `initial` over the STEPS batches the run reads, each its
    phase's records in order, each phase's own device step applied in NumPy: a crop to two positions scaled
    by `a` in the first and the last phase, a shift by `b` in the second."""
    (kernel_name,) = [name for name in initial if name.endswith("['kernel']")]
    (bias_name,) = [name for name in initial if name.endswith("['bias']")]
    kernel, bias = initial[kernel_name].astype(np.float64), initial[bias_name].astype(np.float64)
    for step in range(STEPS):
        phase, index = phase_of(step)
        rows = {name: column[BATCH * (index % 2):BATCH * (index % 2 + 1)].astype(np.float64)
                for name, column in columns(phase).items()}
        x = (rows["x"] + rows["b"][:, None, None] if phase == 1 else
             rows["x"][:, :2] * rows["a"][:, None, None]).mean(axis=1)
        error = x @ kernel + bias - rows["y"]
        # The mean squared error over the batch's BATCH x 2 targets: its gradient is x' error / BATCH.
        kernel, bias = kernel - RATE * x.T @ error / BATCH, bias - RATE * error.sum(axis=0) / BATCH
    return {kernel_name: kernel, bias_name: bias}


class Scaled(DeviceStep):
    """The first and the last phase's device step: `x`'s first two positions scaled by `a`."""

    def __call__(self, batch):
        return {**batch, "x": batch["x"][:, :2] * batch["a"][:, None, None]}


class Shifted(DeviceStep):
    """The second phase's device step: `x` shifted by `b`."""

    def __call__(self, batch):
        return {**batch, "x": batch["x"] + batch["b"][:, None, None]}


class Pooled(Objective):
    """Squared error of an affine map of each row's `x` averaged over its positions, of any number of them."""

    def __init__(self):
        self.model = nn.Dense(2)

    def fresh_variables(self, key, held):
        return self.model.init(key, jnp.zeros((1, FEATURES)))

    def loss(self, variables, batch, step):
        prediction = self.model.apply(variables, batch["x"].mean(axis=1))
        return jnp.mean((prediction - batch["y"]) ** 2), Aux({})


def runs(directory: Path, *, host: bool = False, stops=STOPS, tracker=None) -> dict:
    """The run's start, the parameters it trains whole (`tracker` its tracker) and those of the run stopped at
    each of `stops` and resumed, each run's checkpoints its own under `directory`, its variables on the host
    where `host`. The first and the last phase run one step object, so they share one compiled step."""
    from multiprocess_worker import params_dict

    scaled = Scaled()
    corpora = [Memory(columns(phase), identity=f"phase{phase}").repeat().batch(BATCH).map(step)
               for phase, step in enumerate((scaled, Shifted(), scaled))]
    data = compile(phases(Phase(corpora[0], Steps(ENDS[0])), Phase(corpora[1], Steps(ENDS[1])),
                          Phase(corpora[2])),
                   read="indexed", loading=Loading(workers=0, threads=1, read_buffer=8, worker_buffer=1))
    layout = Layout(host=("variables",)) if host else Layout()

    def trainer(name: str, tracked=None) -> Trainer:
        return Trainer(Pooled(), optax.sgd(RATE), key=jax.random.key(0), tracker=tracked,
                       advanced=TrainerAdvanced(layout=layout),
                       checkpoints=Checkpoints(str(directory / name), keep=8))

    def trained(state) -> dict[str, list]:
        # A start drawn apart from a fit is each process's own copy, which a pool's gather would stack.
        if all(leaf.is_fully_addressable for leaf in jax.tree.leaves(state.variables)):
            return {jax.tree_util.keystr(path): np.asarray(leaf).tolist()
                    for path, leaf in jax.tree_util.tree_flatten_with_path(state.variables)[0]}
        return {name: leaf.tolist() for name, leaf in params_dict(state.variables).items()}

    report = {"initial": trained(trainer("initial").initial_state()),
              "whole": trained(trainer("whole", tracker).fit(data, steps=STEPS, log_every=100,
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
