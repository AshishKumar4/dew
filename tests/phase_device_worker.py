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

`token_runs`: three phases on the committed-token clock read each on its own stream (`StepPhases`), each a
mix of one shared corpus and one of its own, the first shuffling its draws after its mix, the first ending
by a device step that reads `a`, the second and the third, whose batches hold no `a`, by one that reads `b`,
whose `x` is as wide: a start that checked, or declared its input by, the first phase's step over a later
phase's batch fails. The
second phase ends a committed token after the first, so the step whose commit reaches the first's end ends
both, the second reading nothing; the run lands where phases switching at that step do, and stopped on
either side of it, or at it, and resumed, where the run nobody stopped does.
"""

from __future__ import annotations

import dataclasses
import functools
import itertools
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import linen as nn
from process_support import serve_mode, worker_parser
from test_chain_compile import Tokens

from dew import _position
from dew._position import STEP_PHASES
from dew.data import Loading, Memory, Phase, Steps, Tokens as Committed, mix, phases
from dew.data.compile import compile
from dew.data.dataset import DataPartition, Loader, StepPhases
from dew.data.pipeline import DeviceStep
from dew.data.plan import DataResume
from dew.data.staging import PhaseStaging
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


@dataclasses.dataclass(frozen=True, eq=False)
class Scaled(DeviceStep):
    """A device step: `x`'s first two positions scaled by `a`."""

    def __call__(self, batch):
        return {**batch, "x": batch["x"][:, :2] * batch["a"][:, None, None]}


@dataclasses.dataclass(frozen=True, eq=False)
class Shifted(DeviceStep):
    """A device step: `x` shifted by `b`."""

    def __call__(self, batch):
        return {**batch, "x": batch["x"] + batch["b"][:, None, None]}


@dataclasses.dataclass(frozen=True, eq=False)
class ShiftedLast(DeviceStep):
    """A device step: `x`'s last two positions shifted by `b`, as wide as `Scaled`'s."""

    def __call__(self, batch):
        return {**batch, "x": batch["x"][:, 2:] + batch["b"][:, None, None]}


class Pooled(Objective):
    """The mean of an affine map, from zero, of each row's `x` averaged over its positions, of any number of
    them: a loss linear in the model, whose every gradient is exact in float32 over these values."""

    def __init__(self):
        self.model = nn.Dense(2, kernel_init=nn.initializers.zeros, bias_init=nn.initializers.zeros)

    def fresh_variables(self, key, held):
        return self.model.init(key, jnp.zeros((1, FEATURES)))

    def loss(self, variables, batch, step):
        return jnp.mean(self.model.apply(variables, batch["x"].mean(axis=1))), Aux({})


class Committing(Pooled):
    """`Pooled` that names `x` its input alone, declared from the run's first batch through its phase's device
    steps (`Objective.named_inputs`), each record committing `id % 3 + 1` tokens, so steps commit
    unevenly."""

    named_inputs = "x"
    counts_tokens = True

    def scored_tokens(self, batch):
        return np.asarray(batch["id"]) % 3 + 1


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


def fits(row) -> bool:
    """Whether a row fits its window: those of a length a multiple of five are dropped as too long."""
    return int(row["length"]) % 5 != 0


def corpus(tag: int, records: int, *, endless: bool = False):
    """`records` records of `columns`, their ids the `tag`th source's, of uneven lengths, some dropped as too
    long (`fits`), each laid out as token rows (`Tokens`): a mix's member, which its mix reads again from its
    start where it runs out, or `endless` itself."""
    chain = Memory(columns(tag, records, tag), identity=f"corpus{tag}").map(Tokens()).filter(
        fits, reason="too_long")
    return chain.repeat() if endless else chain


def handed(batch):
    """A host step that says nothing of what it makes, so its chain fixes no field its batches are held to."""
    return batch


def without_a(batch):
    """A host step that drops `a`, which the first phase's device step reads, saying nothing of what it
    makes."""
    return {name: value for name, value in batch.items() if name != "a"}


def token_chains(last: int = 3, between: int = 5):
    """Three phases' chains, each a mix of one shared corpus and one of its own batched by 128 tokens (eight
    rows): the first shuffling its draws after its mix and scaling `x` by `a` on the device, the second and
    the third, whose batches hold no `a`, shifting its last two positions by `b`, one step object, the second
    mixing the `between`th corpus, the third the `last`th; their host steps fix no field (`handed`)."""
    shared, shifted = corpus(1, 96), ShiftedLast()
    first = mix([shared, corpus(2, 48, endless=True)], weights=(0.5, 0.5)).shuffle(1, streamed=6)
    middle = mix([shared, corpus(between, 48, endless=True)], weights=(0.5, 0.5))
    final = mix([shared, corpus(last, 48, endless=True)], weights=(0.25, 0.75))
    return (first.batch(tokens=128).map(handed).map(Scaled()),
            middle.batch(tokens=128).map(without_a).map(shifted),
            final.batch(tokens=128).map(without_a).map(shifted))


def token_phases(first: int, second: int, last: int = 3, between: int = 5):
    """`token_chains` (of `last` and `between`) on the committed-token clock, the first ending at `first`
    committed tokens, the second at `second`, the third running on."""
    chains = token_chains(last, between)
    return phases(Phase(chains[0], Committed(first)), Phase(chains[1], Committed(second)), Phase(chains[2]))


def token_runs(directory: Path, accumulation: int = 1, tracker=None) -> dict:
    """The run of `token_phases` the step whose commit reaches its first end ends both its first and its
    second phase at: the committed tokens of the first phase's steps, read off a run of it alone; the run
    trained whole, its first and last phases switching at that step on the step clock, and the run stopped an
    update before it, at it and an update after it and resumed, by `Committing` under updates of
    `accumulation` steps, each run's checkpoints its own under `directory`; that step, the tokens it reached,
    each run's parameters and the whole run's last saved position of its phases reported."""
    from recording import RecordingTracker

    from dew._coordination import broadcast_from_process_zero

    def trainer(name: str, tracked=None, resume: DataResume = "relaxed") -> Trainer:
        return Trainer(Committing(), optax.sgd(RATE), key=jax.random.key(0), tracker=tracked,
                       accumulation=accumulation, checkpoints=Checkpoints(str(directory / name), keep=16),
                       advanced=TrainerAdvanced(data_resume=resume))

    def data(first: int, second: int, last: int = 3, between: int = 5, resume: DataResume = "relaxed"):
        return compile(token_phases(first, second, last, between), read="indexed", loading=READ,
                       resume=resume)

    measured = RecordingTracker()
    reach = 2 * accumulation
    trainer("measured", measured).fit(data(10**9, 10**9 + 1), steps=reach, log_every=1, checkpoint_every=None)
    # Logged on the pool's first process alone, which every process reads.
    committed = broadcast_from_process_zero(list(itertools.accumulate(
        scalars["train/committed_tokens"] for _, scalars in measured.scalars
        if "train/committed_tokens" in scalars)))
    end = int(committed[reach - 1])
    scheduled = data(end - 1, end)
    steps = reach + 3 * accumulation
    ran = trainer("whole", tracker)
    whole = ran.fit(scheduled, steps=steps, log_every=100, device_prefetch=2)
    assert ran.checkpoints is not None
    _, saved = ran.checkpoints.restore(share=DataPartition.of(ran.device_mesh))
    first, _, final = token_chains()
    stepped = compile(phases(Phase(first, Steps(reach)), Phase(final)), read="indexed", loading=READ)
    switched = trainer("switched").fit(stepped, steps=steps, log_every=100, checkpoint_every=None)
    held = json.loads(saved)[STEP_PHASES] if saved is not None else {}
    report = {"reach": reach, "end": end, "committed": committed, "whole": trained(whole),
              "switched": trained(switched),
              "saved": {name: held.get(name) for name in ("phase", "steps", "ends", "tokens")}}
    for stop in (reach - accumulation, reach, reach + accumulation):
        trainer(f"stopped{stop}").fit(scheduled, steps=stop, log_every=100, checkpoint_every=accumulation,
                                      device_prefetch=2)
        report[f"resumed{stop}"] = trained(trainer(f"stopped{stop}").fit(
            scheduled, steps=steps, log_every=100, checkpoint_every=None, device_prefetch=2))
    # Stopped inside its second phase, which the first's commit at `reach` opened, and resumed by phases whose
    # first ends a token later, which its commits had passed too: the run's data starts again (its plan
    # changed), at the phase its commits reached, the first ended where it resumes.
    stop = reach + accumulation
    trainer("moved").fit(data(end, 10**9), steps=stop, log_every=100, checkpoint_every=accumulation)
    moved = trainer("moved")
    moved.fit(data(end + 1, 10**9), steps=stop + accumulation, log_every=100)
    assert moved.checkpoints is not None
    _, saved = moved.checkpoints.restore(share=DataPartition.of(moved.device_mesh))
    assert saved is not None
    report["moved"] = {"stop": stop, "ends": json.loads(saved)[STEP_PHASES]["ends"]}
    # Stopped at the step whose commit ended its first two phases, the third read nothing of, and resumed
    # exactly: by phases whose third mixes another corpus, which reads the new third; by phases whose first
    # ends at other tokens, or whose second, which read nothing, mixes another, both of which it refuses.
    trainer("swapped", resume="exact").fit(data(end - 1, end, resume="exact"), steps=reach, log_every=100,
                                           checkpoint_every=accumulation)
    report["refused"] = []
    for changed in (data(end - 2, end, resume="exact"), data(end - 1, end, between=7, resume="exact")):
        try:
            trainer("swapped", resume="exact").fit(changed, steps=reach + accumulation, log_every=100)
        except _position.PlanChanged as refused:
            report["refused"].append(list(refused.differs))
    swapped = trainer("swapped", resume="exact").fit(data(end - 1, end, last=6, resume="exact"),
                                                      steps=reach + accumulation, log_every=100)
    report["swapped"] = [int(swapped.step), reach + accumulation]
    return report


def made_where_entered(loader: Loader, ends: list[int | None], made: list[int]) -> Loader:
    """`loader`, its phases read each on its own stream on the step clock, ending at `ends`, its training read
    making each phase's reader (its phase's loader's own) through a factory that lists the phase in `made`,
    what each states before it opens (`Loader.stated`) its own: what a run of it asks of a phase's reader
    before it enters the phase, where it would make it."""
    def training(partition: DataPartition) -> StepPhases:
        def make(index: int):
            made.append(index)
            return loader.phases[index].train(partition)

        stated = [functools.partial(phase.stated, partition) for phase in loader.phases if phase.stated]
        staging = PhaseStaging.of(loader.batches, ends, (True,) * len(ends), window=partition.window,
                                  one_order=False)
        return StepPhases([functools.partial(make, index) for index in range(len(loader.phases))], ends,
                          batches=loader.batches, stated=stated, staging=staging)

    return dataclasses.replace(loader, train=training)


def lazy_runs(directory: Path) -> dict:
    """Runs of `token_chains`' phases on the step clock, read each on its own stream, ending at steps 6 and 8
    (`made_where_entered`), each of the pool's processes with its own: one of two steps, which enters no later
    phase; one of seven, saving every two steps, which enters the second phase at its seventh; and, on a pool,
    one whose third phase mixes another corpus on each process, which the pool's agreement on what it reads
    refuses at its start. The phases each run made a reader of, in order, and the refusal reported."""
    def data(last: int = 3):
        first, middle, final = token_chains(last)
        return compile(phases(Phase(first, Steps(6)), Phase(middle, Steps(8)), Phase(final)), read="indexed",
                       loading=READ)

    def trainer(name: str) -> Trainer:
        return Trainer(Committing(), optax.sgd(RATE), key=jax.random.key(0),
                       checkpoints=Checkpoints(str(directory / name), keep=16))

    report: dict = {}
    for name, steps in (("short", 2), ("long", 7)):
        made: list[int] = []
        state = trainer(name).fit(made_where_entered(data(), [6, 8, None], made), steps=steps, log_every=100,
                                  checkpoint_every=2)
        report[name] = {"step": int(state.step), "made": made}
    if jax.process_count() > 1:
        made, refused = [], None
        try:
            trainer("refused").fit(made_where_entered(data(3 + jax.process_index()), [6, 8, None], made),
                                   steps=2, log_every=100)
        except Exception as error:  # the pool's agreement fails as its collective does
            refused = type(error).__name__
        report["refused"] = {"error": refused, "made": made}
    return report


def phase_device_fit(args) -> dict:
    """`runs` as a rank of a pool, every rank's checkpoints in the pool's one directory."""
    return runs(args.out.parent / "runs")


def token_phase_fit(args) -> dict:
    """`token_runs` as a rank of a pool, every rank's checkpoints in the pool's one directory."""
    return token_runs(args.out.parent / "runs")


def lazy_phase_fit(args) -> dict:
    """`lazy_runs` as a rank of a pool, every rank's checkpoints in the pool's one directory."""
    return lazy_runs(args.out.parent / "runs")


MODES = {"phase_device_fit": phase_device_fit, "token_phase_fit": token_phase_fit,
         "lazy_phase_fit": lazy_phase_fit}


def main(argv=None) -> None:
    serve_mode(MODES, worker_parser(MODES, __doc__).parse_args(argv))


if __name__ == "__main__":
    main()
