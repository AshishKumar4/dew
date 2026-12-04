"""Environment runs built from their records (`dew.config.env.EnvRunConfig`): an agent trained in
the gate race as the same run composed in Python trains, its record read back training it again, a teacher
saved as a run labelling and demonstrating the steps its own policy would, stages chained from the run before
them, a resume ending where the run that never stopped ends, and each setup the kind refuses."""

import dataclasses
import functools
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest
from recording import bits

from dew import registry
from dew.config import ObjectiveConfig, RunConfig, TrainerConfig
from dew.config.env import EnvConfig, EnvRunConfig, EpisodesConfig, RolloutConfig, TeacherConfig
from dew.nn.kernels import generation
from dew.objectives.rl.control import ActorCritic, ControlPPOObjective, ControlRollout
from dew.objectives.rl.dreamer import DreamerRollout, DreamerV3Objective, WorldModel
from dew.objectives.rl.tssm import TSSM
from dew.optim import Adam, OptimConfig
from dew.registry import ModelConfig
from dew.rl.aggregation import LABEL, Teacher
from dew.rl.env import Batched
from dew.rl.flight import TEACHER, FlightEnv, GateRace, Racing
from dew.training import Trainer, TrainerAdvanced

WORLD_MODEL, ACTOR_CRITIC = "dew.objectives.rl.dreamer:WorldModel", "dew.objectives.rl.control:ActorCritic"
DREAMER_V3 = "dew.objectives.rl.dreamer:DreamerV3Objective"
CONTROL_PPO = "dew.objectives.rl.control:ControlPPOObjective"
"""The agent's networks and objectives, by their import paths."""

RACING = {"families": [["loop", 1.0]], "obstacles": 0, "episode_seconds": 0.4, "hz": 30.0}
"""A race of loops, each episode cut after 12 steps, so the runs' few steps restart episodes."""
VIEWS = ("state", "teacher")
"""What a race shows its agent: the drone's state, which the student reads, and the teacher's view."""
TINY = {"deter": 16, "hidden": 8, "stoch": 4, "classes": 4, "blocks": 2, "units": 8}
"""A world model's widths at a test's size."""
DYNAMICS = {"action_size": 4, "stoch": 4, "classes": 4, "width": 16, "layers": 1, "heads": 2, "context": 4}
"""TransDreamer's dynamics at a test's size, over windows of 4 steps."""
OPTIM = OptimConfig(optimizer=Adam(), lr=1e-3)


def racing() -> Racing:
    return Racing(families=(("loop", 1.0),), obstacles=0, episode_seconds=0.4, hz=30.0)


def trainer(root: Path, steps: int, **fields) -> TrainerConfig:
    return TrainerConfig(checkpoint_dir=str(root), steps=steps, log_every=1, eval_every=None,
                         checkpoint_every=None, multi_host=False, **fields)


def flight(count: int = 16) -> EnvConfig:
    return EnvConfig(functools.partial(FlightEnv, racing=RACING, views=list(VIEWS)),
                     count=count)


def teacher_run(root: Path, steps: int = 1) -> EnvRunConfig:
    """PPO over the race's privileged view, as tools/fpv_race.py's teacher, at a test's size."""
    model = ModelConfig(functools.partial(registry.models[ACTOR_CRITIC], policy_layers=[16],
                                          value_layers=[16]))
    return EnvRunConfig(env=flight(), model=model,
                        objective=ObjectiveConfig(
                            functools.partial(registry.objectives[CONTROL_PPO], discount=0.9,
                                              reads=["teacher"])),
                        rollout=RolloutConfig(functools.partial(ControlRollout, unroll_length=2,
                                                                epochs=1, minibatches=2)),
                        optim=OPTIM, trainer=trainer(root, steps))


def teacher_policy() -> ControlPPOObjective:
    """`teacher_run`'s objective composed in Python."""
    return ControlPPOObjective(ActorCritic(4, (16,), (16,)), TEACHER, discount=0.9, reads=("teacher",))


def student(root: Path, steps: int, **fields) -> EnvRunConfig:
    """A Dreamer agent of the drone's state in the race, at a test's size."""
    rollout = {"batch": 8, "length": 4, "train_ratio": 16.0, "prefill": 4, "capacity": 32}
    run = EnvRunConfig(
        env=flight(
            4), model=ModelConfig(
                functools.partial(registry.models[WORLD_MODEL], **{**TINY, "reads": "state"})),
                       rollout=RolloutConfig(functools.partial(DreamerRollout, **rollout)),
                       optim=OPTIM, trainer=trainer(root, steps))
    return dataclasses.replace(run, **fields)


def world_model(**fields) -> WorldModel:
    """`student`'s world model composed in Python, computing in the run's numerics' bfloat16."""
    return WorldModel(13, 4, reads="state", dtype=jnp.bfloat16, **{**TINY, **fields})


def fitted(run: EnvRunConfig, objective, rollout, steps: int):
    """`objective` trained `steps` updates over `rollout` by a trainer composed in Python, on the loader the
    run's rollout replaces, under the run's numerics, as `RunConfig.train` traces its programs."""
    with generation.run_precision(run.trainer.precision):
        return Trainer(objective, run.optim, key=0,
                       advanced=TrainerAdvanced(rollout=rollout)).fit(run.prepare().dataset, steps=steps,
                                                                         log_every=1)


def assert_bitwise(one, other) -> None:
    for left, right in zip(bits(one), bits(other), strict=True):
        np.testing.assert_array_equal(left, right)


def ppo(root: Path):
    run = dataclasses.replace(teacher_run(root, 3), episodes={"episodes": EpisodesConfig(steps=8)})
    objective = teacher_policy()
    env = Batched(FlightEnv(racing(), VIEWS), 16)
    return run, objective, ControlRollout(objective, env, unroll_length=2, epochs=1, minibatches=2)


def dreamer(root: Path):
    run = student(root, 2)
    objective = DreamerV3Objective(world_model())
    env = Batched(FlightEnv(racing(), VIEWS), 4)
    return run, objective, DreamerRollout(objective, env, capacity=32, batch=8, length=4, train_ratio=16.0,
                                          prefill=4)


def transdreamer_race(root: Path):
    """TransDreamer's agent in the race a host simulator steps (`GateRace`, no images)."""
    race = {"renderer": None, "racing": RACING, "views": list(VIEWS), "count": 4}
    model = ModelConfig(
        functools.partial(registry.models[WORLD_MODEL], **{**TINY, "reads": "state", "dynamics": DYNAMICS}))
    run = student(root, 2, env=EnvConfig(functools.partial(GateRace, **race)), model=model)
    objective = DreamerV3Objective(world_model(dynamics=TSSM(**DYNAMICS)))
    simulator = GateRace(None, racing(), views=VIEWS, count=4)
    return run, objective, DreamerRollout(objective, simulator, capacity=32, batch=8, length=4,
                                          train_ratio=16.0, prefill=4)


@pytest.mark.parametrize("composed", [ppo, dreamer, transdreamer_race], ids=lambda made: made.__name__)
def test_a_run_from_its_record_trains_as_the_run_composed_in_python(tmp_path, composed):
    """An agent trained in the race through its record (`prepare().train`), PPO over the privileged view
    validated by its greedy flights, DreamerV3's block GRU over the drone's state, and TransDreamer's in a
    race a host simulator steps, ends, every leaf of its state bit for bit, where the same objective and
    rollout composed in Python end; the run.json it writes reads back as the run, which trains again under
    another name to the same state."""
    from dew.telemetry.compiles import Compiles

    run, objective, rollout = composed(tmp_path)
    state = run.prepare().train("record")
    assert_bitwise(state, fitted(run, objective, rollout, run.trainer.steps))
    saved = RunConfig.load(str(tmp_path / "record"))
    with Compiles("step") as again:
        retrained = saved.prepare().train("again")
    assert [program for program in again.programs if program.kind == "traced"] == []
    assert_bitwise(state, retrained)
    if composed is dreamer:
        with Compiles("step") as changed:
            saved.override({"objective.horizon": 100.0,
                            "trainer.steps": 1}).prepare().train("horizon")
        assert any(program.kind == "traced" for program in changed.programs)


def resumable(root: Path, agent: str) -> EnvRunConfig:
    """A run of `agent`'s, PPO or DreamerV3 with its replay in its checkpoints, to its fourth update in the
    race, checkpointed every update."""
    replayed = {"batch": 8, "length": 4, "train_ratio": 16.0, "prefill": 4, "capacity": 32,
                "checkpointed_replay": True}
    run = (teacher_run(root, 4) if agent == "ppo" else
           student(
               root, 4, rollout=RolloutConfig(functools.partial(DreamerRollout, **replayed))))
    return dataclasses.replace(run, trainer=dataclasses.replace(run.trainer, checkpoint_every=1))


REFUSED = {
    "no environment": {"env": None},
    "labels imitated without a teacher": {"objective": ObjectiveConfig(functools.partial(
        registry.objectives[DREAMER_V3], imitation=1.0, imitates=LABEL))},
    "a teacher that neither labels nor demonstrates": {"teacher": True},
    "a width the environment states": {"model": ModelConfig(
        functools.partial(registry.models[WORLD_MODEL], **{**TINY, "reads": "state", "action_size": 4}))},
    "an auxiliary head's width": {"model": ModelConfig(
        functools.partial(registry.models[WORLD_MODEL], **{**TINY, "reads": "state",
                                                                     "auxiliary": [["teacher", 80, 8]]}))},
    "a proprioceptive entry's width": {"model": ModelConfig(
        functools.partial(registry.models[WORLD_MODEL], **{**TINY, "reads": "state",
                                                                          "proprio": [["teacher", 80]]}))},
    "a simulator batched again": {"env": EnvConfig(
        functools.partial(GateRace, renderer=None, racing=RACING, views=list(VIEWS),
                          count=8), count=8)},
    "episodes the run's own simulator flies": {
        "env": EnvConfig(functools.partial(GateRace, renderer=None, racing=RACING,
                                           views=list(VIEWS), count=8)),
        "episodes": {"episodes": EpisodesConfig(steps=4)}},
    "an unbatched environment": {"env": EnvConfig(
        functools.partial(FlightEnv, racing=RACING, views=list(VIEWS)))},
    "another objective's rollout": {"rollout": RolloutConfig(functools.partial(
        registry.rollouts["control"]))},
    "a teacher for a rollout that takes none": {"teacher": "demonstrates",
                                                "objective": ObjectiveConfig(functools.partial(
                                                    registry.objectives[CONTROL_PPO], reads=["state"])),
                                                    "model": ModelConfig(functools.partial(
                                                        registry.models[ACTOR_CRITIC])),
        "rollout": RolloutConfig(functools.partial(ControlRollout, unroll_length=4,
                                                   minibatches=2))},
    "a model beside the run it starts from": {"pretrained": True},
}
"""Each setup an environment run refuses, as the one change to a run that prepares."""


@pytest.fixture(scope="module")
def trained_teacher(tmp_path_factory):
    """A teacher trained as an environment run once for the module's tests, its saved run and its state."""
    root = tmp_path_factory.mktemp("teacher")
    return root / "teacher", teacher_run(root).prepare().train("teacher")

def test_a_pretraining_stage_from_its_record_learns_from_its_saved_teacher_as_composed_in_python(
        tmp_path, trained_teacher):
    """A teacher trained as an environment run (PPO over the race's privileged view), then a student's
    pretraining stage built from its record, whose prefill the teacher demonstrates with its policy's draws
    and which trains on that prefill alone (`train_ratio` inf): it trains, every leaf of its state and of its
    replay bit for bit, as the stage composed in Python does with the teacher's own policy and weights, and
    names the teacher step it read; a DAgger stage from it starts from its last weights."""
    saved, teacher = trained_teacher
    # A step of the stage: one update reads, writes and records all a run of more does.
    scales = {"policy": 0.0, "value": 0.0, "replay_value": 0.0}
    pretrains = {"batch": 8, "length": 4, "train_ratio": float("inf"), "prefill": 8, "capacity": 32}
    pretraining = student(tmp_path, 1, teacher=TeacherConfig(str(saved), demonstrates=True),
                          objective=ObjectiveConfig(
                              functools.partial(registry.objectives[DREAMER_V3], imitation=1.0,
                                                scales=scales)),
                          rollout=RolloutConfig(functools.partial(DreamerRollout, **pretrains)))
    prepared = pretraining.prepare()
    assert prepared.run.teacher is not None and prepared.run.teacher.step == 1
    pretrained = prepared.train("pretrain")
    objective = DreamerV3Objective(world_model(), imitation=1.0, scales=scales)
    race = Batched(FlightEnv(racing(), VIEWS), 4)
    rollout = DreamerRollout(objective, race, capacity=32, batch=8, length=4, train_ratio=float("inf"),
                             prefill=8, demonstrator=Teacher(teacher_policy().act, teacher.variables))
    assert_bitwise(pretrained, fitted(pretraining, objective, rollout, 1))
    assert_bitwise(prepared.rollout.held_replay, rollout.held_replay)
    dagger = student(tmp_path, 1, teacher=TeacherConfig(str(saved)),
                     pretrained=str(tmp_path / "pretrain"), model=EnvRunConfig().model,
                     objective=ObjectiveConfig(
                         functools.partial(registry.objectives[DREAMER_V3], imitation=1.0, imitates=LABEL)))
    prepared = dagger.prepare()
    assert prepared.run.source.step == 1
    assert_bitwise(prepared.objective.variables, pretrained.variables)
