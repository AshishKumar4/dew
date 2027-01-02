"""Dreamer 4's world model as a run over video (`dew.config.world_model`): the tokenizer's stage and the
dynamics' stage over the saved tokenizer, each from its record."""

import dataclasses
import functools
from pathlib import Path
from typing import Any

import jax
import numpy as np
import pytest

from dew import registry
from dew._records import scoped
from dew.config import ObjectiveConfig, TrainerConfig
from dew.config.world_model import TokenizerConfig, WorldModelRunConfig
from dew.data import Files, Memory
from dew.data.pipeline import Pipeline
from dew.data.sinks import export
from dew.inputs.condition import SOURCE_SHAPES
from dew.optim import Adam, OptimConfig
from dew.registry import ModelConfig

WORLD = "dew.objectives.world_model"
WINDOW, SIZE, BATCH = 4, 8, 8
"""A clip's frames, a frame's side in pixels and a batch's clips."""
TOKENIZER: dict[str, Any] = {"patch": 4, "width": 16, "depth": 1, "heads": 2, "latents": 4, "bottleneck": 4}
DYNAMICS: dict[str, Any] = {"spatial": 2, "width": 16, "depth": 1, "heads": 2, "levels": 3, "frames": WINDOW}
"""The tokenizer's and the dynamics model's fields at a test's size; the run derives the rest."""
OPTIM = OptimConfig(optimizer=Adam(), lr=1e-3)
TOKENIZER_STEPS, DYNAMICS_STEPS = 3, 2


def videos(rows: int = 16, size: int = SIZE, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).uniform(-1, 1, (rows, WINDOW, size, size, 1)).astype(np.float32)


def stored(directory: Path, size: int = SIZE, *, states: bool = True, actions: int = 0) -> Pipeline:
    """Clips written as one ArrayRecord shard under `directory` and read as batches of `BATCH` in the order
    they are stored, repeating; the export states the clips' shape (and their actions') where `states`."""
    clips = videos(size=size)
    columns = {"video": list(clips)}
    shapes = {"video": [WINDOW, size, size, 1]}
    if actions:
        columns["actions"] = list(
            np.random.default_rng(1).normal(size=(len(clips), WINDOW, actions)).astype(np.float32))
        shapes["actions"] = [WINDOW, actions]
    export(Memory(columns), str(directory), format="array_record", rows_per_shard=len(clips),
           metadata={"fields": shapes} if states else None)
    return Files(str(directory)).repeat().batch(BATCH)


def trainer(root: Path, steps: int, key: int) -> TrainerConfig:
    return TrainerConfig(checkpoint_dir=str(root), steps=steps, log_every=1, eval_every=None,
                         checkpoint_every=None, key=key, multi_host=False)


def tokenizer_run(root: Path, clips: Pipeline) -> WorldModelRunConfig:
    return WorldModelRunConfig(data=clips,
                               model=ModelConfig(functools.partial(
                                   registry.models[f"{WORLD}:CausalTokenizer"], **TOKENIZER)),
                               optim=OPTIM, trainer=trainer(root, TOKENIZER_STEPS, 0))


def dynamics_run(root: Path, clips: Pipeline | None, tokenizer: Path, **fields) -> WorldModelRunConfig:
    run = WorldModelRunConfig(
        data=clips, model=ModelConfig(functools.partial(registry.models[f"{WORLD}:Dynamics"], **DYNAMICS)),
        objective=ObjectiveConfig(functools.partial(registry.objectives[f"{WORLD}:WorldModelObjective"])),
        tokenizer=TokenizerConfig(str(tokenizer)),
        optim=OPTIM, trainer=trainer(root, DYNAMICS_STEPS, 1))
    return dataclasses.replace(run, **fields)


def test_a_dynamics_stage_over_labeled_clips_derives_its_action_width_from_them(tmp_path):
    """Clips that state `actions` of two a frame train a dynamics model of two actions a step, whose
    action projection the run draws, with no width in its record."""
    clips = stored(tmp_path / "clips", actions=2)
    tokenizer_run(tmp_path, clips).prepare().train("tokenizer")
    state = dynamics_run(tmp_path, clips, tmp_path / "tokenizer").prepare().train("labeled")
    assert state.variables["params"]["action_projection"]["kernel"].shape == (2, DYNAMICS["width"])


def test_a_dynamics_run_resumes_over_the_tokenizer_step_it_started_over(tmp_path):
    """The same dynamics command run again, its tokenizer's run trained on since, resumes over the step it
    recorded, its step left unset or named by a selection (`latest`), and another step it names outright is
    refused; a build ahead of it reads the recorded step's shapes and none of its weights."""
    clips = stored(tmp_path / "clips")

    def tokenizer(steps):
        run = tokenizer_run(tmp_path, clips)
        return dataclasses.replace(run, trainer=dataclasses.replace(run.trainer, steps=steps))

    def dynamics(steps, step=None):
        return dynamics_run(tmp_path, clips, tmp_path / "tokenizer",
                            tokenizer=TokenizerConfig(str(tmp_path / "tokenizer"), step),
                            trainer=dataclasses.replace(trainer(tmp_path, steps, 1), name="dynamics"))

    tokenizer(TOKENIZER_STEPS).prepare().train("tokenizer")
    dynamics(1, "latest").prepare().train("dynamics")
    tokenizer(TOKENIZER_STEPS + 2).prepare().train("tokenizer")
    resumed = dynamics(2, "latest").prepare()
    for run in (resumed.run, dynamics(2).prepare().run):
        assert isinstance(run, WorldModelRunConfig)
        assert run.tokenizer == TokenizerConfig(str(tmp_path / "tokenizer"), TOKENIZER_STEPS)
    with pytest.raises(ValueError):
        dynamics(2, TOKENIZER_STEPS + 2).prepare().train("dynamics")
    assert int(resumed.train("dynamics").step) == 2

    with scoped(SOURCE_SHAPES, value=True):
        ahead = dynamics(2).prepare().objective.held_variables()
    assert all(isinstance(leaf, jax.ShapeDtypeStruct) for leaf in jax.tree.leaves(ahead))
    read = resumed.objective.held_variables()
    assert jax.tree.map(lambda leaf: (leaf.shape, leaf.dtype), ahead) == jax.tree.map(
        lambda leaf: (leaf.shape, leaf.dtype), read)
