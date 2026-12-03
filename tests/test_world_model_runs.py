"""Dreamer 4's world model as a run over video (`dew.config.world_model`): the tokenizer's stage and the
dynamics' stage over the saved tokenizer, each from its record."""

import dataclasses
import functools
import itertools
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pytest

from dew import registry
from dew.config import ObjectiveConfig, TrainerConfig
from dew.config.world_model import TokenizerConfig, WorldModelRunConfig
from dew.data import Files, Memory
from dew.data.dataset import Loader
from dew.data.pipeline import Pipeline
from dew.data.sinks import export
from dew.lora import LoRA
from dew.optim import Adam, OptimConfig
from dew.registry import ModelConfig
from dew.state import TrainState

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


class Stages(NamedTuple):
    root: Path
    clips: Pipeline
    tokenizer: TrainState
    dynamics: TrainState


@pytest.fixture(scope="module")
def stages(tmp_path_factory) -> Stages:
    """The tokenizer's stage trained from its record, then the dynamics' stage over it, from its record."""
    root = tmp_path_factory.mktemp("stages")
    clips = stored(root / "clips")
    tokenizer = tokenizer_run(root, clips).prepare().train("tokenizer")
    dynamics = dynamics_run(root, clips, root / "tokenizer").prepare().train("dynamics")
    return Stages(root, clips, tokenizer, dynamics)


def batches(clips: np.ndarray) -> Loader:
    """The clips as the stored chain reads them: in order, `BATCH` at a time, again from the first."""
    return Loader(train=lambda partition: ({"video": clips[i:i + BATCH]}
                                           for i in itertools.cycle(range(0, len(clips), BATCH))),
                  val=None, records=len(clips), batch=BATCH)


def test_a_dynamics_stage_over_labeled_clips_derives_its_action_width_from_them(tmp_path):
    """Clips that state `actions` of two a frame train a dynamics model of two actions a step, whose
    action projection the run draws, with no width in its record."""
    clips = stored(tmp_path / "clips", actions=2)
    tokenizer_run(tmp_path, clips).prepare().train("tokenizer")
    state = dynamics_run(tmp_path, clips, tmp_path / "tokenizer").prepare().train("labeled")
    assert state.variables["params"]["action_projection"]["kernel"].shape == (2, DYNAMICS["width"])


@pytest.fixture(scope="module")
def other_frames(tmp_path_factory) -> Pipeline:
    """Clips of another frame size than the tokenizer's stage trained on."""
    return stored(tmp_path_factory.mktemp("other") / "clips", 2 * SIZE)


@pytest.mark.parametrize("change", [
    "a tokenizer stage that states its frame", "a dynamics stage that states its latents",
    "a dynamics stage with no tokenizer", "a tokenizer stage that names a tokenizer",
    "a dynamics model that holds fewer frames than the clips",
    "a dynamics model under a tokenizer's objective",
    "a tokenizer of other frames than the clips", "a dynamics stage's run as its tokenizer",
    "clips whose chain states no shapes", "an adapter"])
def test_a_world_model_run_refuses_a_setup_it_cannot_train(stages, other_frames, tmp_path, change):
    """A stage that states a width the run derives, or names no tokenizer or a second one, whose model is
    another class than its objective trains, whose dynamics cannot hold its clips' frames, whose
    tokenizer, or whose saved tokenizer's run, is no tokenizer or was trained on other frames, over
    clips that state no shape, or with an adapter, is refused as its run is prepared."""
    root, clips = stages.root, stages.clips
    tokenizer = tokenizer_run(root, clips)
    dynamics = dynamics_run(root, clips, root / "tokenizer")
    model = dynamics.model
    runs = {
        "a tokenizer stage that states its frame": dataclasses.replace(
            tokenizer, model=tokenizer.model.with_fields(frame=[SIZE, SIZE, 1])),
        "a dynamics stage that states its latents": dataclasses.replace(
            dynamics, model=model.with_fields(latents=4)),
        "a dynamics stage with no tokenizer": dataclasses.replace(dynamics, tokenizer=None),
        "a tokenizer stage that names a tokenizer": dataclasses.replace(
            tokenizer, tokenizer=dynamics.tokenizer),
        "a dynamics model that holds fewer frames than the clips": dataclasses.replace(
            dynamics, model=model.with_fields(frames=WINDOW - 1)),
        "a dynamics model under a tokenizer's objective": dataclasses.replace(
            tokenizer, model=model),
        "a tokenizer of other frames than the clips": dataclasses.replace(dynamics, data=other_frames),
        "a dynamics stage's run as its tokenizer": dataclasses.replace(
            dynamics, tokenizer=TokenizerConfig(str(root / "dynamics"))),
        "clips whose chain states no shapes": dataclasses.replace(
            tokenizer, data=stored(tmp_path / "unstated", states=False)),
        "an adapter": dataclasses.replace(tokenizer, lora=LoRA(rank=2, modules=("dense",))),
    }
    with pytest.raises(ValueError):
        runs[change].prepare()
