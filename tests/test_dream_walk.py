"""Dream's own sampling and Dew's walk of it (ledger 2263): a Dream release's task builds from its generation
config and its own sampling code (`generation_utils.py`), and walks as that code's `diffusion_generate`
does at `alg='origin'` (its `_sample`), which tools/dream_walk_reference.py records on dream-tiny
(tests/fixtures/hf/dream-tiny/origin.json)."""

import json
import shutil
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from dream_walk_support import CODE, RELEASES
from model_support import attending
from tool_support import load

from dew.interop import Pretrained

FIXTURES = Path(__file__).parent / "fixtures" / "hf"
TOKEN_IDS = ("bos_token_id", "eos_token_id", "pad_token_id", "mask_token_id")
"""The generation config's ids, the release's vocabulary's, which the tiny's replace."""


def snapshot(release: str, root: Path, generation: dict | None = None) -> Path:
    """dream-tiny as `release` ships it, under `root`: its config naming its own code (`auto_map`), its
    generation config (`generation`, else the release's pinned file whole) at the tiny's ids, and the
    release's own code, the modules its config names and the `generation_utils.py` its model imports
    (`CODE`, each its pinned copy)."""
    fixture = RELEASES[release][0]
    directory = Path(shutil.copytree(FIXTURES / "dream-tiny", root / release))
    config = json.loads((directory / "config.json").read_text())
    config["auto_map"] = json.loads((FIXTURES / fixture / "config.json").read_text())["auto_map"]
    (directory / "config.json").write_text(json.dumps(config))
    pinned = json.loads((FIXTURES / fixture / "generation_config.json").read_text())
    stated = ({name: value for name, value in pinned.items() if name not in TOKEN_IDS} if generation is None
              else generation)
    tiny = {"bos_token_id": 1, "pad_token_id": 0, "mask_token_id": config["mask_token_id"]}
    (directory / "generation_config.json").write_text(json.dumps({**stated, **tiny}))
    for file in CODE:
        shutil.copy(load("fetched_fixtures").local(FIXTURES / fixture / "release" / file), directory / file)
    return directory


@attending("xla")
def test_a_run_over_a_dream_release_saves_and_serves_its_walk(tmp_path):
    """An objective over a loaded Dream release takes the release's walk by default, the end of its grid
    among it (ledger 2563): a run of it saves the walk, and the run's task (`MaskedGeneration.from_run`,
    `dew.pipeline` of the run) walks the release's grid and generates the live task's tokens. The source
    written back (`Pretrained.save`) carries its own code, its sampling among it, and reloads with the
    same walk."""
    import grain.python as grain
    import optax

    from dew.checkpoints import Checkpoints
    from dew.data import ByteTokenizer
    from dew.data.dataset import Loader
    from dew.diffusion.discrete import MDLM
    from dew.inference import RunProcessor, pipeline
    from dew.inference.tasks import MaskedGeneration
    from dew.objectives.diffusion.masked import MaskedDiffusionObjective
    from dew.training import Trainer

    source = Pretrained.load(snapshot("dream", tmp_path), dtype="float32")
    walk = source.masked_walk
    walked = (walk.solver, walk.steps, walk.block, walk.endpoint)
    objective = MaskedDiffusionObjective(source, MDLM(mask_id=source.model.mask_token_id)(), 8,
                                         ema_decay=None, processor=RunProcessor(ByteTokenizer()))
    assert (objective.solver, objective.steps, objective.block, objective.process.endpoint) == walked
    rows = jax.device_count()
    stream = grain.MapDataset.source([{"text": np.full((rows, 8), 7, np.int32)}]).repeat().to_iter_dataset()
    data = Loader(train=lambda partition: iter(stream), val=None, records=rows, batch=rows)
    run = tmp_path / "run"
    trainer = Trainer(objective, optax.sgd(0.05), key=jax.random.key(19), checkpoints=Checkpoints(str(run)))
    state = trainer.fit(data, steps=1, checkpoint_every=1, log_every=1)
    prompt = jnp.asarray([[3, 5, 6]], jnp.int32)
    expected = objective.pipeline(state)(prompt, 8, key=7).host().tokens
    for restored in (MaskedGeneration.from_run(str(run)), pipeline(str(run))):
        assert (restored.solver, restored.steps, restored.block, restored.process.endpoint) == walked
        np.testing.assert_array_equal(restored(prompt, 8, key=7).host().tokens, expected)
    source.save(tmp_path / "saved")
    assert Pretrained.load(tmp_path / "saved", dtype="float32").masked_walk == walk


@attending("xla")
def test_a_run_over_a_dream_release_resumes_walking_its_walk(tmp_path):
    """A run over a Dream release resumed from its own step, its release read nowhere, trains on and saves
    the release's walk, its grid's end among it, as its first step did (row 15505: the resume built its
    step's model alone and walked MDLM's, which its trainer refused as another computation)."""
    from run_kinds import dreamed, trained

    from dew.inference.tasks import MaskedGeneration
    from dew.interop import PretrainedMaskedDecoder

    run = dreamed(tmp_path, drawn=False)
    trained(run, tmp_path, "walked", trainer={"name": "walked", "checkpoint_final": True})
    trained(run, tmp_path, "walked", trainer={"name": "walked", "steps": 2, "checkpoint_final": True})
    tasks = [MaskedGeneration.from_run(str(tmp_path / "runs" / "walked"), step=step) for step in (1, 2)]
    loaded = Pretrained.load(tmp_path / "dream", dtype="float32")
    assert isinstance(loaded, PretrainedMaskedDecoder) and loaded.masked_walk is not None
    walk = loaded.masked_walk
    assert [(task.solver, task.steps, task.block, task.process.endpoint) for task in tasks] == [
        (walk.solver, walk.steps, walk.block, walk.endpoint)] * 2
