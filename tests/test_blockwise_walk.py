"""A masked walk a block at a time (`DiscreteProcess.generate`'s `block`) and LLaDA2's reveal (`Confident`),
against LLaDA2's release (inclusionAI/LLaDA2.0-mini@dad945c, its own `generate`, recorded by
tools/llada_moe_reference.py --generate; ledger 1061)."""

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from model_support import attending

from dew.diffusion.discrete import MDLM, Confident, Unmask
from dew.interop import Pretrained

FIXTURES = Path(__file__).parent / "fixtures" / "hf"


@attending("xla")
def test_a_run_over_llada2_saves_and_serves_its_walk(tmp_path):
    """An objective over a loaded LLaDA2.0 source takes its walk by default (`masked_walk`); a run of
    it saves the walk in its record, and the run's task (`MaskedGeneration.from_run`, `dew.pipeline` of
    the run) holds the same solver, block and steps and generates the live task's tokens, as
    `dew.pipeline` of the source itself walks (ledger 2174)."""
    import grain.python as grain
    import optax

    from dew.checkpoints import Checkpoints
    from dew.data import ByteTokenizer
    from dew.data.dataset import Loader
    from dew.inference import RunProcessor, pipeline
    from dew.inference.tasks import MaskedGeneration
    from dew.objectives.diffusion.masked import MaskedDiffusionObjective
    from dew.training import Trainer

    source = Pretrained.load(FIXTURES / "llada2-tiny", dtype="float32")
    walk = source.masked_walk
    solver, steps, block = walk.solver, walk.steps, walk.block
    # LLaDA2.2 generates with an editing stage Dew does not run: its source, and a config Dew's export
    # writes for it (its block routing, no DELETE or SPLIT ids), take MDLM.
    from dew.interop.hf_decoders import family_entry

    assert Pretrained.load(FIXTURES / "llada22-tiny").masked_walk is None
    exported = {**json.loads((FIXTURES / "llada22-tiny" / "config.json").read_text())}
    for field in ("delete_token_id", "split_token_id"):
        exported.pop(field)
    assert family_entry("llada2_moe").masked_walk(exported, {}, None) is None
    assert isinstance(pipeline(str(FIXTURES / "llada2-tiny")).solver, Confident)
    objective = MaskedDiffusionObjective(source, MDLM(mask_id=source.model.mask_token_id)(), 8,
                                         ema_decay=None, processor=RunProcessor(ByteTokenizer()))
    assert (objective.solver, objective.steps, objective.block) == (solver, steps, block)
    # A solver the caller names walks whole rows unless it names a block too (ledger 2231).
    named = MaskedDiffusionObjective(source, MDLM(mask_id=source.model.mask_token_id)(), 8, ema_decay=None,
                                     processor=RunProcessor(ByteTokenizer()), solver=Unmask())
    assert named.block is None
    rows = jax.device_count()
    stream = grain.MapDataset.source([{"text": np.full((rows, 8), 7, np.int32)}]).repeat().to_iter_dataset()
    data = Loader(train=lambda partition: iter(stream), val=None, records=rows, batch=rows)
    state = Trainer(objective, optax.sgd(0.05), key=jax.random.key(19),
                    checkpoints=Checkpoints(str(tmp_path / "run"))).fit(data, steps=1, checkpoint_every=1,
                                                                         log_every=1)
    live = objective.pipeline(state)
    prompt = jnp.asarray([[3, 5, 6]], jnp.int32)
    expected = live(prompt, 8, key=7).host().tokens
    for restored in (MaskedGeneration.from_run(str(tmp_path / "run")), pipeline(str(tmp_path / "run"))):
        assert (restored.solver, restored.steps, restored.block) == (solver, steps, block)
        np.testing.assert_array_equal(restored(prompt, 8, key=7).host().tokens, expected)


