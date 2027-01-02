"""The masked-diffusion sampler and the held-weights seam on a loaded checkpoint.

The sampler half runs tokens in and tokens out. The seam half is what lets a
run continue from LLaDA's or Dream's released weights: the objective reports
the loaded tree through `held_variables`, the trainer binds it as the
initializer's argument and builds its state from it. The trained
source-format export of both families lives in test_masked_diffusion_export.py.
"""

from dataclasses import replace
from importlib import import_module
from pathlib import Path

import grain.python as grain
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from arm_arithmetic import float64_held
from model_support import attending, float64_twin
from reference_error import assert_as_exact, dew_path, widened
from scenario_contract import kept_until

from dew.checkpoints import Checkpoints
from dew.data import ByteTokenizer
from dew.data.dataset import Loader
from dew.diffusion.discrete import MDLM
from dew.inference import RunProcessor, pipeline
from dew.interop import Pretrained
from dew.nn.inputs import ModelInputs
from dew.nn.projections import model_tree
from dew.objectives.diffusion.masked import MaskedDiffusionObjective
from dew.training import Trainer

import_module("dew.nn.backbones.causal_transformer")  # registers the backbone

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "hf"


CONVERTED_SEEDS = 8
"""The converted masked decoder's logits site's declared check-1 seeds against its float64 twin: `seeds_for`
paired, on armada's CPU, every family's (mc-sizing2 at a0bc1bbfe, 11-12)."""


@pytest.fixture(scope="module", params=["llada-tiny", "dream-tiny", "llada-moe-tiny",
                                      "llada-moe-v2-tiny", "llada2-tiny", "llada22-tiny"])
@attending("xla")
def masked_source(request):
    source = Pretrained.load(FIXTURES / request.param, dtype="float32")
    tokens = jnp.asarray([[0, 120, 5, 6], [1, 2, 3, 4], [0, 0, 7, 8]])
    fields = {"attention_mask": jnp.asarray([[0, 1, 1, 1], [1, 1, 1, 1], [0, 0, 1, 1]], bool),
              "positions": jnp.asarray([[0, 3, 4, 5], [0, 1, 2, 3], [0, 0, 4, 5]])}
    return source, ModelInputs(tokens, fields)


@attending("xla")
@pytest.mark.parametrize("masked_source", ["dream-tiny", "llada2-tiny"], indirect=True)
def test_masked_training_resume_publish_and_run_pipeline(masked_source, tmp_path):
    """A masked run resumes to the run that never stopped, is served live, averaged and converted, and
    publishes its source, which generates as the run does: over a dense decoder walking whole rows, and one of
    experts walking a block at a time. What loading, packing and exporting each family's source asks is
    `test_a_masked_task_packs_its_projections_as_a_decoder_does`'s, over every one."""
    source, prompt = masked_source
    model = source.model.clone(dtype=jnp.bfloat16)
    # A nondefault walk must survive the run record. The published source's own default is checked below.
    objective = MaskedDiffusionObjective(model, MDLM(mask_id=120)(), 8, steps=4, variables=source.variables,
                                        ema_decay=0.5, processor=RunProcessor(ByteTokenizer()))
    rows = jax.device_count()
    batch = {"text": np.full((rows, 8), 7, np.int32)}
    stream = grain.MapDataset.source([batch]).repeat().to_iter_dataset()
    data = Loader(train=lambda partition: iter(stream), val=None, records=rows, batch=rows)
    key = jax.random.key(19)
    uninterrupted = tmp_path / "uninterrupted"
    def fit(directory):
        return Trainer(objective, optax.sgd(0.05), key=key, checkpoints=Checkpoints(str(directory))).fit(
            data, steps=2, checkpoint_every=1, log_every=1)
    direct = fit(uninterrupted)
    resumed = fit(kept_until(uninterrupted, "run"))
    for left, right in zip(jax.tree.leaves(resumed.variables), jax.tree.leaves(direct.variables),
                           strict=True):
        np.testing.assert_array_equal(left, right)
    for left, right in zip(jax.tree.leaves(resumed.averaged), jax.tree.leaves(direct.averaged), strict=True):
        np.testing.assert_array_equal(left, right)

    live = objective.pipeline(resumed, ema=False)
    averaged = objective.pipeline(resumed)
    restored = pipeline(str(tmp_path / "run"), ema=False)
    restored_ema = pipeline(str(tmp_path / "run"))
    for expected, actual in ((live, restored), (averaged, restored_ema)):
        np.testing.assert_array_equal(actual(prompt, key=7).host().tokens,
                                      expected(prompt, 8, key=7).host().tokens)
    masked = jnp.full((1, 8), 120, jnp.int32)
    logits = jax.jit(model.apply)
    assert not np.array_equal(logits(live.variables, masked), logits(averaged.variables, masked))
    assert restored.model.dtype == jnp.bfloat16
    assert all(leaf.dtype == jnp.float32 for leaf in jax.tree.leaves(restored.variables))
    converted = pipeline(str(tmp_path / "run"), ema=False, dtype="float32", param_dtype="bfloat16")
    reference = replace(live, model=model.clone(dtype=jnp.float32),
                        variables={**live.variables, 'params': jax.tree.map(
                            lambda leaf: leaf.astype(jnp.bfloat16), live.variables['params'])})
    np.testing.assert_array_equal(converted(prompt, key=7).host().tokens,
                                  reference(prompt, 8, key=7).host().tokens)
    assert converted.model.dtype == jnp.float32
    held = model_tree(converted.model, converted.variables)
    assert jax.tree.map(lambda leaf: leaf.dtype, held) == jax.tree.map(
        lambda leaf: leaf.dtype, reference.variables)
    expected_logits = jax.jit(lambda tokens: reference.model.apply(reference.variables, tokens))
    actual_logits = jax.jit(lambda tokens: converted.model.apply(converted.variables, tokens))
    # The truth is the reference's model in float64 over its bfloat16 weights' values (row 5145): the
    # reference's own float32 logits widened would make it exact by construction.
    wide_model, wide_variables = float64_twin(reference.model), float64_held(reference.variables)

    def truth(tokens):
        return wide_model.apply(wide_variables, tokens)

    def drawn(seed):
        return (np.asarray([(np.arange(8) + seed) % model.vocab_size], np.int32),)

    label = 'converted masked decoder logits'
    assert_as_exact(actual_logits, dew_path(expected_logits), drawn, label, truth_fn=truth,
                    seeds=CONVERTED_SEEDS)

    source.save(tmp_path / "published", variables=resumed.variables)
    reloaded = Pretrained.load(tmp_path / "published", dtype="bfloat16")
    # A published source generates by its family's own recipe (LLaDA2's blockwise walk), which the
    # run's task computes too under the same solver, block and steps.
    published = reloaded.text_generation()
    expected = replace(live, solver=published.solver, block=published.block, steps=published.steps)(
        prompt, 8, key=7).host().tokens
    np.testing.assert_array_equal(published(prompt, 8, key=7).host().tokens, expected)
    # A pipeline over the published source draws as the run's task does, both on the run's kernel: two
    # kernels' roundings part a near tie of sampled scores (a template's against the reference's on CPU),
    # which check 1 qualifies across kernels, never a token (testing.md).
    piped = pipeline(str(tmp_path / "published"), dtype="bfloat16")
    np.testing.assert_array_equal(piped(prompt, 8, key=7).host().tokens, expected)
    raw = restored(["a", "bc"], 3, key=7, steps=3)
    assert raw.text == restored.decode(raw)


PACKED_SEEDS = 32
"""The declared seeds for check 1 of the packed masked logits (`assert_as_exact`), sized by
`seeds_for` on armada over every masked fixture."""


def masked_draw(model):
    """One seeded masked canvas: a row of tokens with about half masked, at the fixtures' length."""
    def draw(seed):
        rng = np.random.default_rng([0x1615, seed])
        tokens = rng.integers(0, model.vocab_size, (2, 8), dtype=np.int32)
        return (np.where(rng.random((2, 8)) < 0.5, model.mask_token_id, tokens).astype(np.int32),)
    return draw


@attending("xla")
def test_a_masked_task_packs_its_projections_as_a_decoder_does(masked_source, tmp_path):
    """A bidirectional masked model packs its projection groups at load, as a decoder does: the task
    the pipeline loads holds them packed; its denoising logits are on par with the unpacked
    model's (check 1); its canvases are those of a task over the unpacked tree, which packs the same
    groups in its call; and unpacking gives back the source's tree, exporting as the source does."""
    from dew.nn.projections import packed_layout

    source, prompt = masked_source
    source.save(tmp_path / "source")
    task = pipeline(str(tmp_path / "source"), dtype="float32")
    groups, _ = packed_layout(task.model, task.variables)
    assert groups, "the masked task holds its projections packed"
    for ours, theirs in zip(jax.tree.leaves(model_tree(task.model, task.variables)),
                            jax.tree.leaves(source.variables), strict=True):
        np.testing.assert_array_equal(np.asarray(ours), np.asarray(theirs))
    exported, canonical = source.export(task.variables), source.export()
    assert exported.keys() == canonical.keys()
    for name, tensor in canonical.items():
        np.testing.assert_array_equal(np.asarray(exported[name]), np.asarray(tensor), err_msg=name)

    def apart(tokens):
        return source.model.apply(source.variables, tokens)

    def exact(tokens):
        """The unpacked model in float64, its weights widened exactly."""
        return source.model.clone(dtype=jnp.float64).apply(widened(source.variables), tokens)

    assert_as_exact(jax.jit(lambda tokens: task.model.apply(task.variables, tokens)),
                    dew_path(jax.jit(apart)),
                    masked_draw(source.model), "packed masked logits", seeds=PACKED_SEEDS,
                    truth_fn=exact)
    held_apart = replace(task, variables=source.variables)
    np.testing.assert_array_equal(task(prompt, 8, key=7, steps=4).host().tokens,
                                  held_apart(prompt, 8, key=7, steps=4).host().tokens)




def test_a_block_walk_holds_only_the_slots_its_last_block_holds_past_its_response():
    """A masked walk of blocks of 4 over a bidirectional model of 6 places, after 2-token prompts: a 2-token
    response ends on its block's end and generates in the 4 places, where the walk reserved a whole block's 3
    slots past any response and refused it; a 3-token response, whose block runs 3 slots past it to 8, is
    refused."""
    from dew.nn.backbones.causal_transformer import CausalTransformer

    model = CausalTransformer(vocab_size=16, emb_features=8, num_layers=1, num_heads=2, mlp_features=16,
                              max_seq_len=6, causal=False)
    variables = model.init(jax.random.key(0), jnp.zeros((1, 6), jnp.int32))
    process, prompt = MDLM(mask_id=15)(), np.arange(4, dtype=np.int32).reshape(2, 2)
    fits = process.generate(model, variables, prompt, 2, key=0, steps=2, block=4)
    assert np.asarray(fits.tokens).shape == (2, 4)
    with pytest.raises(ValueError):
        process.generate(model, variables, prompt, 3, key=0, steps=2, block=4)
