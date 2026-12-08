"""The general pretrained interface loads, generates, decodes and saves DiffusionGemma."""

import json
from dataclasses import replace
from pathlib import Path

import jax
import numpy as np
import pytest
from model_support import attending, moved

from dew.diffusion.block import BlockProcess
from dew.interop import Pretrained

FIXTURE = Path(__file__).resolve().parent / "fixtures/hf/diffusion-gemma-workflow"
PROMPTS = ["<bos> t5 t7 t9 t11", "<bos> t6 t8 t10 t12"]


@attending("xla")
def test_public_pretrained_text_workflow_and_checkpoint_readback(tmp_path):
    bundle = Pretrained.load(str(FIXTURE), dtype="float32", max_seq_len=32)
    inputs = bundle.processor(PROMPTS)
    task = bundle.block_generation()
    generated = task(PROMPTS, 7, key=jax.random.key(11))
    with np.load(FIXTURE / "reference.npz") as reference:
        np.testing.assert_array_equal(generated.tokens, reference["tokens"][:, :12])
        np.testing.assert_array_equal(generated.decoder_steps, reference["steps"])

    assert not hasattr(bundle, "text_generation")

    trained = jax.tree.map(lambda leaf: leaf + np.float32(0.001), bundle.variables)
    bundle.save(str(tmp_path), variables=trained)
    restored = Pretrained.load(str(tmp_path), dtype="float32", max_seq_len=32)
    for expected, actual in zip(jax.tree.leaves(trained), jax.tree.leaves(restored.variables),
                                strict=True):
        np.testing.assert_array_equal(actual, expected)
    restored_inputs = restored.processor(PROMPTS)
    np.testing.assert_array_equal(restored_inputs.tokens, inputs.tokens)
    result = restored.block_generation()(restored_inputs, 7, key=jax.random.key(11))
    assert result.tokens.shape == (2, 12)
    np.testing.assert_array_equal(result.decoder_steps, [8, 8])


@attending("xla")
def test_public_generation_override_keeps_canvas_semantics():
    bundle = Pretrained.load(str(FIXTURE), dtype="float32", max_seq_len=32)
    process = BlockProcess(canvas_length=4, vocab_size=64, max_steps=4)
    process = replace(process, stability_threshold=0, confidence_threshold=10.0)
    result = bundle.block_generation()(PROMPTS, 7, key=jax.random.key(11), process=process)
    with np.load(FIXTURE / "reference.npz") as reference:
        np.testing.assert_array_equal(result.tokens, reference["stopped"][:, :12])
        np.testing.assert_array_equal(result.decoder_steps, reference["stopped_steps"])


@attending("xla")
def test_block_generation_reads_its_ids_as_every_parser_of_ids_does():
    """A NumPy pad id generates as the Python one does (`dew.batch.token_id`), and a fraction or
    a flag where an id goes is refused before the loop runs."""
    bundle = Pretrained.load(str(FIXTURE), dtype="float32", max_seq_len=32)
    process = BlockProcess(canvas_length=4, vocab_size=64, max_steps=4)
    python = process.generate(bundle.model, bundle.variables, [[2, 5, 7]], 4, key=0, pad_token_id=0)
    arrays = process.generate(bundle.model, bundle.variables, [[2, 5, 7]], 4, key=0, pad_token_id=np.int64(0))
    np.testing.assert_array_equal(arrays.tokens, python.tokens)
    for wrong in ({"pad_token_id": 0.5}, {"eos_token_ids": (True,)}):
        with pytest.raises(ValueError):
            process.generate(bundle.model, bundle.variables, [[2, 5, 7]], 4, key=0, **wrong)


def test_public_pipeline_source_storage_and_saved_block_compute_are_independent(tmp_path):
    import jax.numpy as jnp
    import optax

    import dew
    from dew.batch import FROZEN
    from dew.inference import BlockGeneration
    from dew.inference.loading import place
    from dew.nn.diffusion_gemma import DiffusionGemma
    from dew.objectives.diffusion.block import BlockDiffusionObjective
    from dew.training import Checkpoints, Trainer

    bundle = Pretrained.load(str(FIXTURE), dtype="float32", param_dtype="bfloat16")
    assert isinstance(bundle.model, DiffusionGemma)
    source = dew.pipeline(str(FIXTURE), dtype="float32", param_dtype="bfloat16")
    assert isinstance(source, BlockGeneration)
    for expected, actual in zip(
        jax.tree.leaves(bundle.variables), jax.tree.leaves(source.variables), strict=True
    ):
        assert actual.dtype == expected.dtype
        np.testing.assert_array_equal(actual, expected)
    wanted = bundle.block_generation()([[1, 5, 7]], 3, key=4).host()
    actual = source([[1, 5, 7]], 3, key=4).host()
    np.testing.assert_array_equal(actual.tokens, wanted.tokens)
    np.testing.assert_array_equal(actual.decoder_steps, wanted.decoder_steps)

    objective = BlockDiffusionObjective(bundle.model, prompt_length=3, variables=bundle.variables)
    state = Trainer(objective, optax.sgd(0.01), key=jax.random.PRNGKey(2)).initial_state()
    checkpoints = Checkpoints(str(tmp_path))
    checkpoints.save(0, state, None, artifact=objective.inference_record())
    checkpoints.wait()
    restored = dew.pipeline(str(tmp_path), ema=False, dtype="bfloat16", param_dtype="float32")
    assert isinstance(restored, BlockGeneration)
    expected_vars = {name: jax.tree.map(lambda leaf: leaf.astype(jnp.float32), value)
                     if name in ("params", FROZEN) else value for name, value in state.variables.items()}
    expected_model = objective.model.clone(text=objective.model.text.clone(dtype=jnp.bfloat16))
    expected_task = BlockGeneration(expected_model, place(expected_vars, None, None),
                                    BlockProcess(expected_model.canvas_length, expected_model.vocab_size))
    assert jnp.dtype(restored.model.text.dtype) == jnp.dtype(jnp.bfloat16)
    for expected, actual in zip(
        jax.tree.leaves(expected_vars), jax.tree.leaves(restored.variables), strict=True
    ):
        assert actual.dtype == expected.dtype
        np.testing.assert_array_equal(actual, expected)
    result = restored([[1, 5, 7]], 3, key=8).host()
    expected = expected_task([[1, 5, 7]], 3, key=8).host()
    np.testing.assert_array_equal(result.tokens, expected.tokens)
    np.testing.assert_array_equal(result.decoder_steps, expected.decoder_steps)


def assert_transformers_reads(export, model, variables, reference):
    """transformers' DiffusionGemmaForBlockDiffusion loads `export` with a
    clean report, and Dew's bare and self-conditioned canvas logits (`model`
    on `variables`) are as exact as its float32 run against its float64 run
    over drawn prompts, canvases and previous logits of the fixture's shapes
    (check 1, test_block_diffusion's `assert_canvas_logits`). Returns its
    fp32 model."""
    from test_block_diffusion import assert_canvas_logits, canvas_draw
    from transformers.models.diffusion_gemma.modeling_diffusion_gemma import DiffusionGemmaForBlockDiffusion

    loaded, report = DiffusionGemmaForBlockDiffusion.from_pretrained(
        str(export), local_files_only=True, output_loading_info=True, experts_implementation="eager")
    assert not any(report.values()), report
    loaded = loaded.float().eval()
    loaded.set_attn_implementation("eager")
    vocab = loaded.config.text_config.vocab_size
    for previous in (False, True):
        assert_canvas_logits(model, variables, loaded, canvas_draw(
            reference["prompt"], reference["canvas"], vocab, previous=previous),
            "conditioned" if previous else "bare")
    return loaded


@attending("xla")
def test_transformers_reads_a_trained_export_at_dews_logits_and_tokens(tmp_path):
    """The export of a changed DiffusionGemma is a checkpoint transformers'
    DiffusionGemmaForBlockDiffusion loads with a clean report. On the
    fixture's prompt and canvas its bare and self-conditioned logits, in fp32
    and float64, hold Dew's on the changed weights to tests/reference_error.py's
    rule, and its generation from matched draws
    (tools/diffusion_gemma_reference.py) writes Dew's tokens."""
    import torch

    from dew.nn.inputs import ModelInputs
    from tools.diffusion_gemma_reference import reference_generation

    bundle = Pretrained.load(str(FIXTURE), dtype="float32", max_seq_len=32)
    changed = moved(bundle.variables, jax.random.key(5), 0.02)
    bundle.save(str(tmp_path), variables=changed)
    with np.load(FIXTURE / "reference.npz") as stored:
        reference = {name: stored[name] for name in stored.files}

    model = assert_transformers_reads(tmp_path, bundle.model, changed, reference)

    generated, _, _ = reference_generation(model, torch.from_numpy(reference["prompt"]))
    process = bundle.block_generation().process
    prompt = ModelInputs(jax.numpy.asarray(reference["prompt"]))
    ours = process.generate(bundle.model, changed, prompt, 7, key=jax.random.key(11))
    np.testing.assert_array_equal(ours.tokens, generated.sequences.numpy()[:, :12])


@attending("xla")
def test_transformers_reads_a_trained_image_reading_runs_export(tmp_path):
    """A block-diffusion run records its native model and no published config;
    `Pretrained.from_run` writes one from the model
    (`diffusion_gemma.published_config`: the text stack in
    diffusion_gemma_text's fields, the Gemma 4 tower's vision_config, the
    canvas). The export of a run of the image-reading model, its parameters
    moved, is read by transformers' DiffusionGemmaForBlockDiffusion at Dew's
    logits (`assert_transformers_reads`), and by Dew's own loader back to the
    run's model and logits."""
    from test_block_diffusion import prefill
    from test_inference import make_block_run
    from transformers import AutoConfig

    run = tmp_path / "run"
    run.mkdir()
    make_block_run(run, scale=0.02, tokenizer=str(FIXTURE), pad_token_id=5)
    exported = Pretrained.from_run(str(run), ema=False)
    exported.save(tmp_path / "export")
    assert (tmp_path / "export" / "tokenizer.json").read_bytes() == (FIXTURE / "tokenizer.json").read_bytes()
    # transformers reads the same text and vision configs out of the export as
    # out of the checkpoint the run started from, its stated context too beside
    # the run's smaller cache, but for the fixture's default_output_length,
    # which no class of transformers 5.16.1 declares. The image token ids are
    # transformers' defaults: Dew places images by position and keeps none.
    ours, published = (AutoConfig.from_pretrained(str(path)) for path in (tmp_path / "export", FIXTURE))
    assert exported.model.max_seq_len < published.text_config.max_position_embeddings
    assert ours.text_config.to_dict() == published.text_config.to_dict()
    vision = published.vision_config.to_dict()
    del vision["default_output_length"]
    assert ours.vision_config.to_dict() == vision
    with np.load(FIXTURE / "reference.npz") as stored:
        reference = {name: stored[name] for name in stored.files}
    assert_transformers_reads(tmp_path / "export", exported.model, exported.variables, reference)

    # At the run's own cache length, so both reads are one program on the same values: a longer cache
    # sums each query's keys over other tiles, which a GPU rounds otherwise.
    again = Pretrained.load(str(tmp_path / "export"), dtype="float32",
                            max_seq_len=exported.model.max_seq_len)
    assert again.model.conditioner == exported.model.conditioner
    assert again.model.canvas_length == exported.model.canvas_length

    def logits(bundle):
        # Compiled, as a run's reads are: the same program over each bundle's values.
        def read(variables, prompt, canvas):
            cache = prefill(bundle.model, variables, prompt)
            return bundle.model.apply({**variables, "cache": cache}, canvas)
        return np.asarray(jax.jit(read)(bundle.variables, reference["prompt"], reference["canvas"]))

    np.testing.assert_array_equal(logits(again), logits(exported))
    # Loaded stating no dtype, it computes in the run's own, its decoder's (row 4314).
    stated = exported.model.dtype
    computed = np.dtype(stated) if stated is not None else np.result_type(*(
        leaf.dtype for leaf in jax.tree.leaves(exported.variables["params"])))
    assert np.dtype(Pretrained.load(str(tmp_path / "export")).model.dtype) == computed

    # The run's task (its process, canvas budget and pad id) is the export's,
    # in a generation config transformers' own class reads.
    from transformers.models.diffusion_gemma.generation_diffusion_gemma import DiffusionGemmaGenerationConfig

    from dew.inference.tasks import BlockGeneration

    DiffusionGemmaGenerationConfig.from_pretrained(str(tmp_path / "export"))
    task, saved = again.block_generation(), BlockGeneration.from_run(str(run), ema=False)
    assert (task.process, task.max_new_tokens, task.pad_token_id) == (
        saved.process, saved.max_new_tokens, saved.pad_token_id) and task.pad_token_id == 5


@attending("xla")
@pytest.mark.parametrize("fixture", ["diffusion-gemma-workflow", "diffusion-gemma-sft"])
def test_a_runs_export_is_its_bundles_published_layout_where_transformers_builds_it(tmp_path, fixture):
    """`dew export` of a block-diffusion run (`export_run`, which asks the model's layout first,
    `source_layout`) writes the published layout its bundle writes (`Pretrained.from_run(...).save`),
    config and tensors alike, where transformers' DiffusionGemmaForBlockDiffusion builds the model (the
    image-reading fixture); Google's dense text-only model, which that class cannot build, exports as the
    run's native release, stating why (row 4784)."""
    from etils import epath
    from safetensors.numpy import load_file
    from test_inference import make_block_run

    from dew.config.release import Release
    from dew.inference.loading import released_model
    from dew.inference.tasks import SavedRun
    from dew.interop.saved_sources import export_run

    run = tmp_path / "run"
    run.mkdir()
    # The published layout writes its tokenizer's files, a byte vocabulary having none.
    published = fixture == FIXTURE.name
    make_block_run(run, fixture=fixture, scale=0.02, tokenizer=str(FIXTURE) if published else "byte",
                   pad_token_id=5)
    exported = tmp_path / "exported"
    export_run(SavedRun.pinned(str(run)), exported)
    if not published:
        assert released_model(epath.Path(exported))
        task = Release.load(str(exported)).task
        assert task is not None and "unstated" in task
        return
    saved = tmp_path / "saved"
    Pretrained.from_run(str(run)).save(saved)
    configs = [json.loads((path / "config.json").read_text()) for path in (exported, saved)]
    assert configs[0] == configs[1] and configs[0]["model_type"] == "diffusion_gemma"
    written, expected = (load_file(str(path / "model.safetensors")) for path in (exported, saved))
    assert sorted(written) == sorted(expected)
    for name, tensor in expected.items():
        np.testing.assert_array_equal(written[name], tensor, err_msg=name)


def test_a_block_decoder_subclasss_run_loads_as_its_native_release_and_exports_as_it(tmp_path):
    """A run of a DiffusionGemma subclass (`ScaledBlock`, a field of its own, its canvas forward scaled)
    over the published layout's fixture: the published config, which reads back DiffusionGemma itself,
    refuses it, so its layout is unwritable with that reason (`source_layout`); `Pretrained.load(run)` holds
    it as its native release, its model the subclass and its parameters the run's, its own export refused;
    and `dew export` writes the run's native release (row 15974: the load refused a run of no registered
    block class, and the export wrote it as the published DiffusionGemma, its own computation dropped)."""
    from etils import epath
    from model_support import ScaledBlock
    from test_inference import make_block_run

    from dew.config.release import Release
    from dew.inference.loading import released_model
    from dew.inference.tasks import SavedRun
    from dew.interop.decoder_parts import ExportRefused
    from dew.interop.diffusion_gemma import published_config
    from dew.interop.layouts import source_layout
    from dew.interop.saved_sources import export_run

    run = tmp_path / "run"
    run.mkdir()
    _, state = make_block_run(run, scale=0.02, tokenizer=str(FIXTURE), pad_token_id=5,
                              subclass=ScaledBlock)
    loaded = Pretrained.load(str(run))
    assert type(loaded.model) is ScaledBlock
    for leaf, trained in zip(jax.tree.leaves(jax.device_get(loaded.variables["params"])),
                             jax.tree.leaves(jax.device_get(state.variables["params"])), strict=True):
        np.testing.assert_array_equal(np.asarray(leaf), np.asarray(trained), strict=True)
    with pytest.raises(ExportRefused):
        published_config(loaded.model)
    layout = source_layout(loaded.model)
    assert not layout and layout.reason
    with pytest.raises(ExportRefused):
        loaded.export()
    exported = tmp_path / "exported"
    export_run(SavedRun.pinned(str(run)), exported)
    assert released_model(epath.Path(exported))
    task = Release.load(str(exported)).task
    assert task is not None and "unstated" in task


@attending("xla")
def test_a_model_the_published_config_cannot_carry_is_refused_by_field():
    """DiffusionGemma's text config fixes the 30 softcap, and transformers
    builds the projector from the tower's epsilon; a model that differs in
    either is refused naming it rather than written as one it is not."""
    from dew.interop.diffusion_gemma import published_config

    model = Pretrained.load(str(FIXTURE), dtype="float32").model
    assert published_config(model)["vision_config"]["model_type"] == "gemma4_vision"
    with pytest.raises(ValueError):
        published_config(model.clone(text=model.text.clone(final_logit_softcap=50.0)))
    projection = replace(model.conditioner.projection, norm_eps=1e-5)
    with pytest.raises(ValueError):
        published_config(model.clone(conditioner=model.conditioner.clone(projection=projection)))
