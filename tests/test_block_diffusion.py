"""Published DiffusionGemma inference with tiny released-code reference weights.

The full checkpoint contains sliding/full attention, routed experts, shared
encoder/decoder weights, self-conditioning, and a vision tower. The committed
Transformers generate trajectory uses matched random inputs, not an assumed
identity between Torch and JAX seeds (tools/diffusion_gemma_reference.py).
The canvas logits are held to transformers' own DiffusionGemmaForBlockDiffusion,
run here in float32 and float64 over drawn prompts, canvases, previous logits
and pixels (check 1, `assert_canvas_logits`).
"""

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from interop_support import transformers_arms
from model_support import attending
from reference_error import assert_as_exact
from safetensors.numpy import load_file

from dew.interop import diffusion_gemma as adapter
from dew.nn.inputs import ModelInputs

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "hf"
WORKFLOW = FIXTURES / "diffusion-gemma-workflow"


@pytest.fixture(scope="module")
@attending("xla")
def system():
    config = json.loads((WORKFLOW / "config.json").read_text())
    model = adapter.build(config, dtype="float32")
    variables, _ = adapter.translate_weights(load_file(str(WORKFLOW / "model.safetensors")), config)
    process = adapter.generation_process(
        config, json.loads((WORKFLOW / "generation_config.json").read_text())
    )
    with np.load(WORKFLOW / "reference.npz") as stored:
        reference = {name: stored[name] for name in stored.files}
    with np.load(WORKFLOW / "numerics.npz") as stored:
        reference.update({name: stored[name] for name in stored.files})
    return model, variables, process, reference, config


def prefill(model, variables, prompt):
    cache = model.apply(variables, prompt.shape[0], method=model.init_cache, mutable=["cache"])[1]["cache"]
    return model.apply({**variables, "cache": cache}, prompt, method=model.encode,
                       mutable=["cache"])[1]["cache"]


CANVAS_SEEDS = 16
"""Each canvas site's declared seeds, sized by `seeds_for` paired (armada, 11-06): 8 to 16, but the sliding
window's 32 (`WINDOW_SEEDS`)."""
SPECIAL = 3
"""The fixtures' pad, end and start ids sit below it, and their image ids at 60 and above: a draw keeps
each where the fixture's prompt holds it and draws every other position (`canvas_draw`)."""


def transformers_model(directory: Path, canvas_length: int | None = None):
    """transformers' DiffusionGemmaForBlockDiffusion of `directory` in float32 with eager attention and
    experts (the grouped matmul has no float64 kernel): a whole checkpoint read by `from_pretrained`, or with
    `canvas_length` a released-layout fixture (its text config and text weights alone), built as its
    generator builds it (tools/diffusion_gemma_reference.py's `diffusion_gemma_model`) with its weights, every
    tensor but the vision tower's read."""
    import torch
    from safetensors.torch import load_file as torch_load
    from transformers.models.diffusion_gemma.modeling_diffusion_gemma import DiffusionGemmaForBlockDiffusion

    from tools.diffusion_gemma_reference import diffusion_gemma_model

    if canvas_length is None:
        model = DiffusionGemmaForBlockDiffusion.from_pretrained(str(directory), dtype=torch.float32,
                                                                local_files_only=True,
                                                                experts_implementation="eager")
    else:
        model = diffusion_gemma_model(json.loads((directory / "config.json").read_text()), canvas_length)
        loaded = model.load_state_dict(torch_load(str(directory / "model.safetensors")), strict=False)
        assert not loaded.unexpected_keys and all("vision" in name for name in loaded.missing_keys), loaded
        for module in model.modules():
            if hasattr(module, "experts") and hasattr(module.experts, "config"):
                module.experts.config._experts_implementation = "eager"
    model.set_attn_implementation("eager")
    return model.float().eval()


def canvas_draw(prompt: np.ndarray, canvas: np.ndarray, vocab: int, *, previous: bool = False,
                pixels: np.ndarray | None = None):
    """A seed's prompt and canvas of the fixture's, each ordinary id drawn and each structural one (the
    start id, an image's markers: below SPECIAL or from 60) kept where the fixture holds it; the previous
    logits normal where `previous`, and pixels uniform in [0, 1) of `pixels`' shape where given."""
    def ordinary(rng, ids):
        drawn = rng.integers(SPECIAL, 60, ids.shape)
        return np.where((ids < SPECIAL) | (ids >= 60), ids, drawn).astype(np.int32)

    def draw(seed):
        rng = np.random.default_rng([2219, prompt.size, canvas.size, seed])
        drawn = [ordinary(rng, prompt), ordinary(rng, canvas)]
        if previous:
            drawn.append(rng.standard_normal((*canvas.shape, vocab)).astype(np.float32))
        if pixels is not None:
            drawn.append(rng.uniform(size=pixels.shape).astype(np.float32))
        return tuple(drawn)
    return draw


def transformers_canvas(network, prompt, canvas, *rest):
    """transformers' canvas logits after `prompt`, self-conditioned on the previous logits where given, or
    with the prompt's images where pixels are (the reference's patches and their positions)."""
    from tools.diffusion_gemma_reference import media_inputs

    fields = {}
    if rest and rest[0].ndim == 3:
        fields["self_conditioning_logits"] = rest[0].to(next(network.parameters()).dtype)
    elif rest:
        fields = media_inputs(rest[0].to(next(network.parameters()).dtype))
    return {"logits": network(input_ids=prompt, decoder_input_ids=canvas, **fields).logits}


def dew_canvas(model, variables):
    """Dew's canvas logits after a drawn prompt, as `transformers_canvas` takes them."""
    def canvas_of(prompt, canvas, *rest):
        if rest and rest[0].ndim == 3:
            cache = prefill(model, variables, prompt)
            return model.apply({**variables, "cache": cache}, canvas, self_conditioning_logits=rest[0])
        if rest:
            inputs = ModelInputs(prompt, {"image_indices": jnp.where(prompt == 60, 0, -1)},
                                 {"pixel_values": rest[0]})
            cache = model.apply(variables, prompt.shape[0], method=model.init_cache,
                                mutable=["cache"])[1]["cache"]
            cache = model.apply({**variables, "cache": cache}, inputs,
                                method=lambda module, batch: module.encode(batch.tokens, **batch.kwargs()),
                                mutable=["cache"])[1]["cache"]
            return model.apply({**variables, "cache": cache}, canvas)
        return model.apply({**variables, "cache": prefill(model, variables, prompt)}, canvas)

    # Compiled as a sampler runs it, over its weights on the device as a loaded model holds them: eagerly,
    # its every layer's every op dispatched alone, a draw cost seconds where its program costs milliseconds.
    variables = jax.device_put(variables)
    return jax.jit(lambda *inputs: {"logits": canvas_of(*inputs)})


def assert_canvas_logits(model, variables, network, draw, label: str, seeds: int = CANVAS_SEEDS) -> None:
    """Dew's canvas logits (`dew_canvas`) as exact as transformers' float32 run of `network` against its
    float64 run over `seeds` draws (check 1)."""
    reference, truth = transformers_arms(network, transformers_canvas)
    assert_as_exact(dew_canvas(model, variables), reference, draw, label, seeds=seeds, truth_fn=truth)


@attending("xla")
def test_native_shared_model_forward_matches_reference(system):
    """Bare and self-conditioned canvas logits after drawn prompts of five
    tokens, held to transformers' own (`assert_canvas_logits`). Five prompt
    tokens exceed the four-token local window: every canvas query reads the
    same last three prefix keys and all four canvas keys, where the old
    query-relative mask changes these logits. A canvas step leaves the
    prompt's cache as it was."""
    model, variables, _, reference, _ = system
    network = transformers_model(WORKFLOW)
    for previous in (False, True):
        assert_canvas_logits(model, variables, network, canvas_draw(
            reference["prompt"], reference["canvas"], 64, previous=previous),
            "conditioned" if previous else "bare")
    cache = prefill(model, variables, reference["prompt"])
    before = jax.tree.map(np.asarray, cache)
    model.apply({**variables, "cache": cache}, reference["canvas"],
                self_conditioning_logits=reference["previous"])
    for expected, actual in zip(jax.tree.leaves(before), jax.tree.leaves(cache), strict=True):
        np.testing.assert_array_equal(actual, expected)


@attending("xla")
def test_multi_canvas_generation_matches_full_reference_loop(system):
    model, variables, process, reference, _ = system
    inputs = ModelInputs(jnp.asarray(reference["prompt"]))
    result = process.generate(model, variables, inputs, 7, key=jax.random.key(11))
    # Transformers returns the whole final canvas. Dew honors max_new_tokens
    # at its public result while refining the same four-token canvas internally.
    np.testing.assert_array_equal(result.tokens, reference["tokens"][:, :12])
    np.testing.assert_array_equal(result.lengths, [7, 7])
    np.testing.assert_array_equal(result.decoder_steps, reference["steps"])
    assert not bool(result.terminated.any())


@attending("xla")
@pytest.mark.parametrize("budget", [0, 3, 7])
def test_canvas_generation_can_resume_at_committed_boundaries(system, budget):
    from dew.diffusion.block import CanvasPlan, _advance, _begin, _materialize

    model, variables, process, reference, _ = system
    inputs = ModelInputs(jnp.asarray(reference["prompt"]))
    eos_ids = (int(reference["eos_id"]),)
    expected = process.generate(model, variables, inputs, budget, key=jax.random.key(11),
                                eos_token_ids=eos_ids, pad_token_id=0)
    plan = CanvasPlan(process, eos_ids, 0, budget)
    begin = jax.jit(lambda weights, data: _begin(model, weights, data, plan))
    advance = jax.jit(lambda weights, state: _advance(model, weights, state, jax.random.key(11), plan))
    state = begin(variables, inputs)
    for _ in range(plan.blocks):
        state = advance(variables, jax.device_get(state))
    result = _materialize(state, inputs.tokens.shape[1], budget)
    np.testing.assert_array_equal(result.tokens, expected.tokens)
    np.testing.assert_array_equal(result.lengths, expected.lengths)
    np.testing.assert_array_equal(result.terminated, expected.terminated)
    np.testing.assert_array_equal(result.decoder_steps, expected.decoder_steps)


@attending("xla")
def test_eos_finishes_rows_independently_and_padding_is_not_a_token(system):
    model, variables, process, reference, _ = system
    eos = int(reference["eos_id"])
    result = process.generate(model, variables, ModelInputs(jnp.asarray(reference["prompt"])),
                              7, key=jax.random.key(11), eos_token_ids=(eos,), pad_token_id=0)
    expected = reference["eos_tokens"][:, :12]
    np.testing.assert_array_equal(result.tokens, expected)
    np.testing.assert_array_equal(result.decoder_steps, reference["eos_steps"])
    np.testing.assert_array_equal(result.lengths, [1, 7])
    np.testing.assert_array_equal(result.terminated, [True, False])


@attending("xla")
def test_rows_that_stop_refining_run_no_further_denoiser_passes(system):
    """Transformers' stopping run (confidence 10, stability 0: each row stops after a canvas's first step):
    the tokens and the one step each canvas counts are its, and the denoiser runs those two passes alone,
    where a canvas ran its four steps whatever the rows' stops."""
    import dataclasses

    from flax import linen as nn

    model, variables, process, reference, _ = system
    stopping = dataclasses.replace(process, confidence_threshold=10.0, stability_threshold=0)
    passes = []

    def counted(next_fun, args, kwargs, context):
        if context.method_name == "__call__" and context.module.scope.path == ():
            jax.debug.callback(lambda: passes.append(1))
        return next_fun(*args, **kwargs)

    with nn.intercept_methods(counted):
        result = stopping.generate(model, variables, ModelInputs(jnp.asarray(reference["prompt"])), 7,
                                   key=jax.random.key(11))
    jax.effects_barrier()
    np.testing.assert_array_equal(result.tokens, reference["stopped"][:, :12])
    np.testing.assert_array_equal(result.decoder_steps, reference["stopped_steps"])
    assert len(passes) == 2, len(passes)


@attending("xla")
def test_checkpoint_export_keeps_updated_weights_and_generation(system):
    model, variables, process, reference, config = system
    changed = jax.tree.map(lambda value: value + jnp.asarray(0.001, value.dtype), variables)
    _, read = adapter.translate_weights(load_file(str(WORKFLOW / "model.safetensors")), config)
    # The vision tower and embedder go back through the layouts the load read them by, and through
    # those a tree built in Dew gives, alike.
    for vision in (read, None):
        exported = adapter.export_weights(model, changed, config, vision)
        restored, _ = adapter.translate_weights(exported, config)
        for wanted, actual in zip(jax.tree.leaves(changed), jax.tree.leaves(restored), strict=True):
            np.testing.assert_array_equal(actual, wanted)
    inputs = ModelInputs(jnp.asarray(reference["prompt"]))
    wanted = process.generate(model, changed, inputs, 7, key=jax.random.key(11))
    actual = process.generate(model, restored, inputs, 7, key=jax.random.key(11))
    np.testing.assert_array_equal(actual.tokens, wanted.tokens)


def released_fixture(name: str, canvas_length: int):
    """A released-layout fixture of tools/hf_reference.py read by Dew's wrapper translation, and by
    transformers (`transformers_model`)."""
    directory = FIXTURES / name
    config = {"model_type": "diffusion_gemma", "canvas_length": canvas_length,
              "text_config": json.loads((directory / "config.json").read_text())}
    model = adapter.build(config, dtype="float32")
    variables, _ = adapter.translate_weights(load_file(str(directory / "model.safetensors")), config)
    return directory, model, variables, transformers_model(directory, canvas_length)


@attending("xla")
def test_the_released_layout_denoiser_matches_the_reference():
    """tools/hf_reference.py's diffusion-gemma-denoise-tiny: the released
    checkpoint layout (text weights under both the encoder and the decoder
    prefix, a separate head, two full layers with routed experts), read
    through the public wrapper translation. Prompts of four and canvases of
    four, bare and self-conditioned, held to transformers' own
    (`assert_canvas_logits`)."""
    directory, model, variables, network = released_fixture("diffusion-gemma-denoise-tiny", 4)
    prompt, canvas = np.load(directory / "prompt.npy"), np.load(directory / "canvas.npy")
    for previous in (False, True):
        assert_canvas_logits(model, variables, network, canvas_draw(prompt, canvas, 64, previous=previous),
                             "released conditioned" if previous else "released bare")


@attending("xla")
def test_media_prefill_and_canvas_generation_match_reference(system):
    """The complete image-conditioned forward over drawn pixels and canvases,
    the vision tower included, held to transformers' own
    (`assert_canvas_logits`); and the image-conditioned generation, the
    reference's tokens and steps."""
    model, variables, process, reference, _ = system
    assert_canvas_logits(model, variables, transformers_model(WORKFLOW), canvas_draw(
        reference["image_prompt"], reference["canvas"], 64, pixels=reference["pixels"]), "image")
    inputs = ModelInputs(
        jnp.asarray(reference["image_prompt"]),
        {"image_indices": jnp.where(reference["image_prompt"] == 60, 0, -1)},
        {"pixel_values": jnp.asarray(reference["pixels"])})
    generated = process.generate(model, variables, inputs, 7, key=jax.random.key(11))
    np.testing.assert_array_equal(generated.tokens, reference["image_tokens"][:, :12])
    np.testing.assert_array_equal(generated.decoder_steps, reference["image_steps"])
