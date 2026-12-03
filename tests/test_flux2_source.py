"""Native FLUX.2 against the actual Diffusers 0.40.0 objects it reconstructs.

`tools/diffusers_flux2_reference.py` builds tiny `Flux2Transformer2DModel`
instances with every parameter moved off its initialization, saves each with
its real config and safetensors, and runs each as `Flux2Pipeline` runs it -
one token per latent position, the four-axis ids the pipeline lays out, the
timestep it has divided by the training count and the distilled guidance -
recording the forward and the gradients of the latent, the text states and
every parameter against a fixed cotangent. It walks two tiny
`AutoencoderKLFlux2`s the same way: the pipeline's encode of a reference
image and its decode of a result, through the 2x2 fold and the batch norm's
statistics.

The pipeline flattens its latent row-major, one token per position, so these
tests reshape between that and NHWC with numpy's own reshape.
"""

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import tool_support
from interop_support import assert_transformer_exports, extract_fixture, fixture_arrays, source_transformer
from model_support import attending
from reference_error import as_given, assert_as_exact

from dew.interop.autoencoders.flux2 import load_flux2_vae
from dew.interop.diffusion import flux2_fields, flux2_path
from dew.nn.backbones.flux2 import Flux2Transformer
from dew.nn.inputs import DenoisingCondition

ROOT = Path(__file__).resolve().parents[1]
CASES = ("dev", "rect", "unguided", "narrow")
@pytest.fixture(scope="module")
def source(tmp_path_factory):
    return extract_fixture(ROOT / "tests/fixtures/flux2_source.tar.xz",
                           tmp_path_factory.mktemp("flux2-source"))


@pytest.fixture(scope="module")
def record(source):
    return json.loads((source / "flux2_transformer.json").read_text())


@pytest.fixture(scope="module")
def arrays(source):
    return fixture_arrays(source / "flux2_transformer.npz")


def load(source, name):
    return source_transformer(source, name, Flux2Transformer, flux2_fields, flux2_path)


def walk(name, arrays, record):
    rows, columns = record["cases"][name]["grid"]
    latent = arrays[f"{name}.latent"].reshape(-1, rows, columns, arrays[f"{name}.latent"].shape[-1])
    guidance = arrays[f"{name}.guidance"]
    condition = DenoisingCondition(jnp.asarray(arrays[f"{name}.context"]),
                                   guidance=jnp.asarray(guidance) if guidance.size else None)
    return jnp.asarray(latent), jnp.asarray(arrays[f"{name}.times"]), condition, (rows, columns)


@attending("xla")
@pytest.mark.parametrize("name", CASES)
def test_every_published_tensor_maps_and_exports_bit_identical(source, name):
    _, params, layouts = load(source, name)
    assert_transformer_exports(source, name, layouts, params)


def nhwc(array):
    return np.asarray(array).transpose(0, 2, 3, 1)


PIPELINE_SEEDS = 8
"""The autoencoder's, encoders' and pipeline's declared seeds for check 1, sized by `seeds_for` paired as
each check confirmed them."""


@pytest.mark.network
def test_the_published_autoencoder_matches_the_source(monkeypatch):
    """FLUX.2's VAE as `FLUX.2-klein-4B` publishes it (the one FLUX.2 [dev] ships), downloaded, over drawn
    smooth 128x192 images: the pipeline's folded, normalized latent and a corner of its decode on par with
    the source run in float32 on the device Dew runs on, its matmuls and convolutions in fp32 (no TF32)
    (check 1), the truth the source's float64 twin on the CPU. On an A100 cuDNN's fp32 convolutions put the
    source's latent 2.3 times as far from float64 as the CPU's arithmetic does, Dew's alike (ledger 1703),
    so a GPU run is judged against the source on its GPU."""
    import torch

    from _dew_torch.precision import float64, float64_twin

    monkeypatch.syspath_prepend(str(ROOT / "tools"))
    tool = tool_support.load("diffusers_flux2_reference")
    repo, revision = tool.PUBLISHED_VAE
    autoencoder, params, _, _ = load_flux2_vae(repo, revision=revision)
    device = {"gpu": "cuda", "cpu": "cpu"}[jax.devices()[0].platform]
    if device == "cuda" and not torch.cuda.is_available():
        pytest.fail("the source runs on the GPU Dew runs on, and this torch has no CUDA")
    source = tool.published_vae()
    wide = float64_twin(source)
    source = source.to(device)

    def draw(seed):
        smooth = tool.smooth_image()
        noise = np.random.default_rng([231, seed]).standard_normal(smooth.shape) * 0.05
        return (np.clip(smooth + noise, -1, 1).astype(np.float32),)

    @as_given
    def walked(image):
        latent = autoencoder.encode(params, nhwc(image))
        pixels = autoencoder.decode(params, latent)[:, :tool.CROP, :tool.CROP]
        return {"latent": np.asarray(latent), "pixels": np.asarray(pixels)}

    def source_walk(model, dtype, image):
        with torch.no_grad():
            mean = model.bn.running_mean.view(1, -1, 1, 1)
            std = torch.sqrt(model.bn.running_var.view(1, -1, 1, 1) + model.config.batch_norm_eps)
            folded = Flux2Pipeline._patchify_latents(model.encode(
                torch.from_numpy(image).to(next(model.parameters()).device, dtype)).latent_dist.mode())
            pixels = model.decode(Flux2Pipeline._unpatchify_latents(folded)).sample
            return {"latent": nhwc(((folded - mean) / std).cpu()), "pixels": nhwc(pixels.cpu())[:, :tool.CROP,
                                                                                                :tool.CROP]}

    from diffusers import Flux2Pipeline

    held = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    try:
        @as_given
        def truth(image):
            with float64():
                return source_walk(wide, torch.float64, image)

        assert_as_exact(walked, as_given(lambda image: source_walk(source, torch.float32, image)), draw,
                        "published FLUX.2 VAE", seeds=PIPELINE_SEEDS, truth_fn=truth)
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = held


@pytest.fixture(scope="module")
@attending("xla")
def klein(source):
    from dew.interop.pretrained import Pretrained

    return Pretrained.load(str(source / "pipeline"), dtype="float32")


WORDS = ("a", "red", "green", "blue", "cat", "bird", "on", "mat", "tiny", "photo", "of", "tree")
"""The words a drawn prompt is made of."""


def words(*rows) -> list[str]:
    return [" ".join(WORDS[index] for index in row) for row in rows]


@pytest.fixture(scope="module")
def klein_pipelines(source):
    """The saved [klein] pipeline Diffusers loads in float32, and its float64 twin (each module's
    `float64_twin`, its scheduler the class's independent float64 oracle, tools/float64_schedulers.py)
    with the run that widens it: `walk(pipe, torch.float64)` inside `float64`."""
    import copy

    import torch
    from diffusers import Flux2KleinPipeline

    from _dew_torch.precision import float64, float64_twin

    def widened_walk(walk, model):
        with float64():
            return walk(model, torch.float64)
    narrow = Flux2KleinPipeline.from_pretrained(source / "pipeline", torch_dtype=torch.float32,
                                                local_files_only=True)
    narrow.set_progress_bar_config(disable=True)
    wide = copy.deepcopy(narrow)
    for name, component in narrow.components.items():
        if isinstance(component, torch.nn.Module):
            setattr(wide, name, float64_twin(component))
    wide.scheduler = tool_support.scheduler_oracles().oracle_of(narrow.scheduler)
    return narrow, wide, widened_walk


