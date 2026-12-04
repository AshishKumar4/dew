#!/usr/bin/env python3
"""The original-format single-file checkpoint tests/test_interop_p1.py loads.

    <diffusers venv>/bin/python tools/single_file_reference.py

(~/.cache/dew/reference-venvs/qwen-image carries a diffusers whose pipelines
import.) It builds a random tiny Stable Diffusion pipeline at the block and
layer counts diffusers' reverse script hard-codes (Stable Diffusion 1.5's),
small widths, and the committed tiny pipeline's 514-token tokenizer
(tests/fixtures/tiny_diffusers.tar.xz). The reverse script, fetched at
diffusers v0.34.0 rather than copied here, writes it as one original-format
file, tests/fixtures/single_file/sd/sd.safetensors, next to the pipeline's
configs (configs/).
"""

import shutil
import sys
import tarfile
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "single_file" / "sd"
SCRIPT = "convert_diffusers_to_original_stable_diffusion.py"


def tiny_pipeline(directory: Path, tokenizer_from: Path) -> None:
    """A random pipeline at the topology the reverse script's fixed block and
    layer counts describe, at small widths."""
    import torch
    from diffusers.models.autoencoders.autoencoder_kl import AutoencoderKL
    from diffusers.models.unets.unet_2d_condition import UNet2DConditionModel
    from diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion import StableDiffusionPipeline
    from diffusers.schedulers.scheduling_ddim import DDIMScheduler
    from transformers import CLIPTextConfig, CLIPTextModel, CLIPTokenizer

    torch.manual_seed(0)
    # Each model's and pipeline's config as its own save writes it: their signatures name one-element
    # tuples for these fields and a scheduler enum for the scheduler, and no None for a dropped component.
    vae_config: dict[str, Any] = dict(
        block_out_channels=(8, 8, 16, 16), layers_per_block=2, norm_num_groups=4,
        down_block_types=("DownEncoderBlock2D",) * 4, up_block_types=("UpDecoderBlock2D",) * 4,
        latent_channels=4, sample_size=16)
    # Built in this order, the random weights' draws the committed fixture's.
    vae = AutoencoderKL(**vae_config)
    text = CLIPTextModel(CLIPTextConfig(hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                                        num_attention_heads=2, vocab_size=514, max_position_embeddings=77))
    tokenizer = CLIPTokenizer.from_pretrained(tokenizer_from)
    unet_config: dict[str, Any] = dict(
        sample_size=8, block_out_channels=(8, 16, 16, 16), layers_per_block=2, norm_num_groups=4,
        down_block_types=("CrossAttnDownBlock2D",) * 3 + ("DownBlock2D",),
        up_block_types=("UpBlock2D",) + ("CrossAttnUpBlock2D",) * 3,
        cross_attention_dim=16, attention_head_dim=4)
    # Its components as its own save writes them: a scheduler its signature types as an enum, and no
    # None for a dropped component.
    components: dict[str, Any] = dict(
        vae=vae, text_encoder=text, tokenizer=tokenizer, unet=UNet2DConditionModel(**unet_config),
        scheduler=DDIMScheduler(), safety_checker=None, feature_extractor=None, requires_safety_checker=False)
    StableDiffusionPipeline(**components).save_pretrained(directory, safe_serialization=True)


def _reverse_script(scratch: Path):
    from reference_source import fetched, loaded

    script = scratch / SCRIPT
    script.write_text(fetched(
        f"https://raw.githubusercontent.com/huggingface/diffusers/v0.34.0/scripts/{SCRIPT}"))
    argv, sys.argv = sys.argv, ["convert"]
    convert = loaded("convert", script)
    sys.argv = argv
    return convert


def _original(pipeline: Path, convert) -> dict:
    """The reverse script's original-format state dict (its `__main__`, which
    is not importable, composed from its functions the same way)."""
    from safetensors.torch import load_file

    weights = "diffusion_pytorch_model.safetensors"
    unet = convert.convert_unet_state_dict(load_file(pipeline / "unet" / weights))
    vae = convert.convert_vae_state_dict(load_file(pipeline / "vae" / weights))
    # A released file names CLIP-L as transformers' CLIPTextModel did before
    # 5.6 flattened it: under `text_model.`.
    text = {name if name.startswith("text_model.") else f"text_model.{name}": value
            for name, value in load_file(pipeline / "text_encoder" / "model.safetensors").items()}
    return {**{f"model.diffusion_model.{k}": v for k, v in unet.items()},
            **{f"first_stage_model.{k}": v for k, v in vae.items()},
            **{f"cond_stage_model.transformer.{k}": v
               for k, v in convert.convert_text_enc_state_dict(text).items()}}


def main() -> None:
    from safetensors.torch import save_file

    scratch = Path(tempfile.mkdtemp())
    with tarfile.open(ROOT / "tests" / "fixtures" / "tiny_diffusers.tar.xz") as archive:
        archive.extractall(scratch / "committed", filter="data")
    pipeline = scratch / "sd"
    tiny_pipeline(pipeline, scratch / "committed" / "sd" / "tokenizer")
    state = _original(pipeline, _reverse_script(scratch))
    shutil.rmtree(FIXTURE, ignore_errors=True)
    shutil.copytree(pipeline, FIXTURE / "configs", ignore=shutil.ignore_patterns("*.safetensors"))
    save_file({k: v.contiguous() for k, v in state.items()}, FIXTURE / "sd.safetensors")
    print(FIXTURE, len(state))


if __name__ == "__main__":
    main()
