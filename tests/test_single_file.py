"""An original-format single-file checkpoint converts to the tensors diffusers' own `from_single_file` does.

The SD 1.x and SDXL fixtures (tools/single_file_reference.py) are tiny random pipelines, each written as one
original-format file by diffusers' own reverse script, next to the pipeline's configs and a SHA-256 of every
tensor `from_single_file(file, config=...)` converted it back to. diffusers has no reverse script for Flux,
and its Flux key map hard-codes FLUX.1's 3072-wide blocks, so the Flux file is built here at that width with
one block of each kind under BFL's tensor names, and held to `from_single_file` in the same process: diffusers
is a required reference there, so its absence fails the test rather than skipping it (ledger 700). The
network case holds the released SD 1.5 file to its recorded digests.
"""

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from interop_support import extract_fixture

from dew.interop import Pretrained
from dew.interop.safetensors_io import read_file

FIXTURE = Path(__file__).parent / "fixtures" / "single_file"
WEIGHTS = {"unet": "diffusion_pytorch_model.safetensors", "vae": "diffusion_pytorch_model.safetensors",
           "transformer": "diffusion_pytorch_model.safetensors", "text_encoder": "model.safetensors",
           "text_encoder_2": "model.safetensors"}
FLUX = {"attention_head_dim": 128, "num_attention_heads": 24, "axes_dims_rope": [16, 56, 56],
        "num_layers": 1, "num_single_layers": 1}
"""FLUX.1's width and head size, which diffusers' key map hard-codes; one block of each kind."""


def _assert_converted(converted: Path, expected: dict[str, dict[str, str]]) -> None:
    for component, digests in expected.items():
        tensors, _ = read_file(converted / component / WEIGHTS[component])
        # transformers 5.6 dropped CLIPTextModel's `text_model.` level, so a name compares without it. CLIP's
        # position_ids is a buffer rebuilt from the config, not a weight: a released file may store it and
        # diffusers' state dict lists it whether or not it does.
        ours = {name.removeprefix("text_model."): _digest(value)
                for name, value in tensors.items() if not name.endswith("position_ids")}
        theirs = {name.removeprefix("text_model."): digest for name, digest in digests.items()
                  if not name.endswith("position_ids")}
        assert ours == theirs, component


def _digest(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest() + f":torch.{value.dtype.name}"


def _bfl_names(width: int, config: dict[str, object]) -> dict[str, tuple[int, ...]]:
    """BFL's Flux tensor names and shapes (black-forest-labs/flux, model.py)."""
    mlp, head = 4 * width, int(config["attention_head_dim"])
    linear = {
        "time_in.in_layer": (width, 256), "time_in.out_layer": (width, width),
        "vector_in.in_layer": (width, int(config["pooled_projection_dim"])),
        "vector_in.out_layer": (width, width),
        "guidance_in.in_layer": (width, 256), "guidance_in.out_layer": (width, width),
        "txt_in": (width, int(config["joint_attention_dim"])), "img_in": (width, int(config["in_channels"])),
        "single_blocks.0.modulation.lin": (3 * width, width),
        "single_blocks.0.linear1": (3 * width + mlp, width),
        "single_blocks.0.linear2": (width, width + mlp),
        "final_layer.linear": (int(config["in_channels"]), width),
        "final_layer.adaLN_modulation.1": (2 * width, width),
    }
    norms = ["single_blocks.0.norm.query_norm.scale", "single_blocks.0.norm.key_norm.scale"]
    for stream in ("img", "txt"):
        block = f"double_blocks.0.{stream}"
        linear |= {f"{block}_mod.lin": (6 * width, width), f"{block}_attn.qkv": (3 * width, width),
                   f"{block}_attn.proj": (width, width), f"{block}_mlp.0": (mlp, width),
                   f"{block}_mlp.2": (width, mlp)}
        norms += [f"{block}_attn.norm.query_norm.scale", f"{block}_attn.norm.key_norm.scale"]
    shapes = {f"{name}.weight": shape for name, shape in linear.items()}
    shapes |= {f"{name}.bias": shape[:1] for name, shape in linear.items()}
    return shapes | dict.fromkeys(norms, (head,))


def _flux(tmp_path: Path) -> tuple[Path, dict[str, dict[str, str]]]:
    """A transformer-only Flux file beside the committed tiny Flux pipeline's configs and other weights, and
    what diffusers' `from_single_file` converts its transformer to."""
    import torch
    from diffusers import FluxTransformer2DModel
    from safetensors.torch import save_file

    repo = tmp_path / "flux"
    extract_fixture(Path(__file__).parent / "fixtures" / "flux_source.tar.xz", tmp_path / "source")
    shutil.copytree(tmp_path / "source" / "pipeline", repo)
    (repo / "transformer" / WEIGHTS["transformer"]).unlink()
    config = json.loads((repo / "transformer" / "config.json").read_text()) | FLUX
    (repo / "transformer" / "config.json").write_text(json.dumps(config))
    generator = torch.Generator().manual_seed(0)
    save_file({name: (0.02 * torch.randn(shape, generator=generator)).to(torch.bfloat16)
               for name, shape in _bfl_names(FLUX["attention_head_dim"] * FLUX["num_attention_heads"],
                                             config).items()}, repo / "flux1.safetensors")
    expected = FluxTransformer2DModel.from_single_file(
        repo / "flux1.safetensors", config=str(repo), subfolder="transformer", torch_dtype=torch.bfloat16)
    return repo, {"transformer": {
        name: hashlib.sha256(value.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()
        + f":{value.dtype}" for name, value in expected.state_dict().items()}}


@pytest.mark.parametrize("kind", ["sd", "sdxl", "flux", pytest.param("released", marks=pytest.mark.network)])
def test_a_single_file_converts_to_the_tensors_diffusers_from_single_file_does(
        kind: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    if kind == "released":
        loaded = Pretrained.load("Comfy-Org/stable-diffusion-v1-5-archive",
                                 single_file="v1-5-pruned-emaonly-fp16.safetensors",
                                 revision="9cfd069101959ca3828bf9c04a4419870832b74f", param_dtype="auto")
        _assert_converted(loaded.source, json.loads((FIXTURE / "sd15_from_single_file.json").read_text()))
        return
    if kind == "flux":
        repo, expected = _flux(tmp_path)
        name = "flux1.safetensors"
    else:
        repo, name = tmp_path / kind, f"{kind}.safetensors"
        shutil.copytree(FIXTURE / kind / "configs", repo)
        shutil.copy(FIXTURE / kind / name, repo / name)
        expected = json.loads((FIXTURE / kind / "from_single_file.json").read_text())
    loaded = Pretrained.load(repo, single_file=name, dtype="float32", param_dtype="auto")
    _assert_converted(loaded.source, expected)
    if kind == "flux":
        # The components the file lacks come from the configs' own weights.
        for component in ("vae", "text_encoder", "text_encoder_2"):
            assert (loaded.source / component / WEIGHTS[component]).read_bytes() == (
                repo / component / WEIGHTS[component]).read_bytes()
