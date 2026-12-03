"""`param_dtype='auto'` keeps every tensor in the dtype its checkpoint stores it
in: a bf16 checkpoint's fp32 state stays fp32, a pipeline's components keep
their own dtypes, and only a quantized source's packed weights take a dtype,
the one the checkpoint declares."""

import json
import shutil
from pathlib import Path

import ml_dtypes
import numpy as np
from interop_support import extract_fixture

from dew.interop import Pretrained
from dew.interop.safetensors_io import read_weights, write_file

FIXTURES = Path(__file__).parent / "fixtures"


def bf16_except(source: Path, directory: Path, kept: tuple[str, ...]) -> dict[str, np.ndarray]:
    """`source`'s checkpoint stored as bf16 but for the tensors `kept` names,
    which stay fp32, its config declaring bfloat16: the tensors written."""
    shutil.copytree(source, directory)
    tensors = {name: value if any(part in name for part in kept) else value.astype(ml_dtypes.bfloat16)
               for name, value in read_weights(source).items()}
    for stale in directory.glob("*.safetensors"):
        stale.unlink()
    write_file(tensors, directory / "model.safetensors", {"format": "pt"})
    config = json.loads((directory / "config.json").read_text())
    (directory / "config.json").write_text(json.dumps({**config, "dtype": "bfloat16"}))
    return tensors


def test_auto_keeps_each_pipeline_component_in_its_own_dtype(tmp_path):
    """A pipeline whose denoiser is stored in bf16 beside fp32 text encoders
    and VAE loads each component as stored, where the old rule stored all of
    them at the denoiser's dtype."""
    extract_fixture(FIXTURES / "flux_source.tar.xz", tmp_path)
    pipeline = tmp_path / "pipeline"
    transformer = read_weights(pipeline / "transformer")
    for stale in (pipeline / "transformer").glob("*.safetensors"):
        stale.unlink()
    write_file({name: value.astype(ml_dtypes.bfloat16) for name, value in transformer.items()},
               pipeline / "transformer" / "diffusion_pytorch_model.safetensors", {"format": "pt"})
    loaded = Pretrained.load(pipeline, dtype="float32", param_dtype="auto")
    seen = set()
    for layout in loaded.weight_layouts:
        component, _, name = layout.name.partition("/")
        stored = read_weights(pipeline / component)
        if name in stored:
            seen.add(component)
            assert np.asarray(layout.export(loaded.variables)).dtype == stored[name].dtype, layout.name
    assert {"transformer", "vae", "text_encoder"} <= seen
