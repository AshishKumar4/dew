"""`param_dtype='auto'` keeps every tensor in the dtype its checkpoint stores it
in: a bf16 checkpoint's fp32 state stays fp32, a pipeline's components keep
their own dtypes, and only a quantized source's packed weights take a dtype,
the one the checkpoint declares."""

import json
import shutil
from pathlib import Path

import ml_dtypes
import numpy as np

from dew.interop.safetensors_io import read_weights, write_file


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
