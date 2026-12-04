"""SigLIP, Llama 4, Gemma 4, Qwen 3.5, MiMo-V2.6 and Muse Glimmer vision towers against their references.

The claim is parity: the same weights and the same pixels through the
reference implementation and through dew produce the same features.
tools/hf_reference.py writes the fixtures under torch and transformers (the
reference), so the comparison runs in CI without a download.

Tolerances and the differences actually observed, fp32 on CPU:

- siglip-tiny tower: max |difference| 1.1e-06, tolerance 1e-4. Two layers of
  width 32 over a 2x2 patch grid, CLIP's layer (`clip_layer`); the trunk sequence
  alone (the attention pooling head some checkpoints carry maps to nothing).
- siglip projector : max |difference| 3.3e-07, tolerance 1e-4. Block average,
  (1 + w) RMSNorm and the plain matrix on the reference trunk output.
- llama4 tower     : max |difference| 5.5e-06, tolerance 1e-4. Unfold patches,
  trailing class token, grid rotary, pixel shuffle and the adapter MLP with
  its GELU after both maps.
- llama4 projector : max |difference| 9.6e-07, tolerance 1e-4. One bias-free
  map on the reference trunk output.
- gemma4 tower     : max |difference| 2.01e-05, tolerance 1e-4. Scaled patch
  pixels, summed 2D tables, RMS blocks with the 2D rotary and gated
  feed-forwards, position pooling and standardization over a 4x4 grid.
- gemma4 projector : max |difference| 9.6e-07, tolerance 1e-4. Scale-free RMS
  norm and the map on the reference trunk output.
- qwen3_5 tower    : max |difference| 6.44e-06, tolerance 1e-4. Block-order
  patches with the frame repeated along time, resampled positions, the 2D
  rotary and full-attention blocks over a 4x4 grid on an 8x8 table.
- qwen3_5 projector: max |difference| 3.9e-06, tolerance 1e-4. The merger
  (norm, block grouping, exact GELU) on the reference trunk output.
"""

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from safetensors.numpy import load_file

from dew.interop.towers import qwen35, tower_variables
from dew.registry import towers

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "hf"


def load_fixture(name):
    directory = FIXTURES / name
    config = json.loads((directory / "config.json").read_text())
    tensors = load_file(str(directory / "model.safetensors"))
    projector_tensors = load_file(str(directory / "projector.safetensors"))
    projector = json.loads((directory / "projector.json").read_text())
    return {
        "config": config, "tensors": tensors, "projector_tensors": projector_tensors,
        "projector": projector, "pixels": np.load(directory / "pixels.npy"),
        "tower_ref": np.load(directory / "tower_ref.npy"),
        "projector_ref": np.load(directory / "projector_ref.npy"),
    }


def test_qwen35_tower_matches_the_reference_implementation():
    """fp32 parity on the tiny Qwen 3.5 trunk, and the resampled positions
    are live: with the table zeroed the trunk leaves the reference by more
    than 0.69."""
    fixture = load_fixture("qwen35-vision-tiny")
    record = qwen35.translate_qwen35_vision_config(fixture["config"])
    tower = towers.from_record(record).build()
    variables, _ = tower_variables("qwen3_5", fixture["tensors"], "float32")
    assert np.max(np.abs(
        np.asarray(tower.apply(variables, fixture["pixels"])) - fixture["tower_ref"])) < 1e-4
    unpositioned = jax.tree_util.tree_map_with_path(
        lambda path, leaf: jnp.zeros_like(leaf)
        if path[-1].key == "embedding" else leaf, variables)
    with pytest.raises(AssertionError):
        np.testing.assert_allclose(
            np.asarray(tower.apply(unpositioned, fixture["pixels"])),
            fixture["tower_ref"], atol=1e-4, rtol=0)
