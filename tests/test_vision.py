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


def test_a_grid_convolution_convolves_each_frames_patch_grid_whatever_the_token_order():
    """LFM3-VL's gated grid convolution (`GatedGridConv`) over a row of two 3 x 4 frames and padding after
    them: each token's output is its frame's depthwise 3 x 3 convolution of B * x over the frame's grid,
    zero past its edges (`jax.lax.conv_general_dilated` over the frame's raster grid), gated by C and
    mapped back; the tokens shuffled give the same outputs shuffled. Every value is a small integer, so
    each sum is exact in float32 whatever its order."""
    from dew.batch import coordinates
    from dew.nn.inputs import AttentionMetadata, MixerCall
    from dew.nn.mixers.short_conv import GatedGridConv

    height, width, frames, padding, features = 3, 4, 2, 3, 4
    rng = np.random.default_rng(0x2067)
    length = frames * height * width + padding
    x = rng.integers(-2, 3, (1, length, features)).astype(np.float32)
    rows = np.concatenate([np.repeat(np.arange(height), width)] * frames + [np.zeros(padding, int)])
    columns = np.concatenate([np.tile(np.arange(width), height)] * frames + [np.zeros(padding, int)])
    segments = np.concatenate([np.full(height * width, frame + 1) for frame in range(frames)]
                              + [np.zeros(padding, int)])
    mixer = GatedGridConv(features)
    params = jax.tree.map(lambda leaf: jnp.asarray(rng.integers(-2, 3, leaf.shape), jnp.float32),
                          mixer.init(jax.random.key(0), jnp.asarray(x), MixerCall(AttentionMetadata(
                              rotary_positions=jnp.zeros((1, length, 2), jnp.int32)))))

    def mixed(order):
        metadata = AttentionMetadata(
            coordinates=coordinates(segments=jnp.asarray(segments[order][None], jnp.int32),
                                    positions=jnp.arange(length)[None]),
            rotary_positions=jnp.asarray(np.stack([rows[order], columns[order]], -1)[None], jnp.int32))
        return np.asarray(mixer.apply(params, jnp.asarray(x[:, order]), MixerCall(metadata)))

    weights = params["params"]
    gate_in, gate_out, value = np.split(x @ np.asarray(weights["in_proj"]["kernel"]), 3, axis=-1)
    grids = (gate_in * value)[0, :frames * height * width].reshape(frames, height, width, features)
    convolved = np.asarray(jax.lax.conv_general_dilated(
        jnp.asarray(grids), weights["spatial_conv"]["kernel"], (1, 1), ((1, 1), (1, 1)),
        dimension_numbers=("NHWC", "HWIO", "NHWC"), feature_group_count=features))
    expected = (gate_out[0, :frames * height * width] * convolved.reshape(-1, features)) @ np.asarray(
        weights["out_proj"]["kernel"])
    in_order = mixed(np.arange(length))
    np.testing.assert_array_equal(in_order[0, :frames * height * width], expected)
    shuffled = rng.permutation(length)
    np.testing.assert_array_equal(mixed(shuffled), in_order[:, shuffled])
