"""The Qwen 3.5 vision trunk against transformers' (tools/hf_reference.py writes its tiny fixture: two
full-attention blocks of width 32 over a 4x4 patch grid on an 8x8 position table, its frame repeated along
time as the still-image processor fills it)."""

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from interop_support import torch_arms
from reference_error import assert_as_exact, assert_moves
from safetensors.numpy import load_file

from dew.interop.towers import qwen35, tower_layout
from dew.registry import towers

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "hf" / "qwen35-vision-tiny"

QWEN35_SEEDS = 8
"""The trunk sites' declared seeds, sized by `seeds_for` paired."""


def reference_trunk(config: dict, tensors: dict):
    """Transformers' trunk over the fixture's `config` and `tensors`, in float32 and in float64, as check 1's
    reference and truth over a batch of still images (`torch_arms`): each image patchified as the Qwen
    processor lays it (`Qwen2VLImageProcessor.patchify`), its trunk's states before the merger."""
    import torch
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5VisionConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel

    from _dew_torch.precision import float64_twin

    stated = Qwen3_5VisionConfig.from_dict(config)
    narrow = Qwen3_5VisionModel(stated).float().eval()
    narrow.load_state_dict({name: torch.from_numpy(tensor) for name, tensor in tensors.items()})
    wide = float64_twin(narrow)

    def forward(model, pixels):
        images = torch.from_numpy(np.asarray(pixels))
        patches, _, _ = Qwen2VLImageProcessor().patchify(images, stated.patch_size, stated.spatial_merge_size,
                                                         stated.temporal_patch_size)
        side = images.shape[-1] // stated.patch_size
        states = model(hidden_states=patches.reshape(-1, patches.shape[-1]).to(images.dtype),
                       grid_thw=torch.tensor([[1, side, side]] * images.shape[0]), return_dict=True)
        return states.last_hidden_state.reshape(images.shape[0], -1, stated.hidden_size)

    return torch_arms(lambda pixels: forward(narrow, pixels), lambda pixels: forward(wide, pixels))


def test_qwen35_tower_matches_the_reference_implementation():
    """The trunk on par with transformers' over drawn images (check 1), its float64 run the truth, and its
    resampled positions live: with the table zeroed, the trunk moves beyond rounding (`assert_moves`)."""
    config = json.loads((FIXTURE / "config.json").read_text())
    tensors = load_file(str(FIXTURE / "model.safetensors"))
    tower = towers.from_record(qwen35.translate_qwen35_vision_config(config)).build()
    variables, layouts = tower_layout("qwen3_5").variables(tensors, "float32")
    for layout in layouts:
        np.testing.assert_array_equal(layout.export(variables), tensors[layout.name])
    merger = load_file(str(FIXTURE / "projector.safetensors"))
    reference, truth = reference_trunk(config, {**tensors, **merger})
    shape = np.load(FIXTURE / "pixels.npy").shape

    def draw(seed):
        return (np.random.default_rng([3535, seed]).random(shape).astype(np.float32),)

    def trunk(held):
        return lambda pixels: tower.apply(held, pixels)

    assert_as_exact(trunk(variables), reference, draw, "the Qwen 3.5 trunk", seeds=QWEN35_SEEDS,
                    truth_fn=truth)
    unpositioned = jax.tree_util.tree_map_with_path(
        lambda path, leaf: jnp.zeros_like(leaf) if path[-1].key == "embedding" else leaf, variables)
    assert_moves(trunk(variables), trunk(unpositioned), draw, "the Qwen 3.5 trunk without its position table",
                 seeds=QWEN35_SEEDS, truth_fn=truth)


def test_a_muse_glimmer_tower_of_another_depth_takes_the_releases_cadence_over_it():
    """A Muse Glimmer trunk 24 layers deep naming no layer kinds takes the release's cadence over them, full
    attention every fourth layer and at the last, where it held the 50-layer default and refused; a
    misspelled kind is refused, where it ran as full attention."""
    from dew.nn.vision.muse_glimmer import MuseGlimmerVision, default_layer_types

    tower = MuseGlimmerVision(num_hidden_layers=24)
    assert tower.layer_types == default_layer_types(24)
    assert tower.layout().attention == tuple("full" if (i + 1) % 4 == 0 or i == 23 else "window"
                                             for i in range(24))
    with pytest.raises(ValueError):
        MuseGlimmerVision(num_hidden_layers=2, layer_types=("window_attention", "ful_attention"))
