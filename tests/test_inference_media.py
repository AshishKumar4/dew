"""Raw/prepared image tasks and snapshots through real native model computation."""

import json
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from model_support import attending
from steady_state import guarded

from dew.interop import Pretrained
from dew.nn.inputs import ModelInputs

FIXTURE = Path(__file__).parent / "fixtures/hf/diffusion-gemma-workflow"


@attending("xla")
@pytest.mark.parametrize("family", ["diffusion-gemma-workflow", "gemma3-native-tiny"])
def test_host_and_resident_media_generate_equivalent_public_results(family):
    from dew.training import Layout, MeshSpec

    directory = FIXTURE.parent / family
    loaded = Pretrained.load(directory, dtype="float32", max_seq_len=64)
    if family == "diffusion-gemma-workflow":
        with np.load(directory / "reference.npz") as reference:
            tokens = reference["image_prompt"]
            inputs = ModelInputs(tokens, {"image_indices": np.where(tokens == 60, 0, -1)},
                                 {"pixel_values": reference["pixels"]})
        task = loaded.block_generation()
    else:
        images = np.load(directory / "raw_images.npy")
        prompts = json.loads((directory / "prompts.json").read_text())
        inputs = loaded.processor(prompts, images=[[images[0]], [images[1], images[2]]])
        task = loaded.text_generation()
    host_inputs = jax.tree.map(np.asarray, inputs)
    resident = replace(host_inputs, conditioning=jax.tree.map(jnp.asarray, host_inputs.conditioning))
    mesh = MeshSpec().build()
    variables = jax.device_put(loaded.variables, Layout().shardings(mesh, loaded.variables))
    task = task.bind(variables)
    key = jax.random.key(7)
    expected = task(host_inputs, 4, key=key).host()
    jax.block_until_ready(resident.conditioning)
    with guarded(allow=("host_to_device", "device_to_device")):
        generated = task(resident, 4, key=key)
        jax.block_until_ready(generated.tokens)
    actual = generated.host()
    for left, right in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        np.testing.assert_array_equal(left, right)
