"""Multimodal wrappers: config translation and weight maps with parity.

translate_wrapper_config turns a gemma3, llama4, gemma4 or qwen3_5 wrapper
into its decoder, tower and projector records; translate_wrapper_weights
routes the released model.* nesting into the three trees, whose prefixes the
translation tests write down per family. Tower and projector parity rides the
tiny wrapper fixtures, whose vision halves come from the shared systems in
tools/hf_reference.py at a fresh seed with these observed differences, fp32
on CPU:

- gemma3-tiny-mm tower: max |difference| 9.6e-07, projector 4.8e-07,
  tolerance 1e-4. Prefixes model.vision_tower.* and
  model.multi_modal_projector.*.
- llama4-tiny-mm tower: max |difference| 7.0e-06, projector 1.5e-06,
  tolerance 1e-4. Bare vision_model.* and multi_modal_projector.* with no
  model. prefix.
- gemma4-tiny-mm tower: max |difference| 2.5e-05, projector 9.6e-07,
  tolerance 1e-4. Prefixes model.vision_tower.* and model.embed_vision.*.
- qwen35-tiny-mm tower: max |difference| 7.4e-06, projector 3.9e-06,
  tolerance 1e-4. Prefixes model.visual.* with the merger under
  model.visual.merger.*.
"""

import json
from pathlib import Path

import jax
import numpy as np
import pytest
from model_support import attending

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "hf"


@pytest.mark.parametrize("depths", [-1, True])
def test_a_prediction_depth_count_below_zero_is_refused(depths):
    from dew.interop import Pretrained

    with pytest.raises(ValueError):
        Pretrained.load(FIXTURES / "glm4-moe-tiny", dtype="float32", prediction_depths=depths)


def quantized_fp8(directory, prefix: str, modules_to_not_convert: list[str]):
    """The checkpoint at `directory` with every 2-D weight under `prefix` whose sides divide 16 stored
    in FP8 blocks of 16 (`quantize_fp8_blocks`, DeepSeek's `weight_scale_inv` partners), its
    quantization_config naming `modules_to_not_convert`."""
    from dew.interop.codecs import SCALE_SUFFIX, quantize_fp8_blocks
    from dew.interop.safetensors_io import read_file, write_file

    tensors, _ = read_file(directory / "model.safetensors")
    stored = dict(tensors)
    for name, tensor in tensors.items():
        if (name.startswith(prefix) and name.endswith(".weight") and np.ndim(tensor) == 2
                and not any(name.startswith(f"{module}.") for module in modules_to_not_convert)
                and tensor.shape[0] % 16 == 0 and tensor.shape[1] % 16 == 0):
            stored[name], stored[name + SCALE_SUFFIX] = quantize_fp8_blocks(np.asarray(tensor, np.float32),
                                                                            (16, 16))
    write_file(stored, directory / "model.safetensors", {"format": "pt"})
    config = json.loads((directory / "config.json").read_text())
    config["quantization_config"] = {"quant_method": "fp8", "fmt": "e4m3", "activation_scheme": "dynamic",
                                     "weight_block_size": [16, 16],
                                     "modules_to_not_convert": modules_to_not_convert}
    (directory / "config.json").write_text(json.dumps(config))
    return directory


@attending("reference")
def test_a_quantized_wrapper_loads_text_only_as_its_quantized_text_checkpoint(tmp_path):
    """A Qwen3.5 wrapper whose language model is stored in FP8 blocks, one projection and the tower left
    unconverted by name, loads `text_only` as the quantized text checkpoint does: its module selection
    renamed with its tensors, the tower's dropped, its variables that checkpoint's leaf for leaf."""
    import shutil

    from dew.interop import Pretrained

    source = FIXTURES / "qwen35-native-tiny"
    kept = "model.language_model.layers.0.mlp.down_proj"
    wrapper = quantized_fp8(Path(shutil.copytree(source, tmp_path / "wrapper")), "model.language_model.",
                            [kept, "model.visual"])
    plain = Pretrained.load(source, dtype="float32", text_only=True)
    plain.save(tmp_path / "text")
    text = quantized_fp8(tmp_path / "text", "model.", ["model.layers.0.mlp.down_proj"])
    taken = Pretrained.load(wrapper, dtype="float32", text_only=True)
    expected = Pretrained.load(text, dtype="float32")
    assert taken.model == expected.model
    jax.tree.map(np.testing.assert_array_equal, taken.variables, expected.variables)
