"""Gemma audio against the Transformers 5.16.1 fixtures built by tools/audio_reference.py."""

import contextlib
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from arm_arithmetic import drawn_on_the_host
from reference_error import ahead_arm, as_given, assert_as_exact
from safetensors.numpy import load_file

from dew.interop.towers import tower_layout
from dew.interop.towers.audio import audio_config
from dew.nn.audio import Gemma3nAudio

FIXTURES = Path(__file__).parent / "fixtures" / "audio"


def _audio(kind):
    path = FIXTURES / kind
    record = json.loads((path / "config.json").read_text())
    config = audio_config(record)
    variables, _ = tower_layout(f"{kind}_audio").variables(load_file(str(path / "encoder.safetensors")),
                                                           "float32")
    model = config.build().clone(precision=jax.lax.Precision.HIGHEST)
    return path, config, variables, model


def audio_on_host(kind):
    """`_audio(kind)` built on the host's CPU (`drawn_on_the_host`): a GPU tier part's prepare computes
    nothing on its GPU, where loading the weights there went unprepared (row 8074)."""
    return drawn_on_the_host(_audio, kind)


@pytest.mark.parametrize("kind", ["gemma3n", "gemma4"])
def test_an_audio_towers_tensors_write_back_under_the_names_they_were_read_from(kind):
    """An audio tower's leaves, its clip bounds among them, are written under the names its release stores
    and to the bit, so a load and an export read one table of names; a name of no tower tensor is refused."""
    from dew.interop.decoder_parts import layout_tensors

    path, config, variables, _ = _audio(kind)
    stored, layout = load_file(str(path / "encoder.safetensors")), tower_layout(f"{kind}_audio")
    written = layout_tensors({each.name: each for each in layout.tensors(config, variables)}, variables)
    assert set(written) == set(stored)
    for name, tensor in stored.items():
        np.testing.assert_array_equal(written[name], tensor)
    with pytest.raises(ValueError):
        layout.variables({**stored, "output_norm.weight": np.zeros(4, np.float32)}, "float32")


AUDIO_JIT_SEEDS = 8
"""Check 1's declared seeds for the in-jit length-derived audio mask encoder on CPU and GPU."""


def encoder_compiles_on_gpu_with_the_mask_built_in_the_same_jit(audio):
    """Frame subsampling must leave no strided slice on a dot's operand chain, and its computed features
    hold check 1 against Transformers' float32 audio encoder from its float64 twin over drawn features."""
    import torch
    from safetensors.torch import load_file as load_torch
    from transformers.models.gemma3n.modeling_gemma3n import Gemma3nAudioEncoder
    from transformers.models.gemma4.modeling_gemma4 import Gemma4AudioModel

    from _dew_torch.precision import float64_twin, widened
    from tools.audio_reference import audio_config as reference_config

    path, config, variables, model = audio
    data = np.load(path / "reference.npz")
    is_3n = isinstance(config, Gemma3nAudio)
    kind = "gemma3n" if is_3n else "gemma4"

    @jax.jit
    def encode(variables, features, lengths):
        return model.apply(variables, features,
                           jnp.arange(features.shape[1])[None, :] < lengths[:, None])

    lengths = data["input_features_mask"].sum(1, dtype=np.int32)
    # A program with no check-1 site, prepared as an arm is in a GPU tier part (`ahead_arm`), its mask judged
    # after the site below: a prepare's arm gives zeros.
    mask = ahead_arm(jax.jit(lambda variables, features, lengths: encode(variables, features, lengths).mask),
                     f"the {kind} encoder's mask")(variables, np.asarray(data["input_features"]), lengths)

    ref_cfg = reference_config(kind)
    if not is_3n:
        ref_cfg._attn_implementation = "sdpa"
    cls = Gemma3nAudioEncoder if is_3n else Gemma4AudioModel
    narrow = cls(ref_cfg).eval()
    narrow.load_state_dict(load_torch(str(path / "encoder.safetensors")))
    wide = float64_twin(narrow, lambda: cls(ref_cfg).eval())
    raw_mask = torch.from_numpy(np.asarray(data["input_features_mask"]))
    torch_mask = ~raw_mask if is_3n else raw_mask
    fixture_features = np.asarray(data["input_features"], np.float32)
    shape = fixture_features.shape

    # Each arm reads a draw and the fixture's own features, the fixture's output a leaf judged beside the
    # draw's by the same check.
    @jax.jit
    def ours(drawn):
        return (encode(variables, drawn, jnp.asarray(lengths)).features,
                encode(variables, jnp.asarray(fixture_features), jnp.asarray(lengths)).features)

    def ref_arm(tower, dtype, ctx):
        def one(features):
            with ctx(), torch.no_grad():
                out = tower(torch.from_numpy(np.asarray(features)).to(dtype), torch_mask).last_hidden_state
            return out.double().numpy() if dtype == torch.float64 else out.float().numpy()

        @as_given
        def run(drawn):
            return one(drawn), one(fixture_features)

        return run

    def draw(seed: int):
        return (np.random.default_rng([0xA11, seed]).standard_normal(shape).astype(np.float32),)

    narrow_fn = ref_arm(narrow, torch.float32, contextlib.nullcontext)
    wide_fn = ref_arm(wide, torch.float64, widened)
    assert_as_exact(ours, narrow_fn, draw, f"{kind} in-jit audio mask encoder", seeds=AUDIO_JIT_SEEDS,
                    truth_fn=wide_fn)
    np.testing.assert_array_equal(mask, data["valid"])
