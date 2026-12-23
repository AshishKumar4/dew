"""Native SD3 against the actual Diffusers 0.34.0 objects it reconstructs.

`tools/diffusers_sd3_reference.py` builds tiny `SD3Transformer2DModel`
instances, saves each with its real config and safetensors, and records the
forward, the vector-Jacobian products of the latent, the text tokens and the
pooled vector, and the gradient of every parameter. The same tool records the
actual `FlowMatchEulerDiscreteScheduler` grids, including the mu a source
pipeline computes for a resolution and the sigma seed a Flux pipeline hands
it, with the Euler trajectory and its input gradient.
"""

import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest
from interop_support import extract_fixture
from model_support import attending
from reference_error import as_given, assert_as_exact

from dew.nn.inputs import DenoisingCondition
from dew.nn.kernels import generation

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    return extract_fixture(ROOT / "tests/fixtures/sd3_source.tar.xz", tmp_path_factory.mktemp("sd3-source"))


@attending("xla")
def test_a_trained_step_keeps_the_frozen_buffer_and_exports_for_the_source(source, tmp_path):
    """A coupled-loss step over the published source, both CLIP towers and the T5 tower encoding the prompt
    (`assert_trained_exports`). The optimizer sees only `params`: the stored position buffer is state, which
    the step, the resume and the export's reload leave as it was."""
    from diffusion_support import assert_trained_exports, image_batch, source_objective

    loaded, objective = source_objective(source)
    batch = image_batch(loaded, [{"text": "a red cat", "second": "a blue dog", "third": "a green bird"}])
    shape = np.load(source / "sd3_pipeline.npz")["pipeline.x_T"][:1].shape
    condition = DenoisingCondition(jnp.ones((1, 4, 32), jnp.float32), jnp.ones((1, 10), jnp.float32))

    def forward(variables, drawn):
        return loaded.model.apply({name: variables[name] for name in ("params", "buffers")}, drawn,
                                  jnp.asarray([0.5]), condition)

    def draw(seed):
        """A latent of the pipeline's shape, its values drawn."""
        return (np.random.default_rng([4441, seed]).standard_normal(shape).astype(np.float32),)

    def call(model, tensor, drawn):
        output = model(hidden_states=tensor(drawn).permute(0, 3, 1, 2),
                       encoder_hidden_states=tensor(condition.context),
                       pooled_projections=tensor(condition.pooled), timestep=tensor([0.5])).sample
        return output.permute(0, 2, 3, 1).numpy()

    initial, state = assert_trained_exports(loaded, objective, batch, tmp_path, forward=forward, call=call,
                                            draw=draw, label="trained SD3")
    for held in (initial, state):
        np.testing.assert_array_equal(held.variables["buffers"]["pos_embed"],
                                      loaded.variables["buffers"]["pos_embed"])


@pytest.mark.parametrize("kernel", ["reference", None], ids=["reference", "auto"])
def test_the_published_t5_tower_over_its_whole_window_is_on_par_with_the_reference(source, kernel):
    """The pipeline's T5 tower in float32 over its prompts' whole 256-token window, every key attended as
    the pipeline's encode attends them (no mask): its last hidden state on par with transformers' float32
    encoder from its float64 one over drawn token ids (check 1), on the reference route and on the one its
    selector takes (`auto`). One fp32 dot over the 256 keys of its attention's probability-value product
    rounded 2.2 times as far from float64 as torch's CPU attention, which sums keys in blocks
    (`attention.weighted_values`, row 13655); tests/test_users_process.py runs both cells in a user's
    arithmetic, where jax.nn's xla attention, which takes that product in one dot, hands the call to the
    reference route's blocked sum (`attention_kernels.XLA_SUPPORTS`' 'cpu_long_sums'; 1.56 to 1.60 times
    with the one dot there: train 1373's F5, the 0.12.1 pin)."""
    import torch
    from transformers import T5EncoderModel

    from _dew_torch.precision import float64, float64_twin
    from dew.inputs import T5Text

    directory = source / "pipeline" / "text_encoder_3"
    encoder = T5Text.from_pretrained(str(directory), dtype=jnp.float32)
    vocabulary = json.loads((directory / "config.json").read_text())["vocab_size"]
    narrow = T5EncoderModel.from_pretrained(directory, dtype=torch.float32).eval()
    wide = float64_twin(narrow)

    def draw(seed):
        return (np.random.default_rng([0x13655, seed]).integers(2, vocabulary, (2, 256)).astype(np.int32),)

    def transformers(model):
        def run(ids):
            with torch.no_grad():
                states = model(input_ids=torch.from_numpy(np.asarray(ids, np.int64))).last_hidden_state
            return {"last_hidden_state": states.numpy()}
        return run

    @as_given
    def truth(ids):
        with float64():
            return transformers(wide)(ids)

    @as_given
    def ours(ids):
        tokens = {"input_ids": np.asarray(ids), "attention_mask": np.ones(np.shape(ids), np.int32)}
        return {"last_hidden_state": np.asarray(encoder.encode(encoder.params, tokens).hidden, np.float32)}

    with generation.chosen(**({} if kernel is None else {"attention": kernel})):
        assert_as_exact(ours, as_given(transformers(narrow)), draw, "SD3's T5 tower over its window", seeds=8,
                        truth_fn=truth)
