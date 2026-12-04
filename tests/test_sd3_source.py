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

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import tool_support
from flax import linen as nn
from interop_support import extract_fixture
from model_support import attending
from reference_error import as_given, assert_as_exact

from dew.interop.diffusion import component_tensors, sd3_fields, translate_sd3_weights
from dew.nn.backbones.sd3 import SD3Transformer
from dew.nn.inputs import DenoisingCondition
from dew.nn.kernels import generation
from dew.sampling import sample

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    return extract_fixture(ROOT / "tests/fixtures/sd3_source.tar.xz", tmp_path_factory.mktemp("sd3-source"))


def transformer_case(directory: Path, arrays, name: str):
    """The native model, its loaded variables and the case's inputs."""
    config = json.loads(str(arrays[f"{name}.config"]))
    model = SD3Transformer(**sd3_fields(config))
    params, buffers, layouts = translate_sd3_weights(
        component_tensors(directory / name, "transformer"))
    latent = jnp.asarray(arrays[f"{name}.latent"]).transpose(0, 2, 3, 1)
    condition = DenoisingCondition(jnp.asarray(arrays[f"{name}.context"]),
                                   jnp.asarray(arrays[f"{name}.pooled"]))
    times = jnp.asarray(arrays[f"{name}.times"])

    def forward(params, latent, context, pooled):
        return model.apply({"params": params, "buffers": buffers}, latent, times,
                           DenoisingCondition(context, pooled))

    return forward, params, buffers, layouts, latent, condition


CASES = ("plain", "qknorm", "dual", "rect_cropped", "deep")

CASE_SEEDS = {"plain": 64, "qknorm": 128, "dual": 128, "rect_cropped": 64, "deep": 256}
"""Each transformer's declared check-1 seeds, sized paired by `seeds_for` on armada (11-14)."""


class Velocity(nn.Module):
    """The closed-form velocity of the optimal transport path for Gaussian
    data, which is the model both sides of the flow comparison run."""

    std: float

    @nn.compact
    def __call__(self, x, temb):
        sigma = temb.reshape((-1,) + (1,) * (x.ndim - 1)) / 1000.0
        variance = (1 - sigma) ** 2 * self.std ** 2 + sigma ** 2
        return x * sigma / variance - x * (1 - sigma) * self.std ** 2 / variance


def flow_reference(source):
    with np.load(source / "sd3_flow.npz") as arrays:
        return {key: arrays[key] for key in arrays.files}


FLOW_CASES = ("flow.plain", "flow.shift3", "flow.dynamic", "flow.linear_dynamic",
              "flow.terminal", "flow.karras", "flow.exponential")


FLOW_SEEDS = 32
"""Each flow schedule site's declared check-1 seeds."""
FLOW_SHAPE = (4, 3, 8)
FLOW_TOKENS = (256, 4096)
"""The latent token counts a flow seed draws between: SD3's 256 patches at 512 pixels to Flux's 4096 packed
positions at 1024."""


def flow_draw(seed: int) -> tuple[np.ndarray, ...]:
    """A flow seed's inputs: x_T, the cotangent its last latent is pulled back by, the latent token count
    a resolution's shift reads (`FLOW_TOKENS`) and the sigmas' origin, 0 the scheduler's own and 1 the
    `linspace(1, 1/N, N)` a Flux pipeline hands it."""
    generator = np.random.default_rng([0xF10, seed])
    return (generator.standard_normal(FLOW_SHAPE).astype(np.float32),
            generator.standard_normal(FLOW_SHAPE).astype(np.float32),
            np.int32(generator.integers(FLOW_TOKENS[0], FLOW_TOKENS[1] + 1)), np.int32(generator.integers(2)))


def source_flow(config: dict, steps: int, std: float, dtype, x_T, cotangent, tokens, origin):
    """`FlowMatchEulerDiscreteScheduler` under `config` at `steps` (the unmodified library's at float32, its
    independent oracle's at float64, tools/float64_schedulers.py), its sigmas set as SD3's pipeline (`mu`
    alone, from `calculate_shift` at `tokens`, where the file shifts dynamically) or a Flux pipeline
    (`origin` 1: its linspace beside that mu) sets them, and the recording's Euler walk over the closed-form
    velocity at `dtype` (tools/scheduler_cases.py's `flow_arguments`, `flow_walk`): the sigmas, the
    model times, every latent and the last one's VJP. The velocity reads the timestep the scheduler hands
    its model, as a transformer reads it and as Dew's model reads the model time it is handed."""
    import torch
    from diffusers.schedulers.scheduling_flow_match_euler_discrete import FlowMatchEulerDiscreteScheduler

    cases = tool_support.load("scheduler_cases")
    library = FlowMatchEulerDiscreteScheduler.from_config(config)
    assert isinstance(library, FlowMatchEulerDiscreteScheduler)  # `from_config`'s stub widens it.
    scheduler = (tool_support.scheduler_oracles().oracle_of(library) if dtype == torch.float64
                 else library)
    arguments = cases.flow_arguments(config, steps, int(tokens), bool(int(origin)))
    scheduler.set_timesteps(steps, **arguments)
    with torch.enable_grad():
        latent = torch.from_numpy(np.asarray(x_T)).to(dtype).requires_grad_()
        def level(index, time):
            return torch.as_tensor(time).to(dtype) / 1000.0

        latents = cases.flow_walk(scheduler, latent, level, std=std)
        pulled = torch.from_numpy(np.asarray(cotangent)).to(dtype)
        (gradient,) = torch.autograd.grad((latents[-1] * pulled).sum(), latent)
    return {"sigmas": scheduler.sigmas, "times": scheduler.timesteps,
            **{f"after {index}": latent.detach() for index, latent in enumerate(latents)}, "grad": gradient}


def walk_latents(denoise, solver, x_T, times):
    """Each interval's latent of `sample`'s walk over `times` from `x_T`, without the closing denoise."""
    _, latents = sample(denoise, x_T, solver=solver, key=jax.random.PRNGKey(0), times=times,
                        final_denoise=False, record=lambda x, state, denoised: x)
    return latents


# The tiny pipeline the reference tool saves and walks: two CLIP towers, a T5
# tower and the transformer, in a real published directory layout.
PIPELINE_CASES = ("pipeline", "pipeline_no_t5")


@pytest.fixture(scope="module")
def pipeline_record(source):
    return json.loads((source / "sd3_transformer.json").read_text())["pipeline"]


@attending("xla")
def test_a_trained_step_keeps_the_frozen_buffer_and_exports_for_the_source(source, tmp_path):
    """A real coupled-loss step over the published source, then a resume and
    an export.

    The objective's own loss runs the whole source: the VAE encodes the
    pixels, both CLIP towers and the T5 tower encode the prompt, and the
    transformer takes the step. The optimizer sees only `params`, so the
    stored position buffer is state rather than a weight: it survives the
    step and the resume unchanged, and the export writes it back where the
    source keeps it, so a reload recomputes the trained model exactly.
    """
    from diffusion_support import image_batch, source_objective, trained_step

    from dew.checkpoints import Checkpoints
    from dew.interop.pretrained import Pretrained

    loaded, objective = source_objective(source)
    batch = image_batch(loaded, [{"text": "a red cat", "second": "a blue dog", "third": "a green bird"}])
    initial, state = trained_step(objective, batch, Checkpoints(str(tmp_path / "run")))
    # The step moved weights and left the buffer alone.
    buffer = initial.variables["buffers"]["pos_embed"]
    np.testing.assert_array_equal(buffer, loaded.variables["buffers"]["pos_embed"])
    np.testing.assert_array_equal(state.variables["buffers"]["pos_embed"], buffer)

    export = tmp_path / "export"
    loaded.save(export, variables=state.variables)
    again = Pretrained.load(str(export), dtype="float32")
    np.testing.assert_array_equal(again.variables["buffers"]["pos_embed"], buffer)
    latent = jnp.asarray(np.load(source / "sd3_pipeline.npz")["pipeline.x_T"][:1])
    condition = DenoisingCondition(jnp.ones((1, 4, 32), jnp.float32),
                                   jnp.ones((1, 10), jnp.float32))
    # The reload builds the trained model, so one compiled forward reads both trees.
    assert again.model == loaded.model
    forward = jax.jit(lambda tree, drawn: loaded.model.apply(tree, drawn, jnp.asarray([0.5]), condition))
    trained_tree = {"params": state.variables["params"], "buffers": state.variables["buffers"]}
    trained = forward(trained_tree, latent)
    reloaded = forward({"params": again.variables["params"], "buffers": again.variables["buffers"]}, latent)
    np.testing.assert_array_equal(reloaded, trained)

    # Diffusers' own classes read the export: every component cleanly, the
    # pipeline whole, and its transformer recomputes the trained forward.
    from diffusion_support import assert_export_recomputes

    from tools import diffusers_consumer as consumer

    consumer.assert_components_load(export)

    def draw(seed):
        """A latent of the pipeline's shape, its values drawn."""
        return (np.random.default_rng([4441, seed]).standard_normal(latent.shape).astype(np.float32),)

    def call(model, tensor, drawn):
        output = model(hidden_states=tensor(drawn).permute(0, 3, 1, 2),
                       encoder_hidden_states=tensor(condition.context),
                       pooled_projections=tensor(condition.pooled), timestep=tensor([0.5])).sample
        return output.permute(0, 2, 3, 1).numpy()

    assert_export_recomputes(lambda drawn: forward(trained_tree, drawn),
                             lambda wide: consumer.denoiser(export, call, wide=wide), draw,
                             "trained SD3")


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
