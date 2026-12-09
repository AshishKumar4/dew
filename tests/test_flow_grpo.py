"""Flow-GRPO against Gaussian algebra and the authors' SDE convention.

Reference: arXiv:2505.05470v5, equations 8-9, and
https://github.com/yifan123/flow_grpo/blob/879042cf5707f8b90daa98d147d7deac2317c5da/flow_grpo/diffusers_patch/sd3_sde_with_logprob.py
The reference averages coordinate log densities for its policy ratio. These checks retain the joint density
until the objective performs that reduction. Each density, loss and gradient is on par with its closed form
from the float64 evaluation over drawn inputs (check 1, tests/reference_error.py), the closed form evaluated
on the walk's own states from the policy's own velocities, a walk's recorded densities and their rescoring
alike; what is one computation, or exact arithmetic, is held exactly. """

import itertools
import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from flax import linen as nn
from recording import RecordingTracker
from reference_error import as_given, assert_as_exact, widened, with_gradients

from dew.diffusion import FlowMatchingScheduler, FlowMatchPredictionTransform, Process
from dew.diffusion.transforms import VPredictionTransform
from dew.inputs import Field, InputSpec
from dew.nn.autoencoders.api import AutoEncoder
from dew.objectives.base import Step
from dew.objectives.rl.flow import FlowGRPOObjective, FlowRollout, transition_rows
from dew.sampling.flow import FlowSDE
from dew.training import Trainer, TrainerAdvanced

SEEDS = {'guided walk': 8, 'converted': 8, 'rescored walk': 16, 'clipping': 32, 'kl': 8, 'rollout': 64,
         'inpainting': 32, 'inpainting update': 512, 'live policy': 64, 'mixed precision': 32,
         'prompt evaluation': 16}
"""Check 1's declared seeds for each site of the file, sized by `seeds_for` (on armada)."""


class AffineVelocity(nn.Module):
    @nn.compact
    def __call__(self, x, temb, offset=0):
        gain = self.param("gain", nn.initializers.constant(0.25), ())
        return gain * x + (temb / 1000)[:, None] * 0.1 + offset


def sde_density(x, action, sigma, following, velocity, noise, dtype, *, xp=np):
    """The authors' SDE log density of a transition from `x` to `action` [rows, ...] between the noise
    rates `sigma` and `following` (one each, or one a row) at the policy's `velocity` there, its noise
    level `noise`, in NumPy at `dtype`, or in `xp` (jnp, which a gradient differentiates): their
    `sde_step_with_logprob`, summed over a state's values."""
    x, action, velocity = (xp.asarray(value, dtype) for value in (x, action, velocity))
    shape = (-1,) + (1,) * (x.ndim - 1)
    sigma, following = (xp.asarray(rate, dtype).reshape(shape) for rate in (sigma, following))
    dt = following - sigma
    g_squared = noise**2 * sigma / (1 - xp.where(sigma == 1, following, sigma))
    mean = x + (velocity + g_squared / (2 * sigma) * (x + (1 - sigma) * velocity)) * dt
    variance = g_squared * -dt
    density = -0.5 * ((action - mean)**2 / variance + xp.log(2 * math.pi * variance))
    return density.sum(tuple(range(1, x.ndim)))


def trajectory_batch(trajectory, advantages, mask=None):
    """`trajectory`'s every transition as the flow objective trains on it (`transition_rows`), `mask` the
    transitions that train where given."""
    return transition_rows(trajectory.states, trajectory.times, trajectory.log_probs, trajectory.stochastic,
                           advantages, trains=mask)


def test_a_walks_rows_cut_to_their_trained_prefix_lay_out_as_the_whole_walks():
    """`transition_rows` over a walk's parts cut to their first two transitions (its states to three, its
    densities and stochastic steps to two, as a rank reads its rows of a long walk, row 10795) is the batch
    the whole walk's parts give at `selected=2`, every field bit for bit, its grid points read from the walk's
    whole times; states cut short of the transitions they step to are refused."""
    rng = np.random.default_rng(10795)
    states = rng.standard_normal((4, 6, 3)).astype(np.float32)
    times = np.linspace(1.0, 0.0, 6, dtype=np.float32)
    densities = rng.standard_normal((4, 5)).astype(np.float32)
    stochastic = rng.random((4, 5)) < 0.5
    advantages = rng.standard_normal(4).astype(np.float32)
    whole = transition_rows(states, times, densities, stochastic, advantages, selected=2)
    cut = transition_rows(states[:, :3], times, densities[:, :2], stochastic[:, :2], advantages, selected=2)
    assert whole.keys() == cut.keys()
    for name in whole:
        np.testing.assert_array_equal(np.asarray(cut[name]), np.asarray(whole[name]), err_msg=name)
    np.testing.assert_array_equal(np.asarray(cut["rollout_steps"]), np.full(4, 6))
    with pytest.raises(ValueError):
        transition_rows(states[:, :2], times, densities[:, :2], stochastic[:, :2], advantages, selected=2)


def clipped_surrogate(ratio, advantages, clip_range: float, most: float):
    """Flow-GRPO's clipped policy term of each transition, PPO's without its dual cap, at the likelihood
    ratio `ratio`, its advantages clipped to `most` first, and the clipped advantages beside it."""
    advantage = jnp.clip(advantages, -most, most)
    clipped = jnp.clip(ratio, 1 - clip_range, 1 + clip_range)
    return jnp.maximum(-advantage * ratio, -advantage * clipped), advantage


def recorded_density(batch, rate, velocity, noise, dtype, *, xp=np):
    """`sde_density` of each transition a rollout's batch records, from its own states and times, at the
    noise rate `rate(t)` of each time and the velocity `velocity(column, x, sigma)` at column `column`'s
    state `x`, `sigma` its rates shaped against it, in NumPy at `dtype`, or in `xp`."""
    columns = []
    for column in range(np.shape(batch["timesteps"])[1]):
        x = xp.asarray(batch["latents"][:, column], dtype)
        shape = (-1,) + (1,) * (x.ndim - 1)
        sigma, following = (rate(xp.asarray(batch[name][:, column], dtype)).reshape(shape)
                            for name in ("timesteps", "next_timesteps"))
        columns.append(sde_density(x, batch["next_latents"][:, column], sigma, following,
                                   velocity(column, x, sigma), noise, dtype, xp=xp))
    return xp.stack(columns, 1)


def assert_rescores_as_walked(objective, variables, rollout_of, density, label: str, seeds: int):
    """Check 1: the densities a rollout recorded (`rollout_of(seed)`, a batch) and the objective's
    rescoring of its transitions, on par with `density(variables, batch, dtype)`, the authors' Gaussian
    at the policy's own velocities on the rollout's own states, from its float64 evaluation over
    rollouts drawn from their keys."""
    rescore = jax.jit(objective.log_probs)

    def closed(variables, dtype):
        @as_given
        def run(batch):
            found = density(variables, batch, dtype)
            return {"recorded": found, "rescored": found}
        return run

    # The recorded log probabilities beside the rescored ones, and the widened weights' truth, on the host.
    assert_as_exact(as_given(lambda batch: {"recorded": batch["old_log_probs"],
                                            "rescored": rescore(variables, batch)}),
                    closed(variables, np.float32), lambda seed: (rollout_of(seed),), label, seeds=seeds,
                    truth_fn=as_given(lambda batch: closed(widened(variables), np.float64)(batch)))


class Inpainting(nn.Module):
    """A velocity of the latents beside an inpainting model's masked-image inputs, refused
    without them as an inpainting UNet's input-channel check refuses."""

    @nn.compact
    def __call__(self, x, temb, mask=None, masked_image=None):
        if mask is None or masked_image is None:
            raise ValueError("an inpainting model reads mask and masked_image")
        gain = self.param("gain", nn.initializers.constant(0.25), ())
        return gain * x + 0.3 * masked_image * (1 - mask) + (temb / 1000)[:, None, None, None] * 0.1


class Pooled(AutoEncoder):
    """Latents of the 2x2 means of the pixels' first channel, decoded by repeating them."""

    def __init__(self):
        self.params = {}

    def encode_batch(self, params, x, key=None, noise=None):
        rows, height, width, _ = x.shape
        return x[..., :1].reshape(rows, height // 2, 2, width // 2, 2, 1).mean(axis=(2, 4))

    def decode_batch(self, params, z):
        return jnp.repeat(jnp.repeat(jnp.repeat(z, 2, axis=1), 2, axis=2), 3, axis=-1)

    @property
    def downscale_factor(self):
        return 2

    @property
    def latent_channels(self):
        return 1


def inpainting_loss(gain, batch, dtype):
    """Flow-GRPO's clipped loss over a rollout's recorded transitions at the `Inpainting` policy of `gain`,
    in closed form, in jnp at `dtype`: each transition's log density the authors' Gaussian at the velocity
    of its masked-image inputs (`sde_density`'s, noise 0.7), its likelihood ratio to the recorded one per
    latent value, PPO's clip at the objective's 1e-4 on advantages clipped to 5, averaged over the
    selected transitions."""
    gain = jnp.asarray(gain, dtype)
    spatial = {name: jnp.asarray(value, dtype) for name, value in batch["spatial"].items()}
    held = 0.3 * spatial["masked_image"] * (1 - spatial["mask"])
    current = recorded_density(batch, lambda t: t, lambda column, x, sigma: gain * x + held + 0.1 * sigma,
                               0.7, dtype, xp=jnp)
    values = math.prod(np.shape(batch["latents"])[2:])
    ratio = jnp.exp((current - jnp.asarray(batch["old_log_probs"], dtype)) / values)
    advantages = jnp.asarray(batch["advantages"], dtype)
    surrogate, _ = clipped_surrogate(ratio, advantages[:, None] if advantages.ndim == 1 else advantages,
                                     1e-4, 5)
    kept = jnp.asarray(batch["transition_mask"], dtype)
    return jnp.sum(kept * surrogate) / jnp.sum(kept)


def test_an_inpainting_rollout_rescores_with_its_masked_image_inputs():
    """Flow-GRPO samples an inpainting model with the masked image and mask its inputs give,
    records them with each transition and rescores the transitions with them: the recorded
    likelihoods and their rescoring are on par with the authors' Gaussian at the model's velocity of
    those inputs over rollouts (check 1), and another mask rescores them otherwise. The first policy
    update through them, its loss and its gradient in the policy, is on par with the closed form's
    (`inpainting_loss`) from its float64 evaluation over rollouts (check 1), and a trained step moves
    the policy (ledger 667)."""
    process = Process(FlowMatchingScheduler(), FlowMatchPredictionTransform())
    inputs = InputSpec(Field("image", (4, 4, 3)), mask=Field("mask", (4, 4, 1)))
    objective = FlowGRPOObjective(Inpainting(), process, inputs, autoencoder=Pooled(), guidance=None, steps=4)
    state = Trainer(objective, optax.sgd(1e-3), key=jax.random.key(40)).initial_state()
    pixels = np.asarray(jax.random.randint(jax.random.key(41), (2, 4, 4, 3), 0, 256), np.uint8)
    mask = np.zeros((2, 4, 4, 1), np.float32)
    mask[:, :, 2:] = 1

    def reward(images, context):
        return -np.square(images.mean(axis=(1, 2, 3)))

    rollout = FlowRollout(objective, reward, groups=2, steps=4, train_steps=2)
    batch = rollout(state, {"image": pixels, "mask": mask}, jax.random.key(42), objective=rollout.objective)
    variables = state.variables
    def rolled(seed):
        return rollout(state, {"image": pixels, "mask": mask}, jax.random.fold_in(jax.random.key(42), seed),
                       objective=rollout.objective)

    def inpainted(variables, batch, dtype):
        gain = np.asarray(objective.model_variables(variables)["params"]["gain"], dtype)
        spatial = {name: np.asarray(value, dtype) for name, value in batch["spatial"].items()}
        held = 0.3 * spatial["masked_image"] * (1 - spatial["mask"])
        return recorded_density(batch, lambda t: t, lambda column, x, sigma: gain * x + held + 0.1 * sigma,
                                0.7, dtype)

    assert_rescores_as_walked(objective, variables, rolled, inpainted, "inpainting", SEEDS['inpainting'])
    # The mask reaches the scoring: the batch's transitions under the other half masked score otherwise.
    rescore = jax.jit(objective.log_probs)
    flipped = {**batch, "spatial": {**batch["spatial"], "mask": 1 - batch["spatial"]["mask"]}}
    other, own = np.asarray(rescore(variables, flipped)), np.asarray(rescore(variables, batch))
    assert np.all(np.isfinite(other)) and np.all(np.isfinite(own))
    assert np.all(other != own)

    step = Step(jnp.asarray(0), jax.random.key(43), None)
    gain = objective.model_variables(variables)["params"]["gain"]

    def updated(batch, one):
        """Dew's first update: the loss at the rollout's own policy, and its gradient in the gain."""
        def loss(params):
            return objective.scalar_loss({**variables, "params": params}, batch, step)[0]
        value, gradient = with_gradients(loss)(variables["params"], one)
        return {"loss": value, "gradient": objective.model_variables({"params": gradient})["params"]["gain"]}

    def closed(batch, one, dtype):
        value, gradient = with_gradients(lambda gain: inpainting_loss(gain, batch, dtype))(
            jnp.asarray(gain, dtype), jnp.asarray(one, dtype))
        return {"loss": value, "gradient": gradient}

    @as_given
    def truth(batch, one):
        with jax.enable_x64(new_val=True):
            return closed(batch, one, jnp.float64)

    assert_as_exact(updated, lambda batch, one: closed(batch, one, jnp.float32),
                    lambda seed: (rolled(seed), np.float32(1)), "inpainting update",
                    seeds=SEEDS['inpainting update'], truth_fn=truth)

    # A trained step, the rollout its own, moves the policy: a row of the images a device.
    from dew.data.dataset import Loader

    trainer = Trainer(objective, optax.sgd(1e-1), key=jax.random.key(44),
                      advanced=TrainerAdvanced(rollout=rollout))
    initial = trainer.place()[0]
    rows = np.arange(jax.device_count()) % len(pixels)
    source = {"image": pixels[rows], "mask": mask[rows]}
    data = Loader(train=lambda partition: itertools.repeat(source), val=None, records=len(rows),
                  batch=len(rows))
    final = trainer.fit(data, steps=1, log_every=1)
    assert int(final.updates) == 1
    step_size = (objective.model_variables(final.variables)["params"]["gain"]
                 - objective.model_variables(initial.variables)["params"]["gain"])
    assert np.isfinite(float(step_size)) and float(step_size) != 0


@pytest.mark.mesh
def test_a_clip_reward_scores_each_sample_against_its_prompts_caption():
    """A rollout's reward reads the batch's captions as host text beside its placed conditions
    (`split_fields`), each repeated into its prompt's group as the conditions are: a CLIP reward
    (`CLIPScore`) scores each sample against its own prompt's caption through CLIP's own tokenizer,
    exactly as the metric scores those images and captions, whatever tokenizer the conditions read."""
    from dew.artifacts import ImageGrid
    from dew.eval import CLIPScore
    from dew.inputs import CharTable, Condition
    from dew.nn.backbones.dit import SimpleDiT

    process = Process(FlowMatchingScheduler(shift=2), FlowMatchPredictionTransform())
    inputs = InputSpec(Field("image", (8, 8, 3)), {
        "textcontext": Condition(CharTable.from_pretrained(tokens=3, features=4))})
    model = SimpleDiT(output_channels=3, patch_size=2, emb_features=8, num_layers=1, num_heads=2, mlp_ratio=2)
    objective = FlowGRPOObjective(model, process, inputs, steps=3)
    state = Trainer(objective, optax.sgd(1e-3), key=jax.random.key(21)).initial_state()
    clip = CLIPScore(str(Path(__file__).resolve().parent / "fixtures" / "clip" / "tiny"))
    seen = {}

    def reward(images, context):
        seen["images"] = np.asarray(images)
        seen["captions"] = [str(caption) for caption in context["captions"]]
        return np.asarray(clip.fn(ImageGrid(images), context), np.float64)

    captions = ["red", "blue"]
    prompts = {**inputs.tokenize(captions), "captions": np.asarray(captions)}
    batch = FlowRollout(objective, reward, groups=2, steps=3)(state, prompts, jax.random.key(3),
                                                              objective=objective)
    assert seen["captions"] == ["red", "red", "blue", "blue"]
    scored = np.asarray(clip.fn(ImageGrid(seen["images"]), {"captions": np.asarray(seen["captions"])}))
    np.testing.assert_array_equal(np.asarray(batch["rewards"]), scored.astype(np.float32))


@pytest.mark.mesh(devices=8)
def test_a_preview_of_every_row_draws_through_its_evaluations_sampler():
    """A preview that takes every row of its batch (`VALIDATION_SAMPLES`), its captions' tokens placed across
    four devices, draws them through the sampler its evaluation compiled: a slice of all the rows placed them
    anew, and the sampler compiled a second time. Each compile JAX states as it makes it or reads it from its
    cache."""
    import logging

    from jax.sharding import Mesh, NamedSharding, PartitionSpec

    from dew.inputs import CharTable, Condition
    from dew.nn.backbones.dit import SimpleDiT
    from dew.objectives.diffusion.objective import VALIDATION_SAMPLES

    inputs = InputSpec(Field("image", (4, 4, 1)), {
        "textcontext": Condition(CharTable.from_pretrained(tokens=3, features=4))})
    model = SimpleDiT(output_channels=1, patch_size=2, emb_features=8, num_layers=1, num_heads=2, mlp_ratio=2)
    objective = FlowGRPOObjective(model, Process(FlowMatchingScheduler(), FlowMatchPredictionTransform()),
                                  inputs, guidance=None, beta=0.1, steps=3)
    variables = Trainer(objective, optax.sgd(1e-3), key=jax.random.key(95)).initial_state().variables
    mesh = Mesh(np.asarray(jax.devices()[:VALIDATION_SAMPLES]), ("data",))
    rows = NamedSharding(mesh, PartitionSpec("data"))
    captions = ["red", "blue", "green", "gold"][:VALIDATION_SAMPLES]
    # The tokens placed, the text they were read from kept on the host as a run's data keeps it.
    tokens = {name: np.asarray(value) for name, value in inputs.tokenize(captions).items()}
    batch = {name: jax.device_put(value, rows) if value.dtype.kind in "biuf" else value
             for name, value in tokens.items()}
    step = Step(jnp.asarray(0), jax.random.key(96), None)
    stated: list[str] = []

    class Stated(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            stated.append(record.getMessage())

    loggers = [logging.getLogger(name) for name in ("jax._src.dispatch", "jax._src.compiler",
                                                     "jax._src.interpreters.pxla")]
    handler = Stated()
    for logger in loggers:
        logger.addHandler(handler)
    try:
        with jax.log_compiles(True), jax.set_mesh(mesh):
            objective.evaluate(variables, batch, step)
            objective.preview(variables, batch, step)
    finally:
        for logger in loggers:
            logger.removeHandler(handler)
    compiled = [message for message in stated if "_sample_impl" in message
                and ("XLA compilation of" in message or "compilation cache hit" in message)]
    assert len(compiled) == 1, [message for message in stated if "_sample_impl" in message]


def test_multihost_flow_rollout_reassembles_owned_groups(tmp_path):
    import sys

    from process_support import run_pools, start_process
    from test_multiprocess import assert_same_parameters, dumped_params

    worker = Path(__file__).with_name("flow_grpo_worker.py")

    def started(mode, out, *, processes, process_id, coordinator):
        # Each rank an owned group of one CPU device (`process_support.run_pool`); one process needs no
        # coordinator.
        return start_process([sys.executable, str(worker), str(process_id), str(processes),
                              coordinator if processes > 1 else "unused", str(out)], 1,
                             environment={"JAX_ENABLE_X64": "0"})

    # The pool of two and the one process run at once, each its own coordinator (row 12299: one after the
    # other took twice as long). Cold, the three compile every program they run beside each other on one
    # host's cores, each its own training step, rollout and evaluation (the pool's two ranks one program,
    # each before either has written it), with real XLA passes: their bound is the three cold compiles',
    # not a warm run's.
    reports, [baseline] = run_pools(("flow", tmp_path / "pool", 2, {}), ("flow", tmp_path / "single", 1, {}),
                                    timeout=300, start=started)
    # Where run_pool has each rank write its report, its parameters beside it.
    outputs = [tmp_path / "pool" / f"process{rank}.json" for rank in range(2)]
    baseline_path = tmp_path / "single" / "process0.json"
    local_rewards = np.concatenate([report["local_rewards"] for report in reports])
    assert local_rewards.shape == (12,)
    raw_callback = np.asarray(reports[0]["callback_rewards"], np.float64)
    np.testing.assert_array_equal(local_rewards, raw_callback)
    raw_groups = raw_callback.reshape(4, 3)
    expected_advantages = ((raw_groups - raw_groups.mean(axis=1, keepdims=True))
                           / (raw_groups.std(axis=1, keepdims=True) + 1e-4)).reshape(-1)
    # A row's arithmetic is its own on one process or two: the two runs agree bit for bit.
    np.testing.assert_array_equal(raw_callback, baseline["callback_rewards"])
    # Rank zero's reward reads every sample's caption, each prompt's group in order, gathered from the
    # host that holds it, as the one process reads its own.
    grouped = [caption for caption in ("red", "blue", "green", "gold") for _ in range(3)]
    assert reports[0]["callback_captions"] == baseline["callback_captions"] == grouped
    assert reports[0]["metric_rows"] == 4 and reports[0]["preview_rows"] == 4
    assert reports[1]["metric_rows"] == 0 and reports[1]["preview_rows"] == 0
    assert reports[0]["validation_mean"] == baseline["validation_mean"]
    for report, output in zip(reports, outputs, strict=True):
        np.testing.assert_array_equal(np.asarray(report["global_advantages"], np.float32),
                                      expected_advantages.astype(np.float32))
        np.testing.assert_array_equal(report["global_rewards"], raw_callback.astype(np.float32))
        # The reassembled batch rescores as the one process's does, and keeps its recorded densities;
        # each process's own, compared exactly.
        for name in ("global_scores", "global_old_log_probs"):
            np.testing.assert_array_equal(report[name], baseline[name])
        assert report["updates"] == 1 and report["parameter_change"] > 0
        assert report["reference_unchanged"]
        assert_same_parameters(dumped_params(output), dumped_params(baseline_path))
        # The same rows as each process's own arrays, which process 0 would score for every sample.
        assert report["local_refusal"] == "ValueError", report["local_refusal"]


def test_a_step_read_in_two_microbatches_trains_and_logs_its_reward_and_policy_terms():
    """A step of collected trajectories the trainer reads in two microbatches trains, and logs the reward it
    shows and its policy gradient, KL and clipped share, each pooled over its rows or transitions, which a
    split step once refused (train 800's F2); a run whose rollout writes its batches steps it whole."""

    from dew.data.dataset import Loader
    from dew.nn.backbones.dit import SimpleDiT

    count = jax.device_count()
    model = SimpleDiT(output_channels=1, patch_size=2, emb_features=8, num_layers=1, num_heads=2, mlp_ratio=2)
    objective = FlowGRPOObjective(model, Process(FlowMatchingScheduler(), FlowMatchPredictionTransform()),
                                  InputSpec(Field("image", (4, 4, 1))), guidance=None, beta=0.1)
    rollout = FlowRollout(objective, lambda images, context: np.arange(len(images), dtype=np.float64),
                          groups=2, steps=3)
    initial = Trainer(objective, optax.sgd(1e-3), key=jax.random.key(93),
                      advanced=TrainerAdvanced(rollout=rollout)).place()[0]
    collected = rollout(initial, {"image": np.zeros((count, 4, 4, 1), np.uint8)}, jax.random.key(94),
                        objective=objective)
    tracker = RecordingTracker()
    trainer = Trainer(objective, optax.sgd(1e-3), key=jax.random.key(93), split=2,
                      tracker=tracker)
    rows = len(collected["rewards"])
    # The images the objective's inputs declare, which a step of collected trajectories reads none of.
    collected = {**collected, "image": np.zeros((rows, 4, 4, 1), np.uint8)}
    data = Loader(train=lambda partition: itertools.repeat(collected), val=None, records=rows, batch=rows)
    final = trainer.fit(data, steps=1, log_every=1)
    assert int(final.updates) == 1
    (logged,) = [scalars for _, scalars in tracker.scalars if "train/reward" in scalars]
    for name in ("train/reward", "train/pg", "train/transition_kl", "train/actor/clipfrac"):
        assert np.isfinite(logged[name]), name


class Branched:
    """A custom guidance that calls its denoiser inside a `lax.cond` of its own, returning what the call
    opened through the cond's outputs, as the `Guidance` protocol asks."""

    def walk(self, denoise, steps):
        from dew.sampling.guidance import Walk

        def predict(x, t):
            return jax.lax.cond(jnp.asarray(1) > 0, denoise.predict, denoise.predict, x, t)
        return Walk.stateless(lambda index: predict)

    def modules(self):
        return ()


@pytest.mark.parametrize("guided", ["unguided", "branched"])
def test_a_flow_steps_watched_cotangents_reach_its_policys_calls(guided):
    """A Flow-GRPO step that summarizes its watched policy's cotangents (row 2324) carries its probe to
    the policy's call at every transition its scan takes, under a custom guidance's own `lax.cond` too: the
    loss's cotangent reaches it from each, rows by features by transitions entries, and the parameters'
    gradient is the unprobed step's to the bit."""
    from dew.nn.inspection import Watched
    from dew.training.transaction import probed_loss

    process, rows = Process(FlowMatchingScheduler(), VPredictionTransform()), 4
    guidance = {"branched": Branched()}.get(guided)
    objective = FlowGRPOObjective(AffineVelocity(), process, InputSpec(Field("image", (2,))),
                                  sde=FlowSDE(0.5), guidance=guidance)
    variables = objective.init(jax.random.key(30))
    policy = objective.process.denoiser(objective.model, variables, {})
    trajectory = objective.sde.trajectory(policy, jnp.ones((rows, 2)), 3, key=32, guidance=guidance)
    batch = trajectory_batch(trajectory, np.ones(rows, np.float32))

    def step(cotangents):
        return Step(step=jnp.zeros((), jnp.int32), key=jax.random.key(33), ema=None,
                    watched=Watched(("AffineVelocity",), cotangents=cotangents))

    def reduced(stats):
        return objective.reduce_loss(stats)[0]

    def gradients():
        stats, back, _ = probed_loss(objective, variables, batch, step(cotangents=True))
        _, seed = jax.vjp(reduced, stats)
        return back(seed(jnp.ones(()))[0])

    def plain():
        return jax.grad(lambda params: reduced(objective._loss({**variables, "params": params}, batch,
                                                                step(cotangents=False))[0]))(variables["params"])

    (params, probes), expected = jax.jit(gradients)(), jax.jit(plain)()
    (probe,) = jax.tree.leaves(probes)
    transitions = batch["latents"].shape[1]
    assert probe[0] == rows * 2 * transitions and np.isfinite(probe[2])
    assert all((left == right).all()
               for left, right in zip(jax.tree.leaves(params), jax.tree.leaves(expected), strict=True))


def a_flows_scaling_rounds_a_subnormal_result_once():
    """`dew.sampling.flow`'s scaling by a power of two (`_scaled`, a quotient's restoration) of
    `0.5 + 2^-24` by `2^-149` on a device that keeps subnormals: the least subnormal, its one correctly
    rounded value, where the power's parts applied whole first rounded `2^-127 + 2^-150` to `2^-127` and
    then its tie to zero (row 8971: flow's scaling `precision.power2`'s). A GPU numerics cell
    (tests/test_gpu_numerics.py), as XLA:CPU flushes the subnormal either way."""
    from reference_error import ahead_arm

    from dew.sampling.flow import _scaled

    found = np.asarray(ahead_arm(jax.jit(_scaled), "a flow's scaling")(np.float32(0.5 + 2.0 ** -24),
                                                                          np.int32(-149)))
    assert found.dtype == np.float32 and found.view(np.uint32) == 1, found.view(np.uint32)


def test_a_flows_scaling_is_exact_where_its_result_is_normal():
    """`dew.sampling.flow`'s scaling by a power of two, float32 and float64, by scalar and broadcast powers
    within one factor's range and past it: `x * 2^k` bit for bit, in `x`'s type, where `x` and the result
    are normal (`np.ldexp`'s), a result past the largest infinite (`precision.power2`, row 8971)."""
    from dew.sampling.flow import _scaled

    for dtype, big, small in ((np.float32, 150, 100), (np.float64, 1500, 1000)):
        with jax.enable_x64(new_val=dtype == np.float64):
            # Values `(2, 1)` against powers `(2, 3)`, broadcast inside the scaling, every result normal.
            within = (np.asarray([[1.0 + 2.0 ** -20], [-1.75]], dtype),
                      np.asarray([[-60, 0, 60], [-30, 30, 1]], np.int32))
            past = (np.asarray([[2.0 ** -small], [-(2.0 ** small)]], dtype),
                    np.asarray([[big, big - 1, big - 2], [-big, -big + 1, -big + 2]], np.int32))
            for value, power in (within, past):
                found = np.asarray(jax.jit(_scaled)(value, power))
                expected = np.ldexp(value, power)
                assert found.dtype == dtype
                np.testing.assert_array_equal(found.view(f"uint{8 * found.itemsize}"),
                                              expected.view(f"uint{8 * expected.itemsize}"))
    assert np.all(np.isinf(np.asarray(_scaled(np.asarray([1.5], np.float32), np.int32(200)))))
