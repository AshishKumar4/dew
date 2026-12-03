"""EDM2's magnitude-preserving U-Net and forced weight normalization.

The recording is NVlabs/edm2's own `UNet` on a tiny configuration
(`tools/edm2_reference.py`) over drawn weights, every zero-initialized gain
drawn so that no branch is switched off, and inputs: its output (`unet`), and
a few steps of its training in train mode, where each forward writes the
normalized weights back (`train`), each seed's inputs drawn again here.
"""


import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from reference_error import assert_fp32_reduction_bound

from dew.nn.backbones.edm2 import EDM2UNet
from dew.nn.mp import MP_KERNEL, MPConv, normalize


def test_the_uncertainty_head_learns_each_levels_weighted_error():
    """EDM2's u(sigma) minimizes E[w ||D - y||^2 / e^u + u]: at the optimum
    e^u is the weighted error the level leaves (Karras et al. 2024, Eq. 21),
    so the weighted error over e^u settles at one half under Dew's halved
    L2. The model here is fixed and only the head trains; the error each
    level leaves is then measured directly on fresh noise."""
    from flax import linen as nn

    from dew.diffusion import broadcast_rates, expand, presets
    from dew.inputs import Field, InputSpec
    from dew.objectives import Step
    from dew.objectives.diffusion import DiffusionObjective
    from dew.objectives.diffusion.objective import UNCERTAINTY
    from dew.sampling import Euler

    class Linear(nn.Module):
        @nn.compact
        def __call__(self, x, time, train=False):
            return nn.Dense(x.shape[-1])(x)

    process = presets.EDM(regime="pixel")()
    objective = DiffusionObjective(Linear(), process, InputSpec(Field("image", (4, 4, 3))),
                                   uncertainty=32, ema_decay=None, guidance=None,
                                   solver=Euler(), steps=2)
    params = objective.init(jax.random.PRNGKey(0))
    batch = {"image": np.asarray(jax.random.randint(jax.random.PRNGKey(1), (64, 4, 4, 3), 0, 256),
                                 np.uint8)}
    head = params["params"][UNCERTAINTY]

    def loss(head, key):
        tree = {**params, "params": {**params["params"], UNCERTAINTY: head}}
        total, _ = objective.loss(tree, batch, Step(jnp.asarray(0), key, None))
        return total.total / total.mass

    optimizer = optax.adam(3e-2)
    state = optimizer.init(head)
    step = jax.jit(lambda head, state, key: optimizer.update(
        jax.grad(loss)(head, key), state, head))
    for index in range(600):
        updates, state = step(head, state, jax.random.PRNGKey(100 + index))
        head = optax.apply_updates(head, updates)

    schedule = process.schedule
    samples = (jnp.asarray(batch["image"], jnp.float32) - 127.5) / 127.5
    for t in (-1.0, 0.0, 1.0):
        times = jnp.full((64,), t)
        rates = broadcast_rates(schedule, times, samples)
        errors = []
        for draw in range(16):
            noise = jax.random.normal(jax.random.PRNGKey(draw), samples.shape)
            noisy, c_in, target = process.prediction.forward_diffusion(samples, noise, rates)
            output = objective.model.apply(objective.model_variables(params), noisy * c_in,
                                           schedule.model_time(times))
            prediction = process.prediction.pred_transform(noisy, output, rates, times)
            errors.append(jnp.mean(optax.l2_loss(prediction, target)
                                   * expand(process.weight(times), prediction)))
        u = objective.uncertainty.apply(
            {"params": head, "constants": params["constants"][UNCERTAINTY]},
            schedule.model_time(times[:1]))[0]
        assert float(jnp.mean(jnp.asarray(errors)) * jnp.exp(-u)) == pytest.approx(0.5, rel=0.15)


def test_edm2s_output_head_sums_in_the_runs_output_dtype():
    """EDM2's final projection multiplies its bf16 compute's operands and sums them in the run's output
    dtype, float32 by default, returning it (`MPConv`'s `out_dtype`, its convolution and its dense branch
    alike), where sums in bf16 cast afterwards would round each one: within a float32 reduction's bound of
    the float64 sums of the same operands (`assert_fp32_reduction_bound`), which a bf16 result exceeds. A
    model of bf16 compute returns float32, its time embedding in bf16 as every block it conditions reads
    it; one of no dtype computing in float64 returns float64."""
    def product(kernel_size: tuple[int, ...], x, weight):
        if kernel_size:
            return jax.lax.conv_general_dilated(x, weight, (1, 1), "SAME",
                                                dimension_numbers=("NHWC", "HWIO", "NHWC"))
        return x @ weight

    x = jnp.asarray(np.random.default_rng(3).normal(size=(2, 8, 8, 64)), jnp.bfloat16)
    for kernel_size, operands in (((3, 3), x), ((), x.reshape(-1, 64))):
        conv = MPConv(8, kernel_size)
        params = conv.init(jax.random.key(1), operands)
        wide = conv.apply(params, operands, 1.0, out_dtype=jnp.float32)
        assert wide.dtype == jnp.float32 and conv.apply(params, operands, 1.0).dtype == jnp.bfloat16
        kernel = params["params"][MP_KERNEL]
        weight = normalize(kernel.astype(jnp.float32), compensated=True) / np.sqrt(np.prod(kernel.shape[:-1]))
        given = np.asarray(operands, np.float64), np.asarray(weight.astype(operands.dtype), np.float64)
        with jax.enable_x64(new_val=True):
            truth = np.asarray(product(kernel_size, *given))
            magnitudes = np.asarray(product(kernel_size, *map(np.abs, given)))
        assert_fp32_reduction_bound(wide, truth, magnitudes, int(np.prod(kernel.shape[:-1])))

    model = EDM2UNet(output_channels=4, model_channels=16, channel_mult=(1,), num_blocks=1,
                     attn_resolutions=(), channels_per_head=16, dtype=jnp.bfloat16)
    images, time = jnp.ones((1, 8, 8, 4), jnp.float32), jnp.ones((1,), jnp.float32)
    params = model.init(jax.random.key(0), images, time)
    params = {**params, "params": {**params["params"], "out_gain": jnp.ones(())}}
    out, held = model.apply(params, images, time, capture_intermediates=True, mutable=["intermediates"])
    assert out.dtype == jnp.float32 and bool(jnp.any(out != 0))
    assert held["intermediates"]["emb_noise"]["__call__"][0].dtype == jnp.bfloat16
    with jax.enable_x64(new_val=True):
        widened = jax.tree.map(lambda leaf: leaf.astype(jnp.float64), params)
        out = model.clone(dtype=None).apply(widened, images.astype(jnp.float64), time.astype(jnp.float64))
        assert out.dtype == jnp.float64
