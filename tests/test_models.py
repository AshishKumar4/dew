"""Invariants of the model architectures that a training run does not check.

Every registered architecture trains through `fit` in test_architectures.py;
what is here is the behaviour a forward pass has to have beyond running: the
scan orders, the position signal, the mixing across frames, the inflation of
a 2D UNet into a 3D one, and the stage values the UNets are configured with.
"""

import contextlib
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import linen as nn
from reference_error import as_given, assert_as_exact, dew_path, widened

from dew.nn.autoencoders.vae import FlaxEncoder
from dew.nn.conv import Conv
from dew.nn.dit import TextContext
from dew.registry import models


def text(batch=2, tokens=77, features=768):
    """A fully real text context, the shape CLIP-L/14 gives."""
    return TextContext(jnp.ones((batch, tokens, features), jnp.float32), jnp.ones((batch, tokens)))


VAE_ENCODER = Path(__file__).resolve().parent / "fixtures" / "vae" / "encoder.npz"
VAE_ENCODER_SEEDS = {False: 8, True: 64}
"""Diffusers' encoder site's declared check-1 seeds, the moments' and the gradients', sized by `seeds_for`
paired on armada."""


# Each direction and each batch once.
@pytest.mark.parametrize("backward, batch", [(False, 4), (True, 1)], ids=["encode-4", "vjp-1"])
def test_a_vae_encoder_is_as_exact_as_diffusers(batch, backward):
    """The full encoder on CPU and in the models' GPU flow, on par with Diffusers' own host encoder
    (tools/vae_encoder_reference.py's weights) over drawn images and probes. Check 1 holds the moments,
    image gradient and each parameter gradient separately against Diffusers' float64 twin. Both backends
    answer to that same reference: Dew's CPU convolutions sum in channel blocks, unlike cuDNN's. An odd
    image side and a batch of one expose the stride-two rewrite that once moved the output by 40%."""
    import ml_dtypes
    import torch
    from diffusers import AutoencoderKL

    from _dew_torch.precision import float64_twin, widened as widened_torch
    from dew.interop.autoencoders.vae import _vae_path
    from dew.interop.weights import placed
    from tools.vae_encoder_reference import CONFIG, SIZE, walk

    with np.load(VAE_ENCODER) as loaded:
        arrays = dict(loaded)
    names = [key.removeprefix("param.") for key in arrays if key.startswith("param.")]
    source = {name: arrays[f"param.{name}"].view(ml_dtypes.bfloat16).astype(np.float32) for name in names}
    params, layouts = placed(source, lambda name: _vae_path(name, source[name].ndim))
    model = FlaxEncoder(out_channels=4, block_out_channels=(32, 64), layers_per_block=1, norm_num_groups=8)
    encoder = AutoencoderKL.from_config(CONFIG).encoder.eval()
    encoder.load_state_dict({name: torch.from_numpy(value) for name, value in source.items()})
    wide = float64_twin(encoder, lambda: AutoencoderKL.from_config(CONFIG).encoder)
    image = jax.ShapeDtypeStruct((batch, SIZE, SIZE, 3), jnp.float32)
    shape = jax.eval_shape(model.apply, {"params": params}, image).shape

    def draw(seed):
        rng = np.random.default_rng([67, batch, seed])
        return (rng.standard_normal((batch, 3, SIZE, SIZE)).astype(np.float32),
                rng.standard_normal((shape[0], shape[3], shape[1], shape[2])).astype(np.float32))

    def dew(image, probe):
        image, probe = jnp.moveaxis(image, 1, -1), jnp.moveaxis(probe, 1, -1)
        if not backward:
            return {"moments": jnp.moveaxis(model.apply({"params": params}, image), -1, 1)}
        grad_params, grad_image = jax.grad(lambda p, x: jnp.sum(model.apply({"params": p}, x) * probe),
                                           argnums=(0, 1))(params, image)
        return {"grad_image": jnp.moveaxis(grad_image, -1, 1),
                **{f"grad_param.{layout.name}": layout.source_array(grad_params) for layout in layouts}}

    def diffusers_walk(model, dtype, context):
        @as_given
        def run(image, probe):
            with context():
                found = walk(model, torch.from_numpy(np.asarray(image)), torch.from_numpy(np.asarray(probe)),
                             dtype)
            return ({"moments": found["moments"]} if not backward else
                    {key: value for key, value in found.items() if key != "moments"})
        return run

    assert_as_exact(dew, diffusers_walk(encoder, torch.float32, contextlib.nullcontext), draw,
                    f"VAE encoder, batch {batch} {'gradients' if backward else 'moments'}",
                    seeds=VAE_ENCODER_SEEDS[backward],
                    truth_fn=diffusers_walk(wide, torch.float64, widened_torch))


LINEARIZATION_SEEDS = 8
"""The strided convolutions' declared draws for each linearization, the device's run against the host's
(check 1), sized by `seeds_for` paired with the device's run on the CPU."""


def strided_convolution_linearizations_keep_host_precision(transform):
    """Random filters expose a tangent chain just as they expose the primal, on an accelerator against its
    host, in the models' GPU flow alongside the VAE encoder.

    A boundary whose JVP drops the barrier leaves the same miscompiled
    convolution chain in the tangent-only program.
    """
    def network(dtype):
        return nn.Sequential([
            Conv(12, (1, 1), use_bias=False, dtype=dtype, precision=jax.lax.Precision.HIGHEST),
            Conv(8, (3, 3), strides=2, padding="VALID", use_bias=False,
                 dtype=dtype, precision=jax.lax.Precision.HIGHEST),
        ])

    host, device = jax.devices("cpu")[0], jax.devices()[0]
    with jax.default_device(host):
        variables = jax.tree.map(np.asarray, network(np.float32).init(jax.random.key(0),
                                                                      np.zeros((1, 17, 17, 3), np.float32)))

    def draw(seed):
        rng = np.random.default_rng(seed)
        image, direction = (rng.standard_normal((1, 17, 17, 3)).astype(np.float32) for _ in range(2))
        return image, direction, rng.standard_normal((1, 8, 8, 8)).astype(np.float32)

    def evaluate(dtype, target):
        model = network(dtype)

        @jax.jit
        def run(params, x, tangent, cot):
            def forward(value):
                return model.apply(params, value)
            if transform == "jvp":
                return jax.jvp(forward, (x,), (tangent,))[1]
            if transform == "transpose":
                return jax.linear_transpose(forward, x)(cot)[0]
            if transform == "forward_over_reverse":
                return jax.jvp(jax.grad(lambda value: jnp.sum(forward(value)**2)),
                               (x,), (tangent,))[1]
            return jax.grad(lambda value: jnp.sum(
                jax.jvp(forward, (value,), (tangent,))[1] * forward(value)))(x)

        def evaluated(image, direction, cotangent):
            args = jax.tree.map(lambda x: jax.device_put(np.asarray(x, dtype), target),
                                (variables, image, direction, cotangent))
            with jax.default_device(target):
                return np.asarray(run(*args))

        return as_given(evaluated)

    assert_as_exact(evaluate(np.float32, device), evaluate(np.float32, host), draw, transform,
                    seeds=LINEARIZATION_SEEDS, truth_fn=evaluate(np.float64, host))


UVIT_SEEDS = 8
"""The Hilbert UViT's declared draws against the raster one (check 1), sized by `seeds_for` paired with
it on the CPU and an A100."""


def test_a_hilbert_uvit_computes_the_raster_uvits_image(rng):
    """UViT's learned patch positions follow their patches into the scan
    order (`scan_ordered`), as the patches' tokens do, so on the same weights
    a Hilbert-ordered UViT computes the raster one's image, as exact as the
    raster model computes it (check 1 over drawn images, the truth the raster
    model in float64), where positions added in raster order give each moved
    patch another's (audit NN-A3). The grid is non-square, which a
    transposed permutation fails on."""
    shape = (2, 16, 32, 3)
    temb = jnp.ones((2,))
    context = text(tokens=8, features=32)
    config = {"patch_size": 4, "emb_features": 64, "num_layers": 2, "num_heads": 2, "mlp_ratio": 2,
              "image_size": 32, "text_tokens": 8}
    raster = models.build("uvit", **config)
    hilbert = models.build("uvit", scan_order="hilbert", **config)
    params = jax.tree.map(lambda p: p + 0.05 * jax.random.normal(rng, p.shape),
                          raster.init(rng, jnp.zeros(shape), temb, context))

    def draw(seed):
        return (jax.random.normal(jax.random.key(seed), shape),)

    def image(model):
        return lambda x: model.apply(params, x, temb, context)

    def truth(x):
        held, steps, given = widened((params, temb, context))
        return raster.clone(dtype=jnp.float64).apply(held, x, steps, given)

    assert_as_exact(image(hilbert), dew_path(image(raster)), draw, "a Hilbert UViT's image", seeds=UVIT_SEEDS,
                    truth_fn=truth)
