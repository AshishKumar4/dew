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
from arm_arithmetic import ahead_on_the_host
from flax import linen as nn
from interop_support import vae_tree
from reference_error import as_given, assert_as_exact, torch_with_gradients, widened, with_gradients

from dew.nn.autoencoders.vae import FlaxEncoder
from dew.nn.conv import Conv
from dew.nn.dit import TextContext
from dew.nn.norms import GroupNorm, LayerNorm
from dew.registry import models

RES = 32


def text(batch=2, tokens=77, features=768):
    """A fully real text context, the shape CLIP-L/14 gives."""
    return TextContext(jnp.ones((batch, tokens, features), jnp.float32), jnp.ones((batch, tokens)))


def small_inputs(rng, res=RES, channels=3):
    x = jax.random.normal(rng, (2, res, res, channels))
    temb = jnp.ones((2,))
    return x, temb, text()


VAE_BLOCK_SEEDS = {(32, 32): 8, (32, 64): 8}
"""Each bf16 residual block's declared draws against Diffusers' Flax block (check 1), sized by `seeds_for`
paired with Dew's block on the CPU and an A100."""


ENCODER_SEEDS = 8
"""The VAE encoder's declared draws, the device's run against the host's (check 1), sized by `seeds_for`
paired with the device's run on the CPU."""


def a_vae_encoder_keeps_the_host_reference_precision(batch, backward):
    """The full jitted encoder, not an isolated downsampler, and its VJP, on an accelerator against its
    host: a check of a device whose compiler is not the host's, run in the models' GPU flow
    (tests/test_gpu_models.py), where on a CPU lane host and device are one and the check compared a run
    with itself (the test audit's F3).

    XLA:TPU's stride-two rewrite moved the batch-one output by 40%. The
    device's run is on par with the host's fp32 run from the host's float64
    run over drawn images and cotangents (check 1).
    """
    model = FlaxEncoder(out_channels=4, block_out_channels=(32, 64), layers_per_block=1,
                        norm_num_groups=8)
    host, device = jax.devices("cpu")[0], jax.devices()[0]
    # A GPU tier part's prepare assumes its GPU, under which the encoder's attention would take Mosaic GPU,
    # which lowers on no CPU (row 11834).
    with ahead_on_the_host(wherever=True):
        variables = jax.tree.map(np.asarray, model.init(jax.random.key(0), np.zeros((1, 17, 17, 3),
                                                                                   np.float32)))

    def draw(seed):
        rng = np.random.default_rng(seed)
        return (rng.standard_normal((batch, 17, 17, 3)).astype(np.float32),
                rng.standard_normal((batch, 8, 8, 8)).astype(np.float32))

    def evaluate(dtype, target):
        network = model.clone(dtype=dtype)

        @jax.jit
        def run(params, x, cot):
            if backward:
                return jax.grad(lambda p, a: jnp.sum(network.apply(p, a) * cot),
                                argnums=(0, 1))(params, x)
            return network.apply(params, x)

        def evaluated(image, cotangent):
            arguments = jax.tree.map(lambda x: jax.device_put(np.asarray(x, dtype), target),
                                     (variables, image, cotangent))
            with jax.default_device(target):
                value = jax.tree.map(np.asarray, run(*arguments))
            # The complete parameter and input VJP as one vector, not a cancelling bias leaf scaled by
            # its near-zero norm.
            return np.concatenate([x.reshape(-1) for x in jax.tree.leaves(value)]) if backward else value

        return as_given(evaluated)

    # A site's label its batch's too: the flow's four cells share one store (rows 7858, 7859: batch 4's
    # sites would replace batch 1's).
    assert_as_exact(evaluate(np.float32, device), evaluate(np.float32, host), draw,
                    f"VAE {'encoder VJP' if backward else 'encode'}, batch {batch}", seeds=ENCODER_SEEDS,
                    truth_fn=evaluate(np.float64, host))


VAE_ENCODER = Path(__file__).resolve().parent / "fixtures" / "vae" / "encoder.npz"
VAE_ENCODER_SEEDS = {False: 8, True: 64}
"""Diffusers' encoder site's declared check-1 seeds, the moments' and the gradients', sized by `seeds_for`
paired on armada."""


@pytest.mark.parametrize("batch", [1, 4])
@pytest.mark.parametrize("backward", [False, True], ids=["encode", "vjp"])
def test_a_vae_encoder_is_as_exact_as_diffusers(batch, backward):
    """The encoder above against Diffusers' own `Encoder` at its geometry
    (tools/vae_encoder_reference.py's weights), the moments, and the gradients
    of the image and every parameter, on whichever backend runs the test, on par
    with Diffusers' over drawn images and probes (check 1, the truth its float64
    twin's). The host-precision test holds the device to the host;
    this holds both to the published model. On the CPU the ratios are 1.62
    (moments) and 1.60 (gradients) at a batch of one, where XLA convolves
    another way, and 0.99 and 1.01 at four."""
    import ml_dtypes
    import torch
    from diffusers import AutoencoderKL

    from _dew_torch.precision import float64_twin, widened as widened_torch
    from tools.vae_encoder_reference import CONFIG, SIZE, walk

    with np.load(VAE_ENCODER) as loaded:
        arrays = dict(loaded)
    names = [key.removeprefix("param.") for key in arrays if key.startswith("param.")]
    source = {name: arrays[f"param.{name}"].view(ml_dtypes.bfloat16).astype(np.float32) for name in names}
    params = jax.tree.map(jnp.asarray,
                          vae_tree({f"encoder.{name}": value for name, value in source.items()})["encoder"])
    model = FlaxEncoder(out_channels=4, block_out_channels=(32, 64), layers_per_block=1, norm_num_groups=8)
    encoder = AutoencoderKL.from_config(CONFIG).encoder.eval()
    encoder.load_state_dict({name: torch.from_numpy(value) for name, value in source.items()})
    wide = float64_twin(encoder, lambda: AutoencoderKL.from_config(CONFIG).encoder)
    shape = jax.eval_shape(model.apply, {"params": params}, jnp.zeros((batch, SIZE, SIZE, 3))).shape

    def draw(seed):
        rng = np.random.default_rng([67, batch, seed])
        return (rng.standard_normal((batch, 3, SIZE, SIZE)).astype(np.float32),
                rng.standard_normal((shape[0], shape[3], shape[1], shape[2])).astype(np.float32))

    def source_layout(tree, name: str):
        """A Dew gradient in Diffusers' layout: the one tensor translated alone names its place, and
        kernels transpose back."""
        [(path, _)] = jax.tree_util.tree_flatten_with_path(vae_tree(
            {f"encoder.{name}": np.zeros(source[name].shape, np.float32)})["encoder"])[0]
        value = tree
        for key in path:
            value = value[key.key]
        if path[-1].key == "kernel":
            return jnp.transpose(value, (3, 2, 0, 1)) if value.ndim == 4 else value.T
        return value

    def dew(image, probe):
        image, probe = jnp.moveaxis(image, 1, -1), jnp.moveaxis(probe, 1, -1)
        moments = model.apply({"params": params}, image)
        if not backward:
            return {"moments": jnp.moveaxis(moments, -1, 1)}
        grad_params, grad_image = jax.grad(lambda p, x: jnp.sum(model.apply({"params": p}, x) * probe),
                                           argnums=(0, 1))(params, image)
        return {"grad_image": jnp.moveaxis(grad_image, -1, 1),
                **{f"grad_param.{name}": source_layout(grad_params, name) for name in names}}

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
                    f"batch {batch} {'gradients' if backward else 'moments'}",
                    seeds=VAE_ENCODER_SEEDS[backward],
                    truth_fn=diffusers_walk(wide, torch.float64, widened_torch))


LINEARIZATION_SEEDS = 8
"""The strided convolutions' declared draws for each linearization, the device's run against the host's
(check 1), sized by `seeds_for` paired with the device's run on the CPU."""


def strided_convolution_linearizations_keep_host_precision(transform):
    """Random filters expose a tangent chain just as they expose the primal, on an accelerator against its
    host, in the models' GPU flow as `a_vae_encoder_keeps_the_host_reference_precision` is.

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


def open_the_gates(params, key, scale=0.5):
    """A DiT at init is adaLN-Zero gated with a zero output head, so its
    output barely depends on its input: adding 1.0 to a whole frame moves that
    frame's own prediction by 5e-7. A test of information flow has to open the
    gates and the head first, and only those. The head follows a LayerNorm,
    whose output sums to zero over features, so its kernel is set to random
    values; a constant kernel would cancel to nothing."""
    def open_(path, value):
        name = jax.tree_util.keystr(path)
        if "ada_proj" in name and "kernel" in name:
            return value + scale
        if "final_proj" in name and "kernel" in name:
            return scale * jax.random.normal(key, value.shape, value.dtype)
        return value
    return jax.tree_util.tree_map_with_path(open_, params)


GROUP_NORM_SEEDS = 32
"""The group norm's declared seeds for check 1 (`assert_as_exact`), sized by `seeds_for` on armada."""


def offset_draw(shape):
    """Check 1's draw for a norm over `shape`: activations a hundred from zero at a spread of one, where
    E[x^2] - E[x]^2 cancels in fp32, a scale and bias about the initial ones, and a cotangent."""
    def draw(seed):
        keys = jax.random.split(jax.random.key(seed), 4)
        return (np.asarray(jax.random.normal(keys[0], shape, jnp.float32) + 100.0),
                np.asarray(1.0 + 0.1 * jax.random.normal(keys[1], shape[-1:], jnp.float32)),
                np.asarray(0.1 * jax.random.normal(keys[2], shape[-1:], jnp.float32)),
                np.asarray(jax.random.normal(keys[3], shape, jnp.float32)))
    return draw


def normalized(module):
    """A norm `module`'s output and its gradients along a cotangent, of its input, scale and bias."""
    def apply(x, scale, bias):
        return module.apply({"params": {"scale": scale, "bias": bias}}, x)
    return with_gradients(apply)


OFFSET_GROUP_NORM_SEEDS = 64
"""The offset group norm's declared seeds for check 1 (`assert_as_exact`), sized by `seeds_for` on armada."""


OFFSET_LAYER_NORM_SEEDS = 64
"""The offset layer norm's declared seeds for check 1 (`assert_as_exact`), sized by `seeds_for` on armada
(cfbb134bf)."""


TOWER_NORM_SEEDS = 8
"""The tower norms' declared seeds for check 1 (`assert_as_exact`)."""

WIDTH = 64
"""The towers' width: RAE's encoders take a head of 64 (`HEAD_WIDTH`)."""


def _tower_layout(tower):
    """`tower`'s tiny layout (`ViTLayout`) of one layer `WIDTH` wide, as its module builds it; None for
    CLIP's text tower, whose block is `clip_layer`'s own."""
    from dew.nn.autoencoders.rae import RepresentationEncoder
    from dew.nn.vision.llama4 import Llama4Vision
    from dew.nn.vision.qwen35 import Qwen35Vision
    from dew.nn.vision.siglip import SiglipVision

    sizes = {"hidden_size": WIDTH, "intermediate_size": 2 * WIDTH, "num_heads": 2, "patch_size": 8}
    return {"clip text": lambda: None,
            "siglip": lambda: SiglipVision(num_layers=1, image_size=16, **sizes).layout(),
            "llama4": lambda: Llama4Vision(num_layers=1, image_size=16, **sizes).layout(),
            "qwen35": lambda: Qwen35Vision(depth=1, num_position_embeddings=4, **sizes).layout(),
            "rae": lambda: RepresentationEncoder("siglip2", width=WIDTH, layers=1, patch=8,
                                                 input_size=16).layout()}[tower]()


LAYER_NORM_SEEDS = 64
"""The layer norm's declared seeds for check 1 (`assert_as_exact`), sized by `seeds_for` on armada."""


MIXED_ROW_SEEDS = 64
"""The layer norm's declared seeds for check 1 over bf16 rows of mixed magnitudes, sized by `seeds_for` on
armada."""


SHARDED_LAYER_NORM_SEEDS = 32
"""The sharded layer norm's declared seeds for check 1, sized by `seeds_for` on armada."""


def test_every_production_layer_norm_is_dews_rematerialized_one():
    """The decoder block's exact-variance layer norm, the offset layer norm's core and Gemma 4 Unified's patch
    norm are Dew's `LayerNorm`, rematerialized saving nothing but its rows' shift, as every other is (ledger
    3010): each one's differentiated program checkpoints its normalization."""
    from dew.nn.backbones.decoder_block import decoder_norm
    from dew.nn.norms import OffsetLayerNorm
    from dew.nn.vision.gemma4_unified import Gemma4UnifiedVision

    def checkpoints(module: nn.Module, x: jax.Array) -> bool:
        variables = module.init(jax.random.key(0), x)
        traced = jax.make_jaxpr(jax.grad(lambda v: jnp.sum(module.apply(v, x) ** 2)))(variables)
        return "checkpoint" in str(traced) or "remat" in str(traced)

    x = jnp.ones((2, 8), jnp.float32)
    built = decoder_norm("layer", epsilon=1e-5, bias=True, scale_offset=False, scale_after_cast=False,
                         dtype=jnp.float32)
    assert checkpoints(built(name="norm"), x)
    assert checkpoints(OffsetLayerNorm(), x)
    patches = Gemma4UnifiedVision().build()
    assert patches.norm is not None and isinstance(patches.norm(), LayerNorm)


def test_a_group_norm_narrower_than_its_input_normalizes_at_its_own_width(rng):
    """A float64 input under a float32 group norm is normalized at the module's width, statistics and
    affine result alike, as flax's GroupNorm of that dtype normalizes it (row 3465): its output is, bit
    for bit, the module's over the input rounded to its width, the activation reading that result."""
    with jax.enable_x64(new_val=True):
        x = jax.random.normal(rng, (2, 4, 4, 16), jnp.float64) * 3 + 1
        ours = GroupNorm(4, activation=nn.swish, dtype=jnp.float32)
        params = ours.init(rng, x)
        output = jnp.asarray(ours.apply(params, x))
        assert output.dtype == jnp.float32
        narrowed = ours.apply(params, x.astype(jnp.float32))
        np.testing.assert_array_equal(np.asarray(output), np.asarray(narrowed))


def test_a_layer_norms_variance_is_its_centered_mean_square():
    """A layer's variance is its centered mean square, as torch's LayerNorm takes it (`dew.nn.norms.
    LayerNorm`): over activations a hundred from zero at a spread of one, where E[x^2] - E[x]^2 cancels in
    fp32, the forward and the gradients of the input, scale and bias along a drawn cotangent are on par
    (check 1) with torch's float32 LayerNorm from flax's in float64 (row 5907)."""
    import torch

    shape = (2, 6, 16)

    def torch_s(x, scale, bias):
        return torch.nn.functional.layer_norm(x, shape[-1:], scale, bias, eps=1e-5)

    assert_as_exact(normalized(LayerNorm(epsilon=1e-5)), torch_with_gradients(torch_s), offset_draw(shape),
                    "offset layer norm", seeds=OFFSET_LAYER_NORM_SEEDS,
                    truth_fn=normalized(nn.LayerNorm(epsilon=1e-5, dtype=jnp.float64)))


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

    assert_as_exact(image(hilbert), image(raster), draw, "a Hilbert UViT's image", seeds=UVIT_SEEDS,
                    truth_fn=truth)
