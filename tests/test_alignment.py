"""REPA and iREPA against their official code (`tools/repa_reference.py`),
and the alignment inside the diffusion objective."""

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from diffusion_support import TanhLayer
from flax import linen as nn
from reference_error import assert_as_exact_over_orders, distance

from dew.diffusion import presets
from dew.inputs import Field, InputSpec
from dew.nn.backbones import SimpleDiT
from dew.nn.scan_orders import patchify
from dew.objectives.base import Step
from dew.objectives.diffusion import Alignment, DiffusionObjective
from dew.objectives.diffusion.alignment import ALIGNMENT, REPRESENTATION
from dew.sampling import Euler

CASES = np.load(Path(__file__).resolve().parent / "fixtures" / "repa" / "losses.npz")


def projector(kind: str) -> dict:
    prefix = f"{kind}."
    tree: dict = {}
    for key in CASES.files:
        if key.startswith(prefix):
            module, leaf = key[len(prefix):].split(".")
            tree.setdefault(module, {})[leaf] = jnp.asarray(CASES[key], jnp.float32)
    return {"params": tree}


# A float32 mean of 32 cosines, each a few roundings of an O(1) value: its
# error is a small multiple of 2^-24, so 1e-6 separates rounding from any
# difference in what is computed (a wrong normalization or projection moves
# the loss by more than 1e-3 here).


class Patches(nn.Module):
    """A frozen encoder of 4-pixel patches, one token per DiT patch."""

    @nn.compact
    def __call__(self, pixels):
        return nn.Conv(5, (4, 4), strides=(4, 4))(pixels)


def aligned(kind: str = "mlp"):
    model = SimpleDiT(patch_size=4, emb_features=16, num_layers=2, num_heads=2, mlp_ratio=1)
    encoder = Patches()
    variables = encoder.init(jax.random.PRNGKey(9), jnp.zeros((1, 8, 8, 3)))
    alignment = Alignment("dit_block_0", encoder=encoder, weight=0.5, projector=kind, width=8,
                          spatial_norm=0.6 if kind == "conv" else None, resolution=None)
    return DiffusionObjective(model, presets.Flow()(), InputSpec(Field("image", (8, 8, 3))),
                              guidance=None, solver=Euler(), steps=2, alignment=alignment,
                              variables={REPRESENTATION: variables})


COMPOSED = np.load(Path(__file__).resolve().parent / "fixtures" / "repa" / "composed.npz")


class Network(nn.Module):
    """`tools/repa_reference.py`'s stand-in model at Dew's model time (t times
    1000): patch tokens plus the time, the aligned `block`, a head."""

    patch: int
    width: int

    @nn.compact
    def __call__(self, x, time, train=False):
        b, side, _, c = x.shape
        tokens = patchify(x, self.patch)
        hidden = (tokens @ self.param("embed", nn.initializers.zeros, (tokens.shape[-1], self.width))
                  + (time / 1000).reshape(-1, 1, 1)
                  * self.param("time", nn.initializers.zeros, (self.width,)))
        block = TanhLayer(name="block")(hidden)
        out = block @ self.param("head", nn.initializers.zeros, (self.width, tokens.shape[-1]))
        grid = out.reshape(b, side // self.patch, side // self.patch, self.patch, self.patch, c)
        return grid.transpose(0, 1, 3, 2, 4, 5).reshape(b, side, side, c)


class Projected(nn.Module):
    """The stand-in encoder: a projection of the preprocessed pixels' patches."""

    patch: int

    @nn.compact
    def __call__(self, pixels):
        tokens = patchify(pixels, self.patch)
        return tokens @ self.param("encoder", nn.initializers.zeros, (tokens.shape[-1], 6))


def test_repa_trains_on_repas_composed_loss_and_its_gradient():
    """REPA's whole loss as its train.py takes it, `loss_mean +
    proj_loss_mean * proj_coeff` over `SILoss` (linear path, v prediction,
    uniform times) with `build_mlp`'s projector and the encoder's input
    from `preprocess_raw_image`, run as published on a stand-in network and
    encoder (`tools/repa_reference.py`), on the times and noise
    `DiffusionObjective.loss` draws: Dew's loss is half of it, as Dew's L2
    halves the denoising error, and its gradient in every weight, the
    model's up to and past the aligned block and the projector's, is half
    of REPA's, held to its float64 run by the K-order rule: over ORDERS
    orders of the stand-in's hidden units, an exact symmetry, against REPA's
    fp32 runs over the same orders. One run against one is a coin flip on
    the time weight's gradient, a sum over every token: Dew's runs spread
    from 0.65 to 1.87 times REPA's identity run, and with XLA capped to AVX
    the identity run reached 2.23."""
    from dew.diffusion import FlowMatchingScheduler, FlowMatchPredictionTransform, Process

    settings = json.loads(str(COMPOSED["settings"]))
    patch, width = settings["patch"], settings["width"]
    encoder = Projected(patch)
    alignment = Alignment("block", encoder=encoder, weight=settings["proj_coeff"],
                          width=settings["projector"], resolution=None)
    process = Process(FlowMatchingScheduler(density="uniform"), FlowMatchPredictionTransform())
    pixels = COMPOSED["pixels"]
    objective = DiffusionObjective(Network(patch, width), process,
                                   InputSpec(Field("image", pixels.shape[1:])), guidance=None, solver=Euler(),
                                   steps=2, alignment=alignment, unconditional_prob=0.0, ema_decay=None,
                                   variables={REPRESENTATION: {"params": {
                                       "encoder": jnp.asarray(COMPOSED["encoder"])}}})
    variables = objective.init(jax.random.PRNGKey(0))
    projector = {name: {leaf: jnp.asarray(COMPOSED[f"projector/{name}/{leaf}"], jnp.float32)
                        for leaf in ("kernel", "bias")} for name in ("Dense_0", "Dense_1", "Dense_2")}
    params = {"embed": COMPOSED["weights/embed"], "time": COMPOSED["weights/time"],
              "head": COMPOSED["weights/head"], "block": {"kernel": COMPOSED["weights/block"]},
              ALIGNMENT: projector}
    params = jax.tree.map(lambda leaf: jnp.asarray(leaf, jnp.float32), params)
    # The step reads REPA's own times and noise (`Step.tape`).
    step = Step(step=jnp.asarray(0), key=jax.random.key(settings["key"]), ema=None,
                tape={"times": COMPOSED["times"], "noise": COMPOSED["noise"]})

    def loss(params):
        return objective.scalar_loss({**variables, "params": params}, {"image": pixels}, step)[0]

    value = loss(params)
    np.testing.assert_allclose(2 * float(value), float(COMPOSED["loss_f64"]), rtol=2e-6)
    gradient = jax.jit(jax.grad(loss))
    distances = {}
    projector = params[ALIGNMENT]
    for order in COMPOSED["orders"].astype(np.intp):
        back = np.argsort(order)
        first = {**projector["Dense_0"], "kernel": projector["Dense_0"]["kernel"][order]}
        moved = {**params, "embed": params["embed"][:, order], "time": params["time"][order],
                 "head": params["head"][order],
                 "block": {"kernel": params["block"]["kernel"][np.ix_(order, order)]},
                 ALIGNMENT: {**projector, "Dense_0": first}}
        got = jax.tree.map(lambda leaf: 2 * np.asarray(leaf), gradient(moved))
        found = {"grad/embed": got["embed"][:, back], "grad/time": got["time"][back],
                 "grad/head": got["head"][back], "grad/block": got["block"]["kernel"][np.ix_(back, back)]}
        for name in ("Dense_0", "Dense_1", "Dense_2"):
            kernel = got[ALIGNMENT][name]["kernel"]
            found[f"grad/projector/{name}/kernel"] = kernel[back] if name == "Dense_0" else kernel
            found[f"grad/projector/{name}/bias"] = got[ALIGNMENT][name]["bias"]
        for key, leaf in found.items():
            distances.setdefault(key, []).append(distance(leaf, COMPOSED[f"{key}_f64"]))
    recorded = {name.removeprefix("orders/") for name in COMPOSED.files if name.startswith("orders/")}
    assert set(distances) == recorded
    for key, mine in distances.items():
        assert_as_exact_over_orders(mine, COMPOSED[f"orders/{key}"], key)


class Unchanged(nn.Module):
    """An encoder whose features are the pixels it is handed."""

    @nn.compact
    def __call__(self, pixels):
        return pixels


def dew(dtype, inputs) -> dict:
    """The alignment's targets at `dtype`, read through `Unchanged` at 224 pixels: the preprocessed pixels
    as REPA's features (`dinov2`), and their iREPA spatial z-score at gamma 0.6 (`zscore`)."""
    from dew.inputs import unit_range

    images = unit_range(jnp.asarray(inputs["pixels"]).astype(dtype))
    return {name: Alignment("block", encoder=Unchanged(), resolution=224, spatial_norm=norm).targets(
        {}, images) for name, norm in (("dinov2", None), ("zscore", 0.6))}


def test_a_layer_the_model_lacks_is_refused():
    objective = aligned()
    alignment = Alignment("dit_block_9", encoder=objective.alignment.encoder, resolution=None)
    with pytest.raises(ValueError):
        DiffusionObjective(objective.model, objective.process, objective.inputs, guidance=None,
                           solver=Euler(), steps=2, alignment=alignment,
                           variables={REPRESENTATION: objective.representation}).init(jax.random.PRNGKey(0))
