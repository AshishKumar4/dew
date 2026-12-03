"""EDM's and EDM2's training losses against NVlabs' own.

tests/fixtures/edm_loss/seeds.npz holds, over seeds, NVlabs/edm's `EDMLoss` through
`EDMPrecond` and NVlabs/edm2's `EDM2Loss` through `Precond` with its logvar
head (tools/edm_loss_reference.py), each run on the same images, the same
standard normal behind every training sigma and the same noise, around an
affine stand-in network. Dew's EDM process meets them piece by piece, as
`DiffusionObjective.loss` composes the pieces (its own tests hold that
composition): the training time is the standard normal draw and its sigma
`schedule.sigmas(t)`, the forward process, the preconditioned read-out, the
model time the network and the uncertainty head are conditioned on, the
lambda weight and the learned-uncertainty term. Dew's L2 is half of NVlabs'
squared error, so twice Dew's per-element loss is theirs. The per-element
values, the gradient of their mean in the network's output (the backward
through the read-out, weight and uncertainty; the stand-in's own weights
take linear maps of it) and in the uncertainty head's weight are held on
par with NVlabs' own by check 1, over the seeds the recording holds
(tests/fixtures/edm_loss/seeds.npz, each seed's inputs drawn again here).
"""

import jax
import jax.numpy as jnp
import numpy as np
import optax

from dew.diffusion.presets import EDM
from dew.diffusion.schedules import expand
from dew.diffusion.transforms import broadcast_rates
from dew.nn.mp import MP_KERNEL, Uncertainty


def nhwc(array):
    return jnp.asarray(np.transpose(array, (0, 2, 3, 1)))


def per_element(process, inputs, weights, uncertainty=None, offset=0.0):
    """Twice Dew's per-element loss on a draw's inputs, NCHW like NVlabs', with `offset` added to the
    network's output."""
    schedule, prediction = process.schedule, process.prediction
    images, noise = nhwc(inputs["images"]), nhwc(inputs["noise"])
    t = jnp.asarray(inputs["normals"])
    rates = broadcast_rates(schedule, t, images)
    noisy, c_in, target = prediction.forward_diffusion(images, noise, rates)
    time = schedule.model_time(t)
    raw = weights["a"] * (noisy * c_in) + weights["b"] * expand(time, noisy) + weights["c"] + offset
    loss = optax.l2_loss(prediction.pred_transform(noisy, raw, rates, t), target)
    loss = loss * expand(process.weight(t), loss)
    if uncertainty is not None:
        logvar = expand(uncertainty.apply(weights["head"], time), loss)
        loss = loss * jnp.exp(-logvar) + logvar / 2
    return jnp.transpose(2 * loss, (0, 3, 1, 2))


def edm_loss(inputs):
    """Dew's pixel loss on a draw: its per-element loss and the gradient of its mean in F."""
    process = EDM(regime="pixel")()
    weights = {name: jnp.asarray(inputs[name]) for name in ("a", "b", "c")}
    output = jax.grad(lambda offset: jnp.mean(per_element(process, inputs, weights, offset=offset)))(
        jnp.zeros(nhwc(inputs["images"]).shape))
    return {"loss": per_element(process, inputs, weights),
            "grad/network_output": jnp.transpose(output, (0, 3, 1, 2))}


def edm2_loss(inputs):
    """Dew's latent loss with learned uncertainty on a draw, its gradient in F and in the head."""
    process = EDM(regime="latent")()
    head = Uncertainty(channels=inputs["logvar/freqs"].shape[0])
    weights = {**{name: jnp.asarray(inputs[name]) for name in ("a", "b", "c")}, "head": {
        "params": {"linear": {MP_KERNEL: jnp.asarray(inputs["logvar/weight"]).T}},
        "constants": {"fourier": {"frequencies": jnp.asarray(inputs["logvar/freqs"]),
                                  "phases": jnp.asarray(inputs["logvar/phases"])}}}}

    def mean(weights, offset):
        return jnp.mean(per_element(process, inputs, weights, head, offset))

    gradient, output = jax.grad(mean, argnums=(0, 1))(weights, jnp.zeros(nhwc(inputs["images"]).shape))
    return {"loss": per_element(process, inputs, weights, head),
            "grad/network_output": jnp.transpose(output, (0, 3, 1, 2)),
            "grad/logvar_weight": gradient["head"]["params"]["linear"][MP_KERNEL].T}


