"""Process mutation witnesses: conditioning, sampling and raw model arithmetic."""


import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import linen as nn

from dew.diffusion.process import Process, aligned_conditions
from dew.diffusion.schedules import FlowMatchingScheduler
from dew.diffusion.transforms import EpsilonPredictionTransform
from dew.nn.inputs import DenoisingCondition


class Conditioned(nn.Module):
    @nn.compact
    def __call__(self, x, time, conditioning):
        caption = jnp.mean(conditioning.context, axis=(1, 2))[:, None]
        return 2 * x + caption + conditioning.guidance[:, None] + time[:, None] / 1000


@pytest.mark.parametrize("given_record,null_record", [(True, False), (False, True)])
def test_mismatched_record_kinds_are_refused_on_either_side(given_record, null_record):
    array = jnp.zeros((1, 2, 3))
    record = DenoisingCondition(array)
    with pytest.raises(ValueError):
        aligned_conditions({"conditioning": record if given_record else array},
                           {"conditioning": record if null_record else array})


def test_guided_raw_batch_preserves_caption_axes_and_per_row_guidance():
    with jax.enable_x64():
        process = Process(FlowMatchingScheduler(), EpsilonPredictionTransform())
        context = jnp.broadcast_to(jnp.array([1., 2.])[:, None, None], (2, 3, 4))
        given = DenoisingCondition(context, guidance=jnp.array([2., 4.]))
        null = DenoisingCondition(jnp.full((1, 3, 4), -3.), guidance=jnp.array([-9.]))
        denoiser = process.denoiser(Conditioned(), {}, {"conditioning": given}, {"conditioning": null})
        x = jnp.array([[1., 2., 3.], [4., 5., 6.]], jnp.float64)
        t = jnp.array([.25, .5])
        conditional, unconditional = denoiser.raw_both(x, t)
        common = 2 * np.asarray(x) + np.float64([2., 4.])[:, None] + np.float64([.25, .5])[:, None]
        np.testing.assert_array_equal(conditional, common + np.float64([1., 2.])[:, None])
        np.testing.assert_array_equal(unconditional, common - 3)
