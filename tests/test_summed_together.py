"""Groups of products summed together (`Issuer.summed_together`): every group issued before any is read,
a warpgroup MMA's each read as its own groups complete, the later ones running on, what each is read into
(`then`) made there (row 10734)."""
import jax
import jax.numpy as jnp
from jax.experimental.pallas import mosaic_gpu as plgpu

TILE = 64

INTERPRETED = plgpu.InterpretGPUParams()


def _operands():
    keys = jax.random.split(jax.random.key(10734), 4)
    return [jax.random.randint(key, (TILE, TILE), -3, 4).astype(jnp.bfloat16) for key in keys]


