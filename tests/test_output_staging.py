"""How a consumer stages an output tile through shared memory in chunks
(`dew.nn.kernels.templates.stores.output_staging`)."""

import jax.numpy as jnp

from dew.nn.kernels.templates import stores

NVFP4 = (stores.Output((64, 256), jnp.uint8, 2), stores.Output((64, 256), jnp.float8_e4m3fn, 16))
"""A 64-row share of a 256-column NVFP4 tile's codes (two to a byte) and scales (one a 16-column block)."""


