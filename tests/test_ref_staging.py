"""A shared-memory ref's staging as a kernel body reads it while it traces (`swizzling.staging_of`): the
transforms its allocation staged it at, whether the ref states them itself (JAX 0.12.0's `get_ref_aval`) or
states none (JAX 0.12.1's, which hands a body its logical ref and keeps the staging a `run_scoped`
equation's parameter), through either allocation Dew makes (`swizzling.run_scoped`, a kernel's scratch
through `launches.kernel`'s `_scratch_noted`)."""
import jax
import jax.numpy as jnp

_ROW = jax.ShapeDtypeStruct((128,), jnp.float32)


