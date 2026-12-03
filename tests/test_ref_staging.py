"""A shared-memory ref's staging as a kernel body reads it while it traces (`swizzling.staging_of`): the
transforms its allocation staged it at, whether the ref states them itself (JAX 0.12.0's `get_ref_aval`) or
states none (JAX 0.12.1's, which hands a body its logical ref and keeps the staging a `run_scoped`
equation's parameter), through either allocation Dew makes (`swizzling.run_scoped`, a kernel's scratch
through `launches.kernel`'s `_scratch_noted`)."""
import jax
import jax.numpy as jnp
import pytest
from jax._src import core as jax_core
from jax._src.pallas.mosaic_gpu import core as plgpu_core
from jax._src.state import types as state_types
from jax.experimental.pallas import mosaic_gpu as plgpu

from dew.nn.kernels.templates import rings, swizzling

_ROW = jax.ShapeDtypeStruct((128,), jnp.float32)


def _logical(self):
    """JAX 0.12.1's `GPUMemoryRef.get_ref_aval`: the logical ref alone, none of its staging its own."""
    aval = jax_core.ShapedArray(self.shape, self.dtype)
    return state_types.AbstractRef(aval, memory_space=self.memory_space)


def _states_staging() -> bool:
    """Whether the installed JAX hands a body a staged ref stating its staging itself (0.12.0's)."""
    tile = swizzling.staged((8, 32), jnp.bfloat16, 64)
    return isinstance(tile.get_ref_aval(), state_types.TransformedRef)


@pytest.mark.parametrize("logical", [False, True], ids=["installed JAX", "logical ref"])
def test_a_rings_split_piece_copies_as_its_barrier_counts_or_refuses(monkeypatch, logical):
    """A piece of three rows copied into a ring slot of 64 x 64 bf16 staged at 64 bytes (`rings.Ring.parts`),
    whose rows are no whole tile: where the ref states its staging (the installed JAX's, where it does), a
    copy for each row's tile, as many as its load barrier counts (`piece_copies`); where it states none
    (JAX 0.12.1's), which gives no physical view to address, refused, where it was copied whole, one
    arrival of the six its barrier counts."""
    if logical:
        monkeypatch.setattr(plgpu_core.GPUMemoryRef, "get_ref_aval", _logical)
    slots = swizzling.staged((2, 64, 64), jnp.bfloat16, 64)
    copies = []

    def body(piece, out):
        def scoped(smem):
            # Its barriers no part of its copies: the slots stand in for them.
            copies.extend(rings.Ring(smem, smem, smem).parts(0, 0, piece))

        swizzling.run_scoped(scoped, slots)
        out[...] = jnp.zeros(out.shape, out.dtype)

    launch = plgpu.kernel(body, out_type=_ROW)
    piece = jax.ShapeDtypeStruct((3, 64), jnp.bfloat16)
    if logical or not _states_staging():
        with pytest.raises(NotImplementedError):
            jax.make_jaxpr(launch)(piece)
        return
    jax.make_jaxpr(launch)(piece)
    assert len(copies) == rings.piece_copies((64, 64), jnp.bfloat16, 64, 3) == 6
