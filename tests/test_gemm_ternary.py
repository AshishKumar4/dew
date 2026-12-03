"""Check-1 accuracy, stage decode, BitNet b1.58 activation quantization + STE, sm80/sm90 compilation, and
TF32 grouped/dense Mosaic GEMM tests (`gemm.ternary_weight_product`, `formats.TernaryWeights`, rows 1464,
3428)."""

from __future__ import annotations

import contextlib
import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from dew.nn.kernels import formats, gemm


@pytest.mark.parametrize("grouped", [False, True], ids=["dense", "grouped"])
@pytest.mark.parametrize("mesh_kind", ["explicit", "explicit outside its context", "checked map"])
@pytest.mark.mesh(devices=2)
def test_reverse_mode_over_a_packed_pullback_takes_its_scales_gradient_placed_as_it(mesh_kind, grouped):
    """Reverse mode over a ternary rows' pullback in its scale (the gradient of the pulled-back rows' sum),
    its rows and their cotangent split over two devices (an Explicit axis's placement, or a checked
    `shard_map`'s varying rows), its scale every device's (one, or a bank's one a group, `[2, 1, 1]`, read
    at each row): the scale's gradient is the unsplit one's, typed and placed as the scale (train 1409's
    review: the transpose's adjoint kept the rows' variation and placement, which JAX refused for the
    replicated scale)."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    rng = np.random.default_rng(14093)
    shape = (2, 256, 64) if grouped else (256, 64)
    codes = jnp.asarray(rng.integers(-1, 2, shape), jnp.float32)
    cotangent = jnp.asarray(rng.integers(-3, 4, (16, 64)), jnp.float32)
    scale = jnp.full((2, 1, 1) if grouped else (), 0.5, jnp.float32)
    sizes = jnp.asarray([8, 8], jnp.int32) if grouped else None

    def summed(rows, cotangent, scale, sizes):
        weights = dataclasses.replace(formats.TernaryWeights.of(codes, scale=jnp.ones_like(scale)),
                                      scale=scale)
        _, pull = jax.vjp(lambda x: gemm.ternary_weight_product(x, weights, sizes, quantize_activations=False,
                                                                out_dtype=jnp.float32), rows)
        return jnp.sum(pull(cotangent)[0])

    rows = jnp.zeros((16, 256), jnp.float32)
    plain = jax.grad(summed, argnums=2)(rows, cotangent, scale, sizes)
    axis_type = AxisType.Explicit if mesh_kind.startswith("explicit") else AxisType.Auto
    mesh = jax.make_mesh((2,), ("data",), axis_types=(axis_type,), devices=jax.devices()[:2])
    if mesh_kind.startswith("explicit"):
        # Jitted under its mesh's context, or outside it, the placed arguments' types carrying it alone (row
        # 13986: the exact rescue's sums placed as their products are).
        split = NamedSharding(mesh, PartitionSpec("data"))
        context = jax.set_mesh(mesh) if mesh_kind == "explicit" else contextlib.nullcontext()
        with context:
            grad = jax.jit(jax.grad(summed, argnums=2))(jax.device_put(rows, split),
                                                        jax.device_put(cotangent, split), scale, sizes)
    else:
        # Each device's rows' sum differentiated in the scale every device holds: its gradient summed over
        # the devices, as the scale's own transpose sums it; a bank's each device's own groups' sizes (its
        # eight rows the first expert's, then the second's).
        local = jnp.asarray([[8, 0], [0, 8]], jnp.int32) if grouped else jnp.zeros((2, 0), jnp.int32)

        def each_device(rows, cotangent, scale, local):
            return jax.grad(summed, argnums=2)(rows, cotangent, scale, local[0] if grouped else None)

        specs = (PartitionSpec("data"), PartitionSpec("data"), PartitionSpec(), PartitionSpec("data"))
        grad = jax.jit(jax.shard_map(each_device, mesh=mesh, in_specs=specs, out_specs=PartitionSpec(),
                                     check_vma=True))(rows, cotangent, scale, local)
    np.testing.assert_array_equal(np.asarray(grad), np.asarray(plain))
