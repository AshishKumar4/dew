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
from fla_gdn_support import KernelCase
from kernel_compile import compile_mosaic_kernels

from dew.nn.kernels import formats, gemm, generation


def test_swapped_register_decode_holds_for_ternary_at_skinny_rows():
    """Skinny decode products (`M=13`) for `TernaryWeights` decode directly into `wgmma` register operand A
    (`packed_rows=True`, zero SMEM staging), matching the decoded fp32 dot bitwise under forced `mosaic`,
    rejecting `splits=2`, and compiling spill-free on sm90 (row 5387)."""
    from dew.nn.kernels import tuning
    from dew.nn.kernels.templates.gemm import ternary, tiling

    rng = np.random.default_rng(5387)
    x = jnp.asarray(rng.integers(-3, 4, size=(13, 256)), jnp.bfloat16)
    w_raw = jnp.asarray(rng.integers(-2, 3, size=(256, 128)), jnp.float32)
    with generation.assumed("sm90"):
        sm90 = generation.gpu_target("sm90")
        tern_w = formats.TernaryWeights.of(w_raw, scale=0.5)
        swapped_t = tiling.Tiles(128, 64, 256, 3, 1, warpgroups=2, family="wgmma.fed", swapped=True)
        with (generation.chosen(grouped_matmul="mosaic"),
              tuning.pinned({ternary.MosaicTernaryPackedGmm: swapped_t})):
            got_t = gemm.ternary_weight_product(x, tern_w, quantize_activations=False,
                                                out_dtype=jnp.float32, interpret_on_cpu=True)
        want_t = jax.lax.dot(x.astype(jnp.float32), tern_w.decoded(jnp.float32),
                             preferred_element_type=jnp.float32)
        np.testing.assert_array_equal(np.asarray(got_t), np.asarray(want_t))
        t_launch = ternary.MosaicTernaryPackedGmm()
        ba_t = t_launch.bind(
            jax.ShapeDtypeStruct((16, 4096), jnp.bfloat16),
            jax.tree.map(lambda a: jax.ShapeDtypeStruct(np.shape(a), np.asarray(a).dtype),
                         formats.TernaryWeights.of(np.ones((1, 4096, 128), np.float32))),
            jax.ShapeDtypeStruct((1,), jnp.int32), (), (), None, None, None, out_dtype="float32",
            trans_rhs=False, interpret=False, dense=True, exact_sums=False)
        assert not t_launch.legal(ba_t, dataclasses.replace(swapped_t, splits=2), sm90)
        derived_t = t_launch.derived(ba_t, sm90)
        assert derived_t is None or derived_t.splits == 1, derived_t
        if generation.compile_only_gpus("sm90"):
            x_s = jax.ShapeDtypeStruct((13, 256), jnp.bfloat16)
            t_spec = jax.tree.map(lambda a: jax.ShapeDtypeStruct(np.shape(a), np.asarray(a).dtype), tern_w)

            def c_tern(a, w):
                with generation.chosen(grouped_matmul="mosaic"), tuning.pinned(
                        {ternary.MosaicTernaryPackedGmm: swapped_t}):
                    return gemm.ternary_weight_product(a, w, quantize_activations=False,
                                                       out_dtype=jnp.bfloat16)

            records = compile_mosaic_kernels(
                [KernelCase("swapped_ternary_sm90", lambda: (c_tern, (x_s, t_spec)))], "sm90")
            for rec in records:
                assert not rec.get("error"), rec
                assert rec["kernels"], rec
                assert all(k.get("spilled") == 0 for k in rec["kernels"]), rec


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
