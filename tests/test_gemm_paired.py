"""`gemm.gemm`'s `paired` (two same-shape matrices times the same rows in one launch): its check 1
against the two products combined; the hooked cases it shares are test_gemm_template's."""


import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import generations
from map_judge import marked_seeds
from reference_error import assert_as_exact, with_gradients
from test_gemm_template import SEEDS, _rounded_through

from dew.nn.kernels import gemm, generation, xla_products
from dew.nn.kernels.hooks import Hook


@pytest.mark.parametrize("generation_name", generations("sm80", "sm90"))
def test_a_paired_products_epilogue_reads_its_fp32_accumulators_in_every_mode(generation_name):
    """`gemm.gemm`'s paired epilogue, whole on warpgroup MMA or apart on mma.sync: derivatives of one
    function, the composed program's (check 1)."""
    rows, depth, width = 136, 128, 256
    sizes = jnp.asarray([70, 66], jnp.int32)

    def draw(seed):
        rng = np.random.default_rng(seed)
        return (jnp.asarray(rng.normal(size=(rows, depth)), jnp.float32),
                *(jnp.asarray(rng.normal(size=(2, depth, width)) / 8, jnp.float32) for _ in range(2)),
                jnp.asarray(rng.normal(size=(rows, width)), jnp.float32))

    def dew(x, gate, up):
        return gemm.gemm(x, gate, sizes, paired=up, epilogue=Hook(lambda g, u: g * u), compute=jnp.bfloat16,
                             out_dtype=jnp.float32, precision="default", interpret_on_cpu=True)

    def plain(x, gate, up, dtype=jnp.bfloat16):
        g, u = (xla_products.portable_projection(x, matrix, sizes, dtype, "default",
                                                   out_dtype=jnp.promote_types(dtype, jnp.float32))
                for matrix in (gate, up))
        return g * u

    def tangent(f):
        """`f`'s forward-mode tangent along the drawn direction (the cotangent's draw, the rows')."""
        return lambda x, gate, up, direction: jax.jvp(f, (x, gate, up),
                                                      (direction[:, :depth], gate, up))[1]

    def truth(x, gate, up):
        # The law's operands rounded to the compute dtype, everything after them exact.
        return plain(*(_rounded_through(array, jnp.bfloat16) for array in (x, gate, up)), dtype=jnp.float64)

    with generation.assumed(generation_name):
        assert_as_exact(with_gradients(dew), jax.jit(with_gradients(plain)), draw,
                        f"paired epilogue's gradients ({generation_name})", seeds=SEEDS,
                        truth_fn=with_gradients(truth))
        assert_as_exact(tangent(dew), jax.jit(tangent(plain)), draw,
                        f"paired epilogue's tangent ({generation_name})", seeds=SEEDS,
                        truth_fn=tangent(truth))


WIDTHS = (512, 128, 128)
"""A query's, a key's and a value's widths: matrices side by side, the first several column tiles."""


def _side_by_side_draw(dense: bool, depth: int, sizes: tuple):
    """A draw of bf16 rows, matrices of `WIDTHS` (one group where `dense`), and fp32 cotangents."""
    groups = 1 if dense else len(sizes)
    rows = sum(sizes)

    def draw(seed):
        keys = jax.random.split(jax.random.key(seed), 2 + 2 * len(WIDTHS))
        matrices = tuple((jax.random.normal(key, (groups, depth, width)) / np.sqrt(depth)).astype(
            jnp.bfloat16) for key, width in zip(keys[2:2 + len(WIDTHS)], WIDTHS, strict=True))
        cotangents = tuple(jax.random.normal(key, (rows, width), jnp.float32)
                           for key, width in zip(keys[2 + len(WIDTHS):], WIDTHS, strict=True))
        return jax.random.normal(keys[0], (rows, depth)).astype(jnp.bfloat16), matrices, cotangents

    return draw


def _apart(rows, matrices, sizes: tuple, dense: bool):
    """Each matrix's product with its group's rows in XLA (`[groups, depth, width]` matrices), fp32 out of
    16-bit products, float64 out of float64's."""
    out = jnp.promote_types(rows.dtype, jnp.float32)
    if dense:
        return tuple(jnp.dot(rows, matrix[0], preferred_element_type=out) for matrix in matrices)
    hot = jax.nn.one_hot(np.repeat(np.arange(len(sizes)), sizes), len(sizes), dtype=out)
    return tuple(jnp.einsum("rg,rk,gkn->rn", hot, rows.astype(out), matrix.astype(out))
                 for matrix in matrices)


@pytest.mark.check1_shards(seeds=8, per_task=4)
@pytest.mark.parametrize("dense", [True, False], ids=["dense", "grouped"])
def test_projections_side_by_side_are_on_par_with_their_gradients(dense, request):
    """`gemm.gemm` with `beside` (row 6794): depth 200, which no step divides, pads each matrix; the
    rows' gradient chains the three cotangents' products in one accumulator.
    Draws run in map tasks of 4: the grouped template's in one ran past the group target (row 12637)."""
    sizes = (200,) if dense else (70, 0, 130)
    group_sizes = None if dense else jnp.asarray(sizes, jnp.int32)
    draw = _side_by_side_draw(dense, 200, sizes)

    def together(rows, matrices):
        first, *beside = (matrix[0] for matrix in matrices) if dense else matrices
        return gemm.gemm(rows, first, group_sizes, beside=tuple(beside), out_dtype=jnp.float32)

    def through(rows, matrices, cotangents):
        with generation.chosen(grouped_matmul="xla"):
            return with_gradients(together)(rows, matrices, cotangents)

    def apart(rows, matrices, cotangents):
        return with_gradients(lambda rows, matrices: _apart(rows, matrices, sizes, dense))(rows, matrices,
                                                                                            cotangents)

    assert_as_exact(jax.jit(through), jax.jit(apart), draw, "projections side by side",
                    seeds=marked_seeds(request))


def test_a_vmapped_grouped_pairs_kernel_gradients_take_each_batches_own_groups():
    """`gemm_route.kernel_gradients_beside`: the group sizes an operand beside the cotangents, never a
    constant a batching rule lifts (sizes per batch, as a pipeline stage's)."""
    draw = np.random.default_rng(1959)
    x = jnp.asarray(draw.integers(-2, 3, (3, 16, 8)), jnp.float32)
    gate, up = (jnp.asarray(draw.integers(-2, 3, (3, 2, 8, 4)), jnp.float32) for _ in range(2))
    sizes = jnp.asarray([[16, 0], [5, 11], [9, 7]], jnp.int32)
    cotangents = tuple(jnp.asarray(draw.integers(-2, 3, (3, 16, 4)), jnp.float32) for _ in range(2))

    def gradients(x, gate, up, sizes, d_gate, d_up):
        _, pull = jax.vjp(lambda x, gate, up: gemm.gemm(x, gate, sizes, paired=up, out_dtype=jnp.float32,
                                                       out_dtypes=(jnp.float32,) * 2), x, gate, up)
        return pull((d_gate, d_up))[1:]

    got = jax.vmap(gradients)(x, gate, up, sizes, *cotangents)
    for batch in range(3):
        want = gradients(x[batch], gate[batch], up[batch], sizes[batch],
                         *(each[batch] for each in cotangents))
        for found, expected in zip(got, want, strict=True):
            np.testing.assert_array_equal(np.asarray(found[batch]), np.asarray(expected))


def test_paired_grouped_backward_joins_depth_to_avoid_fp32_prior_on_sm103():
    """Paired grouped BF16 backward with wide input cotangents (`gather` set) joins `[d_gate, d_up]` and
    `[W_gate^T; W_up^T]` along depth into one `rime.grouped_gmm` when concatenation moves fewer bytes than
    an FP32 prior intermediate, both unstacked and stacked (`layer` set), matching XLA gradients."""
    from kernel_compile import lowered_for
    from reference_error import assert_rows_near

    from dew.nn.kernels.lowered import kernel_calls

    tokens, top_k, groups, depth, hidden = 1024, 2, 4, 256, 64
    slots = tokens * top_k
    rng = np.random.default_rng(21591)
    order = np.argsort(rng.integers(0, groups, size=slots), kind="stable").astype(np.int32)
    inverse = np.argsort(order, kind="stable").astype(np.int32).reshape(tokens, top_k)
    counts = np.full((groups,), slots // groups, np.int32)
    gather = jnp.asarray(order // top_k, jnp.int32)
    gathered = jnp.asarray(inverse, jnp.int32)
    sizes = jnp.asarray(counts, jnp.int32)

    for stacked in (False, True):
        n_banks = groups * (2 if stacked else 1)
        layer = jnp.int32(1) if stacked else None

        def step(x, gate, up, d_gate, d_up, *, _layer=layer):
            _, pull = jax.vjp(
                lambda x_in, g_in, u_in: gemm.gemm(
                    x_in, g_in, sizes, paired=u_in, gather=gather, gathered=gathered, layer=_layer,
                    out_dtype=jnp.bfloat16, out_dtypes=(jnp.bfloat16, jnp.bfloat16)),
                x, gate, up,
            )
            return pull((d_gate, d_up))

        x_s = jax.ShapeDtypeStruct((tokens, depth), jnp.bfloat16)
        w_s = jax.ShapeDtypeStruct((n_banks, depth, hidden), jnp.bfloat16)
        d_s = jax.ShapeDtypeStruct((slots, hidden), jnp.bfloat16)
        with generation.assumed("sm103"):
            low = lowered_for(step, (x_s, w_s, w_s, d_s, d_s), "sm103")
        gmm_calls = [c for c in kernel_calls(low, unrun=True)
                     if c.kind == "rime" and c.name == "grouped_gmm"]
        # One joined-depth backward grouped_gmm (`K = 2 * hidden`, plain epilogue, zero FP32 prior).
        assert len(gmm_calls) == 1, gmm_calls
        assert 'epilogue = "plain"' in gmm_calls[0].config, gmm_calls[0]
        assert any(shape[-1] == 2 * hidden for shape, _ in gmm_calls[0].signature[0]), gmm_calls[0]

        x_a = jnp.asarray(rng.normal(size=(tokens, depth)) * 0.2, jnp.bfloat16)
        g_a = jnp.asarray(rng.normal(size=(n_banks, depth, hidden)) * 0.2, jnp.bfloat16)
        u_a = jnp.asarray(rng.normal(size=(n_banks, depth, hidden)) * 0.2, jnp.bfloat16)
        dg_a = jnp.asarray(rng.normal(size=(slots, hidden)) * 0.2, jnp.bfloat16)
        du_a = jnp.asarray(rng.normal(size=(slots, hidden)) * 0.2, jnp.bfloat16)
        with generation.chosen(grouped_matmul="xla"):
            got = jax.jit(step)(x_a, g_a, u_a, dg_a, du_a)
        base = groups if stacked else 0
        dx_ref = np.zeros((tokens, depth), np.float64)
        offs = np.concatenate([[0], np.cumsum(counts)])
        g_np, u_np = np.asarray(g_a, np.float64), np.asarray(u_a, np.float64)
        dg_np, du_np = np.asarray(dg_a, np.float64), np.asarray(du_a, np.float64)
        for e in range(groups):
            sl = slice(offs[e], offs[e + 1])
            dx_rows = dg_np[sl] @ g_np[base + e].T + du_np[sl] @ u_np[base + e].T
            np.add.at(dx_ref, order[sl] // top_k, dx_rows)
        assert_rows_near(np.asarray(got[0], np.float32), dx_ref,
                         f"joined paired backward dx stacked={stacked}", scaled=5e-2)

    # Narrow-accumulator declared algorithm (`F16_F16_F16` with `grouped_matmul="xla"`): separate half dots
    # summed in fp32 preserve `1 + 2^-12 - 1 = 2^-12`, whereas joining into one half accumulator erases it.
    n_tok, n_grp, n_d, n_h = 8, 2, 16, 4
    n_slots = n_tok * 2
    g_map = jnp.repeat(jnp.arange(n_tok, dtype=jnp.int32), 2)
    g_inv = jnp.arange(n_slots, dtype=jnp.int32).reshape(n_tok, 2)
    g_sz = jnp.asarray([n_slots, 0], jnp.int32)
    x_h = jnp.zeros((n_tok, n_d), jnp.bfloat16)
    gate_w = jnp.zeros((n_grp, n_d, n_h), jnp.bfloat16).at[0, 0, 0].set(1.0)
    up_w = jnp.zeros((n_grp, n_d, n_h), jnp.bfloat16).at[0, 0, 0].set(1.0)
    dg_h = jnp.zeros((n_slots, n_h), jnp.bfloat16).at[0, 0].set(1.0).at[1, 0].set(-1.0)
    du_h = jnp.zeros((n_slots, n_h), jnp.bfloat16).at[0, 0].set(2.0**-12)

    def f16_bwd(xi, gi, ui, dgi, dui):
        _, pull = jax.vjp(
            lambda a, b, c: gemm.gemm(
                a, b, g_sz, paired=c, gather=g_map, gathered=g_inv,
                out_dtype=jnp.bfloat16, out_dtypes=(jnp.bfloat16, jnp.bfloat16)),
            xi, gi, ui,
        )
        return pull((dgi, dui))[0]

    with (generation.chosen(grouped_matmul="xla"),
          jax.default_matmul_precision("F16_F16_F16")):
        dx_f16 = jax.jit(f16_bwd)(x_h, gate_w, up_w, dg_h, du_h)
    np.testing.assert_allclose(float(dx_f16[0, 0]), 2.0**-12, rtol=0.0, atol=0.0)


def _assert_explicit_joined_dx(step, counts, sizes, explicit_cpu, c_x, c_w, c_d, c_rep,
                               rows, groups, depth, hidden, seed: int, label: str, *,
                               expect_unreduced: frozenset[str] = frozenset()):
    """Run paired grouped backward on `explicit_cpu` and assert float64 parity (settling distinct partial
    shards manually when `expect_unreduced` is non-empty)."""
    from reference_error import assert_rows_near

    rng = np.random.default_rng(seed)
    x_a = jax.device_put(jnp.asarray(rng.normal(size=(rows, depth)) * 0.2, jnp.bfloat16), c_x)
    g_a = jax.device_put(jnp.asarray(rng.normal(size=(groups, depth, hidden)) * 0.2, jnp.bfloat16), c_w)
    u_a = jax.device_put(jnp.asarray(rng.normal(size=(groups, depth, hidden)) * 0.2, jnp.bfloat16), c_w)
    dg_a = jax.device_put(jnp.asarray(rng.normal(size=(rows, hidden)) * 0.2, jnp.bfloat16), c_d)
    du_a = jax.device_put(jnp.asarray(rng.normal(size=(rows, hidden)) * 0.2, jnp.bfloat16), c_d)
    sz_a = jax.device_put(sizes, c_rep)
    with jax.set_mesh(explicit_cpu), generation.chosen(grouped_matmul="xla"):
        dx_out = jax.jit(step)(x_a, g_a, u_a, dg_a, du_a, sz_a)[0]
    if expect_unreduced:
        assert dx_out.sharding.spec.unreduced == expect_unreduced, dx_out.sharding
        shards = [np.asarray(s.data, np.float32) for s in dx_out.addressable_shards]
        assert len(shards) == 2 and not np.array_equal(shards[0], shards[1]), "distinct partials expected"
        dx_got = shards[0] + shards[1]
    else:
        dx_got = np.asarray(dx_out, np.float32)
    dx_ref = np.zeros((rows, depth), np.float64)
    offs = np.concatenate([[0], np.cumsum(counts)])
    g_np, u_np = np.asarray(g_a, np.float64), np.asarray(u_a, np.float64)
    dg_np, du_np = np.asarray(dg_a, np.float64), np.asarray(du_a, np.float64)
    for e in range(groups):
        sl = slice(offs[e], offs[e + 1])
        dx_ref[sl] = dg_np[sl] @ g_np[e].T + du_np[sl] @ u_np[e].T
    assert_rows_near(dx_got, dx_ref, label, scaled=5e-2)


@pytest.mark.mesh(devices=2)
def test_paired_grouped_backward_joins_depth_on_explicit_fsdp_sm103():
    """On a 2-device Explicit FSDP mesh with row-sharded cotangents and replicated expert banks,
    `joined_input_cotangent` reuses `_local_rime_row_programs` to emit one joined-depth `rime.grouped_gmm`
    per device (zero FP32 prior) and matches float64 gradients (rows 21605, 21606)."""
    from dew.distributed.placement import MeshSpec
    from dew.nn.kernels.lowered import kernel_calls

    rows, groups, depth, hidden = 2048, 4, 256, 64
    counts = np.full((groups,), rows // groups, np.int32)
    sizes = jnp.asarray(counts, jnp.int32)
    p_rows = jax.sharding.PartitionSpec("fsdp", None)
    p_rep = jax.sharding.PartitionSpec()

    def step(x, gate, up, d_gate, d_up, sz):
        _, pull = jax.vjp(
            lambda x_in, g_in, u_in: gemm.gemm(
                x_in, g_in, sz, paired=u_in, out_dtype=jnp.bfloat16,
                out_dtypes=(jnp.bfloat16, jnp.bfloat16)),
            x, gate, up,
        )
        return pull((d_gate, d_up))

    gpu_mesh = MeshSpec(fsdp=2).build(generation.compile_only_gpus("sm103", 2, 268 << 30))
    explicit_gpu = jax.sharding.Mesh(
        gpu_mesh.devices, gpu_mesh.axis_names,
        axis_types=(jax.sharding.AxisType.Explicit,) * len(gpu_mesh.axis_names))
    s_rows = jax.sharding.NamedSharding(explicit_gpu, p_rows)
    s_rep = jax.sharding.NamedSharding(explicit_gpu, p_rep)
    x_s = jax.ShapeDtypeStruct((rows, depth), jnp.bfloat16, sharding=s_rows)
    w_s = jax.ShapeDtypeStruct((groups, depth, hidden), jnp.bfloat16, sharding=s_rep)
    d_s = jax.ShapeDtypeStruct((rows, hidden), jnp.bfloat16, sharding=s_rows)
    sz_s = jax.ShapeDtypeStruct((groups,), jnp.int32, sharding=s_rep)
    with jax.set_mesh(explicit_gpu), generation.assumed("sm103"):
        low = jax.jit(step).lower(x_s, w_s, w_s, d_s, d_s, sz_s)
    gmm_calls = [c for c in kernel_calls(low, unrun=True)
                 if c.kind == "rime" and c.name == "grouped_gmm"]
    assert len(gmm_calls) == 1, gmm_calls
    assert 'epilogue = "plain"' in gmm_calls[0].config, gmm_calls[0]
    assert any(shape[-1] == 2 * hidden for shape, _ in gmm_calls[0].signature[0]), gmm_calls[0]

    cpu_mesh = MeshSpec(fsdp=2).build(jax.devices()[:2])
    explicit_cpu = jax.sharding.Mesh(
        cpu_mesh.devices, cpu_mesh.axis_names,
        axis_types=(jax.sharding.AxisType.Explicit,) * len(cpu_mesh.axis_names))
    c_rows = jax.sharding.NamedSharding(explicit_cpu, p_rows)
    c_rep = jax.sharding.NamedSharding(explicit_cpu, p_rep)
    _assert_explicit_joined_dx(step, counts, sizes, explicit_cpu, c_rows, c_rep, c_rows, c_rep,
                               rows, groups, depth, hidden, 21605, "explicit fsdp joined paired backward dx")
    _check_explicit_tp_joined_backward(step, counts, sizes, rows, groups, depth, hidden)


def _check_explicit_tp_joined_backward(step, counts, sizes, rows, groups, depth, hidden):
    """On a 2-device Explicit TP mesh (`P(None, 'tensor')` gate/up cotangents and hidden-column-sharded
    expert banks), `joined_input_cotangent` joins locally inside `shard_map`, emits one joined-depth
    `rime.grouped_gmm` per device (zero FP32 prior), sums replicated `dX` once in fp32 while keeping
    `reduced={'tensor'}` outputs `unreduced={'tensor'}` with zero reduction, and matches float64 (21621)."""
    from jax.core import ShapedArray

    from dew.distributed.placement import MeshSpec
    from dew.nn import programs
    from dew.nn.kernels.lowered import kernel_calls

    p_rep = jax.sharding.PartitionSpec()
    p_d = jax.sharding.PartitionSpec(None, "tensor")
    p_w = jax.sharding.PartitionSpec(None, None, "tensor")
    p_x_red = jax.sharding.PartitionSpec(None, None, reduced=frozenset({"tensor"}))
    gpu_mesh = MeshSpec(tensor=2).build(generation.compile_only_gpus("sm103", 2, 268 << 30))
    explicit_gpu = jax.sharding.Mesh(
        gpu_mesh.devices, gpu_mesh.axis_names,
        axis_types=(jax.sharding.AxisType.Explicit,) * len(gpu_mesh.axis_names))
    s_rep = jax.sharding.NamedSharding(explicit_gpu, p_rep)
    s_d = jax.sharding.NamedSharding(explicit_gpu, p_d)
    s_w = jax.sharding.NamedSharding(explicit_gpu, p_w)
    s_x_red = jax.sharding.NamedSharding(explicit_gpu, p_x_red)
    for x_sharding, want_unreduced in ((s_rep, frozenset()), (s_x_red, frozenset({"tensor"}))):
        x_s = jax.ShapeDtypeStruct((rows, depth), jnp.bfloat16, sharding=x_sharding)
        w_s = jax.ShapeDtypeStruct((groups, depth, hidden), jnp.bfloat16, sharding=s_w)
        d_s = jax.ShapeDtypeStruct((rows, hidden), jnp.bfloat16, sharding=s_d)
        sz_s = jax.ShapeDtypeStruct((groups,), jnp.int32, sharding=s_rep)
        with jax.set_mesh(explicit_gpu), generation.assumed("sm103"):
            out_shape = jax.eval_shape(step, x_s, w_s, w_s, d_s, d_s, sz_s)[0]
            traced = jax.make_jaxpr(step)(x_s, w_s, w_s, d_s, d_s, sz_s)
            low = jax.jit(step).lower(x_s, w_s, w_s, d_s, d_s, sz_s)
        assert out_shape.sharding.spec.unreduced == want_unreduced, out_shape.sharding
        gmm_calls = [c for c in kernel_calls(low, unrun=True)
                     if c.kind == "rime" and c.name == "grouped_gmm"]
        assert len(gmm_calls) == 1, (x_sharding, gmm_calls)
        assert 'epilogue = "plain"' in gmm_calls[0].config, gmm_calls[0]
        assert any(shape[-1] == hidden for shape, _ in gmm_calls[0].signature[0]), gmm_calls[0]
        psums = [e for e in programs.equations(traced.jaxpr) if e.primitive.name == "psum"]
        if want_unreduced:
            assert not psums, psums
        else:
            assert len(psums) == 1 and isinstance(psums[0].outvars[0].aval, ShapedArray), psums
            assert (psums[0].outvars[0].aval.shape == (rows, depth)
                    and psums[0].outvars[0].aval.dtype == jnp.float32), psums[0].outvars[0].aval

    cpu_mesh = MeshSpec(tensor=2).build(jax.devices()[:2])
    explicit_cpu = jax.sharding.Mesh(
        cpu_mesh.devices, cpu_mesh.axis_names,
        axis_types=(jax.sharding.AxisType.Explicit,) * len(cpu_mesh.axis_names))
    c_rep = jax.sharding.NamedSharding(explicit_cpu, p_rep)
    c_d = jax.sharding.NamedSharding(explicit_cpu, p_d)
    c_w = jax.sharding.NamedSharding(explicit_cpu, p_w)
    c_x_red = jax.sharding.NamedSharding(explicit_cpu, p_x_red)
    _assert_explicit_joined_dx(step, counts, sizes, explicit_cpu, c_rep, c_w, c_d, c_rep,
                               rows, groups, depth, hidden, 21621, "explicit tp joined paired backward dx")
    _assert_explicit_joined_dx(step, counts, sizes, explicit_cpu, c_x_red, c_w, c_d, c_rep,
                               rows, groups, depth, hidden, 216210,
                               "explicit tp unreduced joined paired backward dx",
                               expect_unreduced=frozenset({"tensor"}))

    # 2D Explicit FSDP + TP: `contracted.partial_contraction` keeps the non-contracted FSDP row split
    # intact across the tensor shard_map for both replicated and unreduced outputs (row 21632).
    mesh_2d = MeshSpec(fsdp=2, tensor=2).build(generation.compile_only_gpus("sm103", 4, 268 << 30))
    explicit_2d = jax.sharding.Mesh(
        mesh_2d.devices, mesh_2d.axis_names,
        axis_types=(jax.sharding.AxisType.Explicit,) * len(mesh_2d.axis_names))
    s2_rep = jax.sharding.NamedSharding(explicit_2d, p_rep)
    s2_d = jax.sharding.NamedSharding(explicit_2d, jax.sharding.PartitionSpec("fsdp", "tensor"))
    s2_w = jax.sharding.NamedSharding(explicit_2d, p_w)
    s2_x_fsdp = jax.sharding.NamedSharding(explicit_2d, jax.sharding.PartitionSpec("fsdp", None))
    s2_x_red = jax.sharding.NamedSharding(
        explicit_2d, jax.sharding.PartitionSpec("fsdp", None, reduced=frozenset({"tensor"})))
    for x_sh, want_spec in (
        (s2_x_fsdp, jax.sharding.PartitionSpec("fsdp", None)),
        (s2_x_red, jax.sharding.PartitionSpec("fsdp", None, unreduced=frozenset({"tensor"}))),
    ):
        x_s = jax.ShapeDtypeStruct((rows, depth), jnp.bfloat16, sharding=x_sh)
        w_s = jax.ShapeDtypeStruct((groups, depth, hidden), jnp.bfloat16, sharding=s2_w)
        d_s = jax.ShapeDtypeStruct((rows, hidden), jnp.bfloat16, sharding=s2_d)
        sz_s = jax.ShapeDtypeStruct((groups,), jnp.int32, sharding=s2_rep)
        with jax.set_mesh(explicit_2d), generation.assumed("sm103"):
            out_shape = jax.eval_shape(step, x_s, w_s, w_s, d_s, d_s, sz_s)[0]
            low = jax.jit(step).lower(x_s, w_s, w_s, d_s, d_s, sz_s)
        assert out_shape.sharding.spec == want_spec, (out_shape.sharding.spec, want_spec)
        gmm_calls = [c for c in kernel_calls(low, unrun=True)
                     if c.kind == "rime" and c.name == "grouped_gmm"]
        assert len(gmm_calls) == 1 and 'epilogue = "plain"' in gmm_calls[0].config, gmm_calls


