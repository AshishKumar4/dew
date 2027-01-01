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
        # One joined-depth backward grouped_gmm (`k_parts=2` or `K = 2 * hidden`, plain epilogue, zero prior).
        assert len(gmm_calls) == 1, gmm_calls
        assert 'epilogue = "plain"' in gmm_calls[0].config, gmm_calls[0]
        k_parted = ('k_parts = 2' in gmm_calls[0].config
                    and sum(shape[-1] == hidden for shape, _ in gmm_calls[0].signature[0]) == 4)
        assert k_parted or any(
            shape[-1] == 2 * hidden for shape, _ in gmm_calls[0].signature[0]), gmm_calls[0]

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


def _paired_grouped_vjp_step(x, gate, up, d_gate, d_up, sz):
    _, pull = jax.vjp(
        lambda x_in, g_in, u_in: gemm.gemm(
            x_in, g_in, sz, paired=u_in, out_dtype=jnp.bfloat16,
            out_dtypes=(jnp.bfloat16, jnp.bfloat16)),
        x, gate, up,
    )
    return pull((d_gate, d_up))


def _explicit_2d_shardings(devices):
    from dew.distributed.placement import MeshSpec

    mesh = MeshSpec(fsdp=2, tensor=2).build(devices)
    explicit = jax.sharding.Mesh(
        mesh.devices, mesh.axis_names,
        axis_types=(jax.sharding.AxisType.Explicit,) * len(mesh.axis_names))
    return (
        explicit,
        jax.sharding.NamedSharding(explicit, jax.sharding.PartitionSpec()),
        jax.sharding.NamedSharding(explicit, jax.sharding.PartitionSpec("fsdp", "tensor")),
        jax.sharding.NamedSharding(explicit, jax.sharding.PartitionSpec(None, None, "tensor")),
        jax.sharding.NamedSharding(explicit, jax.sharding.PartitionSpec("fsdp", None)),
        jax.sharding.NamedSharding(
            explicit, jax.sharding.PartitionSpec("fsdp", None, reduced=frozenset({"tensor"}))),
    )


def _assert_explicit_joined_dx(step, counts, sizes, explicit_cpu, c_x, c_w, c_d, c_rep,
                               rows, groups, depth, hidden, seed: int, label: str, *,
                               expect_unreduced: frozenset[str] = frozenset(),
                               chosen: str | None = "xla"):
    """Run paired grouped backward on `explicit_cpu` and assert float64 parity (settling distinct partial
    shards manually when `expect_unreduced` is non-empty)."""
    import contextlib

    from reference_error import assert_rows_near

    rng = np.random.default_rng(seed)
    x_a = jax.device_put(jnp.asarray(rng.normal(size=(rows, depth)) * 0.2, jnp.bfloat16), c_x)
    g_a = jax.device_put(jnp.asarray(rng.normal(size=(groups, depth, hidden)) * 0.2, jnp.bfloat16), c_w)
    u_a = jax.device_put(jnp.asarray(rng.normal(size=(groups, depth, hidden)) * 0.2, jnp.bfloat16), c_w)
    dg_a = jax.device_put(jnp.asarray(rng.normal(size=(rows, hidden)) * 0.2, jnp.bfloat16), c_d)
    du_a = jax.device_put(jnp.asarray(rng.normal(size=(rows, hidden)) * 0.2, jnp.bfloat16), c_d)
    sz_a = jax.device_put(sizes, c_rep)
    pick = contextlib.nullcontext() if chosen is None else generation.chosen(grouped_matmul=chosen)
    with jax.set_mesh(explicit_cpu), pick:
        dx_out = jax.jit(step)(x_a, g_a, u_a, dg_a, du_a, sz_a)[0]
    if expect_unreduced:
        assert dx_out.sharding.spec.unreduced == expect_unreduced, dx_out.sharding
        base_sh = jax.sharding.NamedSharding(
            explicit_cpu, jax.sharding.PartitionSpec(*dx_out.sharding.spec.partitions))
        idx_map = base_sh.devices_indices_map((rows, depth))
        by_slice: dict[tuple, list[np.ndarray]] = {}
        for shard in dx_out.addressable_shards:
            by_slice.setdefault(idx_map[shard.device], []).append(np.asarray(shard.data, np.float32))
        dx_got = np.zeros((rows, depth), np.float32)
        for idx, parts in by_slice.items():
            assert len(parts) == 2 and not np.array_equal(parts[0], parts[1]), "distinct partials expected"
            dx_got[idx] = parts[0] + parts[1]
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
        low = jax.jit(_paired_grouped_vjp_step).lower(x_s, w_s, w_s, d_s, d_s, sz_s)
    gmm_calls = [c for c in kernel_calls(low, unrun=True)
                 if c.kind == "rime" and c.name == "grouped_gmm"]
    assert len(gmm_calls) == 1, gmm_calls
    assert 'epilogue = "plain"' in gmm_calls[0].config, gmm_calls[0]
    k_parted = ('k_parts = 2' in gmm_calls[0].config
                and sum(shape[-1] == hidden for shape, _ in gmm_calls[0].signature[0]) == 4)
    assert k_parted or any(shape[-1] == 2 * hidden for shape, _ in gmm_calls[0].signature[0]), gmm_calls[0]

    cpu_mesh = MeshSpec(fsdp=2).build(jax.devices()[:2])
    explicit_cpu = jax.sharding.Mesh(
        cpu_mesh.devices, cpu_mesh.axis_names,
        axis_types=(jax.sharding.AxisType.Explicit,) * len(cpu_mesh.axis_names))
    c_rows = jax.sharding.NamedSharding(explicit_cpu, p_rows)
    c_rep = jax.sharding.NamedSharding(explicit_cpu, p_rep)
    _assert_explicit_joined_dx(_paired_grouped_vjp_step, counts, sizes, explicit_cpu, c_rows, c_rep, c_rows,
                               c_rep, rows, groups, depth, hidden, 21605,
                               "explicit fsdp joined paired backward dx")
    _check_explicit_tp_joined_backward(_paired_grouped_vjp_step, counts, sizes, rows, groups, depth, hidden)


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
        k_parted = ('k_parts = 2' in gmm_calls[0].config
                    and sum(shape[-1] == hidden // 2 for shape, _ in gmm_calls[0].signature[0]) == 4)
        assert k_parted or any(shape[-1] == hidden for shape, _ in gmm_calls[0].signature[0]), gmm_calls[0]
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
    explicit_2d, s2_rep, s2_d, s2_w, s2_x_fsdp, s2_x_red = _explicit_2d_shardings(
        generation.compile_only_gpus("sm103", 4, 268 << 30))
    _assert_2d_explicit_sm103(step, explicit_2d, s2_rep, s2_d, s2_w, s2_x_fsdp, s2_x_red,
                              rows, groups, depth, hidden, require_k_parts=False)


def _assert_2d_explicit_sm103(step, explicit_gpu, s_rep, s_d, s_w, s_x_fsdp, s_x_red,
                              rows: int, groups: int, depth: int, hidden: int, *, require_k_parts: bool):
    from dew._rime.composites import gemm as rime_gemm
    from dew.nn.kernels.lowered import kernel_calls

    for x_sh, want_spec in (
        (s_x_fsdp, jax.sharding.PartitionSpec("fsdp", None)),
        (s_x_red, jax.sharding.PartitionSpec("fsdp", None, unreduced=frozenset({"tensor"}))),
    ):
        x_s = jax.ShapeDtypeStruct((rows, depth), jnp.bfloat16, sharding=x_sh)
        w_s = jax.ShapeDtypeStruct((groups, depth, hidden), jnp.bfloat16, sharding=s_w)
        d_s = jax.ShapeDtypeStruct((rows, hidden), jnp.bfloat16, sharding=s_d)
        sz_s = jax.ShapeDtypeStruct((groups,), jnp.int32, sharding=s_rep)
        with jax.set_mesh(explicit_gpu), generation.assumed("sm103"):
            out_shape = jax.eval_shape(step, x_s, w_s, w_s, d_s, d_s, sz_s)[0]
            low = jax.jit(step).lower(x_s, w_s, w_s, d_s, d_s, sz_s)
        assert out_shape.sharding.spec == want_spec, (out_shape.sharding.spec, want_spec)
        gmm_calls = [c for c in kernel_calls(low, unrun=True)
                     if c.kind == "rime" and c.name == "grouped_gmm"]
        assert len(gmm_calls) == 1 and 'epilogue = "plain"' in gmm_calls[0].config, gmm_calls
        if require_k_parts and rime_gemm.K_PARTS:
            assert 'k_parts = 2' in gmm_calls[0].config, gmm_calls[0]
            in_shapes = [shape for shape, _ in gmm_calls[0].signature[0]]
            assert sum(shape == (rows // 2, hidden // 2) for shape in in_shapes) == 2, in_shapes
            assert sum(shape == (groups, depth, hidden // 2) for shape in in_shapes) == 2, in_shapes


@pytest.mark.mesh(devices=4)
def test_row_sharded_explicit_fsdp_tp_paired_backward_uses_k_parts_2_across_split_groups():
    """On a 4-device Explicit FSDP+TP mesh (`P('fsdp', 'tensor')` cotangents) with uneven group sizes
    crossing the row-shard boundary, `_joined_route_choice` prices the row-sharded local Rime case via
    `_local_rime_row_case` and emits one per-shard `k_parts=2` `rime.grouped_gmm` (no concatenation) with
    exact float64 reverse parity for both replicated and `unreduced={'tensor'}` outputs (row 21672)."""
    rows, groups, depth, hidden = 2048, 4, 256, 128
    # Group 1 spans rows [300, 1200), crossing the 1024 FSDP row-shard edge cleanly.
    counts = np.asarray([300, 900, 600, 248], np.int32)
    sizes = jnp.asarray(counts, jnp.int32)

    explicit_gpu, s_rep, s_d, s_w, s_x_fsdp, s_x_red = _explicit_2d_shardings(
        generation.compile_only_gpus("sm103", 4, 268 << 30))
    _assert_2d_explicit_sm103(_paired_grouped_vjp_step, explicit_gpu, s_rep, s_d, s_w, s_x_fsdp, s_x_red,
                              rows, groups, depth, hidden, require_k_parts=True)

    explicit_cpu, c_rep, c_d, c_w, c_x_fsdp, c_x_red = _explicit_2d_shardings(jax.devices()[:4])
    # Run live on 4 CPUs under `generation.assumed("sm103")` without forcing XLA so `_mapped_kp` executes
    # `device_rows` `local_sizes` slicing and `rime.grouped_gmm(k_parts=2)` across the split group.
    with generation.assumed("sm103"):
        _assert_explicit_joined_dx(
            _paired_grouped_vjp_step, counts, sizes, explicit_cpu, c_x_fsdp, c_w, c_d, c_rep,
            rows, groups, depth, hidden, 21672, "explicit fsdp+tp k_parts=2 split-group dx", chosen=None)
        _assert_explicit_joined_dx(
            _paired_grouped_vjp_step, counts, sizes, explicit_cpu, c_x_red, c_w, c_d, c_rep,
            rows, groups, depth, hidden, 216720, "explicit fsdp+tp k_parts=2 unreduced split-group dx",
            expect_unreduced=frozenset({"tensor"}), chosen=None)


def test_deferred_bf16_inlined_gemms_and_batched_gemm_keep_direct_bf16_without_concat():
    """Verify deferred `b_parts=2` / BF16-rounded hooked `rime.gemm` and `rime.batched_gemm` inline to
    direct BF16 dots without weight concatenation while keeping unrounded FP32 hooks and `accurate=True`
    wide."""
    from reference_error import assert_rows_near

    from dew._rime import hooks as rime_hooks
    from dew._rime.composites.gemm import (
        _batched_gemm_decomp,
        _batched_gemm_inlined,
        _gemm_decomp,
        _gemm_inlined,
        _lanes_rounded_bf16,
    )

    key = jax.random.key(0)
    a = jax.random.normal(key, (64, 32), jnp.bfloat16)
    b0 = jax.random.normal(jax.random.fold_in(key, 1), (48, 32), jnp.bfloat16)
    b1 = jax.random.normal(jax.random.fold_in(key, 2), (48, 32), jnp.bfloat16)
    res = jax.random.normal(jax.random.fold_in(key, 3), (64, 48), jnp.bfloat16)

    swiglu_hook = rime_hooks.program(
        lambda g, u: (g.astype(jnp.bfloat16), u.astype(jnp.bfloat16),
                      (jax.nn.silu(g.astype(jnp.bfloat16).astype(jnp.float32))
                       * u.astype(jnp.bfloat16).astype(jnp.float32)).astype(jnp.bfloat16)),
        2, (), ("rows", "columns"), jnp.float32, (jnp.bfloat16, jnp.bfloat16, jnp.bfloat16), tile=(64, 48),
    ).text
    assert _lanes_rounded_bf16(swiglu_hook, 2)
    kw_pair = {"epilogue": "swiglu", "scale_mode": "none", "accumulate": False, "uses_pdl": False,
               "accurate": False, "b_layout": "nk", "b_parts": 2, "output_dtype": "bf16",
               "hook": swiglu_hook}
    j_pair = jax.make_jaxpr(lambda x, w0, w1: _gemm_inlined(x, w0, w1, **kw_pair))(a, b0, b1).jaxpr
    assert not any(eqn.primitive.name == "concatenate" for eqn in j_pair.eqns)
    dots_pair = [eqn for eqn in j_pair.eqns if eqn.primitive.name == "dot_general"]
    assert len(dots_pair) == 2 and all(e.params["preferred_element_type"] == jnp.bfloat16 for e in dots_pair)
    for got, ref in zip(_gemm_inlined(a, b0, b1, **kw_pair), _gemm_decomp(a, b0, b1, **kw_pair), strict=True):
        assert_rows_near(np.asarray(got, np.float32), np.asarray(ref, np.float32), "inlined b_parts=2",
                         scaled=2e-2)

    res_hook = rime_hooks.program(
        lambda x, s: (x.astype(jnp.bfloat16).astype(jnp.float32) + s).astype(jnp.bfloat16),
        1, [(jax.ShapeDtypeStruct((64, 48), jnp.bfloat16), ("rows", "columns"))],
        ("rows", "columns"), jnp.float32, (jnp.bfloat16,), tile=(64, 48),
    ).text
    assert _lanes_rounded_bf16(res_hook, 1)
    kw_res = {"epilogue": "plain", "scale_mode": "none", "accumulate": False, "uses_pdl": False,
              "accurate": False, "b_layout": "nk", "b_parts": 1, "output_dtype": "bf16", "hook": res_hook}
    j_res = jax.make_jaxpr(lambda x, w, s: _gemm_inlined(x, w, s, **kw_res))(a, b0, res).jaxpr
    dots_res = [eqn for eqn in j_res.eqns if eqn.primitive.name == "dot_general"]
    assert len(dots_res) == 1 and dots_res[0].params["preferred_element_type"] == jnp.bfloat16
    assert_rows_near(np.asarray(_gemm_inlined(a, b0, res, **kw_res), np.float32),
                     np.asarray(_gemm_decomp(a, b0, res, **kw_res), np.float32), "inlined bf16 hook",
                     scaled=2e-2)
    j_acc = jax.make_jaxpr(
        lambda x, w, s: _gemm_inlined(x, w, s, **{**kw_res, "accurate": True})
    )(a, b0, res).jaxpr
    dots_acc = [eqn for eqn in j_acc.eqns if eqn.primitive.name == "dot_general"]
    assert len(dots_acc) == 1 and dots_acc[0].params["preferred_element_type"] == jnp.float32

    f32_hook = rime_hooks.program(
        lambda x, s: (x + s).astype(jnp.bfloat16),
        1, [(jax.ShapeDtypeStruct((64, 48), jnp.bfloat16), ("rows", "columns"))],
        ("rows", "columns"), jnp.float32, (jnp.bfloat16,), tile=(64, 48),
    ).text
    assert not _lanes_rounded_bf16(f32_hook, 1)
    j_f32 = jax.make_jaxpr(
        lambda x, w, s: _gemm_inlined(x, w, s, **{**kw_res, "hook": f32_hook})
    )(a, b0, res).jaxpr
    dots_f32 = [eqn for eqn in j_f32.eqns if eqn.primitive.name == "dot_general"]
    assert len(dots_f32) == 1 and dots_f32[0].params["preferred_element_type"] == jnp.float32

    ba = jax.random.normal(key, (4, 32, 32), jnp.bfloat16)
    bb = jax.random.normal(jax.random.fold_in(key, 4), (4, 48, 32), jnp.bfloat16)
    j_bat = jax.make_jaxpr(
        lambda x, y: _batched_gemm_inlined(x, y, uses_pdl=False, accurate=False, output_dtype="bf16")
    )(ba, bb).jaxpr
    dots_bat = [eqn for eqn in j_bat.eqns if eqn.primitive.name == "dot_general"]
    assert len(dots_bat) == 1 and dots_bat[0].params["preferred_element_type"] == jnp.bfloat16
    assert_rows_near(
        np.asarray(_batched_gemm_inlined(ba, bb, uses_pdl=False, accurate=False, output_dtype="bf16"),
                   np.float32),
        np.asarray(_batched_gemm_decomp(ba, bb, uses_pdl=False, accurate=False, output_dtype="bf16"),
                   np.float32),
        "inlined batched_gemm", scaled=2e-2,
    )
    # P0 21671: vmapped/batched BF16 vector products (M=1 or N=1 with B>1) must stay FP32-accumulated.
    for a_vec, b_vec in ((ba[:, :1, :], bb), (ba, bb[:, :1, :])):
        j_vec = jax.make_jaxpr(
            lambda x, y: _batched_gemm_inlined(x, y, uses_pdl=False, accurate=False, output_dtype="bf16")
        )(a_vec, b_vec).jaxpr
        dots_vec = [eqn for eqn in j_vec.eqns if eqn.primitive.name == "dot_general"]
        assert len(dots_vec) == 1 and dots_vec[0].params["preferred_element_type"] == jnp.float32, dots_vec


def test_k_parted_gmm_decomp_shared_tgmm_gather_and_padded_rows_on_sm103():
    """Verify `rime.grouped_gmm` `k_parts=2` decomposition and FLOP accounting, shared `rime.gather_row`
    across paired TGMMs, and 2D padded `expert_routes.padded_rows` routing through `rime.gather_row` with
    OOB zero-fill and exact backward."""
    from reference_error import assert_rows_near

    from dew._rime.composites.gemm import _grouped_gmm_decomp, _grouped_gmm_work
    from dew.nn.expert_routes import padded_rows
    from dew.nn.kernels.grouped_rows import Gather
    from dew.nn.kernels.lowered import kernel_calls

    key = jax.random.key(0)
    gw0 = jax.random.normal(jax.random.fold_in(key, 5), (2, 16, 32), jnp.bfloat16)
    gw1 = jax.random.normal(jax.random.fold_in(key, 6), (2, 16, 32), jnp.bfloat16)
    ga0 = jax.random.normal(jax.random.fold_in(key, 7), (12, 32), jnp.bfloat16)
    ga1 = jax.random.normal(jax.random.fold_in(key, 8), (12, 32), jnp.bfloat16)
    goff = jnp.asarray([0, 5, 12], jnp.int32)
    kp_out = _grouped_gmm_decomp(ga0, gw0, ga1, gw1, goff, epilogue="plain", scale_mode="none",
                                 gather_mode="none", accumulate=False, uses_pdl=False, accurate=False,
                                 b_layout="nk", k_parts=2, output_dtype="f32")
    kp_ref = (_grouped_gmm_decomp(ga0, gw0, goff, epilogue="plain", scale_mode="none", gather_mode="none",
                                  accumulate=False, uses_pdl=False, accurate=False, b_layout="nk",
                                  output_dtype="f32")
              + _grouped_gmm_decomp(ga1, gw1, goff, epilogue="plain", scale_mode="none", gather_mode="none",
                                    accumulate=False, uses_pdl=False, accurate=False, b_layout="nk",
                                    output_dtype="f32"))
    assert_rows_near(np.asarray(kp_out), np.asarray(kp_ref), "k_parts=2 decomp", scaled=1e-5)
    kp_work = _grouped_gmm_work(
        _grouped_gmm_decomp,
        tuple(jax.ShapeDtypeStruct(x.shape, x.dtype) for x in (ga0, gw0, ga1, gw1, goff)),
        b_layout="nk", k_parts=2,
    )
    assert kp_work.model == kp_work.hardware == float(2 * 12 * 16 * 64), kp_work

    gpu1 = generation.compile_only_gpus("sm103", 1, 268 << 30)[0]
    mesh1 = jax.sharding.Mesh([gpu1], ("data",))
    sh = jax.sharding.NamedSharding(mesh1, jax.sharding.PartitionSpec())
    toks_s = jax.ShapeDtypeStruct((1024, 256), jnp.bfloat16, sharding=sh)
    w_s = jax.ShapeDtypeStruct((4, 256, 256), jnp.bfloat16, sharding=sh)
    sz_s = jax.ShapeDtypeStruct((4,), jnp.int32, sharding=sh)
    tbl_s = jax.ShapeDtypeStruct((2048,), jnp.int32, sharding=sh)
    inv_s = jax.ShapeDtypeStruct((1024,), jnp.int32, sharding=sh)
    def paired_loss(t, g, u, sz, idx):
        return jnp.sum(sum(y.astype(jnp.float32) for y in gemm.gemm(
            t, g, sz, paired=u, gather=Gather(idx, in_range=True),
            out_dtype=jnp.bfloat16, out_dtypes=(jnp.bfloat16, jnp.bfloat16),
        )))

    with jax.set_mesh(mesh1), generation.assumed("sm103"):
        low_tgmm = jax.jit(jax.value_and_grad(paired_loss, argnums=(1, 2))).lower(
            toks_s, w_s, w_s, sz_s, tbl_s)
        calls = kernel_calls(low_tgmm, unrun=True)
        g_calls = [c for c in calls if c.kind == "rime" and c.name == "gather_row"]
        tgmm_calls = [c for c in calls if c.kind == "rime" and c.name == "grouped_tgmm"]
        assert len(g_calls) == 1 and len(tgmm_calls) == 2, (g_calls, tgmm_calls)
        with generation.chosen(routed_sum="xla"):
            low_xla = jax.jit(jax.value_and_grad(paired_loss, argnums=(1, 2))).lower(
                toks_s, w_s, w_s, sz_s, tbl_s)
        assert not any(c.kind == "rime" and c.name == "gather_row"
                       for c in kernel_calls(low_xla, unrun=True))
        low_pad = jax.jit(padded_rows).lower(toks_s, tbl_s, inv_s)
        assert any(c.kind == "rime" and c.name == "gather_row" for c in kernel_calls(low_pad, unrun=True))
    x_small = jnp.asarray([[1.0, 2.0], [3.0, 4.0]], jnp.bfloat16)
    perm_oob = jnp.asarray([1, 2, 0, 2], jnp.int32)
    inv_oob = jnp.asarray([2, 0], jnp.int32)
    out_oob, g_oob = jax.jit(jax.value_and_grad(
        lambda x_: jnp.sum(padded_rows(x_, perm_oob, inv_oob).astype(jnp.float32))
    ))(x_small)
    assert float(out_oob) == 10.0 and np.array_equal(np.asarray(g_oob, np.float32), np.ones((2, 2)))


