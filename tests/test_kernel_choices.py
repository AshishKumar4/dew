"""A run's and a block's kernel choices (`dew.kernels.Kernels`): one field an op, each holding exactly the
kernels that op's selectors serve and a site's own kernels, so a command line offers every kernel and no
other (api03), and a block naming them runs them."""



import pytest

from dew import kernels
from dew.nn.kernels import generation


def _inner_xla_only(a, b):
    from dew.nn.kernels import gemm

    with kernels.use(grouped_matmul="xla"):
        return gemm.gemm(a, b, out_dtype=a.dtype)


def _inner_xla_grad(a, b):
    import jax.numpy as jnp

    return jnp.sum(_inner_xla_only(a, b).astype(jnp.float32))


def test_call_scoped_xla_choice_survives_direct_jit_ad_vmap_and_skips_rime_pjrt():
    """Call-scoped `kernels.use(...="xla")` inside a traced function expires before compile; marking the
    forced-XLA op `rime_no_fusion` (`xla_passthrough`) keeps it on XLA under both
    `options.program(...).compiled(...)` and direct `jax.jit(...).lower(...).compile()` across `jax.grad`,
    `jax.vmap` (including closed NumPy operands), and static NumPy host scales, while keeping explicit
    `rime.*` composites and unmarked dots on Rime right beside it (an H100's, where Rime takes every
    product) and emitting no composite of its own under Rime PJRT (`rime_cuda`)."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.sharding import Mesh, NamedSharding, PartitionSpec
    from kernel_compile import compiling_for

    from dew.nn import norms
    from dew.nn.kernels import gemm, lowered as lowered_mod, options, xla_products
    from dew.telemetry import hlo

    mesh = Mesh(np.array(generation.compile_only_gpus("sm90", 1)), ("data",))
    whole = NamedSharding(mesh, PartitionSpec())
    x = jax.ShapeDtypeStruct((256, 256), jnp.bfloat16, sharding=whole)
    w = jax.ShapeDtypeStruct((4, 256, 256), jnp.bfloat16, sharding=whole)
    sizes = jax.ShapeDtypeStruct((4,), jnp.int32, sharding=whole)
    xb = jax.ShapeDtypeStruct((4, 256, 256), jnp.bfloat16, sharding=whole)
    host_scale = np.ones((256,), np.float32)

    def inner_xla_mixed(a, b, s):
        rime_out = gemm.gemm(a, b, s, out_dtype=jnp.bfloat16)
        with kernels.use(grouped_matmul="xla"):
            xla_out = gemm.gemm(a, a, out_dtype=jnp.bfloat16)
        return rime_out, xla_out, a @ a

    def inner_overridden(a, b):
        with kernels.use(grouped_matmul="xla"), kernels.use(grouped_matmul="rime"):
            return gemm.gemm(a, b, out_dtype=jnp.bfloat16)

    def inner_xla_dot(a, b):
        with kernels.use(grouped_matmul="xla"):
            return xla_products.xla_dot(a, b)

    def inner_xla_norm_numpy(a):
        return norms.rms_normalized(a, host_scale, 1e-6, jnp.bfloat16, scale_offset=False,
                                    scale_after_cast=False, fp32_statistics=True, implementation="xla")

    with compiling_for("sm90", mesh):
        inner_lowered = jax.jit(_inner_xla_only).lower(x, x)
        inner_compiled = options.program(inner_xla_mixed).compiled(x, w, sizes)
        direct_compiled = jax.jit(inner_xla_mixed).lower(x, w, sizes).compile()
        xla_only_arms = {
            "grad": jax.jit(jax.grad(_inner_xla_grad, argnums=(0, 1))).lower(x, x).compile(),
            "vmap_grad": jax.jit(jax.vmap(jax.grad(_inner_xla_grad, argnums=(0, 1)))).lower(xb, xb).compile(),
            "vmap_grad_unbatched_rhs": jax.jit(
                jax.vmap(jax.grad(_inner_xla_grad, argnums=(0, 1)), in_axes=(0, None))
            ).lower(xb, x).compile(),
            "vmap_paired": jax.jit(jax.vmap(_inner_xla_only)).lower(xb, xb).compile(),
            "vmap_unbatched_rhs": jax.jit(
                jax.vmap(_inner_xla_only, in_axes=(0, None))
            ).lower(xb, x).compile(),
            "vmap_xla_dot": jax.jit(jax.vmap(inner_xla_dot)).lower(xb, xb).compile(),
            "norm_numpy": jax.jit(inner_xla_norm_numpy).lower(x).compile(),
        }
        override_compiled = jax.jit(inner_overridden).lower(x, x).compile()
    with generation.assumed("sm90", rime=True):
        rime_pjrt_lowered = jax.jit(_inner_xla_only).lower(x, x)
    assert "stablehlo.composite" not in lowered_mod.operations(rime_pjrt_lowered)
    for compiled in (inner_compiled, direct_compiled):
        (mod,) = hlo.compiled_modules(compiled)
        calls = [op for op in hlo.instructions(mod) if op.custom_call_target == "__rime$kernel"]
        assert len(calls) == 2, calls
        assert not any(op.opcode == "call" for op in hlo.instructions(mod))
    assert not lowered_mod.reached_operations(inner_lowered, lowered_mod.rime_launch)
    failures = {
        name: [(op.computation, op.name)
               for op in hlo.instructions(hlo.compiled_modules(compiled)[0])
               if op.custom_call_target == "__rime$kernel"]
        for name, compiled in xla_only_arms.items()
    }
    assert not any(failures.values()), failures
    (override_mod,) = hlo.compiled_modules(override_compiled)
    assert any(op.custom_call_target == "__rime$kernel" for op in hlo.instructions(override_mod))

    # Multi-device Explicit mesh preserves both call-scoped XLA choice and shard-local lowering
    # with zero cross-device collectives, and separates Explicit TP contraction reductions outside
    # the marked local dot so `P(None, 'tp') @ P('tp', None)` stays on XLA too (row 20502).
    from jax.sharding import AxisType
    from sharded import collective_axes

    exp_mesh = Mesh(np.array(generation.compile_only_gpus("sm90", 2)), ("data",),
                    axis_types=(AxisType.Explicit,))
    x_exp = jax.ShapeDtypeStruct((256, 256), jnp.bfloat16,
                                 sharding=NamedSharding(exp_mesh, PartitionSpec("data", None)))
    w_exp = jax.ShapeDtypeStruct((256, 256), jnp.bfloat16,
                                 sharding=NamedSharding(exp_mesh, PartitionSpec()))
    with generation.assumed("sm90"), jax.set_mesh(exp_mesh):
        exp_compiled = jax.jit(_inner_xla_only).lower(x_exp, w_exp).compile()
    (exp_mod,) = hlo.compiled_modules(exp_compiled)
    assert not any(op.custom_call_target == "__rime$kernel" for op in hlo.instructions(exp_mod))
    assert not collective_axes(exp_compiled, exp_mesh), collective_axes(exp_compiled, exp_mesh)


@pytest.mark.parametrize("target", ["sm90", "sm103"])
def test_a_run_naming_one_op_xla_leaves_that_op_xla_and_every_other_fusing_as_before(target):
    """A run-wide choice of XLA for one op (`kernels.use(rms_norm="xla")` around the compile) keeps that op,
    forward and backward, on XLA's arithmetic, its operations marked for Rime's Stage 5 fusion to leave
    (`selection.portable`), while every other kernel stays Rime's (an sm90's plain product beside it, which
    its Stage 5 takes); and a choice no op of the program reads (`ssd="xla"`, no scan) compiles the program as
    no choice does."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.sharding import Mesh, NamedSharding, PartitionSpec
    from kernel_compile import compiling_for

    from dew.nn import norms
    from dew.nn.kernels import lowered as lowered_mod, options
    from dew.telemetry import hlo

    mesh = Mesh(np.array(generation.compile_only_gpus(target, 1)), ("data",))
    whole = NamedSharding(mesh, PartitionSpec())
    x = jax.ShapeDtypeStruct((256, 256), jnp.bfloat16, sharding=whole)
    scale = jax.ShapeDtypeStruct((256,), jnp.bfloat16, sharding=whole)
    w = jax.ShapeDtypeStruct((256, 256), jnp.bfloat16, sharding=whole)

    def normed(x, scale):
        return jnp.sum(norms.rms_normalized(x, scale, 1e-6, jnp.bfloat16, scale_offset=False,
                                            scale_after_cast=False, fp32_statistics=True).astype(jnp.float32))

    def step(x, scale, w):
        return jax.grad(normed, argnums=(0, 1))(x, scale), x @ w

    def compiled(**named):
        with compiling_for(target, mesh), kernels.use(**named):
            lowered = jax.jit(step).lower(x, scale, w)
            (module,) = hlo.compiled_modules(options.program(step).compiled(x, scale, w))
        ops = list(hlo.instructions(module))
        return lowered, ops, sum(op.custom_call_target == "__rime$kernel" for op in ops)

    plain, plain_ops, plain_kernels = compiled()
    launched = [call.name for call in lowered_mod.kernel_calls(plain) if call.name.startswith("row_norm")]
    assert {"row_norm_fwd", "row_norm_bwd"} <= set(launched), launched
    assert not any(op.opcode == "rsqrt" for op in plain_ops)
    _, named_ops, named_kernels = compiled(rms_norm="xla")
    # The named norm is XLA's both ways, its launches gone; every other kernel still Rime's: an sm90's
    # product, which its Stage 5 takes (an sm103's at this shape it leaves to XLA with no choice named).
    assert any(op.opcode == "rsqrt" for op in named_ops)
    assert plain_kernels - len(launched) <= named_kernels < plain_kernels, (named_kernels, plain_kernels,
                                                                           launched)
    assert target != "sm90" or named_kernels > 0
    _, unread_ops, _ = compiled(ssd="xla")
    assert (sorted((op.opcode, op.custom_call_target or "") for op in unread_ops)
            == sorted((op.opcode, op.custom_call_target or "") for op in plain_ops))


def test_explicit_tp_xla_passthrough_and_gemm_t():
    """Explicit TP contractions (`P(None,'tp') @ P('tp',None)`, `gemm.gemm_t` on `P('tp',None)`, and
    2D `P('fsdp','tp') @ P('tp','fsdp')`) keep local dots marked `rime_no_fusion` and run
    `jax.lax.psum` outside it (row 20502)."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec
    from sharded import collective_axes

    from dew.nn.kernels import gemm
    from dew.telemetry import hlo

    def inner_xla_gemm_t(a, b):
        with kernels.use(grouped_matmul="xla"):
            return gemm.gemm_t(a, b, None, out_dtype=jnp.bfloat16)

    tp_mesh = Mesh(np.array(generation.compile_only_gpus("sm103", 2)), ("tp",),
                   axis_types=(AxisType.Explicit,))
    x_tp = jax.ShapeDtypeStruct((256, 256), jnp.bfloat16,
                                sharding=NamedSharding(tp_mesh, PartitionSpec(None, "tp")))
    w_tp = jax.ShapeDtypeStruct((256, 256), jnp.bfloat16,
                                sharding=NamedSharding(tp_mesh, PartitionSpec("tp", None)))
    lhs_t = jax.ShapeDtypeStruct((512, 256), jnp.bfloat16,
                                 sharding=NamedSharding(tp_mesh, PartitionSpec("tp", None)))
    rep_tp = jax.ShapeDtypeStruct((256, 256), jnp.bfloat16,
                                  sharding=NamedSharding(tp_mesh, PartitionSpec()))
    with generation.assumed("sm103"), jax.set_mesh(tp_mesh):
        tp_compiled = jax.jit(_inner_xla_only).lower(x_tp, w_tp).compile()
        tp_grad_compiled = jax.jit(jax.grad(_inner_xla_grad, argnums=(0, 1))).lower(x_tp, w_tp).compile()
        tp_t_compiled = jax.jit(inner_xla_gemm_t).lower(lhs_t, lhs_t).compile()
        onesided_l = jax.jit(_inner_xla_only).lower(x_tp, rep_tp).compile()
        onesided_r = jax.jit(_inner_xla_only).lower(rep_tp, w_tp).compile()
    for compiled in (tp_compiled, tp_grad_compiled, tp_t_compiled, onesided_l, onesided_r):
        (tp_mod,) = hlo.compiled_modules(compiled)
        assert not any(op.custom_call_target == "__rime$kernel" for op in hlo.instructions(tp_mod))
    assert collective_axes(tp_compiled, tp_mesh) == {("all-reduce", frozenset({"tp"}))}
    assert collective_axes(tp_t_compiled, tp_mesh) == {("all-reduce", frozenset({"tp"}))}

    ft_mesh = Mesh(np.array(generation.compile_only_gpus("sm103", 4)).reshape(2, 2), ("fsdp", "tp"),
                   axis_types=(AxisType.Explicit, AxisType.Explicit))
    x_ft = jax.ShapeDtypeStruct((256, 256), jnp.bfloat16,
                                sharding=NamedSharding(ft_mesh, PartitionSpec("fsdp", "tp")))
    w_ft = jax.ShapeDtypeStruct((256, 256), jnp.bfloat16,
                                sharding=NamedSharding(ft_mesh, PartitionSpec("tp", "fsdp")))
    x_free_tp = jax.ShapeDtypeStruct((256, 256), jnp.bfloat16,
                                     sharding=NamedSharding(tp_mesh, PartitionSpec("tp", None)))
    w_free_tp = jax.ShapeDtypeStruct((256, 256), jnp.bfloat16,
                                     sharding=NamedSharding(tp_mesh, PartitionSpec(None, "tp")))
    with generation.assumed("sm103"), jax.set_mesh(ft_mesh):
        ft_compiled = jax.jit(_inner_xla_only).lower(x_ft, w_ft).compile()
        ft_grad_compiled = jax.jit(jax.grad(_inner_xla_grad, argnums=(0, 1))).lower(x_ft, w_ft).compile()
        ft_dx_shape, ft_dw_shape = jax.eval_shape(
            jax.grad(_inner_xla_grad, argnums=(0, 1)), x_ft, w_ft)
    with generation.assumed("sm103"), jax.set_mesh(tp_mesh):
        free_compiled = jax.jit(_inner_xla_only).lower(x_free_tp, w_free_tp).compile()
        free_grad_compiled = jax.jit(
            jax.grad(_inner_xla_grad, argnums=(0, 1))
        ).lower(x_free_tp, w_free_tp).compile()
        free_dx_shape, free_dw_shape = jax.eval_shape(
            jax.grad(_inner_xla_grad, argnums=(0, 1)), x_free_tp, w_free_tp)
    for compiled in (ft_compiled, ft_grad_compiled, free_compiled, free_grad_compiled):
        (mod,) = hlo.compiled_modules(compiled)
        assert not any(op.custom_call_target == "__rime$kernel" for op in hlo.instructions(mod))
    assert ft_dx_shape.sharding.spec == x_ft.sharding.spec and ft_dw_shape.sharding.spec == w_ft.sharding.spec
    assert free_dx_shape.sharding.spec == x_free_tp.sharding.spec
    assert free_dw_shape.sharding.spec == w_free_tp.sharding.spec


_EXPLICIT_ALIGNMENT_SCRIPT = """
import json, jax, jax.numpy as jnp, numpy as np
from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec
from dew import kernels
from dew.nn import sharding
from dew.nn.kernels import gemm, lowered, xla_products

devs = np.array(jax.devices()[:4])
m2 = Mesh(devs.reshape(2, 2), ("fsdp", "tp"), axis_types=(AxisType.Explicit, AxisType.Explicit))
df = Mesh(devs.reshape(2, 2), ("data", "fsdp"), axis_types=(AxisType.Explicit, AxisType.Explicit))
tp = Mesh(devs[:2], ("tp",), axis_types=(AxisType.Explicit,))
rng = np.random.default_rng(7)
mk = lambda *s: jnp.asarray(rng.integers(-4, 5, size=s) / 4.0, jnp.bfloat16)
a2, b2, dead2, c2 = mk(16, 16), mk(16, 16), mk(16, 16), mk(16, 16)
a3, b3 = mk(8, 4, 8), mk(8, 8, 4)
cot2 = jnp.asarray(rng.integers(-4, 5, size=(16, 16)) / 4.0, jnp.float32)
cot_p0 = jnp.asarray(rng.integers(-4, 5, size=(16, 16)) / 4.0, jnp.float32)
cot_p1 = jnp.asarray(rng.integers(-4, 5, size=(16, 16)) / 4.0, jnp.float32)
put = lambda arr, m, *spec: jax.device_put(arr, NamedSharding(m, PartitionSpec(*spec)))
def fgemm(x, w):
    with kernels.use(grouped_matmul="xla"):
        return gemm.gemm(x, w, out_dtype=jnp.bfloat16)
fgrad = lambda x, w, ct: jax.grad(lambda p, q: jnp.sum(fgemm(p, q).astype(jnp.float32) * ct), (0, 1))(x, w)
def fbatched(x, w):
    with kernels.use(grouped_matmul="xla"):
        return xla_products.xla_contracted_dot(x, w, dimension_numbers=(((2,), (1,)), ((0,), (0,))))
def fred(x, w, dead, ct, force=True):
    def loss(p, q, d):
        gq = sharding.gathered_over(q, PartitionSpec("fsdp", None), "fsdp")
        gd = sharding.gathered_over(d, PartitionSpec("fsdp", None), "fsdp")
        call = lambda: gemm.gemm(p, gq, paired=gd, out_dtype=jnp.bfloat16,
                                 out_dtypes=(jnp.bfloat16, jnp.bfloat16))[0]
        if force:
            with kernels.use(grouped_matmul="xla"):
                return jnp.sum(call().astype(jnp.float32) * ct)
        return jnp.sum(call().astype(jnp.float32) * ct)
    return jax.grad(loss, (0, 1, 2))(x, w, dead)
def fled_paired(x, w0, w1, c0, c1):
    def loss(p, q0, q1):
        gp = sharding.gathered_over(p, PartitionSpec("fsdp", None), "fsdp")
        with kernels.use(grouped_matmul="xla"):
            y0, y1 = gemm.gemm(gp, q0, paired=q1, out_dtype=jnp.bfloat16,
                               out_dtypes=(jnp.bfloat16, jnp.bfloat16))
        return jnp.sum(y0.astype(jnp.float32) * c0 + y1.astype(jnp.float32) * c1)
    return jax.grad(loss, (0, 1, 2))(x, w0, w1)
ref_mm = a2.astype(jnp.float32) @ b2.astype(jnp.float32)
ref_g = jax.grad(lambda p, q: jnp.sum((p.astype(jnp.float32) @ q.astype(jnp.float32)) * cot2), (0, 1))(a2, b2)
ref_p = jax.grad(lambda p, q0, q1: jnp.sum(
    (p.astype(jnp.float32) @ q0.astype(jnp.float32)) * cot_p0
    + (p.astype(jnp.float32) @ q1.astype(jnp.float32)) * cot_p1),
    (0, 1, 2))(a2, b2, c2)
ref_pr = jax.grad(lambda p, q0, q1: jnp.sum(
    (p.astype(jnp.float32) @ q0.astype(jnp.float32)) * cot_p0
    + (p.astype(jnp.float32) @ q1.astype(jnp.float32)) * cot_p1),
    (0, 1, 2))(a2, c2, b2)
ref_bmm = jax.lax.dot_general(a3.astype(jnp.float32), b3.astype(jnp.float32), (((2,), (1,)), ((0,), (0,))))
with jax.set_mesh(m2):
    c2_m2 = put(cot2, m2)
    cp0_m2, cp1_m2 = put(cot_p0, m2), put(cot_p1, m2)
    rev_out = jax.jit(fgemm)(put(a2, m2, None, ("fsdp", "tp")), put(b2, m2, ("tp", "fsdp"), None))
    ft_out = jax.jit(fgemm)(put(a2, m2, "fsdp", "tp"), put(b2, m2, "tp", "fsdp"))
    ft_g = jax.jit(fgrad)(put(a2, m2, "fsdp", "tp"), put(b2, m2, "tp", "fsdp"), c2_m2)
    b_rev = jax.jit(fbatched)(put(a3, m2, ("fsdp", "tp"), None, None),
                              put(b3, m2, ("tp", "fsdp"), None, None))
    red_g = jax.jit(fred)(put(a2, m2, "fsdp", None), put(b2, m2, "fsdp", None),
                          put(dead2, m2, "fsdp", None), c2_m2)
    rep_g = jax.jit(fred)(put(a2, m2), put(b2, m2, "fsdp", None), put(dead2, m2, "fsdp", None), c2_m2)
    lp_g = jax.jit(fled_paired)(put(a2, m2, "fsdp", None), put(b2, m2, None, "fsdp"), put(c2, m2),
                                cp0_m2, cp1_m2)
    lr_g = jax.jit(fled_paired)(put(a2, m2, "fsdp", None), put(c2, m2), put(b2, m2, None, "fsdp"),
                                cp0_m2, cp1_m2)
    lp_ops = lowered.operations(jax.jit(fled_paired).lower(
        put(a2, m2, "fsdp", None), put(b2, m2, None, "fsdp"), put(c2, m2), cp0_m2, cp1_m2))
    lr_ops = lowered.operations(jax.jit(fled_paired).lower(
        put(a2, m2, "fsdp", None), put(c2, m2), put(b2, m2, None, "fsdp"), cp0_m2, cp1_m2))
with jax.set_mesh(df):
    df_g = jax.jit(lambda p, q, d, ct: fred(p, q, d, ct, False))(
        put(a2, df, ("data", "fsdp"), None), put(b2, df, "fsdp", None),
        put(dead2, df, "fsdp", None), put(cot2, df))
with jax.set_mesh(tp):
    b_one = jax.jit(fbatched)(put(a3, tp, "tp", None, None), put(b3, tp))
    free_out = jax.jit(fgemm)(put(a2, tp, "tp", None), put(b2, tp, None, "tp"))
    free_g = jax.jit(fgrad)(put(a2, tp, "tp", None), put(b2, tp, None, "tp"), put(cot2, tp))
err = lambda x, y: float(np.max(np.abs(np.asarray(x, np.float32) - np.asarray(y, np.float32))))
print(json.dumps({
    "errs": {
        "rev": err(rev_out, ref_mm), "ft": err(ft_out, ref_mm), "b1": err(b_one, ref_bmm),
        "br": err(b_rev, ref_bmm), "fr": err(free_out, ref_mm),
        "ft0": err(ft_g[0], ref_g[0]), "ft1": err(ft_g[1], ref_g[1]),
        "red0": err(red_g[0], ref_g[0]), "red1": err(red_g[1], ref_g[1]),
        "rep0": err(rep_g[0], ref_g[0]), "rep1": err(rep_g[1], ref_g[1]),
        "df0": err(df_g[0], ref_g[0]), "df1": err(df_g[1], ref_g[1]),
        "fr0": err(free_g[0], ref_g[0]), "fr1": err(free_g[1], ref_g[1]),
        "lp0": err(lp_g[0], ref_p[0]), "lp1": err(lp_g[1], ref_p[1]), "lp2": err(lp_g[2], ref_p[2]),
        "lr0": err(lr_g[0], ref_pr[0]), "lr1": err(lr_g[1], ref_pr[1]), "lr2": err(lr_g[2], ref_pr[2]),
    },
    "dead": [float(np.max(np.abs(np.asarray(red_g[2], np.float32)))),
             float(np.max(np.abs(np.asarray(rep_g[2], np.float32)))),
             float(np.max(np.abs(np.asarray(df_g[2], np.float32))))],
    "paired_ar": [lp_ops.count("stablehlo.all_reduce"), lr_ops.count("stablehlo.all_reduce")],
    "specs": [list(g.sharding.spec) for g in (
        ft_g[0], ft_g[1], red_g[0], red_g[1], red_g[2], rep_g[0], rep_g[1], rep_g[2],
        df_g[0], df_g[1], df_g[2], lp_g[0], lp_g[1], lp_g[2], lr_g[0], lr_g[1], lr_g[2],
        free_g[0], free_g[1])],
}))
"""


def test_explicit_contraction_alignment_numerics(tmp_path):
    """Non-uniform 4-device Explicit numerical verification of `contracted_placement` and `as_given`
    against unsharded references: reversed compound axes, batched dots, 2D Explicit products, mixed
    data+FSDP and replicated reduced weights, paired orders, and free-axis collision gradients."""
    from process_support import fresh

    got = fresh(_EXPLICIT_ALIGNMENT_SCRIPT, cache_dir=tmp_path / "cache", platforms="cpu",
                variables={"CUDA_VISIBLE_DEVICES": ""},
                flags="--xla_force_host_platform_device_count=4")
    assert all(v <= 0.0625 for v in got["errs"].values()), got
    assert got["dead"] == [0.0, 0.0, 0.0], got
    assert got["paired_ar"] == [0, 0], got
    assert got["specs"] == [
        ["fsdp", "tp"], ["tp", "fsdp"], ["fsdp", None], ["fsdp", None], ["fsdp", None],
        [None, None], ["fsdp", None], ["fsdp", None],
        [["data", "fsdp"], None], ["fsdp", None], ["fsdp", None],
        ["fsdp", None], [None, "fsdp"], [None, None], ["fsdp", None], [None, None], [None, "fsdp"],
        ["tp", None], [None, "tp"],
    ], got
