"""`dew.nn.kernels.templates.gemm`'s Triton, Mosaic GPU and TPU launches, interpreted on the CPU, held
to check 1 against `lax.ragged_dot` between the same hooks and casts; their CUDA and TPU lowerings."""

import dataclasses
import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import runs
from jax.sharding import Mesh
from reference_error import assert_as_exact, with_gradients

from dew.nn.kernels import gemm, generation, product
from dew.nn.kernels.hooks import Hook, Side

pytestmark = pytest.mark.kernel

SIZES = (0, 70, 1, 129, 100, 0)
ROWS, DEPTH, WIDTH = 307, 128, 128
ROUTED = sum(SIZES)
SEEDS = 8
"""Each site's declared draws (`reference_error.seeds_for` of the plain program), sized paired with the
kernel's arm on armada at sites held one program bitwise to another before the gate's parity rule."""


def _wide(x):
    return x.astype(jnp.promote_types(x.dtype, jnp.float32))


def normed(x, mean_square, weight):
    """An RMS norm's apply as a prologue: rows scaled by their inverse root, depth by the weight."""
    return (_wide(x) * jax.lax.rsqrt(mean_square)[:, None] * weight[None, :]).astype(x.dtype)


def normed_broadcast(x, mean_square, weight):
    """`normed` with the mean square a `[rows, 1]` column, broadcast by its dimension of one."""
    return (_wide(x) * jax.lax.rsqrt(mean_square) * weight[None, :]).astype(x.dtype)


def gated(gate, up):
    """SwiGLU's product as the down projection's prologue, rounded where the reference rounds it."""
    activated = jax.nn.silu(_wide(gate)).astype(gate.dtype)
    return (_wide(activated) * _wide(up)).astype(gate.dtype)


def casted(x, scale):
    """A prologue returning fp32 from 16-bit rows: the template rounds it to the rows' dtype."""
    return _wide(x) * scale[None, :]


def _kernel_gradient(h, dy, sizes):
    """Each group's rows transposed times its cotangent rows, summed wide (a dense call's whole rows, its one
    group, where `sizes` is None): the kernel gradient the template stands for."""
    wide = jnp.promote_types(h.dtype, jnp.float32)
    h, dy = h.astype(wide), dy.astype(wide)
    if sizes is None:
        return jnp.dot(h.T, dy, preferred_element_type=wide)[None]
    matrices = jnp.zeros((len(sizes), h.shape[1], dy.shape[1]), wide)
    return jax.vjp(lambda m: jax.lax.ragged_dot(h, m, jnp.asarray(sizes), preferred_element_type=wide),
                   matrices)[1](dy)[0]


def biased(acc, bias):
    return acc + bias[None, :]


def biased_row(acc, bias):
    """`biased` with the bias a `[1, width]` row."""
    return acc + bias


def scaled(acc, scale):
    return acc * scale[None, :]


def scaled_rows(acc, scale):
    return acc * scale[:, None]


def doubled(acc):
    return acc, acc * 2


@dataclasses.dataclass(frozen=True)
class Case:
    """One call of the template: its hooks, their sides (`hooks.Side`) from the drawn inputs, its outputs."""
    prologue: object = None
    prologue_sides: object = lambda x, w, ms, nw, b, u, s: ()
    epilogue: object = None
    epilogue_sides: object = lambda x, w, ms, nw, b, u, s: ()
    out_dtypes: tuple = (jnp.bfloat16,)
    dense: bool = False


CASES = {
    "plain": Case(),
    "norm and bias": Case(normed, lambda x, w, ms, nw, b, u, s: (Side(ms, ("rows",)), Side(nw, ("depth",))),
                          biased, lambda x, w, ms, nw, b, u, s: (Side(b, ("columns",)),)),
    "gated prologue": Case(gated, lambda x, w, ms, nw, b, u, s: (Side(u, ("rows", "depth")),)),
    "cast prologue": Case(casted, lambda x, w, ms, nw, b, u, s: (Side(s, ("depth",)),)),
    "broadcast axes": Case(normed_broadcast,
                           lambda x, w, ms, nw, b, u, s: (Side(ms[:, None], ("rows", None)),
                                                          Side(nw, ("depth",))),
                           biased_row, lambda x, w, ms, nw, b, u, s: (Side(b[None, :], (None, "columns")),)),
    "scaled": Case(epilogue=scaled, epilogue_sides=lambda x, w, ms, nw, b, u, s: (Side(s, ("columns",)),),
                   out_dtypes=(jnp.float32,)),
    # Each row its own scale (routing weights'): a cooperative consumer reads its half's rows of it.
    "row scaled": Case(epilogue=scaled_rows,
                       epilogue_sides=lambda x, w, ms, nw, b, u, s: (Side(ms, ("rows",)),)),
    "two outputs": Case(epilogue=doubled, out_dtypes=(jnp.bfloat16, jnp.float32)),
    "wide output": Case(out_dtypes=(jnp.float32,)),
    "dense": Case(out_dtypes=(jnp.float32,), dense=True),
    "dense norm and bias": Case(normed,
                                lambda x, w, ms, nw, b, u, s: (Side(ms, ("rows",)), Side(nw, ("depth",))),
                                biased, lambda x, w, ms, nw, b, u, s: (Side(b, ("columns",)),), dense=True),
    "dense scaled": Case(epilogue=scaled,
                         epilogue_sides=lambda x, w, ms, nw, b, u, s: (Side(s, ("columns",)),),
                         out_dtypes=(jnp.float32,), dense=True),
    "dense two outputs": Case(epilogue=doubled, out_dtypes=(jnp.bfloat16, jnp.float32), dense=True),
}


def _draw(seed):
    rng = np.random.default_rng(seed)
    return (jnp.asarray(rng.normal(size=(ROWS, DEPTH)), jnp.bfloat16),
            jnp.asarray(rng.normal(size=(len(SIZES), DEPTH, WIDTH)) / np.sqrt(DEPTH), jnp.float32),
            jnp.asarray(rng.uniform(0.5, 2.0, size=(ROWS,)), jnp.float32),
            jnp.asarray(rng.normal(size=(DEPTH,)), jnp.float32),
            jnp.asarray(rng.normal(size=(WIDTH,)), jnp.float32),
            jnp.asarray(rng.normal(size=(ROWS, DEPTH)), jnp.bfloat16),
            jnp.asarray(rng.uniform(0.5, 1.5, size=(DEPTH,)), jnp.float32),
            jnp.asarray(rng.normal(size=(ROWS, WIDTH)), jnp.float32))


def _dew(case, **kw):
    def run(x, w, ms, nw, b, u, s):
        drawn = (x, w, ms, nw, b, u, s)
        outs = gemm.gemm(x, w[1] if case.dense else w, None if case.dense else jnp.asarray(SIZES),
                             prologue=Hook(case.prologue, case.prologue_sides(*drawn)),
                             epilogue=Hook(case.epilogue, case.epilogue_sides(*drawn)),
                             out_dtype=case.out_dtypes[0],
                             out_dtypes=case.out_dtypes if len(case.out_dtypes) > 1 else None, **kw)
        return outs if isinstance(outs, tuple) else (outs,)
    return run


def _rounded_through(array, dtype):
    """`array` rounded to `dtype` in value, its gradient passed straight through: a truth's operand rounded
    as the law rounds it (the compute dtype's), nothing else."""
    return array + jax.lax.stop_gradient(array.astype(dtype).astype(array.dtype) - array)


def _plain(case, *, truth: bool = False):
    """The program the template stands for.
    As `truth`, on float64 inputs: the operands rounded as the program does (forward only), no more."""
    def operand(array, dtype):
        return _rounded_through(array, dtype) if truth else array.astype(dtype).astype(array.dtype)

    def run(x, w, ms, nw, b, u, s):
        drawn, h = (x, w, ms, nw, b, u, s), x
        if case.prologue is not None:
            h = operand(case.prologue(x, *(side.value for side in case.prologue_sides(*drawn))), jnp.bfloat16)
        wide = jnp.promote_types(x.dtype, jnp.float32)
        matrix = operand(w, jnp.bfloat16).astype(h.dtype)
        if case.dense:
            acc = jnp.dot(h, matrix[1], preferred_element_type=wide)
        else:
            acc = jax.lax.ragged_dot(h, matrix, jnp.asarray(SIZES), preferred_element_type=wide)
        if case.epilogue is not None:
            acc = case.epilogue(acc, *(side.value for side in case.epilogue_sides(*drawn)))
        outs = acc if isinstance(acc, tuple) else (acc,)
        dtypes = (jnp.float64,) * len(outs) if truth else case.out_dtypes
        return tuple(out.astype(dtype) for out, dtype in zip(outs, dtypes, strict=True))
    return run


def _gradient_draw(case: Case, base=None):
    """`base`'s draw (`_draw` by default) of a case's inputs with a cotangent for each of its outputs, in the
    output's dtype, so each arm and the float64 truth pull back the same values."""
    def draw(seed):
        rng = np.random.default_rng(seed + 1000)
        cotangents = tuple(jnp.asarray(rng.normal(size=(ROWS, WIDTH)), dtype) for dtype in case.out_dtypes)
        return (*(base or _draw)(seed)[:7], cotangents)
    return draw


def _gradients(run):
    """`run`'s outputs and every input's gradient under the drawn cotangents (`with_gradients`)."""
    return with_gradients(lambda *operands: tuple(run(*operands)))


GRADIENT_CELLS = [
    *((case, name) for case in ("gated prologue", "cast prologue", "broadcast axes")
      for name in ("sm80", "sm90", "v5e")),
    ("norm and bias", "sm80"), ("norm and bias", "sm90"), ("dense norm and bias", "v5e"),
    ("scaled", "sm80"), ("scaled", "v5e"), ("dense scaled", "sm90"),
    ("two outputs", "sm90"), ("two outputs", "v5e"), ("dense two outputs", "sm80"), ("wide output", "sm90")]
"""`CASES` with hooks or a wide output on the gate's arms, a covering of their pairs: each prologue (its one
case on every arm), each epilogue, a dense and a grouped product and an fp32 output on every arm, 19 cells
where their product took 30."""


@pytest.mark.parametrize(("case", "generation_name"),
                         [pytest.param(case, name, marks=runs(name)) for case, name in GRADIENT_CELLS],
                         ids=[f"{case}-{name}" for case, name in GRADIENT_CELLS])
def test_the_templates_gradients_hold_check_1(generation_name, case):
    """The template's own reverse mode against JAX's derivative of the plain program, from float64 truth.
    Gate arms: A100 Triton; H100 Mosaic GPU; v5e Mosaic TPU, the launches a v6e runs at other tiles."""
    spec = CASES[case]
    with generation.assumed(generation_name):
        assert_as_exact(_gradients(_dew(spec, interpret_on_cpu=True)), _gradients(_plain(spec)),
                        _gradient_draw(spec), f"{case} gradients on {generation_name}", seeds=SEEDS,
                        truth_fn=_gradients(_plain(spec, truth=True)))


def test_a_named_kernels_derivative_pulled_after_its_block_holds_check_1():
    """`generation.chosen(grouped_matmul='xla')`, as MoE's implementation='xla' scopes only its own call."""
    sizes = jnp.asarray(SIZES)

    def draw(seed):
        rng = np.random.default_rng(seed)
        return (jnp.asarray(rng.normal(size=(ROWS, DEPTH)), jnp.bfloat16),
                jnp.asarray(rng.normal(size=(len(SIZES), DEPTH, WIDTH)), jnp.bfloat16),
                jnp.asarray(rng.normal(size=(ROWS, WIDTH)), jnp.bfloat16))

    def dew(x, w, cotangent):
        with generation.chosen(grouped_matmul="xla"):
            y, pull = jax.vjp(lambda x, w: gemm.gemm(x, w, sizes, out_dtype=jnp.bfloat16), x, w)
        return (y, *pull(cotangent))

    def plain(x, w, cotangent, wide=jnp.float32):
        def product(x, w):
            return jax.lax.ragged_dot(x.astype(wide), w.astype(wide), sizes).astype(cotangent.dtype)
        y, pull = jax.vjp(product, x, w)
        return (y, *pull(cotangent))

    with generation.assumed("sm80"):
        assert_as_exact(dew, jax.jit(plain), draw, "named kernel's pullback", seeds=SEEDS,
                        truth_fn=functools.partial(plain, wide=jnp.float64))


@pytest.mark.mesh(devices=8)
def test_explicit_column_sharded_grouped_gemm_t_group_gain_values_pullbacks_and_zero_allgather():
    """Two-device Explicit column-sharded grouped `gemm.gemm_t` with `Side(gain, ('groups',))` (unequal
    per-group gains, undeclared epilogue indexing the per-group row vector `g[:, None]`, row 20828):
    callback tile and backing-buffer coordinates share `sides.gradient_side`, so forward values and
    `(x, dy, gain)` pullbacks match unsharded truth with zero `all-gather`, and native `sm103` lowering
    emits `rime.grouped_tgmm` with its fused `hook`."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec
    from reference_error import assert_rows_near

    from dew.nn.kernels.lowered import reached_operations, rime_launch
    from dew.telemetry import hlo

    rng = np.random.default_rng(20828)
    x = jnp.asarray(rng.integers(-2, 3, (ROWS, DEPTH)), jnp.float32)
    dy = jnp.asarray(rng.integers(-2, 3, (ROWS, 128)), jnp.float32)
    sizes = jnp.asarray(SIZES, jnp.int32)
    gains = jnp.asarray([1.25, -0.5, 2.0, 0.75, -1.5, 1.75][:len(SIZES)], jnp.float32)

    def scale_by_group(dw, g):
        assert g.ndim == 1 and g.shape[0] == dw.shape[0], (dw.shape, g.shape)
        return (dw * g[:, None]).astype(jnp.float32)

    def ref_loss(x_, dy_, g_):
        dw = _kernel_gradient(x_, dy_, SIZES)
        out = (dw * g_[:, None, None]).astype(jnp.float32)
        weights = ((jnp.arange(out.size, dtype=jnp.float32) % 9) - 4.0).reshape(out.shape) * 0.125
        return jnp.sum(out * weights), out

    (_, want_out), want_grads = jax.value_and_grad(
        ref_loss, argnums=(0, 1, 2), has_aux=True
    )(x, dy, gains)

    def sharded_run(x_, dy_, g_):
        hook = Hook(scale_by_group, (Side(g_, ("groups",)),))
        return gemm.gemm_t(
            x_, dy_, sizes, out_dtype=jnp.float32, epilogue=hook, interpret_on_cpu=True
        )

    def sharded_loss(x_, dy_, g_):
        out = sharded_run(x_, dy_, g_)
        weights = ((jnp.arange(out.size, dtype=jnp.float32) % 9) - 4.0).reshape(out.shape) * 0.125
        return jnp.sum(out * weights), out

    mesh = Mesh(np.asarray(jax.devices()[:2]), ("tensor",), axis_types=(AxisType.Explicit,))
    with jax.set_mesh(mesh), generation.assumed("sm103"):
        x_s = jax.device_put(x, NamedSharding(mesh, PartitionSpec()))
        dy_s = jax.device_put(dy, NamedSharding(mesh, PartitionSpec(None, "tensor")))
        g_s = jax.device_put(gains, NamedSharding(mesh, PartitionSpec()))
        compiled = jax.jit(sharded_run).lower(x_s, dy_s, g_s).compile()
        (module,) = hlo.compiled_modules(compiled)
        gathers = [inst.opcode for inst in hlo.instructions(module) if inst.opcode == "all-gather"]
        assert not gathers, gathers
        (_, got_out), got_grads = jax.jit(
            jax.value_and_grad(sharded_loss, argnums=(0, 1, 2), has_aux=True)
        )(x_s, dy_s, g_s)
    assert_rows_near(got_out, want_out, "sharded_gemm_t_out", scaled=1e-5)
    for idx, (got_g, want_g) in enumerate(zip(got_grads, want_grads, strict=True)):
        got_2d = got_g[:, None] if got_g.ndim == 1 else got_g
        want_2d = want_g[:, None] if want_g.ndim == 1 else want_g
        assert_rows_near(got_2d, want_2d, f"sharded_gemm_t_grad_{idx}", scaled=1e-4)

    # Native `sm103` compile-only executable keeps the fused `rime.grouped_tgmm` kernel per shard
    # with zero post-GSPMD `all-gather`.
    gpu_devices = generation.compile_only_gpus("sm103", count=2)
    gpu_mesh = Mesh(np.asarray(gpu_devices), ("tensor",), axis_types=(AxisType.Explicit,))
    with (jax.set_mesh(gpu_mesh), generation.assumed("sm103"),
          generation.chosen(grouped_matmul="rime")):
        repl = NamedSharding(gpu_mesh, PartitionSpec())
        col = NamedSharding(gpu_mesh, PartitionSpec(None, "tensor"))
        x_g = jax.ShapeDtypeStruct(x.shape, jnp.bfloat16, sharding=repl)
        dy_g = jax.ShapeDtypeStruct(dy.shape, jnp.bfloat16, sharding=col)
        g_g = jax.ShapeDtypeStruct(gains.shape, gains.dtype, sharding=repl)
        s_g = jax.ShapeDtypeStruct(sizes.shape, sizes.dtype, sharding=repl)
        native_low = jax.jit(
            lambda x_, dy_, g_, s_: gemm.gemm_t(
                x_, dy_, s_, out_dtype=jnp.float32, precision=jax.lax.Precision.DEFAULT,
                epilogue=Hook(scale_by_group, (Side(g_, ("groups",)),)),
            )
        ).lower(x_g, dy_g, g_g, s_g)
        tgmm_hooks = reached_operations(
            native_low,
            lambda op: (str(op.attributes["composite_attributes"])
                        if rime_launch(op) == "rime.grouped_tgmm" else None),
        )
        assert tgmm_hooks and any("hook" in attrs for attrs in tgmm_hooks), tgmm_hooks
        native_compiled = native_low.compile()
        (native_mod,) = hlo.compiled_modules(native_compiled)
        native_insts = list(hlo.instructions(native_mod))
        assert any(op.custom_call_target == "__rime$kernel" for op in native_insts)
        assert not any(op.opcode == "all-gather" for op in native_insts)

    _assert_explicit_side_driven_gemm_t_vjp(mesh)


def _assert_explicit_side_driven_gemm_t_vjp(mesh):
    """Replicated `lhs`/`rhs` with an Explicit column-sharded epilogue side (`P(None, None, 'tensor')`)
    share one derived cell placement across mapped primal and portable derivatives (`jax.vjp` and
    `jax.jvp`, dense and grouped, row 20945)."""
    from jax.sharding import NamedSharding, PartitionSpec
    from reference_error import assert_rows_near

    from dew.telemetry import hlo

    rng = np.random.default_rng(20945)
    repl = NamedSharding(mesh, PartitionSpec())
    col = NamedSharding(mesh, PartitionSpec(None, None, "tensor"))
    for label, rows_n, sizes in (("dense", 256, None), ("grouped", ROWS, jnp.asarray(SIZES, jnp.int32))):
        groups = 1 if sizes is None else len(SIZES)
        lhs = jnp.asarray(rng.integers(-2, 3, (rows_n, 256)), jnp.float32)
        rhs = jnp.asarray(rng.integers(-2, 3, (rows_n, 384)), jnp.float32)
        mom = jnp.asarray(rng.integers(-4, 5, (groups, 256, 384)), jnp.float32)

        def ref_fn(a, b, m, s=sizes):
            return (_kernel_gradient(a, b, None if s is None else SIZES) + m).astype(jnp.float32)

        def run_fn(a, b, m, s=sizes):
            return gemm.gemm_t(
                a, b, s, out_dtype=jnp.float32,
                epilogue=Hook(lambda dw, side: (dw + side).astype(jnp.float32),
                              (Side(m, ("groups", "rows", "columns")),)),
                interpret_on_cpu=True,
            )

        want_out, ref_pull = jax.vjp(ref_fn, lhs, rhs, mom)
        want_grads = ref_pull(jnp.ones_like(want_out))
        _, want_tan = jax.jvp(ref_fn, (lhs, rhs, mom), (jnp.ones_like(lhs), jnp.ones_like(rhs),
                                                        jnp.ones_like(mom)))
        with jax.set_mesh(mesh), generation.assumed("sm103"):
            a_s = jax.device_put(lhs, repl)
            b_s = jax.device_put(rhs, repl)
            m_s = jax.device_put(mom, col)
            compiled = jax.jit(run_fn).lower(a_s, b_s, m_s).compile()
            (mod,) = hlo.compiled_modules(compiled)
            assert not [i for i in hlo.instructions(mod) if i.opcode == "all-gather"]

            got_out, got_grads = jax.jit(functools.partial(_vjp_with_ones, run_fn))(a_s, b_s, m_s)
            assert got_out.sharding.spec == PartitionSpec(None, None, "tensor"), got_out.sharding
            assert got_grads[2].sharding.spec == PartitionSpec(None, None, "tensor"), got_grads[2].sharding
            _, got_tan = jax.jit(lambda a, b, m: jax.jvp(
                run_fn, (a, b, m), (jnp.ones_like(a), jnp.ones_like(b), jnp.ones_like(m)),
            ))(a_s, b_s, m_s)
            assert got_tan.sharding.spec == PartitionSpec(None, None, "tensor"), got_tan.sharding
            sg_grads = jax.jit(jax.grad(
                lambda a, b, m, s=sizes: jnp.sum(gemm.gemm_t(
                    a, b, s, out_dtype=jnp.float32,
                    epilogue=Hook(lambda dw, side: (dw + jax.lax.stop_gradient(side)).astype(jnp.float32),
                                  (Side(m, ("groups", "rows", "columns")),)),
                    interpret_on_cpu=True,
                )),
                argnums=(0, 1, 2),
            ))(a_s, b_s, m_s)
            assert np.all(np.asarray(sg_grads[2]) == 0.0), sg_grads[2]
        assert_rows_near(got_out.reshape(-1, 384), want_out.reshape(-1, 384), f"side_vjp_{label}_out",
                         scaled=1e-5)
        assert_rows_near(got_tan.reshape(-1, 384), want_tan.reshape(-1, 384), f"side_vjp_{label}_tan",
                         scaled=1e-5)
        for idx, (g, w) in enumerate(zip(got_grads, want_grads, strict=True)):
            assert_rows_near(g.reshape(-1, g.shape[-1]), w.reshape(-1, w.shape[-1]),
                             f"side_vjp_{label}_g{idx}", scaled=1e-4)

    # Sibling witness: row-sharded `lhs` `P(None, 'tensor')` with a local prologue whose portable
    # body returns replicated rows (`broadcast_to` of a replicated depth side); mapped primal and
    # portable VJP must still agree on `P(None, 'tensor', None)` from the original operands.
    lhs_p = jnp.asarray(rng.integers(-2, 3, (256, 256)), jnp.float32)
    rhs_p = jnp.asarray(rng.integers(-2, 3, (256, 128)), jnp.float32)
    depth_p = jnp.asarray(rng.integers(-3, 4, (256,)), jnp.float32)

    def pro_fn(a, b, d):
        return gemm.gemm_t(
            a, b, None, out_dtype=jnp.float32,
            prologue=Hook(lambda x_, s: jnp.broadcast_to(s[None, :], x_.shape).astype(x_.dtype),
                          (Side(d, ("depth",)),)),
            interpret_on_cpu=True,
        )

    def pro_ref(a, b, d):
        formed = jnp.broadcast_to(d[None, :], a.shape).astype(a.dtype)
        return _kernel_gradient(formed, b, None).astype(jnp.float32)

    want_po, ref_ppull = jax.vjp(pro_ref, lhs_p, rhs_p, depth_p)
    want_pg = ref_ppull(jnp.ones_like(want_po))
    with jax.set_mesh(mesh), generation.assumed("sm103"):
        ap_s = jax.device_put(lhs_p, NamedSharding(mesh, PartitionSpec(None, "tensor")))
        bp_s = jax.device_put(rhs_p, repl)
        dp_s = jax.device_put(depth_p, repl)
        got_po, got_pg = jax.jit(functools.partial(_vjp_with_ones, pro_fn))(ap_s, bp_s, dp_s)
        assert got_po.sharding.spec == PartitionSpec(None, "tensor", None), got_po.sharding
        assert got_pg[0].sharding.spec == PartitionSpec(None, "tensor"), got_pg[0].sharding
        assert got_pg[2].sharding.spec == PartitionSpec(None), got_pg[2].sharding
    assert_rows_near(got_po.reshape(-1, 128), want_po.reshape(-1, 128), "pro_repl_out", scaled=1e-5)
    for idx, (g, w) in enumerate(zip(got_pg, want_pg, strict=True)):
        g2 = g[:, None] if g.ndim == 1 else g
        w2 = w[:, None] if w.ndim == 1 else w
        assert_rows_near(g2, w2, f"pro_repl_g{idx}", scaled=1e-4)


def _vjp_with_ones(fn, *args):
    out, pull = jax.vjp(fn, *args)
    return out, pull(jnp.ones_like(out))
