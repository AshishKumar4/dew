"""`dew.nn.kernels.templates.gemm`'s Triton, Mosaic GPU and TPU launches, interpreted on the CPU, held
to check 1 against `lax.ragged_dot` between the same hooks and casts; their CUDA and TPU lowerings."""

import contextlib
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
from dew.nn.kernels._gemm import hooks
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


def _momentum(dw, momentum, decay, scale, rows):
    """A matrix's momentum updated from its kernel gradient rounded to bf16 as it is stored (`gemm.gemm_t`'s
    `Hook`): the momentum a tile beside it, its decay and the gradient's scale a value a column, each depth
    row's scale a value a row."""
    return momentum * decay + dw.astype(jnp.bfloat16).astype(jnp.float32) * scale * rows[:, None]


def _momentum_drawn(seed: int, depth: int = DEPTH, width: int = WIDTH) -> tuple:
    """A grouped kernel gradient's operands, `depth` features of rows and `width` columns of cotangent, its
    momentum update's sides and the update XLA's sums give (`_momentum` of `_kernel_gradient`), drawn small
    integers so every sum and product is exact: `(x, dy, momentum, decay, scale, rows, want)`."""
    rng = np.random.default_rng(seed)
    x = jnp.asarray(rng.integers(-2, 3, (ROWS, depth)), jnp.bfloat16)
    dy = jnp.asarray(rng.integers(-2, 3, (ROWS, width)), jnp.bfloat16)
    momentum = jnp.asarray(rng.integers(-8, 9, (len(SIZES), depth, width)), jnp.float32)
    decay, scale = (jnp.asarray(rng.integers(1, 5, width) / 8, jnp.float32) for _ in range(2))
    rows = jnp.asarray(rng.integers(1, 3, depth) / 2, jnp.float32)
    return x, dy, momentum, decay, scale, rows, _momentum(_kernel_gradient(x, dy, SIZES), momentum, decay,
                                                          scale, rows)


@pytest.mark.mesh(devices=2)
def test_a_depth_split_grouped_kernel_gradients_epilogue_runs_each_groups_matrix_on_xla():
    """A grouped kernel gradient on XLA's program (`gemm_xla.stored_through`) over an Explicit mesh splitting
    its rows' features, so its gradient lands depth-split (`P(None, 'tensor', None)`), its epilogue updating
    each matrix's momentum a tile and a depth row's scale a row: each group's matrix the epilogue's one tile
    (`sides.gradient_epilogue`), its group axis never merged with the split depth (row 17735), the gradient
    kept depth-split, bitwise the update of the gradient XLA sums."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    x, dy, momentum, decay, scale, rows, want = _momentum_drawn(17735)
    mesh = Mesh(np.asarray(jax.devices()[:2]), ("tensor",), axis_types=(AxisType.Explicit,))
    with jax.set_mesh(mesh):
        x = jax.device_put(x, NamedSharding(mesh, PartitionSpec(None, "tensor")))
        momentum = jax.device_put(momentum, NamedSharding(mesh, PartitionSpec(None, "tensor", None)))

        @jax.jit
        def updated(x, dy, momentum):
            sides = (Side(momentum, ("groups", "rows", "columns")), Side(decay, ("columns",)),
                     Side(scale, ("columns",)), Side(rows, ("rows",)))
            with generation.chosen(grouped_matmul="xla"):
                epilogue = Hook(_momentum, sides)
                return gemm.gemm_t(x, dy, jnp.asarray(SIZES), out_dtype=jnp.float32, epilogue=epilogue)

        got = updated(x, dy, momentum)
        assert tuple(jax.typeof(got).sharding.spec)[:2] == (None, "tensor"), jax.typeof(got).sharding
    np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


def _momentum_updated(x, dy, momentum, decay, scale, rows, *, interpret: bool, precision=None,
                      update=_momentum, gather=None, prologue=None, sizes=SIZES):
    """`_momentum_drawn`'s grouped kernel gradient through its momentum `update` (`gemm.gemm_t`'s `Hook`), its
    rows at `gather`'s table where given, formed by `prologue` where given."""
    sides = (Side(momentum, ("groups", "rows", "columns")), Side(decay, ("columns",)),
             Side(scale, ("columns",)), Side(rows, ("rows",)))
    formed = {} if prologue is None else {"prologue": prologue}
    groups = None if sizes is None else jnp.asarray(sizes)
    return gemm.gemm_t(x, dy, groups, out_dtype=jnp.float32, epilogue=Hook(update, sides),
                       interpret_on_cpu=interpret, precision=precision, gather=gather, **formed)


def _momentum_row_summed(dw, momentum, decay, scale, rows):
    """`_momentum` plus each row's sum of the gradient over its whole width: an update reading its whole
    output, which no device's cells hold."""
    return _momentum(dw, momentum, decay, scale, rows) + jnp.sum(dw, axis=-1, keepdims=True)


def _blocks_less_their_most(dw, momentum, *, unit: int):
    """A momentum updated by its gradient less each `unit`-column block's most: a hook reading whole blocks,
    every tile it is called at whole blocks of `unit` columns, exact."""
    blocks = dw.reshape(*dw.shape[:-1], -1, unit)
    return momentum + (blocks - blocks.max(-1, keepdims=True)).reshape(dw.shape)


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("split", [False, True], ids=["whole", "its columns split over two devices"])
@pytest.mark.parametrize("gpu", ["sm100", "sm103"])
def test_a_kernel_gradients_update_local_at_24_columns_is_never_read_out_at_64(gpu, split):
    """A grouped kernel gradient (`gemm.gemm_t`) of 384 columns traced for a B200's or a B300's launch, its
    momentum update declared local at blocks of 24 columns (`hooks.ColumnLocal(unit=24)`), whole or its
    momentum split by its columns over two devices (192 each, whole blocks, `gemm_route.cells_mapped`): a
    tcgen05 tile reads its accumulators out 64 columns at a time, no staging of it whole blocks of 24
    (`pricing.read_out_columns`), so no tile of it takes the call (`_Mosaic.dense_hook_geometry`), its
    register model never tracing the update at a part of a block (row 17897: a 128 x 64 tile traced it at
    64 columns, which the update refused); interpreted, bitwise the update of the gradient XLA sums."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    rng = np.random.default_rng(17897)
    x = jnp.asarray(rng.integers(-2, 3, (ROWS, DEPTH)), jnp.bfloat16)
    dy = jnp.asarray(rng.integers(-2, 3, (ROWS, 384)), jnp.bfloat16)
    momentum = jnp.asarray(rng.integers(-8, 9, (len(SIZES), DEPTH, 384)), jnp.float32)
    update = functools.partial(_blocks_less_their_most, unit=24)
    want = update(_kernel_gradient(x, dy, SIZES), momentum)

    def updated(x, dy, momentum):
        hook = Hook(hooks.ColumnLocal(update, rows_local=True, unit=24), (Side(momentum, ("groups", "rows",
                                                                                         "columns")),))
        return gemm.gemm_t(x, dy, jnp.asarray(SIZES), out_dtype=jnp.float32, epilogue=hook,
                           interpret_on_cpu=True)

    mesh = Mesh(np.asarray(jax.devices()[:2]), ("tensor",), axis_types=(AxisType.Explicit,))
    with jax.set_mesh(mesh) if split else contextlib.nullcontext(), generation.assumed(gpu):
        if split:
            momentum = jax.device_put(momentum, NamedSharding(mesh, PartitionSpec(None, None, "tensor")))
            x, dy = (jax.device_put(each, NamedSharding(mesh, PartitionSpec())) for each in (x, dy))
        got = jax.jit(updated)(x, dy, momentum)
    np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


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

    _assert_explicit_sharded_hook_stop_gradient(mesh, x, dy, sizes, gains)
    _assert_explicit_side_driven_gemm_t_vjp(mesh)
    _assert_explicit_row_sharded_prologue_epilogue_gemm_t(mesh)


def _assert_explicit_sharded_hook_stop_gradient(mesh, x, dy, sizes, gains):
    """`stop_gradient` inside translated epilogue and prologue hooks is preserved on Explicit-sharded
    `gemm.gemm_t` pullbacks (never erased by `LogicalProgram` lowering)."""
    from jax.sharding import NamedSharding, PartitionSpec

    pos_x = jnp.abs(x) + 0.5
    pos_dy = jnp.abs(dy) + 0.5
    pos_g = jnp.abs(gains) + 0.5
    pro_s = jnp.linspace(0.5, 1.5, DEPTH, dtype=jnp.float32)

    def stop_grad_epilogue(dw, g):
        return (dw * jax.lax.stop_gradient(g[:, None])).astype(jnp.float32)

    def stop_grad_prologue(x_, s):
        return (x_ * jax.lax.stop_gradient(s[None, :])).astype(x_.dtype)

    with jax.set_mesh(mesh), generation.assumed("sm103"):
        px_s = jax.device_put(pos_x, NamedSharding(mesh, PartitionSpec()))
        pdy_s = jax.device_put(pos_dy, NamedSharding(mesh, PartitionSpec(None, "tensor")))
        pg_s = jax.device_put(pos_g, NamedSharding(mesh, PartitionSpec()))
        ep_grads = jax.jit(jax.grad(
            lambda x_, dy_, g_: jnp.sum(gemm.gemm_t(
                x_, dy_, sizes, out_dtype=jnp.float32,
                epilogue=Hook(stop_grad_epilogue, (Side(g_, ("groups",)),)),
                interpret_on_cpu=True,
            )),
            argnums=(0, 1, 2),
        ))(px_s, pdy_s, pg_s)
        assert np.all(np.asarray(ep_grads[2]) == 0.0), f"epilogue stop_gradient erased: {ep_grads[2]}"
        assert float(jnp.sum(jnp.abs(ep_grads[0]))) > 0.0 and float(jnp.sum(jnp.abs(ep_grads[1]))) > 0.0

        px_row = jax.device_put(pos_x, NamedSharding(mesh, PartitionSpec(None, "tensor")))
        pdy_rep = jax.device_put(pos_dy, NamedSharding(mesh, PartitionSpec()))
        ps_row = jax.device_put(pro_s, NamedSharding(mesh, PartitionSpec("tensor")))
        pro_grads = jax.jit(jax.grad(
            lambda x_, dy_, s_: jnp.sum(gemm.gemm_t(
                x_, dy_, sizes, out_dtype=jnp.float32,
                prologue=Hook(stop_grad_prologue, (Side(s_, ("depth",)),)),
                interpret_on_cpu=True,
            )),
            argnums=(0, 1, 2),
        ))(px_row, pdy_rep, ps_row)
        assert np.all(np.asarray(pro_grads[2]) == 0.0), f"prologue stop_gradient erased: {pro_grads[2]}"
        assert float(jnp.sum(jnp.abs(pro_grads[0]))) > 0.0 and float(jnp.sum(jnp.abs(pro_grads[1]))) > 0.0

        dense_s = jax.device_put(jnp.linspace(0.5, 1.5, 128, dtype=jnp.float32),
                                 NamedSharding(mesh, PartitionSpec("tensor")))
        dense_grads = jax.jit(jax.grad(
            lambda x_, dy_, s_: jnp.sum(gemm.gemm_t(
                x_, dy_, None, out_dtype=jnp.float32,
                epilogue=Hook(lambda dw, s: (dw * jax.lax.stop_gradient(s[None, :])).astype(jnp.float32),
                              (Side(s_, ("columns",)),)),
                interpret_on_cpu=True,
            )),
            argnums=(0, 1, 2),
        ))(px_s, pdy_s, dense_s)
        assert np.all(np.asarray(dense_grads[2]) == 0.0), (
            f"dense epilogue stop_gradient erased: {dense_grads[2]}"
        )
        assert float(jnp.sum(jnp.abs(dense_grads[0]))) > 0.0 and float(jnp.sum(jnp.abs(dense_grads[1]))) > 0.0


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


def _vjp_with_cotangent(fn, ct, *args):
    out, pull = jax.vjp(fn, *args)
    return out, pull(ct)


def _vjp_with_ones(fn, *args):
    out, pull = jax.vjp(fn, *args)
    return out, pull(jnp.ones_like(out))


def _assert_vjp_parity(got_out, got_grads, want_out, want_grads, tag: str):
    from reference_error import assert_rows_near

    assert_rows_near(np.asarray(got_out).reshape(-1, want_out.shape[-1]),
                     np.asarray(want_out).reshape(-1, want_out.shape[-1]), f"{tag}_out", scaled=1e-5)
    for idx, (g, w) in enumerate(zip(got_grads, want_grads, strict=True)):
        g_np, w_np = np.asarray(g), np.asarray(w)
        g2 = g_np[:, None] if g_np.ndim == 1 else g_np.reshape(-1, g_np.shape[-1])
        w2 = w_np[:, None] if w_np.ndim == 1 else w_np.reshape(-1, w_np.shape[-1])
        assert_rows_near(g2, w2, f"{tag}_g{idx}", scaled=1e-4)


def _assert_hlo_gathers(compiled, tag: str, forbidden_leaves: tuple[bool, ...], allowed_bufs: set[int],
                        max_bytes: int):
    from dew.telemetry import hlo, instrumentation

    (xla_mod,) = hlo.compiled_modules(compiled)
    assert hlo.scheduled(xla_mod), (tag, xla_mod.name)
    gathers = [c for c in instrumentation.collective_overlap(compiled) if c.kind == "all-gather"]
    forbidden = instrumentation.weight_gathers(
        compiled, instrumentation.entry_weights(compiled, forbidden_leaves))
    assert forbidden == {"forward": 0.0, "backward": 0.0, "unknown": 0.0}, (tag, forbidden, gathers)
    for c in gathers:
        assert c.buffers and all(buf in allowed_bufs for buf in c.buffers), (tag, c, allowed_bufs)
    total_gather = sum(c.bytes for c in gathers)
    assert total_gather <= max_bytes, (tag, total_gather, max_bytes, gathers)


def _assert_explicit_three_side_topo_gemm_t(lhs, rhs, row_gain, mom, ct):
    """Three-side topological reconciliation on a 2x2x2 Explicit `(fsdp, tensor, data)` mesh:
    product rows `fsdp` plus sides `(fsdp, tensor)`, `(fsdp, data)`, and `(data, tensor)` reconcile to
    `(fsdp, data, tensor)` across both mapped `cell_only=True` and forced-XLA arms."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    mesh_3d = Mesh(np.asarray(jax.devices()[:8]).reshape(2, 2, 2), ("fsdp", "tensor", "data"),
                   axis_types=(AxisType.Explicit, AxisType.Explicit, AxisType.Explicit))
    gpu_mesh_3d = Mesh(np.asarray(generation.compile_only_gpus("sm103", count=8)).reshape(2, 2, 2),
                       ("fsdp", "tensor", "data"),
                       axis_types=(AxisType.Explicit, AxisType.Explicit, AxisType.Explicit))
    lhs_bytes, rg_bytes = lhs.size * 4, row_gain.size * 4
    var = (mom * 0.5 + 1.0).astype(jnp.float32)
    extra = (mom * -0.25 + 2.0).astype(jnp.float32)
    full_row_spec = PartitionSpec(None, ("fsdp", "data", "tensor"), None)
    ft_spec = PartitionSpec(None, ("fsdp", "tensor"), None)
    fd_spec = PartitionSpec(None, ("fsdp", "data"), None)
    dt_spec = PartitionSpec(None, ("data", "tensor"), None)
    fsdp_col_spec = PartitionSpec(None, "fsdp")
    repl_spec = PartitionSpec()

    def multi_mapped(a, b, s1, s2, s3):
        return gemm.gemm_t(
            a, b, None, out_dtype=jnp.float32,
            epilogue=Hook(lambda dw, a_, b_, c_: (dw + a_ + b_ + c_).astype(jnp.float32), (
                Side(s1, ("groups", "rows", "columns")),
                Side(s2, ("groups", "rows", "columns")),
                Side(s3, ("groups", "rows", "columns")),
            )),
            interpret_on_cpu=True,
        )

    want_mo, want_mg = _vjp_with_cotangent(
        lambda a, b, s1, s2, s3: (_kernel_gradient(a, b, None) + s1 + s2 + s3).astype(jnp.float32),
        ct, lhs, rhs, mom, var, extra)
    with jax.set_mesh(mesh_3d), generation.assumed("sm103"):
        got_mo, got_mg = jax.jit(
            lambda a, b, s1, s2, s3, g: _vjp_with_cotangent(multi_mapped, g, a, b, s1, s2, s3)
        )(
            jax.device_put(lhs, NamedSharding(mesh_3d, fsdp_col_spec)),
            jax.device_put(rhs, NamedSharding(mesh_3d, repl_spec)),
            jax.device_put(mom, NamedSharding(mesh_3d, ft_spec)),
            jax.device_put(var, NamedSharding(mesh_3d, fd_spec)),
            jax.device_put(extra, NamedSharding(mesh_3d, dt_spec)),
            jax.device_put(ct, NamedSharding(mesh_3d, full_row_spec)),
        )
    assert got_mo.sharding.spec == full_row_spec, got_mo.sharding.spec
    assert (got_mg[2].sharding.spec, got_mg[3].sharding.spec, got_mg[4].sharding.spec) == (
        ft_spec, fd_spec, dt_spec), got_mg
    _assert_vjp_parity(got_mo, got_mg, want_mo, want_mg, "multi_side_mapped")

    def multi_xla(a, b, rg, s1, s2, s3, *, interpret: bool = False):
        return gemm.gemm_t(
            a, b, None, out_dtype=jnp.float32,
            prologue=Hook(lambda x_, g: (x_ * g[:, None]).astype(x_.dtype), (Side(rg, ("rows",)),)),
            epilogue=Hook(lambda dw, a_, b_, c_: (dw + a_ + b_ + c_).astype(jnp.float32), (
                Side(s1, ("groups", "rows", "columns")),
                Side(s2, ("groups", "rows", "columns")),
                Side(s3, ("groups", "rows", "columns")),
            )),
            interpret_on_cpu=interpret,
        )

    want_xo, want_xg = _vjp_with_cotangent(
        lambda a, b, rg, s1, s2, s3: (
            _kernel_gradient((a * rg[:, None]).astype(a.dtype), b, None) + s1 + s2 + s3
        ).astype(jnp.float32),
        ct, lhs, rhs, row_gain, mom, var, extra)
    with jax.set_mesh(mesh_3d), generation.assumed("sm103"), generation.chosen(grouped_matmul="xla"):
        got_xo, got_xg = jax.jit(
            lambda a, b, rg, s1, s2, s3, g: _vjp_with_cotangent(
                functools.partial(multi_xla, interpret=True), g, a, b, rg, s1, s2, s3)
        )(
            jax.device_put(lhs, NamedSharding(mesh_3d, fsdp_col_spec)),
            jax.device_put(rhs, NamedSharding(mesh_3d, repl_spec)),
            jax.device_put(row_gain, NamedSharding(mesh_3d, PartitionSpec("tensor"))),
            jax.device_put(mom, NamedSharding(mesh_3d, ft_spec)),
            jax.device_put(var, NamedSharding(mesh_3d, fd_spec)),
            jax.device_put(extra, NamedSharding(mesh_3d, dt_spec)),
            jax.device_put(ct, NamedSharding(mesh_3d, full_row_spec)),
        )
    assert got_xo.sharding.spec == full_row_spec, got_xo.sharding.spec
    assert (got_xg[3].sharding.spec, got_xg[4].sharding.spec, got_xg[5].sharding.spec) == (
        ft_spec, fd_spec, dt_spec), got_xg
    _assert_vjp_parity(got_xo, got_xg, want_xo, want_xg, "multi_side_xla")

    with jax.set_mesh(gpu_mesh_3d), generation.assumed("sm103"), generation.chosen(grouped_matmul="xla"):
        compiled_3d = jax.jit(
            lambda a, b, rg, s1, s2, s3, g: _vjp_with_cotangent(multi_xla, g, a, b, rg, s1, s2, s3)
        ).lower(
            jax.ShapeDtypeStruct(lhs.shape, jnp.float32, sharding=NamedSharding(gpu_mesh_3d, fsdp_col_spec)),
            jax.ShapeDtypeStruct(rhs.shape, jnp.float32, sharding=NamedSharding(gpu_mesh_3d, repl_spec)),
            jax.ShapeDtypeStruct(row_gain.shape, jnp.float32,
                                 sharding=NamedSharding(gpu_mesh_3d, PartitionSpec("tensor"))),
            jax.ShapeDtypeStruct(mom.shape, jnp.float32, sharding=NamedSharding(gpu_mesh_3d, ft_spec)),
            jax.ShapeDtypeStruct(var.shape, jnp.float32, sharding=NamedSharding(gpu_mesh_3d, fd_spec)),
            jax.ShapeDtypeStruct(extra.shape, jnp.float32, sharding=NamedSharding(gpu_mesh_3d, dt_spec)),
            jax.ShapeDtypeStruct(ct.shape, jnp.float32, sharding=NamedSharding(gpu_mesh_3d, full_row_spec)),
        ).compile()
        # `rhs` and all three 2-axis epilogue sides (`s1`, `s2`, `s3`) incur zero all-gathers; live
        # `ct` (`(fsdp, data, tensor)`) is bounded separately by operand origin to at most one
        # 2-device shard gather (`ct_gather = mom_bytes // 4`) per 2-axis side cotangent, and total
        # gather traffic is bounded tightly at `4.5 * lhs_bytes + 3 * ct_gather` (`663,552 B`).
        from dew.telemetry import instrumentation

        ct_gather = mom.size * 4 // 4
        _assert_hlo_gathers(compiled_3d, "multi_side_3d", (False, True, False, True, True, True, False),
                            {lhs_bytes, lhs_bytes // 2, lhs_bytes // 4, rg_bytes, ct_gather},
                            4 * lhs_bytes + lhs_bytes // 2 + 3 * ct_gather)
        ct_only = (False, False, False, False, False, False, True)
        ct_gathers = instrumentation.weight_gathers(
            compiled_3d, instrumentation.entry_weights(compiled_3d, ct_only))
        assert sum(ct_gathers.values()) <= 3 * ct_gather, ct_gathers
        out_3d, grad_3d = compiled_3d.output_shardings
        assert out_3d.spec == full_row_spec, out_3d
        assert (grad_3d[3].spec, grad_3d[4].spec, grad_3d[5].spec) == (ft_spec, fd_spec, dt_spec), grad_3d


def _assert_explicit_row_sharded_xla_and_bcast_gemm_t(mesh, lhs, rhs, row_gain, mom, ct, run_fn,
                                                      want_out, want_grads):
    """Forced XLA dense `gemm_t` with row-sharded prologue (`left P('tensor', None)`) and column-sharded,
    row-sharded, or 2D `(fsdp, tensor)` momentum preserves the side split across a live nonuniform pullback
    with zero right/side/cotangent gathers and bounded cumulative gather traffic on `sm103` HLO; `orig_lhs
    P(None, 'tensor')` under a row-only broadcast prologue never duplicates `'tensor'`."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    col_sh = NamedSharding(mesh, PartitionSpec(None, "tensor"))
    repl = NamedSharding(mesh, PartitionSpec())
    row_sh = NamedSharding(mesh, PartitionSpec("tensor"))

    mesh_2d = Mesh(np.asarray(jax.devices()[:4]).reshape(2, 2), ("fsdp", "tensor"),
                   axis_types=(AxisType.Explicit, AxisType.Explicit))
    gpu_mesh_1d = Mesh(np.asarray(generation.compile_only_gpus("sm103", count=2)), ("tensor",),
                       axis_types=(AxisType.Explicit,))
    gpu_mesh_2d = Mesh(np.asarray(generation.compile_only_gpus("sm103", count=4)).reshape(2, 2),
                       ("fsdp", "tensor"), axis_types=(AxisType.Explicit, AxisType.Explicit))
    lhs_bytes, rg_bytes = lhs.size * 4, row_gain.size * 4

    def gpu_run(a, b, rg, m):
        return gemm.gemm_t(
            a, b, None, out_dtype=jnp.float32,
            prologue=Hook(lambda x_, g: (x_ * g[:, None]).astype(x_.dtype), (Side(rg, ("rows",)),)),
            epilogue=Hook(lambda dw, side: (dw + side).astype(jnp.float32),
                          (Side(m, ("groups", "rows", "columns")),)),
        )

    def vjp_live(fn, a, b, rg, m, g_out):
        return _vjp_with_cotangent(fn, g_out, a, b, rg, m)

    for tag, cpu_m, gpu_m, lhs_spec, rhs_spec, mom_spec, allowed_bufs, max_bytes in (
        ("xla_fsdp_tensor_row_mom", mesh_2d, gpu_mesh_2d, PartitionSpec(None, "fsdp"), PartitionSpec(),
         PartitionSpec(None, ("fsdp", "tensor"), None), {lhs_bytes // 2, rg_bytes},
         3 * (lhs_bytes // 2) + rg_bytes),
        ("xla_col_mom", mesh, gpu_mesh_1d, PartitionSpec(), PartitionSpec(None, "tensor"),
         PartitionSpec(None, None, "tensor"), {lhs_bytes, rg_bytes}, 3 * lhs_bytes + rg_bytes),
        ("xla_row_mom", mesh, gpu_mesh_1d, PartitionSpec(), PartitionSpec(),
         PartitionSpec(None, "tensor", None), {lhs_bytes, rg_bytes}, 3 * lhs_bytes + rg_bytes),
    ):
        with jax.set_mesh(cpu_m), generation.assumed("sm103"), generation.chosen(grouped_matmul="xla"):
            got_xla, got_xla_grads = jax.jit(functools.partial(vjp_live, run_fn))(
                jax.device_put(lhs, NamedSharding(cpu_m, lhs_spec)),
                jax.device_put(rhs, NamedSharding(cpu_m, rhs_spec)),
                jax.device_put(row_gain, NamedSharding(cpu_m, PartitionSpec("tensor"))),
                jax.device_put(mom, NamedSharding(cpu_m, mom_spec)),
                jax.device_put(ct, NamedSharding(cpu_m, mom_spec)),
            )
        assert got_xla.sharding.spec == mom_spec, (tag, got_xla.sharding.spec, mom_spec)
        assert got_xla_grads[3].sharding.spec == mom_spec, (tag, got_xla_grads[3].sharding.spec, mom_spec)
        _assert_vjp_parity(got_xla, got_xla_grads, want_out, want_grads, f"row_pro_{tag}")

        with jax.set_mesh(gpu_m), generation.assumed("sm103"), generation.chosen(grouped_matmul="xla"):
            a_g = jax.ShapeDtypeStruct(lhs.shape, jnp.float32, sharding=NamedSharding(gpu_m, lhs_spec))
            b_g = jax.ShapeDtypeStruct(rhs.shape, jnp.float32, sharding=NamedSharding(gpu_m, rhs_spec))
            rg_g = jax.ShapeDtypeStruct(row_gain.shape, jnp.float32,
                                        sharding=NamedSharding(gpu_m, PartitionSpec("tensor")))
            m_g = jax.ShapeDtypeStruct(mom.shape, jnp.float32, sharding=NamedSharding(gpu_m, mom_spec))
            ct_g = jax.ShapeDtypeStruct(ct.shape, jnp.float32, sharding=NamedSharding(gpu_m, mom_spec))
            compiled_xla = jax.jit(functools.partial(vjp_live, gpu_run)).lower(
                a_g, b_g, rg_g, m_g, ct_g).compile()
            _assert_hlo_gathers(compiled_xla, tag, (False, True, False, True, True), allowed_bufs, max_bytes)
            out_sh, grad_shs = compiled_xla.output_shardings
            assert out_sh.spec == mom_spec, (tag, out_sh)
            assert grad_shs[3].spec == mom_spec, (tag, grad_shs[3])

    _assert_explicit_three_side_topo_gemm_t(lhs, rhs, row_gain, mom, ct)

    def bcast_ref(a, b, rg):
        formed = jnp.broadcast_to(rg[:, None], a.shape).astype(a.dtype)
        return _kernel_gradient(formed, b, None).astype(jnp.float32)

    def bcast_run(a, b, rg):
        return gemm.gemm_t(
            a, b, None, out_dtype=jnp.float32,
            prologue=Hook(lambda x_, g: jnp.broadcast_to(g[:, None], x_.shape).astype(x_.dtype),
                          (Side(rg, ("rows",)),)),
            interpret_on_cpu=True,
        )

    want_bo, want_bg = _vjp_with_ones(bcast_ref, lhs, rhs, row_gain)
    with jax.set_mesh(mesh), generation.assumed("sm103"):
        got_bo, got_bg = jax.jit(functools.partial(_vjp_with_ones, bcast_run))(
            jax.device_put(lhs, col_sh), jax.device_put(rhs, repl), jax.device_put(row_gain, row_sh))
    _assert_vjp_parity(got_bo, got_bg, want_bo, want_bg, "row_pro_bcast")


def _assert_explicit_row_sharded_prologue_epilogue_gemm_t(mesh):
    """Explicit `gemm_t` where a prologue shards the contracted row axis (`Side(row_gain, ('rows',))` on
    `'tensor'`) while an epilogue side (`P(None, 'tensor', None)` or `P(None, None, 'tensor')`) or the
    original `lhs` (`P(None, 'tensor')` under a row-only prologue) claims `'tensor'` for a free axis must
    resolve both against the formed operands without forming duplicate `PartitionSpec('tensor', 'tensor')`
    while preserving legal non-conflicting free splits (both row and column sharding)."""
    from jax.sharding import NamedSharding, PartitionSpec

    rng = np.random.default_rng(137)
    repl = NamedSharding(mesh, PartitionSpec())
    row_sh = NamedSharding(mesh, PartitionSpec("tensor"))

    def check_case(label: str, sizes):
        groups = 1 if sizes is None else 2
        lhs = jnp.asarray(rng.integers(-2, 3, (256, 128)), jnp.float32)
        rhs = jnp.asarray(rng.integers(-2, 3, (256, 192)), jnp.float32)
        row_gain = jnp.asarray(rng.integers(-2, 3, (256,)), jnp.float32)
        mom = jnp.asarray(rng.integers(-4, 5, (groups, 128, 192)), jnp.float32)

        def ref_fn(a, b, rg, m):
            formed = (a * rg[:, None]).astype(a.dtype)
            dw = _kernel_gradient(formed, b, None if sizes is None else (128, 128))
            return (dw + m).astype(jnp.float32)

        def run_fn(a, b, rg, m):
            return gemm.gemm_t(
                a, b, sizes, out_dtype=jnp.float32,
                prologue=Hook(lambda x_, g: (x_ * g[:, None]).astype(x_.dtype), (Side(rg, ("rows",)),)),
                epilogue=Hook(lambda dw, side: (dw + side).astype(jnp.float32),
                              (Side(m, ("groups", "rows", "columns")),)),
                interpret_on_cpu=True,
            )

        want_out, want_grads = _vjp_with_ones(ref_fn, lhs, rhs, row_gain, mom)
        for m_tag, rhs_spec, m_spec, want_spec in (
            ("row_mom", PartitionSpec(), PartitionSpec(None, "tensor", None),
             PartitionSpec(None, "tensor", None)),
            ("col_mom", PartitionSpec(), PartitionSpec(None, None, "tensor"),
             PartitionSpec(None, None, "tensor")),
            ("both_contracted", PartitionSpec("tensor", None), PartitionSpec(None, "tensor", None),
             PartitionSpec(None, None, None)),
        ):
            with jax.set_mesh(mesh), generation.assumed("sm103"):
                a_s = jax.device_put(lhs, repl)
                b_s = jax.device_put(rhs, NamedSharding(mesh, rhs_spec))
                rg_s = jax.device_put(row_gain, row_sh)
                m_s = jax.device_put(mom, NamedSharding(mesh, m_spec))
                got_out, got_grads = jax.jit(functools.partial(_vjp_with_ones, run_fn))(a_s, b_s, rg_s, m_s)
            assert got_out.sharding.spec == want_spec, (label, m_tag, got_out.sharding.spec, want_spec)
            _assert_vjp_parity(got_out, got_grads, want_out, want_grads, f"row_pro_{label}_{m_tag}")

        if sizes is None:
            ct = jnp.asarray(rng.integers(-3, 4, mom.shape), jnp.float32)
            want_ct_out, want_ct_grads = _vjp_with_cotangent(ref_fn, ct, lhs, rhs, row_gain, mom)
            _assert_explicit_row_sharded_xla_and_bcast_gemm_t(
                mesh, lhs, rhs, row_gain, mom, ct, run_fn, want_ct_out, want_ct_grads)

    check_case("dense", None)
    check_case("grouped", jnp.asarray([128, 128], jnp.int32))


@pytest.mark.mesh(devices=8)
@pytest.mark.parametrize("dense", [False, True], ids=["grouped", "dense"])
@pytest.mark.parametrize("axis", ["data", "tensor"])
def test_a_kernel_gradients_whole_width_update_reads_its_columns_scale_where_its_sums_lie(dense, axis):
    """A grouped or a dense kernel gradient (`gemm.gemm_t`) through an update reading its whole output
    (`_momentum_row_summed`) on eight devices of an fsdp, a tensor and a data axis, Explicit, on XLA's
    program: its rows' features split on fsdp and its cotangent's columns on fsdp and tensor, its sums'
    columns on tensor (`ragged_placement`, `mesh.placed_once`), its columns' decay and scale on the data or
    the tensor axis, bitwise the update of the gradient XLA sums of the rows as formed: each side placed on
    the dimensions it spans as the sums are before the update reads it (`sides.gradient_epilogue`), where a
    scale on another axis than the sums' columns raised (row 18017)."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    depth, width = 256, 512
    x, dy, momentum, decay, scale, rows, _ = _momentum_drawn(18017, depth, width)
    sizes, momentum = (None, momentum[:1]) if dense else (SIZES, momentum)
    want = _momentum_row_summed(_kernel_gradient(x, dy, sizes), momentum, decay, scale, rows)
    mesh = Mesh(np.asarray(jax.devices()[:8]).reshape(2, 2, 2), ("fsdp", "tensor", "data"),
                axis_types=(AxisType.Explicit,) * 3)
    with jax.set_mesh(mesh):
        place = functools.partial(NamedSharding, mesh)
        x, dy, decay, scale = (jax.device_put(each, place(spec)) for each, spec in (
            (x, PartitionSpec(None, "fsdp")), (dy, PartitionSpec(None, ("fsdp", "tensor"))),
            (decay, PartitionSpec(axis)), (scale, PartitionSpec(axis))))

        updated = functools.partial(_momentum_updated, update=_momentum_row_summed, sizes=sizes,
                                    interpret=False)
        got = jax.jit(updated)(x, dy, momentum, decay, scale, rows)
    np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


@pytest.mark.mesh(devices=8)
def test_a_products_placement_keeps_a_later_dimensions_other_axes():
    """A ragged product's output placed from its operands' dimensions (`xla_products.ragged_placement`): rows
    split on fsdp and columns on fsdp and tensor place the columns on tensor, the axis the rows leave, as
    the kernel gradient's cell map places them (`mesh.placed_once`), where the rule dropped the columns'
    entry whole (row 17944's train review); and a dense product contracting a dimension both sides split on
    the data axis (`sharding.contracted_alike`), its free dimensions on fsdp and on fsdp and tensor, alike,
    the data axis summed and reserved (row 18019)."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    from dew.nn import sharding
    from dew.nn.kernels import xla_products
    from dew.nn.kernels._gemm import sides

    mesh = Mesh(np.asarray(jax.devices()[:8]).reshape(2, 2, 2), ("fsdp", "tensor", "data"),
                axis_types=(AxisType.Explicit,) * 3)
    with jax.set_mesh(mesh):
        x, dy, lhs, rhs = (jax.device_put(jnp.zeros((16, 64), jnp.bfloat16), NamedSharding(mesh, spec))
                           for spec in (PartitionSpec(None, "fsdp"), PartitionSpec(None, ("fsdp", "tensor")),
                                        PartitionSpec("fsdp", "data"),
                                        PartitionSpec("data", ("fsdp", "tensor"))))
        ragged = xla_products.ragged_placement((None, (x, 1), (dy, 1)))
        _, _, dense = sharding.contracted_alike(lhs, rhs, (((1,), (0,)), ((), ())))
        # A local update may pass its side through before reduction. Matching the gradient's
        # tile placements must preserve the pending reduction, including its kind.
        spec = PartitionSpec(None, "fsdp", None, unreduced={"data"},
                             unreduced_kind=jax.sharding.UnreducedKind.max)
        side = jax.ShapeDtypeStruct((2, 64, 64), jnp.float32, sharding=NamedSharding(mesh, spec))
        sums = jax.ShapeDtypeStruct(side.shape, side.dtype, sharding=ragged)
        result = jax.eval_shape(lambda g, v: sides.gradient_epilogue(
            lambda _, tile: tile, g, (v,), (sides.GRADIENT_AXES,)), sums, side)
        assert result.sharding.spec == spec.update(partitions=ragged.spec.partitions)
    assert ragged.spec.partitions == (None, "fsdp", "tensor"), ragged
    assert dense.spec.partitions == ("fsdp", "tensor"), dense


HIGHEST, DEFAULT = jax.lax.Precision.HIGHEST, jax.lax.Precision.DEFAULT


@pytest.mark.parametrize(("compute", "precision", "outputs", "promoted", "refused"), [
    (jnp.bfloat16, HIGHEST, (jnp.float32,), True, None),
    (jnp.bfloat16, HIGHEST, (jnp.bfloat16,), False, None),
    (jnp.bfloat16, HIGHEST, (jnp.bfloat16, jnp.float32), True, None),
    (jnp.bfloat16, jax.lax.Precision.HIGH, (jnp.float32,), False, None),
    (jnp.float16, DEFAULT, (jnp.float32,), False, None),
    (jnp.bfloat16, DEFAULT, (jnp.bfloat16,), False, None),
    (jnp.float32, DEFAULT, (jnp.float32,), False, None),
    (jnp.float32, HIGHEST, (jnp.float32,), True, "TF32"),
    (jnp.int8, DEFAULT, (jnp.float32,), False, "int8"),
    (jnp.float8_e4m3fn, DEFAULT, (jnp.bfloat16,), True, None),
    (jnp.float8_e5m2, DEFAULT, (jnp.float32,), True, None),
    (jnp.bfloat16, jax.lax.DotAlgorithmPreset.BF16_BF16_F32, (jnp.float32,), True, None),
    (jnp.float16, jax.lax.DotAlgorithmPreset.F16_F16_F32, (jnp.float16,), False, None),
    (jnp.float32, jax.lax.DotAlgorithmPreset.F32_F32_F32, (jnp.float32,), True, "TF32"),
    (jnp.bfloat16, jax.lax.DotAlgorithmPreset.F64_F64_F64, (jnp.float32,), True, "algorithm"),
    (jnp.bfloat16, jax.lax.DotAlgorithmPreset.TF32_TF32_F32, (jnp.bfloat16,), False, "algorithm"),
    (jnp.float32, jax.lax.DotAlgorithmPreset.BF16_BF16_F32_X3, (jnp.float32,), True, "algorithm"),
])
def test_a_product_declares_its_promotion_and_the_kernels_refusal(compute, precision, outputs, promoted,
                                                                   refused):
    """`product.declared`: FP8 products always promote (testing.md, FP8 products); kernels refuse fp32
    above the default (they multiply in TF32) and algorithms failing `precision.exact_products`; a 16-bit
    product under 'tensorfloat32' (HIGH) promotes as at the default (row 16615)."""
    declared = product.declared(compute, precision, outputs=outputs)
    assert declared.promoted is promoted
    assert (declared.refusal is None) is (refused is None)

