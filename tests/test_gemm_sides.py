"""The GEMM template's side operands by group (`axes.GROUPS`, kernel-templates.md Appendix C row 10): a
bias of each group's own on the epilogue, and a scale of each group's own on the prologue, read at each
tile's group in the template's streams, their outputs and gradients held to check 1; and sides along the
depth, the rows and the columns of a product of no rows (row 7610)."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import COMPILES_ON_CPU, generations
from reference_error import assert_as_exact
from test_gemm_template import DEPTH, ROUTED, ROWS, SEEDS, SIZES, WIDTH, _draw, biased_row, normed

from dew.nn.kernels import gemm, generation, grouped_matmul
from dew.nn.kernels.templates.gemm.hooks import Hooks
from dew.nn.kernels.templates.gemm.sides import LAUNCH_AXES
from dew.nn.kernels.templates.hooks import Hook, Side


@pytest.mark.parametrize("generation_name", generations("sm80", "sm90"))
def test_a_per_group_side_operand_and_its_gradient_hold_check_1(generation_name):
    """A bias of each group's own, `[G, N]` on the axes `('groups', 'columns')` (an expert's,
    kernel-templates.md §3, Appendix C row 10): the template's output and its gradient through the bias, a
    sum over each group's rows, on par with the program that adds each row its group's bias over the draws
    (check 1), truth in float64, where the side operand's groups axis was refused (row 3642)."""
    sizes = jnp.asarray(SIZES)

    def draw(seed):
        x, w, *_ = _draw(seed)
        rng = np.random.default_rng(seed + 3000)
        return x, w, jnp.asarray(rng.normal(size=(len(SIZES), WIDTH)), jnp.float32)

    def dew(x, w, b):
        def loss(b):
            # The groups axis reaches the hook as rows: each row's tile of its group's bias.
            out = gemm.gemm(x, w, sizes, epilogue=Hook(biased_row, (Side(b, ("groups", "columns")),)),
                            out_dtype=jnp.float32,
                                interpret_on_cpu=True)
            return jnp.sum(out[:ROUTED] ** 2), out
        (_, out), grad = jax.value_and_grad(loss, has_aux=True)(b)
        return out[:ROUTED], grad

    def plain(x, w, b, wide=jnp.float32):
        def loss(b):
            # The matrix in the rows' dtype, as the template multiplies it.
            matrix = w.astype(x.dtype).astype(wide)
            product = jax.lax.ragged_dot(x.astype(wide), matrix, sizes, preferred_element_type=wide)
            out = product + jnp.repeat(b.astype(wide), sizes, axis=0, total_repeat_length=ROWS)
            return jnp.sum(out[:ROUTED] ** 2), out
        (_, out), grad = jax.value_and_grad(loss, has_aux=True)(b)
        return out[:ROUTED], grad

    with generation.assumed(generation_name):
        assert_as_exact(jax.jit(dew), jax.jit(plain), draw, "a per-group bias", seeds=SEEDS,
                        truth_fn=functools.partial(plain, wide=jnp.float64))


@pytest.mark.parametrize("generation_name", generations("sm90", "v5e"))
def test_a_per_group_prologue_side_operand_and_its_gradients_hold_check_1(generation_name):
    """A prologue scaling each row's depth by its group's own vector, `[G, K]` on the axes
    `('groups', 'depth')` (an expert's input scale): the template's launch named (`'mosaic'`, a GPU's
    warpgroup MMA or a TPU core's MXU), reading the side at each tile's group in its streams
    (`mosaic_gpu._gmm_views`, the kernel gradient's tile at its group, `tgmm`), the output and every gradient
    (rows, matrix and scales) on par with the program that scales each row by its group's vector over the
    draws (check 1), truth in float64; where the template refused a prologue side by group (Triton's or the
    TPU's old launch read it)."""
    sizes = jnp.asarray(SIZES)

    def draw(seed):
        x, w, *_ = _draw(seed)
        rng = np.random.default_rng(seed + 4000)
        return x, w.astype(x.dtype), jnp.asarray(rng.normal(size=(len(SIZES), DEPTH)), jnp.float32)

    def scaled(x, s):
        return x * s

    # A bf16 output, so every product of the reverse pass multiplies 16-bit operands, as the launch takes.
    def dew(x, w, s):
        def loss(x, w, s):
            out = gemm.gemm(x, w, sizes, prologue=Hook(scaled, (Side(s, ("groups", "depth")),)),
                            out_dtype=jnp.bfloat16, interpret_on_cpu=True)
            return jnp.sum(out[:ROUTED].astype(jnp.float32) ** 2), out
        (_, out), grads = jax.value_and_grad(loss, argnums=(0, 1, 2), has_aux=True)(x, w, s)
        return out[:ROUTED], *grads

    def plain(x, w, s, wide=jnp.float32):
        def loss(x, w, s):
            rows = jnp.repeat(s.astype(wide), sizes, axis=0, total_repeat_length=ROWS)
            left = (x.astype(wide) * rows).astype(x.dtype).astype(wide)
            out = jax.lax.ragged_dot(left, w.astype(wide), sizes, preferred_element_type=wide)
            out = out.astype(jnp.bfloat16).astype(wide) if wide == jnp.float32 else out
            return jnp.sum(out[:ROUTED] ** 2), out
        (_, out), grads = jax.value_and_grad(loss, argnums=(0, 1, 2), has_aux=True)(x, w, s)
        return out[:ROUTED], *grads

    with (generation.assumed(generation_name), generation.chosen(grouped_matmul="mosaic"),
          jax.default_matmul_precision("default"), generation.routes() as routes):
        assert_as_exact(jax.jit(dew), jax.jit(plain), draw, "a per-group prologue side", seeds=SEEDS,
                        truth_fn=functools.partial(plain, wide=jnp.float64))
    assert {route.kernel for route in routes if route.choice == "grouped_matmul"} == {"mosaic"}


@pytest.mark.parametrize("generation_name", generations("sm90", "v5e"))
def test_a_side_operand_of_a_dimension_of_one_runs_on_the_template(generation_name):
    """Side operands with a dimension of one (a `[rows, 1]` mean square on the prologue, a `[1, width]` bias
    on the epilogue), squeezed and given back broadcast across the hook's tile (`hooks._unsqueezed`):
    the template's launch named, its output and every gradient on par with the plain program over the draws
    (check 1), truth in float64, where Mosaic's layouts took no dimension of one and Triton's ran them."""
    sizes = jnp.asarray(SIZES)

    def draw(seed):
        x, w, ms, *_ = _draw(seed)
        rng = np.random.default_rng(seed + 5000)
        return (x, w.astype(x.dtype), ms, jnp.asarray(rng.normal(size=(1, WIDTH)), jnp.float32))

    def normed(x, ms):
        return (x.astype(jnp.float32) * jax.lax.rsqrt(ms)).astype(x.dtype)

    def biased(acc, b):
        return acc + b

    def dew(x, w, ms, b):
        def loss(x, w, ms, b):
            out = gemm.gemm(x, w, sizes, prologue=Hook(normed, (Side(ms[:, None], ("rows", None)),)),
                            epilogue=Hook(biased, (Side(b, (None, "columns")),)),
                            out_dtype=jnp.bfloat16, interpret_on_cpu=True)
            return jnp.sum(out[:ROUTED].astype(jnp.float32) ** 2), out
        (_, out), grads = jax.value_and_grad(loss, argnums=(0, 1, 2, 3), has_aux=True)(x, w, ms, b)
        return out[:ROUTED], *grads

    def plain(x, w, ms, b, wide=jnp.float32):
        def loss(x, w, ms, b):
            left = (x.astype(wide) * jax.lax.rsqrt(ms.astype(wide))[:, None]).astype(x.dtype).astype(wide)
            out = jax.lax.ragged_dot(left, w.astype(wide), sizes, preferred_element_type=wide)
            out = out + b.astype(wide)
            out = out.astype(jnp.bfloat16).astype(wide) if wide == jnp.float32 else out
            return jnp.sum(out[:ROUTED] ** 2), out
        (_, out), grads = jax.value_and_grad(loss, argnums=(0, 1, 2, 3), has_aux=True)(x, w, ms, b)
        return out[:ROUTED], *grads

    with (generation.assumed(generation_name), generation.chosen(grouped_matmul="mosaic"),
          jax.default_matmul_precision("default"), generation.routes() as routes):
        assert_as_exact(jax.jit(dew), jax.jit(plain), draw, "sides of a dimension of one", seeds=SEEDS,
                        truth_fn=functools.partial(plain, wide=jnp.float64))
    assert {route.kernel for route in routes if route.choice == "grouped_matmul"} == {"mosaic"}


def _scaled_depth(x, scale):
    return x * scale


def _biased_scaled(acc, bias, row_scale):
    return (acc + bias[None, :]) * row_scale[:, None]


HOOKED_NO_ROWS = {
    "depth prologue": lambda v: {"prologue": Hook(_scaled_depth, (Side(v["scale"], ("depth",)),))},
    "norm prologue": lambda v: {"prologue": Hook(normed, (Side(v["mean_square"], ("rows",)),
                                                          Side(v["weight"], ("depth",))))},
    "row and column epilogue": lambda v: {"epilogue": Hook(_biased_scaled, (
        Side(v["bias"], ("columns",)), Side(v["row_scale"], ("rows",))))},
}
"""Hooks whose side operands lie along the depth, the rows or the columns, as a product of no rows takes
them (`test_a_hooked_product_of_no_rows_is_empty_with_zero_side_gradients`)."""


@pytest.mark.parametrize("kernel", [None, "xla"], ids=["derived", "xla"])
@pytest.mark.parametrize("dense", [True, False], ids=["dense", "grouped"])
@pytest.mark.parametrize("hooked", list(HOOKED_NO_ROWS))
def test_a_hooked_product_of_no_rows_is_empty_with_zero_side_gradients(hooked, dense, kernel):
    """`gemm.gemm` of no rows through a prologue or an epilogue whose side operands lie along the depth, the
    rows or the columns (row 7610: a depth side's gradient sliced a representative row of none), on an H100
    as chosen or XLA's: an output of no rows, the rows' gradient of none, each side's and the matrix's
    gradients zeros of their own shapes and dtypes."""
    values = {"scale": jnp.full((DEPTH,), 2.0), "mean_square": jnp.zeros((0,)),
              "weight": jnp.ones((DEPTH,)), "bias": jnp.ones((WIDTH,)), "row_scale": jnp.zeros((0,))}
    hooks = HOOKED_NO_ROWS[hooked](values)
    x = jnp.zeros((0, DEPTH), jnp.bfloat16)
    w = jnp.ones((DEPTH, WIDTH) if dense else (2, DEPTH, WIDTH), jnp.bfloat16)
    sizes = None if dense else jnp.zeros((2,), jnp.int32)

    def loss(x, w, hooks):
        out = gemm.gemm(x, w, sizes, out_dtype=jnp.float32, interpret_on_cpu=True, **hooks)
        return jnp.sum(out), out.shape

    chosen = {} if kernel is None else {"grouped_matmul": kernel}
    with generation.assumed("sm90"), generation.chosen(**chosen):
        (_, shape), (d_x, d_w, d_hooks) = jax.value_and_grad(loss, (0, 1, 2), has_aux=True)(x, w, hooks)
    assert shape == (0, WIDTH) and d_x.shape == (0, DEPTH) and d_x.dtype == x.dtype
    np.testing.assert_array_equal(np.asarray(d_w, np.float32), np.zeros(w.shape, np.float32))
    for name, hook in hooks.items():
        for got, side in zip(d_hooks[name].sides, hook.sides, strict=True):
            assert got.value.shape == side.value.shape and got.value.dtype == side.value.dtype
            np.testing.assert_array_equal(np.asarray(got.value), np.zeros(side.value.shape, np.float32))


@COMPILES_ON_CPU
@pytest.mark.parametrize('hook', ['epilogue', 'prologue'])
@pytest.mark.parametrize('ordered', [False, True], ids=['feature first', 'rows first'])
def test_a_rectangular_side_follows_its_declared_axes_in_the_selected_program(hook, ordered):
    """A side is [rows, feature] or its transpose. Check the selected H100 program, every output
    coordinate, and the input, matrix and side VJPs with a nonuniform cotangent. A sum/square test
    would hide a transposed side gradient."""
    from kernel_compile import lowered_for

    from dew.nn.kernels.templates import assembled

    rows, depth, width = 192, 64, 128
    sizes = jnp.array([65, 127], jnp.int32)
    rng = np.random.default_rng(14223)
    def sample(shape, dtype):
        return rng.integers(-1, 2, shape).astype(dtype)
    x = sample((rows, depth), jnp.bfloat16)
    w = sample((2, depth, width), jnp.bfloat16)
    canonical = sample((rows, depth if hook == 'prologue' else width),
                       jnp.bfloat16 if hook == 'prologue' else np.float32)
    side = canonical if ordered else canonical.T.copy()
    axes = LAUNCH_AXES[hook] if ordered else LAUNCH_AXES[hook][::-1]
    cot = sample((rows, width), np.float32)

    def added(tile, held):
        return tile + (held if ordered else held.T)
    def product(x, w, side, *, interpret=False):
        return gemm.gemm(x, w, sizes, out_dtype=jnp.float32, precision=jax.lax.Precision.DEFAULT,
                         interpret_on_cpu=interpret, **{hook: Hook(added, (Side(side, axes),))})
    def reference(x, w, side):
        held = side if ordered else side.T
        lhs = x.astype(jnp.float32) + (held if hook == 'prologue' else 0)
        matrices = w.astype(jnp.float32)
        acc = jnp.concatenate((lhs[:65] @ matrices[0], lhs[65:] @ matrices[1]))
        return acc + (held if hook == 'epilogue' else 0)

    # Mosaic can emit the canonical order. The other call must hand off under ordinary selection:
    # neither tracing the CPU fallback nor transposing square tiles qualifies a native lowering.
    args = tuple(jax.ShapeDtypeStruct(a.shape, a.dtype) for a in (x, w, side))
    policy = {'grouped_matmul': 'mosaic'} if ordered else {}
    with generation.chosen(**policy), generation.routes() as routes:
        compiled = lowered_for(product, args, 'sm90').compile()
    selected = {r.kernel for r in routes if r.choice == generation.Choice.GROUPED_MATMUL}
    binaries = assembled.binaries(compiled)
    if ordered:
        assert selected == {'mosaic'} and any(b.kernel == 'dew_gmm' for b in binaries), (routes, binaries)
    else:
        assert selected and 'mosaic' not in selected, routes
        assert not any(b.kernel == 'dew_gmm' and b.kind == 'mosaic_gpu' for b in binaries), binaries

    def differentiated(fn):
        def step(x, w, side, dy):
            value, backward = jax.vjp(fn, x, w, side)
            return value, *backward(dy)
        return jax.jit(step)(x, w, side, cot)
    with generation.assumed('sm90'), generation.chosen(**policy):
        actual = differentiated(functools.partial(product, interpret=True))
    for got, want in zip(actual, differentiated(reference), strict=True):
        np.testing.assert_array_equal(got, want)


@COMPILES_ON_CPU
@pytest.mark.parametrize('hook', ['epilogue', 'prologue'])
def test_a_mosaic_pin_cannot_bypass_the_side_order_of_its_call(hook):
    import cProfile

    from dew.nn.kernels.templates.gemm.sides import in_launch_order

    rows, depth, width = 192, 64, 128
    spec = functools.partial(jax.ShapeDtypeStruct, dtype=jnp.bfloat16)
    op = grouped_matmul.MosaicGmm()
    def binding(*, ordered):
        shape = (rows, depth if hook == 'prologue' else width)
        side = (jax.ShapeDtypeStruct(shape if ordered else shape[::-1],
                                     jnp.bfloat16 if hook == 'prologue' else jnp.float32),)
        axes = LAUNCH_AXES[hook] if ordered else LAUNCH_AXES[hook][::-1]
        hooks = Hooks(**{hook: lambda a, b: a + (b if ordered else b.T), f'{hook}_axes': (axes,)})
        return op.bind(spec((rows, depth)), spec((2, depth, width)), jax.ShapeDtypeStruct((2,), jnp.int32),
                       *((side, ()) if hook == 'prologue' else ((), side)), out_dtype='float32',
                       trans_rhs=False, interpret=False, hooks=hooks)
    with generation.assumed('sm90'):
        forward, reverse = binding(ordered=True), binding(ordered=False)
        with cProfile.Profile() as search:
            tile = op.derived(forward, generation.gpu_target())
            assert tile is not None and op.pinnable(forward, tile)
            assert not op.pinnable(reverse, tile)
            assert op.derived(reverse, generation.gpu_target()) is None
        # The two calls each have one side. Walk it once, on first use, not at each candidate or
        # again at the pin. Count real comparisons without replacing a planner or admission method.
        assert sum(s.callcount for s in search.getstats() if s.code == in_launch_order.__code__) == 2


def _bias_added(acc, bias):
    return acc + bias.astype(acc.dtype)


def _spread_bias(acc, bias):
    """A Dense layer's bias epilogue: the bias spread over the accumulator's rows by its own rule
    (`precision.broadcast_summed`), so its gradient sums them at fp32 or wider and rounds once."""
    from dew.nn import precision

    return acc + precision.broadcast_summed(bias, acc.shape, tuple(range(bias.ndim)), dtype=acc.dtype)


@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float32])
def test_a_bias_epilogues_gradient_sums_as_the_layers_bias_rule(dtype):
    """A `[1, width]` bias riding the product's epilogue, its hook spreading it by the bias's own rule: its
    gradient, differentiated by JAX at the hook's own signature, equals `precision.biased`'s, on the route
    the call selects."""
    from dew.nn import precision

    rng = np.random.default_rng(29)
    x = jnp.asarray(rng.normal(size=(ROWS, DEPTH)), dtype)
    w = jnp.asarray(rng.normal(size=(DEPTH, WIDTH)) / np.sqrt(DEPTH), dtype)
    bias = jnp.asarray(rng.normal(size=(1, WIDTH)), dtype)
    dy = jnp.asarray(rng.normal(size=(ROWS, WIDTH)), dtype)

    def hooked(bias):
        return gemm.gemm(x, w, epilogue=Hook(_spread_bias, (Side(bias, (None, 'columns')),)), out_dtype=dtype)

    def ruled(bias):
        return precision.biased(gemm.gemm(x, w, out_dtype=dtype), bias[0])

    (got,) = jax.vjp(hooked, bias)[1](dy)
    (want,) = jax.vjp(ruled, bias)[1](dy)
    np.testing.assert_array_equal(np.asarray(got, np.float64), np.asarray(want, np.float64))


def test_a_side_the_epilogue_reduces_keeps_its_own_gradient():
    """A `[1, width]` side the epilogue sums over its singleton rows (`acc + b.sum(axis=0)`), not a bias it
    only broadcasts: its gradient its own program's, each column the sum of its rows' cotangents once (2
    under unit cotangents over two rows), where read spread to every row it summed every row's copy (4,
    row 15193)."""
    x = jnp.ones((2, 8), jnp.float32)
    w = jnp.ones((8, 4), jnp.float32)
    bias = jnp.zeros((1, 4), jnp.float32)

    def hooked(bias):
        epilogue = Hook(lambda acc, b: acc + b.sum(axis=0), (Side(bias, (None, 'columns')),))
        return gemm.gemm(x, w, epilogue=epilogue, out_dtype=jnp.float32)

    (got,) = jax.vjp(hooked, bias)[1](jnp.ones((2, 4), jnp.float32))
    np.testing.assert_array_equal(np.asarray(got), np.full((1, 4), 2.0, np.float32))


def test_a_side_the_epilogue_branches_on_keeps_its_own_shape_and_gradient():
    """An epilogue branching on its side's shape (`acc + b` for a `[1, width]` side, `acc + 2 b` otherwise):
    its reverse pass differentiates the program its forward ran, the side never given it at another shape, so
    the bias's gradient is each column's two rows' unit cotangents summed once, 2 (row 15207: called again
    with the side spread to every row it took the other branch, 4)."""
    x = jnp.ones((2, 8), jnp.float32)
    w = jnp.ones((8, 4), jnp.float32)
    bias = jnp.zeros((1, 4), jnp.float32)

    def branching(acc, b):
        return acc + b if b.shape[0] == 1 else acc + 2 * b

    def hooked(bias):
        epilogue = Hook(branching, (Side(bias, (None, 'columns')),))
        return gemm.gemm(x, w, epilogue=epilogue, out_dtype=jnp.float32)

    (got,) = jax.vjp(hooked, bias)[1](jnp.ones((2, 4), jnp.float32))
    np.testing.assert_array_equal(np.asarray(got), np.full((1, 4), 2.0, np.float32))


@jax.custom_jvp
def _doubled(b):
    return 2 * b


@_doubled.defjvp
def _doubled_jvp(primals, tangents):
    (b,), (db,) = primals, tangents
    return 2 * b, 2 * db


def test_a_hook_with_a_custom_derivative_differentiates_in_reverse_mode():
    """An epilogue adding a side through a function of its own derivative (`jax.custom_jvp`): the reverse
    pass differentiates the hook by JAX at its own signature, the side's gradient each column's two rows'
    unit cotangents doubled, 4 (row 15222: a staged replay bound its equations without their parameters)."""
    x = jnp.ones((2, 8), jnp.float32)
    w = jnp.ones((8, 4), jnp.float32)
    bias = jnp.zeros((1, 4), jnp.float32)

    def hooked(bias):
        epilogue = Hook(lambda acc, b: acc + _doubled(b), (Side(bias, (None, 'columns')),))
        return gemm.gemm(x, w, epilogue=epilogue, out_dtype=jnp.float32)

    (got,) = jax.vjp(hooked, bias)[1](jnp.ones((2, 4), jnp.float32))
    np.testing.assert_array_equal(np.asarray(got), np.full((1, 4), 4.0, np.float32))


@jax.custom_jvp
def _tripled(acc):
    return 3 * acc


@_tripled.defjvp
def _tripled_jvp(primals, tangents):
    (acc,), (d_acc,) = primals, tangents
    return 3 * acc, 3 * d_acc


def test_an_epilogue_of_a_custom_derivative_on_its_accumulator_differentiates_both_paths():
    """An epilogue applying a function of its own derivative (`jax.custom_jvp`) to its accumulator and adding
    a side apart: every gradient, the rows', the matrix's (through the accumulator's path) and the side's
    (through its own), JAX's of the plain program exactly over small integers (row 15227)."""
    draw = np.random.default_rng(43)
    x = jnp.asarray(draw.integers(-3, 4, (64, 32)), jnp.float32)
    w = jnp.asarray(draw.integers(-3, 4, (32, 16)), jnp.float32)
    bias = jnp.asarray(draw.integers(-3, 4, (1, 16)), jnp.float32)
    dy = jnp.asarray(draw.integers(-3, 4, (64, 16)), jnp.float32)

    def hooked(x, w, bias):
        epilogue = Hook(lambda acc, b: _tripled(acc) + b, (Side(bias, (None, 'columns')),))
        return gemm.gemm(x, w, epilogue=epilogue, out_dtype=jnp.float32)

    def plain(x, w, bias):
        return 3 * (x @ w) + bias

    got = jax.vjp(hooked, x, w, bias)[1](dy)
    want = jax.vjp(plain, x, w, bias)[1](dy)
    for each, expected in zip(got, want, strict=True):
        np.testing.assert_array_equal(np.asarray(each), np.asarray(expected))


@pytest.mark.parametrize(("kernel", "capable"), [("cutlass", False), ("xla", False), ("mosaic", True)])
def test_epilogue_capable_answers_whether_the_selected_launch_takes_an_epilogue(kernel, capable):
    """`gemm.epilogue_capable` answers, reporting nothing, whether the launch a bare product takes accepts
    an epilogue: CUTLASS named on an A100 takes none, XLA's program is no launch, the template named does."""
    rows = jnp.zeros((ROWS, DEPTH), jnp.bfloat16)
    matrix = jnp.zeros((DEPTH, WIDTH), jnp.bfloat16)
    with generation.assumed("sm80"), generation.chosen(grouped_matmul=kernel), generation.routes() as found:
        assert gemm.epilogue_capable(rows, matrix, out_dtype=jnp.bfloat16) is capable
    assert not found


def _row_and_depth_scaled(x, r, g):
    return x * r[:, None] * g[None, :]


def test_an_amperes_prologue_reads_its_16_bit_side_vectors_whole():
    """A prologue of bf16 side vectors, one over its rows and one over its depth, on an A100's template: its
    launch lowers (row 15309: a bf16 depth vector's slice read from global memory took no whole 32-byte
    sector), and interpreted its value is XLA's exactly over small integers, the side read at fp32 and
    rounded back to its own dtype before the prologue sees it."""
    from kernel_compile import lowered_for

    draw = np.random.default_rng(71)
    x = jnp.asarray(draw.integers(-3, 4, (128, 128)), jnp.bfloat16)
    w = jnp.asarray(draw.integers(-3, 4, (128, 128)), jnp.bfloat16)
    r = jnp.asarray(draw.integers(-2, 3, (128,)), jnp.bfloat16)
    g = jnp.asarray(draw.integers(-2, 3, (128,)), jnp.bfloat16)

    def product(x, w, r, g):
        prologue = Hook(_row_and_depth_scaled, (Side(r, ('rows',)), Side(g, ('depth',))))
        return gemm.gemm(x, w, prologue=prologue, out_dtype=jnp.float32, interpret_on_cpu=True)

    with generation.chosen(grouped_matmul="mosaic"):
        lowered_for(product, (x, w, r, g), "sm80")
    with generation.assumed("sm80"), generation.chosen(grouped_matmul="xla"):
        expected = jax.jit(product)(x, w, r, g)
    with generation.assumed("sm80"), generation.chosen(grouped_matmul="mosaic"):
        actual = jax.jit(product)(x, w, r, g)
    np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))


@pytest.mark.parametrize(("kernel", "x64", "capable"), [("cutlass", False, False), ("mosaic", False, True),
                                                        ("mosaic", True, False)],
                         ids=["cutlass", "template", "template under x64"])
def test_epilogue_capable_answers_for_the_epilogue_a_call_hands_it(kernel, x64, capable):
    """`gemm.epilogue_capable` of a real epilogue, a bfloat16 bias's `[1, N]` fp32 side
    (`projections.bias_epilogue`), on abstract operands: CUTLASS named takes no epilogue, the template named
    takes it, and the template named where x64 is enabled refuses the product itself, which answers False
    rather than raising; each reporting nothing."""
    from dew.nn.kernels.projections import bias_epilogue

    rows = jax.ShapeDtypeStruct((ROWS, DEPTH), jnp.bfloat16)
    matrix = jax.ShapeDtypeStruct((DEPTH, WIDTH), jnp.bfloat16)
    hook = bias_epilogue(jnp.zeros((WIDTH,), jnp.bfloat16), WIDTH, jnp.bfloat16)
    with (jax.enable_x64(new_val=x64), generation.assumed("sm90"), generation.chosen(grouped_matmul=kernel),
          generation.routes() as found):
        assert gemm.epilogue_capable(rows, matrix, out_dtype=jnp.bfloat16, epilogue=hook) is capable
    assert not found
