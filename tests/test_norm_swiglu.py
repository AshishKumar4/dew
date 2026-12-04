"""The fused norms and SiLU products against XLA and float64, each kernel called itself (`fused_seam`),
interpreted on a CPU: off a GPU the selectors take XLA's arithmetic, a kernel named per call too.

Every operand gradient is checked, including the fp32 weight's column sum
and Liger's fp32-intermediate VJP contract. Ragged tiles and enough rows to make
each norm program accumulate multiple blocks exercise the masked paths.
Every output and gradient, the weight's column sum among them, is held by
check 1 against XLA's from the float64 function over its site's draws; a
step of 24,576 repeated rows holds the column sum's accumulation alone. The
bf16 VJPs keep wider intermediates than XLA's autodiff, so their contract is
distance from float64, not bitwise XLA agreement. Forwards retain each
model's cast sites.
"""

import dataclasses
import functools
import math

import jax
import jax.extend.core
import jax.numpy as jnp
import numpy as np
import pytest
from arm_arithmetic import drawn_on_the_host
from jax.sharding import Mesh, PartitionSpec
from reference_error import as_given, assert_as_exact, equations, with_gradients
from sharded import assert_runs_per_shard, placed_on
from tuned import each_config

from dew.nn import attention, norms
from dew.nn.activations import gated_product, packed_gated_product
from dew.nn.kernels import generation, norm_swiglu, tuning
from dew.nn.norms import RMSNorm, gated_rms_normalized, rms_normalized, stream_rms_normalized
from dew.training import TrainerAdvanced

pytestmark = pytest.mark.kernel


@pytest.mark.parametrize("platform", ["gpu", "rocm"])
def test_rocm_lowers_the_portable_silu_product_but_not_the_ptx_norm(platform):
    from jax.experimental.pallas import triton

    from dew.nn.kernels.lowered import custom_calls
    from dew.nn.kernels.selection import KernelRefused

    device = jax.sharding.AbstractDevice('gfx942', None, platform, 'gfx942')
    mesh = jax.sharding.AbstractMesh((1,), ('x',), abstract_device=device)
    rows = jax.ShapeDtypeStruct((16, 128), jnp.bfloat16)
    scale = jax.ShapeDtypeStruct((128,), jnp.float32)
    with jax.sharding.use_abstract_mesh(mesh):
        with generation.chosen(rms_norm='pallas'), pytest.raises(KernelRefused) as exc:
            norm_swiglu.rms_kernel('auto', rows, scale, rows.dtype, fp32_statistics=True)
        assert exc.value.first.code == 'capability'
        # A native AMD execution is not implied by the compiler frontend emitting this call.
        assert norm_swiglu.swiglu_kernel('auto', rows, rows) == 'xla'
        with generation.chosen(swiglu='pallas'):
            lowered = jax.jit(gated_product('swiglu')).trace(rows, rows).lower(lowering_platforms=('rocm',))
        assert any(call.target == triton.CUSTOM_CALL_TARGET_NAME for call in custom_calls(lowered))


def evaluated(function, operands, seed):
    """`function`'s output and its operands' gradients under the cotangent `seed`, pulled back through
    the gate (`reference_error.with_gradients`)."""
    return with_gradients(function)(*operands, seed)


def fused_seam(epsilon: float, dtype, offset: bool, after_cast: bool, *, axes=None):
    """The fused pre-norm seam called itself (`norm_swiglu.stream_rms_norm`), interpreted on a CPU, with
    `stream_rms_normalized`'s XLA arithmetic its portable path: the program a GPU's selector runs."""
    def portable(x, branch, scale):
        return stream_rms_normalized(x, branch, scale, epsilon, dtype, offset, after_cast,
                                     fp32_statistics=True, implementation="xla")

    return lambda x, branch, scale: norm_swiglu.stream_rms_norm(x, branch, scale, epsilon, dtype, offset,
                                                               after_cast, portable, axes=axes)


def fused_activated(epsilon: float, activation, *, axes=None):
    """The fused RMS norm with `activation` after it (`norm_swiglu.rms_norm`'s epilogue), as `fused_seam`
    is."""
    def portable(x, scale):
        return stream_rms_normalized(x, None, scale, epsilon, x.dtype, scale_offset=False,
                                     scale_after_cast=False, fp32_statistics=True, implementation="xla",
                                     activation=activation)[1]

    return lambda x, scale: norm_swiglu.rms_norm(x, scale, epsilon, x.dtype, offset=False, after_cast=False,
                                                 portable=portable, epilogue=activation, axes=axes)


def fused_gated(epsilon: float, dtype, activation: str, *, axes=None):
    """The fused gated norm called itself (`norm_swiglu.gated_rms_norm`), as `fused_seam` is."""
    def portable(x, gate, scale):
        return gated_rms_normalized(x, gate, scale, epsilon, dtype, activation, implementation="xla")

    return lambda x, gate, scale: norm_swiglu.gated_rms_norm(x, gate, scale, epsilon, dtype, activation,
                                                            portable, axes=axes)


def fused_unweighted(epsilon: float, *, axes=None):
    """`norms.unweighted_rmsnorm` fused (`norm_swiglu.rms_norm`'s `inverse_rounded`), as `fused_seam`
    is."""
    def portable(x, scale):
        return norms.unweighted_rmsnorm(x, epsilon, implementation="xla")

    return lambda x: norm_swiglu.rms_norm(x, None, epsilon, x.dtype, offset=False, after_cast=False,
                                          portable=portable, inverse_rounded=True, axes=axes)


def fused_swiglu(*, axes=None):
    """The fused SiLU product called itself (`norm_swiglu.swiglu`), as `fused_seam` is."""
    return lambda gate, up: norm_swiglu.swiglu(gate, up, gated_product("swiglu", implementation="xla"),
                                               axes=axes)


def fused_packed(*, axes=None):
    """The fused SiLU product of one packed projection called itself (`norm_swiglu.packed_swiglu`)."""
    return lambda gate_up: norm_swiglu.packed_swiglu(
        gate_up, packed_gated_product("swiglu", implementation="xla"), axes=axes)


def traced(fn, *args):
    """The equations of `fn`'s traced program, its sub-programs' in turn."""
    return list(equations(jax.make_jaxpr(fn)(*args)))


def resharded(graph) -> list:
    """The equations of `graph` (`traced`'s) that move an array between placements: every reshard but a
    literal's, which JAX 0.12.1 places on the mesh (an unplaced 0.0) moving nothing."""
    return [eq for eq in graph if eq.primitive is jax.extend.core.primitives.reshard_p
            and not isinstance(eq.invars[0], jax.extend.core.Literal)]


SEEDS = {(2, 3, 31): 32, (3, 257, 17): 32, (2, 3, 1000): 32, (4099, 256): 8, (24576, 17): 8,
         "unweighted": 32,
         "unweighted, one value": 512,
         "step of distinct rows": 8, (5, 1000): 32, (2, 3, 4, 31): 64, (2, 64, 16, 128): 8,
         (2, 1, 16, 128): 32, (7, 1000): 32, (3, 4096): 32, (5, 37): 32, (24576, 1000): 8, (2, 31): 32,
         "composed": 32, "gates": 8, (25, 9000): 8, "module": 8, "per shard": 8, "c53 rms_norm": 8,
         "c53 swiglu": 8}
"""Each shape's declared seeds for check 1 (`assert_as_exact`), sized by `seeds_for`: the fewest for which
XLA compared with itself resolves the factor in every output and gradient (on armada)."""


def assert_drawn_as_exact(fused, xla, exact, draw, leaves, label, seeds):
    """Check 1 over `draw`'s seeds: the kernel's outputs and gradients (`leaves` of `evaluated`) on par with
    XLA's, truth XLA's float64 run on the CPU."""
    def truth(operands, seed):
        with jax.default_device(jax.devices("cpu")[0]):
            return leaves(evaluated(exact, operands, seed))

    assert_as_exact(jax.jit(lambda operands, seed: leaves(evaluated(fused, operands, seed))),
                    jax.jit(lambda operands, seed: leaves(evaluated(xla, operands, seed))),
                    draw, label, seeds=seeds, truth_fn=truth)


def compare(functions, draw, labels, seeds, *, judged=None, site: str = ""):
    """Every output's dtype on `draw`'s first operands (`gated`); the accuracy of the `judged` labels (every
    one by default) held by check 1 over `draw`'s `seeds` (`assert_drawn_as_exact`), its site's label the
    labels' and `site`'s, where one test compares several (a GPU tier part's store holds one site a label)."""
    xla, pallas, exact = functions
    # Drawn on the host and their types alone read, nothing computed: a GPU tier part's prepare computes
    # nothing on its GPU before the site below.
    operands, seed = drawn_on_the_host(draw, 0)
    reference = jax.eval_shape(functools.partial(evaluated, xla), operands, seed)
    actual = jax.eval_shape(functools.partial(evaluated, pallas), operands, seed)
    gated(labels, actual, reference)

    def leaves(result):
        return {label: value for label, value in zip(labels, result, strict=True)
                if value is not None and label in (judged or labels)}

    assert_drawn_as_exact(pallas, xla, exact, draw, leaves, " ".join(judged or labels) + site, seeds)


def gated(labels, actual, reference):
    """Every output and gradient's dtype, XLA's (its accuracy is check 1's)."""
    for label, mine, theirs in zip(labels, actual, reference, strict=True):
        if mine is None:
            assert theirs is None
            continue
        assert mine.dtype == theirs.dtype, label


def norm_functions(dtype, offset, after_cast):
    """XLA's norm into `dtype`, the fused one (`fused_seam`'s, adding no branch) and XLA's in float64."""
    def norm(output_dtype, x, scale):
        return rms_normalized(x, scale, 1e-5, output_dtype, offset, after_cast, fp32_statistics=True,
                              implementation="xla")

    seam = fused_seam(1e-5, dtype, offset, after_cast)
    return (functools.partial(norm, dtype), lambda x, scale: seam(x, None, scale)[1],
            functools.partial(norm, jnp.float64))


def drawn_key(index: int, draw: int):
    """The key of an operand's `index` in draw `draw` of a check-1 comparison, draw 0 the key itself."""
    return jax.random.key(index) if draw == 0 else jax.random.fold_in(jax.random.key(index), draw)


def norm_operands(shape, dtype, scale_dtype, draw: int = 0):
    x = jax.random.normal(drawn_key(23, draw), shape).astype(dtype)
    scale = None if scale_dtype is None else (
        0.7 + 0.2 * jax.random.normal(drawn_key(24, draw), (shape[-1],))).astype(scale_dtype)
    seed = jax.random.normal(drawn_key(25, draw), shape).astype(dtype)
    return (x, scale), seed


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16])
@pytest.mark.parametrize("streamed", [False, True])
def test_a_wide_rows_norm_walks_its_columns_and_holds_the_float64_gate(dtype, streamed):
    """Row 820: rows past the register tile (`norm_swiglu.NARROW_WIDTH`, 8192), 9000 features, three steps of
    `WIDE_COLUMNS` the last a partial one, 25 rows over three programs of the reverse (each walking several
    row blocks into its partial row), normed by the fused kernels interpreted on a CPU: the mean square
    summed a step at a time, the input's cotangent from the whole row's reduction, the weight's partial
    sums each program's row in memory; with a residual stream too. The fused seam called itself
    (`fused_seam`), whatever route the selector derives for the cell: its output and every gradient on par
    with XLA's (check 1)."""
    seam = fused_seam(1e-5, dtype, offset=False, after_cast=False)

    def xla(output_dtype, x, branch, scale):
        return stream_rms_normalized(x, branch, scale, 1e-5, output_dtype, scale_offset=False,
                                     scale_after_cast=False, fp32_statistics=True, implementation="xla")[1]

    def draw(seed):
        (x, scale), cotangent = norm_operands((25, 9000), dtype, jnp.float32, seed)
        if not streamed:
            return (x, scale), cotangent
        return (x, jax.random.normal(drawn_key(26, seed), x.shape).astype(dtype), scale), cotangent

    labels = ("y", "x", "branch", "scale") if streamed else ("y", "x", "scale")

    def without_branch(function):
        return function if streamed else lambda x, scale: function(x, None, scale)

    compare((without_branch(functools.partial(xla, dtype)), without_branch(lambda x, b, s: seam(x, b, s)[1]),
             without_branch(functools.partial(xla, jnp.float64))),
            draw, labels, SEEDS[(25, 9000)])


def test_an_activation_after_the_norm_is_the_kernels_where_it_maps_each_element_alone():
    """Row 821: the fused norm applies an activation after it (`RMSNorm.activation`, a U-Net's output norm's
    swish) where `norm_swiglu.elementwise` holds: every equation maps each element alone and Pallas's Triton
    lowering takes it. Activations of one element each, exact gelu's erfc aside, take the kernel; one that
    reads other elements or positions takes XLA's, a square tile's transpose among them; one reading its
    operand's extents (`y / y.shape[-1]`) takes the kernel, read at the call's shape."""
    from dew.nn import activations

    for function in (jax.nn.silu, jax.nn.swish, activations.silu, jax.nn.relu, activations.gelu_tanh,
                     jax.nn.sigmoid, jnp.tanh, lambda x: x / x.shape[-1], lambda x: x * x.size,
                     lambda x: x + jnp.ones((2, 3), x.dtype)):
        assert norm_swiglu.elementwise(function, (2, 3)), function
    positions = jnp.arange(6.0).reshape(2, 3)
    jitted = jax.jit(lambda x: x * positions)
    for function in (activations.gelu_exact, jax.nn.softmax, lambda x: jnp.cumsum(x, -1), lambda x: x.T,
                     lambda x: x + jnp.arange(3.0), lambda x: x.sum(-1), lambda x: x * positions,
                     lambda x: jitted(x)):
        assert not norm_swiglu.elementwise(function, (2, 3)), function
    # A transpose or a reversal of a square tile keeps its shape and reads each element at another's place
    # (an exclusion list of positional operations let the transpose through).
    for function in (lambda x: x.T, lambda x: jnp.flip(x, -1), lambda x: jnp.swapaxes(x, 0, 1) * 2):
        assert not norm_swiglu.elementwise(function, (3, 3)), function
    x = jnp.ones((4, 64), jnp.bfloat16)
    with generation.assumed("sm90"):
        assert norm_swiglu.rms_kernel("auto", x, jnp.ones((64,)), jnp.bfloat16, fp32_statistics=True,
                                      epilogue=jax.nn.swish) == "pallas"
        assert norm_swiglu.rms_kernel("auto", x, jnp.ones((64,)), jnp.bfloat16, fp32_statistics=True,
                                      epilogue=jax.nn.softmax) == "xla"


def _fused_norm(activation):
    """The fused norm in fp32 with `activation` after it, its arithmetic in XLA where it differentiates."""
    def portable(x, branch, scale):
        return stream_rms_normalized(x, branch, scale, 1e-5, jnp.float32, scale_offset=False,
                                     scale_after_cast=False, fp32_statistics=True, implementation="xla",
                                     activation=activation)

    def fused(x, scale):
        return norm_swiglu.stream_rms_norm(x, None, scale, 1e-5, jnp.float32, offset=False, after_cast=False,
                                           portable=portable, epilogue=activation)[1]

    def plain(output_dtype, x, scale):
        return stream_rms_normalized(x, None, scale, 1e-5, output_dtype, scale_offset=False,
                                     scale_after_cast=False, fp32_statistics=True, implementation="xla",
                                     activation=activation)[1]

    return fused, plain


@pytest.mark.parametrize("activation", [lambda y: y / y.shape[-1],
                                        lambda y: y / (y.shape[-1] if y.shape[-1] > 8 else 1)])
def test_a_norms_activation_reading_its_width_divides_by_the_rows_not_a_padded_tiles(activation):
    """An activation reading its operand's shape after the fused norm, interpreted on a CPU at a width no
    tile divides (9 columns, a 16-wide tile): its output and its input's and weight's gradients on par with
    XLA's (check 1), which reads the row's 9 columns, as the kernel reads the activation's graph traced at
    the call's shape, where a tile's 16 put every output off by 9/16."""
    fused, plain = _fused_norm(activation)
    compare((functools.partial(plain, jnp.float32), fused, functools.partial(plain, jnp.float64)),
            lambda draw: norm_operands((2, 3, 9), jnp.float32, jnp.float32, draw), ("y", "x", "weight"),
            SEEDS[(2, 3, 31)])


@pytest.mark.parametrize("taken", [True, False])
def test_a_norms_activation_choosing_a_branch_runs_on_the_tile(taken):
    """An activation choosing between two elementwise branches by a scalar it closes over (`lax.cond`, whose
    branch programs JAX keeps in a tuple), interpreted on a CPU at a width no tile divides: the kernel takes
    it (`norm_swiglu.elementwise`) and runs each branch's program on its tile, its output and gradients on
    par with XLA's (check 1), where the branches kept the call's shape and failed on the tile."""
    def activation(y):
        return jax.lax.cond(jnp.asarray(taken), lambda v: v * 2, lambda v: v + 1, y)

    assert norm_swiglu.elementwise(activation, (2, 3, 9))
    fused, plain = _fused_norm(activation)
    compare((functools.partial(plain, jnp.float32), fused, functools.partial(plain, jnp.float64)),
            lambda draw: norm_operands((2, 3, 9), jnp.float32, jnp.float32, draw), ("y", "x", "weight"),
            SEEDS[(2, 3, 31)])


@pytest.mark.parametrize("taken", [True, False])
def test_a_norms_activation_choosing_a_branch_by_a_known_predicate_lowers_for_a_gpu(taken):
    """The fused norm with an activation choosing between two branches by a predicate it closes over
    (`lax.cond` on a constant), lowered through Pallas's Triton lowering for an H100 on this CPU: the branch
    the predicate names runs on the tile, where Triton's conditional rule, which reads its index's MLIR type,
    failed on the constant ("'TypedNdArray' object has no attribute 'type'", on an A100 and a GH200)."""
    fused, _ = _fused_norm(lambda y: jax.lax.cond(jnp.asarray(taken), lambda v: v * 2, lambda v: v + 1, y))
    mesh = generation.gpu_mesh(Mesh(np.array(jax.devices()[:1]), ("data",)), "sm90")
    with generation.assumed("sm90"), jax.sharding.use_abstract_mesh(mesh):
        jax.jit(fused).trace(jax.ShapeDtypeStruct((2, 3, 32), jnp.float32),
                             jax.ShapeDtypeStruct((32,), jnp.float32)).lower(lowering_platforms=("cuda",))


def a_norm_with_dews_silu_after_it_holds_the_float64_gate():
    """The fused fp32 norm with Dew's own silu after it (`activations.silu`, `x` times the one logistic, a
    declared tangent over a marked span the kernel's lowering runs as its body), its output and its input's
    and weight's gradients on par with XLA's (check 1): interpreted on a CPU, and compiled through Pallas's
    Triton lowering on a GPU (tests/test_gpu_numerics.py), where a span the lowering cannot take fails the
    launch (row 7371)."""
    from dew.nn import activations

    assert norm_swiglu.elementwise(activations.silu, (2, 3, 31))
    fused, plain = _fused_norm(activations.silu)
    compare((functools.partial(plain, jnp.float32), fused, functools.partial(plain, jnp.float64)),
            lambda draw: norm_operands((2, 3, 31), jnp.float32, jnp.float32, draw), ("y", "x", "weight"),
            SEEDS[(2, 3, 31)])


def test_a_norm_with_dews_silu_after_it_holds_the_float64_gate():
    """`a_norm_with_dews_silu_after_it_holds_the_float64_gate`, interpreted on a CPU."""
    a_norm_with_dews_silu_after_it_holds_the_float64_gate()


def test_a_norms_activation_keeps_its_own_derivative():
    """A custom derivative after the fused norm stays its own: relu's is 0 at 0, where its primal's maximum
    splits its slope in half. A row of zeros norms to zeros, whose cotangent relu stops: the fused norm's
    input gradient there is XLA's, zeros, bit for bit."""
    fused, plain = _fused_norm(jax.nn.relu)
    x = jnp.concatenate([jnp.zeros((1, 9)), jax.random.normal(jax.random.key(0), (1, 9))]).astype(jnp.float32)
    scale, cotangent = jnp.ones((9,), jnp.float32), jnp.ones((2, 9), jnp.float32)
    ours = jax.vjp(fused, x, scale)[1](cotangent)[0]
    theirs = jax.vjp(functools.partial(plain, jnp.float32), x, scale)[1](cotangent)[0]
    np.testing.assert_array_equal(np.asarray(ours[0]), np.asarray(theirs[0]))
    assert not np.any(np.asarray(ours[0]))


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16])
@pytest.mark.parametrize("after_cast", [False, True])
@pytest.mark.parametrize("weight_first", [False, True])
def test_a_norms_activation_and_every_gradient_hold_the_float64_gate(dtype, after_cast, weight_first):
    """The fused norm with a swish after it (row 821: `_rms_forward`'s epilogue on the fp32 norm before its
    one cast, `_rms_backward`'s cotangent through the activation at the forward's own pre-activation norm,
    associated and rounded as the forward did it), interpreted on a CPU: its output and every gradient on
    par with XLA's (check 1)."""
    if after_cast and weight_first:
        pytest.skip("a weight folded into the inverse multiplies before any cast")

    def norm(output_dtype, x, scale, implementation="xla"):
        return stream_rms_normalized(x, None, scale, 1e-5, output_dtype, scale_offset=False,
                                     scale_after_cast=after_cast, fp32_statistics=True,
                                     implementation=implementation, activation=jax.nn.swish,
                                     weight_first=weight_first)[1]

    def fused(x, scale):
        def portable(x, branch, scale):
            return stream_rms_normalized(x, branch, scale, 1e-5, dtype, scale_offset=False,
                                         scale_after_cast=after_cast, fp32_statistics=True,
                                         implementation="xla", activation=jax.nn.swish,
                                         weight_first=weight_first)

        return norm_swiglu.stream_rms_norm(x, None, scale, 1e-5, dtype, offset=False, after_cast=after_cast,
                                           portable=portable, weight_first=weight_first,
                                           epilogue=jax.nn.swish)[1]

    # The weight's gradient is check 1's alone ("weight", not "scale"): its rows' cotangents pass through the
    # activation's derivative first, so no exact sum of the forward's rounded factors states its rounding.
    compare((functools.partial(norm, dtype), fused, functools.partial(norm, jnp.float64)),
            lambda draw: norm_operands((2, 3, 31), dtype, jnp.float32, draw), ("y", "x", "weight"),
            SEEDS[(2, 3, 31)])


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16, jnp.float16])
@pytest.mark.parametrize("scale_dtype", [None, jnp.float32, jnp.bfloat16, jnp.float16])
@pytest.mark.parametrize("offset", [False, True])
@pytest.mark.parametrize("after_cast", [False, True])
def test_rms_variants_and_every_gradient(dtype, scale_dtype, offset, after_cast):
    compare(norm_functions(dtype, offset, after_cast),
            lambda draw: norm_operands((2, 3, 31), dtype, scale_dtype, draw), ("y", "x", "scale"),
            SEEDS[(2, 3, 31)])


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16, jnp.float16])
@pytest.mark.parametrize("scale_dtype", [jnp.float32, jnp.bfloat16])
@pytest.mark.parametrize("offset", [False, True])
def test_a_weight_folded_into_the_inverse_associates_as_flax_and_takes_every_gradient(dtype, scale_dtype,
                                                                                       offset):
    """`rms_normalized(..., weight_first=True)`: the weight folded into the inverse RMS before the rows,
    Flax's `nn.RMSNorm` (`x * (rsqrt(mean + eps) * w)`, every step in fp32, cast once). XLA's path computes
    exactly that, Flax's module's own output bitwise; the fused norm takes it (interpreted on this CPU),
    its output and every gradient on par with XLA's by check 1. A cast between the weight and the rows
    (`scale_after_cast`) has no fold to make, and is refused."""
    from flax import linen as nn

    def xla(output_dtype, x, scale):
        return rms_normalized(x, scale, 1e-5, output_dtype, scale_offset=offset, scale_after_cast=False,
                              fp32_statistics=True, implementation="xla", weight_first=True)

    def portable(x, branch, scale):
        return stream_rms_normalized(x, branch, scale, 1e-5, dtype, scale_offset=offset,
                                     scale_after_cast=False, fp32_statistics=True, implementation="xla",
                                     weight_first=True)

    def fused(x, scale):
        return norm_swiglu.stream_rms_norm(x, None, scale, 1e-5, dtype, offset=offset, after_cast=False,
                                           portable=portable, weight_first=True)[1]

    (x, scale), _ = norm_operands((3, 5, 64), dtype, scale_dtype)
    # The offset adds in the stored weight's dtype, as Dew's norm adds it.
    weight = scale + 1.0 if offset else scale
    flax = nn.RMSNorm(epsilon=1e-5, dtype=jnp.float32, param_dtype=weight.dtype)
    expected = flax.apply({"params": {"scale": weight}}, x.astype(jnp.float32)).astype(dtype)
    np.testing.assert_array_equal(np.asarray(jax.jit(functools.partial(xla, dtype))(x, scale), np.float32),
                                  np.asarray(expected, np.float32))
    compare((functools.partial(xla, dtype), fused, functools.partial(xla, jnp.float64)),
            lambda draw: norm_operands((2, 3, 31), dtype, scale_dtype, draw), ("y", "x", "scale"),
            SEEDS[(2, 3, 31)])
    with pytest.raises(ValueError):
        rms_normalized(x, scale, 1e-5, dtype, scale_offset=offset, scale_after_cast=True,
                       fp32_statistics=True, weight_first=True)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16, jnp.float16])
@pytest.mark.parametrize("case", ["random-2x3x31", "random-3x257x17", "random-5x2x128", "aligned-1x128",
                                  "large-1x128", "small-1x128"])
def test_the_unweighted_norm_rounds_its_inverse_and_takes_every_gradient_fused(dtype, case):
    """`norms.unweighted_rmsnorm` fused (`norm_swiglu.rms_norm`'s `inverse_rounded`): the inverse RMS
    reduced in fp32 and rounded to the input's dtype before it multiplies, as DeepSeek-V4's and GLM's
    unweighted norms round it, and its reverse rounded where XLA's is; its output and input gradient
    on par with XLA's by check 1, over random rows; rows of one value under a cotangent of one value, whose
    two gradient contributions cancel (each drawn from 1 to 2); and rows of one value under cotangents
    of one value at the format's edge, 2**119 (2**7 in fp16) times one from 1 to 2, finite through XLA's
    transposes, and a subnormal (2**-140 in fp32, 2**-130 in bf16, 2**-20 in fp16) times one from 1 to 2,
    which they do not halve."""
    def unweighted(x):
        return norms.unweighted_rmsnorm(x, 1e-6, implementation="xla")

    kind, shape = case.split("-")
    shape = tuple(int(size) for size in shape.split("x"))
    # A cotangent at each format's edge: 2**8 below its largest finite (fp16's 2**16, bf16's and fp32's
    # 2**128), which the gradient's terms grow by within it, and a subnormal.
    large, small = {jnp.dtype(jnp.float16): (7, -20), jnp.dtype(jnp.bfloat16): (119, -130)}.get(
        jnp.dtype(dtype), (119, -140))
    edge = {"aligned": 1.0, "large": 2.0 ** large, "small": 2.0 ** small}.get(kind)

    def draw(seed):
        keys = jax.random.split(jax.random.fold_in(jax.random.key(26), seed))
        if edge is None:
            return (jax.random.normal(keys[0], shape).astype(dtype),), jax.random.normal(
                keys[1], shape).astype(dtype)
        value, cotangent = jax.random.uniform(keys[0], (2,), minval=1.0, maxval=2.0)
        return (jnp.full(shape, value, dtype),), jnp.full(shape, edge * cotangent, dtype)

    # A row of one value is one value's evidence a draw: its sites take the seeds `seeds_for` sizes them at.
    compare((unweighted, fused_unweighted(1e-6), unweighted), draw, ("y", "x"),
            SEEDS["unweighted" if edge is None else "unweighted, one value"])


@pytest.mark.parametrize("exponent", [7, 14])
def test_the_fused_unweighted_norms_fp16_gradient_meets_fp16s_edge_where_xlas_does(exponent):
    """The fused unweighted norm's fp16 input gradient at a cotangent of 2**7 (the parity case's edge) and
    2**14 (its edge before row 823 narrowed it, workaround audit group 45), rows of one value: finite where
    XLA's program's is and not where it is not (each gradient term grows by up to 2**8 within the model's
    fp16 cast sites, which the kernel keeps, so past 2**8 below fp16's largest both overflow: a boundary of
    the format the model computes in, not of the kernel)."""
    x = jnp.full((4, 128), 1.5, jnp.float16)
    cotangent = jnp.full((4, 128), 1.25 * 2.0 ** exponent, jnp.float16)

    def unweighted(x):
        return norms.unweighted_rmsnorm(x, 1e-6, implementation="xla")

    finite = [np.isfinite(np.asarray(jax.vjp(f, x)[1](cotangent)[0], np.float64))
              for f in (fused_unweighted(1e-6), unweighted)]
    np.testing.assert_array_equal(*finite)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16, jnp.float16])
@pytest.mark.parametrize("shape", [(7, 1000), (3, 4096), (3, 257, 17)])
def test_rms_ragged_widths_and_many_rows(dtype, shape):
    compare(norm_functions(dtype, offset=True, after_cast=True),
            lambda draw: norm_operands(shape, dtype, jnp.float32, draw), ("y", "x", "scale"), SEEDS[shape])


@pytest.mark.parametrize("rows", ["repeated", "distinct"])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16, jnp.float16])
def test_rms_weight_gradient_accumulates_a_full_step_of_rows(dtype, rows):
    """Repeated tokens hold the row arithmetic fixed while the column sum grows to Qwen3.5-0.8B's size,
    isolating partial-sum error from bf16 midpoint flips: the weight gradient holds check 1 over the
    step's draws. Repeated rows give the output and input gradient one row's evidence a draw, so the same
    launch holds all three over a third of a step of distinct rows too (8192, its weight gradient's sum
    thousands of rows long; the full step's sum is the repeated case's to hold). Each is its own case, so
    each fits its group's 120 s: both in one ran 129 s, and the full step of distinct rows alone 121-162 s
    (row 4458, NS4458-1)."""
    functions = norm_functions(dtype, offset=True, after_cast=True)

    if rows == "repeated":
        compare(functions, lambda draw: full_step(dtype, draw), ("y", "x", "scale"), SEEDS[(24576, 1000)],
                judged=("scale",))
    else:
        compare(functions, functools.partial(norm_operands, (8192, 1000), dtype, jnp.float32),
                ("y", "x", "scale"), SEEDS["step of distinct rows"])


def test_a_weight_gradient_past_fp32s_range_is_an_infinity_as_xlas():
    """A weight gradient whose column sum overflows fp32 is +inf, as XLA's sum and the shared
    finalization give it (`precision.compensated_total`), not the NaN the compensated pair's residual
    past the infinity (inf - inf) would make: four rows of ones under cotangents of 1e38."""
    xla, fused, _ = norm_functions(jnp.float32, offset=False, after_cast=False)
    x, scale = jnp.ones((4, 128), jnp.float32), jnp.ones((128,), jnp.float32)
    seed = jnp.full(x.shape, 1e38, jnp.float32)

    def weight_gradient(norm):
        return jax.vjp(lambda scale: norm(x, scale), scale)[1](seed)[0]

    expected = weight_gradient(xla)
    assert np.isposinf(np.asarray(expected)).all()
    np.testing.assert_array_equal(np.asarray(weight_gradient(fused)), np.asarray(expected))


def full_step(dtype, draw: int = 0):
    """24,576 rows of one repeated 1000-wide token, so the weight gradient's sums reach a step's
    length (`test_rms_weight_gradient...`)."""
    (row, scale), seed = norm_operands((1, 1000), dtype, jnp.float32, draw)
    x = jnp.broadcast_to(row, (24576, 1000))
    return (x, scale), jnp.broadcast_to(seed, x.shape)


def swiglu_operands(shape, dtype, draw: int = 0):
    """SwiGLU's gate and up projections and a cotangent in `dtype`, at a draw."""
    keys = jax.random.split(jax.random.fold_in(jax.random.key(31), draw), 3)
    gate, up, seed = (jax.random.normal(key, shape).astype(dtype) for key in keys)
    return (gate, up), seed


def each_config_holds(kernel, functions, draw, labels, seeds):
    """Each config the tuner may pick for `kernel` (`each_config` on `draw`'s first operands): the fused
    function, traced under it, held as `compare` holds it."""
    operands, seed = drawn_on_the_host(draw, 0)
    configs = each_config(kernel, functools.partial(evaluated, functions[1]), operands, seed)
    assert len(configs) > 1
    # Each config's site its own: a GPU flow's cells share their test's store, which holds one site a label
    # (the norm cells' "y x scale" at every kernel, dtype, row shape and config collided there).
    over = ", ".join(f"{np.shape(leaf)} {np.dtype(leaf.dtype).name}" for leaf in jax.tree.leaves(operands))
    for pin, config in configs:
        try:
            with tuning.pinned({pin: config}):
                compare(functions, draw, labels, seeds, site=f", {kernel.__name__} at {config} over {over}")
        except AssertionError as error:
            error.add_note(f"{kernel.__name__} at {config}")
            raise


def every_config_of_the_norm_kernels_holds_the_float64_gate(kernel, dtype, operands):
    """Each config the tuner may pick, at a step's rows, at rows wider than
    a tile holds two of, and at rows narrow enough for its tallest tiles:
    its variants are only configs proven here (`KernelOp.variants`)."""
    # A step's launch over distinct rows: repeated rows give the output and input gradient one row's evidence.
    draw, shape = {"full step": (functools.partial(norm_operands, (24576, 1000), dtype, jnp.float32),
                                 "step of distinct rows"),
                   "wide rows": (functools.partial(norm_operands, (3, 4096), dtype, jnp.float32), (3, 4096)),
                   "narrow rows": (functools.partial(norm_operands, (4099, 256), dtype, jnp.float32),
                                   (4099, 256))}[operands]
    each_config_holds(kernel, norm_functions(dtype, offset=True, after_cast=True), draw,
                      ("y", "x", "scale"), SEEDS[shape])


def every_config_of_the_swiglu_kernels_holds_the_float64_gate(kernel, dtype):
    """Each block and warp count, over a ragged tail of elements."""
    xla = gated_product("swiglu", implementation="xla")
    each_config_holds(kernel, (xla, fused_swiglu(), xla),
                      functools.partial(swiglu_operands, (3, 257, 17), dtype), ("y", "gate", "up"),
                      SEEDS[(3, 257, 17)])


def test_random_bf16_gradients_keep_fp32_intermediates_near_float64():
    """The real-row stress holds every output and gradient on par with XLA's by check 1, plus the
    independent exact-sum accumulation check. BF16 gradients deliberately do not reproduce XLA's
    intermediate roundings."""
    compare(norm_functions(jnp.bfloat16, offset=True, after_cast=True),
            functools.partial(norm_operands, (24576, 17), jnp.bfloat16, jnp.float32), ("y", "x", "scale"),
            SEEDS[(24576, 17)])


@pytest.mark.parametrize("input_dtype,output_dtype", [(jnp.bfloat16, jnp.float32),
                                                       (jnp.float32, jnp.bfloat16)])
@pytest.mark.parametrize("after_cast", [False, True])
def test_rms_output_dtype_is_independent_of_input(input_dtype, output_dtype, after_cast):
    def draw(draw):
        operands, seed = norm_operands((5, 37), input_dtype, jnp.float32, draw)
        return operands, seed.astype(output_dtype)

    compare(norm_functions(output_dtype, offset=False, after_cast=after_cast), draw, ("y", "x", "scale"),
            SEEDS[(5, 37)])


def stream_seam(dtype, joined: bool, *, fused: bool = False):
    """The pre-norm seam `(stream, normed)` over `x`, plus `branch` where `joined`: XLA's, or `fused` the
    kernel's (`fused_seam`)."""
    seam = fused_seam(1e-5, dtype, offset=True, after_cast=True) if fused else (
        lambda x, branch, scale: stream_rms_normalized(x, branch, scale, 1e-5, dtype, scale_offset=True,
                                                       scale_after_cast=True, fp32_statistics=True,
                                                       implementation="xla"))
    return lambda x, branch, scale: seam(x, branch if joined else None, scale)


@pytest.mark.parametrize("joined", [False, True])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16, jnp.float16])
@pytest.mark.parametrize("shape", [(2, 3, 31), (3, 257, 17), (5, 1000)])
def test_stream_seam_takes_the_add_and_the_stream_cotangent(joined, dtype, shape):
    """The kernel's sum is XLA's to the bit on the first draw; the norm and every gradient, the stream's
    cotangent folded into dx, hold check 1 over the shape's seeds."""
    def draw(seed):
        keys = jax.random.split(jax.random.fold_in(jax.random.key(23), seed), 5)
        x, dy, branch, ds = (jax.random.normal(keys[index], shape).astype(dtype) for index in (0, 2, 3, 4))
        return (x, branch, 0.7 + 0.2 * jax.random.normal(keys[1], shape[-1:])), (ds, dy)

    def leaves(result):
        (_, normed), dx, dbranch, dscale = result
        return {"y": normed, "x": dx, "scale": dscale, **({"branch": dbranch} if joined else {})}

    operands, seed = draw(0)
    fused = stream_seam(dtype, joined, fused=True)
    reference = jax.jit(functools.partial(evaluated, stream_seam(dtype, joined)))(operands, seed)
    (stream, _), *gradients = jax.jit(functools.partial(evaluated, fused))(operands, seed)
    (reference_stream, _), *reference_gradients = reference
    np.testing.assert_array_equal(stream, reference_stream)
    if not joined:
        assert not np.any(np.asarray(gradients[1])) and not np.any(np.asarray(reference_gradients[1]))
    assert [gradient.dtype for gradient in gradients] == [gradient.dtype for gradient in reference_gradients]
    assert_drawn_as_exact(fused, stream_seam(dtype, joined), stream_seam(jnp.float64, joined), draw, leaves,
                          "stream seam", SEEDS[shape])


def assert_gated_norm_holds(draw, activation, output, name, seeds):
    """The fused gated norm keeps XLA's output and gradient dtypes on `draw(0)`, and holds check 1 for its
    output and its input, gate and weight gradients, in `output`, over `seeds` draws."""
    def gated(dtype):
        return lambda x, gate, scale: gated_rms_normalized(x, gate, scale, 1e-6, dtype, activation,
                                                           implementation="xla")

    def leaves(result):
        return dict(zip(("y", "x", "gate", "scale"), result, strict=True))

    operands, dy = draw(0)
    fused = fused_gated(1e-6, output, activation)
    actual = jax.jit(functools.partial(evaluated, fused))(operands, dy)
    reference = jax.jit(functools.partial(evaluated, gated(output)))(operands, dy)
    assert [value.dtype for value in actual] == [value.dtype for value in reference]
    assert_drawn_as_exact(fused, gated(output), gated(jnp.float64), draw, leaves, name, seeds)


@pytest.mark.parametrize("activation", ["silu", "sigmoid"])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16, jnp.float16])
@pytest.mark.parametrize("shape", [(2, 3, 4, 31), (2, 64, 16, 128)])
@pytest.mark.parametrize("gate_dtype", ["same", jnp.bfloat16])
def test_gated_norm_and_every_gradient_hold_the_float64_gate(activation, dtype, shape, gate_dtype):
    """Qwen3-Next's gated norm: the kernel's output and its input, gate and weight gradients on par
    with XLA's over the shape's seeds (check 1), its gate in the input's dtype or in bf16 beside an
    fp32 input, as a decode step's recurrence hands it over."""
    def draw(seed):
        keys = jax.random.split(jax.random.fold_in(jax.random.key(51), seed), 4)
        x, gate, dy = (jax.random.normal(key, shape).astype(dtype) for key in keys[:3])
        gate = gate if gate_dtype == "same" else gate.astype(gate_dtype)
        return (x, gate, 0.7 + 0.2 * jax.random.normal(keys[3], shape[-1:])), dy

    assert_gated_norm_holds(draw, activation, dtype, "gated norm", SEEDS[shape])


@pytest.mark.parametrize("activation", ["silu", "sigmoid"])
@pytest.mark.parametrize("output", [jnp.float32, jnp.bfloat16])
@pytest.mark.parametrize("shape", [(2, 3, 4, 31), (2, 1, 16, 128)])
def test_a_decode_steps_gated_norm_of_an_fp32_input_by_a_bf16_gate_holds_the_float64_gate(activation, output,
                                                                                           shape):
    """A decode step's gated norm (Qwen3-Next's, Kimi's): the recurrence's fp32 output gated by its bf16
    projection, the gate read in fp32 as XLA widens it, cast once to `output`; its output and its input,
    gate and weight gradients, each in its operand's dtype, on par with XLA's over the shape's seeds."""
    def draw(seed):
        keys = jax.random.split(jax.random.fold_in(jax.random.key(61), seed), 4)
        x, gate, dy = (jax.random.normal(key, shape) for key in keys[:3])
        scale = 0.7 + 0.2 * jax.random.normal(keys[3], shape[-1:])
        return (x, gate.astype(jnp.bfloat16), scale), dy.astype(output)

    assert_gated_norm_holds(draw, activation, output, "decode gated norm", SEEDS[shape])


@pytest.mark.parametrize("packed", [False, True])
def test_large_swiglu_cotangent_is_scaled_by_up_before_the_silu_pull(packed):
    gate = jnp.full((1, 32), 2, jnp.bfloat16)
    up = jnp.full_like(gate, 0.5)
    dy = jnp.full_like(gate, 1.9375 * 2.0 ** 127)
    if packed:
        _, pull = jax.vjp(fused_packed(), jnp.stack((gate, up), axis=-2))
        dg = pull(dy)[0][..., 0, :]
    else:
        _, pull = jax.vjp(fused_swiglu(), gate, up)
        dg, _ = pull(dy)
    # Independent reference: evaluate the written product's derivative in FP64 before BF16 rounding.
    with jax.enable_x64(new_val=True):
        _, reference = jax.vjp(lambda x: jax.nn.silu(x) * up.astype(jnp.float64), gate.astype(jnp.float64))
        (expected,) = reference(dy.astype(jnp.float64))
    np.testing.assert_array_equal(dg, expected.astype(jnp.bfloat16))


@pytest.mark.parametrize("packed", [False, True])
def test_the_accurate_swiglu_gate_gradient_holds_where_the_cotangent_times_up_overflows(packed):
    """Row 15166: under the accurate numerics the gate's gradient at gate = 0, up = 2 and dy = 2^127 is its
    finite 2^127, where `dy * up` (the reference's order, the default's) overflows first."""
    gate = jnp.zeros((1, 32), jnp.bfloat16)
    up = jnp.full_like(gate, 2.0)
    dy = jnp.full_like(gate, 2.0 ** 127)
    with generation.run_precision(dataclasses.replace(generation.numerics(), forms="accurate")):
        if packed:
            _, pull = jax.vjp(fused_packed(), jnp.stack((gate, up), axis=-2))
            dg = pull(dy)[0][..., 0, :]
        else:
            _, pull = jax.vjp(fused_swiglu(), gate, up)
            dg, _ = pull(dy)
    np.testing.assert_array_equal(dg, jnp.full_like(gate, 2.0 ** 127))


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16, jnp.float16])
@pytest.mark.parametrize("shape", [(2, 3, 1000), (3, 4096), (3, 257, 17)])
def test_swiglu_forward_and_both_gradients(dtype, shape):
    xla = gated_product("swiglu", implementation="xla")
    compare((xla, fused_swiglu(), xla), functools.partial(swiglu_operands, shape, dtype), ("y", "gate", "up"),
            SEEDS[shape])


@pytest.mark.parametrize("fused", [True, False])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16, jnp.float16])
@pytest.mark.parametrize("shape", [(2, 3, 1000), (3, 4096), (3, 257, 17)])
def test_a_packed_projections_swiglu_is_the_apart_one_read_in_place(fused, dtype, shape):
    """One packed projection's `[..., 2, H]` output, gate then up: the
    kernel's packed launch and XLA's product read the halves where they lie
    and give the apart product's output and both gradients bit for bit, the
    gradient in the packed layout, so the apart product's float64 gate
    holds for them."""
    gate_up = jax.random.normal(jax.random.key(34), (*shape[:-1], 2, shape[-1])).astype(dtype)
    seed = jax.random.normal(jax.random.key(35), shape).astype(dtype)
    packed = functools.partial(evaluated, fused_packed() if fused else packed_gated_product(
        "swiglu", implementation="xla"))
    output, dpacked = jax.jit(packed)((gate_up,), seed)
    product = fused_swiglu() if fused else gated_product("swiglu", implementation="xla")
    apart = jax.jit(functools.partial(evaluated, product))((gate_up[..., 0, :], gate_up[..., 1, :]), seed)
    for mine, theirs in zip((output, dpacked[..., 0, :], dpacked[..., 1, :]), apart, strict=True):
        np.testing.assert_array_equal(mine, theirs)


@pytest.mark.parametrize("offset,after_cast,with_scale", [(False, True, True), (True, False, True),
                                                         (False, True, False)])
def test_rms_module_uses_the_same_fused_vjp(offset, after_cast, with_scale):
    """The module naming the fused norm: its values and gradients on par with XLA's module from float64
    (check 1, the XLA module on the inputs widened its truth): the kernel's on a GPU, and on a CPU, where
    the selector takes XLA's arithmetic, XLA's own."""
    module = RMSNorm(scale_offset=offset, scale_after_cast=after_cast, with_scale=with_scale,
                     implementation="pallas")
    portable = module.clone(implementation="xla")

    def draw(seed):
        x = jax.random.normal(drawn_key(4, seed), (2, 5, 31))
        return module.init(drawn_key(5, seed), x), x, jax.random.normal(drawn_key(6, seed), x.shape)

    def differentiated(module):
        return with_gradients(module.apply)

    label = f"the fused RMSNorm module, offset {offset}, after cast {after_cast}, with scale {with_scale}"
    assert_as_exact(jax.jit(differentiated(module)), jax.jit(differentiated(portable)), draw, label,
                    seeds=SEEDS["module"])


def test_a_swiglu_named_onto_the_kernel_takes_broadcast_mixed_and_wide_operands():
    """On an A100, a SiLU product named onto the kernel runs where its operands broadcast, mix dtypes or
    are float64, into their broadcast shape and promoted dtype."""
    from dew.nn.kernels import generation

    with jax.enable_x64(new_val=True), generation.assumed("sm80"):
        for gate, up in ((jnp.ones((2, 17)), jnp.ones((17,))),
                         (jnp.ones((2, 17)), jnp.ones((2, 17), jnp.bfloat16)),
                         (jnp.ones((2, 17), jnp.float64), jnp.ones((2, 17), jnp.float64))):
            product = gated_product("swiglu", implementation="pallas")(gate, up)
            assert (product.shape, product.dtype) == ((2, 17), jnp.promote_types(gate.dtype, up.dtype))


def test_a_weak_scalar_gate_over_a_bf16_up_promotes_as_its_product_does():
    """A weak fp32 scalar gate over a strongly typed bf16 up promotes to bf16 under strict promotion, as
    the operands' own product does, so on an A100 the product runs into bf16 where promoting the two
    dtypes alone would raise."""
    from dew.nn.kernels import generation

    gate, up = jnp.asarray(1.0), jnp.ones((2, 64), jnp.bfloat16)
    with jax.numpy_dtype_promotion("strict"), generation.assumed("sm80"):
        product = jax.eval_shape(gated_product("swiglu"), gate, up)
    assert (product.shape, product.dtype) == ((2, 64), jnp.bfloat16)


def a_gpu_hosts_cpu_runs_the_seams_its_placement_chooses(without_deterministic_ops, implementation):
    """On a GPU host, the norm, the SiLU product and attention placed on the CPU, eagerly under the
    default device and in a JIT on a CPU mesh, as a host-layout run places its state, run there: no
    GPU kernel runs off the GPU, so 'auto' and a kernel named per call alike take XLA's arithmetic."""
    cpu = jax.devices("cpu")[0]

    def seams(x):
        y = rms_normalized(x, None, 1e-5, x.dtype, scale_offset=False, scale_after_cast=False,
                           fp32_statistics=True, implementation=implementation)
        y = gated_product("swiglu", implementation=implementation)(y, y).reshape(1, 4, 2, 64)
        return attention.attention_kernel(y, y, y).astype(jnp.float32).sum()

    with jax.default_device(cpu):
        x = jax.device_put(jnp.linspace(-1, 1, 512, dtype=jnp.bfloat16).reshape(4, 128), cpu)
        eager = jax.value_and_grad(seams)(x)
    with jax.set_mesh(Mesh(np.array([cpu]), ("data",))):
        jitted = jax.jit(jax.value_and_grad(seams))(x)
    assert {device for value in (*eager, *jitted) for device in value.devices()} == {cpu}


@pytest.mark.parametrize("name", ["geglu", "geglu_exact"])
def test_other_gates_keep_their_arithmetic(name):
    """A GeGLU named onto the kernel, which takes SiLU products alone, computes its own gate: on par with
    XLA's product over the seeds (check 1), truth that product in float64."""
    product = gated_product(name, implementation="xla")
    assert_as_exact(jax.jit(gated_product(name, implementation="pallas")), jax.jit(product),
                    functools.partial(fused_operands, "swiglu", jnp.float32), name, seeds=SEEDS["gates"],
                    truth_fn=product)


@pytest.mark.mesh(devices=2)
def test_replicated_bf16_norm_scale_rounds_only_after_shard_gradients_cancel():
    """Two shard partials, 257 and -256. Rounding either partial to the stored BF16 dtype before
    summing would turn the true scale gradient of one into zero."""
    from jax.sharding import AxisType

    mesh = jax.make_mesh((2,), ("data",), axis_types=(AxisType.Explicit,), devices=jax.devices()[:2])
    rows = PartitionSpec("data")
    ones = jnp.ones((4, 16), jnp.bfloat16)
    upstream = jnp.broadcast_to(jnp.array([256, 1, -256, 0], jnp.bfloat16)[:, None], ones.shape)
    x, weight, dy = placed_on((ones, ones[0], upstream), (rows, PartitionSpec(), rows), mesh)
    seam = fused_seam(0.0, x.dtype, offset=False, after_cast=False)

    def weight_gradient(x, w, dy):
        return jax.vjp(lambda s: seam(x, None, s)[1], w)[1](dy)[0]

    with jax.set_mesh(mesh):
        result = jax.jit(weight_gradient)(x, weight, dy)
    assert result.dtype == weight.dtype
    np.testing.assert_array_equal(result, np.ones((16,), np.float32))


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("split", ["fsdp", "tensor"])
def test_seam_and_product_run_per_shard_as_on_one_device(split):
    """Named logical axes place the kernels on a mesh: rows split, the norm's
    features whole, the weight's gradient summed over the shards, and a
    packed SwiGLU's pair of halves whole."""
    from dew.nn.sharding import MLP_HIDDEN, RESIDUAL
    from dew.training import MeshSpec

    def run(seam, swiglu, packed):
        def ran(x, branch, scale, ds, dy, gate, up, dout):
            return (evaluated(seam, (x, branch, scale), (ds, dy)), evaluated(swiglu, (gate, up), dout),
                    evaluated(packed, (jnp.stack([gate, up], -2),), dout))
        return ran

    fused = run(fused_seam(1e-5, jnp.float32, offset=True, after_cast=True, axes=RESIDUAL),
                fused_swiglu(axes=MLP_HIDDEN), fused_packed(axes=MLP_HIDDEN))
    mesh = MeshSpec(**{split: 2}).build(jax.devices()[:2])
    with jax.set_mesh(mesh):
        graph = traced(fused, *_checked_shard_operands())
    assert sum(equation.primitive.name == "shard_map" for equation in graph) >= 2
    portable = run(stream_seam(jnp.float64, joined=True), gated_product("swiglu", implementation="xla"),
                   packed_gated_product("swiglu", implementation="xla"))
    # The operands placed whole: the named axes split them inside.
    assert_runs_per_shard(fused, _checked_shard_operands, [PartitionSpec()] * 8, mesh,
                          f"per shard over {split}", seeds=SEEDS["per shard"], truth_fn=portable)


def draw_packed(draw: int = 0):
    """A draw's packed `[4, 8, 2, 24]` gate-and-up pair and its `[4, 8, 24]` cotangent."""
    return (jax.random.normal(drawn_key(33, draw), (4, 8, 2, 24)),
            jax.random.normal(drawn_key(34, draw), (4, 8, 24)))

@pytest.mark.mesh(devices=2)
def test_seam_and_product_run_per_shard_where_an_explicit_mesh_places_their_operands():
    """On an explicit mesh splitting the rows, no logical axes named: the operands' own types place the
    kernels per shard (`norm_swiglu._shard_spec`; row 822), the weight whole, its gradient summed over the
    shards, their outputs and gradients on par with one device's."""
    from jax.sharding import AxisType

    mesh = jax.make_mesh((2,), ("data",), axis_types=(AxisType.Explicit,), devices=jax.devices()[:2])
    # The rows split, the weight (the third operand) whole.
    specs = [PartitionSpec() if index == 2 else PartitionSpec("data") for index in range(8)]
    with jax.set_mesh(mesh):
        graph = traced(_checked_shard_run, *placed_on(_checked_shard_operands(), specs, mesh))
    assert sum(equation.primitive.name == "shard_map" for equation in graph) >= 2

    def portable(x, branch, scale, ds, dy, gate, up, dout):
        return (evaluated(stream_seam(jnp.float64, joined=True), (x, branch, scale), (ds, dy)),
                evaluated(gated_product("swiglu", implementation="xla"), (gate, up), dout))

    assert_runs_per_shard(_checked_shard_run, _checked_shard_operands, specs, mesh,
                          "per shard over an explicit mesh", seeds=SEEDS["per shard"], truth_fn=portable)

    # On an all-Explicit mesh, the operand's own Explicit type comes before named logical `axes` for norms,
    # unpacked SwiGLU and packed SwiGLU alike (`_shard_spec`, row 12226): replicated norm inputs under
    # `RESIDUAL` and feature-split SwiGLU inputs under `MLP_HIDDEN` both run per shard without `shard_map`
    # rejecting `in_specs`.
    from dew.nn.kernels import selection
    from dew.nn.sharding import MLP_HIDDEN, RESIDUAL

    def typed_over_axes(x, branch, scale, ds, dy, gate, up, dout):
        seam = evaluated(fused_seam(1e-5, x.dtype, offset=True, after_cast=True, axes=RESIDUAL),
                         (x, branch, scale), (ds, dy))
        return seam, evaluated(fused_swiglu(axes=MLP_HIDDEN), (gate, up), dout)

    disagreeing = [PartitionSpec()] * 5 + [PartitionSpec(None, None, "data")] * 3
    with jax.set_mesh(mesh):
        disagreeing_ops = placed_on(_checked_shard_operands(), disagreeing, mesh)
        assert sum(eq.primitive.name == "shard_map"
                   for eq in traced(typed_over_axes, *disagreeing_ops)) >= 2
    assert_runs_per_shard(typed_over_axes, _checked_shard_operands, disagreeing, mesh,
                          "explicit type over logical axes", seeds=SEEDS["per shard"], truth_fn=portable)

    # Packed SwiGLU (`[..., 2, H]`) also runs per shard on an Explicit mesh with axes=None or MLP_HIDDEN
    # (splitting rows or features) and refuses splitting the pair axis `-2` (row 822).

    def packed_run(a, d):
        return evaluated(fused_packed(axes=MLP_HIDDEN), (a,), d)

    def packed_ref(a, d):
        return evaluated(packed_gated_product("swiglu", implementation="xla"), (a,), d)
    for tag, spec_p, out_spec in (
            ("rows", PartitionSpec("data"), PartitionSpec("data")),
            ("features", PartitionSpec(None, None, None, "data"), PartitionSpec(None, None, "data"))):
        with jax.set_mesh(mesh):
            sharded_p, sharded_d = placed_on(draw_packed(), [spec_p, out_spec], mesh)
            with generation.assumed("sm90"):
                assert norm_swiglu.packed_swiglu_kernel("pallas", sharded_p) == "pallas"
                assert norm_swiglu.packed_swiglu_kernel("pallas", sharded_p, axes=MLP_HIDDEN) == "pallas"
            assert any(eq.primitive.name == "shard_map"
                       for eq in traced(packed_run, sharded_p, sharded_d))
            assert not resharded(traced(packed_ref, sharded_p, sharded_d))
        assert_runs_per_shard(packed_run, draw_packed, [spec_p, out_spec], mesh,
                              f"packed swiglu explicit mesh {tag}", seeds=SEEDS["per shard"],
                              truth_fn=packed_ref)
    # Length-2 spec `P("data", None)` on rank-3 `[B, 2, H]` pads trailing None so axis 0 is never mistaken
    # for pair axis `-2`.
    with jax.set_mesh(mesh):
        r3_p, r3_d = placed_on((jax.random.normal(drawn_key(33, 0), (8, 2, 24)),
                                jax.random.normal(drawn_key(34, 0), (8, 24))),
                               [PartitionSpec("data", None), PartitionSpec("data")], mesh)
        with generation.assumed("sm90"):
            assert norm_swiglu.packed_swiglu_kernel("pallas", r3_p) == "pallas"
        assert not resharded(traced(packed_ref, r3_p, r3_d))
    # A pair the mesh splits is refused by the kernel and moved onto the hidden width by the product
    # (`whole_along`, row 12225): its output split there, each device's share on par with one device's, the
    # move the one exchange it makes (a share computed at another width rounds its transcendental apart).
    moved = [PartitionSpec(None, None, "data", None), PartitionSpec(None, None, "data")]
    for dtype in (jnp.float32, jnp.bfloat16):
        def draw_typed(draw: int = 0, dtype=dtype):
            return tuple(x.astype(dtype) for x in draw_packed(draw))

        with jax.set_mesh(mesh):
            bad_pair, _ = placed_on(draw_typed(), moved, mesh)
            for named_axes in (None, MLP_HIDDEN):
                if dtype == jnp.float32:
                    with generation.assumed("sm90"):
                        assert norm_swiglu.packed_swiglu_kernel("auto", bad_pair, axes=named_axes) == "xla"
                        assert norm_swiglu.packed_swiglu_kernel("pallas", bad_pair, axes=named_axes) == "xla"
                        with generation.chosen(swiglu="pallas"), pytest.raises(selection.KernelRefused):
                            norm_swiglu.packed_swiglu_kernel("auto", bad_pair, axes=named_axes)
        for impl in ("auto", "xla"):
            fn = packed_gated_product("swiglu", implementation=impl, axes=MLP_HIDDEN)
            assert_runs_per_shard(lambda a, d, f=fn: evaluated(f, (a,), d), draw_typed, moved, mesh,
                                  f"a packed pair moved onto its width, {impl} in {jnp.dtype(dtype).name}",
                                  seeds=SEEDS["per shard"], truth_fn=packed_ref, moves=("all-to-all",))


@pytest.mark.mesh(devices=4)
def test_the_packed_kernel_refuses_a_pair_an_explicit_axis_splits_on_a_mesh_with_an_automatic_one():
    """On a mesh of an Explicit axis and an Auto one, a packed `[..., 2, H]` operand whose pair the Explicit
    axis splits is refused by the packed kernel a direct caller asks for (`packed_swiglu_kernel`), its
    logical axes naming no split of the pair: the operand's own placement read (`_packed_specs`), as on an
    all-Explicit mesh (row 822's check guarded where the logical axes and the placement part)."""
    from jax.sharding import AxisType

    from dew.nn.kernels import selection
    from dew.nn.sharding import MLP_HIDDEN

    mesh = jax.make_mesh((2, 2), ("data", "model"), axis_types=(AxisType.Auto, AxisType.Explicit),
                         devices=jax.devices()[:4])
    with jax.set_mesh(mesh):
        (pair_split,) = placed_on((jax.random.normal(drawn_key(33, 0), (4, 8, 2, 24)),),
                                  [PartitionSpec(None, None, "model", None)], mesh)
        with generation.assumed("sm90"):
            assert norm_swiglu.packed_swiglu_kernel("auto", pair_split, axes=MLP_HIDDEN) == "xla"
            with generation.chosen(swiglu="pallas"), pytest.raises(selection.KernelRefused):
                norm_swiglu.packed_swiglu_kernel("auto", pair_split, axes=MLP_HIDDEN)

@pytest.mark.mesh(devices=4)
def test_packed_gated_product_pair_reshard_preserves_other_explicit_axes():
    """Resharding a pair-sharded `[..., 2, H]` input onto `None` along `-2` preserves other Explicit axes
    splitting rows or features on output and input-gradient shardings (row 822), the pair's axis moved onto
    the hidden width, after any axis splitting it already, rather than gathered: each device computes its
    share of the product, on par with one device's (row 12225)."""
    from jax.sharding import AxisType

    mesh = jax.make_mesh((2, 2), ("data", "model"), axis_types=(AxisType.Explicit, AxisType.Explicit),
                         devices=jax.devices()[:4])
    def packed_ref(a, d):
        return evaluated(packed_gated_product("swiglu", implementation="xla"), (a,), d)

    def padded(arr) -> tuple:
        spec = arr.sharding.spec
        return (*spec, *(None,) * (arr.ndim - len(spec)))

    for in_spec, out_spec in (
            (PartitionSpec("data", None, "model", None), PartitionSpec("data", None, "model")),
            (PartitionSpec(None, None, "model", "data"), PartitionSpec(None, None, ("data", "model")))):
        with jax.set_mesh(mesh):
            sharded_p, sharded_d = placed_on(draw_packed(), [in_spec, out_spec], mesh)
            for impl in ("auto", "xla"):
                fn = packed_gated_product("swiglu", implementation=impl)
                got_y, got_dx = jax.jit(lambda a, d, f=fn: evaluated(f, (a,), d))(sharded_p, sharded_d)
                assert padded(got_y) == tuple(out_spec), (impl, padded(got_y), out_spec)
                assert padded(got_dx) == tuple(in_spec), (impl, padded(got_dx), in_spec)
        # Each device's share on par with one device's, the move the one exchange: a share computed at
        # another width rounds its transcendental apart, so not bit for bit (row 12225).
        assert_runs_per_shard(lambda a, d: evaluated(packed_gated_product("swiglu"), (a,), d), draw_packed,
                              [in_spec, out_spec], mesh, f"a pair moved onto its width {out_spec}",
                              seeds=SEEDS["per shard"], truth_fn=packed_ref, moves=("all-to-all",))


@pytest.mark.mesh(devices=2)
def test_a_packed_mlp_model_trains_on_an_explicit_data_mesh():
    """A `Trainer` run of a packed-MLP model (`GatedMLP(..., packed=True)`, `mlp.py:264-269`) on
    `MeshSpec(explicit=('data',))` matches one device's loss and parameter gradients against float64 truth
    (check 1), and on `sm90` selects the fused `swiglu` kernel per shard without resharding
    (rows 822, 12228)."""
    import optax

    from dew.data import Memory
    from dew.distributed.batches import shard_batch
    from dew.nn.mlp import GatedMLP
    from dew.objectives.base import Aux, Objective, Step
    from dew.training import Layout, MeshSpec, Trainer

    class PackedMlpObjective(Objective):
        def __init__(self):
            self.model = GatedMLP(hidden_features=24, out_features=16, activation="swiglu",
                                  packed=True, dtype=jnp.bfloat16)

        def fresh_variables(self, key, held):
            return self.model.init(key, jnp.ones((1, 8, 16), jnp.bfloat16))

        def loss(self, variables, batch, step):
            prediction = jnp.asarray(self.model.apply(variables, batch["x"]), jnp.float32)
            return jnp.mean((prediction - jnp.asarray(batch["y"], jnp.float32)) ** 2), Aux({})

    batch = jax.device_count()

    def draw(seed: int = 0):
        return (jax.random.normal(drawn_key(35, seed), (batch, 8, 16)),
                jax.random.normal(drawn_key(36, seed), (batch, 8, 16)))

    def make_trainer(mesh):
        objective = PackedMlpObjective()
        return objective, Trainer(objective, optax.sgd(1.0), key=0, mesh=mesh,
                                  advanced=TrainerAdvanced(layout=Layout(min_shard=1, tolerance=1.)))

    x0, y0 = draw(0)
    rows = Memory([{"x": np.asarray(x0[i]), "y": np.asarray(y0[i])}
                   for i in range(batch)]).read("streamed").batch(batch)
    _, fit_trainer = make_trainer(MeshSpec(explicit=("data",)))
    fitted = fit_trainer.fit(rows, steps=1, log_every=1, checkpoint_final=False)
    assert int(fitted.step) == 1
    assert "gate_up_proj" in fitted.variables["params"]

    _, one_trainer = make_trainer(MeshSpec().build(jax.devices()[:1]))
    explicit_obj, explicit_trainer = make_trainer(MeshSpec(explicit=("data",)))
    start = jax.tree.map(np.asarray, one_trainer.initial_state().variables["params"])
    sample = {"x": x0, "y": y0}
    one_step = one_trainer.compile(one_trainer.place()[0], shard_batch(one_trainer.device_mesh, sample))
    explicit_step = explicit_trainer.compile(
        explicit_trainer.place()[0], shard_batch(explicit_trainer.device_mesh, sample))

    def ran(trainer, compiled, x, y):
        state, _, _ = trainer.place()
        updated, loss, _, finite, accepted, _ = compiled(
            state, shard_batch(trainer.device_mesh, {"x": x, "y": y}))
        assert bool(finite) and bool(accepted)
        grads = jax.tree.map(lambda a, b: np.asarray(a) - np.asarray(b),
                             start, updated.variables["params"])
        return (np.asarray(loss), *jax.tree.leaves(grads))

    truth_model = GatedMLP(hidden_features=24, out_features=16, activation="swiglu",
                           packed=True, dtype=jnp.float64)

    def truth(x, y):
        truth_params = jax.tree.map(lambda a: jnp.asarray(a, jnp.float64), start)

        def loss_f64(params):
            pred = jnp.asarray(truth_model.apply({"params": params}, x.astype(jnp.float64)), jnp.float64)
            return jnp.mean((pred - y.astype(jnp.float64)) ** 2)

        val, grads = jax.value_and_grad(loss_f64)(truth_params)
        return (val, *jax.tree.leaves(grads))

    assert_as_exact(as_given(lambda x, y: ran(explicit_trainer, explicit_step, x, y)),
                    as_given(lambda x, y: ran(one_trainer, one_step, x, y)), draw,
                    "packed MLP Trainer on Explicit data mesh", seeds=SEEDS["per shard"], truth_fn=truth)

    step = Step(jnp.asarray(0), jax.random.key(1), None, training=True)
    state0, _, _ = explicit_trainer.place()
    with jax.set_mesh(explicit_trainer.device_mesh):
        sharded = shard_batch(explicit_trainer.device_mesh, sample)
        with generation.assumed("sm90"), generation.routes() as routes:
            graph = traced(lambda v, b: explicit_obj.scalar_loss(v, b, step)[0], state0.variables, sharded)
    assert {route.kernel for route in routes if route.choice == "swiglu"} == {"pallas"}
    assert any(eq.primitive.name == "shard_map" for eq in graph)
    assert not resharded(graph)


def _checked_shard_operands(draw: int = 0):
    """The per-shard tests' operands (`_checked_shard_run`'s): the seam's and SwiGLU's, and their
    cotangents. Held per shard as the gate holds a kernel (`sharded.assert_runs_per_shard`): a shard's rows
    are its own, and the weight's gradient sums the shards' partials in another order."""
    (x, scale), dy = norm_operands((4, 8, 31), jnp.float32, jnp.float32, draw)
    branch, ds = (jax.random.normal(drawn_key(index, draw), x.shape) for index in (28, 29))
    gate, up, dout = (jax.random.normal(drawn_key(index, draw), (4, 8, 24)) for index in (30, 31, 32))
    return x, branch, scale, ds, dy, gate, up, dout


def _checked_shard_run(x, branch, scale, ds, dy, gate, up, dout):
    """The fused seam's and SwiGLU's outputs and gradients (`evaluated`)."""
    seam = evaluated(fused_seam(1e-5, x.dtype, offset=True, after_cast=True), (x, branch, scale), (ds, dy))
    return seam, evaluated(fused_swiglu(), (gate, up), dout)


def _checked_shard_specs(scale_shape, outputs):
    """Each operand's and output's placement: rows split over `data`, the weight and its gradient whole."""
    from jax.sharding import PartitionSpec as P

    rows = P("data")
    in_specs = (rows, rows, P(), rows, rows, rows, rows, rows)
    return in_specs, jax.tree.map(lambda leaf: P() if leaf.shape == scale_shape else rows, outputs)


def test_seam_and_product_launch_their_kernels_inside_a_checked_shard_map():
    """Inside a `shard_map` that checks varying axes over a compile-only pair of H100s, each its rows, the
    weight replicated: the fused seam's and SwiGLU's forward and backward launch their kernels, their
    outputs' varying type stated (`norm_swiglu._varying`) and the weight's gradient summed over the shards
    to its own type (`_typed`), the program's one collective (route evidence, row 822)."""
    import fla_gdn_support as support
    from kernel_compile import Expected, compile_kernels, route_failures

    operands = _checked_shard_operands()
    outputs = jax.eval_shape(_checked_shard_run, *operands)
    in_specs, out_specs = _checked_shard_specs(operands[2].shape, outputs)

    def program(*operands):
        return jax.shard_map(_checked_shard_run, in_specs=in_specs, out_specs=out_specs,
                             check_vma=True)(*operands)

    def case():
        return program, tuple(jax.ShapeDtypeStruct(operand.shape, operand.dtype) for operand in operands)

    expected = Expected(axes=(("data", 2),), specs=in_specs,
                        launches=frozenset({"rms_norm_forward", "rms_norm_backward", "swiglu_forward",
                                            "swiglu_backward"}),
                        collectives=frozenset({("all-reduce", frozenset({"data"}))}))
    cases = [support.KernelCase("checked shard_map", case, expected=expected)]
    assert route_failures(cases, compile_kernels(cases, "sm90")) == []


def fused_function(name, fused: bool):
    """A fused kernel's function by `name`, the kernel's where `fused` (called itself, `fused_seam`), else
    its public function's XLA arithmetic, over (x, other, scale) or (gate, up), its operands
    `fused_operands`: each of the norms, the inverse-rounded one and a gated one without a weight
    ('weightless') among them, and both SiLU products."""
    if name == "swiglu":
        return fused_swiglu() if fused else gated_product("swiglu", implementation="xla")
    if name == "packed":
        product = fused_packed() if fused else packed_gated_product("swiglu", implementation="xla")
        return lambda gate, up: product(jnp.stack([gate, up], -2))
    if name == "unweighted":
        return lambda x, other, scale: (fused_unweighted(1e-6)(x) if fused else
                                        norms.unweighted_rmsnorm(x, 1e-6, implementation="xla"))
    if name in ("rms", "stream"):
        # The rms norm offsets its weight and rounds before it; the stream does neither.
        rounded = name == "rms"

        def seam(x, other, scale):
            branch = None if rounded else other
            if fused:
                return fused_seam(1e-5, x.dtype, offset=rounded, after_cast=rounded)(x, branch, scale)
            return stream_rms_normalized(x, branch, scale, 1e-5, x.dtype, scale_offset=rounded,
                                         scale_after_cast=rounded, fp32_statistics=True, implementation="xla")

        return (lambda x, other, scale: seam(x, other, scale)[1]) if rounded else seam
    return lambda x, other, scale: (fused_gated(1e-6, x.dtype, "silu")(x, other, scale) if fused else
                                    gated_rms_normalized(x, other, scale, 1e-6, x.dtype, "silu",
                                                         implementation="xla"))


def fused_operands(name, dtype, draw: int = 0):
    """`fused_function(name)`'s operands at `dtype`, a bf16 weight where the norm takes one."""
    first, second = (jax.random.normal(drawn_key(index, draw), (4, 96)).astype(dtype) for index in (76, 77))
    if name in ("swiglu", "packed"):
        return first, second
    if name == "weightless":
        return first, second, None
    return first, second, (0.7 + 0.2 * jax.random.normal(drawn_key(79, draw), (96,))).astype(jnp.bfloat16)


@pytest.mark.parametrize("composition", ["jvp_grad", "grad_jvp", "jvp_staged", "vmap_grad", "grad_vmap"])
@pytest.mark.parametrize("name, dtype", [("swiglu", jnp.bfloat16), ("packed", jnp.float32),
                                         ("rms", jnp.bfloat16), ("stream", jnp.float32),
                                         ("unweighted", jnp.bfloat16), ("gated", jnp.float32),
                                         ("weightless", jnp.bfloat16)])
def test_a_fused_kernel_differentiates_at_every_order_through_its_portable_arithmetic(name, dtype,
                                                                                     composition):
    """Each fused norm and SiLU product (interpreted here) differentiated at a second order, forward
    over reverse and reverse over forward, staged by a jit, a gradient mapped over rows and the gradient
    of a map over rows (the linear map's batch, `generation.linear_map`), by the first operand alone and
    under a score that squares the output, so the cotangent varies: each is the portable arithmetic's
    own composition, within the float64 gate of it."""
    def draw(draw):
        # The score's cotangent, one, held in the draw as the gate takes it.
        operands = fused_operands(name, dtype, draw)
        return (operands[0], jax.random.normal(drawn_key(78, draw), operands[0].shape).astype(dtype),
                jnp.float32(1), *operands[1:])

    def composed(kernel: bool):
        fused = fused_function(name, kernel)

        def score(first, *rest):
            out = fused(first, *rest)
            # At least float32, so the float64 truth scores in float64.
            return sum(jnp.square(leaf.astype(jnp.promote_types(leaf.dtype, jnp.float32))).sum()
                       for leaf in jax.tree.leaves(out))

        def gradient(function, one):
            # The first operand's gradient, through the gate's pullback of the score's one at its dtype.
            def run(first, *rest):
                score_dtype = jax.eval_shape(function, first, *rest).dtype
                return with_gradients(function)(first, *rest, jnp.asarray(one, score_dtype))[1]

            return run

        def run(first, tangent, one, *rest):
            if composition == "jvp_grad":
                return jax.jvp(lambda first: gradient(score, one)(first, *rest), (first,), (tangent,))[1]
            if composition == "grad_jvp":
                def along(first):
                    return jax.jvp(lambda first: score(first, *rest), (first,), (tangent,))[1]

                return gradient(along, one)(first)
            if composition == "jvp_staged":
                return jax.jvp(jax.jit(lambda first: fused(first, *rest)), (first,), (tangent,))[1]
            # The rows map, a norm's weight is every row's.
            rows = (0, 0, None)[:1 + len(rest)]
            if composition == "grad_vmap":
                return gradient(lambda first, *rest: jax.vmap(score, in_axes=rows)(first, *rest).sum(), one)(
                    first, *rest)
            return jax.vmap(gradient(score, one), in_axes=rows)(first, *rest)

        return run

    # Exact by construction (a stream's tangent is its addends'), or on par over the draws: check 1,
    # which holds Dew exact where the reference is on every draw.
    assert_as_exact(jax.jit(composed(kernel=True)), jax.jit(composed(kernel=False)), draw,
                    f"{name} {composition}", seeds=SEEDS["composed"], truth_fn=composed(kernel=False))


def test_a_fused_norms_jvp_is_its_kernels_value_and_the_portable_tangent():
    """`jax.jvp` through the fused norm, with no forward-mode context, staged by a jit or not: its
    value is the kernel's own output, and its tangent within the float64 gate of the XLA norm's
    (`generation.linear_tangent`)."""
    def draw(draw):
        return tuple(jax.random.normal(drawn_key(index, draw), (2, 31)) for index in (75, 74))

    def tangent_of(norm):
        return lambda x, direction: jax.jvp(lambda x: norm(x, None), (x,), (direction,))[1]

    x, direction = draw(0)
    xla, pallas, exact = norm_functions(jnp.float32, offset=True, after_cast=True)
    fused = jax.jit(lambda x: pallas(x, None))
    # The eager JVP, traced op by op, and the staged one, each as it is called.
    for norm, staged in ((lambda x: pallas(x, None), False), (fused, True)):
        value, _ = jax.jvp(norm, (x,), (direction,))
        np.testing.assert_array_equal(value, fused(x))
        tangent = tangent_of(lambda x, _, norm=norm: norm(x))
        assert_as_exact(jax.jit(tangent) if staged else tangent, jax.jit(tangent_of(xla)),
                        draw, "jvp", seeds=SEEDS[(2, 31)], truth_fn=tangent_of(exact))


# Same-session c53, A100-SXM4-40GB, Liger 0.8.4 / torch 2.11.0+cu130:
# dew-aux-c53-norm-swiglu-20261010-job-1, result.json, accuracy shape [257,127].
@pytest.mark.parametrize("operation", ["rms_norm", "swiglu"])
def test_c53_gradients_are_on_par_with_xla_from_independent_float64_equations(operation):
    """c53's bf16 norm and SiLU product, forward and both gradients: the fused VJPs on par with XLA's by
    check 1 over drawn operands, the truth c53's independent float64 equations written apart from every
    Dew path."""
    shape = (257, 127)
    second_shape = (shape[-1],) if operation == "rms_norm" else shape

    def draw(seed):
        x, dy = (jnp.asarray(np.random.default_rng([key, seed]).standard_normal(shape, dtype=np.float32),
                             jnp.bfloat16) for key in (61, 62))
        second = np.random.default_rng([63, seed]).standard_normal(second_shape, dtype=np.float32)
        if operation == "rms_norm":
            return (x, jnp.asarray(np.float32(0.7) + np.float32(0.2) * second)), dy
        return (x, jnp.asarray(second, jnp.bfloat16)), dy

    def function(fused):
        if operation == "swiglu":
            return fused_swiglu() if fused else gated_product("swiglu", implementation="xla")
        if fused:
            seam = fused_seam(1e-6, jnp.bfloat16, offset=False, after_cast=True)
            return lambda x, scale: seam(x, None, scale)[1]
        return lambda x, scale: rms_normalized(x, scale, 1e-6, jnp.bfloat16, scale_offset=False,
                                               scale_after_cast=True, fp32_statistics=True,
                                               implementation="xla")

    def truth(operands, dy):
        first, second = (value.astype(jnp.float64) for value in operands)
        dy = dy.astype(jnp.float64)
        if operation == "rms_norm":
            inverse = 1 / jnp.sqrt(jnp.mean(first * first, axis=-1, keepdims=True) + 1e-6)
            normalized, m = first * inverse, dy * second
            return (normalized * second,
                    inverse * (m - normalized * jnp.mean(m * normalized, axis=-1, keepdims=True)),
                    jnp.sum(dy * normalized, axis=0))
        sigmoid = 1 / (1 + jnp.exp(-first))
        activated = first * sigmoid
        return activated * second, dy * second * (sigmoid + activated * (1 - sigmoid)), dy * activated

    assert_as_exact(jax.jit(functools.partial(evaluated, function(fused=True))),
                    jax.jit(functools.partial(evaluated, function(fused=False))), draw, f"c53 {operation}",
                    seeds=SEEDS[f"c53 {operation}"], truth_fn=truth)


def test_a_context_choice_of_the_norm_forces_it_over_a_calls_own():
    """A per-call implementation is the call's own preference: an explicit xla norm runs as ever, and a
    context that chooses the Pallas norm (`generation.chosen`) forces it over the call's own, so where the
    Pallas norm cannot take the call (an activation after it that reads other elements) it refuses the call
    rather than running the call's xla in silence (row 959)."""
    from dew.nn.kernels import selection

    x = jnp.ones((2, 64), jnp.float32)
    scale = jnp.ones((64,), jnp.float32)
    norm_swiglu.rms_kernel('xla', x, scale, jnp.float32, fp32_statistics=True, epilogue=jax.nn.softmax)
    with generation.chosen(rms_norm='pallas'), pytest.raises(selection.KernelRefused):
        norm_swiglu.rms_kernel('xla', x, scale, jnp.float32, fp32_statistics=True, epilogue=jax.nn.softmax)


def test_a_swiglu_past_two_to_the_31_elements_compiles_for_an_h100():
    """The apart SwiGLU's forward and reverse launches over 168 x 4096 rows of 9216 (6.3e9 elements an
    operand, past int32's 2^31), traced, lowered and compiled for a compile-only H100, both launches in its
    program: a program a tile of rows and columns (`norm_swiglu._tile_of`), where a flat launch's int32 index
    overflowed at its trace (row 12971)."""
    from jax.sharding import NamedSharding
    from kernel_compile import stated_outputs

    from dew.nn.kernels.generation import compile_only_gpus

    devices = Mesh(np.array(compile_only_gpus("sm90")), ("data",))
    operand = jax.ShapeDtypeStruct((168, 4096, 9216), jnp.bfloat16,
                                   sharding=NamedSharding(devices, PartitionSpec()))
    assert math.prod(operand.shape) > 2**31

    def step(gate, up):
        y, pull = jax.vjp(gated_product("swiglu", implementation="pallas"), gate, up)
        return y, pull(jnp.ones_like(y))

    with (generation.assumed("sm90"),
          jax.sharding.use_abstract_mesh(generation.gpu_mesh(devices, "sm90"))):
        lowered = jax.jit(step).trace(operand, operand).lower()
        lowered.compile()
    # Its forward's launch and its reverse's, each returning its outputs.
    assert sum(1 for count, _ in stated_outputs(lowered) if count) >= 2


def test_each_norm_and_swiglu_launch_states_its_outputs_dimensions():
    """Every RMSNorm and SwiGLU Triton launch (forward, backward, packed) lowered for an H100 declares
    its outputs' dimensions (`outputs.OUTPUT_DIMS`, rows 10816, 10817), so
    `dew.training.live_buffers.peak_live` reads which operand axes each buffer scales with."""
    from jax.sharding import NamedSharding
    from kernel_compile import stated_outputs

    from dew.nn.kernels.generation import compile_only_gpus

    devices = Mesh(np.array(compile_only_gpus("sm90")), ("data",))
    sharding = NamedSharding(devices, PartitionSpec())
    x = jax.ShapeDtypeStruct((2, 32, 64), jnp.bfloat16, sharding=sharding)
    scale = jax.ShapeDtypeStruct((64,), jnp.bfloat16, sharding=sharding)
    gate_up = jax.ShapeDtypeStruct((2, 32, 2, 64), jnp.bfloat16, sharding=sharding)

    def step(x, scale, gate_up):
        def loss(x, scale, gate_up):
            y = rms_normalized(x, scale, 1e-6, jnp.bfloat16, scale_offset=False,
                               scale_after_cast=True, fp32_statistics=True,
                               implementation="pallas")
            g = gated_product("swiglu", implementation="pallas")(y, y)
            p = packed_gated_product("swiglu", implementation="pallas")(gate_up)
            return g.astype(jnp.float32).sum() + p.astype(jnp.float32).sum()
        return jax.value_and_grad(loss, argnums=(0, 1, 2))(x, scale, gate_up)

    with (generation.assumed("sm90"),
          jax.sharding.use_abstract_mesh(generation.gpu_mesh(devices, "sm90"))):
        lowered = jax.jit(step).trace(x, scale, gate_up).lower()
    returning = [stated for count, stated in stated_outputs(lowered) if count]
    assert len(returning) >= 6, f"expected 6 norm/swiglu Triton launches, got {len(returning)}"
    for stated in returning:
        assert stated is not None, "a norm/swiglu launch returning arrays states no output_dims"
        assert all(dims is not None and bool(dims[0]) for dims in stated), stated


def test_a_launch_body_is_staged_within_compile_time_evaluation():
    """Row 15220: a launch's body (`launches.pallas_call`) reading its grid's place (`pl.program_id`, a
    primitive of no inputs and no eager rule) traces within compile-time evaluation
    (`jax.ensure_compile_time_eval`, as a host's evaluation encloses a model's load, `programs.on_host`),
    where folded eagerly it raised (GLiDE-9B's load certifying its RMSNorm on a GH200)."""
    from jax.experimental import pallas as pl

    from dew.nn.kernels import launches

    def body(x_ref, y_ref):
        y_ref[...] = x_ref[...] + pl.program_id(0).astype(x_ref.dtype)

    block = pl.BlockSpec((1, 8, 128), lambda i: (i, 0, 0))
    call = launches.pallas_call(body, name="placed_rows", grid=(2,), in_specs=[block], out_specs=block,
                                out_shape=jax.ShapeDtypeStruct((2, 8, 128), jnp.float32), interpret=True)
    with jax.ensure_compile_time_eval():
        placed = call(jnp.zeros((2, 8, 128), jnp.float32))
    np.testing.assert_array_equal(np.asarray(placed)[:, 0, 0], [0.0, 1.0])
