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

import functools
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from arm_arithmetic import drawn_on_the_host
from jax.sharding import Mesh, PartitionSpec
from reference_error import assert_as_exact, equations, with_gradients
from sharded import assert_runs_per_shard, placed_on
from tuned import each_config

from dew.nn import attention, norms
from dew.nn.activations import gated_product, packed_gated_product
from dew.nn.kernels import generation, norm_swiglu, tuning
from dew.nn.norms import gated_rms_normalized, rms_normalized, stream_rms_normalized

pytestmark = pytest.mark.kernel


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


def stream_seam(dtype, joined: bool, *, fused: bool = False):
    """The pre-norm seam `(stream, normed)` over `x`, plus `branch` where `joined`: XLA's, or `fused` the
    kernel's (`fused_seam`)."""
    seam = fused_seam(1e-5, dtype, offset=True, after_cast=True) if fused else (
        lambda x, branch, scale: stream_rms_normalized(x, branch, scale, 1e-5, dtype, scale_offset=True,
                                                       scale_after_cast=True, fp32_statistics=True,
                                                       implementation="xla"))
    return lambda x, branch, scale: seam(x, branch if joined else None, scale)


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


# Same-session c53, A100-SXM4-40GB, Liger 0.8.4 / torch 2.11.0+cu130:
# dew-aux-c53-norm-swiglu-20261010-job-1, result.json, accuracy shape [257,127].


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


