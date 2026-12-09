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

import jax
import jax.extend.core
import jax.numpy as jnp
import numpy as np
import pytest
from arm_arithmetic import drawn_on_the_host
from jax.sharding import Mesh
from reference_error import assert_as_exact, equations, with_gradients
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


@pytest.mark.parametrize("rows", ["repeated", "distinct"])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16, jnp.float16])
def test_rms_weight_gradient_accumulates_a_full_step_of_rows(dtype, rows):
    """Repeated tokens hold the row arithmetic fixed while the column sum grows to Qwen3.5-0.8B's size,
    isolating partial-sum error from bf16 midpoint flips: the weight gradient holds check 1 over the
    step's draws. Repeated rows give the output and input gradient one row's evidence a draw, so the same
    launch holds all three over a third of a step of distinct rows too (8192, its weight gradient's sum
    thousands of rows long; the full step's sum is the repeated case's to hold). Each is its own case, so
    each fits its group's time bound, which both in one and the full step of distinct rows alone ran past
    (row 4458)."""
    functions = norm_functions(dtype, offset=True, after_cast=True)

    if rows == "repeated":
        compare(functions, lambda draw: full_step(dtype, draw), ("y", "x", "scale"), SEEDS[(24576, 1000)],
                judged=("scale",))
    else:
        compare(functions, functools.partial(norm_operands, (8192, 1000), dtype, jnp.float32),
                ("y", "x", "scale"), SEEDS["step of distinct rows"])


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


def assert_gated_norm_holds(draw, activation, output, name, seeds):
    """The fused gated norm keeps XLA's output and gradient dtypes on `draw(0)`, and holds check 1 for its
    output and its input, gate and weight gradients, in `output`, over `seeds` draws."""
    def gated(dtype):
        return lambda x, gate, scale: gated_rms_normalized(x, gate, scale, 1e-6, dtype, activation,
                                                           implementation="xla")

    def leaves(result):
        return dict(zip(("y", "x", "gate", "scale"), result, strict=True))

    operands, dy = draw(0)
    fused, reference = fused_gated(1e-6, output, activation), gated(output)
    # The dtypes alone, traced: the values' check is check 1's below.
    actual, wanted = (jax.eval_shape(functools.partial(evaluated, each), operands, dy)
                      for each in (fused, reference))
    assert [value.dtype for value in actual] == [value.dtype for value in wanted]
    assert_drawn_as_exact(fused, reference, gated(jnp.float64), draw, leaves, name, seeds)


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


def test_a_custom_derivative_activation_after_the_norm_differentiates_on_a_padded_row():
    """An activation after the fused norm whose derivative is a custom rule reading its input's shape (an
    identity whose tangent is twice its direction, `jnp.full(y.shape, 2)`), on a row whose width (31) the
    kernel's tile pads: its gradients are the rule's, the rule traced at the logical shape and retiled
    (`norm_swiglu._tangents`), not replayed at the tile's shape against the logical one's arrays."""
    @jax.custom_jvp
    def doubled_slope(y):
        return y

    @doubled_slope.defjvp
    def _(primals, tangents):
        (y,), (dy,) = primals, tangents
        return y, dy * jnp.full(y.shape, 2, y.dtype)

    assert norm_swiglu.elementwise(doubled_slope, (2, 3, 31))
    fused, plain = _fused_norm(doubled_slope)
    compare((functools.partial(plain, jnp.float32), fused, functools.partial(plain, jnp.float64)),
            lambda draw: norm_operands((2, 3, 31), jnp.float32, jnp.float32, draw), ("y", "x", "weight"),
            SEEDS[(2, 3, 31)])


def test_a_wide_norm_refused_at_its_derived_config_steps_to_more_warps_and_keeps_its_last():
    """A 4096-wide pre-norm seam over 12,288 rows on an H100, each of its launches refused at the config its
    derivation offers, as a compile finding its kernel spilling refuses it (`report.refuse_launch`): each
    offers its rows at twice the warps, and refused there too, that config again, kept (`keeps`), so no
    program is relowered for a refusal its derivation cannot take (`report.settled`)."""
    from dew.nn.kernels.templates import report

    seam = fused_seam(1e-6, jnp.bfloat16, offset=False, after_cast=False)

    def loss(x, scale):
        return jnp.sum(seam(x, None, scale)[1].astype(jnp.float32))

    shapes = (jax.ShapeDtypeStruct((12288, 4096), jnp.bfloat16), jax.ShapeDtypeStruct((4096,), jnp.bfloat16))
    with generation.assumed("sm90"), tuning.seen() as launches:
        jax.make_jaxpr(jax.grad(loss, argnums=(0, 1)))(*shapes)
    found = {type(observed.arguments.op): observed.arguments for observed in launches}
    walks = {}
    with generation.assumed("sm90"), report.refusals():
        for kind, kernel in ((norm_swiglu.RmsForward, "rms_norm_forward"),
                             (norm_swiglu.RmsBackward, "rms_norm_backward")):
            ba = found[kind]
            op = ba.op
            assert isinstance(op, kind), op
            offered = [op.remaining(ba)]
            while True:
                report.refuse_launch(op, ba, offered[-1], {kernel})
                if (config := op.remaining(ba)) == offered[-1]:
                    break
                offered.append(config)
            walks[kernel] = offered, [op.keeps(ba, config) for config in offered]
    assert walks == {
        "rms_norm_forward": ([norm_swiglu.RowsConfig(1, 4), norm_swiglu.RowsConfig(1, 8)], [False, True]),
        "rms_norm_backward": ([norm_swiglu.ReverseConfig(1, 1024, 4), norm_swiglu.ReverseConfig(1, 1024, 8)],
                              [False, True])}
