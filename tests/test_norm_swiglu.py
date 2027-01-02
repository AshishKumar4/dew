"""`fused_seam` calls each fused norm and SiLU kernel; off a GPU the selectors take XLA's arithmetic.
Held to float64 (check 1), not bitwise to XLA: bf16 VJPs keep wider intermediates than its autodiff."""


import functools
import typing

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from arm_arithmetic import drawn_on_the_host
from generation_support import rime_routes
from jax.sharding import Mesh
from memory_blend_matrix import portable as blend_portable
from reference_error import assert_as_exact, assert_fp32_reduction_bound, equations, with_gradients
from sinkhorn_matrix import portable as sinkhorn_portable

from dew.mesh import mesh_axes
from dew.nn import attention, norms
from dew.nn.activations import gated_product, packed_gated_product
from dew.nn.kernels import generation, norm_swiglu
from dew.nn.norms import gated_rms_normalized, rms_normalized, stream_rms_normalized

pytestmark = pytest.mark.kernel


def evaluated(function, operands, seed):
    """`function`'s output and its operands' gradients under the cotangent `seed`, pulled back through
    the gate (`reference_error.with_gradients`)."""
    return with_gradients(function)(*operands, seed)


def test_the_contiguous_stream_read_differentiates_the_gates_in_their_input_layout():
    from dew.nn.hyper_connections import _gated_read
    from dew.nn.kernels import gated_read

    ways, width = 4, 96
    plain = functools.partial(_gated_read, ways)

    def draw(seed):
        rng = np.random.default_rng(seed)
        return tuple(rng.standard_normal((2, 3, n)).astype(jnp.bfloat16)
                     for n in (ways * width, ways * width, width))

    def read(up, normed):
        return gated_read.read(up, normed, ways, plain)

    assert_as_exact(jax.jit(with_gradients(read)), with_gradients(plain), draw,
                    "a gated read in contiguous stream order", seeds=8)


def fused_seam(epsilon: float, dtype, offset: bool, after_cast: bool, *, axes=None):
    """The fused pre-norm seam called itself (`norm_swiglu.stream_rms_norm`), interpreted on a CPU, with
    `stream_rms_normalized`'s XLA arithmetic its portable path: the program a GPU's selector runs."""
    def portable(x, branch, scale):
        return stream_rms_normalized(x, branch, scale, epsilon, dtype, offset, after_cast,
                                     fp32_statistics=True, implementation="xla")

    return lambda x, branch, scale: norm_swiglu.stream_rms_norm(x, branch, scale, epsilon, dtype, offset,
                                                               after_cast, portable, axes=axes)


def injected_seam(epsilon: float, dtype):
    """A hyper-connection's write into its streams `x` `[..., groups, width]`, `inject` `[..., groups]` times
    the branch `[..., width]` rounded to the streams' dtype as it adds, and each stream's norm under a weight
    a row a stream (`1 + w`), all in XLA: the injected seam's portable path and its truth in float64."""
    def seam(x, branch, inject, scale):
        stream = x + (inject[..., None] * branch[..., None, :]).astype(x.dtype)
        return stream_rms_normalized(stream, None, scale, epsilon, dtype, scale_offset=True,
                                     scale_after_cast=False, fp32_statistics=True, implementation="xla")

    return seam


def fused_injected(epsilon: float, dtype, *, axes=None):
    """The injected grouped seam fused (`norm_swiglu.stream_rms_norm`'s `inject`), as `fused_seam` is."""
    return lambda x, branch, inject, scale: norm_swiglu.stream_rms_norm(
        x, branch, scale, epsilon, dtype, offset=True, after_cast=False,
        portable=injected_seam(epsilon, dtype), inject=inject, axes=axes)


def injected_operands(shape, dtype, draw: int = 0):
    """A token's streams `[..., groups, width]`, the branch its write joins them `[..., width]`, an injection
    a stream about 1 (a write's `2 * sigmoid`), a weight a row a stream about 0.7, and the seam's cotangent,
    the streams' and the norm's side by side (`joined`)."""
    *lead, groups, width = shape
    x = jax.random.normal(drawn_key(23, draw), shape).astype(dtype)
    branch = jax.random.normal(drawn_key(26, draw), (*lead, width)).astype(dtype)
    inject = (2 * jax.nn.sigmoid(jax.random.normal(drawn_key(27, draw), (*lead, groups)))).astype(dtype)
    scale = (0.7 + 0.2 * jax.random.normal(drawn_key(24, draw), (groups, width))).astype(jnp.float32)
    seed = jax.random.normal(drawn_key(25, draw), (*shape[:-1], 2 * width)).astype(dtype)
    return (x, branch, inject, scale), seed


def collapsed_read(epsilon: float, dtype):
    """A hyper-connection's read of its streams `[..., parts, width]` at `pre` `[..., parts]`
    (`hyper_connections.collapse_by`) and the read's norm under a weight a row (`1 + w`), all in XLA: the
    collapsed norm's portable path and its truth in float64."""
    from dew.nn.hyper_connections import collapse_by

    def read(streams, pre, scale):
        return stream_rms_normalized(collapse_by(pre, streams), None, scale, epsilon, dtype,
                                     scale_offset=True, scale_after_cast=False, fp32_statistics=True,
                                     implementation="xla")

    return read


def fused_collapsed(epsilon: float, dtype, *, axes=None):
    """The read and its norm fused (`norm_swiglu.collapsed_rms_norm`, Rime's launch, an fp32 weight beside
    the streams among what it reads), as `fused_seam` is."""
    return lambda streams, pre, scale: norm_swiglu.collapsed_rms_norm(
        streams, pre, scale, epsilon, dtype, offset=True, after_cast=False,
        portable=collapsed_read(epsilon, dtype), axes=axes)


def collapsed_operands(shape, dtype, draw: int = 0):
    """A token's streams `[..., parts, width]`, a read weight a stream about 0.5 (a sigmoid's), a weight
    about 0.7 and the cotangent of the read and its norm side by side (`joined`)."""
    *lead, parts, width = shape
    streams = jax.random.normal(drawn_key(28, draw), shape).astype(dtype)
    pre = jax.nn.sigmoid(jax.random.normal(drawn_key(29, draw), (*lead, parts))).astype(jnp.float32)
    scale = (0.7 + 0.2 * jax.random.normal(drawn_key(30, draw), (width,))).astype(jnp.float32)
    seed = jax.random.normal(drawn_key(31, draw), (*lead, 2 * width)).astype(dtype)
    return (streams, pre, scale), seed


def joined(seam):
    """`seam`'s two outputs, the stream and its norm, side by side along the features: one output a comparison
    or a contract pulls back."""
    return lambda *operands: jnp.concatenate(seam(*operands), axis=-1)


def fused_activated(epsilon: float, activation, *, axes=None):
    """The fused RMS norm with `activation` after it (`norm_swiglu.rms_norm`'s epilogue), as `fused_seam`
    is."""
    def portable(x, scale):
        return stream_rms_normalized(x, None, scale, epsilon, x.dtype, scale_offset=False,
                                     scale_after_cast=False, fp32_statistics=True, implementation="xla",
                                     activation=activation)[1]

    return lambda x, scale: norm_swiglu.rms_norm(x, scale, epsilon, x.dtype, offset=False, after_cast=False,
                                                 portable=portable, epilogue=activation, axes=axes)


def fused_gated(epsilon: float, dtype, activation: str, *, axes=None, form: str = "gate after"):
    """The fused gated norm of `form` called itself (`norm_swiglu.gated_rms_norm`), as `fused_seam` is."""
    def portable(x, gate, scale):
        return gated_rms_normalized(x, gate, scale, epsilon, dtype, activation, implementation="xla",
                                    form=form)

    return lambda x, gate, scale: norm_swiglu.gated_rms_norm(x, gate, scale, epsilon, dtype, activation,
                                                            portable, axes=axes, form=form)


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


SEEDS = {(2, 3, 31): 32, (3, 257, 17): 32, (2, 3, 1000): 32, (4099, 256): 8, (24576, 17): 8,
         "unweighted": 32,
         "unweighted, one value": 512,
         "step of distinct rows": 8, (5, 1000): 32, (2, 3, 4, 31): 64, (2, 64, 16, 128): 8,
         (2, 1, 16, 128): 32, (7, 1000): 32, (3, 4096): 32, (5, 37): 32, (24576, 1000): 8, (2, 31): 32,
         "composed": 32, "gates": 8, (25, 9000): 8, "module": 8, "per shard": 8, "c53 rms_norm": 8,
         "c53 swiglu": 8, "sinkhorn 4": 32, "sinkhorn 5": 32, "blend 64": 32, "blend 1000": 32,
         "injected 31": 64, "injected 1000": 32, "collapsed 4 x 31": 64, "collapsed 4 x 1000": 32,
         "collapsed 4 x 4": 64, "collapsed 1 x 31": 64, "collapsed staged": 8}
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
    """Dtypes held by `gated`, the `judged` labels' accuracy by check 1 (`assert_drawn_as_exact`);
    `site` suffixes the label where a test has several (a GPU tier part's store holds one site a label)."""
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
    """`activations.silu`, a declared tangent over a marked span, after the norm in Rime's launch: its
    element program and its slope's (`rows_dispatch.epilogue_programs`), the span opened as its body, held
    on a GPU (tests/test_gpu_numerics.py)."""
    from dew._rime import rows_dispatch
    from dew.nn import activations

    assert rows_dispatch.epilogue_programs(activations.silu, shape=(2, 3, 31)).programs is not None
    fused, plain = _fused_norm(activations.silu)
    compare((functools.partial(plain, jnp.float32), fused, functools.partial(plain, jnp.float64)),
            lambda draw: norm_operands((2, 3, 31), jnp.float32, jnp.float32, draw), ("y", "x", "weight"),
            SEEDS[(2, 3, 31)])


@pytest.mark.check1_shards(seeds=8, per_task=4)
@pytest.mark.parametrize("rows", ["repeated", "distinct", "periodic"])
def test_rms_weight_gradient_accumulates_a_full_step_of_rows(rows):
    """`full_step`'s repeated tokens fix the row arithmetic over a Qwen3.5-0.8B-sized column sum, isolating
    partial-sum error from bf16 midpoint flips for the weight gradient's check 1; distinct rows stop
    at a third of a step: one case for both, or a full distinct step, overran the time bound (row 4458).
    Periodic rows, a grouped norm's (`RMSNorm(groups=...)`, a hyper-connection's), each period of rows a
    row of the weight's, sum each weight row's gradient over its own rows, and the module's call takes the
    kernel."""
    dtype = jnp.bfloat16
    functions = norm_functions(dtype, offset=True, after_cast=True)

    if rows == "repeated":
        compare(functions, lambda draw: full_step(dtype, draw), ("y", "x", "scale"), SEEDS[(24576, 1000)],
                judged=("scale",))
    elif rows == "periodic":
        from kernel_matrix import traced_routes

        compare(functions, functools.partial(periodic_operands, (2048, 4, 1000), dtype), ("y", "x", "scale"),
                SEEDS["step of distinct rows"])
        hyper = norms.RMSNorm(epsilon=1e-5, scale_offset=True, groups=4, dtype=dtype)
        stream = jax.ShapeDtypeStruct((2, 64, 4 * 1000), dtype)
        routes = traced_routes("sm90", lambda x: hyper.init_with_output(jax.random.key(0), x)[0], stream)
        assert {(route.choice, route.kernel) for route in routes} == {("rms_norm", "rime")}, routes
    else:
        compare(functions, functools.partial(norm_operands, (8192, 1000), dtype, jnp.float32),
                ("y", "x", "scale"), SEEDS["step of distinct rows"])


def periodic_operands(shape, dtype, draw: int = 0):
    """Rows laid `[..., groups, width]` and a weight a row a group (`RMSNorm(groups=...)`'s), about 0.7."""
    (x, _), seed = norm_operands(shape, dtype, None, draw)
    scale = (0.7 + 0.2 * jax.random.normal(drawn_key(24, draw), shape[-2:])).astype(jnp.float32)
    return (x, scale), seed


def full_step(dtype, draw: int = 0):
    """24,576 rows of one repeated 1000-wide token, so the weight gradient's sums reach a step's
    length (`test_rms_weight_gradient...`)."""
    (row, scale), seed = norm_operands((1, 1000), dtype, jnp.float32, draw)
    x = jnp.broadcast_to(row, (24576, 1000))
    return (x, scale), jnp.broadcast_to(seed, x.shape)


def assert_gated_norm_holds(draw, activation, output, name, seeds, form: str = "gate after"):
    """The fused gated norm of `form` keeps XLA's output and gradient dtypes on `draw(0)`, and holds check 1
    for its output and its input, gate and weight gradients, in `output`, over `seeds` draws."""
    def gated(dtype):
        return lambda x, gate, scale: gated_rms_normalized(x, gate, scale, 1e-6, dtype, activation,
                                                           implementation="xla", form=form)

    def leaves(result):
        return dict(zip(("y", "x", "gate", "scale"), result, strict=True))

    operands, dy = draw(0)
    fused, reference = fused_gated(1e-6, output, activation, form=form), gated(output)
    # The dtypes alone, traced: the values' check is check 1's below.
    actual, wanted = (jax.eval_shape(functools.partial(evaluated, each), operands, dy)
                      for each in (fused, reference))
    assert [value.dtype for value in actual] == [value.dtype for value in wanted]
    assert_drawn_as_exact(fused, reference, gated(jnp.float64), draw, leaves, name, seeds)


GATED_NORM_CELLS = [(jnp.float32, (2, 3, 4, 31), "silu", "same", "gate after"),
                    (jnp.float32, (2, 64, 16, 128), "sigmoid", jnp.bfloat16, "gate first"),
                    (jnp.bfloat16, (2, 3, 4, 31), "sigmoid", "same", "gate first, rounded"),
                    (jnp.bfloat16, (2, 64, 16, 128), "silu", "same", "gate after, rounded"),
                    (jnp.float16, (2, 3, 4, 31), "silu", jnp.bfloat16, "gate first"),
                    (jnp.float16, (2, 64, 16, 128), "sigmoid", "same", "gate after")]
"""The gated norm's cells: every pair of an input dtype, a shape, an activation and a gate dtype (the input's,
or bf16 beside another) meets in some cell (a covering of their pairs), each form (`norm_swiglu.GATED_FORMS`)
in some, its rounded ones at 16-bit outputs."""


@pytest.mark.parametrize(("dtype", "shape", "activation", "gate_dtype", "form"), GATED_NORM_CELLS)
def test_gated_norm_and_every_gradient_hold_the_float64_gate(activation, dtype, shape, gate_dtype, form):
    """Qwen3-Next's gated norm against XLA's (check 1), and Mamba-2's, its gate first and its normalized rows
    rounded (`OutputNorm.form`); the bf16 gate beside an fp32 input is how a decode step's recurrence hands
    it over."""
    def draw(seed):
        keys = jax.random.split(jax.random.fold_in(jax.random.key(51), seed), 4)
        x, gate, dy = (jax.random.normal(key, shape).astype(dtype) for key in keys[:3])
        gate = gate if gate_dtype == "same" else gate.astype(gate_dtype)
        return (x, gate, 0.7 + 0.2 * jax.random.normal(keys[3], shape[-1:])), dy

    assert_gated_norm_holds(draw, activation, dtype, f"gated norm, {form}", SEEDS[shape], form)


@pytest.mark.parametrize("activation", ["silu", "sigmoid"])
@pytest.mark.parametrize("output", [jnp.float32, jnp.bfloat16])
@pytest.mark.parametrize("shape", [(2, 3, 4, 31), (2, 1, 16, 128)])
def test_a_decode_steps_gated_norm_of_an_fp32_input_by_a_bf16_gate_holds_the_float64_gate(activation, output,
                                                                                           shape):
    """A decode step's gated norm (Qwen3-Next's, Kimi's), the recurrence's output gated by its projection:
    the gate read in fp32 as XLA widens it, cast once to `output`; gradients in their operands' dtypes."""
    def draw(seed):
        keys = jax.random.split(jax.random.fold_in(jax.random.key(61), seed), 4)
        x, gate, dy = (jax.random.normal(key, shape) for key in keys[:3])
        scale = 0.7 + 0.2 * jax.random.normal(keys[3], shape[-1:])
        return (x, gate.astype(jnp.bfloat16), scale), dy.astype(output)

    assert_gated_norm_holds(draw, activation, output, "decode gated norm", SEEDS[shape])


def a_gpu_hosts_cpu_runs_the_seams_its_placement_chooses(without_deterministic_ops, implementation):
    """Placed as a host-layout run places its state: no GPU kernel runs off the GPU, so 'auto' and a
    kernel named per call alike take XLA's arithmetic."""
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
    """An activation of a custom derivative after the norm: its slope's element program is its rule's
    (`rows_dispatch.epilogue_programs` takes the activation's tangent, which the rule states), the norm's
    reverse multiplying the cotangent by the rule's slope, not by the primal's own."""
    @jax.custom_jvp
    def doubled_slope(y):
        return y

    @doubled_slope.defjvp
    def _(primals, tangents):
        (y,), (dy,) = primals, tangents
        return y, dy * jnp.full(y.shape, 2, y.dtype)

    from dew._rime import rows_dispatch

    assert rows_dispatch.epilogue_programs(doubled_slope, shape=(2, 3, 31)).programs is not None
    fused, plain = _fused_norm(doubled_slope)
    compare((functools.partial(plain, jnp.float32), fused, functools.partial(plain, jnp.float64)),
            lambda draw: norm_operands((2, 3, 31), jnp.float32, jnp.float32, draw), ("y", "x", "weight"),
            SEEDS[(2, 3, 31)])


def test_a_norm_naming_rime_for_statistics_it_refuses_raises_unless_a_block_names_xla():
    """`rms_normalized(implementation="rime")` over statistics in the input's dtype, which Rime's norm does
    not keep: the call's named kernel refuses it (`KernelRefused`), where it ran XLA's in silence; a block
    naming XLA for the op (`dew.kernels.use`) takes the call, whatever it names."""
    import dew
    from dew.nn.kernels.selection import KernelRefused

    x = jnp.ones((4, 64), jnp.bfloat16)

    def normed():
        with generation.routes() as routes:
            rms_normalized(x, jnp.ones((64,), jnp.bfloat16), 1e-6, jnp.bfloat16, *(False,) * 3,
                           implementation="rime")
        return {route.kernel for route in routes if route.choice == generation.Choice.RMS_NORM}

    with rime_routes("sm90"):
        with pytest.raises(KernelRefused):
            normed()
        with dew.kernels.use(rms_norm="xla"):
            assert normed() == {"xla"}


def test_a_norm_activation_reused_across_numerics_takes_each_runs_own_programs():
    """Dew's silu after the norm under the fast forms, then the same callable under the accurate ones,
    whose logistic's slope its numerics state: the second norm reads the accurate forms' epilogue programs
    (`rows_dispatch.analyze_activation`, kept by the trace's context), so its output and gradients are
    those of a callable the first never saw."""
    from dew._rime import rows_dispatch
    from dew.nn import activations
    from dew.nn.numerics import Numerics

    shape = (2, 3, 31)
    x = jnp.asarray(np.random.default_rng(20848).standard_normal(shape), jnp.float32)
    scale = jnp.ones(shape[-1:], jnp.float32)

    def pulled(activation):
        def normed(x, scale):
            return norms.stream_rms_normalized(x, None, scale, 1e-6, x.dtype, scale_offset=False,
                                               scale_after_cast=False, fp32_statistics=True,
                                               implementation="rime", activation=activation)[1]
        out, pull = jax.vjp(normed, x, scale)
        return out, *pull(jnp.ones_like(out))

    # On Rime's norm as an H100 takes it, the one whose epilogue reads the programs.
    with rime_routes("sm90"), generation.run_precision(Numerics(forms="fast")):
        fast = rows_dispatch.epilogue_programs(activations.silu, shape=shape)
        pulled(activations.silu)
    with rime_routes("sm90"), generation.run_precision(Numerics(forms="accurate")):
        assert rows_dispatch.epilogue_programs(activations.silu, shape=shape) != fast
        reused, fresh = pulled(activations.silu), pulled(lambda y: activations.silu(y))
    for one, other in zip(reused, fresh, strict=True):
        np.testing.assert_array_equal(one, other, strict=True)


@pytest.mark.parametrize("width", [31, 1000])
def test_a_hyper_connections_write_and_its_streams_norms_hold_the_float64_gate(width):
    """The streams a hyper-connection's write joins `inject * branch` into and each stream's norm, fused
    (`norm_swiglu.stream_rms_norm`'s `inject`): the branch a token's row and the injection a stream's value,
    each read where its stream's row is: the streams, their norms and every operand's gradient on par with
    XLA's write then grouped norm (check 1), over a masked row and a row of several tiles."""
    dtype = jnp.bfloat16
    compare((joined(injected_seam(1e-5, dtype)), joined(fused_injected(1e-5, dtype)),
             joined(injected_seam(1e-5, jnp.float64))),
            functools.partial(injected_operands, (2, 3, 4, width), dtype),
            ("seam", "x", "branch", "inject", "scale"), SEEDS[f"injected {width}"])


@pytest.mark.parametrize(("streams", "width"), [(4, 31), (4, 1000), (4, 4), (1, 31)])
def test_a_hyper_connections_read_and_its_norm_hold_the_float64_gate(streams, width):
    """A hyper-connection's read of its streams at their weights and the read's norm, fused
    (`norm_swiglu.collapsed_rms_norm`): each stream read as its row's part, the read rounded once as
    `collapse_by` rounds it: the read, its norm and every operand's gradient on par with XLA's collapse then
    norm (check 1), over a masked row, a row of several tiles, a row as wide as its streams are many (each
    operand's role its own, never read off its shape) and one stream."""
    compare((joined(collapsed_read(1e-5, jnp.bfloat16)), joined(fused_collapsed(1e-5, jnp.bfloat16)),
             joined(collapsed_read(1e-5, jnp.float64))),
            functools.partial(collapsed_operands, (2, 3, streams, width), jnp.bfloat16),
            ("read", "streams", "pre", "scale"), SEEDS[f"collapsed {streams} x {width}"])


def _contracted(spec: str, form: str, *operands) -> jax.Array:
    """`jnp.einsum(spec, *operands)`, a product contracting the features an Explicit data axis splits, its
    tokens split as the first operand's are (its output's first dimension): its sums (`form` "summed"), each
    device's partial sums (`out_sharding`'s `unreduced`), or its sums typed `reduced` over the axis (each
    device its whole value, its cotangent summed over the axis)."""
    from jax.sharding import PartitionSpec

    tokens = jax.typeof(operands[0]).sharding.spec.partitions[0]
    if form == "unreduced":
        return jnp.einsum(spec, *operands, out_sharding=PartitionSpec(tokens, unreduced={"data"}))
    product = jnp.einsum(spec, *operands, out_sharding=PartitionSpec(tokens))
    return (product if form == "summed"
            else jax.sharding.reshard(product, PartitionSpec(tokens, reduced={"data"})))


def _gated_operands(x, w, form: str) -> tuple:
    """A SwiGLU's packed pair `[tokens, 2, hidden]` and its gate and up, `_contracted` products of `x` by `w`
    in `form`."""
    return (_contracted("tk,kph->tph", form, x, w),
            *(_contracted("tk,kh->th", form, x, w[:, at]) for at in (0, 1)))


def _split_products(dtype, values: bool, batch: bool = False) -> tuple:
    """A 2-device Explicit data mesh, or with `batch` a 2 x 2 Explicit mesh of a batch axis beside it, and
    `_gated_operands`' factors on it in `dtype`: 16 tokens of 256 features split along the features, into
    2 x 128, the tokens split on the batch axis where it is; small integers where `values`, ones elsewhere."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    names = ("batch", "data") if batch else ("data",)
    mesh = Mesh(np.asarray(jax.devices()[:2 * len(names)]).reshape((2,) * len(names)), names,
                axis_types=(AxisType.Explicit,) * len(names))
    rng = np.random.default_rng(17929)
    x, w = ((rng.integers(-2, 3, shape) if values else np.ones(shape))
            for shape in ((16, 256), (256, 2, 128)))
    tokens = "batch" if batch else None
    return mesh, tuple(jax.device_put(jnp.asarray(each, dtype), NamedSharding(mesh, spec))
                       for each, spec in ((x, PartitionSpec(tokens, "data")), (w, PartitionSpec("data"))))


@pytest.mark.mesh(devices=4)
@pytest.mark.parametrize("batch", [False, True], ids=["whole tokens", "tokens split on a batch axis"])
@pytest.mark.parametrize("packed", [False, True], ids=["its gate and up", "their packed pair"])
def test_a_swiglus_kernel_places_reduced_operands_output_and_cotangents_as_its_xla_program_does(
        packed, batch):
    """A bf16 SwiGLU's gate and up or its packed pair typed `reduced` over the data axis (`_gated_operands`'
    "reduced": each device its whole value, its cotangent summed over the axis), their tokens whole or
    split on an Explicit batch axis beside it, traced for an H100: its kernel's map places its output and
    its operands' cotangents as XLA's program does, the output `reduced` over the axis, the map's specs
    carrying its operands' reduction (`sharding.reduced_by`), where their dimensions alone placed its output
    plainly (row 17929's review), and a batch split's rows read off a spec JAX refuses to unpack while it
    holds a reduction (`row_maps.whole_rows`, row 17979)."""
    mesh, factors = _split_products(jnp.bfloat16, values=False, batch=batch)

    def placed(implementation: str):
        product = (packed_gated_product if packed else gated_product)("swiglu", implementation=implementation)

        def run(x, w):
            pair, gate, up = _gated_operands(x, w, "reduced")
            operands = (pair,) if packed else (gate, up)
            y = product(*operands)
            pulled = jax.grad(lambda *each: jnp.sum(product(*each).astype(jnp.float32)),
                              argnums=tuple(range(len(operands))))(*operands)
            return y, pulled

        with jax.set_mesh(mesh), generation.assumed("sm90"):
            return [each.sharding.spec for each in jax.tree.leaves(jax.eval_shape(run, *factors))]

    kernel, portable = placed("rime"), placed("xla")
    assert kernel == portable and kernel[0].reduced == {"data"}, (kernel, portable)
    assert mesh_axes((*kernel[0].partitions, None)[0]) == (("batch",) if batch else ()), kernel


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("gated", [False, True], ids=["weighted", "gated"])
def test_a_norm_of_reduced_rows_beside_its_replicated_weight_runs_alike_on_both_routes(gated):
    """A weighted or a gated RMS norm (`rms_normalized`, `gated_rms_normalized`) of rows typed `reduced` over
    the data axis (`_gated_operands`' "reduced" gate and up, fp32 small integers) beside its replicated
    learned weight: on XLA's program its values and its pullback to the rows' factors and the weight are
    those of the rows' sums, bitwise; traced for an H100, its kernel's map places its output and cotangents
    as XLA's program does. Every row operation's operands are retyped to the reduction they all share
    (`sharding.sums_first`'s `reductions_shared`: here none, the weight's), where XLA's program refused the
    reduced rows beside the plain weight and the map kept them reduced (row 18011)."""
    from jax.sharding import NamedSharding, PartitionSpec

    mesh, factors = _split_products(jnp.float32, values=True)

    def normed(implementation, x, w, scale, form):
        def norm(x, w, scale):
            _, rows, gate = _gated_operands(x, w, form)
            if gated:
                return gated_rms_normalized(rows, gate, scale, 1e-6, jnp.float32, "sigmoid",
                                            implementation=implementation)
            return rms_normalized(rows, scale, 1e-6, jnp.float32, scale_offset=False, scale_after_cast=False,
                                  fp32_statistics=True, implementation=implementation)

        out, pull = jax.vjp(norm, x, w, scale)
        return out, pull(jnp.ones_like(out))

    with jax.set_mesh(mesh):
        scale = jax.device_put(jnp.asarray(np.random.default_rng(18011).integers(1, 3, 128), jnp.float32),
                               NamedSharding(mesh, PartitionSpec()))
        got, want = (jax.jit(functools.partial(normed, "xla"), static_argnums=3)(*factors, scale, form)
                     for form in ("reduced", "summed"))
        with generation.assumed("sm90"):
            placed = {implementation: [each.sharding.spec for each in jax.tree.leaves(jax.eval_shape(
                functools.partial(normed, implementation, form="reduced"), *factors, scale))]
                for implementation in ("rime", "xla")}
    for found, expected in zip(jax.tree.leaves(got), jax.tree.leaves(want), strict=True):
        np.testing.assert_array_equal(np.asarray(found), np.asarray(expected))
    assert placed["rime"] == placed["xla"], placed


class _RowCase(typing.NamedTuple):
    """A row kernel split across two devices (`_row_kernels`): its function, its operands, the dimension of
    each the mesh splits (None: whole on every device), the "auto" selector's verdict on them as placed (None
    where a case asks none), whether its mesh holds an Auto axis beside the Explicit one it splits
    (`data`, which the read's logical axes name, `RESIDUAL`); both axes active are a 2 x 2 mesh's
    (`test_a_collapsed_read_on_auto_and_explicit_axes_both_active_runs_its_kernel_per_shard`), and the
    Rime launches a call naming Rime's launch on an H100 states (`native`, none where the case names none),
    each its name and the direction its `backward` attribute states (None where its name states it), which it
    is held to XLA's arithmetic for (check 1)."""
    fn: typing.Callable
    operands: tuple
    splits: tuple
    select: typing.Callable | None = None
    mixed: bool = False
    native: tuple[tuple[str, bool | None], ...] = ()


def _row_kernels() -> dict:
    """Each row kernel a mesh may split along the dimensions it holds whole, with operands of 8 tokens of
    2 x 4 rows (`_RowCase`): a row's features (a norm's, its seam's and gate's alike, a hyper-connection's
    injected and collapsed streams'), a hyper-connection's streams, or its tokens, beside an Auto axis too
    (the collapsed read's features), a matrix's (Sinkhorn's), a memory's features (its lanes' and total's);
    each selector the eval-shape matrix asked (rows 822, 17034) asked again on the placed operands (row
    17176)."""
    from dew.nn.sharding import RESIDUAL

    keys = iter(jax.random.split(jax.random.key(17025), 32))
    bf16 = jnp.bfloat16

    def normal(shape, dtype=bf16):
        return jax.random.normal(next(keys), shape).astype(dtype)

    def weight(*shape):
        return 1 + 0.1 * normal(shape, jnp.float32)

    def norm(x, scale):
        return norm_swiglu.rms_norm(x, scale, 1e-6, bf16, offset=False, after_cast=False,
                                    portable=plain_portable)

    def collapsed_select(streams, pre, scale):
        return norm_swiglu.collapsed_rms_kernel("auto", streams, pre, scale, bf16, fp32_statistics=True,
                                                axes=RESIDUAL)

    def injected_select(x, branch, inject, scale):
        return norm_swiglu.rms_kernel("auto", x, scale, bf16, fp32_statistics=True, branch=branch,
                                      inject=inject)

    def on_h100(entry):
        # The entry as an H100 lowers it: Rime's launch takes it there.
        def named(*operands):
            with generation.assumed("sm90"):
                return entry(*operands)
        return named

    def gated_named(chosen: str):
        return on_h100(lambda x, gate, scale: gated_rms_normalized(x, gate, scale, 1e-6, bf16, "silu",
                                                                   implementation=chosen))

    def collapsed_named(chosen: str):
        return on_h100(joined(lambda streams, pre, scale: norms.collapsed_rms_normalized(
            streams, pre, scale, 1e-6, bf16, scale_offset=True, scale_after_cast=False, fp32_statistics=True,
            implementation=chosen)))

    rows, streams = normal((2, 4, 256)), normal((2, 4, 4, 256))
    gated = (rows, normal((2, 4, 256)), weight(256))
    injected = (joined(fused_injected(1e-6, bf16)),
                (streams, normal((2, 4, 256)), normal((2, 4, 4)), weight(4, 256)))
    collapsed = (streams, jax.nn.sigmoid(normal((2, 4, 4), jnp.float32)), weight(256))
    read = joined(fused_collapsed(1e-6, bf16))
    return {
        "norm": _RowCase(norm, (rows, weight(256)), (2, None), lambda x, scale: norm_swiglu.rms_kernel(
            "auto", x, scale, bf16, fp32_statistics=True)),
        "seam": _RowCase(joined(fused_seam(1e-6, bf16, offset=False, after_cast=False)),
                         (rows, normal((2, 4, 256)), weight(256)), (2, 2, None)),
        "injected": _RowCase(*injected, (3, 2, None, None), injected_select),
        "injected-streams": _RowCase(*injected, (2, None, None, None), injected_select),
        "gated": _RowCase(fused_gated(1e-6, bf16, "silu"), gated, (2, 2, None)),
        "collapsed": _RowCase(read, collapsed, (3, None, None), collapsed_select),
        "collapsed-streams": _RowCase(read, collapsed, (2, None, None), collapsed_select),
        "collapsed-tokens": _RowCase(read, collapsed, (1, None, None), collapsed_select),
        "collapsed-mixed": _RowCase(joined(fused_collapsed(1e-6, bf16, axes=RESIDUAL)), collapsed,
                                    (3, None, None), collapsed_select, mixed=True),
        # The public gated norm and collapsed read with Rime's launch named, on operands its planner admits
        # (rows and a weight of one dtype), beside the same entries with XLA's arithmetic named.
        **{f"gated-{named}": _RowCase(gated_named(named), (*gated[:2], gated[2].astype(bf16)), (2, 2, None),
                                      native=(("row_norm_fwd", None), ("row_norm_bwd", None)))
           for named in ("rime", "xla")},
        **{f"collapsed-{named}": _RowCase(collapsed_named(named),
                                          (*collapsed[:2], collapsed[2].astype(bf16)), (2, None, None),
                                          native=tuple(("mhc_collapsed_norm", way) for way in (False, True)))
           for named in ("rime", "xla")},
        "sinkhorn": _RowCase(fused_sinkhorn(), (normal((2, 4, 4, 4), jnp.float32),), (3,),
                             lambda logits: norm_swiglu.sinkhorn_kernel("auto", logits, 10, 1e-6)),
        "blend": _RowCase(fused_blend(), (normal((4, 2, 4, 256)),
                                          jax.nn.softmax(normal((2, 4, 4, 4), jnp.float32)),
                                          jax.nn.sigmoid(normal((2, 4, 4), jnp.float32)),
                                          normal((2, 4, 256))),
                          (3, None, None, 2), lambda lanes, mixing, rate, total: norm_swiglu.blend_kernel(
                              "auto", lanes, mixing, rate, total)[0]),
    }


def plain_portable(x, scale):
    """The plain norm in XLA (`rms_norm`'s portable path): its rows over their root mean square times the
    weight, rounded once."""
    return rms_normalized(x, scale, 1e-6, jnp.bfloat16, scale_offset=False, scale_after_cast=False,
                          fp32_statistics=True, implementation="xla")


ROW_CASES = ("norm", "seam", "injected", "injected-streams", "gated",
             "gated-rime", "collapsed", "collapsed-streams",
             "collapsed-tokens", "collapsed-mixed", "collapsed-rime",
             "sinkhorn", "blend")


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("case", ROW_CASES)
def test_a_row_kernel_split_along_its_whole_dimension_computes_as_on_one_device(case):
    """Each row kernel, its value and every gradient, on two devices whose Explicit mesh splits a dimension
    it holds whole (a row's features, a hyper-connection's streams or tokens, a matrix's, a memory's; rows
    822, 17034), beside an Auto axis too (the collapsed read's features, row 17496): each shard runs whole
    rows, the split moved onto the tokens, and every output placed back as given; bitwise what one device
    computes, but a weight's gradient, whose rows' terms the two devices sum in another order (within the
    fp32 reduction bound). The "auto" selector takes the kernel on those operands as placed, where the case
    asks it (`_RowCase.select`, a GPU's: an H100's), each had left them to XLA. Every output's cotangent is
    drawn. A public norm naming Rime's launch lowers its sharded step to its composites (`_RowCase.native`,
    each Rime's native kernel on a GPU) and holds its value and every gradient to the same entry naming
    XLA's arithmetic, which a backward pulling back zeros fails."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    fn, operands, splits, select, mixed, native = _row_kernels()[case]
    kernel = case.partition("-")[0]
    out = jax.eval_shape(fn, *operands)
    drawn = iter(jax.random.split(jax.random.key(17026), len(jax.tree.leaves(out))))
    seed = jax.tree.map(lambda leaf: jax.random.normal(next(drawn), leaf.shape).astype(leaf.dtype), out)

    def step(*operands):
        value, pull = jax.vjp(fn, *operands)
        return value, pull(seed)

    alone = jax.jit(step)(*operands)
    devices = np.asarray(jax.devices()[:2])
    mesh, axis = ((Mesh(devices.reshape(1, 2), ("data", "tensor"),
                        axis_types=(AxisType.Auto, AxisType.Explicit)), "tensor") if mixed
                  else (Mesh(devices, ("tp",), axis_types=(AxisType.Explicit,)), "tp"))

    def spec(operand, split):
        return PartitionSpec() if split is None else PartitionSpec(*(
            axis if dim == split else None for dim in range(operand.ndim)))

    with jax.set_mesh(mesh):
        placed = [jax.device_put(operand, NamedSharding(mesh, spec(operand, split)))
                  for operand, split in zip(operands, splits, strict=True)]
        if select is not None:
            chosen = []

            def selecting(*operands):
                chosen.append(select(*operands))
                return operands[0]

            with generation.assumed("sm90"):
                jax.eval_shape(selecting, *placed)
            assert chosen[0] == "rime", (case, chosen)
        together = jax.jit(step)(*placed)
    (value, gradients), (value_alone, gradients_alone) = together, alone
    for got, want in zip(jax.tree.leaves(value), jax.tree.leaves(value_alone), strict=True):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(want))
    for at, (got, want) in enumerate(zip(gradients, gradients_alone, strict=True)):
        summed = _summed_across(kernel, at, operands, seed)
        if summed is None:
            np.testing.assert_array_equal(np.asarray(got), np.asarray(want))
            continue
        assert_fp32_reduction_bound(got, want, *summed)
        if kernel == "sinkhorn":
            # Its bound tells a gradient from none: a backward pulling back zeros fails it.
            with pytest.raises(AssertionError):
                assert_fp32_reduction_bound(np.zeros_like(want), want, *summed)
    if native:
        from reference_error import assert_rows_near

        from dew.nn.kernels.lowered import kernel_calls

        with jax.set_mesh(mesh):
            lowered, program = jax.jit(step).lower(*placed), jax.make_jaxpr(step)(*placed)
        launched = {call.name for call in kernel_calls(lowered) if call.kind == "rime"}
        # Each launch's direction, its `backward` attribute's (a forward's alone cannot stand for both).
        stated = {(each.params["name"], {key: leaves for key, leaves, _ in each.params["attributes"]}.get(
            "backward", (None,))[0]) for each in equations(program) if each.primitive.name == "composite"}
        for name, backward in native:
            assert name in launched and (f"rime.{name}", backward) in stated, (case, name, backward, stated)
        portable = _row_kernels()[case.replace("rime", "xla")].fn

        def pulled(*operands):
            value, pull = jax.vjp(portable, *operands)
            return value, pull(seed)

        truth = jax.jit(pulled)(*operands)
        for got, want in zip(jax.tree.leaves(alone), jax.tree.leaves(truth), strict=True):
            got, want = (np.asarray(each, np.float64).reshape(-1, np.shape(each)[-1]) for each in (got, want))
            assert_rows_near(got, want, case, scaled=3e-2)
            with pytest.raises(AssertionError):
                assert_rows_near(np.zeros_like(want), want, case, scaled=3e-2)


def _summed_across(kernel: str, at: int, operands, cotangent) -> tuple | None:
    """`(magnitudes, terms)` of a row kernel's gradient of its operand `at` whose sums the two devices of
    `test_a_row_kernel_split_along_its_whole_dimension_computes_as_on_one_device` reassociate (None for one
    each device computes as one does, its rows' own): a norm's weight's, each of its 8 rows' terms the
    normalized row (each value at most the root of its width) times a cotangent entry (at most its largest)
    and a gate's activation, summed on each device then across the two; a memory blend's matrix's and
    rates', XLA's sums over the features of the lanes (and the total less the mixed lanes) times a cotangent
    entry, its products' magnitudes bounded in float64; a Sinkhorn's logits', its launch's composite's own
    arithmetic on a CPU (XLA's), whose reverse sums each matrix's rows or columns once a normalization (its
    columns', then ten alternations' rows' and columns') and once its softmax's, each sum's `size` terms a
    cotangent entry times a normalized entry at most one, reassociated by each device's shape: its terms at
    most the matrix's cotangent's absolute sum."""
    if kernel == "sinkhorn":
        size = operands[0].shape[-1]
        drawn = np.abs(np.asarray(cotangent, np.float64)).sum(axis=(-2, -1), keepdims=True)
        return np.broadcast_to(drawn, operands[0].shape), (2 * 10 + 1) * size
    peak = max(float(np.abs(np.asarray(leaf, np.float64)).max()) for leaf in jax.tree.leaves(cotangent))
    if kernel in ("norm", "seam", "injected", "gated", "collapsed") and at == len(operands) - 1:
        gate = np.abs(np.asarray(jax.nn.silu(operands[1].astype(jnp.float32)), np.float64))
        factor = gate.max() if kernel == "gated" else 1.0
        return np.full(operands[at].shape, 8 * np.sqrt(operands[0].shape[-1]) * factor * peak), 8
    if kernel != "blend" or at not in (1, 2):
        return None
    lanes, mixing, _, total = (np.abs(np.asarray(each, np.float64)) for each in operands)
    lane_sums = np.moveaxis(lanes.sum(-1), 0, -1)  # each lane's features summed, `[..., lanes]`
    if at == 1:
        return peak * np.abs(1 - np.asarray(operands[2], np.float64))[..., None] * lane_sums[..., None, :], \
            total.shape[-1]
    return peak * (total.sum(-1)[..., None] + np.einsum('...ij,...j->...i', mixing, lane_sums)), \
        total.shape[-1] + lanes.shape[0]


@pytest.mark.parametrize("name", ["sm90", "sm100"])
def test_a_hyper_connections_read_and_its_norm_run_one_launch_each_way(name):
    """The read and its norm at a hyper-connected 4-stream model's width, forward and reverse, lowered for
    an H100 and a B200: each Rime's one launch (`rime.mhc_collapsed_norm`, its fp32 weight beside the bf16
    streams, row 20144), the streams read as each row's parts, no `[tokens, width]` read formed before the
    norm and no streams' cotangent or weights' formed after it."""
    from kernel_compile import lowered_for

    from dew.nn.kernels.lowered import kernel_calls

    fused = fused_collapsed(1e-6, jnp.bfloat16)

    def step(streams, pre, scale, cotangent):
        _, pull = jax.vjp(fused, streams, pre, scale)
        return pull((cotangent, cotangent))

    specs = (jax.ShapeDtypeStruct((256, 4, 2048), jnp.bfloat16), jax.ShapeDtypeStruct((256, 4), jnp.float32),
             jax.ShapeDtypeStruct((2048,), jnp.float32), jax.ShapeDtypeStruct((256, 2048), jnp.bfloat16))
    with generation.assumed(name):
        lowered = lowered_for(step, specs, name)
    calls = kernel_calls(lowered, unrun=True)
    assert [(call.kind, call.name) for call in calls] == [("rime", "mhc_collapsed_norm")] * 2, calls


def fused_sinkhorn(*, axes=None):
    """The Sinkhorn kernel called itself (`norm_swiglu.softmax_sinkhorn`), as `fused_seam` is."""
    return lambda logits: norm_swiglu.softmax_sinkhorn(logits, 10, 1e-6, sinkhorn_portable, axes=axes)


@pytest.mark.parametrize("size", [4, 5])
def test_a_sinkhorn_normalized_softmax_and_its_gradient_hold_the_float64_gate(size):
    """Each `[H, H]` matrix's softmax normalized by Sinkhorn's alternating sums in Rime's launch
    (`norm_swiglu.softmax_sinkhorn`): the matrices and the logits' gradient on par with XLA's loop (check 1),
    over a ragged count of matrices."""
    def draw(index):
        logits = 2.0 * jax.random.normal(drawn_key(29, index), (3, 37, size, size))
        return (logits,), jax.random.normal(drawn_key(30, index), logits.shape)

    compare((sinkhorn_portable, fused_sinkhorn(), sinkhorn_portable), draw, ("mixing", "logits"),
            SEEDS[f"sinkhorn {size}"])


def fused_blend(*, axes=None):
    """The memory blend's kernel called itself (`norm_swiglu.memory_blend`), as `fused_seam` is."""
    def run(lanes, mixing, rate, total):
        _, plan = norm_swiglu.blend_kernel("auto", lanes, mixing, rate, total, axes=axes)
        return norm_swiglu.memory_blend(lanes, mixing, rate, total, blend_portable, plan=plan)
    return run


@pytest.mark.check1_shards(seeds=32, per_task=8)
@pytest.mark.parametrize("width", [64, 1000])
def test_a_memory_blend_and_every_gradient_hold_the_float64_gate(width):
    """Check the four-lane blend and every gradient at a tiled and a masked width."""
    def draw(index):
        keys = [drawn_key(31 + at, index) for at in range(5)]
        lanes = jax.random.normal(keys[0], (4, 3, 37, width)).astype(jnp.bfloat16)
        mixing = jax.nn.softmax(jax.random.normal(keys[1], (3, 37, 4, 4)))
        rate = jax.nn.sigmoid(jax.random.normal(keys[2], (3, 37, 4)))
        total = jax.random.normal(keys[3], (3, 37, width)).astype(jnp.bfloat16)
        return (lanes, mixing, rate, total), jax.random.normal(keys[4], lanes.shape).astype(jnp.bfloat16)

    compare((blend_portable, fused_blend(), blend_portable), draw,
            ("blended", "lanes", "mixing", "rate", "total"), SEEDS[f"blend {width}"])


def _mhc_mix_loss(post, comb, output, streams):
    from dew.nn.hyper_connections import mix_streams

    y = mix_streams(post, comb, output, streams)
    return jnp.sum(jnp.sin(y.astype(jnp.float32))), y


def _portable_blend(lanes, mixing, rate, total):
    mixed = jnp.einsum("...ij,j...d->i...d", mixing.astype(lanes.dtype), lanes)
    weight = jnp.moveaxis(rate.astype(lanes.dtype), -1, 0)[..., None]
    return (1 - weight) * mixed + weight * total


def _check_mhc_stream_mix_explicit(rng) -> None:
    """2-device Explicit placement: row-split AND `H == D == 4` where only `output` carries a feature
    split."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec as P
    from reference_error import assert_rows_near

    mesh = Mesh(np.array(jax.devices()[:2]), ("data",), axis_types=(AxisType.Explicit,))
    post_e = rng.uniform(0.1, 1.9, size=(2, 4, 4)).astype(np.float32)
    comb_e = np.asarray(jax.nn.softmax(rng.normal(size=(2, 4, 4, 4)).astype(np.float32), axis=-1))
    out_e = rng.normal(size=(2, 4, 4)).astype(np.float32) * 0.4
    st_e = rng.normal(size=(2, 4, 4, 4)).astype(np.float32) * 0.4
    args_e = (jnp.asarray(post_e), jnp.asarray(comb_e),
              jnp.asarray(out_e, jnp.bfloat16), jnp.asarray(st_e, jnp.bfloat16))

    with rime_routes("sm103"):
        plain = jax.jit(jax.value_and_grad(_mhc_mix_loss, argnums=(0, 1, 2, 3), has_aux=True))(*args_e)
    for out_spec, st_spec, comb_spec, want_spec in (
        (P("data", None, None), P("data", None, None, None), P(), P("data", None, None, None)),
        (P(None, None, "data"), P(), P(), P(None, None, None, "data")),
        # `H == D == 4` coefficient-only split on `comb`'s `to`-axis must NOT invent a feature split.
        (P(), P(), P(None, None, None, "data"), P(None, None, None, None)),
    ):
        with jax.set_mesh(mesh), rime_routes("sm103"):
            placed_args = (
                jax.device_put(args_e[0], NamedSharding(mesh, P())),
                jax.device_put(args_e[1], NamedSharding(mesh, comb_spec)),
                jax.device_put(args_e[2], NamedSharding(mesh, out_spec)),
                jax.device_put(args_e[3], NamedSharding(mesh, st_spec)),
            )
            sharded = jax.jit(jax.value_and_grad(_mhc_mix_loss, argnums=(0, 1, 2, 3), has_aux=True))(
                *placed_args)
            (_, y_sh), _ = sharded
            assert isinstance(y_sh.sharding, NamedSharding) and y_sh.sharding.spec == want_spec, y_sh.sharding
        for g, p in zip(jax.tree.leaves(sharded), jax.tree.leaves(plain), strict=True):
            ga, pa = np.asarray(g, np.float64), np.asarray(p, np.float64)
            assert_rows_near(ga.reshape(-1, ga.shape[-1] if ga.ndim else 1),
                             pa.reshape(-1, pa.shape[-1] if pa.ndim else 1),
                             f"mhc_stream_mix explicit {want_spec}", scaled=1e-5)

    # `H == D == 4` `memory_blend` with `rate[..., H]` split must not invent a feature split on `total`.
    from dew.nn.kernels.norm_swiglu import blend_kernel, memory_blend
    from dew.nn.sharding import RESIDUAL

    lanes_e = jnp.moveaxis(args_e[3], -2, 0)

    def blend_selected(lanes, mixing, rate, total):
        chosen_b, plan_b = blend_kernel("auto", lanes, mixing, rate, total, axes=RESIDUAL)
        assert chosen_b == "rime", chosen_b
        y = memory_blend(lanes, mixing, rate, total, _portable_blend, plan=plan_b)
        return jnp.sum(jnp.sin(y.astype(jnp.float32))), y

    with rime_routes("sm103"):
        plain_b = jax.jit(jax.value_and_grad(blend_selected, argnums=(0, 1, 2, 3), has_aux=True))(
            lanes_e, args_e[1], args_e[0], args_e[2])
    with jax.set_mesh(mesh), rime_routes("sm103"):
        sharded_b = jax.jit(jax.value_and_grad(blend_selected, argnums=(0, 1, 2, 3), has_aux=True))(
            jax.device_put(lanes_e, NamedSharding(mesh, P())),
            jax.device_put(args_e[1], NamedSharding(mesh, P())),
            jax.device_put(args_e[0], NamedSharding(mesh, P(None, None, "data"))),
            jax.device_put(args_e[2], NamedSharding(mesh, P())),
        )
        (_, yb_sh), _ = sharded_b
        assert isinstance(yb_sh.sharding, NamedSharding)
        assert yb_sh.sharding.spec == P(None, None, None, None), yb_sh.sharding
    for g, p in zip(jax.tree.leaves(sharded_b), jax.tree.leaves(plain_b), strict=True):
        ga, pa = np.asarray(g, np.float64), np.asarray(p, np.float64)
        assert_rows_near(ga.reshape(-1, ga.shape[-1] if ga.ndim else 1),
                         pa.reshape(-1, pa.shape[-1] if pa.ndim else 1),
                         "memory_blend explicit rate-only H==D", scaled=1e-5)
    _check_mhc_stream_mix_tp_layout(rng)


def _assert_feature_local_collectives(compiled, max_all_reduce_elems: int) -> None:
    """Assert `compiled` performs zero stream/feature exchanges (`all-gather`/`all-to-all`/`reduce-scatter`)
    and bounds every `all-reduce` to at most `max_all_reduce_elems` elements."""
    import math

    from dew.telemetry.instrumentation import hlo_instructions

    instructions = list(hlo_instructions(compiled).values())
    exchanges = [(inst.op, inst.shapes) for inst in instructions
                 if inst.op in ("all-gather", "all-gather-start", "all-to-all", "all-to-all-start",
                                "reduce-scatter", "reduce-scatter-start")]
    assert not exchanges, exchanges
    reduce_sizes = [math.prod(shape) for inst in instructions
                    if inst.op in ("all-reduce", "all-reduce-start") for shape in inst.shapes]
    assert reduce_sizes and max(reduce_sizes) <= max_all_reduce_elems, reduce_sizes


def _check_mhc_stream_mix_tp_layout(rng) -> None:
    """TP `Layout.rules` splitting `activation_embed` on Explicit `tensor`: `mhc_stream_mix` (and sibling
    `memory_blend` via `blend_kernel`) keep feature shards local on 4x `sm103` Explicit `(fsdp=2, tensor=2)`
    with zero all-gather/reduce-scatter of residual streams and only small `dcomb`/`dpost` all-reduces, while
    matching unsharded forward and all four gradients in both FP32 and BF16 coefficient dtypes."""
    from flax import linen as nn
    from jax.sharding import NamedSharding, PartitionSpec as P
    from kernel_compile import compiling_for
    from reference_error import assert_rows_near

    from dew.mesh import DEFAULT_RULES
    from dew.nn.kernels import refusals
    from dew.nn.kernels.generation import compile_only_gpus
    from dew.nn.kernels.lowered import kernel_calls
    from dew.nn.kernels.norm_swiglu import MixPlan, blend_kernel, memory_blend, stream_mix_kernel
    from dew.nn.sharding import RESIDUAL
    from dew.telemetry.instrumentation import declined_launches
    from dew.training import MeshSpec

    tp_rules = (*DEFAULT_RULES, ("activation_embed", "tensor"))
    b4 = MeshSpec(fsdp=2, tensor=2, explicit=("fsdp", "tensor")).build(compile_only_gpus("sm103", 4))
    b, s, hc, width = 2, 1024, 4, 2048
    max_coeff_reduce = (b // 2) * s * (hc * hc + hc)
    with compiling_for("sm103", b4), jax.set_mesh(b4), nn.logical_axis_rules(tp_rules), refusals.scope():
        p_spec = jax.ShapeDtypeStruct((b, s, hc), jnp.float32,
                                      sharding=NamedSharding(b4, P("fsdp", None, None)))
        c_spec = jax.ShapeDtypeStruct((b, s, hc, hc), jnp.float32,
                                      sharding=NamedSharding(b4, P("fsdp", None, None, None)))
        o_spec = jax.ShapeDtypeStruct((b, s, width), jnp.bfloat16,
                                      sharding=NamedSharding(b4, P("fsdp", None, "tensor")))
        s_spec = jax.ShapeDtypeStruct((b, s, hc, width), jnp.bfloat16,
                                      sharding=NamedSharding(b4, P("fsdp", None, None, "tensor")))
        chosen_mix, mix_plan = stream_mix_kernel("auto", s_spec, c_spec, p_spec, o_spec, axes=RESIDUAL)
        assert chosen_mix == "rime" and isinstance(mix_plan, MixPlan) and mix_plan.feat_split, (
            chosen_mix, mix_plan)
        lowered = jax.jit(jax.value_and_grad(_mhc_mix_loss, argnums=(0, 1, 2, 3), has_aux=True)).trace(
            p_spec, c_spec, o_spec, s_spec).lower()
        compiled = lowered.compile()
    assert not declined_launches(compiled), declined_launches(compiled)
    calls = [(call.kind, call.name) for call in kernel_calls(lowered, unrun=True)]
    assert calls.count(("rime", "mhc_stream_mix")) == 2, calls
    _assert_feature_local_collectives(compiled, max_coeff_reduce)

    # Sibling `memory_blend` routed through production `blend_kernel` selector on the same 4x sm103 TP layout.
    def blend_loss(lanes, mixing, rate, total):
        chosen_b, b_plan = blend_kernel("auto", lanes, mixing, rate, total, axes=RESIDUAL)
        if chosen_b == "rime":
            assert isinstance(b_plan, MixPlan) and b_plan.feat_split, b_plan
            y = memory_blend(lanes, mixing, rate, total, _portable_blend, plan=b_plan)
        else:
            y = _portable_blend(lanes, mixing, rate, total)
        return jnp.sum(jnp.sin(y.astype(jnp.float32)))

    with compiling_for("sm103", b4), jax.set_mesh(b4), nn.logical_axis_rules(tp_rules), refusals.scope():
        l_spec = jax.ShapeDtypeStruct((hc, b, s, width), jnp.bfloat16,
                                      sharding=NamedSharding(b4, P(None, "fsdp", None, "tensor")))
        blend_lowered = jax.jit(jax.value_and_grad(blend_loss, argnums=(0, 1, 2, 3))).trace(
            l_spec, c_spec, p_spec, o_spec).lower()
        blend_compiled = blend_lowered.compile()
    assert not declined_launches(blend_compiled), declined_launches(blend_compiled)
    blend_calls = [(call.kind, call.name) for call in kernel_calls(blend_lowered, unrun=True)]
    assert blend_calls.count(("rime", "mhc_stream_mix")) == 2, blend_calls
    _assert_feature_local_collectives(blend_compiled, max_coeff_reduce)

    # 2-device runtime parity under Explicit TP (`activation_embed -> "tensor"`) for FP32 and BF16 coeffs.
    tp2 = MeshSpec(tensor=2, explicit=("tensor",)).build(jax.devices()[:2])
    for coeff_dtype, tol in ((jnp.float32, 1e-5), (jnp.bfloat16, 1e-2)):
        post_t = jnp.asarray(rng.uniform(0.1, 1.9, size=(2, 4, 4)).astype(np.float32), coeff_dtype)
        comb_t = jnp.asarray(
            jax.nn.softmax(rng.normal(size=(2, 4, 4, 4)).astype(np.float32), axis=-1), coeff_dtype)
        out_t = jnp.asarray(rng.normal(size=(2, 4, 16)).astype(np.float32) * 0.4, jnp.bfloat16)
        st_t = jnp.asarray(rng.normal(size=(2, 4, 4, 16)).astype(np.float32) * 0.4, jnp.bfloat16)
        with rime_routes("sm103"):
            ref = jax.jit(jax.value_and_grad(_mhc_mix_loss, argnums=(0, 1, 2, 3), has_aux=True))(
                post_t, comb_t, out_t, st_t)
        with jax.set_mesh(tp2), nn.logical_axis_rules(tp_rules), rime_routes("sm103"):
            got = jax.jit(jax.value_and_grad(_mhc_mix_loss, argnums=(0, 1, 2, 3), has_aux=True))(
                jax.device_put(post_t, NamedSharding(tp2, P())),
                jax.device_put(comb_t, NamedSharding(tp2, P())),
                jax.device_put(out_t, NamedSharding(tp2, P(None, None, "tensor"))),
                jax.device_put(st_t, NamedSharding(tp2, P(None, None, None, "tensor"))),
            )
            (_, y_tp), _ = got
            assert isinstance(y_tp.sharding, NamedSharding)
            assert y_tp.sharding.spec == P(None, None, None, "tensor"), y_tp.sharding
        for g_leaf, r_leaf in zip(jax.tree.leaves(got), jax.tree.leaves(ref), strict=True):
            ga, ra = np.asarray(g_leaf, np.float64), np.asarray(r_leaf, np.float64)
            assert_rows_near(ga.reshape(-1, ga.shape[-1] if ga.ndim else 1),
                             ra.reshape(-1, ra.shape[-1] if ra.ndim else 1),
                             f"mhc_stream_mix tp {coeff_dtype}", scaled=tol)


@pytest.mark.mesh(devices=2)
def test_an_mhc_stream_mix_compiles_fused_with_squares_and_holds_explicit_and_float64_truth():
    """`hyper_connections.mix_streams` lowers to native `rime.mhc_stream_mix` (`kind='mhc_residual_mix'`)
    forward and backward on `sm103`, activates Stage 5 `emit_squares` fusion with a following `stream_mixes`
    call with zero register spills, matches float64 truth in forward and backward, and preserves Explicit
    placements including `H == D` when only `output` carries a feature split."""
    from kernel_compile import lowered_for
    from reference_error import dot_precisions

    from dew.nn.hyper_connections import mix_streams, stream_mixes
    from dew.nn.kernels import assembled, refusals
    from dew.nn.kernels.lowered import kernel_calls
    from dew.telemetry import hlo
    from dew.telemetry.instrumentation import declined_launches, hlo_module

    b, s, hc, width = 2, 1024, 4, 2048
    specs = (
        jax.ShapeDtypeStruct((b, s, hc), jnp.float32),
        jax.ShapeDtypeStruct((b, s, hc, hc), jnp.float32),
        jax.ShapeDtypeStruct((b, s, width), jnp.bfloat16),
        jax.ShapeDtypeStruct((b, s, hc, width), jnp.bfloat16),
        jax.ShapeDtypeStruct((24, hc * width), jnp.float32),
    )

    def chain_loss(post, comb, output, streams, fn):
        mixed = mix_streams(post, comb, output, streams)
        mixes = stream_mixes(mixed, fn, 1e-6)
        return jnp.sum(jnp.sin(mixed.astype(jnp.float32))) + jnp.sum(mixes)

    with generation.assumed("sm103"), generation.routes() as taken, refusals.scope():
        lowered = lowered_for(jax.value_and_grad(chain_loss, argnums=(0, 1, 2, 3, 4)), specs, "sm103")
        compiled = lowered.compile()
        bins = assembled.binaries(compiled)
        fp32 = [p for p, dtype, _ in dot_precisions(
            jax.value_and_grad(chain_loss, argnums=(0, 1, 2, 3)), *specs[:4], specs[4])
            if dtype == jnp.float32]
    assert not declined_launches(compiled), declined_launches(compiled)
    assert any(r.choice is generation.Choice.STREAM_MIX and r.kernel == "rime" for r in taken), taken
    assert not any(r.choice is generation.Choice.MEMORY_BLEND for r in taken), taken
    calls = [(call.kind, call.name) for call in kernel_calls(lowered, unrun=True)]
    assert calls.count(("rime", "mhc_stream_mix")) == 2, calls
    rime_bins = [bin_info for bin_info in bins if bin_info.kind == "rime"]
    names = [bin_info.kernel for bin_info in rime_bins]
    assert any("_mhcmix_fwd_" in name for name in names), names
    assert any("_mhcmix_bwd_" in name for name in names), names
    assert all(bin_info.frame == 0 and bin_info.registers > 0 for bin_info in rime_bins), rime_bins
    # Verify Stage 5 `try_fuse_mhc_stream_mix_squares` fused `stream_mixes`'s per-row sum-of-squares into
    # the forward `rime.mhc_stream_mix` launch (2-tuple output: `(bf16[R, H*D], f32[R])`).
    walked = hlo.walk(hlo_module(compiled))
    fused_squares = [
        tuple(tuple(s.dimensions) for s in op.proto.shape.tuple_shapes)
        for op in hlo.instructions(walked)
        if op.opcode == "custom-call" and op.custom_call_target == "__rime$kernel"
        and len(op.proto.shape.tuple_shapes) == 2
        and tuple(op.proto.shape.tuple_shapes[0].dimensions) == (b * s, hc * width)
        and tuple(op.proto.shape.tuple_shapes[1].dimensions) == (b * s,)
    ]
    assert fused_squares, [
        (op.name, tuple(tuple(s.dimensions) for s in (op.proto.shape.tuple_shapes or (op.proto.shape,))))
        for op in hlo.instructions(walked)
        if op.opcode == "custom-call" and op.custom_call_target == "__rime$kernel"
    ]
    assert fp32 and all(p != (jax.lax.Precision.HIGHEST,) * 2 for p in fp32), fp32

    # Check 1 (`assert_as_exact`) against portable XLA from float64 truth at aligned (`64`) and unaligned
    # (`31`) widths, plus mixed-dtype promotion (`bf16` streams + `fp32` output -> `fp32`).
    rng = np.random.default_rng(20922)

    def mix_arm(kernel: str):
        def run(post, comb, output, streams):
            with rime_routes("sm103"), generation.chosen(stream_mix=kernel):
                return mix_streams(post, comb, output, streams)
        return jax.jit(with_gradients(run))

    for d in (64, 31):
        def draw(seed, width_d=d):
            r = np.random.default_rng(seed)
            post_np = r.uniform(0.1, 1.9, size=(2, 7, 4)).astype(np.float32)
            comb_np = np.asarray(jax.nn.softmax(r.normal(size=(2, 7, 4, 4)).astype(np.float32), axis=-1))
            out_np = r.normal(size=(2, 7, width_d)).astype(np.float32) * 0.4
            st_np = r.normal(size=(2, 7, 4, width_d)).astype(np.float32) * 0.4
            cot_np = r.normal(size=(2, 7, 4, width_d)).astype(np.float32) * 0.4
            return (jnp.asarray(post_np), jnp.asarray(comb_np), jnp.asarray(out_np, jnp.bfloat16),
                    jnp.asarray(st_np, jnp.bfloat16), jnp.asarray(cot_np, jnp.bfloat16))

        assert_as_exact(mix_arm("rime"), mix_arm("xla"), draw, f"mhc_stream_mix d={d}", seeds=32)

    # Forcing `memory_blend="rime"` leaves mixed-dtype mHC promotion alone; forcing `stream_mix="rime"`
    # refuses the narrowing combination explicitly (`KernelRefused`).
    from dew.nn.kernels.selection import KernelRefused

    mixed_args = (jnp.ones((2, 4, 4), jnp.float32),
                  jnp.broadcast_to(jnp.eye(4, dtype=jnp.float32), (2, 4, 4, 4)),
                  jnp.ones((2, 4, 16), jnp.float32), jnp.ones((2, 4, 4, 16), jnp.bfloat16))
    with rime_routes("sm103"), generation.chosen(memory_blend="rime"):
        mixed_f32 = mix_streams(*mixed_args)
    assert mixed_f32.dtype == jnp.float32, mixed_f32.dtype
    with pytest.raises(KernelRefused), rime_routes("sm103"), generation.chosen(stream_mix="rime"):
        mix_streams(*mixed_args)
    _check_mhc_stream_mix_explicit(rng)
