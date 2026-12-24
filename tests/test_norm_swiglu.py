"""`fused_seam` calls each fused norm and SiLU kernel; off a GPU the selectors take XLA's arithmetic.
Held to float64 (check 1), not bitwise to XLA: bf16 VJPs keep wider intermediates than its autodiff."""


import contextlib
import dataclasses
import functools
import math
import typing

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from arm_arithmetic import drawn_on_the_host
from generation_support import RIME_LAUNCHES
from jax.sharding import Mesh
from memory_blend_matrix import portable as blend_portable
from reference_error import assert_as_exact, assert_fp32_reduction_bound, equations, with_gradients
from sinkhorn_matrix import portable as sinkhorn_portable
from tuned import each_config

from dew._rime import composites
from dew.mesh import mesh_axes
from dew.nn import attention, norms
from dew.nn.activations import gated_product, packed_gated_product
from dew.nn.kernels import generation, mixed_sources, norm_swiglu, tuning, tuning_run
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

    with generation.assumed("sm103", interpreted=True), generation.chosen(gated_read="pallas"):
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
    """The read and its norm fused (`norm_swiglu.collapsed_rms_norm`), as `fused_seam` is."""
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


def rime_rows(program, name: str) -> set[tuple[int, ...]]:
    """The first operand's shape of each of Rime's `name` launches a traced program states (`rime.<name>`
    composites, `dew._rime.composites`): a launch's rows and their width."""
    return {each.invars[0].aval.shape for each in equations(program)
            if each.primitive.name == "composite" and each.params["name"] == f"rime.{name}"}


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
    """`activations.silu`, a declared tangent over a marked span the kernel's lowering runs as its body:
    Triton lowering (tests/test_gpu_numerics.py): a span it cannot take fails the launch (row 7371)."""
    from dew.nn import activations

    assert norm_swiglu.elementwise(activations.silu, (2, 3, 31))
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
        assert {(route.choice, route.kernel) for route in routes} == {("rms_norm", "pallas")}, routes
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
    """`KernelOp.variants` holds only configs proven here; wide rows are wider than a tile holds two of,
    narrow rows narrow enough for its tallest tiles."""
    # A step's launch over distinct rows: repeated rows give the output and input gradient one row's evidence.
    draw, shape = {"full step": (functools.partial(norm_operands, (24576, 1000), dtype, jnp.float32),
                                 "step of distinct rows"),
                   "wide rows": (functools.partial(norm_operands, (3, 4096), dtype, jnp.float32), (3, 4096)),
                   "narrow rows": (functools.partial(norm_operands, (4099, 256), dtype, jnp.float32),
                                   (4099, 256))}[operands]
    each_config_holds(kernel, norm_functions(dtype, offset=True, after_cast=True), draw,
                      ("y", "x", "scale"), SEEDS[shape])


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
    """`Realization.tile`: the custom rule, reading its input's shape, traced at the logical shape and
    retiled, not replayed at the tile's shape against the logical one's arrays."""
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


def test_a_norms_reverse_forms_its_cotangents_consumers_in_its_launch():
    """An injected seam's reverse and a collapsed read's with their streams' cotangent's consumers fused
    (`_rms_backward_call`'s and `_collapsed_backward_call`'s hook, the algebra pass's fill of a norm's hooked
    reverse): each output the consumers' arithmetic of the reverse's own cotangent, bitwise, its sides read
    at the cotangent's dimensions they span (a value a stream, a token's row, a row a stream and a value a
    token) in their own dtypes, stored as bf16 and fp32; the collapsed read's each stream's own tile, its
    streams' own cotangent not stored and its other cotangents its unhooked reverse's (each weight's a row's
    sum within its fp32 bound, in the tiles the hook's sides leave room for); a side spanning a
    leading dimension not first, laid on none of the reverse's rows, refused; timed at its key's shapes, each
    side's rows bucketed as the cotangent's. Row 15739: a collapsed read's hook whose sides follow named axes
    (`formed_rows.KINDS`), as a hyper-connection write's transpose reads them, every stream's tile at once
    (`formed_rows.AtOnce`): the next streams' cotangent mixed by its weights (`d prev[k] = sum_j comb[j, k]
    d next[j]`) formed in the launch and added to each stream's own, the mix never written, each side read
    across the parts (a pair's weights, a stream's parts, a row's columns, a value a row); one with a side
    following dimensions refused."""
    from dew.nn.kernels import formed_rows
    from dew.nn.kernels.selection import KernelRefused
    from dew.nn.kernels.templates.hooks import Hook, Side

    bf16, f32 = jnp.bfloat16, jnp.float32
    (x, branch, inject, scale), _ = injected_operands((2, 3, 4, 256), bf16)
    keys = jax.random.split(jax.random.key(17007), 4)
    weights = jax.random.normal(keys[0], (2, 3, 4), f32)
    other = jax.random.normal(keys[1], (2, 3, 4, 256), f32)
    rows = jax.random.normal(keys[2], (2, 3), f32)
    dy = jax.random.normal(keys[3], (2, 3, 4, 256), bf16)
    norm = norm_swiglu._norm(1e-6, bf16, offset=True, after_cast=False, scale=scale)

    def consumers(dx, weight, token, other, row):
        # The streams' cotangent's consumers as XLA writes them: its own, a weighted token's and another
        # product's terms summed in bf16, written bf16 and fp32.
        total = (dx.astype(bf16) + (weight * token.astype(f32)).astype(bf16)
                 + (other + 2 * row * dx.astype(bf16).astype(f32)).astype(bf16))
        return total, total.astype(f32)

    (stream, _), mean_square = norm_swiglu._rms_with_mean_square(x, branch, scale, None, norm, inject=inject)
    reverse = functools.partial(norm_swiglu._rms_backward_call, stream, scale, None, mean_square, dy, None,
                                norm, branch=branch)
    dstream, *_ = reverse()
    hook = Hook(consumers, (Side(weights, (0, 1, 2)), Side(branch, (0, 1, 3)), Side(other, (0, 1, 2, 3)),
                            Side(rows, (0, 1))))
    with tuning.seen() as seen:
        *_, fused = reverse(hook=hook, stored_as=("bfloat16", "float32"))
    want = consumers(dstream, weights[..., None], branch[..., None, :], other, rows[..., None, None])
    for got, expected in zip(fused, want, strict=True):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(expected))
    # Timed at its key's shapes: its sides' rows bucketed as every row operand's, so the launch the tuner
    # measures reads them as the call does.
    (launch,) = [each for each in seen if isinstance(each.op, norm_swiglu.RmsBackward)]
    arrays, fill = tuning_run.materialized(launch.op, launch.arguments)
    args, kwargs = fill(arrays)
    jax.block_until_ready(launch.op(*args, **kwargs))
    with pytest.raises(KernelRefused):
        reverse(hook=Hook(consumers, (Side(weights[0, 0], (2,)),)), stored_as=("float32",))

    # A collapsed read's reverse: the streams' cotangent each its weight times the read's, a tile a stream.
    (streams, pre, scale), _ = collapsed_operands((2, 3, 4, 256), bf16)
    norm = norm_swiglu._norm(1e-6, bf16, offset=True, after_cast=False, scale=scale)
    _, mean_square = norm_swiglu._collapsed_with_mean_square(streams, pre, scale, norm)
    dread, dy = (jax.random.normal(key, (2, 3, 256), bf16) for key in jax.random.split(keys[3]))
    reverse = functools.partial(norm_swiglu._collapsed_backward_call, streams, pre, scale, mean_square, dy,
                                dread, norm)
    dstreams, *others, _ = reverse()
    mixing = jax.random.split(jax.random.key(15739))
    comb = jax.random.normal(mixing[0], (2, 3, 4, 4), f32)
    after = jax.random.normal(mixing[1], (2, 3, 4, 256), bf16)

    def mixed(dstreams, comb, after, row, token):
        # Each stream's cotangent and the next streams' mixed at its weights' column, summed in fp32 in the
        # parts' order, gated by a token's value and shifted by its row, rounded to bf16, written fp32 too.
        made = tuple((dstreams[k].astype(f32) + token * sum(comb[j][k] * after[j].astype(f32)
                                                             for j in range(len(after))) + row).astype(bf16)
                     for k in range(len(dstreams)))
        return made, tuple(each.astype(f32) for each in made)

    parts = range(streams.shape[-2])
    cases = ((Hook(consumers, (Side(weights, (0, 1, 2)), Side(branch, (0, 1, 3)), Side(other, (0, 1, 2, 3)),
                               Side(rows, (0, 1)))),
              consumers(dstreams, weights[..., None], branch[..., None, :], other, rows[..., None, None])),
             (Hook(formed_rows.AtOnce(mixed), (
                 Side(comb, ("rows", "parts", "parts")), Side(after, ("rows", "parts", "columns")),
                 Side(branch, ("rows", "columns")), Side(rows, ("rows",)))),
              tuple(jnp.stack(each, axis=-2) for each in mixed(
                  tuple(dstreams[..., k, :] for k in parts),
                  tuple(tuple(comb[..., j, k, None] for k in parts) for j in parts),
                  tuple(after[..., j, :] for j in parts), branch, rows[..., None]))))
    for hook, want in cases:
        with tuning.seen() as seen:
            own, *hooked_others, fused = reverse(hook=hook, stored_as=("bfloat16", "float32"))
        assert own is None
        (dpre, dscale), (hooked_dpre, hooked_dscale) = others, hooked_others
        for got, expected in zip((*fused, hooked_dscale), (*want, dscale), strict=True):
            np.testing.assert_array_equal(np.asarray(got), np.asarray(expected))
        # Each weight's cotangent a row's sum, its stream times the read's over the features, in the tiles
        # the launch's live operands leave room for (its sides among them): reassociated within its bound,
        # each read's cotangent within a bf16 rounding of its stream's over its weight.
        read = np.max(np.abs(np.asarray(dstreams, np.float64)) / np.asarray(pre, np.float64)[..., None],
                      axis=-2)
        terms = np.abs(np.asarray(streams, np.float64)) * read[..., None, :] * (1 + 2.0 ** -7)
        assert_fp32_reduction_bound(hooked_dpre, dpre, np.sum(terms, axis=-1), terms=streams.shape[-1])
        (launch,) = [each for each in seen if isinstance(each.op, norm_swiglu.RmsBackward)]
        arrays, fill = tuning_run.materialized(launch.op, launch.arguments)
        args, kwargs = fill(arrays)
        jax.block_until_ready(launch.op(*args, **kwargs))
    for refused in (Hook(consumers, (Side(rows[0], (1,)),)), Hook(formed_rows.AtOnce(mixed), (
            Side(comb, ("rows", "parts", "parts")), Side(rows, (0, 1))))):
        with pytest.raises(KernelRefused):
            reverse(hook=refused, stored_as=("float32",))


def test_a_write_transposes_hook_sums_its_outputs_over_the_streams_and_along_each_streams_row():
    """A hyper-connection write's transpose fused in a collapsed read's reverse (`_collapsed_backward_call`'s
    hook of named sides taking every stream's tile at once, `formed_rows.AtOnce`, its outputs
    `formed_rows.Row` and `RowSums`): the branch's cotangent, each stream's times its weight summed over the
    streams in fp32 and rounded once to bf16, bitwise; each weight's, its stream's against the branch summed
    along the row in fp32, within that sum's reassociation bound."""
    from dew.nn.kernels import formed_rows
    from dew.nn.kernels.templates.hooks import Hook, Side

    bf16, f32 = jnp.bfloat16, jnp.float32
    (streams, pre, scale), _ = collapsed_operands((2, 3, 4, 256), bf16)
    norm = norm_swiglu._norm(1e-6, bf16, offset=True, after_cast=False, scale=scale)
    _, mean_square = norm_swiglu._collapsed_with_mean_square(streams, pre, scale, norm)
    keys = jax.random.split(jax.random.key(17549), 4)
    dread, dy, branch = (jax.random.normal(key, (2, 3, 256), bf16) for key in keys[:3])
    post = jax.random.normal(keys[3], (2, 3, 4), f32)
    reverse = functools.partial(norm_swiglu._collapsed_backward_call, streams, pre, scale, mean_square, dy,
                                dread, norm)
    dstreams, *_ = reverse()
    parts = range(streams.shape[-2])

    def written(dstreams, post, branch):
        return (tuple((post[k] * dstreams[k].astype(f32)).astype(bf16) for k in parts),
                tuple(dstreams[k].astype(f32) * branch for k in parts))

    *_, (dbranch, dpost) = reverse(hook=Hook(formed_rows.AtOnce(written), (Side(post, ("rows", "parts")),
                                                                         Side(branch, ("rows", "columns")))),
                                   stored_as=(formed_rows.Row("bfloat16"), formed_rows.RowSums("float32")))
    terms, sums = written(tuple(dstreams[..., k, :] for k in parts), tuple(post[..., k, None] for k in parts),
                          branch.astype(f32))
    np.testing.assert_array_equal(np.asarray(dbranch), np.asarray(functools.reduce(
        jnp.add, (each.astype(f32) for each in terms)).astype(bf16)))
    exact = np.stack([np.sum(np.asarray(each, np.float64), axis=-1) for each in sums], axis=-1)
    magnitudes = np.stack([np.sum(np.abs(np.asarray(each, np.float64)), axis=-1) for each in sums], axis=-1)
    assert_fp32_reduction_bound(dpost, exact, magnitudes, terms=branch.shape[-1])


@RIME_LAUNCHES
@pytest.mark.mesh(devices=4)
def test_a_swiglu_split_by_an_explicit_data_axis_beside_an_auto_axis_takes_its_kernel_by_its_placement():
    """A bf16 SwiGLU's operands split by an Explicit data axis of two beside an Auto tensor axis of two, no
    logical axes named, on an H100: Rime's launch takes them, placed as their type places them, the Auto
    axis whole in its map (`row_maps.shard_spec`), where its admission refused them before any shard was
    mapped (row 17873)."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    mesh = Mesh(np.asarray(jax.devices()[:4]).reshape(2, 2), ("data", "tensor"),
                axis_types=(AxisType.Explicit, AxisType.Auto))
    gate, up = (jax.device_put(jnp.ones((32, 256), jnp.bfloat16), NamedSharding(mesh, PartitionSpec("data")))
                for _ in range(2))
    with jax.set_mesh(mesh), generation.assumed("sm90"):
        assert norm_swiglu.swiglu_kernel("rime", gate, up) == "rime"


@RIME_LAUNCHES
@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("packed", [False, True], ids=["its gate and up", "their packed pair"])
def test_a_swiglu_placed_by_its_type_outside_a_mesh_context_runs_each_devices_rows(packed):
    """A bf16 SwiGLU's `[batch, sequence, features]` operands split along their sequence by an Explicit axis
    of two (`P(None, 'data', None)`, the packed pair's whole) and placed outside any mesh's context, its
    kernel named (`gated_product`, `packed_gated_product`), traced for an H100: its admission and its launch
    read the mesh their type places them on (`sharding.typed_mesh`), each device's 2 x 8 rows its own
    launch, where its launch flattened the batch and the split sequence of the operands whole, which their
    sharding refuses (row 17924)."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    mesh = Mesh(np.asarray(jax.devices()[:2]), ("data",), axis_types=(AxisType.Explicit,))
    gate, up = (jnp.ones((2, 16, 256), jnp.bfloat16) for _ in range(2))
    split = NamedSharding(mesh, PartitionSpec(None, "data", None))
    with generation.assumed("sm90"):
        if packed:
            pair = jax.device_put(jnp.stack([gate, up], axis=-2), NamedSharding(
                mesh, PartitionSpec(None, "data", None, None)))
            assert norm_swiglu.packed_swiglu_kernel("rime", pair) == "rime"
            program = jax.make_jaxpr(packed_gated_product("swiglu", implementation="rime"))(pair)
        else:
            gate, up = (jax.device_put(each, split) for each in (gate, up))
            assert norm_swiglu.swiglu_kernel("rime", gate, up) == "rime"
            program = jax.make_jaxpr(gated_product("swiglu", implementation="rime"))(gate, up)
    rows = {shape[0] for shape in rime_rows(program, "swiglu")}
    assert rows == {16}, rows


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


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("packed", [False, True], ids=["its gate and up", "their packed pair"])
def test_a_swiglu_of_partial_sums_runs_on_their_sums_through_its_public_product(packed):
    """A SwiGLU (`gated_product`, `packed_gated_product`) of each device's partial sums of its operands
    (`_gated_operands`' "unreduced", fp32 products of small integers) and its pullback to their factors are
    those of its operands' sums, bitwise: its operands' sums taken first, whichever its dispatch runs
    (`sharding.sums_taken`), where its XLA program's nonlinear arithmetic on partial sums raised (row
    17929)."""
    mesh, factors = _split_products(jnp.float32, values=True)
    product = packed_gated_product("swiglu") if packed else gated_product("swiglu")

    def loss(x, w, form):
        pair, gate, up = _gated_operands(x, w, form)
        y = product(pair) if packed else product(gate, up)
        return jnp.sum(y * y)

    with jax.set_mesh(mesh):
        pulled = {form: jax.jit(jax.value_and_grad(loss, argnums=(0, 1)), static_argnums=2)(
            *factors, form) for form in ("unreduced", "summed")}
    for got, want in zip(*(jax.tree.leaves(pulled[form]) for form in ("unreduced", "summed")), strict=True):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


@RIME_LAUNCHES
@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("form", ["unreduced", "reduced"])
def test_a_swiglus_kernel_takes_operands_holding_sums_and_differentiates_them(form):
    """A bf16 SwiGLU's gate and up and its packed pair (`_gated_operands`), each device's partial sums or
    their sums typed `reduced`, traced for an H100 with their pullback: their kernels take them
    (`swiglu_kernel`, `packed_swiglu_kernel`), partial sums summed first and reduced ones as they are, and
    launch, where their admission handed both to XLA's program (row 17929's review)."""
    mesh, factors = _split_products(jnp.bfloat16, values=False)
    chosen = {}

    def pulled(x, w):
        pair, gate, up = _gated_operands(x, w, form)
        chosen["packed"] = norm_swiglu.packed_swiglu_kernel("rime", pair)
        chosen["pair"] = norm_swiglu.swiglu_kernel("rime", gate, up)

        def loss(pair, gate, up):
            packed = packed_gated_product("swiglu", implementation="rime")(pair)
            plain = gated_product("swiglu", implementation="rime")(gate, up)
            return jnp.sum(packed.astype(jnp.float32) + plain.astype(jnp.float32))

        return jax.grad(loss, argnums=(0, 1, 2))(pair, gate, up)

    with jax.set_mesh(mesh), generation.assumed("sm90"):
        program = jax.make_jaxpr(pulled)(*factors)
    assert chosen == {"packed": "rime", "pair": "rime"}, chosen
    assert rime_rows(program, "swiglu"), program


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
def test_a_norm_of_partial_sums_is_its_sums_norm():
    """An unweighted and a weighted RMS norm (`norms.unweighted_rmsnorm`, `rms_normalized`) on XLA's program
    of each device's partial sums of a product over the data axis (`_gated_operands`' "unreduced" gate, fp32
    small integers) are their sums' norms, bitwise: every public row operation takes its operands' sums
    before it chooses its kernel or XLA's program (`sharding.sums_first`), where XLA's program squared the
    partial sums and raised (row 17929's review)."""
    mesh, factors = _split_products(jnp.float32, values=True)

    def normed(x, w, form):
        _, gate, _ = _gated_operands(x, w, form)
        scale = jnp.ones(gate.shape[-1:], jnp.float32)
        return (norms.unweighted_rmsnorm(gate, 1e-6, implementation="xla"),
                rms_normalized(gate, scale, 1e-6, jnp.float32, scale_offset=False, scale_after_cast=False,
                               fp32_statistics=True, implementation="xla"))

    with jax.set_mesh(mesh):
        got, want = (jax.jit(normed, static_argnums=2)(*factors, form) for form in ("unreduced", "summed"))
    for found, expected in zip(got, want, strict=True):
        np.testing.assert_array_equal(np.asarray(found), np.asarray(expected))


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
                for implementation in ("pallas", "xla")}
    for found, expected in zip(jax.tree.leaves(got), jax.tree.leaves(want), strict=True):
        np.testing.assert_array_equal(np.asarray(found), np.asarray(expected))
    assert placed["pallas"] == placed["xla"], placed


@pytest.mark.mesh(devices=2)
def test_a_sinkhorn_and_a_lanes_blend_of_partial_sums_are_their_sums():
    """A softmax Sinkhorn of each device's partial sums of its logits (`hyper_connections.softmax_sinkhorn`)
    and a memory pass's lanes blend of partial lanes and total (`pass_rules._blended_lanes`), each a product
    over the data axis (`_contracted`'s "unreduced", fp32 small integers), on XLA's program, are those of
    their sums, bitwise: each dispatch takes its operands' sums before it chooses its kernel or XLA's program
    (`sharding.sums_first`), where XLA's softmax of partial sums raised (row 17929's review)."""
    from dew.nn import hyper_connections, pass_rules

    mesh, (x, w) = _split_products(jnp.float32, values=True)

    def read(x, w, form):
        logits = _contracted("tk,kij->tij", form, x, w[:, 0, :16].reshape(-1, 4, 4) / 64)
        lanes = jnp.moveaxis(_contracted("tk,kld->tld", form, x, w), 1, 0)
        total = _contracted("tk,kd->td", form, x, w[:, 1])
        mixing, rate = jnp.full((x.shape[0], 2, 2), 0.5), jnp.full((x.shape[0], 2), 0.25)
        return (hyper_connections.softmax_sinkhorn(logits, 3, 1e-6),
                pass_rules._blended_lanes(lanes, mixing, rate, total, None))

    with jax.set_mesh(mesh):
        got, want = (jax.jit(read, static_argnums=2)(x, w, form) for form in ("unreduced", "summed"))
    for found, expected in zip(got, want, strict=True):
        np.testing.assert_array_equal(np.asarray(found), np.asarray(expected))


@pytest.mark.mesh(devices=2)
def test_a_reads_operand_passed_twice_reaches_it_as_one_value():
    """A public read's ingress (`sharding.whole_first`) of one operand passed twice, each device's partial
    sums or their sums typed `reduced` (`_contracted`'s forms): the read finds both one value, as its caller
    passed them (`attention_residuals.anchored_departure`'s partial source's state and its `state`, which
    its fused shift reads as one), where each was summed or retyped apart and the read lost its fused
    shift (row 17929's review)."""
    from dew.nn.sharding import whole_first

    mesh, (x, w) = _split_products(jnp.float32, values=True)
    found = []

    @whole_first
    def read(state, *, again):
        found.append(state is again)
        return state

    with jax.set_mesh(mesh):
        for form in ("unreduced", "reduced"):
            jax.eval_shape(lambda x, w, form=form: read(state := _contracted("tk,kd->td", form, x, w[:, 0]),
                                                         again=state), x, w)
    assert found == [True, True], found


@pytest.mark.mesh(devices=4)
def test_a_mixed_reads_reduced_sources_beside_replicated_queries_read_alike_on_both_routes():
    """A mixture read (`mixed_sources.mixed_sources`) of sources typed `reduced` over the data axis
    (`_contracted`'s "reduced", fp32 small integers), their tokens split on an Explicit batch axis beside it,
    its row weights and queries replicated: its operands retyped whole on every device as the read takes
    them (`sharding.whole_first`, every public read's ingress), its walks' map (`rows_per_shard`,
    interpreted) and XLA's program place its departure and its sources' cotangents alike, each reading the
    departure of the sources' sums bitwise, called in the mesh's context or outside it on sources already
    placed, where XLA's program refused the replicated queries beside reduced sources (row 17929's
    review)."""
    mesh, (x, w) = _split_products(jnp.float32, values=True, batch=True)
    rng = np.random.default_rng(17929)
    at, queries = (jnp.asarray(rng.uniform(size=shape), jnp.float32) for shape in ((2,), (2, 128)))

    def run(x, w, *, interpret, form="reduced"):
        def read(*sources):
            (out,) = mixed_sources.mixed_sources(sources, at, queries, kind="mixture", starts=(1.0, 1.0),
                                                 norm_eps=1e-6, scaled=True, interpret=interpret)
            return out

        sources = tuple(_contracted("tk,kd->td", form, x, w[:, part]) for part in (0, 1))
        return read(*sources), jax.grad(lambda *each: jnp.sum(read(*each)), argnums=(0, 1))(*sources)

    routes = {"walked": True, "portable": None}
    with jax.set_mesh(mesh):
        specs = {name: [each.sharding.spec for each in jax.tree.leaves(
            jax.eval_shape(functools.partial(run, interpret=route), x, w))] for name, route in routes.items()}
        read = {(name, form): jax.jit(lambda x, w, route=route, form=form: run(
            x, w, interpret=route, form=form)[0])(x, w) for name, route in routes.items()
                for form in ("reduced", "summed")}
        sources = jax.jit(lambda x, w: tuple(_contracted("tk,kd->td", "reduced", x, w[:, part])
                                             for part in (0, 1)))(x, w)
    # Sources already placed, read outside the mesh's context.
    outside = {name: jax.jit(lambda *each, route=route: mixed_sources.mixed_sources(
        each, at, queries, kind="mixture", starts=(1.0, 1.0), norm_eps=1e-6, scaled=True,
        interpret=route)[0])(*sources) for name, route in routes.items()}
    assert specs["walked"] == specs["portable"], specs
    for name in routes:
        for got in (read[name, "reduced"], outside[name]):
            np.testing.assert_array_equal(np.asarray(got), np.asarray(read[name, "summed"]))


@pytest.mark.mesh(devices=4)
@pytest.mark.parametrize("packed", [False, True], ids=["its gate and up", "their packed pair"])
def test_a_swiglu_split_by_its_type_beside_logical_features_runs_each_devices_rows(packed):
    """A bf16 SwiGLU's `[tokens, features]` operands split along their tokens by an Explicit data axis of two
    beside an Auto tensor axis of two, the logical axes naming their features alone (`activation_mlp`, the
    tensor axis's), traced for an H100: its map splits each device's tokens by their type and its features
    by their logical axes, 16 rows of 128 features a launch, the packed pair as its gate and up do
    (`whole_rows`), where the packed pair's map read the logical axes alone and gathered every device's
    tokens (row 17935)."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    mesh = Mesh(np.asarray(jax.devices()[:4]).reshape(2, 2), ("data", "tensor"),
                axis_types=(AxisType.Explicit, AxisType.Auto))
    gate, up = (jnp.ones((32, 256), jnp.bfloat16) for _ in range(2))
    axes = (None, "activation_mlp")
    with jax.set_mesh(mesh), generation.assumed("sm90"):
        if packed:
            pair = jax.device_put(jnp.stack([gate, up], axis=-2),
                                  NamedSharding(mesh, PartitionSpec("data", None, None)))
            program = jax.make_jaxpr(fused_packed(axes=axes))(pair)
        else:
            split = NamedSharding(mesh, PartitionSpec("data"))
            gate, up = (jax.device_put(each, split) for each in (gate, up))
            program = jax.make_jaxpr(fused_swiglu(axes=axes))(gate, up)
    launched = rime_rows(program, "swiglu")
    assert launched == ({(16, 256)} if packed else {(16, 128)}), launched


@pytest.mark.mesh(devices=4)
def test_a_norm_moves_the_feature_split_without_losing_the_sequence_shards():
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    from dew.nn.sharding import RESIDUAL

    mesh = Mesh(np.asarray(jax.devices()[:4]).reshape(2, 2), ("sequence", "tensor"),
                axis_types=(AxisType.Auto, AxisType.Explicit))
    with jax.set_mesh(mesh), generation.assumed("sm90"), tuning.seen() as seen:
        place = NamedSharding(mesh, PartitionSpec(None, None, "tensor"))
        x = jax.ShapeDtypeStruct((2, 6, 4096), jnp.bfloat16, sharding=place)
        w = jax.ShapeDtypeStruct((4096,), jnp.float32, sharding=NamedSharding(mesh, PartitionSpec()))
        jax.eval_shape(functools.partial(rms_normalized, epsilon=1e-6, dtype=x.dtype, scale_offset=False,
                                         scale_after_cast=False, fp32_statistics=True,
                                         implementation="pallas", axes=RESIDUAL), x, w)
    assert {c.arguments.args[0].shape for c in seen if isinstance(c.op, norm_swiglu.RmsForward)} == {
        (3, 4096)}


@RIME_LAUNCHES
@pytest.mark.mesh(devices=8)
def test_a_packed_swiglu_splits_the_rows_left_after_an_explicit_split():
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    mesh = Mesh(np.asarray(jax.devices()[:8]).reshape(2, 2, 2), ("data", "fsdp", "tensor"),
                axis_types=(AxisType.Auto, AxisType.Auto, AxisType.Explicit))
    with jax.set_mesh(mesh), generation.assumed("sm90"), generation.chosen(swiglu="rime"):
        placement = NamedSharding(mesh, PartitionSpec("tensor", None, None))
        pair = jax.ShapeDtypeStruct((4, 2, 256), jnp.bfloat16, sharding=placement)
        product = packed_gated_product("swiglu", axes=("activation_batch", "activation_mlp"))
        program = jax.make_jaxpr(product)(pair)
    rows = [e.params["in_specs"][0].partitions[0] for e in equations(program)
            if e.primitive.name == "shard_map"]
    assert rows and all(set(mesh_axes(entry)) == {"tensor", "data"} for entry in rows)
    assert rime_rows(program, "swiglu") == {(1, 512)}, program


@pytest.mark.mesh(devices=4)
@pytest.mark.parametrize("packed", [False, True], ids=["its gate and up", "their packed pair"])
def test_a_swiglus_map_keeps_its_rows_in_the_batch_rules_order(packed):
    """A bf16 SwiGLU's `[tokens, features]` operands split along their tokens by an Explicit data axis of two
    beside an Auto fsdp axis of two, the logical axes naming the batch rule's `('data', 'fsdp')` on their
    tokens, traced for an H100: its map splits each device's tokens in the rule's order, the data axis
    first as their type already places them (`sharding.ordered_axes`), the packed pair as its gate and up
    do, where it put the fsdp axis first, an exchange of every shard of rows already placed (row 17940)."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    mesh = Mesh(np.asarray(jax.devices()[:4]).reshape(2, 2), ("data", "fsdp"),
                axis_types=(AxisType.Explicit, AxisType.Auto))
    gate, up = (jnp.ones((32, 256), jnp.bfloat16) for _ in range(2))
    axes = ("activation_batch", "activation_mlp")
    with jax.set_mesh(mesh), generation.assumed("sm90"):
        if packed:
            pair = jax.device_put(jnp.stack([gate, up], axis=-2),
                                  NamedSharding(mesh, PartitionSpec("data", None, None)))
            program = jax.make_jaxpr(fused_packed(axes=axes))(pair)
        else:
            split = NamedSharding(mesh, PartitionSpec("data"))
            gate, up = (jax.device_put(each, split) for each in (gate, up))
            program = jax.make_jaxpr(fused_swiglu(axes=axes))(gate, up)
    rows = [each.params["in_specs"][0].partitions[0] for each in equations(program)
            if each.primitive.name == "shard_map"]
    assert rows and all(entry == ("data", "fsdp") for entry in rows), rows


@pytest.mark.mesh(devices=4)
def test_a_collapsed_reverse_forms_its_streams_from_a_mix_as_the_reverse_of_the_mixed_streams():
    """Row 15739: a collapsed norm's forward and reverse forming its streams in their launches from a
    hyper-connection's mix (`_collapsed_with_mean_square`'s and `_collapsed_backward_call`'s `formed`,
    `formed_rows.formed_sides`: the streams it mixes a stream's parts side by side, its weights a pair of
    streams', its output's weight a stream's and the output a row's columns), each tile formed as a launch
    reads it, rounded as `hyper_connections.mix_streams` rounds its terms: the read, its norm and the mean
    squares, and the streams' and the weight's cotangents bitwise those of the launches reading the mixed
    streams whole, `pre`'s (each stream times the read's summed over the features, in the tiles the formed
    launch's live operands leave room for) within the fp32 reduction bound, the reverse alone and with its
    cotangent's consumers fused (`hook`); a formed operand of no stream's parts side by side refused, the
    launch laying its rows by none. The write's streams and their squares (`formed_statistics`, the mix
    written once beside each token's sum of its rounded streams' squares) and, given the next site's map
    (`table`), its product with them, its launch interpreted and XLA's arm, the latter too over a mesh
    splitting the tokens (Auto, no axes stated: XLA's program partitions itself, no map of whole rows),
    chosen or named, and over an Explicit mesh splitting the streams' features or their tokens, named (row
    17621: its sides read on their own axes, no stream's parts merged with its split features nor its split
    tokens flattened, the mix handed a launch's rank-2 tiles, each token's weight its own; one token's, no
    row axis, its one row); its consumers' plain output stated by its layout (`formed_rows.Tile`) as by its
    dtype: the streams bitwise the mix's, the squares and the map's product within the fp32 reduction bound
    of float64's; of no tokens, empty streams and squares (XLA's arm, the rows' extents stated, none
    inferred from an empty row)."""
    from dew.nn.kernels import formed_rows
    from dew.nn.kernels.selection import KernelRefused
    from dew.nn.kernels.templates.hooks import Hook, Side
    from dew.nn.precision import rounded_to

    bf16, f32 = jnp.bfloat16, jnp.float32
    (old, pre, scale), _ = collapsed_operands((2, 3, 4, 256), bf16)
    *lead, parts, width = old.shape
    keys = jax.random.split(drawn_key(40, 0), 6)
    comb = jax.nn.softmax(jax.random.normal(keys[0], (*lead, parts, parts)), axis=-1)
    post = jax.nn.sigmoid(jax.random.normal(keys[1], (*lead, parts)))
    out = jax.random.normal(keys[2], (*lead, width)).astype(bf16)
    dread, dy = (jax.random.normal(key, (*lead, width), bf16) for key in keys[3:5])
    weight = jax.random.normal(keys[5], (width,), f32)

    def mixed(streams, comb, post, out):
        # Stream k: post_k out + sum_j comb[j, k] streams_j, the sum in fp32, each term and the weights in the
        # streams' dtype, rounded explicitly (`rounded_to`), which no excess-precision cast elides.
        dtype = streams[0].dtype

        def weighted(weight, value):
            return rounded_to(weight.astype(f32), dtype) * value.astype(f32)

        def stream(k):
            total = weighted(comb[0][k], streams[0])
            for j in range(1, parts):
                total = total + weighted(comb[j][k], streams[j])
            # Its weight a row's own as a launch's rank-2 tile holds it, `[rows, 1]`: its rows' first column.
            written = rounded_to(weighted(post[k][:, 0, None], out), dtype)
            return rounded_to(written + rounded_to(total, dtype), dtype).astype(dtype)

        return tuple(stream(k) for k in range(parts))

    def rowed(value, extents: int):
        return value.reshape(-1, *value.shape[value.ndim - extents:])

    streams = jnp.stack(mixed(tuple(rowed(old, 2)[:, j, :] for j in range(parts)),
                              tuple(tuple(rowed(comb, 2)[:, j, k, None] for k in range(parts))
                                    for j in range(parts)),
                              tuple(rowed(post, 1)[:, k, None] for k in range(parts)), rowed(out, 1)),
                        axis=-2).reshape(old.shape)
    formed = Hook(mixed, (Side(old, ("rows", "parts", "columns")), Side(comb, ("rows", "parts", "parts")),
                          Side(post, ("rows", "parts")), Side(out, ("rows", "columns"))))
    norm = norm_swiglu._norm(1e-6, bf16, offset=True, after_cast=False, scale=scale)
    read, mean_square = norm_swiglu._collapsed_with_mean_square(streams, pre, scale, norm)
    formed_read = norm_swiglu._collapsed_with_mean_square(None, pre, scale, norm, formed=formed)
    whole = jax.tree.leaves((read, mean_square))
    for found, expected in zip(jax.tree.leaves(formed_read), whole, strict=True):
        np.testing.assert_array_equal(np.asarray(found), np.asarray(expected))
    consumers = Hook(lambda dx, weight: (dx.astype(f32) * weight,), (Side(weight, (3,)),))
    # Each stream's term of `pre`'s cotangent at most its magnitude times the read's cotangent.
    alone = norm_swiglu._collapsed_backward_call(streams, pre, scale, mean_square, dy, dread, norm)
    read = np.max(np.abs(np.asarray(alone[0], np.float64)) / np.asarray(pre, np.float64)[..., None], axis=-2)
    terms = np.abs(np.asarray(streams, np.float64)) * read[..., None, :] * (1 + 2.0 ** -7)
    magnitudes = np.sum(terms, axis=-1)
    for hooked in ({}, {"hook": consumers, "stored_as": ("float32",)},
                   {"hook": consumers, "stored_as": (formed_rows.Tile("float32"),)}):
        want = norm_swiglu._collapsed_backward_call(streams, pre, scale, mean_square, dy, dread, norm,
                                                    **hooked)
        got = norm_swiglu._collapsed_backward_call(None, pre, scale, mean_square, dy, dread, norm,
                                                   formed=formed, **hooked)
        assert_fp32_reduction_bound(got[1], want[1], magnitudes, terms=width)
        for found, expected in zip(jax.tree.leaves((got[0], *got[2:])), jax.tree.leaves((want[0], *want[2:])),
                                   strict=True):
            np.testing.assert_array_equal(np.asarray(found), np.asarray(expected))
    with pytest.raises(KernelRefused):
        norm_swiglu._collapsed_backward_call(None, pre, scale, mean_square, dy, dread, norm,
                                             formed=Hook(mixed, (Side(out, ("rows", "columns")),)))
    squares = np.sum(np.square(np.asarray(streams, np.float64)), axis=(-2, -1))
    # The next site's map (`stream_mixes`' `fn`), a row a mix over a token's streams flattened.
    table = jax.random.normal(drawn_key(41, 0), (24, parts * width), f32)
    flat = np.asarray(streams, np.float64).reshape(*lead, parts * width)
    products = flat @ np.asarray(table, np.float64).T
    bounds = np.abs(flat) @ np.abs(np.asarray(table, np.float64)).T
    # One token's streams, no row axis: the mix handed one row's tiles, as a launch lays them.
    first = (0,) * len(lead)
    one = Hook(mixed, tuple(Side(side.value[first], side.axes) for side in formed.sides))
    for each in ("auto", "xla"):
        written, summed = norm_swiglu.formed_statistics(one, dtype=bf16, implementation=each)
        np.testing.assert_array_equal(np.asarray(written), np.asarray(streams[first]))
        assert_fp32_reduction_bound(summed, squares[first], squares[first], terms=parts * width)
    walked = functools.partial(norm_swiglu._written_statistics, formed, 0, out=bf16, kernel="pallas",
                               interpret=True)
    for written, summed, *mapped in (walked(None), walked(table),
                                     norm_swiglu.formed_statistics(formed, dtype=bf16, table=table),
                                     *_split_statistics(formed, table)):
        np.testing.assert_array_equal(np.asarray(written), np.asarray(streams))
        assert_fp32_reduction_bound(summed, squares, squares, terms=parts * width)
        for found in mapped:
            assert_fp32_reduction_bound(found, products, bounds, terms=parts * width)
    none = Hook(mixed, tuple(Side(side.value[:0], side.axes) for side in formed.sides))
    written, summed, mapped = norm_swiglu.formed_statistics(none, dtype=bf16, table=table)
    assert (written.shape, summed.shape, mapped.shape) == (
        (0, *lead[1:], parts, width), (0, *lead[1:]), (0, *lead[1:], table.shape[0]))


def _split_statistics(formed, table) -> list:
    """`formed`'s streams, squares and product with the next site's map `table` on XLA's arm over a mesh
    splitting the tokens (Auto, no axes stated), as chosen and as named, and over an Explicit mesh splitting
    the features (each side's where it holds a row's columns, replicated elsewhere), the tokens (each side's
    first row axis) or the streams' parts (each side's first parts axis, row 17677), named."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec
    from sharded import collectives

    from dew.nn.kernels.templates.hooks import Hook, Side

    bf16 = jnp.bfloat16
    mesh = Mesh(np.asarray(jax.devices()[:2]), ("data",), axis_types=(AxisType.Auto,))
    with jax.set_mesh(mesh):
        tokens = NamedSharding(mesh, PartitionSpec("data"))
        placed = Hook(formed.fn, tuple(Side(jax.device_put(side.value, tokens), side.axes)
                                       for side in formed.sides))
        split = [norm_swiglu.formed_statistics(placed, dtype=bf16, table=table, implementation=each)
                 for each in ("auto", "xla")]
    features = Mesh(np.asarray(jax.devices()[:2]), ("model",), axis_types=(AxisType.Explicit,))
    with jax.set_mesh(features):
        def featured(side):
            spec = (*(None,) * (side.value.ndim - 1), "model") if side.axes[-1] == "columns" else ()
            return Side(jax.device_put(side.value, NamedSharding(features, PartitionSpec(*spec))), side.axes)

        featured_sides = tuple(map(featured, formed.sides))
        featured_statistics = norm_swiglu.formed_statistics(Hook(formed.fn, featured_sides), dtype=bf16,
                                                            table=table, implementation="xla")
        split.append(featured_statistics)

        # Each side its streams' parts split where it holds them (row 17677), its features whole.
        def parted(side):
            if "parts" not in side.axes:
                return side
            at = side.value.ndim - len(side.axes) + side.axes.index("parts")
            placed = NamedSharding(features, PartitionSpec(*(None,) * at, "model"))
            return Side(jax.device_put(side.value, placed), side.axes)

        parted_sides = tuple(map(parted, formed.sides))
        parted_statistics = norm_swiglu.formed_statistics(Hook(formed.fn, parted_sides), dtype=bf16,
                                                          table=table, implementation="xla")
        split.append(parted_statistics)

        # Each token's squares summed where its parts are whole, before they are split again: no sum
        # between devices (row 17727).
        def statistics(*values):
            sides = tuple(Side(value, side.axes) for value, side in zip(values, parted_sides, strict=True))
            return norm_swiglu.formed_statistics(Hook(formed.fn, sides), dtype=bf16, implementation="xla")

        moved = collectives(jax.jit(statistics).lower(*(side.value for side in parted_sides)).compile())
        assert not [op for op, _ in moved if op == "all-reduce"], moved
        # The streams placed replicated, a branch of a row's columns alone feature-split: the streams formed
        # keep the branch's split.
        held = next(side for side in formed.sides if side.axes[-2:] == ("parts", "columns"))
        replicated = Side(jax.device_put(held.value, NamedSharding(features, PartitionSpec())), held.axes)
        branched_sides = tuple(replicated if side is held else featured(side) for side in formed.sides)
        branched_statistics = norm_swiglu.formed_statistics(Hook(formed.fn, branched_sides), dtype=bf16,
                                                            implementation="xla")
        split.append(branched_statistics)
    batch = Mesh(np.asarray(jax.devices()[:2]), ("data",), axis_types=(AxisType.Explicit,))
    with jax.set_mesh(batch):
        rowed = tuple(Side(jax.device_put(side.value, NamedSharding(batch, PartitionSpec("data"))), side.axes)
                      for side in formed.sides)
        split.append(norm_swiglu.formed_statistics(Hook(formed.fn, rowed), dtype=bf16, table=table,
                                                   implementation="xla"))
    # The streams placed as the side holding their parts lies, each split as it was split; a branch's split
    # features kept where the streams' own are whole.
    at = formed.sides.index(held)
    for sides, (written, *_) in ((featured_sides, featured_statistics), (parted_sides, parted_statistics)):
        assert _spec(written) == _spec(sides[at].value), (_spec(written), sides)
    branch = any(side.axes == ("rows", "columns") for side in formed.sides)
    branched = branched_statistics[0]
    assert _spec(branched)[-1] == ("model" if branch else None), _spec(branched)
    split.append(_overlapped_statistics(formed, held, branch))
    return split


def _overlapped_statistics(formed, held, branch: bool) -> tuple:
    """`formed`'s streams and squares on XLA's arm over a 2 x 2 Explicit mesh, its parts split over both
    axes and a branch of a row's columns its features over one: the streams' parts split again over the
    other alone, their features the branch's (row 17677)."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    from dew.nn.kernels.templates.hooks import Hook, Side

    mesh = Mesh(np.asarray(jax.devices()[:4]).reshape(2, 2), ("fsdp", "tensor"),
                axis_types=(AxisType.Explicit,) * 2)
    with jax.set_mesh(mesh):
        def overlapped(side):
            if side is held:
                at = side.value.ndim - len(side.axes) + side.axes.index("parts")
                spec = PartitionSpec(*(None,) * at, ("fsdp", "tensor"))
            elif side.axes == ("rows", "columns"):
                spec = PartitionSpec(*(None,) * (side.value.ndim - 1), "tensor")
            else:
                return side
            return Side(jax.device_put(side.value, NamedSharding(mesh, spec)), side.axes)

        sides = tuple(map(overlapped, formed.sides))
        written, summed = norm_swiglu.formed_statistics(Hook(formed.fn, sides), dtype=jnp.bfloat16,
                                                        implementation="xla")
    want = ("fsdp", "tensor") if branch else (("fsdp", "tensor"), None)
    assert _spec(written)[-2:] == want, _spec(written)
    return written, summed


def _spec(x) -> tuple:
    """`x`'s placement's partitions, one a dimension."""
    spec = tuple(jax.typeof(x).sharding.spec)
    return (*spec, *(None,) * (x.ndim - len(spec)))


def test_a_seams_hooked_pullback_is_its_pullback_with_its_cotangents_consumers_fused():
    """A pre-norm seam's bound launch states its pullback hooked (`Realization.hooked`, `_realized`'s
    `hooking`), as the algebra pass calls it at the compile point: the consumers' outputs of its stream's
    cotangent as they read it (rounded to its dtype), and the pullback's other results bitwise its own, its
    first dropped."""
    from dew.nn.kernels.templates.hooks import Hook, Side

    bf16, f32 = jnp.bfloat16, jnp.float32
    x, branch, dy, ds = (jax.random.normal(jax.random.key(seed), (4, 256), bf16) for seed in range(4))
    scale = 1 + 0.1 * jax.random.normal(jax.random.key(4), (256,), f32)
    rows = jax.random.normal(jax.random.key(5), (4,), f32)
    norm = norm_swiglu._norm(1e-6, bf16, offset=False, after_cast=False, scale=scale)
    (stream, _), mean_square = norm_swiglu._rms_with_mean_square(x, branch, scale, None, norm)
    saved, operands, cotangents = (stream, mean_square), (x, branch, scale), (ds, dy)

    def backward(saved, operands, cotangents, **hooked):
        stream, mean_square = saved
        made = norm_swiglu._rms_backward_call(stream, operands[2], None, mean_square, cotangents[1],
                                              cotangents[0], norm, **hooked)
        gradients = (made[0], made[0].astype(bf16), made[2])
        return (gradients, made[4]) if hooked else gradients

    realization = norm_swiglu._realized(lambda *operands: None, norm_swiglu._typed(backward, parameters=1),
                                        hooking=True)
    hook = Hook(lambda dx, row: ((dx * row).astype(bf16),), (Side(rows, (0,)),))
    fused, rest = realization.hooked(saved, operands, cotangents, (0, 1, 2), hook=hook,
                                     stored_as=("bfloat16",))
    pulled = realization.pulled(saved, operands, cotangents, (0, 1, 2))
    np.testing.assert_array_equal(np.asarray(fused[0]),
                                  np.asarray((pulled[0].astype(f32) * rows[:, None]).astype(bf16)))
    for got, own in zip(rest, pulled[1:], strict=True):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(own))


def test_a_hooked_reverse_whose_cotangent_is_a_sum_still_to_take_refuses_its_hook():
    """A norm's typed reverse in a checked shard map whose input's cotangent varies over a manual axis its
    input does not (a replicated input's per-device partials, summed after the launch): hooked, it refuses
    (`KernelRefused`), its consumers left to run as written on the sum, never on each device's partial;
    unhooked, its cotangent is summed and typed as its input."""
    from jax.sharding import Mesh, PartitionSpec

    from dew.nn.kernels.selection import KernelRefused
    from dew.nn.kernels.templates.hooks import Hook

    def backward(saved, operands, cotangents, **hooked):
        gradients = (2 * cotangents[0],)
        return (gradients, (cotangents[0],)) if hooked else gradients

    typed = norm_swiglu._typed(backward)
    mesh = Mesh(np.asarray(jax.devices()[:1]), ("x",))
    x, dy = jnp.ones((4, 8), jnp.float32), jnp.arange(32, dtype=jnp.float32).reshape(4, 8)

    def mapped(**hooked):
        def body(x, dy):
            made = typed((), (x,), (dy,), **hooked)
            return made[0][0] if hooked else made[0]
        return jax.shard_map(body, mesh=mesh, in_specs=(PartitionSpec(), PartitionSpec("x")),
                             out_specs=PartitionSpec())

    with pytest.raises(KernelRefused):
        jax.eval_shape(mapped(hook=Hook(lambda dx: (dx,), ()), stored_as=("float32",)), x, dy)
    np.testing.assert_array_equal(np.asarray(mapped()(x, dy)), np.asarray(2 * dy))


def test_a_collapsed_norm_on_a_mesh_splitting_its_streams_or_features_runs_each_shard_on_whole_rows():
    """The read's norm takes each row's mean square over its whole features from every stream (row 17025):
    a mesh splitting the streams' features or the streams themselves moves the split onto the tokens, each
    shard normalizing whole rows, and places the read and its norm back as XLA's read is placed, its tokens
    and features as the streams' were; a split of the tokens runs as placed, as does a split of the
    features beside an Auto axis, each device its own rows (row 17036)."""
    from jax.sharding import AbstractMesh, AxisType, NamedSharding, PartitionSpec

    from dew.nn.sharding import RESIDUAL

    mesh = AbstractMesh((2,), ("tp",), axis_types=(AxisType.Explicit,))

    def run(spec):
        def typed(shape, dtype, spec):
            return jax.ShapeDtypeStruct(shape, dtype, sharding=NamedSharding(mesh, spec))

        operands = (typed((8, 4, 256), jnp.bfloat16, spec),
                    typed((8, 4), jnp.float32, PartitionSpec(*spec[:2])),
                    typed((256,), jnp.float32, PartitionSpec()))
        with jax.sharding.use_abstract_mesh(mesh):
            return jax.eval_shape(fused_collapsed(1e-6, jnp.bfloat16), *operands)

    for split, placed in ((PartitionSpec(None, None, "tp"), PartitionSpec(None, "tp")),
                          (PartitionSpec(None, "tp", None), PartitionSpec(None, None)),
                          (PartitionSpec("tp", None, None), PartitionSpec("tp", None))):
        read, normed = run(split)
        assert read.shape == normed.shape == (8, 256), (split, read, normed)
        assert read.sharding.spec == normed.sharding.spec == placed, (split, read.sharding, normed.sharding)
    # An Explicit split of the features beside an Auto batch axis the read's logical axes name: the map
    # places the weights as the rows, no reshard naming the Auto axis.
    mixed = AbstractMesh((2, 2), ("data", "tensor"), axis_types=(AxisType.Auto, AxisType.Explicit))
    features = NamedSharding(mixed, PartitionSpec(None, None, None, "tensor"))
    operands = (jax.ShapeDtypeStruct((8, 16, 4, 256), jnp.bfloat16, sharding=features),
                jax.ShapeDtypeStruct((8, 16, 4), jnp.float32, sharding=NamedSharding(mixed, PartitionSpec())),
                jax.ShapeDtypeStruct((256,), jnp.float32, sharding=NamedSharding(mixed, PartitionSpec())))
    with jax.sharding.use_abstract_mesh(mixed):
        read, normed = jax.eval_shape(fused_collapsed(1e-6, jnp.bfloat16, axes=RESIDUAL), *operands)
        traced = jax.make_jaxpr(fused_collapsed(1e-6, jnp.bfloat16, axes=RESIDUAL))(*operands)
    assert read.shape == normed.shape == (8, 16, 256), (read, normed)
    # Each device its own rows: the map splits them over the Auto batch axis the logical axes name and the
    # Explicit one moved off the features, never repeating a data shard's rows on both tensor devices.
    (mapped,) = [each for each in equations(traced) if each.primitive.name == "shard_map"]
    split = {axis for entry in mapped.params["in_specs"][0] for axis in mesh_axes(entry)}
    assert split == {"data", "tensor"}, mapped.params["in_specs"]
    # Six tokens, which the Auto and Explicit axes together do not divide: the features gathered and the
    # tokens split by the Auto axis alone, a partition the map takes.
    short = (jax.ShapeDtypeStruct((6, 4, 256), jnp.bfloat16, sharding=NamedSharding(mixed, PartitionSpec(
                 None, None, "tensor"))),
             jax.ShapeDtypeStruct((6, 4), jnp.float32, sharding=NamedSharding(mixed, PartitionSpec())),
             jax.ShapeDtypeStruct((256,), jnp.float32, sharding=NamedSharding(mixed, PartitionSpec())))
    with jax.sharding.use_abstract_mesh(mixed):
        read, normed = jax.eval_shape(fused_collapsed(1e-6, jnp.bfloat16, axes=RESIDUAL[::2]), *short)
    assert read.shape == normed.shape == (6, 256), (read, normed)
    # The streams and their features split over two Explicit axes beside an Auto one: each split moves to a
    # token axis of its own room, four distinct row partitions, none gathered where it fits apart.
    three = AbstractMesh((2, 2, 2), ("data", "stream", "tensor"),
                         axis_types=(AxisType.Auto, AxisType.Explicit, AxisType.Explicit))
    split = (jax.ShapeDtypeStruct((4, 2, 4, 4096), jnp.bfloat16, sharding=NamedSharding(three, PartitionSpec(
                 None, None, "stream", "tensor"))),
             jax.ShapeDtypeStruct((4, 2, 4), jnp.float32, sharding=NamedSharding(three, PartitionSpec())),
             jax.ShapeDtypeStruct((4096,), jnp.float32, sharding=NamedSharding(three, PartitionSpec())))
    with jax.sharding.use_abstract_mesh(three):
        traced = jax.make_jaxpr(fused_collapsed(1e-6, jnp.bfloat16, axes=RESIDUAL))(*split)
    (mapped,) = [each for each in equations(traced) if each.primitive.name == "shard_map"]
    rows = {axis for entry in mapped.params["in_specs"][0] for axis in mesh_axes(entry)}
    assert {"stream", "tensor"} <= rows, mapped.params["in_specs"]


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
                             lambda logits: norm_swiglu.sinkhorn_kernel("auto", logits, 10)),
        "blend": _RowCase(fused_blend(), (normal((4, 2, 4, 256)),
                                          jax.nn.softmax(normal((2, 4, 4, 4), jnp.float32)),
                                          jax.nn.sigmoid(normal((2, 4, 4), jnp.float32)),
                                          normal((2, 4, 256))),
                          (3, None, None, 2), lambda lanes, mixing, rate, total: norm_swiglu.blend_kernel(
                              "auto", lanes, mixing, rate, total)),
    }


def plain_portable(x, scale):
    """The plain norm in XLA (`rms_norm`'s portable path): its rows over their root mean square times the
    weight, rounded once."""
    return rms_normalized(x, scale, 1e-6, jnp.bfloat16, scale_offset=False, scale_after_cast=False,
                          fp32_statistics=True, implementation="xla")


ROW_CASES = ("norm", "seam", "injected", "injected-streams", "gated",
             pytest.param("gated-rime", marks=RIME_LAUNCHES), "collapsed", "collapsed-streams",
             "collapsed-tokens", "collapsed-mixed", pytest.param("collapsed-rime", marks=RIME_LAUNCHES),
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
            # Rime's alone where its launch is the family's, a jaxlib lowering none of it XLA's.
            unlowered = kernel == "sinkhorn" and not composites.rime_composites_supported()
            assert chosen[0] in (("xla",) if unlowered else ("rime", "pallas")), (case, chosen)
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


def test_a_collapsed_read_on_auto_and_explicit_axes_both_active_runs_its_kernel_per_shard():
    """Row 17352: a hyper-connection's read and its norm (`norms.collapsed_rms_normalized`, its public
    selected path, forward and backward) lowered and compiled for a 2 x 2 mesh of compile-only H100s, an Auto
    data axis beside an Explicit tensor axis, both active, in a run's layer scope (`sharded.layer_scope`:
    Dew's logical axis rules and layout), its streams placed as a run places the residual stream
    (`sharding.RESIDUAL`: the batch over data, the width whole under the tensor axis): its selector takes the
    fused kernel unnamed (`Choice.RMS_NORM`'s `pallas`; the CPU interprets no norm kernel, whose capability
    reads a compiled target), and the compiled step runs it per shard: no collective moving entries between
    devices (`sharded.MOVES`) and no copy at the kernel's edge (`sharded.boundary_copies`)."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec
    from kernel_compile import compile_only_gpus, compiling_for
    from sharded import MOVES, boundary_copies, collectives, layer_scope

    from dew.nn.sharding import RESIDUAL

    def read(streams, pre, scale):
        return norms.collapsed_rms_normalized(streams, pre, scale, 1e-6, jnp.bfloat16, scale_offset=False,
                                              scale_after_cast=False, fp32_statistics=True, axes=RESIDUAL)

    mesh = Mesh(np.asarray(compile_only_gpus("sm90", count=4)).reshape(2, 2), ("data", "tensor"),
                axis_types=(AxisType.Auto, AxisType.Explicit))
    batch, whole = NamedSharding(mesh, PartitionSpec("data")), NamedSharding(mesh, PartitionSpec())
    operands = (jax.ShapeDtypeStruct((4, 8, 4, 256), jnp.bfloat16, sharding=batch),
                jax.ShapeDtypeStruct((4, 8, 4), jnp.float32, sharding=batch),
                jax.ShapeDtypeStruct((256,), jnp.float32, sharding=whole),
                (jax.ShapeDtypeStruct((4, 8, 256), jnp.bfloat16, sharding=batch),) * 2)
    # On the mesh's concrete devices, as a run's start lowers (`jax.set_mesh`).
    with compiling_for("sm90", mesh), jax.set_mesh(mesh), layer_scope(), generation.routes() as routes:
        compiled = jax.jit(with_gradients(read)).trace(*operands).lower().compile()
    routed = [each for each in routes if each.choice is generation.Choice.RMS_NORM]
    assert routed and {each.kernel for each in routed} == {"pallas"}, routed
    moved = [(op, shapes) for op, shapes in collectives(compiled) if op in MOVES]
    assert not moved, moved
    assert not boundary_copies(compiled), boundary_copies(compiled)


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


def test_a_collapsed_norms_wide_rows_are_read_once_staged():
    """A hyper-connected 8192-wide model's read and its norm at the four-warp row config, lowered for an
    H100 (row 17026): its forward stages each row's four streams, side by side as they lie (`1 x 4 * 8192`
    bf16, 64 KiB), as its sum reads them, so its map reads them back from shared memory, not from device
    memory a second time; interpreted on a CPU, the staged launch is on par with XLA's collapse then norm."""
    specs = (jax.ShapeDtypeStruct((1, 256, 4, 8192), jnp.bfloat16),
             jax.ShapeDtypeStruct((1, 256, 4), jnp.float32), jax.ShapeDtypeStruct((8192,), jnp.float32))
    with generation.assumed("sm90"), tuning.pinned({norm_swiglu.RmsForward: norm_swiglu.RowsConfig(1, 4)}):
        found = traced(fused_collapsed(1e-6, jnp.bfloat16), *specs)
    stages = {getattr(var.aval, "shape", None) for equation in found for var in equation.invars}
    assert (1, 4 * 8192) in stages, sorted(shape for shape in stages if shape and len(shape) == 2)
    with generation.assumed("sm90", interpreted=True), tuning.pinned(
            {norm_swiglu.RmsForward: norm_swiglu.RowsConfig(1, 4)}):
        compare((joined(collapsed_read(1e-5, jnp.bfloat16)), joined(fused_collapsed(1e-5, jnp.bfloat16)),
                 joined(collapsed_read(1e-5, jnp.float64))),
                functools.partial(collapsed_operands, (1, 2, 4, 8192), jnp.bfloat16),
                ("read", "streams", "pre", "scale"), SEEDS["collapsed staged"], site=" staged")


@pytest.mark.parametrize("name", ["sm90", "sm100"])
def test_a_hyper_connections_read_and_its_norm_run_one_launch_each_way(name):
    """The read and its norm at a hyper-connected 4-stream model's width, forward and reverse, lowered for
    an H100 and a B200: each one launch, the streams read as each row's parts, no `[tokens, width]` read
    formed before the norm and no streams' cotangent or weights' formed after it."""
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
    assert len(calls) == 2 and all(call.kind in ("triton", "mosaic_gpu") for call in calls), calls


def test_a_hyper_connections_write_and_its_streams_norms_run_one_launch_each_way():
    """The injected and layer-0 grouped `hc_norm` seams at a 4-stream model's widths: H100 (`sm90`) keeps its
    Triton launches (`norm_swiglu._row_warps`), while Blackwell (`sm103`) derives 4-warp Mosaic GPU direct
    walks from `rows.whole_programs` across `D=2048, 2560, 3072, 4096` (both `branch=None` and `Injected`)
    with zero spills (row 17769)."""
    from kernel_compile import lowered_for

    from dew.nn.kernels.lowered import kernel_calls
    from dew.nn.kernels.templates import assembled, refusals

    fused = fused_injected(1e-6, jnp.bfloat16)

    def step(x, branch, inject, scale, cotangent):
        _, pull = jax.vjp(fused, x, branch, inject, scale)
        return pull((cotangent, cotangent))

    def plain_grouped(x, scale, cotangent):
        _, pull = jax.vjp(
            lambda a, s: norms.rms_normalized(a, s, 1e-6, jnp.bfloat16, scale_offset=True,
                                              scale_after_cast=False, fp32_statistics=True), x, scale)
        return pull(cotangent)

    streams = jax.ShapeDtypeStruct((256, 4, 2048), jnp.bfloat16)
    specs = (streams, jax.ShapeDtypeStruct((256, 2048), jnp.bfloat16),
             jax.ShapeDtypeStruct((256, 4), jnp.bfloat16), jax.ShapeDtypeStruct((4, 2048), jnp.float32),
             streams)
    with generation.assumed("sm90"):
        lowered = lowered_for(step, specs, "sm90")
    assert [call.kind for call in kernel_calls(lowered, unrun=True)] == ["triton"] * 2

    for width in (2048, 2560, 3072, 4096):
        s_w = jax.ShapeDtypeStruct((256, 4, width), jnp.bfloat16)
        inj_specs = (s_w, jax.ShapeDtypeStruct((256, width), jnp.bfloat16),
                     jax.ShapeDtypeStruct((256, 4), jnp.bfloat16),
                     jax.ShapeDtypeStruct((4, width), jnp.float32), s_w)
        l0_specs = (s_w, jax.ShapeDtypeStruct((4, width), jnp.float32), s_w)
        for fn, fn_specs in ((step, inj_specs), (plain_grouped, l0_specs)):
            with generation.assumed("sm103"), refusals.scope():
                low = lowered_for(fn, fn_specs, "sm103")
                kinds = [call.kind for call in kernel_calls(low, unrun=True) if "rms_norm" in call.name]
                bins = [b for b in assembled.binaries(low.compile()) if "rms_norm" in b.kernel]
            assert kinds == ["mosaic_gpu", "mosaic_gpu"], (width, kinds)
            assert bins and all(b.spills == 0 and b.frame == 0 for b in bins), (width, bins)


def _hc_write_hook(old, comb, post, out, parts: int):
    from dew.nn.kernels.templates.hooks import Hook, Side

    def mix(streams, comb_t, post_t, out_t):
        def stream(k):
            total = functools.reduce(jnp.add, (comb_t[j][k] * streams[j] for j in range(parts)))
            return (post_t[k] * out_t).astype(jnp.bfloat16) + total.astype(jnp.bfloat16)

        return tuple(stream(k) for k in range(parts))

    return Hook(mix, (Side(old, ("rows", "parts", "columns")), Side(comb, ("rows", "parts", "parts")),
                      Side(post, ("rows", "parts")), Side(out, ("rows", "columns"))))


@pytest.mark.parametrize("mapped", [False, True], ids=["its squares", "its squares and the next map's sums"])
@pytest.mark.parametrize("target", ["sm90", "sm103"])
def test_a_hyper_connections_written_streams_and_their_squares_are_one_launch(target, mapped):
    """A hyper-connected 4-stream model's write at its width (`formed_statistics`), lowered for an H100 and a
    B300: the streams formed from the streams they mix, a token's mix weights, the write's weights and its
    branch, written beside each token's sum of their squares and, `mapped`, each of the next site's mixes'
    product with them (`table`, `stream_mixes`' `fn`) by one launch, no mix product, no map's product nor any
    reduction over `[tokens, streams, width]` in XLA's program (the census's mix dot and add-reduce fusion,
    206 GB a 40-layer B300 step at the feed-forward write alone; the map's product read the streams back
    again)."""
    from kernel_compile import lowered_for
    from test_lowering import _operations

    from dew.nn.kernels.lowered import kernel_calls

    tokens, parts, width = 8192, 4, 2048

    def write(old, comb, post, out, table):
        return norm_swiglu.formed_statistics(_hc_write_hook(old, comb, post, out, parts),
                                             dtype=jnp.bfloat16, table=table if mapped else None)

    streams = jax.ShapeDtypeStruct((tokens, parts, width), jnp.bfloat16)
    specs = (streams, jax.ShapeDtypeStruct((tokens, parts, parts), jnp.bfloat16),
             jax.ShapeDtypeStruct((tokens, parts), jnp.bfloat16),
             jax.ShapeDtypeStruct((tokens, width), jnp.bfloat16),
             jax.ShapeDtypeStruct((2 * parts + parts * parts, parts * width), jnp.float32))
    with generation.assumed(target):
        lowered = lowered_for(write, specs, target)
    assert len(kernel_calls(lowered, unrun=True)) == 1, kernel_calls(lowered, unrun=True)
    # A product or a sum in XLA's program reads no more than a token's few sums: its column tiles' sums.
    whole = [operation for operation in _operations(lowered)
             if operation[0] in ("stablehlo.dot_general", "stablehlo.reduce")
             and any(math.prod(shape) >= tokens * width for shape, _ in operation[2])]
    assert not whole, whole


def _two_comb_hc_hook(old, c1, c2, post, out, *, parts: int, extra_parts: frozenset[int], composed: bool):
    """Two-matrix 16-stream hyper-connection hook: either skewed (`composed=False`) or composed two-stage
    (`composed=True`, exceeding the single-output register budget)."""
    from dew.nn.kernels.templates.hooks import Hook, Side

    def mix(streams, m1, m2, p, o):
        if composed:
            mid = tuple(functools.reduce(jnp.add, (m1[j][k] * streams[j] for j in range(parts)))
                        for k in range(parts))
            return tuple((p[k] * o).astype(jnp.bfloat16)
                         + functools.reduce(jnp.add, (m2[j][k] * mid[j] for j in range(parts))
                                            ).astype(jnp.bfloat16) for k in range(parts))
        return tuple((p[k] * o).astype(jnp.bfloat16) + (
            functools.reduce(jnp.add, (m1[j][k] * streams[j] for j in range(parts)))
            + (functools.reduce(jnp.add, (m2[j][k] * streams[j] for j in range(parts)))
               if k in extra_parts else 0.0)).astype(jnp.bfloat16) for k in range(parts))

    return Hook(mix, (Side(old, ("rows", "parts", "columns")), Side(c1, ("rows", "parts", "parts")),
                      Side(c2, ("rows", "parts", "parts")), Side(post, ("rows", "parts")),
                      Side(out, ("rows", "columns"))))


def _check_overbudget_formed_routes(specs, arrays, *, parts: int, extra_parts: frozenset[int]):
    """Verify canonical `WRITTEN` route selection and algebra refusal on a 294-live single-output hook."""
    import dew
    from dew.nn import programs as dew_programs
    from dew.nn.kernels.selection import KernelRefused

    def composed_fn(*a, impl="auto"):
        return norm_swiglu.formed_statistics(
            _two_comb_hc_hook(*a, parts=parts, extra_parts=extra_parts, composed=True),
            dtype=jnp.bfloat16, implementation=impl)

    # 1. Forced `chosen(rms_norm="pallas")` raises `KernelRefused(register_budget)`.
    with generation.assumed("sm103"), generation.chosen(rms_norm="pallas"), pytest.raises(
            KernelRefused) as raised:
        jax.make_jaxpr(composed_fn)(*specs)
    assert raised.value.first.code == "register_budget", raised.value.first

    # 2. Unforced `implementation="auto"` publishes `'xla'` (with refusal `'register_budget'`), zero launches.
    with generation.assumed("sm103"), generation.routes() as seen_routes:
        auto_traced = jax.make_jaxpr(composed_fn)(*specs)
    norm_routes = [r for r in seen_routes if r.choice is generation.Choice.RMS_NORM]
    assert norm_routes and all(r.kernel == "xla" and r.refusal is not None
                               and r.refusal.code == "register_budget" for r in norm_routes), norm_routes
    assert not any(eq.primitive in dew_programs.NATIVE_KERNELS
                   for eq in dew_programs.equations(auto_traced.jaxpr))
    with generation.assumed("sm103", interpreted=True):
        composed_auto = composed_fn(*arrays, impl="auto")
    for got_t, ref_t in zip(composed_auto, composed_fn(*arrays, impl="xla"), strict=True):
        np.testing.assert_array_equal(np.asarray(got_t), np.asarray(ref_t))

    # 3. Algebra `statistics.written` admits a fitting single-mix 16-stream region, and refuses the
    # over-budget composed region (no rewrite and zero published RMSNorm routes; reverting the native request
    # in `statistics._call` admits an XLA replacement and publishes an RMSNorm route).
    def fitting_region(old, c1, post, out):
        mixed = (post.astype(jnp.bfloat16)[..., None] * out[:, None, :]
                 + jnp.einsum("tjk,tjd->tkd", c1.astype(jnp.float32), old.astype(jnp.float32)
                              ).astype(jnp.bfloat16))
        return mixed, jnp.sum(jnp.square(mixed.astype(jnp.float32)), axis=(-2, -1))

    def composed_region(old, c1, c2, post, out):
        mid = jnp.einsum("tjk,tjd->tkd", c1.astype(jnp.float32), old.astype(jnp.float32))
        mixed = (post.astype(jnp.bfloat16)[..., None] * out[:, None, :]
                 + jnp.einsum("tjk,tjd->tkd", c2.astype(jnp.float32), mid).astype(jnp.bfloat16))
        return mixed, jnp.sum(jnp.square(mixed.astype(jnp.float32)), axis=(-2, -1))

    fit_specs = (specs[0], specs[1], specs[3], specs[4])
    with generation.assumed("sm103"), tuning.seen() as fit_launches:
        dew.jit(fitting_region).trace(*fit_specs)
    assert any(isinstance(each.op, norm_swiglu.FormedStatistics) for each in fit_launches), fit_launches
    with generation.assumed("sm103"), generation.routes() as alg_routes, tuning.seen() as launches:
        dew.jit(composed_region).trace(*specs)
    assert not any(isinstance(each.op, norm_swiglu.FormedStatistics) for each in launches), launches
    assert not [r for r in alg_routes if r.choice is generation.Choice.RMS_NORM], alg_routes


def _check_column_walk_sum_reservations(tokens: int, width: int) -> None:
    """Direct Mosaic column walks hold O(1) sum registers (`hc_mult=10, mixes=120` plans 5 groups unspilled
    on B300), while masked Triton targets (`sm80` A100) retain their full `walk.sums` reservation."""
    from kernel_compile import lowered_for

    from dew.nn.kernels import stream_map
    from dew.nn.kernels.templates import assembled, rows as row_engine

    def hc10_tail(groups: int, cols: int = width):
        return row_engine.ColumnWalk(rowed=(10,), scalars=(), tables=(10 * 110,), outputs=(), sums=110,
                                     accumulated=(), groups=groups, width=cols)

    with generation.assumed("sm103"):
        assert hc10_tail(5, width).registers == 0
        assert stream_map.fewest_groups(10, hc10_tail, row_engine.column_tiles()) == 5
        # Non-dividing masked width (192 % 128 != 0) keeps its full sum reservation before grouping.
        assert hc10_tail(5, 192).registers == 110
        assert stream_map.fewest_groups(10, lambda g: hc10_tail(g, 192), row_engine.column_tiles()) == 10
        specs10 = (jax.ShapeDtypeStruct((tokens, 10, width), jnp.bfloat16),
                   jax.ShapeDtypeStruct((tokens, 10, 10), jnp.bfloat16),
                   jax.ShapeDtypeStruct((tokens, 10), jnp.bfloat16),
                   jax.ShapeDtypeStruct((tokens, width), jnp.bfloat16),
                   jax.ShapeDtypeStruct((120, 10 * width), jnp.float32))
        low10 = lowered_for(
            lambda o, c, p, y, t: norm_swiglu.formed_statistics(
                _hc_write_hook(o, c, p, y, 10), dtype=jnp.bfloat16, table=t), specs10, "sm103")
        bins10 = [(b.kernel.split("__")[0], b.registers, b.frame)
                  for b in assembled.binaries(low10.compile())]
    assert bins10 and all(frame == 0 for _, _, frame in bins10), bins10
    with generation.assumed("sm80"):
        a100_walk = row_engine.ColumnWalk(rowed=(17,), scalars=(2,), tables=(39,), outputs=(), sums=68,
                                          accumulated=(), width=192)
        assert a100_walk.registers == 70
        assert row_engine._column_geometry(generation.gpu_target("sm80"), 2048, a100_walk, size=64,
                                           mosaic=False) == (False, 256, 256)
        assert row_engine._column_geometry(generation.gpu_target("sm80"), 192, a100_walk, size=64,
                                           mosaic=True) == (False, 256, 256)


def test_a_wide_hyper_connections_statistics_walk_tiles_overflow_mixes_without_spilling():
    """An 8-stream hyper-connection (`parts=8, mixes=80`, row 17784) compiled for a compile-only B300 and
    checked interpreted against XLA: `formed_statistics` runs once (owning the written streams and squares),
    tiling overflow mixes across `(mixes, parts)` via `stream_map`'s register-budget planner so every B300
    launch compiles with zero spills and matches XLA's `(streams, squares, sums)`."""
    from kernel_compile import lowered_for
    from reference_error import assert_rows_near

    from dew.nn.kernels.lowered import kernel_calls
    from dew.nn.kernels.templates import assembled, refusals

    parts, mixes = 8, 80

    def write(old, comb, post, out, table, *, impl="auto"):
        return norm_swiglu.formed_statistics(_hc_write_hook(old, comb, post, out, parts),
                                             dtype=jnp.bfloat16, table=table, implementation=impl)

    tokens, width = 1024, 2048
    streams = jax.ShapeDtypeStruct((tokens, parts, width), jnp.bfloat16)
    specs = (streams, jax.ShapeDtypeStruct((tokens, parts, parts), jnp.bfloat16),
             jax.ShapeDtypeStruct((tokens, parts), jnp.bfloat16),
             jax.ShapeDtypeStruct((tokens, width), jnp.bfloat16),
             jax.ShapeDtypeStruct((mixes, parts * width), jnp.float32))
    with generation.assumed("sm103"), refusals.scope():
        lowered = lowered_for(write, specs, "sm103")
        calls = [call.name.split("__")[0] for call in kernel_calls(lowered, unrun=True)]
        exe = lowered.compile()
        assert not refusals.misses()
        bins = [(b.kernel.split("__")[0], b.registers, b.frame) for b in assembled.binaries(exe)]
    assert calls.count("formed_statistics") == 1, calls
    assert "formed_statistics_mixes" in calls, calls
    assert bins and all(frame == 0 for _, _, frame in bins), bins
    _check_column_walk_sum_reservations(tokens, width)

    rng = np.random.default_rng(17784)
    # Multi-tile width (512 > 128 column tile) verifies `group * tiles + tile` indexing in grouped tail.
    small_t, small_w = 4, 512
    old_a = jnp.asarray(rng.normal(size=(small_t, parts, small_w)) * 0.3, jnp.bfloat16)
    comb_a = jnp.asarray(rng.normal(size=(small_t, parts, parts)) * 0.2, jnp.bfloat16)
    post_a = jnp.asarray(rng.normal(size=(small_t, parts)) * 0.2, jnp.bfloat16)
    out_a = jnp.asarray(rng.normal(size=(small_t, small_w)) * 0.3, jnp.bfloat16)
    tbl_a = jnp.asarray(rng.normal(size=(mixes, parts * small_w)) * 0.1, jnp.float32)
    with generation.assumed("sm103", interpreted=True):
        got = norm_swiglu._written_statistics(_hc_write_hook(old_a, comb_a, post_a, out_a, parts), 0,
                                              tbl_a, jnp.bfloat16, kernel="pallas", interpret=True)
    ref = write(old_a, comb_a, post_a, out_a, tbl_a, impl="xla")
    for g, r in zip(got, ref, strict=True):
        g_arr, r_arr = np.asarray(g, np.float64), np.asarray(r, np.float64)
        assert_rows_near(g_arr.reshape(small_t, -1), r_arr.reshape(small_t, -1), "hc8 stats", scaled=2e-3)

    # Wide write-only (`hc_mult=16`, 308 live > 239), heterogeneous 16-part skew, and 2-stage composed mixes
    # (294 live per single output): every launched walk stays within budget and compiles with zero spills.
    wide_parts = 16
    extra_parts = frozenset({0, 1, 2, 9, 10, 11, 12, 13})

    def check_unspilled(fn, fn_specs, *, min_launches: int = 1):
        with generation.assumed("sm103"), refusals.scope():
            low = lowered_for(fn, fn_specs, "sm103")
            names = [call.name.split("__")[0] for call in kernel_calls(low, unrun=True)]
            exe_bins = [(b.kernel.split("__")[0], b.registers, b.frame)
                        for b in assembled.binaries(low.compile())]
            assert not refusals.misses()
        assert names.count("formed_statistics") >= min_launches, names
        assert exe_bins and all(frame == 0 for _, _, frame in exe_bins), exe_bins

    def write16(old, comb, post, out, *, impl="auto"):
        return norm_swiglu.formed_statistics(_hc_write_hook(old, comb, post, out, wide_parts),
                                             dtype=jnp.bfloat16, implementation=impl)

    specs16 = (jax.ShapeDtypeStruct((tokens, wide_parts, width), jnp.bfloat16),
               jax.ShapeDtypeStruct((tokens, wide_parts, wide_parts), jnp.bfloat16),
               jax.ShapeDtypeStruct((tokens, wide_parts), jnp.bfloat16),
               jax.ShapeDtypeStruct((tokens, width), jnp.bfloat16))
    skew_specs = (specs16[0], specs16[1], specs16[1], specs16[2], specs16[3])
    check_unspilled(write16, specs16, min_launches=2)
    check_unspilled(
        lambda *a: norm_swiglu.formed_statistics(
            _two_comb_hc_hook(*a, parts=wide_parts, extra_parts=extra_parts, composed=False),
            dtype=jnp.bfloat16),
        skew_specs, min_launches=2)

    old16 = jnp.asarray(rng.normal(size=(small_t, wide_parts, 256)) * 0.3, jnp.bfloat16)
    comb16 = jnp.asarray(rng.normal(size=(small_t, wide_parts, wide_parts)) * 0.2, jnp.bfloat16)
    comb2_16 = jnp.asarray(rng.normal(size=(small_t, wide_parts, wide_parts)) * 0.2, jnp.bfloat16)
    post16 = jnp.asarray(rng.normal(size=(small_t, wide_parts)) * 0.2, jnp.bfloat16)
    out16 = jnp.asarray(rng.normal(size=(small_t, 256)) * 0.3, jnp.bfloat16)
    with generation.assumed("sm103", interpreted=True):
        got16 = norm_swiglu._written_statistics(_hc_write_hook(old16, comb16, post16, out16, wide_parts), 0,
                                                None, jnp.bfloat16, kernel="pallas", interpret=True)
    for g, r in zip(got16, write16(old16, comb16, post16, out16, impl="xla"), strict=True):
        assert_rows_near(np.asarray(g, np.float64).reshape(small_t, -1),
                         np.asarray(r, np.float64).reshape(small_t, -1), "hc16 stats", scaled=2e-3)
    _check_overbudget_formed_routes(skew_specs, (old16, comb16, comb2_16, post16, out16),
                                    parts=wide_parts, extra_parts=extra_parts)


def test_a_hyper_connections_reverse_sums_its_injections_cotangent_in_the_norms_launch():
    """The injected seam's reverse at a hyper-connected 4-stream model's width, lowered for an H100: the
    injection's cotangent is the norm's reverse launch's own output, its rows' cotangents times the branch
    summed as the launch writes them (`rows.reduce_rows`' `along`), so the program reduces the streams'
    cotangent once (over the groups, the branch's), where it read it back a second time to sum it over the
    features for the injection's."""
    from kernel_compile import lowered_for
    from test_lowering import _operations

    fused = fused_injected(1e-6, jnp.bfloat16)

    def step(x, branch, inject, scale, cotangent):
        _, pull = jax.vjp(fused, x, branch, inject, scale)
        return pull((cotangent, cotangent))

    streams = jax.ShapeDtypeStruct((8192, 4, 2048), jnp.bfloat16)
    specs = (streams, jax.ShapeDtypeStruct((8192, 2048), jnp.bfloat16),
             jax.ShapeDtypeStruct((8192, 4), jnp.bfloat16), jax.ShapeDtypeStruct((4, 2048), jnp.float32),
             streams)
    with generation.assumed("sm90"):
        lowered = lowered_for(step, specs, "sm90")
    summed = [operation for operation in _operations(lowered)
              if operation[0] == "stablehlo.reduce" and operation[2][0][0] == streams.shape]
    assert len(summed) == 1, summed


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


def test_a_gated_product_named_a_kernel_its_swiglu_lacks_is_refused_where_it_is_named():
    """A SiLU product named `pallas` (`gated_product`, `packed_gated_product`), a norm's kernel and none of a
    SwiGLU's since its launch is Rime's, is refused as it is named, the SwiGLU's own kernels listed
    (`norm_swiglu.named`): checked against the norms' names, it passed and raised only at its launch."""
    for made in (gated_product, packed_gated_product):
        with pytest.raises(ValueError):
            made("swiglu", implementation="pallas")


@pytest.mark.parametrize("iters", [1, 20])
@pytest.mark.parametrize(("size", "kernel"),
                         [(1, "rime"), (6, "rime"), (9, "rime"), (16, "rime"), (32, "xla")])
def test_a_sinkhorns_selector_takes_rimes_launch_for_every_matrix_it_plans(size, kernel, iters):
    """A hyper-connection's `[H, H]` mixing of one to sixteen streams at one alternation or twenty takes
    Rime's SMEM-checkpointed launch on an H100 (`rime.sinkhorn`), the selector's own pick; a matrix whose
    backward's five working matrices one warp cannot hold in an H100's shared memory (thirty-two streams:
    5 * 32 * 32 + 64 floats a thread, 648 KiB a warp of its 227 KiB) XLA's loop."""
    logits = jax.ShapeDtypeStruct((4096, size, size), jnp.float32)
    with generation.assumed("sm90"):
        chosen = norm_swiglu.sinkhorn_kernel("auto", logits, iters)
    assert chosen == (kernel if composites.rime_composites_supported() else "xla"), chosen


def fused_blend(*, axes=None):
    """The memory blend's kernel called itself (`norm_swiglu.memory_blend`), as `fused_seam` is."""
    return lambda lanes, mixing, rate, total: norm_swiglu.memory_blend(lanes, mixing, rate, total,
                                                                       blend_portable, axes=axes)


@pytest.mark.check1_shards(seeds=32, per_task=8)
@pytest.mark.parametrize("width", [64, 1000])
def test_a_memory_blend_and_every_gradient_hold_the_float64_gate(width):
    """A cross-pass memory's four lanes mixed by each token's matrix and blended toward the total at their
    rates, one launch over the tokens' rows (`norm_swiglu.memory_blend`: the lanes planes of their own, the
    matrix and the rates a token's values): the lanes and every operand's gradient on par with XLA's (check
    1), over a whole tile and a masked one."""
    def draw(index):
        keys = [drawn_key(31 + at, index) for at in range(5)]
        lanes = jax.random.normal(keys[0], (4, 3, 37, width)).astype(jnp.bfloat16)
        mixing = jax.nn.softmax(jax.random.normal(keys[1], (3, 37, 4, 4)))
        rate = jax.nn.sigmoid(jax.random.normal(keys[2], (3, 37, 4)))
        total = jax.random.normal(keys[3], (3, 37, width)).astype(jnp.bfloat16)
        return (lanes, mixing, rate, total), jax.random.normal(keys[4], lanes.shape).astype(jnp.bfloat16)

    compare((blend_portable, fused_blend(), blend_portable), draw,
            ("blended", "lanes", "mixing", "rate", "total"), SEEDS[f"blend {width}"])


def test_a_memory_blend_of_three_lanes_lowers_its_launches_for_an_h100():
    """A memory blend of three lanes, forward and reverse, lowered for an H100 at a width of 2048: each
    launch's tile a power of two (`norm_swiglu._Blends`, its lanes' count rounded up to one), as Triton's
    ranges are, not a third of its elements."""
    from kernel_compile import lowered_for

    from dew.nn.kernels.lowered import kernel_calls

    def step(lanes, mixing, rate, total, cotangent):
        blended, pull = jax.vjp(fused_blend(), lanes, mixing, rate, total)
        return blended, pull(cotangent)

    lanes = jax.ShapeDtypeStruct((3, 256, 2048), jnp.bfloat16)
    matrices, rates = (jax.ShapeDtypeStruct(shape, jnp.float32) for shape in ((256, 3, 3), (256, 3)))
    specs = (lanes, matrices, rates, jax.ShapeDtypeStruct((256, 2048), jnp.bfloat16), lanes)
    with generation.assumed("sm90"):
        lowered = lowered_for(step, specs, "sm90")
    assert len(kernel_calls(lowered, unrun=True)) == 2


def _row_launches(step, specs, chip: str, pinned=None) -> list:
    """Each Mosaic GPU or Triton launch of `step` at `specs` traced for a compile-only `chip` (pinned
    configs where given), with its name, its programs and, where emission counts it, its work."""
    from dew.nn import programs
    from dew.nn.kernels import launches
    from dew.nn.kernels.templates import emission

    with generation.assumed(chip), (tuning.pinned(pinned) if pinned else contextlib.nullcontext()):
        traced = launches.priced_trace(step, *specs)
        counted = dict(emission.launched_kernels(traced.jaxpr) or ())
    return [(str(eqn.params.get("name") or eqn.params["meshes"][0].kernel_name).split("__")[0],
             emission.launch_programs(eqn), counted.get(eqn))
            for eqn in programs.equations(traced.jaxpr) if eqn.primitive in programs.NATIVE_KERNELS]


@pytest.mark.parametrize(("rows", "pinned"), [(8192, None), (8192, 1024), (4, 1024)],
                         ids=["the derived one wave", "a pinned 1024", "a pinned 1024 over four decode rows"])
def test_a_norms_reverse_launches_the_grid_its_config_states(rows, pinned):
    """A sigmoid-gated norm's reverse over 8192 bf16 rows of 2048 on an H100 (the warpgroup row walk, its
    derived config `ReverseConfig(1, None, 4)`): unpinned, the walk's one wave (the programs its
    multiprocessors hold, a whole count of them); pinned to 1024 programs, exactly 1024, never clamped to the
    wave or to a decode's four rows (its programs past them walking none), which would order its weight
    gradient's partial sums otherwise than the config the tuner records states (rows 17622, 17652)."""
    def loss(x, gate, scale):
        normed = gated_rms_normalized(x, gate, scale, 1e-6, jnp.bfloat16, "sigmoid", implementation="pallas")
        return jnp.sum(normed.astype(jnp.float32))

    rowed = jax.ShapeDtypeStruct((rows, 2048), jnp.bfloat16)
    specs = (rowed, rowed, jax.ShapeDtypeStruct((2048,), jnp.float32))
    pins = None if pinned is None else {norm_swiglu.RmsBackward: norm_swiglu.ReverseConfig(1, pinned, 4)}
    launched = _row_launches(jax.grad(loss, argnums=(0, 1, 2)), specs, "sm90", pins)
    found = [programs for name, programs, _ in launched if name.startswith("rms_norm_backward")]
    target = generation.gpu_target("sm90")
    assert found and all(count == pinned if pinned else count < 1024 and count % target.multiprocessors == 0
                         for count in found), found


@pytest.mark.parametrize("width", [128, 80], ids=["128-wide heads", "80-wide heads, a 128-wide tile"])
@pytest.mark.parametrize("chip", ["sm90", "sm103"])
def test_a_linear_attentions_gated_norm_reverse_holds_a_threads_registers_within_128(chip, width):
    """A linear attention's output norm's reverse (a silu-gated norm over its heads, `[tokens * heads,
    width]` bf16, sixteen rows a program on Triton's masked launch) at its derived config, compiled for a
    compile-only H100 and B300 as it lowers (no spill relief's second lowering): its threads within 128
    registers, none spilled, so a multiprocessor holds a quarter of its warps; at four warps it held past
    128, an eighth (the B300 step's slowest norm launch). An 80-wide head's rows pad to the 128-wide tile,
    its warps those the tile takes."""
    from kernel_compile import lowered_for

    from dew.nn.kernels.templates import assembled

    def step(x, gate, scale, cotangent):
        _, pull = jax.vjp(lambda x, gate, scale: gated_rms_normalized(x, gate, scale, 1e-6, jnp.bfloat16,
                                                                       "silu", implementation="pallas"),
                          x, gate, scale)
        return pull(cotangent)

    rows = jax.ShapeDtypeStruct((32768, width), jnp.bfloat16)
    specs = (rows, rows, jax.ShapeDtypeStruct((width,), jnp.float32), rows)
    with generation.assumed(chip):
        binaries = assembled.binaries(lowered_for(step, specs, chip).compile())
    reverse = [(b.registers, b.frame) for b in binaries if b.kernel.startswith("rms_norm_backward")]
    assert reverse and all(registers <= 128 and not frame for registers, frame in reverse), reverse


def test_a_gated_norms_uneven_walk_counts_every_row_it_walks():
    """A sigmoid-gated norm over 8193 bf16 rows of 2048 on an H100 (the warpgroup row walk, its programs
    walking their rows unevenly): emission counts its exponentials for every row walked, 8193 x 2048 of them,
    not a row a program (row 17623: an unmarked loop's trip counted once)."""
    def norm(x, gate, scale):
        return gated_rms_normalized(x, gate, scale, 1e-6, jnp.bfloat16, "sigmoid", implementation="pallas")

    rows, width = 8193, 2048
    specs = (jax.ShapeDtypeStruct((rows, width), jnp.bfloat16),
             jax.ShapeDtypeStruct((rows, width), jnp.bfloat16), jax.ShapeDtypeStruct((width,), jnp.float32))
    found = [(programs, launched) for name, programs, launched in _row_launches(norm, specs, "sm90")
             if launched is not None]
    assert found, "the gated norm's launch is costed by emission"
    (programs, launched), = found
    assert programs < rows
    assert launched.work.exponentials >= rows * width, (launched.work.exponentials, rows * width)
