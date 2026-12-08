"""Dew's dense and convolution layers: flax's, with the bias's gradient summed at fp32.

Every configuration a layer takes initializes and computes what flax's own
layer does, bit for bit, where its fp32 sums are XLA's (`FP32_SUMS`): a CPU's own
are Dew's product policy's (`dew.nn.precision.accumulated`, tests/test_cpu_accumulation.py).
The gradient of a bias, summed over the positions it
is broadcast over, is the fp32 sum torch's addmm and convolution take, and a
biased bf16 projection's output is as close to float64 as torch's.
"""

import contextlib
import functools
import math
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import linen as nn
from reference_error import as_given, assert_as_exact, dew_path, with_gradients

from dew.nn.conv import Conv
from dew.nn.dense import Dense, DenseGeneral, _accumulated_dot_general
from dew.nn.kernels import projections
from dew.nn.precision import FP32_SUMS, fp32_result_dot_general
from dew.nn.programs import bodies, read_by
from dew.quantization import Quantization, quantize_for_serving

PARTITIONED = nn.with_partitioning(nn.initializers.lecun_normal(), (None, None))
LAYERS = {
    "fp32": (lambda dense: dense(8), jnp.float32, (4, 6)),
    "bf16": (lambda dense: dense(8, dtype=jnp.bfloat16, param_dtype=jnp.bfloat16), jnp.bfloat16, (4, 6)),
    "bf16-stored-under-fp32-declared": (lambda dense: dense(8), jnp.bfloat16, (4, 6)),
    "bf16-product-of-its-own": (
        lambda dense: dense(8, dtype=jnp.bfloat16, dot_general=jax.lax.dot_general), jnp.float32, (4, 6)),
    "fp32-product-of-its-own": (
        lambda dense: dense(8, dtype=jnp.bfloat16, dot_general=fp32_result_dot_general()),
        jnp.float32, (4, 6)),
    "no-bias": (lambda dense: dense(8, use_bias=False, dtype=jnp.bfloat16), jnp.float32, (4, 6)),
    "partitioned": (lambda dense: dense(8, kernel_init=PARTITIONED), jnp.float32, (4, 6)),
}
GENERAL = {
    "heads": (lambda general: general((2, 4), dtype=jnp.bfloat16), jnp.float32, (3, 5, 6)),
    "two-axes": (lambda general: general(4, axis=(-1, -2)), jnp.float32, (3, 5, 6)),
    "batch-dims": (lambda general: general(4, batch_dims=(0,), axis=-1), jnp.float32, (3, 5, 6)),
    "partitioned": (lambda general: general((2, 4), kernel_init=PARTITIONED), jnp.float32, (3, 5, 6)),
    "array-axes": (lambda general: general(np.array([2, 4]), axis=np.array([-1, -2])),
                   jnp.float32, (3, 5, 6)),
}
MASK = np.ones((3, 3, 6, 8), np.float32)
MASK[1, 1] = 0
CONVOLUTIONS = {
    "fp32": (lambda conv: conv(8, (3, 3)), jnp.float32, (2, 7, 7, 6)),
    "bf16": (lambda conv: conv(8, (3, 3), dtype=jnp.bfloat16, param_dtype=jnp.bfloat16), jnp.bfloat16,
             (2, 7, 7, 6)),
    "bf16-stored-under-fp32-declared": (lambda conv: conv(8, (3, 3)), jnp.bfloat16, (2, 7, 7, 6)),
    "no-bias": (lambda conv: conv(8, (3, 3), use_bias=False, dtype=jnp.bfloat16), jnp.float32, (2, 7, 7, 6)),
    "circular": (lambda conv: conv(8, (3, 3), padding="CIRCULAR"), jnp.float32, (2, 7, 7, 6)),
    "reflect-dilated": (lambda conv: conv(8, (3, 3), padding="REFLECT", kernel_dilation=2),
                        jnp.float32, (2, 7, 7, 6)),
    "causal-depthwise": (lambda conv: conv(6, (4,), padding="CAUSAL", feature_group_count=6),
                         jnp.float32, (2, 9, 6)),
    "strided-input-dilated": (
        lambda conv: conv(8, (3, 3), strides=2, input_dilation=2, padding=((1, 1), (1, 1))),
        jnp.float32, (2, 7, 7, 6)),
    "two-batch-dims": (lambda conv: conv(8, (3, 3)), jnp.float32, (2, 3, 7, 7, 6)),
    "unbatched": (lambda conv: conv(8, (3, 3)), jnp.float32, (7, 7, 6)),
    "masked": (lambda conv: conv(8, (3, 3), mask=MASK), jnp.float32, (2, 7, 7, 6)),
    "partitioned": (lambda conv: conv(8, (3, 3), kernel_init=nn.with_partitioning(
        nn.initializers.lecun_normal(), (None, None, None, None))), jnp.float32, (2, 7, 7, 6)),
}
CASES = ([(name, Dense, nn.Dense, *case) for name, case in LAYERS.items()]
         + [(f"general-{name}", DenseGeneral, nn.DenseGeneral, *case) for name, case in GENERAL.items()]
         + [(f"conv-{name}", Conv, nn.Conv, *case) for name, case in CONVOLUTIONS.items()])


@pytest.mark.parametrize(("ours", "flaxs", "build", "dtype", "shape"), [case[1:] for case in CASES],
                         ids=[case[0] for case in CASES])
def test_a_layer_initializes_and_computes_what_flaxs_does(ours, flaxs, build, dtype, shape):
    """Flax's parameters bit for bit, but for a batched kernel, which draws each batch member alone
    (`test_a_batched_kernel_draws_each_member_at_its_own_fan_in`), and with flax's parameters, its
    biases zero, flax's output where both sum their fp32 products alike (`FP32_SUMS`): a layer naming no
    product of its own takes the GEMM template's dispatch (`projections.dot_general`), so flax's is given
    that product; each pair drawn or computed in one program (ledger 3178)."""
    x = jnp.asarray(np.random.default_rng(0).standard_normal(shape), dtype)
    mine, theirs = build(ours), build(flaxs)
    if isinstance(theirs, nn.Dense | nn.DenseGeneral) and theirs.dot_general is None:
        theirs = theirs.clone(dot_general=projections.dot_general(_accumulated_dot_general))
    variables, drawn = jax.jit(lambda key: [layer.init(key, x) for layer in (theirs, mine)])(
        jax.random.key(0))
    if getattr(theirs, "batch_dims", ()):
        # The kernel draws a member at a time; its structure, shape, dtype and box are flax's, and
        # every other leaf flax's bit for bit.
        assert jax.tree.structure(drawn) == jax.tree.structure(variables)
        for path, leaf in jax.tree_util.tree_leaves_with_path(drawn):
            other = dict(jax.tree_util.tree_leaves_with_path(variables))[path]
            if jax.tree_util.keystr(path).endswith("['kernel']"):
                assert (leaf.shape, leaf.dtype) == (other.shape, other.dtype)
            else:
                np.testing.assert_array_equal(leaf, other)
    else:
        jax.tree.map(np.testing.assert_array_equal, drawn, variables)
    if dtype == jnp.bfloat16:  # variables restored at a dtype other than the one declared
        variables = jax.tree.map(lambda leaf: leaf.astype(jnp.bfloat16), nn.unbox(variables))
    with jax.default_matmul_precision(FP32_SUMS):
        expected, got = jax.jit(lambda variables, x: [layer.apply(variables, x) for layer in (theirs, mine)])(
            variables, x)
    assert got.dtype == expected.dtype
    np.testing.assert_array_equal(np.asarray(got, np.float32), np.asarray(expected, np.float32))


@pytest.mark.mesh(devices=2)
def test_a_headed_projection_on_an_explicit_data_split_trains_in_a_users_process(monkeypatch):
    """A `DenseGeneral` projection into heads (an attention block's) of a batch of sequences an Explicit
    data axis splits, in a process as a user's runs, without the suite's wide CPU arithmetic: its value and
    the inputs' and kernel's gradients those of the plain contraction, every sum exact (small integers),
    each placed as that one's (row 5422: a reshape of its result splitting the split rows raised
    ShardingTypeError)."""
    from dew.nn import precision

    monkeypatch.delenv(precision.WIDE_CPU_ARITHMETIC, raising=False)
    rng = np.random.default_rng(5422)
    inputs = jnp.asarray(rng.integers(-3, 4, size=(4, 3, 4)), jnp.float32)
    kernel = jnp.asarray(rng.integers(-3, 4, size=(4, 2, 3)), jnp.float32)
    layer = DenseGeneral((2, 3), use_bias=False)

    def trained(product, kernel, inputs):
        value, pull = jax.vjp(product, kernel, inputs)
        return value, *pull(jnp.round(4 * jnp.cos(value)))

    projected = functools.partial(trained, lambda k, x: layer.apply({"params": {"kernel": k}}, x))
    plain = functools.partial(trained, lambda k, x: jnp.einsum("btd,dhk->bthk", x, k))
    mesh = jax.make_mesh((2,), ("data",), (jax.sharding.AxisType.Explicit,), devices=jax.devices()[:2])
    with jax.set_mesh(mesh):
        split = jax.device_put(inputs, jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("data")))
        got_all, want_all = jax.jit(projected)(kernel, split), jax.jit(plain)(kernel, split)
    for got, want in zip(got_all, want_all, strict=True):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(want))
        assert jax.typeof(got).sharding.spec == jax.typeof(want).sharding.spec


BIAS_SEEDS = 64
"""Check 1's declared seeds for a bias summed over every position, sized by `seeds_for` on armada: the
most any layer took."""


@pytest.mark.parametrize(("layer", "shape"), [
    (Dense(16, dtype=jnp.bfloat16, param_dtype=jnp.bfloat16), (8192, 12)),
    (DenseGeneral((2, 8), dtype=jnp.bfloat16, param_dtype=jnp.bfloat16), (8192, 12)),
    (Conv(16, (3, 3), dtype=jnp.bfloat16, param_dtype=jnp.bfloat16), (8, 32, 32, 8)),
    (Conv(16, (4,), padding="CAUSAL", feature_group_count=16, dtype=jnp.bfloat16, param_dtype=jnp.bfloat16),
     (8, 1024, 16)),
], ids=["dense", "general", "conv", "causal-depthwise-conv"])
def test_a_bias_sums_its_gradient_over_every_position_at_fp32(layer, shape):
    """A bias broadcast over 8192 positions receives the sum of their cotangents; the sum is
    taken at fp32 and rounded once into the bfloat16 bias, as torch's addmm and convolution sum
    it, where a bfloat16 sum, which JAX gives a broadcast's transpose (jax-ml/jax#30310), lands
    several times further from float64."""
    variables = layer.init(jax.random.key(0), jnp.zeros(shape, jnp.bfloat16))
    out = jax.eval_shape(layer.apply, variables, jnp.zeros(shape, jnp.bfloat16)).shape

    def draw(seed):
        rng = np.random.default_rng(seed)
        return (jnp.asarray(rng.standard_normal(shape), jnp.bfloat16),
                jnp.asarray(rng.standard_normal(out), jnp.float32).astype(jnp.bfloat16).astype(jnp.float32))

    @jax.jit
    def dew(x, cotangent):
        forward = with_gradients(lambda params: layer.apply({"params": params}, x).astype(jnp.float32))
        return {"bias": forward(variables["params"], cotangent)[1]["bias"]}

    def summed(cotangent, dtype):
        """The cotangents' sum over every position in `dtype`, as torch's addmm sums a bias's."""
        terms = np.asarray(cotangent, dtype).reshape(8192, -1)
        return terms.sum(0).reshape(variables["params"]["bias"].shape)

    @as_given
    def reference(x, cotangent):
        # torch sums at fp32 and rounds once into the bfloat16 bias.
        return {"bias": np.asarray(jnp.asarray(summed(cotangent, np.float32), jnp.bfloat16), np.float64)}

    assert_as_exact(dew, reference, draw, f"{layer.__class__.__name__} bias gradient", seeds=BIAS_SEEDS,
                    truth_fn=as_given(lambda x, cotangent: {"bias": summed(cotangent, np.float64)}))


@pytest.mark.parametrize("layer", [Dense(16), DenseGeneral((2, 8))], ids=["dense", "general"])
def test_a_biased_layers_reverse_mode_holds_its_cotangent_once(layer):
    """A biased projection's reverse mode returns its input's cotangent only with its kernel's and its bias's
    gradients formed, the three through one exit barrier (`projections.dot_general`'s `bias`), where the
    bias's own rule added its own, each a bound on XLA's fusions (row 6740); and reads its parameters only
    once its cotangent has arrived, the cotangent and every parameter, frozen ones too, through one entry
    barrier (`derivatives.with_cotangent_arrived`: read ahead of it, they raised a Muon LM's need past what
    parting its stacks recovered, train 1113), its rows through none (held, they stayed live from the
    forward to the backward's start: row 15799). A frozen bias's gradient is formed nowhere, the exit
    holding the input's and the kernel's; with every parameter frozen, the entry alone holds."""
    x = jnp.ones((4, 8), jnp.float32)
    params = layer.init(jax.random.key(0), x)["params"]
    out = jax.eval_shape(lambda x: layer.apply({"params": params}, x), x).size

    def held(live):
        def loss(trained, x):
            return jnp.sum(layer.apply({"params": {**params, **trained}}, x) ** 2)

        trained = {name: params[name] for name in live}
        program = jax.make_jaxpr(jax.grad(loss, argnums=(0, 1)))(trained, x).jaxpr
        # Each barrier's operands by size (a bias's cotangent held shaped as the product broadcasts it), the
        # entry's holding the cotangent (the output's size), each exit's results ones its program returns
        # reads (`read_by`): the gradients leave through it.
        entries, exits = [], []
        for jaxpr in programs(program):
            returned = read_by(jaxpr, jaxpr.outvars)
            for eqn in jaxpr.eqns:
                if eqn.primitive is jax.lax.optimization_barrier_p:
                    sizes = sorted(var.aval.size for var in eqn.invars)
                    if out in sizes:
                        entries.append(sizes)
                    else:
                        assert all(var in returned for var in eqn.outvars)
                        exits.append(sizes)
        return entries, exits

    kernel, bias = params["kernel"].size, params["bias"].size
    entry = [sorted([out, kernel, bias])]
    assert held(("kernel", "bias")) == (entry, [sorted([x.size, kernel, bias])])
    assert held(("kernel",)) == (entry, [sorted([x.size, kernel])])
    assert held(()) == (entry, [])


def programs(jaxpr):
    """`jaxpr` and every program within it (`bodies`), each whole, its equations in order."""
    yield jaxpr
    for eqn in jaxpr.eqns:
        for body in bodies(eqn):
            yield from programs(body)


def test_a_bias_alone_moves_a_projection_whose_input_is_infinite_by_its_own_direction():
    """A projection differentiated in its bias alone moves by the bias's direction, its input and its kernel
    held, at the first order and at the second (the forward derivative of a forward derivative's value), and
    the kernel's gradient, which reads no bias, does not move with it (forward over reverse): an infinite
    input meets no zero direction of theirs (inf * 0, NaN), as the bias's own rule kept it apart from the
    product (row 6740)."""
    layer = Dense(1)
    x = jnp.full((2, 1), jnp.inf, jnp.float32)
    params = {"kernel": jnp.ones((1, 1), jnp.float32), "bias": jnp.zeros((1,), jnp.float32)}
    direction = jnp.ones((1,), jnp.float32)

    def moved(bias):
        return jax.jvp(lambda bias: layer.apply({"params": {**params, "bias": bias}}, x), (bias,),
                       (direction,))

    np.testing.assert_array_equal(np.asarray(moved(params["bias"])[1]), np.ones((2, 1), np.float32))
    _, again = jax.jvp(lambda bias: moved(bias)[0], (params["bias"],), (direction,))
    np.testing.assert_array_equal(np.asarray(again), np.ones((2, 1), np.float32))

    def kernel_gradient(bias):
        return jax.grad(lambda kernel: jnp.sum(layer.apply({"params": {"kernel": kernel, "bias": bias}}, x)))(
            params["kernel"])

    # The kernel's gradient reads no bias: its forward derivative in the bias alone is zero.
    _, turned = jax.jvp(kernel_gradient, (params["bias"],), (direction,))
    np.testing.assert_array_equal(np.asarray(turned), np.zeros((1, 1), np.float32))


BIAS_ORDER_SEEDS = 8
"""The declared seeds of check 1 on a biased projection's gradient and curvature, sized by `seeds_for` on
armada."""


@pytest.mark.parametrize(("layer", "flaxs"), [
    (Dense(16), nn.Dense(16)), (DenseGeneral((2, 8)), nn.DenseGeneral((2, 8))),
    (DenseGeneral((2, 8), batch_dims=(0,)), nn.DenseGeneral((2, 8), batch_dims=(0,)))],
    ids=["dense", "general", "batched"])
def test_a_biased_layers_gradient_and_curvature_are_as_exact_as_flaxs(layer, flaxs):
    """A biased projection's gradient and its curvature along a direction of its parameters (the gradient's
    forward derivative: a Hessian's action, its kernel and bias terms mixed) under a loss nonlinear in its
    output, on par with flax's own layer (check 1, its float64 run the truth): the bias's derivatives taken
    inside the product's rule (`projections.dot_general`'s `bias`) are its own at every order, a batched
    kernel's bias each member's own (row 6740)."""
    x = jnp.zeros((4, 6, 12), jnp.float32)
    shapes = jax.eval_shape(lambda: layer.init(jax.random.key(0), x)["params"])

    def arm(module):
        def run(params, x, direction):
            def loss(params):
                return jnp.sum(jnp.tanh(module.apply({"params": params}, x)) ** 2)

            gradient, curvature = jax.jvp(jax.grad(loss), (params,), (direction,))
            return {"gradient": gradient, "curvature": curvature}
        return run

    def draw(seed):
        rng = np.random.default_rng([6740, seed])

        def drawn():
            return jax.tree.map(lambda leaf: rng.standard_normal(leaf.shape).astype(np.float32) * 0.3,
                                shapes)

        return drawn(), rng.standard_normal(x.shape).astype(np.float32), drawn()

    assert_as_exact(jax.jit(arm(layer)), jax.jit(arm(flaxs)), draw, f"{layer.__class__.__name__} curvature",
                    seeds=BIAS_ORDER_SEEDS)


SPLIT = {"conv": (Conv(3, (3, 3)), (8, 32, 32, 4), 256), "dense": (Dense(3), (8, 32, 32, 4), 256)}
"""Each split bias gradient's layer, input shape and declared seeds for check 1 (`assert_as_exact`),
sized by `seeds_for` on armada: a U-ViT's output convolution, and a projection over the same positions.
Three elements a draw take 256 draws to resolve the factor."""


@pytest.mark.mesh(devices=8)
@pytest.mark.parametrize("site", sorted(SPLIT))
def test_a_bias_gradient_is_as_exact_however_its_positions_are_split(site):
    """A bias's gradient sums its cotangents over every position, and is as exact with the batch
    split over eight devices as on one: check 1 over the site's seeds, truth the cotangents' float64
    sum. A CPU sums each shard's in float64 and their total before it rounds (`precision.spread`);
    a plain sum of each device's shard was 5.7 times as far from float64 (ledger 833). Under check 1's
    stated fp32 sums each arm's is a product's fp32 sum, whatever XLA's CPU fusions sum a reduction by
    (row 4520)."""
    layer, shape, seeds = SPLIT[site]
    variables = layer.init(jax.random.key(0), jnp.zeros(shape, jnp.float32))
    out = jax.eval_shape(layer.apply, variables, jnp.zeros(shape, jnp.float32)).shape
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:8]), ("batch",))
    rows = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("batch"))
    whole = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())

    def gradient(x, cotangent):
        forward = with_gradients(lambda params: layer.apply({"params": params}, x))
        _, grads = forward(variables["params"], cotangent)
        return {"bias": grads["bias"]}

    def draw(seed):
        rng = np.random.default_rng(seed)
        return rng.standard_normal(shape).astype(np.float32), rng.standard_normal(out).astype(np.float32)

    split = jax.jit(gradient, in_shardings=(rows, rows), out_shardings=whole)
    alone = jax.jit(gradient)

    @as_given
    def truth(x, cotangent):
        return {"bias": np.asarray(cotangent, np.float64).reshape(-1, out[-1]).sum(0)}

    assert_as_exact(split, alone, draw, f"{site} bias gradient", seeds=seeds, truth_fn=truth)


def test_a_bias_over_no_positions_has_a_zero_gradient_under_fp32_sums():
    """A Dense over an empty batch adds its bias to no position, and its gradient, a sum over none, is zero
    under check 1's stated fp32 sums (`FP32_SUMS`), whose spread sums its positions in blocks (row 4520)
    as it is without them."""
    layer = Dense(3)
    variables = layer.init(jax.random.key(0), jnp.zeros((2, 4), jnp.float32))
    x = jnp.zeros((0, 4), jnp.float32)
    for stated in (False, True):
        with jax.default_matmul_precision(FP32_SUMS if stated else None):
            grads = jax.jit(jax.grad(lambda params: jnp.sum(layer.apply({"params": params}, x))))(
                variables["params"])
        np.testing.assert_array_equal(np.asarray(grads["bias"]), np.zeros(3, np.float32))


@pytest.mark.parametrize("layer", [
    Dense(8, dtype=jnp.bfloat16, param_dtype=jnp.bfloat16),
    DenseGeneral((2, 4), dtype=jnp.bfloat16, param_dtype=jnp.bfloat16),
    Conv(8, (3, 3), dtype=jnp.bfloat16, param_dtype=jnp.bfloat16),
], ids=["dense", "general", "conv"])
def test_a_layer_adds_its_bias_at_its_outputs_rank(layer):
    """Under `jax_numpy_rank_promotion='raise'`, which flax's layers run under, a layer adds its
    bias reshaped to its output's rank, forward and backward, as flax's own does."""
    x = jnp.ones((2, 7, 7, 6) if isinstance(layer, Conv) else (4, 6), jnp.bfloat16)
    with jax.numpy_rank_promotion("raise"):
        variables = layer.init(jax.random.key(0), x)
        jax.grad(lambda params: jnp.sum(layer.apply({"params": params}, x).astype(jnp.float32)))(
            variables["params"])


BIASED_SEEDS = {False: 8, True: 8}
"""The biased bf16 projection's declared draws against torch's nn.Linear (check 1), Dense and
DenseGeneral, sized by `seeds_for` paired with Dew's projection on the CPU and an A100."""


def _torch_linear(dtype):
    """torch's nn.Linear in `dtype` over the drawn inputs, kernel and bias, its output as float64:
    `run(x, kernel, bias)`."""
    import torch

    def run(x, kernel, bias):
        weight, shift, inputs = (torch.tensor(np.asarray(a, np.float64)).to(dtype)
                                 for a in (kernel.T, bias, x))
        return torch.nn.functional.linear(inputs, weight, shift).double().numpy()
    return as_given(run)


@pytest.mark.parametrize("general", [False, True], ids=["dense", "general"])
def test_a_biased_bf16_projection_is_as_exact_as_torchs(general):
    """A bfloat16 projection with a bias, Llama's and Qwen's query, key and value, is on par with
    torch's bfloat16 nn.Linear over the same bfloat16 weights and inputs from its float64 run over drawn
    ones (check 1): torch's addmm rounds product and bias once, Dew as flax does, the product first."""
    import torch

    layer = (DenseGeneral(32, dtype=jnp.bfloat16, param_dtype=jnp.bfloat16) if general
             else Dense(32, dtype=jnp.bfloat16, param_dtype=jnp.bfloat16))

    def draw(seed):
        """The inputs, the kernel and the bias, each a bfloat16 value."""
        rng = np.random.default_rng(seed)
        drawn = (rng.standard_normal((512, 64)), rng.standard_normal((64, 32)) * 0.1, rng.standard_normal(32))
        return tuple(np.asarray(jnp.asarray(value, jnp.bfloat16), np.float32) for value in drawn)

    def projected(x, kernel, bias):
        params = {"params": {"kernel": kernel.astype(jnp.bfloat16), "bias": bias.astype(jnp.bfloat16)}}
        return layer.apply(params, x.astype(jnp.bfloat16))

    assert_as_exact(projected, _torch_linear(torch.bfloat16), draw, "projection", seeds=BIASED_SEEDS[general],
                    truth_fn=_torch_linear(torch.float64))


@pytest.mark.parametrize("general", [False, True], ids=["dense", "general"])
def test_a_bf16_projection_with_an_fp32_bias_rounds_its_product_and_bias_once(general):
    """A bfloat16 projection whose bias is stored at fp32, a mixed-precision model's, adds that bias to its
    fp32 product and rounds once, as torch's addmm rounds product and bias (row 634): on par with torch's
    bfloat16 nn.Linear over the same bfloat16 inputs and kernel and the bias rounded to bfloat16, as
    autocast feeds it, from its float64 run over the drawn values (check 1)."""
    import torch

    layer = (DenseGeneral(32, dtype=jnp.bfloat16, param_dtype=jnp.float32) if general
             else Dense(32, dtype=jnp.bfloat16, param_dtype=jnp.float32))

    def draw(seed):
        """The inputs and the kernel, each a bfloat16 value, and the bias an fp32 one."""
        rng = np.random.default_rng(seed)
        x, kernel = (np.asarray(jnp.asarray(value, jnp.bfloat16), np.float32)
                     for value in (rng.standard_normal((512, 64)), rng.standard_normal((64, 32)) * 0.1))
        return x, kernel, rng.standard_normal(32).astype(np.float32)

    def projected(x, kernel, bias):
        params = {"params": {"kernel": jnp.asarray(kernel, jnp.float32),
                             "bias": jnp.asarray(bias, jnp.float32)}}
        return layer.apply(params, jnp.asarray(x, jnp.bfloat16))

    assert_as_exact(projected, _torch_linear(torch.bfloat16), draw, "fp32-biased projection",
                    seeds=BIASED_SEEDS[general], truth_fn=_torch_linear(torch.float64))


def _routed(grouped_matmul: str):
    """The context a projection's dispatch runs under: the GEMM template named (`'mosaic'`) on an assumed
    H100, its launches interpreted on this CPU, or XLA's program named (`'xla'`), which takes none."""
    from dew.nn.kernels import generation

    stack = contextlib.ExitStack()
    stack.enter_context(generation.assumed("sm90", interpreted=True))
    stack.enter_context(generation.chosen(grouped_matmul=grouped_matmul))
    return stack


def _bound(layer, params, x) -> list:
    """The bias sides the Mosaic GPU launches of `layer`'s forward over `x` read, lowered for a compile-only
    H100 with the template named (`kernel_compile.lowered_for`): each launch's operands of the bias's own
    width, fp32, its `[1, N]` side as the launch reads it (`projections.bias_epilogue`), in its live
    program."""
    from kernel_compile import lowered_for

    from dew.nn.kernels import generation
    from dew.nn.kernels.lowered import kernel_calls

    width = params["params"]["bias"].shape[-1]
    shapes = tuple(jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype), held)
                   for held in (params, x))
    with generation.chosen(grouped_matmul="mosaic"):
        calls = kernel_calls(lowered_for(layer.apply, shapes, "sm90"))
    return [typed for call in calls if call.kind == "mosaic_gpu" for typed in call.signature[0]
            if typed[1] == "f32" and math.prod(typed[0]) == width and typed[0][-1] == width]


BOUNDARY = 257
"""A product bfloat16 holds no value of (its neighbours 256 and 258, the tie to the even 256): beside a bias
of 1, rounded to 256 first and the bias added after (flax's order), 256 again; added to the fp32
accumulator and rounded once (a 16-bit layer's fp32 bias, torch's addmm), 258."""


@pytest.mark.parametrize("general", [False, True], ids=["dense", "general"])
def test_a_biased_layers_template_launch_adds_its_bias_in_its_epilogue_as_flax_adds_it(general):
    """A bfloat16 Dense, and an unbatched DenseGeneral whose bias it shapes `[1, N]`, its bias bfloat16: its
    forward's live program lowered for an H100 with the template named reads the bias in its launch
    (`_bound`), and run on the template (`_routed('mosaic')`) its epilogue rounds the product, then adds the
    bias as flax adds it, so a product `BOUNDARY` and a bias of 1 give 256, XLA's program's
    (`_routed('xla')`) output, its values unchanged by the fused add; its forward and gradients run under
    rank promotion and dtype promotion refused, each gradient its parameter's dtype on both routes."""
    width, depth = 128, 384
    layer = (DenseGeneral(width, dtype=jnp.bfloat16, param_dtype=jnp.bfloat16) if general
             else Dense(width, dtype=jnp.bfloat16, param_dtype=jnp.bfloat16))
    x = jnp.ones((64, depth), jnp.bfloat16)
    kernel = np.zeros((depth, width), np.float32)
    kernel[:BOUNDARY] = 1.0
    params = {"params": {"kernel": jnp.asarray(kernel, jnp.bfloat16),
                         "bias": jnp.ones((width,), jnp.bfloat16)}}
    assert _bound(layer, params, x)
    found = {}
    for route in ("mosaic", "xla"):
        with _routed(route), jax.numpy_rank_promotion("raise"), jax.numpy_dtype_promotion("strict"):
            out, pull = jax.vjp(layer.apply, params, x)
            gradients = pull(jnp.ones_like(out))
        found[route] = np.asarray(out, np.float32)
        assert {leaf.dtype for leaf in jax.tree.leaves(gradients[0])} == {jnp.dtype(jnp.bfloat16)}
    assert np.all(found["mosaic"] == 256.0) and np.all(found["xla"] == 256.0), found


def test_an_fp32_biased_layers_epilogue_is_its_once_rounded_product():
    """A bfloat16 Dense whose bias is stored at fp32 (`_rounds_once`): its forward's live H100 program reads
    the bias in its launch (`_bound`, the projection's one dispatch, `projections.bias_hook`), and run on the
    template its output and every gradient are the once-rounded product's of XLA's program
    (`_routed('xla')`, fp32 sums and the bias rounded once), bit for bit (small integer operands: every sum
    exact), a product `BOUNDARY` and a bias of 1 258 on both, its bias's gradient fp32."""
    rng = np.random.default_rng(15130)
    x = jnp.asarray(rng.integers(-3, 4, size=(64, 128)), jnp.bfloat16)
    kernel = rng.integers(-3, 4, size=(128, 192)).astype(np.float32)
    bias = (rng.integers(-8, 9, size=(192,)) / 4).astype(np.float32)
    cotangent = jnp.asarray(rng.integers(-2, 3, size=(64, 192)), jnp.bfloat16)
    layer = Dense(192, dtype=jnp.bfloat16, param_dtype=jnp.float32)
    params = {"params": {"kernel": jnp.asarray(kernel), "bias": jnp.asarray(bias)}}
    assert _bound(layer, params, x)
    found = []
    for route in ("mosaic", "xla"):
        with _routed(route), jax.numpy_rank_promotion("raise"):
            out, pull = jax.vjp(layer.apply, params, x)
            found.append((out, pull(cotangent)))
    for templated, xla in zip(jax.tree.leaves(found[0]), jax.tree.leaves(found[1]), strict=True):
        assert templated.dtype == xla.dtype, (templated.dtype, xla.dtype)
        np.testing.assert_array_equal(np.asarray(templated, np.float32), np.asarray(xla, np.float32))
    assert found[0][1][0]["params"]["bias"].dtype == jnp.float32
    boundary = np.zeros((384, 128), np.float32)
    boundary[:BOUNDARY] = 1.0
    wide = Dense(128, dtype=jnp.bfloat16, param_dtype=jnp.float32)
    held = {"params": {"kernel": jnp.asarray(boundary), "bias": jnp.ones((128,), jnp.float32)}}
    for route in ("mosaic", "xla"):
        with _routed(route):
            out = wide.apply(held, jnp.ones((64, 384), jnp.bfloat16))
        assert np.all(np.asarray(out, np.float32) == 258.0), route


def test_an_fp32_biased_layers_tangent_is_its_widened_products_on_every_route():
    """A bfloat16 Dense with its bias stored fp32 is linearized as one whichever route computes its value:
    its tangent each direction's product rounded to bfloat16 before the bias's direction joins it
    (`dense._widened`), on the template (its epilogue's value, the widened product's tangent) as on XLA's
    program, bit for bit: a column `[1, 2^-8, 0, ...]`, an input direction `[1, 1, 0, ...]` and a bias
    direction -1 give 0, where an fp32 sum of the products gives 2^-8 (row 13701)."""
    kernel = np.zeros((128, 128), np.float32)
    kernel[0, 0], kernel[1, 0] = 1.0, 2.0 ** -8
    layer = Dense(128, dtype=jnp.bfloat16, param_dtype=jnp.float32)
    params = {"kernel": jnp.asarray(kernel, jnp.bfloat16).astype(jnp.float32),
              "bias": jnp.zeros((128,), jnp.float32)}
    x = jnp.ones((64, 128), jnp.bfloat16)
    direction = jnp.zeros((64, 128), jnp.bfloat16).at[:, :2].set(1.0)

    def tangent(route):
        def run(inputs, bias):
            return layer.apply({"params": {**params, "bias": bias}}, inputs)

        with _routed(route):
            _, out = jax.jvp(run, (x, params["bias"]), (direction, jnp.full((128,), -1.0, jnp.float32)))
        return np.asarray(out, np.float32)

    templated, xla = tangent("mosaic"), tangent("xla")
    np.testing.assert_array_equal(templated.view(np.uint32), xla.view(np.uint32))
    assert xla[0, 0] == 0.0


@pytest.mark.parametrize("recipe", ["blockwise_fp8", "nvfp4"])
def test_a_biased_layer_under_a_recipe_quantizes_its_product_on_every_route(recipe):
    """A bfloat16 Dense whose fp32 bias rounds once with its product (`_rounds_once`), its run training in a
    low-precision `recipe` that takes its block-aligned projection: the recipe quantizes its product whichever
    route is named (no epilogue takes the bias past the recipe, `projections.bias_hook`), so the template's
    output is XLA's under the recipe, bit for bit, and neither is the product unquantized (its kernel's
    `1 + 2^-5` entries beside ones, which no FP8 or FP4 block holds)."""
    from dew.nn.kernels.generation import run_precision
    from dew.nn.numerics import DTYPE_PRESETS, LowPrecision, Numerics, projection_role

    rng = np.random.default_rng(15132)
    x = jnp.ones((128, 128), jnp.bfloat16)
    kernel = np.where(rng.random((128, 256)) < 0.5, 1.0, 1.0 + 2.0 ** -5).astype(np.float32)
    layer = Dense(256, dtype=jnp.bfloat16, param_dtype=jnp.float32)
    params = {"params": {"kernel": jnp.asarray(kernel), "bias": jnp.ones((256,), jnp.float32)}}
    numerics = Numerics(DTYPE_PRESETS["bf16-mixed"], low_precision=LowPrecision(recipe=recipe))
    found = {}
    for route in ("mosaic", "xla"):
        with _routed(route), run_precision(numerics), projection_role("mixer"):
            found[route] = np.asarray(layer.apply(params, x), np.float32)
    with _routed("xla"):
        plain = np.asarray(layer.apply(params, x), np.float32)
    np.testing.assert_array_equal(found["mosaic"], found["xla"])
    assert not np.array_equal(found["xla"], plain)


def test_vmapped_biased_layers_with_their_own_parameters_are_their_own_calls():
    """Three bfloat16 Dense calls of distinct parameter sets and inputs, vmapped on the template
    (`_routed('mosaic')`: GEMM's batching folds the bias's `[1, N]` side to `[B, N]`), are each call's own,
    its output and every gradient, bit for bit (small integer operands: every sum exact), under rank promotion
    refused."""
    rng = np.random.default_rng(15133)
    layer = Dense(128, dtype=jnp.bfloat16, param_dtype=jnp.bfloat16)

    def drawn(shape, scale=3):
        return jnp.asarray(rng.integers(-scale, scale + 1, size=shape), jnp.bfloat16)

    params = {"params": {"kernel": drawn((3, 256, 128)), "bias": drawn((3, 128), 8)}}
    x, cotangent = drawn((3, 32, 256)), drawn((3, 32, 128), 2)
    with _routed("mosaic"), jax.numpy_rank_promotion("raise"):
        out, pull = jax.vjp(jax.vmap(layer.apply), params, x)
        mapped = (out, pull(cotangent))
        alone = []
        for member in range(3):
            own = jax.tree.map(lambda leaf, member=member: leaf[member], (params, x))
            out, pull = jax.vjp(layer.apply, *own)
            alone.append((out, pull(cotangent[member])))
    stacked = jax.tree.map(lambda *leaves: jnp.stack(leaves), *alone)
    for found, want in zip(jax.tree.leaves(mapped), jax.tree.leaves(stacked), strict=True):
        np.testing.assert_array_equal(np.asarray(found, np.float32), np.asarray(want, np.float32))


def test_nested_vmaps_over_a_bias_bank_alone_are_each_biased_call():
    """A bfloat16 Dense whose rows and kernel are shared and whose `[2, 3, N]` bias bank two nested vmaps map
    alone, on the template (`_routed('mosaic')`): each of its six calls is its own biased call, its output
    and its bias's gradient, bit for bit (small integer operands: every sum exact), where the inner vmap's
    grouped launch left the outer one a mapped side it could not fold (GEMM runs the named kernel once a
    batch element, 6bc8fb22a)."""
    rng = np.random.default_rng(15135)
    layer = Dense(128, dtype=jnp.bfloat16, param_dtype=jnp.bfloat16)
    kernel = jnp.asarray(rng.integers(-3, 4, size=(256, 128)), jnp.bfloat16)
    x = jnp.asarray(rng.integers(-3, 4, size=(32, 256)), jnp.bfloat16)
    biases = jnp.asarray(rng.integers(-8, 9, size=(2, 3, 128)), jnp.bfloat16)
    cotangent = jnp.asarray(rng.integers(-2, 3, size=(2, 3, 32, 128)), jnp.bfloat16)

    def call(bias):
        return layer.apply({"params": {"kernel": kernel, "bias": bias}}, x)

    with _routed("mosaic"):
        out, pull = jax.vjp(jax.vmap(jax.vmap(call)), biases)
        mapped = (out, pull(cotangent)[0])
    for outer in range(2):
        for inner in range(3):
            own, pull = jax.vjp(call, biases[outer, inner])
            for found, want in ((mapped[0][outer, inner], own), (mapped[1][outer, inner],
                                                                   pull(cotangent[outer, inner])[0])):
                np.testing.assert_array_equal(np.asarray(found, np.float32), np.asarray(want, np.float32))


def test_a_bias_a_mesh_splits_takes_no_epilogue_its_whole_twin_takes():
    """With the template named, a bfloat16 Dense's product whose bias two compile-only H100s split along an
    Explicit axis takes no epilogue (`projections.bias_hook`, `launched_whole`: a launch refuses a split
    side), so the product runs its bare launch and adds the bias after it; its twin, the same rows, kernel
    and bias whole on one compile-only H100, joins the launch's epilogue. (Over two devices outside a
    shard_map the template refuses even whole operands, GEMM's placement rule, so the whole twin is one
    device's.)"""
    from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec

    from dew.nn.kernels import generation, projections

    hooked = []

    def decided(rows, kernel, bias):
        # The decision on the traced operands, placed as the step places them.
        hooked.append(projections.bias_hook(rows, kernel, bias, jnp.bfloat16, None) is not None)
        return rows

    for count, spec in ((2, PartitionSpec("data")), (1, PartitionSpec())):
        gpus = generation.compile_only_gpus("sm90", count, 80 * 2 ** 30)
        mesh = Mesh(np.asarray(gpus), ("data",), axis_types=(AxisType.Explicit,))

        def placed(shape, spec, mesh=mesh):
            return jax.ShapeDtypeStruct(shape, jnp.bfloat16, sharding=NamedSharding(mesh, spec))

        with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"), jax.set_mesh(mesh):
            jax.jit(decided).trace(placed((16, 256), PartitionSpec()), placed((256, 128), PartitionSpec()),
                                   placed((128,), spec))
    assert hooked == [False, True], hooked


def _stand_in_cutlass(monkeypatch) -> None:
    """A dew_cutlass wheel for a CPU's trace (no CPU runs its kernels): its targets, its sm90 build (every
    Hopper part runs it, `architecture`) and that build's one kernel, what a route to CUTLASS and its launch
    read of the wheel (`generation.cutlass_built`, `grouped_cutlass.cutlass_tile`)."""
    import importlib.machinery
    import types

    kernel = types.SimpleNamespace(tile=(128, 256, 64), stages=4, consumers=256, cluster=2,
                                   instructions="wgmma")
    wheel = types.ModuleType("dew_cutlass")
    vars(wheel).update(
        __spec__=importlib.machinery.ModuleSpec("dew_cutlass", None, origin="stand-in://dew_cutlass/sm90"),
        TARGETS=("dew_cutlass_gmm", "dew_cutlass_tgmm"),
        KERNELS={("sm90", "bfloat16"): kernel, ("sm90", "float32"): kernel}, registered=lambda: None,
        architecture=lambda major, minor: "sm90" if major == 9 else None)
    monkeypatch.setitem(sys.modules, "dew_cutlass", wheel)


def test_a_biased_layer_under_a_kernel_taking_no_epilogue_reaches_its_bare_cutlass_launch(monkeypatch):
    """A biased bfloat16 Dense whose run names CUTLASS on an H100 (a stand-in wheel's trace,
    `_stand_in_cutlass`), which takes no epilogue: its dispatch asks the hooked launch
    (`gemm.epilogue_capable`), which CUTLASS is not, and its forward reaches CUTLASS's bare FFI call, which
    reads no bias, the bias added after it, no refusal raised."""
    from reference_error import equations

    from dew.nn.kernels import generation

    _stand_in_cutlass(monkeypatch)
    layer = Dense(256, dtype=jnp.bfloat16, param_dtype=jnp.bfloat16)
    x = jax.ShapeDtypeStruct((128, 256), jnp.bfloat16)
    params = {"params": {"kernel": jax.ShapeDtypeStruct((256, 256), jnp.bfloat16),
                         "bias": jax.ShapeDtypeStruct((256,), jnp.bfloat16)}}
    with generation.assumed("sm90"), generation.chosen(grouped_matmul="cutlass"):
        graph = jax.make_jaxpr(layer.apply)(params, x)
    calls = [eqn for eqn in equations(graph, platform="cuda") if eqn.primitive.name == "ffi_call"]
    assert {eqn.params["target_name"] for eqn in calls} == {"dew_cutlass_gmm"}, calls
    assert not any(tuple(var.aval.shape) in {(256,), (1, 256)} for eqn in calls for var in eqn.invars)


@pytest.mark.parametrize("stored", [jnp.bfloat16, jnp.float32], ids=["bfloat16 bias", "fp32 bias"])
def test_a_biased_layers_columns_take_their_own_product_beside_its_epilogue(stored):
    """A bfloat16 Dense whose whole call adds its bias in the template launch's epilogue (`_bound`) reads its
    columns apart (`column_product`) by their own product and their bias's columns, added as its call adds
    them: its whole call's columns, bit for bit, a bfloat16 bias rounded twice (flax's order: a product
    `BOUNDARY` and a bias of 1 give 256) and an fp32-stored one rounded once with its product (258), its
    column 10's bias -255.5, which bfloat16 holds no value of, kept whole (1.5, where a narrowed bias gives
    1)."""
    from dew.nn.dense import column_product

    layer = Dense(192, dtype=jnp.bfloat16, param_dtype=stored)
    kernel = np.zeros((384, 192), np.float32)
    kernel[:BOUNDARY] = 1.0
    bias = np.ones((192,), np.float32)
    expected = np.full((192,), 256.0 if stored == jnp.bfloat16 else 258.0, np.float32)
    if stored == jnp.float32:
        bias[10], expected[10] = -255.5, 1.5
    params = {"params": {"kernel": jnp.asarray(kernel, stored), "bias": jnp.asarray(bias, stored)}}
    rows = jnp.ones((64, 384), jnp.bfloat16)
    spans = ((5, 70), (130, 161))
    assert _bound(layer, params, rows)
    with _routed("mosaic"):
        apart = layer.apply(params, rows, method=lambda module, rows: column_product(module, rows, spans))
        whole = np.asarray(layer.apply(params, rows), np.float32)
    assert apart is not None
    got = np.asarray(apart, np.float32)
    np.testing.assert_array_equal(got, np.concatenate([whole[:, start:end] for start, end in spans], axis=-1))
    selected = np.concatenate([expected[start:end] for start, end in spans])
    np.testing.assert_array_equal(got, np.broadcast_to(selected, got.shape))


def test_a_once_rounded_layers_bias_direction_alone_meets_no_held_infinity():
    """A bfloat16 Dense whose fp32 bias its launch rounds once with its product, its kernel holding an
    infinity: its tangent along its bias alone, its kernel and rows held, is that direction rounded, 1
    everywhere, on the template (`_routed('mosaic')`) as on XLA's program, never a held kernel's zero
    direction times its infinity."""
    layer = Dense(128, dtype=jnp.bfloat16, param_dtype=jnp.float32)
    kernel = np.zeros((128, 128), np.float32)
    kernel[0, 0] = np.inf
    rows = jnp.ones((64, 128), jnp.bfloat16)

    def output(bias):
        return layer.apply({"params": {"kernel": jnp.asarray(kernel), "bias": bias}}, rows)

    for route in ("mosaic", "xla"):
        with _routed(route):
            _, tangent = jax.jvp(output, (jnp.zeros(128, jnp.float32),), (jnp.ones(128, jnp.float32),))
        assert np.all(np.asarray(tangent, np.float32) == 1.0), (route, tangent)


BIAS_EPILOGUE_SEEDS = 8
"""Check 1's declared seeds of a bfloat16 bias added in the template's epilogue."""


def test_a_bfloat16_bias_added_in_the_epilogue_is_on_par_with_one_added_past_the_product():
    """A bfloat16 Dense with a bfloat16 bias on the GEMM template takes its bias in the launch's epilogue in
    flax's order (its product rounded, the bias added, the sum rounded), where XLA's program
    (`_routed('xla')`) adds it to its own product past the GEMM: its output and every gradient on par with
    XLA's from the float64 layer's over drawn values (check 1), the two products summed in their own
    orders."""
    layer = Dense(192, dtype=jnp.bfloat16, param_dtype=jnp.bfloat16)
    wide = Dense(192, dtype=jnp.float64, param_dtype=jnp.float64)

    def draw(seed):
        rng = np.random.default_rng([15131, seed])
        x, kernel, bias, cotangent = (np.asarray(jnp.asarray(value, jnp.bfloat16), np.float32) for value in (
            rng.standard_normal((64, 128)), rng.standard_normal((128, 192)) / 11, rng.standard_normal(192),
            rng.standard_normal((64, 192))))
        return x, kernel, bias, cotangent

    def run(layer, dtype, route):
        def ran(x, kernel, bias, cotangent):
            params = {"params": {"kernel": jnp.asarray(kernel, dtype), "bias": jnp.asarray(bias, dtype)}}
            with contextlib.nullcontext() if route is None else _routed(route):
                out, pull = jax.vjp(layer.apply, params, jnp.asarray(x, dtype))
                return out, pull(jnp.asarray(cotangent, dtype))
        return ran

    def truth(*drawn):
        with jax.enable_x64(new_val=True):
            return run(wide, jnp.float64, None)(*drawn)

    assert_as_exact(run(layer, jnp.bfloat16, "mosaic"), dew_path(run(layer, jnp.bfloat16, "xla")), draw,
                    "bfloat16 bias in the epilogue", seeds=BIAS_EPILOGUE_SEEDS, truth_fn=truth)


@pytest.mark.parametrize("general", [False, True], ids=["dense", "general"])
def test_a_biased_bf16_layer_quantizes_its_product(general):
    """A bfloat16 layer whose bias follows its product takes the product as flax does: Qwix
    quantizes it in training and serving, so both move off the unquantized output."""
    x = jnp.asarray(np.random.default_rng(6).standard_normal((4, 32)), jnp.bfloat16)
    biases = nn.initializers.normal(1.0)
    layer = (DenseGeneral((2, 16), dtype=jnp.bfloat16, param_dtype=jnp.bfloat16, bias_init=biases) if general
             else Dense(32, dtype=jnp.bfloat16, param_dtype=jnp.bfloat16, bias_init=biases))
    variables = layer.init(jax.random.key(0), x)
    plain = np.asarray(layer.apply(variables, x), np.float32)
    trained = np.asarray(Quantization().apply(layer).apply(variables, x), np.float32)
    model, stored = quantize_for_serving(layer, variables, Quantization(), x)
    served = np.asarray(model.apply(stored, x), np.float32)
    assert np.abs(trained - plain).max() > 0
    assert np.abs(served - plain).max() > 0


def test_a_cpu_blocks_a_float32_convolutions_contraction_where_its_partials_stay_finite():
    """On a CPU a float32 convolution's long channel contraction sums in channel blocks
    (`conv._channel_blocked`, rows 15316, 15317), but a result its partials take past float32's range is the
    one convolution's: a 1x1 convolution over 128 input channels whose first 64 sum to float32's largest
    negated and the next to twice its largest gives its largest, where the partials' sum overflows; and so
    does a reverse pass's: one input channel to 128 outputs, the first 64 weights its largest negated and the
    next two its largest, its every value finite, takes its input's gradient under a cotangent of ones as the
    one convolution's, its largest, where the blocked transposes' sum overflows. A 16-bit one sums its whole
    contraction before it rounds once, as its one convolution does: a bf16 one whose first 64 sum to 257 and
    the next to -256 gives 1, where partials rounded to bf16 apart give 0. A convolution of no output
    channels gives its empty result, no blocks to split; and a 9x9 one of three input channels, which its
    contraction would cut into four blocks, sums in two, its third channel among them."""
    from dew.nn.conv import _conv_general_dilated

    numbers = ("NHWC", "HWIO", "NHWC")
    largest = float(jnp.finfo(jnp.float32).max)

    def convolved(dtype, entries: dict[int, float], features: int = 1) -> np.ndarray:
        taps = jnp.zeros((1, 1, 128, features), dtype)
        for channel, value in entries.items():
            taps = taps.at[0, 0, channel, 0].set(value)
        rows = jnp.ones((1, 1, 1, 128), dtype)
        return np.asarray(_conv_general_dilated(rows, taps, (1, 1), "VALID", dimension_numbers=numbers),
                          np.float32)

    assert convolved(jnp.float32, {0: -largest, 64: largest, 65: largest}).tolist() == [[[[largest]]]]
    assert convolved(jnp.bfloat16, {0: 256.0, 1: 1.0, 64: -256.0}).tolist() == [[[[1.0]]]]
    assert convolved(jnp.float32, {}, features=0).shape == (1, 1, 1, 0)
    # Four blocks the contraction asks for, three channels to block: a count of blocks the tree sums whole,
    # the third channel's ones (a 9x9 window's 81 taps) in its sum.
    third = jnp.zeros((9, 9, 3, 1), jnp.float32).at[:, :, 2, 0].set(1.0)
    lit = jnp.zeros((1, 9, 9, 3), jnp.float32).at[..., 2].set(1.0)
    thirds = _conv_general_dilated(lit, third, (1, 1), "VALID", dimension_numbers=numbers)
    assert np.asarray(thirds).tolist() == [[[[81.0]]]]

    fanned = jnp.zeros((1, 1, 1, 128), jnp.float32).at[0, 0, 0, 0].set(-largest)
    fanned = fanned.at[0, 0, 0, 64].set(largest).at[0, 0, 0, 65].set(largest)
    value, pullback = jax.vjp(
        lambda rows: _conv_general_dilated(rows, fanned, (1, 1), "VALID", dimension_numbers=numbers),
        jnp.ones((1, 1, 1, 1), jnp.float32))
    (gradient,) = pullback(jnp.ones(value.shape, jnp.float32))
    assert bool(jnp.all(jnp.isfinite(value))) and np.asarray(gradient).tolist() == [[[[largest]]]]


@pytest.mark.mesh(devices=4)
@pytest.mark.parametrize("layout", ["rows beside split input features",
                                    "a replicated axis beside split rows"])
def test_a_convolution_split_over_a_mesh_computes_as_one_device_does(layout):
    """A `Conv` under a mesh, its operands placed as XLA's SPMD partitioner places them, computes its output
    and its input, kernel and bias cotangents as one device does, the two within fp32's bound on two orders
    of one sum: a 3x3 convolution whose input rows split over one axis and its kernel's input features over
    another (a halo beside split input features), and a strided 4x4 patch embedding whose output rows and
    cotangent split over the sequence axis while the data axis holds its input replicated, whose kernel
    gradient XLA once added again on every replica (openxla/xla#49382, fixed at the JAX Dew pins). Channels
    few enough that a CPU convolves each whole (`conv._channel_blocks`), so the partitioner's own
    convolution runs."""
    from jax.sharding import NamedSharding, PartitionSpec as P
    from reference_error import assert_fp32_reduction_bound

    from dew.training import MeshSpec

    rng = np.random.default_rng(5665)
    if layout == "rows beside split input features":
        layer, shape, out_shape, window = Conv(8, (3, 3)), (4, 8, 8, 8), (4, 8, 8, 8), 9
        mesh = MeshSpec(fsdp=2, tensor=2).build(jax.devices()[:4])
        rows, kernel, out = P(None, "fsdp"), P(None, None, "tensor"), P(None, "fsdp")
    else:
        layer, shape, out_shape = Conv(4, (4, 4), strides=4, padding="VALID"), (4, 16, 16, 3), (4, 4, 4, 4)
        window = 16
        mesh = MeshSpec(sequence=2).build(jax.devices()[:4])
        rows, kernel, out = P(), P(), P(None, "sequence")
    x = rng.normal(size=shape).astype(np.float32)
    params = nn.unbox(layer.init(jax.random.key(0), x[:1]))["params"]
    dy = rng.normal(size=out_shape).astype(np.float32)

    def pulled(inputs, variables, cotangent, placed=None):
        def run(inputs, variables):
            y = layer.apply({"params": variables}, inputs)
            return y if placed is None else jax.lax.with_sharding_constraint(y, placed)
        y, pullback = jax.vjp(run, inputs, variables)
        dx, grads = pullback(cotangent)
        return y, dx, grads["kernel"], grads["bias"]

    alone = jax.jit(pulled)(x, params, dy)
    # Each sum's absolute products, the bound's scale: the same sums over the operands' magnitudes.
    magnitudes = jax.jit(pulled)(np.abs(x), jax.tree.map(np.abs, params), np.abs(dy))
    with jax.set_mesh(mesh):
        split = {"kernel": jax.device_put(params["kernel"], NamedSharding(mesh, kernel)),
                 "bias": params["bias"]}
        got = jax.jit(functools.partial(pulled, placed=NamedSharding(mesh, out)))(
            jax.device_put(x, NamedSharding(mesh, rows)), split, jax.device_put(dy, NamedSharding(mesh, out)))
    positions = math.prod(out_shape[:-1])
    terms = (window * shape[-1] + 1, window * out_shape[-1], positions, positions)
    for value, want, magnitude, count in zip(got, alone, magnitudes, terms, strict=True):
        assert_fp32_reduction_bound(value, want, magnitude, count)


@pytest.mark.mesh(devices=2)
def test_a_cpu_blocked_convolution_runs_in_a_shard_map_over_its_batch():
    """The blocked route's tree sums (`conv._tree_summed`) carry its partials' own type, varying wherever a
    shard map's batch axis varies its input, where a stack typed by shape alone was refused beside them: a
    float32 3x3 convolution blocked both ways (128 channels to 128), and one whose 257 input channels its 32
    blocks do not divide (its last block padded with zero channels), mapped over two CPU devices' batch rows,
    give on each shard the one convolution's output and input and kernel cotangents, every sum exact (small
    integers)."""
    from jax.sharding import PartitionSpec as P

    from dew.nn.conv import _conv_general_dilated

    numbers = ("NHWC", "HWIO", "NHWC")
    rng = np.random.default_rng(15316)
    mesh = jax.make_mesh((2,), ("batch",), devices=jax.devices()[:2])

    def blocked(rows, taps):
        return _conv_general_dilated(rows, taps, (1, 1), "SAME", dimension_numbers=numbers)

    def plain(rows, taps):
        return jax.lax.conv_general_dilated(rows, taps, (1, 1), "SAME", dimension_numbers=numbers)

    def pulled(convolve, rows, taps):
        value, pullback = jax.vjp(convolve, rows, taps)
        return (value, *pullback(jnp.ones_like(value)))

    def mapped(rows, taps):
        # The kernel cast to vary with the rows, so each shard's kernel cotangent is its own, not their sum.
        varying = jax.lax.pcast(taps, ("batch",), to="varying")
        value, rows_cotangent, taps_cotangent = pulled(blocked, rows, varying)
        return value, rows_cotangent, taps_cotangent[None]

    for inputs, outputs in ((128, 128), (257, 3)):
        rows = rng.integers(-2, 3, (2, 5, 5, inputs)).astype(np.float32)
        taps = rng.integers(-2, 3, (3, 3, inputs, outputs)).astype(np.float32)
        # Placed as the map's specs read them: the mesh's axis is Explicit, so the map holds its operands'
        # own placement to its specs.
        placed = (jax.device_put(rows, jax.sharding.NamedSharding(mesh, P("batch"))),
                  jax.device_put(taps, jax.sharding.NamedSharding(mesh, P())))
        ran = [np.asarray(each) for each in jax.jit(jax.shard_map(
            mapped, mesh=mesh, in_specs=(P("batch"), P()), out_specs=(P("batch"),) * 3))(*placed)]
        for shard in range(2):
            mine = (ran[0][shard:shard + 1], ran[1][shard:shard + 1], ran[2][shard])
            plain_ran = pulled(plain, jnp.asarray(rows[shard:shard + 1]), jnp.asarray(taps))
            for got, want in zip(mine, plain_ran, strict=True):
                np.testing.assert_array_equal(got, np.asarray(want))


