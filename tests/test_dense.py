"""Dew's dense and convolution layers: flax's, with the bias's gradient summed at fp32.

Every configuration a layer takes initializes and computes what flax's own
layer does, bit for bit, where its fp32 sums are XLA's (`FP32_SUMS`): a CPU's own
are Dew's product policy's (`dew.nn.precision.accumulated`, tests/test_cpu_accumulation.py).
The gradient of a bias, summed over the positions it
is broadcast over, is the fp32 sum torch's addmm and convolution take, and a
biased bf16 projection's output is as close to float64 as torch's.
"""

import functools
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import linen as nn
from reference_error import as_given, assert_as_exact, with_gradients

from dew.nn.conv import Conv
from dew.nn.dense import Dense, DenseGeneral, _accumulated_dot_general
from dew.nn.kernels import projections
from dew.nn.precision import FP32_SUMS, fp32_result_dot_general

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
    several times further from float64. Under `jax_numpy_rank_promotion='raise'`, which flax's layers
    run under, the layer adds its bias reshaped to its output's rank, forward and backward."""
    variables = layer.init(jax.random.key(0), jnp.zeros(shape, jnp.bfloat16))
    out = jax.eval_shape(layer.apply, variables, jnp.zeros(shape, jnp.bfloat16)).shape
    with jax.numpy_rank_promotion("raise"):
        jax.eval_shape(jax.grad(lambda params: jnp.sum(layer.apply({"params": params}, jnp.zeros(
            shape, jnp.bfloat16)).astype(jnp.float32))), variables["params"])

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
    # Over no positions its gradient, a sum over none, is zero, under check 1's stated fp32 sums
    # (`FP32_SUMS`), whose spread sums its positions in blocks (row 4520), as without them.
    x = jnp.zeros((0, *shape[1:]), jnp.float32)
    for stated in (False, True):
        with jax.default_matmul_precision(FP32_SUMS if stated else None):
            grads = jax.jit(jax.grad(lambda params: jnp.sum(layer.apply({"params": params}, x))))(
                variables["params"])
        np.testing.assert_array_equal(np.asarray(grads["bias"]), np.zeros(3, np.float32))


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
