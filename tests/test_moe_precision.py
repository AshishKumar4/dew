"""The precision contract routed experts train under, against independent
float64 arithmetic on the rounded operands.

Every check-1 site here declares the fewest seeds (`FEWEST_SEEDS`), each sized by
`seeds_for` on armada's CPUs (2026-11-14, at 9b89b74e338).

Every check here would pass a gradient computed one way and fail it another:
a partial sum rounded per shard, a kernel cotangent rounded to bf16, a
tangent that dropped a representable 2^-30 residue. The Adam checks compare
the exchange dispatch with the global one, whose gradients the oracle checks.
"""

import contextlib
import types

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest
from flax import linen as nn
from generation_support import interpreted_projection
from jax.sharding import NamedSharding, PartitionSpec as P
from reference_error import FEWEST_SEEDS, as_given, assert_as_exact, with_gradients
from tuned import each_config

from dew.nn.kernels import tuning
from dew.nn.kernels.generation import chosen as kernel_choices
from dew.nn.moe import ExpertMLP, expert_projection
from dew.training import MeshSpec
from tools import grouped_oracle as oracle

pytestmark = pytest.mark.kernel

# The multi-device layouts need the eight simulated CPU devices conftest
# configures; a 1x1 mesh runs on the GPU lane's single device, where the
# contract meets cuBLAS.
MESH_LAYOUTS = tuple(pytest.param(expert, fsdp, marks=pytest.mark.mesh)
                     for expert, fsdp in ((2, 4), (4, 2), (8, 1)))
LAYOUTS = (pytest.param(1, 1, id='1-1'), *MESH_LAYOUTS)
# A mesh whose data axis splits the tokens as well as the expert axis.
DATA_LAYOUT = pytest.param(2, 2, marks=pytest.mark.mesh, id='2-2-data2')


def rounded(value, dtype=ml_dtypes.bfloat16) -> np.ndarray:
    return np.asarray(value).astype(dtype).astype(np.float64)


THREE_EACH = np.full(8, 3)
"""Three rows for each of eight experts, the projections' equal routing."""

def projection_draw(input_dtype, master, rows: int = 24, depth: int = 16, width: int = 16, stream: int = 271):
    """A projection's drawn operands: tokens `[rows, depth]` in `input_dtype`, eight experts' matrices
    `[8, depth, width]` in `master` and an fp32 cotangent `[rows, width]`."""
    def draw(seed):
        rng = np.random.default_rng([stream, seed])
        return (jnp.asarray(rng.normal(size=(rows, depth)), input_dtype),
                jnp.asarray(rng.normal(size=(8, depth, width)), master),
                jnp.asarray(rng.normal(size=(rows, width)), jnp.float32))
    return draw


def projected_products(sizes, cotangent_dtype=ml_dtypes.bfloat16):
    """A bf16 projection's forward, kernel gradient and input gradient in float64 (check 1's truth): the
    float64 sums of its operands as the projection rounds them, the cotangent rounded to
    `cotangent_dtype` (`grouped_oracle`)."""
    @as_given
    def truth(x, kernel, dy):
        qx, qk, qy = rounded(x), rounded(kernel), rounded(dy, cotangent_dtype)
        forward, input_gradient, kernel_gradient = oracle.products(qx, qk, qy, sizes)
        return forward, kernel_gradient, input_gradient
    return truth


def shardings(mesh, rows: bool):
    kernels = NamedSharding(mesh, P('expert', 'fsdp', None) if rows else P('expert', None, 'fsdp'))
    inputs = NamedSharding(mesh, P('expert', 'fsdp') if rows else P('expert'))
    outputs = NamedSharding(mesh, P('expert') if rows else P('expert', 'fsdp'))
    return kernels, inputs, outputs


@pytest.fixture
def x64():
    # XLA's TPU rewrites float64 into pairs of float32 op by op, and has no
    # rewrite for a ragged dot ("While rewriting computation to not contain
    # X64 element types ... ragged-dot"); the fp64 oracle cases run on CPU
    # and GPU.
    if jax.default_backend() == "tpu":
        pytest.skip("XLA's TPU has no float64 ragged dot")
    with jax.enable_x64():
        yield


@pytest.fixture(autouse=True)
def float64_needs_a_backend_that_has_it(request):
    """A float64 case computes in float64 on the default device, which a TPU
    does not have ("X64 element types" at compile); it runs on CPU and GPU."""
    params = getattr(getattr(request.node, "callspec", None), "params", {})
    if jax.default_backend() == "tpu" and any(value is jnp.float64 for value in params.values()):
        pytest.skip("a TPU has no float64 arithmetic")


ROUND_ONCE_FORWARD_KERNEL = np.zeros((8, 16, 8), np.float32)
ROUND_ONCE_FORWARD_KERNEL[:, 0, :] = 1
ROUND_ONCE_FORWARD_KERNEL[:, (1, 8), :] = 2**-8
ROUND_ONCE_INPUT_KERNEL = np.zeros((8, 8, 16), np.float32)
ROUND_ONCE_INPUT_KERNEL[:, :, 0] = 1
ROUND_ONCE_INPUT_KERNEL[:, :, (1, 8)] = 2**-8


def cases():
    rng = np.random.default_rng(271)
    yield 'random', rng.normal(size=(24, 16)).astype(np.float32), \
        rng.normal(size=(8, 16, 16)).astype(np.float32), rng.normal(size=(24, 16)).astype(np.float32)
    # 1 + 2^-8 + 2^-8 rounds to 1 in bf16 if either half is rounded first
    # and to 1 + 2^-7 when the whole width is summed before rounding.
    yield 'forward-round-once', np.ones((24, 16), np.float32), ROUND_ONCE_FORWARD_KERNEL, \
        np.ones((24, 8), np.float32)
    yield 'input-gradient-round-once', np.ones((24, 8), np.float32), ROUND_ONCE_INPUT_KERNEL, \
        np.ones((24, 16), np.float32)


def every_tile_of_the_grouped_kernels_holds_the_float64_gate(kernel, width, features):
    """Each launch at the config it takes, then each config a launch's key
    is pinned to (`each_config`: the tiles its launches derive and the
    variants an opt-in tuning run times there), of the implementation the
    launch is forced to, over groups ragged against every tile size, one
    empty and one of a single row: the output and both gradients of a bf16
    projection over an fp32 master hold check 1 against XLA's ragged dot,
    from float64 sums of the same bf16 operands, over the site's draws.
    Triton's widths are ragged against its tiles, which mask them; Mosaic's
    divide by every tile width it derives (64 to 256, and a pair's 256
    rows), which it needs."""
    gate = _tile_gate(kernel, width, features)
    with kernel_choices(grouped_matmul=kernel.name):
        configs = each_config(kernel, _tile_gate_arm('pallas'), *gate.draw(0))
    # Each launch at the config it takes, then each config pinned at the key of the launches that take it.
    for pin in (None, *configs):
        gate.check(pin)


TILE_SIZES = np.array([0, 70, 1, 129, 100, 0], np.int32)
"""The tile gate's groups: ragged against every tile, one empty, one of a single row."""


def _tile_gate_arm(implementation, fault=1.0):
    """A bf16 projection's output and both gradients through `implementation` ('pallas': the kernels,
    interpreted on a CPU, `interpreted_projection`), its output times `fault`."""
    def project(x, k):
        if implementation == 'pallas':
            return interpreted_projection(x, k, jnp.asarray(TILE_SIZES), jnp.bfloat16)
        return expert_projection(x, k, jnp.asarray(TILE_SIZES), jnp.bfloat16, implementation, None)

    def run(x, kernel_matrix, dy):
        y, *gradients = with_gradients(project)(x, kernel_matrix, dy)
        return ((y.astype(jnp.float32) * fault).astype(y.dtype), *gradients)
    return run


def _tile_gate(kernel, width, features):
    """The tile gate of `kernel`'s launch at one shape: its draws, and `check(config, fault)`, check 1 of
    the launch at `config` (each launch at the config it takes where None) against XLA's ragged dot, which
    runs under its own choice so the forced kernel never reaches it."""
    rows = int(TILE_SIZES.sum())

    def draw(seed):
        # NumPy's, formed on no device: the gate traces its launches' configs on a first draw outside its
        # site, which a GPU tier's prepare, computing on no device, takes as it is (row 8077).
        rng = np.random.default_rng(seed)
        return (rng.normal(size=(rows, width)).astype(jnp.bfloat16),
                (rng.normal(size=(len(TILE_SIZES), width, features)) / np.sqrt(width)).astype(np.float32),
                rng.normal(size=(rows, features)).astype(jnp.bfloat16))

    @as_given
    def truth(x, kernel_matrix, dy):
        # The products of the operands as the projection rounds them, in float64.
        return oracle.products(x, rounded(kernel_matrix), dy, TILE_SIZES)

    xla = jax.jit(_tile_gate_arm('xla'))

    def reference(*inputs):
        with kernel_choices(grouped_matmul='xla'):
            return xla(*inputs)

    def check(pin, fault=1.0):
        # A pin a launch's key's (`each_config`'s), a kind's config, or none.
        pins = (contextlib.nullcontext() if pin is None
                else tuning.pinned(dict([pin]) if isinstance(pin, tuple) else {kernel: pin}))
        with kernel_choices(grouped_matmul=kernel.name), pins:
            assert_as_exact(jax.jit(_tile_gate_arm('pallas', fault)), reference, draw,
                            f"{kernel.__name__} at {pin or 'the configs its launches take'}",
                            seeds=TILE_SEEDS, truth_fn=truth)

    return types.SimpleNamespace(draw=draw, check=check)


TILE_SEEDS = 8
"""The tile gate's declared draws (`reference_error.seeds_for` of XLA's ragged dot on them)."""


def a_projection_on_the_cpu_of_a_gpu_host_runs_without_the_triton_kernels(implementation):
    """The kernels are chosen where the call lowers, not by the process's
    default backend. On a GPU host, a projection placed on the CPU runs
    XLA's program ('auto' and 'pallas' alike): its forward is XLA's ragged
    dot's on the CPU, to the bit."""
    rng = np.random.default_rng(88)
    x = rng.normal(size=(24, 16)).astype(np.float32)
    kernel = rng.normal(size=(8, 16, 16)).astype(np.float32)
    cpu = jax.devices('cpu')[0]
    def project(implementation):
        return jax.jit(lambda x, kernel, sizes: expert_projection(
            x, kernel, sizes, jnp.bfloat16, implementation, None))

    operands = jax.device_put((x, kernel, np.full(8, 3, np.int32)), cpu)
    y = project(implementation)(*operands)

    assert y.devices() == {cpu}
    np.testing.assert_array_equal(np.asarray(y), np.asarray(project('xla')(*operands)))


def placed_experts(mesh, activation, skewed, scale_inputs, limit, implementation='xla'):
    rng = np.random.default_rng(341)
    model = ExpertMLP(8, 16, 8, dtype=jnp.bfloat16, activation=activation,
                      scale_inputs=scale_inputs, swiglu_limit=limit,
                      implementation=implementation)
    x = jnp.asarray(rounded(rng.normal(size=(24, 8))), jnp.bfloat16)
    weights = jnp.asarray(rng.uniform(.1, .9, size=(24, 2)), jnp.float32)
    choices = (np.tile([0, 1], (24, 1)) if skewed
               else np.argsort(rng.normal(size=(24, 8)), axis=-1)[:, :2]).astype(np.int32)
    parameters = nn.unbox(model.init(jax.random.key(19), x, weights, choices))
    columns = NamedSharding(mesh, P('expert', None, 'fsdp'))
    specs = {'params': {'gate_proj': {'kernel': columns}, 'up_proj': {'kernel': columns},
                        'down_proj': {'kernel': NamedSharding(mesh, P('expert', 'fsdp'))}}}
    tokens = NamedSharding(mesh, P(('expert', 'fsdp')))
    parameters = jax.device_put(parameters, specs)
    x, weights, choices = (jax.device_put(value, tokens) for value in (x, weights, jnp.asarray(choices)))
    return model, parameters, specs, tokens, x, weights, choices


PAIRED_CHOICES = np.argsort(np.random.default_rng(3699).normal(size=(24, 8)) - np.arange(8) / 4,
                            axis=-1)[:, :2].astype(np.int32)
"""Each of 24 tokens' two experts, the earlier experts more often, so the groups differ in size."""


DISPATCH_TANGENT_SEEDS = 8
"""Check 1's declared seeds for the exchange dispatch's JVP against the global one's, sized by `seeds_for`
on armada."""


def exchange_residue_case():
    """Sixteen tokens all routed to expert 0, in values whose every product and
    partial sum is exact in fp32: the kernel gradient is exact before its one
    rounding. Two cotangent columns cancel to 2^-8, which a bf16 partial sum
    of 1 + 2^-8 rounds away (it ties to 1). In column 0 the -1 is token 1,
    which follows token 0 on its device, so a four-way exchange sends it a
    round later; in column 1 it is token 8, which four devices hold apart
    from token 0, so their partial sums meet across devices."""
    rng = np.random.default_rng(29)
    x = rng.integers(-2, 3, size=(16, 8)) * 2.0**-2
    x[:, 0] = 1
    kernel = rng.integers(-8, 9, size=(8, 8, 8)) * 2.0**-4
    dy = rng.integers(-40, 41, size=(16, 8)) * 2.0**-8
    dy[:, :2] = 0
    dy[0, 0], dy[1, 0], dy[2, 0] = 1, -1, 2.0**-8
    dy[0, 1], dy[2, 1], dy[8, 1] = 1, 2.0**-8, -1
    return x, kernel, dy


@pytest.mark.usefixtures('x64')
@pytest.mark.parametrize('compute,input_dtype,master', [
    (jnp.bfloat16, jnp.bfloat16, jnp.float32), (jnp.bfloat16, jnp.float32, jnp.float64),
    (jnp.float32, jnp.float32, jnp.float32), (jnp.float64, jnp.float64, jnp.float64)])
@pytest.mark.parametrize('expert,fsdp', LAYOUTS)
@pytest.mark.parametrize('rows', [True, False], ids=['rows', 'columns'])
def test_a_projection_differentiates_the_same_law_in_every_direction(
        compute, input_dtype, master, expert, fsdp, rows):
    """JVP, VJP, forward-over-reverse and reverse-over-forward on the mesh on par with one device's by
    check 1, truth the tangent law `dx @ Q(kernel) + Q(x) @ dkernel` in float64."""
    sizes = jnp.full(8, 3, jnp.int32)

    def draw(seed):
        rng = np.random.default_rng([943, seed])
        x = jnp.asarray(rng.normal(size=(24, 16)), input_dtype)
        kernel = jnp.asarray(rng.normal(size=(8, 16, 16)), master)
        dx = jnp.asarray(rng.normal(scale=.3, size=x.shape), input_dtype)
        dkernel = jnp.asarray(rng.normal(scale=.3, size=kernel.shape), master)
        return x, kernel, dx, dkernel, jnp.asarray(rng.normal(size=(24, 16)), jnp.float64)

    @as_given
    def law(x, kernel, dx, dkernel, cotangent):
        qx, qk, qc = (rounded(value, compute) for value in (x, kernel, cotangent))
        reverse_of_forward = (oracle.input_gradient(qc, dkernel, THREE_EACH),
                              oracle.kernel_gradient(dx, qc, THREE_EACH))
        return (oracle.forward(qx, qk, THREE_EACH),
                oracle.forward(dx, qk, THREE_EACH) + oracle.forward(qx, dkernel, THREE_EACH),
                (oracle.input_gradient(qc, qk, THREE_EACH), oracle.kernel_gradient(qx, qc, THREE_EACH)),
                reverse_of_forward, reverse_of_forward)

    def evaluate(x, kernel, dx, dkernel, cotangent, sizes):
        def fn(x, kernel):
            return jnp.asarray(expert_projection(x, kernel, sizes, compute, 'xla', None))

        def scalar(x, kernel):
            return jnp.sum(fn(x, kernel).astype(jnp.float64) * cotangent)

        def directional(x, kernel):
            return jnp.sum(jax.jvp(fn, (x, kernel), (dx, dkernel))[1].astype(jnp.float64) * cotangent)

        y, tangent = jax.jvp(fn, (x, kernel), (dx, dkernel))
        return (y, tangent, jax.grad(scalar, (0, 1))(x, kernel),
                jax.jvp(jax.grad(scalar, (0, 1)), (x, kernel), (dx, dkernel))[1],
                jax.grad(directional, (0, 1))(x, kernel))

    mesh = MeshSpec(expert=expert, fsdp=fsdp).build()
    kernels, inputs, outputs = shardings(mesh, rows)
    specs = (inputs, kernels, inputs, kernels, outputs, NamedSharding(mesh, P()))
    compiled = jax.jit(evaluate, out_shardings=(
        outputs, outputs, (inputs, kernels), (inputs, kernels), (inputs, kernels)))

    @as_given
    def meshed(*operands):
        arguments = tuple(jax.device_put(value, spec) for value, spec in zip(
            (*operands, sizes), specs, strict=True))
        with jax.set_mesh(mesh):
            return compiled(*arguments)

    label = (f"a projection's derivatives over expert {expert} fsdp {fsdp}, {'rows' if rows else 'columns'} "
             f"split, {jnp.dtype(compute).name} compute, {jnp.dtype(input_dtype).name} tokens, "
             f"{jnp.dtype(master).name} master")
    assert_as_exact(meshed, jax.jit(lambda *operands: evaluate(*operands, sizes)), draw, label,
                    seeds=FEWEST_SEEDS, truth_fn=law)
