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
from generation_support import interpreted_projection
from jax.sharding import NamedSharding, PartitionSpec as P
from reference_error import FEWEST_SEEDS, as_given, assert_as_exact, with_gradients
from tuned import each_config

from dew.nn.kernels import generation, tuning
from dew.nn.kernels.generation import chosen as kernel_choices
from dew.nn.moe import expert_projection
from dew.training import MeshSpec
from tools import grouped_oracle as oracle

pytestmark = pytest.mark.kernel

# The multi-device layouts need the eight simulated CPU devices conftest
# configures; a 1x1 mesh runs on the GPU lane's single device, where the
# contract meets cuBLAS.
MESH_LAYOUTS = tuple(pytest.param(expert, fsdp, marks=pytest.mark.mesh)
                     for expert, fsdp in ((2, 4), (4, 2), (8, 1)))
LAYOUTS = (pytest.param(1, 1, id='1-1'), *MESH_LAYOUTS)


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
    Its widths divide by every tile width it derives (64 to 256, and a
    pair's 256 rows), which it needs."""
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


@pytest.mark.parametrize("scan", ["plain", "scanned"])
@pytest.mark.parametrize("mlp", ["swiglu", "swigluoai"], ids=["experts", "gpt-oss"])
def test_a_decoders_fp32_expert_matrices_are_read_through_one_cast_a_narrow_copy_takes(scan, mlp):
    """A bf16 decoder of routed experts over fp32 matrices, its stack unrolled or scanned, casts each expert
    matrix to bf16 before its dispatch, as it casts a dense kernel before its product: the narrow copies a
    trainer writes take every one (`dew.training.narrow.program_reads`), so its step casts none of them;
    GPT OSS's fused banks alike, which a gathered loop gathered a copy of no read took (row 16824)."""
    from flax import linen as nn
    from flax.traverse_util import flatten_dict

    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.nn.backbones.decoder_block import Mixture
    from dew.training.narrow import program_reads

    model = CausalTransformer(vocab_size=64, emb_features=32, num_layers=2, num_heads=2, num_kv_heads=1,
                              mlp_features=64, max_seq_len=8, dtype=jnp.bfloat16,
                              mlp=mlp, mixture=Mixture(experts=4, top_k=2))
    ids = jnp.asarray(np.random.default_rng(0).integers(1, 64, (2, 8)), jnp.int32)

    def loss(params, ids):
        return jnp.mean(jnp.asarray(model.apply({"params": params}, ids), jnp.float32))

    with kernel_choices(layer_scan=scan):
        params = nn.unbox(model.init(jax.random.key(0), ids))["params"]
        casts = program_reads(jax.make_jaxpr(loss)(params, ids), params).casts
    experts = [path for path in flatten_dict(params) if "experts" in path and not path[-1].endswith("_bias")]
    # Each layer's gate, up and down matrices, or GPT OSS's fused gate-up and down banks, whichever way its
    # stack runs.
    assert len(experts) == (6 if mlp == "swiglu" else 4), experts
    narrow = dict.fromkeys(experts, jnp.dtype(jnp.bfloat16))
    assert {path: casts.get(path) for path in experts} == narrow, casts


@pytest.mark.parametrize("scan", ["plain", "scanned"])
@pytest.mark.parametrize("mlp", ["swiglu", "swigluoai"], ids=["experts", "gpt-oss"])
def test_a_decoder_handed_compute_copies_reads_them_and_differentiates_its_masters(scan, mlp):
    """A bf16 decoder of routed experts over fp32 matrices, its stack unrolled or scanned, handed a bf16
    compute copy of each matrix it reads narrowed (`COPIES`: its projections' kernels and expert banks,
    GPT OSS's fused ones among them; not its router's, nor a bank's bias, nor its embedding table, looked
    up a row at a time), reads each copy in its master's place: its loss and its masters' gradients are
    those of the decoder whose matrices hold the copies' values, so its step casts none of them and sums
    its gradients as before (rows 16708, 16824)."""
    from flax import linen as nn
    from flax.traverse_util import flatten_dict, unflatten_dict

    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.nn.backbones.decoder_block import Mixture
    from dew.nn.protocols import COPIES

    model = CausalTransformer(vocab_size=64, emb_features=32, num_layers=2, num_heads=2, num_kv_heads=1,
                              mlp_features=64, max_seq_len=8, dtype=jnp.bfloat16,
                              mlp=mlp, mixture=Mixture(experts=4, top_k=2))
    rng = np.random.default_rng(16708)
    ids = jnp.asarray(rng.integers(1, 64, (2, 8)), jnp.int32)

    def loss(params, copies):
        logits = model.apply({"params": params, **({COPIES: copies} if copies else {})}, ids)
        return jnp.mean(jnp.asarray(logits, jnp.float32))

    with kernel_choices(layer_scan=scan):
        params = nn.unbox(model.init(jax.random.key(0), ids))["params"]
        flat = {path: leaf for path, leaf in flatten_dict(params).items() if isinstance(leaf, jax.Array)}
        read = [path for path, leaf in flat.items()
                if leaf.ndim >= 2 and path[0] != "embed_tokens" and not {"gate", "router"} & set(path)
                and not path[-1].endswith("_bias")]
        moved = {path: jnp.asarray(flat[path] + rng.normal(0, 0.02, flat[path].shape), flat[path].dtype)
                 for path in read}
        copies = unflatten_dict({path: leaf.astype(jnp.bfloat16) for path, leaf in moved.items()})
        handed = jax.value_and_grad(loss)(params, copies)
        held = jax.value_and_grad(loss)(unflatten_dict({**flat, **moved}), None)
    assert len([path for path in read if "experts" in path]) == (6 if mlp == "swiglu" else 4), read
    jax.tree.map(np.testing.assert_array_equal, handed, held)


def test_a_scanned_layer_reading_a_matrix_twice_sums_its_copys_reads_as_its_casts():
    """A bf16 AltUp decoder's scanned layers read their router's kernel twice (`AltUpLayer.predict` and
    `.correct`). Handed a bf16 compute copy of every matrix (`COPIES`), the casts' own values, each read takes
    the copy and widens its own cotangent (`copies.read_narrow`), so every gradient is the one the casts give,
    the router's two reads summed in fp32; a stack read once at its scan summed them in bf16 (row 16708)."""
    from flax import linen as nn
    from flax.traverse_util import flatten_dict, unflatten_dict

    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.nn.gemma3n import AltUp
    from dew.nn.protocols import COPIES

    model = CausalTransformer(vocab_size=128, emb_features=64, num_layers=4, num_heads=4, max_seq_len=16,
                              dtype=jnp.bfloat16, altup=AltUp())
    ids = jnp.asarray(np.random.default_rng(16708).integers(1, 128, (2, 16)), jnp.int32)

    def loss(params, copies):
        logits = model.apply({"params": params, **({COPIES: copies} if copies else {})}, ids)
        return jnp.mean(jnp.square(jnp.asarray(logits, jnp.float32)))

    with kernel_choices(layer_scan="scanned"):
        params = nn.unbox(model.init(jax.random.key(0), ids))["params"]
        flat = flatten_dict(params)
        copies = unflatten_dict({path: leaf.astype(jnp.bfloat16) for path, leaf in flat.items()
                                 if isinstance(leaf, jax.Array) and leaf.ndim >= 2
                                 and leaf.dtype == jnp.float32})
        handed, cast = (jax.grad(loss)(params, held) for held in (copies, None))
    jax.tree.map(np.testing.assert_array_equal, handed, cast)


@pytest.mark.parametrize("read", ["call", "scored columns", "output table", "output table, copied"])
def test_an_untied_heads_table_gradient_is_its_products_fp32_sum_however_the_head_is_read(read):
    """A bf16 decoder's untied fp32 vocabulary head read by its call (`lm_head`), by its scored columns alone
    (`output_vocab`) and through its output table (`output_table`, a chunked or fused loss's product), its
    compute copy handed (`COPIES`) or not: the table's gradient is its bf16 products' fp32 sum, the master's
    own, in every read. Over eighths, whose products sum exactly in fp32 in any order, it is that sum bit for
    bit, past the scored columns zero; the output table's narrowed read rounded it to bf16 at the read, where
    the call and the scored columns kept fp32 (row 16777)."""
    from flax import linen as nn

    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.nn.protocols import COPIES, OutputTable

    vocab, width, features, tokens = 64, 60 if read == "scored columns" else 64, 32, (2, 32)
    model = CausalTransformer(vocab_size=vocab, emb_features=features, num_layers=1, num_heads=2,
                              num_kv_heads=1, mlp_features=64, max_seq_len=tokens[1], dtype=jnp.bfloat16,
                              tie_embeddings=False, output_vocab=None if width == vocab else width)
    rng = np.random.default_rng(16777)
    params = nn.unbox(model.init(jax.random.key(0), jnp.ones(tokens, jnp.int32)))["params"]
    hidden = jnp.asarray(rng.integers(-32, 33, (*tokens, features)) / 8, jnp.bfloat16)
    cotangent = jnp.asarray(rng.integers(-32, 33, (*tokens, width)) / 8, jnp.float32)
    copies = ({COPIES: {"lm_head": {"kernel": params["lm_head"]["kernel"].astype(jnp.bfloat16)}}}
              if read.endswith("copied") else {})

    def logits(params):
        variables = {"params": params, **copies}
        if read.startswith("output table"):
            table = model.apply(variables, method="output_table")
            assert isinstance(table, OutputTable)
            return table.logits(hidden)
        return model.apply(variables, hidden, method="head_logits")

    def loss(params):
        return jnp.sum(jnp.asarray(logits(params), jnp.float32) * cotangent)

    # A user's default precision, at which a bf16 head multiplies bf16 operands (`precision.rounds_to_bf16`).
    with jax.default_matmul_precision("default"):
        gradient = jax.grad(loss)(params)
    summed = np.einsum("btd,btv->dv", np.asarray(hidden, np.float64), np.asarray(cotangent, np.float64))
    expected = np.pad(summed, ((0, 0), (0, vocab - width))).astype(np.float32)
    np.testing.assert_array_equal(np.asarray(gradient["lm_head"]["kernel"]), expected)


def test_an_expert_layer_over_no_tokens_steps_to_no_rows():
    """An expert layer handed no tokens (an empty row of a batch) combines its slots on its own device as
    over any: no rows out, and a gradient of every parameter, each zero."""
    from dew.nn.moe import ExpertMLP

    layer = ExpertMLP(num_experts=4, hidden_features=16, out_features=8, dtype=jnp.bfloat16)
    x = jnp.zeros((1, 0, 8), jnp.bfloat16)
    weights, indices = jnp.zeros((1, 0, 2), jnp.float32), jnp.zeros((1, 0, 2), jnp.int32)
    params = layer.init(jax.random.key(0), jnp.ones((1, 3, 8), jnp.bfloat16), jnp.ones((1, 3, 2)),
                        jnp.zeros((1, 3, 2), jnp.int32))["params"]

    def loss(params):
        return jnp.sum(jnp.asarray(layer.apply({"params": params}, x, weights, indices), jnp.float32))

    value, grads = jax.value_and_grad(loss)(params)
    assert jnp.shape(layer.apply({"params": params}, x, weights, indices)) == (1, 0, 8)
    assert value == 0 and all(not np.any(np.asarray(leaf)) for leaf in jax.tree.leaves(grads))


@pytest.mark.parametrize("recipe", [None, "nvfp4"])
def test_an_expert_layers_step_over_its_own_slots_scatters_no_float(recipe):
    """An expert layer's training step over a device's own slots (one device's dispatch) gathers each
    token's routes in the experts' order, projects them as they lie and sums each token's slots where they
    lie, forward and back: no scatter of a float anywhere in its program, where each route's gather was
    transposed into an atomic add of its row into its token and the down projection wrote each row at its
    slot (row 16705); under a low-precision recipe too, whose projections read the rows gathered whole, no
    float scatter into its tokens (its quantized products place their own rows, padded, apart)."""
    import contextlib

    from jax.core import ShapedArray

    from dew.nn import programs
    from dew.nn.moe import ExpertMLP
    from dew.nn.numerics import DTYPE_PRESETS, LowPrecision, Numerics

    rng = np.random.default_rng(16705)
    layer = ExpertMLP(num_experts=4, hidden_features=32, out_features=32, dtype=jnp.bfloat16)
    x = jnp.asarray(rng.normal(size=(12, 32)), jnp.bfloat16)
    indices = jnp.asarray(np.stack([rng.permutation(4)[:2] for _ in range(12)]), jnp.int32)
    weights = jnp.asarray(rng.uniform(0.1, 1.0, (12, 2)), jnp.float32)
    params = layer.init(jax.random.key(0), x, weights, indices)["params"]

    def loss(params, x, weights):
        return jnp.sum(jnp.asarray(layer.apply({"params": params}, x, weights, indices), jnp.float32))

    precision = (contextlib.nullcontext() if recipe is None else generation.run_precision(Numerics(
        DTYPE_PRESETS["bf16-mixed"], low_precision=LowPrecision(recipe=recipe, roles=("experts",)))))
    with precision:
        closed = jax.make_jaxpr(jax.grad(loss, argnums=(0, 1, 2)))(params, x, weights)
    scattered = [equation.primitive.name for equation in programs.equations(closed.jaxpr)
                 if equation.primitive.name.startswith("scatter")
                 and isinstance(made := equation.outvars[0].aval, ShapedArray)
                 and jnp.issubdtype(made.dtype, jnp.floating) and (recipe is None or made.shape == x.shape)]
    assert not scattered, scattered


@pytest.mark.parametrize("activation", ["swiglu", "relu2"], ids=["gated", "ungated"])
def test_an_expert_layers_mxfp8_step_rounds_its_fp32_banks_where_their_quantization_reads_them(activation):
    """An expert layer's training step under the MXFP8 recipe takes each fp32 bank's compute values where
    its quantization reads the master (`projections.recipe_projection`'s `rounded_to`, the gate and up
    joined as one product's columns, `recipe_joined`'s): no bf16 copy of a bank anywhere in its program,
    where each bank was cast to bf16 and back behind barriers before its quantize read it; the banks'
    gradients the master's fp32."""
    from jax.core import ShapedArray

    from dew.nn import programs
    from dew.nn.moe import ExpertMLP
    from dew.nn.numerics import DTYPE_PRESETS, LowPrecision, Numerics

    rng = np.random.default_rng(17001)
    layer = ExpertMLP(num_experts=4, hidden_features=32, out_features=64, dtype=jnp.bfloat16,
                      activation=activation)
    x = jnp.asarray(rng.normal(size=(12, 64)), jnp.bfloat16)
    indices = jnp.asarray(np.stack([rng.permutation(4)[:2] for _ in range(12)]), jnp.int32)
    weights = jnp.asarray(rng.uniform(0.1, 1.0, (12, 2)), jnp.float32)
    params = layer.init(jax.random.key(0), x, weights, indices)["params"]
    banks = {leaf.shape for leaf in jax.tree.leaves(params) if leaf.ndim == 3}

    def loss(params, x):
        return jnp.sum(jnp.asarray(layer.apply({"params": params}, x, weights, indices), jnp.float32))

    numerics = Numerics(DTYPE_PRESETS["bf16-mixed"],
                        low_precision=LowPrecision(recipe="mxfp8", roles=("experts",)))
    with (generation.assumed("sm100"), kernel_choices(mx_quantize="pallas"),
          generation.run_precision(numerics)):
        closed = jax.make_jaxpr(jax.grad(loss))(params, x)
        grads = jax.eval_shape(jax.grad(loss), params, x)
    copies = [read for eqn in programs.equations(closed.jaxpr)
              if eqn.primitive is jax.lax.convert_element_type_p and eqn.params["new_dtype"] == jnp.bfloat16
              and isinstance(read := eqn.invars[0].aval, ShapedArray) and read.shape in banks]
    assert banks and not copies, copies
    assert all(leaf.dtype == jnp.float32 for leaf in jax.tree.leaves(grads))


def test_an_expert_layers_mxfp8_step_chains_its_projections_quantizing_its_hidden_activation_once():
    """An expert layer's gated MLP under the MXFP8 recipe runs its three projections as one chain
    (`projections.recipe_chain`): a B200's step quantizes its hidden activation in one launch reading the
    gate's and up's products (`mx_gated_quantize`), the activation never stored, where its projections ran
    apart, the activation formed and then quantized on its own. Under a rung retaining the gated product it
    chains alike, the chain keeping that activation as its residual, where the rung ran the projections apart
    (row 17029); its value and gradients the same either way."""
    from dew import kernels
    from dew.nn import programs
    from dew.nn.kernels import norm_swiglu
    from dew.nn.moe import ExpertMLP
    from dew.nn.numerics import DTYPE_PRESETS, LowPrecision, Numerics
    from dew.nn.residuals import Residual, recomputing

    rng = np.random.default_rng(17013)
    layer = ExpertMLP(num_experts=4, hidden_features=32, out_features=64, dtype=jnp.bfloat16,
                      activation="swiglu")
    x = jnp.asarray(rng.normal(size=(12, 64)), jnp.bfloat16)
    indices = jnp.asarray(np.stack([rng.permutation(4)[:2] for _ in range(12)]), jnp.int32)
    weights = jnp.asarray(rng.uniform(0.1, 1.0, (12, 2)), jnp.float32)
    params = layer.init(jax.random.key(0), x, weights, indices)["params"]

    def loss(params, x):
        return jnp.sum(jnp.asarray(layer.apply({"params": params}, x, weights, indices), jnp.float32))

    numerics = Numerics(DTYPE_PRESETS["bf16-mixed"],
                        low_precision=LowPrecision(recipe="mxfp8", roles=("experts",)))

    def gated_launches(program) -> int:
        names = [str(eqn.params.get("name_and_src_info") or eqn.params.get("name"))
                 for eqn in programs.equations(program.jaxpr) if eqn.primitive in programs.NATIVE_KERNELS]
        return sum("mx_gated_quantize" in name for name in names)

    kept = Residual.GATED_PRODUCT
    step = jax.value_and_grad(loss, argnums=(0, 1))
    with (generation.assumed("sm100"), kernel_choices(mx_quantize="pallas"),
          generation.run_precision(numerics)):
        assert gated_launches(jax.make_jaxpr(loss)(params, x)) == 1
        with recomputing((), retained=(kept,)):
            assert gated_launches(jax.make_jaxpr(loss)(params, x)) == 1
        with kernels.use(swiglu="pallas"), tuning.seen() as launches:
            trained = jax.make_jaxpr(step)(params, x)
        assert {norm_swiglu.SwigluForward, norm_swiglu.SwigluBackward} <= {type(t.op) for t in launches}
        assert not gated_launches(trained)
        with kernels.use(gated_mlp="apart"), generation.routes() as routes:
            apart = jax.make_jaxpr(step)(params, x)
        assert any(route.choice == "swiglu" for route in routes)
        assert not gated_launches(apart)

    with generation.run_precision(numerics):
        chained = jax.jit(step)(params, x)
        with recomputing((), retained=(kept,)):
            retaining = jax.jit(step)(params, x)
    paths = [jax.tree_util.keystr(path) for path, _ in jax.tree_util.tree_flatten_with_path(chained)[0]]
    same = [np.array_equal(one, two)
            for one, two in zip(jax.tree.leaves(chained), jax.tree.leaves(retaining), strict=True)]
    assert dict(zip(paths, same, strict=True)) == dict.fromkeys(paths, True)


def test_a_mixtures_shared_experts_join_its_routes_in_one_sum():
    """A mixture with shared experts (`SparseMLP.shared`) hands their output to its routes' combine as each
    token's sum's first term (`expert_dispatch`'s `initial`), the routes' rows added to it in the combine's
    one wide sum and rounded once: its step holds no bf16 `[tokens, width]` sum after the combine, where the
    shared output was added to the rounded routes apart, a second rounding and a pass over the tokens."""
    import functools

    from dew.nn import programs
    from dew.nn.mlp import GatedMLP
    from dew.nn.moe import SparseMLP

    rng = np.random.default_rng(11700)
    layer = SparseMLP(num_experts=4, top_k=2, hidden_features=32, out_features=64, dtype=jnp.bfloat16,
                      shared=functools.partial(GatedMLP, hidden_features=32, out_features=64,
                                               dtype=jnp.bfloat16))
    x = jnp.asarray(rng.normal(size=(2, 6, 64)), jnp.bfloat16)
    params = layer.init(jax.random.key(0), x)["params"]

    def loss(params, x):
        return jnp.sum(jnp.asarray(layer.apply({"params": params}, x), jnp.float32) ** 2)

    program = jax.make_jaxpr(jax.grad(loss, argnums=(0, 1)))(params, x)
    added = [eqn for eqn in programs.equations(program.jaxpr) if eqn.primitive is jax.lax.add_p
             and programs.shape_of(eqn.outvars[0])[-2:] in ((6, 64), (12, 64))
             and programs.dtype_of(eqn.outvars[0]) == jnp.bfloat16]
    assert not added, added


TOKENS, WIDTH = 512, 256
"""An expert layer's tokens and width in its launches' witnesses (`_launched_step`)."""


def _launched_step(seed: int) -> list:
    """The grouped launches an expert layer's step over a device's own slots traces on an H100 (its combined
    dispatch, eight experts, two routes a token), each launch's bound arguments, as recorded."""
    from dew.nn.kernels import grouped_matmul
    from dew.nn.moe import ExpertMLP

    rng = np.random.default_rng(seed)
    experts = 8
    layer = ExpertMLP(num_experts=experts, hidden_features=128, out_features=WIDTH, dtype=jnp.bfloat16)
    x = jnp.asarray(rng.normal(size=(TOKENS, WIDTH)), jnp.bfloat16)
    indices = jnp.asarray(np.stack([rng.permutation(experts)[:2] for _ in range(TOKENS)]), jnp.int32)
    weights = jnp.asarray(rng.uniform(0.1, 1.0, (TOKENS, 2)), jnp.float32)
    params = layer.init(jax.random.key(0), x, weights, indices)["params"]

    def loss(params, x, weights):
        return jnp.sum(jnp.asarray(layer.apply({"params": params}, x, weights, indices), jnp.float32))

    with generation.assumed("sm90"), kernel_choices(grouped_matmul="mosaic"), tuning.seen() as seen:
        jax.eval_shape(jax.grad(loss, argnums=(0, 1, 2)), params, x, weights)
    return [each.arguments.arguments for each in seen if isinstance(each.op, grouped_matmul.MosaicGmm)]


def test_an_expert_layers_gate_and_up_launch_reads_each_routes_token_where_it_lies():
    """An expert layer's combined dispatch over a device's own slots hands its gate and up projections the
    tokens and each route's token (`moe.Gathered` of no slots, its inverse `by_token`): on an H100 their
    launch reads each route's token where it lies (`gemm.gemm`'s `gather`), no `[slots, width]` copy of the
    tokens formed ahead of it, its tokens' cotangent each token's routes read at their rows and summed
    (`gemm.gemm`'s `gathered`, no float scatter: `..._scatters_no_float`). The dispatch gathered the routes
    ahead (`moe._routes`), 512 MB a layer at a 2048-wide step's 131072 routes, which the launch read whole."""
    # The gate and up projections' launches, of the layer's input rows (no down projection's input gradient,
    # whose rows are the slots' cotangents, read through its matrix transposed).
    read = [arguments for arguments in _launched_step(1376)
            if not arguments["trans_rhs"] and arguments["tokens"].shape[-1] == WIDTH]
    assert read and all(arguments["tokens"].shape == (TOKENS, WIDTH) and arguments["gather"] is not None
                        for arguments in read), [(each["tokens"].shape, each["gather"]) for each in read]


@pytest.mark.parametrize(("devices", "passes"), [(1, 1), (2, 1), (2, 2)])
def test_an_expert_map_widens_its_local_bank_gradients_at_their_stores(devices, passes):
    from kernel_compile import compiling_for

    import dew
    from dew.nn.kernels.lowered import kernel_launches
    from dew.nn.moe import ExpertMLP
    from dew.nn.sharding import gathered_over

    tokens, experts, depth, hidden = 8192, 256, 2048, 512
    layer = ExpertMLP(num_experts=experts, hidden_features=hidden, out_features=depth,
                      dtype=jnp.bfloat16, activation="swiglu")
    x = jax.ShapeDtypeStruct((tokens, depth), jnp.bfloat16)
    weights = jax.ShapeDtypeStruct((tokens, 8), jnp.float32)
    routes = jax.ShapeDtypeStruct((tokens, 8), jnp.int32)
    params = jax.eval_shape(layer.init, jax.random.key(0), x, weights, routes)["params"]
    mesh = jax.sharding.Mesh(generation.compile_only_gpus("sm103", devices), ("fsdp",),
                             axis_types=(jax.sharding.AxisType.Explicit,))
    split = P("fsdp") if mesh.size > 1 else P()

    def step(p, x, w, ids, dy):
        def call(p, x, w):
            p = jax.tree.map(lambda a: gathered_over(a, split, {"fsdp"}, dtype=layer.dtype), p)
            for _ in range(passes):
                x = layer.apply({"params": p}, x, w, ids)
            return x
        y, pull = jax.vjp(call, p, x, w)
        return y, pull(dy)

    args = jax.tree.map(lambda v: v.update(sharding=NamedSharding(mesh, split)),
                        (params, x, weights, routes, x))
    with jax.set_mesh(mesh), compiling_for("sm103", mesh), jax.default_matmul_precision("tensorfloat32"):
        trained = dew.jit(step).trace(*args).lower(lowering_platforms=("cuda",))
    banks = [entry for c, count in kernel_launches(trained) if c.name.startswith("dew_tgmm")
             for _ in range(int(count)) for entry in c.signature[1]]
    # A completed gradient owns its FP32 result buffer. Even a single
    # pass must keep each shard's full bank compact before reduce-scatter.
    stored = "f32" if devices == passes == 1 else "bf16"
    assert sorted(banks) == sorted([(v.shape, stored) for v in jax.tree.leaves(params)] * passes)


def test_an_expert_layers_down_projection_reads_each_tokens_cotangent_where_it_lies():
    """An expert layer's combined dispatch hands its down projection the weighed sum of its rows into their
    tokens (`combined.Combined`): on an H100 the projection's input gradient reads each slot's token's
    cotangent where it lies (`gemm.gemm`'s `scatter` read through the slots' tokens), no `[slots, width]`
    cotangent formed ahead of it (`moe._combined_routes`' reverse wrote each slot's, weighed, 512 MB a layer
    at a 2048-wide step's 131072 routes, which the launch read whole); its kernel gradient reads them so
    too."""
    # The down projection's input gradient: its cotangent through its matrix transposed, `WIDTH` deep.
    read = [arguments for arguments in _launched_step(1377)
            if arguments["trans_rhs"] and arguments["tokens"].shape[-1] == WIDTH]
    assert read and all(arguments["tokens"].shape == (TOKENS, WIDTH) and arguments["gather"] is not None
                        for arguments in read), [(each["tokens"].shape, each["gather"]) for each in read]
