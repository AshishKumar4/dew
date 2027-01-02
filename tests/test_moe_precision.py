"""The precision contract routed experts train under, against independent
float64 arithmetic on the rounded operands.

Every check-1 site here declares the fewest seeds (`FEWEST_SEEDS`), each sized by
`seeds_for` on armada's CPUs (2026-11-14, at 9b89b74e338).

Every check here would pass a gradient computed one way and fail it another:
a partial sum rounded per shard, a kernel cotangent rounded to bf16, a
tangent that dropped a representable 2^-30 residue. The Adam checks compare
the exchange dispatch with the global one, whose gradients the oracle checks.
"""


import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest
from jax.sharding import NamedSharding, PartitionSpec as P
from reference_error import FEWEST_SEEDS, as_given, assert_as_exact

from dew.nn.kernels import generation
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


# Each stack layout and each expert form once.
@pytest.mark.parametrize("mlp, scan", [("swiglu", "scanned"), ("swigluoai", "plain")],
                         ids=["experts-scanned", "gpt-oss-plain"])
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

    if read == "scored columns":
        # A decode must not copy the whole table to drop the last few columns.
        from dew.nn import programs

        kernel = jnp.asarray(rng.integers(-32, 33, (features, vocab)) / 8, jnp.float32)
        weights = {**params, "lm_head": {"kernel": kernel}}
        cache = model.apply({"params": weights}, tokens[0], method="init_cache", mutable=["cache"])[1]

        def score(params, cache):
            return model.apply({"params": params, **cache}, hidden[:, :1], method="head_logits")

        assert jnp.shape(score(weights, cache)) == (tokens[0], 1, width)
        np.testing.assert_array_equal(score(weights, cache), score(weights, {}))
        decoded = jax.make_jaxpr(score)(weights, cache)
        cuts = [eq for eq in programs.equations(decoded.jaxpr)
                if eq.primitive in (jax.lax.slice_p, jax.lax.dynamic_slice_p, jax.lax.gather_p)
                and programs.shape_of(eq.invars[0]) == kernel.shape]
        assert not cuts, cuts


@pytest.mark.parametrize("activation", ["swiglu", "relu2"], ids=["gated", "ungated"])
def test_an_expert_layers_mxfp8_step_rounds_its_fp32_banks_where_their_quantization_reads_them(activation):
    """An expert layer's training step under the MXFP8 recipe takes each fp32 bank's compute values where
    its quantization reads the master (`projections.recipe_projection`'s `rounded_to`, the gate and up
    joined as one product's columns, `recipe_joined`'s): no bf16 copy of a bank anywhere in its program,
    where each bank was cast to bf16 and back behind barriers before its quantize read it; the banks'
    gradients the master's fp32."""
    from jax.core import ShapedArray
    from test_gemm_mxfp8 import run_equations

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
    with (generation.assumed("sm100"), kernel_choices(mx_quantize="rime"),
          generation.run_precision(numerics)):
        closed = jax.make_jaxpr(jax.grad(loss))(params, x)
        grads = jax.eval_shape(jax.grad(loss), params, x)
    copies = [read for eqn in run_equations(closed.jaxpr)
              if eqn.primitive is jax.lax.convert_element_type_p and eqn.params["new_dtype"] == jnp.bfloat16
              and isinstance(read := eqn.invars[0].aval, ShapedArray) and read.shape in banks]
    assert banks and not copies, copies
    assert all(leaf.dtype == jnp.float32 for leaf in jax.tree.leaves(grads))


@pytest.mark.parametrize(("devices", "passes"), [(1, 1), (2, 1), (2, 2)])
def test_an_expert_map_widens_its_local_bank_gradients_at_their_stores(devices, passes):
    from kernel_compile import compiling_for

    import dew
    from dew.nn.kernels.lowered import kernel_launches
    from dew.nn.moe import ExpertMLP
    from dew.nn.sharding import gathered_over

    tokens, experts, depth, hidden = 8192, 256, 2048, 512
    # The global dispatch's map, whose shards read the bank gathered whole: an exchange over fsdp reads each
    # device's experts where they lie and sums no gathered bank's gradient (tests/test_moe_exchange.py).
    layer = ExpertMLP(num_experts=experts, hidden_features=hidden, out_features=depth,
                      dtype=jnp.bfloat16, activation="swiglu", dispatch="global")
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
    banks = [entry for c, count in kernel_launches(trained) if c.name.startswith("grouped_tgmm")
             for _ in range(int(count)) for entry in c.signature[1]]
    # Each bank's gradient is Rime's kernel gradient, the rows a table gathers gathered before it, stored in
    # bf16: each shard's bank compact before its reduce-scatter.
    stored = [(v.shape, "bf16") for v in jax.tree.leaves(params)]
    assert sorted(banks) == sorted(stored * passes)
