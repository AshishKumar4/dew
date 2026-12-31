"""The precision contract routed experts train under, against independent
float64 arithmetic on the rounded operands.

Every check-1 site here declares the fewest seeds (`FEWEST_SEEDS`), each sized by
`seeds_for` on armada's CPUs (2026-11-14, at 9b89b74e338).

Every check here would pass a gradient computed one way and fail it another:
a partial sum rounded per shard, a kernel cotangent rounded to bf16, a
tangent that dropped a representable 2^-30 residue. The Adam checks compare
the exchange dispatch with the global one, whose gradients the oracle checks.
"""


import dataclasses

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest
from jax.sharding import NamedSharding, PartitionSpec as P
from reference_error import FEWEST_SEEDS, as_given, assert_as_exact, assert_rows_near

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


@pytest.mark.parametrize("tied", [False, True])
def test_a_wide_head_reads_its_bf16_products_fp32_sums_wherever_it_is_read(tied):
    """A bf16 decoder of `wide_logits`: its call's logits, its output table's, some columns of it and the
    tiled loss read the fp32 sums of the products of its bf16 operands, over eighths the exact ones bit for
    bit. The same head without it rounds each to bf16."""
    from flax import linen as nn

    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.nn.numerics import DTYPE_PRESETS, Numerics
    from dew.nn.protocols import OutputTable
    from dew.objectives.lm import chunked

    model = CausalTransformer(vocab_size=64, emb_features=32, num_layers=1, num_heads=2, num_kv_heads=1,
                              mlp_features=64, max_seq_len=32, dtype=jnp.bfloat16, tie_embeddings=tied,
                              final_logit_softcap=30.0, wide_logits=True)
    rng = np.random.default_rng(0x31DE)
    params = nn.unbox(model.init(jax.random.key(0), jnp.ones((2, 32), jnp.int32)))["params"]
    rows, hidden = rng.integers(-32, 33, (64, 32)) / 8, rng.integers(-32, 33, (2, 32, 32)) / 8
    held = jnp.asarray(rows, jnp.float32)
    params |= {"embed_tokens": {"embedding": held}} if tied else {"lm_head": {"kernel": held.T}}
    states, sums = jnp.asarray(hidden, jnp.bfloat16), np.einsum("btd,vd->btv", hidden, rows)
    capped = 30.0 * jnp.tanh(jnp.asarray(sums, jnp.float32) / 30.0)
    rounded = 30.0 * jnp.tanh(jnp.asarray(sums, jnp.float32).astype(jnp.bfloat16).astype(jnp.float32) / 30.0)

    # A user's default precision, at which a bf16 head multiplies bf16 operands (`precision.rounds_to_bf16`).
    with jax.default_matmul_precision("default"):
        table = model.apply({"params": params}, method="output_table")
        logits = model.apply({"params": params}, states, method="head_logits")
        assert isinstance(table, OutputTable) and isinstance(logits, jax.Array)
        for read in (logits, table.logits(states)):
            assert read.dtype == jnp.float32
            np.testing.assert_array_equal(read, capped)
        np.testing.assert_array_equal(table.columns(states, [3, 9]), capped[..., jnp.array([3, 9])])
        np.testing.assert_array_equal(
            model.clone(wide_logits=False).apply({"params": params}, states, method="head_logits"), rounded)
        assert jnp.any(rounded != capped)
        # The tiled loss over an fp32 head's products, exact alike here, and over the rounded head's.
        targets = jnp.asarray(rng.integers(0, 64, (2, 32)), jnp.int32)
        heads = ((states, table),
                 (states.astype(jnp.float32), dataclasses.replace(table, compute=jnp.float32)),
                 (states, dataclasses.replace(table, wide=False)))
        losses, whole, narrow = (chunked.chunked_cross_entropy(given, head, targets, chunks=4)[0]
                                 for given, head in heads)
        np.testing.assert_array_equal(losses, whole)
        assert jnp.any(narrow != losses)
    # A run whose outputs are bf16 (`bf16-true`) reads a wide head's logits as their fp32 sums still, a narrow
    # head's rounded (row 21693).
    bf16_true = generation.run_precision(Numerics(DTYPE_PRESETS["bf16-true"]))
    with jax.default_matmul_precision("default"), bf16_true:
        wide, narrowed = (decoder.apply({"params": params}, states, method="head_logits")
                          for decoder in (model, model.clone(wide_logits=False)))
    assert isinstance(wide, jax.Array) and isinstance(narrowed, jax.Array)
    assert (wide.dtype, narrowed.dtype) == (jnp.float32, jnp.bfloat16)
    np.testing.assert_array_equal(wide, capped)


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


def test_an_expert_layers_mxfp8_step_chains_its_projections_quantizing_its_hidden_activation_once():
    """An expert layer's gated MLP under the MXFP8 recipe runs its three projections as one chain
    (`projections.recipe_chain`): a B200's step quantizes its hidden activation in one launch reading the
    gate's and up's products (Rime's gated block quantization), the activation never stored, where its
    projections ran apart, the activation formed and then quantized on its own. Under a rung retaining the
    gated product it chains alike, the chain keeping that activation as its residual, where the rung ran the
    projections apart (row 17029); its value and gradients the same either way."""
    from dew import kernels
    from dew.nn import programs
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

    from test_gemm_mxfp8 import gated_quantizations as gated_launches

    kept = Residual.GATED_PRODUCT
    step = jax.value_and_grad(loss, argnums=(0, 1))
    with (generation.assumed("sm100"), kernel_choices(mx_quantize="rime"),
          generation.run_precision(numerics)):
        assert gated_launches(jax.make_jaxpr(loss)(params, x)) == 1
        with recomputing((), retained=(kept,)):
            assert gated_launches(jax.make_jaxpr(loss)(params, x)) == 1
        # The gated product's own launch where its op names it.
        with kernels.use(swiglu="rime"):
            trained = jax.make_jaxpr(step)(params, x)
        assert any(eqn.primitive.name == "composite" and eqn.params["name"] == "rime.swiglu"
                   for eqn in programs.equations(trained.jaxpr)), trained
        assert not gated_launches(trained)
        with kernels.use(gated_mlp="apart"), generation.routes() as routes:
            apart = jax.make_jaxpr(step)(params, x)
        assert any(route.choice == "swiglu" for route in routes)
        assert not gated_launches(apart)

    with generation.run_precision(numerics):
        chained = jax.jit(step)(params, x)
        with recomputing((), retained=(kept,)):
            retaining = jax.jit(step)(params, x)
        with recomputing((), retained=(Residual.MX_CODES,)):
            mx_retained = jax.jit(step)(params, x)
        with kernels.use(gated_mlp="apart"):
            apart_val = jax.jit(step)(params, x)
        x_fp32 = x.astype(jnp.float32)
        chained_f32 = jax.jit(step)(params, x_fp32)
        with kernels.use(gated_mlp="apart"):
            apart_f32 = jax.jit(step)(params, x_fp32)
    paths = [jax.tree_util.keystr(path) for path, _ in jax.tree_util.tree_flatten_with_path(chained)[0]]
    same = [np.array_equal(one, two)
            for one, two in zip(jax.tree.leaves(chained), jax.tree.leaves(retaining), strict=True)]
    assert dict(zip(paths, same, strict=True)) == dict.fromkeys(paths, True)
    same_mx = [np.array_equal(one, two)
               for one, two in zip(jax.tree.leaves(chained), jax.tree.leaves(mx_retained), strict=True)]
    assert dict(zip(paths, same_mx, strict=True)) == dict.fromkeys(paths, True)
    for path, one, two in zip(paths, jax.tree.leaves(chained), jax.tree.leaves(apart_val), strict=True):
        assert_rows_near(np.asarray(one, np.float32), np.asarray(two, np.float32),
                         f"gathered MXFP8 chain vs apart at {path}", scaled=2e-2)
    assert chained_f32[1][1].dtype == jnp.float32
    assert_rows_near(np.asarray(chained_f32[1][1]), np.asarray(apart_f32[1][1]),
                     "gathered MXFP8 chain FP32 dx vs apart", scaled=2e-2)
    _check_paired_mxfp8_and_rime_composites(rng, numerics, indices)


def _check_paired_mxfp8_and_rime_composites(rng, numerics, indices) -> None:
    """Verify sm103 native b_parts=2 + gathered_rows (with/without Residual.MX_CODES) and Rime decomps."""
    from dew._rime.composites import common as rime_common, rows as rime_rows
    from dew.nn import expert_routes, programs
    from dew.nn.expert_routes import _inverted, expert_order as ref_expert_order
    from dew.nn.moe import ExpertMLP
    from dew.nn.residuals import Residual, recomputing

    wide_layer = ExpertMLP(num_experts=4, hidden_features=128, out_features=128, dtype=jnp.bfloat16,
                           activation="swiglu")
    wx = jax.ShapeDtypeStruct((16, 128), jnp.bfloat16)
    wi = jax.ShapeDtypeStruct((16, 2), jnp.int32)
    ww = jax.ShapeDtypeStruct((16, 2), jnp.float32)
    wp = jax.eval_shape(wide_layer.init, jax.random.key(0), wx, ww, wi)["params"]
    wide_step = jax.value_and_grad(
        lambda p, h, w, idx: jnp.sum(jnp.asarray(wide_layer.apply({"params": p}, h, w, idx), jnp.float32)),
        argnums=(0, 1))
    with (generation.assumed("sm103"), kernel_choices(mx_quantize="rime"),
          generation.run_precision(numerics)):
        concats = {}
        for retained_arm in ((), (Residual.MX_CODES,)):
            with recomputing((), retained=retained_arm):
                wide_jaxpr = jax.make_jaxpr(wide_step)(wp, wx, ww, wi)
            eqns = list(programs.equations(wide_jaxpr.jaxpr))
            gmm_attrs = [{key: leaves[0] for key, leaves, _ in eq.params["attributes"]} for eq in eqns
                         if eq.primitive.name == "composite" and eq.params["name"] == "rime.grouped_gmm"]
            assert any(a.get("b_parts") == 2 and a.get("gather_mode") == "gathered_rows"
                       for a in gmm_attrs), (retained_arm, gmm_attrs)
            if retained_arm:
                assert any(eq.primitive.name == "name" and eq.params.get("name") == Residual.MX_CODES
                           for eq in eqns)
            concats[retained_arm] = sum(1 for eq in eqns if eq.primitive.name == "concatenate")
        assert concats[(Residual.MX_CODES,)] == concats[()], concats
    g_src = jnp.asarray(rng.normal(size=(8, 128)), jnp.bfloat16)
    g_idx = jnp.asarray([0, 3, -1, 8, 7, 2, 1, 5] * 16, jnp.int32)
    ref_in = g_src.at[g_idx].get(mode="fill", fill_value=0, wrap_negative_indices=False)
    g3_src = jnp.asarray(rng.normal(size=(2, 128, 128)), jnp.bfloat16)
    g3_idx = jnp.asarray([1, 0, 2], jnp.int32)
    ref3_in = g3_src.at[g3_idx].get(mode="fill", fill_value=0, wrap_negative_indices=False)
    e_ids = indices.ravel()
    with rime_common.meaning():
        gc, gs = rime_rows.block_quantize(g_src, gather=g_idx, format="mxfp8", transpose=True,
                                          tiled_scales=True)
        rc, rs = rime_rows.block_quantize(ref_in, format="mxfp8", transpose=True, tiled_scales=True)
        gc3, gs3 = rime_rows.block_quantize(g3_src, gather=g3_idx, format="mxfp8")
        rc3, rs3 = rime_rows.block_quantize(ref3_in, format="mxfp8")
        slots, s_ids, bounds, inv = rime_rows.expert_order(e_ids, experts=4)
    np.testing.assert_array_equal(np.asarray(gc), np.asarray(rc))
    np.testing.assert_array_equal(np.asarray(gs), np.asarray(rs))
    np.testing.assert_array_equal(np.asarray(gc3), np.asarray(rc3))
    np.testing.assert_array_equal(np.asarray(gs3), np.asarray(rs3))
    ref_ord = ref_expert_order(e_ids, 4)
    np.testing.assert_array_equal(np.asarray(slots), np.asarray(ref_ord.slots))
    np.testing.assert_array_equal(np.asarray(s_ids), np.asarray(ref_ord.ids))
    np.testing.assert_array_equal(np.asarray(bounds[1:] - bounds[:-1]), np.asarray(ref_ord.runs(4)[1]))
    np.testing.assert_array_equal(np.asarray(inv), np.asarray(_inverted(ref_ord.slots)))
    # Planner-gated public caller must succeed cleanly on both rc.18 (portable) and rc.19+ (native).
    routed_ord, r_bounds, r_inv = expert_routes.routed_order(e_ids, 4)
    np.testing.assert_array_equal(np.asarray(routed_ord.slots), np.asarray(ref_ord.slots))
    np.testing.assert_array_equal(np.asarray(routed_ord.ids), np.asarray(ref_ord.ids))
    if r_bounds is not None:
        np.testing.assert_array_equal(np.asarray(r_bounds[1:] - r_bounds[:-1]),
                                      np.asarray(ref_ord.runs(4)[1]))
    if r_inv is not None:
        np.testing.assert_array_equal(np.asarray(r_inv), np.asarray(_inverted(ref_ord.slots)))
    _check_explicit_paired_mxfp8()


def _check_explicit_paired_mxfp8() -> None:
    """Equal Explicit N-sharded paired MXFP8 halves keep native b_parts=2 at local width 256 on sm103."""
    from jax.core import ShapedArray

    from dew.distributed.placement import MeshSpec
    from dew.nn import programs
    from dew.nn.kernels import projections
    from dew.nn.residuals import Residual, recomputing

    devices = generation.compile_only_gpus("sm103", 2)
    mesh = MeshSpec(explicit=("data",)).build(devices)
    p_whole = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    p_col = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(None, None, "data"))
    rows = jax.ShapeDtypeStruct((384, 256), jnp.bfloat16, sharding=p_whole)
    gate = jax.ShapeDtypeStruct((2, 256, 512), jnp.bfloat16, sharding=p_col)
    up = jax.ShapeDtypeStruct((2, 256, 512), jnp.bfloat16, sharding=p_col)
    down = jax.ShapeDtypeStruct((2, 512, 128), jnp.bfloat16, sharding=p_whole)
    saved = (Residual.GATE_PROJ, Residual.UP_PROJ, Residual.MX_CODES)

    def chain(r, g, u, d):
        return projections._chained(
            "mxfp8", r, u, d, lambda a, b: jax.nn.silu(a) * b, out_dtype=jnp.bfloat16, gate=g,
            live=r.shape[0], interpret=False, names=saved[:2], grouped=True,
            group_blocks=jnp.asarray([2, 1], jnp.int32))

    with (jax.default_device(devices[0]), generation.assumed("sm103"), recomputing((), retained=saved)):
        traced = jax.jit(chain).trace(rows, gate, up, down)
        traced.lower(lowering_platforms=("cuda",))
    paired_eqns = [
        eq for eq in programs.equations(traced.jaxpr.jaxpr)
        if eq.primitive.name == "composite" and eq.params["name"] == "rime.grouped_gmm"
        and {key: leaves[0] for key, leaves, _ in eq.params["attributes"]}.get("b_parts") == 2
    ]
    assert paired_eqns, "expected native b_parts=2 grouped_gmm on equal Explicit N-sharded halves"
    shapes = [(a.shape, b.shape) for eq in paired_eqns
              if isinstance(a := eq.invars[1].aval, ShapedArray)
              and isinstance(b := eq.invars[2].aval, ShapedArray)]
    assert shapes and all(s == ((2, 256, 256), (2, 256, 256)) for s in shapes), shapes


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


