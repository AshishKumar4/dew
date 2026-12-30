"""Projections joined per call (`dew.nn.joined`): one GEMM in place of a
layer's own projection calls, where a generation's kernel row measured it
faster."""

import contextlib
import dataclasses
import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import linen as nn
from map_judge import marked_seeds
from reference_error import assert_as_exact, equations, widened, with_gradients

from dew.nn.dense import Dense
from dew.nn.joined import joined_dense
from dew.nn.kernels import generation
from dew.nn.linear import GatedDeltaNet
from dew.nn.mixer_base import MixerContext
from dew.nn.mixers.attention import CausalSelfAttention


def row_joins(choice: str, *, joins: bool = True):
    """Choose joined projections for `choice` where `joins`, else separate projections."""
    return generation.chosen(**{choice: "joined" if joins else "apart"})


def recipe_products(recipe: str, function, *args) -> int:
    """The products the run's `recipe` takes in `function`'s trace over `args` (abstract), forward alone: its
    routes not unquantized (`projections.RECIPES`)."""
    from dew.nn.kernels import projections

    with generation.routes() as found:
        jax.eval_shape(function, *args)
    choice = projections.RECIPES[recipe].choice
    return sum(route.choice == choice and route.kernel != "unquantized" for route in found)


def dots(function, *args) -> int:
    """The dot products an accelerator's run of `function` executes, its sub-jaxprs' included: of each
    platform choice, the model's own products, where a CPU sums them in float64 and spreads a bias
    by a product (`dew.nn.precision`, tests/test_cpu_accumulation.py)."""
    graph = jax.make_jaxpr(lambda *operands: function(*operands))(*args)
    return sum(equation.primitive.name == "dot_general" for equation in equations(graph, platform="cuda"))


JOINED_SEEDS = {"recipe gates": 8, ("gate_up", jnp.float32, False): 8, ("gate_up", jnp.float32, True): 8,
                ("gate_up", jnp.bfloat16, False): 8, ("gate_up", jnp.bfloat16, True): 8,
                ("delta_gates", jnp.float32): 8, ("delta_gates", jnp.bfloat16): 8, "promoted bias": 8,
                "gate multiplier": 8, ("qkv", False): 8, ("qkv", True): 8}
"""Each joined row's declared draws against its projections apart (check 1), sized by `seeds_for` paired
with the joined row on the CPU and an A100."""


def drawing(params, shape, dtype):
    """A joined row's draw: `params` beside an input and its output's cotangent of `shape` in `dtype`, from
    the seed's key."""
    def draw(seed):
        keys = jax.random.split(jax.random.key(seed))
        return (params, *(jax.random.normal(drawn, shape).astype(dtype) for drawn in keys))
    return draw


def assert_joined_as_exact(choice: str, run, draw, wide_run, label: str, *, seeds: int):
    """`run` with `choice` joined, every leaf of the same dtype as the run with it apart and on par with
    it from `wide_run`, the apart run in float64, over `draw`'s inputs (check 1)."""
    def under(joins):
        def arm(*operands):
            with row_joins(choice, joins=joins):
                return run(*operands)
        return arm

    def truth(*operands):
        # The float64 truth through XLA's products, which a float64 product runs on, whatever kernel the
        # arms name (head review of b68fc2382: the template named around them refused it).
        # Its routes its own (`routes`' `alone`): the arms' assertion reads theirs (base review 760be77fe F3).
        with (row_joins(choice, joins=False), generation.chosen(grouped_matmul="xla"),
              generation.routes(alone=True)):
            return wide_run(*operands)

    # Each arm's dtypes as it traces, compiling and running neither, its operands' shapes alone (the check-1
    # site compiles each once; a GPU tier's prepare computes nothing before it, row 12064).
    operands = jax.eval_shape(draw, 0)
    together, apart = (jax.tree.leaves(jax.eval_shape(under(joins), *operands)) for joins in (True, False))
    assert [leaf.dtype for leaf in together] == [leaf.dtype for leaf in apart]
    assert_as_exact(under(joins=True), under(joins=False), draw, label, seeds=seeds, truth_fn=truth)


def test_joined_projections_keep_the_dtype_their_promotion_gives_a_wider_bias():
    """Joined, two projections whose promotion leaves the bias at fp32 add it to their bf16 products in
    the fp32 the addition promotes to, as each projection apart adds its own: the stacked outputs
    carry each projection's own dtype, within tests/reference_error.py's rule of the projections'
    apart against float64."""
    def bias_kept(inputs, kernel, bias, dtype=None):
        return inputs.astype(jnp.bfloat16), kernel.astype(jnp.bfloat16), bias

    class Pair(nn.Module):
        wide: bool = False

        @nn.compact
        def __call__(self, x):
            promotion = {} if self.wide else {"promote_dtype": bias_kept}
            projections = [Dense(96, dtype=jnp.float64 if self.wide else jnp.bfloat16, name=name, **promotion)
                           for name in ("gate", "up")]
            if self.wide:
                return jnp.stack([projection(x) for projection in projections], axis=-2)
            apart = jnp.stack([projection(x) for projection in projections], axis=-2)
            return apart, joined_dense(x, projections, axis=-2)

    params = jax.tree.map(lambda leaf: leaf + 0.1 * jax.random.normal(jax.random.key(12), leaf.shape),
                          Pair().init(jax.random.key(13), jnp.zeros((2, 33, 64), jnp.bfloat16)))

    def draw(seed):
        return (jax.random.normal(jax.random.key(seed), (2, 33, 64)).astype(jnp.bfloat16),)

    apart, joined = Pair().apply(params, *draw(0))
    assert joined.dtype == apart.dtype == jnp.float32
    # Stacking must read the stored biases in the same memory as the promoted ones.
    from dew.distributed.placement import Layout

    mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]), ("data",))
    layout = Layout(host_parameters=("params/gate/bias", "params/up/kernel"))
    hosted = jax.device_put(nn.unbox(params), layout.offloaded(mesh, params))
    together = jax.jit(Pair().apply)(hosted, *draw(0))
    jax.tree.map(np.testing.assert_array_equal, together, jax.jit(Pair().apply)(params, *draw(0)))
    assert_as_exact(lambda x: Pair().apply(params, x)[1], lambda x: Pair().apply(params, x)[0], draw,
                    "joined", seeds=JOINED_SEEDS["promoted bias"],
                    truth_fn=lambda x: Pair(wide=True).apply(widened(params), x))


def test_joined_projections_whose_biases_round_differently_are_each_its_own_call():
    """Two bf16 projections joined, one bias stored at fp32 (rounded once with its product,
    `dense._rounds_once`) and one at bf16 (added after the product's rounding): each is its own call's,
    bit for bit, where stacking the stored biases widened the bf16 one to fp32 and rounded it once too
    (an input of ones, a kernel column of 1 and 1/256 and a bias of 1/256: 1 + 1/128 once rounded, 1
    rounded first); and their join case is not uniform, so the selector leaves them apart."""
    from dew.nn.joined import join_case

    class Pair(nn.Module):
        @nn.compact
        def __call__(self, x):
            projections = [Dense(1, dtype=jnp.bfloat16, name=name) for name in ("gate", "up")]
            apart = jnp.stack([projection(x) for projection in projections], axis=-2)
            return apart, joined_dense(x, projections, axis=-2), join_case(projections, x).uniform

    x = jnp.ones((1, 2), jnp.bfloat16)
    kernel = jnp.asarray([[1.0], [1 / 256]], jnp.float32)
    params = {"params": {"gate": {"kernel": kernel, "bias": jnp.asarray([1 / 256], jnp.float32)},
                         "up": {"kernel": kernel, "bias": jnp.asarray([1 / 256], jnp.bfloat16)}}}
    apart, joined, uniform = Pair().apply(params, x)
    assert (float(apart[0, 0, 0]), float(apart[0, 1, 0])) == (1 + 1 / 128, 1.0)
    np.testing.assert_array_equal(np.asarray(joined, np.float32), np.asarray(apart, np.float32))
    assert not uniform


@pytest.mark.parametrize("probe", ["join", "chain", "squares"])
def test_an_eager_mlps_declined_products_leave_its_host_matrix_for_the_selected_read(monkeypatch, probe):
    """Rejected input joins, recipe chains and output statistics must not move a weight."""
    from test_gated_mlp import _read_for

    from dew.distributed.placement import Layout
    from dew.nn.mlp import GatedMLP

    model = GatedMLP(256, 128, activation="gelu" if probe == "chain" else "swiglu",
                     dtype=jnp.bfloat16, use_bias=probe == "join", dropout_rate=0.1)
    dtype = jnp.bfloat16 if probe == "squares" else jnp.float32
    rows = jax.random.normal(jax.random.key(650), (2, 16, 128), dtype)
    params = nn.unbox(model.init(jax.random.key(651), rows))
    matrix = {"join": "gate_proj", "chain": "up_proj", "squares": "down_proj"}[probe]
    layout = Layout(host_parameters=(f"params/{matrix}/kernel",))
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]), ("data",))
    hosted = jax.device_put(params, layout.offloaded(mesh, params))
    source = hosted["params"][matrix]["kernel"]
    transfers, put = [], jax.device_put

    def transferring(value, *args, **kwargs):
        if value is source:
            transfers.append(value)
        return put(value, *args, **kwargs)

    squares = _read_for(rows) if probe == "squares" else None
    with generation.chosen(rms_norm="xla"):
        expected = model.apply(params, rows, _squares=squares)
        monkeypatch.setattr(jax, "device_put", transferring)
        actual = model.apply(hosted, rows, _squares=squares)
    np.testing.assert_array_equal(actual, expected)
    assert len(transfers) == 1


def test_a_float32_products_projections_run_apart_where_16_bit_ones_join():
    """On a GPU whose delta net's b and a gates join (`joined.JOINS`), two bf16 projections
    join and two float32 ones run apart: XLA's GEMM splits a float32 product's sums along its depth as the
    GEMM's width chooses, so one GEMM of the joined widths sums each column otherwise than its projection's
    own call (row 15868); so do bf16 projections whose float32 stored biases promote their product to
    float32 (no dtype stated: flax promotes the input, kernel and bias together), and a float32 pair named to
    join is handed to its projections apart."""
    from jax.typing import DTypeLike

    from dew.nn.joined import joins
    from dew.nn.kernels import generation
    from dew.nn.kernels.generation import Choice

    class Pair(nn.Module):
        dtype: DTypeLike | None

        @nn.compact
        def __call__(self, x):
            projections = [Dense(4, dtype=self.dtype, param_dtype=jnp.bfloat16, name=name)
                           for name in ("b", "a")]
            for projection in projections:
                projection(x)
            return joins(projections, Choice.DELTA_GATES, x)

    def joined(dtype: DTypeLike | None, bias: DTypeLike = jnp.bfloat16) -> bool:
        x = jnp.ones((2, 8), jnp.bfloat16 if dtype is None else dtype)
        params = jax.tree_util.tree_map_with_path(
            lambda path, leaf: leaf.astype(bias) if getattr(path[-1], "key", None) == "bias" else leaf,
            Pair(dtype).init(jax.random.key(0), x))
        with generation.assumed("sm80"):
            return bool(Pair(dtype).apply(params, x))

    assert (joined(jnp.bfloat16), joined(jnp.float32), joined(None, jnp.float32)) == (True, False, False)
    with generation.chosen(delta_gates="joined"):
        assert not joined(jnp.float32)


def test_a_packed_delta_nets_gates_run_apart_where_a_run_names_them_apart():
    """A server packs a gated delta net's input maps into one `in_proj_all` (`projection_groups`); under
    `delta_gates='apart'` each gate is still its own product, beside one product of the queries, keys,
    values and z: one product more than the packed layer's own and one fewer than the maps apart, its
    outputs the unpacked layer's."""
    layer = GatedDeltaNet(emb_features=128, num_k_heads=4, num_v_heads=16, head_k_dim=32, head_v_dim=32)
    x = jax.random.normal(jax.random.key(1), (2, 8, 128), jnp.float32)
    params = nn.unbox(layer.init(jax.random.key(0), x))
    members = ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a")
    held = params["params"]
    packed = {"params": {**{name: leaf for name, leaf in held.items() if name not in members},
                         "in_proj_all": {"kernel": jnp.concatenate([held[name]["kernel"] for name in members],
                                                                   axis=-1)}}}
    project = functools.partial(layer.apply, method=GatedDeltaNet._project)
    assert dots(project, packed, x) == 1
    with generation.chosen(delta_gates="apart"):
        assert (dots(project, params, x), dots(project, packed, x)) == (4, 3)
        for apart, gated in zip(project(params, x), project(packed, x), strict=True):
            np.testing.assert_array_equal(gated, apart)


def _under_mixer_recipe(numerics, run):
    """Run `run` under `numerics` with the mixer projection role active."""
    from dew.nn.numerics import projection_role

    def recipe_run(*operands):
        with generation.run_precision(numerics), projection_role("mixer"):
            return run(*operands)

    return recipe_run


@pytest.mark.parametrize("recipe", [
    "blockwise_fp8", "mxfp8",
    # NVFP4's emulated quantization of every arm's products and gradients took its cell past one group's
    # 120 s (123 s in train 1341): its draws run in armada's map tasks.
    pytest.param("nvfp4", id="nvfp4", marks=pytest.mark.check1_shards(seeds=8, per_task=8))])
def test_a_delta_nets_gates_joined_under_a_recipe_are_as_exact_as_apart_from_float64(recipe, request):
    """Under each preset's low-precision recipe, a gated delta net of Qwen3.5-0.8B's 16 value heads, its b
    and a gates 16 wide each and 32 joined, whose row joins them: as exact as the layer with them apart,
    output and every gradient, from float64 (check 1). A join whose product the recipe would quantize
    otherwise than the gates apart runs them apart (`joined._recipe_apart`): MXFP8 takes their 32-wide join
    and neither 16-wide gate (train 928 F1: joined, MXFP8 took the gates' product on the GPUs whose cells
    join them). NVFP4 takes all three and joins them, one recipe product fewer, each gate's columns and
    cotangent at its own tensor scale (`projections.joined_columns`, row 16536); where the recipe takes
    neither (the blockwise recipe's 128-wide blocks), they join, one dot fewer."""
    from dew.nn.numerics import NUMERICS_PRESETS

    numerics = next(each for each in NUMERICS_PRESETS.values()
                    if each.low_precision is not None and each.low_precision.recipe == recipe)
    layer = GatedDeltaNet(emb_features=128, num_k_heads=4, num_v_heads=16, head_k_dim=32, head_v_dim=32,
                          dtype=jnp.bfloat16)
    params = jax.tree.map(lambda leaf: leaf + 0.1 * jax.random.normal(jax.random.key(23), leaf.shape),
                          layer.init(jax.random.key(22), jnp.zeros((2, 32, 128), jnp.bfloat16)))
    draw = drawing(params, (2, 32, 128), jnp.bfloat16)
    under = functools.partial(_under_mixer_recipe, numerics)

    x = draw(0)[1]
    with row_joins("delta_gates", joins=False):
        apart = dots(under(layer.apply), params, x), recipe_products(recipe, under(layer.apply), params, x)
    with row_joins("delta_gates"):
        joined = dots(under(layer.apply), params, x), recipe_products(recipe, under(layer.apply), params, x)
    fewer = {"blockwise_fp8": (1, 0), "mxfp8": (0, 0), "nvfp4": (0, 1)}[recipe]
    assert joined == (apart[0] - fewer[0], apart[1] - fewer[1]), (apart, joined)
    assert_joined_as_exact("delta_gates", under(with_gradients(layer.apply)), draw,
                           with_gradients(layer.clone(dtype=jnp.float64).apply),
                           f"the delta net's gates joined under {recipe}",
                           seeds=marked_seeds(request) if request.node.get_closest_marker("check1_shards")
                           else JOINED_SEEDS["recipe gates"])


def _attention(bias: bool, dtype=jnp.bfloat16) -> CausalSelfAttention:
    """An attention layer of four query heads over two key heads, 64 wide: its query, key and value
    projections of 256 features 256, 128 and 128 wide, their bias drawn where `bias`."""
    return CausalSelfAttention(MixerContext(emb_features=256, num_heads=4, num_kv_heads=2, head_dim=64,
                                            max_seq_len=64, attention_bias=bias, dtype=dtype))


def _qkv_routes(layer, params, x, *contexts, apply=None) -> list:
    """The `qkv` routes `layer`'s call over `x` (abstract) reports, traced under `contexts` (its `apply`
    where given: a jitted one, or one asking collections)."""
    with contextlib.ExitStack() as stack:
        for context in contexts:
            stack.enter_context(context)
        routes = stack.enter_context(generation.routes())
        jax.eval_shape(apply or layer.apply, params, x)
    return [route.kernel for route in routes if route.choice == "qkv"]


def _training_step(layer):
    """`layer`'s training step: the gradients of its output's sum by its parameters and its input."""
    def step(params, x):
        return jax.grad(lambda params, x: jnp.sum(layer.apply(params, x).astype(jnp.float32)),
                        argnums=(0, 1))(params, x)

    return step


def _llama_8b() -> CausalSelfAttention:
    """An attention layer at Llama-3.1-8B's projections: 4,096 features, 32 query heads over 8 key heads of
    128, bf16, no query or key norm (Llama's)."""
    return CausalSelfAttention(MixerContext(emb_features=4096, num_heads=32, num_kv_heads=8, head_dim=128,
                                            max_seq_len=4096, qk_norm=False, dtype=jnp.bfloat16))


def _gated_mlp():
    """A bf16 gated SwiGLU MLP of 256 features, its gate and up 512 wide."""
    from dew.nn.mlp import GatedMLP

    return GatedMLP(hidden_features=512, out_features=256, activation="swiglu", dtype=jnp.bfloat16)


@pytest.mark.parametrize("target", ["sm90", "sm100"])
def test_a_gated_mlps_training_step_takes_its_gate_and_up_side_by_side_its_kernels_never_stacked(target):
    """A bf16 gated MLP's training step on an assumed H100 or B200, its MLP apart and nothing else named,
    runs its gate and up side by side (`gate_up` `joined`, the selector's own pick, `joined.BESIDES`): its
    input gradient one chained launch over both kernels where they lie, and no value of the step the two
    kernels stacked, nor their gradient unstacked from one (a B200's step at Qwen3.5-4B's widths spent 0.51
    ms unstacking it, beside 0.26 ms summing apart's input gradients); named apart, no chained launch."""
    from dew.nn.kernels import tuning
    from dew.nn.programs import equations as every_equation

    layer = _gated_mlp()
    x = jax.ShapeDtypeStruct((2, 64, 256), jnp.bfloat16)
    params = jax.eval_shape(layer.init, jax.random.key(0), x)
    stacked = {(256, 2, 512), (256, 1024)}

    def step(*named):
        with (generation.assumed(target), generation.chosen(gated_mlp="apart", **dict(named)),
              generation.routes() as routes, tuning.seen() as launches):
            program = jax.make_jaxpr(_training_step(layer))(params, x)
        shapes = {tuple(getattr(var.aval, "shape", ())) for equation in every_equation(program.jaxpr)
                  for var in equation.outvars}
        chained = any(observed.arguments.arguments.get("chained") for observed in launches)
        return {route.kernel for route in routes if route.choice == "gate_up"}, chained, shapes & stacked

    # Rime's GEMMs take the gate and up apart, the selector's pick too (row 19966).
    assert step() == ({"apart"}, False, set())
    assert step(("gate_up", "apart")) == ({"apart"}, False, set())


@pytest.mark.parametrize("recipe", [
    "blockwise_fp8", "mxfp8",
    # NVFP4's emulated quantization of every arm's products and gradients, as the delta gates' cell's: its
    # draws run in armada's map tasks.
    pytest.param("nvfp4", id="nvfp4", marks=pytest.mark.check1_shards(seeds=8, per_task=8))])
def test_an_attention_layers_query_key_and_value_under_a_recipe_are_one_product_as_exact_as_apart(recipe,
                                                                                                  request):
    """Under a recipe whose scales are its blocks' alone and which takes an attention layer's query, key and
    value projections alike (256, 128 and 128 wide, whole blocks of the blockwise recipe's 128 and MXFP8's
    32), they are one recipe product of their kernels side by side (`joined.concatenated_dense`), their input
    quantized once: two products fewer than apart, and its output and every gradient on par with apart from
    float64 (check 1). NVFP4's, whose tensor scales are each tensor's own, quantizes each one's columns and
    cotangent at its own (`projections.joined_columns`, row 16536)."""
    from dew.nn.numerics import NUMERICS_PRESETS, projection_role

    numerics = next(each for each in NUMERICS_PRESETS.values()
                    if each.low_precision is not None and each.low_precision.recipe == recipe)
    layer = _attention(bias=False)
    params = jax.tree.map(lambda leaf: leaf + 0.1 * jax.random.normal(jax.random.key(6), leaf.shape),
                          layer.init(jax.random.key(4), jnp.zeros((2, 64, 256), jnp.bfloat16)))
    draw = drawing(params, (2, 64, 256), jnp.bfloat16)

    def under(run):
        def recipe_run(*operands):
            with (generation.run_precision(numerics), projection_role("mixer"),
                  generation.chosen(attention="xla")):
                return run(*operands)
        return recipe_run

    x = draw(0)[1]
    with row_joins("qkv", joins=False):
        apart = recipe_products(recipe, under(layer.apply), params, x)
    joined = recipe_products(recipe, under(layer.apply), params, x)
    assert joined == apart - 2, (apart, joined)
    wide = layer.clone(ctx=dataclasses.replace(layer.ctx, dtype=jnp.float64))
    assert_joined_as_exact("qkv", under(with_gradients(layer.apply)), draw, with_gradients(wide.apply),
                           f"query, key and value as one {recipe} product",
                           seeds=marked_seeds(request) if request.node.get_closest_marker("check1_shards")
                           else JOINED_SEEDS["qkv", False])


@pytest.mark.parametrize("recipe", ["blockwise_fp8"])
def test_an_mlps_gate_and_up_under_a_recipe_the_chain_declines_are_one_product_as_exact_as_apart(recipe):
    """A gated MLP's gate and up (256 wide each, 128 deep) under a recipe whose scales are its blocks' alone,
    where the recipe's chain declines the MLP (a policy keeping its gated product, which blockwise FP8's chain
    cannot keep; MXFP8's keeps it as its residual, row 17029, `GatedMLP._chained`): one
    recipe product of the two kernels side by side, a product fewer than apart, its output and every gradient
    on par with apart from float64 (check 1): their input quantized once, each weight block and cotangent
    block as apart, the input's gradient summed over both before it rounds."""
    from dew.nn.mlp import GatedMLP
    from dew.nn.numerics import NUMERICS_PRESETS, projection_role
    from dew.nn.residuals import Residual, recomputing

    numerics = next(each for each in NUMERICS_PRESETS.values()
                    if each.low_precision is not None and each.low_precision.recipe == recipe)
    mlp = GatedMLP(hidden_features=256, out_features=128, activation="swiglu", dtype=jnp.bfloat16)
    params = mlp.init(jax.random.key(8), jnp.zeros((2, 64, 128), jnp.bfloat16))
    draw = drawing(params, (2, 64, 128), jnp.bfloat16)

    def under(run):
        def recipe_run(*operands):
            with (generation.run_precision(numerics), projection_role("mlp"),
                  recomputing((), retained=(Residual.GATED_PRODUCT,))):
                return run(*operands)
        return recipe_run

    x = draw(0)[1]
    with row_joins("gate_up", joins=False):
        apart = recipe_products(recipe, under(mlp.apply), params, x)
    with row_joins("gate_up"):
        assert recipe_products(recipe, under(mlp.apply), params, x) == apart - 1
    assert_joined_as_exact("gate_up", under(with_gradients(mlp.apply)), draw,
                           with_gradients(mlp.clone(dtype=jnp.float64).apply),
                           f"a gated MLP's gate and up as one {recipe} product",
                           seeds=JOINED_SEEDS["recipe gates"])


def test_projections_whose_kernels_vary_over_a_checked_shard_map_run_side_by_side():
    """Llama-3.1-8B's attention layer (`_llama_8b`) over 12,288 bf16 rows applied inside a checked shard_map
    over two devices, its rows replicated, on an assumed H100, nothing named but the attention kernel: with
    its parameters whole or varying over the axis (`jax.lax.pcast`), each device's launch reads its own rows
    and kernels, its results typed as they vary (row 9808), so its query, key and value run side by side
    (the receipt's geometry), the admission and its launch reading one condition, no automatic mesh axis
    (head review of b68fc2382)."""
    from jax.sharding import Mesh, PartitionSpec

    mesh = Mesh(np.array(jax.devices()[:2]), ("data",))
    layer = _llama_8b()
    x = jax.ShapeDtypeStruct((3, 4096, 4096), jnp.bfloat16)
    params = jax.eval_shape(layer.init, jax.random.key(0), x)
    for varying in (False, True):
        def applied(params, x, varying=varying):
            return layer.apply(jax.lax.pcast(params, ("data",), to="varying") if varying else params, x)

        mapped = jax.shard_map(applied, mesh=mesh, in_specs=(PartitionSpec(), PartitionSpec()),
                               out_specs=PartitionSpec("data") if varying else PartitionSpec())
        under = (generation.assumed("sm90"), generation.chosen(attention="xla"))
        # Rime's GEMMs take the query, key and value apart (row 19966).
        assert _qkv_routes(layer, params, x, *under, apply=mapped)[:1] == ["apart"], varying


def _assert_mixer_lora_handoff(layer, params, x_val, cot, call, target_mod: str) -> None:
    """Verify LoRA interception hands off `side_by_side` cleanly to apart with live `lora_B` gradients."""
    from dew.lora import LoRA

    adapted = LoRA(rank=4, modules=(target_mod,)).apply(layer, params, key=jax.random.key(1))
    a_vars = nn.unbox(adapted.variables)
    rng = np.random.default_rng(20922)

    def set_nonzero_b(path, leaf):
        if getattr(path[-1], "key", None) == "lora_B":
            return jnp.asarray(rng.normal(scale=0.1, size=leaf.shape).astype(np.float32), leaf.dtype)
        return leaf

    a_vars_nz = jax.tree_util.tree_map_with_path(set_nonzero_b, a_vars)

    def adapted_loss(variables):
        out = (adapted.model.apply(variables, x_val, call) if call is not None
               else adapted.model.apply(variables, x_val))
        assert isinstance(out, jax.Array)
        return jnp.sum((out * cot).astype(jnp.float32)), out

    with row_joins("qkv"):
        (_, out_z), _ = jax.value_and_grad(adapted_loss, has_aux=True)(a_vars)
        (_, out_nz), grads_nz = jax.value_and_grad(adapted_loss, has_aux=True)(a_vars_nz)
    assert np.any(np.asarray(out_nz) != np.asarray(out_z))
    b_grads = [leaf for path, leaf in jax.tree_util.tree_leaves_with_path(grads_nz)
               if getattr(path[-1], "key", None) == "lora_B"]
    assert b_grads and all(np.any(np.asarray(g) != 0) for g in b_grads), b_grads


@pytest.mark.parametrize("kind", ["gdn", "kda", "kda_full_gate", "lightning"])
def test_linear_mixers_join_input_projections_under_fp8_recipe_with_apart_parity(kind):
    """`GatedDeltaNet` (`in_proj_qkv, in_proj_z`), `KimiDeltaAttention` (`q_proj, k_proj, v_proj`,
    plus `g_proj` when `full_rank_gate`), and `LightningAttention` (`qkv_proj, output_gate`) join their
    shared-input projections through `joined.side_by_side` under FP8 recipes in both training and cached
    multi-token prefill/replay (`decode=True`), hold Check 1 value and gradient parity against `qkv='apart'`
    from float64 truth, keep KDA's one-row BF16 decode barrier, and hand off cleanly under LoRA."""
    from dew.nn.inputs import MixerCall
    from dew.nn.kda import KimiDeltaAttention
    from dew.nn.mixers.lightning import LightningAttention, lightning_slopes
    from dew.nn.numerics import LowPrecision, Numerics

    numerics = Numerics(low_precision=LowPrecision(recipe="blockwise_fp8", roles=("mixer",)))
    x_shape = (2, 32, 128)
    depth = jnp.zeros((2, 32), jnp.int32) if kind == "lightning" else None
    call = MixerCall(depth=depth) if depth is not None else None
    decode_call = MixerCall(decode=True, depth=depth)
    if kind == "gdn":
        layer = GatedDeltaNet(emb_features=128, num_k_heads=4, num_v_heads=4, head_k_dim=32, head_v_dim=32,
                              dtype=jnp.bfloat16)
        saved_products = 1
    elif kind == "kda":
        layer = KimiDeltaAttention(emb_features=128, num_heads=4, head_dim=32, dtype=jnp.bfloat16)
        saved_products = 2
    elif kind == "kda_full_gate":
        layer = KimiDeltaAttention(emb_features=128, num_heads=4, head_dim=32, full_rank_gate=True,
                                   dtype=jnp.bfloat16)
        saved_products = 3
    else:
        layer = LightningAttention(emb_features=128, num_heads=4, head_dim=32, layers=2,
                                   slopes=lightning_slopes(4), dtype=jnp.bfloat16)
        saved_products = 1

    wide_layer = layer.clone(dtype=jnp.float64)

    def run_layer(params, x_in):
        return layer.apply(params, x_in, call) if call is not None else layer.apply(params, x_in)

    def run_wide(params, x_in):
        return wide_layer.apply(params, x_in, call) if call is not None else wide_layer.apply(params, x_in)

    def run_cached(params, x_in):
        return layer.apply(params, x_in, decode_call, mutable=["cache"])

    def run_wide_cached(params, x_in):
        return wide_layer.apply(params, x_in, decode_call, mutable=["cache"])

    x_init = jnp.zeros(x_shape, jnp.bfloat16)
    params = nn.unbox(layer.init(jax.random.key(0), x_init, call) if call is not None
                      else layer.init(jax.random.key(0), x_init))
    draw = drawing(params, x_shape, jnp.bfloat16)
    under = functools.partial(_under_mixer_recipe, numerics)

    _, x_val, cot = draw(0)
    for label, target_run in (("train", run_layer), ("cached", run_cached)):
        with row_joins("qkv", joins=False):
            apart_n = recipe_products("blockwise_fp8", under(target_run), params, x_val)
        auto_n = recipe_products("blockwise_fp8", under(target_run), params, x_val)
        with row_joins("qkv"):
            joined_n = recipe_products("blockwise_fp8", under(target_run), params, x_val)
        assert auto_n == joined_n == apart_n - saved_products, (kind, label, apart_n, auto_n, joined_n)

    assert_joined_as_exact("qkv", under(with_gradients(run_layer)), draw, with_gradients(run_wide),
                           f"mixer {kind} side_by_side under blockwise_fp8",
                           seeds=JOINED_SEEDS["recipe gates"])
    assert_joined_as_exact("qkv", under(run_cached), lambda seed: draw(seed)[:2], run_wide_cached,
                           f"mixer {kind} cached prefill side_by_side under blockwise_fp8",
                           seeds=JOINED_SEEDS["recipe gates"])
    if kind == "kda":
        single_token = jnp.zeros((1, 1, 128), jnp.bfloat16)
        graph = jax.make_jaxpr(lambda p, t: layer.apply(p, t, MixerCall(decode=True), mutable=["cache"]))(
            params, single_token)
        traced = list(equations(graph, platform="cuda"))
        qkv_barriers = [
            equation for equation in traced
            if equation.primitive is jax.lax.optimization_barrier_p
            and len(equation.invars) == 3 and len(equation.outvars) == 3
            and all(getattr(var.aval, "shape", None) == (1, 1, 128) for var in equation.outvars)
        ]
        assert any(
            concat.primitive is jax.lax.concatenate_p and tuple(concat.invars) == tuple(barrier.outvars)
            for barrier in qkv_barriers for concat in traced
        ), qkv_barriers

    target_mod = "in_proj_qkv" if kind == "gdn" else "qkv_proj" if kind == "lightning" else "q_proj"
    _assert_mixer_lora_handoff(layer, params, x_val, cot, call, target_mod)


