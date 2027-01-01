"""Projections joined per call (`dew.nn.joined`): one GEMM in place of a
layer's own projection calls, where a generation's kernel row measured it
faster."""

import contextlib
import dataclasses
import functools
from collections.abc import Callable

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


def side_by_side_products(monkeypatch, function, *args, trace: Callable = jax.eval_shape
                          ) -> set[tuple[frozenset[str], int]]:
    """Each one product `function`'s trace over `args` (abstract) takes of several projections' kernels
    side by side (`joined._one_product`, a recipe's or a GEMM's): the projections it holds, by name, and its
    output's width; none where it hands them back each to its own call. `trace(function, *args)` traces it:
    its abstract evaluation, or a compile for a GPU (`kernel_compile.lowered_for`)."""
    from dew.nn import joined

    taken, product = set(), joined._one_product

    def recorded(x, projections, arranged):
        out = product(x, projections, arranged)
        if out is not None:
            taken.add((frozenset(projection.name for projection in projections), out.shape[-1]))
        return out

    with monkeypatch.context() as patched:
        patched.setattr(joined, "_one_product", recorded)
        trace(function, *args)
    return taken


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
    from dew.nn.programs import equations as every_equation

    layer = _gated_mlp()
    x = jax.ShapeDtypeStruct((2, 64, 256), jnp.bfloat16)
    params = jax.eval_shape(layer.init, jax.random.key(0), x)
    stacked = {(256, 2, 512), (256, 1024)}

    def step(*named):
        with (generation.assumed(target), generation.chosen(gated_mlp="apart", **dict(named)),
              generation.routes() as routes, generation.seen() as launches):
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


def _extended_mixer_case(kind: str):
    """Build `(layer, wide_layer, recipe, saved_products, x_shape)` for extended `side_by_side` mixers."""
    from dew.nn.deepseek_v4 import DeepseekV4Attention
    from dew.nn.mla import MultiHeadLatentAttention
    from dew.nn.qsa import QSA

    x_shape = (2, 32, 128)
    if kind == "qsa":
        ctx = MixerContext(emb_features=128, num_heads=4, num_kv_heads=4, head_dim=32, max_seq_len=32,
                           dtype=jnp.bfloat16)
        spec = QSA(indexer_n_heads=3, indexer_head_dim=32, indexer_budget=16, indexer_compress_ratio=2)
        layer = CausalSelfAttention(ctx, qsa=spec)
        return (layer, CausalSelfAttention(dataclasses.replace(ctx, dtype=jnp.float64), qsa=spec),
                "blockwise_fp8", 3, x_shape)
    if kind == "attn_gate":
        ctx = MixerContext(emb_features=128, num_heads=4, num_kv_heads=4, head_dim=32, max_seq_len=32,
                           output_gate=True, dtype=jnp.bfloat16)
        layer = CausalSelfAttention(ctx, gate_projection="own")
        wide = CausalSelfAttention(dataclasses.replace(ctx, dtype=jnp.float64), gate_projection="own")
        return layer, wide, "blockwise_fp8", 3, x_shape
    if kind == "k_eq_v":
        ctx = MixerContext(emb_features=128, num_heads=4, num_kv_heads=4, head_dim=32, max_seq_len=32,
                           k_eq_v=True, dtype=jnp.bfloat16)
        layer = CausalSelfAttention(ctx)
        return (layer, CausalSelfAttention(dataclasses.replace(ctx, dtype=jnp.float64)),
                "blockwise_fp8", 1, x_shape)
    if kind == "mla":
        layer = MultiHeadLatentAttention(
            emb_features=128, num_heads=4, max_seq_len=32, q_lora_rank=128, kv_lora_rank=96,
            qk_nope_head_dim=32, qk_rope_head_dim=32, v_head_dim=32, output_gate=True, dtype=jnp.bfloat16)
        return layer, layer.clone(dtype=jnp.float64), "blockwise_fp8", 2, x_shape
    if kind == "deepseek_v4":
        layer = DeepseekV4Attention(
            emb_features=128, num_heads=4, head_dim=128, q_lora_rank=128, o_groups=2, o_lora_rank=32,
            rope_dim=32, sliding_window=16, max_seq_len=32, dtype=jnp.bfloat16)
        return layer, layer.clone(dtype=jnp.float64), "blockwise_fp8", 1, x_shape
    layer = GatedDeltaNet(emb_features=128, num_k_heads=4, num_v_heads=16, head_k_dim=32, head_v_dim=32,
                          fused_in_proj=True, dtype=jnp.bfloat16)
    return layer, layer.clone(dtype=jnp.float64), "mxfp8", 1, x_shape


@pytest.mark.parametrize("kind", ["qsa", "attn_gate", "k_eq_v", "mla", "deepseek_v4", "gdn_fused"])
def test_attention_and_mla_mixers_join_extended_input_projections_under_fp8_recipe(kind):
    """`CausalSelfAttention` (`qsa` `index_qk_proj`, `gate_proj`, `k_eq_v`), `MultiHeadLatentAttention`
    (`q_a_proj, kv_a_proj_with_mqa, g_proj`), `DeepseekV4Attention` (`q_a_proj, kv_proj`), and
    `GatedDeltaNet(fused_in_proj=True)` (`in_proj_qkvz, in_proj_ba`) join shared-input projections through
    `joined.side_by_side_group` under FP8 recipes and hold Check 1 parity against `qkv='apart'`."""
    from dew.nn.inputs import MixerCall
    from dew.nn.numerics import LowPrecision, Numerics

    layer, wide_layer, recipe, saved_products, x_shape = _extended_mixer_case(kind)
    numerics = Numerics(low_precision=LowPrecision(recipe=recipe, roles=("mixer",)))
    params = nn.unbox(layer.init(jax.random.key(0), jnp.zeros(x_shape, jnp.bfloat16)))
    draw = drawing(params, x_shape, jnp.bfloat16)
    under = functools.partial(_under_mixer_recipe, numerics)
    _, x_val, cot = draw(0)

    with row_joins("qkv", joins=False):
        apart_n = recipe_products(recipe, under(layer.apply), params, x_val)
    auto_n = recipe_products(recipe, under(layer.apply), params, x_val)
    with row_joins("qkv"):
        joined_n = recipe_products(recipe, under(layer.apply), params, x_val)
    assert auto_n == joined_n == apart_n - saved_products, (kind, apart_n, auto_n, joined_n)
    if kind == "qsa":
        def run_cached(params_in, x_in):
            return layer.apply(params_in, x_in, MixerCall(decode=True), mutable=["cache"])

        with row_joins("qkv", joins=False):
            apart_cached = recipe_products(recipe, under(run_cached), params, x_val)
        assert recipe_products(recipe, under(run_cached), params, x_val) == apart_cached - saved_products

    assert_joined_as_exact("qkv", under(with_gradients(layer.apply)), draw, with_gradients(wide_layer.apply),
                           f"extended {kind} side_by_side under {recipe}",
                           seeds=JOINED_SEEDS["recipe gates"])
    if kind == "attn_gate":
        _assert_mixer_lora_handoff(layer, params, x_val, cot, None, "gate_proj")


TERMS_PROJECTIONS = frozenset({"q_proj", "k_proj", "v_proj", "relative", "sink_proj"})
"""The projections an attention layer reading a relative bias and sinks of its own joins side by side."""


def _attention_terms(dtype=jnp.bfloat16, *, packed: bool = False, gated: bool = False
                     ) -> CausalSelfAttention:
    """An attention layer whose queries read a relative bias and sinks of their own (Inkling 2's), of 32
    heads, whose sinks and bias states, one a head, lie on MXFP8's 32-wide blocks; its query, key and value
    one projection where `packed`, its output gated by a projection of its own where `gated`."""
    from dew.nn.attention_terms import RelativeBias

    return CausalSelfAttention(MixerContext(emb_features=128, num_heads=32, num_kv_heads=4, head_dim=16,
                                            max_seq_len=32, output_gate=gated, dtype=dtype),
                               projected_sinks=True, relative_bias=RelativeBias(rank=1, extent=8),
                               packed=packed, gate_projection="own" if gated else "query")


def _under_mxfp8(run):
    """`run` under an MXFP8 recipe over the mixer's projections."""
    from dew.nn.numerics import LowPrecision, Numerics

    return _under_mixer_recipe(Numerics(low_precision=LowPrecision(recipe="mxfp8", roles=("mixer",))), run)


@pytest.mark.parametrize("packed, gated, saved", [(False, False, 4), (True, False, 2), (True, True, 3)],
                         ids=["apart", "packed", "packed-gated"])
def test_an_attention_layers_relative_bias_and_sinks_project_beside_its_query_key_and_value(
        packed, gated, saved):
    """A layer whose queries read a relative bias and sinks of their own (Inkling 2's) projects the bias's
    states and the sinks beside its query, key and value, one MXFP8 product of them all where the run joins
    its projections (`CausalSelfAttention._query`), a packed layer's beside its one projection, its own
    gate's too (rows 21696, 21737), and computes and learns as with each projection apart, on par from
    float64 (check 1)."""
    layer, wide = (_attention_terms(dtype, packed=packed, gated=gated)
                   for dtype in (jnp.bfloat16, jnp.float64))
    params = nn.unbox(layer.init(jax.random.key(0), jnp.zeros((2, 32, 128), jnp.bfloat16)))
    draw = drawing(params, (2, 32, 128), jnp.bfloat16)
    with row_joins("qkv", joins=False):
        apart = recipe_products("mxfp8", _under_mxfp8(layer.apply), params, draw(0)[1])
    with row_joins("qkv"):
        assert recipe_products("mxfp8", _under_mxfp8(layer.apply), params, draw(0)[1]) == apart - saved, apart
    assert_joined_as_exact("qkv", _under_mxfp8(with_gradients(layer.apply)), draw,
                           with_gradients(wide.apply), "a relative bias's states and sinks beside the query",
                           seeds=JOINED_SEEDS["recipe gates"])


@pytest.mark.parametrize("form", ["apart", "packed", "packed-mxfp8", "packed-gated", "packed-gated-mxfp8"])
def test_an_attention_layers_relative_bias_and_sinks_join_its_query_as_a_b300_compiles_it(monkeypatch, form):
    """Traced and compiled for two B300s (`sm103`, compile-only: `kernel_compile.lowered_for`), forward and
    backward, its rows split over them, the layer of
    `test_an_attention_layers_relative_bias_and_sinks_project_beside_its_query_key_and_value` under MXFP8
    takes its query, key, value, relative bias states and sinks in one product side by side
    (`joined._one_product`), as that GPU's kernels choose it; a packed layer's one projection takes them, its
    own gate's too, where it is gated by one, in one MXFP8 product as well. In bf16 those ride its one
    projection apart, a run naming its projections joined though Rime's grouped GEMM takes none of them
    beside it (rows 21696, 21737)."""
    from jax.sharding import PartitionSpec
    from kernel_compile import Expected, lowered_for

    layer = _attention_terms(packed=form != "apart", gated="gated" in form)
    x = jax.ShapeDtypeStruct((2, 32, 128), jnp.bfloat16)
    params = jax.eval_shape(lambda: nn.unbox(layer.init(jax.random.key(0), jnp.zeros(x.shape, x.dtype))))
    mxfp8 = form == "apart" or form.endswith("mxfp8")
    run = with_gradients(_under_mxfp8(layer.apply) if mxfp8 else layer.apply)
    rows = Expected((("data", 2),), (None, PartitionSpec("data"), PartitionSpec("data")), frozenset())

    def compiled(function, *args):
        return lowered_for(function, args, "sm103", rows).compile()

    with row_joins("qkv"):
        products = side_by_side_products(monkeypatch, run, params, x, x, trace=compiled)
    packed = frozenset({"qkv_proj", "relative", "sink_proj", *("gate_proj",) * ("gated" in form)})
    joined = {"apart": TERMS_PROJECTIONS, "packed-mxfp8": packed, "packed-gated-mxfp8": packed}.get(form)
    assert {names for names, _ in products} == ({joined} if joined else set()), products


@pytest.mark.parametrize("kind", ["lightning", "gdn", "gdn_fused"])
def test_a_mixers_one_projection_of_its_queries_keys_and_values_takes_its_gate_beside_it_where_a_launch_does(
        monkeypatch, kind):
    """A mixer whose query, key and value are one projection (Lightning's `qkv_proj`, a gated delta net's
    `in_proj_qkv` or fused `in_proj_qkvz`) projects its gates beside it only where a launch or the run's
    recipe takes them (`joined.BesideCase.core`): traced for a B300 in bf16, a run naming its projections
    joined, each is its own call, where Rime's grouped GEMM, which takes no matrices side by side, refused
    them (row 21737)."""
    from dew.nn.inputs import MixerCall
    from dew.nn.mixers.lightning import LightningAttention, lightning_slopes

    x = jnp.zeros((2, 32, 128), jnp.bfloat16)
    calls: tuple = ()
    if kind == "lightning":
        layer = LightningAttention(emb_features=128, num_heads=4, head_dim=32, layers=2,
                                   slopes=lightning_slopes(4), dtype=jnp.bfloat16)
        calls = (MixerCall(depth=jnp.zeros((2, 32), jnp.int32)),)
    else:
        layer = GatedDeltaNet(emb_features=128, num_k_heads=4, num_v_heads=4 if kind == "gdn" else 16,
                              head_k_dim=32, head_v_dim=32, fused_in_proj=kind == "gdn_fused",
                              dtype=jnp.bfloat16)
    params = nn.unbox(layer.init(jax.random.key(0), x, *calls))

    def run(params, x):
        return layer.apply(params, x, *calls)

    with generation.assumed("sm103"), row_joins("qkv"):
        products = side_by_side_products(monkeypatch, run, params, x)
    # Its one projection of query, key and value joins nothing; a join of its own gates (a gated delta net's
    # b and a, `Choice.DELTA_GATES`) is another choice's.
    one = {"lightning": "qkv_proj", "gdn": "in_proj_qkv", "gdn_fused": "in_proj_qkvz"}[kind]
    assert not [names for names, _ in products if one in names], products


@pytest.mark.parametrize("lora, bias", [(True, False), (False, False), (False, True)],
                         ids=["low-rank", "plain", "plain-biased"])
def test_an_mla_layers_latent_keys_and_values_are_the_join_its_run_names_and_its_gate_rides_it(
        monkeypatch, lora, bias):
    """An MLA layer's query (or its low-rank one) and its latent keys and values are the join a run naming
    its projections joined asks, its gate riding it (`joined.BesideCase.core`): traced for a B300 in bf16,
    where Rime's grouped GEMM takes no matrices side by side, the run's named join is refused, both its query
    forms alike (row 21768: a plain query's ran apart unsaid); biased latent keys and values
    (`attention_bias`) beside a bias-free query are no part of it, and the gate beside the query alone runs
    apart. Under an FP8 recipe each joins in one product, the biased latent apart."""
    from dew.nn.kernels import selection
    from dew.nn.mla import MultiHeadLatentAttention
    from dew.nn.numerics import LowPrecision, Numerics

    layer = MultiHeadLatentAttention(
        emb_features=128, num_heads=4, max_seq_len=32, q_lora_rank=128 if lora else None, kv_lora_rank=96,
        qk_nope_head_dim=32, qk_rope_head_dim=32, v_head_dim=32, output_gate=True, attention_bias=bias,
        dtype=jnp.bfloat16)
    x = jnp.zeros((2, 32, 128), jnp.bfloat16)
    params = nn.unbox(layer.init(jax.random.key(0), x))
    # XLA's attention, which lowers on any host: the joins are the question, not B300's attention.
    with generation.assumed("sm103"), generation.chosen(attention="xla"), row_joins("qkv"):
        if bias:
            assert not side_by_side_products(monkeypatch, layer.apply, params, x)
        else:
            with pytest.raises(selection.KernelRefused):
                jax.eval_shape(layer.apply, params, x)
    recipe = Numerics(low_precision=LowPrecision(recipe="blockwise_fp8", roles=("mixer",)))
    with row_joins("qkv"):
        products = side_by_side_products(monkeypatch, _under_mixer_recipe(recipe, layer.apply), params, x)
    query = "q_a_proj" if lora else "q_proj"
    joined = {query, "g_proj", *(("kv_a_proj_with_mqa",) * (not bias))}
    assert {names for names, _ in products} == {frozenset(joined)}, products


def test_extended_side_by_side_guards_qsa_dce_unaligned_width_and_mla_overrides():
    """`joinable_beside` preserves short-sequence QSA DCE, keeps QKV joined when an extra projection has
    unaligned recipe width, and preserves custom `MultiHeadLatentAttention._output` overrides."""
    from dew.nn.mla import MultiHeadLatentAttention
    from dew.nn.numerics import LowPrecision, Numerics
    from dew.nn.qsa import QSA

    fp8 = Numerics(low_precision=LowPrecision(recipe="blockwise_fp8", roles=("mixer",)))
    mxfp8 = Numerics(low_precision=LowPrecision(recipe="mxfp8", roles=("mixer",)))
    under_fp8 = functools.partial(_under_mixer_recipe, fp8)
    under_mx = functools.partial(_under_mixer_recipe, mxfp8)

    # 1. Short-sequence uncached QSA (S <= budget) skips joining index_qk_proj so XLA keeps DCEing it.
    qsa_layer, _, _, _, _ = _extended_mixer_case("qsa")
    x_short = jnp.zeros((2, 16, 128), jnp.bfloat16)
    qsa_params = nn.unbox(qsa_layer.init(jax.random.key(0), x_short))
    with row_joins("qkv", joins=False):
        short_apart = recipe_products("blockwise_fp8", under_fp8(qsa_layer.apply), qsa_params, x_short)
    short_auto = recipe_products("blockwise_fp8", under_fp8(qsa_layer.apply), qsa_params, x_short)
    assert short_auto == short_apart - 2, (short_apart, short_auto)

    # 2. Unaligned QSA width (96) leaves index_qk_proj apart under blockwise_fp8 while keeping QKV joined,
    #    and joins all four under mxfp8 (block 32).
    attn_ctx = MixerContext(emb_features=128, num_heads=4, num_kv_heads=4, head_dim=32, max_seq_len=32,
                            dtype=jnp.bfloat16)
    unaligned = CausalSelfAttention(attn_ctx, qsa=QSA(indexer_n_heads=2, indexer_head_dim=32,
                                                      indexer_budget=16, indexer_compress_ratio=2))
    x_full = jnp.zeros((2, 32, 128), jnp.bfloat16)
    unaligned_params = nn.unbox(unaligned.init(jax.random.key(0), x_full))
    with row_joins("qkv", joins=False):
        unaligned_fp8 = recipe_products("blockwise_fp8", under_fp8(unaligned.apply), unaligned_params, x_full)
        unaligned_mx = recipe_products("mxfp8", under_mx(unaligned.apply), unaligned_params, x_full)
    assert recipe_products("blockwise_fp8", under_fp8(unaligned.apply), unaligned_params, x_full) == (
        unaligned_fp8 - 2)
    assert recipe_products("mxfp8", under_mx(unaligned.apply), unaligned_params, x_full) == unaligned_mx - 3

    # 3. Overridden MLA._output(self, attention, gating) keeps raw x (128 wide, not 256-wide g_proj(x))
    #    as gating and still joins q_a_proj + kv_a_proj_with_mqa (-1).
    seen_gating: list[tuple[int, ...]] = []

    class _CustomOutputMLA(MultiHeadLatentAttention):
        def _output(self, attention, gating):
            seen_gating.append(tuple(gating.shape))
            return super()._output(attention, gating) * jnp.asarray(2.0, attention.dtype)

    mla_custom = _CustomOutputMLA(
        emb_features=128, num_heads=4, max_seq_len=32, q_lora_rank=128, kv_lora_rank=96,
        qk_nope_head_dim=32, qk_rope_head_dim=32, v_head_dim=64, output_gate=True, dtype=jnp.bfloat16)
    x_mla = jax.random.normal(jax.random.key(3), x_full.shape, jnp.bfloat16)
    mla_params = nn.unbox(mla_custom.init(jax.random.key(0), x_mla))
    seen_gating.clear()
    with row_joins("qkv", joins=False):
        custom_apart = recipe_products("blockwise_fp8", under_fp8(mla_custom.apply), mla_params, x_mla)
    custom_auto = recipe_products("blockwise_fp8", under_fp8(mla_custom.apply), mla_params, x_mla)
    assert custom_auto == custom_apart - 1, (custom_apart, custom_auto)
    seen_gating.clear()
    out_custom = under_fp8(mla_custom.apply)(mla_params, x_mla)
    assert seen_gating == [x_mla.shape] and np.all(np.isfinite(np.asarray(out_custom)))


@pytest.mark.mesh(devices=2)
def test_extended_side_by_side_tp_kernel_and_bias_placement_guards(monkeypatch):
    """Public `CausalSelfAttention.apply` under Explicit TP (mixed mesh with `placing(layout)` active) and
    Auto TP takes its TP-sharded query, key, value and gate projections in one recipe product as wide as the
    four, its replicated `index_qk_proj` in none of theirs (row 21587), matches the single-device output
    and gradients across forward/backward, and hands off cleanly when `k_eq_v=True, attention_bias=True`
    pairs equal Explicit kernels with mismatched Explicit biases."""
    from jax.sharding import NamedSharding, PartitionSpec as P
    from reference_error import assert_rows_near

    from dew.mesh import DEFAULT_RULES
    from dew.nn.numerics import LowPrecision, Numerics
    from dew.nn.qsa import QSA
    from dew.nn.sharding import boxed, boxed_axes, placing
    from dew.training import Layout, MeshSpec

    fp8 = Numerics(low_precision=LowPrecision(recipe="blockwise_fp8", roles=("mixer",)))
    under_fp8 = functools.partial(_under_mixer_recipe, fp8)
    x_full = jnp.zeros((2, 32, 128), jnp.bfloat16)

    def sq_loss(layer, params_in, x_in):
        out = under_fp8(layer.apply)(params_in, x_in)
        assert isinstance(out, jax.Array)
        return jnp.sum(out.astype(jnp.float32) ** 2), out

    tp_ctx = MixerContext(emb_features=128, num_heads=8, num_kv_heads=8, head_dim=32, max_seq_len=32,
                          output_gate=True, dtype=jnp.bfloat16)
    tp_layer = CausalSelfAttention(
        tp_ctx, gate_projection="own",
        qsa=QSA(indexer_n_heads=3, indexer_head_dim=32, indexer_budget=16, indexer_compress_ratio=2))
    mesh = MeshSpec(tensor=2, explicit=("tensor",)).build(jax.devices()[:2])
    drawn = tp_layer.init(jax.random.key(0), x_full)
    plain_params = nn.unbox(drawn)
    x_host = jax.random.normal(jax.random.key(2), x_full.shape, jnp.bfloat16)
    (_ref_val, ref_out), ref_grads = jax.jit(jax.value_and_grad(
        functools.partial(sq_loss, tp_layer), argnums=0, has_aux=True))(plain_params, x_host)

    col_sh, row_sh, rep_sh = (NamedSharding(mesh, P(None, "tensor")), NamedSharding(mesh, P("tensor", None)),
                              NamedSharding(mesh, P()))

    def place_tp(path, leaf):
        names = tuple(getattr(key, "key", None) for key in path)
        if names[-1] == "kernel" and names[-2] in ("q_proj", "k_proj", "v_proj", "gate_proj"):
            return jax.device_put(leaf, col_sh)
        return jax.device_put(leaf, row_sh if names[-1] == "kernel" and names[-2] == "o_proj" else rep_sh)

    tp_params = jax.tree_util.tree_map_with_path(place_tp, plain_params)
    x_tp = jax.device_put(x_host, rep_sh)
    layout = Layout(min_shard=1)
    together = ("q_proj", "k_proj", "v_proj", "gate_proj")
    product = frozenset(together), sum(plain_params["params"][name]["kernel"].shape[-1] for name in together)

    def joined_apart(products):
        return product in products and not any("index_qk_proj" in names for names, _ in products)

    with jax.set_mesh(mesh), nn.logical_axis_rules(DEFAULT_RULES), boxed(boxed_axes(drawn)), placing(layout):
        products = side_by_side_products(monkeypatch, under_fp8(tp_layer.apply), tp_params, x_tp)
        assert joined_apart(products), products
        (val_tp, out_tp), grads_tp = jax.jit(jax.value_and_grad(
            functools.partial(sq_loss, tp_layer), argnums=0, has_aux=True))(tp_params, x_tp)
        assert np.isfinite(np.asarray(jax.device_get(val_tp)))
        assert_rows_near(np.asarray(jax.device_get(out_tp), np.float64).reshape(-1, 128),
                         np.asarray(ref_out, np.float64).reshape(-1, 128), "explicit TP output", scaled=1e-2)
        for name in ("q_proj", "k_proj", "v_proj", "gate_proj", "o_proj"):
            got_k = np.asarray(jax.device_get(grads_tp["params"][name]["kernel"]), np.float64)
            ref_k = np.asarray(ref_grads["params"][name]["kernel"], np.float64)
            assert np.all(np.isfinite(got_k)) and np.any(got_k != 0), name
            assert_rows_near(got_k, ref_k, f"explicit TP {name}", scaled=1e-2)
        idx_grad = np.asarray(jax.device_get(grads_tp["params"]["indexer"]["index_qk_proj"]["kernel"]),
                              np.float64)
        idx_ref = np.asarray(ref_grads["params"]["indexer"]["index_qk_proj"]["kernel"], np.float64)
        assert np.all(np.isfinite(idx_grad)) and np.array_equal(idx_grad, idx_ref)

    auto_mesh = MeshSpec(tensor=2).build(jax.devices()[:2])
    auto_params = jax.device_put(plain_params, layout.shardings(auto_mesh, drawn))
    with (jax.set_mesh(auto_mesh), nn.logical_axis_rules(DEFAULT_RULES), boxed(boxed_axes(drawn)),
          placing(layout)):
        products = side_by_side_products(monkeypatch, under_fp8(tp_layer.apply), auto_params, x_host)
        assert joined_apart(products), products
        (val_auto, out_auto), grads_auto = jax.jit(jax.value_and_grad(
            functools.partial(sq_loss, tp_layer), argnums=0, has_aux=True))(auto_params, x_host)
        assert np.isfinite(np.asarray(jax.device_get(val_auto)))
        assert_rows_near(np.asarray(jax.device_get(out_auto), np.float64).reshape(-1, 128),
                         np.asarray(ref_out, np.float64).reshape(-1, 128), "auto TP output", scaled=1e-2)
        assert all(np.all(np.isfinite(np.asarray(jax.device_get(grad))))
                   for grad in jax.tree.leaves(grads_auto))

    # Equal Explicit kernels (replicated) with mismatched Explicit biases (MQA: q bias on tensor, single-head
    # k bias replicated) under `placing(layout)` must hand off cleanly instead of failing on bias concat.
    biased_ctx = MixerContext(emb_features=128, num_heads=8, num_kv_heads=1, head_dim=128, max_seq_len=32,
                              k_eq_v=True, attention_bias=True, attention_sinks=True, dtype=jnp.bfloat16)
    biased_layer = CausalSelfAttention(biased_ctx)
    biased_drawn = biased_layer.init(jax.random.key(4), x_full)
    biased_plain = nn.unbox(biased_drawn)
    (_, ref_b_out), _ = jax.jit(jax.value_and_grad(
        functools.partial(sq_loss, biased_layer), argnums=0, has_aux=True))(biased_plain, x_host)
    bias_sh = NamedSharding(mesh, P("tensor"))

    def place_mismatched_bias(path, leaf):
        names = tuple(getattr(key, "key", None) for key in path)
        if names[-2:] == ("q_proj", "bias") or names[-1] == "sinks":
            return jax.device_put(leaf, bias_sh)
        if names[-2:] == ("o_proj", "kernel"):
            return jax.device_put(leaf, row_sh)
        return jax.device_put(leaf, rep_sh)

    biased_params = jax.tree_util.tree_map_with_path(place_mismatched_bias, biased_plain)
    with (jax.set_mesh(mesh), nn.logical_axis_rules(DEFAULT_RULES), boxed(boxed_axes(biased_drawn)),
          placing(layout)):
        with row_joins("qkv", joins=False):
            b_apart = recipe_products("blockwise_fp8", under_fp8(biased_layer.apply), biased_params, x_tp)
        b_auto = recipe_products("blockwise_fp8", under_fp8(biased_layer.apply), biased_params, x_tp)
        assert b_auto == b_apart, (b_apart, b_auto)
        (val_b, out_b), grads_b = jax.jit(jax.value_and_grad(
            functools.partial(sq_loss, biased_layer), argnums=0, has_aux=True))(biased_params, x_tp)
        assert np.isfinite(np.asarray(jax.device_get(val_b)))
        assert_rows_near(np.asarray(jax.device_get(out_b), np.float64).reshape(-1, 128),
                         np.asarray(ref_b_out, np.float64).reshape(-1, 128), "mismatched bias output",
                         scaled=1e-2)
        assert all(np.all(np.isfinite(np.asarray(jax.device_get(grad))))
                   for grad in jax.tree.leaves(grads_b))


@pytest.mark.mesh(devices=4)
def test_explicit_blockwise_fp8_partial_subset_multigroup_and_sm103_hlo():
    """`xla_products.step_scaled` and `gemm.blockwise_fp8_kernel_gradient` keep compatible Explicit
    contracting axes shard-local with `all-reduce` and zero `all-gather` on aligned TP, multi-group
    uneven expert blocks, and partial-subset 6-block 2x2 contractions (verified on Blackwell `sm103` HLO)."""
    from jax.sharding import NamedSharding, PartitionSpec as P
    from kernel_compile import compiling_for
    from reference_error import assert_rows_near

    from dew.nn.kernels import gemm, generation, xla_products
    from dew.nn.kernels.generation import compile_only_gpus
    from dew.telemetry import hlo
    from dew.telemetry.instrumentation import hlo_module
    from dew.training import MeshSpec

    def sm103_collectives(mesh_spec: MeshSpec, devices: int, fn, typed_args) -> tuple[int, int, int]:
        gpu_mesh = mesh_spec.build(compile_only_gpus("sm103", devices))
        specs = tuple(jax.ShapeDtypeStruct(val.shape, val.dtype, sharding=NamedSharding(gpu_mesh, spec))
                      for val, spec in typed_args)
        with compiling_for("sm103", gpu_mesh), jax.set_mesh(gpu_mesh), generation.chosen(blockwise_fp8="xla"):
            compiled = jax.jit(fn).trace(*specs).lower().compile()
        opcodes = [op.opcode for op in hlo.instructions(hlo.walk(hlo_module(compiled)))]
        exchanges = sum(opcodes.count(code) for code in (
            "all-gather", "all-to-all", "collective-permute", "reduce-scatter"))
        return opcodes.count("all-gather"), opcodes.count("all-reduce"), exchanges

    spec2 = MeshSpec(tensor=2, explicit=("tensor",))
    spec_f = MeshSpec(fsdp=2, explicit=("fsdp",))
    spec4 = MeshSpec(fsdp=2, tensor=2, explicit=("fsdp", "tensor"))
    spec8 = MeshSpec(fsdp=2, tensor=4, explicit=("fsdp", "tensor"))
    mesh2 = spec2.build(jax.devices()[:2])
    mesh_f = spec_f.build(jax.devices()[:2])
    mesh4 = spec4.build(jax.devices()[:4])
    rng = np.random.default_rng(20922)

    # 1. Aligned Explicit TP forward contraction (`K=256@tensor`, 2 blocks): parity + 0 exchanges, >=1 AR.
    tok = jnp.asarray(rng.normal(size=(128, 256)) * 0.2, jnp.bfloat16)
    ker = jnp.asarray(rng.normal(size=(1, 256, 128)) * 0.2, jnp.bfloat16)
    sizes = jnp.asarray([128], jnp.int32)
    rs = jnp.asarray(rng.uniform(0.5, 1.5, size=(2, 128)), jnp.float32)
    cs = jnp.asarray(rng.uniform(0.5, 1.5, size=(1, 2, 1)), jnp.float32)
    ref_fwd = xla_products.step_scaled(tok, ker, sizes, rs, cs)
    fwd_specs = ((tok, P(None, "tensor")), (ker, P(None, "tensor", None)), (sizes, P()),
                 (rs, P("tensor", None)), (cs, P(None, "tensor", None)))
    with jax.set_mesh(mesh2):
        got_fwd = jax.jit(xla_products.step_scaled)(
            *(jax.device_put(val, NamedSharding(mesh2, spec)) for val, spec in fwd_specs))
    assert_rows_near(np.asarray(jax.device_get(got_fwd), np.float64), np.asarray(ref_fwd, np.float64),
                     "aligned Explicit TP step_scaled", scaled=1e-4)
    ag_fwd, ar_fwd, ex_fwd = sm103_collectives(spec2, 2, xla_products.step_scaled, fwd_specs)
    assert ag_fwd == 0 and ex_fwd == 0 and ar_fwd >= 1, (ag_fwd, ar_fwd, ex_fwd)

    # 2. Multi-group blockwise_fp8_kernel_gradient with uneven group counts [1, 3] across Explicit fsdp=2:
    #    group 1 spans both shards; owner partitioning keeps all blocks local (0 exchanges, >=1 all-reduce).
    lhs_t = jnp.asarray(rng.normal(size=(128, 512)) * 0.2, jnp.float8_e4m3fn)
    rhs_t = jnp.asarray(rng.normal(size=(128, 512)) * 0.2, jnp.float8_e4m3fn)
    gblocks = jnp.asarray([1, 3], jnp.int32)
    grs = jnp.asarray(rng.uniform(0.5, 1.5, size=(4, 128)), jnp.float32)
    gcs = jnp.asarray(rng.uniform(0.5, 1.5, size=(4, 128)), jnp.float32)
    grad_fn = functools.partial(gemm.blockwise_fp8_kernel_gradient, out_dtype=jnp.float32)
    with generation.chosen(blockwise_fp8="xla"):
        ref_mg = grad_fn(lhs_t, rhs_t, gblocks, grs, gcs)
    mg_specs = ((lhs_t, P(None, "fsdp")), (rhs_t, P(None, "fsdp")), (gblocks, P()),
                (grs, P("fsdp", None)), (gcs, P("fsdp", None)))
    with jax.set_mesh(mesh_f), generation.chosen(blockwise_fp8="xla"):
        got_mg = jax.jit(grad_fn)(
            *(jax.device_put(val, NamedSharding(mesh_f, spec)) for val, spec in mg_specs))
    assert_rows_near(np.asarray(jax.device_get(got_mg), np.float64).reshape(-1, 128),
                     np.asarray(ref_mg, np.float64).reshape(-1, 128),
                     "multi-group uneven Explicit kernel gradient", scaled=1e-4)
    ag_mg, ar_mg, ex_mg = sm103_collectives(spec_f, 2, grad_fn, mg_specs)
    assert ag_mg == 0 and ex_mg == 0 and ar_mg >= 1, (ag_mg, ar_mg, ex_mg)

    # 3. Partial-subset 6-block contraction over Explicit 2x2: 4 does not divide 6, so one 2-way axis stays
    #    shard-local (all-reduce present) and only the residual 2-way axis gathers.
    tok6 = jnp.asarray(rng.normal(size=(128, 768)) * 0.2, jnp.bfloat16)
    ker6 = jnp.asarray(rng.normal(size=(1, 768, 128)) * 0.2, jnp.bfloat16)
    rs6 = jnp.asarray(rng.uniform(0.5, 1.5, size=(6, 128)), jnp.float32)
    cs6 = jnp.asarray(rng.uniform(0.5, 1.5, size=(1, 6, 1)), jnp.float32)
    ref6 = xla_products.step_scaled(tok6, ker6, sizes, rs6, cs6)
    sub_specs = ((tok6, P(None, "fsdp")), (ker6, P(None, "tensor", None)), (sizes, P()),
                 (rs6, P("fsdp", None)), (cs6, P(None, "tensor", None)))
    with jax.set_mesh(mesh4):
        got6 = jax.jit(xla_products.step_scaled)(
            *(jax.device_put(val, NamedSharding(mesh4, spec)) for val, spec in sub_specs))
    assert_rows_near(np.asarray(jax.device_get(got6), np.float64), np.asarray(ref6, np.float64),
                     "partial-subset 6-block 2x2 step_scaled", scaled=1e-4)
    _ag6, ar6, _ex6 = sm103_collectives(spec4, 4, xla_products.step_scaled, sub_specs)
    assert ar6 >= 1, ar6

    # 4. Aligned unequal two-axis P(("fsdp", "tensor")) on 8x sm103 (fsdp=2, tensor=4, K=1024, 8 blocks):
    #    preserves typed axis order so zero payload exchange (no all-gather / all-to-all / permute) runs.
    pair = ("fsdp", "tensor")
    pair_specs = (
        (jax.ShapeDtypeStruct((128, 1024), jnp.bfloat16), P(None, pair)),
        (jax.ShapeDtypeStruct((1, 1024, 128), jnp.bfloat16), P(None, pair, None)),
        (jax.ShapeDtypeStruct((1,), jnp.int32), P()),
        (jax.ShapeDtypeStruct((8, 128), jnp.float32), P(pair, None)),
        (jax.ShapeDtypeStruct((1, 8, 1), jnp.float32), P(None, pair, None)),
    )
    ag8, ar8, ex8 = sm103_collectives(spec8, 8, xla_products.step_scaled, pair_specs)
    assert ag8 == 0 and ex8 == 0 and ar8 >= 1, (ag8, ar8, ex8)


