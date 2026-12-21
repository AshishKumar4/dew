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
            np.testing.assert_allclose(gated, apart, rtol=1e-6, atol=1e-6)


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
    from dew.nn.numerics import NUMERICS_PRESETS, projection_role

    numerics = next(each for each in NUMERICS_PRESETS.values()
                    if each.low_precision is not None and each.low_precision.recipe == recipe)
    layer = GatedDeltaNet(emb_features=128, num_k_heads=4, num_v_heads=16, head_k_dim=32, head_v_dim=32,
                          dtype=jnp.bfloat16)
    params = jax.tree.map(lambda leaf: leaf + 0.1 * jax.random.normal(jax.random.key(23), leaf.shape),
                          layer.init(jax.random.key(22), jnp.zeros((2, 32, 128), jnp.bfloat16)))
    draw = drawing(params, (2, 32, 128), jnp.bfloat16)

    def under(run):
        def recipe_run(*operands):
            with generation.run_precision(numerics), projection_role("mixer"):
                return run(*operands)
        return recipe_run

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


def _chained_step(layer, params, x, *contexts) -> list:
    """The launches a training step of `layer` over `x` (abstract: traced, run nowhere) binds under
    `contexts` that take their input gradient's products as one chained call (`gemm_route._one_launch`)."""
    from dew.nn.kernels import tuning

    with contextlib.ExitStack() as stack:
        for context in contexts:
            stack.enter_context(context)
        launches = stack.enter_context(tuning.seen())
        jax.eval_shape(_training_step(layer), params, x)
    return [observed.arguments for observed in launches if observed.arguments.arguments.get("chained")]


def test_a_named_side_by_side_product_launches_where_legal_and_refuses_by_name_where_not():
    """An attention layer of 256 bf16 rows (no receipt timed its geometry) with `qkv` named `joined`, nothing
    else named: on an assumed H100 its query, key and value run side by side and their training step binds
    the chained input gradient, the template's launches legal there, where the measured route's unmeasured
    default took them apart (base review 760be77fe F2); on an assumed A100, whose rings take no matrices side
    by side, the named choice is refused by name (`KernelRefused`)."""
    from dew.nn.kernels.selection import KernelRefused

    layer = _attention(bias=False)
    x = jax.ShapeDtypeStruct((4, 64, 256), jnp.bfloat16)
    params = jax.eval_shape(layer.init, jax.random.key(0), x)

    def under(name):
        return generation.assumed(name), generation.chosen(attention="xla", qkv="joined")

    assert _qkv_routes(layer, params, x, *under("sm90"))[:1] == ["joined"]
    assert _chained_step(layer, params, x, *under("sm90"))
    with pytest.raises(KernelRefused):
        _qkv_routes(layer, params, x, *under("sm80"))


def test_a_named_side_by_side_product_keeps_its_callers_grouped_choice_and_refuses_one_it_cannot_run():
    """`qkv` named `joined` beside `grouped_matmul` named: the template's own (`mosaic`) runs side by side;
    another (`xla`) is refused by name (`KernelRefused`, code `grouped`), where the side-by-side product
    replaced the caller's named grouped choice with the template's in its probe and its execution (head
    review of 0099a4701 F1). Named nothing, the template's is the side-by-side product's own."""
    from dew.nn.kernels.selection import KernelRefused

    layer = _attention(bias=False)
    x = jax.ShapeDtypeStruct((4, 64, 256), jnp.bfloat16)
    params = jax.eval_shape(layer.init, jax.random.key(0), x)

    def under(**grouped):
        return generation.assumed("sm90"), generation.chosen(attention="xla", qkv="joined", **grouped)

    assert _qkv_routes(layer, params, x, *under(grouped_matmul="mosaic"))[:1] == ["joined"]
    with pytest.raises(KernelRefused) as refused:
        _qkv_routes(layer, params, x, *under(grouped_matmul="xla"))
    assert refused.value.first.code == "grouped", refused.value.first


def _llama_8b() -> CausalSelfAttention:
    """An attention layer at Llama-3.1-8B's projections: 4,096 features, 32 query heads over 8 key heads of
    128, bf16, no query or key norm (Llama's)."""
    return CausalSelfAttention(MixerContext(emb_features=4096, num_heads=32, num_kv_heads=8, head_dim=128,
                                            max_seq_len=4096, qk_norm=False, dtype=jnp.bfloat16))


def _watched_layer():
    """`_attention`'s layer, its abstract input and parameters, and the contexts its watch cells trace under,
    made afresh at each call (a context is entered once): an assumed H100, the GEMM template named."""
    layer = _attention(bias=False)
    x = jax.ShapeDtypeStruct((2, 64, 256), jnp.bfloat16)
    params = jax.eval_shape(layer.init, jax.random.key(0), x)
    return layer, x, params, lambda: (generation.assumed("sm90"),
                                      generation.chosen(grouped_matmul="mosaic", attention="xla"))


@pytest.mark.parametrize("bias", [False, True])
def test_an_attention_layers_query_key_and_value_side_by_side_are_as_exact_as_apart_from_float64(bias):
    """A bf16 attention layer whose query, key and value projections run side by side (`qkv` joined, the GEMM
    template named and interpreted on an assumed H100, so a launch takes them: one product of unequal widths
    beside, `joined.beside_dense`, its input gradient chained) computes its output and the gradients of its
    input and every parameter within tests/reference_error.py's rule of the layer's with them apart, on par
    from float64 over drawn inputs (check 1), its drawn biases each added to its own projection; the joined
    arm binds the side-by-side launch (head review of b68fc2382: at this geometry, no template named, both
    arms ran apart)."""
    from dew.nn.kernels import tuning

    layer = _attention(bias)
    params = jax.tree.map(lambda leaf: leaf + 0.1 * jax.random.normal(jax.random.key(6), leaf.shape),
                          layer.init(jax.random.key(4), jnp.zeros((2, 64, 256), jnp.bfloat16)))
    with (generation.assumed("sm90", interpreted=True),
          generation.chosen(attention="xla", grouped_matmul="mosaic"), tuning.seen() as launches):
        wide = layer.clone(ctx=dataclasses.replace(layer.ctx, dtype=jnp.float64))
        draw = drawing(params, (2, 64, 256), jnp.bfloat16)
        assert_joined_as_exact("qkv", with_gradients(layer.apply), draw, with_gradients(wide.apply),
                               "query, key and value side by side", seeds=JOINED_SEEDS["qkv", bias])
    assert any(observed.arguments.arguments.get("beside") for observed in launches), launches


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

    assert step() == ({"joined"}, True, set())
    assert step(("gate_up", "apart")) == ({"apart"}, False, set())


class _ConcatenatedPair(nn.Module):
    """Two bf16 projections of one input as a hyper-connection's down and inject are
    (`dew.nn.hyper_connections`: `float32_dot_general`, no bias), concatenated where `joined` and the
    join holds (`joined.concatenated_dense`), else each its own call."""

    joined: bool = True
    dtype: jnp.dtype = jnp.bfloat16
    widths: tuple[int, int] = (128, 128)
    beside: bool = False

    @nn.compact
    def __call__(self, x):
        from dew.nn.joined import concatenated_dense, concatenates, side_by_side
        from dew.nn.precision import float32_dot_general

        down, inject = (Dense(width, use_bias=False, dtype=self.dtype, dot_general=float32_dot_general,
                              name=name)
                        for name, width in zip(("down", "inject"), self.widths, strict=True))
        if self.joined and concatenates((down, inject), x):
            if self.beside:
                plan = side_by_side((down, inject), x)
                assert plan is not None
                return plan()
            return concatenated_dense(x, (down, inject))
        return down(x), inject(x)


@pytest.mark.parametrize(("widths", "beside"), [((128, 128), True), ((320, 4), True), ((320, 4), False)])
def test_projections_a_concatenation_joins_run_side_by_side_each_its_own_output(widths, beside):
    """Projections `joined.concatenated_dense` joins (a hyper-connection's down and inject: a Qwen4-Exp
    site's low rank 320 and its four streams' inject, neither whole column tiles) side by side, interpreted
    on an assumed H100 with the template named, are one launch over both kernels' columns, each its own
    output, its columns past its width the launch's padding alone (`joined.beside_dense`: no matrix of them
    concatenated, padded and its output sliced again at every step, row 17769), computing their outputs and
    the gradients of their input and kernels within tests/reference_error.py's rule of their own calls, on
    par from float64 (check 1)."""
    from dew.nn.kernels import tuning

    shape = (2, 64, 256)
    pair = functools.partial(_ConcatenatedPair, widths=widths)
    params = jax.tree.map(lambda leaf: leaf + 0.1 * jax.random.normal(jax.random.key(8), leaf.shape),
                          pair().init(jax.random.key(7), jnp.zeros(shape, jnp.bfloat16)))
    wide = with_gradients(pair(joined=False, dtype=jnp.float64).apply)

    def truth(*operands):
        # The float64 truth through XLA's products, which a float64 product runs on.
        with generation.chosen(grouped_matmul="xla"), generation.routes(alone=True):
            return wide(*operands)

    with (generation.assumed("sm90", interpreted=True), generation.chosen(grouped_matmul="mosaic"),
          tuning.seen() as launches):
        def draw(seed):
            # Its input, and a cotangent of each projection's output.
            keys = jax.random.split(jax.random.key(seed), 3)
            x, *cotangents = (jax.random.normal(key, (*shape[:-1], width)).astype(jnp.bfloat16)
                              for key, width in zip(keys, (shape[-1], *widths), strict=True))
            return params, x, tuple(cotangents)

        assert_as_exact(with_gradients(pair(beside=beside).apply), with_gradients(pair(joined=False).apply),
                        draw, "a concatenated pair", seeds=8, truth_fn=truth)
    forwards = [args for each in launches if "kernel" in (args := each.arguments.arguments)
                and not args.get("trans_rhs")]
    assert any(bool(args.get("beside")) == beside and args["kernel"].shape[-1] == (
        widths[0] if beside else sum(widths)) for args in forwards), forwards


@pytest.mark.parametrize(("rows", "widths", "beside"), [
    (8192, (320, 4), False), (32768, (320, 4), False), (32768, (256, 128), True)])
def test_a_b300s_concatenation_joins_side_by_side_where_it_prices_no_slower(rows, widths, beside):
    """A gated residual site's projections of rows of 8,192 on a compile-only B300
    (`joined.concatenated_dense`: a site's 320-wide rank beside its 4-wide inject, and two whole-tile
    widths), lowered and compiled end to end with gradients: side by side where `gemm_route.beside_pays`
    prices no slower (whole tiles), else an unpadded dot for the joined width (`(320, 4)`), with one
    shared forward, one shared input gradient and one shared kernel gradient,
    split outputs of the declared shapes, and zero register spills (rows 17769, 17970, 17978)."""
    from kernel_compile import compiling_for

    from dew.nn.kernels import grouped_matmul, tuning
    from dew.nn.kernels.generation import compile_only_gpus
    from dew.nn.kernels.lowered import kernel_calls, read_operations, typed
    from dew.nn.kernels.templates import assembled, refusals

    pair = _ConcatenatedPair(widths=widths)
    x = jax.ShapeDtypeStruct((1, rows, 8192), jnp.bfloat16)
    params = jax.eval_shape(pair.init, jax.random.key(0), x)
    cotangents = tuple(jax.ShapeDtypeStruct((1, rows, width), jnp.bfloat16) for width in widths)
    b300 = jax.sharding.Mesh(compile_only_gpus("sm103", 1), ("data",))
    with compiling_for("sm103", b300), refusals.scope(), tuning.seen() as launches:
        traced = jax.jit(with_gradients(pair.apply)).trace(params, x, cotangents)
        lowered = traced.lower()
        executable = lowered.compile()
    assert not refusals.misses()
    outputs, _, _ = traced.out_info
    assert tuple(out.shape for out in outputs) == ((1, rows, widths[0]), (1, rows, widths[1]))
    if not beside:
        # The local dot wins for the unaligned width. Each contraction must
        # still see both sets of columns together at their actual extent.
        def shapes(op):
            if op.name == "stablehlo.dot_general":
                return typed(op.operands), typed(op.results)
            return None

        tokens = (x.shape, "bf16")
        bank = ((x.shape[-1], sum(widths)), "bf16")
        joined = ((1, rows, sum(widths)), "bf16")
        gradient = ((sum(widths), x.shape[-1]), "bf16")
        dots = read_operations(lowered, shapes)
        assert len(dots) == 3 and set(dots) == {
            ((tokens, bank), (joined,)), ((joined, tokens), (gradient,)), ((joined, bank), (tokens,))}
        assert not kernel_calls(lowered, unrun=True)
        return
    forwards = [obs for obs in launches
                if isinstance(obs.op, grouped_matmul.MosaicGmm) and not obs.arguments.arguments["trans_rhs"]]
    input_grads = [obs for obs in launches
                   if isinstance(obs.op, grouped_matmul.MosaicGmm) and obs.arguments.arguments["trans_rhs"]]
    assert len(forwards) == 1, [type(obs.op).__name__ for obs in launches]
    assert len(input_grads) == 1, [type(obs.op).__name__ for obs in launches]
    fwd_args = forwards[0].arguments.arguments
    fwd_beside = fwd_args.get("beside") or ()
    assert bool(fwd_beside) is beside, (widths, beside, fwd_beside)
    fwd_width = fwd_args["kernel"].shape[-1] + sum(each.shape[-1] for each in fwd_beside)
    assert fwd_width == sum(widths), (fwd_width, widths, fwd_beside)
    calls = [call.name.split("__")[0] for call in kernel_calls(lowered, unrun=True)]
    assert calls.count("dew_gmm") == 2 and calls.count("dew_tgmm") == 1, calls
    binaries = assembled.binaries(executable)
    assert binaries and not any(binary.spills or binary.frame for binary in binaries), binaries


def test_a_gated_mlps_gate_and_up_side_by_side_are_as_exact_as_apart_from_float64():
    """A bf16 gated MLP whose gate and up run side by side (`gate_up` joined, the GEMM template named and
    interpreted on an assumed H100: one launch over both kernels' columns, `joined.beside_dense`, its input
    gradient chained in one accumulator) computes its output and the gradients of its input and every
    parameter within tests/reference_error.py's rule of the MLP's with them apart, on par from float64 over
    drawn inputs (check 1); the joined arm binds the side-by-side launch."""
    from dew.nn.kernels import tuning

    layer = _gated_mlp()
    params = jax.tree.map(lambda leaf: leaf + 0.1 * jax.random.normal(jax.random.key(6), leaf.shape),
                          layer.init(jax.random.key(4), jnp.zeros((2, 64, 256), jnp.bfloat16)))
    with (generation.assumed("sm90", interpreted=True),
          generation.chosen(gated_mlp="apart", grouped_matmul="mosaic", swiglu="xla"),
          tuning.seen() as launches):
        draw = drawing(params, (2, 64, 256), jnp.bfloat16)
        assert_joined_as_exact("gate_up", with_gradients(layer.apply), draw,
                               with_gradients(layer.clone(dtype=jnp.float64).apply),
                               "a gated MLP's gate and up side by side",
                               seeds=JOINED_SEEDS["gate_up", jnp.bfloat16, False])
    assert any(observed.arguments.arguments.get("beside") for observed in launches), launches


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


def test_an_attention_layers_training_step_takes_its_input_gradient_chained():
    """A bf16 attention layer's training step traced on an assumed H100 with the GEMM template named, the
    `qkv` selector's own pick: its query, key and value run side by side (the route `joined`) and their input
    gradient is one chained launch (`_chained_step`); with the projections named apart, none is. The chained
    launch's numerics are tests/test_gemm_paired.py's (check 1), the side-by-side layer's the test above."""
    layer, x, params, under = _watched_layer()
    assert _qkv_routes(layer, params, x, *under())[:1] == ["joined"]
    assert _chained_step(layer, params, x, *under())
    assert not _chained_step(layer, params, x, *under(), generation.chosen(qkv="apart"))


def _qwen_4b() -> CausalSelfAttention:
    """Qwen3.5-4B's attention layer: 2,560 features, 16 query heads over 4 key heads of 256, its query
    doubled by its output gate, bf16."""
    return CausalSelfAttention(MixerContext(emb_features=2560, num_heads=16, num_kv_heads=4, head_dim=256,
                                            max_seq_len=4096, output_gate=True, dtype=jnp.bfloat16))


@pytest.mark.parametrize(("built", "rows", "choice"), [
    (_llama_8b, (3, 4096), "joined"), (_llama_8b, (3, 4096), "apart"),
    (_qwen_4b, (4, 3072), "joined"), (_qwen_4b, (1, 2048), "apart")],
    ids=["8b-joined", "8b-apart", "4b-joined", "4b-apart"])
def test_a_layers_query_key_and_value_take_the_named_qkv_choice(built, rows, choice):
    """An attention layer at Llama-3.1-8B's projections (`_llama_8b`) or Qwen3.5-4B's (`_qwen_4b`), its
    training step traced on an assumed H100 with `qkv` and the GEMM template named: `joined` runs side by
    side and binds its input gradient as one chained launch, `apart` runs each projection on its own and
    binds no chained launch (row 9769)."""
    layer = built()
    x = jax.ShapeDtypeStruct((*rows, layer.ctx.emb_features), jnp.bfloat16)
    params = jax.eval_shape(layer.init, jax.random.key(0), x)

    def under():
        return (generation.assumed("sm90"),
                generation.chosen(attention="xla", grouped_matmul="mosaic", qkv=choice))

    assert _qkv_routes(layer, params, x, *under())[:1] == [choice]
    assert bool(_chained_step(layer, params, x, *under())) is (choice == "joined")


def test_projections_no_launch_takes_side_by_side_run_apart_where_the_template_is_named():
    """On an assumed A100 with the GEMM template named, whose cp.async rings take no matrices side by side:
    the attention layer's query, key and value run apart, each its own call, and the layer traces, where the
    side-by-side call refused the named kernel (head review of 4ddd0d7ea F1)."""
    layer = _attention(bias=False)
    x = jax.ShapeDtypeStruct((2, 64, 256), jnp.bfloat16)
    params = jax.eval_shape(layer.init, jax.random.key(0), x)
    assert set(_qkv_routes(layer, params, x, generation.assumed("sm80"),
                           generation.chosen(grouped_matmul="mosaic", attention="xla"))) == {"apart"}


@pytest.mark.parametrize("axis", ["data", "fsdp"])
def test_projections_side_by_side_on_a_mesh_splitting_their_rows_take_each_devices_rows(axis):
    """An attention layer's training step on an abstract mesh of two H100s splitting its 4 x 64 rows
    (`generation.gpu_mesh`), its parameters placed by a layout, the GEMM template named: its query, key and
    value run side by side on each device's 128 rows (`shard_placement`), their input gradient one chained
    launch over those rows, the kernels gathered whole there under fsdp (an all-gather in the step), where
    the call over every device's rows refused the named kernel's placement (head review of 4ddd0d7ea F2,
    b68fc2382: a concrete CUDA topology, and replicated parameters, checked no rows or collectives)."""
    from jax.sharding import Mesh

    from dew.distributed.placement import Layout
    from dew.mesh import DEFAULT_RULES
    from dew.nn.kernels import tuning
    from dew.nn.sharding import boxed, boxed_axes, placing

    mesh = generation.gpu_mesh(Mesh(np.array(jax.devices()[:2]), (axis,)), "sm90")
    layer = _attention(bias=False)
    x = jax.ShapeDtypeStruct((4, 64, 256), jnp.bfloat16)
    drawn = jax.eval_shape(layer.init, jax.random.key(0), x)
    params = nn.unbox(drawn)
    # The layout and the axes the layer's parameters declare, as a trainer traces its step under both
    # (`dew.nn.sharding.tracing`): a weight read by axes it declares is gathered where the layout places it.
    contexts = (jax.sharding.use_abstract_mesh(mesh), nn.logical_axis_rules(DEFAULT_RULES),
                boxed(boxed_axes(drawn)), placing(Layout(min_shard=1)), generation.assumed("sm90"),
                generation.chosen(grouped_matmul="mosaic", attention="xla"))
    with contextlib.ExitStack() as stack:
        for context in contexts:
            stack.enter_context(context)
        launches = stack.enter_context(tuning.seen())
        routes = stack.enter_context(generation.routes())
        graph = jax.make_jaxpr(_training_step(layer))(params, x)
    assert [route.kernel for route in routes if route.choice == "qkv"][:1] == ["joined"]
    chained = [observed.arguments for observed in launches if observed.arguments.arguments.get("chained")]
    assert chained and {bound.arguments["tokens"].shape[0] for bound in chained} == {2 * 64}, chained
    gathered = any(equation.primitive.name == "all_gather" for equation in equations(graph))
    assert gathered == (axis == "fsdp"), axis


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
        assert _qkv_routes(layer, params, x, *under, apply=mapped)[:1] == ["joined"], varying


def test_projections_that_cast_their_input_run_apart():
    """An fp16 attention layer applied to fp32 rows on an assumed H100, the GEMM template named: each
    projection's call casts the rows to fp16, its input cotangent widened back to fp32 before the three sum,
    which one product's fp16 sum would not keep (base review b68fc2382 F1: 40,000 and 30,000 summed to
    fp16's infinity, 70,000 apart), so they run apart; fp16 rows join."""
    layer = _attention(bias=False, dtype=jnp.float16)
    for rows, kernel in ((jnp.float32, "apart"), (jnp.float16, "joined")):
        x = jax.ShapeDtypeStruct((2, 64, 256), rows)
        params = jax.eval_shape(layer.init, jax.random.key(0), x)
        under = (generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic", attention="xla"))
        assert _qkv_routes(layer, params, x, *under)[:1] == [kernel], rows


def test_a_flax_interceptor_of_a_projection_keeps_its_own_call():
    """A bf16 attention layer traced as an assumed H100 runs it, the GEMM template named and interpreted,
    under a Flax method interceptor that zeros `v_proj`'s output (`nn.intercept_methods`): its query, key
    and value run apart, each through its own call, so the interceptor sees the value projection and the
    layer's output is the one with them named apart, where the joined layer bypassed the call (base review
    760be77fe F1)."""
    layer = _attention(bias=False)
    x = jax.random.normal(jax.random.key(1), (2, 64, 256)).astype(jnp.bfloat16)
    params = layer.init(jax.random.key(0), x)

    def zero_value(next_fun, args, kwargs, context):
        out = next_fun(*args, **kwargs)
        return jnp.zeros_like(out) if context.module.name == "v_proj" else out

    def applied(*named):
        with (generation.assumed("sm90", interpreted=True),
              generation.chosen(grouped_matmul="mosaic", attention="xla", **dict(named)),
              generation.routes() as routes, nn.intercept_methods(zero_value)):
            out = layer.apply(params, x)
        return out, [route.kernel for route in routes if route.choice == "qkv"]

    intercepted, kernels = applied()
    apart, _ = applied(("qkv", "apart"))
    assert set(kernels) == {"apart"}, kernels
    np.testing.assert_array_equal(np.asarray(intercepted, np.float32), np.asarray(apart, np.float32))


@pytest.mark.parametrize("reader", ["watched", "captured"])
def test_a_projection_whose_output_a_reader_takes_keeps_its_own_call(reader):
    """An attention layer whose key projection's output a reader takes, a log watching it
    (`inspection.watching`, head review of 4ddd0d7ea F5) or Flax capturing each module's output
    (`capture_intermediates`, head review of f7c7072aa F8): its query, key and value run apart, each its own
    call, and the reader holds the key projection's output; unread they run side by side."""
    from dew.nn.inspection import INSPECTED, watching

    layer, x, params, under = _watched_layer()
    assert _qkv_routes(layer, params, x, *under())[:1] == ["joined"]
    collection = INSPECTED if reader == "watched" else "intermediates"

    def watches():
        # A context is entered once: a fresh watch each time it is entered.
        return (watching(("k_proj",)),) if reader == "watched" else ()

    def read(params, x):
        return layer.apply(params, x, mutable=[collection], capture_intermediates=reader == "captured")

    assert set(_qkv_routes(layer, params, x, *under(), *watches(), apply=read)) == {"apart"}
    with contextlib.ExitStack() as stack:
        for context in (*under(), *watches()):
            stack.enter_context(context)
        _, held = jax.eval_shape(read, params, x)
    assert "k_proj" in held[collection], held[collection].keys()


def test_a_tree_missing_a_projections_bias_is_refused_as_its_own_call_refuses_it():
    """A biased attention layer's variables without the key projection's bias, traced as an assumed H100
    runs it with the GEMM template named: its key projection's own call reports the missing parameter,
    where reading the leaves side by side left the bias out (head review of 4ddd0d7ea F4)."""
    from flax.errors import ScopeParamNotFoundError

    layer = _attention(bias=True)
    x = jax.ShapeDtypeStruct((2, 64, 256), jnp.bfloat16)
    params = jax.eval_shape(layer.init, jax.random.key(0), x)
    del params["params"]["k_proj"]["bias"]
    with (generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic", attention="xla"),
          pytest.raises(ScopeParamNotFoundError)):
        jax.eval_shape(layer.apply, params, x)
