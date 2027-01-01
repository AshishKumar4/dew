"""Projections joined per call (`dew.nn.joined`): one GEMM in place of a
layer's own projection calls, where a generation's kernel row measured it
faster."""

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
