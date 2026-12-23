"""`dew.nn.numerics.FP8` (DeepSeek-V3's blockwise), `MXFP8`, `NVFP4` (rows 2513 and 6658): a recipe
on the projections whose role it takes, the rest in the run's dtypes."""

import contextlib
import dataclasses
import functools
import itertools

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from low_precision_support import split_and_alone
from model_support import float64_twin
from reference_error import (
    as_given,
    assert_as_exact,
    assert_fp32_reduction_bound,
    equations,
    widened,
    with_gradients,
)

from dew import _cache
from dew.distributed.placement import MeshSpec
from dew.nn import gpt_oss, moe
from dew.nn.activations import gated_product, ungated_activation
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.dense import NVFP4_AMAX, NVFP4_HISTORY, Dense, DenseGeneral, rolled
from dew.nn.derivative_kinds import Surrogate
from dew.nn.kernels import generation, low_rank, projections
from dew.nn.mlp import GatedMLP
from dew.nn.numerics import (
    DTYPE_PRESETS,
    FP8,
    NUMERICS_PRESETS,
    NVFP4,
    PROJECTION_ROLES,
    LowPrecision,
    Numerics,
    RecipeRefused,
    numerics_of,
    projection_role,
)
from dew.nn.residuals import Residual, recomputing

VOCAB, WIDTH = 256, 128
SEEDS = 64
"""Training step draws, sized by `seeds_for`."""
PROJECTION_SEEDS = 8
"""A recipe's projection's check-1 seeds against its fake-quantized reference, each recipe's MLP and experts
sized by `seeds_for` on armada (DEW_CHECK1_QUALIFY at f96c2935a6, where they declared `SEEDS`)."""
RECIPE_NUMERICS = {numerics.low_precision.recipe: numerics for numerics in NUMERICS_PRESETS.values()
                   if numerics.low_precision is not None}
"""Each low-precision recipe's run numerics, as the presets name them (`numerics.NUMERICS_PRESETS`)."""


def mixed(dtype=jnp.bfloat16) -> CausalTransformer:
    """Two layers 128 wide, each width a whole number of the recipe's 128-wide blocks: a dense one, then a
    mixture of four experts with a gated shared expert (Qwen2-MoE's), and an untied head."""
    return CausalTransformer(
        vocab_size=VOCAB, emb_features=WIDTH, num_layers=2, num_heads=2, num_kv_heads=2, head_dim=64,
        mlp_features=2 * WIDTH, max_seq_len=64, dtype=dtype, tie_embeddings=False,
        mixture={"experts": 4, "top_k": 2, "expert_features": WIDTH, "layers": (1,),
                 "shared_features": WIDTH, "shared_gate": True})



def _float64_truth(reference):
    """A check's float64 truth: `reference(jnp.float64)` of the draw widened, as given (`as_given`)."""
    @as_given
    def truth(*drawn):
        with jax.enable_x64(new_val=True):
            return reference(jnp.float64)(*widened(drawn))
    return truth

def test_the_fp8_preset_names_the_recipe_and_keeps_the_runs_dtypes():
    """`--precision fp8` names DeepSeek-V3's recipe over bf16-mixed: the mixers', feed-forwards' and
    experts' projections in blockwise FP8, and a recipe naming a role no projection plays is refused."""
    assert numerics_of("fp8") == FP8 == Numerics("bf16-mixed", low_precision=LowPrecision())
    assert FP8.low_precision is not None and FP8.low_precision.roles == ("mixer", "mlp", "experts")
    with pytest.raises(ValueError):
        LowPrecision(roles=("mixer", "norm"))
    unknown = Numerics(low_precision=LowPrecision(recipe="fp6"))
    with pytest.raises(ValueError), generation.run_precision(unknown):
        pass


def test_a_models_projections_take_the_recipe_or_are_refused_for_their_role_alone():
    """`generation.routes`: `kept_role` refuses the shared expert's gate; the router (fp32 einsum scores)
    and the untied head (fp32 result kept) reach no recipe product (Train 1223's review F3). Each projection
    is counted apart: a join takes one recipe product of several (`test_joined`)."""
    model = mixed()
    tokens = jnp.asarray(np.random.default_rng(0).integers(0, VOCAB, (2, 64)), jnp.int32)
    params = jax.eval_shape(model.init, jax.random.key(0), tokens)
    with (generation.run_precision(FP8), generation.chosen(qkv="apart", gate_up="apart"),
          generation.routes() as found):
        jax.eval_shape(model.apply, params, tokens)
    recipe = [route for route in found if route.choice == "blockwise_fp8"]
    taken = [route for route in recipe if route.kernel != "unquantized"]
    refused = [route.refusal.code for route in recipe if route.kernel == "unquantized" and route.refusal]
    # Each layer's query, key, value and output; the dense layer's and the shared expert's gate, up and down;
    # the experts' gate and up as one product (`projections.recipe_joined`) and their down; the shared
    # expert's gate the one its role keeps. No router's, no head's.
    assert len(taken) == model.num_layers * 4 + 3 + 3 + 2 and refused == ["kept_role"], recipe


def test_a_projection_of_a_role_the_recipe_keeps_is_the_runs_own_product():
    """`projection_role`: a role the recipe doesn't name (the router's) is refused as `kept_role`, leaving
    the run's own product bitwise; which roles a model's projections take is the model test's."""
    layer = Dense(WIDTH, use_bias=False, dtype=jnp.bfloat16)
    x = jnp.asarray(np.random.default_rng(3).normal(size=(4, WIDTH)), jnp.bfloat16)
    params = layer.init(jax.random.key(0), x)
    with generation.run_precision(FP8), projection_role("router"), generation.routes() as found:
        out = layer.apply(params, x)
    with generation.run_precision(Numerics("bf16-mixed")):
        own = layer.apply(params, x)
    [route] = [route for route in found if route.choice == "blockwise_fp8"]
    assert route.refusal is not None and route.refusal.code == "kept_role", route
    np.testing.assert_array_equal(np.asarray(out), np.asarray(own))


def test_a_biased_projection_whose_bias_joins_its_launch_reports_the_recipe_it_is_not():
    """`projections.bias_hook`: the bias joins the launch's epilogue past the recipe,
    which still reports the route and its refusal as an unbiased projection's."""
    kept = () if FP8.low_precision is None else FP8.low_precision.roles
    refused = next(role for role in PROJECTION_ROLES if role not in kept)
    layer = Dense(256, dtype=jnp.bfloat16)
    x = jnp.asarray(np.random.default_rng(4).integers(-3, 4, size=(64, 256)), jnp.bfloat16)
    params = layer.init(jax.random.key(0), x)
    with (generation.assumed("sm90", interpreted=True), generation.chosen(grouped_matmul="mosaic"),
          generation.run_precision(FP8), projection_role(refused), generation.routes() as found):
        out = layer.apply(params, x)
    with generation.run_precision(Numerics("bf16-mixed")):
        own = layer.apply(params, x)
    [route] = [route for route in found if route.choice == "blockwise_fp8"]
    assert route.kernel == "unquantized" and route.refusal is not None and route.refusal.code == "kept_role"
    np.testing.assert_array_equal(np.asarray(out), np.asarray(own))


def test_a_grouped_output_projection_takes_the_recipe_group_by_group():
    """`DenseGeneral` as DeepSeek V4's grouped `o_a_proj`: the same FP8 products summed in fp32 by two
    programs, hence within two fp32 reductions' bound of each other."""
    layer = DenseGeneral(WIDTH, batch_dims=(0,), axis=-1, use_bias=False, dtype=jnp.float32)
    # [groups, ..., in], as V4's grouped output moves its groups first (`_output`).
    x = jnp.asarray(np.random.default_rng(1).normal(size=(3, 2, 5, WIDTH)), jnp.float32)
    params = layer.init(jax.random.key(0), x)
    with generation.run_precision(FP8), projection_role("mixer"), generation.routes() as found:
        out = layer.apply(params, x)
    assert [route.kernel != "unquantized" for route in found if route.choice == "blockwise_fp8"] == [True]
    kernel = params["params"]["kernel"]
    # The recipe's operands, dequantized: E4M3 codes times power-of-two scales, whose products are exact.
    block_codes, block_scales = projections.blocks_quantized(kernel)
    matrices = np.asarray(block_codes, np.float64) * np.repeat(np.repeat(
        np.asarray(block_scales, np.float64), WIDTH, axis=1), WIDTH, axis=2)
    for group in range(x.shape[0]):
        rows = x[group].reshape(-1, WIDTH)
        with generation.run_precision(FP8), projection_role("mixer"):
            alone = projections.recipe_projection(rows, kernel[group], out_dtype=jnp.float32)
        row_codes, row_scales = projections.rows_quantized(rows)
        dequantized = np.asarray(row_codes, np.float64) * np.repeat(np.asarray(row_scales, np.float64), WIDTH,
                                                                    axis=-1)
        assert_fp32_reduction_bound(np.asarray(out[group]).reshape(-1, WIDTH), alone,
                                    np.abs(dequantized) @ np.abs(matrices[group]), WIDTH)


def test_a_retained_jitted_projection_traces_again_under_another_role():
    """`projection_role`, a context JAX keys its trace caches on: under the 'fp8' numerics an MLP's call
    takes the recipe and a router's keeps the run's dtypes."""
    layer = Dense(WIDTH, use_bias=False, dtype=jnp.float32)
    x = jnp.asarray(np.random.default_rng(2).normal(size=(4, WIDTH)), jnp.float32)
    params = layer.init(jax.random.key(0), x)
    retained = jax.jit(layer.apply)
    outputs = {}
    with generation.run_precision(FP8):
        for role in ("mlp", "router"):
            with projection_role(role):
                fresh = jax.jit(lambda params, x: layer.apply(params, x))
                outputs[role] = (np.asarray(retained(params, x)), np.asarray(fresh(params, x)))
    for role, (kept, own) in outputs.items():
        np.testing.assert_array_equal(kept, own, err_msg=role)
    assert not np.array_equal(outputs["mlp"][1], outputs["router"][1])


def test_a_projection_the_recipe_takes_under_a_product_wrapper_is_refused():
    """`RecipeRefused`: with an adapter's or a quantizer's interception holding the product, or LoRA's fused
    site (`low_rank.low_rank`, returning before the layer's own product), a projection the recipe takes would
    train unquantized, silently; one whose role it keeps runs."""
    layer = Dense(WIDTH, dtype=jnp.float32)
    x = jnp.ones((4, WIDTH), jnp.float32)
    params = layer.init(jax.random.key(0), x)
    kernel, a, b = jnp.ones((WIDTH, WIDTH)), jnp.ones((WIDTH, 4)), jnp.zeros((4, WIDTH))

    def intercepted():
        with _cache.INTERCEPTED(new_value=True):
            return layer.apply(params, x)

    for wrapped in (intercepted, lambda: low_rank.low_rank(x, kernel, a, b, 1.0, out_dtype=jnp.float32)):
        with generation.run_precision(FP8):
            with projection_role("mlp"), pytest.raises(RecipeRefused):
                wrapped()
            with projection_role("router"):
                wrapped()


def test_a_projection_the_recipe_leaves_runs_under_a_product_wrapper_as_without_the_recipe():
    """`projections.recipe_refusal`: the recipe leaves widths holding no whole 128-wide block, so it has
    none to refuse, the adapter's fused product included (row 6914)."""
    narrow = WIDTH - 32
    layer = Dense(narrow, dtype=jnp.float32)
    rng = np.random.default_rng(6914)
    x = jnp.asarray(rng.normal(size=(4, WIDTH)), jnp.float32)
    params = layer.init(jax.random.key(0), x)
    kernel, a, b = (jnp.asarray(rng.normal(size=shape), jnp.float32)
                    for shape in ((WIDTH, narrow), (WIDTH, 4), (4, narrow)))

    def ran():
        with _cache.INTERCEPTED(new_value=True):
            wrapped = layer.apply(params, x)
        return wrapped, low_rank.low_rank(x, kernel, a, b, 1.0, out_dtype=jnp.float32)

    with projection_role("mlp"):
        plain = ran()
        with generation.run_precision(FP8):
            recipes = ran()
    for name, without, under in zip(("wrapped", "adapted"), plain, recipes, strict=True):
        np.testing.assert_array_equal(np.asarray(under), np.asarray(without), err_msg=name)


@pytest.mark.parametrize(("roles", "width", "pairs"), [
    (("mixer", "mlp", "experts"), WIDTH - 32, True), (("mlp",), WIDTH, True),
    (("mixer", "mlp", "experts"), WIDTH, False)], ids=["no-whole-blocks", "a-role-it-keeps", "taken"])
def test_experts_the_recipe_leaves_take_their_gate_and_up_as_one_paired_product(roles, width, pairs):
    """`projections.recipe_refusal` (no whole 128-wide blocks, or a recipe keeping the experts' role)
    keeps `moe.paired_projections` as with no recipe, whatever the caller's role (row 6914)."""
    from dew.nn.moe import paired_projections

    rng = np.random.default_rng(6914)
    x = jnp.asarray(rng.normal(size=(6, WIDTH)), jnp.float32)
    gate, up = (jnp.asarray(rng.normal(size=(2, WIDTH, width)), jnp.float32) for _ in range(2))
    sizes = jnp.asarray([4, 2], jnp.int32)
    recipe = dataclasses.replace(FP8, low_precision=LowPrecision(roles=roles))

    def paired():
        with generation.routes() as routes:
            products = paired_projections(x, gate, up, sizes, None, "auto", None)
        return products, [(found.choice, found.kernel) for found in routes]

    with projection_role("mlp"):
        plain, plain_routes = paired()
        with generation.run_precision(recipe):
            recipes, recipe_routes = paired()
    if not pairs:
        # One recipe product of the gate's and the up's columns side by side (`projections.recipe_joined`):
        # its route a kernel of the recipe's choice, none unquantized, each output its projection's apart.
        from dew.nn.moe import expert_projection

        recipe_kernels = [kernel for choice, kernel in recipe_routes
                          if choice == projections.RECIPES["blockwise_fp8"].choice]
        assert len(recipe_kernels) == 1 and "unquantized" not in recipe_kernels, recipe_routes
        with projection_role("mlp"), generation.run_precision(recipe):
            apart = [expert_projection(x, matrix, sizes, None, "auto", None) for matrix in (gate, up)]
        for joined, each in zip(recipes, apart, strict=True):
            np.testing.assert_array_equal(np.asarray(joined), np.asarray(each))
        return
    assert recipe_routes == plain_routes
    for without, under in zip(plain, recipes, strict=True):
        np.testing.assert_array_equal(np.asarray(under), np.asarray(without))


def test_the_experts_kernel_gradient_keeps_the_master_dtype():
    """`expert_projection`'s contract: a bfloat16 rounding would make each entry's gradient of 257 256."""
    from dew.nn.moe import expert_projection

    rows = jnp.ones((257, WIDTH), jnp.bfloat16)
    stack = jnp.ones((1, WIDTH, WIDTH), jnp.float32)
    sizes = jnp.asarray([257], jnp.int32)

    def summed(stack):
        with generation.run_precision(FP8):
            projected = expert_projection(rows, stack, sizes, jnp.bfloat16, "auto", None)
            return jnp.sum(projected.astype(jnp.float32))

    gradient = jax.grad(summed)(stack)
    assert gradient.dtype == jnp.float32
    np.testing.assert_array_equal(np.asarray(gradient), np.full(stack.shape, 257.0, np.float32))


def laid_projection(dtype, recipe: str = "blockwise_fp8"):
    """`projections.recipe_projection` under `recipe`, each group's rows in whole 128-row blocks:
    `run(rows, matrices, sizes)`, a row past `sizes`' sum zero; block-scaled ones need concrete `sizes`."""
    import blockwise_matrix
    from mx_matrix import QUANTIZERS, recipe_truth

    def project(laid, matrices, group_blocks):
        if recipe == "blockwise_fp8":
            return blockwise_matrix.recipe_truth(group_blocks, wide=dtype)(laid, matrices)
        step = recipe_truth(np.asarray(group_blocks), wide=dtype, quantized=QUANTIZERS[recipe])
        return step(laid, matrices)

    def run(rows, matrices, sizes):
        count, groups = rows.shape[0], matrices.shape[0]
        sizes = jnp.asarray(sizes, jnp.int32) if recipe == "blockwise_fp8" else np.asarray(sizes)
        blocks = -(-sizes // 128)
        ends = jnp.cumsum(sizes)
        group = jnp.searchsorted(ends, jnp.arange(count), side="right")
        held = jnp.minimum(group, groups - 1)
        laid_rows = -(-(count + groups * 127) // 128) * 128
        place = jnp.where(group < groups, ((jnp.cumsum(blocks) - blocks) * 128)[held] + jnp.arange(count)
                          - (ends - sizes)[held], laid_rows)
        laid = jnp.zeros((laid_rows, rows.shape[1]), rows.dtype).at[place].set(rows, mode="drop")
        slack = laid_rows // 128 - blocks.sum()
        group_blocks = (blocks.at[-1].add(slack) if recipe == "blockwise_fp8"
                        else np.concatenate([blocks[:-1], blocks[-1:] + slack]))
        out = project(laid, matrices, group_blocks)
        return out.at[place].get(mode="fill", fill_value=0)

    return run


@pytest.mark.parametrize("recipe", RECIPE_NUMERICS)
def test_a_biased_layer_takes_the_recipes_product_and_rounds_once_after_its_bias(recipe):
    """`Dense` with its bias stored fp32: one rounding of product and bias, as torch's addmm.
    Not XLA's bf16 product, whose rounding is the recipe's quantization away from it."""
    layer = Dense(128, dtype=jnp.bfloat16, use_bias=True)

    def draw(seed):
        rng = np.random.default_rng(seed)
        return (jnp.asarray(rng.normal(size=(64, 128)), jnp.bfloat16),
                jnp.asarray(rng.normal(size=(128, 128)) / 8, jnp.float32),
                jnp.asarray(rng.normal(size=(128,)), jnp.float32))

    def biased(rows, kernel, bias):
        with generation.run_precision(RECIPE_NUMERICS[recipe]), projection_role("mlp"):
            return layer.apply({"params": {"kernel": kernel, "bias": bias}}, rows)

    def reference(dtype):
        recipes = laid_projection(dtype, recipe)

        def laid(rows, matrices):
            return recipes(rows, matrices, [64])

        def run(rows, kernel, bias):
            summed = laid(rows, kernel.astype(jnp.bfloat16)[None]) + bias.astype(dtype)
            return summed if dtype == jnp.float64 else summed.astype(jnp.bfloat16)
        return run

    assert_as_exact(jax.jit(biased), jax.jit(reference(jnp.float32)), draw, f"{recipe} biased layer",
                    seeds=SEEDS, truth_fn=_float64_truth(reference))


@pytest.mark.parametrize("recipe", RECIPE_NUMERICS)
def test_joined_projections_under_a_recipe_are_each_its_own(recipe):
    """`joined.side_by_side` for a `GatedMLP`'s gate and up, a 2^24 up beside unit gate weights: one recipe
    product of both, one NVFP4 tensor scale for both kernels rounded every gate code to zero;
    each one's own (`projections.joined_columns`, row 16536) leaves the one product the projections' apart,
    and under NVFP4, whose gradients are each one's own, every gradient too, one program's."""
    from dew.nn.joined import side_by_side
    from dew.nn.kernels.generation import Choice

    class Pair(nn.Module):
        @nn.compact
        def __call__(self, x):
            projections = [Dense(128, dtype=jnp.bfloat16, use_bias=False, name=name)
                           for name in ("gate", "up")]
            apart = jnp.stack([projection(x) for projection in projections], axis=-2)
            plan = side_by_side(projections, x, Choice.GATE_UP)
            return apart, apart if plan is None else jnp.stack(plan(), axis=-2)

    x = jnp.ones((128, 128), jnp.bfloat16)
    params = {"params": {"gate": {"kernel": jnp.ones((128, 128), jnp.float32)},
                         "up": {"kernel": jnp.full((128, 128), 2.0 ** 24, jnp.float32)}}}
    def gradients(params, x):
        # Each arm's gradient of one cotangent, its rows apart in sign and size.
        cotangent = jnp.linspace(-2.0, 3.0, 128 * 2 * 128, dtype=jnp.float32).reshape(128, 2, 128)
        return [jax.grad(lambda params, x, at=at: jnp.sum(Pair().apply(params, x)[at] * cotangent),
                         argnums=(0, 1))(params, x) for at in (0, 1)]

    with (generation.assumed("sm80"), generation.chosen(gate_up="joined"),
          generation.run_precision(RECIPE_NUMERICS[recipe]), projection_role("mlp")):
        apart, taken = jax.jit(Pair().apply)(params, x)
        held, joined = (jax.jit(gradients)(params, x) if projections.RECIPES[recipe].tensor_scaled
                        else (None, None))
    np.testing.assert_array_equal(np.asarray(taken, np.float32), np.asarray(apart, np.float32))
    np.testing.assert_array_equal(np.asarray(taken[:, 0], np.float32), 128.0)
    for apart_leaf, joined_leaf in zip(jax.tree.leaves(held), jax.tree.leaves(joined), strict=True):
        np.testing.assert_array_equal(np.asarray(joined_leaf, np.float32), np.asarray(apart_leaf, np.float32))


class _GateUp(nn.Module):
    """A gate and up 128 wide computing in `dtype` over one input: one product of them where `joined` asks
    and `joined.side_by_side` takes them, else each its own call."""

    dtype: jnp.dtype
    joined: bool

    @nn.compact
    def __call__(self, x):
        from dew.nn.joined import side_by_side
        from dew.nn.kernels.generation import Choice

        projections = [Dense(128, dtype=self.dtype, use_bias=False, name=name) for name in ("gate", "up")]
        plan = side_by_side(projections, x, Choice.GATE_UP) if self.joined else None
        return jnp.stack(plan() if plan is not None else [projection(x) for projection in projections],
                         axis=-2)


def test_projections_joined_over_a_narrowing_cast_sum_their_input_gradients_as_apart():
    """fp32 rows into a gate and up computing in fp16 under NVFP4, asked joined (`joined.side_by_side`): each
    call's input cotangent, 40,960 at every entry, is widened back to fp32 before they sum, 81,920, where
    one product of them would sum them in fp16, to its infinity; the joined arm's input gradient is the
    apart arm's, bit for bit, every entry finite."""
    x = jnp.full((128, 256), 0.25, jnp.float32)
    params = {"params": {name: {"kernel": jnp.full((256, 128), 320.0, jnp.float32)}
                         for name in ("gate", "up")}}
    with (generation.assumed("sm80"), generation.chosen(gate_up="joined"),
          generation.run_precision(RECIPE_NUMERICS["nvfp4"]), projection_role("mlp")):
        apart, joined = (jax.jit(jax.grad(lambda x, arm=arm: jnp.sum(
            jnp.asarray(_GateUp(jnp.float16, joined=arm).apply(params, x), jnp.float32))))(x)
            for arm in (False, True))
    np.testing.assert_array_equal(np.asarray(joined), np.asarray(apart))
    assert np.isfinite(np.asarray(apart)).all()


def test_projections_under_delayed_nvfp4_read_and_record_each_ones_history_joined_or_not():
    """Under delayed-scaling NVFP4 each projection quantizes its rows at its own amax history's scale and
    records their largest magnitude in it (row 12721), which one product of them reads none of: a gate and
    up asked joined (`joined.side_by_side`) compute and record what they do apart, bit for bit."""
    x = jnp.asarray(np.random.default_rng(16536).normal(size=(128, 128)), jnp.bfloat16)
    with (generation.assumed("sm80"), generation.chosen(gate_up="joined"),
          generation.run_precision(_delayed_nvfp4()), projection_role("mlp")):
        drawn = _GateUp(jnp.bfloat16, joined=False).init(jax.random.key(0), x)
        # Histories far above the rows' own largest magnitude, so their scale is not the rows' own.
        variables = {"params": drawn["params"],
                     NVFP4_HISTORY: jax.tree.map(lambda history: jnp.full_like(history, 64.0),
                                                 drawn[NVFP4_HISTORY])}
        (apart, apart_sown), (joined, joined_sown) = (
            jax.jit(functools.partial(_GateUp(jnp.bfloat16, joined=arm).apply, mutable=[NVFP4_AMAX]))(
                variables, x)
            for arm in (False, True))
    np.testing.assert_array_equal(np.asarray(joined, np.float32), np.asarray(apart, np.float32))
    jax.tree.map(np.testing.assert_array_equal, joined_sown, apart_sown)


@pytest.mark.parametrize("recipe", ["blockwise_fp8", "mxfp8"])
def test_projections_joined_under_a_recipe_on_their_last_axis_keep_each_ones_blocks(recipe):
    """`joined.joined_dense` stacking on the last axis (a delta net's gates) under a recipe that takes the
    projections: each one's columns side by side in the GEMM, not interleaved, so no block along the width
    holds columns of both (head review of c70688df1ac). One projection's 2^20 weights blocked beside the
    other's ones rounded the ones to zero in a blockwise FP8 weight block; its 2^20 cotangent beside the
    other's ones rounded those in an MXFP8 cotangent block, the input's gradient zero where the zero-weight
    projection's cotangent alone was large."""
    from dew.nn.joined import joined_dense, joins
    from dew.nn.kernels.generation import Choice

    width = projections.RECIPES[recipe].block

    class Gates(nn.Module):
        probe: bool = False

        @nn.compact
        def __call__(self, x):
            gates = [Dense(width, dtype=jnp.bfloat16, use_bias=False, name=name) for name in ("b", "a")]
            joined = joins(gates, Choice.DELTA_GATES, x)
            if self.probe:
                return joined
            apart = jnp.stack([gate(x) for gate in gates], axis=-1)
            return apart, joined_dense(x, gates, axis=-1) if joined else apart

    x = jnp.ones((128, 128), jnp.bfloat16)
    for large, cotangent in ((2.0 ** 20, (1.0, 1.0)), (0.0, (2.0 ** 20, 1.0))):
        params = {"params": {"b": {"kernel": jnp.full((128, width), large, jnp.float32)},
                             "a": {"kernel": jnp.ones((128, width), jnp.float32)}}}
        dy = jnp.broadcast_to(jnp.asarray(cotangent, jnp.bfloat16), (128, width, 2))
        with (generation.assumed("sm80"), generation.chosen(delta_gates="joined"),
              generation.run_precision(RECIPE_NUMERICS[recipe]), projection_role("mlp")):
            assert Gates(probe=True).apply(params, x)
            (apart, taken), pull = jax.vjp(functools.partial(Gates().apply, params), x)
            [d_apart], [d_taken] = pull((dy, jnp.zeros_like(dy))), pull((jnp.zeros_like(dy), dy))
        np.testing.assert_array_equal(np.asarray(taken, np.float32), np.asarray(apart, np.float32))
        np.testing.assert_array_equal(np.asarray(d_taken, np.float32), np.asarray(d_apart, np.float32))
        assert np.all(np.asarray(apart, np.float32)[..., 1] == 128.0)
        assert np.any(np.asarray(d_apart, np.float32))


@pytest.mark.parametrize("program", ["jitted", "op by op", "launched"])
def test_an_mxfp8_operand_of_zero_blocks_quantizes_to_its_values(program):
    """Padded blocks and non-square grouped matrices agree in both storage orders; one launch
    (`mx_quantize.launch`, interpreted) writes XLA's bytes in each, at NaN, infinities and subnormals too, its
    values alone in the source's layout (`decoded_launch`) the decoded codes', and a bound on the live rows
    (`live`) quantizes the rows past it as zeros, in the launch and in XLA's arithmetic alike."""
    from dew.nn.kernels import mx_quantize
    from dew.nn.kernels.formats import MxFp8

    x = np.zeros((2, 3, 64), np.float32)
    x[..., 32:] = np.linspace(-448, 448, 32) * np.exp2(np.arange(6).reshape(2, 3, 1) - 8)
    x[0, 1, 32:] *= 2.0 ** -130
    x[1, 2, 32:36] = np.nan, np.inf, -np.inf, 2.0 ** -140
    def quantized(x, *, transpose=False):
        if program == "launched":
            return MxFp8(*mx_quantize.launch(jnp.asarray(x), transpose=transpose, interpret=True)), None
        operand = MxFp8.quantized(x, transpose=transpose)
        return operand, operand.decoded()

    run = jax.jit(quantized, static_argnames="transpose")
    with generation.chosen(mx_quantize="xla"):  # XLA's bytes, apart from the launch under test
        expected, values = jax.jit(MxFp8.quantized)(x), jax.jit(lambda x: MxFp8.quantized(x).decoded())(x)
    for transpose, source in ((False, x), (True, x.swapaxes(-1, -2))):
        with jax.disable_jit(program == "op by op"):
            got, out = run(source, transpose=transpose)
        for a, b in ((got.codes, expected.codes), (got.scales, expected.scales)):
            np.testing.assert_array_equal(np.asarray(a).view(np.uint8), np.asarray(b).view(np.uint8))
        if out is not None:
            np.testing.assert_array_equal(out, values)
            np.testing.assert_array_equal(np.asarray(out)[..., :32], x[..., :32])
    if program == "launched":  # named on a B300, the quantizer's route is the launch, lowered for CUDA
        mesh = generation.gpu_mesh(jax.sharding.Mesh(np.array(jax.devices()[:1]), ("data",)), "sm103")
        for transpose, entry in itertools.product((False, True), (MxFp8.quantized, MxFp8.dequantized)):
            with (generation.assumed("sm103"), jax.sharding.use_abstract_mesh(mesh),
                  generation.routes() as routes, generation.chosen(mx_quantize="pallas")):
                jax.jit(functools.partial(entry, transpose=transpose)).trace(
                    jax.ShapeDtypeStruct((256, 2560), jnp.bfloat16)).lower(lowering_platforms=("cuda",))
            assert [(route.choice, route.kernel) for route in routes] == [("mx_quantize", "pallas")], routes
        for transpose, source in ((False, x), (True, x.swapaxes(-1, -2))):
            decoded = mx_quantize.decoded_launch(jnp.asarray(source), transpose=transpose, interpret=True,
                                                 dtype=jnp.float32)
            np.testing.assert_array_equal(decoded, values.swapaxes(-1, -2) if transpose else values)
        # Each matrix's rows past the bound, whichever way its blocks lie: 32 of each group's 64 blocked
        # along them, 2 of each matrix's 3 blocked along the depth.
        for transpose, source, live in ((True, x.swapaxes(-1, -2), 32), (False, x, 2)):
            kept = np.arange(source.shape[-2])[:, None] < live
            with generation.chosen(mx_quantize="xla"):
                zeroed = MxFp8.quantized(np.where(kept, source, 0), transpose=transpose)
                bounded = MxFp8.quantized(source, transpose=transpose, live=jnp.int32(live))
            launched = MxFp8(*mx_quantize.launch(jnp.asarray(source), transpose=transpose, interpret=True,
                                                 live=jnp.int32(live)))
            for got in (bounded, launched):
                for a, b in ((got.codes, zeroed.codes), (got.scales, zeroed.scales)):
                    np.testing.assert_array_equal(np.asarray(a).view(np.uint8), np.asarray(b).view(np.uint8))


def test_a_recipe_projection_on_a_data_parallel_mesh_lowers_for_cuda():
    """Row 6719: `projections.dot_general` through the template, each device's rows its own launch,
    where a launch reading its operands whole refused the unmapped rows."""
    from dew.nn.kernels.generation import compile_only_gpus

    numbers = (((2,), (0,)), ((), ()))
    mesh = MeshSpec().build(compile_only_gpus("sm90", 2))

    def stepped(rows, matrix):
        def loss(rows, matrix):
            return jnp.sum(projections.dot_general(jax.lax.dot_general)(rows, matrix, numbers))
        return jax.grad(loss, argnums=(0, 1))(rows, matrix)

    split = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("data"))
    whole = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    with (jax.set_mesh(mesh), generation.assumed("sm90"), generation.run_precision(FP8),
          projection_role("mlp"), generation.chosen(blockwise_fp8="mosaic")):
        jax.jit(stepped).trace(jax.ShapeDtypeStruct((8, 128, 256), jnp.bfloat16, sharding=split),
                               jax.ShapeDtypeStruct((256, 256), jnp.bfloat16, sharding=whole)
                               ).lower(lowering_platforms=("cuda",))


@pytest.mark.parametrize("explicit", [True, False, "mixed"], ids=["explicit", "automatic", "mixed"])
def test_a_recipe_projection_of_rows_a_data_axis_splits_is_each_devices_own(explicit):
    """Rows 4854, 6719 and 17368: a launch reading its operands whole refused the data axis's unmapped rows;
    `recipe_general` runs each device's rows apart (`projections._projected_apart`) in whole 128-row
    blocks of its own, along every axis splitting them (mixed: rows typed on an Explicit fsdp axis beside an
    Auto data one, `MeshSpec(fsdp=2, explicit=("fsdp",))`, the map along both, no data shard's rows run
    twice). Integers, so every quantization and sum is exact whatever adds them."""
    rng = np.random.default_rng(29)
    rows = jnp.asarray(rng.integers(-3, 4, size=(8, 128, 256)), jnp.float32)
    matrix = jnp.asarray(rng.integers(-3, 4, size=(256, 256)), jnp.float32)
    cotangent = jnp.asarray(rng.integers(-3, 4, size=(8, 128, 256)), jnp.float32)
    numbers = (((2,), (0,)), ((), ()))

    def pulled(rows, matrix, cotangent):
        with generation.run_precision(FP8), projection_role("mlp"):
            value, pull = jax.vjp(lambda r, m: projections.dot_general(jax.lax.dot_general)(r, m, numbers),
                                  rows, matrix)
            return (value, *pull(cotangent))

    from dew.mesh import DEFAULT_RULES, spec_axes
    from dew.nn.programs import equations as program_equations

    alone = [jax.jit(pulled)(rows[i:i + 1], matrix, cotangent[i:i + 1]) for i in range(8)]
    mixed = explicit == "mixed"
    mesh = (MeshSpec(fsdp=2, explicit=("fsdp",)).build(jax.devices()[:4]) if mixed
            else (MeshSpec(explicit=("data",)) if explicit else MeshSpec()).build(jax.devices()[:8]))
    axis = "fsdp" if mixed else "data"
    with jax.set_mesh(mesh), nn.logical_axis_rules(DEFAULT_RULES):
        split = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(axis, None, None))
        placed = (jax.device_put(rows, split), matrix, jax.device_put(cotangent, split))
        value, d_rows, d_matrix = jax.jit(pulled)(*placed)
        # An Explicit axis's split is the value's type; an automatic one's, the partitioner's placement.
        first = (jax.typeof(value) if explicit else value).sharding.spec[0]
        assert axis in (first if isinstance(first, tuple) else (first,)), first
        if mixed:
            # Each device's rows its own: the recipe's map runs along both active axes.
            traced = jax.make_jaxpr(pulled)(*placed).jaxpr
            firsts = [eq.params["in_specs"][0] for eq in program_equations(traced)
                      if eq.primitive.name == "shard_map"]
            split = [spec_axes(spec) for spec in firsts if spec_axes(spec)]
            assert split and all(axes == {"data", "fsdp"} for axes in split), firsts
            # Two decode rows, which no data shard splits further: mapped on fsdp, replicated over data.
            decode = jax.device_put(rows[0, :2], jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(
                "fsdp", None)))

            def decoded(rows, matrix):
                with generation.run_precision(FP8), projection_role("mlp"):
                    flat = (((1,), (0,)), ((), ()))
                    return projections.dot_general(jax.lax.dot_general)(rows, matrix, flat)

            traced = jax.make_jaxpr(decoded)(decode, matrix).jaxpr
            specs = [spec for eq in program_equations(traced) if eq.primitive.name == "shard_map"
                     for spec in eq.params["in_specs"]]
            assert [spec_axes(spec) for spec in specs if spec_axes(spec)] == [{"fsdp"}], specs
    each = [[np.asarray(leaf) for leaf in leaves] for leaves in alone]
    np.testing.assert_array_equal(np.asarray(value), np.concatenate([leaves[0] for leaves in each]))
    np.testing.assert_array_equal(np.asarray(d_rows), np.concatenate([leaves[1] for leaves in each]))
    np.testing.assert_array_equal(np.asarray(d_matrix), np.sum([leaves[2] for leaves in each], axis=0))


def _recipe_product(rows: jax.Array, matrix: jax.Array, *, numerics: Numerics) -> jax.Array:
    """`projections.dot_general`'s product of a layer's `rows` (`[..., depth]`) by `matrix` (`[depth, width]`)
    under the run's `numerics`, an MLP's role."""
    with generation.run_precision(numerics), projection_role("mlp"):
        numbers = (((rows.ndim - 1,), (0,)), ((), ()))
        return projections.dot_general(jax.lax.dot_general)(rows, matrix, numbers)


def test_a_current_nvfp4_projection_of_tokens_a_sequence_axis_splits_takes_the_whole_rows_scale():
    """Row 19361: a layer's tokens split on a sequence axis (`MeshSpec(sequence=2)`) under NVFP4's current
    tensor scaling, each device's share its own product (`recipe_general`'s map), quantized under the whole
    rows' tensor scale (`projections._mapped_tensor_scale`) as one device's product quantizes them, its value
    that product's bitwise, where each shard took its own share's scale: the sequence's halves differ in
    magnitude, so their own scales differ."""
    from dew.mesh import DEFAULT_RULES

    assert NVFP4.low_precision.tensor_scaling == "current"
    rng = np.random.default_rng(19361)
    rows = rng.standard_normal((2, 256, 128)).astype(np.float32)
    rows[:, 128:] *= 64
    rows = jnp.asarray(rows, jnp.bfloat16)
    matrix = jnp.asarray(rng.standard_normal((128, 256)) / 8, jnp.bfloat16)

    projected = functools.partial(_recipe_product, numerics=NVFP4)

    whole = jax.jit(projected)(rows, matrix)
    mesh = MeshSpec(sequence=2).build(jax.devices()[:2])
    with jax.set_mesh(mesh), nn.logical_axis_rules(DEFAULT_RULES):
        split_on = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(None, "sequence"))
        placed = jax.device_put(rows, split_on)
        traced = jax.make_jaxpr(projected)(placed, matrix).jaxpr
        split = jax.jit(projected)(placed, matrix)
    assert any(eq.primitive.name == "shard_map" for eq in equations(traced))
    np.testing.assert_array_equal(np.asarray(split).view(np.uint16), np.asarray(whole).view(np.uint16))


def test_a_current_nvfp4_projections_gradients_on_split_tokens_read_the_whole_tensors_scales():
    """Rows 19361, 19403: tokens a sequence axis splits under NVFP4's current scaling, the halves' peaks
    apart: the map's product, its rows' gradient and its matrix's are the one-device product's bitwise, each
    share's rows and cotangent quantized under the whole tensor's scale (`split`, `bits.nvfp4_own_scale`) and
    the matrix's gradient reading those scales, where it read each share's own."""
    from dew.mesh import DEFAULT_RULES

    rng = np.random.default_rng(19403)

    # Each depth's rows on one shard alone (the first 64 depths' on the second shard, the rest on the first),
    # so each gradient entry is one shard's sum, exact in fp32, rounded once either way; the halves' peaks
    # apart, the whole tensors' 5.25, their scale 2^-9.
    rows = np.zeros((2, 256, 128), np.float32)
    rows[:, 128:, :64] = rng.choice([-0.75, -0.5, 0.0, 0.5, 0.75], (2, 128, 64))
    rows[:, :128, 64:] = rng.choice([-0.75, -0.5, 0.0, 0.5, 0.75], (2, 128, 64))
    rows[0, 0, 64] = 5.25
    cotangent = rng.choice([-1.0, 0.0, 1.0], (2, 256, 256)).astype(np.float32)
    cotangent[0, 0, 0] = 5.25
    rows, cotangent = jnp.asarray(rows, jnp.bfloat16), jnp.asarray(cotangent, jnp.bfloat16)
    matrix = jnp.asarray(rng.standard_normal((128, 256)) / 8, jnp.bfloat16)
    projected = functools.partial(_recipe_product, numerics=NVFP4)

    def pulled(rows, matrix, cotangent):
        value, pull = jax.vjp(projected, rows, matrix)
        return (value, *pull(cotangent))

    whole = jax.jit(pulled)(rows, matrix, cotangent)
    mesh = MeshSpec(sequence=2).build(jax.devices()[:2])
    with jax.set_mesh(mesh), nn.logical_axis_rules(DEFAULT_RULES):
        split_on = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(None, "sequence"))
        split = jax.jit(pulled)(jax.device_put(rows, split_on), matrix, jax.device_put(cotangent, split_on))
    for mine, theirs in zip(split, whole, strict=True):
        np.testing.assert_array_equal(np.asarray(mine).view(np.uint16), np.asarray(theirs).view(np.uint16))


def test_a_delayed_nvfp4_chain_on_split_rows_reverses_as_its_projections_apart():
    """Row 19403: a delayed NVFP4 recipe chain whose rows a data axis splits (`MeshSpec()` over two devices),
    the cotangent's halves' peaks 64 times apart: its product and gradients are its projections apart's
    bitwise, its reverse scaling each share's cotangents under the whole ones' scales (`split`) as each
    projection apart does, where it scaled each share's at its own."""
    from dew.mesh import DEFAULT_RULES

    rng = np.random.default_rng(19403)
    rows = jnp.asarray(rng.standard_normal((512, 128)), jnp.bfloat16)
    up = jnp.asarray(rng.standard_normal((128, 256)) / 8, jnp.bfloat16)
    down = jnp.asarray(rng.standard_normal((256, 128)) / 8, jnp.bfloat16)
    cotangent = rng.standard_normal((512, 128)).astype(np.float32)
    cotangent[256:] *= 64
    cotangent = jnp.asarray(cotangent, jnp.bfloat16)
    scales = (jnp.float32(2.0 ** -9), jnp.float32(2.0 ** -8))

    def chained(rows, up, down):
        return projections.recipe_chain(rows, up, down, jax.nn.gelu, out_dtype=jnp.bfloat16,
                                        tensor_scales=scales)

    def apart(rows, up, down):
        hidden = jax.nn.gelu(projections.recipe_projection(rows, up, out_dtype=jnp.bfloat16,
                                                           tensor_scale=scales[0]))
        return projections.recipe_projection(hidden, down, out_dtype=jnp.bfloat16, tensor_scale=scales[1])

    def pulled(form, rows, up, down, cotangent):
        with generation.run_precision(_delayed_nvfp4()), projection_role("mlp"):
            value, pull = jax.vjp(form, rows, up, down)
            return (value, *pull(cotangent))

    mesh = MeshSpec().build(jax.devices()[:2])
    with jax.set_mesh(mesh), nn.logical_axis_rules(DEFAULT_RULES):
        split_on = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("data"))
        placed = (jax.device_put(rows, split_on), up, down, jax.device_put(cotangent, split_on))
        ran = [jax.jit(functools.partial(pulled, form))(*placed) for form in (chained, apart)]
    for mine, theirs in zip(*ran, strict=True):
        np.testing.assert_array_equal(np.asarray(mine).view(np.uint16), np.asarray(theirs).view(np.uint16))


@pytest.mark.mesh(devices=4)
@pytest.mark.parametrize(("dispatch", "routing"), [("global", "skewed"), ("exchange", "skewed"),
                                                   ("global", "guarded"), ("exchange", "guarded")])
def test_a_current_nvfp4_dispatchs_products_on_split_tokens_hold_check_1_against_one_device(dispatch,
                                                                                         routing):
    """Row 19404: a dispatch's projection of two expert products (`moe.expert_dispatch`'s `project`) on a
    sequence and expert mesh, each device sorting its own slots (`global`) or exchanging them with its
    experts' shards (`exchange`), under NVFP4's current scaling, the halves' tokens and cotangents peaking 64
    times apart: each product's tensor scales its own rows' and bank share's as its device sees them, a
    round's where routing overflows (`skewed`), its slots and its tokens' gradient as exact as the one-device
    dispatch's, whose products take the whole layer's (check 1). So too where the projection skips its
    products on a device whose groups hold no rows (`guarded`: one sequence half's slots all to the sentinel
    under `global`, to one expert shard alone under `exchange`): its branch is its device's own, and no
    collective runs inside it (a product taking its scales over the rows' axes hung)."""
    from dew.mesh import DEFAULT_RULES

    mesh = MeshSpec(sequence=2, expert=2, explicit=("sequence", "expert")).build(jax.devices()[:4])
    P = jax.sharding.PartitionSpec

    def draw(seed):
        rng = np.random.default_rng(seed)
        x = rng.standard_normal((2, 256, 128)).astype(np.float32)
        x[:, 128:] *= 64
        cotangent = rng.standard_normal((2, 256, 2, 128)).astype(np.float32)
        cotangent[:, :128] *= 64
        banks = rng.standard_normal((2, 4, 128, 128)).astype(np.float32) / 8
        banks[:, :2] *= 64
        indices = rng.choice(4, (2, 256, 2), p=[0.55, 0.25, 0.15, 0.05])
        if routing == "guarded" and dispatch == "global":
            indices[:, :128] = 4
        elif routing == "guarded":
            indices[..., 0] = rng.choice(2, (2, 256))
            indices[:, :128, 1] = 4
            indices[:, 128:, 1] = 2 + rng.choice(2, (2, 128))
        return (jnp.asarray(banks[0]), jnp.asarray(banks[1]), jnp.asarray(x, jnp.bfloat16),
                jnp.asarray(indices, jnp.int32), jnp.asarray(cotangent, jnp.bfloat16))

    def reference(dtype, *, on=None):
        # The dispatch's projection at `dtype`, under NVFP4, on one device or `on` the mesh.
        def project(rows, sizes, _ids, parameters):
            first, second = parameters
            product = functools.partial(moe.expert_projection, dtype=dtype, implementation="auto",
                                        precision=None)

            def both():
                return product(jax.nn.relu(product(rows, first, sizes)), second, sizes)

            if routing == "guarded":
                shape = jax.eval_shape(both)
                return jax.lax.cond(jnp.sum(sizes) > 0, both,
                                    lambda: jnp.zeros(shape.shape, shape.dtype)), ()
            return both(), ()

        def pulled(up, down, x, indices, cotangent):
            def slots(x):
                out, _ = moe.expert_dispatch(project, x, indices, (up, down), (("exp", "embed", "mlp"),) * 2,
                                             num_experts=4, dispatch="global" if on is None else on,
                                             output_dtype=dtype)
                return out

            with generation.run_precision(NVFP4):
                out, pull = jax.vjp(slots, x)
                if on is not None:
                    cotangent = jax.sharding.reshard(cotangent, jax.typeof(out).sharding.spec)
                return out, *pull(cotangent.astype(out.dtype))
        return pulled

    # One program a side, traced once and run on every draw.
    stepped = jax.jit(reference(jnp.bfloat16, on=dispatch))

    @as_given
    def split(up, down, x, indices, cotangent):
        def placed(spec, value):
            return jax.device_put(value, jax.sharding.NamedSharding(mesh, spec))

        with nn.logical_axis_rules(DEFAULT_RULES), jax.set_mesh(mesh):
            return stepped(
                placed(P("expert", None, None), up), placed(P("expert", None, None), down),
                placed(P(None, "sequence", None), x), placed(P(None, "sequence", None), indices),
                placed(P(None, "sequence", None, None), cotangent))

    @jax.jit
    def slotted(up, down, x, indices, cotangent):
        def slots(x):
            return sum(jnp.where((indices == expert)[..., None],
                                 (jax.nn.relu(x @ up[expert]) @ down[expert])[..., None, :], 0)
                       for expert in range(4))

        out, pull = jax.vjp(slots, x)
        return out, *pull(cotangent)

    @as_given
    def truth(up, down, x, indices, cotangent):
        # Each slot's expert's projection of its token in float64, a slot past the experts none.
        with jax.enable_x64(new_val=True):
            return slotted(*widened((up, down, x)), indices, *widened((cotangent,)))

    with nn.logical_axis_rules(DEFAULT_RULES):
        assert_as_exact(split, jax.jit(reference(jnp.bfloat16)), draw,
                        f"a current NVFP4 {dispatch} dispatch's products, {routing} routing", seeds=SEEDS,
                        truth_fn=truth)


def test_a_current_nvfp4_general_product_in_a_rows_map_reads_its_stated_axes_as_the_direct_one_does():
    """Row 19405: inside a map already manual over the axis splitting the rows, its body stating it
    (`projections.rows_split_over`), under NVFP4's current scaling, the halves' peaks 64 times apart: a
    general product (`recipe_general`, Dense's) and its gradients are the direct projection's bitwise, both
    reading the stated axes (`stated_row_axes`), where the general one took each share's own scales."""
    rng = np.random.default_rng(19405)
    rows = rng.standard_normal((512, 128)).astype(np.float32)
    rows[256:] *= 64
    cotangent = rng.standard_normal((512, 256)).astype(np.float32)
    cotangent[:256] *= 64
    rows, cotangent = jnp.asarray(rows, jnp.bfloat16), jnp.asarray(cotangent, jnp.bfloat16)
    matrix = jnp.asarray(rng.standard_normal((128, 256)) / 8, jnp.bfloat16)
    P = jax.sharding.PartitionSpec

    def direct(rows, matrix):
        return projections.recipe_projection(rows, matrix, out_dtype=jnp.bfloat16)

    def general(rows, matrix):
        return projections.recipe_general(rows, matrix, (((1,), (0,)), ((), ())), jnp.bfloat16)

    def pulled(form, rows, matrix, cotangent):
        with (generation.run_precision(NVFP4), projection_role("mlp"),
              projections.rows_split_over(("sequence",))):
            value, pull = jax.vjp(form, rows, matrix)
            d_rows, d_matrix = pull(cotangent)
            return value, d_rows, jax.lax.psum(d_matrix, "sequence")

    mesh = MeshSpec(sequence=2).build(jax.devices()[:2])
    with jax.set_mesh(mesh):
        ran = [jax.jit(jax.shard_map(functools.partial(pulled, form), mesh=mesh,
                                     in_specs=(P("sequence"), P(), P("sequence")),
                                     out_specs=(P("sequence"), P("sequence"), P()), axis_names={"sequence"},
                                     check_vma=False))(rows, matrix, cotangent)
               for form in (direct, general)]
    for mine, theirs in zip(*ran, strict=True):
        np.testing.assert_array_equal(np.asarray(mine).view(np.uint16), np.asarray(theirs).view(np.uint16))


def test_a_current_nvfp4_experts_mapped_on_a_data_axis_take_their_routed_rows_scale():
    """Row 19361: experts' rows split on a data axis (`MeshSpec()` over two devices), their group sizes
    summing below the rows, under NVFP4's current tensor scaling: the map's scale is the admitted rows' by the
    quantization's rule (`projections._mapped_tensor_scale`, `bits.nvfp4_own_scale`), as the unmapped product
    lays zero rows past every group, so the routed rows' products are the one-device product's bitwise
    whatever the unrouted tail holds (values far larger than any routed one, a NaN)."""
    from dew.mesh import DEFAULT_RULES

    rng = np.random.default_rng(19362)
    rows = rng.standard_normal((512, 128)).astype(np.float32)
    rows[400:] = 1e4
    rows[450, 3] = np.nan
    rows = jnp.asarray(rows, jnp.bfloat16)
    matrix = jnp.asarray(rng.standard_normal((2, 128, 256)) / 8, jnp.bfloat16)
    sizes = jnp.asarray([150, 250], jnp.int32)

    def projected(rows, matrix, sizes):
        with generation.run_precision(NVFP4), projection_role("experts"):
            return projections.recipe_projection(rows, matrix, sizes, out_dtype=jnp.bfloat16)

    whole = jax.jit(projected)(rows, matrix, sizes)
    mesh = MeshSpec().build(jax.devices()[:2])
    with jax.set_mesh(mesh), nn.logical_axis_rules(DEFAULT_RULES):
        placed = jax.device_put(rows, jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("data")))
        traced = jax.make_jaxpr(projected)(placed, matrix, sizes).jaxpr
        split = jax.jit(projected)(placed, matrix, sizes)
    assert any(eq.primitive.name == "shard_map" for eq in equations(traced))
    routed = int(np.sum(np.asarray(sizes)))
    np.testing.assert_array_equal(np.asarray(split[:routed]).view(np.uint16),
                                  np.asarray(whole[:routed]).view(np.uint16))


def test_a_current_nvfp4_projection_of_partial_sums_on_sequence_split_tokens_scales_their_sums():
    """Row 19361: tokens a sequence axis splits still holding an Explicit fsdp axis's partial sums
    (`MeshSpec(fsdp=2, sequence=2, explicit=("fsdp",))`) under NVFP4's current scaling: `recipe_general`
    takes their sums once before the whole rows' scale reads them or its map splits them, so the value is the
    one-device product of the summed tokens bitwise, where a scale of the partials (each far wider than their
    sum) quantized them coarsely. Whole numbers, each partial and sum exact in bf16."""
    from dew.mesh import DEFAULT_RULES

    rng = np.random.default_rng(19363)
    tokens = rng.integers(-3, 4, (2, 256, 128)).astype(np.float32)
    large = np.full_like(tokens, 64)
    matrix = jnp.asarray(rng.standard_normal((128, 256)) / 8, jnp.bfloat16)

    projected = functools.partial(_recipe_product, numerics=NVFP4)

    whole = jax.jit(projected)(jnp.asarray(tokens, jnp.bfloat16), matrix)
    mesh = MeshSpec(fsdp=2, sequence=2, explicit=("fsdp",)).build(jax.devices()[:4])
    P = jax.sharding.PartitionSpec
    with jax.set_mesh(mesh), nn.logical_axis_rules(DEFAULT_RULES):
        terms = jax.device_put(jnp.asarray(np.stack([large, tokens - large]), jnp.bfloat16),
                               jax.sharding.NamedSharding(mesh, P("fsdp")))
        partial = jax.shard_map(lambda a: a[0], in_specs=P("fsdp"),
                                out_specs=P(None, None, None, unreduced={"fsdp"}), axis_names={"fsdp"},
                                check_vma=False)(terms)
        summed = jax.jit(projected)(partial, matrix)
    np.testing.assert_array_equal(np.asarray(summed).view(np.uint16), np.asarray(whole).view(np.uint16))


def test_a_recipe_projection_of_decode_rows_maps_them_on_every_axis_splitting_them():
    """Row 17368 review: four decode rows typed on an Explicit fsdp axis beside Auto data and sequence ones
    (`MeshSpec(fsdp=2, sequence=2, explicit=("fsdp",))`): the recipe's map runs them along fsdp and data,
    which their layout lays them on (`sharding.rows_on_mesh`), the sequence axis replicating this rank-two
    call's rows, where it ran each data shard's rows twice; each device's rows their product alone, integers
    so every quantization and sum is exact."""
    from dew.mesh import DEFAULT_RULES, spec_axes
    from dew.nn.programs import equations as program_equations

    rng = np.random.default_rng(31)
    rows = jnp.asarray(rng.integers(-3, 4, size=(4, 256)), jnp.float32)
    matrix = jnp.asarray(rng.integers(-3, 4, size=(256, 256)), jnp.float32)

    def decoded(rows, matrix):
        with generation.run_precision(FP8), projection_role("mlp"):
            return projections.dot_general(jax.lax.dot_general)(rows, matrix, (((1,), (0,)), ((), ())))

    alone = np.concatenate([np.asarray(jax.jit(decoded)(rows[i:i + 1], matrix)) for i in range(4)])
    mesh = MeshSpec(fsdp=2, sequence=2, explicit=("fsdp",)).build(jax.devices()[:8])
    with jax.set_mesh(mesh), nn.logical_axis_rules(DEFAULT_RULES):
        split = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("fsdp", None))
        placed = jax.device_put(rows, split)
        traced = jax.make_jaxpr(decoded)(placed, matrix).jaxpr
        value = jax.jit(decoded)(placed, matrix)
    specs = [spec for eq in program_equations(traced) if eq.primitive.name == "shard_map"
             for spec in eq.params["in_specs"]]
    assert [spec_axes(spec) for spec in specs if spec_axes(spec)] == [{"data", "fsdp"}], specs
    np.testing.assert_array_equal(np.asarray(value), alone)


def test_a_recipes_experts_of_rows_an_explicit_axis_splits_are_each_devices_share_of_each_group():
    """Row 4859: `projections.local_sizes`, cutting sizes that count every device's rows to its share.
    Integers: every quantization and sum exact."""
    rng = np.random.default_rng(31)
    sizes = np.asarray([300, 0, 450, 150])
    rows = jnp.asarray(rng.integers(-3, 4, size=(1024, 256)), jnp.float32)
    matrices = jnp.asarray(rng.integers(-3, 4, size=(4, 256, 256)), jnp.float32)
    cotangent = jnp.asarray(rng.integers(-3, 4, size=(1024, 256)), jnp.float32)

    def pulled(rows, matrices, cotangent, sizes):
        with generation.run_precision(FP8), projection_role("experts"):
            def projected(r, m):
                return projections.recipe_projection(r, m, sizes, out_dtype=jnp.float32)

            value, pull = jax.vjp(projected, rows, matrices)
            return (value, *pull(cotangent))

    (value, d_rows, d_matrices), alone = split_and_alone(pulled, rows, matrices, cotangent, sizes)
    np.testing.assert_array_equal(np.asarray(value), np.concatenate([leaves[0] for leaves in alone]))
    np.testing.assert_array_equal(np.asarray(d_rows), np.concatenate([leaves[1] for leaves in alone]))
    np.testing.assert_array_equal(np.asarray(d_matrices), np.sum([leaves[2] for leaves in alone], axis=0))


@pytest.mark.mesh(devices=2)
def test_a_recipes_scales_are_computed_on_the_sum_of_partial_weights():
    """The shards cancel their largest entries. Scaling before the sum loses the logical values."""
    from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec as P

    from dew.nn.kernels import formats

    mesh = Mesh(np.asarray(jax.devices()[:2]), ("tensor",), axis_types=(AxisType.Explicit,))
    rng = np.random.default_rng(18853)
    weight = rng.integers(-3, 4, (128, 128)).astype(np.float32)
    large = np.full_like(weight, 512)

    def read(x, w):
        product = projections.blockwise_fp8_projection(x, w, jnp.array([1]), out_dtype=jnp.float32)
        _, kept = projections.kept_columns(w, lambda value: value[:, :64])
        _, factors = projections.blocks_quantized(w[None])
        _, row_scales = projections.rows_quantized(w)
        mx = formats.MxFp8.quantized(w).decoded()
        nv = formats.NvFp4Block.quantized(w, slices=(0, 0, 1))
        return (product, factors, row_scales, mx, nv.decoded(), kept["weight_scale"],
                projections.nvfp4_amax(w))

    with jax.set_mesh(mesh), generation.run_precision(NVFP4), projection_role("mlp"):
        whole = NamedSharding(mesh, P())
        split = P("tensor", None, None)
        terms = jax.device_put(np.stack([large, weight - large]), NamedSharding(mesh, split))
        partial = jax.shard_map(lambda a: a[0], in_specs=split, out_specs=P(None, None, unreduced={"tensor"}),
                                axis_names={"tensor"}, check_vma=False)(terms)
        x = jax.device_put(np.eye(128, dtype=np.float32), whole)
        reduced = jax.device_put(weight, NamedSharding(mesh, P(None, None, reduced={"tensor"})))
        logical = jax.jit(read)(x, jax.device_put(weight, whole))
        np.testing.assert_array_equal(logical[0], weight)
        for operand in (partial, reduced):
            for a, b in zip(jax.jit(read)(x, operand), logical, strict=True):
                np.testing.assert_array_equal(a, b)

    # Lower the same partial weight on two Blackwell devices. The portable recipe also packs
    # its codes before they enter the sub-byte layout, even across the mesh's block reshapes.
    from kernel_compile import compiling_for

    gpu = Mesh(np.asarray(generation.compile_only_gpus("sm103", 2)), ("tensor",),
               axis_types=(AxisType.Explicit,))
    with compiling_for("sm103", gpu), jax.set_mesh(gpu):
        inputs = (jax.ShapeDtypeStruct(shape, dtype, sharding=NamedSharding(gpu, spec))
                  for shape, dtype, spec in (((1024, 512), jnp.bfloat16, P()),
                                             ((512, 1024), jnp.bfloat16, P(unreduced={"tensor"})),
                                             ((1,), jnp.int32, P())))
        step = functools.partial(projections.nvfp4_projection, sliced=True, out_dtype=jnp.bfloat16)
        jax.jit(step).lower(*inputs).compile()


@pytest.mark.parametrize(("role", "recipe"), [("experts", recipe) for recipe in RECIPE_NUMERICS]
                         + [("mlp", next(iter(RECIPE_NUMERICS)))])
def test_the_recipes_projection_is_on_par_with_its_fake_quantized_reference(role, recipe):
    """`projections.recipe_projection`, the dense role taking the experts' path at one group.
    `laid_projection`: the recipe over the same groups' whole 128-row blocks; float64 truth (check 1)."""
    sizes = (200,) if role == "mlp" else (70, 0, 129)
    count = sum(sizes) + (0 if role == "mlp" else 5)
    matrix = (256, WIDTH) if role == "mlp" else (len(sizes), 256, WIDTH)

    def draw(seed):
        rng = np.random.default_rng(seed)
        return (jnp.asarray(rng.normal(size=(count, 256)), jnp.float32),
                jnp.asarray(rng.normal(size=matrix) / 16, jnp.float32),
                jnp.asarray(rng.normal(size=(count, WIDTH)), jnp.float32))

    def projected(rows, matrix):
        with generation.run_precision(RECIPE_NUMERICS[recipe]), projection_role(role):
            sized = None if role == "mlp" else jnp.asarray(sizes, jnp.int32)
            return projections.recipe_projection(rows, matrix, sized, out_dtype=jnp.float32)

    def reference(dtype):
        recipes = laid_projection(dtype, recipe)

        def laid(rows, matrices):
            return recipes(rows, matrices, sizes)

        def run(rows, matrix):
            return laid(rows, matrix if matrix.ndim == 3 else matrix[None])
        return with_gradients(run)

    assert_as_exact(jax.jit(with_gradients(projected)), jax.jit(reference(jnp.float32)), draw,
                    f"{recipe} recipe projection {role}", seeds=PROJECTION_SEEDS,
                    truth_fn=_float64_truth(reference))


def fake_quantized(dtype):
    """A flax method interceptor (`flax.linen.intercept_methods`) emulating in `dtype` (`laid_projection`)
    the projections 'fp8' numerics take by role, not the shared expert's gate, apart from the model."""
    from dew.nn.moe import ExpertMLP

    project = laid_projection(dtype)
    taken = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}

    def dense(module, x):
        kernel = nn.unbox(module.variables["params"]["kernel"])
        compute = module.dtype or jnp.result_type(x, kernel)
        rows = jnp.asarray(x, compute).reshape(-1, x.shape[-1])
        out = project(rows, jnp.asarray(kernel, compute)[None], jnp.asarray([rows.shape[0]], jnp.int32))
        return out.reshape(*x.shape[:-1], kernel.shape[-1]).astype(compute)

    def experts(module, x, weights, indices, sizes=None, initial=None):
        # The router's counts where it counted them (`ExpertMLP.__call__`'s `sizes`): the slots' own, counted
        # again below over every slot of `indices`. `initial`, the shared experts' output, the sum's first
        # term.
        del sizes
        params = nn.unbox(module.variables["params"])
        compute = module.dtype or x.dtype
        gate, up, down = (jnp.asarray(params[name]["kernel"], compute)
                          for name in ("gate_proj", "up_proj", "down_proj"))
        width, top_k = x.shape[-1], indices.shape[-1]
        chosen = indices.reshape(-1)
        order = jnp.argsort(chosen, stable=True)
        sizes = jnp.bincount(chosen, length=module.num_experts).astype(jnp.int32)
        rows = jnp.asarray(x, compute).reshape(-1, width)[order // top_k]
        hidden = gated_product("swiglu")(project(rows, gate, sizes).astype(compute),
                                         project(rows, up, sizes).astype(compute))
        slots = jnp.zeros((chosen.shape[0], width), compute).at[order].set(
            project(hidden, down, sizes).astype(compute))
        wide = jnp.promote_types(compute, jnp.float32)
        summed = jnp.einsum("...ke,...k->...e", slots.reshape(*x.shape[:-1], top_k, width).astype(wide),
                            weights.astype(wide))
        return (summed if initial is None else summed + initial.astype(wide)).astype(compute)

    def interceptor(next_fun, args, kwargs, context):
        module = context.module
        if context.method_name == "__call__" and isinstance(module, Dense) and module.name in taken:
            return dense(module, *args)
        if context.method_name == "__call__" and isinstance(module, ExpertMLP):
            return experts(module, *args, **kwargs)
        return next_fun(*args, **kwargs)

    return interceptor


def step(model, numerics, interceptor=None):
    """One training step's loss of `model`'s parameters under `numerics`, its projections through
    `interceptor` where given (`fake_quantized`): next-token cross entropy over the drawn tokens."""
    def loss(params, tokens):
        with generation.run_precision(numerics), (contextlib.nullcontext() if interceptor is None
                                                  else nn.intercept_methods(interceptor)):
            logits = model.apply(params, tokens[:, :-1])
        logits = logits.astype(jnp.promote_types(logits.dtype, jnp.float32))
        picked = jnp.take_along_axis(jax.nn.log_softmax(logits), tokens[:, 1:, None], axis=-1)
        return -jnp.mean(picked)
    return loss


def test_a_training_step_in_the_fp8_preset_is_on_par_with_a_fake_quantized_model():
    """Dew's recipe (XLA's arm on a CPU) vs. `fake_quantized`, the recipe emulated by role (check 1):
    a projection given the wrong role, or a model-level gradient the recipe's wiring breaks, fails it."""
    model = mixed()
    plain = dataclasses.replace(FP8, low_precision=None)
    tokens = jnp.zeros((2, 65), jnp.int32)
    shapes = jax.eval_shape(model.init, jax.random.key(0), tokens[:, :-1])

    def draw(seed):
        rng = np.random.default_rng(seed)
        params = jax.tree.map(lambda leaf: jnp.asarray(rng.normal(size=leaf.shape) * 0.05, leaf.dtype),
                              shapes)
        drawn = jnp.asarray(rng.integers(0, VOCAB, (2, 65)), jnp.int32)
        return params, drawn, jnp.ones((), jnp.float32)

    def arm(model, numerics, interceptor=None):
        def run(params, tokens, cotangent):
            return with_gradients(lambda params: step(model, numerics, interceptor)(params, tokens))(params,
                                                                                                   cotangent)
        return run

    # Compiled whole as the arms are, once for every draw.
    wide = jax.jit(arm(float64_twin(model), plain, fake_quantized(jnp.float64)))

    @as_given
    def truth(params, tokens, cotangent):
        with jax.enable_x64(new_val=True):
            return wide(widened(params), tokens, cotangent.astype(jnp.float64))

    assert_as_exact(jax.jit(arm(model, FP8)), jax.jit(arm(model, plain, fake_quantized(jnp.float32))), draw,
                    "fp8 preset step", seeds=SEEDS, truth_fn=truth)


def test_the_blockwise_recipes_scales_meet_its_products_in_range():
    """`precision.twice_scaled`: each 128-deep partial meets its row's scale (2^112) and block's (2^-18)
    in the order keeping the intermediate normal (train 925 F1: left to right it overflowed to inf)."""
    layer = Dense(128, dtype=jnp.bfloat16, use_bias=False)
    params = {"params": {"kernel": jnp.full((128, 128), 2.0 ** -10, jnp.float32)}}
    x = jnp.full((4, 128), 2.0 ** 120, jnp.bfloat16)
    with generation.run_precision(RECIPE_NUMERICS["blockwise_fp8"]), projection_role("mlp"):
        out = np.asarray(jax.jit(layer.apply)(params, x), np.float32)
    np.testing.assert_array_equal(out, np.full((4, 128), 2.0 ** 117, np.float32))


def _delayed_nvfp4():
    return Numerics(DTYPE_PRESETS["bf16-mixed"], low_precision=LowPrecision(recipe="nvfp4",
                                                                             tensor_scaling="delayed"))


@pytest.mark.parametrize("general", [False, True], ids=["dense", "dense-general"])
def test_a_delayed_nvfp4_dense_reads_its_history_and_records_its_rows(general):
    """Tensor scale from `dense.NVFP4_HISTORY`'s largest, `dense.NVFP4_AMAX` sown with the rows' largest
    magnitude (row 12721); current-scaling `NVFP4` holds none; DenseGeneral, attention's projection."""
    from dew.nn.kernels import projections

    rng = np.random.default_rng(12721)
    x = jnp.asarray(rng.normal(size=(100, 128)), jnp.bfloat16)
    layer = (DenseGeneral((4, 16), use_bias=False, dtype=jnp.bfloat16) if general
             else Dense(64, use_bias=False, dtype=jnp.bfloat16))
    with generation.run_precision(_delayed_nvfp4()), projection_role("mlp"):
        variables = layer.init(jax.random.key(0), x)
        assert np.asarray(variables[NVFP4_HISTORY]["amax_history"]).tolist() == [0.0] * 16
        history = jnp.asarray([3.0, 7.5] + [0.0] * 14, jnp.float32)
        # The state a step holds: its parameters and histories, no sown collection (an init sows too).
        held = {"params": variables["params"], NVFP4_HISTORY: {"amax_history": history}}
        out, sown = layer.apply(held, x, mutable=[NVFP4_AMAX])
        # The layer's kernel as it multiplies it, promoted to its dtype.
        kernel = jnp.asarray(variables["params"]["kernel"], jnp.bfloat16).reshape(128, 64)
        want = projections.recipe_projection(x, kernel, out_dtype=jnp.bfloat16,
                                             tensor_scale=projections.delayed_tensor_scale(history))
        want = want.reshape(out.shape)
        with pytest.raises(ValueError):
            layer.apply({"params": variables["params"]}, x)
    np.testing.assert_array_equal(np.asarray(out).view(np.uint16), np.asarray(want).view(np.uint16))
    assert np.asarray(sown[NVFP4_AMAX]["amax_history"]).tolist() == [
        float(projections.nvfp4_amax(x))]
    with generation.run_precision(NVFP4), projection_role("mlp"):
        assert NVFP4_HISTORY not in layer.init(jax.random.key(0), x)


def _summed_recording(module, held, *args):
    """`module`'s outputs summed in fp32 over `held` with its params given, the largest magnitudes its
    delayed-scaling NVFP4 projections record beside it (`dense.NVFP4_AMAX`): a loss its gradient reads."""

    def loss(params, *args):
        out, sown = module.apply({**held, "params": params}, *args, mutable=[NVFP4_AMAX])
        return jnp.sum(out.astype(jnp.float32)), sown

    return loss


def test_a_delayed_nvfp4_models_every_taken_projection_reads_its_own_history():
    """Delayed-scaling NVFP4 (row 12721): `projections.recipe_joins` refuses a join under NVFP4, whose tensor
    scales are each tensor's own, and the recipe chain declines a delayed recipe for the MLPs, each
    projection then its own."""
    model = mixed()
    tokens = jnp.asarray(np.random.default_rng(0).integers(0, VOCAB, (2, 64)), jnp.int32)
    with generation.run_precision(_delayed_nvfp4()):
        variables = model.init(jax.random.key(0), tokens)
        held = {name: tree for name, tree in variables.items() if name != NVFP4_AMAX}

        _, sown = jax.grad(_summed_recording(model, held), has_aux=True)(held["params"], tokens)
        # The forward's routes, one a projection the recipe considers.
        with generation.routes() as found:
            jax.eval_shape(lambda params: model.apply({**held, "params": params}, tokens), held["params"])
    choice = projections.RECIPES["nvfp4"].choice
    taken = [route for route in found if route.choice == choice and route.kernel != "unquantized"]
    histories = jax.tree_util.tree_flatten_with_path(held[NVFP4_HISTORY])[0]
    recorded = jax.tree_util.tree_flatten_with_path(sown[NVFP4_AMAX],
                                                    is_leaf=lambda leaf: isinstance(leaf, tuple))[0]
    assert histories and len(histories) == len(taken), (len(histories), len(taken))
    assert [path for path, _ in histories] == [path for path, _ in recorded]


def _expert_layers():
    """Each expert module a delayed-scaling NVFP4 recipe's experts role reaches (row 12721), its inputs: its
    layer built, a routing's weights and indices, and the routing a capacity drops slots of."""
    rng = np.random.default_rng(12721)
    x = jnp.asarray(rng.normal(size=(64, 128)), jnp.bfloat16)
    # The last token's row the largest by far, both its slots routed to expert 0, which every token's first
    # slot fills past its capacity (`capacity_positions`: 32 of a sequence's 128 slots): dropped twice, a
    # row no product quantizes; every other token reaches an expert by its second slot.
    x = x.at[-1].set(1e4)
    second = rng.integers(1, 4, 64)
    second[-1] = 0
    indices = jnp.asarray(np.stack([np.zeros(64, np.int64), second], axis=-1), jnp.int32)
    weights = jnp.full(indices.shape, 0.5, jnp.bfloat16)
    return {
        "experts": (moe.ExpertMLP(num_experts=4, hidden_features=128, out_features=128,
                                  capacity_factor=1.0, dispatch="global"), (x, weights, indices)),
        "gpt-oss": (gpt_oss.GptOssExperts(128, 128, 4, capacity_factor=1.0, dispatch="global"),
                    (x, weights, indices)),
    }


@pytest.mark.parametrize("name", ["experts", "gpt-oss"])
def test_a_delayed_nvfp4_expert_layer_records_its_admitted_rows_alone(name):
    """`moe.admitted_amax` under a delayed NVFP4 recipe that takes the experts (row 12721); a dropped
    slot's row is its largest by far. Sown outside the dispatch's transformations (`dense.noted_amax`)."""
    layer, (x, weights, indices) = _expert_layers()[name]
    with generation.run_precision(_delayed_nvfp4()):
        variables = layer.init(jax.random.key(0), x, weights, indices)
        held = {key: tree for key, tree in variables.items() if key != NVFP4_AMAX}
        _, sown = layer.apply(held, x, weights, indices, mutable=[NVFP4_AMAX])
    histories = jax.tree_util.tree_flatten_with_path(held[NVFP4_HISTORY])[0]
    recorded = dict(jax.tree_util.tree_flatten_with_path(sown[NVFP4_AMAX],
                                                         is_leaf=lambda leaf: isinstance(leaf, tuple))[0])
    assert histories and [path for path, _ in histories] == list(recorded)
    # The projection reading the layer's rows (the gate's, gpt-oss's interleaved gate and up).
    (read,) = [amax for path, (amax,) in recorded.items() if path[0].key in ("gate_proj", "gate_up_proj")]
    admitted = np.asarray(x[:-1], np.float32)
    assert float(read) == float(np.max(np.abs(admitted))), (float(read), np.max(np.abs(admitted)))


@pytest.mark.mesh(devices=4)
def test_a_meshed_delayed_nvfp4_expert_layer_records_what_one_device_does():
    """`moe._exchange_shard` returns the amax, no tracer leaking, reduced by `jax.lax.pmax` (row 12721);
    largest row the last device's last `fori_loop` round's; down_proj agrees only to recipe accuracy."""
    from dew.mesh import DEFAULT_RULES
    from dew.training import MeshSpec

    rng = np.random.default_rng(4)
    x = jnp.asarray(rng.normal(size=(64, 128)), jnp.bfloat16).at[-1].set(64.0)
    # Every token's first slot to expert 0: each device sends its shard more than one round's share.
    indices = jnp.asarray(np.stack([np.zeros(64, np.int64), rng.integers(1, 4, 64)], axis=-1), jnp.int32)
    weights = jnp.full(indices.shape, 0.5, jnp.bfloat16)
    found = {}
    for dispatch, devices in (("global", 1), ("exchange", 4)):
        layer = moe.ExpertMLP(num_experts=4, hidden_features=128, out_features=128, dispatch=dispatch)
        mesh = MeshSpec(expert=devices).build(jax.devices()[:devices])
        with (jax.set_mesh(mesh), nn.logical_axis_rules(DEFAULT_RULES),
              generation.run_precision(_delayed_nvfp4())):
            variables = layer.init(jax.random.key(0), x, weights, indices)
            held = {key: tree for key, tree in variables.items() if key != NVFP4_AMAX}
            _, sown = jax.jit(functools.partial(layer.apply, mutable=[NVFP4_AMAX]))(held, x, weights, indices)
        found[dispatch] = jax.tree.map(np.asarray, sown[NVFP4_AMAX])
    assert jax.tree.structure(found["global"]) == jax.tree.structure(found["exchange"])
    for name in ("gate_proj", "up_proj"):
        np.testing.assert_array_equal(found["exchange"][name]["amax_history"],
                                      found["global"][name]["amax_history"])
        assert float(found["exchange"][name]["amax_history"][0]) == 64.0
    assert np.isfinite(float(found["exchange"]["down_proj"]["amax_history"][0]))


def test_a_rolled_history_takes_its_steps_largest_newest():
    """`dense.rolled`, a training step's update of a delayed-scaling NVFP4 run's histories (row 12721)."""
    histories = {"a": {"amax_history": jnp.asarray([1.0, 2.0, 3.0])},
                 "b": {"amax_history": jnp.asarray([4.0, 5.0, 6.0])},
                 "stack": {"up_proj": jnp.asarray([[1.0, 2.0], [3.0, 4.0]])}}
    out = rolled(histories, {"a": {"amax_history": jnp.float32(9.0)},
                             "stack": {"up_proj": jnp.asarray([7.0, 8.0])}})
    assert out["a"]["amax_history"].tolist() == [9.0, 1.0, 2.0]
    assert out["b"]["amax_history"].tolist() == [4.0, 5.0, 6.0]
    assert out["stack"]["up_proj"].tolist() == [[7.0, 1.0], [8.0, 3.0]]


def test_a_delayed_nvfp4_expert_layer_quantizes_each_projection_at_its_own_scale():
    """`moe.gated_experts`'s `scales`, each its own history's tensor scale, under a recipe that takes its
    experts (row 12721)."""
    from dew.nn.kernels import projections

    rng = np.random.default_rng(12722)
    tokens, depth, width = 136, 128, 256
    rows = jnp.asarray(rng.normal(size=(tokens, depth)), jnp.bfloat16)
    gate, up = (jnp.asarray(rng.normal(size=(2, depth, width)) / 8, jnp.bfloat16) for _ in range(2))
    down = jnp.asarray(rng.normal(size=(2, width, depth)) / 8, jnp.bfloat16)
    sizes = jnp.asarray([70, 66], jnp.int32)
    scales = tuple(projections.delayed_tensor_scale(jnp.asarray([value], jnp.float32))
                   for value in (3.0, 5.0, 7.0))
    noted = []
    with generation.run_precision(_delayed_nvfp4()):
        out = moe.gated_experts(rows, gate, up, down, sizes, jnp.bfloat16, "auto", None, "swiglu", None,
                                scales=scales, noted=noted.append)
        gate_rows, up_rows = (moe.expert_projection(rows, kernel, sizes, jnp.bfloat16, "auto", None,
                                                    tensor_scale=scale)
                              for kernel, scale in zip((gate, up), scales[:2], strict=True))
        hidden = moe.gated_product("swiglu")(*moe.swiglu_clamped(gate_rows, up_rows, None))
        want = moe.expert_projection(hidden, down, sizes, jnp.bfloat16, "auto", None, tensor_scale=scales[2])
    np.testing.assert_array_equal(np.asarray(out).view(np.uint16), np.asarray(want).view(np.uint16))
    np.testing.assert_array_equal(np.asarray(noted[0]).view(np.uint16), np.asarray(hidden).view(np.uint16))


@pytest.mark.parametrize("recipe", ["blockwise_fp8", "mxfp8"])
@pytest.mark.parametrize("activation", ["gelu", "swiglu"])
def test_an_mlps_projections_run_as_one_recipe_chain_bitwise_their_projections_apart(activation, recipe):
    """The recipe owns one chain, also inside a decoder trained without checkpointing."""
    from jax._src.ad_checkpoint import saved_residuals
    from jax.core import ShapedArray

    fp8 = RECIPE_NUMERICS[recipe]
    mlp = GatedMLP(hidden_features=256, out_features=128, activation=activation, dtype=jnp.bfloat16)
    x = jax.random.normal(jax.random.key(0), (2, 100, 128), jnp.bfloat16)
    variables = nn.unbox(mlp.init(jax.random.key(1), x))
    gated = activation == "swiglu"

    def chained(variables, x):
        return mlp.apply(variables, x)

    def apart(variables, x):
        rows = x.reshape(-1, x.shape[-1])

        def projected(rows, name):
            kernel = variables["params"][name]["kernel"].astype(x.dtype)
            return projections.recipe_projection(rows, kernel, out_dtype=x.dtype)

        up = projected(rows, "up_proj")
        hidden = (gated_product(activation)(projected(rows, "gate_proj"), up) if gated
                  else ungated_activation(activation, up))
        out = projected(hidden, "down_proj")
        return out.reshape(*x.shape[:-1], out.shape[-1])

    def retained(variables, x):
        # Both FP8 chains can retain the activation. An explicit gate/up selection owns the
        # projections instead and is checked against the same reference below.
        with recomputing((), retained=(Residual.GATED_PRODUCT,)):
            return mlp.apply(variables, x)

    def regions(graph):
        return [eq for eq in equations(graph) if isinstance(eq.params.get("kind"), Surrogate)]

    if gated:
        block = mixed().counted_blocks()[0]
        with generation.run_precision(Numerics(low_precision=LowPrecision(recipe=recipe, roles=("mlp",)))):
            params = jax.eval_shape(block.init, jax.random.key(0), x[:, :64])
            graph = jax.make_jaxpr(lambda p, x: block.apply(p, x, train=True))(params, x[:, :64])
            assert len(regions(graph)) == 1
    with generation.run_precision(fp8), projection_role("mlp"):
        assert len(regions(jax.make_jaxpr(chained)(variables, x))) == 1
        cotangent = jax.random.normal(jax.random.key(2), (2, 100, 128), jnp.bfloat16)
        ran = [jax.jit(with_gradients(form))(variables, x, cotangent) for form in (chained, apart)]
        if gated:
            name = Residual.GATED_PRODUCT
            # One chain's region, where its projections apart are each their own.
            assert len(regions(jax.make_jaxpr(retained)(variables, x))) == 1
            with generation.chosen(gated_mlp="apart"), generation.routes() as routes:
                assert len(regions(jax.make_jaxpr(retained)(variables, x))) > 1
            assert any(route.choice == "swiglu" for route in routes)
            with generation.chosen(gate_up="apart"):
                assert len(regions(jax.make_jaxpr(retained)(variables, x))) == 3
                separate = jax.jit(with_gradients(retained))(variables, x, cotangent)
            pinned = jax.checkpoint(retained, policy=jax.checkpoint_policies.save_only_these_names(name))
            held = saved_residuals(pinned, variables, x)
            shapes = [aval.shape for aval, source in held
                      if isinstance(aval, ShapedArray) and str(name) in source]
            # One hidden activation saved, its rows the chain's flattened or the projections' own.
            assert len(shapes) == 1 and shapes[0][-1] == 256, shapes
            kept = jax.jit(with_gradients(pinned))(variables, x, cotangent)
            leaves = map(jax.tree.leaves, (kept, separate, ran[1]))
            for actual, explicit, expected in zip(*leaves, strict=True):
                np.testing.assert_array_equal(_bits(actual), _bits(expected))
                np.testing.assert_array_equal(_bits(explicit), _bits(expected))
    for mine, theirs in zip(*(jax.tree.leaves(each) for each in ran), strict=True):
        np.testing.assert_array_equal(_bits(mine), _bits(theirs))


@pytest.mark.parametrize("activation", ["gelu", "swiglu"])
def test_an_mlps_recipe_chain_keeps_its_products_under_a_remat_policy_saving_its_residuals(activation):
    """`GatedMLP._chained` names its gate and up products as unchained projections do, so under a decoder
    block's minimal policy neither product nor their quantizing epilogue is recomputed (row 12758)."""
    mlp = GatedMLP(hidden_features=256, out_features=128, activation=activation, dtype=jnp.bfloat16)
    x = jax.random.normal(jax.random.key(0), (2, 64, 128), jnp.bfloat16)
    variables = nn.unbox(mlp.init(jax.random.key(1), x))

    def loss(variables, x):
        return jnp.sum(jnp.asarray(mlp.apply(variables, x), jnp.float32))

    def products(fn) -> int:
        graph = jax.make_jaxpr(jax.grad(fn, argnums=(0, 1)))(variables, x)
        return sum(equation.primitive.name in ("dot_general", "ragged_dot_general")
                   for equation in equations(graph, platform="cpu"))

    policy = jax.checkpoint_policies.save_only_these_names(Residual.GATE_PROJ, Residual.UP_PROJ,
                                                           Residual.DOWN_PROJ)
    with generation.run_precision(RECIPE_NUMERICS["blockwise_fp8"]), projection_role("mlp"):
        plain, kept = products(loss), products(jax.checkpoint(loss, policy=policy))
        recomputed = products(jax.checkpoint(loss, policy=jax.checkpoint_policies.nothing_saveable))
    assert kept == plain < recomputed, (kept, plain, recomputed)


def _bits(leaf) -> np.ndarray:
    """`leaf`'s raw bit patterns, so a bitwise comparison tells -0.0 from +0.0."""
    held = np.asarray(leaf)
    return held.view(np.dtype(f"u{held.dtype.itemsize}"))


@pytest.mark.parametrize(("kind", "activation"), [
    pytest.param("a function of its own", "relu", id="a function of its own"),
    *(pytest.param(kind, activation, id=f"{kind}-{activation}")
      for kind in ("mixed dtypes", "float64", "a promotion of its own")
      for activation in ("gelu", "swiglu")),
])
def test_an_mlp_the_chain_cannot_read_runs_its_projections_apart(kind, activation):
    """`Surrogate`: the chain would pad a custom activation's flattened rows, skip a custom promotion; two
    kernel dtypes promote apart; no float64 epilogue. Its gate and up counted apart, not joined
    (`test_joined`)."""
    from flax.linen.dtypes import promote_dtype as flax_promote_dtype

    fp8 = RECIPE_NUMERICS["blockwise_fp8"]
    mixed, wide = kind == "mixed dtypes", kind == "float64"

    def promoted(*operands, dtype=None):
        # Flax's promotion, then the inputs doubled: a promotion of the layer's own.
        inputs, *rest = flax_promote_dtype(*operands, dtype=dtype)
        return (inputs * 2, *rest)

    linear = (functools.partial(Dense, promote_dtype=promoted) if kind == "a promotion of its own"
              else None)
    mlp = GatedMLP(hidden_features=256, out_features=128,
                   activation=jax.nn.relu if kind == "a function of its own" else activation,
                   dtype=None if mixed else jnp.float64 if wide else jnp.bfloat16,
                   **({} if linear is None else {"linear": linear}))
    # A float64 run's whole: its rows drawn, its parameters made and its graph traced under x64.
    widened = jax.enable_x64(new_val=True) if wide else contextlib.nullcontext()
    with widened:
        x = jax.random.normal(jax.random.key(0), (2, 100, 128), jnp.float64 if wide else jnp.bfloat16)
        variables = nn.unbox(mlp.init(jax.random.key(1), x))
    if mixed:
        params = variables["params"]
        variables = {"params": {name: {"kernel": params[name]["kernel"].astype(
            jnp.float32 if name == "down_proj" else jnp.bfloat16)} for name in params}}
    with (generation.run_precision(fp8), projection_role("mlp"), generation.chosen(gate_up="apart"), widened):
        graph = jax.make_jaxpr(lambda variables, x: mlp.apply(variables, x))(variables, x)
        out = jax.eval_shape(lambda variables, x: mlp.apply(variables, x), variables, x)
    regions = [equation for equation in equations(graph) if equation.primitive.name == "marked_call"
               and isinstance(equation.params.get("kind"), Surrogate)]
    assert len(regions) == (3 if activation == "swiglu" else 2), len(regions)
    assert out.dtype == (jnp.float32 if mixed else jnp.float64 if wide else jnp.bfloat16)
