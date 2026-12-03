"""Projections joined per call (`dew.nn.joined`): one GEMM in place of a
layer's own projection calls, where a generation's kernel row measured it
faster."""

import contextlib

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
            return apart, joined_dense(x, projections, axis=-2), join_case(projections).uniform

    x = jnp.ones((1, 2), jnp.bfloat16)
    kernel = jnp.asarray([[1.0], [1 / 256]], jnp.float32)
    params = {"params": {"gate": {"kernel": kernel, "bias": jnp.asarray([1 / 256], jnp.float32)},
                         "up": {"kernel": kernel, "bias": jnp.asarray([1 / 256], jnp.bfloat16)}}}
    apart, joined, uniform = Pair().apply(params, x)
    assert (float(apart[0, 0, 0]), float(apart[0, 1, 0])) == (1 + 1 / 128, 1.0)
    np.testing.assert_array_equal(np.asarray(joined, np.float32), np.asarray(apart, np.float32))
    assert not uniform


@pytest.mark.parametrize("recipe", [
    "blockwise_fp8", "mxfp8",
    # NVFP4's emulated quantization of every arm's products and gradients took its cell past one group's
    # 120 s (123 s in train 1341): its draws run in armada's map tasks.
    pytest.param("nvfp4", id="nvfp4", marks=pytest.mark.check1_shards(seeds=8, per_task=8))])
def test_a_delta_nets_gates_joined_under_a_recipe_are_as_exact_as_apart_from_float64(recipe, request):
    """Under each preset's low-precision recipe, a gated delta net of Qwen3.5-0.8B's 16 value heads, its b
    and a gates 16 wide each and 32 joined, whose row joins them: as exact as the layer with them apart,
    output and every gradient, from float64 (check 1), every arm quantized as the gates are apart. A join
    whose product the recipe would quantize where neither gate is (MXFP8's 32-wide blocks), or would not
    where both are (NVFP4's 16), runs them apart (train 928 F1: joined, MXFP8 took the gates' product
    on the GPUs whose cells join them); where the recipe takes neither and not their join (the blockwise
    recipe's 128-wide blocks), they join, one dot fewer."""
    from dew.nn.precision import NUMERICS_PRESETS, projection_role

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
        apart = dots(under(layer.apply), params, x)
    with row_joins("delta_gates"):
        assert dots(under(layer.apply), params, x) == apart - (recipe == "blockwise_fp8")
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


