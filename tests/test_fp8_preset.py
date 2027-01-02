"""`dew.nn.numerics.FP8` (DeepSeek-V3's blockwise), `MXFP8`, `NVFP4` (rows 2513 and 6658): a recipe
on the projections whose role it takes, the rest in the run's dtypes."""

import contextlib
import dataclasses
import functools

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from model_support import float64_twin
from reference_error import (
    as_given,
    assert_as_exact,
    assert_fp32_reduction_bound,
    assert_rows_near,
    equations,
    widened,
    with_gradients,
)

from dew.distributed.placement import MeshSpec
from dew.nn import moe
from dew.nn.activations import Situ, gated_product, ungated_activation
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.dense import NVFP4_AMAX, NVFP4_HISTORY, Dense, DenseGeneral, column_product, nvfp4_amax
from dew.nn.derivative_kinds import Surrogate
from dew.nn.kernels import generation, projections
from dew.nn.mlp import GatedMLP
from dew.nn.numerics import (
    DTYPE_PRESETS,
    FP8,
    NUMERICS_PRESETS,
    NVFP4,
    DelayedScaling,
    LowPrecision,
    Numerics,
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


@pytest.mark.parametrize(("stated", "delayed"), [
    ({"tensor_scaling": "delayed", "amax_history": 64}, DelayedScaling(64)),
    ({"tensor_scaling": "delayed"}, DelayedScaling()),
    ({"tensor_scaling": "current", "amax_history": 64}, None),
], ids=["delayed", "delayed at its default history", "current"])
def test_a_saved_recipe_stating_its_scaling_apart_reads_as_its_one_delayed_value(stated, delayed):
    """A saved run's low-precision recipe written when it stated its tensor scaling and amax history apart
    reads as the one value since (`LowPrecision.delayed`, `_records.RESHAPED`): a delayed one's history its
    `DelayedScaling`'s, a current one none, whatever history it stated, which no current run reads; a live
    record stating them is refused, as is a delayed scaling of a recipe no tensor scale takes or of no
    step's history (the Pass-1 audit's scaling controls)."""
    from dew import _records
    from dew.registry import from_record

    record = {"recipe": "nvfp4", **stated}
    with _records.reading_saved():
        assert from_record(LowPrecision, record).delayed == delayed
    with pytest.raises(ValueError):
        from_record(LowPrecision, record)
    # A saved run's numerics stating it so read as the recipe they stated where a loader reads its run
    # (`SavedRun.precision`) and where a resume compares them with its own (`numerics_differs`), which a
    # change of the scaling refuses (row 21897).
    from dew.inference.tasks import SavedRun
    from dew.registry import to_record
    from dew.training.startup import numerics_differs

    numerics = Numerics(low_precision=LowPrecision(recipe="nvfp4", delayed=delayed))
    written = to_record(numerics, Numerics)
    assert isinstance(written, dict) and isinstance(written["low_precision"], dict)
    saved = {**written, "low_precision": {**{key: value for key, value in written["low_precision"].items()
                                             if key != "delayed"}, **stated}}
    assert SavedRun("", {"precision": saved}, 0).precision == numerics
    changed = LowPrecision(recipe="nvfp4", delayed=DelayedScaling(32) if delayed is None else None)
    for now, differs in ((numerics, False), (Numerics(low_precision=changed), True)):
        with generation.run_precision(now):
            assert bool(numerics_differs({"numerics": saved})) is differs, now
    with pytest.raises(ValueError):
        LowPrecision(recipe="mxfp8", delayed=DelayedScaling())
    with pytest.raises(ValueError):
        DelayedScaling(history=0)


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


@pytest.mark.parametrize("recipe", ["blockwise_fp8", "mxfp8"])
def test_a_dense_recipe_projections_kernel_gradient_keeps_the_master_dtype(recipe):
    """A bf16 layer's fp32 masters under a recipe, each projection reading its master rounded as its
    quantization reads it, as an expert bank's (`dense._promoted_read`): a `Dense`'s product apart, the
    columns a packed one reads apart (`dense.column_product`) and an MLP's one chain (row 19365) sum their
    kernels' gradients over 257 rows in fp32, the masters' dtype, never rounded through bf16, which holds 257
    as 256 and the MLP's 128 x 257 as 32,768."""
    numerics = RECIPE_NUMERICS[recipe]
    rows = jnp.ones((257, WIDTH), jnp.bfloat16)
    dense = Dense(WIDTH, use_bias=False, dtype=jnp.bfloat16)
    mlp = GatedMLP(hidden_features=WIDTH, out_features=WIDTH, activation="gelu", dtype=jnp.bfloat16)

    def gradients(layer):
        params = jax.tree.map(jnp.ones_like, nn.unbox(layer.init(jax.random.key(0), rows)))

        def summed(params):
            return jnp.sum(layer.apply(params, rows).astype(jnp.float32))

        with generation.run_precision(numerics), projection_role("mlp"):
            products = _recipe_regions(jax.make_jaxpr(summed)(params))
            return len(products), jax.grad(summed)(params)["params"]

    products, apart = gradients(dense)
    assert products == 1 and apart["kernel"].dtype == jnp.float32, (products, apart)
    np.testing.assert_array_equal(np.asarray(apart["kernel"]), np.full((WIDTH, WIDTH), 257.0, np.float32))
    # The first of a packed layer's two column spans, read apart; the second's gradient none.
    reads, read = gradients(_FirstColumns())
    assert reads == 1, reads
    np.testing.assert_array_equal(
        np.asarray(read["packed"]["kernel"]),
        np.concatenate([np.full((WIDTH, WIDTH), 257.0), np.zeros((WIDTH, WIDTH))], axis=1).astype(np.float32))
    # One chain of the MLP's projections, its up and down reading rows of 128 over 257 tokens.
    chains, chained = gradients(mlp)
    assert chains == 1, chains
    for name in ("up_proj", "down_proj"):
        np.testing.assert_array_equal(np.asarray(chained[name]["kernel"]),
                                      np.full((WIDTH, WIDTH), 128.0 * 257, np.float32))


class _FirstColumns(nn.Module):
    """A packed bf16 layer two spans of `WIDTH` columns wide, its first span read apart
    (`dense.column_product`)."""

    @nn.compact
    def __call__(self, x):
        packed = Dense(2 * WIDTH, use_bias=False, dtype=jnp.bfloat16, name="packed")
        if self.is_initializing():
            return packed(x)[..., :WIDTH]
        read = column_product(packed, x, [(0, WIDTH)])
        assert read is not None
        return read


@pytest.mark.parametrize("layer", ["dense", "mlp"])
def test_an_mxfp8_layers_products_over_its_fp32_master_multiply_as_over_its_bf16_copy(layer):
    """A bf16 layer's MXFP8 products on XLA's route (`mxfp8='xla'`) over its fp32 master, read rounded as its
    quantization reads it (`dense._promoted_read`): a `Dense`'s product apart and an MLP's one chain multiply,
    forward and backward, operands of the dtypes they multiply over the layer's bf16 copy, the codes of both
    decoded in bf16, each value exact in it (row 21883: the master's fp32 decoded the forward's and the input
    gradient's operands in fp32)."""
    module = (Dense(WIDTH, use_bias=False, dtype=jnp.bfloat16) if layer == "dense" else
              GatedMLP(hidden_features=WIDTH, out_features=WIDTH, activation="gelu", dtype=jnp.bfloat16))
    rows = jnp.asarray(np.random.default_rng(21883).normal(size=(128, WIDTH)), jnp.bfloat16)
    masters = nn.unbox(module.init(jax.random.key(0), rows))

    def multiplied(params) -> set:
        def summed(params):
            return jnp.sum(jnp.asarray(module.apply(params, rows), jnp.float32))

        with (generation.run_precision(RECIPE_NUMERICS["mxfp8"]), projection_role("mlp"),
              generation.chosen(mxfp8="xla")):
            graph = jax.make_jaxpr(jax.grad(summed))(params)
        return {tuple(str(operand.aval.dtype) for operand in equation.invars[:2])
                for equation in equations(graph, platform="cpu")
                if equation.primitive.name in ("dot_general", "ragged_dot_general")}

    copied = multiplied(jax.tree.map(lambda leaf: leaf.astype(jnp.bfloat16), masters))
    read = multiplied(masters)
    assert copied and read == copied, (read, copied)


def test_a_packed_delta_nets_gates_read_apart_under_nvfp4_step_through_no_copy_of_its_master():
    """A bf16 gated delta net over fp32 masters, its 32 value heads' input maps packed (`in_proj_all`) and
    its gates each read apart (`delta_gates='apart'`, `dense.column_product`), under NVFP4: the plan of a
    step holding narrow copies (`training.narrow.program_reads` of its forward, as a trainer reads its loss)
    holds none of the packed kernel, whose columns the recipe reads of its master, the whole tensor scale
    its rounded largest (`projections.kept_columns`), so the step through the copies it holds
    (`forward_copies`, `forward_variables`) takes its kernels' gradients bit for bit as a step holding
    none, in fp32 (row 21884: the scale read of the whole narrowed kernel held a bf16 copy of it, which the
    step then read, its gradient rounded through bf16)."""
    from dew.nn.linear import GatedDeltaNet
    from dew.training.narrow import forward_copies, forward_variables, program_reads

    layer = GatedDeltaNet(emb_features=WIDTH, num_k_heads=4, num_v_heads=32, head_k_dim=32, head_v_dim=32,
                          dtype=jnp.bfloat16)
    rng = np.random.default_rng(21884)
    x = jnp.asarray(rng.normal(size=(2, 32, WIDTH)), jnp.bfloat16)
    cotangent = jnp.asarray(rng.normal(size=(2, 32, WIDTH)), jnp.float32)
    unpacked = nn.unbox(layer.init(jax.random.key(0), x))["params"]
    maps = ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a")
    params = {name: leaf for name, leaf in unpacked.items() if name not in maps}
    params["in_proj_all"] = {"kernel": jnp.concatenate([unpacked[name]["kernel"] for name in maps], axis=-1)}

    def loss(variables):
        return jnp.sum(jnp.asarray(layer.apply(variables, x), jnp.float32) * cotangent)

    with generation.run_precision(NVFP4), projection_role("mixer"), generation.chosen(delta_gates="apart"):
        variables = {"params": params}
        reads = program_reads(jax.make_jaxpr(loss)(variables), variables, ("params",))
        compute = forward_copies(variables, reads.casts, None)
        stepped = jax.grad(lambda params: loss(forward_variables({"params": params}, compute)))(params)
        held = jax.grad(lambda params: loss({"params": params}))(params)
    for name in ("in_proj_all", "out_proj"):
        assert stepped[name]["kernel"].dtype == jnp.float32, name
        np.testing.assert_array_equal(np.asarray(stepped[name]["kernel"]).view(np.uint32),
                                      np.asarray(held[name]["kernel"]).view(np.uint32), err_msg=name)


def _packed_columns(peak: float, rows_peaks: tuple[float, float] = (1.0, 1.0)):
    """Rows `[256, 128]` (bf16, each half at its peak in `rows_peaks`), an fp32 master `[128, 256]` whose
    largest magnitude is `peak`, and the columns a packed product keeps of it, its first 128."""
    rng = np.random.default_rng(21891)
    rows = rng.standard_normal((256, 128)).astype(np.float32)
    rows[:128] *= rows_peaks[0]
    rows[128:] *= rows_peaks[1]
    master = (rng.uniform(-0.5, 0.5, (128, 256))).astype(np.float32)
    master[7, 3] = peak
    return jnp.asarray(rows, jnp.bfloat16), jnp.asarray(master), (lambda matrix: matrix[:, :128])


DOT = (((1,), (0,)), ((), ()))


def test_a_masters_packed_columns_under_nvfp4_multiply_as_its_whole_product():
    """A packed product of an fp32 master's columns taken in bf16 under NVFP4 (`kept_columns`, the whole
    tensor scale of the master's largest magnitude rounded alone) multiplies as those columns of the whole
    master's product (`recipe_general`, which rounds the master before reading its largest): a largest of
    1 + 2**-10, which bf16 rounds to 1, scales both alike. Compiled with XLA's excess precision allowed,
    under which XLA:GPU folds a bare cast pair (the peak's once, row 21892) and XLA:CPU keeps it."""
    rows, master, columns = _packed_columns(1.0 + 2.0 ** -10)

    def both(rows, master):
        matrix, whole = projections.kept_columns(master, columns, jnp.bfloat16)
        return (projections.recipe_general(rows, matrix, DOT, jnp.float32, **whole),
                columns(projections.recipe_general(rows, master, DOT, jnp.float32, rounded_to=jnp.bfloat16)))

    with generation.run_precision(NVFP4), projection_role("mlp"):
        packed, whole = jax.jit(both, compiler_options={"xla_allow_excess_precision": True})(rows, master)
    np.testing.assert_array_equal(np.asarray(packed).view(np.uint32), np.asarray(whole).view(np.uint32))


@pytest.mark.mesh(devices=2)
def test_a_masters_packed_columns_on_rows_split_over_devices_take_the_whole_rows_nvfp4_scale():
    """A packed product of an fp32 master's columns on rows a map splits over two devices (`_master_columns`
    given the map's `shards`, as `mapped_shards` gives it on a fully sharded mesh), its rows' halves peaking
    64 times apart, under NVFP4's current scaling: each device's rows quantized at the whole rows' tensor
    scale (`split_rows.split_map`), so the product is one device's bit for bit (row 21891: each device's
    rows took their own share's scale)."""
    from jax.sharding import AxisType, Mesh, PartitionSpec as P

    mesh = Mesh(np.asarray(jax.devices()[:2]), ("fsdp",), axis_types=(AxisType.Auto,))
    rows, master, columns = _packed_columns(1.0, rows_peaks=(1.0, 64.0))

    def product(rows, master, shards):
        return projections._master_columns(rows, master, jnp.bfloat16, columns, DOT, jnp.float32, None, None,
                                           shards)

    with jax.set_mesh(mesh), generation.run_precision(NVFP4), projection_role("mlp"):
        # The master split as fully sharded data parallelism places it, gathered whole in the map.
        split = jax.jit(functools.partial(product, shards=(P("fsdp"), {1: P("fsdp")})))(rows, master)
        whole = jax.jit(functools.partial(product, shards=None))(rows, master)
    np.testing.assert_array_equal(np.asarray(split).view(np.uint32), np.asarray(whole).view(np.uint32))


@pytest.mark.mesh(devices=2)
def test_a_joined_projection_on_rows_split_over_devices_takes_the_whole_rows_nvfp4_scale():
    """A joined projection's map over rows split over two devices (`joined._mapped`, as `joined_dense` maps a
    fully sharded run's joined QKV or a delta net's gates), its rows' halves peaking 64 times apart, under
    NVFP4's current scaling: each device's recipe product at the whole rows' tensor scale
    (`split_rows.split_map`), so the product is one device's bit for bit, as its projections' apart (row
    21896: each device's rows took their own share's scale)."""
    from jax.sharding import AxisType, Mesh, PartitionSpec as P

    from dew.nn.joined import _mapped

    mesh = Mesh(np.asarray(jax.devices()[:2]), ("fsdp",), axis_types=(AxisType.Auto,))
    rows, master, _ = _packed_columns(1.0, rows_peaks=(1.0, 64.0))
    kernel = master.astype(jnp.bfloat16)

    def product(rows, kernel):
        return projections.recipe_general(rows, kernel, DOT, jnp.float32)

    with jax.set_mesh(mesh), generation.run_precision(NVFP4), projection_role("mlp"):
        split = jax.jit(lambda rows, kernel: _mapped(product, rows, (kernel,), (P("fsdp"), {1: P("fsdp")})))(
            rows, kernel)
        whole = jax.jit(product)(rows, kernel)
    np.testing.assert_array_equal(np.asarray(split).view(np.uint32), np.asarray(whole).view(np.uint32))


def _recipe_regions(graph) -> list:
    """The recipe's products a traced program runs: its surrogate spans that quantize, an 8-bit code among
    their values, and not a master's rounding before a recipe reads it (`precision.rounded_operand`, a
    surrogate span of its own)."""
    def quantizes(equation) -> bool:
        inner = equations(equation.params["call_jaxpr"])
        return any(jnp.dtype(var.aval.dtype).itemsize == 1
                   for each in inner for var in each.outvars if hasattr(var.aval, "dtype"))

    return [eq for eq in equations(graph) if isinstance(eq.params.get("kind"), Surrogate) and quantizes(eq)]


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
    and under NVFP4, whose gradients are each one's own, every gradient too: the masters' fp32 sums, which
    the joined product and the projections apart reduce in their own orders, within fp32's reduction of
    them (the gate's codes each rounded to zero under one tensor scale moved them by whole units)."""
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
        assert_rows_near(np.asarray(joined_leaf, np.float32).reshape(-1, 128),
                         np.asarray(apart_leaf, np.float32).reshape(-1, 128), f"{recipe} joined gradient",
                         scaled=2.0 ** -15)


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
                nvfp4_amax(w))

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


def _delayed_nvfp4():
    return Numerics(DTYPE_PRESETS["bf16-mixed"], low_precision=LowPrecision(recipe="nvfp4",
                                                                             delayed=DelayedScaling()))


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


@pytest.mark.parametrize("recipe", ["blockwise_fp8", "mxfp8"])
@pytest.mark.parametrize("activation", ["gelu", "swiglu", pytest.param(Situ(4.0, 25.0), id="situ")])
def test_an_mlps_projections_run_as_one_recipe_chain_bitwise_their_projections_apart(activation, recipe):
    """The recipe owns one chain, also inside a decoder trained without checkpointing."""
    from jax._src.ad_checkpoint import saved_residuals
    from jax.core import ShapedArray

    fp8 = RECIPE_NUMERICS[recipe]
    mlp = GatedMLP(hidden_features=256, out_features=128, activation=activation, dtype=jnp.bfloat16)
    x = jax.random.normal(jax.random.key(0), (2, 100, 128), jnp.bfloat16)
    variables = nn.unbox(mlp.init(jax.random.key(1), x))
    gated = activation != "gelu"

    def chained(variables, x):
        return mlp.apply(variables, x)

    def apart(variables, x):
        rows = x.reshape(-1, x.shape[-1])

        def projected(rows, name):
            # Each projection reads its master as the layer's dtype rounds it (`rounded_to`).
            master = variables["params"][name]["kernel"]
            return projections.recipe_projection(rows, master, out_dtype=x.dtype, rounded_to=x.dtype)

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

    regions = _recipe_regions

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
            assert any(route.choice == "swiglu" for route in routes) == (activation == "swiglu")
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


def _bits(leaf) -> np.ndarray:
    """`leaf`'s raw bit patterns, so a bitwise comparison tells -0.0 from +0.0."""
    held = np.asarray(leaf)
    return held.view(np.dtype(f"u{held.dtype.itemsize}"))
