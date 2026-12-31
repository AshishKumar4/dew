"""MXFP8 projection arithmetic, device selection and epilogue identity."""

import contextlib
import functools
import itertools
from collections.abc import Callable

import jax
import jax.numpy as jnp
import mx_matrix
import numpy as np
import pytest
from blockwise_matrix import step_operands
from generation_support import COMPILES_ON_CPU, INTERPRETS
from low_precision_support import split_and_alone
from reference_error import (
    assert_as_exact,
    assert_fp32_reduction_bound,
    assert_within_roundings,
    with_gradients,
)

import dew
from dew.nn.kernels import formats, gemm, generation, projections
from dew.nn.numerics import FP8, MXFP8, projection_role


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("preset", [FP8, MXFP8])
def test_recipe_projections_consume_partial_rows_before_padding_and_quantization(preset):
    """The rows of an uneven microbatch are partial sums. Quantizing their summands or
    padding them as whole rows before the sum changes the scale or invalidates the placement."""
    from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec as P

    mesh = Mesh(np.asarray(jax.devices()[:2]), ("data",), axis_types=(AxisType.Explicit,))
    rows = jnp.arange(32 * 128, dtype=jnp.float32).reshape(32, 128) % 11
    matrix = jnp.eye(128, dtype=rows.dtype)

    def products(x, w):
        first = projections.recipe_projection(x, w, out_dtype=x.dtype)
        chained = projections.recipe_chain(x, w, w, jax.nn.relu, out_dtype=x.dtype)
        return first, chained

    with jax.set_mesh(mesh), generation.run_precision(preset), projection_role("mlp"):
        split = jax.device_put(rows, NamedSharding(mesh, P("data", None)))
        matrix = jax.device_put(matrix, NamedSharding(mesh, P()))
        partial = jax.shard_map(lambda x: x, in_specs=P("data", None),
                                out_specs=P(None, None, unreduced={"data"}), check_vma=False)(split)
        summed = jax.device_put(rows[:16] + rows[16:], NamedSharding(mesh, P()))
        expected = jax.jit(products)(summed, matrix)
        actual = jax.jit(products)(partial, matrix)
    for got, want in zip(actual, expected, strict=True):
        assert got is not None
        np.testing.assert_array_equal(got, want)


def test_a_cotangent_both_gradients_read_is_coded_by_one_launch_reading_it_once():
    """A source two products read in both orientations (an MX projection's cotangent: its input gradient's
    rows and its kernel gradient's transposed) is coded by one launch reading it once (`MxFp8.quantized_both`,
    `rime.block_quantize`'s dual orientation), bitwise each orientation's own quantization, its scales tiled
    or not in each, its rows past a live bound read as zeros in both; and a B200's MX step reads its cotangent
    in that one launch, where each orientation's launch read it apart."""
    from dew.nn.kernels import lowered as lowered_ops

    rng = np.random.default_rng(19001)
    x = rng.standard_normal((2, 256, 256)) * np.exp2(rng.integers(-8, 8, (2, 256, 1)))
    x, live = jnp.asarray(x, jnp.bfloat16), jnp.int32(200)
    with generation.assumed("sm100", interpreted=True):
        for tiled in itertools.product((False, True), repeat=2):
            both = formats.MxFp8.quantized_both(x, live=live, tiled=tiled)
            apart = (formats.MxFp8.quantized(x, live=live, tiled=tiled[0]),
                     formats.MxFp8.quantized(x, transpose=True, live=live, tiled=tiled[1]))
            for got, want in zip(jax.tree.leaves(both), jax.tree.leaves(apart), strict=True):
                np.testing.assert_array_equal(np.asarray(got).view(np.uint8), np.asarray(want).view(np.uint8))

    shapes, step = ((384, 256), (1, 256, 128), (384, 128)), _mx_step(jnp.asarray([3], jnp.int32))
    with generation.assumed("sm100"), jax.default_device(generation.compile_only_gpus("sm100")[0]):
        lowered = jax.jit(step).lower(*(jax.ShapeDtypeStruct(shape, jnp.bfloat16) for shape in shapes))
    readers = [call for call in lowered_ops.custom_calls(lowered)
               if any(shape == shapes[2] and kind == "bf16"
                      for shape, kind in zip(call.operands, call.operand_types, strict=True))]
    assert len(readers) == 1, readers


def test_a_rung_keeping_an_mx_projections_codes_codes_each_operand_once():
    """A rung keeping an MX projection's codes (`RematPolicy(save=("mx_codes",))`, as a memory plan with the
    room for them asks), its projection checkpointed under the rung's policy as a block's is: its forward
    codes its rows and its matrix each in one launch reading it once, in both orientations, and its backward
    reads the codes the policy kept, its replay coding neither again; a rung keeping none codes each in each
    pass. Its gradients those of the projection's own (`_rung_pulled`)."""
    from dew.nn.residuals import Residual

    blocks = jnp.asarray([3], jnp.int32)
    shapes = ((384, 256), (1, 256, 128), (384, 128))

    def projected(*, interpret: bool):
        return functools.partial(projections.mxfp8_projection, group_blocks=blocks, out_dtype=jnp.bfloat16,
                                 interpret_on_cpu=interpret)

    def readers(kept: tuple) -> list[int]:
        step = _pulled_step(_rung_checkpointed(projected(interpret=False), kept))
        return _bf16_readers(_rung_lowered(step, kept, shapes), *shapes[:2])

    assert readers((Residual.MX_CODES,)) == [1, 1]
    assert readers(()) == [2, 2]
    _assert_rung_sums_alike(_pulled_step(projected(interpret=True)), shapes)


@pytest.mark.parametrize("form", ["dense", "kept", "experts"])
def test_a_rung_keeping_an_mx_chains_codes_codes_each_operand_once(form):
    """A rung keeping an MX chain's codes beside its first products (a gated MLP's: a dense chain's, one
    keeping its hidden activation, an expert one's of two groups), the chain checkpointed under the rung's
    policy: its forward codes its rows and each matrix in one launch reading it once, in both orientations,
    and its backward reads the codes kept, coding none again; a rung keeping its products alone codes its
    rows once a pass and once more for each first projection's kernel gradient apart (a joined one's
    once), and each matrix once a pass. Its value and gradients those of the chain's own (`_rung_pulled`)."""
    from dew.nn.residuals import Residual

    experts = form == "experts"
    groups = 2 if experts else 1
    shapes = ((384, 256), (groups, 256, 512), (groups, 256, 512), (groups, 512, 128), (384, 128))
    products = (Residual.GATE_PROJ, Residual.UP_PROJ, *((Residual.GATED_PRODUCT,) if form == "kept" else ()))

    def chained(*, interpret: bool):
        def chain(rows, gate, up, down):
            return projections._chained(
                "mxfp8", rows, up, down, lambda g, u: jax.nn.silu(g) * u, out_dtype=jnp.bfloat16, gate=gate,
                live=rows.shape[0], interpret=interpret, names=products, grouped=experts,
                group_blocks=jnp.asarray([2, 1] if experts else [3], jnp.int32))

        return chain

    def readers(kept: tuple) -> list[int]:
        saved = (*products, *kept)
        step = _pulled_step(_rung_checkpointed(chained(interpret=False), saved))
        rows, gate, _, down = _bf16_readers(_rung_lowered(step, saved, shapes), *shapes[:4])
        # Each first matrix's readers its own, the gate's and the up's alike in shape.
        return [rows, gate, down]

    held, apart = readers((Residual.MX_CODES,)), readers(())
    assert held == [1, 2, 1], held
    assert apart == [2 if experts else 3, 4, 2], apart
    _assert_rung_sums_alike(_pulled_step(chained(interpret=True)), shapes, retained=products)


def test_a_rung_keeping_an_expert_mx_chains_codes_lays_its_banks_as_their_joined_reverse_reads_them():
    """An expert MX chain on an Explicit two-device mesh, its rows and gate bank whole and its up bank split
    by its hidden columns, under a rung keeping its codes, checkpointed: its reverse reads its first banks'
    codes in one product side by side, each laid as that product's plan lays them (`_both_coded`'s
    `joined`), so they join (laid for each bank's own product apart, the whole gate's scales tiled and the
    split up's not, they would not), and each matrix's gradient placed as the matrix is. Lowered for a B200:
    its whole gate and down banks each coded once (the split up's shard by shard, apart)."""
    from dew.distributed.placement import MeshSpec
    from dew.nn.residuals import Residual, recomputing

    devices = generation.compile_only_gpus("sm100", 2)
    mesh = MeshSpec(explicit=("data",)).build(devices)
    shapes = ((384, 256), (2, 256, 512), (2, 256, 512), (2, 512, 128), (384, 128))
    saved = (Residual.GATE_PROJ, Residual.UP_PROJ, Residual.MX_CODES)

    def placed(shape, split: bool):
        spec = jax.sharding.PartitionSpec(None, None, "data") if split else jax.sharding.PartitionSpec()
        return jax.ShapeDtypeStruct(shape, jnp.bfloat16, sharding=jax.sharding.NamedSharding(mesh, spec))

    def chain(rows, gate, up, down):
        return projections._chained(
            "mxfp8", rows, up, down, lambda g, u: jax.nn.silu(g) * u, out_dtype=jnp.bfloat16, gate=gate,
            live=rows.shape[0], interpret=False, names=saved[:2], grouped=True,
            group_blocks=jnp.asarray([2, 1], jnp.int32))

    step = _pulled_step(_rung_checkpointed(chain, saved))
    specs = [placed(shape, split=index == 2) for index, shape in enumerate(shapes)]
    with (jax.default_device(devices[0]), generation.assumed("sm100"), recomputing((), retained=saved)):
        lowered = jax.jit(step).trace(*specs).lower(lowering_platforms=("cuda",))
    assert _bf16_readers(lowered, shapes[1], shapes[3]) == [1, 1]


def _pulled_step(function: Callable) -> Callable:
    """A step of `function`: its output, then its operands' cotangents of a cotangent, its last operand."""
    def step(*operands):
        out, pull = jax.vjp(function, *operands[:-1])
        return (out, *pull(operands[-1]))

    return step


def _rung_checkpointed(function: Callable, saved: tuple) -> Callable:
    """`function` checkpointed as a rung saving `saved` checkpoints its block (`RematPolicy`'s policy)."""
    from dew.nn.backbones.decoder_block import RematPolicy

    return jax.checkpoint(function, policy=RematPolicy(save=saved).checkpoint_policy())


def _rung_lowered(step: Callable, retained: tuple, shapes: tuple):
    """`step` of bfloat16 operands of `shapes` lowered for a B200 inside a rung retaining `retained`."""
    from dew.nn.residuals import recomputing

    with (recomputing((), retained=retained), generation.assumed("sm100"),
          jax.default_device(generation.compile_only_gpus("sm100")[0])):
        return jax.jit(step).lower(*(jax.ShapeDtypeStruct(shape, jnp.bfloat16) for shape in shapes))


def _bf16_readers(lowered, *shapes: tuple[int, ...]) -> list[int]:
    """Each bfloat16 operand of `shapes`' count of launches reading it in `lowered`, at any shape a launch
    reads it as: its own, a one-group bank's matrix, or a bank's rows flattened."""
    from dew.nn.kernels import lowered as lowered_ops

    def laid(shape):
        return {shape, shape[1:] if shape[0] == 1 else shape, (int(np.prod(shape[:-1])), shape[-1])}

    calls = lowered_ops.custom_calls(lowered)
    return [sum(any(each in laid(shape) and kind == "bf16"
                    for each, kind in zip(call.operands, call.operand_types, strict=True))
                for call in calls) for shape in shapes]


def _assert_rung_sums_alike(step: Callable, shapes: tuple, *, retained: tuple = ()):
    """`step`'s values and cotangents on a CPU, its products XLA's, bitwise alike inside a rung keeping its MX
    codes beside `retained` and one keeping `retained` alone, no checkpoint taken (an interpreted quantize
    launch's callbacks are effects a checkpoint's derivative refuses): the held codes those its own
    quantizations make."""
    from dew.nn.residuals import Residual, recomputing

    rng = np.random.default_rng(19301)
    operands = [jnp.asarray(rng.standard_normal(shape) / 4, jnp.bfloat16) for shape in shapes]

    def pulled(kept: tuple):
        with (recomputing((), retained=(*retained, *kept)), generation.assumed("sm100", interpreted=True),
              generation.chosen(mxfp8="xla")):
            return jax.jit(step)(*operands)

    for got, want in zip(jax.tree.leaves(pulled((Residual.MX_CODES,))), jax.tree.leaves(pulled(())),
                         strict=True):
        np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("blocks", [(1, 0, 2), (3,)], ids=["groups", "one group"])
def test_an_mxfp8_projections_training_step_is_on_par(blocks):
    """Check both gradients and the output against sums of decoded values; one group's kernel gradient is the
    recipe's own MX product over the tokens."""
    blocks = jnp.asarray(blocks, jnp.int32)

    def projection(x, w):
        with generation.chosen(mxfp8="xla"):
            return projections.mxfp8_projection(x, w, blocks, out_dtype=jnp.float32)

    def draw(seed):
        x, w, cotangent = step_operands(seed)
        return x, w[:len(blocks)], cotangent

    x, w, cotangent = draw(0)
    with jax.numpy_dtype_promotion("strict"):  # a strict run reaches the recipe's decodes, 16-bit and fp32
        jax.eval_shape(with_gradients(projection), x.astype(jnp.bfloat16), w.astype(jnp.bfloat16), cotangent)
    plain = mx_matrix.recipe_truth(blocks, jnp.float32)
    assert_as_exact(jax.jit(with_gradients(projection)), jax.jit(with_gradients(plain)), draw,
                    "mxfp8 training step", seeds=8,
                    truth_fn=with_gradients(mx_matrix.recipe_truth(blocks)))


def test_an_mxfp8_bank_rounded_where_its_quantize_reads_it_projects_as_its_rounded_copy():
    """`projections.mxfp8_projection`'s `rounded_to`: an fp32 master bank taken in bf16 as its quantization
    reads it projects and differentiates bitwise as the master's rounded copy does
    (`precision.rounded_operand`, an expert layer's), its gradient fp32, where its quantization of the
    master's own values differs (a value past an E4M3 midpoint by less than bf16 resolves, so its bf16 value
    is that midpoint and rounds to even); the quantize launch rounds alike as it reads (interpreted), and a
    B200's step makes no bf16 copy of the bank, the pair of converts a composed MX expert step paid before its
    quantize read the master."""
    from dew.nn import programs
    from dew.nn.kernels import mx_quantize
    from dew.nn.precision import rounded_operand

    blocks = jnp.asarray([1, 2], jnp.int32)
    rng = np.random.default_rng(16999)
    x = jnp.asarray(rng.standard_normal((384, 128)), jnp.bfloat16)
    w = rng.uniform(-0.5, 0.5, (2, 128, 64)).astype(np.float32)
    w[:, ::32, :] = np.float32(1 + 2.0 ** -4 + 2.0 ** -20)
    w = jnp.asarray(w)
    cotangent = jnp.asarray(rng.standard_normal((384, 64)), jnp.float32)

    def step(rounded_to, *, rounded):
        def project(x, w):
            taken = rounded_operand(w, jnp.bfloat16) if rounded else w
            return projections.mxfp8_projection(x, taken, blocks, out_dtype=jnp.float32,
                                                rounded_to=rounded_to)

        out, pull = jax.vjp(project, x, w)
        return (out, *pull(cotangent))

    with generation.chosen(mx_quantize="xla", mxfp8="xla"):
        read = jax.jit(functools.partial(step, jnp.bfloat16, rounded=False))()
        copied = jax.jit(functools.partial(step, None, rounded=True))()
        unrounded = jax.jit(functools.partial(step, None, rounded=False))()
    for got, want in zip(read, copied, strict=True):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(want))
    assert read[2].dtype == jnp.float32 and not np.array_equal(np.asarray(read[1]), np.asarray(unrounded[1]))
    for transpose in (False, True):
        launched = mx_quantize.launch(w, transpose=transpose, rounded_to=jnp.bfloat16)
        rounded = mx_quantize.launch(rounded_operand(w, jnp.bfloat16), transpose=transpose)
        for got, want in zip(launched, rounded, strict=True):
            np.testing.assert_array_equal(np.asarray(got).view(np.uint8), np.asarray(want).view(np.uint8))
    with generation.assumed("sm100"), generation.chosen(mx_quantize="rime"):
        program = jax.make_jaxpr(functools.partial(step, jnp.bfloat16, rounded=False))()
    converts = [eqn for eqn in run_equations(program.jaxpr)
                if eqn.primitive is jax.lax.convert_element_type_p]
    narrowed = [eqn for eqn in converts if programs.shape_of(eqn.invars[0]) == w.shape
                and jnp.dtype(eqn.params["new_dtype"]) == jnp.dtype(jnp.bfloat16)]
    assert not narrowed, narrowed


def test_a_mapped_mxfp8_recipe_rounds_each_master_bank_as_each_devices_quantize_reads_it():
    """`rounded_to` on rows a data axis splits over two compile-only B200s, each device's rows its own
    product (`projections._projected_apart`) or gated chain (`recipe_chain`'s map): fp32 expert masters
    taken in bf16 are rounded as each device's quantize launch reads them, as an unmapped product's are, no
    bf16 copy of a bank made before the map."""
    from flax import linen as nn
    from jax.sharding import NamedSharding, PartitionSpec as P

    from dew.mesh import DEFAULT_RULES
    from dew.nn import programs
    from dew.training import MeshSpec

    mesh = MeshSpec().build(generation.compile_only_gpus("sm100", 2))
    whole, split = NamedSharding(mesh, P()), NamedSharding(mesh, P("data"))
    banks = {"gate": (4, 128, 256), "up": (4, 128, 256), "down": (4, 256, 128)}
    rows = jax.ShapeDtypeStruct((512, 128), jnp.bfloat16, sharding=split)
    masters = [jax.ShapeDtypeStruct(shape, jnp.float32, sharding=whole) for shape in banks.values()]
    sizes = jnp.asarray((100, 0, 200, 37), jnp.int32)

    def projected(rows, _gate, up, _down):
        return projections.recipe_projection(rows, up, sizes, out_dtype=jnp.bfloat16, rounded_to=jnp.bfloat16)

    def chained(rows, gate, up, down):
        return projections.recipe_chain(rows, up, down, lambda gate, up: jax.nn.silu(gate) * up,
                                        out_dtype=jnp.bfloat16, gate=gate, group_sizes=sizes,
                                        rounded_to=jnp.bfloat16)

    for form, width in ((projected, 256), (chained, 128)):
        cotangent = jax.ShapeDtypeStruct((512, width), jnp.bfloat16, sharding=split)
        with (jax.set_mesh(mesh), nn.logical_axis_rules(DEFAULT_RULES), generation.assumed("sm100"),
              generation.run_precision(MXFP8), projection_role("experts"),
              generation.chosen(mx_quantize="rime")):
            program = jax.jit(with_gradients(form)).trace(rows, *masters, cotangent).jaxpr
        equations = list(run_equations(program.jaxpr))
        assert any(eqn.primitive.name == "shard_map" for eqn in equations), form
        narrowed = [eqn for eqn in equations if eqn.primitive is jax.lax.convert_element_type_p
                    and programs.shape_of(eqn.invars[0]) in banks.values()
                    and jnp.dtype(eqn.params["new_dtype"]) == jnp.dtype(jnp.bfloat16)]
        assert not narrowed, (form, narrowed)


@pytest.mark.parametrize("asked", ["unnamed", "xla", "highest"])
def test_an_mxfp8_banks_product_runs_the_grouped_kernel_and_precision_its_call_asks(asked):
    """An `MxFp8Bank`'s product is the grouped products' choice (`gemm.MXFP8_BANK`): Rime's read of its planes
    where they lie unnamed on a Blackwell, XLA's product of its decoded matrices where `grouped_matmul='xla'`
    names it (an `ExpertMLP`'s `implementation='xla'`) or the call asks its fp32 sums above the default
    precision; every route the decoded bank's product."""
    keys = jax.random.split(jax.random.key(7), 2)
    bank = formats.MxFp8Bank.of(jax.random.normal(keys[0], (2, 128, 128), jnp.float32))
    rows = jax.random.normal(keys[1], (64, 128), jnp.float32).astype(jnp.bfloat16)
    sizes = jnp.asarray([24, 40], jnp.int32)
    precision = jax.lax.Precision.HIGHEST if asked == "highest" else None
    named = generation.chosen(grouped_matmul="xla") if asked == "xla" else contextlib.nullcontext()
    # A served call's default precision (`jax_default_matmul_precision`), its fp32 sums none promoted.
    with (generation.assumed("sm100"), named, jax.default_matmul_precision("default"),
          generation.routes() as routes):
        out = gemm.gemm(rows, bank, sizes, out_dtype=jnp.float32, precision=precision)
    grouped = {route.kernel for route in routes if route.choice == generation.Choice.GROUPED_MATMUL}
    assert grouped == ({"rime"} if asked == "unnamed" else {"xla"}), routes
    # Each row's float64 product with its group's decoded matrix, bf16 products exact in fp32.
    matrices = np.asarray(bank.decoded(jnp.float32), np.float64)[np.repeat(np.arange(2), np.asarray(sizes))]
    held = np.asarray(rows.astype(jnp.float32), np.float64)
    want = np.einsum("rk,rkn->rn", held, matrices)
    assert_fp32_reduction_bound(out, want, np.einsum("rk,rkn->rn", np.abs(held), np.abs(matrices)), 128)


def test_a_declared_mxfp8_banks_product_takes_a_matrix_beside_it_as_its_values_do():
    """An `MxFp8Bank`'s product declaring an arithmetic its read does not compute (F32_F32_F32), a matrix
    beside it (`beside`) and no `compute` named: the call over the bank's values, as over its decoded
    matrices, forward and in the rows' gradient (row 21626), its values in the rows' own dtype, never a
    `compute` the call did not name, which matrices beside refuse."""
    keys = jax.random.split(jax.random.key(21626), 3)
    bank = formats.MxFp8Bank.of(jax.random.normal(keys[0], (2, 128, 128), jnp.float32))
    beside = jax.random.normal(keys[1], (2, 128, 64), jnp.float32).astype(jnp.bfloat16)
    rows = jax.random.normal(keys[2], (64, 128), jnp.float32).astype(jnp.bfloat16)
    sizes = jnp.asarray([24, 40], jnp.int32)

    def product(rows, matrix):
        return gemm.gemm(rows, matrix, sizes, beside=(beside,), out_dtype=jnp.float32,
                         precision=jax.lax.DotAlgorithmPreset.F32_F32_F32)

    got, pull = jax.vjp(lambda rows: product(rows, bank), rows)
    want, pull_want = jax.vjp(lambda rows: product(rows, bank.decoded(jnp.bfloat16)), rows)
    for found, expected in zip((*got, *pull(got)), (*want, *pull_want(want)), strict=True):
        np.testing.assert_array_equal(np.asarray(found), np.asarray(expected))


def test_an_mxfp8_banks_gathered_rows_gradient_is_summed_in_fp32_before_its_rounding():
    """An `MxFp8Bank`'s product on Rime's read (`gemm.MXFP8_BANK`) of fp32 rows a gather reads twice each,
    computed in bfloat16: each row's gradient is the packed products' (`gemm._packed`), each route's cotangent
    times its decoded matrix's transpose summed in fp32 into the row it read before the row's one rounding,
    the float64 sum's within fp32's reduction bound, where the bfloat16 cast's transpose rounded each route's
    first (row 20041)."""
    keys = jax.random.split(jax.random.key(20041), 3)
    bank = formats.MxFp8Bank.of(jax.random.normal(keys[0], (2, 128, 128), jnp.float32))
    rows = jax.random.normal(keys[1], (32, 128), jnp.float32)
    table = np.concatenate([np.arange(32), np.arange(32)[::-1]]).astype(np.int32)  # each row read twice
    sizes = jnp.asarray([24, 40], jnp.int32)
    cotangent = jax.random.normal(keys[2], (64, 128), jnp.float32)

    def pulled(rows):
        made = gemm.gemm(rows, bank, sizes, gather=jnp.asarray(table), compute=jnp.bfloat16,
                         out_dtype=jnp.float32)
        return jnp.vdot(made, cotangent)

    with (generation.assumed("sm100"), jax.default_matmul_precision("default"),
          generation.routes() as routes):
        got = jax.grad(pulled)(rows)
    # Its product Rime's read; its transposes the decoded matrices' ordinary products.
    grouped = {route.kernel for route in routes if route.choice == generation.Choice.GROUPED_MATMUL}
    assert "rime" in grouped, routes
    # Each route's float64 cotangent times its group's decoded matrix's transpose, summed into its row.
    matrices = np.asarray(bank.decoded(jnp.float32), np.float64)[np.repeat(np.arange(2), np.asarray(sizes))]
    held = np.asarray(cotangent, np.float64)
    want, magnitudes = np.zeros((32, 128)), np.zeros((32, 128))
    np.add.at(want, table, np.einsum("rn,rkn->rk", held, matrices))
    np.add.at(magnitudes, table, np.einsum("rn,rkn->rk", np.abs(held), np.abs(matrices)))
    # The cotangent's bfloat16 parts' sums (`gemm.wide_transpose`), then each row's two routes.
    assert_fp32_reduction_bound(got, want, magnitudes, 3 * 128 * 2)


def test_a_block_scaled_projection_runs_rime_unnamed_on_a_blackwell():
    """`gemm.MXFP8`'s preference: on a Blackwell an MX projection's product, unnamed, is Rime's.
    `dew.jit`'s algebra pass, rewriting a recipe's body, keeps Rime's launch, its operands quantized by
    the launch on every Blackwell (`mx_quantize.takes_launch`)."""
    blocks, shapes = jnp.asarray([96], jnp.int32), ((12288, 2560), (2560, 1024))
    for gpu in ("sm100", "sm103"):
        with generation.assumed(gpu), generation.routes() as routes:
            dew.jit(lambda x, w: projections.mxfp8_projection(x, w, blocks, out_dtype=x.dtype)).trace(
                *(jax.ShapeDtypeStruct(shape, jnp.bfloat16) for shape in shapes))
        chosen = {(route.choice, route.kernel) for route in routes if route.choice in (
            gemm.MXFP8.choice, generation.Choice.GROUPED_MATMUL, generation.Choice.MX_QUANTIZE)}
        expected = {(gemm.MXFP8.choice, "rime"), (generation.Choice.MX_QUANTIZE, "rime")}
        assert chosen == expected, (gpu, routes)


@pytest.mark.parametrize("recipe", ["mxfp8", "nvfp4"])
@pytest.mark.parametrize("tiled", [False, True], ids=["rows", "tiles"])
def test_block_scaled_products_of_no_whole_scale_tiles_run_on_the_template(recipe, tiled):
    """Row 16994: block-scaled products 576 deep and wide (SmolLM2-135M's hidden width: eighteen MX scales
    a row, four and a half tiles of rows) on the template, interpreted as a B200's: their scales' tiles
    padded with unit scales, which the codes past the operands' own (zeros) multiply
    (`formats.scales_in_tiles`); the forward and the kernel gradient bitwise the decoded values' products in
    XLA, the operands' scales in rows or quantized into their tiles, read back to their own extents.
    Integers, each quantized exactly and every sum exact, so neither route's order of adds moves one."""
    rng = np.random.default_rng(16994)
    blocks = jnp.asarray([1, 1], jnp.int32)

    def integers(*shape):
        return jnp.asarray(rng.integers(-3, 4, size=shape), jnp.float32)

    x, cotangent, w = integers(256, 576), integers(256, 576), integers(2, 576, 576)
    op, form, product = {"mxfp8": (gemm.MXFP8, formats.MxFp8, gemm.mxfp8_product),
                         "nvfp4": (gemm.NVFP4_BLOCK_OP, formats.NvFp4Block, gemm.nvfp4_block_product)}[recipe]
    rows, matrices = form.quantized(x, tiled=tiled), form.quantized(w, transpose=True, tiled=tiled)
    np.testing.assert_array_equal(np.asarray(rows.decoded()), np.asarray(form.quantized(x).decoded()))
    # A vector's untiled quantization asks no tile of its scales: its one row's.
    np.testing.assert_array_equal(np.asarray(form.quantized(x[0, :32]).decoded()),
                                  np.asarray(form.quantized(x[:1, :32]).decoded())[0])
    if recipe == "mxfp8":
        # Rows joined whose tiles pad their depth alone (eighteen scales a row): the depth's padding theirs
        # in common, which their decode drops.
        halves = formats.MxFp8.concatenated([form.quantized(x[:128], tiled=tiled),
                                             form.quantized(x[128:], tiled=tiled)])
        np.testing.assert_array_equal(np.asarray(halves.decoded()), np.asarray(rows.decoded()))
    tokens, pulled = (form.quantized(each, transpose=True, tiled=tiled) for each in (x, cotangent))

    def ran(kernel):
        def both():
            return (product(rows, matrices, blocks, out_dtype=jnp.float32),
                    gemm.block_scaled_gradient(tokens, pulled, blocks, op, out_dtype=jnp.float32))

        with (generation.assumed("sm100"), generation.chosen(**{op.choice: kernel}),
              generation.routes() as routes):
            out = jax.jit(both)()
        assert {route.kernel for route in routes if route.choice == op.choice} == {kernel}, routes
        return out

    for native, decoded in zip(ran("rime"), ran("xla"), strict=True):
        np.testing.assert_array_equal(np.asarray(native), np.asarray(decoded))


@INTERPRETS
def test_an_mx_quantization_writes_the_scale_tiles_its_products_read():
    """A block-scaled quantization's `tiled` (`MxFp8.tiled`): each quantize launch (`rime.block_quantize`'s
    meaning) stores its scales in Blackwell's block-scale tiles, bitwise `formats.scales_tiled` of its
    scales in rows, either orientation, a matrix's leading axis too, which `scales_untiled` undoes. The
    template's forward (interpreted) and XLA's read tiled operands to the sums of untiled ones; and a B200's
    MX step, lowered, transposes no scales, its quantizations writing the tiles its three products read (the
    XLA pass laying a 2048-row bank's scales out took 143 us on a B200)."""
    from dew.nn.kernels import bits, mx_quantize, nvfp4_quantize

    rng = np.random.default_rng(17007)
    x = rng.standard_normal((2, 256, 256)) * np.exp2(rng.integers(-8, 8, (2, 256, 1)))
    x = jnp.asarray(x, jnp.float32)
    launches = ((functools.partial(mx_quantize.launch, x), 32),
                (functools.partial(nvfp4_quantize.launch, x, bits.nvfp4_given_scale(jnp.float32(2.0))), 16))
    for (launch, block), transpose in itertools.product(launches, (False, True)):
        codes, scales = launch(transpose=transpose)
        tiled_codes, tiles = launch(transpose=transpose, tiled=True)
        assert tiles.shape == (2, 2, 256 // block // 4, 32, 16), tiles.shape
        # The tcgen05 layout puts row i's four scales in lane i % 32, in word (i // 32) % 4.
        row = np.arange(scales.shape[-2])[:, None]
        col = np.arange(scales.shape[-1])[None, :]
        placed = np.asarray(tiles)[:, row // 128, col // 4, row % 32, (row // 32 % 4) * 4 + col % 4]
        for got, want in ((tiled_codes, codes), (placed, scales), (formats.scales_untiled(tiles), scales)):
            np.testing.assert_array_equal(np.asarray(got).view(np.uint8), np.asarray(want).view(np.uint8))

    blocks = jnp.asarray([1, 2], jnp.int32)
    rows = jnp.asarray(rng.standard_normal((384, 256)), jnp.bfloat16)
    banks = jnp.asarray(rng.standard_normal((2, 256, 128)) / 16, jnp.bfloat16)

    def product(kernel, tiled):
        operands = (formats.MxFp8.quantized(rows, tiled=tiled),
                    formats.MxFp8.quantized(banks, transpose=True, tiled=tiled))
        with generation.assumed("sm100"), generation.chosen(mxfp8=kernel):
            return np.asarray(jax.jit(lambda lhs, matrices: gemm.mxfp8_product(
                lhs, matrices, blocks, out_dtype=jnp.float32))(*operands))

    for kernel in ("rime", "xla"):
        np.testing.assert_array_equal(product(kernel, tiled=True), product(kernel, tiled=False))

    shapes = ((384, 256), (2, 256, 256), (384, 256))
    with (generation.assumed("sm100"), jax.default_device(generation.compile_only_gpus("sm100")[0]),
          generation.routes() as routes):
        lowered = jax.jit(_mx_step(blocks)).lower(
            *(jax.ShapeDtypeStruct(shape, jnp.bfloat16) for shape in shapes))
    assert [r.kernel for r in routes if r.choice == generation.Choice.MXFP8] == ["rime"] * 3, routes
    # The step as a B200 runs it (its launches' branch alone): no scale laid out by a pass of its own.
    swizzles = _scale_swizzles(lowered)
    assert not swizzles, swizzles


@INTERPRETS
def test_a_joined_products_gated_activation_quantizes_in_one_launch():
    """`mx_quantize.gated_launch` (`rime.block_quantize`'s meaning, its prologue the activation's element
    program over the joined product's halves): a gated MLP's hidden activation in the compute dtype, each
    operation rounded where its jaxpr rounds it (within those roundings of its float64 value), quantized in
    one launch (codes and scales, or tiles, bitwise the quantize launch's of that activation), four blocks a
    scale where the blockwise recipe asks (`scale_group_blocks`, its own codes' bitwise); `MxFp8.gated`'s XLA
    route forms it alike, its halves taken in the compute dtype first (an fp32 activation of bf16 halves).
    `kept` (row 17029): the activation itself stored too, its codes and scales unmoved."""
    from dew._rime import hooks
    from dew.nn.kernels import mx_quantize

    rng = np.random.default_rng(17011)
    joined = rng.standard_normal((2, 256, 256)) * np.exp2(rng.integers(-6, 6, (2, 256, 1)))
    joined = jnp.asarray(joined, jnp.float32)

    def activation(gate, up):
        return jax.nn.silu(gate) * up

    joined = joined.astype(jnp.bfloat16)
    halves = [each.astype(jnp.float32) for each in jnp.split(joined, 2, axis=-1)]
    (formed,) = hooks.apply(mx_quantize.gated_program(activation, jnp.bfloat16, halves[0].shape), halves, (),
                            rows=jnp.arange(256, dtype=jnp.int32)[:, None],
                            cols=jnp.arange(128, dtype=jnp.int32)[None, :])
    hidden = formed.astype(jnp.bfloat16)
    gate, up = (np.asarray(each, np.float64) for each in halves)
    # Three bf16 roundings (the logistic's, the silu's, the product's), held where each value the chain
    # rounds is a normal: a subnormal one flushes to zero, an absolute error no count of roundings bounds.
    logistic = 1 / (1 + np.exp(-gate))
    silu = gate * logistic
    truth = silu * up
    normal = np.all([np.abs(each) >= float(jnp.finfo(jnp.bfloat16).tiny) for each in (logistic, silu, truth)],
                    axis=0)
    assert_within_roundings(np.asarray(hidden, np.float64)[normal], truth[normal], roundings=3,
                            dtype=jnp.bfloat16)
    launched = {tiled: mx_quantize.gated_launch(joined, activation, out_dtype=jnp.bfloat16, tiled=tiled)
                for tiled in (False, True)}
    for tiled, (codes, scales) in launched.items():
        want = mx_quantize.launch(hidden, transpose=False, tiled=tiled)
        for got_each, want_each in zip((codes, scales), want, strict=True):
            np.testing.assert_array_equal(np.asarray(got_each).view(np.uint8),
                                          np.asarray(want_each).view(np.uint8))
    np.testing.assert_array_equal(np.asarray(launched[True][1]).view(np.uint8),
                                  np.asarray(formats.scales_tiled(launched[False][1])).view(np.uint8))
    kept = mx_quantize.gated_launch(joined, activation, out_dtype=jnp.bfloat16, kept=True)
    for got_each, want_each in zip(kept, (*launched[False], hidden), strict=True):
        np.testing.assert_array_equal(np.asarray(got_each).view(np.uint8),
                                      np.asarray(want_each).view(np.uint8))
    for transpose in (False, True):
        source = hidden.swapaxes(-1, -2) if transpose else hidden
        for grouped, coded in ((4, projections.as_mx(*projections.rows_quantized(source), tiled=True)),
                               (1, formats.MxFp8.quantized(source, tiled=True))):
            fused = mx_quantize.gated_launch(joined, activation, out_dtype=jnp.bfloat16, tiled=True,
                                             kept=True, scale_group_blocks=grouped, transpose=transpose)
            for mine, theirs in zip(fused, (coded.codes, coded.scales, hidden), strict=True):
                np.testing.assert_array_equal(np.asarray(mine).view(np.uint8),
                                              np.asarray(theirs).view(np.uint8))
    # An fp32 activation of bf16 halves: each route multiplies the halves in fp32.
    exact = 1.015625 + rng.integers(0, 4, joined.shape) / 64
    joined = jnp.asarray(exact, jnp.bfloat16)
    want = mx_quantize.gated_launch(joined, jnp.multiply, out_dtype=jnp.float32, kept=True)
    with generation.chosen(mx_quantize="xla"):
        got, hidden = formats.MxFp8.gated(joined, jnp.multiply, out_dtype=jnp.float32, kept=True)
    for got_each, want_each in zip((got.codes, got.scales, hidden), want, strict=True):
        np.testing.assert_array_equal(np.asarray(got_each).view(np.uint8),
                                      np.asarray(want_each).view(np.uint8))
    # An activation none of Rime's element programs states hands the gated launch off, even where the launch
    # is named: XLA forms the activation and the quantization is a launch of its own.
    def running(gate, up):
        return jnp.cumsum(gate, axis=-1) * up

    with (generation.assumed("sm100"), jax.default_device(generation.compile_only_gpus("sm100")[0]),
          generation.chosen(mx_quantize="rime"), generation.routes() as routes):
        jax.jit(lambda joined: formats.MxFp8.gated(joined, running, out_dtype=jnp.bfloat16).codes).lower(
            jax.ShapeDtypeStruct((256, 512), jnp.bfloat16))
    taken = [(route.kernel, route.refusal and route.refusal.code) for route in routes
             if route.choice == generation.Choice.MX_QUANTIZE]
    assert taken == [("xla", "program"), ("rime", None)], taken


def _mx_step(blocks):
    """An MX projection's step over groups of `blocks` 128-row blocks: its output, and the input's and the
    matrices' cotangents of a cotangent."""
    return _pulled_step(lambda x, w: projections.mxfp8_projection(x, w, blocks, out_dtype=x.dtype))


def _scale_swizzles(lowered) -> list:
    """A lowered program's transposes of E8M0 scales (each one's operands' shapes and types), read as its
    StableHLO's operations: an XLA pass laying a block-scaled product's scales out."""
    from dew.nn.kernels import lowered as lowered_ops

    def swizzle(operation):
        moved = lowered_ops.typed(operation.operands)
        return moved if operation.name == "stablehlo.transpose" and moved[0][1] == "f8E8M0FNU" else None

    return lowered_ops.read_operations(lowered, swizzle)


def _gated_experts(sizes):
    """A gated expert MLP's operands, groups of `sizes` rows (`[rows, 128]` bf16 rows, `[groups, 128, 256]`
    gate and up banks, a `[groups, 256, 128]` down bank) and a cotangent, and its SwiGLU."""
    rng = np.random.default_rng(17013)
    count, groups = int(np.sum(sizes)) + 11, len(sizes)

    def draw(*shape, scale=1.0):
        return jnp.asarray(rng.standard_normal(shape) * scale, jnp.bfloat16)

    operands = (draw(count, 128), draw(groups, 128, 256, scale=0.1), draw(groups, 128, 256, scale=0.1),
                draw(groups, 256, 128, scale=0.06), draw(count, 128))
    return operands, lambda gate, up: jax.nn.silu(gate) * up


@pytest.mark.parametrize("sizes", [(100, 0, 200, 37), (128,)], ids=["banks", "one bank"])
@pytest.mark.parametrize("preset", [MXFP8, FP8], ids=["mx", "blockwise"])
def test_a_gated_expert_mlps_mx_chain_is_its_projections_apart(sizes, preset):
    """`projections.recipe_chain`'s `group_sizes` under either FP8 recipe: a gated MLP's rows in each group's
    blocks once, its gate and up one product, its hidden activation quantized from their halves
    (`MxFp8.gated`), value and gradients bitwise its projections apart as an expert layer runs them
    (`recipe_joined` of its gate and up, so the rows' gradient is one product of both cotangents, the
    activation, `recipe_projection` of its down); a group empty, one ragged, and rows past every group zero;
    one bank's grouped call alike (row 17005: grouped by its call, not its count of banks). Its banks' masters
    taken in bf16 (`rounded_to`), fp32 but the up bank's, chain bitwise as their rounded copies, each
    gradient its master's dtype."""
    sizes = jnp.asarray(sizes, jnp.int32)
    (rows, gate, up, down, cotangent), activation = _gated_experts(sizes)

    def chained(rows, gate, up, down):
        return projections.recipe_chain(rows, up, down, activation, out_dtype=jnp.bfloat16, gate=gate,
                                        group_sizes=sizes)

    def apart(rows, gate, up, down):
        joined = projections.recipe_joined(rows, (gate, up), sizes, out_dtype=jnp.bfloat16)
        hidden = activation(*joined).astype(jnp.bfloat16)
        return projections.recipe_projection(hidden, down, sizes, out_dtype=jnp.bfloat16)

    with generation.run_precision(preset), projection_role("experts"):
        ran = [jax.jit(with_gradients(form))(rows, gate, up, down, cotangent) for form in (chained, apart)]
    for mine, theirs in zip(*ran, strict=True):
        np.testing.assert_array_equal(np.asarray(mine, np.float32), np.asarray(theirs, np.float32))
    assert not np.any(np.asarray(ran[0][0][int(np.sum(sizes)):], np.float32))

    # fp32 masters taken in bf16 (`rounded_to`, an expert layer's), the up bank bf16 already: the chain of
    # their rounded copies, value and gradients, no copy of a bank made.
    from dew.nn.precision import rounded_operand

    gate, down = (each.astype(jnp.float32) * (1 + 2.0 ** -12) for each in (gate, down))
    masters = (gate, up, down)

    def read(rows, gate, up, down):
        return projections.recipe_chain(rows, up, down, activation, out_dtype=jnp.bfloat16, gate=gate,
                                        group_sizes=sizes, rounded_to=jnp.bfloat16)

    def copied(rows, gate, up, down):
        return chained(rows, *(rounded_operand(each, jnp.bfloat16) for each in (gate, up, down)))

    with generation.run_precision(preset), projection_role("experts"):
        ran = [jax.jit(with_gradients(form))(rows, *masters, cotangent) for form in (read, copied)]
    for mine, theirs in zip(*ran, strict=True):
        np.testing.assert_array_equal(np.asarray(mine), np.asarray(theirs))


@pytest.mark.parametrize("sizes", [(100, 0, 200, 37), (300,)], ids=["banks", "dense"])
@pytest.mark.parametrize("preset", [MXFP8, FP8], ids=["mx", "blockwise"])
def test_a_gated_mx_chains_named_hidden_activation_is_the_residual_its_policy_saves(sizes, preset):
    """`recipe_chain`'s third name (row 17029): a gated MXFP8 chain's hidden activation, which the launch
    quantizing it stores beside its codes, a residual of that name the backward reads as the down
    projection's rows. A policy saving that name alone saves it, one `[rows, hidden]` value, and the chain's
    value and gradients under it are bitwise the same chain's that names none: an expert chain's, and a dense
    one's, its forward the gated launch's and its reverse its own (its rows' gradient two products summed).
    An ungated chain names no hidden activation: None, its caller's projections apart."""
    from jax._src.ad_checkpoint import saved_residuals
    from jax.core import ShapedArray

    sizes = jnp.asarray(sizes, jnp.int32)
    (rows, gate, up, down, cotangent), activation = _gated_experts(sizes)
    dense = len(sizes) == 1
    if dense:
        rows, cotangent = rows[:int(sizes[0])], cotangent[:int(sizes[0])]
    names = ("gate_proj", "up_proj", "gated_product")

    def chained(rows, gate, up, down, *, named=names[:2]):
        gate, up, down = (gate[0], up[0], down[0]) if dense else (gate, up, down)
        return projections.recipe_chain(rows, up, down, activation, out_dtype=jnp.bfloat16, gate=gate,
                                        group_sizes=None if dense else sizes, names=named)

    def kept(rows, gate, up, down):
        return chained(rows, gate, up, down, named=names)

    pinned = jax.checkpoint(kept, policy=jax.checkpoint_policies.save_only_these_names(names[2]))
    with generation.run_precision(preset), projection_role("mlp"):
        held = saved_residuals(pinned, rows, gate, up, down)
        ran = [jax.jit(with_gradients(form))(rows, gate, up, down, cotangent) for form in (pinned, chained)]
        assert projections.recipe_chain(rows, up[0], down[0], activation, out_dtype=jnp.bfloat16,
                                        names=names) is None
    named = [aval.shape for aval, source in held if isinstance(aval, ShapedArray) and names[2] in source]
    assert len(named) == 1 and named[0][1] == up.shape[-1], held
    for mine, theirs in zip(*ran, strict=True):
        np.testing.assert_array_equal(np.asarray(mine, np.float32), np.asarray(theirs, np.float32))


def test_a_gated_expert_mx_chain_of_rows_an_explicit_axis_splits_is_each_devices_own():
    """`recipe_chain`'s `group_sizes` on rows an Explicit data axis splits: each device's chain over its
    share of each group (`projections.local_sizes`), value and row gradients its own, the banks' gradients
    summed over the devices. Integers: every product and every sum the devices' gradients add exact."""
    rng = np.random.default_rng(37)
    sizes = np.asarray([300, 0, 450, 150])

    def ints(*shape):
        return jnp.asarray(rng.integers(-1, 2, size=shape), jnp.float32)

    rows, cotangent = ints(1024, 128), ints(1024, 128)
    banks = tuple(ints(4, 128, 128) for _ in range(3))

    def pulled(rows, banks, cotangent, sizes):
        def chained(rows, gate, up, down):
            return projections.recipe_chain(rows, up, down, jnp.multiply, out_dtype=jnp.float32, gate=gate,
                                            group_sizes=sizes)

        with generation.run_precision(MXFP8), projection_role("mlp"):
            value, pull = jax.vjp(chained, rows, *banks)
            return (value, *pull(cotangent))

    (value, d_rows, *d_banks), alone = split_and_alone(pulled, rows, banks, cotangent, sizes)
    for got, index in ((value, 0), (d_rows, 1)):
        np.testing.assert_array_equal(np.asarray(got), np.concatenate([leaves[index] for leaves in alone]))
    for got, index in zip(d_banks, (2, 3, 4), strict=True):
        np.testing.assert_array_equal(np.asarray(got), np.sum([leaves[index] for leaves in alone], axis=0))


@pytest.mark.parametrize("widths", [(128, 256), (576, 576)], ids=["whole tiles", "padded tiles"])
@pytest.mark.parametrize("transpose", [True, False], ids=["along rows", "along width"])
@pytest.mark.parametrize("tiled", [False, True], ids=["rows", "tiles"])
def test_mx_quantizations_of_matrices_side_by_side_join_as_the_joined_matrixs(tiled, transpose, widths):
    """`MxFp8.concatenated`: matrices' quantizations (each block its own) joined, transposed along their rows,
    else along their depth (a rows' gradient's product's), bitwise the quantization of the matrices side by
    side, scales in rows or in their tiles, one master fp32 beside a bf16 one, both rounded to bf16; joined in
    rows where their scales lie unalike (an Explicit mesh's placement alone tiles one part and not another).
    Two 576-wide matrices' tiles pad the axis they join on (576 rows to 640, eighteen scales a row to twenty),
    which no joined tile holds (row 17014)."""
    rng = np.random.default_rng(41)
    gate = jnp.asarray(rng.standard_normal((2, 256, widths[0])), jnp.float32)
    up = jnp.asarray(rng.standard_normal((2, 256, widths[1])), jnp.bfloat16)

    def quantized(x, *, tiled=tiled):
        return formats.MxFp8.quantized(x, transpose=transpose, rounded_to=jnp.bfloat16, tiled=tiled)

    got = formats.MxFp8.concatenated([quantized(gate), quantized(up)], depth=not transpose)
    want = quantized(jnp.concatenate([gate, up.astype(jnp.float32)], axis=-1))
    assert got.tiled == tiled
    for mine, theirs in ((got.codes, want.codes), (got.scales, want.scales)):
        np.testing.assert_array_equal(np.asarray(mine).view(np.uint8), np.asarray(theirs).view(np.uint8))
    mixed = formats.MxFp8.concatenated([quantized(gate), quantized(up, tiled=not tiled)], depth=not transpose)
    in_rows = quantized(jnp.concatenate([gate, up.astype(jnp.float32)], axis=-1), tiled=False)
    assert not mixed.tiled
    for mine, theirs in ((mixed.codes, in_rows.codes), (mixed.scales, in_rows.scales)):
        np.testing.assert_array_equal(np.asarray(mine).view(np.uint8), np.asarray(theirs).view(np.uint8))


def _wide_concatenations(lowered) -> list:
    """A lowered program's concatenations of 16-bit or wider floats a run makes (`reached_operations`: none of
    a Rime launch's decomposition, which its launch runs in place of; each one's operands' shapes and types):
    values copied whole to be joined, where only their codes need be."""
    from dew.nn.kernels import lowered as lowered_ops

    def wide(operation):
        joined = lowered_ops.typed(operation.operands)
        return (joined if operation.name == "stablehlo.concatenate"
                and any(dtype in ("bf16", "f16", "f32") for _, dtype in joined) else None)

    return lowered_ops.reached_operations(lowered, wide)


@pytest.mark.parametrize("preset", [MXFP8, FP8], ids=["mx", "blockwise"])
def test_expert_gate_and_up_share_a_checkpoint_only_when_their_destinations_agree(preset):
    from jax._src.ad_checkpoint import saved_residuals
    from jax.core import ShapedArray

    from dew.nn import moe
    from dew.nn.backbones.decoder_block import RematPolicy
    from dew.nn.residuals import Residual, recomputing

    sizes = jnp.array([100, 0, 256], jnp.int32)
    (rows, gate, up, down, dy), activation = _gated_experts(sizes)
    pair = (Residual.GATE_PROJ, Residual.UP_PROJ)

    def chain(rows, gate, up, down):
        return moe._recipe_chain(rows, (gate, up, down), activation, sizes, rows.dtype)

    with generation.run_precision(preset), projection_role("experts"):
        reference = jax.jit(with_gradients(chain))(rows, gate, up, down, dy)
        # A block of no rung keeps neither: one destination, the packed product saved whole, never split and
        # joined again; a caller's own policy, outside any block's, keeps the one it names.
        for policy, scope, widths in ((None, recomputing((), retained=()), [2 * gate.shape[-1]]),
                                      (jax.checkpoint_policies.save_only_these_names(Residual.UP_PROJ),
                                       contextlib.nullcontext(), [up.shape[-1]])):
            with scope:
                step = chain if policy is None else jax.checkpoint(chain, policy=policy)
                saved = saved_residuals(step, rows, gate, up, down)
            products = [a.shape[-1] for a, source in saved if isinstance(a, ShapedArray)
                        and any(label in source for label in pair)]
            assert products == widths, saved
        for keep in (pair, pair[:1], pair[1:]):
            policy = RematPolicy(save=keep)
            with recomputing((), retained=keep):
                step = jax.checkpoint(chain, policy=policy.checkpoint_policy())
                saved = saved_residuals(step, rows, gate, up, down)
                result = jax.jit(with_gradients(step))(rows, gate, up, down, dy)
            products = [a.shape for a, source in saved if isinstance(a, ShapedArray)
                        and any(label in source for label in pair)]
            assert len(products) == 1 and products[0][-1] == len(keep) * gate.shape[-1], saved
            for got, expected in zip(result, reference, strict=True):
                np.testing.assert_array_equal(got, expected)


@COMPILES_ON_CPU
@pytest.mark.parametrize("preset", [MXFP8, FP8], ids=["mx", "blockwise"])
def test_a_b200s_gated_expert_mx_chain_quantizes_its_hidden_activation_in_one_launch(preset):
    """A B200's grouped MX chain, lowered: its three products the template's, its hidden activation the gated
    quantize launch's (`gated_quantizations`), no scale transposed apart, as the down product reads them, and
    its gate and up banks joined as their codes alone (`MxFp8.concatenated`), never copied whole."""
    from dew.nn import moe
    from dew.nn.backbones.decoder_block import RematPolicy
    from dew.nn.kernels.lowered import kernel_launches
    from dew.nn.residuals import Residual, recomputing

    sizes = jnp.asarray([256, 128, 384], jnp.int32)
    (rows, gate, up, down, _), activation = _gated_experts(sizes)

    def step(rows, gate, up, down):
        return moe._recipe_chain(rows, (gate, up, down), activation, sizes, rows.dtype)

    specs = tuple(jax.ShapeDtypeStruct(each.shape, each.dtype) for each in (rows, gate, up, down))
    with (generation.assumed("sm100"), jax.default_device(generation.compile_only_gpus("sm100")[0]),
          generation.run_precision(preset), projection_role("experts")):
        with generation.routes() as routes:
            lowered = jax.jit(step).lower(*specs)
            program = jax.make_jaxpr(step)(*specs)
        kept = (Residual.GATE_PROJ, Residual.UP_PROJ)
        with recomputing((), retained=kept):
            checkpointed = jax.checkpoint(step, policy=RematPolicy(save=kept).checkpoint_policy())
            trained = jax.jit(with_gradients(checkpointed)).lower(*specs, specs[0])
            compiled = trained.compile()
    # The down matrix and the joined gate/up bank each contract the routed rows once, the bank's gradient
    # written joined, as its forward reads it.
    gradients = [(tuple(shape for shape, _ in call.signature[1]), count)
                 for call, count in kernel_launches(trained)
                 if call.name.startswith(("dew_tgmm", "grouped_tgmm"))]
    joined = (*gate.shape[:-1], gate.shape[-1] + up.shape[-1])
    assert sorted(gradients) == [((joined,), 1), ((down.shape,), 1)]
    # The down gradient reads codes blocked over tokens. Its quantizer consumes
    # both projections directly, keeping the hidden rows out of global memory.
    transposed = [(call.signature[0][0], call.signature[1][0]) for call, _ in kernel_launches(trained)
                  if call.name == "block_quantize"]
    assert any(dtype == "bf16" and shape[-1] == 2 * up.shape[-1] and coded == (up.shape[-1], shape[0])
               for (shape, dtype), (coded, _) in transposed if len(shape) == 2), transposed

    # The pullback compiles to one Rime row-map custom call whose `output_operand_aliasing` reuses
    # the packed gate and up input buffer in place.
    (pulled,) = [call.signature for call, _ in kernel_launches(trained) if call.name == "row_map"]
    reads, outputs = pulled
    (packed,) = [each for each in reads if each[0][-1] == 2 * up.shape[-1]]
    assert outputs == (packed,), pulled

    from dew.telemetry import hlo

    (module,) = hlo.compiled_modules(compiled)
    every = list(hlo.instructions(module))
    found = {(op.computation, op.name): op for op in every}

    def shape_key(shape) -> tuple[tuple[int, ...], int]:
        return (tuple(shape.dimensions), shape.element_type)

    row_maps = [
        op for op in every
        if op.opcode == "custom-call" and op.custom_call_target == "__rime$kernel"
        and not op.proto.shape.tuple_shapes
        and tuple(op.proto.shape.dimensions) == packed[0]
        and any(shape_key(found[op.computation, name].proto.shape) == shape_key(op.proto.shape)
                for name in op.operands)
    ]
    assert len(row_maps) == 1, row_maps
    (row_map,) = row_maps
    aliased = [row_map.operands[alias.operand_index] for alias in row_map.proto.output_operand_aliasing]
    assert any(shape_key(found[row_map.computation, name].proto.shape) == shape_key(row_map.proto.shape)
               for name in aliased), (row_map, aliased)
    assert not any(all(shape[:-1] == packed[0][:-1] and dtype == packed[1] for shape, dtype in operands)
                   and sum(shape[-1] for shape, _ in operands) == packed[0][-1]
                   for operands in _wide_concatenations(trained))
    choice = generation.Choice.MXFP8 if preset == MXFP8 else generation.Choice.BLOCKWISE_FP8
    assert [r.kernel for r in routes if r.choice == choice] == ["rime"] * 2, routes
    assert gated_quantizations(program) == 1, program

    if preset == MXFP8:
        assert not _scale_swizzles(lowered)
        assert not _wide_concatenations(lowered)
    else:
        # Blockwise banks join their fp32 scales as well as their codes.
        assert all(dtype == "f32" for operands in _wide_concatenations(lowered) for _, dtype in operands)


def _dense_chain(rows, gate, up, down):
    """A gated MLP's dense MX chain of `rows` (SwiGLU, bf16 out)."""
    return projections.recipe_chain(rows, up, down, lambda g, u: jax.nn.silu(g) * u, out_dtype=jnp.bfloat16,
                                    gate=gate)


def test_a_b200s_dense_mx_chain_lays_out_only_its_hidden_activations_scales():
    """A B200's dense MX chain (a gated MLP's), lowered: its rows' and its three matrices' scales written in
    the template's tiles by their quantizations, so the one scale laid out apart is the hidden activation's,
    which the up product's epilogue stores in rows, in XLA on the launch's fp32 sums (`rime_sums`, row 20286:
    its route states the preferred launch's refusal)."""
    rng = np.random.default_rng(43)
    rows, gate, up, down = (jnp.asarray(rng.standard_normal(shape) * 0.1, jnp.bfloat16)
                            for shape in ((512, 256), (256, 512), (256, 512), (512, 256)))

    specs = tuple(jax.ShapeDtypeStruct(each.shape, each.dtype) for each in (rows, gate, up, down))
    with (generation.assumed("sm100"), jax.default_device(generation.compile_only_gpus("sm100")[0]),
          generation.run_precision(MXFP8), projection_role("mlp"), generation.routes() as routes):
        lowered = jax.jit(_dense_chain).lower(*specs)
    taken = [r for r in routes if r.choice == generation.Choice.MXFP8]
    assert {r.kernel for r in taken} == {"rime"}, routes
    # Every scale a swizzle moves is one of the hidden activation's 512 x 16, none of the rows' or a matrix's
    # 4096 (512 x 8, 256 x 16).
    moved = [int(np.prod(operands[0][0])) for operands in _scale_swizzles(lowered)]
    assert set(moved) <= {512 * 16}, moved


@pytest.mark.parametrize("split", ["gate", "up"])
def test_a_dense_mx_chains_products_are_each_decided_on_the_operands_they_read(split):
    """A B200's dense MX chain on an Explicit two-device mesh, one matrix split by its columns, the rest
    whole: each product decided on the operands it reads, Rime's MX launches take all three, a split gate's
    and the down product reading the hidden activation a split up forms too (each device holding whole
    tiles of their scales), the up product's quantizing epilogue in XLA on its fp32 sums (`rime_sums`)."""
    from dew.distributed.placement import MeshSpec

    devices = generation.compile_only_gpus("sm100", 2)
    mesh = MeshSpec(explicit=("data",)).build(devices)
    shapes = {"rows": (512, 256), "gate": (256, 512), "up": (256, 512), "down": (512, 256)}

    def placed(name):
        spec = jax.sharding.PartitionSpec(None, "data") if name == split else jax.sharding.PartitionSpec()
        return jax.ShapeDtypeStruct(shapes[name], jnp.bfloat16,
                                    sharding=jax.sharding.NamedSharding(mesh, spec))

    # Placed by their types alone, no mesh context: a context's axis of more than one device would leave
    # every operand to the partitioner (`sharding.automatic_axes`), the template weighed for none.
    with (jax.default_device(devices[0]), generation.assumed("sm100"), generation.run_precision(MXFP8),
          projection_role("mlp"), generation.routes() as routes):
        jax.jit(_dense_chain).trace(*(placed(name) for name in shapes)).lower(lowering_platforms=("cuda",))
    taken = [r.kernel for r in routes if r.choice == generation.Choice.MXFP8]
    assert taken == ["rime", "rime", "rime"], taken


def test_an_mx_decode_in_a_launchs_body_keys_its_kernel_across_processes():
    """`formats.MxFp8.decoded` (a linear map of its codes, `generation.linear_map`), as a launch's prologue
    traces it into its body: the body keys its kernel across processes (`kept_lowerings.hooked_program`), the
    map by the program it lowers as, so two traces of one decode digest alike and a decode to another dtype
    apart. The map's operation was no key's, and its pullback read the codes' tracer for their dtype: each
    such kernel was keyed to its process alone (row 17655)."""
    from dew.nn.kernels import kept_lowerings

    operand = formats.MxFp8.quantized(jax.random.normal(jax.random.key(17655), (128, 64), jnp.bfloat16))

    def keyed(dtype):
        body = jax.make_jaxpr(lambda codes, scales: formats.MxFp8(codes, scales).decoded(dtype))(
            operand.codes, operand.scales).jaxpr
        return kept_lowerings.hooked_program(body)

    (digest, portable), (again, _), (wide, _) = keyed(jnp.bfloat16), keyed(jnp.bfloat16), keyed(jnp.float32)
    assert portable
    assert digest == again != wide


def run_equations(jaxpr):
    """`jaxpr`'s equations as XLA runs them: those of every program within it but a launch's body, which XLA
    sees nothing of (`programs.bodies`: a Rime composite's meaning, a native kernel's)."""
    from dew.nn import programs

    for eqn in jaxpr.eqns:
        yield eqn
        for body in programs.bodies(eqn):
            yield from run_equations(body)


def gated_quantizations(program) -> int:
    """`program`'s gated quantize launches: Rime's block quantizations reading a prologue's activation of a
    joined product (`mx_quantize.gated_launch`)."""
    from dew.nn import programs

    quantizations = (eqn.params for eqn in programs.equations(program.jaxpr)
                     if eqn.params.get("name") == "rime.block_quantize")
    return sum(any(key == "prologue" for key, _, _ in params["attributes"]) for params in quantizations)


_GAIN = [2.0]


def test_a_gated_mx_quantize_binds_its_activation_on_the_real_logical_domain():
    """A gated MXFP8 quantization (`formats.MxFp8.gated`) binds its activation on each real logical
    half-width, handles unhashable callables, invalidates cached programs when a traced fact changes,
    releases dropped closures (stated and unstated), and declines captured device arrays with zero D2H
    copy (rows 20643, 20972)."""
    import gc
    import weakref

    from dew import _facts

    rng = np.random.default_rng(20643)
    joined = jnp.asarray(rng.normal(size=(256, 256)), jnp.bfloat16)
    wider = jnp.asarray(rng.normal(size=(256, 512)), jnp.bfloat16)

    observed: list[tuple[int, int]] = []

    def width_scaled(gate, up):
        observed.append((int(gate.shape[0]), int(gate.shape[-1])))
        return gate * up / gate.shape[-1]

    class _UnhashableAct:
        __hash__ = None

        def __call__(self, gate, up):
            return gate * up / gate.shape[-1]

    def expected(x, factor=None):
        half = x.shape[-1] // 2
        g, u = x[..., :half].astype(jnp.bfloat16), x[..., half:].astype(jnp.bfloat16)
        val = (g * u / half) if factor is None else (g * u * factor)
        return formats.MxFp8.quantized(val.astype(jnp.bfloat16))

    # Distinct logical half-widths (128 and 256) and unhashable callables decode identically to reference;
    # reusing one activation across two fresh outer traces at the same domain traces it once, then re-traces
    # at a new logical half-width.
    for x_in, acts in ((joined, (width_scaled, width_scaled, _UnhashableAct())), (wider, (width_scaled,))):
        ref = expected(x_in)
        for act in acts:
            with (generation.assumed("sm100"), generation.chosen(mx_quantize="rime"),
                  generation.routes() as routes):
                got = jax.jit(lambda x, act=act: formats.MxFp8.gated(x, act, out_dtype=jnp.bfloat16))(x_in)
            assert [r.kernel for r in routes if r.choice == generation.Choice.MX_QUANTIZE] == ["rime"], routes
            np.testing.assert_array_equal(
                np.asarray(got.decoded(jnp.float32)), np.asarray(ref.decoded(jnp.float32)))
    assert observed == [(256, 128), (256, 256)], observed

    # A gated activation reading a declared `_facts.traced_fact` reuses its cached program at the same fact,
    # re-translates once when the fact changes, and records its dependency on cache hits.
    @_facts.traced_fact
    def gain() -> float:
        return _GAIN[0]

    fact_traces: list[float] = []

    def fact_scaled(gate, up):
        val = gain()
        fact_traces.append(val)
        return gate * up * val

    for val, want_traces in ((2.0, 1), (2.0, 1), (3.0, 2)):
        _GAIN[0] = val
        with generation.assumed("sm100"), generation.chosen(mx_quantize="rime"):
            got_f = jax.jit(lambda x: formats.MxFp8.gated(x, fact_scaled, out_dtype=jnp.bfloat16))(joined)
        np.testing.assert_array_equal(
            np.asarray(got_f.decoded(jnp.float32)), np.asarray(expected(joined, val).decoded(jnp.float32)))
        assert len(fact_traces) == want_traces, (val, fact_traces)
    with _facts.recording() as reads, generation.assumed("sm100"), generation.chosen(mx_quantize="rime"):
        jax.jit(lambda x: formats.MxFp8.gated(x, fact_scaled, out_dtype=jnp.bfloat16)).trace(joined)
    assert len(fact_traces) == 2, fact_traces
    assert any(question[0].endswith(".gain") for question in reads), reads

    # Neither cached programs nor cached refusals retain references to dropped activation closures.
    for stated in (True, False):
        made = (lambda gate, up: gate * up) if stated else (lambda gate, up: jnp.sort(gate, axis=-1) * up)
        held = weakref.ref(made)
        with generation.assumed("sm100"), generation.chosen(mx_quantize="rime"):
            jax.jit(lambda x, fn=made: formats.MxFp8.gated(x, fn, out_dtype=jnp.bfloat16)).trace(joined)
        del made
        gc.collect()
        assert held() is None

    # Captured concrete device array falls back cleanly to XLA with zero D2H copy during admission/tracing.
    device_gain = jnp.asarray(rng.uniform(0.5, 1.5, size=(128,)), jnp.float32)

    def with_gain(x):
        return formats.MxFp8.gated(x, lambda g, u: g * u * device_gain, out_dtype=jnp.bfloat16)

    with (jax.transfer_guard("disallow"), generation.assumed("sm100"),
          generation.chosen(mx_quantize="rime"), generation.routes() as routes):
        jax.jit(with_gain).trace(joined)
    assert any(r.choice == generation.Choice.MX_QUANTIZE and r.kernel == "xla" for r in routes), routes
    with generation.assumed("sm100"), generation.chosen(mx_quantize="rime"):
        fallback = jax.jit(with_gain)(joined)
    ref_gain = formats.MxFp8.quantized(
        (joined[..., :128] * joined[..., 128:] * device_gain).astype(jnp.bfloat16))
    np.testing.assert_array_equal(
        np.asarray(fallback.decoded(jnp.float32)), np.asarray(ref_gain.decoded(jnp.float32)))

