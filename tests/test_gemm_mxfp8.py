"""MXFP8 projection arithmetic, device selection and epilogue identity."""

import contextlib

import jax
import jax.numpy as jnp
import mx_matrix
import numpy as np
import pytest
from blockwise_matrix import step_operands
from generation_support import COMPILES_ON_CPU, INTERPRETS
from reference_error import (
    assert_as_exact,
    assert_fp32_reduction_bound,
    assert_within_roundings,
    with_gradients,
)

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
    taken in bf16 (`rounded_to`), fp32 but the up bank's, chain as the copies the recipe's quantization reads
    (MXFP8's in bf16, its codes decoded in bf16, row 21883; another's rounded in place), value and rows'
    gradient bitwise, each bank's gradient in its master's dtype, the copy's before its rounding."""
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
    # the copies the quantization reads, no copy of a bank made.
    from dew.nn.precision import rounded_operand

    gate, down = (each.astype(jnp.float32) * (1 + 2.0 ** -12) for each in (gate, down))
    masters = (gate, up, down)
    copy = jnp.bfloat16 if preset is MXFP8 else None

    def read(rows, gate, up, down):
        return projections.recipe_chain(rows, up, down, activation, out_dtype=jnp.bfloat16, gate=gate,
                                        group_sizes=sizes, rounded_to=jnp.bfloat16)

    def copied(rows, gate, up, down):
        return chained(rows, *(rounded_operand(each, jnp.bfloat16) if copy is None else each.astype(copy)
                               for each in (gate, up, down)))

    with generation.run_precision(preset), projection_role("experts"):
        (value, *gradients), (copied_value, *copied_gradients) = [
            jax.jit(with_gradients(form))(rows, *masters, cotangent) for form in (read, copied)]
    np.testing.assert_array_equal(np.asarray(value), np.asarray(copied_value))
    for mine, theirs, given in zip(gradients, copied_gradients, (rows, *masters), strict=True):
        assert mine.dtype == given.dtype, (mine.dtype, given.dtype)
        # A bf16 copy's gradient is the master's rounded to the copy, as its product stores it.
        seen = mine if copy is None else mine.astype(copy).astype(mine.dtype)
        np.testing.assert_array_equal(np.asarray(seen), np.asarray(theirs))


@pytest.mark.parametrize("preset", [MXFP8, FP8], ids=["mx", "blockwise"])
def test_a_gated_expert_chain_lands_its_rows_where_its_scatter_says(preset):
    """`projections.recipe_chain`'s `scatter`, a permutation of its rows, on a call no mesh splits: each
    row lands at its entry's row, value and gradients bitwise the chain's own rows placed there, where it
    returned them in expert order."""
    sizes = jnp.asarray((100, 156), jnp.int32)
    (rows, gate, up, down, cotangent), activation = _gated_experts(sizes)
    scatter = jnp.asarray(np.random.default_rng(30).permutation(rows.shape[0]), jnp.int32)

    def chained(rows, gate, up, down, scatter=None):
        return projections.recipe_chain(rows, up, down, activation, out_dtype=jnp.bfloat16, gate=gate,
                                        group_sizes=sizes, scatter=scatter)

    def landed(rows, gate, up, down):
        return jnp.zeros_like(chained(rows, gate, up, down)).at[scatter].set(chained(rows, gate, up, down))

    with generation.run_precision(preset), projection_role("experts"):
        ran = [jax.jit(with_gradients(form))(rows, gate, up, down, cotangent)
               for form in (lambda *operands: chained(*operands, scatter=scatter), landed)]
    for mine, theirs in zip(*ran, strict=True):
        np.testing.assert_array_equal(np.asarray(mine, np.float32), np.asarray(theirs, np.float32))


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


def test_a_hook_over_its_tiles_natural_places_reads_a_whole_side_as_it_lies():
    """An epilogue program adding a side that lies whole on its tile's rows and columns, applied over the
    tile's natural places (`hooks.apply`'s integer extents): the same values as over their index arrays, and
    no gather in its program, where the side was read back through an index array the size of the tile
    (about 2 GiB of them at a training step's grouped-gradient tiles)."""
    from dew._rime import hooks
    from dew.nn.programs import equations

    rows, columns = 64, 96
    lane, side = (jnp.asarray(np.random.default_rng(seed).standard_normal((rows, columns)), jnp.float32)
                  for seed in (31, 32))
    program = hooks.program(lambda tile, other: tile + other, 1,
                            [(jax.ShapeDtypeStruct(hooks.TILE, jnp.float32), ("rows", "columns"))],
                            ("rows", "columns"), jnp.float32, [jnp.float32])

    def natural(lane, side):
        return hooks.apply(program.text, [lane], [side], rows=rows, cols=columns)[0]

    def indexed(lane, side):
        return hooks.apply(program.text, [lane], [side], rows=jnp.arange(rows, dtype=jnp.int32)[:, None],
                           cols=jnp.arange(columns, dtype=jnp.int32)[None, :])[0]

    np.testing.assert_array_equal(np.asarray(jax.jit(natural)(lane, side)),
                                  np.asarray(jax.jit(indexed)(lane, side)))
    traced = jax.make_jaxpr(natural)(lane, side).jaxpr
    assert not [equation for equation in equations(traced) if equation.primitive is jax.lax.gather_p]
