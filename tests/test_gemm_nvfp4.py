"""`gemm.nvfp4_product` (row 3621): E2M1 codes and E4M3 block scales decoded exactly (`NvFp4.decoded`,
in the staged order), the deferred factor applied to the fp32 accumulator before the one rounding. Rows of
small integers keep every product and sum a route makes exact, so a product is held to its values' float64
product (`_held`)."""

import dataclasses
import faulthandler
import functools
import itertools

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest
from flax import linen as nn
from generation_support import COMPILES_ON_CPU
from jax.sharding import AbstractMesh, AxisType, NamedSharding, PartitionSpec
from kernel_compile import lowered_for
from low_precision_support import grouped_truth, nvfp4, routed
from model_support import saved_past_arguments

from dew.checkpoints import Checkpoints
from dew.nn import fake_quant
from dew.nn.dense import Dense
from dew.nn.kernels import axes, bits, formats, gemm, generation, mx_quantize, projections
from dew.nn.kernels.hooks import Hook, Side
from dew.nn.kernels.selection import KernelRefused
from dew.nn.numerics import DTYPE_PRESETS, FP8, NVFP4, LowPrecision, Numerics, projection_role
from dew.nn.precision import FP32_SUMS
from dew.quantization import QUANTIZATION, packed_values


def _ints(seed: int, *shape: int, low: int = -3, high: int = 4, dtype=jnp.float32) -> jax.Array:
    """Small integers of `shape` in `dtype`, seed `seed`'s: every product and sum of them exact."""
    return jnp.asarray(np.random.default_rng(seed).integers(low, high, size=shape), dtype)


def _held(matrix, values, rows, *, sizes=None, cotangent=None, gpu: str | None = "sm90", choice="nvfp4",
          kernel="packed", precision=None, **chosen):
    """`gemm.nvfp4_product` of `rows` by `matrix` (its groups `sizes`, else one matrix) on `choice`'s `kernel`
    for `gpu` (None: the process's own), declaring `precision`, held to its `values`' float64 product; given a
    `cotangent`, the rows' gradient to that product's transpose rounded once to bfloat16, the rows' dtype
    within the product."""
    grouped = None if sizes is None else jnp.asarray(sizes, jnp.int32)
    def product(x):
        # Interpreted as the GPU assumed, where one is; a CPU's own route where none is.
        return gemm.nvfp4_product(x, matrix, grouped, out_dtype=jnp.float32, precision=precision,
                                  interpret_on_cpu=gpu is not None)

    out, gradient = routed(product, rows, cotangent=cotangent, gpu=gpu, choice=choice, kernel=kernel,
                           **chosen)
    counts = None if sizes is None else np.asarray(sizes)
    np.testing.assert_array_equal(np.asarray(out, np.float64), grouped_truth(rows, values, counts))
    if cotangent is not None:
        transposed = grouped_truth(cotangent, np.swapaxes(values, -1, -2), counts)
        want = jnp.asarray(transposed, jnp.float32).astype(jnp.bfloat16)
        np.testing.assert_array_equal(np.asarray(gradient, np.float32), np.asarray(want, np.float32))


def nvfp4_bank(seed: int, groups: int, depth: int, width: int) -> tuple[formats.NvFp4, np.ndarray]:
    """A bank of `groups` NVFP4 matrices (`nvfp4`'s each, its own tensor scale, row 4516) as one
    `formats.NvFp4` (`[groups, depth, width]`), and its values."""
    matrices = [nvfp4(seed + group, depth, width, scale=2.0 ** -group) for group in range(groups)]
    codes = jnp.stack([matrix.codes() for matrix, _ in matrices])
    scales = jnp.stack([matrix.block_scales.T for matrix, _ in matrices])
    bank = formats.NvFp4.of(codes, scales,
                            jnp.asarray([2.0 ** -group for group in range(groups)], jnp.float32))
    return bank, np.stack([values for _, values in matrices])


def _nibbles(words) -> np.ndarray:
    """Each of `words`' (`[..., n]` uint32) eight 4-bit codes, code `i` at bits `4i`: `[..., 8 n]`."""
    words = np.asarray(words)
    return ((words[..., None] >> (4 * np.arange(8, dtype=np.uint32))) & 15).reshape(*words.shape[:-1], -1)


def test_an_nvfp4_matrix_holds_its_codes_in_their_own_depth_order():
    """`formats.NvFp4.quantized` against the tile's own codes (`bits.nvfp4_coded`): its block scales and
    tensor scale, its words K-major in OCP's natural order (word w's code i the depth 8w + i, at bits 4i),
    and `NvFp4.codes` their values in depth order."""
    x = jnp.asarray(np.random.default_rng(5).standard_normal((256, 64)), jnp.float32)
    matrix = formats.NvFp4.quantized(x)
    codes, scales, scale = bits.nvfp4_coded(x)
    codes = np.asarray(codes, np.uint8)
    np.testing.assert_array_equal(np.asarray(matrix.codes()),
                                  codes.view(ml_dtypes.float4_e2m1fn).astype(np.float32))
    np.testing.assert_array_equal(_nibbles(matrix.words), codes.T)
    np.testing.assert_array_equal(np.asarray(matrix.scales.T, np.float32), np.asarray(scales, np.float32))
    assert float(matrix.scale) == float(scale)
    assert matrix.words.shape == (64, 256 // 8)

    # NVFP4, ternary, and window packings share Rime's single validated Packing codec (row 20652).
    import rime as _rime

    from dew._rime.composites.gemm import packing
    from dew.nn.kernels._gemm.ternary import TERNARY_PACKING
    from dew.nn.kernels._gemm.window import WINDOW_PACKING

    assert _rime.packing_parse(gemm.NVFP4_PACKING) == (16, 2, [(4, 1, 0)])
    assert _rime.packing_parse(TERNARY_PACKING)[0] == formats.TERNARY_GROUP
    assert len(_rime.packing_parse(WINDOW_PACKING)[2]) == 2
    with pytest.raises(ValueError):
        packing(16, 2, (4, 1, 0), (4, 1, 1))

    # Compiled `sm103` dense and grouped packed NVFP4 GEMMs through `_nvfp4_read` must still hit
    # Rime's paired `scaled_e2m1` hardware decode (`E2M1` + `HFMA2` in SASS) with zero spills.
    from dew.nn.kernels import assembled, sass

    dense_mat, _ = nvfp4(8, 512, 128, scale=0.25)
    grp_bank, _ = nvfp4_bank(11, 4, 512, 128)
    x_dense = jax.ShapeDtypeStruct((256, 512), jnp.bfloat16)
    x_grp = jax.ShapeDtypeStruct((1024, 512), jnp.bfloat16)
    grp_sizes = jax.ShapeDtypeStruct((4,), jnp.int32)
    with (generation.assumed("sm103"), jax.default_device(generation.compile_only_gpus("sm103")[0]),
          generation.chosen(nvfp4="packed", grouped_matmul="rime")):
        dense_exe = jax.jit(lambda a: gemm.nvfp4_product(a, dense_mat, out_dtype=jnp.bfloat16)).lower(
            x_dense).compile()
        grp_exe = jax.jit(lambda a, s: gemm.rime_read(
            a, grp_bank.words, s, grp_bank.scales, read=gemm.NVFP4_READ, dense=False,
        )).lower(x_grp, grp_sizes).compile()
    for tag, exe in (("dense", dense_exe), ("grouped", grp_exe)):
        entries = [
            (b, elf)
            for b, elf in assembled.carried_entries(exe.runtime_executable().carried_thunks())
            if b.kind == "rime" and ("gemm" in b.kernel or "gmm" in b.kernel)
        ]
        assert entries, tag
        for binary, elf in entries:
            assert binary.frame == 0, (tag, binary)
            listing = sass.sass_listing(elf)
            assert listing is not None and "E2M1" in listing and "HFMA2" in listing, (tag, binary)


ROUTES = [(None, "nvfp4", "xla", jnp.bfloat16), ("sm80", "nvfp4", "packed", jnp.float32),
          ("sm90", "nvfp4", "packed", jnp.float32)]
"""A matrix's routes: XLA's decoded product (a CPU's) and the packed kernel on an A100 and an H100."""


@pytest.mark.parametrize(("gpu", "choice", "kernel", "dtype"), ROUTES,
                         ids=[f"{gpu or 'cpu'}-{kernel}" for gpu, _, kernel, _ in ROUTES])
def test_an_nvfp4_product_and_its_rows_gradient_are_its_values_on_each_route(gpu, choice, kernel, dtype):
    """`gemm.nvfp4_product` and the rows' gradient (an fp32 cotangent beside the matrix's codes), each
    one compiled program on its route; the packed kernel decodes each stage in place (row 3621).
    Uninterpreted on a CPU, the packed launch's branch CUDA's alone (`gemm._dispatched`), the product is
    XLA's: the launch had raised "Only interpret mode is supported on CPU backend" (row 8492)."""
    matrix, values = nvfp4(8, 512, 128, scale=0.25)
    rows, cotangent = _ints(9, 96, 512, dtype=dtype), _ints(10, 96, 128, low=-2, high=3)
    decoded = {"nvfp4": "xla"} if choice == "grouped_matmul" else {}
    _held(matrix, values, rows, cotangent=cotangent, gpu=gpu, choice=choice, kernel=kernel, **decoded)
    if kernel == "packed":
        out, _ = routed(lambda x: gemm.nvfp4_product(x, matrix, out_dtype=jnp.float32), rows, gpu=gpu,
                        choice="nvfp4", kernel="packed")
        np.testing.assert_array_equal(np.asarray(out, np.float64), grouped_truth(rows, values))


BANK_CELLS = [("sm80", "packed", (40, 0, 72, 24)), ("sm80", "xla", (0, 0, 0, 0)),
              ("sm90", "packed", (0, 0, 0, 0)), ("sm90", "xla", (40, 0, 72, 24))]
"""Each GPU on each route, at ragged or empty groups by turns: every pair of a GPU, a route and the groups
meets in some cell (a covering of their pairs), 4 cells where their product took 8."""


@pytest.mark.parametrize(("generation_name", "kernel", "sizes"), BANK_CELLS,
                         ids=[f"{g}-{k}-{'empty' if not any(z) else 'ragged'}" for g, k, z in BANK_CELLS])
def test_an_nvfp4_banks_grouped_product_is_its_values_product(generation_name, kernel, sizes):
    """`gemm.nvfp4_product` (row 4516: each expert its own tensor scale), one group empty, rows past the
    groups; the packed walk, once suspected of hanging there, walks."""
    faulthandler.dump_traceback_later(240, exit=True)
    bank, values = nvfp4_bank(11, 4, 512, 128)
    _held(bank, values, _ints(12, 140 if sum(sizes) else 0, 512), sizes=sizes, gpu=generation_name,
          kernel=kernel)
    faulthandler.cancel_dump_traceback_later()


@pytest.mark.parametrize("kernel", ["packed", "xla"])
@pytest.mark.parametrize("grouped", [False, True])
def test_an_nvfp4_matrix_of_no_whole_stages_multiplies_as_its_values(kernel, grouped):
    """`NvFp4.of` holds a depth of no whole stages (here a stage and a block, 272; gpt-oss's 2880) to the
    next in zero codes under zero scales, its own its `depth` (`shape`, `codes`): its product and the rows'
    gradient, packed (its rows held to its words' depth) or decoded, a matrix's or a bank's, are its
    values'. Such a matrix was refused (`formats.unstaged`), a load decoding it dense."""
    matrix, values = nvfp4_bank(13, 2, 272, 128) if grouped else nvfp4(13, 272, 128, scale=0.5)
    assert matrix.shape[-2:] == (272, 128) and matrix.codes().shape[-2:] == (272, 128), matrix.shape
    sizes = (40, 56) if grouped else None
    rows, cotangent = _ints(14, 96, 272), _ints(15, 96, 128, low=-2, high=3)
    _held(matrix, values, rows, sizes=sizes, cotangent=cotangent, gpu="sm90", kernel=kernel)


@pytest.mark.parametrize("dtype, split", [
    (jnp.float32, False), (jnp.bfloat16, False),
    pytest.param(jnp.bfloat16, True, marks=pytest.mark.mesh(devices=2)),
])
def test_an_nvfp4_products_input_gradient_keeps_its_cotangents_precision(dtype, split):
    """A gathered matrix sums routes before rounding. Token 3's first two contributions
    are +1 and -511/512 in different routes. The others cancel within each product.
    """
    weights = jnp.ones((256, 128), jnp.float32)
    dy = jnp.zeros((8, 128), jnp.float32).at[:, 0].set(1.0).at[:, 1].set(-511 / 512)
    dy = dy.at[0, 1].set(0).at[2, 0].set(0)
    rows = jnp.broadcast_to(jnp.arange(4, dtype=dtype)[:, None], (4, 256))
    table = jnp.asarray([3, 2, 3, 0, 2, 3, 3, 2], jnp.int32)
    expected = np.broadcast_to(np.array([1, 0, 3, 3])[:, None] / 512, rows.shape)

    @jax.jit
    def run(x, matrix, picks, cotangent):
        def product(tokens):
            return gemm.gemm(tokens, matrix, gather=picks, compute=jnp.bfloat16, out_dtype=jnp.float32,
                             precision=jax.lax.Precision.DEFAULT, interpret_on_cpu=True)

        out, pull = jax.vjp(product, x)
        return out, pull(cotangent)[0]

    matrices = (formats.NvFp4.quantized(weights), formats.MxFp8Bank.of(weights))
    mesh = jax.make_mesh((2 if split else 1,), ("data",), axis_types=(AxisType.Explicit,))
    routes = ({"nvfp4": "xla", "grouped_matmul": "xla"} if split else
              {"nvfp4": "packed", "grouped_matmul": "rime"})
    with jax.set_mesh(mesh), generation.assumed("sm90"), generation.chosen(**routes):
        placement = PartitionSpec("data") if split else PartitionSpec()
        x, picks, cotangent = (jax.device_put(value, placement) for value in (rows, table, dy))
        for matrix in matrices:
            held = jax.device_put(matrix, NamedSharding(mesh, PartitionSpec()))
            # A sharded table can route a replicated source as well as disjoint token shards.
            source = jax.reshard(x, PartitionSpec()) if split and isinstance(matrix, formats.MxFp8Bank) else x
            out, gradient = run(source, held, picks, cotangent)
            assert gradient.sharding.is_equivalent_to(source.sharding, source.ndim)
            reference = np.asarray(rows, np.float32)[np.asarray(table), :128] * 256
            np.testing.assert_array_equal(np.asarray(out), reference)
            np.testing.assert_array_equal(np.asarray(gradient, np.float32), expected)


SPANS = ((5, 70), (130, 161))
"""Output columns read apart (row 15047): spans cutting the formats' 64-column tiles, 96 columns in all, no
whole tile of them."""


@pytest.mark.parametrize("columned", [False, True], ids=["a-scale-an-expert", "a-scale-a-column"])
def test_an_nvfp4_product_declaring_a_dot_algorithm_computes_it_over_its_values(columned):
    """A product declaring a dot algorithm, which the packed kernel's arithmetic is not: XLA's product of the
    bank decoded under that algorithm, each expert's tensor scale (one an expert, or one a column of each)
    and the decode's owed 2^8 applied to its sums, the product and the rows' gradient its values' (row
    21582); the packed kernel named for it refuses it, its declared arithmetic no packed read's. Declared
    half sums are the product's: sums past FP16's largest, finite by default, are not under them."""
    algorithm = jax.lax.DotAlgorithmPreset.F32_F32_F32
    bank, values = nvfp4_bank(16, 4, 512, 128)
    if columned:
        scale = jnp.exp2(-jnp.arange(4.0)[:, None] + jnp.arange(128) % 5 - 2.0)
        values = values * np.asarray(scale / jnp.asarray(bank.scale)[:, None], np.float64)[:, None, :]
        bank = dataclasses.replace(bank, scale=scale.astype(jnp.float32))
    sizes = (40, 0, 72, 24)
    rows, cotangent = _ints(17, 140, 512, dtype=jnp.bfloat16), _ints(18, 140, 128, low=-2, high=3)
    _held(bank, values, rows, sizes=sizes, cotangent=cotangent, kernel="xla", precision=algorithm)
    product = functools.partial(gemm.nvfp4_product, matrix=bank, group_sizes=jnp.asarray(sizes, jnp.int32),
                                out_dtype=jnp.float32, precision=algorithm, interpret_on_cpu=True)
    with generation.assumed("sm90"), generation.routes() as routes:
        jax.eval_shape(product, rows)
    assert {route.kernel for route in routes if route.choice == "nvfp4"} == {"xla"}, routes
    with (generation.assumed("sm90"), generation.chosen(nvfp4="packed"),
          pytest.raises(KernelRefused) as refused):
        jax.eval_shape(product, rows)
    assert (refused.value.choice, refused.value.kernel, refused.value.first.code) == (
        "nvfp4", "packed", "precision")
    # Half sums declared are the product's own: sums past FP16's largest are no finite ones under them.
    widest = formats.NvFp4.of(jnp.full((512, 128), 6.0), jnp.ones((32, 128), jnp.float8_e4m3fn), 1.0)
    large = jnp.full((8, 512), 2.0 ** 14, jnp.bfloat16)
    assert np.isfinite(gemm.nvfp4_product(large, widest, out_dtype=jnp.float32)).all()
    with jax.default_matmul_precision(FP32_SUMS):
        half = gemm.nvfp4_product(large, widest, out_dtype=jnp.float32,
                                  precision=jax.lax.DotAlgorithmPreset.F16_F16_F16)
    assert not np.isfinite(half).any()


def test_a_product_declaring_half_products_multiplies_an_nvfp4_matrixs_values_not_its_codes():
    """Declared half products (F16_F16_F16) multiply an NVFP4 matrix's values, its tensor scale in them: a
    code of one under a block scale of one and a tensor scale of 0.1 is FP16's 0.1 in the product and in the
    rows' gradient, as a Dense in fp32 declaring them takes it, where its codes' product scaled after its sums
    is fp32's 0.1 (row 21602)."""
    half = jax.lax.DotAlgorithmPreset.F16_F16_F16
    matrix = formats.NvFp4.of(jnp.ones((16, 8)), jnp.ones((1, 8), jnp.float8_e4m3fn), 0.1)
    one = jnp.zeros((2, 16), jnp.float32).at[:, 0].set(1.0)
    picked = jnp.zeros((2, 8), jnp.float32).at[:, 0].set(1.0)

    def product(x, precision=half):
        return gemm.nvfp4_product(x, matrix, out_dtype=jnp.float32, precision=precision)

    np.testing.assert_array_equal(np.asarray(product(one, None)), np.float32(0.1))
    # As an accelerator sums fp32 products under a stated algorithm, where a test CPU's wide arithmetic sums
    # them in float64 whatever it states (`dew.nn.precision.FP32_SUMS`).
    with jax.default_matmul_precision(FP32_SUMS):
        halves, pull = jax.vjp(product, one)
        layer = Dense(8, dtype=jnp.float32, use_bias=False, precision=half)
        held = layer.apply({QUANTIZATION: {"kernel": matrix}}, one)
        moved = pull(picked)[0]
    for found in (halves, held, moved[:, :1]):
        np.testing.assert_array_equal(np.asarray(found), np.float32(np.float16(0.1)))


DECLARED_MATRICES = {
    "nvfp4": lambda depth, width: nvfp4(21626, depth, width, scale=0.25)[0],
    "ternary": lambda depth, width: formats.TernaryWeights.of(np.ones((depth, width), np.float32),
                                                              scale=1.0),
    "window": lambda depth, width: formats.Bf16Window.of(np.ones((depth, width), jnp.bfloat16)),
    "fp8": lambda depth, width: formats.Fp8Bank(np.ones((width, depth), ml_dtypes.float8_e4m3fn),
                                                np.full((depth // 128, width), 0.5, np.float32)),
    "mxfp8": lambda depth, width: formats.MxFp8Bank.of(np.ones((depth, width), np.float32)),
}
"""Packed matrices `[depth, width]` of each format a product declaring an arithmetic multiplies by value."""


@pytest.mark.parametrize("declared", [True, False], ids=["declared", "default"])
@pytest.mark.parametrize("fmt", DECLARED_MATRICES)
def test_a_packed_product_holds_its_matrix_packed_across_its_derivative(fmt, declared):
    """`gemm.gemm` of a packed matrix holds it packed across its derivative, declaring an arithmetic its own
    product does not compute (F32_F32_F32) or at its default one: its own product its codes, and a call it
    does not take (a declared one's, an FP8 release's or an MXFP8 bank's, a window's under fp32 rows) the
    matrix's values made inside the product and again inside its derivative. The derivative saves no array
    of its values, which a scanned run training adapters over a frozen packed layer stacked for every layer
    (rows 14220, 21626, 21651); its planes, a byte or less a value, are all it holds. An FP8 or MXFP8 bank's
    call does so in every form, several outputs too, which no packed product takes."""
    depth, width = 256, 128
    wide = fmt == "window" and not declared
    matrix = DECLARED_MATRICES[fmt](depth, width)
    rows = _ints(21626, 8, depth, dtype=jnp.float32 if wide else jnp.bfloat16)
    forms = [{}, {"out_dtypes": (jnp.float32,)}] if fmt in ("fp8", "mxfp8") else [{}]
    for form in forms:
        def product(rows, form=form):
            return gemm.gemm(rows, matrix, None, out_dtype=jnp.float32,
                             precision=jax.lax.DotAlgorithmPreset.F32_F32_F32 if declared else None, **form)

        held = [aval for aval in saved_past_arguments(product, rows)
                if aval.size >= depth * width and jnp.dtype(aval.dtype).itemsize > 1]
        assert not held, (form, held)


@pytest.mark.parametrize("fmt", ["window", "fp8", "mxfp8"])
def test_a_layer_decoding_its_packed_kernel_holds_it_packed_across_its_derivative(fmt):
    """A `Dense` over a packed kernel its own product does not take (an FP8 release's, an MXFP8 bank's, a
    window under fp32 rows) multiplies the kernel's values made inside its product and again inside its
    derivative (`Dense._over_values`), as `gemm.gemm` does: the derivative saves no array of them (row 21651),
    of its whole call or of some of its columns (`Dense.read_columns`)."""
    depth, width = 256, 128
    dtype = jnp.float32 if fmt == "window" else jnp.bfloat16
    layer = Dense(width, use_bias=False, dtype=dtype)
    held = {QUANTIZATION: {"kernel": DECLARED_MATRICES[fmt](depth, width)}}
    rows = _ints(21651, 8, depth, dtype=dtype)
    for read in ({}, {"method": "read_columns", "spans": [(0, 64)], "form": None}):
        def product(rows, read=read):
            return layer.apply(held, rows, **read)

        saved = [aval for aval in saved_past_arguments(product, rows)
                 if aval.size >= depth * 64 and jnp.dtype(aval.dtype).itemsize > 1]
        assert not saved, (read, saved)


STACKED_HELD = {
    "window": formats.Bf16Window.of,
    "fp8": lambda bank: formats.Fp8Bank(np.swapaxes(bank, -1, -2).astype(ml_dtypes.float8_e4m3fn),
                                        np.ones((*bank.shape[:-2], bank.shape[-2] // 128, bank.shape[-1]),
                                                np.float32)),
    "mxfp8": lambda bank: formats.MxFp8Bank.of(bank.astype(np.float32)),
}
"""Each packed format a call at a layer holds (`declared.held_gemm`), of a layer's integer bank `[groups,
depth, width]`, exactly: a window under fp32 rows, which its window product does not take, an FP8 release's
or an MXFP8 bank's under bf16 rows."""


@COMPILES_ON_CPU
@pytest.mark.parametrize("fmt", STACKED_HELD)
def test_a_stacked_packed_matrix_at_a_layer_decodes_that_layers_matrices_alone(fmt):
    """`gemm.gemm` of a stack of packed matrices at `layer` whose own product does not take the call
    (`STACKED_HELD`) reads that layer's first matrices, one a group, as the stack of their weights does at it
    (`grouped_rows.layer_matrices`), its paired stack's alike and as it lies beside them, the matrices not
    square, forward and back, and decodes those alone, never the stack (row 21685): compiled for a B300
    (`sm103`, compile-only), forward and backward, no instruction but the given stack holds as many values as
    it holds weights."""
    from dew.telemetry import hlo

    layers, groups, depth, width = 8, 3, 256, 128
    sizes, at = jnp.asarray([4, 2], jnp.int32), jnp.int32(5)
    weights = _ints(21685, layers, groups, depth, width, dtype=jnp.bfloat16)
    # A scanned load's stack: each layer's bank encoded alone, its planes stacked.
    matrix = jax.tree.map(lambda *planes: np.stack(planes), *(
        STACKED_HELD[fmt](np.asarray(bank)) for bank in weights))
    rows = _ints(21686, 6, depth, dtype=jnp.float32 if fmt == "window" else jnp.bfloat16)
    pair = _ints(21687, layers, groups, depth, width, dtype=jnp.bfloat16)
    cotangents = (_ints(21688, 6, width), _ints(21689, 6, width))

    def product(rows, matrix):
        return gemm.gemm(rows, matrix, sizes, layer=at, out_dtype=jnp.float32)

    def paired(rows, pair, matrix):
        return gemm.gemm(rows, matrix, sizes, paired=pair, layer=at, out_dtype=jnp.float32,
                         out_dtypes=(jnp.float32, jnp.float32))

    def pulled(matrix):
        out, pull = jax.vjp(functools.partial(paired, matrix=matrix), rows, pair)
        return out, pull(cotangents)

    np.testing.assert_array_equal(np.asarray(product(rows, matrix)), np.asarray(product(rows, weights)))
    jax.tree.map(np.testing.assert_array_equal, pulled(matrix), pulled(weights))

    def step(rows, matrix):
        return jax.grad(lambda rows: jnp.sum(product(rows, matrix)))(rows)

    planes = jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(np.shape(leaf), np.asarray(leaf).dtype), matrix)
    given = (jax.ShapeDtypeStruct(rows.shape, rows.dtype), planes)
    with generation.chosen(grouped_matmul="xla"):
        compiled = lowered_for(step, given, "sm103").compile()
    module, = hlo.compiled_modules(compiled)
    stack = layers * groups * depth * width
    assert not [op.name for op in hlo.instructions(module)
                if op.opcode != "parameter" and np.prod(op.proto.shape.dimensions) >= stack]


@pytest.mark.parametrize("fmt", ["fp8", "mxfp8"])
def test_a_scanned_stack_decoding_packed_kernels_holds_no_layers_values_for_its_backward(fmt):
    """A stack of layers scanned over (`nn.scan`), each over a packed kernel its product decodes
    (`Dense._over_values`), differentiated by its input, compiled: for six more layers its temporaries grow by
    what its forward's do and less than one decoded matrix besides, where the scan's residuals held every
    layer's values, a decoded matrix a layer (row 21651). What its forward holds a layer is its backend's."""
    depth = width = 512
    rows = _ints(21651, 8, depth, dtype=jnp.bfloat16)

    class Layer(nn.Module):
        @nn.compact
        def __call__(self, x, _):
            return Dense(width, use_bias=False, dtype=jnp.bfloat16, name="proj")(x), None

    def temporaries(layers: int) -> np.ndarray:
        stacked = jax.tree.map(lambda leaf: jnp.asarray(np.stack([np.asarray(leaf)] * layers)),
                               DECLARED_MATRICES[fmt](depth, width))
        stack = nn.scan(Layer, variable_axes={QUANTIZATION: 0}, length=layers)()

        def loss(x, kernels):
            out, _ = stack.apply({QUANTIZATION: {"proj": {"kernel": kernels}}}, x, None)
            return jnp.sum(out.astype(jnp.float32))

        sizes = []
        for run in (loss, jax.grad(loss)):
            stats = jax.jit(run).lower(rows, stacked).compile().memory_analysis()
            assert stats is not None
            sizes.append(stats.temp_size_in_bytes)
        return np.array(sizes)

    forward, backward = temporaries(8) - temporaries(2)
    assert backward - forward < depth * width * 2, (forward, backward)


@pytest.mark.parametrize("columned", [False, True], ids=["a-scale-a-matrix", "a-scale-a-column"])
@pytest.mark.parametrize("kernel", ["packed", "xla"])
def test_an_nvfp4_matrixs_columns_multiply_as_its_products_columns(kernel, columned):
    """`NvFp4.columns` over `SPANS` cutting tiles: those columns' values, and their product theirs, the
    narrower matrix padded to whole tiles and trimmed by the packed kernel (row 15047)."""
    matrix, _ = nvfp4(31, 512, 192, scale=0.25)
    if columned:
        matrix = dataclasses.replace(matrix, scale=jnp.exp2(jnp.arange(192) % 7 - 3.0).astype(jnp.float32))
    kept = matrix.columns(SPANS)
    assert kept.shape == (512, 96) and kept.columned == columned
    whole = np.asarray(packed_values(matrix), np.float64)
    values = np.concatenate([whole[:, start:end] for start, end in SPANS], -1)
    np.testing.assert_array_equal(np.asarray(packed_values(kept), np.float64), values)
    _held(kept, values, _ints(32, 40, 512), kernel=kernel)


@pytest.mark.parametrize("grouped", [False, True], ids=["matrix", "bank"])
@pytest.mark.parametrize("kernel", ["packed", "xla"])
def test_nvfp4_members_side_by_side_are_their_products_apart(kernel, grouped):
    """`NvFp4.columned`: gate and up projections with their own tensor scales fused into one matrix
    (row 13743: a ModelOpt source's fused experts); a scale of neither form is refused."""
    experts = 3 if grouped else 1
    drawn = [nvfp4_bank(21 + member, experts, 512, 128) for member in range(2)]
    # Each member's own tensor scales, five binades apart from the other's.
    members = [dataclasses.replace(bank, scale=jnp.asarray(bank.scale) * 2.0 ** (5 * member))
               for member, (bank, _) in enumerate(drawn)]
    values = np.concatenate([held * 2.0 ** (5 * member) for member, (_, held) in enumerate(drawn)], axis=-1)
    fused = formats.NvFp4(jnp.concatenate([bank.words for bank in members], axis=-2),
                          jnp.concatenate([bank.scales for bank in members], axis=-2),
                          jnp.concatenate([jnp.repeat(jnp.asarray(bank.scale)[..., None], 128, axis=-1)
                                           for bank in members], axis=-1))
    assert fused.columned and fused.checked() is fused
    if not grouped:
        fused, values = jax.tree.map(lambda leaf: leaf[0], fused), values[0]
    inner = {} if kernel == "packed" else {"grouped_matmul": "xla"}
    _held(fused, values, _ints(13743, 96, 512), sizes=(40, 0, 56) if grouped else None, kernel=kernel,
          **inner)
    with pytest.raises(ValueError):
        dataclasses.replace(fused, scale=jnp.ones((7,), jnp.float32)).checked()


@pytest.mark.parametrize("held", ["one column's block scales", "sixteen columns' block scales",
                                  "block scales of half its depth", "int32 words", "uint8 block scales"])
def test_an_nvfp4_matrix_whose_planes_describe_no_matrix_is_refused(held):
    """`NvFp4.checked`, which every product reading its words passes (`admitted`): a matrix's words and block
    scales of one matrix, its columns and its depth, in uint32 and E4M3, else refused before any product
    reads them, as one column's block scales `[1, 32]`, which a decode broadcast across its 128 columns
    (row 21756)."""
    bank, _ = nvfp4_bank(21756, 1, 512, 128)
    matrix = jax.tree.map(lambda leaf: leaf[0], bank)
    assert matrix.checked() is matrix
    other = {"one column's block scales": lambda: dataclasses.replace(matrix, scales=matrix.scales[:1]),
             "sixteen columns' block scales": lambda: dataclasses.replace(matrix, scales=matrix.scales[:16]),
             "block scales of half its depth": lambda: dataclasses.replace(matrix,
                                                                         scales=matrix.scales[:, :16]),
             "int32 words": lambda: dataclasses.replace(
                 matrix, words=jax.lax.bitcast_convert_type(matrix.words, jnp.int32)),
             "uint8 block scales": lambda: dataclasses.replace(
                 matrix, scales=jax.lax.bitcast_convert_type(matrix.scales, jnp.uint8))}[held]()
    with pytest.raises(ValueError):
        other.checked()


def a_gathered_packed_nvfp4_bank_is_its_values_product():
    """`gemm.gemm`'s `gather` (a mixture of experts' tokens read where they lie) on Hopper's packed NVFP4
    route, Rime's GEMM reading the bank's words where they lie (row 14111: a launch failed its layout's
    inference on a GH200). Run by tests/test_gpu_gemm.py's cells."""
    bank, values = nvfp4_bank(14, 4, 512, 128)
    rng = np.random.default_rng(15)
    tokens = jnp.asarray(rng.integers(-3, 4, size=(60, 512)), jnp.bfloat16)
    table = jnp.asarray(rng.integers(0, 60, 136), jnp.int32)
    sizes = np.asarray([40, 0, 72, 24])
    with generation.chosen(nvfp4="packed"):
        got = jax.jit(lambda x: gemm.gemm(x, bank, jnp.asarray(sizes, jnp.int32), out_dtype=jnp.float32,
                                          gather=table))(tokens)
    truth = grouped_truth(np.asarray(tokens)[np.asarray(table)], values, sizes)
    np.testing.assert_array_equal(np.asarray(got), truth.astype(np.float32))


@pytest.mark.parametrize("kernel", ["packed", "xla"])
def test_gemm_takes_an_nvfp4_bank_as_its_matrix(kernel):
    """`gemm.gemm` (row 4516: moe's projection seam, no branch of its own): bias epilogue on the fp32
    sums before the one rounding; under `kernel` the packed kernel's producer gathers the rows; a prologue
    it cannot take refused."""
    faulthandler.dump_traceback_later(240, exit=True)
    bank, values = nvfp4_bank(14, 4, 512, 128)
    rng = np.random.default_rng(15)
    tokens = jnp.asarray(rng.integers(-3, 4, size=(60, 512)), jnp.float32)
    table = jnp.asarray(rng.integers(0, 60, 136), jnp.int32)
    slots = jnp.asarray(rng.permutation(136), jnp.int32)
    sizes = np.asarray([40, 0, 72, 24])
    bias = jnp.asarray(rng.integers(-2, 3, size=(4, 128)), jnp.float32)

    def plus(acc, b):
        return acc + b

    with generation.assumed("sm90"), generation.chosen(nvfp4=kernel):
        got = gemm.gemm(tokens, bank, jnp.asarray(sizes, jnp.int32), out_dtype=jnp.float32, gather=table,
                        scatter=slots, epilogue=Hook(plus, (Side(bias, ("groups", "columns")),)),
                        interpret_on_cpu=True)
        with pytest.raises(ValueError):
            gemm.gemm(tokens, bank, jnp.asarray(sizes, jnp.int32), out_dtype=jnp.float32,
                      prologue=Hook(lambda x: x))
    faulthandler.cancel_dump_traceback_later()
    truth = (grouped_truth(np.asarray(tokens)[np.asarray(table)], values, sizes)
             + np.repeat(np.asarray(bias, np.float64), sizes, axis=0))
    placed = np.zeros_like(truth)
    placed[np.asarray(slots)] = truth
    np.testing.assert_array_equal(np.asarray(got, np.float64), placed)


@pytest.mark.parametrize(("choice", "kernel", "gathered", "held"), [
    ("nvfp4", "packed", False, 4), ("nvfp4", "packed", True, 4), ("nvfp4", "xla", True, 4),
    ("nvfp4", "packed", False, 1), ("nvfp4", "xla", False, 1),
    ("nvfp4", "packed", False, 3), ("nvfp4", "xla", False, 3),
    ("grouped_matmul", "rime", True, 1), ("grouped_matmul", "xla", False, 3)])
def test_a_stack_of_packed_banks_reads_only_the_selected_layers_experts(choice, kernel, gathered, held):
    """Scanned layers stride over all stored experts and multiply only the participating ones.
    Two routes can share one matrix or read two of three. Check the pullback and unrouted rows.
    """
    def expert_bank(layer):
        matrix, values = nvfp4_bank(20 + 4 * layer, held, 256, 128)
        if choice == "grouped_matmul":
            return formats.MxFp8Bank.of(jnp.asarray(values, jnp.bfloat16))
        return matrix

    banks = list(map(expert_bank, range(3)))
    stack = jax.tree.map(lambda *fields: jnp.stack(fields), *banks)
    sizes = jnp.asarray([40, 0, 56, 24] if held == 4 else [40, 56], jnp.int32)
    rows, cotangent = _ints(21, 128, 256), _ints(22, 128, 128)
    table = jnp.asarray(np.random.default_rng(23).integers(0, 100, 128), jnp.int32) if gathered else None

    def pulled(rows, matrix, layer=None):
        def product(x):
            return gemm.gemm(x, matrix, sizes, gather=table, layer=layer, compute=jnp.bfloat16,
                             out_dtype=jnp.float32, precision=jax.lax.Precision.DEFAULT,
                             interpret_on_cpu=True)

        out, pull = jax.vjp(product, rows)
        return out, pull(cotangent)[0]

    with generation.assumed("sm90"), generation.chosen(**{choice: kernel}), generation.routes() as routes:
        # One program for the stack at a traced layer and one for a bank, each run at every layer: three eager
        # traces of the interpreted kernel a layer ran past a group's target (row 12471's file).
        stacked = jax.jit(lambda layer: pulled(rows, stack, layer))
        alone = jax.jit(lambda bank: pulled(rows, bank))
        for layer, bank in enumerate(banks):
            read = bank if held != 3 else jax.tree.map(lambda leaf: leaf[:2], bank)
            got, want = stacked(jnp.asarray(layer)), alone(read)
            for got_leaf, want_leaf in zip(got, want, strict=True):
                assert np.asarray(got_leaf).tobytes() == np.asarray(want_leaf).tobytes(), layer
            if held != 4:
                assert np.any(np.asarray(got[0])[:96]) and not np.any(np.asarray(got[0])[96:]), layer
    assert {route.kernel for route in routes if route.choice == choice} == {kernel}, routes


@pytest.mark.parametrize("columned", [False, True], ids=["scale a matrix", "scale a column"])
def test_an_nvfp4_bank_of_no_experts_multiplies_no_rows(columned):
    """`factored`'s `groups`, each row taking its group's scale where there is none (the factor
    reshaped to `[0, -1]` raised)."""
    scale = jnp.zeros((0, 128) if columned else (0,), jnp.float32)
    bank = formats.NvFp4(jnp.zeros((0, 128, 64), jnp.uint32), jnp.zeros((0, 128, 32), jnp.float8_e4m3fn),
                         scale)
    assert bank.checked().columned == columned
    with generation.chosen(nvfp4="xla"):
        out, pull = jax.vjp(lambda rows: gemm.nvfp4_product(rows, bank, jnp.zeros((0,), jnp.int32),
                                                            out_dtype=jnp.float32), jnp.zeros((0, 512)))
        (grad,) = pull(jnp.zeros((0, 128), jnp.float32))
    assert out.shape == (0, 128) and grad.shape == (0, 512)


def test_a_columned_nvfp4_linear_binds_as_a_dense_kernel():
    """`quantized_loads.with_banks` binds `NvFp4.columned` (row 13743) by its matrix's rank, not its
    scale's; a packed matrix of another rank is refused by name."""
    from dew.interop.quantized_loads import with_banks
    from dew.interop.streaming import WeightLayout

    bank, _ = nvfp4_bank(31, 1, 512, 128)
    dense = jax.tree.map(lambda leaf: leaf[0], dataclasses.replace(
        bank, scale=jnp.repeat(jnp.asarray(bank.scale)[:, None], 128, axis=-1)))
    assert dense.columned and dense.shape == (512, 128)
    layout = WeightLayout("proj.weight", (("params", "proj", "kernel"),), (128, 512), transpose=(1, 0))
    variables = {"params": {"proj": {"kernel": jnp.zeros((512, 128), jnp.bfloat16)}}}
    bound = with_banks(variables, (layout,), {"proj.weight": dense})
    assert bound[QUANTIZATION]["proj"]["kernel"] is dense and "proj" not in bound["params"]
    # A stack of banks (rank 4) under an identity layout of its shape, which binds a bank as it stands: the
    # rank alone refuses it.
    stacked = jax.tree.map(lambda leaf: jnp.stack([leaf, leaf]), bank)
    whole = WeightLayout("experts.weight", (("params", "experts"),), stacked.shape)
    with pytest.raises(ValueError):
        with_banks({"params": {"experts": jnp.zeros(stacked.shape, jnp.bfloat16)}}, (whole,),
                   {"experts.weight": stacked})


def test_an_nvfp4_bank_packs_its_nibbles_on_the_host_as_its_values():
    """`formats.NvFp4.of` taking uint8 nibbles (row 4516: a checkpoint's E2M1 codes, never floats)."""
    rng = np.random.default_rng(13)
    nibbles = rng.integers(0, 16, size=(2, 256, 64)).astype(np.uint8)
    scales = np.exp2(rng.integers(-3, 4, size=(2, 16, 64))).astype(jnp.float8_e4m3fn)
    scale = np.asarray([0.5, 0.25], np.float32)
    host = formats.NvFp4.of(nibbles, scales, scale)
    assert all(isinstance(field, np.ndarray) for field in (host.words, host.scales, host.scale))
    values = fake_quant.E2M1[nibbles]
    device = formats.NvFp4.of(jnp.asarray(values, jnp.float32), jnp.asarray(scales), jnp.asarray(scale))
    np.testing.assert_array_equal(host.words, np.asarray(device.words))


@COMPILES_ON_CPU
@pytest.mark.parametrize(("preset", "rows", "widths"), [(NVFP4, 385, (96, 160)), (FP8, 4096, (256, 256))],
                         ids=["independent tensor scales", "blockwise scales"])
def test_grouped_projection_training_moves_only_live_rows_and_scales_its_columns_in_the_launch(
        preset, rows, widths):
    from dew.nn.kernels.lowered import kernel_launches
    from dew.telemetry import hlo

    def step(x, weights, sizes, dy):
        def joined(x, weights):
            return projections.recipe_joined(x, weights, sizes, out_dtype=x.dtype)

        values, pull = jax.vjp(joined, x, weights)
        return values, pull(dy)

    groups, depth = 4, 512
    sizes = jax.ShapeDtypeStruct((groups,), jnp.int32)
    x = jax.ShapeDtypeStruct((rows, depth), jnp.bfloat16)
    weights = tuple(x.update(shape=(groups, depth, width)) for width in widths)
    dy = tuple(x.update(shape=(rows, width)) for width in widths)
    with generation.run_precision(preset), projection_role("experts"):
        lowered = lowered_for(step, (x, weights, sizes, dy), "sm103")
        compiled = lowered.compile()
        module, = hlo.compiled_modules(compiled)
    # A lossless layout and its inverse need no scatter of activations or
    # their cotangents, including the unassigned tail of the routed rows.
    assert not [op.name for op in hlo.instructions(module) if op.opcode in ("scatter", "copy")
                and len(op.proto.shape.dimensions) == 2 and op.proto.shape.dimensions[-1] == depth]
    calls = kernel_launches(lowered)
    products = [out for call, _ in calls if call.name.startswith(("dew_gmm", "grouped_gmm"))
                for out in call.signature[1]
                if len(out[0]) == 2 and out[0][1] == sum(widths) and out[0][0] >= rows]
    assert products and {dtype for _, dtype in products} == {"bf16"}, products
    gradients = [(out, count) for call, count in calls if call.name.startswith(("dew_tgmm", "grouped_tgmm"))
                 for out in call.signature[1]]
    # Both recipes' kernel gradients apply their epilogues in-kernel and store bf16 directly.
    assert gradients == [(((groups, depth, sum(widths)), "bf16"), 1)]
    if preset is FP8:
        # One staged BF16 copy and one E4M3 encoding per operand and its
        # cotangent suffice. Widening the routed rows before reducing their
        # block maxima holds both full matrices in FP32 at the peak.
        elements = x.size + sum(v.size for v in (*weights, *dy))
        assert compiled.memory_analysis().temp_size_in_bytes <= 2 * elements * (x.dtype.itemsize + 1)


def test_a_grouped_nvfp4_kernel_gradient_lowers_for_a_b200():
    """`gemm.block_scaled_gradient` of NVFP4 operands over several groups (an expert projection's kernel
    gradient under the NVFP4 recipe) lowered for a compile-only sm100: each group's first row is a table's,
    and its 4-bit rows' copies start where their arithmetic proves them even (`boundaries.stepped_rows`)."""
    rows, depth, width, groups = 1024, 256, 256, 4

    def gradient(x, matrix, cotangent):
        with generation.chosen(nvfp4_block="rime"):
            blocks = jnp.asarray([rows // groups // 128] * groups, jnp.int32)
            raw = gemm.block_scaled_gradient(formats.NvFp4Block.quantized(x, transpose=True),
                                              formats.NvFp4Block.quantized(cotangent, transpose=True),
                                              blocks, gemm.NVFP4_BLOCK_OP)
            trained, = jax.vjp(lambda w: projections.nvfp4_projection(
                x, w, blocks, out_dtype=x.dtype), matrix)[1](cotangent)
            return raw, trained

    from dew.nn.kernels.lowered import kernel_calls

    shapes = ((rows, depth), (groups, depth, width), (rows, width))
    lowered = lowered_for(gradient, tuple(jax.ShapeDtypeStruct(s, jnp.bfloat16) for s in shapes), "sm100")
    stores = [dtype for call in kernel_calls(lowered, unrun=True)
              for shape, dtype in call.signature[1] if shape == (groups, depth, width)]
    # `raw` requests fp32 output; `trained` runs its tensor-scale epilogue in-kernel and stores bf16.
    assert sorted(stores) == ["bf16", "f32"], stores


def test_e8m0_bit_form_is_exact():
    """`bits.e8m0_decoded` is exact on every byte under high-byte noise, and `MxFp8.decoded` handles subnormal
    `0x00` and `0xFF` NaN across fp32 and fp64 (row 9040)."""
    all_bytes = np.arange(256, dtype=np.uint32)
    exp_normal = np.ldexp(np.ones(254, dtype=np.float32), np.arange(1, 255) - 127)
    for high in (0, 0xAB00, 0xFFFF00, 0x12345600):
        val_np = np.asarray(bits.e8m0_decoded(jnp.asarray(all_bytes | high, jnp.uint32)))
        assert val_np[0] == np.float32(2.0 ** -127)
        assert np.isnan(val_np[255])
        np.testing.assert_array_equal(val_np[1:255], exp_normal)
    # MxFp8.decoded preserves 0x00 (2^-127) without FTZ flush on normal outputs (4 * 2^-127 = 2^-125 in fp32
    # and fp64; 1 * 2^-127 in fp64) and 0xFF (NaN).
    e8m0_scales = jnp.asarray([[0, 255]], jnp.uint8)
    mx = formats.MxFp8(jnp.full((1, 64), 4.0, jnp.float8_e4m3fn), e8m0_scales)
    dec32 = np.asarray(mx.decoded(jnp.float32))
    np.testing.assert_array_equal(dec32[0, :32], np.full((32,), np.float32(4.0 * 2.0 ** -127)))
    assert np.all(np.isnan(dec32[0, 32:]))
    with jax.enable_x64():
        dec64 = np.asarray(mx.decoded(jnp.float64))
        np.testing.assert_array_equal(dec64[0, :32], np.full((32,), np.float64(4.0 * 2.0 ** -127)))
        assert np.all(np.isnan(dec64[0, 32:]))
        mx_one = formats.MxFp8(jnp.ones((1, 64), jnp.float8_e4m3fn), e8m0_scales)
        np.testing.assert_array_equal(np.asarray(mx_one.decoded(jnp.float64))[0, :32],
                                      np.full((32,), np.float64(2.0 ** -127)))


def _template(tree):
    """`tree`'s leaves as the shapes a restore reads them at, on this host's device."""
    where = jax.sharding.make_single_device_sharding(jax.devices()[0])
    return jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, sharding=where), tree)


def _restore(path, template):
    """`template` restored from the checkpoint at `path` (`Checkpoints.restore`)."""
    return Checkpoints(str(path)).restore(template)[0]


def _saved(path, tree) -> None:
    """`tree` written as step 1 of a checkpoint at `path`."""
    checkpoints = Checkpoints(str(path))
    checkpoints.save(1, tree)
    checkpoints.wait()


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class _EarlierBank:
    """An NVFP4 bank as an earlier Dew registered it (`formats.NvFp4` before row 13700): its digest `form` a
    leaf after its words, scales and scale, the layout its checkpoints hold."""

    words: jax.Array
    scales: jax.Array
    scale: jax.Array
    form: jax.Array


def test_a_bank_carries_its_forms_version_and_a_load_refuses_another(tmp_path):
    """`formats.NvFp4`'s form version, `formats.FORM` (`formats.form_version`, row 6101), held beside its
    words (`formats.stored`), checked by `formats.restored`."""
    bank, _ = nvfp4_bank(3, 2, 256, 128)
    assert bank.form == formats.FORM
    stacked = jax.tree.map(lambda *layers: jnp.stack(layers), bank, bank)
    assert stacked.layer(jnp.int32(1)).form == formats.FORM
    other = dataclasses.replace(bank, form=bytes(8))
    with pytest.raises(ValueError):
        other.checked()
    _saved(tmp_path / "same", {"bank": bank})
    restored = _restore(tmp_path / "same", _template({"bank": bank}))["bank"]
    np.testing.assert_array_equal(np.asarray(restored.words), np.asarray(bank.words))
    _saved(tmp_path / "other", {"bank": other})
    with pytest.raises(ValueError):
        _restore(tmp_path / "other", _template({"bank": bank}))
    # A checkpoint an earlier Dew wrote, its digest a leaf of its bank (`_EarlierBank`, the layout it
    # registered), a stacked bank's a row a layer, layer-sharded across two devices where there are two:
    # restored into this Dew's stacked bank where every row is this Dew's form, refused where its second
    # layer's row is another encoder's (row 8958's collective check of the rows each process holds).
    digest = np.frombuffer(formats.FORM, np.uint8)
    devices = jax.devices()[:2] if len(jax.devices()) >= 2 else jax.devices()[:1]
    by_layer = NamedSharding(jax.sharding.Mesh(np.array(devices), ("layers",)), PartitionSpec("layers"))
    wanted = jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, sharding=by_layer),
                          {"bank": stacked})
    for name, second, refused in (("earlier", digest, False), ("earlier-mixed", np.zeros(8, np.uint8), True)):
        _saved(tmp_path / name, {"bank": _EarlierBank(
            *(jax.device_put(np.asarray(field), by_layer) for field in (stacked.words, stacked.scales,
                                                                        stacked.scale)),
            jax.device_put(np.stack([digest, second]), by_layer))})
        if refused:
            with pytest.raises(ValueError):
                _restore(tmp_path / name, wanted)
        else:
            restored = _restore(tmp_path / name, wanted)["bank"]
            assert isinstance(restored, formats.NvFp4) and restored.form == formats.FORM
            np.testing.assert_array_equal(np.asarray(restored.scales), np.asarray(stacked.scales))


STAGED_WORD = (
    0x4000100, 0x8000202, 0x4040401, 0x2800080, 0x1000000, 0x2000000, 0x4000000, 0x8000002,
    0x4040001, 0x20000808, 0x4010000, 0x8020002, 0x4000001, 0x8000000, 0x4040005, 0x20000008,
    0x40001000, 0x80002020, 0x40404010, 0x20080008, 0x10000000, 0x20000000, 0x40000000, 0x80000020,
    0x40400010, 0x2008080, 0x40100000, 0x80200020, 0x40000010, 0x80000000, 0x40400050, 0x2000080)
"""How an earlier Dew wrote an NVFP4 word: its bit `j` the parity of its codes' natural word's bits here."""


def test_a_bank_an_earlier_dew_packed_in_its_staged_form_restores_in_natural_order(tmp_path):
    """A pre-cutover checkpoint's NVFP4 bank with no source weights beside it, its words an earlier Dew's
    staged, bit-scrambled form (`STAGED_WORD` of its codes, word `w`'s code `c` of 128 depths the depth
    `16c + w`, under the digest that Dew stored): `formats.restored` repacks each code at its own depth in
    this Dew's natural order (`formats.FORM`), its block and tensor scales as stored, so the restored bank is
    the one its codes make now."""
    bank, _ = nvfp4_bank(3, 2, 256, 128)
    words = np.asarray(bank.words)
    staged = _nibbles(words).reshape(*words.shape[:-1], -1, 8, 16).swapaxes(-1, -2)
    scrambled = np.bitwise_or.reduce(staged << (4 * np.arange(8, dtype=np.uint32)), axis=-1)
    parities = np.bitwise_count(scrambled[..., None] & np.asarray(STAGED_WORD, np.uint32)) & 1
    earlier = np.packbits(parities, axis=-1, bitorder="little").view("<u4").reshape(words.shape)
    assert not np.array_equal(earlier, words)
    _saved(tmp_path / "staged", {"bank": _EarlierBank(
        jnp.asarray(earlier), jnp.asarray(bank.scales), jnp.asarray(bank.scale),
        jnp.asarray(np.frombuffer(bytes.fromhex("74c8719c0677ae08"), np.uint8)))})
    restored = _restore(tmp_path / "staged", _template({"bank": bank}))["bank"]
    assert isinstance(restored, formats.NvFp4) and restored.form == formats.FORM
    np.testing.assert_array_equal(np.asarray(restored.words), words)
    for got, want in ((restored.scales, bank.scales), (restored.scale, bank.scale)):
        np.testing.assert_array_equal(np.asarray(got).view(np.uint8), np.asarray(want).view(np.uint8))


def test_ternary_weights_checkpoint_restore_verifies_form_and_scale(tmp_path):
    """`formats.restored` checks a stored or supplied bank's scale shape as a read one's (row 12161);
    beside it, a concrete bank the checkpoint holds none of kept as supplied, as any concrete leaf is."""
    good = formats.TernaryWeights.of(np.ones((256, 64), np.float32), scale=2.0)
    _saved(tmp_path / "ok", {"w": good})
    supplied = formats.TernaryWeights.of(np.full((256, 64), -1.0, np.float32), scale=0.5)
    held = _restore(tmp_path / "ok", {**_template({"w": good}), "supplied": supplied})
    for got, want in ((held["w"], good), (held["supplied"], supplied)):
        assert isinstance(got, formats.TernaryWeights), got
        np.testing.assert_array_equal(np.asarray(got.words), np.asarray(want.words))
        np.testing.assert_array_equal(np.asarray(got.scale), np.asarray(want.scale))
    bad_scale = dataclasses.replace(good, scale=jnp.ones((3,), jnp.float32))
    with pytest.raises(ValueError):
        _restore(tmp_path / "ok", {**_template({"w": good}), "supplied": bad_scale})
    _saved(tmp_path / "scale", {"w": bad_scale})
    with pytest.raises(ValueError):
        _restore(tmp_path / "scale", _template({"w": bad_scale}))


def _routed_on_an_h100(rows: int, matrix: formats.NvFp4, sizes, mesh: AbstractMesh) -> set[str]:
    """The kernels `gemm.nvfp4_product` of `rows` rows by `matrix` (its groups' `sizes`, None one matrix)
    takes on an H100 under `mesh` (`generation.routes`)."""
    spec = jax.ShapeDtypeStruct((rows, matrix.shape[-2]), jnp.bfloat16)
    with (generation.assumed("sm90"), jax.sharding.use_abstract_mesh(mesh), generation.routes() as routes):
        jax.eval_shape(lambda x: gemm.nvfp4_product(x, matrix, sizes, out_dtype=jnp.float32), spec)
    return {route.kernel for route in routes if route.choice == "nvfp4"}


@pytest.mark.parametrize("each, kernel", [(64, "packed"), (128, "packed"), (65536, "xla")])
def test_an_nvfp4_banks_route_reads_the_rows_each_of_its_experts_multiplies(each, kernel):
    """Hopper decode reads the bank in place. Prefill can instead amortize one BF16 decode."""
    experts = 4
    bank, _ = nvfp4_bank(3, experts, 512, 128)
    whole = AbstractMesh((1,), ("data",), axis_types=(AxisType.Auto,))
    sizes = jnp.full((experts,), each, jnp.int32)
    assert _routed_on_an_h100(each * experts, bank, sizes, whole) == {kernel}
    if kernel == "xla":
        # The ordinary product's Rime quote cannot price an explicitly portable product.
        with generation.chosen(grouped_matmul="xla"):
            assert _routed_on_an_h100(each * experts, bank, sizes, whole) == {"packed"}


def _looped_temporaries(layers: int) -> int:
    """The bytes of temporaries three passes over `layers` NVFP4 expert banks take compiled for a compile-only
    H100, each product's rows the one before's, at 256 rows an expert: past a decode's, each bank decoded."""
    experts, width = 16, 1024
    bank = jax.eval_shape(lambda: formats.NvFp4(
        jnp.zeros((experts, width, width // 8), jnp.uint32),
        jnp.zeros((experts, width, width // 16), jnp.float8_e4m3fn), jnp.zeros((experts,), jnp.float32)))

    def looped(rows, sizes, banks):
        for _ in range(3):
            for each in banks:
                rows = gemm.nvfp4_product(rows, each, sizes, out_dtype=jnp.bfloat16)
        return rows

    shapes = (jax.ShapeDtypeStruct((256 * experts, width), jnp.bfloat16),
              jax.ShapeDtypeStruct((experts,), jnp.int32), (bank,) * layers)
    with generation.chosen(nvfp4="xla"):
        return lowered_for(looped, shapes, "sm90").compile().memory_analysis().temp_size_in_bytes


@COMPILES_ON_CPU
def test_a_looped_cores_decoded_banks_live_for_one_product_each():
    """Three passes over four layers' NVFP4 banks, each decoded whole for its products, hold no more decoded
    banks at once than over one layer's (`gemm.decoded_matrix`). Decoded of the bank alone, every pass's copy
    of a layer's bank was one value to XLA's common-subexpression elimination, live from the first pass to the
    last: a served 12-layer core's 36 matrices, 648 MiB each."""
    decoded = 16 * 1024 * 1024 * jnp.dtype(jnp.bfloat16).itemsize
    one, four = _looped_temporaries(1), _looped_temporaries(4)
    assert one >= decoded and four - one < decoded, (one, four, decoded)


@COMPILES_ON_CPU
@pytest.mark.parametrize("fmt", ["nvfp4", "ternary"])
def test_a_packed_bank_decodes_in_one_pass_on_an_h100(fmt):
    """A bank of 128 experts' matrices decoded whole for its product (`stage_values`), compiled for a
    compile-only H100: one launch alone makes an array of the bank's every value, its codes made where the
    depths' order lays them. Decoded word by word and then turned, a bank's codes were written whole in
    float32 between launches."""
    from dew.telemetry import hlo

    experts, width, depth = 128, 2304, 1280

    def made():
        if fmt == "ternary":
            return formats.TernaryWeights(jnp.zeros((experts, width, depth // 16), jnp.uint32),
                                          jnp.zeros((experts,), jnp.float32))
        # Its own depth short of its words', as `NvFp4.of` holds a depth of no whole stages.
        return formats.NvFp4(jnp.zeros((experts, width, depth // 8), jnp.uint32),
                             jnp.zeros((experts, width, depth // 16), jnp.float8_e4m3fn),
                             jnp.zeros((experts,), jnp.float32), depth=1152)

    def values(shape) -> int:
        return max([int(np.prod(shape.dimensions)), *map(values, shape.tuple_shapes)])

    bank = jax.eval_shape(made)
    compiled = lowered_for(lambda bank: bank.stage_values(), (bank,), "sm90").compile()
    launched = [each.name for module in hlo.compiled_modules(compiled) for each in hlo.instructions(module)
                if each.entry and each.opcode not in ("parameter", "bitcast", "tuple", "get-tuple-element")
                and values(each.proto.shape) >= int(np.prod(bank.shape))]
    assert len(launched) == 1, launched

@pytest.mark.parametrize("group_sizes", [None, (8, 8)], ids=["matrix", "expert bank"])
def test_an_nvfp4_product_over_operands_a_mesh_splits_decodes_its_matrix(group_sizes):
    """An NVFP4 product of 16 rows on an H100, by a wide matrix or each of an expert bank's, takes its packed
    launch over whole operands and decodes its matrix where a mesh XLA places splits them (an automatic axis
    of two, `sharding.automatic_axes`), as every GEMM selector's launch reads one device's operands whole
    (row 11642: a Linear forced XLA by hand beside it, and an expert bank's product took the packed launch
    under such a mesh)."""
    if group_sizes is None:
        matrix, sizes = nvfp4(0, 4096, 4096, scale=0.25)[0], None
    else:
        rng = np.random.default_rng(1)
        codes = rng.integers(0, 16, size=(len(group_sizes), 512, 128)).astype(np.uint8)
        powers = rng.integers(-3, 4, size=(len(group_sizes), 32, 128))
        scales = np.exp2(powers).astype(ml_dtypes.float8_e4m3fn)
        matrix = formats.NvFp4.of(codes, scales, np.full(len(group_sizes), 0.25, np.float32))
        sizes = jnp.asarray(group_sizes, jnp.int32)
    whole = AbstractMesh((1,), ("data",), axis_types=(AxisType.Auto,))
    split = AbstractMesh((2,), ("data",), axis_types=(AxisType.Auto,))
    assert _routed_on_an_h100(16, matrix, sizes, whole) == {"packed"}
    assert _routed_on_an_h100(16, matrix, sizes, split) == {"xla"}


def _small_integer_projection(seed: int, depth: int = 512) -> tuple:
    """An NVFP4 matrix `[depth, 128]` whose values are its codes, those values in float64 (`packed_values`),
    rows and their output's cotangent: small integers each, every product and sum of them exact."""
    rng = np.random.default_rng(seed)
    codes = jnp.asarray(rng.integers(-2, 3, (depth, 128)), jnp.float32)
    matrix = formats.NvFp4.of(codes, jnp.ones((depth // 16, 128), jnp.float8_e4m3fn), jnp.float32(2.0 ** -8))
    rows = rng.integers(-3, 4, (8, depth)).astype(np.float32)
    cotangent = rng.integers(-3, 4, (8, 128)).astype(np.float32)
    return matrix, np.asarray(packed_values(matrix), np.float64), rows, cotangent


@pytest.mark.parametrize("depth, devices", [(768, 3), (256, 4), (272, 2)],
                         ids=["whole groups a device", "groups cut by the devices", "no whole stages"])
@pytest.mark.mesh(devices=4)
def test_a_depth_split_nvfp4_projection_decodes_and_pulls_back_on_an_explicit_mesh(depth, devices):
    """`gemm.nvfp4_product` and `formats.NvFp4.decoded` under a depth split of whole groups a device, of half
    a group, and of a depth of no whole stages (272, its words 512 deep, its own 17 blocks no whole number a
    device: decoded at its words' depth, then its own): the unsplit matrix's results (row 14097)."""
    matrix, values, rows, cotangent = _small_integer_projection(14097, depth)
    mesh = jax.make_mesh((devices,), ("tensor",), axis_types=(AxisType.Explicit,),
                         devices=jax.devices()[:devices])

    @jax.jit
    def run(x, matrix, cotangent):
        out, pull = jax.vjp(lambda x: gemm.nvfp4_product(x, matrix, out_dtype=jnp.float32), x)
        return (matrix.decoded(), jax.reshard(packed_values(matrix), PartitionSpec()),
                jax.reshard(out, PartitionSpec()), jax.reshard(pull(cotangent)[0], PartitionSpec()))

    with jax.set_mesh(mesh):
        deep = PartitionSpec(None, "tensor")
        placed = formats.NvFp4(jax.device_put(matrix.words, deep), jax.device_put(matrix.scales, deep),
                               jax.device_put(matrix.scale, PartitionSpec()), depth=matrix.depth)
        decoded, found, out, grad = run(jax.device_put(rows, deep), placed,
                                        jax.device_put(cotangent, PartitionSpec()))
    assert jax.typeof(decoded).sharding.spec[0] == "tensor"
    np.testing.assert_array_equal(np.asarray(decoded, np.float64), np.asarray(matrix.decoded(), np.float64))
    np.testing.assert_array_equal(np.asarray(found, np.float64), values)
    np.testing.assert_array_equal(np.asarray(out, np.float64), rows.astype(np.float64) @ values)
    np.testing.assert_array_equal(np.asarray(grad, np.float64), cotangent.astype(np.float64) @ values.T)


@pytest.mark.parametrize("split", ["columns", "bank columns", "bank experts"])
@pytest.mark.mesh(devices=2)
def test_an_nvfp4_product_split_on_an_explicit_mesh_is_its_values_product(split):
    """`xla_products.xla_dot` via `sharding.contracted_alike` (row 12225): the input gradient contracts
    columns both operands split, JAX told where it lands; `NvFp4.columned` (row 13743: a ModelOpt fused
    gate and up) split by `NvFp4.leaf_axes`, `factored`'s `groups`; `axes.at_rows` raising split repeats"""
    rng = np.random.default_rng(14033)
    whole, columns = PartitionSpec(), PartitionSpec(None, "tensor")
    if split == "columns":
        matrix = formats.NvFp4.of(jnp.asarray(rng.integers(-2, 3, (512, 128)), jnp.float32),
                                  jnp.ones((32, 128), jnp.float8_e4m3fn), jnp.float32(2.0 ** -8))
        counts, dtype, axis = None, jnp.float32, "tensor"
        specs, cotangent_spec = (PartitionSpec("tensor", None),) * 2 + (whole,), columns
    else:
        depth, counts = (512, (40, 24)) if split == "bank columns" else (256, (1, 1))
        matrix = formats.NvFp4.of(jnp.asarray(rng.integers(-2, 3, (2, depth, 128)), jnp.float32),
                                  jnp.ones((2, depth // 16, 128), jnp.float8_e4m3fn),
                                  jnp.asarray(np.exp2(rng.integers(-10, -6, (2, 128))), jnp.float32))
        dtype, axis = jnp.bfloat16, "tensor" if split == "bank columns" else "expert"
        specs = (columns if axis == "tensor" else PartitionSpec("expert"),) * 3
        cotangent_spec = columns if axis == "tensor" else whole
    values = np.asarray(packed_values(matrix), np.float64)
    count = 8 if counts is None else sum(counts)
    rows = rng.integers(-3, 4, (count, values.shape[-2])).astype(np.float32)
    cotangent = rng.integers(-3, 4, (count, 128)).astype(np.float32)
    sizes = None if counts is None else jnp.asarray(counts, jnp.int32)

    @jax.jit
    def pulled(x, matrix, sizes, cotangent):
        out, pull = jax.vjp(lambda x: gemm.nvfp4_product(x, matrix, sizes, out_dtype=jnp.float32), x)
        return jax.reshard(out, whole), pull(cotangent)[0]

    with jax.set_mesh(jax.make_mesh((2,), (axis,), axis_types=(AxisType.Explicit,))):
        placed = formats.NvFp4(*(jax.device_put(field, spec) for field, spec in
                                 zip((matrix.words, matrix.scales, matrix.scale), specs, strict=True)))
        out, grad = pulled(jax.device_put(jnp.asarray(rows, dtype), whole), placed,
                           None if sizes is None else jax.device_put(sizes, whole),
                           jax.device_put(cotangent, cotangent_spec))
    transposed = np.swapaxes(values, -1, -2)
    np.testing.assert_array_equal(np.asarray(out, np.float64), grouped_truth(rows, values, counts))
    rounded = jnp.asarray(grouped_truth(cotangent, transposed, counts), jnp.float32).astype(dtype)
    np.testing.assert_array_equal(np.asarray(grad, np.float32), np.asarray(rounded, np.float32))


def _read_at_rows(side, sizes, cotangent) -> tuple:
    """A group side read at the cotangent's rows (`axes.at_rows`), its sum against the cotangent beside the
    rows: a value and its gradient's witness."""
    rows = axes.at_rows(side, (axes.GROUPS, "columns"), sizes, cotangent.shape[0])
    return jnp.sum(rows * cotangent), rows


def _read_repeated(side, sizes, cotangent) -> tuple:
    """`_read_at_rows` through `jnp.repeat`, whose rows `axes.at_rows` reads."""
    rows = jnp.repeat(side, sizes, axis=0, total_repeat_length=cotangent.shape[0])
    return jnp.sum(rows * cotangent), rows


AT_ROWS_SIZES = (((0, 3, 5), 8), ((3, 0, 5), 10), ((3, 5, 0), 8), ((3, 5, 0, 0), 12), ((0, 0, 8), 8))
"""Group sizes and the rows `axes.at_rows` reads a side at: an empty group leading, inside and trailing
(one, two), the rows the groups' total and past it."""


@pytest.mark.parametrize(("sizes", "rows"), AT_ROWS_SIZES)
def test_a_group_side_read_at_its_rows_is_its_repeat_its_take_in_bounds_and_its_rows_stated(sizes, rows):
    """`axes.at_rows` is `jnp.repeat`'s rows, value and gradient, at every empty group and rows past the
    groups' total; its take, in bounds, selects no fill over its rows, and states them (`output_dims`'
    "rows"), which the step's live buffers read as the rows of the call it serves (`STATED_ROWS`), a GPT-OSS
    expert bias's, whose generated table carries none."""
    from live_buffers_support import descended, module_bytes

    from dew.telemetry import hlo
    from dew.training.live_buffers import STATED_ROWS

    rng = np.random.default_rng(16950)
    side = jnp.asarray(rng.integers(-3, 4, (len(sizes), 128)), jnp.float32)
    cotangent = jnp.asarray(rng.integers(-3, 4, (rows, 128)), jnp.float32)
    counts = jnp.asarray(sizes, jnp.int32)

    def read(side, cotangent, reader=_read_at_rows):
        return jax.value_and_grad(reader, has_aux=True)(side, counts, cotangent)

    (_, got), grad = jax.jit(read)(side, cotangent)
    (_, repeated), repeated_grad = jax.jit(functools.partial(read, reader=_read_repeated))(side, cotangent)
    np.testing.assert_array_equal(np.asarray(got), np.asarray(repeated))
    np.testing.assert_array_equal(np.asarray(grad), np.asarray(repeated_grad))
    text = jax.jit(read).lower(side, cotangent).as_text(dialect="hlo")
    ops = list(hlo.instructions(module_bytes(text)))
    selected = [tuple(op.proto.shape.dimensions) for op in ops if op.opcode == "select"]
    assert (rows, 128) not in selected, selected
    taken = [descended(text)[op.name] for op in ops if op.opcode == "gather"]
    assert taken == [(frozenset({STATED_ROWS}), frozenset({(0, 1)}))], taken


@pytest.mark.mesh(devices=2)
def test_a_replicated_group_side_read_at_rows_its_split_group_sizes_count_is_its_repeat():
    """`axes.at_rows`, jitted outside the mesh's context: the split sizes repeated the side by each
    device's half, which raised."""
    rng = np.random.default_rng(14371)
    side = jnp.asarray(rng.integers(-3, 4, (4, 128)), jnp.float32)
    cotangent = jnp.asarray(rng.integers(-3, 4, (4, 128)), jnp.float32)

    def read(side, sizes):
        return _read_at_rows(side, sizes, cotangent)

    sizes = jnp.ones((4,), jnp.int32)
    mesh = jax.make_mesh((2,), ("expert",), axis_types=(AxisType.Explicit,), devices=jax.devices()[:2])
    split = jax.device_put(sizes, NamedSharding(mesh, PartitionSpec("expert")))
    whole = jax.device_put(side, NamedSharding(mesh, PartitionSpec()))
    (_, rows), grad = jax.jit(jax.value_and_grad(read, has_aux=True))(whole, split)
    (_, plain_rows), plain_grad = jax.value_and_grad(read, has_aux=True)(side, sizes)
    np.testing.assert_array_equal(np.asarray(rows), np.asarray(plain_rows))
    np.testing.assert_array_equal(np.asarray(grad), np.asarray(plain_grad))


@pytest.mark.mesh(devices=4)
def test_a_group_side_read_at_its_rows_across_an_explicit_groups_split_is_its_repeat():
    """`axes.at_rows`: a row past the groups reads the last group's value, `jnp.repeat`'s rows. The repeat
    along a split axis raised."""
    rng = np.random.default_rng(14092)
    side = jnp.asarray(rng.integers(-3, 4, (2, 128)), jnp.float32)
    cotangent = jnp.asarray(rng.integers(-3, 4, (10, 128)), jnp.float32)
    sizes = jnp.asarray([3, 5], jnp.int32)

    def read(side):
        return _read_at_rows(side, sizes, cotangent)

    mesh = jax.make_mesh((2, 2), ("expert", "tensor"), axis_types=(AxisType.Explicit,) * 2,
                         devices=jax.devices()[:4])
    split = jax.device_put(side, NamedSharding(mesh, PartitionSpec("expert", "tensor")))
    (_, rows), grad = jax.jit(jax.value_and_grad(read, has_aux=True))(split)
    (_, plain_rows), plain_grad = jax.value_and_grad(_read_repeated, has_aux=True)(side, sizes, cotangent)
    assert rows.sharding.spec == PartitionSpec(None, "tensor"), rows.sharding
    assert grad.sharding.spec == PartitionSpec("expert", "tensor"), grad.sharding
    np.testing.assert_array_equal(np.asarray(rows), np.asarray(plain_rows))
    np.testing.assert_array_equal(np.asarray(grad), np.asarray(plain_grad))


@pytest.mark.mesh(devices=2)
def test_an_nvfp4_pullback_over_a_matrix_split_by_its_columns_alone_runs_outside_its_mesh():
    """`gemm.nvfp4_product`'s pullback, the mesh carried only by the matrix's Explicit-axis type:
    its rows' gradient the product written plainly over its values (`packed_values`)."""
    matrix, values, rows, cotangent = _small_integer_projection(14263)
    mesh = jax.make_mesh((2,), ("tensor",), axis_types=(AxisType.Explicit,), devices=jax.devices()[:2])
    split = NamedSharding(mesh, PartitionSpec("tensor"))
    placed = formats.NvFp4(jax.device_put(matrix.words, split), jax.device_put(matrix.scales, split),
                           matrix.scale)

    def pulled(x, matrix, cotangent):
        _, pull = jax.vjp(lambda x: gemm.nvfp4_product(x, matrix, out_dtype=jnp.float32), x)
        return pull(cotangent)[0]

    grad = jax.jit(pulled)(rows, placed, cotangent)
    np.testing.assert_array_equal(np.asarray(grad, np.float64), cotangent.astype(np.float64) @ values.T)


def test_an_nvfp4_operand_at_a_given_tensor_scale_is_the_rule_at_that_scale():
    """`formats.NvFp4Block.quantized` at a supplied tensor scale: in the accurate forms each block's least
    E4M3 scale at or above its peak over six and the exact quotients' E2M1 rounding; in the fast forms (the
    default) Transformer Engine's arithmetic (`bits.nvfp4_fast_scaled`), here numpy's and ml_dtypes' IEEE
    operations, on each scale's endpoint 6v, its neighbours and both signs of every code tie."""
    from dew.nn.numerics import ACCURATE

    quantize = formats.NvFp4Block.quantized
    # Each scale's exact endpoint and its two neighbours, with both signs of every code tie.
    table = np.arange(1, 127, dtype=np.uint8).view(jnp.float8_e4m3fn).astype(np.float32)
    peak = 6 * table
    limits = np.stack([np.nextafter(peak, 0), peak, np.nextafter(peak, np.inf)])
    ties = np.array([0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5], np.float32)
    rows = np.broadcast_to(table[:, None] * np.r_[ties, -ties], (*limits.shape, 16)).copy()
    rows[..., 0] = limits
    with generation.run_precision(ACCURATE):
        got = jax.jit(lambda x: quantize(x, jnp.float32(1), transpose=True))(rows.swapaxes(-1, -2))
    scales = table[np.searchsorted(table, limits / 6).clip(max=len(table) - 1)]
    codes = np.clip(rows / scales[..., None], -6, 6).astype(jnp.float4_e2m1fn)
    np.testing.assert_array_equal(np.asarray(got.scales, np.float32)[..., 0], scales)
    np.testing.assert_array_equal(np.asarray(got.codes).view(np.uint8), codes.view(np.uint8))
    for tensor in (np.float32(1), np.float32(0.3)):
        got = jax.jit(lambda x, t: quantize(x, t, transpose=True))(rows.swapaxes(-1, -2), tensor)
        held = np.float32(1) / tensor
        each = np.clip(np.abs(rows).max(axis=-1) * (held * np.float32(1 / 6)), 0, 448).astype(
            jnp.float8_e4m3fn).astype(np.float32)
        inverse = (held / np.where(each > 0, each, 1))[..., None]
        codes = np.clip(np.where(each[..., None] > 0, rows * inverse, 0), -6, 6).astype(jnp.float4_e2m1fn)
        np.testing.assert_array_equal(np.asarray(got.scales, np.float32)[..., 0], each)
        np.testing.assert_array_equal(np.asarray(got.codes).view(np.uint8), codes.view(np.uint8))
    x = jnp.asarray(np.random.default_rng(12721).normal(size=(64, 128)), jnp.float32)
    own = quantize(x)
    at_four = quantize(x, 4 * own.scale)
    for got, want in ((quantize(x, own.scale), own), (at_four, quantize(x / 4, own.scale))):
        for a, b in ((got.codes, want.codes), (got.scales, want.scales)):
            np.testing.assert_array_equal(np.asarray(a).view(np.uint8), np.asarray(b).view(np.uint8))
    np.testing.assert_array_equal(at_four.scale, 4 * own.scale)
    clipped = quantize(x, own.scale / 64)
    assert float(np.max(np.asarray(clipped.scales, np.float32))) == 448.0
    assert float(np.max(np.abs(np.asarray(clipped.codes, np.float32)))) == 6.0
    with pytest.raises(ValueError):
        quantize(x, jnp.full((64,), own.scale))
    # The same rule in one launch (`rime.block_quantize`'s meaning), and its dispatch.
    an_nvfp4_launch_writes_its_quantizers_bytes()
    # A bound on each matrix's live rows (`live`): the rows past it quantized as zeros, in the launch and in
    # XLA's arithmetic alike, whichever way the blocks lie, a tensor scale of its own the live rows' alone.
    from dew.nn.kernels import nvfp4_quantize

    for transpose, live in ((True, 32), (False, 40)):
        zeroed = jnp.where((jnp.arange(64) < live)[:, None], x, 0)
        for scale in (own.scale, None):
            want, bounded = quantize(zeroed, scale, transpose=transpose), quantize(
                x, scale, transpose=transpose, live=jnp.int32(live))
            launched = formats.NvFp4Block.packed(*nvfp4_quantize.launch(
                x, want.scale, transpose=transpose, live=jnp.int32(live)), want.scale)
            for got in (bounded, launched):
                for a, b in ((got.codes, want.codes), (got.scales, want.scales)):
                    np.testing.assert_array_equal(np.asarray(a).view(np.uint8), np.asarray(b).view(np.uint8))
    with generation.assumed("sm100"), generation.chosen(nvfp4_quantize="rime"), generation.routes() as found:
        jax.eval_shape(lambda x: quantize(x, own.scale), x)
    assert [(each.choice, each.kernel) for each in found] == [("nvfp4_quantize", "rime")], found
    # Unnamed, the launch wherever the products it feeds run block-scaled (`mx_quantize.takes_launch`).
    for gpu in ("sm90", "sm100"):
        with generation.assumed(gpu), generation.routes() as found:
            jax.eval_shape(lambda x: quantize(x, own.scale), x)
        assert [(each.choice, each.kernel) for each in found] == [
            ("nvfp4_quantize", "rime" if mx_quantize.takes_launch(gpu) else "xla")], (gpu, found)
    # The scale is still the whole-tensor reduction, including its derivative. The packed codes
    # and tiled scales are constants for differentiation.
    def peak(x):
        return quantize(x, live=jnp.int32(40), slices=(0, 0, 1)).scale

    with generation.chosen(nvfp4_quantize="xla"):
        expected = jax.jit(jax.grad(peak))(x)
    with generation.assumed("sm103"), generation.routes() as routes:
        observed = jax.jit(jax.grad(peak))(x)
    assert any(r.choice == "nvfp4_quantize" and r.kernel == "rime" for r in routes)
    assert np.count_nonzero(np.asarray(expected)) == 1
    np.testing.assert_array_equal(observed, expected)


def an_nvfp4_launch_writes_its_quantizers_bytes() -> None:
    """`nvfp4_quantize.launch` against `NvFp4Block.quantized`'s XLA bytes in the accurate forms and in the
    fast ones (Transformer Engine's arithmetic, `bits.nvfp4_fast_scaled`: compiled on Blackwell, its codes
    PTX's `cvt.rn.satfinite.e2m1x2.f32`'s), in both orientations, at a supplied tensor scale of one, three
    and a subnormal: each E4M3 scale's endpoint 6v and its neighbours, both signs of every code tie, blocks of
    signed zeros, a NaN, infinities and a peak in subnormal words 1 to 3."""
    from dew.nn.kernels import nvfp4_quantize
    from dew.nn.numerics import ACCURATE

    table = np.arange(1, 127, dtype=np.uint8).view(jnp.float8_e4m3fn).astype(np.float32)
    limits = np.stack([np.nextafter(6 * table, 0), 6 * table, np.nextafter(6 * table, np.inf)])
    ties = np.array([0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5], np.float32)
    rows = np.broadcast_to(table[:, None] * np.r_[ties, -ties], (*limits.shape, 16)).copy()
    rows[..., 0] = limits
    special = np.zeros((5, 16), np.float32)
    special[0, :2] = (-0.0, 0.0)
    special[1, :3] = (np.nan, 1.0, -2.0)
    special[2, :3] = (np.inf, -np.inf, 1.0)
    special[3, :3] = np.array([1, 2, 3], np.uint32).view(np.float32)
    special[4] = -0.0
    blocks = np.concatenate([rows.reshape(-1, 16), special])
    x = jnp.asarray(np.concatenate([blocks, np.zeros((-len(blocks) % 16, 16), np.float32)]))
    for forms, scale in itertools.product((ACCURATE, Numerics()), (np.float32(1), np.float32(3),
                                                                     np.float32(2.0 ** -130))):
        for source, transpose in ((x, False), (x.T, True)):
            with generation.run_precision(forms):
                with generation.chosen(nvfp4_quantize="xla"):
                    want = formats.NvFp4Block.quantized(source, scale, transpose=transpose)
                codes, scales = nvfp4_quantize.launch(source, scale, transpose=transpose)
            got = formats.NvFp4Block.packed(codes, scales, scale)
            for a, b in ((got.codes, want.codes), (got.scales, want.scales)):
                np.testing.assert_array_equal(np.asarray(a).view(np.uint8), np.asarray(b).view(np.uint8))

    source_np = np.random.default_rng(17606).normal(size=(128, 256)).astype(np.float32)
    source_np[0, :16] = 6.125  # 6.125/6 rounds to 1.0 in fast mode vs ceiling 1.125 in accurate mode
    source = jnp.asarray(source_np)
    batched = jnp.stack([source, -0.5 * source])
    for arr in (source, batched):
        for forms, transpose in itertools.product((ACCURATE, Numerics()), (False, True)):
            order = (0, 1, 0) if transpose else (0, 0, 1)
            options = {"transpose": transpose, "live": jnp.int32(109), "tiled": True, "slices": order}
            with generation.run_precision(forms):
                with generation.chosen(nvfp4_quantize="xla"):
                    want = formats.NvFp4Block.quantized(arr, **options)
                codes, scales = nvfp4_quantize.launch(arr, want.scale, **options)
            got = formats.NvFp4Block.packed(codes, scales, want.scale, tiled=True)
            for a, b in ((got.codes, want.codes), (got.scales, want.scales)):
                np.testing.assert_array_equal(np.asarray(a).view(np.uint8), np.asarray(b).view(np.uint8))
    # Explicit unit-scale boundary check (6.125 -> E4M3 0x39 accurate vs 0x38 fast) across multi-term slices.
    edge = jnp.full((128, 256), 6.125, jnp.float32)
    edge_results = {}
    for label, forms in (("accurate", ACCURATE), ("fast", Numerics())):
        with generation.run_precision(forms):
            with generation.chosen(nvfp4_quantize="xla"):
                want = formats.NvFp4Block.quantized(edge, jnp.float32(1.0), tiled=True, slices=(0, 1))
            codes, scales = nvfp4_quantize.launch(edge, jnp.float32(1.0), transpose=False, tiled=True,
                                                  slices=(0, 1))
        got = formats.NvFp4Block.packed(codes, scales, want.scale, tiled=True)
        for a, b in ((got.codes, want.codes), (got.scales, want.scales)):
            np.testing.assert_array_equal(np.asarray(a).view(np.uint8), np.asarray(b).view(np.uint8))
        edge_results[label] = np.asarray(got.scales).view(np.uint8)
    assert not np.array_equal(edge_results["accurate"], edge_results["fast"])
    # Rank-1 vector with residual slices launches as [1, depth] and restores 1D shapes (sm103 planner clean).
    vec = source[0].astype(jnp.bfloat16)
    with generation.chosen(nvfp4_quantize="xla"):
        want_vec = formats.NvFp4Block.quantized(vec, slices=(0, 0, 1))
    codes_v, scales_v = nvfp4_quantize.launch(vec, want_vec.scale, transpose=False, slices=(0, 0, 1))
    got_vec = formats.NvFp4Block.packed(codes_v, scales_v, want_vec.scale)
    for a, b in ((got_vec.codes, want_vec.codes), (got_vec.scales, want_vec.scales)):
        np.testing.assert_array_equal(np.asarray(a).view(np.uint8), np.asarray(b).view(np.uint8))
    from dew._rime.composites.common import planned

    with generation.assumed("sm103"), planned("sm_103a") as vec_verdicts:
        jax.eval_shape(lambda v: formats.NvFp4Block.quantized(v, slices=(0, 0, 1)), vec)
    vec_bq = [(name, reason) for name, reason in vec_verdicts if name == "rime.block_quantize"]
    assert len(vec_bq) == 1 and vec_bq[0][1] is None, vec_bq


@COMPILES_ON_CPU
@pytest.mark.parametrize("sliced", [False, True])
def test_nvfp4_scales_follow_the_product_that_reads_them(sliced):
    """Rime's block-scaled product reads both operands' scales in tensor-core tiles, a bank split over its
    columns (each device holding whole tiles) as a whole one."""
    from dew.nn import derivative_kinds, programs

    devices = generation.compile_only_gpus("sm103", 2)
    mesh = jax.sharding.Mesh(np.asarray(devices), ("tensor",), axis_types=(AxisType.Explicit,))

    whole = PartitionSpec()

    def spec(shape, placement=whole, dtype=jnp.bfloat16):
        return jax.ShapeDtypeStruct(shape, dtype, sharding=NamedSharding(mesh, placement))

    step = functools.partial(projections.nvfp4_projection, out_dtype=jnp.bfloat16, sliced=sliced)
    for split in (True, False):
        columns = PartitionSpec(None, "tensor" if split else None)
        operands = spec((1024, 512)), spec((512, 1024), columns), spec((1,), dtype=jnp.int32)
        with jax.default_device(devices[0]), generation.assumed("sm103"), generation.routes() as routes:
            graph = jax.make_jaxpr(step)(*operands)
        [kernel] = [r.kernel for r in routes if r.choice == generation.Choice.NVFP4_BLOCK]
        layouts = [kind.tiled for eq in programs.equations(graph.jaxpr)
                   if isinstance(kind := eq.params.get("kind"), derivative_kinds.Quantized)]
        assert (kernel, layouts) == ("rime", [True, True])
        # Single-pass residual NVFP4 slices (row 20167): one `rime.block_quantize` launch per whole operand,
        # carrying its `slices` tuple when `sliced=True` instead of one launch per residual term.
        expected_bq = 1 if split else 2
        bq_eqs = [eq for eq in programs.equations(graph.jaxpr)
                  if eq.params.get("name") == "rime.block_quantize"]
        assert len(bq_eqs) == expected_bq, [eq.params.get("attributes") for eq in bq_eqs]
        if sliced:
            from dew._rime.composites.common import planned

            with jax.default_device(devices[0]), generation.assumed("sm103"), planned("sm_103a") as verdicts:
                jax.eval_shape(step, *operands)
            bq_verdicts = [(name, reason) for name, reason in verdicts if name == "rime.block_quantize"]
            assert len(bq_verdicts) == expected_bq, bq_verdicts
            assert all(reason is None for _, reason in bq_verdicts), bq_verdicts


def _projected(x, w, scale, cotangent=None):
    project = functools.partial(projections.nvfp4_projection, group_blocks=jnp.array([1], jnp.int32),
                                out_dtype=x.dtype, tensor_scale=scale)
    if cotangent is not None:
        out, pull = jax.vjp(lambda rows: project(rows, w), x)
        return out, pull(cotangent)[0]
    out, pull = jax.vjp(lambda a, b: project(a, b if b.ndim == 3 else b[None]), x, w)
    return out, pull(jnp.ones_like(out))


def _same(got, want):
    np.testing.assert_array_equal(np.asarray(got).view(np.uint16), np.asarray(want).view(np.uint16))


def test_an_nvfp4_projection_at_its_rows_own_tensor_scale_is_the_current_recipes_bitwise():
    rng = np.random.default_rng(12722)
    x = jnp.asarray(rng.normal(size=(128, 128)), jnp.bfloat16)
    w = jnp.asarray(rng.normal(size=(1, 128, 64)) / 8, jnp.bfloat16)
    scale = bits.nvfp4_tensor_scale(projections.nvfp4_amax(x))
    jax.tree.map(_same, _projected(x, w, scale), _projected(x, w, None))
    with jax.enable_x64(new_val=True), jax.numpy_dtype_promotion("strict"):  # the one-group dW's row mask
        jax.eval_shape(_projected, x.astype(jnp.float32), w.astype(jnp.float32), None)


def test_an_nvfp4_projection_preserves_a_normal_product_across_extreme_tensor_scales():
    """A single term in the forward and input gradient needs the larger scale first."""
    tiny = np.finfo(np.float32).tiny
    rows, kernel = np.zeros((2, 128, 128), np.float32)
    rows[0, 0], rows[1, 1] = tiny, 2720 * tiny
    kernel[0, 0], kernel[16, 16] = 2.0 ** 90, 2688 * 2.0 ** 100

    def decoded(x, scale=None):
        blocks = formats.NvFp4Block.quantized(x, scale)
        return np.asarray(blocks.decoded(), np.float64) * float(blocks.scale)

    target = decoded(kernel.T).T
    gradient = (decoded(rows) @ target.T).astype(np.float32)
    applied = jax.jit(_projected)
    for given in (np.float32((1 + 2.0 ** -9) * tiny), None):
        expected = (decoded(rows, given) @ target).astype(np.float32)
        for _ in range(2):
            value, back = applied(rows, kernel, given, rows)
            np.testing.assert_array_equal(value, expected)
            np.testing.assert_array_equal(back, gradient)


def test_a_delayed_nvfp4_recipe_takes_its_rows_tensor_scale_and_only_it_does():
    with pytest.raises(ValueError):
        LowPrecision(recipe="mxfp8", tensor_scaling="delayed")
    rng = np.random.default_rng(12723)
    x = jnp.asarray(rng.normal(size=(100, 128)), jnp.bfloat16)
    w = jnp.asarray(rng.normal(size=(128, 64)) / 8, jnp.bfloat16)
    scale = jnp.float32(0.25)
    with generation.run_precision(_delayed()), projection_role("mlp"):
        with pytest.raises(ValueError):
            projections.recipe_projection(x, w, out_dtype=jnp.bfloat16)
        got = projections.recipe_projection(x, w, out_dtype=jnp.bfloat16, tensor_scale=scale)
    laid = jnp.pad(x, ((0, 28), (0, 0)))
    want = projections.nvfp4_projection(laid, w[None], jnp.asarray([1], jnp.int32), out_dtype=jnp.bfloat16,
                                        tensor_scale=scale)[:100]
    _same(got, want)
    with generation.run_precision(NVFP4), projection_role("mlp"), pytest.raises(ValueError):
        projections.recipe_projection(x, w, out_dtype=jnp.bfloat16, tensor_scale=scale)


def _delayed():
    return Numerics(DTYPE_PRESETS["bf16-mixed"], low_precision=LowPrecision(
        recipe="nvfp4", tensor_scaling="delayed"))


def test_a_delayed_layers_product_takes_each_call_its_own_tensor_scale():
    rng = np.random.default_rng(12725)
    x = jnp.asarray(rng.normal(size=(128, 128)), jnp.bfloat16)
    w = jnp.asarray(rng.normal(size=(128, 64)) / 8, jnp.bfloat16)
    numbers = (((1,), (0,)), ((), ()))
    scales = jnp.asarray([0.25, 2.0 ** -12], jnp.float32)
    wants = [_projected(x, w, scale) for scale in scales]
    assert not np.array_equal(np.asarray(wants[0][0]), np.asarray(wants[1][0]))

    def general(x, w, scale):
        return projections.recipe_general(x, w, numbers, jnp.bfloat16, tensor_scale=scale)

    def stepped(x, w):
        def step(total, scale):
            out = jax.checkpoint(general)(x, w, scale)
            return total + jnp.sum(out.astype(jnp.float32)), out
        return jax.lax.scan(step, jnp.float32(0), scales)

    with generation.run_precision(_delayed()), projection_role("mlp"):
        run = jax.jit(general)
        layered = jax.jit(lambda x, w, s: projections.dot_general(jax.lax.dot_general)(
            x, w, numbers, preferred_element_type=jnp.bfloat16, tensor_scale=s))
        for scale, (want, _) in zip(scales, wants, strict=True):
            _same(run(x, w, scale), want)
            _same(layered(x, w, scale), want)
        (_, outs), grads = jax.jit(jax.value_and_grad(stepped, argnums=(0, 1), has_aux=True))(x, w)
    _same(outs, jnp.stack([out for out, _ in wants]))
    jax.tree.map(_same, grads, jax.tree.map(jnp.add, wants[0][1], wants[1][1]))


def test_a_delayed_scale_is_its_records_largest_finite_magnitude():
    """`nvfp4_amax` and `delayed_tensor_scale` (row 12721), reducing finite values alone from zero."""
    amax, scale = jax.jit(projections.nvfp4_amax), jax.jit(projections.delayed_tensor_scale)
    rule = jax.jit(bits.nvfp4_tensor_scale)
    for history, want in (((), 1.0), ((np.nan, np.inf, 3.0), rule(jnp.float32(3.0)))):
        assert float(scale(jnp.asarray(history, jnp.float32))) == float(want)
    assert float(amax(jnp.asarray([[np.nan, -5.0], [np.inf, 2.0]], jnp.float32))) == 5.0
    assert float(amax(jnp.zeros((0, 4), jnp.bfloat16))) == 0.0


@pytest.mark.parametrize("history", [0, 1.5, True])
def test_an_amax_history_is_a_whole_number_of_steps(history):
    """`LowPrecision.amax_history` (row 12721) refuses a history of no steps, one not an integer and a
    bool."""
    with pytest.raises(ValueError):
        LowPrecision(recipe="nvfp4", tensor_scaling="delayed", amax_history=history)


def test_grouped_nvfp4_decode_routes_to_weight_only_nvfp4_on_sm103_and_sm90():
    """Public decode-sized grouped `nvfp4_product` and `MxFp8Bank` calls emit Rime's weight-only
    `scale_mode='nvfp4_w'` and `'mxfp8_w'` launches on Blackwell and Hopper, matching float64 truth."""
    from jaxlib.mlir import ir
    from reference_error import assert_rows_near

    from dew.nn.kernels.lowered import reached_operations, rime_launch

    def composite_modes(lowered):
        def read(op):
            if rime_launch(op) != "rime.grouped_gmm":
                return None
            stated = ir.DictAttr(op.attributes["composite_attributes"])
            attrs = {stated[at].name: stated[at].attr for at in range(len(stated))}
            mode, gathers = (ir.StringAttr(attrs[name]).value for name in ("scale_mode", "gather_mode"))
            held = ir.RankedTensorType(op.operands[1].type).element_type
            return mode, str(held), "prologue_b" in attrs, gathers

        return reached_operations(lowered, read)

    bank, values = nvfp4_bank(19, 4, 256, 32)
    rows = _ints(23, 24, 256, dtype=jnp.bfloat16)
    sizes = jnp.asarray([5, 0, 11, 8], jnp.int32)
    gather = jnp.asarray([(i * 5 + 1) % 24 for i in range(24)], jnp.int32)
    mx_bank = formats.MxFp8Bank.of(jnp.asarray(values, jnp.bfloat16))
    for sm in ("sm103", "sm90"):
        with (generation.assumed(sm), jax.default_device(generation.compile_only_gpus(sm)[0]),
              generation.chosen(nvfp4="packed", grouped_matmul="rime")):
            nv_lowered = jax.jit(
                lambda x, sz, g: gemm.nvfp4_product(x, bank, sz, g, out_dtype=jnp.bfloat16)
            ).lower(rows, sizes, gather)
            mx_lowered = jax.jit(
                lambda x, sz, g: gemm.gemm(x, mx_bank, sz, gather=g, out_dtype=jnp.bfloat16)
            ).lower(rows, sizes, gather)
        nv_modes = composite_modes(nv_lowered)
        mx_modes = composite_modes(mx_lowered)
        assert nv_modes == [("nvfp4_w", "ui8", False, "gathered_rows")], (sm, nv_modes)
        assert mx_modes == [("mxfp8_w", "f8E4M3FN", False, "gathered_rows")], (sm, mx_modes)
    # At 128 rows per matrix the native weight-only tiles win; charging only the weight-only alternative
    # would decode the entire bank. At 65,536 of a wide matrix a 4-bit bank is decoded to bfloat16 once, and
    # an 8-bit one still read by the weight-only tiles: both far from where the reads price alike, as they do
    # within 1% of 128 by 256.
    for each, depth, width, four_bit in ((128, 512, 128, ("nvfp4_w", "ui8", False)),
                                         (65536, 4096, 1024, ("none", "bf16", False))):
        large, large_values = nvfp4_bank(19, 4, depth, width)
        large_mx = formats.MxFp8Bank.of(jnp.asarray(large_values, jnp.bfloat16))
        tokens = jax.ShapeDtypeStruct((4 * each, depth), jnp.bfloat16)
        with generation.assumed("sm103"), jax.default_device(generation.compile_only_gpus("sm103")[0]):
            for matrix, expected in ((large, four_bit), (large_mx, ("mxfp8_w", "f8E4M3FN", False))):
                lowered = jax.jit(lambda x, b, sz: gemm.gemm(x, b, sz, out_dtype=jnp.bfloat16)).lower(
                    tokens, matrix, jax.ShapeDtypeStruct((4,), jnp.int32))
                assert composite_modes(lowered) == [(*expected, "none")]

    with generation.assumed("sm103"), generation.chosen(nvfp4="packed", grouped_matmul="rime"):
        got_nv = jax.jit(lambda x, sz, g: gemm.nvfp4_product(
            x, bank, sz, g, out_dtype=jnp.float32, interpret_on_cpu=True))(rows, sizes, gather)
        got_mx = jax.jit(lambda x, sz, g: gemm.gemm(
            x, mx_bank, sz, gather=g, out_dtype=jnp.float32, precision=jax.lax.Precision.DEFAULT,
            interpret_on_cpu=True))(rows, sizes, gather)
    want_nv = grouped_truth(rows[gather], values, np.asarray(sizes))
    want_mx = grouped_truth(rows[gather], np.asarray(mx_bank.decoded(jnp.float32), np.float64),
                            np.asarray(sizes))
    assert_rows_near(np.asarray(got_nv, np.float64), want_nv, "nvfp4_w decode", scaled=1e-3)
    assert_rows_near(np.asarray(got_mx, np.float64), want_mx, "mxfp8_w decode", scaled=1e-3)

