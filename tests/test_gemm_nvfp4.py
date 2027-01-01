"""`gemm.nvfp4_product` (row 3621): E2M1 codes and E4M3 block scales decoded exactly (`NvFp4.decoded`,
in the staged order), the deferred factor applied to the fp32 accumulator before the one rounding. Rows of
small integers keep every product and sum a route makes exact, so a product is held to its values' float64
product (`_held`)."""

import dataclasses
import faulthandler
import itertools

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest
from jax.sharding import AxisType, NamedSharding, PartitionSpec
from low_precision_support import grouped_truth, nvfp4, routed
from model_support import saved_past_arguments

from dew.checkpoints import Checkpoints
from dew.nn.kernels import bits, formats, gemm, generation, mx_quantize
from dew.nn.kernels.hooks import Hook, Side
from dew.nn.numerics import Numerics
from dew.quantization import packed_values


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
