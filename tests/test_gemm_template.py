"""`dew.nn.kernels.templates.gemm`'s Triton, Mosaic GPU and TPU launches, interpreted on the CPU, held
to check 1 against `lax.ragged_dot` between the same hooks and casts; their CUDA and TPU lowerings."""

import collections
import contextlib
import dataclasses
import functools
import itertools

import jax
import jax.extend.core as jcore
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import COMPILES_ON_CPU, INTERPRETS, generations, lowers, runs
from jax.experimental.pallas import fuser
from jax.sharding import Mesh
from kernel_compile import lowered_for
from reference_error import assert_as_exact, with_gradients
from tuned import each_config

from dew._rime import facts as cost
from dew.nn import programs
from dew.nn.kernels import fused_gemm, gemm, generation, grouped_launch, grouped_matmul, tuning
from dew.nn.kernels.templates import bodies, compiling, mosaic_sm90, product, resources, tail
from dew.nn.kernels.templates.gemm import (
    allocations,
    derivation,
    hooks,
    mosaic_tgmm,
    pricing,
    quantized,
    tiling,
)
from dew.nn.kernels.templates.hooks import Hook, Side

pytestmark = pytest.mark.kernel

SIZES = (0, 70, 1, 129, 100, 0)
ROWS, DEPTH, WIDTH = 307, 128, 128
ROUTED = sum(SIZES)
SEEDS = 8
"""Each site's declared draws (`reference_error.seeds_for` of the plain program), sized paired with the
kernel's arm on armada at sites held one program bitwise to another before the gate's parity rule."""


def _wide(x):
    return x.astype(jnp.promote_types(x.dtype, jnp.float32))


def normed(x, mean_square, weight):
    """An RMS norm's apply as a prologue: rows scaled by their inverse root, depth by the weight."""
    return (_wide(x) * jax.lax.rsqrt(mean_square)[:, None] * weight[None, :]).astype(x.dtype)


def normed_broadcast(x, mean_square, weight):
    """`normed` with the mean square a `[rows, 1]` column, broadcast by its dimension of one."""
    return (_wide(x) * jax.lax.rsqrt(mean_square) * weight[None, :]).astype(x.dtype)


def gated(gate, up):
    """SwiGLU's product as the down projection's prologue, rounded where the reference rounds it."""
    activated = jax.nn.silu(_wide(gate)).astype(gate.dtype)
    return (_wide(activated) * _wide(up)).astype(gate.dtype)


def casted(x, scale):
    """A prologue returning fp32 from 16-bit rows: the template rounds it to the rows' dtype."""
    return _wide(x) * scale[None, :]


def _kernel_gradient(h, dy, sizes):
    """Each group's rows transposed times its cotangent rows, summed wide (a dense call's whole rows, its one
    group, where `sizes` is None): the kernel gradient the template stands for."""
    wide = jnp.promote_types(h.dtype, jnp.float32)
    h, dy = h.astype(wide), dy.astype(wide)
    if sizes is None:
        return jnp.dot(h.T, dy, preferred_element_type=wide)[None]
    matrices = jnp.zeros((len(sizes), h.shape[1], dy.shape[1]), wide)
    return jax.vjp(lambda m: jax.lax.ragged_dot(h, m, jnp.asarray(sizes), preferred_element_type=wide),
                   matrices)[1](dy)[0]


def biased(acc, bias):
    return acc + bias[None, :]


def biased_row(acc, bias):
    """`biased` with the bias a `[1, width]` row."""
    return acc + bias


def scaled(acc, scale):
    return acc * scale[None, :]


def scaled_rows(acc, scale):
    return acc * scale[:, None]


def doubled(acc):
    return acc, acc * 2


@dataclasses.dataclass(frozen=True)
class Case:
    """One call of the template: its hooks, their sides (`hooks.Side`) from the drawn inputs, its outputs."""
    prologue: object = None
    prologue_sides: object = lambda x, w, ms, nw, b, u, s: ()
    epilogue: object = None
    epilogue_sides: object = lambda x, w, ms, nw, b, u, s: ()
    out_dtypes: tuple = (jnp.bfloat16,)
    dense: bool = False


CASES = {
    "plain": Case(),
    "norm and bias": Case(normed, lambda x, w, ms, nw, b, u, s: (Side(ms, ("rows",)), Side(nw, ("depth",))),
                          biased, lambda x, w, ms, nw, b, u, s: (Side(b, ("columns",)),)),
    "gated prologue": Case(gated, lambda x, w, ms, nw, b, u, s: (Side(u, ("rows", "depth")),)),
    "cast prologue": Case(casted, lambda x, w, ms, nw, b, u, s: (Side(s, ("depth",)),)),
    "broadcast axes": Case(normed_broadcast,
                           lambda x, w, ms, nw, b, u, s: (Side(ms[:, None], ("rows", None)),
                                                          Side(nw, ("depth",))),
                           biased_row, lambda x, w, ms, nw, b, u, s: (Side(b[None, :], (None, "columns")),)),
    "scaled": Case(epilogue=scaled, epilogue_sides=lambda x, w, ms, nw, b, u, s: (Side(s, ("columns",)),),
                   out_dtypes=(jnp.float32,)),
    # Each row its own scale (routing weights'): a cooperative consumer reads its half's rows of it.
    "row scaled": Case(epilogue=scaled_rows,
                       epilogue_sides=lambda x, w, ms, nw, b, u, s: (Side(ms, ("rows",)),)),
    "two outputs": Case(epilogue=doubled, out_dtypes=(jnp.bfloat16, jnp.float32)),
    "wide output": Case(out_dtypes=(jnp.float32,)),
    "dense": Case(out_dtypes=(jnp.float32,), dense=True),
    "dense norm and bias": Case(normed,
                                lambda x, w, ms, nw, b, u, s: (Side(ms, ("rows",)), Side(nw, ("depth",))),
                                biased, lambda x, w, ms, nw, b, u, s: (Side(b, ("columns",)),), dense=True),
    "dense scaled": Case(epilogue=scaled,
                         epilogue_sides=lambda x, w, ms, nw, b, u, s: (Side(s, ("columns",)),),
                         out_dtypes=(jnp.float32,), dense=True),
    "dense two outputs": Case(epilogue=doubled, out_dtypes=(jnp.bfloat16, jnp.float32), dense=True),
}


def _draw(seed):
    rng = np.random.default_rng(seed)
    return (jnp.asarray(rng.normal(size=(ROWS, DEPTH)), jnp.bfloat16),
            jnp.asarray(rng.normal(size=(len(SIZES), DEPTH, WIDTH)) / np.sqrt(DEPTH), jnp.float32),
            jnp.asarray(rng.uniform(0.5, 2.0, size=(ROWS,)), jnp.float32),
            jnp.asarray(rng.normal(size=(DEPTH,)), jnp.float32),
            jnp.asarray(rng.normal(size=(WIDTH,)), jnp.float32),
            jnp.asarray(rng.normal(size=(ROWS, DEPTH)), jnp.bfloat16),
            jnp.asarray(rng.uniform(0.5, 1.5, size=(DEPTH,)), jnp.float32),
            jnp.asarray(rng.normal(size=(ROWS, WIDTH)), jnp.float32))


def _dew(case, **kw):
    def run(x, w, ms, nw, b, u, s):
        drawn = (x, w, ms, nw, b, u, s)
        outs = gemm.gemm(x, w[1] if case.dense else w, None if case.dense else jnp.asarray(SIZES),
                             prologue=Hook(case.prologue, case.prologue_sides(*drawn)),
                             epilogue=Hook(case.epilogue, case.epilogue_sides(*drawn)),
                             out_dtype=case.out_dtypes[0],
                             out_dtypes=case.out_dtypes if len(case.out_dtypes) > 1 else None, **kw)
        return outs if isinstance(outs, tuple) else (outs,)
    return run


def _rounded_through(array, dtype):
    """`array` rounded to `dtype` in value, its gradient passed straight through: a truth's operand rounded
    as the law rounds it (the compute dtype's), nothing else."""
    return array + jax.lax.stop_gradient(array.astype(dtype).astype(array.dtype) - array)


def _plain(case, *, truth: bool = False):
    """The program the template stands for.
    As `truth`, on float64 inputs: the operands rounded as the program does (forward only), no more."""
    def operand(array, dtype):
        return _rounded_through(array, dtype) if truth else array.astype(dtype).astype(array.dtype)

    def run(x, w, ms, nw, b, u, s):
        drawn, h = (x, w, ms, nw, b, u, s), x
        if case.prologue is not None:
            h = operand(case.prologue(x, *(side.value for side in case.prologue_sides(*drawn))), jnp.bfloat16)
        wide = jnp.promote_types(x.dtype, jnp.float32)
        matrix = operand(w, jnp.bfloat16).astype(h.dtype)
        if case.dense:
            acc = jnp.dot(h, matrix[1], preferred_element_type=wide)
        else:
            acc = jax.lax.ragged_dot(h, matrix, jnp.asarray(SIZES), preferred_element_type=wide)
        if case.epilogue is not None:
            acc = case.epilogue(acc, *(side.value for side in case.epilogue_sides(*drawn)))
        outs = acc if isinstance(acc, tuple) else (acc,)
        dtypes = (jnp.float64,) * len(outs) if truth else case.out_dtypes
        return tuple(out.astype(dtype) for out, dtype in zip(outs, dtypes, strict=True))
    return run


def _drop(f):
    """`f` of the drawn inputs but the cotangent weights."""
    return lambda x, w, ms, nw, b, u, s, ct: f(x, w, ms, nw, b, u, s)


COOPERATIVE = tiling.Tiles(128, 128, 64, 3, 1, warpgroups=2, family='wgmma')
"""A tile two consumer warpgroups compute, on one multiprocessor."""

FED = dataclasses.replace(COOPERATIVE, family=mosaic_sm90.FED.name)
"""`COOPERATIVE` without a producer: its first consumer issues the rings' loads (`fed.ConsumerFed`)."""

PINGPONG = dataclasses.replace(COOPERATIVE, pingpong=True)
"""`COOPERATIVE`'s two consumers taking alternate tiles whole, their products in turn (ping-pong)."""

PINGPONG_PAIRED = dataclasses.replace(PINGPONG, cluster=2)
"""`PINGPONG` with the matrix's blocks both row tiles read loaded once for the pair (multicast), each
program's owning consumer releasing its slots: CUTLASS's sm90 ping-pong on its 2 x 1 cluster."""


PAIRED = dataclasses.replace(COOPERATIVE, cluster=2)
"""`COOPERATIVE` on a pair of multiprocessors a cluster, the forward's two row tiles of a group sharing its
matrix's blocks (the interpreter runs the pair's two programs, each loading the shared block whole)."""


def a_cooperative_tile_holds_check_1_with_its_hooks(case: str, forward: tiling.Tiles) -> None:
    """A cooperative tile's check 1 with its hooks at one case and forward tile, interpreted on a CPU and
    compiled on a Hopper GPU."""
    spec = CASES[case]
    pinned = {grouped_matmul.MosaicGmm: forward, grouped_matmul.MosaicTgmm: COOPERATIVE}
    with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"), tuning.pinned(pinned):
        dew = jax.jit(_drop(_dew(spec, interpret_on_cpu=True, precision="default")))
        assert_as_exact(dew, jax.jit(_drop(_plain(spec))), _draw, f"{case} at {forward}",
                        seeds=SEEDS, truth_fn=_drop(_plain(spec, truth=True)))


def _gradient_draw(case: Case, base=None):
    """`base`'s draw (`_draw` by default) of a case's inputs with a cotangent for each of its outputs, in the
    output's dtype, so each arm and the float64 truth pull back the same values."""
    def draw(seed):
        rng = np.random.default_rng(seed + 1000)
        cotangents = tuple(jnp.asarray(rng.normal(size=(ROWS, WIDTH)), dtype) for dtype in case.out_dtypes)
        return (*(base or _draw)(seed)[:7], cotangents)
    return draw


def _gradients(run):
    """`run`'s outputs and every input's gradient under the drawn cotangents (`with_gradients`)."""
    return with_gradients(lambda *operands: tuple(run(*operands)))


GRADIENT_CELLS = [
    *((case, name) for case in ("gated prologue", "cast prologue", "broadcast axes")
      for name in ("sm80", "sm90", "v5e")),
    ("norm and bias", "sm80"), ("norm and bias", "sm90"), ("dense norm and bias", "v5e"),
    ("scaled", "sm80"), ("scaled", "v5e"), ("dense scaled", "sm90"),
    ("two outputs", "sm90"), ("two outputs", "v5e"), ("dense two outputs", "sm80"), ("wide output", "sm90")]
"""`CASES` with hooks or a wide output on the gate's arms, a covering of their pairs: each prologue (its one
case on every arm), each epilogue, a dense and a grouped product and an fp32 output on every arm, 19 cells
where their product took 30."""


@pytest.mark.parametrize(("case", "generation_name"),
                         [pytest.param(case, name, marks=runs(name)) for case, name in GRADIENT_CELLS],
                         ids=[f"{case}-{name}" for case, name in GRADIENT_CELLS])
def test_the_templates_gradients_hold_check_1(generation_name, case):
    """The template's own reverse mode against JAX's derivative of the plain program, from float64 truth.
    Gate arms: A100 Triton; H100 Mosaic GPU; v5e Mosaic TPU, the launches a v6e runs at other tiles."""
    spec = CASES[case]
    with generation.assumed(generation_name):
        assert_as_exact(_gradients(_dew(spec, interpret_on_cpu=True)), _gradients(_plain(spec)),
                        _gradient_draw(spec), f"{case} gradients on {generation_name}", seeds=SEEDS,
                        truth_fn=_gradients(_plain(spec, truth=True)))


@pytest.mark.parametrize("generation_name", generations("sm80", "sm90"))
def test_every_variant_of_the_mosaic_launches_holds_check_1(generation_name):
    """`KernelOp.variants`, the derived tile and its legal neighbours an opt-in tuning run may time,
    so the tuner times only configs proven here."""
    rows, depth, width = 136, 128, 256
    sizes, split = jnp.asarray([70, 66], jnp.int32), 70

    def draw(seed):
        rng = np.random.default_rng(seed)
        return (jnp.asarray(rng.normal(size=(rows, depth)), jnp.bfloat16),
                jnp.asarray(rng.normal(size=(2, depth, width)) / 8, jnp.bfloat16),
                jnp.asarray(rng.normal(size=(rows, width)), jnp.bfloat16))

    def forward(x, w, dy):
        del dy
        return gemm.gemm(x, w, sizes, out_dtype=jnp.bfloat16, interpret_on_cpu=True)

    def plain_forward(x, w, dy, wide=jnp.float32, out=jnp.bfloat16):
        del dy
        w = w.astype(wide)
        return jnp.concatenate([x[:split].astype(wide) @ w[0], x[split:].astype(wide) @ w[1]]).astype(out)

    def gradient(x, w, dy):
        del w
        return gemm.gemm_t(x, dy, sizes, out_dtype=jnp.float32, interpret_on_cpu=True)

    def plain_gradient(x, w, dy, wide=jnp.float32, out=jnp.float32):
        del w
        x, dy = x.astype(wide), dy.astype(wide)
        return jnp.stack([x[:split].T @ dy[:split], x[split:].T @ dy[split:]]).astype(out)

    calls = [(grouped_matmul.MosaicGmm, forward, plain_forward)]
    if generation.gpu_target(generation_name).wgmma:
        calls.append((grouped_matmul.MosaicTgmm, gradient, plain_gradient))
    with generation.assumed(generation_name), generation.chosen(grouped_matmul="mosaic"):
        for kernel, dew, plain in calls:
            configs = each_config(kernel, dew, *draw(0))
            assert len(configs) > 1, kernel.__name__
            for pin, config in configs:
                with tuning.pinned({pin: config}):
                    assert_as_exact(dew, jax.jit(plain), draw, f"{kernel.__name__} at {config}", seeds=SEEDS,
                                    truth_fn=functools.partial(plain, wide=jnp.float64, out=jnp.float64))


ROW_PARTIALS = (None, quantized.Form(64, transposed=True, summed=True))
"""A product's outputs' forms where its second is its rows' partial sums: each 64-column block's."""


def silu_summed(acc):
    """A product rounded to bf16 beside its SiLU, the second summed over its rows' blocks (`ROW_PARTIALS`)."""
    return acc, jax.nn.silu(acc)


ROW_SUMMED = hooks.StatedEpilogue(silu_summed, (), out_forms=ROW_PARTIALS)
"""`silu_summed` stating its second output's form (`hooks.Formed`)."""


def silu_alone(acc):
    """A product's SiLU, its one output summed over its rows' blocks (`ROW_SUMS`): an indexer's form."""
    return jax.nn.silu(acc)


ROW_SUMS = hooks.StatedEpilogue(silu_alone, (), out_forms=(quantized.Form(64, transposed=True, summed=True),))
"""`silu_alone` stating its one output's form, a call's capability probe of one output dtype reads
(`gemm.epilogue_capable`)."""


@INTERPRETS
@pytest.mark.parametrize("kernel", ["mosaic", "xla"])
@pytest.mark.parametrize("block", [64, 24])
@pytest.mark.parametrize("rows", [256, 200], ids=["whole shares", "a clipped last share"])
def test_a_dense_products_row_sums_stored_as_its_blocks_partials_hold_check_1(kernel, block, rows):
    """`a_dense_products_row_sums_hold_check_1`, interpreted, and natively on a GPU (`test_gpu_gemm`)."""
    a_dense_products_row_sums_hold_check_1(kernel, block, rows=rows)
    staged = quantized.formed(COOPERATIVE, ROW_PARTIALS)
    for whole in (True, False):
        quantized.typed_outputs((jnp.bfloat16, jnp.float32), ROW_PARTIALS, staged, whole=whole)
    with pytest.raises(ValueError):
        quantized.typed_outputs((jnp.bfloat16, jnp.float32), ROW_PARTIALS, staged, whole=False,
                                scattered=True)


def a_dense_products_row_sums_hold_check_1(kernel, block, target="sm90", rows=256):
    """A dense product whose epilogue's second output is stored summed (`quantized.Form.summed`): each
    `block`-column block's row sums of the epilogue's own values, `[width // block, rows]` fp32, each block's
    as the product's own blocks sum them, so no `[rows, width]` value is stored for a row reduction after a
    product (the algebra pass's); a `target`'s launch, and XLA's program, on par with the product's
    blocks summed whole (check 1) against float64, its `rows` whole 128-row shares or its last share past
    the rows' end, whose chunk of one stored column a linear bulk copy would run into its next column, its
    rows within them stored by the warpgroup's threads (`stores.clipped_rows`); a block no power of two its
    own columns (24: an indexer's 24 heads' sums, which a block's column shift grouped
    in 16s, dropping its trailing columns). A grouped call whose groups start mid-tile stores each group's
    own rows of a share (`test_a_grouped_products_row_sums_are_its_blocks_wherever_its_groups_start`); a
    scattered one's rows, landing a row at a time, take no form."""
    depth, width = 128, 192
    forms = (None, quantized.Form(block, transposed=True, summed=True))

    def draw(seed):
        rng = np.random.default_rng(seed)
        return (jnp.asarray(rng.normal(size=(rows, depth)), jnp.bfloat16),
                jnp.asarray(rng.normal(size=(depth, width)) / np.sqrt(depth), jnp.bfloat16))

    def summed(x, w):
        epilogue = Hook(hooks.StatedEpilogue(silu_summed, (), out_forms=forms))
        with generation.assumed(target), generation.chosen(grouped_matmul=kernel):
            product, partials = gemm.gemm(x, w, None, epilogue=epilogue, out_dtype=jnp.bfloat16,
                                          out_dtypes=(jnp.bfloat16, jnp.float32), interpret_on_cpu=True)
        assert partials.shape == (width // block, rows), partials.shape
        return product, partials

    def whole(x, w, wide=jnp.float32, out=jnp.bfloat16):
        acc = jnp.dot(x.astype(wide), w.astype(wide))
        return acc.astype(out), jax.nn.silu(acc).reshape(rows, width // block, block).sum(axis=-1).T

    with tuning.seen() as launched:
        jax.eval_shape(summed, *draw(0))
    templated = [each for each in launched if isinstance(each.op, grouped_matmul.MosaicGmm)]
    assert bool(templated) == (kernel == "mosaic"), launched
    assert_as_exact(jax.jit(summed), jax.jit(whole), draw, f"row partials on {kernel}", seeds=SEEDS,
                    truth_fn=functools.partial(whole, wide=jnp.float64, out=jnp.float64))


@INTERPRETS
@pytest.mark.parametrize("sizes", [(128, 128, 128), (100, 156, 128)], ids=["whole tiles", "mid-tile"])
@pytest.mark.parametrize("generation_name", ["sm90", "sm80"])
def test_a_grouped_products_row_sums_are_its_blocks_wherever_its_groups_start(generation_name, sizes):
    """Row 17199: a grouped product of three groups (`np` sizes, known as it traces), each its own matrix, its
    epilogue's second output stored summed (`ROW_SUMMED`): groups of whole tiles (`row_tiles.whole_tiles`: a
    vmapped batch's of its sequence's length), each tile's shares storing their whole rows as a dense call's
    do, or groups starting mid-tile (a mixture's experts'), each group's walk storing its own rows of a share
    alone by the warpgroup's threads (`stores.staged`, `gathered.transposed_share`), another group's beside
    them left to its own walk; an sm90's launch, and an sm80's staging its outputs in chunks copied through
    its registers (`stores.Registers`), interpreted on par with each group's product summed whole (check 1)
    against float64, and capable at either sizes (`gemm.epilogue_capable`'s `group_sizes`)."""
    rows, depth, width, groups = 384, 128, 256, 3
    sizes = np.asarray(sizes, np.int32)
    owner = np.repeat(np.arange(groups, dtype=np.int32), sizes)  # each row's group, indexed as the arms index

    def draw(seed):
        rng = np.random.default_rng(seed)
        return (jnp.asarray(rng.normal(size=(rows, depth)), jnp.bfloat16),
                jnp.asarray(rng.normal(size=(groups, depth, width)) / np.sqrt(depth), jnp.bfloat16))

    def summed(x, w):
        with generation.assumed(generation_name), generation.chosen(grouped_matmul="mosaic"):
            product, partials = gemm.gemm(x, w, sizes, epilogue=Hook(ROW_SUMMED), out_dtype=jnp.bfloat16,
                                          out_dtypes=(jnp.bfloat16, jnp.float32), interpret_on_cpu=True)
        assert partials.shape == (width // 64, rows), partials.shape
        return product, partials.sum(axis=0)

    def whole(x, w, wide=jnp.float32, out=jnp.bfloat16):
        acc = jnp.einsum("td,tdw->tw", x.astype(wide), w[owner].astype(wide))
        return acc.astype(out), jax.nn.silu(acc).sum(axis=-1)

    with tuning.seen() as launched:
        jax.eval_shape(summed, *draw(0))
    assert any(isinstance(each.op, grouped_matmul.MosaicGmm) for each in launched), launched
    assert_as_exact(jax.jit(summed), jax.jit(whole), draw, f"row partials of groups {sizes}", seeds=SEEDS,
                    truth_fn=functools.partial(whole, wide=jnp.float64, out=jnp.float64))
    with generation.assumed(generation_name), generation.chosen(grouped_matmul="mosaic"):
        assert gemm.epilogue_capable(*draw(0), out_dtype=jnp.float32, epilogue=Hook(ROW_SUMS),
                                     group_sizes=sizes)


def _indexer_row_sums(sizes: np.ndarray) -> tuple:
    """An indexer's shape: `len(sizes)` batches' windows of 128-deep keys by 512 query columns, the batches
    the call's groups at `sizes` (`np`, stated), its epilogue's one output its rows' 64-column partial sums
    stored transposed (`ROW_SUMS`): the call, the template's launch named within its trace, wherever a
    compile traces it, and its abstract operands."""
    rows, depth, width = int(sizes.sum()), 128, 512

    def summed(x, w):
        with generation.chosen(grouped_matmul="mosaic"):
            return gemm.gemm(x, w, sizes, epilogue=Hook(ROW_SUMS), out_dtype=jnp.float32)

    return summed, (jax.ShapeDtypeStruct((rows, depth), jnp.bfloat16),
                    jax.ShapeDtypeStruct((len(sizes), depth, width), jnp.bfloat16))


@COMPILES_ON_CPU
@lowers("sm80")
def test_an_a100s_indexer_shaped_products_row_sums_compile_staged_through_its_registers():
    """Row 17199 follow-up: an indexer's shape on an A100, two batches' 1024 windows of 128-deep keys by 512
    query columns (`np` sizes of whole tiles), its epilogue's one output its rows' 64-column partial sums
    stored transposed (`ROW_SUMS`): mma.sync's launch takes the form, its output staged in chunks
    (`quantized.formed`, whole slices of its accumulator: `Issuer.sliced_columns`) each written in its form
    and copied out through its registers (`stores.Registers`), where it staged each tile whole and the call
    fell to XLA's f32 product of every column; its kernel compiles within the A100's resources, its sizes
    stated to the compiled program as to the call (a pinned launch's abstract operands state none)."""
    import kernel_compile as kc
    from fla_gdn_support import KernelCase

    sizes = np.full((2,), 1024, np.int32)
    summed, shapes = _indexer_row_sums(sizes)
    with generation.assumed("sm80"), generation.chosen(grouped_matmul="mosaic"):
        with tuning.seen() as launched:
            jax.eval_shape(summed, *shapes)
        capable = gemm.epilogue_capable(*shapes, out_dtype=jnp.float32, epilogue=Hook(ROW_SUMS),
                                        group_sizes=sizes)
    [launch] = [each for each in launched if isinstance(each.op, grouped_matmul.MosaicGmm)]
    tile = launch.config
    assert capable and isinstance(tile, tiling.Tiles) and tile.staging is not None, (capable, tile)
    case = KernelCase("indexer-shaped row sums", lambda: (summed, shapes))
    found = kc.compile_mosaic_kernels([case], "sm80")
    assert len(found) == 1 and found[0].get("kernels"), [each.get("error") for each in found]
    assert not (failed := kc.mosaic_failures(found)), failed


def _three_heads_agreements(acc):
    """An indexer's agreements of a tile: each relu at the heads' scale (`sparse_selection`'s)."""
    return (jnp.maximum(acc, 0) * 128 ** -0.5,)


def _indexer_scores(block):
    """A B200's indexer scores of `block` query heads (`np` sizes of whole tiles: two batches' 1024 windows
    of 128-deep keys by 64 queries' heads), each row's relus summed over its query's adjacent heads, stored
    transposed, its launch Mosaic's."""
    sizes = np.full((2,), 1024, np.int32)
    epilogue = Hook(hooks.StatedEpilogue(_three_heads_agreements, (), out_forms=(
        quantized.Form(block, transposed=True, summed=True),)))

    def scores(keys, queries):
        with generation.chosen(grouped_matmul="mosaic"):
            return gemm.gemm(keys, queries, sizes, epilogue=epilogue, out_dtype=jnp.float32,
                             out_dtypes=(jnp.float32,))

    return scores, (jax.ShapeDtypeStruct((2048, 128), jnp.bfloat16),
                    jax.ShapeDtypeStruct((2, 128, 64 * block), jnp.bfloat16))


def _dense_row_sums(block):
    """A dense product of 256 rows by 192 columns beside its SiLU's sums over each row's `block` columns
    (`test_a_dense_products_row_sums_stored_as_its_blocks_partials_hold_check_1`'s), its launch Mosaic's."""
    epilogue = Hook(hooks.StatedEpilogue(silu_summed, (), out_forms=(
        None, quantized.Form(block, transposed=True, summed=True))))

    def summed(x, w):
        with generation.chosen(grouped_matmul="mosaic"):
            return gemm.gemm(x, w, None, epilogue=epilogue, out_dtype=jnp.bfloat16,
                             out_dtypes=(jnp.bfloat16, jnp.float32))

    return summed, (jax.ShapeDtypeStruct((256, 128), jnp.bfloat16),
                    jax.ShapeDtypeStruct((128, 192), jnp.bfloat16))


@COMPILES_ON_CPU
@pytest.mark.parametrize(("target", "call", "block"), [
    pytest.param("sm100", _indexer_scores, 3, marks=lowers("sm100"), id="b200 three heads"),
    pytest.param("sm90", _dense_row_sums, 24, marks=lowers("sm90"), id="h100 24 columns"),
    pytest.param("sm100", _dense_row_sums, 24, marks=lowers("sm100"), id="b200 24 columns")])
def test_a_launch_storing_its_rows_block_sums_compiles_within_the_resources_it_plans(target, call, block):
    """Row 17199 review: a launch storing its rows' sums over blocks splitting its accumulator's fragments
    (`quantized.Form(block, summed)`): a B200's indexer scores of three heads, whose sums mma.sync's launch
    takes (tcgen05's 64-column read-out holds no whole group of three), and a product's SiLU summed over 24
    columns, a block no power of two. Each block reduces over the slices of the accumulator its columns
    touch, its boundary fragments with it, a block at a time, each stored as it comes (`quantized.BlockRows`,
    `block_spans`). Its kernel, as a call's certification settles it, compiles within the registers its
    model plans (the masked slices among them, `quantized.written_registers`) and the shared memory it
    plans (the reduction scratch Mosaic GPU reserves for those sums, `stores.Output.reduces`: it asked 2048
    bytes past its plan, past the budget at a deeper ring), and spills nothing, where a mask over the whole
    chunk a block spilled 5 KB a thread at every tile tried."""
    import kernel_compile as kc
    from fla_gdn_support import KernelCase

    function, shapes = call(block)
    found = kc.compile_mosaic_kernels([KernelCase(f"{block}-column block sums", lambda: (function, shapes))],
                                      target)
    assert len(found) == 1 and found[0].get("kernels"), [each.get("error") for each in found]
    assert not (failed := kc.mosaic_failures(found, traced_models=True)), failed


@pytest.mark.parametrize(("call", "block", "unit", "read"), [
    (_dense_row_sums, 32, 32, 32), (_dense_row_sums, 24, 24, 64), (_indexer_scores, 3, 3, 64)],
    ids=["32-column sums", "24-column sums", "three heads"])
def test_a_block_summed_epilogue_reads_a_32_column_staging_out_at_whole_blocks_alone(call, block, unit, read):
    """A launch storing its rows' sums over blocks of columns (`quantized.Form(block, summed)`) on a B200:
    its whole program restricted at a unit of its blocks binds it local at that unit (`locality.proven`,
    `hooks.local_unit`), not at any slice (`hooks.column_local`), so a tcgen05 tile staging 32 columns reads
    it out 32 at a time where its blocks are 32 columns (row 17199's review: its issuer's 64 doubled the
    live accumulator and side columns where it was taken as not local), and at its issuer's own 64 where
    no 32-column chunk holds whole blocks (24, three), as the call's read-out decision states it for its
    kernel and its register model (`hooks.read_out`)."""
    from dew.nn.kernels.grouped_mosaic import _stored_dtypes
    from dew.nn.kernels.templates import stores

    function, shapes = call(block)
    with generation.assumed("sm100"), tuning.seen() as seen:
        jax.eval_shape(function, *shapes)
        target = generation.gpu_target()
    [launch] = [each for each in seen if isinstance(each.op, grouped_matmul.MosaicGmm)]
    bound = launch.arguments.arguments["hooks"]
    tile = tiling.Tiles(128, 64, 64, 4, 1, family="tcgen05", staging=(32, stores.OUTPUT_BUFFERS))
    family = pricing.family_of(tile, jnp.bfloat16, target)
    dtypes = _stored_dtypes(launch.arguments)
    forms = quantized.forms_of(bound.out_forms, dtypes)
    assert hooks.local_unit(bound.epilogue) == unit and not hooks.column_local(bound.epilogue), bound
    reading = hooks.read_out(family, (tile.share, pricing.tile_columns(tile, family)), dtypes, forms,
                             tile.staging, bound.epilogue)
    assert reading.columns == read, reading


def test_an_a100s_indexer_shaped_row_sums_replay_for_tuning_at_their_stated_sizes():
    """Row 17199 review: the indexer-shaped call's launch as the tuner records, keys, stores and times it
    (`tuning.seen`, `tuning_run`) states its groups' sizes by their values, as the call does (`tuning.shapes`:
    a host constant as itself; its key's `tuning.Stated`): the tile it took storing whole-tile groups' forms
    is legal on its record's replay (`tuning_run._legal`), the operands the tuner times it on are drawn for
    its traced operands alone, its sizes as stated (`KernelOp.drawn`), and its launch at that tile runs on
    them, its stored launch rebuilds those sizes and its key, and its key tells it from a call of other
    sizes, where a record of their shape alone took no such tile, keyed both alike, and drew sizes into a
    side operand's place."""
    import json

    from dew.nn.kernels import pick_store, tuning_run

    def observed(sizes):
        summed, shapes = _indexer_row_sums(sizes)
        with tuning.seen() as seen:
            jax.eval_shape(summed, *shapes)
        [call] = [each for each in seen if isinstance(each.op, grouped_matmul.MosaicGmm)]
        return call

    sizes = np.full((2,), 1024, np.int32)
    with generation.assumed("sm80"), generation.chosen(grouped_matmul="mosaic"):
        call, other = observed(sizes), observed(np.asarray([1536, 512], np.int32))
        assert isinstance(call.config, tiling.Tiles) and call.config.staging is not None, call.config
        assert tuning_run._legal(call, call.config), call.config
        arrays, fill = tuning_run.materialized(call.op, call.arguments)
        args, kwargs = fill(arrays)
        assert len(arrays) == len(tuning.stand_ins(call.arguments)), arrays
        np.testing.assert_array_equal(call.op.bind(*args, **kwargs).arguments["sizes"], sizes)
        with tuning.pinned({type(call.op): call.config}), tuning.seen() as replayed:
            jax.eval_shape(lambda: call.op(*args, **kwargs))
        assert [each.config for each in replayed] == [call.config], replayed
    stored = pick_store._launch(json.loads(json.dumps(pick_store._launch_json(call.keyed))))
    [held] = [value for value in stored.arguments.values() if isinstance(value, np.ndarray)]
    np.testing.assert_array_equal(held, sizes)
    assert stored.autotuning_cache_key == call.keyed.autotuning_cache_key
    assert call.keyed.autotuning_cache_key != other.keyed.autotuning_cache_key


@pytest.mark.parametrize("name", ["sm90", "sm100"])
def test_a_96_deep_product_runs_its_last_step_partial_rather_than_copy_its_operands_padded(name):
    """Row 17199: an indexer's keys times its queries, 96 deep in bf16 (8192 keys, 32768 query columns), on
    an H100 and a B200: its tile's step one swizzled tile (64, `mosaic_gpu.partial_step`), its last step run
    partial over the depth (TMA's bounded loads, `_partial_axes`), priced below a 128-deep step's tile beside
    the copies padding both operands to 128 (`_padded_seconds`), so its launch pads neither operand."""
    rows, depth, width = 8192, 96, 32768

    def product(keys, queries):
        return gemm.gemm(keys, queries, None, out_dtype=jnp.float32)

    shapes = (jax.ShapeDtypeStruct((rows, depth), jnp.bfloat16),
              jax.ShapeDtypeStruct((depth, width), jnp.bfloat16))
    with generation.assumed(name), generation.chosen(grouped_matmul="mosaic"), tuning.seen() as launched:
        traced = jax.make_jaxpr(product)(*shapes)
    [tile] = [each.config for each in launched if isinstance(each.op, grouped_matmul.MosaicGmm)]
    assert isinstance(tile, tiling.Tiles) and tile.block_k == 64, tile
    padded = [str(eq) for eq in programs.equations(traced.jaxpr) if eq.primitive.name == "pad"]
    assert not padded, padded


DECODE_CELLS = [("sm80", False, 256, 384), ("sm80", True, 2048, 1024), ("sm90", False, 2048, 1024),
                ("sm90", True, 256, 384)]
"""Each GPU in each orientation, at each extent by turns: every pair of a GPU, an orientation and an extent
meets in some cell (a covering of their pairs), 4 cells where their product took 8."""


@INTERPRETS
@pytest.mark.parametrize(("generation_name", "transpose_rhs", "depth", "width"), DECODE_CELLS,
                         ids=[f"{g}-{t}-{d}x{w}" for g, t, d, w in DECODE_CELLS])
def test_a_decode_steps_dense_product_runs_swapped_and_holds_check_1(generation_name, transpose_rhs, depth,
                                                                    width):
    """Swapped tile on mma.sync (matrix the MMA's rows, row 1762); warpgroup MMA's own, its swap slower.
    `_decode_split`: unsplit, a GH200's 4096 x 4096 decode ran 16 programs on 132 SMs, behind XLA's."""
    rows = 4

    def draw(seed):
        rng = np.random.default_rng(seed)
        x = jnp.asarray(rng.normal(size=(rows, depth)), jnp.bfloat16)
        shape = (width, depth) if transpose_rhs else (depth, width)
        return x, jnp.asarray(rng.normal(size=shape) / 16, jnp.bfloat16)

    def dew(x, w):
        return gemm.gemm(x, w, None, out_dtype=jnp.bfloat16, transpose_rhs=transpose_rhs,
                         interpret_on_cpu=True)

    def plain(x, w, wide=jnp.float32, out=jnp.bfloat16):
        w = w.T if transpose_rhs else w
        return jnp.dot(x.astype(wide), w.astype(wide)).astype(out)

    launch = grouped_matmul.MosaicGmm()
    matrix = (1, width, depth) if transpose_rhs else (1, depth, width)
    bound = launch.bind(jax.ShapeDtypeStruct((rows, depth), jnp.bfloat16),
                        jax.ShapeDtypeStruct(matrix, jnp.bfloat16), jax.ShapeDtypeStruct((1,), jnp.int32),
                        out_dtype="bfloat16", trans_rhs=transpose_rhs, interpret=True, dense=True)
    with generation.assumed(generation_name), generation.chosen(grouped_matmul="mosaic"):
        tile = launch.derived(bound, generation.gpu_target())
        assert tile is not None and launch.legal(bound, tile, generation.gpu_target()), tile
        assert_as_exact(dew, jax.jit(plain), draw, f"swapped {rows}x{depth}x{width}", seeds=SEEDS,
                        truth_fn=functools.partial(plain, wide=jnp.float64, out=jnp.float64))


def test_an_a100s_decode_product_prices_its_swapped_tile_at_every_height():
    """An A100's 2048 x 2048 decode product (4 rows, its matrix lying `[width, depth]`) weighs its swapped
    call's derivations at every height of the matrix's rows (`MosaicGmm._swapped_tiles`), each at its split,
    and runs at a tile no slower than the least of them, a shorter one than the tallest its registers hold:
    on the GPU the tallest, 384 x 32 x 32 at 16 splits, ran behind 128 x 32 x 64 at 6, at the same 96
    programs."""
    from dew.nn.kernels.templates.gemm import pricing

    rows, depth, width = 4, 2048, 2048
    launch = grouped_matmul.MosaicGmm()
    bound = launch.bind(jax.ShapeDtypeStruct((rows, depth), jnp.bfloat16),
                        jax.ShapeDtypeStruct((1, width, depth), jnp.bfloat16),
                        jax.ShapeDtypeStruct((1,), jnp.int32), out_dtype="bfloat16", trans_rhs=True,
                        interpret=False, dense=True)
    with generation.assumed("sm80"):
        target = generation.gpu_target()
        tile = launch.derived(bound, target)
        heights = launch._swapped_tiles(bound, target)

        def split(each):
            return dataclasses.replace(each, splits=pricing.best_splits(launch._priced(bound, each, target),
                                                                        each.stages))

        priced = [launch._walk_seconds(bound, split(each), target) for each in heights]
        least = heights[priced.index(min(priced))]
        assert len(heights) > 1 and least.block_m < max(each.block_m for each in heights), (heights, priced)
        assert launch._walk_seconds(bound, tile, target) <= min(priced), (tile, heights, priced)


@pytest.mark.parametrize("generation_name", ["sm80", "sm90"])
@pytest.mark.parametrize("transpose_rhs", [False, True])
def test_a_swapped_dense_product_lowers_for_cuda(generation_name, transpose_rhs):
    """An M=1 decode dot (row 483), swapped and split (row 4491); plain, its Hopper launch prefetching
    its matrix before its wait (row 3601), freeing the next as loads issue; settled (`bodies.settled`,
    an engine's weights), its producer copies its first stages before its own wait (rows 5487, 14190)."""
    rows, depth, width = 1, 2048, 2048
    launch = grouped_matmul.MosaicGmm()
    matrix = (1, width, depth) if transpose_rhs else (1, depth, width)
    args = (jax.ShapeDtypeStruct((rows, depth), jnp.bfloat16), jax.ShapeDtypeStruct(matrix, jnp.bfloat16),
            jax.ShapeDtypeStruct((1,), jnp.int32))
    options = {"out_dtype": "bfloat16", "trans_rhs": transpose_rhs, "interpret": False, "dense": True}
    mesh = generation.gpu_mesh(Mesh(np.array(jax.devices()[:1]), ("data",)), generation_name)

    def stated(x, matrix, sizes):
        with bodies.settled(matrix):
            return launch.replace(config=plain)(x, matrix, sizes, **options)

    with generation.assumed(generation_name), jax.sharding.use_abstract_mesh(mesh):
        bound, target = launch.bind(*args, **options), generation.gpu_target()
        tile = launch.derived(bound, target)
        pinned = dataclasses.replace(tile, swapped=True, splits=2)
        plain = dataclasses.replace(tile, swapped=False, splits=1)
        settles = generation_name == "sm90" and launch.legal(bound, plain, target)
        for config in {tile, *(each for each in (pinned, plain) if launch.legal(bound, each, target))}:
            traced = jax.jit(functools.partial(launch.replace(config=config), **options)).trace(*args)
            traced.lower(lowering_platforms=("cuda",))
            walked = [each.primitive for each in programs.equations(traced.jaxpr.jaxpr)]
            kernels = sum(each in programs.NATIVE_KERNELS for each in walked) * (generation_name == "sm90")
            assert [each.name for each in walked].count("griddepcontrol_launch_dependents") == 2 * kernels
            assert _copied_ahead(traced.jaxpr.jaxpr) == 0
        if settles:
            traced = jax.jit(stated).trace(*args)
            traced.lower(lowering_platforms=("cuda",))
            assert _copied_ahead(traced.jaxpr.jaxpr) > 0
    if settles:
        # Compiled for a compile-only H100, its matrix an entry parameter the program never writes, a loop's
        # state carried unchanged too; donated and written over by an output, refused
        # (`compiling.settled_reads`).
        on_gpu = jax.sharding.NamedSharding(Mesh(np.array(generation.compile_only_gpus("sm90")), ("data",)),
                                            jax.sharding.PartitionSpec())
        placed = [jax.ShapeDtypeStruct(arg.shape, arg.dtype, sharding=on_gpu) for arg in args]
        looped = jax.jit(lambda x, matrix, sizes: jax.lax.fori_loop(
            0, sizes[0], lambda _, rows: stated(rows, matrix, sizes), x))
        with generation.assumed("sm90"):
            compiling.settled_reads(jax.jit(stated).trace(*placed).lower().compile())
            compiling.settled_reads(looped.trace(*placed).lower().compile())
            donated = jax.jit(lambda x, matrix, sizes: (stated(x, matrix, sizes), matrix * 2),
                              donate_argnums=1)
            with pytest.raises(compiling.SettledWritten):
                compiling.settled_reads(donated.trace(*placed).lower().compile())


def _copied_ahead(jaxpr) -> int:
    """The copies into shared memory (`copy_gmem_to_smem`) a program of `jaxpr` (it, or one within it: a
    branch's, a loop's, a kernel's) issues before its own first `griddepcontrol_wait`, at any depth."""
    def copied(eqn) -> int:
        within = (each for body in jcore.jaxprs_in_params(eqn.params) for each in programs.equations(body))
        return sum(each.primitive.name == "copy_gmem_to_smem" for each in (eqn, *within))

    names = [eqn.primitive.name for eqn in jaxpr.eqns]
    first = names.index("griddepcontrol_wait") if "griddepcontrol_wait" in names else 0
    return sum(map(copied, jaxpr.eqns[:first])) + sum(map(_copied_ahead, jcore.subjaxprs(jaxpr)))


def test_a_named_kernels_derivative_pulled_after_its_block_holds_check_1():
    """`generation.chosen(grouped_matmul='xla')`, as MoE's implementation='xla' scopes only its own call."""
    sizes = jnp.asarray(SIZES)

    def draw(seed):
        rng = np.random.default_rng(seed)
        return (jnp.asarray(rng.normal(size=(ROWS, DEPTH)), jnp.bfloat16),
                jnp.asarray(rng.normal(size=(len(SIZES), DEPTH, WIDTH)), jnp.bfloat16),
                jnp.asarray(rng.normal(size=(ROWS, WIDTH)), jnp.bfloat16))

    def dew(x, w, cotangent):
        with generation.chosen(grouped_matmul="xla"):
            y, pull = jax.vjp(lambda x, w: gemm.gemm(x, w, sizes, out_dtype=jnp.bfloat16), x, w)
        return (y, *pull(cotangent))

    def plain(x, w, cotangent, wide=jnp.float32):
        def product(x, w):
            return jax.lax.ragged_dot(x.astype(wide), w.astype(wide), sizes).astype(cotangent.dtype)
        y, pull = jax.vjp(product, x, w)
        return (y, *pull(cotangent))

    with generation.assumed("sm80"):
        assert_as_exact(dew, jax.jit(plain), draw, "named kernel's pullback", seeds=SEEDS,
                        truth_fn=functools.partial(plain, wide=jnp.float64))


@lowers("sm90")
def test_a_batched_products_training_step_launches_its_three_products_alone():
    """A batched product (Muon's Newton-Schulz form, `gemm.batched_product`: 36 batches of 1024 x 1024 x 1024)
    trained on a compile-only sm90: its step launches its forward, input gradient and kernel gradient and
    nothing beside them, as XLA's own step does. Its equal groups are known as it traces, so its launches'
    group tables are constants made on the host (`row_tiles.static`); traced, they took a prefix sum, the
    tile table's reduction, a sort and two more fusions beside its products."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_mosaic_kernels, mosaic_failures

    batches, side = 36, 1024
    operand = jax.ShapeDtypeStruct((batches, side, side), jnp.bfloat16)

    def step(a, b, cotangent):
        out, pull = jax.vjp(lambda a, b: gemm.batched_product(a, b, (2, 1)), a, b)
        return (out, *pull(cotangent))

    with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"):
        cases = [KernelCase("batched step", lambda: (step, (operand,) * 3))]
        (record,) = compile_mosaic_kernels(cases, "sm90")
    assert not mosaic_failures([record]), mosaic_failures([record])
    assert record["thunks"] == ["mosaic_gpu_v2"] * 3, record["thunks"]


def test_a_padded_products_step_pads_each_operand_once_however_many_tiles_it_weighs():
    """A dense product whose depth and width no tile divides (96 deep, 100 bf16 columns: rows TMA cannot
    load, padded to whole tiles on sm90) traced into a step: the launch pads each operand once (the rows'
    depth, the matrix's depth and width), and its selection's probes (each tile's legality, registers,
    resources and price, `_Mosaic._ran`) read stand-ins of the call (`_Mosaic._aligned`), so they trace no
    padding of their own into it; each probe's was a dead `pad` in the step, 28 more at this call."""
    operands = (jax.ShapeDtypeStruct((512, 96), jnp.bfloat16), jax.ShapeDtypeStruct((96, 100), jnp.bfloat16))

    def product(x, w):
        return gemm.gemm(x, w, None, out_dtype=jnp.bfloat16)

    with (generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"),
          generation.routes() as routes):
        traced = jax.make_jaxpr(product)(*operands)
    assert [route.kernel for route in routes if route.choice == "grouped_matmul"] == ["mosaic"], routes
    pads = [eqn for eqn in programs.equations(traced.jaxpr) if eqn.primitive.name == "pad"]
    assert len(pads) == 2, pads


def test_each_dense_launch_lowers_once_however_many_layers_call_it():
    """`tuning.lowered_once` (row 2808); `lowered.kernel_calls` lists each lowering site once (row 4492).
    Each call built and lowered its own kernel, a model's identical layers' kernels each again."""
    from dew.nn.kernels import lowered

    operands = [jax.ShapeDtypeStruct(shape, jnp.bfloat16) for shape in ((512, 256), (256, 256))]

    def layers(count: int):
        def run(x, w):
            total = jnp.float32(0.0)
            for layer in range(count):
                # Each layer's own rows, as each layer takes the one before's.
                out = gemm.gemm(x * (layer + 1), w, None, out_dtype=jnp.bfloat16)
                total = total + out.astype(jnp.float32).sum()
            return total

        return jax.grad(run, argnums=(0, 1))

    def kernels(count: int) -> int:
        with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"):
            program = jax.jit(layers(count)).trace(*operands).lower(lowering_platforms=("cuda",))
        return len([call for call in lowered.kernel_calls(program) if call.kind == "mosaic_gpu"])

    one = kernels(1)
    assert one > 0 and kernels(2) == one


@pytest.mark.parametrize("policy", ["fp32_result_dot_general", "head_dot_general"])
def test_a_head_keeps_its_own_products_fp32_result(policy):
    """`fp32_result_dot_general` (`PatchSequenceOutput`'s) and `head_dot_general` where a launch takes
    the dense products: the template's bf16 product rounded the prediction before the loss."""
    from dew.nn.dense import Dense
    from dew.nn.precision import fp32_result_dot_general, head_dot_general

    heads = {"fp32_result_dot_general": fp32_result_dot_general(),
             "head_dot_general": head_dot_general(jnp.bfloat16)}
    layer = Dense(256, dot_general=heads[policy], dtype=jnp.bfloat16, param_dtype=jnp.bfloat16)
    x = jax.ShapeDtypeStruct((2, 64, 256), jnp.bfloat16)
    params = jax.eval_shape(lambda: layer.init(jax.random.key(0), jnp.zeros(x.shape, x.dtype)))

    def loss(params, x):
        prediction = layer.apply(params, x)
        return jnp.sum(prediction.astype(jnp.float32) ** 2), prediction

    with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"):
        (_, prediction), grads = jax.eval_shape(jax.value_and_grad(loss, argnums=(0, 1), has_aux=True),
                                                params, x)
    assert prediction.dtype == jnp.float32
    assert grads[1].dtype == x.dtype


def _dense_draw(rows: int, depth: int, width: int, *, cotangent: bool = False):
    """A draw of a dense product's bf16 operands, `[rows, depth]` and `[depth, width]`, and with
    `cotangent` a bf16 cotangent of its bf16 output."""
    def draw(seed):
        rng = np.random.default_rng(seed)
        drawn = (rng.normal(size=(rows, depth)).astype(jnp.bfloat16),
                 rng.normal(size=(depth, width)).astype(jnp.bfloat16))
        return (*drawn, rng.normal(size=(rows, width)).astype(jnp.bfloat16)) if cotangent else drawn
    return draw


BALANCED_TAILS = tuple((*shape, dtype) for shape in ((200, 128, 2816), (320, 256, 1408))
                       for dtype in (jnp.bfloat16, jnp.float32) if (*shape, dtype)[2:] != (1408, jnp.float32))
"""Dense kernel gradients whose 11 output tiles leave 8 Hopper multiprocessors' last wave at most half
full, balanced at rows a step does not divide and a 256 x 128 cluster tile, whose tail it refuses."""


def a_dense_kernel_gradients_balanced_tail_holds_check_1(rows: int, depth: int, width: int, out_dtype,
                                                         generation_name: str = "sm90", tile=None) -> None:
    """A dense kernel's gradients' check 1 at one shape and output dtype, interpreted on a CPU and compiled on
    a Hopper GPU, at `tile` (else the derived one), its tail balanced."""
    draw = _dense_draw(rows, depth, width, cotangent=True)
    target, dew = _balanced_gradient(rows, depth, width, out_dtype, generation_name, tile)

    def plain(x, w, dy, wide=jnp.float32, out=out_dtype):
        del w
        return jnp.dot(x.T.astype(wide), dy.astype(wide)).astype(out)

    with generation.assumed(target), generation.chosen(grouped_matmul="mosaic"):
        assert_as_exact(jax.jit(dew), jax.jit(plain), draw,
                        f"balanced dense gradient {rows}x{depth}x{width} into {jnp.dtype(out_dtype).name}",
                        seeds=SEEDS, truth_fn=functools.partial(plain, wide=jnp.float64, out=jnp.float64))


def _balanced_gradient(rows: int, depth: int, width: int, out_dtype, generation_name: str, tile) -> tuple:
    """`generation_name`'s part with 8 multiprocessors, and `(x, w, dy)` to the dense kernel gradient
    at `tile` (else the derived one), whose tail its launch balances there; `w` unread."""
    target = dataclasses.replace(generation.gpu_target(generation_name), multiprocessors=8, measured={})
    spec = functools.partial(jax.ShapeDtypeStruct, dtype=jnp.bfloat16)
    gradient = grouped_matmul.MosaicTgmm()
    exact = jnp.dtype(out_dtype) == jnp.float32
    with generation.assumed(target):
        call = gradient.bind(spec((rows, depth)), spec((rows, width)), jax.ShapeDtypeStruct((1,), jnp.int32),
                             interpret=False, out_dtype=jnp.dtype(out_dtype).name, dense=True,
                             exact_sums=exact)
        if tile is None:
            # Its derived tile unswapped: where the derivation weighs a swapped tile cheaper (one wave and a
            # transpose), the tile its balanced tail runs at is the unswapped one it weighed it against.
            tile = gradient.derived(call, target)
            tile = gradient._split_tile(call, target) if tile.swapped else tile
        assert gradient.legal(call, tile, target) and gradient.balanced(call, tile, target), tile

    def dew(x, w, dy):
        del w
        with tuning.pinned({grouped_matmul.MosaicTgmm: tile}):
            return gemm.gemm_t(x, dy, None, out_dtype=out_dtype, interpret_on_cpu=True,
                               precision="highest" if exact else None)[0]

    return target, dew


@pytest.mark.parametrize(("tiles", "steps", "partitions", "programs"), [
    (14, 8, 66, 66), (14, 4, 66, 66), (5, 7, 3, 4), (6, 1, 4, 4), (4, 6, 4, 4), (3, 5, 6, 8)])
def test_a_balanced_tails_segments_write_each_workspace_slot_once(tiles, steps, partitions, programs):
    """`mosaic.Family.fixed_up`'s partials (GPU): a program's slot where its range starts past a tile's
    first step, a tile's where its first program shares it, else `Tail.segment`'s `cleared` zeros."""
    geometry = tail.Tail(waves=1, iterations=tiles * steps, partitions=partitions, steps=steps)
    written = collections.Counter()
    for segment in range(geometry.segments):
        for program in range(programs):
            _, _, count, (first, gathered, slot, (own, alone)) = jax.tree.map(
                int, geometry.segment((segment, program), programs, programs + tiles))
            shared = count > 0 and segment >= geometry.waves and gathered - first > 1
            written["program", program] += own + (shared and program != first)
            written["tile", slot] += alone + (shared and program == first)
    assert written == collections.Counter([*(("program", p) for p in range(programs)),
                                           *(("tile", t) for t in range(tiles))])


def test_a_balanced_tails_partials_are_an_output_its_launch_writes_whole():
    """`_balanced_gradient`'s tail: partials not in an operand its caller allocates, which XLA's
    scheduler may hold across every launch before it (row 15796)."""
    from kernel_outputs import launched_outputs, unwritten

    rows, depth, width, out_dtype = BALANCED_TAILS[0]
    target, gradient = _balanced_gradient(rows, depth, width, out_dtype, "sm90", None)
    with generation.assumed(target), generation.chosen(grouped_matmul="mosaic"):
        found = launched_outputs(gradient, *_dense_draw(rows, depth, width, cotangent=True)(0))
    ((_, (partials, _)),) = found
    assert partials.dtype == np.float32 and partials.ndim == 5, partials.shape
    assert not unwritten(found), unwritten(found)


def silu_residual(prod, b, r, dtype=jnp.bfloat16):
    return (jax.nn.silu(prod * 2) + _wide(r)).astype(dtype)


def _moved_columns(columns: int, block: int):
    """A custom fusion adding the residual's column block `c * c - c` at the product's column block `c`,
    its pull rule mapping block 1 to 0, yet at the classifier's one-point probe (1, 2) the identity's."""
    from jax.experimental.pallas import fuser as pallas_fuser

    def moved(column):
        return column * column - column

    @pallas_fuser.custom_fusion
    def added(prod, residual):
        # The order traced from an iota, so the fusion's body closes over no constant.
        count = columns // block
        order = moved(jnp.arange(count))
        blocks = residual.reshape(residual.shape[0], count, block)[:, order].reshape(residual.shape)
        return prod + blocks

    @added.def_pull_block_spec
    def _(transforms):
        (out,) = transforms

        def residual_index(*indices):
            row, column = out.block_index_transform(*indices)
            return row, moved(column)

        return out, out.replace(block_index_transform=residual_index)

    @added.def_eval_rule
    def _(ctx, prod, residual):
        del ctx
        return (prod + residual,)

    return added


@pytest.mark.parametrize("generation_name", generations("sm80", "sm90"))
def test_a_consumer_reading_its_side_off_the_tile_keeps_the_programs_value(generation_name):
    """`fused_gemm._followed` refuses the epilogue for `_moved_columns`, the identity at one point only:
    a map read at (1, 2) alone was taken for the tile, adding each block's own residual (row 3636)."""
    sizes = jnp.asarray(SIZES)

    def draw(seed):
        x, w, _, _, _, u, *_ = _draw(seed)
        return x, w, u[:, :WIDTH].astype(jnp.float32)

    def fusing(x, w, r):
        product = fused_gemm.product(x, w, sizes, out_dtype=jnp.float32, interpret_on_cpu=True)
        return _moved_columns(WIDTH, 64)(product, r)

    def unfused(x, w, r):
        return _moved_columns(WIDTH, 64).fun(gemm.gemm(x, w, sizes, out_dtype=jnp.float32), r)

    def truth(x, w, r):
        matrix = w.astype(jnp.bfloat16).astype(x.dtype)
        product = jax.lax.ragged_dot(x, matrix, sizes, preferred_element_type=x.dtype)
        return _moved_columns(WIDTH, 64).fun(product, r.astype(x.dtype))

    with generation.assumed(generation_name):
        assert_as_exact(jax.jit(fuser.fuse(fusing)), jax.jit(unfused), draw, "a residual off the tile",
                        seeds=SEEDS, truth_fn=truth)


def rms_norm(x, weight, epsilon=1e-6):
    """An RMS norm of the residual stream as a model writes it: statistics at least fp32 (float64 for the
    float64 truth), one rounding."""
    wide = _wide(x)
    mean_square = jnp.mean(wide * wide, axis=-1, keepdims=True)
    return (wide * jax.lax.rsqrt(mean_square + epsilon) * weight).astype(x.dtype)


NARROW_GRADIENT_CASES = ("gated prologue", "broadcast axes", "dense norm and bias")
"""Gradient cases whose cotangents are 16-bit, so each reverse-mode product multiplies 16-bit operands
(a cast's and a norm's depth sides are the broadcast case's)."""


@runs("v5e")
@pytest.mark.parametrize("case", NARROW_GRADIENT_CASES)
def test_the_tpu_launches_gradients_hold_check_1(case):
    """`_dew`: at the default precision no product of a bf16 matrix adds step by step, so the forward and
    both gradients run the TPU's launches."""
    spec = CASES[case]

    def drawn(seed):
        x, w, *rest = _draw(seed)
        return (x, w.astype(jnp.bfloat16), *rest)

    # Named, as the TPU's launches are tested here.
    with (generation.assumed("v5e"), jax.default_matmul_precision("default"),
          generation.chosen(grouped_matmul="mosaic")):
        assert_as_exact(_gradients(_dew(spec, interpret_on_cpu=True)), jax.jit(_gradients(_plain(spec))),
                        _gradient_draw(spec, drawn), f"{case} gradients on the TPU's launches", seeds=SEEDS,
                        truth_fn=_gradients(_plain(spec, truth=True)))


TPU_WALKS = {
    "forward, tiles of three steps": ("forward", (512, 384, 256), (512,)),
    "forward, tiles of one step": ("forward", (384, 128, 256), (384,)),
    "grouped forward, its groups ragged and its last empty":
        ("forward", (512, 256, 256), (128, 0, 200, 184, 0)),
    "kernel gradient, tiles of two steps": ("kernel gradient", (256, 256, 384), (256,)),
    "grouped kernel gradient, its groups of one step, three, none and none last":
        ("kernel gradient", (512, 256, 256), (128, 0, 384, 0)),
}
"""A TPU core's launches over several 128 x 128 x 128 tiles (`rows`, `depth`, `width`; its groups' rows):
dense tiles each stored whole (both staging slots in turn), grouped tiles walking their groups' steps (one,
three, none), a launch whose last tiles walk none."""


@runs("v5e")
@pytest.mark.parametrize("case", list(TPU_WALKS))
def test_a_tpu_launch_copies_its_next_tiles_blocks_and_its_tiles_out_while_it_walks(case):
    """A TPU core's persistent launch (`mosaic_tpu.VmemRings.persist`) copies each tile's first blocks under
    the tile before it and each whole tile out under the tile after it, its results exactly a plain
    product's: interpreted, every copy lands only where it is awaited, so a block or a tile read or rewritten
    before its copy's wait reads another's. Integer operands, whose sums fp32 holds exactly."""
    from dew.nn.kernels.templates.gemm import mosaic_gpu

    role, (rows, depth, width), sizes = TPU_WALKS[case]
    rng = np.random.default_rng(0)
    groups = len(sizes)
    dense = groups == 1
    x = rng.integers(-7, 8, (rows, depth)).astype(np.float32)
    tiles = tiling.Tiles(128, 128, 128, 2, 1, family="mxu")
    starts = np.cumsum((0, *sizes))
    with generation.assumed("v5e"):
        if role == "forward":
            w = rng.integers(-7, 8, (groups, depth, width)).astype(np.float32)
            found = mosaic_gpu.gmm(jnp.asarray(x, jnp.bfloat16), jnp.asarray(w, jnp.bfloat16),
                                   jnp.asarray(sizes, jnp.int32), tiles=tiles, transpose_rhs=False,
                                   out_dtype=jnp.bfloat16, multiprocessors=1, interpret=True, dense=dense)
            spans = enumerate(itertools.pairwise(starts))
            expected = np.concatenate([x[lo:hi] @ w[g] for g, (lo, hi) in spans])
            expected = jnp.asarray(expected, jnp.bfloat16)
        else:
            dy = rng.integers(-7, 8, (rows, width)).astype(np.float32)
            found = mosaic_tgmm.tgmm(jnp.asarray(x, jnp.bfloat16), jnp.asarray(dy, jnp.bfloat16),
                                     jnp.asarray(sizes, jnp.int32), tiles=tiles, out_dtype=jnp.float32,
                                     multiprocessors=1, interpret=True, dense=dense)
            expected = np.stack([x[lo:hi].T @ dy[lo:hi] for lo, hi in itertools.pairwise(starts)])
    np.testing.assert_array_equal(np.asarray(found, np.float32), np.asarray(expected, np.float32))


KERNEL_GRADIENT_CELLS = [
    pytest.param(None, tiling.Tiles(64, 64, 64, 2, 1, splits=3, family="wgmma"), False, id="3-way split"),
    pytest.param(None, tiling.Tiles(64, 64, 64, 2, 1, splits=5, family="wgmma"), False, id="5-way split"),
    pytest.param("sm90", tiling.Tiles(128, 128, 64, 2, 1, splits=2, family="wgmma"), False,
                 id="dense 2-way split, H100", marks=runs("sm90")),
    pytest.param("sm100", tiling.Tiles(128, 128, 64, 2, 1, splits=3, family="tcgen05"), False,
                 id="dense 3-way split, B200", marks=runs("sm100")),
    pytest.param(None, dataclasses.replace(FED, stages=2), False, id="fed, summed in turn"),
    pytest.param(None, dataclasses.replace(FED, stages=2), True, id="fed, exact sums"),
]
"""`Tiles.splits` over groups of no whole step, empty, of one row, and with fewer blocks than runs;
dense runs staged as their call's own (`rows_unstaged`); `FED`'s ring reused across steps and tiles."""


@INTERPRETS
@pytest.mark.parametrize(("gpu", "tiles", "exact_sums"), KERNEL_GRADIENT_CELLS)
def test_a_kernel_gradient_at_its_tiles_holds_check_1(gpu, tiles, exact_sums):
    """Interpreted, a kernel gradient at its tiles (`KERNEL_GRADIENT_CELLS`): each group's gradient on par
    with XLA's over the draws (check 1), truth the plain kernel gradient on the draws widened to float64."""
    dense = gpu is not None
    sizes = None if dense else SIZES

    def launched(x, dy):
        return mosaic_tgmm.tgmm(x, dy, jnp.asarray([ROWS] if dense else SIZES, jnp.int32), tiles=tiles,
                                out_dtype=jnp.float32, multiprocessors=1, dense=dense, exact_sums=exact_sums,
                                interpret=grouped_launch.INTERPRETED)

    with contextlib.nullcontext() if gpu is None else generation.assumed(gpu):
        assert_as_exact(launched, jax.jit(functools.partial(_kernel_gradient, sizes=sizes)),
                        _gradient_rows_draw, f"a kernel gradient at {tiles}", seeds=SEEDS)


def _rounded(sums):
    """A kernel gradient's sums rounded to bf16 (`gemm.gemm_t`'s `epilogue`)."""
    return sums.astype(jnp.bfloat16)


def _momentum(dw, momentum, decay, scale, rows):
    """A matrix's momentum updated from its kernel gradient rounded to bf16 as it is stored (`gemm.gemm_t`'s
    `Hook`): the momentum a tile beside it, its decay and the gradient's scale a value a column, each depth
    row's scale a value a row."""
    return momentum * decay + dw.astype(jnp.bfloat16).astype(jnp.float32) * scale * rows[:, None]


def _momentum_drawn(seed: int, depth: int = DEPTH, width: int = WIDTH) -> tuple:
    """A grouped kernel gradient's operands, `depth` features of rows and `width` columns of cotangent, its
    momentum update's sides and the update XLA's sums give (`_momentum` of `_kernel_gradient`), drawn small
    integers so every sum and product is exact: `(x, dy, momentum, decay, scale, rows, want)`."""
    rng = np.random.default_rng(seed)
    x = jnp.asarray(rng.integers(-2, 3, (ROWS, depth)), jnp.bfloat16)
    dy = jnp.asarray(rng.integers(-2, 3, (ROWS, width)), jnp.bfloat16)
    momentum = jnp.asarray(rng.integers(-8, 9, (len(SIZES), depth, width)), jnp.float32)
    decay, scale = (jnp.asarray(rng.integers(1, 5, width) / 8, jnp.float32) for _ in range(2))
    rows = jnp.asarray(rng.integers(1, 3, depth) / 2, jnp.float32)
    return x, dy, momentum, decay, scale, rows, _momentum(_kernel_gradient(x, dy, SIZES), momentum, decay,
                                                          scale, rows)


@INTERPRETS
@pytest.mark.parametrize(("kernel", "dense", "tile", "gpu"), [
    ("mosaic", False, COOPERATIVE, "sm90"), ("mosaic", True, COOPERATIVE, "sm90"),
    ("mosaic", False, tiling.Tiles(64, 64, 64, 2, 1, splits=3, family="wgmma"), "sm90"),
    ("xla", False, None, "sm90"), ("mosaic", False, None, "sm80"),
    ("mosaic", False, tiling.Tiles(128, 128, 64, 2, 1, family="tcgen05", staging=(32, 2)), "sm103")],
    ids=["grouped", "dense", "grouped split", "xla", "an A100's fp32 parts", "a B300's narrowed read-out"])
def test_a_kernel_gradients_epilogue_reads_its_side_tiles_as_it_stores_each_tile(kernel, dense, tile, gpu):
    """`gemm.gemm_t`'s `epilogue` a `Hook` of side operands on the gradient's axes (`sides.gradient_sides`):
    a matrix's momentum updated from its kernel gradient as each tile is stored (the momentum a tile, its
    decay and scale a value a column), by one launch of an sm90's template (interpreted: grouped, dense, and
    a split's runs, its epilogue after their sum), its side tiles read at each tile
    (`mosaic_tgmm._side_tiles`), an empty group's momentum decayed too, or XLA's program
    (`gemm_xla.transposed_mainloop`): bitwise the update of the gradient XLA sums, every sum and product
    exact. A depth row's value a row on every route (row 17735), and the launch's tuning key its sides at
    their own extents, their 'rows' the gradient's depth, never the tokens' bucket (row 17737). An A100's
    fp32 gradient at the highest precision its bf16 parts' launches, none handed the epilogue's sides, the
    epilogue once on their sum (row 17764). A B300's tile staged 32 columns wide reads its tensor memory out
    a narrowed chunk at a time through the column-local update, each side tile's same columns beside it,
    the read-out its pricing plans (row 17765)."""
    sizes, groups = (None, 1) if dense else (SIZES, len(SIZES))
    pinned = {} if tile is None else {grouped_matmul.MosaicTgmm: tile}
    wide = gpu == "sm80"
    rows_dtype = jnp.float32 if wide else jnp.bfloat16

    def draw(seed):
        rng = np.random.default_rng([17541, seed])
        return (jnp.asarray(rng.integers(-2, 3, (ROWS, DEPTH)), rows_dtype),
                jnp.asarray(rng.integers(-2, 3, (ROWS, WIDTH)), rows_dtype),
                jnp.asarray(rng.integers(-8, 9, (groups, DEPTH, WIDTH)), jnp.float32),
                jnp.asarray(rng.integers(0, 4, WIDTH) / 4, jnp.float32),
                jnp.asarray(rng.integers(1, 5, WIDTH) / 8, jnp.float32),
                jnp.asarray(rng.integers(1, 3, DEPTH) / 2, jnp.float32))

    def updated(x, dy, momentum, decay, scale, rows):
        update = hooks.ColumnLocal(_momentum) if gpu == "sm103" else _momentum
        epilogue = Hook(update, (Side(momentum, ("groups", "rows", "columns")), Side(decay, ("columns",)),
                                 Side(scale, ("columns",)), Side(rows, ("rows",))))
        with generation.assumed(gpu), generation.chosen(grouped_matmul=kernel), tuning.pinned(pinned):
            return gemm.gemm_t(x, dy, None if dense else jnp.asarray(SIZES), out_dtype=jnp.float32,
                               epilogue=epilogue, interpret_on_cpu=True,
                               precision=jax.lax.Precision.HIGHEST if wide else None)

    def truth(x, dy, momentum, decay, scale, rows):
        return _momentum(_kernel_gradient(x, dy, sizes), momentum, decay, scale, rows)

    with tuning.seen() as launched:
        jax.eval_shape(updated, *draw(0))
    gradients = [each for each in launched if isinstance(each.op, grouped_matmul.MosaicTgmm)]
    templated = [each for each in gradients if each.arguments.arguments.get("epilogue_operands")]
    assert (len(templated), bool(gradients)) == (kernel == "mosaic" and not wide, kernel == "mosaic"), (
        launched)
    for each in templated:
        keyed = each.op.keyed(each.arguments).arguments["epilogue_operands"]
        assert [side.shape for side in keyed] == [(groups, DEPTH, WIDTH), (WIDTH,), (WIDTH,), (DEPTH,)], keyed
    for seed in range(2):
        np.testing.assert_array_equal(np.asarray(jax.jit(updated)(*draw(seed))),
                                      np.asarray(jax.jit(truth)(*draw(seed))))


@pytest.mark.mesh(devices=2)
def test_a_depth_split_grouped_kernel_gradients_epilogue_runs_each_groups_matrix_on_xla():
    """A grouped kernel gradient on XLA's program (`gemm_xla.stored_through`) over an Explicit mesh splitting
    its rows' features, so its gradient lands depth-split (`P(None, 'tensor', None)`), its epilogue updating
    each matrix's momentum a tile and a depth row's scale a row: each group's matrix the epilogue's one tile
    (`sides.gradient_epilogue`), its group axis never merged with the split depth (row 17735), the gradient
    kept depth-split, bitwise the update of the gradient XLA sums."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    x, dy, momentum, decay, scale, rows, want = _momentum_drawn(17735)
    mesh = Mesh(np.asarray(jax.devices()[:2]), ("tensor",), axis_types=(AxisType.Explicit,))
    with jax.set_mesh(mesh):
        x = jax.device_put(x, NamedSharding(mesh, PartitionSpec(None, "tensor")))
        momentum = jax.device_put(momentum, NamedSharding(mesh, PartitionSpec(None, "tensor", None)))

        @jax.jit
        def updated(x, dy, momentum):
            sides = (Side(momentum, ("groups", "rows", "columns")), Side(decay, ("columns",)),
                     Side(scale, ("columns",)), Side(rows, ("rows",)))
            with generation.chosen(grouped_matmul="xla"):
                epilogue = Hook(_momentum, sides)
                return gemm.gemm_t(x, dy, jnp.asarray(SIZES), out_dtype=jnp.float32, epilogue=epilogue)

        got = updated(x, dy, momentum)
        assert tuple(jax.typeof(got).sharding.spec)[:2] == (None, "tensor"), jax.typeof(got).sharding
    np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("split", [False, True], ids=["its side replicated", "its side split"])
def test_a_kernel_gradients_epilogue_side_split_by_its_type_takes_no_launch_reading_it_whole(split):
    """A grouped kernel gradient (`gemm.gemm_t`) traced for an sm90's native launch outside any mesh's
    context, its rows and cotangent whole on each of an Explicit mesh's two devices and the momentum its
    epilogue updates replicated or split across them by its columns, its placement its type's alone: the
    launch is placed as every operand it reads lies, the epilogue's sides among them (`launched_whole`, as
    the forward's), so the replicated side's call takes Mosaic's launch over its whole width and the split
    side's none reading it as if whole (row 17801): each device's columns their own launch, on the mesh the
    momentum's type names (`gemm_route.cells_mapped`, `sharding.typed_mesh`: row 17871, where it took
    none, XLA's program running the update); bitwise the update of the gradient XLA sums."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    x, dy, momentum, decay, scale, rows, want = _momentum_drawn(17801)
    mesh = Mesh(np.asarray(jax.devices()[:2]), ("tensor",), axis_types=(AxisType.Explicit,))
    placed = PartitionSpec(None, None, "tensor" if split else None)
    momentum = jax.device_put(momentum, NamedSharding(mesh, placed))
    x, dy = (jax.device_put(each, NamedSharding(mesh, PartitionSpec())) for each in (x, dy))

    def updated(x, dy, momentum, *, interpret: bool):
        sides = (Side(momentum, ("groups", "rows", "columns")), Side(decay, ("columns",)),
                 Side(scale, ("columns",)), Side(rows, ("rows",)))
        return gemm.gemm_t(x, dy, jnp.asarray(SIZES), out_dtype=jnp.float32, epilogue=Hook(_momentum, sides),
                           interpret_on_cpu=interpret)

    with generation.assumed("sm90"):
        # Its native launches as an sm90 traces them, the arguments' types carrying the mesh alone.
        with tuning.seen() as launched:
            jax.make_jaxpr(functools.partial(updated, interpret=False))(x, dy, momentum)
        got = jax.jit(functools.partial(updated, interpret=True))(x, dy, momentum)
    widths = {each.arguments.arguments["cotangent"].shape[-1] for each in launched
              if isinstance(each.op, grouped_matmul.MosaicTgmm)}
    assert widths == {WIDTH // 2 if split else WIDTH}, widths
    np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


def _momentum_updated(x, dy, momentum, decay, scale, rows, *, interpret: bool, precision=None,
                      update=_momentum, gather=None, prologue=None):
    """`_momentum_drawn`'s grouped kernel gradient through its momentum `update` (`gemm.gemm_t`'s `Hook`), its
    rows at `gather`'s table where given, formed by `prologue` where given."""
    sides = (Side(momentum, ("groups", "rows", "columns")), Side(decay, ("columns",)),
             Side(scale, ("columns",)), Side(rows, ("rows",)))
    formed = {} if prologue is None else {"prologue": prologue}
    return gemm.gemm_t(x, dy, jnp.asarray(SIZES), out_dtype=jnp.float32, epilogue=Hook(update, sides),
                       interpret_on_cpu=interpret, precision=precision, gather=gather, **formed)


def _momentum_per_column(dw, momentum, decay, scale, rows):
    """`_momentum` over the gradient's width: an update reading its logical domain."""
    return _momentum(dw, momentum, decay, scale, rows) / dw.shape[-1]


def _momentum_row_summed(dw, momentum, decay, scale, rows):
    """`_momentum` plus each row's sum of the gradient over its whole width: an update reading its whole
    output, which no device's cells hold."""
    return _momentum(dw, momentum, decay, scale, rows) + jnp.sum(dw, axis=-1, keepdims=True)


def _momentum_per_row(dw, momentum, decay, scale, rows):
    """`_momentum` over the gradient's depth (its rows, a matrix's or each group's): an update reading its
    logical domain's rows."""
    return _momentum(dw, momentum, decay, scale, rows) / dw.shape[-2]


def _streams_summed(first, second):
    """Two streams' rows summed: a `Parted` prologue's of rows holding them side by side."""
    return first + second


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize(("update", "gathered", "parted"), [
    (_momentum, False, False), (_momentum_per_column, False, False), (_momentum, True, False),
    (_momentum_per_row, False, True)],
    ids=["its momentum", "its momentum over its width", "its rows at a table",
         "its momentum over its depth, two streams' rows"])
def test_a_kernel_gradients_columns_split_by_an_explicit_axis_run_each_devices_own_launch(update, gathered,
                                                                                          parted):
    """A grouped kernel gradient (`gemm.gemm_t`) traced for an sm90's native launch in its Explicit mesh's
    context, its rows and cotangent whole on each of the mesh's two devices and the momentum its epilogue
    updates split by its columns (a column-parallel projection's: the columns independent, no sum across
    them): each device's columns its own Mosaic launch over the rows whole (`gemm_route.cells_mapped`), its
    gradient's columns split as the momentum's, where the split side took no launch at all (row 17833); the
    update bound on the call's whole width first (`locality.epilogue_restriction`), so one reading its width
    reads 128 columns, not a device's 64, and one reading its depth the depth its prologue's ranges form
    (two streams of 128 side by side, `Parted`), not their 256; the rows' table, replicated, whole on each
    device; bitwise the update of the gradient XLA sums."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    x, dy, momentum, decay, scale, rows, _ = _momentum_drawn(17833)
    drawn = np.random.default_rng(17833).permutation(ROWS)
    table = (jnp.asarray(drawn, jnp.int32), None) if gathered else None
    read = x if table is None else x[table[0]]
    want = update(_kernel_gradient(read, dy, SIZES), momentum, decay, scale, rows)
    prologue = Hook(hooks.Parted(_streams_summed, 2), ()) if parted else None
    # Two streams side by side whose sum is the rows: the second the first's rows reversed less them.
    x = jnp.concatenate([x[::-1], (x - x[::-1])], axis=-1) if parted else x
    mesh = Mesh(np.asarray(jax.devices()[:2]), ("tensor",), axis_types=(AxisType.Explicit,))
    with jax.set_mesh(mesh), generation.assumed("sm90"):
        momentum = jax.device_put(momentum, NamedSharding(mesh, PartitionSpec(None, None, "tensor")))
        whole = NamedSharding(mesh, PartitionSpec())
        x, dy = (jax.device_put(each, whole) for each in (x, dy))
        table = None if table is None else (jax.device_put(table[0], whole), None)
        updated = functools.partial(_momentum_updated, decay=decay, scale=scale, rows=rows, update=update,
                                    gather=table, prologue=prologue)
        with tuning.seen() as launched:
            jax.make_jaxpr(functools.partial(updated, interpret=False))(x, dy, momentum)
        got = jax.jit(functools.partial(updated, interpret=True))(x, dy, momentum)
    widths = {each.arguments.arguments["cotangent"].shape[-1] for each in launched
              if isinstance(each.op, grouped_matmul.MosaicTgmm)}
    assert widths == {WIDTH // 2}, widths
    np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


def _blocks_centered(dw, momentum):
    """A momentum updated by its gradient less each 32-column block's mean: a hook reading whole blocks,
    every tile it is called at whole blocks of 32 columns."""
    blocks = dw.reshape(*dw.shape[:-1], -1, 32)
    return momentum + (blocks - blocks.mean(-1, keepdims=True)).reshape(dw.shape)


@pytest.mark.mesh(devices=2)
def test_a_kernel_gradients_columns_split_off_its_epilogues_blocks_keep_the_whole_epilogue():
    """A grouped kernel gradient (`gemm.gemm_t`) of 96 columns traced for an sm90's native launch in its
    Explicit mesh's context, the momentum its epilogue updates split by its columns over two devices (48
    each), its update declared local at blocks of 32 columns (`hooks.ColumnLocal(unit=32)`: each block less
    its mean): a device's 48 columns hold no whole blocks, so its columns are not mapped one launch a device
    (`gemm_route.cells_mapped`, `locality.cell_columns`), where the map cut the middle block (row 17897);
    the update takes the call's whole domain, bitwise the update of the gradient XLA sums, its dtype and its
    launch's key traced at whole blocks (`sides.gradient_probe`, `grouped_launch.epilogue_extent`)."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    x, dy, momentum, *_ = _momentum_drawn(17897)
    dy, momentum = dy[:, :96], momentum[..., :96]
    want = _blocks_centered(_kernel_gradient(x, dy, SIZES), momentum)

    def updated(x, dy, momentum, *, interpret: bool):
        hook = Hook(hooks.ColumnLocal(_blocks_centered, rows_local=True, unit=32),
                    (Side(momentum, ("groups", "rows", "columns")),))
        return gemm.gemm_t(x, dy, jnp.asarray(SIZES), out_dtype=jnp.float32, epilogue=hook,
                           interpret_on_cpu=interpret)

    mesh = Mesh(np.asarray(jax.devices()[:2]), ("tensor",), axis_types=(AxisType.Explicit,))
    with jax.set_mesh(mesh), generation.assumed("sm90"):
        momentum = jax.device_put(momentum, NamedSharding(mesh, PartitionSpec(None, None, "tensor")))
        whole = NamedSharding(mesh, PartitionSpec())
        x, dy = (jax.device_put(each, whole) for each in (x, dy))
        with tuning.seen() as launched:
            jax.make_jaxpr(functools.partial(updated, interpret=False))(x, dy, momentum)
        got = jax.jit(functools.partial(updated, interpret=True))(x, dy, momentum)
    widths = {each.arguments.arguments["cotangent"].shape[-1] for each in launched
              if isinstance(each.op, grouped_matmul.MosaicTgmm)}
    assert 48 not in widths, widths
    np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


def _blocks_less_their_most(dw, momentum, *, unit: int):
    """A momentum updated by its gradient less each `unit`-column block's most: a hook reading whole blocks,
    every tile it is called at whole blocks of `unit` columns, exact."""
    blocks = dw.reshape(*dw.shape[:-1], -1, unit)
    return momentum + (blocks - blocks.max(-1, keepdims=True)).reshape(dw.shape)


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("split", [False, True], ids=["whole", "its columns split over two devices"])
@pytest.mark.parametrize("gpu", ["sm100", "sm103"])
def test_a_kernel_gradients_update_local_at_24_columns_is_never_read_out_at_64(gpu, split):
    """A grouped kernel gradient (`gemm.gemm_t`) of 384 columns traced for a B200's or a B300's launch, its
    momentum update declared local at blocks of 24 columns (`hooks.ColumnLocal(unit=24)`), whole or its
    momentum split by its columns over two devices (192 each, whole blocks, `gemm_route.cells_mapped`): a
    tcgen05 tile reads its accumulators out 64 columns at a time, no staging of it whole blocks of 24
    (`pricing.read_out_columns`), so no tile of it takes the call (`_Mosaic.dense_hook_geometry`), its
    register model never tracing the update at a part of a block (row 17897: a 128 x 64 tile traced it at
    64 columns, which the update refused); interpreted, bitwise the update of the gradient XLA sums."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    rng = np.random.default_rng(17897)
    x = jnp.asarray(rng.integers(-2, 3, (ROWS, DEPTH)), jnp.bfloat16)
    dy = jnp.asarray(rng.integers(-2, 3, (ROWS, 384)), jnp.bfloat16)
    momentum = jnp.asarray(rng.integers(-8, 9, (len(SIZES), DEPTH, 384)), jnp.float32)
    update = functools.partial(_blocks_less_their_most, unit=24)
    want = update(_kernel_gradient(x, dy, SIZES), momentum)

    def updated(x, dy, momentum):
        hook = Hook(hooks.ColumnLocal(update, rows_local=True, unit=24), (Side(momentum, ("groups", "rows",
                                                                                         "columns")),))
        return gemm.gemm_t(x, dy, jnp.asarray(SIZES), out_dtype=jnp.float32, epilogue=hook,
                           interpret_on_cpu=True)

    mesh = Mesh(np.asarray(jax.devices()[:2]), ("tensor",), axis_types=(AxisType.Explicit,))
    with jax.set_mesh(mesh) if split else contextlib.nullcontext(), generation.assumed(gpu):
        if split:
            momentum = jax.device_put(momentum, NamedSharding(mesh, PartitionSpec(None, None, "tensor")))
            x, dy = (jax.device_put(each, NamedSharding(mesh, PartitionSpec())) for each in (x, dy))
        got = jax.jit(updated)(x, dy, momentum)
    np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


@pytest.mark.mesh(devices=4)
def test_a_kernel_gradients_columns_split_beside_an_auto_data_axis_run_each_devices_own_launch():
    """A grouped kernel gradient (`gemm.gemm_t`) traced for an sm90's native launch on four devices, an Auto
    data axis of two beside an Explicit tensor axis of two (`MeshSpec(tensor=2, explicit=('tensor',))`'s),
    its rows and cotangent whole and the momentum its epilogue updates split by its columns over the tensor
    axis: each device's columns its own Mosaic launch (`gemm_route.cells_mapped`), the data axis held by
    the map too, every operand whole over it (`sharding.manual_map`), where the Auto axis alone kept the call
    off the template (row 17871); bitwise the update of the gradient XLA sums."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    x, dy, momentum, decay, scale, rows, want = _momentum_drawn(17871)
    mesh = Mesh(np.asarray(jax.devices()[:4]).reshape(2, 2), ("data", "tensor"),
                axis_types=(AxisType.Auto, AxisType.Explicit))
    with jax.set_mesh(mesh), generation.assumed("sm90"):
        momentum = jax.device_put(momentum, NamedSharding(mesh, PartitionSpec(None, None, "tensor")))
        x, dy = (jax.device_put(each, NamedSharding(mesh, PartitionSpec())) for each in (x, dy))
        updated = functools.partial(_momentum_updated, decay=decay, scale=scale, rows=rows)
        with tuning.seen() as launched:
            jax.make_jaxpr(functools.partial(updated, interpret=False))(x, dy, momentum)
        got = jax.jit(functools.partial(updated, interpret=True))(x, dy, momentum)
    widths = {each.arguments.arguments["cotangent"].shape[-1] for each in launched
              if isinstance(each.op, grouped_matmul.MosaicTgmm)}
    assert widths == {WIDTH // 2}, widths
    np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


@pytest.mark.mesh(devices=8)
def test_a_kernel_gradients_rows_and_columns_split_on_two_axes_run_each_devices_own_cells():
    """A grouped kernel gradient (`gemm.gemm_t`) on eight devices of two Explicit axes, an FSDP step's: its
    rows' features split over an fsdp axis of two and its cotangent's over a tensor axis of four, the
    momentum its epilogue updates split on both, its depth rows' scale on the first and its columns' sides on
    the second: each device's cells of the gradient its own launch over the rows whole
    (`gemm_route.cells_mapped`), traced for a B300's native launch at its own 128 depth rows by 128 columns,
    no feature gathered; bitwise the update of the gradient XLA sums, where the rows' split kept the whole
    call off its local launch (row 17944)."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    depth, width = 256, 512
    x, dy, momentum, decay, scale, rows, want = _momentum_drawn(17944, depth, width)
    mesh = Mesh(np.asarray(jax.devices()[:8]).reshape(2, 4), ("fsdp", "tensor"),
                axis_types=(AxisType.Explicit,) * 2)
    split = {"fsdp": PartitionSpec("fsdp"), "tensor": PartitionSpec("tensor")}
    with jax.set_mesh(mesh), generation.assumed("sm103"):
        x, dy, momentum = (jax.device_put(each, NamedSharding(mesh, spec)) for each, spec in (
            (x, PartitionSpec(None, "fsdp")), (dy, PartitionSpec(None, "tensor")),
            (momentum, PartitionSpec(None, "fsdp", "tensor"))))
        decay, scale = (jax.device_put(each, NamedSharding(mesh, split["tensor"])) for each in (decay, scale))
        rows = jax.device_put(rows, NamedSharding(mesh, split["fsdp"]))
        updated = functools.partial(_momentum_updated, decay=decay, scale=scale, rows=rows)
        with tuning.seen() as launched:
            jax.make_jaxpr(functools.partial(updated, interpret=False))(x, dy, momentum)
        got = jax.jit(functools.partial(updated, interpret=True))(x, dy, momentum)
    shapes = {(each.arguments.arguments["tokens"].shape, each.arguments.arguments["cotangent"].shape)
              for each in launched if isinstance(each.op, grouped_matmul.MosaicTgmm)}
    assert shapes == {((ROWS, depth // 2), (ROWS, width // 4))}, shapes
    np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


def _gained(rows, gain):
    """A prologue scaling each feature of the rows by its gain, rounded back to their dtype."""
    return (rows.astype(jnp.float32) * gain).astype(rows.dtype)


def _width_gained(rows, gain):
    """`_gained` by twice the rows' width over 256: a coefficient its program reads off its rows' shape."""
    return (rows.astype(jnp.float32) * gain * (rows.shape[-1] // 128)).astype(rows.dtype)


@pytest.mark.mesh(devices=8)
@pytest.mark.parametrize("case", ["one axis on both", "a declared column-local prologue",
                                  "a proven column-local prologue", "a prologue reading its rows' width",
                                  "a proven prologue, an fp32 cotangent", "a gain split on both axes",
                                  "columns split on both axes, the rows on one",
                                  "whole features, the depth rows' scale on the columns' axis",
                                  "whole features, the momentum's rows on both axes",
                                  "replicated products, their sides split"])
def test_a_kernel_gradients_split_rows_keep_their_axis_and_their_column_local_prologue(case):
    """A grouped kernel gradient (`gemm.gemm_t`) through a momentum update on eight devices of an fsdp axis
    of two and a tensor axis of four, Explicit, traced for a B300's native launch, each device's cells its
    own launch (`gemm_route.cells_mapped`), bitwise the update of the gradient XLA sums of the rows as formed:
    its rows' features and its cotangent's columns split on the one tensor axis, the rows keeping it and the
    cotangent's columns gathered (`ragged_placement`'s rule), where its map placed both on the axis (row
    17944's review); or its rows formed by a prologue scaling each feature by its gain (`_gained`, the gain
    split with the features on the fsdp axis), declared column-local or not, its whole program's restriction
    proving it so as its launch binds it (`locality.prologue_unit`), each device's features formed by that
    restriction of the whole call's program: a coefficient read off the rows' whole width (`_width_gained`)
    as the whole call reads it, where each device's program retraced at its share halved it; a cotangent
    wider than the rows, the product's dtype theirs widened after the prologue; a gain split on both axes,
    the product's operands placing the cells and the gain resharded to them, where its own split refused
    the map; or the cotangent's columns split on both axes beside the rows on one, the columns keeping the
    axis the rows leave (`mesh.placed_once`, `ragged_placement`'s too), where the rule dropped them whole
    (row 17944's train review); or whole features beside cotangent columns and the depth rows' scale on one
    axis, the cotangent's columns keeping it as XLA's placement does, the scale gathered, where the side's
    claim on the rows took it (the product's operands' axes reserved before a side's); or beside them the
    momentum's rows on both axes, the rows split on the one axis the product leaves, both sides' splits
    alike on it; or replicated products beside sides alone split, the rows' on fsdp and the columns' on
    tensor and on both axes, the rows claiming fsdp first, the columns' then alike on tensor (row 18018)."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    depth, width = 256, 512
    x, dy, momentum, decay, scale, rows, _ = _momentum_drawn(17945, depth, width)
    gain = jnp.asarray(np.random.default_rng(17945).integers(1, 4, depth) / 2, jnp.float32)
    formed = {"a declared column-local prologue": hooks.ColumnLocal(_gained),
              "a proven column-local prologue": _gained, "a prologue reading its rows' width": _width_gained,
              "a proven prologue, an fp32 cotangent": _gained,
              "a gain split on both axes": _gained}.get(case)
    dy = dy.astype(jnp.float32) if case == "a proven prologue, an fp32 cotangent" else dy
    want = _momentum(_kernel_gradient(x if formed is None else formed(x, gain), dy, SIZES), momentum, decay,
                     scale, rows)
    mesh = Mesh(np.asarray(jax.devices()[:8]).reshape(2, 4), ("fsdp", "tensor"),
                axis_types=(AxisType.Explicit,) * 2)
    both = ("fsdp", "tensor")
    # Each case's placements (the rows' features, the cotangent's columns, the gain, the depth rows' scale,
    # the momentum's rows and columns, the decay and the scale) and its devices' launches' depth and width.
    base = {"features": "fsdp", "cotangent": "tensor", "gain": "fsdp", "rows": "fsdp",
            "held": ("fsdp", "tensor"), "decay": "tensor", "scale": "tensor",
            "split": (depth // 2, width // 4)}
    whole = {"features": None, "gain": None, "rows": "tensor", "held": (None, "tensor"),
             "split": (depth, width // 4)}
    laid = {**base, **{
        "one axis on both": {"features": "tensor", "gain": "tensor", "rows": "tensor",
                             "held": ("tensor", None), "decay": None, "scale": None,
                             "split": (depth // 4, width)},
        "a gain split on both axes": {"gain": both},
        "columns split on both axes, the rows on one": {"cotangent": both},
        "whole features, the depth rows' scale on the columns' axis": whole,
        "whole features, the momentum's rows on both axes": {**whole, "held": (both, None),
                                                             "split": (depth // 2, width // 4)},
        "replicated products, their sides split": {"features": None, "cotangent": None, "gain": None,
                                                   "held": both, "scale": both},
    }.get(case, {})}
    with jax.set_mesh(mesh), generation.assumed("sm103"):
        place = functools.partial(NamedSharding, mesh)
        x, dy, gain, rows, momentum, decay, scale = (jax.device_put(each, place(spec)) for each, spec in (
            (x, PartitionSpec(None, laid["features"])), (dy, PartitionSpec(None, laid["cotangent"])),
            (gain, PartitionSpec(laid["gain"])), (rows, PartitionSpec(laid["rows"])),
            (momentum, PartitionSpec(None, *laid["held"])), (decay, PartitionSpec(laid["decay"])),
            (scale, PartitionSpec(laid["scale"]))))
        prologue = None if formed is None else Hook(formed, (Side(gain, ("depth",)),))
        updated = functools.partial(_momentum_updated, decay=decay, scale=scale, rows=rows, prologue=prologue)
        with tuning.seen() as launched:
            jax.make_jaxpr(functools.partial(updated, interpret=False))(x, dy, momentum)
        got = jax.jit(functools.partial(updated, interpret=True))(x, dy, momentum)
    shapes = {(each.arguments.arguments["tokens"].shape, each.arguments.arguments["cotangent"].shape)
              for each in launched if isinstance(each.op, grouped_matmul.MosaicTgmm)}
    assert shapes == {((ROWS, laid["split"][0]), (ROWS, laid["split"][1]))}, shapes
    np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


@pytest.mark.mesh(devices=8)
@pytest.mark.parametrize("dense", [False, True], ids=["grouped", "dense"])
@pytest.mark.parametrize("axis", ["data", "tensor"])
def test_a_kernel_gradients_whole_width_update_reads_its_columns_scale_where_its_sums_lie(dense, axis):
    """A grouped or a dense kernel gradient (`gemm.gemm_t`) through an update reading its whole output
    (`_momentum_row_summed`) on eight devices of an fsdp, a tensor and a data axis, Explicit, on XLA's
    program: its rows' features split on fsdp and its cotangent's columns on fsdp and tensor, its sums'
    columns on tensor (`ragged_placement`, `mesh.placed_once`), its columns' decay and scale on the data or
    the tensor axis, bitwise the update of the gradient XLA sums of the rows as formed: each side placed on
    the dimensions it spans as the sums are before the update reads it (`sides.gradient_epilogue`), where a
    scale on another axis than the sums' columns raised (row 18017)."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    depth, width = 256, 512
    x, dy, momentum, decay, scale, rows, _ = _momentum_drawn(18017, depth, width)
    sizes, momentum = (None, momentum[:1]) if dense else (SIZES, momentum)
    want = _momentum_row_summed(_kernel_gradient(x, dy, sizes), momentum, decay, scale, rows)
    mesh = Mesh(np.asarray(jax.devices()[:8]).reshape(2, 2, 2), ("fsdp", "tensor", "data"),
                axis_types=(AxisType.Explicit,) * 3)
    with jax.set_mesh(mesh):
        place = functools.partial(NamedSharding, mesh)
        x, dy, decay, scale = (jax.device_put(each, place(spec)) for each, spec in (
            (x, PartitionSpec(None, "fsdp")), (dy, PartitionSpec(None, ("fsdp", "tensor"))),
            (decay, PartitionSpec(axis)), (scale, PartitionSpec(axis))))

        def updated(x, dy, momentum, decay, scale, rows):
            sides = (Side(momentum, ("groups", "rows", "columns")), Side(decay, ("columns",)),
                     Side(scale, ("columns",)), Side(rows, ("rows",)))
            return gemm.gemm_t(x, dy, None if sizes is None else jnp.asarray(sizes), out_dtype=jnp.float32,
                               epilogue=Hook(_momentum_row_summed, sides))

        got = jax.jit(updated)(x, dy, momentum, decay, scale, rows)
    np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


@pytest.mark.mesh(devices=8)
def test_a_products_placement_keeps_a_later_dimensions_other_axes():
    """A ragged product's output placed from its operands' dimensions (`xla_products.ragged_placement`): rows
    split on fsdp and columns on fsdp and tensor place the columns on tensor, the axis the rows leave, as
    the kernel gradient's cell map places them (`mesh.placed_once`), where the rule dropped the columns'
    entry whole (row 17944's train review); and a dense product contracting a dimension both sides split on
    the data axis (`sharding.contracted_alike`), its free dimensions on fsdp and on fsdp and tensor, alike,
    the data axis summed and reserved (row 18019)."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    from dew.nn import sharding
    from dew.nn.kernels import xla_products

    mesh = Mesh(np.asarray(jax.devices()[:8]).reshape(2, 2, 2), ("fsdp", "tensor", "data"),
                axis_types=(AxisType.Explicit,) * 3)
    with jax.set_mesh(mesh):
        x, dy, lhs, rhs = (jax.device_put(jnp.zeros((16, 64), jnp.bfloat16), NamedSharding(mesh, spec))
                           for spec in (PartitionSpec(None, "fsdp"), PartitionSpec(None, ("fsdp", "tensor")),
                                        PartitionSpec("fsdp", "data"),
                                        PartitionSpec("data", ("fsdp", "tensor"))))
        ragged = xla_products.ragged_placement((None, (x, 1), (dy, 1)))
        _, _, dense = sharding.contracted_alike(lhs, rhs, (((1,), (0,)), ((), ())))
    assert ragged.spec.partitions == (None, "fsdp", "tensor"), ragged
    assert dense.spec.partitions == ("fsdp", "tensor"), dense


@pytest.mark.mesh(devices=2)
def test_an_fp32_kernel_gradients_part_launches_read_no_split_side_of_its_epilogue():
    """An fp32 grouped kernel gradient above the default precision (`gemm.gemm_t`) traced for an sm90 outside
    its mesh's context, its momentum split by its type: each device's columns their own Mosaic launch, on
    the mesh the momentum's type names (`gemm_route.cells_mapped`, `sharding.typed_mesh`, row 17871), none
    reading the split side as if whole, where the split side refused every launch (row 17833)."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    x, dy, momentum, decay, scale, rows, _ = _momentum_drawn(17834)
    mesh = Mesh(np.asarray(jax.devices()[:2]), ("tensor",), axis_types=(AxisType.Explicit,))
    momentum = jax.device_put(momentum, NamedSharding(mesh, PartitionSpec(None, None, "tensor")))
    whole = NamedSharding(mesh, PartitionSpec())
    x, dy = (jax.device_put(each.astype(jnp.float32), whole) for each in (x, dy))
    with generation.assumed("sm90"), tuning.seen() as launched:
        jax.make_jaxpr(functools.partial(_momentum_updated, decay=decay, scale=scale, rows=rows,
                                         interpret=False,
                                         precision=jax.lax.Precision.HIGHEST))(x, dy, momentum)
    widths = {each.arguments.arguments["cotangent"].shape[-1] for each in launched
              if isinstance(each.op, grouped_matmul.MosaicTgmm)}
    assert widths == {WIDTH // 2}, [type(each.op).__name__ for each in launched]


@INTERPRETS
@pytest.mark.parametrize("named", [True, False], ids=["the template named", "by default"])
@pytest.mark.parametrize("column", [False, True], ids=["mapped rows", "a matrix's own column"])
def test_vmapped_dense_kernel_gradients_epilogues_fold_onto_one_grouped_launch(column, named):
    """A batch of dense kernel gradients (`jax.vmap` of `gemm.gemm_t`), each updating its own matrix's
    momentum (a mapped tile) and its own depth rows' scale (mapped rows), its decay a value a column, shared
    or its own matrix's (a mapped column, its epilogue indexing it `[None, :]`), its scale shared: one
    grouped launch of an sm90's template, the template named or chosen by default, its batch the launch's
    groups and each mapped side its group's (`batched._folded_sides`), its kernel gradient's every tile one
    group's, so a mapped column reaches its hook a column at its tile's group (`Hooks.group_tiles`), not a
    tile of the group's rows alike (row 17738): no matrix's own launch emitted, and bitwise each matrix's
    update."""
    batch, rng = 3, np.random.default_rng(17738)
    x = jnp.asarray(rng.integers(-2, 3, (batch, ROWS, DEPTH)), jnp.bfloat16)
    dy = jnp.asarray(rng.integers(-2, 3, (batch, ROWS, WIDTH)), jnp.bfloat16)
    momentum = jnp.asarray(rng.integers(-8, 9, (batch, DEPTH, WIDTH)), jnp.float32)
    decay = jnp.asarray(rng.integers(1, 5, (batch, WIDTH) if column else WIDTH) / 8, jnp.float32)
    scale = jnp.asarray(rng.integers(1, 5, WIDTH) / 8, jnp.float32)
    rows = jnp.asarray(rng.integers(1, 3, (batch, DEPTH)) / 2, jnp.float32)
    mapped = (0, 0, 0, 0 if column else None, 0)

    def ranked(dw, momentum, decay, scale, rows):
        return _momentum(dw, momentum, decay[None, :], scale, rows)

    def one(x, dy, momentum, decay, rows, *, interpret=True):
        epilogue = Hook(ranked, (Side(momentum, ("rows", "columns")), Side(decay, ("columns",)),
                                 Side(scale, ("columns",)), Side(rows, ("rows",))))
        chosen = generation.chosen(grouped_matmul="mosaic") if named else contextlib.nullcontext()
        with generation.assumed("sm90"), chosen:
            return gemm.gemm_t(x, dy, None, out_dtype=jnp.float32, epilogue=epilogue,
                               interpret_on_cpu=interpret)

    arguments = (x, dy, momentum, decay, rows)
    # Its native launches as an sm90 runs them (no interpreter's loops): one, over the batch's rows, and no
    # loop over the matrices around it (each native kernel's own body opaque, `programs.opaque`).
    with tuning.seen() as launched:
        program = jax.make_jaxpr(jax.vmap(functools.partial(one, interpret=False), in_axes=mapped))(
            *arguments)
    folded = [each for each in launched if isinstance(each.op, grouped_matmul.MosaicTgmm)
              and each.arguments.arguments.get("epilogue_operands")
              and each.arguments.arguments["tokens"].shape[0] == batch * ROWS]

    def native(jaxpr):
        for eqn in jaxpr.eqns:
            if programs.opaque(eqn) or eqn.primitive.name == "scan":
                yield "launch" if programs.opaque(eqn) else "scan"
            for body in programs.bodies(eqn):
                yield from native(body)

    assert len(folded) == 1 and list(native(program.jaxpr)) == ["launch"], (folded, list(native(
        program.jaxpr)))

    def truth(x, dy, momentum, decay, rows):
        return _momentum(_kernel_gradient(x, dy, None), momentum[None], decay, scale, rows)

    np.testing.assert_array_equal(np.asarray(jax.jit(jax.vmap(one, in_axes=mapped))(*arguments)),
                                  np.asarray(jax.jit(jax.vmap(truth, in_axes=mapped))(*arguments)))


@INTERPRETS
@pytest.mark.parametrize(("kernel", "dense", "tile"), [
    ("mosaic", False, COOPERATIVE), ("mosaic", True, COOPERATIVE),
    ("mosaic", False, tiling.Tiles(64, 64, 64, 2, 1, splits=3, family="wgmma")), ("xla", False, None)],
    ids=["grouped", "dense", "grouped split", "xla"])
def test_a_kernel_gradient_stored_through_its_rounding_is_the_rounded_gradient_widened(kernel, dense, tile):
    """`gemm.gemm_t`'s `epilogue`: a kernel gradient rounded to bf16 and stored in fp32 (a narrowed read's
    gradient widened to its master's) by one launch of an sm90's template at one tile (interpreted: grouped,
    dense, and a split's runs, summed before the rounding) or XLA's program, its sums a bf16 output's
    (`tgmm_call`'s `summed_as`) and promoted as one's at the highest precision, on par with its bf16
    gradient widened after it (check 1) against the float64 gradient; every value bf16's, no bf16 gradient
    stored and read back to widen it. An epilogue reading its output's extent reads the gradient's depth by
    its columns on every route, as XLA's program stores it."""
    sizes = None if dense else SIZES
    pinned = {} if tile is None else {grouped_matmul.MosaicTgmm: tile}

    def gradient(x, dy, **options):
        with generation.assumed("sm90"), generation.chosen(grouped_matmul=kernel), tuning.pinned(pinned):
            return gemm.gemm_t(x, dy, None if dense else jnp.asarray(SIZES), interpret_on_cpu=True, **options)

    def widened(x, dy):
        return gradient(x, dy, out_dtype=jnp.float32, epilogue=_rounded)

    def narrow(x, dy):
        return gradient(x, dy, out_dtype=jnp.bfloat16).astype(jnp.float32)

    def truth(x, dy):
        return _kernel_gradient(x.astype(jnp.float64), dy.astype(jnp.float64), sizes)

    with tuning.seen() as launched:
        jax.eval_shape(widened, *_gradient_rows_draw(0))
    templated = [each for each in launched if isinstance(each.op, grouped_matmul.MosaicTgmm)]
    assert len(templated) == (kernel == "mosaic"), launched
    got = jax.jit(widened)(*_gradient_rows_draw(0))
    assert got.dtype == jnp.float32, got.dtype
    np.testing.assert_array_equal(np.asarray(got), np.asarray(got.astype(jnp.bfloat16).astype(jnp.float32)))
    assert_as_exact(jax.jit(widened), jax.jit(narrow), _gradient_rows_draw,
                    f"a rounded kernel gradient on {kernel}", seeds=SEEDS, truth_fn=truth)

    def sums_exactly(**options):
        with tuning.seen() as launched:
            jax.eval_shape(functools.partial(gradient, precision=HIGHEST, **options), *_gradient_rows_draw(0))
        return [each.arguments.arguments["exact_sums"] for each in launched
                if isinstance(each.op, grouped_matmul.MosaicTgmm)]
    assert sums_exactly(out_dtype=jnp.float32, epilogue=_rounded) == sums_exactly(out_dtype=jnp.bfloat16)
    def fanned(x, dy, **options):
        return gradient(x, dy, out_dtype=jnp.float32, **options)
    x, dy = _gradient_rows_draw(0)
    np.testing.assert_array_equal(jax.jit(lambda *a: fanned(*a, epilogue=lambda s: s / s.shape[-2]))(x, dy),
                                  jax.jit(fanned)(x, dy) / DEPTH)


def _gradient_rows_draw(seed):
    """Rows and a cotangent for a kernel gradient, both bf16."""
    rng = np.random.default_rng(seed + 4)
    return (jnp.asarray(rng.normal(size=(ROWS, DEPTH)), jnp.bfloat16),
            jnp.asarray(rng.normal(size=(ROWS, WIDTH)), jnp.bfloat16))


HIGHEST, DEFAULT = jax.lax.Precision.HIGHEST, jax.lax.Precision.DEFAULT


@pytest.mark.parametrize("columns", [1, 3, 5, 6, 8, 16, 64])
@pytest.mark.parametrize("grouped", [False, True], ids=["dense", "grouped"])
def test_a_dense_band_is_a_power_of_two_and_a_grouped_band_reads_each_row_block_once(columns, grouped):
    """`resources.band` at Qwen3-30B-A3B's H100 gate forward; a dense snake dividing by a non-power-of-two
    count spilled a 128 x 256 kernel gradient; a narrower band read a grouped product's rows again."""
    band = resources.band(132, 256, 128, columns, row_tiles=6, grouped=grouped, cluster=2)
    assert 1 <= band <= columns and (band == columns if grouped else band & (band - 1) == 0), band


@pytest.mark.parametrize("form", ["static", "traced", "host"])
@pytest.mark.parametrize("minor_dim", [0, 1])
@pytest.mark.parametrize(("major", "minor", "width"),
                         [(3, 45, 16), (8, 48, 16), (1, 5, 4), (5, 7, 1), (4, 3, 8)])
def test_the_planar_snake_walks_every_tile_once_in_its_bands(major, minor, width, minor_dim, form):
    """`tail.planar_snake`, the persistent walk's tile order, and `tail.snaked`,
    the host's walk a plan prices."""
    shape = (minor, major) if minor_dim == 0 else (major, minor)
    expected = []
    for band in range(-(-minor // width)):
        for line in range(major):
            along = line if band % 2 == 0 else major - 1 - line
            for offset in range(min(width, minor - band * width)):
                across = band * width + offset
                expected.append((across, along) if minor_dim == 0 else (along, across))

    def walked(indices, first, second):
        grid = (first, second) if form == "traced" else shape
        return jax.vmap(lambda index: tail.planar_snake(index, grid, minor_dim, width))(indices)

    walk = (tail.snaked(np.arange(major * minor), shape, minor_dim, width) if form == "host"
            else jax.jit(walked)(jnp.arange(major * minor, dtype=jnp.int32), *shape))
    np.testing.assert_array_equal(np.stack(walk, axis=1), np.asarray(expected))


def test_a_family_that_takes_no_pingpong_refuses_it():
    """`mosaic.Family.takes_pingpong`: own producer loads every tile. A consumer-fed ring's first consumer
    loads every step, its partner none past the primed stages; tcgen05's accumulators turn by tile."""
    with pytest.raises(ValueError):
        dataclasses.replace(FED, pingpong=True)
    tcgen05 = pricing.family_of(tiling.Tiles(128, 128, 64, 3, 1, family="tcgen05"), jnp.bfloat16)
    for family in (mosaic_sm90.FED, tcgen05):
        with pytest.raises(ValueError):
            family.persist_scratch(2, pingpong=True)


PINNED = {"ping-pong": (PINGPONG, None), "ping-pong pair": (PINGPONG_PAIRED, None), "fed": (FED, FED)}
"""Hopper tiles for a forward and input gradient, then the kernel gradient's (None: a dense one's
ping-pong at 64 x 64, a grouped one's cooperative); fed: a cooperative its first consumer feeds."""


@runs("sm90")
@pytest.mark.parametrize("pin", PINNED)
@pytest.mark.parametrize("case", ["plain", "dense plain"])
def test_a_pinned_tile_holds_check_1_with_its_gradients(case, pin):
    """`PINNED` tiles through the template's reverse mode; a fed tile's hooked forms hold check 1 at
    `a_cooperative_tile_holds_check_1_with_its_hooks`."""
    spec = CASES["plain"] if case == "plain" else dataclasses.replace(CASES["plain"], dense=True)
    forward, gradient = PINNED[pin]
    if gradient is None:
        gradient = dataclasses.replace(forward, block_m=64, block_n=64) if spec.dense else COOPERATIVE
    pinned = {grouped_matmul.MosaicGmm: forward, grouped_matmul.MosaicTgmm: gradient}
    with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"), tuning.pinned(pinned):
        assert_as_exact(_gradients(_dew(spec, interpret_on_cpu=True)), _gradients(_plain(spec)),
                        _gradient_draw(spec), f"{case} gradients at {forward}", seeds=SEEDS,
                        truth_fn=_gradients(_plain(spec, truth=True)))


def test_a_step_is_priced_at_the_longer_of_its_products_and_its_shared_traffic():
    """`pricing.step_seconds`, its shared-memory bytes as each issuer reads them: a B200's single-CTA
    tcgen05 step is shared memory's where a pair's is not."""
    b200, h100 = generation.gpu_target("sm100"), generation.gpu_target("sm90")
    wgmma = pricing.family_of(COOPERATIVE, jnp.bfloat16)
    alone = dataclasses.replace(COOPERATIVE, warpgroups=1)
    assert (pricing.step_shared_bytes(alone, wgmma, (2, 2))
            == pricing.step_shared_bytes(COOPERATIVE, wgmma, (2, 2)))
    one_cta = tiling.Tiles(128, 128, 64, 6, 8, warpgroups=1, family="tcgen05")
    pair = tiling.Tiles(128, 128, 64, 5, 8, warpgroups=1, cluster=2, family="tcgen05.pair")

    def per_flop(tiles, target):
        family = pricing.family_of(tiles, jnp.bfloat16)
        flops = 2 * tiles.block_m * pricing.tile_columns(tiles, family) * tiles.block_k
        return pricing.step_seconds(tiles, target, (2, 2), issued=jnp.bfloat16) / flops

    assert per_flop(pair, b200) < per_flop(one_cta, b200)
    cooperative = tiling.Tiles(128, 256, 64, 4, 8, warpgroups=2, family="wgmma")
    tensor = cost.rates(h100, device=False).tensor
    assert pricing.step_seconds(cooperative, h100, (2, 2), issued=jnp.bfloat16) == 2 * 128 * 256 * 64 / tensor
    walk = pricing.gmm_walk(pair, pricing.family_of(pair, jnp.bfloat16), rows=9216, called=9216, width=2560,
                            depth=24576, groups=None).priced(
        operand_bytes=0, held=9216, width=2560, stored=2, uniform_depth=True, itemsizes=(2, 2),
        multiprocessors=148, step_seconds=1.0, bandwidth=1.0, launch_seconds=None)
    assert walk.output * pair.block_m * 2 * pair.block_n == 9216 * 2560


@pytest.mark.parametrize("width", [4096 * 7, 4096 * 6])
def test_an_a100s_deep_input_gradient_keeps_its_balanced_tile(width):
    """`MosaicGmm.derived` on mma.sync: tiles by reads a FLOP, not its walk's price, which picks 192 x 64
    (row 15790: the walk ranks the tiles of a family that takes a ping-pong schedule alone)."""
    target = generation.gpu_target("NVIDIA A100-SXM4-40GB")
    spec = functools.partial(jax.ShapeDtypeStruct, dtype=jnp.bfloat16)
    launch, groups = grouped_matmul.MosaicGmm(), jax.ShapeDtypeStruct((1,), jnp.int32)
    with generation.assumed(target):
        call = launch.bind(spec((8192, width)), spec((1, 4096, width)), groups, interpret=False,
                           out_dtype="bfloat16", trans_rhs=True, dense=True)
        tile = launch.derived(call, target)
    assert tile is not None and (tile.block_m, tile.block_n) == (128, 128), tile


def _two_consumer_seconds(launch, call, target, block_m: int, block_n: int) -> float:
    """The walk's seconds of `call` at a two-consumer warpgroup MMA tile `block_m x block_n` on a pair of
    multiprocessors, as its derivation forms one, at the stages its launch plans (`resources.plan`), which
    it holds (`legal`)."""
    tile = tiling.Tiles(block_m, block_n, 64, 2, 8, warpgroups=2, family="wgmma", cluster=2)
    family = pricing.family_of(tile, jnp.bfloat16, target)
    planned = resources.plan((launch.launch_of(call, tile, target),), family, target, programs=1)
    assert planned is not None, tile
    tile = dataclasses.replace(tile, stages=planned[0].stages)
    assert launch.legal(call, tile, target), tile
    return launch._walk_seconds(call, tile, target)


@pytest.mark.parametrize("depth", [9216, 8192, 4096, 10240])
def test_a_hoppers_input_gradient_into_2560_columns_prices_two_64_by_160_accumulators_under_128_by_256(depth):
    """`derivation._derived_columns`'s `staged` (row 15790): 160, no whole swizzle, staged whole, and of two
    consumers' tiles a 256 x 160 one priced under 128 x 256, as a GH200 measured them; the swizzled forward's
    by `allocations.column_parts`: 128 + 32, two streams."""
    target = generation.gpu_target("NVIDIA GH200 480GB")
    spec = functools.partial(jax.ShapeDtypeStruct, dtype=jnp.bfloat16)
    launch, groups = grouped_matmul.MosaicGmm(), jax.ShapeDtypeStruct((1,), jnp.int32)
    with generation.assumed(target):
        gradient = launch.bind(spec((12288, depth)), spec((1, 2560, depth)), groups, interpret=False,
                               out_dtype="bfloat16", trans_rhs=True, dense=True)
        forward = launch.bind(spec((12288, depth)), spec((1, depth, 2560)), groups, interpret=False,
                              out_dtype="bfloat16", trans_rhs=False, dense=True)
        family = pricing.family_of(tiling.Tiles(256, 160, 64, 2, 1, warpgroups=2, family="wgmma"),
                                   jnp.bfloat16, target)
        widths = derivation._derived_columns(family, 2560, jnp.bfloat16, 1, staged=True)
        narrow = _two_consumer_seconds(launch, gradient, target, 256, 160)
        wide = _two_consumer_seconds(launch, gradient, target, 128, 256)
        forwards = launch.derived(forward, target)
    assert 160 in widths and narrow < wide, (widths, narrow, wide)
    assert forwards.block_n % 64 == 0 or allocations.column_parts(
        pricing.family_of(forwards, jnp.bfloat16), forwards.block_n, jnp.bfloat16) is not None, forwards


@pytest.mark.parametrize("shape", [(12288, 2560, 2560), (24576, 2048, 512)])
def test_an_h100s_dense_product_assembles_at_the_tile_it_derives(shape):
    """`pricing.entry_floor`: a tile's products assemble within its launch's share, whatever its consumers'
    raise. Three consumers' 64 x 256 products, at the 128 registers four warpgroups launch with, were
    refused by ptxas (C7602: 154), raised to 160 before them."""
    rows, depth, width = shape

    def product(x, w):
        with generation.chosen(grouped_matmul="mosaic"):
            return gemm.gemm(x, w, None, out_dtype=jnp.bfloat16)

    lowered_for(product, (jax.ShapeDtypeStruct((rows, depth), jnp.bfloat16),
                          jax.ShapeDtypeStruct((depth, width), jnp.bfloat16)), "sm90").compile()


@pytest.mark.parametrize(("compute", "precision", "outputs", "promoted", "refused"), [
    (jnp.bfloat16, HIGHEST, (jnp.float32,), True, None),
    (jnp.bfloat16, HIGHEST, (jnp.bfloat16,), False, None),
    (jnp.bfloat16, HIGHEST, (jnp.bfloat16, jnp.float32), True, None),
    (jnp.bfloat16, jax.lax.Precision.HIGH, (jnp.float32,), False, None),
    (jnp.float16, DEFAULT, (jnp.float32,), False, None),
    (jnp.bfloat16, DEFAULT, (jnp.bfloat16,), False, None),
    (jnp.float32, DEFAULT, (jnp.float32,), False, None),
    (jnp.float32, HIGHEST, (jnp.float32,), True, "TF32"),
    (jnp.int8, DEFAULT, (jnp.float32,), False, "int8"),
    (jnp.float8_e4m3fn, DEFAULT, (jnp.bfloat16,), True, None),
    (jnp.float8_e5m2, DEFAULT, (jnp.float32,), True, None),
    (jnp.bfloat16, jax.lax.DotAlgorithmPreset.BF16_BF16_F32, (jnp.float32,), True, None),
    (jnp.float16, jax.lax.DotAlgorithmPreset.F16_F16_F32, (jnp.float16,), False, None),
    (jnp.float32, jax.lax.DotAlgorithmPreset.F32_F32_F32, (jnp.float32,), True, "TF32"),
    (jnp.bfloat16, jax.lax.DotAlgorithmPreset.F64_F64_F64, (jnp.float32,), True, "algorithm"),
    (jnp.bfloat16, jax.lax.DotAlgorithmPreset.TF32_TF32_F32, (jnp.bfloat16,), False, "algorithm"),
    (jnp.float32, jax.lax.DotAlgorithmPreset.BF16_BF16_F32_X3, (jnp.float32,), True, "algorithm"),
])
def test_a_product_declares_its_promotion_and_the_kernels_refusal(compute, precision, outputs, promoted,
                                                                   refused):
    """`product.declared`: FP8 products always promote (testing.md, FP8 products); kernels refuse fp32
    above the default (they multiply in TF32) and algorithms failing `precision.exact_products`; a 16-bit
    product under 'tensorfloat32' (HIGH) promotes as at the default (row 16615)."""
    declared = product.declared(compute, precision, outputs=outputs)
    assert declared.promoted is promoted
    assert (declared.refusal is None) is (refused is None)


def test_a_multiwave_cluster_products_last_wave_splits_alike_by_its_own_wave_count():
    """`pricing._split_alike`: last wave at most half full, each tail tile's depth in `pairs // rem` parts
    (a part a step at least); none for a kernel gradient, no receipt timed, or a prologue's (row 15736)."""
    tile = tiling.Tiles(128, 256, 64, 4, 8, warpgroups=2, cluster=2, family="wgmma")
    launch, bf16 = grouped_matmul.MosaicGmm(), functools.partial(jax.ShapeDtypeStruct, dtype=jnp.bfloat16)
    sizes = jax.ShapeDtypeStruct((1,), jnp.int32)
    with generation.assumed("sm90"):
        target = generation.gpu_target()
        for depth, width, partitions in ((9216, 2560, 54), (2560, 9216, 60), (128, 2560, 36),
                                         (4096, 4096, None)):
            ba = launch.bind(bf16((12288, depth)), bf16((1, width, depth)), sizes, out_dtype="bfloat16",
                             trans_rhs=True, interpret=False, dense=True)
            plan = launch._tail(ba, tile, target)[1]
            assert (None if plan is None else plan.partitions) == partitions, (depth, width, plan)
        assert pricing._split_alike(18, 66, 144, gradient=True, plain=True) is None
        assert pricing._split_alike(18, 66, 144, gradient=False, plain=False) is None
        assert pricing._split_alike(34, 66, 144, gradient=False, plain=True) is None
        assert pricing._split_alike(1, 66, 1, gradient=False, plain=True) is None


def test_a_v5e_tiles_statement_is_the_v5es_wherever_it_is_priced():
    """`staged_bytes` states the target's `GpuTarget.deep_left_copy`, the v5e's copy of its left block:
    one bundle serves every TPU, and a v6e's holds no such copy (row 10152)."""
    launch = grouped_matmul.MosaicGmm()
    bf16 = functools.partial(jax.ShapeDtypeStruct, dtype=jnp.bfloat16)
    tile = tiling.Tiles(512, 1024, 1024, 2, 1, family="mxu")
    stated = {}
    for ambient in ("v5e", "v6e"):
        with generation.assumed(ambient):
            sizes = jax.ShapeDtypeStruct((1,), jnp.int32)
            bound = launch.bind(bf16((8192, 4096)), bf16((1, 4096, 4096)), sizes, interpret=False, dense=True,
                                out_dtype="bfloat16", trans_rhs=False)
            stated[ambient] = {tpu: launch.staged_bytes(bound, tile, generation.gpu_target(tpu))
                               for tpu in ("v5e", "v6e")}
    assert stated["v5e"] == stated["v6e"] and stated["v5e"]["v5e"] > stated["v5e"]["v6e"], stated
