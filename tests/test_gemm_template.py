"""The grouped GEMM template (`dew.nn.kernels.templates.gemm`): its prologue and epilogue through the
Triton (sm80), Mosaic GPU (sm90) and TPU (v5e) launches, interpreted on the CPU, held to check 1 against
the plain program they stand for (`lax.ragged_dot` between the same hooks and casts, differentiated by
JAX) from float64 truth, forward and reverse; its forward mode; the fuser's value; its CUDA lowering on
an H100 and its TPU lowering."""

import collections
import dataclasses
import functools

import jax
import jax.extend.core as jcore
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import INTERPRETS, generations, runs
from jax.experimental.pallas import fuser
from jax.sharding import Mesh
from reference_error import assert_as_exact, with_gradients
from tuned import each_config

from dew.nn import programs
from dew.nn.kernels import fused_gemm, gemm, generation, grouped_launch, grouped_matmul, tuning
from dew.nn.kernels.templates import bodies, compiling, cost, mosaic_sm90, product, resources, tail
from dew.nn.kernels.templates.gemm import allocations, mosaic_tgmm, pricing, tiling
from dew.nn.kernels.templates.hooks import Hook, Side

pytestmark = pytest.mark.kernel

SIZES = (0, 70, 1, 129, 100, 0)
ROWS, DEPTH, WIDTH = 307, 128, 128
ROUTED = sum(SIZES)
SEEDS = 8
"""Each site's declared draws (`reference_error.seeds_for` of the plain program on them; the sites that held
one program bitwise to another before the gate's parity rule, sized paired with the kernel's arm on armada,
8 at every case)."""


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


def reciprocal(x):
    return 1 / x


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
GRADIENT_CASES = ("norm and bias", "gated prologue", "cast prologue", "broadcast axes", "scaled",
                  "two outputs", "wide output", "dense norm and bias", "dense scaled", "dense two outputs")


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
    """The program the template stands for: the prologue rounded to the rows' dtype, each group's rows
    times its matrix rounded alike, summed wide, the epilogue, each output rounded once. As `truth`, on
    float64 inputs: the operands rounded as the program rounds them (forward only), nothing else."""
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
"""`PINGPONG` on a pair of multiprocessors a cluster, the matrix's blocks the pair's row tiles read alike
loaded once between them (multicast), each program's owning consumer releasing its slots: CUTLASS's sm90
ping-pong on its 2 x 1 cluster."""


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


@pytest.mark.parametrize("generation_name", generations("sm80", "sm90", "v5e"))
@pytest.mark.parametrize("case", GRADIENT_CASES)
def test_the_templates_gradients_hold_check_1(generation_name, case):
    """Every operand's cotangent through the template's own reverse mode, against JAX's derivative of
    the plain program, from float64 truth, each generation's arm compiled by the gate: an A100's Triton
    launches, an H100's Mosaic GPU ones and a TPU's (a v5e's, whose Mosaic TPU launches a v6e's are, at
    other tiles)."""
    spec = CASES[case]
    with generation.assumed(generation_name):
        assert_as_exact(_gradients(_dew(spec, interpret_on_cpu=True)), _gradients(_plain(spec)),
                        _gradient_draw(spec), f"{case} gradients on {generation_name}", seeds=SEEDS,
                        truth_fn=_gradients(_plain(spec, truth=True)))


@pytest.mark.parametrize("generation_name", generations("sm80", "sm90"))
def test_every_variant_of_the_mosaic_launches_holds_check_1(generation_name):
    """Each config an opt-in tuning run may time (`KernelOp.variants`: the derived tile and its legal
    neighbours) of the Mosaic GPU forward, and on warpgroup MMA of its kernel gradient, pinned in turn
    and interpreted: as exact as the plain program from float64 truth, so the tuner times only configs
    proven here."""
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


DECODE_CELLS = [("sm80", False, 256, 384), ("sm80", True, 2048, 1024), ("sm90", False, 2048, 1024),
                ("sm90", True, 256, 384)]
"""Each GPU in each orientation, at each extent by turns: every pair of a GPU, an orientation and an extent
meets in some cell (a covering of their pairs), 4 cells where their product took 8."""


@INTERPRETS
@pytest.mark.parametrize(("generation_name", "transpose_rhs", "depth", "width"), DECODE_CELLS,
                         ids=[f"{g}-{t}-{d}x{w}" for g, t, d, w in DECODE_CELLS])
def test_a_decode_steps_dense_product_runs_swapped_and_holds_check_1(generation_name, transpose_rhs, depth,
                                                                    width):
    """A dense product of fewer rows than a role's (a decode step's 4 rows by 256 by 384, or by 2048 by 1024,
    whose depth the derivation may split over the wave, `_decode_split`: unsplit, a GH200's 4096 x 4096
    decode ran 16 programs on 132 multiprocessors, behind XLA's) derives a swapped tile on
    mma.sync (its matrix the MMA's rows, the rows its narrow columns, row 1762) and its own on warpgroup
    MMA, whose swapped tile ran slower, and the Mosaic product interpreted at it holds check
    1 against the plain program over the draws, the matrix stored either way (read transposed where it lies
    `[depth, width]`)."""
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


@pytest.mark.parametrize("generation_name", ["sm80", "sm90"])
@pytest.mark.parametrize("transpose_rhs", [False, True])
def test_a_swapped_dense_product_lowers_for_cuda(generation_name, transpose_rhs):
    """A one-row dense product's tile (an M=1 decode dot over a 2048 x 2048 matrix, row 483) lowers for CUDA
    on the CPU on each family, the matrix stored either way: derived, swapped and split (row 4491), and plain,
    whose Hopper launch prefetches its matrix before its wait (row 3601), freeing the next as loads issue.
    Its matrix stated settled (`bodies.settled`, an engine's weights), the plain Hopper launch's producer
    copies its first stages before its own wait (rows 5487, 14190), and its compile is checked for a write
    of the matrix within the program; unstated, no copy precedes a wait."""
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
    """A grouped product traced on an A100 within `generation.chosen(grouped_matmul='xla')`, its pullback
    run after the block closes, as MoE's implementation='xla' scopes only its own call: the value and both
    gradients on par with the plain program's over the draws (check 1), truth float64's."""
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


def test_each_dense_launch_lowers_once_however_many_layers_call_it():
    """Two layers' dense projections of one shape, their forward and gradients, through the template's
    Mosaic launches lowered for an H100: each distinct launch is one Mosaic GPU call in the lowered program,
    which both layers call, as many as one layer's (`tuning.lowered_once`; row 2808), read from the typed
    lowering (`lowered.kernel_calls`, each lowering site once; row 4492). Each call built and lowered its own
    kernel, a model's identical layers' kernels each again."""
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
    """A bf16 projection whose product states a policy of its own, a DiT's prediction head
    (`fp32_result_dot_general`, `PatchSequenceOutput`'s) and a vocabulary head (`head_dot_general`), where a
    launch takes the dense products: its prediction and its gradients stay its own product's, the prediction
    fp32 (the template's bf16 product rounded the prediction before the loss)."""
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
"""Dense kernel gradients' rows, depth, width and dtype whose 11 output tiles leave a Hopper part of 8
multiprocessors' last wave at most half full, which their launch balances: at rows a step does not divide,
and at a tile of 256 x 128 (exactly summed into fp32 there, a cluster tile, whose tail it refuses)."""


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
    """A part of `generation_name` with 8 multiprocessors, and a dense kernel gradient of `rows` by `depth`
    and `rows` by `width` into `out_dtype` at `tile` (else the derived one), whose tail its launch balances
    there: `(x, w, dy)` to the gradient, `w` unread."""
    target = dataclasses.replace(generation.gpu_target(generation_name), multiprocessors=8, measured={})
    spec = functools.partial(jax.ShapeDtypeStruct, dtype=jnp.bfloat16)
    gradient = grouped_matmul.MosaicTgmm()
    exact = jnp.dtype(out_dtype) == jnp.float32
    with generation.assumed(target):
        call = gradient.bind(spec((rows, depth)), spec((rows, width)), jax.ShapeDtypeStruct((1,), jnp.int32),
                             interpret=False, out_dtype=jnp.dtype(out_dtype).name, dense=True,
                             exact_sums=exact)
        tile = gradient.derived(call, target) if tile is None else tile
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
    """Every slot of a balanced tail's workspace is written once by its launch's segments: a program's own
    where its range starts inside a tile, past the tile's first step, and a tile's where its first program
    walks it with others (`mosaic.Family.fixed_up`'s partials, on a GPU), else zeros (`Tail.segment`'s
    `cleared`): at ranges inside tiles, at fewer steps than ranges (empty ranges), at ranges across tiles'
    edges, a program past the ranges, a step a tile, and a range a tile (each tile walked alone)."""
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
    """A dense kernel gradient's balanced tail, interpreted, holds its fp32 partials in an output of its own
    launch beside the gradient, not in an operand its caller allocates (which XLA's scheduler may hold across
    every launch before it, row 15796), and writes every element of each output it declares."""
    from kernel_outputs import launched_outputs, unwritten

    rows, depth, width, out_dtype = BALANCED_TAILS[0]
    target, gradient = _balanced_gradient(rows, depth, width, out_dtype, "sm90", None)
    with generation.assumed(target), generation.chosen(grouped_matmul="mosaic"):
        found = launched_outputs(gradient, *_dense_draw(rows, depth, width, cotangent=True)(0))
    ((_, (partials, _)),) = found
    assert partials.dtype == np.float32 and partials.ndim == 5, partials.shape
    assert not unwritten(found), unwritten(found)


def a_dense_products_exact_sums_survive_one_row_tile():
    """At the highest precision, a dense fp32 product of one row tile and many depth steps (its first grid
    axis one program, where a program id is a constant) through Triton's launch, named (a dense cell runs
    XLA's dot unnamed, `grouped_matmul.DECLARED`), sums each step's product by an IEEE add: its error
    holds check 1 against XLA's IEEE sums, which a tensor core's truncating accumulation does not."""
    draw = _dense_draw(64, 4096, 128)

    def dew(x, w):
        return gemm.gemm(x, w, None, out_dtype=jnp.float32, precision="highest")

    def xla(x, w):
        return jnp.dot(x, w, precision="highest", preferred_element_type=jnp.float32)

    def truth(x, w):
        return jnp.dot(x.astype(jnp.float64), w.astype(jnp.float64))

    with generation.chosen(grouped_matmul="triton"):
        assert_as_exact(jax.jit(dew), jax.jit(xla), draw, "dense exact sums, one row tile", seeds=SEEDS,
                        truth_fn=truth)


def silu_residual(prod, b, r, dtype=jnp.bfloat16):
    return (jax.nn.silu(prod * 2) + _wide(r)).astype(dtype)


def _moved_columns(columns: int, block: int):
    """A consumer adding to the product a residual's column block `c * c - c` at the product's column block
    `c` (blocks of `block` columns), as a custom fusion whose pull rule says so: block 1 reads block 0, while
    at the classifier's one-point probe (1, 2) the map reads (1, 2), the identity's."""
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
    """A consumer whose residual is read at another column block than the product's, by a map that agrees
    with the identity at one point (`_moved_columns`): the fused product keeps the unfused program's value
    on every element (check 1), the consumer refused the epilogue, its map proved not the identity
    (`fused_gemm._followed`), where a map read at (1, 2) alone was taken for the tile and the kernel added
    each block's own residual (row 3636)."""
    sizes = jnp.asarray(SIZES)

    def draw(seed):
        x, w, _, _, _, u, *_ = _draw(seed)
        return x, w, u[:, :WIDTH].astype(jnp.float32)

    def fusing(x, w, r):
        return _moved_columns(WIDTH, 64)(fused_gemm.fusible_gemm(x, w, sizes, interpret_on_cpu=True), r)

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
"""Gradient cases whose cotangents are 16-bit, so each product of their reverse mode multiplies 16-bit
operands: a prologue reading a side of the rows' shape, sides broadcast along the rows and the columns into
a norm and a bias, and a dense call's norm and bias (a cast's and a norm's depth sides are the broadcast
case's)."""


@runs("v5e")
@pytest.mark.parametrize("case", NARROW_GRADIENT_CASES)
def test_the_tpu_launches_gradients_hold_check_1(case):
    """Every operand's cotangent of a bf16 matrix at the default precision, where no product adds step by
    step, so the forward and both gradients run the TPU's launches, named and interpreted: as exact as
    JAX's derivative of the plain program from float64 truth."""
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


@INTERPRETS
@pytest.mark.parametrize("splits", [2, 3, 5])
def test_a_split_kernel_gradient_holds_check_1(splits):
    """Interpreted, a kernel gradient whose contraction splits into runs of whole steps (`Tiles.splits`:
    each group's rows shared out in 64-row blocks, each run's fp32 partial summed) at groups whose rows fill
    no whole step, an empty group among them and one of a row, with more runs than some groups have blocks:
    each group's gradient on par with XLA's over the draws (check 1), truth float64's."""
    sizes = jnp.asarray(SIZES)
    tiles = tiling.Tiles(64, 64, 64, 2, 1, splits=splits, family='wgmma')

    def split(x, dy):
        return mosaic_tgmm.tgmm(x, dy, sizes, tiles=tiles, out_dtype=jnp.float32, multiprocessors=1,
                               interpret=grouped_launch.INTERPRETED)

    def plain(x, dy, truth=False):
        wide = jnp.float64 if truth else jnp.float32
        # The rows past the groups' belong to none.
        groups = np.concatenate([np.repeat(np.arange(len(SIZES)), SIZES), np.full(ROWS - sum(SIZES), -1)])
        one_hot = jnp.asarray(groups[:, None] == np.arange(len(SIZES))[None, :], wide)
        return jnp.einsum("rg,rd,rw->gdw", one_hot, x.astype(wide), dy.astype(wide))

    assert_as_exact(split, jax.jit(plain), _gradient_rows_draw, f"{splits}-way split kernel gradient",
                    seeds=SEEDS, truth_fn=functools.partial(plain, truth=True))


@INTERPRETS
@pytest.mark.parametrize("generation_name", generations("sm90", "sm100"))
@pytest.mark.parametrize("splits", [2, 3])
def test_a_dense_split_kernel_gradient_reads_its_runs_as_loaded_and_holds_check_1(generation_name, splits):
    """Interpreted as `generation_name`, a dense kernel gradient (one group, every row: `ROWS` rows, no whole
    number of steps) whose contraction splits into runs of whole steps from its first row (`Tiles.splits`,
    `_sliced`), each run's stage read as loaded as the dense call's own (`rows_unstaged`: no step holds two
    runs' rows, and its rows past the call's read zeros), on par with XLA's over the draws (check 1), truth
    float64's."""
    with generation.assumed(generation_name):
        family = "tcgen05" if generation_name == "sm100" else "wgmma"
        tiles = tiling.Tiles(128, 128, 64, 2, 1, splits=splits, family=family)

        def split(x, dy):
            return mosaic_tgmm.tgmm(x, dy, jnp.asarray([ROWS], jnp.int32), tiles=tiles, out_dtype=jnp.float32,
                                   multiprocessors=1, interpret=grouped_launch.INTERPRETED, dense=True)

        def plain(x, dy, truth=False):
            wide = jnp.float64 if truth else jnp.float32
            return (x.astype(wide).T @ dy.astype(wide))[None]

        assert_as_exact(split, jax.jit(plain), _gradient_rows_draw,
                        f"{splits}-way dense split kernel gradient", seeds=SEEDS,
                        truth_fn=functools.partial(plain, truth=True))


@INTERPRETS
@pytest.mark.parametrize("exact_sums", [False, True], ids=["summed in turn", "exact sums"])
def test_a_kernel_gradient_its_consumers_feed_holds_check_1(exact_sums):
    """Interpreted, a kernel gradient at a tile its first consumer feeds (`FED`, two stages), each group a
    tile of its own, groups of no whole step, an empty one and one of a row among them, so its ring is
    reused across steps and tiles; each step summed into the walk's accumulator or apart (`exact_sums`):
    on par with XLA's over the draws (check 1), truth float64's."""
    tiles = dataclasses.replace(FED, stages=2)

    def fed(x, dy):
        return mosaic_tgmm.tgmm(x, dy, jnp.asarray(SIZES), tiles=tiles, out_dtype=jnp.float32,
                               multiprocessors=1, interpret=grouped_launch.INTERPRETED, exact_sums=exact_sums)

    def plain(x, dy):
        return _kernel_gradient(x, dy, SIZES)

    # Truth: the plain kernel gradient on the draw widened to float64.
    assert_as_exact(fed, jax.jit(plain), _gradient_rows_draw, f"fed kernel gradient, exact sums {exact_sums}",
                    seeds=SEEDS)


def _gradient_rows_draw(seed):
    """Rows and a cotangent for a kernel gradient, both bf16."""
    rng = np.random.default_rng(seed + 4)
    return (jnp.asarray(rng.normal(size=(ROWS, DEPTH)), jnp.bfloat16),
            jnp.asarray(rng.normal(size=(ROWS, WIDTH)), jnp.bfloat16))


def selected(x, mask):
    """A prologue keeping the rows an integer mask selects."""
    return jnp.where(mask[:, None] > 0, x, jnp.zeros_like(x))


HIGHEST, DEFAULT = jax.lax.Precision.HIGHEST, jax.lax.Precision.DEFAULT


@pytest.mark.parametrize("columns", [1, 3, 5, 6, 8, 16, 64])
@pytest.mark.parametrize("grouped", [False, True], ids=["dense", "grouped"])
def test_a_band_walks_every_tile_once_and_a_grouped_walk_reads_each_row_block_once(columns, grouped):
    """`resources.band` over Qwen3-30B-A3B's H100 gate forward's facts (132 multiprocessors in pairs, 256-row
    cluster tiles, 128 x 128 tiles): the band is one to every column tile, and the planar snake at it walks
    every output tile once; a dense walk's band is a power of two (its snake's division by another count
    spilled a 128 x 256 kernel gradient); a grouped walk's band is every column tile, so each
    row tile's columns are one band and no band walks a group's rows again (a narrower band read
    a grouped product's rows again)."""
    rows = 6
    band = resources.band(132, 256, 128, columns, row_tiles=rows, grouped=grouped, cluster=2)
    assert 1 <= band <= columns, band
    assert band == columns if grouped else band & (band - 1) == 0, band
    walk = jax.vmap(lambda index: tail.planar_snake(index, (rows, columns), 1, band))(
        jnp.arange(rows * columns, dtype=jnp.int32))
    assert sorted(zip(*(np.asarray(side).tolist() for side in walk), strict=True)) == [
        (row, column) for row in range(rows) for column in range(columns)]


@pytest.mark.parametrize("form", ["static", "traced", "host"])
@pytest.mark.parametrize("minor_dim", [0, 1])
@pytest.mark.parametrize(("major", "minor", "width"),
                         [(3, 45, 16), (8, 48, 16), (1, 5, 4), (5, 7, 1), (4, 3, 8)])
def test_the_planar_snake_walks_every_tile_once_in_its_bands(major, minor, width, minor_dim, form):
    """The persistent walk's tile order (`tail.planar_snake`), jitted, its grid's sides static or traced, and
    the host's walk a plan prices (`tail.snaked`): the minor dimension in bands `width` tiles wide (a last one
    narrower), each band a line at a time along the major dimension, every other band's major order reversed;
    full bands of a power-of-two width and of another, a last band partial or none."""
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
    """Ping-pong is a family's whose own producer loads every tile (`mosaic.Family.takes_pingpong`): a
    consumer-fed ring's tile refuses it, its first consumer loading every ring's steps, its partner's tiles'
    past the primed stages none; and tcgen05's persistent walk, whose accumulators turn by tile."""
    with pytest.raises(ValueError):
        dataclasses.replace(FED, pingpong=True)
    tcgen05 = pricing.family_of(tiling.Tiles(128, 128, 64, 3, 1, family="tcgen05"), jnp.bfloat16)
    for family in (mosaic_sm90.FED, tcgen05):
        with pytest.raises(ValueError):
            family.persist_scratch(2, pingpong=True)


PINNED = {"ping-pong": (PINGPONG, None), "ping-pong pair": (PINGPONG_PAIRED, None), "fed": (FED, FED)}
"""The Hopper tiles a forward and input gradient are pinned to, with their kernel gradient's (None: a dense
one's ping-pong at 64 x 64, its stages read as loaded, four tiles a multiprocessor and two a pair; a grouped
one's the cooperative tile, its consumers preparing halves of a step's rows): ping-pong's (two consumers
taking alternate tiles whole, each finishing its tile while the other issues the next) on one multiprocessor
and on a multicast pair, and a cooperative tile its first consumer feeds, its rings reused across a
program's tiles, every product on it."""


@runs("sm90")
@pytest.mark.parametrize("pin", PINNED)
@pytest.mark.parametrize("case", ["plain", "dense plain"])
def test_a_pinned_tile_holds_check_1_with_its_gradients(case, pin):
    """The Hopper launches pinned to a tile (`PINNED`), interpreted, grouped and dense: the value and every
    gradient through the template's reverse mode as exact as the plain program's from float64 truth. A fed
    tile's hooked forms hold check 1 at `a_cooperative_tile_holds_check_1_with_its_hooks`."""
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
    """A step's price (`pricing.step_seconds`) is the longer of its products at the tensor rate and its
    operands' shared-memory bytes as each issuer reads them: wgmma's cooperative tile and one consumer pass
    alike; a B200's single-CTA tcgen05 step is shared memory's where a pair's is not; a pair's output tiles
    cover the product once."""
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
    """An A100's mma.sync input gradient of a gate and up projection (8,192 rows, 4,096 wide, 24,576 and
    28,672 deep) derives its balanced 128 x 128 tile by reads a FLOP, not 192 x 64 by its walk's price (row
    15790: the walk ranks the tiles of a family that takes a ping-pong schedule alone)."""
    target = generation.gpu_target("NVIDIA A100-SXM4-40GB")
    spec = functools.partial(jax.ShapeDtypeStruct, dtype=jnp.bfloat16)
    launch, groups = grouped_matmul.MosaicGmm(), jax.ShapeDtypeStruct((1,), jnp.int32)
    with generation.assumed(target):
        call = launch.bind(spec((8192, width)), spec((1, 4096, width)), groups, interpret=False,
                           out_dtype="bfloat16", trans_rhs=True, dense=True)
        tile = launch.derived(call, target)
    assert tile is not None and (tile.block_m, tile.block_n) == (128, 128), tile


@pytest.mark.parametrize("depth", [9216, 8192, 4096, 10240])
def test_a_hoppers_input_gradient_into_2560_columns_takes_two_64_by_160_accumulators_a_consumer(depth):
    """A GH200's dense input gradient of Qwen3.5-4B's projections (12,288 rows, `depth` deep, into 2,560
    columns), its matrix lying depth-major, derives 256 x 160 by its walk (row 15790): each consumer two
    64 x 160 accumulators, a width its blocks stage whole though it is no whole swizzle
    (`derivation._derived_columns`'s `staged`), its walk pricing less than 128 x 256's; the forward of the
    same shape, its matrix's blocks swizzled along their width, derives whole swizzles or a width its blocks
    stage in column parts (`allocations.column_parts`: 160 as 128 and 32, each its own stream)."""
    target = generation.gpu_target("NVIDIA GH200 480GB")
    spec = functools.partial(jax.ShapeDtypeStruct, dtype=jnp.bfloat16)
    launch, groups = grouped_matmul.MosaicGmm(), jax.ShapeDtypeStruct((1,), jnp.int32)
    with generation.assumed(target):
        gradient = launch.bind(spec((12288, depth)), spec((1, 2560, depth)), groups, interpret=False,
                               out_dtype="bfloat16", trans_rhs=True, dense=True)
        forward = launch.bind(spec((12288, depth)), spec((1, depth, 2560)), groups, interpret=False,
                              out_dtype="bfloat16", trans_rhs=False, dense=True)
        derived, forwards = launch.derived(gradient, target), launch.derived(forward, target)
    assert (derived.block_m, derived.block_n) == (256, 160), derived
    assert forwards.block_n % 64 == 0 or allocations.column_parts(
        pricing.family_of(forwards, jnp.bfloat16), forwards.block_n, jnp.bfloat16) is not None, forwards


@pytest.mark.parametrize(("compute", "precision", "outputs", "promoted", "refused"), [
    (jnp.bfloat16, HIGHEST, (jnp.float32,), True, None),
    (jnp.bfloat16, HIGHEST, (jnp.bfloat16,), False, None),
    (jnp.bfloat16, HIGHEST, (jnp.bfloat16, jnp.float32), True, None),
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
    """A precision above the default promotes each depth step's partial where an output is fp32, 16-bit
    operands at the default precision summing on the tensor cores, and an FP8 product always
    (testing.md, FP8 products); the kernels refuse
    fp32 products above the default (they multiply in TF32), a dtype they do not multiply in, and a
    declared dot algorithm whose products are not the operands' whole ones (TF32's, bf16 parts of an fp32
    product, F64's: `precision.exact_products`), which a portable route computes."""
    declared = product.declared(compute, precision, outputs=outputs)
    assert declared.promoted is promoted
    assert (declared.refusal is None) is (refused is None)


def test_a_multiwave_cluster_products_last_wave_splits_alike_by_its_own_wave_count():
    """On an H100's derivation (66 cluster pairs), a dense bf16 product's 128 x 256 cluster launch whose
    last wave is at most half full splits that wave alike, each tail tile's depth in `pairs // rem` parts
    (`pricing._split_alike`): Qwen3.5-4B's 2560-wide input gradients, 480 tiles in 7 waves and 18, over 54
    partitions, its 9216-wide one, 1728 in 26 and 12, over 60, a 128-deep one's two steps over 36 (a part a
    step at least); a kernel gradient of as many waves takes none no receipt timed, nor does a product a
    prologue forms, a last wave more than half full or a tile of one step (row 15736)."""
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
    """A v5e's 1024-deep tile priced for an explicit v5e target (`staged_bytes`) states the v5e's copy of its
    left block (`GpuTarget.deep_left_copy`) whatever generation the pricing runs under: one bundle serves
    every TPU, and a v6e's holds no such copy (row 10152)."""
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
