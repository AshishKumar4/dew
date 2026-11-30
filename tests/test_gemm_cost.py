"""A GEMM launch's work as its custom call states it to Dew's FLOP count (`lowered.kernel_launches`): the
hardware's read from what its kernel emits over the walk the launch states (`mosaic_gpu.walk_cost`,
kernel-templates.md section 6: a kernel's work never declared, row 14181), the model's declared apart
(`model_flops`)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh

from dew.nn import programs
from dew.nn.kernels import generation
from dew.nn.kernels.templates.gemm import mosaic_gpu, tiling

pytestmark = pytest.mark.kernel

TILE = tiling.Tiles(128, 128, 64, 3, 1, warpgroups=2, family="wgmma")
"""An H100's cooperative tile: two consumers, each 64 of its 128 rows."""

DEPTH, WIDTH = 256, 128
"""Every product's contraction and columns: four 64-deep steps, one column of tiles."""

SHARE_STEP = 2 * TILE.share * TILE.block_n * TILE.block_k
"""The FLOPs a consumer's share of a tile issues a step."""


def _launch(launch, *arrays):
    """The one Mosaic launch `launch` lowers for an H100 and its calls, as the lowered program's reader reads
    them (`lowered.kernel_launches`)."""
    from dew.nn.kernels.lowered import kernel_launches

    mesh = generation.gpu_mesh(Mesh(np.array(jax.devices()[:1]), ("data",)), "sm90")
    with generation.assumed("sm90"), jax.sharding.use_abstract_mesh(mesh):
        lowered = jax.jit(launch).trace(*arrays).lower(lowering_platforms=("cuda",))
    ((call, times),) = [each for each in kernel_launches(lowered) if each[0].kind == "mosaic_gpu"]
    return call, times


def _counted(launch, *arrays) -> tuple[float, float]:
    """The model's and the hardware's FLOPs of the one Mosaic launch `launch` lowers for an H100, as its
    custom call states them (`_launch`)."""
    call, times = _launch(launch, *arrays)
    assert call.model_flops is not None and call.flops is not None, call
    return call.model_flops * times, call.flops * times


def _gmm(rows: int, sizes: tuple[int, ...] | None, prologue=None) -> tuple[float, float]:
    """`_counted` of a bf16 `gmm` of `rows` rows at `TILE`, grouped by `sizes` (None: dense), its rows
    stage rewritten by `prologue` where given."""
    return _counted(_product(rows, sizes, prologue), jax.ShapeDtypeStruct((rows, DEPTH), jnp.bfloat16),
                    jax.ShapeDtypeStruct((1 if sizes is None else len(sizes), DEPTH, WIDTH), jnp.bfloat16))


def _product(rows: int, sizes: tuple[int, ...] | None, prologue=None):
    def product(lhs, rhs):
        groups = jnp.asarray([rows] if sizes is None else sizes, jnp.int32)
        return mosaic_gpu.gmm(lhs, rhs, groups, tiles=TILE, transpose_rhs=False, out_dtype=jnp.bfloat16,
                              multiprocessors=132, dense=sizes is None, prologue=prologue)

    return product


def _exponentiated(tile):
    return jnp.exp(tile.astype(jnp.float32)).astype(tile.dtype)


def test_a_dense_products_stated_work_is_its_issuing_shares_products():
    """A dense product of 136 rows, its two tiles' four shares scheduled and three issuing products (the
    last tile's second share starts past the rows, its products skipped by a predicate, `mosaic_gpu._idle`):
    the model's work its rows' alone, and the work its launch states the three shares' products, each of
    its four steps (`mosaic_gpu._gmm_cost`, row 14227), where a statement of every scheduled share
    counted the idle one's; a declared estimate stated the model's work as the hardware's."""
    model, hardware = _gmm(136, None)
    assert model == 2 * 136 * DEPTH * WIDTH
    assert hardware == 3 * 4 * SHARE_STEP


def test_a_dense_products_prologue_runs_on_every_share_it_schedules():
    """The same product's rows stage exponentiated by a prologue: every share of the two tiles, the idle
    one's too, rewrites its share of each step's rows (the prologue runs ahead of the predicate that skips
    its products), so its launch states four shares' exponentials a step where its products are three
    shares' (row 14227: a statement of the issuing shares alone undercounted them)."""
    arrays = (jax.ShapeDtypeStruct((136, DEPTH), jnp.bfloat16),
              jax.ShapeDtypeStruct((1, DEPTH, WIDTH), jnp.bfloat16))
    with generation.assumed("sm90"):
        traced = jax.jit(_product(136, None, _exponentiated)).trace(*arrays)
        estimates = [equation.params["cost_estimate"] for equation in programs.equations(traced.jaxpr.jaxpr)
                     if equation.params.get("cost_estimate") is not None]
    (estimate,) = estimates
    assert estimate.transcendentals == 2 * TILE.sharing * 4 * TILE.share * TILE.block_k


def test_a_grouped_products_stated_work_is_the_most_its_groups_issue():
    """A grouped product of 200 rows in groups of 70, 60 and 70: the model's work its rows' alone, and the
    work its launch states the six shares its groups issue on (the first group's two of the first tile, the
    second's one of each tile, the last's two of the second), the most three groups' 200 rows issue on
    (`mosaic_gpu._gmm_cost`: four shares' rows, and a share more a group past the first, row 14227),
    of its walk's four tiles' eight (`walked_tiles`), where a declared estimate stated the model's work as
    the hardware's and so priced the tiles' padding at nothing."""
    model, hardware = _gmm(200, (70, 60, 70))
    assert model == 2 * 200 * DEPTH * WIDTH
    assert hardware == 6 * 4 * SHARE_STEP


def test_a_dense_kernel_gradients_split_states_its_steps_once():
    """A dense kernel gradient over 256 rows split two ways (`Tiles.splits`): its runs are whole steps from
    its first row (`row_tiles.sliced`), so its walk states the four steps its rows take, the model's work
    and the hardware's alike; a run's group stated as starting within a step counted a fifth."""
    tiles = tiling.Tiles(128, 128, 64, 3, 1, warpgroups=2, family="wgmma", splits=2)

    def gradient(lhs, rhs):
        return mosaic_gpu.tgmm(lhs, rhs, jnp.asarray([256], jnp.int32), tiles=tiles, out_dtype=jnp.float32,
                               multiprocessors=132, dense=True)

    model, hardware = _counted(gradient, jax.ShapeDtypeStruct((256, WIDTH), jnp.bfloat16),
                               jax.ShapeDtypeStruct((256, WIDTH), jnp.bfloat16))
    assert model == hardware == 2 * 256 * WIDTH * WIDTH


def test_a_ragged_kernel_gradient_states_steps_for_its_nonempty_groups_alone():
    """A kernel gradient over 6 rows in 8 groups, one row each but the last two's none: its walk takes a
    step for each nonempty group (each starting within the padded rows' one whole step), so the work its
    launch states is its tile's two shares' six steps; no more groups start than the call has rows, where
    capping them by the padded rows stated eight (train 1517's review F3)."""
    def gradient(lhs, rhs):
        sizes = jnp.asarray([1, 1, 1, 1, 1, 1, 0, 0], jnp.int32)
        return mosaic_gpu.tgmm(lhs, rhs, sizes, tiles=TILE, out_dtype=jnp.float32, multiprocessors=132)

    model, hardware = _counted(gradient, jax.ShapeDtypeStruct((6, WIDTH), jnp.bfloat16),
                               jax.ShapeDtypeStruct((6, WIDTH), jnp.bfloat16))
    assert model == 2 * 6 * WIDTH * WIDTH
    assert hardware == TILE.sharing * 6 * SHARE_STEP


def test_a_ragged_products_model_work_is_its_rows():
    """The ragged kernel gradient's forward, 6 rows in 8 groups, one row each but the last two's none: the
    model's work it declares its six rows', not the rows its walk pads them to (train 1517's review F3)."""
    model, _ = _gmm(6, (1, 1, 1, 1, 1, 1, 0, 0))
    assert model == 2 * 6 * DEPTH * WIDTH


def test_a_grouped_launch_declares_its_stated_work_the_most_its_data_takes():
    """A grouped product's and kernel gradient's launches state the tiles and steps their groups take at most
    (`mosaic_gpu.walked_tiles`: which rows the groups route and where each starts are the data's) and declare
    that statement a bound's, so Dew's FLOP count names their step's utilizations upper bounds (row 14274):
    a grouped call of several groups, and of one group whose sizes need not route every row; a dense call
    states its count exactly and declares none."""
    rows = 384
    lhs = jax.ShapeDtypeStruct((rows, DEPTH), jnp.bfloat16)

    def bounded(launch, *arrays) -> bool:
        return _launch(launch, *arrays)[0].bounded

    for sizes in ((100, 200, 84), (128,)):
        matrices = jax.ShapeDtypeStruct((len(sizes), DEPTH, WIDTH), jnp.bfloat16)
        assert bounded(_product(rows, sizes), lhs, matrices), sizes
    assert not bounded(_product(rows, None), lhs, jax.ShapeDtypeStruct((1, DEPTH, WIDTH), jnp.bfloat16))

    def gradient(sizes, dense=False):
        def launch(lhs, rhs):
            return mosaic_gpu.tgmm(lhs, rhs, jnp.asarray(sizes, jnp.int32), tiles=TILE, out_dtype=jnp.float32,
                                   multiprocessors=132, dense=dense)
        return launch

    cotangent = jax.ShapeDtypeStruct((rows, WIDTH), jnp.bfloat16)
    assert bounded(gradient((100, 200, 84)), lhs, cotangent)
    assert bounded(gradient((128,)), lhs, cotangent)
    assert not bounded(gradient((rows,), dense=True), lhs, cotangent)
