"""A persistent tile walking a walk's whole plan (`mosaic.Walk.persisted`, row 14188): its segments, its
prologue, its once streams held a tile's own at its turn, its sums read once after its last step, on each way
a family holds a once stream, under the interpreters (Mosaic GPU's, a TPU core's on the host's CPU). The
shared walks and operands are the toolkit's tests' (`test_mosaic_toolkit`)."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import on_the_host
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from test_mosaic_toolkit import (
    ONCE_BUNDLES,
    PERSISTED_DEPTH,
    PERSISTED_STEPS,
    PERSISTED_TILES,
    _adding_loaded,
    _multiplying,
    _once_bundle,
    _persisted_operands,
    _persisted_products,
)

from dew.nn.kernels import generation
from dew.nn.kernels.templates import mosaic, mosaic_tpu, persistent


def _persisted_walks(x, w, *, family, interpret, prologue=False):
    """`PERSISTED_TILES` persistent tiles of one plan (`Family.persist`, `Walk.persisted`; row 14188), the
    middle inactive: tile `t`'s left operand `x`'s row block `t`, a once stream its schedule gives the tile
    (`Scheduled.once`), its walk of `w`'s `PERSISTED_STEPS` ringed blocks in three segments, the first step's
    product once, an empty segment, the rest's twice, its sums read out into the tile's rows after its last
    step (`Walk.read`). `prologue`, each tile's prologue reads `w`'s first row from global memory, each step
    adding it to the carry, which the read adds to every row."""
    rows, columns = family.rows, w.shape[1]
    family = family.specialized(rows, columns)
    shape = (rows, columns)

    # A TPU core's program writes an output in HBM by a copy from VMEM, a GPU's in place.
    staging = [pltpu.VMEM(shape, jnp.float32)] if isinstance(family, mosaic_tpu.VmemRings) else []

    def body(x_gmem, w_gmem, o_gmem):
        def scope(*staged, streams):
            views = {'w': (w_gmem, lambda j: (j, 0))}

            def once(tile):
                return {'x': (x_gmem, lambda j: (tile, 0))}

            def read(tile, carry, sums):
                out = staged[0] if staged else o_gmem.at[pl.ds(tile * rows, rows)]
                for first, (value,) in family.chunks(sums):
                    if prologue:
                        value = value + carry[None, first:first + value.shape[1]]
                    out[:, pl.ds(first, value.shape[1])] = value
                if staged:
                    pltpu.sync_copy(out, o_gmem.at[pl.ds(tile * rows, rows)])

            once_step = _multiplying(family, 'x', 'w', interpret)

            def twice(index, slots, carry, accumulators):
                carry, accumulators = once_step(index, slots, carry, accumulators)
                return once_step(index, slots, carry, accumulators)

            def stepped(step):
                return _adding_loaded(step) if prologue else step

            def schedule(index):
                tile = index[0]
                return persistent.Scheduled(tile != 1, PERSISTED_STEPS, views, tile, once(tile))

            def issue(wg, tile, walk, *, active):
                del wg
                if active:
                    mosaic.Walk(views, stepped(once_step), steps=PERSISTED_STEPS, once=once(tile),
                                segments=((stepped(once_step), 0, 1), (stepped(twice), 1, 1),
                                          (stepped(twice), 1, PERSISTED_STEPS)),
                                sums=(shape,), read=functools.partial(read, tile),
                                carry=jnp.zeros((columns,), jnp.float32) if prologue else (),
                                prologue=(lambda: w_gmem[0]) if prologue else None).persisted(walk)
                return ()

            family.persist(streams["walked"], (PERSISTED_TILES,), schedule, issue, lambda *_, **__: None,
                           consumers=1, axis="programs", outputs=(), interpret=interpret,
                           accumulators=(shape,), once=streams["once"])

        ringed, held = {'w': ((PERSISTED_DEPTH, columns), w.dtype)}, {'x': ((rows, PERSISTED_DEPTH), x.dtype)}
        family.scoped(scope, *staging, streams={"walked": family.streams(ringed, 2, 1),
                                                "once": family.streams(held, 1, 1)})

    out = jax.ShapeDtypeStruct((PERSISTED_TILES * rows, columns), jnp.float32)
    return family.kernel(body, out_type=out, grid=(1,), grid_names=("programs",), consumers=1,
                         interpret=interpret, name="persisted_walks")(x, w)


@pytest.mark.parametrize("bundle", ONCE_BUNDLES)
def test_a_persistent_tile_walks_a_plans_segments_once_streams_and_read(bundle):
    """Interpreted: persistent tiles walking a plan as a plain walk does (`Walk.persisted`; row 14188), on
    each way a family holds a once stream (a producer's ring, a loading consumer's, a TPU core's folding):
    each active tile's once block its own (`Scheduled.once`), loaded once at its turn through a one-deep ring
    the two active tiles take in turn; its segments' steps, the first's product once and the rest's twice,
    an empty segment between; its sums read out once after its last step into its rows. Each active tile's
    rows are its block times `w`'s first step block plus twice the second, exactly in fp32; the inactive
    middle tile reads nothing. On the host's CPU (`on_the_host`)."""
    family, target, interpret = _once_bundle(bundle)
    x, w = _persisted_operands(family.rows)
    rows = family.rows
    with generation.assumed(target), on_the_host():
        got = np.asarray(_persisted_walks(x, w, family=family, interpret=interpret))
    blocks = np.asarray(w, np.float32).reshape(PERSISTED_STEPS, PERSISTED_DEPTH, -1)
    weighted = blocks[0] + 2 * blocks[1:].sum(axis=0)
    for tile in (0, 2):
        np.testing.assert_array_equal(got[tile * rows:(tile + 1) * rows],
                                      np.asarray(x, np.float32)[tile * rows:(tile + 1) * rows,
                                                                :PERSISTED_DEPTH] @ weighted)


@pytest.mark.parametrize("bundle", ONCE_BUNDLES[:2])
def test_a_persistent_tiles_prologue_value_reaches_every_step_beside_its_once_stream(bundle):
    """Interpreted: the persistent plan with a prologue (`Walk.prologue`) on a GPU's two ways of holding a
    once stream: each active tile's prologue reads `w`'s first row from global memory before the tile waits
    on its once streams, each of its steps adding it to the carry its read adds to every row, so each active
    tile's rows are its segments' sums plus `PERSISTED_STEPS` times that row, exactly in fp32 (row 14188)."""
    family, target, interpret = _once_bundle(bundle)
    x, w = _persisted_operands(family.rows)
    rows = family.rows
    with generation.assumed(target):
        got = np.asarray(_persisted_walks(x, w, family=family, interpret=interpret, prologue=True))
    blocks = np.asarray(w, np.float32).reshape(PERSISTED_STEPS, PERSISTED_DEPTH, -1)
    weighted = blocks[0] + 2 * blocks[1:].sum(axis=0)
    for tile in (0, 2):
        expected = np.asarray(x, np.float32)[tile * rows:(tile + 1) * rows, :PERSISTED_DEPTH] @ weighted
        np.testing.assert_array_equal(got[tile * rows:(tile + 1) * rows],
                                      expected + PERSISTED_STEPS * np.asarray(w, np.float32)[0])


@pytest.mark.parametrize("bundle", ["wgmma", "fed"])
def test_a_persistent_tiles_segments_skipping_a_stated_step_are_refused(bundle):
    """A ring family's persistent tile (a producer's rings, a loading consumer's) whose segments skip one of
    the steps its schedule states (two, a literal; its segments the first alone) is refused as it is traced
    (`persistent.segmented`): the step no segment takes leaves its load unreleased and the next tile's waits
    on it forever. Train 1530's review F2: its count masked by the tile's activity first, the check read a
    value it could not, and the walk traced."""
    from dew.nn.kernels.templates import mosaic_sm90

    family = {"wgmma": mosaic_sm90.WGMMA, "fed": mosaic_sm90.FED}[bundle]
    x, w = (jax.ShapeDtypeStruct(each.shape, each.dtype) for each in _persisted_operands(family.rows))
    skipping = functools.partial(_persisted_products, family=family, interpret=False,
                                 segments=lambda step: ((step, 0, 1),))
    with generation.assumed("sm90"), pytest.raises(ValueError, match="segments take its 2 steps"):
        jax.make_jaxpr(skipping)(x, w)
