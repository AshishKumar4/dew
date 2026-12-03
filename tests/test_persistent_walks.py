"""A persistent tile walking a walk's whole plan (`mosaic.Walk.persisted`, row 14188): its segments, its
prologue, its once streams held a tile's own at its turn, its sums read once after its last step, on each way
a family holds a once stream, under the interpreters (Mosaic GPU's, a TPU core's on the host's CPU). The
shared walks and operands are the toolkit's tests' (`test_mosaic_toolkit`)."""

import functools

import jax
import pytest
from test_mosaic_toolkit import _persisted_operands, _persisted_products

from dew.nn.kernels import generation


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
                                 segments=lambda step, wg: ((step, 0, 1),))
    with generation.assumed("sm90"), pytest.raises(ValueError):
        jax.make_jaxpr(skipping)(x, w)
