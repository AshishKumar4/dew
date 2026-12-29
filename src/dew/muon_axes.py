"""Muon's reading of a parameter's declared logical axes (`dew.optim.muon_partition`): the axes that
stack whole matrices, make one side of a matrix together or address a discrete index, the two sides
a declaration names (`matrix_sides`), and a layer's dimension numbers on a leaf stacking layers
(`stacked_numbers`)."""

from __future__ import annotations

from collections.abc import Sequence

import optax

from dew.mesh import LOOP_ROWS, LogicalAxes

# Attention stores its projections either as one matrix over the flattened
# head space or as a dimension per head. The head dimensions count as one
# side of the matrix, so both layouts get the same orthogonalized update.
HEAD_AXES = frozenset({'heads', 'head_dim', 'kv'})

# An expert dimension stacks whole matrices, one per expert, so it is a batch
# axis, as a block-diagonal kernel's group dimension is ('groups', DeepSeek
# V4's grouped output projection). Each names neither side, and optax
# orthogonalizes each expert or group on its own (optax/contrib/_muon.py:56-74).
# No rule shards 'groups', so a group stack stays whole on every device.
# A loop's tables a knot or row each ('loop_rows': its transition's and write
# control's) stack whole matrices too, and their vectors stay vectors
# (`TABLE_AXES`), stepped undecayed by AdamW.
TABLE_AXES = frozenset({LOOP_ROWS})
BATCH_AXES = frozenset({'exp', 'groups', LOOP_ROWS})

# A parameter that maps into or out of a discrete index is a lookup, so AdamW
# keeps the embeddings, the head and the router
# (docs/research/frontier-training.md:257). An expert dimension is one of
# these when it is the output, counting the experts a router scores, and a
# batch axis when it leads, stacking one matrix per expert.
SELECTION_AXES = frozenset({'vocab', 'output'})


def matrix_sides(axes: LogicalAxes) -> tuple[tuple[int, ...], tuple[int, ...]] | None:
    """Split a declared parameter's axes into a contracted and an output side, None where they are
    not two.

    A dimension continues the side before it when the declaration leaves it
    unnamed, as the spatial dimensions of a patch embedding are. It also
    continues that side when it and its predecessor are both head
    dimensions. What is left has to be two sides, one contracted and one
    output, as MaxText's per-name table produces for its own trees (maxtext utils/muon_utils.py:100-175).
    """
    sides: list[list[int]] = []
    for dimension, name in enumerate(axes):
        if name in BATCH_AXES:
            continue
        previous = axes[dimension - 1] if dimension else None
        continues = bool(sides) and (
            name is None or (name in HEAD_AXES and previous in HEAD_AXES))
        if continues:
            sides[-1].append(dimension)
        else:
            sides.append([dimension])
    if len(sides) != 2:
        return None
    return tuple(sides[0]), tuple(sides[1])


def stacked_numbers(numbers: optax.contrib.MuonDimensionNumbers,
                    stacked: int) -> optax.contrib.MuonDimensionNumbers:
    """`numbers` of a layer's leaf on a leaf that stacks layers over its `stacked` leading dimensions,
    which Muon reads as batch axes and orthogonalizes each matrix of on its own."""
    def moved(axes):
        return tuple(axis + stacked for axis in axes) if isinstance(axes, Sequence) else axes + stacked
    return optax.contrib.MuonDimensionNumbers(moved(numbers.reduction_axis), moved(numbers.output_axis))
