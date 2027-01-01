"""A weight Qwix's post-training quantization stores quantized (`Annotated`), as the network's layers read
it beside their float and packed weights: a served Linear's kernel, a served expert bank
(`dew.nn.expert_rules.served_bank`), and the logical axes of each leaf of an expert bank however it is held
(`expert_leaf_axes`). `dew.quantization` stores them; the layers that read them import nothing above the
network's own layer to know them."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Protocol, runtime_checkable

import jax
import numpy as np

from dew.nn.kernels.formats import PACKED_BANKS

if TYPE_CHECKING:
    from qwix import QArray
    from qwix._src.core.qarray import HowToQuantize

    from dew.nn.kernels.formats import PackedBank


@runtime_checkable
class Annotated(Protocol):
    """A serving tree's quantized kernel as Qwix's post-training quantization annotates it: the QArray
    (`array`) with the recipe it was quantized by (`how`), a dataclass of those fields."""

    array: QArray
    how: HowToQuantize


def expert_leaf_axes(
    matrix: jax.Array | PackedBank | Annotated, axes: Sequence[str | None],
) -> list[tuple[str | None, ...]]:
    """The logical axes of each leaf of an expert bank's `matrix` (`dew.nn.dense.packed_matrix`), its own
    `[experts, in, out]` being `axes`: one leaf, the matrix; a packed bank's as its format lays them out
    (`formats.PACKED_BANKS`' `leaf_axes`); a served one's (stored quantized, `expert_rules.served_bank`, row
    21493) its codes the matrix's, and each scale's dimension the matrix's where it holds more than one entry
    along it (a column's, an expert's, a tile's), none where one."""
    if isinstance(matrix, PACKED_BANKS):
        return list(matrix.leaf_axes(axes).values())
    if isinstance(matrix, Annotated):
        _, *scales = jax.tree.leaves(matrix.array)
        return [tuple(axes), *(tuple(name if extent != 1 else None for name, extent in zip(
            axes, np.shape(scale), strict=True)) for scale in scales)]
    return [tuple(axes)]
