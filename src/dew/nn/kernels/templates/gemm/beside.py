# Copyright 2025 The JAX Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Dew: matrices side by side (`mosaic_gpu.gmm`'s `beside`), and a kernel gradient's cotangents side by
side (`mosaic_tgmm.tgmm`'s): one launch's column tiles over several arrays' columns in order (`Beside`, its
kernel refs `BesideRefs`), each tile stored into its own array's output; what a launch refuses of them
(`refusal`)."""

import dataclasses
import functools
from collections.abc import Callable

from jax.experimental import pallas as pl

from dew.nn.kernels.templates import mosaic, outputs, rings
from dew.nn.kernels.templates.gemm.chained import Partition
from dew.nn.kernels.templates.gemm.pricing import tile_columns
from dew.nn.kernels.templates.gemm.tiling import Tiles


@dataclasses.dataclass(frozen=True)
class Beside(Partition):
    """Dew: matrices side by side (`gmm`'s `rhs` and its `beside`), each of the call's groups, depth and
    orientation and a width of its own (`widths`), whole tiles of `block_n` columns: one launch's column tiles
    over their columns in order, column tile t the matrix `which(t)`'s, its column tile `t - starts[which]`
    (`starts`, each one's first), its accumulators stored into that one's output alone. A launch's static
    configuration, no array of its own: its matrices are the launch's operands, in the kernel its refs
    (`read`, `BesideRefs`)."""

    widths: tuple[int, ...]
    block_n: int
    transpose_rhs: bool

    @classmethod
    def taken(cls, matrices: tuple, tiles: Tiles, family: mosaic.Family, *, transpose_rhs: bool,
              parts: tuple) -> "Beside | None":
        """`matrices` (`rhs` and `gmm`'s `beside`) side by side where there are more than one, refused as
        `refusal` says (a pair's products among them: `gmm`'s pair views read each step's block from the
        column tile's matrix); None for one."""
        if len(matrices) == 1:
            return None
        widths = tuple(matrix.shape[1 if transpose_rhs else 2] for matrix in matrices)
        refused = refusal(tiles, family, widths, parts=parts, pairs=True)
        if refused is not None:
            raise ValueError(refused)
        block_n = tile_columns(tiles, family)
        return cls(cls.started(widths, block_n), widths, block_n, transpose_rhs)

    @classmethod
    def gradients(cls, cotangents: tuple, tiles: Tiles, family: mosaic.Family, *,
                  parts: tuple) -> "Beside | None":
        """Kernel gradients' cotangents side by side (`tgmm`'s `rhs` and its `beside`, each `[rows, width]`,
        their rows and dtype one), refused as `refusal` says (`parts`' table the cotangents', which no view
        of them reads at); None for one. Each one's gradient is an output of its own, one launch walking
        every cotangent's column tiles, each reading the rows as its own launch would, at their own table
        where gathered."""
        if len(cotangents) == 1:
            return None
        first = cotangents[0]
        if any(other.shape[0] != first.shape[0] or other.dtype != first.dtype for other in cotangents[1:]):
            raise ValueError(f"cotangents side by side share the rows and dtype of {first.shape} "
                             f"{first.dtype}")
        widths = tuple(cotangent.shape[1] for cotangent in cotangents)
        refused = refusal(tiles, family, widths, parts=parts)
        if refused is not None:
            raise ValueError(refused)
        block_n = tile_columns(tiles, family)
        return cls(cls.started(widths, block_n), widths, block_n, transpose_rhs=False)

    def stepped(self, gmems: tuple, column_tile, index_map: Callable) -> rings.Among:
        """In a kernel gradient's kernel, a launch's column tile's step view: each cotangent's block at its
        own column tile (`gmems` in order), the one the tile reads chosen as a ring loads it."""
        which = self.which(column_tile)
        return rings.Among(lambda step: which, tuple(
            (gmem.at[:, pl.ds((column_tile - start) * self.block_n, self.block_n)], index_map)
            for gmem, start in zip(gmems, self.starts, strict=True)))

    def placed(self, store: Callable, place: tuple, column_tile, outs: tuple) -> None:
        """A kernel gradient's tile at `place` (`mosaic_tgmm._tgmm_place`, its column its fourth entry) stored
        (`store(out, place)`) into its own cotangent's output of `outs`, at its own columns."""
        which = self.which(column_tile)
        for index, (start, out) in enumerate(zip(self.starts, outs, strict=True)):
            local = (*place[:3], place[3] - start * self.block_n, *place[4:])
            pl.when(which == index)(functools.partial(store, out, local))

    @property
    def width(self) -> int:
        """Their columns together, the launch's."""
        return sum(self.widths)

    def stored(self, finished: Callable, tile: tuple, outputs: tuple) -> None:
        """A column tile's accumulators stored (`finished`) into its own matrix's output (`outputs`), at its
        own columns."""
        which = self.which(tile[2])
        for index, start in enumerate(self.starts):
            local = (*tile[:2], tile[2] - start, *tile[3:])
            pl.when(which == index)(functools.partial(finished, local, o_gmems=(outputs[index],)))

    def read(self, matrix_gmems: tuple, refs: tuple) -> tuple[tuple, tuple]:
        """In the kernel, the launch's matrix streams (`matrix_gmems`), the first reading each column tile's
        own matrix (`BesideRefs`: the first's ref and the others', the next of `refs`), and the refs past
        them."""
        others, refs = refs[:len(self.starts) - 1], refs[len(self.starts) - 1:]
        return (BesideRefs(self, (matrix_gmems[0], *others)), *matrix_gmems[1:]), refs

    def declared(self, lhs, matrices: tuple, dtype, m: int) -> tuple:
        """Each of `matrices`' output, `[rows, its width]` in `dtype`, its rows `lhs`'s sized by the
        launch."""
        rows = outputs.axis(lhs, 0).sized(m)
        return tuple(outputs.output(dtype, rows, outputs.axis(matrix, 1 if self.transpose_rhs else 2))
                     for matrix in matrices)


@dataclasses.dataclass(frozen=True)
class BesideRefs:
    """Dew: matrices side by side (`beside`) in a kernel, `gmems` their refs in order: a step's block read
    from the tile's matrix (`columns`)."""

    beside: Beside
    gmems: tuple

    def columns(self, group_matrix, column_tile, index_map: Callable) -> rings.Among:
        """A group's view at a launch's column tile: each matrix's at its own column tile, its step's block at
        `index_map`'s indices, the one the tile reads (at every step) chosen as a ring loads it
        (`rings.Among`)."""
        beside = self.beside
        which = beside.which(column_tile)
        return rings.Among(lambda step: which, tuple(
            (matrix_columns(gmem.at[group_matrix], column_tile - start, block_n=beside.block_n,
                             transpose_rhs=beside.transpose_rhs), index_map)
            for gmem, start in zip(self.gmems, beside.starts, strict=True)))


def stored(finished: Callable, tile: tuple, out: tuple, beside: Beside | None) -> None:
    """Dew: a tile's accumulators stored (`finished`) into `out`, or where its columns are matrices side by
    side, into its own matrix's output (`Beside.stored`)."""
    if beside is None:
        finished(tile, o_gmems=out)
    else:
        beside.stored(finished, tile, out)


def refusal(tiles: Tiles, family: mosaic.Family, widths: tuple[int, ...], *,
            parts: tuple, pairs: bool = False) -> str | None:
    """Dew: why a launch at `tiles` on `family` cannot run matrices of `widths` side by side (`Beside`), None
    where it can: one would read or store a column tile as more than its own matrix's with hooks, a pair,
    scales, tables, transposed or packed rows or a swapped launch (`parts`, None where the call has none), a
    depth split, on a family whose products span a pair where the launch's views take no pair's block among
    them (`pairs`: `gmm`'s do, each CTA's half of a pair's column tile within the one matrix the whole tile
    lies in; `tgmm`'s do not), or one whose transport selects no step's source among arrays
    (`Transport.selects_sources`: cp.async's pipeline takes each stream's one array, `mosaic_sm80`); and each
    width one column at least (a matrix of no columns is no column tile of the launch, its products apart),
    a width no whole column tiles (a hyper-connection's inject, four columns) padded to them by the launch
    (`grouped_mosaic._beside_widths`), its own tiles alone. Exact sums are a tile's accumulation alone,
    whichever matrix it reads, so they are taken. The launch's refusal (`gmm`, `tgmm`) and the router's
    eligibility read it alike."""
    if any(part is not None for part in parts):
        return ("matrices side by side take no hooks, pair, scales, tables, transposed or packed rows, "
                "swapped launch")
    if tiles.splits > 1 or (family.pairs_product and not pairs) or not family.selects_sources:
        return "matrices side by side take no depth split, a kernel gradient's pair or a pipeline's walk"
    if not all(widths):
        return f"matrices side by side are one column each at least: {widths}"
    return None


def matrix_columns(gmem, column_tile, *, block_n: int, transpose_rhs: bool):
    """Dew: a group's matrix at a column tile: its rows (`transpose_rhs`'s `[width, depth]`) or columns."""
    columns = pl.ds(column_tile * block_n, block_n)
    return gmem.at[columns] if transpose_rhs else gmem.at[:, columns]


def rhs_index(transpose_rhs: bool):
    """A pipeline step's block of the matrix's column tile: its depth block `step`."""
    return (lambda step: (0, step)) if transpose_rhs else (lambda step: (step, 0))
