"""How a token objective runs its model's vocabulary head: one policy every objective that scores
tokens through a head takes, and the fit ladder moves.

A head keeps its whole logits for the backward pass (`head_tile` None; a bf16 head's as bf16), saving
their recomputation for their memory (faster on an A100's Qwen3-0.6B step, slower on an RTX 4080's under
XLA's Triton GEMM fusions, `chunked.chunked_cross_entropy`), or computes them a tile at a time
(`head_tile`), whose temporaries stay one tile in size whatever the vocabulary. A tiled head scored for a
summed loss may take its gradient in the forward (`head_fused`, `chunked.fused_head_loss`), faster than
the tiled backward but holding a chunk of the whole vocabulary's logits beside it. The trainer's fit ladder
moves a step from the whole logits to the fused tile to the tiled backward before it recomputes
more (`dew.training.memory.recompute_more`), reading the head the objective reports
(`Objective.program_key`), and a resumed run climbs to the rung it recorded.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import ClassVar, Literal

import jax
import jax.numpy as jnp
from flax import linen as nn

from dew.batch import Variables
from dew.nn.protocols import AffineHead, LogitsWidth, OutputTable, StatesVocabulary, head_table, logits_width
from dew.objectives.base import Effects, Loss, Objective, ProgramModule
from dew.objectives.lm.chunked import (
    Terms,
    chunked_cross_entropy,
    chunked_tile,
    cotangent_operand_bytes,
    fused_tokens,
    head_cross_entropy,
    reads_states,
    taken_product,
    tile_columns,
)


class HeadedObjective(Objective[Loss, Effects]):
    """An objective that scores tokens through its model's vocabulary head, by the one head policy
    (this module's): the head's backward tile (`head_tile`), whether a summed loss takes a tiled
    head's gradient in its forward (`head_fused`), the vocabulary slices a tiled head scores in
    (`head_chunks`), and the fit ladder's moves of them (`tile_head`, `unfuse_head`,
    `restore_head`), which the step's program reports (`program_key`)."""

    keeps_whole_logits: ClassVar[bool] = True
    """Whether the head's default (`head_tile` None) keeps the whole fp32 logits for the backward pass.

    A plain step does, and the trainer's fit ladder tiles it when the step does not fit
    (`recompute_more`). An objective whose devices also hold rollouts or a frozen reference, as
    GRPO's and DPO's do, keeps the tiled head as its default, so the loss's temporaries stay one
    tile in size whatever the vocabulary.
    """

    head_chunks: int
    head_tile: tuple[int, int] | None

    executed: ClassVar[tuple[str, ...]] = ("head_chunks", "head_tile", "head_fused")

    untraced: ClassVar[Mapping[str, str]] = {
        "_head_matrix": "the model its head's last trace read and whether it found its output table one "
                        "matrix (`_read_head`), whose fusing the key holds as its programs run it "
                        "(`program_key`'s `head_fused`)",
        "_head_product": "the product its head's last trace took (`traced`), which the trace's own "
                         "dtypes and the head's precision decide"}

    head_fused: bool = True
    """Whether a tiled head scored for its weighted sums takes their gradient in its forward
    (`fused_head`), where the objective's loss fuses one (`fuses_head`): the fit ladder turns it
    off where the fused chunk does not fit (`unfuse_head`), and tiling the head turns it on."""

    def use_head(self, head_chunks: int, head_tile: tuple[int, int] | Literal['whole', 'tiled'] | None
                 ) -> None:
        """Set the head's policy from an objective's arguments: `head_tile` None the class's
        default (`keeps_whole_logits`), 'whole' and 'tiled' naming the choice, or a tile."""
        self.head_chunks = head_chunks
        self.head_tile = _head_tile(head_tile, self.keeps_whole_logits)
        # The model a trace last read the head of and whether that head was one matrix
        # (`chunked.head_table`): past a nonlinear head transform, beside an adapter's factors or in place
        # of a frozen FP8 kernel no matrix is, and no head is fused. A model no trace read, one set in
        # another's place among them, is taken to have one. Rebound, never changed in place, so an
        # objective's copy (`substituted`) shares none of its readings (row 11741); a module is its
        # configuration alone, holding no parameters.
        self._head_matrix: tuple[nn.Module, bool] | None = None
        # The product its head's tiles took where a trace last scored them (`chunked.taken_product`), which a
        # fit search prices a tile's cotangent by (`tiled_logits`); None before any.
        self._head_product: jax.lax.PrecisionLike | None = None

    def fuses_head(self) -> bool:
        """Whether this objective's training loss takes a tiled head's gradient in its forward
        (`fused_head`); one whose loss reads per-token terms alone fuses none."""
        return False

    def head_terms(self, model, params, read, targets, **options) -> Terms:
        """The per-token terms of `targets` from `read`, what `model`'s `final_read` gave, through
        its head under this policy (`chunked.chunked_cross_entropy` where one matrix is its head, the
        product it takes kept, `traced`; else `head_cross_entropy`'s exact logits); `options` are its own."""
        table = head_table(model, params) if reads_states(model) else None
        if table is None:
            return head_cross_entropy(model, params, read, targets, self.head_chunks, tile=self.head_tile,
                                      **options)
        self.traced(table, read)
        return chunked_cross_entropy(read, table, targets, self.head_chunks, tile=self.head_tile, **options)

    def traced(self, table: OutputTable, hidden) -> None:
        """Keep the product `table` takes the states `hidden` at as this trace scores them
        (`chunked.taken_product`), what a fit search prices its tiles' cotangent by (`head_product`)."""
        self._head_product = taken_product(table, hidden)

    @property
    def head_product(self) -> jax.lax.PrecisionLike | None:
        """The product its head took where a trace last scored it (`traced`), None before any."""
        return self._head_product

    def fused_head(self, params) -> OutputTable | None:
        """Its model's head as the one matrix a summed loss takes its gradient through in the forward
        (`chunked.fused_head_loss`), None where it keeps the whole logits, is not fused or is no
        matrix (`_read_head`)."""
        if self.head_tile is None or not reads_states(self.model):
            return None
        head = self._read_head(params)
        return head if self.head_fused else None

    def output_table(self, variables: Variables) -> OutputTable | None:
        """Its model's head over `variables` as one matrix (`_read_head`), where its prediction's final
        states read one (`predicts_by_head`)."""
        if not (self.predicts_by_head and reads_states(self.model)):
            return None
        return self._read_head(variables)

    def _read_head(self, params) -> OutputTable | None:
        """Its model's head over `params` as one matrix (`head_table`), None where no matrix alone is: past
        a nonlinear head transform, beside an adapter's factors, in place of a frozen FP8 kernel. What a
        trace finds of the head is kept, which `head_program` reads (row 11677: two readers recorded it
        apart)."""
        head = head_table(self.model, params)
        self._head_matrix = (self.model, head is not None)
        return head

    def head_program(self, model: nn.Module) -> ProgramModule:
        """`model` as a trained module of the step's program with this objective's head: the tile its
        backward takes, where the model holds its head as one matrix (none where it keeps its whole
        logits, a head no matrix alone is, `chunked.head_cross_entropy`), and fused where the loss fuses
        it."""
        known = self._head_matrix
        matrix = (reads_states(model) and isinstance(model, AffineHead)
                  and (known is None or known[0] is not model or known[1]))
        tile = self.head_tile if matrix else None
        fused = self.fuses_head() and self.head_fused and tile is not None
        return ProgramModule(model, tile, trained=True, head_fused=fused)

    def program_key(self) -> tuple[ProgramModule, ...]:
        return (self.head_program(self.model),)

    def substitute(self, modules: Sequence[nn.Module]) -> None:
        # A module put in the model's place for a rung (`recompute_more`) holds the head the model held.
        before, read = self.model, self._head_matrix
        super().substitute(modules)
        if read is not None and read[0] is before:
            self._head_matrix = (self.model, read[1])

    def tiled_logits(self, whole: tuple[int, int], tile: tuple[int, int], fused: bool, itemsize: int, *,
                     product: jax.lax.PrecisionLike | None) -> int | None:
        """The bytes of logits, `itemsize` bytes each as the whole head's were (a tile's at least float32's),
        the head tiled at `tile`, `fused` or not, holds at once on a device whose whole head held logits of
        shape `whole` (`[tokens, columns]`), by the rules its route takes: a fused head scores a chunk of its
        tokens over every column it scores, the table gathered whole however the whole head's columns were
        split (`fused_tokens`); an unfused head a tile of tokens by its columns' width (`tile_columns`, over
        `head_chunks`); each with the parts its backward takes the cotangent in by `product`, the one its
        head's trace took (`head_product`). The columns a head scores are its logits' width where it scores
        fewer than its table's rows (`LogitsWidth`: Inkling 2's 200058 of 201024), else its vocabulary
        (`StatesVocabulary`). None where no trace took a product (no quote read off what the head stores),
        and for a fused head where the model states neither, or where the whole head's columns were a split
        of them: the whole route gathers its
        vocabulary group's tokens, where the fused route gathers the table and scores the device's own tokens
        alone. What a fit search prices a head's move from its whole logits by
        (`dew.training.planning.priced`; train 1406)."""
        if product is None:
            return None
        tokens, columns = whole
        # A tile forms its logits at least in float32 (`_tile_logits`' product), whatever the whole head
        # held (a single GPU's bf16 logits), a wider type its own.
        logits = jnp.dtype(jnp.float64 if itemsize > 4 else jnp.float32)
        width = logits.itemsize
        # Where its backward takes the cotangent in parts, the forms it holds them in (`cotangent_operand_
        # bytes`): an unfused tile's beside its logits, a fused chunk's in their place, which it forms its
        # cotangent from within one fusion (#5015: 16 and 12 bytes a logit at each route's peak).
        operand = cotangent_operand_bytes(product, logits)
        if not fused:
            return ((width + operand) * min(tile[0], tokens)
                    * tile_columns(columns, self.head_chunks, tile[1]))
        if not isinstance(self.model, LogitsWidth | StatesVocabulary) or logits_width(self.model) != columns:
            return None
        return (operand or width) * fused_tokens(tokens, columns, tile) * columns

    def tile_head(self, tile: tuple[int, int] | None = None) -> str | None:
        """Move a head that keeps its whole logits to `tile`, and report what it moved to.

        `tile` defaults to the generation's tile (`chunked.chunked_tile`).
        """
        if self.head_tile is not None:
            return None
        self.head_tile = chunked_tile() if tile is None else tile
        self.head_fused = True
        return f"the head tiled {self.head_tile}"

    def unfuse_head(self) -> str | None:
        """Move a tiled head to take its gradient in the backward, and report the move; None where
        the step's program does not change, a head no step fuses. A tiled head is unfused either
        way, so a decoder traced later does not fuse a head its rung unfused."""
        moved = any(module.head_fused for module in self.program_key())
        if self.head_tile is not None:
            self.head_fused = False
        return f"the head tiled {self.head_tile}, its gradient taken in the backward" if moved else None

    def restore_head(self, tile: tuple[int, int] | None, *, fused: bool) -> None:
        # A head that keeps its whole logits fuses nothing (`head_program`, `fused_head`): its fusion is the
        # tiling's default (`tile_head`), so a rung put back from a step's program (`head_fused_of`, which
        # reads False there) keys the trace as the objective first stood (row 6022's refit, traced again).
        self.head_tile = tile
        self.head_fused = fused or tile is None


def _head_tile(tile, keeps_whole_logits: bool) -> tuple[int, int] | None:
    """The head's tile: None keeps the whole logits; 'whole' and 'tiled' name
    the choice; None on an objective that does not keep them by default is
    the generation's tile (`chunked_tile`). A config's pair is a list, and
    the tile is a static argument, so it becomes a tuple."""
    if tile == 'whole' or (tile is None and keeps_whole_logits):
        return None
    if tile is None or tile == 'tiled':
        return chunked_tile()
    return (int(tile[0]), int(tile[1]))
