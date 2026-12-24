"""The template's grouped products of scaled formats (`grouped_mosaic.MosaicGmm`'s and `MosaicTgmm`'s
specializations): a product whose rows' and matrix's scales its walk applies a step at a time
(`MosaicStepScaledGmm`, `MosaicStepScaledTgmm`: DeepSeek-V3's blockwise FP8) or a block at a time
(`MosaicMxGmm`: MXFP8)."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import TYPE_CHECKING, ClassVar

import jax
import jax.numpy as jnp

from . import generation, targets
from .grouped_mosaic import MosaicGmm, _beside, _Mosaic
from .grouped_mosaic_tgmm import MosaicTgmm
from .templates.gemm import tiling
from .templates.gemm.hooks import NO_HOOKS, Hooks
from .templates.product import SCALE_DEPTH

if TYPE_CHECKING:

    from .templates import mosaic


@dataclasses.dataclass(frozen=True)
class _ScaledGmm(MosaicGmm):
    """`MosaicGmm` of a product whose rows' and matrix's scales its binding takes as one operand (`scales`),
    reaching the mainloop as the keyword of `mosaic_gpu.gmm`'s its subclass names (`SCALES`)."""

    HANDED_EPILOGUE: ClassVar[bool] = False  # its launch is emitted as selected, no handoff

    SCALES: ClassVar[str]

    def _swapped(self, ba, target):
        # Its scales are its rows' and columns': no swapped orientation reads them.
        del ba, target

    def _fwd(self, tokens: jax.Array, kernel: jax.Array, sizes: jax.Array, prologue_operands: tuple = (),
             epilogue_operands: tuple = (), paired: jax.Array | None = None, first: jax.Array | None = None,
             gather: jax.Array | None = None, scatter: jax.Array | None = None,
             joined: jax.Array | None = None, beside: tuple = (), chained: tuple = (), *, out_dtype: str,
             trans_rhs: bool, interpret: bool, hooks: Hooks = NO_HOOKS, exact_sums: bool = False,
             dense: bool = False, scales: tuple = (),
             config: tiling.Tiles,
             return_residuals: bool = False):
        del return_residuals, chained
        return self._forward(tokens, kernel, sizes, prologue_operands, epilogue_operands, paired, first,
                             gather, scatter, joined, out_dtype=out_dtype, trans_rhs=trans_rhs,
                             interpret=interpret, hooks=hooks, exact_sums=exact_sums, dense=dense,
                             config=config, formats={self.SCALES: tuple(scales)})


class _ScaleLoaded(_Mosaic):
    """A step-scaled launch's plan of its epilogue's scale loads where it scales each window
    (`step_scales.windowed`: a tcgen05 launch's, whose persist promotes each window, row 17541): planned
    once (`_scale_loads`), staged by its allocations (`_allocated`) and stated to its launch (`_stated`), its
    walks no balanced tail (an epilogue scaling its windows walks each tile's steps from its first)."""

    _allocated: Callable  # its template's allocations at a scale-load plan (`MosaicGmm`'s, `MosaicTgmm`'s)

    def _registers(self, ba, config: tiling.Tiles, *, merging: bool, target) -> int | None:
        # Each step holds column scales in its accumulator's layout.
        ordinary = super()._registers(ba, config, merging=merging, target=target)
        family = self.launch_family(ba, config, target)
        return _beside(ordinary, family.column_registers(config.block_n, jnp.float32))

    def candidate(self, ba, config: tiling.Tiles, target) -> bool:
        # A forward column tile must fit within one weight scale block.
        whole = self.STAGED_ROWS or (not config.swapped and SCALE_DEPTH % config.block_n == 0)
        return whole and config.splits == 1 and super().candidate(ba, config, target)

    def _allocations(self, ba, config: tiling.Tiles, family: mosaic.Family):
        return self._allocated(ba, config, family, self._scale_loads(ba, config, family))

    def _scale_loads(self, ba, config: tiling.Tiles, family: mosaic.Family):
        """Its epilogue's scale loads where it scales each window: the latency's plan over its steps
        (`step_scales.loads_of`), its windows past one a load held where the program's block leaves room
        beside every allocation its planner counts at one a load (`step_scales.within`, `_scope`: its ring at
        `config`'s depth, its epilogue's scratch), none taking a stage of the ring; the one plan its
        allocations and its emission read (`_stated`)."""
        from .templates import resources
        from .templates.gemm import pricing, step_scales

        if not step_scales.windowed(family):
            return None
        target = generation.gpu_target()
        depth = ba.arguments['tokens'].shape[0 if self.STAGED_ROWS else 1]
        planned = step_scales.loads_of(config, family, -(-depth // SCALE_DEPTH), target)
        if planned.windows == 1:
            return planned
        one = dataclasses.replace(planned, windows=1)
        scope = self._scope(ba, config, family, self._steps(ba, config, family, tailed=False), target,
                            allocated=lambda ba, tile, family: self._allocated(ba, tile, family, one))
        spare = (resources.program_shared(targets.shared_budget(target), config.programs)
                 - resources.shared_bytes(family, scope(config.stages)))
        return step_scales.within(planned, spare, config, pricing.tile_columns(config, family))

    def _tail_plan(self, ba, ran, config: tiling.Tiles, target):
        from .templates.gemm import pricing, step_scales

        family = pricing.family_of(config, self._operand_dtype(ran), target)
        return None if step_scales.windowed(family) else super()._tail_plan(ba, ran, config, target)


@dataclasses.dataclass(frozen=True)
class MosaicStepScaledGmm(_ScaleLoaded, _ScaledGmm):
    """`MosaicGmm` of a blockwise-scaled FP8 product (`gemm.blockwise_fp8_product`, row 4518), planned on the
    call it is: each exactly summed `SCALE_DEPTH`-deep step's partial times its rows' and
    columns' scales before its add (`mosaic_gpu.gmm`'s `step_scales`), its rows' scales streamed beside its
    ring (`gmm_allocations`' `step_scaled`), or on tcgen05 each window's scaled as its epilogue promotes it
    (`step_scales.persisted`, row 17541), a column tile within one weight block's columns, and no split,
    swap, prologue or pair (an epilogue reads its sums)."""

    STEPS: ClassVar[tuple[int, ...] | None] = (SCALE_DEPTH,)
    STEP_SCALED: ClassVar[bool] = True
    SCALES: ClassVar[str] = 'step_scales'

    def _fp8(self, ba, dtype, family: mosaic.Family) -> bool:
        # An epilogue reads its exact sums as any product's (a next product's rows quantized there, row 8547):
        # no prologue, its rows FP8 codes no hook forms.
        hooks = ba.arguments['hooks']
        return (jnp.dtype(dtype) in family.fp8_formats and self.FP8 and hooks.prologue is None
                and ba.arguments.get('paired') is None and bool(ba.arguments.get('exact_sums')))


@dataclasses.dataclass(frozen=True)
class MosaicMxGmm(_ScaledGmm):
    """`MosaicGmm` of a block-scaled product (`gemm.mxfp8_product`, `gemm.nvfp4_block_product`, row 4519),
    planned on the call it is: FP8 or E2M1 rows times a K-major matrix of theirs, each block of each scaled
    by its scale in the products (`product.block_format`)
    (`mosaic_gpu.gmm`'s `mx_scales`, `mosaic.Issuer.scaled_products`), its block scales streamed beside its
    rings (`gmm_allocations`' `block_scaled`) on a family whose products take them (tcgen05's, one CTA's or
    a pair's, `mosaic_sm100.PairedScaleRing`), its tiles whole 128s of rows, of the columns its accumulators
    hold (`pricing.tile_columns`) and of depth, and no split, swap, prologue, paired matrix or exact sums: an
    epilogue reads its sums (`gemm.nvfp4_block_finished`'s, its outputs in their forms, row 12721)."""

    BLOCK_SCALED: ClassVar[bool] = True
    SCALES: ClassVar[str] = 'mx_scales'


@dataclasses.dataclass(frozen=True)
class _ScaledTgmm(MosaicTgmm):
    """`MosaicTgmm` of a recipe's scaled kernel gradient, bound as a kernel gradient states its operands, rows
    first: the rows-contiguous codes' transposes, which XLA folds into the kernel's own operands, read back as
    they lie (`mosaic_tgmm.tgmm`'s `k_major`), a step a group's 128-row block, whole by the caller's; its
    scales the binding's operand, a blockwise recipe's partials' (`step_scales`) or a block-scaled recipe's
    products' (`mx_scales`). A dense call's walk is its planner's and its kernel's alike (`dense`, row
    15668)."""

    STEPS: ClassVar[tuple[int, ...] | None] = (SCALE_DEPTH,)  # whole steps of each group's 128-row blocks
    K_MAJOR: ClassVar[bool] = True


class MosaicStepScaledTgmm(_ScaleLoaded, _ScaledTgmm):
    """`MosaicTgmm` of a blockwise FP8 recipe's kernel gradient (`gemm.blockwise_fp8_kernel_gradient`, row
    4518), planned on the call it is: FP8 operands rows-contiguous (`mosaic_tgmm.tgmm`'s `k_major`, as
    Hopper's FP8 tensor cores read both), each exactly summed 128-row step's partial times its depth rows' and
    columns' scales, its rows' scales streamed beside its ring, or on tcgen05 each window's scaled as its
    epilogue promotes it, a window a group's step (`_ScaleLoaded`, row 17619), groups of whole steps, no split
    or hook."""

    FP8: ClassVar[bool] = True


class MosaicMxTgmm(_ScaledTgmm):
    """`MosaicTgmm` of a block-scaled recipe's grouped kernel gradient (`gemm.block_scaled_gradient`): FP8 or
    E2M1 operands rows-contiguous, each block of 32 (MXFP8) or 16 (NVFP4) rows scaled in the products
    (`mosaic_tgmm.tgmm`'s `mx_scales`, `mosaic.Issuer.scaled_products`) on a family whose products take block
    scales (tcgen05's), its tiles whole 128s of depth and columns, a step a group's 128-row block (`STEPS`:
    whole steps of each group, as `k_major` reads them). A CTA pair splits the contracted operands
    along their feature axes and reads block scales as `MosaicMxGmm` does."""

    BLOCK_SCALED: ClassVar[bool] = True

    def _stored_rows(self, ba) -> int:
        from .templates import axes
        from .templates.gemm.row_tiles import TMA_ROWS

        return axes.whole(ba.arguments.get('output_rows', self._generated_extents(ba)[0]), TMA_ROWS)

    def _aligned_operands(self, ba, target, *, config):
        # Scale tiles pad the loads and MMA grid. Keep the smaller store
        # extent on the aligned binding, including when a probe aligns it again.
        aligned = super()._aligned_operands(ba, target, config=config)
        if aligned is ba:
            return ba
        return type(ba)(ba.op, {**aligned.arguments, 'output_rows': self._stored_rows(ba)})
