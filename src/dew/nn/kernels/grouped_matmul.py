"""The grouped matmul's kernel launches, which the GEMM template (`kernels.gemm`) runs and
differentiates (`dew.nn.moe.expert_projection` through it); XLA's portable products are
`kernels.xla_products`.

Three products, in MaxText's megablox shape: the forward `gmm`, the input gradient `gmm` against the
transposed kernel, and the kernel gradient `tgmm`. Each is a template launch (`templates.base`) with
its implementations taken per call in a fixed order among those that run it: the template's Pallas Mosaic
kernels (`templates.gemm.mosaic_gpu`, route 'mosaic') on their instruction family's bundle, a GPU's or a
TPU core's (`templates.mosaic_tpu.MXU`), then JAX's Pallas Triton kernels (`ragged_dot.py`, vendored), on
every CUDA GPU from sm80 and on a CPU that interprets them, for a call the template does not take; and
CUTLASS's grouped GEMMs (`kernels/cutlass`, the dew-cutlass wheel) where it is installed, a vendored
kernel that runs on its declared cells (`DECLARED`) and by name (`generation.chosen`). The grouped
selector (`GROUPED`) reads which products they compute exactly (the product's declaration,
`templates.product.declared`) and which launch takes a call. They run only for their target's
lowering, CUDA's or a TPU's (`xla_products._on_platform`), chosen where the call lowers
(`jax.lax.platform_dependent`), so a CPU computation on a GPU host lowers to `jax.lax.ragged_dot`; an
explicit request interprets them on the CPU, as the CPU suite checks them.

Each launch's config is the one it derives for the GPU from facts, the same on every run; nothing ranks
configs (bible §6). JAX's one tile for every shape left a wide expert's products at half an A100's cuBLAS
rate (a 4096 by 14336 expert's forward 10.4 ms where 5.3 ms is the derived tile's, the kernel gradient 18.3
against 8.4).
"""

from __future__ import annotations

import abc
import contextlib
import dataclasses
import functools
import math
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, ClassVar

import jax
import jax.numpy as jnp

from dew import _cache
from dew.nn.kernels.templates import axes

from . import generation, selection, tuning
from .generation import INHERENT
from .grouped_cells import (
    BEHIND,
    M_EM_2,
    MEASURED,
    REFERENCE,
    SCOREBOARDS,
    TEMPLATE,
    TOGETHER,
    Kind,
    Made,
    Timed,
    timings,
)
from .grouped_cutlass import CutlassGmm, CutlassTgmm
from .grouped_launch import INTERPRETED, _GroupedLaunch
from .grouped_triton import Gmm, Tgmm, _gradient_sides, _product_sides
from .templates import base, copies
from .templates.gemm import tiling
from .templates.gemm.hooks import NO_HOOKS, Hooks, StatedEpilogue
from .templates.product import Product, eight

if TYPE_CHECKING:
    from .templates import mosaic, resources
    from .templates.gemm import allocations, pricing


def _stages_for(family: mosaic.Family, outputs: tuple, config: tiling.Tiles) -> bool:
    """Whether `family` stages `outputs` for a tile naming more consumers than it derives
    (`pricing.gemm_consumers`): as its persist stages them (`Family.output_staging`), mma.sync's two
    consumers one output a tile, refused as a candidate before its resources are planned."""
    try:
        family.output_staging(outputs, config.warpgroups, config.staging)
    except NotImplementedError:
        return False
    return True


def _stored_dtypes(ba) -> tuple:
    """The dtypes a bound product call stores: its epilogue's outputs', else its one output's."""
    return ba.arguments['hooks'].out_dtypes or (ba.arguments['out_dtype'],)


def _stored_bytes(ba, rows: int, width: int) -> float:
    """The bytes a product's epilogue moves an element of its `rows` x `width` output
    (`pricing.Walk.priced`'s `stored`): its outputs' as stored (`quantized.output_bytes`), and its epilogue
    operands' bytes over the output's elements (an [rows, columns] operand's an element, a column vector's
    a row's share)."""
    from .templates import cost
    from .templates.gemm import quantized

    return (quantized.output_bytes(_stored_dtypes(ba), ba.arguments['hooks'].out_forms)
            + cost.stored(*ba.arguments.get('epilogue_operands', ())) / max(rows * width, 1))

def _matrix_extents(ba) -> tuple[int, int]:
    """A bound product call's depth and width as its matrix lies (`trans_rhs`'s `[width, depth]`), its width
    every matrix's side by side with the kernel's (`gmm_call`'s `beside`)."""
    kernel, transposed = ba.arguments['kernel'], ba.arguments['trans_rhs']
    depth, width = (kernel.shape[2], kernel.shape[1]) if transposed else kernel.shape[1:]
    return depth, width + sum(each.shape[1 if transposed else 2] for each in ba.arguments.get('beside') or ())

_PaddedArgument = tuple[str, "jax.Array | jax.ShapeDtypeStruct | tuple", "dict | tuple"]
"""An argument `_Mosaic._aligned` pads: its name, its value (or tuple of them) and its dims (`_grown`'s)."""

class _Mosaic(tiling.TilesTemplate, _GroupedLaunch[tiling.Tiles]):
    """JAX's Pallas Mosaic GPU kernels (`templates.gemm.mosaic_gpu`) on their instruction family's bundle
    (Hopper's warpgroup MMA, Ampere's mma.sync), one 16-bit dtype, their one tile generated from the
    family's facts, the device's and the call's extents (`derivation.derived`). Each runs one warpgroup a
    multiprocessor, or two consumers beside a producer (a cooperative tile), persistent over the output
    tiles in a planar snake, so the rows a band of `grid_block_n` column tiles shares and the matrix block
    the row tiles in flight share come from the L2."""

    STORES_FORMS: ClassVar[bool] = False
    """Whether its mainloop stores an output in a form of its own (`Hooks.out_forms`, `mosaic_gpu.gmm`'s
    `out_forms`): `MosaicGmm`'s; a kernel gradient's (`mosaic_gpu.tgmm`) none."""
    config_cls: ClassVar[type[tiling.Tiles]] = tiling.Tiles

    def _operand_dtype(self, ba):
        return ba.arguments['tokens'].dtype
    EXACT_SUMS: ClassVar[bool] = False
    """Whether the kernel adds each depth step's product apart (`exact_sums`); one that does not is not
    eligible where the call asks for it."""
    KERNEL: ClassVar[str] = tiling.GMM
    """Its kernel's name, which its tile's producer registers are kept by (`tiling.Tiles.producers`)."""
    STAGED_ROWS: ClassVar[bool] = False
    """Whether a consumer prepares its share of each step's rows stage itself (the kernel gradient's
    prologue and group zeroing, `registers`)."""
    K_MAJOR: ClassVar[bool] = False
    """Whether its operands lie rows-contiguous, step-scaled (`MosaicStepScaledTgmm`): whole steps of one
    group, nothing staged to rewrite."""
    FP8: ClassVar[bool] = False
    """Whether the launch multiplies FP8 operands (`_fp8`): a forward product's alone."""
    STEPS: ClassVar[tuple[int, ...] | None] = None
    """The depths its stage takes where its stage is its own (a packed matrix's decode,
    `MosaicPackedGmm`); None: its family's (`mosaic.Family.depths`)."""

    def eligible(self, ba, target) -> bool:
        return self._capable(ba, target) and self.derived(ba, target) is not None

    def _capable(self, ba, target) -> bool:
        first, second = (value.dtype for name, value in ba.arguments.items()
                         if name in ('tokens', 'kernel', 'cotangent'))
        return (self.tiled_hooks(ba) and first == second and self.tpu_budgeted(target)
                and bool(self._families(ba, target))
                and self._hooks_lower(ba, first, target)
                and (self.EXACT_SUMS or not ba.arguments.get('exact_sums')))

    def registers(self, ba, config: tiling.Tiles, target=None) -> int | None:
        return self._tail(ba, config, generation.gpu_target() if target is None else target)[0]

    def balanced(self, ba, config: tiling.Tiles, target=None) -> bool:
        """Whether the launch at `config` walks its last wave balanced over the programs (`tail.balanced`),
        each merging a slice of another program's partial beside its own (`mosaic.Family.fixed_up`): where
        its schedule would (`pricing.merges`: a dense call of one product, its tile alone on its
        multiprocessor and its depth unsplit, on a family fixing tiles up) and its registers hold the merge
        as its placement holds them (`_holds`). A tile that cannot holds its accumulator unbalanced: an A100's
        128 x 128 mma.sync tile, 280 registers a thread merging past the 255 and 216 unbalanced, ran
        1.07-1.09x cuBLAS's time on four dense products where the 192 x 64 tile the merge left its derivation
        ran 1.32-2.37x (M-FS-36, row 5271)."""
        return self._tail(ba, config, generation.gpu_target() if target is None else target)[1] is not None

    def _tail(self, ba, config: tiling.Tiles, target) -> tuple[int | None, object]:
        """A consumer thread's registers at `config` and its balanced `Tail` plan (or None)."""
        ran, tile = self._ran(ba, config, target)
        plan = None if config.splits > 1 or config.swapped else self._tail_plan(ba, ran, tile, target)
        if plan is not None:
            merging = self._registers(ran, tile, merging=True, target=target)
            if self._holds(ran, tile, merging, target):
                return merging, plan
        return self._registers(ran, tile, merging=False, target=target), None

    def _tail_programs(self, ba, config: tiling.Tiles, target) -> int:
        return (self._programs(config, target) if self.STAGED_ROWS
                else self._launched(config, bool(ba.arguments['interpret']), target))

    def _tail_plan(self, ba, ran, config: tiling.Tiles, target):
        """The balanced `Tail` of the call as it runs (`ran`, aligned to its tiles) at `config`, or None
        (`pricing.dense_tail`): its grid and workspace from the aligned extents, a receipt's timed tail (a
        kernel gradient's) matched on the call's own (`ba`'s: a width of 9,215 is no timed 9,216, train
        1540's review F1)."""
        from .templates.gemm import pricing, quantized, row_tiles

        call = ran.arguments
        dense = (bool(call.get('dense')) and call.get('paired') is None
                 and not call.get('beside') and not self._scaled)
        dtype = call['tokens'].dtype
        if not pricing.merges(config, dtype, dense=dense, target=target) or config.swapped:
            return None
        m, depth, n = self._generated_extents(ran)
        tokens = call['tokens']
        rhs = call['cotangent' if self.STAGED_ROWS else 'kernel']
        k = tokens.shape[0] if self.STAGED_ROWS else depth
        assert k is not None
        itemsizes = (jnp.dtype(tokens.dtype).itemsize, jnp.dtype(rhs.dtype).itemsize)
        unit = row_tiles.row_unit(pricing.family_of(config, dtype, target), dtype)  # its declared rows'
        stored = quantized.output_bytes(_stored_dtypes(ran), ran.arguments['hooks'].out_forms)
        called_m, _, called_n = self._generated_extents(ba)
        called = (called_m, called_n, ba.arguments['tokens'].shape[0]) if self.STAGED_ROWS else None
        return pricing.dense_tail(config, dtype, (-(-m // unit) * unit, n, k), itemsizes, target,
                                  self._tail_programs(ran, config, target), dense=dense, stored=stored,
                                  gradient=self.STAGED_ROWS, called=called,
                                  plain=self.unstaged(ran) and not call.get('exact_sums'))

    def _holds(self, ba, config: tiling.Tiles, registers: int | None, target=None) -> bool:
        """Whether a consumer thread's `registers` hold at `config`, the call as it runs (`_ran`), as its
        placement holds them (`resources.plan`): within its family's cap at its consumer roles and producer,
        at its residency."""
        from .templates.gemm import mosaic_gpu, pricing

        family = pricing.family_of(config, ba.arguments['tokens'].dtype, target)
        if registers is None or not family.budgets_registers:
            return True
        rewritten = self.rewritten(ba, family)
        roles = config.warpgroups + mosaic_gpu.rewriters(family, rewritten)
        producer = mosaic_gpu.producer_registers(config, family, rewritten, self.KERNEL)
        return (registers <= family.registers(roles, producer=producer)
                and config.programs <= family.programs(roles, registers, producer))

    def _registers(self, ba, config: tiling.Tiles, *, merging: bool, target) -> int | None:
        # Consumer live set (`resources.tile_registers`) beside max non-overlapping phase (staged/prologue/
        # merge/epilogue); compile gate tests actual launch/residency caps (`report.compiled`).
        from .templates import across, resources, stores, swizzling
        from .templates.gemm import pricing, quantized
        from .templates.gemm.hooks import column_local

        dtype = ba.arguments['tokens'].dtype
        family = pricing.family_of(config, dtype, target)
        columns = pricing.tile_columns(config, family)
        block = (config.block_m, columns, config.block_k)
        if not family.budgets_registers or generation.tpu(target):
            return None
        stored = _stored_dtypes(ba)
        plain = resources.tile_registers(family, config.sharing, block, dtype, stored=stored,
                                        rhs_transposed=self._matrix_transposed(ba),
                                        lhs_retained=ba.arguments.get('paired') is not None)
        if not self.STAGED_ROWS:
            plain += pricing.prefetch_registers(family, config, ba=ba)
        plain += pricing.bounded_registers(family, config, dtype, dense=bool(ba.arguments.get('dense')),
                                           staged_rows=self.STAGED_ROWS)
        accumulator = -(-config.share * columns // resources.THREADS)
        # Kernel gradient prepares its depth half of each step's rows stage (`_staged_halves`, DECIDE1/3117).
        staged = rewritten = 0
        if self.STAGED_ROWS and not family.operands_in_registers and not family.tensor_columns(columns, 1):
            chunk = stores.output_staging(
                columns, stored, config.staging, piece=family.chunk_columns(columns))[0]
            tgmm_tiles = [((1,), jnp.int32)] * 6 + [((config.share, chunk), stored[0])]
            plain += family.scalar_registers(tgmm_tiles) - family.scalar_registers()
        if self.STAGED_ROWS and not family.operands_in_registers and not self.unstaged(ba):
            words = -(-config.block_k * config.block_m // config.warpgroups * jnp.dtype(dtype).itemsize
                      // 4 // resources.THREADS)
            atom = (config.block_k, swizzling.swizzle_columns(dtype, swizzling.SWIZZLE_BYTES))
            tiles = [((config.block_k, config.block_m // config.warpgroups), dtype)] + [(atom, dtype)] * 3
            rewritten = family.scalar_registers(tiles) - family.scalar_registers()
            staged = max(0, words - family.scalar_registers()) + rewritten
        prologue = self._prologue_registers(ba, config, target)
        prologue += rewritten if prologue else 0
        if (prologue and config.warpgroups == 1 and self.STAGED_ROWS and not family.operands_in_registers
                and not family.rewrites_in_persist and not self.unstaged(ba)):
            # One consumer prepares each step whole (`mosaic_gpu._staged_halves`): beside its rewrite it
            # zeroes the neighbouring groups' rows of the cotangent's every atom, no other consumer to meet
            # halfway (`_zero_neighbours_of`'s aligned skip), the cotangent stage held with the prologue's.
            # Under JAX 0.12.1.post4 an H100's gated kernel gradient at 64 x 256 so spilled 40 bytes at its
            # 248 registers (its model 226), where 64 x 128 one consumer, the unhooked 64 x 256 and two
            # consumers' 128 x 256 (each the same share of rows) compiled spill-free (row 14297,
            # probe/gemm-pin4e).
            cotangent = jnp.dtype(ba.arguments['cotangent'].dtype).itemsize
            prologue += -(-config.block_k * config.block_n * cotangent // (4 * resources.THREADS))
        merged = min(accumulator, across.MERGED_REGISTERS) if merging else 0
        rewrite_role = self._prologue_rewritten(ba, family)
        phases = [staged, 0 if rewrite_role else prologue, merged,
                  self._epilogue_registers(ba, config, stored, target)]
        rewrite_need = family.scalar_registers() + prologue if rewrite_role else 0
        hooks = ba.arguments['hooks']
        # The columns its epilogue reads out at once (`pricing.read_out_columns`, its kernel's `read_out`).
        read = pricing.read_out_columns(family, columns, config.staging,
                                        quantized.forms_of(hooks.out_forms, stored),
                                        local=hooks.epilogue is not None and column_local(hooks.after()))
        held_second = -(-config.share * min(family.chunk_columns(config.block_n), read) // resources.THREADS)
        paired = ba.arguments.get('paired') is not None
        second = held_second if paired else 0
        # A paired hook read out of tensor memory a chunk at a time (`Tcgen05Issuer.chunks`) runs on one chunk
        # of both accumulators while the next chunk's are loaded: under JAX 0.12.1.post4's ptxas an sm100
        # SwiGLU pair at 128 x 128 (two chunks of 64) spilled 28 bytes at its 248 registers, its model 176,
        # where one chunk (128 x 64), the unhooked pair at two and the pair read out 32 columns at a time
        # (`pricing.hook_staging`) compiled spill-free (pin4e, pin5).
        loading = 2 * held_second if paired and hooks.epilogue is not None and read < columns else 0
        plain += second + loading
        if ba.arguments.get('exact_sums') and family.sums_in_persist:
            chunk = -(-config.share * family.chunk_columns(columns) // resources.THREADS)
            return max(2 * chunk + resources.CONTROL_REGISTERS, plain + max(phases), rewrite_need)
        if ba.arguments.get('exact_sums'):
            held = plain + (accumulator if family.operands_in_registers else 0)
            return max(2 * (accumulator + second) + resources.CONTROL_REGISTERS, held + max(phases),
                       rewrite_need)
        return max(plain + max(phases), rewrite_need)

    def _prologue_registers(self, ba, config: tiling.Tiles, target=None) -> int:
        """A prologue's transform of a consumer's share of the rows' stage: that share and each side tile of
        its shape widened to fp32 as the hook computes them, and its result in the stage's dtype (HOOKS1,
        sm90: a norm's +46..53 and a cast's +47 at a 32-word share, SwiGLU's gate tile +87..91). Vector
        sides are a share's broadcasts, held within it. The forward's products take the result from
        registers (`mosaic_gpu._gmm_step`), each step's held until its products are done, so beside it each
        step its family keeps in flight (`Family.in_flight`) still holds its own; the kernel gradient
        rewrites its stage (`STAGED_ROWS`) and holds none; a family's own role rewriting it
        (`_prologue_rewritten`) transforms a role's rows of the stage at a time (`mosaic_gpu._prologue_stage`)
        and holds none past it."""
        from .templates import resources
        from .templates.axes import held as held_axes
        from .templates.gemm import pricing

        hooks = ba.arguments['hooks']
        if hooks.prologue is None:
            return 0
        tiles = sum(len(held_axes(axes)) > 1 for axes in hooks.prologue_axes)
        stored = jnp.dtype(ba.arguments['tokens'].dtype).itemsize
        family = pricing.family_of(config, ba.arguments['tokens'].dtype, target)
        rewritten = self._prologue_rewritten(ba, family)
        share = (family.rewriting.role_rows if rewritten else config.share) * config.block_k
        in_flight = 0 if self.STAGED_ROWS or rewritten else family.in_flight
        # A family whose products read registers casts the result into its left operand's fragments
        # (`MmaIssuer._left`) beside the result itself: a cast forward's least spill-free cap on sm80 was 136
        # at 64 x 128 x 64, its model 127 without the cast's copy (EM-least4).
        copies = 1 + in_flight + (family.operands_in_registers and not self.STAGED_ROWS)
        return -(-share * ((1 + tiles) * 4 + copies * stored) // (4 * resources.THREADS))

    @staticmethod
    def _epilogue_registers(ba, config: tiling.Tiles, stored: tuple, target=None) -> int:
        """The epilogue's values beyond the mainloop's held set, delegated to `pricing.epilogue_registers`
        (row 11982)."""
        from .templates.axes import held as held_axes
        from .templates.gemm import pricing, quantized
        from .templates.gemm.hooks import read_out

        hooks = ba.arguments['hooks']
        family = pricing.family_of(config, ba.arguments['tokens'].dtype, target)
        columns = pricing.tile_columns(config, family)
        if hooks.epilogue is None:
            return pricing.epilogue_registers(family, config.share, columns, stored, staging=config.staging)
        vectors = sum(family.column_registers(columns, side.dtype)
                      for side, axes in zip(ba.arguments.get('epilogue_operands', ()), hooks.epilogue_axes,
                                            strict=True) if held_axes(axes) == ('columns',))
        vectors += family.column_registers(columns, jnp.float32) if hooks.accumulators > 1 else 0
        tiles = tuple(side.dtype for side, axes in zip(ba.arguments.get('epilogue_operands', ()),
                                                       hooks.epilogue_axes, strict=True)
                      if len(held_axes(axes)) > 1)
        out_dtypes = hooks.out_dtypes or stored
        return pricing.epilogue_registers(family, config.share, columns, out_dtypes, vectors=vectors,
                                          tiles=tiles, has_hook=True, staging=config.staging,
                                          hooked=read_out(
                                              family, (config.share, columns), out_dtypes,
                                              quantized.forms_of(hooks.out_forms, out_dtypes), config.staging,
                                              hooks.after()).columns)

    def _step_sizes(self, ba) -> tuple[int, ...] | None:
        del ba
        return self.STEPS

    def _granular(self, ba, config: tiling.Tiles, family: mosaic.Family, target) -> bool:
        """Whether `config` meets `family`'s granularity, residency, and TMEM budget (`pricing.granular_tile`,
        row 11982)."""
        from .templates.gemm import pricing

        return pricing.granular_tile(
            family, config, ba.arguments['tokens'].dtype, target=target, steps=self._step_sizes(ba),
            accumulators=1 if ba.arguments.get('paired') is None else 2,
            exact_sums=bool(ba.arguments.get('exact_sums')),
            stream_blocks=lambda: self._allocations(ba, config, family).blocks)

    def _matrix_transposed(self, ba) -> bool:
        """Whether the matrix's blocks lie transposed, `[width, depth]` (`trans_rhs`)."""
        return bool(ba.arguments.get('trans_rhs'))

    def _fp8(self, ba, dtype, family: mosaic.Family) -> bool:
        """Whether an FP8 call (`product.eight`) runs here: a forward product on warpgroup MMA, its matrix
        streamed K-major (`_streamed_matrix`: as Hopper's FP8 tensor cores read both operands), with no hook,
        its running sum promoted every step (`exact_sums`)."""
        return (jnp.dtype(dtype) in family.fp8_formats and self.FP8
                and ba.arguments['hooks'] == NO_HOOKS and ba.arguments.get('paired') is None
                and bool(ba.arguments.get('exact_sums')))

    def _tf32(self, ba, dtype, family: mosaic.Family) -> bool:
        """Whether an fp32 TF32 call runs here (`product.declared` at DEFAULT precision, `takes_tf32`,
        row 3428): plain unscaled unhooked call on a family that rounds each fp32 operand to TF32 to nearest
        first (`rounds_tf32`: mma.sync's), as XLA's TF32 product does, never one that reads it unrounded
        (warpgroup MMA, tcgen05: a device of theirs runs the call on its mma.sync bundle, `_groups`, row
        13735); non-transposing TF32 families require K-major B (`trans_rhs=True`, not `STAGED_ROWS`), while
        transposing families take both orientations and kernel gradients."""
        k_major = not self.STAGED_ROWS and self._matrix_transposed(ba)
        return (jnp.dtype(dtype) == jnp.float32 and family.takes_tf32 and family.rounds_tf32
                and not ba.arguments.get('exact_sums') and not self._scaled
                and ba.arguments['hooks'] == NO_HOOKS and ba.arguments.get('paired') is None
                and (family.transposes_tf32 or k_major))

    def _families(self, ba, target) -> tuple[mosaic.Family, ...]:
        """The bundles the launch may run on `target`, in preference order: the most capable issuer's whose
        bundle takes the call (`bundles.groups`, its kernels stating their tiles' accumulators,
        `mosaic_gpu.gmm`'s and `tgmm`'s; `_takes`), so a call tcgen05's bundle refuses runs on mma.sync's (row
        4727), a TPU core's its MXU's (`mosaic_tpu.MXU`); of that issuer's, each bundle that takes the call (a
        tcgen05 pair's, which gathers and scatters no rows, `Transport.gathers_rows`, not for a routed call);
        none where no issuer's does (a CPU interprets a GPU's or a TPU's only where `generation.assumed` names
        it)."""
        return next(iter(self._groups(ba, target)), ())

    def _groups(self, ba, target) -> tuple[tuple[mosaic.Family, ...], ...]:
        """Each issuer's bundles that take the call (`_takes`), in `bundles.groups`' preference order, a group
        whose issuer's bundle takes it: the derivation's, each group's tiles tried before the next's, so a
        call the most capable issuer takes but derives no tile of (a B200's paired product of three outputs,
        whose register model holds none on tcgen05) runs on the next issuer's (mma.sync's); none on a GPU
        where a side operand's axes are out of the launch's order (`hooks.sides_in_order`), before
        any tile is searched."""
        from .templates import bundles

        if not generation.tpu(target) and not ba.arguments['hooks'].sides_in_order:
            return ()

        found = bundles.groups(target.generation, ba.arguments['tokens'].dtype, stated=True,
                               tpu=generation.tpu(target))
        return tuple(tuple(family for family in group if self._takes(ba, family))
                     for group in found if self._takes(ba, group[0]))

    def _takes(self, ba, family: mosaic.Family) -> bool:
        """Whether `family`'s bundle runs the call: 16-bit operands, or FP8 ones it takes (`_fp8`); gathered
        rows where its producer gathers them beside the matrix's whole loads (`Transport.gathers_rows`,
        `gathers_alone`); a prologue over a side tile where its kernels lower one (`takes_prologue_tiles`); a
        paired product where it takes a pair (`takes_pairs`); a step that prepares its operands (a prologue's
        rewrite, a consumer's own share of the rows' stage, an exactly summed step's product
        apart, but where its persistent walk sums the windows itself, `sums_in_persist`, or rewrites the
        stage in a role of its own, `rewrites_in_persist`) where its consumers issue their products."""
        dtype = ba.arguments['tokens'].dtype
        summed = bool(ba.arguments.get('exact_sums'))
        prepared = ((ba.arguments['hooks'].prologue is not None and not self._prologue_rewritten(ba, family))
                    or (self.STAGED_ROWS and not self.unstaged(ba) and not self.rewritten(ba, family))
                    or (summed and not family.sums_in_persist))
        # Gathered/scattered rows (`gmm_call`'s `gather`/`scatter`) require a ring family's gather/scatter.
        gathered = ba.arguments.get('gather') is not None
        tabled = gathered or ba.arguments.get('scatter') is not None
        multiplied = family.operand_dtypes is None or jnp.dtype(dtype) in family.operand_dtypes
        return (((jnp.dtype(dtype).itemsize == 2 and multiplied) or self._fp8(ba, dtype, family)
                 or self._tf32(ba, dtype, family))
                and (not tabled or (family.gathers_rows and family.gathers_alone))
                and (family.issues_in_consumers or not prepared)
                and (family.takes_prologue_tiles or not _prologue_tiled(ba))
                and (family.takes_pairs or ba.arguments.get('paired') is None))

    @abc.abstractmethod
    def _generated_extents(self, ba) -> tuple[int, int | None, int]:
        """A group's output rows (`rows`, on average), the depth the steps run over (None: a group's rows,
        padded, the output's rows then whole, not a group's) and the output's width, as
        `derivation.derived` reads them."""

    def derived(self, ba, target) -> tiling.Tiles | None:
        from .templates.gemm import producers
        tile = self._tile(ba, target)
        if tile is None:
            return None
        if (staged := self._staged(ba, tile, target)) != tile:
            # Its outputs staged as its epilogue reads them out (`_staged`), the tile taken so where it holds
            # them (`candidate`'s `quantized.forms_refusal`: a transposed output a dense call's) and its
            # hooks' geometry (`dense_hook_geometry`).
            if not self._admits(ba, staged, target):
                return None
            tile = staged
        with generation.as_target(target):
            return producers.settled(self, ba, tile, target)

    def _staged(self, ba, tile: tiling.Tiles, target) -> tiling.Tiles:
        """`tile` staging its outputs as its epilogue reads them out: a column-local hook
        (`hooks.ColumnLocal`) reading tensor memory a narrower chunk of each tile it holds
        (`pricing.hook_staging`: its accumulators and its side tiles of the tile's shape), where the call
        takes the tile so (`candidate`: a grouped call's rows stored from its group's first take whole
        128-byte rows, row 14182); then outputs a form reduces a block a chunk (`quantized.formed`)."""
        from .templates.axes import held as held_axes
        from .templates.gemm import pricing, quantized
        from .templates.gemm.hooks import column_local

        hooks = ba.arguments['hooks']
        if hooks.epilogue is not None and column_local(hooks.epilogue):
            held = hooks.accumulators + sum(len(held_axes(axes)) > 1 for axes in hooks.epilogue_axes)
            family = pricing.family_of(tile, ba.arguments['tokens'].dtype, target)
            forms = quantized.forms_of(hooks.out_forms, _stored_dtypes(ba))
            if ((staging := pricing.hook_staging(tile, family, held, forms)) is not None
                    and self.candidate(ba, narrowed := dataclasses.replace(tile, staging=staging), target)):
                tile = narrowed
        return quantized.formed(tile, hooks.out_forms)

    def _tile(self, ba, target) -> tiling.Tiles | None:
        return self._derived(ba, target)

    def _filling(self, ba, target, tile: tiling.Tiles, completed: Callable) -> list[tiling.Tiles]:
        """The tiles below `tile`'s area its launch would run (`completed(admits)`: the derivation's tile of
        those `admits` takes, completed as the launch completes its own, split where its walk takes a split),
        each smaller than the last, that load its busiest multiprocessor less than `tile` does (`_busiest`:
        fewer products, and no more operand bytes through its shared memory) and keep two consumers
        resident on it where `tile` does: the walks a launch prices beside its derived tile's
        (`_walk_seconds`), where `tile`'s dense product walked alone
        (`_walks_alone`), its last wave unbalanced (`balanced`), leaves a multiprocessor idle
        (`pricing.SplitWalk.idles`) on a family whose products run asynchronously
        (`Issuer.products_overlap`: warpgroup MMA's, tcgen05's), whose steps run at the walk's price; none
        elsewhere. mma.sync's each complete before the next, and a step's issue there is
        the tile's shape's as much as its price: an A100's 192 x 64 tile, which fills its waves where
        128 x 128 leaves them short, ran 1.32-2.37x cuBLAS's time where 128 x 128 ran 1.07-1.09x (M-FS-36).
        The derivation balances a tile's reads a FLOP for a full wave (`derivation.derived`), so a walk whose
        tiles leave a wave's share of its multiprocessors idle (its only wave short, or its last) runs as long
        as its busiest program, which a smaller tile shortens where it fills them; a smaller tile that fills
        them but moves more bytes a product than the fill saves is the derivation's to weigh, a step's reads
        past the tensor rate no walk prices. On a GH200, Qwen3.5-4B's 2048 x 2560 x 1024 forward at
        128 x 256 (32 pair tiles over 66 pairs, 0.48 of a wave) ran 1.71x XLA's dot, a hybrid LM's
        4096 x 1024 x 256 (16) 2.18x (M-AL-7c)."""
        from .templates.gemm import pricing

        if (not self._walks_alone(ba) or not pricing.family_of(tile, ba.arguments['tokens'].dtype,
                                                                 target).products_overlap
                or self.balanced(ba, tile, target)):
            return []
        walk = self._priced(ba, tile, target)
        if walk is None or not walk.idles(tile.splits):
            return []
        found, area = [], tile.block_m * tile.block_n
        products, moved = self._busiest(ba, tile, target, walk)
        # No fewer consumer warpgroups resident on a multiprocessor than two, where the derived tile's are: a
        # lone warpgroup waits on its own products and stores with none beside it to issue. On a GH200 a
        # hybrid LM's 4096 x 1024 x 32 fused convert at 64 x 64, one consumer and one program, ran 2.21x its
        # 256 x 64 two consumers' time, where the plain product at 64 x 64, two programs, ran 0.78x
        # (M-NG-82u-gh200).
        resident = min(2, tile.programs * tile.warpgroups)
        while (smaller := completed(lambda each, area=area: each.block_m * each.block_n < area)) is not None:
            area = smaller.block_m * smaller.block_n
            fewer, bytes_moved = self._busiest(ba, smaller, target)
            kept = smaller.programs * smaller.warpgroups >= resident
            if fewer < products and bytes_moved <= moved and kept:
                found.append(smaller)
        return found

    def _busiest(self, ba, tile: tiling.Tiles, target, walk=None) -> tuple[float, float]:
        """The multiply-adds the busiest multiprocessor's programs issue walking `ba` at `tile`, and the
        operand bytes they pass through its shared memory (`pricing.SplitWalk.busiest`'s steps, each a
        tile's step: its products, its `pricing.step_shared_bytes`): the two loads a step's price weighs
        (`pricing.step_seconds`) on its walk's critical path; infinite where the device states no rate
        (`_priced`). `walk`, its priced walk where built."""
        from .templates.gemm import pricing

        walk = self._priced(ba, tile, target) if walk is None else walk
        if walk is None:
            return math.inf, math.inf
        unswapped = dataclasses.replace(tile, swapped=False)
        family = pricing.family_of(unswapped, ba.arguments['tokens'].dtype, target)
        steps = walk.busiest(tile.splits)
        return (steps * tile.block_m * pricing.tile_columns(unswapped, family) * tile.block_k,
                steps * pricing.step_shared_bytes(unswapped, family, walk.itemsizes))

    def _walks_alone(self, ba) -> bool:
        """Whether `ba` is one dense product walked alone (the walk `pricing.SplitWalk` prices): every row one
        group's, no second matrix paired with it, beside it or chained to it, no scales its steps read."""
        call = ba.arguments
        return (bool(call.get('dense')) and call.get('paired') is None and not call.get('beside')
                and not call.get('chained') and not self._scaled)

    def _priced(self, ba, tile: tiling.Tiles, target):
        """The launch's walk of `ba` at `tile` (`pricing.Walk`, the one its kernel states) as its planner
        prices it (`Walk.priced`, a `pricing.SplitWalk`), None where the device states no rate: each launch's
        own."""
        raise NotImplementedError

    def _walk_seconds(self, ba, tile: tiling.Tiles, target) -> float:
        """The seconds the launch's walk of `ba` at `tile` takes (`_priced`'s): its busiest program's walk
        over its waves, its stores and a split's partials."""
        walk = self._priced(ba, tile, target)
        return math.inf if walk is None else walk.seconds(tile.splits)

    def completed(self, ba, config):
        from .templates.gemm import producers
        if not isinstance(config, tiling.Tiles):
            return config
        # A tile stating no staging takes its derived tile's (`_staged`), judged on the call as the launch
        # runs it at that tile (`_ran`, as its legality judges it).
        if config.staging is None:
            target = self.launch_target()
            config = self._staged(self._ran(ba, config, target)[0], config, target)
        return producers.started(self, ba, config)

    def rungs(self, ba, config):
        from .templates.gemm import producers
        return producers.rungs(self, ba, config) if isinstance(config, tiling.Tiles) else iter(())

    def pinnable(self, ba, config) -> bool:
        from .templates import report

        return super().pinnable(ba, config) and not report.refused(self, ba, config, self.launch_target())

    def _refused(self, ba, config: tiling.Tiles, target) -> bool:
        # Refused on `target` past its producer's ladder: spilling at the rung it settles on
        # (`producers.settled`, settled under `target` until it takes one, rows 11885, 11889), or settled past
        # its start onto a rung the launch does not take (`legal`), which no offer of it can hold: a refused
        # paired tile's rungs each modelled past their consumers' budget left it offered, its offer refused,
        # and the call Exhausted (row 12972).
        from .templates import report
        from .templates.gemm import producers
        with generation.as_target(target):
            settled = producers.settled(self, ba, config, target)
            if report.refused(self, ba, settled, target):
                return True
            return (settled != producers.started(self, ba, config, target)
                    and not self.legal(ba, settled, target))

    def _priced_operands(self, ba) -> Callable | None:
        """The bytes and decoded forms of a tile's operands the derivation prices its tiles by
        (`derivation.derived`'s `operands`), the launch's own where it states them (`MosaicGmm`); None: the
        call's dtype's."""
        del ba
        return None

    def _derived(self, ba, target, admits=None, *, programs: int | None = None,
                 operands: Callable | None = None, candidate=None) -> tiling.Tiles | None:
        """The derivation's tile of `ba` on `target` (`derivation.derived`), each candidate also one `admits`
        takes where given (a swapped call's own rule, `MosaicGmm._left_fits`), on the call padded to whole
        tiles (`_aligned` given no tile): the tile a launch runs whether its depth and width are padded or
        run partial (`_partial_axes`); its tiles priced by `operands` where given (a swapped binding's by
        the call's own swapped walk: `MosaicGmm._tile`), else `ba`'s (`_priced_operands`)."""
        from .templates.gemm import derivation, hooks

        candidate = self._admits if candidate is None else candidate
        # A compile's refusals are the call's own (`report.refuse_launch` of its bound arguments), read so
        # beside the padded call's sizing and legality (row 12972: a gathered depth of 511, padded to 512).
        call, ba = ba, self._aligned(ba, target, config=None)
        rows, depth, width = self._generated_extents(ba)
        # Each tile planned and taken staging its outputs as its epilogue reads them out (`_staged`).
        formed = functools.partial(self._staged, ba, target=target)
        # Each issuer's group in turn (`_groups`), a pair's layouts first where the rows hold its tile
        # (`derivation.paired_first`), each its own derivation, the first that holds a tile taken.
        for tried in (tried for layouts in self._groups(ba, target)
                      for tried in derivation.paired_first(layouts, rows)):
            tile = derivation.derived(tried, rows=rows, depth=depth, width=width,
                                      dtype=ba.arguments['tokens'].dtype,
                                      multiprocessors=_multiprocessors(target), target=target,
                                      candidate=lambda tile: (
                                          candidate(ba, formed(tile), target)
                                          and not self._refused(call, formed(tile), target)
                                          and (admits is None or admits(tile))),
                                      launch_of=lambda tile: self.launch_of(ba, formed(tile), target),
                                      grouped=depth is not None, depths=self._step_sizes(ba),
                                      dense=bool(ba.arguments.get('dense')),
                                      ragged=self._ragged(ba, tried[0]),
                                      units=self._vector_units(ba, tried[0]), programs=programs,
                                      outputs=_stored_dtypes(ba),
                                      hooked=(hooks.column_local(ba.arguments['hooks'].epilogue)
                                              and not ba.arguments['hooks'].out_forms),
                                      operands=self._priced_operands(ba) if operands is None else operands)
            if tile is not None:
                return formed(tile)
        return None

    def _vector_units(self, ba, family: mosaic.Family) -> tuple[int, int, int]:
        """The units a tile's rows, columns and step take from the call's side vectors (`candidate`'s, each
        block along a vector's axis whole `mosaic.Transport.vector_unit`s), which the derivation shapes its
        tiles in (`derivation.derived`'s `units`)."""
        from .templates.axes import held as held_axes

        by_axis = self.BLOCKS
        units = {'block_m': 1, 'block_n': 1, 'block_k': 1}
        hooks = ba.arguments['hooks']
        sides = (('prologue_operands', hooks.prologue_axes), ('epilogue_operands', hooks.epilogue_axes))
        for name, axes_of in sides:
            for side, side_axes in zip(ba.arguments.get(name, ()), axes_of, strict=True):
                if len(held_axes(side_axes)) == 1 and held_axes(side_axes)[0] in by_axis:
                    block = by_axis[held_axes(side_axes)[0]]
                    units[block] = math.lcm(units[block], family.vector_unit(side.dtype))
        return units['block_m'], units['block_n'], units['block_k']

    def _ragged(self, ba, family: mosaic.Family) -> bool:
        """Whether the launch's tiles may leave its output's rows a partial last tile (`derivation.derived`'s
        `ragged`): none but a kernel gradient's (`MosaicTgmm`)."""
        del ba, family
        return False

    def neighbours(self, ba, config: tiling.Tiles) -> tuple[tiling.Tiles, ...]:
        # The derived tile with one of its choices moved a step either way: a stage more or fewer, the
        # band halved or doubled, the columns or the rows the next block either side (a column unit, a
        # role of rows). A TPU core's (the MXU's) its columns, rows and depth alone, each the next block
        # either side, the depth's the next of the MXU's doublings (`Mxu.depths`): it stages a fixed ring
        # (`mosaic_tpu.STAGES`) and walks no band.
        from .templates.gemm import pricing

        target = self.launch_target()
        family = pricing.family_of(config, ba.arguments['tokens'].dtype, target)
        unit = family.column_unit(ba.arguments['tokens'].dtype)
        role = family.role_rows * config.sharing
        band = config.grid_block_n
        steps = ([{'block_k': config.block_k // 2}, {'block_k': config.block_k * 2}] if generation.tpu(target)
                 else [{'stages': config.stages - 1}, {'stages': config.stages + 1},
                       {'grid_block_n': max(1, band // 2)}, {'grid_block_n': band * 2}])
        moves = [*steps, {'block_n': config.block_n - unit}, {'block_n': config.block_n + unit},
                 {'block_m': config.block_m - role}, {'block_m': config.block_m + role}]
        found = []
        for move in moves:
            if min(move.values()) <= 0:
                continue
            try:
                moved = dataclasses.replace(config, **move)
            except ValueError:
                continue  # a shape no Mosaic tile takes (`Tiles.__post_init__`)
            if moved != config:
                found.append(moved)
        return tuple(found)

    def _legal(self, ba, config: tiling.Tiles, target) -> bool:
        """Whether `config` runs the call on `target` (`Template.legal`): a candidate (`candidate`) whose
        ring of `config.stages` and registers the planner holds at its programs (`resources.plan`, as the
        derivation sizes them). A cluster's legality is each multiprocessor's: its staged bytes and
        registers are a tile's alone. A tile is judged as the call it runs (`_ran`)."""
        return self._held(ba, config, target, self._admits)

    def _held(self, ba, config: tiling.Tiles, target, candidate: Callable) -> bool:
        """`legal`'s judgment with `candidate` its candidate rule: the call as `config` runs it (`_ran`), a
        candidate whose ring and registers the planner holds."""
        from .templates import resources
        from .templates.gemm import pricing

        if not self.tiled_hooks(ba):
            return False
        ran, tile = self._ran(ba, config, target)
        if not candidate(ran, tile, target):
            return False
        family = pricing.family_of(tile, ran.arguments['tokens'].dtype, target)
        registers, plan = self._tail(ba, config, target)
        launch = dataclasses.replace(self._launch(ran, tile, target, registers=registers,
                                                  tailed=plan is not None),
                                     floor=tile.stages, most=tile.stages)
        return resources.plan([launch], family, target, programs=tile.programs) is not None

    def _stated(self, ba, config: tiling.Tiles, target) -> dict:
        """The register model and planned balanced tail (`Tail` or False) a launch states its mainloop."""
        registers, plan = self._tail(ba, config, target)
        return {'registers': registers, 'balanced': False if plan is None else plan,
                'shared': registers and self.staged_bytes(ba, config, target)}

    def launch_of(self, ba, config: tiling.Tiles, target=None) -> resources.Launch:
        """The launch the planner sizes at `config`'s shape (`resources.plan`): its allocations at a ring
        depth (`_allocations`), its consumers, its registers a consumer thread (`registers`), and at most
        the stages its program's share of the GPU's block (`generation.shared_budget`) holds of a step's
        two operand blocks at an element a byte and its contraction has steps, at least two: the call's a
        launch at `config` runs (`_ran`)."""
        target = generation.gpu_target() if target is None else target
        ran, tile = self._ran(ba, config, target)
        registers, plan = self._tail(ba, config, target)
        return self._launch(ran, tile, target, registers=registers, tailed=plan is not None)

    def _launch(self, ba, config: tiling.Tiles, target, *, registers: int | None,
                tailed: bool) -> resources.Launch:
        """`launch_of`'s launch for the call `ba` as a launch at `config` runs it (`_ran`), a consumer thread
        at `registers`, the register model's for the call as given (`registers`), its last wave balanced
        where `tailed`."""
        from .templates import resources
        from .templates.gemm import mosaic_gpu, pricing

        family = pricing.family_of(config, ba.arguments['tokens'].dtype, target)
        steps = self._steps(ba, config, tailed=tailed)
        scope = self._scope(ba, config, family, steps, target)
        shared = resources.program_shared(generation.shared_budget(target), config.programs)
        most = shared // ((config.block_m + config.block_n) * config.block_k)
        if steps is not None:
            # A ring deeper than its contraction's steps holds no more of them.
            most = min(most, max(2, steps))
        # A family fixing its rings' slots streams them whatever the stages (`mosaic.Transport.ring_slots`).
        most = family.ring_slots or most
        # A family rewriting the staged rows in a role of its own runs it beside the consumers
        # (`mosaic_gpu.tgmm`'s `roles`).
        rewritten = self.rewritten(ba, family)
        roles = config.warpgroups + mosaic_gpu.rewriters(family, rewritten)
        # Its producer at the registers its tile states, as its kernel lowers it: a derived tile's its
        # ladder's first rung (`producers.started`), a pin's as pinned, no fewer than a rewriting producer's.
        producer = mosaic_gpu.producer_registers(config, family, rewritten, self.KERNEL)
        return resources.Launch(scope, roles, registers, most=most, producer=producer)

    def rewritten(self, ba, family: mosaic.Family) -> bool:
        """Whether the launch's staged rows are rewritten by `family`'s own role (`rewrites_in_persist`): its
        own loads' rows, gathered or not (`mosaic_gpu.rewrites`), never rows read as loaded (`unstaged`); or a
        product's rows its prologue rewrites there (`_prologue_rewritten`)."""
        from .templates.gemm import mosaic_gpu

        return ((self.STAGED_ROWS and mosaic_gpu.rewrites(family, self.K_MAJOR, self.unstaged(ba)))
                or self._prologue_rewritten(ba, family))

    def _prologue_rewritten(self, ba, family: mosaic.Family) -> bool:
        """Whether a product's prologue rewrites its rows stage in `family`'s own role
        (`mosaic_gpu.prologue_rewritten`: tcgen05's rewriting warpgroup); a kernel gradient's prologue, whose
        consumers prepare their halves of each step's rows (`STAGED_ROWS`), never."""
        from .templates.gemm import mosaic_gpu

        return not self.STAGED_ROWS and mosaic_gpu.prologue_rewritten(family, ba.arguments['hooks'].prologue)

    def unstaged(self, ba) -> bool:
        """Whether a kernel gradient's rows stage is read as loaded (`mosaic_gpu.rows_unstaged`): a dense call
        (or its split's runs, `whole_steps`) of no prologue or table, laid rows-major, which no consumer or
        role prepares."""
        from .templates.gemm import mosaic_gpu

        tabled = ba.arguments.get('gather') is not None or ba.arguments.get('scatter') is not None
        whole = bool(ba.arguments.get('dense')) or bool(ba.arguments.get('whole_steps'))
        return (self.STAGED_ROWS and not self.K_MAJOR
                and mosaic_gpu.rows_unstaged(dense=whole,
                                             prologue=ba.arguments['hooks'].prologue, tabled=tabled))

    def _admits(self, ba, config, target):
        return self.candidate(ba, config, target) and self.dense_hook_geometry(ba, config, target)

    def dense_hook_geometry(self, ba, config, target):
        from .templates.gemm import pricing, quantized
        from .templates.gemm.hooks import read_out
        from .templates.gemm.locality import dense_fits, dense_needs

        hooks = ba.arguments['hooks']
        if not dense_needs(hooks):
            return True
        family = pricing.family_of(config, ba.arguments['tokens'].dtype, target)
        width = pricing.tile_columns(config, family)
        stored = _stored_dtypes(ba)
        read = read_out(family, (config.share, width), stored, quantized.forms_of(hooks.out_forms, stored),
                        config.staging, hooks.after()).columns or family.chunk_columns(width)
        role_rows = family.rewriting.role_rows if self._prologue_rewritten(ba, family) else config.share
        before = (config.block_k, config.share) if self.STAGED_ROWS else (role_rows, config.block_k)
        return dense_fits(hooks, before, (config.share, read))


    def candidate(self, ba, config: tiling.Tiles, target) -> bool:
        """Whether `config` is a tile of the call on `target` apart from its resources: of the launch's
        family there (a layout of it, `bundles.layouts`), in its granularity (whole roles of rows for each
        consumer, exactly the family's accumulator rows where it fixes them, whole column units, one of
        its depths, at most its consumers, at most the programs its registers hold, a compiled pair's tile on
        a family whose products span one, `mosaic_gpu.pair_takes`, none interpreted), its accumulators and
        its streams' tensor memory held in the tensor memory a family keeps them in
        (`mosaic.Issuer.tensor_columns`, `stream_tensor_columns`), with a ring of two
        stages at least (a walk keeping one step's products in flight holds its slot while the next step's
        loads fill another), its blocks dividing the call's extents, its cluster at most the family's
        (`mosaic.Family.cluster`), and a one-dimensional side operand's block, copied untiled, at most one
        copy's extent along its axis (`mosaic.Family.copy_extent`); none a compile of this process found
        spilling (`report.refused`), so the derivation takes the next tile by its own rule."""
        from .templates.axes import held as held_axes
        from .templates.gemm import mosaic_gpu, pricing, quantized
        family = next((bundle for group in self._groups(ba, target) for bundle in group
                       if bundle.name == config.family), None)
        if (family is None or config.cluster > family.cluster or not mosaic_gpu.pair_takes(config, family)
                or (family.pairs_product and ba.arguments['interpret'])
                or self._pair_refuses(ba, config, family) or self._pingpong_refuses(ba, config, family)
                or not self._divides(ba, config, target) or self._refused(ba, config, target)):
            return False
        hooks = ba.arguments['hooks']
        columns = pricing.tile_columns(config, family)
        # The outputs its runs stage, a depth split's its fp32 partials (`_partials`), a grouped call's rows
        # each stored by TMA from its group's first, known only as it runs (`gmm`'s `_stored_rows`): whole
        # 128-byte units (row 14182).
        staged = ba if config.splits == 1 else self._partials(ba)
        stored = _stored_dtypes(staged)
        outputs = quantized.outputs((config.share, columns), stored,
                                    quantized.forms_of(staged.arguments['hooks'].out_forms, stored))
        if not self._granular(ba, config, family, target) or config.staging_refusal(
                outputs, family.specialized(config.share, columns),
                first=None if self._stores_group_rows(staged, family) else 0,
                extent=self._output_rows(staged, config, family)) is not None:
            return False
        if config.warpgroups > family.consumers and not _stages_for(family, outputs, config):
            return False
        if hooks.out_forms and (not self.STORES_FORMS or quantized.forms_refusal(
                hooks.out_forms, config, dense=bool(ba.arguments.get('dense')))):
            return False
        sides = (('prologue_operands', hooks.prologue_axes), ('epilogue_operands', hooks.epilogue_axes))
        vectors = {(axis, jnp.dtype(side.dtype)) for name, axes_of in sides
                   for side, side_axes in zip(ba.arguments.get(name, ()), axes_of, strict=True)
                   if len(held_axes(side_axes)) == 1 for axis in held_axes(side_axes)}
        # A vector's block along its axis is at most one copy's and whole units of its family's
        # (`mosaic.Transport.vector_unit`).
        extent = family.copy_extent
        return all((extent is None or self.extents(config)[axis] <= extent)
                   and self.extents(config)[axis] % family.vector_unit(dtype) == 0
                   for axis, dtype in vectors)

    def _output_rows(self, ba, config: tiling.Tiles, family: mosaic.Family) -> int | None:
        """The rows of the call's outputs a tile's transposed output stores its shares over
        (`Tiles.staging_refusal`'s `extent`) as a launch at `config` allocates them: a product's
        (`MosaicGmm`); None where its outputs take no transposed form."""
        del ba, config, family
        return None

    @property
    def _scaled(self) -> bool:
        """Whether the launch's call carries scales beside its matrix (a packed matrix's, step or block
        scales), its layout its own: none of `_Mosaic`'s."""
        return False

    def _stores_group_rows(self, ba, family: mosaic.Family) -> bool:
        """Whether the call's tile stores each group's rows by TMA from its group's first, a row known only
        as it runs (`mosaic_gpu._stored_rows`): a grouped product's on a family staging its outputs in chunks
        it stores by TMA (`Transport.stores_chunks`, `stores.staged_chunks`), not a dense one's (from row 0),
        nor a scattered one's (its rows landing a lane at a time), nor one through registers (`CpAsync`)."""
        return (family.stores_chunks and not ba.arguments.get('dense')
                and ba.arguments.get('scatter') is None)

    def _pingpong_refuses(self, ba, config: tiling.Tiles, family: mosaic.Family) -> bool:
        """Whether a ping-pong tile (`Tiles.pingpong`) is one the launch does not run: on a family that takes
        none (`Family.takes_pingpong`: a producer of its own loads every tile), a kernel gradient's whose
        consumers prepare their halves of each step's rows stage (`STAGED_ROWS`, but a stage read as loaded,
        `unstaged`), a scaled or swapped call (a packed decode's buffers and a swapped tile's rows are each
        consumer's half)."""
        return config.pingpong and (not family.takes_pingpong or (self.STAGED_ROWS and not self.unstaged(ba))
                                    or self._scaled or config.swapped)

    def _pair_refuses(self, ba, config: tiling.Tiles, family: mosaic.Family) -> bool:
        """Whether a pair's product refuses the call at `config` (`mosaic_gpu.pair_refuses`, the statement
        `gmm`, `tgmm` refuse by): its prologue, scales, gathered rows, exact sums, rewritten stage."""
        from .templates.gemm import mosaic_gpu

        return mosaic_gpu.pair_refuses(config, family, transpose_lhs=False,
                                       exact_sums=bool(ba.arguments.get('exact_sums')), scaled=self._scaled,
                                       parts=(ba.arguments['hooks'].prologue, ba.arguments.get('gather')),
                                       rewritten=self.rewritten(ba, family))

    def _ran(self, ba, config: tiling.Tiles, target) -> tuple:
        """The call and tile a launch at `config` runs, which its legality, registers and launch read: the
        call as it runs it (`_aligned`) by default."""
        return self._aligned(ba, target, config=config), config

    def _partials(self, ba):
        """The call `ba` writing fp32 partials, as a depth split's runs do (`mosaic_gpu.gmm`)."""
        return self.bind(*ba.args, **{**ba.kwargs, 'out_dtype': 'float32'})

    def _aligned(self, ba, target, *, config: tiling.Tiles | None):
        """The call as a launch at `config` runs it: its depth and width each padded with zeros to
        whole units of its family's tiles where they are not (its depth to the least step,
        `Family.depths`, or a tile's rows where the depth is a tile's; its width to whole column units,
        `Family.column_unit`), the output sliced back; the call itself where they are. A width of 100
        columns, which no tile divides, so runs on 128, the template's where Triton's masked tiles ran it.
        An axis `config` runs with its last step or column tile partial (`_partial_axes`: TMA's bounded
        loads, row 5299) is not padded; given no tile (`config` None, the call the derivation reads,
        `_derived`), every axis is (row 14315: one keyword every caller states, no default a caller
        forgetting its tile falls to)."""
        layouts = self._families(ba, target)
        if not layouts:
            return ba
        extents, grown = self._aligned_extents(ba, layouts[0], target, config=config)
        if grown == extents:
            return ba
        padded = {name: _grown(value, dims, grown) for name, value, dims in self._padded_dims(ba)}
        return type(ba)(ba.op, {**ba.arguments, **padded})

    def _aligned_extents(self, ba, family: mosaic.Family, target, *, config: tiling.Tiles | None
                         ) -> tuple[dict[str, int], dict[str, int]]:
        """The call's depth and width (`_padded_extents`) and the extents `_aligned` pads to (also used
        to size split partials in `MosaicGmm._slice_bytes`): in whole units of `family`'s tiles unless
        `config` runs the last step or column tile partial (`_partial_axes`); every axis whole given no
        tile (`_aligned`'s).
        Chained products' depths run as bound."""
        extents, whole = self._whole_extents(ba, family)
        if ba.arguments.get('chained'):
            # Chained products meet at whole steps (`chained_refusal`): their depths run as bound, neither
            # padded nor partial, so selection and the launch judge the same operands (c3b97e20f F3: a first
            # depth of 80 padded to 128 was derived on, and refused as bound).
            whole = {**whole, 'depth': extents['depth']}
        if whole == extents or config is None:
            return extents, whole
        depth_partial, width_partial = self._partial_axes(ba, family, target, config)
        partial = {'depth': depth_partial, 'width': width_partial}
        return extents, {axis: extent if partial.get(axis) else whole[axis]
                         for axis, extent in extents.items()}

    def _whole_extents(self, ba, family: mosaic.Family) -> tuple[dict[str, int], dict[str, int]]:
        """The call's depth and width (`_padded_extents`) and each in whole units of `family`'s tiles, as
        `_aligned` pads them: its depth to the least step (`_depth_unit`), its width to whole column units
        and whole units of the call's column vectors (`_vector_units`: an mma.sync bias's 64, where its
        column unit is 32; a 200-wide input gradient padded to 224 took no tile, EM-unal2)."""
        dtype = ba.arguments['tokens'].dtype
        width_unit = math.lcm(family.column_unit(dtype), self._vector_units(ba, family)[1])
        units = {'depth': self._depth_unit(ba, family, dtype), 'width': width_unit}
        extents = self._padded_extents(ba)
        return extents, {axis: axes.whole(extent, units[axis]) for axis, extent in extents.items()}

    def _partial_axes(self, ba, family: mosaic.Family, target, config: tiling.Tiles) -> tuple[bool, bool]:
        """Whether `config` runs the call's last step and column tile partial rather than padded
        (`_aligned`): a product's alone (`MosaicGmm._partial_axes`)."""
        del ba, family, target, config
        return False, False

    @abc.abstractmethod
    def _depth_unit(self, ba, family: mosaic.Family, dtype) -> int:
        """The unit the call's depth takes (`_aligned`)."""

    @abc.abstractmethod
    def _padded_extents(self, ba) -> dict[str, int]:
        """The call's depth and width, as `_aligned` pads them."""

    @abc.abstractmethod
    def _padded_dims(self, ba) -> list[_PaddedArgument]:
        """Each argument `_aligned` pads, its value, and its dimensions by padded axis ('depth', 'width')."""

    @abc.abstractmethod
    def _divides(self, ba, config: tiling.Tiles, target) -> bool:
        """Whether `config`'s blocks divide the call's extents as the kernel requires."""

    @staticmethod
    def _hooks_lower(ba, dtype, target) -> bool:
        """Whether the target's Mosaic lowering takes the launch's hooks (`hooks.hooks_lower`). A side operand
        the launch squeezes comes back broadcast across its tile (`_unsqueezed`)."""
        from .templates.gemm.hooks import hooks_lower

        return hooks_lower(ba, dtype, target)

    def staged_bytes(self, ba, config: tiling.Tiles, target) -> int:
        # The kernel's own allocations at `config` (`allocations.Allocations`), counted as Mosaic's resource
        # estimate counts them (`resources.shared_bytes`): its streams' stages, its side operands' staging,
        # its outputs' staging as its family stages them, and every barrier (at a block's edge, a Hopper
        # tile's barriers alone took it 128 bytes past). A scoped walk and the output staged after it
        # reuse shared memory; persistent rings and output staging remain live together.
        from .templates import resources
        from .templates.gemm import pricing

        family = pricing.family_of(config, ba.arguments['tokens'].dtype, target)
        ran, tile = self._ran(ba, config, target)
        ran_family = pricing.family_of(tile, ran.arguments['tokens'].dtype, target)
        steps = self._steps(ran, tile, tailed=self._tail(ba, config, target)[1] is not None)
        scope = self._scope(ran, tile, ran_family, steps, target)
        return resources.shared_bytes(family, scope(config.stages))

    def _scope(self, ba, config: tiling.Tiles, family: mosaic.Family, steps: int | None, target) -> Callable:
        """The launch's allocations at a ring depth (`_allocations`) on `family`, `steps` deep, the call as
        it runs (`_ran`): what `launch_of` plans and `staged_bytes` counts, without the register model."""

        from .templates.gemm.hooks import epilogue_scratch
        from .templates.gemm.locality import effective_hooks

        scratch = epilogue_scratch(effective_hooks(ba), family, config, _stored_dtypes(ba), target)
        def scope(stages: int) -> resources.Scope:
            staged = dataclasses.replace(config, stages=stages)
            # An exactly summed walk carries its running sums as values (`mosaic_gpu._walked_products`).
            allocations = dataclasses.replace(self._allocations(ba, staged, family),
                                              carried=bool(ba.arguments.get('exact_sums')))
            return allocations.scope(family, staged, steps, rewritten=self.rewritten(ba, family),
                                     epilogue_scratch=scratch)
        return scope

    def _steps(self, ba, config: tiling.Tiles, *, tailed: bool) -> int | None:
        """The steps the call as it runs (`_ran`) takes at `config`, its last wave balanced where `tailed`:
        none where an exactly summed walk's are a traced count (`mosaic_gpu._gmm_scheduled`'s `traced`),
        whose pipeline allocates its whole ring however few steps the call has."""
        del tailed
        depth = self._generated_extents(ba)[1]
        return None if depth is None or ba.arguments.get('exact_sums') else -(-depth // config.block_k)

    @abc.abstractmethod
    def _allocations(self, ba, config: tiling.Tiles, family: mosaic.Family) -> allocations.Allocations:
        """The kernel's allocations at `config` for the call `ba`."""

    BLOCKS: ClassVar[dict[str, str]]
    """Each launch axis's block field of a tile (`extents`, `_vector_units`)."""

    @classmethod
    def extents(cls, tile: tiling.Tiles) -> dict:
        """The block each launch axis takes at `tile`."""
        return {axis: getattr(tile, block) for axis, block in cls.BLOCKS.items()}

    def _programs(self, config: tiling.Tiles, target) -> int:
        """The programs the persistent kernel's schedule spreads its tiles over: the tile's programs on each
        multiprocessor (`Tiles.programs`)."""
        return _multiprocessors(target) * config.programs

    def _launched(self, config: tiling.Tiles, interpret: bool, target) -> int:
        """The programs the persistent kernel launches: its schedule's (`_programs`); the interpreter runs
        one cluster (jax/_src/pallas/mosaic_gpu/interpret), one program alone or a pair's two
        (`Tiles.cluster`)."""
        return config.cluster if interpret else self._programs(config, target)


SWAPPED_ROWS = 128
"""The most rows of the matrix a swapped decode tile takes (`MosaicGmm.derived`): its matrix's stream is the
walk, which more, shorter tiles spread over more programs, where the derivation's fewest loads a FLOP took
the widest rows its registers hold: an A100's 2048 x 2048 decode product with the matrix lying `[width,
depth]` derived 384 x 32 x 32 at three stages, 2.1x the time of the other layout's 128 x 32 x 64 at four at
the same 96 programs, 4.2x XLA's (W50-a100-1-M-NS-19-a100)."""


@dataclasses.dataclass(frozen=True)
class MosaicGmm(_Mosaic):
    """`Gmm` through the template's mainloop (`mosaic_gpu.gmm`) on a GPU family's bundle or a TPU core's,
    exact sums too: an FP8 product's running sum promoted into fp32 every step (`product.eight`)."""

    STORES_FORMS: ClassVar[bool] = True
    HANDED_EPILOGUE: ClassVar[bool] = True

    ROWS: ClassVar[tuple[str, ...]] = ('tokens', 'joined')
    EXACT_SUMS: ClassVar[bool] = True
    FP8: ClassVar[bool] = True
    STEP_SCALED: ClassVar[bool] = False
    """Whether its kernel streams a step's rows' scales beside its ring (`MosaicStepScaledGmm`)."""
    BLOCK_SCALED: ClassVar[bool] = False
    """Whether its kernel streams an MX product's block scales beside its rings (`MosaicMxGmm`)."""

    @property
    def _scaled(self) -> bool:
        # A packed matrix's words (`STEPS`), a step's row scales or an MX product's block scales.
        return self.STEPS is not None or self.STEP_SCALED or self.BLOCK_SCALED

    def output_sides(self, ba) -> tuple[int, int]:
        return _product_sides(ba)

    def _output_rows(self, ba, config: tiling.Tiles, family: mosaic.Family) -> int:
        from .templates.gemm import row_tiles

        return row_tiles.output_rows(_rows_of(_GMMS, ba.args), config, family, self._operand_dtype(ba))

    def _allocations(self, ba, config: tiling.Tiles, family: mosaic.Family) -> allocations.Allocations:
        from .templates.gemm import allocations, quantized

        hooks = ba.arguments['hooks']
        return allocations.gmm_allocations(
            config, family, dtype=ba.arguments['tokens'].dtype, rhs_dtype=ba.arguments['kernel'].dtype,
            transpose_rhs=ba.arguments['trans_rhs'], prologue_axes=hooks.prologue_axes,
            prologue_dtypes=tuple(side.dtype for side in ba.arguments['prologue_operands']),
            epilogue_axes=hooks.epilogue_axes,
            epilogue_dtypes=tuple(side.dtype for side in ba.arguments.get('epilogue_operands', ())),
            dtypes=_stored_dtypes(ba),
            forms=quantized.forms_of(hooks.out_forms, _stored_dtypes(ba)),
            paired=ba.arguments.get('paired') is not None, step_scaled=self.STEP_SCALED,
            block_scaled=self.BLOCK_SCALED, gathered=ba.arguments.get('gather') is not None,
            interpret=bool(ba.arguments['interpret']), joined=ba.arguments.get('joined') is not None,
            whole=self._whole(ba, config, family))

    def _whole(self, ba, config: tiling.Tiles, family: mosaic.Family) -> bool:
        """Whether every store the launch at `config` makes is a whole tile from its window's first row
        (`allocations.stores_whole`), as `mosaic_gpu.gmm` decides it: a dense call's rows as it walks them
        (`row_tiles.output_rows`) whole row tiles of its cluster's, none scattered."""
        from .templates.gemm import allocations

        rows = self._output_rows(ba, config, family)
        return allocations.stores_whole(rows, config.block_m * config.cluster,
                                        dense=bool(ba.arguments.get('dense')),
                                        scattered=ba.arguments.get('scatter') is not None)

    def _generated_extents(self, ba) -> tuple[int, int | None, int]:
        # A group's rows on average over the call's groups, which a stack read from its `first` matrix
        # holds fewer of than matrices.
        tokens = ba.arguments['tokens']
        depth, width = _matrix_extents(ba)
        # Chained products' depths joined end to end: one contraction the launch walks (`gmm`'s `chained`).
        depth += sum(rows.shape[1] for rows, _ in ba.arguments.get('chained') or ())
        return -(-tokens.shape[0] // max(ba.arguments['sizes'].shape[0], 1)), depth, width

    def _divides(self, ba, config: tiling.Tiles, target) -> bool:
        # A depth or width the tile does not divide where its last step or column tile runs partial
        # (`_partial_axes`, at the tile `mosaic_gpu.partial_runs`), no deeper or wider than the call.
        from .templates.gemm import pricing

        dtype = ba.arguments['tokens'].dtype
        depth, width = _matrix_extents(ba)
        family = pricing.family_of(config, dtype, target)
        columns = pricing.tile_columns(config, family)
        depth_whole, width_whole = depth % config.block_k == 0, width % columns == 0
        if depth_whole and width_whole:
            return True
        depth_partial, width_partial = self._partial_axes(ba, family, target, config)
        return (depth_whole or depth_partial) and (width_whole or width_partial)

    def _partial_axes(self, ba, family: mosaic.Family, target, config: tiling.Tiles) -> tuple[bool, bool]:
        """The unaligned axes the actual `config` can take partial (`mosaic_gpu.partial_runs`),
        without padding its operands. A derivation on the padded binding can still pick a
        narrower tile refused for this binding; that tile does not decide this launch's padding."""
        from .templates.gemm import mosaic_gpu, pricing

        extents, whole = self._whole_extents(ba, family)
        short = (extents.get('depth') != whole.get('depth'), extents.get('width') != whole.get('width'))
        admitted = tuple(each and grows for each, grows in zip(self._partial_admitted(ba, family, target),
                                                               short, strict=True))
        if not any(admitted):
            return False, False
        dtype = ba.arguments['tokens'].dtype
        runs = mosaic_gpu.partial_runs(config, dtype, ba.arguments['interpret'],
                                       transpose_rhs=ba.arguments['trans_rhs'],
                                       gathered=ba.arguments.get('gather') is not None,
                                       scattered=ba.arguments.get('scatter') is not None)
        # The tile no deeper and no wider than the call (`mosaic_gpu.gmm`'s refusal): a last tile partial,
        # never a first; a width never padded (matrices side by side', `_padded_extents`) never partial.
        columns = pricing.tile_columns(config, pricing.family_of(config, dtype, target))
        within = (config.block_k <= extents['depth'], columns <= extents.get('width', columns))
        depth_partial, width_partial = (each and run and fits for each, run, fits
                                        in zip(admitted, runs, within, strict=True))
        return depth_partial, width_partial

    def _partial_admitted(self, ba, family: mosaic.Family, target) -> tuple[bool, bool]:
        """Whether the launch may run the call's depth, and its width, partial: a plain matrix's product (no
        packed, step- or block-scaled one) on a
        family whose loads past an operand are bounded (`Family.bounded_loads`, TMA's) and whose products
        read its blocks by descriptor (`mosaic_gpu.partial_runs`), compiled, not swapped
        (`_swapped`), each axis at least a swizzled tile long where every operand and output along it lies in
        rows of whole 16 bytes (`copies.whole_rows`), as a TMA descriptor's strides must (a 100-wide bf16
        matrix's 200-byte rows are padded: "Async copies require all GMEM strides except the last one to be a
        multiple of 16 bytes"), and
        no side tile runs along it (a side's copy spans its own dtype's tiles, which the fork's untiled view
        of a partial extent takes one of: a float32 side's 64 columns are two); the depth's where the rows are
        not gathered and the width's where they are not scattered (a gather's and a scatter's piecewise copies
        are unbounded) and each output a form stores holds whole blocks of it (`quantized.declared`: a
        transposed reduction of 64 columns a value over 96 is padded to whole tiles)."""
        from .templates.gemm import mosaic_gpu, quantized

        if (self._scaled or not family.bounded_loads
                or family.operands_in_registers or ba.arguments['interpret']
                or self._swapped(ba, target) is not None):
            return False, False
        tokens, kernel, hooks = ba.arguments['tokens'], ba.arguments['kernel'], ba.arguments['hooks']
        depth, width = _matrix_extents(ba)
        # The matrix as its stream reads it (`_matrix_transposed`): its rows run along the depth or the width.
        trans_rhs = self._matrix_transposed(ba)

        def rows_of(extent: int, *dtypes) -> bool:
            # A call no narrower than a swizzled tile (`mosaic_gpu.partial_step`), which its last tile
            # spans partial; a narrower one is padded to its tile, as a whole tile's rows are.
            return (extent >= mosaic_gpu.partial_step(tokens.dtype)
                    and all(copies.whole_rows(extent, dtype) for dtype in dtypes))

        def tiled(operands: tuple, axes_of: tuple, axis: str) -> bool:
            # A side tile along the axis (a vector's copy is one tile of its own, its load past it zeros).
            return any(len(axes) > 1 and axis in axes for axes in axes_of[:len(operands)])

        outputs = _stored_dtypes(ba)
        depth_partial = (rows_of(depth, tokens.dtype, *((kernel.dtype,) if trans_rhs else ()))
                         and not tiled(ba.arguments['prologue_operands'], hooks.prologue_axes, 'depth')
                         and ba.arguments.get('gather') is None)
        width_partial = (rows_of(width, *outputs, *(() if trans_rhs else (kernel.dtype,)))
                         and not tiled(ba.arguments.get('epilogue_operands', ()), hooks.epilogue_axes,
                                       'columns')
                         and ba.arguments.get('scatter') is None
                         and all(form is None or width % form.unit == 0
                                 for form in quantized.forms_of(hooks.out_forms, outputs)))
        return depth_partial, width_partial

    def _depth_unit(self, ba, family: mosaic.Family, dtype) -> int:
        step = min(self._step_sizes(ba) or family.depths(dtype))
        if ba.arguments['hooks'].prologue is None:
            return step
        return math.lcm(step, family.vector_unit(jnp.float32), self._vector_units(ba, family)[2])

    def _aligned(self, ba, target, *, config: tiling.Tiles | None):
        # A prologue never sees the depth's padding: its result zeroed past the call's depth by a side vector
        # over the depth (`mosaic_gpu.depth_masked`), bound with the padded call so its planner, its register
        # model and its kernel stage the vector alike.
        from .templates.gemm import mosaic_gpu

        aligned = super()._aligned(ba, target, config=config)
        hooks = aligned.arguments['hooks']
        depth = self._padded_extents(ba).get('depth')
        # A binding aligned once keeps its mask (planning aligns the bound call again). A call
        # with no issuing family cannot use a mask; rebuilding it would recheck the same side axes.
        if hooks.prologue is None or hooks.depth_masked or depth is None:
            return aligned
        if not (layouts := self._families(ba, target)):
            return aligned
        steps = self._step_sizes(ba) or layouts[0].depths(ba.arguments['tokens'].dtype)
        padded = self._padded_extents(aligned).get('depth')
        # A partial final step also needs the mask, even when the input wasn't padded.
        if depth == padded and any(depth % step == 0 for step in steps):
            return aligned
        abstract = isinstance(ba.arguments['tokens'], jax.ShapeDtypeStruct)
        valid = (jax.ShapeDtypeStruct((padded,), jnp.float32) if abstract
                 else (jnp.arange(padded) < depth).astype(jnp.float32))
        masked = dataclasses.replace(
            hooks, prologue=functools.partial(mosaic_gpu.depth_masked, hooks.prologue), depth_masked=True,
            prologue_axes=(*hooks.prologue_axes, ('depth',)),
            prologue_dtypes=(*hooks.prologue_dtypes, 'float32') if hooks.prologue_dtypes else (),
            prologue_broadcast=(*hooks.prologue_broadcast, ()) if hooks.prologue_broadcast else ())
        return type(aligned)(aligned.op, {**aligned.arguments, 'hooks': masked, 'prologue_operands': (
            *aligned.arguments['prologue_operands'], valid)})

    def _padded_extents(self, ba) -> dict[str, int]:
        # A packed, step-scaled or block-scaled matrix's layout is its own: such a call is not padded.
        if self._scaled:
            return {}
        depth, width = _matrix_extents(ba)
        # Matrices side by side are each whole column tiles (`_takes_beside`): their depth alone padded.
        return {'depth': depth} if ba.arguments.get('beside') else {'depth': depth, 'width': width}

    def _padded_dims(self, ba) -> list[_PaddedArgument]:
        matrix = {1: 'width', 2: 'depth'} if ba.arguments['trans_rhs'] else {1: 'depth', 2: 'width'}
        hooks = ba.arguments['hooks']
        dims = [('tokens', ba.arguments['tokens'], {1: 'depth'}), ('kernel', ba.arguments['kernel'], matrix),
                ('prologue_operands', ba.arguments['prologue_operands'],
                 _side_dims(ba.arguments['prologue_operands'], hooks.prologue_axes, {'depth': 'depth'})),
                ('epilogue_operands', ba.arguments.get('epilogue_operands', ()),
                 _side_dims(ba.arguments.get('epilogue_operands', ()), hooks.epilogue_axes,
                            {'columns': 'width'}))]
        if ba.arguments.get('paired') is not None:
            dims.append(('paired', ba.arguments['paired'], matrix))
        if ba.arguments.get('joined') is not None:
            dims.append(('joined', ba.arguments['joined'], {1: 'depth'}))
        if ba.arguments.get('beside'):
            # Each matrix side by side its depth alone, as the kernel's (`_padded_extents`).
            depth = {dim: axis for dim, axis in matrix.items() if axis == 'depth'}
            dims = [(name, value, depth if name == 'kernel' else each) for name, value, each in dims]
            dims.append(('beside', ba.arguments['beside'], (depth,) * len(ba.arguments['beside'])))
        if ba.arguments.get('chained'):
            # Each product's matrix its width padded as the kernel's; their depths whole steps (`legal`).
            width = {dim: axis for dim, axis in matrix.items() if axis == 'width'}
            dims.append(('chained', ba.arguments['chained'], (({}, width),) * len(ba.arguments['chained'])))
        return dims

    BLOCKS: ClassVar[dict[str, str]] = {'rows': 'block_m', 'depth': 'block_k', 'columns': 'block_n'}


    def _swapped_tile(self, ba, target) -> tiling.Tiles | None:
        """The tile `ba` runs swapped (`_swapped`), derived as the swapped call's own and priced as its walk
        is (`_priced`: the call's own operands, swapped); None where it runs as it is."""
        swapped = self._swapped(ba, target)
        tile = None if swapped is None else self._derived(swapped, target, admits=lambda tile: (
            self._left_fits(ba, tile, target) and tile.block_m <= SWAPPED_ROWS), operands=lambda tile: (
                self._operand_bytes(ba, dataclasses.replace(tile, swapped=True))))
        return None if tile is None else dataclasses.replace(tile, swapped=True)

    def _tile(self, ba, target) -> tiling.Tiles | None:
        # A dense product of fewer rows than a role's (a decode step's) may run swapped: its matrix takes the
        # MMA's rows and its rows the columns, whose unit is narrower, so its tile multiplies no padding rows
        # (CUTLASS's and cuBLAS's swap of A and B; megabake's 4 x 2048 x 2048 product went from 10.0 to
        # 4.7 us swapped, cuBLAS's time, row 1762), derived as the swapped call's own tile, and taken where
        # its walk prices below the unswapped tile's (row 5874: an NVFP4 decode's swap won on wide outputs
        # and lost 25-31% on square and narrow ones, M-EM-26-gh200).
        from .templates.gemm import pricing

        derived = super()._tile(ba, target)
        plain = self._decode_split(ba, derived, target)
        candidates = [] if plain is None else [plain]
        if derived is not None and plain is not None:
            # A dense product's walk at a smaller tile filling the multiprocessors its derived tile leaves
            # idle (`_filling`), each split as its own is, against that tile unsplit: its split filling the
            # wave instead is a candidate beside them. On a GH200 the 4B's 2048 x 2560 x 1024 forward and
            # its input gradient's layout split their 128 x 256 tile in two (32 pair tiles a split, 64 of
            # 66 pairs) and ran 1.44x XLA's dot (M-NG-82u), where its 128 x 128 tile fills the wave
            # unsplit, as the fused forward's did at 1.06x (from 1.71x).
            candidates.extend(self._filling(ba, target, derived, lambda admits: self._decode_split(
                ba, self._derived(ba, target, admits), target)))
        if plain is not None and plain.warpgroups == 1:
            dtype = ba.arguments['tokens'].dtype
            family = pricing.family_of(plain, dtype, target)
            same = {f.name for g in self._groups(ba, target)
                    if any(f.name == plain.family for f in g) for f in g}
            for count in range(pricing.max_programs(family, 1, target), plain.programs, -1):
                alt = self._derived(ba, target, admits=lambda t, s=same: t.family in s, programs=count)
                if (alt is not None and alt.stages >= 1 + (alt_fam := pricing.family_of(
                        alt, dtype, target)).loads_ahead + alt_fam.in_flight
                        and (split := self._decode_split(ba, alt, target)) is not None):
                    candidates.append(split)
        tile = self._swapped_tile(ba, target)
        if tile is not None:
            splits = (1 if ba.arguments['exact_sums'] or self._scaled
                      else pricing.best_splits(self._priced(ba, tile, target), tile.stages))
            split = dataclasses.replace(tile, splits=splits)
            candidates.append(split if splits > 1 and self.takes(ba, split, target) else tile)
        if len(candidates) <= 1:
            return candidates[0] if candidates else None
        return min(candidates, key=lambda each: self._walk_seconds(ba, each, target))

    def _priced(self, ba, tile: tiling.Tiles, target) -> pricing.SplitWalk | None:
        """A decode-sized or dense call's walk at `tile` as its launch walks it (`pricing.gmm_walk`), priced
        (`Walk.priced`): swapped (`Tiles.swapped`), its matrix the rows (`_swapped`) over its depth, the
        call's rows its padded columns; a call of more rows than its groups' row tiles, every row over its
        depth, each group an even share; else each nonempty group's one row tile, its partials the call's
        rows whole to a TMA descriptor's; its operands' bytes and decoded forms the launch's
        (`_operand_bytes`)."""
        from .templates.gemm import pricing, row_tiles

        _, depth, width = self._generated_extents(ba)
        assert depth is not None, "a product's steps run over its depth"
        chained, gather = ba.arguments.get('chained'), ba.arguments.get('gather')
        if layouts := self._families(ba, target):
            _, whole = self._whole_extents(ba, layouts[0])
            # A chained call's depth its products' together, as its launch walks them (`Chained.depth`).
            depth, width = depth if chained else whole.get('depth', depth), whole.get('width', width)
        # The rows its launch walks (`mosaic_gpu.gmm`'s): a gathered call's table's.
        rows = (ba.arguments['tokens'] if gather is None else gather).shape[0]
        groups = ba.arguments['sizes'].shape[0]
        unswapped = dataclasses.replace(tile, swapped=False)
        family = pricing.family_of(unswapped, jnp.bfloat16, target)
        itemsizes, decoded = self._operand_bytes(ba, tile)
        if tile.swapped:
            swapped = self._swapped(ba, target)
            assert swapped is not None, "a swapped tile's call runs swapped"
            columns = swapped.arguments['kernel'].shape[1]
            walk = pricing.gmm_walk(unswapped, family, rows=width, called=None, width=columns, depth=depth,
                                    groups=None)
            operand_bytes = depth * (width * itemsizes[0] + columns * itemsizes[1])
            held, out_width = width, columns
        else:
            dense = bool(ba.arguments.get('dense'))
            walk = pricing.gmm_walk(unswapped, family, rows=rows, called=rows, width=width, depth=depth,
                                    groups=None if dense else groups)
            if groups > 0 and rows > groups * tile.block_m:
                operand_bytes = depth * groups * (-(-rows // groups) * itemsizes[0] + width * itemsizes[1])
                held = rows
            else:
                active = min(groups, rows)
                operand_bytes = depth * active * (tile.block_m * itemsizes[0] + width * itemsizes[1])
                # A decode step's partials hold its rows, a TMA descriptor's whole 8s of them.
                held = axes.whole(rows, row_tiles.TMA_ROWS)
            out_width = width
        return walk.priced(operand_bytes=operand_bytes, held=held, width=out_width,
                           uniform_depth=bool(ba.arguments.get('dense')),
                           stored=_stored_bytes(ba, rows, width), itemsizes=itemsizes,
                           multiprocessors=_multiprocessors(target),
                           step_seconds=pricing.step_seconds(unswapped, target, itemsizes, decoded,
                                                             issued=ba.arguments['tokens'].dtype),
                           bandwidth=target.memory_rate, launch_seconds=target.launch_seconds, target=target,
                           partial_bytes=self._slice_bytes(ba, tile, target))

    def _slice_bytes(self, ba, config: tiling.Tiles, target) -> int:
        """One depth slice's fp32 partials as a split launch at `config` declares them
        (`mosaic_gpu._declared`, `_swapped_launch`), from the call's extents alone (no operand padded): its
        walked rows (a gathered call's table's, else its rows'; `mosaic_gpu._walked_rows`) by its width as
        `_aligned` launches it, or swapped, its width walked as the rows by its rows padded to whole column
        tiles."""
        from .templates.gemm import pricing, row_tiles

        dtype = ba.arguments['tokens'].dtype
        gather = ba.arguments.get('gather')
        rows = ba.arguments['tokens'].shape[0] if gather is None else gather.shape[0]
        width = _matrix_extents(ba)[1]
        if layouts := self._families(ba, target):
            launched = self._aligned_extents(ba, layouts[0], target, config=config)[1]
            if 'width' in launched:
                width = launched['width']
        if ba.arguments.get('scatter') is not None and not config.swapped:
            # A scattered launch declares its partials at the product's rows, unwalked
            # (`mosaic_gpu._declared`'s `stored`).
            return rows * width * 4
        unswapped = dataclasses.replace(config, swapped=False)
        family = pricing.family_of(unswapped, dtype, target)
        if config.swapped:
            return (row_tiles.output_rows(width, unswapped, family, dtype) * axes.whole(rows, config.block_n)
                    * 4)
        return row_tiles.output_rows(rows, unswapped, family, dtype) * width * 4

    def _priced_operands(self, ba) -> Callable | None:
        return functools.partial(self._operand_bytes, ba)

    def _operand_bytes(self, ba, tile: tiling.Tiles) -> tuple[tuple[float, float], tuple]:
        """The bytes an element of the products' left and right operands moves from device memory at `tile`
        (swapped, the matrix the left) and each one's decode (`pricing.step_shared_bytes`): none."""
        tokens, kernel = ba.arguments['tokens'], ba.arguments['kernel']
        rows, matrix = jnp.dtype(tokens.dtype).itemsize, jnp.dtype(kernel.dtype).itemsize
        return ((matrix, rows) if tile.swapped else (rows, matrix)), (None, None)

    def _decode_split(self, ba, tile: tiling.Tiles | None, target) -> tiling.Tiles | None:
        """`tile` with depth splits (`pricing.best_splits`, rows 3622, 483, 5363, 10151)."""
        from .templates.gemm import pricing
        hooks = ba.arguments['hooks']
        if (tile is None or ba.arguments['exact_sums'] or ba.arguments.get('paired') is not None
                or hooks.prologue is not None or hooks.epilogue is not None or self._scaled
                or ba.arguments.get('beside') or ba.arguments.get('chained')
                or pricing.family_of(tile, ba.arguments['tokens'].dtype, target).pairs_product):
            return tile
        dense = bool(ba.arguments.get('dense'))
        if not dense and ba.arguments['tokens'].shape[0] > ba.arguments['sizes'].shape[0] * tile.block_m:
            return tile
        if dense and self.balanced(ba, tile, target):
            return tile
        walk = self._priced(ba, tile, target)
        if walk is None:
            return tile
        best, best_time = tile, walk.seconds(1)
        for stages in range(tile.stages, 1, -1):
            splits = pricing.best_splits(walk, stages)
            if splits <= 1:
                continue
            cand = dataclasses.replace(tile, splits=splits, stages=stages)
            cand_time = walk.seconds(splits)
            if cand_time < best_time and self.takes(ba, cand, target):
                best, best_time = cand, cand_time
        return best

    def _left_fits(self, ba, config: tiling.Tiles, target=None) -> bool:
        """Whether a swapped tile reads `ba`'s matrix as its products' left operand: a matrix lying `[depth,
        width]` is read transposed, whose stage casts to the products' layout in whole row atoms on a family
        reading registers (`Family.transposed_rows`, as the kernel gradient's transposed rows)."""
        from .templates.gemm import pricing

        family = pricing.family_of(config, ba.arguments['tokens'].dtype, target)
        return (ba.arguments['trans_rhs'] or not family.operands_in_registers
                or config.block_k % family.transposed_rows == 0)

    def _swapped(self, ba, target):
        """The dense product `ba` as its swapped tile runs it: its matrix `[width, depth]` the rows, however
        it lies, and its rows a matrix of them, padded to whole column units of every family the target
        runs, read transposed (`mosaic_gpu.gmm`'s `transpose_lhs` where the matrix lies `[depth, width]`).
        None where it runs as it is: a call with hooks, a paired or grouped one, matrices side by side (a
        swapped call's matrix is its products' one left operand), one whose rows fill a role
        (`Family.role_rows`), or one on a family it does not swap on (`_swaps_on`)."""
        families = self._families(ba, target)
        tokens = ba.arguments['tokens']
        if (not families or not all(self._swaps_on(family, tokens.dtype) for family in families)
                or not ba.arguments.get('dense') or ba.arguments['hooks'] != NO_HOOKS
                or ba.arguments.get('paired') is not None or ba.arguments.get('beside')
                or ba.arguments.get('chained')
                or tokens.shape[0] >= min(family.role_rows for family in families)):
            return None
        depth, width = _matrix_extents(ba)
        unit = max(family.column_unit(tokens.dtype) for family in families)
        abstract = functools.partial(jax.ShapeDtypeStruct, dtype=tokens.dtype)
        swapped = self.SWAPPED_OPTIONS
        options = {name: value for name, value in ba.arguments.items()
                   if name not in ('tokens', 'kernel', 'sizes', 'trans_rhs', *swapped)}
        return self.bind(abstract((width, depth)), abstract((1, axes.whole(tokens.shape[0], unit), depth)),
                         ba.arguments['sizes'], **options, trans_rhs=True, **swapped)

    SWAPPED_OPTIONS: ClassVar[dict] = {}
    """The options a swapped call binds beside its orientation (`_swapped`): a packed matrix's
    `packed_rows`."""

    def _swaps_on(self, family: mosaic.Family, dtype) -> bool:
        """Whether a call of `dtype` rows runs swapped on `family` (`_swapped`): its products read their
        operands from registers (warpgroup MMA's, reading shared memory itself, ran its swapped tile 1.606x
        the unswapped one's time on an H100, geomean of 24 decode rows, NS-SWAP2-h100, where mma.sync's ran
        0.48-0.63x on an A100's narrow outputs, NS-SWAP-a100) and the rows are 16-bit."""
        return family.operands_in_registers and jnp.dtype(dtype).itemsize == 2

    def _swapped_launch(self, matrix, tokens, sizes, *, out_dtype: str, interpret: bool, exact_sums: bool,
                        config: tiling.Tiles, target, **matrix_options) -> tuple:
        """A swapped tile's launch (`_swapped`): `matrix` the products' rows times the rows, padded to whole
        column tiles and read transposed, at the tile unswapped, the output transposed back;
        `matrix_options`, how the launch reads the matrix (`transpose_lhs`, a packed one's scales)."""
        from .templates.gemm import mosaic_gpu

        rows = tokens.shape[0]
        padded = jnp.pad(tokens, ((0, -rows % config.block_n), (0, 0)))
        tile = dataclasses.replace(config, swapped=False)
        out = mosaic_gpu.gmm(matrix, padded[None], sizes, tiles=tile, transpose_rhs=True, out_dtype=out_dtype,
                             multiprocessors=self._launched(tile, interpret, target),
                             interpret=INTERPRETED if interpret else False, dense=True, exact_sums=exact_sums,
                             **matrix_options)
        assert isinstance(out, jax.Array), "one output (`out_dtypes` is not passed)"
        return out[:, :rows].T, None

    def _ran(self, ba, config: tiling.Tiles, target) -> tuple:
        """`_Mosaic._ran`: a swapped tile runs the call swapped (`_swapped`), the tile unswapped, on
        `target`; a grouped split's runs write fp32 partials, each at the tile unsplit (`_decode_split`)."""
        ba = self._aligned(ba, target, config=config)
        if not config.swapped:
            if config.splits == 1:
                return ba, config
            return self._partials(ba), dataclasses.replace(config, splits=1)
        swapped = self._swapped(ba, target)
        assert swapped is not None, "a swapped tile is a swappable call's (`legal`)"
        if config.splits > 1:
            swapped = self._partials(swapped)
        return swapped, dataclasses.replace(config, swapped=False, splits=1)

    def _legal(self, ba, config: tiling.Tiles, target) -> bool:
        from .templates.gemm import mosaic_gpu, pricing

        if config.swapped and (self._swapped(ba, target) is None or not self._left_fits(ba, config, target)):
            return False
        # Matrices side by side judged at the tile as derived, its split and swap whole (`_ran` runs a
        # split's runs, and a swapped call, at a tile of neither, which `candidate` then reads).
        if ba.arguments.get('beside') and not self._takes_beside(ba, config, target):
            return False
        if ba.arguments.get('chained') and not self._takes_chained(ba, config, target):
            return False
        # A split is a decode step's (a dense call's, swapped or not, or a grouped one's), each run some
        # steps, its partials within its scratch budget (`pricing.within_split_budget`, a pinned or cached
        # tile's as a derived one's, row 12850), of no exact sums or pair products
        # (`mosaic_gpu._pair_refused`): their runs sum exactly (`mosaic_gpu.gmm`), but an A100's exact input
        # gradient split four ways at 64 x 128 x 32 (six stages, two programs) spilled 24 bytes where its
        # register model held 187 (the GEMM compile gate, EM-G1), its runs' traced steps beside the running
        # sum.
        depth = ba.arguments['tokens'].shape[1]
        if config.splits > 1 and (
                not pricing.within_split_budget(target, config.splits * self._slice_bytes(ba, config, target))
                or ba.arguments['exact_sums'] or self._scaled or ba.arguments.get('paired') is not None
                or ba.arguments['hooks'].prologue is not None or ba.arguments['hooks'].epilogue is not None
                or pricing.family_of(config, ba.arguments['tokens'].dtype, target).pairs_product
                or not mosaic_gpu.split_runs(-(-depth // config.block_k), config.splits)):
            return False
        return super()._legal(ba, config, target)

    def candidate(self, ba, config: tiling.Tiles, target) -> bool:
        # Matrices side by side, or chained products, take a tile of their own (`_takes_beside`,
        # `_takes_chained`), the derivation taking the next.
        return ((not ba.arguments.get('beside') or self._takes_beside(ba, config, target))
                and (not ba.arguments.get('chained') or (self._takes_chained(ba, config, target)
                                                         and self._replays(ba, config, target)))
                and super().candidate(ba, config, target))

    def _replays(self, ba, config: tiling.Tiles, target) -> bool:
        """Whether a chained launch at `config` has its replay (`chained.guarded_walk`: its flagged tiles
        walked again at a narrower column tile, an accumulator a product, `chained.replay_tile`) at a tile the
        launch runs: legal as every tile is (`_Mosaic.legal`: its granularity and the planner's resources), so
        the two geometries are derived and validated before the chained launch is taken, and a call whose
        replay no tile holds takes its products apart (c3b97e20f F2)."""
        from .templates.gemm import pricing
        from .templates.gemm.chained import replay_refusal, replay_tile

        dtype, products = ba.arguments['tokens'].dtype, 1 + len(ba.arguments['chained'])
        if replay_refusal(config, products, pricing.family_of(config, dtype, target), dtype) is not None:
            return False

        def replayed(ba, config, target):
            # The replay's own tile, judged as any tile (its chaining judged at the call's, `_takes_chained`),
            # its own replay none: it flags nothing.
            return super(MosaicGmm, self).candidate(ba, config, target)

        return self._held(ba, replay_tile(config, products), target, replayed)

    def _takes_chained(self, ba, config: tiling.Tiles, target=None) -> bool:
        """Whether `config` joins the call's products end to end (`gmm_call`'s `chained`), as the launch
        refuses them (`mosaic_gpu.chained_refusal`): the call's parts, its swap and its scales among them."""
        from .templates.gemm import pricing
        from .templates.gemm.chained import chained_refusal

        arguments, hooks = ba.arguments, ba.arguments['hooks']
        matrix, transposed = self._streamed_matrix(arguments['kernel'], arguments['trans_rhs'])[:2]
        chained = tuple((rows, self._streamed_matrix(each, arguments['trans_rhs'])[0])
                        for rows, each in arguments['chained'])
        parts = (hooks.prologue, hooks.epilogue, arguments.get('paired'), arguments.get('joined'),
                 arguments.get('gather'), arguments.get('scatter'), arguments.get('first'),
                 arguments['exact_sums'], arguments.get('beside') or None, config.swapped or None,
                 self._scaled or None)
        family = pricing.family_of(config, arguments['tokens'].dtype, target)
        return chained_refusal(arguments['tokens'], matrix, chained, config, family,
                                          transpose_rhs=transposed, parts=parts) is None

    def _takes_beside(self, ba, config: tiling.Tiles, target=None) -> bool:
        """Whether `config` runs the call's matrices side by side (`gmm_call`'s `beside`), as the launch
        refuses them (`mosaic_gpu.beside_refusal`): the call's parts, its swap and its scales among them."""
        from .templates.gemm import mosaic_gpu, pricing

        arguments, hooks = ba.arguments, ba.arguments['hooks']
        widths = tuple(each.shape[1 if arguments['trans_rhs'] else 2]
                       for each in (arguments['kernel'], *arguments['beside']))
        parts = (hooks.prologue, hooks.epilogue, arguments.get('paired'), arguments.get('joined'),
                 arguments.get('gather'), arguments.get('scatter'), config.swapped or None,
                 self._scaled or None)
        family = pricing.family_of(config, arguments['tokens'].dtype, target)
        return mosaic_gpu.beside_refusal(config, family, widths, parts=parts) is None

    def _fwd(self, tokens: jax.Array, kernel: jax.Array, sizes: jax.Array,
             prologue_operands: tuple = (), epilogue_operands: tuple = (), paired: jax.Array | None = None,
             first: jax.Array | None = None, gather: jax.Array | None = None,
             scatter: jax.Array | None = None, joined: jax.Array | None = None, beside: tuple = (),
             chained: tuple = (), *, out_dtype: str,
             trans_rhs: bool, interpret: bool,
             hooks: Hooks = NO_HOOKS, exact_sums: bool = False,
             dense: bool = False, config: tiling.Tiles, return_residuals: bool = False):
        del return_residuals
        return self._forward(tokens, kernel, sizes, prologue_operands, epilogue_operands, paired, first,
                             gather, scatter, joined, beside, chained, out_dtype=out_dtype,
                             trans_rhs=trans_rhs, interpret=interpret, hooks=hooks, exact_sums=exact_sums,
                             dense=dense, config=config, formats={})

    def _forward(self, tokens, kernel, sizes, prologue_operands, epilogue_operands, paired, first, gather,
                 scatter, joined=None, beside: tuple = (), chained: tuple = (), *, out_dtype: str,
                 trans_rhs: bool,
                 interpret: bool, hooks: Hooks, exact_sums: bool, dense: bool, config: tiling.Tiles,
                 formats: dict):
        """`_fwd`'s one forward, every product launch's: the call as the launch runs it, its depth and width
        padded to whole tiles (`_aligned`), its outputs sliced back; `formats` the format operands a
        subclass's binding takes (`MosaicStepScaledGmm`'s step scales, `MosaicMxGmm`'s block scales), passed
        to the mainloop as they are beside the register model its launch states (`_stated`); matrices
        `beside` the kernel (`mosaic_gpu.gmm`'s), whole tiles each (`legal`), their outputs each its own;
        `chained` products (`mosaic_gpu.gmm`'s), each matrix streamed as the kernel and its width padded as
        the call's, their depths whole steps each (`legal`)."""
        target = generation.gpu_target()
        width = kernel.shape[1] if trans_rhs else kernel.shape[2]
        bound = self.bind(tokens, kernel, sizes, prologue_operands, epilogue_operands, paired, first, gather,
                          scatter, joined, tuple(beside or ()), tuple(chained), out_dtype=out_dtype,
                          trans_rhs=trans_rhs, interpret=interpret, hooks=hooks, exact_sums=exact_sums,
                          dense=dense)
        call = self._aligned(bound, target, config=config).arguments  # `_stated` reads `bound`, as `legal`.
        tokens, kernel, paired, hooks = call['tokens'], call['kernel'], call.get('paired'), call['hooks']
        joined = call.get('joined')
        prologue_operands, epilogue_operands = call['prologue_operands'], call.get('epilogue_operands', ())
        if beside:
            # Each as the mainloop streams the kernel (`_streamed_matrix`), its depth padded as the call's.
            formats = {**formats, 'beside': tuple(self._streamed_matrix(matrix, trans_rhs)[0]
                                                  for matrix in call['beside'])}
        if chained:
            # Each product's matrix as the mainloop streams the kernel (`_streamed_matrix`).
            formats = {**formats, 'chained': tuple((rows, self._streamed_matrix(matrix, trans_rhs)[0])
                                                   for rows, matrix in call['chained'])}
        out, residuals = self._launched_call(tokens, kernel, sizes, prologue_operands, epilogue_operands,
                                             paired, first, gather, scatter, joined, out_dtype=out_dtype,
                                             trans_rhs=trans_rhs, interpret=interpret, hooks=hooks,
                                             exact_sums=exact_sums, dense=dense, config=config,
                                             formats={**formats, **self._stated(bound, config, target)},
                                             target=target)
        if beside:
            return out, residuals  # their columns unpadded (`_padded_extents`)
        if hooks.out_forms:
            from .templates.gemm import quantized

            # Each output's columns along its own axes (a transposed reduced one's its first).
            assert isinstance(out, tuple), "forms are a several-output call's (`quantized.forms_of`)"
            return quantized.trimmed(out, hooks.out_forms, None, width), residuals
        return jax.tree.map(lambda each: each[:, :width], out), residuals

    def _streamed_matrix(self, kernel, trans_rhs: bool) -> tuple:
        """The matrix the mainloop streams, whether its blocks lie transposed, and the format operands its
        stages take besides (`mosaic_gpu.gmm`'s): the call's own matrix, as it lies, none; an N-major FP8
        matrix transposed by XLA to the K-major one Hopper's FP8 tensor cores read (no TMA or wgmma
        transposes an 8-bit block), a copy of the matrix a call, where the grouped FP8 forward otherwise had
        no launch but XLA's, 40.0 ms against Triton's broken lowering at an H100's refused-call shape
        (GH200-EM-8c-TRITON)."""
        if eight(kernel.dtype) and not trans_rhs:
            return jnp.swapaxes(kernel, 1, 2), True, {}
        return kernel, trans_rhs, {}

    def _matrix_transposed(self, ba) -> bool:
        # Read from the binding's facts alone, which a derivation binds abstract (`_streamed_matrix`).
        return bool(ba.arguments['trans_rhs']) or eight(ba.arguments['kernel'].dtype)

    def _launched_call(self, tokens, kernel, sizes, prologue_operands, epilogue_operands, paired, first,
                       gather, scatter, joined=None, *, out_dtype: str, trans_rhs: bool, interpret: bool,
                       hooks: Hooks, exact_sums: bool, dense: bool, config: tiling.Tiles, formats: dict,
                       target):
        """`_fwd`'s launch of the call as it runs it (`_aligned`), `formats` its mainloop's keywords."""
        from .templates.gemm import mosaic_gpu

        if config.swapped:
            return self._swapped_launch(kernel[0], tokens, sizes, out_dtype=out_dtype, interpret=interpret,
                                        exact_sums=exact_sums, config=config, target=target,
                                        transpose_lhs=not trans_rhs, **formats)
        matrix, transposed, stages = self._streamed_matrix(kernel, trans_rhs)
        return mosaic_gpu.gmm(tokens, matrix, sizes, first=first, tiles=config, transpose_rhs=transposed,
                              out_dtype=out_dtype, multiprocessors=self._launched(config, interpret, target),
                              interpret=INTERPRETED if interpret else False,
                              prologue_operands=prologue_operands, epilogue_operands=epilogue_operands,
                              dense=dense, paired=paired, joined=joined, exact_sums=exact_sums, gather=gather,
                              scatter=scatter, **stages, **formats, **hooks.kernel_options()), None


@dataclasses.dataclass(frozen=True)
class MosaicTgmm(_Mosaic):
    """`Tgmm` through the template's mainloop (`mosaic_gpu.tgmm`) on a GPU family's bundle or a TPU core's:
    `block_m` x `block_n` tiles of each group's gradient, its rows `block_k` at a time."""

    ROWS: ClassVar[tuple[str, ...]] = ('tokens', 'cotangent')
    KERNEL: ClassVar[str] = tiling.TGMM

    def output_sides(self, ba) -> tuple[int, int]:
        return _gradient_sides(ba)

    EXACT_SUMS: ClassVar[bool] = True
    STAGED_ROWS: ClassVar[bool] = True

    def _stores_group_rows(self, ba, family: mosaic.Family) -> bool:
        """A kernel gradient's tile stores its group's gradient whole, from row 0: no group's row."""
        del ba, family
        return False

    def _allocations(self, ba, config: tiling.Tiles, family: mosaic.Family) -> allocations.Allocations:
        from .templates.gemm import allocations

        return allocations.tgmm_allocations(
            config, family, lhs_dtype=ba.arguments['tokens'].dtype,
            rhs_dtype=ba.arguments['cotangent'].dtype, prologue_axes=ba.arguments['hooks'].prologue_axes,
            prologue_dtypes=tuple(side.dtype for side in ba.arguments['prologue_operands']),
            out_dtype=ba.arguments['out_dtype'], k_major=self.K_MAJOR, step_scaled=self.K_MAJOR,
            unstaged=self.unstaged(ba), interpret=bool(ba.arguments['interpret']),
            gathered=tuple(table is not None for table in ba.arguments.get('gather') or (None, None)),
            whole=allocations.stores_whole(self._generated_extents(ba)[0], config.block_m))

    def _steps(self, ba, config: tiling.Tiles, *, tailed: bool) -> int | None:
        # A dense call's walk states its steps, its rows' whole ones, where no balanced tail splits its last
        # wave and no table gathers its rows (`mosaic_gpu.tgmm`'s `dense`), so its ring holds no more slots
        # than those (`mosaic_sm80._depth`); every other's trips are traced, its ring whole.
        stated = (bool(ba.arguments.get('dense')) and not tailed and ba.arguments.get('gather') is None
                  and ba.arguments.get('scatter') is None)
        return -(-ba.arguments['tokens'].shape[0] // config.block_k) if stated else None

    def _generated_extents(self, ba) -> tuple[int, int | None, int]:
        # A gradient tile's rows are the tokens' width; its steps run over a group's rows, padded to whole
        # steps (`mosaic_gpu.tgmm`).
        return ba.arguments['tokens'].shape[1], None, ba.arguments['cotangent'].shape[1]

    def _depth_unit(self, ba, family: mosaic.Family, dtype) -> int:
        # A tile's rows take whole roles of the depth, but where its last row tile may be partial
        # (`_ragged`): there whole swizzled rows of the output's, which a TMA store's tiled view takes no
        # fewer of ("dimension 1 must have size smaller or a multiple of its tiling 64, but got 200", a
        # 200-deep kernel gradient on sm90 and sm120, the compile gate at c717a2439b4).
        from .templates import swizzling
        from .templates.gemm import row_tiles

        if self._ragged(ba, family):
            return math.lcm(row_tiles.TMA_ROWS, swizzling.swizzle_columns(dtype, swizzling.SWIZZLE_BYTES))
        return family.role_rows

    def _padded_extents(self, ba) -> dict[str, int]:
        if self.K_MAJOR:  # a step-scaled call's operands lie as its scales do: not padded
            return {}
        depth, _, width = self._generated_extents(ba)
        return {'depth': depth, 'width': width}

    def _padded_dims(self, ba) -> list[_PaddedArgument]:
        hooks = ba.arguments['hooks']
        return [('tokens', ba.arguments['tokens'], {1: 'depth'}),
                ('cotangent', ba.arguments['cotangent'], {1: 'width'}),
                ('prologue_operands', ba.arguments['prologue_operands'],
                 _side_dims(ba.arguments['prologue_operands'], hooks.prologue_axes, {'depth': 'depth'}))]

    def _tile(self, ba, target) -> tiling.Tiles | None:
        # The derived tile, split where its output tiles underfill a wave (`_split_tile`). An exact sum splits
        # too, its runs summed exactly and their partials by IEEE adds (`mosaic_gpu.tgmm`): unsplit,
        # Qwen3.5-4B's key kernel gradient ran 2.03-2.06x the tensor cores' split sums on a GH200
        # (W123-gh200, W124-gh200).
        tile = self._split_tile(ba, target)
        # A call whose programs fill less than a wave (its output tiles, each split as deep as its ring
        # allows) takes as long as its busiest program's walk, not its reads a FLOP, which the derived width
        # balances for a full wave: its width narrows while that walk, its partials' passes and their sum's
        # launch take less (`pricing.SplitWalk`). An A100's 64 x 256 gradient over 4096 rows split 16
        # ways at 64 x 128 ran 1.06x its time at 64 x 64 split 11 ways, and four groups' 200 x 100 ones over
        # 1024 rows a group 1.10x unsplit at 64 x 128 against 64 x 64 split 3 ways (M-JS-88-gemm-picks-a100).
        while tile is not None and not self.balanced(ba, tile, target):
            walk = self._priced(ba, tile, target)
            if walk is None or not walk.underfills(tile.splits):
                break
            narrower = self._split_tile(ba, target, lambda each, below=tile.block_n: each.block_n < below)
            if narrower is None:
                break
            walked = self._priced(ba, narrower, target)
            if walked is None or walked.seconds(narrower.splits) >= walk.seconds(tile.splits):
                break
            tile = narrower
        if tile is None:
            return tile
        # A dense walk whose last wave leaves a multiprocessor idle: the least walk of its smaller tiles'
        # that fill them (`_filling`).
        smaller = self._filling(ba, target, tile, lambda admits: self._split_tile(ba, target, admits))
        return min((tile, *smaller), key=lambda each: self._walk_seconds(ba, each, target))

    def _split_tile(self, ba, target, admits: Callable | None = None) -> tiling.Tiles | None:
        """The derived tile for `ba` at `target` (of those `admits` takes, where given), split across depth
        where unsplit underfills a wave and the single-pass split walk (`pricing.best_splits`) prices
        cheaper."""
        from .templates.gemm import pricing

        tile = self._derived(ba, target, admits)
        if tile is None or self.balanced(ba, tile, target) or self._splits(ba, tile, target) == 1:
            return tile
        partials, d = self._partials(ba), ba.arguments['tokens'].dtype
        sliced = self._derived(partials, target, lambda each: (admits is None or admits(each)) and not (
            self._pair_refuses(partials, dataclasses.replace(each, splits=2),
                               pricing.family_of(each, d, target))))
        if sliced is None:
            return tile
        walk = self._priced(ba, sliced, target)
        if (splits := pricing.best_splits(walk, sliced.stages)) == 1:
            return tile
        split = dataclasses.replace(sliced, splits=splits)
        return tile if self._refused(ba, split, target) else split

    def _splits(self, ba, tile: tiling.Tiles, target) -> int:
        from .templates.gemm import pricing

        return pricing.best_splits(self._priced(ba, tile, target), tile.stages)

    def _priced(self, ba, tile: tiling.Tiles, target) -> pricing.SplitWalk | None:
        """The walk `tile` runs the call in (`pricing.tgmm_walk`), split or not, priced (`Walk.priced`): the
        call as a launch at `tile` runs it (`_aligned`), its depth and width padded to whole tiles (a 100-wide
        gradient's 128 columns), its output stored at the call's own dtype, a split's fp32 partials priced by
        their passes (`SplitWalk.passes`)."""
        from .templates.gemm import pricing

        ba = self._aligned(ba, target, config=tile)
        depth, _, width = self._generated_extents(ba)
        tokens, cotangent = ba.arguments['tokens'], ba.arguments['cotangent']
        itemsizes = (tokens.dtype.itemsize, cotangent.dtype.itemsize)
        rows, groups = _rows_of(_TGMMS, ba.args), ba.arguments['sizes'].shape[0]
        whole_steps = bool(ba.arguments.get('whole_steps'))
        # Its steps whole where its runs' are or its operands lie rows-contiguous (`mosaic_gpu.tgmm`'s).
        whole = whole_steps or self.K_MAJOR
        walk = pricing.tgmm_walk(tile, pricing.family_of(tile, jnp.bfloat16, target), rows=depth, width=width,
                                 depth=rows, called=rows, groups=groups, per=None if whole else groups,
                                 bounded=not (bool(ba.arguments.get('dense')) or whole_steps))
        return walk.priced(operand_bytes=rows * (depth * itemsizes[0] + width * itemsizes[1]),
                           held=groups * depth, width=width, uniform_depth=bool(ba.arguments.get('dense')),
                           stored=jnp.dtype(ba.arguments['out_dtype']).itemsize,
                           itemsizes=itemsizes, multiprocessors=_multiprocessors(target),
                           step_seconds=pricing.step_seconds(tile, target, itemsizes, issued=tokens.dtype),
                           bandwidth=target.memory_rate, launch_seconds=target.launch_seconds, target=target,
                           partial_bytes=self._slice_bytes(ba, tile, target))

    def _partials(self, ba):
        """The call `ba` writing fp32 partials, as a split's slices do (`mosaic_gpu.tgmm`): each slice a group
        of its own, so no dense call's; a dense call's slices whole steps from its first row (`whole_steps`),
        their stages read as loaded as its own (`unstaged`)."""
        return self.bind(*ba.args, **{**ba.kwargs, 'out_dtype': 'float32', 'dense': False,
                                      'whole_steps': bool(ba.arguments.get('dense'))})

    def _ran(self, ba, config: tiling.Tiles, target) -> tuple:
        """The call and tile a launch at `config` runs (`_aligned`): a split one's fp32 partials, unsplit."""
        ba = self._aligned(ba, target, config=config)
        if config.splits == 1:
            return ba, config
        return self._partials(ba), dataclasses.replace(config, splits=1)

    def _divides(self, ba, config: tiling.Tiles, target) -> bool:
        from .templates.gemm import pricing

        rows, _, width = self._generated_extents(ba)  # a pair's tile both CTAs' (`pricing.tile_rows`)
        family = pricing.family_of(config, ba.arguments['tokens'].dtype, target)
        whole = (rows % pricing.tile_rows(config, family) == 0
                 or (self._ragged(ba, family) and config.cluster == 1))
        return whole and width % pricing.tile_columns(config, family) == 0

    def _ragged(self, ba, family: mosaic.Family) -> bool:
        # A depth no cooperative tile's rows divide takes a partial last row tile where the family's loads
        # past the depth read zeros (TMA's, `Family.bounded_loads`; row 2295: GPT-OSS's 2880, which held one
        # consumer's 64 x 192 tile alone, 1.79x Triton's time on an H100, where every other model's kernel
        # gradient, a cooperative tile, ran 0.78-0.92 of it, FSCELLS1).
        # A depth some cooperative tile divides keeps its whole tiles.
        from .templates.gemm import mosaic_gpu

        rows, _, _ = self._generated_extents(ba)
        cooperative = family.role_rows * min(family.consumers, tiling.CONSUMERS)
        prologue = ba.arguments['hooks'].prologue
        return (family.bounded_loads and rows % cooperative != 0
                and mosaic_gpu.ragged_rows(rows, prologue=prologue, k_major=self.K_MAJOR))

    def _legal(self, ba, config: tiling.Tiles, target) -> bool:
        from .templates.gemm import pricing

        if config.splits > 1 and (
                self.K_MAJOR
                or pricing.family_of(config, ba.arguments['tokens'].dtype, target).pairs_product
                or not pricing.within_split_budget(target,
                                                   config.splits * self._slice_bytes(ba, config, target))):
            return False
        return super()._legal(ba, config, target)

    def _slice_bytes(self, ba, config: tiling.Tiles, target) -> int:
        """One depth slice's fp32 partials as a split launch declares them (`_partials`: each group's `[depth,
        width]` at the call's whole extents, `_whole_extents`, as `_aligned` pads them; none padded here),
        the bound a pinned or cached split holds as a derived one does (`pricing.within_split_budget`, row
        12850)."""
        del config
        depth, _, width = self._generated_extents(ba)
        if (layouts := self._families(ba, target)) and not self.K_MAJOR:
            whole = self._whole_extents(ba, layouts[0])[1]
            depth, width = whole['depth'], whole['width']
        return ba.arguments['sizes'].shape[0] * depth * width * 4

    def candidate(self, ba, config: tiling.Tiles, target) -> bool:
        """`_Mosaic.candidate` on a family whose products read registers loading its transposed stage in whole
        row atoms of its products (the step, `block_k`, in `Family.transposed_rows`)."""
        from .templates.gemm import pricing

        if not super().candidate(ba, config, target):
            return False
        family = pricing.family_of(config, ba.arguments['tokens'].dtype, target)
        return not (family.operands_in_registers and config.block_k % family.transposed_rows)

    BLOCKS: ClassVar[dict[str, str]] = {'rows': 'block_k', 'depth': 'block_m'}


    def _fwd(self, tokens: jax.Array, cotangent: jax.Array, sizes: jax.Array,
             prologue_operands: tuple = (), gather: tuple | None = None, *, out_dtype: str, interpret: bool,
             hooks: Hooks = NO_HOOKS,
             exact_sums: bool = False, dense: bool = False, config: tiling.Tiles,
             return_residuals: bool = False, whole_steps: bool = False):
        # The call as the launch runs it, its depth and width padded to whole tiles (`_aligned`), its output
        # sliced back. `whole_steps`, a dense call's split runs (`_partials`), as `mosaic_gpu.tgmm`'s.
        from .templates.gemm import mosaic_gpu

        target = generation.gpu_target()
        depth, width = tokens.shape[1], cotangent.shape[1]
        # Its launch's statement read from the call as bound (`_stated` aligns it as the planner does): a
        # receipt's timed tail matches the call's own extents, not its padded ones (train 1544's F1).
        bound = self.bind(tokens, cotangent, sizes, prologue_operands, gather, out_dtype=out_dtype,
                          interpret=interpret, hooks=hooks, exact_sums=exact_sums, dense=dense,
                          whole_steps=whole_steps)
        call = self._aligned(bound, target, config=config).arguments
        out = mosaic_gpu.tgmm(call['tokens'], call['cotangent'], sizes, tiles=config, out_dtype=out_dtype,
                              multiprocessors=self._programs(config, target),
                              interpret=INTERPRETED if interpret else False, prologue=hooks.before(),
                              prologue_operands=call['prologue_operands'], prologue_axes=hooks.prologue_axes,
                              exact_sums=exact_sums, dense=dense, gather=gather, whole_steps=whole_steps,
                              **self._stated(bound, config, target))
        return out[:, :depth, :width], None


def _beside(held: int | None, more: int) -> int | None:
    """A launch's registers `held` with `more` beside them; none where it states none (a TPU core's)."""
    return None if held is None else held + more


def _grown(value, dims: dict | tuple, extents: dict):
    """`value` (an array, a stand-in for one, or a tuple of them, each with its own `dims`) with zeros past
    its own along each dimension `dims` names (by padded axis, `_Mosaic._aligned`) to `extents`."""
    if isinstance(value, tuple) or isinstance(dims, tuple):
        return tuple(_grown(each, each_dims, extents) for each, each_dims in zip(value, dims, strict=True))
    shape = list(value.shape)
    for dim, axis in dims.items():
        shape[dim] = extents[axis]
    if isinstance(value, jax.ShapeDtypeStruct):
        return jax.ShapeDtypeStruct(tuple(shape), value.dtype)
    return jnp.pad(value, tuple((0, size - held) for size, held in zip(shape, value.shape, strict=True)))


def _side_dims(sides: tuple, axes_of: tuple, padded: dict[str, str]) -> tuple:
    """Each side operand's dimensions by padded axis (`_grown`'s `dims`): those along a launch axis `padded`
    maps to one ('depth', or 'columns' to the width)."""
    return tuple({dim: padded[axis] for dim, axis in enumerate(axes) if axis in padded}
                 for side, axes in zip(sides, axes_of, strict=True))


def _prologue_tiled(ba) -> bool:
    """Whether the call's prologue reads a side operand's tile (`mosaic.Family.takes_prologue_tiles`)."""
    from .templates.axes import held as held_axes

    return any(len(held_axes(axes)) > 1 for axes in ba.arguments['hooks'].prologue_axes)


def _multiprocessors(target: generation.GpuTarget) -> int:
    """`target`'s multiprocessors, which the persistent Mosaic GPU launches spread their tiles over."""
    if target.multiprocessors is None:
        raise ValueError(f"{target.generation} states no multiprocessors, which the Mosaic GPU launches read")
    return target.multiprocessors


@dataclasses.dataclass(frozen=True)
class GroupedCase:
    """A grouped product as the grouped selector reads it (`GROUPED`): whether the kernels run on its target
    (`placed`: a GPU of sm80 on, or a TPU; the template's dispatch runs in the branch its platform places),
    whether they see its operands whole (`whole`: no automatic mesh axis splits them,
    `dew.nn.sharding.automatic_axes`), the `product` it declares, its `extents`, its launches bound to it
    (`call`) and the `kind` of call it is (`Kind`, as `gmm_call` and `tgmm_call` state it), which with the
    device's generation is its cell (`DECLARED`)."""

    placed: bool
    whole: bool
    product: Product
    call: base.Call
    kind: Kind
    extents: tuple[int, int, int]
    """Its product's rows, depth and width (`_extents_of`): a kernel gradient's rows the ones it sums over,
    a product's those it walks (`_rows_of`)."""
    paired: bool = False
    """Whether it is several products in one launch (`_compound`): a pair's (`gmm_call`'s `paired`), matrices
    side by side (`beside`) or products chained (`chained`), which Mosaic GPU's launch alone takes."""

    @property
    def gathered(self) -> bool:
        """Whether its rows are gathered from the tokens by a table (`gmm_call`'s `gather`)."""
        return self.kind.gathered

    @property
    def scattered(self) -> bool:
        """Whether its rows land where a table says (`gmm_call`'s `scatter`)."""
        return self.kind.scattered

    def tiled_hooks(self, name: str) -> bool:
        """Whether the launch of this name can run both complete hook programs on its grouped rows."""
        bound = self.call.bound.get(name)
        if bound is None:
            return True
        op, ba = bound
        if not isinstance(op, _GroupedLaunch):
            return True  # a launch no grouped template makes binds no hook of its own
        if not op.tiled_hooks(ba):
            return False
        from .templates.gemm.locality import dense_needs
        if self.kind.dense and dense_needs(ba.arguments['hooks']):
            tile = op.pinned(ba)
            if tile is None:
                return self.call.eligible(name)
            # A pin the hook's span refuses hands the call off; one refused for another reason is the
            # pin's own refusal (`tuning.taken` raises it).
            return op.legal(ba, tile, self.call.target) or op.dense_hook_geometry(ba, tile, self.call.target)
        return True

    @property
    def cell(self) -> tuple[str | None, Kind]:
        """Its cell among `DECLARED`: its target's generation, whose receipts alone time it (one instruction
        family's generations part in speed against their references, `grouped_cells`), and its kind; a
        product a receipt timed whose matrix holds no cell of its own (its winner its kind's route) its
        kind's."""
        name = self.call.target.generation
        if self.kind.matrix is None or (name, self.kind) in DECLARED:
            return name, self.kind
        return name, self.kind._replace(matrix=None, span=None, formed=False, epilogued=False)


_Need = selection.Requirement[GroupedCase]
"""A requirement of a `GroupedCase`."""

SUPPORTS = (
    _Need('capability', lambda case: case.placed, "the kernels need a GPU of sm80 or later", row=INHERENT),
    _Need('placement', lambda case: case.whole,
          "a mesh axis splits the operands, or a shard_map that checks varying axes holds them, and the "
          "kernels see whole arrays", row='ledger 1306'),
    _Need('product', lambda case: case.product.refusal is None, lambda case: case.product.refusal or '',
          row='ledger 1295'),
    _Need('step_sums', lambda case: not (case.product.promoted and generation.tpu(case.call.target)),
          lambda case: f"{case.call.target.generation}'s MXUs add within a step, which no measurement states "
                       "IEEE", row=INHERENT),
    _Need('extents', lambda case: 0 not in case.extents, "the call has no rows, depth or width",
          row=INHERENT),
)
"""What every launch needs of a grouped product: a process that runs it, whole operands, a product the
kernels compute exactly on the target (its declaration's refusal, the target's tensor rate for its
dtype, no step-by-step sums on a TPU, whose launches do not add them apart), and some extent on each axis
(a product of no rows, depth or width has no tile to launch: XLA's program, its sum of nothing)."""


def _launch_kernel(name: str, *measured: _Need) -> selection.Kernel[GroupedCase]:
    """`GROUPED`'s kernel for the launches implementation `name` runs: `SUPPORTS`, then its own
    eligibility for the call (`Template.eligible`), then what the targets measured of it (`measured`, which
    a call naming it overrides)."""
    return selection.Kernel(name, (*SUPPORTS, _Need(
        'locality', lambda case: case.tiled_hooks(name),
        "the grouped hook needs rows or columns outside the launch fragment; run its whole program",
        row='ledger 13734', kind='handoff'), _Need(
        'pair', lambda case: not case.paired or _mosaic_takes(name, case),
        lambda case: f"the {name} launches take no paired product on {case.call.target.generation}, whose "
                     "two products then run apart", row='ledger 2100', kind='handoff'), _Need(
        'tables', lambda case: not (case.gathered or case.scattered) or _mosaic_takes(name, case),
        lambda case: f"the {name} launches read and write no rows through a table on "
                     f"{case.call.target.generation}", row='ledger 1376', kind='handoff'), _Need(
        # Paired or tabled calls no bundle of `name` takes hand on (`pair`, `tables`) before `launch`.
        'launch', lambda case: (((case.paired or case.gathered or case.scattered)
                                 and not _mosaic_takes(name, case)) or case.call.eligible(name)),
        lambda case: f"the {name} launches take no call of these dtypes, widths, side operands or hooks on "
                     f"{case.call.target.generation}", row='ledger 1295'), *measured))


DECLARED_ONLY = _Need('declared', lambda case: DECLARED.get(case.cell, (None,))[0] is CUTLASS,
                      "CUTLASS's launches run on the cells where they measured faster than the template "
                      "(`DECLARED`), and where a call names them", row='bible da64ae5', kind='measured')
"""Keeps CUTLASS off non-declared cells (bible §6)."""

DENSE_MEASURED = _Need('dense', lambda case: not case.kind.dense,
                      "Triton's dense launches measured slower than XLA's dot on every generation timed "
                      "(DENSE1, 10 projections at 8192 tokens: A100 1.735x to 1.947x, H100 1.149x to 1.738x)",
                      row='bible da64ae5', kind='measured')
"""Keeps Triton off dense products where XLA dot is faster."""

IMPLEMENTATIONS = ((MosaicGmm(), MosaicTgmm()), (Gmm(), Tgmm()), (CutlassGmm(), CutlassTgmm()))
"""Grouped implementations in `GROUPED` order: `(gmm, tgmm)` pairs."""

_GMMS = tuple(product for product, _ in IMPLEMENTATIONS)
_TGMMS = tuple(gradient for _, gradient in IMPLEMENTATIONS)


def _mosaic_takes(name: str, case: GroupedCase) -> bool:
    """Whether `name` (Mosaic GPU) has a family bundle taking `case` whole (paired and/or tabled)."""
    bound = case.call.bound.get(name)
    if name != MosaicGmm.name or bound is None:
        return False
    op, ba = bound
    return isinstance(op, _Mosaic) and bool(op._families(ba, case.call.target))


class Apart:
    """`launched`'s sentinel for paired products no launch takes whole (`gemm._apart`)."""

    name = 'apart'


APART = Apart()

MOSAIC = _launch_kernel(MosaicGmm.name)
TRITON = _launch_kernel(Gmm.name, DENSE_MEASURED)
"""Triton's launches, off the dense products the template's launches cannot run (`DENSE_MEASURED`)."""
CUTLASS = _launch_kernel(CutlassGmm.name, DECLARED_ONLY)
"""CUTLASS's launches, on their declared cells alone (`DECLARED_ONLY`)."""
XLA = selection.Kernel[GroupedCase]('xla', (), generic=True)

PRODUCTS_APART = selection.Kernel[GroupedCase](
    APART.name, (_Need('single', lambda case: case.paired, "the call is one product", row=INHERENT),),
    generic=True)
"""A paired call's or products' in one launch: each product its own call (`APART`), the launches that take
each its own."""


def _declared() -> dict[tuple[str | None, Kind], tuple[selection.Kernel[GroupedCase], str]]:
    """`DECLARED`, from the receipts that hold its cells (`grouped_cells`): each scoreboard's kinds
    (`SCOREBOARDS`), the template's only where every product a receipt timed of that kind is at parity
    (none lagging, `Timing.winner`, whichever receipt timed it), the A10's and L4's (`BEHIND`), the A100's
    grouped forward (`M_EM_2`), products in one launch timed apart (`TOGETHER`), and every product a receipt
    timed (`grouped_cells.timings`, the one record its recognition reads too: a TPU v5e's among them) where
    its winner is not its kind's route."""
    cells: dict[tuple[str | None, Kind], tuple[selection.Kernel[GroupedCase], str]] = {}
    lagging, timed = {}, timings()
    for timing in timed:
        if timing.winner == REFERENCE:
            lagging.setdefault((timing.generation, timing.made), timing)
    for board in SCOREBOARDS:
        for made in board.times:
            if board.winner(made) == REFERENCE:
                cells[board.generation, Kind(dense=True, made=made)] = (XLA, board.why(made))
            elif (witness := lagging.get((board.generation, made))) is not None:
                fewest, most = witness.timed.span
                cells[board.generation, Kind(dense=True, made=made)] = (XLA, (
                    f"{board.why(made)}; but its {witness.matrix[0]} x {witness.matrix[1]} product at "
                    f"{fewest}-{most} rows lags: {witness.evidence}"))
    for name, receipt in BEHIND.items():
        for made in (Made.FORWARD, Made.INPUT_GRADIENT, Made.KERNEL_GRADIENT):
            cells[name, Kind(dense=True, made=made)] = (XLA, receipt)
    cells['sm80', Kind(dense=False, made=Made.FORWARD)] = (CUTLASS, M_EM_2)
    for receipt in TOGETHER:
        for matrix in receipt.timed.matrices:
            cells[receipt.generation, Kind(dense=True, made=receipt.made, together=True, matrix=matrix,
                                           span=receipt.timed.span)] = (
                {MOSAIC.name: MOSAIC, APART.name: PRODUCTS_APART}[receipt.winner], receipt.evidence)
    routes = {TEMPLATE: MOSAIC, REFERENCE: XLA}
    for timing in timed:
        kind = XLA if (timing.generation, Kind(dense=True, made=timing.made)) in cells else MOSAIC
        if routes[timing.winner] is not kind:
            cells[timing.generation, Kind(dense=True, made=timing.made, matrix=timing.matrix,
                                          formed=timing.formed, epilogued=timing.epilogued,
                                          span=timing.timed.span)] = (
                routes[timing.winner], timing.evidence)
    return cells


DECLARED = _declared()
"""The grouped GEMM's declared cells (`selection.Op.declared`), where a route measured faster than the
template's default on a generation, each with its receipt (owner, bible da64ae5; "whatever is the
best/fastest remains the route until our templates catch up", ops 361caffc; bible §6 2026-11-24: "templates
should replace ref routes on parity"): (device generation, kind of call) to (that route's kernel, the
receipt). A kind takes the template once every product any receipt timed of it is at parity, whole
(`grouped_cells.Scoreboard`: the template matching or beating the best kernel at every shape it serves,
kernel-templates.md §1), and a generation no receipt timed takes the template; on a kind XLA keeps, a product
of a matrix a receipt timed (`MEASURED`) at parity over its rows is the template's, a cell of its own, and
any other its kind's (`GroupedCase.cell`). The list shrinks as the template climbs.
A cell's route holds no more of a step's memory than the template's: each product's reverse mode returns
its rows' cotangent only with its kernel gradient formed (`derivatives.with_gradients_formed`, row 6027),
whichever route forms it (tests/test_declared_cells_memory.py). Nothing is ranked at runtime. A
call the template cannot run (its legality) takes the next route in `GROUPED`'s order, which is no cell of
this list."""

GROUPED: selection.Op[GroupedCase] = selection.Op(generation.Choice.GROUPED_MATMUL, (
    MOSAIC, TRITON, CUTLASS, PRODUCTS_APART, XLA), declared=DECLARED)
"""The grouped selector, in a fixed order, the template first (owner, bible da64ae5): Mosaic GPU's launch
where it takes the call, the TPU's launch on a TPU, Triton's where they refuse, else XLA's program, but a
declared cell runs its old route (`DECLARED`); CUTLASS's launches on their declared cells and by name
alone (`DECLARED_ONLY`). Every implementation shares the template's signature, so each binds the call's
own arguments, `_GMMS`' for a product, `_TGMMS`' for a kernel gradient."""


@tuning.one_call
def grouped_case(launches, arguments, options, *, product: Product, whole: bool) -> GroupedCase:
    """The `GroupedCase` of `launches` called with `arguments` and `options` (`gmm_call`, `tgmm_call`),
    its kind of call as they state it: a kernel gradient (exactly summed or not) from `tgmm_call`'s
    launches, an input gradient or a forward from `gmm_call`'s, dense or grouped; and whether the kernels
    run on its target (`placed`): a TPU's, or a CUDA GPU's from compute capability 8.0
    (`generation.BF16_GPU`, JAX's bound for its Pallas lowerings: a T4 fails to compile them), never a
    CPU's (a CPU process interprets a GPU's only as the GPU it states, `generation.assumed`)."""
    if launches is _TGMMS:
        made = Made.EXACT_KERNEL_GRADIENT if options['exact_sums'] else Made.KERNEL_GRADIENT
    else:
        made = Made.INPUT_GRADIENT if options['trans_rhs'] else Made.FORWARD
    # An FP8 call's cells are its own: `DECLARED`'s receipts timed 16-bit products, and XLA's dot of FP8
    # operands sums narrower than the FP8 contract holds (row 1625), so the template takes them by default.
    fp8 = any(eight(argument.dtype) for argument in arguments[:2])
    # A gathered call's cells are its own: no old route reads gathered rows, nor did a receipt time one. A
    # kernel gradient's tables (`tgmm_call`'s) are its fifth argument, a product's (`gmm_call`'s) its eighth.
    tabled = 4 if launches is _TGMMS else 7
    gathered = len(arguments) > tabled and arguments[tabled] is not None
    scattered = launches is not _TGMMS and len(arguments) > 8 and arguments[8] is not None
    call = base.call(launches, *arguments, **options)
    matrix = _matrix_of(launches, arguments) if options['dense'] else None
    extents = _extents_of(launches, arguments, options)
    rows = extents[0]
    # A left operand a prologue forms (a norm's, fused by the algebra's recognition) is a cell of its own
    # where a receipt timed it formed, and an output an epilogue writes where one timed it so (M-AL-7);
    # elsewhere it is its matrix's cell as any call's (train 977 F1: the 4B's normed projections keep the
    # template FOUR_B's receipts measured).
    name = call.target.generation

    arithmetic = jnp.dtype(arguments[0].dtype).name
    stored = jnp.dtype(options['out_dtype']).name

    def timed(*, formed: bool = False, epilogue: tuple | None = None) -> Timed | None:
        """The receipt timing this product's matrix over its rows in its arithmetic and output dtype, formed
        or not, through an epilogue computing `epilogue` or none, None where none did."""
        return None if matrix is None else next(
            (timed for timed in MEASURED.get((name, made, formed, epilogue is not None), ())
             if timed.holds(matrix, rows, arithmetic, stored, epilogue)), None)

    hooks = options['hooks']
    formed_by = timed(formed=True) if hooks.prologue is not None else None
    # Products side by side, paired or chained are one launch's, a cell of their own, keyed by their joined
    # matrix where a receipt timed it (`TOGETHER`), whatever their first matrix's.
    compound = _compound(call)
    together = _together(compound, matrix)
    # An epilogue a receipt timed on one product's rows as given (`EPILOGUED`), as the epilogue states it
    # (`stated_consumers`), the product's own bf16 arithmetic (not an fp32 product's parts' probe): a formed
    # call's, a pair's and several products' no cell of theirs.
    stated = stated_consumers(hooks.epilogue)
    epilogued_by = (timed(epilogue=stated) if stated is not None and hooks.prologue is None
                    and compound is None and product.compute == jnp.dtype(jnp.bfloat16) else None)
    if together is not None:
        # Of the arithmetic the receipt timed: its operands' dtype too (base review b68fc2382 F4: an fp16
        # chain inherited the bf16 win).
        found = next((receipt.timed for receipt in TOGETHER if receipt.timed.holds(together, rows, arithmetic)
                      and (receipt.generation, receipt.made) == (name, made)), None)
        matrix_of = together if found is not None else None
    else:
        found = next((each for each in (formed_by, epilogued_by) if each is not None), None) or timed()
        matrix_of = matrix if found is not None else None
    kind = Kind(bool(options['dense']), made, fp8=fp8, gathered=gathered, scattered=scattered,
                matrix=matrix_of, formed=formed_by is not None, epilogued=epilogued_by is not None,
                together=together is not None, span=None if found is None else found.span)
    cuda = generation.capability(call.target.generation)
    floor = cuda is not None and cuda[0] * 10 + cuda[1] >= generation.BF16_GPU
    placed = generation.tpu(call.target) or floor
    # A pair, matrices side by side or chained products: Mosaic GPU's launch alone takes them
    # (`_mosaic_takes`).
    return GroupedCase(placed, whole, product, call, kind, extents, paired=compound is not None)


def stated_consumers(epilogue) -> tuple | None:
    """The consumers an epilogue states it computes (`hooks.StatedEpilogue`, `fused_gemm`'s, as a launch takes
    it, `tuning.Prepared`'s source), None where it states none: no hook is traced to read them."""
    from . import tuning

    source = epilogue.source if isinstance(epilogue, tuning.Prepared) else epilogue
    return source.consumers if isinstance(source, StatedEpilogue) else None


def _compound(call) -> tuple[str, tuple] | None:
    """Where `call` is several products in one launch, its form and its further products, as its launches
    bind them: `beside`, matrices side by side; `chained`, `(rows, matrix)` products over joined depths;
    `paired`, a pair's second matrix (`gmm_call`'s), alone; else None. Read once a case, for its cell
    (`_together`) and its launches (`GroupedCase.paired`)."""
    for _, bound in call.bound.values():
        for form in ('beside', 'chained'):
            if others := bound.arguments.get(form):
                return form, tuple(others)
        if (paired := bound.arguments.get('paired')) is not None:
            return 'paired', (paired,)
    return None


def _together(compound: tuple[str, tuple] | None, matrix: tuple[int, int] | None) -> tuple | None:
    """Where a call is products side by side or chained (`compound`, `_compound`'s), their geometry as a
    receipt keys it (`TOGETHER`): the launch's form (`beside`, matrices side by side; `chained`, products over
    joined depths), the first's `matrix`'s shared extent (`_matrix_of`: `[in, out]`; 0 where it is no dense
    product's) and each product's own width in the launch's order, the replay's widths reading them so (base
    review a1ad2b4ca F4: a sum of widths aliased two products and three); else None (a pair's is one
    product's cell)."""
    if compound is None or compound[0] == 'paired':
        return None
    form, others = compound
    depth, width = matrix or (0, 0)
    matrices = others if form == 'beside' else tuple(each for _, each in others)
    return form, depth, (width, *(each.shape[-1] for each in matrices))


def _matrix_of(launches, arguments) -> tuple[int, int]:
    """A dense product's matrix as it lies (`Kind.matrix`): a forward's kernel `[1, in, out]`, its input
    gradient's the same matrix read transposed, its kernel gradient's output (its rows' width by its
    cotangent's), one tuple for a projection's three products."""
    if launches is _TGMMS:
        return arguments[0].shape[1], arguments[1].shape[1]
    return tuple(arguments[1].shape[1:])


def _extents_of(launches, arguments, options) -> tuple[int, int, int]:
    """A call's product's rows, depth and width (`GroupedCase.extents`): a product's walked rows
    (`_rows_of`), its tokens' depth and its matrix's width; a kernel gradient's summed rows, its tokens'
    and its cotangent's columns."""
    rows = _rows_of(launches, arguments)
    if launches is _TGMMS:
        return rows, arguments[0].shape[1], arguments[1].shape[1]
    kernel = arguments[1]
    return rows, arguments[0].shape[1], kernel.shape[1 if options['trans_rhs'] else 2]


def _rows_of(launches, arguments) -> int:
    """The rows a call's product walks: its tokens', or its gather table's where it gathers its tokens (a
    kernel gradient's tokens' table, else its cotangent's, the tokens then whole)."""
    if launches is _TGMMS:
        tables = (arguments[4] if len(arguments) > 4 else None) or (None, None)
        return next((table for table in tables if table is not None), arguments[0]).shape[0]
    return (arguments[7] if len(arguments) > 7 and arguments[7] is not None else arguments[0]).shape[0]


def _output_launch(call, route, arguments, options
                   ) -> tuple[generation.Route, Callable | selection.Kernel[GroupedCase]]:
    """Only public, grouped epilogues enter here, after the normal capability and pin decisions.
    Use the chosen binding's prepared epilogue, restricted; the restricted launch reads its own exact pin
    (none is matched on the unbound epilogue, row 15303). All prologue arguments and route previews are
    intact."""
    from .templates.gemm.locality import epilogue_restriction

    implementation, ba = call.bound[route.kernel]
    checked = epilogue_restriction(ba)
    if checked is None:
        if implementation.pinned(ba) is not None:
            implementation.taken(ba)
        why = selection.Refusal('epilogue domain', 'the epilogue needs the whole grouped output',
                                'ledger 13734', 'handoff')
        return dataclasses.replace(route, kernel='xla', refusal=why), XLA
    # Both emitters already store the epilogue of a zero accumulator past the groups.
    hooks = options['hooks']
    if checked is not ba.arguments['hooks'].epilogue:
        # A restriction restores the squeezed side dimensions itself (`locality.RowProgram`).
        hooks = dataclasses.replace(hooks, epilogue=checked, epilogue_broadcast=())
    # The restricted launch reads its own exact pin, keyed by the program it emits (row 15303).
    options = {**options, 'hooks': hooks}
    return route, functools.partial(implementation, *arguments, **options)


def launched(launches, arguments, options, *, product: Product, whole: bool,
             selected: generation.Route | None = None, visible_epilogue: bool = False):
    """The launch of `launches` that runs the call (`arguments`, `options`) as `GROUPED` selects it,
    ready to call, `APART` where a paired call runs apart, `XLA` where the hook needs the complete call
    with its original row tables, or None where the usual transport retry or XLA program takes it:
    on the call's target, a CPU process's own (whose
    kernels run nowhere, so XLA's program takes every call and a kernel `generation.chosen` names raises)
    or the GPU it states (`generation.assumed`). Every branch insists on a named kernel. `selected`, the
    route a caller's own selection of this call found unreported (a reverse pass's one launch for several
    products, `gemm_route._one_launch`): taken and reported as it is, the call selected once (row 8735)."""
    case = grouped_case(launches, arguments, options, product=product, whole=whole)
    # A caller's route is taken as it found it unless it names a launch its operands' placement refuses
    # (`whole`; a preview of their shapes alone, row 13724): the call is then selected again as it lies.
    if selected is None or (not whole and selected.kernel not in ('xla', APART.name)) or (
            selected.kernel in case.call.bound and not case.tiled_hooks(selected.kernel)):
        selected = selection.decided(GROUPED, case)
    finish = None
    if visible_epilogue and selected.kernel in ('mosaic', 'triton'):
        selected, finish = _output_launch(case.call, selected, arguments, options)
    route = generation.published(selected)
    if (collected := _cache.KERNEL_WEIGHED.value) is not None:
        collected.found.append((case.call, route.kernel))
    if finish is not None:
        return finish
    if route.kernel == APART.name:
        return APART
    if route.kernel == 'xla':
        # A hook no tiled launch takes runs on the complete call, its original row tables kept (row 13734).
        untiled = any(name in case.call.bound and not case.tiled_hooks(name) for name in ('mosaic', 'triton'))
        return XLA if untiled else None
    implementation, bound = case.call.bound[route.kernel]
    return functools.partial(implementation, *bound.args, **bound.kwargs)


class _Weighed:
    """The calls a `weighed` block collected; hashed by identity, as `dew._cache.KERNEL_WEIGHED` keys on
    it."""

    def __init__(self) -> None:
        self.found: list[tuple[base.Call, str]] = []


@contextlib.contextmanager
def weighed() -> Iterator[list[tuple[base.Call, str]]]:
    """Each call traced in the block that `launched` selects for, in order, as its templates' bindings
    (`base.Call`) and the launch it selected (a template's name, 'xla' or `APART`'s): what a pass weighing a
    region reads of the launches it would make (`fused_gemm.analysis`), whether or not they are built. A
    fresh collection JAX keys its traces on (`dew._cache.KERNEL_WEIGHED`), so a product traced before traces,
    and is weighed, again: under JAX 0.12.1.post8 a fusion pass's bare product, cached from its first trace,
    weighed nothing, its residency left unjudged (test_algebra_fusion's neighbour costing a program)."""
    collected = _Weighed()
    with _cache.KERNEL_WEIGHED(collected):
        yield collected.found


def gmm_call(tokens, kernel, sizes, prologue_operands: tuple = (), epilogue_operands: tuple = (),
             paired: jax.Array | jax.ShapeDtypeStruct | None = None, first: jax.Array | None = None,
             gather: jax.Array | None = None, scatter: jax.Array | None = None,
             joined: jax.Array | None = None, beside: tuple = (), chained: tuple = (), *, out_dtype,
             trans_rhs: bool, hooks: Hooks = NO_HOOKS, interpret: bool, promoted: bool = False,
             dense: bool = False) -> tuple:
    """The launches, arguments and options of each group's rows of `tokens` times its matrix of `kernel`,
    both of one dtype, with the template's hooks (`gemm.gemm`). `promoted`,
    the declared product's (`templates.product.Product`), adds each depth step's partial apart
    (`exact_sums`); `dense`, one group of every row (a dense product), the plain tiled kernel where Triton
    runs it; `paired`, a second matrix of `kernel`'s shape multiplied by the same rows (Mosaic GPU's
    launch alone takes it); `first`, an int32 scalar, the matrix of `kernel`, a stack of more matrices
    than `sizes` has groups, that the first group reads, group `g` reading `first + g` where it lies (a
    banked layer's experts, `gemm.gemm`'s `layer`); `gather`, int32 `[rows]`, the rows of `tokens` the
    product's rows are, in order (a mixture of experts' tokens read where they lie, row 1376); `scatter`,
    int32 `[rows]` a permutation, the output row each product row lands at (its slots written in token
    order); Mosaic GPU's launch alone takes either; `joined`, rows of `tokens`' shape that `paired` multiplies
    into the one product (`mosaic_gpu.gmm`'s `joined`: a paired product's input gradient, row 6783);
    `beside`, matrices of `kernel`'s groups and depth side by side with it, each its own output (Mosaic
    GPU's launch alone takes them: `mosaic_gpu.gmm`'s `beside`, row 6794); `chained`, further `(rows,
    matrix)` products summed with it over their contractions joined end to end (Mosaic GPU's launch alone:
    `mosaic_gpu.gmm`'s `chained`, a multi-matrix input gradient, row 8282)."""
    optional = (paired, first, gather, scatter, joined, tuple(beside) or None,
                tuple(map(tuple, chained)) if chained else None)
    last = max((place for place, value in enumerate(optional) if value is not None), default=-1)
    arguments = (tokens, kernel, sizes, tuple(prologue_operands), tuple(epilogue_operands),
                 *optional[:last + 1])
    options = {'out_dtype': jnp.dtype(out_dtype).name, 'trans_rhs': trans_rhs, 'hooks': hooks,
               'interpret': interpret, 'exact_sums': promoted, 'dense': dense}
    return _GMMS, arguments, options


def tgmm_call(tokens, cotangent, sizes, prologue_operands: tuple = (), gather: tuple | None = None, *,
              out_dtype, hooks: Hooks = NO_HOOKS, interpret: bool, promoted: bool = False,
              dense: bool = False) -> tuple:
    """The launches, arguments and options of each group's rows of `tokens` transposed times its rows of
    `cotangent`, both of one dtype, with the template's prologue
    (`gemm.gemm_t`); `promoted` and `dense` as `gmm_call`'s; `gather`, a table for either operand
    (`(tokens_table, cotangent_table)`, int32 `[rows]` or None), that operand's rows at its entries
    (`gmm_call`'s `gather`: a mixture of experts' tokens and a scattered product's cotangent, read where
    they lie), Mosaic GPU's launch's alone."""
    arguments = (tokens, cotangent, sizes, tuple(prologue_operands),
                 *(() if gather is None else (tuple(gather),)))
    options = {'out_dtype': jnp.dtype(out_dtype).name, 'hooks': hooks, 'interpret': interpret,
               'exact_sums': promoted, 'dense': dense}
    return _TGMMS, arguments, options
