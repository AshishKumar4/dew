"""Dew: the grouped product's Mosaic launches (`MosaicGmm`, `MosaicTgmm`), `grouped_matmul`'s: the GEMM
template's Pallas Mosaic kernels (`templates.gemm.mosaic_gpu`) on their instruction family's bundle, a
GPU's or a TPU core's (`templates.mosaic_tpu.MXU`), each config the one it derives from facts."""

from __future__ import annotations

import abc
import dataclasses
import functools
import math
from collections.abc import Callable
from typing import TYPE_CHECKING, ClassVar

import jax
import jax.numpy as jnp

from dew.nn.kernels.templates import axes

from . import generation, targets, tuning
from .grouped_launch import INTERPRETED, _gradient_sides, _GroupedLaunch, _product_sides, walked_rows
from .templates import copies
from .templates.gemm import tiling
from .templates.gemm.hooks import NO_HOOKS, Hooks
from .templates.product_modes import eight

if TYPE_CHECKING:
    from .templates import cost, mosaic, resources, tail as tail_of
    from .templates.gemm import allocations, derivation, pricing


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


def _hook_work(hooks: Hooks, name: str, family: mosaic.Family) -> cost.Work | None:
    """One value's work of `hooks`' prologue or epilogue (`name`) as a kernel on `family` runs it: its program
    traced at the tile its launch's key traces it at (`grouped_launch.hook_operands`: `TRACED_TILE`, an
    epilogue's widened to whole runs of a narrowed output, `epilogue_extent`) counted as a kernel body's is
    (`emission.emitted`, its special functions in the family's forms, `hooks.hook_forms`), over the tile's
    values; None where it has none or none a tile calls (a grouped epilogue its route has not bound). Counted
    once a kernel call's making (`tuning.once_a_call`), the hooks held no longer: a bound prologue's meaning
    holds its trace's values (`gemm._PROLOGUE_MEANINGS`), which a table past the call would keep."""
    if getattr(hooks, name) is None:
        return None
    return tuning.once_a_call(hooks, ('hook work', name, family),
                              lambda: _counted_hook_work(hooks, name, family))


def _counted_hook_work(hooks: Hooks, name: str, family: mosaic.Family) -> cost.Work | None:
    """`_hook_work`'s count."""
    from dew.nn import programs

    from .grouped_launch import epilogue_extent, hook_operands
    from .templates import cost, emission
    from .templates.gemm.hooks import hook_forms
    from .templates.gemm.locality import tile_callable
    from .templates.hooks import TRACED_TILE

    if not tile_callable(getattr(hooks, name)):
        return None
    epilogue = name == 'epilogue'
    hook = hooks.after() if epilogue else hooks.before()
    assert callable(hook), name
    operands = hook_operands(hook, hooks.epilogue_axes if epilogue else hooks.prologue_axes,
                             hooks.epilogue_dtypes if epilogue else hooks.prologue_dtypes,
                             hooks.accumulators if epilogue else 1,
                             epilogue_extent(hooks) if epilogue else TRACED_TILE)
    # Traced in no mesh, as a launch's key traces it (`tuning.program`): a hook computes tile by tile.
    with programs.meshless():
        jaxpr = jax.make_jaxpr(lambda *values: hook(*values))(*operands).jaxpr
    rows, columns = operands[0].shape
    if not rows * columns:
        return None  # a dense hook's tile of a call of no rows (`dense_hook_shape`): no value's work
    work = emission.emitted(jaxpr, 1, None, forms=hook_forms(family)).fixed
    return cost.repeated(work, 1 / (rows * columns))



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
    `out_forms`): `MosaicGmm`'s; a kernel gradient's (`mosaic_tgmm.tgmm`) none."""
    config_cls: ClassVar[type[tiling.Tiles]] = tiling.Tiles

    def _operand_dtype(self, ba):
        """The dtype the call's products multiply in, which names its families (`pricing.family_of`): its
        rows', or bf16 where the launch forms an fp32 product's parts (`_formed`)."""
        return jnp.dtype(jnp.bfloat16) if self._formed(ba) is not None else ba.arguments['tokens'].dtype

    def _formed(self, ba) -> int | None:
        """The bf16 parts the launch multiplies each operand as (`mosaic_gpu.formed_count`): an exactly summed
        fp32 product's (not a kernel gradient's, `STAGED_ROWS`); None for any other call."""
        from .templates.gemm import mosaic_gpu

        call = ba.arguments
        if self.STAGED_ROWS or call.get('kernel') is None:
            return None
        return mosaic_gpu.formed_count(call['tokens'].dtype, call['kernel'].dtype,
                                       bool(call.get('exact_sums')))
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
    CLAIMS: ClassVar[bool] = True
    """Whether its launch schedules a claimed tile through its grid and `persist` (`Tiles.claimed`,
    `mosaic_gpu.gmm`'s); else a fixed wave of programs walks its tiles, a claimed tile refused (the kernel
    gradient's, `mosaic_tgmm.tgmm`)."""

    def eligible_tile(self, ba, target) -> tiling.Tiles | None:
        """The tile the launch takes the call at on `target` (`derived`), None where it takes no tile or the
        call is none it can run (`_capable`): what `eligible` asks, derived once."""
        return self.derived(ba, target) if self._capable(ba, target) else None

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
        128 x 128 mma.sync tile, its registers merging past the 255 and within them unbalanced, ran near
        cuBLAS's time on four dense products where the 192 x 64 tile the merge left its derivation ran far
        behind (row 5271)."""
        return self._balancing(ba, config, generation.gpu_target() if target is None else target) is not None

    def _tail(self, ba, config: tiling.Tiles, target,
              planned: tuple | None = None) -> tuple[int | None, tail_of.Tail | None]:
        """A consumer thread's registers at `config` and its balanced `Tail` plan (or None); `planned`, the
        call as `config` runs it where its caller holds it (`_ran`)."""
        planned = self._ran(ba, config, target) if planned is None else planned
        if (balanced := self._balancing(ba, config, target, planned)) is not None:
            return balanced[1], balanced[0].tail
        return self._registers(*planned, merging=False, target=target), None

    def _balancing(self, ba, config: tiling.Tiles, target,
                   planned: tuple | None = None) -> tuple[tail_of.Quote, int | None] | None:
        """The balanced tail the launch at `config` takes, quoted (`_tail_plan`), and a consumer thread's
        registers merging it, where they hold (`_holds`), else None: none for a swapped or split tile, which
        balances none, and none asked of the register model where no tail is planned (a priced walk deducts
        the tail's saving, `pricing.Walk.priced`'s `tail`); `planned`, the call as `config` runs it
        (`_ran`)."""
        from .templates.gemm import pricing

        # Asked before the call is aligned to the tile (`_ran`), which pads an unaligned operand.
        if config.swapped or config.splits > 1 or not pricing.merges(
                config, self._operand_dtype(ba), dense=self._merging_dense(ba), target=target):
            return None
        ran, tile = self._ran(ba, config, target) if planned is None else planned
        plan = self._tail_plan(ba, ran, tile, target)
        if plan is None:
            return None
        merging = self._registers(ran, tile, merging=True, target=target)
        return (plan, merging) if self._holds(ran, tile, merging, target) else None

    def _merging_dense(self, ba) -> bool:
        """Whether `ba` is one product whose last wave a balanced tail may split (`pricing.merges`' `dense`):
        a dense call's, no second matrix paired with it or beside it, no scales its steps read."""
        return self._walks_alone(ba, chained=True) and not ba.arguments.get('beside')

    def _planned_tail(self, ba, config: tiling.Tiles, target) -> tail_of.Quote | None:
        """The balanced tail the launch at `config` takes, quoted (`_balancing`), whose saving its priced walk
        deducts (`pricing.Walk.priced`'s `tail`)."""
        balanced = self._balancing(ba, config, target)
        return None if balanced is None else balanced[0]

    def _tail_programs(self, ba, config: tiling.Tiles, target) -> int:
        return (self._programs(config, target) if self.STAGED_ROWS
                else self._launched(config, bool(ba.arguments['interpret']), target))

    def _plain(self, ba) -> bool:
        """Whether the launch's walk is plain (`allocations.parts_staged`: its stages read as loaded, summed
        by its tensor cores, stored once each, its outputs its products), so its tile stages its streamed
        block in parts (`_parts`); a launch of a form that takes them states it."""
        del ba
        return False

    def _parted(self, ba):
        """The dtype of the block a plain walk's tile stages in parts (`allocations.parts_staged`): the
        matrix's."""
        return ba.arguments['kernel'].dtype

    def _parts(self, ba, config: tiling.Tiles, family: mosaic.Family) -> tuple[int, int] | None:
        """The column parts the launch at `config` on `family` stages its block in
        (`allocations.parts_staged`, `_parted`'s) where its walk is plain (`_plain`); None where it stages it
        whole. Its kernel's and its planner's allocations alike (`_allocations`)."""
        from .templates.gemm import allocations

        if not self._plain(ba):
            return None
        return allocations.parts_staged(family, config, self._parted(ba), plain=True)

    def _tail_plan(self, ba, ran, config: tiling.Tiles, target) -> tail_of.Quote | None:
        """The balanced tail of the call as it runs (`ran`, aligned to its tiles) at `config`, quoted, or None
        (`pricing.dense_tail`): its grid and workspace from the aligned extents, a receipt's timed tail (a
        kernel gradient's) matched on the call's own (`ba`'s: a width of 9,215 is no timed 9,216). None at a
        tile whose block takes parts (`_parts`), each tile stored once."""
        from .templates.gemm import pricing, quantized, row_tiles

        if self._parts(ba, config, pricing.family_of(config, self._operand_dtype(ran), target)):
            return None
        call = ran.arguments
        dense = self._merging_dense(ran)
        dtype = self._operand_dtype(ran)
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
                                  plain=(self.unstaged(ran) if self.STAGED_ROWS
                                         else call['hooks'].prologue is None) and not call.get('exact_sums'))

    def _holds(self, ba, config: tiling.Tiles, registers: int | None, target=None) -> bool:
        """Whether a consumer thread's `registers` hold at `config`, the call as it runs (`_ran`), as its
        placement holds them (`resources.plan`): within its family's cap at its consumer roles and producer,
        at its residency."""
        from .templates.gemm import mosaic_gpu, pricing

        family = pricing.family_of(config, self._operand_dtype(ba), target)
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
        family = pricing.family_of(config, self._operand_dtype(ba), target)
        columns = pricing.tile_columns(config, family)
        block = (config.block_m, columns, config.block_k)
        if not family.budgets_registers or targets.tpu(target):
            return None
        stored = _stored_dtypes(ba)
        plain = resources.tile_registers(family, config.sharing, block, dtype, stored=stored,
                                        rhs_transposed=self._matrix_transposed(ba),
                                        lhs_retained=ba.arguments.get('paired') is not None)
        if not self.STAGED_ROWS:
            plain += pricing.prefetch_registers(family, config, ba=ba, target=target)
        elif not merging:
            # A merging tail's walk is no dense call's stated one, so it prefetches nothing (`tgmm`).
            plain += pricing.tgmm_prefetch_registers(family, config, ba=ba, target=target)
        plain += pricing.bounded_registers(family, config, dtype, dense=bool(ba.arguments.get('dense')),
                                           staged_rows=self.STAGED_ROWS)
        if (self.STAGED_ROWS and family.feeds_itself and family.operands_in_registers
                and (self._steps(ba, config, family, tailed=merging) or 0) > 1):
            # A consumer-fed bundle's kernel gradient whose walk states its steps (static trips, a dense
            # call's untailed walk, `mosaic_tgmm.tgmm_states_steps`) and has a step after its first holds
            # that next step's right block beside a step's fragments, as its compiled kernels do; its
            # grouped walk, its trips traced, holds none.
            cotangent = jnp.dtype(ba.arguments['cotangent'].dtype).itemsize
            plain += -(-config.block_k * columns * cotangent // (4 * resources.THREADS))
        accumulator = -(-config.share * columns // resources.THREADS)
        # Kernel gradient prepares its depth half of each step's rows stage (`_staged_halves`, row 3117).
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
            # One consumer prepares each step whole (`mosaic_tgmm._staged_halves`): beside its rewrite it
            # zeroes the neighbouring groups' rows of the cotangent's every atom, no other consumer to meet
            # halfway (`_zero_neighbours_of`'s aligned skip), the cotangent stage held with the prologue's.
            # Under JAX 0.12.1.post4 an H100's gated kernel gradient at 64 x 256 so spilled past its
            # registers' model, where 64 x 128 one consumer, the unhooked 64 x 256 and two consumers'
            # 128 x 256 (each the same share of rows) compiled spill-free (row 14297).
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
        # SwiGLU pair at 128 x 128 (two chunks of 64) spilled past its register model,
        # where one chunk (128 x 64), the unhooked pair at two and the pair read out 32 columns at a time
        # (`pricing.hook_staging`) compiled spill-free.
        loading = 2 * held_second if paired and hooks.epilogue is not None and read < columns else 0
        plain += second + loading
        if ba.arguments.get('exact_sums') and family.sums_in_persist:
            chunk = -(-config.share * family.chunk_columns(columns) // resources.THREADS)
            return max(2 * chunk + resources.CONTROL_REGISTERS, plain + max(phases), rewrite_need)
        if ba.arguments.get('exact_sums'):
            held = plain + (accumulator if family.operands_in_registers else 0)
            # An fp32 product's rows' parts are held beside both sums as its step's products run (`_formed`).
            parts = prologue if self._formed(ba) is not None else 0
            return max(2 * (accumulator + second) + parts + resources.CONTROL_REGISTERS, held + max(phases),
                       rewrite_need)
        return max(plain + max(phases), rewrite_need)

    def _prologue_registers(self, ba, config: tiling.Tiles, target=None) -> int:
        """A prologue's transform of a consumer's share of the rows' stage: that share and each side tile of
        its shape widened to fp32 as the hook computes them, and its result in the stage's dtype (as
        sm90's compiles of a norm's, a cast's and SwiGLU's gate tile held them). Vector
        sides are a share's broadcasts, held within it. The forward's products take the result from
        registers (`mosaic_gpu._gmm_step`), each step's held until its products are done, so beside it each
        step its family keeps in flight (`Family.in_flight`) still holds its own; the kernel gradient
        rewrites its stage (`STAGED_ROWS`) and holds none; a family's own role rewriting it
        (`_prologue_rewritten`) transforms a role's rows of the stage at a time (`mosaic_gpu._prologue_stage`)
        and holds none past it. An fp32 product's rows' parts (`_formed`) are held as its value is: its
        share fp32, then each of its parts in bf16."""
        from .templates import resources
        from .templates.axes import held as held_axes
        from .templates.gemm import pricing

        hooks, formed = ba.arguments['hooks'], self._formed(ba)
        if hooks.prologue is None and formed is None:
            return 0
        tiles = sum(len(held_axes(axes)) > 1 for axes in hooks.prologue_axes)
        stored = jnp.dtype(ba.arguments['tokens'].dtype).itemsize if formed is None else 2 * formed
        family = pricing.family_of(config, self._operand_dtype(ba), target)
        rewritten = self._prologue_rewritten(ba, family)
        share = (family.rewriting.role_rows if rewritten else config.share) * config.block_k
        # An fp32 product's parts are read by its step's own sum, done within the step (`Issuer.summed`).
        in_flight = 0 if self.STAGED_ROWS or rewritten or formed is not None else family.in_flight
        # A family whose products read registers casts the result into its left operand's fragments
        # (`MmaIssuer._left`) beside the result itself: a cast forward on sm80 at 64 x 128 x 64 spilled under
        # a cap its model, without the cast's copy, held enough.
        copies = 1 + in_flight + (family.operands_in_registers and not self.STAGED_ROWS)
        return -(-share * ((1 + tiles) * 4 + copies * stored) // (4 * resources.THREADS))

    def _epilogue_registers(self, ba, config: tiling.Tiles, stored: tuple, target=None) -> int:
        """The epilogue's values beyond the mainloop's held set, delegated to `pricing.epilogue_registers`
        (row 11982)."""
        from .templates.axes import held as held_axes, run_index
        from .templates.gemm import pricing, quantized
        from .templates.gemm.hooks import read_out

        hooks = ba.arguments['hooks']
        family = pricing.family_of(config, self._operand_dtype(ba), target)
        columns = pricing.tile_columns(config, family)
        if hooks.epilogue is None:
            return pricing.epilogue_registers(family, config.share, columns, stored, staging=config.staging)
        vectors = sum(family.column_registers(columns, side.dtype)
                      for side, axes in zip(ba.arguments.get('epilogue_operands', ()), hooks.epilogue_axes,
                                            strict=True) if held_axes(axes) == ('columns',))
        vectors += family.column_registers(columns, jnp.float32) if hooks.accumulators > 1 else 0
        # A `runs` side's runs together one tile (`axes.run_axis`: each a `runs`-th of its columns).
        tiles = tuple(side.dtype for side, axes in zip(ba.arguments.get('epilogue_operands', ()),
                                                       hooks.epilogue_axes, strict=True)
                      if len(held_axes(axes)) > 1 and run_index(axes) == 0)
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
            family, config, self._operand_dtype(ba), target=target, steps=self._step_sizes(ba),
            accumulators=1 if ba.arguments.get('paired') is None else 2,
            exact_sums=bool(ba.arguments.get('exact_sums')),
            stream_blocks=lambda: self._allocations(ba, config, family).blocks)

    def _matrix_transposed(self, ba) -> bool:
        """Whether the matrix's blocks lie transposed, `[width, depth]` (`trans_rhs`)."""
        return bool(ba.arguments.get('trans_rhs'))

    def _stages_narrower(self, ba, family: mosaic.Family) -> bool:
        """Whether the launch stages its right operand's narrower widths whole on `family`
        (`derivation.derived`'s `narrower`): a matrix whose blocks lie depth-major (`_matrix_transposed`),
        each block's swizzle along its depth."""
        del family
        return self._matrix_transposed(ba)

    def _fp8(self, ba, dtype, family: mosaic.Family) -> bool:
        """Whether an FP8 call (`product_modes.eight`) runs here: a forward product on warpgroup MMA, its
        matrix streamed K-major (`_streamed_matrix`: as Hopper's FP8 tensor cores read both operands), with
        no hook, its running sum promoted every step (`exact_sums`)."""
        return (jnp.dtype(dtype) in family.fp8_formats and self.FP8
                and ba.arguments['hooks'] == NO_HOOKS and ba.arguments.get('paired') is None
                and bool(ba.arguments.get('exact_sums')))

    def _tf32(self, ba, dtype, family: mosaic.Family) -> bool:
        """Whether an fp32 TF32 call runs here (`product.declared` at DEFAULT precision, `takes_tf32`,
        row 3428): an unscaled call of no prologue (its epilogue, a bias's, reading the fp32 sums as a
        16-bit call's does) on a family that rounds each fp32 operand to TF32 to nearest
        first (`rounds_tf32`: mma.sync's), as XLA's TF32 product does, never one that reads it unrounded
        (warpgroup MMA, tcgen05: a device of theirs runs the call on its mma.sync bundle, `_groups`, row
        13735); non-transposing TF32 families require K-major B (`trans_rhs=True`, not `STAGED_ROWS`), while
        transposing families take both orientations and kernel gradients."""
        k_major = not self.STAGED_ROWS and self._matrix_transposed(ba)
        return (jnp.dtype(dtype) == jnp.float32 and family.takes_tf32 and family.rounds_tf32
                and not ba.arguments.get('exact_sums') and not self._scaled
                and ba.arguments['hooks'].prologue is None and ba.arguments.get('paired') is None
                and (family.transposes_tf32 or k_major))

    def _forms(self, ba, family: mosaic.Family) -> bool:
        """Whether an fp32 product's bf16 parts (`_formed`) form on `family` (`mosaic_gpu._formed_refused`): a
        GPU's whose consumers issue its products, the rows' parts from their registers and the matrix's
        from shared memory (warpgroup MMA's), of no prologue, scales, pair, joined rows, or matrices beside
        or chained."""
        call = ba.arguments
        return (self._formed(ba) is not None and family.budgets_registers and family.issues_in_consumers
                and not family.operands_in_registers and not self._scaled and call['hooks'].prologue is None
                and call.get('paired') is None and call.get('joined') is None
                and not call.get('beside') and not call.get('chained'))

    def _terms(self, ba) -> int:
        """The products a step of the launch issues a matrix (`product.terms` of an fp32 product's parts,
        `_formed`; one otherwise), which its price weighs (`pricing.step_seconds`)."""
        from .templates.product import terms

        count = self._formed(ba)
        return 1 if count is None else len(terms(count, count))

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

        if not targets.tpu(target) and not ba.arguments['hooks'].sides_in_order:
            return ()

        found = bundles.groups(target.generation, self._operand_dtype(ba), stated=True,
                               tpu=targets.tpu(target))
        return tuple(tuple(family for family in group if self._takes(ba, family))
                     for group in found if self._takes(ba, group[0]))

    def _takes(self, ba, family: mosaic.Family) -> bool:
        """Whether `family`'s bundle runs the call: 16-bit operands, or FP8 ones it takes (`_fp8`); gathered
        rows where its producer gathers them beside the matrix's whole loads (`Transport.gathers_rows`,
        `gathers_alone`); a prologue over a side tile where its kernels lower one (`takes_prologue_tiles`); a
        paired product where it takes a pair (`takes_pairs`); a step that prepares its operands (a prologue's
        rewrite, a consumer's own share of the rows' stage, which a rows-contiguous kernel gradient's whole
        steps of one group never need, an exactly summed step's product
        apart, but where its persistent walk sums the windows itself, `sums_in_persist`, or rewrites the
        stage in a role of its own, `rewrites_in_persist`) where its consumers issue their products."""
        dtype = ba.arguments['tokens'].dtype
        summed = bool(ba.arguments.get('exact_sums'))
        prepared = ((ba.arguments['hooks'].prologue is not None and not self._prologue_rewritten(ba, family))
                    or (self.STAGED_ROWS and not self.K_MAJOR and not self.unstaged(ba)
                        and not self.rewritten(ba, family))
                    or (summed and not family.sums_in_persist))
        # Gathered/scattered rows (`gmm_call`'s `gather`/`scatter`) require a ring family's gather/scatter.
        gathered = ba.arguments.get('gather') is not None
        tabled = gathered or ba.arguments.get('scatter') is not None
        multiplied = family.operand_dtypes is None or jnp.dtype(dtype) in family.operand_dtypes
        return (((jnp.dtype(dtype).itemsize == 2 and multiplied) or self._fp8(ba, dtype, family)
                 or self._tf32(ba, dtype, family) or self._forms(ba, family))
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
        128-byte rows, row 14182); then outputs a form reduces a block a chunk (`quantized.formed`); then, a
        plain walk's, chunks that divide its block's parts (`_parts_staged`)."""
        from .templates.axes import held as held_axes, run_index
        from .templates.gemm import pricing, quantized
        from .templates.gemm.hooks import column_local

        hooks = ba.arguments['hooks']
        if hooks.epilogue is not None and column_local(hooks.epilogue):
            held = hooks.accumulators + sum(len(held_axes(axes)) > 1 and run_index(axes) == 0
                                            for axes in hooks.epilogue_axes)
            family = pricing.family_of(tile, self._operand_dtype(ba), target)
            forms = quantized.forms_of(hooks.out_forms, _stored_dtypes(ba))
            if ((staging := pricing.hook_staging(tile, family, held, forms)) is not None
                    and self.candidate(ba, narrowed := dataclasses.replace(tile, staging=staging), target)):
                tile = narrowed
        return self._parts_staged(ba, quantized.formed(tile, hooks.out_forms), target)

    def _parts_staged(self, ba, tile: tiling.Tiles, target) -> tiling.Tiles:
        """`tile` staging its outputs in chunks that divide its block's parts (`allocations.parts_staging`)
        where its walk is plain and its staging chunks them across (`_parts` none at it): its stores then
        stage each part whole. A swapped tile's judged at the tile unswapped, as its launch runs the swapped
        call."""
        from .templates.gemm import allocations, pricing

        if not self._plain(ba):
            return tile
        family = pricing.family_of(tile, self._operand_dtype(ba), target)
        parts = allocations.column_parts(family, tile.block_n, self._parted(ba))
        if parts is None or self._parts(ba, tile, family) is not None:
            return tile
        chunked = dataclasses.replace(tile, staging=allocations.parts_staging(parts))
        return chunked if self.candidate(ba, dataclasses.replace(chunked, swapped=False), target) else tile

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
        128 x 128 leaves them short, ran far behind cuBLAS where 128 x 128 ran near it.
        The derivation ranks a dense walk's tiles by that walk (`derivation.derived`'s `walk`), but only
        among those of its first consumer and program count that stages busy, so a walk whose tiles leave a
        wave's share of its multiprocessors idle (its only wave short, or its last) runs as long as its
        busiest program, which a smaller tile of another count shortens where it fills them; a smaller tile
        that fills them but moves more bytes a product than the fill saves is the derivation's to weigh.
        On a GH200, Qwen3.5-4B's 2048 x 2560 x 1024 forward at 128 x 256 (32 pair tiles over 66 pairs, half
        a wave) and a hybrid LM's 4096 x 1024 x 256 (16) ran far behind XLA's dot."""
        from .templates.gemm import pricing

        if (not self._walks_alone(ba) or not pricing.family_of(tile, self._operand_dtype(ba),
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
        # hybrid LM's 4096 x 1024 x 32 fused convert at 64 x 64, one consumer and one program, ran behind its
        # 256 x 64 two consumers, where the plain product at 64 x 64, two programs, ran ahead.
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
        family = pricing.family_of(unswapped, self._operand_dtype(ba), target)
        steps = walk.busiest(tile.splits)
        return (steps * tile.block_m * pricing.tile_columns(unswapped, family) * tile.block_k,
                steps * pricing.step_shared_bytes(unswapped, family, walk.itemsizes))

    def _gathered(self, ba) -> derivation.Gathered | None:
        """What rows the call reads at its tables (`gather`, `derivation.Gathered`): a product's own rows,
        each program's apart, or a kernel gradient's steps, the contraction both programs of a pair read
        alike; None where it reads none."""
        from .templates.gemm import derivation

        if not jax.tree.leaves(ba.arguments.get('gather')):
            return None
        return derivation.Gathered.STEPS if self.STAGED_ROWS else derivation.Gathered.ROWS

    def _walks_alone(self, ba, *, chained: bool = False) -> bool:
        """Whether `ba` is one dense product walked alone (the walk `pricing.SplitWalk` prices): every row one
        group's, no second matrix paired with it or chained to it (taken where `chained`, as
        `_merging_dense` takes them), no scales its steps read; matrices side by side one walk too
        (`beside`: each column tile one matrix's product, their widths walked together, `_matrix_extents`),
        whose tile its walk ranks as a plain product's of their columns (a 4B's gate and up on an H100
        derived 128 x 256 beside, 128 x 192 as one matrix)."""
        call = ba.arguments
        return (bool(call.get('dense')) and call.get('paired') is None and not self._scaled
                and (chained or not call.get('chained')))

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

    def derived_seconds(self, ba, target) -> float | None:
        """The seconds the launch's walk of `ba` takes at the tile it derives on `target` (`eligible_tile`,
        `_walk_seconds`), read before the call runs (`fused_gemm.launch_seconds`); None where it derives no
        tile or the target states no rate."""
        tile = self.eligible_tile(ba, target)
        seconds = math.inf if tile is None else self._walk_seconds(ba, tile, target)
        return None if math.isinf(seconds) else seconds

    def sums_exactly(self, ba) -> bool:
        """Whether a call that leaves its sums to the launch (an fp32 output at the default precision,
        `grouped_matmul.gmm_call`) sums exactly: on a part where a paired A/B measured its exactly summed
        walks (`GpuTarget.summed_walks`), wherever its exactly summed walk at its derived tile prices no
        slower than its tensor-core sums' walk at theirs (`_walk_seconds`, each step as its family issues it,
        `mosaic.Issuer.serial_sums`). Exact sums cost such a call nothing and bring its fp32 sums within
        check 1 of XLA's, whose ragged product sums each group apart (row 15359: a GH200's six-group
        forward at 128 x 128 fell outside it at tensor-core sums). A call given its tile (a config, a
        pin) sums so where that tile runs its exact sums, as given. Only on the forms qualified, a grouped
        call's one product into one output (a scaled epilogue's among them, row 15359): a dense
        call, or one of several products or outputs (paired, joined, side by side, chained, or an epilogue's
        several), whose walk `_walk_seconds` prices in part, sums as its tensor cores do until its own A/B
        qualifies it (row 15493)."""
        target, call = self.launch_target(), ba.arguments
        if (not target.summed_walks or call.get('dense') or len(_stored_dtypes(ba)) > 1
                or call.get('paired') is not None or call.get('joined') is not None or call.get('beside')
                or call.get('chained')):
            return False
        exact, plain = (type(ba)(ba.op, {**ba.arguments, 'exact_sums': summed}) for summed in (True, False))
        summed, tensor = self.derived(exact, target), self.derived(plain, target)
        if (summed is None or tensor is None
                or self._walk_seconds(exact, summed, target) > self._walk_seconds(plain, tensor, target)):
            return False
        given = self.pinned(exact) if self.config is None else self.completed(exact, self.config)
        return given is None or (isinstance(given, tiling.Tiles) and self.legal(exact, given, target))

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
        if not report.refusals_at(self, ba, target):
            # A launch no compile refused at any config settles where it starts, unrefused: its ladder not
            # walked (a derivation weighs each of thousands of candidates so).
            return False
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
                 operands: Callable | None = None, walk: Callable | None = None,
                 candidate=None) -> tiling.Tiles | None:
        """The derivation's tile of `ba` on `target` (`derivation.derived`), each candidate also one `admits`
        takes where given (a swapped call's own rule, `MosaicGmm._left_fits`), on the call padded to whole
        tiles (`_aligned` given no tile): the tile a launch runs whether its depth and width are padded or
        run partial (`_partial_axes`); its tiles priced by `operands` where given (a swapped binding's by
        the call's own swapped walk: `MosaicGmm._tile`), else `ba`'s (`_priced_operands`), and ranked by
        `walk` where given, else, for one dense product walked alone (`_walks_alone`: the walk its launch
        prices, no second product a step), its own (`_walk_seconds`: its waves and epilogue,
        `derivation.derived`'s `walk`)."""
        from .templates import report
        from .templates.gemm import derivation, hooks

        candidate = self._admits if candidate is None else candidate
        # A compile's refusals are the call's own (`report.refuse_launch` of its bound arguments), read so
        # beside the padded call's sizing and legality (row 12972: a gathered depth of 511, padded to 512).
        call, ba = ba, self._aligned(ba, target, config=None)
        rows, depth, width = self._generated_extents(ba)
        # Each tile planned and taken staging its outputs as its epilogue reads them out (`_staged`).
        # Formed once a tile, the one tile its legality, its planned resources, its walk's price and the
        # launch read.
        formed = functools.cache(functools.partial(self._staged, ba, target=target))
        # Each tile's verdict and launch once a call (`tuning.once_a_call`), however many derivations of it
        # weigh the tile (its filling areas', its program counts', its splits': a cold hybrid step's 448
        # weighed 64,000 tiles), where no compile refused the call: a refusal reads the tile's ladder afresh.
        held = not report.refusals_at(self, call, target) and not report.refusals_at(self, ba, target)

        def admitted(tile: tiling.Tiles) -> bool:
            def judged() -> bool:
                return candidate(ba, tile, target) and not self._refused(call, tile, target)
            # By its rule: a bound method equals another of its object and function.
            return (tuning.once_a_call(call, ("admitted", candidate, target, tile), judged) if held
                    else judged())

        def launched(tile: tiling.Tiles) -> resources.Launch:
            return tuning.once_a_call(call, ("launched", target, tile),
                                      lambda: self.launch_of(ba, tile, target))
        if walk is None and self._walks_alone(call):
            walk = functools.partial(self._walk_seconds, call, target=target)
        quoted = None if walk is None else (lambda tile: walk(formed(tile)))
        # A call one product a step (a grouped or block-scaled one's too, whose tiles no walk ranks) compares
        # its tile at one accumulator turn with its family's by its walk (`derivation._fewer_turns`).
        single = (call.arguments.get('paired') is None and not call.arguments.get('beside')
                  and not call.arguments.get('chained'))
        turned = (lambda tile: self._walk_seconds(call, formed(tile), target)) if single else None
        # Each issuer's group in turn (`_groups`), a pair's layouts first where the rows hold its tile
        # (`derivation.paired_first`), each its own derivation, the first that holds a tile taken.
        for tried in (tried for layouts in self._groups(ba, target)
                      for tried in derivation.paired_first(layouts, rows)):
            tile = derivation.derived(tried, rows=rows, depth=depth, width=width,
                                      dtype=self._operand_dtype(ba),
                                      multiprocessors=_multiprocessors(target), target=target,
                                      candidate=lambda tile: (admitted(formed(tile))
                                                              and (admits is None or admits(tile))),
                                      launch_of=lambda tile: launched(formed(tile)),
                                      grouped=depth is not None, depths=self._step_sizes(ba),
                                      dense=bool(ba.arguments.get('dense')),
                                      gathered=self._gathered(ba),
                                      ragged=self._ragged(ba, tried[0]),
                                      units=self._vector_units(ba, tried[0]), programs=programs,
                                      outputs=_stored_dtypes(ba),
                                      hooked=(hooks.column_local(ba.arguments['hooks'].epilogue)
                                              and not ba.arguments['hooks'].out_forms),
                                      operands=self._priced_operands(ba) if operands is None else operands,
                                      walk=quoted, narrower=self._stages_narrower(ba, tried[0]),
                                      turns_walk=turned)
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
        # role of rows), and its two consumers' schedule the other one (cooperative or ping-pong, where
        # its family takes both, `Tiles.__post_init__`). A TPU core's (the MXU's) its columns, rows and
        # depth alone, each the next block either side, the depth's the next of the MXU's doublings
        # (`Mxu.depths`): it stages a fixed ring (`mosaic_tpu.STAGES`) and walks no band.
        from .templates.gemm import pricing

        target = self.launch_target()
        family = pricing.family_of(config, self._operand_dtype(ba), target)
        unit = family.column_unit(self._operand_dtype(ba))
        role = family.role_rows * config.sharing
        band = config.grid_block_n
        steps = ([{'block_k': config.block_k // 2}, {'block_k': config.block_k * 2}] if targets.tpu(target)
                 else [{'stages': config.stages - 1}, {'stages': config.stages + 1},
                       {'grid_block_n': max(1, band // 2)}, {'grid_block_n': band * 2}])
        moves = [*steps, {'block_n': config.block_n - unit}, {'block_n': config.block_n + unit},
                 {'block_m': config.block_m - role}, {'block_m': config.block_m + role}]
        if not targets.tpu(target):
            moves.append({'pingpong': not config.pingpong})
        found = []
        for move in moves:
            if min(move.values()) <= 0 and 'pingpong' not in move:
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
        family = pricing.family_of(tile, self._operand_dtype(ran), target)
        registers, plan = self._tail(ba, config, target, (ran, tile))
        launched = self._launch(ran, tile, target, registers=registers, tailed=plan is not None)
        launch = dataclasses.replace(launched, floor=tile.stages, most=tile.stages)
        return resources.plan([launch], family, target, programs=tile.programs) is not None

    def _stated(self, ba, config: tiling.Tiles, target) -> dict:
        """The register model and planned balanced tail (`Tail` or False) a launch states its mainloop, and
        its shared bytes at that tail: one plan (`_tail`) of the call as it runs (`_ran`)."""
        ran = self._ran(ba, config, target)
        registers, plan = self._tail(ba, config, target, ran)
        shared = None if registers is None else self._staged_bytes(ba, config, target, ran,
                                                                   tailed=plan is not None)
        return {'registers': registers, 'balanced': False if plan is None else plan, 'shared': shared}

    def launch_of(self, ba, config: tiling.Tiles, target=None) -> resources.Launch:
        """The launch the planner sizes at `config`'s shape (`resources.plan`): its allocations at a ring
        depth (`_allocations`), its consumers, its registers a consumer thread (`registers`), and at most
        the stages its program's share of the GPU's block (`targets.shared_budget`) holds of a step's
        two operand blocks at an element a byte and its contraction has steps, at least two: the call's a
        launch at `config` runs (`_ran`)."""
        target = generation.gpu_target() if target is None else target
        ran, tile = self._ran(ba, config, target)
        # Its registers and its balanced tail one plan's (`_tail`), as its kernel states them (`_stated`).
        registers, plan = self._tail(ba, config, target, (ran, tile))
        return self._launch(ran, tile, target, registers=registers, tailed=plan is not None)

    def _launch(self, ba, config: tiling.Tiles, target, *, registers: int | None,
                tailed: bool) -> resources.Launch:
        """`launch_of`'s launch for the call `ba` as a launch at `config` runs it (`_ran`), a consumer thread
        at `registers`, the register model's for the call as given (`registers`), its last wave balanced
        where `tailed`."""
        from .templates import resources
        from .templates.gemm import mosaic_gpu, pricing

        family = pricing.family_of(config, self._operand_dtype(ba), target)
        steps = self._steps(ba, config, family, tailed=tailed)
        scope = self._scope(ba, config, family, steps, target)
        shared = resources.program_shared(targets.shared_budget(target), config.programs)
        most = shared // ((config.block_m + config.block_n) * config.block_k)
        if steps is not None:
            # A ring deeper than its contraction's steps holds no more of them.
            most = min(most, max(2, steps))
        # A family fixing its rings' slots streams them whatever the stages (`mosaic.Transport.ring_slots`).
        most = family.ring_slots or most
        # A family rewriting the staged rows in a role of its own runs it beside the consumers
        # (`mosaic_tgmm.tgmm`'s `roles`).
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
        """Whether a kernel gradient's rows stage is read as loaded (`mosaic_tgmm.rows_unstaged`): a dense
        call (or its split's runs, `whole_steps`) of no prologue or table, laid rows-major, which no consumer
        or role prepares."""
        from .templates.gemm import mosaic_tgmm

        tabled = ba.arguments.get('gather') is not None or ba.arguments.get('scatter') is not None
        whole = bool(ba.arguments.get('dense')) or bool(ba.arguments.get('whole_steps'))
        return (self.STAGED_ROWS and not self.K_MAJOR
                and mosaic_tgmm.rows_unstaged(dense=whole,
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
        family = pricing.family_of(config, self._operand_dtype(ba), target)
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
        from .templates.gemm import mosaic_gpu, pricing, quantized, sides as hook_sides
        named = next((bundle for group in self._groups(ba, target) for bundle in group
                      if bundle.name == config.family), None)
        family = None if named is None else pricing.turned(named, config)
        if (family is None or config.cluster > family.cluster or not mosaic_gpu.pair_takes(config, family)
                or (family.pairs_product and ba.arguments['interpret'])
                or self._pair_refuses(ba, config, family) or self._pingpong_refuses(ba, config, family)
                or self._claimed_refuses(ba, config, family)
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
        if hook_sides.runs_refusal(hooks.epilogue_axes, (*config.issued(family), *(config.staging or ())[:1]),
                                   family):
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

    @property
    def _pair_scaled(self) -> bool:
        """Whether the call carries scales a pair's product refuses (`mosaic_gpu.pair_refuses`' `scaled`):
        `_scaled`'s, but those a launch's pair streams."""
        return self._scaled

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

    def _claimed_refuses(self, ba, config: tiling.Tiles, family: mosaic.Family) -> bool:
        """Whether a claimed tile (`Tiles.claimed`) is one the launch does not run: one of a launch claiming
        none (`CLAIMS`), a gathered call's, whose ring spreads its rows' loads over every load warp, where a
        claiming launch loads on its first alone, an exactly summed one's or one whose stage its family's
        role rewrites, none of which a claiming `persist` takes (`mosaic_sm100.persist_schedule`'s
        `claims`)."""
        return config.claimed and (not self.CLAIMS or ba.arguments.get('gather') is not None
                                   or bool(ba.arguments.get('exact_sums')) or self.rewritten(ba, family))

    def _pair_refuses(self, ba, config: tiling.Tiles, family: mosaic.Family) -> bool:
        """Whether a pair's product refuses the call at `config` (`mosaic_gpu.pair_refuses`, the statement
        `gmm`, `tgmm` refuse by): its prologue, scales, gathered rows, exact sums, rewritten stage."""
        from .templates.gemm import mosaic_gpu

        return mosaic_gpu.pair_refuses(config, family, transpose_lhs=False,
                                       exact_sums=bool(ba.arguments.get('exact_sums')),
                                       scaled=self._pair_scaled,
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
        """The call as a launch at `config` runs it (`_aligned_operands`), its operands stand-ins of their
        shapes and dtypes (`tuning.shapes`; its hooks as given): what its probes read (its legality,
        registers, resources and price, `_ran`, `_derived`), which pad no operand of the step that selects
        it, however many tiles it weighs; the launch alone pads its own operands."""
        stood = {name: value if name in self.HOOKS else tuning.shapes(value)
                 for name, value in ba.arguments.items()}
        return self._aligned_operands(type(ba)(ba.op, stood), target, config=config)

    def _aligned_operands(self, ba, target, *, config: tiling.Tiles | None):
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
            # padded nor partial, so selection and the launch judge the same operands (a first
            # depth of 80 padded to 128 was once derived on, and refused as bound).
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
        column unit is 32; a 200-wide input gradient padded to 224 took no tile)."""
        dtype = self._operand_dtype(ba)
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
        """The kernel's own shared bytes at `config` (`_staged_bytes`), at the tail of the one plan of the
        call as it runs (`_ran`, `_tail`)."""
        ran = self._ran(ba, config, target)
        plan = self._tail(ba, config, target, ran)[1]
        return self._staged_bytes(ba, config, target, ran, tailed=plan is not None)

    def _staged_bytes(self, ba, config: tiling.Tiles, target, planned: tuple, *, tailed: bool) -> int:
        # The kernel's own allocations at `config` (`allocations.Allocations`), counted as Mosaic's resource
        # estimate counts them (`resources.shared_bytes`): its streams' stages, its side operands' staging,
        # its outputs' staging as its family stages them, and every barrier (at a block's edge, a Hopper
        # tile's barriers alone took it 128 bytes past). A scoped walk and the output staged after it
        # reuse shared memory; persistent rings and output staging remain live together. `planned` and
        # `tailed`, the call as it runs (`_ran`) and whether its plan's tail is balanced (`_tail`).
        from .templates import resources
        from .templates.gemm import pricing

        family = pricing.family_of(config, self._operand_dtype(ba), target)
        ran, tile = planned
        ran_family = pricing.family_of(tile, self._operand_dtype(ran), target)
        steps = self._steps(ran, tile, ran_family, tailed=tailed)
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
            # Its family's scratch as `target` holds it (a TPU core's copy of a deep left block is a v5e's,
            # `mosaic_tpu._copied`), whatever target the call is priced under: one bundle serves every TPU.
            with generation.as_target(target):
                return allocations.scope(family, staged, steps, rewritten=self.rewritten(ba, family),
                                         epilogue_scratch=scratch)
        return scope

    def _steps(self, ba, config: tiling.Tiles, family: mosaic.Family, *, tailed: bool) -> int | None:
        """The steps the call as it runs (`_ran`) takes at `config` on `family`, its last wave balanced where
        `tailed`: none where an exactly summed walk's are a traced count (`mosaic_gpu._gmm_scheduled`'s
        `traced`), whose pipeline allocates its whole ring however few steps the call has."""
        del family, tailed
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
depth]` derived 384 x 32 x 32 at three stages, behind the other layout's 128 x 32 x 64 at four at the same
96 programs, and far behind XLA's."""


@dataclasses.dataclass(frozen=True)
class MosaicGmm(_Mosaic):
    """A grouped product (`grouped_matmul.gmm_call`'s) through the template's mainloop (`mosaic_gpu.gmm`)
    on a GPU family's bundle or a TPU core's, exact sums too: an FP8 product's running sum promoted into fp32
    every step (`product_modes.eight`)."""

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

    @property
    def _pair_scaled(self) -> bool:
        # A pair streams an MX product's block scales (`mosaic_sm100.PairedScaleRing`), no other scales.
        return self.STEPS is not None or self.STEP_SCALED

    def output_sides(self, ba) -> tuple[int, int]:
        return _product_sides(ba)

    def _output_rows(self, ba, config: tiling.Tiles, family: mosaic.Family) -> int:
        from .templates.gemm import row_tiles

        rows = walked_rows(ba.arguments['tokens'], ba.arguments.get('gather'), gradient=False)
        return row_tiles.output_rows(rows, config, family, self._operand_dtype(ba))

    def _read(self, ba, config: tiling.Tiles, family: mosaic.Family) -> int | None:
        """The columns the launch's epilogue reads out at a time at `config` (`hooks.read_out`, as its kernel
        reads them), which its side tiles' staging follows (`allocations.side_columns`)."""
        from .templates.gemm import pricing, quantized
        from .templates.gemm.hooks import read_out

        hooks, stored = ba.arguments['hooks'], _stored_dtypes(ba)
        return read_out(family, (config.share, pricing.tile_columns(config, family)), stored,
                        quantized.forms_of(hooks.out_forms, stored), config.staging, hooks.after()).columns

    def _allocations(self, ba, config: tiling.Tiles, family: mosaic.Family) -> allocations.Allocations:
        from .templates.gemm import allocations, quantized

        hooks, stored, formed = ba.arguments['hooks'], _stored_dtypes(ba), self._formed(ba)
        return allocations.gmm_allocations(
            config, family, dtype=ba.arguments['tokens'].dtype,
            rhs_dtype=ba.arguments['kernel'].dtype if formed is None else jnp.bfloat16, formed=formed,
            transpose_rhs=ba.arguments['trans_rhs'], prologue_axes=hooks.prologue_axes,
            prologue_dtypes=tuple(side.dtype for side in ba.arguments['prologue_operands']),
            epilogue_axes=hooks.epilogue_axes,
            epilogue_dtypes=tuple(side.dtype for side in ba.arguments.get('epilogue_operands', ())),
            dtypes=stored, forms=quantized.forms_of(hooks.out_forms, stored),
            read=self._read(ba, config, family), paired=ba.arguments.get('paired') is not None,
            step_scaled=self.STEP_SCALED,
            block_scaled=self.BLOCK_SCALED, gathered=ba.arguments.get('gather') is not None,
            interpret=bool(ba.arguments['interpret']), joined=ba.arguments.get('joined') is not None,
            whole=self._whole(ba, config, family), parts=self._parts(ba, config, family))

    def _plain(self, ba) -> bool:
        # One product into one output, its matrix streamed as it lies (`[depth, width]`, its columns minor:
        # `_matrix_transposed`, an FP8 matrix's transposed) of the rows' dtype, no hook, form, scale, gather,
        # scatter, side-by-side or chained matrix, summed by its tensor cores (`mosaic_gpu.gmm`'s `plain`, a
        # split's runs alike): its matrix in parts (`_parts`).
        call = ba.arguments
        return (call['hooks'] == NO_HOOKS and not self._matrix_transposed(ba) and not self._scaled
                and not self.STEP_SCALED and not self.BLOCK_SCALED
                and call['tokens'].dtype == call['kernel'].dtype and not call.get('exact_sums')
                and all(call.get(name) is None for name in ('paired', 'joined', 'gather', 'scatter'))
                and not call.get('beside') and not call.get('chained'))

    def _stages_narrower(self, ba, family: mosaic.Family) -> bool:
        # A depth-major matrix (`_matrix_transposed`), or a plain walk's in parts on a family taking them.
        from .templates.gemm import allocations

        return self._matrix_transposed(ba) or (self._plain(ba) and allocations.takes_parts(family))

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
        # holds fewer of than matrices: the rows it walks (`walked_rows`), a gathered call's its table's,
        # its routes', not its source tokens' (a top-8 routing's gate and up derived at an eighth of their
        # rows took no cluster: row 16713's H100 pair ran 4.5% slower at one).
        walked = walked_rows(ba.arguments['tokens'], ba.arguments.get('gather'), gradient=False)
        depth, width = _matrix_extents(ba)
        # Chained products' depths joined end to end: one contraction the launch walks (`gmm`'s `chained`).
        depth += sum(rows.shape[1] for rows, _ in ba.arguments.get('chained') or ())
        return -(-walked // max(ba.arguments['sizes'].shape[0], 1)), depth, width

    def _divides(self, ba, config: tiling.Tiles, target) -> bool:
        # A depth or width the tile does not divide where its last step or column tile runs partial
        # (`_partial_axes`, at the tile `mosaic_gpu.partial_runs`), no deeper or wider than the call.
        from .templates.gemm import pricing

        depth, width = _matrix_extents(ba)
        family = pricing.family_of(config, self._operand_dtype(ba), target)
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

        if (self._scaled or not family.bounded_loads or self._formed(ba) is not None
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

    def _aligned_operands(self, ba, target, *, config: tiling.Tiles | None):
        # A prologue never sees the depth's padding: its result zeroed past the call's depth by a side vector
        # over the depth (`mosaic_gpu.depth_masked`), bound with the padded call so its planner, its register
        # model and its kernel stage the vector alike.
        from .templates.gemm import mosaic_gpu

        aligned = super()._aligned_operands(ba, target, config=config)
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
        # No ping-pong tile: a swapped tile's rows are each consumer's half (`_pingpong_refuses`). Each tile
        # of one product walked alone ranked as the call's swapped launch walks it (`_priced`).
        walk = ((lambda tile: self._walk_seconds(ba, dataclasses.replace(tile, swapped=True), target))
                if self._walks_alone(ba) else None)
        tile = None if swapped is None else self._derived(swapped, target, admits=lambda tile: (
            self._left_fits(ba, tile, target) and tile.block_m <= SWAPPED_ROWS and not tile.pingpong),
            operands=lambda tile: self._operand_bytes(ba, dataclasses.replace(tile, swapped=True)),
            walk=walk)
        return None if tile is None else dataclasses.replace(tile, swapped=True)

    def _tile(self, ba, target) -> tiling.Tiles | None:
        # A dense product of fewer rows than a role's (a decode step's) may run swapped: its matrix takes the
        # MMA's rows and its rows the columns, whose unit is narrower, so its tile multiplies no padding rows
        # (CUTLASS's and cuBLAS's swap of A and B; megabake's 4 x 2048 x 2048 product ran at cuBLAS's time
        # swapped, row 1762), derived as the swapped call's own tile, and taken where its walk
        # prices below the unswapped tile's (row 5874: an NVFP4 decode's swap won on wide outputs and lost on
        # square and narrow ones).
        from .templates.gemm import pricing

        derived = super()._tile(ba, target)
        plain = self._decode_split(ba, derived, target)
        candidates = [] if plain is None else [plain]
        if derived is not None and plain is not None:
            # A dense product's walk at a smaller tile filling the multiprocessors its derived tile leaves
            # idle (`_filling`), each split as its own is, against that tile unsplit: its split filling the
            # wave instead is a candidate beside them. On a GH200 the 4B's 2048 x 2560 x 1024 forward and
            # its input gradient's layout split their 128 x 256 tile in two (32 pair tiles a split, 64 of
            # 66 pairs) and ran behind XLA's dot, where its 128 x 128 tile fills the wave unsplit, as the
            # fused forward's did near XLA's.
            candidates.extend(self._filling(ba, target, derived, lambda admits: self._decode_split(
                ba, self._derived(ba, target, admits), target)))
        if plain is not None and plain.warpgroups == 1:
            dtype = self._operand_dtype(ba)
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
        chained = ba.arguments.get('chained')
        if layouts := self._families(ba, target):
            _, whole = self._whole_extents(ba, layouts[0])
            # A chained call's depth its products' together, as its launch walks them (`Chained.depth`).
            depth, width = depth if chained else whole.get('depth', depth), whole.get('width', width)
        # The rows its launch walks (`mosaic_gpu.gmm`'s): a gathered call's table's.
        rows = walked_rows(ba.arguments['tokens'], ba.arguments.get('gather'), gradient=False)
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
        step = pricing.step_seconds(unswapped, target, itemsizes, decoded, issued=self._operand_dtype(ba),
                                    terms=self._terms(ba))
        formed, finishing = self._hook_seconds(ba, unswapped, family, target, step,
                                               outputs=held * out_width)
        summed = pricing.summed_seconds(unswapped, target) if ba.arguments.get('exact_sums') else 0.0
        return walk.priced(operand_bytes=operand_bytes, held=held, width=out_width,
                           uniform_depth=bool(ba.arguments.get('dense')),
                           stored=_stored_bytes(ba, rows, width), itemsizes=itemsizes,
                           multiprocessors=_multiprocessors(target), step_seconds=step,
                           bandwidth=target.memory_rate, launch_seconds=target.launch_seconds, target=target,
                           partial_bytes=self._slice_bytes(ba, tile, target), serial=summed + formed,
                           tail=self._planned_tail(ba, tile, target), finishing=finishing)

    def _hook_seconds(self, ba, tile: tiling.Tiles, family: mosaic.Family, target, step: float | None, *,
                      outputs: int) -> tuple[float, float]:
        """The seconds the launch's hooks' own work takes beside its products at `tile` on `family`
        (`_hook_work`): its prologue's on each step's block of rows (`block_m x block_k` values, at one
        multiprocessor's rates), which every program forms again for each column tile it walks of them, as
        each step's wait past its products (`SplitWalk.serial`; where a rewriting warpgroup forms it beside
        the products, `rewritten`, its excess over a step's alone), and its epilogue's over the `outputs`
        values of its product it reads out, at the device's rates (`SplitWalk.stored`'s `finishing`). A
        gated residual's up product (a low-rank gate's 256 columns), its silu formed in a prologue, formed it
        again for each of its 128 column tiles at 64 columns a tile: bound by its special functions, 920 us a
        launch on an H100, where the walk priced none of them."""
        from .templates import cost
        from .templates.gemm.locality import effective_hooks

        hooks = effective_hooks(ba)
        prologue, epilogue = _hook_work(hooks, 'prologue', family), _hook_work(hooks, 'epilogue', family)
        block = tile.block_m * tile.block_k
        formed = 0.0 if prologue is None else cost.walked(cost.repeated(prologue, block), target)
        if self._prologue_rewritten(ba, family):
            formed = max(0.0, formed - (step or 0.0))
        finishing = 0.0 if epilogue is None else cost.overlapped(
            cost.units(cost.repeated(epilogue, outputs), cost.rates(target, device=True))[0], target)
        return formed, finishing

    def _slice_bytes(self, ba, config: tiling.Tiles, target) -> int:
        """One depth slice's fp32 partials as a split launch at `config` declares them
        (`mosaic_gpu._declared`, `_swapped_launch`), from the call's extents alone (no operand padded): its
        walked rows (a gathered call's table's, else its rows'; `mosaic_gpu._walked_rows`) by its width as
        `_aligned` launches it, or swapped, its width walked as the rows by its rows padded to whole column
        tiles."""
        from .templates.gemm import pricing, row_tiles

        dtype = self._operand_dtype(ba)
        rows = walked_rows(ba.arguments['tokens'], ba.arguments.get('gather'), gradient=False)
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
        (swapped, the matrix the left) and each one's decode (`pricing.step_shared_bytes`): none; an fp32
        product's parts' (`_formed`), its rows' formed in registers and its matrix's parts each streamed."""
        from .templates.gemm import pricing

        tokens, kernel = ba.arguments['tokens'], ba.arguments['kernel']
        rows, matrix = jnp.dtype(tokens.dtype).itemsize, jnp.dtype(kernel.dtype).itemsize
        if (count := self._formed(ba)) is not None:
            return (rows, 2 * count), (pricing.Decoded(0, 1), None)
        return ((matrix, rows) if tile.swapped else (rows, matrix)), (None, None)

    def _decode_split(self, ba, tile: tiling.Tiles | None, target) -> tiling.Tiles | None:
        """`tile` with depth splits (`pricing.best_splits`, rows 3622, 483, 5363, 10151); a ping-pong tile
        walks its depth whole (`Tiles.pingpong`)."""
        from .templates.gemm import pricing
        hooks = ba.arguments['hooks']
        if (tile is None or tile.pingpong or ba.arguments['exact_sums']
                or ba.arguments.get('paired') is not None or hooks.prologue is not None
                or hooks.epilogue is not None or self._scaled
                or ba.arguments.get('beside') or ba.arguments.get('chained')
                or pricing.family_of(tile, self._operand_dtype(ba), target).pairs_product):
            return tile
        dense = bool(ba.arguments.get('dense'))
        if not dense and self._generated_extents(ba)[0] > tile.block_m:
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

        family = pricing.family_of(config, self._operand_dtype(ba), target)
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
        if (not families or self._formed(ba) is not None
                or not all(self._swaps_on(family, tokens.dtype) for family in families)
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
        operands from registers (warpgroup MMA's, reading shared memory itself, ran its swapped tile slower
        than the unswapped one on an H100's decode rows, where mma.sync's ran faster on an A100's narrow
        outputs) and the rows are 16-bit."""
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
        # gradient split four ways at 64 x 128 x 32 (six stages, two programs) spilled where its
        # register model held (the GEMM compile gate), its runs' traced steps beside the running
        # sum.
        depth = ba.arguments['tokens'].shape[1]
        if config.splits > 1 and (
                not pricing.within_split_budget(target, config.splits * self._slice_bytes(ba, config, target))
                or ba.arguments['exact_sums'] or self._scaled or ba.arguments.get('paired') is not None
                or ba.arguments['hooks'].prologue is not None or ba.arguments['hooks'].epilogue is not None
                or pricing.family_of(config, self._operand_dtype(ba), target).pairs_product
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
        replay no tile holds takes its products apart."""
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
        family = pricing.family_of(config, self._operand_dtype(ba), target)
        return chained_refusal(arguments['tokens'], matrix, chained, config, family,
                                          transpose_rhs=transposed, parts=parts) is None

    def _takes_beside(self, ba, config: tiling.Tiles, target=None) -> bool:
        """Whether `config` runs the call's matrices side by side (`gmm_call`'s `beside`), as the launch
        refuses them (`beside.refusal`): the call's parts, its swap and its scales among them."""
        from .templates.gemm import beside, pricing

        arguments, hooks = ba.arguments, ba.arguments['hooks']
        widths = tuple(each.shape[1 if arguments['trans_rhs'] else 2]
                       for each in (arguments['kernel'], *arguments['beside']))
        parts = (hooks.prologue, hooks.epilogue, arguments.get('paired'), arguments.get('joined'),
                 arguments.get('gather'), arguments.get('scatter'), config.swapped or None,
                 self._scaled or None)
        family = pricing.family_of(config, self._operand_dtype(ba), target)
        return beside.refusal(config, family, widths, parts=parts, pairs=True) is None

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
        padded to whole tiles (`_aligned_operands`), its outputs sliced back; `formats` the format operands a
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
        call = self._aligned_operands(bound, target, config=config).arguments  # `_stated` reads `bound`.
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
        no launch but XLA's, against Triton's broken lowering at an H100's refused-call shape."""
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
        """`_fwd`'s launch of the call as it runs it (`_aligned_operands`), `formats` its mainloop's
        keywords."""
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
    """A kernel gradient (`grouped_matmul.tgmm_call`'s) through the template's mainloop
    (`mosaic_tgmm.tgmm`) on a GPU family's bundle or a TPU core's:
    `block_m` x `block_n` tiles of each group's gradient, its rows `block_k` at a time."""

    ROWS: ClassVar[tuple[str, ...]] = ('tokens', 'cotangent')
    KERNEL: ClassVar[str] = tiling.TGMM

    def output_sides(self, ba) -> tuple[int, int]:
        return _gradient_sides(ba)

    EXACT_SUMS: ClassVar[bool] = True
    STAGED_ROWS: ClassVar[bool] = True
    CLAIMS: ClassVar[bool] = False
    BLOCK_SCALED: ClassVar[bool] = False
    """Whether its rows-contiguous operands' block scales stream beside its rings (`MosaicMxTgmm`); a
    rows-contiguous launch's otherwise its step scales (`MosaicStepScaledTgmm`)."""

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
            out_dtype=ba.arguments['out_dtype'], k_major=self.K_MAJOR,
            step_scaled=self.K_MAJOR and not self.BLOCK_SCALED, block_scaled=self.BLOCK_SCALED,
            unstaged=self.unstaged(ba), interpret=bool(ba.arguments['interpret']),
            gathered=tuple(table is not None for table in ba.arguments.get('gather') or (None, None)),
            whole=allocations.stores_whole(self._generated_extents(ba)[0], config.block_m),
            parts=self._parts(ba, config, family))

    def _plain(self, ba) -> bool:
        # Its stages read as loaded (`unstaged`), summed by its tensor cores, unscaled, no cotangents beside,
        # ungathered (`unstaged`'s): its cotangent in parts (`_parts`).
        call = ba.arguments
        return (self.unstaged(ba) and not call.get('exact_sums') and not call.get('beside')
                and not self._scaled)

    def _parted(self, ba):
        # Its cotangent, the block whose columns its tile stages (`allocations.parts_staged`).
        return ba.arguments['cotangent'].dtype

    def _steps(self, ba, config: tiling.Tiles, family: mosaic.Family, *, tailed: bool) -> int | None:
        # The steps its kernel states its ring by, by its kernel's own rule and walk (`mosaic_tgmm.tgmm`'s:
        # `tgmm_states_steps`, `tgmm_walked`): a dense call's walk's, its last wave unbalanced and no table
        # gathering its rows, its ring no deeper than them (`mosaic_sm80._depth`); every other's trips traced,
        # its ring whole, a split's runs' among them (`_ran`: each run a group of its own). Row 15607: a rule
        # of the planner's own read an empty pair of tables as a gather.
        from .templates.gemm import mosaic_tgmm

        call = ba.arguments
        dense, whole_steps = bool(call.get('dense')), bool(call.get('whole_steps'))
        if not mosaic_tgmm.tgmm_states_steps(dense=dense, tailed=tailed, gather=call.get('gather')):
            return None
        groups = call['sizes'].shape[0]
        m, _, n = self._generated_extents(ba)
        rows = walked_rows(call['tokens'], call.get('gather'), gradient=True)
        return mosaic_tgmm.tgmm_walked(config, family, rows=rows, m=m, n=n,
                                      groups=groups, per=None if self.K_MAJOR or whole_steps else groups,
                                      dense=dense, whole_steps=whole_steps, unstaged=self.unstaged(ba),
                                      interpret=bool(call['interpret'])).steps

    def _generated_extents(self, ba) -> tuple[int, int | None, int]:
        # A gradient tile's rows are the tokens' width; its steps run over a group's rows, padded to whole
        # steps (`mosaic_tgmm.tgmm`); its columns every cotangent's side by side (`tgmm_call`'s `beside`).
        cotangents = (ba.arguments['cotangent'], *(ba.arguments.get('beside') or ()))
        return ba.arguments['tokens'].shape[1], None, sum(each.shape[1] for each in cotangents)

    def _depth_unit(self, ba, family: mosaic.Family, dtype) -> int:
        # A tile's rows take whole roles of the depth, but where its last row tile may be partial
        # (`_ragged`): there whole swizzled rows of the output's, which a TMA store's tiled view takes no
        # fewer of ("dimension 1 must have size smaller or a multiple of its tiling 64, but got 200", a
        # 200-deep kernel gradient on sm90 and sm120, in the compile gate).
        from .templates import swizzling
        from .templates.gemm import row_tiles

        if self._ragged(ba, family):
            return math.lcm(row_tiles.TMA_ROWS, swizzling.swizzle_columns(dtype, swizzling.SWIZZLE_BYTES))
        return family.role_rows

    def _padded_extents(self, ba) -> dict[str, int]:
        if self.K_MAJOR:  # a step-scaled call's operands lie as its scales do: not padded
            return {}
        depth, _, width = self._generated_extents(ba)
        # Cotangents side by side are each whole column tiles (`_takes_beside`): their rows alone run padded.
        return {'depth': depth} if ba.arguments.get('beside') else {'depth': depth, 'width': width}

    def _padded_dims(self, ba) -> list[_PaddedArgument]:
        hooks, beside = ba.arguments['hooks'], ba.arguments.get('beside') or ()
        return [('tokens', ba.arguments['tokens'], {1: 'depth'}),
                ('cotangent', ba.arguments['cotangent'], {} if beside else {1: 'width'}),
                ('prologue_operands', ba.arguments['prologue_operands'],
                 _side_dims(ba.arguments['prologue_operands'], hooks.prologue_axes, {'depth': 'depth'})),
                *([('beside', beside, ({},) * len(beside))] if beside else [])]

    def _tile(self, ba, target) -> tiling.Tiles | None:
        # The derived tile, split where its output tiles underfill a wave (`_split_tile`). An exact sum splits
        # too, its runs summed exactly and their partials by IEEE adds (`mosaic_tgmm.tgmm`): unsplit,
        # Qwen3.5-4B's key kernel gradient ran far behind the tensor cores' split sums on a GH200.
        tile = self._split_tile(ba, target)
        # A call whose programs fill less than a wave (its output tiles, each split as deep as its ring
        # allows) takes as long as its busiest program's walk, not its reads a FLOP, which the derived width
        # balances for a full wave: its width narrows while that walk, its partials' passes and their sum's
        # launch take less (`pricing.SplitWalk`). An A100's 64 x 256 gradient over 4096 rows split 16
        # ways at 64 x 128 ran behind its time at 64 x 64 split 11 ways, and four groups' 200 x 100 ones over
        # 1024 rows a group behind unsplit at 64 x 128 against 64 x 64 split 3 ways.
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
        # Where the derived tile's waves leave multiprocessors idle (`_idles`), its swapped tile besides, each
        # priced as it walks: a balanced tail's merge against the swapped tile's one wave and transpose (the
        # 4B key kernel gradient's at 8,192 to 24,576 rows priced the swapped tile below its balanced pair's).
        swapped = (self._swapped_tile(ba, target)
                   if self._swapped(ba, target) is not None and self._idles(ba, tile, target) else None)
        return min((tile, *smaller, *(() if swapped is None else (swapped,))),
                   key=lambda each: self._walk_seconds(ba, each, target))

    def _idles(self, ba, tile: tiling.Tiles, target) -> bool:
        """Whether the launch at `tile`, unsplit, leaves a wave's share of its multiprocessors idle
        (`pricing.SplitWalk.idles`): its only wave short, or its last, balanced or not."""
        if tile.splits > 1:
            return False
        walk = self._priced(ba, tile, target)
        return walk is not None and walk.idles(tile.splits)

    def _swapped(self, ba, target):
        """The dense kernel gradient `ba` as its swapped tile runs it (`Tiles.swapped`: `(dy.T x).T`, the
        cotangent its rows' operand and its rows the cotangent's, its output transposed after, `_fwd`),
        where its output's tiles fill its waves otherwise: a GH200's key kernel gradient, 2560 x 1024, takes
        nvjet's 128 x 160 over its 1024 x 2560 swapped, one wave of 128 tiles, where unswapped 160 divides no
        1024 (row 15790). On WGMMA alone, whose cotangent takes parts (`allocations.parts_staged`). None
        where it runs as it is: grouped, hooked, gathered, scaled or exactly summed, cotangents side by side,
        rows-contiguous operands, or a split's runs."""
        from .templates import mosaic_sm90

        call = ba.arguments
        families = self._families(ba, target)
        if (not families or not all(isinstance(family, mosaic_sm90.WgmmaIssuer) for family in families)
                or self.K_MAJOR or self._scaled or not call.get('dense') or call.get('whole_steps')
                or call.get('exact_sums') or call['hooks'] != NO_HOOKS or call.get('beside')
                or call.get('gather') is not None or call.get('prologue_operands')):
            return None
        return self.bind(call['cotangent'], call['tokens'], call['sizes'], out_dtype=call['out_dtype'],
                         interpret=call['interpret'], dense=True)

    def _swapped_tile(self, ba, target) -> tiling.Tiles | None:
        """The tile `ba` runs swapped (`_swapped`), derived as the swapped call's own, unsplit, of those not
        refused on the call as bound (`_refused`, where its launch's faults are recorded); None where it runs
        as it is."""
        swapped = self._swapped(ba, target)
        if swapped is None:
            return None

        def unrefused(tile: tiling.Tiles) -> bool:
            # On WGMMA (`_swaps_at`), and as its launch runs and records it: staged as the swapped call's
            # (`_staged`), swapped.
            staged = dataclasses.replace(self._staged(swapped, tile, target), swapped=True)
            return self._swaps_at(ba, tile, target) and not self._refused(ba, staged, target)

        tile = self._derived(swapped, target, unrefused)
        return None if tile is None else dataclasses.replace(tile, swapped=True)

    def _swaps_at(self, ba, tile: tiling.Tiles, target) -> bool:
        """Whether `tile` runs swapped on its own family (`Tiles.family`, a pin's or a fallback issuer's):
        WGMMA's alone (`_swapped`)."""
        from .templates import mosaic_sm90
        from .templates.gemm import pricing

        family = pricing.family_of(tile, ba.arguments['tokens'].dtype, target)
        return isinstance(family, mosaic_sm90.WgmmaIssuer)

    def _walk_seconds(self, ba, tile: tiling.Tiles, target) -> float:
        # A swapped tile's walk is the swapped call's at the tile unswapped and its output's transpose after
        # (`_fwd`): one pass reading and writing the output, its own launch.
        if not tile.swapped:
            return super()._walk_seconds(ba, tile, target)
        swapped = self._swapped(ba, target)
        if swapped is None or target.memory_rate is None:
            return math.inf
        depth, _, width = self._generated_extents(ba)
        stored = jnp.dtype(ba.arguments['out_dtype']).itemsize
        moved = 2 * ba.arguments['sizes'].shape[0] * depth * width * stored
        return (super()._walk_seconds(swapped, dataclasses.replace(tile, swapped=False), target)
                + moved / target.memory_rate + (target.launch_seconds or 0.0))

    def _split_tile(self, ba, target, admits: Callable | None = None) -> tiling.Tiles | None:
        """The derived tile for `ba` at `target` (of those `admits` takes, where given), split across depth
        where unsplit underfills a wave and the single-pass split walk (`pricing.best_splits`) prices
        cheaper; a rows-contiguous call's never (`mosaic_tgmm.tgmm`: its whole steps of a group unsplit)."""
        from .templates.gemm import pricing

        tile = self._derived(ba, target, admits)
        # Cotangents side by side run unsplit (`beside.refusal`), as a rows-contiguous call does.
        if (tile is None or self.K_MAJOR or ba.arguments.get('beside') or self.balanced(ba, tile, target)
                or self._splits(ba, tile, target) == 1):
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
        their passes (`SplitWalk.passes`), its balanced tail's saving the call's own (`_tail`)."""
        from .templates.gemm import pricing

        tail = self._planned_tail(ba, tile, target)
        ba = self._aligned(ba, target, config=tile)
        depth, _, width = self._generated_extents(ba)
        tokens, cotangent = ba.arguments['tokens'], ba.arguments['cotangent']
        itemsizes = (tokens.dtype.itemsize, cotangent.dtype.itemsize)
        rows = walked_rows(tokens, ba.arguments.get('gather'), gradient=True)
        groups = ba.arguments['sizes'].shape[0]
        whole_steps = bool(ba.arguments.get('whole_steps'))
        # Its steps whole where its runs' are or its operands lie rows-contiguous (`mosaic_tgmm.tgmm`'s).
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
                           partial_bytes=self._slice_bytes(ba, tile, target),
                           serial=pricing.summed_seconds(tile, target) if ba.arguments.get('exact_sums')
                           else 0.0, tail=tail)

    def _partials(self, ba):
        """The call `ba` writing fp32 partials, as a split's slices do (`mosaic_tgmm.tgmm`): each slice a
        group of its own, so no dense call's; a dense call's slices whole steps from its first row
        (`whole_steps`), their stages read as loaded as its own (`unstaged`)."""
        return self.bind(*ba.args, **{**ba.kwargs, 'out_dtype': 'float32', 'dense': False,
                                      'whole_steps': bool(ba.arguments.get('dense'))})

    def _stages_narrower(self, ba, family: mosaic.Family) -> bool:
        # A plain dense walk's cotangent in parts on a family taking them (`_parts`): its widths at the
        # family's staged unit whole.
        from .templates.gemm import allocations

        return self._plain(ba) and bool(ba.arguments.get('dense')) and allocations.takes_parts(family)

    def _ran(self, ba, config: tiling.Tiles, target) -> tuple:
        """The call and tile a launch at `config` runs (`_aligned`): a split one's fp32 partials, unsplit; a
        swapped one's swapped call (`_swapped`) at the tile unswapped."""
        # A swapped tile of a call that runs none stays swapped, refused as a candidate (`candidate`).
        if config.swapped and (swapped := self._swapped(ba, target)) is not None:
            return self._ran(swapped, dataclasses.replace(config, swapped=False), target)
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
        # consumer's 64 x 192 tile alone, far behind Triton's time on an H100, where every other model's
        # kernel gradient, a cooperative tile, ran ahead of it).
        # A depth some cooperative tile divides keeps its whole tiles.
        from .templates.gemm import mosaic_tgmm

        rows, _, _ = self._generated_extents(ba)
        cooperative = family.role_rows * min(family.consumers, tiling.CONSUMERS)
        prologue = ba.arguments['hooks'].prologue
        return (family.bounded_loads and rows % cooperative != 0
                and mosaic_tgmm.ragged_rows(rows, prologue=prologue, k_major=self.K_MAJOR))

    def _legal(self, ba, config: tiling.Tiles, target) -> bool:
        from .templates.gemm import pricing

        # A swapped tile only a swappable call's (`_swapped`), unsplit, and not refused on the call as bound
        # (`_refused`: its launch's faults recorded under it, not under the swapped call it runs).
        if config.swapped and (config.splits > 1 or self._swapped(ba, target) is None
                               or not self._swaps_at(ba, config, target)
                               or self._refused(ba, config, target)):
            return False
        # A split judged as its unsplit runs (`_ran`), so refused here what those cannot see: a
        # rows-contiguous call's, a pair's products', cotangents side by side (`beside.refusal`), past the
        # workspace budget.
        if config.splits > 1 and (
                self.K_MAJOR or ba.arguments.get('beside')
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
            # Cotangents side by side run their widths as given, whole column tiles (`_padded_extents`).
            whole = self._whole_extents(ba, layouts[0])[1]
            depth, width = whole['depth'], whole.get('width', width)
        return ba.arguments['sizes'].shape[0] * depth * width * 4

    def candidate(self, ba, config: tiling.Tiles, target) -> bool:
        """`_Mosaic.candidate` on a family whose products read registers loading its transposed stage in whole
        row atoms of its products (the step, `block_k`, in `Family.transposed_rows`)."""
        from .templates.gemm import pricing

        if not super().candidate(ba, config, target):
            return False
        if ba.arguments.get('beside') and not self._takes_beside(ba, config, target):
            return False
        family = pricing.family_of(config, ba.arguments['tokens'].dtype, target)
        return not (family.operands_in_registers and config.block_k % family.transposed_rows)

    def _takes_beside(self, ba, config: tiling.Tiles, target=None) -> bool:
        """Whether `config` runs the call's cotangents side by side (`tgmm_call`'s `beside`), as the launch
        refuses them (`beside.refusal`: the parts `mosaic_tgmm.tgmm` reads besides, a prologue, tables and a
        rows-contiguous layout's, and a pair's products, `Beside.gradients`)."""
        from .templates.gemm import beside, pricing

        arguments = ba.arguments
        widths = tuple(each.shape[1] for each in (arguments['cotangent'], *arguments['beside']))
        parts = (arguments['hooks'].prologue, arguments.get('gather'), self.K_MAJOR or None)
        family = pricing.family_of(config, arguments['tokens'].dtype, target)
        return beside.refusal(config, family, widths, parts=parts) is None

    BLOCKS: ClassVar[dict[str, str]] = {'rows': 'block_k', 'depth': 'block_m'}


    def _fwd(self, tokens: jax.Array, cotangent: jax.Array, sizes: jax.Array,
             prologue_operands: tuple = (), gather: tuple | None = None, beside: tuple = (), *,
             out_dtype: str, interpret: bool, hooks: Hooks = NO_HOOKS,
             exact_sums: bool = False, dense: bool = False, config: tiling.Tiles,
             return_residuals: bool = False,
             whole_steps: bool = False) -> tuple[jax.Array | tuple[jax.Array, ...], None]:
        # The call as the launch runs it, its depth and width padded to whole tiles (`_aligned_operands`), its
        # output sliced back. `whole_steps`, a dense call's split runs (`_partials`), as `mosaic_tgmm.tgmm`'s;
        # `beside`, cotangents side by side, an output each (their widths whole column tiles, unpadded).
        from .templates.gemm import mosaic_tgmm

        if config.swapped:
            # Swapped (`_swapped`): the cotangent the rows' operand and the rows the cotangent's, at the tile
            # unswapped, its output transposed back.
            out, _ = self._fwd(cotangent, tokens, sizes, out_dtype=out_dtype, interpret=interpret, dense=True,
                               config=dataclasses.replace(config, swapped=False))
            assert not isinstance(out, tuple)  # one gradient: no cotangents side by side swap
            return jnp.swapaxes(out, 1, 2), None
        target = generation.gpu_target()
        depth, width = tokens.shape[1], cotangent.shape[1]
        # Its launch's statement read from the call as bound (`_stated` aligns it as the planner does): a
        # receipt's timed tail matches the call's own extents, not its padded ones.
        bound = self.bind(tokens, cotangent, sizes, prologue_operands, gather, beside, out_dtype=out_dtype,
                          interpret=interpret, hooks=hooks, exact_sums=exact_sums, dense=dense,
                          whole_steps=whole_steps)
        call = self._aligned_operands(bound, target, config=config).arguments
        # The gradient, or with cotangents side by side one each (a tuple, `mosaic_tgmm.tgmm`'s `beside`).
        out = mosaic_tgmm.tgmm(
            call['tokens'], call['cotangent'], sizes, tiles=config, out_dtype=out_dtype,
            multiprocessors=self._programs(config, target), interpret=INTERPRETED if interpret else False,
            prologue=hooks.before(), prologue_operands=call['prologue_operands'],
            prologue_axes=hooks.prologue_axes, exact_sums=exact_sums, dense=dense, gather=gather,
            whole_steps=whole_steps, beside=tuple(call.get('beside') or ()),
            epilogue=None if hooks.epilogue is None else hooks.after(), **self._stated(bound, config, target))
        if isinstance(out, tuple):
            return tuple(each[:, :depth] for each in out), None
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
    maps to one ('depth', or 'columns' to the width; a run's columns, `axes.run_axis`, none)."""
    return tuple({dim: padded[axis] for dim, axis in enumerate(axes) if axis in padded}
                 for side, axes in zip(sides, axes_of, strict=True))


def _prologue_tiled(ba) -> bool:
    """Whether the call's prologue reads a side operand's tile (`mosaic.Family.takes_prologue_tiles`)."""
    from .templates.axes import held as held_axes

    return any(len(held_axes(axes)) > 1 for axes in ba.arguments['hooks'].prologue_axes)


def _multiprocessors(target: targets.GpuTarget) -> int:
    """`target`'s multiprocessors, which the persistent Mosaic GPU launches spread their tiles over."""
    if target.multiprocessors is None:
        raise ValueError(f"{target.generation} states no multiprocessors, which the Mosaic GPU launches read")
    return target.multiprocessors
