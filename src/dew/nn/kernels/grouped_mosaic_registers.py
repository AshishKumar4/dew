"""Dew: a grouped product's Mosaic launch's register model (`grouped_mosaic._Mosaic`'s, its own concern
beside the launch's derivation, legality and allocations): a consumer thread's live registers at a tile, its
mainloop's set (`resources.tile_registers`) beside the widest phase past it (a kernel gradient's staged
rows, a prologue's transform, a balanced tail's merge, an epilogue's values), and whether its placement
holds them (`_holds`). What the derivation admits a tile by, its launch states (`_stated`) and its
producer's ladder reads."""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax.numpy as jnp

from . import targets, tuning
from .templates.gemm import tiling
from .templates.gemm.hooks import Hooks

if TYPE_CHECKING:
    from .grouped_mosaic import _Mosaic
    from .templates import mosaic


def _held_tiles(hooks: Hooks) -> int | None:
    """The most tiles a launch's prologue holds at once (`hooks.held_tiles`: each side tile read at its first
    use, `hooks.lazily_called`), traced at the tile its launch's key traces it at (`TRACED_TILE`), once a
    kernel call's making; None where no tile calls it (`locality.tile_callable`)."""
    from dew.nn import programs

    from .grouped_launch import hook_operands
    from .templates.gemm.hooks import held_tiles
    from .templates.gemm.locality import tile_callable
    from .templates.hooks import TRACED_TILE

    if hooks.prologue is None or not tile_callable(hooks.prologue):
        return None

    def counted() -> int:
        hook = hooks.before()
        with programs.meshless():
            return held_tiles(hook, hook_operands(hook, hooks.prologue_axes, hooks.prologue_dtypes, 1,
                                                  TRACED_TILE))

    return tuning.once_a_call(hooks, ('held tiles',), counted)



class _Registers:
    """`_Mosaic`'s register model, its methods its template's (`self` a `_Mosaic`): `_registers` a consumer
    thread's, its prologue's and epilogue's shares (`_prologue_registers`, `_epilogue_registers`), and their
    hold (`_holds`)."""

    def _holds(self: _Mosaic, ba, config: tiling.Tiles, registers: int | None, target=None) -> bool:
        """Whether a consumer thread's `registers` hold at `config`, the call as it runs (`_ran`), as its
        placement holds them (`resources.plan`): within its family's cap at its consumer roles and producer,
        at its residency."""
        if registers is None:
            return True
        family, _, raised, _, producer = self.launch_roles(ba, config, target)
        if not family.budgets_registers:
            return True
        return (registers <= family.registers(raised, producer=producer)
                and config.programs <= family.programs(raised, registers, producer))

    def _registers(self: _Mosaic, ba, config: tiling.Tiles, *, merging: bool, target) -> int | None:
        # Consumer live set (`resources.tile_registers`) beside max non-overlapping phase (staged/prologue/
        # merge/epilogue); compile gate tests actual launch/residency caps (`compiling.compiled`).
        from .grouped_mosaic import _stored_dtypes
        from .templates import across, resources, stores, swizzling
        from .templates.gemm import pricing, quantized
        from .templates.gemm.hooks import column_local

        dtype = ba.arguments['tokens'].dtype
        family = self.launch_family(ba, config, target)
        columns = pricing.tile_columns(config, family)
        block = (config.block_m, columns, config.block_k)
        if not family.budgets_registers or targets.tpu(target):
            return None
        stored = _stored_dtypes(ba)
        hooks = ba.arguments['hooks']
        # The columns its epilogue reads out at once (`pricing.read_out_columns`, its kernel's `read_out`): a
        # tensor-memory accumulator's consumer loads those alone, both accumulators of a pair alike; one held
        # in registers stays whole, and an exact sum's promotion reads the issuer's native chunk (row 14311).
        native = family.chunk_columns(columns)
        read = pricing.read_out_columns(family, columns, config.staging,
                                        quantized.forms_of(hooks.out_forms, stored),
                                        local=hooks.epilogue is not None and column_local(hooks.after()))
        held_columns = min(native, read) if self._reads_out_narrow(family, columns) else native
        plain = resources.tile_registers(family, config.sharing, block, dtype,
                                         accumulator_columns=held_columns, stored=stored,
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
            # Under JAX 0.12.1.post4 an H100's gated kernel gradient at 64 x 256 so spilled past its model,
            # where 64 x 128 one consumer, the unhooked 64 x 256 and two consumers' 128 x 256 (each the same
            # share of rows) compiled spill-free (row 14297).
            cotangent = jnp.dtype(ba.arguments['cotangent'].dtype).itemsize
            prologue += -(-config.block_k * config.block_n * cotangent // (4 * resources.THREADS))
        merged = min(accumulator, across.MERGED_REGISTERS) if merging else 0
        rewrite_role = self._prologue_rewritten(ba, family)
        phases = [staged, 0 if rewrite_role else prologue, merged,
                  self._epilogue_registers(ba, config, stored, target)]
        rewrite_need = family.scalar_registers() + prologue if rewrite_role else 0
        held_second = -(-config.share * held_columns // resources.THREADS)
        paired = ba.arguments.get('paired') is not None
        second = held_second if paired else 0
        # A paired hook read out of tensor memory a chunk at a time (`Tcgen05Issuer.chunks`) runs on one chunk
        # of both accumulators while the next chunk's are loaded: under JAX 0.12.1.post4's ptxas an sm100
        # SwiGLU pair at 128 x 128 (two chunks of 64) spilled past its register model, where one chunk (128 x
        # 64), the unhooked pair at two and the pair read out 32 columns at a time compiled spill-free.
        loading = 2 * held_second if paired and hooks.epilogue is not None and read < columns else 0
        plain += second + loading
        if ba.arguments.get('exact_sums') and family.sums_in_persist:
            chunk = -(-config.share * native // resources.THREADS)
            return max(2 * chunk + resources.CONTROL_REGISTERS, plain + max(phases), rewrite_need)
        if ba.arguments.get('exact_sums'):
            held = plain + (accumulator if family.operands_in_registers else 0)
            # An fp32 product's rows' parts are held beside both sums as its step's products run (`_formed`).
            parts = prologue if self._formed(ba) is not None else 0
            return max(2 * (accumulator + second) + parts + resources.CONTROL_REGISTERS, held + max(phases),
                       rewrite_need)
        return max(plain + max(phases), rewrite_need)

    def _reads_out_narrow(self: _Mosaic, family: mosaic.Family, columns: int) -> bool:
        """Whether the launch's finish reads its tensor-memory accumulators out at a hook's narrowed read-out
        (`hooks.read_out`, `mosaic_gpu._finished`), which its register model then holds (row 14311): a
        product's on a family keeping them in tensor memory; a kernel gradient's finish reads its issuer's
        native chunks whatever its hook (`mosaic_tgmm._stored_chunks`)."""
        return not self.STAGED_ROWS and bool(family.tensor_columns(columns, 1))

    def _prologue_registers(self: _Mosaic, ba, config: tiling.Tiles, target=None) -> int:
        """A prologue's transform of a consumer's share of the rows' stage: that share and each side tile of
        its shape widened to fp32 as the hook computes them, and its result in the stage's dtype (as
        sm90's compiles of a norm's, a cast's and SwiGLU's gate tile held them). Vector
        sides are a share's broadcasts, held within it. The forward's products take the result from
        registers (`mosaic_gpu._gmm_step`), each step's held until its products are done, so beside it each
        step its family keeps in flight (`Family.in_flight`) still holds its own; the kernel gradient
        rewrites its stage (`STAGED_ROWS`) and holds none; a family's own role rewriting it
        (`_prologue_rewritten`) transforms a role's rows of the stage at a time (`mosaic_gpu._prologue_stage`)
        and holds none past it; an fp32 product's rows' parts (`_formed`) as its value, past its step none."""
        from .templates import resources
        from .templates.axes import held as held_axes
        from .templates.gemm import pricing
        from .templates.gemm.locality import effective_hooks

        hooks, formed = ba.arguments['hooks'], self._formed(ba)
        if hooks.prologue is None and formed is None:
            return 0
        # Its tile and side tiles, as many as its program holds at once where fewer (`_held_tiles`: a sum of
        # many ranges, each read at its first use).
        tiles = 1 + sum(len(held_axes(axes)) > 1 for axes in hooks.prologue_axes)
        tiles = min(tiles, _held_tiles(effective_hooks(ba)) or tiles)
        stored = jnp.dtype(ba.arguments['tokens'].dtype).itemsize if formed is None else 2 * formed
        family = pricing.family_of(config, self._operand_dtype(ba), target)
        rewritten = self._prologue_rewritten(ba, family)
        # A role's rows of the stage at a time: a product's `[rows, depth]`, a gradient's `[rows, width]`.
        share = (family.rewriting.role_rows * (config.block_m if self.STAGED_ROWS else config.block_k)
                 if rewritten else config.share * config.block_k)
        in_flight = 0 if self.STAGED_ROWS or rewritten or formed is not None else family.in_flight
        # A family whose products read registers casts the result into its left operand's fragments
        # (`MmaIssuer._left`) beside the result itself: a cast forward on sm80 at 64 x 128 x 64 spilled under
        # a cap its model, without the cast's copy, held enough.
        copies = 1 + in_flight + (family.operands_in_registers and not self.STAGED_ROWS)
        return -(-share * (tiles * 4 + copies * stored) // (4 * resources.THREADS))

    def _epilogue_registers(self: _Mosaic, ba, config: tiling.Tiles, stored: tuple, target=None) -> int:
        """The epilogue's values beyond the mainloop's held set, delegated to `pricing.epilogue_registers`
        (row 11982)."""
        from .templates.axes import held as held_axes, run_index
        from .templates.gemm import pricing, quantized
        from .templates.gemm.hooks import epilogue_live_registers, read_out

        hooks = ba.arguments['hooks']
        family = pricing.family_of(config, self._operand_dtype(ba), target)
        columns = pricing.tile_columns(config, family)
        if hooks.epilogue is None:
            return pricing.epilogue_registers(family, config.share, columns, stored, staging=config.staging)
        out_dtypes = hooks.out_dtypes or stored
        forms = quantized.forms_of(hooks.out_forms, out_dtypes)
        hooked = read_out(family, (config.share, columns), out_dtypes, forms, config.staging, hooks.after())
        # A column side's slice the hook reads beside each read-out (row 14311); a pair's allowance whole.
        sliced = (hooked.columns if hooked.columns is not None and self._reads_out_narrow(family, columns)
                  else columns)
        vectors = sum(family.column_registers(sliced, side.dtype)
                      for side, axes in zip(ba.arguments.get('epilogue_operands', ()), hooks.epilogue_axes,
                                            strict=True) if held_axes(axes) == ('columns',))
        vectors += family.column_registers(columns, jnp.float32) if hooks.accumulators > 1 else 0
        # A `runs` side's runs together one tile (`axes.run_axis`: each a `runs`-th of its columns).
        tiles = tuple(side.dtype for side, axes in zip(ba.arguments.get('epilogue_operands', ()),
                                                       hooks.epilogue_axes, strict=True)
                      if len(held_axes(axes)) > 1 and run_index(axes) == 0)
        traced = epilogue_live_registers(hooks, family, config, out_dtypes, target)
        # A reduced or summed output's write masks the slices a block's columns touch, a chunk at a time.
        staged = quantized.outputs((config.share, columns), out_dtypes, forms, family.sliced_columns)
        written = quantized.written_registers(staged, config.share, (config.staging or (columns,))[0])
        return pricing.epilogue_registers(family, config.share, columns, out_dtypes, vectors=vectors,
                                          tiles=tiles, has_hook=True, staging=config.staging,
                                          hooked=hooked.columns, traced=traced, written=written)
