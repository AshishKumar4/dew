"""Dew: a grouped product's CUTLASS launches (`CutlassGmm`, `CutlassTgmm`: the dew-cutlass wheel's grouped
GEMM and weight gradient as XLA FFI calls), `grouped_matmul`'s, and the record of the kernel its build holds
(`cutlass_tile`)."""

from __future__ import annotations

import dataclasses
import importlib
from typing import ClassVar

import jax
import jax.numpy as jnp
from jax.experimental.xla_metadata import set_xla_metadata

from dew.nn import sharding
from dew.telemetry.instrumentation import LAUNCH

from . import generation
from .grouped_launch import _GroupedLaunch
from .templates.axes import GROUPS
from .templates.gemm import shares_matrix, tiling
from .templates.gemm.hooks import NO_HOOKS, Hooks


def _cutlass_call(target: int, out: jax.ShapeDtypeStruct, *operands, **attributes) -> jax.Array:
    """dew_cutlass's FFI call of the `target`-th of the targets the wheel names (`dew_cutlass.TARGETS`: its
    grouped GEMM, then its weight gradient) on `operands`, giving `out`, a mapped call running its maps in
    turn, one launch each (row 4389: JAX's FFI batching refuses a call that states no rule). Under a
    checked `shard_map` its operands vary alike and its result varies as they do (`sharding.varied_alike`,
    `sharding.computed_from`): an FFI call requires the first and states its result's type as given, so a
    layer's matrices sliced at each device's own layer (`CutlassGmm._fwd`) were typed the same on every
    device. It carries the digest of the launch tracing it (`instrumentation.LAUNCH`),
    which a tuning run reads its reach by (`tuning_run.reach`)."""
    from dew.nn.kernels.templates import launch_names

    name = importlib.import_module('dew_cutlass').TARGETS[target]
    call = jax.ffi.ffi_call(name, sharding.computed_from(out, *operands), vmap_method='sequential')
    # Its launch's digest a frontend attribute (`instrumentation.LAUNCH`): its target names no launch.
    if (digest := launch_names.launch_digest()) is None:
        return call(*sharding.varied_alike(operands), **attributes)
    with set_xla_metadata(**{LAUNCH: digest}):
        return call(*sharding.varied_alike(operands), **attributes)


def cutlass_tile(architecture: str, out_dtype) -> tiling.Tiles:
    """Dew's record of the kernel the installed dew_cutlass instantiates for `architecture` writing
    `out_dtype`, as Dew's records name a launch (row 4323): the build's own statement of its compiled types
    (`dew_cutlass.KERNELS`: its tile, stages, consumer threads, cluster rows and instruction family), a
    fact of that binary, not a derivation. Its kernels band no column tiles."""
    from .templates import resources

    kernel = importlib.import_module('dew_cutlass').KERNELS[(architecture, jnp.dtype(out_dtype).name)]
    rows, columns, depth = kernel.tile
    warpgroups = kernel.consumers // resources.THREADS
    if kernel.cluster == 2 and warpgroups == 1 and kernel.instructions in PAIRED:
        # One warpgroup's product spanning a pair of multiprocessors (`Family.pairs_product`, a B200 build's
        # 2-SM tcgen05 MMA): its tile the pair's, each CTA's rows and the right operand's columns its half
        # (`pricing.tile_rows`, `tile_columns` span them back).
        return tiling.Tiles(rows // 2, columns // 2, depth, kernel.stages, 1, warpgroups=1, cluster=2,
                            family=PAIRED[kernel.instructions])
    return tiling.Tiles(rows, columns, depth, kernel.stages, 1, warpgroups=warpgroups, cluster=kernel.cluster,
                        family=kernel.instructions)


PAIRED = {'tcgen05': 'tcgen05.pair'}
"""Dew's bundle whose products span a pair of multiprocessors for each instruction family a dew_cutlass
build names (`cutlass_tile`): a B200 build's 2-SM kernel, its tile one warpgroup over a cluster of two, which
Dew's `tcgen05` takes no product of (dew-cutlass-cu13 0.2.4's sm100 record refused by `Tiles`, 2026-12-01)."""


class _Cutlass(_GroupedLaunch[tiling.Tiles]):
    """CUTLASS's grouped GEMMs (`kernels/cutlass`, the dew-cutlass wheel) as XLA FFI calls: on Ampere and
    every 8.x part, CUTLASS 2's grouped kernel; on Hopper, CUTLASS 3's pointer-array cooperative kernel on a
    pair of multiprocessors; bf16 operands and bf16 or fp32 out, each group's shape set up on the device. A
    vendored production route on the cells where it measured faster than the template (`DECLARED`), and by
    name elsewhere, at the one kernel its build holds for the GPU and output (`tile`, the build's own record
    of it, `cutlass_tile`)."""
    name: ClassVar[str] = 'cutlass'
    calibration_family: ClassVar[str | None] = "gemm"
    config_cls: ClassVar[type[tiling.Tiles]] = tiling.Tiles

    def eligible(self, ba, target) -> bool:
        return generation.cutlass_build(target) is not None and self.in_contract(ba)

    def tile(self, ba) -> tiling.Tiles | None:
        """The record of the kernel the build holds for the GPU being selected for (`generation.gpu_target`,
        `generation.cutlass_build`) writing the call's output (`cutlass_tile`); None where it holds none."""
        built = generation.cutlass_build(generation.gpu_target())
        return None if built is None else cutlass_tile(built, ba.arguments['out_dtype'])

    @staticmethod
    def in_contract(ba) -> bool:
        """Whether its kernels take the call wherever dew_cutlass holds them (`eligible` adds the installed
        library's generations): bf16 operands, bf16 or fp32 out, int32 sizes, every extent a multiple of 8
        elements (16-byte aligned rows of every operand and output, as its TMA copies and each group's
        pointers need), no epilogue or exact sums, compiled (no interpreter), a matrix a group (none shared,
        `shares_matrix`: its groups' pointers each their own matrix's). A stack's layer it reads as a slice of
        its matrices, and rows a prologue forms (its sides by row or depth, none by group) as XLA forms them
        before the call (`_formed`)."""
        hooks = ba.arguments['hooks']
        operands = [value for name, value in ba.arguments.items()
                    if name in ('tokens', 'kernel', 'cotangent')]
        extents = {extent for operand in operands for extent in operand.shape[1:]}
        return (all(operand.dtype == jnp.bfloat16 for operand in operands)
                and jnp.dtype(ba.arguments['out_dtype']) in (jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float32))
                and ba.arguments['sizes'].dtype == jnp.int32 and all(extent % 8 == 0 for extent in extents)
                and hooks.epilogue is None and hooks.out_dtypes is None and not hooks.out_forms
                and not any(GROUPS in axes for axes in hooks.prologue_axes)
                and not ba.arguments.get('exact_sums')
                and not ('kernel' in ba.arguments and shares_matrix(
                    ba.arguments['kernel'].shape[0], ba.arguments['sizes'].shape[0],
                    stacked=ba.arguments.get('first') is not None))
                and not ba.arguments['interpret'])

    def derived(self, ba, target) -> tiling.Tiles | None:
        # Its build's kernel for `target` (`tile` there), sized to every part of its architecture; none for a
        # call its kernels do not take (`in_contract`), so no fit of a tile it cannot run is asked.
        if not self.in_contract(ba):
            return None
        with generation.as_target(target):
            return self.tile(ba)

    def legal(self, ba, config: tiling.Tiles, target) -> bool:
        """Whether `config` runs the call on `target`: its build's one kernel there (`derived`), which CUTLASS
        sized to every part of its architecture, its shared memory and registers its own; a pin or a tuned
        pick names it, of a call its kernels take."""
        return config == self.derived(ba, target)


def _formed(tokens: jax.Array, prologue_operands: tuple, hooks: Hooks) -> jax.Array:
    """The rows a CUTLASS launch multiplies: `tokens` through the call's prologue where it has one, formed by
    XLA before the call in the tokens' dtype, as `gemm`'s portable program forms them (the copy a call naming
    CUTLASS takes where the template forms them tile by tile: an input-scaled MoE's rows times their routing
    weights). Rows read through tables hand on before a CUTLASS launch
    (`grouped_matmul`'s 'tables' need). Its side operands' dimensions of one the launch squeezed out
    (`Hooks.prologue_broadcast`) come back as dimensions of one, the arrays the call was given, where a
    kernel's tile broadcasts them across its own (`Hooks.before`): a `[rows, 1]` side a hook reduces along
    its singleton reads one value a row, as the portable program's. As that program, it
    forms the whole array at once, every row through the hook (`gemm`'s hooks act on each row's values);
    rows in column ranges (`Hooks.ranges`) each range's, its further ranges' sides dropped (the rows)."""
    prologue = hooks.prologue
    if prologue is None:
        return tokens
    assert callable(prologue), prologue
    positions = hooks.prologue_broadcast or ((),) * len(prologue_operands)
    sides = tuple(jnp.expand_dims(side, where) if where else side
                  for side, where in zip(prologue_operands, positions, strict=True))
    ranges = jnp.split(tokens, hooks.ranges, axis=-1)
    return jnp.asarray(prologue(*ranges, *sides[hooks.ranges - 1:]), tokens.dtype)


@dataclasses.dataclass(frozen=True)
class CutlassGmm(_Cutlass):
    """A grouped product (`grouped_matmul.gmm_call`'s) through CUTLASS (the wheel's grouped GEMM target,
    `dew_cutlass.TARGETS`)."""

    ROWS: ClassVar[tuple[str, ...]] = ('tokens',)

    def _fwd(self, tokens: jax.Array, kernel: jax.Array, sizes: jax.Array,
             prologue_operands: tuple = (), epilogue_operands: tuple = (), paired: jax.Array | None = None,
             first: jax.Array | None = None, gather: jax.Array | None = None,
             scatter: jax.Array | None = None, joined: jax.Array | None = None, beside: tuple = (),
             chained: tuple = (), *, out_dtype: str,
             trans_rhs: bool, interpret: bool,
             hooks: Hooks = NO_HOOKS, exact_sums: bool = False,
             dense: bool = False, config: tiling.Tiles, return_residuals: bool = False):
        # No epilogue, second matrix or exact sums: the launch is not eligible for them (`_Cutlass.eligible`);
        # a dense call is one group, as any.
        del epilogue_operands, paired, gather, scatter, interpret, exact_sums, dense, config, joined, beside
        del chained
        tokens = _formed(tokens, prologue_operands, hooks)
        if first is not None:
            # A stacked layer's call (a scanned stack's, `gemm._grouped`) reads its groups' matrices from the
            # stack's `first`: the library takes one array of them, so it gets the layer's as a slice, the
            # copy a stack read whole made before the scanned default (row 4074).
            kernel = jax.lax.dynamic_slice_in_dim(kernel, first, sizes.shape[0])
        importlib.import_module('dew_cutlass').registered()
        width = kernel.shape[1] if trans_rhs else kernel.shape[2]
        out = jax.ShapeDtypeStruct((tokens.shape[0], width), jnp.dtype(out_dtype))
        return _cutlass_call(0, out, tokens, kernel, sizes, transpose_w=trans_rhs), None


@dataclasses.dataclass(frozen=True)
class CutlassTgmm(_Cutlass):
    """A kernel gradient (`grouped_matmul.tgmm_call`'s) through CUTLASS (the wheel's weight-gradient target,
    `dew_cutlass.TARGETS`): each group's
    gradient a GEMM over its rows, an empty group's zero, its pair splitting the gradient's rows."""

    ROWS: ClassVar[tuple[str, ...]] = ('tokens', 'cotangent')
    GROUP_TILES: ClassVar[bool] = True

    def tile(self, ba) -> tiling.Tiles | None:
        # Dew's record of a kernel gradient pairs no row tiles (`tiling.Tiles.cluster`: `tgmm` takes no
        # pair), whatever cluster the binary's kernel runs on, but where one product spans the pair
        # (`PAIRED`), the pair the product's own.
        tile = super().tile(ba)
        if tile is None or tile.family in PAIRED.values():
            return tile
        return dataclasses.replace(tile, cluster=1)

    def _fwd(self, tokens: jax.Array, cotangent: jax.Array, sizes: jax.Array,
             prologue_operands: tuple = (), gather: tuple | None = None, beside: tuple = (),
             epilogue_operands: tuple = (), *, out_dtype: str, interpret: bool, hooks: Hooks = NO_HOOKS,
             exact_sums: bool = False, dense: bool = False, config: tiling.Tiles,
             return_residuals: bool = False):
        # No epilogue (`_Cutlass.eligible`), so none of its sides either.
        del gather, beside, epilogue_operands, interpret, exact_sums, dense, config  # as `CutlassGmm._fwd`'s
        tokens = _formed(tokens, prologue_operands, hooks)
        importlib.import_module('dew_cutlass').registered()
        out = jax.ShapeDtypeStruct((sizes.shape[0], tokens.shape[1], cotangent.shape[1]),
                                   jnp.dtype(out_dtype))
        return _cutlass_call(1, out, tokens, cotangent, sizes), None
