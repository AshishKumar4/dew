"""Dew: a grouped product's launches' shared base (`_GroupedLaunch`): its interpretation, its outputs'
sides, and the sizes it benchmarks, for `grouped_matmul`'s launches."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Hashable
from typing import ClassVar

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental.pallas import mosaic_gpu as plgpu

from dew import _cache
from dew.nn.kernels.templates.axes import whole
from dew.nn.kernels.templates.gemm import tiling

from . import tuning
from .templates import base
from .templates.gemm.hooks import NO_HOOKS, Hooks
from .templates.hooks import TRACED_TILE

INTERPRETED = plgpu.InterpretGPUParams(out_of_bounds_reads="uninitialized")
"""How a CPU interprets the template's launches on a GPU family: a read past an operand's rows, which a TMA
load zeroes, gives the poison every buffer starts with (NaN), as an output a kernel fails to store does, so
the interpreter shows both. A TPU core's interprets them as a TPU runs them, its DMAs and VMEM
(`mosaic_tpu.VmemRings.kernel`)."""


def _product_sides(ba) -> tuple[int, int]:
    """A product's output: its tokens by its kernel's width."""
    kernel = ba.arguments['kernel']
    return ba.arguments['tokens'].shape[0], kernel.shape[1 if ba.arguments['trans_rhs'] else 2]


def _gradient_sides(ba) -> tuple[int, int]:
    """A kernel gradient's output: its tokens' width (its depth; one range's of rows in column ranges,
    `Hooks.ranges`) by its cotangent's, the tokens the contraction."""
    hooks = ba.arguments.get('hooks', NO_HOOKS)
    return ba.arguments['tokens'].shape[1] // hooks.ranges, ba.arguments['cotangent'].shape[1]


def _sizes(groups: int, seed: int, rows: int) -> jax.Array:
    """Group sizes summing to `rows` over `groups`, drawn unevenly, the first left empty where there are
    several, as a step routes them; a dense call's one group every row (emptied, its share's sum was zero
    and its sizes NaN cast to integers)."""
    shares = np.random.default_rng(seed).dirichlet(np.ones(groups))
    if groups > 1:
        shares[0] = 0.0
    sizes = np.floor(shares / shares.sum() * rows).astype(np.int32)
    sizes[-1] += rows - sizes.sum()
    return jnp.asarray(sizes)


def walked_rows(tokens, gather, *, gradient: bool) -> int:
    """The rows a grouped call's product walks: its `tokens`', or its `gather` table's where it gathers its
    tokens; a kernel gradient's (`gradient`) its tokens' table (`gather`'s first), else its cotangent's, the
    tokens then whole. Its callers read a bound call's arguments by name: tokamax builds a bound call's
    positional arguments afresh at each read, a pricing's per config."""
    if gradient:
        return next((table for table in gather or () if table is not None), tokens).shape[0]
    return (tokens if gather is None else gather).shape[0]


def tgmm_gather(gather: tuple | None) -> tuple | None:
    """A kernel gradient's `gather` as every reader of its call takes it (its op, `grouped_matmul.tgmm_call`;
    its launch's binding, `_GroupedLaunch.bind`; its kernel, `mosaic_tgmm.tgmm`): its pair of tables, or None
    where it has no table for either operand, an empty pair of them gathering no rows (row 15607)."""
    if gather is None:
        return None
    if len(gather) != 2:
        raise ValueError(f"a kernel gradient's gather is a table or None for each of its two operands, not "
                         f"{len(gather)} of them")
    return None if all(table is None for table in gather) else tuple(gather)


def epilogue_extent(hooks: Hooks) -> int:
    """The square tile an epilogue is traced at (`hook_operands`): `TRACED_TILE`, widened to whole units of
    each output a form narrows (`quantized.Form.unit`: a narrowed read's `ways` runs, `wide.Narrowed`)."""
    from .templates.gemm import quantized

    return math.lcm(TRACED_TILE, *(form.unit for form in quantized.forms_of(
        hooks.out_forms, hooks.out_dtypes or ()) if form is not None and form.narrowed))


def hook_operands(hooks: Hooks, name: str, tiles: int = 1,
                  extent: int = TRACED_TILE) -> tuple[jax.ShapeDtypeStruct, ...]:
    """The operands a kernel traces `hooks`' `name` hook ('prologue', 'epilogue') on at an `extent` square
    tile (`_GroupedLaunch.traced`'s, a launch's walk's pricing of its hooks): its `tiles` tiles of its first
    dtype, then each side tile as the hook takes it there (`Hooks.side_tiles`), of the dtypes after."""
    from .templates.gemm.locality import dense_hook_shape

    hook = hooks.after() if name == 'epilogue' else hooks.before()
    tile, *sides = getattr(hooks, name + '_dtypes')
    rows, columns = dense_hook_shape(hook, (extent, extent))
    sizes = {'rows': rows, 'groups': rows, 'depth': columns, 'columns': columns}
    return (jax.ShapeDtypeStruct((rows, columns), tile),) * tiles + hooks.side_tiles(name, sizes, sides)


class _GroupedLaunch[Config: Hashable](base.Template[Config]):
    """A grouped launch: its config the one it derives (`base.Template.derived`), its group sizes drawn as a
    step routes them."""
    # Annotations stay evaluated (no postponed annotations in this module):
    # tokamax serializes a launch's arguments into the program by their types.
    HOOKS: ClassVar[tuple[str, ...]] = ('hooks',)

    # A direct call, like gemm's full route, reuses hook analyses between legality and emission.
    __call__ = tuning.one_call(base.Template.__call__)

    def bind_hooks(self, *args, **kwargs):
        """Bind the logical operands and restrict their hooks before selecting a local summation mode."""
        return self._hooks_stated(super().bind(*args, **kwargs))

    def bind(self, *args, **kwargs):
        """tokamax's binding, its hooks stating the dtypes a kernel traces them at (`_hooks_stated`), a kernel
        gradient's empty pair of tables none (`tgmm_gather`), and the sums a call leaves to its launch
        (`exact_sums` None, `grouped_matmul.gmm_call`) its launch's (`sums_exactly`), so every bound launch
        keys, derives and runs one statement of them."""
        ba = self.bind_hooks(*args, **kwargs)
        if isinstance(ba.arguments.get('gather'), tuple) and tgmm_gather(ba.arguments['gather']) is None:
            ba = type(ba)(ba.op, {**ba.arguments, 'gather': None})
        if 'exact_sums' in ba.arguments and ba.arguments['exact_sums'] is None:
            return type(ba)(ba.op, {**ba.arguments, 'exact_sums': self.sums_exactly(ba)})
        return ba

    def sums_exactly(self, ba) -> bool:
        """Whether the launch sums exactly a call that leaves its sums to it: never, unless it states
        otherwise (`grouped_mosaic._Mosaic`)."""
        del ba
        return False

    def _hooks_stated(self, ba):
        """`ba`, its hooks stating the dtypes a kernel traces them at where the call left them unstated (a
        launch called itself): the prologue's at the tokens' and its side operands' dtypes, the epilogue's at
        the fp32 accumulator's and its side operands', as `templates.gemm` states them, so every bound
        launch's hooks key alike (`traced`)."""
        hooks = ba.arguments.get('hooks', NO_HOOKS)
        if not isinstance(hooks, Hooks):  # a stored launch's, already keyed (`traced`)
            return ba

        def named(*arrays) -> tuple[str, ...]:
            return tuple(jnp.dtype(array.dtype).name for array in arrays)

        stated = dataclasses.replace(
            hooks, prologue_dtypes=hooks.prologue_dtypes or (() if hooks.prologue is None else named(
                ba.arguments['tokens'], *ba.arguments.get('prologue_operands', ()))),
            epilogue_dtypes=hooks.epilogue_dtypes or (() if hooks.epilogue is None else (
                'float32', *named(*ba.arguments.get('epilogue_operands', ())))),
            accumulators=1 if ba.arguments.get('paired') is None else 2,
            # Its epilogue's sides by group read at a tile's one group (`Hooks.group_tiles`): stated of an
            # epilogue alone, so a call of no hooks binds `NO_HOOKS` as it is, which its plans compare with.
            group_tiles=self.GROUP_TILES and hooks.epilogue is not None)
        if self.name == 'mosaic' and (stated.prologue is not None or stated.epilogue is not None):
            from .templates.gemm.locality import bound
            # Its epilogue bound too, a grouped call's alike (row 15311): eligibility, derivation, tuning and
            # emission all read the restricted program it emits, a handed-off call's its whole one.
            stated = bound(stated, ba.arguments, epilogue=True)
            if stated.handed is not None:
                # Handed off whole (no fragment computes it): the launch's the bare product, bound and
                # qualified with no epilogue nor its sides, which the call's whole-output evaluator keeps
                # (`grouped_matmul._output_launch`, its stated arguments; row 18021).
                stated = dataclasses.replace(stated, epilogue_axes=(), epilogue_dtypes=(), group_tiles=False,
                                             accumulators=1, out_forms=None, out_dtypes=None)
                bare = {**ba.arguments, 'hooks': stated, 'epilogue_operands': (), 'out_dtype': 'float32'}
                if bare.get('paired') is not None and bare.get('joined') is None:
                    bare['paired'] = None
                return type(ba)(ba.op, bare)
            return type(ba)(ba.op, {**ba.arguments, 'hooks': stated})
        return ba if stated == hooks else type(ba)(ba.op, {**ba.arguments, 'hooks': stated})

    HANDED_EPILOGUE: ClassVar[bool] = False
    """Whether a grouped call's epilogue is bound only once its route is chosen, handed the whole output
    where no fragment computes it (`grouped_matmul._output_launch`), not at binding."""

    def binds_epilogue(self, ba) -> bool:
        """Whether binding `ba` binds its epilogue to its fragment (`locality.bound`): a dense call's, and a
        grouped call's whose launch hands none off (`HANDED_EPILOGUE`)."""
        return bool(ba.arguments.get('dense')) or not self.HANDED_EPILOGUE

    def dense_hook_geometry(self, ba, config, target) -> bool:
        """Whether `config`'s fragment spans every axis the call's hooks need whole: every one, for a
        launch whose fragments run no hook program (CUTLASS's contract refuses one apart)."""
        del ba, config, target
        return True

    def tiled_hooks(self, ba) -> bool:
        """Whether every hook the launch binds runs as a fragment of its whole program (`locality`)."""
        hooks = ba.arguments['hooks']
        if hooks.handed is not None and not self.HANDED_EPILOGUE:
            # A handed-off epilogue runs on the whole output only where the chosen route hands the call to
            # it (`grouped_matmul._output_launch`); any other launch would run the bare product (row 15323).
            return False
        if hooks.prologue is None and hooks.epilogue is None:
            return True
        from .templates.gemm.locality import admitted
        return admitted(hooks, epilogue=self.binds_epilogue(ba))

    ROWS: ClassVar[tuple[str, ...]]
    GROUP_TILES: ClassVar[bool] = False
    """Whether each tile is one group's (a kernel gradient's `[depth, width]` matrix), which its binding
    states in its hooks (`Hooks.group_tiles`): its epilogue's sides by group read at the tile's group
    (row 17738), and its epilogue's 'rows' the gradient's depth, not tokens (`token_sides`, row 17737)."""
    """The operands whose rows the launch's groups split: a product's `tokens`, a kernel gradient's
    `tokens` and `cotangent`."""

    def padded(self, ba, config: Config) -> float | None:
        """A dense call's (`dense`) output grid, its rows tiled by `block_m` and its columns by `block_n`
        (`tuning.KernelOp.padded`), the output's sides its launch's (`output_sides`); None for a grouped
        call, whose groups' rows a step routes, for a tile of no such blocks (a TPU's), and for a launch
        that states no sides."""

        sides = self.output_sides(ba)
        if not ba.arguments.get('dense') or not isinstance(config, tiling.Tiles) or sides is None:
            return None
        rows, width = sides
        grid = whole(rows, config.block_m) * whole(width, config.block_n)
        return 1 - rows * width / grid if grid else None

    def pinned(self, ba, *, exact: bool = False):
        """`tuning.KernelOp.pinned`, no pin of a launch's own key read while a hook of the call is a user's
        not yet bound to a tile (keyed alike, `traced`: a pin taken for another hook's call would match it,
        row 15303) or its epilogue is handed off whole (no launch runs it: a bare call's pin would, row
        15324), its kind's pin still where not `exact`; the bound launch reads its own."""
        from .templates.gemm.locality import tile_callable

        hooks = ba.arguments.get('hooks', NO_HOOKS)
        if hooks.handed is not None or any(hook is not None and not tile_callable(hook)
                                           for hook in (hooks.prologue, hooks.epilogue)):
            pins = dict(_cache.KERNEL_PINS.value)
            return self.completed(ba, pins[type(self)]) if not exact and type(self) in pins else None
        return super().pinned(ba, exact=exact)

    def output_sides(self, ba) -> tuple[int, int] | None:
        """The rows and columns of a dense call's output its tiles cover (`padded`): a product's
        (`MosaicGmm`) and a kernel gradient's (`MosaicTgmm`) each their own; None here."""
        return None

    def prepared(self, name: str, value):
        """The launch's `Hooks` as every launch takes them (`tuning.KernelOp.prepared`): its prologue and
        epilogue each prepared, an explicit caller's and an inferred fusion's alike (`tuning.prepared`)."""
        if not isinstance(value, Hooks):
            return super().prepared(name, value)
        def prepare(hook):
            if hook is None or isinstance(hook, tuning.Prepared):
                return hook
            return tuning.once_a_call(hook, ("prepared_grouped_hook",), lambda: tuning.prepared(hook))

        return dataclasses.replace(value, prologue=prepare(value.prologue), epilogue=prepare(value.epilogue))

    def traced(self, name: str, value: Callable | str | None) -> str | None:
        """The launch's `Hooks` as its picks key them (`tuning.KernelOp.traced`): each hook by what it
        computes (`tuning.program`) as a kernel traces it (`Hooks.before`, `Hooks.after`), at a
        `TRACED_TILE` square tile and each side tile as its axes lay it out there, in the dtypes the hooks
        state, beside their axes, squeezed positions and output dtypes; an already traced key as it is."""
        if not isinstance(value, Hooks):
            return value if isinstance(value, str) else None

        from .templates.gemm.hooks import local_unit
        from .templates.gemm.locality import tile_callable

        traced = epilogue_extent(value)

        def program(name: str, tiles: int = 1, extent: int = TRACED_TILE) -> str | None:
            hook = value.after() if name == 'epilogue' else value.before()
            if not callable(hook):
                return None
            if not tile_callable(hook):
                # A user's hook not yet restricted to a tile (a grouped epilogue before its route binds it)
                # is never called at a tile's shape (row 15228), nor keyed by its code: an unbound hook
                # keys alike, its sides' axes and dtypes beside; its restriction keys the launch it emits.
                return 'unbound hook'
            return tuning.program(hook, *hook_operands(value, name, tiles, extent))

        # A column-local epilogue (`hooks.ColumnLocal`) is read out a chunk at a time, another kernel than
        # the same hook read out whole: keyed apart, at its unit where a block of columns (`local_unit`),
        # every other hook's key as it was.
        unit = local_unit(value.epilogue)
        local = () if unit is None else ('column-local',) if unit == 1 else ('column-local', unit)
        if value.store_required:
            local += ('required-store',)
        if value.formation is not None:
            local += ('formation', value.formation)
        return "hooks:" + repr((program('prologue'), program('epilogue', value.accumulators, traced),
                                value.prologue_axes, value.epilogue_axes, value.out_dtypes,
                                value.prologue_broadcast, value.epilogue_broadcast, value.accumulators,
                                value.out_forms, *local))

    def keyed(self, ba):
        """`tuning.KernelOp.keyed`, a call's tables (`gather`, `scatter`) bucketed as the tokens' rows are,
        and each side operand's dimension that follows the rows bucketed with the product's rows (the
        tokens', `ROWS`, or a gathered call's table's, `_rows_of`), so the launch a key measures loads side
        tiles over all its rows, and a kernel gradient's table meets its ungathered operand at one count."""
        keyed = super().keyed(ba)
        arguments = dict(keyed.arguments)
        for name in ('gather', 'scatter'):
            if arguments.get(name) is not None:
                arguments[name] = jax.tree.map(tuning.bucketed, arguments[name])
        rows = next(iter(jax.tree.leaves(arguments.get('gather'))), arguments['tokens']).shape[0]
        hooks = ba.arguments.get('hooks', NO_HOOKS)
        for name, axes_of in (('prologue_operands', hooks.prologue_axes),
                              ('epilogue_operands', hooks.epilogue_axes)):
            # The sides whose 'rows' are the tokens': a product's prologue's and epilogue's, a kernel
            # gradient's prologue's alone (`GROUP_TILES`: its epilogue's 'rows' its depth, row 17737).
            if name in arguments and (name == 'prologue_operands' or not self.GROUP_TILES):
                arguments[name] = tuple(
                    jax.ShapeDtypeStruct(tuple(rows if axis == 'rows' else extent
                                               for axis, extent in zip(axes, side.shape, strict=True)),
                                         side.dtype)
                    for side, axes in zip(arguments[name], axes_of, strict=True))
        return type(keyed)(keyed.op, arguments)

    def drawn(self, ba, seed: int = 0) -> tuple[list[jax.Array], Callable]:
        """`tuning.KernelOp.drawn`, the group sizes (`sizes`) drawn as a step routes them over its rows (a
        gathered or scattered product's table's, its zero entries reading and writing row 0, `gmm_call`'s
        `gather` and `scatter`), where the call's are traced: sizes the call states (a host constant) its
        launch reads as they are, its tile's legality among them. An integer side operand is drawn as any
        other operand."""
        arrays, fill = super().drawn(ba, seed)
        sizes, stand_ins = ba.arguments['sizes'], tuning.stand_ins(ba)
        if not isinstance(sizes, jax.ShapeDtypeStruct):
            return arrays, fill
        # A table an array of row indices: traced (a stand-in) or the call's own.
        tables = [leaf for name in ('gather', 'scatter') for leaf in jax.tree.leaves(ba.arguments.get(name))
                  if isinstance(leaf, (jax.ShapeDtypeStruct, jax.Array, np.ndarray)) and leaf.ndim == 1
                  and jnp.issubdtype(leaf.dtype, jnp.integer)]
        rows = (tables[0] if tables else ba.arguments['tokens']).shape[0]
        at = next(index for index, leaf in enumerate(stand_ins) if leaf is sizes)
        arrays[at] = _sizes(sizes.shape[0], seed, rows)
        return arrays, fill
