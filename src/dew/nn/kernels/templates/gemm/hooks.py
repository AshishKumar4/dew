"""Dew: a GEMM launch's hooks (`templates.gemm`): its prologue and epilogue, each a JAX function of a tile and
its side tiles, as `grouped_matmul`'s launches bind them and their kernels trace them (`Hooks`)."""

import dataclasses
import functools
import itertools
from collections.abc import Callable, Iterable, Mapping
from typing import NamedTuple, Protocol, runtime_checkable

import jax
import jax.extend.core as jax_core
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax._src.interpreters import partial_eval
from jax.ad_checkpoint import checkpoint_name
from jax.core import ShapedArray

from dew.nn.kernels import generation, targets
from dew.nn.kernels.templates.hooks import lowers
from dew.nn.programs import branches, called, flattened, held_bytes, live, on_first_read


def formation_pairs(counts: tuple[int, int]):
    """BF16 products in accumulation order, both for in-kernel and explicit formation."""
    from dew.nn.kernels.templates.product import parts, terms

    if min(counts) < parts(jnp.float32):
        left, right = counts
        return sorted(itertools.product(range(left), range(right)), key=sum, reverse=True)
    return terms(*counts)


@dataclasses.dataclass(frozen=True)
class Hooks:
    """A launch's prologue and epilogue (`templates.gemm`): each a JAX function of a tile and its side
    tiles, or None, with each side operand's launch axes ('rows', 'depth', 'columns'), the positions of
    each side operand's dimensions of one the launch squeezed out (the hook gets them back), the dtypes of
    the epilogue's outputs where it returns several, and the dtypes a kernel traces each hook at (its tile's
    then each side tile's: `prologue_dtypes`, `epilogue_dtypes`). The side operands themselves are the
    launch's `prologue_operands` and `epilogue_operands`. A launch's picks key each hook by what it
    computes (`_GroupedLaunch.traced`), never by the function object. A `paired` product's epilogue takes its
    two accumulators before its side tiles (`gemm.gemm`'s `paired`)."""
    prologue: Callable | None = None
    prologue_axes: tuple = ()
    epilogue: Callable | None = None
    epilogue_axes: tuple = ()
    out_dtypes: tuple | None = None
    prologue_broadcast: tuple = ()
    epilogue_broadcast: tuple = ()
    prologue_dtypes: tuple = ()
    epilogue_dtypes: tuple = ()
    accumulators: int = 1
    """The accumulator tiles the epilogue takes before its side tiles: a launch's binding states them from
    its bound operands (two where a second matrix is bound, `gmm_call`'s `paired`; `_GroupedLaunch.bind`),
    never a caller."""
    out_forms: tuple | None = None
    """How each output stores, where the epilogue returns several (`out_dtypes`): None for a tile of its own,
    else `(divisor, transposed)`: one value a row each `divisor` columns, stored `[columns // divisor, rows]`
    where transposed (`stores.Output`; a next product's 1 x `divisor` scales, its rows contiguous, as a
    blockwise FP8 product reads them; row 8547). Its epilogue returns such an output broadcast across each
    of its blocks' columns, so a block's row maximum is its value (`quantized.BlockRows`); a summed form's
    (`quantized.Form.summed`) its own values, each block's row sum stored (`quantized.BlockRows`)."""
    depth_masked: bool = False
    """Whether the prologue's result is zeroed past the call's depth by its last side vector
    (`mosaic_gpu.depth_masked`), which a launch's alignment binds once (`MosaicGmm._aligned_operands`)."""
    ranges: int = 1
    """The column ranges side by side the launch's rows hold (a `Parted` prologue's): its rows' first `[rows,
    depth]` the product's, read where they lie, each further one its next side operand's (the rows again,
    `('rows', 'depth')`, read at that range's columns, `mosaic_gpu.gmm`'s `ranges`)."""
    group_tiles: bool = False
    """Whether each tile of the launch is one group's (a kernel gradient's `[depth, width]` matrix): a side
    by group its epilogue takes read at the tile's group, never spread over its rows (`axes.hook_axes`'
    `selected`, row 17738). A launch's binding states it of an epilogue (`_GroupedLaunch.GROUP_TILES`), never
    a caller, so a call of no hooks keeps `NO_HOOKS`."""
    handed: object = None
    """A grouped call's epilogue no fragment of its output computes (a row reading another's, `a + a[:1]`),
    bound so (`locality.bound`) in place of `epilogue`: no tiled launch traces, plans or runs it, and the
    call is handed to XLA's whole-output program once its route is chosen (`grouped_matmul._output_launch`,
    row 15319)."""
    store_required: bool = False
    """The gradient launch must store the epilogue result itself. A split that only writes
    partials and applies the hook after a separate reduction cannot implement this binding."""
    formation: tuple[int, int] | None = None
    """Parts needed by each original operand, before FP32 staging widens either of them."""

    @functools.cached_property
    def sides_in_order(self) -> bool:
        """Whether Mosaic GPU can load these sides in their declared order. It tests a binding's
        families during search and for explicit pins; no candidate changes the side axes."""
        from .sides import in_launch_order

        return (all(in_launch_order(axes, 'prologue') for axes in self.prologue_axes)
                and all(in_launch_order(axes, 'epilogue') for axes in self.epilogue_axes))

    def side_axes(self, name: str) -> tuple[tuple[str, ...], ...]:
        """Each side of its `name` hook's ('prologue', 'epilogue') axes as the hook takes its tile
        (`axes.hook_axes`): a kernel gradient's epilogue's at its tile's one group (`group_tiles`), a side by
        group otherwise over the tile's rows: the one rule every reader of a hook's side tiles takes (its
        lowering's, its key's, its cost's, its traced epilogue's, its locality's and its launch's)."""
        from dew.nn.kernels.templates import axes

        selected = self.group_tiles and name == 'epilogue'
        return tuple(axes.hook_axes(each, selected=selected) for each in getattr(self, name + '_axes'))

    def side_tiles(self, name: str, extents: dict, dtypes) -> tuple:
        """Its `name` hook's side tiles at a tile of `extents` (by launch axis, 'groups' at each row), in
        `dtypes`, each laid as the hook takes it (`side_axes`; a run's its rows by the narrowed output's
        columns, `axes.run_columns`; one held whole the tuple of its entries, `axes.entries`), as
        `jax.ShapeDtypeStruct`s."""
        from dew.nn.kernels.templates import axes

        def tile(stored: tuple, held: tuple, dtype):
            by_axis = {**axes.run_columns(extents, stored), **axes.whole_extents(stored)}
            shape = tuple(by_axis['columns' if axes.run_of(axis) is not None else axis] for axis in held)
            return axes.entries(jax.ShapeDtypeStruct(shape, dtype), held)

        return tuple(tile(stored, held, dtype) for stored, held, dtype in zip(
            getattr(self, name + '_axes'), self.side_axes(name), dtypes, strict=True))

    def before(self):
        """The prologue as a kernel traces it: on the squeezed side tiles."""
        return _unsqueezing(self.prologue, self.prologue_broadcast)

    def after(self):
        """The epilogue as a kernel traces it: on the squeezed side tiles."""
        return _unsqueezing(self.epilogue, self.epilogue_broadcast, self.accumulators)

    def kernel_options(self) -> dict:
        return {'prologue': self.before(), 'prologue_axes': self.prologue_axes, 'epilogue': self.after(),
                'epilogue_axes': self.epilogue_axes, 'out_dtypes': self.out_dtypes,
                **({'out_forms': self.out_forms} if self.out_forms else {}),
                **({'formation': self.formation} if self.formation else {}),
                **({'ranges': self.ranges} if self.ranges > 1 else {})}


@dataclasses.dataclass(frozen=True)
class Parted:
    """A prologue of rows holding `parts` column ranges side by side (`gemm.gemm`'s and `gemm_t`'s: a model's
    streams `[..., streams, depth]` laid `[rows, streams * depth]`, a free reshape): `fn(*ranges, *sides)`,
    the product's `[rows, depth]` operand from each range's tile, as a call reads it whole (its XLA program,
    its derivatives); a launch reads each range where it lies (`launch_parts`), no range copied out."""

    fn: Callable
    parts: int

    def __post_init__(self):
        if self.parts < 1:
            raise ValueError(f"rows hold one column range at least, not {self.parts}")

    def __call__(self, rows, *sides):
        if rows.shape[-1] % self.parts:
            raise ValueError(f"rows {rows.shape} hold no {self.parts} whole column ranges")
        return self.fn(*jnp.split(rows, self.parts, axis=-1), *sides)


def launch_parts(prologue, rows, sides: tuple, axes_of: tuple) -> tuple:
    """A launch's prologue, side operands, their axes and its rows' column ranges (`Hooks.ranges`) from a
    call's: a `Parted` prologue's tile function, its rows' further ranges its first side operands (`rows`
    itself, the array the launch reads, at `('rows', 'depth')`, each read at its range by the launch, a
    gathered call's at its table's entries as its rows are: `mosaic_gpu.GatheredRange`; formed apart where
    no launch reads them so, `gemm._gemm`, `gemm._gemm_t`); any other prologue's as given, one range."""
    if not isinstance(prologue, Parted):
        return prologue, tuple(sides), tuple(axes_of), 1
    further = prologue.parts - 1
    return (prologue.fn, ((rows,) * further) + tuple(sides), (('rows', 'depth'),) * further + tuple(axes_of),
            prologue.parts)


def lazily_called(fn, first, loads: tuple):
    """`fn(first, *values)`, each of `loads` (`(aval, load)`: a value's abstract type and the call reading it)
    read where `fn`'s program first uses it, not before the call (`on_first_read`): a prologue's side
    tiles each loaded from shared memory at its first use, so a sum of many ranges holds a few of them at
    once (`held_tiles`)."""
    closed = jax.make_jaxpr(fn)(first, *(aval for aval, _ in loads))
    (formed,) = on_first_read(closed.jaxpr, closed.consts, (first,), [load for _, load in loads])
    return formed


def held_tiles(fn, operands: tuple) -> int:
    """The most values of its tile's shape `fn`'s program (traced on `operands`, its tile then its side
    tiles) holds at once (`programs.held_bytes`, each such value one): its side tiles from their first use
    (`lazily_called`'s loads), its tile from the start, each to its last use: what a launch's registers hold
    of a prologue's tiles."""
    closed = jax.make_jaxpr(fn)(*operands)
    jaxpr, shape = closed.jaxpr, operands[0].shape
    return held_bytes(jaxpr, jaxpr.eqns, delayed=jaxpr.invars[1:],
                      weight=lambda var: int(getattr(var.aval, 'shape', None) == shape))


@dataclasses.dataclass(frozen=True)
class StatedEpilogue:
    """An epilogue `fn` stating the consumers it computes (`consumers`, `consumer_form`: read off the program
    its owner holds at its own shapes, `fused_gemm`'s region), which a receipt keys a dense product's cell by
    (`grouped_cells.Timed.epilogue`); a launch calls it as `fn`. A hook stating none matches no receipt.
    `out_forms`, where given, how its several outputs store (`Formed`: a quantizing stage's codes and block
    scales, `fused_gemm`'s)."""
    fn: Callable
    consumers: tuple
    out_forms: tuple | None = None

    def __call__(self, *args):
        return self.fn(*args)


@dataclasses.dataclass(frozen=True)
class StatedPrologue:
    """A prologue `fn` stating the program it applies to a loaded tile of rows (`form`, `prologue_form`: read
    off the stage its owner staged, `fused_gemm`'s producer), which a receipt keys a formed product's cell
    by (`grouped_cells.Timed.prologues`); a launch calls it as `fn`. A prologue stating none is no formed
    cell."""
    fn: Callable
    form: tuple

    def __call__(self, *args):
        return self.fn(*args)


def given_hook(hook: Callable | None) -> Callable | None:
    """The hook a launch was given, as it takes it (a prepared hook's source, `tuning.Prepared`): what states
    its program (`StatedPrologue`) or its consumers (`StatedEpilogue`), `fused_gemm`'s; a hook stating none (a
    shift, an activation, a hand-written hook) is no formed cell (row 15864), and no hook is traced to read
    it."""
    from dew.nn.kernels.tuning import Prepared

    return hook.source if isinstance(hook, Prepared) else hook


def consumer_form(jaxpr, sides: int) -> tuple:
    """What a consumer program of `sides` side arrays then the product's accumulator computes (`jaxpr`, as
    `fused_gemm` traces `consumer(values, acc)`): each equation's primitive, its operands (the accumulator,
    a side by its place, dtype and which of the accumulator's extents it spans, a constant by its type, an
    earlier equation's output by its place, a literal by its value's key), its parameters
    (`terms.parameters_key`) and its outputs' dtypes, in order, then the values it returns (`('outputs',
    operands)`: a named residual, `checkpoint_name`'s fp32 product beside its rounding, is an output a launch
    writes); equations that only lay one operand's entries out again
    (`programs.rearranges`) passed through to it. `fused_gemm` states the program its calls run in
    (`programs.flattened`), as the kernel's body runs it, and a receipt's declared epilogue's the same way
    (`fused_gemm.stated_epilogue`)."""
    *held, acc = jaxpr.invars
    accumulated = tuple(acc.aval.shape)
    named: dict[object, tuple] = {acc: ('acc',)}
    for place, var in enumerate(held[:sides]):
        shape = tuple(var.aval.shape)
        named[var] = ('side', place, str(var.aval.dtype),
                      tuple(extent in shape for extent in accumulated), len(shape))
    return _program_form(jaxpr, named)


def prologue_form(jaxpr, axes: tuple) -> tuple:
    """What a prologue's stage computes from a loaded tile of rows (`jaxpr`: the rows, then a side array a
    launch axis each of `axes` names, as `fused_gemm._split` stages a producer): `consumer_form`'s record,
    the rows as `('rows',)` and each side by its place, dtype and the launch axes it follows. Shapes are no
    part of it, so a call's form is its arithmetic's at any extents."""
    base, *sides = jaxpr.invars
    named: dict[object, tuple] = {base: ('rows',)}
    for place, (var, side_axes) in enumerate(zip(sides, axes, strict=True)):
        named[var] = ('side', place, str(var.aval.dtype), tuple(side_axes))
    return _program_form(jaxpr, named)


def _program_form(jaxpr, named: dict) -> tuple:
    """`jaxpr`'s equations and outputs as `consumer_form` records them, its inputs named (`named`)."""
    import jax.extend.core as jcore

    from dew.algebra import terms
    from dew.nn import programs

    form = []

    def operand(var) -> tuple:
        # A literal by its value's structural key (`terms.parameter_key`: its dtype, shape and bits), not
        # its display.
        if isinstance(var, jcore.Literal):
            return 'literal', terms.parameter_key(np.asarray(var.val))
        return named[var]

    for var in jaxpr.constvars:
        named[var] = ('constant', str(var.aval.dtype), tuple(var.aval.shape))
    for eqn in jaxpr.eqns:
        operands = tuple(map(operand, eqn.invars))
        if programs.rearranges(eqn.primitive) and len(operands) == 1 and len(eqn.outvars) == 1:
            named[eqn.outvars[0]] = operands[0]
            continue
        for at, out in enumerate(eqn.outvars):
            named[out] = ('eqn', len(form), *((at,) if at else ()))
        # Its parameters as a region keys an equation's (`terms.parameters_key`): a recorded operation one
        # parameter apart (an integer power's exponent, a reduction's axes) is another form.
        form.append((eqn.primitive.name, operands, terms.parameters_key(eqn.primitive, eqn.params)[1],
                     *(str(out.aval.dtype) for out in eqn.outvars)))
    return (*form, ('outputs', tuple(map(operand, jaxpr.outvars))))


@runtime_checkable
class Formed(Protocol):
    """An epilogue that states how each of its outputs stores (`Hooks.out_forms`, `quantized.Form`): one
    whose outputs are narrower than its tile (`wide.Gated`'s gated product), which a launch's declared
    outputs and stores read before it is traced."""

    @property
    def out_forms(self) -> tuple: ...


def stated_forms(hook) -> tuple | None:
    """How `hook`'s several outputs store (`Formed.out_forms`) as a launch holds it, through the form every
    launch takes it in (`given_hook`) and its declared locality (`ColumnLocal`'s hook's), which its launch's
    stores and XLA's whole program (`gemm_xla`) both read; None where it states none."""
    given = given_hook(hook)
    given = given.hook if isinstance(given, ColumnLocal) else given
    return given.out_forms if isinstance(given, Formed) else None


@runtime_checkable
class Residualized(Protocol):
    """An epilogue whose first `residuals` outputs a reverse pass alone reads (`wide.Gated`'s saved rounded
    product): `gemm` writes them where a derivative is taken, under their names (its `named`), returns the
    rest, and runs `unsaved()`, the epilogue without them, where none is (`linear_tangent`'s `primal`), so
    an inference's launch stores none."""

    @property
    def residuals(self) -> int: ...

    def unsaved(self) -> Callable: ...


def kept_outputs(named: tuple, residuals: int = 0) -> tuple[int, ...]:
    """The outputs `gemm`'s forward saves, by position: each `named` names (`checkpoint_name`) and the first
    `residuals` (`Residualized`'s), named or not."""
    return tuple(at for at in range(max(len(named), residuals))
                 if at < residuals or named[at] is not None)


def held_outputs(out, named: tuple, several: bool, residuals: int = 0) -> tuple:
    """Return the visible outputs and the saved outputs. A named output can have multiple checkpoint
    aliases; the first residuals outputs are saved but not returned, with or without a name."""
    outs = list(out if several else (out,))
    for at, names in enumerate(named):
        if names is not None:
            for name in (names,) if isinstance(names, str) else names:
                outs[at] = checkpoint_name(outs[at], name)
    saved = tuple(outs[at] for at in kept_outputs(named, residuals))
    return (tuple(outs[residuals:]) if several else outs[0]), saved


def _unsqueezing(hook: Callable | None, positions: tuple, tiles: int = 1) -> Callable | None:
    """`hook` given its side tiles' dimensions of one back at `positions` (one tuple per side operand), its
    first `tiles` arguments the launch's tiles."""
    if hook is None or not any(positions):
        return hook
    return functools.partial(_unsqueezed, hook, positions, tiles)


def _unsqueezed(hook, positions: tuple, tiles: int, *arguments):
    """`hook` on its first `tiles` arguments and the side tiles after them with their dimensions of one
    back at `positions`, broadcast across its first tile's extent there (aligned to its trailing axes, as
    the hook's own arithmetic broadcasts them): Mosaic's layout inference lays out a broadcast of a held
    vector to a tile, as a side by group's (`axes.by_rows`), and no dimension of one."""
    shape = arguments[0].shape

    def restored(side, where):
        if not where:
            return side
        rank = side.ndim + len(where)
        offset = len(shape) - rank
        if offset < 0:
            raise ValueError(f"a side tile of {rank} dimensions given back beside a tile of {len(shape)}")
        kept = [axis for axis in range(rank) if axis not in where]
        target = [0] * rank
        for axis in where:
            target[axis] = shape[offset + axis]
        for place, axis in enumerate(kept):
            target[axis] = side.shape[place]
        return jax.lax.broadcast_in_dim(side, tuple(target), tuple(kept))

    sides = (restored(side, where) for side, where in zip(arguments[tiles:], positions, strict=True))
    return hook(*arguments[:tiles], *sides)


NO_HOOKS = Hooks()


def hook_forms(family) -> Mapping | None:
    """The special functions' forms a GEMM launch on `family` compiles its hooks in: those of the compiler
    parameters it compiles with (`mosaic.Transport.compiled_with` at `mosaic_gpu.APPROX_MATH`), read as a
    kernel equation's are (`emission.forms_of`): its count's and its admission's (`_lowers`,
    `grouped_matmul.special_forms`)."""
    from dew.nn.kernels.templates import emission
    from dew.nn.kernels.templates.gemm.mosaic_gpu import APPROX_MATH

    return emission.forms_of(family.compiled_with(approx_math=APPROX_MATH))


def _hook_bundle(dtype, target):
    """The bundle a launch on `target` of operands of `dtype` issues its hooks on: its most capable
    (`bundles.of`); None on a TPU core."""
    from dew.nn.kernels.templates import bundles

    return None if targets.tpu(target) else bundles.of(target.generation, dtype, stated=True)


def _lowers(hook, tiles: tuple, sides, target, dtype, *, epilogue: bool) -> bool:
    """`hooks.lowers` of `hook` on its `tiles` and its side tiles for a launch on `target` of operands of
    `dtype` (its issuing bundle, `_hook_bundle`, resolved once): an `epilogue`'s accumulator in the bundle's
    register layout where it budgets registers (`quantized.epilogue_layout`; a TPU core's none, row 12038), a
    prologue's in none, its special functions in the forms the launch compiles them in (`hook_forms`)."""
    from dew.nn.kernels.templates.gemm import quantized

    family = _hook_bundle(dtype, target)
    layout = family.layout if epilogue and family is not None and family.budgets_registers else None
    with quantized.epilogue_layout(layout):
        return lowers(hook, (*tiles, *sides), target, None if family is None else hook_forms(family))


@dataclasses.dataclass(frozen=True)
class ColumnLocal:
    """An epilogue or prologue `hook` its caller declares column-local: evaluated on any slice of its tile's
    columns (and its side tiles' same columns) it computes that slice of its result, its extents read
    nowhere, and so does its pullback where a reverse pass forms it (`gemm_route.prologue_pulled`, which
    declares its prologue's VJP only where the prologue is declared; `activations.gated_hook`, entrywise). A
    launch reads such an epilogue's tile out a chunk of columns at a time (`read_out`, `pricing.hook_chunk`);
    any other its issuer's own read-out (a register accumulator's whole, tcgen05's 64 columns)."""

    hook: Callable
    rows_local: bool = False
    """Each row's value and cotangent read only that row, also in a tile across two groups."""
    unit: int = 1
    """The columns a slice computes its own in whole multiples of: one where any slice does (a declared
    hook's), an output form's blocks where its restriction proves no narrower (`locality.proven`)."""

    def __call__(self, *tiles):
        return self.hook(*tiles)


@dataclasses.dataclass(frozen=True)
class PulledPrologue:
    """`gemm_route.prologue_pulled`'s epilogue: the accumulator (plus a paired product's prior, the first
    tile, where `prior`) pulled back through the prologue's `meaning` at its tiles of the rows and the sides,
    rounded to `dtype`, one output each, and the operand it formed where `emit_operand`; a grouped call's
    unrouted rows (`grouped`: its last tile, each row's mask) zeros, since no prologue formed them even where
    their sides hold NaN. A value, not a closure: a lowering keyed by it holds, and a worker process takes it
    (`tuning.lowered_once`, `dew-certify`)."""

    meaning: Callable
    dtype: jnp.dtype
    prior: bool
    grouped: bool
    emit_operand: bool

    def _formed(self, x, *sides):
        return self.meaning(x.astype(self.dtype), *sides).astype(self.dtype)

    def __call__(self, acc, *tiles):
        if self.prior:
            acc, tiles = acc + tiles[0], tiles[1:]
        live = None
        if self.grouped:
            # Each row's mask, a row vector of a column-local side or a rows launch's value a row.
            *tiles, active = tiles
            live = jnp.reshape(active, (active.shape[0], 1)) != 0
        operand, pull = jax.vjp(self._formed, *tiles)
        gradients = pull(acc.astype(self.dtype))
        outputs = (*gradients, operand) if self.emit_operand else gradients
        return outputs if live is None else tuple(jnp.where(live, each, 0) for each in outputs)


@dataclasses.dataclass(frozen=True)
class PulledCombined(PulledPrologue):
    """`gemm_route.combined_pulled`'s epilogue: a combined product's input gradient (`combined.Combined`'s,
    each slot's token's cotangent through the matrix, its accumulator `combined.pulled`'s `product`), its
    sides the prologue's tiles, then the slots' weights (`[rows]`, `Combined.scales`), then a grouped call's
    row mask: the accumulator times its slot's weight pulled back through the prologue (`PulledPrologue`'s,
    `gradients` outputs: the rows' and each side's), the operand it formed times the weight (the kernel
    gradient's rows, `combined.scaled_operand`'s), and each `block`-column block's sum of the accumulator
    against the operand (fp32, one a block a row, transposed: `out_forms`), the partial sums of each slot's
    weight's cotangent (`combined.routed_weights`), each at the working width `combined.pulled` sums at."""

    gradients: int
    block: int

    @property
    def out_forms(self) -> tuple:
        from dew.nn.kernels.templates.gemm.quantized import Form

        return (None,) * (self.gradients + self.emit_operand) + (
            Form(self.block, transposed=True, summed=True),)

    def __call__(self, acc, *sides):
        tiles, scales, active = ((sides[:-2], sides[-2], sides[-1]) if self.grouped
                                 else (sides[:-1], sides[-1], None))
        weight = jnp.reshape(scales, (scales.shape[0], 1))
        wide = jnp.result_type(acc.dtype, weight.dtype)
        product, weighed = acc.astype(wide), weight.astype(wide)
        operand, pull = jax.vjp(self._formed, *tiles)
        rows = ((operand.astype(wide) * weighed).astype(self.dtype),) if self.emit_operand else ()
        outputs = (*pull((product * weighed).astype(acc.dtype).astype(self.dtype)),
                   *rows, product * operand.astype(wide))
        if active is None:
            return outputs
        live = jnp.reshape(active, (active.shape[0], 1)) != 0
        return tuple(jnp.where(live, each, 0) for each in outputs)


@dataclasses.dataclass(frozen=True)
class RowsCotangent:
    """A pullback's hook on its rows' cotangent as its input gradient's epilogue (`gemm`'s
    `Realization.hooked`, the algebra pass's fill of the cotangent's consumers): `fn(dx, *sides)` given the
    accumulator rounded to `dtype` (the cotangent the pullback stores without it), each side as the
    algebra's hook reads it, spread over the tile from the cotangent's dimensions it spans (`dims`, as
    `pulled_sides` lays it: a row's value over the row), its results stored in their own dtypes: a tuple of
    them where `several`, else its one (a launch's one output, `gemm._gemm`'s `several`)."""

    fn: Callable
    dtype: str
    dims: tuple[tuple[int, ...], ...] = ()
    several: bool = True

    def __call__(self, acc, *sides):
        made = self.fn(acc.astype(self.dtype), *spread(sides, self.dims, acc.shape))
        made = made if isinstance(made, tuple) else (made,)
        return made if self.several else made[0]


@dataclasses.dataclass(frozen=True)
class MatrixCotangent:
    """A pullback's hook on its matrix's cotangent as its kernel gradient's epilogue (`gemm`'s
    `Realization.hooked` at its matrix: an optimizer's state of the matrix updated from its gradient as it is
    stored): `fn(dw, *sides)` given the sums rounded to `dtype` (the kernel gradient the pullback stores
    without it, the matrix's), each side laid by the matrix's dimensions it spans (`sides.matrix_sides`) in
    its own dtype (`side_dtypes`: a scalar's a launch stages wider, a predicate's as an int32), spread over
    the tile from the tile's dimensions the launch hands it on (`dims`, `sides.tile_dims`: a row's value over
    its row, as `RowsCotangent`'s), its one result stored in its own dtype."""

    fn: Callable
    dtype: str
    side_dtypes: tuple[str, ...] = ()
    dims: tuple[tuple[int, ...], ...] = ()

    def __call__(self, acc, *sides):
        sides = tuple(side.astype(dtype) for side, dtype in zip(sides, self.side_dtypes, strict=True))
        made = self.fn(acc.astype(self.dtype), *spread(sides, self.dims, acc.shape))
        (made,) = made if isinstance(made, tuple) else (made,)
        return made


def spread(sides: tuple, dims: tuple[tuple[int, ...], ...], shape: tuple[int, ...]) -> tuple:
    """A pullback's hook's sides over its tile of `shape`, each from the tile's dimensions it spans (`dims`):
    a row's value over its row, a column's over its column, a tile as it is (`RowsCotangent`,
    `MatrixCotangent`), so the algebra's hook reads each as the program it rebinds formed it."""
    return tuple(jax.lax.broadcast_in_dim(side, shape, held) for side, held in zip(sides, dims, strict=True))


PULLED_SIDE_AXES = {(0, 1): ("rows", "columns"), (0,): ("rows",), (1,): ("columns",)}
"""A rows' cotangent's side's epilogue axes by the cotangent's dimensions it spans (`[rows, depth]`'s):
a tile, a value a row, a value a column."""


def pulled_sides(sides: tuple, shape: tuple[int, int]) -> tuple[tuple, tuple] | None:
    """`sides` (`Side(array, dims)`, `dims` the dimensions of a rows' cotangent of `shape` it spans) as an
    input gradient's epilogue reads them: their arrays and epilogue axes (`PULLED_SIDE_AXES`); None where one
    spans no such dimensions or lies on none of them."""
    arrays, axes = [], []
    for side in sides:
        dims = tuple(side.axes)
        if dims not in PULLED_SIDE_AXES or tuple(side.value.shape) != tuple(shape[dim] for dim in dims):
            return None
        arrays.append(side.value)
        axes.append(PULLED_SIDE_AXES[dims])
    return tuple(arrays), tuple(axes)


def local_unit(hook) -> int | None:
    """The columns `hook` computes its own slices of in whole multiples of (`ColumnLocal.unit`: declared, or
    bound so where its whole program's restriction proves it, `locality.proven`), None where it is not
    local, as a launch holds it: through the form every launch takes it in (`tuning.Prepared`'s source; the
    algebra's rewrite computes its function) and its side tiles' dimensions of one given back
    (`_unsqueezed`, across whatever columns its tile has). A launch's read-out reads it a chunk of whole units
    at a time (`read_out`, `pricing.hook_stagings`)."""
    from dew.nn.kernels import tuning

    from .quantized import QuantizedRows

    while not isinstance(hook, ColumnLocal):
        if isinstance(hook, tuning.Prepared):
            hook = hook.source
        elif isinstance(hook, functools.partial) and hook.func is _unsqueezed:
            hook = hook.args[0]
        elif isinstance(hook, QuantizedRows):
            # A recipe's quantizing epilogue reads its format's blocks whole, column-local where its
            # activation is none, declared so, or its restriction proves it of any slice (`locality.proven`).
            from .locality import proven

            local = hook.activation is None or column_local(hook.activation) or proven(hook.activation) == 1
            return 1 if local else None
        else:
            return None
    return hook.unit


def column_local(hook) -> bool:
    """Whether `hook` computes any slice of its tile's columns on its own (`local_unit` of one: declared, or
    proven at one column), as every site but a launch's read-out reads its locality."""
    return local_unit(hook) == 1


class ReadOut(NamedTuple):
    """How a launch's epilogue reads its tile out (`read_out`): each output's divisor where its form narrows
    it, 1 elsewhere (`narrowed`; a tile's own columns by `mosaic_gpu._gmm_finished`), and the columns its
    hook takes at a time (`columns`, `pricing.hook_chunk`), None for its issuer's own read-out."""

    narrowed: tuple = ()
    columns: int | None = None


NO_READ_OUT = ReadOut()
"""A launch's read-out where its caller states none: no output narrowed, its issuer's own chunks."""


def read_out(family, part: tuple[int, int], dtypes: tuple, forms: tuple, staging, epilogue) -> ReadOut:
    """A launch's `ReadOut` on `family` at a consumer's `part` of its tile (rows, columns), its outputs'
    `dtypes` and `forms` (none where empty), its `staging`, and its `epilogue` (a `ColumnLocal` one read out
    a chunk at a time): the one decision its kernel (`mosaic_gpu._finished`) and its register model
    (`grouped_matmul._epilogue_registers`) both read."""
    from dew.nn.kernels.templates.gemm import pricing

    forms = tuple(forms) or (None,) * len(dtypes)
    narrowed = tuple(1 if form is None or not form.narrowed else form.divisor for form in forms)
    if epilogue is None:
        return ReadOut(narrowed)
    return ReadOut(narrowed, pricing.hook_chunk(family, part[0], part[1], dtypes, forms, staging,
                                                local=local_unit(epilogue)))


class TracedEpilogue(NamedTuple):
    """An epilogue as its consumer's finish traces it (`traced_epilogue`)."""

    jaxpr: jax_core.Jaxpr
    arguments: tuple
    """Its accumulators' fp32 chunks and its side tiles of the chunk's shape, as `ShapeDtypeStruct`s."""


def traced_epilogue(hooks: Hooks, family, tile, dtypes: tuple, target) -> TracedEpilogue:
    """`hooks`' epilogue traced at the chunk its consumer's finish reads out at `tile` (`read_out`: a share's
    rows by the chunk's columns), its accumulators in fp32 and its side tiles of that chunk's shape, in its
    family's layout, once a kernel call (`tuning.once_a_call`): what its shared scratch (`epilogue_scratch`)
    and its live registers (`epilogue_live_registers`) read, never the square tile its admission checks."""
    from dew.nn.kernels import launches, tuning
    from dew.nn.kernels.templates.gemm import pricing, quantized

    rows, width = tile.share, pricing.tile_columns(tile, family)
    forms = quantized.forms_of(hooks.out_forms, dtypes)
    epilogue = hooks.after()
    if not callable(epilogue):
        raise TypeError("pricing a GEMM epilogue requires its live callable")
    columns = read_out(family, (rows, width), dtypes, forms, tile.staging, epilogue).columns
    shape = (rows, columns or family.chunk_columns(width))
    extents = {"rows": rows, "groups": rows, "columns": shape[1]}
    acc = jax.ShapeDtypeStruct(shape, jnp.float32)
    sides = hooks.side_tiles('epilogue', extents, hooks.epilogue_dtypes[1:])
    arguments = (acc,) * hooks.accumulators + sides
    layout = family.layout

    def traced() -> TracedEpilogue:
        with (launches.tracing_body(interpret=False), quantized.epilogue_layout(layout)):
            return TracedEpilogue(jax.make_jaxpr(epilogue)(*arguments).jaxpr, arguments)

    with generation.assumed(target):
        return tuning.once_a_call(hooks.epilogue, ("traced_epilogue", arguments, hooks.epilogue_broadcast,
                                                   layout), traced)


def epilogue_scratch(hooks: Hooks, family, tile, dtypes: tuple, target) -> int:
    """Mosaic's shared scratch for the epilogue in this consumer's finish, of its traced chunk
    (`traced_epilogue`). The fork's estimator handles nested programs and takes the peak of sequential
    operations, not one allocation per reduction or per consumer."""
    if hooks.epilogue is None or not family.reduction_scratch:
        return 0
    from jax._src.pallas.mosaic_gpu import lowering

    from dew.nn.kernels import tuning

    traced = traced_epilogue(hooks, family, tile, dtypes, target)
    params = family.compiled_with(approx_math=False)

    def scratch() -> int:
        ctx = lowering.ResourceEstimatorContext(reduction_scratch_bytes=family.reduction_scratch,
                                               lowering_semantics=params.lowering_semantics,
                                               axis_names=lowering._AxisNames(("programs",), wg="wg"))
        return lowering._estimate_resources(ctx, traced.jaxpr).smem_scratch_bytes

    with generation.assumed(target):
        key = ("epilogue_scratch", traced.arguments, hooks.epilogue_broadcast, family.layout,
               params.lowering_semantics, family.reduction_scratch)
        return tuning.once_a_call(hooks.epilogue, key, scratch)


def epilogue_live_registers(hooks: Hooks, family, tile, dtypes: tuple, target) -> int:
    """The registers a consumer thread's epilogue program holds at once in fp32 (or wider floats) past its
    accumulators, as Mosaic emits it (each operation over the whole chunk in turn): its traced chunk's
    (`traced_epilogue`) live tiles at their widest point (`peak_hook_tiles`), its
    accumulators' fp32 chunks taken off (the mainloop's model holds them). Its narrower and integer tiles are
    not counted: a quantizer's bit chains (seven int32 tiles live in an NVFP4 epilogue's trace, which ptxas
    held in 186 registers) live an element at a time, where a pullback's fp32 values (a gate's sigmoid, read
    by both its cotangents) live across the program. What `pricing.epilogue_registers` reads of a hook's own
    work beside the tiles it states, on a family reading its accumulators out of tensor memory a chunk at a
    time (tcgen05's), whose compiles measure the share ptxas holds (`pricing.TRACED_HELD`); none elsewhere,
    its stated tiles' model alone."""
    from dew.nn.kernels import tuning
    from dew.nn.kernels.templates import resources
    from dew.nn.kernels.templates.gemm import pricing

    if not family.tensor_columns(pricing.tile_columns(tile, family), 1):
        return 0
    traced = traced_epilogue(hooks, family, tile, dtypes, target)
    rows, columns = traced.arguments[0].shape

    def live() -> int:
        wide = _wide_bits(peak_hook_tiles(traced.jaxpr, (rows, columns), chunk=columns))
        held = wide - hooks.accumulators * rows * columns * jax.dtypes.itemsize_bits(jnp.float32)
        return max(0, -(-held // (32 * resources.THREADS)))

    with generation.assumed(target):
        key = ("epilogue_live", traced.arguments, hooks.epilogue_broadcast, family.layout)
        return tuning.once_a_call(hooks.epilogue, key, live)


def held_entries(hooks: Hooks, family, tile, dtypes: tuple, target, registers: Callable) -> int:
    """The most registers a consumer thread holds at once of its epilogue's sides held whole along a leading
    axis (`axes.WHOLE_AXIS`): its traced chunk's (`traced_epilogue`) entries, each read where its program
    first uses it (`mosaic_gpu._StagedSides.called`, `programs.on_first_read`) and held to its last use
    (`programs.held_bytes`' delayed reads), `registers(entry, axes)` a thread each (on its entries' `axes`);
    none without such a side. A packed shift's 64 row weights, each read for its first source and held
    for the next three, spilled 2.3 KiB a thread past a model of one entry a side."""
    from dew.nn.kernels.templates import axes

    if not any(axes.is_whole(axis) for side_axes in hooks.epilogue_axes for axis in side_axes):
        return 0
    traced = traced_epilogue(hooks, family, tile, dtypes, target)
    inputs = iter(traced.jaxpr.invars[hooks.accumulators:])
    weights = {}
    for side, side_axes in zip(traced.arguments[hooks.accumulators:], hooks.epilogue_axes, strict=True):
        for entry in jax.tree.leaves(side):
            var = next(inputs)
            if isinstance(side, tuple):
                weights[var] = registers(entry, axes.entry_axes(side_axes))
    return held_bytes(traced.jaxpr, traced.jaxpr.eqns, delayed=tuple(weights),
                      weight=lambda var: weights.get(var, 0))


def _wide_bits(tiles: tuple[tuple[int, int, jnp.dtype], ...]) -> int:
    """The bits of `tiles` (`(rows, columns, dtype)` each) in floats of 32 bits or wider."""
    return sum(rows * columns * jax.dtypes.itemsize_bits(dtype) for rows, columns, dtype in tiles
               if jnp.issubdtype(dtype, jnp.floating) and jax.dtypes.itemsize_bits(dtype) >= 32)


def hook_lowers(hook, tiles: tuple, target) -> bool:
    """Whether `target`'s Mosaic launches take `hook` on `tiles` (`_lowers`, `hooks.lowers`): a caller's
    hook asked before it is bound to a launch (`dew.nn.gated_mlp`'s gated product)."""
    dtype = tiles[0].dtype if tiles else jnp.bfloat16
    return _lowers(hook, tiles, (), target, dtype, epilogue=True)


def hooks_lower(ba, dtype, target) -> bool:
    """Whether `target`'s Mosaic launches take a bound launch's hooks (`_lowers`, `hooks.lowers`), traced on
    128-wide tiles: the primitives a hook makes do not depend on its tile's extents."""
    hooks = ba.arguments['hooks']

    from .locality import dense_hook_shape

    def lower(name, operands, count, kind, *, epilogue):
        fn = getattr(hooks, name)
        shape = dense_hook_shape(fn, (128, 128))
        args = (jax.ShapeDtypeStruct(shape, kind),) * count
        dims = {'rows': shape[0], 'groups': shape[0], 'depth': shape[1], 'columns': shape[1]}
        sides = hooks.side_tiles(name, dims, [side.dtype for side in ba.arguments.get(operands, ())])
        tile_hook = hooks.after() if epilogue else hooks.before()
        return _lowers(tile_hook, args, sides, target, dtype, epilogue=epilogue)
    from .locality import effective_hooks, epilogue_restriction

    # A grouped call's epilogue no fragment computes is handed its whole output once the route is chosen
    # (`grouped_matmul._output_launch`): no launch lowers it; one that restricts lowers as it is emitted.
    handed = (not ba.arguments.get('dense') and hooks.epilogue is not None
              and epilogue_restriction(ba) is None)
    hooks = hooks if handed else effective_hooks(ba)
    return (lower('prologue', 'prologue_operands', 1, dtype, epilogue=False)
            and (handed or lower('epilogue', 'epilogue_operands', hooks.accumulators, jnp.float32,
                                 epilogue=True)))


def tile_values(values, tile):
    rows, columns = tile
    return {v for v in values if not isinstance(v, jax_core.Literal)
            and isinstance(v.aval, ShapedArray) and v.aval.ndim == 2 and v.aval.shape[0] == rows
            and (columns is None or v.aval.shape[1] == columns)}


def tile_lifetimes(jaxpr: jax_core.Jaxpr, tile: tuple[int, int | None], late: Iterable = ()):
    """A live equation, its tile operands still needed before it runs, its unrelated tiles that survive it,
    and the tiles held as its result is made. Walk backwards so last uses need no separate index. An input
    in `late` (a prologue's parameter its consumer loads where the program first reads it) is held from
    that first read, not from the program's start."""
    eqns = live(jaxpr.eqns, jaxpr.outvars)
    late = set(late)
    first = {}
    for index, eqn in enumerate(eqns):
        for v in eqn.invars:
            if isinstance(v, jax_core.Var) and v in late:
                first.setdefault(v, index)
    needed = tile_values(jaxpr.outvars, tile)
    for index in reversed(range(len(eqns))):
        eqn = eqns[index]
        made = tile_values(eqn.outvars, tile)
        across = needed - made
        needed = across | tile_values(eqn.invars, tile)
        yield eqn, needed, across, needed | made
        needed = needed - {v for v, at in first.items() if at == index}


def peak_hook_tiles(jaxpr: jax_core.Jaxpr, tile: tuple[int, int | None], *, chunk: int | None = None,
                    late: tuple[int, ...] = (), in_place: bool = False):
    """The heaviest simultaneous two-dimensional values: output-hook tiles at their replayed chunk
    width, or query prologue tiles of the candidate's rows and each value's own width; the inputs at the
    positions `late` held from where the program first reads them (`tile_lifetimes`)."""
    best = ()
    peak_bits = 0

    def take(values):
        nonlocal best, peak_bits
        tiles = tuple((tile[0], chunk or v.aval.shape[1], v.aval.dtype) for v in values)
        bits = sum(rows * width * jax.dtypes.itemsize_bits(dtype) for rows, width, dtype in tiles)
        if bits > peak_bits:
            best, peak_bits = tiles, bits

    def opened(eq):
        if eq.primitive is lax.cond_p and isinstance(eq.invars[0], jax_core.Literal):
            # on_tile runs the selected branch of a literal index, not the more expensive alternative.
            branch = branches(eq)[int(np.asarray(eq.invars[0].val))]
            return branch, tuple(branch.consts), eq.invars[1:], None
        body = called(eq)
        return None if body is None else (body, tuple(body.consts), eq.invars, None)

    def visit(body, held, aliases, loaded=()):
        def together(values):
            return held | {outer for v in values if isinstance(outer := aliases.get(v, v), jax_core.Var)}
        body, _, _ = flattened(body, opened)
        # A conditional may return several values of which its caller reads just one. Let JAX prune
        # the unused branch results and their producers before pricing the surviving program.
        body, _ = partial_eval.dce_jaxpr(body, used_outputs=True, instantiate=True)
        take(together(tile_values(body.outvars, tile)))
        for eq, before, across, during in tile_lifetimes(body, tile, [body.invars[i] for i in loaded]):
            if eq.primitive is lax.cond_p:
                take(together(before))
                for branch in branches(eq):
                    mapped = {v: aliases.get(arg, arg) if isinstance(arg, jax_core.Var) else arg
                              for v, arg in zip(branch.invars, eq.invars[1:], strict=True)}
                    visit(branch, together(across), mapped)
            else:
                take(together(before if in_place else during))

    visit(jaxpr, set(), {}, late)
    return best
