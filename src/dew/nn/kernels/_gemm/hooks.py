"""Dew: a GEMM launch's hooks (`templates.gemm`): its prologue and epilogue, each a JAX function of a tile and
its side tiles, as `grouped_matmul`'s launches bind them and their kernels trace them (`Hooks`)."""

import dataclasses
import functools
from collections.abc import Callable, Iterator, Mapping
from typing import Protocol, runtime_checkable

import jax
import jax.numpy as jnp
from flax.typing import PrecisionLike
from jax.ad_checkpoint import checkpoint_name

from dew.nn.kernels.hooks import Prepared

_PLAIN_KEYS = ("transpose_rhs", "interpret_on_cpu", "precision", "dense")


@dataclasses.dataclass(frozen=True, slots=True)
class PlainOptions(Mapping[str, bool | PrecisionLike]):
    """Immutable mapping of `gemm`'s plain options so `_Call` and `gemm` closures cache in `_SPANS`."""
    transpose_rhs: bool
    interpret_on_cpu: bool
    precision: PrecisionLike
    dense: bool

    def __getitem__(self, key: str) -> bool | PrecisionLike:
        if key == "transpose_rhs":
            return self.transpose_rhs
        if key == "interpret_on_cpu":
            return self.interpret_on_cpu
        if key == "precision":
            return self.precision
        if key == "dense":
            return self.dense
        raise KeyError(key)

    def __iter__(self) -> Iterator[str]:
        return iter(_PLAIN_KEYS)

    def __len__(self) -> int:
        return 4


@dataclasses.dataclass(frozen=True)
class Hooks:
    """A launch's prologue and epilogue (`templates.gemm`): each a JAX function of a tile and its side
    tiles, or None, with each side operand's launch axes ('rows', 'depth', 'columns'), the positions of
    each side operand's dimensions of one the launch squeezed out (the hook gets them back), the dtypes of
    the epilogue's outputs where it returns several, and the dtypes a kernel traces each hook at (its tile's
    then each side tile's: `prologue_dtypes`, `epilogue_dtypes`). The side operands themselves are the
    launch's `prologue_operands` and `epilogue_operands`. A `paired` product's epilogue takes its two
    accumulators before its side tiles (`gemm.gemm`'s `paired`)."""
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
    """The accumulator tiles the epilogue takes before its side tiles: two where a second matrix is bound
    (`gmm_call`'s `paired`), never a caller's."""
    out_forms: tuple | None = None
    """How each output stores, where the epilogue returns several (`out_dtypes`): None for a tile of its own,
    else `(divisor, transposed)`: one value a row each `divisor` columns, stored `[columns // divisor, rows]`
    where transposed (`stores.Output`; a next product's 1 x `divisor` scales, its rows contiguous, as a
    blockwise FP8 product reads them; row 8547). Its epilogue returns such an output broadcast across each
    of its blocks' columns. A summed form stores the row sum of each block (`quantized.stored`)."""
    ranges: int = 1
    """The column ranges side by side the launch's rows hold (a `Parted` prologue's): its rows' first `[rows,
    depth]` the product's, read where they lie, each further one its next side operand's (the rows again,
    `('rows', 'depth')`, read at that range's columns)."""
    group_tiles: bool = False
    """Whether each tile of the launch is one group's (a kernel gradient's `[depth, width]` matrix): a side
    by group its epilogue takes read at the tile's group, never spread over its rows (`axes.hook_axes`'
    `selected`, row 17738), a kernel gradient's binding's, never a caller's, so a call of no hooks keeps
    `NO_HOOKS`."""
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
        from dew.nn.kernels import axes

        selected = self.group_tiles and name == 'epilogue'
        return tuple(axes.hook_axes(each, selected=selected) for each in getattr(self, name + '_axes'))

    def side_tiles(self, name: str, extents: dict, dtypes) -> tuple:
        """Its `name` hook's side tiles at a tile of `extents` (by launch axis, 'groups' at each row), in
        `dtypes`, each laid as the hook takes it (`side_axes`; a run's its rows by the narrowed output's
        columns, `axes.run_columns`; one held whole the tuple of its entries, `axes.entries`), as
        `jax.ShapeDtypeStruct`s."""
        from dew.nn.kernels import axes

        positions = getattr(self, name + '_broadcast')

        def tile(stored: tuple, held: tuple, dtype, where):
            by_axis = {**axes.run_columns(extents, stored), **axes.whole_extents(stored)}
            shape = [by_axis['columns' if axes.run_of(axis) is not None else axis] for axis in held]
            for axis in where:
                shape.insert(axis, 1)
            return axes.entries(jax.ShapeDtypeStruct(tuple(shape), dtype), held)

        return tuple(tile(*args) for args in zip(getattr(self, name + '_axes'), self.side_axes(name),
                                                 dtypes, positions or ((),) * len(dtypes), strict=True))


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


@dataclasses.dataclass(frozen=True)
class StatedEpilogue:
    """An epilogue `fn` stating how its several outputs store (`out_forms`, each a `Formed`: a summing
    consumer's row sums, `fused_gemm.SUMMED`); a launch calls it as `fn`."""
    fn: Callable
    out_forms: tuple | None = None

    def __call__(self, *args):
        return self.fn(*args)


def given_hook(hook: Callable | None) -> Callable | None:
    """The hook a launch was given, as it takes it (a prepared hook's source, `Prepared`)."""
    return hook.source if isinstance(hook, Prepared) else hook


class LogicalTraced:
    """Nominal base for internal hooks carrying an explicit logical-domain trace adapter
    (`_FoldedLogicalHook`): returns `(fn, tile, side_tiles)` so Rime traces the hook at its original
    per-item logical domain. Never matches arbitrary user callables structurally."""

    def logical_trace(
        self, tile: tuple[int, ...], side_tiles: list
    ) -> tuple[Callable, tuple[int, ...], list]:
        raise NotImplementedError


def logical_tracer(hook: Callable) -> LogicalTraced | None:
    """Return `hook`'s `LogicalTraced` owner through Dew's typed hook wrappers (`Prepared`,
    `StatedEpilogue`, `ColumnLocal`), never stripping arbitrary user callables."""
    cur: object = given_hook(hook)
    while True:
        if isinstance(cur, LogicalTraced):
            return cur
        if isinstance(cur, StatedEpilogue):
            cur = cur.fn
        elif isinstance(cur, ColumnLocal):
            cur = cur.hook
        else:
            return None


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


NO_HOOKS = Hooks()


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
    hook's), an output form's blocks where `locality.local_hook` proves no narrower."""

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
class ScaledRows:
    """Row-scaling GEMM prologue rounding tokens, scales, and their product to `token_dtype` while keeping
    derivatives (JVP, VJP, higher-order) wide in the incoming operands' dtype via `rounded_operand`."""

    token_dtype: jnp.dtype

    def __call__(self, rows: jax.Array, scales: jax.Array) -> jax.Array:
        return (rows.astype(self.token_dtype) * scales[:, None].astype(self.token_dtype)).astype(rows.dtype)

    def wide(self, rows: jax.Array, scales: jax.Array) -> jax.Array:
        from dew.nn.precision import rounded_operand

        dt = self.token_dtype
        wide_dt = jnp.promote_types(rows.dtype, scales.dtype)
        r = rounded_operand(rows.astype(wide_dt), dt)
        s = rounded_operand(scales.astype(wide_dt)[:, None], dt)
        return rounded_operand(r * s, dt)


def local_unit(hook) -> int | None:
    """The columns `hook` computes its own slices of in whole multiples of (`ColumnLocal.unit`: declared, or
    proven via `locality.local_hook`), None where it is not
    local, as a launch holds it: through the form every launch takes it in (`Prepared`'s source; the
    algebra's rewrite computes its function) and its side tiles' dimensions of one given back
    with their logical singleton dimensions. A launch's read-out reads it a chunk of whole units
    at a time (`read_out`, `pricing.hook_stagings`)."""
    from .quantized import QuantizedRows

    while not isinstance(hook, ColumnLocal):
        if isinstance(hook, Prepared):
            hook = hook.source
        elif isinstance(hook, QuantizedRows):
            # A recipe's quantizing epilogue reads its format's blocks whole, column-local where its
            # activation is none or declared column-local.
            return 1 if hook.activation is None or column_local(hook.activation) else None
        else:
            return None
    return hook.unit


def column_local(hook) -> bool:
    """Whether `hook` computes any slice of its tile's columns on its own (`local_unit` of one: declared, or
    proven at one column), as every site but a launch's read-out reads its locality."""
    return local_unit(hook) == 1
