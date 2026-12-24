"""Hooks (kernel-templates.md §4): a traced JAX callable and its typed side operands, the one way neighbouring
work joins a template's kernel body. Attention's score, output and prologue hooks, a GEMM's prologue and
epilogue, and the stages the Pallas fuser lifts off a product (`dew.nn.kernels.fused_gemm`) are each a `Hook`:
its function (`Hook.fn`, static) and its side operands (`Side`: an array and each of its dimensions' axis by
launch name, `templates/axes.py`'s vocabulary). A hook is a pytree: a launch flattens it, its leaves the side
operands it loads tiles of, its structure the static hook its kernel traces. What a template's site gives a
hook (the tile, its indices, the side tiles laid as `laid` lays them) is the template's; what a hook computes
is its traced program (`tuning.program`, at `TRACED_TILE`), which keys every launch that takes it, and whether
a launch's kernel takes it is whether its lowering has a rule for each of its primitives (`lowers`)."""

import dataclasses
import enum
import weakref
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Protocol, runtime_checkable

import jax
import jax.numpy as jnp

from dew.nn.derivative_kinds import marked_call_p
from dew.nn.kernels import generation, targets
from dew.nn.kernels.templates import band
from dew.nn.programs import equations

TRACED_TILE = 16
"""The extent a hook's tile and side tiles are traced at for its identity (`tuning.program`): a launch's keys
and the kernels it names read what a hook computes there, which no tile's extent changes."""


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class Side:
    """A hook's side operand: its array (`value`) and the axis each of its dimensions follows (`axes`,
    static), by launch name (`templates/axes.py`: a GEMM's 'rows', 'depth', 'columns' and 'groups', a
    narrowed epilogue's 'runs', each run's tile its own argument, attention's 'batch', 'heads', 'queries',
    'keys' and 'width', its `Kind`s), None for a dimension of one. A launch reads the tile of it at its own
    tile's origins along those axes."""

    value: Any
    axes: tuple = dataclasses.field(metadata={"static": True})


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class Hook:
    """A hook: `fn` (static), a JAX function of its site's tile, the site's own arguments (attention's
    indices) and a tile of each of its side operands (`sides`, in their order), traced into the kernel's
    body; `fn` None, no hook (`NO_HOOK`), whatever its site. Its identity is what it computes
    (`tuning.program`), never the function object."""

    fn: Callable | None = dataclasses.field(default=None, metadata={"static": True})
    sides: tuple[Side, ...] = ()

    def __post_init__(self):
        if self.fn is None and self.sides:
            raise ValueError("a hook's side operands take its function, none given")


NO_HOOK = Hook()
"""No hook at a site."""


class FieldHook:
    """A hook whose call reads its class's code and its frozen dataclass fields alone, which its type
    promises by subclassing this: one rebuilt each call with equal fields (a softcap's `Capped`) shares its
    analysis by its class and fields (`tuning._held_key`). Any other callable keys by its identity, whatever
    its layout: a class's slots, constructor or init-only values may hold state its fields do not."""


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class RowHook:
    """A row hook: an epilogue a launch runs over each of its tile's rows whole, where its tile's columns come
    a block at a time (a recurrence's output launch's value blocks, `templates.recurrence.output`): its
    `statistic(block_tile, *read_tiles) -> [rows]`, fp32 partials the launch sums across its walk's steps
    (summation the only combiner: another combiner is another seam), and its `fn(block_tile, total,
    *side_tiles) -> out_tile`, applied to each block past the walk with every block's total; a hook of no `fn`
    emits its totals, the launch storing its blocks as computed and its rows' totals beside them, for a
    statistic its program holds a part of (a norm over several heads' values, `norms.OutputNorm.heads`). Both
    static, as `Hook.fn`, its `sides` (`Side`s on `SIDE_AXES`, a side's tile its block on the tile's rows and
    columns) loaded at each block, the launch resolving each axis a side names (its head's where it names
    'heads', the block's columns its head's own) and none it does not. The launch owns the carry, the staging
    and the read past the walk; a row hook holds no launch's facts. A launch keys its build by the two
    functions (each a frozen dataclass of its form, so two forms key apart)."""

    statistic: Callable = dataclasses.field(metadata={"static": True})
    fn: Callable | None = dataclasses.field(metadata={"static": True})
    sides: tuple[Side, ...] = ()
    reads: tuple[int, ...] = dataclasses.field(default=(), metadata={"static": True})
    """The sides its statistic reads, by their places in `sides` (its `fn` reads every one): a launch loads
    no other at a step."""

    TILE = ('rows', 'columns')
    """The axes of a row hook's tile: a block's rows and columns."""

    SIDE_AXES = ('rows', 'heads', 'columns')
    """The axes a side lays its operand on: the tile's rows, the launch's heads and a head's columns."""

    def __post_init__(self):
        # A side's axes some of `SIDE_AXES` in its order, each once, its columns among them: a launch loads
        # its tile in the block's own layout, rows before columns.
        for side in self.sides:
            if tuple(side.axes) != tuple(axis for axis in self.SIDE_AXES if axis in side.axes) \
                    or 'columns' not in side.axes:
                raise ValueError(f"a row hook's side lies on its columns and some of {self.SIDE_AXES} in "
                                 f"that order, each once, not {side.axes}")


def laid(tile: Sequence[str], axes: Sequence[str | None], extents: Mapping[str, int]) -> tuple[int, ...]:
    """The shape of a tile of a side operand on `axes` as a site whose tile is on `tile` lays it: along each
    of the tile's axes the side's extent there (`extents`) where it follows it, else one, so it broadcasts
    against the tile; a scalar where it follows none of them (a head's value at a head's tile). Its other
    axes (a batch row, a head, a group) a launch indexes away at its tile's origin."""
    if not set(tile) & set(axes):
        return ()
    return tuple(extents[axis] if axis in axes else 1 for axis in tile)


def lowering_rules(target) -> dict:
    """The rules a hook's operations need on `target`'s Mosaic launches: a TPU core's TensorCore rules; a
    GPU's at warpgroup semantics. Their lowering modules imported here, where a launch reads them: a model
    importing attention loads neither (about 0.3 s an interpreter)."""
    if targets.tpu(target):
        from jax._src.pallas.mosaic import core as tpu_core, lowering as mosaic_tpu_lowering

        return mosaic_tpu_lowering.lowering_rules[tpu_core.CoreType.TC]
    from dew.nn.kernels import launches

    return launches.mosaic_gpu_rules()


def lowers(fn: Callable | None, arguments: Sequence[jax.ShapeDtypeStruct], target,
           forms: Mapping | None) -> bool:
    """Whether `target`'s Pallas lowering (`lowering_rules`) holds a rule for every primitive of `fn` on its
    site's `arguments` (its tiles, then its side tiles), traced as a launch's body for `target` traces it
    (`launches.tracing_body`, `generation.assumed`: a platform's branch its own): Mosaic GPU's, at warpgroup
    semantics, have none for a transpose, which Triton's lowering takes. A marked span
    (`derivative_kinds.marked_call_p`) lowers as its body, whose primitives are read. And whether the count a
    launch states its cost by prices each of them for `target` in the special functions' `forms` its launch
    compiles them in (`emission.priced`, `emission.forms_of` its family's parameters: a GEMM's accurate ones
    state no `sin`), so a launch admits no operation its count refuses or leaves unpriced. No hook lowers
    anywhere."""
    from dew.nn.kernels import launches
    from dew.nn.kernels.templates import emission

    if fn is None:
        return True
    rules = lowering_rules(target)
    with generation.assumed(target), launches.tracing_body(interpret=False):
        traced = jax.make_jaxpr(fn)(*arguments)
        return all(equation.primitive in rules or equation.primitive is marked_call_p
                   for equation in equations(traced.jaxpr)) and emission.priced(traced.jaxpr, forms)


class Kind(tuple, enum.Enum):
    """Hook side-operand layout vocabulary (`hooks.Side.axes`)."""

    HEAD = ("heads",)
    QUERY = ("batch", "heads", "queries")
    KEY = ("batch", "heads", "keys")
    TILE = ("batch", "heads", "queries", "keys")
    BAND = ("batch", "heads", "queries", "band")
    OUTPUT = ("batch", "queries", "heads", "width")
    WIDTH = ("heads", "width")

    def __repr__(self) -> str:
        # `refusals._identity` keys ops by repr; print enum member name rather than raw axis tuple.
        return f"<{type(self).__name__}.{self.name}: {self.name.lower()!r}>"


def kind_of(side: Side) -> Kind:
    return Kind(side.axes)


def kinds_of(sides: tuple[Side, ...]) -> tuple[Kind, ...]:
    return tuple(map(kind_of, sides))


@runtime_checkable
class WholePrologue(Protocol):
    """Prologue supporting both per-tile kernel execution (`__call__`) and eager whole-tensor `whole`."""

    def __call__(self, tile: jax.Array, positions: jax.Array, *params: jax.Array) -> jax.Array: ...

    def whole(self, operand: jax.Array, *params: jax.Array) -> jax.Array: ...


def prologued(operand: jax.Array, mod: Callable | None, params: tuple[Side, ...]) -> jax.Array:
    """Apply query/key prologue `mod` to `[B, T, H, D]` operand (rematerialized in backward)."""
    if mod is None:
        return operand
    if isinstance(mod, WholePrologue):
        return mod.whole(operand, *(param.value for param in params)).astype(operand.dtype)
    batch, tokens, heads, _ = operand.shape
    positions = jnp.arange(tokens)[:, None]

    def applied(operand, *values):
        sides = tuple(map(Side, values, (param.axes for param in params)))

        def one(tile, row, head):
            taken = (_prologue_param(side, row, head) for side in sides)
            return mod(tile, positions, *taken).astype(tile.dtype)

        # Mapped over the operand's own axes, its layout kept: no gather of its tiles nor transpose after.
        heads_of = jax.vmap(one, in_axes=(1, None, 0), out_axes=1)
        return jax.vmap(heads_of, in_axes=(0, 0, None))(operand, jnp.arange(batch), jnp.arange(heads))

    # Its intermediates recomputed by a differentiating caller, none kept, as a model's own norm keeps none
    # (`norms.normalized_in_fp32`): keeping them raises peak training memory above eager.
    return jax.checkpoint(applied, policy=jax.checkpoint_policies.nothing_saveable)(
        operand, *(param.value for param in params))


def _prologue_param(param: Side, row: jax.Array, head: jax.Array) -> jax.Array:
    """A prologue's `param` as a batch row's and head's tile reads it (`prologued`): a head's scalar, its
    rows' `[T, 1]`, a width's `[1, D]`, a row's width entries `[T, D]` (`Kind.OUTPUT`, a rotation's angles),
    each from the row and head it shares (`shared_place`)."""
    value = param.value
    match kind_of(param):
        case Kind.HEAD:
            return value[head]
        case Kind.WIDTH:
            return value[head if value.shape[0] > 1 else 0][None, :]
        case Kind.OUTPUT:
            return value[row if value.shape[0] > 1 else 0, :, head if value.shape[2] > 1 else 0]
        case _:
            row, head = shared_place(value.shape, row, head)
            return value[row, head][:, None]


def shared_place(shape: tuple[int, ...], row, head) -> tuple:
    """The batch row and head a query, key or tile parameter of `shape` (`[B or 1, H or 1, ...]`) holds for
    a program's batch `row` and query `head`: its own where its extent holds every one, else the one it
    shares (a bias one table for every batch row, T5's `[1, H, Q, K]`), so no caller broadcasts it."""
    return (row if shape[0] > 1 else 0), (head if shape[1] > 1 else 0)


def _per_head(param: Side, row: jax.Array, head: jax.Array, keys: int | None = None,
              origins: Side | None = None) -> jax.Array:
    """`param` as the reference reads it for one batch row and query head, over every query and `keys`
    keys: a band's written out over them from its `origins` (`band_dense`)."""
    value = param.value
    # A band's origins' row the call's own (its values' and its origins' rows each shared apart).
    origin_row = None if origins is None else shared_place(origins.value.shape, row, 0)[0]
    if param.axes in (Kind.QUERY, Kind.KEY, Kind.TILE, Kind.BAND):
        row, head = shared_place(value.shape, row, head)
    if kind_of(param) is Kind.BAND:
        assert origins is not None and origin_row is not None, "a band is read by its origins, after it"
        # Its origins whole keys whatever dtype a truth's draw widened them to (`band_read`'s).
        return band.band_read(value[row, head], origins.value[origin_row, 0],
                              jnp.arange(keys, dtype=jnp.int32))
    match kind_of(param):
        case Kind.HEAD:
            return value[head]
        case Kind.QUERY:
            return value[row, head][:, None]
        case Kind.KEY:
            return value[row, head][None, :]
        case Kind.TILE:
            return value[row, head]
        case Kind.OUTPUT:
            return value[row, :, head]
        case Kind.WIDTH:
            raise ValueError("a width's parameter is a prologue's (`prologued`), no score or output hook's")
    raise ValueError(f"no score or output hook takes a side of kind {kind_of(param)!r} as its tile")


def output_hooked(out: jax.Array, output_mod: Callable | None, output_params: tuple[Side, ...]) -> jax.Array:
    """The normalized output `out` `[B, H, Q, Dv]` under `output_mod`, each batch row's and head's `[Q, Dv]`
    with its parameters as the reference reads them (`_per_head`); `out` itself where there is no hook.

    Mapped over the arrays themselves, each side along its batch and head axes where it holds every row and
    head, so a batch-sharded output and side stay on their devices: mapped over row and head
    indices, each read a side at a traced index, which the partitioner can only gather whole onto every
    device, an output gate gathered from its batch shard onto every device and its gradient reduce-scattered
    back at every step."""
    if output_mod is None:
        return out

    def mapped(name: str, inner: Callable) -> Callable:
        # `inner` over `name`'s axis of the tile and of each side holding it whole, slicing any extra extent
        # to the call's and re-expanding the mapped axis to 1 inside the vmap so kind axis indices hold.
        def over(tile, *sides: Side):
            sliced: list[Side] = []
            axes: list[int | None] = []
            for side in sides:
                if name not in side.axes:
                    sliced.append(side)
                    axes.append(None)
                    continue
                axis = side.axes.index(name)
                if side.value.shape[axis] not in (1, tile.shape[0]):
                    side = dataclasses.replace(
                        side, value=jax.lax.slice_in_dim(side.value, 0, tile.shape[0], axis=axis))
                sliced.append(side)
                axes.append(axis if side.value.shape[axis] > 1 else None)
            return jax.vmap(
                lambda tile, *values: inner(
                    tile,
                    *(dataclasses.replace(side, value=value if axis is None else jnp.expand_dims(value, axis))
                      for side, value, axis in zip(sliced, values, axes, strict=True)),
                ),
                in_axes=(0, *axes))(tile, *(side.value for side in sliced))
        return over

    def one(tile, *sides):
        # Each side at its mapped axes' one row and head, its shared ones' own (`shared_place`).
        first = jnp.zeros((), jnp.int32)
        return output_mod(tile, *(_per_head(side, first, first) for side in sides))

    return mapped("batch", mapped("heads", one))(out, *output_params)


def output_hooked_rows(out: jax.Array, output_mod: Callable | None, output_params: tuple[Side, ...]
                       ) -> jax.Array:
    """`output_hooked` of an output laid `[B, Q, H, Dv]`, as a call returns it."""
    if output_mod is None:
        return out
    return jnp.swapaxes(output_hooked(jnp.swapaxes(out, 1, 2), output_mod, output_params), 1, 2)



_EPILOGUE_HOOKS: weakref.WeakValueDictionary[int, Callable] = weakref.WeakValueDictionary()
"""The output hooks' functions declared entrywise at every extent of their tiles (`epilogue_hook`), each by
its identity, so an unhashable callable is asked of as any other."""


def epilogue_hook[F: Callable](fn: F) -> F:
    """Declare `fn`, an output hook's function, entrywise at every extent of its tiles: each entry of its
    result its output's and sides' entries' alone, by arithmetic that reads none of their extents, so a call
    may apply it in any layout of its rows (a model's gate). Returns `fn`."""
    _EPILOGUE_HOOKS[id(fn)] = fn
    return fn


def declared_entrywise(fn: Callable | None) -> bool:
    """Whether `fn`, an output hook's function (or a prepared one's source, `tuning.Prepared`), is declared
    entrywise at every extent (`epilogue_hook`)."""
    from dew.nn.kernels import tuning

    fn = fn.source if isinstance(fn, tuning.Prepared) else fn
    return fn is not None and _EPILOGUE_HOOKS.get(id(fn)) is fn
