"""JAX hooks and their typed side operands for attention and products."""

import dataclasses
import enum
import weakref
from collections.abc import Callable
from typing import Any, Protocol, runtime_checkable

import jax
import jax.numpy as jnp


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class Side:
    """A hook's side operand: its array (`value`) and the axis each of its dimensions follows (`axes`,
    static), by launch name (`axes.py`: a GEMM's 'rows', 'depth', 'columns' and 'groups', a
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


@dataclasses.dataclass(frozen=True)
class Prepared:
    """A template hook as every launch takes it (`tuning.KernelOp.prepared`): its `source`, a function of a
    tile and its side tiles. Equal, hashed, keyed (`tuning.program`, `value_json.held_key`) and stored
    (`value_json.encoded`) as its source, so an op holding it compares, keys and stores as one holding the
    source. Pickled as its source (`__reduce__`): a stored truth holds no closure."""

    source: Callable

    def __call__(self, *args, **kwargs):
        return self.source(*args, **kwargs)

    def __reduce__(self):
        return (prepared, (self.source,))


def prepared(hook):
    """`hook` as every template launch takes it, explicit or inferred (`tuning.KernelOp.prepared`): a prepared
    hook as it is, None as None."""
    if hook is None or isinstance(hook, Prepared):
        return hook
    return Prepared(hook)


class Kind(tuple, enum.Enum):
    """Hook side-operand layout vocabulary (`hooks.Side.axes`)."""

    HEAD = ("heads",)
    QUERY = ("batch", "heads", "queries")
    KEY = ("batch", "heads", "keys")
    TILE = ("batch", "heads", "queries", "keys")
    OUTPUT = ("batch", "queries", "heads", "width")
    WIDTH = ("heads", "width")

    def __repr__(self) -> str:
        # `refusals._identity` keys ops by repr; print enum member name rather than raw axis tuple.
        return f"<{type(self).__name__}.{self.name}: {self.name.lower()!r}>"


def kind_of(side: Side) -> Kind:
    return Kind(side.axes)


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


def _output_side(param: Side) -> jax.Array:
    """One output tile's side, with its batch and head axes already mapped to singletons."""
    value = param.value
    match kind_of(param):
        case Kind.HEAD:
            return value[0]
        case Kind.QUERY:
            return value[0, 0][:, None]
        case Kind.KEY:
            return value[0, 0][None, :]
        case Kind.TILE:
            return value[0, 0]
        case Kind.OUTPUT:
            return value[0, :, 0]
        case Kind.WIDTH:
            raise ValueError("a width parameter belongs to a prologue")


def output_hooked(out: jax.Array, output_mod: Callable | None, output_params: tuple[Side, ...]) -> jax.Array:
    """The normalized output `out` `[B, H, Q, Dv]` under `output_mod`, each batch row's and head's `[Q, Dv]`
    with its parameters as the reference reads them (`_output_side`); `out` itself where there is no hook.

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
        return output_mod(tile, *map(_output_side, sides))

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
    """Whether `fn`, an output hook's function (or a prepared one's source, `Prepared`), is declared
    entrywise at every extent (`epilogue_hook`)."""
    fn = fn.source if isinstance(fn, Prepared) else fn
    return fn is not None and _EPILOGUE_HOOKS.get(id(fn)) is fn
