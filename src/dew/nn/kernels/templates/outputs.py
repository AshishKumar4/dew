"""A kernel's outputs stated as its operands' axes: the one expression a launch's output shapes and the
dimensions each descends from are both derived from, so a template cannot state a map that disagrees with the
shapes it emits, and a buffer its kernel defines reads which operand axes it scales with
(`dew.training.live_buffers.peak_live`'s `dims`, through its custom call's `OUTPUT_DIMS`). A dimension is a
product of operand axes and constant sizes (`axis`, `Dim.__mul__`), divided or padded by a constant
(`Dim.__floordiv__`, `Dim.ceil_div`, `Dim.padded`): a packed row of a batch's sequences is the product of
their axes, a chunk count its sequence's axis over the chunk. An output stated as a plain
`jax.ShapeDtypeStruct` states none (unknown)."""

from __future__ import annotations

import dataclasses
import json
import math
import weakref
from collections.abc import Sequence

import jax
from jax._src import core as jax_core

from dew.nn.kernels.templates.axes import whole

OUTPUT_DIMS = "output_dims"
"""The frontend attribute a kernel's custom call states its outputs' dimensions by (`stated`): JSON, a list an
output (in the call's order of its stated outputs), an entry a dimension, each the `[operand, axis]` pairs it
is the product of, the operands in the call's order: empty for a constant size, "rows" for the rows of the
call the value serves, which scale with the step's (a gather through a slot table its program generates,
whose rows no operand carries), null for an output stated with none (its dimensions unknown)."""

OPERAND_DIMS = "operand_dims"
"""The frontend attribute a kernel's custom call states the dimensions of the buffers it takes in place by
(`declared`): JSON, an entry an operand, each a buffer's dimensions as `OUTPUT_DIMS` states an output's (an
entry a dimension, null for one stated opaque, `opaque`), null for an operand stated with none: a buffer a
launch fills and adds into (`dew.nn.kernels.launches.filled`), whose own provenance is a constant's, read
where an output aliases it (`dew.training.live_buffers`)."""


@dataclasses.dataclass(frozen=True, eq=False)
class Dim:
    """An output dimension: the product of its `axes` (each an operand and one of its axes) and `constant`,
    divided by `divisor` (rounded up where `ceil`) and rounded up to a multiple of `multiple`."""

    axes: tuple[tuple[jax.Array, int], ...]
    constant: int = 1
    divisor: int = 1
    ceil: bool = False
    multiple: int = 1
    stated: int | None = None
    opaque: bool = False

    @property
    def size(self) -> int:
        """Its size, from its operands' own shapes, or the one its launch states (`sized`)."""
        if self.stated is not None:
            return self.stated
        product = self.constant * math.prod(operand.shape[index] for operand, index in self.axes)
        quotient = -(-product // self.divisor) if self.ceil else product // self.divisor
        return whole(quotient, self.multiple)

    def __mul__(self, other: Dim | int) -> Dim:
        if self.opaque or (isinstance(other, Dim) and other.opaque):
            raise ValueError("an opaque dimension states no axes to multiply")
        if self.divisor != 1 or self.multiple != 1:
            raise ValueError("a dimension divided or padded is a product's last step, not a factor")
        if isinstance(other, int):
            return dataclasses.replace(self, constant=self.constant * other)
        if other.divisor != 1 or other.multiple != 1:
            raise ValueError("a dimension divided or padded is a product's last step, not a factor")
        return Dim((*self.axes, *other.axes), self.constant * other.constant)

    __rmul__ = __mul__

    def __floordiv__(self, divisor: int) -> Dim:
        return self._divided(divisor, ceil=False)

    def ceil_div(self, divisor: int) -> Dim:
        """It over `divisor`, rounded up (a tile count over a ragged edge)."""
        return self._divided(divisor, ceil=True)

    def sized(self, size: int) -> Dim:
        """It at `size`, which its launch computes of its axes otherwise than a product, a quotient or a
        padding states (a GEMM's rows: its walked rows less the extension past its last tile): the axes it
        descends from its own, its size the launch's."""
        return dataclasses.replace(self, stated=size)

    def padded(self, multiple: int) -> Dim:
        """It rounded up to a multiple of `multiple` (a tile's rows past a ragged edge)."""
        if self.multiple != 1:
            raise ValueError("a dimension is padded once")
        return dataclasses.replace(self, multiple=multiple)

    def _divided(self, divisor: int, *, ceil: bool) -> Dim:
        if self.divisor != 1 or self.multiple != 1:
            raise ValueError("a dimension is divided once, before it is padded")
        return dataclasses.replace(self, divisor=divisor, ceil=ceil)


def opaque(size: int) -> Dim:
    """A dimension of `size` whose operand axes go unstated: what its kernel computes it of is no product of
    them its launch states (a padded key count beside its rows), read as unknown (`stated`'s null)."""
    return Dim((), stated=size, opaque=True)


def axis(operand: jax.Array, index: int) -> Dim:
    """Axis `index` of `operand`, one of the kernel's operands, as an output dimension."""
    if not -len(operand.shape) <= index < len(operand.shape):
        raise ValueError(f"an operand of shape {operand.shape} has no axis {index}")
    return Dim(((operand, index % len(operand.shape)),))


@dataclasses.dataclass(frozen=True, eq=False)
class Output:
    """A kernel output of `dtype` whose dimensions its operands' axes state (`Dim`; an int, a constant
    size)."""

    dims: tuple[Dim | int, ...]
    dtype: jax.typing.DTypeLike

    @property
    def shape(self) -> tuple[int, ...]:
        """Its sizes, its dimensions' (`Dim.size`), as a `jax.ShapeDtypeStruct`'s are read."""
        return tuple(dim if isinstance(dim, int) else dim.size for dim in self.dims)

    @property
    def struct(self) -> jax.ShapeDtypeStruct:
        """Its shape and dtype."""
        return jax.ShapeDtypeStruct(self.shape, self.dtype)


def output(dtype: jax.typing.DTypeLike, *dims: Dim | int) -> Output:
    """An output of `dtype` whose dimensions are `dims`, each its operands' axes (`axis`) or a constant
    size."""
    return Output(dims, dtype)


def _stated_leaf(leaf) -> bool:
    return isinstance(leaf, Output)


def dimensioned(out_type) -> bool:
    """Whether `out_type`, a kernel's outputs, states any as its operands' axes (`Output`)."""
    return any(isinstance(leaf, Output) for leaf in jax.tree.leaves(out_type, is_leaf=_stated_leaf))


def structs[Stated](out_type: Stated) -> Stated:
    """`out_type`, a kernel's outputs, each stated `Output` as its shape and dtype (`Output.struct`)."""
    return jax.tree.map(lambda leaf: leaf.struct if isinstance(leaf, Output) else leaf, out_type,
                        is_leaf=_stated_leaf)


def declared(out_type, operands: Sequence[jax.Array]) -> dict[str, str]:
    """The frontend attributes a kernel called with `operands` whose outputs are `out_type` declares its
    outputs' dimensions by (`OUTPUT_DIMS`, `stated`), where it states any as its operands' axes, and those of
    the buffers among its operands a launch fills (`OPERAND_DIMS`, `fill_stated`), where it takes any."""
    held = {OUTPUT_DIMS: stated(out_type, operands)} if dimensioned(out_type) else {}
    fills = [_fill_of(operand) for operand in operands]
    if any(fill is not None for fill in fills):
        held[OPERAND_DIMS] = json.dumps([None if fill is None else _dims(fill, operands, given=False)
                                         for fill in fills], separators=(",", ":"))
    return held


def stated(out_type, operands: Sequence[jax.Array]) -> str:
    """`OUTPUT_DIMS` of a kernel called with `operands` whose outputs are `out_type`: each output's dimensions
    as the `[operand, axis]` pairs they are the products of, an operand by its place among `operands`. An
    operand a dimension names that the call is not given is refused: its place would be another's."""
    leaves = jax.tree.leaves(out_type, is_leaf=_stated_leaf)
    return json.dumps([_dims(leaf, operands) if isinstance(leaf, Output) else None for leaf in leaves],
                      separators=(",", ":"))


def _dims(leaf: Output, operands: Sequence[jax.Array], *, given: bool = True) -> list:
    """`leaf`'s dimensions as `OUTPUT_DIMS` states them: each the `[operand, axis]` pairs it is the product
    of, an operand by its place among `operands`, empty for a constant size, None for an opaque one
    (`opaque`). An operand a dimension names that the call is not given is refused where `given` (an
    output's: its place would be another's); else that dimension is opaque to the call (a fill another of
    the launches taking it is anchored to)."""
    def place(operand: jax.Array) -> int | None:
        found = [index for index, held in enumerate(operands) if held is operand]
        if not found and given:
            raise ValueError("an output dimension names an operand the kernel is not called with")
        return found[0] if found else None

    def pairs(dim: Dim) -> list | None:
        placed = [(place(operand), index) for operand, index in dim.axes]
        return None if any(at is None for at, _ in placed) else [[at, index] for at, index in placed]

    return [[] if isinstance(dim, int) else None if dim.opaque else pairs(dim) for dim in leaf.dims]


_FILLS: dict[int, tuple[weakref.ref, Output]] = {}
"""Each buffer a launch fills (`fill_stated`), by its identity, while it lives: its weak reference and what it
is of its operands' axes."""


def fill_stated(buffer, stated: Output) -> None:
    """Hold `stated` as what `buffer`, a buffer a launch fills and takes in place (an accumulator's zeros), is
    of its operands' axes, until `buffer` is gone, for the launch it is passed to to declare (`declared`'s
    `OPERAND_DIMS`): its own provenance a constant's broadcast, which no operand axis states. A concrete
    buffer (made eagerly) is no operand of a traced launch, whose trace takes it as a value of its own: it
    states nothing."""
    if not isinstance(buffer, jax_core.Tracer):
        return
    key = id(buffer)
    _FILLS[key] = (weakref.ref(buffer, lambda _, key=key: _FILLS.pop(key, None)), stated)


def _fill_of(operand) -> Output | None:
    """What `operand` was stated of its kernel's operands' axes as a fill (`fill_stated`); None for none."""
    held = _FILLS.get(id(operand))
    return held[1] if held is not None and held[0]() is operand else None
