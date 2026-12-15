"""A recurrence launch's outputs as its call's tokens lay them (`Rows`, `TokenLaid`): each stated to its
kernel as the launch's token operand's leading axis makes it (`stated_outputs`, `outputs.OUTPUT_DIMS`), so a
reader of the call's rows (the remat keeper's provenance, `dew.training.keeping`; the live buffers',
`dew.training.live_buffers`) follows them through the launch, as no output stated null lets it."""

import dataclasses
from collections.abc import Sequence
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp

from dew.nn.kernels.templates import outputs

if TYPE_CHECKING:
    from dew.nn.kernels.templates.recurrence.mainloop import Call


@dataclasses.dataclass(frozen=True)
class Rows:
    """A launch's output `[rows, columns]` of `dtype` laid as its operands are (`mainloop.Operand.shape`): its
    rows the call's tokens' (a token's row, a chunk's square or memories of its tokens), which a launch naming
    its token operand states as that operand's leading axis (`launch_kernel`'s `rows`), its size its own
    (`outputs.Dim.sized`); read as a shape and dtype elsewhere."""

    rows: int
    columns: int
    dtype: jnp.dtype

    @property
    def shape(self) -> tuple[int, int]:
        return self.rows, self.columns

    @property
    def struct(self) -> jax.ShapeDtypeStruct:
        return jax.ShapeDtypeStruct(self.shape, self.dtype)

    def stated(self, token: jax.Array) -> outputs.Output:
        """It stated as `token`'s leading axis, its size its own."""
        return outputs.output(self.dtype, outputs.axis(token, 0).sized(self.rows), self.columns)


@dataclasses.dataclass(frozen=True)
class TokenLaid:
    """A launch's output of `shape` and `dtype` one of whose axes, `at`, the call's tokens make (a value a
    token a head, `[HV, R]`, a key block's, `[blocks, HV, R]`, or the memories of its sequences or chunks,
    `[B HV Dk, Dv]`): stated as `Rows` is, that axis the token operand's leading one at its own size, its
    others constants; read as a shape and dtype elsewhere."""

    shape: tuple[int, ...]
    at: int = -1
    dtype: jax.typing.DTypeLike = jnp.float32

    @property
    def struct(self) -> jax.ShapeDtypeStruct:
        return jax.ShapeDtypeStruct(self.shape, self.dtype)

    def stated(self, token: jax.Array) -> outputs.Output:
        """It stated as `token`'s leading axis makes its axis `at`, at its own size."""
        at = self.at % len(self.shape)
        tokens = outputs.axis(token, 0).sized(self.shape[at])
        dims = (tokens if axis == at else size for axis, size in enumerate(self.shape))
        return outputs.output(self.dtype, *dims)


def stated_outputs(out_type, arrays: Sequence[jax.Array], rows: int | None, call: "Call"):
    """`launch_kernel`'s outputs as its kernel takes them: each `Rows` and `TokenLaid` stated as the token
    operand `arrays[rows]` leads it, its other outputs as given; where the launch names no token operand,
    each its shape alone."""
    if rows is None:
        return jax.tree.map(lambda leaf: leaf.struct if isinstance(leaf, _LAID) else leaf, out_type)
    token = arrays[rows]
    assert token.shape[0] % call.rows == 0, "a launch's token operand is laid by the call's tokens"
    return jax.tree.map(lambda leaf: leaf.stated(token) if isinstance(leaf, _LAID) else leaf, out_type)


_LAID = (Rows, TokenLaid)
"""The outputs a launch states as its token operand lays them (`stated_outputs`)."""
