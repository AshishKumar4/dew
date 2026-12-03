"""dew.nn.kernels.templates.base: a template's config is the one it derives that a block of the device
holds, and a call's implementation, as a selector over them takes it (`dew.nn.kernels.selection`), the
first in its order that runs the call."""

import dataclasses
from typing import ClassVar

import jax
import jax.numpy as jnp

from dew.nn.kernels import generation
from dew.nn.kernels.selection import Kernel, Op, Requirement, select
from dew.nn.kernels.templates.base import Call, Template, call


@dataclasses.dataclass(frozen=True, order=True)
class Block:
    rows: int


@dataclasses.dataclass(frozen=True)
class Doubling(Template):
    """A launch over `x [rows, width]` whose program stages `rows` of fp32 rows."""

    config_cls: ClassVar[type[Block]] = Block
    name: ClassVar[str] = "doubling"

    def _fwd(self, x, *, config, return_residuals=False):
        return x * 2, None

    def derived(self, ba, target):
        # The most rows of (8, 16, 32, 64) a block of `target` holds, else the fewest.
        held = [Block(rows) for rows in (8, 16, 32, 64)
                if self.staged_bytes(ba, Block(rows), target) <= generation.shared_budget(target)]
        return held[-1] if held else Block(8)

    def staged_bytes(self, ba, config, target):
        return config.rows * ba.arguments["x"].shape[1] * 4


def bound(op, width=512):
    return op.bind(jax.ShapeDtypeStruct((4096, width), jnp.float32))


@dataclasses.dataclass(frozen=True)
class Slow(Doubling):
    name: ClassVar[str] = "slow"

    def cost(self, ba, config, target):
        return 10.0


@dataclasses.dataclass(frozen=True)
class Hopper(Doubling):
    name: ClassVar[str] = "hopper"

    def eligible(self, ba, target):
        return target.wgmma and ba.arguments["x"].dtype == jnp.bfloat16

    def cost(self, ba, config, target):
        return 0.1


@dataclasses.dataclass(frozen=True)
class Unpriced(Doubling):
    """An implementation with no cost facts on its target, as XLA on a TPU."""

    name: ClassVar[str] = "unpriced"

    def cost(self, ba, config, target):
        raise ValueError("no cost facts")


def choose(implementations, x) -> Template:
    """The implementation of `implementations` a selector over them runs for a call on `x`: each its
    kernel where it runs the call (`Template.eligible`), in their order."""
    op = Op(generation.Choice.DECODE, tuple(Kernel(
        implementation.name,
        (Requirement[Call]("eligible", lambda case, name=implementation.name: case.eligible(name),
                           "it does not run the call here", row=generation.INHERENT),))
        for implementation in implementations))
    bound = call(implementations, x)
    return bound.implementation(select(op, bound).kernel)


def _selected(kernels: dict, generic: tuple = (), named: str | None = None) -> str:
    """The kernel a selector over `kernels` (name to whether it takes the call), the `generic` ones
    (taking every call) after them, runs, `named` as `generation.chosen` names it; a kernel `None`
    names takes no call but by name, as CUTLASS's grouped GEMM off its declared cells
    (`grouped_matmul.DECLARED_ONLY`)."""
    def requirement(takes):
        if takes is None:
            return Requirement[None]("named", lambda case: False, "", row=generation.INHERENT,
                                     kind="measured")
        return Requirement[None]("takes", lambda case: takes, "", row=generation.INHERENT)

    ops = [Kernel[None](name, (requirement(takes),)) for name, takes in kernels.items()]
    ops += [Kernel[None](name, (), generic=True) for name in generic]
    with generation.assumed("sm90"), generation.chosen(decode=named):
        return select(Op(generation.Choice.DECODE, tuple(ops)), None).kernel


