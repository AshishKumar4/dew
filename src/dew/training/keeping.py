"""What a remat place keeps beside its saves (row 15751): the values a step's traced program names, priced off
its avals and their making (`named_saves`), and the save-list remat of a place's modules read and extended
by them (`saved`, `saving`), which a fit search's jump takes in its one compile (`FitSearch.kept`)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Protocol, Self, runtime_checkable

import jax.extend.core as jcore
import numpy as np
from flax import linen as nn
from jax.core import ShapedArray

from dew.nn.backbones.decoder_block import RematPolicy
from dew.nn.residuals import RESIDUALS

CALLS = ("jit", "pjit", "closed_call", "core_call", "custom_jvp_call", "custom_vjp_call",
         "custom_vjp_call_jaxpr", "shard_map", "marked_call")
"""The calls whose body a remat around them reads as its own values (`named_saves`): a name inside one is a
residual a policy saves by it. A derivative-marked call (`dew.nn.derivative_kinds.marked_call_p`) among
them: a call primitive, whose partial evaluation recurses into its body under the same policy, where a
rule's differentiated forward names its residuals (the attention rule's `attention_kept`). Not a remat
region: a step's backward makes its values again under the same names, which read twice would price a
keep at twice its bytes, and a remat's own saves are its rung's, not the keep's."""


def _made(equation) -> int:
    """The operations `equation` takes: a matrix product's multiply-adds twice, a call's body's, any other's
    output elements."""
    if equation.primitive.name == "dot_general":
        (contracting, _), _ = equation.params["dimension_numbers"]
        depth = int(np.prod([equation.invars[0].aval.shape[axis] for axis in contracting]))
        return 2 * depth * int(np.prod(equation.outvars[0].aval.shape))
    inner = list(jcore.jaxprs_in_params(equation.params))
    if inner:
        return sum(_made(each) for sub in inner for each in sub.eqns)
    return sum(int(np.prod(out.aval.shape)) for out in equation.outvars if isinstance(out.aval, ShapedArray))


class Value:
    """One value of one invocation of a traced body (`named_saves`), however many variables name it."""


def named_saves(jaxpr: jcore.Jaxpr, rows: int, share: float) -> dict[str, tuple[int, int]]:
    """Each checkpoint name `jaxpr` (a step's traced program over a microbatch of `rows` rows, where a
    derivative rule's forward makes the residuals it names) marks values by, as a remat policy outside it
    reads them, with the bytes a device holds of every value it names, a scan's value its every step's, and
    the operations its making takes (`_made`), which saving it spares a backward: only a name every value of
    which is the batch's rows' (its leading axis `rows` long, a device holding `share` of them), as a policy
    saves every value a name marks; a name any other value carries (replicated, a `shard_map` body's
    group's own, laid out otherwise) is left out, its bytes unproven. Each value is counted once per
    invocation, whatever names it: a body two calls run is two values, and a call's result is the value its
    body returned (a name lifted out of a derivative-marked call, the one value inside it). A tangent is
    named by none (JAX's `name_p` names its primal alone), so the backward adds nothing. The bytes are
    logical shares, a device's buffers' authority its compile's (`dew.training.live_buffers`)."""
    found: dict[str, tuple[int, int]] = {}
    unproven: set[str] = set()
    seen: set[Value] = set()
    makers: dict[Value, jcore.JaxprEqn] = {}

    def walk(body: jcore.Jaxpr, values: dict[jcore.Var, Value], times: int, *, local: bool) -> None:
        # Each value of this invocation by its token, a fresh one where nothing outside it made it.
        def token(var: jcore.Var | jcore.Literal) -> Value:
            return values.setdefault(var, Value()) if isinstance(var, jcore.Var) else Value()

        for equation in body.eqns:
            name = equation.primitive.name
            if equation.primitive is jcore.primitives.name_p:
                held = token(equation.invars[0])
                values[equation.outvars[0]] = held
                aval, named = equation.invars[0].aval, equation.params["name"]
                if local or not isinstance(aval, ShapedArray) or not aval.shape or aval.shape[0] != rows:
                    unproven.add(named)
                elif held not in seen:
                    seen.add(held)
                    maker = makers.get(held)
                    total = found.get(named, (0, 0))
                    bytes_held = int(math.prod(aval.shape) * aval.dtype.itemsize * share)
                    found[named] = (total[0] + times * bytes_held,
                                    total[1] + times * (0 if maker is None else _made(maker)))
            elif name == "scan" or name in CALLS:
                inner = (equation.params["jaxpr"].jaxpr,) if name == "scan" else tuple(
                    jcore.jaxprs_in_params(equation.params))
                for sub in inner:
                    # A call's operands are its body's arguments; a scan's are fresh each step.
                    given = ({} if name == "scan" or len(sub.invars) != len(equation.invars) else
                             {var: token(operand) for var, operand in zip(sub.invars, equation.invars,
                                                                          strict=True)})
                    walk(sub, given, times * (equation.params["length"] if name == "scan" else 1),
                         local=local or name == "shard_map")
                    if name != "scan" and len(sub.outvars) == len(equation.outvars):
                        # A call's results are the values its body returned.
                        values.update({out: given.get(returned, Value()) if isinstance(returned, jcore.Var)
                                       else Value() for out, returned in zip(equation.outvars, sub.outvars,
                                                                             strict=True)})
            for out in equation.outvars:
                if out not in values:
                    values[out] = made = Value()
                    makers[made] = equation

    walk(jaxpr, {}, 1, local=False)
    return {named: each for named, each in found.items() if named not in unproven}


@runtime_checkable
class Rematted(Protocol):
    """A module recomputing its backward by a remat policy (`RematPolicy`), None for none."""

    remat: RematPolicy | None

    def clone(self, **updates) -> Self: ...


def saved(modules: Sequence[nn.Module]) -> frozenset[str] | None:
    """The names `modules`' remat keeps where each that remats saves by a list of them
    (`RematPolicy.save`), None where none does or one recomputes by another rule."""
    policies = [module.remat for module in modules
                if isinstance(module, Rematted) and module.remat is not None]
    if not policies or not all(isinstance(each, RematPolicy) and not each.recompute for each in policies):
        return None
    return frozenset(name for each in policies for name in each.save)


def saving(modules: Sequence[nn.Module], names: Sequence[str]) -> tuple[nn.Module, ...]:
    """`modules` with each save-list remat keeping `names` too."""
    def kept(module: nn.Module) -> nn.Module:
        if not isinstance(module, Rematted) or not isinstance(module.remat, RematPolicy):
            return module
        remat = module.remat
        return module.clone(remat=RematPolicy(save=(*remat.save, *names), offload=remat.offload))

    return tuple(kept(module) for module in modules)


def chosen(offered: Sequence[tuple[str, int, int]], room: int) -> list[tuple[str, int]]:
    """The names of `offered` (each with a device's bytes and the operations its making takes) kept within
    `room`, the most operations a byte first, while their bytes stay within it: those a remat policy may
    name alone (`RESIDUALS`), a trace's other names (a layer's own, a step's bookkeeping) none of a
    policy's."""
    taken, used = [], 0
    saveable = [each for each in offered if each[0] in RESIDUALS]
    for name, held, _ in sorted(saveable, key=lambda each: -each[2] / each[1] if each[1] else 0.0):
        if used + held <= room:
            taken.append((name, held))
            used += held
    return taken
