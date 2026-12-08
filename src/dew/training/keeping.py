"""What a remat place keeps beside its saves (row 15751): the values a step's traced program names, priced off
its avals and their making (`named_saves`), and the save-list remat of a place's modules read and extended
by them (`saved`, `saving`) and read back at their base (`unkept`), which a fit search's walk takes in the
compile it makes past a measured miss (`FitSearch.kept_walk`)."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from typing import Protocol, Self, runtime_checkable

import jax.extend.core as jcore
import numpy as np
from flax import linen as nn
from jax.core import ShapedArray

from dew.nn import programs
from dew.nn.backbones.decoder_block import RematPolicy
from dew.nn.kernels.templates.outputs import OUTPUT_DIMS
from dew.nn.residuals import RESIDUALS

MICROBATCH_ROWS = "microbatch_rows"
"""The name the step gives each array of the microbatch it reads (`dew.training.distributed.microbatch`): the
values whose leading axis is the batch's rows a device steps, where a value's provenance of the rows starts
(`named_saves`), the batch read whole and sliced by its part inside the step. No remat policy saves by it
(`RESIDUALS`), and no keep offers it."""

KEPT_CALLS_EXCLUDE = (jcore.primitives.remat_p,)
"""The calls (`dew.nn.programs.called`) whose bodies `named_saves` does not read as the step's own values: a
remat region, whose backward makes its values again under the same names, which read twice would price a
keep at twice its bytes, and whose saves are its rung's, not the keep's. Every other call's body is read: a
name inside one is a residual a remat policy outside saves by it (a derivative-marked call's, where a rule's
differentiated forward names its residuals: the attention rule's `attention_kept`)."""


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


POSITIONAL = frozenset({"cumlogsumexp", "cummax", "cummin", "cumprod", "cumsum", "pbroadcast", "pmax",
                        "pmin", "ppermute", "psum", "pvary", "rev"})
"""The operations beside the entrywise ones (`dew.nn.programs.entrywise`) whose result is an operand's shape,
along an axis or across devices (a cumulative one, a reversal, a collective): the batch's rows lead it as
they lead an operand of its shape (`_rows_out`)."""

ALONG = {"all_gather": "all_gather_dimension", "psum_scatter": "scatter_dimension",
         "reduce_scatter": "scatter_dimension", "split": "axis", "sort": "dimension"}
"""The operations that move one axis of their operand's, named by the parameter that states it: the rows
lead the result where that axis is not the leading one (`_rows_out`)."""

KEEPS_LEADING = frozenset({"slice", "dynamic_slice", "dynamic_update_slice", "scatter", "scatter-add",
                           "scatter_add", "scatter_mul", "scatter_min", "scatter_max", "bitcast_convert_type",
                           "optimization_barrier"})
"""The operations whose result keeps their first operand's leading axis where it is as long (a slice of
other axes, an update into it, a barrier's same values): the rows lead it as they lead that operand."""


def _scan_counts(params) -> tuple[int, int]:
    """A scan's constants and carries by count, as the flat tree of its operands states them (`ft_in`: its
    constants, carries and stacked inputs)."""
    constants, carries, _ = params["ft_in"].unpack()
    return len(constants), len(carries)


def _rows_out(equation, carried: Sequence[int | None], index: int) -> int | None:
    """How many elements of its leading axis each of the batch's rows holds in `equation`'s result at
    `index`, where the rows are proven to lead it (its leading axis's outermost factor, so its bytes scale
    with them), else None; `carried` states the same of each operand, None where the rows do not lead it.
    Proven by the operation, never by a result's shape alone (a gather of fixed rows is as long as the rows
    and stays so at a finer split): an operand's shape element by element (`POSITIONAL`), a move of another
    axis (`ALONG`), a slice, update or barrier keeping the leading axis whole (`KEEPS_LEADING`), a scan's
    carry as it entered, a reshape whose leading axis the rows still divide (a projection's tokens, rows
    merged outermost with their sequence), a gather's indices' leading axis where no slice axis leads its
    result (an embedding read by the rows' tokens), a product's left operand's first batch or free axis, a
    transpose's, broadcast's, reduction's, squeeze's, pad's or convolution's leading axis left in place, a
    concatenation along another axis of operands the rows all lead, and a kernel's result whose leading
    dimension it states as its operand's leading axis (`outputs.OUTPUT_DIMS`, the launch's own statement)."""
    out, params, name = equation.outvars[index].aval, equation.params, equation.primitive.name
    if not isinstance(out, ShapedArray) or not out.shape:
        return None
    shapes: list[tuple[int, ...]] = [var.aval.shape if isinstance(var.aval, ShapedArray) else ()
                                     for var in equation.invars]

    def kept(position: int, *, keeps: bool = True) -> int | None:
        # The operand's, where the result keeps its leading axis as long and the operation keeps it there.
        each = carried[position] if keeps and position < len(carried) else None
        return each if each is not None and shapes[position][:1] == out.shape[:1] else None

    def regrouped(position: int, length: int) -> int | None:
        # A leading axis of `length` the operand's rows still lead, as its outermost factor.
        each = carried[position] if position < len(carried) else None
        rows = None if each is None or not shapes[position] else shapes[position][0] // each
        return None if not rows or length % rows else length // rows

    if programs.entrywise(equation.primitive) or name in POSITIONAL:
        return next((each for each, shape in zip(carried, shapes, strict=True)
                     if each is not None and shape == out.shape), None)
    if name in ALONG or name == "all_to_all":
        moved = ((params["split_axis"], params["concat_axis"]) if name == "all_to_all" else
                 (params[ALONG[name]],))
        return kept(index if name == "sort" else 0, keeps=0 not in moved)
    if name in KEEPS_LEADING:
        return kept(index if name == "optimization_barrier" else 0)
    if name == "scan":
        constants, carries = _scan_counts(params)
        return kept(constants + index, keeps=index < carries)
    if name == "reshape":
        return regrouped(0, out.shape[0])
    if name == "gather":
        # Its leading axis its indices' where none of its slices' axes leads (an embedding's rows read by the
        # rows' tokens); fixed indices into the rows lead nothing.
        offsets = params["dimension_numbers"].offset_dims
        return kept(1, keeps=0 not in offsets and len(shapes[1]) > 1)
    if name == "dot_general":
        (contracting, _), (batch, _) = params["dimension_numbers"]
        free = tuple(axis for axis in range(len(shapes[0])) if axis not in contracting)
        return kept(0, keeps=(tuple(batch) or free)[:1] == (0,))
    if name == "conv_general_dilated":
        operand_axes, _, output_axes = params["dimension_numbers"]
        return kept(0, keeps=operand_axes[0] == 0 and output_axes[0] == 0)
    if name in ("transpose", "broadcast_in_dim", "pad", "concatenate", "squeeze") or name.startswith(
            ("reduce_", "arg")):
        keeps = (params["permutation"][0] == 0 if name == "transpose" else
                 tuple(params["broadcast_dimensions"])[:1] == (0,) if name == "broadcast_in_dim" else
                 tuple(params["padding_config"][0]) == (0, 0, 0) if name == "pad" else
                 params["dimension"] != 0 and None not in carried if name == "concatenate" else
                 0 not in params.get("axes", params.get("dimensions", ())))
        return kept(0, keeps=keeps)
    # A kernel's launch states its results' dimensions (one entry a result of its call); no other result is
    # read by it, nor any operation of the launch's own beside its call.
    stated = (equation.ctx.xla_metadata or {}).get(OUTPUT_DIMS)
    dims = json.loads(stated) if stated else []
    leading = dims[index][0] if len(dims) == len(equation.outvars) and dims[index] else None
    return regrouped(leading[0][0], out.shape[0]) if leading and leading[0][1] == 0 else None


def named_saves(jaxpr: jcore.Jaxpr, share: float) -> dict[str, tuple[int, int]]:
    """Each checkpoint name `jaxpr` (a step's traced program over its microbatch, where a
    derivative rule's forward makes the residuals it names) marks values by, as a remat policy outside it
    reads them, with the bytes a device holds of every value it names, a scan's value its every step's, and
    the operations its making takes (`_made`), which saving it spares a backward: only a name every value of
    which leads with the batch's rows, as a policy saves every value a name marks, so a split's rows scale
    every byte priced. A value leads with them by provenance, not by its shape: each array of the microbatch
    the step names as it forms it (`MICROBATCH_ROWS`), and each value an operation proven to keep them
    leading makes of one (`_rows_out`), into calls and out of them, a `shard_map`'s body's among them; a
    name any other value carries (a weight's, a state's, a product over the rows, fixed rows gathered) is
    left out, its bytes unproven. A value outside a
    `shard_map` is the batch's, a device holding `share` of it; one inside its body a device's own, held
    whole (the attention rule's residuals, whose launch runs there). Each value is counted once per
    invocation, whatever names it: a body two calls run is two values, and a call's result is the value its
    body returned (a name lifted out of a derivative-marked call, the one value inside it). A tangent is
    named by none (JAX's `name_p` names its primal alone), so the backward adds nothing. The bytes are
    logical shares, a device's buffers' authority its compile's (`dew.training.live_buffers`)."""
    found: dict[str, tuple[int, int]] = {}
    unproven: set[str] = set()
    seen: set[Value] = set()
    makers: dict[Value, jcore.JaxprEqn] = {}
    top = {var: Value() for var in jaxpr.invars}
    # Each value the rows lead, by the elements of its leading axis a row holds there (`_rows_out`), seeded
    # where the step names its microbatch (`MICROBATCH_ROWS`).
    rowed: dict[Value, int] = {}

    def walk(body: jcore.Jaxpr, values: dict[jcore.Var, Value], times: int, *, local: bool) -> None:
        # Each value of this invocation by its token, a fresh one where nothing outside it made it.
        def token(var: jcore.Var | jcore.Literal) -> Value:
            return values.setdefault(var, Value()) if isinstance(var, jcore.Var) else Value()

        for equation in body.eqns:
            name = equation.primitive.name
            called = (None if name in ("scan", "shard_map") or equation.primitive in KEPT_CALLS_EXCLUDE
                      else programs.called(equation))
            if equation.primitive is jcore.primitives.name_p:
                held = token(equation.invars[0])
                values[equation.outvars[0]] = held
                aval, named = equation.invars[0].aval, equation.params["name"]
                if named == MICROBATCH_ROWS:
                    rowed[held] = 1
                elif not isinstance(aval, ShapedArray) or held not in rowed:
                    unproven.add(named)
                elif held not in seen:
                    seen.add(held)
                    maker = makers.get(held)
                    total = found.get(named, (0, 0))
                    bytes_held = int(math.prod(aval.shape) * aval.dtype.itemsize * (1 if local else share))
                    found[named] = (total[0] + times * bytes_held,
                                    total[1] + times * (0 if maker is None else _made(maker)))
            elif name in ("scan", "shard_map") or called is not None:
                inner = ((equation.params["jaxpr"].jaxpr,) if name == "scan" else
                         (called,) if called is not None else tuple(jcore.jaxprs_in_params(equation.params)))
                for sub in inner:
                    if name == "scan":
                        # A scan's arguments are fresh each step, its constants and carries leading with the
                        # rows as their operands do.
                        given = {var: Value() for var in sub.invars}
                        held_over = sum(_scan_counts(equation.params))
                        carried = zip(sub.invars[:held_over], equation.invars[:held_over], strict=True)
                        rowed.update({given[var]: rowed[values[operand]] for var, operand in carried
                                      if isinstance(operand, jcore.Var) and values.get(operand) in rowed})
                    else:
                        # A call's operands are its body's arguments.
                        given = ({} if len(sub.invars) != len(equation.invars) else
                                 {var: token(operand) for var, operand in zip(sub.invars, equation.invars,
                                                                              strict=True)})
                    walk(sub, given, times * (equation.params["length"] if name == "scan" else 1),
                         local=local or name == "shard_map")
                    if name != "scan" and len(sub.outvars) == len(equation.outvars):
                        # A call's results are the values its body returned.
                        values.update({out: given.get(returned, Value()) if isinstance(returned, jcore.Var)
                                       else Value() for out, returned in zip(equation.outvars, sub.outvars,
                                                                             strict=True)})
            operands = [rowed.get(values[var]) if isinstance(var, jcore.Var) and var in values else None
                        for var in equation.invars]
            for index, out in enumerate(equation.outvars):
                if out not in values:
                    values[out] = made = Value()
                    makers[made] = equation
                    if any(each is not None for each in operands) and (
                            led := _rows_out(equation, operands, index)) is not None:
                        rowed[made] = led

    walk(jaxpr, top, 1, local=False)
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


def unkept(modules: Sequence[nn.Module]) -> tuple[nn.Module, ...]:
    """`modules` with each save list a keep extended (`saving`) back at the rung it stands at
    (`decoder_recompute.standing`), every other module as it is."""
    from dew.nn.backbones.decoder_recompute import standing

    def base(module: nn.Module) -> nn.Module:
        if not isinstance(module, Rematted) or not isinstance(module.remat, RematPolicy):
            return module
        stands = standing(module.remat)
        return module if stands is None or stands == module.remat else module.clone(remat=stands)

    return tuple(base(module) for module in modules)


def chosen(offered: Sequence[tuple[str, int, int]], room: int) -> list[tuple[str, int]]:
    """The names of `offered` (each with a device's bytes and the operations its making takes) kept within
    `room`, the most operations a byte first, while their bytes stay within it: those a remat policy may
    name alone (`RESIDUALS`), a trace's other names (a layer's own, a step's bookkeeping) none of a
    policy's, and each with bytes to charge (one a split's rows scaled to none is no offer, which no room
    could refuse)."""
    taken, used = [], 0
    saveable = [each for each in offered if each[0] in RESIDUALS and each[1] > 0]
    for name, held, _ in sorted(saveable, key=lambda each: -each[2] / each[1]):
        if used + held <= room:
            taken.append((name, held))
            used += held
    return taken
