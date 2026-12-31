"""What a remat place keeps beside its saves (row 15751): the values a step's traced program names, priced off
its avals and their making (`named_saves`), and the save-list remat of a place's modules read and extended
by them (`saved`, `saving`) and read back at their base (`unkept`), which a fit search's walk takes in the
compile it makes past a measured miss (`FitSearch.kept_walk`)."""

from __future__ import annotations

import dataclasses
import json
import math
from collections.abc import Mapping, Sequence
from typing import NamedTuple, Protocol, runtime_checkable

import jax.extend.core as jcore
import numpy as np
import rime as _rime
from flax import linen as nn
from jax._src.state import types as state_types
from jax.core import ShapedArray
from jax.sharding import AxisType

from dew.nn import programs
from dew.nn.backbones.decoder_block import RematPolicy, Rematted
from dew.nn.backbones.decoder_recompute import rung_of
from dew.nn.kernels.outputs import OUTPUT_DIMS
from dew.nn.protocols import RecomputeStatement, Recomputing, StatesRecompute
from dew.nn.residuals import DELTA_RESIDUALS, MEMORY_RESIDUALS, RESIDUALS, Residual, offered_p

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


def _launch_statements(body: jcore.Jaxpr) -> dict[jcore.Var, str]:
    """What the results of `body`'s launches state of their dimensions (`outputs.OUTPUT_DIMS`), each by the
    result: a Rime launch's tags on its results (`dew._rime.composites.common`), its own operation holding
    none (row 21101)."""
    return {equation.invars[0]: stated for equation in body.eqns
            if (tags := programs.metadata_tag(equation)) and isinstance(equation.invars[0], jcore.Var)
            and (stated := tags.get(OUTPUT_DIMS))}


def _placed_bytes(aval: ShapedArray) -> int | None:
    """The bytes each device holds of a value of `aval` an Explicit mesh places (its sharding's spec over the
    mesh's axes), None where its placement is not stated (an Auto or Manual mesh's, or none)."""
    mesh, spec = aval.sharding.mesh, aval.sharding.spec
    if AxisType.Explicit not in mesh.axis_types:
        return None
    split = math.prod(mesh.shape[axis] for entry in spec if entry is not None
                      for axis in ((entry,) if isinstance(entry, str) else entry))
    return math.prod(aval.shape) * aval.dtype.itemsize // split


def _positional(equation) -> bool:
    """Whether `equation`'s result is its operands' shape, each read where it is along the leading axis: an
    entrywise operation, one of `POSITIONAL`, or a sort along another axis (each leading index's slices
    sorted alone, by their own keys: an argsort of the rows' keys carries their indices, `lax.sort`'s
    iota)."""
    name = equation.primitive.name
    return (programs.entrywise(equation.primitive) or name in POSITIONAL
            or (name == "sort" and equation.params["dimension"] != 0))


def _batched(equation) -> bool:
    """Whether `equation` is a gather or a scatter batched along its operand's leading axis and its indices'
    (`jnp.take_along_axis`'s, a batched `jnp.searchsorted`'s): each leading index of its result read from,
    or written into, that index of its operand by that index of its indices (and updates) alone."""
    name, params = equation.primitive.name, equation.params
    if name != "gather" and not name.startswith("scatter"):
        return False
    numbers = params["dimension_numbers"]
    indices, window = ((numbers.start_indices_batching_dims, numbers.offset_dims) if name == "gather" else
                       (numbers.scatter_indices_batching_dims, numbers.update_window_dims))
    return tuple(numbers.operand_batching_dims)[:1] == tuple(indices)[:1] == (0,) and 0 not in window


ALONG = {"all_gather": "all_gather_dimension", "psum_scatter": "scatter_dimension",
         "reduce_scatter": "scatter_dimension", "split": "axis"}
"""The operations that move one axis of their operand's, named by the parameter that states it: the rows
lead the result where that axis is not the leading one (`_rows_out`)."""

KEEPS_LEADING = frozenset({"slice", "dynamic_slice", "dynamic_update_slice", "scatter", "scatter-add",
                           "scatter_add", "scatter_mul", "scatter_min", "scatter_max", "bitcast_convert_type",
                           "new_ref", "freeze", "optimization_barrier"})
"""The operations whose result keeps their first operand's leading axis where it is as long (a slice of
other axes, an update into it, a barrier's same values, a ref made of a value and the value it holds when
frozen, a kernel's writes into it in place keeping its shape): the rows lead it as they lead that
operand."""


def _shaped(aval) -> tuple[int, ...]:
    """The shape of a value `aval` types, a ref's its contents' (`jax.new_ref`); none for any other."""
    held = aval.inner_aval if isinstance(aval, state_types.AbstractRef) else aval
    return tuple(held.shape) if isinstance(held, ShapedArray) else ()


def _leans_on_fill(equation, filled: Sequence[bool], index: int) -> bool:
    """Whether `equation`'s result at `index` leads with the rows only beside a fill of their extent
    (`_rows_out`'s entrywise exemption): its bytes then charged whole at another split (`named_saves`)."""
    if not (_positional(equation) or _batched(equation)):
        return False
    out = _shaped(equation.outvars[index].aval)
    return any(fill and _shaped(var.aval)[:1] == out[:1]
               for var, fill in zip(equation.invars, filled, strict=True))


def _fills(equation, filled: Sequence[bool]) -> bool:
    """Whether `equation` makes a value alike along its leading axis: a broadcast none of its operand's axes
    lead, a count along another axis (`lax.broadcasted_iota`'s, an argsort's indices before it sorts them), a
    product led by such a value's leading axis, or an entrywise operation or a reinterpretation of its bits
    (`bitcast_convert_type`) of such values and scalars alone."""
    if equation.primitive.name == "iota":
        return len(equation.params["shape"]) > 1 and equation.params["dimension"] != 0
    if equation.primitive.name == "dot_general":
        # A product led by a fill's own first axis, free (a bias broadcast as the product of a fill of ones
        # with it) or batching two fills' first axes.
        (contracting, _), (batch, other) = equation.params["dimension_numbers"]
        if batch:
            return tuple(batch)[:1] == tuple(other)[:1] == (0,) and all(filled)
        return 0 not in contracting and bool(_shaped(equation.invars[0].aval)) and filled[0]
    if equation.primitive.name == "broadcast_in_dim":
        # No operand axis maps to its leading axis, or one of size one does.
        mapped = tuple(equation.params["broadcast_dimensions"])
        operand = _shaped(equation.invars[0].aval)
        return bool(_shaped(equation.outvars[0].aval)) and (0 not in mapped or operand[mapped.index(0)] == 1)
    elementwise = programs.entrywise(equation.primitive) or equation.primitive.name == "bitcast_convert_type"
    return elementwise and all(fill or not _shaped(var.aval)
                               for var, fill in zip(equation.invars, filled, strict=True))


def _rows_out(equation, carried: Sequence[int | None], index: int, filled: Sequence[bool] = (),
              tagged: str | None = None) -> int | None:
    """How many elements of its leading axis each of the batch's rows holds in `equation`'s result at `index`,
    where the rows are proven to lead it (its leading axis's outermost factor, so its bytes scale with them),
    else None; `carried` states the same of each operand, None where the rows do not lead it. Proven by the
    operation, never by a result's shape alone (a gather of fixed rows is as long as the rows and stays so at
    a finer split): an operand's element by element (`_positional`: an entrywise operation, one of
    `POSITIONAL` or a sort along another axis, whose every operand not broadcasting its leading axis the rows
    lead), a move of another axis (`ALONG`), a slice, update or barrier keeping the leading axis whole
    (`KEEPS_LEADING`), a scan's carry as it entered, a reshape whose leading axis the rows still divide, its
    operand's rows kept first (a projection's tokens, rows merged outermost with their sequence), a gather's
    indices' leading axis where no slice axis leads its result (an embedding read by the rows' tokens), a
    gather's or scatter's batched along its operands' leading axes alike (`_batched`), a product's left
    operand's first batch or free axis, a transpose's, broadcast's, reduction's, squeeze's, pad's or
    convolution's leading axis left in place, a concatenation or stack along another axis of operands the rows
    all lead, a conditional's result where a branch's leads with them (each branch's result one shape) and a
    loop's carry where it enters and every trip returns it so (`named_saves`), and a kernel's result whose
    leading dimension it states as its operand's leading axis (`outputs.OUTPUT_DIMS`, the launch's own
    statement, or the one its result is `tagged` with, `_launch_statements`)."""
    out, params, name = _shaped(equation.outvars[index].aval), equation.params, equation.primitive.name
    if not out:
        return None
    shapes = [_shaped(var.aval) for var in equation.invars]

    def kept(position: int, *, keeps: bool = True) -> int | None:
        # The operand's, where the result keeps its leading axis as long and the operation keeps it there.
        each = carried[position] if keeps and position < len(carried) else None
        return each if each is not None and shapes[position][:1] == out[:1] else None

    def regrouped(position: int, length: int) -> int | None:
        # A leading axis of `length` the operand's rows still lead, as its outermost factor.
        each = carried[position] if position < len(carried) else None
        rows = None if each is None or not shapes[position] else shapes[position][0] // each
        return None if not rows or length % rows else length // rows

    def pinned(*, ranked: bool) -> int | None:
        # The rows of every operand (of the result's rank, where `ranked`) whose leading axis is the
        # result's, alike, a fill there pinning nothing.
        fills = list(filled) or [False] * len(carried)
        pinning = {each for each, shape, fill in zip(carried, shapes, fills, strict=True)
                   if (len(shape) == len(out) or not ranked) and shape[:1] == out[:1]
                   and not (each is None and fill)}
        return next(iter(pinning)) if len(pinning) == 1 and None not in pinning else None

    if _positional(equation):
        # Every operand of the result's rank whose leading axis is the result's leads with the rows alike: one
        # of size one there broadcasts it (a scale of a row a batch row, `[B, H, 1, 1]`, times its rows'
        # `[B, H, Q, D]`), a scalar pins nothing, nor does a fill alike along its leading axis (`filled`: a
        # bias or a mask broadcast to the rows' shape, which model code makes of their shape), and any other
        # the rows do not lead pins the result's leading extent, which a finer split then leaves as it is.
        return pinned(ranked=True)
    if _batched(equation):
        # Its operand's, its indices' and its updates' alike along the leading axis, whatever their ranks.
        return pinned(ranked=False)
    if name in ALONG or name == "all_to_all":
        moved = ((params["split_axis"], params["concat_axis"]) if name == "all_to_all" else
                 (params[ALONG[name]],))
        return kept(0, keeps=0 not in moved)
    if name in KEEPS_LEADING:
        return kept(index if name == "optimization_barrier" else 0)
    if name == "scan":
        constants, carries = programs.scan_counts(equation)
        return kept(constants + index, keeps=index < carries)
    if name == "reshape":
        # Its operand read in the order its `dimensions` transpose it to first: the rows lead it only where
        # they stay the operand's first axis (row 15853).
        order = params.get("dimensions")
        return regrouped(0, out[0]) if order is None or tuple(order)[:1] == (0,) else None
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
    if name in ("transpose", "broadcast_in_dim", "pad", "concatenate", "stack", "squeeze") or name.startswith(
            ("reduce_", "arg")):
        keeps = (params["permutation"][0] == 0 if name == "transpose" else
                 tuple(params["broadcast_dimensions"])[:1] == (0,) if name == "broadcast_in_dim" else
                 tuple(params["padding_config"][0]) == (0, 0, 0) if name == "pad" else
                 params["dimension"] != 0 and None not in carried if name == "concatenate" else
                 params["axis"] != 0 and None not in carried if name == "stack" else
                 0 not in params.get("axes", params.get("dimensions", ())))
        return kept(0, keeps=keeps)
    # A kernel's launch states its results' dimensions (one entry a result of its call); no other result is
    # read by it, nor any operation of the launch's own beside its call.
    stated = (equation.ctx.xla_metadata or {}).get(OUTPUT_DIMS) or tagged
    dims = json.loads(stated) if stated else []
    leading = dims[index][0] if len(dims) == len(equation.outvars) and dims[index] else None
    return regrouped(leading[0][0], out[0]) if leading and leading[0][1] == 0 else None


def named_saves(jaxpr: jcore.Jaxpr, share: float, ratio: float = 1.0) -> dict[str, tuple[int, int]]:
    """Each checkpoint name `jaxpr` (a step's traced program over its microbatch, where a
    derivative rule's forward makes the residuals it names) marks values by, as a remat policy outside it
    reads them, with the bytes a device holds of every value it names, a scan's value its every step's, and
    the operations its making takes (`_made`), which saving it spares a backward: only a name every value of
    which leads with the batch's rows, as a policy saves every value a name marks, so a split's rows scale
    every byte priced. A value leads with them by provenance, not by its shape: each array of the microbatch
    the step names as it forms it (`MICROBATCH_ROWS`), and each value an operation proven to keep them
    leading makes of one (`_rows_out`), into calls and out of them, a `shard_map`'s body's and a high-level
    operation's expansion's among them; a name any other value carries (a weight's, a state's, a product
    over the rows, fixed rows gathered) is left out, its bytes unproven. A value outside a `shard_map` is the
    batch's, a device holding `share` of it; one inside its body a device's own, held
    whole (the attention rule's residuals, whose launch runs there). Each value is counted once per
    invocation, whatever names it: a body two calls run is two values, and a call's result is the value its
    body returned (a name lifted out of a derivative-marked call, the one value inside it). A tangent is
    named by none (JAX's `name_p` names its primal alone), so the backward adds nothing. The bytes are
    logical shares, a device's buffers' authority its compile's (`dew.training.live_buffers`), at `ratio`
    of the traced rows (a finer split's), a value the rows lead only beside a fill of their extent charged
    whole (`_leans_on_fill`)."""
    return priced_saves(jaxpr, share, ratio)[0]


def priced_saves(jaxpr: jcore.Jaxpr, share: float, ratio: float = 1.0
                 ) -> tuple[dict[str, tuple[int, int]], dict[str, tuple[int, int]]]:
    """`jaxpr`'s names priced as `named_saves` prices them, and the residuals its producers offered as they
    traced it (`dew.nn.residuals.offer`: one they keep only where its rung keeps its name, a gated
    feed-forward's product or an MX product's codes), each priced alike: the residual's rows those of the
    value its producer marked, its width and dtype the offer's, and the operations making that value took,
    so a planner chooses what to keep off the step it traced, lowering no other step (row 19356)."""
    provenance = _Provenance(share, ratio)
    provenance.walk(jaxpr, {var: Value() for var in jaxpr.invars}, 1, local=False)
    return ({named: each for named, each in provenance.found.items() if named not in provenance.unproven},
            {named: each for named, each in provenance.offers.items() if named not in provenance.unproven})


class _Provenance:
    """One reading of a step's program for `named_saves`: which of its values the batch's rows lead and how
    (`rowed`, `filled`, `tainted`), and what each name it prices holds (`found`, `unproven`)."""

    def __init__(self, share: float, ratio: float):
        self.share, self.ratio = share, ratio
        self.found: dict[str, tuple[int, int]] = {}
        # The residuals the step's producers offered (`dew.nn.residuals.offer`), priced as `found`'s names.
        self.offers: dict[str, tuple[int, int]] = {}
        self.unproven: set[str] = set()
        self.seen: set[tuple[Value, bool]] = set()
        self.makers: dict[Value, jcore.JaxprEqn] = {}
        # Each value the rows lead, by the elements of its leading axis a row holds there (`_rows_out`),
        # seeded where the step names its microbatch (`MICROBATCH_ROWS`).
        self.rowed: dict[Value, int] = {}
        # Each value alike along its leading axis, a fill of it the rows do not lead (`_rows_out`).
        self.filled: set[Value] = set()
        # Each value the rows reach, led by them or not: what a coded name's values scale with (`CODED`).
        self.reached: set[Value] = set()
        # Each value the rows lead only as a fill of their extent beside them does (`_rows_out`), its bytes
        # charged whole at another split: a fill's leading extent may be the rows' or a fixed one, alike in a
        # trace.
        self.tainted: set[Value] = set()
        # Each high-level operation's expansion, traced once (`expansion`), each invocation's values fresh.
        self.expansions: dict[int, jcore.Jaxpr | None] = {}

    def expansion(self, equation: jcore.JaxprEqn) -> jcore.Jaxpr | None:
        """The program a high-level operation's `equation` lowers to (`programs.high_expansion`), traced once
        however often a loop's fixed point reads its body again."""
        if id(equation) not in self.expansions:
            self.expansions[id(equation)] = programs.high_expansion(equation)
        return self.expansions[id(equation)]

    def walk(self, body: jcore.Jaxpr, values: dict[jcore.Var, Value], times: int, *, local: bool,
             pricing: bool = True) -> None:
        """Read `body`, its values by their tokens (`values`, one invocation's), run `times` times, inside a
        `shard_map`'s body where `local`, its names priced where `pricing`."""
        tagged = _launch_statements(body)
        for equation in body.eqns:
            name = equation.primitive.name
            called = (None if name in ("scan", "shard_map") or equation.primitive in KEPT_CALLS_EXCLUDE
                      else programs.called(equation))
            if called is None and name == "call_hi_primitive":
                called = self.expansion(equation)
            leaning: frozenset[int] = frozenset()
            if equation.primitive is jcore.primitives.name_p:
                self.named(equation, values, times, local=local, pricing=pricing)
            elif equation.primitive is offered_p:
                self.named(equation, values, times, local=local, pricing=pricing, offered=True)
            elif name in programs.MOVES or programs.metadata_tag(equation) is not None:
                # A placement or a tag hands each operand on as it is, each result its operand's value alone:
                # its rows, fill and taint, none another operand's (row 21101: a step on an explicit mesh
                # constrains every value).
                for var, out in zip(equation.invars, equation.outvars, strict=True):
                    values[out] = _token(values, var)
                continue
            elif name in ("scan", "shard_map") or called is not None:
                leaning = self.entered(equation, called, values, times, local=local, pricing=pricing)
            elif name == "cond":
                self.branched(equation, values, times, local=local)
            elif name == "while":
                self.looped(equation, values, times, local=local)
            self.made(equation, values, leaning, tagged)

    def named(self, equation: jcore.JaxprEqn, values: dict[jcore.Var, Value], times: int, *, local: bool,
              pricing: bool, offered: bool = False) -> None:
        """A name on a value: the microbatch's seeds the rows; any other prices it where the rows lead it, and
        a coded name's (`CODED`) where they reach it, at the rows' scale, or where they do not, whole at every
        split (a matrix's codes). An `offered` residual's (`dew.nn.residuals.offer`) is priced alike, its
        value's bytes at the offer's scale, beside the names (`offers`)."""
        held = _token(values, equation.invars[0])
        values[equation.outvars[0]] = held
        aval, named = equation.invars[0].aval, equation.params["name"]
        coded = named in CODED and held not in self.rowed
        if named == MICROBATCH_ROWS:
            self.rowed[held] = 1
        elif pricing and (not isinstance(aval, ShapedArray) or (held not in self.rowed and not coded)):
            self.unproven.add(named)
        elif pricing and (held, offered) not in self.seen and isinstance(aval, ShapedArray):
            # A value its names price once, and once more where a producer offers a residual beside it.
            self.seen.add((held, offered))
            maker = self.makers.get(held)
            priced = self.offers if offered else self.found
            total = priced.get(named, (0, 0))
            scaled = held in self.reached if coded else held not in self.tainted
            # A device's bytes of it: as an Explicit mesh places it, else its share of the rows'.
            placed = _placed_bytes(aval)
            shared = 1 if local or (coded and not scaled) else self.share
            device = math.prod(aval.shape) * aval.dtype.itemsize * shared if placed is None else placed
            # An offered residual's bytes its value's at the offer's scale (`dew.nn.residuals.offer`).
            held_bytes = int(device * (self.ratio if scaled else 1)
                             * (equation.params["scale"] if offered else 1))
            priced[named] = (total[0] + times * held_bytes,
                             total[1] + times * (0 if maker is None else _made(maker)))

    def entered(self, equation: jcore.JaxprEqn, called: jcore.Jaxpr | None, values: dict[jcore.Var, Value],
                times: int, *, local: bool, pricing: bool) -> frozenset[int]:
        """A scan's body, a `shard_map`'s or a call's (a high-level operation's expansion among them, the
        program it lowers to, `programs.high_expansion`), read as the step's own; the scan's carries its body
        returns led by the rows only beside a fill, which its results then are (`made`)."""
        name = equation.primitive.name
        leaning: set[int] = set()
        bodies = ((equation.params["jaxpr"].jaxpr,) if name == "scan" else
                  (called,) if called is not None else tuple(jcore.jaxprs_in_params(equation.params)))
        for sub in bodies:
            if name == "scan":
                # A scan's arguments are fresh each step, its constants and carries leading with the rows as
                # their operands do.
                given = {var: Value() for var in sub.invars}
                constants, carries = programs.scan_counts(equation)
                held_over = constants + carries
                held = zip(sub.invars[:held_over], equation.invars[:held_over], strict=True)
                for index, (var, operand) in enumerate(held):
                    self.passed(values, operand, given[var], self.rowed.get(_token(values, operand)),
                                invariant=index < constants)
            else:
                # A call's operands are its body's arguments, an expansion's but the literals traced into it.
                operands = (equation.invars if len(sub.invars) == len(equation.invars) else
                            [operand for operand in equation.invars if isinstance(operand, jcore.Var)])
                given = ({} if len(sub.invars) != len(operands) else
                         {var: _token(values, operand)
                          for var, operand in zip(sub.invars, operands, strict=True)})
            self.walk(sub, given, times * (equation.params["length"] if name == "scan" else 1),
                      local=local or name == "shard_map", pricing=pricing)
            if name == "scan":
                carries = programs.scan_counts(equation)[1]
                leaning.update(index for index, out in enumerate(sub.outvars[:carries])
                               if isinstance(out, jcore.Var) and given.get(out) in self.tainted)
            elif len(sub.outvars) == len(equation.outvars):
                # A call's results are the values its body returned.
                returned = zip(equation.outvars, sub.outvars, strict=True)
                values.update({out: given.get(back, Value()) if isinstance(back, jcore.Var) else Value()
                               for out, back in returned})
        return frozenset(leaning)

    def branched(self, equation: jcore.JaxprEqn, values: dict[jcore.Var, Value], times: int, *,
                 local: bool) -> None:
        """A conditional: each branch read for the rows' provenance alone, its names none of the step's (the
        branch taken runs alone); a result leads with the rows where a branch's does, the others' alike or
        unproven, as every branch's result is one shape, which the proven one's rows scale, and is a fill
        where every branch's is (a platform's choice of how to broadcast a bias, `lax.platform_dependent`)."""
        returns, leaning, alike = [], set(), [True] * len(equation.outvars)
        for branch in (each.jaxpr for each in programs.branches(equation)):
            given = {var: _token(values, operand)
                     for var, operand in zip(branch.invars, equation.invars[1:], strict=True)}
            self.walk(branch, given, times, local=local, pricing=False)
            returned = [given.get(out) if isinstance(out, jcore.Var) else None for out in branch.outvars]
            returns.append([None if each is None else self.rowed.get(each) for each in returned])
            leaning.update(index for index, each in enumerate(returned) if each in self.tainted)
            alike = [fill and each in self.filled for fill, each in zip(alike, returned, strict=True)]
        reaches = self.reaches(equation.invars[1:], values)
        for index, out in enumerate(equation.outvars):
            values[out] = made = Value()
            self.makers[made] = equation
            if reaches:
                self.reached.add(made)
            led = {each[index] for each in returns} - {None}
            if len(led) == 1:
                self.rowed[made] = led.pop()
                if index in leaning:
                    self.tainted.add(made)
            elif alike[index]:
                self.filled.add(made)

    def looped(self, equation: jcore.JaxprEqn, values: dict[jcore.Var, Value], times: int, *,
               local: bool) -> None:
        """A while loop: its body read for the rows' provenance alone (its trip count unknown, its names none
        of the step's); a carry leads with the rows where it entered so and every trip returns it so, alike,
        the carries that do not dropped until the rest hold, and only beside a fill where a trip returns it so
        (`tainted`)."""
        body, held = programs.loop_programs(equation)[1].jaxpr, equation.params["body_nconsts"]
        operands = equation.invars[equation.params["cond_nconsts"]:]
        carried = [None if not isinstance(var, jcore.Var) else self.rowed.get(_token(values, var))
                   for var in operands[held:]]
        leaning: set[int] = set()
        while True:
            given = {var: _token(values, operand)
                     for var, operand in zip(body.invars[:held], operands[:held], strict=True)}
            given.update({var: Value() for var in body.invars[held:]})
            for var, operand, led in zip(body.invars[held:], operands[held:], carried, strict=True):
                self.passed(values, operand, given[var], led)
            self.walk(body, given, times, local=local, pricing=False)
            returned = [self.rowed.get(given[out]) if isinstance(out, jcore.Var) and out in given else None
                        for out in body.outvars]
            leaning.update(index for index, out in enumerate(body.outvars)
                           if isinstance(out, jcore.Var) and given.get(out) in self.tainted)
            kept = [led if led == back else None for led, back in zip(carried, returned, strict=True)]
            if kept == carried:
                break
            carried = kept
        reaches = self.reaches(operands, values)
        for index, (out, led) in enumerate(zip(equation.outvars, carried, strict=True)):
            values[out] = made = Value()
            self.makers[made] = equation
            if reaches:
                self.reached.add(made)
            if led is not None:
                self.rowed[made] = led
                if index in leaning:
                    self.tainted.add(made)

    def passed(self, values: dict[jcore.Var, Value], operand: jcore.Var | jcore.Literal, given: Value,
               led: int | None, *, invariant: bool = False) -> None:
        """`operand` handed to a body as `given`, the rows leading it as `led` says (its own provenance, or a
        loop's fixed point's), a fill's taint carried with it, and a fill handed as one where the body reads
        it unchanged every step (`invariant`: a scan's constant, a bias it adds to its carry), never a carry,
        which a step may change (row 15901)."""
        if led is not None:
            self.rowed[given] = led
        held = values.get(operand) if isinstance(operand, jcore.Var) else None
        if held in self.reached or held in self.rowed:
            self.reached.add(given)
        if held in self.tainted:
            self.tainted.add(given)
        if invariant and held in self.filled:
            self.filled.add(given)

    def reaches(self, operands: Sequence, values: dict[jcore.Var, Value]) -> bool:
        """Whether the rows reach any of `operands` (`reached`), led by them or not."""
        return any(isinstance(var, jcore.Var) and (values.get(var) in self.reached
                                                   or values.get(var) in self.rowed) for var in operands)

    def made(self, equation: jcore.JaxprEqn, values: dict[jcore.Var, Value],
             leaning: frozenset[int], tagged: Mapping[jcore.Var, str]) -> None:
        """Each result of `equation` not yet read (`branched`, `looped`, a call's), led by the rows as the
        operation, or what its result is `tagged` with, proves (`_rows_out`), only beside a fill where its
        operation leans on one or its body returned it so (`leaning`, a scan's carries), a fill where it is
        one (`_fills`)."""
        operands = [self.rowed.get(values[var]) if isinstance(var, jcore.Var) and var in values else None
                    for var in equation.invars]
        fills = [isinstance(var, jcore.Var) and values.get(var) in self.filled for var in equation.invars]
        # A result of a value the rows lead only beside a fill (`tainted`), or of one beside such a fill.
        leans = any(isinstance(var, jcore.Var) and values.get(var) in self.tainted for var in equation.invars)
        reaches = self.reaches(equation.invars, values)
        for index, out in enumerate(equation.outvars):
            if out in values:
                # A call's result its body made, which a tag on it states anew (an exchange's, whose
                # collective in its body states nothing of the rows, `expert_exchange.LANDED`).
                if (stated := tagged.get(out)) is not None and values[out] not in self.rowed and any(
                        each is not None for each in operands) and (
                        led := _rows_out(equation, operands, index, fills, stated)) is not None:
                    self.rowed[values[out]] = led
                continue
            values[out] = made = Value()
            self.makers[made] = equation
            if reaches:
                self.reached.add(made)
            if any(each is not None for each in operands) and (
                    led := _rows_out(equation, operands, index, fills, tagged.get(out))) is not None:
                self.rowed[made] = led
                if leans or index in leaning or _leans_on_fill(equation, fills, index):
                    self.tainted.add(made)
            elif _fills(equation, fills):
                self.filled.add(made)
        if leans:
            # Control flow's results (a loop's, a conditional's, a scan's) of a tainted operand, alike.
            self.tainted.update(values[out] for out in equation.outvars if values.get(out) in self.rowed)


def _token(values: dict[jcore.Var, Value], var: jcore.Var | jcore.Literal) -> Value:
    """`var`'s value in one invocation (`values`), a fresh one where nothing outside it made it."""
    return values.setdefault(var, Value()) if isinstance(var, jcore.Var) else Value()


def saved(modules: Sequence[nn.Module]) -> frozenset[str] | None:
    """The names `modules`' remat keeps, on the device or offloaded to the host, where each that remats keeps
    what its lists say alone (`RematPolicy.listed`), None where none does or one keeps by another rule (a
    recompute list, a spanned run's reverse keeping more). A name a rung offloads is kept already, so a fit's
    walk offers it no second place (`FitSearch.kept`): a policy saves a name or offloads it, not both."""
    policies = [module.remat for module in modules
                if isinstance(module, Rematted) and module.remat is not None]
    if not policies or not all(isinstance(each, RematPolicy) and each.listed for each in policies):
        return None
    return frozenset(name for each in policies for name in (*each.save, *each.offload))


def saving(modules: Sequence[nn.Module], names: Sequence[str]) -> tuple[nn.Module, ...]:
    """`modules` with each save-list remat keeping `names` too, every other field of its policy as it was."""
    def kept(module: nn.Module) -> nn.Module:
        if not isinstance(module, Rematted) or not isinstance(module.remat, RematPolicy):
            return module
        return module.clone(remat=dataclasses.replace(module.remat, save=(*module.remat.save, *names)))

    return tuple(kept(module) for module in modules)


def same_rungs(modules: Sequence[nn.Module], start: Sequence[nn.Module]) -> bool:
    """Whether `modules` stand on `start`'s rungs: each module's place as it records it
    (`Recomputing.recompute_record`) the same but for an `auto` loop's passes
    (`decoder_recompute.rung_of`), which a run stating its rung leaves to its search (row 17771); every other
    module the same."""
    def rungs(each: Sequence[nn.Module]) -> list:
        return [rung_of(module.recompute_record()) if isinstance(module, Recomputing) else module
                for module in each]

    return rungs(modules) == rungs(start)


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


def unmade(named: Mapping[str, tuple[int, int]], kept: frozenset[str], offered: Mapping[str, object]
           ) -> tuple[str, ...]:
    """Each name a step's producers offered as they traced it (`priced_saves`' offers: one they make only
    where its rung keeps it, an MX projection's codes or a gated feed-forward's product, and would have made
    there) that its named values (`named_saves`, `named`) hold none of and its save lists keep none of
    (`kept`), which a planner prices off the offer (rows 19320, 19356); a name no producer of the step
    offered is one no trace keeping it would make, so none is asked (row 19329)."""
    return tuple(sorted(name for name in offered if name not in named and name not in kept))


class Offer(NamedTuple):
    """A value a step could keep: its name, the operations its making takes, and the bytes a device of each
    process holds of it."""

    name: str
    work: int
    held: tuple[int, ...]


def chosen(offers: Sequence[Offer], rooms: Sequence[int]) -> list[str]:
    """The names of `offers` whose values fit each process's room of `rooms` together and save the most
    operations: those a remat policy may name alone (`RESIDUALS`), a trace's other names (a layer's own, a
    step's bookkeeping) none of a policy's, and each with bytes to charge (one a split's rows scaled to none
    is no offer, which no room could refuse).

    Rust's planner chooses, and proves that no other choice saves more. It plans memory over time, so each
    process is a moment of its own, short of the roomiest by a buffer nothing can drop, and each value a stack
    across them, which holds no memory at all where it is dropped."""
    saveable = [offer for offer in offers if offer.name in RESIDUALS and any(offer.held)]
    if not saveable:
        return []
    most, processes = max(rooms), len(rooms)
    # Each value by what each process holds of it, with the unit that drops it; then what no unit drops.
    rows = [*((offer.held, place) for place, offer in enumerate(saveable)),
            (tuple(most - room for room in rooms), None)]
    dropped = _rime.remat_plan_schedule(
        [{"storage_group": row * processes + at, "stack_group": unit, "remat_unit": unit, "bytes": held,
          "start": at, "end": at + 1, "recompute_start": at + 1}
         for row, (each, unit) in enumerate(rows) for at, held in enumerate(each)],
        [float(offer.work) for offer in saveable], most)["drop_units"]
    return [offer.name for offer, drop in zip(saveable, dropped, strict=True) if not drop]


@runtime_checkable
class MarksResiduals(Protocol):
    """A model that names the values its layers can mark for their backward (`dew.nn.residuals.Residual`)."""

    def marked_residuals(self) -> frozenset[str]: ...


CODED: frozenset[str] = frozenset({Residual.MX_CODES})
"""The names whose values recode an operand element for element (`dew.nn.residuals`: an MX projection's codes
and their scales), whose bytes scale with the rows where the rows reach the operand, led by them or not (a
projection's rows coded transposed), and are whole at every split where they do not (its matrix's)."""


RECURRENT: frozenset[str] = frozenset({Residual.SCAN, Residual.CONV, Residual.DELTA_IN_PROJ,
                                       Residual.DELTA_OUT_PROJ, *DELTA_RESIDUALS, *MEMORY_RESIDUALS})
"""The values a recurrence's layers name for their backward (`dew.nn.residuals`): its scan, short conv, a
delta rule's projections, decay, inverse and memory, an in-context memory's carry and chunks; recomputed, each
replays its sequential scan or conv, which reads memory far more than it computes (`FitSearch.lighter`)."""


def stated(modules: Sequence[nn.Module]) -> RecomputeStatement | None:
    """What `modules` recompute (`StatesRecompute`), None where none of them states it or two state otherwise:
    their values share one scope (`RUNG_SCOPE`), which tells no module's from another's."""
    said = {module.recompute_statement() for module in modules if isinstance(module, StatesRecompute)}
    return next(iter(said)) if len(said) == 1 else None


def recurrent_drops(modules: Sequence[nn.Module]) -> frozenset[str] | None:
    """The recurrence's values (`RECURRENT`) `modules` mark that their remat recomputes (`stated`), None
    where no one statement says what they recompute."""
    said = stated(modules)
    if said is None:
        return None
    marks: frozenset[str] = frozenset().union(*(module.marked_residuals() for module in modules
                                                if isinstance(module, MarksResiduals)))
    return frozenset(name for name in RECURRENT & marks if said.drops(said.scope, (name,)))
