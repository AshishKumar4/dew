"""A commit's host-resident fields brought to the device a chunk at a time (row 3526).

A layout that keeps the optimizer state or the EMA in pinned host memory (`Layout.host`) has its step read
them only as it commits, past its gradient (`Transaction.past`). Fetched whole there, the device held all of
it at once beside the parameters and the gradient: in the measured case, fetching all the host-resident
moments at once exceeded the device's memory where the same step with its moments on the device fit (row
3526). `staged` runs the rest of the step over the fields a chunk at a time instead: a chunk is the leaves
that operations of the step read together (`chunks`), each fetched once the chunk before it is computed and
the one before that is back in host memory, so the device holds about two chunks of the fields beside what
the step holds anyway. Its program is the step's own, each operation bound once in an order its data allows,
with optimization barriers between the chunks: the same arithmetic in another schedule. A chunk of stacked
leaves (a scanned decoder's layers, `[L, ...]`), whose operations each read and make every leaf at the same
index along that leading axis (`layered`), is brought in a layer at a time within it, by a loop over its
layers (`staged`'s `by_layer`): one leaf holds every layer's moments, so a chunk of leaves alone held all of
them.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Sequence

import jax
import jax.extend.core as jcore
from jax.core import ShapedArray

from dew.distributed.placement import placed_shapes
from dew.nn import host_memory, programs
from dew.nn.programs import computed, inlined, purely_called

CHUNKS = 16
"""The most chunks the fields' bytes are cut into where no group of leaves read together is larger
(`chunks`): each chunk's fetch and store wait on the chunks before them, so a field of many small leaves
cut one leaf a chunk would pay that wait thousands of times for no device memory that matters."""


def flattened(program: jcore.Jaxpr, operands: Sequence, consts: Sequence = ()) -> tuple[list, list]:
    """`program`'s equations over `operands`, each call that does nothing but run its program
    (`dew.nn.programs.purely_called`) and places nothing replaced by that program's (`inlined`, fresh values
    for each), and its results: an optax helper's `jit` over a whole tree reads each leaf apart from the rest
    within it. Opened as every flattening is (`dew.nn.programs.flattened`), by the calls `_purely_run`
    opens."""
    equations, returned = inlined(program, operands, consts)
    flat, _, _ = programs.flattened(program.replace(eqns=equations, outvars=returned), _purely_run)
    return list(flat.eqns), list(flat.outvars)


def _purely_run(equation: jcore.JaxprEqn) -> tuple | None:
    """`flattened`'s opening: a call that does nothing but run its program (`purely_called`) and places
    nothing (no sharding among its `in_shardings` or `out_shardings`), its program's constants its own."""
    body = purely_called(equation)
    placing = any(isinstance(sharding, jax.sharding.Sharding) for key in ("in_shardings", "out_shardings")
                  for sharding in equation.params.get(key, ()))
    return None if body is None or placing else (body, tuple(body.consts), list(equation.invars), None)


def elements(value: jcore.Var) -> int:
    """The elements `value` holds: an array's, a word for any other."""
    return math.prod(value.aval.shape) if isinstance(value.aval, ShapedArray) else 1


def chunks(equations: Sequence[jcore.JaxprEqn], fields: Sequence[jcore.Var], sizes: Sequence[int]
           ) -> tuple[list[list[int]], list[frozenset[int]], dict[jcore.Var, frozenset[int]]]:
    """The chunks `fields` (a program's variables, the leaves of its host-resident fields, `sizes` their
    bytes) come to the device in for `equations`, each a list of their indices; which of them each
    equation reads; and which each value the equations make reads. Leaves an operation reads together,
    through every operation between, share a chunk: an elementwise update reads one parameter's moments
    alone, a norm over the whole state reads every leaf into each update, and an operation with an effect
    keeps its place among all of them. A summary of the leaves joins no chunks: a scalar made of them, or
    what an operation makes of summaries and other scalars in no more elements than the distinct scalars
    they are made of (a sampled step's norms of its update, summed across leaves and stacked into one
    vector: `dew.training.inspection`; a state's finite flags stacked, a literal among them,
    `dew.training.transaction.unfinite_state`), so a summary is a few words however it is rearranged, never a
    scalar spread back over a leaf's shape. Each is made in its chunk and held until the last chunk it
    reads is made (`staged`'s phases).
    Groups of leaves are packed in the fields' order up to the larger of the largest group and a
    `CHUNKS`th of the fields' bytes. A scalar field is no chunk's: it comes to the device first."""
    grouped = {index for index, field in enumerate(fields)
               if isinstance(field.aval, ShapedArray) and field.aval.shape}
    # Each leaf's group: the leaves some operation read together with it, through every one between.
    together = {index: frozenset({index}) for index in grouped}
    reads: dict[jcore.Var, frozenset[int]] = {fields[index]: frozenset({index}) for index in grouped}
    # Each summary's words: the distinct scalars it is made of.
    summaries: dict[jcore.Var, frozenset] = {}
    taking = []
    for at, equation in enumerate(equations):
        read = frozenset(grouped) if equation.effects else frozenset().union(
            *(reads.get(value, frozenset()) for value in equation.invars if computed(value)))
        # Summaries of the leaves combine without holding any leaf: their chunks stay apart.
        derived = [value for value in equation.invars if computed(value) and reads.get(value)]
        # A literal operand is a word of its own where it stands (a leaf of no floats, whose finiteness is
        # stated True beside the other leaves' flags: `transaction.unfinite_state`).
        words = frozenset().union(
            *(summaries.get(value, frozenset()) for value in derived),
            (value for value in equation.invars if computed(value) and not reads.get(value)
             and elements(value) == 1),
            ((at, place) for place, value in enumerate(equation.invars) if not computed(value)))
        summarized = (bool(derived) and not equation.effects and all(value in summaries for value in derived)
                      and sum(map(elements, equation.outvars)) <= len(words))
        if len(read) > 1 and not summarized:
            joined = frozenset().union(*(together[index] for index in read))
            together.update(dict.fromkeys(joined, joined))
        if read:
            reads.update(dict.fromkeys(equation.outvars, read))
            summaries.update({value: words if summarized else frozenset({value}) for value in equation.outvars
                              if summarized or elements(value) == 1})
        taking.append(read)
    groups = sorted(set(together.values()), key=min)
    budget = max([*(sum(sizes[index] for index in group) for group in groups),
                  math.ceil(sum(sizes) / CHUNKS)])
    cut: list[list[int]] = []
    filled = 0
    for group in groups:
        weight = sum(sizes[index] for index in group)
        if not cut or filled + weight > budget:
            cut.append([])
            filled = 0
        cut[-1].extend(sorted(group))
        filled += weight
    return cut, taking, reads


def in_device(tree) -> bool:
    """Whether every leaf of `tree` is in device memory."""
    return all(jax.typeof(leaf).memory_space == jax.memory.Space.Device for leaf in jax.tree.leaves(tree))


def on_device(placement):
    """`placement`, a tree of shardings, each in device memory: where a host-resident leaf a step or an
    evaluation reads is brought (`fetched`, `staged`)."""
    return jax.tree.map(lambda sharding: sharding.with_memory_kind("device"), placement)


def fetched(tree, placement):
    """`tree`, host-resident leaves placed by `placement`, brought to the device whole (`on_device`): every
    fetch of a layout's host fields (`fetched_state`, `Transaction.fetched`). A tree of shapes, a state
    a run compiled ahead holds (`dew.training.ahead`), is its shapes placed there."""
    if all(isinstance(leaf, jax.ShapeDtypeStruct) for leaf in jax.tree.leaves(tree)):
        return placed_shapes(tree, on_device(placement))
    return jax.device_put(tree, on_device(placement))


def fetched_state(state, shardings, fields=None, *, layout):
    """`state` with the layout's host-resident fields, or those of them among `fields`, brought to the device
    (`fetched`), where a step or an evaluation reads them; as it is where the host holds the variables
    themselves (a CPU-owned run), whose every read stays there."""
    if "variables" in layout.host:
        return state
    return dataclasses.replace(state, **{field: fetched(getattr(state, field), getattr(shardings, field))
                                         for field in layout.host if fields is None or field in fields})


def layered(equations: Sequence[jcore.JaxprEqn], fields: Sequence[jcore.Var]) -> int | None:
    """The layers a chunk's `equations` can read its `fields` in one at a time, None where they cannot: every
    field, and every value they read or make that is no scalar, is stacked along a leading axis of one
    length, more than one, and each operation reads and makes each layer of it alone (`programs.entrywise`,
    or a scalar broadcast over the stack's shape), with no effect. A reduction over a leaf (a norm of its
    moments) reads every layer at once, and a stack of one is a leaf."""
    shaped = [value.aval for value in fields if isinstance(value.aval, ShapedArray) and value.aval.shape]
    if len(shaped) != len(fields):
        return None
    stacked = {aval.shape[0] for aval in shaped}
    if len(stacked) != 1 or min(stacked) < 2:
        return None
    (layers,) = stacked

    def of_layers(value) -> bool:
        aval = value.aval
        return not isinstance(aval, ShapedArray) or not aval.shape or aval.shape[0] == layers

    for equation in equations:
        operand = equation.invars[0].aval
        spread = (equation.primitive is jax.lax.broadcast_in_dim_p and isinstance(operand, ShapedArray)
                  and not operand.shape)
        if (equation.effects or not (spread or programs.entrywise(equation.primitive))
                or not all(map(of_layers, (*equation.invars, *equation.outvars)))
                or not all(isinstance(value.aval, ShapedArray) and value.aval.shape
                           for value in equation.outvars)):
            return None
    return layers


def _layer_params(equation: jcore.JaxprEqn) -> dict:
    """`equation`'s parameters over one layer of what it reads and makes (`layered`): a scalar broadcast to a
    layer's shape, its spec without the layers' axis; an entrywise operation's as they are."""
    if equation.primitive is not jax.lax.broadcast_in_dim_p:
        return dict(equation.params)
    sharding = equation.params.get("sharding")
    return {**equation.params, "shape": tuple(equation.params["shape"][1:]),
            "sharding": None if sharding is None else jax.sharding.NamedSharding(
                sharding.mesh, jax.sharding.PartitionSpec(*tuple(sharding.spec)[1:]))}


def _layer_step(own: Sequence[jcore.JaxprEqn], fetched: dict, outside: Sequence[jcore.Var], read: Callable,
                hosted: Sequence[jcore.Var], stacked: Sequence[jcore.Var], layers: int) -> Callable:
    """A layer's step of a chunk `staged` runs a layer at a time (its `by_layer`): the layer `at` of each
    field `fetched` (`host_memory.fetched_at`) and of each value from `outside` the chunk that is no scalar,
    the chunk's operations `own` bound over it, each `hosted` value's layer written into its bank `held` in
    host memory (`host_memory.stored_at`), and each `stacked` value's layer returned for the device."""
    def layer(held, at):
        bound = {value: host_memory.fetched_at(field, at) for value, field in fetched.items()}
        for value in outside:
            whole = read(value)
            bound[value] = (jax.lax.dynamic_index_in_dim(whole, at, keepdims=False) if whole.shape
                            else whole)
        for equation in own:
            operands = [value.val if isinstance(value, jcore.Literal) else bound[value]
                        for value in equation.invars]
            taken = programs.bound(equation, operands, _layer_params(equation))
            bound.update(zip(equation.outvars, taken, strict=True))
        # Each write taken where the layer is one of the stack's, which always holds: a write a loop takes
        # unconditionally refuses its bank as a host parameter (`host_memory.stored_at`).
        held = [host_memory.stored_at(bank, bound[value], at, kept=at < layers)
                for bank, value in zip(held, hosted, strict=True)]
        return held, [bound[value] for value in stacked]

    return layer


def staged(fn: Callable, resting, shardings, arguments: tuple, after) -> tuple:
    """`fn(resting, *arguments)`, which returns `(kept, others)`, `kept` the new values of the fields
    `resting` (leaves in pinned host memory, placed by `shardings` there) and `others` the rest, with
    `resting` brought to the device a chunk at a time (`chunks`), the first once `after` (the gradient) is
    ready, and `kept` returned in host memory, each chunk of it stored as soon as it is made."""
    fields, structure = jax.tree.flatten(resting)
    resting_shardings = structure.flatten_up_to(shardings)
    onto_device = on_device(resting_shardings)
    operands, given = jax.tree.flatten(arguments)

    def whole(fetched, operands):
        kept, others = fn(structure.unflatten(fetched), *given.unflatten(operands))
        return structure.flatten_up_to(kept), others

    shapes = [jax.ShapeDtypeStruct(field.shape, field.dtype, sharding=sharding,
                                   weak_type=jax.typeof(field).weak_type)
              for field, sharding in zip(fields, onto_device, strict=True)]
    traced, (_, others_shape) = jax.make_jaxpr(whole, return_shape=True)(shapes, operands)
    program = traced.jaxpr
    equations, returned = flattened(program, program.invars, traced.consts)
    variables = program.invars[:len(fields)]
    cut, taking, reads = chunks(equations, variables, [math.prod(field.shape) * field.dtype.itemsize
                                                       for field in fields])
    chunk_of = {index: number for number, members in enumerate(cut) for index in members}
    position = {variable: index for index, variable in enumerate(variables)}

    def phase(read: frozenset[int]) -> int:
        # An equation runs once the last chunk it reads is on the device (a scalar of each, `chunks`).
        return max(chunk_of[index] for index in read) if read else -1

    def made_in(value) -> int:
        return phase(reads.get(value, frozenset())) if computed(value) else -1

    phases: dict[int, list[jcore.JaxprEqn]] = {}
    for equation, taken in zip(equations, taking, strict=True):
        phases.setdefault(phase(taken), []).append(equation)
    values = dict(zip(program.invars[len(fields):], operands, strict=True))
    values.update({variable: jax.device_put(fields[index], onto_device[index])
                   for index, variable in enumerate(variables) if index not in chunk_of})

    def read(value):
        return value.val if isinstance(value, jcore.Literal) else values[value]

    def run(number: int) -> None:
        for equation in phases.get(number, []):
            values.update(zip(equation.outvars, programs.bound(equation, list(map(read, equation.invars))),
                              strict=True))

    kept, others = returned[:len(fields)], returned[len(fields):]
    # A kept leaf that is a field's own leaf as it rests stays where it rests, never fetched.
    stored = [fields[position[value]] if computed(value) and value in position else None for value in kept]

    def store(number: int) -> list:
        for index, value in enumerate(kept):
            if stored[index] is None and made_in(value) == number:
                stored[index] = jax.device_put(read(value), resting_shardings[index])
        return [stored[index] for index, value in enumerate(kept)
                if made_in(value) == number and not (computed(value) and value in position)]

    # The phases that read each value an operation makes (`by_layer`'s values leaving its chunk).
    read_later = {value: {number for number, phased in phases.items() for reader in phased
                          if value in reader.invars}
                  for equation in equations for value in equation.outvars}

    def by_layer(number: int, members: list[int], arriving: list) -> bool:
        """Run chunk `number`'s operations a layer at a time where they read its stacked fields one layer at a
        time (`layered`): each layer of its fields fetched (`host_memory.fetched_at`), its operations bound
        over that layer of all they read, and of what leaves the chunk, a kept field's layer written into the
        field where it rests (`host_memory.stored_at`, the one form a loop writing a host bank compiles to)
        and the rest stacked on the device; False, running nothing, where they do not."""
        own = phases.get(number, [])
        layers = layered(own, [variables[index] for index in members])
        made_here = [value for equation in own for value in equation.outvars]
        outputs = {value for value in returned if computed(value)}
        leaving = [value for value in made_here if read_later[value] - {number} or value in outputs]
        banks = {value: index for index, value in enumerate(kept) if computed(value) and value in leaving
                 and stored[index] is None and not read_later[value] - {number}}
        keeping = {value for value in kept if computed(value)}
        if layers is None or any(value in keeping and value not in banks for value in leaving):
            return False
        hosted = [value for value in leaving if value in banks]
        stacked = [value for value in leaving if value not in banks]
        fetched = {variables[index]: field for index, field in zip(members, arriving, strict=True)}
        outside = list(dict.fromkeys(value for equation in own for value in equation.invars
                                     if computed(value) and value not in fetched and value not in made_here))
        resting = dict(zip(members, arriving, strict=True))
        into = [resting.get(banks[value], fields[banks[value]]) for value in hosted]
        step = _layer_step(own, fetched, outside, read, hosted, stacked, layers)
        banked, made = jax.lax.scan(step, into, jax.numpy.arange(layers))
        values.update(zip(stacked, made, strict=True))
        for value, bank in zip(hosted, banked, strict=True):
            stored[banks[value]] = values[value] = bank
        return True

    run(-1)
    store(-1)
    previous, before = after, []
    for number, members in enumerate(cut):
        _, _, arriving = jax.lax.optimization_barrier((previous, before,
                                                       [fields[index] for index in members]))
        if not by_layer(number, members, arriving):
            values.update({variables[index]: jax.device_put(field, onto_device[index])
                           for index, field in zip(members, arriving, strict=True)})
            run(number)
        made = [read(value) for value in returned
                if computed(value) and value not in position and made_in(value) == number]
        before, previous = store(number), made or arriving
    return structure.unflatten(stored), jax.tree.unflatten(jax.tree.structure(others_shape),
                                                          [read(value) for value in others])
