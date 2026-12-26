"""A commit's host-resident fields brought to the device a chunk at a time (row 3526).

A layout that keeps the optimizer state or the EMA in pinned host memory (`Layout.host`) has its step read
them only as it commits, past its gradient (`Transaction.past`). Fetched whole there, the device held all of
it at once beside the parameters and the gradient: in the measured case, fetching all the host-resident
moments at once exceeded the device's memory where the same step with its moments on the device fit (row
3526). `staged` runs the rest of the step over the fields a chunk at a time instead: a chunk is the leaves
that operations of the step read together (`chunks`), each fetched once the chunk before it is computed and
the one before that is back in host memory, so the device holds about two chunks of the fields beside what
the step holds anyway. Its program is the step's own, each operation bound once in an order its data allows,
with optimization barriers between the chunks: the same arithmetic in another schedule.
"""

from __future__ import annotations

import dataclasses
import functools
import math
from collections.abc import Callable, Sequence

import jax
import jax.extend.core as jcore
from jax.core import ShapedArray

from dew.distributed.placement import placed_shapes
from dew.nn import programs
from dew.nn.programs import called, computed, inlined


def flattened(program: jcore.Jaxpr, operands: Sequence, consts: Sequence = ()) -> tuple[list, list]:
    """`program`'s equations over `operands`, each call that runs its program on its operands
    (`dew.nn.programs.called`) and places nothing replaced by that program's (`inlined`, fresh values
    for each), and its results: an optax helper's `jit` over a whole tree reads each leaf apart from the rest
    within it. Opened as every flattening is (`dew.nn.programs.flattened`), by the calls `_purely_run`
    opens."""
    equations, returned = inlined(program, operands, consts)
    flat, _, _ = programs.flattened(program.replace(eqns=equations, outvars=returned), _purely_run)
    return list(flat.eqns), list(flat.outvars)


def _purely_run(equation: jcore.JaxprEqn) -> tuple | None:
    """`flattened`'s opening: a call that places nothing (no sharding among its `in_shardings` or
    `out_shardings`) by the program it runs on its operands (`called`: a `jit`'s, a checkpoint's, a custom
    derivative's primal, a marked span's), its program's constants its own, and a Rime composite
    (`programs.is_rime_composite`) by its decomposition: what a stage reads is an update's value, never its
    derivative, so a stack's call (a launch's custom derivative or composite batched over its layers,
    `jax.vmap`) reads row by row as its layer's does."""
    if programs.is_rime_composite(equation):
        closed = equation.params["call_jaxpr"]
        return closed, tuple(closed.consts), list(equation.invars), None
    if equation.primitive is jax.lax.cond_p:
        index, *operands = equation.invars
        if isinstance(index, jcore.Literal) and not isinstance(index.val, jax.Array):
            branch = programs.branches(equation)[int(index.val)]
            return branch, tuple(branch.consts), operands, None
    body = called(equation)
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
    Pack independent groups up to the largest group one device must hold anyway. A scalar field
    is fetched once before the groups run."""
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
    # Pair the longest writes with the longest reads. A bias between two large matrices
    # would otherwise leave both transfers almost entirely exposed.
    weighted = ((sum(sizes[index] for index in group), sorted(group)) for group in set(together.values()))
    groups = sorted(weighted, reverse=True)
    budget = groups[0][0] if groups else 0
    cut: list[list[int]] = []
    filled = 0
    for weight, group in groups:
        if not cut or filled + weight > budget:
            cut.append([])
            filled = 0
        cut[-1].extend(group)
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
    sizes = [math.prod(placement.shard_shape(field.shape)) * field.dtype.itemsize
             for field, placement in zip(fields, resting_shardings, strict=True)]
    inputs = dict(zip(program.invars[len(fields):], operands, strict=True))
    inputs.update({var: jax.device_put(fields[i], onto_device[i])
                   for i, var in enumerate(variables) if not fields[i].ndim})
    schedule = functools.partial(_scheduled, inputs, variables, fields, sizes, resting_shardings,
                                 onto_device, after)
    # MultiSteps can decide whether to run its optimizer before reading any host array.
    # Open this outer choice once. Local choices inside a branch stay in its schedule,
    # so independent predicates never multiply the continuation.
    arrays = set(variables) - inputs.keys()
    first = next((i for i, eq in enumerate(equations)
                  if any(computed(value) and value in arrays for value in eq.invars)), None)
    if (first is not None and (choice := equations[first]).primitive is jax.lax.cond_p
            and computed(choice.invars[0]) and choice.invars[0] not in arrays
            and len({v for v in choice.invars if computed(v) and v in arrays}) > 1):
        _run(equations[:first], inputs)
        index = choice.invars[0]

        def select(number):
            selected = choice.replace(invars=[jcore.Literal(number, index.aval), *choice.invars[1:]])
            body = program.replace(eqns=[selected, *equations[first + 1:]], outvars=returned)
            flat, _, _ = programs.flattened(body, _purely_run)
            return schedule(flat.eqns, flat.outvars)

        paths = tuple(functools.partial(select, i) for i in range(len(programs.branches(choice))))
        stored, others = jax.lax.switch(inputs[index], paths)
    else:
        stored, others = schedule(equations, returned)
    return structure.unflatten(stored), jax.tree.unflatten(jax.tree.structure(others_shape), others)


def _read(value, values):
    return value.val if isinstance(value, jcore.Literal) else values[value]


def _run(equations, values):
    for equation in equations:
        args = [_read(value, values) for value in equation.invars]
        values.update(zip(equation.outvars, programs.bound(equation, args), strict=True))


def _scheduled(inputs, variables, fields, sizes, resting_shardings, onto_device, after, equations, returned):
    """Evaluate a candidate in chunk order with one environment for this branch alone."""
    values = inputs.copy()

    cut, taking, reads = chunks(equations, variables, sizes)
    chunk_of = {index: number for number, members in enumerate(cut) for index in members}
    position = {variable: index for index, variable in enumerate(variables)}

    def phase(read: frozenset[int]) -> int:
        # An equation runs once the last chunk it reads is on the device (a scalar of each, `chunks`).
        return max(chunk_of[index] for index in read) if read else -1

    made = {value: phase(taken) for value, taken in reads.items()}

    def made_in(value) -> int:
        return made.get(value, -1) if computed(value) else -1

    phases: dict[int, list[jcore.JaxprEqn]] = {}
    finished: dict[int, dict[jcore.Var, None]] = {}
    for equation, taken in zip(equations, taking, strict=True):
        number = phase(taken)
        phases.setdefault(number, []).append(equation)
        # A skip can return the old host fields unchanged. Its only device work may be the
        # scalar summaries the final verdict reads. Complete these before fetching another
        # chunk, or all the reads can stay live until the final reduction.
        for value in equation.invars:
            if 0 <= (source := made_in(value)) < number:
                finished.setdefault(source, {})[value] = None

    kept, others = returned[:len(fields)], returned[len(fields):]
    # A kept leaf that is a field's own leaf as it rests stays where it rests, never fetched.
    stored = [fields[position[value]] if computed(value) and value in position else None for value in kept]

    writes: dict[int, list[int]] = {}
    for index, value in enumerate(kept):
        if stored[index] is None:
            writes.setdefault(made_in(value), []).append(index)
    for value in returned:
        if computed(value) and value not in position:
            finished.setdefault(made_in(value), {})[value] = None

    def store(number: int) -> list:
        indices = writes.get(number, [])
        moved = jax.device_put([_read(kept[index], values) for index in indices],
                               [resting_shardings[index] for index in indices])
        for index, leaf in zip(indices, moved, strict=True):
            stored[index] = leaf
        return moved

    _run(phases.get(-1, ()), values)
    store(-1)
    previous, writing = after, []
    for number, members in enumerate(cut):
        _, arriving = jax.lax.optimization_barrier((previous, [fields[index] for index in members]))
        fetched = jax.device_put(arriving, [onto_device[index] for index in members])
        # Fetch alongside the preceding write, then reuse that write's slot for this update's
        # outputs. Running the update before the slot is free would hold three sets of moments.
        if writing:
            _, fetched = jax.lax.optimization_barrier((writing, fetched))
        values.update(zip((variables[index] for index in members), fetched, strict=True))
        _run(phases.get(number, ()), values)
        previous = [_read(value, values) for value in finished.get(number, ())] or fetched
        writing = store(number)
    return stored, [_read(value, values) for value in others]
