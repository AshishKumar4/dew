"""An update's entrywise maps over leaves of their own shapes, one launch over them all (`leaf_maps`).

An optimizer's update, written a leaf at a time (`jax.tree.map`), is one entrywise map a leaf: XLA runs each
as launches of its own (an H100 step's 139 in its update). Each map alike over its leaves, the same
equations over arrays of each leaf's shape and scalars, is one `rows.leaves` launch over every leaf, each cut
into chunks, one program a chunk, the map its transform over each leaf's tiles
(`dew.algebra.fusion.fused_program` writes them, beside its product regions)."""

from __future__ import annotations

import collections
import itertools
import math
from collections.abc import Callable, Collection, Hashable, Sequence
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.core import eval_jaxpr
from jax.extend import core as jcore
from jax.sharding import NamedSharding, PartitionSpec

from dew.algebra import forms
from dew.algebra.fusion import Index, Written, is_bits, plain_call, spread_scalar, stages_bound, window
from dew.nn.kernels import generation
from dew.nn.programs import entrywise, shape_of

LEAF_MAPS_LEAST = 2
"""The fewest maps alike one launch takes over their leaves (`leaf_maps`): each map XLA's own launch, two
the fewest a launch over them all spares one."""

LAUNCH_PARAMETER_BYTES = 32764
"""The bytes of parameters one CUDA kernel takes (CUDA 12.1 on, every GPU Dew targets; past them ptxas
refuses it, 'uses too much parameter space'). A launch over leaves (`rows.leaves`) takes each leaf's arrays
and outputs as a pointer each, so a step's update of thousands of leaves (a 40-layer MoE's under expert and
data parallelism) runs as as many launches as its pointers need (`_launches`)."""

POINTER_BYTES = 8
"""The bytes of a pointer among a kernel's parameters."""

TRITON_POINTERS = 2
"""The pointers Triton passes every kernel beside its operands (its global and profile scratch)."""


class _LeafMap(NamedTuple):
    """An entrywise map over one leaf (`_leaf_map`): its equations' places, the values it reads from outside
    it (`inputs`: its leaf's arrays, then its scalars, each kind in its first read's order) and those read
    past it (`outputs`), and its structure, alike for each leaf an update of many reads (`key`)."""

    places: tuple[int, ...]
    inputs: tuple[jcore.Var, ...]
    outputs: tuple[jcore.Var, ...]
    key: Hashable

    @property
    def arrays(self) -> tuple[jcore.Var, ...]:
        return tuple(var for var in self.inputs if shape_of(var))

    @property
    def scalars(self) -> tuple[jcore.Var, ...]:
        return tuple(var for var in self.inputs if not shape_of(var))


def _leaf_map(index: Index, start: int, claimed: set[int], lowered: Collection) -> _LeafMap | None:
    """The entrywise map holding the equation at `start` (`leaf_maps`): the equations of its value's shape
    connected through the values they make and read, each a member (`_member`); None where it is one
    equation, makes a scalar, reads no array of its shape, reads or makes an array of bits from or for
    outside it (a launch reads and writes no bool, `fusion.is_bits`), reads an array an optimization barrier
    holds (its operand's buffer, where the barrier pins it: XLA's fusions read each leaf's as the barrier
    leaves it, where one launch holds every leaf's at once, a step updating in its backward guarding the
    state its barrier holds with 15% more temporaries; a scalar flag through one is no leaf's state), or its
    leaf is one `rows.leaves` refuses. Its key:
    its structure but its shape and placement (`_alike`), its inputs' dtypes and ranks."""
    from dew.nn.kernels.templates import rows

    jaxpr = index.jaxpr
    first = jaxpr.eqns[start]
    shape = shape_of(first.outvars[0]) if first.outvars and forms.is_array(first.outvars[0]) else ()
    # A leaf `rows.leaves` addresses on each device: its shard of whole chunks, or its tail's offsets within
    # 32 bits (it refuses another, its map left XLA's).
    size = _shard_size(first.outvars[0]) if shape else 0
    if not shape or (size % rows.LEAF_CHUNK and size + rows.LEAF_CHUNK > jnp.iinfo(jnp.int32).max):
        return None

    def producer(var: jcore.Var) -> jcore.JaxprEqn | None:
        return None if (made := index.producer.get(var)) is None else jaxpr.eqns[made]

    def member(place: int) -> bool:
        return place not in claimed and _member(jaxpr.eqns[place], shape, lowered, producer)

    if not member(start):
        return None
    found, frontier = {start}, [start]
    while frontier:
        equation = jaxpr.eqns[frontier.pop()]
        near = [index.producer.get(var) for var in equation.invars if isinstance(var, jcore.Var)]
        near += [reader for var in equation.outvars for reader in index.readers.get(var, ())]
        for other in near:
            if other is not None and other not in found and member(other):
                found.add(other)
                frontier.append(other)
    places = tuple(sorted(found))
    equations = [jaxpr.eqns[place] for place in places]
    made = {var for equation in equations for var in equation.outvars}
    read = list(dict.fromkeys(atom for equation in equations for atom in equation.invars
                              if isinstance(atom, jcore.Var) and atom not in made))
    inputs = (*(var for var in read if shape_of(var)), *(var for var in read if not shape_of(var)))
    outputs = tuple(var for equation in equations for var in equation.outvars if var in index.escaping
                    or any(reader not in found for reader in index.readers.get(var, ())))
    if (len(places) < 2 or not outputs or not any(shape_of(var) for var in inputs)
            or any(is_bits(var) for var in (*inputs, *outputs) if shape_of(var))
            or any(_barred(var, producer) for var in inputs if shape_of(var))):
        return None
    key = (_alike(equations, inputs, outputs),
           tuple((bool(shape_of(var)), str(forms.aval(var).dtype)) for var in inputs))
    return _LeafMap(places, inputs, outputs, key)


def _barred(var: jcore.Var, producer: Callable[[jcore.Var], jcore.JaxprEqn | None]) -> bool:
    """Whether `var` comes from an optimization barrier (`jax.lax.optimization_barrier`), or from an inlined
    call (`programs.called`, including `marked_call_p` such as `copies.compute_read`'s transpose) whose
    matching output traces back through widening/reshape to a barrier, without barring unrelated outputs."""
    from dew.nn import programs

    equation = producer(var)
    if equation is None:
        return False
    if equation.primitive is jax.lax.optimization_barrier_p:
        return True
    if (body := programs.called(equation)) is None:
        return False
    within = {out: inner for inner in body.eqns for out in inner.outvars}
    target = body.outvars[equation.outvars.index(var)]
    seen: set[jcore.Var] = set()
    while isinstance(target, jcore.Var) and target not in seen:
        seen.add(target)
        inner = within.get(target)
        if inner is None:
            return False
        if inner.primitive is jax.lax.optimization_barrier_p:
            return True
        if programs.called(inner) is not None:
            return _barred(target, within.get)
        if inner.primitive in (jax.lax.convert_element_type_p, jax.lax.reshape_p):
            target = inner.invars[0]
        else:
            return False
    return False


def _member(equation: jcore.JaxprEqn, shape: tuple[int, ...], lowered: Collection,
            producer: Callable[[jcore.Var], jcore.JaxprEqn | None]) -> bool:
    """Whether `equation` is a member of a leaf's map over values of `shape` (`_leaf_map`): of no effect on
    one mesh over values of 32 bits at most of that shape or scalars, a bool among them a flag (a scalar,
    or its spread, `producer` making each value), entrywise and lowered by Pallas Triton (`lowered`, its
    rules), a scalar's spread (`fusion.spread_scalar`), or a call placed as its caller is of such equations
    alone (`fusion.plain_call`: `jnp.where`'s, a step keeping its update only where it was finite), which a
    leaf's tiles run opened (`fusion.stages_bound`)."""
    values = (*equation.invars, *equation.outvars)
    if not (not equation.effects and forms.of_arrays(equation) and forms.one_mesh(equation)
            and all(shape_of(var) == shape for var in equation.outvars)
            and all(shape_of(var) in (shape, ()) for var in equation.invars)
            and all(forms.aval(var).dtype.itemsize <= 4 for var in values)
            and all(not is_bits(var) or _flag(var, equation, producer) for var in values)):
        return False
    if spread_scalar(equation) or (entrywise(equation.primitive) and equation.primitive in lowered):
        return True
    if (body := plain_call(equation)) is None:
        return False
    within = {var: inner for inner in body.eqns for var in inner.outvars}
    return all(_member(inner, shape, lowered, within.get) for inner in body.eqns)


def _flag(var: jcore.Var | jcore.Literal, equation: jcore.JaxprEqn,
          producer: Callable[[jcore.Var], jcore.JaxprEqn | None]) -> bool:
    """Whether a bool `equation` reads or makes is a flag: a scalar, or a scalar's spread over a leaf's tiles
    (`fusion.spread_scalar`), its making or its reading, never a mask of a leaf's own entries."""
    made = equation if var in equation.outvars else producer(var) if isinstance(var, jcore.Var) else None
    return not shape_of(var) or (made is not None and spread_scalar(made))


def _alike(equations: Sequence[jcore.JaxprEqn], inputs: Sequence[jcore.Var],
           outputs: Sequence[jcore.Var | jcore.Literal]) -> tuple:
    """`equations`' structure from `inputs` into `outputs` but its shape and placement, which each leaf's
    map states its own of, alike for each leaf an update of many reads: each equation's primitive and its
    parameters but its shape's and placement's (`terms.parameters_key`), a call's its body's so
    (`fusion.plain_call`), and where each operand and output comes from (a value of theirs by its place among
    them, an input by its place, a literal by its bits, `terms.held_bits`)."""
    from dew.algebra import terms

    numbered = {var: at for at, var in enumerate(var for equation in equations for var in equation.outvars)}
    position = {var: at for at, var in enumerate(inputs)}

    def source(atom) -> Hashable:
        # A literal by its bits (`program.structure_of`'s key of one), a value by where it comes from.
        if isinstance(atom, jcore.Literal):
            dtype, value = terms.held_bits(atom.val)
            return dtype, value.shape, value.tobytes(), terms.parameter_key(atom.aval)
        return ("made", numbered[atom]) if atom in numbered else ("input", position[atom])

    def stated(equation: jcore.JaxprEqn) -> Hashable:
        if (body := plain_call(equation)) is not None:
            return equation.primitive, _alike(body.eqns, body.invars, body.outvars)
        return terms.parameters_key(equation.primitive, {
            name: value for name, value in equation.params.items() if name not in ("shape", "sharding")})

    return (tuple((stated(equation), tuple(map(source, equation.invars))) for equation in equations),
            tuple(map(source, outputs)))


def _shard_size(var: jcore.Var) -> int:
    """The elements of `var` each device holds: its type's, split by every mesh axis its placement names
    that a map leaves to the partitioner (a manual one's values are each device's own already)."""
    aval = forms.aval(var)
    mesh = aval.sharding.mesh
    named = [name for entry in aval.sharding.spec.partitions if entry is not None
             for name in (entry if isinstance(entry, tuple) else (entry,)) if name not in mesh.manual_axes]
    return math.prod(aval.shape) // math.prod(mesh.shape[name] for name in named)


def _placements(index: Index, maps: Sequence[_LeafMap]) -> tuple[PartitionSpec, ...] | None:
    """Where a launch over `maps`' leaves reads each device's own values: `()` where it reads them whole
    already (unplaced, or within a body whose every axis of more than one device is manual, a
    `shard_map`'s); else each map's placement (`_placement`), the launch then run on each device's shards
    (`sharding.manual_map`): an FSDP step's update of leaves its axes split. None where a map's placement is
    unknown, or a value is held reduced or unreduced (a gradient's partial sums), a contract no map of its
    values keeps: the maps stay XLA's (a launch with no partitioning rule would have XLA gather them whole,
    `gemm.launched_whole`)."""
    values = [var for leaf in maps for var in (*leaf.inputs, *leaf.outputs)]
    named = forms.meshes(values)
    if not named:
        return ()
    if len(named) != 1:
        return None
    (mesh,) = named
    if any(forms.aval(var).sharding.spec.unreduced for var in values):
        return None
    if all(name in mesh.manual_axes for name in mesh.axis_names if mesh.shape[name] > 1):
        return ()
    placed = [_placement(index, leaf, mesh) for leaf in maps]
    specs = tuple(spec for spec in placed if spec is not None)
    return specs if len(specs) == len(placed) else None


def _placement(index: Index, leaf: _LeafMap, mesh) -> PartitionSpec | None:
    """The one placement of `leaf`'s arrays, each of its shape: the spec their types state where an
    explicit axis splits them, else the spec a placement constraint gives one of them (a step's gradient
    placed as its parameter, `transaction.placed_as`: its parameter and moments placed so beside it), each
    dimension it splits whole shards; None where its arrays state none, or two."""
    arrays = (*leaf.arrays, *leaf.outputs)
    found = {spec for var in arrays if (spec := _stated_spec(index, var, mesh)) is not None}
    if len(found) != 1:
        return None
    (spec,) = found
    from dew.nn.sharding import spec_partitions

    shape = forms.aval(arrays[0]).shape
    for size, entry in zip(shape, spec_partitions(spec), strict=False):
        names = () if entry is None else entry if isinstance(entry, tuple) else (entry,)
        if size % math.prod(mesh.shape[name] for name in names):
            return None
    return spec


def _stated_spec(index: Index, var: jcore.Var, mesh) -> PartitionSpec | None:
    """The placement `var`'s type states (on an explicit axis, or replicated on a mesh the partitioner
    places none of), else the constraint making it states (a replicated one's too), preserving `reduced`
    metadata; None where neither does, where a value carries `unreduced` partial sums, or where one leaves a
    dimension to the partitioner (`UNCONSTRAINED`)."""
    from dew.nn.sharding import spec_partitions, with_partitions

    spec = forms.aval(var).sharding.spec
    if spec.unreduced:
        return None
    parts = spec_partitions(spec)
    if mesh.auto_axes and not any(isinstance(entry, str | tuple) for entry in parts):
        place = index.producer.get(var)
        equation = None if place is None else index.jaxpr.eqns[place]
        if equation is None or equation.primitive.name != "sharding_constraint" or not isinstance(
                sharding := equation.params["sharding"], NamedSharding):
            return None
        if sharding.spec.unreduced:
            return None
        parts = spec_partitions(sharding.spec)
        spec = spec.update(reduced=spec.reduced | sharding.spec.reduced)
    if not all(entry is None or isinstance(entry, str | tuple) for entry in parts):
        return None
    entries = list(parts)
    while entries and entries[-1] is None:
        entries.pop()
    return with_partitions(spec, tuple(entries))


def _word(value: jax.Array) -> jax.Array:
    """A scalar a leaf reads its own of as the fp32 word `rows.leaves` carries its `group_scalars` in, its
    bits kept whatever its dtype (a map's values hold 32 bits at most, `_leaf_map`): `_unworded` restores
    it."""
    held = value.astype(jnp.uint8) if value.dtype == jnp.bool_ else value
    bits = jax.lax.bitcast_convert_type(held, jnp.dtype(f"uint{8 * held.dtype.itemsize}"))
    return jax.lax.bitcast_convert_type(bits.astype(jnp.uint32), jnp.float32)


def _unworded(word: jax.Array, dtype) -> jax.Array:
    """`_word`'s fp32 word as the scalar of `dtype` it carries, bit for bit."""
    dtype = jnp.dtype(dtype)
    held = jnp.dtype(jnp.uint8) if dtype == jnp.bool_ else dtype
    bits = jax.lax.bitcast_convert_type(word, jnp.uint32).astype(jnp.dtype(f"uint{8 * held.itemsize}"))
    value = jax.lax.bitcast_convert_type(bits, held)
    return value.astype(jnp.bool_) if dtype == jnp.bool_ else value


def leaf_maps(index: Index, claimed: set[int]) -> list[Written]:
    """The entrywise maps of `index`'s body alike over leaves of their own shapes (`_leaf_map`'s keys: an
    optimizer's update of each parameter, a step's per-leaf casts), at least `LEAF_MAPS_LEAST` of a key, as
    one launch over all their leaves (`rows.leaves`: each leaf cut into chunks, one program a chunk, the map
    its transform over each leaf's tiles, a scalar every leaf reads alike one the launch reads once, one
    each reads its own a leaf's scalar), where each device maps its own shards (`_placements`); written
    before the first of their outputs is read, a map whose inputs are made past that left to XLA; and held
    no wider than XLA's per-leaf fusions hold them (`_held_alike`), else the key's maps left to XLA. No
    equation another region holds (`claimed`) is a map's. A Pallas Triton launch (`fusion.fused_program`
    asks `generation.triton_runs`)."""
    from dew.nn.kernels import launches

    jaxpr, seen, lowered = index.jaxpr, set(claimed), launches.triton_rules()
    keyed: dict[Hashable, list[_LeafMap]] = collections.defaultdict(list)
    for place in range(len(jaxpr.eqns)):
        if place not in seen and (found := _leaf_map(index, place, seen, lowered)) is not None:
            seen.update(found.places)
            keyed[found.key].append(found)
    written = []
    for maps in keyed.values():
        at = min((reader for leaf in maps for var in leaf.outputs for reader in index.readers.get(var, ())
                  if reader not in leaf.places), default=len(jaxpr.eqns))
        maps = [leaf for leaf in maps if all(index.producer.get(var, -1) < at for var in leaf.inputs)]
        if len(maps) < LEAF_MAPS_LEAST:
            continue
        # A scalar each leaf reads its own of rides beside its leaf as an fp32 word (`rows.leaves`'s
        # `group_scalars`, `_word`), as a flag does (a bool, which no launch reads whole, `fusion.is_bits`);
        # one every leaf reads alike, in its own dtype.
        own = [place for place, var in enumerate(maps[0].scalars)
               if is_bits(var) or any(leaf.scalars[place] != var for leaf in maps)]
        aliases = _aliases(index, maps, at)
        if not _held_alike(index, maps, at, aliases):
            continue
        if (placements := _placements(index, maps)) is not None:
            written += [_leaves_written(index, maps[each], tuple(own), at, aliases, placements[each])
                        for each in _launches(maps, len(own))]
    return written


def _launches(maps: Sequence[_LeafMap], own: int) -> list[slice]:
    """`maps` as the fewest launches of near-equal leaves whose parameters `LAUNCH_PARAMETER_BYTES` holds: a
    launch's pointers its table of starts, its leaves' `own` scalars' words (one array, where any), each
    scalar every leaf reads alike (`call_scalars`), Triton's own (`TRITON_POINTERS`), then each leaf's arrays
    and outputs."""
    template = maps[0]
    fixed = 1 + (own > 0) + len(template.scalars) - own + TRITON_POINTERS
    leaf = len(template.arrays) + len(template.outputs)
    most = max(1, (LAUNCH_PARAMETER_BYTES // POINTER_BYTES - fixed) // leaf)
    # The fewest launches, the leaves spread over them as evenly as they go (the first `more` one more).
    launches = -(-len(maps) // most)
    size, more = divmod(len(maps), launches)
    starts = itertools.accumulate((size + (launch < more) for launch in range(launches)), initial=0)
    return [slice(start, stop) for start, stop in itertools.pairwise(starts)]


def _aliases(index: Index, maps: Sequence[_LeafMap], at: int) -> tuple[tuple[int, int], ...]:
    """Each output of `maps`' launch written in place of an array of its leaf's dtype that every map reads
    last, none past the launch's place `at` (`rows.leaves`' `aliases`, positions among a leaf's arrays and
    outputs): an update's new parameter and moments over its old ones, as XLA's per-leaf fusions write
    them, so the launch over every leaf holds no second copy of the state it updates, which would lift a
    step's peak to its update. An array another of `maps` reads too is no map's last (its reads move into the
    launch, which would copy it for each). Each array and each output at most once."""
    template, pairs, taken = maps[0], [], set()
    batched = {place for leaf in maps for place in leaf.places}
    for output, made in enumerate(template.outputs):
        dtype = forms.aval(made).dtype
        for operand, var in enumerate(template.arrays):
            if operand not in taken and forms.aval(var).dtype == dtype and all(
                    leaf.arrays[operand] not in index.escaping
                    and all(reader in leaf.places or (reader < at and reader not in batched)
                            for reader in index.readers.get(leaf.arrays[operand], ()))
                    for leaf in maps):
                pairs.append((operand, output))
                taken.add(operand)
                break
    return tuple(pairs)


def _held_alike(index: Index, maps: Sequence[_LeafMap], at: int,
                aliases: tuple[tuple[int, int], ...]) -> bool:
    """Whether `maps`' one launch at `at` holds no more at once than XLA's per-leaf fusions: each output
    written in place of an array its leaf reads last (`aliases`), one buffer either way; or the launch at the
    program's end (no output read, each one returned) with every array it does not write over returned too,
    each buffer it holds one the program holds to its end. Otherwise the launch, which frees none of its
    inputs until it ends, holds each output it writes apart beside its leaf's arrays, every leaf's at once,
    where XLA's fusions free each leaf's in turn: a step's update writing its moments apart for a guard
    reading old and new, or a cast of each gradient (a 4-layer MLP's step held 72 MB more live)."""
    if len(aliases) == len(maps[0].outputs):
        return True
    written_over = {operand for operand, _ in aliases}
    return at == len(index.jaxpr.eqns) and all(
        var in index.escaping for leaf in maps for operand, var in enumerate(leaf.arrays)
        if operand not in written_over)


def _leaves_written(index: Index, maps: Sequence[_LeafMap], own: tuple[int, ...], at: int,
                    aliases: tuple[tuple[int, int], ...], placements: tuple[PartitionSpec, ...]) -> Written:
    """`maps` (`leaf_maps`'s, one key's) as one written call over their leaves' arrays and scalars:
    `rows.leaves` over each map's arrays, its transform the first map's equations bound over a leaf's tiles
    (`fusion.stages_bound`), the scalars at `own` each leaf's (`group_scalars`), the others every leaf's
    alike (`call_scalars`), each device's own values: on each device's shards of them where `placements`
    places each map (`_placements`), every value an operand of the map (`sharding.manual_map`), the
    scalars whole on every device. Its derivatives at every order are the maps' as written
    (`derivatives.bind`): a transformation past the pass (`program.rewritten` under `jax.grad`)
    differentiates them, never the launch, which has no transpose."""
    from dew.nn.derivative_kinds import KernelGlue
    from dew.nn.derivatives import Realization, Statement, bind
    from dew.nn.kernels.templates import rows
    from dew.nn.sharding import manual_map

    jaxpr, template = index.jaxpr, maps[0]
    equations = [jaxpr.eqns[place] for place in template.places]
    shared = tuple(place for place in range(len(template.scalars)) if place not in own)
    order = (*template.arrays, *(template.scalars[place] for place in (*own, *shared)))
    dtypes = tuple(forms.aval(var).dtype for var in template.outputs)
    specs = placements or (None,) * len(maps)

    def slot(var: jcore.Var, spec: PartitionSpec | None) -> tuple:
        # An operand a value at the placement its map reads it at, a scalar whole on every device: an array
        # two maps place two ways is an operand at each (the partitioner moving it to the second).
        return var, spec if spec is None or shape_of(var) else PartitionSpec()

    slots = tuple(dict.fromkeys(slot(var, spec) for leaf, spec in zip(maps, specs, strict=True)
                                for var in leaf.inputs))
    position = {each: number for number, each in enumerate(slots)}
    inputs = tuple(var for var, _ in slots)
    outputs = tuple(var for leaf in maps for var in leaf.outputs)

    # Each leaf's own scalars read as fp32 words (`group_scalars`), each restored to its dtype bit for bit.
    worded = tuple(forms.aval(template.scalars[place]).dtype for place in own)
    arrays = len(template.arrays)

    def transform(*tiles):
        given = (*tiles[:arrays], *(_unworded(word, dtype) for word, dtype in zip(
            tiles[arrays:arrays + len(own)], worded, strict=True)), *tiles[arrays + len(own):])
        values = stages_bound(equations, dict(zip(order, given, strict=True)), tiles[0].shape)
        return tuple(values[var] for var in template.outputs)

    def launch(*given):
        def read(var, spec):
            return given[position[slot(var, spec)]]

        # Interpreted where the call is placed off a GPU: a CPU's check of an assumed one.
        made, _ = rows.leaves(
            [tuple(read(var, spec) for var in leaf.arrays) for leaf, spec in zip(maps, specs, strict=True)],
            transform, dtypes=dtypes, name="leaf_maps", interpret=generation.placed_platform() != "gpu",
            aliases=aliases, group_scalars=jnp.stack([
                jnp.stack([_word(read(leaf.scalars[place], spec)) for place in own])
                for leaf, spec in zip(maps, specs, strict=True)]) if own else None,
            call_scalars=tuple(read(template.scalars[place], specs[0]) for place in shared))
        return tuple(out for outs in made for out in outs)

    if placements:
        launch = manual_map(launch, tuple(spec for _, spec in slots),
                            tuple(spec for leaf, spec in zip(maps, placements, strict=True)
                                  for _ in leaf.outputs))
    places = tuple(sorted(place for leaf in maps for place in leaf.places))
    unique = tuple(dict.fromkeys(inputs))
    first = tuple(inputs.index(var) for var in unique)
    as_written = window(jaxpr, unique, places, outputs)

    def meaning(*given):
        return tuple(eval_jaxpr(as_written, (), *(given[number] for number in first)))

    call = bind(Statement("test_a_leaf_maps_launch_holds_every_order", meaning=meaning),
                Realization(launch, kind=KernelGlue()))
    # Its placements and in-place outputs its identity's too: each read from outside the maps (constraints
    # no type states, readers past them), which the maps' own structure holds none of.
    key = ("leaves", index.structure(inputs, places, outputs), placements, aliases)
    aliased = tuple(dict.fromkeys(leaf.arrays[operand] for leaf in maps for operand, _ in aliases))
    return Written(places, inputs, outputs, at, call, key, aliased=aliased)
