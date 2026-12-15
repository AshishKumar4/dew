"""An update's entrywise maps over leaves of their own shapes, one launch over them all (`leaf_maps`).

An optimizer's update, written a leaf at a time (`jax.tree.map`), is one entrywise map a leaf: XLA runs each
as launches of its own (an H100 step's 139 in its update). Each map alike over its leaves, the same
equations over arrays of each leaf's shape and scalars, is one `rows.leaves` launch over every leaf, each cut
into chunks, one program a chunk, the map its transform over each leaf's tiles
(`dew.algebra.fusion.fused_program` writes them, beside its product regions)."""

from __future__ import annotations

import collections
import math
from collections.abc import Collection, Hashable, Sequence
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.core import eval_jaxpr
from jax.extend import core as jcore
from jax.sharding import NamedSharding, PartitionSpec

from dew.algebra import forms
from dew.algebra.fusion import Index, Written, is_bits, spread_scalar, stages_bound, window
from dew.nn.kernels import generation
from dew.nn.programs import entrywise, shape_of

LEAF_MAPS_LEAST = 2
"""The fewest maps alike one launch takes over their leaves (`leaf_maps`): each map XLA's own launch, two
the fewest a launch over them all spares one."""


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
    connected through the values they make and read, each entrywise and lowered by Pallas Triton (`lowered`,
    its rules) or a scalar's spread (`fusion.spread_scalar`), of no effect on one mesh over values of 32 bits
    at most of that shape or scalars, making no bits (`fusion.is_bits`); None where it is one equation,
    makes a scalar, reads no array of its shape, or its leaf is one `rows.leaves` refuses. Its key: each
    equation's primitive and its parameters but its shape's and placement's (`terms.parameters_key`), where
    each operand comes from (a value of the map's by its place in it, an input by its place among them, a
    literal by its bits, `terms.held_bits`), its inputs' dtypes and ranks, and which of its values are read
    past it."""
    from dew.algebra import terms
    from dew.nn.kernels.templates import rows

    jaxpr = index.jaxpr
    first = jaxpr.eqns[start]
    shape = shape_of(first.outvars[0]) if first.outvars and forms.is_array(first.outvars[0]) else ()
    # A leaf `rows.leaves` addresses on each device: its shard of whole chunks, or its tail's offsets within
    # 32 bits (it refuses another, its map left XLA's).
    size = _shard_size(first.outvars[0]) if shape else 0
    if not shape or (size % rows.LEAF_CHUNK and size + rows.LEAF_CHUNK > jnp.iinfo(jnp.int32).max):
        return None

    def member(place: int) -> bool:
        # Entrywise, Pallas Triton lowering it (`lowered`, its rules), over values of 32 bits at most.
        equation = jaxpr.eqns[place]
        values = (*equation.invars, *equation.outvars)
        return (place not in claimed and (spread_scalar(equation) or (
                    entrywise(equation.primitive) and equation.primitive in lowered))
                and not equation.effects and forms.of_arrays(equation) and forms.one_mesh(equation)
                and all(shape_of(var) == shape for var in equation.outvars)
                and all(shape_of(var) in (shape, ()) for var in equation.invars)
                and all(forms.aval(var).dtype.itemsize <= 4 for var in values)
                and not any(is_bits(var) for var in values))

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
    made = [var for place in places for var in jaxpr.eqns[place].outvars]
    numbered = {var: at for at, var in enumerate(made)}
    read = list(dict.fromkeys(atom for place in places for atom in jaxpr.eqns[place].invars
                              if isinstance(atom, jcore.Var) and atom not in numbered))
    inputs = (*(var for var in read if shape_of(var)), *(var for var in read if not shape_of(var)))
    outputs = tuple(var for var in made if var in index.escaping
                    or any(reader not in found for reader in index.readers.get(var, ())))
    if len(places) < 2 or not outputs or not any(shape_of(var) for var in inputs):
        return None
    position = {var: at for at, var in enumerate(inputs)}

    def source(atom) -> Hashable:
        # A literal by its bits (`program.structure_of`'s key of one), a value by where it comes from.
        if isinstance(atom, jcore.Literal):
            dtype, value = terms.held_bits(atom.val)
            return dtype, value.shape, value.tobytes(), terms.parameter_key(atom.aval)
        return ("made", numbered[atom]) if atom in numbered else ("input", position[atom])

    # Each equation's parameters but its shape's and placement's, which each leaf's map states its own of.
    key = (tuple((terms.parameters_key(jaxpr.eqns[place].primitive, {
                      name: value for name, value in jaxpr.eqns[place].params.items()
                      if name not in ("shape", "sharding")}),
                  tuple(map(source, jaxpr.eqns[place].invars))) for place in places),
           tuple((bool(shape_of(var)), str(forms.aval(var).dtype)) for var in inputs),
           tuple(numbered[var] for var in outputs))
    return _LeafMap(places, inputs, outputs, key)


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
    if any((spec := forms.aval(var).sharding.spec).reduced or spec.unreduced for var in values):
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
    shape = forms.aval(arrays[0]).shape
    for size, entry in zip(shape, spec, strict=False):
        names = () if entry is None else entry if isinstance(entry, tuple) else (entry,)
        if size % math.prod(mesh.shape[name] for name in names):
            return None
    return spec


def _stated_spec(index: Index, var: jcore.Var, mesh) -> PartitionSpec | None:
    """The placement `var`'s type states (on an explicit axis, or replicated on a mesh the partitioner
    places none of), else the constraint making it states (a replicated one's too); None where neither
    does, or one leaves a dimension to the partitioner (`UNCONSTRAINED`)."""
    spec = forms.aval(var).sharding.spec
    if mesh.auto_axes and not any(isinstance(entry, str | tuple) for entry in spec):
        place = index.producer.get(var)
        equation = None if place is None else index.jaxpr.eqns[place]
        if equation is None or equation.primitive.name != "sharding_constraint" or not isinstance(
                sharding := equation.params["sharding"], NamedSharding):
            return None
        spec = sharding.spec
    if not all(entry is None or isinstance(entry, str | tuple) for entry in spec):
        return None
    entries = list(spec)
    while entries and entries[-1] is None:
        entries.pop()
    return PartitionSpec(*entries)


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
        # `group_scalars`, `_word`); one every leaf reads alike, in its own dtype.
        own = [place for place, var in enumerate(maps[0].scalars)
               if any(leaf.scalars[place] != var for leaf in maps)]
        aliases = _aliases(index, maps, at)
        if not _held_alike(index, maps, at, aliases):
            continue
        if (placements := _placements(index, maps)) is not None:
            written.append(_leaves_written(index, maps, tuple(own), at, aliases, placements))
    return written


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
    return Written(places, inputs, outputs, at, call, key)
