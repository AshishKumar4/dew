"""Companion CPU topology and concrete local-shard transport.

The companion replaces devices, not logical axes: every coordinate and every
global shard index is the accelerator mesh's. Cross-backend transfer happens
outside jit/AD using addressable shards, because JAX refuses general global
cross-host device_put between different device sets (dispatch.py:488-516).
"""
from __future__ import annotations

import dataclasses
import functools
from collections import defaultdict
from collections.abc import Callable, Mapping
from typing import Protocol, runtime_checkable

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental.layout import Format
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P, Sharding, make_single_device_sharding
from jax.tree_util import KeyPath

from dew.batch import FROZEN, PathFilter, Variables, freeze
from dew.distributed.pages import evict
from dew.distributed.placement import Layout, Placement
from dew.nn.kernels.options import program
from dew.nn.programs import on_host


def companion_mesh(accelerator: Mesh, devices=None) -> Mesh:
    """Replace each accelerator coordinate by its process-local CPU partner (`_companion`): admitted once a
    process for an `accelerator` mesh over its own CPUs, its probe a collective every process runs, and the
    same mesh after (row 10794: a streamed start probed it three to four times, pricing and placing)."""
    return _admitted(accelerator) if devices is None else _companion(accelerator, devices)


@functools.cache
def _admitted(accelerator: Mesh) -> Mesh:
    """The companion of `accelerator` over this process's CPUs, admitted once (`companion_mesh`)."""
    return _companion(accelerator, None)


def _companion(accelerator: Mesh, devices) -> Mesh:
    """Replace each accelerator coordinate by its process-local CPU partner.

    CPU cardinality is launch-time JAX configuration, never changed here.
    Pairing by device-id rank within each process survives arbitrary mesh
    ordering; a process's CPUs beyond its accelerator devices, and processes
    the mesh leaves out, stay out of the companion. A process with fewer
    CPUs than accelerator devices is refused before any model state is
    allocated.
    """
    try:
        cpus = jax.devices("cpu") if devices is None else devices
    except RuntimeError as error:
        raise ValueError(
            "Layout.host containing params requires a CPU transaction backend; "
            "launch with JAX_PLATFORMS=cuda,cpu (or your accelerator,cpu) before "
            "initializing JAX, then restart this process") from error
    sources, targets = defaultdict(list), defaultdict(list)
    for device in accelerator.devices.flat:
        sources[device.process_index].append(device)
    for device in cpus:
        if device.platform != "cpu":
            raise ValueError("the companion mesh must contain CPU devices")
        targets[device.process_index].append(device)
    partners = {}
    for process, held in sources.items():
        local = targets[process]
        if len(local) < len(held):
            raise ValueError(
                f"process {process} has {len(held)} accelerator devices and {len(local)} CPU devices; "
                f"set JAX_NUM_CPU_DEVICES={len(held)} or "
                f"--xla_force_host_platform_device_count={len(held)} in the existing xla_flags "
                "before any JAX initialization, and restart; no backend configuration was changed")
        chosen = sorted(local, key=lambda d: d.id)[:len(held)]
        partners.update(zip(sorted(held, key=lambda d: d.id), chosen, strict=True))
    devices = np.asarray([partners[d] for d in accelerator.devices.flat], dtype=object)
    mesh = Mesh(devices.reshape(accelerator.devices.shape), accelerator.axis_names,
                axis_types=accelerator.axis_types)
    # Opening a CPU client alone does not prove its distributed collectives
    # are available. Exercise one scalar per device before allocating state.
    placement = NamedSharding(mesh, P(tuple(mesh.axis_names)))
    probe = jax.make_array_from_callback(
        (mesh.size,), placement, lambda _: np.ones((1,), np.int32))
    try:
        # Run now, whatever the caller traces (a trainer's state mesh first read inside its start's trace,
        # row 9693: the probe's sum was a tracer, and `int` refused it).
        with on_host():
            total = program(jnp.sum)(probe)
        if int(total) != mesh.size:
            raise ValueError("the companion CPU collective did not include every device")
    except RuntimeError as error:
        raise ValueError(
            "CPU transaction execution requires distributed CPU collectives; configure "
            "JAX_CPU_COLLECTIVES_IMPLEMENTATION=gloo (or MPI) before backend initialization") from error
    return mesh


type Leaf = jax.Array | np.ndarray | np.generic | HostSource
"""A leaf of a variables tree as it is placed: an array on the devices or on the host, or a host
source a placement reads one device shard at a time (`HostSource`)."""


def placed_leaves(tree: Variables, place: Callable[[KeyPath, Leaf], Leaf], *, in_place: bool,
                  rebuilt: Callable[[Leaf, Leaf], None] | None = None) -> Variables:
    """`tree` with each leaf replaced by what `place(path, leaf)` returns, `path` the leaf's key path
    as `jax.tree_util.tree_flatten_with_path` names it, one leaf at a time: a leaf placed lands
    (`block_until_ready`) before the next is read. A node JAX flattens that is not a mapping (a
    list, a quantized array's buffers) is rebuilt over its placed leaves once they have all landed,
    and `rebuilt(node, placed)` hears of it then.

    With `in_place` the tree is the caller's to give up: each plain dict it reaches through mappings
    alone is written in place, so every holder of one sees the placed leaves, any other mapping (a
    FrozenDict) is rebuilt as a dict over the same children, and a memory-mapped host leaf's pages are
    let go once its copy has landed (`evict`), so a tree of dicts is held twice one leaf at a time at
    most; the dicts below another node are rebuilt with it. Without it every node is rebuilt and no
    page is let go: the caller's tree, its host arrays included, stays as it was beside the placed one."""
    def landed(path: KeyPath, leaf: Leaf) -> Leaf:
        placed = place(path, leaf)
        if placed is not leaf:
            jax.block_until_ready(placed)
            if in_place and isinstance(leaf, np.ndarray):
                evict(leaf)
        return placed

    def mapping(node: Mapping, path: KeyPath) -> dict:
        held = node if in_place and type(node) is dict else dict(node)
        for name in list(held):
            held[name] = walk(held[name], (*path, jax.tree_util.DictKey(name)))
        return held

    def walk(node: Mapping | Leaf, path: KeyPath) -> dict | Leaf:
        if isinstance(node, Mapping):
            return mapping(node, path)
        leaves, structure = jax.tree_util.tree_flatten_with_path(node)
        if jax.tree_util.treedef_is_leaf(structure):
            return landed(path, node)
        placed = structure.unflatten([landed((*path, *keys), leaf) for keys, leaf in leaves])
        if rebuilt is not None:
            rebuilt(node, placed)
        return placed

    return mapping(tree, ())


def stream(tree: Variables, placement, held: Variables | None = None, *,
           cast: Callable[[KeyPath, Leaf], Leaf] | None = None) -> Variables:
    """Move a variables tree into `placement`, one leaf at a time (`placed_leaves`, in place), each leaf
    as `cast(path, leaf)` makes it where given, just before it is placed, so a memory-mapped tree is read
    and cast a leaf at a time, never whole.

    Each leaf is placed and written back into its parent dict before the
    next is read, so a tree of dicts is held twice one leaf at a time at most;
    a node of another kind (a quantized array) is rebuilt once its leaves are
    all placed.

    `held` is the tree the sources came from, the one an objective keeps and
    hands the trainer as data. A dict node of it that holds a placed source
    is updated to the placed array as it lands, and one that holds a node of
    another kind to the node rebuilt over its placed leaves, so the objective
    and the state share one copy instead of two.

    The dicts of `tree` reached through mappings alone are updated in place, so
    the caller's other references to them see the placed arrays too; any other
    mapping (a FrozenDict) is rebuilt as a dict over the same children, and the
    dicts below a node of another kind are rebuilt with it. Each leaf goes to
    the target at its key path in `placement` (`target`): a quantized array's
    buffers to the shardings `placement` holds in their places, or all to one
    target that `placement` gives the node whole.
    """
    holders: dict[int, list[tuple[dict, object]]] = {}

    def index(node):
        if not isinstance(node, dict):
            return
        for name, child in node.items():
            if isinstance(child, Mapping):
                index(child)
            else:
                holders.setdefault(id(child), []).append((node, name))

    if held is not None:
        index(held)

    def handed(source: Leaf, placed: Leaf) -> None:
        for holder, key in holders.get(id(source), ()):
            holder[key] = placed

    def landed(path: KeyPath, leaf):
        placed = place_leaf(leaf if cast is None else cast(path, leaf), target(placement, path))
        handed(leaf, placed)
        return placed

    return placed_leaves(tree, landed, in_place=True, rebuilt=handed)


def onto_default_device(tree: Variables, cast: Callable[[KeyPath, Leaf], Leaf] | None = None) -> Variables:
    """`tree`, the caller's to give up, with each host leaf on JAX's default device as a `jnp` array is,
    uncommitted, one leaf at a time, each as `cast(path, leaf)` makes it where given, cast as it is placed
    (`placed_leaves`)."""
    def put(path: KeyPath, leaf: Leaf) -> Leaf:
        if not isinstance(leaf, (np.ndarray, np.generic)):
            # A host source stays one, read in the dtype its cast gives it where it is placed.
            return leaf if cast is None or not isinstance(leaf, HostSource) else cast(path, leaf)
        return jax.device_put(leaf if cast is None else cast(path, leaf))
    return placed_leaves(tree, put, in_place=True)


def as_stored(leaf: Leaf) -> Leaf:
    """`leaf` read in the floating dtype it is kept in where that is narrower than the one it is read in,
    which widening it carries nothing more of (a bfloat16 tensor read in float32); any other leaf as it is:
    one kept wider (a float32 decay a bfloat16 checkpoint keeps so), one kept in float8, which no product
    reads beside a wider operand without its scale (nor JAX promotes), and any array already read."""
    if not isinstance(leaf, HostSource):
        return leaf
    stored = np.dtype(leaf.stored)
    if (stored == leaf.dtype or not jnp.issubdtype(stored, jnp.floating) or stored.itemsize < 2
            or jnp.promote_types(stored, leaf.dtype) != leaf.dtype):
        return leaf
    return leaf.astype(stored)


def frozen_as_stored(variables: Variables, trainable: PathFilter) -> Variables:
    """`variables` split as `dew.batch.freeze` splits them, each frozen leaf a load streams from its
    checkpoint read in the dtype the checkpoint keeps it in where that is narrower (`as_stored`): no update
    reads its master's width, which held a frozen bfloat16 table twice over in float32."""
    split = freeze(variables, trainable)
    return {**split, FROZEN: jax.tree.map(as_stored, split[FROZEN])}


def host_cast(dtypes: Callable[[KeyPath, np.dtype], np.dtype]) -> Callable[[KeyPath, Leaf], Leaf]:
    """The one cast a load gives a leaf as it places it: a host array to the dtype `dtypes` gives its path,
    where that is another, a host source read in it a part at a time (`HostSource.astype`: a table kept in
    float32 placed in bfloat16 never whole on the host in either), any other leaf as it is."""
    def cast(path: KeyPath, leaf: Leaf) -> Leaf:
        if not isinstance(leaf, (np.ndarray, np.generic, HostSource)):
            return leaf
        dtype = dtypes(path, np.dtype(leaf.dtype))
        return leaf if dtype == leaf.dtype else leaf.astype(dtype)
    return cast


@dataclasses.dataclass(frozen=True)
class HostPlacement:
    """Where a load places host weights: over `mesh`, each leaf where `shardings` places the leaf at its
    path, where given (a run's step's placement, resolved at the step's own paths and collections,
    `dew.checkpoints.Checkpoints.placement`, and projected with the part of it a load holds, `projected`),
    else where `layout` places the tree's own leaves by the axes in context or the tree's own; or on JAX's
    default device, uncommitted, where `mesh` is None. Resolved where the load reads its weights, it reads
    nothing but the tree it is handed after: a task places the host weights it holds again by it once its
    run's step is gone."""

    mesh: Mesh | None = None
    layout: Layout | None = None
    shardings: Variables | None = None

    def projected(self, project: Callable[[Variables], Variables]) -> HostPlacement:
        """This placement of the tree `project` makes of the one it was resolved over (a run's model part,
        `Objective.model_tree`; its frozen collection merged into its parameters, `dew.batch.thaw`), each
        leaf kept where it was resolved at its own path: a projection moves a leaf to no other path's
        placement. One that resolves over the tree it is handed (no `shardings`: a release's, whose tree is
        its model's own) resolves over the projected tree as it is, and is itself."""
        if self.shardings is None:
            return self
        return dataclasses.replace(self, shardings=project(self.shardings))

    def place(self, tree: Variables, *, dtypes: Callable[[KeyPath, np.dtype], np.dtype] | None = None,
              in_place: bool = False) -> Variables:
        """`tree` placed, one leaf at a time, each host leaf cast as it is placed to the dtype `dtypes`
        gives its path (`host_cast`), its placement chosen and checked at that dtype before any leaf moves.
        With `in_place` the tree is the caller's to give up (`placed_leaves`, `stream`); without it the
        caller's tree, its host arrays included, stays as it was beside the placed one, a memory-mapped
        leaf's pages let go once its copy lands as either way (`evict`)."""
        cast = None if dtypes is None else host_cast(dtypes)
        if not in_place:
            tree = jax.tree.map(lambda leaf: leaf, tree)
        if self.mesh is None:
            return onto_default_device(tree, cast)
        if self.shardings is not None:
            # Resolved and checked where the step was read (`Checkpoints.placement`), at its own paths.
            return stream(tree, self.shardings, cast=cast)
        layout = Layout() if self.layout is None else self.layout

        def shaped(path: KeyPath, leaf: Leaf) -> Leaf | jax.ShapeDtypeStruct:
            return (jax.ShapeDtypeStruct(leaf.shape, dtypes(path, np.dtype(leaf.dtype)))
                    if dtypes is not None and isinstance(leaf, (np.ndarray, np.generic, HostSource))
                    else leaf)

        shapes = jax.tree_util.tree_map_with_path(shaped, tree)
        shardings = layout.shardings(self.mesh, shapes)
        layout.check(shapes, shardings, self.mesh)
        return stream(tree, shardings, cast=cast)


def target(placement, path: KeyPath) -> Sharding | Format:
    """The target `placement` gives the leaf at `path` (`placed_leaves`' key paths): its mappings read
    by key, any other node it holds by the key entries JAX flattens it to, and a sharding or a layout
    reached before the path ends the target of everything below it."""
    def child(node, key):
        if isinstance(key, jax.tree_util.DictKey) and isinstance(node, Mapping):
            return node[key.key]
        children, _ = jax.tree_util.tree_flatten_with_path(node, is_leaf=lambda held: held is not node)
        return next(held for keys, held in children if keys == (key,))

    for key in path:
        if isinstance(placement, (Sharding, Format)):
            break
        placement = child(placement, key)
    return placement

@runtime_checkable
class HostSource(Protocol):
    """A host leaf a placement reads one device shard at a time.

    `read` returns the values at a global index, in `dtype`; `stored` is the
    dtype it is kept in, which a read in it casts nothing. `place_leaf` reads
    each distinct shard once, puts it on every device holding it and lets it go
    before it reads the next, so the host holds one device shard of the leaf
    at a time. `astype` is the leaf read in another dtype, each part cast as it
    is read, so a cast load holds one shard of it at a time too. `release`
    gives back what the reads left resident.
    """

    @property
    def shape(self) -> tuple[int, ...]: ...

    @property
    def ndim(self) -> int: ...

    @property
    def dtype(self) -> np.dtype: ...

    @property
    def stored(self) -> np.dtype: ...

    def read(self, index: tuple[slice, ...] | None) -> np.ndarray: ...

    def astype(self, dtype: np.dtype) -> HostSource: ...

    def release(self) -> None: ...


@dataclasses.dataclass(frozen=True)
class Held:
    """An array's addressable shards copied to host memory: a `HostSource`
    that `place_leaf` puts back where they were, as often as it is asked, each
    read in `cast` where given (`astype`), the copy kept as it was."""
    shape: tuple[int, ...]
    shards: Mapping[tuple[slice, ...], np.ndarray]
    cast: np.dtype | None = None

    @classmethod
    def of(cls, array: jax.Array) -> Held:
        return cls(array.shape, {shard.index: np.asarray(shard.data) for shard in array.addressable_shards})

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def dtype(self) -> np.dtype:
        return self.cast if self.cast is not None else self.stored

    @property
    def stored(self) -> np.dtype:
        return next(iter(self.shards.values())).dtype

    def read(self, index: tuple[slice, ...] | None) -> np.ndarray:
        shard = self.shards[index or ()]
        return shard if self.cast is None else shard.astype(self.cast)

    def astype(self, dtype: np.dtype) -> Held:
        return dataclasses.replace(self, cast=np.dtype(dtype))

    def release(self) -> None:
        """Keep the copy for the next placement."""


def released(trees) -> None:
    """Delete every buffer of `trees`, which nothing reads again: what a step lets go of before the next is
    planned or built, so the devices hold none of it beside what replaces it. An array already deleted stays
    so (`Array.delete` returns at once)."""
    for leaf in jax.tree.leaves(trees):
        leaf.delete()


def snapshot[T](tree: T) -> Callable[[], T]:
    """Copy `tree`'s arrays, this process's shards of each, to host memory
    (`Held`), a random key as its key data, and return what puts a fresh copy
    back where each was placed (`place_leaf`), its memory kind too: a timing
    that steps a state leaves the run the state it started from, and a run
    restores the best state it held."""
    leaves, structure = jax.tree.flatten(tree)
    keys = [jax.random.key_impl(leaf) if jnp.issubdtype(leaf.dtype, jax.dtypes.prng_key) else None
            for leaf in leaves]
    bits = [leaf if impl is None else jax.random.key_data(leaf)
            for leaf, impl in zip(leaves, keys, strict=True)]
    held = [(Held.of(leaf), leaf.sharding) for leaf in bits]

    def placed(source: Held, sharding, impl):
        leaf = place_leaf(source, sharding)
        return leaf if impl is None else jax.random.wrap_key_data(leaf, impl=impl)

    return lambda: structure.unflatten([placed(*copy, impl) for copy, impl in zip(held, keys, strict=True)])


def put(value: np.ndarray | np.generic, target: Sharding) -> jax.Array:
    """A host array its caller keeps, placed by `target`: by JAX within this process's devices; over several
    processes, each of which holds it, as the shards each cuts for its own devices, where JAX would send
    every process's copy whole to every device to check that they agree."""
    if target.is_fully_addressable:
        return jax.device_put(value, target)
    source = np.asarray(value)
    return jax.make_array_from_callback(source.shape, target, lambda index: source[index])


def place_leaf(value, target: Sharding | Format) -> jax.Array:
    """Move one array into `target`, releasing the source once it lands.

    A host array or a single device's array is cut into shards by each
    process, so a sharded placement lands sharded. An array already on the
    mesh moves as it is. A `HostSource` is read and placed one distinct
    device shard at a time. Memory-mapped
    source pages are given back to the kernel, which is what keeps a large
    checkpoint from being resident twice. A `Format` target, a physical
    layout beside its sharding (a bank's, `dew.inference.banks`), takes the
    whole value at once: a `HostSource` is read whole and released whether
    or not it lands, and any other value is put as it is and kept."""
    if isinstance(target, Format):
        try:
            whole = value.read(None) if isinstance(value, HostSource) else value
            return jax.block_until_ready(jax.device_put(whole, target))
        finally:
            if isinstance(value, HostSource):
                value.release()
    if isinstance(value, jax.Array) and isinstance(target, NamedSharding) and (
            isinstance(value.sharding, NamedSharding) or jnp.issubdtype(value.dtype, jax.dtypes.prng_key)):
        source = value.sharding
        if isinstance(source, NamedSharding) and source.mesh == target.mesh and source.spec != target.spec:
            # Same-mesh resharding changes indices; transfer preserves them between companion devices.
            return jax.block_until_ready(jax.device_put(value, target))
        return transfer(value, target)
    if isinstance(value, HostSource):
        # make_array_from_callback would hold every addressable shard on
        # the host before any transfer. Each distinct shard is read once and
        # put on every device holding it (a replicated leaf's one read for all
        # of them), then let go before the next is read.
        indices = target.addressable_devices_indices_map(value.shape)
        holders = defaultdict(list)
        for device, index in indices.items():
            holders[index].append(device)
        shards = {}
        for index, devices in holders.items():
            read = value.read(index)
            for device in devices:
                shards[device] = jax.block_until_ready(jax.device_put(
                    read, make_single_device_sharding(device, memory_kind=target.memory_kind)))
            del read
        value.release()
        return jax.make_array_from_single_device_arrays(value.shape, target,
                                                        [shards[device] for device in indices])
    source = np.asarray(value)
    landed = jax.make_array_from_callback(source.shape, target, lambda index: source[index])
    jax.block_until_ready(landed)
    evict(source)
    return landed


def transfer[TreeT](tree: TreeT, placement: Placement[TreeT] | NamedSharding) -> TreeT:
    """Move each leaf to its placement, retaining its global shape: on its own devices by JAX's own reshard,
    onto others by its shards' regions (`relaid`), whatever devices and meshes the two hold.

    `placement` is the tree's own placement, or the single sharding that is
    one array's whole placement.

    Host snapshots and CPU gradients are real copies unless the runtime
    proves otherwise. No donation or aliasing assumption can invalidate a
    retained state or an asynchronous checkpoint. The caller bounds snapshot
    assembly by bank.
    """
    def leaf(path, value, target):
        # Integer statistic cotangents are symbolic float0 arrays. They have
        # no device buffer and must remain zero tangents, not numeric zeros.
        if getattr(value, "dtype", None) == jax.dtypes.float0:
            return value
        if not isinstance(value, jax.Array):
            return jax.make_array_from_process_local_data(target, np.asarray(value))
        if value.sharding == target:
            return value
        source = value.sharding
        if not isinstance(source, NamedSharding):
            if not value.is_fully_addressable:
                raise ValueError(f"{jax.tree_util.keystr(path)} requires named global shard coordinates")
            if not target.is_fully_addressable:
                return jax.make_array_from_process_local_data(target, value, global_shape=value.shape)
            return jax.device_put(value, target)
        alike = source.device_set == target.device_set
        if alike or (value.is_fully_addressable and target.is_fully_addressable):
            return jax.device_put(value, target)
        return relaid(value, target)
    return jax.tree_util.tree_map_with_path(leaf, tree, placement)


type Box = tuple[tuple[int, int], ...]
"""A shard's index region of an array, its `[start, stop)` along each axis."""


def _box(index: tuple[slice, ...], shape: tuple[int, ...]) -> Box:
    return tuple((0 if part.start is None else part.start, extent if part.stop is None else part.stop)
                 for part, extent in zip(index, shape, strict=True))


def _within(box: Box, inner: Box) -> tuple[slice, ...]:
    """`inner`'s region of `box`, a shard's, as slices of that shard."""
    return tuple(slice(start - at, stop - at) for (start, stop), (at, _) in zip(inner, box, strict=True))


def relaid(value: jax.Array, target: NamedSharding) -> jax.Array:
    """`value`, an array placed on other devices than `target`'s, placed as `target` places it, whatever its
    devices, the processes holding them and both meshes' shapes (a frozen model a pool's fit placed on two
    devices a host, read by a fit on four, row 19766): each of this process's target shards made of the
    source shards its region covers, read where they lie where this process holds them, any other moved
    device to device over the devices of both (`_exchanged`), no array fetched whole. A source this process
    holds whole (fully addressable) gives every region its process's target shards cover, so its pieces stay
    on it. A key array moves as its data (`jax.random.key_data`)."""
    if not value.is_fully_addressable and target.is_fully_addressable:
        raise ValueError("a placement on one process's devices alone holds no other process's shards: each "
                         "process names its own, which no process reads of another")
    if jnp.issubdtype(value.dtype, jax.dtypes.prng_key):
        data = jax.random.key_data(value)
        spec = P(*target.spec, *(None,) * (data.ndim - len(target.spec)))
        placed = relaid(data, NamedSharding(target.mesh, spec, memory_kind=target.memory_kind))
        return jax.random.wrap_key_data(placed, impl=jax.random.key_impl(value))
    shape = value.shape
    sources = value.sharding.devices_indices_map(shape)
    held = {device: _box(index, shape) for device, index in sources.items()}
    lying = {shard.device: shard.data for shard in value.addressable_shards}
    holders: dict[Box, list] = defaultdict(list)
    for device, box in held.items():
        holders[box].append(device)
    wanted = {device: _box(index, shape) for device, index in target.devices_indices_map(shape).items()}
    if value.is_fully_addressable:
        wanted = {device: box for device, box in wanted.items()
                  if device.process_index == jax.process_index()}
    pieces: dict = defaultdict(list)
    moved = []
    for device, box in wanted.items():
        for source, holding in holders.items():
            inner = tuple((max(start, at), min(stop, end))
                          for (start, stop), (at, end) in zip(box, source, strict=True))
            if any(start >= stop for start, stop in inner):
                continue
            here = [holder for holder in holding if holder.process_index == device.process_index]
            holder = device if device in holding else (here or holding)[0]
            if holder.process_index == device.process_index:
                if device.process_index == jax.process_index():
                    pieces[device].append((inner, lying[holder][_within(source, inner)]))
            else:
                moved.append((holder, device, source, inner))
    devices = sorted({*held, *wanted}, key=lambda device: device.id)
    for device, inner, piece in _exchanged(moved, lying, devices, value.dtype):
        pieces[device].append((inner, piece))
    shards = {}
    for device, box in wanted.items():
        if device.process_index != jax.process_index():
            continue
        put = make_single_device_sharding(device, memory_kind=target.memory_kind)
        made = pieces[device]
        if len(made) == 1 and made[0][0] == box:
            shards[device] = jax.device_put(made[0][1], put)
            continue
        whole = jax.device_put(jnp.zeros(tuple(stop - start for start, stop in box), value.dtype), device)
        for inner, piece in made:
            whole = whole.at[_within(box, inner)].set(jax.device_put(piece, device))
        shards[device] = jax.device_put(whole, put)
    return jax.make_array_from_single_device_arrays(
        shape, target, [shards[device] for device in target.addressable_devices_indices_map(shape)])


def _exchanged(moved: list, lying: Mapping, devices: list, dtype) -> list:
    """The pieces `moved` names (each a source device, the device that wants it, the source shard's region
    and the piece's), sent device to device in rounds over `devices`, every process's in one order: in each
    round a device sends at most one piece and takes at most one, each padded to the round's largest, by one
    `ppermute` of every device's one block (`_permuted`). The pieces this process's devices took, each with
    the device and its region."""
    order = {device: at for at, device in enumerate(devices)}
    mesh = Mesh(np.asarray(devices), ("moved",))
    taken = []
    while moved:
        sending, taking, rounds, rest = set(), set(), [], []
        for move in moved:
            if move[0] in sending or move[1] in taking:
                rest.append(move)
            else:
                sending.add(move[0])
                taking.add(move[1])
                rounds.append(move)
        moved = rest
        extent = tuple(max(stop - start for start, stop in sizes)
                       for sizes in zip(*(inner for *_, inner in rounds), strict=True))
        blocks = []
        by_source = {move[0]: move for move in rounds}
        for device in mesh.local_devices:
            move = by_source.get(device)
            block = jnp.zeros(extent, dtype)
            if move is not None:
                _, _, source, inner = move
                piece = lying[device][_within(source, inner)]
                block = block.at[tuple(slice(0, size) for size in piece.shape)].set(piece)
            blocks.append(jax.device_put(block[None], device))
        stacked = jax.make_array_from_single_device_arrays(
            (len(devices), *extent), NamedSharding(mesh, P("moved")), blocks)
        perm = tuple((order[holder], order[device]) for holder, device, *_ in rounds)
        received = {shard.device: shard.data
                    for shard in _permuted(stacked, perm=perm, mesh=mesh).addressable_shards}
        for _, device, _, inner in rounds:
            if device in received:
                taken.append((device, inner, received[device][0][tuple(slice(0, stop - start)
                                                                         for start, stop in inner)]))
    return taken


def _permute(blocks: jax.Array, *, perm: tuple[tuple[int, int], ...], mesh: Mesh) -> jax.Array:
    """`blocks`, one a device of `mesh`, each sent along `perm`'s pairs of their positions."""
    return jax.shard_map(lambda block: jax.lax.ppermute(block, "moved", perm), mesh=mesh, in_specs=P("moved"),
                         out_specs=P("moved"))(blocks)


_permuted = program(_permute, static_argnames=("perm", "mesh"))
