"""The weights a decoder's generations read, packed for its decode step.

A decoder's separate query, key and value projections, and a gated MLP's
gate and up projections, read the same input; packed into one kernel each,
a decode step multiplies once where it would three or two times. The model
names the groups it reads packed (`dew.nn.protocols.Serving`). A task that
owns its weights, loaded from a source (`dew.pipeline`) or a saved run,
packs them once at its load (`packed_owned`); a generation over weights it
borrows, a live objective's, packs them inside its compiled call (`pending`,
`packed_in_call`). A server serves the weights its task holds, and a reload
packs what those hold packed (`packed_layout`).

A tree split for training (`dew.batch.freeze`) packs and splits as its whole
tree does, its collections kept: a group whose members are all frozen packs
into a frozen kernel and splits back into frozen members, so a frozen trunk
serves in its export's layout and trains as it was stored. A group some of
whose members train packs into a trained kernel, the one the export's layout
holds, beside which the pack flags its frozen members (`PACKED_FROZEN`), and
splits back into its members each in the collection it was in.
"""


from __future__ import annotations

import collections
import dataclasses
import functools
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, TypeGuard

import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn
from flax.core import FrozenDict, freeze, unfreeze
from flax.traverse_util import flatten_dict, unflatten_dict
from jax.sharding import NamedSharding, is_single_device_sharding, make_single_device_sharding

from dew.batch import FROZEN, PACKED_FROZEN, Variables, merge, select, thaw, under
from dew.nn.host_memory import whole_bank
from dew.nn.kernels.options import answering, collected
from dew.nn.protocols import Adapted, ProjectionGroup, Serving
from dew.quantization import QUANTIZATION, Quantization, QuantizedClass

if TYPE_CHECKING:
    from jaxlib._jax import Device

    from dew.nn.backbones.decoder_stages import Stacking
    from dew.nn.backbones.layer_names import Deferred


def _node(variables: Variables, collection: str, path: Sequence[str]) -> dict:
    node = variables.get(collection, {})
    for part in path:
        node = node.get(part, {})
    return node


def _same_quantization(variables: Variables, group: ProjectionGroup) -> bool:
    """Whether the members' input quantization, which each holds at its own
    scope (`QUANTIZATION`), is one: they read one input, so the packed product
    quantizes it once, exactly as each member would."""
    node = _node(variables, QUANTIZATION, group.path)
    held = [node.get(name, {}) for name in group.members]
    return all(set(leaves) == set(held[0]) and all(
        np.array_equal(np.asarray(leaves[leaf]), np.asarray(held[0][leaf])) for leaf in leaves)
        for leaves in held)


def _placed_alike(leaves: Sequence[object]) -> bool:
    """Whether `leaves`, packed along their last axis, keep one placement: host arrays all, or
    device arrays one sharding places alike, in one memory space, none split on its last axis.
    The packed leaf then takes that sharding, and its product splits back into the members' on
    the devices that computed it. A member split on its last axis (a tensor-parallel layout's
    heads, an FSDP layout's widest axis) would leave its packed columns on another member's
    devices, and members in different memory spaces (one offloaded to pinned host memory, which the
    layer stages on its own) do not concatenate where they are, so either keeps its group apart."""
    if all(isinstance(leaf, np.ndarray) for leaf in leaves) or all(
            isinstance(leaf, jax.ShapeDtypeStruct) for leaf in leaves):
        return True
    arrays = [leaf for leaf in leaves if isinstance(leaf, jax.Array)]
    if len(arrays) != len(leaves):
        return False
    first = arrays[0].sharding
    return all(array.sharding.is_equivalent_to(first, array.ndim)
               and array.sharding.shard_shape(array.shape)[-1] == array.shape[-1] for array in arrays)


def _concatenates(variables: Variables, group: ProjectionGroup) -> bool:
    """Whether `variables` hold `group` packed, or hold members that concatenate where they live:
    each a kernel and maybe a bias, of one dtype and one input shape, placed alike (`_placed_alike`),
    under one input quantization."""
    node = _node(variables, "params", group.path)
    held = [node.get(name, {}) for name in group.members]
    fields = set(held[0])
    # Every member's kernel a parameter first: a packed one (`dew.nn.dense.packed_matrix`, an NVFP4 matrix in
    # `QUANTIZATION`) concatenates with none, and its quantization is no input scale to compare.
    return group.packed in node or ("kernel" in fields and fields <= {"kernel", "bias"} and all(
        set(projection) == fields for projection in held) and _same_quantization(variables, group) and all(
        isinstance(projection[field], (jax.Array, np.ndarray, jax.ShapeDtypeStruct))
        and projection[field].dtype == held[0][field].dtype
        and projection[field].shape[:-1] == held[0][field].shape[:-1]
        for projection in held for field in fields) and all(
        _placed_alike([projection[field] for projection in held]) for field in fields))


def projection_groups(model: nn.Module, variables: Variables) -> tuple[ProjectionGroup, ...]:
    """The groups `model` reads packed (`Serving`) that `variables`
    can serve packed. A model that names none, or is adapted, packs none: an
    adapter's LoRA branches bind the members' own paths. Under a quantization
    that selects modules by their paths (`Quantization.patterns`), a group packs
    only where the packed projection is selected as each member is, so a
    quantized member is not served unquantized, nor the reverse."""
    return _projection_groups(model, unfreeze(dict(variables)))


def declared_groups(model: nn.Module, variables: Variables) -> tuple[ProjectionGroup, ...]:
    """The groups `model` reads packed (`Serving`) for a tree of `variables`' structure, its leaves
    concrete or abstract (`jax.ShapeDtypeStruct`): what a tree of its shape may hold packed, whatever
    it holds now (`projection_groups` asks which its arrays serve). A model that names none, or is
    adapted, declares none."""
    return _declared(model, unfreeze(dict(variables))) if _declares(model) else ()


def _declares(model: nn.Module) -> TypeGuard[Serving]:
    """Whether `model` names groups for a tree of its own: it serves them (`Serving`) and no adapter
    wraps it. An adapter's LoRA branches bind the members' own paths, so an adapted model's tree
    holds them unpacked, and its interceptor places the base weights only as it applies, so the model
    binds over its tree for no declaration."""
    return isinstance(model, Serving) and not isinstance(type(model), Adapted)


def _quantization(model: nn.Module | Serving) -> Quantization | None:
    """The quantization `model`'s class carries (`QuantizedClass`), None for none."""
    layer = type(model)
    return layer._dew_quantization if isinstance(layer, QuantizedClass) else None


def _selected_alike(spec: Quantization | None, group: ProjectionGroup,
                    sites: Sequence[tuple[str, ...]]) -> bool:
    """Whether `spec`'s rules select a group's packed site and its members alike (one rule, or none, for
    all of them) at each of its `sites`, the module paths its layers run it at (`_declared_sites`), so the
    group computes the same packed or apart; any group where nothing quantizes."""
    if spec is None:
        return True
    return all(len({spec.rule_for((*site, name)) for name in (*group.members, group.packed)}) == 1
               for site in sites)


def _projection_groups(model: nn.Module, variables: dict, *, banks: bool = False
                       ) -> tuple[ProjectionGroup, ...]:
    """`projection_groups` over a tree of plain dicts, which reading costs no copy; with `banks`, of the runs
    it holds stacked by stage alone, no other group's values read."""
    if not _declares(model):
        return ()
    spec = _quantization(model)
    return tuple(group for group, sites in _declared_sites(model, variables)
                 if (not banks or 'stages' in group.path) and _concatenates(variables, group)
                 and _selected_alike(spec, group, sites))


def _declared(model: Serving, variables: Variables) -> tuple[ProjectionGroup, ...]:
    """`model.inference_projection_groups` over `variables` (`_declared_sites`), each group where
    `variables` hold it."""
    return tuple(group for group, _ in _declared_sites(model, variables))


def _declared_sites(model: Serving, variables: Variables
                    ) -> tuple[tuple[ProjectionGroup, tuple[tuple[str, ...], ...]], ...]:
    """`model.inference_projection_groups` over `variables`, once per model and tree shape: the
    groups read which parameters the layers hold, never their values (`Serving`), and binding a
    model to find them took 50 ms of each generate call on a 28-layer decoder. Each group comes beside
    the module paths its layers run it at, which a quantization's rules select by (`_selected_alike`):
    its own path for a store held a layer at a time; for a store that holds its runs stacked on one
    stage (`layer_names.scanned_store`) the group declared over its layers is held at the path its run's
    bank holds it (`layer_names.held_at`), once a run, beside each of the run's layers' paths: packed
    there, every layer of the run is packed at once, so each must pack alike. A run whose layers hold the
    group on their own entries is read there; one split between the bank and the layers declares none."""
    leaves, structure = jax.tree.flatten(variables)
    return _declared_over(model, (structure, tuple(
        (np.shape(leaf), leaf.dtype if isinstance(leaf, (jax.Array, np.ndarray)) else jnp.result_type(leaf))
        for leaf in leaves)))


_Signature = tuple[jax.tree_util.PyTreeDef, tuple[tuple[tuple[int, ...], np.dtype], ...]]
"""A tree's structure and each leaf's shape and dtype."""


@functools.lru_cache(maxsize=32)
def _declared_over(model: Serving, signature: _Signature
                   ) -> tuple[tuple[ProjectionGroup, tuple[tuple[str, ...], ...]], ...]:
    from dew.nn.backbones.layer_names import held_at, stored_layers

    structure, shapes = signature
    tree = jax.tree.unflatten(structure, [jax.ShapeDtypeStruct(shape, dtype) for shape, dtype in shapes])
    held = held_at(model, tree)
    if held is None:
        return tuple((group, (group.path,)) for group in model.inference_projection_groups(tree))
    layered = jax.eval_shape(lambda tree: stored_layers(model, tree), tree)
    groups = model.inference_projection_groups(layered)

    def holds(path: tuple[str, ...], group: ProjectionGroup) -> bool:
        return any(name in _node(tree, collection, path) for collection in ("params", QUANTIZATION)
                   for name in (*group.members, group.packed))

    # Where a run holds each layer's group: in its bank, on the layer's own entry, or split between them (a
    # one-stage fit's trained kernels in the bank beside its frozen biases on the layer, or the reverse). A
    # group packs where every one of its run's layers holds it whole in one place; a split one packs
    # nowhere, where it packed a member's fields apart from the rest, which a biased layer reads with no bias.
    places: dict[tuple[tuple[str, ...], str], set[str]] = {}
    for group in groups:
        if held(group.path) != group.path:
            banked, local = holds(held(group.path), group), holds(group.path, group)
            places.setdefault((held(group.path), group.packed), set()).add(
                "split" if banked and local else "local" if local else "bank")
    sites: dict[ProjectionGroup, list[tuple[str, ...]]] = {}
    for group in groups:
        place = places.get((held(group.path), group.packed), {"local"})
        if len(place) == 1 and place != {"split"}:
            path = held(group.path) if place == {"bank"} else group.path
            sites.setdefault(dataclasses.replace(group, path=path), []).append(group.path)
    return tuple((group, tuple(paths)) for group, paths in sites.items())


type _Array = jax.Array | np.ndarray


@dataclasses.dataclass(frozen=True)
class Members:
    """A packed leaf as its group's members' `leaves`, one beside another on its last axis, for the one write
    that joins them where the leaf is served (`dew.inference.engine.reloaded`)."""

    leaves: Sequence[_Array]


def _concatenated(leaves: Sequence[_Array | jax.ShapeDtypeStruct]) -> _Array:
    """`leaves` concatenated on their last axis where they are: a compiled call's arrays in it, device
    arrays by a program of Dew's compile point (`_last_joined`), which a run's warm-up compiles over their
    shapes before its preview places a borrowed store (`_packed_leaf`) and a process started again runs as
    an earlier one traced it, as it does the server or generation placing the store (`options.answering`),
    host arrays on the host, and a group of host and device members on the host, its device members read
    there, so the packed leaf is placed once where its caller places it (row 10822)."""
    if any(isinstance(leaf, np.ndarray) for leaf in leaves):
        return np.concatenate([np.asarray(leaf) for leaf in leaves], axis=-1)
    return _last_joined(list(leaves))


@answering
def _last_joined(leaves: list[jax.Array]) -> jax.Array:
    return jnp.concatenate(leaves, axis=-1)


def pack_projections(variables: Variables, groups: Sequence[ProjectionGroup],
                     join: Callable[[Sequence[_Array]], _Array | Members] = _concatenated) -> Variables:
    """Move the concatenation of constant serving weights out of the decode step, each group's members joined
    by `join`, on their last axis where they are by default (`_concatenated`).

    A group `variables` already hold packed is left as it is, and `variables`
    are returned themselves when no group is left to pack.

    The members' input quantization becomes the packed product's, which
    quantizes their one input once; members scaled apart are refused, since
    no one scale computes each of them (`projection_groups` leaves such a
    group unpacked, and a reload into a packed layout cannot)."""
    groups = [group for group in groups if group.packed not in _node(variables, "params", group.path)]
    for group in groups:
        if group.members[0] in _node(variables, QUANTIZATION, group.path) and not _same_quantization(
                variables, group):
            raise ValueError(f"{'/'.join(group.path)}'s {', '.join(group.members)} quantize their one "
                             f"input apart, which {group.packed} cannot")
    return _joined(variables, groups, join)


@dataclasses.dataclass(frozen=True, eq=False)
class _Bank:
    """A run's `rows`, device arrays placed alike that their caller gives up, which stack into one leaf, their
    leading `lead` dimensions before each row's own, placed at `sharding` (`_banked`)."""

    rows: tuple[jax.Array, ...]
    lead: tuple[int, ...]
    sharding: jax.sharding.Sharding

    @property
    def shape(self) -> tuple[int, ...]:
        return (*self.lead, *self.rows[0].shape)

    @property
    def nbytes(self) -> int:
        """The bytes its largest shard takes on a device of this process, none where it holds none of them."""
        shards = self.rows[0].addressable_shards
        return len(self.rows) * max((shard.data.nbytes for shard in shards), default=0)

    def staged(self) -> _OnHost:
        """The leaf on the host, its rows freed on the devices."""
        return _to_host(self.rows, lambda parts: np.stack(parts).reshape((*self.lead, *parts[0].shape)),
                        self.shape, self.sharding)


@dataclasses.dataclass(frozen=True, eq=False)
class _OnHost:
    """A leaf of `shape` this process holds on the host, off the devices it goes back to: each device's shard
    of it (`shards`), placed at `sharding` (`placed`)."""

    shards: Mapping[Device, np.ndarray]
    shape: tuple[int, ...]
    sharding: jax.sharding.Sharding
    dtype: np.dtype

    @property
    def nbytes(self) -> int:
        """The bytes its largest shard takes on a device of this process, none where it holds none of them."""
        return max((shard.nbytes for shard in self.shards.values()), default=0)

    def placed(self) -> jax.Array:
        """The leaf on its devices, in its sharding's memory space."""
        return jax.make_array_from_single_device_arrays(self.shape, self.sharding, [
            jax.device_put(part, make_single_device_sharding(device, memory_kind=self.sharding.memory_kind))
            for device, part in self.shards.items()], dtype=self.dtype)


def _placeable(leaves: Iterable[_OnHost]) -> bool:
    """Whether each device `leaves` go to has room now for its shards of them, placed a leaf at a time in
    their order (`dew.telemetry.room.placeable_in_turn`); True of a device that states no memory, and of one
    they go to beside its default memory."""
    from dew._devices import device_memory
    from dew.distributed.placement import charged
    from dew.telemetry.room import placeable_in_turn, unclaimed

    asked: dict[Device, list[int]] = collections.defaultdict(list)
    for leaf in leaves:
        for device, shard in leaf.shards.items():
            if leaf.sharding.memory_kind in (None, device.default_memory().kind):
                asked[device].append(charged(shard.nbytes))
    return all(not (memory := device_memory(device))
               or placeable_in_turn(memory, unclaimed(device, memory), requests)
               for device, requests in asked.items())


def _to_host(leaves: Sequence[jax.Array], joined: Callable[[list[np.ndarray]], np.ndarray],
             shape: tuple[int, ...], sharding: jax.sharding.Sharding) -> _OnHost:
    """`leaves`, device arrays their caller gives up, placed alike, joined on the host into one leaf of
    `shape` that goes to `sharding`: each process reads its devices' shards of every leaf (one read for each
    distinct shard), joins those of each device (`joined`) and frees the leaves' device buffers. The devices
    never hold a leaf and the joined one at once, and the joined shard takes space its leaves freed, where
    joining on the device left the allocator holding 0.15 GiB the arrays did not on an A100 for Qwen3-0.6B
    (IG818-routes-ab-2). `sharding` holds each device's joined shard where the leaves' shards were."""
    shards = [{shard.device: shard for shard in leaf.addressable_shards} for leaf in leaves]
    read: dict[tuple[tuple[int | None, ...], ...], np.ndarray] = {}
    held = {}
    for device, shard in shards[0].items():
        index = tuple((part.start, part.stop, part.step) for part in shard.index)
        if index not in read:
            read[index] = joined([np.asarray(member[device].data) for member in shards])
        held[device] = read[index]
    for leaf in leaves:
        leaf.delete()
    return _OnHost(held, shape, sharding, leaves[0].dtype)


def _handed_over(leaves: Sequence[_Array]) -> _Array:
    """`leaves`, members their caller gives up, concatenated on their last axis through the host
    (`_to_host`), the packed leaf at their placement: they share one that leaves their last axis
    whole (`_placed_alike`), so each packed shard is its members' shards side by side. Host leaves, and a
    group of host and device members, concatenate on the host (`_concatenated`)."""
    arrays = [leaf for leaf in leaves if isinstance(leaf, jax.Array)]
    if len(arrays) != len(leaves):
        return _concatenated(leaves)
    first = arrays[0]
    return _to_host(arrays, functools.partial(np.concatenate, axis=-1),
                    (*first.shape[:-1], sum(leaf.shape[-1] for leaf in arrays)), first.sharding).placed()


def _handed_rows(rows: Sequence, shape: tuple[int, ...]):
    """A run's rows (`StackView.stage_form`'s order) stacked into one leaf whose leading `shape` they fill,
    each row a device array its caller gives up (an owned load's layer, a quantization's new row): the
    `_Bank` of them, for its caller to stack through the host at the rows' placement past the stack
    (`_banked`). A bank's rows read as they are read (`StoredRow`), all of them in
    its order, are that bank, which another tree holds; some of them stack on its devices, and host rows on
    the host (`layer_names.stacked_rows`). Rows placed apart are refused, as a trainer refuses them: a scan
    reads a run's layers alike."""
    from dew.nn.backbones.layer_names import StoredRow, stacked_rows

    first = rows[0]
    if (bank := whole_bank(rows, shape)) is not None:
        return bank
    if all(isinstance(row, StoredRow) for row in rows):
        return stacked_rows([jnp.asarray(row) for row in rows], shape)
    if not all(isinstance(row, jax.Array) for row in rows):
        return stacked_rows(rows, shape)
    sharding = first.sharding
    apart = next((row.sharding for row in rows
                  if not row.sharding.is_equivalent_to(sharding, row.ndim)), None)
    if apart is not None:
        raise ValueError(f"a run's layers are placed apart ({sharding} and {apart}), and its scan reads them "
                         "stacked as one; place a run's layers alike")
    return _Bank(tuple(rows), shape, _leading_whole(sharding, len(shape)))


def _banked(leaves: list) -> None:
    """Each `_Bank` among `leaves` stacked in its place through the host, the largest first. One goes to its
    devices as soon as they have a block for it (`_placeable`), so the host holds one at a time where they
    have room, and where the weights nearly fill them those that wait for more rows to leave: a run's rows
    lie between other layers', and freed they leave gaps a layer wide, which hold no bank until those beside
    them go too. Once every row has left those that wait go the largest first where that leaves each a block,
    else the smallest, which one block of just their bytes holds: it goes whole to a bank past half of it
    (`dew.telemetry.room.placeable_in_turn`). Where neither fits, for those placed lie among the gaps, the
    latest of them come back, no more than it takes."""
    waiting: collections.deque[tuple[int, _OnHost]] = collections.deque()
    settled: list[int] = []

    def place(at: int, held: _OnHost) -> None:
        leaves[at] = jax.block_until_ready(held.placed())

    for at in sorted((at for at, leaf in enumerate(leaves) if isinstance(leaf, _Bank)),
                     key=lambda at: leaves[at].nbytes, reverse=True):
        while waiting and _placeable([waiting[0][1]]):
            # Named nowhere once placed, so the host holds no second stack as the next is staged.
            settled.append(waiting[0][0])
            place(*waiting.popleft())
        waiting.append((at, leaves[at].staged()))
        leaves[at] = None

    def taken_back(at: int) -> tuple[int, _OnHost]:
        leaf = leaves[at]
        return at, _to_host([leaf], lambda parts: parts[0].copy(), leaf.shape, leaf.sharding)

    def in_turn() -> list[tuple[int, _OnHost]] | None:
        smallest = sorted(waiting, key=lambda each: each[1].nbytes)
        return next((order for order in (smallest[::-1], smallest)
                     if _placeable(held for _, held in order)), None)

    while (order := in_turn()) is None and settled:
        waiting.append(taken_back(settled.pop()))
    # Where no order fits, the device says so itself.
    last = collections.deque(order or waiting)
    waiting.clear()
    del order
    while last:
        place(*last.popleft())


def _leading_whole(sharding: jax.sharding.Sharding, count: int) -> jax.sharding.Sharding:
    """`sharding` with `count` leading dimensions it leaves whole before its own: a run's stacked leaf's
    placement from its rows' (`_handed_rows`)."""
    if is_single_device_sharding(sharding):
        return sharding
    if isinstance(sharding, NamedSharding):
        from dew.nn.sharding import prefix_whole

        return prefix_whole(sharding, count)
    raise TypeError(f"a run's rows placed by {type(sharding).__name__} stack under no stated placement; "
                    "place them on a mesh (NamedSharding) or one device")


def _joined(variables: Variables, groups: Sequence[ProjectionGroup],
            join: Callable[[Sequence[_Array]], _Array | Members | Deferred] = _concatenated) -> Variables:
    """`variables` with each of `groups`, unpacked, joined into its packed projection by `join` and
    its members' input quantization moved to it: array operations alone by default, so a compiled
    call can run them (`packed_in_call`) once `pack_projections` or `pending` has checked the
    groups."""
    if not groups:
        return variables
    packed = unfreeze(dict(variables))
    for group in groups:
        node = packed["params"]
        for part in group.path:
            node = node[part]
        node[group.packed] = {
            field: _packed_leaf([node[projection][field] for projection in group.members], join)
            for field in node[group.members[0]]}
        for projection in group.members:
            del node[projection]
        quantized = _node(packed, QUANTIZATION, group.path)
        if group.members[0] in quantized:
            quantized[group.packed] = quantized[group.members[0]]
            for projection in group.members:
                del quantized[projection]
    return packed


def _packed_leaf(leaves: Sequence[_Array | jax.ShapeDtypeStruct],
                 join: Callable[[Sequence[_Array]], _Array | Members | Deferred]
                 ) -> _Array | Members | Deferred | jax.ShapeDtypeStruct:
    """A group's members' `leaves` packed on their last axis by `join`; members held as their shapes alone (a
    load without its weights) pack to the shape of that packed leaf, in their placement, joining nothing,
    but where programs are collected (`options.collecting`: a run's evaluation warm-up placing its preview's
    weights) the default join's program compiles over them, as the live members' call runs it."""
    arrays = [leaf for leaf in leaves if not isinstance(leaf, jax.ShapeDtypeStruct)]
    shapes = [leaf for leaf in leaves if isinstance(leaf, jax.ShapeDtypeStruct)]
    if not arrays and join is _concatenated and collected():
        return _concatenated(shapes)
    if not arrays:
        first = shapes[0]
        return jax.ShapeDtypeStruct((*first.shape[:-1], sum(leaf.shape[-1] for leaf in shapes)), first.dtype,
                                    sharding=first.sharding)
    if len(arrays) != len(leaves):
        # `_placed_alike` packs no group of both.
        raise ValueError("a group packs its members' arrays or their shapes, never some of each")
    return join(arrays)


def pending(model: nn.Module, variables: Variables, *, banks: bool = False) -> tuple[ProjectionGroup, ...]:
    """The groups `model` reads packed that `variables` hold unpacked and can pack
    (`projection_groups`), compared on these concrete values: what a generation over a borrowed
    tree, a live objective's, packs inside its compiled call (`packed_in_call`), in the form that call
    packs it in (`_unstaged`): a store stacked over a pipeline's stages, which the call cuts onto its
    layers first, compared as that cut, by its shapes alone (the call lays the packed leaves out); a
    store held as one stage's scan reads it, at its runs' banks (`layer_names.held_at`). With `banks`,
    the groups of its runs' banks alone (`packed_owned`'s)."""
    variables = unfreeze(dict(variables))
    if _cut(variables):
        variables = unfreeze(dict(jax.eval_shape(functools.partial(_unstaged, model), variables)))
    return tuple(group for group in _projection_groups(model, variables, banks=banks)
                 if group.packed not in _node(variables, "params", group.path))


def _cut(variables: Variables) -> bool:
    """Whether a generation cuts `variables` onto their stored layers before it packs and reads them
    (`_unstaged`): a store stacked over a pipeline's stages, which no mesh of the call pipelines. A store
    held as one stage's scan reads it is read where it lies."""
    from dew.nn.backbones.layer_names import stage_count

    return stage_count(variables) > 1


def _unstaged(model: nn.Module, variables: Variables) -> Variables:
    """`variables` as a generation packs and reads them (`pending`, `packed_in_call`): cut onto their
    stored layers where it cuts them (`_cut`, `stored_layers`), else as they are."""
    from dew.nn.backbones.layer_names import stored_layers

    return stored_layers(model, variables) if _cut(variables) else variables


def packed_in_call(model: nn.Module, variables: Variables,
                   groups: Sequence[ProjectionGroup]) -> Variables:
    """`variables` with `groups` (`pending`'s over them) packed inside a compiled call, before its decode
    loop, in the form `pending` compared them in (`_unstaged`): once per call, from the weights it is
    handed, the packed copy freed when it returns, so a live objective's generation reads its current
    state packed without holding a second copy. The packed tree is held as written
    (`optimization_barrier`), so the loop reads packed kernels, not a concatenation XLA could fuse into
    the products inside it."""
    if not groups:
        return variables
    return jax.lax.optimization_barrier(_joined(_unstaged(model, variables), groups))


def packed_owned(model: nn.Module, variables: Variables, *, banks: bool = False) -> Variables:
    """`variables`, a tree its caller owns and gives up (a source's or a saved run's placed
    weights), with its groups packed one at a time through the host (`_handed_over`): each packed
    kernel and bias placed where its members were (`_placed_alike`), the members' buffers freed
    first, so the devices hold one copy of the weights throughout. A host tree packs on the host,
    and a tree split for training packs as its whole tree does (`_frozen_packed`). With `banks`, the
    tree's caller owns the banks of the runs it holds stacked by stage alone (`layer_names.scanned_store`'s,
    a decode's resident store, `dew.inference.tasks.resident`), whose groups pack, every layer of a run at
    once; a layer held apart keeps the arrays it borrows, which a call packs (`pending`). A text task's
    load stacks its runs after (`staged_owned`)."""
    whole = thaw(variables)
    groups = pending(model, whole, banks=banks)
    frozen, flags = _frozen_packed(_frozen_leaves(variables), whole, groups)
    return _held_apart(_joined(whole, groups, _handed_over), frozen, {**_flags(variables), **flags})


def packed_beside(model: nn.Module, variables: Variables) -> Variables:
    """`variables`, a tree whose arrays another keeps, with each group it holds unpacked packed into arrays of
    this tree's own (`pending`, `_concatenated`), no member freed or moved: a decode's resident store of
    weights it borrows (`dew.inference.tasks.resident`), which every step reads packed where a generation
    packed them again each call and a server's step never did. The rest is read where it lies, as is a store
    a call cuts onto its layers first (`_cut`), which that call packs."""
    return variables if _cut(variables) else _joined(variables, pending(model, variables))


def packed_like(model: nn.Module, variables: Variables, like: Variables) -> Variables:
    """`variables`, host arrays held a layer at a time, each group unpacked, with the groups `like` holds
    packed (a store held so, `layer_names.stored_layers`) packed alike on the host (`_concatenated`), the
    rest as given: a load's saved weights as its device copy packs them, where a quantization reads them
    (`dew.inference.tasks.TextGeneration.quantized`; a group whose members the copy splits on their last
    axis stays apart in both, `_placed_alike`). The copy decided which groups pack, so none is judged again
    here: members saved in dtypes of their own (a query fp32 beside its keys' bf16, alike once cast to the
    copy's storage) pack in their widest (Sol's review of row 14338's head, P0)."""
    from dew.nn.backbones.layer_names import Deferred

    def deferred(rows):
        shape = (*rows[0].shape[:-1], sum(row.shape[-1] for row in rows))
        dtype = np.result_type(*(row.dtype for row in rows))
        return Deferred(shape, dtype, lambda: np.concatenate([np.asarray(row) for row in rows], axis=-1))

    whole = unfreeze(dict(variables))
    if not _declares(model):
        return whole
    return _joined(whole, tuple(group for group, _ in _declared_sites(model, whole)
                                if group.packed in _node(like, "params", group.path)
                                and group.packed not in _node(whole, "params", group.path)), join=deferred)


def staged_owned(model: nn.Module, variables: Variables, *, borrowed: Variables | None = None,
                 layout: Stacking | None = None) -> Variables:
    """`variables`, a tree its caller owns and gives up, with each run `model`'s decode scans on one stage
    (`decoder_stages.decoding`: a looped decoder's runs of like layers, or any's where the run names the scan;
    else as `layout` says) stacked by stage as that scan reads it in place (`layer_names.scanned_store`),
    through the host (`_banked`), so the devices hold one copy of the weights at most, the host what they have
    no room for yet, and no call stacks a run again (row 14219: a decode over a store held a layer at a time
    stacked every run into its bank each step). A bank's rows read as they are read (`StoredRow`), which a
    quantization leaves as stored, are that bank again; one no run stacks is read where its bank lies
    (`layer_names.materialized`). A leaf of `borrowed` (the tree a quantization reads, which its task keeps)
    is never given up: a run holding one stacks where it lies (`layer_names.stacked_rows`). A tree split for
    training (`dew.batch.freeze`) stays on its layers, its frozen members and their flags held by a layer's
    paths; a task reads its tree whole (`thaw`) and stacks that."""
    from dew.nn.backbones.decoder_stages import decoding
    from dew.nn.backbones.layer_names import materialized, scanned_store, stacked_rows

    if training_split(variables):
        return materialized(variables)
    kept = frozenset() if borrowed is None else frozenset(map(id, jax.tree.leaves(borrowed)))

    def stack(rows: Sequence, shape: tuple[int, ...]):
        borrows = any(id(row) in kept for row in rows)
        return stacked_rows(rows, shape) if borrows else _handed_rows(rows, shape)

    with decoding(model, layout):
        stored = scanned_store(model, variables, stack=stack)
    leaves, structure = jax.tree.flatten(stored)
    del stored
    _banked(leaves)
    return materialized(structure.unflatten(leaves))


def training_split(variables: Variables) -> bool:
    """Whether `variables` are a tree split for training (`dew.batch.freeze`, `PACKED_FROZEN`'s flags): its
    frozen members and their flags held by a layer's paths, which a run's bank would not keep, so it stays
    on its layers (`staged_owned`, `dew.inference.tasks.resident`). Read off its collections, as `thaw` reads
    it, no flag's value fetched."""
    return bool(variables.get(FROZEN)) or bool(variables.get(PACKED_FROZEN))


def _held_packed(model: nn.Module, variables: Variables) -> tuple[ProjectionGroup, ...]:
    """The groups `model` declares (`Serving`) that `variables` hold packed: what the tree stores,
    whatever a quantization would now let `projection_groups` pack anew. An adapted model's tree
    holds none (`_declares`)."""
    return tuple(group for group, _ in _held_sites(model, variables))


def holds_packed(model: nn.Module, variables: Variables) -> bool:
    """Whether `variables` hold a group `model` declares packed (`_held_packed`), read off their structure
    and shapes alone."""
    return bool(_held_sites(model, variables))


def _held_sites(model: nn.Module, variables: Variables
                ) -> tuple[tuple[ProjectionGroup, tuple[tuple[str, ...], ...]], ...]:
    """`_held_packed`'s groups, each beside the module paths its layers run it at (`_declared_sites`)."""
    if not _declares(model):
        return ()
    variables = unfreeze(dict(variables))
    return tuple((group, sites) for group, sites in _declared_sites(model, variables)
                 if group.packed in _node(variables, "params", group.path))


type _Leaf = jax.Array | np.ndarray | jax.ShapeDtypeStruct


def _split(variables: Variables, groups: Sequence[ProjectionGroup],
           parts: Callable[[_Leaf, tuple[int, ...]], Sequence[_Leaf]]) -> Variables:
    """`variables` with each of `groups`, packed, split back into its members, `parts(leaf,
    widths)` giving a packed kernel's or bias's members, and the packed input quantization each
    member's own again: `pack_projections` undone, on values or on shapes alike."""
    split = unfreeze(dict(variables))
    for group in groups:
        node = _node(split, "params", group.path)
        packed = {field: parts(leaf, group.widths) for field, leaf in node.pop(group.packed).items()}
        # A member's node may hold leaves of its own beside the packed kernel (an adapter's factors).
        for index, projection in enumerate(group.members):
            node[projection] = {**node.get(projection, {}),
                                **{field: members[index] for field, members in packed.items()}}
        quantized = _node(split, QUANTIZATION, group.path)
        if group.packed in quantized:
            scale = quantized.pop(group.packed)
            for projection in group.members:
                quantized[projection] = scale
    return split


def packed_layout(model: nn.Module, variables: Variables) -> tuple[tuple[ProjectionGroup, ...], Variables]:
    """The groups `variables` hold packed, and the shapes of the tree they
    were packed from (`_split`). A served model's reload takes that tree and
    packs it again."""
    shapes = jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(np.shape(leaf), jnp.result_type(leaf)), variables)
    groups = _held_packed(model, variables)
    return groups, _split(shapes, groups, lambda leaf, widths: [
        jax.ShapeDtypeStruct((*leaf.shape[:-1], width), leaf.dtype) for width in widths])


def unpacked(model: nn.Module, variables: Variables, *, mixed: bool = False) -> Variables:
    """`variables` as training and an export read them, the model's own tree: each group they hold
    packed (a loaded task's serving layout) split back into its members (`_split`), on the host one
    group at a time, so the devices hold no second copy. A leaf this process holds on one of its
    devices whole (fully addressable, or replicated on every device) splits on the host; any other
    one, sharded across processes or over this process's own devices, splits where it lives. A
    group stored quantized for serving (`TextGeneration.quantized`, Qwix's arrays in place of its
    kernel) splits as its values and scales do (`dew.quantization.split_columns`), each member the
    packed kernel's columns quantized as they were, but where rules that quantize activations select
    the packed site and not its members alike: a member's product would then find no rule and no
    activation recipe its kernel records (`dew.quantization`'s serving provider), so the group stays
    as the rules name it. With `mixed`, only the groups a split packed over members trained apart
    (`PACKED_FROZEN`'s flags) split, so a split of the tree trains each member as the flags say: an
    adapter's base over such a tree (`dew.lora`). A tree that holds no group to split is returned as it
    is."""
    from dew.nn.backbones.layer_names import StoredRow
    from dew.nn.sharding import leading_row
    from dew.quantization import PackedDecode, split_columns

    spec = _quantization(model)
    whole = thaw(variables)

    def splits(group: ProjectionGroup, sites: Sequence[tuple[str, ...]]) -> bool:
        stored = _node(whole, "params", group.path)[group.packed].values()
        plain = all(isinstance(leaf, (jax.Array, np.ndarray)) for leaf in stored)
        return plain or spec is None or spec.weight_only or _selected_alike(spec, group, sites)

    groups = tuple(group for group, sites in _held_sites(model, whole) if splits(group, sites))
    if mixed:
        flagged = _flagged(variables)
        groups = tuple(group for group in groups
                       if any(under(PACKED_FROZEN, *group.path, group.packed)(path) for path in flagged))
    if not groups:
        return variables
    # A packed leaf an export reads as a bank's row (`stored_layers`), or decodes as it reads it
    # (`quantization.deferred_packed`), splits into members each built as it is written (`StoredRow.split`,
    # `PackedDecode.split`).
    def parts(leaf, widths: tuple[int, ...]) -> list:
        if isinstance(leaf, StoredRow) and isinstance(leaf.bank, PackedDecode):
            leaf = leading_row(leaf.bank, leaf.index)  # Its members share the one decode of its row.
        if isinstance(leaf, (StoredRow, PackedDecode)):
            return leaf.split(widths)
        return split_columns(leaf, widths)

    split = _held_apart(_split(whole, groups, parts), _frozen_split(variables, groups),
                        _flags(variables, groups))
    return freeze(split) if isinstance(variables, FrozenDict) else split


def targeted_groups(model: nn.Module, variables: Variables, targeted: Collection[tuple[str, ...]],
                    held_in: Variables | None = None,
                    planned_from: Variables | None = None) -> tuple[ProjectionGroup, ...]:
    """The packed groups of `variables`, a store held a layer at a time or as the scan reads it (a loaded
    task's), that a target names a member of (`targeted`, module paths under `params`): each group the
    model's own layers hold (`stored_layers`, read off the store's shapes alone) at the place `held_in`
    (the store as a call reads it, some runs read onto their layers: `layer_names.cut_runs`; the store by
    default) holds its packed node, the layer's own (`layers_3/mlp`) or, where a run stacked by stage holds
    the layer, the run's (`stages/layers_2_5/mlp`), whose every row a group of one width splits alike; the
    same packed leaf named by two layers' groups (one run's) is one group, and two packed leaves at one place
    two (each keyed by its place and its packed name); its runs planned from `planned_from`
    where given (`layer_names.stored_layers`). What an adapter's call splits within it
    (`split_held_groups`)."""
    from dew.nn.backbones.layer_names import group_layers, run_members, stacks, stored_layers

    shapes = jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(np.shape(leaf), leaf.dtype), thaw(variables))
    layered = jax.eval_shape(functools.partial(stored_layers, model, planned_from=planned_from), shapes)
    held: dict[tuple[tuple[str, ...], str], ProjectionGroup] = {}
    params = thaw(variables if held_in is None else held_in).get("params", {})
    for group, _ in _held_sites(model, layered):
        if not any(("params", *group.path, member) in targeted for member in group.members):
            continue
        at = next((index for index, key in enumerate(group.path)
                   if run_members(key) is not None and not stacks(key)), None)
        places = [group.path]
        member = None if at is None else run_members(group.path[at])
        if at is not None and member is not None:
            (prefix, (index, *_)), below = member, group.path[at + 1:]
            staged = _held_node(params, (*group.path[:at], "stages")) or {}
            places += [(*group.path[:at], "stages", name, *below) for name in staged
                       if index in (group_layers(name, prefix) or ())]
        for place in places:
            node = _held_node(params, place)
            if node is not None and isinstance(node.get(group.packed), Mapping):
                held.setdefault((place, group.packed), dataclasses.replace(group, path=place))
                break
    return tuple(held.values())


def _held_node(tree: Mapping, path: Sequence[str]) -> Mapping | None:
    """The node of `tree` at `path`, None where it holds none."""
    node: object = tree
    for name in path:
        node = node.get(name) if isinstance(node, Mapping) else None
    return node if isinstance(node, Mapping) else None


def split_held_groups(variables: Variables, groups: Sequence[ProjectionGroup]) -> Variables:
    """`variables` with each of `groups` split into its members where it lies (`targeted_groups`), each
    member's node joined by what the store holds of it apart (an adapter's factors), its leaves the packed
    ones' columns (`dew.quantization.split_columns`): traced, slices a program holds while it runs."""
    from dew.quantization import split_columns

    if not groups:
        return variables
    return _split(thaw(variables), groups, lambda leaf, widths: split_columns(leaf, widths))


def model_tree(model: nn.Module, variables: Variables, *, banks: bool = False,
               planned_from: Variables | None = None) -> Variables:
    """`variables` as the model's own tree, a trainer's split of it kept: each layer's weights under its own
    name (`layer_names.stored_layers`) and each group held packed split into its members (`unpacked`). What a
    reader by the model's own names reads of a loaded task's store, which holds each run its decode scans
    stacked by stage and its groups packed (`staged_owned`, `packed_owned`, row 14219): the shapes an adapter
    binds by (`dew.lora.layer_shapes`), a check of the weights a load holds (train 1536: a task's store read
    by its layers' names after theme 96 stacked it), and, with `banks`, an export's tensors, a banked store's
    runs and a stage-stacked one's read home a row at a time as they are written, a packed row split as it
    is read (`StoredRow.split`), so no run is held whole beside the store (row 14348;
    `dew.interop.pretrained.Pretrained.export`). A tree held so already is itself."""
    from dew.nn.backbones.layer_names import stored_layers

    layered = stored_layers(model, variables, banks=banks, lazily=banks, planned_from=planned_from)
    return unpacked(model, layered)


def inference_projections(model: nn.Module, variables: Variables) -> Variables:
    """`variables` with the groups `model` reads packed packed, as a new tree that leaves
    `variables` whole: what `packed_owned` holds of a tree it is given up."""
    whole = thaw(variables)
    groups = projection_groups(model, whole)
    frozen, flags = _frozen_packed(_frozen_leaves(variables), whole, groups)
    return _held_apart(pack_projections(whole, groups), frozen, {**_flags(variables), **flags})


type _Path = tuple[str, ...]


def _paths(variables: Variables, collection: str) -> frozenset[_Path]:
    """The paths of the leaves of `variables`' `collection` (`flatten_dict`), as `dew.batch.select`
    takes them."""
    return frozenset((collection, *path) for path in flatten_dict(variables.get(collection, {})))


def _flagged(variables: Variables) -> dict[_Path, np.ndarray]:
    """The flags `variables` hold (`PACKED_FROZEN`) by their paths."""
    return {(PACKED_FROZEN, *path): np.asarray(flags)
            for path, flags in flatten_dict(variables.get(PACKED_FROZEN, {})).items()
            if isinstance(flags, (np.ndarray, jax.Array))}


def _frozen_leaves(variables: Variables) -> frozenset[_Path]:
    """The leaves `variables` hold frozen (`dew.batch.freeze`), each at the path `thaw` moves it to,
    `("params", ...)`."""
    return frozenset(("params", *path[1:]) for path in _paths(variables, FROZEN))


def _frozen_packed(frozen: frozenset[_Path], whole: Variables, groups: Sequence[ProjectionGroup]
                   ) -> tuple[frozenset[_Path], dict[_Path, np.ndarray]]:
    """The leaves of `whole` (`thaw`n) held frozen once `groups` pack, `frozen` before, and the flags of
    the groups packed trained over frozen members (`PACKED_FROZEN`): a group whose members' leaves are
    all frozen packs into frozen leaves, and one some of whose members train into trained ones, its
    frozen members flagged."""
    flags: dict[_Path, np.ndarray] = {}
    if not frozen:
        return frozen, flags
    leaves = _paths(whole, "params")
    for group in groups:
        base = ("params", *group.path)
        members = [under(*base, member) for member in group.members]
        held = {path for path in frozen if any(member(path) for member in members)}
        if not held:
            continue
        frozen -= held
        within = {path for path in leaves if any(member(path) for member in members)}
        if held == within:
            frozen |= {(*base, group.packed, *path[len(base) + 1:]) for path in held}
            continue
        for rest in {path[len(base) + 1:] for path in within}:
            flags[(PACKED_FROZEN, *group.path, group.packed, *rest)] = np.asarray(
                [(*base, member, *rest) in held for member in group.members])
    return frozen, flags


def _frozen_split(variables: Variables, groups: Sequence[ProjectionGroup]) -> frozenset[_Path]:
    """The leaves held frozen once `groups` of `variables` split (`_split`): a frozen packed leaf's
    members are frozen, and a trained one's are those its flags name (`PACKED_FROZEN`), the rest
    trained."""
    frozen = _frozen_leaves(variables)
    flagged = _flagged(variables)
    for group in groups:
        base = ("params", *group.path)
        packed = (*base, group.packed)
        held = {path for path in frozen if under(*packed)(path)}
        frozen = (frozen - held) | {(*base, member, *path[len(packed):])
                                    for path in held for member in group.members}
        marks = (PACKED_FROZEN, *group.path, group.packed)
        for path, flags in flagged.items():
            if under(*marks)(path):
                frozen |= {(*base, member, *path[len(marks):])
                           for member, was in zip(group.members, flags, strict=True) if was}
    return frozen


def _flags(variables: Variables, groups: Sequence[ProjectionGroup] = ()) -> dict[_Path, np.ndarray]:
    """The flags `variables` hold (`PACKED_FROZEN`) but those of `groups`, which split."""
    marks = [under(PACKED_FROZEN, *group.path, group.packed) for group in groups]
    return {path: flags for path, flags in _flagged(variables).items()
            if not any(mark(path) for mark in marks)}


def _held_apart(variables: Variables, frozen: frozenset[_Path],
                flags: Mapping[_Path, np.ndarray] | None = None) -> Variables:
    """`variables`, one `params` collection (`thaw`), with the leaves at `frozen` in `FROZEN` again and
    `flags` beside (`PACKED_FROZEN`): the split `dew.batch.freeze` made, over a tree whose groups packed
    or split since."""
    if flags:
        variables = merge(variables, unflatten_dict(flags))
    if not frozen:
        return variables
    rest = {name: tree for name, tree in variables.items() if name != "params"}
    params = {"params": variables["params"]}
    held = {FROZEN: select(params, lambda path: path in frozen)["params"]}
    if frozen >= _paths(variables, "params"):
        return {**rest, **held}
    return {**rest, "params": select(params, lambda path: path not in frozen)["params"], **held}
