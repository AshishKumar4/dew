"""Build and place parameter banks for generation, one bank at a time.

A scanned run of identical layers reads each parameter as one array with
the layer axis in front; that stacked array is a bank, and one layer's
slice of it is a row. (`dew.nn.backbones.decoder_stack.StackView`
adapts banks to the `layers_N` subtrees a checkpoint stores.) This module
builds the banked store directly. It reads, stacks and places each bank
separately and releases that bank's rows before reading the next, so a
stack that does not fit in device memory is never held as separate layers
and as banks at the same time.

`Layout.host_parameters` puts banks in pinned host memory, and the stack
fetches them one layer at a time (`run_stack`). Everything else is placed
the way the trainer places a parameter. A `LayerBanks` source reads from a
run directory (`CheckpointBanks`), a tree in memory (`HeldBanks`) or local
HF safetensors (`SafetensorsBanks`). A source's `place` puts whole banks on
the mesh. `SafetensorsBanks.stream` leaves the decoder weights on disk
instead, and the prefetch loop reads them during execution.
"""

from __future__ import annotations

import dataclasses
import functools
import itertools
import math
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal, Protocol

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental.layout import Format, Layout as DeviceLayout
from jax.sharding import Mesh, NamedSharding, PartitionSpec, Sharding, make_single_device_sharding
from jax.typing import DTypeLike

from dew.batch import Variables, merge, without
from dew.nn.backbones.decoder_stack import DecoderBank
from dew.nn.backbones.layer_names import StoredRow, group_layers, layer_index, mapped_leaves
from dew.nn.hyper_connections import Carried
from dew.nn.kernels import options
from dew.nn.kernels.options import answering as program, owned_program
from dew.nn.protocols import BankedStacks

if TYPE_CHECKING:
    from dew.checkpoints import Checkpoints
    from dew.distributed.placement import Layout, MeshSpec, Placement


class LayerBanks(Protocol):
    """Serves a banked store's values, read one bank at a time.

    Paths are canonical below each collection, and a namespace selects a
    decoder inside a wrapper model. The memory a source needs to hold one
    bank depends on the source, and it bounds what a load costs. A source
    subclasses this class to inherit `place`, which builds a model's banked
    store from the source.
    """

    def shapes(self) -> Variables:
        """Return the whole store as `jax.ShapeDtypeStruct` leaves, one per layer."""
        ...

    def entry(self, placement: Placement) -> Variables:
        """Read the canonical leaves that `placement` selects, and only those."""
        ...

    def bank(self, layers: Sequence[int], placement: Placement, *,
             namespace: tuple[str, ...] = ()) -> Variables:
        """Return the bank of one run of `layers`, on the shardings or Formats in `placement`.

        The layers are stacked in order on a new leading axis; a run of one
        layer returns that layer's own subtree. A Format also sets a physical
        layout, which the source must preserve. The returned collections are
        local to `namespace`.
        """
        ...

    def place(self, model: BankedStacks, *, mesh: MeshSpec | Mesh | None = None,
              layout: Layout | None = None) -> Variables:
        """Build, from these weights, the banked store that `model`'s runs read.

        It waits for each bank's copies to finish before reading the next
        bank, so a load has one bank's transfers in flight and costs the store
        plus what this source holds. It does not donate or delete any of the
        source's arrays.

        `layout.host_parameters` may name only layers of the stack, because
        the stack fetches each layer when it reaches it. An embedding or head
        in host memory would be copied over whole and cost the device memory
        it was meant to save. A run whose layers the layout's patterns place
        differently is refused as well, because a bank is one array with one
        sharding. Both checks raise ValueError before anything is read.
        """
        return _stored(self, model, mesh, layout, self.entry, self.bank)


def _stored(source: LayerBanks, model: BankedStacks, mesh: MeshSpec | Mesh | None, layout: Layout | None,
            entry: Callable[[Placement], Variables], bank: Callable[..., Variables]) -> Variables:
    """`LayerBanks.place` of `source`. Resolve each bank's product representation and land its
    transfers before reading the next so a wide model never holds the whole packed store too."""
    from dew.interop.weights import for_products

    sites, shapes, _device_mesh, placement, entries = _bank_plan(model, source, mesh, layout)

    def loaded(site, first, count, _):
        target = _bank_placement(one_layer(placement, first, namespace=site.namespace),
                                 one_layer(shapes, first, namespace=site.namespace), stacked=count > 1)
        values = bank(range(first, first + count), target, namespace=site.namespace)
        return for_products(model, values)

    entry_values = jax.block_until_ready(for_products(model, entry(entries))) if entries else {}
    return merge(entry_values, assembled(sites, loaded))


def one_layer(variables: Variables, index: int, *, namespace: tuple[str, ...] = ()) -> Variables:
    """Return one layer's subtree per collection, local to its decoder namespace."""
    name = f"layers_{index}"
    local = in_namespace(variables, namespace) if namespace else variables
    return {collection: tree[name] for collection, tree in local.items() if name in tree}


def at_layer(subtrees: Variables, index: int, *, namespace: tuple[str, ...] = ()) -> Variables:
    """Place one layer's subtrees back under the canonical module namespace.

    The inverse of `one_layer`.
    """
    return at_namespace({collection: {f"layers_{index}": tree}
                         for collection, tree in subtrees.items()}, namespace)


def in_namespace(variables: Variables, namespace: tuple[str, ...]) -> Variables:
    """Read the same module namespace below each variables collection."""
    selected = {}
    for collection, tree in variables.items():
        for name in namespace:
            if not isinstance(tree, Mapping):
                raise ValueError(f"{collection}/{namespace} crosses a variable leaf")
            if name not in tree:
                break
            tree = tree[name]
        else:
            if not isinstance(tree, Mapping):
                raise ValueError(f"{collection}/{namespace} is not a module subtree")
            if tree:
                selected[collection] = tree
    return selected


def at_namespace(subtrees: Variables, namespace: tuple[str, ...]) -> Variables:
    """Place collection-local subtrees back under their canonical namespace."""
    collected = {}
    for collection, tree in subtrees.items():
        for name in reversed(namespace):
            tree = {name: tree}
        collected[collection] = tree
    return collected


@dataclasses.dataclass(frozen=True)
class HeldBanks(LayerBanks):
    """Serves banks from a variables tree already held in memory.

    `variables` is the tree that `model.init` or a loader produced, with one
    subtree per layer. The source borrows its arrays and never donates or
    deletes them, so the caller's tree stays usable. A load therefore holds
    the source and the growing banked store at once, which costs two copies
    of the model. Use `CheckpointBanks` for weights that do not fit twice.
    """

    variables: Variables

    def shapes(self) -> Variables:
        return jax.tree.map(
            lambda leaf: jax.ShapeDtypeStruct(jnp.shape(leaf), jnp.result_type(leaf)),
            self.variables)

    def entry(self, placement: Placement) -> Variables:
        return jax.device_put(narrowed(self.variables, placement), placement)

    def bank(self, layers: Sequence[int], placement: Placement, *,
             namespace: tuple[str, ...] = ()) -> Variables:
        rows = [one_layer(self.variables, index, namespace=namespace) for index in layers]
        if len(rows) == 1:
            return jax.device_put(rows[0], placement)

        def stacked(sharding: Sharding, *held: Variables) -> Variables:
            """One placed leaf's rows, or the box a drawn tree holds them in (`ExpertBox`), on a new first
            axis: those on devices where they lie (`stacked_bank`), shards no one host holds among them."""
            return jax.tree.map(lambda *leaves: stacked_bank(leaves, jax.ShapeDtypeStruct(
                (len(leaves), *jnp.shape(leaves[0])), jnp.result_type(leaves[0]), sharding=sharding)), *held)

        return jax.device_put(jax.tree.map(stacked, _on_device(placement), *rows), placement)


@dataclasses.dataclass(frozen=True)
class CheckpointBanks(LayerBanks):
    """Serves banks by restoring a run's published weights one bank at a time.

    With `ema`, the averaged copy is merged over the live weights, as
    `Checkpoints.variables` does, so a bank holds what the run publishes.
    `step` selects a checkpoint. When it is None, the source resolves it to
    the latest checkpoint once, when the source is built, so every bank of
    one load comes from the same checkpoint. A `directory` without a
    checkpoint raises FileNotFoundError.

    Each row is restored to device memory and written into its bank, placed
    where the store places it, before the next is read. So a load holds a
    bank and one row beside it, never the whole model twice: a stack of one
    run, a bank of every layer, would otherwise hold its rows beside it.
    """

    directory: str
    step: int | None = None
    ema: bool = False
    stored: Variables = dataclasses.field(init=False, repr=False, compare=False)
    """The shape and dtype trees the checkpoint at `step` holds, read once when the source is built."""

    def __post_init__(self):
        with self._reader() as checkpoints:
            # The newest step that holds a model where none is named, one kept for its model alone among them.
            step = checkpoints.pinned(self.step)
            object.__setattr__(self, "step", step)
            object.__setattr__(self, "stored", checkpoints.stored(step))

    def shapes(self) -> Variables:
        if self.ema and self.stored.get("ema") is None:
            raise ValueError("the run keeps no EMA; read the live weights with ema=False")
        return self.stored["variables"]

    def entry(self, placement: Placement) -> Variables:
        with self._reader() as checkpoints:
            return self._restored(checkpoints, placement)

    def bank(self, layers: Sequence[int], placement: Placement, *,
             namespace: tuple[str, ...] = ()) -> Variables:
        with self._reader() as checkpoints:
            return self._bank(checkpoints, layers, placement, namespace=namespace)

    def place(self, model: BankedStacks, *, mesh: MeshSpec | Mesh | None = None,
              layout: Layout | None = None) -> Variables:
        """`LayerBanks.place`, every entry and bank of the load read through one reader of the run, so the
        checkpoint's metadata is read once a load, not once a layer."""
        from dew.nn.sharding import boxed
        from dew.quantization import bank_axes

        with self._reader() as checkpoints:
            axes = bank_axes(checkpoints.boxed_axes(self.step), self.shapes())
            with boxed(axes):
                return _stored(self, model, mesh, layout, functools.partial(self._restored, checkpoints),
                               functools.partial(self._bank, checkpoints))

    def _reader(self) -> Checkpoints:
        from dew.checkpoints import Checkpoints

        return Checkpoints(self.directory)

    def _bank(self, checkpoints: Checkpoints, layers: Sequence[int], placement: Placement, *,
              namespace: tuple[str, ...] = ()) -> Variables:
        """`bank`, read through `checkpoints`."""
        if len(layers) == 1:
            return one_layer(self._restored(checkpoints, at_layer(placement, layers[0], namespace=namespace)),
                             layers[0], namespace=namespace)
        def row(index: int) -> Variables:
            return one_layer(self._restored(checkpoints, at_layer(_row_placement(placement), index,
                                                                  namespace=namespace)),
                             index, namespace=namespace)

        # The bank built in device memory, where the rows are, and donated to each write, so a row is all a
        # write holds beside it; then moved where the store places it, host memory alike.
        building = _on_device(placement)
        written = program(_written, donate_argnames=("bank",), out_shardings=building)
        held = row(layers[0])
        bank = written(program(_emptied, static_argnames=("count",), out_shardings=building)(
            held, count=len(layers)), held, 0)
        del held
        for at, index in enumerate(layers[1:], start=1):
            bank = written(bank, row(index), at)
        return jax.device_put(bank, placement)

    def _restored(self, checkpoints: Checkpoints, placement: Placement) -> Variables:
        """Restore the variables `placement` names onto its shardings through `checkpoints`, as every load
        of a run's variables restores them (`Checkpoints.materialized`)."""
        shapes = narrowed(self.shapes(), placement)
        template, placements = {"variables": shapes}, {"variables": narrowed(placement, shapes)}
        if self.ema:
            averaged = narrowed(self.stored["ema"], placement)
            if averaged:
                template["ema"], placements["ema"] = averaged, narrowed(placement, averaged)
        assert self.step is not None
        return checkpoints.materialized(template, placements, step=self.step)


@dataclasses.dataclass(frozen=True)
class DiskBankStats:
    """Cumulative host-read statistics of a `SafetensorsBanks` source, as its `stats()` returns them.

    `cache_bytes` is the size of the layers cached now. `hits` and `misses`
    count layer reads served from the cache and from disk, and `bytes_read`
    is the bytes read on misses. `read_seconds` is the time spent reading,
    which includes layout conversion and can overlap compute. `wait_seconds`
    is the time callers of `read` waited for a row.
    """

    cache_bytes: int
    hits: int
    misses: int
    bytes_read: int
    read_seconds: float
    wait_seconds: float


class SafetensorsBanks(LayerBanks):
    """Reads a local HF decoder checkpoint without materializing its layer stack.

    The checkpoint is a decoder, a media wrapper around one, or the native
    backbone a release with a separately stored readout describes (a slot
    decision release). It translates the weights as `Pretrained.load` does
    (`dew.interop.pretrained.native_backbone`), with its `SourceLeaf` recipes
    over read-only memory maps, including expert stacking, transposition and
    the cast to `param_dtype` (by default the checkpoint's dtype). Quantized
    checkpoints are refused, because their codec may dequantize the entire
    checkpoint before translation, which would break the memory bound below.

    The cache keeps complete layers in read order until `cache_bytes` is
    full, and holds them until `close`. A sequential decoder visits every
    layer for each token, so an LRU cache would evict every layer once the
    model is larger than the cache; keeping a fixed prefix of layers makes a
    partial cache useful. One read-ahead slot holds the next layer, even
    with a zero cache, unless `read_ahead` is False. Host memory for weights
    is bounded by `cache_bytes`, two rows and one leaf's conversion scratch.
    Embeddings, heads, a media wrapper's towers and projectors (read whole,
    as the wrapper's reader reads them) and the KV cache stay resident
    outside that bound, and the bound does not count the kernel's page cache.

    Keep the source open and its files unchanged until all executions
    finish, because a compiled callback cannot read a closed source.
    """

    def __init__(self, directory: str | Path, *, cache_bytes: int = 0,
                 param_dtype: DTypeLike | Literal["auto"] = "auto", read_ahead: bool = True):
        from dew.interop.pretrained import native_backbone
        from dew.registry import dtype_name

        if cache_bytes < 0:
            raise ValueError("cache_bytes must be nonnegative")
        config, self._variables = native_backbone(
            directory, param_dtype="auto" if param_dtype == "auto" else dtype_name(param_dtype))
        self.config: Mapping[str, object] = MappingProxyType(config)
        self._shapes = jax.tree.map(
            lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype), self._variables
        )
        self.cache_limit = cache_bytes
        self.read_ahead = read_ahead
        self._cache: dict[tuple[tuple[str, ...], int], Variables] = {}
        self._cache_bytes = self._hits = self._misses = self._bytes_read = 0
        self._read_seconds = self._wait_seconds = 0.0
        self._lock = threading.Lock()
        self._requests = threading.Lock()
        self._reader = ThreadPoolExecutor(max_workers=1, thread_name_prefix="dew-disk-bank")
        self._pending: tuple[tuple[tuple[str, ...], int], Future[Variables]] | None = None
        self._closed = False

    def __enter__(self) -> SafetensorsBanks:
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def close(self) -> None:
        with self._requests:
            if self._closed:
                return
            self._closed = True
            self._reader.shutdown(wait=True)
            self._pending = None
            with self._lock:
                self._cache.clear()
                self._cache_bytes = 0
            self._variables = {}

    def stats(self) -> DiskBankStats:
        with self._lock:
            return DiskBankStats(self._cache_bytes, self._hits, self._misses, self._bytes_read,
                                 self._read_seconds, self._wait_seconds)

    def shapes(self) -> Variables:
        return self._shapes

    def layer_bytes(self, index: int, *, namespace: tuple[str, ...] = ()) -> int:
        """The bytes layer `index`'s leaves hold, for a caller sizing the layers it keeps on a device."""
        return sum(math.prod(leaf.shape) * np.dtype(leaf.dtype).itemsize
                   for leaf in jax.tree.leaves(one_layer(self._shapes, index, namespace=namespace)))

    def entry(self, placement: Placement) -> Variables:
        with self._requests:
            self._check_open()
            return self._placed(narrowed(self._variables, placement), placement)

    @staticmethod
    def _placed(variables: Variables, placement: Placement) -> Variables:
        from dew.distributed.host import place_leaf

        return jax.tree.map(place_leaf, variables, placement)

    def bank(self, layers: Sequence[int], placement: Placement, *,
             namespace: tuple[str, ...] = ()) -> Variables:
        if len(layers) == 1:
            with self._requests:
                self._check_open()
                row = narrowed(one_layer(self._variables, layers[0], namespace=namespace), placement)
                return self._placed(row, placement)
        rows = [self.read(index, namespace=namespace) for index in layers]
        bank = jax.tree.map(lambda *leaves: np.stack(leaves), *rows)
        return jax.device_put(bank, placement)

    def stream(self, model: BankedStacks, *, mesh: MeshSpec | Mesh | None = None,
               layout: Layout | None = None) -> Variables:
        """Return variables whose decoder layers the banked inference loop reads from disk, on one device.

        Only the non-decoder leaves are loaded now. Each declared run gets a
        static `StreamedBank` handle in the runtime-only `streaming`
        collection, and the stack's prefetch, which holds two rows at a time,
        calls it during execution.

        This works for single-device inference only. A mesh of more than one
        device, host placement in `layout`, or a stack run unrolled (under
        `generation.chosen(layer_scan="plain")`) raises ValueError before any
        weight is loaded. The host callback needs the CPU backend beside the
        accelerator, so set
        `JAX_PLATFORMS=cuda,cpu` if you set platforms explicitly. Keep this
        source open until executions complete.
        """
        sites, _shapes, device_mesh, placement, entries = _bank_plan(model, self, mesh, layout)
        if device_mesh.size != 1:
            raise ValueError("disk streaming requires a single-device mesh")
        if any(not site.scanned for site in sites):
            raise ValueError("disk streaming reads a scanned stack's runs for bounded device prefetch; this "
                             "one runs unrolled (layer_scan='plain'): stream it naming no layer_scan")
        if any(sharding.memory_kind != "device" for sharding in jax.tree.leaves(placement)):
            raise ValueError(
                "disk streaming uses its own bounded host cache; leave layout host placement empty")
        device = make_single_device_sharding(device_mesh.devices.flat[0])
        handles: Variables = {}
        for site in sites:
            groups = site.view.groups
            local = {
                name: {
                    "bank": StreamedBank(
                        self,
                        first,
                        count,
                        site.namespace,
                        device,
                        groups[index + 1][0] if index + 1 < len(groups) else groups[0][0],
                    )
                }
                for index, ((first, count), name)
                in enumerate(zip(groups, site.view.bank_names(), strict=True))
            }
            handles = merge(handles, at_namespace({"streaming": local}, site.namespace))
        entries = jax.block_until_ready(self.entry(entries)) if entries else {}
        return merge(entries, handles)

    def read(self, index: int, *, namespace: tuple[str, ...] = (),
             following: int | None = None) -> Variables:
        """Read the row of layer `index` and start reading the `following` layer before returning.

        The read-ahead happens only when `following` is given and the
        source's `read_ahead` is on. Reads from executions that share this
        source run one at a time. A pending read-ahead finishes before a
        different request is served, so concurrent calls cannot build up an
        unbounded queue of rows.
        """
        key = (namespace, index)
        with self._requests:
            self._check_open()
            started = time.perf_counter()
            pending, self._pending = self._pending, None
            if pending is not None:
                row = pending[1].result()
                if pending[0] != key:
                    del row
                    row = self._read(key)
            else:
                row = self._read(key)
            with self._lock:
                self._wait_seconds += time.perf_counter() - started
            if self.read_ahead and following is not None:
                next_key = (namespace, following)
                self._pending = (next_key, self._reader.submit(self._read, next_key))
            return row

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("the safetensors bank source is closed")

    def _read(self, key: tuple[tuple[str, ...], int]) -> Variables:
        from dew.distributed.pages import evict
        from dew.interop.streaming import SourceLeaf

        with self._lock:
            if key in self._cache:
                self._hits += 1
                return self._cache[key]
        started = time.perf_counter()
        namespace, index = key
        stored = one_layer(self._variables, index, namespace=namespace)
        if not stored:
            raise ValueError(f"no layer {index} at namespace {namespace}")

        def read_leaf(leaf):
            try:
                values = leaf.read() if isinstance(leaf, SourceLeaf) else np.asarray(leaf)
                # A transposed, cast or stacked SourceLeaf already owns its
                # C-ordered allocation. Only a borrowed mapped view needs a
                # private copy before its file pages are released.
                if not values.flags.owndata or not values.flags.c_contiguous:
                    values = np.array(values, copy=True, order="C")
                values.setflags(write=False)
                return values
            finally:
                leaf.release() if isinstance(leaf, SourceLeaf) else evict(leaf)

        with jax.profiler.TraceAnnotation("SSD bank read", layer=index):
            row = jax.tree.map(read_leaf, stored)
        size = sum(leaf.nbytes for leaf in jax.tree.leaves(row))
        with self._lock:
            self._misses += 1
            self._bytes_read += size
            self._read_seconds += time.perf_counter() - started
            if self._cache_bytes + size <= self.cache_limit:
                self._cache[key] = row
                self._cache_bytes += size
        return row


@jax.tree_util.register_static
@dataclasses.dataclass(frozen=True, eq=False)
class StreamedBank:
    """Fetches one run's layers from a `SafetensorsBanks` source during execution.

    It is a runtime-only handle, with no parameter buffer and no serialized
    model field. The handle is a static pytree node compared by identity, so
    changing the source retraces and changing the tokens does not. The
    callback has side effects, so JAX neither folds it at trace time nor
    skips it when an executable is reused.
    """

    source: SafetensorsBanks
    first: int
    count: int
    namespace: tuple[str, ...]
    device: Sharding
    following: int | None

    def shapes(self) -> Variables:
        return one_layer(self.source.shapes(), self.first, namespace=self.namespace)

    def fetch(self, index, dependency) -> Variables:
        from jax.experimental import io_callback

        def read(offset, _dependency):
            position = self.first + int(offset)
            following = position + 1 if int(offset) + 1 < self.count else self.following
            return self.source.read(position, namespace=self.namespace, following=following)

        # Only a scalar is copied to the host. Its data dependence orders a
        # fetch after the preceding layer, while allowing this layer's
        # compute to overlap the next host read and device transfer.
        hidden = dependency.streams if isinstance(dependency, Carried) else dependency
        with jax.named_scope("ssd_bank_fetch"):
            # A 64-bit leaf crosses as it is: JAX narrows a callback's results by the x64 setting of the
            # thread that traced it, not of the XLA worker that runs it (jax post65, ledger 2467).
            return io_callback(read, self.shapes(), index, hidden.reshape(-1)[0], sharding=self.device,
                               ordered=True)


def bank_sharding(row: NamedSharding, *, memory_kind: str | None) -> NamedSharding:
    """A bank's sharding from one of its rows': the layer axis in front and
    unsharded, the row's own axes after it, in `memory_kind`."""
    from dew.nn.sharding import prefix_whole

    return prefix_whole(row, memory_kind=memory_kind, keep_memory=False)


def row_sharding(bank: NamedSharding, *, memory_kind: str | None = None) -> NamedSharding:
    """One row's sharding out of a bank's (`bank_sharding`): the layer axis dropped, in
    `memory_kind`, the bank's own memory when None."""
    from dew.nn.sharding import drop_leading

    return drop_leading(bank, memory_kind=memory_kind)


def spread(tree: Mapping, rows=lambda leaf, count: [leaf[offset] for offset in range(count)]) -> dict:
    """`tree` with every run's bank spread back over its layers: a mapping under
    a run's name, `layers_3_7`, as `layers_3` through `layers_7`, each leaf's
    rows the `count` that `rows(leaf, count)` cuts it into (an array's slices,
    a shape's with its layer axis dropped), beside the leaves a layer holds
    on its own. Each leaf is cut once, so `rows` may release the bank as it
    goes and the base is held twice for one leaf at most.

    A CPU-owned training run stores its frozen collection banked
    (`banked`, its inverse); this is the layer view every reader
    keyed by `layers_N`, a placement or a model, takes of it.
    """
    spread_tree = {}
    for name, value in tree.items():
        layers = group_layers(name) if isinstance(value, Mapping) else None
        if layers is None or len(layers) == 1:
            held = spread(value, rows) if isinstance(value, Mapping) and layers is None else value
            spread_tree[name] = merge(spread_tree.get(name, {}), held) if isinstance(held, Mapping) else held
            continue
        count = len(layers)
        cut = jax.tree.map(lambda leaf, count=count: tuple(rows(leaf, count)), value)
        for offset, index in enumerate(layers):
            row = jax.tree.map(lambda held, offset=offset: held[offset], cut,
                               is_leaf=lambda node: isinstance(node, tuple))
            spread_tree[f"layers_{index}"] = merge(spread_tree.get(f"layers_{index}", {}), row)
    return spread_tree


def banked(tree, sites, stack, release=None):
    """Replace a scanned run's per-layer rows with one stacked bank: `spread`'s inverse, over the view's
    own runs and bank names (`StackView.bank_names`), as `assembled` reads them.

    `tree` is a frozen collection keyed per layer. Every leaf that all rows
    of a run hold moves under the run's bank name, stacked by
    `stack(rows, path)`. Arrays stack into one bank, shapes into one shape,
    shardings into the bank's. A leaf only some rows hold stays per layer, as
    does every run of one, and `run_stack` stacks those with the moving rows
    at each snapshot.

    `stack` is called with the rows and `path`, the bank leaf's keys from the
    root, so a caller can place each bank as it makes it. A frozen bank then
    exists once, from the moment it is placed, rather than as its rows in
    pinned memory and a stacked copy beside them, which for a stack that
    fills the host is the second copy that does not fit.

    `release(namespace, index, keys, row)` is told each row leaf the bank
    replaced, and its row of the bank (`StoredRow`, a record's leaves each
    one), read only as it is read. The tree the rows came from can then hold
    the row where it was, of the row's shape, and let the row go: the bank
    is held once.
    """
    tree = dict(tree)
    for site in sites:
        local = tree
        for component in site.namespace:
            if not isinstance(local.get(component), Mapping):
                local = None
                break
            local[component] = dict(local[component])
            local = local[component]
        if local is None:
            continue
        for (first, count), name in zip(site.view.groups, site.view.bank_names(), strict=True):
            if count == 1:
                continue
            held = [local.get(f"layers_{first + offset}") for offset in range(count)]
            if not all(isinstance(row, Mapping) for row in held):
                continue
            rows = [dict(row) for row in held if isinstance(row, Mapping)]
            # Each value a row's mappings hold (`mapped_leaves`), a record's fields stacking one at a time
            # into the bank's record.
            leaves = [dict(mapped_leaves(row)) for row in rows]
            shared = set(leaves[0]).intersection(*leaves[1:])
            if not shared:
                continue
            bank = local.setdefault(name, {})
            for keys in sorted(shared):
                node = bank
                for key in keys[:-1]:
                    node = node.setdefault(key, {})
                path = (*site.namespace, name, *keys)
                node[keys[-1]] = jax.tree.map(lambda *fields, path=path: stack(list(fields), path),
                                              *(held[keys] for held in leaves))
                for offset, row in enumerate(rows):
                    _dropped(row, keys)
                    if release is not None:
                        release(site.namespace, first + offset, keys, jax.tree.map(
                            lambda leaf, at=offset: StoredRow(leaf, (at,)), node[keys[-1]]))
            for offset, row in enumerate(rows):
                layer = f"layers_{first + offset}"
                if row:
                    local[layer] = row
                else:
                    del local[layer]
    return tree


def without_banks(variables, sites):
    """Return `variables` without the banks a scanned run stores under its name."""
    banks = [(*site.namespace, name) for site in sites
             for (first, count), name in zip(site.view.groups, site.view.bank_names(), strict=True)
             if count > 1]
    return {collection: without(tree, banks) for collection, tree in variables.items()}


def _dropped(tree, keys):
    """Delete the leaf at `keys` from `tree`, and any node that emptied with it."""
    node, parents = tree, []
    for key in keys[:-1]:
        parents.append((node, key))
        # The copy is written into the parent before the walk moves on; a
        # chained assignment would bind `node` first and write into the copy.
        child = dict(node[key])
        node[key] = child
        node = child
    del node[keys[-1]]
    for parent, key in reversed(parents):
        if parent[key]:
            break
        del parent[key]


def _replaced(tree, namespace, subtrees):
    """`tree` with each collection's namespace subtree replaced, spines copied."""
    replaced = dict(tree)
    for collection, subtree in subtrees.items():
        if not namespace:
            replaced[collection] = subtree
            continue
        spine = dict(replaced[collection])
        replaced[collection] = spine
        node = spine
        for name in namespace[:-1]:
            node[name] = dict(node[name])
            node = node[name]
        node[namespace[-1]] = subtree
    return replaced


def logical(tree, sites):
    """Put every declared stack's banks back under their stored `layers_N` paths (`StackView.unstack`):
    a host step's gradient read in the store's own layout."""
    for site in sites:
        local = in_namespace(tree, site.namespace)
        if local:
            tree = _replaced(tree, site.namespace, site.view.unstack(local))
    return tree


def shape_rows(leaf: jax.ShapeDtypeStruct, count: int) -> list[jax.ShapeDtypeStruct]:
    """A bank's shape cut into its rows' (`spread`): the layer axis dropped."""
    return [jax.ShapeDtypeStruct(leaf.shape[1:], leaf.dtype)] * count


def placed_rows(bank: jax.Array, count: int) -> tuple[jax.Array, ...]:
    """A restored bank cut into its rows (`spread`), each where the bank's row
    sharding places it, in the bank's memory, and the bank deleted after."""
    sharding = bank.sharding
    assert isinstance(sharding, NamedSharding), "a restored bank is placed by a layout's NamedSharding"
    cut = program(_cut, static_argnames="count",
                  out_shardings=(row_sharding(sharding),) * count)(bank, count=count)
    bank.delete()
    return cut


# The programs a load runs are module functions, so `jax.jit` of one with the
# same shardings again reuses its trace and executable, where a lambda is a
# new function each call and traces and compiles anew.


def _cut(bank: jax.Array, *, count: int) -> tuple[jax.Array, ...]:
    """A bank's `count` rows (`placed_rows`)."""
    return tuple(bank[offset] for offset in range(count))


def banked_placement(tree: Mapping, rows: Mapping) -> dict:
    """The placement of `tree`, which may hold banks, from `rows`, the placement of
    its `spread` view: a bank's leaf is its first layer's (`bank_sharding`)."""
    return stacked_like(tree, rows, lambda shardings, _: bank_sharding(shardings[0],
                                                                       memory_kind=shardings[0].memory_kind))


def stacked_like(tree: Mapping, rows: Mapping, stack) -> dict:
    """`tree`'s form, which may hold banks, of `rows`, a tree of its `spread` view's: each bank's leaf
    `stack(leaves, leaf)` of its layers' leaves in their order, beside `tree`'s leaf, every other entry
    `rows`' own (`spread`'s inverse: a bank's placement, a restore's rows an earlier Dew stored on their
    layers)."""
    made = {}
    for name, value in tree.items():
        layers = group_layers(name) if isinstance(value, Mapping) else None
        if layers is not None and len(layers) > 1:
            held = [narrowed(rows[f"layers_{index}"], value) for index in layers]
            made[name] = jax.tree.map(lambda leaf, *leaves: stack(list(leaves), leaf), value, *held)
        elif isinstance(value, Mapping):
            made[name] = stacked_like(value, rows[name], stack)
        else:
            made[name] = rows[name]
    return made


def stacked_bank(rows: Sequence, bank):
    """`rows`, a bank's layers in order, stacked into the bank `bank` describes (`layered_banks`), where it
    lies: host rows on the host, rows on devices where they lie (`placed_stack`)."""
    sharding = getattr(bank, "sharding", None)
    if sharding is None or not all(isinstance(row, jax.Array) for row in rows):
        return np.stack([np.asarray(row) for row in rows])
    return placed_stack(rows, sharding)


def placed_stack(rows: Sequence[jax.Array], sharding: NamedSharding,
                 shape: tuple[int, ...] | None = None) -> jax.Array:
    """`rows`, a bank's layers a placed run left on its devices (a restore's placed read, a frozen model a
    pool's fit placed, whose shards no one host holds), stacked where they lie on leading axes of `shape`
    (one of their count where None): one program at the bank's `sharding`, each device stacking the rows'
    shards it holds. Rows a run placed on another mesh than the bank's (a teacher trained on another device
    than the fit it seeds, or its devices in another order) are laid first on the devices that hold their part
    of the bank alone (`owned_row`), then stacked there (`owned_stack`), the donor's own rows as they are."""
    shape = (len(rows),) if shape is None else shape
    if any(not isinstance(row.sharding, NamedSharding) or row.sharding.mesh != sharding.mesh for row in rows):
        return owned_stack([owned_row(row, number, sharding, shape) for number, row in enumerate(rows)],
                           sharding, shape)
    return owned_program(functools.partial(_stacked, shape=shape), out_shardings=sharding)(*rows)


def owned_stack(rows: Sequence[jax.Array], sharding: NamedSharding, shape: tuple[int, ...], *,
                donated: bool = False) -> jax.Array:
    """`rows`, each on the devices that hold its part of the bank `sharding` places alone (`owned_row`, or a
    checkpoint's read onto its stage's), stacked into that bank, its leading axes `shape`: each block those
    are split into (`_blocks`), a stage's rows, stacked on that block's devices by one program (`restack`),
    and the blocks' pieces made one array, their buffers its shards. No device holds another block's rows: a
    row laid on the whole mesh, the split dropped, took every stage's memory for each stage's rows (row
    20834). Rows `donated`, the caller's alone, are given up as each block is stacked, whichever of their
    buffers its piece takes; any other's stay its own."""
    from dew.distributed.host import released
    from dew.nn.sharding import prefix_whole

    # On a block's devices, outside the caller's mesh, which refuses an array on devices it holds not.
    with jax.set_mesh(None):
        pieces = []
        for numbers, owned in _blocks(sharding, shape):
            held = [rows[number] for number in numbers.flat]
            pieces.append(restack(prefix_whole(owned, len(shape)), donated=donated)(
                held, leading=numbers.shape))
            if donated:
                released(held)
    # A process on none of the bank's devices holds none of its shards, whose dtype it states (row 10780).
    return jax.make_array_from_single_device_arrays(
        (*shape, *rows[0].shape), sharding,
        [shard.data for piece in pieces for shard in piece.addressable_shards], dtype=rows[0].dtype)


def restack(piece: NamedSharding, *, donated: bool):
    """The program `owned_stack` stacks a block's rows by into its `piece` of the bank, the rows given up to
    it where `donated`: a restore's, which its save compiles ahead (`training.stages._stacked_ahead`)."""
    return options.program(_stacked_piece, static_argnames="leading",
                           donate_argnums=(0,) if donated else (), out_shardings=piece)


def _stacked_piece(rows: list[jax.Array], *, leading: tuple[int, ...]) -> jax.Array:
    """A block's rows as its piece of the bank, `[*leading, ...]`."""
    return _stacked(*rows, shape=leading)


def owned_row(row: jax.Array, number: int, target: NamedSharding, shape: tuple[int, ...]) -> jax.Array:
    """`row`, row `number` of a bank of leading `shape` at `target`, laid in its own memory on the devices
    that hold its part of the bank alone (`_blocks`), so a bank stacked by stage moves a row to its own
    stage's devices only, where each holds the part of it its shard of the bank reads
    (`StackedRows.read`)."""
    from dew.distributed.host import place_leaf

    owned = next(owned for numbers, owned in _blocks(target, shape) if number in numbers)
    laid = NamedSharding(owned.mesh, owned.spec, memory_kind=row.sharding.memory_kind)
    return row if row.sharding.is_equivalent_to(laid, row.ndim) else place_leaf(row, laid)


@functools.cache
def _blocks(target: NamedSharding, shape: tuple[int, ...]) -> tuple[tuple[np.ndarray, NamedSharding], ...]:
    """The rows of a bank of leading `shape` at `target` that the same devices hold, a block of them at a time
    in the bank's order: their numbers, in the block's own leading shape, and where each lies as the bank lays
    its rows (`drop_leading`), on that block's devices alone. Both are read of one map, the part of the
    leading axes each device holds (`regions`): cut along the first axis alone, a block took rows the second
    axis splits onto other devices (row 21012), and a second map of the devices could place them apart from
    it (row 21054)."""
    from dew.distributed.regions import regions
    from dew.mesh import spec_partitions
    from dew.nn.sharding import drop_leading

    mesh, numbers = target.mesh, np.arange(math.prod(shape)).reshape(shape)
    assert isinstance(mesh, Mesh), "a bank is placed on a mesh of devices"
    leading = NamedSharding(mesh, PartitionSpec(*spec_partitions(target.spec, len(shape))[:len(shape)]))
    parts = regions(leading, shape)
    blocks = []
    for part in sorted(set(parts.values())):
        # The devices of a block are a mesh of their own: some places along each axis, by all the others.
        held = np.vectorize(lambda device, part=part: parts[device] == part)(mesh.devices)
        places = [np.flatnonzero(held.any(axis=tuple(np.delete(np.arange(held.ndim), axis))))
                  for axis in range(held.ndim)]
        owning = Mesh(mesh.devices[np.ix_(*places)], mesh.axis_names, axis_types=mesh.axis_types)
        blocks.append((numbers[tuple(slice(*along) for along in part)],
                       drop_leading(NamedSharding(owning, target.spec, memory_kind=target.memory_kind),
                                    len(shape))))
    return tuple(blocks)


def _stacked(*rows: jax.Array, shape: tuple[int, ...]) -> jax.Array:
    """`rows` as one array, its leading axes `shape`."""
    return jnp.stack(rows).reshape((*shape, *rows[0].shape))


def narrowed(tree: Mapping, selection: Mapping) -> dict:
    """Return the leaf-level intersection of `tree` and `selection`, paths kept."""
    collected = {}
    for name, selected in selection.items():
        if name not in tree:
            continue
        value = tree[name]
        if isinstance(selected, Mapping):
            if not isinstance(value, Mapping):
                raise ValueError(f"selection descends through leaf {name!r}")
            value = narrowed(value, selected)
            if not value and selected:
                continue
        elif isinstance(value, Mapping):
            raise ValueError(f"selection treats subtree {name!r} as a leaf")
        collected[name] = value
    return collected


def _emptied(row: Variables, count: int) -> Variables:
    """A bank of `count` layers like `row`, zero, which `_written` fills a row at a time."""
    return jax.tree.map(lambda leaf: jnp.zeros((count, *leaf.shape), leaf.dtype), row)


def _written(bank: Variables, row: Variables, at: jax.Array) -> Variables:
    """`bank` with `row` as its layer `at`."""
    return jax.tree.map(lambda stack, leaf: jax.lax.dynamic_update_index_in_dim(stack, leaf, at, 0),
                        bank, row)


def _on_device(placement: Placement) -> Placement:
    """A bank's placement in device memory, where its rows are written into it (`_written`)."""
    def device(target):
        sharding = target.sharding if isinstance(target, Format) else target
        assert isinstance(sharding, NamedSharding)
        return sharding.with_memory_kind("device")

    return jax.tree.map(device, placement)


def _row_placement(placement: Placement) -> Placement:
    """Return one layer's shardings out of a bank's: the layer axis dropped, in device
    memory, which is where the rows a bank is stacked out of are read."""
    def row(target):
        sharding = target.sharding if isinstance(target, Format) else target
        assert isinstance(sharding, NamedSharding)
        return row_sharding(sharding, memory_kind="device")

    return jax.tree.map(row, placement)


def _bank_placement(placement: Placement, shapes: Variables, stacked: bool) -> Placement:
    """A bank's logical placement and, on a TPU host, layer-major storage."""
    if not stacked:
        return placement

    def place(sharding, shape):
        bank = bank_sharding(sharding, memory_kind=sharding.memory_kind)
        if bank.memory_kind == "pinned_host" and next(iter(bank.device_set)).platform == "tpu":
            # A minor layer axis can change TPU tile shape when sliced,
            # making the host-to-device copy halt even before its squeeze.
            return Format(DeviceLayout(major_to_minor=tuple(range(len(shape.shape) + 1))), bank)
        return bank

    return jax.tree.map(place, placement, shapes)


def bank_sites(model: BankedStacks, store: Variables) -> tuple[DecoderBank, ...]:
    """Return the model's declared stacks over `store`, the variables (or their shapes) the banks are
    drawn from, deduplicated by root and canonical namespace (`DecoderBank.root`).

    Two readers of one physical scope declare the same site, so a shared
    decoder is packed once. Conflicting views of a namespace, overlapping
    layer ownership and staged or already banked views are refused here,
    before any value is read.
    """
    owners: dict[tuple[tuple[str, ...], tuple[str, ...]], DecoderBank] = {}
    for site in model.bank_sites(store):
        if any(not isinstance(name, str) or not name or "/" in name for name in site.namespace):
            raise ValueError("decoder namespaces must contain nonempty module names")
        previous = owners.get((site.root, site.namespace))
        if previous is not None and previous.view != site.view:
            raise ValueError(f"conflicting decoder views at namespace {site.namespace}")
        owners[site.root, site.namespace] = site
    if not owners:
        raise ValueError("a banked store requires a declared decoder bank owner")
    paths = []
    for site in owners.values():
        if site.view.stages != 1 or site.view.banked:
            raise ValueError("bank sources require a logical, unstaged StackView")
        for first, count in site.view.groups:
            if first < 0 or count < 1:
                raise ValueError("decoder bank groups require nonnegative starts and positive lengths")
            paths.extend((*site.root, *site.namespace, f"layers_{index}")
                         for index in range(first, first + count))
    ordered = sorted(paths)
    if any(right[:len(left)] == left for left, right in itertools.pairwise(ordered)):
        raise ValueError("declared decoder banks overlap in their canonical layer ownership")
    return tuple(owners.values())


def assembled(sites: Sequence[DecoderBank],
              bank: Callable[[DecoderBank, int, int, str], Variables | None]) -> dict[str, dict]:
    """The banked store `sites` declare, one bank at a time: each site's groups in its stack's
    order, `bank(site, first, count, name)` the bank named `name` of a group's `count` layers from
    `first` (None for a group with nothing to hold), its copies landed (`block_until_ready`) before
    the next is read, so a load has one bank's transfers in flight, and its collections set under
    the site's namespace by that name. A source's whole banks (`LayerBanks.place`) and training's
    snapshot of its state (`HostExecution.snapshot`) both assemble through it, each with its own
    source and stacking."""
    store: dict[str, dict] = {}
    for site in sites:
        for (first, count), name in zip(site.view.groups, site.view.bank_names(), strict=True):
            held = bank(site, first, count, name)
            if held is None:
                continue
            for collection, tree in jax.block_until_ready(held).items():
                branch = store.setdefault(collection, {})
                for component in site.namespace:
                    branch = branch.setdefault(component, {})
                branch[name] = tree
    return store


def entry_tree(variables: Variables, sites: Sequence[DecoderBank]) -> Variables:
    """Return the leaf complement of declared decoder layers and their runs' banks,
    including nested media."""
    layers = {(*site.namespace, f"layers_{index}") for site in sites
              for first, count in site.view.groups for index in range(first, first + count)}
    layers.update((*site.namespace, name) for site in sites for name in site.view.bank_names())

    def outside(tree: Mapping, path: tuple[str, ...]) -> dict:
        collected = {}
        for name, value in tree.items():
            current = (*path, name)
            if current in layers:
                continue
            if isinstance(value, Mapping):
                value = outside(value, current)
                if not value:
                    continue
            collected[name] = value
        return collected

    return {collection: held for collection, tree in variables.items()
            if (held := outside(tree, ()))}


def _check_shapes(shapes: Variables, site: DecoderBank) -> None:
    local = in_namespace(shapes, site.namespace)
    expected = {index for first, count in site.view.groups for index in range(first, first + count)}
    observed = {index for tree in local.values() for name in tree
                if (index := layer_index(name)) is not None}
    if observed != expected:
        raise ValueError(f"namespace {site.namespace} holds layers {sorted(observed)}; "
                         f"the decoder declares {sorted(expected)}")

    def signature(row):
        return {jax.tree_util.keystr(path): (leaf.shape, str(leaf.dtype))
                for path, leaf in jax.tree_util.tree_flatten_with_path(row)[0]}

    for first, count in site.view.groups:
        reference = signature(one_layer(local, first))
        for index in range(first + 1, first + count):
            if signature(one_layer(local, index)) != reference:
                raise ValueError(f"namespace {site.namespace} layers {first} and {index} "
                                 "must have identical leaf paths, shapes and dtypes within one bank")

def _bank_plan(model: BankedStacks, source: LayerBanks, mesh: MeshSpec | Mesh | None,
               layout: Layout | None):
    """Validate canonical ownership and placement before either loader reads a value."""
    from dew.distributed.placement import (
        Layout as DefaultLayout,
        MeshSpec as DefaultMesh,
        device_mesh as resolve_mesh,
    )

    shapes = source.shapes()
    # A source banks the stacks of the model it places; a nested model's (`DecoderBank.root`, a
    # distillation's frozen teacher, which training's host execution banks) it reads as entries.
    sites = tuple(site for site in bank_sites(model, shapes) if not site.root)
    for site in sites:
        _check_shapes(shapes, site)
    device_mesh = resolve_mesh(DefaultMesh() if mesh is None else mesh)
    chosen = DefaultLayout() if layout is None else layout
    placement = chosen.offloaded(device_mesh, shapes)
    chosen.check(shapes, placement, device_mesh)
    entries = entry_tree(placement, sites)
    outside = [jax.tree_util.keystr(path) for path, sharding in
               jax.tree_util.tree_flatten_with_path(entries)[0] if sharding.memory_kind == "pinned_host"]
    if outside:
        raise ValueError(f"host_parameters selected {outside}, which the layer stack does not fetch; "
                         "select declared decoder layers and keep embeddings, heads and media resident")
    for site in sites:
        _check_consumers(in_namespace(placement, site.namespace), site.view.groups)

    return sites, shapes, device_mesh, placement, entries


def _places(subtree) -> dict[str, tuple[str, str]]:
    """Return where each leaf of one layer goes, by its path inside the layer: the
    memory kind and the spec, which is what a bank has to hold in common."""
    leaves, _ = jax.tree_util.tree_flatten_with_path(subtree)
    return {jax.tree_util.keystr(path): (str(sharding.memory_kind), str(sharding.spec))
            for path, sharding in leaves}


def _check_consumers(placement: Placement, groups: Sequence[tuple[int, int]]) -> None:
    """Require corresponding leaves of one bank's layers to agree on memory
    kind and spec, since a bank stacks them into one array with one sharding."""

    for collection, tree in placement.items():
        for first, count in groups:
            held = [index for index in range(first, first + count)
                    if f"layers_{index}" in tree]
            if len(held) < 2:
                continue
            reference = _places(tree[f"layers_{held[0]}"])
            for index in held[1:]:
                places = _places(tree[f"layers_{index}"])
                differing = sorted(
                    path for path in set(reference) | set(places)
                    if reference.get(path) != places.get(path))
                if differing:
                    first_path = differing[0]
                    raise ValueError(
                        f"layers {first} to {first + count - 1} are one run, so one "
                        f"bank per leaf and one memory space and spec per bank, and "
                        f"{collection} layer {held[0]} and layer {index} disagree "
                        f"about {len(differing)} of them. {first_path} is "
                        f"{reference.get(first_path)} in layer {held[0]} and "
                        f"{places.get(first_path)} in layer {index}. Select whole "
                        f"runs, or set bank_layers so the runs follow the selection")


__all__ = [
    "CheckpointBanks",
    "DiskBankStats",
    "HeldBanks",
    "LayerBanks",
    "SafetensorsBanks",
    "StreamedBank",
]
