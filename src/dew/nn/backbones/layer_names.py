"""The module names of a decoder stack's layers: a single layer's `layers_N` and a scanned run's
`layers_3_7`, which every reader of a stack's variables (a LoRA, a checkpoint's reader, a host's banks)
keys by, apart from the stack's plan (`layer_plan`), whose modules they need not import; and a
stage-local or banked store's runs cut back onto those layers (`stored_layers`), as such a reader reads
them."""

from __future__ import annotations

import contextlib
import contextvars
import dataclasses
import functools
from collections.abc import Callable, Hashable, Iterable, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from flax import traverse_util
from jax.core import Tracer

from dew import _cache
from dew._records import scoped
from dew.batch import Variables, merge, thaw
from dew.collective import read_home
from dew.nn.host_memory import HeldRow
from dew.nn.protocols import BankedStacks, StagedStacks
from dew.nn.sharding import drop_leading, leading_row, spec_partitions, with_partitions

if TYPE_CHECKING:
    from .stack_view import RowStack

LAYERS = "layers_"
"""The prefix of every stack module's name: a layer's `layers_3`, a scanned run's `layers_3_7`."""
DEPTHS = "mtp_"
"""The prefix of a prediction depth's module name, `mtp_1`, and of a run of them, `mtp_0_3`, as a decode's
store stacks like depths (`decoder_predictions.depth_sites`)."""

LAYER_ROWS = 'layer_rows'
"""The collection, and the key within it, under which a one-stage scan's run holds the layers a stage-local
state keeps on their stored layers, a row each (`stack_view.StackView.stack`): a frozen base the objective
joins into the parameters, which each iteration reads where it lies (`decoder_stack._rows_read`), where a
stacked copy would hold it twice. The collection holds each run's rows by the collection they join."""


def rowed(trees: Sequence) -> dict:
    """A run's layers of a collection it reads a row an iteration (`LAYER_ROWS`), in run order: what a run's
    `LAYER_ROWS` collection holds for that collection."""
    return {LAYER_ROWS: {str(offset): tree for offset, tree in enumerate(trees)}}


class LoopDepth(NamedTuple):
    """The prediction depth a loop over stacked ones runs, as it counts it twice: `carried` in its carry, by
    which XLA hands a kernel a depth's slice of a stack on the device where it lies, and `scanned`, the
    scan's own index, by which it brings one over from host memory (`kv_cache.cache_at_layer`)."""

    carried: jax.Array
    scanned: jax.Array


type Depth = int | LoopDepth
"""A prediction depth: named as a program traces, or a loop's."""


def group_name(first: int, count: int, prefix: str = LAYERS) -> str:
    """The module name of a scanned run: `layers_3_7` runs layers 3 through 7."""
    return f'{prefix}{first}_{first + count - 1}'


def run_name(first: int, count: int) -> str:
    """The module name of a stack's run of `count` layers from `first` (`run_stack`'s): a single layer's
    `layers_3`, a scanned run's `group_name`."""
    return f'{LAYERS}{first}' if count == 1 else group_name(first, count)


def group_layers(name: str, prefix: str = LAYERS) -> range | None:
    """The layers a stack module name runs: `layers_3_7` as range(3, 8),
    `layers_3` as range(3, 4), anything else as None. The inverse of
    `group_name`, for a reader keyed by single layers that meets the run."""
    if not name.startswith(prefix):
        return None
    parts = name[len(prefix):].split("_")
    if not all(part.isdigit() for part in parts) or len(parts) > 2:
        return None
    first, last = int(parts[0]), int(parts[-1])
    return range(first, last + 1)


def run_members(name: str) -> tuple[str, range] | None:
    """What a stack module name runs, a stack's layers (`group_layers`) or prediction depths (`DEPTHS`): their
    prefix and which of them; None for any other name."""
    found = ((prefix, group_layers(name, prefix)) for prefix in (LAYERS, DEPTHS))
    return next(((prefix, members) for prefix, members in found if members is not None), None)


def stacks(name: str) -> bool:
    """Whether a stack module name holds several layers or prediction depths, their leaves stacked first."""
    run = run_members(name)
    return run is not None and len(run[1]) > 1


def stacks_run(tree: Mapping) -> bool:
    """Whether `tree`, a collection of a stack's variables, holds a run of its stack stacked by stage, a
    decode's stacked prediction depths (`DEPTHS`) aside, which are no run of it."""
    return any(not name.startswith(DEPTHS) for name in tree.get('stages', ()))


def banked_layers(variables: Variables) -> set[int]:
    """The layers a run's bank holds in some collection of a stack's `variables`, its cache aside: stacked by
    stage, or under the run's name."""
    held = [tree for name, tree in variables.items() if name != 'cache' and isinstance(tree, Mapping)]
    return {index for tree in held for name in (*tree, *tree.get('stages', ()))
            if len(run := group_layers(name) or ()) > 1 for index in run}


def stacks_depths(params: Variables, count: int) -> bool:
    """Whether `params`, a decode's variables, hold a model's `count` prediction depths stacked
    (`decoder_predictions.depth_sites`), wherever its decoder lies, and nothing of one depth apart from them
    (an adapter's factors): what a loop over the depths reads at its counter."""
    names = {key.key for path, _ in jax.tree_util.tree_leaves_with_path(params) for key in path
             if isinstance(key, jax.tree_util.DictKey)}
    return count > 1 and group_name(0, count, DEPTHS) in names and not any(
        f'{DEPTHS}{depth}' in names for depth in range(count))


def layer_index(name: str, prefix: str = LAYERS) -> int | None:
    """Return the layer index a single layer's `layers_N` module name holds (`group_layers`), or
    None, a run's `layers_3_7` (or one-layer run's `layers_3_3`) among the rest."""
    layers = group_layers(name, prefix)
    return layers.start if layers is not None and name == f"{prefix}{layers.start}" else None


def any_layer(path: str, *, pattern: bool = False) -> str:
    """`path`, a module path (`stages/layers_1/attn`, `layers_3_7/mlp`), with each stack module of it any
    layer (`layers_*`), a pipeline stage's `stages/` before it dropped: the path every layer of the stack
    shares. With `pattern`, `path` is a glob (`layers_3/*`), each component naming a stack module
    (`layers_` and anything) widened alike, its other components as they are."""
    parts: list[str] = []
    for part in path.split("/"):
        named = part.startswith(LAYERS) if pattern else group_layers(part) is not None
        if not named:
            parts.append(part)
            continue
        if not pattern and parts[-1:] == ["stages"]:
            parts.pop()
        parts.append(f"{LAYERS}*")
    return "/".join(parts)


__all__ = ["LAYERS", "any_layer", "group_layers", "group_name", "layer_index"]


def array_rows(path, leaf, shape: tuple[int, ...]) -> list:
    """A stacked leaf's rows, `StackView.layer_form`'s cut for arrays: each index of its leading `shape`,
    taken where it lies (`sharding.leading_row`), so a host array stays on the host, a device array where it
    is (placed past its stage where an Explicit axis splits it), and a packed leaf an
    export decodes as it reads it (`quantization.PackedDecode`) decodes each row as it is read (a reshape it
    has none of). A traced leaf's rows, within `restacking`, are noted as its own."""
    del path
    # The leaf's own leading dimensions, so one whose rows are not the declared `shape` fails the cut's
    # count rather than lose a row.
    return [cut_row(leaf, index) for index in np.ndindex(*leaf.shape[:len(shape)])]


def cut_row(leaf, index: tuple[int, ...]):
    """`leaf`'s row at `index`, the indices of its leading axes, as `array_rows` cuts each: taken where it
    lies (`sharding.leading_row`), a traced leaf's, within `restacking`, noted as its own. A row read lazily
    (`StoredRow`) is cut so as it is read (`StoredRow._read`)."""
    row = leading_row(leaf, index)
    cuts = _CUTS.get()
    if cuts is not None and isinstance(leaf, Tracer):
        cuts.rows[id(row)] = (row, leaf, index)
    return row


@dataclasses.dataclass(eq=False)
class _Cuts:
    """What `restacking` notes: each row `array_rows` cut from a traced leaf (`rows`), by its id, the row
    itself, which the entry holds so no other object takes its id, the leaf and the row's index; and what
    `over_rows` made of a leaf whole (`made`), by the leaf's id and what made it, beside the leaf."""

    rows: dict[int, tuple[jax.Array, jax.Array, tuple[int, ...]]] = dataclasses.field(default_factory=dict)
    made: dict[tuple[int, Hashable], tuple[jax.Array, jax.Array]] = dataclasses.field(default_factory=dict)


_CUTS: contextvars.ContextVar[_Cuts | None] = (
    _cache.untraced(contextvars.ContextVar("dew_restacking", default=None)))
"""The cuts noted within `restacking`, None outside it."""


def restacking() -> contextlib.AbstractContextManager[None]:
    """Within the block, a traced leaf's rows cut by `array_rows` and stacked again as they are, every one in
    its order (`stacked_rows`), are the leaf itself: a program that cuts a run's stacked operand onto its
    layers and stacks it back (a start whose draw passes a stage-local run's pre-stacked held rows through,
    `Trainer._staged_start`) returns the operand, whose buffers its donation then takes, not a copy beside
    them. Each cut stands for one stack: the same rows stacked again are a copy."""
    return scoped(_CUTS, _Cuts())


def over_rows(function: Callable[..., jax.Array], leaf: jax.Array, *stated: Hashable) -> jax.Array:
    """`function(leaf, *stated)`, `function` elementwise (a cast, a copy). Within `restacking`, a row cut from
    a traced leaf comes back as the same row of what `function` makes of that leaf whole, made once, so a
    run's rows each taken through it and stacked again are that one array: no program slices the run apart to
    stack it beside itself, nor slices across an Explicit stage axis, which JAX types none of (row 20993: a
    held run's average, or its bfloat16 weights' float32 masters, over a pipeline's explicit stages)."""
    cuts = _CUTS.get()
    entry = None if cuts is None else cuts.rows.get(id(leaf))
    if cuts is None or entry is None or entry[0] is not leaf:
        return function(leaf, *stated)
    _, cut, index = entry
    key = (id(cut), (function, stated))
    if key not in cuts.made:
        cuts.made[key] = cut, function(cut, *stated)
    whole = cuts.made[key][1]
    row = leading_row(whole, index)
    cuts.rows[id(row)] = row, whole, index
    return row


def _restacked(rows: Sequence, shape: tuple[int, ...]) -> jax.Array | None:
    """The traced leaf `rows` were cut from (`restacking`), where they are all its rows of `shape`, in order;
    its cut is spent. None for any others."""
    cuts = _CUTS.get()
    if cuts is None:
        return None
    found = [entry for row in rows if (entry := cuts.rows.get(id(row))) is not None and entry[0] is row]
    if not found or len(found) != len(rows):
        return None
    leaf = found[0][1]
    indices = list(np.ndindex(*shape))
    if tuple(leaf.shape[:len(shape)]) != shape or len(rows) != len(indices) or any(
            entry[1] is not leaf or entry[2] != index for entry, index in zip(found, indices, strict=True)):
        return None
    for row in rows:
        del cuts.rows[id(row)]
    return leaf


def holds_banks(tree) -> bool:
    """Whether `tree` holds a run's bank under the run's name (`layers_3_7`, `dew.inference.banks.banked`)
    at any depth."""
    return isinstance(tree, Mapping) and any(
        (isinstance(value, Mapping) and len(group_layers(name) or ()) > 1) or holds_banks(value)
        for name, value in tree.items())


def stage_count(tree) -> int:
    """How many stages the first run `tree` holds stacked by stage (`stored_by_stage`) stacks over, one
    for a tree that holds none."""
    if not isinstance(tree, Mapping):
        return 1
    if 'stages' in tree and (leaves := jax.tree.leaves(tree['stages'])):
        return np.shape(leaves[0])[0]
    return max((stage_count(child) for child in tree.values()), default=1)


_AS_HELD: contextvars.ContextVar[bool] = _cache.untraced(
    contextvars.ContextVar("dew_leaves_read_as_held", default=False))


def as_held() -> contextlib.AbstractContextManager[None]:
    """Within the block a leaf an export sends in another dtype (`StoredRow.sent_as`, `Deferred.sent_as`) is
    read in its own, as an encoder reads the weight it rounds to its format's codes, once
    (`dew.interop.codecs.SourceQuantization.requantize`)."""
    return scoped(_AS_HELD, value=True)


class StoredRow(HeldRow):
    """A layer's row of a run's bank (`layers_3_7`, `dew.inference.banks`) as a reader by layer name reads
    it (`stored_layers`): its shape and dtype known before, sliced where the bank lies and read home
    (`dew.collective.read_home`) only as it is read, a host array (`np.asarray`, an export's
    `dew.interop.streaming.HostArray`) or a JAX one (`jnp.asarray`), and an index of it (an expert's
    tensor) a row of it in turn; sent in another dtype (`sent_as`), cast there too as it is read. So a
    pool's export of a banked store holds one row of it at a time, not a copy of every bank. `by_stage` where
    the store stacks the bank over a pipeline's stages, its first axis, each stage's rows on its devices
    (`dew.training.stages.StageLocal`)."""

    def __init__(self, bank, index: tuple[int, ...], sent=None, *, extent: tuple[int, ...] | None = None,
                 by_stage: bool = False):
        self.bank, self._sent, self._extent, self.by_stage = bank, sent, extent, by_stage
        # Host indexing, device reads and a transfer of this row must all name the same region.
        # Negative indices are relative to the logical rows, excluding any placement padding.
        shape = (np.shape(bank) if extent is None else extent)[:len(index)]
        self.index = tuple(range(size)[at] for size, at in zip(shape, index, strict=True))

    @property
    def shape(self) -> tuple[int, ...]:
        return super().shape if self._extent is None else self._extent[len(self.index):]

    @property
    def dtype(self) -> np.dtype:
        return np.dtype(self.bank.dtype if self._sent is None or _AS_HELD.get() else self._sent)

    def sent_as(self, dtype) -> StoredRow:
        """The row read in `dtype`, but by an encoder (`as_held`)."""
        return StoredRow(self.bank, self.index, dtype, extent=self._extent, by_stage=self.by_stage)

    def _read(self) -> jax.Array | np.ndarray:
        """The row where its bank lies, in its dtype: cut as `array_rows` cuts one (`cut_row`), so a traced
        bank's row read as it lies is noted as its own, then trimmed to its extent and sent in its dtype,
        which make another array."""
        row = cut_row(self.bank, self.index)
        if self._extent is not None and row.shape != self.shape:
            # Take the requested shard first. Only axes still holding padding need a trim.
            row = read_home(row)[tuple(slice(size) for size in self.shape)]
        if not isinstance(row, jax.Array | np.ndarray):
            # A PackedDecode reads just the indexed planes, in its original dtype for a codec.
            return np.asarray(row, dtype=self.dtype)
        return row if row.dtype == self.dtype else row.astype(self.dtype)

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def sharding(self) -> jax.sharding.Sharding:
        """Where the row lies once read (`leading_row`), its device bank's sharding past the axes it
        indexes."""
        sharding = self.bank.sharding
        if not isinstance(sharding, jax.sharding.NamedSharding):
            return sharding
        return drop_leading(sharding, len(self.index))

    def __getitem__(self, index: int | tuple[int, ...]) -> StoredRow:
        added = index if isinstance(index, tuple) else (index,)
        return StoredRow(self.bank, self.index + added, self._sent, extent=self._extent,
                         by_stage=self.by_stage)

    def cut(self) -> jax.Array | np.ndarray:
        """The row read as it is read (`_read`: cut as `array_rows` cuts one, in its extent and dtype): a
        tree on its stored layers read lazily, cut once a reader has kept the rows it needs."""
        return self._read()

    def split(self, widths: Sequence[int]) -> list[Deferred]:
        """The row's last axis in runs of `widths` (a packed projection's members,
        `dew.nn.projections.unpacked`), each read from the row as it is read."""
        starts = np.cumsum([0, *widths[:-1]])
        # Each member sliced where the bank lies before it is read home (`Deferred`), so a row's members read
        # it home once between them, a member's share each.
        return [Deferred((*self.shape[:-1], width), self.dtype,
                         functools.partial(lambda start, width: self._read()[..., start:start + width],
                                           int(start), int(width)))
                for start, width in zip(starts, widths, strict=True)]

    def __jax_array__(self) -> jax.Array:
        return jax.numpy.asarray(self._read())

    def __array__(self, dtype=None, copy=None) -> np.ndarray:
        del copy
        held = read_home(self._read())
        return held if dtype is None else held.astype(dtype)


class Deferred:
    """A leaf an export builds on the host as it writes it (`np.asarray`), its shape and dtype known
    before: what a transformation makes of a leaf, a bank's row (`StoredRow`) among them: a packed row's
    member (`StoredRow.split`), an adapter's merge of a row's kernel (`dew.lora.Adapter.merge`) or a DEX
    layer's output projection with its differential folded in (`dew.nn.dex.folded`), so an export holds
    one tensor's work at a time."""

    def __init__(self, shape: tuple[int, ...], dtype, build: Callable[[], np.ndarray | jax.Array],
                 sent=None):
        self.shape, self.build = tuple(shape), build
        self._held, self._sent = np.dtype(dtype), sent

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def dtype(self) -> np.dtype:
        return self._held if self._sent is None or _AS_HELD.get() else np.dtype(self._sent)

    def sent_as(self, dtype) -> Deferred:
        """The leaf built in `dtype`, but for an encoder (`as_held`)."""
        return Deferred(self.shape, self._held, self.build, dtype)

    def __array__(self, dtype=None, copy=None) -> np.ndarray:
        del copy
        # Rounded once, to the dtype asked for or its own, from what its build makes: where that lies, before
        # it is read home, but to a dtype JAX holds no array in (float64) on the host.
        built, asked = self.build(), np.dtype(self.dtype if dtype is None else dtype)
        if isinstance(built, jax.Array) and jax.dtypes.canonicalize_dtype(asked) == asked:
            built = built.astype(asked)
        return read_home(built).astype(asked, copy=False)


def deferred(leaf) -> bool:
    """Whether `leaf` is read as an export writes it (`StoredRow`, `Deferred`)."""
    return isinstance(leaf, (StoredRow, Deferred))


def built_or_deferred(build: Callable[..., jax.Array], kernel, *leaves) -> jax.Array | Deferred:
    """`build(kernel, *leaves)`, or, where any of them is read as an export writes it (`deferred`), the
    `kernel`-shaped leaf `build` makes of their host reads as the export writes it (`Deferred`)."""
    given = (kernel, *leaves)
    if not any(map(deferred, given)):
        return build(*given)
    return Deferred(kernel.shape, kernel.dtype,
                    lambda: build(*(jnp.asarray(np.asarray(leaf)) for leaf in given)))


def materialized(tree):
    """`tree` with each row read as it is read (`StoredRow`) read where its bank lies, a host bank's on the
    host and a device bank's on its devices: what a store holds of the rows no run stacked again (a layer a
    quantization split from its run, `dew.inference.tasks.TextGeneration.quantized`), as a program takes
    arrays alone."""
    def read(leaf):
        if not isinstance(leaf, StoredRow):
            return leaf
        return np.asarray(leaf) if isinstance(leaf.bank, np.ndarray) else jnp.asarray(leaf)
    return jax.tree.map(read, tree)


def stored_rows(path, leaf, shape: tuple[int, ...], *, by_stage: bool = False) -> list[StoredRow]:
    """A banked leaf's rows, `StackView.layer_form`'s cut for a reader by layer name (`stored_layers`):
    each a `StoredRow`, read only as it is read; `by_stage`, a stage-local store's."""
    del path
    return [StoredRow(leaf, tuple(int(at) for at in np.unravel_index(row, shape)), by_stage=by_stage)
            for row in range(int(np.prod(shape)))]


def stored_layers(model, variables: Variables, *, banks: bool = False, lazily: bool = False,
                  planned_from: Variables | None = None) -> Variables:
    """`variables` with every run a stage-local store stacks by stage on its stored layers (`layers_N`),
    each whole, as a reader by layer name reads them: an export, an adapter's merge or save; with `banks`,
    an export's read, also every run a banked store holds as one array under the run's name
    (`layers_3_7`, `dew.inference.banks`), which a model call reads as it is. The runs are those `model`
    declares (`StagedStacks.stage_sites`, `BankedStacks.bank_sites`), each cut back by the view it was
    stacked under (`StackView.layer_form`): a stage-local one's into arrays, a bank's into rows read as
    they are read (`StoredRow`), beside what the store holds of each layer apart (a DEX layer's own
    parameters); variables that hold no such run are returned as they are. A model run reads the store
    as it is (`off_stages`). A store on one stage holds its runs stacked so too where its decoder scans
    them (`StagedStacks.stage_sites` at one stage). A site of a nested model is read below its root
    (`DecoderBank.root`: a distillation's teacher, whose frozen trees a host-owned state banks), each of
    the collections there at the site's namespace. With `lazily`, a stage-local run's rows too are read as
    they are read (`StoredRow`), so a reader holds one row at a time, not a copy of each run
    (`dew.inference.tasks.TextGeneration.quantized`). The runs are planned from `planned_from` where given
    (the store without what an adapter holds of a layer apart, `dew.lora`, whose layers the model's own
    view would read as runs of their own) and cut out of `variables`."""
    planning = variables if planned_from is None else planned_from
    stages = stage_count(variables)
    passes: list[tuple[Sequence, Callable, Callable[[object], bool]]] = []
    if isinstance(model, StagedStacks) and stacked_by_stage(variables):
        passes.append((
            model.stage_sites(planning, stages),
            functools.partial(stored_rows, by_stage=stages > 1) if lazily else array_rows,
            lambda node: isinstance(node, Mapping) and 'stages' in node,
        ))
    if banks and stages == 1 and isinstance(model, BankedStacks):
        # The model plans its runs from the store whole, a trainer's split of its frozen leaves joined.
        passes.append((
            model.bank_sites(thaw(planning)),
            stored_rows,
            lambda node: isinstance(node, Mapping) and any(
                len(group_layers(name) or ()) > 1 for name in node),
        ))
    if not passes:
        return variables
    stored = dict(variables)
    for sites, cut, held in passes:
        for site in sites:
            def layered(node, view=site.view, cut=cut, held=held):
                return on_layers(view, node, cut) if held(node) else node

            def collections(tree, namespace=site.namespace, layered=layered):
                return {name: _at(collection, namespace, layered) for name, collection in tree.items()}
            stored = _at(stored, site.root, collections)
    return stored


def stacked_rows(rows: Sequence, shape: tuple[int, ...]):
    """A run's rows, in `StackView.stage_form`'s order, as one leaf whose leading `shape` they fill, where
    they lie: host arrays on the host, a device array's rows on their devices; within `restacking`, the
    traced leaf they were cut from, unchanged."""
    if (restacked := _restacked(rows, shape)) is not None:
        return restacked
    if all(isinstance(row, (np.ndarray, np.generic)) for row in rows):
        return np.stack(rows).reshape((*shape, *np.shape(rows[0])))
    return jnp.stack(rows).reshape((*shape, *jnp.shape(rows[0])))


@dataclasses.dataclass(frozen=True)
class Stacked:
    """`stacked_rows`' leaf before it is made: a run's `rows`, in `StackView.stage_form`'s order, and the
    `leading` shape they fill, for the one write that stacks them where the bank is served
    (`dew.inference.engine.reloaded`)."""

    rows: Sequence
    leading: tuple[int, ...]

    @property
    def shape(self) -> tuple[int, ...]:
        # A host table's rows may be handed at several placements' paddings: the longest of them.
        return (*self.leading, *(max(sizes) for sizes in zip(*map(np.shape, self.rows), strict=True)))


def _stacked_period(runs: Iterable[Mapping], prefix: str) -> int:
    """A periodic run stores each position under its numbered name, a flat run stores its leaves."""
    names = {name for run in runs for name in run}
    positions = [index for name in names if (index := layer_index(name, prefix)) is not None]
    return max(positions) + 1 if positions and len(positions) == len(names) else 1


def layer_structures(variables: Mapping[str, Mapping], layers: int, *, prefix: str = LAYERS
                     ) -> tuple[tuple, ...]:
    """Group layers only where their variable trees agree after removing leading storage
    axes. Preserve bank identity and position even if projection packing makes two positions
    look alike. An already banked collection dictates the grouping of any unstacked rows. Layers no
    bank holds group where they lie alike (`placements`; row 20398)."""
    staged = {collection: tree['stages'] for collection, tree in variables.items()
              if isinstance(tree.get('stages'), Mapping) and stage_count(tree) == 1}
    banks: list[tuple[str, ...]] = [()] * layers
    read = list(range(layers))
    for name in sorted({name for tree in (*variables.values(), *staged.values()) for name in tree}):
        if (run := group_layers(name, prefix)) is None or len(run) < 2:
            continue
        banked = any(name in tree for collection, tree in variables.items() if collection != 'cache')
        for index in range(run.start, min(run.stop, layers)):
            banks[index] += (name,)
            if banked:
                read[index] = min(read[index], run.start)

    def held(tree, stacked: int = 0) -> tuple:
        leaves, structure = jax.tree.flatten(tree)
        return structure, tuple((jnp.shape(leaf)[stacked:], jnp.result_type(leaf)) for leaf in leaves)

    own: list[list[tuple]] = [[] for _ in range(layers)]
    for collection, tree in variables.items():
        for key, value in tree.items():
            if (index := layer_index(key, prefix)) is not None and index < layers:
                own[index].append((collection, *held(value), () if banks[index] else placements(value)))
    for name in sorted({key for runs in staged.values() for key in runs}):
        if (run := group_layers(name, prefix)) is None:
            continue
        stacked = {collection: runs[name] for collection, runs in staged.items() if name in runs}
        period = _stacked_period(stacked.values(), prefix)
        # The stage and layer dimensions are leading axes on every stored position.
        # A position's structure is shared by all its repeats, so flatten it only once.
        for position in range(period):
            offset = f'{prefix}{position}'
            entries = [(collection, *held(values, 2)) for collection, tree in stacked.items()
                       if (values := tree if period == 1 else tree.get(offset)) is not None]
            for index in range(run.start + position, min(run.stop, layers), period):
                if period > 1:
                    banks[index] += (f'{name}/{offset}',)
                own[index].extend(entries)
    layered = [tuple(sorted(entries, key=lambda entry: entry[0])) for entries in own]
    return tuple((bank, layered[first]) for bank, first in zip(banks, read, strict=True))


_Structure = tuple[jax.tree_util.PyTreeDef]
"""A tree's structure in a one-element tuple: JAX declares `PyTreeDef` as a value, which a type admits only
inside another (`dew.nn.host_memory._Structure`)."""


def structure_scopes(structure: tuple) -> frozenset[tuple[str, ...]]:
    """The module scopes beneath a layer at which its `layer_structures` entry holds parameters: each
    parameter's module and every module above it, as the layer's own suffixes."""
    def paths(node: _Structure) -> Iterator[tuple[str, ...]]:
        (tree,) = node
        held = tree.node_data()
        if held is None or not issubclass(held[0], Mapping):
            yield ()
            return
        for key, child in zip(held[1], tree.children(), strict=True):
            yield from ((str(key), *rest) for rest in paths((child,)))

    _, layered = structure
    return frozenset(path[:end] for collection, tree, *_ in layered if collection == 'params'
                     for path in paths((tree,)) for end in range(1, len(path)))


def placements(tree) -> tuple[jax.sharding.Sharding | None, ...]:
    """Where each leaf of `tree`, a layer's subtree, lies, for the layers that lie alike to stack as one run
    (`StackView.layer_structures`): a device array's sharding, its spec over every dimension of the leaf, or
    the one an abstract leaf states; None for a host array and for a leaf traced, which state none."""
    def placed(leaf) -> jax.sharding.Sharding | None:
        sharding = getattr(leaf, 'sharding', None)
        if not isinstance(sharding, jax.sharding.NamedSharding):
            return sharding
        entries = spec_partitions(sharding.spec, len(leaf.shape))
        return jax.sharding.NamedSharding(sharding.mesh, with_partitions(sharding.spec, entries),
                                          memory_kind=sharding.memory_kind)
    return tuple(map(placed, jax.tree.leaves(tree)))


def scanned_store(model, variables: Variables, *, stack: RowStack = stacked_rows) -> Variables:
    """`variables`, a store held a layer at a time, with every run `model`'s scan on one stage reads stacked
    by stage as that scan reads it in place (`staged_runs` over `StagedStacks.stage_sites` at one stage, its
    decoders' runs as the stack in context scans them, a periodic run's by position of its period):
    `stored_layers`' inverse on one stage, what a decode reads with no copy of its weights stacked each
    call (row 14219: 47 concatenates a step at `LM_HYBRID`'s first eight layers). A store that holds its runs
    stacked already, or that `model` declares no run of (a stack run unrolled, a pipeline's), is returned as
    it is; so is each stack whose store holds a run's bank under the run's name, whole or beside its
    layers' own rows (a frozen base banked once, its thawed leaves on their layers,
    `decoder_stack.banked_collections`), which its scan reads as it is held, a run's rows stacked into its
    bank as it reads them. Each run's rows stack by `stack` (`StackView.stage_form`): where they lie by
    default, through the host where the caller gives them up (`dew.nn.projections.packed_owned`)."""
    if not isinstance(model, StagedStacks) or stacked_by_stage(variables):
        return variables
    # The sites no collection of `variables` holds a run of under the run's name below their namespace
    # (`layers_3_7`, `dew.inference.banks`), outside `stages`.
    sites = tuple(site for site in model.stage_sites(variables, 1)
                  if site.scanned and not any(
                      isinstance(node := _below(tree, site.namespace), Mapping)
                      and any(len(group_layers(name) or ()) > 1 for name in node)
                      for tree in _below(variables, site.root).values()))
    return staged_runs(sites, variables, stack=stack) if sites else variables


def staged_runs(sites: Sequence, variables: Variables, *, stack: RowStack = stacked_rows) -> Variables:
    """`variables` with the runs `sites` (`DecoderBank`s, one stage's or more) declare stacked by stage
    (`StackView.stage_form`) in each collection that holds a run whole below a site's namespace: its
    parameters, a quantization's scales and packed weights alike; a collection that holds part of a run
    (layers frozen by index) stays on its layers. Each run's rows stack by `stack`, where they lie
    (`stacked_rows`) by default, a record (a packed NVFP4 weight) field by field; rows stacked where they lie
    are left as they are, the caller's."""
    stored = dict(variables)
    for site in sites:
        def staged(tree, view=site.view, namespace=site.namespace):
            return {name: _at(collection, namespace, functools.partial(_staged, view, name, stack))
                    for name, collection in tree.items()}
        stored = _at(stored, site.root, staged)
    return stored


def restaged(sites: Sequence, variables: Variables, served: Variables, *,
             stack: RowStack = stacked_rows) -> Variables:
    """`variables`, a store held a layer at a time (`stored_layers`'), laid out as `served` holds them
    (`Server.reload`): in each collection `served` holds a run of `sites` stacked by stage in, below the
    site's root and namespace, each run stacked so (`StackView.stage_form`, over the stages `served` stacks
    it over), but the leaves `served` keeps on a run's layers apart from it, which stay there (a frozen base
    beside a one-stage state's trained leaves); `stored_layers`' inverse over `served`'s form, each run's
    rows stacked by `stack` (where they lie by default, or not yet: `Stacked`). A store
    `served` holds otherwise is returned as it is, which the caller's check against `served` refuses."""
    stored = dict(variables)
    for site in sites:
        held = _below(served, site.root)

        def collections_at(tree, view=site.view, namespace=site.namespace, held=held):
            return {name: _at(collection, namespace, functools.partial(
                _restaged, view, name, _below(held.get(name, {}), namespace), stack=stack))
                    for name, collection in tree.items()}
        stored = _at(stored, site.root, collections_at)
    return stored


def _restaged(view, collection: str, served, node, *, stack: RowStack):
    """`node`, `collection`'s subtree where a stack is stored a layer at a time, laid out as `served`, its
    subtree where the served store holds it, does (`restaged`)."""
    if not isinstance(node, Mapping) or not isinstance(served, Mapping) or 'stages' not in served:
        return node
    kept, staged = {}, {}
    for name, value in node.items():
        if view.staged_keys(name) is None or not isinstance(value, Mapping):
            kept[name] = value
            continue
        apart = {keys for keys, _ in mapped_leaves(served.get(name, {}))}
        leaves = mapped_leaves(value)
        if beside := {keys: leaf for keys, leaf in leaves if keys in apart}:
            kept[name] = traverse_util.unflatten_dict(beside)
        if stacked := {keys: leaf for keys, leaf in leaves if keys not in apart}:
            staged[name] = traverse_util.unflatten_dict(stacked)
    # Beside the runs another site of the node stacked before this one (a decoder's layers, then its depths).
    beside = {'stages': kept.pop('stages')} if 'stages' in kept else {}
    return {**kept, **view.stage_form(collection, {**beside, **staged}, stack)}


def _staged(view, collection: str, stack: RowStack, node):
    """`node`, `collection`'s subtree where a stack is stored, with `view`'s runs stacked by stage by `stack`
    (`staged_runs`), where it holds every run's layers it holds any of."""
    if not isinstance(node, Mapping) or not view.holds(node) or view.splits(node):
        return node
    return view.stage_form(collection, node, stack)


def held_at(model, variables: Variables) -> Callable[[tuple[str, ...]], tuple[str, ...]] | None:
    """Where `variables`, a store `scanned_store` stacked on one stage, holds a stored layer's module path
    in `params`: `layers_5/attn` as `stages/layers_4_7/layers_1/attn` (a periodic run's position) or
    `stages/layers_4_7/attn`, a decoder's below its namespace, a layer no run stacks where it is, as the
    parameters' own keys say (`StackView.run_at`: layers that read alike may lie apart, row 20398); the map a
    reader of its layers' paths (a projection group, `dew.nn.projections`) takes back to the store. Read off
    the parameters alone, which hold every projection group: a decode's cache, held a layer at a time under
    the plain scan, places no parameter (row 20859: it hid a periodic run's positions, so a packed group
    served the base and bypassed its adapter), on one stage or over a pipeline's, whose stage-local runs the
    parameters' keys name alike (a pipeline's layers 1 and 2 at `stages/layers_0`). None for a store held a
    layer at a time."""
    params = {'params': variables.get('params', {})}
    if not isinstance(model, StagedStacks) or not stacked_by_stage(params['params']):
        return None
    homes = [(site, _below(params['params'], site.namespace))
             for site in model.stage_sites(params, stage_count(params)) if not site.root]

    def held(path: tuple[str, ...]) -> tuple[str, ...]:
        for site, node in homes:
            depth = len(site.namespace)
            if path[:depth] == site.namespace and len(path) > depth and isinstance(node, Mapping) and (
                    at := site.view.run_at(node, path[depth])) is not None:
                return (*path[:depth], *at[0], *path[depth + 1:])
        return path
    return held


def _below(tree, namespace: tuple[str, ...]):
    """`tree`'s node at `namespace`, an empty one where it holds none."""
    for name in namespace:
        tree = tree.get(name, {}) if isinstance(tree, Mapping) else {}
    return tree


def mapped_leaves(tree: Mapping) -> list[tuple[tuple[str, ...], object]]:
    """Each value `tree` holds that is no mapping, beside the keys down to it: a leaf, or a record held
    whole (a packed NVFP4 weight, `dew.nn.kernels.formats`), whose fields are no keys of the tree; what a
    bank stacks a leaf at a time and refuses to hold beside its layer's own (`dew.inference.banks.banked`,
    `decoder_stack.banked_collections`)."""
    return [(tuple(entry.key for entry in path), leaf) for path, leaf in jax.tree_util.tree_leaves_with_path(
        tree, is_leaf=lambda node: not isinstance(node, Mapping))]


def stacked_by_stage(tree: Mapping) -> bool:
    """Whether `tree`, variables or one of their collections, holds a run stacked by stage anywhere in it
    (`StackView.stage_form`), a pipeline's or one stage's scan's, a wrapped decoder's under its name."""
    return 'stages' in tree or any(isinstance(child, Mapping) and stacked_by_stage(child)
                                   for child in tree.values())


def on_layers(view, node: Mapping, cut) -> dict:
    """`node`, a collection's subtree where a stack is stored, with `view`'s runs cut onto their layers by
    `cut` (`StackView.layer_form`), each cut layer joined by what `node` holds of it apart from its run: a
    DEX layer's own parameters beside a bank, a frozen base beside a one-stage state's adapter factors
    (`dew.training.stages`). What a reader by layer name reads (`stored_layers`), and a call that runs the
    stack unrolled (`decoder_stack.on_stored_layers`)."""
    layers = view.layer_form(node, cut)
    # What stays stacked is another view's (a decode's depths beside its layers), without the runs cut here.
    beside = {name: tree for name, tree in node.items() if name != 'stages'}
    return {name: merge(beside[name], tree) if name in beside and tree is not beside[name] else tree
            for name, tree in layers.items()}


@dataclasses.dataclass(frozen=True)
class RunCut:
    """A run a store stacks by stage read back onto its stored layers apart from the store's other runs
    (`cut_runs`): below `root`, in each collection at `namespace`, the run at `keys` below `stages`, each of
    its `layers` at its rows' index there (`StackView.run_at`)."""
    root: tuple[str, ...]
    namespace: tuple[str, ...]
    keys: tuple[str, ...]
    layers: tuple[tuple[str, tuple[int, ...]], ...]


def cut_runs(variables: Variables, cuts: Sequence[RunCut]) -> Variables:
    """`variables` with each of `cuts` read onto its layers: each layer's leaves the run's rows at its
    index, slices a program holds while it runs, joined by what the store holds of the layer apart (an
    adapter's factors); the run gone from `stages`, and `stages` with it where it holds no other run. The
    rest of the store is as it was."""
    stored = dict(variables)
    for cut in cuts:
        def cut_node(node, cut=cut):
            if not isinstance(node, Mapping) or 'stages' not in node:
                return node
            run = node['stages']
            for key in cut.keys:
                if not isinstance(run, Mapping) or key not in run:
                    # A collection stacking other runs alone (a DEX model's constants, its later layers'):
                    # the cut run is none of its own.
                    return node
                run = run[key]
            rows = {layer: jax.tree.map(lambda leaf, index=index: leaf[index], run)
                    for layer, index in cut.layers}
            rest = _without(node['stages'], cut.keys)
            held = {name: tree for name, tree in node.items() if name != 'stages'}
            if rest:
                held['stages'] = rest
            return {**held, **{layer: merge(held[layer], tree) if layer in held else tree
                               for layer, tree in rows.items()}}

        def collections(tree, namespace=cut.namespace, cut_node=cut_node):
            return {name: _at(collection, namespace, cut_node) for name, collection in tree.items()}
        stored = _at(stored, cut.root, collections)
    return stored


def _without(tree: Mapping, keys: tuple[str, ...]) -> dict:
    """`tree` without its node at `keys`, each node that held nothing else gone with it."""
    head, *rest = keys
    if not rest:
        return {name: node for name, node in tree.items() if name != head}
    inner = _without(tree[head], tuple(rest))
    return {name: node for name, node in tree.items() if name != head} | ({head: inner} if inner else {})


def _at(tree, namespace: tuple[str, ...], convert):
    """`tree` with its node at `namespace` converted, where it holds one."""
    if not namespace:
        return convert(tree)
    if not isinstance(tree, Mapping) or namespace[0] not in tree:
        return tree
    return {**tree, namespace[0]: _at(tree[namespace[0]], namespace[1:], convert)}
