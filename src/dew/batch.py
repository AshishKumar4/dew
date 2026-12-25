"""The batch contract every layer shares, the one module below them all that names it: a batch
(`Batch`) and a variables tree (`Variables`), the columns a batch's rows carry beside their fields
(`VALID_ROWS`, `EXAMPLE_ROWS`) and the collection frozen weights stay in (`FROZEN`), how a batch is
filled out with repeats of its own rows (`padded_rows`), the names of the token fields a batch's layout
reads (`COORDINATES_FIELD`, `SEGMENTS_FIELD`; read through `dew.layout`), the token ids a field holds
(`token_ids`), and the paths of a variables tree (`select`, `freeze`, `thaw`). Data builds batches by it,
models read them by it, and objectives and the trainer score and place them by it, so none of them
imports another for these. It imports nothing of Dew's: what every module reads, no module's change
reaches."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import jax
import jax.numpy as jnp
import numpy as np
from flax import traverse_util
from flax.core import FrozenDict, meta

if TYPE_CHECKING:
    from dew._records import JSON

type Variables = Mapping[str, Any]
"""A Flax variables dict: the `params` collection plus any other collection
the modules keep (`moe`, `batch_stats`, an objective's frozen encoders)."""


type Batch = Mapping[str, Any]
"""One batch of training examples, as the trainer and every objective read it.

It is declared here and imported by `dew.data.dataset`, so a field added on
one side has the same type on the other. The values are not all arrays.
Besides the arrays a step consumes, a batch can hold the prepared text inputs
of a language run, the file paths a video corpus loads lazily, the integer
row counts a packer keeps and the record lists a mixture reads. A narrower
value type would be wrong about what `dew.data` already builds."""


@runtime_checkable
class Settled(Protocol):
    """An array that says, without waiting, whether its value is computed.
    JAX's arrays do (`is_ready`), though `jax.Array` does not declare it."""

    def is_ready(self) -> bool: ...


def merge(tree: Variables, overlay: Variables) -> Variables:
    """Return a copy of `tree` with every leaf in `overlay` written over it."""
    merged = dict(tree)
    for name, child in overlay.items():
        held = tree.get(name)
        merged[name] = (merge(held, child)
                        if isinstance(held, Mapping) and isinstance(child, Mapping)
                        else child)
    return merged


FROZEN = "frozen"
"""The name of the collection where a partially trained run keeps its frozen weights.

The optimizer updates the `params` collection and nothing else, so the
leaves that `freeze` keeps in `params` are the ones that train. The frozen
leaves stay in this collection as part of the state, and `thaw` merges the
two before the model reads them."""

PACKED_FROZEN = "packed_frozen"
"""The collection that flags, beside a projection group packed from a tree split for training whose
members are some trained and some frozen (`dew.nn.projections`), which members were frozen: at
each of its packed leaves' paths, one flag a member, in the group's order. With `FROZEN` it is the
training split, which a split of the group restores and `thaw` drops: the model reads neither."""


VALID_ROWS = "valid_rows"
"""The field every evaluation batch holds: one bool per row, True for a real record and False for a repeat.

A split's last batch is padded to full size with repeats of its own rows, and
a process whose share runs out before the others' scores a copy of its last
batch in which every row is a repeat. That way a pass is whole batches on
every process and counts each record once. A loss weights its rows by this
field, and its batch-wide terms are taken over the real rows only. Training
batches never have it.
"""


EXAMPLE_ROWS = "example_rows"
"""A training batch's column of each row's place among its step's records, int32: the order the
records' stream holds them in, whatever process read a row (`dew.training.distributed.marked`). The
trainer's transaction reads it for the examples' draws (`Step.example_index`) and takes it out of the
batch the objective sees."""


DOCUMENTS_FIELD = "document_index"
"""A numbered pack's windows' documents (`dew.data.pipeline.Pack.numbered`): `[rows, slots, 2]` int32, a row's
slot k - 1 the document its segment id k is, by the high and the low 32-bit halves of the document's 64-bit
id, and -1 in both where the row holds no segment k. An id is the document's place in the order its corpus's
documents are read (`dew.data.dataset.DataPartition`'s share of it scaled as `EXAMPLE_ROWS` is), the same
however a run packs them: what a draw a document makes once is keyed by (`Step.sample`'s `documents`). A row
of no segments, unpacked or a causal window, is its own document, its place `EXAMPLE_ROWS`'s."""


def document_slots(laid: np.ndarray, segments: np.ndarray, slots: int) -> np.ndarray:
    """A window's documents (`DOCUMENTS_FIELD`, `[slots, 2]`) from its tokens' laid ids (`laid`, each token's
    document's id plus one, 0 at a token of none) and its segment ids (`segments`, from 1, 0 at none), each
    segment's id its first token's. Raises `ValueError` for a window of more segments than `slots`, or a
    segment whose tokens carry no id."""
    held = np.full((slots, 2), -1, np.int32)
    segments = np.asarray(segments)
    # Each run of a segment's tokens by its first slot: a segment's first token starts its first run.
    runs = np.flatnonzero(np.diff(segments, prepend=0))
    runs = runs[segments[runs] > 0]
    numbers, first = np.unique(segments[runs], return_index=True)
    if numbers.size and int(numbers[-1]) > slots:
        raise ValueError(f"a window holds segment {int(numbers[-1])}, past the {slots} documents its pack "
                         "numbers (Pack.segments)")
    ids = np.asarray(laid)[runs[first]].astype(np.int64) - 1
    if (ids < 0).any():
        raise ValueError("a numbered window's segment carries no document id")
    held[numbers - 1, 0] = (ids >> 32).astype(np.int32)
    held[numbers - 1, 1] = (ids & 0xFFFFFFFF).astype(np.uint32).view(np.int32)
    return held


LOOP_PASSES = "loop_passes"
"""A training batch's column of the pass count each row's microbatch runs its looped model's block, int32,
one value across a microbatch's rows: the count a run that draws its pass count per microbatch drew for it
(`dew.training.phase_passes.SampledPasses`), which the one program at its cap runs (row 11951's design:
the model's `loop_passes`). The objective reads it (`loop_passes_given`); no other step does."""


def loop_passes_given(batch: Mapping[str, object]) -> jax.Array | None:
    """The pass count `batch`'s microbatch runs its looped model's block (`LOOP_PASSES`), one value across its
    rows read as one scalar the same on every device, None where the batch gives none."""
    passes = batch.get(LOOP_PASSES)
    return None if passes is None else jnp.max(jnp.asarray(passes, jnp.int32))


def counted_passes(batch: Mapping[str, object]) -> dict[str, jax.Array]:
    """The pass count `batch`'s microbatch runs a looped model's block (`loop_passes_given`) as its forward's
    keyword (`loop_passes`); none where the batch gives none, every pass run."""
    counted = loop_passes_given(batch)
    return {} if counted is None else {"loop_passes": counted}


TRAINING_FLOPS = "__dew_training_flops"
"""The field a training batch holds its rows' model work in, as the trainer counts it
(`dew.training.model_flops.prepare_counts`): one count a row, or one at each pass count a looped model draws
(`[rows, cap]`)."""

TOKENS = "__dew_real_tokens"
"""The field a training batch holds its rows' real tokens in, each a two-word count (`dew.state.TokenCount`,
`[rows, 2]`), as the trainer counts them (`dew.training.model_flops.prepare_counts`)."""

ROW_COUNTS = frozenset({TRAINING_FLOPS, TOKENS})
"""The fields a training batch holds counts of its rows in, whose dimensions past the rows are no
sequence: a batch's placement splits only their rows (`dew.distributed.batches.batch_shardings`)."""


EXAMPLES_CONSUMED = "examples_consumed"
"""A training batch's column of the source examples each row is the last of, int32, in a run bounded in
examples (`dew.data.pipeline.CONSUMED`): the batch's sum over its real rows is the examples its dispatch
consumes, which the trainer's step adds to the run's clock (`TrainState.consumed`) and takes out of the
batch the objective sees. A repeat filling out a short batch holds none."""


CLOSES_WINDOW = "closes_window"
"""A training batch's step-wide flag, in a run bounded in examples that counts no steps ahead: whether it
is the last its stream holds, so the update window it ends commits over the microbatches it holds however
few (`dew.training.transaction.Transaction.prepare_attempt`), where a window of a whole update's would be
left open, and the examples it consumed with it, as the stream ends."""

CONSUMED_COUNT = "consumed_count"
"""A training batch's host field of the examples it consumes (`ConsumedCount`), which the trainer counts
as it prepares the batch, so its loop reads the run's progress without waiting on its devices."""


@dataclasses.dataclass(frozen=True)
class ConsumedCount:
    """A training batch's consumed examples as its host counted them before placing it, the sum of its
    `EXAMPLES_CONSUMED` column: an object no device holds (`dew.distributed.batches.split_fields`)."""

    examples: int


PHASE = "data_phase"
"""A training batch's host field of the data phase it was read in (`Phase`), which a phased stream sets on
every batch it delivers (`dew.data.dataset.PhasedStream`), so a step knows its phase on the host whoever
read the batch ahead of it; a batch of a run in no phases holds none, its phase the first."""


DRAWS = "data_draws"
"""A training batch's host field of the draws of corpora phases share that it trains (`Draws`), which a
phase on its own stream reads off each batch and drops before the run sees it
(`dew.data.dataset.StepPhases`), so the next phase continues each shared corpus from them."""


@dataclasses.dataclass(frozen=True)
class Draws:
    """The draws of a phase's shared corpora a batch trains (`DRAWS`), each `(node, member, pull,
    position)` (`dew.data.pipeline.Draw`): an object no device holds."""

    draws: tuple[tuple[str, str, int, JSON], ...]


@dataclasses.dataclass(frozen=True)
class Phase:
    """The data phase a training batch was read in, by its place among the run's phases (`PHASE`): an
    object no device holds (`dew.distributed.batches.split_fields`)."""

    index: int


def padded_rows(rows: int, count: int) -> tuple[np.ndarray, np.ndarray]:
    """The rows `count` places hold of `rows` real ones, cycling through them, and which places hold
    a repeat: the rule a batch filled out with its own rows (`dew.data.dataset.FilledBatch`) and a
    request's rows padded to its devices (`dew.nn.inputs.RowPlan`) both follow. Places to fill from
    no rows are refused: there is nothing to repeat."""
    if count and not rows:
        raise ValueError(f"{count} places can't repeat rows of none")
    places = np.arange(count)
    return places % rows, places >= rows


FLAT = "flat"
"""The metadata key of a `Coordinates` field a call's flat layout gives (`LAID_FIELDS`): the flat field's
name."""

VALIDITY_FIELD = "attention_mask"
"""The token field that marks real slots. Absent means every slot is real."""

SEGMENTS_FIELD = "segment_ids"
"""The token field that numbers each slot's document. Absent means one document a row."""

POSITIONS_FIELD = "positions"
"""The token field that holds each slot's place. Absent means each slot's own, counted from its row's
start."""


COORDINATES_FIELD = "coordinates"
"""The token field that holds the tokens' `Coordinates`, which a decoder reads in place of the
validity field, `segment_ids` and `positions`."""

TEXT_KEY = "text"
"""Batch key the token pipeline packs `[B, seq_len + 1]` int32 ids under."""

TEACHER_TEXT = "teacher_text"
"""Batch key of a distillation teacher's own view of each row (`dew.objectives.distillation`): its token ids
`[B, St]` in the student's vocabulary, which the teacher reads in place of the student's (a context only the
teacher sees before them, `dew.data.steps.text.Prefixed`), packed along an axis of its own beside the
student's tokens (`dew.data.pipeline.Pack.along`), its documents' coordinates its own. Its other token
fields lie beside it under `teacher_` and their names (`teacher_text_roles`, its roles), which the teacher
reads under theirs (`distillation.teacher_view`)."""

TEACHER_POSITIONS = "teacher_positions"
"""Batch key, beside `TEACHER_TEXT`, of each student token's place in the teacher's view `[B, seq_len + 1]`:
the teacher position whose next-token distribution the student's at that token is distilled toward, counted
from its document's first teacher token, -1 where none is. A view without it is laid out as the student's
tokens are, each token paired with its own place in its document."""

BLOCKS_FIELD = "block_groups"
"""The token field that numbers the tokens' blocks, which the attention layers that read blocks see whole
(`AttentionMetadata.block_groups`, `prefix_blocks`)."""


def token_id(value: object, *, where: str) -> int:
    """`value` read as one token id: a Python or NumPy integer, not a bool,
    from 0 through int32's largest. Every parser of ids, a dataset's or a
    request's, reads them by this law; `where` names what held the value."""
    if (not isinstance(value, (int, np.integer)) or isinstance(value, (bool, np.bool_))
            or not 0 <= int(value) <= np.iinfo(np.int32).max):
        raise ValueError(f"{where} holds token ids, nonnegative int32 integers, got {value!r}")
    return int(value)


def token_ids(values: object, *, where: str) -> list[int]:
    """`values` read as a nonempty row of token ids by `token_id`'s law: a list, a tuple or a
    one-dimensional NumPy array, as a tokenizer, a dataset's column or a step of Dew's own
    (`dew.data.text.Tokenize`) holds them."""
    if isinstance(values, np.ndarray) and values.ndim == 1:
        values = values.tolist()
    if not isinstance(values, (list, tuple)) or not values:
        raise ValueError(f"{where} holds a nonempty row of token ids, got {values!r}")
    return [token_id(token, where=where) for token in values]


type Path = tuple[str, ...]


type PathFilter = Callable[[Path], bool]
"""A function that selects leaves of a variables tree by the tuple of dict keys above them.

One filter type is used for the EMA selection, for `optax.multi_transform`
labels and for frozen subtrees."""


def everything(path: Path) -> bool:
    return True


def under(*prefix: str) -> PathFilter:
    """Return a filter that accepts the leaves below `prefix`.

    For example, `under("params", "context_encoder")`.
    """
    return lambda path: path[:len(prefix)] == prefix


def select(tree: Variables, keep: PathFilter) -> Variables:
    """Return the subtree of `tree` whose leaves `keep` accepts, nested the same way.

    A branch with no accepted leaf is dropped, so the result is what the EMA
    stores and what `merge` puts back. Raises `ValueError` when `keep`
    accepts no leaf at all.
    """
    def prune(node, path):
        if isinstance(node, Mapping):
            kept = {name: prune(child, (*path, name)) for name, child in node.items()}
            return {name: child for name, child in kept.items() if child is not None} or None
        return node if keep(path) else None

    selected = prune(tree, ())
    if not selected:
        raise ValueError("the filter selected no leaf of the variables tree")
    return selected


def without(tree: Variables, paths: Sequence[Sequence[str]]) -> Variables:
    """`tree` without the subtree at each of `paths`, a path the tree does not hold left as it is: `tree`
    itself where it holds none of them, each subtree it keeps the object it was, which a reader finding a
    subtree by identity reads as stored (`dew.training.narrow.stored_root`; row 17557)."""
    kept = dict(tree)
    for path in paths:
        name, *rest = path
        if name in kept:
            if rest:
                held = kept[name]
                kept[name] = without(held, [rest]) if isinstance(held, Mapping) else held
            else:
                del kept[name]
    return tree if kept.keys() == tree.keys() and all(kept[name] is tree[name] for name in kept) else kept


def at_path(tree, path: Sequence[str]):
    """The subtree of `tree` at `path`, or None where `tree` holds none."""
    for key in path:
        tree = tree.get(key) if isinstance(tree, Mapping) else None
    return tree


def placed_at(tree, path: Sequence[str], value):
    """`tree` with `value` at `path`, its spine copied and missing nodes made."""
    if not path:
        return value
    return {**tree, path[0]: placed_at(tree.get(path[0], {}), path[1:], value)}


PARAMETER_ROOTS = (("params",), (FROZEN,))
"""The collections of a variables tree that hold a model's parameters, which a run's loaders read
and a storage dtype casts: the trained ones and the frozen."""


def under_roots(path: tuple, roots: tuple[tuple[str, ...], ...]) -> bool:
    """Whether the leaf at `path` (a tree path of `DictKey`s) lies under one of `roots`, each a path of
    names: the parameters a load stores in its `param_dtype` (`PARAMETER_ROOTS`), the rest as written."""
    return any(path[:len(root)] == tuple(jax.tree_util.DictKey(name) for name in root) for root in roots)


def freeze(variables: Variables, trainable: PathFilter) -> Variables:
    """Move the `params` leaves that `trainable` rejects into the `FROZEN` collection.

    `trainable` sees full leaf paths, `("params", ...)`. A tree already split
    keeps training the leaves its `params` hold, beside those `trainable`
    takes from either collection, and keeps the rest frozen: an adapter
    attached over another keeps both training. Raises `ValueError` when the
    split keeps every leaf or none, since then there is nothing to split.
    """
    # A leaf is what a dict holds, a parameter's box as its array (as `select` walks it), so a draw
    # splits in the boxes its modules made it in.
    training = (frozenset() if FROZEN not in variables else frozenset(
        ("params", *path) for path in traverse_util.flatten_dict(variables["params"])))
    variables = thaw(variables)

    def trains(path: Path) -> bool:
        return path in training or trainable(path)

    paths = [("params", *path) for path in traverse_util.flatten_dict(variables["params"])]
    kept = sum(map(trains, paths))
    if kept in (0, len(paths)):
        raise ValueError(
            f"trainable keeps {kept} of {len(paths)} parameter leaves, which "
            f"{'freezes' if kept else 'trains'} nothing")
    moving = select(variables, lambda path: path[0] == "params" and trains(path))
    frozen = select(variables, lambda path: path[0] == "params" and not trains(path))
    return {**variables, "params": moving["params"], FROZEN: frozen["params"]}


def thaw(variables: Variables) -> Variables:
    """Undo `freeze`, merging the frozen leaves back into one `params` collection.

    The flags of a packed group's frozen members (`PACKED_FROZEN`) go with the split they describe.
    Variables without either collection are returned unchanged, and a part that trains nothing (`part`
    of a frozen module) holds its frozen leaves alone.
    """
    if FROZEN not in variables and PACKED_FROZEN not in variables:
        return variables
    rest = {name: value for name, value in variables.items() if name not in (FROZEN, PACKED_FROZEN)}
    return {**rest, "params": merge(variables.get(FROZEN, {}), variables.get("params", {}))}


def unboxed[Tree](tree: Tree) -> Tree:
    """`tree` with each box of axis metadata (`nn.with_logical_partitioning`'s) replaced by the value it
    holds, as stored: how a tree enters Dew. No constraint its names would apply is applied, which
    `LogicallyPartitioned.unbox` (and `nn.unbox`) applies under an active mesh and bound Flax rules: Dew
    places the arrays from its run's own table (`Objective.parameter_axes`), in one place. A tree that
    holds no box is the caller's own, as `dicts` keeps it, so a placement writing each placed leaf into
    the dict that held it writes into the caller's."""
    def boxed(leaf) -> bool:
        return isinstance(leaf, meta.Partitioned)

    if not any(boxed(leaf) for leaf in jax.tree.leaves(tree, is_leaf=boxed)):
        return tree
    return jax.tree.map(lambda leaf: leaf.unbox(apply_constraint=False) if boxed(leaf) else leaf, tree,
                        is_leaf=boxed)


def dicts[Tree](tree: Tree) -> Tree:
    """`tree` (a variables tree, or a state holding several) with every container mapping a dict: a tree
    that holds a mapping of the kinds Flax's `unfreeze` makes dicts of (a `FrozenDict`, a dict of
    another type, an `OrderedDict`) anywhere, under a mapping, a sequence or any other node, rebuilt
    over the same leaves with each one a dict, any other the caller's own tree. `unfreeze` itself stops
    at a list. A record that is a mapping of its own kind (an optimizer's `nnx.State`) stays as it is,
    its contents read the same way. The trees an objective holds, the state's and a step's
    written-back collections are dicts, so that a placement writing each placed leaf into the dict
    that held it (`dew.distributed.host.stream`) writes into the objective's tree, and every tree of a
    step has the state's structure."""
    nodes = jax.tree.leaves(
        tree, is_leaf=lambda node: isinstance(node, (dict, FrozenDict)) and type(node) is not dict)
    if not any(isinstance(node, (dict, FrozenDict)) and type(node) is not dict for node in nodes):
        return tree
    return jax.tree.map(
        lambda node: ({key: dicts(value) for key, value in node.items()}
                      if isinstance(node, (dict, FrozenDict)) and type(node) is not dict else node),
        tree, is_leaf=lambda node: isinstance(node, (dict, FrozenDict)) and type(node) is not dict)


def owned_dicts[Tree](tree: Tree) -> Tree:
    """`tree` as a state holds its trees: every mapping a dict (`dicts`), the containers the
    state's own, so nothing the state does to them reaches the caller's tree."""
    return jax.tree.map(lambda leaf: leaf, dicts(tree))


PROBES = "cotangent_probes"
"""The collection a step's cotangent probes ride in, laid out by the model calls that read them
(`dew.nn.inspection.tapped`)."""

PARTS = "__parts__"
"""The key under which a step's observations and probes of a model applied in parts (a decision run's backbone
and head, a PPO run's policy and critic) hold each part's tree by its name in the model's variables
(`dew.nn.inspection.in_parts`): a key of those trees' own, as their summaries' (`dew.nn.inspection.SOWN`)
and probes' (`PROBE`) are, which names no module."""


def part(variables: Variables, name: str) -> Variables:
    """Cut the `name` subtree out of every collection that holds one: one
    module's own tree out of an objective's that nests several under each
    collection, `params/policy` and `frozen/policy`, so an adapted module's
    base comes with its factors. A step's cotangent probes, laid out as the
    objective nests what its model calls sow, give `name`'s where it nests
    them under `name`, else pass whole (`PROBES`)."""
    cut = {collection: subtree[name] for collection, subtree in variables.items()
           if collection != PROBES and name in subtree}
    return cut if PROBES not in variables else {**cut, PROBES: probed(variables, name)[PROBES]}


def probed(variables: Variables, name: str | None) -> Variables:
    """`variables` with a step's cotangent probes cut to those its objective nests under `name`, what one
    of its model calls sows (`dew.nn.inspection.probes_of`), a part's of a model applied in parts
    (`PARTS`), all of them where it nests none there; none with `name` None, for a call whose cotangent
    the step does not summarize (a pass under no gradient)."""
    if PROBES not in variables:
        return variables
    rest = {collection: tree for collection, tree in variables.items() if collection != PROBES}
    if name is None:
        return rest
    # A model applied in parts holds each part's probes under its name (`PARTS`).
    probes = variables[PROBES].get(PARTS, variables[PROBES])
    return {**rest, PROBES: probes.get(name, probes)}


def leaves_by_path(tree: Variables) -> dict[tuple[str, ...], jax.Array]:
    """Every leaf of a variables subtree, by its dict-key path: a node that is no mapping is one leaf, whole
    (a quantized kernel with its scales, Qwix's struct dataclasses a served model's params hold)."""
    return {tuple(entry.key for entry in path): leaf
            for path, leaf in jax.tree_util.tree_leaves_with_path(
                unboxed(tree), is_leaf=lambda node: node is not None and not isinstance(node, Mapping))}


def sown_nodes(tree, *markers: str) -> list[tuple[tuple[str, ...], Mapping]]:
    """Find every node of a sown collection that holds all of `markers`, with
    its path: the module path that sowed it.

    A sown collection nests by module path, so what a layer sowed is the
    branch that names the keys it sowed under. The search stops at such a
    branch rather than descending into the arrays below it, and walks the
    children it does descend into in sorted key order.
    """
    found: list[tuple[tuple[str, ...], Mapping]] = []

    def visit(node, path: tuple[str, ...]) -> None:
        if not isinstance(node, Mapping):
            return
        if all(marker in node for marker in markers):
            found.append((path, node))
            return
        for key in sorted(node):
            visit(node[key], (*path, key))

    visit(tree, ())
    return found


def sown_calls(tree, *markers: str) -> list[tuple[tuple[str, ...], tuple]]:
    """Every call of a module that sowed all of `markers` (`sown_nodes`), with its module path: what the call
    sowed under each marker, in `markers`' order, a path's calls in the order they ran. A module called
    more than once in a forward sows once a call, each an application of the same weights: a layer a loop
    runs again, once a pass (`dew.nn.backbones.decoder_stack.BY_CALL`), each call's after the last's
    (`sows_appended`)."""
    return [(path, call) for path, node in sown_nodes(tree, *markers)
            for call in zip(*(node[marker] for marker in markers), strict=True)]


def sows_appended(held: Mapping, sown: Mapping, ran: jax.Array | None = None) -> dict:
    """A collection's `held` entries with a call's `sown` ones appended (`_appended`): what a module called
    again sows after its calls before (`sown_calls`), a looped layer's pass
    (`dew.nn.backbones.decoder_stack.PassView`), a head read at each exit, a pass of a denoiser. Where
    `ran` says whether the call ran (a looped pass a count given per call reaches, whose skipped passes sow
    zeros), a value it sows replaces a held one only where it ran, so the last report a pass made stands,
    not a skipped pass's (row 17129); a tuple extends the held one either way, its reader weighing a
    skipped call's entries by the count it gave."""
    return {**held, **{name: _appended(held.get(name), value, ran) for name, value in sown.items()}}


def _appended(held, sown, ran: jax.Array | None = None):
    """`held` with `sown` appended at each leaf: a sown tuple extends the held one, a mapping merges
    key by key, and any other value replaces the held one, as a sow's reduction does, where the call
    `ran`."""
    if isinstance(sown, Mapping):
        merged: dict[str, object] = dict(held or {})
        for name, value in sown.items():
            merged[name] = _appended(merged.get(name), value, ran)
        return merged
    if isinstance(sown, tuple):
        return (*(held or ()), *sown)
    return sown if ran is None or held is None else jnp.where(ran, sown, held)


__all__ = [
    "BLOCKS_FIELD",
    "COORDINATES_FIELD",
    "EXAMPLE_ROWS",
    "FROZEN",
    "LOOP_PASSES",
    "PARAMETER_ROOTS",
    "PHASE",
    "TEACHER_POSITIONS",
    "TEACHER_TEXT",
    "TEXT_KEY",
    "VALIDITY_FIELD",
    "VALID_ROWS",
    "Batch",
    "Path",
    "PathFilter",
    "Phase",
    "Variables",
    "dicts",
    "everything",
    "freeze",
    "leaves_by_path",
    "merge",
    "owned_dicts",
    "padded_rows",
    "part",
    "select",
    "sown_calls",
    "sown_nodes",
    "sows_appended",
    "thaw",
    "token_id",
    "token_ids",
    "under",
    "without",
]
