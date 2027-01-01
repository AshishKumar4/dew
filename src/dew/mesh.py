"""The mesh facts every layer reads, below the models and the data alike: the names of a mesh's axes
(`MESH_AXES`), the ones a batch's rows split over (`BATCH_AXES`), the default table of rules that
places each logical axis on them (`DEFAULT_RULES`, or a layout's in flax's context, `axis_rules`),
the spec those rules give an array (`logical_spec`), which axes a batch's rows split over on a mesh
(`row_axes`, `batch_axes`), and the refusal of a layout that does not run (`LayoutRefused`). The
models' layout (`dew.nn.sharding`) constrains and maps their arrays by these, and a run's data shares
(`dew.data.dataset.DataPartition.of`) read the rows' axes here."""

from __future__ import annotations

import contextlib
import math
from collections.abc import Callable, Collection, Iterable, Iterator, Sequence

import jax
from flax import linen as nn
from flax.linen import spmd
from jax.core import ShapedArray

from dew import _cache

DILOCO_AXIS = 'diloco'
"""The axis of DiLoCo's replica groups (`dew.training.diloco`), outermost: each group trains its own
inner copy of the model on its own rows, every axis below it inside the group, and the groups meet only
when the outer model averages them. No model's rule names it: a step's model runs inside one group."""
DATA_AXIS = 'data'
EXPERT_AXIS = 'expert'
FSDP_AXIS = 'fsdp'
TENSOR_AXIS = 'tensor'
SEQUENCE_AXIS = 'sequence'
STAGE_AXIS = 'stage'
"""The axes of a mesh `MeshSpec.build` builds, plus the stage axis a
pipeline mesh adds. They are named here because the attention seam and the
decoder read them off the mesh in context: the sequence axis attention splits
its queries over, and the tensor and stage axes, which hold a width and a
pipeline stage and never a row."""

LOOP_ROWS = 'loop_rows'
"""The logical axis of a loop's tables, a knot or row each (its transition's, its write control's): no rule
places it, so a table stays whole on every device."""


MESH_AXES = (DILOCO_AXIS, DATA_AXIS, EXPERT_AXIS, FSDP_AXIS, TENSOR_AXIS, SEQUENCE_AXIS, STAGE_AXIS)
"""Every mesh's axes, in the order `MeshSpec.build` lays them out."""


BATCH_AXES = (DATA_AXIS, EXPERT_AXIS, FSDP_AXIS)
"""The mesh axes a batch's rows split over, in mesh order. Sequence holds a
slice of the positions, stage the pipeline's stages that hand one batch's
microbatches along, and tensor the widths of Megatron's split, so every
tensor shard computes its share of the width for every row."""

STATE_AXES = (EXPERT_AXIS, FSDP_AXIS, SEQUENCE_AXIS)
"""The axes whose devices hold shares of persistent state (`Layout.state_spec`), in mesh order."""


class LayoutRefused(ValueError):
    """Raised for a mesh layout that a model, an objective or a device set does not run, by design.

    The message names the axis, says why it cannot hold what it would split,
    and gives a layout that runs. Any other error on a layout is a defect.
    It is a ValueError, so a caller that catches ValueError catches it too.
    """


type LogicalAxes = tuple[str | None, ...]
type MeshAxes = str | tuple[str, ...] | None
type LogicalAxisRules = tuple[tuple[str, MeshAxes], ...]


# Rule order is precedence when two logical dimensions target the one mesh
# axis. A name written twice is an ordered pair of choices, the form flax
# documents for `logical_to_mesh_axes`: the second places a dimension the
# first could not, because another dimension of the same array took that
# axis, or because its axes do not divide the dimension (`logical_spec`).
#
# The tensor axis carries Megatron's split. That is the mlp's hidden width
# ('mlp'), the attention's query heads ('heads') and its grouped key and value
# heads ('kv'), the attention width o_proj reads back ('attention'), and the
# vocabulary of the embedding table and the output head ('vocab'). Each of
# those is the output side of one matmul and the input side of the next, so
# splitting it splits both and leaves the block one reduction.
#
# 'embed', the residual width every norm, residual add, rotation and the
# loss share, stays whole on the tensor axis and keeps fsdp: sharding it puts
# a collective between every pair of sublayers. A kernel holding both splits
# in two dimensions as MaxText's rules do, the residual width over fsdp and
# the Megatron width over tensor (the mlp and attention widths name tensor
# first and fsdp second). Split over fsdp and tensor together, those widths
# had GSPMD repeat products on both devices of every pair (1.21 times one
# device's FLOPs, layout_parity's dense decoder on fsdp2_tensor2). The
# vocabulary, which shares no array with a residual, splits fsdp times
# tensor ways.
#
# fsdp alone stores a split: a parameter it splits is gathered whole for
# every use, so which dimension it takes changes no product, only how the
# shards lie in memory. Among the dimensions a rule names it alone for, it
# takes the array's leading one that no other axis took (`logical_spec`),
# whatever the rule order: each shard is then one block of the row-major
# array, so its gather concatenates and its gradient's reduce-scatter cuts,
# as PyTorch's FSDP2 splits every parameter on dim 0 (`fully_shard`).
# Split on the mlp width, the gate and up projections transposed their
# gradients for every update: Llama-3.1-8B over FSDP 2 on two H100 SXMs
# stepped in 537.8 ms, and in 488.0 split on the residual width.
# A name whose rule pairs fsdp with tensor (the vocabulary, the heads) splits
# for a computation, and its rule order stands.
#
# The activation_ names place what a step computes rather than what it
# stores, by the same table: rows over the batch axes, positions over the
# sequence axis, and the widths of Megatron's split over tensor. The residual
# width (activation_embed) has no rule, so it stays whole.
DEFAULT_RULES: LogicalAxisRules = (
    # A bank's experts over the expert axis and fsdp together where the two divide them, else over either,
    # ahead of every width's rule: each device holds its experts whole, leading as fsdp's other splits
    # lead, so Muon iterates each expert's matrices where they lie, where the bank's width over fsdp moved
    # them in and out of each update's Newton-Schulz (an all-to-all each way), and a gather of the bank
    # over fsdp gathers its leading dimension, which XLA lays out major, where a gather of its width made
    # each kernel reading it transpose it first.
    ("exp", (EXPERT_AXIS, FSDP_AXIS)),
    ("exp", EXPERT_AXIS),
    ("exp", FSDP_AXIS),
    # Batching and knot-table stack axes that keep every matrix whole on every device: an explicit None rule
    # lets `sharding.ruled` honor declarations such as compact grouped LoRA `('groups', None, None)` and
    # write-control `(LOOP_ROWS, None, None)` instead of falling back to FSDP shape sharding, while retaining
    # the logical axis for Muon (`muon_axes.BATCH_AXES`).
    ("groups", None),
    (LOOP_ROWS, None),
    ("vocab", (FSDP_AXIS, TENSOR_AXIS)),
    ("mlp", TENSOR_AXIS),
    ("mlp", FSDP_AXIS),
    ("modulation", FSDP_AXIS),
    ("attention", TENSOR_AXIS),
    ("attention", FSDP_AXIS),
    # The gated delta net's projected width (keys, values and their gate),
    # placed like the attention's: the width over the model dimension.
    ("linear", FSDP_AXIS),
    ("embed", FSDP_AXIS),
    ("head_dim", FSDP_AXIS),
    ("heads", (FSDP_AXIS, TENSOR_AXIS)),
    ("kv", (FSDP_AXIS, TENSOR_AXIS)),
    # The latent widths multi-head latent attention compresses through and
    # the sparse indexer's head dim: model-width-like, so they ride fsdp.
    ("index", FSDP_AXIS),
    ("kvlora", FSDP_AXIS),
    ("qlora", FSDP_AXIS),
    ("output", FSDP_AXIS),
    # A projection from the residual width to the heads, q_proj's shape: the
    # rule above gave 'embed' fsdp, so the heads take the tensor axis by
    # itself rather than fall back to replication.
    ("heads", TENSOR_AXIS),
    ("kv", TENSOR_AXIS),
    ("activation_batch", BATCH_AXES),
    ("activation_length", SEQUENCE_AXIS),
    # The positions of a stretch of per-token work that splits no width the
    # tensor axis splits, which every tensor shard would otherwise compute
    # whole (`SPREAD`): over the tensor axis beside the sequence axis, as
    # Megatron's sequence parallelism splits the positions of its norms;
    # over the sequence axis alone where the tensor axis cannot divide them.
    ("activation_spread", (SEQUENCE_AXIS, TENSOR_AXIS)),
    ("activation_spread", SEQUENCE_AXIS),
    ("activation_heads", TENSOR_AXIS),
    ("activation_kv", TENSOR_AXIS),
    ("activation_mlp", TENSOR_AXIS),
    ("activation_vocab", TENSOR_AXIS),
    # A served paged cache's pool splits its pages as the served rows split,
    # one part of the pool per group of rows (`dew.inference.serving`).
    ("pages", BATCH_AXES),
    # Rows too few for every batch axis split over the first ones.
    ("activation_batch", (DATA_AXIS, EXPERT_AXIS)),
    ("activation_batch", DATA_AXIS),
)


def mesh_axes(assignment: MeshAxes) -> tuple[str, ...]:
    """Read one entry of a spec or a rule as the mesh axes it names."""
    if assignment is None:
        return ()
    return (assignment,) if isinstance(assignment, str) else tuple(assignment)


def placed_once(entries: Sequence[MeshAxes], reserved: Iterable[str] = ()) -> tuple[MeshAxes, ...]:
    """`entries`, a placement's dimensions' mesh axes in order, each keeping only the axes no earlier one
    places nor `reserved` holds (None where none remain): a mesh axis places the first dimension that names
    it, as a product's output placed from its operands' dimensions takes them (`xla_products.
    ragged_placement`, `gemm_route.cells_mapped`, `sharding.contracted_alike`: its summed axes reserved)."""
    used: set[str] = set(reserved)
    placed = []
    for entry in entries:
        kept = tuple(axis for axis in mesh_axes(entry) if axis not in used)
        used.update(kept)
        placed.append(None if not kept else kept[0] if len(kept) == 1 else kept)
    return tuple(placed)


def spec_axes(spec: jax.sharding.PartitionSpec) -> set[str]:
    """Every mesh axis `spec` places a dimension on (its `partitions`, so a spec carrying a sum still to take,
    `reduced` or `unreduced`, reads as its placement alone; an entry left to the partitioner, `UNCONSTRAINED`,
    places none)."""
    return {axis for entry in spec.partitions if entry is not jax.sharding.PartitionSpec.UNCONSTRAINED
            for axis in mesh_axes(entry)}


def spec_partitions(spec: jax.sharding.PartitionSpec, ndim: int | None = None) -> tuple:
    """Dimension entries of `spec` without iterating `spec` directly (which JAX refuses when `unreduced` or
    `reduced` is non-empty), padded with trailing `None`s to `ndim` when given."""
    parts = tuple(spec.partitions)
    if ndim is None or len(parts) >= ndim:
        return parts
    return (*parts, *(None,) * (ndim - len(parts)))


def summed_over(spec: jax.sharding.PartitionSpec, axes: frozenset[str], *,
                partitions: tuple | None = None) -> jax.sharding.PartitionSpec:
    """`spec` with its sums still to take (`reduced`, `unreduced`) over `axes` alone (and optional
    `partitions` replacement in one `PartitionSpec.update`), preserving `UNCONSTRAINED` entries."""
    unreduced = spec.unreduced & axes
    return spec.update(
        **({} if partitions is None else {"partitions": partitions}),
        reduced=spec.reduced & axes,
        unreduced=unreduced,
        unreduced_kind=spec.unreduced_kind if unreduced else None,
    )


def with_partitions(spec: jax.sharding.PartitionSpec, partitions: tuple, *,
                    over: Collection[str] | None = None) -> jax.sharding.PartitionSpec:
    """`spec` with `partitions`, preserving `UNCONSTRAINED` sentinels and `reduced`/`unreduced` metadata
    on axes not placed in `partitions` (and within `over` when given; rows 18819, 18823, 17537)."""
    used = spec_axes(jax.sharding.PartitionSpec(*partitions))
    allowed = (spec.reduced | spec.unreduced) - used
    if over is not None:
        allowed &= frozenset(over)
    return summed_over(spec, allowed, partitions=partitions)


def kept_axes(spec: jax.sharding.PartitionSpec, keep: Callable[[str], bool]) -> jax.sharding.PartitionSpec:
    """`spec` with each dimension placed on the mesh axes `keep` admits of its own, in their order (one
    axis's spelled by its name, as `PartitionSpec` canonicalizes it), None where it keeps none; an entry
    left to the partitioner (`UNCONSTRAINED`) as it is, and the sums `spec` still carries (`reduced`,
    `unreduced`) kept. The one filter of a spec's axes: a constraint's Auto axes
    (`dew.nn.sharding.auto_part`), a leaf's placement without the state axes
    (`dew.distributed.placement`), an Explicit region's own (`dew.nn.sharding.gathered_over`)."""
    def kept(entry):
        if entry is jax.sharding.PartitionSpec.UNCONSTRAINED:
            return entry
        axes = tuple(axis for axis in mesh_axes(entry) if keep(axis))
        return axes if axes else None
    return spec.update(partitions=tuple(map(kept, spec.partitions)))


def explicit_placement(aval: ShapedArray) -> jax.sharding.NamedSharding | None:
    """Where the type `aval` (`jax.typeof`'s) places its value where its mesh has an Explicit axis, None
    otherwise. A value no Explicit axis splits on such a mesh (a replicated one) still has its placement:
    the one lookup of an Explicit placement, which `dew.nn.sharding.explicit_spec` narrows to a split, a
    reshard restores (`dew.nn.aligned`), a product infers from its operands (`dew.nn.kernels.xla_products`)
    and a trainer types its batch by (row 8838)."""
    sharding = aval.sharding
    explicit = isinstance(sharding, jax.sharding.NamedSharding) and sharding.mesh.explicit_axes
    return sharding if explicit else None


def merged_partitions(entries: Sequence[tuple[tuple[str, ...], ...]],
                      whole: Collection[int] = ()) -> jax.sharding.PartitionSpec:
    """Merge per-operand per-dimension Explicit axis tuples under JAX's broadcasting sharding rule:
    a dimension with one distinct non-empty axis tuple keeps it (unless in `whole` beside replicated
    operands), while conflicting splits or duplicate axes across dimensions stay replicated (`None`)."""
    common: list[tuple[str, ...]] = []
    used: set[str] = set()
    for dimension, held in enumerate(zip(*entries, strict=True)):
        splits = {axes for axes in held if axes}
        alike = len(set(held)) == 1 or (dimension not in whole and len(splits) == 1)
        axes = next(iter(splits)) if alike and splits else ()
        common.append(() if used & set(axes) else axes)
        used |= set(common[-1])
    return jax.sharding.PartitionSpec(
        *(None if not axes else axes[0] if len(axes) == 1 else axes for axes in common))


def named_partitions(operands: Sequence[tuple[jax.Array, Sequence[str | None]]], names: Sequence[str], *,
                     first: bool = False
                     ) -> tuple[jax.sharding.Mesh | jax.sharding.AbstractMesh, tuple[MeshAxes, ...]] | None:
    """Where an Explicit axis places any of `operands`, each an array beside the name of each of its axes'
    dimension (None for an axis no name holds), the mesh and the axes each of `names` is split over as JAX
    places an elementwise result from them (`merged_partitions`, in `names`' order: an axis an earlier name
    holds a later one's no more), an operand of no such dimension leaving it to the others; None elsewhere.
    A walk's rows and channels from its keys, values, documents, parameters and carry, whatever their ranks
    (`dew._rime.composites.walks`, `dew.nn.kernels.diagonal.channel_plan`). With `first`, each name split as
    the first operand splitting its dimension splits it, each axis placing the first name that holds it
    (`placed_once`), where conflicting splits would stay replicated: the one placement a map lays its
    operands at, none copied whole to every device (`dew.nn.sharding.row_shards`)."""
    placed = [explicit_placement(jax.typeof(x)) for x, _ in operands]
    mesh = next((each.mesh for each in placed if each is not None), None)
    if mesh is None:
        return None
    entries = []
    for (x, dimensions), each in zip(operands, placed, strict=True):
        stood = spec_partitions(each.spec, x.ndim) if each is not None else (None,) * x.ndim
        held = dict(zip(dimensions, stood, strict=True))
        entries.append(tuple(mesh_axes(held.get(name)) for name in names))
    if not first:
        return mesh, spec_partitions(merged_partitions(entries), len(names))
    return mesh, placed_once([next((axes for axes in held if axes), None)
                              for held in zip(*entries, strict=True)])


def anchor_mesh_scope(
    anchor, *, check_axis_names: bool = False,
) -> tuple[contextlib.AbstractContextManager, jax.sharding.Mesh | jax.sharding.AbstractMesh | None]:
    """Resolve the active mesh scope and effective mesh from one `anchor` operand (row 18822)."""
    from jax._src import core as jax_core

    ambient = jax.sharding.get_abstract_mesh()
    if check_axis_names and ambient.axis_names:
        return contextlib.nullcontext(), None
    if not ambient.empty:
        return contextlib.nullcontext(), ambient
    placed = explicit_placement(jax.typeof(anchor))
    sh = None if isinstance(anchor, jax_core.Tracer) else getattr(anchor, "sharding", None)
    if isinstance(sh, jax.sharding.NamedSharding) and isinstance(sh.mesh, jax.sharding.Mesh):
        if jax_core.trace_state_clean():
            return jax.set_mesh(sh.mesh), sh.mesh
        abstract = sh.mesh.abstract_mesh
        return jax.sharding.use_abstract_mesh(abstract), abstract
    if placed is None:
        return contextlib.nullcontext(), None
    abstract = placed.mesh.abstract_mesh
    return jax.sharding.use_abstract_mesh(abstract), abstract


def whole_along(x: jax.Array, axis: int, onto: int | None = None) -> jax.Array:
    """`x` with its dimension `axis` whole on each device where an Explicit axis splits it, its other
    dimensions placed as they were: the one reshard that makes a dimension whole, a local attention's
    sequence (`dew.nn.local_attention`), a packed projection's gate-and-up pair
    (`dew.nn.activations.packed_gated_product`), and an indivisible sequence slice (`slice_sequence`) alike
    (rows 12224, 19014). The mesh axes that split `axis` move onto dimension `onto`, after those splitting
    it already, where together they divide it (one all-to-all, each device keeping its share of the work,
    row 12225), else are gathered."""
    target = whole_along_placement(x, axis, onto)
    return x if target is None else jax.sharding.reshard(x, target)


def sequence_whole[T](tree: T) -> T:
    """`tree`'s arrays with the sequence axis (`SEQUENCE_AXIS`) taken off each dimension it splits, every
    other axis there kept (a tensor axis beside it on the rows, and its sums): what a call of whole
    sequences (`dew.nn.sharding.sequence_shards` 1: one device on the axis, or under `whole`) reads where an
    Explicit mesh typed its operands split over the axis, whose products XLA refuses as typed (queries' and
    keys' logits split twice over it); free over one device. Each other array as it is."""
    def whole(x):
        placed = explicit_placement(jax.typeof(x)) if isinstance(x, jax.Array) else None
        if placed is None or SEQUENCE_AXIS not in spec_axes(placed.spec):
            return x
        kept = kept_axes(placed.spec, lambda axis: axis != SEQUENCE_AXIS)
        return jax.sharding.reshard(x, jax.sharding.NamedSharding(placed.mesh, kept))

    return jax.tree.map(whole, tree)


def whole_along_placement(x, axis: int, onto: int | None = None) -> jax.sharding.NamedSharding | None:
    """The placement `whole_along` reshards `x` to, read from its type alone (`x` an array or its abstract
    value, `jax.ShapeDtypeStruct`): None where no Explicit axis splits dimension `axis`, nothing to move."""
    placed = explicit_placement(jax.typeof(x))
    if placed is None or not (spec_axes(placed.spec) & set(placed.mesh.explicit_axes)):
        return None
    ndim = len(x.shape)
    entries = list(spec_partitions(placed.spec, ndim))
    if entries[axis] is None:
        return None
    moved, entries[axis] = mesh_axes(entries[axis]), None
    if onto is not None:
        joined = (*mesh_axes(entries[onto]), *moved)
        if x.shape[onto] % math.prod(placed.mesh.shape[name] for name in joined) == 0:
            entries[onto] = joined[0] if len(joined) == 1 else joined
    return jax.sharding.NamedSharding(placed.mesh, with_partitions(placed.spec, tuple(entries)))


def _place_explicit(entry, assigned: tuple[str, ...], explicit: set[str]):
    """Replace Explicit axes in partition `entry` with `assigned`, keeping non-Explicit/UNCONSTRAINED."""
    if entry is jax.sharding.PartitionSpec.UNCONSTRAINED:
        return entry
    combined = (*assigned, *(n for n in mesh_axes(entry) if n not in explicit))
    return None if not combined else combined[0] if len(combined) == 1 else combined


def align_contracted_pair(
    lhs: jax.Array, rhs: jax.Array, dim_l: int, dim_r: int, *,
    only_if: frozenset[str] = frozenset(),
) -> tuple[jax.Array, jax.Array, tuple[str, ...]]:
    """Align Explicit contracted axes `(dim_l, dim_r)` of `(lhs, rhs)` to one canonical `common` tuple
    so `shard_map` over `common` always sees exact matching specs (and never a non-prefix subset)."""
    left, right = explicit_placement(jax.typeof(lhs)), explicit_placement(jax.typeof(rhs))
    if left is None or right is None or left.spec.unreduced or right.spec.unreduced:
        return lhs, rhs, ()
    explicit = set(left.mesh.explicit_axes)
    unconstrained = jax.sharding.PartitionSpec.UNCONSTRAINED
    lefts = list(spec_partitions(left.spec, lhs.ndim))
    rights = list(spec_partitions(right.spec, rhs.ndim))
    mine = () if lefts[dim_l] is unconstrained else tuple(
        n for n in mesh_axes(lefts[dim_l]) if n in explicit)
    theirs = () if rights[dim_r] is unconstrained else tuple(
        n for n in mesh_axes(rights[dim_r]) if n in explicit)
    common = tuple(n for n in mine if n in theirs)
    if not common or (only_if and not (only_if & set(common))):
        return lhs, rhs, ()
    lefts[dim_l] = _place_explicit(lefts[dim_l], common, explicit)
    rights[dim_r] = _place_explicit(rights[dim_r], common, explicit)
    if lefts != list(spec_partitions(left.spec, lhs.ndim)):
        lhs = jax.sharding.reshard(lhs, jax.sharding.NamedSharding(
            left.mesh, with_partitions(left.spec, tuple(lefts))))
    if rights != list(spec_partitions(right.spec, rhs.ndim)):
        rhs = jax.sharding.reshard(rhs, jax.sharding.NamedSharding(
            right.mesh, with_partitions(right.spec, tuple(rights))))
    return lhs, rhs, common


def contracted_placement(
    lhs: jax.Array, rhs: jax.Array, dimension_numbers, *, separate_collectives: bool = False,
) -> tuple[jax.Array, jax.Array, jax.sharding.NamedSharding | None, tuple[str, ...]]:
    """Align Explicit placements on `lhs` and `rhs` for a contraction over `dimension_numbers` and
    return `(lhs, rhs, out_placed, summed)`.

    Contracted pairs split on both sides keep their shared Explicit axes (`summed`) in one canonical
    order on both operands; with `separate_collectives=True`, one-sided Explicit contracted splits
    are gathered ahead of the dot so a wrapped local dot needs no collective. Output ownership across
    batch, left-free, and right-free dimensions is derived via `placed_once(..., reserved=summed)`
    independently of `summed`: every batch pair aligns both operands to the same ordered Explicit
    axes (dropping any conflicting one-sided contracted axis), and any free dimension losing an
    Explicit axis is resharded ahead of the dot, preserving unrelated `reduced` metadata via
    `with_partitions` and non-Explicit/UNCONSTRAINED entries. `out_placed` is returned when `summed` is
    non-empty."""
    if not (isinstance(lhs, jax.Array) and isinstance(rhs, jax.Array)):
        return lhs, rhs, None, ()
    left, right = explicit_placement(jax.typeof(lhs)), explicit_placement(jax.typeof(rhs))
    if left is None or right is None or left.spec.unreduced or right.spec.unreduced:
        return lhs, rhs, None, ()
    explicit = set(left.mesh.explicit_axes)
    (left_contracted, right_contracted), (left_batch, right_batch) = dimension_numbers
    lefts = list(spec_partitions(left.spec, lhs.ndim))
    rights = list(spec_partitions(right.spec, rhs.ndim))
    unconstrained = jax.sharding.PartitionSpec.UNCONSTRAINED

    def _axes(entry) -> tuple[str, ...]:
        return () if entry is unconstrained else mesh_axes(entry)

    summed: list[str] = []
    for a, b in zip(left_contracted, right_contracted, strict=True):
        mine = tuple(n for n in _axes(lefts[a]) if n in explicit)
        theirs = tuple(n for n in _axes(rights[b]) if n in explicit)
        if mine and theirs:
            common = tuple(n for n in mine if n in theirs)
            lefts[a] = _place_explicit(lefts[a], common, explicit)
            rights[b] = _place_explicit(rights[b], common, explicit)
            summed.extend(n for n in common if n not in summed)
        elif separate_collectives and (mine or theirs):
            lefts[a] = _place_explicit(lefts[a], (), explicit)
            rights[b] = _place_explicit(rights[b], (), explicit)

    left_free = [d for d in range(lhs.ndim) if d not in left_contracted and d not in left_batch]
    right_free = [d for d in range(rhs.ndim) if d not in right_contracted and d not in right_batch]
    batch_entries = []
    for d_l, d_r in zip(left_batch, right_batch, strict=True):
        la = tuple(n for n in _axes(lefts[d_l]) if n in explicit)
        ra = tuple(n for n in _axes(rights[d_r]) if n in explicit)
        picked = tuple(n for n in la if n in ra) if (la and ra) else (la or ra)
        batch_entries.append(None if not picked else picked[0] if len(picked) == 1 else picked)
    entries = [
        *batch_entries,
        *(tuple(n for n in _axes(lefts[d]) if n in explicit) for d in left_free),
        *(tuple(n for n in _axes(rights[d]) if n in explicit) for d in right_free),
    ]
    owned = placed_once(entries, reserved=summed)
    batch_owned = owned[:len(left_batch)]
    batch_axes = {n for entry in batch_owned for n in mesh_axes(entry)}
    if batch_axes:
        for a, b in zip(left_contracted, right_contracted, strict=True):
            lefts[a] = _place_explicit(lefts[a], tuple(
                n for n in _axes(lefts[a]) if n in explicit and n not in batch_axes), explicit)
            rights[b] = _place_explicit(rights[b], tuple(
                n for n in _axes(rights[b]) if n in explicit and n not in batch_axes), explicit)
    for (d_l, d_r), out_entry in zip(zip(left_batch, right_batch, strict=True), batch_owned, strict=True):
        ordered = mesh_axes(out_entry)
        lefts[d_l] = _place_explicit(lefts[d_l], ordered, explicit)
        rights[d_r] = _place_explicit(rights[d_r], ordered, explicit)
    for d, out_entry in zip(left_free, owned[len(left_batch):len(left_batch) + len(left_free)], strict=True):
        kept = set(mesh_axes(out_entry))
        lefts[d] = _place_explicit(lefts[d], tuple(
            n for n in _axes(lefts[d]) if n in explicit and n in kept), explicit)
    for d, out_entry in zip(right_free, owned[len(left_batch) + len(left_free):], strict=True):
        kept = set(mesh_axes(out_entry))
        rights[d] = _place_explicit(rights[d], tuple(
            n for n in _axes(rights[d]) if n in explicit and n in kept), explicit)

    if lefts != list(spec_partitions(left.spec, lhs.ndim)):
        lhs = jax.sharding.reshard(lhs, jax.sharding.NamedSharding(
            left.mesh, with_partitions(left.spec, tuple(lefts))))
    if rights != list(spec_partitions(right.spec, rhs.ndim)):
        rhs = jax.sharding.reshard(rhs, jax.sharding.NamedSharding(
            right.mesh, with_partitions(right.spec, tuple(rights))))
    out_placed = (jax.sharding.NamedSharding(left.mesh, jax.sharding.PartitionSpec(*owned))
                  if summed else None)
    return lhs, rhs, out_placed, tuple(summed)


def slice_sequence(values: jax.Array, start: int | None = None, stop: int | None = None) -> jax.Array:
    """Slice `values[:, start:stop]` along axis 1 while handling Explicit sequence splits: slices directly
    whenever the sliced width divides axis 1's Explicit shard count (preserving the split without gathering),
    and shares the indivisible-width gather with `whole_along` (rows 18806, 18981, 19014)."""
    placed = explicit_placement(jax.typeof(values))
    if placed is None or values.ndim < 2:
        return values[:, start:stop]
    entries = spec_partitions(placed.spec, values.ndim)
    seq_axes = tuple(a for a in mesh_axes(entries[1]) if a in placed.mesh.explicit_axes)
    if not seq_axes:
        return values[:, start:stop]
    lo, hi, _ = slice(start, stop).indices(values.shape[1])
    if lo == 0 and hi == values.shape[1]:
        return values
    width = max(0, hi - lo)
    shards = math.prod(placed.mesh.shape[a] for a in seq_axes)
    if width % shards == 0 and not placed.spec.unreduced:
        return values.at[:, lo:hi].get(out_sharding=placed)
    sliced = whole_along(values, 1)[:, lo:hi]
    return jax.sharding.reshard(sliced, placed) if width % shards == 0 else sliced


def sums_taken[T](tree: T, *, axes: Collection[str] | None = None) -> T:
    """`tree` with each array whose type holds partial sums still to take over `axes` (or every
    `unreduced` axis where `axes` is None) resharded to their sum, its placement otherwise its type's, as
    a nonlinear operation or `inferred_like` reads it, which JAX refuses on partial sums; one whose type
    states a `reduced` axis and every other leaf as it is (rows 17929, 18981)."""
    from jax._src import core as jax_core

    target_axes = None if axes is None else frozenset(axes)
    summed: dict[int, jax.Array] = {}

    def taken(leaf):
        if not isinstance(leaf, jax.Array):
            return leaf
        concrete = not isinstance(leaf, jax_core.Tracer)
        sharding = leaf.sharding if concrete else jax.typeof(leaf).sharding
        if not isinstance(sharding, jax.sharding.NamedSharding) or not sharding.spec.unreduced:
            return leaf
        resolve = sharding.spec.unreduced if target_axes is None else (sharding.spec.unreduced & target_axes)
        if not resolve:
            return leaf
        # One sum an operand however often the call passes it, which the call then finds one value.
        if id(leaf) not in summed:
            left = sharding.spec.unreduced - resolve
            resolved = sharding.spec.update(
                unreduced=left,
                unreduced_kind=sharding.spec.unreduced_kind if left else None,
            )
            if concrete:
                summed[id(leaf)] = jax.sharding.reshard(
                    leaf,
                    jax.sharding.NamedSharding(sharding.mesh, resolved, memory_kind=sharding.memory_kind),
                )
            else:
                with jax.sharding.use_abstract_mesh(sharding.mesh.abstract_mesh):
                    summed[id(leaf)] = jax.sharding.reshard(leaf, resolved)
        return summed[id(leaf)]

    return jax.tree.map(taken, tree)


def over_arrays[Result](operation: Callable[..., Result], args: tuple, kwargs: dict
                        ) -> tuple[Callable[..., Result], list[jax.Array]]:
    """`operation` of `args` and `kwargs` as a function of their arrays alone, in order, and those arrays:
    every other leaf held as given, as a map or a marked call takes a call's arrays alone."""
    leaves, structure = jax.tree.flatten((args, kwargs))
    at = tuple(index for index, leaf in enumerate(leaves) if isinstance(leaf, jax.Array))
    arrays = [leaves[index] for index in at]
    # A marked call holds this closure between traces. Its array inputs belong to the call alone.
    for index in at:
        leaves[index] = None
    template = tuple(leaves)

    def call(*arrays):
        held = list(template)
        for index, array in zip(at, arrays, strict=True):
            held[index] = array
        given, keywords = jax.tree.unflatten(structure, held)
        return operation(*given, **keywords)

    return call, arrays


def inferred_like[**Given, Out](function: Callable[Given, Out],
                                like: jax.Array | jax.sharding.PartitionSpec) -> Callable[Given, Out]:
    """`function` traced with the mesh's Explicit axes automatic (`jax.sharding.auto_axes`), each of its
    results placed as `like` is on its leading dimensions, the rest whole, where an Explicit axis splits
    `like` or any array leaf in the call's arguments (positional or keyword, marshalled positionally so
    `auto_axes` converts every array argument while keeping non-array values static); `function` itself
    otherwise. Resolves partial sums once and relies on JAX's `auto_axes`/`reshard` boundary to strip and
    restore `reduced` metadata without identity `shard_map`s (rows 18822, 19017)."""
    target: Callable[..., Out] = function

    def call(*args: Given.args, **kwargs: Given.kwargs) -> Out:
        rebuilt, arrays = over_arrays(target, args, kwargs)
        dynamic = tuple(arrays)
        anchors = dynamic if isinstance(like, jax.sharding.PartitionSpec) else (like, *dynamic)
        chosen = next(
            (operand for operand in anchors
             if (placed := explicit_placement(jax.typeof(operand))) is not None
             and ((spec_axes(placed.spec) | placed.spec.reduced | placed.spec.unreduced)
                  & set(placed.mesh.explicit_axes))),
            None,
        )
        if chosen is None:
            return function(*args, **kwargs)
        ambient_empty = jax.sharding.get_abstract_mesh().empty
        scope, effective = anchor_mesh_scope(chosen)
        if effective is None or not effective.explicit_axes:
            return function(*args, **kwargs)
        # One spec for every result, preserving `reduced` metadata on `like` while never stamping
        # `unreduced` onto `auto_axes` replicas (rows 18807, 18819, 18979, 19017).
        if isinstance(like, jax.sharding.PartitionSpec):
            out_spec = like
        else:
            placed = explicit_placement(jax.typeof(like))
            lead = ((None,) * like.ndim if placed is None else spec_partitions(placed.spec, like.ndim))
            out_spec = (jax.sharding.PartitionSpec(*lead) if placed is None
                        else with_partitions(placed.spec, lead, over=placed.spec.reduced))

        exp_axes = frozenset(effective.explicit_axes)
        out_meta = with_partitions(out_spec, out_spec.partitions, over=out_spec.reduced & exp_axes)
        out_sharding: jax.sharding.NamedSharding | jax.sharding.PartitionSpec = (
            jax.sharding.NamedSharding(effective, out_meta) if ambient_empty else out_meta
        )

        with scope:
            # Consume partial sums once across all operands before deciding whether Auto placement is needed.
            resolved_dynamic = sums_taken(dynamic, axes=exp_axes)
            needs_auto = bool(
                (spec_axes(out_meta) | out_meta.reduced) & exp_axes
                or any((lp := explicit_placement(jax.typeof(leaf))) is not None
                       and ((spec_axes(lp.spec) | lp.spec.reduced) & exp_axes)
                       for leaf in resolved_dynamic)
            )
            if not needs_auto:
                return rebuilt(*resolved_dynamic)
            return jax.sharding.auto_axes(axes=effective.explicit_axes,
                                          out_sharding=out_sharding)(rebuilt)(*resolved_dynamic)

    return call


@contextlib.contextmanager
def bound_rules(rules: LogicalAxisRules | None) -> Iterator[None]:
    """Within the block, `rules` in context, Flax's (`flax.linen.logical_axis_rules`) and Dew's
    (`axis_rules`) alike, an empty table placing nothing (row 15454: it was read as none, and the
    default table placed a layout's rows); None, no rules, the default table's to Dew's readers and
    none to Flax's (`dew.nn.sharding.abstract`). The one binder of a layout's rules. Whether rules are bound
    is part of JAX's trace context (`dew._cache.RULES_BOUND`), so a function traced under one is traced again
    under the other (row 15511)."""
    with (_cache.RULES_BOUND(new_value=rules is not None),
          nn.logical_axis_rules(() if rules is None else rules)):
        yield


def held_rules() -> LogicalAxisRules | None:
    """The rules in context as `bound_rules` binds them again elsewhere (a worker thread's, whose Flax
    context starts empty): a layout's, or ones a caller bound through Flax; None where none are."""
    rules = tuple(nn.get_logical_axis_rules())
    return rules if rules or _cache.RULES_BOUND.value else None


def axis_rules() -> LogicalAxisRules:
    """The rules in context, a layout's where the trainer binds them (`bound_rules`), an empty table
    among them, or ones bound through Flax; the default table outside any."""
    held = held_rules()
    return DEFAULT_RULES if held is None else held


def vocabulary_held(shape: tuple[int, ...], axes: LogicalAxes, *, rules: LogicalAxisRules | None = None,
                    mesh: jax.sharding.Mesh | jax.sharding.AbstractMesh | None = None) -> tuple[int, ...]:
    """`shape`, of an array whose dimensions `axes` names, each vocabulary dimension (`vocab`: rows read by
    their ids alone) rounded up to a multiple of the devices `rules` split it over on `mesh` (each the
    context's by default): the shape a placement holds a host table in where those devices do not divide
    its rows, padded so that its shards stay split rather than whole on every host, the rows past its own
    addressed by no id (`dew.distributed.placement.Layout.held_shape`, row 19475)."""
    rules = axis_rules() if rules is None else rules
    mesh = jax.sharding.get_abstract_mesh() if mesh is None else mesh
    rule = next((rule for name, rule in rules if name == "vocab"), None)
    devices = math.prod(mesh.shape.get(axis, 1) for axis in mesh_axes(rule)) if rule is not None else 1
    named = (*axes, *(None,) * (len(shape) - len(axes)))
    return tuple(-(-size // devices) * devices if name == "vocab" else size
                 for size, name in zip(shape, named, strict=True))


def logical_spec(axes: LogicalAxes, shape: tuple[int, ...], *,
                 rules: LogicalAxisRules | None = None,
                 mesh: jax.sharding.Mesh | jax.sharding.AbstractMesh | None = None
                 ) -> jax.sharding.PartitionSpec:
    """Return the spec that `rules` give, on `mesh`, an array of `shape` whose dimensions `axes` names.

    `rules` and `mesh` default to the ones in context. A mesh axis of size 1
    shards nothing, a manual axis belongs to the `shard_map` in context, and
    the sequence axis splits no sequence of a run kept whole
    (`dew.nn.sharding.whole`, whose `sequence_shards` read 1), so each is
    dropped from the rules before they are read. Such an axis
    claims no dimension, and a name whose rule named only such axes takes
    its next rule. With no tensor axis, 'mlp' passes its tensor rule to
    fsdp. A rule whose axes do not divide its dimension evenly cannot split
    it, so that rule is set aside for this array: the name takes its next
    rule, or none, and the mesh axis goes to the next dimension that names
    it. For example, an odd vocabulary shards the embedding on its width and
    keeps the table in the layout. fsdp, placed by a name whose first rule
    names it alone, then moves to the leading dimension of such a name that
    no other axis took and that it divides (`DEFAULT_RULES`).
    """
    rules = axis_rules() if rules is None else rules
    mesh = jax.sharding.get_abstract_mesh() if mesh is None else mesh
    whole = _cache.WHOLE.value

    # A rule of None keeps its name whole and stands; one whose axes all
    # split nothing is dropped. `stored` names those whose first rule left
    # names fsdp alone.
    left: list[tuple[str, MeshAxes]] = []
    stored: set[str] = set()
    for name, assignment in rules:
        used = splitting_axes(assignment, mesh, whole=whole)
        if assignment is not None and not used:
            continue
        if all(name != kept for kept, _ in left) and mesh_axes(assignment) == (FSDP_AXIS,):
            stored.add(name)
        left.append((name, None if assignment is None else used[0] if len(used) == 1 else used))
    while True:
        mapped = spmd.logical_to_mesh_axes(axes, tuple(left))
        assert mapped is not None, "flax answers None for array_dim_names=None only"
        assigned = [mesh_axes(assignment) for assignment in mapped]
        blocked = {(name, assignment) for name, assignment, used, size
                   in zip(axes, mapped, assigned, shape, strict=True)
                   if size % math.prod(mesh.shape[axis] for axis in used)}
        if not blocked:
            break
        left = [rule for rule in left if rule not in blocked]
    # fsdp alone takes the leading such dimension no other axis took (`DEFAULT_RULES`).
    leading = [dim for dim, (name, used, size) in enumerate(zip(axes, assigned, shape, strict=True))
               if name in stored and used in ((), (FSDP_AXIS,)) and size % mesh.shape.get(FSDP_AXIS, 1) == 0]
    if (FSDP_AXIS,) in assigned and assigned.index((FSDP_AXIS,)) in leading:
        assigned[assigned.index((FSDP_AXIS,))], assigned[leading[0]] = (), (FSDP_AXIS,)
    entries = [used[0] if len(used) == 1 else used or None for used in assigned]
    while entries and entries[-1] is None:
        entries.pop()
    return jax.sharding.PartitionSpec(*entries)


def splitting_axes(assignment: MeshAxes, mesh: jax.sharding.Mesh | jax.sharding.AbstractMesh, *,
                   whole: bool) -> tuple[str, ...]:
    """The axes of `assignment` that split a dimension on `mesh`: none manual (a `shard_map`'s in context),
    each of more than one device, and in a run kept `whole` (`dew.nn.sharding.whole`) not the sequence axis,
    as its attention exchanges no sequence and no operand of it is placed over that axis (row 17061): the
    rule table's reading of an assignment (`logical_spec`), and a served FP8 bank's of where its depth lies
    (`dew.nn.coded_rows.laid_fp8_shares`, row 21772)."""
    return tuple(axis for axis in mesh_axes(assignment)
                 if axis not in mesh.manual_axes and mesh.shape.get(axis, 1) > 1
                 and not (whole and axis == SEQUENCE_AXIS))


def row_axes(batch: int, *, mesh: jax.sharding.Mesh | jax.sharding.AbstractMesh | None = None
             ) -> tuple[str, ...]:
    """The mesh axes a `shard_map` over the sequence axis splits `batch` rows
    over: the ones `activation_batch` takes for `batch` rows on `mesh`, the
    mesh in context by default (`logical_spec`). A batch too small for them is
    computed alike on those axes' shards, the way GSPMD replicates a dimension
    it cannot split."""
    spec = logical_spec(("activation_batch",), (batch,), mesh=mesh)
    return mesh_axes(spec[0]) if spec else ()


def batch_axes(mesh: jax.sharding.Mesh | jax.sharding.AbstractMesh) -> tuple[str, ...]:
    """The axes of `mesh` a batch's rows split over: DiLoCo's replica groups first where the mesh has
    more than one, each group's rows its own, then every axis `activation_batch` takes, each of which
    divides `mesh.size` rows."""
    groups = (DILOCO_AXIS,) if mesh.shape.get(DILOCO_AXIS, 1) > 1 else ()
    return groups + row_axes(mesh.size, mesh=mesh)


__all__ = ["BATCH_AXES", "DATA_AXIS", "DEFAULT_RULES", "DILOCO_AXIS", "EXPERT_AXIS", "FSDP_AXIS", "MESH_AXES",
           "SEQUENCE_AXIS", "STAGE_AXIS", "TENSOR_AXIS", "LayoutRefused", "LogicalAxes", "LogicalAxisRules",
           "MeshAxes", "axis_rules", "batch_axes", "bound_rules", "held_rules", "logical_spec", "mesh_axes",
           "row_axes"]
