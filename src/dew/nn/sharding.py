"""Where a parameter is split across devices, declared where the module creates it.

A module draws each parameter it names the logical axes of in Flax's box,
outermost dimension first (`nn.with_logical_partitioning`, `declared`):

    self.param("kernel", declared(init, ("embed", "heads")), shape)
    Dense(features, kernel_axes=("attention", "embed"))

so an init returns its parameters boxed, as Flax's partitioning reads them.
A run reads its objective's draw once, traced for its shapes alone, into one
table by each parameter's path (`boxed_axes`, `Objective.parameter_axes`),
and holds its trees as plain arrays past where they enter (`unboxed`). The
`Layout` reads that table when it places a train state, and Muon reads it
when it picks a parameter's matrix axes. The optimizer's moments and the EMA
copy have paths that end in their parameter's path, so one declaration covers
them as well.

A parameter that no declaration names (a convolution, a state matrix, a
projection with no side worth naming) gets the shape heuristic, which
places it on its largest divisible axis.

This module also defines the functions that read the mesh in context:
`pipeline_stages` for a pipeline's stage count, `microbatches` for the
schedule the trainer sets in context around its compiled step,
`in_pipeline_stage` for whether a stage's body is tracing, `vmapped_axes` for the
axes an enclosing vmap holds (a stage's vmap, the stage axis),
`sequence_shards` for how many ways attention and the Mamba-2 mixer split a
sequence, and `manual_map` for their `shard_map`s, whose rows split over the
axes `dew.mesh.row_axes` names.

The mesh's axis names, the rule table that maps the logical names onto them
(`dew.mesh.DEFAULT_RULES`, for parameters and activations alike) and the spec
it gives an array (`dew.mesh.logical_spec`) are `dew.mesh`'s, below the models
and the data; `constrain` applies that spec to an activation.
"""

from __future__ import annotations

import contextlib
import contextvars
import dataclasses
import functools
import math
import types
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, NamedTuple, Protocol, overload

import jax
import jax.numpy as jnp
import optax
from flax import linen as nn, struct
from flax.core import meta
from flax.typing import Initializer
from jax._src import ad_util, config as jax_config, core as jax_core
from jax._src.lax import lax as lax_internal
from jax.ad_checkpoint import checkpoint_name
from jax.core import ShapedArray, Tracer

from dew import _cache, _facts, _records
from dew.batch import FROZEN
from dew.mesh import (
    SEQUENCE_AXIS,
    STAGE_AXIS,
    TENSOR_AXIS,
    LogicalAxes,
    LogicalAxisRules,
    MeshAxes,
    axis_rules,
    bound_rules,
    explicit_placement,
    kept_axes,
    logical_spec,
    mesh_axes,
    row_axes,
    spec_axes,
    spec_partitions,
    summed_over as _summed_over,
    sums_taken,
    whole_along as whole_along,
    with_partitions,
)
from dew.nn.derivative_kinds import KernelGlue
from dew.nn.derivatives import Realization, Statement, bind, formed_together_at
from dew.nn.nested import staged
from dew.nn.programs import narrower
from dew.nn.residuals import GATHERED_WEIGHTS

if TYPE_CHECKING:
    from dew.nn.backbones.decoder_stack import DecoderBank, StackView

type Suffix = tuple[str, ...]


RESIDUAL: LogicalAxes = ("activation_batch", "activation_length", "activation_embed")
"""The logical axes of a `[batch, length, width]` activation between sublayers,
which is also each sublayer's input. Under a tensor axis the width stays
whole, so every tensor shard reads every row it computes its share of the
width for."""
STREAMS: LogicalAxes = ("activation_batch", "activation_length", None, "activation_embed")
"""Hyper-connections' `[batch, length, streams, width]` residual streams: `RESIDUAL`'s placement, each token's
streams whole."""


def residual_axes(x) -> LogicalAxes:
    """`x`'s logical axes as a residual `[batch, length, ..., width]`: `RESIDUAL`'s, any axes between its
    length and width (a token's stack of residuals: hyper-connections' streams, `STREAMS`, or a depth read's
    sources) whole."""
    return (*RESIDUAL[:2], *(None,) * (x.ndim - len(RESIDUAL)), RESIDUAL[-1])


HEADS: LogicalAxes = ("activation_batch", "activation_length", "activation_heads", None)
"""A `[batch, length, heads, head_dim]` query, or the attention's output."""
KV_HEADS: LogicalAxes = ("activation_batch", "activation_length", "activation_kv", None)
"""A `[batch, length, kv_heads, head_dim]` key or value. Grouped heads the
tensor axis does not divide are computed whole on every tensor shard, the
way Megatron repeats them."""
SCORES: LogicalAxes = ("activation_batch", "activation_heads", "activation_length", None)
"""A `[batch, heads, queries, keys]` attention mask or bias, any of whose
leading three may broadcast."""
SPREAD: LogicalAxes = ("activation_batch", "activation_spread", None)
"""A `[batch, length, width]` activation whose per-token work splits no
tensor width, multi-head latent attention's down-projections and their
latents: its positions split over the tensor axis too, so each tensor shard
computes its own tokens, and the result is gathered back into `RESIDUAL`'s
placement for the work that splits a width."""
MLP_HIDDEN: LogicalAxes = ("activation_batch", "activation_length", "activation_mlp")
"""A `[batch, length, hidden]` feed-forward activation."""
LOGITS: LogicalAxes = ("activation_batch", "activation_length", "activation_vocab")
"""`[batch, length, vocab]` scores."""


@dataclasses.dataclass
class Schedule:
    """The microbatch count a step feeds the stage axis, and whether a model in the step ran a pipeline.

    `microbatches` sets `pipelined` when the pipeline reads the count.
    """

    count: int | None
    pipelined: bool = False


_SCHEDULE: contextvars.ContextVar[Schedule | None] = contextvars.ContextVar(
    'pipeline_schedule', default=None)

@contextlib.contextmanager
def whole() -> Iterator[None]:
    """Run the model's layer stack and sequences whole: under it `pipeline_stages()` and `sequence_shards()`
    read 1 and no logical axis takes the sequence axis (`dew.mesh.logical_spec`), so a model traced on a mesh
    with a stage or sequence axis runs every layer on every token as one device does, no operand split over
    the positions its attention no longer exchanges, while the mesh, its expert axis among it, stays in
    context for the layers that read it (an expert exchange). A server decodes a run trained on such a mesh
    under it (`dew.inference.Server`), one token a step leaving no microbatches to pipeline and no sequence
    to split. A JAX user context (`dew._cache.WHOLE`): what a trace reads through it is part of JAX's trace
    context."""
    with _cache.WHOLE(new_value=True):
        yield


def pipeline_stages() -> int:
    """How many pipeline stages the mesh in context has, 1 with no mesh, no
    such axis, or under `whole`.

    The trainer runs its compiled step under `jax.set_mesh`, and that puts
    the mesh in context while the step traces; a model called outside it
    runs its layer stack whole.
    """
    mesh = jax.sharding.get_abstract_mesh()
    return 1 if mesh.empty or _cache.WHOLE.value else mesh.shape.get(STAGE_AXIS, 1)


@contextlib.contextmanager
def pipeline_microbatches(count: int | None) -> Iterator[Schedule]:
    """How many microbatches a step feeds the stage axis, for the model that
    traces inside. None leaves one microbatch per stage, the smallest schedule
    a pipeline runs. The schedule yielded says, once the step has traced,
    whether a pipeline ran."""
    schedule = Schedule(count)
    with _records.scoped(_SCHEDULE, schedule):
        yield schedule


def microbatches() -> int:
    """The microbatch count in context, or one per stage of the mesh in
    context. A pipeline reads it as it runs."""
    schedule = _SCHEDULE.get()
    if schedule is None:
        return pipeline_stages()
    schedule.pipelined = True
    return pipeline_stages() if schedule.count is None else schedule.count


_STAGED: contextvars.ContextVar[tuple[tuple[str, ...], StackView] | None] = _cache.outside_pricing(
    contextvars.ContextVar('pipeline_stage', default=None))


@contextlib.contextmanager
def pipeline_stage(stack: tuple[str, ...], view: StackView) -> Iterator[None]:
    """Trace one stage's body inside a pipeline over the stage axis, whose vmap places the stage axis
    (`dew.nn.backbones.decoder_stack.run_pipeline`): the stage of the stack at module path `stack`,
    whose layers `view` stacks."""
    with _records.scoped(_STAGED, (stack, view)):
        yield


def in_pipeline_stage() -> bool:
    """Whether a pipeline stage's body is tracing (`pipeline_stage`): the stage axis is its vmap's
    there, and an automatic mesh axis like any other everywhere else, where whatever runs outside
    the pipeline runs on every stage."""
    return _STAGED.get() is not None


def stored_paths(path: tuple[str, ...]) -> tuple[tuple[str, ...], ...]:
    """The stored module paths a module at `path` runs as: inside a pipeline stage that is tracing
    (`pipeline_stage`), a stage's layer `stages/{name}` stands for that layer of every stage
    (`StackView.run_layers`), the paths a reader keyed by stored layers (an adapter's targets) knows;
    any other module, itself."""
    held = _STAGED.get()
    if held is None:
        return (path,)
    stack, view = held
    depth = len(stack)
    inside = path[:depth + 1] == (*stack, 'stages') and len(path) > depth + 1
    run = view.run_layers(path[depth + 1]) if inside else None
    return (path,) if run is None else tuple((*stack, layer, *path[depth + 2:]) for layer in run[0])


_STAGE_SITES: contextvars.ContextVar[tuple[DecoderBank, ...]] = contextvars.ContextVar(
    'stage_sites', default=())


@contextlib.contextmanager
def held_by_stage(sites: Sequence[DecoderBank]) -> Iterator[None]:
    """Trace over a state that holds `sites`' runs stacked by stage (`StackView.stage_form`), for the
    rules that read a leaf as the stored layers it stacks (`stacked_layers`)."""
    with _records.scoped(_STAGE_SITES, tuple(sites)):
        yield


def stage_sites() -> tuple[DecoderBank, ...]:
    """The stage-local sites in context (`held_by_stage`), empty outside a stage-local run."""
    return _STAGE_SITES.get()


def stacked_layers(path: tuple) -> tuple[tuple[tuple, ...], int] | None:
    """The paths of the stored layers a leaf at `path` stacks, in its rows' order, and how many of
    its leading dimensions stack them, where `path` is a stage-local run's under the sites in
    context (`held_by_stage`), a pipeline's or one stage's scan's, a periodic run's by position
    (`StackView.staged_layers`): a parameter's, or a mirror's of one (an optimizer's moment, an
    average), whose path ends in the parameter's. None for any other leaf, whose rule reads it as
    it is."""
    for index, entry in enumerate(path[:-1]):
        if not (isinstance(entry, jax.tree_util.DictKey) and entry.key == 'stages'):
            continue
        before = tuple(key.key for key in path[:index] if isinstance(key, jax.tree_util.DictKey))
        inside = tuple(key.key for key in path[index + 1:-1] if isinstance(key, jax.tree_util.DictKey))
        for site in _STAGE_SITES.get():
            held = site.view.staged_layers(inside)
            if held is None or before[len(before) - len(site.namespace):] != site.namespace:
                continue
            layers, stacked, named = held
            paths = tuple((*path[:index], jax.tree_util.DictKey(layer), *path[index + 1 + named:])
                          for layer in layers)
            return paths, stacked
    return None


def layers_of(path: tuple) -> tuple[tuple[tuple, ...], int]:
    """The stored layers' paths a leaf at `path` stands for, and how many of its leading dimensions stack
    them: a stage-local run's layers (`stacked_layers`), each optimizer rule reading the leaf as those
    layers, or the leaf itself, stacked over none."""
    held = stacked_layers(path)
    return ((path,), 0) if held is None else held


def layer_norms(leaf: jax.Array, stacked: int, floor: float = 0.0) -> jax.Array:
    """Each stored layer's norm of `leaf`, a leaf whose first `stacked` dimensions stack its layers
    (`layers_of`), over the layer's own values and kept against its layers' axes, at least `floor`: the whole
    leaf's where it stacks none, as an optimizer rule reads one layer. The values flattened to one axis, as
    `optax.safe_norm` takes one axis or two, each scaled by its largest magnitude first, so a layer whose
    values are finite has a finite norm though their squares would pass float32 (a parameter of 1e20)."""
    flat = leaf.reshape((*leaf.shape[:stacked], -1))
    largest = jnp.max(jnp.abs(flat), axis=-1, keepdims=True)
    scale = jnp.where(largest > 0, largest, jnp.ones_like(largest))
    held = jnp.maximum(optax.safe_norm(flat / scale, 0.0, axis=-1, keepdims=True) * scale, floor)
    return held.reshape((*leaf.shape[:stacked], *(1,) * (leaf.ndim - stacked)))


@dataclasses.dataclass
class Link:
    """A mesh axis's interconnect, one device's dense bf16 peak, and whether a projection split over the axis.

    The trainer measures the interconnect when it places a step (`dew.training.distributed.link_bandwidth`),
    or takes it as stated (`TrainerAdvanced(links=...)`). `down_projection` and `split_positions` set
    `spread` when they decide to split a projection in the step over the axis."""

    bytes_per_second: float | None
    """The bytes one device receives per second in an all-gather over the axis: (N - 1) / N of the result,
    divided by the time the gather took. None where nothing was measured or stated: on a device the peak
    table does not name, a CPU among them."""
    flops_per_second: float | None
    """One device's dense bf16 peak in FLOPs per second, or None for hardware
    Dew's target table does not name (`dew.nn.kernels.gpu_target(...).bf16_peak`)."""
    spread: bool = False


LINKS: contextvars.ContextVar[Mapping[str, Link]] = contextvars.ContextVar(
    'links', default=types.MappingProxyType({}))


def microbatched(value: jax.Array, axis: int, count: int) -> jax.Array:
    """`[.., rows, ..]` as `[count, .., rows / count, ..]`: microbatch m takes
    rows m, m + count, m + 2 * count, ...

    A batch splits over its devices in blocks of consecutive rows. Strided,
    each microbatch keeps a share of every block where the block is, as long
    as `count` divides a block; cut into consecutive runs, each microbatch
    would sit in one block and move to the devices of every other. A
    pipeline's stages and a training step read in parts both cut so."""
    shape = value.shape
    split = value.reshape((*shape[:axis], shape[axis] // count, count, *shape[axis + 1:]))
    return jnp.moveaxis(split, axis + 1, 0)


def layered_parts(value: jax.Array, count: int) -> jax.Array:
    """A pipeline's input held by row and by layer (`decoder_stack.run_pipeline`'s `layered`, its rows at
    axis 0) as each of `count` microbatches takes it, `[count, ...]`: its rows `microbatched`, or one row
    every row shares (a layer's depth, `LayerInputs.depth`'s `[1, 1, layers]`) each microbatch's whole, which
    no split of the rows cuts (a batch microbatched holds at least a row a microbatch)."""
    if value.shape[0] == 1:
        return jnp.broadcast_to(value[None], (count, *value.shape))
    return microbatched(value, 0, count)


@contextlib.contextmanager
def measured_links(links: Mapping[str, Link]) -> Iterator[Mapping[str, Link]]:
    """Trace with `links`, each mesh axis's measured interconnect by axis name, for the projections that
    decide from them; each link yielded says, once the step traced, whether a projection spread over it."""
    with _records.scoped(LINKS, links):
        yield links


class ParameterLayout(Protocol):
    """What a traced program's parameters are placed by (`dew.distributed.placement.Layout`), as a projection
    mapped per shard reads it (`placing`): a leaf's spec on a mesh by its variables path, hashable by value,
    so a program cached by what it traced under keys on it (`trace_context`)."""

    def leaf_spec(self, mesh, path, value) -> jax.sharding.PartitionSpec: ...

    def __hash__(self) -> int: ...


@dataclasses.dataclass(frozen=True)
class Forward:
    """The placement a forward-only trace's projections take their weights by (`ParameterLayout`): each
    whole, gathered by the partitioner from wherever it lies as the map begins. A served or scored model
    (`dew.inference`) traces under it (`FORWARD`): no gradient leaves its map, so where a weight came from
    needs no reduce-scatter back to it, and no stored tree's path is read (a scanned stack's view, a
    component applied to its own part, each sees other paths than the tree a loader placed)."""

    def leaf_spec(self, mesh, path, value) -> jax.sharding.PartitionSpec:
        """Every weight whole."""
        del mesh, path, value
        return jax.sharding.PartitionSpec()


FORWARD = Forward()
"""The one forward-only placement (`Forward`)."""


@contextlib.contextmanager
def placing(layout: ParameterLayout | None) -> Iterator[None]:
    """Trace with `layout`, which a projection mapped per shard reads (`placed_layout`) to take its weight in
    the map: a `dew.distributed.placement.Layout`, the one that places a trainer's parameters, each weight
    taken where it places it, so its gradient leaves the map to that placement; or `FORWARD`, a served or
    scored model's forward-only trace, each weight taken whole. None, as outside both, none: such a
    projection stays with the partitioner (a reference arm traced inside a step opts out so). The trainer's
    step and its evaluations trace under their layout (`Trainer._traced_on`, `Evaluator.scoring`), a server
    and a scoring server under `FORWARD`; a program cached by what it traced under keys on it
    (`trace_context`), as JAX's trace context does (`dew._cache.PLACING`, a JAX user context)."""
    with _cache.PLACING(new_value=layout):
        yield


@contextlib.contextmanager
def tracing(layout: ParameterLayout, rules: LogicalAxisRules, microbatches: int | None,
            links: Mapping[str, Link], declared: contextlib.AbstractContextManager) -> Iterator[Schedule]:
    """What a run's every traced program reads from context, its step's (`Trainer._traced_on`) and its
    evaluations' (`Evaluator.scoring`) alike: the pipeline's microbatch count (`pipeline_microbatches`), the
    axes its modules declared (`declared`, a `boxed`), the layout's `rules`, which place the activations
    the model constrains (`constrain`) as they place the parameters, the links of the axes the run measured
    (`measured_links`), and the layout itself (`placing`), where a projection mapped per shard reads its
    weight's placement. A program cached by what it traced under keys on these (`trace_context`)."""
    with (pipeline_microbatches(microbatches) as schedule, declared, bound_rules(rules),
          measured_links(links), placing(layout)):
        yield schedule


def placed_layout() -> ParameterLayout | None:
    """The layout traced under (`placing`), None outside one."""
    return _cache.PLACING.value


def link_context() -> tuple[tuple[str, float | None, float | None], ...]:
    """What a trace reads of the links. A projection's `spread` reports its decision afterwards."""
    links = LINKS.get()
    return tuple(sorted((axis, link.bytes_per_second, link.flops_per_second)
                        for axis, link in links.items())) if links else ()


def spread_axes() -> tuple[str, ...]:
    """The axes of the links traced under (`measured_links`) that a projection spread over so far."""
    return tuple(sorted(axis for axis, link in LINKS.get().items() if link.spread))


def spread_over(axes: Iterable[str]) -> None:
    """Mark the links traced under as spread over `axes`, as a trace that read them would have
    (`_spreads`): a step kept from an earlier trace, read again under links of the same figures."""
    links = LINKS.get()
    for axis in axes:
        if axis in links:
            links[axis].spread = True


def trace_context() -> tuple:
    """What a model reads from context as it traces, beside the mesh (which jax keys on itself), by value:
    the pipeline's microbatch count, the logical-axis rules, the measured links and the layout placing its
    parameters (`placing`). A step's own entry sets its context variables anew (`STATED`), so they are
    stated by what a trace reads of them, not by the objects that hold it: here, as a rung record names it
    (`dew.training.rungs`), and in the one key of a trace kept outside the compile point
    (`dew.nn.kernels.options.trace_context`), which holds this statement and the declared axes' table
    (`current_boxes`) in their place."""
    schedule = _SCHEDULE.get()
    return (None if schedule is None else schedule.count, axis_rules(), link_context(), _cache.PLACING.value)


def _spreads(axis: str, x: jax.Array, latent: int, tokens: float, *, padding: float = 0.0) -> bool:
    """Whether a projection of `x`'s tokens to `latent` features, which would otherwise run on every token of
    every `axis` shard, runs split over `axis`, each shard on its own share of the `tokens` one `axis` group
    computes. It splits where that cannot slow the step.

    Each of N shards currently projects all tokens; a split projects (tokens + padding) / N on each. The
    saved work excludes padded rows, but their input gradients and outputs still cross the link. Their
    gathers move (N - 1) / N of the padded arrays, and a ring sum moves twice that fraction of the fp32
    weight gradient. It cannot lose where the axis's link moves those bytes in no more time than the
    device's peak takes for the saved FLOPs. The weight gradient is a microbatch's, so it weighs more at
    fewer tokens. Without a measured or stated link, the projection runs on every token, on every platform
    alike."""
    link = LINKS.get().get(axis)
    if link is None:
        return False
    shards = jax.sharding.get_abstract_mesh().shape[axis]
    saved = tokens - (tokens + padding) / shards
    if saved <= 0:
        return False
    width = x.shape[-1]
    flops = 6 * width * latent * saved
    moved = (1 - 1 / shards) * ((width + latent) * x.dtype.itemsize * (tokens + padding)
                                + 2 * width * latent * 4)
    spreads = (link.bytes_per_second is not None and link.flops_per_second is not None
               and link.bytes_per_second * flops >= link.flops_per_second * moved)
    link.spread = link.spread or spreads
    return spreads


def down_projection(x: jax.Array, latent: int) -> LogicalAxes:
    """Where the per-token projections of `x`, the residual or any other
    `[batch, ..., tokens, width]` input whose width the tensor axis does not
    split, to `latent` features in all run: `SPREAD`, each tensor shard on
    its own tokens, where the tensor axis's link pays for it (`_spreads`),
    else `RESIDUAL`, every tensor shard on every token. At DeepSeek-V3's widths
    in bf16 and 16384 tokens the link must move 20.3 GB/s for an RTX 3090
    (an NVLink pair's 31.0 meets it, PCIe 3.0's 5.8 does not) and 283 GB/s for
    an H100."""
    mesh = jax.sharding.get_abstract_mesh()
    if mesh.empty or mesh.shape.get(TENSOR_AXIS, 1) == 1 or TENSOR_AXIS in mesh.manual_axes:
        return RESIDUAL
    # The tokens one tensor group computes: the rows and positions the
    # residual's other axes leave it.
    split = math.prod(mesh.shape[axis] for entry in logical_spec(RESIDUAL[:2], x.shape[:2])
                      for axis in mesh_axes(entry))
    tokens = math.prod(x.shape[:-1]) / split
    return SPREAD if _spreads(TENSOR_AXIS, x, latent, tokens) else RESIDUAL


def sequence_shards() -> int:
    """How many ways the mesh in context splits the sequence axis, 1 with no
    mesh, no such axis, or under `whole`.

    The trainer runs its compiled step under `jax.set_mesh`, so the mesh is
    in context while the step traces; a model called outside
    it sees whole sequences. So does code inside a `shard_map` that took the
    sequence axis manual: each of its instances holds whatever it was handed,
    which is how Ulysses's exchange runs a whole-sequence kernel.
    """
    mesh = jax.sharding.get_abstract_mesh()
    if mesh.empty or _cache.WHOLE.value or SEQUENCE_AXIS in mesh.manual_axes:
        return 1
    return mesh.shape.get(SEQUENCE_AXIS, 1)


def split_positions(x: jax.Array, head_shape: tuple[int, int],
                    project: Callable[[jax.Array, jax.Array], tuple[jax.Array, jax.Array]],
                    values: jax.Array | None = None) -> tuple[jax.Array, jax.Array]:
    """Project a context's keys and values on each sequence shard's positions.

    `project(x, values)` returns the two HEADS-shaped projections, each ending in
    `head_shape`: the keys of `x` and the values of `values`, its own input where a
    caller reads them apart (a depth site's, DeepCrossAttention's), else `x`, each
    padded and trimmed alike. Bytes and FLOPs are priced at the head width the active rules
    leave on each device. Where the sequence link pays, pad to a multiple of
    its shard count, project, and trim; otherwise project the context
    unchanged. A cross-attention's context (SD's 77 text tokens) is the input
    this serves; its weight-gradient sum usually outweighs the saved
    projection, so a GPU's link rarely pays (an H100 would need 2.47 TB/s at
    SDXL's widths); a CPU's devices measure no link and keep the context whole
    unless the run states one (`TrainerAdvanced(links=...)`)."""
    shards = sequence_shards()
    length = x.shape[1]
    if shards == 1 or length % shards == 0:
        return project(x, x if values is None else values)
    padded_length = length + -length % shards
    mesh = jax.sharding.get_abstract_mesh()
    rows = x.shape[0] / math.prod(mesh.shape[axis] for axis in row_axes(x.shape[0]))
    projected = logical_spec(HEADS, (x.shape[0], padded_length, *head_shape))
    feature_shards = math.prod(mesh.shape[axis] for entry in projected[2:] for axis in mesh_axes(entry))
    features = 2 * math.prod(head_shape) // feature_shards
    if not _spreads(SEQUENCE_AXIS, x, features, rows * length,
                    padding=rows * (padded_length - length)):
        return project(x, x if values is None else values)
    widths = ((0, 0), (0, padded_length - length)) + ((0, 0),) * (x.ndim - 2)
    keyed = jnp.pad(x, widths)
    valued = keyed if values is None else jnp.pad(values, widths)
    return jax.tree.map(lambda out: out[:, :length], project(keyed, valued))


def _newly_manual_axes(mesh: jax.sharding.AbstractMesh) -> frozenset[str]:
    """Mesh axes not already manual or owned by an enclosing Explicit `vmap` (`explicit_mesh_axis_names`),
    matching JAX's `shard_map` axis legality (row 19016)."""
    owned = jax_core.get_axis_env().explicit_mesh_axis_names
    return frozenset(axis for axis in mesh.axis_names if axis not in mesh.manual_axes and axis not in owned)


def manual_map[**Arguments, Result](local: Callable[Arguments, Result], in_specs,
                                     out_specs) -> Callable[Arguments, Result]:
    """`local` in a `shard_map` over every axis the context leaves automatic.

    Those the specs do not name go manual too, and the operands are
    replicated over them. A Mosaic kernel (splash, the Mamba-2 SSD scan)
    refuses to lower where any axis is still left to the partitioner,
    whatever its size, and cuDNN's partitioning rule refuses queries split
    unlike their keys (`_check_qkv_bias_mask_spec`,
    jax/_src/cudnn/fused_attention_stablehlo.py), so the kernel has to see
    local arrays. The pipeline also needs it: it vmaps its stages with
    spmd_axis_name=stage, and a vmapped shard_map can only split the new
    dimension over an axis it holds manual.

    Pallas kernels state no varying-manual-axes type for their outputs, so
    one inside the map needs the check off, as MaxText wraps splash. Every
    operand is split on the axes the specs name and nothing is reduced over
    another, so the check has nothing to catch.

    Off a mesh, and inside a map that already holds every axis manual (the
    sequence exchanges), the arrays are local already, and this is `local`.

    Where an axis it takes manual is Explicit, JAX's map takes an operand
    only where its type places it on those axes as its spec does, its
    cotangent leaving the map placed so: each operand placed otherwise (a
    replicated query whose rows the spec splits, a norm's side operand given
    whole) is resharded to its spec on the mesh's Explicit axes first, as the
    partitioner places an Auto operand, so its cotangent returns placed as its
    type is (`placed_for_map`, the reshard's transpose); its Auto axes are the
    partitioner's (a mixed mesh's side operand's cotangent left the map split
    against its replicated type).
    """
    mesh = jax.sharding.get_abstract_mesh()
    manual = _newly_manual_axes(mesh)
    if not manual:
        return local
    mapped = jax.shard_map(local, in_specs=in_specs, out_specs=out_specs, axis_names=manual,
                           check_vma=False)
    # Specs JAX infers from its operands (`Infer`) left to it: none to place them as.
    if not manual & set(mesh.explicit_axes) or not (_is_spec(in_specs) or isinstance(in_specs, tuple)):
        return mapped

    def placed(*operands: Arguments.args, **keywords: Arguments.kwargs) -> Result:
        specs = (in_specs,) * len(operands) if _is_spec(in_specs) else in_specs
        return mapped(*placed_for_map(specs, operands, manual), **keywords)

    return placed


def _is_spec(spec) -> bool:
    return spec is None or isinstance(spec, jax.sharding.PartitionSpec)


REPLICAS = "replicas"
"""The collection a caller of a loop's passes places its reads' parameters in as copies (`Replicas`,
`dew.nn.backbones.loop_gathering`), beside the parameters, at their paths: what a read's tables are made of
where it holds them (`dew.nn.attention_residuals.DepthAttention.read_parameters`)."""


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class Replicas:
    """A table a map over the rows' axes (`manual_map`) reads whole on every device, held as one copy a
    device (`stack`, `[devices, *shape]`, its leading axis split over every automatic axis, `as_replicas`)
    beside the table itself (`whole`), which a read outside a map takes (`whole_tables`). Each device's map
    reads its own copy (`replica_operand`), so the map's transpose leaves each device's partial gradient in
    that copy, no collective: a replicated operand's cotangent is summed over the map's axes at every map
    (`jax.shard_map`'s transpose), a loop's read of it once a layer a pass (row 19614). The copies' sum,
    the transpose of their broadcast where they were made (outside the loop, `device_copies`), reduces them
    once."""

    stack: jax.Array
    whole: jax.Array


def _replicas(leaf) -> bool:
    return isinstance(leaf, Replicas)


def as_replicas(x: jax.Array) -> jax.Array | Replicas:
    """`x`, a table every device holds whole, as one copy a device of every automatic axis (`Replicas`,
    `device_copies`); `x` itself where no automatic axis splits a map's rows (one device, or a map's own
    body)."""
    return Replicas(device_copies(x), x) if automatic_axes() else x


def device_copies(x: jax.Array) -> jax.Array:
    """`x`, a table every device holds whole, broadcast into a leading axis split over every automatic axis
    (`Replicas.stack`): each device's copy made where it lies, no collective, and its transpose the sum of
    the copies' partial gradients over those axes, taken once."""
    axes = automatic_axes()
    mesh = jax.sharding.get_abstract_mesh()
    spec = jax.sharding.PartitionSpec(axes)
    shape = (math.prod(mesh.shape[axis] for axis in axes), *x.shape)
    explicit = frozenset(mesh.explicit_axes)
    placed = (jax.sharding.NamedSharding(mesh, kept_axes(spec, explicit.__contains__))
              if explicit & set(axes) else None)
    stack = jax.lax.broadcast_in_dim(x, shape, tuple(range(1, len(shape))), out_sharding=placed)
    return constrained(stack, spec)


def over_replicas(fn: Callable[..., jax.Array], *tables) -> jax.Array | Replicas:
    """`fn(*tables)`, where any of `tables` is held as copies (`Replicas`): `fn` of each device's copies
    (their stacks' leading axis, `jax.vmap`, a table held whole read alike by each) beside `fn` of the tables
    whole, so a table derived from a loop's replicated parameters (a read's stacked queries, its padded
    bias, its keys' slots) is held as copies alike."""
    held = tuple(map(_replicas, tables))
    if not any(held):
        return fn(*tables)
    copies = jax.vmap(fn, in_axes=tuple(0 if each else None for each in held))(
        *(table.stack if each else table for table, each in zip(tables, held, strict=True)))
    return Replicas(copies, fn(*whole_tables(tables)))


def held_as_copies(tree) -> bool:
    """Whether any table of `tree` is held as one copy a device (`Replicas`): a read of it then runs on each
    device's own rows with that device's copy (`replica_operand`), XLA's arithmetic among them."""
    return any(map(_replicas, jax.tree.leaves(tree, is_leaf=_replicas)))


@overload
def whole_tables(tree: jax.Array | Replicas) -> jax.Array: ...


@overload
def whole_tables[T](tree: T) -> T: ...


def whole_tables[T](tree: T | jax.Array | Replicas) -> T | jax.Array:
    """`tree` with each table held as copies (`Replicas`) its whole table: what a read outside a map takes."""
    return jax.tree.map(lambda leaf: leaf.whole if _replicas(leaf) else leaf, tree, is_leaf=_replicas)


type SpecTree = jax.sharding.PartitionSpec | None | tuple[SpecTree, ...]
"""A map's specs of one operand (`manual_map`): its spec, or each of its leaves' (a read's `ReadTables`)."""


@overload
def replica_operand(operand: jax.Array | Replicas
                    ) -> tuple[jax.Array, SpecTree, Callable[[jax.Array], jax.Array]]: ...


@overload
def replica_operand[T](operand: T) -> tuple[T, SpecTree, Callable[[T], T]]: ...


def replica_operand[T](
        operand: T | jax.Array | Replicas,
) -> tuple[T | jax.Array, SpecTree, Callable[[T], T] | Callable[[jax.Array], jax.Array]]:
    """A map's operand `operand` as the map takes it (`manual_map` over every automatic axis): each table
    held as copies (`Replicas`) its stack, split over those axes, every other leaf whole; its specs; and
    what the map's body reads of its shard of it, each device's own copy (its stack's one row there)."""
    spec, whole = jax.sharding.PartitionSpec(automatic_axes()), jax.sharding.PartitionSpec()
    taken = jax.tree.map(lambda leaf: leaf.stack if _replicas(leaf) else leaf, operand, is_leaf=_replicas)
    specs = jax.tree.map(lambda leaf: spec if _replicas(leaf) else whole, operand, is_leaf=_replicas)

    def own(local):
        return jax.tree.map(lambda held, leaf: leaf[0] if _replicas(held) else leaf, operand, local,
                            is_leaf=_replicas)

    return taken, specs, own


def mapped_part(spec: jax.sharding.PartitionSpec, axes: Collection[str]) -> jax.sharding.PartitionSpec:
    """`spec` as a map holding `axes` manual takes the operand it places: its partitions over those axes
    (`kept_axes`) and its sums still to take over them alone (`reduced`, `unreduced`), as JAX's partially
    manual map reads an Explicit operand's type."""
    held = axes if isinstance(axes, frozenset) else frozenset(axes)
    return _summed_over(kept_axes(spec, held.__contains__), held)


def kept_partial(requested: frozenset[str], summed: tuple[str, ...],
                 out: jax.sharding.NamedSharding) -> frozenset[str]:
    """The contracted axes a product keeps partial (unreduced): those of `summed` the call asks for
    (`requested`) that its output `out` (unreduced-free) leaves unsplit."""
    return frozenset((requested & set(summed)) - spec_axes(out.spec))


def partial_contraction(local: Callable[..., jax.Array], operands: Sequence[jax.Array], *,
                        summed: tuple[str, ...], out: jax.sharding.NamedSharding,
                        requested: frozenset[str], always: bool = False,
                        native_unreduced: bool = False) -> jax.Array | None:
    """`local`, each shard's contraction of `operands` (Explicit, `summed` splitting their contracted
    dimension alike: `dew.mesh.align_contracted_pair`; an operand no axis of `summed` splits replicated over
    them first, `replicated_over`), under `shard_map` over `summed`: summed (`psum`) over those axes the
    call does not keep partial, the `requested` ones its output `out` (unreduced-free) leaves unsplit, the
    result at `out` and unreduced over the kept (`kept_partial`). None where the caller's own product
    carries its output to JAX: no axis kept, or every summed one kept by a product with an unreduced rule of
    its own (`native_unreduced`: `dot_general`'s, which `ragged_dot_general` lacks), unless the call asks for
    the map regardless (`always`: a forced XLA product's psum held outside its composite)."""
    kept = kept_partial(requested, summed, out)
    reduced_over = tuple(axis for axis in summed if axis not in kept)
    if not summed or not (always or (kept and (reduced_over or not native_unreduced))):
        return None
    placed = [explicit_placement(jax.typeof(operand)) for operand in operands]
    if placed[0] is None or placed[1] is None:
        return None
    rest = [replicated_over(operand, summed) for operand in operands[2:]]
    out = jax.sharding.NamedSharding(out.mesh, out.spec.update(unreduced=kept)) if kept else out

    def partitioned(*parts: jax.Array) -> jax.Array:
        product = local(*parts)
        return jax.lax.psum(product, reduced_over) if reduced_over else product

    return jax.shard_map(
        partitioned, mesh=out.mesh,
        in_specs=(mapped_part(placed[0].spec, summed), mapped_part(placed[1].spec, summed),
                  *(spec for _, spec in rest)),
        out_specs=mapped_part(out.spec, summed), axis_names=frozenset(summed), check_vma=False,
    )(*operands[:2], *(operand for operand, _ in rest))


def replicated_over(array: jax.Array, axes: tuple[str, ...]) -> tuple[jax.Array, jax.sharding.PartitionSpec]:
    """`array` replicated across Explicit `axes` and its spec as a map over them takes it (`mapped_part`):
    an operand a `shard_map` over `axes` reads whole on each shard (a grouped product's group sizes)."""
    placed = explicit_placement(jax.typeof(array))
    if placed is None:
        return array, jax.sharding.PartitionSpec()
    dropped = set(axes)
    spec = kept_axes(placed.spec, lambda axis: axis not in dropped)
    if spec != placed.spec:
        array = jax.sharding.reshard(array, jax.sharding.NamedSharding(placed.mesh, spec))
    return array, mapped_part(spec, axes)


def without_reduced(array: jax.Array) -> jax.Array:
    """`array` with its Explicit `reduced` sums cleared, for a product that defines no rule for them
    (`ragged_dot_general`)."""
    placed = explicit_placement(jax.typeof(array))
    if placed is None or not placed.spec.reduced:
        return array
    return jax.sharding.reshard(
        array, jax.sharding.NamedSharding(placed.mesh, placed.spec.update(reduced=frozenset())))


def cotangent_aval(primal_or_aval):
    """Explicit cotangent aval for `primal_or_aval` (an array, tracer, `ShapeDtypeStruct`, or aval)."""
    if isinstance(primal_or_aval, jax.ShapeDtypeStruct):
        return ShapedArray(
            primal_or_aval.shape, primal_or_aval.dtype, sharding=primal_or_aval.sharding).to_ct_aval()
    if isinstance(primal_or_aval, ShapedArray):
        return primal_or_aval
    return jax.typeof(primal_or_aval).to_ct_aval()


def as_cotangent_placement(gradient: jax.Array, primal_or_aval) -> jax.Array:
    """Restore `gradient` to `primal_or_aval`'s Explicit cotangent placement (`to_ct_aval()`), delegating
    replicated/sharded-to-unreduced lowering directly to `jax.sharding.reshard` (`placed_like`)."""
    return placed_like(gradient, cotangent_aval(primal_or_aval))


def align_cotangent_pair(first: jax.Array, second: jax.Array, target) -> tuple[jax.Array, jax.Array]:
    """Align two Explicit cotangent contributions to `target`'s cotangent placement when their full
    Explicit sharding specs (partitions or `unreduced`) disagree."""
    p0 = explicit_placement(jax.typeof(first))
    p1 = explicit_placement(jax.typeof(second))
    if p0 == p1:
        return first, second
    return as_cotangent_placement(first, target), as_cotangent_placement(second, target)


def compatible_added(prior: jax.Array, d: jax.Array, matrix: jax.Array, *,
                     transpose_rhs: bool, unreduced: frozenset[str]) -> bool:
    """Whether `prior` can fuse into `d @ matrix`'s `_added` epilogue without losing a requested
    partial contraction or clashing on Explicit free-axis partitions."""
    pp = explicit_placement(jax.typeof(prior))
    dp = explicit_placement(jax.typeof(d))
    mp = explicit_placement(jax.typeof(matrix))
    if pp is None and dp is None and mp is None:
        return True
    if pp is not None and pp.spec.unreduced:
        return False
    if dp is None or mp is None:
        return pp is None
    d_parts = spec_partitions(dp.spec, d.ndim)
    m_parts = spec_partitions(mp.spec, matrix.ndim)
    m_contract = -1 if transpose_rhs else -2
    m_free = -2 if transpose_rhs else -1
    if unreduced and (unreduced & set(mesh_axes(d_parts[-1])) & set(mesh_axes(m_parts[m_contract]))):
        return False
    if set(mesh_axes(d_parts[-2])) & set(mesh_axes(m_parts[m_free])):
        return False
    if pp is None:
        return True
    p_parts = spec_partitions(pp.spec, prior.ndim)
    return p_parts[-2] == d_parts[-2] and p_parts[-1] == m_parts[m_free]


def select_placed(mask: jax.Array, on_true: jax.Array, on_false: jax.Array | None = None) -> jax.Array:
    """`jnp.where(mask, on_true, on_false)` preserving Explicit `reduced`/`unreduced` metadata
    (bypassing `jnp.where`'s `broadcast_shardings`, which rejects `reduced`/`unreduced` specs)."""
    placed = explicit_placement(jax.typeof(on_true))
    if placed is None or (not placed.spec.unreduced and not placed.spec.reduced):
        return jnp.where(mask, on_true, jnp.zeros((), on_true.dtype) if on_false is None else on_false)
    cond = jax.sharding.reshard(
        jnp.broadcast_to(mask, on_true.shape),
        jax.sharding.NamedSharding(placed.mesh, jax.sharding.PartitionSpec(*placed.spec.partitions)),
    )
    if on_false is None:
        other = placed_like(jnp.zeros_like(on_true), jax.typeof(on_true))
    elif on_false.shape != on_true.shape:
        other = jax.lax.broadcast_in_dim(
            on_false, on_true.shape, tuple(range(on_true.ndim)), out_sharding=jax.typeof(on_true).sharding)
    else:
        other = on_false
    return jax.lax.select(cond, on_true, other)


def held_manual(named: Collection[str]) -> set[str]:
    """The axes a map splitting its operands over the `named` axes holds manual: those, and every Explicit
    axis of size one the context leaves it (`_newly_manual_axes`). Such an axis splits nothing, so no spec
    names it (`dew.mesh.logical_spec` drops it), yet an operand's type may: left to the map's context, the
    values its body makes, typed off it, met its operands typed on it (row 19573: a combined exchange's
    `jnp.where` met `P('sequence', None)` beside `P(None, None)` under `sequence=1`); held, the map takes
    each operand off it (`placed_for_map`), splitting nothing."""
    mesh = jax.sharding.get_abstract_mesh()
    return {*named, *(axis for axis in _newly_manual_axes(mesh)
                      if axis in mesh.explicit_axes and mesh.shape[axis] == 1)}


def placed_back[T](spec: jax.sharding.PartitionSpec, x: T) -> T:
    """`x` placed as `spec` places it over the mesh's Explicit axes (`resharded_as`, its part off the Auto
    axes, as `placed_for_map` splits it), then over its Auto ones (`constrained`, its Auto part), a mixed
    mesh's both, the Auto constraint last so the reshard's own placement of them does not undo it: a map's
    output returned as its caller lies. With no mesh in context, no spec names its axes: `x` lies as its type
    places it (a scan's carry on an Explicit mesh its arrays alone state)."""
    mesh = jax.sharding.get_abstract_mesh()
    if not mesh.axis_names:
        return x
    auto = frozenset(mesh.auto_axes)
    return constrained(resharded_as(kept_axes(spec, lambda axis: axis not in auto), x), spec)


def residual_carry(x: jax.Array) -> jax.Array:
    """`x`, a scanned run's carry, as each of its layers returns it: placed as the residual stream is
    (`residual_axes`) over the mesh's Explicit axes too (`placed_back`). A scan holds its carry's type
    fixed, and on a mesh whose Explicit axes split the positions a stack's input arrives as its tokens lay,
    unsplit, where its layers return it split: a run updated in its backward scans so as well."""
    return placed_back(logical_spec(residual_axes(x), x.shape), x)


def rows_over(spec: jax.sharding.PartitionSpec, axes: tuple[str, ...]) -> jax.sharding.PartitionSpec:
    """`spec` with its rows, its leading dimension, split over `axes` after its own."""
    if not axes:
        return spec
    parts = spec_partitions(spec, 1)
    leading = (*mesh_axes(parts[0]), *axes)
    return jax.sharding.PartitionSpec(leading[0] if len(leading) == 1 else leading, *parts[1:])


def placed_for_map[Operands](specs, operands: Operands, manual: Collection[str]) -> Operands:
    """`operands` placed as a map holding the `manual` axes takes them under `specs` (a spec, or None, at
    each operand's node; `manual_map`'s, `dew.nn.moe`'s dispatch's): where an axis it holds manual is
    Explicit, JAX's map takes an operand only where its type places it on those axes as its spec does, its
    cotangent leaving the map placed so, so each is resharded to its spec's partitions over the manual
    axes but the Auto ones (`resharded_as`), as the partitioner places an Auto operand, its cotangent
    returning placed as its type is (the reshard's transpose; a mixed mesh's operand given whole beside a
    split one took a split cotangent against its replicated type), and kept where its type places it on
    every Explicit axis the map leaves alone (`_for_map`: an expert bank's tensor split under an expert
    map, which the spec names none of, gathered before every dispatch otherwise). Where none is Explicit,
    each as it is."""
    mesh = jax.sharding.get_abstract_mesh()
    held = frozenset(manual)
    if not held & set(mesh.explicit_axes):
        return operands
    auto = frozenset(mesh.auto_axes)

    def placed(spec: jax.sharding.PartitionSpec | None, operand):
        if spec is None:
            return operand
        own = kept_axes(spec, lambda axis: axis not in auto)
        return jax.tree.map(lambda leaf: resharded_as(_for_map(own, leaf, held), leaf), operand)

    return jax.tree.map(placed, specs, operands, is_leaf=_is_spec)


def _for_map(spec: jax.sharding.PartitionSpec, leaf, manual: frozenset[str]) -> jax.sharding.PartitionSpec:
    """Where a map holding the `manual` axes takes `leaf` under `spec` (its partitions over those axes,
    `placed_for_map`'s): each dimension on the spec's manual axes and the leaf's own others, its type's whole
    placement there where its manual part is the spec's already; its sums over the axes the map leaves alone
    its type's."""
    placed = explicit_placement(jax.typeof(leaf)) if isinstance(leaf, jax.Array) else None
    if placed is None:
        return spec
    def padded(each: jax.sharding.PartitionSpec) -> jax.sharding.PartitionSpec:
        return each.update(partitions=(*each.partitions, *(None,) * (leaf.ndim - len(each.partitions))))

    given, own = padded(placed.spec), padded(spec)

    def entry(mine, theirs):
        if mine is jax.sharding.PartitionSpec.UNCONSTRAINED:
            return mine
        held = mesh_axes(theirs)
        if tuple(axis for axis in held if axis in manual) == mesh_axes(mine):
            return held or None
        return (*mesh_axes(mine), *(axis for axis in held if axis not in manual)) or None

    unreduced = own.unreduced | (given.unreduced - manual)
    return own.update(partitions=tuple(map(entry, own.partitions, given.partitions)),
                      reduced=own.reduced | (given.reduced - manual), unreduced=unreduced,
                      unreduced_kind=(own.unreduced_kind or given.unreduced_kind) if unreduced else None)


def resharded_as(spec: jax.sharding.PartitionSpec | None, operands):
    """`operands` (a map's operand's leaves under one spec, `manual_map`'s and `dew.nn.moe`'s dispatch's),
    each placed at `spec`, its partitions padded to the operand's rank and its reductions kept: an Explicit
    placement resharded where its type places it otherwise, and an array its type places on no mesh (a
    value the call closes over) placed there under a mesh in context with Explicit axes, whose map refuses
    an operand off it. With no `spec`, each as it is."""
    def placed(x):
        if spec is None or not isinstance(x, jax.Array):
            return x
        held = explicit_placement(jax.typeof(x))
        wanted = spec.update(partitions=(*spec.partitions, *(None,) * (x.ndim - len(spec.partitions))))
        if held is None:
            meshless = not jax.typeof(x).sharding.mesh.axis_names
            explicit = bool(jax.sharding.get_abstract_mesh().explicit_axes)
            return jax.sharding.reshard(x, wanted) if meshless and explicit else x
        given = held.spec.update(partitions=(*held.spec.partitions,
                                             *(None,) * (x.ndim - len(held.spec.partitions))))
        alike = (tuple(map(mesh_axes, given.partitions)) == tuple(map(mesh_axes, wanted.partitions))
                 and (given.reduced, given.unreduced) == (wanted.reduced, wanted.unreduced))
        return x if alike else jax.sharding.reshard(x, wanted)

    return jax.tree.map(placed, operands)


def shard_shapes(operands: Sequence[jax.Array | jax.ShapeDtypeStruct], specs
                 ) -> tuple[jax.ShapeDtypeStruct, ...]:
    """Each of `operands` as `manual_map(local, specs, ...)` hands it to `local`: its shape on each shard of
    the axes its spec names (`jax.sharding.NamedSharding.shard_shape`), whole off a mesh or where the
    context holds every axis manual already."""
    mesh = jax.sharding.get_abstract_mesh()
    newly = _newly_manual_axes(mesh)
    manual = [axis for axis in mesh.axis_names if axis in newly]
    if not manual:
        return tuple(jax.ShapeDtypeStruct(x.shape, x.dtype) for x in operands)
    # The axes the map holds manual alone: an axis an outer map holds manual already is no shard here, and a
    # sharding over it is refused (a manual subgroup, JAX's op_shardings).
    held = jax.sharding.AbstractMesh(tuple(mesh.shape[axis] for axis in manual), tuple(manual))
    return tuple(jax.ShapeDtypeStruct(jax.sharding.NamedSharding(held, spec).shard_shape(x.shape), x.dtype)
                 for x, spec in zip(operands, specs, strict=True))


def spread_apart(spec: jax.sharding.PartitionSpec, mesh, value: jax.Array | None = None) -> bool:
    """Whether `spec`, the layout's placement of a value (read as it stores it, `stored_on`), holds it over
    more than one of `mesh`'s devices now: it names an axis of more than one device (a replicated value names
    none, or only axes of one), over an Explicit axis as `value`'s own type still splits it over that axis
    (`dew.mesh.spec_axes`: a weight gathered whole under an Explicit mesh, as a loop's passes read their
    block, `dew.nn.looping.Loop.gathered`, is typed reduced over the axes it was gathered over and splits
    over none, row 15908), over an Auto axis as the layout places it, which no type carries."""
    explicit = set(mesh.explicit_axes)
    held = spec_axes(jax.typeof(value).sharding.spec) if value is not None and explicit else set()
    return any(mesh.shape[axis] > 1 and (axis not in explicit or axis in held) for axis in spec_axes(spec))


def stored_on(mesh):
    """`mesh` as a layout stores parameters on it, every axis Auto (`Layout.leaf_spec` refuses an Explicit
    one): where a traced program turned some Explicit (a loop's gathered passes, `explicit_over`), what the
    layout places a parameter on is read there, and whether it is still held there by its type
    (`spread_apart`)."""
    if not mesh.explicit_axes:
        return mesh
    return jax.sharding.AbstractMesh(mesh.axis_sizes, mesh.axis_names,
                                     axis_types=(jax.sharding.AxisType.Auto,) * len(mesh.axis_names))


def weights_apart(module) -> bool:
    """Whether the traced program's layout (`placing`) places any of `module`'s parameters over more than one
    device (`spread_apart`), each read at the path it is stored at (`stored_path`) on the mesh as it stores
    them (`stored_on`), as a projection mapped per
    shard reads its weight (`dew.nn.kernels.projections.shard_placement`): weights a reduce-scatter forms the
    gradients of, which a decoder stack's boundary binds a layer behind (`tied_at_layer`); none where no
    layout is traced under, or it replicates them all (an Auto data-parallel mesh's), or they are held
    gathered (`spread_apart`'s `value`)."""
    layout = placed_layout()
    if layout is None or "params" not in module.variables:
        return False
    mesh = jax.sharding.get_abstract_mesh()
    scope = tuple(jax.tree_util.DictKey(name) for name in ("params", *module.scope.path))
    stored = stored_on(mesh)
    return any(spread_apart(layout.leaf_spec(stored, stored_path((*scope, *path)), leaf), mesh, leaf)
               for path, leaf in jax.tree_util.tree_leaves_with_path(module.variables["params"]))


@contextlib.contextmanager
def tied_at_layer() -> Iterator[None]:
    """Trace a layer whose weights its decoder stack tied at the layer before's input
    (`dew.nn.backbones.decoder_stack.layer_boundary`): that input's cotangent leaves the layer before only
    with these weights' reduced gradients formed, so each projection gathering them (`on_shards`) leaves out
    its own tie, and its gradient's reduce-scatter overlaps the layer before's backward. The boundary ties the
    layer's own parameters (its scope's): a projection of it gathering a weight held in another scope, which
    no decoder layer's does (a looped pass reads its own run's again, which its boundary ties), would keep
    no tie of its own. A JAX user context (`dew._cache.TIED_AT_LAYER`): what a trace reads through it is part
    of JAX's trace context."""
    with _cache.TIED_AT_LAYER(new_value=True):
        yield


def widened_whole(weight: jax.Array | None) -> jax.Array | None:
    """A weight a shard map reads whole on every shard, widened to at least fp32 before the map: each shard's
    gradient of it a partial sum over the shard's rows or tokens, which the map's transpose adds over the
    shards in fp32, the widening's transpose rounding their total once to the weight's own dtype, where a
    narrow weight's partials each rounded before they added (a bf16 conv's taps and bias, a norm's scale).
    The kernels in the map widen their loads of it as they would; None stays None."""
    from dew.nn.precision import at_least_fp32  # it imports this module

    return None if weight is None else weight.astype(at_least_fp32(weight.dtype))


def on_shards(local: Callable, spec: jax.sharding.PartitionSpec, operands: Sequence[jax.Array | None],
              whole: Collection[int] = (), out_specs=None, gathered: Mapping[int, jax.sharding.PartitionSpec]
              = types.MappingProxyType({}), heads: Mapping[int, int] = types.MappingProxyType({}),
              split: MeshAxes = None):
    """`local(*operands)` on each shard (`manual_map`), each operand placed by its role: as `spec` along its
    leading dimensions (a token mask `[B, S]` beside activations `[B, S, D]`), whole on every shard where
    its index is in `whole` (a weight or a conv's taps, whose gradient the transpose sums over the
    shards), where its parameter is placed (`gathered`, by index: a projection's weight where its layout
    puts it, `dew.distributed.placement.Layout.leaf_spec`) and gathered whole in the map, so its gradient
    leaves it summed over the shards and scattered back to that placement (the gather's transpose, a
    reduce-scatter), or absent (None); and split over `split` along the dimension `heads` names by index
    besides (a mixer's heads, a token's at 2 and a channel weight's at 0, `sequence_heads`); the outputs
    placed as `out_specs`, `spec` unless given (row 1923: one builder of a kernel's per-shard specs from its
    operands' roles)."""
    def placed(index: int, operand: jax.Array) -> jax.sharding.PartitionSpec:
        if index in gathered:
            return gathered[index]
        entries = [] if index in whole else list(spec_partitions(spec)[:operand.ndim])
        if index in heads:
            entries += [None] * (heads[index] + 1 - len(entries))
            entries[heads[index]] = split
        if index in whole:
            return jax.sharding.PartitionSpec(*entries)
        return spec.update(partitions=tuple(entries))

    specs = tuple(None if operand is None else placed(index, operand)
                  for index, operand in enumerate(operands))

    if gathered and not _cache.TIED_AT_LAYER.value:
        # Tie the row-sharded operands' cotangents to the gathered parameters' reduced gradients outside
        # `manual_map` (row 12898): a barrier inside `local` (`with_gradients_formed`) sits before the map's
        # `psum` / `psum_scatter`, letting XLA combine every layer's unreduced weight gradients into one
        # collective at the step's end and defer other per-layer reductions past earlier layers. A layer its
        # stack tied a layer early (`tied_at_layer`) is bound there instead, each reduce-scatter one layer
        # behind its backward rather than before the layer below's (row 15471).
        operands = formed_together_at(tuple(operands), gathered)

    def held(*operands):
        return local(*(gathered_whole(operand, gathered[index]) if index in gathered else operand
                       for index, operand in enumerate(operands)))

    return manual_map(held if gathered else local, specs, spec if out_specs is None else out_specs)(*operands)


def gathered_whole(operand: jax.Array, spec: jax.sharding.PartitionSpec,
                   dtype: jax.typing.DTypeLike | None = None) -> jax.Array:
    """A shard of `operand`, placed by `spec`, gathered whole along each dimension `spec` splits, the
    gathered value named (`GATHERED_WEIGHTS`) for a plan that saves it rather than gather it again; in
    `dtype` where its every reader computes it in that narrower float (`narrowly`), the gather and a saved
    copy each half an fp32 master's bytes under bf16."""
    if not spec_axes(spec):
        return operand
    return narrowly(functools.partial(_named_gather, spec=spec), operand, dtype)


def _all_gathered(operand: jax.Array, spec: jax.sharding.PartitionSpec) -> jax.Array:
    """A shard of `operand` gathered along each dimension `spec` splits (inside a map holding its axes)."""
    for axis, entry in enumerate(spec.partitions):
        if names := mesh_axes(entry):
            operand = jax.lax.all_gather(operand, names, axis=axis, tiled=True)
    return operand


def _named_gather(operand: jax.Array, *, spec: jax.sharding.PartitionSpec) -> jax.Array:
    return checkpoint_name(_all_gathered(operand, spec), GATHERED_WEIGHTS)


def narrowly(move: Callable[[jax.Array], jax.Array], operand: jax.Array,
             dtype: jax.typing.DTypeLike | None, *, copied: bool = False, copy: jax.Array | None = None
             ) -> jax.Array:
    """`move(operand)`, a move of `operand`'s elements between devices (a gather: no arithmetic), its bits in
    `dtype` alone where `dtype` is a float narrower than `operand`'s: its value `operand` rounded to `dtype`
    and held in `operand`'s dtype, what a reader computing in `dtype` reads of it bit for bit, and its
    derivative `move`'s of `operand` itself, so each cotangent reaching it is summed, and moved back (a
    gather's reduce-scatter), in `operand`'s dtype, never rounded to `dtype`. `move(operand)` elsewhere. The
    one narrow move: an expert dispatch's banks (`dew.nn.moe`) and a looped block's gathered copy
    (`gathered_over`). `copied`, where a step's copy of `operand` takes the narrowing's place once a plan
    holds one (a looped block's gathered read, handed the copy): the cast is a narrowing read
    (`NARROW_READ`), which a plan copies; else (a dispatch's gather, which reads the master) it is none, so no
    plan holds a copy no read takes (row 16824). `copy`, the step's copy of `operand` in `dtype` where the
    caller holds one (`dew.nn.copies`, `operand`'s cast bit for bit): moved in the cast's place, so no read
    of `operand` moves it, its derivative still `operand`'s and none the copy's."""
    if dtype is None or not narrower(jnp.dtype(dtype), operand.dtype):
        return move(operand)
    return _narrow_move(move, operand, jnp.dtype(dtype), copied, copy)


def _moved_narrow(move: Callable[[jax.Array], jax.Array], operand: jax.Array, dtype: jnp.dtype,
                  copied: bool, copy: jax.Array | None) -> jax.Array:
    from dew.nn.protocols import NARROW_READ

    if copy is None:
        # The narrowing a step's copy of the operand would stand in for, marked on the cast itself where it
        # does.
        # A gathered copy replaces this conversion in the forward.
        # The move's derivative acts on the master, skipping the cast.
        with jax.named_scope(GATHERED_WEIGHTS), (
                jax.named_scope(NARROW_READ) if copied else contextlib.nullcontext()):
            copy = operand.astype(dtype)
    return move(copy).astype(operand.dtype)


_narrow_move = bind(
    Statement("test_a_stored_expert_primal_holds_every_order", nondiff_argnums=(0, 2, 3),
              meaning=lambda move, operand, dtype, copied, copy: move(operand)),
    Realization(_moved_narrow, kind=KernelGlue()))


def grouped_heads(shape: tuple[int, ...], groups: int) -> tuple[MeshAxes, MeshAxes]:
    """The mesh axes the rule table splits a `[B, T, H, ...]` activation's rows and heads over
    (`HEADS`), its heads whole where their split does not divide the `groups` they read (`_dividing`): a
    per-shard kernel's placement (`manual_map`)."""
    spec = logical_spec(HEADS, shape)
    rows, heads = (spec[i] if i < len(spec) else None for i in (0, 2))
    return rows, _dividing(heads, groups)


def sequence_heads(batch: int, length: int, heads: int, groups: int) -> tuple[MeshAxes, MeshAxes, MeshAxes]:
    """The mesh axes a split over the sequence (`dew.nn.linear.over_sequence`) places a `[B, S, H, ...]`
    activation's rows, sequence and heads over: the rows and the sequence as the rule table places a
    `[batch, length, ...]` activation, the heads by their rule read with the axes those and an enclosing
    vmap hold (`vmapped_axes`: a pipeline stage's) set aside (a rule naming them takes what it has left, or
    its next where none), whole where their split does not divide the `groups` they read (`_dividing`). The
    one statement of it for
    every recurrent mixer's split: where a tensor axis held every head whole, each of its devices ran the
    whole mixer's conv and scan (row 1437, train 1108's F1)."""
    rows, sequence = logical_spec(("activation_batch", "activation_length"), (batch, length))
    taken = {*mesh_axes(rows), *mesh_axes(sequence), *vmapped_axes()}
    left = tuple((name, None if assignment is None else tuple(axis for axis in mesh_axes(assignment)
                                                              if axis not in taken))
                 for name, assignment in axis_rules())
    split = mesh_axes((*logical_spec(("activation_heads",), (heads,), rules=left), None)[0])
    return rows, sequence, _dividing(split or None, groups)


def _dividing(heads: MeshAxes, groups: int) -> MeshAxes:
    """`heads`, the mesh axes splitting a call's heads, where their split divides the `groups` its heads read
    (a delta rule's key heads, Mamba-2's B and C), else None (the heads whole), so no group's gradient is
    summed across shards."""
    mesh = jax.sharding.get_abstract_mesh()
    return None if groups % math.prod(mesh.shape[axis] for axis in mesh_axes(heads)) else heads


def constrain(x: jax.Array, axes: LogicalAxes) -> jax.Array:
    """`x` placed as `logical_spec` places the dimensions `axes` names.

    Without it GSPMD picks each activation's placement from the weights
    around it, and splits the residual width wherever fsdp splits the
    matrices that read it: every projection then sums partial products
    across the fsdp axis, rounded before the sum, instead of gathering the
    weight. With it fsdp gathers weights and splits rows, as fully sharded
    data parallelism is defined. Under a pipeline's vmap the stage axis takes
    the vmapped dimension (`constrained` says where it leaves `x` as it is)."""
    return constrained(x, lambda: logical_spec(axes, x.shape))


def constrained[T](x: T, spec: jax.sharding.PartitionSpec | Callable[[], jax.sharding.PartitionSpec]) -> T:
    """`x` constrained to `spec` (or what it returns) over the Auto axes of the mesh in context
    (`auto_part`): an Explicit axis stays where `x`'s type places it, a Manual one is a `shard_map`'s own.
    Where no axis a constraint here places holds more than one device (`placed_axes`), `x` stays as it is: a
    constraint there places nothing, and one device's step carried 1,525 of them (row 5855). The one rule
    every placement constraint of Dew's goes through."""
    mesh = jax.sharding.get_abstract_mesh()
    if mesh.empty or not placed_axes(mesh):
        return x
    return jax.lax.with_sharding_constraint(x, auto_part(spec() if callable(spec) else spec, mesh))


def gathered_over(x: jax.Array, spec: jax.sharding.PartitionSpec, axes: str | Collection[str], *,
                  reduced: bool = True, dtype: jax.typing.DTypeLike | None = None,
                  copy: jax.Array | None = None) -> jax.Array:
    """`x`, placed as `spec`, gathered whole over `axes`, Explicit axes of the mesh in context
    (`explicit_over`), and a matrix reduced over them (`PartitionSpec`'s `reduced`): every device holds the
    one copy, and a gradient reaching it through a product stays unreduced, each use's partial sum added
    as it lies, reduced over `axes` once where its transpose places it back as `spec` places it over the
    mesh's Explicit axes: the shard each device holds all-gathered whole in a map over the axes, whose
    transpose reduce-scatters the partial sums back to it, never an all-reduce of the whole matrix. A vector
    reduced so (a norm's scale, its every read a row operation's weight, `rows_weighed_first`) is whole on
    every device already where `spec` splits it over none of `axes`, its uses' partial sums reduced once
    where it was typed (row 19914). A leaf not `reduced` (a matrix a product with no operand the axes split
    reads, which JAX types no reduced operand of; a vector a read beside the rows meets outside a map) is
    held replicated over `axes`, so each of its uses reduces its gradient as an Auto axis would. `dtype`,
    the narrower float a reduced matrix's every reader
    computes it in where the caller knows one: its shards gathered in it (`narrowly`), the copy what those
    readers read and its partial sums still added and reduce-scattered in `x`'s dtype; `copy`, a step's copy
    of `x` in `dtype` (`dew.nn.copies`), gathered in its place (`narrowly`'s `copy`), so `x` itself never
    moves however its reads read it.
    `x` is first placed over the Explicit axes as `spec` places it there (from a type placing it on the
    mesh the step traces): what `dew.nn.backbones.looping`'s gathered block reads."""
    mesh = jax.sharding.get_abstract_mesh()
    explicit = set(mesh.explicit_axes)
    dropped = {axes} if isinstance(axes, str) else set(axes)
    aligned = handed_aligned_spec(spec, dropped & explicit)
    assert aligned is not None
    lying = kept_axes(aligned, explicit.__contains__)
    placed = jax.sharding.reshard(x, lying)
    kept = kept_axes(aligned, (explicit - dropped).__contains__)
    if not reduced:
        return jax.sharding.reshard(placed, kept)
    stacked = stacked_axes(mesh, dropped & explicit)
    if not stacked:
        return jax.sharding.reshard(placed, kept)
    # Reorder mixed `(fsdp, tensor)` -> `(tensor, fsdp)` via `aligned` so `shard_map` over `stacked`
    # plus any retained axis sharing a dimension keeps retained shards contiguous and preserves narrow
    # `dtype` all-gather and FP32 reduce-scatter.
    placed_parts = spec_partitions(jax.typeof(placed).sharding.spec, x.ndim)
    stacked_set = set(stacked)
    split = {dim: tuple(axis for axis in mesh_axes(entry) if axis in stacked_set)
             for dim, entry in enumerate(placed_parts)
             if set(mesh_axes(entry)) & stacked_set}
    own = jax.sharding.PartitionSpec(*(split.get(dim) for dim in range(x.ndim)))
    shared_retained = {axis for dim in split for axis in mesh_axes(placed_parts[dim])
                       if axis not in stacked_set}
    mapped = stacked_set | shared_retained

    def _entry(names: tuple[str, ...]) -> str | tuple[str, ...] | None:
        return None if not names else names[0] if len(names) == 1 else names

    in_spec = jax.sharding.PartitionSpec(*(
        _entry(tuple(axis for axis in mesh_axes(entry) if axis in mapped))
        for entry in placed_parts))
    out_spec = jax.sharding.PartitionSpec(*(
        _entry(tuple(axis for axis in mesh_axes(entry) if axis in shared_retained))
        for entry in placed_parts), reduced=frozenset(stacked))

    def gathered(shard, *copied):
        # A step's copy takes this narrowing's place once a plan holds one (`narrowly`'s `copied`), and
        # moves in its place where the caller hands it (`copy`).
        return narrowly(functools.partial(_all_gathered, spec=own), shard, dtype, copied=True,
                        copy=copied[0] if copied else None)

    operands = (placed,) if copy is None else (placed, jax.sharding.reshard(copy, lying))
    return jax.shard_map(gathered, in_specs=(in_spec,) * len(operands), out_specs=out_spec,
                         axis_names=mapped, check_vma=False)(*operands)


def stacked_axes(mesh: jax.sharding.AbstractMesh | jax.sharding.Mesh, axes: Collection[str]
                 ) -> tuple[str, ...]:
    """The axes of `axes` a copy gathered whole over them is reduced over (`gathered_over`) and a copy handed
    whole on each of their devices is stacked over (`handed_over`): those of more than one device on `mesh`,
    in its order."""
    return tuple(name for name in mesh.axis_names if name in axes and mesh.shape[name] > 1)


@dataclasses.dataclass(frozen=True)
class HandedLayout:
    """Canonical normalized placement for a matrix shared across `stacked` axes and any retained axes
    (such as `(fsdp, tensor)` -> `(tensor, fsdp)`), shared by `handed_copy`, `handed_over`,
    `with_partials`, and `folded_partials` (row 17651)."""

    aligned: jax.sharding.PartitionSpec
    stack: jax.sharding.PartitionSpec
    splits: tuple[tuple[int, tuple[str, ...]], ...]
    handed_splits: tuple[tuple[int, tuple[str, ...]], ...]
    replicas: tuple[str, ...]


def handed_layout(spec: jax.sharding.PartitionSpec, ndim: int,
                  stacked: tuple[str, ...]) -> HandedLayout:
    """Derive the canonical aligned placement, stacked copy spec, split axes, and replica axes once."""
    aligned = handed_aligned_spec(spec, stacked)
    assert aligned is not None
    splits = tuple((dim, tuple(mesh_axes(entry)))
                   for dim, entry in enumerate(spec_partitions(aligned, ndim)) if entry is not None)
    handed_splits = tuple((dim, tuple(axis for axis in axes if axis in stacked)) for dim, axes in splits)
    used = {axis for _, axes in splits for axis in axes}
    replicas = tuple(axis for axis in stacked if axis not in used)
    return HandedLayout(aligned, handed_spec(spec, ndim, stacked), splits, handed_splits, replicas)


def handed_spec(spec: jax.sharding.PartitionSpec | None, ndim: int,
                stacked: tuple[str, ...]) -> jax.sharding.PartitionSpec:
    """Placement of a handed copy `[|stacked|, *leaf]` retaining every non-`stacked` axis (row 17651)."""
    if spec is None:
        return jax.sharding.PartitionSpec(stacked)
    kept = kept_axes(spec, lambda axis: axis not in set(stacked))
    return jax.sharding.PartitionSpec(stacked, *spec_partitions(kept, ndim))


def handed_aligned_spec(spec: jax.sharding.PartitionSpec | None,
                        axes: Collection[str]) -> jax.sharding.PartitionSpec | None:
    """`spec` with every dimension splitting both non-`axes` (retained) and `axes` (stacked) ordered
    retained-first, stacked-second so gathering/scattering over `axes` leaves retained shards contiguous
    (row 17651)."""
    if spec is None:
        return None
    stacked = set(axes)
    parts = []
    for entry in spec_partitions(spec):
        names = mesh_axes(entry)
        ordered = (*(a for a in names if a not in stacked), *(a for a in names if a in stacked))
        parts.append(None if not ordered else ordered[0] if len(ordered) == 1 else ordered)
    return spec.update(partitions=tuple(parts))


def reordered_placement(x: jax.Array, src_spec: jax.sharding.PartitionSpec,
                        dst_spec: jax.sharding.PartitionSpec) -> jax.Array:
    """Move `x` between `src_spec` and `dst_spec` when a dimension mixes stacked and retained axes in
    reverse order (such as `('fsdp', 'tensor')` vs `('tensor', 'fsdp')`), a no-op when their active
    orders already match (row 17651)."""
    mesh = jax.sharding.get_abstract_mesh()
    if mesh.empty:
        return x
    active = {name for name in mesh.axis_names if mesh.shape[name] > 1}
    src = kept_axes(src_spec, active.__contains__)
    dst = kept_axes(dst_spec, active.__contains__)
    if spec_partitions(src, x.ndim) == spec_partitions(dst, x.ndim):
        return x
    if not mesh.auto_axes:
        return jax.sharding.reshard(x, dst)
    region = mesh.update_axis_types(dict.fromkeys(mesh.auto_axes, jax.sharding.AxisType.Explicit))
    with jax.sharding.use_abstract_mesh(region):
        moved = jax.sharding.reshard(jax.sharding.reshard(x, src), dst)
    return constrained(typed_on(moved, mesh), dst_spec)


def handed_over(copy: jax.Array, axes: Collection[str],
                spec: jax.sharding.PartitionSpec | None = None) -> jax.Array:
    """A matrix's copy a caller hands on each device of `axes` (Explicit axes of the mesh in context),
    stacked `[n, *leaf]` with its axis 0 over them (`stacked_axes`, `n` their devices) and retaining any
    non-`axes` placement (such as tensor parallelism; row 17651), read as `gathered_over` reads a matrix
    gathered: each device's own copy, reduced over `axes`, no move made. Its gradient is each device's
    partial sum, stacked as the copy is, no sum taken: what a caller adds up over several steps and reduces
    once (a reduce-scatter of axis 0's sum to where the parameter lies). Pass the leaf's canonical `spec`
    when reading from an Auto or mixed outer mesh inside `explicit_over` so non-`axes` partitions stay
    sharded."""
    mesh = jax.sharding.get_abstract_mesh()
    stacked = stacked_axes(mesh, axes)
    count = math.prod(mesh.shape[name] for name in stacked)
    if copy.ndim < 3 or copy.shape[0] != count:
        raise ValueError(f"a handed copy of a matrix is stacked over the {count} devices of {stacked} "
                         f"({count}, *leaf), got {copy.shape}")
    explicit = set(mesh.explicit_axes)
    if spec is not None:
        retained = spec_partitions(
            kept_axes(spec, lambda axis: axis in explicit and axis not in set(stacked)),
            copy.ndim - 1)
    else:
        placed = explicit_placement(jax.typeof(copy))
        retained = (() if placed is None else spec_partitions(
            kept_axes(placed.spec, lambda axis: axis not in set(stacked)), copy.ndim)[1:])
    copy_spec = jax.sharding.PartitionSpec(stacked, *retained)
    whole = jax.sharding.PartitionSpec(*(None,) * (copy.ndim - 1), reduced=frozenset(stacked))
    own = jax.shard_map(lambda held: held[0], in_specs=jax.sharding.PartitionSpec(stacked), out_specs=whole,
                        axis_names=set(stacked), check_vma=False)
    return own(jax.sharding.reshard(copy, copy_spec))


def explicit_over[T](fn: Callable[[jax.Array], T], x: jax.Array) -> T:
    """`fn(x)` traced with the context mesh's Auto axes Explicit (as `jax.sharding.explicit_axes` traces),
    so every axis of the mesh in `fn` is Explicit or Manual: JAX's `broadcast_in_dim` keeps a reduced or
    unreduced placement (a scan transpose's zero accumulators among its results) only where no axis is
    Auto. `x`, a stream's rows, placed over those axes as `RESIDUAL` places them, what `fn` returns placed
    back on the mesh in context as its type places it there. An array `fn` reads from outside it is typed
    on the mesh in context, which no operation inside mixes with its own: `fn` places each it reads
    (`jax.sharding.reshard`, `gathered_over`), and `typed_on` what it writes elsewhere."""
    mesh = jax.sharding.get_abstract_mesh()
    axes = mesh.auto_axes
    if not axes:
        return fn(x)
    explicit = set(mesh.explicit_axes) | set(axes)
    lead = min(x.ndim, len(RESIDUAL))
    rows = kept_axes(logical_spec(RESIDUAL[:lead], x.shape[:lead]), explicit.__contains__)
    region = mesh.update_axis_types(dict.fromkeys(axes, jax.sharding.AxisType.Explicit))
    with jax.sharding.use_abstract_mesh(region):
        out = fn(jax.sharding.reshard(x, rows))
    return typed_on(out, mesh)


def typed_on[T](tree: T, mesh: jax.sharding.AbstractMesh) -> T:
    """`tree` with each array typed on another mesh than `mesh` (one `explicit_over` traced) placed back on
    `mesh` as its type places it over `mesh`'s Explicit axes, its sums still to take (`reduced`,
    `unreduced`) over those alone: a sum over an axis `mesh` leaves Auto is taken first, on the mesh it was
    typed on (an unreduced one reduced, a reduced copy kept whole), which no conversion between the meshes
    takes; every other leaf as it is."""
    explicit = frozenset(mesh.explicit_axes)

    def back(value):
        if not isinstance(value, jax.Array) or jax.typeof(value).sharding.mesh == mesh:
            return value
        sharding = jax.typeof(value).sharding
        if (sharding.spec.reduced | sharding.spec.unreduced) - explicit:
            # On the mesh it is typed on, whichever mesh the context holds.
            with jax.sharding.use_abstract_mesh(sharding.mesh.abstract_mesh):
                value = jax.sharding.reshard(value, _summed_over(sharding.spec, explicit))
        # Over `mesh`'s Explicit axes alone, as a map holding them reads it (`mapped_part`).
        with jax.sharding.use_abstract_mesh(mesh):
            return jax.sharding.reshard(value, mapped_part(jax.typeof(value).sharding.spec, explicit))
    return jax.tree.map(back, tree)
def placed_axes(mesh: jax.sharding.AbstractMesh) -> list[str]:
    """The axes of `mesh` a constraint traced here places (`automatic_axes`, those above one device no
    `shard_map` holds): not an Explicit axis, which an array's type places, nor an enclosing vmap's
    (`vmapped_axes`: inside a pipeline's stage, the stage axis, which the stage's vmap holds). Outside one,
    whatever runs runs on every stage, and the stage axis splits it like any other axis."""
    held = vmapped_axes()
    return [axis for axis in automatic_axes() if axis not in mesh.explicit_axes and axis not in held]


def auto_part(spec: jax.sharding.PartitionSpec,
              mesh: jax.sharding.Mesh | jax.sharding.AbstractMesh) -> jax.sharding.PartitionSpec:
    """`spec` over `mesh`'s Auto axes alone, which is what a sharding
    constraint may name: an array's type carries its Explicit axes
    (`MeshSpec.explicit`), placed by the operations that made it, and a
    Manual axis is a `shard_map`'s own (DiLoCo's replicas)."""
    auto = set(mesh.auto_axes)
    if auto == set(mesh.axis_names):
        return spec
    return kept_axes(spec, auto.__contains__)


def typed_mesh(value) -> contextlib.AbstractContextManager:
    """The mesh a kernel's map over `value`'s rows runs on (`row_maps.whole_rows`): delegates to the
    shared single-anchor scope resolver `dew.mesh.anchor_mesh_scope` (rows 17873, 17931, 18822)."""
    from dew.mesh import anchor_mesh_scope

    return anchor_mesh_scope(value, check_axis_names=True)[0]


def concrete_mesh(value) -> jax.sharding.Mesh | None:
    """The named mesh of devices placing `value` where it is an array this process holds, run eagerly; None
    for a tracer, None, or an array placed otherwise: the devices an eager allocation beside it is made on,
    which an abstract mesh (a type's, outside any mesh context) cannot allocate on."""
    if value is None or isinstance(value, jax_core.Tracer):
        return None
    sharding = getattr(value, "sharding", None)
    held = sharding.mesh if isinstance(sharding, jax.sharding.NamedSharding) else None
    return held if isinstance(held, jax.sharding.Mesh) else None


def placed_zeros(shape: tuple, dtype, sharding: jax.sharding.NamedSharding | None = None, *anchors,
                 weak_type: bool = False) -> jax.Array:
    """Zeros of `shape` and `dtype` (a float64 one's outside x64 too; weak where `weak_type`), placed at
    `sharding`'s Explicit axes (a type's, or None) and made where they are read: Dew's one allocation of a
    type's zeros (`precision._no_groups`, `factored`'s rescue, `xla_products._block_walk`; train 1490's
    review K-F2). Within a staging trace (`nested.staged`: a jit's, a scan's, `jax.make_jaxpr`'s), a constant
    under the placement's own abstract mesh, so it holds outside any mesh context and no mesh is entered
    while JAX traces (train 1490's K-F1: a jit's closure holds concrete anchors beside its tracers). Run
    eagerly, under an eager transformation too (`jax.jvp`, `jax.grad`, `jax.vmap`, `jax.disable_jit`), a
    constant broadcast at the type's placement has no devices: an abstract mesh allocates on none, and an
    eager `jax.jvp` makes a constant's symbolic zero tangent at that abstract mesh itself (train 1493's
    K-F1, an empty Explicit bank outside `jax.set_mesh`). So there they are read from `anchors`
    (`_read_none`): a sum over none of each one's values, there only for its placement and type, which
    puts the zeros where a product of the anchors would lie (a named mesh's devices, Explicit or Auto; the
    one device committed anchors lie on, committed there; else JAX's default) and gives them each
    transformation's zero (a tangent the anchors' moves, a batch). It reads no value, so a NaN or an
    infinity among them leaves the zeros +0."""
    leaves = [leaf for leaf in jax.tree.leaves(anchors) if isinstance(leaf, jax.Array | jax_core.Tracer)
              and not jnp.issubdtype(leaf.dtype, jax.dtypes.extended)]
    explicit = sharding if sharding is not None and sharding.mesh.explicit_axes else None
    spec = None if explicit is None else explicit.spec
    placed = (contextlib.nullcontext() if explicit is None
              else jax.sharding.use_abstract_mesh(explicit.mesh.abstract_mesh))
    narrowed = jax.dtypes.canonicalize_dtype(dtype) != jnp.dtype(dtype)
    from dew.nn.precision import at_least_fp32  # it imports this module

    # Its reads summed in a type every sum takes: no bool (theme 26's review: a product of bools' zeros), no
    # float narrower than float32 (refused where `jax_allow_f16_reductions` is off: train 1509's K-F1).
    named = jnp.dtype(dtype)
    summed = (jnp.dtype(jnp.int32) if named == jnp.bool_
              else at_least_fp32(named) if jnp.issubdtype(named, jnp.floating) else named)
    with jax.enable_x64(new_val=True) if narrowed else contextlib.nullcontext():
        # Made outside the placement's mesh: a constant of no mesh, which no eager call need place.
        zero = ad_util.zeros_like_aval(ShapedArray((), summed, weak_type=weak_type))
        with placed:
            if not staged():
                for leaf in leaves:
                    zero = jax.lax.add(zero, _read_none(leaf, zero))
            if summed != jnp.dtype(dtype):
                zero = lax_internal._convert_element_type(zero, jnp.dtype(dtype), weak_type=weak_type)
            return jax.lax.broadcast(zero, tuple(shape), out_sharding=spec)


def _read_none(anchor, zero: jax.Array) -> jax.Array:
    """A sum over none of `anchor`'s values, typed as `zero` is (its dtype and weakness): `anchor` broadcast
    to no rows and summed, a zero that lies where `anchor` lies and moves as it does (`placed_zeros`)."""
    typed = lax_internal._convert_element_type(jax.lax.broadcast(anchor, (0,)), zero.dtype,
                                               weak_type=jax.typeof(zero).weak_type)
    return jax.lax.reduce_sum(typed, tuple(range(jnp.ndim(anchor) + 1)))


def row_shards[R](local: Callable[..., R], *operands, whole: tuple = ()) -> R:
    """`local(*operands, *whole)`, a map of a call's rows each to a row of its own (every operand's leading
    axis and its result's its rows) beside arrays every row reads `whole`, on each shard of the rows where an
    Explicit axis splits an operand's (`manual_map`): its sorts, searches, gathers, scatters and iotas then
    read their own rows' entries alone, where JAX's Explicit types would ask each to place its operands
    alike; `local(*operands, *whole)` where no Explicit axis splits them. Each operand's leaf is placed on
    the rows first, one its type places on no Explicit mesh among them (which `manual_map` would leave as it
    lies) and one of a single row the call's rows share broadcast to them; `whole` on every shard."""
    leaves = [leaf for leaf in jax.tree.leaves(operands) if isinstance(leaf, jax.Array)]
    anchor, placed = next(((leaf, p) for leaf in leaves
                           if (p := explicit_spec(leaf)) is not None and p.spec.partitions
                           and p.spec.partitions[0] is not None), (None, None))
    if placed is None or anchor is None:
        return local(*operands, *whole)
    rows = placed.spec.partitions[0]
    spec, every = jax.sharding.PartitionSpec(rows), jax.sharding.PartitionSpec()
    row_sharding = jax.sharding.NamedSharding(placed.mesh, spec)
    whole_sharding = jax.sharding.NamedSharding(placed.mesh, every)
    batch = max(leaf.shape[0] for leaf in leaves)

    def on_rows(leaf):
        if not isinstance(leaf, jax.Array):
            return leaf
        return jax.sharding.reshard(jnp.broadcast_to(leaf, (batch, *leaf.shape[1:])), row_sharding)

    operands = jax.tree.map(on_rows, operands)
    whole = tuple(jax.sharding.reshard(array, whole_sharding) for array in whole)
    with typed_mesh(anchor):
        return manual_map(local, (spec,) * len(operands) + (every,) * len(whole), spec)(*operands, *whole)


def prefix_whole(sharding: jax.sharding.NamedSharding, count: int = 1, *,
                 memory_kind: str | None = None,
                 keep_memory: bool = True) -> jax.sharding.NamedSharding:
    """`sharding` with `count` leading whole (`None`) dimensions prefixed before its partitions, preserving
    `reduced`, `unreduced`, and `unreduced_kind` metadata (rows 18807, 17537)."""
    parts = (*(None,) * count, *spec_partitions(sharding.spec))
    kind = sharding.memory_kind if keep_memory and memory_kind is None else memory_kind
    return jax.sharding.NamedSharding(sharding.mesh, with_partitions(sharding.spec, parts),
                                      memory_kind=kind)


def drop_leading(sharding: jax.sharding.NamedSharding, count: int = 1, *,
                 memory_kind: str | None = None) -> jax.sharding.NamedSharding:
    """`sharding` with `count` leading dimensions dropped, preserving reduction metadata (row 18807)."""
    parts = spec_partitions(sharding.spec)[count:]
    kind = sharding.memory_kind if memory_kind is None else memory_kind
    return jax.sharding.NamedSharding(sharding.mesh, with_partitions(sharding.spec, parts),
                                      memory_kind=kind)


def _broadcast_owned_bits(row: jax.Array, owns: jax.Array,
                          lead_axes: tuple[str, ...]) -> jax.Array:
    """Broadcast `row` from the single shard along `lead_axes` where `owns` is True without floating-point
    arithmetic, preserving exact bit patterns including `-0.0`, subnormals, and NaN payloads."""
    dt = row.dtype
    if dt == jnp.bool_:
        contrib = jnp.where(owns, row.astype(jnp.uint8), jnp.uint8(0))
        return jax.lax.psum(contrib, lead_axes) != 0
    if jnp.issubdtype(dt, jnp.complexfloating):
        real = _broadcast_owned_bits(row.real, owns, lead_axes)
        imag = _broadcast_owned_bits(row.imag, owns, lead_axes)
        return jax.lax.complex(real, imag)
    itemsize = int(dt.itemsize)
    uint_dtype = {1: jnp.uint8, 2: jnp.uint8, 4: jnp.uint32, 8: jnp.uint64}.get(itemsize)
    if uint_dtype is None:
        contrib = jnp.where(owns, row.astype(jnp.uint8), jnp.uint8(0))
        return jax.lax.psum(contrib, lead_axes).astype(dt)
    bits = jax.lax.bitcast_convert_type(row, uint_dtype)
    contrib = jnp.where(owns, bits, uint_dtype(0))
    return jax.lax.bitcast_convert_type(jax.lax.psum(contrib, lead_axes), dt)


class _StageRowPlan(NamedTuple):
    mesh: jax.sharding.Mesh | jax.sharding.AbstractMesh
    lead_shape: tuple[int, ...]
    lead_parts_exp: tuple[tuple[str, ...], ...]
    lead_spec: jax.sharding.PartitionSpec
    out_spec: jax.sharding.PartitionSpec
    lead_axes: tuple[str, ...]


def _take_stage_row(stacked: jax.Array, indices: jax.Array, plan: _StageRowPlan) -> jax.Array:
    """Select a single indexed row across Explicit split leading axes inside one option-aware
    `options.program`, passing normalized indices as a dynamic operand so repeated row reads compile once."""
    def take_one(local, positions):
        owns = jnp.ones((), dtype=bool)
        local_offsets: list[jax.Array] = []
        for dim, dim_axes in enumerate(plan.lead_parts_exp):
            pos = positions[dim]
            if not dim_axes:
                local_offsets.append(pos)
                continue
            shards = math.prod(plan.mesh.shape[a] for a in dim_axes)
            local_dim = plan.lead_shape[dim] // shards
            rank = jax.lax.axis_index(dim_axes[0] if len(dim_axes) == 1 else dim_axes)
            start = rank * local_dim
            owns = owns & (pos >= start) & (pos < start + local_dim)
            local_offsets.append(jnp.clip(pos - start, 0, local_dim - 1))
        inner_mesh = jax.sharding.get_abstract_mesh()
        inner_out = jax.sharding.NamedSharding(inner_mesh, plan.out_spec)
        row = local.at[tuple(local_offsets)].get(out_sharding=inner_out)
        return _broadcast_owned_bits(row, owns, plan.lead_axes)

    return jax.shard_map(
        take_one, mesh=plan.mesh, axis_names=frozenset(plan.lead_axes),
        in_specs=(plan.lead_spec, jax.sharding.PartitionSpec()),
        out_specs=jax.sharding.PartitionSpec(), check_vma=False,
    )(stacked, indices)


def leading_row(stacked, index: tuple[int, ...]):
    """`stacked`'s row at `index`, the indices of its leading (stacked) axes, taken where it lies: a JAX array
    an Explicit axis splits (a stage-local store's leaf on its `stage` axis, `StageLocal`) placed as its own
    spec past those axes (`drop_leading`), selecting the indexed row on its owning shard before communicating
    only that single row across split leading axes instead of gathering the whole bank; any other array, a
    host array or a leaf read as it is read (`quantization.PackedDecode`, `StoredRow`) among them, by its own
    indexing."""
    if not index:
        return stacked
    from dew.nn.host_memory import fetched_at, on_host
    from dew.nn.kernels.options import program

    if isinstance(stacked, jax.Array) and on_host(stacked):
        # A gather uses device indices. Slice just this entry before moving it out of host memory.
        with typed_mesh(stacked):
            return program(fetched_at, static_argnums=(2,))(stacked, index, tuple(range(len(index))))
    placed = explicit_spec(stacked) if isinstance(stacked, jax.Array) else None
    if placed is None:
        return stacked[index]
    raw = explicit_placement(jax.typeof(stacked))
    assert raw is not None
    out_sharding = drop_leading(raw, len(index))
    parts = spec_partitions(raw.spec, stacked.ndim)
    lead_parts = parts[:len(index)]
    exp = frozenset(raw.mesh.explicit_axes) - frozenset(raw.mesh.manual_axes)
    lead_parts_exp = tuple(tuple(a for a in mesh_axes(entry) if a in exp) for entry in lead_parts)
    lead_axes = tuple(a for axes in lead_parts_exp for a in axes)
    if not lead_axes:
        return stacked.at[index].get(out_sharding=out_sharding)
    lead_spec = jax.sharding.PartitionSpec(
        *(axes if axes else None for axes in lead_parts_exp),
        *(None,) * (stacked.ndim - len(index)),
    )
    normalized = jnp.asarray([pos % stacked.shape[dim] for dim, pos in enumerate(index)], dtype=jnp.int32)
    plan = _StageRowPlan(
        raw.mesh, tuple(stacked.shape[:len(index)]), lead_parts_exp, lead_spec,
        out_sharding.spec, lead_axes,
    )
    with typed_mesh(stacked):
        return program(_take_stage_row, static_argnums=(2,))(stacked, normalized, plan)


def explicit_spec(x: jax.Array, trailing: int = 0) -> jax.sharding.NamedSharding | None:
    """Where `x`'s type places it, over its dimensions and `trailing` more
    left whole, when an Explicit axis splits it (`MeshSpec.explicit`); None
    otherwise. An operation JAX cannot place from its operands' types (a
    gather, a scatter, a reshape that splits a split dimension, a repeat)
    takes it as its `out_sharding`; None leaves the operation as it was."""
    sharding = explicit_placement(jax.typeof(x))
    if sharding is None:
        return None
    explicit = set(sharding.mesh.explicit_axes)
    if not spec_axes(sharding.spec) & explicit:
        return None
    padded = spec_partitions(sharding.spec, x.ndim + trailing)
    return jax.sharding.NamedSharding(sharding.mesh, jax.sharding.PartitionSpec(*padded))


def placed_alike(operands: Sequence[jax.Array], whole: Collection[int] = (), *,
                 broadcast: bool = False) -> list[jax.Array]:
    """`operands`, of one shape but along the dimensions `whole` names, each placed at one Explicit placement
    where Explicit axes place them apart, as JAX places an elementwise operation's result from its operands'
    (`lax.broadcasting_sharding_rule`): each dimension split as every operand splitting it splits it, so a
    replicated operand beside a split one is cut to each device's share of it without a collective, and
    whole where they split it apart, or, a dimension of `whole`, where any places it otherwise; a mesh axis
    on the first such dimension alone. Each reshard's transpose places its cotangent back as its operand
    was. An operand on another mesh (an Auto mesh's array beside an Explicit mesh's, whose entries read as
    replicated) is resharded onto the Explicit one at its entries, so the operation meets one mesh. Operands
    no Explicit axis places, placed alike already, or among them one that holds a sum still to take
    (`holds_sum`, which JAX's own rules place), as they are. With `broadcast`, first take the common shape
    only when an Explicit axis splits an operand. Without a split the callers' arithmetic broadcasts at
    their first shared operation (M-JS-310: broadcasting a decay before its exponential cost most of a
    log-linear step)."""
    avals = [jax.typeof(x) for x in operands]
    placed = [explicit_placement(aval) for aval in avals]
    if all(each is None for each in placed) or any(_holds_sum(each) for each in placed):
        return list(operands)
    if broadcast:
        if not any(each is not None and not spec_axes(each.spec).isdisjoint(each.mesh.explicit_axes)
                   for each in placed):
            return list(operands)
        shape = jnp.broadcast_shapes(*(x.shape for x in operands))
        operands = [jnp.broadcast_to(x, shape) for x in operands]
        avals = [jax.typeof(x) for x in operands]
        placed = [explicit_placement(aval) for aval in avals]
    mesh = next(each.mesh for each in placed if each is not None)
    ndim = operands[0].ndim
    entries = [((),) * ndim if each is None
               else tuple(mesh_axes(entry) for entry in spec_partitions(each.spec, ndim))
               for each in placed]
    foreign = [not (own := aval.sharding.mesh).empty and own != mesh for aval in avals]
    if len(set(entries)) == 1 and not any(foreign):
        return list(operands)
    common: list[tuple[str, ...]] = []
    used: set[str] = set()
    for dimension, held in enumerate(zip(*entries, strict=True)):
        splits = {axes for axes in held if axes}
        alike = len(set(held)) == 1 or (dimension not in whole and len(splits) == 1)
        axes = next(iter(splits)) if alike and splits else ()
        common.append(() if used & set(axes) else axes)
        used |= set(common[-1])
    target = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(
        *(None if not axes else axes[0] if len(axes) == 1 else axes for axes in common)))
    shared = tuple(common)
    return [x if entry == shared and not moved else jax.sharding.reshard(x, target)
            for x, entry, moved in zip(operands, entries, foreign, strict=True)]


def concatenated(operands: Sequence[jax.Array], axis: int) -> jax.Array:
    """`operands` joined along `axis` (`jnp.concatenate`), placed alike first (`placed_alike`, `axis` whole
    where they place it apart), which JAX's join of operands placed apart refuses (row 14237: a Banded call's
    batch-split queries beside replicated ones)."""
    return jnp.concatenate(placed_alike(operands, whole=(axis % operands[0].ndim,)), axis=axis)


def holds_sum(x: jax.Array) -> bool:
    """Whether `x`'s Explicit placement carries a sum still to take over a mesh axis (`PartitionSpec`'s
    `reduced` or `unreduced` axes): a value whose spec is no tuple of entries to read (`explicit_spec`),
    which JAX's own rules place."""
    return _holds_sum(explicit_placement(jax.typeof(x)))


def holds_partial(x: jax.Array) -> bool:
    """Whether `x`'s Explicit placement holds partial sums over a mesh axis (`unreduced`), which no operation
    but JAX's own reads; a `reduced` value (a gathered weight's) is whole, only its cotangent partial."""
    placed = explicit_placement(jax.typeof(x))
    return placed is not None and bool(placed.spec.unreduced)


def sums_first[**Arguments, Result](operation: Callable[Arguments, Result]) -> Callable[Arguments, Result]:
    """A public row operation (a norm, a SwiGLU's dispatch, a mixed-source read) of its operands' sums where
    they hold partial ones (`sums_taken`), each typed `reduced` as all of them are alone
    (`reductions_shared`), taken at the boundary every implementation it chooses shares: its kernel's map and
    its XLA program alike, which JAX's nonlinear arithmetic refuses partial sums in and its elementwise
    arithmetic operands of different reductions in (row 17929's review: the XLA program of a norm was handed
    partial sums past its kernel's map; row 18011: reduced rows beside a norm's replicated weight)."""
    return _taken_first(operation, reductions_shared)


def _taken_first[**Arguments, Result](operation: Callable[Arguments, Result], retyped: Callable
                                      ) -> Callable[Arguments, Result]:
    """`operation` of its operands' sums where they hold partial ones (`sums_taken`), then as `retyped`
    retypes their reductions (`reductions_shared`, `reductions_dropped`): its one ingress."""
    @functools.wraps(operation)
    def taken(*args: Arguments.args, **kwargs: Arguments.kwargs) -> Result:
        args, kwargs = retyped(sums_taken((args, kwargs)))
        return operation(*args, **kwargs)

    return taken


def _reduced_as[T](tree: T, reduced: frozenset[str]) -> T:
    """`tree`'s arrays typed `reduced` over other axes than `reduced` retyped to it (each array whole on every
    device along the axes it drops, as its values are), each array as placed otherwise; each operand's
    cotangent summed over the dropped axes as its type says at the retyping (`reshard`'s transpose)."""
    retyped: dict[int, jax.Array] = {}

    def retype(leaf):
        placed = explicit_placement(jax.typeof(leaf)) if isinstance(leaf, jax.Array) else None
        if placed is None or placed.spec.reduced == reduced:
            return leaf
        # One retyping an operand however often the call passes it (a read's partial source's state, its
        # `state` too), so the read still finds them one value; on its own mesh, as a call outside any mesh
        # context places it.
        if id(leaf) not in retyped:
            retyped[id(leaf)] = jax.sharding.reshard(leaf, jax.sharding.NamedSharding(
                placed.mesh, placed.spec.update(reduced=reduced)))
        return retyped[id(leaf)]

    return jax.tree.map(retype, tree)


def reductions_shared[T](tree: T) -> T:
    """`tree`'s arrays each typed `reduced` over the axes all of them are alone (`reduced_by`; `_reduced_as`):
    an elementwise row operation of them runs alike on every route it dispatches to, its kernel's map
    keeping the reduction they share and its XLA program, which refuses operands of different reductions, as
    well. Reduced rows beside a replicated weight (a norm's) are retyped whole, their reduction none they
    share (row 18011); a SwiGLU's gate and up reduced alike keep it."""
    arrays = (leaf for leaf in jax.tree.leaves(tree) if isinstance(leaf, jax.Array))
    return _reduced_as(tree, reduced_by(*arrays))


def reductions_dropped[T](tree: T) -> T:
    """`tree`'s arrays typed `reduced` retyped whole on every device as their values are (`_reduced_as`), so a
    read of them beside replicated weights, tables or queries runs alike on every route it dispatches to:
    XLA's program refuses reduced operands beside replicated ones, and its contractions of reduced operands
    give replicated results, so no route can keep the reduction through them (row 17929's review)."""
    return _reduced_as(tree, frozenset())


def whole_first[**Arguments, Result](read: Callable[Arguments, Result]) -> Callable[Arguments, Result]:
    """A public read of rows (`mixed_sources.mixed_sources`, `adapter_inputs`,
    `attention_residuals.anchored_departure`) of its operands' sums where they hold partial ones
    (`sums_taken`) and whole on every device where typed `reduced` (`reductions_dropped`), the one placement
    its walks' map and XLA's program both read (row 17929's review), taken once at its ingress: a read
    composing another calls its evaluator of whole operands (`mixed_sources.whole_mixed_sources`)."""
    return _taken_first(read, reductions_dropped)


def reduced_by(*arrays) -> frozenset[str]:
    """The mesh axes every one of `arrays` states `reduced` over (its whole value on each device, its
    cotangent summed over them), none where one states none: the reduction a map over them keeps on the
    operands and the outputs it places alike (`norm_swiglu._per_shard`), as XLA's elementwise program keeps
    it, so their cotangents are summed as the types say; the one a row operation's operands are retyped to
    (`reductions_shared`)."""
    sets = [placed.spec.reduced if (placed := explicit_placement(jax.typeof(array))) is not None
            else frozenset() for array in arrays if isinstance(array, jax.Array)]
    return frozenset.intersection(*sets) if sets else frozenset()


def _holds_sum(placed: jax.sharding.NamedSharding | None) -> bool:
    return placed is not None and bool(placed.spec.reduced or placed.spec.unreduced)


def contracted_alike(lhs: jax.Array, rhs: jax.Array, dimension_numbers
                     ) -> tuple[jax.Array, jax.Array, jax.sharding.NamedSharding | None]:
    """`lhs` and `rhs`, and where a product of them over `dimension_numbers` lands
    (`dew.mesh.contracted_placement`): shared contracted splits keep one canonical axis order,
    batch and colliding free Explicit axes align via `placed_once`, and `out_sharding` is returned
    whenever a contracted Explicit axis is summed."""
    from dew.mesh import contracted_placement

    lhs, rhs, placed, _ = contracted_placement(lhs, rhs, dimension_numbers)
    return lhs, rhs, placed


def rows_taken(table: jax.Array, index: jax.Array) -> jax.Array:
    """`table`'s rows at `index` (`jnp.take` on its first axis), composing disjoint Explicit placements
    from `index` on the leading axes and `table`'s trailing axes on the payload dimensions, which JAX's
    gather does not infer."""
    ids = jnp.asarray(index)
    ids_placed = explicit_spec(ids)
    table_placed = explicit_spec(table)
    if ids_placed is None and table_placed is None:
        return jnp.take(table, index, axis=0)
    if ids_placed is not None:
        mesh, lead = ids_placed.mesh, ids_placed.spec.partitions
    else:
        assert table_placed is not None
        mesh, lead = table_placed.mesh, (None,) * ids.ndim
    used = spec_axes(jax.sharding.PartitionSpec(*lead))
    tail = (jax.sharding.PartitionSpec(*(None,) * (table.ndim - 1)) if table_placed is None
            else kept_axes(jax.sharding.PartitionSpec(*table_placed.spec.partitions[1:]),
                           lambda axis: axis not in used))
    placed = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(*lead, *tail))
    return table.at[index].get(out_sharding=placed)


def rows_read(table: jax.Array, index: tuple[jax.Array, ...]) -> jax.Array:
    """`table[index]`, advanced indices into its leading dimensions broadcast together (a row's read of its
    own entries, `index` led by the rows' numbers), placed where an Explicit axis splits the indices as
    their rows are (`rows_spec`), which JAX's gather does not infer beside a replicated row number."""
    ndim = len(jnp.broadcast_shapes(*(jnp.shape(entry) for entry in index))) + table.ndim - len(index)
    placed = next((spec for entry in index if (spec := rows_spec(jnp.asarray(entry), ndim))), None)
    return table[index] if placed is None else table.at[index].get(out_sharding=placed)


def rows_put(target: jax.Array, index: tuple[jax.Array, ...], values, *, mode: str | None = None
             ) -> jax.Array:
    """`target.at[index].set(values, mode=mode)`, each row writing its own entries (`index` led by the rows'
    numbers), its result placed as `target` is where an Explicit axis splits it (`explicit_spec`), which
    JAX's scatter does not infer beside a replicated row number."""
    placed = explicit_spec(target)
    held = target.at[index]
    return held.set(values, mode=mode) if placed is None else held.set(values, mode=mode, out_sharding=placed)


def rows_spec(like: jax.Array, ndim: int) -> jax.sharding.NamedSharding | None:
    """A placement for an array of `ndim` dimensions whose rows are `like`'s:
    the Explicit axis that splits `like`'s first dimension on its first, the
    rest whole; None where no Explicit axis splits `like`."""
    placed = explicit_spec(like)
    if placed is None:
        return None
    rows = jax.sharding.PartitionSpec(placed.spec[0], *(None,) * (ndim - 1))
    return jax.sharding.NamedSharding(placed.mesh, rows)


def placed_on_mesh(array, names: LogicalAxes, *,
                   apart: Collection[str] = ()) -> jax.sharding.PartitionSpec:
    """Place `array`'s leading `len(names)` dimensions by keeping each dimension's typed Explicit axes
    (excluding `apart`) and appending Auto axes from `logical_spec(names, ...)` that are outside `apart`
    and unused on any dimension and divide what the Explicit axes leave of that dimension."""
    ambient = jax.sharding.get_abstract_mesh()
    placed = explicit_placement(jax.typeof(array))
    mesh = placed.mesh.abstract_mesh if not ambient.axis_names and placed is not None else ambient
    lead = len(names)
    kept = () if placed is None else spec_partitions(kept_axes(placed.spec, lambda axis: axis not in apart))
    used = set(apart) | spec_axes(jax.sharding.PartitionSpec(*kept))
    stated = (*kept, *(None,) * lead)[:lead]
    laid = spec_partitions(logical_spec(names, array.shape[:lead], mesh=mesh), lead)[:lead]

    def joined(explicit_entry, logical_entry, size: int):
        explicit, logical = mesh_axes(explicit_entry), mesh_axes(logical_entry)
        room, fits = size // math.prod(mesh.shape[axis] for axis in explicit), []
        for axis in logical:
            if axis in mesh.auto_axes and axis not in used and room % mesh.shape[axis] == 0:
                fits.append(axis)
                used.add(axis)
                room //= mesh.shape[axis]
        axes = ordered_axes(explicit, logical, tuple(fits))
        return None if not axes else axes[0] if len(axes) == 1 else axes

    return jax.sharding.PartitionSpec(*(
        joined(each, logical, size)
        for each, logical, size in zip(stated, laid, array.shape[:lead], strict=True)))


def ordered_axes(explicit: tuple[str, ...], logical: tuple[str, ...], fits: tuple[str, ...]
                 ) -> tuple[str, ...]:
    """A dimension's mesh axes from the Explicit ones its type places it on and the Auto ones its logical
    layout names that fit beside them (`fits`): in the layout's order where it names the Explicit ones in
    theirs, so a placement the layout made keeps its order, else the Explicit ones first. The one order a
    row map's placement (`placed_on_mesh`, `row_maps.whole_rows`) takes (row 17940: a batch rule's
    `('data', 'fsdp')` reversed exchanged every shard of rows already placed so)."""
    if [axis for axis in logical if axis in explicit] == list(explicit):
        return tuple(axis for axis in logical if axis in explicit or axis in fits)
    return (*explicit, *fits)


def rows_on_mesh(array) -> jax.sharding.PartitionSpec:
    """The axes an array of a call's rows lays its leading dimensions on, all but its last and at most two (a
    selection's or scores' `[B, Q, T]` batch and queries, an indexer's query heads' `[B, Q, H, D]`, a `[R,
    T]` row's batch): each dimension's Explicit axes its type places it on and the Auto axes the residual
    stream's logical layout does (`RESIDUAL`, which a QSA layer's scores keep and its attention reads its
    words by) where they divide what the Explicit ones leave of it (two rows on an Explicit fsdp of 2 leave
    an Auto data axis none to split), in the layout's order where the Explicit placement keeps it, else the
    placement's axes first. An active axis neither names (a tensor axis splitting heads) holds a launch over
    the rows whole on each of its shards, as the template takes its words (`on_attention_shards`:
    replicated past their batch). A projection's rows (`projections.rows_split`) and a selection's
    (`sparse_selection`) split alike."""
    lead = min(array.ndim - 1, 2)
    return placed_on_mesh(array, RESIDUAL[:lead])


def whole_spec(like: jax.Array, ndim: int) -> jax.sharding.NamedSharding | None:
    """A whole placement for an array of `ndim` dimensions on `like`'s mesh,
    where an Explicit axis splits `like`: where a contraction over its split
    rows lands its sum, which JAX asks to be told, or where its rows are
    gathered whole; None where no Explicit axis splits `like`."""
    placed = explicit_spec(like)
    if placed is None:
        return None
    return jax.sharding.NamedSharding(placed.mesh, jax.sharding.PartitionSpec(*(None,) * ndim))


def rows_sharding(x: jax.Array, like: jax.Array, *,
                  ndim: int | None = None) -> jax.sharding.NamedSharding | None:
    """A placement for `x` with `like`'s Explicit row axis on its first dimension and its remaining
    dimensions whole (`rows_spec`), preserving any untouched reduction metadata on `x`; None where no
    Explicit axis splits `like`."""
    rank = x.ndim if ndim is None else ndim
    placed = rows_spec(like, rank)
    if placed is None:
        return None
    own = explicit_placement(jax.typeof(x))
    if own is None or not (own.spec.reduced or own.spec.unreduced):
        return placed
    spec = with_partitions(own.spec, spec_partitions(placed.spec, rank))
    return jax.sharding.NamedSharding(placed.mesh, spec)


def rows_like(x: jax.Array, like: jax.Array) -> jax.Array:
    """`x` with its rows placed as `like`'s are, where an Explicit axis splits
    them, preserving any untouched reduction metadata on `x`: a whole `x` is cut
    to each device's rows, without a collective."""
    placed = rows_sharding(x, like)
    return x if placed is None else jax.sharding.reshard(x, placed)


def varying(*operands) -> frozenset[str]:
    """The manual axes (a checked `shard_map`'s) any array among `operands` (trees; None for none; an
    abstract value, its own) varies over: what a value computed from them varies over, as JAX types an
    operation's result. The one owner of that union: a launch's results (`computed_from`), operands made
    to vary alike (`varied_alike`) and the algebra's primitives' result types (`dew.algebra.scaled.varying`)
    read it (rows 10531, 10571)."""
    typed = (leaf if isinstance(leaf, jax_core.ShapedArray) else jax.typeof(leaf)
             for leaf in jax.tree.leaves(operands))
    return frozenset().union(*(each.mat.varying for each in typed))


def varying_like(x: jax.Array, *operands) -> jax.Array:
    """`x` varying over every manual axis any of `operands` varies over (`varying`): a scan's carry seeded
    so keeps its type through steps that read them, as a step's output varies wherever an input does."""
    return _varying_over(x, varying(*operands))


def _varying_over(x: jax.Array, axes: frozenset[str]) -> jax.Array:
    """`x` varying over `axes` too, cast where it misses one of them alone."""
    missing = tuple(sorted(axes - jax.typeof(x).mat.varying))
    return jax.lax.pcast(x, missing, to="varying") if missing else x


def varied_alike(operands: Sequence) -> list:
    """`operands` (None where a call has none, kept) each varying over every manual axis any of them varies
    over (their union read once, `varying`), each cast where it misses an axis alone, as JAX's own operations
    make theirs before they compute: a kernel's or a primitive's computation then reads operands that vary
    alike (a launch's, `norm_swiglu`; the algebra's primitives, `dew.algebra.scaled`; a chunked delta rule's
    contraction, `dew.algebra.scan`), where a quotient of a replicated value by each device's own was refused
    as it lowered (row 12152)."""
    axes = varying(*operands)
    return [None if operand is None else _varying_over(operand, axes) for operand in operands]


def excess_axes(value: jax.Array, of: jax.Array | ShapedArray) -> tuple[str, ...]:
    """The manual axes `value` varies over that `of` does not (a checked `shard_map`'s), sorted: the axes a
    partial computed per device from operands that vary over them sums over to be typed as `of`, an array or
    its type (`varying`'s reading: a recorded input's, `generation.linear_map`'s moving operand)."""
    return tuple(sorted(varying(value) - varying(of)))


def broadcast_axes(shape: tuple[int, ...], broadcast: tuple[int, ...]) -> tuple[int, ...]:
    """The axes of `broadcast` (a shape) that a broadcast of `shape` to it added or widened: its leading
    axes past `shape`'s rank, and each axis of size one in `shape` that `broadcast` makes wider. A
    broadcast's transpose sums its cotangent over them (`unbroadcast`; train 1450's review)."""
    lead = len(broadcast) - len(shape)
    return (*range(lead), *(lead + axis for axis, size in enumerate(shape)
                            if size == 1 and broadcast[lead + axis] != 1))


def unbroadcast(cotangent, shape: tuple[int, ...]):
    """`cotangent`, of the shape an operand of `shape` was broadcast to, summed back to `shape`, as JAX pulls
    a broadcast back: over `broadcast_axes` at once, in the cotangent's dtype (one `reduce_sum`, as JAX's own
    broadcast transpose: one rounding of each sum), then reshaped to `shape`. Summed from the cotangent
    itself, so the sum keeps its type (an Explicit placement, a manual axis's variation; train 1437's review:
    a broadcast's pullback traced from plain zeros refused a split cotangent). The one broadcast transpose:
    `summed_like` widens and places around it, a division's transpose takes its numerator's by it (train
    1461's review)."""
    axes = broadcast_axes(tuple(shape), cotangent.shape)
    summed = jax.lax.reduce_sum(cotangent, axes) if axes else cotangent
    return summed.reshape(shape)


def summed_to(cotangent, operand):
    """`cotangent` summed over each manual axis it varies over that `operand` does not (`excess_axes`),
    typed as `operand` varies: a kernel's result varies over every axis an operand varies over
    (`dew.nn.kernels.launches._typed`, row 9808), so its gradient of an operand every device holds the same
    of is each device's partial, which sums to the operand's, as JAX's own transposes give a replicated
    operand's (row 10526: a GEMM template's kernel gradient for a replicated matrix reached `ad.ct_check`
    varying over the map's axis). `operand` an array or its type (`excess_axes`). `cotangent` as it is (None
    included) where no axis is in excess, outside a checked map among them."""
    if cotangent is None or operand is None:
        return cotangent
    axes = excess_axes(cotangent, operand)
    return jax.lax.psum(cotangent, axes) if axes else cotangent


def summed_like(cotangent, like):
    """`cotangent` as the cotangent of `like`: summed over the axes `like` broadcast across (its missing
    leading axes, and each of size one where `cotangent`'s is not) in the cotangent's dtype promoted with
    `like`'s and fp32, never narrowed, so every sum is taken wide; over each manual mesh axis it varies over
    that `like` does not (`summed_to`: a replicated operand's cotangent each shard's partial of a split one's,
    which JAX's accumulator refuses unsummed); and placed as `like` is where an Explicit axis places it, as
    `templates.gemm.factored` places its rows' (a replicated value's cotangent left split as a split
    exponent's was; train 1398's review). One transpose's reduction for every declared rule that broadcasts
    an operand (`dew.algebra.scan`'s, `dew.nn.kernels.recurrence_inner`'s; train 1430's review)."""
    summing = jnp.promote_types(jnp.promote_types(cotangent.dtype, like.dtype), jnp.float32)
    return placed_like(summed_to(unbroadcast(cotangent.astype(summing), like.shape), like), like)


def placed_like(value, like):
    """`value` placed as `like`, a value or its type (`jax.typeof`'s, a saved one among them), is where an
    Explicit axis places it (`explicit_placement`), as it is elsewhere: the one restoring of an operand's
    placement on a value made for it, a cotangent summed to its operand's type (`summed_like`, a tabled step's
    spread scaled back, `dew.sampling.solvers.common`, an aligned sum's factor's, `dew.nn.aligned`), a
    direction typed as its probabilities (`dew.nn.categorical`) and a tangent broadcast to its primal's shape
    (`dew.algebra.scan`)."""
    placed = explicit_placement(like if isinstance(like, ShapedArray) else jax.typeof(like))
    return value if placed is None else jax.sharding.reshard(value, placed)


def checked() -> bool:
    """Whether a value traced here is typed by the manual axes it varies over: inside a `shard_map` that
    checks them (`check_vma`)."""
    return jax_config._check_vma.value and bool(jax.sharding.get_abstract_mesh().manual_axes)


def computed_from(struct: jax.ShapeDtypeStruct, *operands) -> jax.ShapeDtypeStruct:
    """`struct` typed as a value each device computes from its own `operands` is where values are typed
    by their manual axes (`checked`): varying over every one any of them varies over (`varying`); `struct`
    itself elsewhere. A launch's results (row 9808: a kernel's result typed the same on every device, beside
    a bias each device reads its own of), its typing the launch's alone (row 10527)."""
    if not checked():
        return struct
    return jax.ShapeDtypeStruct(struct.shape, struct.dtype, sharding=jax_core.get_cur_mesh_sharding(),
                                manual_axis_type=jax.sharding.ManualAxisType(varying=varying(*operands)))


def vmapped_axes() -> frozenset[str]:
    """The mesh axes an enclosing `vmap` maps its lanes over (`spmd_axis_name`: a pipeline stage's, whose
    body runs under the stage's vmap): a `shard_map` inside it reads each device's own lane, its batching
    laying the mapped dimension on them, and a constraint or a placement there leaves them to the vmap."""
    return frozenset(jax_core.get_axis_env().spmd_axis_names)


def automatic_axes() -> tuple[str, ...]:
    """The axes of the context's mesh larger than one device that neither a
    `shard_map` nor an enclosing Explicit `vmap` holds: those over which XLA's
    partitioner, not a kernel, would split an operand (row 19016)."""
    mesh = jax.sharding.get_abstract_mesh()
    newly = _newly_manual_axes(mesh)
    return tuple(name for name in mesh.axis_names if mesh.shape[name] > 1 and name in newly)


def launched_whole(*operands) -> bool:
    """Whether a kernel launched on `operands` (arrays or pytrees of them) reads each whole on every device
    that runs it, as a launch with no partitioning rule does: no mesh axis the context leaves automatic
    splits them (`automatic_axes`), and no operand is split across devices by its own type (an
    Explicit axis of more than one device, `explicit_spec`; a traced one's Auto axes of more than
    one device, which its type leaves out of its spec) or, a concrete array, by its sharding.
    A launch on operands placed so would have XLA gather each whole to every device: a resident window's
    planes, split by their columns across processes (`quantization._resident_window`), lost their
    residency on its Mosaic route, or were refused where no process holds them whole (row 13724); XLA's
    own product partitions them."""
    if automatic_axes():
        return False
    for operand in jax.tree.leaves(operands):
        placed = explicit_spec(operand)
        if placed is not None and not placed.is_fully_replicated:
            return False
        if isinstance(operand, Tracer):
            # A jitted argument placed over Auto axes outside the mesh's context: its type keeps the mesh and
            # leaves the Auto axes out of its spec, so any of more than one device may split it.
            mesh = jax.typeof(operand).sharding.mesh
            if any(mesh.shape[name] > 1 for name in mesh.auto_axes):
                return False
        elif isinstance(operand, jax.Array) and not operand.sharding.is_fully_replicated:
            return False
    return True


def per_shard(kernel: str) -> None:
    """Raise unless the kernel named `kernel` launches per shard: every
    axis of the context's mesh larger than one device manual (`manual_map`,
    a `shard_map`), so each device's launch reads its own operands. Under an
    automatic axis XLA's partitioner splits the operands around a call that
    reads them whole, and every device runs the whole batch (row 1923; the
    gated delta net's template, 1897). The kernels' launch points call it as
    they trace (`templates.mosaic.Family.kernel`, the TPU and Triton GEMM
    launches); a selector refuses such a call first (its `whole`, no
    `automatic_axes`)."""
    if axes := automatic_axes():
        raise ValueError(f"{kernel} launches with the mesh's {', '.join(axes)} automatic: a kernel reads its "
                         f"operands whole, so it launches only where every axis larger than one device is "
                         f"manual (`manual_map`), each device on its own rows")


def parameter_path(path) -> Suffix:
    """The trailing run of dict keys plus any final dataclass field of a packed weight.
    Earlier attributes belong to containers, such as an optimizer's moment tree."""
    def named(entry) -> bool:
        return isinstance(entry, jax.tree_util.DictKey) and isinstance(entry.key, str)

    field = ()
    if len(path) > 1 and isinstance(path[-1], jax.tree_util.GetAttrKey) and named(path[-2]):
        field, path = (path[-1].name,), path[:-1]
    names = []
    for entry in reversed(path):
        if not named(entry):
            break
        names.append(entry.key)
    return (*reversed(names), *field)


_BOXED: contextvars.ContextVar[Mapping[Suffix, LogicalAxes]] = contextvars.ContextVar(
    "boxed", default=types.MappingProxyType({}))
"""The axes a run's modules box their parameters in where they make them (`boxed_axes` of the objective's
draw, `Objective.parameter_axes`), which `declared_axes` reads while `boxed` holds them."""
_DISPATCHED: contextvars.ContextVar[Mapping[Suffix, str]] = contextvars.ContextVar(
    "dispatched", default=types.MappingProxyType({}))
"""The dispatch each expert bank's mixture states where it makes it (`boxed_dispatches` of the objective's
draw, `Objective.boxes`), which `declared_dispatch` reads while `boxed` holds them."""


class ExpertBox(nn.LogicallyPartitioned):
    """The box an expert bank is drawn in (`declared` with a `dispatch`): its logical axes, as any
    parameter's, and the dispatch its mixture states (`expert_routes.EXPERT_DISPATCHES`), which decides with
    the bank's placement whether a step exchanges its experts' rows or gathers the bank whole
    (`expert_routes.exchange_axes`), so a run's memory and its placement read the decision the dispatch
    takes (row 19577). Unboxed
    as every box is (`dew.batch.unboxed`, `nn.unbox`): its value alone."""

    dispatch: str = struct.field(default="auto", pytree_node=False)


def declared(init: Initializer, axes: LogicalAxes | None, dispatch: str | None = None) -> Initializer:
    """`init` drawing a parameter whose module declares its logical `axes` where it makes it
    (`nn.with_logical_partitioning`: the axes travel with the parameter, as Flax's partitioning reads
    them), an expert bank's in an `ExpertBox` naming its mixture's `dispatch`, or `init` itself for `axes`
    None, a parameter its module names no axes of. A module's `param` hands back the array a box holds, so
    its draw reads as any initializer's."""
    if axes is None:
        return init
    if dispatch is None:
        return nn.with_logical_partitioning(init, axes)

    @functools.wraps(init)
    def drawn(*args, **kwargs) -> ExpertBox:
        return ExpertBox(init(*args, **kwargs), axes, dispatch=dispatch)

    return drawn


def boxed_axes(tree) -> dict[Suffix, LogicalAxes]:
    """The axes each parameter carries in the box its module drew it in (`nn.with_logical_partitioning`),
    by its full path, collection first: where a run's table is read off its objective's draw
    (`Objective.parameter_axes`) and a tree given to `Layout` names its own; `nn.unbox` drops them."""
    boxes = jax.tree_util.tree_leaves_with_path(tree, is_leaf=lambda leaf: isinstance(leaf, nn.Partitioned))
    return {parameter_path(path): tuple(box.names) for path, box in boxes if isinstance(box, nn.Partitioned)}


def boxed_dispatches(tree) -> dict[Suffix, str]:
    """The dispatch each expert bank's box names (`ExpertBox`), by its full path, collection first: the
    table `boxed_axes` reads beside, off the same draw."""
    boxes = jax.tree_util.tree_leaves_with_path(tree, is_leaf=lambda leaf: isinstance(leaf, nn.Partitioned))
    return {parameter_path(path): box.dispatch for path, box in boxes if isinstance(box, ExpertBox)}


def abstract[TreeT](fn: Callable[..., TreeT], *args) -> TreeT:
    """`fn(*args)` traced for shapes alone (`jax.eval_shape`), Flax's logical axis rules unbound: a draw
    read for its shapes and its boxes' names places nothing, so it asks no mesh for the axes its names
    map to (Flax's `param` constrains a box it draws under rules a trainer binds, and a mesh without
    those axes refuses it). A tree `args` holds is traced as the arrays it stands for: a caller passes a
    draw holding shapes (`Objective.initializer`'s held variables, `jax.ShapeDtypeStruct`s of a resumed
    run's base) among `args`, never closed over in `fn`, where it was handed to the draw as the structs
    themselves, which have no array's methods (a head's start reading the base's vocabulary table took
    `.T` of one; `Objective.drawn_shapes`)."""
    with bound_rules(None):
        return jax.eval_shape(fn, *args)


def abstract_draw[TreeT](init: Callable[..., TreeT], *args) -> TreeT:
    """Trace `init(key, *args)` with an abstract key and no placement rules. Reuse a recorded draw
    (`OuterProgram.shapes`) across processes. A closure over arrays or an objective's own draw has no
    such record. Pass a tree of weights among `args`."""
    from dew.nn.kernels.options import owned_program

    with bound_rules(None):
        key = jax.eval_shape(lambda: jax.random.key(0))
        return owned_program(init, restarted=True).shapes(key, *args)


def drawn_axes(init: Callable[..., Mapping], *inputs) -> dict[Suffix, LogicalAxes]:
    """The axes `init` (a module's, an objective's, a head's over its backbone) draws each parameter in,
    read off its draw traced for shapes alone (`jax.eval_shape`, no array made) from a key and `inputs`:
    the one table a plain tree of it is placed and stepped by, whether a run's objective holds it
    (`Objective.parameter_axes`), a load places by it (`dew.interop.Pretrained`) or a tower carries its
    own (`dew.interop.components.bind_component`)."""
    return boxed_axes(abstract_draw(init, *inputs))


def ruled_boxes(table: Mapping[Suffix, LogicalAxes], rules: LogicalAxisRules) -> dict[Suffix, LogicalAxes]:
    """`table`'s boxes placement reads under `rules`: those that name an axis the rules place, and those
    that name none at all, a parameter its module keeps whole on every device. A box whose names the
    rules never mention keeps the shape heuristic, as an undeclared parameter does, where its names alone
    would leave it whole: a Flax model boxing with its own names (MaxText's 'activation_*', 'kv'). Only
    placement filters: what a parameter's axes are (an optimizer's matrix, a diagnostic) reads the whole
    table."""
    named = {name for name, _ in rules}
    return {path: names for path, names in table.items()
            if named.intersection(names) or all(name is None for name in names)}


STATED: frozenset[contextvars.ContextVar] = frozenset({_SCHEDULE, LINKS, _BOXED, _STAGE_SITES})
"""The context variables a step's entry sets anew, stated by what a trace reads of them (`trace_context`, the
declared axes' table frozen, `current_boxes`, and the stage-local sites, `stage_sites`)."""


def current_boxes() -> Mapping[Suffix, LogicalAxes]:
    """The boxed axes `declared_axes` reads now, whole: a table a run builds the next from (`boxed`, which
    holds a trace binding one on this one, `_bound_under`), which a trace reads a parameter's entry of through
    `boxed_at` alone."""
    return _BOXED.get()


@_facts.traced_fact
def boxed_at(key: Suffix) -> LogicalAxes | None:
    """The axes the run's table boxes the parameter at `key` in (`boxed`), None where it boxes none: the one
    read of the table a trace makes, a fact its held traces read again where taken (`dew._facts.traced_fact`),
    so a marked span traced under one model's table holds under another's that boxes the parameters it reads
    alike (a 4-layer decoder's step under a 2-layer one's; their tables, whole, two keys)."""
    return _BOXED.get().get(key)


@_facts.traced_fact
def _bound_under() -> Mapping[Suffix, LogicalAxes]:
    """The table a block binds its own under (`boxed`), whole: a fact a trace binding one reads, which it may
    make from this one (`current_boxes`, entry by entry or by rules), so it holds where this one is alike."""
    return _BOXED.get()


@contextlib.contextmanager
def boxed(table: Mapping[Suffix, LogicalAxes], dispatches: Mapping[Suffix, str] | None = None
          ) -> Iterator[None]:
    """Read `table`'s boxed axes ahead of the suffix table while the block runs, and the expert banks'
    `dispatches` (`declared_dispatch`) where given, else those bound already. The facts read within reach
    every enclosing recording but the block's own answers, each read of the table it binds (`boxed_at`'s and
    a block's within, `_bound_under`'s), which its table gives, not the context around it: recorded, a trace
    reading a parameter's axes under its caller's table and again within its own block kept the block's
    answer alone, and held where the caller's table boxed the parameter as the block did
    (`dew.nn.kernels.generation.chosen`'s, alike). The table it is bound under is read whole, here
    (`_bound_under`)."""
    _bound_under()
    with (_facts.answering(boxed_at, _bound_under), _records.scoped(_BOXED, dict(table)),
          _records.scoped(_DISPATCHED, _DISPATCHED.get() if dispatches is None else dict(dispatches))):
        yield


def current_dispatches() -> Mapping[Suffix, str]:
    """The expert banks' dispatches `declared_dispatch` reads now, whole (`boxed`)."""
    return _DISPATCHED.get()


ADAPTER_RANK = "adapter_rank"
"""The logical axis of a low-rank adapter's rank (`LOW_RANK_FACTORS`), which no rule places."""

LOW_RANK_FACTORS = ("lora_A", "lora_B")
"""The low-rank factors an adapted module holds beside its kernel (`dew.lora`): `lora_A` of shape
`[in..., r]` and `lora_B` of `[r, out...]`, an expert bank's each expert's (`[experts, in, r]` and
`[experts, r, out]`), which it declares with the kernel's axes on each one's side of the rank
(`factor_axes`)."""


def factor_axes(kernel: LogicalAxes, factor: str, ndim: int, *, batch: int = 0) -> LogicalAxes | None:
    """The axes of a layer's low-rank `factor` (`LOW_RANK_FACTORS`) of `ndim` dimensions, under a
    kernel declared `kernel` whose leading `batch` axes each factor holds too (an expert bank's experts):
    `lora_A`'s are those and the kernel's input axes after them, then `ADAPTER_RANK`; `lora_B`'s those,
    `ADAPTER_RANK`, then the kernel's trailing output axes; none under a kernel its module names no axes
    of (`kernel` empty). Read off the factor alone, so a tree holding one factor without the other (an
    optimizer's masked partition, a parameter group) declares it as the whole adapter does."""
    sides = ndim - 1 - batch
    if not kernel:
        return None
    if not 0 < sides < len(kernel) - batch:
        raise ValueError(f"a {factor} of {ndim} dimensions does not split a kernel declared {kernel}")
    if factor == "lora_A":
        return (*kernel[:batch + sides], ADAPTER_RANK)
    return (*kernel[:batch], ADAPTER_RANK, *kernel[len(kernel) - sides:])


def looked_up(path, ndim: int) -> bool:
    """Lookups name vocabulary rows before their feature dimension. Read the original declaration:
    a packed linear can transpose its output columns onto the first axis of its physical planes."""
    keys = tuple(jax.tree_util.DictKey(entry) if isinstance(entry, str) else entry for entry in path)
    stored = stored_path(keys)
    if keys and isinstance(keys[-1], jax.tree_util.GetAttrKey) and len(stored) > 1:
        from dew.nn.dense import dense_entry

        axes = dense_entry(boxed_at, parameter_path(stored)[:-1]) or ()
    else:
        axes = declared_axes(stored, ndim) or ()
    return next((axis for axis in axes[:-1] if axis is not None), None) == "vocab"


def declared_axes(path, ndim: int) -> LogicalAxes | None:
    """The axes of the parameter at `path`, or None for one its module names no axes of: those it was
    boxed in where it was made, from the run's table (`boxed`), matched by its whole path, a variables leaf
    by its own and a leaf of a tree that mirrors the params collection (an optimizer moment, a gradient)
    under `params`. A stage-local run's leaf (`stacked_layers`) has its first layer's axes, after a
    dimension it names none of for each it stacks the layers over. A leaf of fewer dimensions than its
    parameter (a factored moment) takes the trailing names.
    """
    names = parameter_path(path)
    stacked, keys = _declared_keys(path)
    axes = next((declared for key in keys if (declared := boxed_at(key)) is not None), None)
    if axes is None:
        return None
    if ndim - stacked > len(axes):
        raise ValueError(f"{'/'.join(names)} has the axes {axes}, which cannot name its {ndim} dimensions")
    return (*(None,) * stacked, *axes[len(axes) - (ndim - stacked):])


def _declared_keys(path) -> tuple[int, list[Suffix]]:
    """The keys a declaration of the parameter at `path` is held under in a run's tables (`declared_axes`,
    `declared_dispatch`), in the order they are read, and the dimensions a stage-local run's leaf stacks its
    layers over before the parameter's own (`stacked_layers`): its whole path, a leaf of a tree that mirrors
    the params collection under `params`, and a frozen parameter (`dew.batch.freeze`) as the parameter its
    module made."""
    from dew.nn.dense import collection_index

    names = parameter_path(path)
    layers = stacked_layers(path)
    stacked, keys = (0, (names,)) if layers is None else (layers[1], (parameter_path(layers[0][0]), names))
    candidates = []
    for key in keys:
        # A module named "frozen" is part of an optimizer's mirror.
        # Try the full parameter name before substituting a collection.
        candidates.extend((key, ("params", *key)))
        at = collection_index(key)
        if at is not None and key[at] in ("params", FROZEN):
            other = "params" if key[at] == FROZEN else FROZEN
            candidates.append((*key[:at], other, *key[at + 1:]))
    return stacked, candidates


def declared_dispatch(path) -> str:
    """The dispatch the mixture of the expert bank at `path` states (`ExpertBox`), read from the run's table
    (`boxed`) as its axes are (`declared_axes`): 'auto', the mixtures' default, for a bank no box names
    one of (a held tree's, drawn by no module of the run)."""
    table = _DISPATCHED.get()
    return next((table[key] for key in _declared_keys(path)[1] if key in table), "auto")


# Where a module's parameters are stored, which no kernel's body reads: outside a kernel's price and launch.
_STORED_AT: contextvars.ContextVar[Suffix] = _cache.outside_launch(
    contextvars.ContextVar("stored_at", default=()))
_SCANNED_RUNS: contextvars.ContextVar[tuple[tuple[Suffix, int], ...]] = _cache.read_as_fact(
    _cache.outside_launch(contextvars.ContextVar("scanned_runs", default=())))
"""The decoder's scanned runs the trace is inside (`scanned_run`), read only as facts (`within_scanned_run`,
`stored_names`): a span that asks neither keys alike in every run, where each run's name keyed it apart."""


@contextlib.contextmanager
def stored_at(*names: str) -> Iterator[None]:
    """Within the block, a module applied apart from the tree it is stored in (a decision model's backbone
    over its `backbone` subtree) is stored at `names` under its collections, past where an enclosing
    block's is: where a parameter it reads by its own scope's path is stored (`stored_path`)."""
    with _records.scoped(_STORED_AT, (*_STORED_AT.get(), *names)):
        yield


@contextlib.contextmanager
def scanned_run(path: Suffix, first: int) -> Iterator[None]:
    """Within the block, the module at scope `path` is a decoder's scanned run (`dew.nn.backbones.
    decoder_stack`) whose iterations each run the layers of one repeat of its period, its first repeat
    the stored layers from `first`: a parameter read under it is stored at that layer
    (`stored_path`). Bound by the decoder where it creates the run's scope, so no other module's name is
    read as one. Its own answers of the run's facts (`within_scanned_run`, `stored_names`) are kept from the
    recordings around it (`_facts.answering`): a trace held around the run (a server's step) reads the run
    the block sets itself, never its caller's, so it is taken again under its caller's own, where recorded it
    was traced again at every call."""
    runs = (*_SCANNED_RUNS.get(), ((*_STORED_AT.get(), *path), first))
    with _facts.answering(within_scanned_run, stored_names), _records.scoped(_SCANNED_RUNS, runs):
        yield


@_facts.traced_fact
def within_scanned_run() -> bool:
    """Whether the trace is inside a decoder's scanned run's body (`scanned_run`): its layers' values are a
    scan's, carried or saved per iteration."""
    return bool(_SCANNED_RUNS.get())


def stored_path(path) -> tuple:
    """The stored path of the parameter a module reads by its own scope's `path` (`('params', *scope,
    'kernel')`), as a tree's path (`DictKey`s): under the location the module applied apart is stored at
    (`stored_at`), and inside a decoder's scanned run (`scanned_run`) where the store holds it: in the run's
    bank, under the run's own name, where the store holds one, else at the stored layer its iteration's
    position in the run's period names (the run's like layers declare their axes alike); any other path is
    its own. Read only where a per-shard map takes its weight (`dew.nn.kernels.projections.
    shard_placement`), whose declared axes are then read at that one stored path, a missing declaration
    missing: a stored leaf's own placement reads its own path (`declared_axes`), and no parameter takes
    another's declaration. Read at the module's own scope, the map asked for each weight on its widest
    dimension and the partitioner resharded it, a scanned run's whole bank on each iteration."""
    return tuple(jax.tree_util.DictKey(name) for name in stored_names(parameter_path(path), _STORED_AT.get()))


@_facts.traced_fact
def stored_names(names: Suffix, at: Suffix) -> Suffix:
    """`stored_path` by names: the stored path of the parameter at `names` (`parameter_path`'s, its
    collection first) of a module applied apart at `at` (`stored_at`, which a trace may set itself: the
    question's own, so a trace held around it holds where its caller takes it), read as a fact of the scanned
    runs in context, its question and answer names alone, which a held program's record states for a restart
    to ask again (`dew.nn.kernels.restarts.facts_told`)."""
    from dew.nn.backbones.layer_names import LAYERS, group_layers

    tail = (*at, *names[1:])
    for run, first in _SCANNED_RUNS.get():
        if tail[:len(run)] != run or len(tail) == len(run) or boxed_at((names[0], *tail)) is not None:
            # A run whose bank the store holds (its leaves declared under the run's own name) is read there.
            continue
        rest = tail[len(run):]
        # A periodic body's scope includes its position even when it repeats a single layer. A flat
        # scan has the same stride but its projections live directly under the run.
        if (position := group_layers(rest[0])) is not None:
            first, rest = first + position.start, rest[1:]
        tail = (*run[:-1], f"{LAYERS}{first}", *rest)
        break
    return (names[0], *tail)


def with_stacked_axes(tree, count: int):
    """`tree`, its leaves stacked on `count` new leading axes, with a parameter its module boxed with its axes
    (`nn.with_logical_partitioning`) keeping its box, which names the new axes none (`meta.add_axis`), as a
    scan stacking it does (`metadata_params`)."""
    for _ in range(count):
        tree = meta.add_axis(tree, 0, {nn.PARTITION_NAME: None})
    return tree


def with_unstacked_axes(tree, count: int):
    """`tree`, its leaves a row of a stacked run's with `count` leading axes taken off, its boxes keeping the
    names of the axes the row keeps (`meta.remove_axis`), `with_stacked_axes`' inverse."""
    for _ in range(count):
        tree = meta.remove_axis(tree, 0, {nn.PARTITION_NAME: None})
    return tree


def pack_axes(axes: tuple[str, ...]) -> str | tuple[str, ...] | None:
    """Compact an Explicit axis tuple into a `PartitionSpec` entry (`None`, `'axis'`, or `('a', 'b')`)."""
    return None if not axes else (axes[0] if len(axes) == 1 else axes)


def aligned_leading(
    s_parts: tuple, c_parts: tuple, lead: int, explicit: set[str],
) -> tuple[tuple, tuple]:
    """Compute a valid shared Explicit placement for `lead` leading dimensions of two operands, reserving
    trailing `s_parts[lead:]` axes and tracking used mesh axes across the entire spec so no mesh axis is ever
    assigned twice (rows 17804, 18806)."""
    used: set[str] = {a for part in s_parts[lead:] for a in mesh_axes(part)}
    s_lead_axes = [mesh_axes(s_parts[i]) for i in range(lead)]
    s_reserved = used | {a for axes in s_lead_axes for a in axes}
    aligned_list: list[str | tuple[str, ...] | None] = []
    for i in range(lead):
        if any(a in explicit for a in s_lead_axes[i]):
            picked = tuple(a for a in s_lead_axes[i] if a not in used)
        else:
            c_exp = tuple(a for a in mesh_axes(c_parts[i])
                          if a in explicit and a not in s_reserved and a not in used)
            picked = c_exp if c_exp else tuple(a for a in s_lead_axes[i] if a not in used)
        used.update(picked)
        aligned_list.append(pack_axes(picked))
    aligned = tuple(aligned_list)
    reserved_tail = ({a for part in aligned for a in mesh_axes(part)}
                     | {a for part in s_parts[lead:] for a in mesh_axes(part)})
    c_tail = tuple(pack_axes(tuple(a for a in mesh_axes(p) if a not in reserved_tail))
                   for p in c_parts[lead:])
    return aligned, c_tail


def coplace_leading(states: jax.Array, chosen: jax.Array, explicit: set[str],
                    lead: int | None = None) -> tuple[jax.Array, jax.Array]:
    """Align `states` and `chosen` on their `lead` shared leading dimensions (default `states.ndim - 1`)
    without assigning any mesh axis twice so `shard_map` sees matching local shapes even when one operand
    was replicated or split on another Explicit axis."""
    s_placed = explicit_placement(jax.typeof(states))
    c_placed = explicit_placement(jax.typeof(chosen))
    placed = s_placed or c_placed
    if placed is None:
        return states, chosen
    shared = states.ndim - 1 if lead is None else lead
    s_parts = (None,) * states.ndim if s_placed is None else spec_partitions(s_placed.spec, states.ndim)
    c_parts = (None,) * chosen.ndim if c_placed is None else spec_partitions(c_placed.spec, chosen.ndim)
    aligned, c_tail = aligned_leading(s_parts, c_parts, shared, explicit)
    if s_parts[:shared] != aligned:
        new_s = (with_partitions(s_placed.spec, (*aligned, *s_parts[shared:]))
                 if s_placed is not None else jax.sharding.PartitionSpec(*aligned, *s_parts[shared:]))
        states = jax.sharding.reshard(states, jax.sharding.NamedSharding(placed.mesh, new_s))
    if c_parts != (*aligned, *c_tail):
        new_c = (with_partitions(c_placed.spec, (*aligned, *c_tail))
                 if c_placed is not None else jax.sharding.PartitionSpec(*aligned, *c_tail))
        chosen = jax.sharding.reshard(chosen, jax.sharding.NamedSharding(placed.mesh, new_c))
    return states, chosen


__all__ = ["ADAPTER_RANK", "RESIDUAL", "Link", "Schedule", "layers_of"]
