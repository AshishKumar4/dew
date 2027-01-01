"""A looped decoder's block read gathered once for a training step's passes (`Loop.gathered`, or a plan's
choice, `planned_gathering`): the layers the passes run (`gathered_span`, the coda's too where a pass exits
inside them), whether the step's FSDP holds them apart to gather (`gatherable`), each matrix's copy handed
whole to every shard (`handed_copy`, `handed_copies`), the reads that sum its gradient across the passes
(`summed_reads`) and the dtypes they read it in (`read_dtypes`), the streams' axes (`stream_axes`,
`gathered_axes`), a deferred query's weights (`query_weights`), and the passes run over the placed copy
(`_placed_passes`). `dew.nn.backbones.looping` runs the passes."""

from __future__ import annotations

import collections
import contextlib
import functools
import math
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn
from flax.core import lift, meta
from flax.linen.transforms import lift_direct_transform
from flax.traverse_util import flatten_dict, unflatten_dict

from dew import _cache
from dew.batch import FROZEN, merge, part, thaw, unboxed
from dew.mesh import (
    FSDP_AXIS,
    STATE_AXES,
    LogicalAxisRules,
    axis_rules,
    kept_axes,
    logical_spec,
    mesh_axes,
    spec_axes,
    spec_partitions,
)

from .. import programs
from ..cross_pass import MERGE_PREFIX
from ..moe import pass_weighed
from ..pass_rules import read_scope, residual_reads
from ..protocols import COPIES, GATHERED_COPY, Looped, LoopGathering
from ..sharding import (
    REPLICAS,
    RESIDUAL,
    _all_gathered,
    also_boxed,
    auto_part,
    automatic_axes,
    boxed_axes,
    boxed_dispatches,
    constrained,
    device_copies,
    explicit_over,
    explicit_placement,
    gathered_over_many,
    handed_aligned_spec,
    handed_over_many,
    handed_spec,
    manual_map,
    parameter_path,
    placed_layout,
    reordered_placement,
    stacked_axes,
    stored_at,
    stored_on,
    stored_path,
    typed_on,
)
from .decoder_block import forward_module_key
from .decoder_stack import Loop, banked_collections
from .layer_names import group_layers


@contextlib.contextmanager
def planned_gathering(gathered: bool = True) -> Iterator[None]:
    """Trace the step inside with every looped decoder's block read gathered once as its loop's own `gathered`
    reads it (`loop_gathers`), or not: a plan's choice (`dew.training.planning.Rung.loop_gathered`), keyed on
    as `dew._cache.LOOP_GATHERED` is, so a program traced one way is never run the other."""
    with _cache.LOOP_GATHERED(new_value=gathered):
        yield


def loop_gathers(loop: Loop, planned: bool | None = None) -> bool:
    """Whether a training step's passes of `loop` read its block gathered: as the loop states
    (`Loop.gathered`), or as the step's plan chose (`planned_gathering`)."""
    if loop.gathered == "sharded":
        return False
    return loop.gathered is True or (bool(_cache.LOOP_GATHERED.value) if planned is None else planned)


def first_exit_apart(loop: Loop) -> bool:
    """Whether a call keeping no cache runs `loop`'s first pass's exit once after its passes
    (`looping._first_exit`): the one earlier exit it scores (`Loop.exits` of `(0,)`), read off the state the
    first pass left. Its coda
    then rides neither the later passes, one run alike in their exits (`loop_window.cut_window`), nor their
    gathered region (`gathered_span`). One block's loop."""
    return loop.exits == (0,) and loop.blocks is None and loop.steps > 1


def _exits_inside(loop: Loop) -> bool:
    """Whether a pass before the last exits inside the passes (`Loop.exiting`, but `first_exit_apart`)."""
    return loop.exiting and not first_exit_apart(loop)


def gathered_span(loop: Loop, num_layers: int) -> tuple[int, int]:
    """The layers `[first, end)` a gathered loop's passes run over a stack of `num_layers` (`Loop.span`):
    its block's, and the coda's where a pass exits through it inside the passes (`_exits_inside`)."""
    first, end = loop.span(num_layers)
    return first, num_layers if _exits_inside(loop) else end


def gathered_passes(model, variables: Mapping[str, Mapping], mesh, *,
                    planned: bool | None = None) -> tuple[int, int] | None:
    """The same span serves a training window, the walk and its deferred queries."""
    if not isinstance(model, LoopGathering) or not isinstance(model, Looped):
        return None
    loop = model.loop
    if loop is None or loop.blocks is not None or not loop_gathers(loop, planned):
        return None
    span = model.gathered_span()
    return span if gatherable(variables, span, mesh.shape.get(FSDP_AXIS, 1)) else None


def gathered_reads(loop: Loop, span: tuple[int, int], path: tuple[str, ...]) -> bool:
    """The planner and all passes use the same layer span. Exits inside the passes (`_exits_inside`) also
    need the coda and decoder-level parameters. Other passes need only their own
    reads, norms and gates outside the named layers."""
    runs = group_layers(path[0]) if path else None
    if runs is not None:
        return span[0] <= runs.start and runs.stop <= span[1]
    own = path[0] if path else ""
    if _read_leaf(loop, own):
        return True
    return _exits_inside(loop) or (loop.implicit and (own == "loop_theta" or (
        loop.rule is not None and own.startswith("loop_rule_")))) or (
        own == "norm" and (loop.step_norm or loop.reinject or loop.exit_gate)) or (
        own == "early_exit_gate" and loop.exit_gate)


def _read_leaf(loop: Loop, own: str) -> bool:
    """Whether the decoder's own subtree `own` is a residual read's (`read_modules`: `loop_read_<layer>`,
    `loop_shift`, the core read, the keys of its reads' sources and its bridge) or a message's
    (`message_modules`)."""
    return (residual_reads(loop) is not None or loop.messages is not None) and read_scope(own)


def summed_reads(loop: Loop, span: tuple[int, int], path: tuple[str, ...], ndim: int) -> bool:
    """Only matrices accumulate gradients across passes, each read by a product beside the pass's tokens.
    Read parameters stay replicated, and so do a looped router's leaves a later pass reads with its own
    weights alone (`moe.pass_weighed`: a plain loop's `Loop.router_weights`, a residual-read pass's rows) and
    a message merge's (its depth query a product of two of its parameters): a product of no operand the
    axes split, which JAX types no reduced operand of (`sharding.gathered_over`)."""
    return ndim >= 2 and _summed_leaf(loop, span, path)


def summed_vector(loop: Loop, span: tuple[int, int], path: tuple[str, ...], ndim: int) -> bool:
    """A vector the passes may sum across them as `summed_reads`' matrices, where its every read is a row
    operation's weight (`PassReads.vectors`: a norm's scale, read beside each device's rows in its map,
    `weighed_rows.rows_weighed_first`), so each pass's gradient of it stays each device's partial, reduced
    once (row 19914: a loop's every pass all-reduced each norm's scale)."""
    return ndim == 1 and _summed_leaf(loop, span, path)


def _summed_leaf(loop: Loop, span: tuple[int, int], path: tuple[str, ...]) -> bool:
    weighed = loop.router_deltas and pass_weighed(path)
    merged = any(name.startswith(MERGE_PREFIX) for name in path)
    return (gathered_reads(loop, span, path) and not _read_leaf(loop, path[0] if path else "")
            and not weighed and not merged)


_READS: collections.OrderedDict = collections.OrderedDict()
"""`read_dtypes`' findings (`dew._cache.holding`) by the trace they were read off: its decoder, the
matrices' paths and types, the pass's input, inputs and publications, its random streams and collections,
the span, the step's mode and the trace's states (`dew._cache.trace_states`)."""


class PassReads(NamedTuple):
    """How a gathered pass reads the matrices its region sums (`read_dtypes`): the narrower dtype every read
    of one computes it in, by its path, where every read narrows it to one; the paths of those a value of
    the pass's own rows meets outside a product (`programs.mixed_reads`), whose copies are held whole, not
    reduced (`sharding.gathered_over`); and the paths of the vectors (`summed_vector`) no such value meets
    outside a row operation's weights, which the region sums as it does its matrices."""

    dtypes: Mapping[tuple[str, ...], np.dtype]
    mixed: frozenset[tuple[str, ...]]
    vectors: frozenset[tuple[str, ...]]


def read_dtypes(model, x, inputs: Mapping, *, span: tuple[int, int], train: bool, store: Mapping | None
                ) -> PassReads:
    """How a gathered region reads each matrix it sums (`summed_reads`, `PassReads`): read off one pass of the
    gathered span traced apart, its matrices, its input and the publications the prelude left (`store`),
    whose layers read them as every pass does, its inputs (`_one_pass`), under the collections the caller
    may write. A read computing with one as stored keeps it so: a router's fp32 kernel, a low-precision
    recipe's, a mixer built at a dtype of its own. Held per trace (`_READS`): a step traced again (a plan's
    next rung) reads its passes' matrices as before and traces no second pass. A matrix the caller hands a
    copy of (`GATHERED_COPY`) is read as handed (`_gathered_params`), so none is read here (row 16599); the
    vectors are read here whatever the caller handed (row 20072), and a region with neither to read traces
    no pass."""
    params = model.variables.get('params', {})
    handed = {path for path, _ in _named_leaves(model.variables.get(GATHERED_COPY, {}))}
    named = [(parameter_path(where), unboxed(value)) for where, value in jax.tree_util.tree_leaves_with_path(
        params, is_leaf=lambda value: isinstance(value, meta.AxisMetadata))]
    floating = [(path, raw) for path, raw in named
                if path not in handed and jnp.issubdtype(raw.dtype, jnp.floating)
                and not model.reads_in_place(path, raw.ndim)]
    # The matrices the region sums but those handed, then the vectors it may (each read beside the rows its
    # question), whatever it was handed: an accumulating split step's window hands every matrix, and its
    # passes still reduce each vector's gradient once (row 20072). A region with neither traces none.
    summed = [(path, raw) for path, raw in floating if summed_reads(model.loop, span, path, raw.ndim)]
    summed += [(path, raw) for path, raw in floating if summed_vector(model.loop, span, path, raw.ndim)]
    if not summed:
        return PassReads({}, frozenset(), frozenset())
    unbound = model.clone(parent=None)
    held = None if store is None else dict(store)
    rngs = {name: jax.random.key(0) for name in model.scope.rngs}

    def typed(tree) -> tuple:
        leaves, structure = jax.tree.flatten(tree)
        return structure, tuple(jax.typeof(leaf) if isinstance(leaf, jax.Array | np.ndarray) else leaf
                                for leaf in leaves)

    # The collections the pass may write, as a key: a filter's names in order, any other filter as written.
    mutable = model.scope.mutable
    writable = repr(sorted(mutable) if isinstance(mutable, list | tuple | set | frozenset) else mutable)
    from dew.nn.kernels.options import trace_context as kernel_trace_context

    module_key = forward_module_key(unbound)
    key = (module_key,
           tuple((path, jax.typeof(raw)) for path, raw in summed), typed(x), typed(inputs),
           typed(held), tuple(sorted(rngs)), tuple(sorted(n for n in model.variables if n != COPIES)),
           writable, span, train, kernel_trace_context(facts_apart=True))

    def made() -> PassReads:
        paths = [path for path, _ in summed]
        # The pass's rows, its inputs and the publications it reads, the program's inputs beside its matrices.
        leaves, structure = jax.tree.flatten((x, inputs, held))
        rows = [index for index, leaf in enumerate(leaves) if isinstance(leaf, jax.Array | np.ndarray)]

        # Read as no step's compute copies stand in for them (`COPIES`): a read through a copy reads no
        # master, and every read here states the dtype it computes the master in.
        uncopied = {name: tree for name, tree in model.variables.items() if name != COPIES}

        def one_pass(matrices, given):
            tree = {**flatten_dict(nn.unbox(params)), **dict(zip(paths, matrices, strict=True))}
            handed = list(leaves)
            for index, value in zip(rows, given, strict=True):
                handed[index] = value
            entering, read, published = jax.tree.unflatten(structure, handed)
            out = unbound.apply(
                {**uncopied, 'params': unflatten_dict(tree)}, entering, method=_one_pass, span=span,
                train=train, inputs=read, store=None if published is None else dict(published),
                mutable=mutable, rngs=rngs)
            # What the pass computes and the collections it makes: a collection it was handed comes back
            # whole, its matrices unchanged, which is no read of them.
            out, written = out if mutable is not False else (out, {})
            return out, {name: value for name, value in written.items() if name not in uncopied}

        # Its row operations naming their weights (`weighed_rows.rows_weighed_first`), which mix nothing.
        with _cache.READS_TRACED(new_value=True):
            traced = jax.make_jaxpr(one_pass)(
                [jax.ShapeDtypeStruct(raw.shape, raw.dtype) for _, raw in summed],
                [jax.ShapeDtypeStruct(leaves[index].shape, leaves[index].dtype) for index in rows])
        matrices, given = traced.jaxpr.invars[:len(summed)], traced.jaxpr.invars[len(summed):]
        narrowed = programs.narrow_reads(traced.jaxpr, matrices)
        mixed = {path for path, met in zip(paths, programs.mixed_reads(traced.jaxpr, matrices, given),
                                           strict=True) if met}
        dtypes = {path: dtype for path, (_, raw), dtype in zip(paths, summed, narrowed, strict=True)
                  if dtype is not None and raw.ndim >= 2}
        return PassReads(dtypes, frozenset(path for path, (_, raw) in zip(paths, summed, strict=True)
                                           if raw.ndim >= 2 and path in mixed),
                         frozenset(path for path, (_, raw) in zip(paths, summed, strict=True)
                                   if raw.ndim == 1 and path not in mixed))

    from ..dense import uncached_flax_hooks

    if module_key is None or uncached_flax_hooks(model):
        return made()
    return _cache.holding(_READS, key, made, 64)


def _one_pass(module, x, *, span: tuple[int, int], train: bool, inputs: Mapping, store: dict | None):
    """One pass of the gathered span `[first, end)` over its input `x` (`read_dtypes`), its layers reading
    the publications `store` holds: the block as its first pass runs it (`spanned.first_pass_runs`), then the
    coda after it where every pass exits through it."""
    from ..dense import captures_any_method
    from . import decoder_stages, looping, spanned
    from .spanned import SpanCarry, WriteCarry

    reads = None if module.loop is None else residual_reads(module.loop)
    block_end = span[1] if reads is None else min(span[1], module.loop.span(module.num_layers)[1])
    block = (span[0], block_end)
    stack = functools.partial(module.stack, train=train, decode=False, kv_store=store, **inputs)
    with decoder_stages.walking_a_loop():
        plan = (None if reads is None or captures_any_method(module)
                else spanned.first_pass_runs(module, reads, block, train=train, decode=False))
        if plan is None or reads is None:
            state = stack(x, span=block)
        else:
            runs, scan_sub_block = plan
            state = x
            for start, end in runs:
                prior = looping.first_pass_prior_bank(
                    module, reads, (start, end), state, periodic=end - start > reads.block_size,
                    scanned_span=scan_sub_block)
                ran = stack(state, span=(start, end), **({} if prior is None else {'prior_bank': prior}))
                state = ran.stream if isinstance(ran, (SpanCarry, WriteCarry)) else ran
    return stack(state, span=(block_end, span[1])) if block_end < span[1] else state


def handed_copy(leaf: jax.Array, axes: Collection[str],
                mesh: jax.sharding.Mesh | jax.sharding.AbstractMesh, *, spec=None,
                released: Collection[str] = ()) -> jax.Array:
    """Hand each shard of `axes` its own copy of `leaf` while retaining any non-`axes`/non-`released`
    placement (rows 17651, 21802). Storage-only `released` axes are gathered once here and restored at
    commit. The leading axis partitions the copies and their partial gradients."""
    stacked = stacked_axes(mesh, axes)
    leaf_sharding = leaf.sharding if isinstance(leaf, jax.ShapeDtypeStruct) else (
        jax.typeof(leaf).sharding if isinstance(leaf, jax.Array) else None)
    leaf_spec = (spec if spec is not None
                 else leaf_sharding.spec if isinstance(leaf_sharding, jax.sharding.NamedSharding) else None)
    placement = handed_spec(leaf_spec, leaf.ndim, stacked, released)
    if spec is not None:
        # Rearrange any dimension mixing stacked/released before retained axes once at handoff, then gather
        # over `stacked | released` so non-gathered shards stay in place (rows 17651, 21802).
        gathered = (*stacked, *(a for a in released if a not in stacked))
        aligned = handed_aligned_spec(spec, gathered)
        assert aligned is not None
        gather_spec = kept_axes(aligned, set(gathered).__contains__)
        moved = reordered_placement(leaf, spec, aligned)
        return manual_map(lambda local: _all_gathered(local, gather_spec)[None],
                          in_specs=aligned, out_specs=placement)(moved)
    count = math.prod(mesh.shape[name] for name in stacked)
    copied = jnp.broadcast_to(leaf[None], (count, *leaf.shape))
    explicit = set(mesh.explicit_axes)
    if explicit:
        copied = jax.sharding.reshard(copied, jax.sharding.NamedSharding(
            mesh, kept_axes(placement, explicit.__contains__)))
    if leaf_spec is not None and (not mesh.auto_axes or isinstance(leaf, jax.ShapeDtypeStruct)):
        return jax.lax.with_sharding_constraint(
            copied, jax.sharding.NamedSharding(mesh, auto_part(placement, mesh)))
    return copied


def gatherable(variables: Mapping[str, Mapping], span: tuple[int, int], fsdp: int) -> bool:
    """Gather only over FSDP and only where the layers are held separately."""
    return fsdp > 1 and not banked_runs(variables, span)


def banked_runs(variables: Mapping[str, Mapping], span: tuple[int, int]) -> tuple[str, ...]:
    """Find complete banks within a span. A bank sharing leaves with unstacked rows
    remains subject to the normal merge and overlap checks."""
    first, end = span
    runs = {(layers.start, len(layers)) for tree in variables.values() if isinstance(tree, Mapping)
            for name in tree if (layers := group_layers(str(name))) is not None
            and len(layers) > 1 and first <= layers.start and layers.stop <= end}
    return banked_collections(tuple(sorted(runs)), {name: tree for name, tree in variables.items()
                                                    if isinstance(tree, Mapping)})


def stream_axes(rules: LogicalAxisRules, *, token_shape: tuple[int, int] | None = None,
                mesh: jax.sharding.Mesh | jax.sharding.AbstractMesh | None = None) -> tuple[str, ...]:
    """Token axes actually used, or every candidate including fallbacks for a shape-free budget."""
    if token_shape is not None:
        mesh = jax.sharding.get_abstract_mesh() if mesh is None else mesh
        used = spec_axes(logical_spec(RESIDUAL[:2], token_shape, rules=rules, mesh=mesh))
        return tuple(name for name in mesh.axis_names if name in used)
    candidates = (axis for name, axes in rules if name in RESIDUAL[:2] for axis in mesh_axes(axes))
    return tuple(dict.fromkeys(candidates))


def gathered_axes(token_axes: Collection[str]) -> frozenset[str]:
    """Accumulate across FSDP and every axis splitting a token dimension."""
    return frozenset({*token_axes, FSDP_AXIS})


def _named_leaves(tree):
    return ((parameter_path(path), value) for path, value in jax.tree_util.tree_leaves_with_path(tree))


def handed_copies(params, axes, mesh, keep: Callable[[tuple[str, ...], int], bool], *, scope=(),
                  per_path: Callable[[tuple[str, ...]], tuple[str, ...]] | None = None,
                  released_for: Callable[[tuple[str, ...]], tuple[str, ...]] | None = None) -> dict:
    """Stack the selected matrices at their paths beneath params, retaining exchange-owned expert axes in
    place, releasing storage-only axes once at handoff, and stacking over remaining non-exchange axes."""
    from ..expert_parameters import NO_RETAINED, retained_expert_axes

    layout, copies = placed_layout() if scope else None, {}
    stored = None if layout is None else stored_on(mesh)
    axes_set = frozenset(axes)
    ordered_axes = stacked_axes(mesh, axes)
    state_only = frozenset(a for a in STATE_AXES if mesh.shape.get(a, 1) > 1 and a not in axes_set)
    nested = params
    for key in reversed(scope):
        nested = {key: nested}
    scope_keys = tuple(map(jax.tree_util.DictKey, scope))
    with also_boxed({} if layout is None else boxed_axes(nested),
                    None if layout is None else boxed_dispatches(nested)):
        entries = list(jax.tree_util.tree_leaves_with_path(unboxed(params)))
        specs: Sequence[jax.sharding.PartitionSpec | None]
        if layout is not None and stored is not None:
            specs = [layout.leaf_spec(stored, scope_keys + tuple(where), leaf) for where, leaf in entries]
            retained = (retained_expert_axes(
                [(scope_keys + tuple(where), leaf.shape, spec, keep(parameter_path(where), leaf.ndim))
                 for (where, leaf), spec in zip(entries, specs, strict=True) if spec is not None],
                stored, axes_set) if per_path is None else [NO_RETAINED] * len(entries))
        else:
            specs, retained = (None,) * len(entries), [NO_RETAINED] * len(entries)
        for (where, leaf), spec, owned in zip(entries, specs, retained, strict=True):
            path = parameter_path(where)
            if not keep(path, leaf.ndim):
                continue
            if per_path is not None:
                leaf_axes: Collection[str] = per_path(path)
                leaf_rel: Collection[str] = () if released_for is None else released_for(path)
            elif layout is not None and stored is not None:
                leaf_axes = tuple(a for a in ordered_axes if a not in owned.owned)
                rel_set = ((spec_axes(spec) & (state_only - owned.owned)) if spec is not None else frozenset()
                           ) | owned.release
                leaf_rel = tuple(a for a in mesh.axis_names if a in rel_set)
            else:
                leaf_axes, leaf_rel = axes, ()
            if leaf_axes:
                copies[path] = handed_copy(leaf, leaf_axes, mesh, spec=spec, released=leaf_rel)
    return unflatten_dict(copies)


def query_weights(model, variables, token_shape, *, component: str | None = None):
    """Reuse the window's trainable copies and gather the remaining layers once per query batch. A matrix
    gathered here is handed as a window hands it (`dew.training.narrow.forward_variables`): its compute
    copy, where the step holds one (`COPIES`), stacked beside it at its path, which the passes read
    (`_gathered_params`), so a copy at a handed path is always a stack."""
    if placed_layout() is None:
        return variables
    mesh = jax.sharding.get_abstract_mesh()
    source = variables if component is None else part(variables, component)
    if gathered_passes(model, source, mesh) is None:
        return variables
    axes = gathered_axes(stream_axes(axis_rules(), token_shape=token_shape, mesh=mesh))
    if not stacked_axes(mesh, axes):
        return variables

    def reads(path, rank):
        return group_layers(path[0]) is not None and model.summed_reads(path, rank)

    # Choose the storage layout before merging frozen and trainable leaves.
    prefix = () if component is None else (component,)
    roots = [root for root in ("params", FROZEN) if root in source]
    # A window's handed matrices come with their stacked copies; those of the trainable ones gathered here
    # are stacked from the step's copies, each laid out as its master.
    own = GATHERED_COPY not in source
    # Its paths read where the component is stored (`stored_at`), as the passes read them (`reads_in_place`).
    with stored_at(*prefix):
        block = thaw({root: handed_copies(source[root], axes, mesh, reads, scope=(root, *prefix))
                      for root in roots if root == FROZEN or own}).get("params")
        copied = (handed_copies(source[COPIES], axes, mesh, reads, scope=("params", *prefix))
                  if own and COPIES in source else {})
    # Read tables stay replicated across the walk and its later queries.
    tables: dict[tuple[str, ...], Any] = {
        (root, *prefix, name): constrained(unboxed(tree), jax.sharding.PartitionSpec())
        for root in roots for name, tree in source[root].items() if _read_leaf(model.loop, name)}
    if block:
        tables[GATHERED_COPY, *prefix] = block
    if copied:
        tables[COPIES, *prefix] = copied
    return merge(variables, unflatten_dict(tables))


class _Gathering(NamedTuple):
    """How a training step's gathered passes read their decoder's parameters (`_block_reader`): its layout
    placing each leaf, its mesh, the decoder's place, the decoder (`LoopGathering`) and the layers
    `[first, end)` they run."""

    layout: Any
    mesh: Any
    scope: tuple[str, ...]
    decoder: Any
    span: tuple[int, int]


def _block_reader(model, *, decode: bool) -> _Gathering | None:
    layout = placed_layout()
    if decode or model.is_initializing() or layout is None:
        return None
    mesh = jax.sharding.get_abstract_mesh()
    span = gathered_passes(model, model.variables, mesh)
    return None if span is None else _Gathering(layout, mesh, ('params', *model.scope.path), model, span)


def _placed_passes(model, every_pass: Callable, x, inputs: dict, store: Mapping | None, given: tuple,
                   gathered: _Gathering | None, *, train: bool):
    """`every_pass(module, x, inputs, store, *given)`, `store` the publications the layers before the block
    left (a refined query's those its walk sowed, `looping.refined`). Read the same parameter placement in
    the walk, teacher and training query.
    The gathered region uses Explicit axes to keep each gradient local until all
    reads are complete. Restore mutable collections on the outer mesh. The block's like layers run as the
    run's layer scan has them, a scan carrying the copies' reduced placements as any other's. A training
    step's residual reads take their tables from copies of their parameters, one a device, made here, before
    the passes (`_read_replicas`), so each read's map leaves its gradient in its device's copy and the copies'
    sum reduces them once a step, not once a layer a pass (row 19614)."""
    replicas = _replicates(model, train)
    if gathered is None:
        def passes(module, x):
            return every_pass(module, x, inputs, store, *given)

        return (_with_replicas(passes) if replicas else passes)(model, x)
    reads = read_dtypes(model, x, inputs, span=gathered.span, train=train, store=store)
    whole = jax.sharding.PartitionSpec()
    mesh = jax.sharding.get_abstract_mesh()

    def held(module, x):
        rows = jax.sharding.PartitionSpec(*jax.typeof(x).sharding.spec.partitions[:2])

        def placed(value):
            if not isinstance(value, jax.Array):
                return value
            # A per-token array (a provider's keys, values and places, a lookup's ids) lies as the stream's
            # rows do, by which the layers reading it place their queries and sum their gradients a device's
            # rows at a time; every other read whole.
            return jax.sharding.reshard(value, rows if value.shape[:2] == x.shape[:2] else whole)

        inside, rest = jax.tree.map(placed, (inputs, given))
        return every_pass(module, x, inside, jax.tree.map(placed, store), *rest)

    def run_inside(x):
        placed = jax.typeof(x).sharding.spec.partitions[:x.ndim - 1]
        token_axes = spec_axes(jax.sharding.PartitionSpec(*placed))
        placed = functools.partial(_gathered_params, gathering=gathered, reads=reads,
                                   axes=gathered_axes(token_axes))
        mapped = nn.map_variables(
            _with_replicas(held) if replicas else held, mapped_collections=True, init=False, mutable=True,
            trans_in_fn=placed,
            trans_out_fn=lambda variables: {
                name: tree if name == 'params' else typed_on(tree, mesh) for name, tree in variables.items()})

        def run_mapped(module, x):
            return mapped(module, x)

        def with_rngs(call, scope, x):
            def inner(scope_fn, repack_fn, variable_groups, rng_groups):
                placed_rngs = jax.tree.map(
                    lambda value: (jax.sharding.reshard(value, whole)
                                   if isinstance(value, jax.Array) else value),
                    rng_groups,
                )
                own = scope_fn(variable_groups, placed_rngs)
                return call(own, x), repack_fn(own)

            return lift.pack(inner, (True,), (True,), (True,), name='gathered_rngs')(scope)

        return lift_direct_transform(with_rngs, (run_mapped,), model, x)
    return explicit_over(run_inside, x)


def _replicates(model, train: bool) -> bool:
    """Whether a call of `model`'s passes holds its residual reads' parameters as copies (`_read_replicas`):
    a training step's (a gradient to reduce), not its init's, over a mesh whose automatic axes split the
    reads' rows (`sharding.automatic_axes`)."""
    return (train and not model.is_initializing() and residual_reads(model.loop) is not None
            and bool(automatic_axes()))


def _read_replicas(variables: Mapping[str, Mapping]) -> dict:
    """`variables` with the parameters of the loop's reads (`pass_rules.read_scope`'s subtrees: each layer's
    read, the core read, the keys) beside them as one copy a device (`sharding.REPLICAS`,
    `sharding.device_copies`), from which each read's tables are made (`DepthAttention.read_parameters`)."""
    params = variables.get('params', {})
    copies = {name: jax.tree.map(device_copies, unboxed(tree)) for name, tree in params.items()
              if read_scope(name)}
    return {**variables, REPLICAS: copies}


def _with_replicas(passes: Callable):
    """`passes(module, x)` with the copies of the loop's read parameters beside its parameters
    (`_read_replicas`, of the parameters as the passes read them: a gathered region's, gathered), both
    read-only: no pass writes them, so no pass scan stacks the copies as a collection a pass sows into
    (`looping.Passes.pass_stack`)."""
    return nn.map_variables(passes, ('params', REPLICAS), init=False, mutable=False,
                            trans_in_fn=_read_replicas)


def _stored_leaf_path(collection: str, scope: tuple[str, ...], where: tuple) -> tuple:
    """Stored pytree path of a leaf under `collection`, honoring `stored_at` and preserving trailing
    `GetAttrKey` plane fields of packed matrices (`QUANTIZATION`)."""
    raw = (jax.tree_util.DictKey(collection), *(jax.tree_util.DictKey(k) for k in scope[1:]), *where)
    if not parameter_path(raw):
        return raw
    resolved = stored_path(raw)
    tail = 0
    while tail < len(where) and isinstance(where[-1 - tail], jax.tree_util.GetAttrKey):
        tail += 1
    return (*resolved[:-tail], *where[-tail:]) if tail else resolved


def _classify_gathered(entries, variables: Mapping[str, Mapping], gathering: _Gathering, reads: PassReads,
                       handed: Mapping, axes_set: frozenset[str]):
    """Classify param and carried collection leaves and compute complete-layer retained expert exchange
    axes once across both dense `params` and packed `QUANTIZATION` planes."""
    from ..expert_parameters import RetainedAxes, retained_expert_axes

    layout, mesh, scope, decoder, span = gathering
    loop, has_handed, whole = decoder.loop, GATHERED_COPY in variables, jax.sharding.PartitionSpec()
    classified = []
    for where, value in entries:
        keys = _stored_leaf_path('params', scope, tuple(where))
        raw, path = unboxed(value), parameter_path(where)
        in_place = decoder.reads_in_place(path, raw.ndim)
        summed = summed_reads(loop, span, path, raw.ndim) or path in reads.vectors
        is_handed = not in_place and path in handed and summed
        replicated = not in_place and not is_handed and has_handed and _read_leaf(loop, path[0])
        active = not in_place and not is_handed and not replicated and gathered_reads(loop, span, path)
        spec = layout.leaf_spec(mesh, keys, raw) if (in_place or is_handed or active) else whole
        classified.append((keys, raw, path, in_place, summed, is_handed, replicated, active, spec))
    active_idx = [i for i, e in enumerate(classified) if e[5] or e[7]]
    leaf_inputs = [
        (classified[i][0], classified[i][1].shape, classified[i][8],
         classified[i][4] and (classified[i][5] or classified[i][2] not in reads.mixed))
        for i in active_idx
    ]
    carried_keys: list[tuple[str, tuple]] = []
    for name, tree in variables.items():
        if name in (GATHERED_COPY, 'params', COPIES):
            continue
        for where, value in jax.tree_util.tree_leaves_with_path(
                tree, is_leaf=lambda v: isinstance(v, meta.AxisMetadata)):
            raw = unboxed(value)
            if not isinstance(raw, jax.Array):
                continue
            full_path = _stored_leaf_path(name, scope, tuple(where))
            spec = layout.leaf_spec(mesh, full_path, raw)
            carried_keys.append((name, tuple(where)))
            leaf_inputs.append((full_path, raw.shape, spec, False))
    all_owned = retained_expert_axes(leaf_inputs, mesh, axes_set)
    param_owned: dict[int, RetainedAxes] = dict(zip(active_idx, all_owned[:len(active_idx)], strict=True))
    carried_owned: dict[tuple[str, tuple], RetainedAxes] = dict(
        zip(carried_keys, all_owned[len(active_idx):], strict=True))
    return classified, param_owned, carried_owned


def _resolve_batched_params(out_leaves: list, copies: dict, handed_by_axes: Mapping,
                            gather_by_axes: Mapping) -> None:
    """Run batched `handed_over_many` and `gathered_over_many` groups and write results into `out_leaves`
    and `copies`."""
    for h_axes, (h_reqs, h_targets) in handed_by_axes.items():
        for (kind, target), placed_leaf in zip(h_targets, handed_over_many(h_reqs, h_axes), strict=True):
            if kind == 'copy':
                assert isinstance(target, tuple)
                copies[target] = placed_leaf
            else:
                assert isinstance(target, int)
                out_leaves[target] = placed_leaf
    for group_axes, (gather_reqs, gather_targets) in gather_by_axes.items():
        for (index, copy_path, copy_dtype), master in zip(
                gather_targets, gathered_over_many(gather_reqs, group_axes), strict=True):
            out_leaves[index] = master
            if copy_path is not None:
                assert copy_dtype is not None
                copies[copy_path] = master.astype(copy_dtype)


def _gathered_params(variables: Mapping[str, Mapping], *, gathering: _Gathering, reads: PassReads,
                     axes: Collection[str]) -> dict:
    """Place looped parameters on the Explicit region mesh: reuse `GATHERED_COPY` where handed, keep
    `reads_in_place` tables and exchange-owned expert axes in place (avoiding all-gather and slice/DUS
    round-trips), release non-exchange storage axes on indivisible lengths, and gather remaining matrices
    once over `axes` (narrowing when `reads` allows)."""
    from ..expert_parameters import NO_RETAINED

    layout, mesh, _, _, _ = gathering
    axes_set, whole_spec = frozenset(axes), jax.sharding.PartitionSpec()
    ordered_axes = stacked_axes(mesh, axes)
    state_only = frozenset(a for a in STATE_AXES if mesh.shape.get(a, 1) > 1 and a not in axes_set)
    handed = dict(_named_leaves(variables.get(GATHERED_COPY, {})))
    copies = dict(_named_leaves(variables.get(COPIES, {})))
    entries, treedef = jax.tree_util.tree_flatten_with_path(
        variables.get('params', {}), is_leaf=lambda value: isinstance(value, meta.AxisMetadata))
    classified, retained, carried_retained = _classify_gathered(
        entries, variables, gathering, reads, handed, axes_set)
    out_leaves: list[Any] = [None] * len(entries)
    handed_by_axes: dict[tuple[str, ...], tuple[list, list]] = {}
    gather_by_axes: dict[frozenset[str], tuple[list, list]] = {}

    for index, (keys, raw, path, in_place, summed, is_handed, replicated, active, spec) in enumerate(
            classified):
        if in_place:
            out_leaves[index] = jax.sharding.reshard(raw, spec)
            continue
        entry = retained.get(index, NO_RETAINED)
        if is_handed:
            stored_spec, handed_leaf = layout.leaf_spec(stored_on(mesh), keys, raw), handed.pop(path)
            placed = explicit_placement(jax.typeof(handed_leaf))
            lead = mesh_axes(spec_partitions(placed.spec, handed_leaf.ndim)[0]) if placed is not None else ()
            if lead and math.prod(mesh.shape[a] for a in lead) == handed_leaf.shape[0]:
                h_axes = lead
            else:
                h_axes = tuple(a for a in ordered_axes if a not in entry.owned)
                if not h_axes or math.prod(mesh.shape[a] for a in h_axes) != handed_leaf.shape[0]:
                    h_axes = ordered_axes
            release = (spec_axes(stored_spec) & (state_only - entry.owned)) | entry.release
            target_spec = (kept_axes(stored_spec, lambda a, _r=release: a not in _r)
                           if release else stored_spec)
            h_reqs, h_targets = handed_by_axes.setdefault(h_axes, ([], []))
            if path in copies:
                h_reqs.append((unboxed(copies[path]), target_spec))
                h_targets.append(('copy', path))
            h_reqs.append((handed_leaf, target_spec))
            h_targets.append(('param', index))
            continue
        if not (replicated or active):
            out_leaves[index] = raw
            continue
        copy = copies.pop(path, None)
        if replicated:
            out_leaves[index] = jax.sharding.reshard(raw, whole_spec)
            continue
        owned = entry.owned & axes_set
        release = (spec_axes(spec) & (state_only - entry.owned)) | entry.release
        leaf_axes = axes_set - owned
        target_spec = kept_axes(spec, lambda a, _r=release: a not in _r) if release else spec
        if (owned or release) and not leaf_axes:
            out_leaves[index] = jax.sharding.reshard(raw, target_spec)
            if copy is not None:
                copies[path] = jax.sharding.reshard(unboxed(copy), target_spec)
            continue
        if release:
            raw = jax.sharding.reshard(raw, target_spec)
            if copy is not None:
                copy = jax.sharding.reshard(unboxed(copy), target_spec)
        reduced = summed and path not in reads.mixed
        dtype = reads.dtypes.get(path) if reduced else None
        reqs, targets = gather_by_axes.setdefault(leaf_axes, ([], []))
        if reduced and copy is not None:
            narrowed_matrix = unboxed(copy)
            narrow_pair = (dtype, narrowed_matrix) if dtype == narrowed_matrix.dtype else (None, None)
            reqs.append((raw, target_spec, True, narrow_pair[0], narrow_pair[1]))
            targets.append((index, path, narrowed_matrix.dtype))
            continue
        reqs.append((raw, target_spec, reduced, dtype, None))
        targets.append((index, None, None))

    _resolve_batched_params(out_leaves, copies, handed_by_axes, gather_by_axes)
    params = treedef.unflatten(out_leaves)
    if unread := sorted(handed):
        raise ValueError(f"a handed copy is a matrix's the gathered passes sum (`summed_reads`), not "
                         f"{'/'.join(unread[0])}'s")
    carried = {
        name: _region_placed(tree, name, gathering, axes_set, carried_retained)
        for name, tree in variables.items() if name not in (GATHERED_COPY, 'params', COPIES)
    }
    return {**carried, 'params': params, **({COPIES: unflatten_dict(copies)} if COPIES in variables else {})}


def _region_placed(tree, collection: str, gathering: _Gathering, axes_set: frozenset[str],
                   carried_retained: Mapping):
    """Place a carried collection (`constants`, `QUANTIZATION`) on the Explicit region mesh: retain
    original layout splits for packed lookup tables (`reads_in_place`) and exchange-owned expert planes
    (`retained_expert_axes`), releasing non-exchange gathered and storage axes elsewhere."""
    from ..expert_parameters import NO_RETAINED

    layout, mesh, scope, decoder, _ = gathering
    state_only = frozenset(a for a in STATE_AXES if mesh.shape.get(a, 1) > 1 and a not in axes_set)

    def placed(where, value):
        raw = unboxed(value)
        if not isinstance(raw, jax.Array):
            return value
        where_tuple = tuple(where)
        full_path = _stored_leaf_path(collection, scope, where_tuple)
        spec = layout.leaf_spec(mesh, full_path, raw)
        names = parameter_path(where_tuple)
        packed_plane = bool(where_tuple and isinstance(where_tuple[-1], jax.tree_util.GetAttrKey))
        if decoder.reads_in_place(names[:-1] if packed_plane else names, raw.ndim):
            return jax.sharding.reshard(raw, spec)
        entry = carried_retained.get((collection, where_tuple), NO_RETAINED)
        drop_axes = (axes_set - entry.owned) | (state_only - entry.owned) | entry.release
        return jax.sharding.reshard(raw, kept_axes(spec, lambda axis, _d=drop_axes: axis not in _d))

    return jax.tree_util.tree_map_with_path(placed, tree,
                                            is_leaf=lambda value: isinstance(value, meta.AxisMetadata))
