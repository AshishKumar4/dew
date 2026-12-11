"""How a `CausalTransformer` runs its layer stack: the plain loop, scanned runs on one stage, or a
pipeline over the stage axis (`stack`), the runs one stage scans (`one_stage_runs`) and the view a
pipeline stacks them under (`stage_view`). The decoder's `stack` reads them here, within its scope."""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Mapping
from typing import TYPE_CHECKING

from flax import linen as nn

from dew.mesh import LayoutRefused

from ..attention_residuals import ReadBank
from ..dense import QUANTIZATION, captures_any_method
from ..host_memory import on_host
from ..hyper_connections import Carried
from ..precision import at_least_fp32
from ..sharding import pipeline_stages, stage_sites
from .decoder_stack import (
    PipelineStage,
    StackView,
    StageSplit,
    microbatch_count,
    off_stages,
    on_stored_layers,
    run_pipeline,
    run_stack,
    split_stages,
    stored_by_stage,
)
from .layer_names import group_layers, stage_count
from .layer_plan import run_period, scan_groups

if TYPE_CHECKING:
    from .causal_transformer import CausalTransformer


def scanned() -> bool:
    """Ordinary stacks default to separate calls. A scan saves compilation work but can copy
    residuals into the pass stack and back on GPUs that cannot fuse the slice."""
    from dew.nn.kernels.generation import Choice, chosen_kernel

    return chosen_kernel(Choice.LAYER_SCAN, "plain") == "scanned"


def _frozen_staged(decoder: CausalTransformer, view: StackView) -> tuple[str, ...]:
    """The collections a one-stage stage-local run whose layers are all frozen (`DecoderBank.frozen`), its
    scan's runs `view`, keeps on their stored layers to read in place (`LAYER_ROWS`), empty otherwise."""
    sites = [site for site in stage_sites() if site.frozen]
    if not sites:
        return ()
    path = decoder.path
    if not any(site.view == view and len(site.namespace) >= len(path)
               and (not path or site.namespace[-len(path):] == path)
               for site in sites):
        return ()
    held = decoder.variables.get('params')
    return (*(('params',) if held is not None and view.holds(held) else ()), *_packed_rows(decoder, view))


def _packed_rows(decoder: CausalTransformer, view: StackView) -> tuple[str, ...]:
    """`QUANTIZATION`, where a one-stage scan reads it a row an iteration where it lies (`LAYER_ROWS`) beside
    a stage-local state's runs: where it holds the view's layers (packed frozen weights, `FROZEN_FP8`) and the
    call updates none of it. A collection the call updates (a layer's calibration scale) stays on the scan's
    own path, which carries what its layers write (the rows read in place are bound
    immutable, and a layer's write there was refused)."""
    held = decoder.variables.get(QUANTIZATION)
    return ((QUANTIZATION,) if held is not None and not decoder.is_mutable_collection(QUANTIZATION)
            and view.holds(held) else ())


def _one_stage(decoder: CausalTransformer, staged: tuple[str, ...], banked: tuple[str, ...], first: int,
               end: int, span: tuple[int, int] | None, decode: bool, *,
               reading: bool = False) -> tuple[StackView, StageSplit] | None:
    """Select a resident, banked or periodic run, or leave the span unrolled."""
    whole = StageSplit(0, decoder.num_layers, 0)
    if reading:
        # Only this span has like reads. Stored layers stay apart for the first pass and decode.
        groups = tuple((first + start, count) for start, count in
                       scan_groups(decoder.scan_keys[first:end], periodic=True))
        if all(count == 1 for _, count in groups):
            return None
        periods = tuple(run_period(decoder.scan_keys, *group) for group in groups)
        return StackView(groups, periods=periods), whole
    if staged:
        # A stage-local state on one stage holds each run as the scan reads it (`stage_view`), its packed
        # frozen weights read where they lie beside it (`_packed_rows`); a loop's part reads its own runs
        # of it, each part's runs its own (`one_stage_runs`).
        view = stage_view(decoder, 1)
        if span is not None:
            groups, periods = one_stage_runs(decoder, first, end)
            if not set(groups) <= set(view.groups):
                raise LayoutRefused(f"a loop over layers {span} runs {list(groups)}, which the runs "
                                    f"{list(view.groups)} its stage-local state holds do not split into; "
                                    f"{list(staged)} arrived stacked")
            view = StackView(groups, periods=periods)
        packed = () if QUANTIZATION in staged or 'params' not in staged else _packed_rows(decoder, view)
        view = dataclasses.replace(view, staged=(*staged, *packed))
        return dataclasses.replace(view, banked=_formed(decoder, view, decode)), whole
    groups, periods = one_stage_runs(decoder, first, end, banked=bool(banked))
    if span is not None and banked and not set(groups).issubset(decoder.groups):
        raise LayoutRefused(f"a loop over layers {span} runs part of the stack, and a store banked "
                            f"by run holds whole runs; {list(banked)} arrived banked")
    view = StackView(groups, banked=banked, periods=periods)
    formed = _formed(decoder, view, decode)
    if not any(count > 1 for _, count in groups) or (
            not formed and 'streaming' not in decoder.variables and captures_any_method(decoder)):
        # No run scans, or a caller's capture of any method may keep what no scan stacks (a method's
        # non-array return, wherever its filter selects it): each layer runs as the plain stack runs it,
        # as a loop's passes do under such a capture (`looping`). A store or a cache holding its runs as
        # the scan reads them runs scanned whatever the capture.
        return None
    # A run whose every layer is frozen reads them where they lie, as a stage-local state's runs: past the
    # one decision above of whether the stack scans at all.
    view = dataclasses.replace(view, banked=formed)
    frozen = () if formed or span is not None else _frozen_staged(decoder, view)
    return (dataclasses.replace(view, staged=frozen) if frozen else view), whole


def _held_apart(decoder: CausalTransformer, span: tuple[int, int] | None):
    """A plain call over stacked weights or cache reads the corresponding layers. Skip the
    mapping when no collection needs it."""
    if (decoder.is_initializing() or pipeline_stages() > 1
            or (scanned() and not (captures_any_method(decoder) and not _fetched(decoder, span)))):
        return None
    staged = stored_by_stage(decoder.variables)
    # Ordinary per-layer weights and caches need no scan view. A residual walk can call this
    # boundary for every layer, so avoid rebuilding the full decoder's grouping for them.
    if not staged and not any((group := group_layers(name)) and len(group) > 1
                              for tree in decoder.variables.values() if isinstance(tree, Mapping)
                              for name in tree):
        return None
    view = _held_view(decoder, 1)
    formed = tuple(name for name in _formed(decoder, dataclasses.replace(view, staged=staged), decode=False)
                   if name not in staged)
    if not staged and not formed:
        return None
    return on_stored_layers(type(decoder).stack, view, staged, formed)


def _fetched(decoder: CausalTransformer, span: tuple[int, int] | None) -> bool:
    """Whether `decoder`'s call reads its weights a layer at a time from banks or a stream, which it scans
    whatever its caller captures (`_one_stage`)."""
    return 'streaming' in decoder.variables or 'params' in decoder.banked_collections(span)


def _formed(decoder: CausalTransformer, view: StackView, decode: bool) -> tuple[str, ...]:
    """Find collections already in scan layout. When opening a new cache in place, match the
    scan the decoder will run, even if another span of the loop already opened entries."""
    formed = [name for name, tree in decoder.variables.items()
              if name not in view.banked and name not in view.staged and isinstance(tree, Mapping)
              and view.formed(tree)]
    # The cache holds nothing of the view's runs yet, under their names or on their layers: another part's
    # entries (a loop's prelude opened before its block) are that part's.
    held = decoder.variables.get('cache', {})
    opening = (decode and 'cache' not in (*view.banked, *view.staged, *formed)
               and decoder.is_mutable_collection('cache') and not _fetched(decoder, None)
               and not on_host(decoder.variables.get('params', {})) and not captures_any_method(decoder)
               and not view.holds(held) and not view.formed(held))
    return (*view.banked, *formed, *(('cache',) if opening else ()))


def stack(decoder: CausalTransformer, x, *, train: bool, decode: bool, per_layer_input,
          attention_metadata=None, span: tuple[int, int] | None = None, prior_bank=None, kv_store=None):
    """Run the decoder layers in `span`, using the same checkpoint tree for plain, scanned and
    pipelined execution. Carry key and value publications in `kv_store` and write updates
    back after a mapped call. A loop's `prior_bank` supplies its cross-pass summaries or the
    current sub-block's anchored reads. Decode and stage initialization draw layers apart."""
    stored = (off_stages(decoder, type(decoder).stack, functools.partial(stage_view, decoder))
              or _held_apart(decoder, span))
    if stored is not None:
        return stored(decoder, x, train=train, decode=decode, per_layer_input=per_layer_input,
                      attention_metadata=attention_metadata, span=span, prior_bank=prior_bank,
                      kv_store=kv_store)
    if decoder.residual_in_fp32 and isinstance(x, Carried):
        x = x._replace(streams=x.streams.astype(at_least_fp32(x.streams.dtype)))
    elif decoder.residual_in_fp32:
        x = x.astype(at_least_fp32(x.dtype))
    stages = pipeline_stages()
    first, end = (0, decoder.num_layers) if span is None else span
    store = kv_store if kv_store is not None else ({} if decoder.provides else None)

    def unrolled():
        # Each layer run directly, in the stream's own dtype: no scan carries it.
        return run_stack(
            decoder.layers, decoder.block, decoder.specs,
            tuple((index, 1) for index in range(first, end)), x,
            train=train, decode=decode, kv_store=store,
            per_layer_input=per_layer_input, attention_metadata=attention_metadata, prior_bank=prior_bank)

    # A seeded initialization (PTQ's abstract annotation pass) reads the
    # supplied layout; the scan's init=True pass would draw over it first.
    if (decoder.is_initializing() and stages == 1 and not decode
            and not decoder.has_variable('params', f'layers_{first}')):
        drawn = _drawn_in_runs(decoder, x, (first, end), train=train, decode=decode,
                               per_layer_input=per_layer_input,
                               attention_metadata=attention_metadata, prior_bank=prior_bank, store=store)
        if drawn is not None:
            return drawn
    reading = isinstance(prior_bank, ReadBank)
    if decoder.is_initializing() or (stages == 1 and not reading and not scanned()):
        return unrolled()
    staged = stored_by_stage(decoder.variables)
    banked = () if staged else decoder.banked_collections(span)
    if 'params' not in banked:
        # A cache over weights no bank holds holds its runs as the scan reads them (`_formed`), whose names
        # a run of like layers may share.
        banked = tuple(name for name in banked if name != 'cache')
    held = decoder.variables.get('cache', {})
    if decode and 'params' in banked and not any(group_layers(name) for name in held):
        # A decode over a store banked by run that opens its cache opens it banked as `init_cache` does
        # (`decoder_cache._banked_runs`), each run's layers' under the run's name, as the run's scan
        # carries it; a cache handed in a layer at a time goes back so.
        banked = (*banked, 'cache')
    if stages == 1:
        if (chosen := _one_stage(decoder, staged, banked, first, end, span, decode, reading=reading)) is None:
            return unrolled()
        view, split = chosen
    else:
        if prior_bank is not None:
            raise LayoutRefused("a looped pass reads the bank its pass before left in every layer, which "
                                "a pipeline over the stage axis does not carry: run the loop on one stage")
        view, split = pipelined(decoder, x, stages, decode=decode, banked=banked, span=span)
    dtype = x.dtype if reading and not isinstance(x, Carried) else decoder.residual_dtype(
        x, train=train, decode=decode, per_layer_input=per_layer_input,
        attention_metadata=attention_metadata, first=first, kv_store=store)
    # A carried collapse stays fp32, as the reference keeps it.
    x = x._replace(streams=x.streams.astype(dtype)) if isinstance(x, Carried) else x.astype(dtype)
    run = nn.map_variables(stacked, mapped_collections=True, trans_in_fn=view.stack,
                           trans_out_fn=view.unstack, init=False, mutable=True)
    # The layers outside the run the stages repeat (none on one stage) run on every stage, as the
    # plain loop runs them, around the pipeline; a provider among them fills the store a later one
    # reads.

    def outside(x, first: int, last: int):
        return x if first == last else run_stack(
            decoder.layers, decoder.block, decoder.specs, tuple((index, 1) for index in range(first, last)),
            x,
            train=train, decode=False, kv_store=store, per_layer_input=per_layer_input,
            attention_metadata=attention_metadata)

    x = outside(x, 0, split.prefix)
    # One store across the layers around the run and the run's own: a loop's part's, passed in, or the
    # stack's own.
    x, left = run(decoder, view, x, train, decode, per_layer_input, attention_metadata, prior_bank, store)
    _taken_back(store, left)
    return outside(x, decoder.num_layers - split.suffix, decoder.num_layers)


def _drawn_in_runs(decoder: CausalTransformer, x, span: tuple[int, int], *, train: bool, decode: bool,
                   per_layer_input, attention_metadata, prior_bank, store):
    """An initialization's layers [first, end) drawn under one scan a run where they draw alike, a layer
    whose start is its own (DEX's heads and lambda_init, an adapter's own factors: `drawn_like`) apart and
    its run stacking it after; None where no run scans. Its providers write `store`, which the layers
    after the span read (a loop's next part)."""
    first, end = span
    drawn = tuple(decoder.drawn_like(index) for index in range(decoder.num_layers))
    groups = tuple((first + start, count)
                   for start, count in scan_groups(drawn[first:end], decoder.bank_layers))
    if not any(count > 1 for _, count in groups):
        return None
    view = StackView(groups)
    run = nn.map_variables(stacked, mapped_collections=True, trans_in_fn=view.stack,
                           trans_out_fn=view.unstack, init=True, mutable=True)
    x, left = run(decoder, view, x, train, decode, per_layer_input, attention_metadata, prior_bank, store)
    _taken_back(store, left)
    return x


@nn.compact
def stacked(decoder: CausalTransformer, view: StackView, x, train: bool, decode: bool, per_layer_input,
            attention_metadata=None, prior_bank=None, kv_store=None):
    """Run the mapped stack. Return the publications the transform made in its rebuilt store."""
    if view.stages == 1:
        store = kv_store if kv_store is not None else ({} if decoder.provides else None)
        return run_stack(
            decoder.layers, decoder.block, decoder.specs, view.groups, x,
            train=train, decode=decode, kv_store=store,
            per_layer_input=per_layer_input, attention_metadata=attention_metadata,
            banked='params' in view.banked, periods=view.periods, prior_bank=prior_bank), store
    return run_pipeline(
        decoder,
        view,
        x,
        lambda module: PipelineStage(block=module.block,
                                     specs=module.specs[view.offset:view.offset + view.per_stage],
                                     groups=view.groups, train=train, offset=view.offset, name='stages'),
        layered=per_layer_input,
        rows=attention_metadata,
    ), None


def _taken_back(store: dict | None, left: dict | None) -> None:
    """The publications a mapped run left (`stacked`), written back into the caller's `store`."""
    if store is not None and left is not None:
        store.update(left)


def pipelined(decoder: CausalTransformer, x, stages: int, *, decode: bool, banked: tuple[str, ...],
              span: tuple[int, int] | None) -> tuple[StackView, StageSplit]:
    """The view a pipeline over `stages` runs the stack's repeated run through, and how the stack
    splits around it (`split_stages`); `LayoutRefused` where the call or the store cannot pipeline."""
    if span is not None:
        raise LayoutRefused(f"a loop over layers {span} runs part of the stack, which a pipeline "
                            "over the stage axis cuts into stages of its own; run it on one stage")
    if decode:
        raise LayoutRefused(
            "decoding appends one token at a time to the cache, which no "
            "pipeline over the stage axis runs; decode outside jax.set_mesh")
    if banked:
        raise LayoutRefused(
            f"a pipeline over the stage axis stacks every stage's copy of a "
            f"layer, which a store already banked by run cannot be reshaped "
            f"into; {list(banked)} arrived banked. Place the weights per layer "
            f"for a pipeline, or run the stack whole")
    split = split_stages(decoder.specs, stages)
    hc = decoder.hyper_connections
    if hc is not None and hc.single_pass and any(
            spec.streams is not None
            for spec in decoder.specs[split.prefix:decoder.num_layers - split.suffix]):
        # The streams of the layers the stages repeat; a range the layers around them hold stays out.
        raise ValueError(
            "Single-Pass mHC carries each sublayer's collapse beside the streams, "
            "which the pipeline's microbatch buffers do not hold; run the stack whole")
    batch_axis = 1 if decoder.altup is not None else 0
    view = dataclasses.replace(
        stage_view(decoder, stages), microbatches=microbatch_count(x.shape[batch_axis]),
        # What enters the loop is read on every iteration; what the
        # loop creates (the routers' sowing) comes out per iteration.
        broadcast=tuple(name for name, tree in decoder.variables.items() if tree),
        staged=stored_by_stage(decoder.variables), batch_axis=batch_axis)
    return view, split


def one_stage_runs(decoder: CausalTransformer, first: int, end: int, *, banked: bool = False
                   ) -> tuple[tuple[tuple[int, int], ...], tuple[int, ...]]:
    """The runs layers [first, end) scan in on one stage and their periods (`run_period`), each part of a
    loop's apart (`CausalTransformer.loop_spans`, which a looped stack runs one at a time): by period over
    resident weights; the runs a store's banks hold where a step reads a layer at a time (banked,
    streamed, on the host), and like runs where a layer leaves what a later one reads (`provides`)."""
    periodic = scanned() and not (banked or decoder.provides or 'streaming' in decoder.variables
                                  or on_host(decoder.variables.get('params', {})))
    parts = [(max(start, first), min(stop, end)) for start, stop in decoder.loop_spans()
             if max(start, first) < min(stop, end)]
    groups = tuple((start + offset, count) for start, stop in parts for offset, count in (
        scan_groups(decoder.scan_keys[start:stop], periodic=True) if periodic
        else scan_groups(decoder.scan_keys[start:stop], decoder.bank_layers)))
    return groups, tuple(run_period(decoder.scan_keys, start, count) for start, count in groups)


def _held_view(decoder: CausalTransformer, stages: int) -> StackView:
    """The view a stage-local store held over `stages` stages was stacked under (`off_stages`): a pipeline's
    as the call in context stacks it, one stage's its scan's whatever the call runs, as a one-stage state
    is only ever stacked (`CausalTransformer.stage_sites`)."""
    from dew.nn.kernels import generation

    if stages > 1:
        return stage_view(decoder, stages)
    with generation.chosen(layer_scan="scanned"):
        return stage_view(decoder, 1)


def stage_view(decoder: CausalTransformer, stages: int) -> StackView:
    """How a pipeline over `stages` stacks the run of layers they repeat (`split_stages`): each stage's
    runs as a store `decoder` holds over as many stages holds them, read from the keys its staged
    collections hold (`stored_by_stage`: `layers_0_1` a run of two layers as a writer that scanned it
    stacked it, `layers_0_0` and `layers_1_1` a layer each as one that ran them unrolled), the stage's
    layers no collection holds a layer each, whichever the call in context runs: a store read as it was
    written. One view stacks every staged collection of a store (`StackView.stage_form`, by
    `StageLocal.staged`, `on_stored_layers` and the stack's own placement alike), so the collections' keys
    name the same runs, each holding all or some of them. Else as the call in context runs them, its
    scan's runs from the store's rows (`scan_keys`) or a layer each. One stage's its scan's."""
    if stages == 1:
        groups, periods = one_stage_runs(decoder, 0, decoder.num_layers)
        return StackView(groups, periods=periods)
    split = split_stages(decoder.specs, stages)
    start, count = split.prefix, split.per_stage
    held = (stored_by_stage(decoder.variables)
            if decoder.scope is not None and stage_count(decoder.variables) == stages else ())
    runs = dict({(run.start, len(run)) for name in held for key in decoder.variables[name]['stages']
                 if (run := group_layers(key)) is not None})
    if runs:
        groups, index = [], 0
        while index < count:
            groups.append((index, runs.get(index, 1)))
            index += groups[-1][1]
        return StackView(tuple(groups), stages=stages, offset=start)
    groups = (scan_groups(decoder.scan_keys[start:start + count], decoder.bank_layers) if scanned()
              else tuple((index, 1) for index in range(count)))
    return StackView(groups, stages=stages, offset=start)
