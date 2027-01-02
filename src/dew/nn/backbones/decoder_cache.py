"""A decoder's decode cache as its holders state it (`dew.nn.kv_cache.HoldsCache`), laid out as its stack
keeps it, with no forward traced (`CausalTransformer.init_cache`).

Each layer's cache sits under the layer's name; a store banked by run keeps each run's layers' stacked
under the run's name, as a decode over the bank reads them (`StackView`); so does a stack that scans its
runs on one stage, whatever store its weights are held in, a periodic run's by position of its period
(`layers_0_7/layers_1`), as its scan reads them; a loop's passes keep theirs under the names their views
store them by (`looping.pass_entries`); and the decoder's own holders sit beside them: its cursor of
learned positions and its engram's history. The prediction depths' caches and
the block drafter's are apart (`named_caches`), each opened by its own method, as a decode opens them where
it runs them.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

from flax import linen as nn

from ..kv_cache import CacheSpec, cache_of, stacked_spec
from ..kv_rings import later_cache_of
from ..rope import LongRopeScaling
from ..sharding import pipeline_stages
from . import decoder_stages
from .decoder_stack import StackView, stored_by_stage, weights_on_host
from .looping import pass_entries

if TYPE_CHECKING:
    from .causal_transformer import CausalTransformer


def trunk_cache(model: CausalTransformer, rows: int) -> CacheSpec:
    """`model`'s trunk's decode cache for `rows` rows: its layers', its loop's passes' (a later pass's
    layer's its own there, `kv_rings.later_cache_of`) and its own holders' (the module doc)."""
    storage = model.variables
    staged = stored_by_stage(storage)
    banked = not staged and pipeline_stages() == 1 and 'params' in model.banked_collections()
    if banked:
        layout = StackView(model.groups)
    elif (decoder_stages.scanned(model) and pipeline_stages() == 1 and "streaming" not in storage
            and not weights_on_host(storage)):
        layout = decoder_stages.resident_view(model, decode=True)
    else:
        layout = StackView.plain(0, model.num_layers)
    of = functools.partial(_layer_caches, model, rows, layout, banked=banked, staged=bool(staged))
    layers = of(cache_of)
    loop = model.loop
    later = layers if loop is None or loop.pass_kv_window is None else of(later_cache_of)
    start, end = (0, model.num_layers) if loop is None else loop.span(model.num_layers)
    runs = layout.groups
    entries = [(first, first, count) for first, count in runs]
    entries += [] if loop is None else pass_entries(loop, model.num_layers, runs)
    periods = dict(zip(runs, layout.periods, strict=True)) if layout.periods else {}
    view = StackView(tuple((stored, count) for stored, _, count in entries),
                     periods=tuple(periods.get((first, count)) for _, first, count in entries))
    # A later pass's block entries (stored past the stack's own, of the block's layers): its layers' there; a
    # prelude lap's (`Loop.prelude`, of layers before the block) a first pass's, as the lap runs them.
    held_by = {(stored, first): later if stored != first and start <= first < end else layers
               for stored, first, _ in entries}
    spec = view.scan_form({f'layers_{stored + offset}': held for stored, first, count in entries
                           for offset in range(count) if (held := held_by[stored, first][first + offset])},
                          stacked_spec)
    if model.position_embedding == 'learned':
        spec['decode_cursor'] = model.decode_cursor.cache_spec(rows)
    if model.engram is not None:
        spec['engram_hashes'] = model.engram_hashes.cache_spec(rows)
    return spec


def _layer_caches(model: CausalTransformer, rows: int, layout: StackView,
                  of: Callable[[nn.Module, int], CacheSpec], *, banked: bool, staged: bool
                  ) -> list[CacheSpec]:
    """Each of `model`'s layers' decode cache for `rows` rows as `of` reads it (`cache_of`,
    `later_cache_of`): a bank's first holder's for each of its layers, bound alone, whose metadata describes
    every row of the bank; a stage's layers' each bound to its shapes; else each layer's own."""
    if banked:
        return [spec for (first, count), shapes in zip(layout.groups, model.layer_shapes(), strict=True)
                for spec in [of(model.layers[first].clone(parent=None).bind(shapes), rows)] * count]
    if staged:
        shapes = model.layer_shapes(range(model.num_layers))
        return [of(layer.clone(parent=None).bind(shape), rows)
                for layer, shape in zip(model.layers, shapes, strict=True)]
    return [of(layer, rows) for layer in model.layers]


def named_caches(holders: Sequence[nn.Module], rows: int) -> CacheSpec:
    """The decode caches of a decoder's `holders` kept apart from its trunk's, its prediction depths' or its
    block drafter's stages', for `rows` rows, each under its holder's name."""
    return {name: held for holder in holders if (name := holder.name) and (held := holder.cache_spec(rows))}


def rebuild_position(decoder: CausalTransformer) -> int | None:
    """Where LongRoPE's factors switch from short to long, past which cached keys go stale: the
    original length of every trunk layer's LongRoPE, its kind's or the model's (`kind_of`), None
    where no layer takes LongRoPE. Kinds that switch at different lengths are refused, since a cache
    rebuilds at one."""
    originals = {kind.rope_scaling.original_max_position_embeddings
                 for kind in map(decoder.kind_of, set(decoder.per_layer_types))
                 if isinstance(kind.rope_scaling, LongRopeScaling)}
    if len(originals) > 1:
        raise ValueError(f"layer kinds switch LongRoPE's factors at {sorted(originals)} tokens; a cache "
                         "rebuilds its keys at one")
    return next(iter(originals), None)
