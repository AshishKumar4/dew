"""A `CausalTransformer`'s multi-token prediction depths: the depths it builds (`depths`), the
mixer kind they mirror (`prediction_kind`), their shifted states over a whole sequence, and
one unshifted step a draft chains; and where a decode's store stacks like depths, each a row of one
run (`depth_sites`). The decoder's methods of these names read them here, within its scope."""

from __future__ import annotations

import functools
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn

from dew.batch import Variables, merge
from dew.layout import Coordinates, coordinates as build_coordinates, shifted_span
from dew.nn.inspection import current_positions, watched_positions

from ..inputs import AttentionMetadata, PredictionPhase
from ..kv_cache import CacheSpec, cache_at_layer, cache_from_layer, stacked_spec
from ..mixers.mlp import MLPMixer
from ..scoped import read_over
from . import decoder_stages
from .decoder_block import BlockWiring, MTPBlock
from .decoder_cache import named_caches
from .decoder_stack import DecoderBank, StackView
from .embeddings import prepared_embeddings
from .layer_names import DEPTHS, Depth, LoopDepth, group_name, placements
from .layer_plan import ResolvedKind

if TYPE_CHECKING:
    from .causal_transformer import CausalTransformer

def depths(decoder: CausalTransformer, types: Sequence[str], kinds: dict[str, ResolvedKind], mixer_spec,
           gated_mlp, routed, wiring: BlockWiring) -> list[MTPBlock]:
    """The multi-token prediction depths the decoder builds in its setup."""
    if not decoder.num_nextn_predict_layers:
        return []
    # Prediction depths mirror whole-sequence hidden states (`prediction_kind`); the feed-forward
    # routes like the last layer's (GLM 4.5 ships its depth with the trunk's experts), else dense.
    mtp_type = prediction_kind(decoder, types)
    prediction_mixer = kinds[mtp_type].mixer or mixer_spec
    if decoder.index_share_for_mtp_iteration and not prediction_mixer.shares_prediction_index:
        raise ValueError("index_share_for_mtp_iteration requires a prediction mixer that shares its "
                         "index (`MixerBase.shares_prediction_index`): a k-pool, or a kind composing one")
    mtp_mixer = prediction_mixer.build(decoder.mixer_context(
        kinds[mtp_type], mtp_type, kv_shared=False))
    widths = decoder.mlp_widths
    feeding = decoder.mtp_feedforward_type
    feeder = None if feeding is None else decoder.kind_of(feeding).mixer
    if feeding is not None and not isinstance(feeder, MLPMixer):
        raise ValueError(f"mtp_feedforward_type {feeding!r} builds its feed-forward from an MLPMixer, "
                         f"and the kind's mixer is {type(feeder).__name__}")
    mtp_feedforward = (
        feeder.feedforward(decoder.mixer_context(decoder.kind_of(feeding), feeding, kv_shared=False))
        if isinstance(feeder, MLPMixer) and feeding is not None else
        routed if routed is not None and decoder.num_layers - 1 in decoder.sparse_layers else
        None if widths[-1] == 0 else
        # The last layer's width: the one width of every model with
        # depths, since the widths that vary are Gemma 3n's alone.
        functools.partial(gated_mlp, hidden_features=widths[-1]))
    return [
        MTPBlock(
            mixer=mtp_mixer, feedforward=mtp_feedforward,
            emb_features=decoder.emb_features,
            hyper_connections=decoder.mtp_hyper_connections,
            normed=decoder.mtp_final_norm,
            norm_eps=decoder.norm_eps,
            scale_offset=decoder.scale_offset,
            scale_after_cast=decoder.scale_after_cast,
            wiring=wiring,
            dropout_rate=decoder.dropout_rate,
            remat=decoder.remat,
            dtype=decoder.dtype, precision=decoder.precision, name=f'mtp_{depth}')
        for depth in range(decoder.num_nextn_predict_layers)]


def _depth_view(count: int) -> StackView:
    """How a store stacks `count` like depths: one run of them, `mtp_0_3`."""
    return StackView(((0, count),), prefixes=(DEPTHS,))


def _stacked(variables: Mapping, count: int) -> bool:
    """Whether a collection of `variables` holds a decoder's `count` depths stacked: its parameters, or a
    frozen base alone, whose adapter's factors leave the depths be."""
    return count > 1 and any(group_name(0, count, DEPTHS) in tree.get('stages', {})
                             for tree in variables.values() if isinstance(tree, Mapping))


def depth_sites(decoder: CausalTransformer, store: Variables, stages: int) -> tuple[DecoderBank, ...]:
    """Where `store` holds the decoder's prediction depths stacked by stage, or is to, being laid out for a
    decode (`decoder_stages.DECODED`): a block's drafts and a reseed then run one depth's program for them all
    (`DecodeOps.stacked`). None for a single depth, for depths a collection holds unlike (one of them left
    unquantized) or not whole, or an adapter scales or targets unlike (`CausalTransformer.depth_like`), and
    for a store no decode reads, whose depths each run apart."""
    count = decoder.num_nextn_predict_layers
    if stages != 1 or count < 2:
        return ()
    stacked = (DecoderBank((), _depth_view(count)),)
    if _stacked(store, count):
        return stacked
    if not decoder_stages.DECODED.get() or not _alike(store, count):
        return ()
    ways = read_over(decoder, store, lambda bound: tuple(map(bound.depth_like, range(count))))
    return stacked if len(set(ways)) == 1 else ()


def _alike(store: Variables, count: int) -> bool:
    """Whether `store` holds `count` depths, and each of its collections all of them alike, to a leaf's shape,
    dtype and placement (`placements`), or none."""
    found = False
    for tree in store.values():
        names = [name for depth in range(count)
                 if isinstance(tree, Mapping) and (name := f'{DEPTHS}{depth}') in tree]
        held = [jax.tree.map(lambda leaf: (np.shape(leaf), leaf.dtype, *placements(leaf)), tree[name])
                for name in names]
        if held and (len(held) != count or any(other != held[0] for other in held)):
            return False
        found = found or bool(held)
    return found


def _at_depth[Result](decoder: CausalTransformer, depth: Depth,
                      run: Callable[[MTPBlock], Result]) -> Result:
    """`run` of the prediction depth `depth`: its own module, or where the store holds the depths stacked
    (`depth_sites`), a module reading that depth's rows of them, its keys and values read and written where
    their bank holds them (`kv_cache.cache_at_layer`). An index a loop counts its depths by picks one of
    depths stacked alone."""
    count = len(decoder.mtp)
    if not _stacked(decoder.variables, count):
        assert isinstance(depth, int), "depths held apart are each named as the program traces"
        return run(decoder.mtp[depth])
    name, member = group_name(0, count, DEPTHS), depth if isinstance(depth, int) else 0
    at, hosted = depth if isinstance(depth, LoopDepth) else (depth, None)
    own = f'{DEPTHS}{member}'
    holding = tuple(collection for collection, tree in decoder.variables.items()
                    if name in tree or name in tree.get('stages', {}))

    def entered(variables):
        inside = {}
        for collection, held in variables.items():
            tree = dict(held)
            if name in tree:
                tree[own] = cache_at_layer(tree[name], at, hosted=hosted)
            else:
                rows = jax.tree.map(lambda leaf: jax.lax.dynamic_index_in_dim(leaf[0], at, keepdims=False),
                                    tree['stages'][name])
                # What the store holds of a depth apart from its row, an adapter's factors, is that depth's.
                tree[own] = merge(tree[own], rows) if own in tree else rows
            inside[collection] = tree
        return inside

    def left(variables):
        outside = {collection: {key: value for key, value in tree.items() if key != own}
                   for collection, tree in variables.items()}
        for collection, tree in variables.items():
            if name in tree:
                outside[collection][name] = cache_from_layer(tree[name], tree[own], at)
        return outside

    return nn.map_variables(lambda module: run(module.mtp[member]), holding, trans_in_fn=entered,
                            trans_out_fn=left, init=False, mutable=True)(decoder)


def depth_caches(decoder: CausalTransformer, rows: int) -> CacheSpec:
    """The depths' decode caches for `rows` rows, stacked as the store stacks the depths (`depth_sites`)."""
    count = len(decoder.mtp)
    if not _stacked(decoder.variables, count):
        return named_caches(decoder.mtp, rows)
    held = _at_depth(decoder, 0, lambda block: block.cache_spec(rows))
    return _depth_view(count).scan_form({f'{DEPTHS}{depth}': held for depth in range(count)},
                                        stacked_spec) if held else {}


def depth_states(decoder: CausalTransformer, hidden, tokens, train: bool = False, input_embeddings=None,
                 image_groups=None, block_groups=None, rotary_positions=None,
                 coordinates: Coordinates | None = None, conditioning: Mapping[str, jax.Array] | None = None):
    """Return one final-normed state array per shifted prediction depth.

    Each depth combines the preceding hidden state with the next token's embedding, including any media
    replacement, and uses the next token's positions. A pair counts only when both of its positions are
    valid and belong to the same packed document, so padded positions in between never become keys; a
    watched depth's summary reads the positions its caller names (`watched_positions`) carried alike. A
    sequence no longer than the number of depths raises `ValueError`. The depths keep no
    cross-attention: `hidden`, the trunk's states, already read the call's `conditioning`, which they
    take as the trunk does and leave unread.
    """
    del conditioning
    if decoder.mtp and tokens.shape[1] <= len(decoder.mtp):
        raise ValueError("prediction depths need a sequence longer than their depth count")
    documents, given, given_valid = ((None, None, None) if coordinates is None else
                                     (coordinates.segments, coordinates.positions, coordinates.valid))
    embeds = prepared_embeddings(decoder.stream_embeddings(tokens), input_embeddings)
    # A depth restricts its keys only where the caller's validity or a document boundary does. With
    # neither, every shifted pair is real, and no validity says that: an all-true array would make the
    # depth build a mask and drop off the fused kernel.
    valid = None
    if documents is not None or given_valid is not None:
        valid = jnp.ones(tokens.shape, bool) if given_valid is None else given_valid
    states = []
    named = held if (held := current_positions()) is not None and held.shape == hidden.shape[:2] else None
    for depth in range(1, len(decoder.mtp) + 1):
        within = None if documents is None else documents[:, depth - 1:]
        if valid is not None:
            valid = shifted_span(valid.shape, 1, valid=valid, segments=within)
        named = None if named is None else shifted_span(named.shape, 1, valid=named, segments=within)
        segments, places = (None if field is None else field[:, depth:] for field in (documents, given))
        metadata = AttentionMetadata(
            # Cross-document pairs leave holes even when the token rows were right-padded.
            coordinates=None if coordinates is None else build_coordinates(
                (hidden.shape[0], hidden.shape[1] - 1), segments=segments, valid=valid, positions=places,
                max_segments=coordinates.max_segments),
            image_groups=None if image_groups is None else image_groups[:, depth:],
            block_groups=None if block_groups is None else block_groups[:, depth:],
            rotary_positions=None if rotary_positions is None else rotary_positions[:, depth:])
        with watched_positions(named):
            hidden = _at_depth(decoder, depth - 1, functools.partial(
                MTPBlock.__call__, hidden=hidden[:, :-1], embeds=embeds[:, depth:], train=train,
                attention_metadata=metadata))
        states.append(hidden)
    return states


def depth_step(decoder: CausalTransformer, hidden, tokens, *, depth: Depth = 0,
               input_embeddings=None, rotary_positions=None, decode: bool = False,
               prediction_phase: PredictionPhase = "ordinary", coordinates: Coordinates | None = None):
    """Run one unshifted prediction step, optionally appending to the depth's own KV cache.

    Call `init_mtp_cache` before cached steps. `hidden` is the target
    model's preceding state, and `tokens` or `input_embeddings` give the
    candidate next token, as in vLLM's Qwen3_5MultiTokenPredictor. Returns
    the step's logits and hidden state; a chained draft's next step reads
    that state in place of the target's. With
    `index_share_for_mtp_iteration`, a cached "extend" step publishes its
    index selections and a "draft" step reuses them, while "ordinary"
    always recomputes them. Its tokens are laid out by their `coordinates`. `depth` may be a loop's over
    depths the store holds stacked (`depth_sites`).
    """
    if prediction_phase not in ("ordinary", "extend", "draft"):
        raise ValueError("prediction_phase must be ordinary, extend or draft")
    if isinstance(depth, int) and not 0 <= depth < len(decoder.mtp):
        raise ValueError("prediction depth is outside the model's configured depths")
    embeds = decoder.stream_embeddings(tokens) if input_embeddings is None else input_embeddings
    state, prediction = _at_depth(decoder, depth, lambda block: block.states(
        hidden, embeds, decode=decode,
        prediction_phase=prediction_phase if decoder.index_share_for_mtp_iteration else "ordinary",
        attention_metadata=AttentionMetadata(coordinates=coordinates, rotary_positions=rotary_positions)))
    return decoder.logits_from_hidden(state), prediction


def prediction_kind(decoder: CausalTransformer, types: Sequence[str]) -> str:
    """A prediction depth's mixer kind: `mtp_layer_type`, else the one a depth takes unstated
    (`unstated_prediction_kind`)."""
    return decoder.mtp_layer_type or unstated_prediction_kind(types)


def unstated_prediction_kind(types: Sequence[str]) -> str:
    """The mixer kind a prediction depth over layers of `types` takes where none is stated: full attention
    where a layer is of it, else the first layer's."""
    return 'full_attention' if 'full_attention' in types else types[0]
