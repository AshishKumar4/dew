"""What a causal transformer refuses to run (`CausalTransformer.mixed_admission_refusal` and its kin): a
serving step's mixed call, a generation loop, a prompt split into pieces, and a packed row's cached call,
each read off its layers' mixers and its stack's fields."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from .decoder_predictions import prediction_kind

if TYPE_CHECKING:
    from ..mixer_base import MixerBase, MixerContext
    from .causal_transformer import CausalTransformer


def mixed_admission(decoder: CausalTransformer) -> str | None:
    """A cache rebuilt per request, a reader beyond the token, a context
    read beside the tokens, or a layer whose mixer, over the context it is
    built with, would not run the mixed call as the separate calls would
    (`MixerBase.mixed_refusal`)."""
    position = decoder.cache_rebuild_position
    if position is not None:
        return (f'LongRoPE crossing position {position} requires separate admission so each '
                'request keeps its own table and rebuild history')
    if decoder.cross_attention is not None:
        return ("cross-attention reads each row's own context, which the mixed call's one row of "
                "every slot's tokens does not seat")
    if decoder.engram is not None:
        return ("an n-gram reads the tokens before each in its row, which the mixed call's row of every "
                "slot's tokens holds apart")
    return _convolved(decoder, "a short convolution's history is its row's, which the mixed call's row "
                               "of every slot's tokens holds apart") or _layer(
        decoder, lambda mixer, context: mixer.mixed_refusal(context))


def _convolved(decoder: CausalTransformer, why: str) -> str | None:
    """"layer i: `why`" for the first layer whose kind convolves its mixer's or its feed-forward's output
    (`LayerKind.mixer_conv`, `LayerKind.feedforward_conv`), or None."""
    for index, kind in enumerate(decoder.per_layer_types):
        held = decoder.kind_of(kind)
        if held.mixer_conv is not None or held.feedforward_conv is not None:
            return f"layer {index}: {why}"
    return None


def generation(decoder: CausalTransformer) -> str | None:
    """Why a generation loop cannot continue the decoder's rows, or None
    (`dew.nn.protocols.Generating`): its sparse layers' mixture, or a mixer one of its layers builds (a
    trunk layer's, then a prediction depth's or the drafter's, the model's own where its kind names none),
    that refuses it (`Mixture.generation_refusal`, `MixerBase.generation_refusal`). A mixer no layer builds
    refuses nothing."""
    refusal = None if decoder.mixture is None else decoder.mixture.generation_refusal()
    depths = [*([prediction_kind(decoder, decoder.per_layer_types)] if decoder.num_nextn_predict_layers
                else []), *([] if decoder.dspark is None else [decoder.dspark.layer_type])]
    return refusal or _layer(decoder, lambda mixer, _: mixer.generation_refusal()) or next(
        (why for kind in depths
         if (why := (decoder.kind_of(kind).mixer or decoder.layer_mixer).generation_refusal()) is not None),
        None)


def split_prefill(decoder: CausalTransformer) -> str | None:
    """A cache rebuilt per request from its whole prompt, or a loop's shared cache that a later
    pass rewrites, whose earlier tokens hold the last pass's keys: a prompt's later piece would
    read those where its whole prefill reads each pass's own. One pass, or a block whose layers
    keep no cache (`MixerBase.keeps_cache`), rewrites nothing."""
    position = decoder.cache_rebuild_position
    if position is not None:
        return (f'LongRoPE crossing position {position} rebuilds a request\'s cache from its whole '
                'prompt; serve it with whole-prompt dense admission')
    loop = decoder.loop
    blocks = ((0, decoder.num_layers),) if loop is None else loop.schedule(decoder.num_layers)
    rewritten = any((decoder.kind_of(kind).mixer or decoder.layer_mixer).keeps_cache
                    for first, end in blocks for kind in decoder.per_layer_types[first:end])
    if loop is not None and loop.shared_cache and loop.steps > 1 and rewritten:
        return ("a loop's shared cache holds only the last pass's keys of the tokens before a "
                "call, where the whole prompt's prefill reads each pass's own; keep a cache a "
                "pass (Loop.shared_cache=False, Dory's recurrent_kv_cache_mode 'per_loop') for "
                "chunked prefill or prefix reuse")
    return None


def packed_cache(decoder: CausalTransformer) -> str | None:
    """Why a cached call of several documents a row would read them together, or None: each layer reads its
    own document's keys over its cache (`MixerBase.packed_cache_refusal`, `dew.nn.kv_cache.DOCUMENTS`), a
    call's documents numbered from 1, its first continuing its row's last (`dew.layout.Coordinates.starts`),
    its padding cached never; a step naming none reads every key its row holds. Engram's cached lookback
    reads the n-grams before a token by place, across a document's start."""
    if decoder.engram is not None:
        return "Engram's n-gram lookback, which reads across a cached row's documents"
    return _layer(decoder, lambda mixer, _: mixer.packed_cache_refusal())


def forked(decoder: CausalTransformer, train: bool = False, *, joint: bool = False) -> str | None:
    """Why a call over forks (`dew.layout.Forks`) would not compute each document over its ancestors as its
    own row does, or None (`dew.nn.protocols.ForkedCalls`): a bidirectional decoder, whose shared prefix
    reads each branch's tokens; in training, dropout, which draws each row's masks apart where a shared
    prefix draws them once; its mixture's block routing or capacity (`Mixture.fork_refusal`), or a layer
    whose mixer reads no forks (`MixerBase.fork_refusal`); or a loop whose exit gate pools a row's tokens
    (`Loop.exit_by`), which would leave a shared prefix's out. Attention, the recurrent mixers, the in-context
    memories, engram's n-gram hashes (over each chain, `dew.nn.engram._forked_lookback`) and tokenwise
    layers read each document from its ancestors alone; a learned position embedding reads the places forks
    give each token; cross-attention reads each tree's own context (`Forks.trees`), a context a tree."""
    if not decoder.causal:
        return "a bidirectional decoder reads each token's later tokens, which a fork's branches hold apart"
    # A joint tree is one row, its masks drawn once for it as its own row draws them (`Forks.joint`).
    if train and not joint and (decoder.dropout_rate or decoder.embedding_dropout_rate
                                or decoder.attention_dropout_rate):
        return "dropout draws each row's masks apart, which a shared prefix draws once"
    if decoder.loop is not None and decoder.loop.exit_gate and decoder.loop.exit_by == "row":
        return ("its loop's exit gate pools each row's tokens (Loop.exit_by='row'), of which a document that "
                "continues another holds its own alone: exit by token there (Loop.exit_by='token')")
    if decoder.mixture is not None and (refusal := decoder.mixture.fork_refusal()) is not None:
        return refusal
    return _convolved(decoder, "a short convolution reads each document's own inputs, none of a fork's "
                               "parent's") or _layer(decoder, lambda mixer, _: mixer.fork_refusal())


def prefix_sharing(decoder: CausalTransformer, train: bool = False) -> str | None:
    """Why rows that begin alike should not be packed over their shared prefixes, or None
    (`dew.nn.protocols.ForkedCalls.prefix_sharing_refusal`): a call over forks the decoder would not compute
    as each document's own row does (`forked`), or a layer that computes one at more work than the rows
    laid whole (`MixerBase.fork_sharing_refusal`: an in-context memory off its shared recurrence, its own
    configuration's or under a wrapper whose products are not linear)."""
    if (refusal := forked(decoder, train)) is not None:
        return refusal
    linear = _keeps_products_linear(decoder, train)
    return _layer(decoder, lambda mixer, _: mixer.fork_sharing_refusal(linear))


def _keeps_products_linear(decoder: CausalTransformer, train: bool) -> bool:
    """Whether every wrapper of the decoder's products keeps them linear in a call, a training one where
    `train` (`dew.registry.Wrapper.keeps_products_linear`): its wrapper classes' records
    (`dew.registry.wrapper_layers`) and the quantization a served model computes under, which records no
    wrapper class (`dew.quantization.QuantizedClass`)."""
    from dew.quantization import QuantizedClass
    from dew.registry import wrapper_layers

    wrappers = [layer._dew_wrapper() for layer in wrapper_layers(type(decoder))[1]]
    if isinstance(decoder, QuantizedClass):
        wrappers.append(type(decoder)._dew_quantization)
    return all(wrapper.keeps_products_linear(train) for wrapper in wrappers)


def _layer(decoder: CausalTransformer, refused: Callable[[MixerBase, MixerContext], str | None]
           ) -> str | None:
    """The first of the decoder's layers whose mixer, over the context it is built with, `refused`
    (`CausalTransformer.layer_mixers`), as "layer i: why", or None."""
    for index, (mixer, context) in enumerate(decoder.layer_mixers()):
        if (refusal := refused(mixer, context)) is not None:
            return f"layer {index}: {refusal}"
    return None
