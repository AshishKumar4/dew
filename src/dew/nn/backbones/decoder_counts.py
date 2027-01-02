"""A causal transformer's work counts (`CausalTransformer.model_flops` and its kin): its layers' and its
root's FLOPs over real rows, its head's, its prediction depths', and how many rows each of its matrices
reads, from the same block factories its setup builds."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np

from ..attention_residuals import DepthAttention
from ..expert_parameters import expert_kernel
from ..flops import MissingFlopsCount, counted_flops, parameter_flops, projection_flops
from ..gemma3n import AltUpLayer
from ..hyper_connections import stream_head
from ..norms import NormSite
from ..pass_rules import ResidualReads, residual_reads, transition_bottleneck, write_gate_rank, write_sites
from ..protocols import AttendsPassWindow, ReadsReference
from .decoder_block import gate_flops
from .layer_names import group_layers, layer_index

if TYPE_CHECKING:
    import flax.linen as nn

    from .causal_transformer import CausalTransformer

    Counter = Callable[[nn.Module, np.ndarray], float]


def model_flops(decoder: CausalTransformer, lengths) -> float:
    """Real-row hidden-state work, summing the same block factories as setup."""
    return (_layer_flops(decoder, lengths, counted_flops)
            + _root_flops(decoder, lengths, DepthAttention.depth_flops)
            + _message_flops(decoder, lengths, trained=False) + _walked_reads(decoder, lengths)
            + later_pass_flops(decoder, lengths))


def trained_flops(decoder: CausalTransformer, lengths) -> float:
    """Learned matrices' work, apart from attention's and a state's that no parameter does."""
    return (_layer_flops(decoder, lengths, parameter_flops)
            + _root_flops(decoder, lengths, DepthAttention.depth_parameter_flops)
            + _message_flops(decoder, lengths, trained=True) + _walked_reads(decoder, lengths, trained=True))


def read_flops(model, lengths, evaluations: int, features: int | None = None, *, trained=False,
               streams: int = 1, own_time: bool = False) -> float:
    """`evaluations` later evaluations' residual reads (`pass_rules.ResidualReads`) of a looped `model` (a
    decoder, a DiT, a U-Net's middle stage): each layer's scores of its sources against its query, a
    `features`-wide product a source (the model's `emb_features` where None), as a depth read's are counted
    (`DepthAttention.depth_parameter_flops`); their weighted sums are elementwise. Each of the block's
    `streams` residual streams reads alike (`block_streams`); a write controller's tables at every row where
    each row or token reads at a time of its own (`own_time`, a refinement term's query), else one mixture of
    them, the time the call shares (a pass's, a teacher's continuation's). Zero for any other loop."""
    loop, reads = model.loop, residual_reads(model.loop)
    if reads is None or evaluations < 1:
        return 0.0
    span, width = loop.span(model.num_layers), model.emb_features if features is None else features
    # Each read as its site counts it (a layer's, and its feed-forward's under `sublayers`), its sources'
    # scores and its adapter's projections.
    site = DepthAttention(width, rows=reads.read_at.rows, adapter_rank=reads.adapter_rank, parent=None)
    counts = reads.read_sources(span)
    columns = sum(site.read_columns(count) for count in counts)
    lanes = reads.memory_lanes
    mixed = lanes > 1  # one lane is read whole and mixes with no other: its write rate alone
    # The loop's own, once a pass: input and update gate, then lane readout, write rates and mixing logits.
    columns += 2 * reads.step_gate + lanes * (1 + mixed * (1 + lanes))
    if not trained and mixed:
        columns += lanes * (1 + lanes)  # read and mix values using the computed weights
    flops = projection_flops(lengths, width, columns) + core_flops(reads, span, lengths, width)
    if reads.identity_keys:
        # Each read's identity scores: its token's rows weighing each row's scores of its sources' keys.
        flops += projection_flops(lengths, reads.read_at.rows, sum(counts))
    if reads.pass_transition:
        bottleneck = transition_bottleneck(width, reads.transition_rank)
        flops += (projection_flops(lengths, 2 * width, 5 * bottleneck)
                  + 2 * projection_flops(lengths, bottleneck, width))
    write_flops = 0.0
    if reads.write_control:
        # Each site's controller contracts its knots' tables a token apart: a pass's or a scalar time's one
        # mixture of them, a row's or a token's own time every row of them (`weighed_rows`).
        knots = reads.read_at.rows if own_time else 1
        for site in write_sites(model, span):
            gate_r = write_gate_rank(site.heads, site.width)
            total_dim = site.heads * site.width
            write_flops += knots * (projection_flops(lengths, 3 * site.heads, site.heads + gate_r)
                                    + 2 * projection_flops(lengths, total_dim, gate_r))
    return evaluations * (streams * flops + write_flops)


def first_read_flops(model, lengths, features: int | None = None, *, streams: int = 1) -> float:
    """A looped `model`'s first pass's reads (`read_flops`' arguments): its core read where its residual
    reads hold one (`core_flops`), the first pass reading nothing else."""
    loop, reads = model.loop, residual_reads(model.loop)
    if reads is None:
        return 0.0
    width = model.emb_features if features is None else features
    return streams * core_flops(reads, loop.span(model.num_layers), lengths, width)


def core_flops(reads: ResidualReads, span: tuple[int, int], lengths, width: int) -> float:
    """A pass's core read's work (`ResidualReads.core_read`, none without it): its scores of its sources, and
    of their keys where its reads hold keys; its weighted sum is elementwise."""
    if not reads.core_read:
        return 0.0
    sources = len(reads.core_starts(span))
    keyed = projection_flops(lengths, reads.read_at.rows, sources) if reads.identity_keys else 0.0
    return projection_flops(lengths, width, sources) + keyed


def block_streams(decoder: CausalTransformer) -> int:
    """The residual streams a decoder's loop reads over: hyper-connections' every one where they span the
    whole stack (`hc_layers` None, which residual reads take beside them), each read's products run on each
    (`pass_rules.over_streams`); one otherwise."""
    hc = decoder.hyper_connections
    return hc.hc_mult if hc is not None and hc.hc_layers is None else 1


def stack_exits(decoder: CausalTransformer) -> int:
    """How many times a training call collapses its stack's streams to the residual a head or a gate reads
    (`CausalTransformer.exit_states`): for the head once; in a loop under an exit gate, for the last pass's
    gate (`looping._final_gate`); and for each earlier pass that exits (`Loop.exiting_passes`, its exits
    collected), for its output and, where the gate reads the block (`Loop.exit_at='block'`), for its gate
    apart (`_Passes.exit_of`)."""
    loop = decoder.loop
    if loop is None:
        return 1
    gates_block = loop.exit_gate and loop.exit_at == "block"
    return 1 + int(loop.exit_gate) + loop.exiting_passes * (1 + int(gates_block))


def refined_flops(decoder: CausalTransformer, lengths, *, own_time: bool = False) -> float:
    """One later evaluation of a residual-read loop's block (`CausalTransformer.refined`): its layers' work
    and their reads', and its attention's beyond the call's count where it reads its first pass's keys
    (`pass_window_flops`), the prelude and the coda none of it, its time a row's or a token's own where
    `own_time`."""
    assert decoder.loop is not None
    first, end = decoder.loop.span(decoder.num_layers)
    return (sum(layer_counts(decoder.clone(loop=None), lengths, counted_flops)[first:end])
            + sum(pass_window_flops(decoder, lengths, index) for index in range(first, end))
            + read_flops(decoder, lengths, 1, streams=block_streams(decoder), own_time=own_time)
            + _router_changes(decoder, lengths) + differential_flops(decoder, lengths))


def _router_changes(decoder: CausalTransformer, lengths) -> float:
    """A refined evaluation's routers' changes by pass (`Loop.router_deltas`): each of the block's sparse
    layers' tokens scores its rows of the router's changes (`moe.Router.pass_delta`), each token reading
    its own time's rows; a walk's pass reads its rows alike over its tokens, one change of the router's
    kernel and no product of its own."""
    loop, mixture = decoder.loop, decoder.mixture
    if loop is None or mixture is None or not loop.router_deltas:
        return 0.0
    first, end = loop.span(decoder.num_layers)
    routed = sum(first <= index < end for index in decoder.sparse_layers)
    return routed * projection_flops(lengths, decoder.emb_features, loop.router_rows * mixture.experts)


def _walked_reads(decoder: CausalTransformer, lengths, *, trained=False) -> float:
    """A residual-read loop's later evaluations' reads in its walk, every evaluation past the first pass, and
    their differential attention's (`differential_flops`), and the first pass's core read where it holds one
    (`core_flops`)."""
    if decoder.loop is None:
        return 0.0
    streams = block_streams(decoder)
    later = decoder.loop.steps - 1
    return (first_read_flops(decoder, lengths, streams=streams)
            + read_flops(decoder, lengths, later, trained=trained, streams=streams)
            + later * differential_flops(decoder, lengths, trained=trained))


def later_pass_flops(decoder: CausalTransformer, lengths) -> float:
    """What a loop's later passes' attention computes beyond each call's count where it reads its first
    pass's keys beside its own window's: each pass but the first of each layer, one later evaluation's
    (`pass_window_flops`) a pass; a prelude visit's laps (`Loop.prelude`) each a first pass's, reading
    none."""
    visited = {layer for visit in (decoder.loop.prelude if decoder.loop is not None else ())
               for layer in range(*visit.span)}
    return sum((layer_passes(decoder, index) - 1) * pass_window_flops(decoder, lengths, index)
               for index in range(decoder.num_layers) if index not in visited)


def pass_window_flops(decoder: CausalTransformer, lengths, index: int) -> float:
    """One later evaluation's attention at layer `index` beyond its call's count where it reads its first
    pass's keys beside its own window's (`Loop.pass_kv_window`, `AttendsPassWindow`), its reference's queries
    as many again under differential attention (`differential_flops`): a walk's later pass's and a refined
    query's alike (`later_pass_flops`, `refined_flops`); none at a layer reading none."""
    loop = decoder.loop
    if loop is None or loop.pass_kv_window is None:
        return 0.0
    mixer = decoder.mixer_of(index)
    if not isinstance(mixer, AttendsPassWindow):
        return 0.0
    reads = residual_reads(loop)
    return (1 + int(reads is not None and reads.differential_attention)) * mixer.later_pass_flops(lengths)


def differential_flops(decoder: CausalTransformer, lengths, *, trained: bool = False) -> float:
    """A later evaluation's differential attention (`ResidualReads.differential_attention`): each of its
    block's softmax layers' reference's queries and their products (`ReadsReference.reference_flops`, their
    projection alone where `trained`), and its strength's projection of the stream, a column a head."""
    loop, reads = decoder.loop, residual_reads(decoder.loop)
    if loop is None or reads is None or not reads.differential_attention:
        return 0.0
    count = 0.0
    for mixer in decoder.mixers_in(loop.span(decoder.num_layers)):
        if isinstance(mixer, ReadsReference):
            count += (mixer.reference_flops(lengths, trained=trained)
                      + projection_flops(lengths, decoder.emb_features, mixer.reference_heads))
    return count


def _message_flops(decoder: CausalTransformer, lengths, *, trained: bool) -> float:
    """A loop's cross-pass messages' work (`Loop.messages`): each later pass's, each layer of its block
    reading the bank of its blocks (`DecoderBlock.message_flops`); the first pass reads no bank."""
    loop = decoder.loop
    if loop is None or loop.messages is None:
        return 0.0
    banked = loop.messages.slots(*loop.span(decoder.num_layers))
    blocks = decoder.counted_blocks()
    return (loop.steps - 1) * sum(blocks[index].message_flops(lengths, banked, trained=trained)
                                  for index in range(*loop.span(decoder.num_layers)))


def _root_flops(decoder: CausalTransformer, lengths, depth_counter) -> float:
    """The work of the maps around the layers: AltUp's and the input projection, mHC's weighted head at
    each exit from the stack (`stack_exits`), and the depth mixture's."""
    maps = decoder.projections()
    count = sum(projection_flops(lengths, *shape) for name, shape in maps.items()
                if name.startswith(('altup_projections_', 'altup_unembed_projections_', 'project_in')))
    hc = decoder.hyper_connections
    if hc is not None and decoder.streams_end_stack and hc.head in ('weighted', 'gated'):
        count += stack_exits(decoder) * stream_head(hc, decoder.emb_features, decoder.norm_eps,
                                                    parent=None).model_flops(lengths)
    if decoder.attention_residuals is not None:
        read = decoder.attention_residuals.output_read(decoder.emb_features, decoder.norm_eps,
                                                       decoder.num_layers, parent=None)
        count += depth_counter(read, lengths, read.sources)
    # The gated norms outside the layers (`NormSpec.gate_rank`): the embedding's once, at the lookup's
    # width where it norms the lookup, and the final one's each time a call runs it (`final_norm_runs`).
    lookup = decoder.embedding_features if decoder.embedding_norm_reads == 'lookup' else None
    count += gate_flops(decoder.norms, (NormSite.EMBEDDING,) if decoder.embedding_norm else (),
                        lookup or decoder.emb_features, lengths, routed=None)
    count += final_norm_runs(decoder) * gate_flops(decoder.norms, (NormSite.FINAL,), decoder.emb_features,
                                                   lengths, routed=None)
    return count


def final_norm_runs(decoder: CausalTransformer) -> int:
    """How many times a call runs the decoder's final norm (`norm`): after its last layer where it ends in
    one, and in a loop (`dew.nn.backbones.looping`) at each earlier pass's exit through it
    (`Loop.exiting_passes`, `normed_output`) and before each later pass its step norm reads (one an exit's
    norm serves where no coda runs between), after the last where an exit gate weighs it, and, under
    `reinject`, on
    each pass's input and after the passes. Under nGPT none, its norm being the unit sphere's, which
    learns nothing."""
    if decoder.ngpt is not None:
        return 0
    runs = int(decoder.final_norm)
    loop = decoder.loop
    if loop is not None:
        later = loop.steps - 1
        schedule = loop.schedule(decoder.num_layers)
        coda = (loop.layers is not None or loop.blocks is not None) and schedule[-1][1] < decoder.num_layers
        # Each earlier exit's norm, which serves the next pass's step norm too where no coda runs between
        # them; each block's later passes take their step norm (`Loop.schedule`), every exit one block's.
        exits = loop.exiting_passes if decoder.normed_output else 0
        runs += exits + int(loop.step_norm) * (len(schedule) * later - (0 if coda else exits))
        # The last pass's exit gate reads its own normed exit (`looping._final_gate`), beside the norm the
        # head reads.
        runs += int(loop.exit_gate and decoder.normed_output)
        if loop.reinject:
            runs += len(schedule) * (1 + later + 1)
    return runs


def layer_counts(decoder: CausalTransformer, lengths, counter: Counter) -> list[float]:
    """Each layer's work by `counter`, over the passes a call runs it."""
    return [layer_passes(decoder, index) * counter(block, lengths)
            for index, block in enumerate(decoder.counted_blocks())]


def replicated_flops(decoder: CausalTransformer, stages: int, lengths) -> float:
    """The work of the layers a pipeline of `stages` runs on every stage rather than once
    (`CausalTransformer.stage_split`): those before and after the run its stages repeat."""
    split = decoder.stage_split(stages)
    counts = layer_counts(decoder, lengths, counted_flops)
    return sum(counts[:split.prefix]) + sum(counts[decoder.num_layers - split.suffix:])


def _layer_flops(decoder: CausalTransformer, lengths, counter: Counter) -> float:
    total = sum(layer_counts(decoder, lengths, counter))
    if decoder.per_layer_input_dim:
        total += projection_flops(lengths, *decoder.projections()['per_layer_model_projection'])
    if decoder.loop is not None and decoder.loop.exit_gate:
        total += decoder.loop.steps * projection_flops(lengths, *decoder.projections()['early_exit_gate'])
    return total


def layer_passes(decoder: CausalTransformer, index: int) -> int:
    """How many times a call runs layer `index`: a loop's steps for a layer it repeats, a visit's laps for one
    its prelude visits (`Loop.prelude`), once and once more for each earlier pass that exits for one after
    its block (`Loop.exiting_passes`), else once."""
    if decoder.loop is None:
        return 1
    for visit in decoder.loop.prelude:
        if visit.span[0] <= index < visit.span[1]:
            return visit.laps
    schedule = decoder.loop.schedule(decoder.num_layers)
    repeated = any(start <= index < end for start, end in schedule)
    if repeated:
        return decoder.loop.steps
    return 1 + decoder.loop.exiting_passes if index >= schedule[-1][1] else 1


def logits_flops(decoder: CausalTransformer, lengths) -> float:
    """The vocabulary matrix and optional prediction transform, `project_out`'s included. A tied head
    reads the embedding table, `vocab_size` rows of the embedding's width; a decoder keeping no
    vocabulary head (`vocab_head`) scores none."""
    if not decoder.vocab_head:
        return 0.0
    projections = decoder.projections()
    tied = (decoder.embedding_features or decoder.emb_features, decoder.vocab_size)
    count = projection_flops(lengths, *projections.get('lm_head', tied))
    for site in projections:
        if site in ('head_dense', 'project_out') or site.startswith('continuum_'):
            count += projection_flops(lengths, *projections[site])
    if decoder.head_transform is not None:
        count += gate_flops(decoder.norms, (NormSite.HEAD,), projections['head_dense'][1], lengths,
                            routed=None)
    return count


def selected_logits_flops(decoder: CausalTransformer, lengths, columns) -> float:
    """Selected-column vocabulary projection (`2 * head_in * columns`, plus `project_out` over `lengths`
    when `embedding_features` is set), falling back to full `logits_flops(lengths)` whenever
    `decoder_head.static_output_table` refuses an `OutputTable` matrix head (row 17758)."""
    from . import decoder_head

    if not decoder.vocab_head:
        return 0.0
    if not decoder_head.static_output_table(decoder):
        return logits_flops(decoder, lengths)
    projections = decoder.projections()
    tied = (decoder.embedding_features or decoder.emb_features, decoder.vocab_size)
    head_in = projections.get('lm_head', tied)[0]
    projected = (projection_flops(lengths, *projections['project_out'])
                 if 'project_out' in projections else 0.0)
    return projected + projection_flops(columns, head_in, 1)


def _prediction_rows(decoder: CausalTransformer, lengths, prediction_lengths):
    if prediction_lengths is not None:
        return prediction_lengths
    return [(shorter, shorter) for depth in range(1, decoder.num_nextn_predict_layers + 1)
            for shorter in (np.maximum(np.asarray(lengths) - depth, 0),)]


def prediction_flops(decoder: CausalTransformer, lengths, counter: Counter, prediction_lengths) -> float:
    """Each trained prediction depth's forward by `counter`, its head included: each shortens the real
    sequence by one token."""
    count = 0.0
    rows = _prediction_rows(decoder, lengths, prediction_lengths)
    for block, (inputs, outputs) in zip(decoder.prediction_blocks(), rows, strict=True):
        count += counter(block, inputs) + logits_flops(decoder, outputs)
    return count


def prediction_matrix_usage(decoder: CausalTransformer, path: tuple[str, ...], lengths, prediction_lengths):
    """Each depth's maps run once; the shared head runs on every shorter state."""
    relative = path[1:] if path and path[0] == 'params' else path
    if not relative:
        raise MissingFlopsCount("CausalTransformer prediction matrix has no native scope")
    lengths = np.asarray(lengths)
    rows = _prediction_rows(decoder, lengths, prediction_lengths)
    if relative[0].startswith('mtp_'):
        depth = int(relative[0].removeprefix('mtp_'))
        copies = (decoder.mtp_hyper_connections.hc_mult
                  if relative[1] == 'h_proj' and decoder.mtp_hyper_connections is not None else 1)
        return rows[depth][0] * copies
    if _head_scope(relative[0]):
        return np.concatenate([np.empty((0,), np.int64), *(outputs for _, outputs in rows)])
    return np.zeros_like(lengths)


def _head_scope(scope: str) -> bool:
    """Whether a decoder's top scope `scope` is head work, read on every head read: the head's own maps,
    and the continuum levels before it (`continuum`, a chain's `continuum_0` on), which every head read
    takes the states through."""
    return scope in ('lm_head', 'head_dense', 'continuum', 'project_out') or scope.startswith('continuum_')


def matrix_usage(decoder: CausalTransformer, path: tuple[str, ...], lengths, *, logits: bool):
    """Native matrix scopes declare head versus trunk work and repeated loop passes; an expert bank's
    matrices (`expert_parameters.expert_kernel`) each token's `top_k` of them, one a slot."""
    relative = path[1:] if path and path[0] == 'params' else path
    if not relative:
        raise MissingFlopsCount("CausalTransformer adapter matrix has no native scope")
    head = _head_scope(relative[0])
    if head != logits or relative[0].startswith(('mtp_', 'dspark_')):
        return np.zeros(np.shape(lengths), np.int64)
    index = layer_index(relative[0])
    if index is None and group_layers(relative[0]) is not None:
        raise ValueError(f"adapter matrix scope {relative[0]!r} names a run of layers, not one layer")
    passes = 1 if index is None else layer_passes(decoder, index)
    # A bank's router: its layer's routed values' (`v_proj`), else its routed MLP's.
    routed = decoder.value_experts if relative[-1] == 'v_proj' else decoder.mixture
    if expert_kernel((*relative, 'kernel')) and routed is not None:
        passes *= routed.top_k
    if decoder.altup is not None and relative[-1] == 'modality_router':
        site = AltUpLayer(decoder.altup, decoder.emb_features, parent=None)
        passes *= site.projection_uses()['modality_router']
    return np.asarray(lengths) * passes
