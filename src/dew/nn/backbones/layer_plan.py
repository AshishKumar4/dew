"""The layer plan of a `CausalTransformer`: each layer's kind, its spec, and which layers scan together.

A `LayerKind` names what a layer type builds: its mixer, and the attention
fields it overrides. A `ResolvedKind` is a kind with the model's fields
filled in, and a `LayerSpec` is one layer's plan. `scan_plan` finds the
runs of consecutive layers whose specs are equal, and `nn.scan` stacks each
run into one group.
"""

from __future__ import annotations

import dataclasses
import itertools
from collections.abc import Hashable, Mapping, Sequence
from typing import TYPE_CHECKING

from dew.nn.dex import LayerDex
from dew.registry import read_arguments

from ..mixer_base import MixerBase
from ..rope import Scaling, rope_scaling_from_record

if TYPE_CHECKING:
    # A layer's place in the depth mixture, which the plan carries and the block reads.
    from ..attention_residuals import ResidualSite
    from ..coded_rows import ExpertForms
    from ..hyper_connections import HyperConnections


@dataclasses.dataclass(frozen=True)
class LayerKind:
    """What the layers of one kind in the pattern do differently.

    The pattern names each layer's kind, and this record says what the kind
    means. A windowed kind is the "sliding attention" of the reference
    configs. `rope_theta` and `head_dim` are the model's unless the kind sets
    its own. Rotary positions rotate every dimension of a windowed kind
    unless it states its own `partial_rotary_factor`: Gemma 4 puts its
    partial rotary on the global layers, and its sliding layers rotate every
    dimension, where MiMo-V2-Flash rotates a third of every head.

    `mixer` is the kind's token mixer, a value from the `mixers` registry;
    None uses the model's mixer. A hybrid stack names its per-layer mixers
    here, keyed by the kind names already in the pattern.
    """

    window: int | None = None
    """The number of keys a causal layer of this kind attends to, its own
    included. None attends to all keys. A bidirectional layer reads its whole
    row, as DiffusionGemma's decoder does, unless `bidirectional_window`."""
    bidirectional_window: bool = False
    """Whether a bidirectional layer of this kind keeps `window` on both sides
    of a query, reading the keys within window - 1 positions of it, as
    ModernBERT's local layers do (modeling_modernbert.py, |q - k| <=
    local_attention // 2). A causal layer ignores it."""
    chunk: int | None = None
    """The chunk size of chunked local attention. A layer of this kind reads
    only the keys at or before each query whose place has the same
    `place // chunk` as the query's, places counted over each document's
    tokens (`dew.nn.inputs.counted_places`). This is MaxText's
    `chunk_attn_window_size` and Llama 4's `attention_chunk_size`. None
    attends to all keys. A kind sets a window or a chunk, not both."""
    num_heads: int | None = None
    """This kind's query head count; None takes the model's. Laguna's sliding
    layers have 64 where its full ones have 48 (num_attention_heads_per_layer)."""
    num_kv_heads: int | None = None
    """This kind's key/value head count; None takes the model's. Gemma 4's
    global layers have fewer than its sliding ones (num_global_key_value_heads)."""
    rope_theta: float | None = None  # set: this kind takes this base over the model's
    rope_scaling: Scaling | None = None
    """This kind's rope scaling (Llama 3.1's, LongRoPE's or YaRN's), or its record. None uses the
    model's. OLMo 3 scales only its full-attention layers by YaRN (configuration_olmo3.py:110-113)."""
    head_dim: int | None = None
    partial_rotary_factor: float | None = None
    """The fraction of this kind's head the rotary turns; None takes the
    model's on a kind that attends the whole sequence and every dimension on
    a windowed one."""
    sinks: bool | None = None
    """Whether this kind's attention adds a learned sink logit per head
    (`dew.nn.attention.sink_softmax`); None takes the model's `attention_sinks`.
    MiMo-V2-Flash sinks its windowed layers alone."""
    qk_norm: bool | None = None
    """Whether this kind's attention norms its queries and keys; None takes
    the model's `qk_norm`. Llama 4 norms its rotated layers alone
    (`use_qk_norm`, Llama4TextAttention)."""
    mixer: MixerBase | None = None
    """This kind's mixer value, or its record. None uses the model's mixer."""
    mixer_conv: int | None = None
    """The taps of a causal short convolution over this kind's mixer output, on the residual's width after
    its output projection, before it joins the residual (`ShortConvSite`, its own decode history; Inkling
    2's `attn_sconv`), None for none."""
    feedforward_conv: int | None = None
    """The taps of a causal short convolution over this kind's feed-forward output before it joins the
    residual (`ShortConvSite`, its own decode history; Inkling 2's `mlp_sconv`), None for none."""
    depth_sites: bool = False
    """Under attention residuals, whether each input site of this kind's mixer (`InputSites`: its query's,
    keys' and values') reads the depth sources with its own query and norms its input with its own norm
    (Inkling 2's full layers), or every site reads them once, through the one input norm."""

    def __post_init__(self):
        # A kind's mixer and ramp arrive as values from code and as records
        # from a config, like the model's own (`read_arguments`); a bare rotary
        # record names no class, so its own reader takes it.
        records = {field.name: getattr(self, field.name) for field in dataclasses.fields(self)
                   if field.name != "rope_scaling" and isinstance(getattr(self, field.name), Mapping)}
        for name, value in read_arguments(type(self), records).items():
            object.__setattr__(self, name, value)
        if self.mixer is not None and not isinstance(self.mixer, MixerBase):
            raise ValueError(
                f"a kind's mixer is a mixer value, its record, or None, "
                f"not {self.mixer!r}")
        if isinstance(self.rope_scaling, Mapping):
            object.__setattr__(self, "rope_scaling", rope_scaling_from_record(self.rope_scaling))


@dataclasses.dataclass(frozen=True)
class ResolvedKind:
    """One kind of layer with the model's defaults filled in.

    `LayerKind` is what a config states, so a field the config leaves to the
    model is None there. `ResolvedKind` is what the model resolved it to, so
    `num_heads`, `num_kv_heads`, `rope_theta` and `head_dim` are numbers. The window, the
    chunk and the rotary ramps stay optional, since a kind may have none.
    `mixer` is passed through unchanged, and the model's default applies when
    it is unset.
    """

    window: int | None
    bidirectional_window: bool
    chunk: int | None
    num_heads: int
    num_kv_heads: int
    rope_theta: float
    rope_scaling: Scaling | None
    head_dim: int
    partial_rotary_factor: float | None
    sinks: bool
    qk_norm: bool
    mixer: MixerBase | None
    mixer_conv: int | None
    feedforward_conv: int | None
    depth_sites: bool


@dataclasses.dataclass(frozen=True)
class LayerSpec:
    """One layer's resolved plan.

    The spec holds everything that the block's parameters and computation
    depend on and that differs between layers. Two layers with equal specs
    have parameters of the same shapes and run the same program. A scan can
    therefore run them as iterations of one body, and a pipeline can run them
    at the same position of different stages. Settings of the whole model
    (norms, the attention settings, per-layer inputs, AltUp) are the same for
    every layer, so they are not repeated here.
    """

    layer_type: str
    kind: ResolvedKind
    routed: bool
    """Whether the feed-forward routes to the mixture's experts."""
    hash_routed: bool
    """Whether the routed feed-forward selects its experts by the token table."""
    width: int
    """The dense feed-forward width, doubled on a sharing layer when the model asks for it."""
    sparsity: float
    """The gaussian top-k fraction on the feed-forward gate, 0 for none."""
    kv_shared: bool
    """Whether the layer reads its keys and values from an earlier layer."""
    provider: int | None
    """The layer's own index when a later layer reads what this layer leaves
    in the kv_store: its keys and values, or a CSA2 layer's publications; or
    when its own later passes do (`pass_selection`). Such a layer runs
    unrolled, because what it stores has to leave the stack's loop. None for
    the other layers."""
    residual_site: ResidualSite | None
    """The layer's place among Kimi K3's blocks of attention residuals, or None
    without them. It differs at every block boundary, so a scanned run never
    crosses one."""
    expert_inputs: ExpertForms = None
    """The formats its routed experts round their input rows to (`Mixture.expert_inputs`), None for none."""
    engram: int | None = None
    """The layer's place among the engram layers, whose bucket ids it reads
    before its attention; None for a layer without a lookup."""
    prediction_target: int | None = None
    """The layer's own index when it is one of the DSpark drafter's target
    layers, whose input streams' mean it records under its own name
    (`CausalTransformer.draft_context` reads `layers_{index}`), so it runs
    unrolled, as a `provider` does; None for the rest."""
    attention_norm: bool = True
    """Whether the block norms its attention input; ModernBERT's first block does not."""
    cross: tuple[Hashable] | None = None
    """What the layer's cross-attention block, which reads the call's context first, depends on beside
    the decoder and its configuration, held in a tuple of one (`CrossBlocks.layer_key`, whatever it is);
    None for a layer that reads none. Layers of equal specs build one block, which a scanned run of them
    runs for each."""
    dex: LayerDex | None = None
    """The layer's differential extension on its attention's chosen heads (`dew.nn.dex`), or None."""
    streams: tuple[bool, bool] | None = None
    """Whether the layer reads and writes the hyper-connection streams, as whether it enters them from
    the residual and whether it leaves them collapsed (`HyperConnections.hc_layers`); None for a layer
    outside them, or a model without them."""
    messaged: bool = False
    """Whether the layer is in a looped block that passes messages (`Loop.messages`): it merges the bank
    the pass before left into its sublayers' inputs, through parameters the layers outside hold none of."""
    pass_rows: int = 0
    """The rows of its router's change on the loop's later passes where it is a routed layer of a looped block
    whose routers change by pass (`Loop.router_deltas`, `moe.Router.pass_delta`); none else."""
    differential: bool = False
    """Whether the layer is in a looped block whose later passes difference their attention against the
    stream before their reads (`ResidualReads.differential_attention`): its block holds the strength's
    parameters, which the layers outside hold none of."""
    pass_selection: str | None = None
    """The name the layer's first pass publishes its sparse selection under, its later ones reading it there
    (`Loop.share_selection`, `dew.nn.qsa.pass_selection`), where it is in a looped block sharing it and of a
    kind that does (`MixerBase.shares_pass_selection`); None for the rest."""
    pass_selection_names: tuple[str, ...] = ()
    """The names the layer's mixers publish their first pass's selection under
    (`MixerBase.pass_selection_names` of `pass_selection`'s): its name, or a parallel layer's QSA branches'
    each beneath it."""
    pass_kv: tuple[str, int] | None = None
    """The name the layer's first pass publishes its keys and values under, its later ones reading them there
    beside their own of their window, and that window (`Loop.pass_kv_window`, `decoder_stack.PASS_KV`), where
    it is in a looped block reading them and of a kind that does (`MixerBase.reads_pass_kv`); None for the
    rest. One name for every such layer, its stack holding each layer's row of it (`PassPublished`), so like
    layers stay one scanned run."""
    pass_kv_names: tuple[str, ...] = ()
    """The names the layer's mixers publish their first pass's keys under (`MixerBase.pass_kv_names` of
    `pass_kv`'s): its name, or a parallel layer's attention branches' each beneath it."""

    @property
    def pass_names(self) -> tuple[str, ...]:
        """The names the layer's first pass publishes under for its later passes, each layer's row of them
        (`pass_published.PassPublished`)."""
        return self.pass_kv_names


def scan_plan(specs: Sequence[Hashable], first: int, end: int, *, limit: int | None = None,
              periodic: bool = False) -> tuple[tuple[tuple[int, int], int], ...]:
    """Partition [first, end) into runs and their periods. Prefer the longest run, breaking
    ties by shortest period. Each bank is capped before searching, including when the
    remaining span is shorter than the bank. Equal keys mean one layer body can read both."""
    if limit is not None and limit < 1:
        raise ValueError(f"bank_layers counts the layers one run holds, got {limit}")
    runs = []
    while first < end:
        available = end - first if limit is None else min(limit, end - first)
        count = period = 1
        for width in range(1, available // 2 + 1 if periodic else 2):
            if count == available:
                break
            stop = first + width
            if specs[first] != specs[stop]:
                continue
            body = specs[first:stop]
            while stop + width <= first + available and specs[stop:stop + width] == body:
                stop += width
            if stop - first > max(count, width):
                count, period = stop - first, width
        runs.append(((first, count), period))
        first += count
    return tuple(runs)


__all__ = ["LayerKind", "LayerSpec", "ResolvedKind"]


def layer_streams(hyper_connections: HyperConnections | None, index: int, num_layers: int,
                  looped: bool) -> tuple[bool, bool] | None:
    """Whether layer `index` of `num_layers` reads and writes the hyper-connection streams, as whether it
    enters them and whether it leaves them (`LayerSpec.streams`): the stack's whole span enters them
    before its first layer and leaves them after its last (`CausalTransformer._expand`, `_collapse`), a
    range of layers at its own first layer, and at its last, but where the stack ends in the range
    (`HyperConnections.ends_stack`, `looped` whether a loop runs it again)."""
    if hyper_connections is None or not hyper_connections.streamed(index):
        return None
    if hyper_connections.hc_layers is None:
        return False, False
    first, end = hyper_connections.hc_layers
    return index == first, index == end - 1 and not hyper_connections.ends_stack(num_layers, looped)


def pass_segments(passes: range, bounds: Sequence[int | None]) -> tuple[range, ...]:
    """`passes` parted at each of `bounds` within it (a cut's, a count of recomputed passes'), in order,
    each part one scan's: `passes` whole where none falls inside it."""
    cuts = sorted({bound for bound in bounds if bound is not None and passes.start < bound < passes.stop})
    edges = (passes.start, *cuts, passes.stop)
    return tuple(range(start, stop) for start, stop in itertools.pairwise(edges))
