"""Block attention residuals: Kimi K3's residual as a softmax over depth.

Kimi K3 (arXiv 2607.24653) cuts the layers into blocks of `block_size`, keeps
each block's output sum, and has every sublayer read a softmax mixture of the
finished blocks and the current partial sum, weighted by one learned
pseudo-query per site (`KimiDecoderLayer._forward_attn_residual`,
`_apply_attn_res`, modeling_kimi_linear.py:973-1088 of moonshotai/Kimi-K3 at
f831ab6):

    v      = [block_0, ..., block_{n-1}, partial]          # [B, S, n + 1, D]
    k      = v / sqrt(mean(v^2) + eps)                     # fp32, per source
    scores = k @ (norm.weight * proj.weight)               # [B, S, n + 1]
    h      = softmax(scores) @ v                           # fp32, then v's dtype

Layer `i` opens a block when `i % block_size == 0`: after reading its
attention input, the partial it received becomes a finished block and the
partial restarts from the attention output. Layer 0 reads the embeddings as
block 0, and after the last layer a model-level site mixes all blocks with
the final partial before the final norm (`_apply_output_attn_res`,
:1226-1233). The state is one `[B, S, blocks + 1, D]` array, unfilled slots
zero and the partial last, so each layer's slice is static through a scan or
pipeline. A site's `scale` `[D]` is `*_res_norm.weight` and `kernel` `[D, 1]`
`*_res_proj.weight`; a zero kernel averages.

DeepCrossAttention (arXiv 2502.06785v2) carries the same state, every layer
its own block (`AttentionResiduals.deep_cross`), and reads it rectified:
GRN-v3 as its Fig. 3 draws it, the bias inside the rectifier, as its App. H
reads the learned negative biases that filter layers out,

    scores  = k @ w                                        # [B, S, n + 1]
    weights = relu(scores[..., None] + b)                  # [B, S, n + 1, D], b [n + 1, D]
    h       = sum over sources of weights * v

(its section 3.1 writes the bias outside, `b + relu(w^T G)`, which a zero `w`
never leaves under ordinary autodiff, so that form is not built). Its query,
key and value each read the state through their own site and norm, and the
feed-forward reads the query's read plus the attention output, normed (Fig. 4's
`Add & Norm`). k-DCA keeps the first block, the sum of the blocks older than its
window and the window's latest blocks apart (`AttentionResiduals.window`): a
fixed `[B, S, window + 2, D]`, entered with the embeddings in its first slot,
whose every site reads and rolls alike, so the stack scans and pipelines
whole. A zero `w` with a unit `b` reads the plain residual sum: a decoder
gains it with its function unchanged in real arithmetic (the
paper's Table 4), on par in floating point rather than bit for bit, each block's
entry rounded once where the plain stream rounds each of its two additions; the
unit `b` and the norms' copied scales are the retrofit's choices, which the paper
states only as that identity (`Pretrained.with_model`).
"""

from __future__ import annotations

import dataclasses
import functools
import itertools
import math
from typing import TYPE_CHECKING, Any, NamedTuple, overload

import jax
import jax.numpy as jnp
from flax import linen as nn, struct

from .dense import watched_or_owned
from .derivatives import Realization, Statement, bind
from .flops import projection_flops
from .norms import residual_rmsnorm
from .precision import at_least_fp32, computed_einsum
from .sharding import (
    REPLICAS,
    Replicas,
    constrained,
    declared,
    held_as_copies,
    over_replicas,
    residual_axes,
    whole_first,
    whole_tables,
)

if TYPE_CHECKING:
    from .pass_rules import RowWeights, WriteSlot, WriteSpec


@dataclasses.dataclass(frozen=True)
class AttentionResiduals:
    """The block size the depth softmax groups layers by, `attn_res_block_size`, and whether each depth
    mixture sums its sources as its keys read them, each at unit RMS (`normalize_values`, Inkling 2
    Mini's `attn_res_normalize_values`; Kimi K3's mix them as they are), and whether its scores are each
    query's dot product over the root of the width (`scaled`, Inkling 2's; Kimi K3's are the products)."""

    block_size: int
    normalize_values: bool = False
    scaled: bool = False
    gained: bool = True
    """Whether each query is a learned gain times its own vector (`DepthAttention.scale`, Kimi K3's
    norm weight) or its vector alone (Inkling 2's)."""
    rectified: bool = False
    """Whether a site weighs each source, feature by feature, by the rectified sum of its score and a
    bias of its own (`DepthAttention.bias`, `[sources, D]`; DCA's GRN-v3), rather than by a softmax over
    the sources (Kimi K3's)."""
    window: int | None = None
    """The latest blocks a site reads apart, the partial the newest, every block older than them but the
    first summed into one slot (k-DCA's first and last k); None keeps every block apart."""
    query_fed: bool = False
    """Whether the feed-forward reads the query site's depth read plus the attention output (DCA's Fig. 4),
    each mixer input site reading the state through a site and norm of its own (`depth_sites`), rather
    than a depth mixture of its own."""

    def __post_init__(self):
        if self.window is not None and self.window < 1:
            raise ValueError(f"a window keeps the latest blocks apart, the partial among them, so it "
                             f"keeps at least one, got {self.window}")
        if self.query_fed and self.block_size != 1:
            # A block's partial holds the attention output alone only where every layer opens a block.
            raise ValueError("a feed-forward reading the query's read plus the attention output reads that "
                             "output as the partial a layer opens with: query_fed takes blocks of one layer")
        if self.window is not None and not self.rectified:
            # Every site reads the whole state, its unfilled slots zero: a rectified read weighs a zero
            # source at nothing, where a softmax would give it a share of the mixture.
            raise ValueError("a window's unfilled slots are zero, which only a rectified read weighs at "
                             "nothing: a window takes rectified reads (rectified=True)")

    @classmethod
    def deep_cross(cls, window: int | None = None) -> AttentionResiduals:
        """DeepCrossAttention's residual (arXiv 2502.06785v2): every layer its own block, each site read
        rectified (GRN-v3), the query, key and value each through a site of its own and the feed-forward
        through the query's read plus the attention output; `window` its k (k-DCA), None every layer."""
        return cls(block_size=1, gained=False, rectified=True, window=window, query_fed=True)

    def entered(self, x: jax.Array, num_layers: int) -> jax.Array:
        """The embeddings `[B, S, D]` as the state the first block takes, `[B, S, blocks + 1, D]`: the first
        partial after empty blocks, or under a window the first slot's own with an empty partial, so every
        layer's close, the first's among them, rolls the window alike (`window_rolled`)."""
        if self.window is None:
            return jnp.pad(x[:, :, None], ((0, 0), (0, 0), (self.blocks(num_layers), 0), (0, 0)))
        return jnp.pad(x[:, :, None], ((0, 0), (0, 0), (0, self.blocks(num_layers)), (0, 0)))

    def skipped(self, state: jax.Array, layers: range) -> jax.Array:
        """`state` `[B, S, blocks + 1, D]` as `layers` leave it where they add nothing to it: each opening
        closes the partial it receives and starts an empty one, so a token routed past them (TREAD's) keeps
        each later entry in its own layer's slot, every skipped layer's entry empty."""
        blocks, partial = state[:, :, :-1], state[:, :, -1]
        for index in layers:
            if (site := self.site(index)).opens:
                blocks, partial = closed(blocks, partial, site), jnp.zeros_like(partial)
        return jnp.concatenate([blocks, partial[:, :, None]], axis=2)

    def output_read(self, emb_features: int, norm_eps: float, num_layers: int, **module) -> DepthAttention:
        """The read of the whole state after the last of `num_layers` layers, before the final norm."""
        zero_read_eps(norm_eps, reads_zeros=self.window is not None)
        return DepthAttention(emb_features=emb_features, norm_eps=norm_eps,
                              normalize_values=self.normalize_values, scaled=self.scaled, gained=self.gained,
                              rectified=self.rectified, sources=self.blocks(num_layers) + 1, **module)

    def blocks(self, num_layers: int) -> int:
        """The finished blocks the state holds after `num_layers` layers: every layer opening one counts,
        or under a `window` the first block, the older blocks' sum and the window's finished blocks."""
        return -(-num_layers // self.block_size) if self.window is None else self.window + 1

    def site(self, index: int) -> ResidualSite:
        """Layer `index`'s place in the blocks: under a `window` every layer reads the whole state, its
        unfilled slots zero, and every opening rolls the window (`window_rolled`), so every layer's site is
        the same and a stack of them scans or pipelines whole."""
        return ResidualSite(finished=-(-index // self.block_size) if self.window is None else self.window + 1,
                            opens=index % self.block_size == 0, normalize_values=self.normalize_values,
                            scaled=self.scaled, gained=self.gained, rectified=self.rectified,
                            windowed=self.window is not None, query_fed=self.query_fed)


NORMALIZED_UNWRITTEN = ("the source's format mixes its attention residuals' values as they are, and this "
                        "decoder normalizes them (AttentionResiduals.normalize_values); a run's checkpoint "
                        "or release keeps it")
"""Why a decoder normalizing its residuals' values is written in no family's layout (`Pretrained.export`)."""

CROSSED_UNWRITTEN = ("no family's format holds DeepCrossAttention's residual (its rectified reads, its "
                     "window or its feed-forward's read of the query); a run's checkpoint or release "
                     "keeps it")
"""Why a decoder reading its depth as DeepCrossAttention does is written in no family's layout
(`Pretrained.export`), its source's own among them."""


@dataclasses.dataclass(frozen=True)
class ResidualSite:
    """One layer's static place in the depth mixture.

    `finished` counts the blocks done before the layer runs, which its
    attention input mixes with the partial sum (under a window, the whole
    state's slots); `opens` makes the layer close the partial it received into
    block `finished` and restart it, or under a window into the window
    (`window_rolled`); the rest are its mixtures' (`AttentionResiduals`).
    """

    finished: int
    opens: bool
    normalize_values: bool = False
    scaled: bool = False
    gained: bool = True
    rectified: bool = False
    windowed: bool = False
    query_fed: bool = False

    @property
    def attention_sources(self) -> int:
        """The sources the attention's sites read: the finished blocks and the partial."""
        return self.finished + 1

    @property
    def feedforward_sources(self) -> int:
        """The sources a feed-forward's own depth read mixes: the blocks finished once the attention's
        opening closed its partial, and the new partial."""
        return self.finished + (self.opens and not self.windowed) + 1

    def reads_alone(self) -> bool:
        """Whether the attention takes the partial as it is, no block finished: a softmax over one source
        is that source, where a rectified site still weighs it (GRN-v3 over the embeddings alone)."""
        return not self.finished and not self.rectified


def sources(state, finished: int, partial):
    """The `finished` blocks of `state` with `partial` after them: what one site mixes."""
    return jnp.concatenate([state[:, :, :finished], partial[:, :, None, :]], axis=2)


def split_sources(state, finished: int, *partials) -> tuple[jax.Array, ...]:
    """`sources` as the parts they lie in, the `finished` blocks of `state` and each of `partials` after them:
    what a cached forward's site mixes (`depth_read`), which no reverse pass reads again, so it copies none of
    the state to join them."""
    blocks = (state[:, :, :finished],) if finished else ()
    return (*blocks, *(partial[:, :, None] for partial in partials))


def zero_read_eps(eps: float, *, reads_zeros: bool) -> float:
    """`eps` for a read of a depth state, refused where the read can meet a zero source (`reads_zeros`: a
    window's unfilled slots, or a block whose output is zero, a DiT's adaLN-Zero at its draw) and `eps` is
    not positive: a read takes each source at unit RMS, and a zero epsilon makes a zero source NaN."""
    if reads_zeros and eps <= 0:
        raise ValueError(f"a depth read takes each source at unit RMS and can meet a zero one here (a "
                         f"window's unfilled slots, a zero block output): its epsilon is positive, got {eps}")
    return eps


def closed(blocks: jax.Array, partial: jax.Array, site: ResidualSite) -> jax.Array:
    """`blocks` with the `partial` a layer opening at `site` closes: into block `site.finished`, or under a
    window into the window (`window_rolled`)."""
    return window_rolled(blocks, partial) if site.windowed else blocks.at[:, :, site.finished].set(partial)


def window_rolled(blocks: jax.Array, partial: jax.Array) -> jax.Array:
    """A window's state `[B, S, window + 1, D]` (the first block, the older blocks' sum, the window's
    finished blocks oldest first) with `partial` closed into the window, its oldest block added into the
    sum; a window of one sums the partial at once. A slot not yet filled is zero, and the first layer's
    partial is empty (`AttentionResiduals.entered`), so every roll is the same program whatever the
    layer."""
    first, older, held = blocks[:, :, :1], blocks[:, :, 1:2], blocks[:, :, 2:]
    if not held.shape[2]:
        return jnp.concatenate([first, older + partial[:, :, None]], axis=2)
    return jnp.concatenate([first, older + held[:, :, :1], held[:, :, 1:], partial[:, :, None]], axis=2)


class ReadTables[Table](NamedTuple):
    """A loop read's parameters (`DepthAttention.read_parameters`), each a row a pass's or a knot's, which a
    read weighs by its rows' weights `at` `[..., rows]`, beside the loop's keys of its sources: each `Table`
    an array, or one copy a device (`sharding.Replicas`) where the loop's passes hold them so, which a read
    outside a map takes whole (`sharding.whole_tables`)."""

    queries: Table
    """Each row's content query `[rows, D]`, which scores each source's normalized rows."""
    bias: Table | None
    """Each row's bias `β` `[rows, n, D]` of each source's weight (`anchored_departure`); None for a mixture
    read, whose softmax mixture of its sources replaces the stream (`DepthAttention.mixture`)."""
    adapter_a: Table | None = None
    """Each row's low-rank map into the read's adapter `[rows, D, r]`, where it adapts."""
    adapter_b: Table | None = None
    """Each row's low-rank map out of it `[rows, r, D]`."""
    identities: Table | None = None
    """Each row's identity query `[rows, D]`, which scores each source's identity key (`keys`)."""
    keys: Table | None = None
    """Each source's identity key `[n, D]`, the loop's, which no source's value moves: where the source lies
    among the loop's blocks and passes (a trainable vector a block a pass)."""


class DepthAttention(nn.Module):
    """Mix `[B, S, n, D]` sources into `[B, S, D]` by one learned pseudo-query.

    Both contractions run in the sources' compute dtype under the run's
    precision (`depth_read`), their softmax and the keys' statistics in fp32.
    With `normalize_values` the mixture sums the sources as their keys read
    them, each at unit RMS, rather than as they are (Inkling 2 Mini's
    `attn_res_normalize_values`). Its parameters are declared in `setup`, so
    a site's tree holds them whether or not a call reads it.

    With `anchored`, the weights `ω` a stream already gives each of its
    `sources` (a residual-read loop's layer, `pass_rules.ResidualReads`),
    the site returns its sources' departure from that stream rather than a
    mixture (`anchored_departure`), by a query and a bias for each source at
    each of its `rows` (a pass's, or a knot's), which a call weighs by `at`
    `[..., rows]` (one-hot by pass, hat weights by time, `[B, S, rows]` per
    token where its times differ by token); each query a vector (`query_<r>`)
    and the biases one `bias` `[rows, sources, D]`, drawn at zero, so the
    departure starts at zero.
    """

    emb_features: int
    norm_eps: float = 1e-5
    normalize_values: bool = False
    scaled: bool = False
    gained: bool = True
    rectified: bool = False
    sources: int = 1
    """The sources a rectified or an anchored site reads, a row of its `bias` each."""
    anchored: tuple[float, ...] | None = None
    """The weight the stream gives each source, where the site reads their departure from it."""
    rows: int = 1
    """The rows an anchored site's query and biases hold (`anchored`)."""
    adapter_rank: int = 0
    identity_keys: bool = False
    """Whether an anchored site's rows each hold an identity query (`identity_query_<r>`, drawn at zero),
    which scores the loop's key of each source (`ReadTables.keys`) beside its content."""
    mixture: bool = False
    """Whether an anchored site's read is the softmax mixture of its sources, which replaces the stream
    (`ResidualReads.anchored` False), rather than its biased departure from it: no `bias`."""

    def setup(self):
        if self.anchored is not None:
            if len(self.anchored) != self.sources:
                raise ValueError(f"an anchored site weighs each of its {self.sources} sources, got "
                                 f"{len(self.anchored)} weights")
            self.queries = tuple(self.param(f'query_{row}', nn.initializers.zeros, (self.emb_features,),
                                            jnp.float32) for row in range(self.rows))
            self.bias = None if self.mixture else self.param(
                'bias', nn.initializers.zeros, (self.rows, self.sources, self.emb_features), jnp.float32)
            if self.adapter_rank:
                # Each row is a separate matrix for matrix optimizers. A zero output
                # factor leaves the initial trajectory unchanged.
                width, rank = self.emb_features, self.adapter_rank
                self.adapter_a = self.param(
                    'adapter_a', declared(nn.initializers.normal(width ** -0.5), ('groups', 'embed', None)),
                    (self.rows, width, rank), jnp.float32)
                self.adapter_b = self.param(
                    'adapter_b', declared(nn.initializers.zeros, ('groups', None, 'embed')),
                    (self.rows, rank, width), jnp.float32)
            if self.identity_keys:
                width = self.emb_features
                self.identities = tuple(self.param(f'identity_query_{row}', nn.initializers.zeros, (width,),
                                                   jnp.float32) for row in range(self.rows))
            return
        # An ungained query (`gained=False`) is its kernel alone, its gain none rather than a held one.
        self.scale = (self.param('scale', nn.initializers.ones, (self.emb_features,), jnp.float32)
                      if self.gained else jnp.ones((self.emb_features,), jnp.float32))
        self.kernel = self.param('kernel', nn.initializers.zeros, (self.emb_features, 1), jnp.float32)
        if self.rectified:
            # A unit bias with the zero kernel weighs every source one: the plain residual sum.
            self.bias = self.param('bias', nn.initializers.ones, (self.sources, self.emb_features),
                                   jnp.float32)

    @nn.nowrap
    def depth_flops(self, lengths, num_sources: int) -> float:
        """The pseudo-query score for each source and the weighted values' contraction (`value_flops`)."""
        return self.depth_parameter_flops(lengths, num_sources) + self.value_flops(lengths, num_sources)

    @nn.nowrap
    def value_flops(self, lengths, num_sources: int) -> float:
        """A softmax's weighted values, a contraction over the sources; a rectified or an anchored site's
        weighted sum is elementwise, no product."""
        return (0.0 if self.rectified or self.anchored is not None
                else projection_flops(lengths, self.emb_features, num_sources))

    @nn.nowrap
    def depth_parameter_flops(self, lengths, num_sources: int) -> float:
        """The score and, for an adapted read, both projections in each row (`read_columns`)."""
        return projection_flops(lengths, self.emb_features, self.read_columns(num_sources))

    @nn.nowrap
    def read_columns(self, num_sources: int) -> int:
        """The columns a token's read contracts its width with: a score a source and, adapted, each row's
        two projections of `adapter_rank`."""
        return num_sources + 2 * self.rows * self.adapter_rank

    def read_parameters(self, keys: jax.Array | Replicas | None = None) -> ReadTables:
        """An anchored site's tables, beside the loop's `keys` of its sources where it reads them
        (`identity_keys`). Keep these small tables whole before contracting with row-sharded token weights.
        Splitting the width over the same axes would exchange a vector at every token. Where the loop's
        passes hold its parameters as copies (`sharding.REPLICAS`), each table is held so (`Replicas`),
        a map's read taking its device's own copy (row 19614)."""
        def held(name: str, value: jax.Array) -> jax.Array | Replicas:
            whole = constrained(value, jax.sharding.PartitionSpec())
            return (Replicas(self.get_variable(REPLICAS, name), whole) if self.has_variable(REPLICAS, name)
                    else whole)

        def stacked(prefix: str, values) -> jax.Array | Replicas:
            return over_replicas(lambda *each: jnp.stack(each),
                                 *(held(f'{prefix}_{row}', value) for row, value in enumerate(values)))

        adapters = ((held('adapter_a', self.adapter_a), held('adapter_b', self.adapter_b))
                    if self.adapter_rank else (None, None))
        identities = stacked('identity_query', self.identities) if self.identity_keys else None
        if (identities is None) != (keys is None):
            raise ValueError("a site with identity queries reads the loop's keys of its sources, and one "
                             "without reads none")
        bias = None if self.bias is None else held('bias', self.bias)
        return ReadTables(stacked('query', self.queries), bias, *adapters, identities, keys)

    def weighed_parameters(self, at, keys: jax.Array | Replicas | None = None
                           ) -> tuple[jax.Array, ReadTables]:
        """The row weights `at` and the tables they contract (`read_parameters`): every row, or the one run of
        them every token reads where `at` states it (`pass_rules.ActiveRows`, `weighed_rows`), each table cut
        to it, the adapters' products among them, and the loop's `keys`, a source's each, whole."""
        from .pass_rules import weighed_rows

        tables = self.read_parameters(keys)
        at, rows = weighed_rows(at, tables._replace(keys=None))
        return jnp.asarray(at, jnp.float32), rows._replace(keys=tables.keys)

    def __call__(self, values, at=None, keys=None, valid=None):
        # The values' cotangent leaves only with the query's scale and kernel gradients formed, the
        # mixture recomputed from its operands in the reverse mode (a launch of its meaning, `bind`): XLA
        # otherwise puts those reductions over every token off to the step's end, holding the fp32 keys and
        # values live across layers and an exit-gated loop's unrolled passes (row 11713). A call a
        # quantization may own or a caller watches runs as it is (`watched_or_owned`). An anchored site's
        # sources are a tuple of `[B, S, D]` arrays, exactly as many as it reads, its rows' weights `at` and,
        # where it reads them, the loop's `keys` of those sources (`identity_keys`), and those it reads where
        # not all (`valid`, `anchored_departure`'s). Its tables are the launch's last operand, the one whose
        # reads wait for the cotangent and whose gradients leave with the values' (`derivatives._launched`).
        if self.anchored is not None:
            attended, operands = self._anchored_read(values, at, keys, valid)
        else:
            read = depth_rectified if self.rectified else depth_attended
            operands = (values, (self.scale, self.kernel, *((self.bias,) if self.rectified else ())))
            attended = functools.partial(_read, read, norm_eps=self.norm_eps,
                                         normalize_values=self.normalize_values, scaled=self.scaled)
        return attended(*operands) if watched_or_owned(self) else _bound_read(attended, operands)

    def shifted(self, state, values, at, keys=None, valid=None) -> AppliedShift:
        """An anchored site's read (`__call__`) applied to the stream `state` it departs from: the stream it
        hands on and the shift that stream retained (`AppliedShift`), the departure added inside the read's
        launch, so no wide copy of the stream leaves it. A call a watch, a provider or a quantization takes
        (`watched_or_owned`) is the module's own call, which they see, its departure then added apart."""
        if watched_or_owned(self):
            return shifted_input(state, self(values, at, keys, valid))
        return _bound_shift(state, *self._anchored_read(values, at, keys, valid))

    def _anchored_read(self, values, at, keys, valid):
        """An anchored site's read of its operands and those operands, its tables last."""
        assert self.anchored is not None, "a mixing site's read moves no stream it departs from"
        at, tables = self.weighed_parameters(at, keys)
        operands = (tuple(values), at, valid, tables)
        read = functools.partial(_anchored, starts=self.anchored, eps=self.norm_eps, scaled=self.scaled)
        return read, operands


def _bound_read(attended, operands):
    # A launch's last operand is its tables' (`derivatives._launched`): its reverse reads them once their
    # cotangent has arrived and returns the values' cotangents with their gradients formed.
    return bind(Statement("test_a_bound_launch_holds_every_order", meaning=attended),
                Realization(attended, launch=True))(*operands)


def _bound_shift(state, attended, operands) -> AppliedShift:
    """`state` shifted by the read `attended` of `operands` (`shifted_input`) as one launch of the read and
    the shift (`_bound_read`): the launch hands on the stream in its own dtype, never the wide departure; a
    read whose last source is the stream's partial offset (`partial_offset`) shifts it itself, rounded
    once."""
    values = operands[0]
    if values and _is_partial(values[-1]) and values[-1].state is state:
        shifting = functools.partial(_offset_shifted, attended)
        shifted = bind(Statement("test_a_bound_launch_holds_every_order", meaning=shifting),
                       Realization(shifting, launch=True))(*operands)
        return AppliedShift(shifted, state, at_least_fp32(state.dtype))
    shifting = functools.partial(_state_shifted, attended)
    shifted = bind(Statement("test_a_bound_launch_holds_every_order", meaning=shifting),
                   Realization(shifting, launch=True))(state, *operands)
    return AppliedShift(shifted, state, at_least_fp32(state.dtype))


def _offset_shifted(attended, *operands):
    """The read `attended` of `operands` shifting the stream its last source's partial offset is of."""
    return attended(*operands, state=operands[0][-1].state)


def _state_shifted(attended, state, *operands):
    """The read `attended` of `operands`, whole sources, shifting the stream `state` it departs from."""
    return attended(*operands, state=state)


def partial_offset(state, opened):
    """The stream `state`'s partial offset from `opened` (`state - opened`), a read's last source, formed
    where its read walks it (`kernels.mixed_sources.Partial`): never a whole array."""
    from .kernels.mixed_sources import Partial

    return Partial(state, opened)


def _is_partial(source) -> bool:
    from .kernels.mixed_sources import Partial

    return isinstance(source, Partial)


def _leaf(source):
    """A source's array: a partial offset's stream."""
    return source.state if _is_partial(source) else source


def _layer_rows(parameters, start: int, count: int):
    """`count` layers' rows of stacked `parameters`, from their layer `start` (a bank's or a sub-block's)."""
    return jax.tree.map(lambda table: table[start:start + count], parameters)


class LayerRows(NamedTuple):
    """A run of layers' reads' rows (`ReadBank`, `SpanReads`), one a layer: each layer's own read's, and its
    feed-forward's (`ResidualReads.sublayers`), None where its layers read once."""

    read: Any
    mid: Any = None


@struct.dataclass
class ReadBank:
    """A run of layers reading the same completed offsets and their own partial offset. The
    layer's query and bias (and its feed-forward's, `LayerRows.mid`) are the only inputs that vary along the
    scan axis."""

    sources: tuple[jax.Array, ...]
    opened: jax.Array
    weights: RowWeights
    """The reads' row weights, `ActiveRows` where a watched site's own call cuts its tables by them."""
    parameters: LayerRows
    first: int = struct.field(pytree_node=False)
    starts: tuple[float, ...] = struct.field(pytree_node=False)
    eps: float = struct.field(pytree_node=False)
    scaled: bool = struct.field(pytree_node=False, default=True)
    differential: bool = struct.field(pytree_node=False, default=False)
    """Whether its layers' mixers difference their attention against the stream before their reads
    (`ResidualReads.differential_attention`, `PassRead`)."""
    writes: WriteSpec | None = None
    """The run's write control (`pass_rules.WriteSpec`): its attention layers' before their output projection;
    None where it controls none."""

    @classmethod
    def over(cls, sources, opened, weights, first, sites, keys=None, mid_sites=(), *, differential=False,
             writes: WriteSpec | None = None):
        """Stack the sub-block after its first read, which has no partial offset yet; `keys`, the loop's of
        the sources its layers read, where they read them (`DepthAttention.identity_keys`); `mid_sites`, its
        layers' feed-forwards' reads where they read apart (`ResidualReads.sublayers`), as many sources as
        their layers'."""
        def stacked(sites):
            return jax.tree.map(lambda *values: jnp.stack(values),
                                *(site.read_parameters(keys) for site in sites))

        rows = LayerRows(stacked(sites), stacked(mid_sites) if mid_sites else None)
        return cls(sources, opened, jnp.asarray(weights, jnp.float32), rows, first,
                   sites[0].anchored, sites[0].norm_eps, sites[0].scaled, differential, writes)

    def rows(self, first: int, count: int):
        return _layer_rows(self.parameters, first - self.first, count)

    def read(self, state, parameters):
        """A layer's read of the stream `state` by its rows `parameters`, and its operands."""
        read = functools.partial(_anchored, starts=self.starts, eps=self.eps, scaled=self.scaled)
        return read, ((*self.sources, partial_offset(state, self.opened)), self.weights, None, parameters)


@struct.dataclass
class PassRead:
    """A later pass's layer's read, handed to the layer (`DecoderBlock`) where it reads more of it than its
    shifted input: the shift its read left in the stream it was handed (`applied`, `shifted_input`), the
    stream before which its mixer's differential reads (`differential`,
    `ResidualReads.differential_attention`), and its feed-forward's read where its sublayers read apart
    (`ResidualReads.sublayers`): its run's `bank` (`ReadBank`, `PeriodReads`), whose departure it takes at
    the stream past the layer's mixer by its own row `parameters` (`LayerRows.mid`), None where its layer
    reads once; and that read's `site` where a watch, a provider or a quantization takes its call
    (`watched_or_owned`), which the layer then calls, as its read's site is (`DepthAttention.shifted`;
    row 17114), a module Flax lifts into the layer's transforms as an operand of its call."""

    applied: AppliedShift
    bank: ReadBank | PeriodReads | None = None
    parameters: Any = None
    differential: bool = struct.field(pytree_node=False, default=False)
    site: DepthAttention | None = None
    write_slot: WriteSlot | None = None

    @property
    def apart(self) -> bool:
        """Whether its layer's feed-forward reads apart (`ResidualReads.sublayers`)."""
        return self.bank is not None

    def stream(self, state):
        """`state`, a stream with the layer's read's shift in it, without the shift."""
        return self.applied.unshifted(state)

    def departure(self, state):
        """The shift moving `state`, the stream past the mixer with the layer's read's shift in it, to the
        stream plus the feed-forward's read's departure: the read taken at the stream itself (its partial
        offset the mixer's update among it), less the layer's read's shift."""
        assert self.bank is not None, "a layer whose sublayers read once takes no feed-forward's read"
        stream = self.stream(state)
        if self.site is None:
            return bank_departure(self.bank, stream, self.parameters) - self.applied.wide()
        values = (*self.bank.sources, partial_offset(stream, self.bank.opened))
        return self.site(values, self.bank.weights, self.parameters.keys) - self.applied.wide()


@struct.dataclass
class SpanState:
    """A scan over a residual-read pass's sub-blocks carries this beside the stream (`SpanReads`): the stream
    its current sub-block opened at, each finished sub-block's offset as the stream holds it (`finished`
    `[blocks, ...]`, a later evaluation's sources; None in a first pass, which reads none), each one's offset
    in at least float32 (`written`, the pass's point), and the current sub-block's place."""

    opened: jax.Array
    finished: jax.Array | None
    written: Any
    index: jax.Array
    writes: tuple[jax.Array, ...] | None = None

    def closed(self, out: jax.Array) -> SpanState:
        """The state past the sub-block that ends at `out`."""
        index = self.index
        written = jax.lax.dynamic_update_index_in_dim(
            self.written, out.astype(self.written.dtype) - self.opened.astype(self.written.dtype), index, 0)
        finished = None if self.finished is None else jax.lax.dynamic_update_index_in_dim(
            self.finished, (out - self.opened).astype(self.finished.dtype), index, 0)
        return SpanState(out, finished, written, index + 1, self.writes)

    def carried(self, out: jax.Array) -> SpanCarry:
        """The stream past the sub-block that ends at `out` beside the state past it (`closed`)."""
        return SpanCarry(out, self.closed(out))


class SpannedBundle(NamedTuple):
    """Typed `(sown, saved_steps)` residuals returned beside `SpanOffsets.endpoints` by a window-captured
    `spanned_run` (`loop_window._dedup_window_passes`)."""

    sown: object
    saved_steps: object


class SpannedRecord(NamedTuple):
    """One pass's shared endpoint history and its scans' saved values, handed back on window replay."""

    endpoints: jax.Array
    bundles: tuple[SpannedBundle, ...]


class SpanCarry(NamedTuple):
    """The stream and its `SpanState`, what a scan over a residual-read pass's sub-blocks carries and returns
    (`SpanReads`)."""

    stream: jax.Array
    state: SpanState


@struct.dataclass
class SpanReads:
    """A residual-read pass whose sub-blocks repeat one period of layers, run as one scan of that period (the
    stack's periodic run, `decoder_stack._scanned_runs`), each iteration a sub-block and its carry the stream
    and its `SpanState`, so a pass traces one sub-block whatever its count. A first pass's records each
    sub-block's offset and reads nothing (`parameters` None). A later evaluation's layers each read the
    stream's `fixed` sources (the block's input, the last estimate's offsets, the memory's read), the pass's
    finished sub-blocks and their own sub-block's partial offset, every site's sources padded to the last
    sub-block's count and the ones it does not read masked (`PeriodReads`): `parameters` each layer's
    query, bias padded to those slots, adapters, weights `ω` padded alike, and whether it reads a partial
    offset (none at a sub-block's first layer), one row a layer from the span's `first` (`LayerRows.read`; its
    feed-forwards' alike, `LayerRows.mid`, under `ResidualReads.sublayers`)."""

    fixed: tuple[jax.Array, ...]
    weights: jax.Array | None
    parameters: LayerRows | None
    state: SpanState
    first: int = struct.field(pytree_node=False)
    period: int = struct.field(pytree_node=False)
    eps: float = struct.field(pytree_node=False, default=0.0)
    scaled: bool = struct.field(pytree_node=False, default=True)
    differential: bool = struct.field(pytree_node=False, default=False)
    """Whether its layers' mixers difference their attention against the stream before their reads
    (`ResidualReads.differential_attention`, `PassRead`)."""
    capture_bundle: bool = struct.field(pytree_node=False, default=False)
    replay_record: tuple[jax.Array, SpannedBundle] | None = None
    writes: WriteSpec | None = None
    """The sub-blocks' write control (`pass_rules.WriteSpec`), each controlled layer's prior and tables
    stacked over the sub-blocks; None where it controls none."""

    def rows(self, first: int, count: int):
        assert self.parameters is not None, "a first pass's sub-blocks read nothing"
        start = first - self.first
        return jax.tree.map(lambda table: table[start:start + count], self.parameters)

    def at(self, state: SpanState, parameters,
           writes: WriteSpec | None = None) -> PeriodReads | WriteSpec | None:
        """The reads of the sub-block `state` opens, its layers' rows `parameters`, beside its write control
        `writes`; a first pass, reading nothing, its write control alone."""
        if self.parameters is None:
            return writes
        assert state.finished is not None
        read = span_reading(self, self.fixed, self.weights, state.opened, state.finished, state.index,
                            parameters)
        return dataclasses.replace(read, writes=writes)


def split_period_rows(rows: LayerRows, index: jax.Array, *, groups: tuple[tuple[int, int], ...],
                      fixed_count: int, finished_count: int) -> tuple[LayerRows, ...]:
    """Pre-slice a sub-block's stacked `LayerRows` per run group `(start, size)` and fold each layer's
    `valid` mask into the `partial` slot outside `jax.vjp(..., saveable_args=False)` so no per-layer slices
    or `valid` masks are constructed and retained as opaque residuals inside a saved pullback."""
    base_valid = jnp.concatenate([
        jnp.ones((fixed_count,), jnp.float32),
        (jnp.arange(finished_count) < index).astype(jnp.float32),
    ])

    def split_entry(entry, start: int, size: int):
        if entry is None:
            return None
        sliced = jax.tree.map(lambda leaf: leaf[start] if size == 1 else leaf[start:start + size], entry)
        partial = sliced[2]
        if size == 1:
            valid = jnp.concatenate([base_valid, jnp.reshape(partial, (1,)).astype(jnp.float32)])
        else:
            valid = jnp.concatenate([
                jnp.broadcast_to(base_valid, (size, base_valid.shape[0])),
                partial[:, None].astype(jnp.float32),
            ], axis=-1)
        return (sliced[0], sliced[1], jax.lax.stop_gradient(valid), *sliced[3:])

    return tuple(LayerRows(split_entry(rows.read, start, size), split_entry(rows.mid, start, size))
                 for start, size in groups)


def merge_period_rows(parts: tuple[LayerRows, ...], template: LayerRows, *,
                      groups: tuple[tuple[int, int], ...]) -> LayerRows:
    """Reassemble per-group cotangents produced for `split_period_rows` back into `template`'s `LayerRows`
    shapes (zeroing the non-differentiable `partial` slot)."""
    def merge_entry(group_entries: tuple, tmpl_entry):
        if tmpl_entry is None:
            return None

        def cat_slot(slot_idx: int):
            if slot_idx == 2:
                return jnp.zeros_like(tmpl_entry[2])
            expanded = [
                jax.tree.map(lambda leaf, sz=size: leaf[None] if sz == 1 else leaf, entry[slot_idx])
                for (_, size), entry in zip(groups, group_entries, strict=True)
            ]
            return jax.tree.map(lambda *xs: jnp.concatenate(xs, axis=0), *expanded)

        return tuple(cat_slot(idx) for idx in range(len(tmpl_entry)))

    return LayerRows(
        merge_entry(tuple(part.read for part in parts), template.read),
        merge_entry(tuple(part.mid for part in parts), template.mid),
    )


def span_reading_slots(bank: SpanReads, fixed: tuple[jax.Array, ...],
                       finished_slots: tuple[jax.Array, ...], weights: jax.Array | None,
                       opened: jax.Array, index: jax.Array, parameters,
                       split_groups: tuple[tuple[int, int], ...] = ()) -> PeriodReads:
    """`span_reading` over pre-split `finished_slots` (a tuple of `blocks - 1` `[...]` arrays) and optional
    pre-split `parameters` (`split_period_rows`), passed verbatim as primal arguments into
    `jax.vjp(..., saveable_args=False)` so neither `fixed`, the slots, nor per-layer table slices/`valid`
    masks are retained as opaque residuals (`spanned.spanned_run`)."""
    sources = (*fixed, *finished_slots)
    valid = (None if split_groups else jnp.concatenate([
        jnp.ones((len(fixed),), jnp.float32),
        (jnp.arange(len(finished_slots)) < index).astype(jnp.float32),
    ]))
    return PeriodReads(sources, opened, jnp.asarray(weights, jnp.float32), valid, parameters, 0, bank.eps,
                       bank.scaled, bank.differential, split_groups)


def span_reading(bank: SpanReads, fixed: tuple[jax.Array, ...], weights: jax.Array | None, opened: jax.Array,
                 finished: jax.Array, index: jax.Array, parameters) -> PeriodReads:
    """The reads of a sub-block of `bank`'s pass (its form: `eps`, `scaled`, `differential`), the
    `index`th, opened at `opened`, over the stream's `fixed` sources and the pass's finished sub-blocks'
    offsets `[blocks, ...]` (those from `index` on read as none) under the reads' row `weights`, its
    layers' rows `parameters`: its sources the fixed ones and every finished slot but the last (`split_slots`:
    one split of the whole axis, its transpose a concatenation)."""
    from .pass_rules import split_slots

    return span_reading_slots(bank, fixed, split_slots(finished)[:-1], weights, opened, index, parameters)


@struct.dataclass
class PeriodReads:
    """One sub-block's reads inside a scan over a pass's sub-blocks (`SpanReads.at`): its sources, the stream
    it opened at, the reads' row weights, which sources but its partial offset it reads (`valid`, one where
    it does, zero where not; None when pre-split into each layer's `parameters` by `split_period_rows`), and
    its layers' rows (`SpanReads.parameters`' layout, `LayerRows`: each layer's tables, the weights `ω` its
    stream gives its sources and whether it reads a partial offset), one a layer from `first`."""

    sources: tuple[jax.Array, ...]
    opened: jax.Array
    weights: jax.Array
    valid: jax.Array | None
    parameters: Any
    first: int = struct.field(pytree_node=False)
    eps: float = struct.field(pytree_node=False)
    scaled: bool = struct.field(pytree_node=False, default=True)
    differential: bool = struct.field(pytree_node=False, default=False)
    """Whether its layers' mixers difference their attention against the stream before their reads
    (`ResidualReads.differential_attention`, `PassRead`)."""
    split_groups: tuple[tuple[int, int], ...] = struct.field(pytree_node=False, default=())
    writes: WriteSpec | None = None

    def rows(self, first: int, count: int):
        if self.split_groups:
            return self.parameters[self.split_groups.index((first - self.first, count))]
        return _layer_rows(self.parameters, first - self.first, count)

    def read(self, state, parameters):
        """A layer's read of the stream `state` by its rows `parameters`, and its operands."""
        if len(parameters) == 4:
            tables, starts, partial, fixed_scores = parameters
        else:
            tables, starts, partial = parameters
            fixed_scores = None
        if self.valid is None:
            valid = partial
        else:
            valid = jax.lax.stop_gradient(
                jnp.concatenate([self.valid, jnp.reshape(partial, (1,)).astype(self.valid.dtype)]))
        read = functools.partial(_masked, eps=self.eps, scaled=self.scaled)
        sources = (*self.sources, partial_offset(state, self.opened))
        return read, (sources, self.weights, starts, valid, fixed_scores, tables)


def bank_departure(bank: ReadBank | PeriodReads, state, parameters) -> jax.Array:
    """A run's layer's departure from the stream `state` by its rows `parameters`, one launch of its read."""
    return _bound_read(*bank.read(state, parameters))


def bank_shifted(bank: ReadBank | PeriodReads, state, parameters) -> AppliedShift:
    """`state` shifted by a run's layer's read by its rows `parameters` (`bank_departure`), the read and the
    shift one launch (`_bound_shift`)."""
    return _bound_shift(state, *bank.read(state, parameters))


@struct.dataclass
class AppliedShift:
    """The shift a read left in the stream it was handed: that stream (`state`) and the stream the read
    handed on (`shifted`), each in the stream's dtype, so no wide copy of the stream outlives the read; the
    shift itself (`wide`), their difference in the read's wide `dtype`, formed where it is read."""

    shifted: jax.Array
    state: jax.Array
    dtype: Any = struct.field(pytree_node=False)

    def wide(self) -> jax.Array:
        """The shift the stream retained, its rounding among it."""
        return self.shifted.astype(self.dtype) - self.state.astype(self.dtype)

    def unshifted(self, out) -> jax.Array:
        """`out`, the stream past the layer the shifted stream entered, the shift taken back off it, so the
        stream keeps the layer's own update."""
        return (out.astype(self.dtype) - self.wide()).astype(out.dtype)


def shifted_input(state, departure) -> AppliedShift:
    """`state` moved by a read's `departure` as its dtype holds it, and the shift it retained."""
    shifted = (state.astype(departure.dtype) + departure).astype(state.dtype)
    return AppliedShift(shifted, state, departure.dtype)


def depth_query(kernel: jax.Array, scale: jax.Array | None, wide) -> jax.Array:
    """A depth site's pseudo-query `[..., D]` in `wide`: its `kernel` `[..., D, 1]` by its gain `scale` `[...,
    D]`, or alone where it holds none (`gained=False`)."""
    query = kernel[..., 0].astype(wide)
    return query if scale is None else scale.astype(wide) * query


def depth_attended(values: jax.Array | tuple[jax.Array, ...], scale: jax.Array, kernel: jax.Array, *,
                   norm_eps: float, normalize_values: bool, scaled: bool = False) -> jax.Array:
    """`DepthAttention`'s mixture of `values` `[B, S, n, D]`, or its parts (`depth_read`), by its query's
    `scale` `[D]` and `kernel` `[D, 1]`, in `values`' dtype (`depth_read`'s of one query)."""
    query = depth_query(kernel, scale, at_least_fp32(jax.tree.leaves(values)[0].dtype))
    return depth_read(values, query[:, None], norm_eps=norm_eps, normalize_values=normalize_values,
                      scaled=scaled)[:, :, 0]


def depth_rectified(values: jax.Array, scale: jax.Array, kernel: jax.Array, bias: jax.Array, *,
                    norm_eps: float, normalize_values: bool, scaled: bool = False) -> jax.Array:
    """A rectified site's read of `values` `[B, S, n, D]` (DCA's GRN-v3, Fig. 3): each source's keys at
    unit RMS scored against the query `scale * kernel` `[D]` (the contraction `computed_einsum`'s, in the
    sources' compute dtype under the run's precision, over the root of the width where `scaled`), each
    source weighed feature by feature by the rectified sum of its score and its row of `bias` `[n, D]`, in
    at least fp32, and the weighted sources (their keys where `normalize_values`) summed, in `values`'
    dtype. A zero kernel with a unit bias sums the sources as they are."""
    wide = at_least_fp32(values.dtype)
    query = depth_query(kernel, scale, wide)
    keys = residual_rmsnorm(values, norm_eps)
    scores = computed_einsum('bsnd,dq->bsnq', keys, query[:, None], dtype=values.dtype)[..., 0].astype(wide)
    if scaled:
        scores = scores * jnp.asarray(keys.shape[-1] ** -0.5, wide)
    weights = jax.nn.relu(scores[..., None] + bias.astype(wide))
    summed = (keys if normalize_values else values).astype(wide)
    return jnp.sum(summed * weights, axis=2).astype(values.dtype)


def depth_read(values: jax.Array | tuple[jax.Array, ...], queries: jax.Array, *, norm_eps: float,
               normalize_values: bool, scaled: bool = False) -> jax.Array:
    """`values` `[B, S, n, D]` mixed over their `n` sources by each of `queries` `[D, q]` (each a
    `DepthAttention`'s pseudo-query, `scale * kernel`), `[B, S, q, D]` in `values`' dtype: the sources read
    and normalized once for every query (keys at unit RMS, their statistics in fp32), each query's softmax
    over the sources in fp32, and both contractions in `values`' compute dtype under the run's precision
    (`dew.nn.precision.computed_einsum`: a bf16 run's Tensor Cores, `ACCURATE`'s exact float32; row 12918).
    With `normalize_values` the mixture sums the sources as their keys read them; with `scaled` each score
    is over the root of the width. Sources that lie apart are a tuple of such arrays, in order, each read
    where it lies (`split_sources`)."""
    parts = values if isinstance(values, tuple) else (values,)
    keys = tuple(residual_rmsnorm(part, norm_eps) for part in parts)
    mixed = depth_mixed(keys, queries, keys if normalize_values else parts, scaled=scaled)
    return mixed.astype(parts[0].dtype)


def depth_mixed(keys: tuple[jax.Array, ...], queries: jax.Array, values: tuple[jax.Array, ...], *,
                scaled: bool = False) -> jax.Array:
    """`values`, parts `[B, S, n_i, D]` of a site's sources, summed over all of them by one softmax over the
    sources of `keys` (alike) against each of `queries` `[D, q]`, `[B, S, q, D]` in at least fp32: the scores
    and the sum `computed_einsum`'s, in the sources' compute dtype under the run's precision, each score over
    the root of the width `D` in at least fp32 where `scaled`, before its softmax."""
    compute = values[0].dtype

    def summed(weights: jax.Array, part: jax.Array) -> jax.Array:
        return computed_einsum('bsnq,bsnd->bsqd', weights, part, dtype=compute)

    scores = [computed_einsum('bsnd,dq->bsnq', part, queries, dtype=compute) for part in keys]
    if scaled:
        wide = at_least_fp32(scores[0].dtype)
        scores = [each.astype(wide) * jnp.asarray(queries.shape[0] ** -0.5, wide) for each in scores]
    if len(scores) == 1:
        return summed(jax.nn.softmax(scores[0], axis=2), values[0])
    # The scores alone are joined, a few floats a token: the sources stay where they lie.
    weights = jnp.split(jax.nn.softmax(jnp.concatenate(scores, axis=2), axis=2),
                        list(itertools.accumulate(part.shape[2] for part in keys))[:-1], axis=2)
    return functools.reduce(jnp.add, map(summed, weights, values))


def _anchored(values, at, valid, tables, *, starts, eps, scaled, state=None):
    """An anchored site's read (`DepthAttention.__call__`) of its operands."""
    return anchored_departure(values, starts, at, tables, norm_eps=eps, scaled=scaled, valid=valid,
                              state=state)


def _masked(values, at, starts, valid, fixed_scores, tables, *, eps, scaled, state=None):
    """A sub-block's read in a scan over its pass's sub-blocks (`PeriodReads`) of its padded operands."""
    return anchored_departure(values, starts, at, tables, norm_eps=eps, scaled=scaled, valid=valid,
                              state=state, fixed_scores=fixed_scores)


def _read(read, values, parameters, **options):
    """A mixing site's read (`depth_attended`, `depth_rectified`) of its operands."""
    return read(values, *parameters, **options)


@whole_first
def anchored_departure(values, starts, at, tables: ReadTables, *, norm_eps: float, scaled: bool = True,
                       valid: jax.Array | None = None, state: jax.Array | None = None,
                       fixed_scores: jax.Array | None = None) -> jax.Array:
    """An anchored site's departure (`DepthAttention.anchored`) from the stream that gives each of its sources
    `values` (a tuple of `[B, S, D]` arrays, or `[B, S, M, D]` a multi-stream residual's, which `at` weighs
    alike over its streams) the weight `starts` (`ω`), in at least float32:

        D = Σ_s ((ω_s + β_s) alpha_s - ω_s) v_s,    alpha = n softmax_s(score_s),

    `score_s = q · RMSNorm(v_s) (/ √D) + q_loop · k_s` each source's: its content query `q` against its
    normalized rows, over the root of the width where `scaled`, and where the read holds identity queries, its
    identity query against the loop's key of the source (each query its `tables`' rows weighed by `at`); `β`
    the `tables`' bias `[rows, n, D]` weighed by `at` `[..., rows]`. Every value is float32's (or wider
    sources'), its scores and shares, the departure and the stream the adapters read. The softmax is taken
    over exactly its `n` sources, as each one's exponent over their mean (one at equal scores, exactly, where
    `n` times a softmax would round), less their stopped maximum. At a zero query, identity query and bias
    every share is one and the departure exactly zero. A read of no bias is a mixture
    (`ResidualReads.anchored` False, LoopRes's): the softmax mixture of its sources replaces the stream, `D =
    Σ_s (softmax_s(score_s) - ω_s) v_s`. `valid` `[n]`, where given, one at each source it reads among
    `values` (a sub-block's read in a scan over its pass's sub-blocks, `PeriodReads`, its sources padded to
    the last sub-block's count, each one it does not read zero and weighed zero): one it does not read takes
    no share and is no term of the softmax, its mean over the ones it reads. Its last source may be the
    stream's partial offset (`partial_offset`), in its dtype as `state - opened` is wherever it is formed;
    with `state`, the stream it departs from (that offset's own, or one its whole sources are read beside),
    the read hands on that stream plus the departure (and the adapters' term), in its dtype, rounded once:
    an adapted read whose time rows weigh each batch row's tokens alike in its second product's epilogue
    (`_adapted_shift`), whichever form its sources take, where its launches run (`_shift_launches`) and its
    tokens fill a tile of them (`_under_a_tile`: a decode step's token does not). A read of
    one and no adapters is one pass over the sources where Rime's launch runs (`kernels.mixed_sources`,
    `mixed_sources.launches`: a GPU's, its sources in a dtype it computes), the offset formed where it reads
    it and the shifted stream its one write; a read of whole sources XLA's arithmetic unless the run names the
    mixed read's kernel (`generation.chosen(mixed_sources=...)`), which its selector then admits or refuses,
    as it does any read the run names it for (a CPU's, a float64 one's); any other (a CPU's or a TPU's, or a
    float64 read's at its own width, row 17743) is XLA's arithmetic (`_formed_departure`), the offset formed
    as `state - opened`, which XLA fuses into the read and its consumers as it fuses the adapters' products: a
    kernel's operands and fp32 departure formed around them moved a looped 40-layer B300 step's XLA traffic
    from 368.6 to 730.8 GB (row 17566)."""
    from .kernels import generation, mixed_sources, selection

    values = tuple(values)
    # The sources it reads a boolean mask of them (`valid > 0`), whichever arithmetic reads it: no cotangent.
    valid = None if valid is None else jnp.asarray(valid) > 0
    adapted = tables.adapter_a is not None and tables.adapter_b is not None
    partial = _is_partial(values[-1])
    shifted_partial = state is not None and partial and state is values[-1].state
    # Priced only where a shift is offered (adapters): a decode step's tokens read XLA's. A scalar time's
    # read, on a target whose receipt prefers XLA's departure (`scalar_time_prefers_xla`), forms its
    # departure in XLA within `adapted_shift_bound` (`xla_epilogue`), whose single-pass row-tiled pullback it
    # keeps, rather than XLA autodiff saving its intermediates a layer of a scanned loop at a time.
    on_xla = adapted and _under_a_tile(values)
    xla_epilogue = adapted and fixed_scores is not None and scalar_time_prefers_xla(values, at)
    if adapted and not on_xla and _shift_launches(values) and (
            _batch_rows(at, _leaf(values[0])) is not None
            or tables.bias is None
            or mixed_sources.launches(values)):
        # Preserve `Partial(state, anchor)` into `rows_per_shard` so an Explicit shard with one local example
        # forms the offset inside `adapted_read.adapted_shift_bound` and reuses `state` without eager
        # materialization; only form whole sources locally if the shard's grouped GEMM actually runs.
        # A site's starts, its stated floats, a constant of the shift's program; an array of them (a scan's
        # layer row, concrete or traced) an operand of its map.
        stated = isinstance(starts, tuple)
        read = functools.partial(_adapted_shift, norm_eps=norm_eps, scaled=scaled,
                                 shifted_partial=shifted_partial, xla_epilogue=xla_epilogue)

        def shifting(values, at, state, fixed_scores, tables, valid, *operand):
            return (read(values, at, state, starts if stated else operand[0], tables, valid,
                         fixed_scores=fixed_scores),)
        # Each shard's own rows (`mixed_sources.rows_per_shard`): one unified tensor-core shift path
        # (`_adapted_shift`, rows 18759, 18901).
        operands = (values, jnp.asarray(at), None if shifted_partial else state, fixed_scores, tables, valid,
                    *(() if stated else (jnp.asarray(starts),)))
        return mixed_sources.rows_per_shard(shifting, operands, residual_axes(_leaf(values[0])), (True,),
                                            rowed=2)[0]
    whole = not partial or (state is not None and not shifted_partial)
    # Whole sources, or a read no launch takes, read XLA's arithmetic by default, which fuses it into the read
    # and its consumers; a run naming the mixed read's kernel has its selector take any read (admitted, or
    # refused, by it). An adapted read is its shift's (the grouped products' choice), never the mixed read's.
    named = selection.forced(generation.Choice.MIXED_SOURCES)
    if adapted or (named is None and (whole or not mixed_sources.launches(values))):
        # XLA's arithmetic. Of tables held as one copy a device (a training step's on a mesh,
        # `sharding.Replicas`) on each shard's own rows with its own copy (`mixed_sources.rows_per_shard`), so
        # the tables' gradients stay in the copies, summed once a step where XLA summed them over the devices
        # at every read (row 19614); else of the tables whole (`sharding.whole_tables`).
        stated = isinstance(starts, tuple)

        def departed(formed, at, fixed_scores, tables, valid, *operand):
            return (_formed_departure(formed, starts if stated else operand[0], at, tables, norm_eps=norm_eps,
                                      scaled=scaled, valid=valid, fixed_scores=fixed_scores),)

        operands = (tuple(_formed(value) for value in values), jnp.asarray(at), fixed_scores, tables, valid,
                    *(() if stated else (jnp.asarray(starts),)))
        axes = residual_axes(_leaf(values[0]))
        departure = (mixed_sources.rows_per_shard(departed, operands, axes, (True,), rowed=1)
                     if held_as_copies(tables) else departed(*whole_tables(operands)))[0]
    else:
        leaf = _leaf(values[0])
        known = _known(tables, at_least_fp32(leaf.dtype), values)
        departure, = mixed_sources.whole_mixed_sources(
            values, at, tables.queries, kind="mixture" if tables.bias is None else "anchored", starts=starts,
            bias=tables.bias, known=known, valid=valid, norm_eps=norm_eps, scaled=scaled,
            shifted=shifted_partial, axes=residual_axes(leaf))
        if shifted_partial:
            return departure
    return departure if state is None else (state.astype(departure.dtype) + departure).astype(state.dtype)


def _formed(source):
    """A read's source as XLA reads it: a partial offset formed whole, `state - opened` in the stream's
    dtype."""
    return source.state - source.anchor if _is_partial(source) else source


def _batch_rows(at, value) -> int | None:
    """The batch rows an adapted read's time rows `at` weigh alike, each its tokens' (`TimeReads`: `[B, 1,
    rows]`, or a scalar time's `[rows]`, one), as its one product's groups take them (`_adapted_shift`);
    None where they weigh each token its own (`[B, S, rows]`), which `_adapted_shift` reads on GPUs,
    a mixture's shift launch as its one group elsewhere (`anchored_departure`), XLA's arithmetic otherwise."""
    weights = jnp.shape(at)
    if len(weights) == 1:
        return 1
    if any(extent != 1 for extent in weights[1:-1]) or value.shape[0] != weights[0]:
        return None
    return weights[0]


def scalar_time_prefers_xla(values, at) -> bool:
    """Whether a global per-pass scalar-time adapted read (`ndim(at) == 1`) takes XLA departure with batched
    fixed-source scores over the hooked shift launch: where no launch runs it (`_shift_launches`), where the
    grouped products are named XLA's (`generation.chosen(grouped_matmul=...)`), and where none is named, on
    a target whose receipt measured XLA ahead (`grouped_cells.adapted_shift_prefers_xla`); a named launch
    (`'mosaic'`) takes the shift. The one decision the read (`anchored_departure`) and its pass's
    fixed-source precompute (`spanned.span_reads`) both read (row 19292)."""
    from .kernels import generation, grouped_cells, selection

    if jnp.ndim(at) != 1:
        return False
    if not _shift_launches(values):
        return True
    if (named := selection.forced(generation.Choice.GROUPED_MATMUL)) is not None:
        return named == 'xla'
    return (generation.backend() == "gpu"
            and grouped_cells.adapted_shift_prefers_xla(generation.gpu_target().generation))


def _under_a_tile(values) -> bool:
    """Whether an adapted read's tokens are fewer than one tile of its shift's launch holds, on a GPU whose
    grouped products no caller names Mosaic's: a decode step's one token. The launch would pad every source
    and side to its tile's rows, a launch each, and multiply rows no token holds, where XLA forms the token's
    departure in the reduction its adapters' product is (`_formed_departure`). Its launch a grouped product's,
    a kernel a run names for them names it (`xla_products.under_a_tile` reads the rows each shard of its map
    holds, `mixed_sources.shard_rows`, and the GPU alone)."""
    from .kernels import generation, mixed_sources, selection
    from .kernels.xla_products import under_a_tile

    return (selection.forced(generation.Choice.GROUPED_MATMUL) in (None, "xla")
            and under_a_tile(mixed_sources.shard_rows(values, residual_axes(_leaf(values[0])))))


def _shift_launches(values) -> bool:
    """Whether an adapted read by time rows its departure and shift in its second product's epilogue
    (`_adapted_shift`): where that product's launches run, a GPU's or a TPU's (`generation.backend`, as
    `gemm` dispatches its epilogue, `xla_products._on_platform`), its first product's inputs choosing their
    own arithmetic (`mixed_sources.adapter_inputs`); a CPU's, or a float64 read's at its own width (row
    17743), XLA's arithmetic (`_formed_departure`), no portable program of the hooked product a source's
    equations each."""
    from .kernels import generation

    wide = jnp.dtype(jnp.float64)
    return (generation.backend() != "cpu"
            and all(jnp.dtype(leaf.dtype) != wide for leaf in jax.tree.leaves(values)))


def _score_per_token_fixed(source: jax.Array, queries: jax.Array | Replicas, at_over: jax.Array, *,
                           eps: float, factor: jax.Array | None, wide) -> jax.Array:
    """Compute `[L, *lead]` fixed-source scores for one source `[*lead, D]` under per-token weights `at_over`
    a tile of tokens a trip (`mixed_sources.over_row_tiles`, `fitting_tile`: 1x HBM read per fixed
    source, `[tile, L, r]` intermediates within the source's own bytes, ordinary matmul precision, no static
    `L * r` cap); a source split by its features scores every site at once, its `[L, ..., r]` a few
    columns a token. Its row map reads each device's own copy of `queries`
    where the loop's passes hold them so (`sharding.Replicas`, `replica_operand`): the map's transpose leaves
    each device's partial gradient in its copy, summed once a program, not at each fixed source's map (row
    19779); every other read takes them whole."""
    from .kernels import mixed_sources
    from .precision import rms_statistics
    from .sharding import (
        automatic_axes,
        explicit_spec,
        manual_map,
        replica_operand,
        spec_partitions,
        typed_mesh,
    )

    whole = whole_tables(queries)
    sites, knots, width = whole.shape

    def local_tiled(src_local: jax.Array, at_local: jax.Array, qs: jax.Array) -> jax.Array:
        lead = src_local.shape[:-1]
        tokens = math.prod(lead)

        def score_rows(rowed) -> tuple:
            v_c, at_c = rowed
            wide_c = v_c.astype(wide)
            inv_c = rms_statistics(wide_c, eps)[1][..., 0]
            dots_r = jnp.einsum('td,lrd->tlr', wide_c, qs, preferred_element_type=wide)
            scored_c = jnp.einsum('tlr,tr->tl', dots_r, at_c, preferred_element_type=wide) * inv_c[:, None]
            return (), scored_c if factor is None else scored_c * factor

        rowed = (src_local.reshape(tokens, width),
                 jnp.broadcast_to(at_local, (*lead, knots)).reshape(tokens, knots))
        _, scored = mixed_sources.over_row_tiles(score_rows, rowed)
        return jnp.moveaxis(scored, -1, 0).reshape(sites, *lead)

    src_spec = explicit_spec(source)
    if src_spec is None:
        return local_tiled(source, at_over, whole)
    parts = spec_partitions(src_spec.spec, source.ndim)
    lead_parts, feat_part = parts[:-1], parts[-1]
    if feat_part is None:
        with typed_mesh(source):
            if automatic_axes():
                at_spec = jax.sharding.PartitionSpec(
                    *(entry if ext == source.shape[axis] else None
                      for axis, (entry, ext) in enumerate(zip(lead_parts, at_over.shape[:-1], strict=True))),
                    None)
                out_spec = jax.sharding.PartitionSpec(None, *lead_parts)
                taken, held, own = replica_operand(queries)
                return manual_map(
                    lambda src_local, at_local, copy: local_tiled(src_local, at_local, own(copy)),
                    (src_spec.spec, at_spec, held),
                    out_spec,
                )(source, at_over, taken)
        return local_tiled(source, at_over, whole)
    # Feature-sharded Explicit array: rank-preserving, every site at once (`[L, ..., r]`, a few columns a
    # token), its contraction over the split width summed as the mesh types it.
    wide_src = source.astype(wide)
    inv = rms_statistics(wide_src, eps)[1][..., 0]
    dots_r = jnp.einsum('...d,lrd->l...r', wide_src, whole, preferred_element_type=wide)
    scored = jnp.einsum('l...r,...r->l...', dots_r, at_over, preferred_element_type=wide) * inv[None, ...]
    return scored if factor is None else scored * factor


def batched_fixed_scores(tables: ReadTables, fixed: tuple[jax.Array, ...], weights, *,
                         eps: float, scaled: bool) -> jax.Array | None:
    """Precompute `q_l · RMSNorm(v_f) (/ sqrt(D))` across all `L` sites of a spanned pass for every fixed
    source `v_f` once (1x HBM read and 1x inv-RMS per fixed source instead of `L`x inside the scan) for both
    XLA departure and Mosaic `_adapted_shift` (row 18901). Supports global 1D `weights` `[r]`, batch-row
    `weights` `[B, 1, ..., r]`, and arbitrary per-token weights via row-tiled contractions
    (`_score_per_token_fixed`) under the run's ordinary matmul precision policy."""
    from .precision import rms_statistics
    from .sharding import explicit_spec

    if not fixed or tables.adapter_a is None or tables.adapter_b is None:
        return None
    # Its tables whole (`sharding.whole_tables`): a precompute over every site's layer stack, no read's map;
    # its queries as the passes hold them beside, for its per-token weights' row maps
    # (`_score_per_token_fixed`).
    held = tables.queries
    tables = whole_tables(tables)
    leaf = _leaf(fixed[0])
    wide = at_least_fp32(leaf.dtype)
    at_w = jnp.asarray(weights, wide)
    queries = tables.queries.astype(wide)
    factor = jnp.asarray(queries.shape[-1] ** -0.5, wide) if scaled else None
    batch_rows = _batch_rows(at_w, leaf)
    if at_w.ndim == 1 or batch_rows is not None:
        if at_w.ndim == 1:
            q_all = jnp.einsum('r,lrd->ld', at_w, queries, preferred_element_type=wide)
            eq = '...d,ld->l...'
        else:
            assert batch_rows is not None
            at_b = at_w.reshape(batch_rows, -1)
            if (src_spec := explicit_spec(leaf)) is not None:
                want = jax.sharding.PartitionSpec(src_spec.spec[0], None)
                if (at_spec := explicit_spec(at_b)) is None or at_spec.spec != want:
                    at_b = jax.sharding.reshard(at_b, jax.sharding.NamedSharding(src_spec.mesh, want))
            q_all = jnp.einsum('br,lrd->lbd', at_b, queries, preferred_element_type=wide)
            eq = 'b...d,lbd->lb...'

        def score_of(source: jax.Array) -> jax.Array:
            wide_src = source.astype(wide)
            inv = rms_statistics(wide_src, eps)[1][..., 0]
            scored = jnp.einsum(eq, wide_src, q_all, preferred_element_type=wide) * inv[None, ...]
            return scored if factor is None else scored * factor
    else:
        from .pass_rules import over_streams

        at_over = over_streams(at_w, leaf.ndim)
        copies = over_replicas(lambda table: table.astype(wide), held)

        def score_of(source: jax.Array) -> jax.Array:
            return _score_per_token_fixed(source, copies, at_over, eps=eps, factor=factor, wide=wide)

    return jnp.stack([score_of(source) for source in fixed], axis=-1)


def _adapted_shift(values, at, state: jax.Array | None, starts, tables: ReadTables,
                   valid: jax.Array | None, *, norm_eps: float, scaled: bool,
                   shifted_partial: bool = False, fixed_scores: jax.Array | None = None,
                   xla_epilogue: bool = False, interpret=None) -> jax.Array:
    """Unified adapted anchored/mixture read on the shared tensor-core GEMM contraction (rows 17674, 17943,
    18759, 18901), its operands prepared once inside `adapted_read.adapted_shift_bound`."""
    from .kernels import adapted_read, mixed_sources

    assert tables.adapter_a is not None and tables.adapter_b is not None  # an adapted read's (its caller's)
    leaf = _leaf(values[0])
    wide = at_least_fp32(leaf.dtype)
    batch_rows = _batch_rows(at, leaf)
    gpu_packed = mixed_sources.launches(values)
    use_shifted = not xla_epilogue and (
        (batch_rows is not None and tables.bias is not None and (batch_rows > 1 or not gpu_packed))
        or (tables.bias is None and (not gpu_packed or not any(_is_partial(value) for value in values)))
    )
    return adapted_read.adapted_shift_bound(
        values, at, state, starts, tables.queries, tables.bias,
        _known(tables, wide, values), valid,
        tables.adapter_a, tables.adapter_b, fixed_scores, norm_eps=norm_eps, scaled=scaled,
        shifted_partial=shifted_partial, use_shifted=use_shifted, xla_epilogue=xla_epilogue,
        axes=residual_axes(leaf), interpret=interpret)


def _formed_departure(values, starts, at, tables: ReadTables, *, norm_eps: float, scaled: bool = True,
                      valid: jax.Array | None = None, fixed_scores: jax.Array | None = None) -> jax.Array:
    """`anchored_departure` of whole sources `values` through Toolkit's one portable implementation
    (`mixed_sources.portable_departure`, rows 17746 and 17781), rank-preserving on Explicit-sharded leading
    axes, plus the adapters' products over its normalized stream."""
    from .kernels import mixed_sources
    from .kernels.xla_products import small_product
    from .pass_rules import over_streams

    wide = at_least_fp32(values[0].dtype)
    at_over = over_streams(at, values[0].ndim)
    adapted = tables.adapter_a is not None and tables.adapter_b is not None
    departed, normed = mixed_sources.portable_departure(
        values, starts, at_over, tables.queries, bias=tables.bias,
        known=_known(tables, wide, values), valid=valid, norm_eps=norm_eps,
        scaled=scaled, stream=adapted, normalize_stream=adapted, fixed_scores=fixed_scores,
        stream_dtype=values[0].dtype)
    if normed is not None:
        assert tables.adapter_b is not None  # an adapted read's (`adapted`)
        # Each product the sources' compute dtype's (`computed_einsum`: a bf16 run's Tensor Cores), summed in
        # float32.
        low = _adapted_low(normed, at, tables, values[0])
        departed += small_product('...rk,rkd->...d', low, tables.adapter_b, dtype=values[0].dtype)
    return departed


def _adapted_low(normed, at, tables: ReadTables, source) -> jax.Array:
    """An adapted read's first adapter product of its normalized stream `normed` in its sources' compute
    dtype (`source`'s, a bf16 run's Tensor Cores, summed in float32), each row's `[..., rows, k]` weighed by
    its time rows `at` (the low-rank maps' results interpolated: their factors interpolated instead would
    cross neighbouring rows' terms), in at least float32: the one product both finishes read
    (`_formed_departure`'s, `_adapted_shift`'s)."""
    from .kernels.xla_products import small_product
    from .pass_rules import over_streams

    assert tables.adapter_a is not None  # an adapted read's (its callers')
    low = small_product('...d,rdk->...rk', normed, tables.adapter_a, dtype=source.dtype)
    return low * over_streams(at, source.ndim).astype(at_least_fp32(source.dtype))[..., None]


@overload
def _known(tables: ReadTables[jax.Array], wide, values) -> jax.Array | None: ...


@overload
def _known(tables: ReadTables[jax.Array | Replicas], wide, values) -> jax.Array | Replicas | None: ...


def _known(tables: ReadTables, wide, values) -> jax.Array | Replicas | None:
    """Each row's identity query against each source's key, `[rows, n]`, where the read holds identity
    queries; None, none. Its product sized by the tokens each device's read of `values` holds
    (`mixed_sources.shard_rows`), whose rows weigh it. Of tables held as one copy a device
    (`sharding.Replicas`), each copy's beside the whole tables' (`sharding.over_replicas`)."""
    from .kernels import mixed_sources
    from .kernels.xla_products import small_product

    if tables.identities is None:
        return None
    assert tables.keys is not None  # an identity query reads the loop's keys (`read_parameters`)
    tokens = mixed_sources.shard_rows(values, residual_axes(_leaf(values[0])))
    return over_replicas(lambda identities, keys: small_product(
        '...d,nd->...n', identities.astype(wide), keys.astype(wide), tokens=tokens), tables.identities,
        tables.keys)
