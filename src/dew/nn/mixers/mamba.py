"""Mamba: the selective state-space mixer (Gu & Dao 2023, arXiv 2312.00752).

Each of the `D` inner channels carries its own `[N]` state:

    h_t <- exp(dt_t A) * h_t-1 + dt_t B_t x_t          y_t = h_t . C_t + D x_t

`A = -exp(A_log)` is `[D, N]`, a decay per channel and state dimension, so
unlike Mamba-2's scalar per head (`dew.nn.mixers.mamba2`) the recurrence is
no masked matmul; it runs as a linear scan. `dt_t = softplus(dt_proj(dt_raw) +
dt_bias)`, formed as the scan reads it, is the selective step, from a
rank-`time_step_rank` projection, and `B_t`,
`C_t` are `[N]` per token, shared by every channel.

dew computes transformers 5.16.1's `MambaMixer` (modeling_mamba.py:285-482):
`in_proj` yields `[x, z]`, the depthwise causal conv with its bias runs over
`x` with silu after, `x_proj` yields `[dt, B, C]`, `dt_proj` widens the step,
its fp32 bias and the softplus added as the scan reads it
(`recurrence_algebra.selective_step`), the scan
(`mamba_selective_scan`, 175-282) runs in fp32, the `D` skip is added and
the output gated by `silu(z)` before `out_proj`. The decode step is
`mamba_selective_state_update` (129-172). Parameter names are the
checkpoint's: in_proj, conv1d/{weight,bias}, x_proj, dt_proj/{kernel,bias},
A_log, D, out_proj.

The scan runs in chunks of `chunk_size` tokens: within a chunk the
recurrence over `(exp(dt A), dt B x)` a token at a time, unrolled
(`ssm.affine_states`; the reference's `combine_fn`, 231-234, scans the
same pairs associatively), and across chunks the carried `[B, D, N]` state.
Mamba's block has no feed-forward (`MambaBlock`, 505-529: norm, mixer,
residual), which `CausalTransformer` spells as an `mlp_features` of 0.
"""

from __future__ import annotations

import dataclasses
import functools
import math
from typing import ClassVar

import jax
import jax.numpy as jnp
from flax import linen as nn
from flax.typing import Dtype, PrecisionLike
from jax.typing import DTypeLike

from dew.nn.activations import silu
from dew.nn.blocks import normal_kernel
from dew.nn.dense import Dense
from dew.nn.flops import conv_flops, projection_flops, ssd_flops
from dew.nn.inputs import PLAIN_CALL, MixerCall, sequence_blocks
from dew.nn.joined import projected_output
from dew.nn.kernels import (
    forked_documents,
    generation,
    recurrence_algebra,
    recurrence_forked,
    recurrence_selective,
)
from dew.nn.kv_cache import Opened, compute_dtype
from dew.nn.linear import (
    DepthwiseConv1d,
    Heads,
    held_call,
    held_scan,
    over_sequence,
    scan_cache,
    sequence_conv,
    sequence_entered,
    sequence_split,
)
from dew.nn.mixer_base import MixerBase, MixerContext
from dew.nn.norms import RMSNorm, RmsRead
from dew.nn.precision import accumulated, accurate_exp, at_least_fp32, broadcast_summed, float32_dot_general
from dew.nn.residuals import Residual, recurrence_output
from dew.nn.sharding import (
    explicit_placement,
    explicit_spec,
    rows_like,
    spec_partitions,
    varying_like,
    with_partitions,
)
from dew.nn.ssm import UNROLLED, affine_states

CHUNK_SIZE = UNROLLED
"""Tokens per recurrence chunk (`ssm.affine_states`): its straight-line block
(`ssm.UNROLLED`), the most a chunk takes (`_chunk_checked`). Each chunk
materialises its `[B, C, D, N]` decays and writes, so the chunk bounds the
scan's memory; the output does not depend on it."""


def _chunk_checked(chunk_size: int) -> int:
    """`chunk_size`, a chunk's tokens, where a chunk takes it: 1 to the tokens
    `ssm.affine_states` runs straight-line (`ssm.UNROLLED`, row 8796); refused
    otherwise, by the layer as it is built and by `selective_scan` called
    alone."""
    if not 1 <= chunk_size <= UNROLLED:
        raise ValueError(f"chunk_size counts tokens per chunk, 1 to {UNROLLED} (ssm.affine_states runs a "
                         f"chunk straight-line), got {chunk_size}")
    return chunk_size


def _spread(t: jax.Array, channels: int) -> jax.Array:
    """`t` `[B, C, N]` broadcast over `channels` as `[B, C, D, N]` by doubling concatenations, then sliced:
    every order of its derivative transposes it with JAX's own rules as a balanced tree of halves, so B's
    and C's gradients sum their channels pairwise, as the recurrence's autodiff reduces a token's, where a
    broadcast's transpose became a dot of the channels in turn (row 8563); zeros past the channels, which
    a slice's transpose pads, add exactly."""
    spread = t[:, :, None, :]
    while spread.shape[2] < channels:
        spread = jnp.concatenate([spread, spread], axis=2)
    return spread[:, :, :channels]


def _readout(channels: int, states: jax.Array, C: jax.Array, *, precision: jax.lax.PrecisionLike = None,
             preferred_element_type: DTypeLike | None = None) -> jax.Array:
    """`sum_n C_n h_n` `[B, C, D]` of `states` `[B, C, D, N]` and `C` `[B, C, N]` spread over the channels
    (`_spread`), placed as the states' batch dimensions are where an Explicit axis splits them, the
    contracted states whole as `C` is: the readout's product at `precision`, the portable math's where None
    (`recurrence_algebra.state_precision`; a wide CPU sum states its own, `accumulated`)."""
    spread = _spread(C, channels)
    placed = explicit_spec(states)
    if placed is not None:
        partitions = (*spec_partitions(placed.spec, 3)[:3], None)
        own = explicit_placement(jax.typeof(spread))
        batch = (jax.sharding.PartitionSpec(*partitions) if own is None
                 else with_partitions(own.spec, partitions))
        spread = jax.sharding.reshard(spread, jax.sharding.NamedSharding(placed.mesh, batch))
    precision = recurrence_algebra.state_precision() if precision is None else precision
    return jnp.einsum('bcdn,bcdn->bcd', states, spread, precision=precision,
                      preferred_element_type=preferred_element_type)


def selective_scan(x, dt, A, B, C, D, state=None, starts=None, chunk_size: int = CHUNK_SIZE, *,
                   forked: forked_documents.Forked | None = None):
    """`mamba_selective_scan` (modeling_mamba.py:175-282) after the softplus.

    `x` and `dt` `[B, S, D]`, `A` `[D, N]`, `B` and `C` `[B, S, N]`, `D` `[D]`;
    returns `(output [B, S, D], state [B, D, N])` computed in `at_least_fp32`,
    the output cast back and the state left so (a decode cache holds it
    unrounded). `starts` `[B, S]` marks packed documents' first tokens,
    whose entering state drops. A call shorter than a chunk scans its own
    length, so a decode step is the recurrence's one step. A forked call
    (`forked`, `recurrence_chunk.Chunk.loads`; `state` `[B, S', D, N]` its
    table's given states) walks its documents in place, each taking its state
    up at its first token from its table, the given ones then those its
    documents store at their last tokens (`_forked_row`); the final state is
    the row's last.
    """
    chunk_size = _chunk_checked(chunk_size)
    dtype, work = x.dtype, at_least_fp32(x.dtype)
    x, dt, A, B, C, D = (jnp.asarray(t, work) for t in (x, dt, A, B, C, D))
    batch, length, channels = x.shape
    chunk_size = min(chunk_size, length)
    pad = (chunk_size - length % chunk_size) % chunk_size
    # The skip's `D` spread through Dew's one broadcast (`precision.broadcast_summed`), so its gradient sums
    # over every token at fp32 or wider whatever the rows' layout: JAX's implicit broadcast summed it in fp32
    # in the rows' own order, a forked row's 1.5 to 1.9 times as far from float64 as its documents' own rows
    # over 32 rows (row 14320).
    skip = x * broadcast_summed(D, x.shape, (2,))

    def chunks(t):  # [B, S, ...] -> [NC, B, C, ...], chunks leading for the scan
        return sequence_blocks(t, chunk_size, leading=True)

    # A padded step is dt 0, which neither decays nor writes, and no reset.
    resets = jnp.zeros((batch, length), jnp.bool_) if starts is None else jnp.asarray(starts, jnp.bool_)

    def scanned(h, step, taken=None):
        """A chunk's scan from `h`: its last state and its reads; a token not `taken` `[B, C]` (where given,
        a forked segment's tokens outside it) carrying the state before it by selection."""
        x_c, dt_c, B_c, C_c, reset_c = step   # [B, C, D] twice, [B, C, N] twice, [B, C]
        # The kernels' decay (`recurrence_algebra.selective_decay`), zero at a reset.
        kept = 1.0 - reset_c[..., None, None].astype(work)
        decay = recurrence_algebra.selective_decay(dt_c[..., None], A, kept)
        write = (dt_c * x_c)[..., None] * _spread(B_c, channels)
        # The chunk's states a token at a time from the state entering it (`ssm.affine_states`).
        states = affine_states(decay, write, h, axis=1,
                               taken=None if taken is None else taken[..., None, None])
        # The readout's contraction over the states as it was (`portable_einsum`'s, its accumulation policy),
        # each channel its own batch: C spread over the channels inside the product, so a wide sum widens C
        # itself and rounds its cotangent after the channels' tree.
        read = accumulated(functools.partial(_readout, channels), states, C_c)
        return states[:, -1], read

    if forked is not None:
        # A row's documents walked in place, the rows mapped, their most segments bound outside the map.
        def rowed(t, fill=0):  # [B, S, ...] -> [B, NC, C, ...], padded with `fill`
            padded = jnp.pad(t, ((0, 0), (0, pad)) + ((0, 0),) * (t.ndim - 2), constant_values=fill)
            return jnp.moveaxis(chunks(padded), 0, 1)

        loads, stores, _ = forked.tokens(length)
        loads, stores = rowed(loads, -1), rowed(stores)
        walk = functools.partial(_forked_row, scanned, documents=forked.loads.shape[1], held=forked.held,
                                 segments=forked_documents.Forked.most_segments(loads), length=length)
        out, last = jax.vmap(walk)(rowed(x), rowed(dt), rowed(B), rowed(C), loads, stores,
                                   jnp.asarray(state, work))
        out = out.reshape(batch, length + pad, channels)[:, :length] + skip
        return out.astype(dtype), last
    steps = tuple(chunks(t) for t in (x, dt, B, C, resets))
    # The state carried as every step's operand varies (`varying_like`): inside a shard_map that checks
    # varying axes, a step's state varies as its rows do, which a carry must enter as.
    carried = varying_like(rows_like(jnp.zeros((batch, channels, A.shape[-1]), work), x) if state is None
                           else jnp.asarray(state, work), *steps, A)
    if pad:
        # The padding's tokens carry the state by selection: the final state the last token's, bit for bit
        # (a padded step's `1 h + 0` turned `-0` to `+0`, row 13721).
        taken = chunks(jnp.ones((batch, length), jnp.bool_))
        final, out = jax.lax.scan(lambda h, step: scanned(h, step[:-1], step[-1]), carried, (*steps, taken))
    else:
        final, out = jax.lax.scan(scanned, carried, steps)
    out = jnp.moveaxis(out, 0, 1).reshape(batch, length + pad, channels)[:, :length] + skip
    return out.astype(dtype), final


def _forked_row(scanned, x, dt, B, C, loads, stores, given, *, documents: int, held: int, segments,
                length: int):
    """A forked row's selective scan (`selective_scan`'s), its documents walked in place: its segments in
    token order (`forked_documents.Forked.segment_origins`), a segment a document's tokens within one chunk,
    each from the state entering it, the chunk's own where its document continued from the chunk before,
    else its document's, taken up from the table at its first token (the stored slots as the segments
    before left them, so a document stores and a later one of the same chunk loads); each segment its
    chunk's scan with every other token the identity step (its operands zero: a unit decay, no write, no
    read), its state stored in its document's slot where it ends a storing document and carried on, the
    state a segment opening the next chunk continues.
    Its operands a row's chunks `[NC, C, ...]`, each token's load and store `[NC, C]`
    (`forked_documents.Forked.tokens`), its table's given states `[S', D, N]`; `(outputs [NC, C, D], the
    row's last state)`. The segments are at most the chunks and the documents, each a chunk's work; the
    walk's steps past `segments`, every row's most (`Forked.most_segments`), are skipped, and a row's own
    sentinels past its last change nothing. Each segment's scan is checkpointed (`segment`: its residuals the
    state entering it and its indices; the table's reads and writes selects, whose derivatives keep their
    slots alone), its reads the walk's own outputs, each segment's laid into its chunk of the row as it is
    read (a chunk's segments hold disjoint tokens), so its temporaries are the row's and the table's and a
    state a trip, not a chunk's operands or reads a trip."""
    chunks, count = loads.shape
    place = jnp.arange(count)
    origins = forked_documents.Forked.segment_origins(loads, documents)
    zero = jnp.zeros_like(given[0])

    @jax.checkpoint
    def segment(state, taken, load, chunk, origin, through, real):
        """A segment's scan over its chunk from the state entering it (`state`, its chunk's own where it
        takes no table load, else `taken`, its document's from the table), every token outside it the
        identity step, its operands zero before any arithmetic (another document's infinite write, B = inf
        at dt = 0, no NaN here, forward or back) and its state carried by selection, so the state it leaves
        is its last token's, bit for bit (an identity step's `1 h + 0` turned `-0` to `+0`, row 13721):
        `(the state it leaves, its reads, zero outside it)`, a sentinel's (not `real`) `state` and zeros.
        Checkpointed, its residuals its inputs, a state or two and scalars a trip: the row's operands the
        walk's, no trip's slices or masks."""
        memory = jnp.where(load < 0, state, taken)
        # Its tokens, the row's padding past its `length` none of them.
        inside = (place >= origin) & (place <= through) & real & (chunk * count + place < length)
        step = tuple(jnp.where(inside[:, None], t[chunk], 0.0) for t in (x, dt, B, C))
        left, read = scanned(memory[None], tuple(t[None] for t in (*step, jnp.zeros((count,), bool))),
                             inside[None])
        return jnp.where(real, left[0], state), jnp.where(inside[:, None], read[0], 0.0)

    def walked(carried, at):
        state, table, outputs = carried
        first = origins[at]
        real = first < chunks * count
        chunk, origin, through = forked_documents.Forked.segment_span(first, origins[at + 1], chunks, count)
        # A segment taking no table load opens its chunk and continues the one before: the last segment's
        # state, its chunk's end.
        load = loads[chunk, origin]
        taken = recurrence_forked.table_read(given, table, load)
        state, reads = segment(state, taken, load, chunk, origin, through, real)
        table = recurrence_forked.table_stored(table, jnp.where(real, stores[chunk, through], 0), state)
        # Its reads laid into its chunk of the row (a chunk's segments hold disjoint tokens), carried: a
        # linear add, so no trip keeps a chunk's reads beside the row (row 7380's review: stacked a trip
        # each, a 2,048-token row at a bound of 2,048 held 65 times its packed output).
        return (state, table, outputs.at[chunk].add(reads)), None

    def step(carried, at):
        return jax.lax.cond(at < segments, walked, lambda carried, at: (carried, None), carried, at)

    table = jnp.zeros((held, *zero.shape), zero.dtype)
    outputs = jnp.zeros((chunks, count, x.shape[-1]), x.dtype)
    (last, _, outputs), _ = jax.lax.scan(step, (zero, table, outputs), jnp.arange(chunks + documents))
    return outputs, last


class Mamba(nn.Module):
    """The token mixer of a Mamba layer, `MambaMixer` (modeling_mamba.py:285-482).

    `intermediate_size` is the config's `expand * hidden_size`, `state_size`
    each channel's `N`, and `time_step_rank` the width of the raw step.

    The decode state is `ssm_state` `[B, D, N]` and `conv_state` `[B, K-1, D]`
    in the `cache` collection (`held_scan`); a call holding it scans from
    the held state. Padded rows (`attention_metadata.valid`) are zeroed
    before the projection and take a zero step, and packed documents
    (`segment_ids`) run as if alone.
    """

    # A call over forks and a server's mixed call (`dew.nn.kv_cache.AdmittedRows`), each row its own state.
    reads: ClassVar[frozenset[str]] = frozenset({"forks", "admitted"})
    """Of the call's `MIXING` fields (`dew.nn.inputs.MixerCall`), the documents that continue another
    (`dew.layout.Forks`), each from the state and the conv history its parent leaves
    (`dew.nn.linear.forked_conv`, `forked_scan`)."""

    emb_features: int
    intermediate_size: int
    state_size: int = 16
    time_step_rank: int = 48
    conv_kernel: int = 4
    use_bias: bool = False
    """Whether its in and out projections add a bias: none by default, as Mamba's published `use_bias:
    false`, where Flax's Dense adds one; its conv's is `use_conv_bias`, true as published."""
    use_conv_bias: bool = True
    chunk_size: int = CHUNK_SIZE
    step_norm_eps: float | None = None
    """Where set, Jamba's RMSNorms of the raw step, B and C (`dt_layernorm`, `b_layernorm`, `c_layernorm`,
    modeling_jamba.py:488-490, 557-560) at this epsilon, between `x_proj` and the step's projection and
    the scan; None norms none, as Mamba's. `step_norm_after_cast` is their weight's place, after the cast
    to the input's dtype (Llama's RMSNorm, Jamba's) or before it."""
    step_norm_after_cast: bool = True
    init_std: float | None = None
    """Normal std of in_proj, x_proj and the conv taps; None keeps lecun normal."""
    output_init_std: float | None = None
    """Normal std of out_proj; None follows init_std."""
    dtype: Dtype | None = None
    precision: PrecisionLike = None

    @nn.nowrap
    def model_flops(self, lengths) -> float:
        """Input/output maps, conv and the recurrent state write/read, 4*D*N.

        The delta*B*x outer write and C*h read each cost 2*D*N per token.
        Pointwise exp(delta*A)*h and gates are excluded, the same MAC
        convention used for GDN/KDA and SSD, independent of chunk size.
        """
        inner = self.intermediate_size
        return (projection_flops(lengths, self.emb_features, 3 * inner)
                + projection_flops(lengths, inner, 2 * self.time_step_rank + 2 * self.state_size)
                + conv_flops(lengths, inner, inner, self.conv_kernel, groups=inner)
                + ssd_flops(lengths, 1, self.state_size, inner))

    @nn.nowrap
    def parameter_flops(self, lengths) -> float:
        """Frozen learned maps and conv, excluding the scan's state write and read (`ssd_flops`)."""
        return self.model_flops(lengths) - ssd_flops(lengths, 1, self.state_size, self.intermediate_size)

    def setup(self):
        _chunk_checked(self.chunk_size)
        dense = functools.partial(Dense, dtype=self.dtype, precision=self.precision,
                                  dot_general=float32_dot_general)
        self.in_proj = dense(2 * self.intermediate_size, use_bias=self.use_bias, name='in_proj',
                             kernel_axes=('embed', 'linear'), **normal_kernel(self.init_std))
        self.conv1d = DepthwiseConv1d(features=self.intermediate_size, kernel=self.conv_kernel,
                                      use_bias=self.use_conv_bias, init_std=self.init_std, name='conv1d')
        self.x_proj = dense(self.time_step_rank + 2 * self.state_size, use_bias=False, name='x_proj',
                            **normal_kernel(self.init_std))
        self.dt_proj = _StepProjection(self.intermediate_size, self.time_step_rank, dtype=self.dtype,
                                       precision=self.precision, name='dt_proj')
        if self.step_norm_eps is not None:
            norm = functools.partial(RMSNorm, epsilon=self.step_norm_eps,
                                     scale_after_cast=self.step_norm_after_cast)
            self.dt_layernorm, self.b_layernorm, self.c_layernorm = (
                norm(name=name) for name in ('dt_layernorm', 'b_layernorm', 'c_layernorm'))
        # The reference's init (init_mamba_weights, modeling_mamba.py:337-343):
        # A_log = log(1..N) on every channel, D ones.
        self.A_log = self.param('A_log', log_index, (self.intermediate_size, self.state_size))
        self.D = self.param('D', nn.initializers.ones, (self.intermediate_size,), jnp.float32)
        self.out_proj = dense(self.emb_features, use_bias=self.use_bias, name='out_proj',
                              kernel_axes=('attention', 'embed'),
                              **normal_kernel(self.init_std if self.output_init_std is None
                                              else self.output_init_std))

    @nn.nowrap
    def cache_spec(self, rows: int) -> dict[str, Opened]:
        """The layer's decode cache for `rows` rows (`scan_cache`): the conv's history and the state, both
        in at least fp32, where the conv and the scan run."""
        wide = at_least_fp32(compute_dtype(self, self.dtype))
        return scan_cache(rows, self.conv_kernel, self.intermediate_size, 'ssm_state',
                          (self.intermediate_size, self.state_size), wide, wide)

    @property
    def writes_squares(self) -> bool:
        """Whether the mixer returns its output projection's rows unchanged."""
        return type(self).__call__ is Mamba.__call__

    @nn.compact
    def __call__(self, x, call: MixerCall = PLAIN_CALL, *, _squares: RmsRead | None = None):
        decode = call.decode
        batch = x.shape[0]
        # A server's mixed call runs its rows' conv and scan apart, its projections on its one row.
        x, tokens, admitted = held_call(self, x, call, 'conv_state')
        valid = tokens.valid
        shards = sequence_split(decode, tokens)
        mixed, gate = jnp.split(self.in_proj(x), 2, axis=-1)
        # The conv sums its taps and the scan its states in at least fp32 (`wide`), the state held so. Under
        # the fast forms the conv's output, the scan's input, rounds to the layer's dtype, as mamba_ssm's fast
        # path (mamba_inner_fn, causal_conv1d's output) gives it, its step fp32 from the softplus; under the
        # accurate forms every operand stays wide, as the reference's torch path casts them. Held wide under
        # the fast forms, Mamba-2.8B's step at B8/T2048 planned 2,242 MiB of temporaries on an A100, 1,762
        # so, its outputs beside them past mamba_ssm's measured peak by a fifth (row 15339).
        wide = at_least_fp32(mixed.dtype)
        operand = wide if generation.numerics().accurate else mixed.dtype
        taps, bias = self.conv1d()
        if shards > 1:
            # Each shard convolves its slice reading the real tokens before it from the earlier ones
            # (`sequence_conv`); the step, B and C come token by token outside; each shard scans from
            # zero, then from the state the earlier ones leave it (`_sequence_scan`, `sequence_entered`).
            # Each channel its own conv and state, split as heads are (`Heads`); B and C every channel's.
            channels = self.intermediate_size
            convolved = over_sequence(functools.partial(_sequence_conv, dtype=operand), shards,
                                      (mixed.astype(wide), tokens.segments, valid), (taps, bias),
                                      heads=Heads(channels, channels, {0: 2, 3: 0, 4: 0}))
            xs, pre, B, C = self._projected(convolved, valid)
            out = over_sequence(functools.partial(_sequence_scan, chunk_size=self.chunk_size), shards,
                                (xs, self._step(pre, valid), B, C, tokens.starts),
                                (-accurate_exp(jnp.asarray(self.A_log, wide)), jnp.asarray(self.D, wide)),
                                heads=Heads(channels, channels, {0: 2, 1: 2, 5: 0, 6: 0}))
            # The scan's output as `held_scan` names it, a mixer's 'context' and a recurrence's 'scan'.
            out = recurrence_output(out)
        else:
            # The step, B and C a token's own projection of its convolved channels (`_projected`), on the
            # call's one row.
            out = held_scan(self, mixed, taps, bias, self._scan, (self.intermediate_size, self.state_size),
                            decode=decode, coordinates=tokens,
                            spec=self.cache_spec(admitted.rows if admitted else batch) if decode else None,
                            state_dtype=wide, conv_dtype=wide, dtype=operand, between=self._projected,
                            admitted=admitted,
                            state_spec=recurrence_selective.state_spec(recurrence_selective.channel_plan(
                                mixed, mixed, (mixed, ("rows", "time", "channels")))) if decode else None)
        if valid is not None:
            out = jnp.where(valid[:, :, None], out, 0)
        gated = out * silu(gate.astype(wide))
        return projected_output(self.out_proj, gated.astype(gate.dtype), None, _squares)

    def _scan(self, projected, *, starts, valid, held, sides=None, forked=None):
        """The selective scan of the convolved `[B, S, D]` inner channels, `projected` the channels, the step,
        B and C (`_projected`). Returns `[B, S, D]` before the gate and the state leaving it; a forked call's
        documents from its table (`forked` its `Walked`, `held` its given states,
        `recurrence_selective.selective_scan`). It reads no operand of a token's beside them (`sides`). Its
        step's pre-activation and bias go to the scan, which forms the step
        (`recurrence_selective.selective_scan`'s `dt_bias`); where tokens are padded (`valid`), the step
        formed and zeroed there before it (`_step`)."""
        del sides
        xs, pre, B, C = projected
        wide = at_least_fp32(xs.dtype)
        # The scan on the kernel its selector gives each product (`recurrence_selective.SELECTIVE`).
        rate = -accurate_exp(jnp.asarray(self.A_log, wide))
        step, bias = (pre, self.dt_proj.bias) if valid is None else (self._step(pre, valid), None)
        return recurrence_selective.selective_scan(
            xs, step, rate, B, C, jnp.asarray(self.D, wide), held, starts,
            portable=functools.partial(selective_scan, chunk_size=self.chunk_size), dt_bias=bias,
            **({} if forked is None else {'loads': forked.loads, 'stores': forked.stores,
                                          'held': forked.held}))

    def _step(self, pre, valid):
        """The step from its pre-activation `pre` (`_projected`'s) and `dt_proj`'s bias, the scan's one form
        of it (`recurrence_algebra.selective_step`), zero on padding (`valid` False), which neither decays
        nor writes the state."""
        step = recurrence_algebra.selective_step(pre, self.dt_proj.bias)
        return step if valid is None else jnp.where(valid[:, :, None], step, 0.0)

    def _projected(self, convolved, valid):
        """The scan's operands from the convolved `[B, S, D]` inner channels, token by token: the channels
        (padding zero), the step's pre-activation (the raw step, B and C from `x_proj`, then the raw step
        through `dt_proj`), B and C."""
        xs = convolved
        if valid is not None:
            xs = jnp.where(valid[:, :, None], xs, 0)
        raw, B, C = jnp.split(self.x_proj(xs), [self.time_step_rank, self.time_step_rank + self.state_size],
                              axis=-1)
        if self.step_norm_eps is not None:
            raw, B, C = self.dt_layernorm(raw), self.b_layernorm(B), self.c_layernorm(C)
        return xs, self.dt_proj(raw), B, C


def _sequence_conv(mixed, segments, valid, taps, bias, *, dtype):
    """This shard's slice of the conv, inside a `shard_map` that holds the sequence axis manual
    (`over_sequence`): each real token reading the `K-1` real tokens before it in its document, from the
    earlier shards too (`sequence_conv`)."""
    return sequence_conv(mixed, taps, bias, segments, valid, dtype=dtype)


def _sequence_scan(xs, step, B, C, starts, A, D, *, chunk_size: int):
    """This shard's slice of the selective scan, inside a `shard_map` that holds the sequence axis manual
    (`over_sequence`), from the state the earlier shards leave it (`sequence_entered`), each channel's and
    state's decay its own, `A sum(dt)`."""
    def run(state):
        return selective_scan(xs, step, A, B, C, D, state, starts, chunk_size)

    return sequence_entered(run, jnp.sum(step, axis=1)[..., None] * A, starts)


class _StepProjection(nn.Module):
    """`dt_proj`: the raw step widened to every channel, its pre-activation in the layer's dtype, and its
    bias (`bias`), which the scan adds with the softplus in at least fp32
    (`recurrence_algebra.selective_step`) as the reference adds its fp32 bias inside its scan
    (modeling_mamba.py:467-468, 203-206) and mamba_ssm's kernels take `delta_bias` with `delta_softplus`:
    the template forms the step as its walks read it, no fp32 step in memory (row 15339). The reference's
    init draws the kernel uniformly within rank ** -0.5 and the bias as the inverse softplus of a step
    (init_mamba_weights, 344-357)."""

    features: int
    rank: int
    dtype: Dtype | None = None
    precision: PrecisionLike = None

    def setup(self):
        bound = self.rank ** -0.5
        self.kernel = self.param(
            'kernel', lambda key, shape: jax.random.uniform(key, shape, jnp.float32, -bound, bound),
            (self.rank, self.features))
        self.bias = self.param('bias', inverse_softplus_step, (self.features,))

    def __call__(self, raw):
        dtype = self.dtype if self.dtype is not None else raw.dtype
        product = functools.partial(jnp.matmul, precision=self.precision)
        return accumulated(product, raw.astype(dtype), self.kernel.astype(dtype))


def log_index(key, shape):
    """`A_log = log(1..N)` along the last axis, every leading index alike: the S4D-real init, a Mamba
    channel's states' (modeling_mamba.py:339-341) and Mamba-2's heads' (modeling_mamba2.py:430-431)."""
    del key
    return jnp.broadcast_to(jnp.log(jnp.arange(1, shape[-1] + 1, dtype=jnp.float32)), shape)


def inverse_softplus_step(key, shape):
    """Mamba's timestep bias, `init_mamba_weights`' dt_proj bias
    (modeling_mamba.py:349-357) and `init_mamba2_weights`' dt_bias
    (modeling_mamba2.py:434-442) at the reference configs' defaults: a step
    log-uniform between time_step_min 0.001 and time_step_max 0.1, floored at
    time_step_floor 1e-4, then the inverse of softplus so the forward's
    softplus recovers it."""
    step = jnp.exp(jax.random.uniform(key, shape) * (math.log(0.1) - math.log(0.001)) + math.log(0.001))
    step = jnp.maximum(step, 1e-4)
    return step + jnp.log(-jnp.expm1(-step))


@dataclasses.dataclass(frozen=True)
class MambaMixer(MixerBase):
    """The `mamba` kind, by the reference config's field names
    (configuration_mamba.py). It ignores the context's attention geometry: an
    SSM has no keys to cache or positions to rotate.
    """

    residuals = (Residual.CONTEXT, Residual.SCAN, Residual.CONV)
    # Each document from the state and conv history its parent leaves (`dew.nn.linear.forked_scan`).
    reads_forks = True
    # Its cached prefill resets its state at each packed document's start (`dew.nn.linear`).
    packed_cache = True
    # A server's mixed call: its rows' recurrences apart (`dew.nn.kv_cache.AdmittedRows`), its projections
    # on the call's one row.
    mixed_step = True

    intermediate_size: int = 1536
    state_size: int = 16
    time_step_rank: int = 48
    conv_kernel: int = 4
    use_bias: bool = False
    """Whether its in and out projections add a bias: none by default, as Mamba's published `use_bias:
    false`, where Flax's Dense adds one; its conv's is `use_conv_bias`, true as published."""
    use_conv_bias: bool = True
    chunk_size: int = CHUNK_SIZE
    step_norms: bool = False
    """Whether the raw step, B and C are normed before the scan, Jamba's (`Mamba.step_norm_eps`), at the
    block's epsilon and rounding."""

    def build(self, ctx: MixerContext):
        if not ctx.causal:
            raise ValueError("mamba requires causal=True; its recurrence has no bidirectional mode")
        return functools.partial(
            Mamba,
            emb_features=ctx.emb_features,
            intermediate_size=self.intermediate_size,
            state_size=self.state_size,
            time_step_rank=self.time_step_rank,
            conv_kernel=self.conv_kernel,
            use_bias=self.use_bias,
            use_conv_bias=self.use_conv_bias,
            chunk_size=self.chunk_size,
            step_norm_eps=ctx.norm_eps if self.step_norms else None,
            step_norm_after_cast=ctx.scale_after_cast,
            init_std=ctx.init_std,
            output_init_std=ctx.output_init_std,
            dtype=ctx.dtype,
            precision=ctx.precision)
