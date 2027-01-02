"""Manifold-constrained hyper-connections: the residual as `hc_mult` streams.

GLM-5.3-Flash and DeepSeek V4 carry the residual as `hc_mult` streams,
`[B, S, H, D]`. Each sublayer reads one collapse of the streams and writes
back into all of them through a mixing they choose (mHC, Xie et al. 2026,
section 2.2 eq. 8; `Glm5NextTextHyperConnection`, modeling_glm5_next.py:219-295,
and `DeepseekV4HyperConnection`, modeling_deepseek_v4.py:867-943):

    flat  = rmsnorm(streams.reshape(B, S, H*D))          # no weight, fp32
    mixes = flat @ fn^T                                  # [(2 + H) * H]
    pre   = sigmoid(mixes[:H] * scale[0] + base[:H]) + eps
    post  = 2 sigmoid(mixes[H:2H] * scale[1] + base[H:2H])
    comb  = softmax(mixes[2H:] * scale[2] + base[2H:], over the H x H row) + eps
    comb  = sinkhorn(comb)     # hc_sinkhorn_iters alternating normalisations
    collapsed = sum_h pre[h] streams[h]                  # the sublayer's input
    streams'  = post[:, None] * sublayer(collapsed)[None, :] + comb^T @ streams

Sinkhorn-Knopp normalises columns first, then `iters - 1` rounds of rows and
columns, `eps` in each denominator, in fp32; the result is asymmetric, so it
applies transposed, `streams'[k] = sum_j comb[j, k] streams[j]`. The final
collapse is GLM's unweighted mean (modeling_glm5_next.py:298-302) or V4's
learned collapse shaped like `pre` (modeling_deepseek_v4.py:946-962), the
record's `head`.

DeepSeek-V4.1's Single-Pass mHC (arXiv 2609.19969, section 2.4.1, eq. 6)
collapses each sublayer's input by the previous site's `pre`, the stack's
first sublayer reading the first stream alone (V4.1 inference/model.py:968-994,
:1159-1163); under `single_pass` the stack carries `Carried(streams, pre)`
and the final norm reads the last site's collapse (:1268), head 'carried'.

Parameters are the checkpoints': `fn` `[(2 + H) H, H D]` in torch's `[out,
in]` layout, `base` `[(2 + H) H]` and `scale` `[3]` under `attn_hc` and
`ffn_hc`; the weighted head's `hc_fn`, `hc_base`, `hc_scale` under `hc_head`.

Qwen4-Exp's gated residual (`Qwen4ExpTextGatedResidual`,
modeling_qwen4_exp.py:941-969 in transformers 5.16.1; `hc_lowrank`) reads
and writes the streams without mixing them:

    normed = rmsnorm(streams), each stream's own statistics, (1 + w)
    weights = sigmoid(up(silu(down(normed) / H)))        # [B, S, H, D]
    read    = mean_h(weights[h] * normed[h])             # the sublayer's input
    streams'[h] = streams[h] + 2 sigmoid(inject(normed) / H)[h] * sublayer(read)

`down` is `[r, H D]` and `up` `[H D, r]` for the rank `r`; the model's head
is the read alone, with no inject, and no norm after it.

SenseNova-Loop's mHC (`MHCRouter`, modeling_sensenova_loop.py:86-157 at
sensenova/SenseNova-Loop-9B-Preview) is the same site at other settings:
no `scale` (`hc_scaled`), no floor (`hc_eps` 0, where the column-first
exp-space Sinkhorn is the reference's log-space rows-then-columns one), the
mix applied as it stands, `streams'[k] = sum_j comb[k, j] streams[j]`
(`hc_mix_transposed`), the read scaled by `hc_pre_scale`, or no mix at all
(`hc_fixed_identity`); and its streams span a range of layers (`hc_layers`),
entered at the first as the stack enters them (`enter_streams`) and collapsed leaving
the last by the head (`leave_streams`), so a loop over that range enters them on every
pass. A range the stack ends in leaves through the stack's own collapse, its
head the model's and its streams what V4's depths read (`ends_stack`); every
other range's last layer collapses them by a head of its own.
"""

from __future__ import annotations

import dataclasses
import functools
from typing import NamedTuple, overload

import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn
from flax.typing import Dtype, PrecisionLike

from dew.nn.activations import logistic, silu
from dew.nn.dense import Dense, holds_group
from dew.nn.derivatives import Realization, Statement, bind
from dew.nn.joined import (
    concatenated_dense,
    concatenates,
    gated_site_projections,
    gated_site_seam,
    mapped_with,
)
from dew.nn.protocols import ProjectionGroup

from .flops import projection_flops
from .kernels import norm_swiglu, selection
from .kernels.gemm import gemm
from .kernels.hooks import Hook, Side
from .norms import Injected, RMSNorm
from .precision import (
    at_least_fp32,
    float32_dot_general,
    float32_einsum,
    float32_matmul,
    quantized,
    rms_of_total,
    rounded_to,
    widened,
)
from .sharding import RESIDUAL, STREAMS, constrain, residual_axes, sums_first

__all__ = ["HyperConnections"]

HEADS = ('mean', 'weighted', 'carried', 'gated')


@dataclasses.dataclass(frozen=True)
class HyperConnections:
    """Holds the stream count, the Sinkhorn floor and iterations, the head
    and the schedule.

    A model names this on `hyper_connections`. The field names are the
    references' own config fields. `head` picks what collapses the streams
    before the final norm; 'carried' is the last site's `pre`, which only
    the `single_pass` schedule carries (the module doc). `hc_lowrank` makes
    the sites Qwen4-Exp's gated residual of that rank (`GatedResidual`), its
    head 'gated'.
    """

    hc_mult: int = 4
    hc_eps: float = 1e-6
    hc_sinkhorn_iters: int = 20
    head: str = 'mean'
    single_pass: bool = False
    hc_lowrank: int | None = None
    hc_scaled: bool = True
    """Whether a site scales its mixes by its own `scale` `[3]` before its `base`; SenseNova's take
    none."""
    hc_mix_transposed: bool = False
    """Whether stream k reads row k of the mix (`comb @ streams`, SenseNova's) rather than its column."""
    hc_pre_scale: float = 1.0
    """The factor on a site's read (SenseNova's `pre_scale`)."""
    hc_fixed_identity: bool = False
    """Whether the sites keep each stream as it is, no mix learned (SenseNova's `fixed_identity`)."""
    hc_layers: tuple[int, int] | None = None
    """The layers `[first, end)` the streams span, entered as the stack enters them at `first` and
    collapsed by the head leaving `end - 1` (`enter_streams`, `leave_streams`); None spans the stack,
    from the embeddings to the final norm."""

    def __post_init__(self):
        if self.hc_mult < 1:
            raise ValueError(f"hc_mult counts residual streams, got {self.hc_mult}")
        if self.hc_sinkhorn_iters < 1:
            raise ValueError(
                f"hc_sinkhorn_iters counts Sinkhorn normalisations from one, got {self.hc_sinkhorn_iters}")
        if self.head not in HEADS:
            raise ValueError(f"head collapses the streams, one of {HEADS}, got {self.head!r}")
        if self.head == 'carried' and not self.single_pass:
            raise ValueError("the carried head collapses by the pre the Single-Pass schedule "
                             "carries, so it needs single_pass")
        if (self.hc_lowrank is not None) != (self.head == 'gated') or (
                self.hc_lowrank is not None and (self.hc_lowrank < 1 or self.single_pass)):
            raise ValueError("Qwen4-Exp's gated residual (hc_lowrank, a rank of one or more) reads its "
                             "streams through its gated head, without Single-Pass, and only it does")
        if self.hc_eps < 0:
            raise ValueError(f"hc_eps floors the collapse and the Sinkhorn sums, so it is not negative, got "
                             f"{self.hc_eps}")
        if self.hc_layers is not None and not 0 <= self.hc_layers[0] < self.hc_layers[1]:
            raise ValueError(f"streams over a range of layers span [first, end), first < end, got "
                             f"{self.hc_layers}")

    @property
    def mixes(self) -> int:
        """The mixes a site's `fn` maps the streams to: `pre`, `post` and, unless the mix is fixed, the
        `H x H` mix."""
        return (2 + (0 if self.hc_fixed_identity else self.hc_mult)) * self.hc_mult

    def streamed(self, index: int) -> bool:
        """Whether layer `index` reads and writes the streams."""
        return self.hc_layers is None or self.hc_layers[0] <= index < self.hc_layers[1]

    def ends_stack(self, num_layers: int, looped: bool) -> bool:
        """Whether a stack of `num_layers` hands the final norm its streams, collapsed by its own head:
        streams over the whole stack, or a range through its last layer that no loop runs again. Any
        other range leaves through its last layer, which hands a later layer, or a later pass, the
        residual (`leave_streams`)."""
        return self.hc_layers is None or (self.hc_layers[1] == num_layers and not looped)

    @property
    def gated(self) -> bool:
        """Whether the sites are Qwen4-Exp's gated residual (`GatedResidual`)."""
        return self.hc_lowrank is not None


class Carried(NamedTuple):
    """Single-Pass mHC's residual: the streams `[B, S, H, D]` and the fp32
    `pre` `[B, S, H]` the next sublayer collapses them by."""

    streams: jax.Array
    pre: jax.Array


class DeferredWrite(NamedTuple):
    """A gated hyper-connection's streams `[B, S, H, D]` beside the previous sublayer's unwritten
    `(output, injection)` (`norms.Injected`), folded into the next `GatedResidual`'s `RMSNorm.seam`
    so the streams are read once instead of written by standalone `gated_write` and read back immediately."""

    streams: jax.Array
    output: jax.Array
    injection: jax.Array


def deferred_write(streams: jax.Array, output: jax.Array, injection: jax.Array, *,
                   match_streams: bool = False) -> DeferredWrite:
    """Build a `DeferredWrite` matching `gated_write` and `stream_rms_normalized` rounding: wider
    operands narrow to `streams.dtype` (preserving `rounded_to` on `injection`), and scanned carries
    (`match_streams=True`) also match narrower operands to `streams.dtype` so carry dtypes stay uniform."""
    dtype = streams.dtype
    if jnp.result_type(streams, output) != dtype or (match_streams and output.dtype != dtype):
        output = output.astype(dtype)
    if jnp.result_type(streams, injection) != dtype:
        injection = rounded_to(injection, dtype).astype(dtype)
    elif match_streams and injection.dtype != dtype:
        injection = injection.astype(dtype)
    return DeferredWrite(streams, output, injection)


@overload
def materialize_streams(residual: jax.Array | DeferredWrite) -> jax.Array: ...


@overload
def materialize_streams(residual: Carried) -> Carried: ...


def materialize_streams(residual: jax.Array | Carried | DeferredWrite) -> jax.Array | Carried:
    """Apply any deferred gated write (`DeferredWrite`) into its streams (`gated_write`), leaving
    ordinary arrays and `Carried` untouched."""
    if isinstance(residual, DeferredWrite):
        return gated_write(residual.streams, residual.injection, residual.output)
    return residual


def enter_streams(x: jax.Array, spec: HyperConnections) -> jax.Array | Carried:
    """The residual `[B, S, D]` entering the streams: copied into every one, `[B, S, H, D]`, with
    Single-Pass's first collapse, the first stream's (`Carried`). An mHC site's streams are stored as such:
    its mixes (`stream_mixes`), reading the broadcast itself, would widen it once for both their norm and
    their product, an fp32 copy of every stream, where stored streams are widened inside each. A gated
    site's reads (`GatedResidual`) take no mixes and fuse the broadcast where they read it."""
    streams = jnp.broadcast_to(x[:, :, None, :], (*x.shape[:2], spec.hc_mult, x.shape[-1]))
    streams = streams if spec.gated else jax.lax.optimization_barrier(streams)
    return Carried(streams, first_stream(streams)) if spec.single_pass else streams


def carried_parts(residual, spec: HyperConnections) -> tuple[jax.Array, jax.Array | None]:
    """The streams and, under Single-Pass (`spec.single_pass`), the `pre` the next sublayer collapses them
    by, from the residual `enter_streams` and the blocks hand on."""
    if not spec.single_pass:
        return residual, None
    streams, pre = residual
    return streams, pre


def leave_streams_with_streams(residual, spec: HyperConnections,
                               head: HyperHead | GatedResidual | None) -> tuple[jax.Array, jax.Array]:
    """Return `(uncollapsed_streams, collapsed)` for `CausalTransformer._collapse`, folding any
    `DeferredWrite` directly into a gated `head`'s `RMSNorm.seam` so MTP gets the materialized streams
    without a standalone `gated_write`."""
    if isinstance(residual, DeferredWrite) and spec.head == 'gated' and isinstance(head, GatedResidual):
        taken = head(residual.streams, Injected(residual.output, residual.injection))
        return constrain(taken.streams, STREAMS), taken.read
    materialized = materialize_streams(residual)
    return materialized, leave_streams(materialized, spec, head)


def leave_streams(residual, spec: HyperConnections, head: HyperHead | GatedResidual | None):
    """The streams, or Single-Pass's `Carried`, collapsed back to `[B, S, D]` by `spec.head`: the carried
    `pre`, the learned `head` (V4's, Qwen4-Exp's gated read), or their mean."""
    if isinstance(residual, DeferredWrite):
        if spec.head == 'gated' and isinstance(head, GatedResidual):
            return head(residual.streams, Injected(residual.output, residual.injection)).read
        residual = materialize_streams(residual)
    streams, pre = carried_parts(residual, spec)
    if spec.head == 'carried':
        assert pre is not None
        return collapse_by(pre, streams)
    return collapse_streams(streams, head)


def sinkhorn(comb, iters: int, eps: float):
    """Normalise `[..., H, H]` alternately `iters` times, the columns first.

    Each division carries `eps` in its denominator
    (modeling_glm5_next.py:287-290). The repeats run as one loop, which XLA
    compiles once: unrolled, 20 of them took an L4's compiler 71 s for one
    site's gradient, where the loop takes 0.5 s.
    """
    comb = comb / (jnp.sum(comb, axis=-2, keepdims=True) + eps)

    def normalized(_, comb):
        comb = comb / (jnp.sum(comb, axis=-1, keepdims=True) + eps)
        return comb / (jnp.sum(comb, axis=-2, keepdims=True) + eps)

    return jax.lax.fori_loop(0, iters - 1, normalized, comb)


@sums_first
def softmax_sinkhorn(logits, iters: int, eps: float, *, axes=None):
    """Each row's softmax of `logits` `[..., H, H]` plus `eps`, normalised alternately `iters` times
    (`sinkhorn`): one launch a pass where the selector runs Rime's (`norm_swiglu.softmax_sinkhorn`), XLA's
    loop of fusions over the whole tensor otherwise, of the logits' sums where they hold a contraction's
    partial ones (`sharding.sums_first`). `axes`, the logits' logical axes, their tokens' and each matrix's
    whole (`(..., None, None)`), place the kernel on a mesh of automatic axes, as the selector asks and the
    launch runs on each shard. No alternation normalizes the columns once, as one does (`sinkhorn`)."""
    iters = max(iters, 1)

    def portable(logits):
        return sinkhorn(jax.nn.softmax(logits, axis=-1) + eps, iters, eps)

    if norm_swiglu.sinkhorn_kernel('auto', logits, iters, eps, axes=axes) == 'rime':
        return norm_swiglu.softmax_sinkhorn(logits, iters, eps, portable, axes=axes)
    return selection.portable(norm_swiglu.SINKHORN, portable, logits)


@sums_first
def mix_streams(post, comb, output, streams, *, axes=None):
    """Write the sublayer's output into every stream over the mixed residual.

    Stream k becomes `post[k] output + sum_j comb[j, k] streams[j]`
    (modeling_glm5_next.py:1316-1318): Rime's fused `rime.mhc_stream_mix` launch on a GPU where selected
    (`norm_swiglu.STREAM_MIX`, accumulating in fp32 with one final cast to `streams.dtype` and fp32
    intermediate gradients in backward), XLA's portable arithmetic otherwise.
    """
    def portable(streams, comb, post, output):
        dtype = streams.dtype
        mixed = float32_einsum('...jk,...jd->...kd', comb.astype(dtype), streams)
        return post.astype(dtype)[..., None] * output[..., None, :] + mixed

    read_axes = residual_axes(output) if axes is None else axes
    chosen, plan = norm_swiglu.stream_mix_kernel('auto', streams, comb, post, output, axes=read_axes)
    if chosen == 'rime':
        return norm_swiglu.mhc_stream_mix(streams, comb, post, output, portable, plan=plan)
    return selection.portable(norm_swiglu.STREAM_MIX, portable, streams, comb, post, output)


class HyperConnection(nn.Module):
    """Map the streams to one site's `(post, comb, collapsed)`.

    `post` `[B, S, H]` and `comb` `[B, S, H, H]` are fp32, as the reference
    computes them, and go to `mix_streams`. `collapsed` `[B, S, D]` is in
    the streams' dtype and is what the sublayer's norm reads.
    """

    spec: HyperConnections
    emb_features: int
    norm_eps: float = 1e-5

    @nn.nowrap
    def projections(self) -> dict[str, tuple[int, int]]:
        return {'fn': (self.spec.hc_mult * self.emb_features, self.spec.mixes)}

    @nn.nowrap
    def model_flops(self, lengths) -> float:
        """The learned mapping and the comb contraction used to write the streams."""
        return self.parameter_flops(lengths) + self.mixing_flops(lengths)

    @nn.nowrap
    def parameter_flops(self, lengths) -> float:
        return projection_flops(lengths, *self.projections()['fn'])

    @nn.nowrap
    def mixing_flops(self, lengths) -> float:
        copies = self.spec.hc_mult
        return projection_flops(lengths, copies, copies * self.emb_features)

    def __call__(self, streams):
        pre, post, comb = self.mapping(streams)
        return post, comb, self.read(pre, streams)

    @nn.nowrap
    def read(self, pre, streams):
        """The sublayer's input: the streams collapsed by `pre`, scaled by `hc_pre_scale`."""
        collapsed = collapse_by(pre, streams)
        return collapsed if self.spec.hc_pre_scale == 1.0 else collapsed * self.spec.hc_pre_scale

    @nn.compact
    def mapping(self, streams):
        """The site's `(pre, post, comb)` over the streams, all fp32 (`at_least_fp32`); `comb` is laid out
        as `mix_streams` reads it, `[from, to]`."""
        spec, hc = self.spec, self.spec.hc_mult
        inputs, mix = self.projections()['fn']
        fn = self.param('fn', nn.initializers.normal(0.02), (mix, inputs), jnp.float32)
        base = self.param('base', nn.initializers.zeros, (mix,), jnp.float32)
        scale = (self.param('scale', nn.initializers.ones, (3,), jnp.float32) if spec.hc_scaled
                 else jnp.ones((3,), jnp.float32))
        # Each mix scaled by its part's scale and shifted by its base at once, its parts cut after: the
        # scale spread over its parts by one gather of fixed rows, whose reverse is one sum, where a slice of
        # `scale` and of `base` per part reversed to six pads of a few elements, a kernel each (row 16804).
        parts = np.repeat(np.arange(3), (hc, hc, mix - 2 * hc))
        mixes = stream_mixes(streams, fn, self.norm_eps)
        shifted = mixes * scale[parts] + base
        pre = logistic(shifted[..., :hc]) + spec.hc_eps
        post = 2 * logistic(shifted[..., hc:2 * hc])
        if spec.hc_fixed_identity:
            return pre, post, jnp.broadcast_to(jnp.eye(hc, dtype=post.dtype), (*post.shape, hc))
        logits = shifted[..., 2 * hc :].reshape(*mixes.shape[:-1], hc, hc)
        comb = self.comb(logits)
        # SenseNova's mix reads stream k from row k: its transpose is the `[from, to]` mix.
        return pre, post, jnp.swapaxes(comb, -1, -2) if spec.hc_mix_transposed else comb

    def comb(self, logits):
        """The site's comb from its logits `[..., H, H]`: each row's softmax plus `hc_eps`, normalised
        alternately `hc_sinkhorn_iters` times (`softmax_sinkhorn`), the module's `comb`, a call of its own."""
        return softmax_sinkhorn(logits, self.spec.hc_sinkhorn_iters, self.spec.hc_eps,
                                axes=(*RESIDUAL[:-1], None, None))


def stream_mixes(streams, fn, norm_eps: float):
    """The learned map `fn` `[mixes, hc * width]` of the streams `[..., hc, width]`, flattened per token and
    normalized without a weight (`unweighted_rmsnorm`'s rows): the mixes a hyper-connection site and its head
    read (modeling_glm5_next.py's `hc_fn` product), as `_mixes_as_written` writes them. A token's norm is
    one scale of its row, so it scales the product's `mixes` sums, not the row's `hc * width` entries: the
    row's inverse deviation of its mean square in fp32 (the 16-bit streams exact there). Its reverse, from
    each row's sum of squares and the mixes, forms the streams' cotangent in one product of the cotangent and
    `fn`, each row's cotangent scaled by its inverse deviation as the product reads it and the norm's share
    subtracted as it stores it, rounded once to the streams' dtype (`kernels.gemm.gemm`'s hooks, Rime's
    launch on a GPU), and `fn`'s gradient from the scaled cotangent against the rows: no fp32
    `[rows, hc * width]` value either way, on each device's whole rows (`norm_swiglu._per_shard`). Its
    forward mode and every order past the first are `_mixes_as_written`'s. A product a quantization rule owns
    at the site (`precision.quantized`: Qwix's, its operands' codes multiplied) is `_mixes_as_written`
    itself on each device's whole rows alike, its derivative the provider's, whose reverse reads the
    operands as the provider's forward read them."""
    owned = quantized(jnp.matmul)

    def forward(streams, fn):
        mixed, total = _written_with_total(streams, fn, norm_eps)
        return mixed, (total, mixed)

    def pulled(saved, operands, cotangent, live):
        total, mixed = saved
        streams, fn = operands
        width = streams.shape[-2] * streams.shape[-1]
        rows = streams.reshape(-1, width)
        cotangent, total = cotangent.reshape(-1, fn.shape[0]), total.reshape(-1, 1)
        scaled = functools.partial(_inverse_scaled, width=width, norm_eps=norm_eps)

        def of(side: int) -> jax.Array:
            if side == 0:
                # The norm's share of a row's cotangent, inverse^3 sum(g raw) / width, raw mixed / inverse.
                inverse = rms_of_total(total, width, norm_eps)[1]
                normed = inverse ** 2 * jnp.sum(cotangent * mixed.reshape(cotangent.shape), axis=-1,
                                                keepdims=True) / width
                return gemm(cotangent, fn, prologue=Hook(scaled, (Side(total, ('rows', None)),)),
                            epilogue=Hook(_less_normed, (Side(rows, ('rows', 'columns')),
                                                         Side(normed, ('rows', None)))),
                            out_dtype=streams.dtype).reshape(streams.shape)
            gradient = float32_dot_general(scaled(cotangent, total),
                                           rows.astype(at_least_fp32(rows.dtype)), (((0,), (0,)), ((), ())))
            return gradient.astype(fn.dtype)

        return tuple(of(side) for side in live)

    def value(streams, fn):
        return _written_with_total(streams, fn, norm_eps)[0]

    def local(streams, fn):
        meaning = functools.partial(_mixes_as_written, norm_eps=norm_eps)
        if owned:
            return meaning(streams, fn)
        return bind(Statement("test_the_fused_norms_and_products_hold_every_order", meaning=meaning),
                    Realization(value, forward=forward, pulled=pulled))(streams, fn)

    # The mixes keep none of the streams' whole dimensions: each shard's are its rows' alone, the mixes whole.
    return norm_swiglu._per_shard(local, STREAMS, (streams, fn), (False, True), whole=2, kept=0)


def _written_with_total(streams, fn, norm_eps: float) -> tuple[jax.Array, jax.Array]:
    """`_mixes_as_written` beside each row's sum of squares `[..., 1]`, the statistic its reverse reads: the
    reduction's own result, its inverse deviation formed where it is read (`rms_of_total`)."""
    flat = streams.reshape(*streams.shape[:-2], -1).astype(at_least_fp32(streams.dtype))
    total = jnp.sum(jnp.square(flat), axis=-1, keepdims=True)
    return float32_matmul(flat, fn.T) * rms_of_total(total, flat.shape[-1], norm_eps)[1], total


def _mixes_as_written(streams, fn, norm_eps: float):
    """`stream_mixes` as its formula reads, every derivative JAX's: the streams' rows in at least fp32, each
    row's inverse deviation of its mean square times its product with `fn`."""
    return _written_with_total(streams, fn, norm_eps)[0]


def _inverse_scaled(cotangent, total, *, width: int, norm_eps: float):
    """A row of the mixes' cotangent as the streams' product and `fn`'s gradient read it (`stream_mixes`):
    times the row's inverse deviation, from its sum of squares over `width` (`rms_of_total`)."""
    return cotangent * rms_of_total(total, width, norm_eps)[1]


def _less_normed(product, rows, normed):
    """The streams' cotangent from a site's mixes (`stream_mixes`): the scaled cotangent's product with `fn`,
    less each row times its share of the norm's derivative."""
    return product - widened(rows) * normed


def pre_weights(mixes, scale, base, eps: float):
    """Each stream's collapse weight from its mixes: `sigmoid(mixes * scale + base) + eps`."""
    return logistic(mixes * scale + base) + eps


def collapse_by(pre, streams):
    """`sum_h pre[h] streams[h]` in fp32 (`at_least_fp32`), back in the streams' dtype: the streams
    `[..., H, D]` summed over their own axis, the second to last, whatever their leading rank (a decoder's
    `[B, S]` or rows flattened)."""
    return jnp.sum(pre[..., None] * widened(streams), axis=-2).astype(
        streams.dtype
    )


def first_stream(streams):
    """The `pre` Single-Pass mHC's first sublayer collapses by: the first
    stream alone (V4.1 inference/model.py:1159-1163), fp32 `[B, S, H]`
    (`at_least_fp32`)."""
    return jnp.zeros(streams.shape[:3], at_least_fp32(streams.dtype)).at[..., 0].set(1.0)


class HyperHead(nn.Module):
    """Collapse the streams as DeepSeek V4 learns to, before the final norm.

    This is `pre` of the mHC mapping alone, with its own `hc_fn` `[H, H D]`,
    `hc_base` `[H]` and `hc_scale` `[1]` (modeling_deepseek_v4.py:958-962).
    """

    spec: HyperConnections
    emb_features: int
    norm_eps: float = 1e-5

    @nn.nowrap
    def projections(self) -> dict[str, tuple[int, int]]:
        return {'hc_fn': (self.spec.hc_mult * self.emb_features, self.spec.hc_mult)}

    @nn.nowrap
    def model_flops(self, lengths) -> float:
        """The learned collapse's flattened projection; sums are pointwise work."""
        return projection_flops(lengths, *self.projections()['hc_fn'])

    @nn.nowrap
    def parameter_flops(self, lengths) -> float:
        return self.model_flops(lengths)

    @nn.compact
    def __call__(self, streams):
        hc = self.spec.hc_mult
        inputs, outputs = self.projections()['hc_fn']
        fn = self.param('hc_fn', nn.initializers.normal(0.02), (outputs, inputs), jnp.float32)
        base = self.param('hc_base', nn.initializers.zeros, (hc,), jnp.float32)
        scale = self.param('hc_scale', nn.initializers.ones, (1,), jnp.float32)
        pre = pre_weights(stream_mixes(streams, fn, self.norm_eps), scale, base, self.spec.hc_eps)
        return collapse_by(pre, streams)


class GatedRead(NamedTuple):
    """A gated site's read of the streams (`GatedResidual`)."""

    read: jax.Array
    """The sublayer's input `[B, S, D]`."""
    injection: jax.Array | None
    """The streams' write weights `[B, S, H]` for the sublayer's output (`gated_write`); None at the head."""
    streams: jax.Array
    """The streams the site read `[B, S, H, D]`: those handed in plus the write it was handed."""


class GatedResidual(nn.Module):
    """One Qwen4-Exp site over the streams `[B, S, H, D]` (the module doc),
    as a `GatedRead`: the sublayer's read `[B, S, D]` and, where it `injects`,
    the streams' write weights `[B, S, H]`, else None, as the model's head.
    A site handed the write of the sublayer before it (`branch`, its output
    and injection, `norms.Injected`) adds it in its norm's residual seam
    (`RMSNorm.seam`), which reads the streams once for the sum and its norm.
    Its weights are the release's `hc_norm`, `input_mix_weight_down`,
    `input_mix_weight_up` and `block_inject_weight`."""

    spec: HyperConnections
    emb_features: int
    norm_eps: float = 1e-6
    injects: bool = True
    dtype: Dtype | None = None
    precision: PrecisionLike = None

    @nn.nowrap
    def projections(self) -> dict[str, tuple[int, int]]:
        width, rank = self.spec.hc_mult * self.emb_features, self.spec.hc_lowrank
        assert rank is not None
        return {'input_mix_weight_down': (width, rank), 'input_mix_weight_up': (rank, width),
                **({'block_inject_weight': (width, self.spec.hc_mult)} if self.injects else {})}

    @nn.nowrap
    def _down_group(self) -> ProjectionGroup:
        return ProjectionGroup.of(tuple(self.path), 'down_inject_proj',
                                  ('input_mix_weight_down', 'block_inject_weight'), self.projections())

    def projection_groups(self) -> tuple[ProjectionGroup, ...]:
        """The low-rank input and injection logits read the same normalized streams."""
        if not self.injects:
            return ()
        group = self._down_group()
        return (group,) if group.held(self.variables.get('params', {})) else ()

    @nn.nowrap
    def model_flops(self, lengths) -> float:
        """Its projections; the gating and the mean are pointwise work."""
        return sum(projection_flops(lengths, *shape) for shape in self.projections().values())

    @nn.nowrap
    def parameter_flops(self, lengths) -> float:
        return self.model_flops(lengths)

    def _site_modules(self, streams, hc: int, width: int):
        dense = functools.partial(Dense, use_bias=False, dtype=self.dtype, precision=self.precision,
                                  dot_general=float32_dot_general)
        hc_norm = RMSNorm(epsilon=self.norm_eps, scale_offset=True, groups=hc, dtype=streams.dtype,
                          name='hc_norm')
        up_proj = dense(hc * width, name='input_mix_weight_up')
        rank = self.projections()['input_mix_weight_down'][1]
        if self.injects and holds_group(self, 'down_inject_proj'):
            group = self._down_group()
            down_projs: tuple[Dense, ...] = (dense(sum(group.widths), name=group.packed),)
        else:
            down_proj = dense(rank, name='input_mix_weight_down')
            inject_proj = dense(hc, name='block_inject_weight') if self.injects else None
            down_projs = (down_proj,) if inject_proj is None else (down_proj, inject_proj)
        return hc_norm, down_projs, up_proj, rank

    @nn.compact
    def _fused_seam_site(self, streams, branch: Injected | None) -> GatedRead | None:
        _, _, hc, width = streams.shape
        hc_norm, down_projs, up_proj, rank = self._site_modules(streams, hc, width)
        fused = gated_site_seam(hc_norm, down_projs, up_proj, streams, branch,
                                rank=rank, hc=hc, injects=self.injects, axes=RESIDUAL)
        if fused is None:
            return None
        summed, read, injected = fused
        return GatedRead(read, injected, summed)

    @nn.compact
    def _apply_site(self, streams, branch: Injected | None, rime_read: bool) -> GatedRead:
        from dew.nn.kernels import gated_read

        batch, length, hc, width = streams.shape
        hc_norm, down_projs, up_proj, rank = self._site_modules(streams, hc, width)
        summed, normed = hc_norm.seam(streams.reshape(batch, length, hc * width), branch, axes=RESIDUAL)

        if rime_read and (fused := gated_site_projections(
                down_projs, up_proj, normed, rank=rank, hc=hc, injects=self.injects)) is not None:
            read, injected = fused
            return GatedRead(read, injected, summed.reshape(streams.shape))

        if len(down_projs) == 1 and self.injects:
            down, injected = self._down_group().split(down_projs[0](normed))
        elif len(down_projs) == 1:
            down, injected = down_projs[0](normed), None
        elif concatenates(down_projs, normed):
            down, injected = concatenated_dense(normed, down_projs)
        else:
            down, injected = down_projs[0](normed), down_projs[1](normed)

        def gates(rows):
            return silu(rows / hc)

        # Keep the gate producers beside their products. A row walk reads adjacent
        # streams in place, while an elementwise program stays inside the map.
        gated = functools.partial(_gated_read, hc)
        if rime_read:
            up = mapped_with(up_proj, down, gates, lambda value: value)
            if up is None:
                up = up_proj(gates(down))
            read = gated_read.read(up, normed, hc, gated, axes=RESIDUAL)
        else:
            # A choice scoped to this layer may have left Python by the
            # time the enclosing program rewrites its forward and reverse.
            if gated_read.portable_requested():
                from dew.nn.derivative_kinds import Protected
                from dew.nn.derivatives import bound_span

                gated = bound_span(Protected(), gated)
            # The read's portable arm (`selection.portable`).
            gated = functools.partial(selection.portable, gated_read.GATED_READ, gated)
            read = mapped_with(up_proj, down, gates, gated, normed)
            if read is None:
                read = gated(up_proj(gates(down)), normed)
        return GatedRead(read, None if injected is None else 2 * logistic(injected / hc),
                         summed.reshape(streams.shape))

    def __call__(self, streams, branch: Injected | None = None) -> GatedRead:
        from dew.nn.kernels import gated_read

        batch, length, hc, width = streams.shape
        flat_streams = streams.reshape(batch, length, hc * width)
        rime_read = (not self.is_initializing()
                     and gated_read.implementation(flat_streams, hc, self.dtype, axes=RESIDUAL) == "rime")
        rank = self.projections()['input_mix_weight_down'][1]
        up_bytes = batch * length * hc * width * jnp.dtype(self.dtype or streams.dtype).itemsize
        # When the expanded stream activations (`normed` + `up`, `[B, S, H * D]`) exceed the
        # streaming working-set budget and dwarf the low-rank bottleneck, recompute the cheap
        # site during backward instead of pinning 2 * H * D activations across every layer.
        if (not self.is_initializing() and rime_read and hc * width > rank * 4
                and up_bytes > norm_swiglu.streaming_working_bytes()):
            if (fused := self._fused_seam_site(streams, branch)) is not None:
                return fused

            def run(module: GatedResidual, streams_in, branch_in) -> GatedRead:
                return module._apply_site(streams_in, branch_in, rime_read=True)

            return nn.remat(
                run,
                policy=jax.checkpoint_policies.nothing_saveable,
            )(self, streams, branch)
        return self._apply_site(streams, branch, rime_read=rime_read)


def _gated_read(hc: int, up: jax.Array, normed: jax.Array) -> jax.Array:
    """A gated site's read: each of its `hc` streams' normed rows `[..., hc * D]` gated by the logistic of its
    columns of the up projection `up`, their mean over the streams `[..., D]`."""
    streams = (*up.shape[:-1], hc, up.shape[-1] // hc)
    return jnp.mean(logistic(up).reshape(streams) * normed.reshape(streams), axis=-2)


def gated_write(streams, injection, output):
    """Each stream plus the sublayer's `output` `[..., D]` at its own weight `injection` `[..., H]`
    (`GatedResidual`, modeling_qwen4_exp.py:1236-1237), their product formed in the streams' dtype, each
    widened to it first: a site's write, and the portable arithmetic of a norm's seam the write joins
    (`norms.Injected`), whose fused launch forms it so."""
    dtype = streams.dtype
    return streams + output[..., None, :].astype(dtype) * injection[..., None].astype(dtype)


def stream_head(spec: HyperConnections, emb_features: int, norm_eps: float, *, dtype: Dtype | None = None,
                precision: PrecisionLike = None, **module):
    """The module that collapses the streams before the final norm under `spec.head`: V4's learned
    collapse (`HyperHead`, in fp32 as its reference takes it), or Qwen4-Exp's gated read without its inject
    (`GatedResidual`), in the model's compute `dtype` at its `precision` as its layers' sites read: left
    unstated, its products promoted the bf16 streams to its fp32 weights, every 4D-wide array of the head's
    read and its gradient fp32."""
    if spec.head == 'gated':
        return GatedResidual(spec, emb_features, norm_eps, injects=False, dtype=dtype, precision=precision,
                             **module)
    return HyperHead(spec, emb_features, norm_eps, **module)


def collapse_streams(streams, head: HyperHead | GatedResidual | None):
    """Collapse the streams to the one vector the final norm reads.

    Without a head that is their mean (modeling_glm5_next.py:301-302), and
    with one it is the head's weighted sum, or Qwen4-Exp's gated read.
    """
    if isinstance(streams, DeferredWrite):
        if isinstance(head, GatedResidual):
            return head(streams.streams, Injected(streams.output, streams.injection)).read
        streams = materialize_streams(streams)
    if head is None:
        return jnp.mean(streams, axis=2)
    collapsed = head(streams)
    # Qwen4-Exp's gated head returns its read beside what it does not take (`GatedRead`).
    return collapsed.read if isinstance(collapsed, GatedRead) else collapsed
