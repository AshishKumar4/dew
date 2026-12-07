"""
Shared machinery for the DiT family.

Every DiT-style model here is the same sandwich: patchify in some scan order,
add a 2D sincos position signal, run adaLN-Zero modulated blocks over the
token sequence, and unpatchify back. The models differ in the token mixer
inside the block (attention or S5 SSM) and in how the blocks are arranged
(plain stack, U-shaped skips, hybrid patterns). This module owns the
sandwich; the model files arrange blocks.
"""

import dataclasses
import functools
import inspect
import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal, Self, TypedDict, Unpack, get_args

import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn, struct
from flax.typing import Dtype, PrecisionLike
from jax.typing import DTypeLike

from dew._records import JSON
from dew.nn.dense import Dense
from dew.nn.dropout import Dropout
from dew.nn.residuals import GATHERED_WEIGHTS, Residual, keeps_gathered

from .activations import gelu_exact_torch, gelu_tanh
from .attention_blocks import NormalAttention, QKNorm
from .attention_residuals import DepthAttention, ResidualSite, closed, sources, zero_read_eps
from .blocks import FourierEmbedding, TimeProjection, modulation
from .conv import Conv
from .flops import MissingFlopsCount, counted_flops, projection_flops, real_lengths
from .mlp import GatedMLP
from .norms import LayerNorm
from .precision import at_least_fp32, float32_dot_general, fp32_result_dot_general, weighted_total
from .rope import rotary_freqs
from .scan_orders import (
    ScanOrder,
    build_2d_sincos_pos_embed,
    hilbert_indices,
    inverse_permutation,
    unscanned,
    zigzag_indices,
)
from .sharding import RESIDUAL, LogicalAxes, constrain, declared
from .ssm import BidirectionalS5Layer, S5Layer, SpatialFusionConv

# The rotary base every model here rotates with, RoFormer's.
ROPE_THETA = 10000.0


@struct.dataclass
class TextContext:
    """Encoded text a model conditions on: `hidden` `[B, L, D]` from the text
    tower and `mask` `[B, L]`, ones on the real tokens and zeros on the padding,
    which any pooling over L weights by."""
    hidden: jax.Array
    mask: jax.Array


def masked_mean(x, mask):
    """The mean of `x` `[B, L, D]` over L, counting only the rows `mask`
    `[B, L]` marks; a padded row moves nothing, and a row with no real
    tokens at all contributes zero."""
    weights = jnp.asarray(mask, x.dtype)[:, :, None]
    total, counted = weighted_total(x, weights, axis=1)
    return total / jnp.maximum(counted, 1)


def scan_indices(scan_order: str, H_P: int, W_P: int):
    """Forward permutation for a scan order (None for raster)."""
    if scan_order == 'hilbert':
        return hilbert_indices(H_P, W_P)
    if scan_order == 'zigzag':
        return zigzag_indices(H_P, W_P)
    return None


def scan_ordered(tokens: jax.Array, scan_order: str, H_P: int, W_P: int
                 ) -> tuple[jax.Array, np.ndarray | None]:
    """Row-major patch tokens `[B, H_P * W_P, D]` gathered into `scan_order`,
    and the inverse permutation that restores row-major order (None for
    raster): every order embeds its patches through the one projection."""
    order = scan_indices(scan_order, H_P, W_P)
    if order is None:
        return tokens, None
    # A permutation reads each row once, so the gradient's scatter needs
    # no atomic adds.
    return jnp.take(tokens, order, axis=1, unique_indices=True), inverse_permutation(order)


def scan_ordered_pos_embed(emb_dim: int, H_P: int, W_P: int, scan_order: str,
                           dtype: DTypeLike = np.float32):
    """2D sincos position embedding in `dtype` permuted into the scan order, so token i of
    the sequence carries the signal for the 2D position it came from."""
    pos_embed = build_2d_sincos_pos_embed(emb_dim, H_P, W_P, dtype)
    order = scan_indices(scan_order, H_P, W_P)
    return pos_embed if order is None else pos_embed[order]


BLOCK_MIXERS = ('ssm', 'attn')
"""The mixers a hybrid layer can name: an S5 scan or attention."""


def build_block_pattern(num_layers: int, ssm_attention_ratio: str = "3:1",
                        block_pattern: Sequence[str] | None = None):
    """Per-layer mixer choice (`BLOCK_MIXERS`) from a ratio string like '3:1', 'all-ssm', 'all-attn',
    or a `block_pattern` naming every layer's, any other name refused."""
    if block_pattern is not None:
        if len(block_pattern) != num_layers:
            raise ValueError("block_pattern names every layer's mixer; got "
                             f"{len(block_pattern)} entries for {num_layers} layers")
        unknown = sorted(set(block_pattern) - set(BLOCK_MIXERS))
        if unknown:
            raise ValueError(f"block_pattern names {unknown}; a hybrid layer is one of {list(BLOCK_MIXERS)}")
        return list(block_pattern)
    if ssm_attention_ratio == "all-ssm":
        return ['ssm'] * num_layers
    if ssm_attention_ratio == "all-attn":
        return ['attn'] * num_layers
    n_ssm, n_attn = (int(part) for part in ssm_attention_ratio.split(':'))
    unit = ['ssm'] * n_ssm + ['attn'] * n_attn
    return (unit * (num_layers // len(unit) + 1))[:num_layers]


PATCH_AXES: LogicalAxes = (None, None, None, "embed")
"""A patch embedding's convolution's logical axes, its taps and channels unnamed, its output the
embedding's; its bias the embedding's."""


class PatchEmbedding(nn.Module):
    """Non-overlapping `patch_size` patches through one convolution, as a
    row-major token sequence `[B, H_P * W_P, embedding_dim]`.

    `bottleneck` factors the projection through that many channels, a
    bias-free patch convolution and then a dense layer, as JiT's
    `BottleneckPatchEmbed` (Li & He 2025) does for large pixel patches.
    """
    patch_size: int
    embedding_dim: int
    dtype: Dtype | None = None
    precision: PrecisionLike = None
    bottleneck: int | None = None

    @nn.nowrap
    def model_flops(self, lengths, input_channels: int) -> float:
        projected = self.bottleneck or self.embedding_dim
        return (projection_flops(lengths, self.patch_size**2 * input_channels, projected)
                + (projection_flops(lengths, projected, self.embedding_dim) if self.bottleneck else 0))

    def scanned(self, x, scan_order: str) -> tuple[jax.Array, np.ndarray | None]:
        """`x`'s patch tokens gathered into `scan_order`, and the inverse that restores row-major
        order (`scan_ordered`; `unscanned` undoes both)."""
        _, height, width, _ = x.shape
        return scan_ordered(self(x), scan_order, height // self.patch_size, width // self.patch_size)

    @nn.compact
    def __call__(self, x):
        batch, height, width, _ = x.shape
        assert height % self.patch_size == 0 and width % self.patch_size == 0, (
            "Image dimensions must be divisible by patch size"
        )

        x = Conv(features=self.bottleneck or self.embedding_dim,
                 kernel_size=(self.patch_size, self.patch_size),
                 strides=(self.patch_size, self.patch_size),
                 use_bias=self.bottleneck is None,
                 dtype=self.dtype,
                 precision=self.precision,
                 kernel_init=declared(nn.initializers.lecun_normal(), PATCH_AXES),
                 bias_init=declared(nn.initializers.zeros_init(), PATCH_AXES[-1:]))(x)
        if self.bottleneck is not None:
            x = Dense(self.embedding_dim, dtype=self.dtype, precision=self.precision,
                      dot_general=float32_dot_general)(x)
        # The token count is named, not inferred: a reshape cannot infer it from a batch of no rows,
        # which a shortcut objective's bootstrap slice is below `bootstrap_every` rows.
        return jnp.reshape(x, (batch, x.shape[1] * x.shape[2], self.embedding_dim))


class AdaLNParams(nn.Module):
    """The six adaLN-Zero modulation vectors of one block, `[B, 1, 6 * features]`,
    from the conditioning vector.

    SiLU then a zero-init projection, as in the DiT paper: without the
    nonlinearity every block's modulation would be an affine map of the same
    shared vector, and the zero init makes every block the identity at start.
    `silu` False projects the conditioning vector as it is, which is how
    FlaxDiff 0.2's DiT blocks were built, so their checkpoints load.
    """
    features: int
    dtype: Dtype | None = None
    precision: PrecisionLike = None
    silu: bool = True

    @nn.compact
    def __call__(self, conditioning):
        if conditioning.ndim == 2:
            conditioning = jnp.expand_dims(conditioning, axis=1)
        return modulation(conditioning, self.features, 6, name="ada_proj", silu=self.silu, zero_init=True,
                          dtype=self.dtype, precision=self.precision, kernel_axes=("embed", "modulation"))


class PatchSequenceEmbed(nn.Module):
    """Patchify through `PatchEmbedding`, gather the tokens into
    raster/hilbert/zigzag order (`scan_ordered`) and add the 2D sincos signal.

    Returns `(tokens, inv_idx)`; `inv_idx` restores row-major order on the
    way out and is None for raster. `bottleneck` is `PatchEmbedding`'s.
    """
    patch_size: int
    emb_features: int
    scan_order: str = 'raster'
    dtype: Dtype | None = None
    precision: PrecisionLike = None
    bottleneck: int | None = None

    @nn.nowrap
    def model_flops(self, lengths, input_channels: int) -> float:
        return PatchEmbedding(self.patch_size, self.emb_features, bottleneck=self.bottleneck,
                               parent=None).model_flops(lengths, input_channels)

    def setup(self):
        assert self.scan_order in get_args(ScanOrder), f"Unknown scan order {self.scan_order}"
        self.patch_embed = PatchEmbedding(
            patch_size=self.patch_size,
            embedding_dim=self.emb_features,
            dtype=self.dtype,
            precision=self.precision,
            bottleneck=self.bottleneck,
            name="patch_embed",
        )

    def __call__(self, x):
        _, H, W, _ = x.shape
        tokens, inv_idx = self.patch_embed.scanned(x, self.scan_order)
        pos_embed = scan_ordered_pos_embed(
            self.emb_features, H // self.patch_size, W // self.patch_size, self.scan_order,
            at_least_fp32(tokens.dtype))
        tokens = tokens + jnp.asarray(pos_embed, dtype=tokens.dtype)[None, :, :]
        return tokens, inv_idx


class ConditioningEmbed(nn.Module):
    """Fourier time embedding + the text projection mean-pooled over the real
    tokens, summed into the single conditioning vector the adaLN modulation
    consumes.

    The projection is affine and the pooling a weighted mean, so the row's mean
    is projected once; a row with no real tokens gets no text, bias included.
    `text_pooling` "all" averages every position, padding included, as FlaxDiff
    0.2's DiTs trained. `interval` adds a second time embedding of the
    interval's `duration`. `time_scale` is the Fourier frequencies' scale: the
    default 16 varies fast in a flow's model time (sigma times 1000), while a
    loss that differentiates in time (MeanFlow's, sCM's) needs it smooth.
    """
    emb_features: int
    mlp_ratio: int = 4
    dtype: Dtype | None = None
    precision: PrecisionLike = None
    text_pooling: Literal["real", "all"] = "real"
    interval: bool = False
    time_scale: float = 16

    @nn.nowrap
    def model_flops(self, lengths, text_features: int | None = None) -> float:
        rows, width = np.ones(np.shape(lengths), np.int64), self.emb_features
        expanded = self.mlp_ratio * width
        time = TimeProjection(expanded, parent=None).model_flops(rows, width)
        count = (1 + self.interval) * (time + projection_flops(rows, expanded, width))
        return count + (projection_flops(rows, text_features, width) if text_features is not None else 0)

    def setup(self):
        def time_embedding(name: str) -> nn.Sequential:
            return nn.Sequential([
                FourierEmbedding(features=self.emb_features, scale=self.time_scale, dtype=self.dtype),
                TimeProjection(features=self.emb_features * self.mlp_ratio,
                               dtype=self.dtype, precision=self.precision),
                Dense(features=self.emb_features, dtype=self.dtype, precision=self.precision,
                      dot_general=float32_dot_general, kernel_axes=("mlp", "embed")),
            ], name=name)

        if self.interval:
            self.duration_embed = time_embedding("duration_embed")
        self.time_embed = time_embedding("time_embed")
        self.text_proj = Dense(
            features=self.emb_features, dtype=self.dtype,
            precision=self.precision, name="text_context_proj", dot_general=float32_dot_general)

    def __call__(self, temb, textcontext: TextContext | None = None, duration=None):
        cond_emb = self.time_embed(temb)
        if self.interval:
            # An interval model embeds the interval's length as a second
            # time, as MeanFlow's and shortcut models' networks do; none
            # given is the instantaneous prediction.
            cond_emb = cond_emb + self.duration_embed(jnp.zeros_like(temb) if duration is None else duration)
        elif duration is not None:
            raise ValueError("a duration reaches a model built without `interval`")
        if textcontext is not None:
            mask = textcontext.mask if self.text_pooling == "real" else jnp.ones_like(textcontext.mask)
            text_emb = self.text_proj(masked_mean(textcontext.hidden, mask))
            present = jnp.sum(mask, axis=1, keepdims=True) > 0
            cond_emb = cond_emb + jnp.where(present, text_emb, 0)
        return cond_emb


class PatchSequenceOutput(nn.Module):
    """Final norm + zero-init fp32 head + unpatchify for any scan order and
    any (non-square included) patch grid."""
    patch_size: int
    output_channels: int
    modulated: bool = False  # adaLN shift/scale on the final norm (DiT FinalLayer)
    norm_epsilon: float = 1e-5
    dtype: Dtype | None = None
    precision: PrecisionLike = None

    @nn.nowrap
    def model_flops(self, lengths, input_features: int) -> float:
        count = projection_flops(lengths, input_features, self.patch_size**2 * self.output_channels)
        if self.modulated:
            count += projection_flops(np.ones(np.shape(lengths), np.int64),
                                       input_features, 2 * input_features)
        return count

    @nn.compact
    def __call__(self, tokens, inv_idx, H, W, conditioning=None):
        features = tokens.shape[-1]
        x_out = LayerNorm(
            epsilon=self.norm_epsilon, use_scale=not self.modulated,
            use_bias=not self.modulated, dtype=self.dtype, name="final_norm")(tokens)
        if self.modulated:
            assert conditioning is not None, "modulated output head needs the conditioning vector"
            if conditioning.ndim == 2:
                conditioning = jnp.expand_dims(conditioning, axis=1)
            projected = modulation(conditioning, features, 2, name="final_ada_proj", zero_init=True,
                                   dtype=self.dtype, precision=self.precision,
                                   kernel_axes=("embed", "modulation"))
            shift, scale = jnp.split(projected, 2, axis=-1)
            x_out = x_out * (1 + scale) + shift

        x_out = Dense(
            features=self.patch_size * self.patch_size * self.output_channels,
            dtype=self.dtype,
            precision=self.precision,
            # The loss is computed in fp32, so the result and the accumulation
            # are fp32 while the operands stay in the compute dtype.
            dot_general=fp32_result_dot_general(self.precision),
            kernel_init=nn.initializers.zeros,
            kernel_axes=("embed", "output"),
            name="final_proj",
        )(x_out)

        return unscanned(x_out, inv_idx, self.patch_size, H, W, self.output_channels)


# A fused attention forward reaches a remat policy as one of these
# primitives, not as a dot: jax wraps its cuDNN kernel in a custom_vjp whose
# forward returns the attention output together with the softmax statistics
# its backward pass consumes.
FUSED_ATTENTION_FORWARD = frozenset(
    {'dot_product_attention_fwd', 'dot_product_attention_fwd_wrapper'})

_DOTS_AND_ATTENTION_OUTPUT = jax.checkpoint_policies.save_from_both_policies(
    jax.checkpoint_policies.dots_with_no_batch_dims_saveable,
    jax.checkpoint_policies.save_only_these_names(Residual.ATTENTION_OUTPUT))


def saved_through_remat(prim, *args, **params) -> bool:
    """The values a rematerialized block keeps instead of recomputing:
    unbatched matmul outputs (leaving the reference path's [B, H, Q, K] scores
    out), the `Residual.ATTENTION_OUTPUT` `scaled_dot_product_attention` labels, and the
    fused attention primitive itself, whose backward also needs the softmax
    statistics, so saving it takes a step from two fused forward calls per layer
    to one.
    """
    return (str(prim) in FUSED_ATTENTION_FORWARD
            or _DOTS_AND_ATTENTION_OUTPUT(prim, *args, **params))


RematChoice = bool | Literal['dots', 'full']
"""A diffusion backbone's `remat`: False keeps every activation, True or
'dots' recomputes a block but keeps its matmul outputs and attention
forward, 'full' recomputes the whole block from its inputs."""

DIFFUSION_REMAT: tuple[RematChoice, ...] = (False, 'dots', 'full')
"""A stack's remat rungs (`Recomputing`), weakest first: each is slower and
holds less (docs/performance.md)."""


def _remat_rung(remat: JSON) -> int | None:
    """`remat`'s rung, True being 'dots', or None off the ladder."""
    if remat is False:
        return 0
    if remat is True:
        return 1
    return DIFFUSION_REMAT.index(remat) if remat in ('dots', 'full') else None


def stronger_remat(remat: RematChoice) -> RematChoice | None:
    """The rung above `remat`, or None at the top."""
    rung = _remat_rung(remat)
    return None if rung is None or rung + 1 == len(DIFFUSION_REMAT) else DIFFUSION_REMAT[rung + 1]


def restored_remat(remat: RematChoice, record: JSON) -> RematChoice | None:
    """`record`'s rung where it is above `remat`'s, or None to keep `remat`."""
    here, there = _remat_rung(remat), _remat_rung(record)
    return None if here is None or there is None or there <= here else DIFFUSION_REMAT[there]


class RematLadder(nn.Module):
    """A diffusion stack's own climb of the remat ladder (`Recomputing`): its `remat` field, one
    `DIFFUSION_REMAT` rung at a time, and the rung a record restores. Whatever the stack's geometry,
    the climb reads that one field, which each stack declares where its own fields sit."""

    if TYPE_CHECKING:
        remat: RematChoice

    @nn.nowrap
    def recompute_record(self) -> JSON:
        """The stack's rung as a checkpoint records it: none at the ladder's foot (False, its class's
        default), which states no remat, as a decoder's None does (`dew.training.memory.remat_stated`), so a
        run's own remat (`FitPolicy.remat`) trains it; a rung it restores from none keeps its own
        (`restored_remat`)."""
        return None if self.remat is False else self.remat

    @nn.nowrap
    def recompute_more(self) -> Self | None:
        stronger = stronger_remat(self.remat)
        return None if stronger is None else self.clone(remat=stronger)

    @nn.nowrap
    def restore_recompute(self, record: JSON) -> Self:
        restored = restored_remat(self.remat, record)
        return self if restored is None else self.clone(remat=restored)


def _kept_with_gathered(policy):
    """`policy` (None: nothing saved), and each layer's gathered weights beside it where the step traced
    keeps them (`dew.nn.residuals.keeping_gathered`), read as the remat partitions its block."""
    gathered = jax.checkpoint_policies.save_only_these_names(GATHERED_WEIGHTS)

    def kept(prim, *args, **params) -> bool:
        return ((keeps_gathered() and gathered(prim, *args, **params))
                or (policy is not None and policy(prim, *args, **params)))
    return kept


def remat_block(block_cls, enabled: RematChoice, policy: str | None = 'dots'):
    """Optionally rematerialize a block class under `saved_through_remat`, each layer's gathered weights
    saved beside it where the step keeps them (`_kept_with_gathered`).

    Blocks with complex intermediates (the S5 mixer) pass policy=None, since a
    saved residual goes through jax.lax.reduce_precision, which accepts only
    floating dtypes. `train` selects a Python branch, so callers pass it
    positionally for jax to treat it as static.
    """
    if not enabled:
        return block_cls
    if enabled == 'full':
        policy = None
    names = list(inspect.signature(block_cls.__call__).parameters)
    return nn.remat(
        block_cls,
        static_argnums=tuple(i for i, name in enumerate(names) if name == 'train'),
        policy=_kept_with_gathered(saved_through_remat if policy == 'dots' else None),
    )


class _BlockOptions(TypedDict):
    mlp_ratio: int
    dtype: Dtype | None
    precision: PrecisionLike
    force_fp32_for_softmax: bool
    norm_epsilon: float


class _AttentionBlockOptions(_BlockOptions):
    dropout_rate: float
    qk_norm: bool


class _ConditioningOptions(TypedDict, total=False):
    text_pooling: Literal['real', 'all']
    interval: bool
    time_scale: float


FROM_ENCODER = "from_encoder"
"""The metadata key of an option a JEPA predictor takes from its encoder unless its run sets the option
(`dew.config.jepa`): marked where the option is declared, on the encoder's class or a base it shares."""


class _TransformerOptions(nn.Module, kw_only=True):
    """Shared controls stay keyword-only so token stacks can require their widths."""
    mlp_ratio: int = dataclasses.field(default=4, metadata={FROM_ENCODER: True})
    dtype: Dtype | None = None
    precision: PrecisionLike = dataclasses.field(default=None, metadata={FROM_ENCODER: True})
    force_fp32_for_softmax: bool = True
    norm_epsilon: float = 1e-5

    @nn.nowrap
    def condition_lengths(self, lengths: np.ndarray, spans: np.ndarray) -> np.ndarray:
        """Joint streams read every text position; pooled paths have no length-dependent products."""
        return spans

    def _block_options(self) -> _BlockOptions:
        return {'mlp_ratio': self.mlp_ratio, 'dtype': self.dtype, 'precision': self.precision,
                'force_fp32_for_softmax': self.force_fp32_for_softmax,
                'norm_epsilon': self.norm_epsilon}

    @nn.nowrap
    def _embedding(self, patch_size: int, features: int, scan_order: str = 'raster',
                   *, bottleneck: int | None = None) -> PatchSequenceEmbed:
        return PatchSequenceEmbed(patch_size=patch_size, emb_features=features, scan_order=scan_order,
                                  dtype=self.dtype, precision=self.precision, bottleneck=bottleneck)

    @nn.nowrap
    def _conditioning(self, features: int, **options: Unpack[_ConditioningOptions]) -> ConditioningEmbed:
        return ConditioningEmbed(emb_features=features, mlp_ratio=self.mlp_ratio,
                                 dtype=self.dtype, precision=self.precision, **options)

    @nn.nowrap
    def _output(self, patch_size: int, channels: int, *, modulated: bool = False) -> PatchSequenceOutput:
        return PatchSequenceOutput(patch_size=patch_size, output_channels=channels, modulated=modulated,
                                   norm_epsilon=self.norm_epsilon, dtype=self.dtype, precision=self.precision)


class _AttentionStackOptions(_TransformerOptions, kw_only=True):
    dropout_rate: float = dataclasses.field(default=0.0, metadata={FROM_ENCODER: True})
    qk_norm: bool = False

    def _block_options(self) -> _AttentionBlockOptions:
        return {**super()._block_options(), 'dropout_rate': self.dropout_rate, 'qk_norm': self.qk_norm}


class _DiTStackOptions(RematLadder, _AttentionStackOptions):
    output_channels: int = 3
    patch_size: int = 16
    emb_features: int = 768
    num_layers: int = 12
    num_heads: int = 12
    remat: RematChoice = False
    scan_order: ScanOrder = 'raster'


class _TokenStackOptions(_AttentionBlockOptions):
    num_heads: int
    ssm_attention_ratio: str
    ssm_state_dim: int
    bidirectional_ssm: bool


class _JepaStackOptions(_AttentionStackOptions, kw_only=True):
    num_heads: int
    ssm_attention_ratio: str = dataclasses.field(default='all-attn', metadata={FROM_ENCODER: True})
    ssm_state_dim: int = dataclasses.field(default=64, metadata={FROM_ENCODER: True})
    bidirectional_ssm: bool = True

    def _stack_options(self) -> _TokenStackOptions:
        return {**self._block_options(), 'num_heads': self.num_heads,
                'ssm_attention_ratio': self.ssm_attention_ratio, 'ssm_state_dim': self.ssm_state_dim,
                'bidirectional_ssm': self.bidirectional_ssm}


@jax.checkpoint
def _exact_gelu(hidden: jax.Array) -> jax.Array:
    """`gelu_exact_torch`, recomputed in the backward from `hidden` in its own
    dtype, which the next matmul keeps anyway. Saved instead, XLA writes the
    fp32 value out for the backward, which made a JEPA training step
    (ViT-S/16 at 224, batch 64, bf16, RTX 4080) 10.4% slower than with tanh
    GELU; recomputed, 3.2% slower.

    Torch's erf form, not `gelu_exact`'s erfc, for speed: that step with exact
    GELU in every MLP, on an A100 (ABAB, 50 steps after 5 of warmup, equal
    peak memory), took 26.68/26.72 ms against erfc's 29.57/29.59 and tanh's
    27.86.
    The RTX 4080 measured erf slower than erfc, unverified since. In fp32 the
    erf form lies further from float64: U-ViT's output went from 1.090 to
    1.099 times the reference's error (tests/test_uvit_source.py)."""
    return gelu_exact_torch(hidden)


class ModulatedBlock(nn.Module):
    """adaLN-Zero modulated residual block with a pluggable token mixer.

    mixer='attention' is the standard DiT block, rotated by `freqs_cis` (None
    leaves it unrotated); mixer='ssm' is a bidirectional S5 scan, optionally
    with Spatial-Mamba 2D state fusion, and ignores freqs_cis. modulated=False
    is the plain pre-norm block with affine norms a JEPA encoder needs.
    `adaln_silu` is `AdaLNParams.silu`. `gelu_approximate` picks the MLP's
    GELU: tanh-approximate as Meta's DiT uses it, or exact (erf) as the
    ViTs behind I-JEPA and V-JEPA use it. `qkv_bias` is the attention's q,
    k and v projections' bias (its output projection keeps one).

    With `residual_site` the block reads and writes a depth state `[B, S,
    blocks + 1, D]` (`dew.nn.attention_residuals`) in place of the running
    residual, its adaLN modulation as it is: the attention's input is the
    site's depth read, normed and modulated, and under DeepCrossAttention's
    wiring (`ResidualSite.query_fed`) its keys and values read the state through
    sites and norms of their own, the feed-forward reading the query's read plus
    the gated attention output; the block appends its gated attention and
    feed-forward outputs as one entry. DCA on a DiT is Dew's extension of the
    paper's decoder and ViT, the same carrier read the same way.
    """
    features: int
    num_heads: int
    mixer: str = 'attention'
    modulated: bool = True
    mlp_ratio: int = 4
    dropout_rate: float = 0.0
    dtype: Dtype | None = None
    precision: PrecisionLike = None
    force_fp32_for_softmax: bool = True
    norm_epsilon: float = 1e-5
    adaln_silu: bool = True
    gelu_approximate: bool = True
    qkv_bias: bool = True
    qk_norm: bool = False
    # ssm mixer options
    ssm_state_dim: int = 64
    bidirectional_ssm: bool = True
    use_2d_fusion: bool = False
    scan_order: str = 'raster'  # needed to un-permute for the 2D fusion conv
    residual_site: ResidualSite | None = None

    @nn.nowrap
    def model_flops(self, lengths) -> float:
        """Mixer, MLP and one modulation projection per real conditioning row."""
        if self.mixer not in ('attention', 'ssm'):
            raise MissingFlopsCount(f"ModulatedBlock has no declared FLOPs for mixer {self.mixer!r}")
        if self.mixer == 'attention':
            mixer = NormalAttention(self.features, self.num_heads,
                                     self.features // self.num_heads, parent=None)
        else:
            scan = BidirectionalS5Layer if self.bidirectional_ssm else S5Layer
            mixer = scan(self.features, self.ssm_state_dim, parent=None)
        count = counted_flops(mixer, lengths)
        if self.mixer == 'ssm' and self.use_2d_fusion:
            count += SpatialFusionConv(self.features, parent=None).model_flops(lengths)
        count += 2 * projection_flops(lengths, self.features, int(self.features * self.mlp_ratio))
        if self.modulated:
            rows = (real_lengths(lengths) > 0).astype(np.int64)
            count += projection_flops(rows, self.features, 6 * self.features)
        if (site := self.residual_site) is not None:
            read = DepthAttention(self.features, rectified=site.rectified, parent=None)
            reads = 3 if site.query_fed and self.mixer == 'attention' else 1
            if not site.reads_alone():
                count += reads * read.depth_flops(lengths, site.attention_sources)
            if not site.query_fed:
                count += read.depth_flops(lengths, site.feedforward_sources)
        return count

    def setup(self):
        assert self.mixer in ('attention', 'ssm'), f"Unknown mixer {self.mixer}"
        hidden_features = int(self.features * self.mlp_ratio)

        if self.modulated:
            self.ada_params_module = AdaLNParams(
                self.features, dtype=self.dtype, precision=self.precision, silu=self.adaln_silu)
        # Without modulation the norms carry their own affine, since there is
        # no conditioning vector left to supply the shift and scale
        affine = not self.modulated
        self.norm1 = LayerNorm(
            epsilon=self.norm_epsilon, use_scale=affine, use_bias=affine,
            dtype=self.dtype, name="norm1")
        self.norm2 = LayerNorm(
            epsilon=self.norm_epsilon, use_scale=affine, use_bias=affine,
            dtype=self.dtype, name="norm2")
        if (site := self.residual_site) is not None:
            self._depth_reads(site, affine)

        if self.mixer == 'attention':
            self.attention = NormalAttention(
                query_dim=self.features,
                heads=self.num_heads,
                dim_head=self.features // self.num_heads,
                dtype=self.dtype,
                precision=self.precision,
                use_bias=True,
                qkv_bias=self.qkv_bias,
                qk_norm=QKNorm() if self.qk_norm else None,
                force_fp32_for_softmax=self.force_fp32_for_softmax,
            )
        else:
            ssm_cls = BidirectionalS5Layer if self.bidirectional_ssm else S5Layer
            self.ssm = ssm_cls(
                features=self.features, state_dim=self.ssm_state_dim, dtype=self.dtype, name="ssm"
            )
            if self.use_2d_fusion:
                assert self.scan_order in get_args(ScanOrder), f"Unknown scan_order {self.scan_order}"
                self.spatial_fusion = SpatialFusionConv(
                    features=self.features,
                    dilations=(1, 2, 3),
                    kernel_size=3,
                    dtype=self.dtype,
                    precision=self.precision,
                    name="spatial_fusion",
                )

        # GELU runs in fp32 and rounds once, as torch's bf16 GELU does (docs/performance.md).
        self.mlp = GatedMLP(hidden_features, self.features,
                            activation=gelu_tanh if self.gelu_approximate else _exact_gelu, use_bias=True,
                            dtype=self.dtype, precision=self.precision)
        self.dropout = Dropout(rate=self.dropout_rate)

    def _depth_reads(self, site: ResidualSite, affine: bool):
        """The block's depth reads at `site`: its attention's, under DCA's wiring its keys' and values'
        each with a norm of its own as `norm1` is, else its feed-forward's."""
        read = functools.partial(DepthAttention, emb_features=self.features,
                                 # adaLN-Zero's draw gates each block's output to zero: a later read meets it.
                                 norm_eps=zero_read_eps(self.norm_epsilon, reads_zeros=True),
                                 normalize_values=site.normalize_values, scaled=site.scaled,
                                 gained=site.gained, rectified=site.rectified)
        self.attention_res = read(name='attention_res', sources=site.attention_sources)
        if site.query_fed and self.mixer == 'attention':
            self.attention_res_k = read(name='attention_res_k', sources=site.attention_sources)
            self.attention_res_v = read(name='attention_res_v', sources=site.attention_sources)
            self.norm1_k, self.norm1_v = (
                LayerNorm(epsilon=self.norm_epsilon, use_scale=affine, use_bias=affine, dtype=self.dtype,
                          name=name) for name in ('norm1_k', 'norm1_v'))
        if not site.query_fed:
            self.mlp_res = read(name='mlp_res', sources=site.feedforward_sources)

    def _depth_inputs(self, blocks, partial):
        """The mixer's query, keys' and values' inputs read from the depth state (`residual_site`): each
        site's read of the finished blocks and the partial; the keys' and values' none but under DCA's
        wiring, each its own read there. A softmax over the partial alone is the partial, its parameters
        declared all the same."""
        site = self.residual_site
        assert site is not None
        held = sources(blocks, site.finished, partial)

        def read(reader):
            if not site.reads_alone():
                return reader(held)
            if self.is_initializing():
                reader(partial[:, :, None])
            return partial

        query = read(self.attention_res)
        if not (site.query_fed and self.mixer == 'attention'):
            return query, None, None
        return query, read(self.attention_res_k), read(self.attention_res_v)

    def _depth_written(self, blocks, partial, branch, query):
        """The depth state after the mixer's gated output `branch`, and the feed-forward's input: an opening
        closes the partial it received (`closed`) and the branch starts the new one, else adds into it; the
        feed-forward reads the query plus the partial under DCA's wiring, else a read of its own."""
        site = self.residual_site
        assert site is not None
        if site.opens:
            blocks, partial = closed(blocks, partial, site), branch
        else:
            partial = partial + branch
        finished = site.finished + (site.opens and not site.windowed)
        read = query + partial if site.query_fed else self.mlp_res(sources(blocks, finished, partial))
        return blocks, partial, read

    def _apply_2d_fusion(self, ssm_output):
        """Un-permute scan-ordered SSM output to a 2D grid, fuse, re-permute back."""
        B, S, F = ssm_output.shape
        # square patch grid; S is a static python int at trace time
        H_P = math.isqrt(S)
        W_P = H_P
        assert H_P * W_P == S, (
            f"2D fusion requires a square patch grid; got S={S} which is not a "
            f"perfect square.")

        scan_fwd = scan_indices(self.scan_order, H_P, W_P)
        if scan_fwd is None:
            return self.spatial_fusion(ssm_output.reshape(B, H_P, W_P, F)).reshape(B, S, F)
        # A permutation reads each row once, so the gradient's scatter needs
        # no atomic adds.
        row_major = jnp.take(ssm_output, inverse_permutation(scan_fwd), axis=1, unique_indices=True)
        fused = self.spatial_fusion(row_major.reshape(B, H_P, W_P, F)).reshape(B, S, F)
        return jnp.take(fused, scan_fwd, axis=1, unique_indices=True)

    @nn.compact
    def __call__(self, x, conditioning, freqs_cis, train: bool = False):
        if self.modulated:
            scale_mlp, shift_mlp, gate_mlp, scale_attn, shift_attn, gate_attn = jnp.split(
                self.ada_params_module(conditioning), 6, axis=-1
            )
        else:
            assert conditioning is None, "an unmodulated block takes no conditioning"
            # Identity modulation, so the block body below collapses to a
            # plain pre-norm residual block without branching on the mode
            scale_mlp = shift_mlp = scale_attn = shift_attn = 0.0
            gate_mlp = gate_attn = 1.0
        attended = functools.partial(self._branch, modulation=(scale_attn, shift_attn, gate_attn),
                                     freqs_cis=freqs_cis, train=train)
        fed = functools.partial(self._fed, modulation=(scale_mlp, shift_mlp), train=train)
        if self.residual_site is not None:
            # A depth state's reads stand in for the stream, its write for the residual's additions.
            blocks, partial = x[:, :, :-1], x[:, :, -1]
            query, keys, values = self._depth_inputs(blocks, partial)
            blocks, partial, read = self._depth_written(blocks, partial, attended(query, keys, values), query)
            return jnp.concatenate([blocks, (partial + gate_mlp * fed(read))[:, :, None]], axis=2)
        # The token stream sits where the batch does before and after each
        # sublayer, as the decoder's does.
        skip = constrain(x, RESIDUAL)
        skip = constrain(skip + attended(skip, None, None), RESIDUAL)
        return constrain(skip + gate_mlp * fed(skip), RESIDUAL)

    def _branch(self, query, keys, values, *, modulation, freqs_cis, train: bool):
        """The mixer's gated output over `query` (and under DCA's wiring `keys` and `values` apart), each
        normed and modulated by the attention's shift and scale."""
        scale, shift, gate = modulation

        def modulated(norm, tokens):
            return norm(tokens) * (1 + scale) + shift

        if self.mixer == 'attention':
            mixer_output = self.attention(
                modulated(self.norm1, query), context=None if keys is None else modulated(self.norm1_k, keys),
                values=None if values is None else modulated(self.norm1_v, values), freqs_cis=freqs_cis)
        else:
            mixer_output = self.ssm(modulated(self.norm1, query))
            if self.use_2d_fusion:
                mixer_output = self._apply_2d_fusion(mixer_output)
        return gate * self.dropout(mixer_output, deterministic=not train)

    def _fed(self, read, *, modulation, train: bool):
        """The feed-forward's output over `read`, normed and modulated by its own shift and scale."""
        scale, shift = modulation
        return self.dropout(self.mlp(self.norm2(read) * (1 + scale) + shift), deterministic=not train)


def factorized_walk(tokens: jax.Array, frames: int, head_dim: int, layers) -> jax.Array:
    """A clip's `[B*T, S, F]` tokens through interleaved spatial and temporal layers, as the factorized
    video stacks run them (VideoDiT, V-JEPA's `FactorizedTokenStack`): each `(spatial, temporal)`
    pair's `spatial(tokens)` reads each frame's tokens, then `temporal(tokens, rotation)` each token's
    frames under a rotary over frame index, and the tokens return to frame-major order."""
    batch = tokens.shape[0] // frames
    patches, features = tokens.shape[1:]
    rotation = rotary_freqs(jnp.arange(frames), head_dim, ROPE_THETA, dtype=at_least_fp32(tokens.dtype))
    for spatial, temporal in layers:
        tokens = spatial(tokens)
        tokens = tokens.reshape(batch, frames, patches, features).transpose(0, 2, 1, 3).reshape(
            batch * patches, frames, features)
        tokens = temporal(tokens, rotation)
        tokens = tokens.reshape(batch, patches, frames, features).transpose(0, 2, 1, 3).reshape(
            batch * frames, patches, features)
    return tokens


def rope_for_scan(tokens: jax.Array, head_dim: int, scan_order: str):
    """RoPE frequencies for the `[B, S, F]` tokens in `scan_order`, in the
    arithmetic they rotate in: the rotation at every index for raster, where
    the index is a position, and None for the hilbert and zigzag orders,
    where it is not (the 2D sincos embedding carries position there)."""
    if scan_order != 'raster':
        return None
    return rotary_freqs(jnp.arange(tokens.shape[1]), head_dim, ROPE_THETA,
                        dtype=at_least_fp32(tokens.dtype))
