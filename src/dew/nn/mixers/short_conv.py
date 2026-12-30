"""The gated short convolution mixer kind of Liquid's LFM2 and LFM3, from the reference's own field names, and
LFM3-VL's gated convolution over a vision tower's patch grid (`GatedGridConv`)."""

from __future__ import annotations

import dataclasses
import functools
from typing import ClassVar

import jax
import jax.numpy as jnp
from flax import linen as nn
from flax.typing import Dtype, PrecisionLike
from jax.ad_checkpoint import checkpoint_name

from dew.nn.dense import Dense
from dew.nn.flops import conv_flops, projection_flops
from dew.nn.inputs import PLAIN_CALL, MixerCall, coordinates_of
from dew.nn.joined import projected_output
from dew.nn.kv_cache import Opened, admitted_rows, cache_variables, compute_dtype, is_staged, kept, stated
from dew.nn.linear import DepthwiseConv1d, forked_conv, held_conv1d
from dew.nn.mixer_base import MixerBase, MixerContext
from dew.nn.norms import RmsRead, Squared
from dew.nn.precision import at_least_fp32, float32_dot_general
from dew.nn.residuals import Residual
from dew.nn.scatter import gather_positions


class GatedShortConv(nn.Module):
    """Liquid's gated short convolution: `in_proj` to B, C and x, the depthwise causal convolution
    of B * x over `kernel` taps with no activation, gated by C, and `out_proj` back
    (modeling_lfm3.py, Lfm3ShortConv; modeling_lfm2.py, Lfm2ShortConv). `use_bias` is the
    reference's `conv_bias`, which biases the convolution and both projections.

    The decode cache holds the last K-1 convolved inputs, `conv_state` `[B, K-1, D]` in the
    projections' dtype; padded slots read and advance none, and packed documents convolve apart
    (`held_conv1d`), as LFM3's code zeroes a padded slot's convolved input. Under `padding_holds_bias`
    a biased layer's leading padding (a left-padded prompt's, in a row's first call, `conv_started`
    `[B]` marking a row that has consumed a real token) holds what LFM2's code does: the projections'
    bias product, its code zeroing a padded slot's input before them alone. Parameter names are the
    checkpoint's (`conv/weight` the `[D, 1, K]` taps)."""

    # A call over forks and a server's mixed call (`dew.nn.kv_cache.AdmittedRows`), each row its own state.
    reads: ClassVar[frozenset[str]] = frozenset({"forks", "admitted"})
    """Of the call's `MIXING` fields (`dew.nn.inputs.MixerCall`), the documents that continue another
    (`dew.layout.Forks`): a convolution reads the K-1 tokens before each token of its document, then of its
    chain of ancestors (`dew.nn.linear.forked_conv`)."""

    emb_features: int
    kernel: int = 3
    use_bias: bool = False
    padding_holds_bias: bool = False
    dtype: Dtype | None = None
    precision: PrecisionLike = None

    @nn.nowrap
    def model_flops(self, lengths) -> float:
        """Its two projections and its depthwise convolution."""
        width = self.emb_features
        return (projection_flops(lengths, width, 3 * width) + projection_flops(lengths, width, width)
                + conv_flops(lengths, width, width, self.kernel, groups=width))

    @nn.nowrap
    def parameter_flops(self, lengths) -> float:
        """All of it is learned maps."""
        return self.model_flops(lengths)

    def setup(self):
        dense = functools.partial(Dense, use_bias=self.use_bias, dtype=self.dtype, precision=self.precision,
                                  dot_general=float32_dot_general)
        self.in_proj = dense(3 * self.emb_features, name='in_proj', kernel_axes=('embed', 'linear'))
        self.out_proj = dense(self.emb_features, name='out_proj', kernel_axes=('attention', 'embed'))
        self.conv = DepthwiseConv1d(features=self.emb_features, kernel=self.kernel, use_bias=self.use_bias,
                                    name='conv')

    @nn.nowrap
    def cache_spec(self, rows: int) -> dict[str, Opened]:
        """The layer's decode cache for `rows` rows: the conv's history of its gated inputs, in its
        projection's dtype, and where padding holds the bias, whether each row has consumed a real
        token: only a row's first call can open with a prompt's padding."""
        spec = {"conv_state": Opened((rows, self.kernel - 1, self.emb_features),
                                     compute_dtype(self, self.dtype))}
        if self.use_bias and self.padding_holds_bias:
            spec["conv_started"] = Opened((rows,), bool)
        return spec

    @property
    def writes_squares(self) -> bool:
        """Whether the mixer returns its output projection's rows unchanged."""
        return type(self).__call__ is GatedShortConv.__call__

    @nn.compact
    def __call__(self, x: jax.Array, call: MixerCall = PLAIN_CALL, *,
                 _squares: RmsRead | None = None) -> jax.Array | Squared:
        batch, length, width = x.shape
        tokens = coordinates_of(call.metadata, batch, length)
        valid = tokens.valid
        started = None
        biased_padding = self.use_bias and self.padding_holds_bias
        # A server's mixed call runs its rows' convolutions apart, its projections on its one row.
        admitted = admitted_rows(self, call.metadata, length, "conv_state") if call.decode else None
        rows = batch if admitted is None else admitted.rows
        spec = self.cache_spec(rows) if call.decode else {}
        holding = cache_variables(self, spec)
        if call.decode and biased_padding:
            started = holding["conv_started"]
        if biased_padding and valid is not None and tokens.segments is None:
            # A prompt's leading padding, the slots before the first real token of a row that has
            # consumed none (not a paused slot, a row's trailing slots or a continuation's): the source
            # zeroes its input before the projections (LFM2's `apply_mask_to_padding_states`), so a
            # biased layer's slots there hold the projections' bias product, which the real tokens
            # after them convolve (ledger 3165). A mixed call's rows each by its own count.
            def lead(_, valid, consumed):
                held_valid = jnp.asarray(valid, bool)
                fresh = jnp.ones((valid.shape[0], 1), bool) if consumed is None else ~consumed[:, None]
                leading = (~held_valid & (jnp.cumsum(held_valid, axis=1) == 0)
                           & held_valid.any(axis=1, keepdims=True) & fresh)
                return leading, None if consumed is None else consumed | (held_valid | leading).any(axis=1)

            if admitted is not None and started is not None:
                leading, consumed = admitted.held(lead, (), valid, started.value, spec["conv_started"])
                kept(started, consumed, "conv_started")
                started = None
            else:
                leading, _ = lead((), valid, None if started is None else started.value)
            x = jnp.where(leading[..., None], jnp.zeros_like(x), x)
            valid = jnp.asarray(valid, bool) | leading
        gate_in, gate_out, value = jnp.split(self.in_proj(x), 3, axis=-1)
        mixed = gate_in * value
        taps, bias = self.conv()
        held = None
        if call.decode:
            stated(spec, "conv_state", (rows, self.kernel - 1, width), mixed.dtype)
            held = holding["conv_state"]
        if tokens.forks is not None:
            # Each document after its chain's last tokens, a root after the held history; a cached call's
            # cache left as it was.
            convolved = forked_conv(mixed, taps, tokens, history=None if held is None else held.value,
                                    bias=bias, dtype=mixed.dtype, activation=False)
            return projected_output(self.out_proj, gate_out * checkpoint_name(convolved, Residual.CONV),
                                    None, _squares)
        if started is not None:
            real = jnp.ones((batch, length), bool) if valid is None else jnp.asarray(valid, bool)
            # A staged call's after each token it feeds (`kv_cache.staged`), every other's after the call.
            consumed = jnp.moveaxis(jnp.cumsum(real, axis=1) > 0, 1, 0) if is_staged() else real.any(axis=1)
            kept(started, started.value | consumed, "conv_started")

        def convolved_after(x, valid, history):
            # A staged call's history after each token it feeds (`kv_cache.staged`, row 17289).
            return held_conv1d(x, taps, valid, history, bias=bias,
                               segments=None if admitted else tokens.segments,
                               right_padded=False if admitted else tokens.right_padded, dtype=mixed.dtype,
                               activation=False, each=held is not None and admitted is None and is_staged())

        if admitted is not None and held is not None:
            convolved, history = admitted.held(convolved_after, mixed, valid, held.value, spec["conv_state"])
        else:
            convolved, history = convolved_after(mixed, valid, None if held is None else held.value)
        if held is not None:
            # The history kept in the cache's dtype, as it always was.
            kept(held, history.astype(held.value.dtype), "conv_state")
        return projected_output(self.out_proj, gate_out * checkpoint_name(convolved, Residual.CONV),
                                None, _squares)


class _GridTaps(nn.Module):
    """A depthwise square convolution's taps, `[kernel, kernel, 1, features]`, as flax's `Conv` holds them."""

    kernel: int
    features: int

    @nn.compact
    def __call__(self) -> jax.Array:
        shape = (self.kernel, self.kernel, 1, self.features)
        return self.param('kernel', nn.initializers.lecun_normal(), shape)


class GatedGridConv(nn.Module):
    """LFM3-VL's gated convolution over a vision tower's patch grid (modeling_lfm3_vl.py,
    Lfm3VlVisionConv2d): `in_proj` to B, C and x, a depthwise `kernel` x `kernel` convolution of B * x over
    each frame's rows and columns, zero past the frame's edges and with no bias, gated by C, and
    `out_proj` back, neither map biased.

    A token's place in its frame is the (row, column) its tower states as its rotary position
    (`AttentionMetadata.rotary_positions`, `dew.nn.vision.vit.VisionTransformer`), its frame its document
    (`Coordinates.segments`, 0 a padding slot that reads and gives nothing; none, one frame of real
    tokens). A row's frames are one grid's, each whole, so its height and width are its places' extent;
    the tokens may run in any order. Parameter names are the reference's (`spatial_conv/kernel` its
    taps, `[kernel, kernel, 1, D]` as a depthwise flax convolution holds them)."""

    reads: ClassVar[frozenset[str]] = frozenset()
    """None of the call's `MIXING` fields (`dew.nn.inputs.MixerCall`): each token reads its frame's grid
    neighbours, with no mask or bias to narrow it."""

    emb_features: int
    kernel: int = 3
    dtype: Dtype | None = None
    precision: PrecisionLike = None

    @nn.nowrap
    def model_flops(self, lengths) -> float:
        """Its two projections and its depthwise convolution."""
        width = self.emb_features
        return (projection_flops(lengths, width, 3 * width) + projection_flops(lengths, width, width)
                + conv_flops(lengths, width, width, self.kernel ** 2, groups=width))

    @nn.nowrap
    def parameter_flops(self, lengths) -> float:
        """All of it is learned maps."""
        return self.model_flops(lengths)

    @nn.compact
    def __call__(self, x: jax.Array, call: MixerCall = PLAIN_CALL) -> jax.Array:
        metadata = call.metadata
        if metadata is None or metadata.rotary_positions is None:
            raise ValueError("a grid convolution reads each token's (row, column) place in its frame, its "
                             "rotary position, which this call does not give")
        batch, length, width = x.shape
        dense = functools.partial(Dense, use_bias=False, dtype=self.dtype, precision=self.precision,
                                  dot_general=float32_dot_general)
        gate_in, gate_out, value = jnp.split(dense(3 * width, name='in_proj')(x), 3, axis=-1)
        mixed = gate_in * value
        taps = _GridTaps(self.kernel, width, name='spatial_conv')()
        segments = coordinates_of(metadata, batch, length).segments
        valid = jnp.ones((batch, length), bool) if segments is None else segments > 0
        frame = jnp.zeros((batch, length), jnp.int32) if segments is None else segments - 1
        rows, columns = (jnp.asarray(metadata.rotary_positions[..., axis], jnp.int32) for axis in (0, 1))
        height = jnp.max(jnp.where(valid, rows, -1), axis=1, keepdims=True) + 1
        wide = jnp.max(jnp.where(valid, columns, -1), axis=1, keepdims=True) + 1

        def place(frame, row, column):
            return (frame * height + row) * wide + column

        # Each place's token: a row's frames hold `frames * height * wide` places, its real tokens.
        slot = jnp.zeros((batch, length), jnp.int32).at[
            jnp.arange(batch)[:, None], jnp.where(valid, place(frame, rows, columns), length)].set(
            jnp.broadcast_to(jnp.arange(length, dtype=jnp.int32), (batch, length)), mode='drop')
        wide_dtype = at_least_fp32(mixed.dtype)
        convolved = jnp.zeros((batch, length, width), wide_dtype)
        half = self.kernel // 2
        for across in range(self.kernel):
            for along in range(self.kernel):
                row, column = rows + across - half, columns + along - half
                inside = valid & (row >= 0) & (row < height) & (column >= 0) & (column < wide)
                neighbour = gather_positions(slot, jnp.where(inside, place(frame, row, column), 0))
                read = jnp.where(inside[..., None], gather_positions(mixed, neighbour), 0)
                convolved = convolved + read.astype(wide_dtype) * taps[across, along, 0].astype(wide_dtype)
        convolved = checkpoint_name(convolved.astype(mixed.dtype), Residual.CONV)
        return dense(width, name='out_proj')(gate_out * convolved)


@dataclasses.dataclass(frozen=True)
class ShortConvMixer(MixerBase):
    """Liquid's gated short convolution layer kind (`GatedShortConv`), by the config's field names:
    `conv_L_cache` taps and `conv_bias`, and whether a biased layer's leading padding holds its bias
    product (`GatedShortConv.padding_holds_bias`, LFM2's). The context's attention geometry is not read:
    the layer has no keys to cache, no rope and no window."""

    residuals = (Residual.CONV,)
    # Each document after the conv history its parent leaves (`dew.nn.linear.forked_conv`).
    reads_forks = True
    # Its cached prefill resets its state at each packed document's start (`dew.nn.linear`).
    packed_cache = True
    # A server's mixed call: its rows' recurrences apart (`dew.nn.kv_cache.AdmittedRows`), its projections
    # on the call's one row.
    mixed_step = True

    conv_L_cache: int = 3
    conv_bias: bool = False
    padding_holds_bias: bool = False

    def build(self, ctx: MixerContext):
        if not ctx.causal:
            raise ValueError("short_conv requires causal=True; its convolution reads only earlier tokens")
        return functools.partial(GatedShortConv, emb_features=ctx.emb_features, kernel=self.conv_L_cache,
                                 use_bias=self.conv_bias, padding_holds_bias=self.padding_holds_bias,
                                 dtype=ctx.dtype, precision=ctx.precision)
