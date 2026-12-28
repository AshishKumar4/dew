"""The convolutional UNet, and the body it shares with the video UNet."""

import dataclasses
import math
from collections.abc import Callable, Sequence
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn
from flax.typing import Dtype, PrecisionLike

from ..activations import silu
from ..attention_blocks import Stage, stage_attention
from ..blocks import Downsample, FourierEmbedding, ResidualBlock, TimeProjection, Upsample
from ..conv import Conv
from ..flops import MissingFlopsCount, patch_lengths
from ..norms import GroupNorm, RMSNorm
from ..pass_rules import read_modules
from .decoder_counts import first_read_flops, read_flops
from .decoder_stack import Loop
from .looping import refined, refuse_unexiting_reads, run_loop
from .spatial import SpatialCount, SpatialForward, SpatialShape


class MiddleStage(NamedTuple):
    """A U-Net's shape-stable middle stage, at its bottleneck's `features` channels: `blocks` steps of a
    residual block, the last one's attention over the text alone (`stage`, none where None) and a second
    residual block, one layer-indexed stack (`layers`) the forward and its count walk alike."""

    features: int
    stage: Stage | None
    blocks: int
    activation: Callable
    norm_groups: int
    dtype: Dtype | None
    precision: PrecisionLike

    @classmethod
    def of(cls, model: "Unet") -> "MiddleStage":
        stage = model.attention_configs[-1]
        # The middle stage attends over the text alone.
        attended = None if stage is None else dataclasses.replace(stage, use_self_and_cross=False)
        return cls(model.feature_depths[-1], attended, model.num_middle_res_blocks, model.activation,
                   model.norm_groups, model.dtype, model.precision)

    def layers(self, temporal: bool = False) -> list[tuple[str, str]]:
        """Each layer's kind and name, in order; a video U-Net's frame mixing between the attention and the
        second residual block where `temporal`."""
        held = []
        for j in range(self.blocks):
            held.append(("residual", f"middle_res1_{j}"))
            if self.stage is not None and j == self.blocks - 1:
                held.append(("attention", f"middle_attention_{j}"))
            if temporal:
                held.append(("temporal", f"middle_temporal_{j}"))
            held.append(("residual", f"middle_res2_{j}"))
        return held

    def module(self, kind: str, name: str):
        """Layer `name`'s block, of `kind` (`layers`), in the scope it is made in."""
        if kind == "residual":
            return ResidualBlock(features=self.features, activation=self.activation,
                                 norm_groups=self.norm_groups, dtype=self.dtype, precision=self.precision,
                                 name=name)
        assert self.stage is not None
        return stage_attention(self.stage, self.features, self.dtype, self.precision, name=name)

    def walked(self, operations, kind: str, name: str, x, temb, text, temporal=None):
        """Layer `name` over `x` as `operations` walk it (the forward's, a count's)."""
        if kind == "temporal":
            assert temporal is not None, "a frame-mixing layer is a video U-Net's"
            return temporal(x, name)
        if kind == "residual":
            return operations.residual(self.module(kind, name), x, temb)
        return operations.stage_attention(self.module(kind, name), x, text)


def unet_body(model: "Unet", x, temb, text, temporal=None, operations=None):
    """The UNet forward over frames `[N, H, W, C]`, run inside the model's
    compact `__call__` so every block here is the model's own submodule.

    `temporal(x, name)`, when given, runs after the residual blocks of every
    level; the video UNet mixes across frames there. The spatial blocks and
    their names are the same either way, which lets a 2D checkpoint inflate
    into the 3D model.
    """
    operations = SpatialForward() if operations is None else operations

    feature_depths = model.feature_depths
    attention_configs = model.attention_configs

    conv = model._convolution
    residual = partial(ResidualBlock, activation=model.activation,
                       norm_groups=model.norm_groups, dtype=model.dtype,
                       precision=model.precision)
    attention = partial(stage_attention, dtype=model.dtype,
                        precision=model.precision)

    x = operations.project(conv(features=feature_depths[0]), x)
    downs = [x]

    for i, (dim_out, stage) in enumerate(zip(feature_depths, attention_configs, strict=True)):
        dim_in = x.shape[-1]
        for j in range(model.num_res_blocks):
            x = operations.residual(residual(features=dim_in, name=f"down_{i}_residual_{j}"), x, temb)
            if stage is not None and j == model.num_res_blocks - 1:
                x = operations.stage_attention(
                    attention(stage, dim_in, name=f"down_{i}_attention_{j}"), x, text)
            downs.append(x)
        if temporal is not None:
            x = temporal(x, f"down_{i}_temporal")
        if i != len(feature_depths) - 1:
            x = operations.project(Downsample(features=dim_out, name=f"down_{i}_downsample",
                                              dtype=model.dtype, precision=model.precision), x)

    middle = MiddleStage.of(model)
    if model.loop is not None and temporal is not None:
        raise ValueError("a video U-Net mixes its frames between its middle stage's layers, which a loop's "
                         "passes would rerun apart from them: its middle stage loops in the image U-Net")
    if model.loop is not None and isinstance(operations, SpatialForward):
        # Its layers, and their reads, stored in the model as the unlooped ones are.
        looped = _LoopedMiddle(middle, model.loop)
        nn.share_scope(model, looped)
        x = looped(x, temb, text)
    else:
        for kind, name in middle.layers(temporal is not None):
            x = middle.walked(operations, kind, name, x, temb, text, temporal)

    for i, (dim_out, stage) in enumerate(
            zip(reversed(feature_depths), reversed(attention_configs), strict=True)):
        for j in range(model.num_res_blocks):
            x = operations.concatenate(x, downs.pop())
            x = operations.residual(residual(features=dim_out, name=f"up_{i}_residual_{j}"), x, temb)
            if stage is not None and j == model.num_res_blocks - 1:
                x = operations.stage_attention(
                    attention(stage, dim_out, name=f"up_{i}_attention_{j}"), x, text)
        if temporal is not None:
            x = temporal(x, f"up_{i}_temporal")
        if i != len(feature_depths) - 1:
            x = operations.project(Upsample(features=feature_depths[-i - 2], scale=2, name=f"up_{i}_upsample",
                                            dtype=model.dtype, precision=model.precision), x)

    x = operations.project(conv(features=feature_depths[0]), x)
    x = operations.concatenate(x, downs.pop())
    x = operations.residual(residual(features=feature_depths[0], name="final_residual"), x, temb)

    x = operations.normalized(x, lambda values: model.conv_out_norm(values))
    return operations.project(conv(features=model.output_channels), x)


class Unet(nn.Module):
    """Denoises images with a convolutional UNet of residual blocks and cross-attention stages.

    Without text, the attention stages self-attend (`TransformerBlock`'s
    context defaults to its input). Cross-attention reads the whole text
    sequence, so the mask that the DiT family pools with is not used here.

    It is FlaxDiff's `Unet` except for one width. The decoder upsamples level
    i into `feature_depths[-i - 2]`, the width of the level it enters, where
    FlaxDiff's upsamples into `feature_depths[-i]`. The two agree for two
    levels or for equal depths.
    """
    # tests/test_flaxdiff_family_source.py holds this model to FlaxDiff's in
    # the configurations where the two agree.
    output_channels:int=3
    emb_features:int=64*4
    feature_depths: Sequence[int] = (64, 128, 256, 512)
    attention_configs: Sequence[Stage | None] = (
        Stage(heads=8), Stage(heads=8), Stage(heads=8), Stage(heads=8))
    """The attention of each resolution stage, one entry per feature depth.
    None is a stage with no attention."""
    num_res_blocks:int=2
    num_middle_res_blocks:int=1
    activation:Callable = silu
    norm_groups:int=8
    dtype: Dtype | None = None
    precision: PrecisionLike = None
    loop: Loop | None = None
    """The middle stage looped by residual reads (`Loop`, `pass_rules.ResidualReads`, `MiddleStage`): at its
    bottleneck's fixed resolution and channels, its tokens a stream, every evaluation reading the noise
    time's embedding and the text alike, the loop's own time its reads' (`TimeReads`), never the noise's.
    Nothing loops across a resize, a skip's concatenation or the output norm."""

    @nn.nowrap
    def _convolution(self, features: int, **scope):
        return Conv(features, (3, 3), dtype=self.dtype, precision=self.precision, **scope)

    @nn.nowrap
    def condition_lengths(self, lengths: np.ndarray, spans: np.ndarray) -> np.ndarray:
        return spans

    @nn.nowrap
    def model_flops(self, lengths) -> float:
        raise MissingFlopsCount(f"{type(self).__name__} needs spatial_flops with image and text geometry")

    @nn.nowrap
    def spatial_flops(self, sample_shape: tuple[int, ...], rows: int, context_lengths=None,
                       text_features: int | None = None) -> float:
        """Count the same residual/attention/skip walk the forward executes."""
        divisor = 2**(len(self.feature_depths) - 1)
        patch_lengths(sample_shape, (divisor, divisor), rows)
        operations = SpatialCount(context_lengths, text_features)
        operations.flops = TimeProjection(self.emb_features, parent=None).model_flops(
            np.ones((rows,), np.int64), self.emb_features)
        unet_body(self, SpatialShape((rows, *sample_shape)), SpatialShape((rows, self.emb_features)),
                  None, operations=operations)
        if self.loop is not None:
            # A loop's later evaluations rerun its block's layers, each with its reads; its first pass reads
            # its core read alone.
            operations.flops += (self.loop.steps - 1) * self.refined_flops(
                sample_shape, rows, context_lengths, text_features)
            operations.flops += self.first_read_flops(sample_shape, rows)
        return operations.flops

    @nn.nowrap
    def refined_flops(self, sample_shape: tuple[int, ...], rows: int, context_lengths=None,
                      text_features: int | None = None, *, target_passes: int | None = None) -> float:
        """One later evaluation of the looped middle stage (`refined`) at its bottleneck: its block's layers'
        work and their reads' (`decoder_counts.read_flops`); with `target_passes`, a walk continued past the
        loop's own passes to that many, that query and one more a pass beyond them (a target's detached
        forwards)."""
        assert self.loop is not None
        if target_passes is not None and target_passes < self.loop.steps:
            raise ValueError(f"a target walk of {target_passes} passes is shorter than the loop's own "
                             f"{self.loop.steps}")
        queries = 1 if target_passes is None else 1 + target_passes - self.loop.steps
        operations, looped, positions = self._looped_middle(sample_shape, rows, context_lengths,
                                                            text_features)
        return queries * (operations.flops + read_flops(looped, positions, 1))

    @nn.nowrap
    def first_read_flops(self, sample_shape: tuple[int, ...], rows: int) -> float:
        """The looped middle stage's first pass's reads at its bottleneck (`decoder_counts.first_read_flops`):
        its core read where its residual reads hold one."""
        _, looped, positions = self._looped_middle(sample_shape, rows, None, None)
        return first_read_flops(looped, positions)

    @nn.nowrap
    def _looped_middle(self, sample_shape: tuple[int, ...], rows: int, context_lengths, text_features):
        """The looped middle stage's block's layers' count at its bottleneck (`SpatialCount`), the looped
        stage (`_LoopedMiddle`) and its tokens' positions there."""
        assert self.loop is not None
        middle = MiddleStage.of(self)
        divisor = 2**(len(self.feature_depths) - 1)
        x = SpatialShape((rows, sample_shape[0] // divisor, sample_shape[1] // divisor, middle.features))
        operations = SpatialCount(context_lengths, text_features)
        first, end = self.loop.span(len(middle.layers()))
        for kind, name in middle.layers()[first:end]:
            x = middle.walked(operations, kind, name, x, SpatialShape((rows, self.emb_features)), None)
        return operations, _LoopedMiddle(middle, self.loop, parent=None), operations.positions(x)

    def setup(self):
        if self.norm_groups > 0:
            self.conv_out_norm = GroupNorm(self.norm_groups, activation=self.activation, dtype=self.dtype)
        else:
            self.conv_out_norm = RMSNorm(epsilon=1e-5, activation=self.activation, dtype=self.dtype)

    @nn.compact
    def __call__(self, x, temb, textcontext=None, train: bool = False):
        text = None if textcontext is None else textcontext.hidden
        temb = self.time_embedding(temb)
        return unet_body(self, x, temb, text)

    @nn.nowrap
    def time_embedding(self, temb):
        return _time_embedding(self.emb_features, self.dtype, self.precision, temb)

    def refined(self, anchor, offsets, tau, temb, textcontext=None, *, height: int | None = None,
                segments=None):
        """One evaluation of the looped middle stage by its residual reads by time (`looping.refined`) at the
        point `offsets` and time `tau` from its input tokens `anchor` (`[B, height * width, C]`, its
        bottleneck's rows of `height`, a square's where None), every layer reading the noise time `temb`'s
        embedding and the text, as the forward's do: its sub-blocks' offsets in at least float32. The noise
        time is the outer one, apart from the loop's own `tau`."""
        assert self.loop is not None
        text = None if textcontext is None else textcontext.hidden
        if height is None:
            height = math.isqrt(anchor.shape[1])
            if height * height != anchor.shape[1]:
                raise ValueError(f"{anchor.shape[1]} bottleneck tokens are no square's; name their rows "
                                 "(`height`)")
        query = _Refined(MiddleStage.of(self), self.loop, self.emb_features, parent=None)
        return query.apply(dict(self.variables), anchor, offsets, tau, temb, text, height, segments)


def _time_embedding(features: int, dtype: Dtype | None, precision: PrecisionLike, temb):
    """A U-Net's time embedding of the noise time `temb`, made in the scope it is called in."""
    return TimeProjection(features=features, dtype=dtype, precision=precision)(
        FourierEmbedding(features=features, dtype=dtype)(temb))


class _LoopedMiddle(nn.Module):
    """A U-Net's middle stage looped by residual reads (`Unet.loop`): its layers as the unlooped stage stores
    them (`MiddleStage.layers`), and a read at each layer of the loop's block (`read_modules`), run by
    the loops' one driver (`looping.run_loop`) over the bottleneck's tokens, each pass reading the noise
    time's embedding and the text."""

    middle: MiddleStage
    loop: Loop

    @property
    def num_layers(self) -> int:
        return len(self.middle.layers())

    @property
    def emb_features(self) -> int:
        return self.middle.features

    @property
    def provides(self) -> bool:
        """Whether a layer publishes what a later one reads: none does."""
        return False

    @property
    def opens_store(self) -> bool:
        """Whether its loop's stack threads a store of publications: none, as no layer publishes."""
        return False

    @property
    def residual_in_fp32(self) -> bool:
        """Whether its layers' stream is held in float32 whatever its dtype: theirs is its dtype's."""
        return False

    @property
    def drops_masks(self) -> bool:
        """Whether its layers draw dropout masks: none does."""
        return False

    def setup(self):
        reads = refuse_unexiting_reads(self.loop, "a U-Net's middle stage")
        self.kinds = [kind for kind, _ in self.middle.layers()]
        self.layers = [self.middle.module(kind, name) for kind, name in self.middle.layers()]
        stream, features = jnp.dtype(self.middle.dtype or jnp.float32), self.middle.features
        read_modules(self, reads, self.num_layers, features, 1e-5, stream)

    def stack(self, x, *, span: tuple[int, int] | None = None, train: bool = False, decode: bool = False,
              kv_store=None, temb=None, text=None, height: int):
        """The layers `span` (every one where None) over the tokens `x` (`[B, height * width, C]`), each
        residual block reading `temb` and the attention `text`."""
        del train, decode, kv_store
        first, end = span or (0, self.num_layers)
        image = x.reshape(x.shape[0], height, -1, x.shape[-1])
        for kind, layer in zip(self.kinds[first:end], self.layers[first:end], strict=True):
            image = layer(image, temb) if kind == "residual" else layer(image, text)
        return image.reshape(x.shape[0], -1, image.shape[-1])

    def __call__(self, x, temb, text):
        if x.shape[-1] != self.middle.features and self.loop.span(self.num_layers)[0] == 0:
            # A pass's offsets are its layers' writes at one width.
            raise ValueError(f"the middle stage's first residual block takes the bottleneck from "
                             f"{x.shape[-1]} to {self.middle.features} channels, which a loop's passes "
                             f"cannot read across: loop the layers after it "
                             f"(Loop(layers=(1, {self.num_layers})))")
        tokens = x.reshape(x.shape[0], -1, x.shape[-1])
        looped = run_loop(self, tokens, train=False, decode=False, temb=temb, text=text, height=x.shape[1])
        assert isinstance(looped, jax.Array), "an undriven loop hands on its final states"
        return looped.reshape(*x.shape[:-1], looped.shape[-1])

    def refined(self, anchor, offsets, tau, temb, text, height: int, segments=None):
        return refined(self, anchor, offsets, tau, segments=segments, temb=temb, text=text, height=height)


class _Refined(nn.Module):
    """A U-Net's `refined` query over the model's every variable: the noise time's embedding and the looped
    middle stage named and scoped as the forward's (`_LoopedMiddle`)."""

    middle: MiddleStage
    loop: Loop
    emb_features: int

    @nn.compact
    def __call__(self, anchor, offsets, tau, temb, text, height: int, segments=None):
        embedded = _time_embedding(self.emb_features, self.middle.dtype, self.middle.precision, temb)
        looped = _LoopedMiddle(self.middle, self.loop)
        nn.share_scope(self, looped)
        return looped.refined(anchor, offsets, tau, embedded, text, height, segments)
