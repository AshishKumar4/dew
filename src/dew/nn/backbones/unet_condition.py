"""Conditional convolutional UNet for SD1/2 and SDXL latent denoising."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn
from flax.typing import Dtype, PrecisionLike

from dew.batch import Variables
from dew.mesh import LayoutRefused
from dew.nn.activations import silu
from dew.nn.attention_blocks import BasicTransformerBlock
from dew.nn.blocks import ResidualBlock, sinusoidal_time
from dew.nn.conv import Conv
from dew.nn.dense import Dense
from dew.nn.flops import MissingFlopsCount, projection_flops
from dew.nn.norms import GroupNorm
from dew.nn.pass_rules import answers_refined, read_modules, refuse_unexiting_reads
from dew.nn.precision import at_least_fp32, float32_dot_general

from .decoder_counts import first_read_flops, read_flops
from .decoder_stack import (
    DecoderBank,
    Loop,
    block_sites,
    blocks_off_stages,
    nested_sites,
    pipelined_blocks,
    pipelines,
)
from .joint import embedding, embedding_flops
from .looping import refined, run_loop
from .spatial import SpatialCount, SpatialForward, SpatialShape

if TYPE_CHECKING:
    from dew.nn.flops import ConditionWork
    from dew.nn.inputs import DenoisingCondition


@dataclass(frozen=True)
class UNetStage:
    """Describes one resolution level: its width, heads and transformer depth.

    With `cross_attention`, the level has a spatial attention block, and
    without it the level has none. `cross_only` drops the self-attention
    inside that block. With `loop`, each spatial attention block of the level
    (the middle block's too, for the last level) loops its transformers by
    residual reads (`Loop`, `pass_rules.ResidualReads`): its tokens a stream
    of fixed shape, its norm, projections, resizes and skips outside the loop,
    every pass reading the level's text alike and its loop's own time apart
    from the noise's.
    """

    features: int
    heads: int
    depth: int = 1
    cross_attention: bool = True
    cross_only: bool = False
    loop: Loop | None = None


def _transformer(stage: UNetStage, dtype: Dtype, precision: PrecisionLike, approximate_gelu: bool,
                 index: int) -> BasicTransformerBlock:
    """A spatial attention block's transformer `layer_<index>`: affine layer norms at 1e-5, no query, key or
    value bias, and under `stage.cross_only` a first attention that reads the text too, what the SD
    checkpoints hold."""
    return BasicTransformerBlock(stage.features, stage.heads, stage.features // stage.heads, dtype, precision,
                                 qkv_bias=False, first_attention="context" if stage.cross_only else "self",
                                 norm="layer", norm_epsilon=1e-5, approximate_gelu=approximate_gelu,
                                 name=f"layer_{index}")


class _SpatialAttention(nn.Module):
    """Flatten an image to tokens, run `stage.depth` transformers, fold it back.

    A group norm and a residual wrap the whole block. `linear_projection`
    picks the projection into and out of the token width, a dense layer or a
    1x1 convolution; SD1/2 store the convolution and SDXL the dense layer.
    Nothing in it drops: diffusers' conditional UNet builds its transformers
    without the model's dropout, which only its residual blocks take.
    """

    stage: UNetStage
    linear_projection: bool
    dtype: Dtype
    precision: PrecisionLike = None
    norm_groups: int = 32
    norm_epsilon: float = 1e-5
    approximate_gelu: bool = True

    @nn.nowrap
    def cross_flops(self, lengths, context_lengths, text_features: int) -> float:
        """Spatial input/output maps and every configured transformer sublayer, a loop's later passes
        rerunning its block's, each with its reads (`decoder_counts.read_flops`)."""
        width = self.stage.features
        first = "context" if self.stage.cross_only else "self"
        heads = self.stage.heads
        block = BasicTransformerBlock(width, heads, width // heads, first_attention=first, parent=None)
        once = block.cross_flops(lengths, context_lengths, text_features)
        total = 2 * projection_flops(lengths, width, width) + self.stage.depth * once
        loop = self.stage.loop
        if loop is not None:
            total += (loop.steps - 1) * self.refined_flops(lengths, context_lengths, text_features) + (
                first_read_flops(_LoopedLayers(self.stage, self.dtype, parent=None), lengths))
        return total

    @nn.nowrap
    def refined_flops(self, lengths, context_lengths, text_features: int) -> float:
        """One later evaluation of its looped transformers (`_LoopedLayers.refined`): its block's
        transformers' work and their reads' (`decoder_counts.read_flops`)."""
        loop = self.stage.loop
        assert loop is not None
        width, heads = self.stage.features, self.stage.heads
        first = "context" if self.stage.cross_only else "self"
        block = BasicTransformerBlock(width, heads, width // heads, first_attention=first, parent=None)
        first_layer, end = loop.span(self.stage.depth)
        return ((end - first_layer) * block.cross_flops(lengths, context_lengths, text_features)
                + read_flops(_LoopedLayers(self.stage, self.dtype, parent=None), lengths, 1))

    block_prefixes: ClassVar[tuple[str, ...]] = ("layer_",)
    """The names the transformers are stored under, `{prefix}N`."""

    @nn.nowrap
    def kinds(self) -> list[str]:
        return ["transformer"] * self.stage.depth

    @nn.nowrap
    def stage_sites(self, store: Variables, stages: int) -> tuple[DecoderBank, ...]:
        """`StagedStacks`: the transformers, where `stages` split them (`pipelines`)."""
        return block_sites((), self.block_prefixes, self.kinds(), stages)

    @nn.compact
    def __call__(self, x, context):
        stored = blocks_off_stages(self, type(self).__call__, self.block_prefixes, self.stage.depth)
        if stored is not None:
            return stored(self, x, context)
        residual = x
        x = GroupNorm(self.norm_groups, epsilon=self.norm_epsilon, dtype=self.dtype, name="norm")(x)
        batch, height, width, channels = x.shape
        if self.linear_projection:
            x = x.reshape(batch, height * width, channels)
            x = Dense(channels, dtype=self.dtype, precision=self.precision, name="input",
                      dot_general=float32_dot_general)(x)
        else:
            x = Conv(channels, (1, 1), padding="VALID", dtype=self.dtype,
                     precision=self.precision, name="input")(x).reshape(batch, height * width, channels)
        def layer(index: int) -> BasicTransformerBlock:
            return _transformer(self.stage, self.dtype, self.precision, self.approximate_gelu, index)

        def run(blocks, x, context):
            for block in blocks:
                x = block(x, context)
            return x

        # The level's transformers are like blocks, which a stage axis that
        # splits them runs as a pipeline; SDXL's levels of two and ten do.
        if self.stage.loop is not None:
            if pipelines(self, self.kinds()):
                raise LayoutRefused("a looped spatial attention block runs its transformers' passes on every "
                                    "device; train it on a mesh without a stage axis")
            # Its transformers, and their reads, stored in this block as the unlooped ones are.
            looped = _LoopedLayers(self.stage, self.dtype, self.precision, self.approximate_gelu)
            nn.share_scope(self, looped)
            x = looped(x, context)
        elif pipelines(self, self.kinds()):
            x = pipelined_blocks(self, self.block_prefixes, self.stage.depth, x, layer, run, rows=context)
        else:
            x = run([layer(index) for index in range(self.stage.depth)], x, context)
        if self.linear_projection:
            x = Dense(channels, dtype=self.dtype, precision=self.precision, name="output",
                      dot_general=float32_dot_general)(x)
            x = x.reshape(batch, height, width, channels)
        else:
            x = Conv(channels, (1, 1), padding="VALID", dtype=self.dtype, precision=self.precision,
                     name="output")(x.reshape(batch, height, width, channels))
        return residual + x


class _LoopedLayers(nn.Module):
    """A spatial attention block's transformers looped by residual reads (`UNetStage.loop`): `layer_<i>` as
    the unlooped block stores them, and a read at each layer of the loop's block (`read_modules`), run
    by the loops' one driver (`looping.run_loop`) over the block's tokens, each pass reading the text."""

    stage: UNetStage
    dtype: Dtype
    precision: PrecisionLike = None
    approximate_gelu: bool = True

    @property
    def loop(self) -> Loop | None:
        return self.stage.loop

    @property
    def num_layers(self) -> int:
        return self.stage.depth

    @property
    def emb_features(self) -> int:
        return self.stage.features

    @property
    def provides(self) -> bool:
        """Whether a transformer publishes what a later one reads: none does."""
        return False

    @property
    def opens_store(self) -> bool:
        """Whether its loop's stack threads a store of publications: none, as no transformer publishes."""
        return False

    @property
    def residual_in_fp32(self) -> bool:
        """Whether its transformers' stream is held in float32 whatever its dtype: theirs is its dtype's."""
        return False

    @property
    def drops_masks(self) -> bool:
        """Whether its transformers draw dropout masks: none does, as diffusers builds them."""
        return False

    def setup(self):
        assert self.loop is not None
        reads = refuse_unexiting_reads(self.loop, "a spatial attention block")
        self.layers = [_transformer(self.stage, self.dtype, self.precision, self.approximate_gelu, index)
                       for index in range(self.stage.depth)]
        read_modules(self, reads, self.stage.depth, self.stage.features, 1e-5,
                     jnp.dtype(self.dtype or jnp.float32))

    def stack(self, x, *, span: tuple[int, int] | None = None, train: bool = False, decode: bool = False,
              kv_store=None, context=None):
        """The transformers `span` (every one where None) over the tokens `x`, each reading `context`."""
        del train, decode, kv_store
        first, end = span or (0, self.stage.depth)
        for layer in self.layers[first:end]:
            x = layer(x, context)
        return x

    def __call__(self, x, context):
        state = run_loop(self, x, train=False, decode=False, context=context)
        assert isinstance(state, jax.Array), "a whole spatial loop returns its state"
        return state

    def refined(self, anchor, offsets, tau, context, *, segments=None):
        """One evaluation of the loop's block by its residual reads by time (`looping.refined`) at the point
        `offsets` and time `tau` from its input tokens `anchor`, every layer reading `context`."""
        return refined(self, anchor, offsets, tau, segments=segments, context=context)


class _AtSite(nn.Module):
    """A looped spatial attention block's `refined` query (`_LoopedLayers.refined`) at its path in the U-Net
    (`steps`, `UNet2DCondition.refined_sites`), one module a step of the path, so its transformers and reads
    are named and scoped as the forward's are."""

    steps: tuple[str, ...]
    stage: UNetStage
    dtype: Dtype
    precision: PrecisionLike = None
    approximate_gelu: bool = True

    @nn.compact
    def __call__(self, anchor, offsets, tau, context, segments=None):
        name, *rest = self.steps
        if rest:
            return _AtSite(tuple(rest), self.stage, self.dtype, self.precision, self.approximate_gelu,
                           name=name)(anchor, offsets, tau, context, segments)
        looped = _LoopedLayers(self.stage, self.dtype, self.precision, self.approximate_gelu, name=name)
        return looped.refined(anchor, offsets, tau, context, segments=segments)


class _RefinedCount(SpatialCount):
    """The U-Net's walk counting one `refined` query at each looped spatial attention block over its
    level's tokens (`UNet2DCondition.refined_flops`), every other module's work none of it."""

    def __init__(self, context_lengths, text_features: int, target_passes: int | None):
        super().__init__(context_lengths, text_features)
        self.queries = 0.0
        self.target_passes = target_passes

    def attention(self, module, x: SpatialShape, context) -> SpatialShape:
        if answers_refined(module.stage.loop):
            extra = 0 if self.target_passes is None else self.target_passes - module.stage.loop.steps
            if extra < 0:
                raise ValueError("the refinement target ends before a spatial stage's last pass")
            self.queries += (1 + extra) * module.refined_flops(self.positions(x), self.context_lengths,
                                                               self.text_features)
        return x


class _Level(nn.Module):
    """Run one resolution level of the encoder or the decoder.

    Each of `blocks` steps is a residual block on the time embedding, then
    the level's spatial attention when the stage has one. A 'up' level
    concatenates a skip onto its input first. `resize` adds the level's
    final convolution, strided in the encoder and preceded by a
    nearest-neighbour upsample in the decoder. Returns the level's output
    and every output the decoder consumes as a skip.
    """

    stage: UNetStage
    blocks: int
    direction: str
    resize: bool
    linear_projection: bool
    dropout: float
    dtype: Dtype
    precision: PrecisionLike = None
    norm_groups: int = 32
    norm_epsilon: float = 1e-5
    attention_norm_epsilon: float = 1e-5
    approximate_gelu: bool = True

    @nn.nowrap
    def _resize_conv(self, **scope):
        stride = (2, 2) if self.direction == "down" else (1, 1)
        return Conv(self.stage.features, (3, 3), strides=stride, padding=((1, 1), (1, 1)),
                    dtype=self.dtype, precision=self.precision, **scope)

    @nn.compact
    def __call__(self, x, time, context, skips=(), *, upsample_shape=None, train=False):
        return self.walk(x, time, context, skips, upsample_shape=upsample_shape, train=train,
                         operations=SpatialForward())

    @nn.nowrap
    def walk(self, x, time, context, skips=(), *, upsample_shape=None, train=False, operations):
        outputs = []
        for index in range(self.blocks):
            if self.direction == "up":
                x = operations.concatenate(x, skips[-(index + 1)])
            x = operations.residual(ResidualBlock(
                self.stage.features,
                norm_groups=self.norm_groups,
                norm_epsilon=self.norm_epsilon,
                dropout=self.dropout,
                dtype=self.dtype,
                precision=self.precision,
                name=f"residual_{index}",
            ), x, operations.activated(time, silu), train=train)
            if self.stage.cross_attention:
                x = operations.attention(_SpatialAttention(
                    self.stage,
                    self.linear_projection,
                    self.dtype,
                    self.precision,
                    norm_groups=self.norm_groups,
                    norm_epsilon=self.attention_norm_epsilon,
                    approximate_gelu=self.approximate_gelu,
                    name=f"attention_{index}",
                ), x, context)
            outputs.append(x)
        if self.resize:
            if self.direction == "up":
                if upsample_shape is None:
                    raise ValueError("Upsampling requires the next skip spatial shape")
                height, width = upsample_shape
                x = operations.resize(x, height, width)
            x = operations.project(self._resize_conv(name="resize"), x)
            outputs.append(x)
        return x, tuple(outputs)


class _StageSites(SpatialCount):
    """The walk that finds each level's transformers' site over `stages` stages
    (`UNet2DCondition.stage_sites`), transporting shapes alone."""

    def __init__(self, stages: int):
        super().__init__()
        self.stages, self.sites = stages, []

    def attention(self, module, x: SpatialShape, context, *, train=False) -> SpatialShape:
        self.sites.extend(nested_sites(module.name, module.stage_sites({}, self.stages)))
        return x

    def level(self, module, x: SpatialShape, time: SpatialShape, context, skips=(), *,
              upsample_shape=None, train=False):
        held = len(self.sites)
        walked = super().level(module, x, time, context, skips, upsample_shape=upsample_shape, train=train)
        self.sites[held:] = nested_sites(module.name, self.sites[held:])
        return walked


class UNet2DCondition(nn.Module):
    """Denoises NHWC latents conditioned on text, pooled and size features, and optional inpainting inputs.

    The stages set each level's spatial width, attention heads and
    transformer depth. The encoder saves each residual output and each
    downsample, and the decoder uses those skips in reverse order, with one
    extra residual block per level.
    """
    stages: tuple[UNetStage, ...]
    in_channels: int = 4
    out_channels: int = 4
    blocks_per_level: int = 2
    linear_projection: bool = False
    additional_time_features: int = 0
    middle_attention: bool = True
    frequency_shift: float = 0
    cosine_first: bool = True
    dropout: float = 0.0
    dtype: Dtype = jnp.float32
    precision: PrecisionLike = None
    norm_groups: int = 32
    norm_epsilon: float = 1e-5
    attention_norm_epsilon: float = 1e-5
    approximate_gelu: bool = True

    @nn.nowrap
    def model_flops(self, lengths) -> float:
        raise MissingFlopsCount("UNet2DCondition needs spatial_flops with image/text/pooled geometry")

    @property
    def time_features(self) -> int:
        return self.stages[0].features * 4

    @nn.nowrap
    def condition_lengths(self, lengths: np.ndarray, spans: np.ndarray) -> np.ndarray:
        return spans

    @nn.nowrap
    def _convolution(self, features: int, **scope):
        return Conv(features, (3, 3), dtype=self.dtype, precision=self.precision, **scope)

    @nn.nowrap
    def conditioned_spatial_flops(self, sample_shape: tuple[int, ...], rows: int,
                                   condition: ConditionWork) -> float:
        additional = None
        if self.additional_time_features:
            if condition.pooled_features is None or condition.time_ids is None:
                raise MissingFlopsCount("UNet2DCondition needs pooled width and the number of time ids")
            additional = condition.pooled_features + condition.time_ids * self.additional_time_features
        lengths = self.condition_lengths(condition.lengths, condition.spans)
        return self.spatial_flops(sample_shape, rows, lengths, condition.features,
                                  additional_features=additional)

    @nn.nowrap
    def spatial_flops(self, sample_shape: tuple[int, ...], rows: int, context_lengths=None,
                       text_features: int | None = None, *, additional_features: int | None = None) -> float:
        """The residual/attention stage walk, including every resizer and skip width."""
        if len(sample_shape) != 3 or context_lengths is None or text_features is None:
            raise MissingFlopsCount("UNet2DCondition needs [height,width,channels] and text geometry")
        height, width, _ = sample_shape
        first = self.stages[0].features
        row = np.ones((rows,), np.int64)
        count = embedding_flops(row, first, self.time_features)
        if self.additional_time_features:
            if additional_features is None:
                raise MissingFlopsCount("UNet2DCondition needs pooled width plus sinusoidal time-id width")
            count += embedding_flops(row, additional_features, self.time_features)
        operations = SpatialCount(context_lengths, text_features)
        operations.flops = count
        self.spatial_walk(SpatialShape((rows, height, width, self.in_channels)),
                          SpatialShape((rows, self.time_features)), None, operations=operations)
        return operations.flops

    @nn.nowrap
    def stage_sites(self, store: Variables, stages: int) -> tuple[DecoderBank, ...]:
        """`StagedStacks`: each level's transformers, where `stages` split them, found by walking the
        levels' shapes (`spatial_walk`) as the FLOP count does."""
        operations = _StageSites(stages)
        size = 2 ** len(self.stages)
        self.spatial_walk(SpatialShape((1, size, size, self.in_channels)),
                          SpatialShape((1, self.time_features)), None, operations=operations)
        return tuple(operations.sites)

    @property
    def text_keyword(self) -> str:
        """Every call takes the text as `conditioning`, which every attention stage cross-attends to."""
        return "conditioning"

    @nn.compact
    def __call__(
        self, x, time, *, conditioning: DenoisingCondition, mask=None, masked_image=None, train=False
    ):
        if mask is not None:
            if masked_image is None:
                raise ValueError("An inpaint mask needs its masked-image latents")
            x = jnp.concatenate([x, mask, masked_image], axis=-1)
        if x.shape[-1] != self.in_channels:
            raise ValueError(f"UNet input has {x.shape[-1]} channels; expected {self.in_channels}")
        first = self.stages[0].features
        time = sinusoidal_time(time, first, dtype=at_least_fp32(self.dtype), shift=self.frequency_shift,
                               cosine_first=self.cosine_first)
        time = embedding(self, time, self.time_features, "time", dtype=self.dtype, precision=self.precision,
                         sharded=False)
        if self.additional_time_features:
            if conditioning.pooled is None or conditioning.time_ids is None:
                raise ValueError("This UNet needs pooled text and size/aesthetic conditioning")
            ids = sinusoidal_time(conditioning.time_ids.reshape(-1), self.additional_time_features,
                                  dtype=at_least_fp32(self.dtype), shift=self.frequency_shift,
                                  cosine_first=self.cosine_first)
            extra = jnp.concatenate([conditioning.pooled, ids.reshape(x.shape[0], -1)], axis=-1)
            time = time + embedding(self, extra, self.time_features, "additional_time", dtype=self.dtype,
                                    precision=self.precision, sharded=False)
        return self.spatial_walk(x, time, conditioning.context, train=train, operations=SpatialForward())

    @nn.nowrap
    def _middle_stage(self) -> UNetStage:
        """The middle block's stage: the last level's width, heads, depth and loop, its attention over the
        image and the text."""
        last = self.stages[-1]
        return UNetStage(last.features, last.heads, last.depth, loop=last.loop)

    @nn.nowrap
    def refined_sites(self) -> dict[str, UNetStage]:
        """Each spatial attention block whose transformers loop by residual reads by time (`UNetStage.loop`,
        `answers_refined`: a block looping by pass runs its forward alike and answers no query), by its path
        in the variables (`down_<i>/attention_<j>`, `middle_attention`, `up_<i>/attention_<j>`), which
        is the path its walk's ends are sown under (`REFINEMENT`), and its stage."""
        sites = {}
        for index, stage in enumerate(self.stages):
            if stage.cross_attention and answers_refined(stage.loop):
                sites.update({f"down_{index}/attention_{block}": stage
                              for block in range(self.blocks_per_level)})
        if self.middle_attention and answers_refined(self.stages[-1].loop):
            sites["middle_attention"] = self._middle_stage()
        for index, stage in enumerate(reversed(self.stages)):
            if stage.cross_attention and answers_refined(stage.loop):
                sites.update({f"up_{index}/attention_{block}": stage
                              for block in range(self.blocks_per_level + 1)})
        return sites

    @nn.nowrap
    def refined_flops(self, sample_shape: tuple[int, ...], rows: int, context_lengths=None,
                      text_features: int | None = None, *, target_passes: int | None = None) -> float:
        """One `refined` query at every looped site (`refined_sites`), each over its level's tokens: what a
        training objective querying each site once adds to the forward's work (`spatial_flops`)."""
        if len(sample_shape) != 3 or context_lengths is None or text_features is None:
            raise MissingFlopsCount("UNet2DCondition needs [height,width,channels] and text geometry")
        height, width, _ = sample_shape
        operations = _RefinedCount(context_lengths, text_features, target_passes)
        self.spatial_walk(SpatialShape((rows, height, width, self.in_channels)),
                          SpatialShape((rows, self.time_features)), None, operations=operations)
        return operations.queries

    def refined(self, anchor, offsets, tau, context, *, site: str, segments=None):
        """One evaluation of the looped spatial attention block `site` (`refined_sites`) by its residual reads
        by time (`looping.refined`) at the point `offsets` and time `tau` from its input tokens `anchor`, as
        its walk's ends are sown under `site`, every transformer reading the text `context`: its sub-blocks'
        offsets in at least float32. The noise time takes no part; the loop's time is its reads'."""
        sites = self.refined_sites()
        if site not in sites:
            raise ValueError(f"{site!r} is no looped spatial attention block of this U-Net; its looped ones "
                             f"are {sorted(sites)}")
        # At the site's own path over the model's every variable, so each of its modules is the forward's,
        # by path (an adapter's factors, a quantization's scales, an interception's dispatch alike).
        at_site = _AtSite(tuple(site.split("/")), sites[site], self.dtype, self.precision,
                          self.approximate_gelu, parent=None)
        return at_site.apply(dict(self.variables), anchor, offsets, tau, context, segments)

    @nn.nowrap
    def spatial_walk(self, x, time, context, *, train=False, operations):
        first = self.stages[0].features
        x = operations.project(self._convolution(first, name="input"), x)
        skips = [x]
        for index, stage in enumerate(self.stages):
            x, outputs = operations.level(_Level(
                stage, self.blocks_per_level, "down", index + 1 < len(self.stages),
                self.linear_projection, self.dropout, self.dtype, self.precision,
                norm_groups=self.norm_groups, norm_epsilon=self.norm_epsilon,
                attention_norm_epsilon=self.attention_norm_epsilon, approximate_gelu=self.approximate_gelu,
                name=f"down_{index}"), x, time, context, train=train)
            skips.extend(outputs)
        if self.middle_attention:
            stage = self._middle_stage()
            x = operations.residual(ResidualBlock(
                stage.features,
                norm_groups=self.norm_groups,
                norm_epsilon=self.norm_epsilon,
                dropout=self.dropout,
                dtype=self.dtype,
                precision=self.precision,
                name="middle_in",
            ), x, operations.activated(time, silu), train=train)
            x = operations.attention(_SpatialAttention(
                stage,
                self.linear_projection,
                self.dtype,
                self.precision,
                norm_groups=self.norm_groups,
                norm_epsilon=self.attention_norm_epsilon,
                approximate_gelu=self.approximate_gelu,
                name="middle_attention",
            ), x, context)
            x = operations.residual(ResidualBlock(
                stage.features,
                norm_groups=self.norm_groups,
                norm_epsilon=self.norm_epsilon,
                dropout=self.dropout,
                dtype=self.dtype,
                precision=self.precision,
                name="middle_out",
            ), x, operations.activated(time, silu), train=train)
        for index, stage in enumerate(reversed(self.stages)):
            count = self.blocks_per_level + 1
            inputs, skips = tuple(skips[-count:]), skips[:-count]
            target = skips[-1].shape[1:3] if skips else None
            x, _ = operations.level(_Level(
                stage,
                count,
                "up",
                index + 1 < len(self.stages),
                self.linear_projection,
                self.dropout,
                self.dtype,
                self.precision,
                norm_groups=self.norm_groups,
                norm_epsilon=self.norm_epsilon,
                attention_norm_epsilon=self.attention_norm_epsilon,
                approximate_gelu=self.approximate_gelu,
                name=f"up_{index}",
            ), x, time, context, inputs, upsample_shape=target, train=train)
        norm = GroupNorm(self.norm_groups, epsilon=self.norm_epsilon, activation=silu, dtype=self.dtype,
                         name="output_norm")
        x = operations.normalized(x, norm)
        return operations.project(self._convolution(self.out_channels, name="output"), x)
