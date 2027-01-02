import functools
from collections.abc import Sequence
from typing import ClassVar, Literal

import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn

from dew.batch import Variables
from dew.mesh import LayoutRefused

from ..attention_residuals import AttentionResiduals, ResidualSite
from ..dit import ROPE_THETA, ModulatedBlock, _DiTStackOptions, remat_block, rope_for_scan
from ..flops import MissingFlopsCount, counted_flops, patch_lengths
from ..pass_rules import ResidualReads, read_modules, refuse_unexiting_reads
from ..precision import at_least_fp32
from ..rope import rotary_freqs
from ..scatter import gather_positions
from .decoder_counts import first_read_flops, read_flops
from .decoder_stack import DecoderBank, Loop, block_sites, blocks_off_stages, pipelined_blocks, pipelines
from .looping import refined, run_loop


def scatter_tokens(held: jax.Array, kept: jax.Array, tokens: jax.Array) -> jax.Array:
    """`held` with the `[B, K, F]` tokens written back at `kept`: TREAD's
    `Router.end_route`."""
    return held.at[jnp.arange(held.shape[0])[:, None], kept].set(tokens)


class SimpleDiT(_DiTStackOptions):
    """The standard DiT: a plain stack of adaLN-Zero attention blocks.

    - `adaln_silu=False` and `text_pooling="all"` give FlaxDiff 0.2's
      conditioning, as in `SimpleUDiT`.
    - `routes` is TREAD's token routing (Krause et al. 2025) during training.
      Each `(ratio, start, end)` draws `int(tokens * ratio)` tokens per
      example, from the `dropout` stream, that skip blocks `start` to `end`
      and rejoin after `end` with the values they had on entry, as
      CompVis/tread's `Router` does; the kept tokens stay in order at their
      own positions. Sampling runs every token through every block.
    - `patch_bottleneck` is JiT's bottleneck patch embedding (Li and He 2025),
      128 in its models.
    - `interval` adds the `duration` of the predicted interval next to the
      time, for MeanFlow and shortcut models (`Process.interval`).
    - `time_scale` scales the Fourier frequencies; keep it small for a model
      trained through a JVP in time.
    - `attention_residuals` is a depth state the blocks read in place of the
      running residual (`dew.nn.attention_residuals`, `ModulatedBlock`), read
      once more before the output layer: DeepCrossAttention's
      (`AttentionResiduals.deep_cross`), which a DiT carries as Dew's extension of
      the paper's decoder and ViT. TREAD's routes take each kept token's whole
      state through their span; every other token's span adds nothing to it,
      its skipped layers' entries empty in their own slots
      (`AttentionResiduals.skipped`). A pipeline's stages carry the state as
      they carry the tokens where each stage's layers read it as every other
      stage's do (`stage_kinds`: a window over blocks of one layer); a stack
      whose stages differ runs whole on every stage.
    """
    adaln_silu: bool = True
    text_pooling: Literal["real", "all"] = "real"
    routes: Sequence[Sequence[float]] = ()
    patch_bottleneck: int | None = None
    interval: bool = False
    time_scale: float = 16
    attention_residuals: AttentionResiduals | None = None
    loop: Loop | None = None
    """The blocks looped by residual reads (`Loop`, `pass_rules.ResidualReads`): its block's later
    evaluations read the sub-blocks' writes, every evaluation modulated by the noise time's conditioning,
    the loop's own time its reads' (`TimeReads`), never the noise's."""

    block_prefixes: ClassVar[tuple[str, ...]] = ("dit_block_",)
    """The names the stack's blocks are stored under, `{prefix}N`, one prefix a mixer."""

    @nn.nowrap
    def counted_blocks(self) -> list[ModulatedBlock]:
        """The layers `built_blocks` builds, unbound and without lifted remat, for host-side work
        accounting; a configuration `built_blocks` refuses is refused here too."""
        return self.built_blocks(counted=True)

    @nn.nowrap
    def model_flops(self, lengths) -> float:
        """Input channels and conditioning width belong to the objective's geometry."""
        raise MissingFlopsCount("SimpleDiT requires image_flops(lengths, input_channels, text_features)")

    @nn.nowrap
    def image_lengths(self, sample_shape: tuple[int, ...], rows: int) -> np.ndarray:
        """Patch-token lengths from the actual latent/image shape, never a guessed channel count."""
        return patch_lengths(sample_shape, (self.patch_size, self.patch_size), rows)

    @nn.nowrap
    def image_flops(self, lengths, input_channels: int, text_features: int | None = None) -> float:
        """Every matmul, including patch/time/text input maps; only lookups excluded."""
        embed = self._embedding(self.patch_size, self.emb_features, bottleneck=self.patch_bottleneck)
        condition = self._conditioning(self.emb_features, interval=self.interval)
        total = embed.model_flops(lengths, input_channels) + condition.model_flops(lengths, text_features)
        for index, block in enumerate(self.counted_blocks()):
            active = np.asarray(lengths)
            for ratio, start, end in self.checked_routes():
                if start <= index <= end:
                    active = active - np.floor(active * ratio).astype(np.int64)
            total += counted_flops(block, active)
        if self.loop is not None:
            # A loop's later evaluations rerun its block's blocks, each with its reads; its first pass
            # reads its core read alone.
            total += (self.loop.steps - 1) * self.refined_flops(lengths) + first_read_flops(self, lengths)
        if self.attention_residuals is not None:
            read = self._output_read(parent=None)
            total += read.depth_flops(lengths, read.sources)
        return total + self._output(self.patch_size, self.output_channels).model_flops(
            lengths, self.emb_features)

    @nn.nowrap
    def _output_read(self, **module):
        """The depth state's read after the last block (`attention_residuals`), over the whole state."""
        assert self.attention_residuals is not None
        return self.attention_residuals.output_read(self.emb_features, self.norm_epsilon, self.num_layers,
                                                    name='output_res', **module)


    def setup(self):
        self.embed = self._embedding(self.patch_size, self.emb_features, self.scan_order,
                                     bottleneck=self.patch_bottleneck)
        self.conditioning = self._conditioning(self.emb_features, text_pooling=self.text_pooling,
                                              interval=self.interval, time_scale=self.time_scale)
        self.blocks = self.built_blocks()
        if self.attention_residuals is not None:
            self.output_res = self._output_read()
        self.output = self._output(self.patch_size, self.output_channels)
        if self.loop is not None:
            read_modules(self, self._refuse_loop(), self.num_layers, self.emb_features, self.norm_epsilon,
                         jnp.dtype(self.dtype or jnp.float32))

    @nn.nowrap
    def _refuse_loop(self) -> ResidualReads:
        """Refuse a loop the DiT does not run (`loop`): one moving its later passes otherwise than by residual
        reads, exiting before its last pass or gathered, or one beside TREAD's routes, a depth state or a
        pipeline's stages, each of which takes the blocks' tokens or state some other way. Its residual reads
        otherwise, as `refuse_unexiting_reads` classified them."""
        assert self.loop is not None
        reads = refuse_unexiting_reads(self.loop, "a DiT")
        if self.routes or self.attention_residuals is not None:
            raise ValueError("a DiT's loop reads its blocks' writes of one stream: TREAD's routes and a "
                             "depth state (attention_residuals) carry the tokens otherwise")
        return reads

    @property
    def provides(self) -> bool:
        """Whether a block publishes what a later one reads: none of a DiT's does."""
        return False

    @property
    def opens_store(self) -> bool:
        """Whether its loop's stack threads a store of publications: none, as no block publishes."""
        return False

    @property
    def residual_in_fp32(self) -> bool:
        """Whether its blocks' stream is held in float32 whatever its dtype: a DiT's is its dtype's."""
        return False

    @property
    def drops_masks(self) -> bool:
        """Whether its blocks draw dropout masks in a training step (`dropout_rate`)."""
        return bool(self.dropout_rate)

    def stack(self, x, *, span: tuple[int, int] | None = None, train: bool = False, decode: bool = False,
              kv_store=None, conditioning=None, rotation=None):
        """The blocks `span` (every one where None) over the tokens `x`, each modulated by `conditioning` and
        rotated by `rotation`: what a loop runs of them (`looping.run_loop`), as the forward runs them."""
        del decode, kv_store
        first, end = span or (0, self.num_layers)
        for block in self.blocks[first:end]:
            x = block(x, conditioning, rotation, train)
        return x

    @nn.nowrap
    def refined_flops(self, lengths, *, own_time: bool = False) -> float:
        """One `refined` query over `lengths` patch tokens: its loop's block's blocks' work and their reads'
        (`decoder_counts.read_flops`, its time a row's or a token's own where `own_time`), the noise time's
        conditioning none of it."""
        assert self.loop is not None
        first, end = self.loop.span(self.num_layers)
        return (sum(counted_flops(block, np.asarray(lengths)) for block in self.counted_blocks()[first:end])
                + read_flops(self, lengths, 1, own_time=own_time))

    def refined(self, anchor, offsets, tau, *, temb, textcontext=None, duration=None, train: bool = False,
                segments=None):
        """One evaluation of the loop's block by its residual reads by time (`looping.refined`) at the point
        `offsets` and time `tau` from its input tokens `anchor`, modulated by the conditioning of the noise
        time `temb` (the outer time, apart from the loop's own `tau`)."""
        conditioning = self.conditioning(temb, textcontext, duration)
        rotation = rope_for_scan(anchor, self.emb_features // self.num_heads, self.scan_order)
        return refined(self, anchor, offsets, tau, segments=segments, train=train, conditioning=conditioning,
                       rotation=rotation)

    def built_blocks(self, *, counted: bool = False) -> list[ModulatedBlock]:
        """The layers between the patch embedding and the output, all attention; `counted`,
        unbound and without remat (`counted_blocks`)."""
        return [self.layer(index, kind, counted=counted) for index, kind in enumerate(self.kinds())]

    @nn.nowrap
    def kinds(self) -> list[str]:
        """Each layer's mixer, in order."""
        return ['attn'] * self.num_layers

    @nn.nowrap
    def stage_kinds(self) -> list[tuple[str, ResidualSite | None]]:
        """Each layer's mixer and depth site (`attention_residuals`), in order: what a pipeline's stages
        repeat, as each stage runs one program over its local blocks (`pipelines`, `stage_sites`)."""
        depth = self.attention_residuals
        return [(kind, None if depth is None else depth.site(index))
                for index, kind in enumerate(self.kinds())]

    @nn.nowrap
    def stage_sites(self, store: Variables, stages: int) -> tuple[DecoderBank, ...]:
        """`StagedStacks`: the blocks, where `stages` split them (`pipelined`)."""
        return block_sites((), self.block_prefixes, self.stage_kinds(), stages)

    @nn.nowrap
    def layer(self, index: int, kind: str, *, counted: bool = False) -> ModulatedBlock:
        """Layer `index`'s block, of mixer `kind`, stored as `dit_block_{index}`; `counted`, unbound
        and without remat."""
        depth = self.attention_residuals
        block = functools.partial(ModulatedBlock if counted else remat_block(ModulatedBlock, self.remat),
                                  features=self.emb_features, num_heads=self.num_heads, mixer='attention',
                                  adaln_silu=self.adaln_silu, **self._block_options(),
                                  residual_site=None if depth is None else depth.site(index),
                                  name=f"dit_block_{index}")
        return block(parent=None) if counted else block()

    def __call__(self, x, temb, textcontext=None, train: bool = False, duration=None):
        stored = blocks_off_stages(self, type(self).__call__, self.block_prefixes, len(self.kinds()))
        if stored is not None:
            return stored(self, x, temb, textcontext, train, duration)
        _, H, W, _ = x.shape
        x_seq, inv_idx = self.embed(x)
        cond_emb = self.conditioning(temb, textcontext, duration)
        freqs_cis = rope_for_scan(x_seq, self.emb_features // self.num_heads, self.scan_order)

        starts = (
            {int(start): (ratio, int(end)) for ratio, start, end in self.checked_routes()} if train else {}
        )
        # The blocks' residual: the tokens, or the depth state they enter (`attention_residuals`).
        depth = self.attention_residuals
        x_seq = x_seq if depth is None else depth.entered(x_seq, self.num_layers)
        if self.loop is not None:
            if pipelines(self, self.stage_kinds()):
                raise LayoutRefused("a DiT's loop runs its blocks' passes on every device; train it on a "
                                    "mesh without a stage axis")
            # The noise time's conditioning modulates every evaluation alike; the loop's own time is its
            # reads'.
            looped = run_loop(self, x_seq, train=train, decode=False, conditioning=cond_emb,
                              rotation=freqs_cis)
            return self.output(looped, inv_idx, H, W)
        if pipelines(self, self.stage_kinds()):
            if starts:
                raise LayoutRefused(
                    "TREAD's routes take part of the tokens through a span of the blocks, and a pipeline's "
                    "stages over the stage axis run one program over every token; train the routed model "
                    "on a mesh without a stage axis")
            return self.output(self._depth_left(self.pipelined(x_seq, cond_emb, freqs_cis, train)),
                               inv_idx, H, W)
        rotation, held, kept, start, end = freqs_cis, None, None, None, None
        for index, block in enumerate(self.blocks):
            if index in starts:
                (ratio, end), start = starts[index], index
                held, kept = x_seq, self.kept_tokens(x_seq, ratio, index)
                # TREAD's `Router.start_route`: the tokens the router keeps.
                x_seq = gather_positions(x_seq, kept)
                if freqs_cis is not None:
                    rotation = rotary_freqs(kept, self.emb_features // self.num_heads, ROPE_THETA,
                                            dtype=at_least_fp32(x_seq.dtype))
            x_seq = block(x_seq, cond_emb, rotation, train)
            if index == end:
                # A token routed past the span keeps what it entered with, the span adding nothing to it: a
                # depth state's skipped layers close their (empty) entries in their own slots.
                assert start is not None and end is not None
                passed = held if depth is None else depth.skipped(held, range(start, end + 1))
                x_seq = scatter_tokens(passed, kept, x_seq)
                rotation, held, kept, start, end = freqs_cis, None, None, None, None

        return self.output(self._depth_left(x_seq), inv_idx, H, W)

    def _depth_left(self, state):
        """The stack's output as the output layer reads it: the depth state's last read where the blocks
        carried one, else the tokens."""
        return state if self.attention_residuals is None else self.output_res(state)

    def pipelined(self, tokens, conditioning, freqs_cis, train: bool):
        """The blocks over `tokens` as a pipeline over the stage axis (`pipelined_blocks`), each row
        modulated by its own `conditioning`, every one rotated alike."""
        kinds = self.kinds()

        def run(blocks, x, rows):
            for block in blocks:
                x = block(x, rows, freqs_cis, train)
            return x

        return pipelined_blocks(self, self.block_prefixes, len(kinds), tokens,
                                lambda index: self.layer(index, kinds[index]), run, rows=conditioning)

    def checked_routes(self) -> list[tuple[float, int, int]]:
        """Return `routes` as `(ratio, start, end)` tuples, after checking them.

        Each ratio must be in (0, 1), and the spans must be ordered, disjoint
        and inside the stack."""
        routes = [(float(ratio), int(start), int(end)) for ratio, start, end in self.routes]
        following = 0
        for ratio, start, end in routes:
            if not 0.0 < ratio < 1.0 or not following <= start <= end < self.num_layers:
                raise ValueError(f"a route is (ratio in (0, 1), start, end) over ordered, disjoint "
                                 f"spans of the {self.num_layers} blocks; got {self.routes}")
            following = end + 1
        return routes

    def kept_tokens(self, tokens: jax.Array, ratio: float, start: int) -> jax.Array:
        """Return the `[B, keep]` indices of the tokens a route at `start` computes on.

        As in the reference, these are the first `keep` of a uniform shuffle,
        in sequence order."""
        batch, count = tokens.shape[:2]
        noise = jax.random.uniform(self.make_rng("dropout"), (batch, count))
        kept = jnp.sort(jnp.argsort(noise, axis=1)[:, :count - int(count * ratio)], axis=1)
        self.sow("intermediates", f"route_{start}", kept)
        return kept
