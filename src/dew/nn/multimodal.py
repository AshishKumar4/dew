"""Image and audio conditioning around the shared causal decoder."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from typing import TYPE_CHECKING, Protocol, Self, overload, runtime_checkable

import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn, struct
from flax.typing import Dtype, PrecisionLike

from dew._model_types import wrapper
from dew.batch import POSITIONS_FIELD, Variables, part
from dew.layout import (
    Coordinates,
    cached_coordinates,
    coordinates as build_coordinates,
    prefix_sum,
    token_coordinates,
)
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.backbones.decoder_stack import DecoderBank, part_stage_sites
from dew.nn.flops import MissingFlopsCount, counted_flops, parameter_flops
from dew.nn.inputs import CrossContext, next_position
from dew.nn.kv_cache import POSITION, CacheSpec, Opened, cache_variables, kept, put_opened
from dew.nn.progress import Progress
from dew.nn.protocols import ExitPasses, OutputTable, ProjectionGroup, ReadsTrain, held_groups
from dew.nn.sharding import explicit_spec
from dew.nn.vision import ProjectorBase, TowerBase, TowerGeometry
from dew.nn.wrapping import DecoderWrapper

if TYPE_CHECKING:
    from dew.nn.backbones.decoder_stack import Loop
    from dew.nn.cross_attention import CrossBlocks
    from dew.nn.cross_pass import CrossPass
    from dew.nn.dex import DifferentialExtension
    from dew.nn.hyper_connections import HyperConnections
    from dew.nn.protocols import IndexedMixer


@runtime_checkable
class HardVocabularyEmbedder(Protocol):
    """A media embedder that also embeds a range of the text vocabulary, the
    hard tokens the decoder's own table does not hold, as Gemma 3n's vision
    and audio embedders do (modeling_gemma3n.py, Gemma3nMultimodalEmbedder)."""

    def embed_hard(self, ids: jax.Array) -> jax.Array: ...

    def merge_hard_embeddings(self, token_embeddings: jax.Array, ids: jax.Array) -> jax.Array: ...


@struct.dataclass
class Fusion:
    """Decoder token identities, their scaled, conditioned embeddings, and
    which positions media fill; both None where the decoder looks its tokens
    up itself."""

    tokens: jax.Array
    embeddings: jax.Array | None
    media: jax.Array | None


@overload
def _conditioner_modules(tower: TowerBase, projector: ProjectorBase, dtype, precision
                          ) -> tuple[nn.Module, ProjectorBase]: ...


@overload
def _conditioner_modules(tower: None, projector: ProjectorBase, dtype, precision
                          ) -> tuple[None, ProjectorBase]: ...


@overload
def _conditioner_modules(tower: TowerBase, projector: None, dtype, precision) -> tuple[nn.Module, None]: ...


@overload
def _conditioner_modules(tower: TowerBase | None, projector: ProjectorBase | None, dtype, precision
                         ) -> tuple[nn.Module | None, ProjectorBase | None]: ...


def _conditioner_modules(tower: TowerBase | None, projector: ProjectorBase | None, dtype, precision):
    """A media tower and native projector in the conditioner's compute policy: either may be absent, a
    projector of raw inputs or a tower whose encoding is the decoder's width (MiMo-V2.6's audio), not
    both."""
    if tower is None and projector is None:
        raise ValueError("media are read by a tower, a projector or both")
    return (None if tower is None else tower.build().clone(dtype=dtype, precision=precision),
            None if projector is None else projector.clone(dtype=dtype, precision=precision))


class VisionConditioner(nn.Module):
    """An image encoder and projector with row-aligned media inputs.

    Pixels have shape [batch, images, channels, height, width]. All images
    in a numeric batch share their processed resolution; the processor keeps
    per-image lengths and does not substitute preprocessing inside the model.
    `train` reaches a tower that reads it (`ReadsTrain`), as Gemma 3n's
    MobileNet does for its drop path, whichever inputs it takes.
    """

    vision: TowerBase
    projection: ProjectorBase
    dtype: Dtype | None = None
    precision: PrecisionLike = None

    def setup(self):
        self.tower, self.projector = _conditioner_modules(self.vision, self.projection,
                                                         self.dtype, self.precision)

    def __call__(self, conditioning: Mapping[str, jax.Array], train: bool = False) -> jax.Array:
        pixels = conditioning["pixel_values"]
        positions = conditioning.get("image_position_ids")
        grid = conditioning.get("image_grid_thw")
        if positions is not None and grid is not None:
            raise ValueError("image positions and grid_thw belong to different tower inputs")
        if pixels.ndim != (4 if positions is not None or grid is not None else 5):
            raise ValueError("pixel_values must be row-aligned NCHW images or positioned patch pixels")
        batch, images = pixels.shape[:2]
        flat = pixels.reshape(batch * images, *pixels.shape[2:])
        stochastic = {"train": train} if isinstance(self.tower, ReadsTrain) and self.tower.reads_train else {}
        if grid is not None:
            features = self.tower(flat, grid_thw=grid.reshape(batch * images, 3), **stochastic)
        elif positions is None:
            features = self.tower(flat, **stochastic)
        else:
            features = self.tower(
                flat, pixel_position_ids=positions.reshape(batch * images, *positions.shape[2:]), **stochastic
            )
        projected = self.projector(features)
        return projected.reshape(batch, images * projected.shape[1], projected.shape[-1])

    def initialize_parameters(self) -> None:
        """Create the media leaves during an ordinary token-only model init.

        Fixed-resolution towers use their configured image size. Other towers
        need only one pooling/merge block to create resolution-independent
        parameters; real batches supply their processed geometry later.
        """
        geometry = self.vision.geometry()
        side = geometry.image_size
        if side is None:
            side = (geometry.patch_size or 16) * (geometry.block_size or 2)
        channels = geometry.channels or 3
        self({"pixel_values": jnp.zeros((1, 1, channels, side, side), self.dtype or jnp.float32)})


    def fuse(self, embeddings: jax.Array, image_indices: jax.Array, conditioning: Mapping[str, jax.Array],
             train: bool = False) -> jax.Array:
        """`embeddings` `[B, S, D]` with the slots `image_indices` marks replaced by their soft features."""
        if image_indices.shape != embeddings.shape[:-1]:
            raise ValueError("image_indices must align with the token rows")
        return _place(embeddings, self(conditioning, train=train), image_indices)


class AudioConditioner(nn.Module):
    """An audio encoder and projector over row-aligned clips: either alone, a projector of raw frames
    (Gemma 4 Unified's) or a tower whose encoding is the decoder's width (MiMo-V2.6's), or both.

    Features have shape [batch, clips, frames, mel] with a True-for-valid
    frame mask. The table returned holds every clip's encoded frames back to
    back, ``clips * capacity`` per row, where capacity is the encoded frame
    count, or ``soft_tokens`` when the source fixes the slot count per clip
    (Gemma 3n): there, padded frames and the slots past the encoded frames
    carry the embedder's padding token, as modeling_gemma3n.py does.
    """

    audio: TowerBase | None
    projection: ProjectorBase | None
    soft_tokens: int | None = None
    padding_id: int | None = None
    dtype: Dtype | None = None
    precision: PrecisionLike = None

    def setup(self):
        self.audio_tower, self.audio_projector = _conditioner_modules(
            self.audio, self.projection, self.dtype, self.precision)

    def __call__(self, conditioning: Mapping[str, jax.Array]) -> jax.Array:
        features = conditioning["input_features"]
        mask = conditioning["input_features_mask"]
        if features.ndim != 4 or mask.shape != features.shape[:3]:
            raise ValueError("input_features must be [B, A, T, F] with a [B, A, T] frame mask")
        batch, clips = features.shape[:2]
        flat = features.reshape(batch * clips, *features.shape[2:])
        valid = mask.reshape(batch * clips, features.shape[2])
        if self.audio_tower is not None:
            encoding = self.audio_tower(flat, valid)
            flat, valid = encoding.features, encoding.mask
        projected = flat if self.audio_projector is None else self.audio_projector(flat)
        if self.soft_tokens is not None:
            if not isinstance(self.audio_projector, HardVocabularyEmbedder) or self.padding_id is None:
                raise ValueError("fixed audio slots require the Gemma 3n embedder and its padding token")
            padding = self.audio_projector.embed_hard(jnp.full((1, 1), self.padding_id, jnp.int32)).astype(
                projected.dtype
            )
            projected = jnp.where(valid[..., None], projected, padding)
            missing = self.soft_tokens - projected.shape[1]
            if missing < 0:
                raise ValueError(
                    f"{projected.shape[1]} encoded audio frames exceed the {self.soft_tokens} slots per clip"
                )
            projected = jnp.concatenate(
                [projected, jnp.broadcast_to(padding, (projected.shape[0], missing, projected.shape[-1]))],
                axis=1,
            )
        return projected.reshape(batch, clips * projected.shape[1], projected.shape[-1])

    def initialize_parameters(self) -> None:
        """Create the audio leaves during a token-only model init."""
        geometry = TowerGeometry() if self.audio is None else self.audio.geometry()
        # Without an audio tower, raw frames are the projector's input.
        mel = (geometry.mel_features or 128 if self.audio is not None
               else None if self.projection is None else self.projection.input_width)
        if mel is None:
            raise ValueError("a raw-audio projector declares its input width")
        # Fixed slots take no more encoded frames than they hold: one token's frames a slot.
        frames = 16 if self.soft_tokens is None else (geometry.frames_per_token or 16) * self.soft_tokens
        self({"input_features": jnp.zeros((1, 1, frames, mel), self.dtype or jnp.float32),
              "input_features_mask": jnp.ones((1, 1, frames), bool)})


def _place(embeddings: jax.Array, table: jax.Array, indices: jax.Array) -> jax.Array:
    """Replace the marked slots of embeddings with the indexed table rows."""
    rows = (jnp.arange(embeddings.shape[0])[:, None], jnp.maximum(indices, 0))
    picked = table.at[rows].get(out_sharding=explicit_spec(indices, table.ndim - 2))
    return jnp.where((indices >= 0)[..., None], picked.astype(embeddings.dtype), embeddings)



class MultimodalTransformer(DecoderWrapper):
    """Conditions the shared decoder on images and audio, using the ordinary decoder cache and head.

    ``image_indices`` and ``audio_indices`` give, for each token slot, the
    index of the soft feature that replaces it, or -1 for a text token. The
    towers run during conditioned forward and prefill calls; later decode
    steps read the cached language states and do not run the encoders again.
    The parameters keep the existing `language_model`, tower and projector
    names, and audio adds `audio_tower` and `audio_projector`. Gemma 3n also
    embeds its hard vision and audio vocabulary ranges through the embedders,
    and keeps placeholder ids for its per-layer inputs, as modeling_gemma3n.py
    does. The serving and training hooks are its language model's (`DecoderWrapper`); a
    clone keeps the towers and every variable's path. So is its cross-attention
    (`CrossAttending`): a call's context entries (`dew.nn.inputs.CONTEXT`) go to the
    language model's layers, beside the media the towers read.
    """

    wraps = "language_model"

    language_model: CausalTransformer
    vision: TowerBase | None
    projection: ProjectorBase | None
    family: str
    image_token_id: int | None
    pad_token_id: int = 0
    extra_placeholder_ids: tuple[int, ...] = ()
    audio: TowerBase | None = None
    audio_projection: ProjectorBase | None = None
    audio_soft_tokens: int | None = None
    dtype: Dtype | None = None
    precision: PrecisionLike = None

    @nn.nowrap
    def model_flops(self, lengths) -> float:
        """The language model's work over the real tokens; the media towers' and projectors' work is left
        out. A model with an audio encoder refuses: its encoder's work over its frames has no count here.
        A projector of raw audio frames alone (Gemma 4 Unified) is left out, as a vision projector is."""
        if self.audio is not None:
            raise MissingFlopsCount("MultimodalTransformer has no count of its audio encoder's work")
        return counted_flops(self.language_model, lengths)

    @nn.nowrap
    def parameter_flops(self, lengths) -> float:
        return parameter_flops(self.language_model, lengths)

    @property
    def cross_attention(self) -> CrossBlocks | None:
        return self.language_model.cross_attention

    @property
    def context_width(self) -> int:
        return self.language_model.context_width

    @property
    def context_dtype(self) -> jnp.dtype:
        return self.language_model.context_dtype

    @nn.nowrap
    def cross_flops(self, lengths, context_lengths) -> float:
        return self.language_model.cross_flops(lengths, context_lengths)

    @nn.nowrap
    def held_cross_flops(self, lengths, context_lengths) -> float:
        return self.language_model.held_cross_flops(lengths, context_lengths)

    @nn.nowrap
    def with_cross_attention(self, cross: CrossBlocks | None) -> Self:
        return self._over(self.language_model.with_cross_attention(cross))

    @property
    def dex(self) -> DifferentialExtension | None:
        return self.language_model.dex

    @nn.nowrap
    def with_dex(self, extension: DifferentialExtension | None) -> Self:
        return self._over(self.language_model.with_dex(extension))

    @nn.nowrap
    def dex_exported(self, variables: Mapping[str, Mapping]) -> dict[str, Mapping]:
        return self.language_model.dex_exported(variables)

    @nn.nowrap
    def dex_sites(self) -> tuple[tuple[str, ...], frozenset[int]]:
        held, attention = self.language_model.dex_sites()
        return ("language_model", *held), attention

    @nn.nowrap
    def logits_flops(self, lengths) -> float:
        return self.language_model.logits_flops(lengths)

    @nn.nowrap
    def selected_logits_flops(self, lengths, columns) -> float:
        return self.language_model.selected_logits_flops(lengths, columns)

    @nn.nowrap
    def admits_output_table(self, variables=None) -> bool:
        inner = None if variables is None else part(variables, "language_model")
        return self.language_model.admits_output_table(inner)

    @nn.nowrap
    def matrix_usage(self, path: tuple[str, ...], lengths, *, logits: bool = False):
        """The same native language scope the wrapper actually invokes without media."""
        relative = path[1:] if path and path[0] == 'params' else path
        if relative and relative[0] == 'language_model':
            return self.language_model.matrix_usage(relative[1:], lengths, logits=logits)
        if relative and relative[0] in ('conditioner', 'audio_conditioner'):
            return np.zeros(np.shape(lengths), np.int64)
        raise MissingFlopsCount(f"MultimodalTransformer has no matrix usage for {'/'.join(relative)}")

    def setup(self):
        if (self.vision is None) != (self.projection is None):
            raise ValueError("a vision embedding and its projector arrive together")
        if self.vision is not None and self.projection is not None:
            self.conditioner = VisionConditioner(
                self.vision, self.projection,
                dtype=self.dtype, precision=self.precision)
            nn.share_scope(self.conditioner, self)
        if self.reads_audio:
            self.audio_conditioner = AudioConditioner(
                self.audio, self.audio_projection, self.audio_soft_tokens,
                self.vocab_size - 1 if self.family == "gemma3n" else None,
                dtype=self.dtype, precision=self.precision)
            nn.share_scope(self.audio_conditioner, self)

    @property
    def reads_audio(self) -> bool:
        """Whether it reads audio clips: through an audio tower, a projector of raw frames, or both."""
        return self.audio is not None or self.audio_projection is not None

    def stage_sites(self, store: Variables, stages: int) -> tuple[DecoderBank, ...]:
        """The shared decoder's banks and any blocks the vision tower keeps together."""
        return (*super().stage_sites(store, stages), *part_stage_sites("tower", self.vision, store, stages))

    @property
    def num_nextn_predict_layers(self) -> int:
        return self.language_model.num_nextn_predict_layers

    @property
    def prediction_selects(self) -> bool:
        return self.language_model.prediction_selects

    @property
    def replaced_ids(self) -> frozenset[int]:
        """The ids `_fused` replaces wherever they occur (`dew.nn.protocols.ReplacesTokens`): Gemma 4's
        placeholders, which read as padding. Another family's read its table, but at the slots a call's
        media fill (`dew.nn.inputs.media_slots`)."""
        if not wrapper(self.family).gemma4:
            return frozenset()
        return frozenset({*self.extra_placeholder_ids,
                          *(() if self.image_token_id is None else (self.image_token_id,))})

    @property
    def replaces_media(self) -> bool:
        """Whether `_fused` gives each slot a call's media fill its towers' embedding in place of its id's
        (`dew.nn.protocols.ReplacesTokens`): every family's but one whose decoder hashes n-grams of the ids
        media fill (`Engram.media_stops` False, Qwen4-Exp's), which keeps that id and reads it from a token
        map of its table's rows, as its table would."""
        engram = self.language_model.engram
        return engram is None or engram.media_stops

    def fusion(self, tokens, image_indices=None, audio_indices=None, conditioning=None) -> Fusion:
        """The rows' media fused into their embeddings (`_fused`), the towers reading the media of
        `conditioning` (`CrossContext.parted`): what a scoring call's walk fuses once, in its opening piece,
        and every later piece reads (`hidden_states`' `fused`)."""
        return self._fused(tokens, image_indices, audio_indices, CrossContext.parted(conditioning)[1])

    def _fused(self, tokens, image_indices=None, audio_indices=None, conditioning=None,
               train: bool = False) -> Fusion:
        """Decoder token identities and their embeddings with media slots filled,
        which the main forward and every prediction depth read alike.

        Gemma 4's placeholder ids read as padding. Marked slots read the
        towers; the rest read the embedding table. Gemma 3n keeps placeholder
        ids for its per-layer inputs and embeds its hard media vocabulary
        ranges, so it runs this path with no payloads too; any other call
        without payloads leaves the decoder its own lookup.
        """
        if self.replaced_ids:
            placeholder = jnp.isin(tokens, jnp.asarray(sorted(self.replaced_ids), tokens.dtype))
            tokens = jnp.where(placeholder, self.pad_token_id, tokens)
        if conditioning is None and (image_indices is not None or audio_indices is not None):
            raise ValueError("media indices require conditioning payloads")
        if conditioning is None and self.family != "gemma3n":
            return Fusion(tokens, None, None)
        if conditioning is not None and image_indices is None and audio_indices is None:
            raise ValueError("conditioned inputs require image_indices or audio_indices")
        media = jnp.zeros(tokens.shape, bool)
        for indices in (image_indices, audio_indices):
            if indices is not None:
                if indices.shape != tokens.shape:
                    raise ValueError("media indices must align with the token rows")
                media = media | (indices >= 0)
        if self.family == "gemma3n":
            # Placeholder ids feed the per-layer inputs; the hard vocabulary
            # ranges above the per-layer table read the embedders instead, on
            # every call because sampling can emit them.
            decoder_tokens = jnp.where(
                (tokens >= 0) & (tokens < self.language_model.per_layer_vocab), tokens, 0
            )
        else:
            decoder_tokens = jnp.where(media, 0, tokens)
        # The decoder's own lookup (`token_embeddings`), so a placeholder no media fills reads as its
        # decoder reads it.
        embeddings = self.language_model.scaled_embeddings(
            self.language_model.token_embeddings(decoder_tokens))
        if self.family == "gemma3n":
            # Each must be a hard-vocabulary embedder, which an absent audio projector is not.
            embedders: list[ProjectorBase | None] = [self.conditioner.projector]
            if self.audio is not None:
                embedders.append(self.audio_conditioner.audio_projector)
            for embedder in embedders:
                if not isinstance(embedder, HardVocabularyEmbedder):
                    raise TypeError("Gemma 3n media embedders carry the hard vocabulary")
                embeddings = embedder.merge_hard_embeddings(embeddings, tokens)
        if conditioning is not None and image_indices is not None:
            if self.vision is None:
                raise ValueError("image_indices require a vision embedding")
            embeddings = self.conditioner.fuse(embeddings, image_indices, conditioning, train=train)
        if conditioning is not None and audio_indices is not None:
            if not self.reads_audio:
                raise ValueError("audio_indices require an audio tower or projector")
            embeddings = _place(embeddings, self.audio_conditioner(conditioning), audio_indices)
        # A decoder hashing n-grams of its prompt's own ids reads the placeholders media fill, as
        # Qwen4-Exp's per-layer embedding does (`ple_input_ids`, modeling_qwen4_exp.py:2269-2275).
        engram = self.language_model.engram
        if engram is not None and not engram.media_stops:
            decoder_tokens = jnp.where(media, tokens, decoder_tokens)
        return Fusion(decoder_tokens, embeddings, media)

    def mtp_hidden_states(self, hidden, tokens, train: bool = False, image_indices=None, conditioning=None,
                          image_groups=None, block_groups=None, rotary_positions=None,
                          audio_indices=None, coordinates: Coordinates | None = None):
        """Run the multi-token prediction layers over the same media embeddings and
        token fields as the main decoder (`hidden_states`), its tokens laid out by their
        `coordinates`."""
        _, media = CrossContext.parted(conditioning)
        fused = self._fused(tokens, image_indices, audio_indices, media, train=train)
        return self.language_model.mtp_hidden_states(
            hidden, fused.tokens, train=train, input_embeddings=fused.embeddings, image_groups=image_groups,
            block_groups=block_groups, rotary_positions=rotary_positions, coordinates=coordinates)

    def mtp_logits(self, hidden, tokens, **kwargs):
        """Return the shared language head's logits for each media-aware prediction depth."""
        return [self.language_model.logits_from_hidden(state)
                for state in self.mtp_hidden_states(hidden, tokens, **kwargs)]

    def mtp_step(self, hidden, tokens, *, image_indices=None, audio_indices=None, conditioning=None,
                 input_embeddings=None, **kwargs):
        """Run one candidate prediction step with the decoder's separate MTP cache.

        It returns the step's logits and hidden state. Pass either prepared
        `input_embeddings` or media `conditioning`, not both."""
        if conditioning is not None and input_embeddings is not None:
            raise ValueError("MTP receives either prepared embeddings or media conditioning")
        fused = self._fused(tokens, image_indices, audio_indices, conditioning)
        prepared = fused.embeddings if input_embeddings is None else input_embeddings
        return self.language_model.mtp_step(hidden, fused.tokens, input_embeddings=prepared, **kwargs)

    def stream_embeddings(self, tokens):
        """Return the decoder's own embeddings of `tokens` at its stream's width (`stream_embeddings`); a
        sampled token is always text, never media."""
        return self.language_model.stream_embeddings(tokens)

    def init_mtp_cache(self, batch_size: int):
        self.language_model.init_mtp_cache(batch_size)


    def hidden_states(self, tokens, loop_passes=None, **fields):
        """Run the decoder over text with the media embeddings spliced in: its final states
        (`hidden_and_mtp_inputs`'s first), its loop at the count of passes a call gives (`loop_passes`),
        named among its parameters as the language model's forward names it, so a run drawing a count per
        microbatch reads the wrapper's forward as counted (`phase_passes._takes_counts`)."""
        return self.hidden_and_mtp_inputs(tokens, loop_passes=loop_passes, **fields)[0]

    @nn.compact
    def hidden_and_mtp_inputs(self, tokens, train: bool = False, decode: bool = False, image_indices=None,
                              conditioning: Mapping[str, jax.Array] | None = None,
                              image_groups=None, block_groups=None, rotary_positions=None,
                              audio_indices=None, routed_experts=None, routed=None,
                              coordinates: Coordinates | None = None, whole_blocks: bool = False,
                              progress: Progress | None = None, attention_pairwise_mask=None,
                              attention_key_positions=None, attention_key_runs=None, attention_key_valid=None,
                              loop_passes=None, loop_piece=None, fused: Fusion | None = None):
        """Run the decoder over text with the media embeddings spliced in: its final states, and the
        prediction depths' input (the language model's `hidden_and_mtp_inputs`: its uncollapsed residual
        streams where the depths carry streams of their own, `mtp_hyper_connections`, sown under
        `prediction_inputs/states` where a caller opens the collection, as the language model sows them
        when it runs alone; else the final states).

        `conditioning` holds the towers' payloads, and `image_indices` and
        `audio_indices` say which token positions each one replaces. A
        decode step tracks the next position in the `cache` collection,
        because a media span advances a row by more than one token.
        `routed_experts` and `routed` replay a routing record and go to the
        language model unchanged. Engines record a row for every placeholder
        position too, so the `[B, S, layers, top_k]` layout matches the text.
        `coordinates`, `whole_blocks`, `progress` and the keys each token reads
        (`attention_pairwise_mask`, `attention_key_positions`, `attention_key_runs`,
        `attention_key_valid`), the count of its loop's passes a call runs (`loop_passes`) and the piece
        of its loop a scoring call runs (`loop_piece`) are the language model's
        (`CausalTransformer.hidden_and_mtp_inputs`); a scoring walk's later pieces read the media its
        opening piece fused (`fused`, `fusion`) in place of running the towers again, `conditioning` then
        holding its context alone:
        the tokens as the decoder reads them, so the cursor counts the places the layers do. The
        media replace their placeholders in place, so a token's keys are the same places with media
        fused as without.
        """
        if decode:
            # Its real tokens as the language model's cache keeps them (`cached_coordinates`): a laid-out
            # row's padding places no next token.
            coordinates = cached_coordinates(coordinates, tokens.shape[:2])
            cursor = cache_variables(self, self._position(tokens.shape[0]))[POSITION]
            valid = (jnp.ones(tokens.shape, bool) if coordinates is None or coordinates.valid is None
                     else coordinates.valid)
            positions = None if coordinates is None else coordinates.positions
            if rotary_positions is None and positions is None:
                positions = cursor.value[:, None] + prefix_sum(valid, dtype=jnp.int32) - 1
                coordinates = (build_coordinates(tokens.shape, positions=positions) if coordinates is None
                               else dataclasses.replace(coordinates, positions=positions))
            # The response's rule (`next_position`): past the last real token's position, or past
            # the largest coordinate of a multi-axis one.
            fields = {name: value for name, value in (("rotary_positions", rotary_positions),
                                                      (POSITIONS_FIELD, positions)) if value is not None}
            following = next_position(fields, valid)
            assert following is not None
            kept(cursor, jnp.where(valid.any(axis=1), following, cursor.value), POSITION)
        # The towers read the media; the language model reads the context, and checks it.
        context, media = CrossContext.parted(conditioning)
        if fused is None and media is None and self.is_initializing():
            if self.vision is not None:
                self.conditioner.initialize_parameters()
            if self.reads_audio:
                self.audio_conditioner.initialize_parameters()
        if fused is None:
            fused = self._fused(tokens, image_indices, audio_indices, media, train=train)
        hidden, prediction = self.language_model.hidden_and_mtp_inputs(
            fused.tokens, train=train, decode=decode, input_embeddings=fused.embeddings,
            image_groups=image_groups, block_groups=block_groups, rotary_positions=rotary_positions,
            media_mask=fused.media, routed_experts=routed_experts, routed=routed, coordinates=coordinates,
            conditioning=context, whole_blocks=whole_blocks, progress=progress,
            attention_pairwise_mask=attention_pairwise_mask, attention_key_positions=attention_key_positions,
            attention_key_runs=attention_key_runs, attention_key_valid=attention_key_valid,
            loop_passes=loop_passes, loop_piece=loop_piece)
        if (self.mtp_hyper_connections is not None and not self.is_initializing()
                and self.is_mutable_collection('prediction_inputs')):
            # Where an objective training the depths reads them.
            self.sow('prediction_inputs', 'states', prediction, reduce_fn=lambda _, value: value,
                     init_fn=lambda: None)
        return hidden, prediction

    def __call__(self, tokens, train: bool = False, decode: bool = False,
                 positions=None, segment_ids=None, image_indices=None,
                 conditioning: Mapping[str, jax.Array] | None = None,
                 attention_mask=None, image_groups=None, block_groups=None, rotary_positions=None,
                 audio_indices=None, coordinates: Coordinates | None = None,
                 progress: Progress | None = None, loop_passes=None):
        # The call's token layout converted once (`token_coordinates`), read alone from here on.
        coordinates = token_coordinates(tokens.shape, coordinates, segments=segment_ids, valid=attention_mask,
                                        positions=positions)
        hidden, prediction = self.hidden_and_mtp_inputs(
            tokens, train=train, decode=decode, image_indices=image_indices, conditioning=conditioning,
            image_groups=image_groups, block_groups=block_groups, rotary_positions=rotary_positions,
            audio_indices=audio_indices, coordinates=coordinates, progress=progress, loop_passes=loop_passes)
        assert isinstance(hidden, jax.Array), "a call of no loop piece hands on its final states"
        if self.is_initializing() and self.language_model.drafts_blocks:
            self.language_model.reach_drafter(tokens, hidden.dtype)
        if self.is_initializing() and self.num_nextn_predict_layers:
            # The depths drawn over what they read: the streams, where they carry streams of their own.
            self.mtp_hidden_states(prediction, tokens, train=train, image_indices=image_indices,
                                   conditioning=conditioning, image_groups=image_groups,
                                   block_groups=block_groups, rotary_positions=rotary_positions,
                                   audio_indices=audio_indices, coordinates=coordinates)
        return self.language_model.logits_from_hidden(hidden)

    def logits(self, tokens, *, train: bool = False, **fields):
        """Return the `[B, S, vocab]` fp32 logits of the whole sequence, media
        fused as `hidden_states` fuses them from `fields`. Without `decode`
        the call writes no cache."""
        return self.language_model.logits_from_hidden(self.hidden_states(tokens, train=train, **fields))

    def logits_from_hidden(self, hidden):
        """Return the decoder's logits of final states `hidden`."""
        return self.language_model.logits_from_hidden(hidden)

    @property
    def in_context(self) -> bool:
        """Whether the decoder holds a continuum level (`SteppedInContext`)."""
        return self.language_model.in_context

    @property
    def in_context_levels(self) -> int:
        """The decoder's continuum levels (`SteppedInContext`)."""
        return self.language_model.in_context_levels

    def head_bounds(self, states):
        """What bounds the decoder's head's curvature and slope past its level at `states`
        (`SteppedInContext`)."""
        return self.language_model.head_bounds(states)

    @nn.nowrap
    def in_context_level(self, variables):
        """The decoder's continuum level's parameters in `variables` (`SteppedInContext`)."""
        held = {**variables, "params": variables["params"][self.wraps]}
        return self.language_model.in_context_level(held)

    @nn.nowrap
    def with_in_context_level(self, variables, level):
        """`variables` holding `level` as the decoder's continuum level (`SteppedInContext`)."""
        held = self.language_model.with_in_context_level({"params": variables["params"][self.wraps]}, level)
        return {**variables, "params": {**variables["params"], self.wraps: held["params"]}}

    def continuum_states(self, hidden, index: int | None = None):
        """The decoder's final states `hidden` past its continuum levels, or past level `index` alone
        (`SteppedInContext`)."""
        return self.language_model.continuum_states(hidden, index)

    def level_terms(self, hidden, parts: tuple[str, ...], index: int = 0, passed: bool = False):
        """What bounds a damped step of the decoder's level `index`'s `parts` at the states it reads
        (`SteppedInContext`)."""
        return self.language_model.level_terms(hidden, parts, index, passed)

    def head_logits(self, states):
        """The decoder's head over states its continuum level already read (`SteppedInContext`)."""
        return self.language_model.head_logits(states)

    def states_and_logits(self, tokens, **kwargs):
        """Return the prediction depths' input and the logits from one media-aware forward pass
        (`hidden_and_mtp_inputs`, `CausalTransformer.states_and_logits`)."""
        hidden, prediction = self.hidden_and_mtp_inputs(tokens, **kwargs)
        return prediction, self.language_model.logits_from_hidden(hidden)

    def states_and_logits_at(self, tokens, slots, **kwargs):
        """Return the prediction depths' input (`states_and_logits`), and the logits of one slot per row.

        A prefill needs logits only at the position the first sample reads.
        Running the head over every prompt position would take most of a
        long request's transient memory, so this scores only `slots`.
        """
        hidden, prediction = self.hidden_and_mtp_inputs(tokens, **kwargs)
        assert isinstance(hidden, jax.Array), "a call of no loop piece hands on its final states"
        return prediction, self.language_model.logits_from_hidden(hidden[jnp.arange(hidden.shape[0]), slots])

    def output_table(self) -> OutputTable | None:
        """Return the decoder's head as the matrix its final states contract,
        or None where none does (`CausalTransformer.output_table`)."""
        return self.language_model.output_table()

    def vocabulary_rows(self) -> jax.Array:
        """The decoder's head rows (`CausalTransformer.vocabulary_rows`)."""
        return self.language_model.vocabulary_rows()

    @nn.nowrap
    def _position(self, rows: int) -> dict[str, Opened]:
        """Each row's next position, past the last its row holds (`POSITION`), 0 at first."""
        return {POSITION: Opened((rows,), jnp.int32)}

    @nn.nowrap
    def cache_spec(self, rows: int) -> CacheSpec:
        """The decode cache for `rows` rows: the next-position counter and the language model's
        (`CausalTransformer.cache_spec`); the towers keep none."""
        return {**self._position(rows), "language_model": self.language_model.cache_spec(rows)}

    def init_cache(self, batch_size: int):
        """Open the decode cache for `batch_size` rows as its holders state it (`cache_spec`), tracing no
        forward."""
        put_opened(self, self.cache_spec(batch_size))

    @property
    def loop(self) -> Loop | None:
        """The language model's loop (`CausalTransformer.loop`)."""
        return self.language_model.loop

    @nn.nowrap
    def walks_in_pieces(self) -> bool:
        """The language model's (`CausalTransformer.walks_in_pieces`), whose loop a scoring call walks."""
        return self.language_model.walks_in_pieces()

    @nn.nowrap
    def exit_passes(self, collections: Mapping[str, Mapping]) -> ExitPasses:
        """The language model's (`CausalTransformer.exit_passes`), from its scope of `collections`."""
        scoped = {name: tree["language_model"] for name, tree in collections.items()
                  if "language_model" in tree}
        return self.language_model.exit_passes(scoped)

    @nn.nowrap
    def with_passes(self, steps: int | None = None, layers: tuple[int, int] | None = None, *,
                    backprop_steps: int | None = None, remat: bool | None = None,
                    implicit: bool | None = None, exit_gate: bool | None = None,
                    exit_threshold: float | None = None, exits: bool | tuple[int, ...] | None = None,
                    theta_passes: int | None = None, messages: CrossPass | None = None) -> Self | None:
        language_model = self.language_model.with_passes(steps, layers, backprop_steps=backprop_steps,
                                                         remat=remat, implicit=implicit, exit_gate=exit_gate,
                                                         exit_threshold=exit_threshold, exits=exits,
                                                         theta_passes=theta_passes, messages=messages)
        return None if language_model is None else self._over(language_model)

    @nn.nowrap
    def with_loop(self, loop: Loop | None) -> Self:
        """The language model's (`CausalTransformer.with_loop`)."""
        return self._over(self.language_model.with_loop(loop))

    @nn.nowrap
    def inference_projection_groups(self, variables: Mapping[str, Mapping]) -> tuple[ProjectionGroup, ...]:
        """The language model's (`held_groups`); the towers run once per prefill and keep their layout."""
        return held_groups(self.language_model, "language_model", variables)

    @property
    def cache_rebuild_position(self) -> int | None:
        return self.language_model.cache_rebuild_position

    def mixed_admission_refusal(self) -> str | None:
        return "media fuse into a prefill's embeddings, which a mixed call does not carry"

    def split_prefill_refusal(self) -> str | None:
        return self.language_model.split_prefill_refusal()

    @property
    def mtp_hyper_connections(self) -> HyperConnections | None:
        return self.language_model.mtp_hyper_connections

    @property
    def indexed_mixers(self) -> tuple[IndexedMixer, ...]:
        return self.language_model.indexed_mixers


__all__ = ["MultimodalTransformer"]
