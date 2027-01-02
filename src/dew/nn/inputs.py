"""Numeric model inputs shared by preprocessing, training and generation."""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import itertools
import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal, NamedTuple, Protocol, overload, runtime_checkable

import jax
import jax.numpy as jnp
import numpy as np
from flax import struct
from jax.core import Tracer

from dew import _cache
from dew._coordination import agreed, agreed_same, from_every_process, spanned, within
from dew.batch import (
    COORDINATES_FIELD,
    POSITIONS_FIELD,
    SEGMENTS_FIELD,
    VALIDITY_FIELD,
    padded_rows,
    token_ids,
)
from dew.layout import (
    LAID_FIELDS,
    TOKEN_LAYOUT_FIELDS,
    Coordinates,
    Forks,
    coordinates,
    document_firsts,
    document_ranks,
    document_starts,
    field_coordinates,
    flat_field,
    laid_coordinates,
    prefix_max,
    prefix_min,
    prefix_sum,
    real_slots,
    token_positions,
    token_validity,
    with_validity,
)
from dew.mesh import SEQUENCE_AXIS, STAGE_AXIS
from dew.nn.progress import Progress
from dew.nn.scatter import gather_positions
from dew.nn.sharding import FORWARD, explicit_spec, placing, rows_like, whole
from dew.nn.visibility import block_ends

if TYPE_CHECKING:
    from PIL.Image import Image

# What a caller hands a host processor as one media argument: pixels or audio
# samples in an array, a PIL image, or one entry per row of either. The source's
# own processor is the only code that reads it; dew moves it.
type Media = np.ndarray | Image | Sequence[Media]

# A request as the pytree utilities walk it: the numeric inputs themselves,
# the arrays a caller assembled them from, and the tuples and records those
# travel in. A digest reads the structure and each leaf's shape and dtype, so
# a record's values are leaves to it and are not narrowed here.
type InputTree = (ModelInputs | jax.Array | np.ndarray
                  | Sequence[InputTree] | Mapping[str, object] | None)

# A keyword a model call takes past its tokens: a token field array, the tokens'
# layout (`Coordinates`), the conditioning mapping (`ModelInputs.kwargs`), a
# flag, or None for an absent input.
type ModelKwarg = jax.Array | Mapping[str, jax.Array] | Coordinates | Progress | bool | None

# A token field's `[B, W, ...]` response values from its `[B, S, ...]` prompt
# values, the prompt's `[B, S]` real slots and the width (`ModelInputs.extended`).
type FieldExtension = Callable[[jax.Array, jax.Array, int], jax.Array]

PredictionPhase = Literal["ordinary", "extend", "draft"]


def sequence_blocks(x: jax.Array, block: int, blocks: int | None = None, *,
                    leading: bool = False, fill=0) -> jax.Array:
    """`x` `[B, S, ...]` padded with `fill` at the end to `blocks` blocks of `block` positions (as
    many as `S` needs when None) and cut into them, `[B, blocks, block, ...]`, or with the blocks
    leading, `[blocks, B, block, ...]`, for a scan or map over them (`leading`)."""
    blocks = -(-x.shape[1] // block) if blocks is None else blocks
    x = jnp.pad(x, [(0, 0), (0, blocks * block - x.shape[1])] + [(0, 0)] * (x.ndim - 2),
                constant_values=fill)
    x = x.reshape(x.shape[0], blocks, block, *x.shape[2:])
    return jnp.moveaxis(x, 1, 0) if leading else x


MEDIA_INDEX_FIELDS = ("image_indices", "audio_indices")
"""The token fields naming the media feature each token reads, -1 for none: the placeholders media fill."""


def media_slots(fields: Mapping[str, object], shape: tuple[int, ...], *, xp=jnp):
    """Which of a request's `shape` `[B, S]` slots media fill: those any media index field it holds
    (`MEDIA_INDEX_FIELDS`) points at a feature from (>= 0); none where it holds none. A filled slot reads
    no embedding row of its id. `xp` is the array module."""
    filled = xp.zeros(shape, bool)
    for name in MEDIA_INDEX_FIELDS:
        indices = fields.get(name)
        if indices is not None:
            filled = filled | (xp.asarray(indices) >= 0)
    return filled


def pad_token_rows(rows: Sequence[Sequence[int]] | np.ndarray, *, pad_id: int = 0,
                   padding_side: Literal["left", "right"] = "left",
                   fields: Mapping[str, Sequence[Sequence[int]] | np.ndarray] | None = None,
                   width: int | None = None) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Pad ragged token rows and their scalar token fields on the host, to `width` when given (a
    fixed shape, which no row may exceed), else to the longest row.

    Filler IDs carry no content; attention_mask alone marks real slots. Rows
    that all fill the width come back without one: absent validity says every
    slot is real, which an all-true mask would hide from the model and cost it
    the fused attention kernel.
    """
    if padding_side not in ("left", "right"):
        raise ValueError("padding_side must be left or right")
    limits = np.iinfo(np.int32)
    if type(pad_id) is not int or not 0 <= pad_id <= limits.max:
        raise ValueError("pad_id must be a nonnegative int32 token id")
    arrays = [np.asarray(row) for row in rows]
    if not arrays or any(
        row.ndim != 1 or row.size == 0 or not np.issubdtype(row.dtype, np.integer) for row in arrays
    ):
        raise ValueError("each prompt must contain a nonempty integer token row")
    for row in arrays:
        _check_token_ids(row)
    longest = max(row.size for row in arrays)
    if width is None:
        width = longest
    elif longest > width:
        raise ValueError(f"a token row holds {longest} ids, more than the width {width}")
    tokens = np.full((len(arrays), width), pad_id, np.int32)
    valid = np.zeros(tokens.shape, bool)
    slots = [
        slice(width - row.size, width) if padding_side == "left" else slice(0, row.size) for row in arrays
    ]
    for index, (row, slot) in enumerate(zip(arrays, slots, strict=True)):
        tokens[index, slot] = row
        valid[index, slot] = True
    padded = {VALIDITY_FIELD: valid}
    for name, values in (fields or {}).items():
        aligned = [np.asarray(row) for row in values]
        if len(aligned) != len(arrays) or any(
            value.shape != row.shape for value, row in zip(aligned, arrays, strict=True)
        ):
            raise ValueError(f"token field {name!r} must align with the token rows")
        if name == VALIDITY_FIELD and any(np.any((row != 0) & (row != 1)) for row in aligned):
            raise ValueError(f"{VALIDITY_FIELD} must contain only zero or one")
        dtype = bool if name == VALIDITY_FIELD else np.result_type(*(row.dtype for row in aligned))
        value = np.zeros(tokens.shape, dtype=dtype)
        for index, (row, slot) in enumerate(zip(aligned, slots, strict=True)):
            value[index, slot] = row
        padded[name] = value
    if padded[VALIDITY_FIELD].all():
        del padded[VALIDITY_FIELD]
    return tokens, padded


def _check_token_ids(array: np.ndarray) -> None:
    """Refuse an integer array holding an id outside `token_id`'s law: 0 through int32's largest."""
    if np.any((array < 0) | (array > np.iinfo(np.int32).max)):
        raise ValueError("token IDs must be nonnegative int32 values")


def _token_row(row: object) -> list[int] | np.ndarray:
    """One row of token ids by `token_id`'s law, before rows join into one array, where NumPy would
    promote a bool into an id: a sequence token by token (`token_ids`), an array whole by its dtype,
    an integer one, whose range `host_token_rows` checks with the rest."""
    if isinstance(row, Sequence) and not isinstance(row, str | bytes):
        return token_ids(list(row), where="a token row")
    array = np.asarray(row)
    if not np.issubdtype(array.dtype, np.integer):
        raise ValueError(f"a token row holds integer token ids, got an array of {array.dtype}")
    return array


def host_token_rows(array: np.ndarray) -> np.ndarray:
    """Integer `[B, S]` token ids normalized on the host without a device round-trip,
    read by `token_id`'s law whatever container holds them."""
    if array.ndim != 2 or not np.issubdtype(array.dtype, np.integer):
        raise ValueError("tokens must be an integer [B, S] array")
    _check_token_ids(array)
    return array.astype(np.int32, copy=False)


@struct.dataclass
class DenoisingCondition:
    """Text conditioning in the form the published model families read it.

    - `context` holds the token states.
    - `pooled` is a pooled vector.
    - `time_ids` are the size and crop ids that the XL towers add.
    - `guidance` is the distilled guidance value, which a guidance-embedded
      transformer takes as a model input instead of running two guided
      branches.
    - `mask` is the `[B, tokens]` mask of the real token states in a
      right-padded `context`, read by a family that excludes padded keys.
    """

    context: jax.Array
    pooled: jax.Array | None = None
    time_ids: jax.Array | None = None
    guidance: jax.Array | None = None
    mask: jax.Array | None = None

    def aligned(self, given: DenoisingCondition) -> DenoisingCondition:
        """Return this conditioning with `given`'s distilled guidance value.

        The guidance value belongs to the row and not to its caption, so a
        dropped or unconditional caption keeps the guidance scale the
        checkpoint samples at.
        """
        return replace(self, guidance=given.guidance)


@struct.dataclass
class ModelInputs:
    """Token rows with sequence-aligned fields and row-aligned conditioning.

    Every leaf has the batch on axis 0, and each of ``token_fields`` also has
    the sequence on axis 1, at the length of ``tokens``. ``conditioning`` holds
    media payloads and their valid lengths. A token field such as
    ``image_indices`` gives the index of the media feature read at each text
    slot (-1 for a text token), so a sliced prompt still points at the same
    features. The processor validates the fields on the host. `take_rows`,
    `slice_tokens` and `align_left` also work inside JIT.
    """

    tokens: jax.Array
    token_fields: Mapping[str, jax.Array | Coordinates] = struct.field(default_factory=dict)
    conditioning: Mapping[str, jax.Array] = struct.field(default_factory=dict)

    @classmethod
    def from_value(cls, value: ModelInputs | jax.typing.ArrayLike | Sequence[Sequence[int]]) -> ModelInputs:
        """Return `value` as validated `ModelInputs`, without lossy id conversion or moving resident arrays.

        A `ModelInputs` is validated as it is, and a JAX array is wrapped where
        it sits. Anything else is read on the host as an integer `[B, S]`
        array, and ids that int32 cannot represent raise ValueError. Rows given
        as a sequence are each read by `token_id`'s law first (`_token_row`), so
        a bool among them is refused rather than promoted into an id.

        Its token layout is one `coordinates` field past here (`laid`): flat `segment_ids`,
        `attention_mask` and `positions` fields are converted once.

        Distributed algorithms call this inside their agreed validation phase.
        It runs no collectives and no model.
        """
        if isinstance(value, cls):
            prepared = value
        elif isinstance(value, jax.Array):
            prepared = cls(value)
        else:
            rows = ([_token_row(row) for row in value]
                    if isinstance(value, Sequence) and not isinstance(value, str | bytes) else value)
            prepared = cls(jnp.asarray(host_token_rows(np.asarray(rows))))
        prepared.validate()
        return prepared.laid()

    def laid(self) -> ModelInputs:
        """These inputs with their token layout as one `coordinates` field (`COORDINATES_FIELD`): their
        `Coordinates` as they are, else built once from their flat `segment_ids`, `attention_mask` and
        `positions` fields, which it replaces (`field_coordinates`); fields carrying both are refused.
        Every model method past `__call__` reads a layout only as `Coordinates` (ledger 1122)."""
        laid = field_coordinates(self.token_fields, self.tokens.shape)
        rest = {name: value for name, value in self.token_fields.items()
                if name not in (*TOKEN_LAYOUT_FIELDS, COORDINATES_FIELD)}
        return replace(self, token_fields=rest if laid is None else {**rest, COORDINATES_FIELD: laid})


    def validate(self) -> None:
        """Check the numeric layout on the host before dispatching a model.

        Raises ValueError when `tokens` is not an integer `[B, S]` array, when
        a token field has a reserved name or does not start with the tokens'
        shape, or when a conditioning entry has another batch size.
        """
        if self.tokens.ndim != 2 or not jnp.issubdtype(self.tokens.dtype, jnp.integer):
            raise ValueError("tokens must be an integer [B, S] array")
        reserved = {"tokens", "conditioning", "train", "decode", "rngs", "method",
                    "mutable", "capture_intermediates", "attention_pairwise_mask",
                    "attention_key_positions", "attention_key_runs", "attention_key_valid"}
        if reserved.intersection(self.token_fields):
            raise ValueError(
                f"token_fields cannot contain {sorted(reserved.intersection(self.token_fields))}"
            )
        for name, value in self.token_fields.items():
            # A field may be a tree of arrays; `coordinates` states which of its arrays run along the tokens
            # (`Coordinates.TOKEN_ALIGNED`), its documents' firsts one entry a document.
            aligned = value.tokens() if isinstance(value, Coordinates) else value
            for leaf in jax.tree.leaves(aligned):
                if leaf.ndim < 2 or leaf.shape[:2] != self.tokens.shape:
                    raise ValueError(
                        f"token field {name!r} must start with {self.tokens.shape}, got {leaf.shape}"
                    )
            if isinstance(value, Coordinates) and value.firsts is not None and (
                    value.firsts.shape[0] != self.tokens.shape[0]):
                raise ValueError(f"token field {name!r}'s documents' firsts must have batch size "
                                 f"{self.tokens.shape[0]}, got {value.firsts.shape}")
        # The tokens' layout is their coordinates or their flat fields, one of them (`laid_coordinates`).
        laid_coordinates(self.token_fields)
        for name, value in self.conditioning.items():
            if value.ndim < 1 or value.shape[0] != self.tokens.shape[0]:
                raise ValueError(f"conditioning {name!r} must have batch size {self.tokens.shape[0]}")

    def take_rows(self, indices: jax.Array) -> ModelInputs:
        """Select the same rows from tokens, sequence fields and media."""
        return replace(self,
            tokens=self.tokens[indices],
            token_fields={name: jax.tree.map(lambda leaf: leaf[indices], value)
                          for name, value in self.token_fields.items()},
            conditioning={name: value[indices] for name, value in self.conditioning.items()})

    def slice_tokens(self, start: int | None = None, stop: int | None = None) -> ModelInputs:
        """Slice the tokens and token fields to slots `start:stop`; media features keep their indices."""
        from dew.nn.scatter import slice_sequence

        # A field may be a tree of arrays, each sliced alike; `coordinates` slices its token-aligned ones
        # (`Coordinates.along_tokens`).
        def cut(leaf):
            return slice_sequence(leaf, start, stop) if isinstance(leaf, jax.Array) else leaf[:, start:stop]

        def sliced(value):
            if isinstance(value, Coordinates):
                return value.along_tokens(cut, prefix=start in (None, 0))
            return jax.tree.map(cut, value)

        return replace(self, tokens=cut(self.tokens),
                       token_fields={name: sliced(value) for name, value in self.token_fields.items()})

    def align_left(self, left_padding: jax.Array) -> ModelInputs:
        """Rotate each row so its real tokens start at slot 0 and its `left_padding` slots move to the end.

        Positions are token fields, so they move with the tokens and keep their
        values; they are not recomputed from the new slot numbers. Raises
        ValueError unless `left_padding` has one count per row.
        """
        if left_padding.shape != (self.tokens.shape[0],):
            raise ValueError("left_padding must have one count per token row")

        def shift(value: jax.Array) -> jax.Array:
            return rotate_rows(value, left_padding)

        def shifted(value):
            # `coordinates` rotates its token-aligned arrays (`Coordinates.along_tokens`).
            if isinstance(value, Coordinates):
                return value.along_tokens(shift)
            return jax.tree.map(shift, value)

        return replace(self, tokens=shift(self.tokens),
                            token_fields={name: shifted(value) for name, value in self.token_fields.items()})

    def kwargs(self) -> dict[str, jax.Array | Mapping[str, jax.Array] | Coordinates]:
        """Return the keyword arguments for a model call, without the tokens.

        Each token field is its own keyword, the token layout one `coordinates` keyword (`laid`), and
        ``conditioning`` is included only when it is not empty.
        """
        prepared: dict[str, jax.Array | Mapping[str, jax.Array] | Coordinates] = dict(
            self.laid().token_fields)
        if self.conditioning:
            prepared["conditioning"] = self.conditioning
        return prepared

    def extended(self, tokens: jax.Array, *, rules: Mapping[str, FieldExtension] | None = None
                 ) -> ModelInputs:
        """These inputs with a response's `[B, W]` `tokens` after the prompt's slots,
        each token field continued by its rule in `rules` or `RESPONSE_FIELDS`.

        A field with no rule raises ValueError rather than take a guessed
        value; the conditioning stays as it is. The rules read the prompt's
        real slots (`real_slots`), so a packed row's padding continues
        nothing. Works inside JIT.
        """
        if tokens.ndim != 2 or tokens.shape[0] != self.tokens.shape[0]:
            raise ValueError(f"a response is [{self.tokens.shape[0]}, W] token ids, got {tokens.shape}")
        known = {**RESPONSE_FIELDS, **(rules or {})}
        unruled = unruled_fields(self.token_fields, rules)
        if unruled:
            raise ValueError(f"token fields {unruled} have no rule for a response's slots; "
                             "name one in `rules`")
        valid = real_slots(self.token_fields, self.tokens.shape)
        width = tokens.shape[1]

        def continued(name: str, value: jax.Array | Coordinates) -> jax.Array | Coordinates:
            if isinstance(value, Coordinates):
                return _continued_layout(value, valid, width, known)
            return jnp.concatenate([value, known[name](value, valid, width).astype(value.dtype)], axis=1)

        return replace(
            self, tokens=jnp.concatenate([self.tokens, tokens.astype(self.tokens.dtype)], axis=1),
            token_fields={name: continued(name, value) for name, value in self.token_fields.items()})


def rotate_rows(values: jax.Array, shifts: jax.Array) -> jax.Array:
    """Each row of `values` `[B, S, ...]` rotated left by its own count in `shifts` `[B]`: slot `i`
    reads slot `(i + shift) % S`, so a row's first `shift` slots move to its end, and a negative
    count rotates it back."""
    slots = (jnp.arange(values.shape[1])[None, :] + shifts[:, None]) % values.shape[1]
    return gather_positions(values, slots)


def cu_seqlens(begins: jax.Array, sequences: int, firsts: jax.Array | None = None) -> jax.Array:
    """The cumulative offsets of the varlen sequences over the `[B * S]`
    tokens of `begins` `[B, S]`, which marks each sequence's first token: a
    kernel's `cu_seqlens` `[sequences + 1]`, the sequences past the marked
    ones empty at the end. Every row's first token begins one. They come from
    each row's documents' first slots, the batch's `firsts`
    (`Coordinates.firsts`) where given, offset by their rows and sorted: no
    scan over the flattened tokens, whose split over a mesh XLA runs a token
    a loop iteration (row 1897)."""
    rows, length = begins.shape
    given = document_firsts(begins, -(-sequences // rows)) if firsts is None else firsts
    split = explicit_spec(given)
    if split is not None:
        # A batch's few documents, whole on each device, as the kernels read the offsets.
        whole = jax.sharding.NamedSharding(split.mesh, jax.sharding.PartitionSpec())
        given = jax.sharding.reshard(given, whole)
    placed = jnp.where(given < length, given + jnp.arange(rows, dtype=jnp.int32)[:, None] * length,
                       rows * length).reshape(-1)
    starts = jnp.sort(placed)[:sequences]
    starts = jnp.pad(starts, (0, sequences - starts.shape[0]), constant_values=rows * length)
    return jnp.concatenate([starts, jnp.full((1,), rows * length, starts.dtype)]).astype(jnp.int32)


def coordinates_of(metadata: AttentionMetadata | None, batch: int, length: int) -> Coordinates:
    """The call's `Coordinates`: its metadata's, else those of whole rows of real tokens."""
    if metadata is not None and metadata.coordinates is not None:
        return metadata.coordinates
    return coordinates((batch, length))


def counted_places(segments=None, valid=None, positions=None) -> jax.Array | None:
    """Each token's place counted over its document's real tokens `[B, S]`, which windows, chunks and
    ALiBi read (`Coordinates`): the place its document's first real token is given (`positions`
    `[S]` or `[B, S]`, 0 where none are) plus the real tokens before it in its document, a padding
    slot the place before it. Places that count a document's real tokens, as `Coordinates.positions`
    does, come back as given, so a continuation or canvas origin cuts its chunks as its whole pass
    does; any other places move the rotation alone. None where no field is given: each token's
    place is its index. The counts run along the sequence, which JAX refuses over an Explicit axis
    that splits it; these fields are small, so each device takes its rows of each whole
    (`rows_like`)."""
    if segments is None and valid is None and positions is None:
        return None
    # A shared `[S]` vector of places is a row, its sequence the second dimension as the others'.
    given = None if positions is None else jnp.atleast_2d(positions)
    segments, valid, given = (None if x is None else rows_like(jnp.asarray(x), jnp.asarray(x))
                              for x in (segments, valid, given))
    shape = jnp.shape(next(x for x in (segments, valid, given) if x is not None))
    real = jnp.ones(shape, bool) if valid is None else jnp.asarray(valid, bool)
    if segments is not None:
        real = real & (segments != 0)
    starts = jnp.zeros(shape, bool) if segments is None else document_starts(segments, real)
    count = document_ranks(real, starts)
    if given is None:
        return count
    firsts = starts | (real & (prefix_sum(real, dtype=jnp.int32) == 1))
    slots = _last_marked(firsts)
    return jnp.take_along_axis(jnp.broadcast_to(given, shape), slots, axis=1) + count


def numbered_blocks(tokens: Coordinates, shape: tuple[int, int], block: int) -> jax.Array:
    """Each token's block of `block` places, counted over its document's real tokens
    (`counted_places`), numbered along its row from 0, a padding slot -1 `[B, S]`: the tokens a block
    router chooses its experts for together (`dew.nn.moe.Router.block_mask`), each row's and each
    document's own, so a request routes as it does alone and padding votes for none. The fields are
    read whole along the sequence for the whole count (`rows_like`), as `counted_places` reads them."""
    segments, valid = (None if x is None else rows_like(jnp.asarray(x), jnp.asarray(x))
                       for x in (tokens.segments, tokens.valid))
    counted = counted_places(segments, valid, tokens.positions)
    cut = jnp.broadcast_to(jnp.arange(shape[1]) if counted is None else counted, shape) // block
    opens = jnp.concatenate([jnp.ones_like(cut[:, :1], bool), cut[:, 1:] != cut[:, :-1]], axis=1)
    if segments is not None:
        real = jnp.ones(shape, bool) if valid is None else jnp.broadcast_to(valid, shape)
        opens = opens | document_starts(jnp.broadcast_to(segments, shape), real)
    # Typed as the device array `prefix_sum`'s jnp sum is (its type also reads its numpy branch's).
    numbered = jnp.asarray(prefix_sum(opens, dtype=jnp.int32)) - 1
    if valid is None:
        return numbered
    return jnp.where(jnp.broadcast_to(valid, shape), numbered, -1)


def document_reach(segments, valid, places) -> jax.Array:
    """Each token's document's furthest place `[B, S]`: the largest of `places` over the document's real
    tokens, which LongRoPE picks its factors by, as the reference picks them by a sequence's largest
    position, so a packed document reads the factors it reads alone, its places in any order. A padding
    slot reads the next document's, or its row's last. Documents are where `document_starts` puts them."""
    segments = rows_like(jnp.asarray(segments), jnp.asarray(segments))
    shape = jnp.shape(segments)
    places = rows_like(jnp.broadcast_to(places, shape), segments)
    real = segments != 0
    if valid is not None:
        real = real & rows_like(jnp.asarray(valid, bool), segments)
    index = jnp.broadcast_to(jnp.arange(shape[1]), shape)
    starts = document_starts(segments, real)
    # Each real token's document, numbered per row from its first real token, and that document's
    # largest place; a padding slot's number reaches no document.
    numbered = prefix_sum(starts | (real & (prefix_sum(real, dtype=jnp.int32) == 1)), dtype=jnp.int32)
    documents = jnp.where(real, numbered + jnp.arange(shape[0])[:, None] * (shape[1] + 1), -1)
    furthest = jax.ops.segment_max(jnp.where(real, places, jnp.iinfo(jnp.int32).min).ravel(),
                                   documents.ravel(), num_segments=shape[0] * (shape[1] + 1))
    held = jnp.take(furthest, jnp.maximum(documents, 0)).reshape(shape)
    # The slot of the next document's first real token after each slot, the row's length past the last.
    following = jnp.where(starts, index, shape[1])
    following = prefix_min(following, reverse=True)
    following = jnp.pad(following[:, 1:], ((0, 0), (0, 1)), constant_values=shape[1])
    # The last real token before it, which ends the slot's document.
    ends = jnp.take_along_axis(_last_marked(real), following - 1, axis=1)
    return jnp.take_along_axis(held, ends, axis=1).astype(places.dtype)


def _last_marked(marked: jax.Array) -> jax.Array:
    """Each slot's last `marked` slot at or before it `[B, S]`, 0 before any: a document's first
    slot where `marked` holds its starts (`counted_places`), its last real one where it holds the
    real tokens (`document_reach`)."""
    return jnp.asarray(prefix_max(jnp.where(marked, jnp.arange(marked.shape[1]), 0)))


CONTEXT = "context"
"""The `ModelInputs.conditioning` entry a decoder's cross-attention layers read,
`[B, C, features]` (`dew.nn.cross_attention`)."""
CONTEXT_LENGTHS = "context_lengths"
"""The `ModelInputs.conditioning` entry counting each row's real context tokens, `[B]`
integers; a row's padding comes after them. Without it every context token is real."""
CONTEXT_SEGMENTS = "context_segments"
"""The `ModelInputs.conditioning` entry naming each context token's document `[B, C]` integers, the
packed row of the call it belongs to (0 for padding): a call's token reads the context of its own
document alone, as several packed rows each read their own context. Without it every token of a row
reads the row's whole context."""


@struct.dataclass
class CrossContext:
    """The sequence a call's cross-attention layers read: `embeddings` `[B, C, features]`
    and each row's count of real tokens, `lengths` `[B]` int32, its padding after them, and where the
    row packs several documents, each context token's document, `segments` `[B, C]` (0 for padding,
    `CONTEXT_SEGMENTS`), whose tokens the call's tokens of that document alone read; and the call's own
    tokens' documents, `queries` `[B, S]`, which the decoder sets from its coordinates."""

    embeddings: jax.Array
    lengths: jax.Array
    segments: jax.Array | None = None
    queries: jax.Array | None = None

    @staticmethod
    def queries_of(coordinates: Coordinates | None) -> jax.Array | None:
        """The documents a call's tokens read a context by, `[B, S]` (`queries`): its coordinates' segments,
        over forks each token's tree, a row's documents continuing one another; None where its coordinates
        name none."""
        if coordinates is None or coordinates.segments is None:
            return None
        segments = coordinates.segments
        return segments if coordinates.forks is None else coordinates.forks.trees(segments)

    @staticmethod
    def parted(conditioning: Mapping[str, jax.Array] | None
               ) -> tuple[dict[str, jax.Array] | None, dict[str, jax.Array] | None]:
        """`conditioning`'s context entries (`CONTEXT`, `CONTEXT_LENGTHS`), which a decoder reads, and
        the rest, which a module around the decoder reads itself (a multimodal model's media); each
        None where it holds nothing."""
        context = {name: value for name, value in (conditioning or {}).items()
                   if name in (CONTEXT, CONTEXT_LENGTHS, CONTEXT_SEGMENTS)}
        rest = {name: value for name, value in (conditioning or {}).items() if name not in context}
        return context or None, rest or None

    @classmethod
    def from_conditioning(cls, conditioning: Mapping[str, jax.Array]) -> CrossContext:
        """The context a call's `conditioning` carries under `CONTEXT`, `CONTEXT_LENGTHS` and
        `CONTEXT_SEGMENTS`, as JAX arrays (`checked`)."""
        embeddings, lengths, segments = cls.checked(conditioning, jnp)
        return cls(jnp.asarray(embeddings), jnp.asarray(lengths, jnp.int32),
                   None if segments is None else jnp.asarray(segments, jnp.int32))

    @staticmethod
    def checked(conditioning: Mapping[str, jax.typing.ArrayLike], xp=np
                ) -> tuple[jax.typing.ArrayLike, jax.typing.ArrayLike, jax.typing.ArrayLike | None]:
        """The context, its lengths and its tokens' documents a call's `conditioning` carries under
        `CONTEXT`, `CONTEXT_LENGTHS` and `CONTEXT_SEGMENTS`, as arrays of `xp` (NumPy's on the host,
        where a server admits a request; JAX's), each row's length its context's width where none is
        given, the documents None where none are given, each in the dtype given.

        Raises ValueError for any other entry, for a context that is not
        `[B, C, features]` floats, for lengths that are not one integer
        per row, and for documents that are not one integer per context token.
        """
        unknown = sorted(set(conditioning) - {CONTEXT, CONTEXT_LENGTHS, CONTEXT_SEGMENTS})
        if unknown or CONTEXT not in conditioning:
            raise ValueError(f"a decoder's conditioning is {CONTEXT!r} and optionally {CONTEXT_LENGTHS!r} "
                             f"and {CONTEXT_SEGMENTS!r}, got {sorted(conditioning)}")
        embeddings = xp.asarray(conditioning[CONTEXT])
        if embeddings.ndim != 3 or not jnp.issubdtype(embeddings.dtype, jnp.floating):
            raise ValueError(f"a context is [B, C, features] floats, got "
                             f"{embeddings.dtype}{embeddings.shape}")
        lengths = conditioning.get(CONTEXT_LENGTHS)
        if lengths is None:
            lengths = xp.full(embeddings.shape[:1], embeddings.shape[1], np.int32)
        lengths = xp.asarray(lengths)
        if lengths.shape != embeddings.shape[:1] or not jnp.issubdtype(lengths.dtype, jnp.integer):
            raise ValueError(f"context lengths are one integer per row, [{embeddings.shape[0]}], "
                             f"got {lengths.dtype}{lengths.shape}")
        segments = conditioning.get(CONTEXT_SEGMENTS)
        if segments is not None:
            segments = xp.asarray(segments)
            if segments.shape != embeddings.shape[:2] or not jnp.issubdtype(segments.dtype, jnp.integer):
                raise ValueError(f"context segments are one integer per context token, "
                                 f"{list(embeddings.shape[:2])}, got {segments.dtype}{segments.shape}")
        return embeddings, lengths, segments


MIXES = "mixes"
"""The metadata key of an `AttentionMetadata` field that says which tokens a mixer lets each token read, or
how much (`MIXING`)."""


class mixing_property(property):
    """An `AttentionMetadata` property that says which tokens a mixer lets each token read, as a field marked
    `MIXES` does (`MIXING`)."""


@struct.dataclass
class AttentionMetadata:
    """Per-token data the layers read alongside their inputs, independent of physical cache-slot addresses.

    `token_ids` are the rows' vocabulary ids, for a layer that routes by them
    (DeepSeek V4's hash router); the model sets them when it has such a layer.
    `engram_ids` are every engram layer's n-gram bucket ids,
    `[B, S, layers, columns]`. The model hashes them from the token ids once
    for the whole stack (`dew.nn.engram`), the same way it gives a hash router
    the ids. `media` `[B, S]` marks the positions a media encoder fills;
    DeepSeek-V4.1 routes those by its image bias and keeps them out of every
    n-gram. `admitted` turns a cached call into a serving step's mixed call
    (`Admitted`). `position_bias` is added to every attention logit,
    `[B or 1, heads, S, keys]`: T5's relative position table, which its
    encoder computes once for its layers. `blocks` `[B, S]` number each row's
    routing blocks of `routing_block` places for a block router
    (`numbered_blocks`), which the model computes once for its layers.
    `context` is the sequence its cross-attention layers read (`CrossContext`).
    `progress` `[B]` is the updates the run committed before a training step, its declared input
    (`dew.nn.progress`), one row's apiece, None at the run's end; a layer whose computation changes over
    a run reads it.
    `pairwise_mask` `[B, S, keys]`, or `key_runs` `[B, S, R, 2]`, each query's
    key intervals whose union it reads, replaces a call's visibility, a
    windowed layer windowing it over `key_positions` `[B, keys]`, and
    `key_valid` `[B, keys]` hides the keys it marks out from every query (a
    cached call's keys a call excludes, read as the template's key ids).

    `image_groups` and `block_groups` `[B, S]` int32 number the tokens' blocks,
    each a run of contiguous tokens, an image's or a prompt's, and -1 for a
    token outside any, padding among them; the model calls take them as
    `image_groups=` and `block_groups=`, and so does
    `dew.nn.attention.scaled_dot_product_attention`. A causal attention layer that reads
    them (`AttentionMixer.bidirectional_images`, `bidirectional_blocks`) lets
    each token of an image see the image's later tokens within its window,
    and each token of a block its whole block, within its document; a layer
    reading both sees the union, and every other layer stays causal.

    `coordinates` are the tokens' documents, validity, positions and cache
    slots (`Coordinates`). Their `right_padded` says each row's real tokens
    come first, its padding after them, as a training batch pads its rows. A
    real token then reads no padding through a causal layer, so those layers
    skip what would keep it out: causal attention takes no key mask and stays
    on its fused kernel, and a conv reads the row as it stands
    (`dew.nn.linear.held_conv1d`). A padding slot's output is then
    unspecified.
    """

    coordinates: Coordinates | None = None
    image_groups: jax.Array | None = None
    block_groups: jax.Array | None = None
    rotary_positions: jax.Array | None = None
    pairwise_mask: jax.Array | None = struct.field(default=None, metadata={MIXES: True})
    key_positions: jax.Array | None = struct.field(default=None, metadata={MIXES: True})
    key_runs: jax.Array | None = struct.field(default=None, metadata={MIXES: True})
    key_valid: jax.Array | None = struct.field(default=None, metadata={MIXES: True})
    token_ids: jax.Array | None = None
    engram_ids: jax.Array | None = None
    media: jax.Array | None = None
    admitted: Admitted | None = struct.field(default=None, metadata={MIXES: True})
    position_bias: jax.Array | None = struct.field(default=None, metadata={MIXES: True})
    blocks: jax.Array | None = None
    context: CrossContext | None = None
    progress: jax.Array | None = None
    routing_block: int | None = struct.field(pytree_node=False, default=None)
    whole_blocks: bool = struct.field(pytree_node=False, default=False)
    """Whether each block of `block_groups` is its document's whole run of real tokens, as its producer
    states it (a decision row read whole, `SegmentLayout.split` 'whole'): a layer that reads blocks
    whole then reads each document both ways, which is non-causal attention by documents, and takes it so
    (`CausalSelfAttention._masking`), its blocks unread."""

    @property
    def valid(self) -> jax.Array | None:
        """The real tokens (`Coordinates.valid`), None where every token is."""
        return None if self.coordinates is None else self.coordinates.valid

    @property
    def right_padded(self) -> bool:
        return self.coordinates is not None and self.coordinates.right_padded

    @mixing_property
    def forks(self) -> Forks | None:
        """The documents that continue another (`Coordinates.forks`), None where none does."""
        return None if self.coordinates is None else self.coordinates.forks


def fork_runs(metadata: AttentionMetadata, batch: int, queries: int, anchor=None,
              groups: Sequence[str] = ()):
    """The key runs `[B, queries, R, 2]` a call's forks give its attention (`dew.layout.Forks.runs`), None
    where it has none: the call's whole visibility, so a token of a group the layer reads both ways
    (`groups`, the metadata's fields it reads, a prefix run's blocks) reaches its group's end within its
    document (`dew.nn.visibility.block_ends`). An uncached call's runs are over its own tokens. A cached
    call's tokens follow the row's cache (`anchor`, `(first, start)` `[B]` each: the slot the call's first
    real token is stored at, its real tokens after it in their order as the cache compacts them
    (`cache_positions`), and the first slot of the row's last cached document, the one the call's roots
    continue): each run's bounds move to the slots its real tokens are stored at, a run of none empty, and
    a run of the cache's document, `[start, first)`, comes before every token's chain."""
    forks = metadata.forks
    if forks is None:
        return None
    coordinates = metadata.coordinates
    assert coordinates is not None
    segments = (jnp.ones((batch, queries), jnp.int32) if coordinates.segments is None
                else jnp.asarray(coordinates.segments, jnp.int32))
    reach = None
    for name in groups:
        numbered = getattr(metadata, name)
        if numbered is not None:
            ends = jnp.where(jnp.asarray(numbered) >= 0, block_ends(numbered), 0)
            reach = ends if reach is None else jnp.maximum(reach, ends)
    runs = forks.runs(segments, reach)
    if anchor is None:
        return runs
    first, start = (jnp.asarray(x, jnp.int32)[:, None, None] for x in anchor)
    before = _stored_before(metadata, batch, queries)
    stored = jax.vmap(lambda counts, bounds: counts[bounds])(before, runs) + first[..., None]
    moved = jnp.where((stored[..., 1] > stored[..., 0])[..., None], stored, 0)
    real = (segments > 0)[:, :, None]
    cache = jnp.where(real[..., None], jnp.stack([jnp.broadcast_to(start, (batch, queries, 1)),
                                                  jnp.broadcast_to(first, (batch, queries, 1))], -1), 0)
    return jnp.concatenate([cache, moved], axis=2)


def _stored_before(metadata: AttentionMetadata | None, batch: int, queries: int) -> jax.Array:
    """Each call slot's count of the real tokens before it, `[B, queries + 1]`: a cached call's cache stores
    its next real token that far past the slot its first is stored at (`fork_runs`' `anchor`)."""
    valid = coordinates_of(metadata, batch, queries).valid
    # A call that states no validity holds real tokens alone.
    real = jnp.ones((batch, queries), bool) if valid is None else jnp.asarray(valid, bool)
    # The count before each row's first slot, placed as its tokens are (an Explicit mesh's rows split).
    counted = prefix_sum(real, dtype=jnp.int32)
    return jnp.concatenate([jnp.zeros_like(counted[:, :1]), counted], axis=1)


def fork_slots(metadata: AttentionMetadata | None, batch: int, queries: int, first) -> jax.Array:
    """The slots `[B, queries]` a cached call's tokens are stored at, its real tokens after `first` `[B]`
    (`fork_anchor`'s) in their order, -1 for a padding token, which no slot holds: the queries' own keys,
    whose blocks they read whole (`scaled_dot_product_attention`'s `query_slots`)."""
    before = _stored_before(metadata, batch, queries)
    # A token the cache stores is one its count of real tokens passes.
    stored = before[:, 1:] > before[:, :-1]
    return jnp.where(stored, before[:, :-1] + jnp.asarray(first, jnp.int32)[:, None], -1)


def intersected_runs(first, second):
    """The key runs `[B, Q, R1 * R2, 2]` a query reads where it reads `first` `[B, Q, R1, 2]` and `second`
    `[B, Q, R2, 2]` both: each pair's overlap, `(0, 0)` where a pair's is empty. Disjoint runs on either
    side keep the overlaps disjoint."""
    lo = jnp.maximum(first[:, :, :, None, 0], second[:, :, None, :, 0])
    hi = jnp.minimum(first[:, :, :, None, 1], second[:, :, None, :, 1])
    kept = hi > lo
    runs = jnp.stack([jnp.where(kept, lo, 0), jnp.where(kept, hi, 0)], axis=-1)
    return runs.reshape(*runs.shape[:2], -1, 2)


REFERENCE_START = 0.25
"""The strength `λ₀` a looped pass's differential attention starts at (`Reference`): its heads `(M - λ R)
/ (1 - λ₀)`, which are `M` exactly where its reference reads as the pass does and `λ` is `λ₀`."""


class Reference(NamedTuple):
    """A looped pass's reference for its attention's differential (`MixerCall.reference`,
    `ResidualReads.differential_attention`): the stream before the layer's read, normed as the layer's input
    is (`x`, `[B, S, D]`), whose queries the attention takes beside its own over the same keys and values,
    and each token's and head's strength `λ` of their difference (`strength`, `[B, S, heads]`, at least
    fp32)."""

    x: jax.Array
    strength: jax.Array


@dataclass(frozen=True)
class MixerCall:
    """Everything a token mixer is called with beside its input: the stack's
    per-token `metadata`, whether the call `decode`s against the layer's cache,
    and the store a run of layers shares keys and values through (`kv_store`),
    which a provider writes and a sharing layer reads. A mixer declares the
    `MIXING` fields it reads (`reads`), and the block refuses to call it with
    any other one set (`unread`)."""

    metadata: AttentionMetadata | None = None
    decode: bool = False
    kv_store: dict | None = None
    """Each name a layer publishes under to the run's later layers: attention's
    keys, values and positions, an index selection, a draft's context."""
    depth: jax.Array | None = None
    """The layer's index in its stack `[1, 1]`, one for every token, where its mixer reads it
    (`MixerBase.reads_depth`): data a scan of like layers hands each one (`LayerInputs.depth`)."""
    site_inputs: Mapping[str, jax.Array] | None = None
    """The inputs of a mixer's sites past its first (`dew.nn.protocols.InputSites`), by site, where a looped
    pass merges its message into each apart (`dew.nn.cross_pass`); None reads the call's input at every
    site."""
    reference: Reference | None = None
    """A looped later pass's reference for its attention's differential (`Reference`), where its mixer
    differences its heads against the stream before the layer's read (`dew.nn.protocols.ReadsReference`);
    None elsewhere."""

    def unread(self, reads: frozenset[str]) -> tuple[str, ...]:
        """The `MIXING` fields this call sets that a mixer reading `reads` does not read."""
        return tuple(name for name in self._set() if name not in reads)

    def given(self, reads: frozenset[str]) -> tuple[str, ...]:
        """The `MIXING` fields this call sets that a mixer reading `reads` reads (`unread`'s others)."""
        return tuple(name for name in self._set() if name in reads)

    def _set(self) -> tuple[str, ...]:
        """The `MIXING` fields this call's metadata sets, in `MIXING`'s order."""
        if self.metadata is None:
            return ()
        return tuple(name for name in MIXING if getattr(self.metadata, name) is not None)


PLAIN_CALL = MixerCall()
"""A mixer call over whole rows of real tokens: no metadata, no cache, no store."""


@struct.dataclass
class Admitted:
    """A serving step's cached call over every token it runs, in one row for each of the `groups` groups the
    cache's rows split into (a mesh's row groups, one without).

    A group's tokens are `fed` per cache row of its own, in row
    order (one, or a speculative block's), then the prompt pieces of its share of the `A`
    rows admitted this step, `W` tokens each, its row `slots[a]` continuing from
    slot `cursors[a]`; the pieces come group by group, as the rows do, and `slots` counts within the group. A
    slot past the group's rows is padding. Attention writes every valid token's
    keys into its row and reads that row's cache (`CausalSelfAttention`), so
    pieces that follow one another in a row may share the call, as a prompt's lanes do
    (`laned`, `dew.nn.lanes`), where every other layer that reads other tokens hands its
    row's state from one to the next (`dew.nn.mixer_base.MixerBase.lane_states`);
    every other layer works token by token, so the step's projections read
    their weights once for the decoding rows and the prompts together.
    Unless `continuing`, every piece starts its row (the cursors are 0), and
    a piece's queries read its own keys rather than the row's whole cache.
    Over a paged cache `tables` are the admitted rows' page tables. `keys`, where given, are each piece's
    request's stochastic-rounding key data (`dew.nn.kv_cache.ROUNDING_KEYS`, `dew.sampling.text.
    rounding_keys`): the key a piece that starts its row opens its row with, as its own prefill's cache
    holds it; a continuing piece's row keeps its own.
    """

    slots: jax.Array
    cursors: jax.Array
    tables: jax.Array | None = None
    continuing: bool = struct.field(pytree_node=False, default=True)
    keys: jax.Array | None = None
    fed: int = struct.field(pytree_node=False, default=1)
    groups: int = struct.field(pytree_node=False, default=1)
    laned: bool = struct.field(pytree_node=False, default=False)
    """Whether the pieces are lanes, a prompt's one after another (`dew.nn.lanes`)."""


MIXING = (*(field.name for field in dataclasses.fields(AttentionMetadata) if field.metadata.get(MIXES)),
          *(name for name, value in vars(AttentionMetadata).items() if isinstance(value, mixing_property)))
"""The `AttentionMetadata` fields that say which tokens a mixer lets each token
read, or how much, each marked where it is declared (`MIXES`, `mixing_property`):
a call's own mask, or its keys' runs, and the key positions it is read by, a
server's mixed layout, an additive bias, the documents that continue another
(`Forks`). A mixer runs a call that sets one only where it reads it
(`MixerCall`). The rest describe the tokens themselves, which a mixer reads as
far as its form uses them: their coordinates, rotary positions, and image and
block groups, which only attention that sees an image or a block whole reads,
and the ids the block reads for its feed-forward and n-gram lookup."""

TOKENWISE = frozenset(MIXING)
"""The `MIXING` fields a mixer that reads no other token holds to: every one,
by construction, since none changes what a token alone computes."""


FEEDFORWARD_ROUTES = 'feedforward'
"""The routing record's key for a layer's routed feed-forward, where the record is keyed by site
(`LayerInputs.experts`)."""

MIXER_ROUTES = 'mixer'
"""The routing record's key for a layer's routed token mixer, and the root of a composed mixer's sites'
paths (`mixer/<branch>`, `dew.nn.protocols.RoutesBySite`), where the record is keyed by site."""


@struct.dataclass
class LayerInputs:
    """Inputs each decoder layer reads for itself, as `[B, S, layers, ...]` leaves.

    The stack slices every leaf on axis 2 the same way. So each layer gets its
    own `[B, S, ...]` slice whether the stack runs as a scan, reads its weights
    from a bank one layer at a time, or runs as a pipeline stage. `embeddings`
    is Gemma 3n/4's per-layer input signal. `experts` and `routed` are a
    routing replay's `[..., top_k]` expert ids and coverage
    (`dew.nn.protocols.Routes`), with `routed` broadcast over the layer axis:
    one record for a layer's one routed site, or, for layers that route at
    several, one a routed site keyed by its path: `FEEDFORWARD_ROUTES`,
    `MIXER_ROUTES`, and a composed mixer's sites below it
    (`mixer/<branch>`, nested by `/`). Each layer reads the paths of its own
    sites; a stack whose layers route at different sites holds every path.
    A looped stack's record holds an entry each time a layer runs, its later
    passes' blocks after the stack's own layers
    (`dew.nn.backbones.looping.routed_layers`), each pass reading its own
    (`passed`). `depth` is each layer's index in the stack, for a mixer that
    computes by it (`MixerBase.reads_depth`, MiniMax's lightning rates).
    """

    embeddings: jax.Array | None = None
    experts: jax.Array | Mapping[str, jax.Array] | None = None
    routed: jax.Array | None = None
    depth: jax.Array | None = None
    origin: int = struct.field(pytree_node=False, default=0)
    """The stack's layer its layer axis starts at: 0, or a later pass's block's first (`passed`)."""

    def span(self, first: int, count: int) -> LayerInputs:
        """Return the stack's layers `first` through `first + count - 1`, keeping the layer axis."""
        start = first - self.origin
        spanned = jax.tree.map(lambda leaf: leaf[:, :, start:start + count], self)
        return dataclasses.replace(spanned, origin=first)

    def layer(self, index) -> LayerInputs:
        """Return one layer's slice without the layer axis; `index` may be traced."""
        return jax.tree.map(
            lambda leaf: jax.lax.dynamic_index_in_dim(leaf, index, 2, keepdims=False), self)

    def passed(self, first: int, count: int, offset) -> LayerInputs:
        """A looped stack's later pass's inputs over its block, the stack's layers `first` through
        `first + count - 1` (`span`'s window): the routing record's the entries the pass keeps its own at,
        `offset` on (static or traced, `dew.nn.backbones.looping.pass_offset`), every other leaf the
        block's own, one a layer whichever pass."""
        spanned = self.span(first, count)
        own = jax.tree.map(lambda record: jax.lax.dynamic_slice_in_dim(record, offset, count, axis=2),
                           self.experts)
        return dataclasses.replace(spanned, experts=own)


def generation_signature(inputs: InputTree, controls: tuple) -> str:
    """Digest execution shapes and stable host controls without reading payloads.

    Algorithms agree this fixed-width signature after local validation and
    before distributed execution. The controls are one tuple, and each entry
    must have a deterministic repr, such as a frozen configuration value, a
    scalar, or a tuple or dictionary of them. Tensor contents are excluded:
    this is not a prefix-cache identity.
    """
    schema = (str(jax.tree.structure(inputs)),
              [(leaf.shape, str(leaf.dtype)) for leaf in jax.tree.leaves(inputs)], controls)
    return hashlib.sha256(repr(schema).encode()).hexdigest()


def _last_real(value: jax.Array, valid: jax.Array) -> jax.Array:
    """Each row's value at its last real slot, or at slot 0 in a row with none."""
    last = jnp.max(jnp.where(valid, jnp.arange(valid.shape[1])[None, :], 0), axis=1)
    return value[jnp.arange(value.shape[0]), last]


def _response_validity(value: jax.Array, valid: jax.Array, width: int) -> jax.Array:
    """Real in each row with a real prompt token."""
    return jnp.broadcast_to(valid.any(axis=1)[:, None], (valid.shape[0], width))


def _response_positions(value: jax.Array, valid: jax.Array, width: int) -> jax.Array:
    """On from the last real token's position, which a document reset may have lowered."""
    return _last_real(value, valid)[:, None] + jnp.arange(1, width + 1, dtype=value.dtype)[None]


def _response_coordinates(value: jax.Array, valid: jax.Array, width: int) -> jax.Array:
    """One past the largest real coordinate, on every axis: text moves along
    all of them together (Qwen's M-RoPE)."""
    keep = valid.reshape(valid.shape + (1,) * (value.ndim - 2))
    last = jnp.max(jnp.where(keep, value, -1), axis=tuple(range(1, value.ndim)))
    coordinates = last[:, None] + jnp.arange(1, width + 1, dtype=value.dtype)[None]
    return jnp.broadcast_to(coordinates.reshape((value.shape[0], width) + (1,) * (value.ndim - 2)),
                            (value.shape[0], width, *value.shape[2:]))


def _response_document(value: jax.Array, valid: jax.Array, width: int) -> jax.Array:
    """The last real token's document."""
    return jnp.broadcast_to(_last_real(value, valid)[:, None], (value.shape[0], width))


def _response_text(value: jax.Array, valid: jax.Array, width: int) -> jax.Array:
    """Text: no media feature, no image or block group (-1)."""
    return jnp.full((value.shape[0], width, *value.shape[2:]), -1, value.dtype)


def _continued_layout(value: Coordinates, valid: jax.Array, width: int,
                      rules: Mapping[str, FieldExtension]) -> Coordinates:
    """A request's `Coordinates` continued over its response's `width` slots: each field by the rule
    its flat field continues by (`rules`, `LAID_FIELDS`), no document starting in the response, and
    its real tokens no longer all first, since the response follows the prompt's padding. A prompt
    padded as document 0 holds that padding invalid first, its starts counted over its real tokens
    alone (`document_starts`), so the padding neither starts nor feeds the document the response
    continues, as a prompt whose validity marks it does."""
    if value.segments is not None:
        real = (jnp.ones(value.segments.shape, bool) if value.valid is None else value.valid) & (
            value.segments != 0)
        value = replace(value, valid=real, starts=document_starts(value.segments, real))

    def continued(name: str):
        field = getattr(value, name)
        return None if field is None else jnp.concatenate(
            [field, rules[LAID_FIELDS[name]](field, valid, width).astype(field.dtype)], axis=1)

    starts = None if value.starts is None else jnp.concatenate(
        [value.starts, jnp.zeros((len(value.starts), width), value.starts.dtype)], axis=1)
    # No document starts in the response: its firsts built again over the longer rows (`document_firsts`).
    firsts = None if starts is None else document_firsts(starts, value.max_segments + 1)
    return replace(value, **{name: continued(name) for name in LAID_FIELDS}, starts=starts, firsts=firsts,
                   right_padded=False)


RESPONSE_FIELDS: Mapping[str, FieldExtension] = {
    VALIDITY_FIELD: _response_validity,
    POSITIONS_FIELD: _response_positions,
    "rotary_positions": _response_coordinates,
    SEGMENTS_FIELD: _response_document,
    "image_indices": _response_text,
    "audio_indices": _response_text,
    "image_groups": _response_text,
    "block_groups": _response_text,
}
"""How each token field Dew's processors write continues into a response."""


def unruled_fields(fields: Mapping[str, object],
                   rules: Mapping[str, FieldExtension] | None = None) -> list[str]:
    """The token fields with no rule for a response's slots, by name: neither in `RESPONSE_FIELDS` nor
    in `rules`. A request's `Coordinates` continue by their own fields' rules (`_continued_layout`).
    What every extension of a request (`ModelInputs.extended`, masked generation) admits."""
    return sorted(set(fields) - set(RESPONSE_FIELDS) - set(rules or ()) - {COORDINATES_FIELD})


def next_position(fields: Mapping[str, jax.Array | Coordinates], valid: jax.Array) -> jax.Array | None:
    """Each row's logical position after its last real token `[B]`, its
    response's first by `RESPONSE_FIELDS`: one past the largest coordinate a
    real token holds on any axis of its `rotary_positions`, else one past its
    last real token's position (`token_positions`), which a document reset may
    have lowered below an earlier one. None where the request gives neither,
    and a cache's cursor counts each row on. `valid` is its real slots (`real_slots`)."""
    rotary = flat_field(fields, "rotary_positions")
    if rotary is not None:
        return _response_coordinates(jnp.asarray(rotary), valid, 1).reshape(rotary.shape[0], -1)[:, 0]
    positions = token_positions(fields)
    return None if positions is None else _response_positions(positions, valid, 1)[:, 0]


def validity_sites(tree: InputTree) -> list[ModelInputs]:
    """The tree's `ModelInputs` nodes, in flatten order.

    A node is a site whether or not it carries validity, so every process
    finds the same sites in the same order and a per-site vector has the same
    length everywhere.
    """
    leaves = jax.tree.leaves(tree, is_leaf=lambda node: isinstance(node, ModelInputs))
    return [leaf for leaf in leaves if isinstance(leaf, ModelInputs)]


def assembly_signature(tree: InputTree, controls: tuple = ()) -> str:
    """`generation_signature` of the tree with validity left out.

    Whether a process's own rows needed padding is rank-local, so this digest,
    which still carries every other field, shape, dtype and control, is the
    fixed-width first thing a pool agrees on.
    """
    agnostic = jax.tree.map(lambda node: (replace(node, token_fields=with_validity(node.token_fields, None))
                                          if isinstance(node, ModelInputs) else node),
                            tree, is_leaf=lambda node: isinstance(node, ModelInputs))
    return generation_signature(agnostic, controls)


def filled_validity[TreeT](tree: TreeT, wanted: bool | Sequence[bool] = True) -> TreeT:
    """All-true validity at the sites that want it and do not carry it, each wanted site's layout one
    `Coordinates` (`with_validity`) whether it carried coordinates or flat fields, so every process
    hands the same tree.

    `wanted` is one flag per site of `validity_sites`, or one flag for all of
    them. Nothing is read from a resident array and no site's validity is
    changed, so this is a schema operation and not a mask.
    """
    sites = itertools.count()

    def fill(node):
        if not isinstance(node, ModelInputs):
            return node
        index = next(sites)
        needed = wanted if isinstance(wanted, bool) else bool(wanted[index])
        if not needed:
            return node
        valid = token_validity(node.token_fields)
        if valid is None:
            shape = np.shape(node.tokens)
            valid = np.ones(shape, bool) if isinstance(node.tokens, np.ndarray) else jnp.ones(shape, bool)
        return replace(node, token_fields=with_validity(node.token_fields, valid))

    return jax.tree.map(fill, tree, is_leaf=lambda node: isinstance(node, ModelInputs))


def agreed_validity[TreeT: InputTree](tree: TreeT, processes: int, *, controls: tuple = (),
                                      phase: str = "input") -> TreeT:
    """One validity schema for the whole pool, agreed before arrays are built.

    A host that padded nothing carries no validity, which keeps attention on its
    fused kernel, so processes may differ. The same round carries the validity-agnostic
    signature and which sites have validity. Every participant fills each site any one has.
    """
    if processes <= 1:
        return tree
    schema = assembly_signature(tree, controls)
    present = [token_validity(site.token_fields) is not None for site in validity_sites(tree)]
    every = from_every_process((schema, present))
    if any(other != schema for other, _ in every):
        raise ValueError(f"{phase} schemas, shapes and controls must agree across processes")
    sites = zip(*(held for _, held in every), strict=True)
    return filled_validity(tree, [any(site) for site in sites])


def local_ids(inputs: ModelInputs) -> ModelInputs:
    """This process's rows of `inputs`' token ids and the media index fields beside them
    (`MEDIA_INDEX_FIELDS`), on the host (`local_rows`): what a check of its ids against a table reads
    (`dew.inputs.spec.Field.bounded`), none of its media payloads or other fields fetched."""
    fields = {name: local_rows(held) for name in MEDIA_INDEX_FIELDS
              if isinstance(held := inputs.token_fields.get(name), jax.Array | np.ndarray)}
    return ModelInputs(*jax.tree.map(np.asarray, (local_rows(inputs.tokens), fields)))


@overload
def local_rows(leaf: jax.typing.ArrayLike, *, host: Literal[True] = True) -> np.ndarray: ...


@overload
def local_rows(leaf: jax.typing.ArrayLike, *, host: bool) -> jax.Array | np.ndarray: ...


@runtime_checkable
class _ShardedArray(Protocol):
    """Multi-process sharded array exposing global shape and process-local addressable shards."""

    @property
    def shape(self) -> tuple[int, ...]: ...

    @property
    def ndim(self) -> int: ...

    @property
    def is_fully_addressable(self) -> bool: ...

    @property
    def addressable_shards(self) -> Sequence[jax.Shard]: ...

    @property
    def sharding(self) -> jax.sharding.Sharding: ...


def _is_partial_array(value) -> bool:
    """Whether `value` is a multi-process sharded array that is not fully addressable locally."""
    return isinstance(value, jax.Array) and not value.is_fully_addressable


def _dedup_shards(leaf: _ShardedArray) -> dict[tuple[int, ...], tuple[tuple[slice, ...], jax.Shard]]:
    """Deduplicate process-local shards by global slice origin before transferring any shard to host."""
    pieces: dict[tuple[int, ...], tuple[tuple[slice, ...], jax.Shard]] = {}
    for shard in leaf.addressable_shards:
        key = tuple(part.start or 0 for part in shard.index)
        pieces.setdefault(key, (shard.index, shard))
    return pieces


def local_rows(leaf: jax.typing.ArrayLike, *, host: bool = True) -> jax.Array | np.ndarray:
    """This process's rows in global order, optionally kept on device.

    With ``host=False``, fully addressable JAX arrays retain their placement.
    Partial global arrays still gather deduplicated local shards on the host,
    reassembling a sequence-split second dimension without allocating index arrays.
    """
    if isinstance(leaf, jax.Array) and leaf.is_fully_addressable and not host:
        return leaf
    if not isinstance(leaf, jax.Array) or leaf.is_fully_addressable:
        return np.asarray(jax.device_get(leaf))
    if leaf.ndim == 0:
        return np.asarray(jax.device_get(leaf.addressable_shards[0].data))
    pieces = _dedup_shards(leaf)
    row_starts = sorted({key[0] for key in pieces})
    blocks = []
    for start in row_starts:
        columns = sorted(key for key in pieces if key[0] == start)
        row_parts = [np.asarray(jax.device_get(pieces[key][1].data)) for key in columns]
        blocks.append(np.concatenate(row_parts, axis=1) if len(row_parts) > 1 else row_parts[0])
    return np.concatenate(blocks, axis=0)


def _slice_bounds(slices: tuple[slice, ...], shape: tuple[int, ...], axes: int
                  ) -> tuple[tuple[int, int], ...]:
    return tuple((slices[ax].indices(shape[ax])[0], slices[ax].indices(shape[ax])[1]) for ax in range(axes))


def _common_sharding(anchor: jax.Array, companion: jax.Array) -> jax.sharding.NamedSharding | None:
    """Sharding placing `companion` on `anchor`'s ownership along matching leading axes."""
    if not (isinstance(anchor.sharding, jax.sharding.NamedSharding)
            and isinstance(companion.sharding, jax.sharding.NamedSharding)):
        return None
    spec = anchor.sharding.spec
    matched = [spec[0] if len(spec) > 0 and companion.ndim >= 1 and companion.shape[0] == anchor.shape[0]
               else None]
    if companion.ndim >= 2:
        matched.append(
            spec[1] if len(spec) > 1 and anchor.ndim >= 2 and companion.shape[1] == anchor.shape[1]
            else None)
    matched.extend([None] * (companion.ndim - len(matched)))
    return jax.sharding.NamedSharding(anchor.sharding.mesh, jax.sharding.PartitionSpec(*matched))


def _matched_axes(ref_shape: tuple[int, ...], leaf_shape: tuple[int, ...]) -> int:
    if len(leaf_shape) >= 2 and len(ref_shape) >= 2 and leaf_shape[1] == ref_shape[1]:
        return 2
    if len(leaf_shape) >= 1 and len(ref_shape) >= 1 and leaf_shape[0] == ref_shape[0]:
        return 1
    return 0


def _owned_boxes(leaf: _ShardedArray, axes: int) -> dict[int, list[tuple[tuple[int, int], ...]]]:
    """Every process's shards of `leaf` as global boxes over its leading `axes`, read off its sharding's
    device-to-slice map, which every process of the pool reads alike, its own shards and the others'."""
    boxes: dict[int, list[tuple[tuple[int, int], ...]]] = {}
    for device, index in leaf.sharding.devices_indices_map(leaf.shape).items():
        boxes.setdefault(device.process_index, []).append(_slice_bounds(index, leaf.shape, axes))
    return boxes


def _owned_alike(anchor: _ShardedArray, companion: _ShardedArray, axes: int) -> bool:
    """Whether every process's shards of `companion` cover each global box its shards of `anchor` hold over
    their leading `axes`: one answer for the whole pool, so its processes reshard the companion together or
    none does (`aligned_local_chunks`)."""
    held = _owned_boxes(companion, axes)
    return all(_boxes_cover(box, held.get(process, []))
               for process, boxes in _owned_boxes(anchor, axes).items() for box in boxes)


def _overlap(target: tuple[tuple[int, int], ...], box: tuple[tuple[int, int], ...]
             ) -> tuple[tuple[slice, ...], tuple[slice, ...]] | None:
    """Where two global boxes meet, as slices of `target` and of `box`; None where they do not."""
    met = [(max(t0, b0), min(t1, b1)) for (t0, t1), (b0, b1) in zip(target, box, strict=True)]
    if any(lo >= hi for lo, hi in met):
        return None
    within = [tuple(slice(lo - start, hi - start) for (lo, hi), (start, _) in zip(met, own, strict=True))
              for own in (target, box)]
    return within[0], within[1]


def _boxes_cover(target: tuple[tuple[int, int], ...],
                 shard_bounds: Sequence[tuple[tuple[int, int], ...]]) -> bool:
    """Whether `shard_bounds` completely cover `target` (exact per-box coverage without flattening)."""
    shape = tuple(stop - start for start, stop in target)
    if any(dim <= 0 for dim in shape):
        return True
    covered = np.zeros(shape, dtype=np.bool_)
    for box in shard_bounds:
        if (met := _overlap(target, box)) is not None:
            covered[met[0]] = True
    return bool(covered.all())


def _extract_box(target: tuple[tuple[int, int], ...], leaf_shape: tuple[int, ...],
                 shard_entries: Sequence[tuple[tuple[tuple[int, int], ...], np.ndarray]]) -> np.ndarray:
    """Assemble exact global box `target` from covered deduplicated host shards."""
    shape = tuple(stop - start for start, stop in target)
    dtype = shard_entries[0][1].dtype
    out = np.empty((*shape, *leaf_shape[len(target):]), dtype=dtype)
    for box, shard_values in shard_entries:
        if (met := _overlap(target, box)) is not None:
            out[met[0]] = shard_values[met[1]]
    return out


def aligned_local_chunks(
    arrays: Mapping[str, object],
) -> list[tuple[tuple[slice, ...], dict[str, np.ndarray]]]:
    """Per-shard aligned `(global_slices, {name: host_chunk})` views across `arrays`: preserves exact
    per-shard `(row, col)` coordinates for non-rectangular/diagonal 2D shardings and places complementary
    partial shardings onto a common ownership plan before host reads so no entry is mismatched or skipped
    (rows 19088, 19089, 19191)."""
    partials: list[tuple[str, _ShardedArray]] = [
        (k, v) for k, v in arrays.items() if _is_partial_array(v) and isinstance(v, _ShardedArray)
    ]
    if not partials:
        hosted = {k: np.asarray(jax.device_get(v)) if isinstance(v, jax.Array) else np.asarray(v)
                  for k, v in arrays.items()}
        first = next(iter(hosted.values()))
        return [(tuple(slice(0, dim) for dim in first.shape), hosted)]
    anchor_key, anchor = max(partials, key=lambda pair: pair[1].ndim)
    ref_shape = anchor.shape
    if anchor.ndim == 0:
        return [((), {k: local_rows(v) if isinstance(v, jax.Array) else np.asarray(v)
                      for k, v in arrays.items()})]
    anchor_dedup = sorted(_dedup_shards(anchor).items())
    anchor_axes = min(2, anchor.ndim)
    anchor_bounds = [_slice_bounds(sl, ref_shape, anchor_axes) for _, (sl, _) in anchor_dedup]
    partial_shards: dict[str, tuple[int, tuple[int, ...],
                                    list[tuple[tuple[tuple[int, int], ...], np.ndarray]]]] = {}
    host_full: dict[str, np.ndarray] = {}
    for k, v in arrays.items():
        if k == anchor_key:
            continue
        if _is_partial_array(v):
            assert isinstance(v, _ShardedArray)
            axes = _matched_axes(ref_shape, v.shape)
            # Decided off the pool's whole device-to-slice maps, never this process's shards alone: a process
            # whose shards line up while another's do not would skip the reshard its peers enter.
            if axes and not _owned_alike(anchor, v, axes):
                common = (_common_sharding(anchor, v) if isinstance(anchor, jax.Array)
                          and isinstance(v, jax.Array) and not _cache.in_executable_only() else None)
                if common is None:
                    raise ValueError(
                        "partially sharded companion does not cover the anchor shard's global slice")
                v = jax.device_put(v, common)
            v_dedup = sorted(_dedup_shards(v).items())
            v_bounds = [_slice_bounds(sl, v.shape, axes) for _, (sl, _) in v_dedup]
            partial_shards[k] = (
                axes, v.shape,
                [(b, np.asarray(jax.device_get(sh.data)))
                 for b, (_, (_, sh)) in zip(v_bounds, v_dedup, strict=True)],
            )
        else:
            host_full[k] = np.asarray(jax.device_get(v)) if isinstance(v, jax.Array) else np.asarray(v)
    chunks: list[tuple[tuple[slice, ...], dict[str, np.ndarray]]] = []
    for (_, (anchor_sl, anchor_sh)), ab in zip(anchor_dedup, anchor_bounds, strict=True):
        chunk: dict[str, np.ndarray] = {anchor_key: np.asarray(jax.device_get(anchor_sh.data))}
        for k in arrays:
            if k == anchor_key:
                continue
            if k in partial_shards:
                axes, v_shape, entries = partial_shards[k]
                chunk[k] = _extract_box(ab[:axes], v_shape, entries) if axes else entries[0][1]
            else:
                host_values = host_full[k]
                axes = _matched_axes(ref_shape, host_values.shape)
                sl = tuple(slice(lo, hi) for lo, hi in ab[:axes])
                chunk[k] = host_values[sl] if axes else host_values
        chunks.append((anchor_sl, chunk))
    return chunks


def host_rows(leaf: jax.typing.ArrayLike, rows: int | None) -> np.ndarray:
    """This process's first `rows` real rows of a result leaf, as a host array (`local_rows`): the
    result without the rows its batch was padded with to fill the devices. None keeps every row."""
    return local_rows(leaf)[:rows]


@overload
def request_key(key: jax.ShapeDtypeStruct) -> jax.ShapeDtypeStruct: ...


@overload
def request_key(key: int | jax.Array | None) -> jax.Array: ...


def request_key(key: int | jax.Array | jax.ShapeDtypeStruct | None) -> jax.Array | jax.ShapeDtypeStruct:
    """Normalize an integer seed or a single JAX key to one typed PRNG key. A seed's key under JAX's
    threefry implementation, the default, is its words as JAX derives them (`seeded_words`), wrapped
    on the host, so making it compiles no program: a run compiled ahead compiles none of its start on its
    devices (`dew.training.ahead`). A typed key's shape (a program compiled ahead of its key,
    `dew.nn.kernels.options.collecting`) is itself."""
    if key is None or isinstance(key, bool):
        raise ValueError("key must be an integer seed or a single JAX PRNG key")
    if isinstance(key, jax.ShapeDtypeStruct):
        if key.shape != () or not jnp.issubdtype(key.dtype, jax.dtypes.prng_key):
            raise ValueError("key must be a single JAX PRNG key")
        return key
    if isinstance(key, (int, np.integer)):
        if str(jax.config.jax_default_prng_impl) == "threefry2x32":
            return jax.random.wrap_key_data(jax.device_put(seeded_words(int(key))), impl="threefry2x32")
        return jax.random.key(int(key))
    typed = jax.random.wrap_key_data(jax.random.key_data(key), impl=jax.random.key_impl(key))
    if typed.shape != ():
        raise ValueError("key must be a single JAX PRNG key")
    return typed


def seeded_words(seed: int) -> np.ndarray:
    """The two words JAX's threefry key of `seed` holds (`jax.random.key`: `random_seed` and
    `threefry_seed` in jax/_src/prng.py): the seed read as a 64-bit integer (one past it refused, as JAX
    refuses it), then as JAX's integer, 64 bits with x64 on and 32 without, the configured seed offset
    added within it (`jax_random_seed_offset`), its high word shifted down logically (none of 32 bits)
    and its low word, each as an unsigned 32-bit word."""
    bits = 64 if jax.config.jax_enable_x64 else 32
    held = (int(np.int64(seed)) + int(jax.config.jax_random_seed_offset)) % (1 << bits)
    return np.asarray([(held >> 32) if bits == 64 else 0, held & 0xFFFFFFFF], np.uint32)


def seed_of(key: int | jax.Array) -> int | None:
    """`key` as an integer seed, None for a JAX PRNG key, refused as `request_key` refuses it, without
    making a key: a seed's key opens JAX's backend."""
    if isinstance(key, (int, np.integer)) and not isinstance(key, bool):
        return int(key)
    if not isinstance(key, jax.Array):
        raise ValueError("key must be an integer seed or a single JAX PRNG key")
    return None


def request_rows(keys: jax.Array) -> jax.Array:
    """Normalize a vector of JAX keys, one a row (`dew.sampling.solvers.RowKeys`), to typed keys."""
    typed = jax.random.wrap_key_data(jax.random.key_data(keys), impl=jax.random.key_impl(keys))
    if typed.ndim != 1:
        raise ValueError(f"row keys are a vector of JAX PRNG keys, got shape {typed.shape}")
    return typed


def key_seed(key: int | jax.Array | None) -> int | None:
    """The normalized key as an integer for an external sampler's wire seed.

    Threefry's key(n) stores [0, n], so summing the words preserves an
    integer seed at the external server. Split keys can collide in 32 bits.
    Native samplers keep the full key instead of this wire representation.
    """
    if key is None:
        return None
    words = np.asarray(jax.random.key_data(request_key(key))).reshape(-1)
    return sum(int(word) for word in words) % (1 << 32)


def continuation_keys(key: jax.Array, n: int) -> jax.Array:
    """``n`` keys on a new leading axis, the first one being ``key`` itself.

    Independent continuations of one request draw from these. Continuation
    zero keeps the request's own key, so a single continuation draws what an
    unrepeated request draws, and no fold depends on ``n``, so asking for more
    continuations leaves the ones already drawn alone. ``key`` is one key or a
    batch of them; a batch folds row by row.
    """
    fold = jax.random.fold_in if key.shape == () else jax.vmap(jax.random.fold_in, in_axes=(0, None))
    indices = jnp.arange(1, n, dtype=jnp.uint32)
    folded = jax.vmap(lambda index: fold(key, index))(indices)
    return jnp.concatenate((key[None], folded), axis=0)


def prompt_major(tree):
    """Mapped continuations as rows: ``[n, B, ...]`` leaves become ``[B * n, ...]``.

    Each prompt's continuations stay together and the prompts keep their
    request order, which is also the order a row plan pads and reads back.
    """
    return jax.tree.map(
        lambda leaf: jnp.swapaxes(leaf, 0, 1).reshape((-1, *leaf.shape[2:])), tree)


def default_placement() -> jax.sharding.Sharding:
    """Where a `jnp` array is created: `jax.default_device`'s device, or this process's first of the
    default backend's (`jax_default_device` may name a backend)."""
    default = jax.config.jax_default_device
    if default is None or isinstance(default, str):
        return jax.sharding.make_single_device_sharding(jax.local_devices(backend=default)[0])
    return jax.sharding.make_single_device_sharding(default)


def host_array(value) -> np.ndarray:
    """`value` as a host array of the dtype `jnp.asarray` holds it in, with no device array made of it."""
    array = np.asarray(value)
    return array.astype(jax.dtypes.canonicalize_dtype(array.dtype), copy=False)


def mesh_of(tree) -> jax.sharding.Mesh | None:
    """The mesh the tree's processes share, or its local mesh if every leaf is local.
    A process may hold some weights on a named mesh of its own beside a distributed table.
    Those weights do not make the task local, whichever comes first in the tree."""
    local = None
    for leaf in jax.tree.leaves(tree):
        # A tracer has no sharding to read; an abstract leaf may carry one.
        if isinstance(leaf, Tracer):
            continue
        sharding = leaf.sharding if isinstance(leaf, (jax.Array, jax.ShapeDtypeStruct)) else None
        if (isinstance(sharding, jax.sharding.NamedSharding) and isinstance(sharding.mesh, jax.sharding.Mesh)
                and not sharding.mesh.empty):
            if sharding.mesh.is_multi_process:
                return sharding.mesh
            if local is None:
                local = sharding.mesh
    return local


def request_axes(mesh: jax.sharding.Mesh) -> tuple[str, ...]:
    """The mesh axes a request's rows split over: every axis but sequence and
    stage, so each process places rows of its own requests on its own
    devices. A training batch's rows split over the data axes alone
    (`dew.mesh.batch_axes`): every process of a share reads the same
    rows there, where each process here brings its own."""
    return tuple(axis for axis in mesh.axis_names if axis not in (SEQUENCE_AXIS, STAGE_AXIS))


@dataclass(frozen=True)
class RowPlan:
    """Where one request's rows sit while a task runs.

    Without a mesh every array stays on the default device. On a mesh, rows
    split over its request axes (`request_axes`). Each process contributes ``count`` rows, its
    ``rows`` real ones followed by repeats that pad them to a multiple of its
    devices on those axes, so every device holds the same shape and every
    collective lines up. Results keep that sharding, and ``host`` reads a
    process's real rows back.
    """

    mesh: jax.sharding.Mesh | None
    rows: int
    count: int
    process: int
    processes: int

    @classmethod
    def over(cls, mesh: jax.sharding.Mesh | None, rows: int) -> RowPlan:
        if mesh is None:
            return cls(None, rows, rows, 0, 1)
        ranks = spanned(mesh)
        processes, process = len(ranks), ranks.index(jax.process_index())
        batch_devices = math.prod(mesh.shape[axis] for axis in request_axes(mesh))
        if batch_devices % processes:
            raise ValueError("the batch axes of the mesh do not split evenly over the processes")
        local_devices = batch_devices // processes
        return cls(mesh, rows, -(-rows // local_devices) * local_devices, process, processes)

    @property
    def sharding(self) -> jax.sharding.NamedSharding | None:
        if self.mesh is None:
            return None
        return jax.sharding.NamedSharding(self.mesh, jax.sharding.PartitionSpec(request_axes(self.mesh)))

    @property
    def global_rows(self) -> int:
        """The number of rows of a placed array, over all processes."""
        return self.count * self.processes

    @property
    def padding(self) -> np.ndarray:
        """A mask over the ``count`` placed rows, True for the repeats and False for real rows
        (`padded_rows`)."""
        return padded_rows(self.rows, self.count)[1]

    def pad(self, tree):
        """Repeat rows up to ``count``, cycling through the real ones (`padded_rows`); device arrays
        stay on device, and a shape (`jax.ShapeDtypeStruct`, a program compiled ahead of its rows) is its
        padded shape."""
        if self.count == self.rows:
            return tree
        indices, _ = padded_rows(self.rows, self.count)

        def padded(leaf):
            if isinstance(leaf, jax.ShapeDtypeStruct):
                return leaf.update(shape=(self.count, *leaf.shape[1:]))
            return leaf[indices] if isinstance(leaf, jax.Array) else np.asarray(leaf)[indices]
        return jax.tree.map(padded, tree)

    def place(self, tree):
        """Place padded host or device rows, sharded by row on a mesh; a shape (`jax.ShapeDtypeStruct`, a
        program compiled ahead of its rows) as the shape its rows would be placed as, moving none.

        Without a mesh this is `jax.device_put`. Raises ValueError for a leaf
        without ``count`` rows on axis 0.
        """
        sharding = self.sharding
        if sharding is None:
            # Unplaced shapes stay as they are, as `jax.device_put` leaves arrays uncommitted.
            shapes = all(isinstance(leaf, jax.ShapeDtypeStruct) for leaf in jax.tree.leaves(tree))
            return tree if shapes else jax.device_put(tree)

        def put(leaf):
            rows = leaf if isinstance(leaf, jax.Array | jax.ShapeDtypeStruct) else np.asarray(leaf)
            if not rows.shape or rows.shape[0] != self.count:
                raise ValueError(f"a placed leaf needs {self.count} rows on axis zero, got {rows.shape}")
            if isinstance(rows, jax.ShapeDtypeStruct):
                return jax.ShapeDtypeStruct((self.global_rows, *rows.shape[1:]), rows.dtype,
                                            sharding=sharding, weak_type=rows.weak_type)
            return jax.make_array_from_process_local_data(sharding, rows)

        return jax.tree.map(put, tree)

    @overload
    def keys(self, key: jax.ShapeDtypeStruct) -> jax.ShapeDtypeStruct: ...

    @overload
    def keys(self, key: jax.Array) -> jax.Array: ...

    def keys(self, key: jax.Array | jax.ShapeDtypeStruct) -> jax.Array | jax.ShapeDtypeStruct:
        """Return one key per placed row, folded from `key` by global row index.

        A pool of processes therefore draws the same values as one process does
        for the same rows. On a mesh the rows fold on the mesh itself, each device
        its own rows from its process's key, so the fold runs under a mesh in
        context as every other program of the request does (row 13493).
        """
        sharding = self.sharding
        start = self.process * self.rows
        indices = np.arange(start, start + self.count, dtype=np.uint32)
        # A key's shape (a program compiled ahead of its key, `options.collecting`) folds as its shape: the
        # fold traced over its inputs' shapes, its program compiled and run on nothing.
        shaped = isinstance(key, jax.ShapeDtypeStruct)
        if sharding is None:
            def folded(root, rows):
                return jax.vmap(lambda row: jax.random.fold_in(root, row))(rows)
            if shaped:
                return jax.eval_shape(folded, key, jax.ShapeDtypeStruct(indices.shape, indices.dtype))
            return folded(key, jax.device_put(indices, key.sharding))
        # Each process's rows fold from its own root (processes may hold different seeds, which a request
        # does not agree on): each row shard's device holds its process's root's words, put there from the
        # root's own device with no computation outside the fold (none runs on one device under the mesh in
        # context) and no host read, and the fold repeats each shard's root over its rows.
        mesh = self.mesh
        assert mesh is not None
        shards = math.prod(mesh.shape[axis] for axis in request_axes(mesh))
        if shaped:
            return _folded_shape(key, shards, self.global_rows, mesh)
        words = jax.random.key_data(key.addressable_data(0))
        laid = (shards * words.shape[0], *words.shape[1:])
        roots = jax.make_array_from_single_device_arrays(laid, sharding, [
            jax.device_put(words, device) for device in sharding.addressable_devices_indices_map(laid)])
        placed = jax.make_array_from_process_local_data(sharding, indices)
        return _fold(sharding)(roots, placed, impl=jax.random.key_impl(key), mesh=mesh)

    @contextlib.contextmanager
    def running(self) -> Iterator[None]:
        """The block a request's device program runs in, its rows placed before it (`place`, `keys`): on
        the mesh they lie on, its projections' weights each whole on it (`dew.nn.sharding.FORWARD`), and its
        stack and sequences whole (`whole`), as a server's step runs; nothing off a mesh. A layer that maps
        its kernel over the mesh's shards (attention's `on_attention_shards`) finds the mesh. Rows are padded
        and placed outside it, each process's own, which a mesh in context would place over every process."""
        if self.mesh is None:
            yield
            return
        with jax.set_mesh(self.mesh), whole(), placing(FORWARD):
            yield

    def host(self, leaf) -> np.ndarray:
        """Return this process's real rows of a result leaf as a host array."""
        return host_rows(leaf, self.rows)


def _fold(sharding: jax.sharding.NamedSharding):
    """`RowPlan.keys`' fold of each row's key over a mesh (`_row_keys`), its results placed as the rows."""
    from dew.nn.kernels.options import program

    return program(_row_keys, static_argnames=("impl", "mesh"), out_shardings=sharding)


def _folded_shape(key: jax.ShapeDtypeStruct, shards: int, rows: int,
                  mesh: jax.sharding.Mesh) -> jax.ShapeDtypeStruct:
    """`RowPlan.keys`' fold over a typed key's shape (a program compiled ahead of its key,
    `options.collecting`): its program over its inputs' shapes, `shards` roots' words and `rows` indices
    placed over `mesh`'s row axes, the key's words and implementation as tracing its shape reads them."""
    sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(request_axes(mesh)))
    impls = []

    def words_of(traced: jax.Array) -> jax.Array:
        impls.append(jax.random.key_impl(traced))
        return jax.random.key_data(traced)

    words = jax.eval_shape(words_of, key)
    roots = jax.ShapeDtypeStruct((shards * words.shape[0], *words.shape[1:]), words.dtype, sharding=sharding)
    placed = jax.ShapeDtypeStruct((rows,), np.uint32, sharding=sharding)
    return _fold(sharding)(roots, placed, impl=impls[0], mesh=mesh)


def _row_keys(roots: jax.Array, rows: jax.Array, impl, mesh: jax.sharding.Mesh) -> jax.Array:
    """Each row's root key folded by its index in `rows` (`RowPlan.keys`): `roots` the key data of `impl`
    for each of the row shards in turn, stacked along its first axis. Each shard's device wraps its own
    root and folds its own rows (`jax.shard_map` over the rows' axes), so no reshape moves a sharded axis,
    Auto or Explicit, and the key data keeps its own shape."""
    spec = jax.sharding.PartitionSpec(request_axes(mesh))

    def folded(root, own):
        key = jax.random.wrap_key_data(root, impl=impl)
        return jax.random.key_data(jax.vmap(lambda row: jax.random.fold_in(key, row))(own))

    words = jax.shard_map(folded, mesh=mesh, in_specs=(spec, spec), out_specs=spec)(roots, rows)
    return jax.random.wrap_key_data(words, impl=impl)


@dataclass(frozen=True)
class Request:
    """One sampler request as this process holds it, ready to place.

    `inputs` are this process's rows as the sampler checked them, `plan`
    places them and `key` is the request's one PRNG key. When the weights sit
    on a mesh across processes the pool has agreed, before anything is
    placed, on the check's outcome, one validity schema and the signature of
    `inputs` with the sampler's controls, so every process enters the program
    with the same shapes; otherwise each process serves its own request.
    """

    inputs: ModelInputs
    plan: RowPlan
    key: jax.Array

    @classmethod
    def prepare[CheckedT](
            cls, inputs: ModelInputs | jax.typing.ArrayLike | Sequence[Sequence[int]],
            key: int | jax.Array | None, mesh: jax.sharding.Mesh | None,
            check: Callable[[ModelInputs, bool], tuple[ModelInputs, tuple, CheckedT]],
            *, phase: str) -> tuple[Request, CheckedT]:
        """The request, with whatever else `check` resolved.

        `check` takes the request as `ModelInputs` and whether a pool shares
        it, and returns the inputs the sampler runs, the controls a pool
        compares (each with a deterministic repr) and anything else it
        resolved. What it raises, a pool raises together, before any rank
        enters a collective.
        """
        ranks = spanned(mesh)

        def setup() -> tuple[jax.Array, tuple[ModelInputs, tuple, CheckedT]]:
            return request_key(key), check(ModelInputs.from_value(inputs), len(ranks) > 1)

        with within(ranks):
            random_key, (prepared, controls, checked) = agreed(f"{phase} setup", setup)
            if len(ranks) > 1:
                prepared = agreed_validity(prepared, len(ranks), controls=controls, phase=f"{phase} input")
                agreed_same(f"{phase} input shapes and controls",
                            lambda: generation_signature(prepared, controls))
        return cls(prepared, RowPlan.over(mesh, prepared.tokens.shape[0]), random_key), checked

    def padded(self) -> ModelInputs:
        """`inputs` filled out to the rows the devices take, the repeats
        marked invalid, so they hold no real token and finish at once."""
        plan, padded = self.plan, self.plan.pad(self.inputs)
        if plan.count == plan.rows:
            return padded
        valid = token_validity(padded.token_fields)
        xp = np if isinstance(padded.tokens, np.ndarray) else jnp
        valid = (xp.ones(padded.tokens.shape, bool) if valid is None else xp.asarray(valid, bool)
                 ) & ~plan.padding[:, None]
        return replace(padded, token_fields=with_validity(padded.token_fields, valid))


__all__ = ["CONTEXT", "CONTEXT_LENGTHS", "RESPONSE_FIELDS", "AttentionMetadata", "CrossContext",
           "DenoisingCondition", "FieldExtension", "LayerInputs", "ModelInputs", "ModelKwarg", "RowPlan"]


def routing_blocks(feedforward, metadata: AttentionMetadata | None, shape: tuple[int, ...]) -> dict:
    """The blocks a block-routed feed-forward (`dew.nn.moe.SparseMLP`'s `routing_block`) routes its
    tokens in, over a call of `shape[:2]`: its metadata's where they number blocks of its size,
    which the model numbers once for its layers, else numbered from the call's coordinates
    (`numbered_blocks`); nothing for another feed-forward."""
    from dew.nn.protocols import RoutesBlocks

    block = feedforward.routing_block if isinstance(feedforward, RoutesBlocks) else None
    if block is None:
        return {}
    if metadata is not None and metadata.blocks is not None and metadata.routing_block == block:
        return {"blocks": metadata.blocks}
    batch, length = shape[:2]
    return {"blocks": numbered_blocks(coordinates_of(metadata, batch, length), (batch, length), block)}
