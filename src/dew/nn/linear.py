"""Gated DeltaNet: the linear-attention mixer of the Qwen3.5 family.

The delta rule keeps an outer-product memory `S = sum_t k_t v_t^T` and
corrects it toward the value each new key predicts. A decay `g` shrinks the
memory before each write and a beta scales how far one write moves it.

The chunked form is transformers 5.16.1's (`modeling_qwen3_next.py:374-453`,
identical in qwen3_5 and qwen4_exp): per chunk of 64 tokens `(I+A)^-1 @
v_beta` resolves the delta rule's dependencies in matrix form and the memory
crosses chunks through `k_cumdecay @ S`, so the largest new tensor is
`[C, C]` per head per chunk. Decoding runs the recurrent form
(`modeling_qwen3_next.py:456-506`):

    S <- S * exp(g_t)
    delta <- (v_t - S k_t) * beta_t
    S <- S + k_t delta^T
    o_t <- S q_t

tests/test_linear_attention.py holds the two forms to the same numbers. The
short mixer is the reference's depthwise causal conv1d on the projected qkv
(`modeling_qwen3_next.py:325-365`): kernel 4, left zero padding, silu after,
the last `kernel - 1` columns kept as decode state (`update_conv_state`).
The conv runs over Dew's activation layout, time before channels, and so
does the history it caches, `[B, K-1, D]`.
`g = -exp(A_log) * softplus(a + dt_bias)` reads `A_log` and `dt_bias` per
value head.
"""

import dataclasses
import functools
import math
from collections.abc import Callable, Mapping, Sequence
from typing import ClassVar, NamedTuple, overload

import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn
from flax.typing import Dtype, PrecisionLike
from jax.ad_checkpoint import checkpoint_name
from jax.sharding import PartitionSpec as P

from dew._rime import rows_dispatch as _rime_rows
from dew.layout import Coordinates, Forks, document_ranks, prefix_sum, real_bounds, valid_order
from dew.mesh import SEQUENCE_AXIS, LayoutRefused, MeshAxes, inferred_like, mesh_axes
from dew.nn.dense import Dense, column_product, holds_group, watched_or_owned
from dew.nn.kernels import recurrence, short_conv
from dew.nn.kernels.decays import RESET_DECAY
from dew.nn.kv_cache import (
    AdmittedRows,
    Opened,
    admitted_rows,
    cache_variables,
    compute_dtype,
    decode_tokens,
    is_staged,
    kept,
    staged,
    stated,
)
from dew.nn.lanes import Lanes
from dew.nn.protocols import ProjectionGroup
from dew.nn.residuals import Residual, recurrence_output
from dew.nn.staged_steps import kept_steps

from . import norms
from .activations import silu
from .attention_masks import repeat_kv_heads
from .blocks import normal_kernel
from .flops import conv_flops, delta_flops, projection_flops
from .inputs import PLAIN_CALL, MixerCall, coordinates_of
from .joined import joined_dense, joins, projected_output, side_by_side
from .kernels import generation, recurrence_algebra
from .kernels.generation import INHERENT, Choice
from .kernels.recurrence import CHUNK_SIZE
from .kernels.row_maps import mesh_anchor
from .kernels.selection import Kernel, Op, Requirement, portable, select
from .norms import RmsRead, gated_rms_normalized
from .parameters import stored_param
from .precision import L2NORM_EPS, at_least_fp32, float32_dot_general
from .precision_values import asks_default_precision
from .scatter import gather_positions, token_placed
from .sharding import (
    HEADS,
    MLP_HIDDEN,
    RESIDUAL,
    LogicalAxes,
    constrain,
    explicit_placement,
    grouped_heads,
    launched_whole,
    manual_map,
    on_shards,
    placed_back,
    placed_on_mesh,
    reductions_dropped,
    resharded_as,
    rows_like,
    sequence_heads,
    sequence_shards,
    spec_partitions,
    split_axes,
    sums_taken,
    typed_mesh,
    whole_along,
    widened_whole,
    with_partitions,
)

Pieces = Sequence[tuple[int, int | None]]
"""`causal_conv1d`'s `parts`: each piece's width and the head its l2 norm runs over, or None."""


def _conv_normalized[T](tree: T) -> T:
    """Resolve `unreduced` sums and drop Explicit `reduced` metadata at shared convolution ingress before
    zero-padding, stream concatenation, and gathers (rows 18819, 19013)."""
    return reductions_dropped(sums_taken(tree))


@overload
def causal_conv1d(x, kernel, activation: bool = True, bias=None, *, valid=None, segments=None,
                  parts: None = None, dtype=None) -> jax.Array: ...


@overload
def causal_conv1d(x, kernel, activation: bool = True, bias=None, *, valid=None, segments=None,
                  parts: Pieces, dtype=None) -> tuple[jax.Array, ...]: ...


def causal_conv1d(x, kernel, activation: bool = True, bias=None, *, valid=None, segments=None,
                  parts: Pieces | None = None, dtype=None) -> jax.Array | tuple[jax.Array, ...]:
    """Depthwise causal conv over `[B, S, D]` with the taps `[D, 1, K]` as `DepthwiseConv1d` stores them,
    each channel's `K` read as a row inside the conv's own rule (`short_conv.tap_rows`), so a scanned
    layer's backward holds the stored taps, never a copy of them.

    The reference pads `K - 1` zeros to the left
    (`F.conv1d(padding=kernel_size - 1)`, modeling_qwen3_next.py:345-365) and
    applies silu; `bias` is the `[D]` per-channel bias (Mamba-2's
    `use_conv_bias`). The taps apply as K shifted products summed in fp32, not
    a grouped `conv_general_dilated`, whose filter gradient XLA's SPMD
    partitioner sums over every device, replicas included, doubling it under
    fsdp beside an unused tensor axis (jax 0.11.2,
    https://github.com/openxla/xla/issues/49382). Time-major, as the
    projections give it and the scans read it: the reference's channel-major
    `[B, D, S]` cost each mixer a transpose of its widest activation in and
    out, forward and backward.

    The sum, bias and silu run in at least fp32 and round once, to `dtype`
    (x's where None), so a mixer hands over its projection as it comes and
    asks for the width its scan runs in. `valid` `[B, S]` zeroes the outputs
    of padding slots. `segments` `[B, S]` numbers packed documents, and a tap
    reads a token only in its output token's: each document convolves as if
    zeros preceded it, as mamba_ssm's `causal_conv1d_fn(seq_idx=...)` does.
    `parts` `((width, head), ...)` returns the channels as
    those consecutive pieces, a piece with a `head` l2-normalised over each
    `head` channels (`l2norm`), the queries and keys of a delta rule: each
    piece is the array its scan reads, not a slice of one to copy out.

    The pieces are named `conv` for a remat policy to keep.

    On a GPU that runs Rime's kernels all of it is one kernel forward and
    one backward (`short_conv`), which save only `x`; elsewhere, and for a
    conv Rime's planner turns down (`short_conv.CONV`), `xla_conv1d`. On a mesh whose
    axes split only the rows of the conv's operands, as data and fsdp axes
    do, each shard convolves its own rows (`on_shards`), so the kernels
    take an fsdp run's convs too; a mesh splitting the time or channel axis
    leaves the conv to XLA's partitioner.
    """
    x = sums_taken(x)
    dtype = x.dtype if dtype is None else jnp.dtype(dtype)
    # Resolve and enter one operand mesh around both planning and mapping so committed Explicit
    # operands work identically without an ambient `jax.set_mesh` (avoiding unwrapped `manual_map` recursion).
    with typed_mesh(mesh_anchor(x, kernel, bias, valid, segments)):
        rows = _row_split(x, valid, segments)
        if rows is not None:
            out = _per_row_shard(x, kernel, activation, bias, valid, segments, parts, dtype, rows)
        else:
            x = reductions_dropped(x)
            pieces = ((x.shape[-1], None),) if parts is None else tuple(parts)
            case = short_conv.ConvCase(whole=launched_whole(x, kernel, bias, valid, segments),
                                       shape=x.shape, dtype=jnp.dtype(x.dtype),
                                       out=dtype, taps=kernel.shape[-1], taps_dtype=jnp.dtype(kernel.dtype),
                                       parts=pieces, bias=None if bias is None else jnp.dtype(bias.dtype),
                                       activation=activation, valid=valid is not None,
                                       documents=segments is not None)
            if select(short_conv.CONV, case).kernel == 'rime':
                out = short_conv.conv(
                    x, kernel, bias, None if valid is None else jnp.asarray(valid, jnp.int32),
                    None if segments is None else jnp.asarray(segments, jnp.int32),
                    pieces, activation=activation, eps=L2NORM_EPS, dtype=dtype)
                out = out[0] if parts is None else out
            else:
                out = portable(short_conv.CONV, functools.partial(
                    short_conv.xla_conv1d, valid=valid, segments=segments, parts=parts, dtype=dtype),
                    x, kernel, activation, bias)
    # The conv's output, which a remat policy may keep (`dew.nn.residuals.RESIDUALS`).
    return jax.tree.map(lambda piece: checkpoint_name(piece, Residual.CONV), out)


def _row_split(x, valid=None, segments=None) -> MeshAxes | None:
    """The mesh axes that split the rows of a conv's `[B, S, D]` operand (inheriting compatible Explicit
    batch splits from tokenwise `valid`/`segments` peers via `row_maps.shard_spec`) when `x` itself has no
    non-row split (preserving sequence halo) and no unreduced partial sum enters the nonlinear conv."""
    from dew.nn.kernels.row_maps import shard_spec

    automatic = set(split_axes(x, valid, segments))
    if not automatic:
        return None
    placed = explicit_placement(jax.typeof(x))
    if placed is not None and placed.spec.unreduced:
        return None
    x_res = spec_partitions(placed_on_mesh(x, RESIDUAL), x.ndim)
    x_hid = spec_partitions(placed_on_mesh(x, MLP_HIDDEN), x.ndim)
    if any(entry is not None for spec in (x_res, x_hid) for entry in spec[1:]):
        return None
    peers = tuple((op, 0) for op in (valid, segments) if op is not None)
    spec = shard_spec(RESIDUAL, x, valid, segments, peers=peers)
    if spec is None:
        return None
    rows = spec_partitions(spec, x.ndim)[0]
    return rows if rows is not None and set(mesh_axes(rows)) <= automatic else None


def _per_row_shard(x, kernel, activation, bias, valid, segments, parts, dtype, rows: MeshAxes):
    """`causal_conv1d` with each shard of `rows` convolving its own rows (`manual_map`): preserves `x`'s
    `reduced` metadata on `row` and keeps `valid`/`segments` free of reduction metadata. Its taps and bias
    whole on every shard, widened (`sharding.widened_whole`): their gradients' partials add over the shards
    in fp32 and round once to their own dtype."""
    placed = explicit_placement(jax.typeof(x))
    row = P(rows, None, None) if placed is None else with_partitions(placed.spec, (rows, None, None))
    pieces = 1 if parts is None else len(tuple(parts))

    def local(x, kernel, bias, valid, segments):
        return causal_conv1d(x, kernel, activation, bias, valid=valid, segments=segments, parts=parts,
                             dtype=dtype)

    mask_spec = P(rows, None)
    in_specs = (row, P(), None if bias is None else P(),
                None if valid is None else mask_spec, None if segments is None else mask_spec)
    return manual_map(local, in_specs, row if parts is None else (row,) * pieces)(
        x, widened_whole(kernel), widened_whole(bias), valid, segments)


def _stream_order(valid):
    """Each slot's index among its row's real tokens (`cumsum(valid) - 1`)
    and, per compact column, the physical slot it holds. A column past the
    row's real tokens holds `length`, past the row, so it gathers a zero
    (`_masked_conv1d`'s fill) and its cotangent's scatter drops, never landing
    on a real slot; every real token writes its own column, so no two writers
    meet."""
    length = valid.shape[1]
    order, counts = valid_order(valid)
    rank = prefix_sum(jnp.asarray(valid, bool), dtype=jnp.int32) - 1
    return rank, jnp.where(jnp.arange(length)[None, :] < counts[:, None], order, length).astype(jnp.int32)


def entered_conv1d(x, kernel, valid, documents, held, entered, *, bias=None, parts=None, dtype=None,
                   activation: bool = True):
    """`causal_conv1d` of packed documents of which each convolves after a history of its own: a tap that
    reaches before its document's first real token reads `held` `[B, D, K - 1, C]` at the document the
    document enters (`entered` `[B, D]`, one-based slots of `held`, 0 for none,
    which reads the zeros `causal_conv1d` reads), where
    `documents` `[B, S]` numbers each token's document from 1 (0 on padding) and `valid` marks the real
    tokens, each document's a run of them: a call over forks, each document convolving after its chain's
    last `K - 1` tokens (`forked_conv`). XLA's arithmetic, `xla_conv1d`'s."""
    x, held = _conv_normalized((x, held))

    def run(x_in, valid_in, docs_in):
        out_dtype = x_in.dtype if dtype is None else jnp.dtype(dtype)
        _, length, _ = x_in.shape
        taps_count = kernel.shape[-1]
        wide = jnp.promote_types(at_least_fp32(x_in.dtype), out_dtype)
        padded = jnp.pad(x_in, ((0, 0), (taps_count - 1, 0), (0, 0))).astype(wide)
        real = jnp.asarray(valid_in, bool)
        docs = jnp.asarray(docs_in, jnp.int32)
        # Each real token's count of earlier real tokens in its document, and the history slot it enters.
        begins = real & (jnp.pad(docs, ((0, 0), (1, 0)), constant_values=-1)[:, :-1] != docs)
        rank = document_ranks(real, begins)
        slot = jnp.take_along_axis(jnp.asarray(entered, jnp.int32), jnp.maximum(docs - 1, 0), axis=1) - 1
        slot = jnp.where(docs > 0, slot, -1)
        history = jnp.asarray(held).astype(wide)

        def read(tap):
            """The token `K - 1 - tap` before each, of its own document, else of the history it enters: each
            row's read of its own history, a gather batched over the rows (`vmap`), so a mesh that splits the
            rows reads each device's where they lie (row 19664: an explicit row index gathered every row's
            histories to every device, and reduced and permuted them over a data and fsdp mesh)."""
            inside = padded[:, tap:tap + length]
            if tap == taps_count - 1:
                return inside
            behind = jax.vmap(lambda own, at, past: own[at, past])(
                history, jnp.maximum(slot, 0), jnp.clip(tap + rank, 0, taps_count - 2))
            behind = jnp.where((slot >= 0)[..., None], behind, 0)
            return jnp.where((rank >= taps_count - 1 - tap)[..., None], inside, behind)

        taps = short_conv.tap_rows(kernel).astype(wide)
        spread_bias = None if bias is None else short_conv.conv_bias(bias.astype(wide), x_in.shape[:2])
        windows = short_conv.preactivation([read(tap) for tap in range(taps_count)],
                                           short_conv.spread_taps(taps, x_in.shape[:2]), spread_bias)
        if activation:
            windows = silu(windows)
        windows = jnp.where(real[:, :, None], windows, 0)
        return short_conv.conv_pieces(windows, parts, out_dtype)

    return short_conv.with_whole_sequence(x, (valid, documents), run)


def document_tails(x, valid, documents, width: int, count: int):
    """Each document's last `width` real tokens `[B, count, width, C]`, zeros in front where it holds
    fewer and for a document the row holds none of, `documents` `[B, S]` numbering each token's document
    from 1 (0 on padding) and `valid` marking the real ones: the history a document that continues it
    convolves after (`entered_conv1d`)."""
    batch, length, _ = x.shape
    real = jnp.asarray(valid, bool) & (documents > 0)
    rows = jnp.arange(batch)[:, None]
    _, ends = real_bounds(documents, real, count)
    places = ends[:, :, None] - width + 1 + jnp.arange(width)[None, None, :]
    inside = jnp.clip(places, 0, length - 1)
    owner = documents[rows[:, :, None], inside]
    kept = (places >= 0) & (owner == jnp.arange(1, count + 1)[None, :, None]) & real[rows[:, :, None], inside]
    return jnp.where(kept[..., None], x[rows[:, :, None], inside], 0)


def real_tail(x, valid, segments, width: int):
    """The last `width` real tokens of each row of `x` `[B, S, D]` (`valid` `[B, S]`), zeros in front
    where the row holds fewer, with their documents (`segments` `[B, S]`, -1 in front; all 0 where
    None) and the row's real count `[B]`: what a later slice of the row's sequence reads as the history
    behind its first real token (`held_conv1d`'s `held`)."""
    length = x.shape[1]
    order, count = valid_order(jnp.asarray(valid, bool))
    # Each tail column's place among the row's real tokens, negative in front of the first, and the
    # slot it reads: the real token's own, or the appended zero (document -1) in front.
    places = count[:, None] - width + jnp.arange(width)[None, :]
    slots = jnp.where(places >= 0, jnp.take_along_axis(order, jnp.maximum(places, 0), axis=1), length)
    padded = jnp.pad(x, ((0, 0), (0, 1), (0, 0)))
    tail = jnp.take_along_axis(padded, slots[:, :, None], axis=1, mode='promise_in_bounds')
    owners = (jnp.zeros(valid.shape, jnp.int32) if segments is None else jnp.asarray(segments, jnp.int32))
    documents = jnp.take_along_axis(jnp.pad(owners, ((0, 0), (0, 1)), constant_values=-1), slots, axis=1)
    return tail, documents, count


def held_conv1d(x, kernel, valid, held=None, *, bias=None, segments=None, right_padded: bool = False,
                parts=None, dtype=None, activation: bool = True, each: bool = False):
    """`[B, S, D]` convolved causally after the `held` history, `[B, K - 1, D]`
    or None for none, and the history the next call holds, or with `each` the
    one after each token (`stream_histories`, a staged call's): a linear-attention
    or state-space layer's conv over its decode cache, padded slots read and
    advanced by none (`_masked_conv1d`). `bias` is added before the silu, and
    packed `segments` convolve each document alone; `parts`, `dtype` and
    `activation` are `causal_conv1d`'s.

    `right_padded` says each row's `valid` slots are its first
    (`AttentionMetadata.right_padded`), as they all are where `valid` is
    None. Its real tokens then follow the held ones with no gap, so the row
    convolves as it stands, its packed documents apart, and its padding is
    zeroed after: the masked conv's values, without its two gathers over
    every slot and their scattered gradients.

    Behind a held history `x` passes an optimization barrier: at one row XLA
    lowers the projection that made `x` to a reduction and fused it into the
    history's concatenate, which then ran at about 90 GB/s. On an H100 a
    Qwen3.5-0.8B gated delta net's decode step took 338 against 57 us, 170
    against 41 with bf16 parameters (CUPTI); at 8 rows the projection is a
    GEMM and the barrier changes nothing."""
    x, held = _conv_normalized((x, held))
    if held is not None:
        x = jax.lax.optimization_barrier(x)
    width = kernel.shape[-1] - 1
    if valid is not None and not right_padded:
        return _masked_conv1d(x, kernel, valid, held, bias=bias, segments=segments, parts=parts, dtype=dtype,
                              activation=activation, each=each)
    valid = None if valid is None else jnp.asarray(valid, bool)
    read = _stream(x, width, valid, held, segments, right_padded=True)
    # The row convolved as it stands, read whole where an Explicit axis splits it as its stream is, each
    # output laid back as `x` lies (row 17787).
    whole = [None if field is None else whole_along(jnp.asarray(field), 1) for field in (x, valid, segments)]
    convolved = _behind(whole[0], kernel=kernel, held=held, bias=bias, valid=whole[1], segments=whole[2],
                        parts=parts, dtype=dtype, activation=activation)
    laid = jax.tree.map(lambda piece: token_placed(piece, x), convolved)
    return laid, stream_histories(read, width, valid) if each else read.history


class _Stream(NamedTuple):
    """What a held convolution reads (`_stream`): the held inputs then the call's (`stream`, its real tokens
    gathered in order where `rank` is given), each stream entry's document (`owners`, None unpacked), each
    slot's index among its row's real tokens (`rank`, None where every real token stands in its slot), and
    the history the next call holds."""

    stream: jax.Array
    owners: jax.Array | None
    rank: jax.Array | None
    history: jax.Array


def _stream(x, width: int, valid, held, segments, *, right_padded: bool) -> _Stream:
    """The stream `held_conv1d` convolves behind `held` (zeros where None) and the history it leaves, the K-1
    entries ending at the row's last real token: a row whose real slots come first (`right_padded`, or no
    `valid`) as it stands, any other's real tokens gathered in order (`_stream_order`), a padding slot read
    and advanced by none. Of packed `segments` the held entries count as the first real token's document,
    and the history keeps the last real token's document alone, an earlier one's entries zero, as the next
    call continues it."""
    batch, length, channels = x.shape
    # The row read whole on each device where an Explicit axis splits it, its stream, its history and a gapped
    # row's order gathered along the whole row (`gather_positions`), whose callers lay a token's result back
    # as `x` lies (`token_placed`; row 17787: a split row's order was sorted, its stream concatenated).
    x = whole_along(x, 1)
    valid = None if valid is None else whole_along(jnp.asarray(valid, bool), 1)
    segments = None if segments is None else whole_along(jnp.asarray(segments), 1)
    state = rows_like(jnp.zeros((batch, width, channels), x.dtype), x) if held is None else held
    if right_padded or valid is None:
        stream = jnp.concatenate([state, x], axis=1)
        # The K-1 stream rows that end at the row's last real token.
        ends = (rows_like(jnp.full((batch,), length, jnp.int32), x) if valid is None
                else jnp.sum(valid, axis=1, dtype=jnp.int32))
        rows = ends[:, None] + jnp.arange(width)[None, :]
        history = gather_positions(stream, rows)
        if segments is None:
            return _Stream(stream, None, None, history)
        owners = _held_first(segments, width)
        last = gather_positions(owners, ends[:, None] + width - 1)
        history = jnp.where((gather_positions(owners, rows) == last)[:, :, None], history, 0)
        return _Stream(stream, owners, None, history)
    rank, compact, ordered = _real_first(x, valid, segments)
    stream = jnp.concatenate([state, compact], axis=1)
    # The K-1 stream rows from the row's token count on are the history it leaves.
    rows = (rank[:, -1] + 1)[:, None] + jnp.arange(width)[None, :]
    history = gather_positions(stream, rows)
    if ordered is None:
        return _Stream(stream, None, rank, history)
    # The stream's documents, the history in front counting as the first real token's.
    owners = _held_first(ordered, width)
    # The next call continues the last real token's document, so the history keeps only its tokens; an
    # earlier document's, where the last is shorter than K-1, read as its start's zeros.
    kept = gather_positions(owners, rows)
    last = gather_positions(ordered, jnp.maximum(rank[:, -1:], 0))
    history = jnp.where(((kept == last) | (rank[:, -1:] < 0))[:, :, None], history, 0)
    return _Stream(stream, owners, rank, history)


def _real_first(x, valid, segments) -> tuple[jax.Array, jax.Array, jax.Array | None]:
    """Each slot's index among its row's real tokens (`_stream_order`), `x`'s real tokens gathered in that
    order, zeros past them, and their documents of packed `segments`, -1 past them."""
    rank, source = _stream_order(valid)
    return rank, gather_positions(x, source, fill=0), (
        None if segments is None else gather_positions(segments, source, fill=-1))


def real_inputs(x, valid, segments, *, right_padded: bool) -> tuple[jax.Array, jax.Array | None]:
    """`x`'s real tokens `[B, S, D]` in order, each row's first, and their documents `[B, S]` where packed:
    what `_stream` puts behind a held history."""
    x = whole_along(jnp.asarray(x), 1)
    segments = None if segments is None else whole_along(jnp.asarray(segments), 1)
    if right_padded or valid is None:
        return x, segments
    return _real_first(x, whole_along(jnp.asarray(valid, bool), 1), segments)[1:]


def stream_histories(read: _Stream, width: int, valid) -> jax.Array:
    """The history a held convolution's stream `read` (`_stream`) leaves after each of its call's tokens, a
    leading axis of them `[S, B, width, D]`: a staged call's (`kv_cache.staged`), whose speculative block
    keeps any prefix of its candidates (row 17289), each the `width` entries ending at the token's own count
    of real tokens (`valid`), of its document alone where the stream is packed, as the call's own history
    keeps the last token's, a padding token's the token's before (row 17421: a second stream, unpacked and
    padded its own way, read them)."""
    batch, length = read.stream.shape[0], read.stream.shape[1] - width
    # Counted along the whole row, as its stream is read (`_stream`).
    counts = (jnp.broadcast_to(jnp.arange(1, length + 1), (batch, length)) if valid is None
              else prefix_sum(whole_along(jnp.asarray(valid, bool), 1), dtype=jnp.int32))
    rows = counts[:, :, None] + jnp.arange(width)
    windows = jnp.take_along_axis(read.stream[:, None], rows[..., None], axis=2)
    if read.owners is not None:
        held = jnp.take_along_axis(read.owners[:, None], rows, axis=2)
        last = jnp.take_along_axis(read.owners, counts + width - 1, axis=1)
        windows = jnp.where((held == last[:, :, None])[..., None], windows, 0)
    return jnp.moveaxis(windows, 1, 0)


def conv_windows(x, kernel_size: int, valid, held=None, *, segments=None, right_padded: bool = False):
    """The `kernel_size` inputs each token of `x` `[B, S, D]` reads under a causal depthwise convolution
    behind `held`, oldest first, the token itself last (`[B, S, D, K]`), and the history the next call holds:
    `held_conv1d`'s stream (`_stream`), so a padding slot, a gap, another packed document's input and the
    held history read as its convolution reads them, a padding slot's window zero."""
    x, held = _conv_normalized((x, held))
    width = kernel_size - 1
    length = x.shape[1]
    read = _stream(x, width, valid, held, segments, right_padded=right_padded)
    windows = jnp.stack([read.stream[:, place:place + length] for place in range(kernel_size)], axis=-1)
    if read.owners is not None:
        same = jnp.stack([read.owners[:, place:place + length] for place in range(kernel_size)], axis=-1)
        windows = jnp.where((same == read.owners[:, width:, None])[:, :, None, :], windows, 0)
    # Each real token's windows at its slot, a padding slot's zero, laid as `x` lies (row 17787).
    real = None if valid is None else whole_along(jnp.asarray(valid, bool), 1)
    if read.rank is not None and real is not None:
        return gather_positions(windows, jnp.where(real, read.rank, length), fill=0, like=x), read.history
    if real is not None:
        windows = jnp.where(real[:, :, None, None], windows, 0)
    return token_placed(windows, x), read.history


def _held_first(segments, width: int):
    """`segments` `[B, S]` behind `width` held tokens of the first one's
    document. Not `jnp.pad`'s 'edge' mode, which slices every axis's edge, the
    rows an Explicit axis splits too."""
    return jnp.concatenate([jnp.broadcast_to(segments[:, :1], (segments.shape[0], width)), segments], axis=1)


def _behind(x, *, kernel, held, bias, valid=None, segments=None, parts=None, dtype=None, activation=True):
    """`causal_conv1d` of `x` after the `held` history `[B, K - 1, D]`, or
    after the conv's own zeros where None; the history is the first of
    packed `segments`' documents."""
    if held is None:
        return causal_conv1d(x, kernel, activation, bias=bias, valid=valid, segments=segments, parts=parts,
                             dtype=dtype)
    width = held.shape[1]
    if valid is not None:
        valid = jnp.pad(valid, ((0, 0), (width, 0)), constant_values=True)
    if segments is not None:
        segments = _held_first(segments, width)
    out = causal_conv1d(jnp.concatenate([held, x], axis=1), kernel, activation, bias=bias, valid=valid,
                        segments=segments, parts=parts, dtype=dtype)
    return jax.tree.map(lambda piece: piece[:, width:], out)


def held_call(module: nn.Module, x, call: MixerCall, leaf: str) -> tuple[jax.Array, Coordinates,
                                                                          AdmittedRows | None]:
    """A recurrent layer's call `x` `[B, S, D]` as its held state reads it: `x` with its padded tokens zeroed,
    as the references zero them before they project them (`apply_mask_to_padding_states`), the call's
    `Coordinates`, and a server's mixed call where the call is one (`admitted_rows`, the rows its cache leaf
    `leaf` holds), whose recurrences run apart and whose projections run on its one row."""
    batch, length, _ = x.shape
    tokens = coordinates_of(call.metadata, batch, length)
    admitted = admitted_rows(module, call.metadata, length, leaf) if call.decode else None
    if tokens.valid is not None:
        x = jnp.where(tokens.valid[:, :, None], x, 0)
    return x, tokens, admitted


def scan_cache(rows: int, taps: int, width: int, state: str, state_shape: tuple[int, ...], state_dtype,
               conv_dtype) -> dict[str, Opened]:
    """A held scan's leaves for `rows` rows (`held_scan`): the conv's history, the last `taps - 1` of its
    `width`-wide inputs in `conv_dtype`, and the state `state` `[rows, *state_shape]` in `state_dtype`."""
    return {"conv_state": Opened((rows, taps - 1, width), conv_dtype),
            state: Opened((rows, *state_shape), state_dtype)}


def held_scan(module: nn.Module, mixed, taps, bias, scan, state_shape: tuple[int, ...], *, decode: bool,
              coordinates: Coordinates, spec: Mapping[str, Opened] | None = None, state: str = 'ssm_state',
              state_dtype=None, conv_dtype=None, parts=None, dtype=None, token=None, named: bool = True,
              sides=None, between=None, admitted: AdmittedRows | None = None, dtypes=None,
              state_spec: P | None = None):
    """The conv and scan of a mixer that holds per-row state: a decode step or
    prefill advancing `module`'s flax cache, `conv_state` `[B, K-1, D]` held
    in `conv_dtype` and `state` `[B, *state_shape]` held in `state_dtype`
    (both `mixed`'s dtype where None), as the module's `spec` states them
    (`scan_cache`, which a forward computing either otherwise refuses by its
    name), or rows with padding slots. `mixed`
    `[B, S, D]` is the conv's input in its own dtype and layout, and
    `scan(convolved, *, starts, valid, held, sides)` the rest, given the convolved
    `[B, S, D]` in `dtype` (`mixed`'s where None), or its `parts` where given
    (`causal_conv1d`), as `between(convolved, valid)` maps them token by token where given (the scan's
    operands a token's own projection of its convolved inputs gives, Mamba's), its call's `sides` (a tree
    of the `[B, S, ...]` operands it reads a token's own of beside them: its gates, its output gate), and
    the held state as it is stored and returning
    `(output, final state)`, which the cache keeps cast to the state's dtype. The
    tokens' `coordinates` say which are real and which start a packed
    document, where the conv and the state reset; the held state counts as
    the call's first document, which it continues. `token(sides, valid,
    starts)`, where given, builds a decode token's conv and scan in one over
    that token's own `sides`, `step(mixed, history, held)` from the history
    and state as they are stored, returning `(output, history', final
    state)`: a decode call's one token's, and a staged call's whole, the
    history and state after each of its tokens on a leading axis. Where a
    walk specifies its own carry placement (`state_spec`), stage all the
    tokens there and return them in the cache's placement.

    A server's mixed call (`admitted`, its `[1, rows + A * W]` tokens over the cache's rows, `spec` stating
    them) runs the conv and the scan apart over the decoding rows and the admitted pieces, each from the
    history and state its row holds or a fresh row's, the cache written by the one policy every such layer
    reads (`AdmittedRows.held`); `between`, the call's projections, runs on the call's one row. Each side's
    conv rounds to the dtype its own separate call's takes (`dtypes`: the decoding rows' and the pieces',
    `dtype` both where None).

    A call over forks (`coordinates.forks`) runs each document after its chain's conv history and from the
    state its parent leaves, a root from the row's start (`forked_conv`, `forked_scan`), `scan` taking a
    forked call's table (`forked` its `Walked`, `held` its given memories,
    `recurrence_chunk.Chunk.loads`) in a state at least fp32 (`state_dtype` widened); a cached one starts
    from the cache and leaves it as it was. The scan's output is named as a remat keeps it
    (`residuals.recurrence_output`) unless `named` is False: a scan whose op names its own output, the
    output its gated norm reads (`recurrence_chunk.chunk`'s epilogue), the scan's output its normed one."""
    batch = mixed.shape[0] if admitted is None else admitted.rows
    held = conv_state = None
    if decode:
        assert spec is not None, "a decode call holds its cache as its module states it"
        stated(spec, 'conv_state', (batch, taps.shape[-1] - 1, mixed.shape[2]), conv_dtype or mixed.dtype)
        stated(spec, state, (batch, *state_shape), state_dtype or mixed.dtype)
        holding = cache_variables(module, spec)
        conv_state, held = holding['conv_state'], holding[state]
    mapped = (lambda convolved, valid: convolved) if between is None else between
    if admitted is not None:
        assert spec is not None and conv_state is not None and held is not None, "a mixed call decodes"
        assert coordinates.forks is None, "a mixed call runs its server's rows, no forks"
        return _admitted(admitted, mixed, taps, bias, scan, coordinates.valid, spec, (conv_state, held),
                         token=token,
                         state=state, parts=parts, dtypes=(dtype, dtype) if dtypes is None else dtypes,
                         sides=sides, between=mapped, named=named)
    if coordinates.forks is not None:
        return _forked(mixed, taps, bias, scan, state_shape, coordinates=coordinates,
                       held=None if held is None or conv_state is None else (conv_state.value, held.value),
                       wide=jnp.promote_types(at_least_fp32(mixed.dtype), state_dtype or mixed.dtype),
                       parts=parts, dtype=dtype, named=named, sides=sides, between=mapped)
    # A token kernel resets a row's history and state at its call's first token alone (`FusedToken`): a call
    # of several whose documents may start past it takes each token's own step.
    later_starts = coordinates.starts is not None and mixed.shape[1] > 1
    if decode and is_staged():
        # A staged call (`kv_cache.staged`, row 17289): a decode token's conv and scan at a time from the
        # cache's, its output and the history and state after each token from that one pass, each token
        # starting a document from none (`starts`); where its token kernel takes them whole (`token`), the
        # history and state after the last alone, written once, and the call's tokens kept (`FusedSteps`),
        # which a commit folds a row's accepted ones from.
        assert conv_state is not None and held is not None
        if token is not None and not later_starts:
            fused = token(sides, coordinates.valid, coordinates.starts)
            out, history, final = fused(mixed, conv_state.value, held.value, last=True)
            kept_steps(FusedSteps(fused, mixed), {
                'conv_state': (conv_state, history.astype(conv_state.value.dtype)),
                state: (held, final.astype(held.value.dtype))})
            return recurrence_output(out) if named else out
        out, history, final = _staged_run(mixed, taps, bias, scan, mapped, coordinates.valid,
                                          coordinates.starts, sides, conv_state.value, held.value,
                                          parts=parts, dtype=dtype, state_spec=state_spec)
        kept(conv_state, history, 'conv_state')
        kept(held, final, state)
        return recurrence_output(out) if named else out
    if decode:
        assert conv_state is not None and held is not None
        if token is not None and not later_starts:
            out, history, final = token(sides, coordinates.valid, coordinates.starts)(
                mixed, conv_state.value, held.value)
            # The history and the state kept in the cache's dtypes, as they always were.
            kept(conv_state, history.astype(conv_state.value.dtype), 'conv_state')
            kept(held, final.astype(held.value.dtype), state)
            return recurrence_output(out)
    valid = coordinates.valid
    mixed, history = held_conv1d(mixed, taps, valid,
                                 None if conv_state is None else conv_state.value.astype(mixed.dtype),
                                 bias=bias, segments=coordinates.segments,
                                 right_padded=coordinates.right_padded, parts=parts, dtype=dtype)
    out, final = scan(mapped(mixed, valid), starts=coordinates.starts, valid=valid,
                      held=None if held is None else held.value, sides=sides)
    if conv_state is not None:
        kept(conv_state, history.astype(conv_state.value.dtype), 'conv_state')
    if held is not None:
        kept(held, final.astype(held.value.dtype), state)
    # The scan's output under both names a remat policy reads it by (`RESIDUALS`): a mixer's
    # 'context', as MaxText's recipes keep it, and the 'scan' only a recurrence marks.
    return recurrence_output(out) if named else out


def _staged_run(mixed, taps, bias, scan, mapped, valid, starts, sides, history, state, *, parts, dtype,
                state_spec: P | None = None):
    """A staged call's `held_scan` (`kv_cache.staged`) where no token kernel takes its tokens whole: each
    token's conv and scan as a decode token's, from the cache's `history` and `state`, in one pass over the
    call's few tokens, a token that starts a document (`starts`, `Coordinates.starts`) from none
    (`restarted`): its output `[B, S, ...]`, and the conv history and the state after each token, a leading
    axis of them in the cache's dtypes, a padding token leaving both as they were."""

    def one(carry, given):
        history, state = carry
        x, real, start, side = given
        history, state = restarted(history, start), restarted(state, start)
        x, real = x[:, None], None if real is None else real[:, None]
        side = jax.tree.map(lambda leaf: leaf[:, None], side)
        convolved, moved = held_conv1d(x, taps, real, history.astype(x.dtype), bias=bias, parts=parts,
                                       dtype=dtype)
        out, final = scan(mapped(convolved, real), starts=None, valid=real, held=state, sides=side)
        if real is not None:
            def chosen(new, old):
                return jnp.where(real[:, 0].reshape(-1, *(1,) * (old.ndim - 1)), new.astype(old.dtype), old)
            moved, final = chosen(moved, history), chosen(final, state)
        moved, final = moved.astype(history.dtype), final.astype(state.dtype)
        return (moved, final), (out[:, 0], moved, final)

    tokens = (jnp.moveaxis(mixed, 1, 0), *(None if per_token is None else jnp.moveaxis(per_token, 1, 0)
                                           for per_token in (valid, starts)),
              jax.tree.map(lambda leaf: jnp.moveaxis(leaf, 1, 0), sides))
    # Place the carry once on entry. A replicated cache then needs one
    # gather of the staged values, outside the token loop.
    placement = explicit_placement(jax.typeof(state))
    carry = state if state_spec is None or placement is None else placed_back(state_spec, state)
    out, histories, finals = jax.lax.scan(one, (history, carry), tokens)[1]
    if state_spec is not None and placement is not None:
        stacked = with_partitions(placement.spec, (None, *placement.spec.partitions))
        finals = resharded_as(stacked, finals)
    return jnp.moveaxis(out, 0, 1), histories, finals


def restarted(carried: jax.Array, start: jax.Array | None) -> jax.Array:
    """A row's carried conv history or memory `[B, ...]`, none (zeros) where its token starts a document
    (`start` `[B]`, `Coordinates.starts`): the document reads nothing of the one before it."""
    if start is None:
        return carried
    return jnp.where(jnp.asarray(start, bool).reshape(-1, *(1,) * (carried.ndim - 1)),
                     jnp.zeros((), carried.dtype), carried)


class Walked(NamedTuple):
    """The documents of a call that enter memories of a table as its chunked op walks them
    (`recurrence_chunk.Chunk`'s fields of these names): what `forked_scan` and a server's lanes hand a
    layer's scan as its `forked`."""

    loads: jax.Array
    stores: jax.Array
    held: int
    leaves: bool = False
    lane: int = 0
    independent: bool = False


def _laned_conv(admitted: AdmittedRows, taps, *, bias, parts, dtype) -> Callable:
    """`held_conv1d` of a mixed call's pieces laid in lanes (`dew.nn.lanes`), for `AdmittedRows.held`'s
    `pieces`: each lane a row of its own, after the tokens its prompt's lanes before it hold, every one of
    them whole, and before those the history its prompt's first lane enters with."""
    def run(x, valid, entering):
        width = entering.shape[1]
        places, lanes = jnp.arange(width), Lanes.of(admitted.admitted.slots, admitted.group, admitted.groups)

        def histories(tokens, entering, ranks):
            """A group's: each entry `back` tokens before its lane, of the call's where its prompt has laid as
            many (`told`), else of what the prompt entered with, moved along by those."""
            lane = jnp.arange(ranks.size)
            back, told = width - places, (ranks * admitted.width)[:, None]
            laid = tokens.reshape(-1, tokens.shape[-1])[jnp.maximum(lane[:, None] * admitted.width - back, 0)]
            held = entering[(lane - ranks)[:, None], jnp.minimum(places + told, width - 1)]
            return jnp.where((back <= told)[..., None], laid, held)

        # Group by group, so no mesh that splits the groups moves one's tokens to another.
        tokens, held = (leaf.reshape(*lanes.follows.shape, *leaf.shape[1:])
                        for leaf in (x, entering.astype(x.dtype)))
        history = jax.vmap(histories)(tokens, held, lanes.ranks).reshape(entering.shape)
        return held_conv1d(x, taps, valid, history, bias=bias, parts=parts, dtype=dtype)
    return run


def pieces_routed(admitted: AdmittedRows, *operands) -> bool:
    """Whether a mixed call's pieces of the delta rule's `operands` take a kernel (`kernel_routed`), by the
    call that runs them: a prefill's of a row each, or one walk of a group's lanes (`_laned_scan`)."""
    from .kernels.recurrence_chunk import kernel_routed

    return kernel_routed(*(admitted.apart(x)[1] for x in operands),
                         groups=admitted.groups if admitted.admitted.laned else None)


def _laned_scan(admitted: AdmittedRows, scan) -> Callable:
    """A held scan's `scan` of a mixed call's pieces laid in lanes (`dew.nn.lanes`), for `AdmittedRows.held`'s
    `pieces`: one walk of each group's lanes as the one row they lie in, each prompt from the state its first
    lane enters with to the one its last leaves (`Walked`)."""
    def run(operands, valid, entering):
        lanes = Lanes.of(admitted.admitted.slots, admitted.group, admitted.groups)
        count = lanes.follows.shape[1]
        (convolved, sides), real = jax.tree.map(lambda leaf: leaf.reshape(
            admitted.groups, count * admitted.width, *leaf.shape[2:]), (operands, valid))
        begins = jnp.zeros((*lanes.follows.shape, admitted.width), bool).at[..., 0].set(~lanes.follows)
        out, left = scan(
            convolved, starts=begins.reshape(real.shape), valid=real, sides=sides,
            held=entering.reshape(admitted.groups, count, *entering.shape[1:]), forked=Walked(
                lanes.places(~lanes.follows), lanes.places(lanes.last), count, leaves=True,
                lane=admitted.width, independent=True))
        out = jax.tree.map(lambda leaf: leaf.reshape(admitted.pieces, admitted.width, *leaf.shape[2:]), out)
        return out, left.reshape(entering.shape)
    return run


def _admitted(admitted: AdmittedRows, mixed, taps, bias, scan, valid, spec: Mapping[str, Opened], cache, *,
              state: str, parts, dtypes, sides, between, named: bool, token=None):
    """`held_scan` of a server's mixed call (`admitted`): the conv over the decoding rows and the admitted
    pieces apart, each after the history its row holds or a fresh row's, rounded to its side's dtype
    (`dtypes`, the decoding rows' then the pieces'), then `between` over the call's one row, then the scan
    apart again, each from its row's state or a fresh row's, the cache leaves `cache` (`conv_state`, then
    `state`) written as `AdmittedRows.held` writes them; pieces laid in lanes a prompt's as one document
    (`_laned_conv`, `_laned_scan`). Where a token kernel takes a decode token whole
    (`token`), the decoding rows run it as their own decode call does, a staged one's tokens in its one
    launch whose record a commit folds (`FusedSteps`), and the pieces run whole beside them, one of one token
    through that kernel too."""
    conv_state, held = cache

    def convolved(dtype):
        def run(x, valid, history):
            return held_conv1d(x, taps, valid, history.astype(x.dtype), bias=bias, parts=parts, dtype=dtype)
        return run

    def scanned(operands, valid, state):
        convolved, sides = operands
        return scan(convolved, starts=None, valid=valid, held=state, sides=sides)

    piecewise = ((_laned_conv(admitted, taps, bias=bias, parts=parts, dtype=dtypes[1]),
                  _laned_scan(admitted, scan)) if admitted.admitted.laned
                 else (convolved(dtypes[1]), scanned))
    if token is not None:
        fed, prompted = (jax.tree.map(lambda x, side=side: admitted.apart(x)[side], (mixed, sides, valid))
                         for side in (0, 1))
        leaves = {'conv_state': conv_state, state: held}
        decoding, own, live = fed
        fused = token(own, live, None)
        out, *left = fused(decoding, conv_state.value, held.value, last=is_staged())
        history, memory = (admitted.entered(leaf.value, spec[name]) for name, leaf in leaves.items())
        x, own, live = prompted
        # The pieces as their own prefill runs them, which stages nothing.
        with staged(stages=False):
            if admitted.width == 1:
                piece, *entered = token(own, live, None)(x, history, memory)
            else:
                x, history = piecewise[0](x, live, history)
                piece, memory = piecewise[1]((between(x, live), own), live, memory)
                piece, entered = piece.reshape(*piece.shape[:2], -1), (history, memory)
        finals = {name: (leaf, admitted.seated(rows.astype(leaf.value.dtype), pieces))
                  for (name, leaf), rows, pieces in zip(leaves.items(), left, entered, strict=True)}
        if is_staged():
            kept_steps(FusedSteps(fused, decoding), finals)
        else:
            for name, (leaf, value) in finals.items():
                kept(leaf, value, name)
        out = admitted.joined(out, piece)
        return recurrence_output(out) if named else out

    mixed, history = admitted.held(convolved(dtypes[0]), mixed, valid, conv_state.value, spec['conv_state'],
                                   pieces=piecewise[0])
    kept(conv_state, history, 'conv_state')
    out, final = admitted.held(scanned, (between(mixed, valid), sides), valid, held.value, spec[state],
                               pieces=piecewise[1])
    kept(held, final, state)
    return recurrence_output(out) if named else out


def fork_histories(x, documents, real, forks: Forks, width: int, history=None):
    """Each document's conv history after it `[B, D + 1, width, C]`, the row's start's first: the last
    `width` tokens of its chain, its parent's history then its own real tokens (`forks`), so a document
    continuing it convolves after them (`forked_conv`), `documents` `[B, S]` numbering each token's
    document from 1 (0 on padding), `real` marking the real ones, each document's real tokens a run of
    them (`forked_conv` lays them so). The row's start holds `history` `[B, width, C]` (a cached call's
    conv state) or zeros. Built level by level of the forks' chains, a gather each."""
    batch, _, channels = x.shape
    count = forks.count
    start = jnp.zeros((batch, width, channels), x.dtype) if history is None else history.astype(x.dtype)
    held = jnp.concatenate([start[:, None], jnp.zeros((batch, count, width, channels), x.dtype)], axis=1)
    if width == 0:
        return held
    own = document_tails(x, real, documents, width, count)
    rows = jnp.arange(batch)[:, None]
    sizes = jnp.zeros((batch, count), jnp.int32).at[rows, jnp.maximum(documents - 1, 0)].add(
        real.astype(jnp.int32))
    levels = forks.levels()
    parents = jnp.asarray(forks.parents, jnp.int32)
    columns = jnp.arange(width)[None, None, :]
    for level in range(forks.depth + 1):
        prior = jnp.take_along_axis(held, parents.reshape(batch, count, 1, 1), axis=1)
        # A column the document's own tokens do not reach reads its parent's history, shifted by its length.
        shifted = jnp.take_along_axis(prior, jnp.minimum(columns + sizes[..., None], width - 1)[..., None],
                                      axis=2)
        chained = jnp.where((columns >= width - sizes[..., None])[..., None], own, shifted)
        at = (levels == level)[..., None, None]
        held = held.at[:, 1:].set(jnp.where(at, chained, held[:, 1:]))
    return held


def forked_conv(x, kernel, coordinates: Coordinates, *, history=None, bias=None, parts=None, dtype=None,
                activation: bool = True):
    """`causal_conv1d` of a call over forks (`Coordinates.forks`): each document convolved after the last
    `K - 1` real tokens of its chain of ancestors (`fork_histories`), a root after the row's start
    (`history` `[B, K - 1, C]`, a cached call's conv state, or zeros), as its own row of its ancestors and
    itself convolves it; a padded slot reads and advances no history, as `_masked_conv1d`'s does, and is
    zero. Where the coordinates state each document's real tokens a run (every token real, or each row's
    real tokens its first, `right_padded`), the taps read them in place; otherwise the real tokens are
    gathered to the front first (`_stream_order`), as `held_conv1d` gathers a row stated otherwise.
    `parts`, `dtype` and `activation` are `causal_conv1d`'s. Its documents' histories scatter and gather
    along the row by its documents' tables, which no Explicit placement of a split row takes: an Explicit
    axis splitting any of its arrays, its activations', its layout's or its fork table's, leaves the call to
    the partitioner, its output placed as `x` lies (`inferred_like`, as `Forks` derives its tables)."""
    return inferred_like(_forked_conv, x)(x, kernel, coordinates, history, bias,
                                          parts=parts, dtype=dtype, activation=activation)


def _forked_conv(x, kernel, coordinates: Coordinates, history, bias, *, parts, dtype, activation: bool):
    forks = coordinates.forks
    assert forks is not None and coordinates.segments is not None
    segments = jnp.asarray(coordinates.segments, jnp.int32)
    real = (jnp.ones(segments.shape, bool) if coordinates.valid is None
            else jnp.asarray(coordinates.valid, bool)) & (segments > 0)
    entered = jnp.asarray(forks.parents, jnp.int32) + 1
    width = kernel.shape[-1] - 1
    if coordinates.valid is None or coordinates.right_padded:
        held = fork_histories(x, segments, real, forks, width, history)
        # Each document enters its parent's history, the row's start's at slot 1 (`entered_conv1d`).
        return entered_conv1d(x, kernel, real, segments, held, entered, bias=bias, parts=parts, dtype=dtype,
                              activation=activation)
    rank, source = _stream_order(real)
    compact = gather_positions(x, source, fill=0)
    documents = gather_positions(segments, source, fill=0)
    held = fork_histories(compact, documents, documents > 0, forks, width, history)
    wide = at_least_fp32(x.dtype) if dtype is None else jnp.promote_types(at_least_fp32(x.dtype), dtype)
    convolved = entered_conv1d(compact, kernel, documents > 0, documents, held, entered, bias=bias,
                               dtype=wide, activation=activation)
    assert isinstance(convolved, jax.Array), "a conv of no parts is one array"
    output = gather_positions(convolved, jnp.where(real, rank, real.shape[1]), fill=0)
    return short_conv.conv_pieces(output, parts, x.dtype if dtype is None else dtype)


def fork_start(held, shape: tuple[int, ...], dtype):
    """A call over forks' row start (`forked_scan`'s `start`): a cached call's held state (`held`), else
    zero, `shape` `[B, ...]` in `dtype`."""
    return jnp.zeros(shape, dtype) if held is None else held.astype(dtype)


def forked_scan(convolved, rule, coordinates: Coordinates, start, *, named: bool = True):
    """The recurrence of a call over forks (`Coordinates.forks`) after its conv (`forked_conv`): each
    document from the memory its parent's tokens leave, a root from the row's start (`start`, a pytree of
    `[B, ...]` leaves: a cached call's state or zero, `fork_start`; Mamba-3's carry, four), as its own row of
    its ancestors and itself runs it, in one call of `rule` over the row, whatever the forks' depth:
    `rule(convolved, *, valid, starts, state, loads, stores, held)` runs the tokens `valid` marks, each
    document numbered by its first slot among the call's `starts` (the row's first slot beginning one), its
    walk keeping a table of memories, `state`'s leaves `[B, 1, ...]` (the start) first, then the `held`
    final memories the documents another continues leave (`recurrence_chunk.Chunk.loads`): a document
    enters table slot `loads[d]` and leaves its final in stored slot `stores[d]`, returning `(output,
    final)`. A document holding no real token passes its parent's memory on, so its children enter that.
    The gradient of a memory entered sums over the documents continuing it. A cached call leaves the cache
    as it was: no document's final is the row's. Its document tables scatter and gather along the row via
    `inferred_like` (`_forked_tables`) while `rule` executes in Explicit mode over sequence-gathered
    operands (`whole_along`) so closed-over Explicit parameters stay on the active mesh and `out` returns
    placed like the leading token operand in `convolved`. The output is named as `held_scan`'s is, unless
    `named` is False."""
    forks = coordinates.forks
    assert forks is not None and coordinates.segments is not None
    if forks.held is None:
        raise ValueError("a recurrent layer reads a call over forks by the final memories its documents "
                         "another continues leave, which its layout bounds (`Forks.held`), and this one "
                         "states no bound")
    like = next(leaf for leaf in jax.tree.leaves(convolved) if isinstance(leaf, jax.Array))
    like_placed = explicit_placement(jax.typeof(like))
    row_axis = (None if like_placed is None or not like_placed.spec.partitions
                else like_placed.spec.partitions[0])
    seq_axis = (None if like_placed is None or len(like_placed.spec.partitions) < 2
                else like_placed.spec.partitions[1])
    table_like = jax.sharding.PartitionSpec(row_axis, None) if like_placed is not None else like
    real, begins, loads, stores = inferred_like(
        lambda coords, _anchor: _forked_tables(coords), table_like)(coordinates, like)
    gathered = (jax.tree.map(lambda leaf: whole_along(leaf, 1) if isinstance(leaf, jax.Array)
                             and leaf.ndim >= 2 else leaf, convolved)
                if seq_axis is not None else convolved)
    given = jax.tree.map(lambda leaf: leaf[:, None], start)
    with typed_mesh(like):
        out, _ = rule(gathered, valid=real, starts=begins, state=given, loads=loads, stores=stores,
                      held=forks.held)
    if like_placed is not None and seq_axis is not None:
        own = explicit_placement(jax.typeof(out))
        if own is not None:
            parts = list(spec_partitions(own.spec, out.ndim))
            parts[0] = row_axis if parts[0] is None else parts[0]
            parts[1] = seq_axis
            out_spec = with_partitions(own.spec, tuple(parts))
            mesh = own.mesh
        else:
            out_spec = like_placed.spec.update(
                partitions=(row_axis, seq_axis, *(None,) * max(0, out.ndim - 2)))
            mesh = like_placed.mesh
        out = jax.sharding.reshard(out, jax.sharding.NamedSharding(mesh, out_spec))
    return recurrence_output(out) if named else out


def _forked_tables(coordinates: Coordinates) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    forks = coordinates.forks
    assert forks is not None and coordinates.segments is not None and forks.held is not None
    documents = jnp.asarray(coordinates.segments, jnp.int32)
    batch, length = documents.shape
    count = forks.count
    real = (jnp.ones((batch, length), bool) if coordinates.valid is None
            else jnp.asarray(coordinates.valid, bool)) & (documents > 0)
    rows = jnp.arange(batch)[:, None]
    number = jnp.maximum(documents - 1, 0)
    slots_of = jnp.broadcast_to(jnp.arange(length, dtype=jnp.int32), (batch, length))
    # Each document's first real slot, `length` for one holding none.
    firsts, _ = real_bounds(documents, real, count)
    holding = firsts < length
    begins = real & (slots_of == jnp.take_along_axis(firsts, number, axis=1))
    # Each document's source: its parent, or past a parent holding no token the memory that one passes on.
    parents = jnp.asarray(forks.parents, jnp.int32)
    source = parents
    for _ in range(forks.depth):
        empty = (source > 0) & ~jnp.take_along_axis(holding, jnp.maximum(source - 1, 0), axis=1)
        source = jnp.where(empty, jnp.take_along_axis(parents, jnp.maximum(source - 1, 0), axis=1), source)
    # The documents a holding document enters, each a stored slot in the row's order.
    continued = jnp.zeros((batch, count + 1), bool).at[rows, jnp.where(holding, source, 0)].set(True)[:, 1:]
    continued = continued & holding
    stored = jnp.where(continued, jnp.cumsum(continued, axis=1, dtype=jnp.int32), 0)
    # The table holds the start, then the stored: a root enters the start, a child its source's slot.
    entering = jnp.where(source > 0, 1 + jnp.take_along_axis(stored, jnp.maximum(source - 1, 0), axis=1), 1)
    # A call numbers its documents by their first slots in the row, the row's first slot beginning one
    # whatever it holds (`dew.layout.document_firsts`): as many as the row has slots.
    called = min(count + 1, length)
    begun = begins.at[:, 0].set(True).astype(jnp.int32)
    slot = jnp.take_along_axis(jnp.cumsum(begun, axis=1) - begun, jnp.minimum(firsts, length - 1), axis=1)
    at = jnp.where(holding, slot, called)
    loads = jnp.zeros((batch, called), jnp.int32).at[rows, at].set(entering, mode="drop")
    stores = jnp.zeros((batch, called), jnp.int32).at[rows, at].set(stored, mode="drop")
    return real, begins, loads, stores


def _forked(mixed, taps, bias, scan, state_shape: tuple[int, ...], *, coordinates: Coordinates, held,
            wide, parts, dtype, named: bool = True, sides=None, between):
    """`held_scan` of a call over forks: its conv (`forked_conv`) and its scan a level of the forks' chains
    in one pass (`forked_scan`), `scan(convolved, *, starts, valid, held, forked)` running each document from
    its table slot (`forked` its `Walked`, `held` its given memories, `Chunk.loads`); a cached
    call from the layer's held conv history and state `held`, read and left as they were. Under a sequence
    axis the call runs whole, its documents read across the axis (`sequence_split`); its output named unless
    `named` is False (`held_scan`'s)."""
    history, held = (None, None) if held is None else held
    convolved = forked_conv(mixed, taps, coordinates, history=history, bias=bias, parts=parts, dtype=dtype)
    # The tokens the forked scan runs (`forked_scan`'s), each mapped as its own.
    segments = jnp.asarray(coordinates.segments, jnp.int32)
    convolved = between(convolved, (segments > 0) if coordinates.valid is None
                        else jnp.asarray(coordinates.valid, bool) & (segments > 0))

    def rule(operands, *, valid, starts, state, loads, stores, held):
        body, side_operands = operands
        return scan(body, starts=starts, valid=valid, held=state, sides=side_operands,
                    forked=Walked(loads, stores, held))

    return forked_scan((convolved, sides), rule, coordinates,
                       fork_start(held, (mixed.shape[0], *state_shape), wide), named=named)


def sequence_split(decode: bool, coordinates: Coordinates) -> int:
    """The ways a recurrent mixer's call splits its rows' sequence over the mesh's sequence axis
    (`over_sequence`), the one statement of it for Mamba-1 and -2, the gated delta net and Kimi's delta
    attention: the axis's (`sequence_shards`) for a call over whole rows; one, the call run whole with its
    state replicated over the axis, for a decode call, whose cache holds one state a row and whose tokens
    a row's next few, no sequence of them the axis's to split, and for a call over forks, whose documents
    continue their parents' (`_forked`)."""
    return 1 if decode or coordinates.forks is not None else sequence_shards()


class Heads(NamedTuple):
    """How a recurrent mixer's operands hold its heads for a split over them (`over_sequence`): `number` its
    heads (a token's `activation_heads`), `groups` what their split must divide (a delta rule's key heads,
    Mamba-2's B and C groups, the heads themselves where none group them), and `at` the dimension holding
    them of each operand that has them, by its index among the tokens then the whole (`on_shards`' `heads`):
    a token's at 2, `[B, S, H, ...]` or its channels `[B, S, H * D]` laid a head at a time, a weight's or a
    conv's taps' at 0."""

    number: int
    groups: int
    at: Mapping[int, int]


def over_sequence(local, shards: int, tokens: tuple, whole: tuple, *, heads: Heads):
    """`local(*tokens, *whole)` on shards (`on_shards`) that split the rows and the sequence of each of
    `tokens` (`[B, S, ...]` or None) as the rule table places a `[batch, length, ...]` activation, `whole`
    on every shard, widened (`sharding.widened_whole`: a conv's taps and bias, a mixer's heads' parameters,
    whose gradients' partials add over the shards in fp32 and round once to their own dtype), and each
    operand `heads` names by its heads (`sharding.sequence_heads`: over the axes the rows, the sequence and a
    pipeline stage leave the heads' rule, where the split divides their groups), its output `[B, S, H, ...]`
    placed as the tokens are, its heads too: a recurrent mixer's conv and scan over its shard's slice of
    whole training sequences (`sequence_conv`) and its share of the heads, its projections and norms token by
    token outside with GSPMD."""
    batch, length = tokens[0].shape[:2]
    if length % shards:
        raise LayoutRefused(f"the sequence of {length} tokens splits {shards} ways over the mesh's sequence "
                            f"axis, and it does not divide")
    rows, sequence, split = sequence_heads(batch, length, heads.number, heads.groups)
    if split is not None:
        # A floating token with no head axis (Mamba's B and C) is
        # replicated over the head split. Its partial gradients must
        # also reach the map's transpose before they are narrowed.
        tokens = tuple(widened_whole(token) if index not in heads.at and token is not None
                       and jnp.issubdtype(token.dtype, jnp.floating) else token
                       for index, token in enumerate(tokens))
    operands = (*tokens, *map(widened_whole, whole))
    return on_shards(local, P(rows, sequence), operands, whole=range(len(tokens), len(operands)),
                     heads=heads.at, split=split, out_specs=P(rows, sequence, split))


def sequence_entered(run, decay, starts):
    """This shard's slice of a recurrence whose memory decays by a scale a head (lightning's) or each
    channel and state its own (Mamba-1's), inside a `shard_map` that holds the sequence axis manual
    (`over_sequence`): `run(state) -> (out, final)` scans this shard's slice alone, no collective in it,
    from the memory `state` (zero where None) through the memory it leaves, a document start in it dropping
    the memory before it. Run from zero, the memory it leaves and `decay` `[B, *lead]`, its span's summed
    log decay (a document start in `starts` `[B, S]` zeroing it, `RESET_DECAY`), give the memory the
    earlier shards leave it (`recurrence_algebra.entering`, `lead`'s each a head of the span, a scale's
    `[1, 1]` memory), and the slice runs again from that memory: the Mamba-1 and lightning layers' split
    (tests/test_mamba.py, tests/test_recurrent_sequence_split.py)."""
    _, leaving = run(None)
    batch, lead = decay.shape[0], decay.shape[1:]
    if starts is not None:
        decay = jnp.where(jnp.any(starts, axis=1).reshape(batch, *(1,) * len(lead)), RESET_DECAY, decay)
    memory = leaving.shape[1 + len(lead):] or (1, 1)
    span = recurrence_algebra.Span(decay.reshape(batch, -1), leaving.reshape(batch, -1, *memory))
    out, _ = run(recurrence_algebra.entering(span, SEQUENCE_AXIS).reshape(leaving.shape))
    return out


def sequence_conv(mixed, taps, bias, segments, valid, *, parts=None, dtype=None):
    """This shard's slice of `mixed` `[B, S, D]` convolved causally, inside a `shard_map` that holds the
    sequence axis manual (`over_sequence`): each real token's conv reads the `K-1` real tokens before it in
    its document, wherever they lie, from earlier shards too, and a segment change resets it wherever it
    falls. With `valid`, or shards shorter than the `K-1` tokens it reads (every slot then real), the halo
    is gathered from every earlier shard (`sequence_halo`), so a shard of fewer real tokens than the conv
    reads passes on the ones before it; else every slot is real and the previous shard's last `K-1`
    tokens and segments come by one `ppermute` (zeros on the first). `parts` and `dtype` are
    `causal_conv1d`'s."""
    width = taps.shape[-1] - 1
    length = mixed.shape[1]
    if valid is not None or length < width:
        real = jnp.ones(mixed.shape[:2], bool) if valid is None else valid
        halo = sequence_halo(mixed, real, segments, width)
        convolved, _ = held_conv1d(mixed, taps, real, halo, bias=bias, segments=segments, parts=parts,
                                   dtype=dtype)
        return convolved
    forward = [(shard, shard + 1) for shard in range(jax.lax.axis_size(SEQUENCE_AXIS) - 1)]
    history = jax.lax.ppermute(mixed[:, length - width:], SEQUENCE_AXIS, forward)
    owners = None
    if segments is not None:
        before = jax.lax.ppermute(segments[:, length - width:], SEQUENCE_AXIS, forward)
        owners = jnp.concatenate([before, segments], axis=1)
    stream = jnp.concatenate([history, mixed], axis=1)
    convolved = causal_conv1d(stream, taps, bias=bias, segments=owners, parts=parts, dtype=dtype)
    return (convolved[:, width:] if parts is None
            else tuple(piece[:, width:] for piece in convolved))


def sequence_halo(mixed, valid, segments, width: int):
    """The `width` real tokens before this shard's first, `[B, width, conv_dim]`, from every earlier
    shard of the sequence axis: each shard's last real tokens (`real_tail`) gathered, then taken in
    order, so a shard holding fewer than `width` real tokens passes on the ones before it too. Rows of
    another document than this shard's first real token's are zeros, where its conv starts afresh."""
    tail, documents, count = real_tail(mixed, valid, segments, width)
    tails, all_documents, counts = (jax.lax.all_gather(value, SEQUENCE_AXIS)
                                    for value in (tail, documents, count))
    here = jax.lax.axis_index(SEQUENCE_AXIS)
    halo = jnp.zeros_like(tail)
    halo_documents = jnp.full_like(documents, -1)
    slots = jnp.arange(width)[None, :]
    for shard in range(tails.shape[0]):
        # A shard's tail holds its last `kept` real tokens at its end, zeros before them; behind them
        # come the halo's last `width - kept`.
        kept = jnp.minimum(counts[shard], width)[:, None]
        behind = slots < width - kept
        rows = jnp.minimum(kept + slots, width - 1)
        joined = jnp.where(behind[:, :, None], jnp.take_along_axis(halo, rows[:, :, None], axis=1),
                           tails[shard])
        joined_documents = jnp.where(behind, jnp.take_along_axis(halo_documents, rows, axis=1),
                                     all_documents[shard])
        earlier = shard < here
        halo = jnp.where(earlier, joined, halo)
        halo_documents = jnp.where(earlier, joined_documents, halo_documents)
    if segments is None:
        return halo
    first_real = jnp.argmax(jnp.asarray(valid, bool), axis=1)[:, None]
    first = jnp.take_along_axis(jnp.asarray(segments, jnp.int32), first_real, axis=1)
    return jnp.where((halo_documents == first)[:, :, None], halo, 0)


def _head_major(x, updates: int, width: int | None):
    """`x` `[..., updates H width]`, a DeltaProduct's `updates` a token laid update-major (fla's `(n h d)`),
    laid head-major, `(h n d)`: each head's updates together, so a split of the last axis takes whole
    heads'."""
    return jnp.swapaxes(x.reshape(*x.shape[:-1], updates, -1, width or 1), -3, -2).reshape(x.shape)


def _updates_in_turn(x, updates: int, width: int | None):
    """A head-major `x` `[B, S, H updates width]` (`_head_major`'s) as the chunked op takes a token's updates
    (`Hooks.substeps`): in turn on the tokens' axis, `[B, S updates, H, width]` (`[B, S updates, H]` where
    `width` is None, a write gate's)."""
    batch, length = x.shape[:2]
    held = x.reshape(batch, length, -1, updates, width or 1)
    laid = jnp.swapaxes(held, 2, 3).reshape(batch, length * updates, held.shape[2], held.shape[4])
    return laid[..., 0] if width is None else laid


def split_delta_rule(mixed, g, beta, segments, starts, valid, taps, *, widths, parts, conv_dtype, rule,
                     chunk_size: int, epilogue: Mapping | None = None, substeps: int = 1):
    """A delta-rule mixer's conv and rule over this shard's slice of whole training sequences and of its
    heads, inside a `shard_map` that holds the sequence axis manual (`sequence_delta_rule`): the conv with
    its halo (`sequence_conv`, its `parts` the queries', keys' and values' channels and l2-normed widths,
    `mixed` and `taps` each this shard's heads of each part laid in turn, rounded to `conv_dtype`), the
    pieces in heads of their `widths`, and `rule(query, key, value, g, beta, state, starts=)` (its chunk
    `chunk_size`, bound by `sequence_delta_rule`) from the memory this shard's slice enters with
    (`entering_memory`, its transfer at the same `chunk_size`), each run reading the slice's `valid` tokens
    (`Chunk.valid`), its output named as `held_scan`'s. Its `epilogue` (the gated norm's `output`, `z`,
    `weight` and `dtype`, `chunk_gated_delta_rule`'s), where given, the run from that memory takes, its
    output normed by the op, which names the output its norm reads (`recurrence_chunk.chunk`); the slice's
    summary from zero reads the final memory alone. A DeltaProduct's keys, values and write gates (its
    `substeps` a token, head-major here, `sequence_delta_rule`'s) reach the rule each update in turn on the
    tokens' axis, as the unsplit layer lays them (`Hooks.substeps`)."""
    from .kernels.recurrence_chunk import entering_memory

    convolved = sequence_conv(mixed, taps, None, segments, valid, parts=parts, dtype=conv_dtype)
    query, key, value = (_updates_in_turn(piece, 1 if at == 0 else substeps, width)
                         for at, (piece, width) in enumerate(zip(convolved, widths, strict=True)))
    beta = _updates_in_turn(beta, substeps, None)
    # The shard's padded tokens keep the memory in its runs alike, as the unsplit op's (`Chunk.valid`).
    rule = functools.partial(rule, valid=valid)
    state = entering_memory(rule, query, key, value, g, beta, starts, axis=SEQUENCE_AXIS,
                            chunk_size=chunk_size, substeps=substeps)
    out, _ = rule(query, key, value, g, beta, state, starts=starts, **(epilogue or {}))
    return out if epilogue else recurrence_output(out)


def sequence_delta_rule(mixed, taps, g, beta, coordinates, valid, *, shards: int, key_heads: int, widths,
                        parts: Pieces, conv_dtype, rule, chunk_size: int,
                        output: norms.OutputNorm | None = None, z=None, weight=None, dtype=None,
                        substeps: int = 1):
    """A delta-rule mixer's conv and rule (`split_delta_rule`) on shards that split the rows, the sequence and
    the heads (`over_sequence`, the split dividing its `key_heads`): each of `parts`' channels of `mixed`
    `[B, S, C]` and of the conv's `taps` `[C, K]` an operand split by its heads, the queries', keys' and
    values' laid in turn on each shard, `g` and `beta` by theirs, the conv rounded to `conv_dtype`. `rule`
    takes its chunk here, `chunk_size` the layer's, bound once for the rule and its shards' transfers alike.
    Where a tensor axis held every head whole, each of its devices ran the whole mixer's conv and scan (row
    1437); each still runs its heads over its slice of the sequence whole. A mixer's gated norm (`output`,
    `recurrence.Hooks.output`, its gate `z` `[B, S, Hv, Dv]` and `weight` `[Dv]`, the output in `dtype`:
    `chunk_gated_delta_rule`'s) each shard's rule takes in its epilogue, as the unsplit layer's chunked op
    does, so each shard's launches are the unsplit layer's over its slice: the gate split as the values are,
    the weight every shard's, its gradient the shards' sum as the map's boundary sums a replicated
    operand's. A DeltaProduct's `substeps` keys, values and write gates a token, laid update-major (fla's
    `(n h d)`), are laid head-major for the split (`_head_major`), each head's updates on its shard."""
    edges = np.cumsum([width for width, _ in parts])[:-1]
    count = len(parts)
    rule = functools.partial(rule, chunk_size=chunk_size)
    pieces, held = jnp.split(mixed, edges, axis=-1), jnp.split(taps, edges, axis=0)
    # The queries a token's once, its keys' and values' pieces (and their taps) and write gates `substeps`.
    pieces = [piece if at == 0 else _head_major(piece, substeps, width)
              for at, (piece, width) in enumerate(zip(pieces, widths, strict=True))]
    held = [tap if at == 0 else _head_major(tap.T, substeps, width).T
            for at, (tap, width) in enumerate(zip(held, widths, strict=True))]
    beta = _head_major(beta, substeps, 1)

    def local(*operands):
        pieces, (g, beta, segments, starts, valid, z), (*held, weight) = (
            operands[:count], operands[count:count + 6], operands[count + 6:])
        # Each shard's heads of each part laid in turn, each part's width its own piece's.
        mine = tuple((piece.shape[-1], head) for piece, (_, head) in zip(pieces, parts, strict=True))
        epilogue = None if output is None else {'output': output, 'z': z, 'weight': weight, 'dtype': dtype}
        return split_delta_rule(jnp.concatenate(pieces, axis=-1), g, beta, segments, starts, valid,
                                jnp.concatenate(held, axis=0), widths=widths, parts=mine,
                                conv_dtype=conv_dtype, rule=rule, chunk_size=chunk_size, epilogue=epilogue,
                                substeps=substeps)

    tokens = (*pieces, g, beta, coordinates.segments, coordinates.starts, valid,
              None if output is None else z)
    # The pieces, `g`, `beta` and the norm's gate hold their heads at 2, the taps at 0.
    at = (dict.fromkeys((*range(count + 2), len(tokens) - 1), 2)
          | dict.fromkeys(range(len(tokens), len(tokens) + count), 0))
    return over_sequence(local, shards, tokens, (*held, None if output is None else weight),
                         heads=Heads(g.shape[2], key_heads, at))


def _masked_conv1d(x, kernel, valid, state=None, bias=None, segments=None, parts=None, dtype=None,
                   activation=True, each: bool = False):
    """Convolve real tokens without advancing a paused row's history.

    The j-th real token of a row reads the K-1 real tokens before it, whatever
    padding sits between, and an invalid slot neither reads nor advances the
    history. `cumsum(valid) - 1` indexes each real token in the row's stream,
    so one convolution over the gathered stream replaces S sequential windows.
    `segments` `[B, S]` makes each packed document convolve alone
    (`causal_conv1d`); the held `state` belongs to the first real token's
    document. Masking an ordinary convolution's input instead reads the zeros in
    a gap (5.0 off in fp32 on nine slots with holes at 2, 5 and 6). `parts` and `dtype` are
    `causal_conv1d`'s, applied to the real tokens' outputs; with `each`, the history after each token
    (`stream_histories`).
    """
    width = kernel.shape[-1] - 1
    valid = jnp.asarray(valid, bool)
    read = _stream(x, width, valid, state, segments, right_padded=False)
    rank, history = read.rank, stream_histories(read, width, valid) if each else read.history
    assert rank is not None, "a gapped row's stream gathers its real tokens"
    # The history in front carries the K-1 taps the first real token reads, so row width + j of the
    # convolution is the output of real token j.
    convolved = causal_conv1d(read.stream, kernel, activation, bias=bias, segments=read.owners,
                              dtype=at_least_fp32(x.dtype))[:, width:]
    # Each real token's output back at its slot, a padding slot's zero, laid as `x` lies (`gather_positions`).
    real = whole_along(valid, 1)
    output = gather_positions(convolved, jnp.where(real, rank, real.shape[1]), fill=0, like=x)
    return short_conv.conv_pieces(output, parts, x.dtype if dtype is None else dtype), history


def decode_gated_delta_rule(query, key, value, g, beta, state, active=None, *,
                            kernel: str | None = None):
    """`recurrent_gated_delta_rule` for one decode token `[B, 1, H, D]`
    through the recurrence's decode step (`dew.nn.kernels.recurrence.step`), which reads and writes
    the state once (CUDA, where no decode requirement turns the state down). A row `active`
    `[B]` marks False keeps its state untouched and outputs zeros. On a mesh
    the step runs per shard (`manual_map`), each shard's rows and heads with
    their state, as `fla_rule` runs: the kernel has no partitioning rule, and
    the state is most of a decode step's bytes."""
    work = jnp.float32
    query, key, value = (x[:, 0].astype(work) for x in (query, key, value))
    out, final = stepped_per_shard(STEP, state, query * key.shape[-1] ** -0.5, key, value,
                                   g[:, 0].astype(work), beta[:, 0].astype(work), active,
                                   kernel=kernel)
    return out[:, None], final


PER_HEAD = ('rate', 'skip')
"""A decode step's operands of a head, `[Hv]` (a rated decay's rate, the skip's `D`), each placed by its
heads (`stepped_per_shard`, `steps_per_shard`), every other a token's own."""


def stepped_per_shard(hooks: recurrence.Hooks, state: jax.Array, query: jax.Array, key: jax.Array,
                      value: jax.Array, log_decay: jax.Array | None, beta: jax.Array,
                      active: jax.Array | None, *, rate: jax.Array | None = None,
                      skip: jax.Array | None = None,
                      kernel: str | None = None) -> tuple[jax.Array, jax.Array]:
    """`recurrence.step`'s `(output [B, Hv, Dv], state')` of a decode token of `query`, `key`,
    `value` `[B, H, D]`, `log_decay` (`[B, Hv]` a head's, `[B, Hv, Dk]` a key dimension's, None under a
    rated decay) and `beta` `[B, Hv]` over its `state` `[B, Hv, Dk, Dv]`, a rated decay's `rate` and the
    skip's `skip` `[Hv]` where its hooks take them, run per shard (`manual_map`), each shard's rows and
    heads with their state: the launch has no partitioning rule, and the state is most of a decode step's
    bytes. A row `active` `[B]` marks False keeps its state."""
    rows, heads = grouped_heads((state.shape[0], 1, *value.shape[1:]), key.shape[1])
    three, two, memory = P(rows, heads, None), P(rows, heads), P(rows, heads, None, None)
    given = {name: operand for name, operand in (('query', query), ('key', key), ('value', value),
                                                  ('log_decay', log_decay), ('beta', beta), ('rate', rate),
                                                  ('skip', skip)) if operand is not None}
    specs = {name: (P(heads) if name in PER_HEAD else three if operand.ndim == 3 else two)
             for name, operand in given.items()}
    # The step's XLA reference the decode's portable arm (`portable`).
    stepped = functools.partial(recurrence.step, hooks, kernel=kernel)
    if active is None:
        def local_unmasked(held, given):
            out, _, final = portable(DELTA_DECODE, stepped, recurrence.Step(held, **given))
            return out, final

        return manual_map(local_unmasked, (memory, specs), (three, memory))(state, given)

    active = jnp.asarray(active, bool)

    def local(held, active, given):
        out, _, final = portable(DELTA_DECODE, stepped, recurrence.Step(held, active=active, **given))
        return out, final

    return manual_map(local, (memory, P(rows), specs), (three, memory))(state, active, given)


def steps_per_shard(hooks: recurrence.Hooks, state: jax.Array, given: dict[str, jax.Array],
                    active: jax.Array | None, *, last: bool, outputs: bool,
                    kernel: str | None = None) -> tuple[jax.Array | None, jax.Array]:
    """`recurrence.steps`' `(output [B, S, Hv, Dv] or None, state)` of a call's decode tokens, `given` the
    step's operands of each `[B, S, ...]` (its queries, keys and values, log decay and write gate) over
    `state` `[B, Hv, Dk, Dv]`, a row's token `active` `[B, S]` marks False idle: in one launch where it takes
    them (Rime's staged step, a verify's and a fold's), run per shard (`manual_map`) as `stepped_per_shard`
    runs a token; the state after the last token alone (`last`), else after each `[S, B, Hv, Dk, Dv]`; on
    the `kernel` the call's decode selector admitted (`recurrence.steps`)."""
    rows, heads = grouped_heads((state.shape[0], 1, *given['value'].shape[2:]), given['key'].shape[2])
    memory = P(rows, heads, None, None)
    operands = {**given, **({} if active is None else {'active': active})}
    # A token's own operands `[B, S, ...]` by its rows and heads; a head's (a rated decay's rate, the skip's
    # `D`) by its heads, as `stepped_per_shard` places them.
    specs = {name: P(heads) if name in PER_HEAD else
             P(rows, None, *((heads, *(None,) * (operand.ndim - 3)) if operand.ndim > 2 else ()))
             for name, operand in operands.items()}

    def local(held, operands):
        out, _, final = recurrence.steps(hooks, recurrence.Step(held, **operands), last=last, outputs=outputs,
                                         kernel=kernel)
        return out, final

    return manual_map(local, (memory, specs), (P(rows, None, heads, None),
                                               memory if last else P(None, rows, heads, None, None)))(
        state, operands)


STEP = recurrence.Hooks(decay='scalar')
"""The decode step between the layer's own conv and norm: the delta rule with one decay a head."""

KEY_STEP = recurrence.Hooks(decay='vector')
"""The decode step between Kimi delta attention's own conv and norm: the delta rule with a decay a key
dimension."""


@dataclasses.dataclass(frozen=True)
class FusedForm:
    """A layer's fused decode token as the decode selector plans it (`DecodeCase.fused`, `FusedToken.form`):
    its `hooks` (its conv, gates and gated norm), its conv's pieces' heads and widths (`heads`, `widths`, the
    queries', keys' and values' as `fused_token` takes them) and its width (`taps`), and the dtypes Rime's
    staged step reads of its call (`recurrence.call_shapes`): its streams', history's, taps' and conv bias'
    (None without one), its gate's and write gate's pre-activations' and its gated norm's gate's and weight's
    (each None where the token gives none), and its output's (`out`)."""

    hooks: recurrence.Hooks
    heads: tuple[int, int, int]
    widths: tuple[int, int, int]
    taps: int
    stream: np.dtype
    history: np.dtype
    taps_dtype: np.dtype
    bias: np.dtype | None
    gate: np.dtype | None
    beta: np.dtype | None
    z: np.dtype | None
    weight: np.dtype | None
    out: np.dtype


def decode_kernel(state: jax.Array | jax.ShapeDtypeStruct, *, groups: int, fused: FusedForm | None = None,
                  normed: bool = True, tokens: int = 1, io_dtype: Dtype | None = None,
                  hooks: recurrence.Hooks = STEP) -> str:
    """The kernel a decode token over `state` `[B, Hv, Dk, Dv]` runs on the target, as the decode selector
    reports it (`DELTA_DECODE`) of the state each shard steps (`stepped_per_shard`, `grouped_heads`: the
    value heads split whole where the split divides the `groups` they read, a delta rule's key heads or
    Mamba-2's B and C groups): a caller's fused token where it has its conv and gates for the fused step to
    take (`fused`, `FusedToken.form`), and a gated norm over a head with them (`normed`; Mamba2's norms its
    groups after the step), over its call's `tokens` (a staged call's, `kv_cache.staged`; a decode call's
    one)."""
    rows, heads = grouped_heads((state.shape[0], 1, state.shape[1], state.shape[-1]), groups)
    mesh = jax.sharding.get_abstract_mesh()
    rows, heads = (math.prod(mesh.shape[axis] for axis in mesh_axes(axes)) for axes in (rows, heads))
    shard = (state.shape[0] // rows, state.shape[1] // heads, *state.shape[2:])
    step_io = jnp.dtype(state.dtype) if io_dtype is None else jnp.dtype(io_dtype)
    return select(DELTA_DECODE, DecodeCase(shard, jnp.dtype(state.dtype), fused, normed, tokens,
                                           step_io, hooks)).kernel


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class FusedToken:
    """A delta rule layer's fused decode token (`fused_token`), its operands its fields: a callable of the
    call's tokens, the history and the state before them, and a staged call's record of what each of its
    tokens steps (`FusedSteps`), which a commit folds a row's accepted tokens from (row 19341)."""

    hooks: recurrence.Hooks = dataclasses.field(metadata={"static": True})
    taps: jax.Array
    per_row: dict
    per_head: dict
    weight: jax.Array | None
    valid: jax.Array | None
    starts: jax.Array | None
    conv_bias: jax.Array | None
    heads: tuple[int, int, int] = dataclasses.field(metadata={"static": True})
    widths: tuple[int, int, int] = dataclasses.field(metadata={"static": True})
    dtype: jnp.dtype | None = dataclasses.field(metadata={"static": True})
    several: bool = dataclasses.field(metadata={"static": True})

    def form(self, stream, history) -> FusedForm:
        """The token as the decode selector plans it (`FusedForm`), its tokens' streams in `stream` and its
        conv's history in `history`, its output in its `dtype` (at least fp32 of the streams' where None)."""
        def dtype_of(x):
            return None if x is None else jnp.dtype(x.dtype)

        stream = jnp.dtype(stream)
        return FusedForm(self.hooks, self.heads, self.widths, self.taps.shape[-1], stream, jnp.dtype(history),
                         jnp.dtype(self.taps.dtype), dtype_of(self.conv_bias),
                         dtype_of(self.per_row.get('gate')), dtype_of(self.per_row.get('beta')),
                         dtype_of(self.per_row.get('z')), dtype_of(self.weight),
                         at_least_fp32(stream) if self.dtype is None else self.dtype)

    def __call__(self, mixed, history, held, *, last: bool = False, kept: jax.Array | None = None,
                 outputs: bool = True):
        """`(output [B, S, ...], history, state)` of the tokens of `mixed` from `history` and `held`: the
        history and state after each token, a leading axis of them, or after the last alone where `last`; a
        row's tokens past its first `kept` `[B]` idle, as a padding token is; the output None without
        `outputs` (a fold of a row's accepted tokens, which reads none)."""
        hooks, heads, widths = self.hooks, self.heads, self.widths
        batch, count, value_heads = next(iter(self.per_row.values())).shape[:3]
        P, several = jax.sharding.PartitionSpec, self.several
        rows, split = grouped_heads((batch, 1, value_heads, widths[2]), heads[0])
        # A token's own operands' leading axes, and those of what it leaves.
        lead = (rows, None) if several else (rows,)
        left = (None, rows) if several and not last else (rows,)
        mesh = jax.sharding.get_abstract_mesh()
        shards = math.prod(mesh.shape[axis] for axis in mesh_axes(split))
        # Each channel's place in the shards' order: by shard, then piece in the conv's order, then the
        # piece's heads there.
        shapes = dict(zip('qkv', zip(heads, widths, strict=True), strict=True))
        assert hooks.conv is not None, "a fused token's hooks take its conv, the step's prologue"
        pieces = [shapes[name] for name in hooks.conv.order]
        first = np.cumsum([0, *(h * w for h, w in pieces)])
        order = np.concatenate([first[i] + np.arange(shard * h * w // shards, (shard + 1) * h * w // shards)
                                for shard in range(shards) for i, (h, w) in enumerate(pieces)])
        inverse = np.argsort(order)

        def own(x):
            return x if several else x[:, 0]

        valid = jnp.ones((batch, count), bool) if self.valid is None else jnp.asarray(self.valid, bool)
        if kept is not None:
            valid = valid & (jnp.arange(count) < kept[:, None])
        active = own(valid)
        per_token = {name: own(x) for name, x in self.per_row.items()}
        names = (*per_token, *self.per_head)

        def ordered(x, axis):
            return x if shards == 1 else jnp.take(x, order, axis=axis)

        out_dtype = at_least_fp32(mixed.dtype) if self.dtype is None else self.dtype
        if self.starts is not None:
            fresh = jnp.asarray(self.starts, bool)[:, 0]
            held = jnp.where(fresh[:, None, None, None], jnp.zeros((), held.dtype), held)
            history = jnp.where(fresh[:, None, None], jnp.zeros((), history.dtype), history)

        extras = {**({} if self.weight is None else {'weight': (self.weight, P())}),
                  **({} if self.conv_bias is None else {'conv_bias': (ordered(self.conv_bias, 0), P(split))})}

        def local(token, history, taps, state, active, *values):
            given = dict(zip((*extras, *names), values, strict=True))
            stepped = (functools.partial(recurrence.steps, last=last, outputs=outputs) if several
                       else recurrence.step)
            out, moved, state = stepped(hooks, recurrence.Step(
                state, token=token, held=history, taps=taps, active=active, **given), dtype=out_dtype)
            assert moved is not None, 'a step with a conv moves its history'
            return out, moved, state

        specs = (P(*lead, split), P(rows, None, split), P(split, None), P(rows, split, None, None), P(*lead),
                 *(spec for _, spec in extras.values()),
                 *(P(*lead, split, *(None,) * (x.ndim - len(lead) - 1)) for x in per_token.values()),
                 *(P(split) for _ in self.per_head))
        out, history, state = manual_map(local, specs, (
            P(*lead, split, None), P(*left, None, split), P(*left, split, None, None)))(
            ordered(own(mixed), -1), ordered(history, 2), ordered(short_conv.tap_rows(self.taps), 0), held,
            active,
            *(value for value, _ in extras.values()), *per_token.values(), *self.per_head.values())
        history = history if shards == 1 else jnp.take(history, inverse, axis=-1)
        return None if out is None else out.reshape(batch, count, -1), history, state


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class SteppedToken:
    """A recurrent layer's decode tokens on its decode step between its own conv and norm (the decode
    selector's 'rime', `DELTA_DECODE`): `held_scan`'s `token` as `FusedToken` is, its operands its fields. The
    conv runs over the held history beside the step (`held_conv1d`, its `parts` the conv's pieces, a delta
    rule's queries and keys l2-normalized, with its `conv_bias` where it has one), then a staged call's
    tokens (`several`, a verify's, a fold's) step in one call of the step (`recurrence.steps`: Rime's staged
    launch where it takes them, `steps_per_shard`), a lone token on the named `kernel`
    (`stepped_per_shard`). The readout returns in the conv's dtype before the layer gates it. The state
    keeps the step's precision. A commit folds a row's
    accepted tokens in one launch (`FusedSteps`), as the fused token's.

    The conv's pieces, `heads` and `widths` in its order, are the step's operands `pieces` names: a delta
    rule's queries, keys and values, its queries scaled by the root of their width (`scaled`) and its
    queries and keys repeated to the value heads; Mamba-2's x, B and C (values, keys, queries), unscaled,
    its B and C read by their groups (`grouped`). `per_row` are the step's operands of a token `[B, S, Hv,
    ...]` (a delta rule's log decay and write gate, Mamba-2's step), `per_head` a head's `[Hv]` (Mamba-2's
    rated decay's rate and skip's `D`)."""

    hooks: recurrence.Hooks = dataclasses.field(metadata={"static": True})
    taps: jax.Array
    per_row: dict
    valid: jax.Array | None
    starts: jax.Array | None
    parts: tuple = dataclasses.field(metadata={"static": True})
    heads: tuple[int, int, int] = dataclasses.field(metadata={"static": True})
    widths: tuple[int, int, int] = dataclasses.field(metadata={"static": True})
    dtype: jnp.dtype = dataclasses.field(metadata={"static": True})
    several: bool = dataclasses.field(metadata={"static": True})
    kernel: str = dataclasses.field(metadata={"static": True})
    per_head: dict = dataclasses.field(default_factory=dict)
    conv_bias: jax.Array | None = None
    pieces: tuple[str, str, str] = dataclasses.field(default=('query', 'key', 'value'),
                                                     metadata={"static": True})
    scaled: bool = dataclasses.field(default=True, metadata={"static": True})
    grouped: bool = dataclasses.field(default=False, metadata={"static": True})

    def __call__(self, mixed, history, held, *, last: bool = False, kept: jax.Array | None = None,
                 outputs: bool = True):
        """`(output [B, S, Hv Dv], history, state)` of the tokens of `mixed` from `history` and `held`, as
        `FusedToken`'s: the history and state after each token, a leading axis of them, or after the last
        alone where `last`; a row's tokens past its first `kept` `[B]` idle, as a padding token is; the
        output None without `outputs`."""
        batch, count = mixed.shape[:2]
        valid = self.valid
        if kept is not None:
            valid = (jnp.ones((batch, count), bool) if valid is None else jnp.asarray(valid, bool)) & (
                jnp.arange(count) < kept[:, None])
        if self.starts is not None:
            fresh = jnp.asarray(self.starts, bool)[:, 0]
            held = jnp.where(fresh[:, None, None, None], jnp.zeros((), held.dtype), held)
            history = jnp.where(fresh[:, None, None], jnp.zeros((), history.dtype), history)
        # The conv's pieces, each its own (`causal_conv1d`'s `parts`), the step's operands they name.
        convolved, moved = held_conv1d(mixed, self.taps, valid, history.astype(mixed.dtype),
                                       bias=self.conv_bias, parts=self.parts, dtype=self.dtype,
                                       each=self.several and not last)
        named = {name: jnp.asarray(part).reshape(batch, count, heads, width) for name, part, heads, width
                 in zip(self.pieces, convolved, self.heads, self.widths, strict=True)}
        query, key, value = named['query'], named['key'], named['value']
        if not self.grouped:
            query, key = (repeat_kv_heads(x, value.shape[2]) for x in (query, key))
        work = at_least_fp32(value.dtype)
        scale = query.shape[-1] ** -0.5 if self.scaled else 1.0
        given: dict[str, jax.Array] = {
            'query': query.astype(work) * scale, 'key': key.astype(work), 'value': value.astype(work),
            **{name: x.astype(work) for name, x in self.per_row.items()}}
        per_head = {name: x.astype(work) for name, x in self.per_head.items()}
        active = None if valid is None else jnp.asarray(valid, bool)
        if self.several:
            out, state = steps_per_shard(self.hooks, held, {**given, **per_head}, active, last=last,
                                         outputs=outputs, kernel=self.kernel)
        else:
            one = {name: x[:, 0] for name, x in given.items()}
            out, state = stepped_per_shard(self.hooks, held, one['query'], one['key'], one['value'],
                                           one.get('log_decay'), one['beta'],
                                           None if active is None else active[:, 0], kernel=self.kernel,
                                           **per_head)
            out = out[:, None]
        return None if out is None else out.astype(self.dtype).reshape(batch, count, -1), moved, state


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class FusedSteps:
    """A staged call's tokens as its token kernel took them (`FusedToken`, `SteppedToken`; `mixed` their
    conv's input), kept in
    its `STAGED` collection in place of the history and the state after each token
    (`staged_steps.kept_steps`): those a row keeps after its accepted tokens are one launch from what it held
    before them, the state written once and no output (`folded`), where the state after each of the call's
    tokens was written and one kept (row 19341)."""

    token: FusedToken | SteppedToken
    mixed: jax.Array

    @property
    def fed(self) -> jax.Array:
        """Each row's count of the tokens it fed the call (`[..., B]`), its valid ones."""
        if self.token.valid is None:
            return jnp.asarray(self.mixed.shape[-2])
        return jnp.sum(self.token.valid, axis=-1)

    def folded(self, leaves: tuple[jax.Array, ...], kept: jax.Array) -> tuple[jax.Array, ...]:
        """The history and the state (`leaves`, in that order) each row holds after its first `kept` `[rows]`
        tokens, from those it held before the call, in their dtypes."""
        history, state = leaves
        _, moved, final = self.token(self.mixed, history, state, last=True, kept=kept, outputs=False)
        return moved.astype(history.dtype), final.astype(state.dtype)


def fused_token(hooks: recurrence.Hooks, taps, *, heads: tuple[int, int, int], widths: tuple[int, int, int],
                per_row: dict, per_head: dict, weight: Callable[[], jax.Array] | None, valid, dtype=None,
                starts=None, conv_bias=None) -> FusedToken:
    """A delta rule layer's decode token whole in one launch (`recurrence.step` under `hooks`: its conv over
    the held history, gates, update and gated norm), or a staged call's every token (`kv_cache.staged`,
    `recurrence.steps`), the history and state after each a leading axis of them, or after the last alone
    (`FusedToken`'s `last`): `held_scan`'s `token`, each shard's rows and heads on their own (`manual_map`),
    as `decode_gated_delta_rule` places them. The conv's channels are the queries', keys' and values'
    (`heads` and `widths` each) in the conv's order (`recurrence.Conv.order`); a mesh splitting the heads
    holds them by shard, so they are reordered so each shard's slice is its heads' pieces in turn, and back
    after. `per_row` are the step's operands of a token and value head (`[B, S, Hv, ...]`), `per_head` a
    value head's (`[Hv]`), `weight()` the gated norm's (None without one), `conv_bias` the conv's bias `[C]`
    where it has one; `dtype` the output's, at least fp32 of the projections' where None. A row `starts`
    marks enters a zero memory and history: a new document's token."""
    assert hooks.conv is not None, "a fused token's hooks take its conv, the step's prologue"
    return FusedToken(hooks, taps, per_row, per_head, None if weight is None else weight(), valid, starts,
                      conv_bias, heads=heads, widths=widths,
                      dtype=None if dtype is None else jnp.dtype(dtype), several=is_staged())


def decode_step(hooks: recurrence.Hooks, state: jax.Array, query: jax.Array, key: jax.Array,
                value: jax.Array, log_decay: jax.Array | None, beta: jax.Array,
                active: jax.Array | None, *, rate: jax.Array | None = None,
                skip: jax.Array | None = None) -> tuple[jax.Array, jax.Array]:
    """A decode token's `(output, state')` through the shared recurrence, its operands as
    `stepped_per_shard` takes them: the step kernel per shard where `decode_kernel` picks it, else the
    portable step (`recurrence.step_reference`) in the operands' own precision, which the compiler
    partitions. Streams of one dtype step in it; mixed streams in the step's working dtype, the value's and
    the state's at least fp32 (`recurrence.step_reference`'s), the dtype the selector prices; the output in
    the value's dtype either way."""
    returned = value.dtype
    mixed = len({query.dtype, key.dtype, value.dtype}) > 1
    work = at_least_fp32(jnp.promote_types(value.dtype, state.dtype)) if mixed else value.dtype
    query, key, value = (x.astype(work) for x in (query, key, value))
    chosen = decode_kernel(state, groups=key.shape[1], io_dtype=work, hooks=hooks)
    if chosen == 'rime':
        out, final = stepped_per_shard(hooks, state, query, key, value, log_decay, beta, active, rate=rate,
                                       skip=skip, kernel=chosen)
    else:
        out, _, final = recurrence.step_reference(hooks, recurrence.Step(
            state, query=query, key=key, value=value, log_decay=log_decay, beta=beta, active=active,
            rate=rate, skip=skip))
    return out.astype(returned), final


def decode_delta_rule(query, key, value, g, beta, state=None, *, starts=None):
    """`recurrent_delta_rule` for one decode token `[B, 1, H, D]` of a decay a key dimension `g`
    `[B, 1, H, Dk]` (Kimi delta attention's), through the recurrence's decode step (`decode_step`): the step
    kernel where the decode selector gives it (`DELTA_DECODE`), the state read and written once, else the
    portable step; a row `starts` marks enters a zero memory. Returns the output `[B, 1, H, Dv]` and the
    state in the operands' dtype, fp32 at least: a float64 run's cached decode in float64, as
    `recurrent_delta_rule`'s was (Kimi K3's recorded float64 truth)."""
    work = at_least_fp32(jnp.result_type(query, key, value))
    query, key, value = (x[:, 0].astype(work) for x in (query, key, value))
    if state is None:
        state = jnp.zeros((*value.shape[:2], key.shape[-1], value.shape[-1]), work)
    state = jnp.asarray(state, work)
    if starts is not None:
        state = jnp.where(jnp.asarray(starts, bool)[:, 0, None, None, None], jnp.zeros((), work), state)
    out, final = decode_step(KEY_STEP, state, query * key.shape[-1] ** -0.5, key, value,
                             g[:, 0].astype(work), beta[:, 0].astype(work), None)
    return out[:, None], final


_F32_DTYPE = np.dtype(np.float32)


@dataclasses.dataclass(frozen=True)
class DecodeCase:
    """A decode token as the decode selector reads it (`DELTA_DECODE`): its state's
    `[rows, heads, Dk, Dv]` `shape` on a shard (`decode_kernel`) and `dtype`, the caller's fused token where
    it has a conv, gates and a gated norm for Rime's staged step to take with the update (`fused`,
    `FusedForm`), whether its norm reads a head whole (`normed`), over its call's `tokens`, the step's
    streams' `io_dtype`, and its recurrence `hooks`."""

    shape: tuple[int, ...]
    dtype: np.dtype
    fused: FusedForm | None = None
    normed: bool = True
    tokens: int = 1
    io_dtype: np.dtype = _F32_DTYPE
    hooks: recurrence.Hooks = STEP


def _rime_decode_declined(case: DecodeCase, sm: str) -> str | None:
    """A verify takes one staged launch. A single token can also use the plain step."""
    state = jax.ShapeDtypeStruct(case.shape, case.dtype)
    call = recurrence.call_shapes(case.hooks, state, case.io_dtype, tokens=case.tokens)
    staged = recurrence.rime_staged_declined(case.hooks, call, None, sm, last=True)
    if staged is None or case.tokens != 1:
        return staged
    step = recurrence.rime_step_declined(case.hooks, case.shape, case.dtype, case.io_dtype, sm)
    return None if step is None else f"staged step ({staged}), single step ({step})"


def _rime_fused_declined(case: DecodeCase, sm: str) -> str | None:
    """Why Rime's staged step does not take the caller's fused token (`case.fused`) on the shard of `case`;
    None where it does: its conv over the held history, its gates, the update and its gated norm in one
    launch, a call of several tokens keeping each token's state (a verify's), a call of one its last; the
    staged step's admission reads the run's target `sm` itself (`recurrence.rime_staged_declined`)."""
    form = case.fused
    assert form is not None and form.hooks.conv is not None, "a fused token's hooks take its conv"
    rows, value_heads, _, value_width = case.shape
    key_heads = form.heads[0] * value_heads // form.heads[2]
    pieces = {'q': key_heads * form.widths[0], 'k': key_heads * form.widths[1],
              'v': value_heads * form.widths[2]}
    channels = sum(pieces[name] for name in form.hooks.conv.order)
    token = (rows, case.tokens)

    def shaped(shape, dtype):
        return None if dtype is None else jax.ShapeDtypeStruct(shape, dtype)

    struct = jax.ShapeDtypeStruct
    call = recurrence.call_shapes(
        form.hooks, struct(case.shape, case.dtype), form.stream, tokens=case.tokens,
        token=struct((*token, channels), form.stream),
        held=struct((rows, form.taps - 1, channels), form.history),
        taps=struct((channels, form.taps), form.taps_dtype), conv_bias=shaped((channels,), form.bias),
        z=shaped((*token, value_heads, value_width), form.z), weight=shaped((value_width,), form.weight),
        active=struct(token, jnp.bool_), gate=shaped((*token, value_heads), form.gate),
        beta=shaped((*token, value_heads), form.beta))
    return recurrence.rime_staged_declined(form.hooks, call, form.out, sm, last=case.tokens == 1)


def _decode_preferred(case: DecodeCase) -> str:
    """A fused norm assigns a whole value head to a program. A call's one token hides the extra conv and gate
    work in an underfilled wave, by the local state shape; a call of several (a staged verify's) steps them
    all in one launch with its conv and norm (`recurrence.steps`), each state read and written once a call
    where the step reads and writes it once a token, whatever the waves its heads fill (row 19394); otherwise
    Rime's step between the caller's own conv and norm."""
    rows, heads, _, _ = case.shape
    if case.fused is not None and case.normed:
        sms = generation.gpu_target().multiprocessors
        if case.tokens > 1 or (sms and rows * heads <= sms):
            return 'fused'
    return 'rime'


RIME_DECODE = _rime_rows.rime_kernel((), _rime_decode_declined, "recurrence step")

FUSED_DECODE = _rime_rows.rime_kernel(
    (Requirement('unfused', lambda case: case.fused is not None,
                 "the caller has no conv, gates or gated norm for the fused step to take; its token runs the "
                 "step alone", row=INHERENT, kind='handoff'),),
    _rime_fused_declined, "recurrence staged step", name='fused')

DELTA_DECODE: Op[DecodeCase] = Op(Choice.DELTA_DECODE, (
    FUSED_DECODE, RIME_DECODE, Kernel('xla', (), generic=True, portable=True)), _decode_preferred,
    named_from={(Choice.GATED_DELTA_RULE, 'xla'): 'xla'})
"""The decode selector of both recurrence callers (a gated delta net's layer, `decode_step`'s), by what each
kernel takes (no table of GPUs): the fused step (Rime's staged step with the layer's conv, gates and norm,
`FusedToken`) within one wave or over a staged call's tokens; Rime's step (`recurrence.step` alone,
`decode_gated_delta_rule`) between a caller's own conv and norm when its heads fill several waves; or the
portable recurrence where a caller names the rule's math (`generation.chosen`), so a reference decodes
unfused, else ('xla') where a kernel the token does not take hands it to the next. Both kernels update the
state in place and take their derivatives from the portable step (`recurrence.step`)."""


def recurrent_gated_delta_rule(query, key, value, g, beta, state=None):
    """`torch_recurrent_gated_delta_rule` (modeling_qwen3_next.py:456-506):
    the delta rule with one log decay per head, `g` `[B, S, H]`."""
    from .kernels.recurrence_chunk import recurrent_delta_rule

    return recurrent_delta_rule(query, key, value, g[..., None], beta, state)


# The projected width of the keys, values and the gate is the delta net's own
# ("linear"); the output projection is the width every mixer projects back
# into the model, which the table already calls "attention".
GATED_DELTA_AXES: dict[str, LogicalAxes] = {
    "in_proj_qkv": ("embed", "linear"),
    "in_proj_z": ("embed", "linear"),
    "in_proj_b": ("embed", "kv"),
    "in_proj_a": ("embed", "kv"),
    # Qwen3-Next's checkpoint fuses the same projections (`fused_in_proj`).
    "in_proj_qkvz": ("embed", "linear"),
    "in_proj_ba": ("embed", "kv"),
    "in_proj_all": ("embed", "linear"),
    "out_proj": ("attention", "embed"),
}
"""The logical axes of Gated DeltaNet's projections, by name, as it declares them where it makes them."""


class GatedDeltaNet(nn.Module):
    """The token mixer of a linear_attention layer.

    Projects into q, k, v, z, b and a, runs the causal conv over qkv, applies
    the gated delta rule (chunked in training, recurrent when decoding) and
    gates the output with the reference's RMSNormGated: norm, then silu(z), or
    sigmoid(z) where qwen4_exp's output_gate_type says. `num_v_heads //
    num_k_heads` value heads share a key head (`repeat_interleave`).

    The decode state is `recurrent_state` [B, H, Dk, Dv] and `conv_state`
    [B, K-1, D] in the `cache` collection. A bfloat16 model holds its
    recurrent state in bfloat16, as vLLM does, rounded stochastically after
    each decode token (`recurrence.round_to_bf16`): rounding to nearest
    holds a slowly decaying state where it is, and its error grew tenfold
    over 1024 tokens. Any other model holds fp32, as does one asked for more
    than the default matmul precision (`matmul_precision` "highest", as its
    vocabulary head stays fp32), and the rule always runs in fp32
    (docs/performance.md, "The hybrid's bf16 state"). The conv state
    crosses from prefill to decode so a continuation sees the last K-1 real
    columns. Parameter names are the checkpoint's (`conv1d/weight` the `[D, 1, K]` taps, `A_log` and
    `dt_bias` `[Hv]`). `fused_in_proj` keeps Qwen3-Next's two fused leaves,
    `in_proj_qkvz` and `in_proj_ba`, split per key-head row group as
    `fix_query_key_value_ordering` does (modeling_qwen3_next.py:540-586).
    `householders` above one makes it fla's gated DeltaProduct (fla/layers/gated_deltaproduct.py at
    413ad2c): each token writes that many keys, values and write gates in turn, its one query reading the
    memory after the last and its decay taken before the first (`recurrence.Hooks.substeps`), its
    projections and conv that much wider over the keys and values.
    """

    # A call over forks and a server's mixed call (`dew.nn.kv_cache.AdmittedRows`), each row its own state.
    reads: ClassVar[frozenset[str]] = frozenset({"forks", "admitted"})
    """Of the call's `MIXING` fields (`dew.nn.inputs.MixerCall`), the documents that continue another
    (`dew.layout.Forks`), each read from the memory and the conv history its parent leaves (`forked_conv`,
    `forked_scan`); no mask, runs or bias, which a recurrence reading every earlier token of its document
    has no way to narrow."""

    emb_features: int
    num_k_heads: int
    num_v_heads: int
    head_k_dim: int
    head_v_dim: int
    conv_kernel: int = 4
    chunk_size: int = CHUNK_SIZE
    norm_eps: float = 1e-6
    gate_activation: str = 'silu'  # the norm's gate: 'silu' | 'sigmoid', qwen4_exp's output_gate_type
    fused_in_proj: bool = False
    householders: int = 1
    dtype: Dtype | None = None
    precision: PrecisionLike = None

    @property
    def key_features(self) -> int:
        return self.num_k_heads * self.head_k_dim

    @property
    def value_features(self) -> int:
        return self.num_v_heads * self.head_v_dim

    @property
    def conv_features(self) -> int:
        return self.key_features + self.householders * (self.key_features + self.value_features)

    @property
    def per_v(self) -> int:
        return self.num_v_heads // self.num_k_heads

    @nn.nowrap
    def model_flops(self, lengths) -> float:
        """Learned maps, conv and algorithm-independent recurrent rule (`delta_flops`: a prediction, a write
        and a read, a third each; a token's prediction and write once an update, `householders`)."""
        rule = delta_flops(lengths, self.num_v_heads, self.head_k_dim, self.head_v_dim)
        return self.parameter_flops(lengths) + rule * (2 * self.householders + 1) / 3

    @nn.nowrap
    def parameter_flops(self, lengths) -> float:
        """Frozen learned maps/conv, excluding the nonparameter state contractions."""
        return (sum(projection_flops(lengths, *shape) for shape in self.projections().values())
                + conv_flops(lengths, self.conv_features, self.conv_features,
                             self.conv_kernel, groups=self.conv_features))

    @nn.nowrap
    def projections(self) -> dict[str, tuple[int, int]]:
        """The delta net's maps as `{name: (inputs, outputs)}`: the
        reference's four input projections or Qwen3-Next's two fused ones,
        and the map back to the residual. Setup builds them and the count
        reads them."""
        if self.fused_in_proj:
            widths = {'in_proj_qkvz': 2 * self.key_features + 2 * self.value_features,
                      'in_proj_ba': 2 * self.num_v_heads}
        else:
            widths = {'in_proj_qkv': self.conv_features, 'in_proj_z': self.value_features,
                      'in_proj_b': self.householders * self.num_v_heads, 'in_proj_a': self.num_v_heads}
        return {**{name: (self.emb_features, width) for name, width in widths.items()},
                'out_proj': (self.value_features, self.emb_features)}

    @nn.nowrap
    def _input_group(self) -> ProjectionGroup:
        projections = self.projections()
        inputs = tuple(name for name in projections if name != 'out_proj')
        return ProjectionGroup.of(tuple(self.path), 'in_proj_all', inputs, projections)

    def projection_groups(self) -> tuple[ProjectionGroup, ...]:
        """Pack the input maps in the checkpoint's order when their placements agree."""
        group = self._input_group()
        return (group,) if group.held(self.variables.get('params', {})) else ()

    def setup(self):
        if self.num_v_heads % self.num_k_heads:
            raise ValueError(
                f"num_v_heads ({self.num_v_heads}) must be a multiple of "
                f"num_k_heads ({self.num_k_heads})")
        if self.householders < 1 or (self.householders > 1 and self.fused_in_proj):
            raise ValueError(f"householders is a token's updates, at least one, over the four input "
                             f"projections (fused_in_proj False), not {self.householders} with "
                             f"fused_in_proj={self.fused_in_proj}")
        if self.gate_activation not in ('silu', 'sigmoid'):
            raise ValueError(
                "gate_activation must be 'silu' or 'sigmoid' (the reference's "
                f"output_gate_type), got {self.gate_activation!r}")
        dense = functools.partial(
            Dense, use_bias=False, dtype=self.dtype, precision=self.precision,
            dot_general=float32_dot_general)
        maps = self.projections()
        if holds_group(self, 'in_proj_all'):
            group = self._input_group()
            maps = {group.packed: (self.emb_features, sum(group.widths)), 'out_proj': maps['out_proj']}
        for name, (_, outputs) in maps.items():
            setattr(self, name, dense(outputs, name=name, kernel_axes=GATED_DELTA_AXES[name]))
        self.conv1d = DepthwiseConv1d(features=self.conv_features,
                                       kernel=self.conv_kernel, name='conv1d')
        self.A_log = self.param('A_log', nn.initializers.constant(0.0),
                                (self.num_v_heads,), jnp.float32)
        self.dt_bias = self.param('dt_bias', nn.initializers.ones,
                                  (self.num_v_heads,), jnp.float32)
        self.norm = RMSNormGated(epsilon=self.norm_eps, activation=self.gate_activation,
                                 dtype=self.dtype, name='norm')

    def _scan(self, convolved, *, starts, valid, held, sides, hooks: recurrence.Hooks, widths, wide,
              stepped: str | None, normed_dtype, firsts, max_segments: int, weight: dict, forked=None):
        """The rule after the conv (`held_scan`'s `scan`): the convolved queries, keys and values `[B, S,
        ...]` (`widths` a head's each) from the state `held`, in `wide`, each token's gates and, where its
        epilogue norms the output (`hooks`), its output gate, its own (`sides`), and the norm's `weight`. A
        call of several tokens or over forks runs the chunked op (`chunk`), its padded tokens keeping the
        memory (`valid`), its documents from `starts` and their `firsts` or a forked call's table (`forked`);
        one token a row steps the recurrence, on the stepped kernel where `stepped`, its bf16 state rounded
        as vLLM's; a DeltaProduct's (`householders`) on the step's reference (`_updates_token`)."""
        from .kernels.recurrence_chunk import Chunk, chunk

        query, key, value = (self._split_heads(part, width)
                             for part, width in zip(convolved, widths, strict=True))
        state = None if held is None else held.astype(wide)
        if self.householders > 1 and query.shape[1] == 1 and forked is None:
            return self._updates_token(query, key, value, sides, held, valid, hooks, wide)
        if query.shape[1] > 1 or forked is not None:
            # fla's layer hands its rule the projections' dtype, the queries and keys on their own heads and
            # the gates beside them; a DeltaProduct's updates in turn, the chunked op's tokens, its log decay
            # and write gates the layer's formed (`recurrence.Hooks.substeps`).
            if self.householders > 1:
                key, value, beta = (self._updates(x, axis=1) for x in (key, value, sides['beta']))
                gates = {'log_decay': sides['g'].astype(wide), 'beta': beta.astype(wide)}
            else:
                gates = {'gate': sides['a'].astype(wide), 'log_a': self.A_log.astype(wide),
                         'bias': self.dt_bias.astype(wide), 'beta': sides['b'].astype(wide)}
            return chunk(hooks, Chunk(
                query, key, value, **gates, state=state, starts=starts,
                firsts=firsts if forked is None else None, valid=valid, **weight,
                **({} if forked is None else forked._asdict()),
                **({'z': sides['z']} if 'z' in sides else {})),
                chunk_size=self.chunk_size, max_segments=max_segments, dtype=normed_dtype)
        # One key head serves `per_v` value heads, the reference's `repeat_interleave`.
        query, key = (repeat_kv_heads(x, self.num_v_heads) for x in (query, key))
        if stepped is not None and held is not None:
            return decode_gated_delta_rule(query, key, value, sides['g'], sides['beta'], held,
                                           None if valid is None else valid[:, 0], kernel=stepped)
        out, final = recurrent_gated_delta_rule(query, key, value, sides['g'], sides['beta'], state)
        if held is not None and held.dtype == jnp.bfloat16:
            final = recurrence.round_to_bf16(final, key[:, 0].astype(wide), value[:, 0].astype(wide))
        return out, final

    def _split_heads(self, mixed, last_dim: int):
        return mixed.reshape(*mixed.shape[:-1], -1, last_dim)  # [B, S, H, D]

    def _updates(self, x, *, axis: int):
        """A token's `householders` updates of `x` `[B, S, m H, ...]`, projected update-major (fla's
        `(n h d)`), laid on `axis`: in turn on the tokens' (1, `[B, S m, H, ...]`), else on an axis of
        their own after them (2, `[B, S, m, H, ...]`)."""
        m = self.householders
        apart = x.reshape(*x.shape[:2], m, x.shape[2] // m, *x.shape[3:])
        return apart.reshape(x.shape[0], x.shape[1] * m, *apart.shape[3:]) if axis == 1 else apart

    def _updates_token(self, query, key, value, sides, held, valid, hooks: recurrence.Hooks, wide):
        """A DeltaProduct's decode token (`householders` above one): its updates on an axis of their own on
        the step's reference (`recurrence.step`, `Hooks.substeps`), its log decay and write gates the ones
        the layer formed (`sides`), the decay taken at the first update alone, the state held as it is
        stored (a fresh row's zeros where none is held). `(output [B, 1, Hv, Dv], final state)`."""
        key, value, beta = (self._updates(x, axis=2)[:, 0] for x in (key, value, sides['beta']))
        if held is None:
            held = jnp.zeros((query.shape[0], self.num_v_heads, self.head_k_dim, self.head_v_dim), wide)
        out, _, final = recurrence.step(hooks, recurrence.Step(
            held, query=query[:, 0], key=key, value=value, log_decay=sides['g'][:, 0], beta=beta,
            active=None if valid is None else valid[:, 0]))
        return out[:, None], final

    def _gates_apart(self, x, group: ProjectionGroup) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        """The packed input maps' outputs where `delta_gates='apart'` names each gate's own product: the
        gates' columns of `in_proj_all` each multiplied alone and the queries, keys, values and z in one
        product (`dense.column_product`), as the unpacked layer runs them. A wrapper owning the packed
        product (an adapter, a quantization) leaves no column product to take, which is refused."""
        qkv, z, *gates = group.widths
        spans = ((0, qkv + z), *((start, start + width) for start, width in
                                 zip(np.cumsum((qkv + z, *gates[:-1])).tolist(), gates, strict=True)))
        products = [column_product(self.in_proj_all, x, (span,)) for span in spans]
        taken = [product for product in products if product is not None]
        if len(taken) != len(products):
            raise ValueError(f"{'/'.join(self.path)}: delta_gates='apart' names each gate's own product, and "
                             "a wrapper multiplies this layer's packed in_proj_all whole; serve its maps "
                             "unpacked or name no delta_gates kernel")
        rest, *gated = taken
        mixed, z = jnp.split(
            checkpoint_name(constrain(rest, RESIDUAL), Residual.DELTA_IN_PROJ), [qkv], axis=-1)
        b, a = (checkpoint_name(constrain(gate, HEADS[:3]), Residual.DELTA_IN_PROJ) for gate in gated)
        return mixed, z, b, a

    def _project(self, x):
        """(mixed, z, b, a) of `x`: the conv's input `[B, S, conv_features]`, the
        queries, keys and values flat over heads in that order, z
        `[B, S, Hv*Dv]`, b `[B, S, householders * Hv]` and a `[B, S, Hv]`.

        Each projection keeps its rows where the batch axes put them, as the
        rule's `manual_map` takes them: q, k, v and z with their width whole,
        which no rule splits, and b and a with their heads where the tensor
        axis splits the kernels'. Unplaced, an fsdp mesh ran the layer
        head-split with every row gathered to every device (docs/performance.md).
        Where the generation's row joins b and a (`dew.nn.joined`, 'delta_gates'),
        they are one GEMM, each head's two gates side by side so a tensor split
        of the heads keeps both: two narrow GEMMs of a head's width run at a few
        percent of the device."""
        B, S, _ = x.shape

        def projected(dense, axes=RESIDUAL):
            # Each output named (`Residual.DELTA_IN_PROJ`), which a rung keeps rather than recompute the GEMM.
            return checkpoint_name(constrain(dense(x), axes), Residual.DELTA_IN_PROJ)

        if holds_group(self, 'in_proj_all'):
            group = self._input_group()
            if not self.fused_in_proj and generation.kernel_named(Choice.DELTA_GATES) == 'apart':
                return self._gates_apart(x, group)
            parts = group.split(projected(self.in_proj_all))
            if not self.fused_in_proj:
                mixed, z, b, a = parts
                return mixed, z, constrain(b, HEADS[:3]), constrain(a, HEADS[:3])
            qkvz, ba = parts
        elif not self.fused_in_proj:
            gates = (self.in_proj_b, self.in_proj_a)
            if joins(gates, Choice.DELTA_GATES, x):
                joined = constrain(joined_dense(x, gates, axis=-1), HEADS)
                b, a = jnp.moveaxis(checkpoint_name(joined, Residual.DELTA_IN_PROJ), -1, 0)
            else:
                b, a = (projected(dense, HEADS[:3]) for dense in gates)
            # The output gate's projection rides the one of query, key and value (`joined.BesideCase.core`).
            if (plan := side_by_side((self.in_proj_qkv, self.in_proj_z), x, core=1)) is not None:
                mixed, z = (checkpoint_name(constrain(part, RESIDUAL), Residual.DELTA_IN_PROJ)
                            for part in plan())
                return mixed, z, b, a
            return projected(self.in_proj_qkv), projected(self.in_proj_z), b, a
        else:
            if (plan := side_by_side((self.in_proj_qkvz, self.in_proj_ba), x, core=1)) is not None:
                qkvz, ba = (checkpoint_name(constrain(part, RESIDUAL), Residual.DELTA_IN_PROJ)
                            for part in plan())
            else:
                qkvz, ba = projected(self.in_proj_qkvz), projected(self.in_proj_ba)
        # One row group per key head: its q, its k, then the v and z of the
        # value heads it serves (modeling_qwen3_next.py:558-586).
        per_key = self.per_v * self.head_v_dim
        qkvz = qkvz.reshape(B, S, self.num_k_heads, 2 * self.head_k_dim + 2 * per_key)
        query, key, value, z = jnp.split(
            qkvz, [self.head_k_dim, 2 * self.head_k_dim, 2 * self.head_k_dim + per_key], axis=-1)
        ba = ba.reshape(B, S, self.num_k_heads, 2 * self.per_v)
        b, a = jnp.split(ba, 2, axis=-1)
        mixed = jnp.concatenate([query.reshape(B, S, -1), key.reshape(B, S, -1), value.reshape(B, S, -1)],
                                axis=-1)
        return mixed, z.reshape(B, S, -1), b.reshape(B, S, -1), a.reshape(B, S, -1)

    def _stored(self, operand):
        """The decode caches' dtypes: the recurrent state's as the docstring says, the conv history's
        the projections' or wider (`held_scan`)."""
        wide = at_least_fp32(operand)
        stored = (jnp.promote_types(self.dtype, jnp.bfloat16)
                  if self.dtype is not None
                  and asks_default_precision(self.precision, configured=True, dtype=self.dtype)
                  else wide)
        return stored, jnp.promote_types(operand, stored)

    @nn.nowrap
    def cache_spec(self, rows: int) -> dict[str, Opened]:
        """The layer's decode cache for `rows` rows (`scan_cache`): the conv's history in its projections'
        dtype or wider, and the recurrent state as the docstring says (`_stored`)."""
        stored, conv = self._stored(compute_dtype(self, self.dtype))
        return scan_cache(rows, self.conv_kernel, self.conv_features, 'recurrent_state',
                          (self.num_v_heads, self.head_k_dim, self.head_v_dim), stored, conv)

    def _decode_kernel(self, rows: int, tokens: int, operand, sides) -> str:
        """The kernel the decode tokens of `rows` rows run, `tokens` a row (`decode_kernel`): Rime's staged
        step taking the conv, gates and norm in its launch (`_fused_token`, its form as its launch would take
        `sides`, the token's gates' and output gate's pre-activations as projected, where the layer fuses
        them); else Rime's decode stepping a staged call's tokens whole between the layer's own conv and norm
        (`SteppedToken`), as its plan took them; else the portable recurrence ('xla')."""
        stored, history = self._stored(operand)
        fused = (None if sides is None
                 else self._fused_token(operand)(sides, None, None).form(operand, history))
        state = jax.ShapeDtypeStruct((rows, self.num_v_heads, self.head_k_dim, self.head_v_dim), stored)
        return decode_kernel(state, groups=self.num_k_heads, fused=fused, tokens=tokens,
                             io_dtype=at_least_fp32(operand), hooks=STEP)

    def _tokens_gated(self, a, b, valid):
        """Each token's log decay and write gate `[B, S, Hv]` from their pre-activations `a` and `b`, in the
        dtype those take, a padded token's leaving the memory as it is (`exp(0) = 1`, a zero gate)."""
        # A padded token's gates formed from zeros, its head's rate among them (`recurrence.gated`), as the
        # chunked op forms them: a rate of exp(100) beside its zero cotangent was NaN in the split rule's
        # gradient.
        g, beta = recurrence.gated(self._gates, a, self.A_log.astype(a.dtype), self.dt_bias.astype(a.dtype),
                                   b, valid)
        assert beta is not None, "the gated delta rule's write gate is its sigmoid's"
        if valid is None:
            return g, beta
        return (jnp.where(valid[:, :, None], each, 0.0) for each in (g, beta))

    @property
    def _gates(self) -> recurrence.Gates:
        """The layer's gates from their pre-activations, the fused token's and the sequence's alike: a
        sigmoid write gate and the softplus step's log decay (`recurrence.gated`)."""
        return recurrence.Gates()

    def _fused_hooks(self, operand) -> recurrence.Hooks:
        """The decode token whole in the recurrence's step: the conv and its silu, the queries' and
        keys' l2 norm, the gates from their pre-activations, the delta rule and the gated norm, its output
        read back first in `operand`, the input projection's dtype."""
        return recurrence.Hooks(conv=recurrence.Conv('silu'), l2norm=True, decay='scalar',
                                gates=self._gates,
                                output=norms.OutputNorm(self.norm_eps, self.gate_activation,
                                                             read_in=jnp.dtype(operand).name))

    def _chunk_hooks(self, operand, normed: bool) -> recurrence.Hooks:
        """The sequence's chunked op (`chunk`) on the decode token's hooks (`_fused_hooks`), the conv and the
        l2 norm before it (the conv's pieces, `held_scan`): the gates from their pre-activations (a
        DeltaProduct's formed, `Hooks.substeps`) and, where `normed`, the gated norm in its epilogue."""
        fused = self._fused_hooks(operand)
        return dataclasses.replace(fused, conv=None, l2norm=False, scale=self.head_k_dim ** -0.5,
                                   output=fused.output if normed else None, substeps=self.householders,
                                   gates=fused.gates if self.householders == 1 else None)

    def _fused_token(self, operand):
        """A decode token's conv, gates, update and gated norm in one launch (`fused_token`), `held_scan`'s
        `token` over a token's own operands (its `sides`): the layer's gate pre-activations and output gate
        a row's, its decay's rate and bias a head's, its output read back in `operand` before the norm, as
        the unfused token's, and written in `operand`, the dtype its out projection reads it in (`__call__`),
        so the launch rounds it once (Rime's staged step writes it in its tokens' dtype alone)."""
        hooks, taps = self._fused_hooks(operand), self.conv1d()[0]

        def built(sides, valid, starts):
            del starts  # A decode token continues its row's document.
            return fused_token(
                hooks, taps, heads=(self.num_k_heads, self.num_k_heads, self.num_v_heads),
                widths=(self.head_k_dim, self.head_k_dim, self.head_v_dim),
                per_row={'gate': sides['a'], 'beta': sides['b'], 'z': sides['z']},
                per_head={'log_a': self.A_log, 'bias': self.dt_bias},
                weight=lambda: self.norm.variables['params']['weight'], valid=valid, dtype=operand)
        return built

    def _stepped_token(self, hooks: recurrence.Hooks, parts, widths, wide):
        """Decode tokens on Rime's step between the layer's conv and norm (`SteppedToken`), `held_scan`'s
        `token` over a token's own log decay and write gate (its `sides`), the conv of `parts` in `wide`."""
        taps = self.conv1d()[0]

        def built(sides, valid, starts):
            del starts  # A decode token continues its row's document.
            return SteppedToken(hooks, taps, {'log_decay': sides['g'], 'beta': sides['beta']}, valid, None,
                                parts=parts, heads=(self.num_k_heads, self.num_k_heads, self.num_v_heads),
                                widths=widths, dtype=jnp.dtype(wide), several=is_staged(), kernel='rime')
        return built

    @property
    def writes_squares(self) -> bool:
        """Whether the mixer returns its output projection's rows unchanged."""
        return type(self).__call__ is GatedDeltaNet.__call__

    @nn.compact
    def __call__(self, x, call: MixerCall = PLAIN_CALL, *, _squares: RmsRead | None = None):
        from .kernels.recurrence_chunk import chunk_gated_delta_rule, kernel_routed
        decode, attention_metadata = call.decode, call.metadata
        B, S, _ = x.shape
        tokens = coordinates_of(attention_metadata, B, S)
        valid = tokens.valid
        # A server's mixed call runs its rows' recurrences apart, its projections and norm on its one row.
        admitted = admitted_rows(self, attention_metadata, S, 'conv_state') if decode else None
        mixed, z, b, a = self._project(x)
        key_dim = self.key_features
        operand = mixed.dtype
        token, stepped, fused = None, None, False
        forked = tokens.forks is not None
        # The tokens a row decodes one at a time, and whether they are the whole call: a mixed call's pieces
        # run whole beside its rows' tokens.
        fed = decode_tokens(decode, S, forks=tokens.forks, admitted=admitted)
        steps_tokens = fed > 0 and admitted is None
        # A caller watching or capturing the norm's call (`dense.watched_or_owned`) has it run as its module:
        # no kernel takes it in an epilogue then (train 1484's K-F3).
        fusing = not self.is_initializing() and not watched_or_owned(self.norm)
        # fp32 on purpose, as the reference notes: an fp16 A can make exp
        # underflow to -inf (modeling_qwen3_next.py:652-653); at least fp32,
        # so a float64 model's stays float64 (`at_least_fp32`).
        wide = at_least_fp32(operand)
        widths = (self.head_k_dim, self.head_k_dim, self.head_v_dim)
        # The conv's pieces, the queries and keys l2-normalized (`causal_conv1d`'s).
        heads = ((key_dim, self.head_k_dim), (self.householders * key_dim, self.head_k_dim),
                 (self.householders * self.value_features, None))
        # An initialization runs the general path, where the layer makes its parameters; a DeltaProduct's
        # updates the step's reference (`_updates_token`).
        if fed and not self.is_initializing() and self.householders == 1:
            kernel = self._decode_kernel(B if admitted is None else admitted.rows, fed, operand,
                                         {'a': a, 'b': b, 'z': z} if fusing else None)
            fused = kernel == 'fused'
            token = (self._fused_token(operand) if fused
                     else self._stepped_token(STEP, heads, widths, wide) if kernel == 'rime' else None)
            stepped = kernel if kernel == 'rime' else None

        g, beta = self._tokens_gated(a.astype(wide), b.astype(wide), valid)
        # The conv rounds once, to the dtype the rule takes: the projections' where the port runs it
        # (`chunk_gated_delta_rule`), the wide one for the math.
        # beta a sigmoid's, of the queries and keys the conv l2-normalized (`causal_conv1d`'s pieces); a
        # DeltaProduct's tokens on the chunked op alone.
        ported = False
        if self.householders == 1:
            rows, keys, values = (self._split_heads(part, width) for part, width in
                                  zip(jnp.split(mixed, [key_dim, 2 * key_dim], axis=-1), widths, strict=True))
            ported = S > 1 and not steps_tokens and kernel_routed(rows, keys, values, g)
            if admitted is not None:
                # Its pieces' conv rounds for the kernel that takes them; its rows' as a decode's.
                ported = pieces_routed(admitted, rows, keys, values, g)

        gate = z.reshape(B, S, -1, self.head_v_dim)
        # The chunked op forms the gates from their pre-activations and, where the layer has made its
        # parameters, gates and norms its output in its epilogue (`_chunk_hooks`), as the decode token does:
        # its gate, weight and output dtype, the sequence's either path's. A mixed call's rows run each
        # recurrence as their own calls do, its pieces' output normed in their epilogue where its decoding
        # rows' tokens norm theirs, else both on the call's one row; a DeltaProduct's norms after its chunked
        # op.
        normed = ((S > 1 or forked) and not steps_tokens and fusing
                  and (admitted is None or fused) and self.householders == 1)
        hooks = self._chunk_hooks(operand, normed)
        weight = {'weight': self.norm.variables['params']['weight']} if normed else {}
        normed_dtype = (self.norm.dtype or operand) if normed else None
        # Each token's own operands beside its convolved ones (`held_scan`'s `sides`).
        per_token = {'a': a, 'b': b, 'g': g, 'beta': beta, **({'z': gate} if normed or fused else {})}
        scan = functools.partial(self._scan, hooks=hooks, widths=widths, wide=wide, stepped=stepped,
                                 normed_dtype=normed_dtype,
                                 firsts=tokens.firsts if admitted is None else None,
                                 max_segments=tokens.max_segments, weight=weight)

        # The conv state holds the projections' own values, so it is held in
        # their dtype at no cost; the recurrent state is held as the
        # docstring says (`cache_spec`). The conv normalises the queries
        # and keys (`l2norm`).
        stored, conv = self._stored(operand)
        shards = sequence_split(decode, tokens)
        if shards > 1:
            rule = functools.partial(chunk_gated_delta_rule, max_segments=tokens.max_segments,
                                     substeps=self.householders)
            # Each shard's rule gates and norms its output in its epilogue, as the unsplit op does; a
            # DeltaProduct's updates in turn on each shard's tokens.
            out = sequence_delta_rule(mixed, self.conv1d()[0], g, beta, tokens, valid, shards=shards,
                                      key_heads=self.num_k_heads, widths=widths, parts=heads,
                                      conv_dtype=operand if ported else wide, rule=rule,
                                      chunk_size=self.chunk_size, output=hooks.output, dtype=normed_dtype,
                                      substeps=self.householders, weight=weight.get('weight'),
                                      z=gate if normed else None)
        else:
            out = held_scan(self, mixed, self.conv1d()[0], None, scan,
                            (self.num_v_heads, self.head_k_dim, self.head_v_dim), decode=decode,
                            coordinates=tokens, spec=self.cache_spec(admitted.rows if admitted else B)
                            if decode else None, state='recurrent_state', state_dtype=stored, conv_dtype=conv,
                            parts=heads, dtype=operand if ported else wide, token=token, sides=per_token,
                            admitted=admitted, dtypes=(wide, operand if ported else wide),
                            # The chunked op names the recurrence's output before its gated norm.
                            named=not normed)
        if fused:
            # The fused step gated and normalized its output (`_fused_hooks`), in its epilogue's dtype.
            return projected_output(self.out_proj, out.astype(mixed.dtype), Residual.DELTA_OUT_PROJ, _squares)

        if not normed:
            # A token kernel's output a row's token whole (`SteppedToken`), the norm's by its heads.
            out = out.reshape(gate.shape)
            if valid is not None:
                # A padded token's output gate zero, as the chunked op's epilogue zeroes it there
                # (`Chunk.valid`, which takes the gate as given): an infinite one beside its zero cotangent
                # was NaN in the shared weight's gradient (head review of train 1484's K-F3; train 1490's:
                # masked once, here).
                gate = jnp.where(valid[:, :, None, None], gate, jnp.zeros((), gate.dtype))
            # The scan read back in its projections' dtype, as Qwen3-Next's `.to(initial_dtype)` (the
            # query's); the norm scales, then the activation gates.
            out = self.norm(out.astype(mixed.dtype), gate)
        # The gated norm's output, its epilogue's or XLA's, as the out projection's weight gradient reads it.
        out = checkpoint_name(out.reshape(B, S, self.value_features), Residual.MIXER_NORMED)
        return projected_output(self.out_proj, out, Residual.DELTA_OUT_PROJ, _squares)


class DepthwiseConv1d(nn.Module):
    """The conv's taps as a raw parameter, in the checkpoint's [D, 1, K] layout.

    flax's Conv matches neither the checkpoint's taps nor the reference's
    channel-major input, and the leaf is `weight` so a translation does not
    transpose it as a Linear's kernel. `use_bias` adds `conv1d.bias` [D], as
    Mamba 2's depthwise conv has (modeling_mamba2.py:392-399). Returns the
    [D, 1, K] taps and the bias (or None) as stored, which every conv takes
    (`causal_conv1d`, read as rows inside its rule, `short_conv.tap_rows`): a
    scanned layer's backward holds the stored taps, never a [D, K] copy of
    them (row 19956); every conv widens them to at least fp32 where it sums
    (the kernels in registers), so parameters held in bf16 are not converted
    in memory on each decoding step.
    """

    features: int
    kernel: int = 4
    use_bias: bool = False
    init_std: float | None = None  # None: lecun normal

    @nn.compact
    def __call__(self) -> tuple[jax.Array, jax.Array | None]:
        if self.kernel < 1:
            raise ValueError(f"a causal conv takes at least one tap, got {self.kernel}")
        weight = stored_param(self, 'weight', normal_kernel(self.init_std, nn.initializers.lecun_normal())[
            'kernel_init'], (self.features, 1, self.kernel))
        bias = (stored_param(self, 'bias', nn.initializers.zeros, (self.features,), jnp.float32)
                if self.use_bias else None)
        return weight, bias


class RMSNormGated(nn.Module):
    """The reference's Qwen3NextRMSNormGated: RMSNorm in fp32, then the
    gate, then the cast back (modeling_qwen3_next.py:57-74). The gate is
    silu in the qwen3_5/qwen3_next references and sigmoid where qwen4_exp's
    output_gate_type says so; the caller picks, since the reference makes
    the activation a config field. It takes per-head `[batch, length, heads,
    head_dim]` outputs and gates (`gated_rms_normalized`).
    """

    epsilon: float = 1e-6
    """Qwen3-Next's published `rms_norm_eps`, the gated norm's family, and Flax's RMSNorm's default."""
    activation: str = 'silu'
    dtype: Dtype | None = None
    implementation: str = 'auto'

    @nn.compact
    def __call__(self, x, gate):
        dtype = self.dtype if self.dtype is not None else x.dtype
        scale = self.param('weight', nn.initializers.ones,
                           (x.shape[-1],), jnp.float32)
        return gated_rms_normalized(x, gate, scale, self.epsilon, dtype, self.activation,
                                    implementation=self.implementation, axes=HEADS)
