# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# Translated from flash-linear-attention v0.5.2 (fla/ops/utils/index.py, fla/ops/common), which is
# licensed under the MIT license: see licenses/flash-linear-attention-LICENSE.

"""What the chunked recurrences' launches share: the token spans of a call's sequences, packed
documents each its own (`Sequences`, fla's `cu_seqlens`, `chunk_indices` and `chunk_offsets`), a
chunk's place and its masked loads and stores, and the tiles a launch takes (`Tiles`, `_Launch`). The ported
kernels (`fla_gdn`, `fla_kda`) read them; a forked call's documents are `forked_documents`'s, which the
portable walks and Rime's launches read without loading a launch.
"""

import dataclasses
import functools
from collections.abc import Mapping
from typing import ClassVar, Literal, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl

from dew.nn.kernels import generation, launches, targets, tuning
from dew.nn.kernels.forked_documents import chunk_owners
from dew.nn.kernels.tables import Column, column, packed, unpacked
from dew.nn.precision import compensated_add


@dataclasses.dataclass(frozen=True)
class Tiles:
    """One launch's tiles: its key and value column blocks (fla's `BK`, `BV`; 0 where a kernel blocks
    neither), its warps, its pipeline stages, and the value heads a program takes (fla's `BH`, Kimi
    delta attention's diagonal kernel's; 0 where a program takes one)."""

    bk: int
    bv: int
    warps: int
    stages: int
    bh: int = 0


def triton_call(config, interpret: bool, kernel, *, name: str, grid, in_specs, out_specs, out_shape):
    """The ports issue each tile with the warps and stages of its selected configuration."""
    from jax.experimental.pallas import triton

    params = triton.CompilerParams(num_warps=config.warps, num_stages=config.stages)
    return launches.pallas_call(kernel, name=name, grid=grid, in_specs=in_specs, out_specs=out_specs,
                                out_shape=out_shape, compiler_params=params, interpret=interpret)


LEAST_BLOCK = 16
"""The narrowest block a port's spilling launch halves its value block to (`relieving`): a Triton product's
narrowest operand."""


def relieving[C: tuning.Stepped](config: C, *, block: str | None = None, outer: str | None = None
                                 ) -> tuple[C, ...]:
    """A port's launch's `config` (`triton_call`'s), then each config a compile finding it spilling or
    refusing its block steps it to in turn (`tuning.relieved`): twice its warps up to `tuning.MOST_WARPS`,
    each thread holding a smaller share of its tiles, then a stage fewer down to one, then, where `block`
    names one of its blocks (the values', which each kernel grids or walks a block at a time, any power of
    two dividing them), that block halved down to `LEAST_BLOCK`; where `outer` names another (the keys' of a
    kernel gridding them), each of its halvings down to `LEAST_BLOCK` walks those steps again from it. Warps
    and stages change how Triton issues a kernel, never what it computes; a narrower block, only the order a
    product over its block sums them in fp32."""
    blocks = () if block is None else ((block, tuning.halved, LEAST_BLOCK),)
    walks = (("warps", tuning.twice, tuning.MOST_WARPS), ("stages", tuning.fewer, 1), *blocks)
    starts = (config,) if outer is None else tuning.relieved(config, (outer, tuning.halved, LEAST_BLOCK))
    return tuple(found for start in starts for found in tuning.relieved(start, *walks))


def _even(batch: int, length: int, count: int) -> jax.Array:
    """`cu_seqlens` of `count` sequences over `batch` rows of `length` tokens, at least one a row as
    every packed call's, none crossing a row: each row cut as evenly as its share, the first rows'
    shares one larger."""
    shares = [count // batch + (row < count % batch) for row in range(batch)]
    cuts = [row * length + piece * length // share
            for row, share in enumerate(shares) for piece in range(share)]
    return jnp.asarray([*cuts, batch * length], jnp.int32)


@dataclasses.dataclass(frozen=True)
class _Launch(tuning.Relieved[Tiles]):
    """One of the port's launches, its `Tiles` by activation dtype and GPU block `PICKS`, stepping past a
    compile's refusal of them (`relieving`). A subclass names its kernel, the arguments whose widths clip its
    blocks, and its tiles (`_picks`)."""

    config_cls: ClassVar[type[Tiles]] = Tiles
    calibration_family: ClassVar[str | None] = "recurrence"

    def relief(self, ba, config: Tiles) -> tuple[Tiles, ...]:
        del ba
        return relieving(config, block="bv")

    def operands(self, specs: list[jax.ShapeDtypeStruct], seed: int) -> list[jax.Array]:
        """Normal floats, and chunk and sequence descriptors (`Sequences`) a timed launch can run: the
        rows' own where the descriptors count them, else as many sequences within the rows (`_even`)."""
        arrays = super().operands(specs, seed)
        batch, length = specs[0].shape[:2]
        rows = {spec.shape[-1]: spec.shape[0] for spec in specs if spec.dtype == jnp.int32 and spec.ndim == 2}
        if not rows:
            return arrays
        # A launch reads chunk descriptors `[NT, 4]` (`ChunkSpan`), sequence ones `[N, 8]` (`Span`) or both:
        # a packed call's NT is the tokens' chunks and one more for each of its N sequences (`sequences`).
        chunk_width, span_width = len(ChunkSpan._fields), len(Span._fields)
        chunks, count = rows.get(chunk_width), rows.get(span_width)
        if chunks in (None, batch * -(-length // 64)) and count in (None, batch):
            drawn = sequences(batch, length)
        else:
            count = chunks - -(-batch * length // 64) if count is None else count
            drawn = sequences(batch, length, _even(batch, length, count))
        return [jnp.asarray(drawn.chunks if spec.shape[-1] == chunk_width else drawn.spans)
                if spec.dtype == jnp.int32 and spec.ndim == 2 else array
                for spec, array in zip(specs, arrays, strict=True)]
    NAME: ClassVar[str]
    KEYS: ClassVar[str | None] = None
    VALUES: ClassVar[str | None] = None
    PICKS: ClassVar[Mapping[tuple[str, bool], Tiles]]

    def _tiles(self, ba, tiles: Tiles) -> Tiles:
        """`tiles` with its blocks clipped to the call's key and value widths."""
        bk, bv = (block if name is None else min(block, ba.arguments[name].shape[-1])
                  for block, name in ((tiles.bk, self.KEYS), (tiles.bv, self.VALUES)))
        return dataclasses.replace(tiles, bk=bk, bv=bv)

    def _get_heuristics_config(self, ba) -> Tiles:
        return self._tiles(ba, self.PICKS[_dtype(ba.arguments[self.KEYS or self.VALUES or "g"]), _wide()])


def _picks(tiles: Tiles, *, small: Tiles | None = None, wide_bf16: Tiles | None = None,
           wide_fp32: Tiles | None = None,
           small_fp32: Tiles | None = None) -> Mapping[tuple[str, bool], Tiles]:
    """A launch's tiles by activation dtype and whether the GPU's block holds an A100's shared memory:
    `tiles`, fla's A100 choice, where no other is named; `small`, fla's narrower pick for 99 KB devices.
    The picks are compiled by Triton on a CPU at the training shapes and the widest keys
    (tests/test_kernel_configs.py)."""
    small = tiles if small is None else small
    return {("bfloat16", True): wide_bf16 or tiles, ("bfloat16", False): small,
            ("float32", True): wide_fp32 or tiles, ("float32", False): small_fp32 or small}


def _dtype(x) -> str:
    """The activation dtype a call's tiles are chosen for, fp16 taking bf16's."""
    return "float32" if jnp.dtype(x.dtype).itemsize == 4 else "bfloat16"


def _wide() -> bool:
    """Whether the GPU's block (its assumed generation's off a GPU) holds an A100's shared memory: a GPU
    the targets do not list takes the 99 KB picks, which every Triton GPU's block holds, as a CPU does that
    states no GPU it emulates."""
    target = generation.gpu_target()
    return (target.shared_limit or 0) >= (targets.TARGETS["sm80"].shared_limit or 0)


class Span(NamedTuple):
    """A sequence's row of `Sequences.spans`, its one declaration: its first token and its tokens, the slot
    its second chunk enters less one (`base`), the slots its first chunk enters and its last leaves, the
    call's memory it takes and gives back (`h0`'s and the final's index), and whether it takes it and gives
    it back (1 or 0)."""

    first: Column
    tokens: Column
    base: Column
    entered: Column
    left: Column
    memory: Column
    takes: Column
    gives: Column


class ChunkSpan(NamedTuple):
    """A chunk's row of `Sequences.chunks`, its one declaration: its first token and count (`taken`), and
    the slots of the stored memories it enters and leaves."""

    start: Column
    taken: Column
    entered: Column
    left: Column


class Sequences(NamedTuple):
    """The token spans fla's varlen kernels read (its `cu_seqlens`, `chunk_indices` and `chunk_offsets`,
    fla/ops/utils/index.py) over the `[B * T]` tokens of a call's rows. `chunks` `[NT, 4]`
    (`ChunkSpan`) is each chunk's first token and count, in order, a chunk never crossing a sequence and
    those past the last empty, then the slots of the stored memories (`slots`) it enters and leaves;
    `spans` `[N, 8]` (`Span`) is each sequence's first token and count, the slot its second chunk enters
    less one, the slots its first chunk enters and its last leaves, the call's memory it takes and gives
    back (`h0`'s and the final's index), and whether it takes it and gives it back. Sequences never cross
    rows, so a row's first sequence takes its initial memory and its last gives its final one.

    The memories are stored by where they pass, not by chunk: one slot for each that passes between
    two chunks of a sequence, then a slot a memory, its initial one, which its first chunk enters, and
    its final one's gradient, which its last leaves; and, where documents are packed and enter none of
    their own, one of zeros, which every other document's first chunk enters and last leaves. However
    many documents a row holds, the slots are no more than the tokens' chunks, a slot a memory and one
    (`slots`); an unpacked call's are its chunks, as many as main stored."""
    chunks: jax.Array | np.ndarray
    spans: jax.Array | np.ndarray


def _passing(batch: int, length: int, chunk: int, packed: bool) -> int:
    """The slots of the memories passing between two chunks of a sequence (`Sequences`): each row's
    chunks less its first where the sequences are the rows, else at most every token's chunks."""
    return -(-batch * length // chunk) if packed else batch * (-(-length // chunk) - 1)


def slots(spans: Sequences, batch: int, length: int, chunk: int = 64) -> int:
    """How many memories the kernels store for `spans` over `batch` rows of `length` tokens
    (`Sequences`): those passing between chunks, a row's each, and a slot of zeros where documents are
    packed, whose sequences take more chunks than the rows' own."""
    packed = spans.chunks.shape[0] != batch * -(-length // chunk)
    return _passing(batch, length, chunk, packed) + batch + packed


def sequences(batch: int, length: int, cu_seqlens=None, *, chunk: int = 64) -> Sequences:
    """The spans of `cu_seqlens` (`[N + 1]` int32 over the `batch * length` tokens, each row's
    boundaries among them), or of the rows themselves where None. A traced `cu_seqlens` takes the most
    chunks its N sequences can split `batch * length` tokens into."""
    # The rows' own spans are constants; a traced `cu_seqlens` takes the same arithmetic in XLA.
    xp = np if cu_seqlens is None else jnp
    documents = cu_seqlens is not None
    if cu_seqlens is None:
        cu_seqlens = np.arange(batch + 1, dtype=np.int32) * length
        count = batch * -(-length // chunk)
    else:
        count = -(-batch * length // chunk) + cu_seqlens.shape[0] - 1
    first, lengths = cu_seqlens[:-1], cu_seqlens[1:] - cu_seqlens[:-1]
    sizes = -(-lengths // chunk)
    offsets = xp.concatenate([xp.zeros(1, np.int32), xp.cumsum(sizes)]).astype(np.int32)
    # A sequence's n-th chunk enters the memory stored at `base + n`, for n past its first: the chunks
    # before it, less each non-empty sequence's first.
    base = offsets[:-1] - xp.cumsum(lengths > 0)
    # A memory's slots follow the passing ones, and the zeros theirs.
    passing = _passing(batch, length, chunk, documents)
    row = first // length
    memory, takes, gives = row, first % length == 0, (first + lengths) % length == 0
    zeros = passing + batch
    entered = xp.where(takes, passing + memory, zeros)
    left = xp.where(gives, passing + memory, zeros)
    index = xp.arange(count, dtype=np.int32)
    if documents:
        owners, live = chunk_owners(jnp.asarray(offsets)[None, 1:], jnp.asarray(index))
        owner, real = owners[0], live[0]
    else:
        owner, real = np.repeat(np.arange(batch, dtype=np.int32), sizes), True
    within = index - offsets[owner]
    start = first[owner] + within * chunk
    taken = xp.where(real, xp.minimum(chunk, first[owner] + lengths[owner] - start), 0)
    entering = xp.where(within > 0, base[owner] + within, entered[owner])
    leaving = xp.where(within + 1 < sizes[owner], base[owner] + within + 1, left[owner])
    return Sequences(packed(ChunkSpan(start, taken, entering, leaving), xp),
                     packed(Span(first, lengths, base, entered, left, memory, takes, gives), xp))


def spanned(launch, *operands, chunk: int, spans: Sequences | None, **options):
    """`launch` over `operands`, the first `[B, T, ...]`, and the sequences `spans`, the rows' own
    (`sequences`) where None, in chunks of `chunk` tokens."""
    spans = sequences(*operands[0].shape[:2], chunk=chunk) if spans is None else spans
    return launch(*operands, *spans, chunk=chunk, **options)


def _aligned(spans: Sequences, batch: int, length: int, chunk: int) -> bool:
    """Whether every chunk starts on a multiple of `chunk`: the rows' own spans over whole chunks."""
    return (length % chunk == 0 and spans.spans.shape[0] == batch
            and spans.chunks.shape[0] == batch * length // chunk)


class Laid(NamedTuple):
    """A per-chunk launch's call as it lays its tokens out (`laid`): its sequences (`Sequences`), its rows'
    `batch` and `length`, the keys' heads and `width`, the values' heads and `columns`, the value heads a key
    head serves (`group`), the rows' tokens, and whether every chunk is whole and aligned (`_aligned`)."""

    spans: Sequences
    batch: int
    length: int
    key_heads: int
    width: int
    value_heads: int
    columns: int
    group: int
    tokens: int
    aligned: bool

    def keys(self, *, blocked: bool = False) -> pl.BlockSpec:
        """A value head's key head's `[B * T, K]` rows (`group` value heads a key head) on a per-chunk grid
        `(chunk, value head)`, or `blocked`, `(value block, chunk, value head)`."""
        group, shape = self.group, (self.tokens, None, self.width)
        if blocked:
            return pl.BlockSpec(shape, lambda i_v, i_t, h: (0, h // group, 0))
        return pl.BlockSpec(shape, lambda i_t, h: (0, h // group, 0))

    def gates(self, *, blocked: bool = False) -> pl.BlockSpec:
        """A value head's `[B * T]` scalars, its write gates or decays, on a per-chunk grid (`keys`)."""
        if blocked:
            return pl.BlockSpec((self.tokens, None), lambda i_v, i_t, h: (0, h))
        return pl.BlockSpec((self.tokens, None), lambda i_t, h: (0, h))

    def headed(self, size: int, *, blocked: bool = False) -> pl.BlockSpec:
        """A value head's `[B * T, size]` rows on a per-chunk grid (`keys`)."""
        if blocked:
            return pl.BlockSpec((self.tokens, None, size), lambda i_v, i_t, h: (0, h, 0))
        return _headed(self.tokens, size)

    def values(self, bv: int) -> pl.BlockSpec:
        """A value head's `[B * T, bv]` columns of its value block on a blocked grid (`keys`)."""
        return pl.BlockSpec((self.tokens, None, bv), lambda i_v, i_t, h: (0, h, i_v))

    def memories(self, slots: int, bv: int) -> pl.BlockSpec:
        """A value head's `[slots, K, bv]` memories, its value block's columns, on a blocked grid (`keys`)."""
        return pl.BlockSpec((slots, None, self.width, bv), lambda i_v, i_t, h: (0, h, 0, i_v))


BLOCKED_CHUNK = pl.BlockSpec((None, 4), lambda i_v, i_t, h: (i_t, 0))
"""A blocked per-chunk kernel's own chunk (`_CHUNK` on a `(value block, chunk, value head)` grid)."""


def laid(keys, values, chunk_spans, sequence_spans, chunk: int) -> Laid:
    """The launch geometry (`Laid`) of `keys` `[B, T, H, K]` and `values` `[B, T, HV, V]`, or a value head's
    scalars `[B, T, HV]` where a launch reads no values (no columns), over the sequences `chunk_spans` and
    `sequence_spans` (`Sequences`) in chunks of `chunk` tokens."""
    spans = Sequences(chunk_spans, sequence_spans)
    batch, length, key_heads, width = keys.shape
    value_heads, columns = values.shape[2], values.shape[3] if values.ndim == 4 else 0
    return Laid(spans, batch, length, key_heads, width, value_heads, columns, value_heads // key_heads,
                batch * length, _aligned(spans, batch, length, chunk))


def _chunk_of(chunk_ref, chunk: int, aligned: bool):
    """A chunk's first token and count (`Sequences.chunks`). Where `aligned` every chunk is whole and
    starts on a multiple of `chunk`, as fla's fixed-length chunks do: the count is the constant
    `chunk`, so its loads and stores take no mask (`read_rows`), and Triton is told the alignment. A
    packed document's chunks start anywhere and end where it does, as fla's varlen ones."""
    start, taken = chunk_ref[column(ChunkSpan, "start")], chunk_ref[column(ChunkSpan, "taken")]
    return (pl.multiple_of(start, chunk), chunk) if aligned else (start, taken)


def _rows(ref, start, size, *rest):
    """The `size` rows from `start` of `ref`, with whatever trailing index `rest` takes."""
    return ref.at[(pl.ds(start, size), *rest)]


def _row_mask(view, count):
    mask = (jnp.arange(view.shape[0]) < count).reshape((-1,) + (1,) * (len(view.shape) - 1))
    return jnp.broadcast_to(mask, view.shape)


def read_rows(view, count):
    """`view`'s rows below `count`, zeros past them: fla's boundary-checked loads, none where `count`
    is a constant covering the view."""
    from jax.experimental.pallas import triton as plgpu

    if isinstance(count, int) and count >= view.shape[0]:
        return view[...]
    return plgpu.load(view, mask=_row_mask(view, count), other=0)


def _gates(g_ref, start, taken, size, offset=0, *rest):
    """A chunk's cumulated decays, fp32, its `size` rows from `offset`, a row past `taken` holding the
    last real row's: it decays nothing further, so every causal pair's `exp2(g_t - g_s)` stays at most
    1 where fla's zero fill, which it masks, could overflow."""
    view = _rows(g_ref, start + offset, size, *rest)
    values = read_rows(view, taken - offset).astype(jnp.float32)
    if isinstance(taken, int) and taken - offset >= size:
        return values
    last = g_ref[(start + taken - 1, *rest)].astype(jnp.float32)
    return jnp.where(_row_mask(view, taken - offset), values, last)


def _row(g_ref, index):
    """One row of a cumulated decay, fp32."""
    return g_ref[index].astype(jnp.float32)


def write_rows(view, count, value):
    """`value` into `view`'s rows below `count`, none past them."""
    from jax.experimental.pallas import triton as plgpu

    if isinstance(count, int) and count >= view.shape[0]:
        view[...] = value.astype(view.dtype)
        return
    plgpu.store(view, value.astype(view.dtype), mask=_row_mask(view, count))


_CHUNK = pl.BlockSpec((None, 4), lambda i_t, *_: (i_t, 0))
"""A per-chunk kernel's own chunk: its first token and count, its memories' slots (`Sequences.chunks`)."""


def _headed(tokens: int, size: int):
    """A per-chunk kernel's value head's `[B * T, size]` rows, its grid's second axis the head."""
    return pl.BlockSpec((tokens, None, size), lambda i_t, h: (0, h, 0))


def _flat(*arrays):
    """`[B, T, ...]` arrays as `[B * T, ...]`, the token axis fla's varlen kernels address."""
    return tuple(x.reshape(x.shape[0] * x.shape[1], *x.shape[2:]) for x in arrays)


def _span(span_ref, length: int, chunk: int, aligned: bool) -> Span:
    """A sequence's row of `Sequences.spans` (`Span`), whether it takes its memory (its row's initial one,
    or its document's) and gives it back (its row's final one, or its document's) as booleans. `aligned`
    as `_chunk_of`."""
    span = unpacked(Span, span_ref.__getitem__)
    if aligned:
        # The rows' own spans: each `length` long, whole chunks from a multiple of `chunk`.
        span = span._replace(first=pl.multiple_of(span.first, chunk), tokens=length)
    return span._replace(takes=span.takes == 1, gives=span.gives == 1)


Cumulation = Literal["fp32", "float64", "compensated", "reverse"]
"""How a chunk's decay accumulates (`recurrence.cumulated`), its direction and its outputs alike: its prefix
summed and scaled in fp32, fla's own (a call taking the fast forms' numbers); in float64 and rounded once to
fp32; or that float64 sum as its fp32 rounding beside the remainder below it, two outputs (`algebra.apart`);
or, 'reverse', its gradient's sums from the end, one output."""


def _cumsum_kernel(chunk_ref, s_ref, o_ref, *rest, chunk: int, aligned: bool, scale: float | None,
                   form: Cumulation):
    """fla's `chunk_local_cumsum_scalar_kernel` (fla/ops/utils/cumsum.py:33-73) for one chunk of one head, of
    each column of a gate per key dimension (fla's vector kernel, :90-133) too: forward, fla's inclusive
    cumulative sum over its tokens and its `scale`, in its `form` (`Cumulation`): in fp32 as fla's for a call
    taking the fast forms' numbers (row 19562), else in float64 and rounded once to fp32 (fla's fp32 sum and
    its fp32 scaling put Kimi delta attention's final memory farther from float64, against fla's recorded
    torch's, than this does); every kernel takes the difference of two positions as a range's exponent.
    Compensated, a second output (`rest`), the float64 sum's remainder below its fp32 rounding, so a range's
    exponent is the his' difference and the los' (`algebra.apart`): a steep step's rounding otherwise loses
    the mild steps after it. 'reverse', the decay's gradient, sums from the end token by token in fp32, as
    fla's reverse cumulative sum does; under the run's accurate forms (`Numerics.accurate`) compensated,
    each running sum a `(hi, lo)` pair (`compensated_add`) stored rounded once."""
    start, count = _chunk_of(chunk_ref, chunk, aligned)
    if form != "reverse":
        @pl.when(count > 0)
        def _():
            tokens = read_rows(_rows(s_ref, start, chunk), count)
            if form == "fp32":
                total = jnp.cumsum(tokens.astype(jnp.float32), axis=0)
                write_rows(_rows(o_ref, start, chunk), count, total if scale is None else total * scale)
                return
            with jax.enable_x64():
                total = jnp.cumsum(tokens.astype(jnp.float64), axis=0)
                total = total if scale is None else total * scale
                rounded = total.astype(jnp.float32)
                remainder = (total - rounded.astype(jnp.float64)).astype(jnp.float32)
            write_rows(_rows(o_ref, start, chunk), count, rounded)
            for lo_ref in rest:
                write_rows(_rows(lo_ref, start, chunk), count, remainder)
        return

    exact = generation.numerics().accurate

    def step(i, total):
        row = start + count - 1 - i
        token = _rows(s_ref, row, 1)[...].astype(jnp.float32)
        if scale is not None:
            token = token * scale
        total = compensated_add(total, (token, jnp.zeros_like(token))) if exact else (total[0] + token,)
        _rows(o_ref, row, 1)[...] = sum(total[1:], total[0])
        return total

    # Its tokens counted as its chunk's table counts them, an aligned chunk's whole count too: a constant
    # count let the compiler unroll the plain walk whole, its every token's load live at once (240 registers
    # at two warps, a multiprocessor's programs four where its compensated walk's 64 held sixteen).
    walked = chunk_ref[column(ChunkSpan, "taken")]
    zero = jnp.zeros((1, *s_ref.shape[1:]), jnp.float32)
    jax.lax.fori_loop(0, walked, step, (zero,) * (1 + exact))


@dataclasses.dataclass(frozen=True)
class ChunkLocalCumsum(_Launch):
    """`recurrence.cumulated`'s launch (tuning.KernelOp), fla's `chunk_local_cumsum`."""

    revision: int = 3

    NAME = "cumulated"
    KEYS, VALUES = None, None
    PICKS = _picks(Tiles(0, 0, 2, 1))

    def _fwd(self, g: jax.Array, chunk_spans: jax.Array, sequence_spans: jax.Array, *, chunk: int,
             scale: float | None, interpret: bool, config: Tiles, form: Cumulation = "fp32",
             return_residuals: bool = False):
        spans = Sequences(chunk_spans, sequence_spans)
        batch, length, heads, *columns = (int(size) for size in g.shape)
        aligned = _aligned(spans, batch, length, chunk)
        # A decay per key dimension in 64-column blocks, fla's vector kernel's BS.
        blocks = [min(64, width) for width in columns]
        tiles = [width // block for width, block in zip(columns, blocks, strict=True)]
        spec = pl.BlockSpec((batch * length, None, *blocks), lambda i_t, h, *i_k: (0, h, *i_k))
        compensated = form == "compensated"
        outputs = 1 + compensated
        out = triton_call(
            config, interpret,
            functools.partial(_cumsum_kernel, chunk=chunk, aligned=aligned, scale=scale, form=form),
            grid=(spans.chunks.shape[0], heads, *tiles),
            in_specs=[_CHUNK, spec], out_specs=[spec] * outputs,
            out_shape=[jax.ShapeDtypeStruct((batch * length, heads, *columns), jnp.float32)] * outputs,
            name="recurrence_cumulated",
        )(spans.chunks, *_flat(g))
        out = tuple(part.reshape(g.shape) for part in out)
        return (out if compensated else out[0]), None


CHUNK_LOCAL_CUMSUM = ChunkLocalCumsum()
