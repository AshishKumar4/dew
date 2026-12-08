# Copyright (c) 2024, Tri Dao, Albert Gu.
#
# Translated from mamba_ssm 2.3.2.post1 (mamba_ssm/ops/triton/ssd_bmm.py, ssd_chunk_state.py,
# ssd_state_passing.py, ssd_chunk_scan.py, ssd_combined.py), which is licensed under the Apache License
# 2.0: see licenses/mamba-LICENSE.

"""mamba_ssm's chunked SSD scan, ported kernel for kernel to Pallas reading Dew's [B, T, H, P].

The port follows state-spaces/mamba's Triton SSD (`mamba_chunk_scan_combined`) without redesign: the same
five forward kernels (the decay cumulated within each chunk, each chunk's own state, the states passed
across chunks, each chunk's `C B^T`, then the output), the same nine backward ones, the same blocks over
each kernel's grid, and the numerics mamba_ssm runs: operands in their own dtype into fp32 accumulation,
the states the chunks enter stored in the operands' dtype, the decay between two steps of a chunk
`exp(min(acs_i - acs_j, 0))` of the log decay `acs` cumulated within the chunk, and each gradient of the
decay summed from its products as mamba_ssm's stable kernels sum it. Products of fp32 operands take one
TF32 (`fla_gdn._dot`), as mamba_ssm's do, and the output is stored in fp32 where
mamba_ssm rounds it to the operands' dtype: a sequence-sharded scan adds the earlier shards' state to it
before any rounding (`dew.nn.mixers.mamba2._ssd`), and the gated norm after it reads fp32 anyway.
mamba_ssm's deterministic mode is the only one: a sum over a kernel's blocks lands in a workspace that
XLA sums, where mamba_ssm's default adds atomically. Each kernel names its origin.

What mamba_ssm folds in and Dew computes outside stays outside: the step's bias, softplus and limit
(`dew.nn.mixers.mamba2._ssd`) and the output gate `z` (Dew's gated norm). Packed documents are
mamba_ssm's `seq_idx`, each token's document counted from its row's `starts`.

Operands stay in Dew's layout, `x` `[B, T, H, P]`, `B` and `C` `[B, T, G, N]`, the step `[B, T, H]`, and
a program reads its rows of its head where they sit, as mamba_ssm's pointer arithmetic does; the
step and its decay cumulated within each chunk go heads-first `[B, H, Tp]` (padded to whole chunks)
out of the cumsum kernel, as mamba_ssm lays them out, so that a program reads its head's steps whole,
and the states the chunks enter are `[B, T // chunk, H, P, N]`.

Each kernel is a launch (`dew.nn.kernels.tuning.KernelOp`) whose config is the fastest measured at
Nemotron 3's shapes on an H100 among those mamba_ssm's own autotuner lists for it (its `PICKS`,
`_picks`).
"""

import dataclasses
import functools
from collections.abc import Mapping
from typing import ClassVar

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

from dew.nn import derivative_kinds, derivatives
from dew.nn.kernels import launches, recurrence_algebra as algebra, tuning
from dew.nn.kernels.chunked_launch import read_rows, write_rows
from dew.nn.kernels.fla_gdn import _dot
from dew.nn.kernels.templates import axes
from dew.nn.precision import compensated_add, compensated_difference, compensated_sum, two_sum


@dataclasses.dataclass(frozen=True)
class Tiles:
    """One launch's config: mamba_ssm's BLOCK_SIZE_M, _N and _K in each kernel's own reading (0 where it
    takes none), its warps and pipeline stages, and for the gradients a program sums over a group's
    heads the heads it takes (mamba_ssm's `nheads_per_program`, 0 elsewhere)."""

    bm: int
    bn: int
    bk: int
    warps: int
    stages: int
    heads: int = 0


@dataclasses.dataclass(frozen=True)
class _Launch(tuning.KernelOp):
    """One of the port's fourteen launches, its `Tiles` by operand dtype `PICKS` (`_picks`), fitted to
    the call (`_fitted`). A subclass names its kernel, its tiles and what each block spans (`SPANS`)."""

    config_cls: ClassVar[type[Tiles]] = Tiles
    NAME: ClassVar[str]
    PICKS: ClassVar[Mapping[str, Tiles]]
    HEADS: ClassVar[str] = "x"
    """The argument whose third axis counts the heads a summing kernel's `heads` splits."""
    SPANS: ClassVar[tuple[tuple[str, int] | str | None, ...]] = (None, None, None)
    """What each of `bm`, `bn` and `bk` spans, clipping it: an argument's axis, 'chunk' the chunk
    length, 'state' the flattened state `P * N` of an argument `[..., P, N]` named 'states'."""

    def _size(self, ba, span) -> int:
        if span == "chunk":
            return ba.arguments["chunk"]
        if span == "state":
            return ba.arguments["states"].shape[-1]
        name, axis = span
        return ba.arguments[name].shape[axis]

    def _fitted(self, ba, tiles: Tiles) -> Tiles:
        """`tiles` with each block clipped to the largest power of two dividing what it spans (all of a
        power-of-two width, 8 of Mamba-2 130M's 24 heads), so the blocks tile it whole, and `heads` to
        a group's."""
        blocks = [block if span is None else min(block, (size := self._size(ba, span)) & -size)
                  for block, span in zip((tiles.bm, tiles.bn, tiles.bk), self.SPANS, strict=True)]
        heads = tiles.heads and min(tiles.heads, ba.arguments[self.HEADS].shape[2] // ba.arguments["groups"])
        return dataclasses.replace(tiles, bm=blocks[0], bn=blocks[1], bk=blocks[2], heads=heads)

    def _get_heuristics_config(self, ba) -> Tiles:
        return self._fitted(ba, self.PICKS[_picked(ba)])

    def variants(self, ba) -> tuple[Tiles, ...]:
        """Its derived config, then, for a call of bf16 operands, the scan `MEASURED` timed, mamba_ssm's own
        autotuner's picks on an A100 for its kernel, fitted to the call and the summing kernels' heads the
        derived config's: a tuning run's candidates (`tuning.tune`), each held to the port's gate
        (tests/test_mamba_ssd.py, whose bf16 case pins each). Offered an fp32 call, a pick no run measured at
        fp32 took the tuning run's choice past every gate the fp32 cases hold (row 10882); an fp16 call, which
        takes bf16's heuristic picks (`_picked`), no measured one either (row 11835)."""
        derived = ba.heuristics_config
        operand = _operand(ba)
        bf16 = operand is not None and jnp.dtype(operand.dtype) == jnp.bfloat16
        measured = MEASURED.get(self.NAME, ()) if bf16 else ()
        found = (self._fitted(ba, dataclasses.replace(tiles, heads=derived.heads)) for tiles in measured)
        return tuple(dict.fromkeys((derived, *found)))


MEASURED: Mapping[str, tuple[Tiles, ...]] = {
    "chunk_state": (Tiles(128, 64, 32, 4, 4), Tiles(64, 64, 32, 2, 4)),
    "bmm_chunk": (Tiles(128, 64, 32, 4, 4),),
    "chunk_scan": (Tiles(64, 128, 32, 4, 4), Tiles(32, 64, 32, 2, 5)),
    "chunk_scan_bwd_dstates": (Tiles(128, 128, 32, 4, 4), Tiles(64, 128, 32, 4, 4)),
    "chunk_scan_chunk_state_bwd_dx": (Tiles(128, 128, 32, 4, 4), Tiles(64, 64, 32, 4, 4)),
    "chunk_state_bwd_db": (Tiles(64, 64, 0, 4, 3), Tiles(128, 64, 0, 4, 3)),
    "chunk_scan_bwd_dc": (Tiles(128, 32, 0, 4, 3), Tiles(128, 64, 0, 4, 3)),
    "chunk_scan_bwd_dcb": (Tiles(64, 64, 0, 4, 3), Tiles(32, 64, 0, 4, 3)),
    "bmm_chunk_bwd": (Tiles(64, 128, 32, 4, 4),),
    "chunk_scan_bwd_ddacs_stable": (Tiles(64, 64, 0, 4, 3), Tiles(64, 32, 0, 4, 3)),
}
"""mamba_ssm 2.3.2.post1's own Triton autotuner's picks on an A100 SXM4 40GB for a bf16 scan, by launch: each
launch's BLOCK_SIZE_M, _N and _K (`Tiles`' reading), warps and stages at Nemotron-H 4B's shapes (256-token
chunks, 96 heads of 80, a state of 128) and 30B's (128-token chunks, 64 heads of 64), M-JS-155-a100. The
port's derived configs (an H100's picks, `_picks`) ran its training 1.54 and 1.17 times mamba_ssm's there
(M-JS-144-a100); these are its tuning run's candidates (`_Launch.variants`), no plain run's."""


def _picked(ba) -> str:
    """The operand dtype a call's heuristic configs are picked for (`_Launch.PICKS`): fp32 where its operand
    is fp32 or it has none (the step's kernels), bf16 for a 16-bit one, fp16 taking bf16's."""
    operand = _operand(ba)
    return "float32" if operand is None or jnp.dtype(operand.dtype).itemsize == 4 else "bfloat16"


def _operand(ba):
    """A call's first `[B, T, H, P]`-like operand, None for the step's own kernels: its dtype picks the
    heuristic (fp16 taking bf16's, the step's kernels fp32's), its third axis counts the heads."""
    return next((value for value in ba.arguments.values()
                 if isinstance(value, jax.Array | jax.ShapeDtypeStruct)
                 and jnp.issubdtype(value.dtype, jnp.floating) and value.ndim == 4), None)


def _picks(tiles: Tiles, fp32: Tiles | None = None) -> Mapping[str, Tiles]:
    """A launch's config without a measurement, by operand dtype, `fp32` where it differs from
    `tiles`: the tuner's pick on an H100 at Nemotron 3 Ultra's shapes (one row of 4096 tokens, 256 heads
    of 64 over 8 groups, a state of 128, chunks of 128), each summing kernel taking a group's every head.
    fp32's split products want smaller blocks: at bf16's picks its launches summed 10.6 ms against 5.9
    (TF32x3, the products then).
    mamba_ssm's own autotuner picks the same for seven of the twelve it tunes; its picks for the chunk
    state, the state passing, both `C B^T` products and the chunk scan ran 4% to 70% slower on the port
    there (2026-10-13)."""
    return {"bfloat16": tiles, "float32": tiles if fp32 is None else fp32}


def _row_block(batch: int, length: int, chunk: int, width: int, bm: int, bn: int):
    """A chunk-scan program's row block (`_chunk_scan_kernel`'s and `_dx_kernel`'s grid): its block of `bm`
    rows `m` and head `h` (program axes 0 and 2, axis 0 also counting `width // bn` column blocks), its
    chunk `c` (axis 1, over the batch), the chunk's first token, the tokens it holds (`_limit`) and the
    block's rows."""
    m, h = pl.program_id(0) // (width // bn), pl.program_id(2)
    c = pl.program_id(1) // batch
    start = c * chunk
    return m, h, c, start, _limit(c, length, chunk), pl.ds(start + m * bm, bm)


def _extracted(values):
    """`values` `[rows, n]` split into parts whose sums along a row keep every bit: `(high, low)`, `high`
    each value rounded to a multiple of its row's unit, a power of two past `n` times its largest
    magnitude over 2^23, so any running sum of `high` is exact, and `low` what the rounding left, whose
    sums round only far below it (Rump's ExtractScalar). A row with a non-finite value keeps its values
    whole as `high`. Elementwise and a row maximum: a Triton kernel's own ops, where a sequential loop over
    a tile's columns lowered to garbage on an A100's. The rounded `unit + values` is the split itself, fenced
    (`optimization_barrier`, which Pallas's Triton lowering keeps as interpreted XLA does): unfenced,
    interpreted XLA's fusion contracted the values' product across it, and the whole-chunks initial
    state's gradient was 3.6 times mamba_ssm's distance from float64, 0.79 fenced."""
    largest = jnp.max(jnp.abs(values), axis=1, keepdims=True) * values.shape[1]
    # A power of two at least twice the largest sum, exactly: its exponent's bits alone, times four (an
    # exp2 of a log2's ceiling rounds on a CPU).
    exponent = jax.lax.bitcast_convert_type(jnp.where(largest > 0, largest, 1.0), jnp.int32) & 0x7F800000
    unit = jax.lax.bitcast_convert_type(exponent, jnp.float32) * 4.0
    finite = jnp.isfinite(unit)
    added = jax.lax.optimization_barrier(unit + values)
    high = jnp.where(finite, added - unit, values)
    return high, values - high


def _read(prefix, index) -> tuple:
    """The compensated prefix's `(hi, lo)` at `index` (`prefix` its two refs)."""
    return prefix[0][index], prefix[1][index]


def _limit(c, length: int, chunk: int):
    """The tokens chunk `c` of a row holds (mamba_ssm's `chunk_size_limit`): the constant `chunk` where
    whole chunks tile the rows, so that no load or store takes a mask."""
    return chunk if length % chunk == 0 else jnp.minimum(chunk, length - c * chunk)


def _from(limit, offset):
    """The rows a block from `offset` of a chunk of `limit` tokens holds: all of any block where `limit`
    is the constant whole chunk."""
    return limit if isinstance(limit, int) else limit - offset


def _earlier(seq_ref, start, c):
    """The document the state a chunk enters belongs to: the previous chunk's last token's, the
    initial state's 0 for the first (mamba_ssm's `seq_idx_prev`)."""
    return jnp.where(c > 0, seq_ref[jnp.maximum(start - 1, 0)], 0)


def _causal(row0, rows: int, col0, cols: int, *, strict: bool = False):
    """`[rows, cols]` mask of the pairs whose row (from `row0`) is at or past (`strict`: past) its
    column (from `col0`)."""
    row = row0 + jnp.arange(rows)[:, None]
    col = col0 + jnp.arange(cols)[None, :]
    return row > col if strict else row >= col


def _compiled(warps: int, stages: int):
    from jax.experimental.pallas import triton as plgpu

    return plgpu.CompilerParams(num_warps=warps, num_stages=stages)


def _token(batch: int, padded: int, *, heads: int | None = None):
    """A heads-first per-step `[B, H, Tp]` array's block (the step and its cumulated decay, as
    `_chunk_cumsum_kernel` lays them out) for a grid whose second axis counts `(chunk, row)`: its row's
    `[Tp]` of the grid's head (third axis), or all `heads` `[H, Tp]`."""
    if heads is None:
        return pl.BlockSpec((None, None, padded), lambda i, bc, h: (bc % batch, h, 0))
    return pl.BlockSpec((None, heads, padded), lambda i, bc, s: (bc % batch, 0, 0))


def _documents(batch: int, padded: int):
    return pl.BlockSpec((None, padded), lambda i, bc, h: (bc % batch, 0))


def _chunk_cumsum_kernel(dt_ref, a_ref, *refs, length: int, chunk: int, bh: int):
    """mamba_ssm's `_chunk_cumsum_fwd_kernel` (ssd_chunk_state.py:39-86) without the step's bias,
    softplus and limit, for one chunk of `BH` heads: the step, zero past the row's end, and `A dt`
    cumulated over the chunk as a pair `(hi, lo)`, the running sums of its exactly summed high parts and
    of its low parts (`_extracted`), all fp32 in mamba_ssm's heads-first layout: every decay a kernel reads
    is a difference of two of these sums (`precision.compensated_difference`, `algebra.apart` pairwise),
    which the rounded sum alone gave 530 times the recurrence's distance from float64 after a steep step
    (row 2066).

    With documents, each document in the chunk cumulates its own steps alone, the others' zeroed,
    where mamba_ssm's sum runs on from the chunk's first step: every decay a kernel reads is a
    difference of two of these sums within one document, which an earlier document's steps would
    otherwise enter and leave in rounding, so that a token's output moved with another document's
    values (tests/test_mixers.py, `test_no_token_reaches_another_document`). A chunk inside one
    document takes one sum, as without them."""
    *seq, step_ref, (hi_ref, lo_ref) = refs
    c, h = pl.program_id(1), pl.program_id(2)
    heads = pl.ds(h * bh, bh)
    start = c * chunk
    steps = pl.ds(start, chunk)
    dt = read_rows(dt_ref.at[steps, heads], _limit(c, length, chunk)).astype(jnp.float32).T
    step_ref[:, steps] = dt
    # Each step's decay split so its high parts' running sum is exact (`_extracted`): the prefix's rounded
    # half, and its low parts' sum the compensation.
    parts = _extracted(dt * a_ref[heads].astype(jnp.float32)[:, None])
    if not seq:
        hi_ref[:, steps], lo_ref[:, steps] = two_sum(*(jnp.cumsum(part, axis=1) for part in parts))
        return
    documents = seq[0][steps][None, :]

    def document(d, summed):
        mine = documents == d
        return tuple(total + jnp.where(mine, jnp.cumsum(jnp.where(mine, part, 0.0), axis=1), 0.0)
                     for total, part in zip(summed, parts, strict=True))

    # The documents count up along a row, from the chunk's first step's to its last's; the pair rounded
    # once to its sum and what that dropped (`two_sum`).
    zero = jnp.zeros(parts[0].shape, jnp.float32)
    hi_ref[:, steps], lo_ref[:, steps] = two_sum(*jax.lax.fori_loop(
        seq[0][start], seq[0][start + chunk - 1] + 1, document, (zero, zero)))


class _Cumsum(_Launch):
    """The chunk cumsum's tiles and spans, its forward's and its backward's (`ChunkCumsum`,
    `ChunkCumsumBwd`): one declaration for the pair, which runs over one geometry."""

    PICKS = _picks(Tiles(16, 0, 0, 4, 3))
    SPANS = (("dt", 2), None, None)


class _Passing(_Launch):
    """The state passing's tiles and spans, its forward's and its backward's (`StatePassing`,
    `StatePassingBwd`)."""

    PICKS = _picks(Tiles(512, 0, 0, 4, 3))
    SPANS = ("state", None, None)

    @staticmethod
    def _blocks(states: jax.Array, da: jax.Array, seq: jax.Array | None, size: int) -> tuple:
        """The `[NC, size]` block of a head's chunk states (`rows`), its `[size]` block of one state
        (`whole`), and the specs of what follows them: `da`'s two cumulative sums, the state, and `seq`
        where documents are told by their ids."""
        chunks, padded = states.shape[1], da[0].shape[-1]
        rows = pl.BlockSpec((None, chunks, None, size), lambda i, b, h: (b, 0, h, i))
        whole = pl.BlockSpec((None, None, size), lambda i, b, h: (b, h, i))
        tail = [whole, *([] if seq is None else [pl.BlockSpec((None, padded), lambda i, b, h: (b, 0))])]
        return rows, whole, [(pl.BlockSpec((None, None, padded), lambda i, b, h: (b, h, 0)),) * 2, *tail]


class _StateGradient(_Launch):
    """The state gradients' tiles, the keys' and the queries' (`ChunkStateBwdDb`, `ChunkScanBwdDc`, which
    run one kernel, `_state_gradient`)."""

    PICKS = _picks(Tiles(64, 128, 0, 4, 3, 64), Tiles(64, 64, 0, 4, 3, 64))

    def _get_heuristics_config(self, ba) -> Tiles:
        if not ba.arguments.get('key_major'):
            return super()._get_heuristics_config(ba)
        # The large 64×128 port tiles spill at 255 regs. The live upstream dB/dC kernels
        # cover narrower state columns: move the large state stride into the tile, not a
        # full pre-kernel transpose. Each warp owns fewer live dot and scalar derivative words.
        picked = MEASURED[self.NAME][0]
        heads = ba.arguments[self.HEADS].shape[2] // ba.arguments['groups']
        return self._fitted(ba, dataclasses.replace(picked, heads=heads))


@dataclasses.dataclass(frozen=True)
class ChunkCumsum(_Cumsum):
    """`chunk_cumsum`'s launch (tuning.KernelOp)."""

    NAME = "chunk_cumsum"

    def _fwd(self, dt: jax.Array, A: jax.Array, seq: jax.Array | None, *, chunk: int, interpret: bool,
             config: Tiles, return_residuals: bool = False):
        batch, length, heads = dt.shape
        padded = axes.whole(length, chunk)
        bh = config.bm
        out = pl.BlockSpec((None, bh, padded), lambda b, c, h: (b, h, 0))
        step, da = launches.pallas_call(
            functools.partial(_chunk_cumsum_kernel, length=length, chunk=chunk, bh=bh),
            grid=(batch, padded // chunk, heads // bh),
            in_specs=[pl.BlockSpec((None, length, heads), lambda b, c, h: (b, 0, 0)),
                      pl.BlockSpec((heads,), lambda b, c, h: (0,)),
                      *([] if seq is None else [pl.BlockSpec((None, padded), lambda b, c, h: (b, 0))])],
            out_specs=[out, (out, out)],
            out_shape=[jax.ShapeDtypeStruct((batch, heads, padded), jnp.float32),
                       (jax.ShapeDtypeStruct((batch, heads, padded), jnp.float32),) * 2],
            compiler_params=_compiled(config.warps, config.stages), interpret=interpret,
            name="mamba_chunk_cumsum_fwd",
        )(dt, A, *([] if seq is None else [seq]))
        return (step, da), None


def _chunk_cumsum_bwd_kernel(dacs_ref, ddt_ref, dt_ref, a_ref, out_ref, da_ref, *, length: int,
                             chunk: int, bh: int):
    """mamba_ssm's `_chunk_cumsum_bwd_kernel` (ssd_chunk_state.py:101-174) without the step's bias,
    softplus and limit, for one chunk of `BH` heads: the step's gradient `ddA A + ddt` back in Dew's
    `[T, H]`, and `A`'s `sum ddA dt` over the chunk for XLA to sum, its high parts summed exactly
    (`_extracted`): summed plainly, a steep-then-mild chunk's rate gradient was 2.79 times the
    recurrence's distance from float64, 1.20 compensated (row 2066)."""
    c, h = pl.program_id(1), pl.program_id(2)
    heads = pl.ds(h * bh, bh)
    steps = pl.ds(c * chunk, chunk)
    limit = _limit(c, length, chunk)
    dacs = dacs_ref[:, steps]
    ddt = dacs * a_ref[heads].astype(jnp.float32)[:, None] + ddt_ref[:, steps]
    write_rows(out_ref.at[steps, heads], limit, ddt.T)
    dt = read_rows(dt_ref.at[steps, heads], limit).astype(jnp.float32).T
    high, low = _extracted(dacs * dt)
    da_ref[...] = jnp.sum(high, axis=1) + jnp.sum(low, axis=1)


@dataclasses.dataclass(frozen=True)
class ChunkCumsumBwd(_Cumsum):
    """`chunk_cumsum_bwd`'s launch (tuning.KernelOp)."""

    NAME = "chunk_cumsum_bwd"

    def _fwd(self, dacs: jax.Array, ddt: jax.Array, dt: jax.Array, A: jax.Array, *, chunk: int,
             interpret: bool, config: Tiles, return_residuals: bool = False):
        batch, length, heads = dt.shape
        padded = dacs.shape[-1]
        bh = config.bm
        first = pl.BlockSpec((None, bh, padded), lambda b, c, h: (b, h, 0))
        rows = pl.BlockSpec((None, length, heads), lambda b, c, h: (b, 0, 0))
        out, da = launches.pallas_call(
            functools.partial(_chunk_cumsum_bwd_kernel, length=length, chunk=chunk, bh=bh),
            grid=(batch, padded // chunk, heads // bh),
            in_specs=[first, first, rows, pl.BlockSpec((heads,), lambda b, c, h: (0,))],
            out_specs=[rows, pl.BlockSpec((None, None, bh), lambda b, c, h: (b, c, h))],
            out_shape=[jax.ShapeDtypeStruct(dt.shape, jnp.float32),
                       jax.ShapeDtypeStruct((batch, padded // chunk, heads), jnp.float32)],
            compiler_params=_compiled(config.warps, config.stages), interpret=interpret,
            name="mamba_chunk_cumsum_bwd",
        )(dacs, ddt, dt, A)
        return (out, jnp.sum(da, axis=(0, 1))), None


def _chunk_state_kernel(x_ref, b_ref, dt_ref, da_ref, *refs, batch: int, length: int, chunk: int,
                        bk: int, exact: bool):
    """mamba_ssm's `_chunk_state_fwd_kernel` (ssd_chunk_state.py:191-268) for one chunk of one head and
    a `[BM, BN]` block of its state: the chunk's own write `sum_k x_k (B_k exp(min(acs_last - acs_k,
    0)) dt_k)^T`, `B_k` scaled in fp32 and rounded to `x`'s dtype before its product, a token of an
    earlier document than the chunk's last excluded."""
    *seq, states_ref = refs
    c = pl.program_id(1) // batch
    start = c * chunk
    limit = _limit(c, length, chunk)
    last = _read(da_ref, start + chunk - 1)

    def step(k, acc):
        offset = k * bk
        rows = pl.ds(start + offset, bk)
        x = read_rows(x_ref.at[rows], _from(limit, offset))
        b = read_rows(b_ref.at[rows], _from(limit, offset)).astype(jnp.float32)
        scale = jnp.exp(jnp.minimum(compensated_difference(last, _read(da_ref, rows)), 0.0)) * dt_ref[rows]
        if seq:
            scale = jnp.where(seq[0][rows] == seq[0][start + chunk - 1], scale, 0.0)
        return acc + _dot(x.T, (b * scale[:, None]).astype(x.dtype), exact=exact)

    states_ref[...] = jax.lax.fori_loop(0, chunk // bk, step, jnp.zeros(states_ref.shape, jnp.float32))


def _state_blocks(rows, mat, steps, groups: int, config: Tiles) -> tuple:
    """A state launch's geometry: `rows`' `[B, T, H, P]` batch, length, heads and width, `mat`'s state
    width, `steps`' padded length, the heads a group serves, the config's state-block rows and columns
    `bm` and `bn`, and the state's column blocks."""
    batch, length, heads, width = rows.shape
    state = mat.shape[-1]
    return (batch, length, heads, width, state, steps.shape[-1], heads // groups, config.bm, config.bn,
            state // config.bn)


@dataclasses.dataclass(frozen=True)
class ChunkState(_Launch):
    """`chunk_state`'s launch (tuning.KernelOp)."""

    NAME = "chunk_state"
    PICKS = _picks(Tiles(64, 128, 64, 8, 3), Tiles(64, 64, 32, 2, 4))
    SPANS = (("x", 3), ("b", 3), "chunk")

    def _fwd(self, x: jax.Array, b: jax.Array, dt: jax.Array, da: jax.Array, seq: jax.Array | None, *,
             chunk: int, groups: int, interpret: bool, config: Tiles, return_residuals: bool = False):
        batch, length, heads, width, state, padded, ratio, bm, bn, columns = _state_blocks(
            x, b, dt, groups, config)
        states = launches.pallas_call(
            functools.partial(_chunk_state_kernel, batch=batch, length=length, chunk=chunk, bk=config.bk,
                              exact=interpret),
            grid=(width // bm * columns, batch * (padded // chunk), heads),
            in_specs=[pl.BlockSpec((None, length, None, bm),
                                   lambda mn, bc, h: (bc % batch, 0, h, mn // columns)),
                      pl.BlockSpec((None, length, None, bn),
                                   lambda mn, bc, h: (bc % batch, 0, h // ratio, mn % columns)),
                      _token(batch, padded), (_token(batch, padded),) * 2,
                      *([] if seq is None else [_documents(batch, padded)])],
            out_specs=pl.BlockSpec((None, None, None, bm, bn),
                                   lambda mn, bc, h: (bc % batch, bc // batch, h, mn // columns,
                                                      mn % columns)),
            out_shape=jax.ShapeDtypeStruct((batch, padded // chunk, heads, width, state), jnp.float32),
            compiler_params=_compiled(config.warps, config.stages), interpret=interpret,
            name="mamba_chunk_state_fwd",
        )(x, b, dt, da, *([] if seq is None else [seq]))
        return states, None


def _state_passing_kernel(states_ref, da_ref, h0_ref, *refs, chunk: int):
    """mamba_ssm's `_state_passing_fwd_kernel` (ssd_state_passing.py:29-87) for one row's head and a
    block of its flattened `[P * N]` state: chunk by chunk, store the state the chunk enters in the
    output's dtype, then decay it by the chunk's total and add the chunk's own write, from zero where
    the chunk ends in another document than its predecessor did. What leaves the last chunk is the
    final state, fp32."""
    *seq, out_ref, final_ref = refs

    def step(c, carry):
        state, document = carry
        out_ref[c] = state.astype(out_ref.dtype)
        end = c * chunk + chunk - 1
        scale = jnp.exp(sum(_read(da_ref, end)))
        if seq:
            current = seq[0][end]
            scale = jnp.where(current == document, scale, 0.0)
            document = current
        leaving = scale * state + states_ref[c]
        return leaving, document

    final, _ = jax.lax.fori_loop(0, out_ref.shape[0], step, (h0_ref[...], jnp.int32(0)))
    final_ref[...] = final


@dataclasses.dataclass(frozen=True)
class StatePassing(_Passing):
    """`state_passing`'s launch (tuning.KernelOp)."""

    NAME = "state_passing"

    def _fwd(self, states: jax.Array, da: jax.Array, h0: jax.Array, seq: jax.Array | None, *, chunk: int,
             dtype: str, interpret: bool, config: Tiles, return_residuals: bool = False):
        batch, _, heads, flat = states.shape
        size = config.bm
        rows, final, inputs = self._blocks(states, da, seq, size)
        out_shape = [jax.ShapeDtypeStruct(states.shape, jnp.dtype(dtype)),
                     jax.ShapeDtypeStruct((batch, heads, flat), jnp.float32)]
        outs = launches.pallas_call(
            functools.partial(_state_passing_kernel, chunk=chunk),
            grid=(flat // size, batch, heads),
            in_specs=[rows, *inputs],
            out_specs=[rows, final],
            out_shape=out_shape,
            compiler_params=_compiled(config.warps, config.stages), interpret=interpret,
            name="mamba_state_passing_fwd",
        )(states, da, h0, *([] if seq is None else [seq]))
        return tuple(outs), None


def _bmm_kernel(a_ref, b_ref, *refs, length: int, chunk: int, groups: int, bm: int, bn: int, bk: int,
                exact: bool):
    """mamba_ssm's `_bmm_chunk_fwd_kernel` (ssd_bmm.py:36-93) for one chunk of one group and a `[BM, BN]`
    block of its `C B^T`, fp32, zero between tokens of two documents."""
    *seq, out_ref = refs
    columns = chunk // bn
    m, n = pl.program_id(0) // columns, pl.program_id(0) % columns
    c = pl.program_id(2) // groups
    start = c * chunk
    limit = _limit(c, length, chunk)
    rows_m, rows_n = pl.ds(start + m * bm, bm), pl.ds(start + n * bn, bn)

    def step(k, acc):
        width = pl.ds(k * bk, bk)
        a = read_rows(a_ref.at[rows_m, width], _from(limit, m * bm))
        b = read_rows(b_ref.at[rows_n, width], _from(limit, n * bn))
        return acc + _dot(a, b.T, exact=exact)

    acc = jax.lax.fori_loop(0, a_ref.shape[-1] // bk, step, jnp.zeros((bm, bn), jnp.float32))
    if seq:
        acc = jnp.where(seq[0][rows_m][:, None] == seq[0][rows_n][None, :], acc, 0.0)
    out_ref[...] = acc


@dataclasses.dataclass(frozen=True)
class BmmChunk(_Launch):
    """`bmm_chunk`'s launch (tuning.KernelOp)."""

    NAME = "bmm_chunk"
    PICKS = _picks(Tiles(128, 128, 64, 8, 3), Tiles(64, 128, 32, 4, 4))
    SPANS = ("chunk", "chunk", ("a", 3))

    def _fwd(self, a: jax.Array, b: jax.Array, seq: jax.Array | None, *, chunk: int, padded: int,
             interpret: bool, config: Tiles, return_residuals: bool = False):
        batch, length, groups, state = a.shape
        chunks = padded // chunk
        bm, bn = config.bm, config.bn
        columns = chunk // bn
        grouped = pl.BlockSpec((None, length, None, state), lambda mn, row, cg: (row, 0, cg % groups, 0))
        cb = launches.pallas_call(
            functools.partial(_bmm_kernel, length=length, chunk=chunk, groups=groups, bm=bm, bn=bn,
                              bk=config.bk, exact=interpret),
            grid=(chunk // bm * columns, batch, chunks * groups),
            in_specs=[grouped, grouped,
                      *([] if seq is None else [pl.BlockSpec((None, padded), lambda mn, row, cg: (row, 0))])],
            out_specs=pl.BlockSpec((None, None, None, bm, bn),
                                   lambda mn, row, cg: (row, cg // groups, cg % groups, mn // columns,
                                                        mn % columns)),
            out_shape=jax.ShapeDtypeStruct((batch, chunks, groups, chunk, chunk), jnp.float32),
            compiler_params=_compiled(config.warps, config.stages), interpret=interpret,
            name="mamba_bmm_chunk_fwd",
        )(a, b, *([] if seq is None else [seq]))
        return cb, None


def _chunk_scan_kernel(cb_ref, x_ref, dt_ref, da_ref, c_ref, states_ref, d_ref, *refs, batch: int,
                       length: int, chunk: int, width: int, bm: int, bn: int, bk: int, exact: bool):
    """mamba_ssm's `_chunk_scan_fwd_kernel` (ssd_chunk_scan.py:48-180) without `z`, for one chunk of one
    head and a `[BM, BN]` block of its output: the state the chunk entered read through `C`, rounded
    to `C`'s dtype and decayed to each row by `exp(acs)` (zero for a row of a later document); then the
    causal `sum_k CB_mk exp(min(acs_m - acs_k, 0)) dt_k x_k` over the chunk's rows, each `CB` block
    weighted in fp32 and rounded to `x`'s dtype before its product; then `D x`; stored fp32."""
    *seq, out_ref = refs
    m, h, c, start, limit, rows = _row_block(batch, length, chunk, width, bm, bn)
    da_m = _read(da_ref, rows)
    scale = jnp.exp(sum(da_m))
    if seq:
        scale = jnp.where(seq[0][rows] == _earlier(seq[0], start, c), scale, 0.0)
    state = c_ref.shape[-1]
    # One product over the whole state up to 128 wide, mamba_ssm's BLOCK_SIZE_DSTATE; `bk` at a time past it.
    span = state if state <= 128 else bk
    acc = jnp.zeros((bm, bn), jnp.float32)
    for k in range(state // span):
        part = pl.ds(k * span, span)
        cm = read_rows(c_ref.at[rows, part], _from(limit, m * bm))
        acc = acc + _dot(cm, states_ref[:, part].astype(cm.dtype).T, exact=exact)
    acc = acc * scale[:, None]

    def step(k, acc):
        offset = k * bk
        steps = pl.ds(start + offset, bk)
        cb = cb_ref[pl.ds(m * bm, bm), pl.ds(offset, bk)]
        cb = cb * jnp.exp(jnp.minimum(algebra.apart(*da_m, *_read(da_ref, steps)), 0.0))
        cb = cb * dt_ref[steps][None, :]
        cb = jnp.where(_causal(m * bm, bm, offset, bk), cb, 0.0).astype(x_ref.dtype)
        return acc + _dot(cb, read_rows(x_ref.at[steps], _from(limit, offset)), exact=exact)

    acc = jax.lax.fori_loop(0, ((m + 1) * bm + bk - 1) // bk, step, acc)
    taken = _from(limit, m * bm)
    acc = acc + read_rows(x_ref.at[rows], taken).astype(jnp.float32) * d_ref[h]
    write_rows(out_ref.at[rows], taken, acc)


@dataclasses.dataclass(frozen=True)
class ChunkScan(_Launch):
    """`chunk_scan`'s launch (tuning.KernelOp)."""

    NAME = "chunk_scan"
    PICKS = _picks(Tiles(64, 64, 32, 2, 4), Tiles(64, 64, 32, 4, 4))
    SPANS = ("chunk", ("x", 3), "chunk")

    def _fwd(self, cb: jax.Array, x: jax.Array, dt: jax.Array, da: jax.Array, c: jax.Array, states: jax.Array,
             d: jax.Array, seq: jax.Array | None, *, chunk: int, interpret: bool, config: Tiles,
             return_residuals: bool = False):
        batch, length, heads, width = x.shape
        groups, state = c.shape[2:]
        padded = dt.shape[-1]
        ratio = heads // groups
        bm, bn = config.bm, config.bn
        columns = width // bn
        headed = pl.BlockSpec((None, length, None, bn), lambda mn, bc, h: (bc % batch, 0, h, mn % columns))
        out = launches.pallas_call(
            functools.partial(_chunk_scan_kernel, batch=batch, length=length, chunk=chunk, width=width,
                              bm=bm, bn=bn, bk=config.bk, exact=interpret),
            grid=(chunk // bm * columns, batch * (padded // chunk), heads),
            in_specs=[pl.BlockSpec((None, None, None, chunk, chunk),
                                   lambda mn, bc, h: (bc % batch, bc // batch, h // ratio, 0, 0)),
                      headed, _token(batch, padded), (_token(batch, padded),) * 2,
                      pl.BlockSpec((None, length, None, state),
                                   lambda mn, bc, h: (bc % batch, 0, h // ratio, 0)),
                      pl.BlockSpec((None, None, None, bn, state),
                                   lambda mn, bc, h: (bc % batch, bc // batch, h, mn % columns, 0)),
                      pl.BlockSpec((heads,), lambda mn, bc, h: (0,)),
                      *([] if seq is None else [_documents(batch, padded)])],
            out_specs=headed,
            out_shape=jax.ShapeDtypeStruct(x.shape, jnp.float32),
            compiler_params=_compiled(config.warps, config.stages), interpret=interpret,
            name="mamba_chunk_scan_fwd",
        )(cb, x, dt, da, c, states, d, *([] if seq is None else [seq]))
        return out, None


def _dstates_kernel(dout_ref, c_ref, da_ref, *refs, batch: int, length: int, chunk: int, bk: int,
                    exact: bool):
    """mamba_ssm's `_chunk_scan_bwd_dstates_kernel` (ssd_chunk_scan.py:448-513) for one chunk of one head
    and a `[BM, BN]` block: the gradient of the state the chunk entered through its output, `sum_k
    (dout_k exp(acs_k))^T C_k`, each `dout_k` scaled in fp32 and rounded to its dtype, a token of a
    later document than the state's excluded."""
    *seq, out_ref = refs
    c = pl.program_id(1) // batch
    start = c * chunk
    limit = _limit(c, length, chunk)
    earlier = _earlier(seq[0], start, c) if seq else None

    def step(k, acc):
        offset = k * bk
        rows = pl.ds(start + offset, bk)
        dout = read_rows(dout_ref.at[rows], _from(limit, offset))
        scale = jnp.exp(sum(_read(da_ref, rows)))
        if seq:
            scale = jnp.where(seq[0][rows] == earlier, scale, 0.0)
        dout = (dout.astype(jnp.float32) * scale[:, None]).astype(dout.dtype)
        cm = read_rows(c_ref.at[rows], _from(limit, offset)).astype(dout.dtype)
        # IEEE products, mamba_ssm's: where a document begins, its carry is zero and the state's gradient
        # is this sum alone, which TF32x3 put at 1.52 times mamba_ssm's distance from float64 on an A100
        # (the initial state's, packed documents; IEEE 0.98).
        return acc + _dot(dout.T, cm, exact=exact, ieee=True)

    out_ref[...] = jax.lax.fori_loop(0, chunk // bk, step, jnp.zeros(out_ref.shape, jnp.float32))


@dataclasses.dataclass(frozen=True)
class ChunkScanBwdDstates(_Launch):
    """`chunk_scan_bwd_dstates`'s launch (tuning.KernelOp)."""

    NAME = "chunk_scan_bwd_dstates"
    PICKS = _picks(Tiles(64, 128, 32, 4, 4), Tiles(64, 64, 32, 2, 4))
    SPANS = (("dout", 3), ("c", 3), "chunk")

    def _fwd(self, dout: jax.Array, c: jax.Array, da: jax.Array, seq: jax.Array | None, *, chunk: int,
             interpret: bool, config: Tiles, return_residuals: bool = False):
        batch, length, heads, width = dout.shape
        groups, state = c.shape[2:]
        padded = da[0].shape[-1]
        ratio = heads // groups
        bm, bn = config.bm, config.bn
        columns = state // bn
        dstates = launches.pallas_call(
            functools.partial(_dstates_kernel, batch=batch, length=length, chunk=chunk, bk=config.bk,
                              exact=interpret),
            grid=(width // bm * columns, batch * (padded // chunk), heads),
            in_specs=[pl.BlockSpec((None, length, None, bm),
                                   lambda mn, bc, h: (bc % batch, 0, h, mn // columns)),
                      pl.BlockSpec((None, length, None, bn),
                                   lambda mn, bc, h: (bc % batch, 0, h // ratio, mn % columns)),
                      (_token(batch, padded),) * 2, *([] if seq is None else [_documents(batch, padded)])],
            out_specs=pl.BlockSpec((None, None, None, bm, bn),
                                   lambda mn, bc, h: (bc % batch, bc // batch, h, mn // columns,
                                                      mn % columns)),
            out_shape=jax.ShapeDtypeStruct((batch, padded // chunk, heads, width, state), jnp.float32),
            compiler_params=_compiled(config.warps, config.stages), interpret=interpret,
            name="mamba_chunk_scan_bwd_dstates",
        )(dout, c, da, *([] if seq is None else [seq]))
        return dstates, None


def _state_passing_bwd_kernel(dout_ref, states_ref, da_ref, dfinal_ref, *refs, chunk: int):
    """mamba_ssm's `_state_passing_bwd_kernel` (ssd_state_passing.py:101-193) with an initial state and
    the states converted, for one row's head and a block of its flattened state: chunk by chunk from
    the last, store the gradient of the state the chunk leaves in the output's dtype and the state it
    entered in the same, the gradient of the chunk's total decay `exp(total) (entered . dleave)`, then
    `dleave <- exp(total) dleave + dentered`, with no decay where the chunk ends in another document
    than its predecessor did. What leaves the first chunk is the initial state's gradient."""
    *seq, dstates_ref, dtotal_ref, dinit_ref, converted_ref = refs
    chunks = dstates_ref.shape[0]
    document = seq[0][seq[0].shape[0] - 1] if seq else jnp.int32(0)

    def step(i, carry):
        dstate, document = carry
        c = chunks - 1 - i
        dstates_ref[c] = dstate.astype(dstates_ref.dtype)
        entered = states_ref[c]
        converted_ref[c] = entered.astype(converted_ref.dtype)
        scale = jnp.exp(sum(_read(da_ref, c * chunk + chunk - 1)))
        if seq:
            earlier = _earlier(seq[0], c * chunk, c)
            scale = jnp.where(earlier == document, scale, 0.0)
            document = earlier
        dtotal_ref[c] = jnp.sum(entered * dstate) * scale
        dentered = scale * dstate + dout_ref[c]
        return dentered, document

    dinit, _ = jax.lax.fori_loop(0, chunks, step, (dfinal_ref[...], document))
    dinit_ref[...] = dinit


@dataclasses.dataclass(frozen=True)
class StatePassingBwd(_Passing):
    """`state_passing_bwd`'s launch (tuning.KernelOp)."""

    NAME = "state_passing_bwd"

    def _fwd(self, dout: jax.Array, states: jax.Array, da: jax.Array, dfinal: jax.Array,
             seq: jax.Array | None, *, chunk: int, dtype: str, interpret: bool, config: Tiles,
             return_residuals: bool = False):
        batch, chunks, heads, flat = states.shape
        size = config.bm
        rows, whole, inputs = self._blocks(states, da, seq, size)
        out_shape = [jax.ShapeDtypeStruct(states.shape, jnp.dtype(dtype)),
                     jax.ShapeDtypeStruct((batch, heads, chunks, flat // size), jnp.float32),
                     jax.ShapeDtypeStruct((batch, heads, flat), jnp.float32),
                     jax.ShapeDtypeStruct(states.shape, jnp.dtype(dtype))]
        dstates, dtotal, dinit, converted = launches.pallas_call(
            functools.partial(_state_passing_bwd_kernel, chunk=chunk),
            grid=(flat // size, batch, heads),
            in_specs=[rows, rows, *inputs],
            out_specs=[rows, pl.BlockSpec((None, None, chunks, None), lambda i, b, h: (b, h, 0, i)), whole,
                       rows],
            out_shape=out_shape,
            compiler_params=_compiled(config.warps, config.stages), interpret=interpret,
            name="mamba_state_passing_bwd",
        )(dout, states, da, dfinal, *([] if seq is None else [seq]))
        return (dstates, jnp.sum(dtotal, axis=-1), dinit, converted), None


def _dx_kernel(x_ref, cb_ref, dout_ref, dt_ref, da_ref, d_ref, b_ref, dstates_ref, *refs, batch: int,
               length: int, chunk: int, width: int, bm: int, bn: int, bk: int, exact: bool):
    """mamba_ssm's `_chunk_scan_chunk_state_bwd_dx_kernel` (ssd_combined.py:92-254) for one chunk of one
    head and a `[BM, BN]` block of `x`: the gradient through the state the chunk leaves, `B_m dleave^T`
    decayed by `exp(min(acs_last - acs_m, 0))`, plus the causal `sum_k CB_km exp(min(acs_k - acs_m, 0))
    dout_k` over the chunk's later rows (`CB` weighted in fp32, rounded to `dout`'s dtype), times
    `dt_m`, plus `D dout_m`; `dt`'s gradient `sum_p (...) x_m` and `D`'s `sum_p dout x` per row, for
    XLA to sum."""
    *seq, dx_ref, ddt_ref, dd_ref = refs
    m, h, _, start, limit, rows = _row_block(batch, length, chunk, width, bm, bn)
    taken = _from(limit, m * bm)
    da_m = _read(da_ref, rows)
    scale = jnp.exp(jnp.minimum(compensated_difference(_read(da_ref, start + chunk - 1), da_m), 0.0))
    if seq:
        scale = jnp.where(seq[0][rows] == seq[0][start + chunk - 1], scale, 0.0)
    state = b_ref.shape[-1]
    span = state if state <= 128 else bk
    acc = jnp.zeros((bm, bn), jnp.float32)
    for k in range(state // span):
        part = pl.ds(k * span, span)
        bmat = read_rows(b_ref.at[rows, part], taken)
        acc = acc + _dot(bmat, dstates_ref[:, part].astype(bmat.dtype).T, exact=exact)
    acc = acc * scale[:, None]

    def step(k, acc):
        offset = m * bm + k * bk
        steps = pl.ds(start + offset, bk)
        cb = cb_ref[pl.ds(offset, bk), pl.ds(m * bm, bm)].T
        cb = cb * jnp.exp(jnp.minimum(algebra.apart(*_read(da_ref, steps), *da_m), 0.0).T)
        cb = jnp.where(_causal(offset, bk, m * bm, bm).T, cb, 0.0).astype(dout_ref.dtype)
        return acc + _dot(cb, read_rows(dout_ref.at[steps], _from(limit, offset)), exact=exact)

    acc = jax.lax.fori_loop(0, (chunk - m * bm + bk - 1) // bk, step, acc)
    dx = acc * dt_ref[rows][:, None]
    dout = read_rows(dout_ref.at[rows], taken).astype(jnp.float32)
    write_rows(dx_ref.at[rows], taken, dx + dout * d_ref[h])
    x = read_rows(x_ref.at[rows], taken).astype(jnp.float32)
    dd_ref[rows] = jnp.sum(dout * x, axis=1)
    ddt_ref[rows] = jnp.sum(acc * x, axis=1)


@dataclasses.dataclass(frozen=True)
class ChunkScanChunkStateBwdDx(_Launch):
    """`chunk_scan_chunk_state_bwd_dx`'s launch (tuning.KernelOp)."""

    NAME = "chunk_scan_chunk_state_bwd_dx"
    PICKS = _picks(Tiles(32, 64, 32, 4, 5), Tiles(64, 64, 32, 4, 4))
    SPANS = ("chunk", ("x", 3), "chunk")

    def _fwd(self, x: jax.Array, cb: jax.Array, dout: jax.Array, dt: jax.Array, da: jax.Array, d: jax.Array,
             b: jax.Array, dstates: jax.Array, seq: jax.Array | None, *, chunk: int, interpret: bool,
             config: Tiles, return_residuals: bool = False):
        batch, length, heads, width = x.shape
        groups, state = b.shape[2:]
        padded = dt.shape[-1]
        chunks = padded // chunk
        ratio = heads // groups
        bm, bn = config.bm, config.bn
        columns = width // bn
        headed = pl.BlockSpec((None, length, None, bn), lambda mn, bc, h: (bc % batch, 0, h, mn % columns))
        dx, ddt, dd = launches.pallas_call(
            functools.partial(_dx_kernel, batch=batch, length=length, chunk=chunk, width=width, bm=bm, bn=bn,
                              bk=config.bk, exact=interpret),
            grid=(chunk // bm * columns, batch * chunks, heads),
            in_specs=[headed,
                      pl.BlockSpec((None, None, None, chunk, chunk),
                                   lambda mn, bc, h: (bc % batch, bc // batch, h // ratio, 0, 0)),
                      headed, _token(batch, padded), (_token(batch, padded),) * 2,
                      pl.BlockSpec((heads,), lambda mn, bc, h: (0,)),
                      pl.BlockSpec((None, length, None, state),
                                   lambda mn, bc, h: (bc % batch, 0, h // ratio, 0)),
                      pl.BlockSpec((None, None, None, bn, state),
                                   lambda mn, bc, h: (bc % batch, bc // batch, h, mn % columns, 0)),
                      *([] if seq is None else [_documents(batch, padded)])],
            out_specs=[headed,
                       pl.BlockSpec((None, None, None, padded),
                                    lambda mn, bc, h: (mn % columns, bc % batch, h, 0)),
                       pl.BlockSpec((None, None, None, padded),
                                    lambda mn, bc, h: (mn % columns, bc % batch, h, 0))],
            out_shape=[jax.ShapeDtypeStruct(x.shape, x.dtype),
                       jax.ShapeDtypeStruct((columns, batch, heads, padded), jnp.float32),
                       jax.ShapeDtypeStruct((columns, batch, heads, padded), jnp.float32)],
            compiler_params=_compiled(config.warps, config.stages), interpret=interpret,
            name="mamba_chunk_scan_chunk_state_bwd_dx",
        )(x, cb, dout, dt, da, d, b, dstates, *([] if seq is None else [seq]))
        # D's gradient each token's, summed over the tokens, rows and column blocks rounding once
        # (`compensated_sum`): one fp32 sum of every token's put D 1.60 times mamba_ssm's distance from
        # float64 (wide-state-documents, 1280 seeds), whose sum is a block's and then torch's over the
        # blocks (ssd_combined.py:335-337).
        return (dx, jnp.sum(ddt, axis=0), compensated_sum(dd, (0, 1, 3))), None


def _heads_of(s, g, *, ratio: int, heads: int):
    """The first head and the count of heads program `(s, g)` of a summing kernel takes: split `s` of
    group `g`'s `ratio` heads, `heads` a split, the last split the rest."""
    count = heads if ratio % heads == 0 else jnp.minimum(heads, ratio - s * heads)
    return g * ratio + s * heads, count


def _state_gradient_kernel(left_ref, states_ref, mat_ref, *refs, leaving: bool, batch: int, length: int,
                           chunk: int, groups: int, ratio: int, heads: int, state: int, bm: int, bn: int,
                           exact: bool, key_major: bool):
    """mamba_ssm's `_chunk_state_bwd_db_kernel` (ssd_chunk_state.py:397-497) with `B` where `leaving`,
    else its `_chunk_scan_bwd_dc_kernel` (ssd_chunk_scan.py:529-618) with `C`, for one chunk of one
    split of a group's heads and a `[BM, BN]` block of `B`'s or `C`'s gradient: over the split's heads,
    the token's left operand (`x`, `dout`) times the state's gradient the chunk leaves with or the
    state it entered (in the operand's dtype), scaled by the decay from the token to the chunk's end
    and the token's step, `exp(min(acs_last - acs_m, 0)) dt_m` (zero for a token of an earlier
    document than the chunk's last), or by the decay from the chunk's start, `exp(acs_m)` (zero for a
    token of a later document than the entered state's), summed; and per head the gradient of that
    decay's exponent, its row's sum with `B_m` or `C_m`, unshifted (XLA cumulates it,
    `_decay_gradient`). `refs` hold the step where `leaving`, the cumulated decay, the documents if
    any, then the two outputs."""
    dt_ref = refs[0] if leaving else None
    da_ref, *seq = refs[int(leaving):-2]
    grad_ref, dacs_ref = refs[-2:]
    columns = state // bn
    m = pl.program_id(0) // columns
    c = pl.program_id(1) // batch
    split, group = pl.program_id(2) // groups, pl.program_id(2) % groups
    first, count = _heads_of(split, group, ratio=ratio, heads=heads)
    start = c * chunk
    limit = _limit(c, length, chunk)
    rows = pl.ds(start + m * bm, bm)
    taken = _from(limit, m * bm)
    mat = read_rows(mat_ref.at[rows], taken).astype(jnp.float32)
    # The tokens of the chunk's last document (mamba_ssm's `seq_idx_m == seq_idx_last`), or of the
    # entered state's (`seq_idx_m == seq_idx_prev`).
    same = True
    if seq:
        same = seq[0][rows] == (seq[0][start + chunk - 1] if leaving else _earlier(seq[0], start, c))

    def head(i, acc):
        h = first + i
        left = read_rows(left_ref.at[rows, h], taken)
        planes = states_ref if isinstance(states_ref, tuple) else (states_ref,)
        def state_dot(plane):
            raw = plane[h]
            return _dot(left, (raw.T if key_major else raw).astype(left.dtype), exact=exact)
        grad = state_dot(planes[0])
        for residual in planes[1:]:
            grad = grad + state_dot(residual)
        if leaving:
            last = _read(da_ref, (h, start + chunk - 1))
            decay = jnp.exp(jnp.minimum(compensated_difference(last, _read(da_ref, (h, rows))), 0.0))
        else:
            decay = jnp.exp(sum(_read(da_ref, (h, rows))))
        scale = jnp.where(same, decay, 0.0)
        if dt_ref is not None:
            scale = scale * dt_ref[h, rows]
        grad = grad * scale[:, None]
        dacs_ref[h, rows] = jnp.sum(grad * mat, axis=1)
        return acc + grad

    write_rows(grad_ref.at[rows], taken, jax.lax.fori_loop(0, count, head, jnp.zeros((bm, bn), jnp.float32)))


def _state_gradient(left, states, mat, dt, da, seq, *, chunk: int, groups: int, interpret: bool,
                    config: Tiles, name: str, residual=None, key_major: bool = False):
    """`_state_gradient_kernel`'s launch: `B`'s gradient where the step `dt` is given, else `C`'s, and
    each head's decay-exponent gradient, the head splits' and the state blocks' workspaces summed."""
    batch, length, heads, width, state, padded, ratio, bm, bn, columns = _state_blocks(
        left, mat, da[0], groups, config)
    splits = -(-ratio // config.heads)
    steps = [] if dt is None else [dt]
    if key_major:
        state_spec = pl.BlockSpec((None, None, heads, bn, width),
                                  lambda mn, bc, sg: (bc % batch, bc // batch, 0, mn % columns, 0))
    else:
        state_spec = pl.BlockSpec((None, None, heads, width, bn),
                                  lambda mn, bc, sg: (bc % batch, bc // batch, 0, 0, mn % columns))
    grad, dacs = launches.pallas_call(
        functools.partial(_state_gradient_kernel, leaving=dt is not None, batch=batch, length=length,
                          chunk=chunk, groups=groups, ratio=ratio, heads=config.heads, state=state, bm=bm,
                          bn=bn, exact=interpret, key_major=key_major),
        grid=(chunk // bm * columns, batch * (padded // chunk), splits * groups),
        in_specs=[pl.BlockSpec((None, length, heads, width), lambda mn, bc, sg: (bc % batch, 0, 0, 0)),
                  state_spec if residual is None else (state_spec, state_spec),
                  pl.BlockSpec((None, length, None, bn),
                               lambda mn, bc, sg: (bc % batch, 0, sg % groups, mn % columns)),
                  *[_token(batch, padded, heads=heads)] * len(steps),
                  (_token(batch, padded, heads=heads),) * 2,
                  *([] if seq is None else [_documents(batch, padded)])],
        out_specs=[pl.BlockSpec((None, length, None, None, bn),
                                lambda mn, bc, sg: (bc % batch, 0, sg // groups, sg % groups, mn % columns)),
                   pl.BlockSpec((None, None, heads, padded),
                                lambda mn, bc, sg: (mn % columns, bc % batch, 0, 0))],
        out_shape=[jax.ShapeDtypeStruct((batch, length, splits, groups, state), jnp.float32),
                   jax.ShapeDtypeStruct((columns, batch, heads, padded), jnp.float32)],
        compiler_params=_compiled(config.warps, config.stages), interpret=interpret, name=name,
    )(left, states if residual is None else (states, residual), mat, *steps, da,
      *([] if seq is None else [seq]))
    return (jnp.sum(grad, axis=2), jnp.sum(dacs, axis=0)), None


@dataclasses.dataclass(frozen=True)
class ChunkStateBwdDb(_StateGradient):
    """`chunk_state_bwd_db`'s launch (tuning.KernelOp, `_state_gradient`)."""

    NAME = "chunk_state_bwd_db"
    SPANS = ("chunk", ("b", 3), None)

    def _fwd(self, x: jax.Array, dstates: jax.Array, b: jax.Array, dt: jax.Array, da: jax.Array,
             seq: jax.Array | None, *, chunk: int, groups: int, interpret: bool, config: Tiles,
             residual=None, key_major: bool = False, return_residuals: bool = False):
        return _state_gradient(x, dstates, b, dt, da, seq, chunk=chunk, groups=groups, interpret=interpret,
                               config=config, name="mamba_chunk_state_bwd_db", residual=residual,
                               key_major=key_major)


@dataclasses.dataclass(frozen=True)
class ChunkScanBwdDc(_StateGradient):
    """`chunk_scan_bwd_dc`'s launch (tuning.KernelOp, `_state_gradient`)."""

    NAME = "chunk_scan_bwd_dc"
    HEADS = "dout"
    SPANS = ("chunk", ("c", 3), None)

    def _fwd(self, dout: jax.Array, states: jax.Array, c: jax.Array, da: jax.Array, seq: jax.Array | None, *,
             chunk: int, groups: int, interpret: bool, config: Tiles, residual=None, key_major: bool = False,
             return_residuals: bool = False):
        return _state_gradient(dout, states, c, None, da, seq, chunk=chunk, groups=groups,
                               interpret=interpret, config=config, name='mamba_chunk_scan_bwd_dc',
                               residual=residual, key_major=key_major)


def _dcb_kernel(x_ref, dout_ref, dt_ref, da_ref, *refs, batch: int, length: int, chunk: int, groups: int,
                ratio: int, heads: int, bm: int, bn: int, exact: bool):
    """mamba_ssm's `_chunk_scan_bwd_dcb_kernel` (ssd_chunk_scan.py:773-875) without the decay's gradient,
    for one chunk of one split of a group's heads and a `[BM, BN]` block of `C B^T`'s gradient: over the
    split's heads, `dout_m . x_n` times `dt_n exp(min(acs_m - acs_n, 0))`, summed, kept on and below
    the diagonal within a document; a block wholly above the diagonal stores zeros."""
    *seq, dcb_ref = refs
    columns = chunk // bn
    m, n = pl.program_id(0) // columns, pl.program_id(0) % columns
    c = pl.program_id(1) // batch
    split, group = pl.program_id(2) // groups, pl.program_id(2) % groups

    @pl.when(n * bn >= (m + 1) * bm)
    def _():
        dcb_ref[...] = jnp.zeros(dcb_ref.shape, dcb_ref.dtype)

    @pl.when(n * bn < (m + 1) * bm)
    def _():
        first, count = _heads_of(split, group, ratio=ratio, heads=heads)
        start = c * chunk
        limit = _limit(c, length, chunk)
        rows_m, rows_n = pl.ds(start + m * bm, bm), pl.ds(start + n * bn, bn)

        def head(i, acc):
            h = first + i
            dout = read_rows(dout_ref.at[rows_m, h], _from(limit, m * bm))
            x = read_rows(x_ref.at[rows_n, h], _from(limit, n * bn))
            dcb = _dot(dout, x.T, exact=exact) * dt_ref[h, rows_n][None, :]
            pairs = algebra.apart(*_read(da_ref, (h, rows_m)), *_read(da_ref, (h, rows_n)))
            decay = jnp.exp(jnp.minimum(pairs, 0.0))
            return compensated_add(acc, (dcb * decay, jnp.zeros((bm, bn), jnp.float32)))

        # The group's heads summed with their roundings kept: one fp32 accumulator's serial sum over 64
        # heads put the queries' and keys' gradients 1.5 to 2.1 times the recurrence's distance from
        # float64 under decays near zero and aligned keys, 0.70 and 1.05 compensated (row 2066).
        acc = sum(jax.lax.fori_loop(0, count, head, (jnp.zeros((bm, bn), jnp.float32),) * 2))
        if seq:
            acc = jnp.where(seq[0][rows_m][:, None] == seq[0][rows_n][None, :], acc, 0.0)
        dcb_ref[...] = jnp.where(_causal(m * bm, bm, n * bn, bn), acc, 0.0)


@dataclasses.dataclass(frozen=True)
class ChunkScanBwdDcb(_Launch):
    """`chunk_scan_bwd_dcb`'s launch (tuning.KernelOp)."""

    NAME = "chunk_scan_bwd_dcb"
    PICKS = _picks(Tiles(64, 64, 0, 4, 3, 64))
    SPANS = ("chunk", "chunk", None)

    def _fwd(self, x: jax.Array, dout: jax.Array, dt: jax.Array, da: jax.Array, seq: jax.Array | None, *,
             chunk: int, groups: int, interpret: bool, config: Tiles, return_residuals: bool = False):
        batch, length, heads, width = x.shape
        padded = dt.shape[-1]
        chunks = padded // chunk
        ratio = heads // groups
        bm, bn = config.bm, config.bn
        columns = chunk // bn
        splits = -(-ratio // config.heads)
        rows = pl.BlockSpec((None, length, heads, width), lambda mn, bc, sg: (bc % batch, 0, 0, 0))
        dcb = launches.pallas_call(
            functools.partial(_dcb_kernel, batch=batch, length=length, chunk=chunk, groups=groups,
                              ratio=ratio, heads=config.heads, bm=bm, bn=bn, exact=interpret),
            grid=(chunk // bm * columns, batch * chunks, splits * groups),
            in_specs=[rows, rows, _token(batch, padded, heads=heads),
                      (_token(batch, padded, heads=heads),) * 2,
                      *([] if seq is None else [_documents(batch, padded)])],
            out_specs=pl.BlockSpec((None, None, None, None, bm, bn),
                                   lambda mn, bc, sg: (bc % batch, bc // batch, sg // groups, sg % groups,
                                                       mn // columns, mn % columns)),
            out_shape=jax.ShapeDtypeStruct((batch, chunks, splits, groups, chunk, chunk), jnp.float32),
            compiler_params=_compiled(config.warps, config.stages), interpret=interpret,
            name="mamba_chunk_scan_bwd_dcb",
        )(x, dout, dt, da, *([] if seq is None else [seq]))
        return jnp.sum(dcb, axis=2), None


def _bmm_bwd_kernel(a_ref, dout_ref, res_ref, out_ref, *, length: int, chunk: int, groups: int, state: int,
                    transposed: bool, bm: int, bn: int, bk: int, exact: bool):
    """mamba_ssm's `_bmm_chunk_bwd_kernel` (ssd_bmm.py:110-162) with its residual, for one chunk of one
    group and a `[BM, BN]` block: `sum_k G_km a_k` plus the residual, in `a`'s dtype, `G` the gradient
    of `C B^T` (B's gradient from `C`) or its transpose (`transposed`, C's from `B`), each block rounded
    to `a`'s dtype before its product."""
    columns = state // bn
    m = pl.program_id(0) // columns
    c = pl.program_id(2) // groups
    start = c * chunk
    limit = _limit(c, length, chunk)
    rows = pl.ds(start + m * bm, bm)

    def step(k, acc):
        offset = k * bk
        if transposed:
            g = dout_ref[pl.ds(m * bm, bm), pl.ds(offset, bk)]
        else:
            g = dout_ref[pl.ds(offset, bk), pl.ds(m * bm, bm)].T
        a = read_rows(a_ref.at[pl.ds(start + offset, bk)], _from(limit, offset))
        return acc + _dot(g.astype(a.dtype), a, exact=exact)

    acc = jax.lax.fori_loop(0, chunk // bk, step, jnp.zeros((bm, bn), jnp.float32))
    taken = _from(limit, m * bm)
    write_rows(out_ref.at[rows], taken, acc + read_rows(res_ref.at[rows], taken))


@dataclasses.dataclass(frozen=True)
class BmmChunkBwd(_Launch):
    """`bmm_chunk_bwd`'s launch (tuning.KernelOp)."""

    NAME = "bmm_chunk_bwd"
    PICKS = _picks(Tiles(64, 128, 32, 4, 4), Tiles(128, 64, 32, 4, 4))
    SPANS = ("chunk", ("a", 3), "chunk")

    def _fwd(self, a: jax.Array, dout: jax.Array, residual: jax.Array, *, chunk: int, transposed: bool,
             interpret: bool, config: Tiles, return_residuals: bool = False):
        batch, length, groups, state = a.shape
        chunks = dout.shape[1]
        bm, bn = config.bm, config.bn
        columns = state // bn
        grouped = pl.BlockSpec((None, length, None, bn),
                               lambda mn, row, cg: (row, 0, cg % groups, mn % columns))
        out = launches.pallas_call(
            functools.partial(_bmm_bwd_kernel, length=length, chunk=chunk, groups=groups, state=state,
                              transposed=transposed, bm=bm, bn=bn, bk=config.bk, exact=interpret),
            grid=(chunk // bm * columns, batch, chunks * groups),
            in_specs=[grouped,
                      pl.BlockSpec((None, None, None, chunk, chunk),
                                   lambda mn, row, cg: (row, cg // groups, cg % groups, 0, 0)),
                      grouped],
            out_specs=grouped,
            out_shape=jax.ShapeDtypeStruct(a.shape, a.dtype),
            compiler_params=_compiled(config.warps, config.stages), interpret=interpret,
            name="mamba_bmm_chunk_bwd",
        )(a, dout, residual)
        return out, None


def _ddacs_kernel(x_ref, dout_ref, dt_ref, da_ref, cb_ref, out_ref, *, batch: int, length: int, chunk: int,
                  bm: int, bn: int, exact: bool):
    """mamba_ssm's `_chunk_scan_bwd_ddAcs_stable_kernel` (ssd_chunk_scan.py:1097-1183) for one chunk of one
    head and `BM` output rows: the gradient of each step's log decay within the chunk, `sum` over the
    pairs `n < k <= m` of `dout_m . x_n CB_mn dt_n exp(min(acs_m - acs_n, 0))`, as each row's running
    sum over `n` summed over the rows; unshifted, the value at `n` the gradient of step `n + 1`
    (`_decay_gradient`). Blocks of `n` past the rows store zeros."""
    m = pl.program_id(0)
    c = pl.program_id(1) // batch
    start = c * chunk
    limit = _limit(c, length, chunk)
    rows = pl.ds(start + m * bm, bm)
    dout = read_rows(dout_ref.at[rows], _from(limit, m * bm))
    da_m = _read(da_ref, rows)

    def step(k, rowsum):
        offset = k * bn
        steps = pl.ds(start + offset, bn)
        acc = _dot(dout, read_rows(x_ref.at[steps], _from(limit, offset)).T, exact=exact)
        acc = acc * dt_ref[steps][None, :] * cb_ref[pl.ds(m * bm, bm), pl.ds(offset, bn)]
        acc = acc * jnp.exp(jnp.minimum(algebra.apart(*da_m, *_read(da_ref, steps)), 0.0))
        strict = _causal(m * bm, bm, offset, bn, strict=True)
        acc = jnp.where(strict, acc, 0.0)
        total = rowsum + jnp.sum(acc, axis=1)
        acc = jnp.where(strict, rowsum[:, None] + jnp.cumsum(acc, axis=1), 0.0)
        out_ref[pl.ds(offset, bn)] = jnp.sum(acc, axis=0)
        return total

    jax.lax.fori_loop(0, (m + 1) * bm // bn, step, jnp.zeros((bm,), jnp.float32))

    def zero(k, carry):
        out_ref[pl.ds(k * bn, bn)] = jnp.zeros((bn,), jnp.float32)
        return carry

    jax.lax.fori_loop((m + 1) * bm // bn, chunk // bn, zero, 0)


@dataclasses.dataclass(frozen=True)
class ChunkScanBwdDdacsStable(_Launch):
    """`chunk_scan_bwd_ddacs_stable`'s launch (tuning.KernelOp)."""

    NAME = "chunk_scan_bwd_ddacs_stable"
    PICKS = _picks(Tiles(64, 32, 0, 4, 3))
    SPANS = ("chunk", "chunk", None)

    def _fwd(self, x: jax.Array, dout: jax.Array, dt: jax.Array, da: jax.Array, cb: jax.Array, *, chunk: int,
             interpret: bool, config: Tiles, return_residuals: bool = False):
        batch, length, heads, width = x.shape
        groups = cb.shape[2]
        padded = dt.shape[-1]
        chunks = padded // chunk
        ratio = heads // groups
        bm = config.bm
        headed = pl.BlockSpec((None, length, None, width), lambda m, bc, h: (bc % batch, 0, h, 0))
        dacs = launches.pallas_call(
            functools.partial(_ddacs_kernel, batch=batch, length=length, chunk=chunk, bm=bm, bn=config.bn,
                              exact=interpret),
            grid=(chunk // bm, batch * chunks, heads),
            in_specs=[headed, headed, _token(batch, padded), (_token(batch, padded),) * 2,
                      pl.BlockSpec((None, None, None, chunk, chunk),
                                   lambda m, bc, h: (bc % batch, bc // batch, h // ratio, 0, 0))],
            out_specs=pl.BlockSpec((None, None, None, None, chunk),
                                   lambda m, bc, h: (bc % batch, h, bc // batch, m, 0)),
            out_shape=jax.ShapeDtypeStruct((batch, heads, chunks, chunk // bm, chunk), jnp.float32),
            compiler_params=_compiled(config.warps, config.stages), interpret=interpret,
            name="mamba_chunk_scan_bwd_ddacs_stable",
        )(x, dout, dt, da, cb)
        return dacs, None


_CHUNK_CUMSUM = ChunkCumsum()
_CHUNK_CUMSUM_BWD = ChunkCumsumBwd()
_CHUNK_STATE = ChunkState()
_STATE_PASSING = StatePassing()
_BMM_CHUNK = BmmChunk()
_CHUNK_SCAN = ChunkScan()
_DSTATES = ChunkScanBwdDstates()
_STATE_PASSING_BWD = StatePassingBwd()
_DX = ChunkScanChunkStateBwdDx()
_DB = ChunkStateBwdDb()
_DC = ChunkScanBwdDc()
_DCB = ChunkScanBwdDcb()
_BMM_CHUNK_BWD = BmmChunkBwd()
_DDACS = ChunkScanBwdDdacsStable()


def _documents_padded(seq, chunk: int):
    """Each token's document `[B, T]` padded to whole chunks with its row's last: a chunk a row ends
    inside reads its last real token's document at its own last row."""
    if seq is None or not seq.shape[1] % chunk:
        return seq
    return jnp.pad(seq, ((0, 0), (0, -seq.shape[1] % chunk)), mode="edge")


def _decay_gradient(dnext, dprev, dtotal, dintra, chunk: int):
    """Each step's log decay gradient `[B, H, Tp]` from the kernels' parts (mamba_ssm's
    `_mamba_chunk_scan_combined_bwd`, ssd_combined.py:494-507): the chunk state's gradient of `acs_last
    - acs_m` cumulated over the steps before (`_chunk_state_bwd_db`'s cumsum of its shifted part); the
    carried state's gradient of `acs_m`, the chunk total's `dtotal` `[B, H, NC]` added at the last step,
    cumulated from the end; and the intra-chunk gradient, `dintra` `[B, H, NC, C]` shifted one step
    later."""
    batch, heads, padded = dnext.shape
    blocked = (batch, heads, padded // chunk, chunk)
    shift = ((0, 0), (0, 0), (0, 0), (1, 0))
    dnext = jnp.pad(jnp.cumsum(dnext.reshape(blocked), axis=3)[..., :-1], shift)
    dprev = jax.lax.cumsum(dprev.reshape(blocked).at[..., -1].add(dtotal), axis=3, reverse=True)
    dintra = jnp.pad(dintra[..., :-1], shift)
    return (dintra + (dnext + dprev)).reshape(batch, heads, padded)


def _read_gradients(x, dy, dt, da, b, c, cb, leaving, entered, seq, *, groups: int, launch: dict,
                    key_major: bool = False):
    """The SSD backward's group reads (mamba_ssm's ssd_combined.py:455-500), one sequence for the port's
    backward (`_scan_bwd`) and the template's grouped read (`grouped_read_grads`): B's and C's gradients from
    the states leaving and entering each chunk (`leaving`, `entered`: a state and, where its caller kept it,
    its second limb), `C B^T`'s carried into both, the decay's terms at each chunk's ends (`dnext`, `dprev`)
    and its within-chunk term summed over the state (`intra`). `(db, dc, dcb, dprev, dnext, intra)`."""
    db, dnext = _DB(x, leaving[0], b, dt, da, seq, groups=groups, residual=leaving[1] if len(leaving) == 2
                    else None, key_major=key_major, **launch)
    dc, dprev = _DC(dy, entered[0], c, da, seq, groups=groups, residual=entered[1] if len(entered) == 2
                    else None, key_major=key_major, **launch)
    dcb = _DCB(x, dy, dt, da, seq, groups=groups, **launch)
    db = _BMM_CHUNK_BWD(c, dcb, db, transposed=False, **launch)
    dc = _BMM_CHUNK_BWD(b, dcb, dc, transposed=True, **launch)
    intra = jnp.sum(_DDACS(x, dy, dt, da, cb, **launch), axis=3)
    return db, dc, dcb, dprev, dnext, intra


def grouped_read_grads(x, dt, da, b, c, dy, entered, leaving, *, chunk: int, interpret: bool):
    """The grouped C/B part of the upstream SSD backward, over already-formed Mosaic state boundaries
    (`_read_gradients`, key-major): all heads in a group use one C Bᵀ tile, its dB/dC blocks a second state
    limb exactly where their caller kept it. Return the range terms before the existing prefix adjoint.
    """
    launch = {'chunk': chunk, 'interpret': interpret}
    cb = _BMM_CHUNK(c, b, None, padded=dt.shape[-1], **launch)
    db, dc, dcb, dprev, dnext, intra = _read_gradients(x, dy, dt, da, b, c, cb, leaving, entered, None,
                                                       groups=c.shape[2], launch=launch, key_major=True)
    # Stable within-chunk derivative is indexed by the position just *before* the gate.
    intra = jnp.pad(intra[..., :-1], ((0, 0), (0, 0), (0, 0), (1, 0)))
    return dc, db, dcb, dprev, dnext, intra


def _flat(states):
    """States `[..., P, N]` as the state passing's flattened `[..., P * N]`."""
    return states.reshape(*states.shape[:-2], -1)


def _scan(x, dt, A, b, c, d, h0, seq, chunk: int, interpret: bool):
    return _scan_fwd(x, dt, A, b, c, d, h0, seq, chunk, interpret)[0]


def _scan_fwd(x, dt, A, b, c, d, h0, seq, chunk: int, interpret: bool):
    """mamba_ssm's `_mamba_chunk_scan_combined_fwd` (ssd_combined.py:343-394): each chunk's own state,
    the states across chunks (stored in `C`'s dtype), each chunk's `C B^T`, then the output. Saves the
    inputs alone, as mamba_ssm does."""
    groups = b.shape[2]
    launch = {"chunk": chunk, "interpret": interpret}
    seqp = _documents_padded(seq, chunk)
    dtp, da = _CHUNK_CUMSUM(dt, A, seqp, **launch)
    states = _CHUNK_STATE(x, b, dtp, da, seqp, groups=groups, **launch)
    states, final = _STATE_PASSING(_flat(states), da, _flat(h0).astype(jnp.float32), seqp,
                                   dtype=jnp.dtype(c.dtype).name, **launch)
    cb = _BMM_CHUNK(c, b, seqp, padded=dtp.shape[-1], **launch)
    y = _CHUNK_SCAN(cb, x, dtp, da, c, states.reshape(*states.shape[:3], *h0.shape[2:]),
                    d.astype(jnp.float32), seqp, **launch)
    return (y, final.reshape(h0.shape)), (x, dt, A, b, c, d, h0, seq)


def _scan_bwd(chunk: int, interpret: bool, residual, cotangent):
    """mamba_ssm's `_mamba_chunk_scan_combined_bwd` (ssd_combined.py:397-516): the states and `C B^T`
    recomputed, the entered states' gradient, the reverse state passing, then `x`'s, `B`'s, `C`'s and
    `C B^T`'s gradients, `C B^T`'s carried into `B` and `C`, and the decay's from its three parts,
    which gives `dt`'s and `A`'s."""
    x, dt, A, b, c, d, h0, seq = residual
    dy, dfinal = cotangent
    groups = b.shape[2]
    shape = h0.shape
    launch = {"chunk": chunk, "interpret": interpret}
    seqp = _documents_padded(seq, chunk)
    dtp, da = _CHUNK_CUMSUM(dt, A, seqp, **launch)
    cb = _BMM_CHUNK(c, b, seqp, padded=dtp.shape[-1], **launch)
    states = _CHUNK_STATE(x, b, dtp, da, seqp, groups=groups, **launch)
    states, _ = _STATE_PASSING(_flat(states), da, _flat(h0).astype(jnp.float32), seqp, dtype="float32",
                               **launch)
    dy = dy.astype(x.dtype)
    dentered = _DSTATES(dy, c, da, seqp, **launch)
    dstates, dtotal, dh0, states = _STATE_PASSING_BWD(
        _flat(dentered), states, da, _flat(dfinal).astype(jnp.float32), seqp, dtype=jnp.dtype(x.dtype).name,
        **launch)
    dstates, states = (s.reshape(*s.shape[:3], *shape[2:]) for s in (dstates, states))
    dx, ddt, dd = _DX(x, cb, dy, dtp, da, d.astype(jnp.float32), b, dstates, seqp, **launch)
    db, dc, _, dprev, dnext, dintra = _read_gradients(x, dy, dtp, da, b, c, cb, (dstates,), (states,), seqp,
                                                      groups=groups, launch=launch)
    dacs = _decay_gradient(dnext, dprev, dtotal, dintra, chunk)
    ddt, dA = _CHUNK_CUMSUM_BWD(dacs, ddt, dt, A, **launch)
    # The inputs' cotangents leave only with A's and D's gradients formed (`with_gradients_formed`).
    (dx, ddt, db, dc, dh0), (dA, dd) = derivatives.with_gradients_formed(
        (dx, ddt.astype(dt.dtype), db, dc, dh0.reshape(shape).astype(h0.dtype)),
        (dA.astype(A.dtype), dd.astype(d.dtype)))
    return dx, ddt, dA, db, dc, dd, dh0, None


ssd_scan = derivatives.bind(
    derivatives.Statement("test_the_ssd_port_holds_its_orders",
                          law=derivatives.Reverse(_scan_fwd, _scan_bwd), nondiff_argnums=(8, 9)),
    derivatives.Realization(_scan, kind=derivative_kinds.KernelGlue()))
"""mamba_ssm's chunked SSD scan on the ported kernels: `(y, final)` for `x` `[B, T, H, P]`, the step
`dt` `[B, T, H]` through its bias, softplus and limit, `A` `[H]`, `B` and `C` `[B, T, G, N]` in `x`'s
dtype, `D` `[H]`, each row's initial state `h0` `[B, H, P, N]` and each token's document `seq` `[B, T]`
int32 (mamba_ssm's `seq_idx`, counted from 0 at the initial state's) or None, over chunks of `chunk`
tokens. A forked call (`recurrence_chunk.Chunk.loads`) it takes none of: its state passing takes a memory
at a sequence's first chunk alone, where a forked document takes its own mid-chunk. `y` and the final state
are fp32. P, N and the chunk are powers of two of at least 16. Its numbers are mamba_ssm's: operands in
their own dtype into fp32 accumulation, the states the chunks enter in the operands' dtype, the decay and
the states across chunks in fp32; the output's cotangent is rounded to the operands' dtype for its
products, as mamba_ssm's arrives."""
