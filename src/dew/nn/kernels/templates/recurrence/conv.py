"""The short causal conv of the recurrent mixers on Mosaic GPU (`short_conv.conv`'s kernels): a program a
row, a block of `TOKENS` tokens and a warpgroup's channels of a piece (`lanes`), each thread a vector of
channels walking its tokens in order, each token's window read at the conv's K shifts (their overlap in L1).

The forward reads each token's channels once and writes each output once; a normalised piece (a delta rule's
queries and keys) sums its head's squares a token across the warpgroup at a channel a thread (`scan.summed`)
or across a power-of-two group of a warp's threads at most (`scan.grouped_summed`). The backward walks its
tokens from the block's last, and the K-1 past it which the next block owns, carrying the pre-activation
gradients of the K-1 tokens after a token, so each token's conv, activation and their gradients are computed
once and its input's gradient written once; each program sums its own tokens' tap and bias gradients, which
XLA adds. It walks a stage of tokens at a time (`STAGES`), each
stage's inputs and output gradients copied into shared memory while the stage before walks, where the family
copies asynchronously, as many programs a multiprocessor at once as its registers and shared memory hold
(`_planned`). A normalised piece's program first walks each stage forward, as the forward does,
keeping each token's head's inverse norm and its unit's product with the output gradient a thread
(`_norm_sums`), which its backward walk reads to take the gradient through the norm in place, no launch
before it: staged, both walks read each input and output gradient from the stage, global memory once. The
arithmetic is
`short_conv`'s: the products summed tap by tap from the oldest (`short_conv.preactivation`'s order), the
SiLU's sigmoid one quotient (the hardware's approximate forms under a run's fast forms, `_activated`), the
norm's root and inverse each rounded once.
"""

import dataclasses
import functools
import math
from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.mosaic.gpu import fragmented_array as fa
from jax.experimental.pallas import mosaic_gpu as plgpu
from jax.extend.mlir import ir
from jax.extend.mlir.dialects import vector as vector_dialect

from dew._rime import facts as cost
from dew.nn.kernels import generation, short_conv, targets, tuning
from dew.nn.kernels.templates import mosaic, outputs, resources, rings, scan, swizzling
from dew.nn.kernels.templates.axes import whole
from dew.nn.precision import compensated_add, logistic_and_slope, logistic_value

TOKENS = 64
"""The most tokens a program walks: a backward program computes K-1 past them, `(K - 1) / TOKENS` extra."""


def _tokens(length: int) -> int:
    """The tokens a program of a call of `length` walks: `TOKENS`, or the call's own where shorter. Fixed at
    `TOKENS`, a decode token's conv walked 63 masked tokens past its own, several times the Triton conv's
    time."""
    return min(TOKENS, length)


UNROLLED = 8
"""The most tokens a turn of a walk reads at once, their inputs (and in the backward their output gradients)
loaded before the first is used, so the loads overlap: a token a turn, each load's latency was the walk's,
and the conv's training step trailed the Triton conv's."""


def _unrolled(steps: int) -> int:
    """The tokens a turn of a walk of `steps` reads at once: `UNROLLED`'s widest power of two dividing it."""
    return next(unrolled for unrolled in (UNROLLED, 4, 2, 1) if steps % unrolled == 0)


WALK_SCALARS = 12
"""The registers a backward walk's thread holds beside its values (`backward_unrolled`): its loop indices,
its stages' addresses and its predicates, as ptxas allocates the walk on sm80, sm90 and sm103 at four programs
a multiprocessor (`test_a_convs_training_step_compiles_spill_free` compiles its plans). A
mainloop family's scalars (`mosaic.Family.scalar_registers`: its products' addresses and barriers, which an
sm80 or a Blackwell family states whole) are none of a walk's: charged them, an sm103's plan held two programs
a multiprocessor where four held their walk unspilled."""


def backward_unrolled(lanes_: int, count: int, *, registers: int, exact: bool, packed: bool,
                      normed: bool = False) -> int | None:
    """The tokens a backward walk's turn reads at once (`_backward_walk`): `UNROLLED`'s widest power of two
    whose turn's live values a thread holds within `registers`, a thread's `lanes_ // THREADS` channels a
    value, a register each: the turn's tokens' inputs and output gradients, two a token; the walk's carry, its
    window's `count - 1` inputs and later tokens' `count - 1` gradients, its bias's and its taps' stage's
    plain sums (one and `count`; their running sums shared memory's, `_summed_into`), its `count` taps; a
    token's gradient's own values in flight (the pre-activation, the activation and its gate, the gradient,
    its input's gradient and a window product), and a `normed` piece's head's two sums a token
    (`_norm_sums`), or at a stage's end each tap's running sum read at once, two halves where its sums are
    `exact` (`_summed_into`); and its scalars, its window's, later tokens' and turn's document state where
    `packed` (`_Piece.read`, `_stage_walk`'s packed runs) and `WALK_SCALARS`. None where a turn of one token
    passes them: the conv's taps more than its walk carries (`short_conv.CONV`'s 'taps')."""
    walk = 2 * (count - 1) + 1 + 2 * count
    phases = (6 + 2 * normed) * lanes_, (1 + exact) * count * lanes_
    return next((n for n in (UNROLLED, 4, 2, 1)
                 if resources.peak_registers(
                     (2 * n + walk) * lanes_, *phases,
                     overhead=WALK_SCALARS + (2 * (count - 1) + 3 * n) * packed)
                 <= registers), None)


def forward_registers(lanes_: int, count: int, tokens: int, dtype, *, normed: bool, biased: bool,
                      packed: bool, staged: bool = False) -> int:
    """The registers a forward walk's thread of a program's `tokens` holds at its turn's peak (`_walked`), a
    thread's `lanes_ // THREADS` channels a value: its carry, the window's `count - 1` inputs, and its `count`
    taps and its bias in fp32; the turn's inputs (`_unrolled(tokens)`) as loaded, `dtype`'s words (two 16-bit
    channels a register, widened as each token's products read them); at a token, its pre-activation, its
    sigmoid's denominator and the sigmoid (`_activated`: the reciprocal's operand and result both live), its
    activation and a `normed` piece's head's sum; and its scalars, its window's and turns' documents where
    `packed`, and `WALK_SCALARS`; and the next turn's inputs where the walk loads one ahead (`ahead_turns`:
    none for a walk of one turn, which loads no successor, nor a `staged` one's, which reads its stage's
    slot, `_staged_forward`, its `tokens` a stage's). The forward runs as
    many programs a multiprocessor as a thread's share of its register file holds this
    (`resources.thread_programs`), each thread's registers capped for that many: a program walks its tokens
    a turn at a time, the next turn's loads in flight beside it, which the multiprocessor's other programs'
    turns hide too. Compiled uncapped, ptxas took 104 registers for Qwen3.5's conv on a B300, four
    programs a multiprocessor; its plan, 80 at six, compiles unspilled, and a ten-tap conv's at two channels a
    thread, 72 at seven, where its sigmoid's denominator uncounted planned 64, and CUDA 13's ptxas spilled."""
    unrolled = _unrolled(tokens)
    turns = 1 + ahead_turns(tokens // unrolled, staged=staged)
    carried = (2 * count - 1 + biased) * lanes_ + turns * unrolled * lanes_ * jnp.dtype(dtype).itemsize / 4
    scalars = (count - 1 + turns * unrolled) * packed + WALK_SCALARS
    return resources.peak_registers(carried, (4 + normed) * lanes_, overhead=scalars)


def lanes(parts, dtype, taps: int | None = None, *, packed: bool) -> int:
    """The channels a program of a conv of `parts` (`(width, head)` each) of `dtype` takes, a vector of
    `lanes // THREADS` a thread: the narrowest whose warp's transfer fills an L1 line (`scan.LINE`: two
    16-bit channels, one fp32), the most programs a conv's channels give whose warps still read whole lines,
    then the wider ones, then the narrower; the first every piece's width holds whole, a normalised piece's
    head summed in at most a warp's threads (`scan.grouped_summed`) or across the warpgroup at one a thread
    (`scan.summed`), so a normalised 16-bit head of 128 channels takes four a thread. Timed on Qwen3.5-27B's
    conv, one unnormalised piece of 10,240 channels: there two 16-bit channels a thread were faster forward
    and backward on an A100 and a GH200 than eight (a 128-bit transfer), four between, and one 16-bit
    channel a thread, half a line a warp, put a GH200's conv training step behind the Triton conv's. Given the
    conv's `taps`, the first of those whose backward walk holds a turn of one token within a thread's
    registers (`backward_unrolled`: a wider vector's channels a register more each), so a long conv takes a
    narrower vector where its preferred one's walk passes them (20 taps of 512 channels: 292 registers at two
    16-bit channels a thread, 171 at one); forward and backward read the one layout."""
    found = next(_layouts(parts, dtype, taps, packed=packed), None)
    if found is None:
        raise ValueError(f"no program's channels take the conv's pieces {parts} at {taps} taps")
    return found


def takes(parts, dtype, taps: int | None = None, *, packed: bool) -> bool:
    """Whether a conv of `parts` (`(width, head)` each) of `dtype` has a program layout (`lanes`), its
    backward walk's turn held in a thread's registers at `taps` where given."""
    return next(_layouts(parts, dtype, taps, packed=packed), None) is not None


def _layouts(parts, dtype, taps: int | None, *, packed: bool):
    """`lanes`' layouts in its order of preference, each a program's channels."""
    filling = max(1, scan.LINE // (scan.WARP * jnp.dtype(dtype).itemsize))
    normed = any(head is not None for _, head in parts)
    for vector in sorted((8, 4, 2, 1), key=lambda vector: (vector < filling, abs(vector - filling))):
        span = scan.THREADS * vector
        if not all(width % span == 0 and _head_summed(head, vector) for width, head in parts):
            continue
        if taps is None or backward_unrolled(span, taps, registers=_thread_registers(), normed=normed,
                                             exact=generation.exact_sums(), packed=packed) is not None:
            yield span


def _head_summed(head: int | None, vector: int) -> bool:
    """Whether a normalised head sums at `vector` channels a thread: none to sum; one channel a thread, the
    warpgroup's 128 (`scan.summed`); else a power-of-two group of at most a warp's threads, `head // vector`
    (`scan.grouped_summed`, `_group`)."""
    if head is None:
        return True
    if vector == 1:
        return head == scan.THREADS
    group = head // vector
    return head % vector == 0 and group & (group - 1) == 0 and group <= scan.WARP


def _thread_registers() -> int:
    """A thread's registers on the device a conv's launches issue for: the interpreted target's where they
    are interpreted (`mainloop.issued`)."""
    from dew.nn.kernels.templates.recurrence import mainloop

    _, interpreted = mainloop.issued(jnp.float32)
    target = generation.interpreted_target() if interpreted else generation.gpu_target()
    return target.multiprocessor.thread_registers


def _group(head: int | None, lanes_: int) -> int | None:
    """The threads a normalised head's channels take at `lanes_` a program (None: the warpgroup's, one a
    thread)."""
    vector = lanes_ // scan.THREADS
    return None if head is None or vector == 1 else head // vector


def _kept(kept, value: jax.Array) -> jax.Array:
    """`value` where the scalar `kept` holds, else zeros (`mosaic.laid`)."""
    return jnp.where(mosaic.laid(kept, value), value, jnp.zeros_like(value))


def channels_at(ref, row, token, columns, length: int):
    """`ref`'s program's channels (`columns`) at `token` of `row`, fp32, zero before the row's first and
    past its last."""
    return _loaded_at(ref, row, token, columns, length).astype(jnp.float32)


def _loaded_at(ref, row, token, columns, length: int):
    """`channels_at`'s channels as loaded, in `ref`'s dtype: a 16-bit pair a register."""
    inside = (token >= 0) & (token < length)
    at = ref.at[row, jnp.clip(token, 0, length - 1), columns]
    return _kept(inside, plgpu.load(at, layout=scan.blocked(columns.size), optimized=False))


def _owner(documents_ref, row, token, length: int):
    """The packed document `token` of `row` is in, -1 outside the row; 0 without documents."""
    if documents_ref is None:
        return jnp.int32(0)
    inside = (token >= 0) & (token < length)
    return jnp.where(inside, documents_ref[row, jnp.clip(token, 0, length - 1)], -1)


def stored_where(ref, at: tuple, value, when) -> None:
    """`value` stored at `ref[at]` in its dtype where `when` holds (a token inside the row, or its own), `ref`
    a launch's output (`scan.owned_store`)."""
    @pl.when(when)
    def _():
        scan.owned_store(ref.at[at], value.astype(ref.dtype))


def _activated(pre, activation: bool, approx_math: bool):
    """The SiLU of the conv's sums and their sigmoid (None without one): causal_conv1d's one quotient, or
    where the launch compiles with `approx_math` (a run's fast forms, `short_conv._launched`) its sigmoid
    in the hardware's approximate forms, as causal_conv1d's `__expf` and division under `--use_fast_math`
    are (its setup.py), the SiLU its product with the sums (`_fast_logistic`)."""
    if not activation:
        return pre, None
    if approx_math:
        gate = _fast_logistic(pre)
        return pre * gate, gate
    return pre / (1.0 + jnp.exp(-pre)), logistic_value(pre)


def _fast_logistic(pre):
    """`1 / (1 + e^-pre)` under `approx_math`: the exp `ex2.approx`, the reciprocal `rcp.approx.ftz`
    (`FastReciprocal`). Mosaic GPU lowers an fp32 division to `div.full.f32` whatever `approx_math`
    (`operation_work.MOSAIC_DIVISION`: a MUFU.RCP beside five FMULs and two FSETPs scaling its range), so a
    B300's conv forward compiled 764 instructions an eight-token turn of a normalised piece dividing, 915
    without `approx_math`, and 678 as the square of `rsqrt.approx` (its MUFU.RSQ beside a subnormal's FSETP
    and two FMULs). The sum `1 + e^-pre` is at least one, its infinity (`pre` below -88) the sigmoid's zero; a
    sigmoid below fp32's least normal (`pre` below -87) flushed to zero, a SiLU of -0 where it was -5e-37."""
    total = 1.0 + jnp.exp(-pre)
    layout = scan.blocked(pre.shape[0])
    held = plgpu.ShapeDtypeStruct(pre.shape, jnp.dtype(jnp.float32), layout=layout)
    return plgpu.inline_mgpu(arg_types=(layout,), return_type=held)(FastReciprocal())(total)


@dataclasses.dataclass(frozen=True)
class FastReciprocal:
    """`_fast_logistic`'s reciprocal (`plgpu.inline_mgpu`'s body): each value's `rcp.approx.ftz.f32`, one
    MUFU.RCP. A form of its own type, so a launch holding it is keyed by its fields (`kept_lowerings`), not
    its identity."""

    def __call__(self, ctx, value: fa.FragmentedArray) -> fa.FragmentedArray:
        del ctx
        reciprocal = fa.FragmentedArray._lift_fast_instr("rcp.approx.ftz.f32")
        return value._pointwise(reciprocal)


def read_taps(ref, columns, count: int, lanes_: int, *, interpret: bool) -> tuple:
    """The taps `[lanes, count]` of `columns` (`ref` `[C, K]`, the checkpoint's order, `DepthwiseConv1d`'s), a
    vector `[lanes]` a tap in the scan's layout (`scan.blocked`), the short conv's and the fused decode step's
    (`step._Conv`) alike: each lane's taps read whole once, a thread `width` lanes' `count` taps side by side,
    and split in its registers (`_split_taps`, a shuffle a tap). Read a tap at a time down `[K, C]`, the call
    transposed its weight first, a launch a layer a decode step (row 14174: 12 of an LM_HYBRID B8 step's,
    weight-only work)."""
    width = lanes_ // scan.THREADS
    side_by_side = plgpu.Layout.WG_STRIDED((lanes_, count), vec_size=width * count)
    weights = plgpu.load(ref.at[columns, :], layout=side_by_side, optimized=False).astype(jnp.float32)
    if interpret:
        return tuple(weights[:, tap] for tap in range(count))
    tap_vector = plgpu.ShapeDtypeStruct((lanes_,), jnp.dtype(jnp.float32), layout=scan.blocked(lanes_))
    inline = plgpu.inline_mgpu(arg_types=(side_by_side,), return_type=(tap_vector,) * count)
    return inline(SplitTaps(lanes_, count))(weights)


@dataclasses.dataclass(frozen=True)
class SplitTaps:
    """`read_taps`' body (`plgpu.inline_mgpu`'s): a thread's register of its lanes' `count` taps side by side,
    a vector of its lanes a tap (`vector.shuffle` of every `count`-th element from the tap's). A form of its
    own type, so a launch holding it is keyed by its fields (`kept_lowerings`), not its identity."""

    lanes: int
    count: int

    def __call__(self, ctx, held) -> tuple:
        del ctx
        width, count = self.lanes // scan.THREADS, self.count
        (register,) = held.registers.flat
        lane = fa.WGStridedFragLayout((self.lanes,), vec_size=width)
        return tuple(fa.FragmentedArray(_registers=np.array([vector_dialect.shuffle(
            register, register, list(range(tap, width * count, count)))], dtype=object), _layout=lane,
            _is_signed=None) for tap in range(count))


class _Piece:
    """A program's view of its piece: its row, its tokens' first (`start`; its span's `tokens` along the
    grid's token axis where None), its channels in the operand and the piece, the taps and bias it reads,
    and the masks."""

    def __init__(self, refs, *, first: int, local, length: int, count: int, tokens: int, lanes_: int,
                 interpret: bool, approx_math: bool, start=None):
        self.x_ref, self.w_ref, self.b_ref, self.valid_ref, self.documents_ref, *runs = refs
        # A packed row's documents counted along it (`document_runs`): a backward walk's, a forward's none.
        self.runs_ref = runs[0] if runs else None
        self.row, self.length, self.count = lax.axis_index("rows"), length, count
        self.start = lax.axis_index("tokens") * tokens if start is None else start
        self.tokens = tokens
        self.local, self.columns = pl.ds(local, lanes_), pl.ds(first + local, lanes_)
        self.lanes, self.approx_math = lanes_, approx_math
        layout = scan.blocked(lanes_)
        self.taps = read_taps(self.w_ref, self.columns, count, lanes_, interpret=interpret)
        self.bias = (None if self.b_ref is None else plgpu.load(
            self.b_ref.at[self.columns], layout=layout, optimized=False).astype(jnp.float32))

    def input(self, token):
        return channels_at(self.x_ref, self.row, token, self.columns, self.length)

    def owner(self, token):
        return _owner(self.documents_ref, self.row, token, self.length)

    def kept(self, token):
        """Whether `token` is a real one: inside the row and, with a validity mask, not padding."""
        inside = (token >= 0) & (token < self.length)
        if self.valid_ref is None:
            return inside
        return inside & (self.valid_ref[self.row, jnp.clip(token, 0, self.length - 1)] != 0)

    def kept_inside(self, token):
        """`kept` of a token known inside the row (an interior stage's, `_backward_walk`): `True` without a
        validity mask, else its entry, read unclamped."""
        return True if self.valid_ref is None else self.valid_ref[self.row, token] != 0

    def owner_inside(self, token):
        """`owner` of a token known inside the row, read unclamped."""
        return jnp.int32(0) if self.documents_ref is None else self.documents_ref[self.row, token]

    def read(self, token):
        """`token`'s input and its document, as a window slides over them (`window`)."""
        return self.input(token), self.owner(token)

    def loaded(self, token):
        """`read` with its input as loaded, in its dtype (`_loaded_at`): a forward walk's next turn, carried
        so while the turn before computes and widened as its own reads it (`widened`)."""
        return _loaded_at(self.x_ref, self.row, token, self.columns, self.length), self.owner(token)

    @staticmethod
    def widened(loaded):
        """A `loaded` read as `read` gives it, its input fp32."""
        value, owner = loaded
        return value.astype(jnp.float32), owner

    @property
    def packed(self) -> bool:
        """Whether its row packs documents (`owner`'s), whose taps reach no input of another document."""
        return self.documents_ref is not None

    def window(self, read, *, solo: bool = False):
        """A token's window from its `count` tokens' reads (`read`), oldest first, the token last: each input
        of another document zero, a row of one document's, or a `solo` stage's (`solo`), as read (`packed`).
        A walk slides it a token at a time, one token's read a step: read anew, a window's `count` inputs and
        documents a token, `count` times the loads, put the conv's training step well behind the Triton
        conv's."""
        if not self.packed or solo:
            return [value for value, _ in read]
        document = read[-1][1]
        return [_kept(theirs == document, value) for value, theirs in read]

    def preactivation(self, window):
        return short_conv.preactivation(window, self.taps, self.bias)


def _named(kernel: str, parts: tuple) -> str:
    """A launch's name, which its call's location carries (`lowered.kernel_calls`): its kernel's and its
    pieces' widths, a normalised piece's marked."""
    return kernel + "_" + "_".join(f"{width}{'n' if head else ''}" for width, head in parts)


def _walked(piece: _Piece, *, tokens: int, activation: bool, emit: Callable,
            fetch: Callable | None = None, first=None, unrolled: int | None = None,
            read: Callable | None = None, solo: bool = False) -> None:
    """A program's `tokens` in order from `first` (its block's first where None), each token's activation
    (`_activated`, fp32) given to `emit` with the token and what `fetch` loads of it (None without one), a
    turn's `unrolled` reads and fetches (`_unrolled`'s where None) loaded before its first token is
    computed (`UNROLLED`); its inputs `read` (`_Piece.read`'s where None: a staged walk's its stage's). A walk
    of global memory (`read` None) loads each turn's inputs a turn ahead (`ahead_turns`), in flight while
    the turn before computes, as loaded (`_Piece.loaded`, widened as the turn reads them), its last turn
    walked after the loop on the inputs it carries in; a staged walk's reads are its stage's, there
    already. A `solo` walk's tokens are one document's, its windows read whole (`_Piece.window`)."""
    count, unrolled = piece.count, unrolled or _unrolled(tokens)
    first = piece.start if first is None else first
    turns = tokens // unrolled
    ahead = ahead_turns(turns, staged=read is not None)
    read = read or piece.read
    load, widened = (piece.loaded, piece.widened) if ahead else (read, lambda given: given)

    def reads_of(i):
        return [load(first + i * unrolled + u) for u in range(unrolled)]

    def turn(i, carry, *, last: bool = False):
        held, reads = carry
        first_token = first + i * unrolled
        reads, coming = (reads, None if last else reads_of(i + 1)) if ahead else (reads_of(i), reads)
        fetched = [None if fetch is None else fetch(first_token + u) for u in range(unrolled)]
        for u, (latest, given) in enumerate(zip(reads, fetched, strict=True)):
            window = [*held, widened(latest)]
            out, _ = _activated(piece.preactivation(piece.window(window, solo=solo)), activation,
                                piece.approx_math)
            emit(first_token + u, out, given)
            held = window[1:]
        return held, coming

    window = [read(first - count + 1 + j) for j in range(count - 1)]
    if not ahead:
        lax.fori_loop(0, turns, turn, (window, []))
        return
    turn(turns - 1, lax.fori_loop(0, turns - 1, turn, (window, reads_of(0))), last=True)


def ahead_turns(turns: int, *, staged: bool) -> int:
    """The turns of inputs a walk of `turns` holds loaded beyond its own (`_walked`, `forward_registers`):
    one where it reads global memory, its next turn's loads in flight while its own computes, none where it
    reads a stage or walks one turn, which has no next (row 17297). A turn's loads
    waited for before it computed, a B200's Qwen3.5-9B conv forward ran 0.101 ms against its 0.050 ms of
    HBM traffic: six programs a multiprocessor of eight 4-byte loads a thread in flight, 24 KB, where HBM's
    latency at its bandwidth holds 43 KB (REC-conv-bwd-ab-b200)."""
    return 0 if staged or turns < 2 else 1


def _dispatched(operands, given, parts, lanes_: int, walk: Callable, **piece) -> None:
    """Each channel program's walk of its piece, `walk(index, piece, head)`: the one of `parts` (each
    `(width, head)` in channel order) whose channels the program takes, a `_Piece` (`piece` its arguments) of
    `operands`' refs among `given`, None where an operand is."""
    given = iter(given)
    found = [next(given) if operand is not None else None for operand in operands]
    program, first = lax.axis_index("channels"), 0
    for index, (width, head) in enumerate(parts):
        @pl.when((program >= first // lanes_) & (program < (first + width) // lanes_))
        def _(index=index, first=first, head=head):
            local = (program - first // lanes_) * lanes_
            walk(index, _Piece(found, first=first, local=local, lanes_=lanes_, **piece), head)

        first += width


@tuning.lowered_once(("parts", "activation", "eps", "dtype", "family", "interpret", "approx_math"))
def forward(x, taps, bias, valid, documents, *, parts: tuple, activation: bool, eps: float, dtype,
            family: mosaic.Family, interpret: bool = False, approx_math: bool = False):
    """Every piece's output in one launch, `[B, T, width]` each of `parts` (each `(width, head)` in channel
    order): `x`'s channels convolved by `taps` `[C, K]` plus `bias`, activated and, a piece with a `head`,
    l2-normalised over each head, each program's channels its piece's (`lanes`). Lowered once a configuration
    (`tuning.lowered_once`): a model's layers' identical convs were each lowered again (two Mamba layers six
    Mosaic calls to one's four). A launch a piece, a decode token's conv took three launches against the
    Triton conv's one, and slower."""
    rows, length, _ = x.shape
    count, tokens, lanes_ = (taps.shape[1], _tokens(length),
                             lanes(parts, x.dtype, taps.shape[1], packed=documents is not None))
    operands = [x, taps, bias, valid, documents]
    target = generation.interpreted_target() if interpret else generation.gpu_target()
    staged, resident = _forward_planned(x, count, tokens, lanes_, family, target, biased=bias is not None,
                                        packed=documents is not None,
                                        normed=any(head is not None for _, head in parts))

    def walk(piece: _Piece, out_ref, exchanged, head: int | None, stage_walk: Callable | None):
        group = _group(head, lanes_)

        def emit(t, out, _):
            if head is not None:
                out = out * scan.inverse_norm(out, eps, exchanged, group=group, interpret=interpret)
            stored_where(out_ref, (piece.row, t, piece.local), _kept(piece.kept(t), out), t < length)

        if stage_walk is None:
            _walked(piece, tokens=tokens, activation=activation, emit=emit)
        else:
            stage_walk(piece, activation=activation, emit=emit)

    def entry(*refs):
        *given, exchanged = refs[:len(refs) - (staged is not None)]
        stage_walk = None if staged is None else functools.partial(
            _staged_forward, ring=rings.Ring(**refs[-1]), stage=staged.stage)
        given, out_refs = given[:-len(parts)], given[-len(parts):]
        _dispatched(operands, given, parts, lanes_,
                    lambda index, piece, head: walk(piece, out_refs[index], exchanged, head, stage_walk),
                    length=length, count=count, tokens=tokens, interpret=interpret, approx_math=approx_math)

    # Each piece's rows and tokens `x`'s, its width its own (a share of the channels the config sets).
    out_type = tuple(outputs.output(dtype, outputs.axis(x, 0), outputs.axis(x, 1), width)
                     for width, _ in parts)
    grid = (rows, pl.cdiv(length, tokens), x.shape[-1] // lanes_)
    # A program a step, its body counted (`emission.costed`): the cost XLA's analysis reads of the call. Its
    # pieces' walks, each a channel range's under its own predicate, are each counted whole, a program
    # running one: a bound where there are several (`Stated.bounded`).
    scratch = (scan.scratch(), *([] if staged is None else [_stage_ring(staged.tile)]))
    launched = mosaic.kernel(entry, out_type=out_type, grid=grid,
                             grid_names=("rows", "tokens", "channels"), warpgroups=1, interpret=interpret,
                             family=family.name,
                             compiled=mosaic.compiler_params(approx_math=approx_math, resident=resident),
                             name=_named("short_conv", parts),
                             scratch=scratch,
                             cost=cost.Stated(math.prod(grid), bounded=len(parts) > 1))
    return tuple(launched(*(operand for operand in operands if operand is not None)))


class Staged(NamedTuple):
    """A forward walk staged through shared memory (`_forward_planned`): the tokens a `stage` walks, and its
    `tile` (`_stage_tile`: the stage's tokens and the K-1 before them), two slots of which its ring holds."""

    stage: int
    tile: tuple


def _forward_planned(x, count: int, tokens: int, lanes_: int, family: mosaic.Family, target, *, biased: bool,
                     normed: bool, packed: bool) -> tuple[Staged | None, int]:
    """A forward program's plan, `(staged, resident)`: of its walks, the one with the most input bytes in
    flight a multiprocessor of `target`, each at the most programs a multiprocessor holds of it by its
    registers (`forward_registers`, `resources.thread_programs`) and its shared memory, the direct walk where
    they tie. Its walk of global memory (`staged` None) holds its next turn's loads in its registers
    (`ahead_turns`), a walk of one turn its own, which it takes; where the family copies asynchronously
    (`Family.copy_extent`) and its tokens take turns, a walk of each stage of its tokens (`_forward_stages`,
    two at least, its last a part of one where they do not divide) holds a stage's copies in flight
    beside the one it walks (`_staged_forward`): its stage tile (`_stage_tile`, the backward's inputs' tile)
    in each of its ring's two slots beside its scan's exchange, priced once, its registers reading a stage's
    slot.
    Walking global memory a turn at a time, its loads in flight its registers' words, a B300 ran a 2048-wide
    gated delta net's conv over two 32k-token rows in 0.81 ms a call for its 2.1 GB of HBM traffic, 0.28 ms
    at the part's bandwidth."""
    itemsize, length, extent = jnp.dtype(x.dtype).itemsize, x.shape[1], family.copy_extent

    def held(walked: int, *, staged: bool) -> int:
        registers = forward_registers(lanes_, count, walked, x.dtype, biased=biased, normed=normed,
                                      packed=packed, staged=staged)
        return max(1, resources.thread_programs(target, scan.THREADS, registers))

    # A direct walk's turn's loads are in flight together, its next turn's while one computes. A walk of one
    # turn (a decode step's eight tokens) loads all its inputs at once and waits on them once, a dependency
    # no stage's copies remove.
    unrolled, direct = _unrolled(tokens), held(tokens, staged=False)
    plans: list[tuple[int, Staged | None, int]] = [(direct * unrolled * lanes_ * itemsize, None, direct)]
    if extent is not None and tokens > unrolled:
        with generation.as_target(target):
            budget = targets.shared_budget(target)
            for stage in _forward_stages(tokens, count, extent):
                tile = _stage_tile(length, lanes_, extent, stage + count - 1, x.dtype)
                shared = resources.shared_bytes(family, resources.Scope(program=(scan.scratch(),
                                                                                  _stage_ring(tile))))
                resident = next((resident for resident in range(held(stage, staged=True), 0, -1)
                                 if shared <= resources.program_shared(budget, resident)), None)
                if resident is not None:
                    chunks, rows, chunk, _ = tile
                    plans.append((resident * chunks * rows * chunk * itemsize, Staged(stage, tile), resident))
    _, staged, resident = max(plans, key=lambda plan: plan[0])
    return staged, resident


def _forward_stages(tokens: int, count: int, extent: int) -> list[int]:
    """The stages a forward program of `tokens` may walk staged (`_forward_planned`): its tokens halved, and
    halved again, each a stage with a successor to copy while it walks (its last a part of one where they do
    not divide), whose tile (the stage and the K-1 before it) one copy moves (`Family.copy_extent` rows).
    The backward's widest (`STAGES`) capped them at 16 tokens: on an H100 a 32-token stage of Qwen3.5's
    packed bf16 conv holds three programs' slots of 35 KiB in flight against five of 19 KiB."""
    halved = (tokens >> shift for shift in range(1, tokens.bit_length()))
    return [stage for stage in halved if stage + count - 1 <= extent]


def _staged_forward(piece: _Piece, *, ring: rings.Ring, stage: int, activation: bool, emit: Callable) -> None:
    """A program's tokens walked `stage` a stage (`_walked`), its last stage the part of one left where they
    do not divide, each stage's inputs and the K-1 before them read from its slot of `ring` (`_staged_at`,
    the tile within the row, `_tile_start`), which the program's one warpgroup copies in while the stage
    before it walks (`fed.Feed`: both slots primed, each refilled once given back)."""
    from dew.nn.kernels.templates.fed import Feed

    count, length, rows = piece.count, piece.length, ring.block[1]
    whole, part = divmod(piece.tokens, stage)

    def first_of(index):
        return piece.start + index * stage

    def tile_first(index):
        return first_of(index) - count + 1

    view = _tile_view(piece.x_ref, ring.block, piece.columns, piece.row, tile_first, length)
    feed = Feed({"inputs": ring}, {"inputs": view}, lo=jnp.int32(0), hi=jnp.int32(whole + bool(part)),
                loads=jnp.ones((), bool))
    feed.primed()

    def walked(index, tokens: int) -> None:
        slot, start = ring.acquire(ring.turn(index)), _tile_start(tile_first(index), length, rows)
        _walked(piece, tokens=tokens, activation=activation, emit=emit, first=first_of(index),
                read=lambda t: (_staged_at(slot, start, t, length), piece.owner(t)))
        ring.release(ring.turn(index))
        feed.refilled(index)

    lax.fori_loop(0, whole, lambda index, carry: walked(index, stage), None)
    if part:
        walked(jnp.int32(whole), part)
    feed.drained()


def _stage_tile(length: int, lanes_: int, extent: int, rows: int, dtype) -> tuple:
    """A stage tile, `(chunks, rows, chunk, dtype)`: `rows` of a row's tokens, no more than its `length`, a
    program's `lanes_` channels copied a chunk at a time, as wide as one copy moves (`Family.copy_extent`'s
    `extent`): a forward's stage of inputs and the K-1 before it (`_forward_planned`), a backward's and its
    output gradients' (`_staging`)."""
    chunk = min(lanes_, extent)
    return lanes_ // chunk, min(rows, length), chunk, jnp.dtype(dtype)


def _stage_ring(tile: tuple) -> dict:
    """A stage tile's ring of two slots (`rings.ring`), a slot's chunks laid one after another, a copy each,
    which its load barrier counts, unswizzled: a token's row read across the chunks (`_staged_at`)."""
    chunks, rows, chunk, dtype = tile
    return rings.ring((chunks, rows, chunk), dtype, 2, swizzle=swizzling.UNSWIZZLED, copies=chunks)


def _tile_start(first, length: int, rows: int):
    """A stage tile's first token: the stage's `first` (its window's first token, before the row's own where
    it starts the row), its `rows` held within the row's `length`."""
    return jnp.clip(first, 0, length - rows)


def _tile_view(ref, block: tuple, columns, row, first: Callable, length: int) -> tuple:
    """A stage tile's view (the feed's, `rings.Ring.viewed`): its `block`'s chunks of `columns` of `ref`'s
    `row`, a copy each, its rows from its stage's first token `first(stage)` within the row
    (`_tile_start`)."""
    chunks, rows, chunk = block
    chunked = rings.Pieces(ref.at[:, :, pl.ds(columns.start + c * chunk, chunk)] for c in range(chunks))
    return chunked, lambda stage: (pl.ds(row, 1), pl.ds(_tile_start(first(stage), length, rows), rows), 0)


def _per_thread(values: jax.Array, *, interpret: bool) -> jax.Array:
    """A thread's first position of `values` `[lanes]` (`scan.blocked`), a value a thread `[THREADS]`: a
    group's sum (`scan.grouped_summed`) every position of its threads holds alike; a warpgroup's sum, a
    scalar (`scan.summed`), at every thread."""
    if interpret:
        return (jnp.broadcast_to(values, (scan.THREADS,)) if values.ndim == 0
                else values.reshape(scan.THREADS, -1)[:, 0])
    single = plgpu.ShapeDtypeStruct((scan.THREADS,), jnp.dtype(jnp.float32),
                                    layout=scan.blocked(scan.THREADS))
    given = plgpu.Layout.WG_SPLAT(()) if values.ndim == 0 else scan.blocked(values.shape[0])
    return plgpu.inline_mgpu(arg_types=(given,), return_type=single)(Resized(1))(values)


def _spread(values: jax.Array, lanes_: int, *, interpret: bool) -> jax.Array:
    """`values` `[THREADS]`, a value a thread, at each of its thread's positions of `[lanes_]`
    (`scan.blocked`): `_per_thread`'s inverse."""
    width = lanes_ // scan.THREADS
    if interpret:
        return jnp.repeat(values, width)
    spread = plgpu.ShapeDtypeStruct((lanes_,), jnp.dtype(jnp.float32), layout=scan.blocked(lanes_))
    return plgpu.inline_mgpu(arg_types=(scan.blocked(scan.THREADS),), return_type=spread)(Resized(width))(
        values)


@dataclasses.dataclass(frozen=True)
class Resized:
    """`_per_thread`'s and `_spread`'s body (`plgpu.inline_mgpu`'s): a thread's register resized to `width`
    positions (`_resized`). A form of its own type, so a launch holding it is keyed by its fields
    (`kept_lowerings`), not its identity."""

    width: int

    def __call__(self, ctx, x: fa.FragmentedArray) -> fa.FragmentedArray:
        del ctx
        return _resized(x, self.width)


def _resized(x: fa.FragmentedArray, width: int) -> fa.FragmentedArray:
    """A thread's register's first element at each of `width` positions (`_per_thread`, `_spread`)."""
    [register] = x.registers.flat
    vector = isinstance(register.type, ir.VectorType)
    first = vector_dialect.extract(register, [], [0]) if vector else register
    held = vector_dialect.broadcast(ir.VectorType.get([width], ir.F32Type.get()), first)
    return fa.FragmentedArray(_registers=np.array([held], dtype=object),
                              _layout=fa.WGStridedFragLayout((scan.THREADS * width,), vec_size=width),
                              _is_signed=None)


STAGES = (16, 8, 4)
"""The tokens a backward stage walks, the widest first that a program's share of shared memory holds
(`_planned`; four, four programs' rings within a Hopper's or a Blackwell's): a program walks its tokens a
stage at a time, each stage's inputs (with the K-1 before them) and output gradients copied into shared
memory while the stage before it walks, where the family copies
asynchronously (`mosaic.Family.copy_extent`: a ring of two slots, `_staging`), its normalised piece's norm
sums and its walk reading them there. Read from global memory a turn at a time, each turn waited for its
loads, and a normalised piece's sums walk took two tokens a turn beside the walk's carry."""

SUMMED = 32
"""The tokens a backward walk sums its taps' and bias's gradients over plainly before it adds them into their
running sums (`_summed_into`): its stages' sums carried across `SUMMED // staged` stages (one at the widest
stage past it). Added at each stage's end, the taps' compensated adds were a large part of a narrow stage's
walk: at eight-token stages on an H100, Qwen3.5-9B's conv backward took 0.531 ms against 0.465 every 32
tokens, an unnormalised one 0.326 against 0.303."""


def _staging(x, dy_dtype, count: int, lanes_: int, family: mosaic.Family, *, normed: bool, staged: int,
             budget: int, biased: bool, exact: bool) -> tuple | None:
    """A backward program's stage tiles, `(chunks, rows, chunk, dtype)` each: its inputs' (a stage's `staged`
    tokens and the K-1 before them) and its output gradients' (a stage's tokens), no more rows than the call's
    tokens, each copied a chunk of its `lanes_` channels at a time (`_stage_tile`). None where the family
    copies no block asynchronously (cp.async's walks read global memory as they go), or where the program's
    scratch with them passes the `budget` bytes a block holds (`_shared_bytes`: fp32 gradients at 512 lanes on
    a 99 KiB block), whose walks read it as theirs."""
    if (extent := family.copy_extent) is None:
        return None
    length = x.shape[1]
    staging = (_stage_tile(length, lanes_, extent, staged + count - 1, x.dtype),
               _stage_tile(length, lanes_, extent, staged, dy_dtype))
    fits = _shared_bytes(staging, normed, family, staged, count, lanes_, biased=biased, exact=exact) <= budget
    return staging if fits else None


def _summed_rows(count: int, *, biased: bool, exact: bool) -> int:
    """The rows of a backward program's running sums (`_summed_into`): each of its `count` taps' one, or two
    halves where its sums are `exact`, and a `biased` call's bias's one past them."""
    return (1 + exact) * count + biased


def _scratch(staging: tuple | None, normed: bool, staged: int, count: int, lanes_: int, *,
             biased: bool, exact: bool) -> list:
    """A backward program's scratch: its scan's exchange, a normalised piece's stage's norm sums a thread
    (`_norm_sums`, a column each; a row where no piece is), its taps' and a `biased` call's bias's running
    sums (`_summed_into`, `_summed_rows`' rows of its `lanes_` channels), and where staged (`_staging`) each
    stage tile's ring of two slots (`rings.ring`), a slot's chunks laid one after another, a copy each, which
    its load barrier counts, unswizzled: a token's row read across the chunks (`_staged_at`)."""
    scratch = [scan.scratch(), plgpu.SMEM((2, staged if normed else 1, scan.THREADS), jnp.float32),
               plgpu.SMEM((_summed_rows(count, biased=biased, exact=exact), lanes_), jnp.float32)]
    return scratch + [_stage_ring(tile) for tile in staging or ()]


def _shared_bytes(staging: tuple | None, normed: bool, family: mosaic.Family, staged: int, count: int,
                  lanes_: int, *, biased: bool, exact: bool) -> int:
    """The shared memory a backward program allocates (`_scratch`), as Mosaic GPU lays it
    (`resources.shared_bytes`)."""
    scratch = _scratch(staging, normed, staged, count, lanes_, biased=biased, exact=exact)
    return resources.shared_bytes(family, resources.Scope(program=tuple(scratch)))


def _preactivation_gradient(piece: _Piece, window, dy, *, kept, activation: bool, sums, interpret: bool):
    """A token's pre-activation gradient from its output's `dy` (zero where not `kept`), through a normalised
    head's norm where it has one, `scale (dy - (u . dy) u)` (`sums`: `_norm_sums`' ref and the token's row
    of it), and through the SiLU, its window's activation formed again."""
    pre = piece.preactivation(window)
    out, gate = _activated(pre, activation, piece.approx_math)
    if sums is not None:
        sums_ref, row = sums
        scale, projected = (_spread(plgpu.load(sums_ref.at[index, row, :], layout=scan.blocked(scan.THREADS),
                                               optimized=False), piece.lanes, interpret=interpret)
                            for index in (0, 1))
        dy = scale * (dy - projected * (out * scale))
    grad = _kept(kept, dy)
    if gate is not None:
        slope = gate * (1 - gate) if piece.approx_math else logistic_and_slope(pre)[1]
        grad = grad * gate + (grad * pre) * slope
    return grad


def _summed_into(totals_ref, partial: list | None, lanes_: int, count: int, *, exact: bool) -> None:
    """Each of the walk's `count` taps' stage sums and a biased walk's bias's (`partial`, a channel vector
    each, the bias's last) added into its running sum, held in shared memory a stage to the next (`_scratch`,
    `_summed_rows`), not in the walk's registers, which the walk's carry and the residency it plans for need;
    its sums zero where `partial` is None. Added plainly, a row each, as causal-conv1d's and XLA's conv's
    fp32 sums add; where its sums are `exact` (the run's accurate forms, `generation.exact_sums`) each tap's
    compensated (`precision.compensated_add`, its two halves rows `2 j` and `2 j + 1`), the bias's plainly in
    the row past them. Each thread reads and writes its own channels alone (`scan.owned_store`)."""
    layout = scan.blocked(lanes_)
    zero = plgpu.layout_cast(jnp.zeros((lanes_,), jnp.float32), layout)

    def load(at):
        return plgpu.load(at, layout=layout, optimized=False)

    compensated = count if exact else 0
    for tap in range(compensated):
        rows = (totals_ref.at[2 * tap], totals_ref.at[2 * tap + 1])
        halves = ((zero, zero) if partial is None
                  else compensated_add(tuple(map(load, rows)), (partial[tap], zero)))
        for at, half in zip(rows, halves, strict=True):
            scan.owned_store(at, half)
    for index, row in enumerate(range(2 * compensated, totals_ref.shape[0]), start=compensated):
        at = totals_ref.at[row]
        scan.owned_store(at, zero if partial is None else load(at) + partial[index])


def _summed(totals_ref, lanes_: int, count: int, *, exact: bool) -> list:
    """Each tap's running sum (`_summed_into`), an `exact` one's two halves added once, and a biased walk's
    bias's after them."""

    def load(row):
        return plgpu.load(totals_ref.at[row], layout=scan.blocked(lanes_), optimized=False)

    compensated = count if exact else 0
    return ([load(2 * tap) + load(2 * tap + 1) for tap in range(compensated)]
            + [load(row) for row in range(2 * compensated, totals_ref.shape[0])])


def _staged_at(slot, start, token, length: int | None):
    """A stage tile's (`slot` `[chunks, rows, chunk]`, its first row the token `start`) channels at `token`,
    fp32, zero before the row's first and past its last: `channels_at` from shared memory, each thread's
    lanes in their chunk. A token its tile holds within the row (`length` None, an interior stage's,
    `_backward_walk`) is read at its row unclamped, a turn's tokens' rows one base apart by constants."""
    chunks, rows, chunk = slot.shape
    layout = plgpu.Layout.WG_STRIDED((chunks, chunk), vec_size=chunks * chunk // scan.THREADS)
    at = token - start if length is None else jnp.clip(token - start, 0, rows - 1)
    value = plgpu.load(slot.at[:, at, :], layout=layout, optimized=False).reshape(chunks * chunk)
    if length is None:
        return value.astype(jnp.float32)
    return _kept((token >= 0) & (token < length), value.astype(jnp.float32))


def _norm_sums(piece: _Piece, sums_ref, exchanged, *, head: int, first, row: Callable, read: Callable,
               fetch: Callable, activation: bool, eps: float, staged: int, interpret: bool,
               solo: bool = False) -> None:
    """A normalised piece's stage of `staged` tokens from `first`, walked forward as the forward walks them
    (`_walked`, two a turn: the backward walk's carry is live beside it), its inputs `read` and output
    gradients `fetch`ed as the stage holds them: each token's head's inverse norm `scale` of its activation
    `out` and its unit's product with its output gradient, `(u . dy)` over the head, `u = out scale`
    (`scan.inverse_norm`'s, the forward's), kept a thread at its `row(t)` of `sums_ref` (`_per_thread`, each
    thread its own column), which the backward's walk reads for the gradient through the norm,
    `scale (dy - (u . dy) u)` (`_backward_walk`). Formed in the backward's walk, the head's two sums a token
    were a warp's shuffles on its sequential path, past a thread's registers; formed by a launch before it,
    every channel's gradient crossed the device's memory twice more in fp32."""
    group = _group(head, piece.lanes)

    def emit(t, out, dy):
        scale = scan.inverse_norm(out, eps, exchanged, group=group, interpret=interpret)
        unit = out * scale
        projected = (scan.summed(unit * dy, exchanged, interpret=interpret) if group is None
                     else scan.grouped_summed(unit * dy, group, interpret=interpret))
        # Each thread's column its own, which its backward walk alone reads (`_spread`).
        for index, value in enumerate((scale, projected)):
            scan.owned_store(sums_ref.at[index, row(t), :], _per_thread(value, interpret=interpret))

    _walked(piece, tokens=staged, activation=activation, emit=emit, first=first, unrolled=2, read=read,
            fetch=fetch, solo=solo)


def backward(x, taps, bias, valid, documents, dys: tuple, *, parts: tuple, activation: bool, eps: float,
             family: mosaic.Family, interpret: bool = False, approx_math: bool = False,
             spanned: tuple | None = None):
    """The conv's gradients in one launch: the input's gradient `[B, T, C]` in `x`'s dtype from each of
    `parts`' output gradient (`dys`, `[B, T, width]` each, any dtype, read in the widest of them), a
    normalised piece's taken through its norm in its walk (`_norm_sums`), and the tap and bias gradients
    `[K, C]` and `[C]` fp32 (the bias's zero without one), each program walking a span of its row's tokens,
    its piece's own (`spanned`, each piece's tokens; `spans`' where None), on the device the launch runs (the
    interpreted one's facts where `interpret`), its plan `_planned`'s: as many programs a multiprocessor at
    once as its registers and shared memory hold. A launch a piece wrote its piece's input gradient apart,
    which XLA joined, a large share of the conv's training step at Qwen3.5-0.8B's widths."""
    rows, length, _ = x.shape
    dtype = jnp.result_type(*dys)
    lanes_ = lanes(parts, x.dtype, taps.shape[1], packed=documents is not None)
    normed = any(head is not None for _, head in parts)
    target = generation.interpreted_target() if interpret else generation.gpu_target()
    # Its taps' sums exact under the run's accurate forms alone (`_summed_into`).
    exact = generation.exact_sums()
    unrolled, staged, staging, resident = _planned(x, dtype, taps.shape[1], lanes_, family, target,
                                                   normed=normed, biased=bias is not None, exact=exact,
                                                   packed=documents is not None)
    runs = None
    if staging is not None:
        # A stage's one slot of output gradients for whichever piece a program walks: the widest dtype's; a
        # packed row's runs for its solo stages, which a walk of global memory has none of (`_stage_walk`).
        dys = tuple(dy.astype(dtype) for dy in dys)
        runs = document_runs(documents)
    return _backward(x, taps, bias, valid, documents, runs, *dys, parts=tuple(parts), activation=activation,
                     eps=eps, family=family, interpret=interpret, approx_math=approx_math, unrolled=unrolled,
                     staged=staged, staging=staging, resident=resident, exact=exact,
                     spans=spanned or spans(length, rows, tuple(parts), lanes_, target, resident))


def _planned(x, dy_dtype, count: int, lanes_: int, family: mosaic.Family, target: targets.GpuTarget, *,
             normed: bool, biased: bool, exact: bool, packed: bool) -> tuple[int, int, tuple | None, int]:
    """A backward program's plan, `(unrolled, staged, staging, resident)`: the most programs a multiprocessor
    of `target` runs at once (`resident`, at most its warpgroups, `resources.resident_warpgroups`: each
    thread's registers capped for that many, `mosaic.compiler_params`) whose walk's turn holds a token within
    a thread's share of the register file (`backward_unrolled`, `resources.thread_share`) and whose scratch
    fits a program's share of its shared memory (`resources.program_shared`): its stage tiles where the
    family stages (`_staging`), its scan's exchange and a normalised piece's norm sums alike where it does
    not, a `biased` call's bias's sum with its taps'; at that residency the widest stage (`STAGES`) that fits
    and the widest turn that fits it, its stage whole turns. A program is one warpgroup walking its tokens one
    after another, each token's loads and products waiting on the last, a warp a scheduler: each further
    program's warps hide its issue intervals (`cost.latency_bound`). One program, unstaged at the narrowest,
    where none fits."""
    with generation.as_target(target):
        budget = targets.shared_budget(target)
        for resident in range(resources.resident_warpgroups(), 0, -1):
            registers = resources.thread_share(scan.THREADS, resident)
            widest = backward_unrolled(lanes_, count, registers=registers, normed=normed, exact=exact,
                                       packed=packed)
            if widest is None:
                continue
            shared = resources.program_shared(budget, resident)
            for staged in STAGES:
                # A stage walks whole turns.
                unrolled = min(widest, staged)
                if family.copy_extent is None:
                    if _shared_bytes(None, normed, family, staged, count, lanes_, biased=biased,
                                     exact=exact) <= shared:
                        return unrolled, staged, None, resident
                    continue
                staging = _staging(x, dy_dtype, count, lanes_, family, normed=normed, staged=staged,
                                   budget=shared, biased=biased, exact=exact)
                if staging is not None:
                    return unrolled, staged, staging, resident
    return 1, STAGES[-1], None, 1


def span(length: int, rows: int, programs: int, target: targets.GpuTarget, resident: int,
         most: int | None = None) -> int:
    """The tokens a backward program of a call of `rows` rows of `length` tokens walks, `programs` a row's
    channels taking: whole walks of the forward's (`_tokens`), the row's spans those whose launch finishes
    soonest as its waves run (`cost.waved_spans`), a wave the device's multiprocessors' `resident` programs
    each (`_planned`; one where no fact states its multiprocessors), among those of at most `most` tokens
    where given (a channel walk's checkpoints' room, `walks.walk`). Each program writes its row's and
    span's tap and bias partials, which a sum joins after the launch: a program to every 64 tokens,
    Qwen3.5-4B's conv's partials at four rows of 12,288 tokens were 100 MB a layer, which XLA held to the
    step's end (row 6027's residual, 2.22 GB of a compile-only GH200's step)."""
    tokens = _tokens(length)
    blocks = -(-length // tokens)
    wave = cost.wave(target.multiprocessors, resident)
    fewest = 1 if most is None else -(-blocks // (most // tokens))
    return -(-blocks // cost.waved_spans(blocks, rows * programs, wave, fewest)) * tokens


NORMED_COST = 1.8
"""A normalised piece's backward walk's cost a token against an unnormalised one's (`walk_cost`): its program
walks each stage twice, forward for its head's norm sums (`_norm_sums`) and back for the gradients. Timed on
an H100, 12,288 tokens of 8,192 bf16 channels: every channel normalised 0.603 ms, none 0.338 ms (1.78), and
Qwen3.5-9B's pieces (2048n, 2048n, 4096) at one span 0.597 ms, its normalised programs the wave's end."""


def walk_cost(head: int | None) -> float:
    """A backward program's cost a token of its piece (`spans`): one an unnormalised piece's walk's,
    `NORMED_COST` a normalised one's."""
    return 1.0 if head is None else NORMED_COST


def spans(length: int, rows: int, parts: tuple, lanes_: int, target: targets.GpuTarget,
          resident: int) -> tuple[int, ...]:
    """The tokens each of `parts`' backward programs walks (`_backward`), whole walks of the forward's
    (`_tokens`): where its programs run in one wave (`cost.wave`, `resident` a multiprocessor, `_planned`),
    each piece's span the longest whose walk, at its cost a token (`walk_cost`), ends no later than the
    slowest piece's, the least such end whose programs fit the wave, the fewest programs among equals; else,
    or where it ends no sooner, every piece's the one span its waves walk soonest (`span`). One span for
    every piece, a normalised piece's programs walked twice an unnormalised one's tokens' stages and the
    wave's end was theirs."""
    tokens = _tokens(length)
    blocks = -(-length // tokens)
    wave = cost.wave(target.multiprocessors, resident)
    programs = [width // lanes_ for width, _ in parts]
    costs = [walk_cost(head) for _, head in parts]
    uniform = span(length, rows, sum(programs), target, resident)
    walked = -(-blocks // (uniform // tokens))
    ends = cost.spread(rows * sum(programs) * walked, wave) * uniform // tokens * max(costs)
    for end in sorted({taken * each for taken in range(1, blocks + 1) for each in costs}):
        # Each piece's blocks a span: the most whose walk ends by `end` (its products exact in float).
        taken = [min(blocks, int(end / each + 1e-9)) for each in costs]
        if min(taken) == 0:
            continue
        launched = sum(count * -(-blocks // span_) for count, span_ in zip(programs, taken, strict=True))
        if rows * launched <= wave:
            if end < ends:
                return tuple(span_ * tokens for span_ in taken)
            break
    return (uniform,) * len(parts)


def _spanned(operands, given, parts, lanes_: int, walk: Callable, *, spans_: tuple, length: int,
             **piece) -> None:
    """Each backward program's walk of its piece (`_dispatched`'s) at its piece's span (`spans`): a row's
    programs each piece's after the one before, a piece's `width // lanes_` channel programs a span, its
    spans in order; `walk(index, piece, head, program)`, `program` the program's place among its row's."""
    given = iter(given)
    found = [next(given) if operand is not None else None for operand in operands]
    program, first, channel = lax.axis_index("programs"), 0, 0
    for index, ((width, head), tokens) in enumerate(zip(parts, spans_, strict=True)):
        channels = width // lanes_
        count = channels * pl.cdiv(length, tokens)

        @pl.when((program >= first) & (program < first + count))
        def _(index=index, first=first, channel=channel, head=head, channels=channels, tokens=tokens):
            local = program - first
            walk(index, _Piece(found, first=channel, local=(local % channels) * lanes_, length=length,
                               tokens=tokens, start=(local // channels) * tokens, lanes_=lanes_, **piece),
                 head, program)

        first += count
        channel += width


def _joined(partials: jax.Array, parts: tuple, lanes_: int, spans_: tuple, length: int) -> jax.Array:
    """The backward programs' partials `[rows, programs, ..., lanes]` (`_spanned`'s order) summed over each
    piece's rows and spans plainly, as XLA's conv sums them, its pieces' channels side by side `[..., C]`."""
    joined, first = [], 0
    for (width, _), tokens in zip(parts, spans_, strict=True):
        channels, count = width // lanes_, -(-length // tokens)
        piece = partials[:, first:first + channels * count]
        summed = piece.reshape(piece.shape[0], count, channels, *piece.shape[2:]).sum((0, 1))
        joined.append(jnp.moveaxis(summed, 0, -2).reshape(*summed.shape[1:-1], width))
        first += channels * count
    return jnp.concatenate(joined, axis=-1)


def document_runs(documents):
    """A row's documents counted along it, `[B, T]` int32, each token's the count of document changes up to it
    (None without documents): two tokens' counts equal where every token between them is one document's,
    whatever documents' numbers repeat (`_stage_walk`'s solo stages)."""
    if documents is None:
        return None
    changed = documents[:, 1:] != documents[:, :-1]
    return jnp.cumsum(jnp.pad(changed, ((0, 0), (1, 0))), axis=1, dtype=jnp.int32)


@tuning.lowered_once(("parts", "activation", "eps", "family", "interpret", "approx_math", "unrolled",
                      "staged", "staging", "resident", "spans", "exact"))
def _backward(x, taps, bias, valid, documents, runs_, *dys, parts: tuple, activation: bool, eps: float,
              family: mosaic.Family, interpret: bool, approx_math: bool, unrolled: int, staged: int,
              staging: tuple | None, resident: int, spans: tuple, exact: bool):
    """`backward`'s launch at its plan (`_planned`): each program walking its piece's span of its row
    (`spans`, `_spanned`), `staged` tokens a stage at a time, `unrolled` a turn, its stages' tiles `staging`
    (`_staging`), `resident` programs a multiprocessor, its taps' sums `exact` under the run's accurate forms
    (`_summed_into`), its walk emitted once. Lowered once a configuration (`tuning.lowered_once`), as a
    model's layers' identical convs share it."""
    rows, length, _ = x.shape
    count, lanes_ = taps.shape[1], lanes(parts, x.dtype, taps.shape[1], packed=documents is not None)
    normed = any(head is not None for _, head in parts)
    programs = sum(width // lanes_ * pl.cdiv(length, tokens) for (width, _), tokens in zip(parts, spans,
                                                                                          strict=True))
    operands = [x, taps, bias, valid, documents, runs_]

    def entry(*refs):
        *given, dx_ref, dw_ref, db_ref, exchanged, sums_ref, totals_ref = refs[:len(refs) - 2 * bool(staging)]
        stage_refs = tuple(rings.Ring(**ring) for ring in refs[len(refs) - 2:]) if staging else None
        given, dy_refs = given[:-len(parts)], given[-len(parts):]

        def walk(index, piece, head, program):
            norm = None if head is None else functools.partial(
                _norm_sums, piece, sums_ref, exchanged, head=head, activation=activation, eps=eps,
                staged=staged, interpret=interpret)
            _backward_walk(piece, dy_refs[index], (dx_ref, dw_ref, db_ref), stage_refs, activation=activation,
                           program=program, unrolled=unrolled, staged=staged, norm=norm, sums_ref=sums_ref,
                           totals_ref=totals_ref, interpret=interpret, exact=exact)

        _spanned(operands, given, parts, lanes_, walk, spans_=spans, length=length, count=count,
                 interpret=interpret, approx_math=approx_math)

    # The input's gradient `x`'s axes; the taps' and bias's partials a program's of its row's, the taps'
    # count and its channels (`_joined`).
    row = outputs.axis(x, 0)
    out_type = (outputs.output(x.dtype, row, outputs.axis(x, 1), outputs.axis(x, 2)),
                outputs.output(jnp.float32, row, programs, outputs.axis(taps, 1), lanes_),
                outputs.output(jnp.float32, row, programs, lanes_))
    launched = mosaic.kernel(entry, out_type=out_type, grid=(rows, programs),
                             grid_names=("rows", "programs"), warpgroups=1, interpret=interpret,
                             family=family.name,
                             compiled=mosaic.compiler_params(approx_math=approx_math, resident=resident),
                             name=_named("short_conv_backward", parts),
                             cost=cost.Stated(rows * programs, bounded=len(parts) > 1),
                             scratch=tuple(_scratch(staging, normed, staged, count, lanes_,
                                                    biased=bias is not None, exact=exact)))
    dx, dw, db = launched(*(operand for operand in operands if operand is not None), *dys)
    return dx, _joined(dw, parts, lanes_, spans, length), _joined(db, parts, lanes_, spans, length)


def _stage_reads(piece: _Piece, dy_ref, stage_refs, first_of: Callable):
    """A backward walk's reads of a stage (`readers`), its first token `first_of(stage)`, and its stage
    tiles' views (`view`, the feed's, `rings.Ring.viewed`): its inputs (with their documents) and output
    gradients from its tiles' slots where staged, their copies awaited (`rings.Ring.acquire`), else global
    memory's; and where staged, an interior stage's of the same slots, unclamped (`_staged_at`'s,
    `_Piece.owner_inside`), and a solo one's of the document its stage gives them (`_stage_walk`)."""
    count, length = piece.count, piece.length

    def readers(stage) -> tuple[tuple[Callable, Callable], tuple | None]:
        if stage_refs is None:
            return (piece.read, lambda t: channels_at(dy_ref, piece.row, t, piece.local, length)), None
        (x0, d0), (x_slot, dy_slot) = starts(stage), (ring.acquire(ring.turn(stage)) for ring in stage_refs)

        def fetched(t):
            return _staged_at(dy_slot, d0, t, None)

        def solo(document):
            # A solo stage's reads, its tokens one `document`'s (`_stage_walk`'s): no token's own read.
            return (lambda t: (_staged_at(x_slot, x0, t, None), document)), fetched

        return (((lambda t: (_staged_at(x_slot, x0, t, length), piece.owner(t))),
                 lambda t: _staged_at(dy_slot, d0, t, length)),
                (((lambda t: (_staged_at(x_slot, x0, t, None), piece.owner_inside(t))), fetched), solo))

    def firsts(stage):
        # A stage's tiles' first tokens, its inputs' window's and its output gradients'.
        return first_of(stage) - count + 1, first_of(stage)

    def starts(stage):
        # Each tile within the row (its rows the call's tokens at most).
        return tuple(_tile_start(first, length, ring.block[1])
                     for first, ring in zip(firsts(stage), stage_refs, strict=True))

    def view(tile: int, ref, columns):
        return _tile_view(ref, stage_refs[tile].block, columns, piece.row, lambda stage: firsts(stage)[tile],
                          length)

    return readers, view


def _stage_walk(piece: _Piece, walked: Callable, reads: tuple, inside: tuple | None, *, oldest, newest):
    """A backward stage's walk (`walked(carry, reads=, interior=, solo=)`) of its tokens down from `newest`,
    its reads from `oldest`: on its clamped `reads`, or where staged (`inside`, `_stage_reads`' interior and
    solo reads) on the interior ones where every token it reads is inside the row and every one it walks the
    program's own (the first stage's K-1 past the block are the next's), its tiles unclamped (`starts`), and
    on the solo ones where every token it reads and every later one whose gradient it carries is one
    document's too (a packed row's runs, `document_runs`, equal at both ends), as a packed row's long
    documents leave most stages: no select of a token's document."""
    masked = functools.partial(walked, reads=reads, interior=False)
    if inside is None:
        return masked
    inside, solo_reads = inside
    length = piece.length
    interior = (oldest >= 0) & (newest < jnp.minimum(length, piece.start + piece.tokens))
    unmasked = functools.partial(walked, reads=inside, interior=True)
    runs = piece.runs_ref
    if runs is None:
        return functools.partial(lax.cond, interior, unmasked, masked)
    # Its later tokens past the row carry no gradient, whatever their document.
    latest = jnp.minimum(newest + piece.count - 1, length - 1)

    def alone(carry):
        # Its one document read once, its oldest token's, inside the row.
        return walked(carry, reads=solo_reads(piece.owner_inside(oldest)), interior=True, solo=True)

    def interior_walk(carry):
        # Its runs read where it is interior alone, every token it reads inside the row.
        solo = runs[piece.row, oldest] == runs[piece.row, latest]
        return lax.cond(solo, alone, unmasked, carry)

    return functools.partial(lax.cond, interior, interior_walk, masked)


def _backward_walk(piece: _Piece, dy_ref, outs, stage_refs, *, activation: bool, program, unrolled: int,
                   staged: int, norm: Callable | None, sums_ref, totals_ref, interpret: bool, exact: bool):
    """A program's tokens' gradients, walked `staged` tokens a stage from its block's last and the K-1 past it
    which the next block owns, carrying the pre-activation gradients of the K-1 tokens after a token: its
    input's gradient written once at its channels (`piece.columns`), its taps' and a bias's (where it has one)
    gradients each a stage's fp32 sum, as causal-conv1d's and XLA's conv's, added into its running sum in
    `totals_ref` every `SUMMED` tokens (`_summed_into`: a tap's compensated where its sums are `exact`):
    summed over its whole span, a span three blocks long was 1.7 times XLA's conv's error from float64 (row
    5441), and a running sum in registers held a biased walk to one token a turn. Without a bias its gradient
    is zero. A normalised piece's output gradient goes through its norm first, its head's sums formed a stage
    at a time (`norm`, `_norm_sums`, into `sums_ref`; None for another piece's). Where the family copies
    asynchronously (`stage_refs`, `_staging`), each stage reads its slots, which the toolkit's consumer-fed
    walk loads (`fed.Feed`); elsewhere every read goes to global memory."""
    dx_ref, dw_ref, db_ref = outs
    count, length, tokens = piece.count, piece.length, piece.tokens
    zero, biased = jnp.zeros((piece.lanes,), jnp.float32), piece.b_ref is not None
    # The walk's tokens whole stages: those past the block's last K-1 add only to tokens no program here owns.
    steps = whole(tokens + count - 1, staged)
    last = piece.start + steps - 1
    stages, every = steps // staged, max(1, SUMMED // staged)

    def row(t):
        # A token's row of its stage's sums: a stage's tokens down from its newest.
        return (last - t) % staged

    def first_of(stage):
        return last - (stage + 1) * staged + 1

    readers, view = _stage_reads(piece, dy_ref, stage_refs, first_of)

    def gradient(t, window, dy, *, interior: bool):
        kept = piece.kept_inside(t) if interior else piece.kept(t)
        return _preactivation_gradient(piece, window, dy, kept=kept, activation=activation,
                                       sums=None if norm is None else (sums_ref, row(t)), interpret=interpret)

    def turn(i, carry, *, newest, read: Callable, fetch: Callable, interior: bool, solo: bool = False):
        # An interior stage's tokens (`interior`) are inside the row and the program's own: reads unclamped
        # (`readers`) and stores unpredicated, no token's clamp, select or branch beside its products; a
        # solo one's (`solo`) one document's too, no window's or later token's document select.
        held, later, owners, partial = carry
        tokens_ = [newest - i * unrolled - u for u in range(unrolled)]
        reads, dys = [read(t - count + 1) for t in tokens_], [fetch(t) for t in tokens_]
        for t, oldest, dy in zip(tokens_, reads, dys, strict=True):
            read_ = [oldest, *held]
            window = piece.window(read_, solo=solo)
            grad, document = gradient(t, window, dy, interior=interior), read_[-1][1]
            owned = True if interior else (t < piece.start + tokens) & (t < length)
            # Each tap's product and a bias's gradient itself, the stage's plain sums, of the gradient kept
            # where the program owns its token: kept once, each tap's term a multiply-add into its sum, not a
            # product kept and then added.
            kept = _kept(owned, grad)
            terms = [*(kept * x for x in window), *((kept,) if biased else ())]
            partial = [total + term for total, term in zip(partial, terms, strict=True)]
            # The gradients of the later tokens whose taps read this one, those of another document none (a
            # row of one document's each, and a later token past the walk's last a zero carried in).
            shifted = enumerate(zip([grad, *later], [document, *owners], strict=True))
            dx = sum(((_kept(theirs == document, g) if piece.packed and not solo else g) * piece.taps[-1 - j]
                      for j, (g, theirs) in shifted), zero)
            if interior:
                scan.owned_store(dx_ref.at[piece.row, t, piece.columns], dx.astype(dx_ref.dtype))
            else:
                stored_where(dx_ref, (piece.row, t, piece.columns), dx, owned)
            held, later, owners = read_[:-1], [grad, *later[:-1]], [document, *owners[:-1]]
        return held, later, owners, partial

    def stage(index, carry):
        (read, fetch), inside = readers(index)
        newest = last - index * staged

        def walked(carry, *, reads, interior: bool, solo: bool = False):
            if norm is not None:  # its head's sums read as the walk reads (an interior stage's unclamped)
                norm(first=first_of(index), row=row, read=reads[0], fetch=reads[1], solo=solo)
            return lax.fori_loop(0, staged // unrolled, functools.partial(
                turn, newest=newest, read=reads[0], fetch=reads[1], interior=interior, solo=solo), carry)

        stepped = _stage_walk(piece, walked, (read, fetch), inside, oldest=first_of(index) - count + 1,
                              newest=newest)
        *carry, partial = stepped(carry)
        # Its plain sums added into the running ones every `SUMMED` tokens and at the walk's end.
        added = (index % every == every - 1) | (index == stages - 1)
        pl.when(added)(functools.partial(_summed_into, totals_ref, partial, piece.lanes, count, exact=exact))
        return (*carry, [_kept(jnp.logical_not(added), part) for part in partial])

    feed = None
    if stage_refs is not None:
        # The program's one warpgroup loads its own rings: both slots primed, each refilled once given back.
        from dew.nn.kernels.templates.fed import Feed

        tiles = {"inputs": view(0, piece.x_ref, piece.columns), "gradients": view(1, dy_ref, piece.local)}
        feed = Feed(dict(zip(tiles, stage_refs, strict=True)), tiles, lo=jnp.int32(0), hi=jnp.int32(stages),
                    loads=jnp.ones((), bool))
        feed.primed()
    (read, _), _ = readers(0)
    held = [read(last - count + 2 + j) for j in range(count - 1)]
    carry = (held, [zero] * (count - 1), [jnp.int32(-2)] * (count - 1), [zero] * (count + biased))
    _summed_into(totals_ref, None, piece.lanes, count, exact=exact)

    def ringed(index, carry):
        carry = stage(index, carry)
        if feed is not None:
            for ring in feed.rings.values():
                ring.release(ring.turn(index))
            feed.refilled(index)
        return carry

    lax.fori_loop(0, stages, ringed, carry)
    if feed is not None:
        feed.drained()
    # Each tap's running sum as it is stored (an exact one's halves added once); no bias, none summed.
    sums = _summed(totals_ref, piece.lanes, count, exact=exact)
    for tap, total in enumerate(sums[:count]):
        scan.owned_store(dw_ref.at[piece.row, program, tap], total)
    scan.owned_store(db_ref.at[piece.row, program], sum(sums[count:], zero))
