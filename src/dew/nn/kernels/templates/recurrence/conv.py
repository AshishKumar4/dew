"""The short causal conv of the recurrent mixers on Mosaic GPU (`short_conv.conv`'s kernels): a program a
row, a block of `TOKENS` tokens and a warpgroup's `scan.THREADS` channels of a piece, each thread one channel
walking its tokens in order, each token's window read at the conv's K shifts (their overlap in L1).

The forward reads each token's channels once and writes each output once; a normalised piece (a delta rule's
queries and keys, one head a program, `scan.THREADS` wide) sums its head's squares across the warpgroup a
token (`scan.summed`). The backward walks its tokens from the block's last, and the K-1 past it which the
next block owns, carrying the pre-activation gradients of the K-1 tokens after a token, so each token's conv,
activation and their gradients are computed once and its input's gradient written once; each program sums its
own tokens' tap and bias gradients, which XLA adds. It walks every piece unnormalised, its output gradient
taken through a normalised piece's norm by a launch before it (`through`), which recomputes the piece's
activation by the forward's walk and joins every piece's gradient into the backward's one. The arithmetic
is `short_conv`'s: the products summed tap by tap from the oldest (`short_conv.preactivation`'s order),
the SiLU's sigmoid one quotient, the norm's root and inverse each rounded once.
"""

import functools
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.mosaic.gpu import fragmented_array as fa
from jax.experimental.pallas import mosaic_gpu as plgpu
from jax.extend.mlir.dialects import vector as vector_dialect

from dew.nn.kernels import generation, short_conv, targets, tuning
from dew.nn.kernels.templates import cost, mosaic, outputs, scan
from dew.nn.kernels.templates.axes import whole
from dew.nn.precision import compensated_add, compensated_sum, logistic_and_slope, logistic_value

TOKENS = 64
"""The most tokens a program walks: a backward program computes K-1 past them, `(K - 1) / TOKENS` extra."""


def _tokens(length: int) -> int:
    """The tokens a program of a call of `length` walks: `TOKENS`, or the call's own where shorter. Fixed at
    `TOKENS`, a decode token's conv walked 64 masked tokens, 29 us a piece on an A100 against the Triton
    conv's 10 (M-JS-18)."""
    return min(TOKENS, length)


UNROLLED = 8
"""The most tokens a turn of a walk reads at once, their inputs (and in the backward their output gradients)
loaded before the first is used, so the loads overlap: a token a turn, each load's latency was the walk's
(an A100's conv training step 2.11 ms against the Triton conv's 1.81, M-JS-20)."""


def _unrolled(steps: int) -> int:
    """The tokens a turn of a walk of `steps` reads at once: `UNROLLED`'s widest power of two dividing it."""
    return next(unrolled for unrolled in (UNROLLED, 4, 2, 1) if steps % unrolled == 0)


def backward_unrolled(lanes_: int, count: int, family: mosaic.Family) -> int:
    """The tokens a backward walk's turn reads at once (`_backward_walk`): `UNROLLED`'s widest power of two
    whose turn's live values a thread holds within its registers (`resources.live_registers`, a thread's
    `lanes_ // THREADS` channels a value): the turn's tokens' inputs and output gradients, two a token; the
    walk's carry, its window's `count - 1` inputs and later tokens' `count - 1` gradients, its compensated
    tap and bias sums (two each of `count + 1`) and its `count` taps; and a token's gradient's own values in
    flight (the pre-activation, the activation and its gate, the gradient, its input's gradient and a window
    product). Capped at eight channel-tokens a
    thread, two 16-bit channels a thread walked four tokens a turn, the GH200's and A100's backward 6.5% and
    2.2% slower than at eight (M-JS-130b), which hold."""
    from dew.nn.kernels.templates import resources

    value = (1, lanes_, jnp.float32)
    walk = 2 * (count - 1) + 2 * (count + 1) + count
    flight = 6
    budget = resources.facts().thread_registers
    for unrolled in (UNROLLED, 4, 2):
        if resources.live_registers(family, [value] * (2 * unrolled + walk), [value] * flight) <= budget:
            return unrolled
    return 1


def lanes(parts, dtype) -> int:
    """The channels a program of a conv of `parts` (`(width, head)` each) of `dtype` takes, a vector of
    `lanes // THREADS` a thread: the narrowest whose warp's transfer fills an L1 line (`scan.LINE`: two
    16-bit channels, one fp32), the most programs a conv's channels give whose warps still read whole lines,
    then the wider ones, then the narrower; the first every piece's width holds whole, a normalised piece's
    head summed in at most a warp's threads (`scan.grouped_summed`) or across the warpgroup at one a thread
    (`scan.summed`), so a normalised 16-bit head of 128 channels takes four a thread. On Qwen3.5-27B's
    conv, one unnormalised piece of 10,240 channels, two 16-bit channels a thread took an A100 0.1395 ms
    forward and 0.6317 backward, a GH200 0.0655 and 0.2396, against eight's (a 128-bit transfer) 0.1688
    and 0.6766, 0.0958 and 0.2950, four's between (M-JS-104, its probe at 13f3a3a27b5); one 16-bit channel
    a thread, half a line a warp, a GH200's conv training step took 1.07 ms against the Triton conv's 0.77
    (M-JS-20)."""
    filling = max(1, scan.LINE // (scan.WARP * jnp.dtype(dtype).itemsize))
    for vector in sorted((8, 4, 2, 1), key=lambda vector: (vector < filling, abs(vector - filling))):
        span = scan.THREADS * vector
        if all(width % span == 0 and (head is None or vector == 1 or head // vector <= scan.WARP)
               for width, head in parts):
            return span
    raise ValueError(f"no program's channels divide the conv's pieces {parts}")


def _group(head: int | None, lanes_: int) -> int | None:
    """The threads a normalised head's channels take at `lanes_` a program (None: the warpgroup's, one a
    thread)."""
    vector = lanes_ // scan.THREADS
    return None if head is None or vector == 1 else head // vector


def fits(width: int, head: int | None) -> bool:
    """Whether a piece of `width` channels steps here: whole warpgroups of them, a normalised piece's head
    one (its row sum the warpgroup's)."""
    return width % scan.THREADS == 0 and head in (None, scan.THREADS)



def _kept(kept, value: jax.Array) -> jax.Array:
    """`value` where the scalar `kept` holds, else zeros (`mosaic.laid`)."""
    return jnp.where(mosaic.laid(kept, value), value, jnp.zeros_like(value))


def channels_at(ref, row, token, columns, length: int):
    """`ref`'s program's channels (`columns`) at `token` of `row`, fp32, zero before the row's first and
    past its last."""
    inside = (token >= 0) & (token < length)
    at = ref.at[row, jnp.clip(token, 0, length - 1), columns]
    value = plgpu.load(at, layout=scan.blocked(columns.size), optimized=False).astype(jnp.float32)
    return _kept(inside, value)


def _owner(documents_ref, row, token, length: int):
    """The packed document `token` of `row` is in, -1 outside the row; 0 without documents."""
    if documents_ref is None:
        return jnp.int32(0)
    inside = (token >= 0) & (token < length)
    return jnp.where(inside, documents_ref[row, jnp.clip(token, 0, length - 1)], -1)


def stored_where(ref, at: tuple, value, when) -> None:
    """`value` stored at `ref[at]` in its dtype where `when` holds (a token inside the row, or its own)."""
    @pl.when(when)
    def _():
        plgpu.store(ref.at[at], value.astype(ref.dtype), optimized=False)


def _activated(pre, activation: bool):
    """The SiLU of the conv's sums, causal_conv1d's one quotient, and their sigmoid (None without one)."""
    if not activation:
        return pre, None
    return pre / (1.0 + jnp.exp(-pre)), logistic_value(pre)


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
    return inline(functools.partial(_split_taps, lanes_=lanes_, count=count))(weights)


def _split_taps(_, held, *, lanes_: int, count: int) -> tuple:
    """`read_taps`' body (`plgpu.inline_mgpu`'s): a thread's register of its lanes' taps side by side, a
    vector of its lanes a tap (`vector.shuffle` of every `count`-th element from the tap's)."""
    width = lanes_ // scan.THREADS
    (register,) = held.registers.flat
    lane = fa.WGStridedFragLayout((lanes_,), vec_size=width)
    return tuple(fa.FragmentedArray(_registers=np.array([vector_dialect.shuffle(
        register, register, list(range(tap, width * count, count)))], dtype=object), _layout=lane,
        _is_signed=None) for tap in range(count))


class _Piece:
    """A program's view of its piece: its row, its tokens' first, its channels in the operand and the
    piece, the taps and bias it reads, and the masks."""

    def __init__(self, refs, *, first: int, local, length: int, count: int, tokens: int, lanes_: int,
                 interpret: bool):
        self.x_ref, self.w_ref, self.b_ref, self.valid_ref, self.documents_ref = refs
        self.row, self.length, self.count = lax.axis_index("rows"), length, count
        self.start = lax.axis_index("tokens") * tokens
        self.local, self.columns = pl.ds(local, lanes_), pl.ds(first + local, lanes_)
        self.lanes = lanes_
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

    def read(self, token):
        """`token`'s input and its document, as a window slides over them (`window`)."""
        return self.input(token), self.owner(token)

    @staticmethod
    def window(read):
        """A token's window from its `count` tokens' reads (`read`), oldest first, the token last: each input
        of another document zero. A walk slides it a token at a time, one token's read a step: read anew, a
        window's `count` inputs and documents a token put an A100's conv training step at 2.65 ms against
        the Triton conv's 1.81 (M-JS-18)."""
        document = read[-1][1]
        return [_kept(theirs == document, value) for value, theirs in read]

    def preactivation(self, window):
        return short_conv.preactivation(window, self.taps, self.bias)


def _named(kernel: str, parts: tuple) -> str:
    """A launch's name, which its call's location carries (`lowered.kernel_calls`): its kernel's and its
    pieces' widths, a normalised piece's marked."""
    return kernel + "_" + "_".join(f"{width}{'n' if head else ''}" for width, head in parts)


def _walked(piece: _Piece, *, tokens: int, activation: bool, emit: Callable,
            fetch: Callable | None = None) -> None:
    """A program's `tokens` in order from its block's first, each token's activation (`_activated`, fp32)
    given to `emit` with the token and what `fetch` loads of it (None without one), a turn's reads and
    fetches loaded before its first token is computed (`UNROLLED`)."""
    count, unrolled = piece.count, _unrolled(tokens)

    def turn(i, held):
        first_token = piece.start + i * unrolled
        reads = [piece.read(first_token + u) for u in range(unrolled)]
        fetched = [None if fetch is None else fetch(first_token + u) for u in range(unrolled)]
        for u, (latest, given) in enumerate(zip(reads, fetched, strict=True)):
            read = [*held, latest]
            emit(first_token + u, _activated(piece.preactivation(piece.window(read)), activation)[0], given)
            held = read[1:]
        return held

    lax.fori_loop(0, tokens // unrolled, turn,
                  [piece.read(piece.start - count + 1 + j) for j in range(count - 1)])


def _programs(parts, lanes_: int):
    """Each of `parts`' programs' range among a launch's channel programs, its first channel and its head."""
    return [(first // lanes_, (first + width) // lanes_, first, head) for first, width, head in pieces(parts)]


@tuning.lowered_once(("parts", "activation", "eps", "dtype", "family", "interpret"))
def forward(x, taps, bias, valid, documents, *, parts: tuple, activation: bool, eps: float, dtype,
            family: mosaic.Family, interpret: bool = False):
    """Every piece's output in one launch, `[B, T, width]` each of `parts` (each `(width, head)` in channel
    order): `x`'s channels convolved by `taps` `[C, K]` plus `bias`, activated and, a piece with a `head`,
    l2-normalised over each head, each program's channels its piece's (`lanes`). Lowered once a configuration
    (`tuning.lowered_once`): a model's layers' identical convs were each lowered again (two Mamba layers six
    Mosaic calls to one's four, jsf-r06p). A launch a piece, a decode token's conv took three, 10.1 us on an
    H100 against the Triton conv's one at 4.8 (M-JS-25)."""
    rows, length, _ = x.shape
    count, tokens, lanes_ = taps.shape[1], _tokens(length), lanes(parts, x.dtype)
    operands = [x, taps, bias, valid, documents]
    bounds = _programs(parts, lanes_)

    def walk(piece: _Piece, out_ref, exchanged, head: int | None):
        group = _group(head, lanes_)

        def emit(t, out, _):
            if head is not None:
                out = out * scan.inverse_norm(out, eps, exchanged, group=group, interpret=interpret)
            stored_where(out_ref, (piece.row, t, piece.local), _kept(piece.kept(t), out), t < length)

        _walked(piece, tokens=tokens, activation=activation, emit=emit)

    def entry(*refs):
        *given, exchanged = refs
        given, out_refs = given[:-len(parts)], given[-len(parts):]
        given = iter(given)
        found = [next(given) if operand is not None else None for operand in operands]
        program = lax.axis_index("channels")
        for (lo, hi, first, head), out_ref in zip(bounds, out_refs, strict=True):
            @pl.when((program >= lo) & (program < hi))
            def _(lo=lo, first=first, head=head, out_ref=out_ref):
                walk(_Piece(found, first=first, local=(program - lo) * lanes_, length=length, count=count,
                            tokens=tokens, lanes_=lanes_, interpret=interpret), out_ref, exchanged, head)

    # Each piece's rows and tokens `x`'s, its width its own (a share of the channels the config sets).
    out_type = tuple(outputs.output(dtype, outputs.axis(x, 0), outputs.axis(x, 1), width)
                     for width, _ in parts)
    grid = (rows, pl.cdiv(length, tokens), x.shape[-1] // lanes_)
    launched = mosaic.kernel(entry, out_type=out_type, grid=grid,
                             grid_names=("rows", "tokens", "channels"), warpgroups=1, interpret=interpret,
                             family=family.name, compiled=mosaic.compiler_params(),
                             name=_named("short_conv", parts), scratch=(scan.scratch(),))
    return tuple(launched(*(operand for operand in operands if operand is not None)))


@tuning.lowered_once(("parts", "activation", "eps", "family", "interpret"))
def through(x, taps, bias, valid, documents, dys: tuple, *, parts: tuple, activation: bool, eps: float,
            family: mosaic.Family, interpret: bool = False):
    """The conv's output gradient before its pieces' norms, `[B, T, C]` fp32, in one launch over `forward`'s
    programs: a normalised piece's `scale (dy - (u . dy) u)` along each head, `u` its activation's unit and
    `scale` its inverse norm, the activation recomputed by the forward's walk (`_walked`), the head's sums
    of squares and of `u dy` the forward's (`scan.inverse_norm`'s, fp32, the root and inverse each rounded
    once); every other piece's `dy` (`dys`, one each of `parts`, any dtype) as given, each at its channels.
    Taken inside the backward's walk, the head's two sums a token were a warp's shuffles on its sequential
    path, at 255 registers a thread: Qwen3.5-4B's conv backward 0.75 ms a layer on a GH200 against its
    forward's 0.07 (M-JS-250). Taken by XLA from a recomputing launch's fp32 activation and joined by a
    concatenation, the glue around the conv's launches was 0.342 ms a layer against 0.233 (M-JS-254)."""
    rows, length, _ = x.shape
    count, tokens, lanes_ = taps.shape[1], _tokens(length), lanes(parts, x.dtype)
    unrolled = _unrolled(tokens)
    operands = [x, taps, bias, valid, documents]

    def normed(piece: _Piece, dy_ref, out_ref, exchanged, head: int):
        group = _group(head, lanes_)

        def emit(t, out, dy):
            scale = scan.inverse_norm(out, eps, exchanged, group=group, interpret=interpret)
            unit = out * scale
            projected = (scan.summed(unit * dy, exchanged, interpret=interpret) if group is None
                         else scan.grouped_summed(unit * dy, group, interpret=interpret))
            stored_where(out_ref, (piece.row, t, piece.columns), scale * (dy - projected * unit), t < length)

        _walked(piece, tokens=tokens, activation=activation, emit=emit,
                fetch=lambda t: channels_at(dy_ref, piece.row, t, piece.local, length))

    def copied(row, start, local, columns, dy_ref, out_ref):
        def turn(i, carried):
            at = [start + i * unrolled + u for u in range(unrolled)]
            loaded = [channels_at(dy_ref, row, t, local, length) for t in at]
            for t, dy in zip(at, loaded, strict=True):
                stored_where(out_ref, (row, t, columns), dy, t < length)
            return carried

        lax.fori_loop(0, tokens // unrolled, turn, jnp.int32(0))

    def entry(*refs):
        *given, out_ref, exchanged = refs
        given = iter(given)
        found = [next(given) if operand is not None else None for operand in operands]
        dy_refs = list(given)
        program = lax.axis_index("channels")
        for (lo, hi, first, head), dy_ref in zip(_programs(parts, lanes_), dy_refs, strict=True):
            @pl.when((program >= lo) & (program < hi))
            def _(lo=lo, first=first, head=head, dy_ref=dy_ref):
                local = (program - lo) * lanes_
                if head is None:
                    copied(lax.axis_index("rows"), lax.axis_index("tokens") * tokens, pl.ds(local, lanes_),
                           pl.ds(first + local, lanes_), dy_ref, out_ref)
                    return
                normed(_Piece(found, first=first, local=local, length=length, count=count, tokens=tokens,
                              lanes_=lanes_, interpret=interpret), dy_ref, out_ref, exchanged, head)

    out_type = outputs.output(jnp.float32, outputs.axis(x, 0), outputs.axis(x, 1), outputs.axis(x, 2))
    grid = (rows, pl.cdiv(length, tokens), x.shape[-1] // lanes_)
    launched = mosaic.kernel(entry, out_type=out_type, grid=grid,
                             grid_names=("rows", "tokens", "channels"), warpgroups=1, interpret=interpret,
                             family=family.name, compiled=mosaic.compiler_params(),
                             name=_named("short_conv_through", parts), scratch=(scan.scratch(),))
    return launched(*(operand for operand in operands if operand is not None), *dys)


def backward(x, taps, bias, valid, documents, dy, *, activation: bool, family: mosaic.Family,
             interpret: bool = False):
    """The conv's gradients in one launch, every channel unnormalised (a normalised piece's norm's transpose
    taken before it, `through`): the input's gradient `[B, T, C]` in `x`'s dtype from the
    output's `dy` `[B, T, C]` (any dtype), and the tap and bias gradients `[K, C]` and `[C]` fp32 (the bias's
    zero without one), each program walking its row's span of tokens (`span`) on the device the launch runs
    (the interpreted one's facts where `interpret`). A launch a piece wrote its piece's input gradient apart,
    which XLA joined: 0.66 of an A100's 2.65 ms conv training step at Qwen3.5-0.8B's widths (M-JS-18)."""
    rows, length, channels = x.shape
    target = generation.interpreted_target() if interpret else generation.gpu_target()
    return _backward(x, taps, bias, valid, documents, dy, activation=activation, family=family,
                     interpret=interpret,
                     tokens=span(length, rows, channels // lanes(((channels, None),), x.dtype), target))


def span(length: int, rows: int, programs: int, target: targets.GpuTarget) -> int:
    """The tokens a backward program of a call of `rows` rows of `length` tokens walks, `programs` a row's
    channels taking: whole walks of the forward's (`_tokens`), the row's spans those whose launch finishes
    soonest as its waves run (`cost.waved_spans`), a wave the most programs the device's multiprocessors
    hold at once, each at most what it holds of one warpgroup at a thread's most registers (its file over a
    warpgroup of them; one where no fact states its multiprocessors). Each program writes its row's and
    span's tap and bias partials, which a sum joins after the launch: a program to every 64 tokens,
    Qwen3.5-4B's conv's partials at four rows of 12,288 tokens were 100 MB a layer, which XLA held to the
    step's end (row 6027's residual, 2.22 GB of a compile-only GH200's step)."""
    tokens = _tokens(length)
    blocks = -(-length // tokens)
    held = target.multiprocessor
    wave = cost.wave(target.multiprocessors, held.registers // (scan.THREADS * held.thread_registers))
    return -(-blocks // cost.waved_spans(blocks, rows * programs, wave)) * tokens


@tuning.lowered_once(("activation", "family", "interpret", "tokens"))
def _backward(x, taps, bias, valid, documents, dy, *, activation: bool, family: mosaic.Family,
              interpret: bool, tokens: int):
    """`backward`'s launch, each program walking `tokens` of its row, its walk emitted once. Lowered once a
    configuration (`tuning.lowered_once`), as a model's layers' identical convs share it."""
    rows, length, channels = x.shape
    count, lanes_ = taps.shape[1], lanes(((channels, None),), x.dtype)
    blocks = pl.cdiv(length, tokens)
    operands = [x, taps, bias, valid, documents]

    def entry(*refs):
        *given, dy_ref, dx_ref, dw_ref, db_ref = refs
        given = iter(given)
        found = [next(given) if operand is not None else None for operand in operands]
        local = lax.axis_index("channels") * lanes_
        piece = _Piece(found, first=0, local=local, length=length, count=count, tokens=tokens,
                       lanes_=lanes_, interpret=interpret)
        _backward_walk(piece, dy_ref, (dx_ref, dw_ref, db_ref), activation=activation, tokens=tokens,
                       family=family)

    # The input's gradient `x`'s axes; the taps' and bias's partials a program's rows by its token spans
    # (`x`'s tokens over `tokens`), the taps' count and the channels.
    row, spans, channel = outputs.axis(x, 0), outputs.axis(x, 1).ceil_div(tokens), outputs.axis(x, 2)
    out_type = (outputs.output(x.dtype, row, outputs.axis(x, 1), channel),
                outputs.output(jnp.float32, row, spans, outputs.axis(taps, 1), channel),
                outputs.output(jnp.float32, row, spans, channel))
    launched = mosaic.kernel(entry, out_type=out_type, grid=(rows, blocks, channels // lanes_),
                             grid_names=("rows", "tokens", "channels"), warpgroups=1, interpret=interpret,
                             family=family.name, compiled=mosaic.compiler_params(),
                             name=_named("short_conv_backward", ((channels, None),)))
    dx, dw, db = launched(*(operand for operand in operands if operand is not None), dy)
    # The bias's partials summed in one rounding, the one rule of a conv's bias (`short_conv.conv_bias`).
    return dx, jnp.sum(dw, axis=(0, 1)), compensated_sum(db, (0, 1))


def pieces(parts):
    """Each of a conv's `parts` (`(width, head)` in channel order) as its first channel, width and head."""
    first = 0
    for width, head in parts:
        yield first, width, head
        first += width


def _backward_walk(piece: _Piece, dy_ref, outs, *, activation: bool, tokens: int, family: mosaic.Family):
    """A program's tokens' gradients, walked from its block's last and the K-1 past it which the next block
    owns, carrying the pre-activation gradients of the K-1 tokens after a token: its input's gradient written
    once at its channels (`piece.columns`), its tap and bias gradients summed over its own tokens compensated
    (`precision.compensated_add`), each block's rounded once: summed plainly a token at a time, the taps'
    gradient was 1.36 times XLA's conv's distance from float64 interpreted and 1.51 natively (row 5441)."""
    dx_ref, dw_ref, db_ref = outs
    count, length = piece.count, piece.length
    block = lax.axis_index("tokens")
    zero = jnp.zeros((piece.lanes,), jnp.float32)
    # The walk's tokens a whole number of turns (`backward_unrolled`): those past the block's last K-1 add
    # only to tokens no program here owns.
    unrolled = backward_unrolled(piece.lanes, count, family)
    steps = whole(tokens + count - 1, unrolled)
    last = piece.start + steps - 1

    def gradient(t, window, dy):
        """`t`'s pre-activation gradient from its output's `dy`, through the SiLU."""
        pre = piece.preactivation(window)
        _, gate = _activated(pre, activation)
        grad = _kept(piece.kept(t), dy)
        if gate is not None:
            grad = grad * gate + (grad * pre) * logistic_and_slope(pre)[1]
        return grad

    def turn(i, carry):
        held, later, owners, sums = carry
        newest = last - i * unrolled
        tokens_ = [newest - u for u in range(unrolled)]
        reads = [piece.read(t - count + 1) for t in tokens_]
        dys = [channels_at(dy_ref, piece.row, t, piece.local, length) for t in tokens_]
        for t, oldest, dy in zip(tokens_, reads, dys, strict=True):
            read = [oldest, *held]
            window = piece.window(read)
            grad, document = gradient(t, window, dy), read[-1][1]
            owned = (t < piece.start + tokens) & (t < length)
            sums = [compensated_add(total, (_kept(owned, term), zero))
                    for total, term in zip(sums, [*(grad * inputs for inputs in window), grad], strict=True)]
            dx = zero
            reads = zip([grad, *later], [document, *owners], strict=True)
            for shift, (value, theirs) in enumerate(reads):
                dx = dx + _kept(theirs == document, value) * piece.taps[count - 1 - shift]
            stored_where(dx_ref, (piece.row, t, piece.columns), dx, owned)
            held, later, owners = read[:-1], [grad, *later[:-1]], [document, *owners[:-1]]
        return held, later, owners, sums

    held = [piece.read(last - count + 2 + j) for j in range(count - 1)]
    carry = (held, [zero] * (count - 1), [jnp.int32(-2)] * (count - 1), [(zero, zero)] * (count + 1))
    *_, sums = lax.fori_loop(0, steps // unrolled, turn, carry)
    # Each compensated sum's two halves added once, as it is stored.
    totals = [high + low for high, low in sums]
    for tap in range(count):
        plgpu.store(dw_ref.at[piece.row, block, tap, piece.columns], totals[tap], optimized=False)
    plgpu.store(db_ref.at[piece.row, block, piece.columns], totals[count], optimized=False)
