"""A channel walk on Mosaic GPU, the recurrences whose state is a few values a channel (the diagonal scan,
`diagonal`; RWKV4's WKV, `wkv4`): a program takes a row, a span of its tokens and a block of channels, each
thread its channels walking the span's tokens in order: each token's channels read in whole lines, no
exchange between threads. A call over several spans summarises each,
XLA's associative scan joins the summaries for each span's entering state, and a launch walks each span
from its own.
"""

import dataclasses
from collections.abc import Callable

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import mosaic_gpu as plgpu

from dew._rime import facts as cost
from dew.algebra import scaled
from dew.nn.kernels import generation, targets
from dew.nn.kernels.templates import mosaic, outputs, scan
from dew.nn.kernels.templates.axes import whole

TURN = 8
"""The tokens a turn of a walk reads at once, their loads issued before the first is used, so the loads
overlap (a token a turn, each load's latency was the walk's); a backward keeps its state a turn."""

TOKENS = 64
"""The fewest tokens a program walks where the call has them: its spans whole multiples of them (`span`)."""


def _tokens(length: int) -> int:
    """The tokens a span of a call of `length` is a multiple of: `TOKENS`, or the call's own where shorter."""
    return min(TOKENS, length)


def lanes(channels: int, dtype) -> int:
    """The channels a program of a walk over `channels` of `dtype` takes, a vector of `lanes // THREADS` a
    thread: the narrowest whose warp's transfer fills an L1 line (`scan.LINE`: two 16-bit channels, one fp32),
    then the wider ones, then the narrower; the first the channels hold whole."""
    filling = max(1, scan.LINE // (scan.WARP * jnp.dtype(dtype).itemsize))
    for vector in sorted((8, 4, 2, 1), key=lambda vector: (vector < filling, abs(vector - filling))):
        if channels % (scan.THREADS * vector) == 0:
            return scan.THREADS * vector
    raise ValueError(f"no program's channels take {channels} channels")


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


def span(length: int, rows: int, programs: int, target: targets.GpuTarget, resident: int,
         most: int | None = None) -> int:
    """The tokens a program of a call of `rows` rows of `length` tokens walks, `programs` a row's channels
    taking: whole multiples of `_tokens`, the row's spans those whose launch finishes soonest as its waves run
    (`cost.waved_spans`), a wave the device's multiprocessors' `resident` programs each (one where no fact
    states its multiprocessors), among those of at most `most` tokens where given (the checkpoints' room,
    `walk`)."""
    tokens = _tokens(length)
    blocks = -(-length // tokens)
    wave = cost.wave(target.multiprocessors, resident)
    fewest = 1 if most is None else -(-blocks // (most // tokens))
    return -(-blocks // cost.waved_spans(blocks, rows * programs, wave, fewest)) * tokens


@dataclasses.dataclass(frozen=True)
class Walk:
    """A call's launches' facts: its rows, tokens and channels, the tokens a program walks (`span`, whole
    turns), the channels it takes (`lanes`), the fp32 vectors of them its backward keeps a turn (`fields`),
    its bundle's family and whether it is interpreted."""

    rows: int
    length: int
    channels: int
    span: int
    lanes: int
    fields: int
    family: mosaic.Family
    interpret: bool

    @property
    def spans(self) -> int:
        return -(-self.length // self.span)

    @property
    def grid(self) -> tuple[int, int, int]:
        return self.rows, self.spans, self.channels // self.lanes

    def tokens(self) -> list[int]:
        """Each span's tokens in the row, the last span's those short of its end."""
        return [min(self.span, self.length - first) for first in range(0, self.length, self.span)]

    def checkpoints(self):
        """The backward's carry each turn, a channel vector for each of its fields."""
        return plgpu.SMEM((self.span // TURN, self.fields, self.lanes), jnp.float32)


def walk(rows: int, length: int, channels: int, lanes: int, fields: int, family: mosaic.Family,
         interpret: bool) -> Walk:
    """The launches' facts for a call of `rows` rows of `length` tokens and `channels` channels, `lanes` a
    program, its backward keeping `fields` fp32 vectors of them a turn (`Walk.checkpoints`): its tokens as
    many as leave its launch's waves soonest done (`span`), each multiprocessor holding as many programs
    as fit at a thread's most registers, as its launch compiles them (`resources.thread_programs`), among the
    spans of whole turns whose checkpoints each of those programs' share of a multiprocessor's shared memory
    holds (`resources.program_shared`), as its kernel allocates them (`resources.shared_bytes`)."""
    from dew.nn.kernels import targets
    from dew.nn.kernels.templates import resources

    target = generation.interpreted_target() if interpret else generation.gpu_target()
    resident = resources.thread_programs(target, scan.THREADS, target.multiprocessor.thread_registers)
    with generation.as_target(target):
        shared = resources.program_shared(targets.shared_budget(target), resident)

        def staged(turns: int) -> int:
            kept = plgpu.SMEM((turns, fields, lanes), jnp.float32)
            return resources.shared_bytes(family, resources.Scope(program=(kept,)))

        # The most turns whose checkpoints fit, bisected: their bytes alone bound them.
        least, most = 1, shared // (fields * lanes * jnp.dtype(jnp.float32).itemsize)
        while least < most:
            middle = (least + most + 1) // 2
            least, most = (middle, most) if staged(middle) <= shared else (least, middle - 1)
    tokens = span(length, rows, channels // lanes, target, resident, most * TURN)
    return Walk(rows, length, channels, whole(tokens, TURN), lanes, fields, family, interpret)


class Program:
    """A program's view: its row, span and channels, and its loads and stores at them; its span its grid's
    (`block` None) or `block`, for a program walking a row's spans in turn (`launch`'s `spans`)."""

    def __init__(self, shape: Walk, starts_ref, block=None):
        self.shape, self.starts_ref = shape, starts_ref
        self.row = lax.axis_index("rows")
        self.block = lax.axis_index("tokens") if block is None else block
        self.start = self.block * shape.span
        self.columns = pl.ds(lax.axis_index("channels") * shape.lanes, shape.lanes)

    def channels(self, ref, token):
        """`ref`'s channels at `token`, fp32, zero outside the row."""
        return channels_at(ref, self.row, token, self.columns, self.shape.length)

    def parameter(self, ref):
        """A `[D]` parameter's channels, fp32."""
        return plgpu.load(ref.at[self.columns], layout=scan.blocked(self.shape.lanes),
                          optimized=False).astype(jnp.float32)

    def inside(self, token, like):
        """Whether `token` is in the row, laid over `like`'s channels (`mosaic.laid`)."""
        return mosaic.laid(token < self.shape.length, like)

    def first(self, token, like):
        """Whether `token` is a document's first, laid over `like`'s channels; None without documents."""
        if self.starts_ref is None:
            return None
        length = self.shape.length
        marked = self.starts_ref[self.row, jnp.clip(token, 0, length - 1)]
        return mosaic.laid((token >= 0) & (token < length) & (marked != 0), like)

    def summary(self, ref):
        """`ref`'s channels at this program's span (`[B, spans, D]`)."""
        return channels_at(ref, self.row, self.block, self.columns, self.shape.spans)

    def summarised(self, ref, value) -> None:
        scan.owned_store(ref.at[self.row, self.block, self.columns], value)

    def stored(self, ref, token, value) -> None:
        stored_where(ref, (self.row, token, self.columns), value, token < self.shape.length)

    def turns(self, body: Callable, carried, *, reverse: bool = False):
        """`body(turn, tokens, carried)` over the span's turns, `turn` its index and `tokens` its `TURN`
        in order; from the last turn where `reverse`."""
        count = self.shape.span // TURN

        def turn(i, carried):
            at = count - 1 - i if reverse else i
            first = self.start + at * TURN
            return body(at, [first + u for u in range(TURN)], carried)

        return lax.fori_loop(0, count, turn, carried)

    def replay(self, kept, entering, later, dy, inputs: Callable, advance: Callable, adjoint: Callable):
        """Checkpoint a span's forward by turn, then reconstruct each token's read for its adjoint.
        Each turn loads its operands together before the serial updates."""
        layout = scan.blocked(self.shape.lanes)

        def forward(turn, tokens, carry):
            # Each thread's checkpoint its own, which its adjoint walk alone reads back.
            for slot, value in enumerate(carry):
                scan.owned_store(kept.at[turn, slot], value)
            for token, *args in inputs(tokens):
                _, carry = advance(token, carry, *args)
            return carry

        self.turns(forward, entering)

        def back(turn, tokens, grad):
            rows = inputs(tokens)
            dys = [self.channels(dy, token) for token in tokens]
            carry = tuple(plgpu.load(kept.at[turn, slot], layout=layout, optimized=False)
                          for slot in range(len(entering)))
            reads = []
            for (token, *args), along in zip(rows, dys, strict=True):
                read, carry = advance(token, carry, *args)
                reads.append((token, read, along, *args))
            for row in reversed(reads):
                grad = adjoint(grad, *row)
            return grad

        return self.turns(back, later, reverse=True)


def cut(first, value, replaced):
    """`value`, `replaced` where `first` holds (a document's first token, `Program.first`'s, None for none),
    selected: never a product with zero, which an overflowed value made NaN."""
    return value if first is None else jnp.where(first, replaced, value)


def refs_of(refs, operands) -> tuple[list, list]:
    """A launch's refs as its `operands` (None where one is absent), then its outputs' and scratch's."""
    refs = iter(refs)
    return [None if operand is None else next(refs) for operand in operands], list(refs)


def launch(entry, shape: Walk, name: str, out_type, operands, scratch=(), *, whole: bool = False):
    """`entry` launched over `shape`'s grid on `operands` (an absent one None); `whole`, a program a row and a
    block of channels, walking the row's spans in turn (`Program`'s `block`)."""
    rows, spans, channels = shape.grid
    grid = (rows, 1, channels) if whole else (rows, spans, channels)
    return mosaic.kernel(entry, out_type=out_type, grid=grid, grid_names=("rows", "tokens", "channels"),
                         warpgroups=1, interpret=shape.interpret, family=shape.family.name,
                         compiled=mosaic.compiler_params(), name=name, scratch=scratch)(
        *(operand for operand in operands if operand is not None))


def per_token(x, dtype) -> outputs.Output:
    """A `[B, T, D]` output of `x`'s axes in `dtype`."""
    return outputs.output(dtype, outputs.axis(x, 0), outputs.axis(x, 1), outputs.axis(x, 2))


def per_span(x, shape: Walk) -> outputs.Output:
    """A `[B, spans, D]` fp32 output of `x`'s rows and channels."""
    return outputs.output(jnp.float32, outputs.axis(x, 0), outputs.axis(x, 1).ceil_div(shape.span),
                          outputs.axis(x, 2))


def fresh(shape: Walk, starts):
    """Whether a document starts in each span, `[B, spans, 1]` bool (none without `starts`), read in XLA from
    the documents' first tokens `starts` `[B, T]`: a span's map cuts the value entering it alike in either
    direction (a forward state, a cotangent walked back)."""
    if starts is None:
        return jnp.zeros((shape.rows, shape.spans, 1), bool)
    padded = jnp.pad(jnp.asarray(starts, bool), ((0, 0), (0, shape.spans * shape.span - shape.length)))
    return padded.reshape(shape.rows, shape.spans, shape.span).any(axis=-1)[..., None]


RAISES = (64, 32, 16, 8, 4, 2, 1)
"""The powers of two a product's mantissa is raised by in turn where it falls below `2^(1 - power)`
(`normalised`), which bring any normal mantissa back to `[1, 2)`."""


def normalised(mantissa, exponent):
    """A product's mantissa raised back to `[1, 2)` by `RAISES`' powers of two, its exponent (fp32, whole)
    lowered with each, every step exact: a factor at most one that is normal alone then multiplies a mantissa
    of at least one, and the product stays normal (a mantissa raised only to `[1/2, 1]` times a decay of
    e^-87.25 fell below float32's least normal, ReviewRecurrenceBatch). Zero stays zero, its exponent lowered,
    which `extended` reads as zero."""
    for power in RAISES:
        low = mantissa < 2.0 ** (1 - power)
        mantissa = jnp.where(low, mantissa * 2.0 ** power, mantissa)
        exponent = jnp.where(low, exponent - float(power), exponent)
    return mantissa, exponent


LARGE = 2.0 ** 64
"""The magnitude past which a running sum is lowered by 2^64 (`summed_on`)."""


def summed_on(carried, factor, term, first):
    """A running sum `(value, scale)`, its value `2^(64 scale)` times its `value`, walked on by one token:
    its value raised to its scale's range first, then times the token's `factor` (its decay) plus `term`
    lowered to its scale (2^-64 a step, a term so lowered below the value's precision a part it no longer
    holds), a document's first token
    `term` alone at scale zero (selected), and a value past `LARGE` lowered by 2^64, its scale raised. A sum
    from zero is a span's last value less its entering one's decayed share, at most twice float32's largest,
    so it is held in range at two steps and none of its terms is lowered unless the sum outweighs it: a sum
    that falls back below one at a raised scale is raised again first (2^64 a step, exact), so a term after
    a cancellation is lowered no further than the sum it joins, nor its factor applied to a sum shrunk below
    float32's range at its scale. Summed whole, two writes of 2^127 after a state of -2^127 were infinite;
    halved, a least normal write was lost; raised and never lowered, writes of 2^126 and -2^126 left 2^-126
    after them lowered to nothing; raised after the factor, writes of 2^64 and -(2^64 - 2^40) times a decay
    of e^-87.25 underflowed; raised before it alone, a write of 2^-63 after 2^64 decayed by e^-87.25 was
    lowered to the raised scale and flushed (ReviewRecurrenceBatch): the decayed sum is raised again before
    the term joins it."""
    value, scale = _raised(*carried)
    decayed, scale = _raised(factor * value, scale)
    lowered = jnp.where(scale >= 1.0, term * 2.0 ** -64 * _power(scale >= 2.0, -64), term)
    value = cut(first, decayed + lowered, term)
    scale = cut(first, scale, jnp.zeros_like(scale))
    large = jnp.abs(value) >= LARGE
    return jnp.where(large, value * 2.0 ** -64, value), scale + _counted(large)


def _raised(value, scale):
    """`(value, scale)` raised back toward its range where it fell below one at a raised scale, 2^64 a step
    (exact), at most twice: once below one at a scale of one or more, again below 2^-64 at two or more. One
    select between the value and its raised copy, the second step a product with the power of two the
    comparison selects: two selects chained a step, at each of a token's two running sums, XLA's CPU compile
    of a bf16 diagonal scan's three-span forward stalled on the chained selects, where one did not. The
    value
    unraised is passed as it is, never times one, which flushes a subnormal where the arithmetic flushes to
    zero (XLA's CPU interpreter: ReviewRecurrenceBatch)."""
    magnitude = jnp.abs(value)
    once = (scale >= 1.0) & (magnitude < 1.0)
    twice = once & (scale >= 2.0) & (magnitude < 2.0 ** -64)
    raised = jnp.where(once, value * 2.0 ** 64 * _power(twice, 64), value)
    return raised, scale - _counted(once) - _counted(twice)


def _power(selected, exponent: int):
    """`2^exponent` where `selected`, one elsewhere (exact as a factor)."""
    return jnp.where(selected, 2.0 ** exponent, 1.0)


def _counted(selected):
    """One where `selected`, zero elsewhere: a scale's step."""
    return jnp.where(selected, 1.0, 0.0)


REACH = 2048
"""The exponent bound a span's map is held within as a scaled value (`dew.algebra.scaled`, `held`): a decay's
exponents from `LEAST` to zero, a value's within float32's range and its sums' just past it, so XLA's scan
over the spans takes one bound at every level."""

LEAST = -1100
"""The least exponent a span's map keeps (`held`): below it a nonzero value is held at it, still nonzero
(an infinite value times it infinite, as the walk's), and zero against any finite float32 it meets."""


def held(value: scaled.Scaled) -> scaled.Scaled:
    """`value` bound within `REACH`, a nonzero one's exponent no lower than `LEAST`: only a structural zero
    (a cut, its map's flag) is zero, where zeroed below `2^LEAST` a decay of e^-4096 cut an infinite state the
    walk carries (ReviewRecurrenceBatch)."""
    return scaled.Scaled(value.significand, jnp.maximum(value.exponent, LEAST), REACH)


def extended(mantissa, exponent) -> scaled.Scaled:
    """`mantissa 2^exponent` (a summary's mantissa and its whole exponent) as a scaled value
    (`dew.algebra.scaled.Scaled`), so a span's decays and sums compose (`multiplied`, `added`) whatever their
    exponents, each step rounded once, where held as float32 they left its range."""
    return held(scaled.normalized(mantissa, jnp.asarray(exponent).astype(jnp.int32), REACH))


def multiplied(first: scaled.Scaled, second: scaled.Scaled) -> scaled.Scaled:
    """Two scaled values' product (`scaled.mul`), held (`held`)."""
    return held(scaled.mul(first, second))


def added(first: scaled.Scaled, second: scaled.Scaled) -> scaled.Scaled:
    """Two scaled values' sum (`scaled.add`), held (`held`)."""
    return held(scaled.add(first, second))


def chosen(condition, first: scaled.Scaled, second: scaled.Scaled) -> scaled.Scaled:
    """`first` where `condition`, else `second` (`scaled.where`), held."""
    return held(scaled.where(condition, first, second))


def zero_decay(decay: scaled.Scaled):
    """Whether a span's decay is numerically zero (a gate of -inf): not a cut, which a flag carries (an
    infinite value entering it is NaN, as the walk's `0 inf`)."""
    return decay.significand == 0


def valued(value: scaled.Scaled):
    """A scaled value as float32 (`scaled.landed`): zero below its least, infinite past its largest."""
    return scaled.landed(value)
