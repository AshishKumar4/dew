"""The short causal conv of the recurrent mixers on Rime's kernels (`rime.depthwise_conv1d_fwd` and `_bwd`).

`linear.causal_conv1d` is the depthwise causal conv over a `[B, T, C]` projection with `[C, K]` taps
(K a few tokens), its bias and silu, which the gated delta net, Kimi's delta attention and Mamba run
before their scans; the delta rules then l2-normalise each query and key head. As XLA computes it, the
backward reads and writes the `[B, T, C]` activation once for each of the norm's, silu's and the conv's
transposes, several of them in fp32. Rime's forward reads the projection once and writes each piece once,
in its own dtype, a normalised piece's heads summed across a head's threads; its backward reads the
projection and each piece's cotangent once and writes the input's gradient once, its tap and bias gradients
summed program by program, as causal-conv1d's channel-last backward does (Dao-AILab/causal-conv1d
csrc/causal_conv1d_bwd.cu). Neither saves anything but the projection; packed documents and a valid mask
ride the same launches.

The conv selector (`CONV`) runs them where Rime's planner admits the conv on the device's target and XLA's
conv elsewhere, reported as the call's route ('short_conv'). The arithmetic is `causal_conv1d`'s in fp32, each
output rounded once to its dtype: the conv's products summed tap by tap from the oldest (`preactivation`), the
sigmoid's quotient and the norm's root and inverse each rounded once (the composites' decompositions state it,
`dew._rime.composites.recurrence`). Every output and gradient is within the float64 gate of XLA's conv
(tests/test_short_conv.py).
"""

import dataclasses
from collections.abc import Sequence

import jax
import jax.numpy as jnp
import numpy as np

from dew._rime import rows_dispatch as _rime_rows
from dew._rime.composites import common as rime_common
from dew.nn.activations import silu
from dew.nn.derivatives import Realization, Statement, bind, with_gradients_formed
from dew.nn.precision import L2NORM_EPS, at_least_fp32, broadcast_summed, l2_normed

from . import generation
from .generation import INHERENT, Choice
from .selection import Kernel, Op, Requirement

DTYPES = (jnp.dtype(jnp.float32), jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float16))


@dataclasses.dataclass(frozen=True)
class ConvCase:
    """A conv as the conv selector reads it (`CONV`): whether no mesh axis splits its operand (`whole`), the
    operand's `shape` and `dtype`, the dtype it is written in (`out`), its `taps` and their dtype
    (`taps_dtype`), its pieces (`parts`, `(width, head)` each), its bias's dtype (None: no bias), and whether
    it has an activation, a valid mask and packed documents."""

    whole: bool
    shape: tuple[int, ...]
    dtype: np.dtype
    out: np.dtype
    taps: int
    taps_dtype: np.dtype
    parts: tuple[tuple[int, int | None], ...]
    bias: np.dtype | None = None
    activation: bool = True
    valid: bool = False
    documents: bool = False


SUPPORTS: tuple[Requirement[ConvCase], ...] = (
    Requirement('placement', lambda case: case.whole,
                "a mesh axis splits the conv's operands, and the kernels see whole arrays",
                row='ledger 1306'),
    Requirement('shape', lambda case: len(case.shape) == 3 and case.shape[1] > 0,
                lambda case: f"a conv over {case.shape}; the kernels take [B, T, C]", row=INHERENT),
    Requirement('dtype', lambda case: case.dtype in DTYPES and case.out in DTYPES,
                lambda case: f"{case.dtype} inputs into {case.out}; the kernels read and write float32, "
                             "bfloat16 or float16, summing in float32", row=INHERENT),
    Requirement('pieces', lambda case: sum(width for width, _ in case.parts) == case.shape[-1],
                lambda case: f"pieces {case.parts} of {case.shape[-1]} channels", row=INHERENT),
)
"""What the kernels need of a conv: an operand no mesh axis splits, and the shapes, dtypes and pieces they
take; Rime's planner admits the rest on the device's target (`RIME_CONV`)."""


def conv_pieces_form(parts: Sequence[tuple[int, int | None]], dtype) -> tuple[tuple[int, int, str], ...]:
    """A conv's pieces as Rime's composites name them (`composites.recurrence.ConvPieces`): each piece's
    width, its heads' width (zero: not normalised) and its output's dtype."""
    name = jnp.dtype(dtype).name
    return tuple((width, head or 0, name) for width, head in parts)


def _conv_launches(x, taps, bias, valid, documents, *, parts, activation, out):
    """A conv's launches as its dispatch makes them, forward then reverse."""
    made = _forward(x, taps, bias, valid, documents, parts, activation, L2NORM_EPS, out)
    return _backward(x, taps, bias, valid, documents, made, parts, activation, L2NORM_EPS, out)


def _rime_conv_declined(case: ConvCase, sm: str) -> str | None:
    """Why Rime's own planner declines the conv's forward and backward launches at its operands on `sm`
    (`composites.common.Launch.declined`, as XLA's pass plans them), under the run's numerics."""
    batch, seq_len, channels = case.shape
    masks = jax.ShapeDtypeStruct((batch, seq_len), jnp.int32)
    operands = (jax.ShapeDtypeStruct(case.shape, case.dtype),
                jax.ShapeDtypeStruct((channels, case.taps), case.taps_dtype),
                None if case.bias is None else jax.ShapeDtypeStruct((channels,), case.bias),
                masks if case.valid else None, masks if case.documents else None)
    return rime_common.launch(_conv_launches, *operands, parts=case.parts, activation=case.activation,
                              out=case.out).declined(sm)


RIME_CONV = _rime_rows.rime_kernel(SUPPORTS, _rime_conv_declined, "short conv")

CONV: Op[ConvCase] = Op(
    Choice.SHORT_CONV,
    (RIME_CONV, Kernel('xla', (), generic=True, portable=True)),
    lambda case: 'rime' if generation.backend() == 'gpu' else 'xla')
"""The conv selector: Rime's kernels on a GPU, else XLA's conv; a GPU call Rime's requirements refuse takes
XLA's, its refusal reported on the route (`selection._automatic`)."""


def preactivation(window, taps, bias):
    """The conv's sum, tap by tap from the oldest token, then the bias: `window` and `taps` each tap's
    inputs `[..., C]` and weights `[C]` (a kernel's a thread's channels of each), oldest first, in the sum's
    dtype (fp32 in the kernels; the portable conv's and the decode reference's at least fp32): the one order
    and the one statement of it every conv path adds in, the template's conv and decode step included."""
    total = window[0] * taps[0]
    for inputs, tap in zip(window[1:], taps[1:], strict=True):
        total = total + inputs * tap
    return total if bias is None else total + bias


def tap_rows(taps: jax.Array) -> jax.Array:
    """A conv's taps as its module stores them, `[C, 1, K]` (`linear.DepthwiseConv1d`, the checkpoint's
    layout), as each channel's row of `K`, `[C, K]`: the view the conv's arithmetic and launches read, taken
    inside the conv's own rule (`conv`), so a scanned layer's backward holds the stored taps, never a copy of
    them (row 19956)."""
    return taps[:, 0]


def spread_taps(taps: jax.Array, leading: tuple[int, ...]) -> list[jax.Array]:
    """A conv's taps `[C, K]`, each tap's weights `[C]` spread over the rows and tokens of `leading` `[B, S]`
    through Dew's one broadcast (`precision.broadcast_summed`), oldest first, as `preactivation` reads them,
    the one rule of a conv's taps in XLA's conv (`xla_conv1d`) and a call over forks'
    (`dew.nn.linear.entered_conv1d`): on a CPU each weight's gradient sums its products over every token
    whatever order the tokens lie in a row (in blocks, or in float64 under Dew's wide CPU arithmetic), where
    JAX's implicit broadcast summed them in each layout's own float32 order, a call over forks' past check
    1's bound from its documents' own rows over 32 forked rows (row 14324); an accelerator transposes the
    broadcast as JAX does. A CPU's spread is `precision.spread`'s products, as a bias's is, none of them
    repeated over an fsdp and tensor mesh."""
    return [broadcast_summed(taps[:, tap], (*leading, taps.shape[0]), (len(leading),))
            for tap in range(taps.shape[1])]


def conv_bias(bias: jax.Array, leading: tuple[int, ...]) -> jax.Array:
    """A conv's bias `[C]` added at every row and token of `leading` `[B, S]` through Dew's one broadcast
    (`precision.broadcast_summed`, as `spread_taps`' taps), its gradient the wide pre-activation cotangent's
    plain fp32 sum over them, as torch's and causal-conv1d's: the one rule of a conv's bias, XLA's conv's
    (`xla_conv1d`), a decode step's (`recurrence`) and Rime's composites' decompositions
    (`dew._rime.composites.recurrence`), Rime's backward summing it as it sums the taps'."""
    return broadcast_summed(bias, (*leading, bias.shape[0]), (len(leading),))


def _forward(x, taps, bias, valid, documents, parts, activation: bool, eps: float, dtype):
    """Each piece's output (`rime.depthwise_conv1d_fwd`)."""
    from dew._rime.composites import recurrence as rime_recurrence

    out = rime_recurrence.depthwise_conv1d_fwd(
        x, taps, bias=bias, valid=valid,
        documents=documents, pieces=conv_pieces_form(parts, dtype), has_silu=activation, norm_eps=eps)
    return (out,) if isinstance(out, jax.Array) else tuple(out)


def _backward(x, taps, bias, valid, documents, cotangents, parts, activation: bool, eps: float, dtype):
    """Every gradient (`rime.depthwise_conv1d_bwd`): the input's, the taps' and the bias's."""
    from dew._rime.composites import recurrence as rime_recurrence

    dx, dw, *rest = rime_recurrence.depthwise_conv1d_bwd(
        x, taps, [jnp.asarray(cotangent, dtype) for cotangent in cotangents],
        bias=bias, valid=valid, documents=documents,
        pieces=conv_pieces_form(parts, dtype), has_silu=activation, norm_eps=eps)
    # The taps' and bias's gradients, written in their own dtypes, formed before the input's cotangent leaves
    # (row 6027).
    summed = (dw, None if bias is None else rest[0])
    dx, (d_taps, d_bias) = with_gradients_formed(dx, summed)
    return dx, d_taps, d_bias


def conv(x, taps, bias, valid, documents, parts, *, activation: bool, eps: float, dtype):
    """`linear.causal_conv1d` on Rime's kernels: its taps `[C, 1, K]` as their module stores them, read as
    rows inside the rule (`tap_rows`) so its backward holds the stored taps; `valid` and `documents` `[B, T]`
    int32 or None."""

    def value(x, taps, bias, valid, documents):
        return _forward(x, tap_rows(taps), bias, valid, documents, parts, activation, eps, dtype)

    def forward(*operands):
        return value(*operands), ()

    def pulled(saved, operands, cotangents, live):
        # The kernels' cotangents of the live leaves (`live`, of the operands' leaves: the masks, integers,
        # never are), every one formed in one launch.
        del saved
        x, taps, bias, valid, documents = operands
        dx, d_rows, d_bias = _backward(x, tap_rows(taps), bias, valid, documents, cotangents, parts,
                                       activation, eps, dtype)
        formed = jax.tree.leaves((dx, d_rows.reshape(taps.shape), d_bias))
        return tuple(formed[index] for index in live)

    def portable(x, taps, bias, valid, documents):
        return xla_conv1d(x, taps, activation, bias, valid=valid, segments=documents, parts=parts,
                          dtype=dtype, eps=eps)

    convolved = bind(Statement("test_the_short_conv_holds_every_order", meaning=portable),
                     Realization(value, launch=True, forward=forward, pulled=pulled, primal=value))
    return convolved(x, taps, bias, valid, documents)


def with_whole_sequence(x, seq_operands: tuple, body):
    """Run `body(x, *seq_operands)` with Explicit axis-1 sequence splits made whole independently on every
    padded operand before padding/shifts, then restore `x`'s axis-1 placement on returned arrays."""
    from dew.mesh import explicit_placement, mesh_axes, spec_partitions, whole_along, with_partitions

    def _axis1_split(operand) -> tuple[bool, object]:
        if not isinstance(operand, jax.Array) or operand.ndim < 2:
            return False, None
        placed = explicit_placement(jax.typeof(operand))
        if placed is None:
            return False, None
        entry = spec_partitions(placed.spec, operand.ndim)[1]
        axes = tuple(a for a in mesh_axes(entry) if a in placed.mesh.explicit_axes)
        return bool(axes), entry

    x_split, seq_entry = _axis1_split(x)
    op_splits = tuple(_axis1_split(op)[0] for op in seq_operands)
    if not x_split and not any(op_splits):
        return body(x, *seq_operands)
    x_whole = whole_along(x, 1) if x_split else x
    seq_whole = tuple(
        whole_along(op, 1) if is_split else op
        for op, is_split in zip(seq_operands, op_splits, strict=True))
    out = body(x_whole, *seq_whole)
    if not x_split:
        return out

    def restore(leaf):
        if not isinstance(leaf, jax.Array) or leaf.ndim < 2:
            return leaf
        cur = explicit_placement(jax.typeof(leaf))
        if cur is None:
            return leaf
        entries = list(spec_partitions(cur.spec, leaf.ndim))
        entries[1] = seq_entry
        return jax.sharding.reshard(
            leaf, jax.sharding.NamedSharding(cur.mesh, with_partitions(cur.spec, tuple(entries))))

    return jax.tree.map(restore, out)


def xla_conv1d(x, kernel, activation: bool = True, bias=None, *, valid=None, segments=None,
               parts: Sequence[tuple[int, int | None]] | None = None, dtype=None,
               eps: float = L2NORM_EPS) -> jax.Array | tuple[jax.Array, ...]:
    """`causal_conv1d`'s arithmetic in XLA: a CPU's and a TPU's, and the oracle of the GPU's kernels, a
    normalised piece's heads at `eps`, its taps `kernel` `[D, 1, K]` as their module stores them."""
    def run(x_in, valid_in, segments_in):
        out_dtype = x_in.dtype if dtype is None else jnp.dtype(dtype)
        taps_width = kernel.shape[-1]
        length = x_in.shape[1]
        wide = jnp.promote_types(at_least_fp32(x_in.dtype), out_dtype)
        padded = jnp.pad(x_in, ((0, 0), (taps_width - 1, 0), (0, 0))).astype(wide)
        taps = tap_rows(kernel).astype(wide)

        def read(tap):
            """The tokens `taps_width - 1 - tap` before each, those of its own document."""
            window = padded[:, tap:tap + length]
            if segments_in is None:
                return window
            before = jnp.pad(segments_in, ((0, 0), (taps_width - 1, 0)))[:, tap:tap + length]
            return jnp.where((before == segments_in)[..., None], window, 0)

        spread_bias = None if bias is None else conv_bias(bias.astype(wide), x_in.shape[:2])
        windows = preactivation([read(tap) for tap in range(taps_width)],
                                spread_taps(taps, x_in.shape[:2]), spread_bias)
        if activation:
            windows = silu(windows)
        if valid_in is not None:
            windows = jnp.where(valid_in[:, :, None], windows, 0)
        return conv_pieces(windows, parts, out_dtype, eps)

    return with_whole_sequence(x, (valid, segments), run)


def conv_pieces(convolved, parts, dtype, eps: float = L2NORM_EPS):
    """`convolved` `[B, S, D]` as `causal_conv1d` returns it for `parts` (the whole, where None), in `dtype`:
    each piece split off in order and the `head`-wide groups of a normalised one l2-normalised at `eps`,
    rounded once to `dtype` (`l2_normed`, its tangent free of cancellation under a checkpointed scanned
    backward)."""
    if parts is None:
        return convolved.astype(dtype)
    pieces, first = [], 0
    for width, head in parts:
        piece = convolved[..., first:first + width]
        first += width
        if head is not None:
            piece = l2_normed(piece.reshape(*piece.shape[:-1], -1, head), dtype, eps).reshape(piece.shape)
        pieces.append(piece.astype(dtype))
    return tuple(pieces)
