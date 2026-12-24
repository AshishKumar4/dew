"""The short causal conv of the recurrent mixers on the recurrence template's Mosaic GPU kernels.

`linear.causal_conv1d` is the depthwise causal conv over a `[B, T, C]` projection with `[C, K]` taps
(K a few tokens), its bias and silu, which the gated delta net, Kimi's delta attention and Mamba run
before their scans; the delta rules then l2-normalise each query and key head. As XLA computes it, the
backward reads and writes the `[B, T, C]` activation once for each of the norm's, silu's and the conv's
transposes, several of them in fp32. Here a piece's forward reads the projection once and writes its output
once, and its backward reads the projection and its cotangent once and writes its input's gradient once,
everything between in fp32 registers (`templates.recurrence.conv`: a thread a channel walking its tokens,
the backward carrying the K-1 later tokens' pre-activation gradients, as causal-conv1d's channel-last backward
does, Dao-AILab/causal-conv1d csrc/causal_conv1d_bwd.cu). Neither saves anything but the projection.

The conv selector (`CONV`) runs them where their requirements hold and XLA's conv elsewhere, reported as
the call's route ('short_conv'). The arithmetic is `causal_conv1d`'s in fp32, each output rounded once to its
dtype: the conv's products summed tap by tap from the oldest (`preactivation`), the sigmoid's quotient and
the norm's root and inverse each rounded once. Every output and gradient is within the float64 gate of XLA's
conv (tests/test_short_conv.py).
"""

import dataclasses
from collections.abc import Sequence

import jax
import jax.numpy as jnp
import numpy as np

from dew._rime import composites as _rime_composites, rows_dispatch as _rime_rows
from dew.nn.activations import silu
from dew.nn.derivatives import Realization, Statement, bind, with_gradients_formed
from dew.nn.precision import at_least_fp32, broadcast_summed, l2_normed

from . import generation
from .generation import INHERENT, Choice
from .selection import Kernel, Op, Requirement

DTYPES = (jnp.dtype(jnp.float32), jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float16))


@dataclasses.dataclass(frozen=True)
class ConvCase:
    """A conv as the conv selector reads it (`CONV`): whether the kernels run here (`placed`), whether no
    mesh axis splits its operand (`whole`), the operand's `shape`
    and `dtype`, the dtype it is written in (`out`), its `taps` and its pieces (`parts`, `(width, head)`
    each), whether it reads packed documents (`packed`, whose scalars the backward walk's registers hold)."""

    placed: bool
    whole: bool
    shape: tuple[int, ...]
    dtype: np.dtype
    out: np.dtype
    taps: int
    parts: tuple[tuple[int, int | None], ...]
    packed: bool
    rime_fits: bool = False


SUPPORTS: tuple[Requirement[ConvCase], ...] = (
    Requirement('capability', lambda case: case.placed,
                "the kernels need a GPU a Mosaic GPU bundle claims (`mainloop.family_of`)", row=INHERENT),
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
    Requirement('blocks', lambda case: _laid(case, None),
                lambda case: f"pieces {case.parts}: each whole warpgroups of channels at a vector a thread, "
                             "a normalised piece's head summed in a power-of-two group of a warp's threads "
                             "at most or across the warpgroup at a channel a thread", row=INHERENT),
    Requirement('taps', lambda case: case.taps >= 2 and _laid(case, case.taps),
                lambda case: f"{case.taps} taps; the kernels take two or more, a backward walk carrying a "
                             "token's window, its later tokens' gradients and the taps' sums in a thread's "
                             "registers at some program layout", row=INHERENT),
)
"""What the kernels need of a conv: a GPU they compile for, reverse mode, an operand no mesh axis splits,
and the shapes, dtypes and taps they take."""

def _laid(case: ConvCase, taps: int | None) -> bool:
    """Whether a program layout takes the conv's pieces (`templates.recurrence.conv.takes`), its backward
    walking `taps` a token a turn within a thread's registers on the device its launches issue for, where
    given: each tap a register its walk carries a channel, with the token's window and its later tokens'
    gradients, so a narrower vector a thread holds a longer conv. Pieces no layout takes are the 'blocks'
    requirement's refusal, read past a forced one's."""
    from .templates.recurrence import conv

    laid = conv.takes(case.parts, case.dtype, packed=case.packed)
    if taps is None or not laid:
        return laid if taps is None else True
    return conv.takes(case.parts, case.dtype, taps, packed=case.packed)


def _rime_conv_plan(case: ConvCase, sm: str) -> bool:
    if not case.rime_fits or case.dtype != case.out:
        return False
    tag = _rime_rows.io_dtype_tag(case.dtype)
    if tag is None or len(case.shape) != 3:
        return False
    batch, seq_len, channels = case.shape
    return _rime_rows.conv1d_planned(sm, batch, seq_len, channels, case.taps, tag)


RIME_CONV = _rime_rows.rime_kernel(
    SUPPORTS, _rime_conv_plan,
    "rime.depthwise_conv1d requires unmasked, unnormalized matching-dtype convs admitted natively",
    skip=("capability", "blocks", "taps"))

CONV: Op[ConvCase] = Op(
    Choice.SHORT_CONV,
    (RIME_CONV, Kernel('mosaic_gpu', SUPPORTS), Kernel('xla', (), generic=True, portable=True)),
    lambda case: ('rime' if _rime_rows.rime_planned(case, _rime_conv_plan)
                  else 'mosaic_gpu') if generation.backend() == 'gpu' else 'xla')
"""The conv selector: `rime` or `mosaic_gpu` on a GPU where its requirements hold, else XLA's conv."""


def preactivation(window, taps, bias):
    """The conv's sum, tap by tap from the oldest token, then the bias: `window` and `taps` each tap's
    inputs `[..., C]` and weights `[C]` (a kernel's a thread's channels of each), oldest first, in the sum's
    dtype (fp32 in the kernels; the portable conv's and the decode reference's at least fp32): the one order
    and the one statement of it every conv path adds in, the template's conv and decode step included."""
    total = window[0] * taps[0]
    for inputs, tap in zip(window[1:], taps[1:], strict=True):
        total = total + inputs * tap
    return total if bias is None else total + bias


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
    (`xla_conv1d`), a decode step's (`recurrence`) and the kernels' forward (`templates.recurrence.conv`),
    whose backward sums it as it sums the taps' (`conv._backward_walk`)."""
    return broadcast_summed(bias, (*leading, bias.shape[0]), (len(leading),))


def _launched(interpret: bool):
    """The family the kernels issue by, whether they interpret (`mainloop.issued`), and whether they compile
    with `approx_math`: under the run's fast forms (`generation.numerics`), as causal_conv1d builds with
    `--use_fast_math`, their sigmoid the hardware's approximate forms (`conv._activated`); an interpreted
    launch compiles nothing."""
    from .templates.recurrence import mainloop

    family, interpreted = mainloop.issued(jnp.float32)
    interpret = interpret or interpreted
    return {"family": family, "interpret": interpret,
            "approx_math": not interpret and generation.numerics().forms == "fast"}


def _rime_conv_eligible(x, valid, documents, parts, dtype) -> bool:
    """Whether `short_conv` maps directly onto `rime.depthwise_conv1d_{fwd,bwd}`."""
    return (valid is None and documents is None and all(head is None for _, head in parts)
            and x.dtype in DTYPES and jnp.dtype(dtype) == x.dtype)


def _forward(x, taps, bias, valid, documents, parts, activation: bool, eps: float, dtype, interpret: bool,
             kernel: str = 'mosaic_gpu'):
    """Each piece's output, via `rime.depthwise_conv1d_fwd` (`kernel='rime'`) else Mosaic GPU."""
    if kernel == 'rime' and _rime_conv_eligible(x, valid, documents, parts, dtype):
        y = _rime_composites.depthwise_conv1d_fwd(
            x, taps.astype(jnp.float32),
            bias=None if bias is None else bias.astype(jnp.float32),
            has_silu=activation, accurate=generation.numerics().forms == "accurate")
        assert isinstance(y, jax.Array)
        if len(parts) == 1:
            return (y,)
        pieces, offset = [], 0
        for width, _ in parts:
            pieces.append(y[..., offset:offset + width])
            offset += width
        return tuple(pieces)
    from .templates.recurrence import conv

    return conv.forward(x, taps, bias, valid, documents, parts=tuple(parts), activation=activation, eps=eps,
                        dtype=dtype, **_launched(interpret))


def _backward(x, taps, bias, valid, documents, cotangents, parts, activation: bool, eps: float,
              interpret: bool, dtype=None, kernel: str = 'mosaic_gpu'):
    """Every piece's gradients, via `rime.depthwise_conv1d_bwd` (`kernel='rime'`) else Mosaic GPU."""
    out_dtype = x.dtype if dtype is None else dtype
    if kernel == 'rime' and _rime_conv_eligible(x, valid, documents, parts, out_dtype):
        dy = cotangents[0] if len(cotangents) == 1 else jnp.concatenate(cotangents, axis=-1)
        dx, dw, *rest = _rime_composites.depthwise_conv1d_bwd(
            x, taps.astype(jnp.float32), dy.astype(x.dtype),
            bias=None if bias is None else bias.astype(jnp.float32),
            has_silu=activation, accurate=generation.numerics().forms == "accurate")
        dx_out, (d_taps, d_bias) = with_gradients_formed(
            dx.astype(x.dtype), (dw.astype(taps.dtype), None if bias is None else rest[0].astype(bias.dtype)))
        return dx_out, d_taps, d_bias
    from .templates.recurrence import conv

    dx, dw, db = conv.backward(x, taps, bias, valid, documents, tuple(cotangents), parts=tuple(parts),
                               activation=activation, eps=eps, **_launched(interpret))
    # The taps' and bias's gradients formed in their dtypes before the input's cotangent leaves (row 6027).
    dx, (d_taps, d_bias) = with_gradients_formed(
        dx, (dw.T.astype(taps.dtype), None if bias is None else db.astype(bias.dtype)))
    return dx, d_taps, d_bias


def conv(x, taps, bias, valid, documents, parts, *, activation: bool, eps: float, dtype, interpret: bool,
         kernel: str = 'mosaic_gpu'):
    """`linear.causal_conv1d` on `kernel` (`'rime'` or `'mosaic_gpu'`)."""

    def value(x, taps, bias, valid, documents):
        return _forward(x, taps, bias, valid, documents, parts, activation, eps, dtype, interpret, kernel)

    def forward(*operands):
        return value(*operands), ()

    def pulled(saved, operands, cotangents, live):
        # The kernels' cotangents of the live leaves (`live`, of the operands' leaves: the masks, integers,
        # never are), every one formed in one launch.
        del saved
        x, taps, bias, valid, documents = operands
        formed = jax.tree.leaves(
            _backward(x, taps, bias, valid, documents, cotangents, parts, activation, eps, interpret,
                      dtype, kernel))
        return tuple(formed[index] for index in live)

    def portable(x, taps, bias, valid, documents):
        return xla_conv1d(x, taps, activation, bias, valid=valid, segments=documents, parts=parts,
                          dtype=dtype)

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
               parts: Sequence[tuple[int, int | None]] | None = None,
               dtype=None) -> jax.Array | tuple[jax.Array, ...]:
    """`causal_conv1d`'s arithmetic in XLA: a CPU's and a TPU's, and the oracle of the GPU's kernels."""
    def run(x_in, valid_in, segments_in):
        out_dtype = x_in.dtype if dtype is None else jnp.dtype(dtype)
        _, taps_width = kernel.shape
        length = x_in.shape[1]
        wide = jnp.promote_types(at_least_fp32(x_in.dtype), out_dtype)
        padded = jnp.pad(x_in, ((0, 0), (taps_width - 1, 0), (0, 0))).astype(wide)
        taps = kernel.astype(wide)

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
        return conv_pieces(windows, parts, out_dtype)

    return with_whole_sequence(x, (valid, segments), run)


def conv_pieces(convolved, parts, dtype):
    """`convolved` `[B, S, D]` as `causal_conv1d` returns it for `parts` (the whole, where None), in `dtype`:
    each piece split off in order and the `head`-wide groups of a normalised one l2-normalised, rounded once
    to `dtype` (`l2_normed`, its tangent free of cancellation under a checkpointed scanned backward)."""
    if parts is None:
        return convolved.astype(dtype)
    pieces, first = [], 0
    for width, head in parts:
        piece = convolved[..., first:first + width]
        first += width
        if head is not None:
            piece = l2_normed(piece.reshape(*piece.shape[:-1], -1, head), dtype).reshape(piece.shape)
        pieces.append(piece.astype(dtype))
    return tuple(pieces)
