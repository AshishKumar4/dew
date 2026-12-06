"""The short conv's kernels (dew.nn.kernels.short_conv) against `causal_conv1d`'s XLA arithmetic.

Host tests interpret the kernels at small shapes, where they hold the runs a program walks, the pieces
it writes and each gradient to `xla_conv1d`, with the float64 conv as the truth. The GPU
tier runs them on the GPU, with the training shapes' tests: there each output's and gradient's float64
distance is held to XLA's own by tests/reference_error.py's rule.
"""


import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from reference_error import assert_as_exact, assert_rounds_where_the_reference_does, with_gradients
from test_recurrence_chunk import ROUTES, on_route

from dew.nn.kernels import short_conv
from dew.nn.kernels.short_conv import xla_conv1d

pytestmark = pytest.mark.kernel


DELTA = ((128, 128), (128, 128), (128, None))
"""A delta rule's pieces at a warpgroup's widths (`templates.recurrence.conv.fits`): queries and keys of one
128-wide head each, l2-normalised, and values."""


SHARDED_SEEDS = 8
"""The per-shard contract's declared draws (check 1, `sharded.assert_runs_per_shard`), sized by
`seeds_for`: the fewest for which one device compared with itself resolves the factor."""


"""A delta rule's queries, keys and values on two 16-wide heads: the keys and queries normalised."""


def training_draw(length: int, parts, dtype, seed: int):
    """A training shape's draw of two rows by seed: the projection, the taps and the pieces' cotangents
    (`operands`, `cotangents`), on the host, so the gate widens them there for the truth (`row_truth`) and
    the arms take them to the device each call. Two rows: a row's tokens are the distances' terms, and the
    0.8b's eight held 28 GiB of an H100 at the float64 truth."""
    with jax.default_device(jax.devices("cpu")[0]):
        x, weights, _, _ = operands(2, length, parts, dtype=dtype, seed=[1724, seed])
        return jax.device_get((x, weights, cotangents(x, parts, dtype, seed=[1725, seed])))


def operands(batch, length, parts, *, taps=4, dtype=jnp.bfloat16, bias=False, valid=False, seed=0):
    rng = np.random.default_rng(seed)
    channels = sum(width for width, _ in parts)
    x = jnp.asarray(rng.normal(size=(batch, length, channels)), dtype)
    weights = jnp.asarray(rng.normal(size=(channels, taps)) * 0.5, jnp.float32)
    shift = jnp.asarray(rng.normal(size=(channels,)) * 0.1, jnp.float32) if bias else None
    # Right-padded rows: the second keeps half its tokens.
    kept = jnp.asarray(np.arange(length)[None, :] < np.array([length, length // 2] * batch)[:batch, None])
    return x, weights, shift, kept if valid else None


def documents(batch, length, seed=2):
    """Packed rows `[batch, length]`: documents numbered from 1 of 1 to a few tens of tokens, so some
    are shorter than a conv's window and others cross a forward tile and a backward run."""
    rng = np.random.default_rng(seed)
    starts = rng.random((batch, length)) < rng.choice([0.03, 0.3], size=(batch, length))
    starts[:, 0] = True
    return jnp.asarray(np.cumsum(starts, axis=1), jnp.int32)


def cotangents(x, parts, dtype, seed=1):
    rng = np.random.default_rng(seed)
    return tuple(jnp.asarray(rng.normal(size=(*x.shape[:2], width)), dtype) for width, _ in parts)


def run(conv, x, weights, shift, valid, parts, dtype, grads, activation=True, segments=None):
    """`conv`'s pieces and its gradients for `x`, the taps and the bias under `grads`."""
    def pieces(x, weights, shift):
        return conv(x, weights, activation, shift, valid=valid, segments=segments, parts=parts, dtype=dtype)

    # Each piece pulls back its cotangent cast through float32 to the piece's dtype, as a float32 sum of
    # their products pulls it back, through the gate (`reference_error.with_gradients`).
    shapes = jax.eval_shape(pieces, x, weights, shift)
    cotangents = tuple(grad.astype(jnp.float32).astype(shape.dtype)
                       for grad, shape in zip(grads, shapes, strict=True))
    out, *found = with_gradients(pieces)(x, weights, shift, cotangents)
    return out, tuple(found)


FP32_SEEDS = 8
"""The fp32 conv's check-1 seeds, the gate's fewest."""


def kernel_conv(x, weights, activation, shift, *, valid, segments, parts, dtype):
    from generation_support import interprets

    return short_conv.conv(x, weights, shift, None if valid is None else valid.astype(jnp.int8), segments,
                           parts, activation=activation, eps=1e-6, dtype=jnp.dtype(dtype),
                           interpret=interprets())


TANGENT_SEEDS = 8
"""The declared draws of the conv's forward-mode tangent on the kernels against XLA's (check 1), sized by
`seeds_for`: the fewest for which XLA's tangent compared with itself resolves the factor."""


def truth(x, weights, shift, valid, parts, grads, activation=True, segments=None):
    """The float64 conv and its gradients, the same cotangents widened."""
    with jax.enable_x64(new_val=True):
        wide = jax.tree.map(lambda a: None if a is None else jnp.asarray(a, jnp.float64), (x, weights, shift))
        return run(xla_conv1d, *wide, valid, parts, jnp.float64,
                   tuple(jnp.asarray(grad, jnp.float64) for grad in grads), activation, segments)


def row_truth(x, weights, parts, grads, segments):
    """`truth`'s pieces and gradients of `x` and the taps, on the host's CPU, a row at a time: each row's
    pieces and input gradient its own, the taps' gradient the rows' summed in float64. On a GPU, a 9B's
    float64 rows beside its arms filled a tier process's share (4.09 GiB, its pad 192 MiB short; run
    JS-8497-alone-cb07e38b5-sm90; row 6755's theme)."""
    cpu = jax.devices("cpu")[0]
    with jax.default_device(cpu):
        weights = jax.device_put(weights, cpu)
        rows = [jax.device_get(truth(jax.device_put(x[i:i + 1], cpu), weights, None, None, parts,
                                     jax.device_put(tuple(grad[i:i + 1] for grad in grads), cpu),
                                     segments=None if segments is None else jax.device_put(
                                         segments[i:i + 1], cpu)))
                for i in range(x.shape[0])]
    pieces = tuple(np.concatenate([row[0][k] for row in rows]) for k in range(len(rows[0][0])))
    dx = np.concatenate([row[1][0] for row in rows])
    dtaps = functools.reduce(np.add, (np.asarray(row[1][1], np.float64) for row in rows))
    return pieces, (dx, dtaps, *rows[0][1][2:])


@pytest.mark.parametrize("dtype, out", [(jnp.bfloat16, jnp.bfloat16), (jnp.bfloat16, jnp.float32),
                                         (jnp.float32, jnp.float32)])
@pytest.mark.parametrize("shape, parts, taps, bias, valid, packed", [
    ((2, 37), DELTA, 4, False, False, False),
    ((2, 37), DELTA, 4, False, True, False),
    ((2, 37), DELTA, 4, False, False, True),
    ((1, 700), ((128, None),), 4, True, False, False),
    ((1, 700), ((128, None),), 4, True, False, True),
    ((2, 19), ((128, 128), (128, 128), (256, None)), 3, True, True, False),
    ((2, 19), ((128, 128), (128, 128), (256, None)), 3, True, True, True),
    # A plain piece between normalised ones: the recompute reads the normalised ones where they lie.
    ((2, 19), ((128, 128), (256, None), (128, 128)), 3, True, True, False),
    ((2, 9), ((128, None),), 2, True, False, False),
])
@pytest.mark.parametrize("route", ROUTES)
def test_the_kernels_compute_causal_conv1d(dtype, out, shape, parts, taps, bias, valid, packed, route):
    """Each piece and the gradients of the projection, the taps and the bias, as XLA computes them, at
    lengths that leave runs and a tile partly past the end, and over packed documents that start inside a
    window: bf16 pieces and the projection's bf16 gradient rounded where XLA rounds them, and every fp32 leaf
    (a call's of fp32 pieces, and the taps' and bias's gradients, fp32 sums over every token whatever the
    pieces' dtype) on par with XLA's from float64 over seeded draws (check 1), on each route's bundle
    (`on_route`)."""
    with on_route(route):
        computes_causal_conv1d(dtype, out, shape, parts, taps, bias, valid, packed)


def computes_causal_conv1d(dtype, out, shape, parts, taps, bias, valid, packed):
    """`test_the_kernels_compute_causal_conv1d`'s checks on the route in force."""
    segments = documents(*shape) if packed else None
    _, _, _, kept = operands(*shape, parts, taps=taps, dtype=dtype, bias=bias, valid=valid)

    def drawn(seed):
        x, weights, shift, _ = operands(*shape, parts, taps=taps, dtype=dtype, bias=bias, valid=valid,
                                        seed=seed)
        return x, weights, shift, cotangents(x, parts, out, seed=seed + 1)

    # The leaves check 1 holds: every one of an fp32 call, the taps' and bias's gradients of a bf16 one.
    wide = jnp.dtype(out) == jnp.float32

    def held(found):
        pieces, grads = found
        return (pieces, grads) if wide else grads[1:]

    def conv(fn):
        return lambda x, weights, shift, grads: held(run(fn, x, weights, shift, kept, parts, out, grads,
                                                         segments=segments))

    def exact(x, weights, shift, grads):
        return held(truth(x, weights, shift, kept, parts, grads, segments=segments))

    assert_as_exact(jax.jit(conv(kernel_conv)), jax.jit(conv(xla_conv1d)), drawn,
                    f"the conv to {jnp.dtype(out).name} {jnp.dtype(dtype).name} {shape} {parts}",
                    seeds=FP32_SEEDS, truth_fn=exact)
    if wide:
        return
    x, weights, shift, grads = drawn(0)
    got, got_grads = run(kernel_conv, x, weights, shift, kept, parts, out, grads, segments=segments)
    want, want_grads = run(xla_conv1d, x, weights, shift, kept, parts, out, grads, segments=segments)
    exact_pieces, exact_grads = truth(x, weights, shift, kept, parts, grads, segments=segments)
    for number, (piece, reference, value) in enumerate(zip(got, want, exact_pieces, strict=True)):
        assert piece.dtype == jnp.dtype(out)
        assert_rounds_where_the_reference_does(piece, reference, value, f"piece {number}")
    assert_rounds_where_the_reference_does(got_grads[0], want_grads[0], exact_grads[0], "dx")


@pytest.mark.parametrize("dtype, out", [(jnp.bfloat16, jnp.bfloat16), (jnp.float32, jnp.float32)])
def test_xlas_grouped_conv_is_as_exact_as_the_portable_conv(dtype, out):
    """XLA's grouped conv (`short_conv.native_conv1d`, row 15445) as a layer reaches it
    (`linear.causal_conv1d` with the choice 'native'): a delta rule's pieces with a bias and masked slots,
    their gradients as the pieces pull them back, on par with the portable conv's (`xla_conv1d`) from
    float64 (check 1), and a packed call handed to the portable conv, which stops each document at its
    start."""
    from dew.nn import linear
    from dew.nn.kernels import generation

    def native(x, weights, activation, shift, *, valid, segments, parts, dtype):
        with generation.chosen(short_conv="native"):
            return linear.causal_conv1d(x, weights, activation, shift, valid=valid, segments=segments,
                                        parts=parts, dtype=dtype)

    def drawn(seed):
        x, weights, shift, _ = operands(2, 37, DELTA, dtype=dtype, bias=True, valid=True,
                                        seed=[15445, seed])
        return x, weights, shift, cotangents(x, DELTA, out, seed=[15446, seed])

    _, _, _, kept = operands(2, 37, DELTA, dtype=dtype, bias=True, valid=True)

    def arm(conv):
        return lambda x, weights, shift, grads: run(conv, x, weights, shift, kept, DELTA, out, grads)

    assert_as_exact(jax.jit(arm(native)), jax.jit(arm(xla_conv1d)), drawn,
                    f"XLA's grouped conv to {jnp.dtype(out).name} {jnp.dtype(dtype).name}", seeds=FP32_SEEDS,
                    truth_fn=lambda x, weights, shift, grads: truth(x, weights, shift, kept, DELTA, grads))
    x, weights, shift, grads = drawn(0)
    segments = documents(2, 37)
    packed = run(native, x, weights, shift, kept, DELTA, out, grads, segments=segments)
    portable = run(xla_conv1d, x, weights, shift, kept, DELTA, out, grads, segments=segments)
    for mine, theirs in zip(jax.tree.leaves(packed), jax.tree.leaves(portable), strict=True):
        np.testing.assert_array_equal(np.asarray(mine), np.asarray(theirs))


def test_the_backward_walks_a_b300_rows_spans_within_a_tenth_of_its_waves_least():
    """The short conv backward's spans (`conv.span`) for a row of Qwen3.5-9B's 12,288 tokens and its 8,192
    bf16 channels on a B300 (sm103: 148 multiprocessors, each holding two of its warpgroups at a thread's
    most registers, a 296-program wave): its waves, each walking a span, within a tenth of the least any
    split of the row's walk takes over that wave (its programs' tokens over the wave's). Its spans the fewest
    programs that filled a wave once, rounded up, ten spans of 32 programs took two waves of a span each,
    nearly twice the least (row 15422: 0.89 TB/s against the forward's 2.9)."""
    from dew.nn.kernels.targets import TARGETS
    from dew.nn.kernels.templates.recurrence import conv

    target = TARGETS["sm103"]
    wave = 2 * target.multiprocessors
    programs = 8192 // conv.lanes(((8192, None),), jnp.bfloat16)
    tokens = conv.span(12288, 1, programs, target)
    walked = -(-(-(-12288 // tokens) * programs) // wave) * tokens
    assert walked <= 1.1 * 12288 * programs / wave, (tokens, walked)


FORKED_GRADIENT_SEEDS = {"permuted": 32, "one token each": 32, "tree": 32}
"""Check 1's declared seeds for LFM2's gated short convolution's gradients over forks by layout
(`forks_support`), sized by `seeds_for` on armada."""
