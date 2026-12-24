"""The short conv's Rime route (dew.nn.kernels.short_conv) against `causal_conv1d`'s XLA arithmetic, and the
channel walks (`templates.recurrence.walks`: the diagonal scan's, RWKV4's).

Host tests run the route's composites at small shapes, where they lower to their decompositions (the
meaning Rime's kernels are held to in Rime's own gates), and hold the pieces they write and each gradient to
`xla_conv1d`, with the float64 conv as the truth. The GPU tier runs Rime's kernels, with the training
shapes' tests: there each output's and gradient's float64 distance is held to XLA's own by
tests/reference_error.py's rule.
"""


import contextlib
import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from arm_arithmetic import products_held
from forks_support import LAYOUTS, assert_forks_as_own_rows
from generation_support import RIME_LAUNCHES, interprets
from reference_error import assert_as_exact, assert_rounds_where_the_reference_does, with_gradients

from dew.nn.kernels import generation, short_conv
from dew.nn.kernels.short_conv import xla_conv1d

pytestmark = pytest.mark.kernel


DELTA = ((128, 128), (128, 128), (128, None))
"""A delta rule's pieces: queries and keys of one 128-wide head each, l2-normalised, and values."""


SHARDED_SEEDS = 8
"""The per-shard contract's declared draws (check 1, `sharded.assert_runs_per_shard`), sized by
`seeds_for`: the fewest for which one device compared with itself resolves the factor."""


def training_draw(length: int, parts, dtype, seed: int):
    """A training shape's draw of two rows by seed: the projection, the taps and the pieces' cotangents, on
    the host, so the gate widens them there for the truth (`row_truth`) and the arms take them to the device
    each call. Two rows: a row's tokens are the distances' terms, and the float64 truth of more rows outgrew
    a GPU's memory. Drawn by JAX's generator, which `jax.eval_shape` traces without drawing: a GPU
    tier's dry prepare learns each staged draw's shapes so (`arm_store._first_draws`), where NumPy's drew
    every seed's model-width rows in full, the short conv matrix's prepare spent on them."""
    channels = sum(width for width, _ in parts)
    with jax.default_device(jax.devices("cpu")[0]):
        x_key, taps_key, *piece_keys = jax.random.split(jax.random.fold_in(jax.random.key(1724), seed),
                                                        2 + len(parts))
        x = jax.random.normal(x_key, (2, length, channels), jnp.float32).astype(dtype)
        weights = jax.random.normal(taps_key, (channels, 4), jnp.float32) * 0.5
        grads = tuple(jax.random.normal(key, (2, length, width), jnp.float32).astype(dtype)
                      for key, (width, _) in zip(piece_keys, parts, strict=True))
        return x, weights, grads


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
    return short_conv.conv(x, weights, shift, None if valid is None else valid.astype(jnp.int32), segments,
                           parts, activation=activation, eps=1e-6, dtype=jnp.dtype(dtype))


def truth(x, weights, shift, valid, parts, grads, activation=True, segments=None):
    """The float64 conv and its gradients, the same cotangents widened."""
    with jax.enable_x64(new_val=True):
        wide = jax.tree.map(lambda a: None if a is None else jnp.asarray(a, jnp.float64), (x, weights, shift))
        return run(xla_conv1d, *wide, valid, parts, jnp.float64,
                   tuple(jnp.asarray(grad, jnp.float64) for grad in grads), activation, segments)


def row_truth(x, weights, parts, grads, segments):
    """`truth`'s pieces and gradients of `x` and the taps, on the host's CPU, a row at a time: each row's
    pieces and input gradient its own, the taps' gradient the rows' summed in float64. On a GPU, a 9B's
    float64 rows beside its arms filled a tier process's share (row 6755's theme)."""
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


CONV_SHAPES = [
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
    # Normalised heads of 64 channels, each summed by a warp's threads at two channels a thread.
    ((2, 19), ((256, 64), (256, 64), (256, None)), 3, True, True, False),
    # Qwen4's per-layer embedding's dilated conv, ten taps, over documents shorter than its window.
    ((2, 37), ((256, None),), 10, False, False, True),
]
PACKED_SHAPES = CONV_SHAPES[4], CONV_SHAPES[6]
"""Packed documents over one long piece, and over three, two of them normalised."""
CONV_CELLS = [(*dtypes, *shape, True) for dtypes, shapes in (
    ((jnp.bfloat16, jnp.bfloat16), CONV_SHAPES), ((jnp.float32, jnp.float32), CONV_SHAPES),
    ((jnp.bfloat16, jnp.float32), PACKED_SHAPES)) for shape in shapes] + [
    (dtype, dtype, shape, ((128, None),), taps, True, False, False, False)
    for dtype in (jnp.bfloat16, jnp.float32) for shape, taps in (((2, 9), 2), ((1, 700), 4))]
"""Every shape at each input dtype; a bf16 input's pieces rounded to fp32 over packed documents; and a biased
conv without an activation (`GatedShortConv(use_bias=True)`'s), whose bias gradient sums the output gradients
themselves, over a short row's few tokens and a long one's."""


@pytest.mark.parametrize("dtype, out, shape, parts, taps, bias, valid, packed, activation", CONV_CELLS)
def test_the_kernels_compute_causal_conv1d(dtype, out, shape, parts, taps, bias, valid, packed, activation):
    """Each piece and the gradients of the projection, the taps and the bias, as XLA computes them, over
    normalised and plain pieces, a valid mask and packed documents that start inside a window: bf16 pieces
    and the projection's bf16 gradient rounded where XLA rounds them, and every fp32 leaf (a call's of fp32
    pieces, and the taps' and bias's gradients, fp32 sums over every token whatever the pieces' dtype) on par
    with XLA's from float64 over seeded draws (check 1)."""
    computes_causal_conv1d(dtype, out, shape, parts, taps, bias, valid, packed, activation=activation)


NARROW = ((24, None),)
"""A plain conv's one piece of 24 channels, no head normalised and no documents: Rime's depthwise conv's whole
case, a width no template's warpgroup tile divides."""


@RIME_LAUNCHES
@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float32])
def test_a_narrow_conv_named_on_rime_launches_both_ways_and_computes_causal_conv1d(dtype):
    """The public conv (`linear.causal_conv1d`) of `NARROW`'s 24 channels with Rime's launch named, on an
    H100 off a GPU: its trace takes Rime's route, its step lowers to Rime's forward and backward launches
    (`rime.depthwise_conv1d_fwd`, `_bwd`), and its pieces and the gradients of the projection, the taps and
    the bias are `test_the_kernels_compute_causal_conv1d`'s on par with XLA's conv (check 1, the float64 conv
    the truth, under drawn cotangents) and rounded where XLA rounds them (row 19671)."""
    from dew.nn.kernels.lowered import kernel_calls
    from dew.nn.linear import causal_conv1d

    def public(x, weights, activation, shift, *, valid, segments, parts, dtype):
        assumed = generation.assumed("sm90") if interprets() else contextlib.nullcontext()
        with assumed, generation.chosen(short_conv="rime"):
            return causal_conv1d(x, weights, activation, shift, valid=valid, segments=segments, parts=parts,
                                 dtype=dtype)

    x, weights, shift, _ = operands(2, 16, NARROW, dtype=dtype, bias=True)
    grads = cotangents(x, NARROW, dtype)

    def step(x, weights, shift, grads):
        return run(public, x, weights, shift, None, NARROW, dtype, grads)

    with generation.routes() as found:
        jax.eval_shape(step, x, weights, shift, grads)
    assert {route.kernel for route in found if route.choice == short_conv.CONV.choice} == {"rime"}, found
    launched = {call.name for call in kernel_calls(jax.jit(step).lower(x, weights, shift, grads))
                if call.kind == "rime"}
    assert {"depthwise_conv1d_fwd", "depthwise_conv1d_bwd"} <= launched, launched
    computes_causal_conv1d(dtype, dtype, (2, 16), NARROW, 4, bias=True, valid=False, packed=False,
                           kernel=public)


def computes_causal_conv1d(dtype, out, shape, parts, taps, bias, valid, packed, *, activation=True,
                           segments=None, kernel=kernel_conv):
    """`test_the_kernels_compute_causal_conv1d`'s checks, under `activation`, a packed call's documents
    `segments` (`documents`' where None), of the conv `kernel` (the kernels' own call where not given)
    against XLA's."""
    segments = (documents(*shape) if segments is None else segments) if packed else None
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
                                                         activation, segments))

    def exact(x, weights, shift, grads):
        return held(truth(x, weights, shift, kept, parts, grads, activation, segments))

    assert_as_exact(jax.jit(conv(kernel)), jax.jit(conv(xla_conv1d)), drawn,
                    f"the conv to {jnp.dtype(out).name} {jnp.dtype(dtype).name} {shape} {parts}",
                    seeds=FP32_SEEDS, truth_fn=exact)
    if wide:
        return
    # Each arm and the truth one program (`jax.jit`): run op by op, a draw's pieces and gradients compiled
    # every primitive of each apart, most of a 16-bit case's compiles. Each float product behind a barrier
    # (`products_held`), as op-by-op dispatch rounded it, so no fusion sums a tap's product unrounded into its
    # total (an FMA) where the rounding check reads the reference's bits.
    x, weights, shift, grads = drawn(0)

    def ran(conv):
        return jax.jit(products_held(lambda *drawn: run(conv, *drawn[:3], kept, parts, out, drawn[3],
                                                        activation, segments)))

    got, got_grads = ran(kernel)(x, weights, shift, grads)
    want, want_grads = ran(xla_conv1d)(x, weights, shift, grads)
    with jax.enable_x64(new_val=True):
        exact_pieces, exact_grads = jax.jit(products_held(lambda *drawn: truth(
            *drawn[:3], kept, parts, drawn[3], activation, segments)))(x, weights, shift, grads)
    for number, (piece, reference, value) in enumerate(zip(got, want, exact_pieces, strict=True)):
        assert piece.dtype == jnp.dtype(out)
        assert_rounds_where_the_reference_does(piece, reference, value, f"piece {number}")
    assert_rounds_where_the_reference_does(got_grads[0], want_grads[0], exact_grads[0], "dx")


def test_rwkv4s_channel_walk_spans_are_as_long_as_their_checkpoints_fit():
    """RWKV4's channel walk over a row of 8,192 tokens and 4,096 channels on an H100 walks the spans its
    waves finish soonest at among those whose checkpoints its backward keeps a turn fit each resident
    program's share of a multiprocessor's shared memory (`walks.walk`), past the 128 tokens that once capped
    them; its training step, its template named and compiled for an H100 (compile-only), holds that memory
    and spills nothing (`mosaic_failures`)."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_mosaic_kernels, mosaic_failures

    from dew.nn.kernels.rwkv4 import wkv4
    from dew.nn.kernels.templates import bundles
    from dew.nn.kernels.templates.recurrence import wkv4 as wkv4_walk

    rows, length, channels = 1, 8192, 4096
    bf16, f32, S = jnp.bfloat16, jnp.float32, jax.ShapeDtypeStruct
    with generation.assumed("sm90"):
        shape = wkv4_walk.walk(rows, length, channels, bundles.of("sm90", f32), interpret=False)
    assert shape.span > 128, shape

    def call():
        tokens = S((rows, length, channels), bf16)
        operands = (S((channels,), f32), S((channels,), f32), tokens, tokens)

        def trained(*given):
            with generation.chosen(wkv4="mosaic_gpu"):
                out, pull = jax.vjp(lambda *given: wkv4(*given)[0], *given)
                return pull(out)

        return trained, operands

    found = compile_mosaic_kernels([KernelCase(f"rwkv4's walk over {length} tokens", call)], "sm90")
    assert not mosaic_failures(found), mosaic_failures(found)


FORKED_GRADIENT_SEEDS = {"permuted": 16, "one token each": 32, "tree": 32}
"""Check 1's declared seeds for LFM2's gated short convolution's gradients over forks by layout
(`forks_support`) over `FORKED_ROWS` rows, sized by `seeds_for` on armada."""
FORKED_ROWS = 32
"""The rows its forked witness lays each layout out in: over 32, JAX's implicit broadcast of the taps summed
their gradient in each layout's own float32 order, past the gate's bound from its documents' own rows (row
14324), which the taps' spread through Dew's one broadcast (`kernels.short_conv.spread_taps`) takes out."""


@pytest.mark.parametrize("layout", list(LAYOUTS))
def test_documents_that_continue_another_convolve_after_their_chain_as_their_own_rows_do(layout):
    """LFM2's gated short convolution over forks (`dew.layout.Forks`) gives each document's tokens, and the
    gradients through them, what its own row of its ancestors and itself gives (check 1;
    `forks_support`): each convolves after its chain's last tokens (`forked_conv`), through a parent shorter
    than the conv reads behind."""
    from dew.nn.mixers.short_conv import GatedShortConv

    mixer = GatedShortConv(emb_features=8, kernel=3)
    variables = jax.jit(mixer.init)(jax.random.key(0), jnp.ones((1, 4, 8), jnp.float32))
    assert_forks_as_own_rows(mixer, variables, 8, layout, "short conv",
                             gradient_seeds=FORKED_GRADIENT_SEEDS[layout], rows=FORKED_ROWS)


def test_a_16_bit_convs_weight_gradients_round_once_with_its_rows_split():
    """A bf16 conv's (`linear.causal_conv1d`, its taps and bias bf16) output and gradients with its rows split
    over an Auto data axis of two, each device convolving its own rows (`linear._per_row_shard`), on par
    (check 1) with XLA's conv of the rows whole (`xla_conv1d`, the conv each device runs off a GPU), the
    float64 conv the truth: the devices' partial sums of the taps' and bias's gradients add in fp32 and round
    once to bf16 (`sharding.widened_whole`), where each device's rounded to bf16 before they added."""
    from dew.nn.linear import causal_conv1d

    mesh = jax.make_mesh((2,), ("data",), axis_types=(jax.sharding.AxisType.Auto,), devices=jax.devices()[:2])

    def run(conv, dtype):
        return with_gradients(lambda x, taps, bias: conv(x.astype(dtype), taps.astype(dtype), activation=True,
                                                         bias=bias.astype(dtype), dtype=dtype))

    def draw(seed):
        rng = np.random.default_rng(np.random.SeedSequence([seed, 20480]))
        x, cotangent = (jnp.asarray(rng.standard_normal((4, 64, 32)), jnp.bfloat16) for _ in range(2))
        taps = jnp.asarray(rng.standard_normal((32, 4)) * 0.5, jnp.bfloat16)
        return x, taps, jnp.asarray(rng.standard_normal(32), jnp.bfloat16), cotangent

    # Under the mesh the conv's rows split over its data axis, as the rule table places them (`_row_split`);
    # XLA's conv takes no such split.
    with jax.set_mesh(mesh):
        split, whole = (jax.jit(run(conv, jnp.bfloat16)) for conv in (causal_conv1d, xla_conv1d))
        assert_as_exact(split, whole, draw, "a bf16 conv, its rows split over two devices", seeds=16,
                        truth_fn=jax.jit(run(xla_conv1d, jnp.float64)))
